//! SiOQ v0.9.3 DeepSeek-V4.1-Flash Zero-Copy POP25/CPT-I8/CurveTQ/PRQ-I8 Cold + SIOQHI01 DynaMoE Hot Metal Runtime.
//!
//! Architecture:
//!   - Cold Tier (`moe_pop25-00000..NN.sioq`, pure SIOQ0001 v0.9.2/v0.9.3):
//!       Zero-copy `mtl.MappedFile` + `device.bufferNoCopy`, 16 KiB aligned, validated via
//!       `core.sioq_loader` (CRC32C, `SIOQ_TIER_TRELLIS_I8` with `SIOQ_CB_POP25 = 8` or
//!       `SIOQ_CB_CPT_I8 = 1` + `SCALE_TILE128_FP16` + `state_bits` in `{12, 16}`, or
//!       `SIOQ_TIER_PRQ_I8 = 7` with `SCALE_HI_ROW_F16 = 11`, with `ROT_H128 = 1` or
//!       `CurveTQ` `ROT_NONE = 0` / `TFLAG_CURVETQ_NOROT` FWHT bypass).
//!       Stores stacked `[384, N, K]` `w1`, `w3`, `w2` per backbone layer (`0..39`).
//!   - Hot Lossless Companion (`hot_mxfp4/layer_00..39.sioqhi`, strict SIOQHI01 v0.9.2):
//!       Validated via `sioq_loader.validateHiCompanion` (CRC32C, 64 KiB aligned, cryptographically
//!       pinned to cold `weights_sha256`), opened strictly `O_RDONLY | F_NOCACHE` (NEVER mmap'd ->
//!       0 B macOS UBC page-cache creep!). Each native lossless MXFP4 expert record is exactly
//!       18,808,832 B (`287 * 64 KiB` = `1,148 * 16 KiB` Apple VM pages).
//!   - Wired Hot Pool:
//!       ONE fixed `MTLBuffer` (`TF_DSV41_DYNAMOE_HOT_GIB`, default 32 GiB on <=256 GB / 64 GiB on 512 GB)
//!       pinned in the model's `MTLResidencySet`. Last `STAGING_SLOTS` (32) slots are async `pread`
//!       staging targets; ownership swaps atomically into `Layer.table[e]` (`ExpertPtrs`) between GPU CBs!
//!   - Seamless Dual-Tier Dispatch:
//!       * Hot experts (`table[e].w1p != 0`): run through existing native lossless MXFP4 kernels
//!         (`experts.metal` decode / `experts_mma.metal` prefill) — 0-ULP bit-identical to L0!
//!       * Cold experts (`table[e].w1p == 0`): run through `tf_dsv41_pop25_{fwht_x,up,down}`
//!         (zero-spill 16-bit unrolled `POP25` `ring128` with 4-row batched prefill weight reuse
//!         and exact DeepSeek clamped SwiGLU), writing directly into the shared `s.eout` buffer!
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const sioq = core.sioq_loader;
const host = @import("dsv41");
const experts_mod = @import("experts.zig");
const weights_mod = @import("weights.zig");

const Config = host.config.Config;
const ExpertPtrs = experts_mod.ExpertPtrs;

const posix_c = struct {
    extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
    extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn usleep(usec: u32) c_int;
};

const O_RDONLY: c_int = 0x0000;
const F_NOCACHE: c_int = 48;
const SEEK_END: c_int = 2;
const SIOQ_ROT_NONE: u32 = 0;
const SIOQ_ROT_H128: u32 = 1;

fn computeHeaderCrc(h: *const sioq.FileHeader) u32 {
    var copy = h.*;
    copy.header_crc32 = 0;
    return sioq.crc32c(std.mem.asBytes(&copy), 0);
}

fn validateHiHeaderFd(fd: c_int, expected_sha: [32]u8) !sioq.HiCompanionHeader {
    var hdr_buf: [256]u8 = undefined;
    if (posix_c.pread(fd, &hdr_buf, hdr_buf.len, 0) != hdr_buf.len) return error.BadHotCompanion;
    const fsize_raw = posix_c.lseek(fd, 0, SEEK_END);
    if (fsize_raw < 256) return error.BadHotCompanion;
    const fsize: u64 = @intCast(fsize_raw);

    var hdr: sioq.HiCompanionHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    if (hdr.magic != sioq.HI_COMPANION_MAGIC) return error.BadMagic;
    if (hdr.version_major != sioq.HI_HEADER_VERSION or hdr.header_bytes != @sizeOf(sioq.HiCompanionHeader)) return error.Unsupported;
    if ((hdr.flags & sioq.HI_FLAG_SEALED) == 0) return error.BadHotCompanion;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if (hdr.file_bytes != fsize) return error.BadHotCompanion;
    if (hdr.payload_align_bytes < sioq.HI_ALIGN_UNIVERSAL or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.BadHotCompanion;
    if (hdr.companion_kind > @intFromEnum(sioq.HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    if (!std.mem.eql(u8, &hdr.target_weights_sha256, &expected_sha)) return error.KeyMismatch;
    if (hdr.expert_stride == 0 or (hdr.expert_stride & (@as(u64, hdr.payload_align_bytes) - 1)) != 0) return error.BadHotCompanion;
    if (hdr.payload_offset < @sizeOf(sioq.HiCompanionHeader) or (hdr.payload_offset & (@as(u64, hdr.payload_align_bytes) - 1)) != 0 or hdr.payload_offset > hdr.file_bytes) return error.BadHotCompanion;
    const total_records: u64 = @as(u64, hdr.num_moe_layers) * @as(u64, hdr.num_experts);
    if (total_records == 0 or total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) return error.BadHotCompanion;
    return hdr;
}

fn validateSensHeader(buf: *const [64]u8) !sioq.ExpertSensHeader {
    var hdr: sioq.ExpertSensHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf);
    if (hdr.magic != sioq.SENS_MAGIC or hdr.version != sioq.SENS_HEADER_VERSION) return error.BadMagic;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    return hdr;
}

pub const MAX_LAYERS: usize = 64;
pub const MAX_EXPERTS: usize = 512;
pub const STAGING_SLOTS: u32 = 32;
pub const MIN_LAYER_FLOOR: u32 = 8;
pub const GRACE_STEPS: u64 = 48;
const Q_CAP: usize = 256;
const Q_MASK: usize = Q_CAP - 1;

// Exact lossless DeepSeek-V4.1-Flash MXFP4 expert layout (H=5120, N=2304):
//   w1p: 2304 * 5120 / 2  = 5,898,240 B
//   w1s: 2304 * 5120 / 32 =   368,640 B
//   w3p: 2304 * 5120 / 2  = 5,898,240 B
//   w3s: 2304 * 5120 / 32 =   368,640 B
//   w2p: 5120 * 2304 / 2  = 5,898,240 B
//   w2s: 5120 * 2304 / 32 =   368,640 B
//   raw sum = 18,800,640 B; 64 KiB-aligned stride = 18,808,832 B (287 * 64 KiB).
pub const OFF_W1P: usize = 0;
pub const OFF_W1S: usize = 5_898_240;
pub const OFF_W3P: usize = 6_266_880;
pub const OFF_W3S: usize = 12_165_120;
pub const OFF_W2P: usize = 12_533_760;
pub const OFF_W2S: usize = 18_432_000;
pub const SLOT_BYTES: usize = 18_808_832;

pub const Mode = enum {
    off, // Pure cold POP25 (0 hot slots)
    static, // Pre-warmed static SIQSENS1 hot pool (no live swaps)
    adaptive, // Live async F_NOCACHE pread promotion/eviction
};

pub const TensorView = struct {
    shard_idx: u32,
    data_off: usize,
    scale_off: usize,
    per_expert_data: usize,
    per_expert_scale: usize,
    tier: u32 = @intFromEnum(sioq.Tier.trellis_i8),
    codebook: u32 = @intFromEnum(sioq.Codebook.pop25),
    rotation: u32 = SIOQ_ROT_H128,
    tensor_flags: u8 = 0,
    rate_q4: u16,
    state_bits: u16,
    rot_seed_left: u64,
    rot_seed_right: u64,
};

fn hasRotation(tv: TensorView) bool {
    return tv.rotation != SIOQ_ROT_NONE and (tv.tensor_flags & sioq.TensorFlags.CURVETQ_NOROT) == 0;
}

pub const LayerViews = struct {
    w1: TensorView,
    w3: TensorView,
    w2: TensorView,
    signs_r_in_off: usize,
    signs_l_w1_off: usize,
    signs_l_w3_off: usize,
    signs_r_w2_off: usize,
    signs_l_w2_off: usize,
};

const FwhtArgs = extern struct {
    rows: u32,
    hidden: u32,
    use_rot: u32 = 1,
    pad0: u32 = 0,
};

const UpArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4_w1: u32,
    rate_q4_w3: u32,
    state_bits: u32,
    limit: f32,
    per_expert_data_w1: u64,
    per_expert_data_w3: u64,
    per_expert_scale_w1: u32,
    per_expert_scale_w3: u32,
    tier_w1: u32 = @intFromEnum(sioq.Tier.trellis_i8),
    tier_w3: u32 = @intFromEnum(sioq.Tier.trellis_i8),
    cb_w1: u32 = @intFromEnum(sioq.Codebook.pop25),
    cb_w3: u32 = @intFromEnum(sioq.Codebook.pop25),
    rot_l_w1: u32 = 1,
    rot_l_w3: u32 = 1,
    rot_r_w2: u32 = 1,
    state_bits_w3: u32 = 16,
    x_is_bf16: u32 = 0,
    max_count: u32 = 0xFFFFFFFF,
};

const DownArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4: u32,
    state_bits: u32,
    per_expert_data: u64,
    per_expert_scale: u32,
    tier: u32 = @intFromEnum(sioq.Tier.trellis_i8),
    cb: u32 = @intFromEnum(sioq.Codebook.pop25),
    rot_l: u32 = 1,
    max_count: u32 = 0xFFFFFFFF,
    pad0: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(UpArgs) == 96);
    std.debug.assert(@sizeOf(DownArgs) == 56);
}

const TallyArgs = extern struct {
    layer: u32,
    experts: u32,
};

const metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct ExpertPtrs {
    \\  device const uchar* w1p;
    \\  device const uchar* w1s;
    \\  device const uchar* w3p;
    \\  device const uchar* w3s;
    \\  device const uchar* w2p;
    \\  device const uchar* w2s;
    \\};
    \\
    \\struct FwhtArgs { uint rows; uint hidden; uint use_rot; uint pad0; };
    \\struct UpArgs {
    \\  uint hidden, inter, experts, topk;
    \\  uint rate_q4_w1, rate_q4_w3, state_bits;
    \\  float limit;
    \\  ulong per_expert_data_w1, per_expert_data_w3;
    \\  uint per_expert_scale_w1, per_expert_scale_w3;
    \\  uint tier_w1, tier_w3, cb_w1, cb_w3;
    \\  uint rot_l_w1, rot_l_w3, rot_r_w2, state_bits_w3;
    \\  uint x_is_bf16, max_count;
    \\};
    \\struct DownArgs {
    \\  uint hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, tier, cb, rot_l;
    \\  uint max_count, pad0;
    \\};
    \\struct TallyArgs { uint layer; uint experts; };
    \\
    \\inline char sioq_pop25_i8(ushort state16) {
    \\  uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    \\  return char(int(popcount(m)) - 12);
    \\}
    \\
    \\constant char SIOQ_CPT_LUT_I8[64] = {
    \\  -120, -105, -95, -88, -82, -77, -72, -68,
    \\   -64,  -60, -57, -54, -51, -48, -45, -42,
    \\   -39,  -36, -34, -31, -29, -26, -24, -21,
    \\   -19,  -16, -13, -11,  -8,  -6,  -3,   0,
    \\     3,    6,   8,  11,  13,  16,  19,  21,
    \\    24,   26,  29,  31,  34,  36,  39,  42,
    \\    45,   48,  51,  54,  57,  60,  64,  68,
    \\    72,   77,  82,  88,  95, 105, 120,   0
    \\};
    \\
    \\inline char sioq_cpt_i8(ushort state16) {
    \\  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    \\  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    \\  return SIOQ_CPT_LUT_I8[u1 + u2];
    \\}
    \\
    \\inline void sioq_prq_decode8_i8(ushort seed, thread char out8[8]) {
    \\  const uint base = uint(seed & 0x7FFFu);
    \\  const int sign = ((seed & 0x8000u) != 0u) ? -1 : 1;
    \\  uint h0 = base * 0x9E3779B1u + 0x85EBCA77u;
    \\  h0 ^= h0 >> 16u; h0 *= 0x7FEB352Du; h0 ^= h0 >> 15u;
    \\  uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
    \\  h1 ^= h1 >> 15u; h1 *= 0x165667B1u; h1 ^= h1 >> 16u;
    \\  out8[0] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >>  0u) & 63u]));
    \\  out8[1] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >>  6u) & 63u]));
    \\  out8[2] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >> 12u) & 63u]));
    \\  out8[3] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >> 18u) & 63u]));
    \\  out8[4] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >>  0u) & 63u]));
    \\  out8[5] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >>  6u) & 63u]));
    \\  out8[6] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >> 12u) & 63u]));
    \\  out8[7] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >> 18u) & 63u]));
    \\}
    \\
    \\template <uint RN>
    \\inline void prq_i8_dot_tile_rn(
    \\    const device ushort* seeds16,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    thread float (&out)[RN])
    \\{
    \\  for (uint r = 0u; r < RN; ++r) out[r] = 0.0f;
    \\  for (uint g = 0u; g < 16u; ++g) {
    \\    char w8[8];
    \\    sioq_prq_decode8_i8(seeds16[g], w8);
    \\    const uint k0 = g * 8u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 8u; ++j) {
    \\      const float wv = float(w8[j]);
    \\      #pragma clang loop unroll(full)
    \\      for (uint r = 0u; r < RN; ++r) {
    \\        out[r] = fma(wv, float(tg_x[r][k0 + j]), out[r]);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\inline float ds_clip(float x, float lo, float hi) {
    \\  return isnan(x) ? x : min(max(x, lo), hi);
    \\}
    \\
    \\inline float ds_swiglu_weighted(float g_raw, float u_raw, float limit, float wt) {
    \\  const float g = ds_clip(float(bfloat(g_raw)), -INFINITY, limit);
    \\  const float u = ds_clip(float(bfloat(u_raw)), -limit, limit);
    \\  const float v = g * metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-g)) * u * wt;
    \\  return float(bfloat(v));
    \\}
    \\
    \\inline void fwht128_simd4(thread float4& v, ushort lane) {
    \\  #pragma clang loop unroll(full)
    \\  for (ushort d = 1; d <= 16; d <<= 1) {
    \\    float4 o = simd_shuffle_xor(v, d);
    \\    v = ((lane & d) == 0u) ? (v + o) : (o - v);
    \\  }
    \\  float a0 = v.x + v.y, b0 = v.x - v.y;
    \\  float a1 = v.z + v.w, b1 = v.z - v.w;
    \\  v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB, uint RN>
    \\inline void pop25_ring128_dot_fast_rn(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    const device half* cpt_lut12,
    \\    ushort lane,
    \\    thread float (&out)[RN])
    \\{
    \\  uint w[NW];
    \\  uint off = 0u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint s = 0u; s < NW / 4u; ++s) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    \\    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    \\    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    \\    off += 128u;
    \\  }
    \\  if ((NW & 2u) != 0u) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    \\    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    \\    off += 64u;
    \\  }
    \\  if ((NW & 1u) != 0u) {
    \\    w[NW - 1u] = sg_ptr[off + uint(lane)];
    \\  }
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint S_MASK = (1u << S_BITS) - 1u;
    \\  constexpr uint SHIFT_UP = 16u - S_BITS;
    \\  for (uint r = 0u; r < RN; ++r) out[r] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < 32u; ++g) {
    \\    constexpr uint P[4] = { P0, P1, P2, P3 };
    \\    uint base_eb = g * STEP4;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += P[j];
    \\      const uint bp = TOTAL_BITS - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + S_BITS > 32u) {
    \\        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      float wv;
    \\      if (CB == 1u && S_BITS == 12u) {
    \\        wv = float(cpt_lut12[val & 4095u]);
    \\      } else {
    \\        ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
    \\        wv = float((CB == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
    \\      }
    \\      const uint idx = g * 4u + j;
    \\      #pragma clang loop unroll(full)
    \\      for (uint r = 0u; r < RN; ++r) {
    \\        out[r] = fma(wv, float(tg_x[r][idx]), out[r]);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\inline void sioq_rate_pat(uint rq4, thread uchar pat[4]) {
    \\  switch (rq4) {
    \\    case  6u: pat[0]=1; pat[1]=2; pat[2]=1; pat[3]=2; break;
    \\    case  7u: pat[0]=1; pat[1]=2; pat[2]=2; pat[3]=2; break;
    \\    case  8u: pat[0]=2; pat[1]=2; pat[2]=2; pat[3]=2; break;
    \\    case  9u: pat[0]=2; pat[1]=2; pat[2]=2; pat[3]=3; break;
    \\    case 10u: pat[0]=2; pat[1]=3; pat[2]=2; pat[3]=3; break;
    \\    case 11u: pat[0]=2; pat[1]=3; pat[2]=3; pat[3]=3; break;
    \\    case 12u: pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=3; break;
    \\    case 13u: pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=4; break;
    \\    case 14u: pat[0]=3; pat[1]=4; pat[2]=3; pat[3]=4; break;
    \\    case 16u: pat[0]=4; pat[1]=4; pat[2]=4; pat[3]=4; break;
    \\    default:  pat[0]=2; pat[1]=3; pat[2]=2; pat[3]=3; break;
    \\  }
    \\}
    \\
    \\template <uint RN>
    \\inline void pop25_ring128_dot_tile_rn(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    const device half* cpt_lut12,
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    ushort lane,
    \\    thread float (&out)[RN])
    \\{
    \\  if (cb == 1u) {
    \\    if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        default: break;
    \\      }
    \\    }
    \\  } else {
    \\    if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        default: break;
    \\      }
    \\    }
    \\  }
    \\  uint w[16];
    \\  uint w_off = 0u, in_off = 0u;
    \\  while (w_off + 4u <= nw) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + in_off + uint(lane) * 4u);
    \\    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    \\    w[w_off + 2u] = v.z; w[w_off + 3u] = v.w;
    \\    w_off += 4u; in_off += 128u;
    \\  }
    \\  if (w_off + 2u <= nw) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + in_off + uint(lane) * 2u);
    \\    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    \\    w_off += 2u; in_off += 64u;
    \\  }
    \\  if (w_off + 1u <= nw) w[w_off] = sg_ptr[in_off + uint(lane)];
    \\  uchar pat[4];
    \\  sioq_rate_pat(nw, pat);
    \\  const uint total_bits = nw * 32u;
    \\  const uint s_mask = (1u << s_bits) - 1u;
    \\  const uint shift_up = 16u - s_bits;
    \\  uint end_bit = 0u;
    \\  for (uint r = 0u; r < RN; ++r) out[r] = 0.0f;
    \\  for (uint t = 0u; t < 128u; t += 4u) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      end_bit += uint(pat[j]);
    \\      const uint bp = total_bits - end_bit;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + s_bits > 32u) {
    \\        uint wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      float wv;
    \\      if (cb == 1u && s_bits == 12u) {
    \\        wv = float(cpt_lut12[val & 4095u]);
    \\      } else {
    \\        ushort st16 = ushort((val & s_mask) << shift_up);
    \\        wv = float((cb == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
    \\      }
    \\      for (uint r = 0u; r < RN; ++r) out[r] = fma(wv, float(tg_x[r][t + j]), out[r]);
    \\    }
    \\  }
    \\}
    \\
    \\inline uint sioq_load_sg_word(const device uint* sg_ptr, uint nw, ushort lane, uint wi) {
    \\  const uint q4 = nw & ~3u;
    \\  if (wi < q4) return sg_ptr[((wi & ~3u) << 5u) + uint(lane) * 4u + (wi & 3u)];
    \\  const uint q2 = nw & ~1u;
    \\  if (wi < q2) return sg_ptr[(q4 << 5u) + uint(lane) * 2u + (wi - q4)];
    \\  return sg_ptr[(q2 << 5u) + uint(lane)];
    \\}
    \\
    \\// Zero-branch, zero-spill CPT_LUT12 tiled MMA (BM=16, BN=32/sg, BK=16) with compile-time bit offsets!
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3>
    \\inline void trellis_ring128_mma_lut12(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[16][136],
    \\    threadgroup half (&tg_w)[16][36],
    \\    const device half* cpt_lut12,
    \\    ushort lane,
    \\    bool do_m1,
    \\    half sc_h,
    \\    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4])
    \\{
    \\  uint w[NW];
    \\  uint off = 0u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint s = 0u; s < NW / 4u; ++s) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    \\    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    \\    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    \\    off += 128u;
    \\  }
    \\  if ((NW & 2u) != 0u) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    \\    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    \\    off += 64u;
    \\  }
    \\  if ((NW & 1u) != 0u) {
    \\    w[NW - 1u] = sg_ptr[off + uint(lane)];
    \\  }
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint P[4] = { P0, P1, P2, P3 };
    \\  #pragma clang loop unroll(full)
    \\  for (uint kg = 0u; kg < 8u; ++kg) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint gd = 0u; gd < 4u; ++gd) {
    \\      uint base_eb = (kg * 4u + gd) * STEP4;
    \\      #pragma clang loop unroll(full)
    \\      for (uint j = 0u; j < 4u; ++j) {
    \\        base_eb += P[j];
    \\        const uint bp = TOTAL_BITS - base_eb;
    \\        const uint wi = bp >> 5u;
    \\        const uint bo = bp & 31u;
    \\        uint val = w[wi] >> bo;
    \\        if (bo > 20u) {
    \\          const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\          val |= w[wi1] << (32u - bo);
    \\        }
    \\        tg_w[gd * 4u + j][lane] = cpt_lut12[val & 4095u] * sc_h;
    \\      }
    \\    }
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint k0 = kg * 16u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint kk = 0u; kk < 2u; ++kk) {
    \\      simdgroup_matrix<half, 8, 8> ma0, ma1;
    \\      simdgroup_load(ma0, &tg_x[0][k0 + kk * 8u], 136u, ulong2(0, 0), false);
    \\      if (do_m1) simdgroup_load(ma1, &tg_x[8][k0 + kk * 8u], 136u, ulong2(0, 0), false);
    \\      #pragma clang loop unroll(full)
    \\      for (uint ni = 0u; ni < 4u; ++ni) {
    \\        simdgroup_matrix<half, 8, 8> mb;
    \\        simdgroup_load(mb, &tg_w[kk * 8u][ni * 8u], 36u, ulong2(0, 0), false);
    \\        simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
    \\        if (do_m1) simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
    \\      }
    \\    }
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Generic fallback tiled MMA (POP25 / CPT-16 / arbitrary rate_q4).
    \\inline void trellis_ring128_mma_generic(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[16][136],
    \\    threadgroup half (&tg_w)[16][36],
    \\    const device half* cpt_lut12,
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    ushort lane,
    \\    bool do_m1,
    \\    half sc_h,
    \\    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4])
    \\{
    \\  uchar pat[4];
    \\  sioq_rate_pat(nw, pat);
    \\  const uint p0 = pat[0], p1 = pat[1], p2 = pat[2], p3 = pat[3];
    \\  const uint total_bits = nw * 32u;
    \\  const uint s_mask = (1u << s_bits) - 1u;
    \\  const uint shift_up = 16u - s_bits;
    \\  const bool use_lut12 = (cb == 1u && s_bits == 12u);
    \\  const bool is_cpt = (cb == 1u);
    \\  const uint q4 = nw & ~3u;
    \\
    \\  uint cur_blk = 0xFFFFFFFFu;
    \\  uint4 blk = uint4(0u);
    \\  uint cur_wi = nw - 1u;
    \\  uint w_hi = sg_ptr[uint(lane) * 4u];
    \\  uint w_lo;
    \\  if (cur_wi < q4) {
    \\    cur_blk = cur_wi >> 2u;
    \\    blk = *(const device uint4*)(sg_ptr + (cur_blk << 7u) + uint(lane) * 4u);
    \\    const uint r = cur_wi & 3u;
    \\    w_lo = (r == 3u) ? blk.w : ((r == 2u) ? blk.z : ((r == 1u) ? blk.y : blk.x));
    \\  } else {
    \\    w_lo = sioq_load_sg_word(sg_ptr, nw, lane, cur_wi);
    \\  }
    \\  uint end_bit = 0u;
    \\
    \\  for (uint kg = 0u; kg < 8u; ++kg) {
    \\    for (uint gd = 0u; gd < 4u; ++gd) {
    \\      const uint ps[4] = { p0, p1, p2, p3 };
    \\      #pragma clang loop unroll(full)
    \\      for (uint j = 0u; j < 4u; ++j) {
    \\        end_bit += ps[j];
    \\        const uint bp = total_bits - end_bit;
    \\        const uint wi = bp >> 5u;
    \\        const uint bo = bp & 31u;
    \\        if (wi != cur_wi) {
    \\          w_hi = w_lo;
    \\          cur_wi = wi;
    \\          if (wi < q4) {
    \\            const uint b = wi >> 2u;
    \\            if (b != cur_blk) {
    \\              cur_blk = b;
    \\              blk = *(const device uint4*)(sg_ptr + (b << 7u) + uint(lane) * 4u);
    \\            }
    \\            const uint r = wi & 3u;
    \\            w_lo = (r == 3u) ? blk.w : ((r == 2u) ? blk.z : ((r == 1u) ? blk.y : blk.x));
    \\          } else {
    \\            w_lo = sioq_load_sg_word(sg_ptr, nw, lane, wi);
    \\          }
    \\        }
    \\        uint val = w_lo >> bo;
    \\        if (bo + s_bits > 32u) val |= w_hi << (32u - bo);
    \\        if (use_lut12) {
    \\          tg_w[gd * 4u + j][lane] = cpt_lut12[val & 4095u] * sc_h;
    \\        } else {
    \\          const ushort st16 = ushort((val & s_mask) << shift_up);
    \\          tg_w[gd * 4u + j][lane] = half(is_cpt ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16)) * sc_h;
    \\        }
    \\      }
    \\    }
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint k0 = kg * 16u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint kk = 0u; kk < 2u; ++kk) {
    \\      simdgroup_matrix<half, 8, 8> ma0, ma1;
    \\      simdgroup_load(ma0, &tg_x[0][k0 + kk * 8u], 136u, ulong2(0, 0), false);
    \\      if (do_m1) simdgroup_load(ma1, &tg_x[8][k0 + kk * 8u], 136u, ulong2(0, 0), false);
    \\      #pragma clang loop unroll(full)
    \\      for (uint ni = 0u; ni < 4u; ++ni) {
    \\        simdgroup_matrix<half, 8, 8> mb;
    \\        simdgroup_load(mb, &tg_w[kk * 8u][ni * 8u], 36u, ulong2(0, 0), false);
    \\        simdgroup_multiply_accumulate(acc[0][ni], ma0, mb, acc[0][ni]);
    \\        if (do_m1) simdgroup_multiply_accumulate(acc[1][ni], ma1, mb, acc[1][ni]);
    \\      }
    \\    }
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\inline void trellis_ring128_mma_tile(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[16][136],
    \\    threadgroup half (&tg_w)[16][36],
    \\    const device half* cpt_lut12,
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    ushort lane,
    \\    bool do_m1,
    \\    half sc_h,
    \\    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4])
    \\{
    \\  if (cb == 1u && s_bits == 12u) {
    \\    switch (nw) {
    \\      case  8u: trellis_ring128_mma_lut12< 8u, 2u, 2u, 2u, 2u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case  9u: trellis_ring128_mma_lut12< 9u, 2u, 2u, 2u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 10u: trellis_ring128_mma_lut12<10u, 2u, 3u, 2u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 11u: trellis_ring128_mma_lut12<11u, 2u, 3u, 3u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 12u: trellis_ring128_mma_lut12<12u, 3u, 3u, 3u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      default: break;
    \\    }
    \\  }
    \\  trellis_ring128_mma_generic(sg_ptr, tg_x, tg_w, cpt_lut12, nw, s_bits, cb, lane, do_m1, sc_h, acc);
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_pop25_fwht_x(
    \\    const device bfloat* X     [[buffer(0)]],
    \\    const device float* signsR [[buffer(1)]],
    \\    device half* X_rot         [[buffer(2)]],
    \\    constant FwhtArgs& a       [[buffer(3)]],
    \\    uint2 gid                  [[threadgroup_position_in_grid]],
    \\    ushort lane                [[thread_index_in_simdgroup]])
    \\{
    \\  const uint row = gid.y, c0 = gid.x * 128u;
    \\  if (row >= a.rows) return;
    \\  const device bfloat* src = X + ulong(row) * ulong(a.hidden) + c0;
    \\  device half* dst = X_rot + ulong(row) * ulong(a.hidden) + c0;
    \\  if (a.use_rot == 0u) {
    \\    dst[lane +  0u] = half(float(src[lane +  0u]));
    \\    dst[lane + 32u] = half(float(src[lane + 32u]));
    \\    dst[lane + 64u] = half(float(src[lane + 64u]));
    \\    dst[lane + 96u] = half(float(src[lane + 96u]));
    \\    return;
    \\  }
    \\  const device float* sr = signsR + c0;
    \\  float4 v;
    \\  v.x = float(src[lane +  0u]) * sr[lane +  0u];
    \\  v.y = float(src[lane + 32u]) * sr[lane + 32u];
    \\  v.z = float(src[lane + 64u]) * sr[lane + 64u];
    \\  v.w = float(src[lane + 96u]) * sr[lane + 96u];
    \\  fwht128_simd4(v, lane);
    \\  dst[lane +  0u] = half(v.x);
    \\  dst[lane + 32u] = half(v.y);
    \\  dst[lane + 64u] = half(v.z);
    \\  dst[lane + 96u] = half(v.w);
    \\}
    \\
    \\// Cold POP25/CPT-I8/PRQ-I8 gate+up + exact DeepSeek clamped SwiGLU * route_weight -> act_rot (FP16, pair-indexed).
    \\// Skips hot experts where table[e].w1p != nullptr!
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pop25_up(
    \\    const device uint*       W1        [[buffer(0)]],
    \\    const device half*       S1        [[buffer(1)]],
    \\    const device uint*       W3        [[buffer(2)]],
    \\    const device half*       S3        [[buffer(3)]],
    \\    const device half*       X_rot     [[buffer(4)]],
    \\    const device ExpertPtrs* table     [[buffer(5)]],
    \\    const device uint*       slots     [[buffer(6)]],
    \\    const device uint*       nslots    [[buffer(7)]],
    \\    const device uint*       pairs     [[buffer(8)]],
    \\    const device float*      wts       [[buffer(9)]],
    \\    const device float*      signs_l1  [[buffer(10)]],
    \\    const device float*      signs_l3  [[buffer(11)]],
    \\    const device float*      signs_r2  [[buffer(12)]],
    \\    device half*             act_rot   [[buffer(13)]],
    \\    constant UpArgs&         a         [[buffer(14)]],
    \\    const device half*       cpt_lut12 [[buffer(15)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w1p != nullptr) return;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  const uint nw1 = a.rate_q4_w1;
    \\  const uint nw3 = a.rate_q4_w3;
    \\  const ulong sg_words_1 = ulong(nw1) * 32ul;
    \\  const ulong sg_words_3 = ulong(nw3) * 32ul;
    \\  const device uint* w1_e = W1 + (ulong(eid) * a.per_expert_data_w1) / 4ul;
    \\  const device uint* w3_e = W3 + (ulong(eid) * a.per_expert_data_w3) / 4ul;
    \\  const device ushort* w1_prq_e = (const device ushort*)w1_e;
    \\  const device ushort* w3_prq_e = (const device ushort*)w3_e;
    \\  const device half* s1_base = S1 + (ulong(eid) * ulong(a.per_expert_scale_w1)) / 2ul;
    \\  const device half* s3_base = S3 + (ulong(eid) * ulong(a.per_expert_scale_w3)) / 2ul;
    \\  const device half* s1_e = s1_base + ulong(tr) * ulong(tc_cnt);
    \\  const device half* s3_e = s3_base + ulong(tr) * ulong(tc_cnt);
    \\
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const uint out_r  = tr * 128u + r_loc;
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  const ulong prq_row_seeds = ulong(a.hidden >> 3u);
    \\
    \\  threadgroup half  tg_x[2][4][128];
    \\  threadgroup float tg_g[2][4][128];
    \\  threadgroup float tg_u[2][4][128];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    uint rows_idx[4];
    \\    for (uint r = 0u; r < 4u; ++r) {
    \\      rows_idx[r] = pairs[first + r0 + min(r, rn - 1u)] / a.topk;
    \\    }
    \\    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\      const uint tc = tc_base + k_half;
    \\      if (tc < tc_cnt) {
    \\        if (a.x_is_bf16 != 0u) {
    \\          const device bfloat* X_bf16 = (const device bfloat*)X_rot;
    \\          for (uint r = 0u; r < rn; ++r) {
    \\            tg_x[k_half][r][r_loc] = half(float(X_bf16[ulong(rows_idx[r]) * ulong(a.hidden) + tc * 128u + r_loc]));
    \\          }
    \\        } else {
    \\          for (uint r = 0u; r < rn; ++r) {
    \\            tg_x[k_half][r][r_loc] = X_rot[ulong(rows_idx[r]) * ulong(a.hidden) + tc * 128u + r_loc];
    \\          }
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tc < tc_cnt) {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        const float sc1 = (a.tier_w1 == 7u) ? 1.0f : float(s1_e[tc]);
    \\        const float sc3 = (a.tier_w3 == 7u) ? 1.0f : float(s3_e[tc]);
    \\        if (rn == 1u) {
    \\          float dg[1], du[1];
    \\          if (a.tier_w1 == 7u) {
    \\            prq_i8_dot_tile_rn<1u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
    \\            acc_g[0] += dg[0];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<1u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg);
    \\            acc_g[0] = fma(dg[0], sc1, acc_g[0]);
    \\          }
    \\          if (a.tier_w3 == 7u) {
    \\            prq_i8_dot_tile_rn<1u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
    \\            acc_u[0] += du[0];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<1u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du);
    \\            acc_u[0] = fma(du[0], sc3, acc_u[0]);
    \\          }
    \\        } else if (rn == 2u) {
    \\          float dg[2], du[2];
    \\          if (a.tier_w1 == 7u) {
    \\            prq_i8_dot_tile_rn<2u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
    \\            for (uint r = 0u; r < 2u; ++r) acc_g[r] += dg[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<2u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg);
    \\            for (uint r = 0u; r < 2u; ++r) acc_g[r] = fma(dg[r], sc1, acc_g[r]);
    \\          }
    \\          if (a.tier_w3 == 7u) {
    \\            prq_i8_dot_tile_rn<2u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
    \\            for (uint r = 0u; r < 2u; ++r) acc_u[r] += du[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<2u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du);
    \\            for (uint r = 0u; r < 2u; ++r) acc_u[r] = fma(du[r], sc3, acc_u[r]);
    \\          }
    \\        } else {
    \\          float dg[4], du[4];
    \\          if (a.tier_w1 == 7u) {
    \\            prq_i8_dot_tile_rn<4u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
    \\            for (uint r = 0u; r < 4u; ++r) acc_g[r] += dg[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<4u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg);
    \\            for (uint r = 0u; r < 4u; ++r) acc_g[r] = fma(dg[r], sc1, acc_g[r]);
    \\          }
    \\          if (a.tier_w3 == 7u) {
    \\            prq_i8_dot_tile_rn<4u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
    \\            for (uint r = 0u; r < 4u; ++r) acc_u[r] += du[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<4u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du);
    \\            for (uint r = 0u; r < 4u; ++r) acc_u[r] = fma(du[r], sc3, acc_u[r]);
    \\          }
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint r = 0u; r < rn; ++r) {
    \\      tg_g[k_half][r][r_loc] = acc_g[r];
    \\      tg_u[k_half][r][r_loc] = acc_u[r];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg < rn) {
    \\      const uint r = uint(sg);
    \\      const uint r_out0 = tr * 128u;
    \\      const float wt = wts[pairs[first + r0 + r]];
    \\      float4 gv = float4(tg_g[0][r][lane]       + tg_g[1][r][lane],
    \\                         tg_g[0][r][lane + 32u] + tg_g[1][r][lane + 32u],
    \\                         tg_g[0][r][lane + 64u] + tg_g[1][r][lane + 64u],
    \\                         tg_g[0][r][lane + 96u] + tg_g[1][r][lane + 96u]);
    \\      float4 uv = float4(tg_u[0][r][lane]       + tg_u[1][r][lane],
    \\                         tg_u[0][r][lane + 32u] + tg_u[1][r][lane + 32u],
    \\                         tg_u[0][r][lane + 64u] + tg_u[1][r][lane + 64u],
    \\                         tg_u[0][r][lane + 96u] + tg_u[1][r][lane + 96u]);
    \\      if (a.tier_w1 == 7u) {
    \\        const device half* sr1 = s1_base + ulong(r_out0);
    \\        gv.x *= float(sr1[lane +  0u]);
    \\        gv.y *= float(sr1[lane + 32u]);
    \\        gv.z *= float(sr1[lane + 64u]);
    \\        gv.w *= float(sr1[lane + 96u]);
    \\      }
    \\      if (a.tier_w3 == 7u) {
    \\        const device half* sr3 = s3_base + ulong(r_out0);
    \\        uv.x *= float(sr3[lane +  0u]);
    \\        uv.y *= float(sr3[lane + 32u]);
    \\        uv.z *= float(sr3[lane + 64u]);
    \\        uv.w *= float(sr3[lane + 96u]);
    \\      }
    \\      if (a.rot_l_w1 != 0u) {
    \\        fwht128_simd4(gv, lane);
    \\        gv.x *= signs_l1[r_out0 + lane +  0u];
    \\        gv.y *= signs_l1[r_out0 + lane + 32u];
    \\        gv.z *= signs_l1[r_out0 + lane + 64u];
    \\        gv.w *= signs_l1[r_out0 + lane + 96u];
    \\      }
    \\      if (a.rot_l_w3 != 0u) {
    \\        fwht128_simd4(uv, lane);
    \\        uv.x *= signs_l3[r_out0 + lane +  0u];
    \\        uv.y *= signs_l3[r_out0 + lane + 32u];
    \\        uv.z *= signs_l3[r_out0 + lane + 64u];
    \\        uv.w *= signs_l3[r_out0 + lane + 96u];
    \\      }
    \\      float4 z;
    \\      z.x = ds_swiglu_weighted(gv.x, uv.x, a.limit, wt);
    \\      z.y = ds_swiglu_weighted(gv.y, uv.y, a.limit, wt);
    \\      z.z = ds_swiglu_weighted(gv.z, uv.z, a.limit, wt);
    \\      z.w = ds_swiglu_weighted(gv.w, uv.w, a.limit, wt);
    \\      if (a.rot_r_w2 != 0u) {
    \\        z.x *= signs_r2[r_out0 + lane +  0u];
    \\        z.y *= signs_r2[r_out0 + lane + 32u];
    \\        z.z *= signs_r2[r_out0 + lane + 64u];
    \\        z.w *= signs_r2[r_out0 + lane + 96u];
    \\        fwht128_simd4(z, lane);
    \\      }
    \\      device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\      dst[lane +  0u] = half(z.x);
    \\      dst[lane + 32u] = half(z.y);
    \\      dst[lane + 64u] = half(z.z);
    \\      dst[lane + 96u] = half(z.w);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Cold POP25/CPT-I8/PRQ-I8 down projection -> shared `eout` (BF16, pair-indexed).
    \\// Skips hot experts where table[e].w2p != nullptr!
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pop25_down(
    \\    const device uint*       W2        [[buffer(0)]],
    \\    const device half*       S2        [[buffer(1)]],
    \\    const device half*       act_rot   [[buffer(2)]],
    \\    const device ExpertPtrs* table     [[buffer(3)]],
    \\    const device uint*       slots     [[buffer(4)]],
    \\    const device uint*       nslots    [[buffer(5)]],
    \\    const device float*      signs_l2  [[buffer(6)]],
    \\    device bfloat*           eout      [[buffer(7)]],
    \\    constant DownArgs&       a         [[buffer(8)]],
    \\    const device half*       cpt_lut12 [[buffer(9)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w2p != nullptr) return;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  const uint nw = a.rate_q4;
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device uint* w2_e = W2 + (ulong(eid) * a.per_expert_data) / 4ul;
    \\  const device ushort* w2_prq_e = (const device ushort*)w2_e;
    \\  const device half* s2_base = S2 + (ulong(eid) * ulong(a.per_expert_scale)) / 2ul;
    \\  const device half* s2_e = s2_base + ulong(tr) * ulong(tc_cnt);
    \\
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const uint out_r  = tr * 128u + r_loc;
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  const ulong prq_row_seeds = ulong(a.inter >> 3u);
    \\
    \\  threadgroup half  tg_x[2][4][128];
    \\  threadgroup float tg_y[2][4][128];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\      const uint tc = tc_base + k_half;
    \\      if (tc < tc_cnt) {
    \\        for (uint r = 0u; r < rn; ++r) {
    \\          tg_x[k_half][r][r_loc] = act_rot[ulong(first + r0 + r) * ulong(a.inter) + tc * 128u + r_loc];
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tc < tc_cnt) {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        const float sc2 = (a.tier == 7u) ? 1.0f : float(s2_e[tc]);
    \\        if (rn == 1u) {
    \\          float d[1];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<1u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            acc[0] += d[0];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<1u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
    \\            acc[0] = fma(d[0], sc2, acc[0]);
    \\          }
    \\        } else if (rn == 2u) {
    \\          float d[2];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<2u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            for (uint r = 0u; r < 2u; ++r) acc[r] += d[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<2u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
    \\            for (uint r = 0u; r < 2u; ++r) acc[r] = fma(d[r], sc2, acc[r]);
    \\          }
    \\        } else {
    \\          float d[4];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<4u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[r] += d[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<4u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[r] = fma(d[r], sc2, acc[r]);
    \\          }
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint r = 0u; r < rn; ++r) tg_y[k_half][r][r_loc] = acc[r];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg < rn) {
    \\      const uint r = uint(sg);
    \\      const uint r_out0 = tr * 128u;
    \\      float4 v = float4(tg_y[0][r][lane]       + tg_y[1][r][lane],
    \\                        tg_y[0][r][lane + 32u] + tg_y[1][r][lane + 32u],
    \\                        tg_y[0][r][lane + 64u] + tg_y[1][r][lane + 64u],
    \\                        tg_y[0][r][lane + 96u] + tg_y[1][r][lane + 96u]);
    \\      if (a.tier == 7u) {
    \\        const device half* sr2 = s2_base + ulong(r_out0);
    \\        v.x *= float(sr2[lane +  0u]);
    \\        v.y *= float(sr2[lane + 32u]);
    \\        v.z *= float(sr2[lane + 64u]);
    \\        v.w *= float(sr2[lane + 96u]);
    \\      }
    \\      if (a.rot_l != 0u) {
    \\        fwht128_simd4(v, lane);
    \\        v.x *= signs_l2[r_out0 + lane +  0u];
    \\        v.y *= signs_l2[r_out0 + lane + 32u];
    \\        v.z *= signs_l2[r_out0 + lane + 64u];
    \\        v.w *= signs_l2[r_out0 + lane + 96u];
    \\      }
    \\      device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
    \\      dst[lane +  0u] = bfloat(v.x);
    \\      dst[lane + 32u] = bfloat(v.y);
    \\      dst[lane + 64u] = bfloat(v.z);
    \\      dst[lane + 96u] = bfloat(v.w);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Tiled simdgroup_matrix (BM=16, BN=32/sg, BK=16, 256 threads: sg 0..3 = W1, sg 4..7 = W3 in parallel!).
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pop25_up_mma(
    \\    const device uint*       W1        [[buffer(0)]],
    \\    const device half*       S1        [[buffer(1)]],
    \\    const device uint*       W3        [[buffer(2)]],
    \\    const device half*       S3        [[buffer(3)]],
    \\    const device half*       X_rot     [[buffer(4)]],
    \\    const device ExpertPtrs* table     [[buffer(5)]],
    \\    const device uint*       slots     [[buffer(6)]],
    \\    const device uint*       nslots    [[buffer(7)]],
    \\    const device uint*       pairs     [[buffer(8)]],
    \\    const device float*      wts       [[buffer(9)]],
    \\    const device float*      signs_l1  [[buffer(10)]],
    \\    const device float*      signs_l3  [[buffer(11)]],
    \\    const device float*      signs_r2  [[buffer(12)]],
    \\    device half*             act_rot   [[buffer(13)]],
    \\    constant UpArgs&         a         [[buffer(14)]],
    \\    const device half*       cpt_lut12 [[buffer(15)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count < 8u || table[eid].w1p != nullptr) return;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  const uint mat = uint(sg) >> 2u;   // 0 = W1 (gate), 1 = W3 (up)
    \\  const uint r_sg = uint(sg) & 3u;
    \\  const uint nw = (mat == 0u) ? a.rate_q4_w1 : a.rate_q4_w3;
    \\  const uint s_bits = (mat == 0u) ? a.state_bits : a.state_bits_w3;
    \\  const uint cb = (mat == 0u) ? a.cb_w1 : a.cb_w3;
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device uint* w_e = (mat == 0u)
    \\      ? (W1 + (ulong(eid) * a.per_expert_data_w1) / 4ul)
    \\      : (W3 + (ulong(eid) * a.per_expert_data_w3) / 4ul);
    \\  const device half* s_e = (mat == 0u)
    \\      ? (S1 + (ulong(eid) * ulong(a.per_expert_scale_w1)) / 2ul + ulong(tr) * ulong(tc_cnt))
    \\      : (S3 + (ulong(eid) * ulong(a.per_expert_scale_w3)) / 2ul + ulong(tr) * ulong(tc_cnt));
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  const uint r_off = tid >> 7u;
    \\  const uint c_off = tid & 127u;
    \\  const uint r_out0 = tr * 128u;
    \\
    \\  struct UpLoopTg { half x[16][136]; half w[8][16][36]; };
    \\  struct UpEpiTg  { float g[8][128]; float u[8][128]; };
    \\  union UpTg      { UpLoopTg lp; UpEpiTg ep; };
    \\  threadgroup UpTg tg;
    \\  threadgroup uint  tg_rows[16];
    \\  threadgroup float tg_wts[16];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 16u) {
    \\    const uint rn = min(16u, count - r0);
    \\    const bool do_m1 = (rn > 8u);
    \\    const uint load_rows = do_m1 ? 16u : 8u;
    \\    if (tid < rn) {
    \\      const uint p = pairs[first + r0 + tid];
    \\      tg_rows[tid] = p / a.topk;
    \\      tg_wts[tid] = wts[p];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    simdgroup_matrix<float, 8, 8> acc[2][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ni = 0u; ni < 4u; ++ni) {
    \\      acc[0][ni] = simdgroup_matrix<float, 8, 8>(0.0f);
    \\      if (do_m1) acc[1][ni] = simdgroup_matrix<float, 8, 8>(0.0f);
    \\    }
    \\
    \\    for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\      if (a.x_is_bf16 != 0u) {
    \\        const device bfloat* X_bf16 = (const device bfloat*)X_rot;
    \\        for (uint r = r_off; r < load_rows; r += 2u) {
    \\          tg.lp.x[r][c_off] = (r < rn) ? half(float(X_bf16[ulong(tg_rows[r]) * ulong(a.hidden) + tc * 128u + c_off])) : half(0.0h);
    \\        }
    \\      } else {
    \\        for (uint r = r_off; r < load_rows; r += 2u) {
    \\          tg.lp.x[r][c_off] = (r < rn) ? X_rot[ulong(tg_rows[r]) * ulong(a.hidden) + tc * 128u + c_off] : half(0.0h);
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\      trellis_ring128_mma_tile(w_e + sg_idx * sg_words, tg.lp.x, tg.lp.w[sg], cpt_lut12, nw, s_bits, cb, lane, do_m1, s_e[tc], acc);
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    const uint n_m = do_m1 ? 2u : 1u;
    \\    for (uint mi = 0u; mi < n_m; ++mi) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint ni = 0u; ni < 4u; ++ni) {
    \\        if (mat == 0u) {
    \\          simdgroup_store(acc[mi][ni], &tg.ep.g[0][r_sg * 32u + ni * 8u], 128u, ulong2(0, 0), false);
    \\        } else {
    \\          simdgroup_store(acc[mi][ni], &tg.ep.u[0][r_sg * 32u + ni * 8u], 128u, ulong2(0, 0), false);
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      const uint r_sub = uint(sg);
    \\      const uint r = mi * 8u + r_sub;
    \\      if (r < rn) {
    \\        const float wt = tg_wts[r];
    \\        float4 gv = float4(tg.ep.g[r_sub][lane +  0u],
    \\                           tg.ep.g[r_sub][lane + 32u],
    \\                           tg.ep.g[r_sub][lane + 64u],
    \\                           tg.ep.g[r_sub][lane + 96u]);
    \\        float4 uv = float4(tg.ep.u[r_sub][lane +  0u],
    \\                           tg.ep.u[r_sub][lane + 32u],
    \\                           tg.ep.u[r_sub][lane + 64u],
    \\                           tg.ep.u[r_sub][lane + 96u]);
    \\        if (a.rot_l_w1 != 0u) {
    \\          fwht128_simd4(gv, lane);
    \\          gv.x *= signs_l1[r_out0 + lane +  0u];
    \\          gv.y *= signs_l1[r_out0 + lane + 32u];
    \\          gv.z *= signs_l1[r_out0 + lane + 64u];
    \\          gv.w *= signs_l1[r_out0 + lane + 96u];
    \\        }
    \\        if (a.rot_l_w3 != 0u) {
    \\          fwht128_simd4(uv, lane);
    \\          uv.x *= signs_l3[r_out0 + lane +  0u];
    \\          uv.y *= signs_l3[r_out0 + lane + 32u];
    \\          uv.z *= signs_l3[r_out0 + lane + 64u];
    \\          uv.w *= signs_l3[r_out0 + lane + 96u];
    \\        }
    \\        float4 z;
    \\        z.x = ds_swiglu_weighted(gv.x, uv.x, a.limit, wt);
    \\        z.y = ds_swiglu_weighted(gv.y, uv.y, a.limit, wt);
    \\        z.z = ds_swiglu_weighted(gv.z, uv.z, a.limit, wt);
    \\        z.w = ds_swiglu_weighted(gv.w, uv.w, a.limit, wt);
    \\        if (a.rot_r_w2 != 0u) {
    \\          z.x *= signs_r2[r_out0 + lane +  0u];
    \\          z.y *= signs_r2[r_out0 + lane + 32u];
    \\          z.z *= signs_r2[r_out0 + lane + 64u];
    \\          z.w *= signs_r2[r_out0 + lane + 96u];
    \\          fwht128_simd4(z, lane);
    \\        }
    \\        device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\        dst[lane +  0u] = half(z.x);
    \\        dst[lane + 32u] = half(z.y);
    \\        dst[lane + 64u] = half(z.z);
    \\        dst[lane + 96u] = half(z.w);
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\}
    \\
    \\// Tiled simdgroup_matrix (BM=16, BN=32/sg, BK=16, 256 threads with 2-way K split across sg 0..3 and sg 4..7).
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_pop25_down_mma(
    \\    const device uint*       W2        [[buffer(0)]],
    \\    const device half*       S2        [[buffer(1)]],
    \\    const device half*       act_rot   [[buffer(2)]],
    \\    const device ExpertPtrs* table     [[buffer(3)]],
    \\    const device uint*       slots     [[buffer(4)]],
    \\    const device uint*       nslots    [[buffer(5)]],
    \\    const device float*      signs_l2  [[buffer(6)]],
    \\    device bfloat*           eout      [[buffer(7)]],
    \\    constant DownArgs&       a         [[buffer(8)]],
    \\    const device half*       cpt_lut12 [[buffer(9)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count < 8u || table[eid].w2p != nullptr) return;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  const uint nw = a.rate_q4;
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device uint* w2_e = W2 + (ulong(eid) * a.per_expert_data) / 4ul;
    \\  const device half* s2_e = S2 + (ulong(eid) * ulong(a.per_expert_scale)) / 2ul + ulong(tr) * ulong(tc_cnt);
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg = uint(sg) & 3u;
    \\  const uint r_loc = r_sg * 32u + uint(lane);
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  const uint r_out0 = tr * 128u;
    \\
    \\  struct DnLoopTg { half x[2][16][136]; half w[8][16][36]; };
    \\  union DnTg      { DnLoopTg lp; float y[2][8][128]; };
    \\  threadgroup DnTg tg;
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 16u) {
    \\    const uint rn = min(16u, count - r0);
    \\    const bool do_m1 = (rn > 8u);
    \\    const uint load_rows = do_m1 ? 16u : 8u;
    \\
    \\    simdgroup_matrix<float, 8, 8> acc[2][4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint ni = 0u; ni < 4u; ++ni) {
    \\      acc[0][ni] = simdgroup_matrix<float, 8, 8>(0.0f);
    \\      if (do_m1) acc[1][ni] = simdgroup_matrix<float, 8, 8>(0.0f);
    \\    }
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\      const uint tc = tc_base + k_half;
    \\      if (tc < tc_cnt) {
    \\        for (uint r = 0u; r < load_rows; ++r) {
    \\          tg.lp.x[k_half][r][r_loc] = (r < rn) ? act_rot[ulong(first + r0 + r) * ulong(a.inter) + tc * 128u + r_loc] : half(0.0h);
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tc < tc_cnt) {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        trellis_ring128_mma_tile(w2_e + sg_idx * sg_words, tg.lp.x[k_half], tg.lp.w[sg], cpt_lut12, nw, a.state_bits, a.cb, lane, do_m1, s2_e[tc], acc);
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    const uint n_m = do_m1 ? 2u : 1u;
    \\    for (uint mi = 0u; mi < n_m; ++mi) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint ni = 0u; ni < 4u; ++ni) {
    \\        simdgroup_store(acc[mi][ni], &tg.y[k_half][0][r_sg * 32u + ni * 8u], 128u, ulong2(0, 0), false);
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      const uint r_sub = uint(sg);
    \\      const uint r = mi * 8u + r_sub;
    \\      if (r < rn) {
    \\        float4 v = float4(tg.y[0][r_sub][lane +  0u] + tg.y[1][r_sub][lane +  0u],
    \\                          tg.y[0][r_sub][lane + 32u] + tg.y[1][r_sub][lane + 32u],
    \\                          tg.y[0][r_sub][lane + 64u] + tg.y[1][r_sub][lane + 64u],
    \\                          tg.y[0][r_sub][lane + 96u] + tg.y[1][r_sub][lane + 96u]);
    \\        if (a.rot_l != 0u) {
    \\          fwht128_simd4(v, lane);
    \\          v.x *= signs_l2[r_out0 + lane +  0u];
    \\          v.y *= signs_l2[r_out0 + lane + 32u];
    \\          v.z *= signs_l2[r_out0 + lane + 64u];
    \\          v.w *= signs_l2[r_out0 + lane + 96u];
    \\        }
    \\        device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
    \\        dst[lane +  0u] = bfloat(v.x);
    \\        dst[lane + 32u] = bfloat(v.y);
    \\        dst[lane + 64u] = bfloat(v.z);
    \\        dst[lane + 96u] = bfloat(v.w);
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\}
    \\
    \\// Lightweight per-layer routing telemetry tally for DynaMoE controller.
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dynamoe_tally(
    \\    const device uint*  slots  [[buffer(0)]],
    \\    const device uint*  nslots [[buffer(1)]],
    \\    device atomic_uint* tally  [[buffer(2)]],
    \\    constant TallyArgs& a      [[buffer(3)]],
    \\    uint tid                   [[thread_index_in_threadgroup]])
    \\{
    \\  const uint n = nslots[0];
    \\  for (uint i = tid; i < n; i += 256u) {
    \\    const uint eid = slots[3u * i + 0u];
    \\    const uint cnt = slots[3u * i + 2u];
    \\    if (eid < a.experts && cnt > 0u) {
    \\      atomic_fetch_add_explicit(&tally[a.layer * a.experts + eid], cnt, memory_order_relaxed);
    \\    }
    \\  }
    \\}
;

const SpinLock = struct {
    state: std.atomic.Value(u32) = .init(0),
    pub fn lock(s: *SpinLock) void {
        while (s.state.swap(1, .acquire) != 0) std.atomic.spinLoopHint();
    }
    pub fn unlock(s: *SpinLock) void {
        s.state.store(0, .release);
    }
};

const ColdShard = struct {
    file: mtl.MappedFile,
    buf: mtl.Buffer,
};

const HiLayerFile = struct {
    fd: c_int = -1,
    payload_offset: u64 = 0,
    expert_stride: u64 = SLOT_BYTES,
    num_experts: u32 = 0,
};

const PoolSlot = struct {
    in_use: bool = false,
    layer: u16 = 0,
    expert: u16 = 0,
    last_touch_step: u64 = 0,
    pin_until_step: u64 = 0,
};

const SwapJob = struct {
    layer: u16,
    expert: u16,
    staging_slot: u32,
    victim_slot: u32, // invalid if filling a free active slot
    ok: bool = false,
};

const INVALID_SLOT: u32 = 0xFFFFFFFF;

fn splitmix64Next(st: *u64) u64 {
    st.* +%= 0x9E3779B97F4A7C15;
    var z = st.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

pub fn fillSigns(seed: u64, dst: []f32) void {
    var st = seed;
    var bits: u64 = 0;
    for (dst, 0..) |*out, i| {
        if ((i & 63) == 0) bits = splitmix64Next(&st);
        out.* = if (((bits >> @intCast(i & 63)) & 1) != 0) 1.0 else -1.0;
    }
}

pub fn fillCptLut12(dst: []f16) void {
    std.debug.assert(dst.len == 4096);
    for (0..4096) |s| {
        const st16: u16 = @as(u16, @intCast(s)) << 4;
        dst[s] = @floatFromInt(sioq.cptEvalI8(st16));
    }
}

pub fn hasPop25Pack(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    for ([_][]const u8{ "moe_pop25-00000.sioq", "moe_pop25.sioq" }) |name| {
        const p = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(p);
        _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch continue;
        return true;
    }
    return false;
}

fn parseLayerAndProj(name: []const u8) ?struct { layer: u32, proj: u8 } {
    // Expected: "layers.{L}.ffn.experts.{w1|w3|w2}" or "model.layers.{L}.ffn.experts.{w1|w3|w2}"
    const needle = "layers.";
    const pos = std.mem.indexOf(u8, name, needle) orelse return null;
    const rest = name[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "ffn.experts.w1")) return .{ .layer = layer, .proj = 0 };
    if (std.mem.eql(u8, tail, "ffn.experts.w3")) return .{ .layer = layer, .proj = 1 };
    if (std.mem.eql(u8, tail, "ffn.experts.w2")) return .{ .layer = layer, .proj = 2 };
    return null;
}

fn slotPtrs(pool_gpu_addr: u64, slot: u32) ExpertPtrs {
    const base = pool_gpu_addr + @as(u64, slot) * @as(u64, SLOT_BYTES);
    return .{
        .w1p = base + OFF_W1P,
        .w1s = base + OFF_W1S,
        .w3p = base + OFF_W3P,
        .w3s = base + OFF_W3S,
        .w2p = base + OFF_W2P,
        .w2s = base + OFF_W2S,
    };
}

fn parseModeEnv() Mode {
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_MODE") orelse return .adaptive;
    const s = std.mem.span(raw);
    if (std.ascii.eqlIgnoreCase(s, "off") or std.mem.eql(u8, s, "0")) return .off;
    if (std.ascii.eqlIgnoreCase(s, "static")) return .static;
    return .adaptive;
}

fn parseHotGibEnv(device: mtl.Device) u64 {
    if (std.c.getenv("TF_DSV41_DYNAMOE_HOT_GIB")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(u64, s, 10)) |v| return v else |_| {}
    }
    // Default: 32 GiB on <=256 GB Macs, 64 GiB on 512 GB Macs.
    const ws_gib = device.maxWorkingSet() >> 30;
    return if (ws_gib > 300) 64 else 32;
}

pub const DynaMoE = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    num_layers: u32,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
    swiglu_limit: f32,
    mode: Mode,

    // Cold POP25 SIOQ0001 shards (zero-copy mmap -> MTLBuffer)
    cold_shards: []ColdShard,
    cold_weights_sha256: [32]u8,
    cold_total_bytes: u64,
    layers: []LayerViews,
    signs_buf: mtl.Buffer,
    cpt_lut12: mtl.Buffer,

    // Scratch buffers for cold POP25 forward (growable up to prompt chunk rows)
    x_rot: mtl.Buffer,
    act_rot: mtl.Buffer,
    scratch_max_rows: u32,

    // Routing tally buffer [num_layers * num_experts] u32
    tally_buf: mtl.Buffer,

    // Compiled Metal 4.1 POP25 + MMA + tally pipelines
    p_fwht_x: mtl.Pipeline,
    p_up: mtl.Pipeline,
    p_up_mma: mtl.Pipeline,
    p_down: mtl.Pipeline,
    p_down_mma: mtl.Pipeline,
    p_tally: mtl.Pipeline,

    // Hot lossless MXFP4 SIOQHI01 companion + single fixed wired MTLBuffer pool
    hi_files: [MAX_LAYERS]HiLayerFile = @splat(.{}),
    has_hi: bool = false,
    hot_pool: ?mtl.Buffer = null,
    hot_pool_gpu_addr: u64 = 0,
    total_slots: u32 = 0,
    active_slots: u32 = 0,
    slots: []PoolSlot = &.{},
    expert_to_slot: []u32 = &.{}, // [num_layers * num_experts] -> slot idx or INVALID_SLOT
    layer_hot_count: [MAX_LAYERS]u32 = @splat(0),
    sens_score: []f32 = &.{},
    ewma: []f32 = &.{},
    hit_streak: []u16 = &.{},
    inflight: []bool = &.{},

    // Async F_NOCACHE pread worker state
    stop_flag: std.atomic.Value(bool) = .init(false),
    workers: [2]?std.Thread = .{ null, null },
    q_lock: SpinLock = .{},
    req_q: [Q_CAP]SwapJob = undefined,
    req_head: usize = 0,
    req_tail: usize = 0,
    done_q: [Q_CAP]SwapJob = undefined,
    done_head: usize = 0,
    done_tail: usize = 0,
    free_staging: [STAGING_SLOTS]u32 = undefined,
    free_staging_len: u32 = 0,

    // Stats
    step: u64 = 0,
    total_routed: u64 = 0,
    total_hits: u64 = 0,
    promotions: u64 = 0,
    evictions: u64 = 0,
    pread_errors: u64 = 0,

    pub fn open(
        a: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        dir: []const u8,
        c: *const Config,
        model_layers: []weights_mod.Layer,
    ) !*DynaMoE {
        if ((c.hidden & 127) != 0 or (c.expert_width & 127) != 0) return error.BadExpertShape;
        if (c.layers > MAX_LAYERS or c.experts > MAX_EXPERTS) return error.BadExpertShape;

        const dm = try a.create(DynaMoE);
        errdefer a.destroy(dm);

        // 1. Open and validate shard 0 of moe_pop25-*.sioq (or moe_pop25.sioq)
        const multi_p0 = try std.fs.path.joinZ(a, &.{ dir, "moe_pop25-00000.sioq" });
        defer a.free(multi_p0);
        const single_p0 = try std.fs.path.joinZ(a, &.{ dir, "moe_pop25.sioq" });
        defer a.free(single_p0);
        const is_multi = blk: {
            _ = std.Io.Dir.cwd().statFile(io, multi_p0, .{}) catch break :blk false;
            break :blk true;
        };
        const p0_z = if (is_multi) multi_p0 else single_p0;
        const map0 = try mtl.MappedFile.open(p0_z);
        errdefer map0.deinit();
        if (map0.size < @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
        var hdr0: sioq.FileHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr0), map0.bytes[0..@sizeOf(sioq.FileHeader)]);
        if (hdr0.magic != sioq.MAGIC_V9 or hdr0.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
        if (hdr0.version_major < sioq.VERSION_MAJOR_V8 or hdr0.version_major > sioq.VERSION_MAJOR_V9) return error.Unsupported;
        if (computeHeaderCrc(&hdr0) != hdr0.header_crc32) return error.BadCrc;
        if (hdr0.shard_count == 0 or hdr0.shard_count > sioq.MAX_SHARDS) return error.BadSioqHeader;

        const n_shards: usize = hdr0.shard_count;
        const cold_shards = try a.alloc(ColdShard, n_shards);
        errdefer a.free(cold_shards);
        var opened_shards: usize = 0;
        errdefer for (cold_shards[0..opened_shards]) |s| {
            s.buf.deinit();
            s.file.deinit();
        };

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        var total_cold: u64 = 0;
        {
            const buf0 = try device.bufferNoCopy(map0.bytes.ptr, map0.bytes.len, opts);
            cold_shards[0] = .{ .file = map0, .buf = buf0 };
            opened_shards = 1;
            total_cold += map0.bytes.len;
        }
        for (1..n_shards) |si| {
            const name = try std.fmt.allocPrintSentinel(a, "{s}/moe_pop25-{d:0>5}.sioq", .{ dir, si }, 0);
            defer a.free(name);
            const mf = try mtl.MappedFile.open(name);
            errdefer mf.deinit();
            if (mf.size < @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
            var sh: sioq.FileHeader = undefined;
            @memcpy(std.mem.asBytes(&sh), mf.bytes[0..@sizeOf(sioq.FileHeader)]);
            if (sh.magic != sioq.MAGIC_V9 or sh.shard_index != si or computeHeaderCrc(&sh) != sh.header_crc32)
                return error.BadSioqHeader;
            const b = try device.bufferNoCopy(mf.bytes.ptr, mf.bytes.len, opts);
            cold_shards[si] = .{ .file = mf, .buf = b };
            opened_shards += 1;
            total_cold += mf.bytes.len;
        }

        // 2. Parse authoritative shard-0 TensorDesc table
        const layer_views = try a.alloc(LayerViews, c.layers);
        errdefer a.free(layer_views);
        const seen = try a.alloc([3]bool, c.layers);
        defer a.free(seen);
        @memset(seen, .{ false, false, false });

        const desc_sz = @sizeOf(sioq.TensorDesc);
        const table_end = hdr0.tensor_table_offset + @as(u64, hdr0.tensor_count) * desc_sz;
        if (table_end > cold_shards[0].file.size) return error.BadSioqHeader;
        for (0..hdr0.tensor_count) |ti| {
            var d: sioq.TensorDesc = undefined;
            const doff: usize = @intCast(hdr0.tensor_table_offset + @as(u64, ti) * desc_sz);
            @memcpy(std.mem.asBytes(&d), cold_shards[0].file.bytes[doff..][0..desc_sz]);
            const lp = parseLayerAndProj(d.nameSlice()) orelse continue;
            if (lp.layer >= c.layers) continue;
            const is_trellis = (d.tier == @intFromEnum(sioq.Tier.trellis_i8));
            const is_prq = (d.tier == @intFromEnum(sioq.Tier.prq_i8));
            if (!is_trellis and !is_prq) return error.Unsupported;
            if (d.rotation != SIOQ_ROT_H128 and d.rotation != SIOQ_ROT_NONE) return error.Unsupported;
            if (is_trellis) {
                if (d.codebook != @intFromEnum(sioq.Codebook.pop25) and d.codebook != @intFromEnum(sioq.Codebook.cpt_i8))
                    return error.Unsupported;
                if (d.scale_mode != @intFromEnum(sioq.ScaleMode.tile128_fp16)) return error.Unsupported;
                if (d.state_bits != 12 and d.state_bits != 16) return error.Unsupported;
            } else {
                if (d.scale_mode != @intFromEnum(sioq.ScaleMode.hi_row_f16)) return error.Unsupported;
            }
            if (d.shard_index >= n_shards or d.num_experts != c.experts) return error.BadSioqHeader;
            const want_rows: u32 = if (lp.proj == 2) c.hidden else c.expert_width;
            const want_cols: u32 = if (lp.proj == 2) c.expert_width else c.hidden;
            if (d.rows != want_rows or d.cols != want_cols) return error.BadExpertShape;
            const tv = TensorView{
                .shard_idx = d.shard_index,
                .data_off = @intCast(d.data_offset),
                .scale_off = @intCast(d.scale_offset),
                .per_expert_data = @intCast(d.data_bytes / d.num_experts),
                .per_expert_scale = @intCast(d.scale_bytes / d.num_experts),
                .tier = d.tier,
                .codebook = d.codebook,
                .rotation = d.rotation,
                .tensor_flags = d.reserved[0],
                .rate_q4 = if (is_prq and d.rate_q4 == 0) 8 else d.rate_q4,
                .state_bits = d.state_bits,
                .rot_seed_left = d.rot_seed_left,
                .rot_seed_right = d.rot_seed_right,
            };
            switch (lp.proj) {
                0 => layer_views[lp.layer].w1 = tv,
                1 => layer_views[lp.layer].w3 = tv,
                2 => layer_views[lp.layer].w2 = tv,
                else => unreachable,
            }
            seen[lp.layer][lp.proj] = true;
        }
        for (0..c.layers) |li| {
            if (!seen[li][0] or !seen[li][1] or !seen[li][2]) return error.MissingTensor;
            const w1_rot = hasRotation(layer_views[li].w1);
            const w3_rot = hasRotation(layer_views[li].w3);
            if (w1_rot != w3_rot) return error.BadSioqHeader;
            if (w1_rot and layer_views[li].w1.rot_seed_right != layer_views[li].w3.rot_seed_right) return error.BadSioqHeader;
        }

        // 3. Precompute deterministic SplitMix64 FWHT-128 sign buffers
        const per_layer_floats: usize = @as(usize, c.hidden) * 2 + @as(usize, c.expert_width) * 3;
        const signs_bytes: usize = @as(usize, c.layers) * per_layer_floats * @sizeOf(f32);
        const signs_buf = try device.buffer(signs_bytes, mtl.ResourceOptions.shared);
        errdefer signs_buf.deinit();
        const signs_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, signs_buf.contents()[0..signs_bytes]));
        for (0..c.layers) |li| {
            const w1_rot = hasRotation(layer_views[li].w1);
            const w3_rot = hasRotation(layer_views[li].w3);
            const w2_rot = hasRotation(layer_views[li].w2);
            var cur = li * per_layer_floats;
            layer_views[li].signs_r_in_off = cur * @sizeOf(f32);
            if (w1_rot) {
                fillSigns(layer_views[li].w1.rot_seed_right, signs_f32[cur..][0..c.hidden]);
            } else {
                @memset(signs_f32[cur..][0..c.hidden], 1.0);
            }
            cur += c.hidden;

            layer_views[li].signs_l_w1_off = cur * @sizeOf(f32);
            if (layer_views[li].w1.tier == @intFromEnum(sioq.Tier.trellis_i8) and w1_rot) {
                fillSigns(layer_views[li].w1.rot_seed_left, signs_f32[cur..][0..c.expert_width]);
            } else {
                @memset(signs_f32[cur..][0..c.expert_width], 1.0);
            }
            cur += c.expert_width;

            layer_views[li].signs_l_w3_off = cur * @sizeOf(f32);
            if (layer_views[li].w3.tier == @intFromEnum(sioq.Tier.trellis_i8) and w3_rot) {
                fillSigns(layer_views[li].w3.rot_seed_left, signs_f32[cur..][0..c.expert_width]);
            } else {
                @memset(signs_f32[cur..][0..c.expert_width], 1.0);
            }
            cur += c.expert_width;

            layer_views[li].signs_r_w2_off = cur * @sizeOf(f32);
            if (w2_rot) {
                fillSigns(layer_views[li].w2.rot_seed_right, signs_f32[cur..][0..c.expert_width]);
            } else {
                @memset(signs_f32[cur..][0..c.expert_width], 1.0);
            }
            cur += c.expert_width;

            layer_views[li].signs_l_w2_off = cur * @sizeOf(f32);
            if (layer_views[li].w2.tier == @intFromEnum(sioq.Tier.trellis_i8) and w2_rot) {
                fillSigns(layer_views[li].w2.rot_seed_left, signs_f32[cur..][0..c.hidden]);
            } else {
                @memset(signs_f32[cur..][0..c.hidden], 1.0);
            }
        }

        // 4. Scratch, CPT_LUT12 (8 KiB), and telemetry buffers
        const cpt_lut12 = try device.buffer(4096 * @sizeOf(f16), mtl.ResourceOptions.shared);
        errdefer cpt_lut12.deinit();
        fillCptLut12(cpt_lut12.slice(f16, 4096));

        const init_rows: u32 = 256;
        const x_rot = try device.buffer(@as(usize, init_rows) * c.hidden * 2, mtl.ResourceOptions.private);
        errdefer x_rot.deinit();
        const act_rot = try device.buffer(@as(usize, init_rows) * c.topk * c.expert_width * 2, mtl.ResourceOptions.private);
        errdefer act_rot.deinit();
        const tally_bytes = @as(usize, c.layers) * c.experts * @sizeOf(u32);
        const tally_buf = try device.buffer(@max(tally_bytes, 256), mtl.ResourceOptions.shared);
        errdefer tally_buf.deinit();
        @memset(tally_buf.contents()[0..tally_bytes], 0);

        // 5. Compile Metal 4.1 POP25 + MMA + tally pipelines
        const lib = try mtl.Library.fromSource(device, metal_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const p_fwht_x = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_fwht_x", false);
        errdefer p_fwht_x.deinit();
        const p_up = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up", false);
        errdefer p_up.deinit();
        const p_up_mma = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up_mma", false);
        errdefer p_up_mma.deinit();
        const p_down = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down", false);
        errdefer p_down.deinit();
        const p_down_mma = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down_mma", false);
        errdefer p_down_mma.deinit();
        const p_tally = try mtl.Pipeline.init(device, lib, "tf_dsv41_dynamoe_tally", false);
        errdefer p_tally.deinit();

        dm.* = .{
            .a = a,
            .device = device,
            .num_layers = c.layers,
            .num_experts = c.experts,
            .hidden = c.hidden,
            .inter = c.expert_width,
            .topk = c.topk,
            .swiglu_limit = c.swiglu_limit,
            .mode = parseModeEnv(),
            .cold_shards = cold_shards,
            .cold_weights_sha256 = hdr0.weights_sha256,
            .cold_total_bytes = total_cold,
            .layers = layer_views,
            .signs_buf = signs_buf,
            .cpt_lut12 = cpt_lut12,
            .x_rot = x_rot,
            .act_rot = act_rot,
            .scratch_max_rows = init_rows,
            .tally_buf = tally_buf,
            .p_fwht_x = p_fwht_x,
            .p_up = p_up,
            .p_up_mma = p_up_mma,
            .p_down = p_down,
            .p_down_mma = p_down_mma,
            .p_tally = p_tally,
        };

        // 6. Optional SIOQHI01 hot lossless MXFP4 companion + fixed wired MTLBuffer pool
        if (dm.mode != .off) {
            try dm.initHotCompanion(dir, model_layers);
        }

        const cold_codec: []const u8 = if (dm.layers[0].w1.tier == @intFromEnum(sioq.Tier.prq_i8))
            "PRQ-I8"
        else if (dm.layers[0].w1.codebook == @intFromEnum(sioq.Codebook.cpt_i8))
            (if (!hasRotation(dm.layers[0].w1)) "CPT-I8/CurveTQ" else "CPT-I8")
        else if (!hasRotation(dm.layers[0].w1))
            "POP25/CurveTQ"
        else
            "POP25";
        std.log.info(
            "dsv41 sioq-dynamoe: cold {s} ({d} shards, {d} MiB zero-copy, rate_q4={d}, state={d}b) | hot MXFP4 mode={s} ({d} active + {d} staging slots, {d} MiB fixed pool)",
            .{
                cold_codec,
                dm.cold_shards.len,
                dm.cold_total_bytes >> 20,
                dm.layers[0].w1.rate_q4,
                dm.layers[0].w1.state_bits,
                @tagName(dm.mode),
                dm.active_slots,
                if (dm.total_slots > dm.active_slots) dm.total_slots - dm.active_slots else 0,
                (@as(u64, dm.total_slots) * SLOT_BYTES) >> 20,
            },
        );
        return dm;
    }

    fn initHotCompanion(dm: *DynaMoE, dir: []const u8, model_layers: []weights_mod.Layer) !void {
        const hot_gib = parseHotGibEnv(dm.device);
        if (hot_gib == 0) {
            dm.mode = .off;
            return;
        }
        // Probe hot_mxfp4/layer_00.sioqhi
        const p0 = try std.fmt.allocPrintSentinel(dm.a, "{s}/hot_mxfp4/layer_00.sioqhi", .{dir}, 0);
        defer dm.a.free(p0);
        const fd0 = posix_c.open(p0, O_RDONLY);
        if (fd0 < 0) {
            dm.mode = .off;
            return;
        }
        _ = posix_c.close(fd0);

        // Open and strictly validate every layer's SIOQHI01 companion with F_NOCACHE
        for (0..dm.num_layers) |li| {
            const lp = try std.fmt.allocPrintSentinel(dm.a, "{s}/hot_mxfp4/layer_{d:0>2}.sioqhi", .{ dir, li }, 0);
            defer dm.a.free(lp);
            const fd = posix_c.open(lp, O_RDONLY);
            if (fd < 0) return error.MissingHotCompanion;
            _ = posix_c.fcntl(fd, F_NOCACHE, @as(c_int, 1));
            const hdr = validateHiHeaderFd(fd, dm.cold_weights_sha256) catch |err| {
                _ = posix_c.close(fd);
                return err;
            };
            if (hdr.hot_tier != @intFromEnum(sioq.Tier.mxfp4) or
                hdr.companion_kind != @intFromEnum(sioq.HiCompanionKind.full_replace) or
                hdr.expert_stride != SLOT_BYTES or
                hdr.num_experts != dm.num_experts)
            {
                _ = posix_c.close(fd);
                return error.BadHotCompanion;
            }
            dm.hi_files[li] = .{
                .fd = fd,
                .payload_offset = hdr.payload_offset,
                .expert_stride = hdr.expert_stride,
                .num_experts = hdr.num_experts,
            };
        }
        dm.has_hi = true;

        const n_total: usize = @as(usize, dm.num_layers) * dm.num_experts;
        dm.expert_to_slot = try dm.a.alloc(u32, n_total);
        @memset(dm.expert_to_slot, INVALID_SLOT);
        dm.sens_score = try dm.a.alloc(f32, n_total);
        @memset(dm.sens_score, 1.0);
        dm.ewma = try dm.a.alloc(f32, n_total);
        @memset(dm.ewma, 0.0);
        dm.hit_streak = try dm.a.alloc(u16, n_total);
        @memset(dm.hit_streak, 0);
        dm.inflight = try dm.a.alloc(bool, n_total);
        @memset(dm.inflight, false);

        // Optional SIQSENS1 sensitivity table for initial pre-warm ordering
        dm.loadSensitivity(dir);

        // Allocate ONE fixed wired MTLBuffer hot pool
        const max_possible: u32 = @intCast(@min(
            (hot_gib * (1024 * 1024 * 1024)) / SLOT_BYTES,
            n_total,
        ));
        if (max_possible < dm.num_layers) {
            dm.mode = .off;
            return;
        }
        const staging: u32 = if (dm.mode == .adaptive and max_possible > STAGING_SLOTS + dm.num_layers * MIN_LAYER_FLOOR)
            STAGING_SLOTS
        else
            0;
        dm.total_slots = max_possible;
        dm.active_slots = max_possible - staging;
        dm.slots = try dm.a.alloc(PoolSlot, dm.total_slots);
        @memset(dm.slots, .{});

        const pool_bytes: usize = @as(usize, dm.total_slots) * SLOT_BYTES;
        const pool_buf = try dm.device.buffer(pool_bytes, mtl.ResourceOptions.shared);
        dm.hot_pool = pool_buf;
        dm.hot_pool_gpu_addr = pool_buf.gpuAddress();

        for (0..staging) |i| {
            dm.free_staging[i] = dm.active_slots + @as(u32, @intCast(i));
        }
        dm.free_staging_len = staging;

        // Pre-warm top-sensitivity experts across all layers (guaranteed MIN_LAYER_FLOOR per layer)
        try dm.prewarmPool(model_layers);

        // Start 2 async F_NOCACHE pread worker threads in adaptive mode
        if (dm.mode == .adaptive and staging > 0) {
            for (0..dm.workers.len) |wi| {
                dm.workers[wi] = try std.Thread.spawn(.{}, workerMain, .{dm});
            }
        }
    }

    fn loadSensitivity(dm: *DynaMoE, dir: []const u8) void {
        const sp = std.fmt.allocPrintSentinel(dm.a, "{s}/sensitivity.siqsens", .{dir}, 0) catch return;
        defer dm.a.free(sp);
        const fd = posix_c.open(sp, O_RDONLY);
        if (fd < 0) return;
        defer _ = posix_c.close(fd);
        var hdr_buf: [64]u8 = undefined;
        if (posix_c.pread(fd, &hdr_buf, hdr_buf.len, 0) != hdr_buf.len) return;
        const hdr = validateSensHeader(&hdr_buf) catch return;
        if (hdr.num_model_layers != dm.num_layers or hdr.num_experts != dm.num_experts) return;
        const bytes = std.mem.sliceAsBytes(dm.sens_score);
        // SPEC.md §7.3: data_offset holds [L] FP32 layer_psi followed by [L][E] FP32 expert sensitivities.
        const exp_off: i64 = @intCast(hdr.data_offset + @as(u64, dm.num_layers) * @sizeOf(f32));
        if (posix_c.pread(fd, bytes.ptr, bytes.len, exp_off) != @as(isize, @intCast(bytes.len))) {
            @memset(dm.sens_score, 1.0);
        }
    }

    fn prewarmPool(dm: *DynaMoE, model_layers: []weights_mod.Layer) !void {
        const pool_ptr = dm.hot_pool.?.contents();
        const per_layer: u32 = dm.active_slots / dm.num_layers;
        var next_slot: u32 = 0;

        const Pair = struct { e: u32, s: f32 };
        const order = try dm.a.alloc(Pair, dm.num_experts);
        defer dm.a.free(order);

        for (0..dm.num_layers) |li| {
            for (0..dm.num_experts) |ei| {
                order[ei] = .{ .e = @intCast(ei), .s = dm.sens_score[li * dm.num_experts + ei] };
            }
            std.mem.sort(Pair, order, {}, struct {
                fn gt(_: void, a: Pair, b: Pair) bool {
                    return a.s > b.s;
                }
            }.gt);

            const want = @min(per_layer, dm.num_experts);
            const tbl = model_layers[li].table.slice(ExpertPtrs, dm.num_experts);
            const hf = dm.hi_files[li];
            for (0..want) |k| {
                if (next_slot >= dm.active_slots) break;
                const ei = order[k].e;
                const dst = pool_ptr + @as(usize, next_slot) * SLOT_BYTES;
                const foff: i64 = @intCast(hf.payload_offset + @as(u64, ei) * hf.expert_stride);
                if (posix_c.pread(hf.fd, dst, SLOT_BYTES, foff) != @as(isize, @intCast(SLOT_BYTES))) {
                    dm.pread_errors += 1;
                    continue;
                }
                dm.slots[next_slot] = .{
                    .in_use = true,
                    .layer = @intCast(li),
                    .expert = @intCast(ei),
                    .last_touch_step = 0,
                    .pin_until_step = GRACE_STEPS,
                };
                dm.expert_to_slot[li * dm.num_experts + ei] = next_slot;
                dm.layer_hot_count[li] += 1;
                tbl[ei] = slotPtrs(dm.hot_pool_gpu_addr, next_slot);
                next_slot += 1;
            }
        }
    }

    fn workerMain(dm: *DynaMoE) void {
        const pool_ptr = dm.hot_pool.?.contents();
        while (!dm.stop_flag.load(.acquire)) {
            var job: SwapJob = undefined;
            var got = false;
            dm.q_lock.lock();
            if (dm.req_head != dm.req_tail) {
                job = dm.req_q[dm.req_head & Q_MASK];
                dm.req_head += 1;
                got = true;
            }
            dm.q_lock.unlock();

            if (!got) {
                _ = posix_c.usleep(250);
                continue;
            }

            const hf = dm.hi_files[job.layer];
            const dst = pool_ptr + @as(usize, job.staging_slot) * SLOT_BYTES;
            const foff: i64 = @intCast(hf.payload_offset + @as(u64, job.expert) * hf.expert_stride);
            const nr = posix_c.pread(hf.fd, dst, SLOT_BYTES, foff);
            job.ok = (nr == @as(isize, @intCast(SLOT_BYTES)));

            dm.q_lock.lock();
            dm.done_q[dm.done_tail & Q_MASK] = job;
            dm.done_tail += 1;
            dm.q_lock.unlock();
        }
    }

    /// Append all zero-copy cold shards + fixed hot pool + sign/LUT/tally buffers for ResidencySet pinning.
    pub fn collectBuffers(dm: *const DynaMoE, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (dm.cold_shards) |s| try out.append(a, s.buf);
        try out.append(a, dm.signs_buf);
        try out.append(a, dm.cpt_lut12);
        try out.append(a, dm.tally_buf);
        if (dm.hot_pool) |hp| try out.append(a, hp);
    }

    /// Ensure cold scratch buffers hold at least `rows` tokens (reallocated lazily on large prefill chunks).
    pub fn ensureScratch(dm: *DynaMoE, rows: u32) !void {
        if (rows <= dm.scratch_max_rows) return;
        const cap = std.mem.alignForward(u32, rows, 256);
        const new_x = try dm.device.buffer(@as(usize, cap) * dm.hidden * 2, mtl.ResourceOptions.private);
        errdefer new_x.deinit();
        const new_a = try dm.device.buffer(@as(usize, cap) * dm.topk * dm.inter * 2, mtl.ResourceOptions.private);
        dm.x_rot.deinit();
        dm.act_rot.deinit();
        dm.x_rot = new_x;
        dm.act_rot = new_a;
        dm.scratch_max_rows = cap;
    }

    pub fn useColdResources(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32) void {
        const lv = &dm.layers[layer];
        var ids: [7]mtl.objc.Id = undefined;
        var n: usize = 0;
        const cand = [_]mtl.Buffer{
            dm.cold_shards[lv.w1.shard_idx].buf,
            dm.cold_shards[lv.w3.shard_idx].buf,
            dm.cold_shards[lv.w2.shard_idx].buf,
            dm.signs_buf,
            dm.cpt_lut12,
        };
        for (cand) |b| {
            var dup = false;
            for (ids[0..n]) |id| if (id == b.id) {
                dup = true;
                break;
            };
            if (!dup) {
                ids[n] = b.id;
                n += 1;
            }
        }
        if (dm.hot_pool) |hp| {
            ids[n] = hp.id;
            n += 1;
        }
        e.useResources(ids[0..n], mtl.ResourceUsage.read);
    }

    pub fn encodeTally(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32, slots: experts_mod.Ref, nslots: experts_mod.Ref) void {
        if (!dm.has_hi or dm.mode != .adaptive or layer >= dm.num_layers) return;
        e.setPipeline(dm.p_tally);
        e.setBuffer(slots.buf, slots.off, 0);
        e.setBuffer(nslots.buf, nslots.off, 1);
        e.setBuffer(dm.tally_buf, 0, 2);
        e.setValue(TallyArgs{ .layer = layer, .experts = dm.num_experts }, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn needsFwhtX(dm: *const DynaMoE, layer: u32) bool {
        return hasRotation(dm.layers[layer].w1);
    }

    pub fn encodeFwhtX(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32, hn2: experts_mod.Ref, rows: u32) void {
        if (!dm.needsFwhtX(layer)) return;
        const lv = &dm.layers[layer];
        e.setPipeline(dm.p_fwht_x);
        e.setBuffer(hn2.buf, hn2.off, 0);
        e.setBuffer(dm.signs_buf, lv.signs_r_in_off, 1);
        e.setBuffer(dm.x_rot, 0, 2);
        e.setValue(FwhtArgs{
            .rows = rows,
            .hidden = dm.hidden,
            .use_rot = 1,
        }, 3);
        e.dispatchGroups(mtl.Size.of(dm.hidden / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn encodeUp(
        dm: *const DynaMoE,
        e: mtl.ComputeEncoder,
        layer: u32,
        table: mtl.Buffer,
        route: experts_mod.Route,
        hn2: experts_mod.Ref,
        rows: u32,
        allow_mma: bool,
    ) void {
        const lv = &dm.layers[layer];
        const w1_rot = hasRotation(lv.w1);
        const w3_rot = hasRotation(lv.w3);
        const w2_rot = hasRotation(lv.w2);
        const use_bf16_x = !dm.needsFwhtX(layer);
        const max_slots = @min(dm.num_experts, rows * dm.topk);
        const can_mma = allow_mma and rows >= 8 and
            lv.w1.tier == @intFromEnum(sioq.Tier.trellis_i8) and
            lv.w3.tier == @intFromEnum(sioq.Tier.trellis_i8);
        const base_args = UpArgs{
            .hidden = dm.hidden,
            .inter = dm.inter,
            .experts = dm.num_experts,
            .topk = dm.topk,
            .rate_q4_w1 = lv.w1.rate_q4,
            .rate_q4_w3 = lv.w3.rate_q4,
            .state_bits = lv.w1.state_bits,
            .limit = dm.swiglu_limit,
            .per_expert_data_w1 = lv.w1.per_expert_data,
            .per_expert_data_w3 = lv.w3.per_expert_data,
            .per_expert_scale_w1 = @intCast(lv.w1.per_expert_scale),
            .per_expert_scale_w3 = @intCast(lv.w3.per_expert_scale),
            .tier_w1 = lv.w1.tier,
            .tier_w3 = lv.w3.tier,
            .cb_w1 = lv.w1.codebook,
            .cb_w3 = lv.w3.codebook,
            .rot_l_w1 = if (lv.w1.tier == @intFromEnum(sioq.Tier.trellis_i8) and w1_rot) 1 else 0,
            .rot_l_w3 = if (lv.w3.tier == @intFromEnum(sioq.Tier.trellis_i8) and w3_rot) 1 else 0,
            .rot_r_w2 = if (w2_rot) 1 else 0,
            .state_bits_w3 = lv.w3.state_bits,
            .x_is_bf16 = if (use_bf16_x) 1 else 0,
            .max_count = 0xFFFFFFFF,
        };
        e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.data_off, 0);
        e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.scale_off, 1);
        e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.data_off, 2);
        e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.scale_off, 3);
        if (use_bf16_x) {
            e.setBuffer(hn2.buf, hn2.off, 4);
        } else {
            e.setBuffer(dm.x_rot, 0, 4);
        }
        e.setBuffer(table, 0, 5);
        e.setBuffer(route.slots.buf, route.slots.off, 6);
        e.setBuffer(route.nslots.buf, route.nslots.off, 7);
        e.setBuffer(route.pairs.buf, route.pairs.off, 8);
        e.setBuffer(route.weights.buf, route.weights.off, 9);
        e.setBuffer(dm.signs_buf, lv.signs_l_w1_off, 10);
        e.setBuffer(dm.signs_buf, lv.signs_l_w3_off, 11);
        e.setBuffer(dm.signs_buf, lv.signs_r_w2_off, 12);
        e.setBuffer(dm.act_rot, 0, 13);
        e.setBuffer(dm.cpt_lut12, 0, 15);
        if (can_mma) {
            e.setPipeline(dm.p_up_mma);
            e.setValue(base_args, 14);
            e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
            var tail_args = base_args;
            tail_args.max_count = 7;
            e.setPipeline(dm.p_up);
            e.setValue(tail_args, 14);
            e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(dm.p_up);
            e.setValue(base_args, 14);
            e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        }
    }

    pub fn encodeDown(
        dm: *const DynaMoE,
        e: mtl.ComputeEncoder,
        layer: u32,
        table: mtl.Buffer,
        route: experts_mod.Route,
        eout: experts_mod.Ref,
        rows: u32,
        allow_mma: bool,
    ) void {
        const lv = &dm.layers[layer];
        const w2_rot = hasRotation(lv.w2);
        const max_slots = @min(dm.num_experts, rows * dm.topk);
        const can_mma = allow_mma and rows >= 8 and lv.w2.tier == @intFromEnum(sioq.Tier.trellis_i8);
        const base_args = DownArgs{
            .hidden = dm.hidden,
            .inter = dm.inter,
            .experts = dm.num_experts,
            .topk = dm.topk,
            .rate_q4 = lv.w2.rate_q4,
            .state_bits = lv.w2.state_bits,
            .per_expert_data = lv.w2.per_expert_data,
            .per_expert_scale = @intCast(lv.w2.per_expert_scale),
            .tier = lv.w2.tier,
            .cb = lv.w2.codebook,
            .rot_l = if (lv.w2.tier == @intFromEnum(sioq.Tier.trellis_i8) and w2_rot) 1 else 0,
            .max_count = 0xFFFFFFFF,
        };
        e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.data_off, 0);
        e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.scale_off, 1);
        e.setBuffer(dm.act_rot, 0, 2);
        e.setBuffer(table, 0, 3);
        e.setBuffer(route.slots.buf, route.slots.off, 4);
        e.setBuffer(route.nslots.buf, route.nslots.off, 5);
        e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 6);
        e.setBuffer(eout.buf, eout.off, 7);
        e.setBuffer(dm.cpt_lut12, 0, 9);
        if (can_mma) {
            e.setPipeline(dm.p_down_mma);
            e.setValue(base_args, 8);
            e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
            var tail_args = base_args;
            tail_args.max_count = 7;
            e.setPipeline(dm.p_down);
            e.setValue(tail_args, 8);
            e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(dm.p_down);
            e.setValue(base_args, 8);
            e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        }
    }

    /// Called strictly AFTER `cb.wait()` (zero GPU in-flight access to `model_layers[L].table`).
    /// Commits completed async F_NOCACHE staging swaps atomically and schedules new promotions.
    pub fn stepAndCommit(dm: *DynaMoE, model_layers: []const weights_mod.Layer, is_prefill: bool) void {
        if (!dm.has_hi or dm.mode != .adaptive or dm.hot_pool == null) return;
        dm.step += 1;

        // 1. Commit completed background pread jobs into live GPU ExpertPtrs tables
        while (true) {
            var job: SwapJob = undefined;
            var has = false;
            dm.q_lock.lock();
            if (dm.done_head != dm.done_tail) {
                job = dm.done_q[dm.done_head & Q_MASK];
                dm.done_head += 1;
                has = true;
            }
            dm.q_lock.unlock();
            if (!has) break;

            const idx = @as(usize, job.layer) * dm.num_experts + job.expert;
            dm.inflight[idx] = false;

            if (!job.ok) {
                dm.pread_errors += 1;
                if (dm.free_staging_len < STAGING_SLOTS) {
                    dm.free_staging[dm.free_staging_len] = job.staging_slot;
                    dm.free_staging_len += 1;
                }
                continue;
            }

            // Demote victim slot (if any) back to cold POP25 and recycle its slot as staging
            if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
                const vs = dm.slots[job.victim_slot];
                const vidx = @as(usize, vs.layer) * dm.num_experts + vs.expert;
                if (dm.expert_to_slot[vidx] == job.victim_slot) {
                    dm.expert_to_slot[vidx] = INVALID_SLOT;
                    if (dm.layer_hot_count[vs.layer] > 0) dm.layer_hot_count[vs.layer] -= 1;
                    const vtbl = model_layers[vs.layer].table.slice(ExpertPtrs, dm.num_experts);
                    vtbl[vs.expert] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
                    dm.evictions += 1;
                }
                dm.slots[job.victim_slot].in_use = false;
                if (dm.free_staging_len < STAGING_SLOTS) {
                    dm.free_staging[dm.free_staging_len] = job.victim_slot;
                    dm.free_staging_len += 1;
                }
            }

            // Promote new expert in `job.staging_slot` -> live active hot slot
            if (dm.expert_to_slot[idx] == INVALID_SLOT) {
                dm.slots[job.staging_slot] = .{
                    .in_use = true,
                    .layer = job.layer,
                    .expert = job.expert,
                    .last_touch_step = dm.step,
                    .pin_until_step = dm.step + GRACE_STEPS,
                };
                dm.expert_to_slot[idx] = job.staging_slot;
                dm.layer_hot_count[job.layer] += 1;
                const ntbl = model_layers[job.layer].table.slice(ExpertPtrs, dm.num_experts);
                ntbl[job.expert] = slotPtrs(dm.hot_pool_gpu_addr, job.staging_slot);
                dm.promotions += 1;
            } else if (dm.free_staging_len < STAGING_SLOTS) {
                dm.free_staging[dm.free_staging_len] = job.staging_slot;
                dm.free_staging_len += 1;
            }
        }

        // 2. Read & reset GPU routing tally, update EWMA, pick cold candidates
        const n_total: usize = @as(usize, dm.num_layers) * dm.num_experts;
        const tally: []u32 = @alignCast(std.mem.bytesAsSlice(u32, dm.tally_buf.contents()[0 .. n_total * 4]));
        const decay: f32 = 0.96;

        const Cand = struct { layer: u16, expert: u16, score: f32 };
        var top_cands: [8]Cand = undefined;
        var n_cands: usize = 0;

        for (0..dm.num_layers) |li| {
            const base = li * dm.num_experts;
            for (0..dm.num_experts) |ei| {
                const idx = base + ei;
                const cnt = tally[idx];
                tally[idx] = 0;
                const damped: f32 = if (cnt == 0)
                    0.0
                else if (is_prefill and cnt > 4)
                    2.0 + @sqrt(@as(f32, @floatFromInt(cnt)))
                else
                    @as(f32, @floatFromInt(cnt));
                dm.ewma[idx] = dm.ewma[idx] * decay + damped;

                if (cnt > 0) {
                    dm.total_routed += cnt;
                    const slot = dm.expert_to_slot[idx];
                    if (slot != INVALID_SLOT) {
                        dm.total_hits += cnt;
                        dm.slots[slot].last_touch_step = dm.step;
                        dm.hit_streak[idx] = 0;
                    } else if (!dm.inflight[idx]) {
                        dm.hit_streak[idx] +|= 1;
                        // 2-hit filter suppresses 1-off noise
                        if (dm.hit_streak[idx] >= 2) {
                            const sc = dm.ewma[idx] * dm.sens_score[idx];
                            if (n_cands < top_cands.len) {
                                top_cands[n_cands] = .{ .layer = @intCast(li), .expert = @intCast(ei), .score = sc };
                                n_cands += 1;
                            } else {
                                var min_i: usize = 0;
                                for (1..top_cands.len) |ci| if (top_cands[ci].score < top_cands[min_i].score) {
                                    min_i = ci;
                                };
                                if (sc > top_cands[min_i].score) {
                                    top_cands[min_i] = .{ .layer = @intCast(li), .expert = @intCast(ei), .score = sc };
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Schedule up to `free_staging_len` promotions with 1.5x hysteresis & MIN_LAYER_FLOOR
        for (top_cands[0..n_cands]) |cand| {
            if (dm.free_staging_len == 0) break;
            var best_victim: u32 = INVALID_SLOT;
            var best_vscore: f32 = std.math.inf(f32);
            for (0..dm.total_slots) |si| {
                const s = dm.slots[si];
                if (!s.in_use) continue;
                if (dm.step < s.pin_until_step) continue;
                if (dm.layer_hot_count[s.layer] <= MIN_LAYER_FLOOR) continue;
                const vidx = @as(usize, s.layer) * dm.num_experts + s.expert;
                const vsc = dm.ewma[vidx] * dm.sens_score[vidx];
                if (vsc < best_vscore) {
                    best_vscore = vsc;
                    best_victim = @intCast(si);
                }
            }
            if (best_victim == INVALID_SLOT) break;
            if (cand.score < best_vscore * 1.5) continue;

            const st_slot = dm.free_staging[dm.free_staging_len - 1];
            dm.free_staging_len -= 1;
            const cidx = @as(usize, cand.layer) * dm.num_experts + cand.expert;
            dm.inflight[cidx] = true;
            dm.slots[best_victim].pin_until_step = dm.step + GRACE_STEPS;

            dm.q_lock.lock();
            if (((dm.req_tail -% dm.req_head) < Q_CAP)) {
                dm.req_q[dm.req_tail & Q_MASK] = .{
                    .layer = cand.layer,
                    .expert = cand.expert,
                    .staging_slot = st_slot,
                    .victim_slot = best_victim,
                };
                dm.req_tail += 1;
            } else {
                dm.inflight[cidx] = false;
                dm.free_staging[dm.free_staging_len] = st_slot;
                dm.free_staging_len += 1;
            }
            dm.q_lock.unlock();
        }
    }

    pub fn deinit(dm: *DynaMoE) void {
        dm.stop_flag.store(true, .release);
        for (&dm.workers) |*w| {
            if (w.*) |t| {
                t.join();
                w.* = null;
            }
        }
        if (dm.total_routed > 0) {
            const hit_pct = 100.0 * @as(f64, @floatFromInt(dm.total_hits)) / @as(f64, @floatFromInt(dm.total_routed));
            std.log.info(
                "dsv41 sioq-dynamoe summary: steps={d} hit={d:.1}% ({d}/{d}) prom={d} evict={d} err={d}",
                .{ dm.step, hit_pct, dm.total_hits, dm.total_routed, dm.promotions, dm.evictions, dm.pread_errors },
            );
        }
        for (&dm.hi_files) |*hf| {
            if (hf.fd >= 0) {
                _ = posix_c.close(hf.fd);
                hf.fd = -1;
            }
        }
        if (dm.hot_pool) |hp| hp.deinit();
        if (dm.slots.len > 0) dm.a.free(dm.slots);
        if (dm.expert_to_slot.len > 0) dm.a.free(dm.expert_to_slot);
        if (dm.sens_score.len > 0) dm.a.free(dm.sens_score);
        if (dm.ewma.len > 0) dm.a.free(dm.ewma);
        if (dm.hit_streak.len > 0) dm.a.free(dm.hit_streak);
        if (dm.inflight.len > 0) dm.a.free(dm.inflight);
        dm.p_tally.deinit();
        dm.p_down_mma.deinit();
        dm.p_down.deinit();
        dm.p_up_mma.deinit();
        dm.p_up.deinit();
        dm.p_fwht_x.deinit();
        dm.tally_buf.deinit();
        dm.act_rot.deinit();
        dm.x_rot.deinit();
        dm.cpt_lut12.deinit();
        dm.signs_buf.deinit();
        dm.a.free(dm.layers);
        for (dm.cold_shards) |s| {
            s.buf.deinit();
            s.file.deinit();
        }
        dm.a.free(dm.cold_shards);
        dm.a.destroy(dm);
    }
};

test "dsv41 sioq_dynamoe slot layout and layer parser" {
    try std.testing.expectEqual(@as(usize, 0), SLOT_BYTES % sioq.HI_ALIGN_UNIVERSAL);
    try std.testing.expectEqual(@as(usize, 0), SLOT_BYTES % 16384);
    try std.testing.expectEqual(@as(usize, 18_800_640), OFF_W2S + 368_640);
    const p1 = parseLayerAndProj("layers.17.ffn.experts.w1").?;
    try std.testing.expectEqual(@as(u32, 17), p1.layer);
    try std.testing.expectEqual(@as(u8, 0), p1.proj);
    const p2 = parseLayerAndProj("model.layers.39.ffn.experts.w2").?;
    try std.testing.expectEqual(@as(u32, 39), p2.layer);
    try std.testing.expectEqual(@as(u8, 2), p2.proj);
    try std.testing.expect(parseLayerAndProj("layers.0.attn.wq_a.weight") == null);
}

fn cpuFwht128(v: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = v[i + j];
                const b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const inv_sqrt128: f32 = 0.08838834764831845;
    for (v) |*x| x.* *= inv_sqrt128;
}

fn cpuDecodeTrellisRow(sg_ptr: []const u32, lane: usize, nw: usize, s_bits: u5, cb: u32, out: *[128]f32) void {
    var w: [16]u32 = @splat(0);
    var w_off: usize = 0;
    var in_off: usize = 0;
    while (w_off + 4 <= nw) : ({
        w_off += 4;
        in_off += 128;
    }) {
        inline for (0..4) |k| w[w_off + k] = sg_ptr[in_off + lane * 4 + k];
    }
    if (w_off + 2 <= nw) {
        w[w_off + 0] = sg_ptr[in_off + lane * 2 + 0];
        w[w_off + 1] = sg_ptr[in_off + lane * 2 + 1];
        w_off += 2;
        in_off += 64;
    }
    if (w_off + 1 <= nw) w[w_off] = sg_ptr[in_off + lane];

    const pat: [4]u32 = switch (nw) {
        8 => .{ 2, 2, 2, 2 },
        9 => .{ 2, 2, 2, 3 },
        10 => .{ 2, 3, 2, 3 },
        11 => .{ 2, 3, 3, 3 },
        12 => .{ 3, 3, 3, 3 },
        else => .{ 2, 3, 2, 3 },
    };
    const total_bits: u32 = @intCast(nw * 32);
    const s_mask: u32 = (@as(u32, 1) << s_bits) - 1;
    const shift_up: u4 = @intCast(16 - @as(u32, s_bits));
    var end_bit: u32 = 0;
    for (0..32) |g| {
        for (0..4) |j| {
            end_bit += pat[j];
            const bp = total_bits - end_bit;
            const wi: usize = bp >> 5;
            const bo: u5 = @intCast(bp & 31);
            var val: u32 = w[wi] >> bo;
            if (@as(u32, bo) + s_bits > 32) {
                const wi1: usize = if (wi + 1 < nw) wi + 1 else 0;
                val |= w[wi1] << @intCast(32 - @as(u32, bo));
            }
            const st16: u16 = @intCast((val & s_mask) << shift_up);
            out[g * 4 + j] = @floatFromInt(if (cb == 1) sioq.cptEvalI8(st16) else sioq.pop25EvalI8(st16));
        }
    }
}

fn cpuDecodePop25Row(sg_ptr: []const u32, lane: usize, nw: usize, s_bits: u5, out: *[128]f32) void {
    cpuDecodeTrellisRow(sg_ptr, lane, nw, s_bits, @intFromEnum(sioq.Codebook.pop25), out);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

test "dsv41 sioq_dynamoe GPU parity: cold POP25 16-bit rn=1/2/5 + hot skip" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, metal_source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_fwht = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_fwht_x", false);
    defer p_fwht.deinit();
    const p_up = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up", false);
    defer p_up.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();
    const p_tally = try mtl.Pipeline.init(dev, lib, "tf_dsv41_dynamoe_tally", false);
    defer p_tally.deinit();

    const H: u32 = 256;
    const N: u32 = 128;
    const E: u32 = 2;
    const TOPK: u32 = 2;
    const ROWS: u32 = 5;
    const NW: u32 = 10; // POP25_250
    const SBITS: u32 = 16;
    const LIMIT: f32 = 10.0;

    const sg_words: usize = @as(usize, NW) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    const s_up_exp_cnt: usize = (N / 128) * (H / 128);
    const s_dn_exp_cnt: usize = (H / 128) * (N / 128);

    const opts = mtl.ResourceOptions.shared;
    const w1_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(E * s_up_exp_cnt * 2, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(E * s_up_exp_cnt * 2, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(E * s_dn_exp_cnt * 2, opts);
    defer s2_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xD541_0920);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
    for (s1_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.015 + 0.01 * rand.float(f32));
    for (s3_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.015 + 0.01 * rand.float(f32));
    for (s2_buf.slice(f16, E * s_dn_exp_cnt)) |*x| x.* = @floatCast(0.015 + 0.01 * rand.float(f32));

    const signs_r_in = try dev.buffer(H * 4, opts);
    defer signs_r_in.deinit();
    const signs_l1 = try dev.buffer(N * 4, opts);
    defer signs_l1.deinit();
    const signs_l3 = try dev.buffer(N * 4, opts);
    defer signs_l3.deinit();
    const signs_r2 = try dev.buffer(N * 4, opts);
    defer signs_r2.deinit();
    const signs_l2 = try dev.buffer(H * 4, opts);
    defer signs_l2.deinit();
    fillSigns(0x1111, signs_r_in.slice(f32, H));
    fillSigns(0x2222, signs_l1.slice(f32, N));
    fillSigns(0x3333, signs_l3.slice(f32, N));
    fillSigns(0x4444, signs_r2.slice(f32, N));
    fillSigns(0x5555, signs_l2.slice(f32, H));

    const x_buf = try dev.buffer(ROWS * H * 2, opts);
    defer x_buf.deinit();
    const x_rot = try dev.buffer(ROWS * H * 2, opts);
    defer x_rot.deinit();
    const act_rot = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_rot.deinit();
    const eout = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout.deinit();
    for (x_buf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.5);
    @memset(eout.slice(u16, ROWS * TOPK * H), f32ToBf16(42.0)); // sentinel for hot skip check

    // Expert 0 = cold (null ptrs), Expert 1 = hot (non-null ptrs -> must be skipped by POP25!)
    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    const tbl = table.slice(ExpertPtrs, E);
    tbl[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    tbl[1] = .{ .w1p = 0x1000, .w1s = 0x2000, .w3p = 0x3000, .w3s = 0x4000, .w2p = 0x5000, .w2s = 0x6000 };

    // Slot 0: expert 0 gets all 5 rows (exercises rn=4 then rn=1); Slot 1: expert 1 gets 2 rows (skipped!)
    const slots = try dev.buffer(6 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, 6);
    sl[0] = 0; sl[1] = 0; sl[2] = 5;
    sl[3] = 1; sl[4] = 5; sl[5] = 2;
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = 2;
    const pairs = try dev.buffer(7 * 4, opts);
    defer pairs.deinit();
    const pa = pairs.slice(u32, 7);
    pa[0] = 0 * TOPK + 0; pa[1] = 1 * TOPK + 0; pa[2] = 2 * TOPK + 0; pa[3] = 3 * TOPK + 0; pa[4] = 4 * TOPK + 0;
    pa[5] = 0 * TOPK + 1; pa[6] = 2 * TOPK + 1;
    const wts = try dev.buffer(ROWS * TOPK * 4, opts);
    defer wts.deinit();
    for (wts.slice(f32, ROWS * TOPK)) |*w| w.* = 0.25 + 0.5 * rand.float(f32);
    const tally = try dev.buffer(E * 4, opts);
    defer tally.deinit();
    @memset(tally.slice(u32, E), 0);
    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));

    const cb = q.commandBuffer();
    const enc = cb.compute(.serial);
    // 1. FWHT X
    enc.setPipeline(p_fwht);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(signs_r_in, 0, 1);
    enc.setBuffer(x_rot, 0, 2);
    const fa = FwhtArgs{ .rows = ROWS, .hidden = H };
    enc.setBytes(std.mem.asBytes(&fa), 3);
    enc.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));
    // 2. UP
    enc.setPipeline(p_up);
    enc.setBuffer(w1_buf, 0, 0);
    enc.setBuffer(s1_buf, 0, 1);
    enc.setBuffer(w3_buf, 0, 2);
    enc.setBuffer(s3_buf, 0, 3);
    enc.setBuffer(x_rot, 0, 4);
    enc.setBuffer(table, 0, 5);
    enc.setBuffer(slots, 0, 6);
    enc.setBuffer(nslots, 0, 7);
    enc.setBuffer(pairs, 0, 8);
    enc.setBuffer(wts, 0, 9);
    enc.setBuffer(signs_l1, 0, 10);
    enc.setBuffer(signs_l3, 0, 11);
    enc.setBuffer(signs_r2, 0, 12);
    enc.setBuffer(act_rot, 0, 13);
    const ua = UpArgs{
        .hidden = H, .inter = N, .experts = E, .topk = TOPK,
        .rate_q4_w1 = NW, .rate_q4_w3 = NW, .state_bits = SBITS, .limit = LIMIT,
        .per_expert_data_w1 = w_up_exp_words * 4, .per_expert_data_w3 = w_up_exp_words * 4,
        .per_expert_scale_w1 = s_up_exp_cnt * 2, .per_expert_scale_w3 = s_up_exp_cnt * 2,
    };
    enc.setBytes(std.mem.asBytes(&ua), 14);
    enc.setBuffer(cpt_lut12, 0, 15);
    enc.dispatchGroups(mtl.Size.of(N / 128, 2, 1), mtl.Size.of(256, 1, 1));
    // 3. DOWN
    enc.setPipeline(p_dn);
    enc.setBuffer(w2_buf, 0, 0);
    enc.setBuffer(s2_buf, 0, 1);
    enc.setBuffer(act_rot, 0, 2);
    enc.setBuffer(table, 0, 3);
    enc.setBuffer(slots, 0, 4);
    enc.setBuffer(nslots, 0, 5);
    enc.setBuffer(signs_l2, 0, 6);
    enc.setBuffer(eout, 0, 7);
    const da = DownArgs{
        .hidden = H, .inter = N, .experts = E, .topk = TOPK,
        .rate_q4 = NW, .state_bits = SBITS,
        .per_expert_data = w_dn_exp_words * 4, .per_expert_scale = s_dn_exp_cnt * 2,
    };
    enc.setBytes(std.mem.asBytes(&da), 8);
    enc.setBuffer(cpt_lut12, 0, 9);
    enc.dispatchGroups(mtl.Size.of(H / 128, 2, 1), mtl.Size.of(256, 1, 1));
    // 4. TALLY
    enc.setPipeline(p_tally);
    enc.setBuffer(slots, 0, 0);
    enc.setBuffer(nslots, 0, 1);
    enc.setBuffer(tally, 0, 2);
    const ta = TallyArgs{ .layer = 0, .experts = E };
    enc.setBytes(std.mem.asBytes(&ta), 3);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    enc.end();
    cb.commit();
    cb.wait();

    // Verify tally
    try std.testing.expectEqual(@as(u32, 5), tally.slice(u32, E)[0]);
    try std.testing.expectEqual(@as(u32, 2), tally.slice(u32, E)[1]);

    // Verify hot expert (slot 1 -> positions 5, 6) was untouched (sentinel 42.0 preserved)
    const eout_u16 = eout.slice(u16, ROWS * TOPK * H);
    const sentinel = f32ToBf16(42.0);
    for (5..7) |pos| {
        for (0..H) |h| try std.testing.expectEqual(sentinel, eout_u16[pos * H + h]);
    }

    // Verify cold expert 0 (positions 0..4) against exact CPU reference
    const w1_u32 = w1_buf.slice(u32, E * w_up_exp_words);
    const w3_u32 = w3_buf.slice(u32, E * w_up_exp_words);
    const w2_u32 = w2_buf.slice(u32, E * w_dn_exp_words);
    const s1_f16 = s1_buf.slice(f16, E * s_up_exp_cnt);
    const s3_f16 = s3_buf.slice(f16, E * s_up_exp_cnt);
    const s2_f16 = s2_buf.slice(f16, E * s_dn_exp_cnt);
    const x_u16 = x_buf.slice(u16, ROWS * H);
    const sr_in = signs_r_in.slice(f32, H);
    const sl1 = signs_l1.slice(f32, N);
    const sl3 = signs_l3.slice(f32, N);
    const sr2 = signs_r2.slice(f32, N);
    const sl2 = signs_l2.slice(f32, H);
    const wts_f = wts.slice(f32, ROWS * TOPK);

    var max_abs_err: f32 = 0.0;
    for (0..5) |r| {
        var xr: [H]f32 = undefined;
        for (0..(H / 128)) |tc| {
            var blk: [128]f32 = undefined;
            for (0..128) |j| blk[j] = bf16ToF32(x_u16[r * H + tc * 128 + j]) * sr_in[tc * 128 + j];
            cpuFwht128(&blk);
            for (0..128) |j| xr[tc * 128 + j] = @floatCast(@as(f16, @floatCast(blk[j])));
        }
        var g_rot: [128]f32 = @splat(0.0);
        var u_rot: [128]f32 = @splat(0.0);
        for (0..(N / 32)) |rsg| {
            for (0..(H / 128)) |tc| {
                const sg_idx = rsg * (H / 128) + tc;
                const sc1: f32 = @floatCast(s1_f16[tc]);
                const sc3: f32 = @floatCast(s3_f16[tc]);
                for (0..32) |lane| {
                    var dec1: [128]f32 = undefined;
                    var dec3: [128]f32 = undefined;
                    cpuDecodePop25Row(w1_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, &dec1);
                    cpuDecodePop25Row(w3_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, &dec3);
                    var d1: f32 = 0;
                    var d3: f32 = 0;
                    for (0..128) |j| {
                        d1 += dec1[j] * xr[tc * 128 + j];
                        d3 += dec3[j] * xr[tc * 128 + j];
                    }
                    g_rot[rsg * 32 + lane] += d1 * sc1;
                    u_rot[rsg * 32 + lane] += d3 * sc3;
                }
            }
        }
        cpuFwht128(&g_rot);
        cpuFwht128(&u_rot);
        var z_rot: [128]f32 = undefined;
        const wt = wts_f[pa[r]];
        for (0..128) |j| {
            const g = @min(bf16ToF32(f32ToBf16(g_rot[j] * sl1[j])), LIMIT);
            const u = std.math.clamp(bf16ToF32(f32ToBf16(u_rot[j] * sl3[j])), -LIMIT, LIMIT);
            const v = bf16ToF32(f32ToBf16((g / (1.0 + @exp(-g))) * u * wt));
            z_rot[j] = v * sr2[j];
        }
        cpuFwht128(&z_rot);
        for (&z_rot) |*z| z.* = @floatCast(@as(f16, @floatCast(z.*)));

        for (0..(H / 128)) |tr| {
            var y_rot: [128]f32 = @splat(0.0);
            const sc2: f32 = @floatCast(s2_f16[tr]);
            for (0..4) |rsg| {
                const sg_idx = tr * 4 + rsg;
                for (0..32) |lane| {
                    var dec2: [128]f32 = undefined;
                    cpuDecodePop25Row(w2_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, &dec2);
                    var d2: f32 = 0;
                    for (0..128) |j| d2 += dec2[j] * z_rot[j];
                    y_rot[rsg * 32 + lane] = d2 * sc2;
                }
            }
            cpuFwht128(&y_rot);
            for (0..128) |j| {
                const ref_val = bf16ToF32(f32ToBf16(y_rot[j] * sl2[tr * 128 + j]));
                const gpu_val = bf16ToF32(eout_u16[r * H + tr * 128 + j]);
                const err = @abs(ref_val - gpu_val);
                if (err > max_abs_err) max_abs_err = err;
            }
        }
    }
    try std.testing.expect(max_abs_err < 0.05);
}

test "dsv41 sioq_dynamoe v0.9.3 GPU parity: CPT-I8 + CurveTQ and PRQ-I8" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, metal_source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_fwht = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_fwht_x", false);
    defer p_fwht.deinit();
    const p_up = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up", false);
    defer p_up.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();

    const H: u32 = 256;
    const N: u32 = 128;
    const E: u32 = 1;
    const TOPK: u32 = 1;
    const ROWS: u32 = 5;
    const NW: u32 = 10;
    const SBITS: u32 = 16;
    const LIMIT: f32 = 10.0;
    const opts = mtl.ResourceOptions.shared;

    var prng = std.Random.DefaultPrng.init(0xD541_0930);
    const rand = prng.random();

    const x_buf = try dev.buffer(ROWS * H * 2, opts);
    defer x_buf.deinit();
    const x_rot = try dev.buffer(ROWS * H * 2, opts);
    defer x_rot.deinit();
    const act_rot = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_rot.deinit();
    const eout = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout.deinit();
    for (x_buf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.2);

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    table.slice(ExpertPtrs, E)[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    const slots = try dev.buffer(3 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, 3);
    sl[0] = 0; sl[1] = 0; sl[2] = ROWS;
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = 1;
    const pairs = try dev.buffer(ROWS * 4, opts);
    defer pairs.deinit();
    for (pairs.slice(u32, ROWS), 0..) |*p, i| p.* = @intCast(i);
    const wts = try dev.buffer(ROWS * 4, opts);
    defer wts.deinit();
    for (wts.slice(f32, ROWS)) |*w| w.* = 0.25 + 0.5 * rand.float(f32);

    const signs_r_in = try dev.buffer(H * 4, opts);
    defer signs_r_in.deinit();
    const signs_l1 = try dev.buffer(N * 4, opts);
    defer signs_l1.deinit();
    const signs_l3 = try dev.buffer(N * 4, opts);
    defer signs_l3.deinit();
    const signs_r2 = try dev.buffer(N * 4, opts);
    defer signs_r2.deinit();
    const signs_l2 = try dev.buffer(H * 4, opts);
    defer signs_l2.deinit();
    fillSigns(0x1931, signs_r_in.slice(f32, H));
    fillSigns(0x2932, signs_l1.slice(f32, N));
    fillSigns(0x3933, signs_l3.slice(f32, N));
    fillSigns(0x4934, signs_r2.slice(f32, N));
    fillSigns(0x5935, signs_l2.slice(f32, H));
    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));

    // --- Subtest A: CPT-I8 (cb=1) + CurveTQ (use_rot=0, rot_l=0, rot_r_w2=0) ---
    {
        const sg_words: usize = @as(usize, NW) * 32;
        const w_up_words: usize = (N / 32) * (H / 128) * sg_words;
        const w_dn_words: usize = (H / 32) * (N / 128) * sg_words;
        const s_up_cnt: usize = (N / 128) * (H / 128);
        const s_dn_cnt: usize = (H / 128) * (N / 128);

        const w1_buf = try dev.buffer(w_up_words * 4, opts);
        defer w1_buf.deinit();
        const w3_buf = try dev.buffer(w_up_words * 4, opts);
        defer w3_buf.deinit();
        const w2_buf = try dev.buffer(w_dn_words * 4, opts);
        defer w2_buf.deinit();
        const s1_buf = try dev.buffer(s_up_cnt * 2, opts);
        defer s1_buf.deinit();
        const s3_buf = try dev.buffer(s_up_cnt * 2, opts);
        defer s3_buf.deinit();
        const s2_buf = try dev.buffer(s_dn_cnt * 2, opts);
        defer s2_buf.deinit();

        for (w1_buf.slice(u32, w_up_words)) |*x| x.* = rand.int(u32);
        for (w3_buf.slice(u32, w_up_words)) |*x| x.* = rand.int(u32);
        for (w2_buf.slice(u32, w_dn_words)) |*x| x.* = rand.int(u32);
        for (s1_buf.slice(f16, s_up_cnt)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s3_buf.slice(f16, s_up_cnt)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s2_buf.slice(f16, s_dn_cnt)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(signs_r_in, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        const fa = FwhtArgs{ .rows = ROWS, .hidden = H, .use_rot = 0 };
        enc.setBytes(std.mem.asBytes(&fa), 3);
        enc.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));

        enc.setPipeline(p_up);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_rot, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_rot, 0, 13);
        const ua = UpArgs{
            .hidden = H, .inter = N, .experts = E, .topk = TOPK,
            .rate_q4_w1 = NW, .rate_q4_w3 = NW, .state_bits = SBITS, .limit = LIMIT,
            .per_expert_data_w1 = w_up_words * 4, .per_expert_data_w3 = w_up_words * 4,
            .per_expert_scale_w1 = s_up_cnt * 2, .per_expert_scale_w3 = s_up_cnt * 2,
            .tier_w1 = @intFromEnum(sioq.Tier.trellis_i8),
            .tier_w3 = @intFromEnum(sioq.Tier.trellis_i8),
            .cb_w1 = @intFromEnum(sioq.Codebook.cpt_i8),
            .cb_w3 = @intFromEnum(sioq.Codebook.cpt_i8),
            .rot_l_w1 = 0, .rot_l_w3 = 0, .rot_r_w2 = 0, .state_bits_w3 = SBITS,
        };
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout, 0, 7);
        const da = DownArgs{
            .hidden = H, .inter = N, .experts = E, .topk = TOPK,
            .rate_q4 = NW, .state_bits = SBITS,
            .per_expert_data = w_dn_words * 4, .per_expert_scale = s_dn_cnt * 2,
            .tier = @intFromEnum(sioq.Tier.trellis_i8),
            .cb = @intFromEnum(sioq.Codebook.cpt_i8),
            .rot_l = 0,
        };
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();

        const w1_u32 = w1_buf.slice(u32, w_up_words);
        const w3_u32 = w3_buf.slice(u32, w_up_words);
        const w2_u32 = w2_buf.slice(u32, w_dn_words);
        const s1_f16 = s1_buf.slice(f16, s_up_cnt);
        const s3_f16 = s3_buf.slice(f16, s_up_cnt);
        const s2_f16 = s2_buf.slice(f16, s_dn_cnt);
        const x_u16 = x_buf.slice(u16, ROWS * H);
        const wts_f = wts.slice(f32, ROWS);
        const eout_u16 = eout.slice(u16, ROWS * H);

        var max_err: f32 = 0.0;
        for (0..ROWS) |r| {
            var xr: [H]f32 = undefined;
            for (0..H) |j| xr[j] = @floatCast(@as(f16, @floatCast(bf16ToF32(x_u16[r * H + j]))));
            var g_v: [N]f32 = @splat(0.0);
            var u_v: [N]f32 = @splat(0.0);
            for (0..(N / 32)) |rsg| {
                for (0..(H / 128)) |tc| {
                    const sg_idx = rsg * (H / 128) + tc;
                    const sc1: f32 = @floatCast(s1_f16[tc]);
                    const sc3: f32 = @floatCast(s3_f16[tc]);
                    for (0..32) |lane| {
                        var dec1: [128]f32 = undefined;
                        var dec3: [128]f32 = undefined;
                        cpuDecodeTrellisRow(w1_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, 1, &dec1);
                        cpuDecodeTrellisRow(w3_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, 1, &dec3);
                        var d1: f32 = 0;
                        var d3: f32 = 0;
                        for (0..128) |j| {
                            d1 += dec1[j] * xr[tc * 128 + j];
                            d3 += dec3[j] * xr[tc * 128 + j];
                        }
                        g_v[rsg * 32 + lane] += d1 * sc1;
                        u_v[rsg * 32 + lane] += d3 * sc3;
                    }
                }
            }
            var z_v: [N]f32 = undefined;
            for (0..N) |j| {
                const g = @min(bf16ToF32(f32ToBf16(g_v[j])), LIMIT);
                const u = std.math.clamp(bf16ToF32(f32ToBf16(u_v[j])), -LIMIT, LIMIT);
                const v = bf16ToF32(f32ToBf16((g / (1.0 + @exp(-g))) * u * wts_f[r]));
                z_v[j] = @floatCast(@as(f16, @floatCast(v)));
            }
            for (0..(H / 128)) |tr| {
                const sc2: f32 = @floatCast(s2_f16[tr]);
                for (0..4) |rsg| {
                    const sg_idx = tr * 4 + rsg;
                    for (0..32) |lane| {
                        var dec2: [128]f32 = undefined;
                        cpuDecodeTrellisRow(w2_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, 1, &dec2);
                        var d2: f32 = 0;
                        for (0..128) |j| d2 += dec2[j] * z_v[j];
                        const ref_val = bf16ToF32(f32ToBf16(d2 * sc2));
                        const gpu_val = bf16ToF32(eout_u16[r * H + tr * 128 + rsg * 32 + lane]);
                        const err = @abs(ref_val - gpu_val);
                        if (err > max_err) max_err = err;
                    }
                }
            }
        }
        try std.testing.expect(max_err < 0.05);
    }

    // --- Subtest B: PRQ-I8 (tier=7, scale_hi_row_f16) + ROT_H128 ---
    {
        const w_up_seeds: usize = N * (H / 8);
        const w_dn_seeds: usize = H * (N / 8);
        const w1_buf = try dev.buffer(w_up_seeds * 2, opts);
        defer w1_buf.deinit();
        const w3_buf = try dev.buffer(w_up_seeds * 2, opts);
        defer w3_buf.deinit();
        const w2_buf = try dev.buffer(w_dn_seeds * 2, opts);
        defer w2_buf.deinit();
        const s1_buf = try dev.buffer(N * 2, opts);
        defer s1_buf.deinit();
        const s3_buf = try dev.buffer(N * 2, opts);
        defer s3_buf.deinit();
        const s2_buf = try dev.buffer(H * 2, opts);
        defer s2_buf.deinit();

        for (w1_buf.slice(u16, w_up_seeds)) |*x| x.* = rand.int(u16);
        for (w3_buf.slice(u16, w_up_seeds)) |*x| x.* = rand.int(u16);
        for (w2_buf.slice(u16, w_dn_seeds)) |*x| x.* = rand.int(u16);
        for (s1_buf.slice(f16, N)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s3_buf.slice(f16, N)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s2_buf.slice(f16, H)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(signs_r_in, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        const fa = FwhtArgs{ .rows = ROWS, .hidden = H, .use_rot = 1 };
        enc.setBytes(std.mem.asBytes(&fa), 3);
        enc.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));

        enc.setPipeline(p_up);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_rot, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_rot, 0, 13);
        const ua = UpArgs{
            .hidden = H, .inter = N, .experts = E, .topk = TOPK,
            .rate_q4_w1 = 8, .rate_q4_w3 = 8, .state_bits = 16, .limit = LIMIT,
            .per_expert_data_w1 = w_up_seeds * 2, .per_expert_data_w3 = w_up_seeds * 2,
            .per_expert_scale_w1 = N * 2, .per_expert_scale_w3 = N * 2,
            .tier_w1 = @intFromEnum(sioq.Tier.prq_i8),
            .tier_w3 = @intFromEnum(sioq.Tier.prq_i8),
            .cb_w1 = 0, .cb_w3 = 0,
            .rot_l_w1 = 0, .rot_l_w3 = 0, .rot_r_w2 = 1, .state_bits_w3 = 16,
        };
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout, 0, 7);
        const da = DownArgs{
            .hidden = H, .inter = N, .experts = E, .topk = TOPK,
            .rate_q4 = 8, .state_bits = 16,
            .per_expert_data = w_dn_seeds * 2, .per_expert_scale = H * 2,
            .tier = @intFromEnum(sioq.Tier.prq_i8),
            .cb = 0, .rot_l = 0,
        };
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();

        const w1_s = w1_buf.slice(u16, w_up_seeds);
        const w3_s = w3_buf.slice(u16, w_up_seeds);
        const w2_s = w2_buf.slice(u16, w_dn_seeds);
        const s1_f16 = s1_buf.slice(f16, N);
        const s3_f16 = s3_buf.slice(f16, N);
        const s2_f16 = s2_buf.slice(f16, H);
        const x_u16 = x_buf.slice(u16, ROWS * H);
        const sr_in = signs_r_in.slice(f32, H);
        const sr2 = signs_r2.slice(f32, N);
        const wts_f = wts.slice(f32, ROWS);
        const eout_u16 = eout.slice(u16, ROWS * H);

        var max_err: f32 = 0.0;
        for (0..ROWS) |r| {
            var xr: [H]f32 = undefined;
            for (0..(H / 128)) |tc| {
                var blk: [128]f32 = undefined;
                for (0..128) |j| blk[j] = bf16ToF32(x_u16[r * H + tc * 128 + j]) * sr_in[tc * 128 + j];
                cpuFwht128(&blk);
                for (0..128) |j| xr[tc * 128 + j] = @floatCast(@as(f16, @floatCast(blk[j])));
            }
            var z_rot: [N]f32 = undefined;
            for (0..N) |ro| {
                var d1: f32 = 0;
                var d3: f32 = 0;
                for (0..(H / 8)) |g| {
                    const b1 = sioq.prqDecode8I8(w1_s[ro * (H / 8) + g]);
                    const b3 = sioq.prqDecode8I8(w3_s[ro * (H / 8) + g]);
                    for (0..8) |j| {
                        d1 += @as(f32, @floatFromInt(b1[j])) * xr[g * 8 + j];
                        d3 += @as(f32, @floatFromInt(b3[j])) * xr[g * 8 + j];
                    }
                }
                const g = @min(bf16ToF32(f32ToBf16(d1 * @as(f32, @floatCast(s1_f16[ro])))), LIMIT);
                const u = std.math.clamp(bf16ToF32(f32ToBf16(d3 * @as(f32, @floatCast(s3_f16[ro])))), -LIMIT, LIMIT);
                z_rot[ro] = bf16ToF32(f32ToBf16((g / (1.0 + @exp(-g))) * u * wts_f[r])) * sr2[ro];
            }
            cpuFwht128(&z_rot);
            for (&z_rot) |*z| z.* = @floatCast(@as(f16, @floatCast(z.*)));
            for (0..H) |ro| {
                var d2: f32 = 0;
                for (0..(N / 8)) |g| {
                    const b2 = sioq.prqDecode8I8(w2_s[ro * (N / 8) + g]);
                    for (0..8) |j| d2 += @as(f32, @floatFromInt(b2[j])) * z_rot[g * 8 + j];
                }
                const ref_val = bf16ToF32(f32ToBf16(d2 * @as(f32, @floatCast(s2_f16[ro]))));
                const gpu_val = bf16ToF32(eout_u16[r * H + ro]);
                const err = @abs(ref_val - gpu_val);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 0.05);
    }
}

test "dsv41 sioq_dynamoe GPU parity: CPT_LUT12, direct BF16 ROT_NONE, and simdgroup_matrix MMA prefill" {
    // 0. Verify all 4096 entries of CPT_LUT12 are 0-ULP bit-identical to cptEvalI8(s << 4).
    var lut_check: [4096]f16 = undefined;
    fillCptLut12(&lut_check);
    for (0..4096) |s| {
        const want: f32 = @floatFromInt(sioq.cptEvalI8(@as(u16, @intCast(s)) << 4));
        const got: f32 = @floatCast(lut_check[s]);
        try std.testing.expectEqual(want, got);
    }

    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, metal_source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_fwht = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_fwht_x", false);
    defer p_fwht.deinit();
    const p_up = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up", false);
    defer p_up.deinit();
    const p_up_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up_mma", false);
    defer p_up_mma.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();
    const p_dn_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down_mma", false);
    defer p_dn_mma.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 3;
    const TOPK: u32 = 2;
    const MAX_ROWS: u32 = 24;
    const NW: u32 = 10;
    const LIMIT: f32 = 10.0;
    const opts = mtl.ResourceOptions.shared;

    const sg_words: usize = @as(usize, NW) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    const s_up_exp_cnt: usize = (N / 128) * (H / 128);
    const s_dn_exp_cnt: usize = (H / 128) * (N / 128);

    const w1_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(E * s_up_exp_cnt * 2, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(E * s_up_exp_cnt * 2, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(E * s_dn_exp_cnt * 2, opts);
    defer s2_buf.deinit();
    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));

    var prng = std.Random.DefaultPrng.init(0xD541_1214);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
    for (s1_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.002 + 0.0015 * rand.float(f32));
    for (s3_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.002 + 0.0015 * rand.float(f32));
    for (s2_buf.slice(f16, E * s_dn_exp_cnt)) |*x| x.* = @floatCast(0.002 + 0.0015 * rand.float(f32));

    const signs_r_in = try dev.buffer(H * 4, opts);
    defer signs_r_in.deinit();
    const signs_l1 = try dev.buffer(N * 4, opts);
    defer signs_l1.deinit();
    const signs_l3 = try dev.buffer(N * 4, opts);
    defer signs_l3.deinit();
    const signs_r2 = try dev.buffer(N * 4, opts);
    defer signs_r2.deinit();
    const signs_l2 = try dev.buffer(H * 4, opts);
    defer signs_l2.deinit();
    fillSigns(0xA111, signs_r_in.slice(f32, H));
    fillSigns(0xA222, signs_l1.slice(f32, N));
    fillSigns(0xA333, signs_l3.slice(f32, N));
    fillSigns(0xA444, signs_r2.slice(f32, N));
    fillSigns(0xA555, signs_l2.slice(f32, H));

    const x_buf = try dev.buffer(MAX_ROWS * H * 2, opts);
    defer x_buf.deinit();
    const x_rot = try dev.buffer(MAX_ROWS * H * 2, opts);
    defer x_rot.deinit();
    const act_scalar = try dev.buffer(MAX_ROWS * TOPK * N * 2, opts);
    defer act_scalar.deinit();
    const act_mma = try dev.buffer(MAX_ROWS * TOPK * N * 2, opts);
    defer act_mma.deinit();
    const eout_scalar = try dev.buffer(MAX_ROWS * TOPK * H * 2, opts);
    defer eout_scalar.deinit();
    const eout_mma = try dev.buffer(MAX_ROWS * TOPK * H * 2, opts);
    defer eout_mma.deinit();
    for (x_buf.slice(u16, MAX_ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.2);

    // Expert 0 & 1 = cold, Expert 2 = hot (must be skipped!)
    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    const tbl = table.slice(ExpertPtrs, E);
    tbl[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    tbl[1] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    tbl[2] = .{ .w1p = 0x1000, .w1s = 0x2000, .w3p = 0x3000, .w3s = 0x4000, .w2p = 0x5000, .w2s = 0x6000 };

    const slots = try dev.buffer(9 * 4, opts);
    defer slots.deinit();
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    const pairs = try dev.buffer(MAX_ROWS * TOPK * 4, opts);
    defer pairs.deinit();
    const wts = try dev.buffer(MAX_ROWS * TOPK * 4, opts);
    defer wts.deinit();
    for (wts.slice(f32, MAX_ROWS * TOPK)) |*w| w.* = 0.25 + 0.5 * rand.float(f32);

    // Case 1: CPT-I8 12-bit (CPT_LUT12) + CurveTQ ROT_NONE (direct BF16 X, zero fwht_x!) for count = 16, 13, 21
    for ([_]u32{ 16, 13, 21 }) |cnt| {
        const sl = slots.slice(u32, 9);
        // Slot 0: expert 0 gets `cnt` rows (>= 8 -> MMA); Slot 1: expert 1 gets 5 rows (< 8 -> scalar tail); Slot 2: hot expert 2 gets 3 rows (skipped)
        sl[0] = 0; sl[1] = 0; sl[2] = cnt;
        sl[3] = 1; sl[4] = cnt; sl[5] = 5;
        sl[6] = 2; sl[7] = cnt + 5; sl[8] = 3;
        nslots.slice(u32, 1)[0] = 3;
        const pa = pairs.slice(u32, MAX_ROWS * TOPK);
        for (0..cnt) |i| pa[i] = @intCast(i * TOPK + 0);
        for (0..5) |i| pa[cnt + i] = @intCast((i * 2) * TOPK + 1);
        for (0..3) |i| pa[cnt + 5 + i] = @intCast((i * 3) * TOPK + 1);

        const sentinel = f32ToBf16(42.0);
        @memset(eout_scalar.slice(u16, MAX_ROWS * TOPK * H), sentinel);
        @memset(eout_mma.slice(u16, MAX_ROWS * TOPK * H), sentinel);

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);

        // Reference path: fwht_x(use_rot=0) -> scalar up -> scalar down
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(signs_r_in, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        const fa = FwhtArgs{ .rows = MAX_ROWS, .hidden = H, .use_rot = 0 };
        enc.setBytes(std.mem.asBytes(&fa), 3);
        enc.dispatchGroups(mtl.Size.of(H / 128, MAX_ROWS, 1), mtl.Size.of(32, 1, 1));

        var ua_ref = UpArgs{
            .hidden = H, .inter = N, .experts = E, .topk = TOPK,
            .rate_q4_w1 = NW, .rate_q4_w3 = NW, .state_bits = 12, .limit = LIMIT,
            .per_expert_data_w1 = w_up_exp_words * 4, .per_expert_data_w3 = w_up_exp_words * 4,
            .per_expert_scale_w1 = s_up_exp_cnt * 2, .per_expert_scale_w3 = s_up_exp_cnt * 2,
            .tier_w1 = @intFromEnum(sioq.Tier.trellis_i8), .tier_w3 = @intFromEnum(sioq.Tier.trellis_i8),
            .cb_w1 = @intFromEnum(sioq.Codebook.cpt_i8), .cb_w3 = @intFromEnum(sioq.Codebook.cpt_i8),
            .rot_l_w1 = 0, .rot_l_w3 = 0, .rot_r_w2 = 0, .state_bits_w3 = 12,
            .x_is_bf16 = 0, .max_count = 0xFFFFFFFF,
        };
        enc.setPipeline(p_up);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_rot, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_scalar, 0, 13);
        enc.setBytes(std.mem.asBytes(&ua_ref), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.dispatchGroups(mtl.Size.of(N / 128, 3, 1), mtl.Size.of(256, 1, 1));

        var da_ref = DownArgs{
            .hidden = H, .inter = N, .experts = E, .topk = TOPK,
            .rate_q4 = NW, .state_bits = 12,
            .per_expert_data = w_dn_exp_words * 4, .per_expert_scale = s_dn_exp_cnt * 2,
            .tier = @intFromEnum(sioq.Tier.trellis_i8), .cb = @intFromEnum(sioq.Codebook.cpt_i8),
            .rot_l = 0, .max_count = 0xFFFFFFFF,
        };
        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_scalar, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_scalar, 0, 7);
        enc.setBytes(std.mem.asBytes(&da_ref), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.dispatchGroups(mtl.Size.of(H / 128, 3, 1), mtl.Size.of(256, 1, 1));

        // Fast path: NO fwht_x (direct BF16 X via x_is_bf16=1!) + MMA(count>=8) + scalar tail(max_count=7)
        var ua_mma = ua_ref;
        ua_mma.x_is_bf16 = 1;
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_buf, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_mma, 0, 13);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setPipeline(p_up_mma);
        enc.setBytes(std.mem.asBytes(&ua_mma), 14);
        enc.dispatchGroups(mtl.Size.of(N / 128, 3, 1), mtl.Size.of(256, 1, 1));
        var ua_tail = ua_mma;
        ua_tail.max_count = 7;
        enc.setPipeline(p_up);
        enc.setBytes(std.mem.asBytes(&ua_tail), 14);
        enc.dispatchGroups(mtl.Size.of(N / 128, 3, 1), mtl.Size.of(256, 1, 1));

        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_mma, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_mma, 0, 7);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.setPipeline(p_dn_mma);
        enc.setBytes(std.mem.asBytes(&da_ref), 8);
        enc.dispatchGroups(mtl.Size.of(H / 128, 3, 1), mtl.Size.of(256, 1, 1));
        var da_tail = da_ref;
        da_tail.max_count = 7;
        enc.setPipeline(p_dn);
        enc.setBytes(std.mem.asBytes(&da_tail), 8);
        enc.dispatchGroups(mtl.Size.of(H / 128, 3, 1), mtl.Size.of(256, 1, 1));

        enc.end();
        cb.commit();
        cb.wait();

        const ref_u16 = eout_scalar.slice(u16, MAX_ROWS * TOPK * H);
        const got_u16 = eout_mma.slice(u16, MAX_ROWS * TOPK * H);

        // Hot expert (slot 2) must be untouched
        for (cnt + 5 .. cnt + 8) |pos| {
            for (0..H) |h| try std.testing.expectEqual(sentinel, got_u16[pos * H + h]);
        }
        // Scalar tail slot 1 (direct BF16 X vs fwht_x(use_rot=0)) must be 0-ULP bit-identical!
        for (cnt .. cnt + 5) |pos| {
            for (0..H) |h| try std.testing.expectEqual(ref_u16[pos * H + h], got_u16[pos * H + h]);
        }
        // MMA slot 0 must match scalar within < 1e-2 FP16 tolerance!
        var max_diff: f32 = 0.0;
        for (0..cnt) |pos| {
            for (0..H) |h| {
                const d = @abs(bf16ToF32(ref_u16[pos * H + h]) - bf16ToF32(got_u16[pos * H + h]));
                if (d > max_diff) max_diff = d;
            }
        }
        try std.testing.expect(max_diff < 1e-2);
    }

    // Case 2: POP25 16-bit + ROT_H128 (FWHT enabled!) MMA vs scalar for count = 16
    {
        const cnt: u32 = 16;
        const sl = slots.slice(u32, 9);
        sl[0] = 0; sl[1] = 0; sl[2] = cnt;
        nslots.slice(u32, 1)[0] = 1;
        const pa = pairs.slice(u32, MAX_ROWS * TOPK);
        for (0..cnt) |i| pa[i] = @intCast(i * TOPK + 0);

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(signs_r_in, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        const fa = FwhtArgs{ .rows = MAX_ROWS, .hidden = H, .use_rot = 1 };
        enc.setBytes(std.mem.asBytes(&fa), 3);
        enc.dispatchGroups(mtl.Size.of(H / 128, MAX_ROWS, 1), mtl.Size.of(32, 1, 1));

        const ua = UpArgs{
            .hidden = H, .inter = N, .experts = E, .topk = TOPK,
            .rate_q4_w1 = NW, .rate_q4_w3 = NW, .state_bits = 16, .limit = LIMIT,
            .per_expert_data_w1 = w_up_exp_words * 4, .per_expert_data_w3 = w_up_exp_words * 4,
            .per_expert_scale_w1 = s_up_exp_cnt * 2, .per_expert_scale_w3 = s_up_exp_cnt * 2,
            .tier_w1 = @intFromEnum(sioq.Tier.trellis_i8), .tier_w3 = @intFromEnum(sioq.Tier.trellis_i8),
            .cb_w1 = @intFromEnum(sioq.Codebook.pop25), .cb_w3 = @intFromEnum(sioq.Codebook.pop25),
            .rot_l_w1 = 1, .rot_l_w3 = 1, .rot_r_w2 = 1, .state_bits_w3 = 16,
            .x_is_bf16 = 0, .max_count = 0xFFFFFFFF,
        };
        const da = DownArgs{
            .hidden = H, .inter = N, .experts = E, .topk = TOPK,
            .rate_q4 = NW, .state_bits = 16,
            .per_expert_data = w_dn_exp_words * 4, .per_expert_scale = s_dn_exp_cnt * 2,
            .tier = @intFromEnum(sioq.Tier.trellis_i8), .cb = @intFromEnum(sioq.Codebook.pop25),
            .rot_l = 1, .max_count = 0xFFFFFFFF,
        };

        // Scalar
        enc.setPipeline(p_up);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_rot, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_scalar, 0, 13);
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_scalar, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_scalar, 0, 7);
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));

        // MMA
        enc.setPipeline(p_up_mma);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_rot, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(signs_l1, 0, 10);
        enc.setBuffer(signs_l3, 0, 11);
        enc.setBuffer(signs_r2, 0, 12);
        enc.setBuffer(act_mma, 0, 13);
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn_mma);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_mma, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_mma, 0, 7);
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.end();
        cb.commit();
        cb.wait();

        const ref_u16 = eout_scalar.slice(u16, MAX_ROWS * TOPK * H);
        const got_u16 = eout_mma.slice(u16, MAX_ROWS * TOPK * H);
        var max_diff: f32 = 0.0;
        for (0..cnt) |pos| {
            for (0..H) |h| {
                const d = @abs(bf16ToF32(ref_u16[pos * H + h]) - bf16ToF32(got_u16[pos * H + h]));
                if (d > max_diff) max_diff = d;
            }
        }
        try std.testing.expect(max_diff < 1e-2);
    }
}

test "dsv41 sioq_dynamoe microbenchmark (opt-in via TF_DSV41_SIOQ_BENCH=1)" {
    if (std.c.getenv("TF_DSV41_SIOQ_BENCH") == null) return;
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, metal_source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_fwht = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_fwht_x", false);
    defer p_fwht.deinit();
    const p_up = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up", false);
    defer p_up.deinit();
    const p_up_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up_mma", false);
    defer p_up_mma.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();
    const p_dn_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down_mma", false);
    defer p_dn_mma.deinit();

    // Exact DeepSeek-V4.1-Flash MoE shapes: H=5120, N=2304, topk=6, NW=10 (2.5 bpw)
    const H: u32 = 5120;
    const N: u32 = 2304;
    const E: u32 = 6;
    const TOPK: u32 = 6;
    const MAX_ROWS: u32 = 32;
    const NW: u32 = 10;
    const LIMIT: f32 = 10.0;
    const opts = mtl.ResourceOptions.shared;

    const sg_words: usize = @as(usize, NW) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    const s_up_exp_cnt: usize = (N / 128) * (H / 128);
    const s_dn_exp_cnt: usize = (H / 128) * (N / 128);

    const w1_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(E * s_up_exp_cnt * 2, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(E * s_up_exp_cnt * 2, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(E * s_dn_exp_cnt * 2, opts);
    defer s2_buf.deinit();
    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));

    var prng = std.Random.DefaultPrng.init(0xBEEF_1214);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
    @memset(s1_buf.slice(f16, E * s_up_exp_cnt), @as(f16, 0.002));
    @memset(s3_buf.slice(f16, E * s_up_exp_cnt), @as(f16, 0.002));
    @memset(s2_buf.slice(f16, E * s_dn_exp_cnt), @as(f16, 0.002));

    const signs_h = try dev.buffer(H * 4, opts);
    defer signs_h.deinit();
    const signs_n = try dev.buffer(N * 4, opts);
    defer signs_n.deinit();
    fillSigns(0x1, signs_h.slice(f32, H));
    fillSigns(0x2, signs_n.slice(f32, N));

    const x_buf = try dev.buffer(MAX_ROWS * H * 2, opts);
    defer x_buf.deinit();
    const x_rot = try dev.buffer(MAX_ROWS * H * 2, opts);
    defer x_rot.deinit();
    const act_rot = try dev.buffer(MAX_ROWS * TOPK * N * 2, opts);
    defer act_rot.deinit();
    const eout = try dev.buffer(MAX_ROWS * TOPK * H * 2, opts);
    defer eout.deinit();
    @memset(x_buf.slice(u16, MAX_ROWS * H), f32ToBf16(0.25));

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    @memset(table.contents()[0 .. E * @sizeOf(ExpertPtrs)], 0);

    const slots = try dev.buffer(E * 3 * 4, opts);
    defer slots.deinit();
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = E;
    const pairs = try dev.buffer(MAX_ROWS * TOPK * 4, opts);
    defer pairs.deinit();
    const wts = try dev.buffer(MAX_ROWS * TOPK * 4, opts);
    defer wts.deinit();
    @memset(wts.slice(f32, MAX_ROWS * TOPK), 0.166);

    const Bench = struct {
        fn run(
            qq: mtl.Queue,
            pf: mtl.Pipeline,
            pu: mtl.Pipeline,
            pd: mtl.Pipeline,
            w1: mtl.Buffer, s1: mtl.Buffer, w3: mtl.Buffer, s3: mtl.Buffer, w2: mtl.Buffer, s2: mtl.Buffer,
            xb: mtl.Buffer, xr: mtl.Buffer, ar: mtl.Buffer, eo: mtl.Buffer,
            sh: mtl.Buffer, sn: mtl.Buffer, tbl: mtl.Buffer, sl: mtl.Buffer, nsl: mtl.Buffer, pa: mtl.Buffer, wt: mtl.Buffer, lut: mtl.Buffer,
            rows: u32, sbits: u32, use_bf16_x: bool, use_mma: bool,
        ) f64 {
            const ua = UpArgs{
                .hidden = H, .inter = N, .experts = E, .topk = TOPK,
                .rate_q4_w1 = NW, .rate_q4_w3 = NW, .state_bits = sbits, .limit = LIMIT,
                .per_expert_data_w1 = w_up_exp_words * 4, .per_expert_data_w3 = w_up_exp_words * 4,
                .per_expert_scale_w1 = s_up_exp_cnt * 2, .per_expert_scale_w3 = s_up_exp_cnt * 2,
                .tier_w1 = @intFromEnum(sioq.Tier.trellis_i8), .tier_w3 = @intFromEnum(sioq.Tier.trellis_i8),
                .cb_w1 = @intFromEnum(sioq.Codebook.cpt_i8), .cb_w3 = @intFromEnum(sioq.Codebook.cpt_i8),
                .rot_l_w1 = 0, .rot_l_w3 = 0, .rot_r_w2 = 0, .state_bits_w3 = sbits,
                .x_is_bf16 = if (use_bf16_x) 1 else 0, .max_count = 0xFFFFFFFF,
            };
            const da = DownArgs{
                .hidden = H, .inter = N, .experts = E, .topk = TOPK,
                .rate_q4 = NW, .state_bits = sbits,
                .per_expert_data = w_dn_exp_words * 4, .per_expert_scale = s_dn_exp_cnt * 2,
                .tier = @intFromEnum(sioq.Tier.trellis_i8), .cb = @intFromEnum(sioq.Codebook.cpt_i8),
                .rot_l = 0, .max_count = 0xFFFFFFFF,
            };
            _ = use_mma;
            const tg_x: u32 = 256;
            const warmup: usize = 5;
            const iters: usize = 25;
            var total_s: f64 = 0.0;
            for (0 .. warmup + iters) |it| {
                const cb = qq.commandBuffer();
                const enc = cb.compute(.serial);
                if (!use_bf16_x) {
                    enc.setPipeline(pf);
                    enc.setBuffer(xb, 0, 0);
                    enc.setBuffer(sh, 0, 1);
                    enc.setBuffer(xr, 0, 2);
                    const fa = FwhtArgs{ .rows = rows, .hidden = H, .use_rot = 0 };
                    enc.setBytes(std.mem.asBytes(&fa), 3);
                    enc.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(32, 1, 1));
                }
                enc.setPipeline(pu);
                enc.setBuffer(w1, 0, 0);
                enc.setBuffer(s1, 0, 1);
                enc.setBuffer(w3, 0, 2);
                enc.setBuffer(s3, 0, 3);
                enc.setBuffer(if (use_bf16_x) xb else xr, 0, 4);
                enc.setBuffer(tbl, 0, 5);
                enc.setBuffer(sl, 0, 6);
                enc.setBuffer(nsl, 0, 7);
                enc.setBuffer(pa, 0, 8);
                enc.setBuffer(wt, 0, 9);
                enc.setBuffer(sn, 0, 10);
                enc.setBuffer(sn, 0, 11);
                enc.setBuffer(sn, 0, 12);
                enc.setBuffer(ar, 0, 13);
                enc.setBytes(std.mem.asBytes(&ua), 14);
                enc.setBuffer(lut, 0, 15);
                enc.dispatchGroups(mtl.Size.of(N / 128, E, 1), mtl.Size.of(tg_x, 1, 1));

                enc.setPipeline(pd);
                enc.setBuffer(w2, 0, 0);
                enc.setBuffer(s2, 0, 1);
                enc.setBuffer(ar, 0, 2);
                enc.setBuffer(tbl, 0, 3);
                enc.setBuffer(sl, 0, 4);
                enc.setBuffer(nsl, 0, 5);
                enc.setBuffer(sh, 0, 6);
                enc.setBuffer(eo, 0, 7);
                enc.setBytes(std.mem.asBytes(&da), 8);
                enc.setBuffer(lut, 0, 9);
                enc.dispatchGroups(mtl.Size.of(H / 128, E, 1), mtl.Size.of(tg_x, 1, 1));
                enc.end();
                cb.commit();
                cb.wait();
                if (it >= warmup) total_s += cb.gpuSeconds();
            }
            return (total_s / @as(f64, @floatFromInt(iters))) * 1e6; // microseconds
        }
    };

    // 1. Decode (rows=1, 6 active experts): CPT-I8 16b ALU vs CPT_LUT12 + direct BF16
    {
        const sl = slots.slice(u32, E * 3);
        const pa = pairs.slice(u32, MAX_ROWS * TOPK);
        for (0..E) |e| {
            sl[3 * e + 0] = @intCast(e);
            sl[3 * e + 1] = @intCast(e);
            sl[3 * e + 2] = 1;
            pa[e] = @intCast(e);
        }
        const us_alu = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, 1, 16, false, false);
        const us_lut = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, 1, 12, false, false);
        const us_lut_nobf = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, 1, 12, true, false);
        std.debug.print("\nBENCH dsv41 decode (rows=1, 6 experts, H=5120, N=2304, NW=10): CPT16_ALU={d:.1}us | CPT_LUT12={d:.1}us ({d:.2}x) | CPT_LUT12+BF16_direct={d:.1}us ({d:.2}x)\n", .{
            us_alu, us_lut, us_alu / us_lut, us_lut_nobf, us_alu / us_lut_nobf,
        });
    }

    // 2. Prefill (count=16 & count=32 per expert across 6 experts): scalar rn=1..4 vs simdgroup_matrix MMA
    for ([_]u32{ 16, 32 }) |cnt| {
        const sl = slots.slice(u32, E * 3);
        const pa = pairs.slice(u32, MAX_ROWS * TOPK);
        for (0..E) |e| {
            sl[3 * e + 0] = @intCast(e);
            sl[3 * e + 1] = @intCast(e * cnt);
            sl[3 * e + 2] = cnt;
            for (0..cnt) |r| pa[e * cnt + r] = @intCast(r * TOPK + e);
        }
        const us_scalar16 = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 16, false, false);
        const us_scalar12 = Bench.run(q, p_fwht, p_up, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 12, true, false);
        const us_mma12 = Bench.run(q, p_fwht, p_up_mma, p_dn_mma, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 12, true, true);
        const us_up_only = Bench.run(q, p_fwht, p_up_mma, p_dn, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 12, true, true);
        const us_dn_only = Bench.run(q, p_fwht, p_up, p_dn_mma, w1_buf, s1_buf, w3_buf, s3_buf, w2_buf, s2_buf, x_buf, x_rot, act_rot, eout, signs_h, signs_n, table, slots, nslots, pairs, wts, cpt_lut12, cnt, 12, true, true);
        std.debug.print("BENCH dsv41 prefill (count={d}, 6 experts, H=5120, N=2304, NW=10): scalar_CPT16={d:.1}us | scalar_LUT12={d:.1}us ({d:.2}x) | MMA_LUT12={d:.1}us (up_mma+dn_sc={d:.1}us, up_sc+dn_mma={d:.1}us)\n", .{
            cnt, us_scalar16, us_scalar12, us_scalar16 / us_scalar12, us_mma12, us_up_only, us_dn_only,
        });
    }
}
