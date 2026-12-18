//! SiOQ v0.9.3 POP25/CPT-I8/CurveTQ/PRQ-I8 Cold + SIOQHI01 HI4_ROW_U4/HSQ4 Hot Adaptive DynaMoE Runtime for Ergo.
//!
//! Architecture:
//!   - Cold tier: zero-copy `mmap` -> `allocBufferNoCopy` over `moe_pop25-*.sioq` (SIOQ0001 v0.9.2/v0.9.3,
//!     `SIOQ_TIER_TRELLIS_I8` with `SIOQ_CB_POP25 = 8` or `SIOQ_CB_CPT_I8 = 1` + `SIOQ_SCALE_TILE128_FP16`,
//!     or `SIOQ_TIER_PRQ_I8 = 7` + `SIOQ_SCALE_HI_ROW_F16`, with `SIOQ_ROT_H128` or `CurveTQ` `SIOQ_ROT_NONE`
//!     FWHT bypass, `layers.{l}.feed_forward.{up_proj,down_proj}`).
//!   - Hot tier (optional, activated when `hot_hi4/layer_XX.sioqhi` or `hot_hsq4/layer_XX.sioqhi` exists and `HOT_GIB > 0`):
//!     strictly validated `SIOQHI01` v0.9.2/v0.9.3 (`SIOQ_TIER_HI4` + `SIOQ_SCALE_HI4_ROW_U4`, or `SIOQ_TIER_HSQ4`
//!     + `SIOQ_SCALE_HSQ4_ROW_U2_G8` / `SIOQ_SCALE_HSQ4_ROW_U4_G16`, identical `[codes | super_f16 | sub_bytes]`
//!     `HiSlotLayout`, `65,536 B`-aligned, `target_weights_sha256`-pinned to cold `weights_sha256`), opened with
//!     `O_RDONLY | F_NOCACHE` so NVMe reads bypass macOS UBC (`0 B` wired memory creep).
//!   - One fixed wired `MTLBuffer` hot pool (`TF_ERGO_DYNAMOE_HOT_GIB`, default auto-sized for
//!     <= 512 GB systems -> 64 GiB on 512 GB, 0 on <= 384 GB unless overridden), pre-warmed via
//!     `SIQSENS1` (`sensitivity.siqsens`), with 32 async `pread` staging slots and 2 background
//!     worker threads. Swaps commit atomically into `hot_table_buf` between command buffers.
//!   - Shared input/intermediate FWHT-128 rotation (`x_rot` and `act_rot`): `HI4_ROW_U4` encodes
//!     `W * D_R * H_128` using the exact same `rot_seed_right` as cold `POP25`, eliminating any
//!     extra input FWHT or output inverse FWHT on hot experts!
const std = @import("std");
const mtl = @import("metal4.zig");
const tfq5 = @import("tfq5.zig");
const sioq = @import("sioq_store.zig");
const cfg_mod = @import("config.zig");

const posix_c = struct {
    extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
    extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn usleep(usec: u32) c_int;
    extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
    extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*const anyopaque, newlen: usize) c_int;
    extern "c" fn clock_gettime_nsec_np(clock_id: c_int) u64;
};

const O_RDONLY: c_int = 0x0000;
const F_NOCACHE: c_int = 48;
const SEEK_END: c_int = 2;

pub const SIOQ_TIER_TRELLIS_I8: u32 = 6;
pub const SIOQ_TIER_PRQ_I8: u32 = 7;
pub const SIOQ_TIER_HSQ4: u32 = 18;
pub const SIOQ_TIER_HI4: u32 = 24;
pub const SIOQ_CB_CPT_I8: u32 = 1;
pub const SIOQ_CB_POP25: u32 = 8;
pub const SIOQ_ROT_NONE: u32 = 0;
pub const SIOQ_ROT_H128: u32 = 1;
pub const SIOQ_SCALE_TILE128_FP16: u32 = 1;
pub const SIOQ_SCALE_HSQ4_ROW_U4_G16: u32 = 8;
pub const SIOQ_SCALE_HI_ROW_F16: u32 = 11;
pub const SIOQ_SCALE_HSQ4_ROW_U2_G8: u32 = 14;
pub const SIOQ_SCALE_HI4_ROW_U4: u32 = 15;
pub const SIOQ_TFLAG_CURVETQ_NOROT: u8 = 1 << 3;

pub const HI_COMPANION_MAGIC: u64 = 0x31304948514F4953; // "SIOQHI01" LE
pub const HI_HEADER_VERSION: u16 = 1;
pub const HI_ALIGN_UNIVERSAL: u32 = 65536;
pub const HI_FLAG_SEALED: u32 = 1 << 0;
pub const HI_KIND_FULL_REPLACE: u16 = 0;
pub const HI_KIND_RM13_HALFBIT: u16 = 3;

pub const SENS_MAGIC: u64 = 0x31534E4553514953; // "SIQSENS1" LE
pub const SENS_HEADER_VERSION: u32 = 1;

pub const MAX_LAYERS: usize = 128;
pub const MAX_EXPERTS: usize = 512;
pub const INVALID_SLOT: u32 = 0xFFFF_FFFF;
pub const STAGING_SLOTS: u32 = 32;
pub const MIN_LAYER_FLOOR: u32 = 4;
pub const GRACE_STEPS: u64 = 48;
const Q_CAP: usize = 256;
const Q_MASK: usize = Q_CAP - 1;

pub const HiCompanionHeader = extern struct {
    magic: u64,
    version_major: u16,
    version_minor: u16,
    header_bytes: u32,
    layout_abi: u32,
    payload_align_bytes: u32,
    cold_tier: u32,
    hot_tier: u32,
    companion_kind: u16,
    scale_mode: u16,
    rotation: u16,
    group_size: u16,
    flags: u32,
    num_model_layers: u32,
    num_moe_layers: u32,
    first_moe_layer: u32,
    num_experts: u32,
    hidden_dim: u32,
    moe_inter_dim: u32,
    sub_n_cols: u32,
    rot_seed_crc32: u32,
    _pad0: u32,
    file_bytes: u64,
    payload_offset: u64,
    up_bytes: u64,
    dn_bytes: u64,
    expert_stride: u64,
    layer_map_offset: u64,
    expert_crc_offset: u64,
    target_weights_sha256: [32]u8,
    header_crc32: u32,
    reserved: [84]u8,
};

pub const ExpertSensHeader = extern struct {
    magic: u64,
    version: u32,
    metric_id: u32,
    num_model_layers: u32,
    num_experts: u32,
    cold_tier: u32,
    hot_tier: u32,
    shrinkage_kappa: f32,
    flags: u32,
    data_offset: u64,
    header_crc32: u32,
    reserved: [12]u8,
};

comptime {
    if (@sizeOf(HiCompanionHeader) != 256) @compileError("HiCompanionHeader must be 256 bytes");
    if (@sizeOf(ExpertSensHeader) != 64) @compileError("ExpertSensHeader must be 64 bytes");
}

pub const HiSlotLayout = struct {
    off_up_codes: u64,
    off_up_super: u64,
    off_up_sub: u64,
    up_bytes: u64,
    off_dn_codes: u64,
    off_dn_super: u64,
    off_dn_sub: u64,
    dn_bytes: u64,
    slot_bytes: u64,

    pub fn compute(hidden: u32, inter: u32) HiSlotLayout {
        const h: u64 = hidden;
        const n: u64 = inter;
        const up_codes = n * (h / 2);
        const up_super = n * 2;
        const up_sub = n * (h / 32);
        const up_raw = up_codes + up_super + up_sub;
        const up_aligned = (up_raw + 63) & ~@as(u64, 63);

        const dn_codes = h * (n / 2);
        const dn_super = h * 2;
        const dn_sub = h * (n / 32);
        const dn_raw = dn_codes + dn_super + dn_sub;
        const dn_aligned = (dn_raw + 63) & ~@as(u64, 63);

        const total = up_aligned + dn_aligned;
        const slot = (total + HI_ALIGN_UNIVERSAL - 1) & ~@as(u64, HI_ALIGN_UNIVERSAL - 1);
        return .{
            .off_up_codes = 0,
            .off_up_super = up_codes,
            .off_up_sub = up_codes + up_super,
            .up_bytes = up_aligned,
            .off_dn_codes = up_aligned,
            .off_dn_super = up_aligned + dn_codes,
            .off_dn_sub = up_aligned + dn_codes + dn_super,
            .dn_bytes = dn_aligned,
            .slot_bytes = slot,
        };
    }
};

pub const Mode = enum {
    off,
    static,
    adaptive,
};

pub fn crc32c(data: []const u8) u32 {
    var crc: u32 = 0xFFFF_FFFF;
    for (data) |byte| {
        crc ^= @as(u32, byte);
        var b: u4 = 0;
        while (b < 8) : (b += 1) {
            const mask: u32 = 0 -% (crc & 1);
            crc = (crc >> 1) ^ (0x82F63B78 & mask);
        }
    }
    return ~crc;
}

fn validateHiHeaderFd(fd: c_int, expected_sha: [32]u8) !HiCompanionHeader {
    var hdr_buf: [256]u8 = undefined;
    if (posix_c.pread(fd, &hdr_buf, hdr_buf.len, 0) != hdr_buf.len) return error.BadHotCompanion;
    const fsize_raw = posix_c.lseek(fd, 0, SEEK_END);
    if (fsize_raw < 256) return error.BadHotCompanion;
    const fsize: u64 = @intCast(fsize_raw);

    var hdr: HiCompanionHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    if (hdr.magic != HI_COMPANION_MAGIC) return error.BadMagic;
    if (hdr.version_major != HI_HEADER_VERSION or hdr.header_bytes != @sizeOf(HiCompanionHeader)) return error.Unsupported;
    if ((hdr.flags & HI_FLAG_SEALED) == 0) return error.BadHotCompanion;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (crc32c(std.mem.asBytes(&hdr)) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if (hdr.file_bytes != fsize) return error.BadHotCompanion;
    if (hdr.payload_align_bytes < HI_ALIGN_UNIVERSAL or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.BadHotCompanion;
    if (hdr.companion_kind > HI_KIND_RM13_HALFBIT) return error.Unsupported;
    if (!std.mem.eql(u8, &hdr.target_weights_sha256, &expected_sha)) return error.KeyMismatch;
    if (hdr.expert_stride == 0 or (hdr.expert_stride & (@as(u64, hdr.payload_align_bytes) - 1)) != 0) return error.BadHotCompanion;
    if (hdr.payload_offset < 256 or (hdr.payload_offset & (@as(u64, hdr.payload_align_bytes) - 1)) != 0 or hdr.payload_offset > hdr.file_bytes) return error.BadHotCompanion;
    const total_records: u64 = @as(u64, hdr.num_moe_layers) * @as(u64, hdr.num_experts);
    if (total_records == 0 or total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) return error.BadHotCompanion;
    return hdr;
}

fn validateSensHeader(buf: *const [64]u8) !ExpertSensHeader {
    var hdr: ExpertSensHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf);
    if (hdr.magic != SENS_MAGIC or hdr.version != SENS_HEADER_VERSION) return error.BadMagic;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (crc32c(std.mem.asBytes(&hdr)) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    return hdr;
}

inline fn splitmix64Next(st: *u64) u64 {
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

pub fn pop25EvalI8(state16: u16) i8 {
    const m: u32 = (@as(u32, state16) *% 0xCBAC1FED +% 0x9E3779B9) >> 8;
    return @as(i8, @intCast(@popCount(m))) - 12;
}

const FwhtArgs = extern struct {
    rows: u32,
    hidden: u32,
    use_rot: u32 = 1,
    pad0: u32 = 0,
};

const BucketArgs = extern struct {
    total_pairs: u32,
    num_experts: u32,
    layer: u32,
    tally_active: u32,
};

const PopUpArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4: u32,
    state_bits: u32,
    per_expert_data: u64,
    per_expert_scale: u32,
    tier: u32 = SIOQ_TIER_TRELLIS_I8,
    cb: u32 = SIOQ_CB_POP25,
    rot_l_up: u32 = 1,
    rot_r_dn: u32 = 1,
    pad0: u32 = 0,
};

const PopDownArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4: u32,
    state_bits: u32,
    per_expert_data: u64,
    per_expert_scale: u32,
    tier: u32 = SIOQ_TIER_TRELLIS_I8,
    cb: u32 = SIOQ_CB_POP25,
    rot_l_dn: u32 = 1,
};

const HiUpArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    slot_bytes: u64,
    off_codes: u64,
    off_super: u64,
    off_sub: u64,
    hot_fmt: u32 = 0, // 0 = HI4_ROW_U4, 1 = HSQ4-Unif-G8, 2 = HSQ4-Gauss-G16
    rot_r_dn: u32 = 1,
};

const HiDownArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    slot_bytes: u64,
    off_codes: u64,
    off_super: u64,
    off_sub: u64,
    hot_fmt: u32 = 0, // 0 = HI4_ROW_U4, 1 = HSQ4-Unif-G8, 2 = HSQ4-Gauss-G16
    pad0: u32 = 0,
};

const GatherA8Args = extern struct {
    total_pairs: u32,
    dim: u32,
    topk: u32,
    pad0: u32 = 0,
};

const ActPostA8Args = extern struct {
    inter: u32,
    experts: u32,
    rot_r_dn: u32,
    cold_up_nax: u32,
    hot_up_nax: u32,
    cold_dn_nax: u32,
    hot_dn_nax: u32,
    pad0: u32 = 0,
};

const metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\constant constexpr uint INVALID_SLOT = 0xFFFFFFFFu;
    \\
    \\struct FwhtArgs { uint rows; uint hidden; uint use_rot; uint pad0; };
    \\struct BucketArgs { uint total_pairs; uint num_experts; uint layer; uint tally_active; };
    \\struct PopUpArgs {
    \\  uint hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, tier, cb, rot_l_up, rot_r_dn, pad0;
    \\};
    \\struct PopDownArgs {
    \\  uint hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, tier, cb, rot_l_dn;
    \\};
    \\struct HiUpArgs {
    \\  uint hidden, inter, experts, topk;
    \\  ulong slot_bytes, off_codes, off_super, off_sub;
    \\  uint hot_fmt, rot_r_dn;
    \\};
    \\struct HiDownArgs {
    \\  uint hidden, inter, experts, topk;
    \\  ulong slot_bytes, off_codes, off_super, off_sub;
    \\  uint hot_fmt, pad0;
    \\};
    \\struct GatherA8Args { uint total_pairs, dim, topk, pad0; };
    \\struct ActPostA8Args {
    \\  uint inter, experts, rot_r_dn;
    \\  uint cold_up_nax, hot_up_nax, cold_dn_nax, hot_dn_nax, pad0;
    \\};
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
    \\constant char HSQ4_GAUSS_LUT[16] = {
    \\  -124, -100, -80, -63, -48, -34, -20, -7,
    \\     7,   20,  34,  48,  63,  80, 100, 124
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
    \\inline float ergo_relu2_bf16(float x_raw) {
    \\  const float x = float(bfloat(x_raw));
    \\  const float r = max(x, 0.0f);
    \\  return float(bfloat(r * r));
    \\}
    \\
    \\inline void fwht128_simd4(thread float4& v, ushort lane) {
    \\  #pragma clang loop unroll(full)
    \\  for (ushort d = 1; d <= 16; d <<= 1) {
    \\    float4 o = simd_shuffle_xor(v, d);
    \\    v = ((lane & d) != 0) ? (o - v) : (v + o);
    \\  }
    \\  float a0 = v.x + v.y, b0 = v.x - v.y;
    \\  float a1 = v.z + v.w, b1 = v.z - v.w;
    \\  constexpr float INV_SQRT128 = 0.08838834764831845f;
    \\  v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * INV_SQRT128;
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB, uint RN>
    \\inline void pop25_ring128_dot_fast_rn(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    ushort lane,
    \\    thread float (&out)[RN])
    \\{
    \\  uint w[NW];
    \\  uint off = 0u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint s = 0u; s < (NW >> 2u); ++s) {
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
    \\      ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
    \\      const float wv = float((CB == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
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
    \\    default:  pat[0]=2; pat[1]=3; pat[2]=3; pat[3]=3; break;
    \\  }
    \\}
    \\
    \\template <uint RN>
    \\inline void pop25_ring128_dot_tile_rn(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    ushort lane,
    \\    thread float (&out)[RN])
    \\{
    \\  if (cb == 1u) {
    \\    if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 12u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        default: break;
    \\      }
    \\    }
    \\  } else {
    \\    if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 12u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, lane, out); return;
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
    \\      ushort st16 = ushort((val & s_mask) << shift_up);
    \\      const float wv = float((cb == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
    \\      for (uint r = 0u; r < RN; ++r) out[r] = fma(wv, float(tg_x[r][t + j]), out[r]);
    \\    }
    \\  }
    \\}
    \\
    \\// 1. Shared input FWHT-128: X (BF16 [rows, H]) -> X_rot (FP16 [rows, H]) (bypassed when use_rot == 0)
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ergo_pop25_fwht_x(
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
    \\// 2. Bucket routed (row, k) pairs by expert + optional DynaMoE telemetry tally
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ergo_bucket_slots(
    \\    const device uint*  inds   [[buffer(0)]],
    \\    device uint*        slots  [[buffer(1)]],
    \\    device uint*        nslots [[buffer(2)]],
    \\    device uint*        pairs  [[buffer(3)]],
    \\    device atomic_uint* tally  [[buffer(4)]],
    \\    constant BucketArgs& a     [[buffer(5)]],
    \\    uint tid                   [[thread_index_in_threadgroup]])
    \\{
    \\  threadgroup atomic_uint cnt[512];
    \\  threadgroup uint off[512];
    \\  threadgroup atomic_uint cursor[512];
    \\  for (uint e = tid; e < a.num_experts; e += 256u) {
    \\    atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint p = tid; p < a.total_pairs; p += 256u) {
    \\    const uint e = inds[p];
    \\    if (e < a.num_experts) {
    \\      atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid == 0u) {
    \\    uint running = 0u;
    \\    uint ns = 0u;
    \\    for (uint e = 0u; e < a.num_experts; ++e) {
    \\      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
    \\      off[e] = running;
    \\      atomic_store_explicit(&cursor[e], running, memory_order_relaxed);
    \\      if (c > 0u) {
    \\        slots[3u * ns + 0u] = e;
    \\        slots[3u * ns + 1u] = running;
    \\        slots[3u * ns + 2u] = c;
    \\        ns += 1u;
    \\        if (a.tally_active != 0u) {
    \\          atomic_fetch_add_explicit(&tally[a.layer * a.num_experts + e], c, memory_order_relaxed);
    \\        }
    \\      }
    \\      running += c;
    \\    }
    \\    nslots[0] = ns;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint p = tid; p < a.total_pairs; p += 256u) {
    \\    const uint e = inds[p];
    \\    if (e < a.num_experts) {
    \\      const uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
    \\      pairs[pos] = p;
    \\    }
    \\  }
    \\}
    \\
    \\// 3a. Cold POP25/CPT-I8/PRQ-I8 up_proj + ReLU^2 + optional right-FWHT -> act_rot (FP16, slot-indexed).
    \\// Skips hot experts where hot_table[eid] != INVALID_SLOT!
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ergo_pop25_up(
    \\    const device uint*  W_up      [[buffer(0)]],
    \\    const device half*  S_up      [[buffer(1)]],
    \\    const device half*  X_rot     [[buffer(2)]],
    \\    const device uint*  hot_table [[buffer(3)]],
    \\    const device uint*  slots     [[buffer(4)]],
    \\    const device uint*  nslots    [[buffer(5)]],
    \\    const device uint*  pairs     [[buffer(6)]],
    \\    const device float* signs_lu  [[buffer(7)]],
    \\    const device float* signs_rd  [[buffer(8)]],
    \\    device half*        act_rot   [[buffer(9)]],
    \\    constant PopUpArgs& a         [[buffer(10)]],
    \\    uint2               gid       [[threadgroup_position_in_grid]],
    \\    ushort              sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || hot_table[eid] != INVALID_SLOT) return;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  const uint nw = a.rate_q4;
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device uint* w_e = W_up + (ulong(eid) * a.per_expert_data) / 4ul;
    \\  const device ushort* w_prq_e = (const device ushort*)w_e;
    \\  const device half* s_base = S_up + (ulong(eid) * ulong(a.per_expert_scale)) / 2ul;
    \\  const device half* s_e = s_base + ulong(tr) * ulong(tc_cnt);
    \\
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const uint out_r  = tr * 128u + r_loc;
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  const ulong prq_row_seeds = ulong(a.hidden >> 3u);
    \\
    \\  threadgroup half  tg_x[2][4][128];
    \\  threadgroup float tg_y[2][4][128];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    uint rows_idx[4];
    \\    for (uint r = 0u; r < 4u; ++r) rows_idx[r] = pairs[first + r0 + min(r, rn - 1u)] / a.topk;
    \\    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\      const uint tc = tc_base + k_half;
    \\      if (tc < tc_cnt) {
    \\        for (uint r = 0u; r < rn; ++r) {
    \\          tg_x[k_half][r][r_loc] = X_rot[ulong(rows_idx[r]) * ulong(a.hidden) + tc * 128u + r_loc];
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tc < tc_cnt) {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        const float sc = (a.tier == 7u) ? 1.0f : float(s_e[tc]);
    \\        if (rn == 1u) {
    \\          float d[1];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<1u>(w_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            acc[0] += d[0];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<1u>(w_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane, d);
    \\            acc[0] = fma(d[0], sc, acc[0]);
    \\          }
    \\        } else if (rn == 2u) {
    \\          float d[2];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<2u>(w_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            for (uint r = 0u; r < 2u; ++r) acc[r] += d[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<2u>(w_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane, d);
    \\            for (uint r = 0u; r < 2u; ++r) acc[r] = fma(d[r], sc, acc[r]);
    \\          }
    \\        } else {
    \\          float d[4];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<4u>(w_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[r] += d[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<4u>(w_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane, d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[r] = fma(d[r], sc, acc[r]);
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
    \\      float4 gv = float4(tg_y[0][r][lane]       + tg_y[1][r][lane],
    \\                         tg_y[0][r][lane + 32u] + tg_y[1][r][lane + 32u],
    \\                         tg_y[0][r][lane + 64u] + tg_y[1][r][lane + 64u],
    \\                         tg_y[0][r][lane + 96u] + tg_y[1][r][lane + 96u]);
    \\      if (a.tier == 7u) {
    \\        const device half* sr = s_base + ulong(r_out0);
    \\        gv.x *= float(sr[lane +  0u]);
    \\        gv.y *= float(sr[lane + 32u]);
    \\        gv.z *= float(sr[lane + 64u]);
    \\        gv.w *= float(sr[lane + 96u]);
    \\      }
    \\      if (a.rot_l_up != 0u) {
    \\        fwht128_simd4(gv, lane);
    \\        gv.x *= signs_lu[r_out0 + lane +  0u];
    \\        gv.y *= signs_lu[r_out0 + lane + 32u];
    \\        gv.z *= signs_lu[r_out0 + lane + 64u];
    \\        gv.w *= signs_lu[r_out0 + lane + 96u];
    \\      }
    \\      float4 z;
    \\      z.x = ergo_relu2_bf16(gv.x);
    \\      z.y = ergo_relu2_bf16(gv.y);
    \\      z.z = ergo_relu2_bf16(gv.z);
    \\      z.w = ergo_relu2_bf16(gv.w);
    \\      if (a.rot_r_dn != 0u) {
    \\        z.x *= signs_rd[r_out0 + lane +  0u];
    \\        z.y *= signs_rd[r_out0 + lane + 32u];
    \\        z.z *= signs_rd[r_out0 + lane + 64u];
    \\        z.w *= signs_rd[r_out0 + lane + 96u];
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
    \\// Helper: coalesced 8-lane HI4_ROW_U4 dot over 128-wide tile (16 weights/lane, 8 bytes/lane)
    \\template <uint RN>
    \\inline void hi4_row128_dot_rn(
    \\    const device uchar* row_codes_tc,
    \\    const device uchar* row_subs_tc,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    ushort lane_sub,
    \\    thread float (&acc)[RN])
    \\{
    \\  const uint2 pack = *(const device uint2*)(row_codes_tc + uint(lane_sub) * 8u);
    \\  const uchar sb = row_subs_tc[lane_sub >> 1u];
    \\  const float m = float(((lane_sub & 1u) != 0u ? (sb >> 4u) : (sb & 0xFu)) + 1u);
    \\  const uint k0 = uint(lane_sub) * 16u;
    \\  float s[RN];
    \\  for (uint r = 0u; r < RN; ++r) s[r] = 0.0f;
    \\  uint w0 = pack.x, w1 = pack.y;
    \\  #pragma clang loop unroll(full)
    \\  for (uint i = 0u; i < 8u; ++i) {
    \\    const float q_lo = float(int((w0 >> (i * 4u)) & 0xFu) - 8);
    \\    const float q_hi = float(int((w1 >> (i * 4u)) & 0xFu) - 8);
    \\    #pragma clang loop unroll(full)
    \\    for (uint r = 0u; r < RN; ++r) {
    \\      s[r] = fma(q_lo, float(tg_x[r][k0 + i]), s[r]);
    \\      s[r] = fma(q_hi, float(tg_x[r][k0 + 8u + i]), s[r]);
    \\    }
    \\  }
    \\  for (uint r = 0u; r < RN; ++r) acc[r] = fma(s[r], m, acc[r]);
    \\}
    \\
    \\// Helper: coalesced 8-lane HSQ4-Unif-G8 (scale_mode=14) dot over 128-wide tile (2 x G8 groups/lane)
    \\template <uint RN>
    \\inline void hsq4_unif_g8_row128_dot_rn(
    \\    const device uchar* row_codes_tc,
    \\    const device uchar* row_subs_tc,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    ushort lane_sub,
    \\    thread float (&acc)[RN])
    \\{
    \\  const uint2 pack = *(const device uint2*)(row_codes_tc + uint(lane_sub) * 8u);
    \\  const uchar sb = row_subs_tc[lane_sub >> 1u];
    \\  const uint sub4 = (lane_sub & 1u) != 0u ? (uint(sb) >> 4u) : (uint(sb) & 0xFu);
    \\  const int m0 = 2 * (4 - int(sub4 & 3u));
    \\  const int m1 = 2 * (4 - int((sub4 >> 2u) & 3u));
    \\  const uint k0 = uint(lane_sub) * 16u;
    \\  uint w0 = pack.x, w1 = pack.y;
    \\  #pragma clang loop unroll(full)
    \\  for (uint i = 0u; i < 8u; ++i) {
    \\    const int q0 = int((w0 >> (i * 4u)) & 0xFu);
    \\    const int q1 = int((w1 >> (i * 4u)) & 0xFu);
    \\    const float v0 = float((2 * q0 - 15) * m0);
    \\    const float v1 = float((2 * q1 - 15) * m1);
    \\    #pragma clang loop unroll(full)
    \\    for (uint r = 0u; r < RN; ++r) {
    \\      acc[r] = fma(v0, float(tg_x[r][k0 + i]), acc[r]);
    \\      acc[r] = fma(v1, float(tg_x[r][k0 + 8u + i]), acc[r]);
    \\    }
    \\  }
    \\}
    \\
    \\// Helper: coalesced 8-lane HSQ4-Gauss-G16 (scale_mode=8) dot over 128-wide tile (1 x G16 group/lane)
    \\template <uint RN>
    \\inline void hsq4_gauss_g16_row128_dot_rn(
    \\    const device uchar* row_codes_tc,
    \\    const device uchar* row_subs_tc,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    ushort lane_sub,
    \\    thread float (&acc)[RN])
    \\{
    \\  const uint2 pack = *(const device uint2*)(row_codes_tc + uint(lane_sub) * 8u);
    \\  const uchar sb = row_subs_tc[lane_sub >> 1u];
    \\  const int m = int(((lane_sub & 1u) != 0u) ? (sb >> 4u) : (sb & 0xFu)) + 1;
    \\  const uint k0 = uint(lane_sub) * 16u;
    \\  uint w0 = pack.x, w1 = pack.y;
    \\  #pragma clang loop unroll(full)
    \\  for (uint i = 0u; i < 8u; ++i) {
    \\    const int p0 = int(HSQ4_GAUSS_LUT[(w0 >> (i * 4u)) & 0xFu]) * m;
    \\    const int p1 = int(HSQ4_GAUSS_LUT[(w1 >> (i * 4u)) & 0xFu]) * m;
    \\    const float v0 = float((p0 >= 0) ? ((p0 + 8) >> 4) : -((-p0 + 8) >> 4));
    \\    const float v1 = float((p1 >= 0) ? ((p1 + 8) >> 4) : -((-p1 + 8) >> 4));
    \\    #pragma clang loop unroll(full)
    \\    for (uint r = 0u; r < RN; ++r) {
    \\      acc[r] = fma(v0, float(tg_x[r][k0 + i]), acc[r]);
    \\      acc[r] = fma(v1, float(tg_x[r][k0 + 8u + i]), acc[r]);
    \\    }
    \\  }
    \\}
    \\
    \\template <uint RN>
    \\inline void hot4_row128_dot_rn(
    \\    const device uchar* row_codes_tc,
    \\    const device uchar* row_subs_tc,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    ushort lane_sub,
    \\    uint hot_fmt,
    \\    thread float (&acc)[RN])
    \\{
    \\  if (hot_fmt == 0u) {
    \\    hi4_row128_dot_rn<RN>(row_codes_tc, row_subs_tc, tg_x, lane_sub, acc);
    \\  } else if (hot_fmt == 1u) {
    \\    hsq4_unif_g8_row128_dot_rn<RN>(row_codes_tc, row_subs_tc, tg_x, lane_sub, acc);
    \\  } else {
    \\    hsq4_gauss_g16_row128_dot_rn<RN>(row_codes_tc, row_subs_tc, tg_x, lane_sub, acc);
    \\  }
    \\}
    \\
    \\// 3b. Hot HI4_ROW_U4 / HSQ4 up_proj + ReLU^2 + optional right-FWHT -> act_rot (FP16, slot-indexed).
    \\// Handles ONLY hot experts (hot_table[eid] != INVALID_SLOT); skips output inverse FWHT!
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ergo_hi4_up(
    \\    const device uchar* hot_pool  [[buffer(0)]],
    \\    const device half*  X_rot     [[buffer(1)]],
    \\    const device uint*  hot_table [[buffer(2)]],
    \\    const device uint*  slots     [[buffer(3)]],
    \\    const device uint*  nslots    [[buffer(4)]],
    \\    const device uint*  pairs     [[buffer(5)]],
    \\    const device float* signs_rd  [[buffer(6)]],
    \\    device half*        act_rot   [[buffer(7)]],
    \\    constant HiUpArgs&  a         [[buffer(8)]],
    \\    uint2               gid       [[threadgroup_position_in_grid]],
    \\    ushort              sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u) return;
    \\  const uint hslot = hot_table[eid];
    \\  if (hslot == INVALID_SLOT) return;
    \\
    \\  const device uchar* base  = hot_pool + ulong(hslot) * a.slot_bytes;
    \\  const device uchar* codes = base + a.off_codes;
    \\  const device half*  super = (const device half*)(base + a.off_super);
    \\  const device uchar* subs  = base + a.off_sub;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  const ulong row_code_b = ulong(a.hidden >> 1u);
    \\  const ulong row_sub_b  = ulong(a.hidden >> 5u);
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const ushort lane_row = lane >> 3u;
    \\  const ushort lane_sub = lane & 7u;
    \\
    \\  threadgroup half  tg_x[2][4][128];
    \\  threadgroup float tg_y[2][4][128];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    uint rows_idx[4];
    \\    for (uint r = 0u; r < 4u; ++r) rows_idx[r] = pairs[first + r0 + min(r, rn - 1u)] / a.topk;
    \\    float acc[8][4];
    \\    for (uint b = 0u; b < 8u; ++b)
    \\      for (uint r = 0u; r < 4u; ++r) acc[b][r] = 0.0f;
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\      const uint tc = tc_base + k_half;
    \\      if (tc < tc_cnt) {
    \\        for (uint r = 0u; r < rn; ++r) {
    \\          tg_x[k_half][r][r_loc] = X_rot[ulong(rows_idx[r]) * ulong(a.hidden) + tc * 128u + r_loc];
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tc < tc_cnt) {
    \\        for (uint b = 0u; b < 8u; ++b) {
    \\          const uint r_out = tr * 128u + r_sg * 32u + b * 4u + uint(lane_row);
    \\          const device uchar* rc = codes + ulong(r_out) * row_code_b + ulong(tc) * 64ul;
    \\          const device uchar* rs = subs  + ulong(r_out) * row_sub_b  + ulong(tc) * 4ul;
    \\          if (rn == 1u) {
    \\            float d[1] = { acc[b][0] };
    \\            hot4_row128_dot_rn<1u>(rc, rs, tg_x[k_half], lane_sub, a.hot_fmt, d);
    \\            acc[b][0] = d[0];
    \\          } else if (rn == 2u) {
    \\            float d[2] = { acc[b][0], acc[b][1] };
    \\            hot4_row128_dot_rn<2u>(rc, rs, tg_x[k_half], lane_sub, a.hot_fmt, d);
    \\            acc[b][0] = d[0]; acc[b][1] = d[1];
    \\          } else {
    \\            float d[4] = { acc[b][0], acc[b][1], acc[b][2], acc[b][3] };
    \\            hot4_row128_dot_rn<4u>(rc, rs, tg_x[k_half], lane_sub, a.hot_fmt, d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[b][r] = d[r];
    \\          }
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint b = 0u; b < 8u; ++b) {
    \\      const uint local_row = r_sg * 32u + b * 4u + uint(lane_row);
    \\      const uint r_out = tr * 128u + local_row;
    \\      const float sup = float(super[r_out]);
    \\      for (uint r = 0u; r < rn; ++r) {
    \\        float s = acc[b][r];
    \\        s += simd_shuffle_xor(s, 4);
    \\        s += simd_shuffle_xor(s, 2);
    \\        s += simd_shuffle_xor(s, 1);
    \\        if (lane_sub == 0u) tg_y[k_half][r][local_row] = s * sup;
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg < rn) {
    \\      const uint r = uint(sg);
    \\      const uint r_out0 = tr * 128u;
    \\      float4 z;
    \\      z.x = ergo_relu2_bf16(tg_y[0][r][lane +  0u] + tg_y[1][r][lane +  0u]);
    \\      z.y = ergo_relu2_bf16(tg_y[0][r][lane + 32u] + tg_y[1][r][lane + 32u]);
    \\      z.z = ergo_relu2_bf16(tg_y[0][r][lane + 64u] + tg_y[1][r][lane + 64u]);
    \\      z.w = ergo_relu2_bf16(tg_y[0][r][lane + 96u] + tg_y[1][r][lane + 96u]);
    \\      if (a.rot_r_dn != 0u) {
    \\        z.x *= signs_rd[r_out0 + lane +  0u];
    \\        z.y *= signs_rd[r_out0 + lane + 32u];
    \\        z.z *= signs_rd[r_out0 + lane + 64u];
    \\        z.w *= signs_rd[r_out0 + lane + 96u];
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
    \\// 4a. Cold POP25/CPT-I8/PRQ-I8 down_proj -> ergo_expert_f32_buf (FP32, pair-indexed `pairs[first+r0+r]`).
    \\// Skips hot experts!
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ergo_pop25_down(
    \\    const device uint*    W_dn      [[buffer(0)]],
    \\    const device half*    S_dn      [[buffer(1)]],
    \\    const device half*    act_rot   [[buffer(2)]],
    \\    const device uint*    hot_table [[buffer(3)]],
    \\    const device uint*    slots     [[buffer(4)]],
    \\    const device uint*    nslots    [[buffer(5)]],
    \\    const device uint*    pairs     [[buffer(6)]],
    \\    const device float*   signs_ld  [[buffer(7)]],
    \\    device float*         out_f32   [[buffer(8)]],
    \\    constant PopDownArgs& a         [[buffer(9)]],
    \\    uint2                 gid       [[threadgroup_position_in_grid]],
    \\    ushort                sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || hot_table[eid] != INVALID_SLOT) return;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  const uint nw = a.rate_q4;
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device uint* w_e = W_dn + (ulong(eid) * a.per_expert_data) / 4ul;
    \\  const device ushort* w_prq_e = (const device ushort*)w_e;
    \\  const device half* s_base = S_dn + (ulong(eid) * ulong(a.per_expert_scale)) / 2ul;
    \\  const device half* s_e = s_base + ulong(tr) * ulong(tc_cnt);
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
    \\        const float sc = (a.tier == 7u) ? 1.0f : float(s_e[tc]);
    \\        if (rn == 1u) {
    \\          float d[1];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<1u>(w_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            acc[0] += d[0];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<1u>(w_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane, d);
    \\            acc[0] = fma(d[0], sc, acc[0]);
    \\          }
    \\        } else if (rn == 2u) {
    \\          float d[2];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<2u>(w_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            for (uint r = 0u; r < 2u; ++r) acc[r] += d[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<2u>(w_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane, d);
    \\            for (uint r = 0u; r < 2u; ++r) acc[r] = fma(d[r], sc, acc[r]);
    \\          }
    \\        } else {
    \\          float d[4];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<4u>(w_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[r] += d[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<4u>(w_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane, d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[r] = fma(d[r], sc, acc[r]);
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
    \\      const uint pair_idx = pairs[first + r0 + r];
    \\      float4 v = float4(tg_y[0][r][lane]       + tg_y[1][r][lane],
    \\                        tg_y[0][r][lane + 32u] + tg_y[1][r][lane + 32u],
    \\                        tg_y[0][r][lane + 64u] + tg_y[1][r][lane + 64u],
    \\                        tg_y[0][r][lane + 96u] + tg_y[1][r][lane + 96u]);
    \\      if (a.tier == 7u) {
    \\        const device half* sr = s_base + ulong(r_out0);
    \\        v.x *= float(sr[lane +  0u]);
    \\        v.y *= float(sr[lane + 32u]);
    \\        v.z *= float(sr[lane + 64u]);
    \\        v.w *= float(sr[lane + 96u]);
    \\      }
    \\      if (a.rot_l_dn != 0u) {
    \\        fwht128_simd4(v, lane);
    \\        v.x *= signs_ld[r_out0 + lane +  0u];
    \\        v.y *= signs_ld[r_out0 + lane + 32u];
    \\        v.z *= signs_ld[r_out0 + lane + 64u];
    \\        v.w *= signs_ld[r_out0 + lane + 96u];
    \\      }
    \\      device float* dst = out_f32 + ulong(pair_idx) * ulong(a.hidden) + r_out0;
    \\      dst[lane +  0u] = v.x;
    \\      dst[lane + 32u] = v.y;
    \\      dst[lane + 64u] = v.z;
    \\      dst[lane + 96u] = v.w;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// 4b. Hot HI4_ROW_U4 / HSQ4 down_proj -> ergo_expert_f32_buf (FP32, pair-indexed).
    \\// Handles ONLY hot experts; zero output inverse FWHT!
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ergo_hi4_down(
    \\    const device uchar* hot_pool  [[buffer(0)]],
    \\    const device half*  act_rot   [[buffer(1)]],
    \\    const device uint*  hot_table [[buffer(2)]],
    \\    const device uint*  slots     [[buffer(3)]],
    \\    const device uint*  nslots    [[buffer(4)]],
    \\    const device uint*  pairs     [[buffer(5)]],
    \\    device float*       out_f32   [[buffer(6)]],
    \\    constant HiDownArgs& a        [[buffer(7)]],
    \\    uint2               gid       [[threadgroup_position_in_grid]],
    \\    ushort              sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u) return;
    \\  const uint hslot = hot_table[eid];
    \\  if (hslot == INVALID_SLOT) return;
    \\
    \\  const device uchar* base  = hot_pool + ulong(hslot) * a.slot_bytes;
    \\  const device uchar* codes = base + a.off_codes;
    \\  const device half*  super = (const device half*)(base + a.off_super);
    \\  const device uchar* subs  = base + a.off_sub;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  const ulong row_code_b = ulong(a.inter >> 1u);
    \\  const ulong row_sub_b  = ulong(a.inter >> 5u);
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const ushort lane_row = lane >> 3u;
    \\  const ushort lane_sub = lane & 7u;
    \\
    \\  threadgroup half  tg_x[2][4][128];
    \\  threadgroup float tg_y[2][4][128];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    float acc[8][4];
    \\    for (uint b = 0u; b < 8u; ++b)
    \\      for (uint r = 0u; r < 4u; ++r) acc[b][r] = 0.0f;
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
    \\        for (uint b = 0u; b < 8u; ++b) {
    \\          const uint r_out = tr * 128u + r_sg * 32u + b * 4u + uint(lane_row);
    \\          const device uchar* rc = codes + ulong(r_out) * row_code_b + ulong(tc) * 64ul;
    \\          const device uchar* rs = subs  + ulong(r_out) * row_sub_b  + ulong(tc) * 4ul;
    \\          if (rn == 1u) {
    \\            float d[1] = { acc[b][0] };
    \\            hot4_row128_dot_rn<1u>(rc, rs, tg_x[k_half], lane_sub, a.hot_fmt, d);
    \\            acc[b][0] = d[0];
    \\          } else if (rn == 2u) {
    \\            float d[2] = { acc[b][0], acc[b][1] };
    \\            hot4_row128_dot_rn<2u>(rc, rs, tg_x[k_half], lane_sub, a.hot_fmt, d);
    \\            acc[b][0] = d[0]; acc[b][1] = d[1];
    \\          } else {
    \\            float d[4] = { acc[b][0], acc[b][1], acc[b][2], acc[b][3] };
    \\            hot4_row128_dot_rn<4u>(rc, rs, tg_x[k_half], lane_sub, a.hot_fmt, d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[b][r] = d[r];
    \\          }
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    for (uint b = 0u; b < 8u; ++b) {
    \\      const uint local_row = r_sg * 32u + b * 4u + uint(lane_row);
    \\      const uint r_out = tr * 128u + local_row;
    \\      const float sup = float(super[r_out]);
    \\      for (uint r = 0u; r < rn; ++r) {
    \\        float s = acc[b][r];
    \\        s += simd_shuffle_xor(s, 4);
    \\        s += simd_shuffle_xor(s, 2);
    \\        s += simd_shuffle_xor(s, 1);
    \\        if (lane_sub == 0u) tg_y[k_half][r][local_row] = s * sup;
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg < rn) {
    \\      const uint r = uint(sg);
    \\      const uint r_out0 = tr * 128u;
    \\      const uint pair_idx = pairs[first + r0 + r];
    \\      device float* dst = out_f32 + ulong(pair_idx) * ulong(a.hidden) + r_out0;
    \\      dst[lane +  0u] = tg_y[0][r][lane +  0u] + tg_y[1][r][lane +  0u];
    \\      dst[lane + 32u] = tg_y[0][r][lane + 32u] + tg_y[1][r][lane + 32u];
    \\      dst[lane + 64u] = tg_y[0][r][lane + 64u] + tg_y[1][r][lane + 64u];
    \\      dst[lane + 96u] = tg_y[0][r][lane + 96u] + tg_y[1][r][lane + 96u];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// 5. Gather bucketed X_rot (FP16) -> contiguous slot-indexed INT8 + per-K=128 FP32 scales for NAX UP.
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ergo_gather_x_a8_b128(
    \\    const device half*     X_rot  [[buffer(0)]],
    \\    const device uint*     pairs  [[buffer(1)]],
    \\    device char*           x_a8   [[buffer(2)]],
    \\    device float*          x_sc   [[buffer(3)]],
    \\    constant GatherA8Args& a      [[buffer(4)]],
    \\    uint2                  gid    [[threadgroup_position_in_grid]],
    \\    ushort                 lane   [[thread_index_in_simdgroup]])
    \\{
    \\  const uint kb = gid.x;
    \\  const uint bpos = gid.y;
    \\  if (bpos >= a.total_pairs) return;
    \\  const uint nb = a.dim >> 7u;
    \\  const uint c0 = kb * 128u;
    \\  const uint src_row = pairs[bpos] / a.topk;
    \\  const device half* src = X_rot + ulong(src_row) * ulong(a.dim) + c0;
    \\  const float4 v = float4(float(src[lane]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
    \\  const float amax = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
    \\  const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    \\  const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    \\  device char* dst = x_a8 + ulong(bpos) * ulong(a.dim) + c0;
    \\  dst[lane +  0u] = char(clamp(rint(v.x * inv), -127.0f, 127.0f));
    \\  dst[lane + 32u] = char(clamp(rint(v.y * inv), -127.0f, 127.0f));
    \\  dst[lane + 64u] = char(clamp(rint(v.z * inv), -127.0f, 127.0f));
    \\  dst[lane + 96u] = char(clamp(rint(v.w * inv), -127.0f, 127.0f));
    \\  if (lane == 0u) x_sc[ulong(bpos) * ulong(nb) + kb] = sc;
    \\}
    \\
    \\// 6. Post-UP optional right-FWHT-128 (for NAX UP slots when rot_r_dn != 0) + block-128 A8 quant for NAX DOWN.
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ergo_act_post_a8(
    \\    device half*            act_rot   [[buffer(0)]],
    \\    device char*            act_a8    [[buffer(1)]],
    \\    device float*           act_a8_sc [[buffer(2)]],
    \\    const device uint*      hot_table [[buffer(3)]],
    \\    const device uint*      slots     [[buffer(4)]],
    \\    const device uint*      nslots    [[buffer(5)]],
    \\    const device float*     signs_rd  [[buffer(6)]],
    \\    constant ActPostA8Args& a         [[buffer(7)]],
    \\    uint2                   gid       [[threadgroup_position_in_grid]],
    \\    ushort                  sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                  lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u) return;
    \\
    \\  const bool is_hot    = (hot_table[eid] != INVALID_SLOT);
    \\  const bool need_fwht = (a.rot_r_dn != 0u) && (is_hot ? (a.hot_up_nax != 0u) : (a.cold_up_nax != 0u));
    \\  const bool need_a8   = is_hot ? (a.hot_dn_nax != 0u) : (a.cold_dn_nax != 0u);
    \\  if (!need_fwht && !need_a8) return;
    \\
    \\  const uint kb = gid.x;
    \\  const uint nb = a.inter >> 7u;
    \\  const uint c0 = kb * 128u;
    \\  float4 sr = float4(1.0f);
    \\  if (need_fwht) {
    \\    const device float* s = signs_rd + c0;
    \\    sr = float4(s[lane], s[lane + 32u], s[lane + 64u], s[lane + 96u]);
    \\  }
    \\  for (uint r = uint(sg); r < count; r += 4u) {
    \\    const uint bpos = first + r;
    \\    device half* hp = act_rot + ulong(bpos) * ulong(a.inter) + c0;
    \\    float4 z = float4(float(hp[lane]), float(hp[lane + 32u]), float(hp[lane + 64u]), float(hp[lane + 96u]));
    \\    if (need_fwht) {
    \\      z *= sr;
    \\      fwht128_simd4(z, lane);
    \\      const half hx = half(z.x), hy = half(z.y), hz = half(z.z), hw = half(z.w);
    \\      hp[lane +  0u] = hx;
    \\      hp[lane + 32u] = hy;
    \\      hp[lane + 64u] = hz;
    \\      hp[lane + 96u] = hw;
    \\      z = float4(float(hx), float(hy), float(hz), float(hw));
    \\    }
    \\    if (need_a8) {
    \\      const float amax = simd_max(max(max(fabs(z.x), fabs(z.y)), max(fabs(z.z), fabs(z.w))));
    \\      const float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    \\      const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    \\      device char* dst = act_a8 + ulong(bpos) * ulong(a.inter) + c0;
    \\      dst[lane +  0u] = char(clamp(rint(z.x * inv), -127.0f, 127.0f));
    \\      dst[lane + 32u] = char(clamp(rint(z.y * inv), -127.0f, 127.0f));
    \\      dst[lane + 64u] = char(clamp(rint(z.z * inv), -127.0f, 127.0f));
    \\      dst[lane + 96u] = char(clamp(rint(z.w * inv), -127.0f, 127.0f));
    \\      if (lane == 0u) act_a8_sc[ulong(bpos) * ulong(nb) + kb] = sc;
    \\    }
    \\  }
    \\}
;

const metal_nax_source =
    \\#include <metal_stdlib>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\
    \\constant constexpr uint INVALID_SLOT = 0xFFFFFFFFu;
    \\
    \\struct PopUpArgs {
    \\  uint hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, tier, cb, rot_l_up, rot_r_dn, pad0;
    \\};
    \\struct PopDownArgs {
    \\  uint hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, tier, cb, rot_l_dn;
    \\};
    \\struct HiUpArgs {
    \\  uint hidden, inter, experts, topk;
    \\  ulong slot_bytes, off_codes, off_super, off_sub;
    \\  uint hot_fmt, rot_r_dn;
    \\};
    \\struct HiDownArgs {
    \\  uint hidden, inter, experts, topk;
    \\  ulong slot_bytes, off_codes, off_super, off_sub;
    \\  uint hot_fmt, pad0;
    \\};
    \\
    \\constant int8_t SIOQ_CPT_LUT_I8[64] = {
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
    \\inline void sioq_prq_decode8_tg(ushort seed, const threadgroup int8_t* tg_lut, thread char4& lo4, thread char4& hi4) {
    \\  const uint base = uint(seed & 0x7FFFu);
    \\  const int sign = ((seed & 0x8000u) != 0u) ? -1 : 1;
    \\  uint h0 = base * 0x9E3779B1u + 0x85EBCA77u;
    \\  h0 ^= h0 >> 16u; h0 *= 0x7FEB352Du; h0 ^= h0 >> 15u;
    \\  uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
    \\  h1 ^= h1 >> 15u; h1 *= 0x165667B1u; h1 ^= h1 >> 16u;
    \\  lo4 = char4(int8_t(sign * int(tg_lut[(h0 >>  0u) & 63u])),
    \\              int8_t(sign * int(tg_lut[(h0 >>  6u) & 63u])),
    \\              int8_t(sign * int(tg_lut[(h0 >> 12u) & 63u])),
    \\              int8_t(sign * int(tg_lut[(h0 >> 18u) & 63u])));
    \\  hi4 = char4(int8_t(sign * int(tg_lut[(h1 >>  0u) & 63u])),
    \\              int8_t(sign * int(tg_lut[(h1 >>  6u) & 63u])),
    \\              int8_t(sign * int(tg_lut[(h1 >> 12u) & 63u])),
    \\              int8_t(sign * int(tg_lut[(h1 >> 18u) & 63u])));
    \\}
    \\
    \\inline float ergo_relu2_bf16(float x_raw) {
    \\  const float x = float(bfloat(x_raw));
    \\  const float r = max(x, 0.0f);
    \\  return float(bfloat(r * r));
    \\}
    \\
    \\// Metal 4.1 NAX Cold PRQ-I8 up_proj + ReLU^2 -> act_rot (pre-FWHT when rot_r_dn != 0; post-pass handles FWHT + A8).
    \\// Double-buffered tg_w[2][64 * 128] (16 KiB) + direct device int8_t A_i8 -> 115+ TOPS on M5 Ultra!
    \\// Grid: (inter / 64, max_slots, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ergo_prq_up_nax(
    \\    const device ushort* W_up      [[buffer(0)]],
    \\    const device half*   S_up      [[buffer(1)]],
    \\    const device int8_t* x_a8      [[buffer(2)]],
    \\    const device float*  x_a8_sc   [[buffer(3)]],
    \\    const device uint*   hot_table [[buffer(4)]],
    \\    const device uint*   slots     [[buffer(5)]],
    \\    const device uint*   nslots    [[buffer(6)]],
    \\    device half*         act_rot   [[buffer(7)]],
    \\    constant PopUpArgs&  a         [[buffer(8)]],
    \\    uint2                gid       [[threadgroup_position_in_grid]],
    \\    ushort               sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort               lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || hot_table[eid] != INVALID_SLOT) return;
    \\
    \\  const uint n0 = gid.x * 64u;
    \\  const uint t  = uint(sg) * 32u + uint(lane);
    \\  const uint r_w = t >> 1u;
    \\  const uint h_w = t & 1u;
    \\  const uint tm = 32u * (uint(sg) >> 1u);
    \\  const uint tn = 32u * (uint(sg) & 1u);
    \\  const uint nb = a.hidden >> 7u;
    \\
    \\  const device ushort* w_e = W_up + (ulong(eid) * a.per_expert_data) / 2ul;
    \\  const device half*   s_e = S_up + (ulong(eid) * ulong(a.per_expert_scale)) / 2ul;
    \\  const device ushort* w_row = w_e + ulong(n0 + r_w) * ulong(a.hidden >> 3u) + h_w * 8u;
    \\
    \\  threadgroup int8_t tg_w[2][64 * 128];
    \\  threadgroup float  tg_as[2][64];
    \\  threadgroup float  tg_sup[64];
    \\  threadgroup int8_t tg_lut[64];
    \\  if (t < 64u) {
    \\    tg_lut[t] = SIOQ_CPT_LUT_I8[t];
    \\    tg_sup[t] = float(s_e[n0 + t]);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(tg_w[0], dextents<int32_t, 2>(128, 64));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(tg_w[1], dextents<int32_t, 2>(128, 64));
    \\  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_type((device int8_t*)x_a8, dextents<int32_t, 2>(int32_t(a.hidden), 64));
    \\  auto a0_t = tA_type.template slice<128, 32>(0, 0);
    \\  auto b0_t = tB0.template slice<128, 32>(0, 0);
    \\  auto blk_acc = op.template get_destination_cooperative_tensor<
    \\      metal::remove_addrspace_t<decltype(a0_t)>,
    \\      metal::remove_addrspace_t<decltype(b0_t)>, int32_t>();
    \\  const ushort cap = blk_acc.get_capacity();
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 64u) {
    \\    const uint live_m = min(64u, count - r0);
    \\    float f_acc[32];
    \\    #pragma clang loop unroll(full)
    \\    for (ushort i = 0u; i < cap; ++i) f_acc[i] = 0.0f;
    \\
    \\    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
    \\        (device int8_t*)(x_a8 + ulong(first + r0) * ulong(a.hidden)),
    \\        dextents<int32_t, 2>(int32_t(a.hidden), 64));
    \\
    \\    for (uint kb = 0u; kb < nb; ++kb) {
    \\      const uint ping = kb & 1u;
    \\      const device ushort* sb = w_row + ulong(kb) * 16ul;
    \\      threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_w * 128u + h_w * 64u);
    \\      #pragma clang loop unroll(full)
    \\      for (uint g = 0u; g < 8u; ++g) {
    \\        char4 lo4, hi4;
    \\        sioq_prq_decode8_tg(sb[g], tg_lut, lo4, hi4);
    \\        tgw4[g * 2u + 0u] = lo4;
    \\        tgw4[g * 2u + 1u] = hi4;
    \\      }
    \\      if (t < 64u) tg_as[ping][t] = (t < live_m) ? x_a8_sc[ulong(first + r0 + t) * ulong(nb) + kb] : 0.0f;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tm < live_m) {
    \\        auto a_sl = tA.template slice<128, 32>(int32_t(kb * 128u), int32_t(tm));
    \\        if (ping == 0u) {
    \\          auto b_sl = tB0.template slice<128, 32>(0, int32_t(tn));
    \\          op.run(a_sl, b_sl, blk_acc);
    \\        } else {
    \\          auto b_sl = tB1.template slice<128, 32>(0, int32_t(tn));
    \\          op.run(a_sl, b_sl, blk_acc);
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (ushort i = 0u; i < cap; ++i) {
    \\          if (blk_acc.is_valid_element(i)) {
    \\            const auto idx = blk_acc.get_multidimensional_index(i);
    \\            f_acc[i] = fma(float(blk_acc[i]), tg_as[ping][tm + uint(idx[1])], f_acc[i]);
    \\          }
    \\        }
    \\      }
    \\    }
    \\    if (tm < live_m) {
    \\      #pragma clang loop unroll(full)
    \\      for (ushort i = 0u; i < cap; ++i) {
    \\        if (blk_acc.is_valid_element(i)) {
    \\          const auto idx = blk_acc.get_multidimensional_index(i);
    \\          const uint cc = tn + uint(idx[0]);
    \\          const uint rr = tm + uint(idx[1]);
    \\          if (rr < live_m) {
    \\            const float z = ergo_relu2_bf16(f_acc[i] * tg_sup[cc]);
    \\            act_rot[ulong(first + r0 + rr) * ulong(a.inter) + (n0 + cc)] = half(z);
    \\          }
    \\        }
    \\      }
    \\    }
    \\    if (r0 + 64u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Metal 4.1 NAX Cold PRQ-I8 down_proj -> out_f32 (pair-indexed).
    \\// Grid: (hidden / 64, max_slots, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ergo_prq_down_nax(
    \\    const device ushort*  W_dn      [[buffer(0)]],
    \\    const device half*    S_dn      [[buffer(1)]],
    \\    const device int8_t*  act_a8    [[buffer(2)]],
    \\    const device float*   act_a8_sc [[buffer(3)]],
    \\    const device uint*    hot_table [[buffer(4)]],
    \\    const device uint*    slots     [[buffer(5)]],
    \\    const device uint*    nslots    [[buffer(6)]],
    \\    const device uint*    pairs     [[buffer(7)]],
    \\    device float*         out_f32   [[buffer(8)]],
    \\    constant PopDownArgs& a         [[buffer(9)]],
    \\    uint2                 gid       [[threadgroup_position_in_grid]],
    \\    ushort                sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || hot_table[eid] != INVALID_SLOT) return;
    \\
    \\  const uint n0 = gid.x * 64u;
    \\  const uint t  = uint(sg) * 32u + uint(lane);
    \\  const uint r_w = t >> 1u;
    \\  const uint h_w = t & 1u;
    \\  const uint tm = 32u * (uint(sg) >> 1u);
    \\  const uint tn = 32u * (uint(sg) & 1u);
    \\  const uint nb = a.inter >> 7u;
    \\
    \\  const device ushort* w_e = W_dn + (ulong(eid) * a.per_expert_data) / 2ul;
    \\  const device half*   s_e = S_dn + (ulong(eid) * ulong(a.per_expert_scale)) / 2ul;
    \\  const device ushort* w_row = w_e + ulong(n0 + r_w) * ulong(a.inter >> 3u) + h_w * 8u;
    \\
    \\  threadgroup int8_t tg_w[2][64 * 128];
    \\  threadgroup float  tg_as[2][64];
    \\  threadgroup float  tg_sup[64];
    \\  threadgroup uint   tg_pairs[64];
    \\  threadgroup int8_t tg_lut[64];
    \\  if (t < 64u) {
    \\    tg_lut[t] = SIOQ_CPT_LUT_I8[t];
    \\    tg_sup[t] = float(s_e[n0 + t]);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(tg_w[0], dextents<int32_t, 2>(128, 64));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(tg_w[1], dextents<int32_t, 2>(128, 64));
    \\  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_type((device int8_t*)act_a8, dextents<int32_t, 2>(int32_t(a.inter), 64));
    \\  auto a0_t = tA_type.template slice<128, 32>(0, 0);
    \\  auto b0_t = tB0.template slice<128, 32>(0, 0);
    \\  auto blk_acc = op.template get_destination_cooperative_tensor<
    \\      metal::remove_addrspace_t<decltype(a0_t)>,
    \\      metal::remove_addrspace_t<decltype(b0_t)>, int32_t>();
    \\  const ushort cap = blk_acc.get_capacity();
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 64u) {
    \\    const uint live_m = min(64u, count - r0);
    \\    if (t < live_m) tg_pairs[t] = pairs[first + r0 + t];
    \\    float f_acc[32];
    \\    #pragma clang loop unroll(full)
    \\    for (ushort i = 0u; i < cap; ++i) f_acc[i] = 0.0f;
    \\
    \\    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
    \\        (device int8_t*)(act_a8 + ulong(first + r0) * ulong(a.inter)),
    \\        dextents<int32_t, 2>(int32_t(a.inter), 64));
    \\
    \\    for (uint kb = 0u; kb < nb; ++kb) {
    \\      const uint ping = kb & 1u;
    \\      const device ushort* sb = w_row + ulong(kb) * 16ul;
    \\      threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_w * 128u + h_w * 64u);
    \\      #pragma clang loop unroll(full)
    \\      for (uint g = 0u; g < 8u; ++g) {
    \\        char4 lo4, hi4;
    \\        sioq_prq_decode8_tg(sb[g], tg_lut, lo4, hi4);
    \\        tgw4[g * 2u + 0u] = lo4;
    \\        tgw4[g * 2u + 1u] = hi4;
    \\      }
    \\      if (t < 64u) tg_as[ping][t] = (t < live_m) ? act_a8_sc[ulong(first + r0 + t) * ulong(nb) + kb] : 0.0f;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tm < live_m) {
    \\        auto a_sl = tA.template slice<128, 32>(int32_t(kb * 128u), int32_t(tm));
    \\        if (ping == 0u) {
    \\          auto b_sl = tB0.template slice<128, 32>(0, int32_t(tn));
    \\          op.run(a_sl, b_sl, blk_acc);
    \\        } else {
    \\          auto b_sl = tB1.template slice<128, 32>(0, int32_t(tn));
    \\          op.run(a_sl, b_sl, blk_acc);
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (ushort i = 0u; i < cap; ++i) {
    \\          if (blk_acc.is_valid_element(i)) {
    \\            const auto idx = blk_acc.get_multidimensional_index(i);
    \\            f_acc[i] = fma(float(blk_acc[i]), tg_as[ping][tm + uint(idx[1])], f_acc[i]);
    \\          }
    \\        }
    \\      }
    \\    }
    \\    if (tm < live_m) {
    \\      #pragma clang loop unroll(full)
    \\      for (ushort i = 0u; i < cap; ++i) {
    \\        if (blk_acc.is_valid_element(i)) {
    \\          const auto idx = blk_acc.get_multidimensional_index(i);
    \\          const uint cc = tn + uint(idx[0]);
    \\          const uint rr = tm + uint(idx[1]);
    \\          if (rr < live_m) {
    \\            out_f32[ulong(tg_pairs[rr]) * ulong(a.hidden) + (n0 + cc)] = f_acc[i] * tg_sup[cc];
    \\          }
    \\        }
    \\      }
    \\    }
    \\    if (r0 + 64u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Metal 4.1 NAX Hot HSQ4-Unif-G8 (hot_fmt == 1) up_proj + ReLU^2 -> act_rot (ZERO LUT!).
    \\// Grid: (inter / 64, max_slots, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ergo_hsq4_g8_up_nax(
    \\    const device uchar*  hot_pool  [[buffer(0)]],
    \\    const device int8_t* x_a8      [[buffer(1)]],
    \\    const device float*  x_a8_sc   [[buffer(2)]],
    \\    const device uint*   hot_table [[buffer(3)]],
    \\    const device uint*   slots     [[buffer(4)]],
    \\    const device uint*   nslots    [[buffer(5)]],
    \\    device half*         act_rot   [[buffer(6)]],
    \\    constant HiUpArgs&   a         [[buffer(7)]],
    \\    uint2                gid       [[threadgroup_position_in_grid]],
    \\    ushort               sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort               lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u) return;
    \\  const uint hslot = hot_table[eid];
    \\  if (hslot == INVALID_SLOT) return;
    \\
    \\  const device uchar* base  = hot_pool + ulong(hslot) * a.slot_bytes;
    \\  const device uchar* codes = base + a.off_codes;
    \\  const device half*  super = (const device half*)(base + a.off_super);
    \\  const device uchar* subs  = base + a.off_sub;
    \\
    \\  const uint n0 = gid.x * 64u;
    \\  const uint t  = uint(sg) * 32u + uint(lane);
    \\  const uint r_w = t >> 1u;
    \\  const uint h_w = t & 1u;
    \\  const uint tm = 32u * (uint(sg) >> 1u);
    \\  const uint tn = 32u * (uint(sg) & 1u);
    \\  const uint nb = a.hidden >> 7u;
    \\
    \\  const device uchar* wc_row = codes + ulong(n0 + r_w) * ulong(a.hidden >> 1u) + h_w * 32u;
    \\  const device uchar* ws_row = subs  + ulong(n0 + r_w) * ulong(a.hidden >> 5u) + h_w * 2u;
    \\
    \\  threadgroup int8_t tg_w[2][64 * 128];
    \\  threadgroup float  tg_as[2][64];
    \\  threadgroup float  tg_sup[64];
    \\  if (t < 64u) tg_sup[t] = float(super[n0 + t]);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(tg_w[0], dextents<int32_t, 2>(128, 64));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(tg_w[1], dextents<int32_t, 2>(128, 64));
    \\  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_type((device int8_t*)x_a8, dextents<int32_t, 2>(int32_t(a.hidden), 64));
    \\  auto a0_t = tA_type.template slice<128, 32>(0, 0);
    \\  auto b0_t = tB0.template slice<128, 32>(0, 0);
    \\  auto blk_acc = op.template get_destination_cooperative_tensor<
    \\      metal::remove_addrspace_t<decltype(a0_t)>,
    \\      metal::remove_addrspace_t<decltype(b0_t)>, int32_t>();
    \\  const ushort cap = blk_acc.get_capacity();
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 64u) {
    \\    const uint live_m = min(64u, count - r0);
    \\    float f_acc[32];
    \\    #pragma clang loop unroll(full)
    \\    for (ushort i = 0u; i < cap; ++i) f_acc[i] = 0.0f;
    \\
    \\    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
    \\        (device int8_t*)(x_a8 + ulong(first + r0) * ulong(a.hidden)),
    \\        dextents<int32_t, 2>(int32_t(a.hidden), 64));
    \\
    \\    for (uint kb = 0u; kb < nb; ++kb) {
    \\      const uint ping = kb & 1u;
    \\      const device uint* w32 = (const device uint*)(wc_row + ulong(kb) * 64ul);
    \\      const device uchar* cgp = ws_row + ulong(kb) * 4ul;
    \\      const uint cg16 = uint(cgp[0]) | (uint(cgp[1]) << 8u);
    \\      threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_w * 128u + h_w * 64u);
    \\      #pragma clang loop unroll(full)
    \\      for (uint g = 0u; g < 8u; ++g) {
    \\        const int mult = 2 * (4 - int((cg16 >> (g * 2u)) & 3u));
    \\        const uint b4 = w32[g];
    \\        const uint by0 = b4 & 0xFFu, by1 = (b4 >> 8u) & 0xFFu, by2 = (b4 >> 16u) & 0xFFu, by3 = (b4 >> 24u) & 0xFFu;
    \\        tgw4[g * 2u + 0u] = char4(
    \\            int8_t((2 * int(by0 & 15u) - 15) * mult), int8_t((2 * int(by0 >> 4u) - 15) * mult),
    \\            int8_t((2 * int(by1 & 15u) - 15) * mult), int8_t((2 * int(by1 >> 4u) - 15) * mult));
    \\        tgw4[g * 2u + 1u] = char4(
    \\            int8_t((2 * int(by2 & 15u) - 15) * mult), int8_t((2 * int(by2 >> 4u) - 15) * mult),
    \\            int8_t((2 * int(by3 & 15u) - 15) * mult), int8_t((2 * int(by3 >> 4u) - 15) * mult));
    \\      }
    \\      if (t < 64u) tg_as[ping][t] = (t < live_m) ? x_a8_sc[ulong(first + r0 + t) * ulong(nb) + kb] : 0.0f;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tm < live_m) {
    \\        auto a_sl = tA.template slice<128, 32>(int32_t(kb * 128u), int32_t(tm));
    \\        if (ping == 0u) {
    \\          auto b_sl = tB0.template slice<128, 32>(0, int32_t(tn));
    \\          op.run(a_sl, b_sl, blk_acc);
    \\        } else {
    \\          auto b_sl = tB1.template slice<128, 32>(0, int32_t(tn));
    \\          op.run(a_sl, b_sl, blk_acc);
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (ushort i = 0u; i < cap; ++i) {
    \\          if (blk_acc.is_valid_element(i)) {
    \\            const auto idx = blk_acc.get_multidimensional_index(i);
    \\            f_acc[i] = fma(float(blk_acc[i]), tg_as[ping][tm + uint(idx[1])], f_acc[i]);
    \\          }
    \\        }
    \\      }
    \\    }
    \\    if (tm < live_m) {
    \\      #pragma clang loop unroll(full)
    \\      for (ushort i = 0u; i < cap; ++i) {
    \\        if (blk_acc.is_valid_element(i)) {
    \\          const auto idx = blk_acc.get_multidimensional_index(i);
    \\          const uint cc = tn + uint(idx[0]);
    \\          const uint rr = tm + uint(idx[1]);
    \\          if (rr < live_m) {
    \\            const float z = ergo_relu2_bf16(f_acc[i] * tg_sup[cc]);
    \\            act_rot[ulong(first + r0 + rr) * ulong(a.inter) + (n0 + cc)] = half(z);
    \\          }
    \\        }
    \\      }
    \\    }
    \\    if (r0 + 64u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Metal 4.1 NAX Hot HSQ4-Unif-G8 (hot_fmt == 1) down_proj -> out_f32 (ZERO LUT, pair-indexed!).
    \\// Grid: (hidden / 64, max_slots, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ergo_hsq4_g8_down_nax(
    \\    const device uchar*  hot_pool  [[buffer(0)]],
    \\    const device int8_t* act_a8    [[buffer(1)]],
    \\    const device float*  act_a8_sc [[buffer(2)]],
    \\    const device uint*   hot_table [[buffer(3)]],
    \\    const device uint*   slots     [[buffer(4)]],
    \\    const device uint*   nslots    [[buffer(5)]],
    \\    const device uint*   pairs     [[buffer(6)]],
    \\    device float*        out_f32   [[buffer(7)]],
    \\    constant HiDownArgs& a         [[buffer(8)]],
    \\    uint2                gid       [[threadgroup_position_in_grid]],
    \\    ushort               sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort               lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u) return;
    \\  const uint hslot = hot_table[eid];
    \\  if (hslot == INVALID_SLOT) return;
    \\
    \\  const device uchar* base  = hot_pool + ulong(hslot) * a.slot_bytes;
    \\  const device uchar* codes = base + a.off_codes;
    \\  const device half*  super = (const device half*)(base + a.off_super);
    \\  const device uchar* subs  = base + a.off_sub;
    \\
    \\  const uint n0 = gid.x * 64u;
    \\  const uint t  = uint(sg) * 32u + uint(lane);
    \\  const uint r_w = t >> 1u;
    \\  const uint h_w = t & 1u;
    \\  const uint tm = 32u * (uint(sg) >> 1u);
    \\  const uint tn = 32u * (uint(sg) & 1u);
    \\  const uint nb = a.inter >> 7u;
    \\
    \\  const device uchar* wc_row = codes + ulong(n0 + r_w) * ulong(a.inter >> 1u) + h_w * 32u;
    \\  const device uchar* ws_row = subs  + ulong(n0 + r_w) * ulong(a.inter >> 5u) + h_w * 2u;
    \\
    \\  threadgroup int8_t tg_w[2][64 * 128];
    \\  threadgroup float  tg_as[2][64];
    \\  threadgroup float  tg_sup[64];
    \\  threadgroup uint   tg_pairs[64];
    \\  if (t < 64u) tg_sup[t] = float(super[n0 + t]);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB0(tg_w[0], dextents<int32_t, 2>(128, 64));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB1(tg_w[1], dextents<int32_t, 2>(128, 64));
    \\  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_type((device int8_t*)act_a8, dextents<int32_t, 2>(int32_t(a.inter), 64));
    \\  auto a0_t = tA_type.template slice<128, 32>(0, 0);
    \\  auto b0_t = tB0.template slice<128, 32>(0, 0);
    \\  auto blk_acc = op.template get_destination_cooperative_tensor<
    \\      metal::remove_addrspace_t<decltype(a0_t)>,
    \\      metal::remove_addrspace_t<decltype(b0_t)>, int32_t>();
    \\  const ushort cap = blk_acc.get_capacity();
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 64u) {
    \\    const uint live_m = min(64u, count - r0);
    \\    if (t < live_m) tg_pairs[t] = pairs[first + r0 + t];
    \\    float f_acc[32];
    \\    #pragma clang loop unroll(full)
    \\    for (ushort i = 0u; i < cap; ++i) f_acc[i] = 0.0f;
    \\
    \\    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
    \\        (device int8_t*)(act_a8 + ulong(first + r0) * ulong(a.inter)),
    \\        dextents<int32_t, 2>(int32_t(a.inter), 64));
    \\
    \\    for (uint kb = 0u; kb < nb; ++kb) {
    \\      const uint ping = kb & 1u;
    \\      const device uint* w32 = (const device uint*)(wc_row + ulong(kb) * 64ul);
    \\      const device uchar* cgp = ws_row + ulong(kb) * 4ul;
    \\      const uint cg16 = uint(cgp[0]) | (uint(cgp[1]) << 8u);
    \\      threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_w * 128u + h_w * 64u);
    \\      #pragma clang loop unroll(full)
    \\      for (uint g = 0u; g < 8u; ++g) {
    \\        const int mult = 2 * (4 - int((cg16 >> (g * 2u)) & 3u));
    \\        const uint b4 = w32[g];
    \\        const uint by0 = b4 & 0xFFu, by1 = (b4 >> 8u) & 0xFFu, by2 = (b4 >> 16u) & 0xFFu, by3 = (b4 >> 24u) & 0xFFu;
    \\        tgw4[g * 2u + 0u] = char4(
    \\            int8_t((2 * int(by0 & 15u) - 15) * mult), int8_t((2 * int(by0 >> 4u) - 15) * mult),
    \\            int8_t((2 * int(by1 & 15u) - 15) * mult), int8_t((2 * int(by1 >> 4u) - 15) * mult));
    \\        tgw4[g * 2u + 1u] = char4(
    \\            int8_t((2 * int(by2 & 15u) - 15) * mult), int8_t((2 * int(by2 >> 4u) - 15) * mult),
    \\            int8_t((2 * int(by3 & 15u) - 15) * mult), int8_t((2 * int(by3 >> 4u) - 15) * mult));
    \\      }
    \\      if (t < 64u) tg_as[ping][t] = (t < live_m) ? act_a8_sc[ulong(first + r0 + t) * ulong(nb) + kb] : 0.0f;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (tm < live_m) {
    \\        auto a_sl = tA.template slice<128, 32>(int32_t(kb * 128u), int32_t(tm));
    \\        if (ping == 0u) {
    \\          auto b_sl = tB0.template slice<128, 32>(0, int32_t(tn));
    \\          op.run(a_sl, b_sl, blk_acc);
    \\        } else {
    \\          auto b_sl = tB1.template slice<128, 32>(0, int32_t(tn));
    \\          op.run(a_sl, b_sl, blk_acc);
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (ushort i = 0u; i < cap; ++i) {
    \\          if (blk_acc.is_valid_element(i)) {
    \\            const auto idx = blk_acc.get_multidimensional_index(i);
    \\            f_acc[i] = fma(float(blk_acc[i]), tg_as[ping][tm + uint(idx[1])], f_acc[i]);
    \\          }
    \\        }
    \\      }
    \\    }
    \\    if (tm < live_m) {
    \\      #pragma clang loop unroll(full)
    \\      for (ushort i = 0u; i < cap; ++i) {
    \\        if (blk_acc.is_valid_element(i)) {
    \\          const auto idx = blk_acc.get_multidimensional_index(i);
    \\          const uint cc = tn + uint(idx[0]);
    \\          const uint rr = tm + uint(idx[1]);
    \\          if (rr < live_m) {
    \\            out_f32[ulong(tg_pairs[rr]) * ulong(a.hidden) + (n0 + cc)] = f_acc[i] * tg_sup[cc];
    \\          }
    \\        }
    \\      }
    \\    }
    \\    if (r0 + 64u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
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
    map: tfq5.MappedFile,
    buf: mtl.Buffer,
    payload_offset: u64,
};

const TensorView = struct {
    shard_idx: u32 = 0,
    data_off: usize = 0,
    scale_off: usize = 0,
    per_expert_data: u64 = 0,
    per_expert_scale: u32 = 0,
    tier: u32 = SIOQ_TIER_TRELLIS_I8,
    codebook: u32 = SIOQ_CB_POP25,
    rotation: u32 = SIOQ_ROT_H128,
    tensor_flags: u8 = 0,
    rate_q4: u32 = 0,
    state_bits: u32 = 16,
    rot_seed_left: u64 = 0,
    rot_seed_right: u64 = 0,
};

fn hasRotation(tv: TensorView) bool {
    return tv.rotation != SIOQ_ROT_NONE and (tv.tensor_flags & SIOQ_TFLAG_CURVETQ_NOROT) == 0;
}

const LayerViews = struct {
    present: bool = false,
    up: TensorView = .{},
    dn: TensorView = .{},
    signs_r_in_off: usize = 0,
    signs_l_up_off: usize = 0,
    signs_r_dn_off: usize = 0,
    signs_l_dn_off: usize = 0,
};

const HiLayerFile = struct {
    fd: c_int = -1,
    payload_offset: u64 = 0,
    expert_stride: u64 = 0,
    num_experts: u32 = 0,
    hot_fmt: u32 = 0, // 0 = HI4_ROW_U4, 1 = HSQ4-Unif-G8, 2 = HSQ4-Gauss-G16
};

const PoolSlot = struct {
    in_use: bool = false,
    layer: u16 = 0,
    expert: u16 = 0,
    last_touch_step: u64 = 0,
    last_touch_ns: u64 = 0,
    pin_until_step: u64 = 0,
};

const CLOCK_MONOTONIC_RAW: c_int = 4;
inline fn ergoNowNs() u64 {
    return posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}
inline fn ergoStaleMult(idle_steps: u64, idle_ns: u64) f32 {
    const step_d: f32 = if (idle_steps > 0) @exp(-@as(f32, @floatFromInt(idle_steps)) / 256.0) else 1.0;
    const idle_s: f64 = @as(f64, @floatFromInt(idle_ns)) * 1e-9;
    const time_d: f32 = if (idle_s > 0.0) @floatCast(@exp(-idle_s / 180.0)) else 1.0;
    return @max(1e-4, step_d * time_d);
}
inline fn ergoIsStale(idle_steps: u64, idle_ns: u64) bool {
    return idle_steps >= 512 or (@as(f64, @floatFromInt(idle_ns)) * 1e-9) >= 300.0;
}

const SwapJob = struct {
    layer: u16 = 0,
    expert: u16 = 0,
    staging_slot: u32 = INVALID_SLOT,
    victim_slot: u32 = INVALID_SLOT,
    ok: bool = false,
};

fn parseModeEnv() Mode {
    const raw = posix_c.getenv("TF_ERGO_DYNAMOE_MODE") orelse return .adaptive;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0")) return .off;
    if (std.mem.eql(u8, s, "static")) return .static;
    return .adaptive;
}

fn detectSystemRamGiB() u64 {
    var memsize: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (posix_c.sysctlbyname("hw.memsize", &memsize, &len, null, 0) == 0 and len == @sizeOf(u64)) {
        return memsize / (1024 * 1024 * 1024);
    }
    return 0;
}

fn parseHotGibEnv() u64 {
    if (posix_c.getenv("TF_ERGO_DYNAMOE_HOT_GIB")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseInt(u64, s, 10)) |v| return v else |_| {}
    }
    const ram_gib = detectSystemRamGiB();
    if (ram_gib >= 400) return 128; // Default 128 GiB fixed wired hot pool on 512 GiB M5 Ultra
    return 64; // Default 64 GiB fixed wired hot pool on <= 256 GiB systems
}

pub const Store = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    num_layers: u32,
    first_moe_layer: u32,
    num_moe_layers: u32,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
    mode: Mode,
    hi_layout: HiSlotLayout,

    cold_shards: []ColdShard,
    cold_weights_sha256: [32]u8,
    total_bytes: usize = 0,
    layers: []LayerViews,
    signs_buf: mtl.Buffer,

    // Scratch & routing/hot-table GPU buffers
    x_rot: mtl.Buffer,
    act_rot: mtl.Buffer,
    x_a8: ?mtl.Buffer = null,
    x_a8_sc: ?mtl.Buffer = null,
    act_a8: ?mtl.Buffer = null,
    act_a8_sc: ?mtl.Buffer = null,
    slots_buf: mtl.Buffer,
    nslots_buf: mtl.Buffer,
    pairs_buf: mtl.Buffer,
    hot_table_buf: mtl.Buffer, // u32[num_layers * num_experts] -> pool slot or INVALID_SLOT
    tally_buf: mtl.Buffer, // u32[num_layers * num_experts]
    scratch_max_rows: u32,

    // Compiled Metal 3.1+ scalar & pre/post pipelines
    p_fwht_x: mtl.Pipeline,
    p_bucket: mtl.Pipeline,
    p_pop_up: mtl.Pipeline,
    p_pop_dn: mtl.Pipeline,
    p_hi4_up: mtl.Pipeline,
    p_hi4_dn: mtl.Pipeline,
    p_gather_x_a8: mtl.Pipeline,
    p_act_post_a8: mtl.Pipeline,

    // Optional Metal 4.1 NAX prefill pipelines (M5 Ultra hardware tensor_ops)
    has_nax: bool = false,
    p_prq_up_nax: ?mtl.Pipeline = null,
    p_prq_dn_nax: ?mtl.Pipeline = null,
    p_hsq4_g8_up_nax: ?mtl.Pipeline = null,
    p_hsq4_g8_dn_nax: ?mtl.Pipeline = null,

    // Hot SIOQHI01 HI4_ROW_U4 companion + single fixed wired MTLBuffer pool
    hi_files: [MAX_LAYERS]HiLayerFile = @splat(.{}),
    has_hi: bool = false,
    hot_pool: ?mtl.Buffer = null,
    total_slots: u32 = 0,
    active_slots: u32 = 0,
    slots: []PoolSlot = &.{},
    expert_to_slot: []u32 = &.{},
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

    // Telemetry & Soft-LRU / Shift-Boost state
    step: u64 = 0,
    total_routed: u64 = 0,
    total_hits: u64 = 0,
    promotions: u64 = 0,
    evictions: u64 = 0,
    soft_lru_evictions: u64 = 0,
    shift_boosts: u64 = 0,
    shift_boost_waves: u32 = 0,
    recent_hit_rates: [8]f32 = @splat(0.0),
    recent_hit_count: usize = 0,
    recent_hit_pos: usize = 0,
    pread_errors: u64 = 0,

    pub fn open(a: std.mem.Allocator, ctx: *mtl.Context, c: cfg_mod.ModelConfig, dir: []const u8) !?*Store {
        if (c.arch != .ergo) return null;

        const multi_p = try std.fs.path.join(a, &.{ dir, "moe_pop25-00000.sioq" });
        defer a.free(multi_p);
        const single_p = try std.fs.path.join(a, &.{ dir, "moe_pop25.sioq" });
        defer a.free(single_p);

        var is_multi = true;
        var map0_opt = try tfq5.MappedFile.map(a, multi_p);
        if (map0_opt == null) {
            is_multi = false;
            map0_opt = try tfq5.MappedFile.map(a, single_p);
        }
        const map0 = map0_opt orelse return null;
        errdefer map0.deinit();

        const H: u32 = @intCast(c.hidden_size);
        const N: u32 = @intCast(c.moe_intermediate_size);
        const E: u32 = @intCast(c.n_routed_experts);
        const L: u32 = @intCast(c.num_layers);
        const topk: u32 = @intCast(c.num_experts_per_tok);
        if ((H & 127) != 0 or (N & 127) != 0 or L > MAX_LAYERS or E > MAX_EXPERTS) return error.BadExpertShape;

        const hdr0 = try sioq.validateHeader(map0.bytes, 0);
        if (hdr0.version_major < 8 or hdr0.version_major > 9) return error.Unsupported;
        const n_shards: usize = @intCast(hdr0.shard_count);
        const n_tensors: usize = @intCast(hdr0.tensor_count);
        const tbl_off: usize = @intCast(hdr0.tensor_table_offset);
        if (tbl_off + n_tensors * @sizeOf(sioq.TensorDesc) > map0.bytes.len) return error.SioqTruncated;

        const cold_shards = try a.alloc(ColdShard, n_shards);
        errdefer a.free(cold_shards);
        var opened: usize = 0;
        errdefer for (cold_shards[0..opened]) |s| {
            ctx.freeBuffer(s.buf);
            s.map.deinit();
        };

        var total_cold: usize = 0;
        {
            const p_off: usize = @intCast(hdr0.payload_offset);
            const p_len: usize = @intCast(hdr0.payload_bytes);
            const b0 = try ctx.allocBufferNoCopy(map0.bytes.ptr + p_off, p_len);
            cold_shards[0] = .{ .map = map0, .buf = b0, .payload_offset = hdr0.payload_offset };
            opened = 1;
            total_cold += p_len;
        }
        for (1..n_shards) |si| {
            const sp = try std.fmt.allocPrint(a, "{s}/moe_pop25-{d:0>5}.sioq", .{ dir, si });
            defer a.free(sp);
            const mf = (try tfq5.MappedFile.map(a, sp)) orelse return error.MissingShard;
            errdefer mf.deinit();
            const sh = try sioq.validateHeader(mf.bytes, @intCast(si));
            const p_off: usize = @intCast(sh.payload_offset);
            const p_len: usize = @intCast(sh.payload_bytes);
            const b = try ctx.allocBufferNoCopy(mf.bytes.ptr + p_off, p_len);
            cold_shards[si] = .{ .map = mf, .buf = b, .payload_offset = sh.payload_offset };
            opened = si + 1;
            total_cold += p_len;
        }

        // Parse authoritative shard-0 TensorDesc table
        const layer_views = try a.alloc(LayerViews, L);
        errdefer a.free(layer_views);
        @memset(layer_views, .{});
        const seen = try a.alloc([2]bool, L);
        defer a.free(seen);
        @memset(seen, .{ false, false });

        const desc_sz = @sizeOf(sioq.TensorDesc);
        for (0..n_tensors) |ti| {
            var d: sioq.TensorDesc = undefined;
            @memcpy(std.mem.asBytes(&d), cold_shards[0].map.bytes[tbl_off + ti * desc_sz ..][0..desc_sz]);
            const parsed = sioq.parseErgoBankName(d.nameSlice()) orelse continue;
            if (parsed.layer_idx >= L) continue;
            const is_trellis = (d.tier == SIOQ_TIER_TRELLIS_I8);
            const is_prq = (d.tier == SIOQ_TIER_PRQ_I8);
            if (!is_trellis and !is_prq) return error.Unsupported;
            if (d.rotation != SIOQ_ROT_H128 and d.rotation != SIOQ_ROT_NONE) return error.Unsupported;
            if (is_trellis) {
                if (d.codebook != SIOQ_CB_POP25 and d.codebook != SIOQ_CB_CPT_I8) return error.Unsupported;
                if (d.scale_mode != SIOQ_SCALE_TILE128_FP16) return error.Unsupported;
                if (d.state_bits != 12 and d.state_bits != 16) return error.Unsupported;
            } else {
                if (d.scale_mode != SIOQ_SCALE_HI_ROW_F16) return error.Unsupported;
            }
            if (d.shard_index >= n_shards or d.num_experts != E) return error.SioqBadHeader;
            const want_rows: u32 = if (parsed.is_down) H else N;
            const want_cols: u32 = if (parsed.is_down) N else H;
            if (d.rows != want_rows or d.cols != want_cols) return error.BadExpertShape;
            const sh_poff = cold_shards[d.shard_index].payload_offset;
            if (d.data_offset < sh_poff or d.scale_offset < sh_poff) return error.SioqBadHeader;
            const tv = TensorView{
                .shard_idx = d.shard_index,
                .data_off = @intCast(d.data_offset - sh_poff),
                .scale_off = @intCast(d.scale_offset - sh_poff),
                .per_expert_data = d.data_bytes / d.num_experts,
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
            if (!parsed.is_down) {
                layer_views[parsed.layer_idx].up = tv;
                seen[parsed.layer_idx][0] = true;
            } else {
                layer_views[parsed.layer_idx].dn = tv;
                seen[parsed.layer_idx][1] = true;
            }
        }

        var first_moe: u32 = L;
        var moe_cnt: u32 = 0;
        for (0..L) |li| {
            if (c.isErgoMoeLayer(li)) {
                if (!seen[li][0] or !seen[li][1]) return error.MissingTensor;
                layer_views[li].present = true;
                if (first_moe == L) first_moe = @intCast(li);
                moe_cnt += 1;
            }
        }

        // Precompute SplitMix64 FWHT-128 sign buffers
        const per_layer_floats: usize = @as(usize, H) * 2 + @as(usize, N) * 2;
        const signs_bytes: usize = @as(usize, L) * per_layer_floats * @sizeOf(f32);
        const signs_buf = try ctx.allocBuffer(signs_bytes);
        errdefer ctx.freeBuffer(signs_buf);
        const signs_f32 = signs_buf.slice(f32, @as(usize, L) * per_layer_floats);
        for (0..L) |li| {
            if (!layer_views[li].present) continue;
            const up_rot = hasRotation(layer_views[li].up);
            const dn_rot = hasRotation(layer_views[li].dn);
            var cur = li * per_layer_floats;
            layer_views[li].signs_r_in_off = cur * @sizeOf(f32);
            if (up_rot) {
                fillSigns(layer_views[li].up.rot_seed_right, signs_f32[cur..][0..H]);
            } else {
                @memset(signs_f32[cur..][0..H], 1.0);
            }
            cur += H;
            layer_views[li].signs_l_up_off = cur * @sizeOf(f32);
            if (layer_views[li].up.tier == SIOQ_TIER_TRELLIS_I8 and up_rot) {
                fillSigns(layer_views[li].up.rot_seed_left, signs_f32[cur..][0..N]);
            } else {
                @memset(signs_f32[cur..][0..N], 1.0);
            }
            cur += N;
            layer_views[li].signs_r_dn_off = cur * @sizeOf(f32);
            if (dn_rot) {
                fillSigns(layer_views[li].dn.rot_seed_right, signs_f32[cur..][0..N]);
            } else {
                @memset(signs_f32[cur..][0..N], 1.0);
            }
            cur += N;
            layer_views[li].signs_l_dn_off = cur * @sizeOf(f32);
            if (layer_views[li].dn.tier == SIOQ_TIER_TRELLIS_I8 and dn_rot) {
                fillSigns(layer_views[li].dn.rot_seed_left, signs_f32[cur..][0..H]);
            } else {
                @memset(signs_f32[cur..][0..H], 1.0);
            }
        }

        const init_rows: u32 = 128;
        const x_rot = try ctx.allocBuffer(@as(usize, init_rows) * H * 2);
        errdefer ctx.freeBuffer(x_rot);
        const act_rot = try ctx.allocBuffer(@as(usize, init_rows) * topk * N * 2);
        errdefer ctx.freeBuffer(act_rot);
        const slots_buf = try ctx.allocBuffer(@as(usize, E) * 3 * @sizeOf(u32));
        errdefer ctx.freeBuffer(slots_buf);
        const nslots_buf = try ctx.allocBuffer(256);
        errdefer ctx.freeBuffer(nslots_buf);
        const pairs_buf = try ctx.allocBuffer(@as(usize, init_rows) * topk * @sizeOf(u32));
        errdefer ctx.freeBuffer(pairs_buf);

        const n_total: usize = @as(usize, L) * E;
        const hot_table_buf = try ctx.allocBuffer(@max(n_total * @sizeOf(u32), 256));
        errdefer ctx.freeBuffer(hot_table_buf);
        @memset(hot_table_buf.slice(u32, n_total), INVALID_SLOT);

        const tally_buf = try ctx.allocBuffer(@max(n_total * @sizeOf(u32), 256));
        errdefer ctx.freeBuffer(tally_buf);
        @memset(tally_buf.slice(u32, n_total), 0);

        const lib = try ctx.compileSource(metal_source, .fast);
        defer lib.deinit();
        const p_fwht_x = try ctx.makePipeline(lib, "tf_ergo_pop25_fwht_x");
        errdefer p_fwht_x.deinit();
        const p_bucket = try ctx.makePipeline(lib, "tf_ergo_bucket_slots");
        errdefer p_bucket.deinit();
        const p_pop_up = try ctx.makePipeline(lib, "tf_ergo_pop25_up");
        errdefer p_pop_up.deinit();
        const p_pop_dn = try ctx.makePipeline(lib, "tf_ergo_pop25_down");
        errdefer p_pop_dn.deinit();
        const p_hi4_up = try ctx.makePipeline(lib, "tf_ergo_hi4_up");
        errdefer p_hi4_up.deinit();
        const p_hi4_dn = try ctx.makePipeline(lib, "tf_ergo_hi4_down");
        errdefer p_hi4_dn.deinit();
        const p_gather_x_a8 = try ctx.makePipeline(lib, "tf_ergo_gather_x_a8_b128");
        errdefer p_gather_x_a8.deinit();
        const p_act_post_a8 = try ctx.makePipeline(lib, "tf_ergo_act_post_a8");
        errdefer p_act_post_a8.deinit();

        // Optional Metal 4.1 NAX prefill pipelines for cold PRQ-I8 and hot HSQ4-Unif-G8
        var has_nax = false;
        var p_prq_up_nax: ?mtl.Pipeline = null;
        var p_prq_dn_nax: ?mtl.Pipeline = null;
        var p_hsq4_g8_up_nax: ?mtl.Pipeline = null;
        var p_hsq4_g8_dn_nax: ?mtl.Pipeline = null;
        if (!ctx.force_simd) {
            if (ctx.compileSourceM4(metal_nax_source, .fast)) |lib_nax| {
                defer lib_nax.deinit();
                const p1 = ctx.makePipeline(lib_nax, "tf_ergo_prq_up_nax") catch null;
                const p2 = if (p1 != null) ctx.makePipeline(lib_nax, "tf_ergo_prq_down_nax") catch null else null;
                const p3 = if (p2 != null) ctx.makePipeline(lib_nax, "tf_ergo_hsq4_g8_up_nax") catch null else null;
                const p4 = if (p3 != null) ctx.makePipeline(lib_nax, "tf_ergo_hsq4_g8_down_nax") catch null else null;
                if (p1 != null and p2 != null and p3 != null and p4 != null) {
                    p_prq_up_nax = p1;
                    p_prq_dn_nax = p2;
                    p_hsq4_g8_up_nax = p3;
                    p_hsq4_g8_dn_nax = p4;
                    has_nax = true;
                } else {
                    if (p4) |p| p.deinit();
                    if (p3) |p| p.deinit();
                    if (p2) |p| p.deinit();
                    if (p1) |p| p.deinit();
                }
            } else |_| {}
        }
        errdefer if (p_prq_up_nax) |p| p.deinit();
        errdefer if (p_prq_dn_nax) |p| p.deinit();
        errdefer if (p_hsq4_g8_up_nax) |p| p.deinit();
        errdefer if (p_hsq4_g8_dn_nax) |p| p.deinit();

        var x_a8: ?mtl.Buffer = null;
        var x_a8_sc: ?mtl.Buffer = null;
        var act_a8: ?mtl.Buffer = null;
        var act_a8_sc: ?mtl.Buffer = null;
        if (has_nax) {
            const pad_pairs: usize = @as(usize, init_rows) * topk + 64;
            x_a8 = try ctx.allocBuffer(pad_pairs * H);
            x_a8_sc = try ctx.allocBuffer(pad_pairs * (H / 128) * @sizeOf(f32));
            act_a8 = try ctx.allocBuffer(pad_pairs * N);
            act_a8_sc = try ctx.allocBuffer(pad_pairs * (N / 128) * @sizeOf(f32));
        }
        errdefer if (x_a8) |b| ctx.freeBuffer(b);
        errdefer if (x_a8_sc) |b| ctx.freeBuffer(b);
        errdefer if (act_a8) |b| ctx.freeBuffer(b);
        errdefer if (act_a8_sc) |b| ctx.freeBuffer(b);

        const dm = try a.create(Store);
        errdefer a.destroy(dm);
        dm.* = .{
            .a = a,
            .ctx = ctx,
            .num_layers = L,
            .first_moe_layer = first_moe,
            .num_moe_layers = moe_cnt,
            .num_experts = E,
            .hidden = H,
            .inter = N,
            .topk = topk,
            .mode = parseModeEnv(),
            .hi_layout = HiSlotLayout.compute(H, N),
            .cold_shards = cold_shards,
            .cold_weights_sha256 = hdr0.weights_sha256,
            .total_bytes = total_cold,
            .layers = layer_views,
            .signs_buf = signs_buf,
            .x_rot = x_rot,
            .act_rot = act_rot,
            .x_a8 = x_a8,
            .x_a8_sc = x_a8_sc,
            .act_a8 = act_a8,
            .act_a8_sc = act_a8_sc,
            .slots_buf = slots_buf,
            .nslots_buf = nslots_buf,
            .pairs_buf = pairs_buf,
            .hot_table_buf = hot_table_buf,
            .tally_buf = tally_buf,
            .scratch_max_rows = init_rows,
            .p_fwht_x = p_fwht_x,
            .p_bucket = p_bucket,
            .p_pop_up = p_pop_up,
            .p_pop_dn = p_pop_dn,
            .p_hi4_up = p_hi4_up,
            .p_hi4_dn = p_hi4_dn,
            .p_gather_x_a8 = p_gather_x_a8,
            .p_act_post_a8 = p_act_post_a8,
            .has_nax = has_nax,
            .p_prq_up_nax = p_prq_up_nax,
            .p_prq_dn_nax = p_prq_dn_nax,
            .p_hsq4_g8_up_nax = p_hsq4_g8_up_nax,
            .p_hsq4_g8_dn_nax = p_hsq4_g8_dn_nax,
        };

        if (dm.mode != .off) {
            try dm.initHotCompanion(dir);
        }
        ctx.commitResidency();

        const cold_codec: []const u8 = if (dm.layers[first_moe].up.tier == SIOQ_TIER_PRQ_I8)
            "PRQ-I8"
        else if (dm.layers[first_moe].up.codebook == SIOQ_CB_CPT_I8)
            (if (!hasRotation(dm.layers[first_moe].up)) "CPT-I8/CurveTQ" else "CPT-I8")
        else if (!hasRotation(dm.layers[first_moe].up))
            "POP25/CurveTQ"
        else
            "POP25";
        const hot_codec: []const u8 = if (!dm.has_hi)
            "HI4"
        else switch (dm.hi_files[first_moe].hot_fmt) {
            1 => "HSQ4-Unif-G8",
            2 => "HSQ4-Gauss-G16",
            else => "HI4_ROW_U4",
        };
        std.debug.print(
            "Ergo SiOQ v0.9.3 DynaMoE: cold {s} ({d} shards, {d:.2} GiB zero-copy, rate_q4={d}, {d}b) | hot {s} mode={s} ({d} active + {d} staging slots, {d:.2} GiB fixed pool) | nax={}\n",
            .{
                cold_codec,
                dm.cold_shards.len,
                @as(f64, @floatFromInt(total_cold)) / (1024.0 * 1024.0 * 1024.0),
                dm.layers[first_moe].up.rate_q4,
                dm.layers[first_moe].up.state_bits,
                hot_codec,
                @tagName(dm.mode),
                dm.active_slots,
                if (dm.total_slots > dm.active_slots) dm.total_slots - dm.active_slots else 0,
                @as(f64, @floatFromInt(@as(u64, dm.total_slots) * dm.hi_layout.slot_bytes)) / (1024.0 * 1024.0 * 1024.0),
                dm.has_nax,
            },
        );
        return dm;
    }

    fn initHotCompanion(dm: *Store, dir: []const u8) !void {
        const hot_gib = parseHotGibEnv();
        if (hot_gib == 0) {
            dm.mode = .off;
            return;
        }
        const hot_subdirs = [_][]const u8{ "hot_hi4", "hot_hsq4" };
        var found_subdir: ?[]const u8 = null;
        for (hot_subdirs) |sub| {
            const p0 = try std.fmt.allocPrintSentinel(dm.a, "{s}/{s}/layer_{d:0>2}.sioqhi", .{ dir, sub, dm.first_moe_layer }, 0);
            defer dm.a.free(p0);
            const fd0 = posix_c.open(p0, O_RDONLY);
            if (fd0 >= 0) {
                _ = posix_c.close(fd0);
                found_subdir = sub;
                break;
            }
        }
        const hot_subdir = found_subdir orelse {
            dm.mode = .off;
            return;
        };

        for (0..dm.num_layers) |li| {
            if (!dm.layers[li].present) continue;
            const lp = try std.fmt.allocPrintSentinel(dm.a, "{s}/{s}/layer_{d:0>2}.sioqhi", .{ dir, hot_subdir, li }, 0);
            defer dm.a.free(lp);
            const fd = posix_c.open(lp, O_RDONLY);
            if (fd < 0) return error.MissingHotCompanion;
            _ = posix_c.fcntl(fd, F_NOCACHE, @as(c_int, 1));
            const hdr = validateHiHeaderFd(fd, dm.cold_weights_sha256) catch |err| {
                _ = posix_c.close(fd);
                return err;
            };
            const hot_fmt: u32 = if (hdr.hot_tier == SIOQ_TIER_HI4 and hdr.scale_mode == SIOQ_SCALE_HI4_ROW_U4)
                0
            else if (hdr.hot_tier == SIOQ_TIER_HSQ4 and hdr.scale_mode == SIOQ_SCALE_HSQ4_ROW_U2_G8)
                1
            else if (hdr.hot_tier == SIOQ_TIER_HSQ4 and hdr.scale_mode == SIOQ_SCALE_HSQ4_ROW_U4_G16)
                2
            else {
                _ = posix_c.close(fd);
                return error.BadHotCompanion;
            };
            if (hdr.companion_kind != HI_KIND_FULL_REPLACE or
                hdr.expert_stride != dm.hi_layout.slot_bytes or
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
                .hot_fmt = hot_fmt,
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

        dm.loadSensitivity(dir);

        const max_possible: u32 = @intCast(@min(
            (hot_gib * (1024 * 1024 * 1024)) / dm.hi_layout.slot_bytes,
            @as(u64, dm.num_moe_layers) * dm.num_experts,
        ));
        if (max_possible < dm.num_moe_layers) {
            dm.mode = .off;
            return;
        }
        const staging: u32 = if (dm.mode == .adaptive and max_possible > STAGING_SLOTS + dm.num_moe_layers * MIN_LAYER_FLOOR)
            STAGING_SLOTS
        else
            0;
        dm.total_slots = max_possible;
        dm.active_slots = max_possible - staging;
        dm.slots = try dm.a.alloc(PoolSlot, dm.total_slots);
        @memset(dm.slots, .{});

        const pool_bytes: usize = @intCast(@as(u64, dm.total_slots) * dm.hi_layout.slot_bytes);
        const pool_buf = try dm.ctx.allocBuffer(pool_bytes);
        dm.hot_pool = pool_buf;
        dm.total_bytes += pool_bytes;

        for (0..staging) |i| {
            dm.free_staging[i] = dm.active_slots + @as(u32, @intCast(i));
        }
        dm.free_staging_len = staging;

        try dm.prewarmPool();

        if (dm.mode == .adaptive and staging > 0) {
            for (0..dm.workers.len) |wi| {
                dm.workers[wi] = try std.Thread.spawn(.{}, workerMain, .{dm});
            }
        }
    }

    fn loadSensitivity(dm: *Store, dir: []const u8) void {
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
        const exp_off: i64 = @intCast(hdr.data_offset + @as(u64, dm.num_layers) * @sizeOf(f32));
        if (posix_c.pread(fd, bytes.ptr, bytes.len, exp_off) != @as(isize, @intCast(bytes.len))) {
            @memset(dm.sens_score, 1.0);
        }
    }

    fn prewarmPool(dm: *Store) !void {
        const pool_ptr = dm.hot_pool.?.ptr;
        const slot_b: usize = @intCast(dm.hi_layout.slot_bytes);
        const per_layer: u32 = dm.active_slots / @max(dm.num_moe_layers, 1);
        const ht = dm.hot_table_buf.slice(u32, @as(usize, dm.num_layers) * dm.num_experts);
        var next_slot: u32 = 0;

        const Pair = struct { e: u32, s: f32 };
        const order = try dm.a.alloc(Pair, dm.num_experts);
        defer dm.a.free(order);

        for (0..dm.num_layers) |li| {
            if (!dm.layers[li].present) continue;
            for (0..dm.num_experts) |ei| {
                order[ei] = .{ .e = @intCast(ei), .s = dm.sens_score[li * dm.num_experts + ei] };
            }
            std.mem.sort(Pair, order, {}, struct {
                fn gt(_: void, a: Pair, b: Pair) bool {
                    return a.s > b.s;
                }
            }.gt);

            const want = @min(per_layer, dm.num_experts);
            const hf = dm.hi_files[li];
            for (0..want) |k| {
                if (next_slot >= dm.active_slots) break;
                const ei = order[k].e;
                const dst = pool_ptr + @as(usize, next_slot) * slot_b;
                const foff: i64 = @intCast(hf.payload_offset + @as(u64, ei) * hf.expert_stride);
                if (posix_c.pread(hf.fd, dst, slot_b, foff) != @as(isize, @intCast(slot_b))) {
                    dm.pread_errors += 1;
                    continue;
                }
                dm.slots[next_slot] = .{
                    .in_use = true,
                    .layer = @intCast(li),
                    .expert = @intCast(ei),
                    .last_touch_step = 0,
                    .last_touch_ns = ergoNowNs(),
                    .pin_until_step = GRACE_STEPS,
                };
                dm.expert_to_slot[li * dm.num_experts + ei] = next_slot;
                ht[li * dm.num_experts + ei] = next_slot;
                dm.layer_hot_count[li] += 1;
                next_slot += 1;
            }
        }
    }

    fn workerMain(dm: *Store) void {
        const pool_ptr = dm.hot_pool.?.ptr;
        const slot_b: usize = @intCast(dm.hi_layout.slot_bytes);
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
            const dst = pool_ptr + @as(usize, job.staging_slot) * slot_b;
            const foff: i64 = @intCast(hf.payload_offset + @as(u64, job.expert) * hf.expert_stride);
            const nr = posix_c.pread(hf.fd, dst, slot_b, foff);
            job.ok = (nr == @as(isize, @intCast(slot_b)));

            dm.q_lock.lock();
            dm.done_q[dm.done_tail & Q_MASK] = job;
            dm.done_tail += 1;
            dm.q_lock.unlock();
        }
    }

    pub fn ensureScratch(dm: *Store, rows: u32) !void {
        if (rows <= dm.scratch_max_rows) return;
        const new_rows = std.math.ceilPowerOfTwo(u32, rows) catch rows;
        const nx = try dm.ctx.allocBuffer(@as(usize, new_rows) * dm.hidden * 2);
        errdefer dm.ctx.freeBuffer(nx);
        const na = try dm.ctx.allocBuffer(@as(usize, new_rows) * dm.topk * dm.inter * 2);
        errdefer dm.ctx.freeBuffer(na);
        const np = try dm.ctx.allocBuffer(@as(usize, new_rows) * dm.topk * @sizeOf(u32));
        errdefer dm.ctx.freeBuffer(np);
        var n_xa8: ?mtl.Buffer = null;
        var n_xsc: ?mtl.Buffer = null;
        var n_aa8: ?mtl.Buffer = null;
        var n_asc: ?mtl.Buffer = null;
        errdefer if (n_xa8) |b| dm.ctx.freeBuffer(b);
        errdefer if (n_xsc) |b| dm.ctx.freeBuffer(b);
        errdefer if (n_aa8) |b| dm.ctx.freeBuffer(b);
        errdefer if (n_asc) |b| dm.ctx.freeBuffer(b);
        if (dm.has_nax) {
            const pad_pairs: usize = @as(usize, new_rows) * dm.topk + 64;
            n_xa8 = try dm.ctx.allocBuffer(pad_pairs * dm.hidden);
            n_xsc = try dm.ctx.allocBuffer(pad_pairs * (dm.hidden / 128) * @sizeOf(f32));
            n_aa8 = try dm.ctx.allocBuffer(pad_pairs * dm.inter);
            n_asc = try dm.ctx.allocBuffer(pad_pairs * (dm.inter / 128) * @sizeOf(f32));
        }
        dm.ctx.freeBuffer(dm.x_rot);
        dm.ctx.freeBuffer(dm.act_rot);
        dm.ctx.freeBuffer(dm.pairs_buf);
        if (dm.x_a8) |b| dm.ctx.freeBuffer(b);
        if (dm.x_a8_sc) |b| dm.ctx.freeBuffer(b);
        if (dm.act_a8) |b| dm.ctx.freeBuffer(b);
        if (dm.act_a8_sc) |b| dm.ctx.freeBuffer(b);
        dm.x_rot = nx;
        dm.act_rot = na;
        dm.pairs_buf = np;
        dm.x_a8 = n_xa8;
        dm.x_a8_sc = n_xsc;
        dm.act_a8 = n_aa8;
        dm.act_a8_sc = n_asc;
        dm.scratch_max_rows = new_rows;
        dm.ctx.commitResidency();
    }

    /// Encode full routed MoE forward for Ergo layer `li`:
    ///   Input:  `normed_buf` (BF16 [rows, H]), `moe_inds_buf` (u32 [rows, topk])
    ///   Output: `out_f32`    (F32  [rows * topk, H], pair-indexed for expert_combine!)
    pub fn dispatchLayer(
        dm: *Store,
        enc: *mtl.Encoder,
        li: usize,
        normed_buf: mtl.Buffer,
        moe_inds_buf: mtl.Buffer,
        out_f32: mtl.Buffer,
        rows: u32,
    ) !void {
        try dm.ensureScratch(rows);
        const lv = &dm.layers[li];
        const up_rot = hasRotation(lv.up);
        const dn_rot = hasRotation(lv.dn);
        const total_pairs = rows * dm.topk;
        const max_slots = @min(dm.num_experts, total_pairs);
        const ht_off = li * dm.num_experts * @sizeOf(u32);

        const use_nax_base = dm.has_nax and !dm.ctx.force_simd and rows >= 8;
        const cold_up_nax = use_nax_base and lv.up.tier == SIOQ_TIER_PRQ_I8 and dm.p_prq_up_nax != null;
        const cold_dn_nax = use_nax_base and lv.dn.tier == SIOQ_TIER_PRQ_I8 and dm.p_prq_dn_nax != null;
        const hot_up_nax = use_nax_base and dm.hot_pool != null and dm.hi_files[li].hot_fmt == 1 and dm.p_hsq4_g8_up_nax != null;
        const hot_dn_nax = use_nax_base and dm.hot_pool != null and dm.hi_files[li].hot_fmt == 1 and dm.p_hsq4_g8_dn_nax != null;
        const any_up_nax = cold_up_nax or hot_up_nax;
        const any_dn_nax = cold_dn_nax or hot_dn_nax;

        // 1. Shared input FWHT-128 (bypassed when CurveTQ ROT_NONE) + bucket routing pairs (concurrent!)
        enc.setPipeline(dm.p_fwht_x);
        enc.setBuffer(normed_buf, 0, 0);
        enc.setBuffer(dm.signs_buf, lv.signs_r_in_off, 1);
        enc.setBuffer(dm.x_rot, 0, 2);
        enc.setValue(FwhtArgs{
            .rows = rows,
            .hidden = dm.hidden,
            .use_rot = if (up_rot) 1 else 0,
        }, 3);
        enc.dispatchGroups(.{ .width = dm.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        enc.setPipeline(dm.p_bucket);
        enc.setBuffer(moe_inds_buf, 0, 0);
        enc.setBuffer(dm.slots_buf, 0, 1);
        enc.setBuffer(dm.nslots_buf, 0, 2);
        enc.setBuffer(dm.pairs_buf, 0, 3);
        enc.setBuffer(dm.tally_buf, 0, 4);
        enc.setValue(BucketArgs{
            .total_pairs = total_pairs,
            .num_experts = dm.num_experts,
            .layer = @intCast(li),
            .tally_active = if (dm.has_hi and dm.mode == .adaptive) 1 else 0,
        }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // 1b. For NAX prefill: gather & block-128 A8-quantize X_rot once into contiguous slot-indexed x_a8
        if (any_up_nax) {
            enc.setPipeline(dm.p_gather_x_a8);
            enc.setBuffer(dm.x_rot, 0, 0);
            enc.setBuffer(dm.pairs_buf, 0, 1);
            enc.setBuffer(dm.x_a8.?, 0, 2);
            enc.setBuffer(dm.x_a8_sc.?, 0, 3);
            enc.setValue(GatherA8Args{
                .total_pairs = total_pairs,
                .dim = dm.hidden,
                .topk = dm.topk,
            }, 4);
            enc.dispatchGroups(.{ .width = dm.hidden / 128, .height = total_pairs, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // 2. Dual-tier UP + ReLU^2 -> act_rot (disjoint cold/hot slots!)
        const pop_up_args = PopUpArgs{
            .hidden = dm.hidden,
            .inter = dm.inter,
            .experts = dm.num_experts,
            .topk = dm.topk,
            .rate_q4 = lv.up.rate_q4,
            .state_bits = lv.up.state_bits,
            .per_expert_data = lv.up.per_expert_data,
            .per_expert_scale = lv.up.per_expert_scale,
            .tier = lv.up.tier,
            .cb = lv.up.codebook,
            .rot_l_up = if (lv.up.tier == SIOQ_TIER_TRELLIS_I8 and up_rot) 1 else 0,
            .rot_r_dn = if (dn_rot) 1 else 0,
        };
        if (cold_up_nax) {
            enc.setPipeline(dm.p_prq_up_nax.?);
            enc.setBuffer(dm.cold_shards[lv.up.shard_idx].buf, lv.up.data_off, 0);
            enc.setBuffer(dm.cold_shards[lv.up.shard_idx].buf, lv.up.scale_off, 1);
            enc.setBuffer(dm.x_a8.?, 0, 2);
            enc.setBuffer(dm.x_a8_sc.?, 0, 3);
            enc.setBuffer(dm.hot_table_buf, ht_off, 4);
            enc.setBuffer(dm.slots_buf, 0, 5);
            enc.setBuffer(dm.nslots_buf, 0, 6);
            enc.setBuffer(dm.act_rot, 0, 7);
            enc.setValue(pop_up_args, 8);
            enc.dispatchGroups(.{ .width = dm.inter / 64, .height = max_slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(dm.p_pop_up);
            enc.setBuffer(dm.cold_shards[lv.up.shard_idx].buf, lv.up.data_off, 0);
            enc.setBuffer(dm.cold_shards[lv.up.shard_idx].buf, lv.up.scale_off, 1);
            enc.setBuffer(dm.x_rot, 0, 2);
            enc.setBuffer(dm.hot_table_buf, ht_off, 3);
            enc.setBuffer(dm.slots_buf, 0, 4);
            enc.setBuffer(dm.nslots_buf, 0, 5);
            enc.setBuffer(dm.pairs_buf, 0, 6);
            enc.setBuffer(dm.signs_buf, lv.signs_l_up_off, 7);
            enc.setBuffer(dm.signs_buf, lv.signs_r_dn_off, 8);
            enc.setBuffer(dm.act_rot, 0, 9);
            enc.setValue(pop_up_args, 10);
            enc.dispatchGroups(.{ .width = dm.inter / 128, .height = max_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        if (dm.hot_pool) |hp| {
            const hi_up_args = HiUpArgs{
                .hidden = dm.hidden,
                .inter = dm.inter,
                .experts = dm.num_experts,
                .topk = dm.topk,
                .slot_bytes = dm.hi_layout.slot_bytes,
                .off_codes = dm.hi_layout.off_up_codes,
                .off_super = dm.hi_layout.off_up_super,
                .off_sub = dm.hi_layout.off_up_sub,
                .hot_fmt = dm.hi_files[li].hot_fmt,
                .rot_r_dn = if (dn_rot) 1 else 0,
            };
            if (hot_up_nax) {
                enc.setPipeline(dm.p_hsq4_g8_up_nax.?);
                enc.setBuffer(hp, 0, 0);
                enc.setBuffer(dm.x_a8.?, 0, 1);
                enc.setBuffer(dm.x_a8_sc.?, 0, 2);
                enc.setBuffer(dm.hot_table_buf, ht_off, 3);
                enc.setBuffer(dm.slots_buf, 0, 4);
                enc.setBuffer(dm.nslots_buf, 0, 5);
                enc.setBuffer(dm.act_rot, 0, 6);
                enc.setValue(hi_up_args, 7);
                enc.dispatchGroups(.{ .width = dm.inter / 64, .height = max_slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(dm.p_hi4_up);
                enc.setBuffer(hp, 0, 0);
                enc.setBuffer(dm.x_rot, 0, 1);
                enc.setBuffer(dm.hot_table_buf, ht_off, 2);
                enc.setBuffer(dm.slots_buf, 0, 3);
                enc.setBuffer(dm.nslots_buf, 0, 4);
                enc.setBuffer(dm.pairs_buf, 0, 5);
                enc.setBuffer(dm.signs_buf, lv.signs_r_dn_off, 6);
                enc.setBuffer(dm.act_rot, 0, 7);
                enc.setValue(hi_up_args, 8);
                enc.dispatchGroups(.{ .width = dm.inter / 128, .height = max_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }
        enc.barrier();

        // 2b. Optional post-UP FWHT-128 (for NAX UP when dn_rot) + block-128 A8 quant for NAX DOWN
        if ((dn_rot and any_up_nax) or any_dn_nax) {
            enc.setPipeline(dm.p_act_post_a8);
            enc.setBuffer(dm.act_rot, 0, 0);
            enc.setBuffer(dm.act_a8.?, 0, 1);
            enc.setBuffer(dm.act_a8_sc.?, 0, 2);
            enc.setBuffer(dm.hot_table_buf, ht_off, 3);
            enc.setBuffer(dm.slots_buf, 0, 4);
            enc.setBuffer(dm.nslots_buf, 0, 5);
            enc.setBuffer(dm.signs_buf, lv.signs_r_dn_off, 6);
            enc.setValue(ActPostA8Args{
                .inter = dm.inter,
                .experts = dm.num_experts,
                .rot_r_dn = if (dn_rot) 1 else 0,
                .cold_up_nax = if (cold_up_nax) 1 else 0,
                .hot_up_nax = if (hot_up_nax) 1 else 0,
                .cold_dn_nax = if (cold_dn_nax) 1 else 0,
                .hot_dn_nax = if (hot_dn_nax) 1 else 0,
            }, 7);
            enc.dispatchGroups(.{ .width = dm.inter / 128, .height = max_slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // 3. Dual-tier DOWN -> out_f32 (disjoint cold/hot pair slots!)
        const pop_dn_args = PopDownArgs{
            .hidden = dm.hidden,
            .inter = dm.inter,
            .experts = dm.num_experts,
            .topk = dm.topk,
            .rate_q4 = lv.dn.rate_q4,
            .state_bits = lv.dn.state_bits,
            .per_expert_data = lv.dn.per_expert_data,
            .per_expert_scale = lv.dn.per_expert_scale,
            .tier = lv.dn.tier,
            .cb = lv.dn.codebook,
            .rot_l_dn = if (lv.dn.tier == SIOQ_TIER_TRELLIS_I8 and dn_rot) 1 else 0,
        };
        if (cold_dn_nax) {
            enc.setPipeline(dm.p_prq_dn_nax.?);
            enc.setBuffer(dm.cold_shards[lv.dn.shard_idx].buf, lv.dn.data_off, 0);
            enc.setBuffer(dm.cold_shards[lv.dn.shard_idx].buf, lv.dn.scale_off, 1);
            enc.setBuffer(dm.act_a8.?, 0, 2);
            enc.setBuffer(dm.act_a8_sc.?, 0, 3);
            enc.setBuffer(dm.hot_table_buf, ht_off, 4);
            enc.setBuffer(dm.slots_buf, 0, 5);
            enc.setBuffer(dm.nslots_buf, 0, 6);
            enc.setBuffer(dm.pairs_buf, 0, 7);
            enc.setBuffer(out_f32, 0, 8);
            enc.setValue(pop_dn_args, 9);
            enc.dispatchGroups(.{ .width = dm.hidden / 64, .height = max_slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(dm.p_pop_dn);
            enc.setBuffer(dm.cold_shards[lv.dn.shard_idx].buf, lv.dn.data_off, 0);
            enc.setBuffer(dm.cold_shards[lv.dn.shard_idx].buf, lv.dn.scale_off, 1);
            enc.setBuffer(dm.act_rot, 0, 2);
            enc.setBuffer(dm.hot_table_buf, ht_off, 3);
            enc.setBuffer(dm.slots_buf, 0, 4);
            enc.setBuffer(dm.nslots_buf, 0, 5);
            enc.setBuffer(dm.pairs_buf, 0, 6);
            enc.setBuffer(dm.signs_buf, lv.signs_l_dn_off, 7);
            enc.setBuffer(out_f32, 0, 8);
            enc.setValue(pop_dn_args, 9);
            enc.dispatchGroups(.{ .width = dm.hidden / 128, .height = max_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        if (dm.hot_pool) |hp| {
            const hi_dn_args = HiDownArgs{
                .hidden = dm.hidden,
                .inter = dm.inter,
                .experts = dm.num_experts,
                .topk = dm.topk,
                .slot_bytes = dm.hi_layout.slot_bytes,
                .off_codes = dm.hi_layout.off_dn_codes,
                .off_super = dm.hi_layout.off_dn_super,
                .off_sub = dm.hi_layout.off_dn_sub,
                .hot_fmt = dm.hi_files[li].hot_fmt,
            };
            if (hot_dn_nax) {
                enc.setPipeline(dm.p_hsq4_g8_dn_nax.?);
                enc.setBuffer(hp, 0, 0);
                enc.setBuffer(dm.act_a8.?, 0, 1);
                enc.setBuffer(dm.act_a8_sc.?, 0, 2);
                enc.setBuffer(dm.hot_table_buf, ht_off, 3);
                enc.setBuffer(dm.slots_buf, 0, 4);
                enc.setBuffer(dm.nslots_buf, 0, 5);
                enc.setBuffer(dm.pairs_buf, 0, 6);
                enc.setBuffer(out_f32, 0, 7);
                enc.setValue(hi_dn_args, 8);
                enc.dispatchGroups(.{ .width = dm.hidden / 64, .height = max_slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(dm.p_hi4_dn);
                enc.setBuffer(hp, 0, 0);
                enc.setBuffer(dm.act_rot, 0, 1);
                enc.setBuffer(dm.hot_table_buf, ht_off, 2);
                enc.setBuffer(dm.slots_buf, 0, 3);
                enc.setBuffer(dm.nslots_buf, 0, 4);
                enc.setBuffer(dm.pairs_buf, 0, 5);
                enc.setBuffer(out_f32, 0, 6);
                enc.setValue(hi_dn_args, 7);
                enc.dispatchGroups(.{ .width = dm.hidden / 128, .height = max_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }
        enc.barrier();
    }

    /// Call ONLY after GPU command buffer completion (`ctx.waitIdle()`).
    pub fn stepAndCommit(dm: *Store, is_prefill: bool) void {
        if (!dm.has_hi or dm.mode != .adaptive) return;
        dm.step += 1;

        const n_total: usize = @as(usize, dm.num_layers) * dm.num_experts;
        const ht = dm.hot_table_buf.slice(u32, n_total);

        // 1. Commit completed async pread jobs atomically into hot_table_buf
        while (true) {
            var job: SwapJob = undefined;
            var got = false;
            dm.q_lock.lock();
            if (dm.done_head != dm.done_tail) {
                job = dm.done_q[dm.done_head & Q_MASK];
                dm.done_head += 1;
                got = true;
            }
            dm.q_lock.unlock();
            if (!got) break;

            const idx = @as(usize, job.layer) * dm.num_experts + job.expert;
            dm.inflight[idx] = false;
            if (!job.ok) {
                dm.pread_errors += 1;
                dm.free_staging[dm.free_staging_len] = job.staging_slot;
                dm.free_staging_len += 1;
                continue;
            }

            if (job.victim_slot != INVALID_SLOT) {
                const vs = &dm.slots[job.victim_slot];
                if (vs.in_use) {
                    const vidx = @as(usize, vs.layer) * dm.num_experts + vs.expert;
                    ht[vidx] = INVALID_SLOT;
                    dm.expert_to_slot[vidx] = INVALID_SLOT;
                    if (dm.layer_hot_count[vs.layer] > 0) dm.layer_hot_count[vs.layer] -= 1;
                    vs.in_use = false;
                    dm.evictions += 1;
                }
                dm.free_staging[dm.free_staging_len] = job.victim_slot;
                dm.free_staging_len += 1;
            }

            dm.slots[job.staging_slot] = .{
                .in_use = true,
                .layer = job.layer,
                .expert = job.expert,
                .last_touch_step = dm.step,
                .last_touch_ns = ergoNowNs(),
                .pin_until_step = dm.step + GRACE_STEPS,
            };
            dm.expert_to_slot[idx] = job.staging_slot;
            ht[idx] = job.staging_slot;
            dm.layer_hot_count[job.layer] += 1;
            dm.promotions += 1;
        }

        // 2. Harvest GPU routing telemetry and update EWMA + Soft-LRU timestamps + Shift-Boost
        const tally = dm.tally_buf.slice(u32, n_total);
        const decay: f32 = if (is_prefill) 0.85 else 0.96;
        const now_ns = ergoNowNs();

        const Cand = struct { layer: u16, expert: u16, score: f32 };
        var top_cands: [32]Cand = undefined;
        var n_cands: usize = 0;
        var step_routed: u64 = 0;
        var step_hits: u64 = 0;
        const shift_active = dm.shift_boost_waves > 0;
        const min_streak: u16 = if (shift_active) 1 else 2;

        for (0..dm.num_layers) |li| {
            if (!dm.layers[li].present) continue;
            const base = li * dm.num_experts;
            for (0..dm.num_experts) |ei| {
                const idx = base + ei;
                const c = tally[idx];
                tally[idx] = 0;
                const ew = dm.ewma[idx] * decay + @as(f32, @floatFromInt(c));
                dm.ewma[idx] = ew;
                if (c > 0) {
                    step_routed += c;
                    dm.total_routed += c;
                    if (dm.expert_to_slot[idx] != INVALID_SLOT) {
                        step_hits += c;
                        dm.total_hits += c;
                        dm.slots[dm.expert_to_slot[idx]].last_touch_step = dm.step;
                        dm.slots[dm.expert_to_slot[idx]].last_touch_ns = now_ns;
                    } else {
                        dm.hit_streak[idx] +|= 1;
                        if (!dm.inflight[idx] and (is_prefill or dm.hit_streak[idx] >= min_streak)) {
                            const score = ew * dm.sens_score[idx];
                            if (n_cands < top_cands.len) {
                                top_cands[n_cands] = .{ .layer = @intCast(li), .expert = @intCast(ei), .score = score };
                                n_cands += 1;
                            } else {
                                var min_i: usize = 0;
                                for (1..n_cands) |k| {
                                    if (top_cands[k].score < top_cands[min_i].score) min_i = k;
                                }
                                if (score > top_cands[min_i].score) {
                                    top_cands[min_i] = .{ .layer = @intCast(li), .expert = @intCast(ei), .score = score };
                                }
                            }
                        }
                    }
                } else {
                    dm.hit_streak[idx] = 0;
                }
            }
        }

        if (step_routed > 0) {
            const cur_hr: f32 = @as(f32, @floatFromInt(step_hits)) / @as(f32, @floatFromInt(step_routed));
            if (dm.recent_hit_count >= 3) {
                var s_hr: f32 = 0.0;
                for (0..dm.recent_hit_count) |i| s_hr += dm.recent_hit_rates[i];
                const mean_hr = s_hr / @as(f32, @floatFromInt(dm.recent_hit_count));
                if (mean_hr > 0.25 and cur_hr < 0.50 * mean_hr) {
                    dm.shift_boost_waves = 2;
                    dm.shift_boosts += 1;
                }
            }
            dm.recent_hit_rates[dm.recent_hit_pos] = cur_hr;
            dm.recent_hit_pos = (dm.recent_hit_pos + 1) % dm.recent_hit_rates.len;
            if (dm.recent_hit_count < dm.recent_hit_rates.len) dm.recent_hit_count += 1;
        }

        const budget: usize = if (is_prefill) (if (shift_active) @as(usize, 32) else 16) else (if (shift_active) @as(usize, 8) else 4);
        const base_hyst: f32 = if (shift_active) 1.05 else 1.5;
        if (shift_active and n_cands > 0) dm.shift_boost_waves -= 1;
        var queued: usize = 0;
        for (top_cands[0..n_cands]) |cand| {
            if (queued >= budget or dm.free_staging_len == 0) break;
            var best_victim: u32 = INVALID_SLOT;
            var best_vscore: f32 = std.math.inf(f32);
            var best_stale = false;
            for (dm.slots, 0..) |sl, si| {
                if (!sl.in_use) continue;
                if (dm.step < sl.pin_until_step) continue;
                if (dm.layer_hot_count[sl.layer] <= MIN_LAYER_FLOOR) continue;
                const vidx = @as(usize, sl.layer) * dm.num_experts + sl.expert;
                const idle_steps = dm.step -| sl.last_touch_step;
                const idle_ns = now_ns -| sl.last_touch_ns;
                const vscore = dm.ewma[vidx] * dm.sens_score[vidx] * ergoStaleMult(idle_steps, idle_ns);
                if (vscore < best_vscore) {
                    best_vscore = vscore;
                    best_victim = @intCast(si);
                    best_stale = ergoIsStale(idle_steps, idle_ns);
                }
            }
            if (best_victim == INVALID_SLOT) break;
            const eff_hyst: f32 = if (best_stale) 1.0 else base_hyst;
            if (cand.score < best_vscore * eff_hyst) continue;
            if (best_stale) dm.soft_lru_evictions += 1;

            const st_slot = dm.free_staging[dm.free_staging_len - 1];
            dm.free_staging_len -= 1;
            const cidx = @as(usize, cand.layer) * dm.num_experts + cand.expert;
            dm.inflight[cidx] = true;
            dm.slots[best_victim].pin_until_step = dm.step + GRACE_STEPS;

            dm.q_lock.lock();
            if ((dm.req_tail -% dm.req_head) < Q_CAP) {
                dm.req_q[dm.req_tail & Q_MASK] = .{
                    .layer = cand.layer,
                    .expert = cand.expert,
                    .staging_slot = st_slot,
                    .victim_slot = best_victim,
                };
                dm.req_tail += 1;
                queued += 1;
            } else {
                dm.inflight[cidx] = false;
                dm.free_staging[dm.free_staging_len] = st_slot;
                dm.free_staging_len += 1;
            }
            dm.q_lock.unlock();
        }
    }

    pub fn deinit(dm: *Store) void {
        dm.stop_flag.store(true, .release);
        for (&dm.workers) |*w| {
            if (w.*) |t| {
                t.join();
                w.* = null;
            }
        }
        if (dm.total_routed > 0) {
            const hit_pct = 100.0 * @as(f64, @floatFromInt(dm.total_hits)) / @as(f64, @floatFromInt(dm.total_routed));
            std.debug.print(
                "Ergo SiOQ DynaMoE summary: steps={d} hit={d:.1}% ({d}/{d}) prom={d} evict={d} err={d}\n",
                .{ dm.step, hit_pct, dm.total_hits, dm.total_routed, dm.promotions, dm.evictions, dm.pread_errors },
            );
        }
        for (&dm.hi_files) |*hf| {
            if (hf.fd >= 0) {
                _ = posix_c.close(hf.fd);
                hf.fd = -1;
            }
        }
        if (dm.hot_pool) |hp| dm.ctx.freeBuffer(hp);
        if (dm.slots.len > 0) dm.a.free(dm.slots);
        if (dm.expert_to_slot.len > 0) dm.a.free(dm.expert_to_slot);
        if (dm.sens_score.len > 0) dm.a.free(dm.sens_score);
        if (dm.ewma.len > 0) dm.a.free(dm.ewma);
        if (dm.hit_streak.len > 0) dm.a.free(dm.hit_streak);
        if (dm.inflight.len > 0) dm.a.free(dm.inflight);
        if (dm.p_hsq4_g8_dn_nax) |p| p.deinit();
        if (dm.p_hsq4_g8_up_nax) |p| p.deinit();
        if (dm.p_prq_dn_nax) |p| p.deinit();
        if (dm.p_prq_up_nax) |p| p.deinit();
        dm.p_act_post_a8.deinit();
        dm.p_gather_x_a8.deinit();
        dm.p_hi4_dn.deinit();
        dm.p_hi4_up.deinit();
        dm.p_pop_dn.deinit();
        dm.p_pop_up.deinit();
        dm.p_bucket.deinit();
        dm.p_fwht_x.deinit();
        dm.ctx.freeBuffer(dm.tally_buf);
        dm.ctx.freeBuffer(dm.hot_table_buf);
        dm.ctx.freeBuffer(dm.pairs_buf);
        dm.ctx.freeBuffer(dm.nslots_buf);
        dm.ctx.freeBuffer(dm.slots_buf);
        if (dm.act_a8_sc) |b| dm.ctx.freeBuffer(b);
        if (dm.act_a8) |b| dm.ctx.freeBuffer(b);
        if (dm.x_a8_sc) |b| dm.ctx.freeBuffer(b);
        if (dm.x_a8) |b| dm.ctx.freeBuffer(b);
        dm.ctx.freeBuffer(dm.act_rot);
        dm.ctx.freeBuffer(dm.x_rot);
        dm.ctx.freeBuffer(dm.signs_buf);
        dm.a.free(dm.layers);
        for (dm.cold_shards) |s| {
            dm.ctx.freeBuffer(s.buf);
            s.map.deinit();
        }
        dm.a.free(dm.cold_shards);
        dm.a.destroy(dm);
    }
};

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
        else => .{ 2, 3, 3, 3 },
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
            out[g * 4 + j] = @floatFromInt(if (cb == SIOQ_CB_CPT_I8) sioq.sioq.cptEvalI8(st16) else pop25EvalI8(st16));
        }
    }
}

fn cpuDecodePop25Row(sg_ptr: []const u32, lane: usize, nw: usize, s_bits: u5, out: *[128]f32) void {
    cpuDecodeTrellisRow(sg_ptr, lane, nw, s_bits, SIOQ_CB_POP25, out);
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

test "ergo sioq_dynamoe slot layout + GPU parity: cold POP25 16-bit + hot HI4_ROW_U4" {
    // 1. Check real Ergo 8192 x 3584 slot layout alignment
    const ergo_lay = HiSlotLayout.compute(8192, 3584);
    try std.testing.expectEqual(@as(u64, 0), ergo_lay.slot_bytes % HI_ALIGN_UNIVERSAL);
    try std.testing.expectEqual(@as(u64, 31_260_672), ergo_lay.slot_bytes);

    // 2. Live Metal 4 GPU parity test: expert 0 cold (POP25_275 16-bit) + expert 1 hot (HI4_ROW_U4)
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(metal_source, .fast);
    defer lib.deinit();
    const p_fwht = try ctx.makePipeline(lib, "tf_ergo_pop25_fwht_x");
    defer p_fwht.deinit();
    const p_bkt = try ctx.makePipeline(lib, "tf_ergo_bucket_slots");
    defer p_bkt.deinit();
    const p_pop_up = try ctx.makePipeline(lib, "tf_ergo_pop25_up");
    defer p_pop_up.deinit();
    const p_pop_dn = try ctx.makePipeline(lib, "tf_ergo_pop25_down");
    defer p_pop_dn.deinit();
    const p_hi4_up = try ctx.makePipeline(lib, "tf_ergo_hi4_up");
    defer p_hi4_up.deinit();
    const p_hi4_dn = try ctx.makePipeline(lib, "tf_ergo_hi4_down");
    defer p_hi4_dn.deinit();

    const H: u32 = 256;
    const N: u32 = 128;
    const E: u32 = 2;
    const TOPK: u32 = 2;
    const ROWS: u32 = 5;
    const NW: u32 = 11; // POP25_275
    const SBITS: u32 = 16;

    const lay = HiSlotLayout.compute(H, N);
    const sg_words: usize = @as(usize, NW) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    const s_up_exp_cnt: usize = (N / 128) * (H / 128);
    const s_dn_exp_cnt: usize = (H / 128) * (N / 128);

    const w_up_buf = try ctx.allocBuffer(E * w_up_exp_words * 4);
    defer ctx.freeBuffer(w_up_buf);
    const s_up_buf = try ctx.allocBuffer(E * s_up_exp_cnt * 2);
    defer ctx.freeBuffer(s_up_buf);
    const w_dn_buf = try ctx.allocBuffer(E * w_dn_exp_words * 4);
    defer ctx.freeBuffer(w_dn_buf);
    const s_dn_buf = try ctx.allocBuffer(E * s_dn_exp_cnt * 2);
    defer ctx.freeBuffer(s_dn_buf);

    const hot_pool = try ctx.allocBuffer(@intCast(lay.slot_bytes));
    defer ctx.freeBuffer(hot_pool);

    var prng = std.Random.DefaultPrng.init(0xE860_0920);
    const rand = prng.random();
    for (w_up_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w_dn_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
    for (s_up_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.012 + 0.008 * rand.float(f32));
    for (s_dn_buf.slice(f16, E * s_dn_exp_cnt)) |*x| x.* = @floatCast(0.012 + 0.008 * rand.float(f32));

    // Fill slot 0 of hot_pool with valid HI4_ROW_U4 codes (nibbles in 1..15) + sub_u4 + super FP16
    const hp_bytes = hot_pool.ptr[0..@intCast(lay.slot_bytes)];
    @memset(hp_bytes, 0);
    const up_c = hp_bytes[@intCast(lay.off_up_codes)..][0 .. N * (H / 2)];
    const up_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_up_super)..][0 .. N * 2]));
    const up_sub = hp_bytes[@intCast(lay.off_up_sub)..][0 .. N * (H / 32)];
    for (up_c) |*b| b.* = ((1 + rand.uintLessThan(u8, 15)) | ((1 + rand.uintLessThan(u8, 15)) << 4));
    for (up_sub) |*b| b.* = rand.int(u8);
    for (up_sup) |*s| s.* = @floatCast(0.002 + 0.002 * rand.float(f32));

    const dn_c = hp_bytes[@intCast(lay.off_dn_codes)..][0 .. H * (N / 2)];
    const dn_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_dn_super)..][0 .. H * 2]));
    const dn_sub = hp_bytes[@intCast(lay.off_dn_sub)..][0 .. H * (N / 32)];
    for (dn_c) |*b| b.* = ((1 + rand.uintLessThan(u8, 15)) | ((1 + rand.uintLessThan(u8, 15)) << 4));
    for (dn_sub) |*b| b.* = rand.int(u8);
    for (dn_sup) |*s| s.* = @floatCast(0.002 + 0.002 * rand.float(f32));

    const sr_in_buf = try ctx.allocBuffer(H * 4);
    defer ctx.freeBuffer(sr_in_buf);
    const sl_up_buf = try ctx.allocBuffer(N * 4);
    defer ctx.freeBuffer(sl_up_buf);
    const sr_dn_buf = try ctx.allocBuffer(N * 4);
    defer ctx.freeBuffer(sr_dn_buf);
    const sl_dn_buf = try ctx.allocBuffer(H * 4);
    defer ctx.freeBuffer(sl_dn_buf);
    fillSigns(0xA111, sr_in_buf.slice(f32, H));
    fillSigns(0xB222, sl_up_buf.slice(f32, N));
    fillSigns(0xC333, sr_dn_buf.slice(f32, N));
    fillSigns(0xD444, sl_dn_buf.slice(f32, H));

    const x_buf = try ctx.allocBuffer(ROWS * H * 2);
    defer ctx.freeBuffer(x_buf);
    const x_rot = try ctx.allocBuffer(ROWS * H * 2);
    defer ctx.freeBuffer(x_rot);
    const act_rot = try ctx.allocBuffer(ROWS * TOPK * N * 2);
    defer ctx.freeBuffer(act_rot);
    const out_f32 = try ctx.allocBuffer(ROWS * TOPK * H * 4);
    defer ctx.freeBuffer(out_f32);
    for (x_buf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.5);
    @memset(out_f32.slice(f32, ROWS * TOPK * H), -999.0);

    // Every row routes to [0 (cold POP25), 1 (hot HI4_ROW_U4)]!
    const inds_buf = try ctx.allocBuffer(ROWS * TOPK * 4);
    defer ctx.freeBuffer(inds_buf);
    const inds = inds_buf.slice(u32, ROWS * TOPK);
    for (0..ROWS) |r| {
        inds[r * TOPK + 0] = 0;
        inds[r * TOPK + 1] = 1;
    }
    const ht_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(ht_buf);
    const ht = ht_buf.slice(u32, E);
    ht[0] = INVALID_SLOT; // cold POP25
    ht[1] = 0; // hot HI4_ROW_U4 slot 0

    const slots_buf = try ctx.allocBuffer(E * 3 * 4);
    defer ctx.freeBuffer(slots_buf);
    const nslots_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(nslots_buf);
    const pairs_buf = try ctx.allocBuffer(ROWS * TOPK * 4);
    defer ctx.freeBuffer(pairs_buf);
    const tally_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(tally_buf);
    @memset(tally_buf.slice(u32, E), 0);
    ctx.commitResidency();

    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_fwht);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(sr_in_buf, 0, 1);
    enc.setBuffer(x_rot, 0, 2);
    enc.setValue(FwhtArgs{ .rows = ROWS, .hidden = H }, 3);
    enc.dispatchGroups(.{ .width = H / 128, .height = ROWS, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

    enc.setPipeline(p_bkt);
    enc.setBuffer(inds_buf, 0, 0);
    enc.setBuffer(slots_buf, 0, 1);
    enc.setBuffer(nslots_buf, 0, 2);
    enc.setBuffer(pairs_buf, 0, 3);
    enc.setBuffer(tally_buf, 0, 4);
    enc.setValue(BucketArgs{ .total_pairs = ROWS * TOPK, .num_experts = E, .layer = 0, .tally_active = 1 }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_pop_up);
    enc.setBuffer(w_up_buf, 0, 0);
    enc.setBuffer(s_up_buf, 0, 1);
    enc.setBuffer(x_rot, 0, 2);
    enc.setBuffer(ht_buf, 0, 3);
    enc.setBuffer(slots_buf, 0, 4);
    enc.setBuffer(nslots_buf, 0, 5);
    enc.setBuffer(pairs_buf, 0, 6);
    enc.setBuffer(sl_up_buf, 0, 7);
    enc.setBuffer(sr_dn_buf, 0, 8);
    enc.setBuffer(act_rot, 0, 9);
    enc.setValue(PopUpArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4 = NW,
        .state_bits = SBITS,
        .per_expert_data = w_up_exp_words * 4,
        .per_expert_scale = s_up_exp_cnt * 2,
    }, 10);
    enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_hi4_up);
    enc.setBuffer(hot_pool, 0, 0);
    enc.setBuffer(x_rot, 0, 1);
    enc.setBuffer(ht_buf, 0, 2);
    enc.setBuffer(slots_buf, 0, 3);
    enc.setBuffer(nslots_buf, 0, 4);
    enc.setBuffer(pairs_buf, 0, 5);
    enc.setBuffer(sr_dn_buf, 0, 6);
    enc.setBuffer(act_rot, 0, 7);
    enc.setValue(HiUpArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .slot_bytes = lay.slot_bytes,
        .off_codes = lay.off_up_codes,
        .off_super = lay.off_up_super,
        .off_sub = lay.off_up_sub,
    }, 8);
    enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_pop_dn);
    enc.setBuffer(w_dn_buf, 0, 0);
    enc.setBuffer(s_dn_buf, 0, 1);
    enc.setBuffer(act_rot, 0, 2);
    enc.setBuffer(ht_buf, 0, 3);
    enc.setBuffer(slots_buf, 0, 4);
    enc.setBuffer(nslots_buf, 0, 5);
    enc.setBuffer(pairs_buf, 0, 6);
    enc.setBuffer(sl_dn_buf, 0, 7);
    enc.setBuffer(out_f32, 0, 8);
    enc.setValue(PopDownArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4 = NW,
        .state_bits = SBITS,
        .per_expert_data = w_dn_exp_words * 4,
        .per_expert_scale = s_dn_exp_cnt * 2,
    }, 9);
    enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_hi4_dn);
    enc.setBuffer(hot_pool, 0, 0);
    enc.setBuffer(act_rot, 0, 1);
    enc.setBuffer(ht_buf, 0, 2);
    enc.setBuffer(slots_buf, 0, 3);
    enc.setBuffer(nslots_buf, 0, 4);
    enc.setBuffer(pairs_buf, 0, 5);
    enc.setBuffer(out_f32, 0, 6);
    enc.setValue(HiDownArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .slot_bytes = lay.slot_bytes,
        .off_codes = lay.off_dn_codes,
        .off_super = lay.off_dn_super,
        .off_sub = lay.off_dn_sub,
    }, 7);
    enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    // Check tally
    try std.testing.expectEqual(@as(u32, ROWS), tally_buf.slice(u32, E)[0]);
    try std.testing.expectEqual(@as(u32, ROWS), tally_buf.slice(u32, E)[1]);

    // Check BOTH cold expert 0 (POP25_275) AND hot expert 1 (HI4_ROW_U4) against exact CPU references
    const gpu_out = out_f32.slice(f32, ROWS * TOPK * H);
    const x_u16 = x_buf.slice(u16, ROWS * H);
    const sr_in = sr_in_buf.slice(f32, H);
    const sl_up = sl_up_buf.slice(f32, N);
    const sr_dn = sr_dn_buf.slice(f32, N);
    const sl_dn = sl_dn_buf.slice(f32, H);
    const w_up_u32 = w_up_buf.slice(u32, E * w_up_exp_words);
    const s_up_f16 = s_up_buf.slice(f16, E * s_up_exp_cnt);
    const w_dn_u32 = w_dn_buf.slice(u32, E * w_dn_exp_words);
    const s_dn_f16 = s_dn_buf.slice(f16, E * s_dn_exp_cnt);

    var max_err_cold: f32 = 0.0;
    var max_err_hot: f32 = 0.0;
    for (0..ROWS) |r| {
        var xr: [H]f32 = undefined;
        for (0..(H / 128)) |tc| {
            var blk: [128]f32 = undefined;
            for (0..128) |j| blk[j] = bf16ToF32(x_u16[r * H + tc * 128 + j]) * sr_in[tc * 128 + j];
            cpuFwht128(&blk);
            for (0..128) |j| xr[tc * 128 + j] = @floatCast(@as(f16, @floatCast(blk[j])));
        }

        // Cold expert 0 (pair = r * TOPK + 0)
        {
            var g_rot: [128]f32 = @splat(0.0);
            for (0..(N / 32)) |rsg| {
                for (0..(H / 128)) |tc| {
                    const sg_idx = rsg * (H / 128) + tc;
                    const sc: f32 = @floatCast(s_up_f16[tc]);
                    for (0..32) |lane| {
                        var dec: [128]f32 = undefined;
                        cpuDecodePop25Row(w_up_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, &dec);
                        var d: f32 = 0;
                        for (0..128) |j| d += dec[j] * xr[tc * 128 + j];
                        g_rot[rsg * 32 + lane] += d * sc;
                    }
                }
            }
            cpuFwht128(&g_rot);
            var z_rot: [128]f32 = undefined;
            for (0..128) |j| {
                const xv = bf16ToF32(f32ToBf16(g_rot[j] * sl_up[j]));
                const rv = @max(xv, 0.0);
                z_rot[j] = bf16ToF32(f32ToBf16(rv * rv)) * sr_dn[j];
            }
            cpuFwht128(&z_rot);
            for (&z_rot) |*z| z.* = @floatCast(@as(f16, @floatCast(z.*)));
            for (0..(H / 128)) |tr| {
                var y_rot: [128]f32 = @splat(0.0);
                const sc: f32 = @floatCast(s_dn_f16[tr]);
                for (0..4) |rsg| {
                    const sg_idx = tr * 4 + rsg;
                    for (0..32) |lane| {
                        var dec: [128]f32 = undefined;
                        cpuDecodePop25Row(w_dn_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, &dec);
                        var d: f32 = 0;
                        for (0..128) |j| d += dec[j] * z_rot[j];
                        y_rot[rsg * 32 + lane] = d * sc;
                    }
                }
                cpuFwht128(&y_rot);
                const pair = r * TOPK + 0;
                for (0..128) |j| {
                    const ref_v = y_rot[j] * sl_dn[tr * 128 + j];
                    const err = @abs(ref_v - gpu_out[pair * H + tr * 128 + j]);
                    if (err > max_err_cold) max_err_cold = err;
                }
            }
        }

        // Hot expert 1 (HI4_ROW_U4, pair = r * TOPK + 1)
        {
            var z_rot: [128]f32 = undefined;
            for (0..N) |ro| {
                var sum: f32 = 0.0;
                for (0..(H / 16)) |sg| {
                    const sb = up_sub[ro * (H / 32) + (sg >> 1)];
                    const m: f32 = @floatFromInt((if ((sg & 1) != 0) (sb >> 4) else (sb & 0xF)) + 1);
                    var sub_d: f32 = 0.0;
                    for (0..16) |k| {
                        const col = sg * 16 + k;
                        const cbyte = up_c[ro * (H / 2) + (col >> 1)];
                        const nib: i32 = if ((col & 1) != 0) (cbyte >> 4) else (cbyte & 0xF);
                        sub_d += @as(f32, @floatFromInt(nib - 8)) * xr[col];
                    }
                    sum += sub_d * m;
                }
                const up_v = sum * @as(f32, @floatCast(up_sup[ro]));
                const xv = bf16ToF32(f32ToBf16(up_v));
                const rv = @max(xv, 0.0);
                z_rot[ro] = bf16ToF32(f32ToBf16(rv * rv)) * sr_dn[ro];
            }
            cpuFwht128(&z_rot);
            for (&z_rot) |*z| z.* = @floatCast(@as(f16, @floatCast(z.*)));
            const pair = r * TOPK + 1;
            for (0..H) |ro| {
                var sum: f32 = 0.0;
                for (0..(N / 16)) |sg| {
                    const sb = dn_sub[ro * (N / 32) + (sg >> 1)];
                    const m: f32 = @floatFromInt((if ((sg & 1) != 0) (sb >> 4) else (sb & 0xF)) + 1);
                    var sub_d: f32 = 0.0;
                    for (0..16) |k| {
                        const col = sg * 16 + k;
                        const cbyte = dn_c[ro * (N / 2) + (col >> 1)];
                        const nib: i32 = if ((col & 1) != 0) (cbyte >> 4) else (cbyte & 0xF);
                        sub_d += @as(f32, @floatFromInt(nib - 8)) * z_rot[col];
                    }
                    sum += sub_d * m;
                }
                const ref_v = sum * @as(f32, @floatCast(dn_sup[ro]));
                const err = @abs(ref_v - gpu_out[pair * H + ro]);
                if (err > max_err_hot) max_err_hot = err;
            }
        }
    }
    try std.testing.expect(max_err_cold < 5e-3);
    try std.testing.expect(max_err_hot < 5e-3);
}

test "ergo sioq_dynamoe v0.9.3 GPU parity: CPT-I8 + CurveTQ + HSQ4-Unif-G8 and PRQ-I8 + HSQ4-Gauss-G16" {
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(metal_source, .fast);
    defer lib.deinit();
    const p_fwht = try ctx.makePipeline(lib, "tf_ergo_pop25_fwht_x");
    defer p_fwht.deinit();
    const p_bkt = try ctx.makePipeline(lib, "tf_ergo_bucket_slots");
    defer p_bkt.deinit();
    const p_pop_up = try ctx.makePipeline(lib, "tf_ergo_pop25_up");
    defer p_pop_up.deinit();
    const p_pop_dn = try ctx.makePipeline(lib, "tf_ergo_pop25_down");
    defer p_pop_dn.deinit();
    const p_hi4_up = try ctx.makePipeline(lib, "tf_ergo_hi4_up");
    defer p_hi4_up.deinit();
    const p_hi4_dn = try ctx.makePipeline(lib, "tf_ergo_hi4_down");
    defer p_hi4_dn.deinit();

    const H: u32 = 256;
    const N: u32 = 128;
    const E: u32 = 2;
    const TOPK: u32 = 2;
    const ROWS: u32 = 5;
    const NW: u32 = 11;
    const SBITS: u32 = 16;
    const lay = HiSlotLayout.compute(H, N);

    var prng = std.Random.DefaultPrng.init(0xE860_0930);
    const rand = prng.random();

    const hot_pool = try ctx.allocBuffer(@intCast(lay.slot_bytes));
    defer ctx.freeBuffer(hot_pool);
    const sr_in_buf = try ctx.allocBuffer(H * 4);
    defer ctx.freeBuffer(sr_in_buf);
    const sl_up_buf = try ctx.allocBuffer(N * 4);
    defer ctx.freeBuffer(sl_up_buf);
    const sr_dn_buf = try ctx.allocBuffer(N * 4);
    defer ctx.freeBuffer(sr_dn_buf);
    const sl_dn_buf = try ctx.allocBuffer(H * 4);
    defer ctx.freeBuffer(sl_dn_buf);
    fillSigns(0xA931, sr_in_buf.slice(f32, H));
    fillSigns(0xB932, sl_up_buf.slice(f32, N));
    fillSigns(0xC933, sr_dn_buf.slice(f32, N));
    fillSigns(0xD934, sl_dn_buf.slice(f32, H));

    const x_buf = try ctx.allocBuffer(ROWS * H * 2);
    defer ctx.freeBuffer(x_buf);
    const x_rot = try ctx.allocBuffer(ROWS * H * 2);
    defer ctx.freeBuffer(x_rot);
    const act_rot = try ctx.allocBuffer(ROWS * TOPK * N * 2);
    defer ctx.freeBuffer(act_rot);
    const out_f32 = try ctx.allocBuffer(ROWS * TOPK * H * 4);
    defer ctx.freeBuffer(out_f32);
    for (x_buf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.2);

    const inds_buf = try ctx.allocBuffer(ROWS * TOPK * 4);
    defer ctx.freeBuffer(inds_buf);
    const inds = inds_buf.slice(u32, ROWS * TOPK);
    for (0..ROWS) |r| {
        inds[r * TOPK + 0] = 0;
        inds[r * TOPK + 1] = 1;
    }
    const ht_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(ht_buf);
    const ht = ht_buf.slice(u32, E);
    ht[0] = INVALID_SLOT;
    ht[1] = 0;

    const slots_buf = try ctx.allocBuffer(E * 3 * 4);
    defer ctx.freeBuffer(slots_buf);
    const nslots_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(nslots_buf);
    const pairs_buf = try ctx.allocBuffer(ROWS * TOPK * 4);
    defer ctx.freeBuffer(pairs_buf);
    const tally_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(tally_buf);
    @memset(tally_buf.slice(u32, E), 0);

    // --- Subtest A: Cold CPT-I8 + CurveTQ (ROT_NONE) + Hot HSQ4-Unif-G8 (hot_fmt=1, rot_r_dn=0) ---
    {
        const sg_words: usize = @as(usize, NW) * 32;
        const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
        const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
        const s_up_exp_cnt: usize = (N / 128) * (H / 128);
        const s_dn_exp_cnt: usize = (H / 128) * (N / 128);

        const w_up_buf = try ctx.allocBuffer(E * w_up_exp_words * 4);
        defer ctx.freeBuffer(w_up_buf);
        const s_up_buf = try ctx.allocBuffer(E * s_up_exp_cnt * 2);
        defer ctx.freeBuffer(s_up_buf);
        const w_dn_buf = try ctx.allocBuffer(E * w_dn_exp_words * 4);
        defer ctx.freeBuffer(w_dn_buf);
        const s_dn_buf = try ctx.allocBuffer(E * s_dn_exp_cnt * 2);
        defer ctx.freeBuffer(s_dn_buf);
        for (w_up_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
        for (w_dn_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
        for (s_up_buf.slice(f16, E * s_up_exp_cnt)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s_dn_buf.slice(f16, E * s_dn_exp_cnt)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));

        const hp_bytes = hot_pool.ptr[0..@intCast(lay.slot_bytes)];
        @memset(hp_bytes, 0);
        const up_c = hp_bytes[@intCast(lay.off_up_codes)..][0 .. N * (H / 2)];
        const up_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_up_super)..][0 .. N * 2]));
        const up_sub = hp_bytes[@intCast(lay.off_up_sub)..][0 .. N * (H / 32)];
        for (up_c) |*b| b.* = rand.int(u8);
        for (up_sub) |*b| b.* = rand.int(u8);
        for (up_sup) |*s| s.* = @floatCast(0.001 + 0.001 * rand.float(f32));

        const dn_c = hp_bytes[@intCast(lay.off_dn_codes)..][0 .. H * (N / 2)];
        const dn_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_dn_super)..][0 .. H * 2]));
        const dn_sub = hp_bytes[@intCast(lay.off_dn_sub)..][0 .. H * (N / 32)];
        for (dn_c) |*b| b.* = rand.int(u8);
        for (dn_sub) |*b| b.* = rand.int(u8);
        for (dn_sup) |*s| s.* = @floatCast(0.001 + 0.001 * rand.float(f32));

        ctx.commitResidency();

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(sr_in_buf, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        enc.setValue(FwhtArgs{ .rows = ROWS, .hidden = H, .use_rot = 0 }, 3);
        enc.dispatchGroups(.{ .width = H / 128, .height = ROWS, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        enc.setPipeline(p_bkt);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(slots_buf, 0, 1);
        enc.setBuffer(nslots_buf, 0, 2);
        enc.setBuffer(pairs_buf, 0, 3);
        enc.setBuffer(tally_buf, 0, 4);
        enc.setValue(BucketArgs{ .total_pairs = ROWS * TOPK, .num_experts = E, .layer = 0, .tally_active = 0 }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_pop_up);
        enc.setBuffer(w_up_buf, 0, 0);
        enc.setBuffer(s_up_buf, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        enc.setBuffer(ht_buf, 0, 3);
        enc.setBuffer(slots_buf, 0, 4);
        enc.setBuffer(nslots_buf, 0, 5);
        enc.setBuffer(pairs_buf, 0, 6);
        enc.setBuffer(sl_up_buf, 0, 7);
        enc.setBuffer(sr_dn_buf, 0, 8);
        enc.setBuffer(act_rot, 0, 9);
        enc.setValue(PopUpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = SBITS,
            .per_expert_data = w_up_exp_words * 4,
            .per_expert_scale = s_up_exp_cnt * 2,
            .tier = SIOQ_TIER_TRELLIS_I8,
            .cb = SIOQ_CB_CPT_I8,
            .rot_l_up = 0,
            .rot_r_dn = 0,
        }, 10);
        enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_hi4_up);
        enc.setBuffer(hot_pool, 0, 0);
        enc.setBuffer(x_rot, 0, 1);
        enc.setBuffer(ht_buf, 0, 2);
        enc.setBuffer(slots_buf, 0, 3);
        enc.setBuffer(nslots_buf, 0, 4);
        enc.setBuffer(pairs_buf, 0, 5);
        enc.setBuffer(sr_dn_buf, 0, 6);
        enc.setBuffer(act_rot, 0, 7);
        enc.setValue(HiUpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .slot_bytes = lay.slot_bytes,
            .off_codes = lay.off_up_codes,
            .off_super = lay.off_up_super,
            .off_sub = lay.off_up_sub,
            .hot_fmt = 1,
            .rot_r_dn = 0,
        }, 8);
        enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_pop_dn);
        enc.setBuffer(w_dn_buf, 0, 0);
        enc.setBuffer(s_dn_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(ht_buf, 0, 3);
        enc.setBuffer(slots_buf, 0, 4);
        enc.setBuffer(nslots_buf, 0, 5);
        enc.setBuffer(pairs_buf, 0, 6);
        enc.setBuffer(sl_dn_buf, 0, 7);
        enc.setBuffer(out_f32, 0, 8);
        enc.setValue(PopDownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = SBITS,
            .per_expert_data = w_dn_exp_words * 4,
            .per_expert_scale = s_dn_exp_cnt * 2,
            .tier = SIOQ_TIER_TRELLIS_I8,
            .cb = SIOQ_CB_CPT_I8,
            .rot_l_dn = 0,
        }, 9);
        enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_hi4_dn);
        enc.setBuffer(hot_pool, 0, 0);
        enc.setBuffer(act_rot, 0, 1);
        enc.setBuffer(ht_buf, 0, 2);
        enc.setBuffer(slots_buf, 0, 3);
        enc.setBuffer(nslots_buf, 0, 4);
        enc.setBuffer(pairs_buf, 0, 5);
        enc.setBuffer(out_f32, 0, 6);
        enc.setValue(HiDownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .slot_bytes = lay.slot_bytes,
            .off_codes = lay.off_dn_codes,
            .off_super = lay.off_dn_super,
            .off_sub = lay.off_dn_sub,
            .hot_fmt = 1,
        }, 7);
        enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const gpu_out = out_f32.slice(f32, ROWS * TOPK * H);
        const x_u16 = x_buf.slice(u16, ROWS * H);
        const w_up_u32 = w_up_buf.slice(u32, E * w_up_exp_words);
        const s_up_f16 = s_up_buf.slice(f16, E * s_up_exp_cnt);
        const w_dn_u32 = w_dn_buf.slice(u32, E * w_dn_exp_words);
        const s_dn_f16 = s_dn_buf.slice(f16, E * s_dn_exp_cnt);

        var max_err_cold: f32 = 0.0;
        var max_err_hot: f32 = 0.0;
        for (0..ROWS) |r| {
            var xr: [H]f32 = undefined;
            for (0..H) |j| xr[j] = @floatCast(@as(f16, @floatCast(bf16ToF32(x_u16[r * H + j]))));

            // Cold CPT-I8 + CurveTQ
            {
                var g_v: [N]f32 = @splat(0.0);
                for (0..(N / 32)) |rsg| {
                    for (0..(H / 128)) |tc| {
                        const sg_idx = rsg * (H / 128) + tc;
                        const sc: f32 = @floatCast(s_up_f16[tc]);
                        for (0..32) |lane| {
                            var dec: [128]f32 = undefined;
                            cpuDecodeTrellisRow(w_up_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, SIOQ_CB_CPT_I8, &dec);
                            var d: f32 = 0;
                            for (0..128) |j| d += dec[j] * xr[tc * 128 + j];
                            g_v[rsg * 32 + lane] += d * sc;
                        }
                    }
                }
                var z_v: [N]f32 = undefined;
                for (0..N) |j| {
                    const xv = bf16ToF32(f32ToBf16(g_v[j]));
                    const rv = @max(xv, 0.0);
                    z_v[j] = @floatCast(@as(f16, @floatCast(bf16ToF32(f32ToBf16(rv * rv)))));
                }
                const pair = r * TOPK + 0;
                for (0..(H / 128)) |tr| {
                    const sc: f32 = @floatCast(s_dn_f16[tr]);
                    for (0..4) |rsg| {
                        const sg_idx = tr * 4 + rsg;
                        for (0..32) |lane| {
                            var dec: [128]f32 = undefined;
                            cpuDecodeTrellisRow(w_dn_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, SBITS, SIOQ_CB_CPT_I8, &dec);
                            var d: f32 = 0;
                            for (0..128) |j| d += dec[j] * z_v[j];
                            const err = @abs(d * sc - gpu_out[pair * H + tr * 128 + rsg * 32 + lane]);
                            if (err > max_err_cold) max_err_cold = err;
                        }
                    }
                }
            }

            // Hot HSQ4-Unif-G8 (no rotation)
            {
                var z_v: [N]f32 = undefined;
                for (0..N) |ro| {
                    var sum: f32 = 0.0;
                    for (0..H) |col| {
                        const g8 = col >> 3;
                        const sp = up_sub[ro * (H / 32) + (g8 >> 2)];
                        const cg: u8 = (sp >> @intCast((g8 & 3) * 2)) & 3;
                        const cbyte = up_c[ro * (H / 2) + (col >> 1)];
                        const q4: u8 = if ((col & 1) != 0) (cbyte >> 4) else (cbyte & 0xF);
                        const w = sioq.sioq.hsq4UnifG8ToI8(q4, cg);
                        sum += @as(f32, @floatFromInt(w)) * xr[col];
                    }
                    const up_v = sum * @as(f32, @floatCast(up_sup[ro]));
                    const xv = bf16ToF32(f32ToBf16(up_v));
                    const rv = @max(xv, 0.0);
                    z_v[ro] = @floatCast(@as(f16, @floatCast(bf16ToF32(f32ToBf16(rv * rv)))));
                }
                const pair = r * TOPK + 1;
                for (0..H) |ro| {
                    var sum: f32 = 0.0;
                    for (0..N) |col| {
                        const g8 = col >> 3;
                        const sp = dn_sub[ro * (N / 32) + (g8 >> 2)];
                        const cg: u8 = (sp >> @intCast((g8 & 3) * 2)) & 3;
                        const cbyte = dn_c[ro * (N / 2) + (col >> 1)];
                        const q4: u8 = if ((col & 1) != 0) (cbyte >> 4) else (cbyte & 0xF);
                        const w = sioq.sioq.hsq4UnifG8ToI8(q4, cg);
                        sum += @as(f32, @floatFromInt(w)) * z_v[col];
                    }
                    const ref_v = sum * @as(f32, @floatCast(dn_sup[ro]));
                    const err = @abs(ref_v - gpu_out[pair * H + ro]);
                    if (err > max_err_hot) max_err_hot = err;
                }
            }
        }
        try std.testing.expect(max_err_cold < 5e-3);
        try std.testing.expect(max_err_hot < 5e-3);
    }

    // --- Subtest B: Cold PRQ-I8 (tier=7, ROT_H128) + Hot HSQ4-Gauss-G16 (hot_fmt=2, rot_r_dn=1) ---
    {
        const w_up_seeds: usize = N * (H / 8);
        const w_dn_seeds: usize = H * (N / 8);
        const w_up_buf = try ctx.allocBuffer(E * w_up_seeds * 2);
        defer ctx.freeBuffer(w_up_buf);
        const s_up_buf = try ctx.allocBuffer(E * N * 2);
        defer ctx.freeBuffer(s_up_buf);
        const w_dn_buf = try ctx.allocBuffer(E * w_dn_seeds * 2);
        defer ctx.freeBuffer(w_dn_buf);
        const s_dn_buf = try ctx.allocBuffer(E * H * 2);
        defer ctx.freeBuffer(s_dn_buf);
        for (w_up_buf.slice(u16, E * w_up_seeds)) |*x| x.* = rand.int(u16);
        for (w_dn_buf.slice(u16, E * w_dn_seeds)) |*x| x.* = rand.int(u16);
        for (s_up_buf.slice(f16, E * N)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));
        for (s_dn_buf.slice(f16, E * H)) |*x| x.* = @floatCast(0.002 + 0.001 * rand.float(f32));

        const hp_bytes = hot_pool.ptr[0..@intCast(lay.slot_bytes)];
        @memset(hp_bytes, 0);
        const up_c = hp_bytes[@intCast(lay.off_up_codes)..][0 .. N * (H / 2)];
        const up_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_up_super)..][0 .. N * 2]));
        const up_sub = hp_bytes[@intCast(lay.off_up_sub)..][0 .. N * (H / 32)];
        for (up_c) |*b| b.* = rand.int(u8);
        for (up_sub) |*b| b.* = rand.int(u8);
        for (up_sup) |*s| s.* = @floatCast(0.001 + 0.001 * rand.float(f32));

        const dn_c = hp_bytes[@intCast(lay.off_dn_codes)..][0 .. H * (N / 2)];
        const dn_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_dn_super)..][0 .. H * 2]));
        const dn_sub = hp_bytes[@intCast(lay.off_dn_sub)..][0 .. H * (N / 32)];
        for (dn_c) |*b| b.* = rand.int(u8);
        for (dn_sub) |*b| b.* = rand.int(u8);
        for (dn_sup) |*s| s.* = @floatCast(0.001 + 0.001 * rand.float(f32));

        ctx.commitResidency();

        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_fwht);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(sr_in_buf, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        enc.setValue(FwhtArgs{ .rows = ROWS, .hidden = H, .use_rot = 1 }, 3);
        enc.dispatchGroups(.{ .width = H / 128, .height = ROWS, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        enc.setPipeline(p_bkt);
        enc.setBuffer(inds_buf, 0, 0);
        enc.setBuffer(slots_buf, 0, 1);
        enc.setBuffer(nslots_buf, 0, 2);
        enc.setBuffer(pairs_buf, 0, 3);
        enc.setBuffer(tally_buf, 0, 4);
        enc.setValue(BucketArgs{ .total_pairs = ROWS * TOPK, .num_experts = E, .layer = 0, .tally_active = 0 }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_pop_up);
        enc.setBuffer(w_up_buf, 0, 0);
        enc.setBuffer(s_up_buf, 0, 1);
        enc.setBuffer(x_rot, 0, 2);
        enc.setBuffer(ht_buf, 0, 3);
        enc.setBuffer(slots_buf, 0, 4);
        enc.setBuffer(nslots_buf, 0, 5);
        enc.setBuffer(pairs_buf, 0, 6);
        enc.setBuffer(sl_up_buf, 0, 7);
        enc.setBuffer(sr_dn_buf, 0, 8);
        enc.setBuffer(act_rot, 0, 9);
        enc.setValue(PopUpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = 8,
            .state_bits = 16,
            .per_expert_data = w_up_seeds * 2,
            .per_expert_scale = N * 2,
            .tier = SIOQ_TIER_PRQ_I8,
            .cb = 0,
            .rot_l_up = 0,
            .rot_r_dn = 1,
        }, 10);
        enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_hi4_up);
        enc.setBuffer(hot_pool, 0, 0);
        enc.setBuffer(x_rot, 0, 1);
        enc.setBuffer(ht_buf, 0, 2);
        enc.setBuffer(slots_buf, 0, 3);
        enc.setBuffer(nslots_buf, 0, 4);
        enc.setBuffer(pairs_buf, 0, 5);
        enc.setBuffer(sr_dn_buf, 0, 6);
        enc.setBuffer(act_rot, 0, 7);
        enc.setValue(HiUpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .slot_bytes = lay.slot_bytes,
            .off_codes = lay.off_up_codes,
            .off_super = lay.off_up_super,
            .off_sub = lay.off_up_sub,
            .hot_fmt = 2,
            .rot_r_dn = 1,
        }, 8);
        enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_pop_dn);
        enc.setBuffer(w_dn_buf, 0, 0);
        enc.setBuffer(s_dn_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(ht_buf, 0, 3);
        enc.setBuffer(slots_buf, 0, 4);
        enc.setBuffer(nslots_buf, 0, 5);
        enc.setBuffer(pairs_buf, 0, 6);
        enc.setBuffer(sl_dn_buf, 0, 7);
        enc.setBuffer(out_f32, 0, 8);
        enc.setValue(PopDownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = 8,
            .state_bits = 16,
            .per_expert_data = w_dn_seeds * 2,
            .per_expert_scale = H * 2,
            .tier = SIOQ_TIER_PRQ_I8,
            .cb = 0,
            .rot_l_dn = 0,
        }, 9);
        enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_hi4_dn);
        enc.setBuffer(hot_pool, 0, 0);
        enc.setBuffer(act_rot, 0, 1);
        enc.setBuffer(ht_buf, 0, 2);
        enc.setBuffer(slots_buf, 0, 3);
        enc.setBuffer(nslots_buf, 0, 4);
        enc.setBuffer(pairs_buf, 0, 5);
        enc.setBuffer(out_f32, 0, 6);
        enc.setValue(HiDownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .slot_bytes = lay.slot_bytes,
            .off_codes = lay.off_dn_codes,
            .off_super = lay.off_dn_super,
            .off_sub = lay.off_dn_sub,
            .hot_fmt = 2,
        }, 7);
        enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const gpu_out = out_f32.slice(f32, ROWS * TOPK * H);
        const x_u16 = x_buf.slice(u16, ROWS * H);
        const sr_in = sr_in_buf.slice(f32, H);
        const sr_dn = sr_dn_buf.slice(f32, N);
        const w_up_s = w_up_buf.slice(u16, E * w_up_seeds);
        const s_up_f16 = s_up_buf.slice(f16, E * N);
        const w_dn_s = w_dn_buf.slice(u16, E * w_dn_seeds);
        const s_dn_f16 = s_dn_buf.slice(f16, E * H);

        var max_err_cold: f32 = 0.0;
        var max_err_hot: f32 = 0.0;
        for (0..ROWS) |r| {
            var xr: [H]f32 = undefined;
            for (0..(H / 128)) |tc| {
                var blk: [128]f32 = undefined;
                for (0..128) |j| blk[j] = bf16ToF32(x_u16[r * H + tc * 128 + j]) * sr_in[tc * 128 + j];
                cpuFwht128(&blk);
                for (0..128) |j| xr[tc * 128 + j] = @floatCast(@as(f16, @floatCast(blk[j])));
            }

            // Cold PRQ-I8
            {
                var z_rot: [N]f32 = undefined;
                for (0..N) |ro| {
                    var sum: f32 = 0.0;
                    for (0..(H / 8)) |g| {
                        const w8 = sioq.sioq.prqDecode8I8(w_up_s[ro * (H / 8) + g]);
                        for (0..8) |j| sum += @as(f32, @floatFromInt(w8[j])) * xr[g * 8 + j];
                    }
                    const xv = bf16ToF32(f32ToBf16(sum * @as(f32, @floatCast(s_up_f16[ro]))));
                    const rv = @max(xv, 0.0);
                    z_rot[ro] = bf16ToF32(f32ToBf16(rv * rv)) * sr_dn[ro];
                }
                cpuFwht128(&z_rot);
                for (&z_rot) |*z| z.* = @floatCast(@as(f16, @floatCast(z.*)));
                const pair = r * TOPK + 0;
                for (0..H) |ro| {
                    var sum: f32 = 0.0;
                    for (0..(N / 8)) |g| {
                        const w8 = sioq.sioq.prqDecode8I8(w_dn_s[ro * (N / 8) + g]);
                        for (0..8) |j| sum += @as(f32, @floatFromInt(w8[j])) * z_rot[g * 8 + j];
                    }
                    const ref_v = sum * @as(f32, @floatCast(s_dn_f16[ro]));
                    const err = @abs(ref_v - gpu_out[pair * H + ro]);
                    if (err > max_err_cold) max_err_cold = err;
                }
            }

            // Hot HSQ4-Gauss-G16
            {
                var z_rot: [N]f32 = undefined;
                for (0..N) |ro| {
                    var sum: f32 = 0.0;
                    for (0..H) |col| {
                        const sg = col >> 4;
                        const sb = up_sub[ro * (H / 32) + (sg >> 1)];
                        const mg: u8 = if ((sg & 1) != 0) (sb >> 4) else (sb & 0xF);
                        const cbyte = up_c[ro * (H / 2) + (col >> 1)];
                        const q4: u8 = if ((col & 1) != 0) (cbyte >> 4) else (cbyte & 0xF);
                        const w = sioq.sioq.hsq4GaussG16ToI8(q4, mg);
                        sum += @as(f32, @floatFromInt(w)) * xr[col];
                    }
                    const xv = bf16ToF32(f32ToBf16(sum * @as(f32, @floatCast(up_sup[ro]))));
                    const rv = @max(xv, 0.0);
                    z_rot[ro] = bf16ToF32(f32ToBf16(rv * rv)) * sr_dn[ro];
                }
                cpuFwht128(&z_rot);
                for (&z_rot) |*z| z.* = @floatCast(@as(f16, @floatCast(z.*)));
                const pair = r * TOPK + 1;
                for (0..H) |ro| {
                    var sum: f32 = 0.0;
                    for (0..N) |col| {
                        const sg = col >> 4;
                        const sb = dn_sub[ro * (N / 32) + (sg >> 1)];
                        const mg: u8 = if ((sg & 1) != 0) (sb >> 4) else (sb & 0xF);
                        const cbyte = dn_c[ro * (N / 2) + (col >> 1)];
                        const q4: u8 = if ((col & 1) != 0) (cbyte >> 4) else (cbyte & 0xF);
                        const w = sioq.sioq.hsq4GaussG16ToI8(q4, mg);
                        sum += @as(f32, @floatFromInt(w)) * z_rot[col];
                    }
                    const ref_v = sum * @as(f32, @floatCast(dn_sup[ro]));
                    const err = @abs(ref_v - gpu_out[pair * H + ro]);
                    if (err > max_err_hot) max_err_hot = err;
                }
            }
        }
        try std.testing.expect(max_err_cold < 5e-3);
        try std.testing.expect(max_err_hot < 5e-3);
    }
}

const ParityMetrics = struct {
    max_abs: f64 = 0.0,
    rel_l2: f64 = 0.0,
    cos: f64 = 0.0,
};

fn computeParity(ref: []const f32, got: []const f32) ParityMetrics {
    var max_abs: f64 = 0.0;
    var err2: f64 = 0.0;
    var ref2: f64 = 0.0;
    var got2: f64 = 0.0;
    var dot: f64 = 0.0;
    for (ref, got) |rv, gv| {
        const r: f64 = rv;
        const g: f64 = gv;
        const d = @abs(r - g);
        if (d > max_abs) max_abs = d;
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += r * g;
    }
    const denom = @sqrt(ref2 * got2);
    return .{
        .max_abs = max_abs,
        .rel_l2 = if (ref2 > 0.0) @sqrt(err2 / ref2) else @sqrt(err2),
        .cos = if (denom > 0.0) dot / denom else 1.0,
    };
}

test "ergo sioq_dynamoe layout_abi 0/1/16 validation and NAX edge-case counts (1..65)" {
    // 1. Verify sioq.validateHeader accepts layout_abi == 0, 1, 16 (Universal Canonical 16 KiB aligned)
    for ([_]u32{ 0, 1, 16 }) |abi| {
        var hdr = std.mem.zeroes(sioq.FileHeader);
        hdr.magic = sioq.magic_sioq_v6;
        hdr.version_major = 9;
        hdr.version_minor = 3;
        hdr.header_bytes = 256;
        hdr.shard_index = 0;
        hdr.shard_count = 1;
        hdr.tensor_count = 0;
        hdr.payload_offset = 16384;
        hdr.payload_bytes = 16384;
        hdr.payload_align_bytes = 16384;
        hdr.layout_abi = abi;
        hdr.header_crc32 = sioq.computeHeaderCrc(&hdr);
        var buf: [32768]u8 = @splat(0);
        @memcpy(buf[0..256], std.mem.asBytes(&hdr));
        const ok = try sioq.validateHeader(&buf, 0);
        try std.testing.expectEqual(abi, ok.layout_abi);
    }

    // 2. Live Metal 4.1 NAX edge-case test: counts {1, 3, 7, 8, 15, 16, 17, 32, 33, 64, 65}
    //    simultaneously on 11 cold PRQ-I8 + 11 hot HSQ4-Unif-G8 experts, for BOTH rot=0 and rot=1!
    var ctx = mtl.Context.init(128) catch return;
    defer ctx.deinit();

    const lib_nax = ctx.compileSourceM4(metal_nax_source, .fast) catch return;
    defer lib_nax.deinit();
    const p_prq_up_nax = ctx.makePipeline(lib_nax, "tf_ergo_prq_up_nax") catch return;
    defer p_prq_up_nax.deinit();
    const p_prq_dn_nax = ctx.makePipeline(lib_nax, "tf_ergo_prq_down_nax") catch return;
    defer p_prq_dn_nax.deinit();
    const p_hsq_up_nax = ctx.makePipeline(lib_nax, "tf_ergo_hsq4_g8_up_nax") catch return;
    defer p_hsq_up_nax.deinit();
    const p_hsq_dn_nax = ctx.makePipeline(lib_nax, "tf_ergo_hsq4_g8_down_nax") catch return;
    defer p_hsq_dn_nax.deinit();

    const lib = try ctx.compileSource(metal_source, .fast);
    defer lib.deinit();
    const p_fwht = try ctx.makePipeline(lib, "tf_ergo_pop25_fwht_x");
    defer p_fwht.deinit();
    const p_bkt = try ctx.makePipeline(lib, "tf_ergo_bucket_slots");
    defer p_bkt.deinit();
    const p_pop_up = try ctx.makePipeline(lib, "tf_ergo_pop25_up");
    defer p_pop_up.deinit();
    const p_pop_dn = try ctx.makePipeline(lib, "tf_ergo_pop25_down");
    defer p_pop_dn.deinit();
    const p_hi4_up = try ctx.makePipeline(lib, "tf_ergo_hi4_up");
    defer p_hi4_up.deinit();
    const p_hi4_dn = try ctx.makePipeline(lib, "tf_ergo_hi4_down");
    defer p_hi4_dn.deinit();
    const p_gather = try ctx.makePipeline(lib, "tf_ergo_gather_x_a8_b128");
    defer p_gather.deinit();
    const p_post = try ctx.makePipeline(lib, "tf_ergo_act_post_a8");
    defer p_post.deinit();

    const edge_counts = [_]u32{ 1, 3, 7, 8, 15, 16, 17, 32, 33, 64, 65 };
    const n_per_tier: u32 = edge_counts.len; // 11 cold + 11 hot = 22 experts
    const E: u32 = n_per_tier * 2;
    const TOPK: u32 = 2;
    const ROWS: u32 = comptime blk: {
        var s: u32 = 0;
        for (edge_counts) |c| s += c;
        break :blk s;
    }; // 261 rows, each routes to 1 cold + 1 hot -> exact counts per expert!
    const total_pairs: u32 = ROWS * TOPK;
    const H: u32 = 512;
    const N: u32 = 256;
    const lay = HiSlotLayout.compute(H, N);

    const w_up_seeds: usize = @as(usize, N) * (H / 8);
    const w_dn_seeds: usize = @as(usize, H) * (N / 8);
    const w_up_buf = try ctx.allocBuffer(E * w_up_seeds * 2);
    defer ctx.freeBuffer(w_up_buf);
    const s_up_buf = try ctx.allocBuffer(E * N * 2);
    defer ctx.freeBuffer(s_up_buf);
    const w_dn_buf = try ctx.allocBuffer(E * w_dn_seeds * 2);
    defer ctx.freeBuffer(w_dn_buf);
    const s_dn_buf = try ctx.allocBuffer(E * H * 2);
    defer ctx.freeBuffer(s_dn_buf);
    const hot_pool = try ctx.allocBuffer(@intCast(@as(u64, n_per_tier) * lay.slot_bytes));
    defer ctx.freeBuffer(hot_pool);

    var prng = std.Random.DefaultPrng.init(0xE860_4A55);
    const rand = prng.random();
    for (w_up_buf.slice(u16, E * w_up_seeds)) |*x| x.* = rand.int(u16);
    for (w_dn_buf.slice(u16, E * w_dn_seeds)) |*x| x.* = rand.int(u16);
    for (s_up_buf.slice(f16, E * N)) |*x| x.* = @floatCast(0.0015 + 0.001 * rand.float(f32));
    for (s_dn_buf.slice(f16, E * H)) |*x| x.* = @floatCast(0.0015 + 0.001 * rand.float(f32));

    for (0..n_per_tier) |hs| {
        const hp_bytes = hot_pool.ptr[hs * @as(usize, @intCast(lay.slot_bytes)) ..][0..@intCast(lay.slot_bytes)];
        @memset(hp_bytes, 0);
        for (hp_bytes[@intCast(lay.off_up_codes)..][0 .. N * (H / 2)]) |*b| b.* = rand.int(u8);
        for (hp_bytes[@intCast(lay.off_up_sub)..][0 .. N * (H / 32)]) |*b| b.* = rand.int(u8);
        const up_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_up_super)..][0 .. N * 2]));
        for (up_sup) |*s| s.* = @floatCast(0.001 + 0.0008 * rand.float(f32));
        for (hp_bytes[@intCast(lay.off_dn_codes)..][0 .. H * (N / 2)]) |*b| b.* = rand.int(u8);
        for (hp_bytes[@intCast(lay.off_dn_sub)..][0 .. H * (N / 32)]) |*b| b.* = rand.int(u8);
        const dn_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_dn_super)..][0 .. H * 2]));
        for (dn_sup) |*s| s.* = @floatCast(0.001 + 0.0008 * rand.float(f32));
    }

    const sr_in_buf = try ctx.allocBuffer(H * 4);
    defer ctx.freeBuffer(sr_in_buf);
    const sl_up_buf = try ctx.allocBuffer(N * 4);
    defer ctx.freeBuffer(sl_up_buf);
    const sr_dn_buf = try ctx.allocBuffer(N * 4);
    defer ctx.freeBuffer(sr_dn_buf);
    const sl_dn_buf = try ctx.allocBuffer(H * 4);
    defer ctx.freeBuffer(sl_dn_buf);
    fillSigns(0xA411, sr_in_buf.slice(f32, H));
    @memset(sl_up_buf.slice(f32, N), 1.0);
    fillSigns(0xC433, sr_dn_buf.slice(f32, N));
    @memset(sl_dn_buf.slice(f32, H), 1.0);

    const x_buf = try ctx.allocBuffer(ROWS * H * 2);
    defer ctx.freeBuffer(x_buf);
    for (x_buf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.4);

    const inds_buf = try ctx.allocBuffer(total_pairs * 4);
    defer ctx.freeBuffer(inds_buf);
    const inds = inds_buf.slice(u32, total_pairs);
    var r_cur: usize = 0;
    for (edge_counts, 0..) |cnt, ei| {
        for (0..cnt) |_| {
            inds[r_cur * TOPK + 0] = @intCast(ei); // cold PRQ-I8
            inds[r_cur * TOPK + 1] = @intCast(n_per_tier + ei); // hot HSQ4-Unif-G8
            r_cur += 1;
        }
    }

    const ht_buf = try ctx.allocBuffer(@max(E * 4, 256));
    defer ctx.freeBuffer(ht_buf);
    const ht = ht_buf.slice(u32, E);
    for (0..n_per_tier) |ei| {
        ht[ei] = INVALID_SLOT;
        ht[n_per_tier + ei] = @intCast(ei);
    }

    const x_rot = try ctx.allocBuffer(ROWS * H * 2);
    defer ctx.freeBuffer(x_rot);
    const act_rot = try ctx.allocBuffer(total_pairs * N * 2);
    defer ctx.freeBuffer(act_rot);
    const pad_pairs: usize = total_pairs + 64;
    const x_a8 = try ctx.allocBuffer(pad_pairs * H);
    defer ctx.freeBuffer(x_a8);
    const x_a8_sc = try ctx.allocBuffer(pad_pairs * (H / 128) * 4);
    defer ctx.freeBuffer(x_a8_sc);
    const act_a8 = try ctx.allocBuffer(pad_pairs * N);
    defer ctx.freeBuffer(act_a8);
    const act_a8_sc = try ctx.allocBuffer(pad_pairs * (N / 128) * 4);
    defer ctx.freeBuffer(act_a8_sc);
    const slots_buf = try ctx.allocBuffer(E * 3 * 4);
    defer ctx.freeBuffer(slots_buf);
    const nslots_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(nslots_buf);
    const pairs_buf = try ctx.allocBuffer(total_pairs * 4);
    defer ctx.freeBuffer(pairs_buf);
    const tally_buf = try ctx.allocBuffer(@max(E * 4, 256));
    defer ctx.freeBuffer(tally_buf);
    const out_scalar = try ctx.allocBuffer(total_pairs * H * 4);
    defer ctx.freeBuffer(out_scalar);
    const out_nax = try ctx.allocBuffer(total_pairs * H * 4);
    defer ctx.freeBuffer(out_nax);
    ctx.commitResidency();

    for ([_]u32{ 0, 1 }) |use_rot| {
        @memset(out_scalar.slice(f32, total_pairs * H), -999.0);
        @memset(out_nax.slice(f32, total_pairs * H), -999.0);

        // Run scalar reference
        {
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_fwht);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(sr_in_buf, 0, 1);
            enc.setBuffer(x_rot, 0, 2);
            enc.setValue(FwhtArgs{ .rows = ROWS, .hidden = H, .use_rot = use_rot }, 3);
            enc.dispatchGroups(.{ .width = H / 128, .height = ROWS, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

            enc.setPipeline(p_bkt);
            enc.setBuffer(inds_buf, 0, 0);
            enc.setBuffer(slots_buf, 0, 1);
            enc.setBuffer(nslots_buf, 0, 2);
            enc.setBuffer(pairs_buf, 0, 3);
            enc.setBuffer(tally_buf, 0, 4);
            enc.setValue(BucketArgs{ .total_pairs = total_pairs, .num_experts = E, .layer = 0, .tally_active = 0 }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_pop_up);
            enc.setBuffer(w_up_buf, 0, 0);
            enc.setBuffer(s_up_buf, 0, 1);
            enc.setBuffer(x_rot, 0, 2);
            enc.setBuffer(ht_buf, 0, 3);
            enc.setBuffer(slots_buf, 0, 4);
            enc.setBuffer(nslots_buf, 0, 5);
            enc.setBuffer(pairs_buf, 0, 6);
            enc.setBuffer(sl_up_buf, 0, 7);
            enc.setBuffer(sr_dn_buf, 0, 8);
            enc.setBuffer(act_rot, 0, 9);
            enc.setValue(PopUpArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .rate_q4 = 8,
                .state_bits = 16,
                .per_expert_data = w_up_seeds * 2,
                .per_expert_scale = N * 2,
                .tier = SIOQ_TIER_PRQ_I8,
                .cb = 0,
                .rot_l_up = 0,
                .rot_r_dn = use_rot,
            }, 10);
            enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_hi4_up);
            enc.setBuffer(hot_pool, 0, 0);
            enc.setBuffer(x_rot, 0, 1);
            enc.setBuffer(ht_buf, 0, 2);
            enc.setBuffer(slots_buf, 0, 3);
            enc.setBuffer(nslots_buf, 0, 4);
            enc.setBuffer(pairs_buf, 0, 5);
            enc.setBuffer(sr_dn_buf, 0, 6);
            enc.setBuffer(act_rot, 0, 7);
            enc.setValue(HiUpArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .slot_bytes = lay.slot_bytes,
                .off_codes = lay.off_up_codes,
                .off_super = lay.off_up_super,
                .off_sub = lay.off_up_sub,
                .hot_fmt = 1,
                .rot_r_dn = use_rot,
            }, 8);
            enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_pop_dn);
            enc.setBuffer(w_dn_buf, 0, 0);
            enc.setBuffer(s_dn_buf, 0, 1);
            enc.setBuffer(act_rot, 0, 2);
            enc.setBuffer(ht_buf, 0, 3);
            enc.setBuffer(slots_buf, 0, 4);
            enc.setBuffer(nslots_buf, 0, 5);
            enc.setBuffer(pairs_buf, 0, 6);
            enc.setBuffer(sl_dn_buf, 0, 7);
            enc.setBuffer(out_scalar, 0, 8);
            enc.setValue(PopDownArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .rate_q4 = 8,
                .state_bits = 16,
                .per_expert_data = w_dn_seeds * 2,
                .per_expert_scale = H * 2,
                .tier = SIOQ_TIER_PRQ_I8,
                .cb = 0,
                .rot_l_dn = 0,
            }, 9);
            enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_hi4_dn);
            enc.setBuffer(hot_pool, 0, 0);
            enc.setBuffer(act_rot, 0, 1);
            enc.setBuffer(ht_buf, 0, 2);
            enc.setBuffer(slots_buf, 0, 3);
            enc.setBuffer(nslots_buf, 0, 4);
            enc.setBuffer(pairs_buf, 0, 5);
            enc.setBuffer(out_scalar, 0, 6);
            enc.setValue(HiDownArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .slot_bytes = lay.slot_bytes,
                .off_codes = lay.off_dn_codes,
                .off_super = lay.off_dn_super,
                .off_sub = lay.off_dn_sub,
                .hot_fmt = 1,
            }, 7);
            enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }

        // Run Metal 4.1 NAX path
        {
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_gather);
            enc.setBuffer(x_rot, 0, 0);
            enc.setBuffer(pairs_buf, 0, 1);
            enc.setBuffer(x_a8, 0, 2);
            enc.setBuffer(x_a8_sc, 0, 3);
            enc.setValue(GatherA8Args{ .total_pairs = total_pairs, .dim = H, .topk = TOPK }, 4);
            enc.dispatchGroups(.{ .width = H / 128, .height = total_pairs, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_prq_up_nax);
            enc.setBuffer(w_up_buf, 0, 0);
            enc.setBuffer(s_up_buf, 0, 1);
            enc.setBuffer(x_a8, 0, 2);
            enc.setBuffer(x_a8_sc, 0, 3);
            enc.setBuffer(ht_buf, 0, 4);
            enc.setBuffer(slots_buf, 0, 5);
            enc.setBuffer(nslots_buf, 0, 6);
            enc.setBuffer(act_rot, 0, 7);
            enc.setValue(PopUpArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .rate_q4 = 8,
                .state_bits = 16,
                .per_expert_data = w_up_seeds * 2,
                .per_expert_scale = N * 2,
                .tier = SIOQ_TIER_PRQ_I8,
                .cb = 0,
                .rot_l_up = 0,
                .rot_r_dn = use_rot,
            }, 8);
            enc.dispatchGroups(.{ .width = N / 64, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

            enc.setPipeline(p_hsq_up_nax);
            enc.setBuffer(hot_pool, 0, 0);
            enc.setBuffer(x_a8, 0, 1);
            enc.setBuffer(x_a8_sc, 0, 2);
            enc.setBuffer(ht_buf, 0, 3);
            enc.setBuffer(slots_buf, 0, 4);
            enc.setBuffer(nslots_buf, 0, 5);
            enc.setBuffer(act_rot, 0, 6);
            enc.setValue(HiUpArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .slot_bytes = lay.slot_bytes,
                .off_codes = lay.off_up_codes,
                .off_super = lay.off_up_super,
                .off_sub = lay.off_up_sub,
                .hot_fmt = 1,
                .rot_r_dn = use_rot,
            }, 7);
            enc.dispatchGroups(.{ .width = N / 64, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_post);
            enc.setBuffer(act_rot, 0, 0);
            enc.setBuffer(act_a8, 0, 1);
            enc.setBuffer(act_a8_sc, 0, 2);
            enc.setBuffer(ht_buf, 0, 3);
            enc.setBuffer(slots_buf, 0, 4);
            enc.setBuffer(nslots_buf, 0, 5);
            enc.setBuffer(sr_dn_buf, 0, 6);
            enc.setValue(ActPostA8Args{
                .inter = N,
                .experts = E,
                .rot_r_dn = use_rot,
                .cold_up_nax = 1,
                .hot_up_nax = 1,
                .cold_dn_nax = 1,
                .hot_dn_nax = 1,
            }, 7);
            enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_prq_dn_nax);
            enc.setBuffer(w_dn_buf, 0, 0);
            enc.setBuffer(s_dn_buf, 0, 1);
            enc.setBuffer(act_a8, 0, 2);
            enc.setBuffer(act_a8_sc, 0, 3);
            enc.setBuffer(ht_buf, 0, 4);
            enc.setBuffer(slots_buf, 0, 5);
            enc.setBuffer(nslots_buf, 0, 6);
            enc.setBuffer(pairs_buf, 0, 7);
            enc.setBuffer(out_nax, 0, 8);
            enc.setValue(PopDownArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .rate_q4 = 8,
                .state_bits = 16,
                .per_expert_data = w_dn_seeds * 2,
                .per_expert_scale = H * 2,
                .tier = SIOQ_TIER_PRQ_I8,
                .cb = 0,
                .rot_l_dn = 0,
            }, 9);
            enc.dispatchGroups(.{ .width = H / 64, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

            enc.setPipeline(p_hsq_dn_nax);
            enc.setBuffer(hot_pool, 0, 0);
            enc.setBuffer(act_a8, 0, 1);
            enc.setBuffer(act_a8_sc, 0, 2);
            enc.setBuffer(ht_buf, 0, 3);
            enc.setBuffer(slots_buf, 0, 4);
            enc.setBuffer(nslots_buf, 0, 5);
            enc.setBuffer(pairs_buf, 0, 6);
            enc.setBuffer(out_nax, 0, 7);
            enc.setValue(HiDownArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .slot_bytes = lay.slot_bytes,
                .off_codes = lay.off_dn_codes,
                .off_super = lay.off_dn_super,
                .off_sub = lay.off_dn_sub,
                .hot_fmt = 1,
            }, 8);
            enc.dispatchGroups(.{ .width = H / 64, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }

        const ref_all = out_scalar.slice(f32, total_pairs * H);
        const got_all = out_nax.slice(f32, total_pairs * H);
        // Verify every single element was written (no -999 sentinel left behind) and check parity per tier
        var ref_cold: [ROWS * H]f32 = undefined;
        var got_cold: [ROWS * H]f32 = undefined;
        var ref_hot: [ROWS * H]f32 = undefined;
        var got_hot: [ROWS * H]f32 = undefined;
        for (0..ROWS) |r| {
            const pc = (r * TOPK + 0) * H;
            const ph = (r * TOPK + 1) * H;
            for (0..H) |c| {
                try std.testing.expect(got_all[pc + c] != -999.0);
                try std.testing.expect(got_all[ph + c] != -999.0);
                try std.testing.expect(std.math.isFinite(got_all[pc + c]));
                try std.testing.expect(std.math.isFinite(got_all[ph + c]));
                ref_cold[r * H + c] = ref_all[pc + c];
                got_cold[r * H + c] = got_all[pc + c];
                ref_hot[r * H + c] = ref_all[ph + c];
                got_hot[r * H + c] = got_all[ph + c];
            }
        }
        const mc = computeParity(&ref_cold, &got_cold);
        const mh = computeParity(&ref_hot, &got_hot);
        std.debug.print(
            "[EDGE-COUNTS rot={d}] PRQ-I8: max_abs={d:.5} rel_l2={d:.5} cos={d:.6} | HSQ4-G8: max_abs={d:.5} rel_l2={d:.5} cos={d:.6}\n",
            .{ use_rot, mc.max_abs, mc.rel_l2, mc.cos, mh.max_abs, mh.rel_l2, mh.cos },
        );
        try std.testing.expect(mc.cos >= 0.9999);
        try std.testing.expect(mh.cos >= 0.9999);
        try std.testing.expect(mc.rel_l2 < 0.015);
        try std.testing.expect(mh.rel_l2 < 0.015);
    }
}

test "ergo sioq_dynamoe Metal 4.1 NAX Ergo shape (H=8192, N=4096) parity & M5 Ultra benchmark" {
    var ctx = mtl.Context.init(128) catch return;
    defer ctx.deinit();
    if (ctx.has_metal4) ctx.api = .metal4_device;

    const lib_nax = ctx.compileSourceM4(metal_nax_source, .fast) catch return;
    defer lib_nax.deinit();
    const p_prq_up_nax = ctx.makePipeline(lib_nax, "tf_ergo_prq_up_nax") catch return;
    defer p_prq_up_nax.deinit();
    const p_prq_dn_nax = ctx.makePipeline(lib_nax, "tf_ergo_prq_down_nax") catch return;
    defer p_prq_dn_nax.deinit();
    const p_hsq_up_nax = ctx.makePipeline(lib_nax, "tf_ergo_hsq4_g8_up_nax") catch return;
    defer p_hsq_up_nax.deinit();
    const p_hsq_dn_nax = ctx.makePipeline(lib_nax, "tf_ergo_hsq4_g8_down_nax") catch return;
    defer p_hsq_dn_nax.deinit();

    const lib = try ctx.compileSource(metal_source, .fast);
    defer lib.deinit();
    const p_fwht = try ctx.makePipeline(lib, "tf_ergo_pop25_fwht_x");
    defer p_fwht.deinit();
    const p_bkt = try ctx.makePipeline(lib, "tf_ergo_bucket_slots");
    defer p_bkt.deinit();
    const p_pop_up = try ctx.makePipeline(lib, "tf_ergo_pop25_up");
    defer p_pop_up.deinit();
    const p_pop_dn = try ctx.makePipeline(lib, "tf_ergo_pop25_down");
    defer p_pop_dn.deinit();
    const p_hi4_up = try ctx.makePipeline(lib, "tf_ergo_hi4_up");
    defer p_hi4_up.deinit();
    const p_hi4_dn = try ctx.makePipeline(lib, "tf_ergo_hi4_down");
    defer p_hi4_dn.deinit();
    const p_gather = try ctx.makePipeline(lib, "tf_ergo_gather_x_a8_b128");
    defer p_gather.deinit();
    const p_post = try ctx.makePipeline(lib, "tf_ergo_act_post_a8");
    defer p_post.deinit();

    // Real Ergo dimensions: H=8192, N=4096; 4 experts (2 cold PRQ-I8, 2 hot HSQ4-Unif-G8), topk=2
    const H: u32 = 8192;
    const N: u32 = 4096;
    const E: u32 = 4;
    const TOPK: u32 = 2;
    const MAX_ROWS: u32 = 256;
    const MAX_PAIRS: u32 = MAX_ROWS * TOPK;
    const lay = HiSlotLayout.compute(H, N);

    const w_up_seeds: usize = @as(usize, N) * (H / 8);
    const w_dn_seeds: usize = @as(usize, H) * (N / 8);
    const w_up_buf = try ctx.allocBuffer(E * w_up_seeds * 2);
    defer ctx.freeBuffer(w_up_buf);
    const s_up_buf = try ctx.allocBuffer(E * N * 2);
    defer ctx.freeBuffer(s_up_buf);
    const w_dn_buf = try ctx.allocBuffer(E * w_dn_seeds * 2);
    defer ctx.freeBuffer(w_dn_buf);
    const s_dn_buf = try ctx.allocBuffer(E * H * 2);
    defer ctx.freeBuffer(s_dn_buf);
    const hot_pool = try ctx.allocBuffer(@intCast(2 * lay.slot_bytes));
    defer ctx.freeBuffer(hot_pool);

    var prng = std.Random.DefaultPrng.init(0xE860_8192);
    const rand = prng.random();
    for (w_up_buf.slice(u16, E * w_up_seeds)) |*x| x.* = rand.int(u16);
    for (w_dn_buf.slice(u16, E * w_dn_seeds)) |*x| x.* = rand.int(u16);
    for (s_up_buf.slice(f16, E * N)) |*x| x.* = @floatCast(0.0004 + 0.0002 * rand.float(f32));
    for (s_dn_buf.slice(f16, E * H)) |*x| x.* = @floatCast(0.0004 + 0.0002 * rand.float(f32));

    for (0..2) |hs| {
        const hp_bytes = hot_pool.ptr[hs * @as(usize, @intCast(lay.slot_bytes)) ..][0..@intCast(lay.slot_bytes)];
        @memset(hp_bytes, 0);
        for (hp_bytes[@intCast(lay.off_up_codes)..][0 .. N * (H / 2)]) |*b| b.* = rand.int(u8);
        for (hp_bytes[@intCast(lay.off_up_sub)..][0 .. N * (H / 32)]) |*b| b.* = rand.int(u8);
        const up_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_up_super)..][0 .. N * 2]));
        for (up_sup) |*s| s.* = @floatCast(0.0003 + 0.0002 * rand.float(f32));
        for (hp_bytes[@intCast(lay.off_dn_codes)..][0 .. H * (N / 2)]) |*b| b.* = rand.int(u8);
        for (hp_bytes[@intCast(lay.off_dn_sub)..][0 .. H * (N / 32)]) |*b| b.* = rand.int(u8);
        const dn_sup: []f16 = @alignCast(std.mem.bytesAsSlice(f16, hp_bytes[@intCast(lay.off_dn_super)..][0 .. H * 2]));
        for (dn_sup) |*s| s.* = @floatCast(0.0003 + 0.0002 * rand.float(f32));
    }

    const sr_in_buf = try ctx.allocBuffer(H * 4);
    defer ctx.freeBuffer(sr_in_buf);
    const sl_up_buf = try ctx.allocBuffer(N * 4);
    defer ctx.freeBuffer(sl_up_buf);
    const sr_dn_buf = try ctx.allocBuffer(N * 4);
    defer ctx.freeBuffer(sr_dn_buf);
    const sl_dn_buf = try ctx.allocBuffer(H * 4);
    defer ctx.freeBuffer(sl_dn_buf);
    fillSigns(0xA819, sr_in_buf.slice(f32, H));
    @memset(sl_up_buf.slice(f32, N), 1.0);
    fillSigns(0xC819, sr_dn_buf.slice(f32, N));
    @memset(sl_dn_buf.slice(f32, H), 1.0);

    const x_buf = try ctx.allocBuffer(MAX_ROWS * H * 2);
    defer ctx.freeBuffer(x_buf);
    for (x_buf.slice(u16, MAX_ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 1.2);

    const inds_buf = try ctx.allocBuffer(MAX_PAIRS * 4);
    defer ctx.freeBuffer(inds_buf);
    const ht_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(ht_buf);
    const ht = ht_buf.slice(u32, E);
    ht[0] = INVALID_SLOT; // cold PRQ-I8
    ht[1] = 0; // hot HSQ4-Unif-G8 slot 0
    ht[2] = INVALID_SLOT; // cold PRQ-I8
    ht[3] = 1; // hot HSQ4-Unif-G8 slot 1

    const x_rot = try ctx.allocBuffer(MAX_ROWS * H * 2);
    defer ctx.freeBuffer(x_rot);
    const act_rot = try ctx.allocBuffer(MAX_PAIRS * N * 2);
    defer ctx.freeBuffer(act_rot);
    const pad_pairs: usize = MAX_PAIRS + 64;
    const x_a8 = try ctx.allocBuffer(pad_pairs * H);
    defer ctx.freeBuffer(x_a8);
    const x_a8_sc = try ctx.allocBuffer(pad_pairs * (H / 128) * 4);
    defer ctx.freeBuffer(x_a8_sc);
    const act_a8 = try ctx.allocBuffer(pad_pairs * N);
    defer ctx.freeBuffer(act_a8);
    const act_a8_sc = try ctx.allocBuffer(pad_pairs * (N / 128) * 4);
    defer ctx.freeBuffer(act_a8_sc);
    const slots_buf = try ctx.allocBuffer(E * 3 * 4);
    defer ctx.freeBuffer(slots_buf);
    const nslots_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(nslots_buf);
    const pairs_buf = try ctx.allocBuffer(MAX_PAIRS * 4);
    defer ctx.freeBuffer(pairs_buf);
    const tally_buf = try ctx.allocBuffer(256);
    defer ctx.freeBuffer(tally_buf);
    const out_scalar = try ctx.allocBuffer(MAX_PAIRS * H * 4);
    defer ctx.freeBuffer(out_scalar);
    const out_nax = try ctx.allocBuffer(MAX_PAIRS * H * 4);
    defer ctx.freeBuffer(out_nax);
    ctx.commitResidency();

    std.debug.print("\n=== Ergo SiOQ v0.9.3 Metal 4.1 NAX Prefill Parity & Speed ({s}, H={d}, N={d}) ===\n", .{ ctx.deviceName(), H, N });
    const row_sizes = [_]u32{ 1, 16, 64, 128, 256 };
    for (row_sizes) |rows| {
        const total_pairs = rows * TOPK;
        const inds = inds_buf.slice(u32, total_pairs);
        for (0..rows) |r| {
            // Split across 2 cold PRQ-I8 (0, 2) and 2 hot HSQ4-Unif-G8 (1, 3)
            inds[r * TOPK + 0] = if ((r & 1) == 0) 0 else 2;
            inds[r * TOPK + 1] = if ((r & 1) == 0) 1 else 3;
        }
        const pop_up_args = PopUpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = 8,
            .state_bits = 16,
            .per_expert_data = w_up_seeds * 2,
            .per_expert_scale = N * 2,
            .tier = SIOQ_TIER_PRQ_I8,
            .cb = 0,
            .rot_l_up = 0,
            .rot_r_dn = 0,
        };
        const pop_dn_args = PopDownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = 8,
            .state_bits = 16,
            .per_expert_data = w_dn_seeds * 2,
            .per_expert_scale = H * 2,
            .tier = SIOQ_TIER_PRQ_I8,
            .cb = 0,
            .rot_l_dn = 0,
        };
        const hi_up_args = HiUpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .slot_bytes = lay.slot_bytes,
            .off_codes = lay.off_up_codes,
            .off_super = lay.off_up_super,
            .off_sub = lay.off_up_sub,
            .hot_fmt = 1,
            .rot_r_dn = 0,
        };
        const hi_dn_args = HiDownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .slot_bytes = lay.slot_bytes,
            .off_codes = lay.off_dn_codes,
            .off_super = lay.off_dn_super,
            .off_sub = lay.off_dn_sub,
            .hot_fmt = 1,
        };

        // Prep X_rot + bucket slots once
        {
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_fwht);
            enc.setBuffer(x_buf, 0, 0);
            enc.setBuffer(sr_in_buf, 0, 1);
            enc.setBuffer(x_rot, 0, 2);
            enc.setValue(FwhtArgs{ .rows = rows, .hidden = H, .use_rot = 0 }, 3);
            enc.dispatchGroups(.{ .width = H / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.setPipeline(p_bkt);
            enc.setBuffer(inds_buf, 0, 0);
            enc.setBuffer(slots_buf, 0, 1);
            enc.setBuffer(nslots_buf, 0, 2);
            enc.setBuffer(pairs_buf, 0, 3);
            enc.setBuffer(tally_buf, 0, 4);
            enc.setValue(BucketArgs{ .total_pairs = total_pairs, .num_experts = E, .layer = 0, .tally_active = 0 }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }

        // Helper timings: 1 warmup CB + 1 Metal 4 CB with `reps` back-to-back layer dispatches (matches 63-layer Ergo prefill!)
        const reps: usize = if (rows <= 64) 10 else 6;
        var prq_sc_ms: f64 = 0;
        var prq_nax_ms: f64 = 0;
        var hsq_sc_ms: f64 = 0;
        var hsq_nax_ms: f64 = 0;

        // 1. PRQ-I8 scalar
        for (0..2) |phase| {
            const n_it: usize = if (phase == 0) 1 else reps;
            const t0 = posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (0..n_it) |_| {
                enc.setPipeline(p_pop_up);
                enc.setBuffer(w_up_buf, 0, 0);
                enc.setBuffer(s_up_buf, 0, 1);
                enc.setBuffer(x_rot, 0, 2);
                enc.setBuffer(ht_buf, 0, 3);
                enc.setBuffer(slots_buf, 0, 4);
                enc.setBuffer(nslots_buf, 0, 5);
                enc.setBuffer(pairs_buf, 0, 6);
                enc.setBuffer(sl_up_buf, 0, 7);
                enc.setBuffer(sr_dn_buf, 0, 8);
                enc.setBuffer(act_rot, 0, 9);
                enc.setValue(pop_up_args, 10);
                enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_pop_dn);
                enc.setBuffer(w_dn_buf, 0, 0);
                enc.setBuffer(s_dn_buf, 0, 1);
                enc.setBuffer(act_rot, 0, 2);
                enc.setBuffer(ht_buf, 0, 3);
                enc.setBuffer(slots_buf, 0, 4);
                enc.setBuffer(nslots_buf, 0, 5);
                enc.setBuffer(pairs_buf, 0, 6);
                enc.setBuffer(sl_dn_buf, 0, 7);
                enc.setBuffer(out_scalar, 0, 8);
                enc.setValue(pop_dn_args, 9);
                enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end();
            cb.commit();
            try ctx.waitIdle();
            if (phase == 1) prq_sc_ms = @as(f64, @floatFromInt(posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0)) / 1e6 / @as(f64, @floatFromInt(reps));
        }

        // 2. HSQ4-Unif-G8 scalar
        for (0..2) |phase| {
            const n_it: usize = if (phase == 0) 1 else reps;
            const t0 = posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (0..n_it) |_| {
                enc.setPipeline(p_hi4_up);
                enc.setBuffer(hot_pool, 0, 0);
                enc.setBuffer(x_rot, 0, 1);
                enc.setBuffer(ht_buf, 0, 2);
                enc.setBuffer(slots_buf, 0, 3);
                enc.setBuffer(nslots_buf, 0, 4);
                enc.setBuffer(pairs_buf, 0, 5);
                enc.setBuffer(sr_dn_buf, 0, 6);
                enc.setBuffer(act_rot, 0, 7);
                enc.setValue(hi_up_args, 8);
                enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_hi4_dn);
                enc.setBuffer(hot_pool, 0, 0);
                enc.setBuffer(act_rot, 0, 1);
                enc.setBuffer(ht_buf, 0, 2);
                enc.setBuffer(slots_buf, 0, 3);
                enc.setBuffer(nslots_buf, 0, 4);
                enc.setBuffer(pairs_buf, 0, 5);
                enc.setBuffer(out_scalar, 0, 6);
                enc.setValue(hi_dn_args, 7);
                enc.dispatchGroups(.{ .width = H / 128, .height = E, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end();
            cb.commit();
            try ctx.waitIdle();
            if (phase == 1) hsq_sc_ms = @as(f64, @floatFromInt(posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0)) / 1e6 / @as(f64, @floatFromInt(reps));
        }

        // 3. PRQ-I8 NAX (including gather_x_a8 + post_a8)
        for (0..2) |phase| {
            const n_it: usize = if (phase == 0) 1 else reps;
            const t0 = posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (0..n_it) |_| {
                enc.setPipeline(p_gather);
                enc.setBuffer(x_rot, 0, 0);
                enc.setBuffer(pairs_buf, 0, 1);
                enc.setBuffer(x_a8, 0, 2);
                enc.setBuffer(x_a8_sc, 0, 3);
                enc.setValue(GatherA8Args{ .total_pairs = total_pairs, .dim = H, .topk = TOPK }, 4);
                enc.dispatchGroups(.{ .width = H / 128, .height = total_pairs, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_prq_up_nax);
                enc.setBuffer(w_up_buf, 0, 0);
                enc.setBuffer(s_up_buf, 0, 1);
                enc.setBuffer(x_a8, 0, 2);
                enc.setBuffer(x_a8_sc, 0, 3);
                enc.setBuffer(ht_buf, 0, 4);
                enc.setBuffer(slots_buf, 0, 5);
                enc.setBuffer(nslots_buf, 0, 6);
                enc.setBuffer(act_rot, 0, 7);
                enc.setValue(pop_up_args, 8);
                enc.dispatchGroups(.{ .width = N / 64, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_post);
                enc.setBuffer(act_rot, 0, 0);
                enc.setBuffer(act_a8, 0, 1);
                enc.setBuffer(act_a8_sc, 0, 2);
                enc.setBuffer(ht_buf, 0, 3);
                enc.setBuffer(slots_buf, 0, 4);
                enc.setBuffer(nslots_buf, 0, 5);
                enc.setBuffer(sr_dn_buf, 0, 6);
                enc.setValue(ActPostA8Args{ .inter = N, .experts = E, .rot_r_dn = 0, .cold_up_nax = 1, .hot_up_nax = 0, .cold_dn_nax = 1, .hot_dn_nax = 0 }, 7);
                enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_prq_dn_nax);
                enc.setBuffer(w_dn_buf, 0, 0);
                enc.setBuffer(s_dn_buf, 0, 1);
                enc.setBuffer(act_a8, 0, 2);
                enc.setBuffer(act_a8_sc, 0, 3);
                enc.setBuffer(ht_buf, 0, 4);
                enc.setBuffer(slots_buf, 0, 5);
                enc.setBuffer(nslots_buf, 0, 6);
                enc.setBuffer(pairs_buf, 0, 7);
                enc.setBuffer(out_nax, 0, 8);
                enc.setValue(pop_dn_args, 9);
                enc.dispatchGroups(.{ .width = H / 64, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end();
            cb.commit();
            try ctx.waitIdle();
            if (phase == 1) prq_nax_ms = @as(f64, @floatFromInt(posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0)) / 1e6 / @as(f64, @floatFromInt(reps));
        }

        // 4. HSQ4-Unif-G8 NAX (including gather_x_a8 + post_a8)
        for (0..2) |phase| {
            const n_it: usize = if (phase == 0) 1 else reps;
            const t0 = posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (0..n_it) |_| {
                enc.setPipeline(p_gather);
                enc.setBuffer(x_rot, 0, 0);
                enc.setBuffer(pairs_buf, 0, 1);
                enc.setBuffer(x_a8, 0, 2);
                enc.setBuffer(x_a8_sc, 0, 3);
                enc.setValue(GatherA8Args{ .total_pairs = total_pairs, .dim = H, .topk = TOPK }, 4);
                enc.dispatchGroups(.{ .width = H / 128, .height = total_pairs, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_hsq_up_nax);
                enc.setBuffer(hot_pool, 0, 0);
                enc.setBuffer(x_a8, 0, 1);
                enc.setBuffer(x_a8_sc, 0, 2);
                enc.setBuffer(ht_buf, 0, 3);
                enc.setBuffer(slots_buf, 0, 4);
                enc.setBuffer(nslots_buf, 0, 5);
                enc.setBuffer(act_rot, 0, 6);
                enc.setValue(hi_up_args, 7);
                enc.dispatchGroups(.{ .width = N / 64, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_post);
                enc.setBuffer(act_rot, 0, 0);
                enc.setBuffer(act_a8, 0, 1);
                enc.setBuffer(act_a8_sc, 0, 2);
                enc.setBuffer(ht_buf, 0, 3);
                enc.setBuffer(slots_buf, 0, 4);
                enc.setBuffer(nslots_buf, 0, 5);
                enc.setBuffer(sr_dn_buf, 0, 6);
                enc.setValue(ActPostA8Args{ .inter = N, .experts = E, .rot_r_dn = 0, .cold_up_nax = 0, .hot_up_nax = 1, .cold_dn_nax = 0, .hot_dn_nax = 1 }, 7);
                enc.dispatchGroups(.{ .width = N / 128, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_hsq_dn_nax);
                enc.setBuffer(hot_pool, 0, 0);
                enc.setBuffer(act_a8, 0, 1);
                enc.setBuffer(act_a8_sc, 0, 2);
                enc.setBuffer(ht_buf, 0, 3);
                enc.setBuffer(slots_buf, 0, 4);
                enc.setBuffer(nslots_buf, 0, 5);
                enc.setBuffer(pairs_buf, 0, 6);
                enc.setBuffer(out_nax, 0, 7);
                enc.setValue(hi_dn_args, 8);
                enc.dispatchGroups(.{ .width = H / 64, .height = E, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end();
            cb.commit();
            try ctx.waitIdle();
            if (phase == 1) hsq_nax_ms = @as(f64, @floatFromInt(posix_c.clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0)) / 1e6 / @as(f64, @floatFromInt(reps));
        }

        // Parity comparison across cold (pair = r*2+0) and hot (pair = r*2+1)
        const ref_all = out_scalar.slice(f32, total_pairs * H);
        const got_all = out_nax.slice(f32, total_pairs * H);
        var mc = ParityMetrics{};
        var mh = ParityMetrics{};
        {
            var err2_c: f64 = 0;
            var ref2_c: f64 = 0;
            var got2_c: f64 = 0;
            var dot_c: f64 = 0;
            var err2_h: f64 = 0;
            var ref2_h: f64 = 0;
            var got2_h: f64 = 0;
            var dot_h: f64 = 0;
            for (0..rows) |r| {
                const pc = (r * TOPK + 0) * H;
                const ph = (r * TOPK + 1) * H;
                for (0..H) |c| {
                    const rc: f64 = ref_all[pc + c];
                    const gc: f64 = got_all[pc + c];
                    const dc = @abs(rc - gc);
                    if (dc > mc.max_abs) mc.max_abs = dc;
                    err2_c += dc * dc;
                    ref2_c += rc * rc;
                    got2_c += gc * gc;
                    dot_c += rc * gc;

                    const rh: f64 = ref_all[ph + c];
                    const gh: f64 = got_all[ph + c];
                    const dh = @abs(rh - gh);
                    if (dh > mh.max_abs) mh.max_abs = dh;
                    err2_h += dh * dh;
                    ref2_h += rh * rh;
                    got2_h += gh * gh;
                    dot_h += rh * gh;
                }
            }
            mc.rel_l2 = if (ref2_c > 0.0) @sqrt(err2_c / ref2_c) else 0.0;
            mc.cos = if (ref2_c * got2_c > 0.0) dot_c / @sqrt(ref2_c * got2_c) else 1.0;
            mh.rel_l2 = if (ref2_h > 0.0) @sqrt(err2_h / ref2_h) else 0.0;
            mh.cos = if (ref2_h * got2_h > 0.0) dot_h / @sqrt(ref2_h * got2_h) else 1.0;
        }

        // Total FLOPs per tier (up + down across `rows` tokens = 2 * (2 * rows * N * H))
        const tier_ops: f64 = 4.0 * @as(f64, @floatFromInt(rows)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(H));
        const prq_tops = tier_ops / (prq_nax_ms * 1e9);
        const hsq_tops = tier_ops / (hsq_nax_ms * 1e9);
        std.debug.print(
            "rows={d:3} | PRQ-I8: scalar={d:.3}ms NAX={d:.3}ms ({d:.2}x, {d:.1} TOPS) max={d:.5} rel_l2={d:.5} cos={d:.6}\n",
            .{ rows, prq_sc_ms, prq_nax_ms, prq_sc_ms / prq_nax_ms, prq_tops, mc.max_abs, mc.rel_l2, mc.cos },
        );
        std.debug.print(
            "        | HSQ4-G8: scalar={d:.3}ms NAX={d:.3}ms ({d:.2}x, {d:.1} TOPS) max={d:.5} rel_l2={d:.5} cos={d:.6}\n",
            .{ hsq_sc_ms, hsq_nax_ms, hsq_sc_ms / hsq_nax_ms, hsq_tops, mh.max_abs, mh.rel_l2, mh.cos },
        );
        try std.testing.expect(mc.cos >= 0.9999);
        try std.testing.expect(mh.cos >= 0.9999);
        try std.testing.expect(mc.rel_l2 < 0.015);
        try std.testing.expect(mh.rel_l2 < 0.015);
    }
}
