//! SiOQ v0.9.6 DeepSeek-V4.1-Flash Zero-Copy POP25/CPT-I8/CPT-FP8/CurveTQ/PRQ-I8 Cold + SIOQHI01 DynaMoE Hot Metal Runtime.
//!
//! Architecture:
//!   - Cold Tier (`moe_pop25-00000..NN.sioq`, pure SIOQ0001 v0.9.2..v0.9.6):
//!       Zero-copy `mtl.MappedFile` + `device.bufferNoCopy`, 16 KiB aligned, validated via
//!       `core.sioq_loader` (CRC32C, `SIOQ_TIER_TRELLIS_I8` with `SIOQ_CB_POP25 = 8`,
//!       `SIOQ_CB_CPT_I8 = 1`, or `SIOQ_CB_CPT_FP8 = 2` + `SCALE_TILE128_FP16` / `G128_F16` /
//!       `ROW_U4_G128` + `state_bits` in `{12, 16}`, or `SIOQ_TIER_PRQ_I8 = 7` with
//!       `SCALE_HI_ROW_F16 = 11`, with `ROT_H128 = 1` or `CurveTQ` `ROT_NONE = 0` /
//!       `TFLAG_CURVETQ_NOROT` FWHT bypass).
//!       Stores stacked `[384, N, K]` `w1`, `w3`, `w2` per backbone layer (`0..39`).
//!   - Hot Lossless Companion (`hot_mxfp4/layer_00..39.sioqhi`, strict SIOQHI01 v0.9.2):
//!       Validated via `sioq_loader.validateHiCompanion` (CRC32C, 64 KiB aligned, cryptographically
//!       pinned to cold `weights_sha256`), opened strictly `O_RDONLY | F_NOCACHE` (NEVER mmap'd ->
//!       0 B macOS UBC page-cache creep!). Each native lossless MXFP4 expert record is exactly
//!       18,808,832 B (`287 * 64 KiB` = `1,148 * 16 KiB` Apple VM pages).
//!   - Wired Hot Pool:
//!       ONE fixed `MTLBuffer` (`TF_DSV41_DYNAMOE_HOT_GIB`, default `auto` = `recommendedMaxWorkingSetSize - (cold_gib + 20 GiB)`, capped at 256 GiB)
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
const proto = core.sioq_dynamoe_proto;
const host = @import("dsv41");
const experts_mod = @import("experts.zig");
const weights_mod = @import("weights.zig");
const e8m0_lut = @import("e8m0_lut.zig");

const Config = host.config.Config;
const ExpertPtrs = experts_mod.ExpertPtrs;

const posix_c = struct {
    extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
    extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
    extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn usleep(usec: u32) c_int;
    extern "c" fn setiopolicy_np(iotype: c_int, scope: c_int, policy: c_int) c_int;
};

const O_RDONLY: c_int = 0x0000;
const O_WRONLY_CREAT_TRUNC: c_int = 0x0001 | 0x0200 | 0x0400; // macOS O_WRONLY|O_CREAT|O_TRUNC
const F_NOCACHE: c_int = 48;
const SEEK_END: c_int = 2;
const SIOQ_ROT_NONE: u32 = 0;
const SIOQ_ROT_H128: u32 = 1;

fn computeHeaderCrc(h: *const sioq.FileHeader) u32 {
    var copy = h.*;
    copy.header_crc32 = 0;
    return sioq.crc32c(std.mem.asBytes(&copy), 0);
}

/// Fail-closed SiOQ v8/v9 cold shard header validation: magic/header_bytes, version, CRC32C,
/// shard bounds/index, `layout_abi`, `abi_flags`, non-zero power-of-2 `payload_align_bytes`,
/// and cross-shard consistency against `shard0` when `expected_shard_index > 0`.
pub fn validateColdShardHeader(bytes: []const u8, expected_shard_index: u32, shard0: ?*const sioq.FileHeader) !sioq.FileHeader {
    if (bytes.len < @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(sioq.FileHeader)]);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
    if (hdr.version_major < sioq.VERSION_MAJOR_V8 or hdr.version_major > sioq.VERSION_MAJOR_V9) return error.Unsupported;
    if (computeHeaderCrc(&hdr) != hdr.header_crc32) return error.BadCrc;
    if (hdr.shard_count == 0 or hdr.shard_count > sioq.MAX_SHARDS) return error.BadSioqHeader;
    if (hdr.shard_index != expected_shard_index or hdr.shard_index >= hdr.shard_count) return error.BadSioqHeader;
    if (!sioq.isValidLayoutAbi(hdr.layout_abi)) return error.BadSioqHeader;
    if ((hdr.abi_flags & ~sioq.AbiFlags.KNOWN_MASK) != 0) return error.Unsupported;
    if (hdr.payload_align_bytes == 0 or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.BadSioqHeader;
    if (shard0) |s0| {
        if (hdr.shard_count != s0.shard_count or
            hdr.version_major != s0.version_major or
            hdr.flags != s0.flags or
            hdr.layout_abi != s0.layout_abi or
            hdr.payload_align_bytes != s0.payload_align_bytes)
        {
            return error.BadSioqHeader;
        }
    }
    return hdr;
}

fn validateHiHeaderFd(fd: c_int, expected_weights_sha: [32]u8, expected_source_sha: [32]u8) !sioq.HiCompanionHeader {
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
    if (hdr.companion_kind > @backingInt(sioq.HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    if ((hdr.flags & sioq.HI_FLAG_SHARED_SOURCE) != 0) {
        if (hdr.companion_kind != @backingInt(sioq.HiCompanionKind.full_replace)) return error.Unsupported;
        var sacc: u8 = 0;
        for (expected_source_sha) |b| sacc |= b;
        if (sacc == 0 or !std.mem.eql(u8, &hdr.target_weights_sha256, &expected_source_sha)) return error.KeyMismatch;
    } else {
        if (!std.mem.eql(u8, &hdr.target_weights_sha256, &expected_weights_sha)) return error.KeyMismatch;
    }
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
pub const OFF_W2S_REL: usize = OFF_W2S - OFF_W2P; // 5,898,240 B
pub const SLOT_BYTES: usize = 18_808_832;

pub const Mode = enum {
    off, // Pure cold POP25 (0 hot slots)
    static, // Pre-warmed static SIQSENS1 hot pool (no live swaps)
    pinned, // 100% global top-K pinned at boot (Class A T=0 deterministic, 0 runtime swaps)
    adaptive, // Partitioned 70/30 pinned core + live async F_NOCACHE pread adaptive ring
};

pub const CommitMode = enum {
    async,
    prefill_sync,
};

pub const MixedExpertMeta = extern struct {
    data_rel_off: u64,
    scale_rel_off: u64,
    rate_q4: u32,
    pad0: u32 = 0,
};

pub fn isTrellisOrMixed(tier: u32) bool {
    return tier == @backingInt(sioq.Tier.trellis_i8) or tier == @backingInt(sioq.Tier.mixed_expert_bank);
}

pub const TensorView = struct {
    shard_idx: u32,
    data_off: usize,
    scale_off: usize,
    per_expert_data: usize,
    per_expert_scale: usize,
    tier: u32 = @backingInt(sioq.Tier.trellis_i8),
    scale_mode: u32 = @backingInt(sioq.ScaleMode.tile128_fp16),
    codebook: u32 = @backingInt(sioq.Codebook.pop25),
    rotation: u32 = SIOQ_ROT_H128,
    tensor_flags: u8 = 0,
    rate_q4: u16,
    state_bits: u16,
    rot_seed_left: u64,
    rot_seed_right: u64,
    min_rate_q4: u16 = 0,
    max_rate_q4: u16 = 0,
    sum_rate_q4: u64 = 0,
    all_fast_cpt: bool = false,
    meta_base: u32 = 0,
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
    tier_w1: u32 = @backingInt(sioq.Tier.trellis_i8),
    tier_w3: u32 = @backingInt(sioq.Tier.trellis_i8),
    cb_w1: u32 = @backingInt(sioq.Codebook.pop25),
    cb_w3: u32 = @backingInt(sioq.Codebook.pop25),
    rot_l_w1: u32 = 1,
    rot_l_w3: u32 = 1,
    rot_r_w2: u32 = 1,
    state_bits_w3: u32 = 16,
    x_is_bf16: u32 = 0,
    max_count: u32 = 0xFFFFFFFF,
    scale_mode_w1: u32 = @backingInt(sioq.ScaleMode.tile128_fp16),
    scale_mode_w3: u32 = @backingInt(sioq.ScaleMode.tile128_fp16),
    meta_base_w1: u32 = 0,
    meta_base_w3: u32 = 0,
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
    tier: u32 = @backingInt(sioq.Tier.trellis_i8),
    cb: u32 = @backingInt(sioq.Codebook.pop25),
    rot_l: u32 = 1,
    max_count: u32 = 0xFFFFFFFF,
    scale_mode: u32 = @backingInt(sioq.ScaleMode.tile128_fp16),
    meta_base: u32 = 0,
    pad_meta: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(MixedExpertMeta) == 24);
    std.debug.assert(@sizeOf(UpArgs) == 112);
    std.debug.assert(@sizeOf(DownArgs) == 64);
}

const TallyArgs = extern struct {
    layer: u32,
    experts: u32,
};

const CombInvFwhtArgs = extern struct {
    rows: u32,
    hidden: u32,
    topk: u32,
    per_group: u32,
};

const InvFwhtYrArgs = extern struct {
    rows: u32,
    hidden: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\#if __METAL_VERSION__ >= 400
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\#define SIOQ_HAS_NAX 1
    \\#else
    \\#define SIOQ_HAS_NAX 0
    \\#endif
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
    \\struct MixedExpertMeta {
    \\  ulong data_rel_off;
    \\  ulong scale_rel_off;
    \\  uint rate_q4;
    \\  uint pad0;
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
    \\  uint x_is_bf16, max_count, scale_mode_w1, scale_mode_w3;
    \\  uint meta_base_w1, meta_base_w3;
    \\};
    \\struct DownArgs {
    \\  uint hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, tier, cb, rot_l;
    \\  uint max_count, scale_mode, meta_base, pad_meta;
    \\};
    \\struct TallyArgs { uint layer; uint experts; };
    \\struct CombInvFwhtArgs { uint rows; uint hidden; uint topk; uint per_group; };
    \\struct InvFwhtYrArgs { uint rows; uint hidden; uint pad0; uint pad1; };
    \\
    \\inline void sioq_resolve_proj(
    \\    const device uint* W, const device half* S,
    \\    const device MixedExpertMeta* meta,
    \\    uint eid, uint tier, uint meta_base,
    \\    uint default_nw, ulong per_d, uint per_s,
    \\    thread uint& out_nw,
    \\    const device uint* thread & out_w,
    \\    const device half* thread & out_s)
    \\{
    \\  if (tier == 14u) {
    \\    const MixedExpertMeta m = meta[ulong(meta_base) + ulong(eid)];
    \\    out_nw = m.rate_q4;
    \\    out_w  = W + m.data_rel_off / 4ul;
    \\    out_s  = S + m.scale_rel_off / 2ul;
    \\  } else {
    \\    out_nw = default_nw;
    \\    out_w  = W + (ulong(eid) * per_d) / 4ul;
    \\    out_s  = S + (ulong(eid) * ulong(per_s)) / 2ul;
    \\  }
    \\}
    \\
    \\inline float sioq_trellis_scale(const device half* s_base, uint out_r, uint rows, uint tr, uint tc, uint tc_cnt, uint scale_mode) {
    \\  if (scale_mode == 16u) {
    \\    return float(s_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]);
    \\  }
    \\  if (scale_mode == 17u) {
    \\    const float sup = float(s_base[out_r]);
    \\    const uint u4_bytes = (tc_cnt + 1u) >> 1u;
    \\    const device uchar* u4_base = (const device uchar*)(s_base + rows);
    \\    const uchar b = u4_base[ulong(out_r) * ulong(u4_bytes) + (tc >> 1u)];
    \\    const uint q = ((tc & 1u) != 0u) ? ((uint(b) >> 4u) & 0xFu) : (uint(b) & 0xFu);
    \\    return sup * (float(q + 1u) * (1.0f / 16.0f));
    \\  }
    \\  return float(s_base[ulong(tr) * ulong(tc_cnt) + ulong(tc)]);
    \\}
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
    \\// Exact v0.9.3/v0.9.6 SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8 = 2) 64-entry E4M3 Gaussian LUT in FP16
    \\// (all 64 E4M3 entries in [-26.0, +26.0] are 0-ULP exact in IEEE binary16, bit-for-bit
    \\// identical to sioq_math.c:SIOQ_CPT_LUT_FP8 and dsv41_sioq_cpt.cu:CPT_LUT_FP8).
    \\constant half SIOQ_CPT_LUT_FP8_F16[64] = {
    \\  -26.0h, -24.0h, -20.0h, -20.0h, -18.0h, -16.0h, -16.0h, -15.0h,
    \\  -14.0h, -13.0h, -13.0h, -12.0h, -11.0h, -10.0h, -10.0h,  -9.0h,
    \\   -9.0h,  -8.0h,  -7.5h,  -7.0h,  -6.5h,  -5.5h,  -5.0h,  -4.5h,
    \\   -4.0h,  -3.5h,  -3.0h,  -2.5h, -1.75h, -1.25h, -0.625h, 0.0h,
    \\  0.625h,  1.25h,  1.75h,   2.5h,   3.0h,   3.5h,   4.0h,   4.5h,
    \\    5.0h,   5.5h,   6.5h,   7.0h,   7.5h,   8.0h,   9.0h,   9.0h,
    \\   10.0h,  10.0h,  11.0h,  12.0h,  13.0h,  13.0h,  14.0h,  15.0h,
    \\   16.0h,  16.0h,  18.0h,  20.0h,  20.0h,  24.0h,  26.0h,   0.0h
    \\};
    \\
    \\inline half sioq_cpt_fp8(ushort state16) {
    \\  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    \\  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    \\  return SIOQ_CPT_LUT_FP8_F16[u1 + u2];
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
    \\    const threadgroup half (&tg_x)[8][128],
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
    \\    const threadgroup half (&tg_x)[8][128],
    \\    const device half* cpt_lut12,
    \\    ushort lane,
    \\    thread float (&out)[RN])
    \\{
    \\  (void)cpt_lut12;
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
    \\      if ((CB == 1u || CB == 2u) && S_BITS == 12u) {
    \\        wv = float(cpt_lut12[val & 4095u]);
    \\      } else {
    \\        ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
    \\        if (CB == 2u) {
    \\          wv = float(sioq_cpt_fp8(st16));
    \\        } else {
    \\          wv = float((CB == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
    \\        }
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
    \\    const threadgroup half (&tg_x)[8][128],
    \\    const device half* cpt_lut12,
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    ushort lane,
    \\    thread float (&out)[RN],
    \\    bool allow_lut12 = true)
    \\{
    \\  if ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12) {
    \\    switch (nw) {
    \\      case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\      case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\      case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\      case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\      case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\      case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\      case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\      case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\      default: break;
    \\    }
    \\  } else if (cb == 1u) {
    \\    if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        default: break;
    \\      }
    \\    }
    \\  } else if (cb == 2u) {
    \\    if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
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
    \\        case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
    \\        case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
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
    \\      if ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12) {
    \\        wv = float(cpt_lut12[val & 4095u]);
    \\      } else {
    \\        ushort st16 = ushort((val & s_mask) << shift_up);
    \\        wv = (cb == 2u) ? float(sioq_cpt_fp8(st16))
    \\                        : float((cb == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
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
    \\// Generic fallback tiled MMA (POP25 / CPT-I8 / CPT-FP8 / CPT-16 / arbitrary rate_q4).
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
    \\    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4],
    \\    bool allow_lut12 = true)
    \\{
    \\  uchar pat[4];
    \\  sioq_rate_pat(nw, pat);
    \\  const uint p0 = pat[0], p1 = pat[1], p2 = pat[2], p3 = pat[3];
    \\  const uint total_bits = nw * 32u;
    \\  const uint s_mask = (1u << s_bits) - 1u;
    \\  const uint shift_up = 16u - s_bits;
    \\  const bool use_lut12 = ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12);
    \\  const bool is_cpt = (cb == 1u);
    \\  const bool is_fp8 = (cb == 2u);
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
    \\          const half wh = is_fp8 ? sioq_cpt_fp8(st16) : half(is_cpt ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
    \\          tg_w[gd * 4u + j][lane] = wh * sc_h;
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
    \\    thread simdgroup_matrix<float, 8, 8> (&acc)[2][4],
    \\    bool allow_lut12 = true)
    \\{
    \\  if ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12) {
    \\    switch (nw) {
    \\      case  8u: trellis_ring128_mma_lut12< 8u, 2u, 2u, 2u, 2u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case  9u: trellis_ring128_mma_lut12< 9u, 2u, 2u, 2u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 10u: trellis_ring128_mma_lut12<10u, 2u, 3u, 2u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 11u: trellis_ring128_mma_lut12<11u, 2u, 3u, 3u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 12u: trellis_ring128_mma_lut12<12u, 3u, 3u, 3u, 3u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 13u: trellis_ring128_mma_lut12<13u, 3u, 3u, 3u, 4u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 14u: trellis_ring128_mma_lut12<14u, 3u, 4u, 3u, 4u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      case 16u: trellis_ring128_mma_lut12<16u, 4u, 4u, 4u, 4u>(sg_ptr, tg_x, tg_w, cpt_lut12, lane, do_m1, sc_h, acc); return;
    \\      default: break;
    \\    }
    \\  }
    \\  trellis_ring128_mma_generic(sg_ptr, tg_x, tg_w, cpt_lut12, nw, s_bits, cb, lane, do_m1, sc_h, acc, allow_lut12);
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
    \\    device bfloat*           hot_act   [[buffer(16)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w1p != nullptr) return;
    \\  const bool w2_hot = (table[eid].w2p != nullptr);
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  uint nw1, nw3;
    \\  const device uint* w1_e; const device uint* w3_e;
    \\  const device half* s1_base; const device half* s3_base;
    \\  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
    \\  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
    \\  const ulong sg_words_1 = ulong(nw1) * 32ul;
    \\  const ulong sg_words_3 = ulong(nw3) * 32ul;
    \\  const device ushort* w1_prq_e = (const device ushort*)w1_e;
    \\  const device ushort* w3_prq_e = (const device ushort*)w3_e;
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
    \\  threadgroup half  tg_x[2][8][128];
    \\  threadgroup float tg_g[2][8][128];
    \\  threadgroup float tg_u[2][8][128];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 8u) {
    \\    const uint rn = min(8u, count - r0);
    \\    uint rows_idx[8];
    \\    for (uint r = 0u; r < 8u; ++r) {
    \\      rows_idx[r] = pairs[first + r0 + min(r, rn - 1u)] / a.topk;
    \\    }
    \\    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    \\    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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
    \\        const float sc1 = (a.tier_w1 == 7u) ? 1.0f : sioq_trellis_scale(s1_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w1);
    \\        const float sc3 = (a.tier_w3 == 7u) ? 1.0f : sioq_trellis_scale(s3_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w3);
    \\        const bool allow_lut_w3 = (a.cb_w3 == a.cb_w1) || (a.cb_w1 != 1u && a.cb_w1 != 2u);
    \\        if (rn == 1u) {
    \\          float dg[1], du[1];
    \\          if (a.tier_w1 == 7u) {
    \\            prq_i8_dot_tile_rn<1u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
    \\            acc_g[0] += dg[0];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<1u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg, true);
    \\            acc_g[0] = fma(dg[0], sc1, acc_g[0]);
    \\          }
    \\          if (a.tier_w3 == 7u) {
    \\            prq_i8_dot_tile_rn<1u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
    \\            acc_u[0] += du[0];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<1u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du, allow_lut_w3);
    \\            acc_u[0] = fma(du[0], sc3, acc_u[0]);
    \\          }
    \\        } else if (rn == 2u) {
    \\          float dg[2], du[2];
    \\          if (a.tier_w1 == 7u) {
    \\            prq_i8_dot_tile_rn<2u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
    \\            for (uint r = 0u; r < 2u; ++r) acc_g[r] += dg[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<2u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg, true);
    \\            for (uint r = 0u; r < 2u; ++r) acc_g[r] = fma(dg[r], sc1, acc_g[r]);
    \\          }
    \\          if (a.tier_w3 == 7u) {
    \\            prq_i8_dot_tile_rn<2u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
    \\            for (uint r = 0u; r < 2u; ++r) acc_u[r] += du[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<2u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du, allow_lut_w3);
    \\            for (uint r = 0u; r < 2u; ++r) acc_u[r] = fma(du[r], sc3, acc_u[r]);
    \\          }
    \\        } else if (rn <= 4u) {
    \\          float dg[4], du[4];
    \\          if (a.tier_w1 == 7u) {
    \\            prq_i8_dot_tile_rn<4u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
    \\            for (uint r = 0u; r < 4u; ++r) acc_g[r] += dg[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<4u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg, true);
    \\            for (uint r = 0u; r < 4u; ++r) acc_g[r] = fma(dg[r], sc1, acc_g[r]);
    \\          }
    \\          if (a.tier_w3 == 7u) {
    \\            prq_i8_dot_tile_rn<4u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
    \\            for (uint r = 0u; r < 4u; ++r) acc_u[r] += du[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<4u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du, allow_lut_w3);
    \\            for (uint r = 0u; r < 4u; ++r) acc_u[r] = fma(du[r], sc3, acc_u[r]);
    \\          }
    \\        } else {
    \\          float dg[8], du[8];
    \\          if (a.tier_w1 == 7u) {
    \\            prq_i8_dot_tile_rn<8u>(w1_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], dg);
    \\            for (uint r = 0u; r < 8u; ++r) acc_g[r] += dg[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<8u>(w1_e + sg_idx * sg_words_1, tg_x[k_half], cpt_lut12, nw1, a.state_bits, a.cb_w1, lane, dg, true);
    \\            for (uint r = 0u; r < 8u; ++r) acc_g[r] = fma(dg[r], sc1, acc_g[r]);
    \\          }
    \\          if (a.tier_w3 == 7u) {
    \\            prq_i8_dot_tile_rn<8u>(w3_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], du);
    \\            for (uint r = 0u; r < 8u; ++r) acc_u[r] += du[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<8u>(w3_e + sg_idx * sg_words_3, tg_x[k_half], cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, lane, du, allow_lut_w3);
    \\            for (uint r = 0u; r < 8u; ++r) acc_u[r] = fma(du[r], sc3, acc_u[r]);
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
    \\      if (w2_hot) {
    \\        device bfloat* hdst = hot_act + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\        hdst[lane +  0u] = bfloat(z.x);
    \\        hdst[lane + 32u] = bfloat(z.y);
    \\        hdst[lane + 64u] = bfloat(z.z);
    \\        hdst[lane + 96u] = bfloat(z.w);
    \\      } else {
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
    \\    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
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
    \\  uint nw;
    \\  const device uint* w2_e;
    \\  const device half* s2_base;
    \\  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device ushort* w2_prq_e = (const device ushort*)w2_e;
    \\  const device half* s2_e = s2_base + ulong(tr) * ulong(tc_cnt);
    \\
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const uint out_r  = tr * 128u + r_loc;
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  const ulong prq_row_seeds = ulong(a.inter >> 3u);
    \\
    \\  threadgroup half  tg_x[2][8][128];
    \\  threadgroup float tg_y[2][8][128];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 8u) {
    \\    const uint rn = min(8u, count - r0);
    \\    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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
    \\        const float sc2 = (a.tier == 7u) ? 1.0f : sioq_trellis_scale(s2_base, out_r, a.hidden, tr, tc, tc_cnt, a.scale_mode);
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
    \\        } else if (rn <= 4u) {
    \\          float d[4];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<4u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[r] += d[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<4u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
    \\            for (uint r = 0u; r < 4u; ++r) acc[r] = fma(d[r], sc2, acc[r]);
    \\          }
    \\        } else {
    \\          float d[8];
    \\          if (a.tier == 7u) {
    \\            prq_i8_dot_tile_rn<8u>(w2_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], d);
    \\            for (uint r = 0u; r < 8u; ++r) acc[r] += d[r];
    \\          } else {
    \\            pop25_ring128_dot_tile_rn<8u>(w2_e + sg_idx * sg_words, tg_x[k_half], cpt_lut12, nw, a.state_bits, a.cb, lane, d);
    \\            for (uint r = 0u; r < 8u; ++r) acc[r] = fma(d[r], sc2, acc[r]);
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
    \\    device bfloat*           hot_act   [[buffer(16)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count < 8u || table[eid].w1p != nullptr) return;
    \\  const bool w2_hot = (table[eid].w2p != nullptr);
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  const uint mat = uint(sg) >> 2u;   // 0 = W1 (gate), 1 = W3 (up)
    \\  const uint r_sg = uint(sg) & 3u;
    \\  const uint s_bits = (mat == 0u) ? a.state_bits : a.state_bits_w3;
    \\  const uint cb = (mat == 0u) ? a.cb_w1 : a.cb_w3;
    \\  uint nw;
    \\  const device uint* w_e;
    \\  const device half* s_base;
    \\  if (mat == 0u) {
    \\    sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw, w_e, s_base);
    \\  } else {
    \\    sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw, w_e, s_base);
    \\  }
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const uint sm_cur = (mat == 0u) ? a.scale_mode_w1 : a.scale_mode_w3;
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  const uint out_r_lane = sg_row * 32u + uint(lane);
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
    \\      const half sc_h = half(sioq_trellis_scale(s_base, out_r_lane, a.inter, tr, tc, tc_cnt, sm_cur));
    \\      const bool allow_lut = (mat == 0u) || (a.cb_w3 == a.cb_w1) || (a.cb_w1 != 1u && a.cb_w1 != 2u);
    \\      trellis_ring128_mma_tile(w_e + sg_idx * sg_words, tg.lp.x, tg.lp.w[sg], cpt_lut12, nw, s_bits, cb, lane, do_m1, sc_h, acc, allow_lut);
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
    \\        if (w2_hot) {
    \\          device bfloat* hdst = hot_act + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\          hdst[lane +  0u] = bfloat(z.x);
    \\          hdst[lane + 32u] = bfloat(z.y);
    \\          hdst[lane + 64u] = bfloat(z.z);
    \\          hdst[lane + 96u] = bfloat(z.w);
    \\        } else {
    \\          if (a.rot_r_w2 != 0u) {
    \\            z.x *= signs_r2[r_out0 + lane +  0u];
    \\            z.y *= signs_r2[r_out0 + lane + 32u];
    \\            z.z *= signs_r2[r_out0 + lane + 64u];
    \\            z.w *= signs_r2[r_out0 + lane + 96u];
    \\            fwht128_simd4(z, lane);
    \\          }
    \\          device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\          dst[lane +  0u] = half(z.x);
    \\          dst[lane + 32u] = half(z.y);
    \\          dst[lane + 64u] = half(z.z);
    \\          dst[lane + 96u] = half(z.w);
    \\        }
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
    \\    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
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
    \\  uint nw;
    \\  const device uint* w2_e;
    \\  const device half* s2_base;
    \\  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg = uint(sg) & 3u;
    \\  const uint r_loc = r_sg * 32u + uint(lane);
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  const uint out_r_lane = sg_row * 32u + uint(lane);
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
    \\        const half sc_h = half(sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr, tc, tc_cnt, a.scale_mode));
    \\        trellis_ring128_mma_tile(w2_e + sg_idx * sg_words, tg.lp.x[k_half], tg.lp.w[sg], cpt_lut12, nw, a.state_bits, a.cb, lane, do_m1, sc_h, acc);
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
    \\// Pure-register CPT-I8 12-bit trellis words up to 4.0 bpw (NW=16, ZERO stack allocas!).
    \\struct CptWords { uint4 a, b, c, d; };
    \\
    \\template <uint NW>
    \\inline CptWords cpt_load_words(const device uint* sg_ptr, ushort lane) {
    \\  CptWords w;
    \\  w.a = *(const device uint4*)(sg_ptr + uint(lane) * 4u);
    \\  w.b = *(const device uint4*)(sg_ptr + 128u + uint(lane) * 4u);
    \\  if constexpr (NW == 8u) {
    \\    w.c = uint4(0u);
    \\    w.d = uint4(0u);
    \\  } else if constexpr (NW == 9u) {
    \\    w.c = uint4(sg_ptr[256u + uint(lane)], 0u, 0u, 0u);
    \\    w.d = uint4(0u);
    \\  } else if constexpr (NW == 10u) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + 256u + uint(lane) * 2u);
    \\    w.c = uint4(v.x, v.y, 0u, 0u);
    \\    w.d = uint4(0u);
    \\  } else if constexpr (NW == 11u) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + 256u + uint(lane) * 2u);
    \\    w.c = uint4(v.x, v.y, sg_ptr[320u + uint(lane)], 0u);
    \\    w.d = uint4(0u);
    \\  } else if constexpr (NW == 12u) {
    \\    w.c = *(const device uint4*)(sg_ptr + 256u + uint(lane) * 4u);
    \\    w.d = uint4(0u);
    \\  } else if constexpr (NW == 13u) {
    \\    w.c = *(const device uint4*)(sg_ptr + 256u + uint(lane) * 4u);
    \\    w.d = uint4(sg_ptr[384u + uint(lane)], 0u, 0u, 0u);
    \\  } else if constexpr (NW == 14u) {
    \\    w.c = *(const device uint4*)(sg_ptr + 256u + uint(lane) * 4u);
    \\    uint2 v = *(const device uint2*)(sg_ptr + 384u + uint(lane) * 2u);
    \\    w.d = uint4(v.x, v.y, 0u, 0u);
    \\  } else {
    \\    w.c = *(const device uint4*)(sg_ptr + 256u + uint(lane) * 4u);
    \\    w.d = *(const device uint4*)(sg_ptr + 384u + uint(lane) * 4u);
    \\  }
    \\  return w;
    \\}
    \\
    \\#if SIOQ_HAS_NAX
    \\// Load up to 16 32-bit packed trellis words for one lane of one 128-element tile.
    \\inline void sioq_cpt_load_words_nax(const device uint* sg_ptr, uint nw, ushort lane, thread uint (&w)[16]) {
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
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3>
    \\inline void sioq_cpt_decode_k32_lut12(
    \\    const thread uint (&w)[16],
    \\    const device half* cpt_lut12,
    \\    uint k_blk,
    \\    half sc_h,
    \\    threadgroup half* dst32)
    \\{
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint P[4] = { P0, P1, P2, P3 };
    \\  #pragma clang loop unroll(full)
    \\  for (uint gd = 0u; gd < 8u; ++gd) {
    \\    uint base_eb = (k_blk * 8u + gd) * STEP4;
    \\    half4 vh;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += P[j];
    \\      const uint bp = TOTAL_BITS - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo > 20u) {
    \\        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      vh[j] = cpt_lut12[val & 4095u] * sc_h;
    \\    }
    \\    *(threadgroup half4*)(dst32 + gd * 4u) = vh;
    \\  }
    \\}
    \\
    \\inline void sioq_cpt_decode_k32(
    \\    const thread uint (&w)[16],
    \\    const device half* cpt_lut12,
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    uint k_blk,
    \\    half sc_h,
    \\    threadgroup half* dst32,
    \\    bool allow_lut12 = true)
    \\{
    \\  if ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12) {
    \\    switch (nw) {
    \\      case  8u: sioq_cpt_decode_k32_lut12< 8u, 2u, 2u, 2u, 2u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
    \\      case  9u: sioq_cpt_decode_k32_lut12< 9u, 2u, 2u, 2u, 3u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
    \\      case 10u: sioq_cpt_decode_k32_lut12<10u, 2u, 3u, 2u, 3u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
    \\      case 11u: sioq_cpt_decode_k32_lut12<11u, 2u, 3u, 3u, 3u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
    \\      case 12u: sioq_cpt_decode_k32_lut12<12u, 3u, 3u, 3u, 3u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
    \\      case 13u: sioq_cpt_decode_k32_lut12<13u, 3u, 3u, 3u, 4u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
    \\      case 14u: sioq_cpt_decode_k32_lut12<14u, 3u, 4u, 3u, 4u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
    \\      case 16u: sioq_cpt_decode_k32_lut12<16u, 4u, 4u, 4u, 4u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
    \\      default: break;
    \\    }
    \\  }
    \\  uchar pat[4];
    \\  sioq_rate_pat(nw, pat);
    \\  const uint total_bits = nw * 32u;
    \\  const uint step4 = uint(pat[0]) + uint(pat[1]) + uint(pat[2]) + uint(pat[3]);
    \\  const uint s_mask = (1u << s_bits) - 1u;
    \\  const uint shift_up = 16u - s_bits;
    \\  const bool use_lut12 = ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12);
    \\  const bool is_cpt = (cb == 1u);
    \\  const bool is_fp8 = (cb == 2u);
    \\  for (uint gd = 0u; gd < 8u; ++gd) {
    \\    uint base_eb = (k_blk * 8u + gd) * step4;
    \\    half4 vh;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += uint(pat[j]);
    \\      const uint bp = total_bits - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + s_bits > 32u) {
    \\        const uint wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      half wh;
    \\      if (use_lut12) wh = cpt_lut12[val & 4095u];
    \\      else {
    \\        ushort st16 = ushort((val & s_mask) << shift_up);
    \\        wh = is_fp8 ? sioq_cpt_fp8(st16) : half(is_cpt ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
    \\      }
    \\      vh[j] = wh * sc_h;
    \\    }
    \\    *(threadgroup half4*)(dst32 + gd * 4u) = vh;
    \\  }
    \\}
    \\
    \\// Metal 4.1 NAX matmul2d (BM=32, BN=128 via 2x64, BK=32, 4 simdgroups = 128 threads, 16.6 KB TG RAM).
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pop25_up_nax(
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
    \\    device bfloat*           hot_act   [[buffer(16)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  using namespace mpp::tensor_ops;
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count < 8u || table[eid].w1p != nullptr) return;
    \\  const bool w2_hot = (table[eid].w2p != nullptr);
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  uint nw1, nw3;
    \\  const device uint* w1_e; const device uint* w3_e;
    \\  const device half* s1_base; const device half* s3_base;
    \\  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
    \\  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
    \\  const ulong sg_words_1 = ulong(nw1) * 32ul;
    \\  const ulong sg_words_3 = ulong(nw3) * 32ul;
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  const uint sg_row = tr * 4u + uint(sg);
    \\  const uint r_out0 = tr * 128u;
    \\  const uint out_r_lane = r_out0 + tid;
    \\  const uint x_r = tid >> 2u;
    \\  const uint x_c0 = (tid & 3u) * 32u;
    \\
    \\  struct UpNaxLoopTg { half x[32][128]; half w[128][32]; };
    \\  union UpNaxTg      { UpNaxLoopTg lp; float ep[32][128]; };
    \\  threadgroup UpNaxTg tg;
    \\  threadgroup uint  tg_rows[32];
    \\  threadgroup float tg_wts[32];
    \\
    \\  constexpr auto d_mul = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto d_mac = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    \\  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
    \\  using TgHalf2D = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 32u) {
    \\    const uint rn = min(32u, count - r0);
    \\    if (tid < rn) {
    \\      const uint p = pairs[first + r0 + tid];
    \\      tg_rows[tid] = p / a.topk;
    \\      tg_wts[tid] = wts[p];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    auto acc_g0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\    auto acc_g1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\    auto acc_u0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\    auto acc_u1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\
    \\    for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\      // Stage X[32][128] once for both W1 and W3 (32 elements per thread).
    \\      if (x_r < rn) {
    \\        const ulong x_off = ulong(tg_rows[x_r]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(x_c0);
    \\        if (a.x_is_bf16 != 0u) {
    \\          const device bfloat* X_bf16 = (const device bfloat*)X_rot + x_off;
    \\          #pragma clang loop unroll(full)
    \\          for (uint j = 0u; j < 32u; j += 4u) {
    \\            *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = half4(
    \\                half(float(X_bf16[j + 0u])), half(float(X_bf16[j + 1u])),
    \\                half(float(X_bf16[j + 2u])), half(float(X_bf16[j + 3u])));
    \\          }
    \\        } else {
    \\          const device half* X_h = X_rot + x_off;
    \\          #pragma clang loop unroll(full)
    \\          for (uint j = 0u; j < 32u; j += 4u) {
    \\            *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = *(const device half4*)(X_h + j);
    \\          }
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 32u; j += 4u) {
    \\          *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = half4(0.0h);
    \\        }
    \\      }
    \\
    \\      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\      uint w1_reg[16];
    \\      sioq_cpt_load_words_nax(w1_e + sg_idx * sg_words_1, nw1, lane, w1_reg);
    \\      const half sc1_h = half(sioq_trellis_scale(s1_base, out_r_lane, a.inter, tr, tc, tc_cnt, a.scale_mode_w1));
    \\
    \\      TgHalf2D tx_full(&tg.lp.x[0][0], dextents<int32_t, 2>(128, 32));
    \\      TgHalf2D tw0(&tg.lp.w[0][0], dextents<int32_t, 2>(32, 64));
    \\      TgHalf2D tw1(&tg.lp.w[64][0], dextents<int32_t, 2>(32, 64));
    \\
    \\      #pragma clang loop unroll(full)
    \\      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
    \\        sioq_cpt_decode_k32(w1_reg, cpt_lut12, nw1, a.state_bits, a.cb_w1, k_blk, sc1_h, &tg.lp.w[tid][0]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        auto tx = tx_full.slice<32, 32>(int(k_blk * 32u), 0);
    \\        if (tc == 0u && k_blk == 0u) {
    \\          op_mul.run(tx, tw0, acc_g0);
    \\          op_mul.run(tx, tw1, acc_g1);
    \\        } else {
    \\          op_mac.run(tx, tw0, acc_g0);
    \\          op_mac.run(tx, tw1, acc_g1);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\
    \\      uint w3_reg[16];
    \\      sioq_cpt_load_words_nax(w3_e + sg_idx * sg_words_3, nw3, lane, w3_reg);
    \\      const half sc3_h = half(sioq_trellis_scale(s3_base, out_r_lane, a.inter, tr, tc, tc_cnt, a.scale_mode_w3));
    \\
    \\      const bool allow_lut_w3 = (a.cb_w3 == a.cb_w1) || (a.cb_w1 != 1u && a.cb_w1 != 2u);
    \\      #pragma clang loop unroll(full)
    \\      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
    \\        sioq_cpt_decode_k32(w3_reg, cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, k_blk, sc3_h, &tg.lp.w[tid][0], allow_lut_w3);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        auto tx = tx_full.slice<32, 32>(int(k_blk * 32u), 0);
    \\        if (tc == 0u && k_blk == 0u) {
    \\          op_mul.run(tx, tw0, acc_u0);
    \\          op_mul.run(tx, tw1, acc_u1);
    \\        } else {
    \\          op_mac.run(tx, tw0, acc_u0);
    \\          op_mac.run(tx, tw1, acc_u1);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\    }
    \\
    \\    if (a.rot_l_w1 == 0u && a.rot_l_w3 == 0u && a.rot_r_w2 == 0u) {
    \\      // CurveTQ ROT_NONE fast-path: register-direct SwiGLU -> act_rot (zero TG epilogue!).
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 16; ++i) {
    \\        auto idx = acc_g0.get_multidimensional_index(i);
    \\        const uint r = uint(idx[1]), c = uint(idx[0]);
    \\        if (r < rn) {
    \\          const float wt = tg_wts[r];
    \\          const float z0 = ds_swiglu_weighted(acc_g0[i], acc_u0[i], a.limit, wt);
    \\          const float z1 = ds_swiglu_weighted(acc_g1[i], acc_u1[i], a.limit, wt);
    \\          if (w2_hot) {
    \\            device bfloat* hdst = hot_act + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\            hdst[c] = bfloat(z0);
    \\            hdst[c + 64u] = bfloat(z1);
    \\          } else {
    \\            device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\            dst[c] = half(z0);
    \\            dst[c + 64u] = half(z1);
    \\          }
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    } else {
    \\      // Rotated (ROT_H128) exact FP32 epilogue using 16 KB tg.ep[32][128].
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 16; ++i) {
    \\        auto idx = acc_g0.get_multidimensional_index(i);
    \\        tg.ep[uint(idx[1])][uint(idx[0])] = acc_g0[i];
    \\        tg.ep[uint(idx[1])][uint(idx[0]) + 64u] = acc_g1[i];
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      float4 gv_arr[8];
    \\      #pragma clang loop unroll(full)
    \\      for (uint k = 0u; k < 8u; ++k) {
    \\        const uint r = k * 4u + uint(sg);
    \\        if (r < rn) {
    \\          float4 gv = float4(tg.ep[r][lane + 0u], tg.ep[r][lane + 32u], tg.ep[r][lane + 64u], tg.ep[r][lane + 96u]);
    \\          if (a.rot_l_w1 != 0u) {
    \\            fwht128_simd4(gv, lane);
    \\            gv.x *= signs_l1[r_out0 + lane +  0u];
    \\            gv.y *= signs_l1[r_out0 + lane + 32u];
    \\            gv.z *= signs_l1[r_out0 + lane + 64u];
    \\            gv.w *= signs_l1[r_out0 + lane + 96u];
    \\          }
    \\          gv_arr[k] = gv;
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 16; ++i) {
    \\        auto idx = acc_u0.get_multidimensional_index(i);
    \\        tg.ep[uint(idx[1])][uint(idx[0])] = acc_u0[i];
    \\        tg.ep[uint(idx[1])][uint(idx[0]) + 64u] = acc_u1[i];
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      #pragma clang loop unroll(full)
    \\      for (uint k = 0u; k < 8u; ++k) {
    \\        const uint r = k * 4u + uint(sg);
    \\        if (r < rn) {
    \\          const float wt = tg_wts[r];
    \\          float4 uv = float4(tg.ep[r][lane + 0u], tg.ep[r][lane + 32u], tg.ep[r][lane + 64u], tg.ep[r][lane + 96u]);
    \\          if (a.rot_l_w3 != 0u) {
    \\            fwht128_simd4(uv, lane);
    \\            uv.x *= signs_l3[r_out0 + lane +  0u];
    \\            uv.y *= signs_l3[r_out0 + lane + 32u];
    \\            uv.z *= signs_l3[r_out0 + lane + 64u];
    \\            uv.w *= signs_l3[r_out0 + lane + 96u];
    \\          }
    \\          const float4 gv = gv_arr[k];
    \\          float4 z = float4(
    \\              ds_swiglu_weighted(gv.x, uv.x, a.limit, wt),
    \\              ds_swiglu_weighted(gv.y, uv.y, a.limit, wt),
    \\              ds_swiglu_weighted(gv.z, uv.z, a.limit, wt),
    \\              ds_swiglu_weighted(gv.w, uv.w, a.limit, wt));
    \\          if (w2_hot) {
    \\            device bfloat* hdst = hot_act + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\            hdst[lane +  0u] = bfloat(z.x);
    \\            hdst[lane + 32u] = bfloat(z.y);
    \\            hdst[lane + 64u] = bfloat(z.z);
    \\            hdst[lane + 96u] = bfloat(z.w);
    \\          } else {
    \\            if (a.rot_r_w2 != 0u) {
    \\              z.x *= signs_r2[r_out0 + lane +  0u];
    \\              z.y *= signs_r2[r_out0 + lane + 32u];
    \\              z.z *= signs_r2[r_out0 + lane + 64u];
    \\              z.w *= signs_r2[r_out0 + lane + 96u];
    \\              fwht128_simd4(z, lane);
    \\            }
    \\            device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\            dst[lane +  0u] = half(z.x);
    \\            dst[lane + 32u] = half(z.y);
    \\            dst[lane + 64u] = half(z.z);
    \\            dst[lane + 96u] = half(z.w);
    \\          }
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\}
    \\
    \\// Metal 4.1 NAX matmul2d down projection (BM=32, BN=128 via 2x64, BK=32, 4 simdgroups = 128 threads, 16.4 KB TG RAM).
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pop25_down_nax(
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
    \\    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  using namespace mpp::tensor_ops;
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count < 8u || table[eid].w2p != nullptr) return;
    \\
    \\  const uint tr = gid.x;
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  uint nw;
    \\  const device uint* w2_e;
    \\  const device half* s2_base;
    \\  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  const uint sg_row = tr * 4u + uint(sg);
    \\  const uint r_out0 = tr * 128u;
    \\  const uint out_r_lane = r_out0 + tid;
    \\  const uint x_r = tid >> 2u;
    \\  const uint x_c0 = (tid & 3u) * 32u;
    \\
    \\  struct DnNaxLoopTg { half x[32][128]; half w[128][32]; };
    \\  union DnNaxTg      { DnNaxLoopTg lp; float ep[32][128]; };
    \\  threadgroup DnNaxTg tg;
    \\
    \\  constexpr auto d_mul = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto d_mac = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    \\  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
    \\  using TgHalf2D = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 32u) {
    \\    const uint rn = min(32u, count - r0);
    \\    auto acc0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\    auto acc1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\
    \\    for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\      if (x_r < rn) {
    \\        const device half* src = act_rot + ulong(first + r0 + x_r) * ulong(a.inter) + ulong(tc) * 128ul + ulong(x_c0);
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 32u; j += 4u) {
    \\          *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = *(const device half4*)(src + j);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 32u; j += 4u) {
    \\          *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = half4(0.0h);
    \\        }
    \\      }
    \\
    \\      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\      uint w_reg[16];
    \\      sioq_cpt_load_words_nax(w2_e + sg_idx * sg_words, nw, lane, w_reg);
    \\      const half sc2_h = half(sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr, tc, tc_cnt, a.scale_mode));
    \\
    \\      TgHalf2D tx_full(&tg.lp.x[0][0], dextents<int32_t, 2>(128, 32));
    \\      TgHalf2D tw0(&tg.lp.w[0][0], dextents<int32_t, 2>(32, 64));
    \\      TgHalf2D tw1(&tg.lp.w[64][0], dextents<int32_t, 2>(32, 64));
    \\
    \\      #pragma clang loop unroll(full)
    \\      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
    \\        sioq_cpt_decode_k32(w_reg, cpt_lut12, nw, a.state_bits, a.cb, k_blk, sc2_h, &tg.lp.w[tid][0]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        auto tx = tx_full.slice<32, 32>(int(k_blk * 32u), 0);
    \\        if (tc == 0u && k_blk == 0u) {
    \\          op_mul.run(tx, tw0, acc0);
    \\          op_mul.run(tx, tw1, acc1);
    \\        } else {
    \\          op_mac.run(tx, tw0, acc0);
    \\          op_mac.run(tx, tw1, acc1);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\    }
    \\
    \\    if (a.rot_l == 0u) {
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 16; ++i) {
    \\        auto idx = acc0.get_multidimensional_index(i);
    \\        const uint r = uint(idx[1]), c = uint(idx[0]);
    \\        if (r < rn) {
    \\          device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
    \\          dst[c] = bfloat(acc0[i]);
    \\          dst[c + 64u] = bfloat(acc1[i]);
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 16; ++i) {
    \\        auto idx = acc0.get_multidimensional_index(i);
    \\        tg.ep[uint(idx[1])][uint(idx[0])] = acc0[i];
    \\        tg.ep[uint(idx[1])][uint(idx[0]) + 64u] = acc1[i];
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      #pragma clang loop unroll(full)
    \\      for (uint k = 0u; k < 8u; ++k) {
    \\        const uint r = k * 4u + uint(sg);
    \\        if (r < rn) {
    \\          float4 v = float4(tg.ep[r][lane + 0u], tg.ep[r][lane + 32u], tg.ep[r][lane + 64u], tg.ep[r][lane + 96u]);
    \\          fwht128_simd4(v, lane);
    \\          v.x *= signs_l2[r_out0 + lane +  0u];
    \\          v.y *= signs_l2[r_out0 + lane + 32u];
    \\          v.z *= signs_l2[r_out0 + lane + 64u];
    \\          v.w *= signs_l2[r_out0 + lane + 96u];
    \\          device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
    \\          dst[lane +  0u] = bfloat(v.x);
    \\          dst[lane + 32u] = bfloat(v.y);
    \\          dst[lane + 64u] = bfloat(v.z);
    \\          dst[lane + 96u] = bfloat(v.w);
    \\        }
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\}
    \\// High-occupancy Metal 4.1 NAX CurveTQ ROT_NONE up+gate+SwiGLU:
    \\// BM=32, BN=128 (2x64), BK=32, 128 threads (1 thread/row, zero duplicate weight/X loads!), ONLY 10.25 KB TG RAM -> 3 TGs/core!
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pop25_up_nax64(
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
    \\    device bfloat*           hot_act   [[buffer(16)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  using namespace mpp::tensor_ops;
    \\  (void)signs_l1; (void)signs_l3; (void)signs_r2;
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count < 8u || table[eid].w1p != nullptr) return;
    \\  const bool w2_hot = (table[eid].w2p != nullptr);
    \\
    \\  const uint tr = gid.x; // 128-row block (grid.x = inter / 128)
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  uint nw1, nw3;
    \\  const device uint* w1_e; const device uint* w3_e;
    \\  const device half* s1_base; const device half* s3_base;
    \\  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
    \\  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
    \\  const ulong sg_words_1 = ulong(nw1) * 32ul;
    \\  const ulong sg_words_3 = ulong(nw3) * 32ul;
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  const uint sg_row = tr * 4u + uint(sg);
    \\  const uint r_out0 = tr * 128u;
    \\  const uint out_r_lane = r_out0 + tid;
    \\  const uint x_r = tid >> 2u;          // 0..31
    \\  const uint x_c0 = (tid & 3u) * 8u;   // 0, 8, 16, 24 (8 elements per thread for BK=32)
    \\
    \\  threadgroup half  tg_x[32][32];  //  2,048 B
    \\  threadgroup half  tg_w[128][32]; //  8,192 B
    \\  threadgroup uint  tg_rows[32];   //    128 B
    \\  threadgroup float tg_wts[32];    //    128 B -> TOTAL 10,496 B (10.25 KB -> 3 TGs/core!)
    \\
    \\  constexpr auto d_mul = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto d_mac = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    \\  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
    \\  using TgHalf2D = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 32u) {
    \\    const uint rn = min(32u, count - r0);
    \\    if (tid < rn) {
    \\      const uint p = pairs[first + r0 + tid];
    \\      tg_rows[tid] = p / a.topk;
    \\      tg_wts[tid] = wts[p];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    auto acc_g0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\    auto acc_g1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\    auto acc_u0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\    auto acc_u1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\
    \\    TgHalf2D tx(&tg_x[0][0], dextents<int32_t, 2>(32, 32));
    \\    TgHalf2D tw0(&tg_w[0][0], dextents<int32_t, 2>(32, 64));
    \\    TgHalf2D tw1(&tg_w[64][0], dextents<int32_t, 2>(32, 64));
    \\
    \\    for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\      uint w1_reg[16], w3_reg[16];
    \\      sioq_cpt_load_words_nax(w1_e + sg_idx * sg_words_1, nw1, lane, w1_reg);
    \\      sioq_cpt_load_words_nax(w3_e + sg_idx * sg_words_3, nw3, lane, w3_reg);
    \\      const half sc1_h = half(sioq_trellis_scale(s1_base, out_r_lane, a.inter, tr, tc, tc_cnt, a.scale_mode_w1));
    \\      const half sc3_h = half(sioq_trellis_scale(s3_base, out_r_lane, a.inter, tr, tc, tc_cnt, a.scale_mode_w3));
    \\
    \\      #pragma clang loop unroll(full)
    \\      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
    \\        // Stage X[32][32] ONCE for both W1 and W3 (8 elements/thread = 2 half4!).
    \\        if (x_r < rn) {
    \\          const ulong x_off = ulong(tg_rows[x_r]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(k_blk * 32u + x_c0);
    \\          if (a.x_is_bf16 != 0u) {
    \\            const device bfloat* X_bf16 = (const device bfloat*)X_rot + x_off;
    \\            *(threadgroup half4*)(&tg_x[x_r][x_c0 + 0u]) = half4(half(float(X_bf16[0])), half(float(X_bf16[1])), half(float(X_bf16[2])), half(float(X_bf16[3])));
    \\            *(threadgroup half4*)(&tg_x[x_r][x_c0 + 4u]) = half4(half(float(X_bf16[4])), half(float(X_bf16[5])), half(float(X_bf16[6])), half(float(X_bf16[7])));
    \\          } else {
    \\            const device half* X_h = X_rot + x_off;
    \\            *(threadgroup half4*)(&tg_x[x_r][x_c0 + 0u]) = *(const device half4*)(X_h + 0u);
    \\            *(threadgroup half4*)(&tg_x[x_r][x_c0 + 4u]) = *(const device half4*)(X_h + 4u);
    \\          }
    \\        } else {
    \\          *(threadgroup half4*)(&tg_x[x_r][x_c0 + 0u]) = half4(0.0h);
    \\          *(threadgroup half4*)(&tg_x[x_r][x_c0 + 4u]) = half4(0.0h);
    \\        }
    \\        sioq_cpt_decode_k32(w1_reg, cpt_lut12, nw1, a.state_bits, a.cb_w1, k_blk, sc1_h, &tg_w[tid][0]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (tc == 0u && k_blk == 0u) {
    \\          op_mul.run(tx, tw0, acc_g0);
    \\          op_mul.run(tx, tw1, acc_g1);
    \\        } else {
    \\          op_mac.run(tx, tw0, acc_g0);
    \\          op_mac.run(tx, tw1, acc_g1);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const bool allow_lut_w3 = (a.cb_w3 == a.cb_w1) || (a.cb_w1 != 1u && a.cb_w1 != 2u);
    \\        sioq_cpt_decode_k32(w3_reg, cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, k_blk, sc3_h, &tg_w[tid][0], allow_lut_w3);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (tc == 0u && k_blk == 0u) {
    \\          op_mul.run(tx, tw0, acc_u0);
    \\          op_mul.run(tx, tw1, acc_u1);
    \\        } else {
    \\          op_mac.run(tx, tw0, acc_u0);
    \\          op_mac.run(tx, tw1, acc_u1);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 16; ++i) {
    \\      auto idx = acc_g0.get_multidimensional_index(i);
    \\      const uint r = uint(idx[1]), c = uint(idx[0]);
    \\      if (r < rn) {
    \\        const float wt = tg_wts[r];
    \\        const float z0 = ds_swiglu_weighted(acc_g0[i], acc_u0[i], a.limit, wt);
    \\        const float z1 = ds_swiglu_weighted(acc_g1[i], acc_u1[i], a.limit, wt);
    \\        if (w2_hot) {
    \\          device bfloat* hdst = hot_act + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\          hdst[c] = bfloat(z0);
    \\          hdst[c + 64u] = bfloat(z1);
    \\        } else {
    \\          device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
    \\          dst[c] = half(z0);
    \\          dst[c + 64u] = half(z1);
    \\        }
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// High-occupancy Metal 4.1 NAX CurveTQ ROT_NONE down projection:
    \\// BM=64, BN=128 (2x64), BK=32, 128 threads (1 thread/row, 1 pass for count<=64!), ONLY 12.0 KB TG RAM -> 2 TGs/core!
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pop25_down_nax64(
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
    \\    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  using namespace mpp::tensor_ops;
    \\  (void)signs_l2;
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count < 8u || table[eid].w2p != nullptr) return;
    \\
    \\  const uint tr = gid.x; // 128-row block (grid.x = hidden / 128)
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  uint nw;
    \\  const device uint* w2_e;
    \\  const device half* s2_base;
    \\  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  const uint sg_row = tr * 4u + uint(sg);
    \\  const uint r_out0 = tr * 128u;
    \\  const uint out_r_lane = r_out0 + tid;
    \\  const uint x_r = tid >> 1u;          // 0..63
    \\  const uint x_c0 = (tid & 1u) * 16u;  // 0 or 16 (16 elements per thread for BM=64, BK=32)
    \\
    \\  threadgroup half tg_x[64][32];  //  4,096 B
    \\  threadgroup half tg_w[128][32]; //  8,192 B -> TOTAL 12,288 B (12.0 KB -> 2 TGs/core!)
    \\
    \\  constexpr auto d_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto d_mac = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    \\  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
    \\  using TgHalf2D = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    \\
    \\  TgHalf2D tx(&tg_x[0][0], dextents<int32_t, 2>(32, 64));
    \\  TgHalf2D tw0(&tg_w[0][0], dextents<int32_t, 2>(32, 64));
    \\  TgHalf2D tw1(&tg_w[64][0], dextents<int32_t, 2>(32, 64));
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 64u) {
    \\    const uint rn = min(64u, count - r0);
    \\    auto acc0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\    auto acc1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    \\
    \\    for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\      uint w_reg[16];
    \\      sioq_cpt_load_words_nax(w2_e + sg_idx * sg_words, nw, lane, w_reg);
    \\      const half sc2_h = half(sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr, tc, tc_cnt, a.scale_mode));
    \\
    \\      #pragma clang loop unroll(full)
    \\      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
    \\        if (x_r < rn) {
    \\          const device half* src = act_rot + ulong(first + r0 + x_r) * ulong(a.inter) + ulong(tc) * 128ul + ulong(k_blk * 32u + x_c0);
    \\          #pragma clang loop unroll(full)
    \\          for (uint j = 0u; j < 16u; j += 4u) {
    \\            *(threadgroup half4*)(&tg_x[x_r][x_c0 + j]) = *(const device half4*)(src + j);
    \\          }
    \\        } else {
    \\          #pragma clang loop unroll(full)
    \\          for (uint j = 0u; j < 16u; j += 4u) {
    \\            *(threadgroup half4*)(&tg_x[x_r][x_c0 + j]) = half4(0.0h);
    \\          }
    \\        }
    \\        sioq_cpt_decode_k32(w_reg, cpt_lut12, nw, a.state_bits, a.cb, k_blk, sc2_h, &tg_w[tid][0]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (tc == 0u && k_blk == 0u) {
    \\          op_mul.run(tx, tw0, acc0);
    \\          op_mul.run(tx, tw1, acc1);
    \\        } else {
    \\          op_mac.run(tx, tw0, acc0);
    \\          op_mac.run(tx, tw1, acc1);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 32; ++i) {
    \\      auto idx = acc0.get_multidimensional_index(i);
    \\      const uint r = uint(idx[1]), c = uint(idx[0]);
    \\      if (r < rn) {
    \\        device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
    \\        dst[c] = bfloat(acc0[i]);
    \\        dst[c + 64u] = bfloat(acc1[i]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Unpack 64 int8 weights (half of 128-element tile: k_half=0 -> cols 0..63, k_half=1 -> cols 64..127)
    \\// directly from 4 KB TG-SRAM tg_lut into dst64 (2x faster unpack, 0 device LUT misses, 0 float multiplies!).
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3>
    \\inline void sioq_cpt_decode_k64_i8_fast(
    \\    const device uint* sg_ptr,
    \\    const threadgroup char* tg_lut,
    \\    ushort lane,
    \\    uint k_half,
    \\    threadgroup int8_t* dst64)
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
    \\  if ((NW & 1u) != 0u) w[NW - 1u] = sg_ptr[off + uint(lane)];
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint P[4] = { P0, P1, P2, P3 };
    \\  const uint g0 = k_half * 16u;
    \\  threadgroup char4* dst4 = (threadgroup char4*)dst64;
    \\  #pragma clang loop unroll(full)
    \\  for (uint gd = 0u; gd < 16u; ++gd) {
    \\    uint base_eb = (g0 + gd) * STEP4;
    \\    char4 q4;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += P[j];
    \\      const uint bp = TOTAL_BITS - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo > 20u) {
    \\        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      q4[j] = tg_lut[val & 4095u];
    \\    }
    \\    dst4[gd] = q4;
    \\  }
    \\}
    \\
    \\inline void sioq_cpt_decode_k64_i8(
    \\    const device uint* sg_ptr,
    \\    const threadgroup char* tg_lut,
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    ushort lane,
    \\    uint k_half,
    \\    threadgroup int8_t* dst64)
    \\{
    \\  if (cb == 1u && s_bits == 12u) {
    \\    switch (nw) {
    \\      case  8u: sioq_cpt_decode_k64_i8_fast< 8u, 2u, 2u, 2u, 2u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
    \\      case  9u: sioq_cpt_decode_k64_i8_fast< 9u, 2u, 2u, 2u, 3u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
    \\      case 10u: sioq_cpt_decode_k64_i8_fast<10u, 2u, 3u, 2u, 3u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
    \\      case 11u: sioq_cpt_decode_k64_i8_fast<11u, 2u, 3u, 3u, 3u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
    \\      case 12u: sioq_cpt_decode_k64_i8_fast<12u, 3u, 3u, 3u, 3u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
    \\      case 13u: sioq_cpt_decode_k64_i8_fast<13u, 3u, 3u, 3u, 4u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
    \\      case 14u: sioq_cpt_decode_k64_i8_fast<14u, 3u, 4u, 3u, 4u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
    \\      case 16u: sioq_cpt_decode_k64_i8_fast<16u, 4u, 4u, 4u, 4u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
    \\      default: break;
    \\    }
    \\  }
    \\  uint w[16];
    \\  sioq_cpt_load_words_nax(sg_ptr, nw, lane, w);
    \\  uchar pat[4];
    \\  sioq_rate_pat(nw, pat);
    \\  const uint total_bits = nw * 32u;
    \\  const uint step4 = uint(pat[0]) + uint(pat[1]) + uint(pat[2]) + uint(pat[3]);
    \\  const uint s_mask = (1u << s_bits) - 1u;
    \\  const uint shift_up = 16u - s_bits;
    \\  const bool use_lut12 = (cb == 1u && s_bits == 12u);
    \\  const bool is_cpt = (cb == 1u);
    \\  const uint g0 = k_half * 16u;
    \\  threadgroup char4* dst4 = (threadgroup char4*)dst64;
    \\  for (uint gd = 0u; gd < 16u; ++gd) {
    \\    uint base_eb = (g0 + gd) * step4;
    \\    char4 q4;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += uint(pat[j]);
    \\      const uint bp = total_bits - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + s_bits > 32u) {
    \\        const uint wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      if (use_lut12) q4[j] = tg_lut[val & 4095u];
    \\      else {
    \\        ushort st16 = ushort((val & s_mask) << shift_up);
    \\        q4[j] = is_cpt ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
    \\      }
    \\    }
    \\    dst4[gd] = q4;
    \\  }
    \\}
    \\
    \\// Tile-parallel Metal 4.1 NAX BM=64, BN=64, BK=128 INT8xINT8->INT32 CurveTQ ROT_NONE up+gate+SwiGLU:
    \\// Parallel 64-row tiles via tf_dsv41_cpt_tiles (eliminates 1-TG-per-expert serialization!), 2x unpack (2 threads/row), 4 KB TG-SRAM LUT, 21.0 KB TG total!
    \\// Grid: (inter/64, max_tiles, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_up_nax128_i8(
    \\    const device uint*       W1          [[buffer(0)]],
    \\    const device half*       S1          [[buffer(1)]],
    \\    const device uint*       W3          [[buffer(2)]],
    \\    const device half*       S3          [[buffer(3)]],
    \\    const device half*       X_rot       [[buffer(4)]],
    \\    const device uint4*      tiles       [[buffer(5)]],
    \\    const device uint*       pairs       [[buffer(6)]],
    \\    const device float*      wts         [[buffer(7)]],
    \\    device half*             act_rot     [[buffer(8)]],
    \\    constant UpArgs&         a           [[buffer(9)]],
    \\    const device char*       cpt_lut12_i8[[buffer(10)]],
    \\    const device ExpertPtrs* table       [[buffer(11)]],
    \\    device bfloat*           hot_act     [[buffer(12)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(13)]],
    \\    uint2                    gid         [[threadgroup_position_in_grid]],
    \\    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane        [[thread_index_in_simdgroup]])
    \\{
    \\  using namespace mpp::tensor_ops;
    \\  if (gid.y >= tiles[0].x) return;
    \\  const uint4 tile    = tiles[1u + gid.y];
    \\  const uint eid      = tile.x;
    \\  const uint first_r0 = tile.y;
    \\  const uint rn       = tile.z;
    \\  const bool w2_hot   = (table[eid].w2p != nullptr);
    \\
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  threadgroup char   tg_lut[4096];     //  4,096 B
    \\  threadgroup int8_t tg_a[64 * 128];   //  8,192 B
    \\  threadgroup int8_t tg_w[64 * 128];   //  8,192 B
    \\  threadgroup float  tg_as[64];        //    256 B
    \\  threadgroup float  tg_ws[64];        //    256 B
    \\  threadgroup uint   tg_rows[64];      //    256 B
    \\  threadgroup float  tg_wts[64];       //    256 B -> 21,504 B (21.0 KB!)
    \\
    \\  const device uint4* lut_src = (const device uint4*)cpt_lut12_i8;
    \\  threadgroup uint4*  lut_dst = (threadgroup uint4*)tg_lut;
    \\  lut_dst[tid * 2u + 0u] = lut_src[tid * 2u + 0u];
    \\  lut_dst[tid * 2u + 1u] = lut_src[tid * 2u + 1u];
    \\  if (tid < rn) {
    \\    const uint p = pairs[first_r0 + tid];
    \\    tg_rows[tid] = p / a.topk;
    \\    tg_wts[tid] = wts[p];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  const uint tr64 = gid.x;
    \\  const uint tr128 = tr64 >> 1u;
    \\  const uint r_out0 = tr64 * 64u;
    \\  const uint half_sg = uint(sg) & 1u;
    \\  const uint k_half  = uint(sg) >> 1u;
    \\  const uint sg_row  = tr64 * 2u + half_sg;
    \\  const uint loc_row = half_sg * 32u + uint(lane);
    \\  const uint out_r_lane = r_out0 + loc_row;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  uint nw1, nw3;
    \\  const device uint* w1_e; const device uint* w3_e;
    \\  const device half* s1_base; const device half* s3_base;
    \\  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
    \\  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
    \\  const ulong sg_words_1 = ulong(nw1) * 32ul;
    \\  const ulong sg_words_3 = ulong(nw3) * 32ul;
    \\
    \\  constexpr auto shape_mul = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<shape_mul, execution_simdgroups<4>> op_mul;
    \\  using TgI8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    \\  TgI8 a_ten(tg_a, dextents<int32_t, 2>(128, 64));
    \\  TgI8 b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    \\  auto blk_acc = op_mul.template get_destination_cooperative_tensor<TgI8, TgI8, int32_t>();
    \\  const uint cap = blk_acc.get_capacity();
    \\  ushort cc_loc[32], rr_loc[32];
    \\  #pragma clang loop unroll(full)
    \\  for (uint e = 0u; e < 32u; ++e) {
    \\    if (e < cap) {
    \\      const auto idx = blk_acc.get_multidimensional_index(e);
    \\      cc_loc[e] = ushort(idx[0]);
    \\      rr_loc[e] = ushort(idx[1]);
    \\    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
    \\  }
    \\
    \\  float f_acc_g[32], f_acc_u[32];
    \\  #pragma clang loop unroll(full)
    \\  for (uint e = 0u; e < 32u; ++e) { f_acc_g[e] = 0.0f; f_acc_u[e] = 0.0f; }
    \\
    \\  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\    for (uint m = uint(sg); m < 64u; m += 4u) {
    \\      threadgroup char4* dst4 = (threadgroup char4*)(tg_a + m * 128u);
    \\      if (m < rn) {
    \\        const ulong x_off = ulong(tg_rows[m]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(lane) * 4ul;
    \\        float4 v;
    \\        if (a.x_is_bf16 != 0u) {
    \\          const device bfloat* xb = (const device bfloat*)X_rot + x_off;
    \\          v = float4(float(xb[0]), float(xb[1]), float(xb[2]), float(xb[3]));
    \\        } else {
    \\          const half4 h4 = *(const device half4*)(X_rot + x_off);
    \\          v = float4(h4);
    \\        }
    \\        const float lmax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    \\        const float amax = simd_max(lmax);
    \\        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\        if (lane == 0u) tg_as[m] = sc;
    \\        dst4[lane] = char4(int8_t(clamp(rint(v.x * inv), -127.0f, 127.0f)),
    \\                           int8_t(clamp(rint(v.y * inv), -127.0f, 127.0f)),
    \\                           int8_t(clamp(rint(v.z * inv), -127.0f, 127.0f)),
    \\                           int8_t(clamp(rint(v.w * inv), -127.0f, 127.0f)));
    \\      } else {
    \\        if (lane == 0u) tg_as[m] = 0.0f;
    \\        dst4[lane] = char4(0);
    \\      }
    \\    }
    \\
    \\    const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\    sioq_cpt_decode_k64_i8(w1_e + sg_idx * sg_words_1, tg_lut, nw1, a.state_bits, a.cb_w1, lane, k_half, tg_w + loc_row * 128u + k_half * 64u);
    \\    if (k_half == 0u) tg_ws[loc_row] = sioq_trellis_scale(s1_base, out_r_lane, a.inter, tr128, tc, tc_cnt, a.scale_mode_w1);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    op_mul.run(a_ten, b_ten, blk_acc);
    \\    #pragma clang loop unroll(full)
    \\    for (uint e = 0u; e < 32u; ++e) {
    \\      if (e < cap) f_acc_g[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], tg_ws[cc_loc[e]], f_acc_g[e]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    sioq_cpt_decode_k64_i8(w3_e + sg_idx * sg_words_3, tg_lut, nw3, a.state_bits_w3, a.cb_w3, lane, k_half, tg_w + loc_row * 128u + k_half * 64u);
    \\    if (k_half == 0u) tg_ws[loc_row] = sioq_trellis_scale(s3_base, out_r_lane, a.inter, tr128, tc, tc_cnt, a.scale_mode_w3);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    op_mul.run(a_ten, b_ten, blk_acc);
    \\    #pragma clang loop unroll(full)
    \\    for (uint e = 0u; e < 32u; ++e) {
    \\      if (e < cap) f_acc_u[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], tg_ws[cc_loc[e]], f_acc_u[e]);
    \\    }
    \\    if (tc + 1u < tc_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  #pragma clang loop unroll(full)
    \\  for (uint e = 0u; e < 32u; ++e) {
    \\    if (e < cap) {
    \\      const uint r = uint(rr_loc[e]);
    \\      if (r < rn) {
    \\        const float z = ds_swiglu_weighted(f_acc_g[e], f_acc_u[e], a.limit, tg_wts[r]);
    \\        const ulong off_a = ulong(first_r0 + r) * ulong(a.inter) + r_out0 + uint(cc_loc[e]);
    \\        if (w2_hot) hot_act[off_a] = bfloat(z);
    \\        else        act_rot[off_a] = half(z);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\// Tile-parallel Metal 4.1 NAX BM=64, BN=64, BK=128 INT8xINT8->INT32 CurveTQ ROT_NONE down projection:
    \\// Parallel 64-row tiles via tf_dsv41_cpt_tiles (check_down=1), 20.5 KB TG SRAM, 2x unpack + 4 KB TG-SRAM LUT!
    \\// Grid: (hidden/64, max_tiles, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_down_nax128_i8(
    \\    const device uint*       W2          [[buffer(0)]],
    \\    const device half*       S2          [[buffer(1)]],
    \\    const device half*       act_rot     [[buffer(2)]],
    \\    const device uint4*      tiles       [[buffer(3)]],
    \\    device bfloat*           eout        [[buffer(4)]],
    \\    constant DownArgs&       a           [[buffer(5)]],
    \\    const device char*       cpt_lut12_i8[[buffer(6)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(7)]],
    \\    uint2                    gid         [[threadgroup_position_in_grid]],
    \\    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane        [[thread_index_in_simdgroup]])
    \\{
    \\  using namespace mpp::tensor_ops;
    \\  if (gid.y >= tiles[0].x) return;
    \\  const uint4 tile    = tiles[1u + gid.y];
    \\  const uint eid      = tile.x;
    \\  const uint first_r0 = tile.y;
    \\  const uint rn       = tile.z;
    \\
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  threadgroup char   tg_lut[4096];     //  4,096 B
    \\  threadgroup int8_t tg_a[64 * 128];   //  8,192 B
    \\  threadgroup int8_t tg_w[64 * 128];   //  8,192 B
    \\  threadgroup float  tg_as[64];        //    256 B
    \\  threadgroup float  tg_ws[64];        //    256 B -> 20,992 B (20.5 KB!)
    \\
    \\  const device uint4* lut_src = (const device uint4*)cpt_lut12_i8;
    \\  threadgroup uint4*  lut_dst = (threadgroup uint4*)tg_lut;
    \\  lut_dst[tid * 2u + 0u] = lut_src[tid * 2u + 0u];
    \\  lut_dst[tid * 2u + 1u] = lut_src[tid * 2u + 1u];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  const uint tr64 = gid.x;
    \\  const uint tr128 = tr64 >> 1u;
    \\  const uint r_out0 = tr64 * 64u;
    \\  const uint half_sg = uint(sg) & 1u;
    \\  const uint k_half  = uint(sg) >> 1u;
    \\  const uint sg_row  = tr64 * 2u + half_sg;
    \\  const uint loc_row = half_sg * 32u + uint(lane);
    \\  const uint out_r_lane = r_out0 + loc_row;
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  uint nw;
    \\  const device uint* w2_e;
    \\  const device half* s2_base;
    \\  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\
    \\  constexpr auto shape_mul = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<shape_mul, execution_simdgroups<4>> op_mul;
    \\  using TgI8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    \\  TgI8 a_ten(tg_a, dextents<int32_t, 2>(128, 64));
    \\  TgI8 b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    \\  auto blk_acc = op_mul.template get_destination_cooperative_tensor<TgI8, TgI8, int32_t>();
    \\  const uint cap = blk_acc.get_capacity();
    \\  ushort cc_loc[32], rr_loc[32];
    \\  #pragma clang loop unroll(full)
    \\  for (uint e = 0u; e < 32u; ++e) {
    \\    if (e < cap) {
    \\      const auto idx = blk_acc.get_multidimensional_index(e);
    \\      cc_loc[e] = ushort(idx[0]);
    \\      rr_loc[e] = ushort(idx[1]);
    \\    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
    \\  }
    \\
    \\  float f_acc[32];
    \\  #pragma clang loop unroll(full)
    \\  for (uint e = 0u; e < 32u; ++e) f_acc[e] = 0.0f;
    \\
    \\  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\    for (uint m = uint(sg); m < 64u; m += 4u) {
    \\      threadgroup char4* dst4 = (threadgroup char4*)(tg_a + m * 128u);
    \\      if (m < rn) {
    \\        const half4 h4 = *(const device half4*)(act_rot + ulong(first_r0 + m) * ulong(a.inter) + ulong(tc) * 128ul + ulong(lane) * 4ul);
    \\        const float4 v = float4(h4);
    \\        const float lmax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    \\        const float amax = simd_max(lmax);
    \\        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\        if (lane == 0u) tg_as[m] = sc;
    \\        dst4[lane] = char4(int8_t(clamp(rint(v.x * inv), -127.0f, 127.0f)),
    \\                           int8_t(clamp(rint(v.y * inv), -127.0f, 127.0f)),
    \\                           int8_t(clamp(rint(v.z * inv), -127.0f, 127.0f)),
    \\                           int8_t(clamp(rint(v.w * inv), -127.0f, 127.0f)));
    \\      } else {
    \\        if (lane == 0u) tg_as[m] = 0.0f;
    \\        dst4[lane] = char4(0);
    \\      }
    \\    }
    \\
    \\    const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\    sioq_cpt_decode_k64_i8(w2_e + sg_idx * sg_words, tg_lut, nw, a.state_bits, a.cb, lane, k_half, tg_w + loc_row * 128u + k_half * 64u);
    \\    if (k_half == 0u) tg_ws[loc_row] = sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr128, tc, tc_cnt, a.scale_mode);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    op_mul.run(a_ten, b_ten, blk_acc);
    \\    #pragma clang loop unroll(full)
    \\    for (uint e = 0u; e < 32u; ++e) {
    \\      if (e < cap) f_acc[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], tg_ws[cc_loc[e]], f_acc[e]);
    \\    }
    \\    if (tc + 1u < tc_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  #pragma clang loop unroll(full)
    \\  for (uint e = 0u; e < 32u; ++e) {
    \\    if (e < cap) {
    \\      const uint r = uint(rr_loc[e]);
    \\      if (r < rn) {
    \\        eout[ulong(first_r0 + r) * ulong(a.hidden) + r_out0 + uint(cc_loc[e])] = bfloat(f_acc[e]);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\// Zero-alloca tile builder for cold CurveTQ NAX kernels: emits parallel (eid, first+r0, rn) tiles of BM=64.
    \\struct CptTileArgs {
    \\  uint experts;
    \\  uint max_tiles;
    \\  uint check_down;
    \\  uint pad0;
    \\};
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_cpt_tiles(
    \\    const device uint*       slots  [[buffer(0)]],
    \\    const device uint*       nslots [[buffer(1)]],
    \\    const device ExpertPtrs* table  [[buffer(2)]],
    \\    device uint4*            tiles  [[buffer(3)]],
    \\    constant CptTileArgs&    a      [[buffer(4)]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\  if (lane != 0u) return;
    \\  const uint ns = nslots[0];
    \\  uint out_n = 0u;
    \\  for (uint i = 0u; i < ns; ++i) {
    \\    const uint eid   = slots[3u * i + 0u];
    \\    const uint first = slots[3u * i + 1u];
    \\    const uint count = slots[3u * i + 2u];
    \\    const bool is_hot = (a.check_down != 0u) ? (table[eid].w2p != nullptr) : (table[eid].w1p != nullptr);
    \\    if (eid >= a.experts || count < 8u || is_hot) continue;
    \\    for (uint r0 = 0u; r0 < count; r0 += 64u) {
    \\      if (out_n < a.max_tiles) {
    \\        tiles[1u + out_n] = uint4(eid, first + r0, min(64u, count - r0), 0u);
    \\        out_n += 1u;
    \\      }
    \\    }
    \\  }
    \\  tiles[0] = uint4(out_n, 0u, 0u, 0u);
    \\}
    \\
    \\template <uint WI>
    \\inline uint cpt_word_at(CptWords w) {
    \\  if constexpr (WI < 4u) return w.a[WI];
    \\  else if constexpr (WI < 8u) return w.b[WI - 4u];
    \\  else if constexpr (WI < 12u) return w.c[WI - 8u];
    \\  else return w.d[WI - 12u];
    \\}
    \\
    \\template <uint NW, uint END_BIT>
    \\inline uint cpt_extract12_c(CptWords w) {
    \\  constexpr uint BP = NW * 32u - END_BIT;
    \\  constexpr uint WI = BP >> 5u;
    \\  constexpr uint BO = BP & 31u;
    \\  uint val = cpt_word_at<WI>(w) >> BO;
    \\  if constexpr (BO > 20u) {
    \\    constexpr uint WI1 = (WI + 1u < NW) ? (WI + 1u) : 0u;
    \\    val |= cpt_word_at<WI1>(w) << (32u - BO);
    \\  }
    \\  return val & 4095u;
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint G_START>
    \\inline void cpt_dec16_bf(CptWords w, constant half* lut, float sc, threadgroup bfloat* dst16) {
    \\  constexpr uint S4 = P0 + P1 + P2 + P3;
    \\  #define DEC4_BF(GD) do { \
    \\    constexpr uint E0 = (G_START + (GD)) * S4 + P0; \
    \\    constexpr uint E1 = E0 + P1; \
    \\    constexpr uint E2 = E1 + P2; \
    \\    constexpr uint E3 = E2 + P3; \
    \\    *(threadgroup bfloat4*)(dst16 + (GD) * 4u) = bfloat4( \
    \\      bfloat(float(lut[cpt_extract12_c<NW, E0>(w)]) * sc), \
    \\      bfloat(float(lut[cpt_extract12_c<NW, E1>(w)]) * sc), \
    \\      bfloat(float(lut[cpt_extract12_c<NW, E2>(w)]) * sc), \
    \\      bfloat(float(lut[cpt_extract12_c<NW, E3>(w)]) * sc)); \
    \\  } while (0)
    \\  DEC4_BF(0u); DEC4_BF(1u); DEC4_BF(2u); DEC4_BF(3u);
    \\  #undef DEC4_BF
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint G_START>
    \\inline void cpt_dec16_h(CptWords w, constant half* lut, half sc_h, threadgroup half* dst16) {
    \\  constexpr uint S4 = P0 + P1 + P2 + P3;
    \\  #define DEC4_H(GD) do { \
    \\    constexpr uint E0 = (G_START + (GD)) * S4 + P0; \
    \\    constexpr uint E1 = E0 + P1; \
    \\    constexpr uint E2 = E1 + P2; \
    \\    constexpr uint E3 = E2 + P3; \
    \\    *(threadgroup half4*)(dst16 + (GD) * 4u) = half4( \
    \\      lut[cpt_extract12_c<NW, E0>(w)] * sc_h, \
    \\      lut[cpt_extract12_c<NW, E1>(w)] * sc_h, \
    \\      lut[cpt_extract12_c<NW, E2>(w)] * sc_h, \
    \\      lut[cpt_extract12_c<NW, E3>(w)] * sc_h); \
    \\  } while (0)
    \\  DEC4_H(0u); DEC4_H(1u); DEC4_H(2u); DEC4_H(3u);
    \\  #undef DEC4_H
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint KB>
    \\inline void cpt_dec16_bf_sub(CptWords w, constant half* lut, float sc, uint sub_k, threadgroup bfloat* dst16) {
    \\  if (sub_k == 0u) cpt_dec16_bf<NW, P0, P1, P2, P3, KB * 8u + 0u>(w, lut, sc, dst16);
    \\  else             cpt_dec16_bf<NW, P0, P1, P2, P3, KB * 8u + 4u>(w, lut, sc, dst16);
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint KB>
    \\inline void cpt_dec16_h_sub(CptWords w, constant half* lut, half sc_h, uint sub_k, threadgroup half* dst16) {
    \\  if (sub_k == 0u) cpt_dec16_h<NW, P0, P1, P2, P3, KB * 8u + 0u>(w, lut, sc_h, dst16);
    \\  else             cpt_dec16_h<NW, P0, P1, P2, P3, KB * 8u + 4u>(w, lut, sc_h, dst16);
    \\}
    \\
    \\template <uint KB>
    \\inline void cpt_dec16_bf_rt(CptWords w, uint nw, constant half* lut, float sc, uint sub_k, threadgroup bfloat* dst16) {
    \\  switch (nw) {
    \\    case  8u: cpt_dec16_bf_sub< 8u, 2u, 2u, 2u, 2u, KB>(w, lut, sc, sub_k, dst16); return;
    \\    case  9u: cpt_dec16_bf_sub< 9u, 2u, 2u, 2u, 3u, KB>(w, lut, sc, sub_k, dst16); return;
    \\    case 10u: cpt_dec16_bf_sub<10u, 2u, 3u, 2u, 3u, KB>(w, lut, sc, sub_k, dst16); return;
    \\    case 11u: cpt_dec16_bf_sub<11u, 2u, 3u, 3u, 3u, KB>(w, lut, sc, sub_k, dst16); return;
    \\    case 12u: cpt_dec16_bf_sub<12u, 3u, 3u, 3u, 3u, KB>(w, lut, sc, sub_k, dst16); return;
    \\    case 13u: cpt_dec16_bf_sub<13u, 3u, 3u, 3u, 4u, KB>(w, lut, sc, sub_k, dst16); return;
    \\    case 14u: cpt_dec16_bf_sub<14u, 3u, 4u, 3u, 4u, KB>(w, lut, sc, sub_k, dst16); return;
    \\    case 16u: cpt_dec16_bf_sub<16u, 4u, 4u, 4u, 4u, KB>(w, lut, sc, sub_k, dst16); return;
    \\    default: return;
    \\  }
    \\}
    \\
    \\template <uint KB>
    \\inline void cpt_dec16_h_rt(CptWords w, uint nw, constant half* lut, half sc_h, uint sub_k, threadgroup half* dst16) {
    \\  switch (nw) {
    \\    case  8u: cpt_dec16_h_sub< 8u, 2u, 2u, 2u, 2u, KB>(w, lut, sc_h, sub_k, dst16); return;
    \\    case  9u: cpt_dec16_h_sub< 9u, 2u, 2u, 2u, 3u, KB>(w, lut, sc_h, sub_k, dst16); return;
    \\    case 10u: cpt_dec16_h_sub<10u, 2u, 3u, 2u, 3u, KB>(w, lut, sc_h, sub_k, dst16); return;
    \\    case 11u: cpt_dec16_h_sub<11u, 2u, 3u, 3u, 3u, KB>(w, lut, sc_h, sub_k, dst16); return;
    \\    case 12u: cpt_dec16_h_sub<12u, 3u, 3u, 3u, 3u, KB>(w, lut, sc_h, sub_k, dst16); return;
    \\    case 13u: cpt_dec16_h_sub<13u, 3u, 3u, 3u, 4u, KB>(w, lut, sc_h, sub_k, dst16); return;
    \\    case 14u: cpt_dec16_h_sub<14u, 3u, 4u, 3u, 4u, KB>(w, lut, sc_h, sub_k, dst16); return;
    \\    case 16u: cpt_dec16_h_sub<16u, 4u, 4u, 4u, 4u, KB>(w, lut, sc_h, sub_k, dst16); return;
    \\    default: return;
    \\  }
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint G_START>
    \\inline void cpt_dec16_h_unscaled(CptWords w, constant half* lut, threadgroup half* dst16) {
    \\  constexpr uint S4 = P0 + P1 + P2 + P3;
    \\  #define DEC4_HU(GD) do { \
    \\    constexpr uint E0 = (G_START + (GD)) * S4 + P0; \
    \\    constexpr uint E1 = E0 + P1; \
    \\    constexpr uint E2 = E1 + P2; \
    \\    constexpr uint E3 = E2 + P3; \
    \\    *(threadgroup half4*)(dst16 + (GD) * 4u) = half4( \
    \\      lut[cpt_extract12_c<NW, E0>(w)], \
    \\      lut[cpt_extract12_c<NW, E1>(w)], \
    \\      lut[cpt_extract12_c<NW, E2>(w)], \
    \\      lut[cpt_extract12_c<NW, E3>(w)]); \
    \\  } while (0)
    \\  DEC4_HU(0u); DEC4_HU(1u); DEC4_HU(2u); DEC4_HU(3u);
    \\  #undef DEC4_HU
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint KB>
    \\inline void cpt_dec16_hu_sub(CptWords w, constant half* lut, uint sub_k, threadgroup half* dst16) {
    \\  if (sub_k == 0u) cpt_dec16_h_unscaled<NW, P0, P1, P2, P3, KB * 8u + 0u>(w, lut, dst16);
    \\  else             cpt_dec16_h_unscaled<NW, P0, P1, P2, P3, KB * 8u + 4u>(w, lut, dst16);
    \\}
    \\
    \\template <uint KB>
    \\inline void cpt_dec16_hu_rt(CptWords w, uint nw, constant half* lut, uint sub_k, threadgroup half* dst16) {
    \\  switch (nw) {
    \\    case  8u: cpt_dec16_hu_sub< 8u, 2u, 2u, 2u, 2u, KB>(w, lut, sub_k, dst16); return;
    \\    case  9u: cpt_dec16_hu_sub< 9u, 2u, 2u, 2u, 3u, KB>(w, lut, sub_k, dst16); return;
    \\    case 10u: cpt_dec16_hu_sub<10u, 2u, 3u, 2u, 3u, KB>(w, lut, sub_k, dst16); return;
    \\    case 11u: cpt_dec16_hu_sub<11u, 2u, 3u, 3u, 3u, KB>(w, lut, sub_k, dst16); return;
    \\    case 12u: cpt_dec16_hu_sub<12u, 3u, 3u, 3u, 3u, KB>(w, lut, sub_k, dst16); return;
    \\    case 13u: cpt_dec16_hu_sub<13u, 3u, 3u, 3u, 4u, KB>(w, lut, sub_k, dst16); return;
    \\    case 14u: cpt_dec16_hu_sub<14u, 3u, 4u, 3u, 4u, KB>(w, lut, sub_k, dst16); return;
    \\    case 16u: cpt_dec16_hu_sub<16u, 4u, 4u, 4u, 4u, KB>(w, lut, sub_k, dst16); return;
    \\    default: return;
    \\  }
    \\}
    \\
    \\inline CptWords cpt_load_words_rt(const device uint* sg_ptr, uint nw, ushort lane) {
    \\  switch (nw) {
    \\    case  8u: return cpt_load_words< 8u>(sg_ptr, lane);
    \\    case  9u: return cpt_load_words< 9u>(sg_ptr, lane);
    \\    case 10u: return cpt_load_words<10u>(sg_ptr, lane);
    \\    case 11u: return cpt_load_words<11u>(sg_ptr, lane);
    \\    case 12u: return cpt_load_words<12u>(sg_ptr, lane);
    \\    case 13u: return cpt_load_words<13u>(sg_ptr, lane);
    \\    case 14u: return cpt_load_words<14u>(sg_ptr, lane);
    \\    default:  return cpt_load_words<16u>(sg_ptr, lane);
    \\  }
    \\}
    \\
    \\// Zero-alloca, tile-parallel Metal 4.1 NAX BM=64, BN=32, BK=32 FP16xFP16->FP32 CurveTQ up+gate+SwiGLU!
    \\// ONLY 8.5 KB TG SRAM (3-4 TGs/core!), 10 weight regs/thread (sg 0..1=W1, sg 2..3=W3!), 32 acc regs/thread, 1-op FP16 LUT!
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_up_nax_bf64(
    \\    const device uint*       W1        [[buffer(0)]],
    \\    const device half*       S1        [[buffer(1)]],
    \\    const device uint*       W3        [[buffer(2)]],
    \\    const device half*       S3        [[buffer(3)]],
    \\    const device bfloat*     X_bf      [[buffer(4)]],
    \\    const device uint4*      tiles     [[buffer(5)]],
    \\    const device uint*       pairs     [[buffer(6)]],
    \\    const device float*      wts       [[buffer(7)]],
    \\    device half*             act_rot   [[buffer(8)]],
    \\    constant UpArgs&         a         [[buffer(9)]],
    \\    constant half*           cpt_lut12 [[buffer(10)]],
    \\    const device ExpertPtrs* table     [[buffer(11)]],
    \\    device bfloat*           hot_act   [[buffer(12)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(13)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  using namespace mpp::tensor_ops;
    \\  if (gid.y >= tiles[0].x) return;
    \\  const uint4 tile    = tiles[1u + gid.y];
    \\  const uint eid      = tile.x;
    \\  const uint first_r0 = tile.y;
    \\  const uint rn       = tile.z;
    \\  const bool w2_hot   = (table[eid].w2p != nullptr);
    \\
    \\  const uint tid     = uint(sg) * 32u + uint(lane);
    \\  const uint sg_row  = gid.x;          // 32-row stripe (grid.x = inter / 32)
    \\  const uint tr128   = sg_row >> 2u;
    \\  const uint r_out0  = sg_row * 32u;
    \\  const uint mat     = uint(sg) >> 1u; // 0 = W1, 1 = W3
    \\  const uint sub_k   = uint(sg) & 1u;  // 0 = cols 0..15, 1 = cols 16..31
    \\  const uint out_r_lane = r_out0 + uint(lane);
    \\  const uint tc_cnt  = a.hidden >> 7u;
    \\  const uint sm_cur  = (mat == 0u) ? a.scale_mode_w1 : a.scale_mode_w3;
    \\  uint nw;
    \\  const device uint* w_e;
    \\  const device half* s_base;
    \\  if (mat == 0u) {
    \\    sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw, w_e, s_base);
    \\  } else {
    \\    sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw, w_e, s_base);
    \\  }
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const uint x_r = tid >> 1u;
    \\  const uint x_c = (tid & 1u) * 16u;
    \\
    \\  threadgroup half  tg_a[64][32];     // 4,096 B
    \\  threadgroup half  tg_w[2][32][32];  // 4,096 B
    \\  threadgroup float tg_sc[2][32];     //   256 B (exact FP32 scale per K=128 tile, matching s32 decode!)
    \\  threadgroup uint  tg_rows[64];      //   256 B
    \\  threadgroup float tg_wts[64];       //   256 B -> 8,960 B (8.75 KB -> 3-4 TGs/core!)
    \\
    \\  if (tid < rn) {
    \\    const uint p = pairs[first_r0 + tid];
    \\    tg_rows[tid] = p / a.topk;
    \\    tg_wts[tid] = wts[p];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  constexpr auto d_mul = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto d_mac = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    \\  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
    \\  using TgH = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    \\  TgH ta(&tg_a[0][0], dextents<int32_t, 2>(32, 64));
    \\  TgH tw0(&tg_w[0][0][0], dextents<int32_t, 2>(32, 32));
    \\  TgH tw1(&tg_w[1][0][0], dextents<int32_t, 2>(32, 32));
    \\  auto acc_g = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
    \\  auto acc_u = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
    \\  auto tile_g = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
    \\  auto tile_u = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
    \\
    \\  const ulong x_row_base = (x_r < rn) ? (ulong(tg_rows[x_r]) * ulong(a.hidden) + ulong(x_c)) : 0ul;
    \\  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\    const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\    const CptWords w_cur = cpt_load_words_rt(w_e + sg_idx * sg_words, nw, lane);
    \\    if (sub_k == 0u) tg_sc[mat][lane] = sioq_trellis_scale(s_base, out_r_lane, a.inter, tr128, tc, tc_cnt, sm_cur);
    \\    #define DO_UP_KB(KB) do { \
    \\      threadgroup half4* xdst = (threadgroup half4*)(&tg_a[x_r][x_c]); \
    \\      if (x_r < rn) { \
    \\        const device uint4* xsrc = (const device uint4*)(X_bf + x_row_base + ulong(tc) * 128ul + ulong((KB) * 32u)); \
    \\        const uint4 u0 = xsrc[0], u1 = xsrc[1]; \
    \\        xdst[0] = half4(as_type<bfloat4>(u0.xy)); \
    \\        xdst[1] = half4(as_type<bfloat4>(u0.zw)); \
    \\        xdst[2] = half4(as_type<bfloat4>(u1.xy)); \
    \\        xdst[3] = half4(as_type<bfloat4>(u1.zw)); \
    \\      } else { \
    \\        xdst[0] = half4(0.0h); xdst[1] = half4(0.0h); xdst[2] = half4(0.0h); xdst[3] = half4(0.0h); \
    \\      } \
    \\      cpt_dec16_hu_rt<(KB)>(w_cur, nw, cpt_lut12, sub_k, &tg_w[mat][lane][sub_k * 16u]); \
    \\      threadgroup_barrier(mem_flags::mem_threadgroup); \
    \\      if ((KB) == 0u) { op_mul.run(ta, tw0, tile_g); op_mul.run(ta, tw1, tile_u); } \
    \\      else            { op_mac.run(ta, tw0, tile_g); op_mac.run(ta, tw1, tile_u); } \
    \\      if ((KB) < 3u) threadgroup_barrier(mem_flags::mem_threadgroup); \
    \\    } while (0)
    \\    DO_UP_KB(0u);
    \\    DO_UP_KB(1u);
    \\    DO_UP_KB(2u);
    \\    DO_UP_KB(3u);
    \\    #undef DO_UP_KB
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 16; ++i) {
    \\      const auto idx = tile_g.get_multidimensional_index(i);
    \\      const uint c = uint(idx[0]);
    \\      if (tc == 0u) {
    \\        acc_g[i] = tile_g[i] * tg_sc[0][c];
    \\        acc_u[i] = tile_u[i] * tg_sc[1][c];
    \\      } else {
    \\        acc_g[i] = fma(tile_g[i], tg_sc[0][c], acc_g[i]);
    \\        acc_u[i] = fma(tile_u[i], tg_sc[1][c], acc_u[i]);
    \\      }
    \\    }
    \\    if (tc + 1u < tc_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) {
    \\    const auto idx = acc_g.get_multidimensional_index(i);
    \\    const uint r = uint(idx[1]), c = uint(idx[0]);
    \\    if (r < rn) {
    \\      const float z = ds_swiglu_weighted(acc_g[i], acc_u[i], a.limit, tg_wts[r]);
    \\      const ulong off_a = ulong(first_r0 + r) * ulong(a.inter) + r_out0 + c;
    \\      if (w2_hot) hot_act[off_a] = bfloat(z);
    \\      else        act_rot[off_a] = half(z);
    \\    }
    \\  }
    \\}
    \\
    \\// Zero-alloca, tile-parallel Metal 4.1 NAX BM=64, BN=64, BK=32 FP16xFP16->FP32 CurveTQ down projection!
    \\// ONLY 8.0 KB TG SRAM (3-4 TGs/core!), constant half* LUT, ZERO r0 stragglers, ZERO stack allocas!
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_down_nax_h64(
    \\    const device uint*       W2        [[buffer(0)]],
    \\    const device half*       S2        [[buffer(1)]],
    \\    const device half*       act_rot   [[buffer(2)]],
    \\    const device uint4*      tiles     [[buffer(3)]],
    \\    device bfloat*           eout      [[buffer(4)]],
    \\    constant DownArgs&       a         [[buffer(5)]],
    \\    constant half*           cpt_lut12 [[buffer(6)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(7)]],
    \\    uint2                    gid       [[threadgroup_position_in_grid]],
    \\    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane      [[thread_index_in_simdgroup]])
    \\{
    \\  using namespace mpp::tensor_ops;
    \\  if (gid.y >= tiles[0].x) return;
    \\  const uint4 tile    = tiles[1u + gid.y];
    \\  const uint eid      = tile.x;
    \\  const uint first_r0 = tile.y;
    \\  const uint rn       = tile.z;
    \\
    \\  const uint tid     = uint(sg) * 32u + uint(lane);
    \\  const uint tr64    = gid.x;
    \\  const uint tr128   = tr64 >> 1u;
    \\  const uint r_out0  = tr64 * 64u;
    \\  const uint half_sg = uint(sg) & 1u;
    \\  const uint sub_k   = uint(sg) >> 1u;
    \\  const uint sg_row  = tr64 * 2u + half_sg;
    \\  const uint loc_row = half_sg * 32u + uint(lane);
    \\  const uint out_r_lane = r_out0 + loc_row;
    \\  const uint tc_cnt  = a.inter >> 7u;
    \\  uint nw;
    \\  const device uint* w2_e;
    \\  const device half* s2_base;
    \\  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const uint x_r = tid >> 1u;
    \\  const uint x_c = (tid & 1u) * 16u;
    \\
    \\  threadgroup half  tg_a[64][32]; // 4,096 B
    \\  threadgroup half  tg_w[64][32]; // 4,096 B
    \\  threadgroup float tg_sc[64];    //   256 B -> 8,448 B (8.25 KB -> 3-4 TGs/core! Exact FP32 scale per K=128 tile)
    \\
    \\  constexpr auto d_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto d_mac = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
    \\  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
    \\  using TgH = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    \\  TgH ta(&tg_a[0][0], dextents<int32_t, 2>(32, 64));
    \\  TgH tw(&tg_w[0][0], dextents<int32_t, 2>(32, 64));
    \\  auto acc = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
    \\  auto tile_acc = op_mac.template get_destination_cooperative_tensor<TgH, TgH, float>();
    \\
    \\  const ulong a_row_base = (x_r < rn) ? (ulong(first_r0 + x_r) * ulong(a.inter) + ulong(x_c)) : 0ul;
    \\  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\    const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\    const CptWords w2 = cpt_load_words_rt(w2_e + sg_idx * sg_words, nw, lane);
    \\    if (sub_k == 0u) tg_sc[loc_row] = sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr128, tc, tc_cnt, a.scale_mode);
    \\    #define DO_DN_KB(KB) do { \
    \\      threadgroup uint4* xdst = (threadgroup uint4*)(&tg_a[x_r][x_c]); \
    \\      if (x_r < rn) { \
    \\        const device uint4* xsrc = (const device uint4*)(act_rot + a_row_base + ulong(tc) * 128ul + ulong((KB) * 32u)); \
    \\        xdst[0] = xsrc[0]; xdst[1] = xsrc[1]; \
    \\      } else { \
    \\        xdst[0] = uint4(0u); xdst[1] = uint4(0u); \
    \\      } \
    \\      cpt_dec16_hu_rt<(KB)>(w2, nw, cpt_lut12, sub_k, &tg_w[loc_row][sub_k * 16u]); \
    \\      threadgroup_barrier(mem_flags::mem_threadgroup); \
    \\      if ((KB) == 0u) op_mul.run(ta, tw, tile_acc); \
    \\      else            op_mac.run(ta, tw, tile_acc); \
    \\      if ((KB) < 3u) threadgroup_barrier(mem_flags::mem_threadgroup); \
    \\    } while (0)
    \\    DO_DN_KB(0u);
    \\    DO_DN_KB(1u);
    \\    DO_DN_KB(2u);
    \\    DO_DN_KB(3u);
    \\    #undef DO_DN_KB
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 32; ++i) {
    \\      const auto idx = tile_acc.get_multidimensional_index(i);
    \\      const uint c = uint(idx[0]);
    \\      if (tc == 0u) acc[i] = tile_acc[i] * tg_sc[c];
    \\      else          acc[i] = fma(tile_acc[i], tg_sc[c], acc[i]);
    \\    }
    \\    if (tc + 1u < tc_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 32; ++i) {
    \\    const auto idx = acc.get_multidimensional_index(i);
    \\    const uint r = uint(idx[1]), c = uint(idx[0]);
    \\    if (r < rn) {
    \\      eout[ulong(first_r0 + r) * ulong(a.hidden) + r_out0 + c] = bfloat(acc[i]);
    \\    }
    \\  }
    \\}
    \\#endif
    \\
    \\// High-occupancy zero-alloca stripe32 CurveTQ ROT_NONE fast decode helper (4 KB L1-constant char* for CPT-I8, 8 KB half* for CPT-FP8!)
    \\template <typename LutT, uint NW, uint P0, uint P1, uint P2, uint P3, uint RN>
    \\inline float4 cpt_s32_dot_fast_rn(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    constant LutT* lut,
    \\    ushort lane)
    \\{
    \\  const CptWords w = cpt_load_words<NW>(sg_ptr, lane);
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint P[4] = { P0, P1, P2, P3 };
    \\  float4 acc = float4(0.0f);
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < 32u; ++g) {
    \\    uint base_eb = g * STEP4;
    \\    float4 w4;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += P[j];
    \\      const uint bp = TOTAL_BITS - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint w0 = (wi < 4u) ? w.a[wi] : (wi < 8u) ? w.b[wi - 4u] : (wi < 12u) ? w.c[wi - 8u] : w.d[wi - 12u];
    \\      uint val = w0 >> bo;
    \\      if (bo > 20u) {
    \\        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\        uint w1 = (wi1 < 4u) ? w.a[wi1] : (wi1 < 8u) ? w.b[wi1 - 4u] : (wi1 < 12u) ? w.c[wi1 - 8u] : w.d[wi1 - 12u];
    \\        val |= w1 << (32u - bo);
    \\      }
    \\      w4[j] = float(lut[val & 4095u]);
    \\    }
    \\    const float4 x0 = float4(*(const threadgroup half4*)(&tg_x[0][g * 4u]));
    \\    acc.x += dot(w4, x0);
    \\    if constexpr (RN >= 2u) {
    \\      const float4 x1 = float4(*(const threadgroup half4*)(&tg_x[1][g * 4u]));
    \\      acc.y += dot(w4, x1);
    \\    }
    \\    if constexpr (RN >= 3u) {
    \\      const float4 x2 = float4(*(const threadgroup half4*)(&tg_x[2][g * 4u]));
    \\      acc.z += dot(w4, x2);
    \\    }
    \\    if constexpr (RN >= 4u) {
    \\      const float4 x3 = float4(*(const threadgroup half4*)(&tg_x[3][g * 4u]));
    \\      acc.w += dot(w4, x3);
    \\    }
    \\  }
    \\  return acc;
    \\}
    \\
    \\template <typename LutT, uint RN>
    \\inline float4 cpt_s32_dot_rn(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half (&tg_x)[4][128],
    \\    constant LutT* lut,
    \\    uint nw,
    \\    ushort lane)
    \\{
    \\  switch (nw) {
    \\    case  8u: return cpt_s32_dot_fast_rn<LutT,  8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, tg_x, lut, lane);
    \\    case  9u: return cpt_s32_dot_fast_rn<LutT,  9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, tg_x, lut, lane);
    \\    case 10u: return cpt_s32_dot_fast_rn<LutT, 10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, tg_x, lut, lane);
    \\    case 11u: return cpt_s32_dot_fast_rn<LutT, 11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, tg_x, lut, lane);
    \\    case 12u: return cpt_s32_dot_fast_rn<LutT, 12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, tg_x, lut, lane);
    \\    case 13u: return cpt_s32_dot_fast_rn<LutT, 13u, 3u, 3u, 3u, 4u, RN>(sg_ptr, tg_x, lut, lane);
    \\    case 14u: return cpt_s32_dot_fast_rn<LutT, 14u, 3u, 4u, 3u, 4u, RN>(sg_ptr, tg_x, lut, lane);
    \\    case 16u: return cpt_s32_dot_fast_rn<LutT, 16u, 4u, 4u, 4u, 4u, RN>(sg_ptr, tg_x, lut, lane);
    \\    default:  return float4(0.0f);
    \\  }
    \\}
    \\
    \\// Stripe32 CurveTQ ROT_NONE fast decode up+gate+SwiGLU:
    \\// Grid: (inter/32, max_slots, 1), 4-way K-split, ONLY 4 KB TG SRAM (8 TGs/core!), constant 4 KB LUT, ZERO stack allocas!
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_up_dec_s32(
    \\    const device uint*       W1          [[buffer(0)]],
    \\    const device half*       S1          [[buffer(1)]],
    \\    const device uint*       W3          [[buffer(2)]],
    \\    const device half*       S3          [[buffer(3)]],
    \\    const device half*       X_rot       [[buffer(4)]],
    \\    const device ExpertPtrs* table       [[buffer(5)]],
    \\    const device uint*       slots       [[buffer(6)]],
    \\    const device uint*       nslots      [[buffer(7)]],
    \\    const device uint*       pairs       [[buffer(8)]],
    \\    const device float*      wts         [[buffer(9)]],
    \\    const device float*      signs_l1    [[buffer(10)]],
    \\    const device float*      signs_l3    [[buffer(11)]],
    \\    const device float*      signs_r2    [[buffer(12)]],
    \\    device half*             act_rot     [[buffer(13)]],
    \\    constant UpArgs&         a           [[buffer(14)]],
    \\    constant char*           cpt_lut12_i8[[buffer(15)]],
    \\    device bfloat*           hot_act     [[buffer(16)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    \\    uint2                    gid         [[threadgroup_position_in_grid]],
    \\    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane        [[thread_index_in_simdgroup]])
    \\{
    \\  (void)signs_l1; (void)signs_l3; (void)signs_r2;
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w1p != nullptr) return;
    \\  const bool w2_hot = (table[eid].w2p != nullptr);
    \\
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  const uint sg_row = gid.x;
    \\  const uint tr = sg_row >> 2u;
    \\  const uint out_r = sg_row * 32u + uint(lane);
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  uint nw1, nw3;
    \\  const device uint* w1_e; const device uint* w3_e;
    \\  const device half* s1_base; const device half* s3_base;
    \\  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
    \\  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
    \\  const ulong sg_words_1 = ulong(nw1) * 32ul;
    \\  const ulong sg_words_3 = ulong(nw3) * 32ul;
    \\
    \\  union S32UpTg {
    \\    half  x[4][4][128];
    \\    struct { float g[4][4][32]; float u[4][4][32]; } red;
    \\  };
    \\  threadgroup S32UpTg tg;
    \\  threadgroup uint tg_rows[4];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    if (tid < 4u) tg_rows[tid] = pairs[first + r0 + min(tid, rn - 1u)] / a.topk;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    float4 acc_g = float4(0.0f);
    \\    float4 acc_u = float4(0.0f);
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 4u) {
    \\      const uint tc = tc_base + uint(sg);
    \\      if (tc < tc_cnt) {
    \\        const uint c0 = uint(lane) * 4u;
    \\        for (uint r = 0u; r < rn; ++r) {
    \\          const ulong x_off = ulong(tg_rows[r]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(c0);
    \\          if (a.x_is_bf16 != 0u) {
    \\            const bfloat4 bf4 = *(const device bfloat4*)((const device bfloat*)X_rot + x_off);
    \\            *(threadgroup half4*)(&tg.x[sg][r][c0]) = half4(bf4);
    \\          } else {
    \\            *(threadgroup half4*)(&tg.x[sg][r][c0]) = *(const device half4*)(X_rot + x_off);
    \\          }
    \\        }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        const float sc1 = sioq_trellis_scale(s1_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w1);
    \\        const float sc3 = sioq_trellis_scale(s3_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w3);
    \\        if (rn == 1u) {
    \\          const float4 dg = cpt_s32_dot_rn<char, 1u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12_i8, nw1, lane);
    \\          const float4 du = cpt_s32_dot_rn<char, 1u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12_i8, nw3, lane);
    \\          acc_g.x = fma(dg.x, sc1, acc_g.x);
    \\          acc_u.x = fma(du.x, sc3, acc_u.x);
    \\        } else if (rn == 2u) {
    \\          const float4 dg = cpt_s32_dot_rn<char, 2u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12_i8, nw1, lane);
    \\          const float4 du = cpt_s32_dot_rn<char, 2u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12_i8, nw3, lane);
    \\          acc_g.xy = fma(dg.xy, sc1, acc_g.xy);
    \\          acc_u.xy = fma(du.xy, sc3, acc_u.xy);
    \\        } else if (rn == 3u) {
    \\          const float4 dg = cpt_s32_dot_rn<char, 3u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12_i8, nw1, lane);
    \\          const float4 du = cpt_s32_dot_rn<char, 3u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12_i8, nw3, lane);
    \\          acc_g.xyz = fma(dg.xyz, sc1, acc_g.xyz);
    \\          acc_u.xyz = fma(du.xyz, sc3, acc_u.xyz);
    \\        } else {
    \\          const float4 dg = cpt_s32_dot_rn<char, 4u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12_i8, nw1, lane);
    \\          const float4 du = cpt_s32_dot_rn<char, 4u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12_i8, nw3, lane);
    \\          acc_g = fma(dg, sc1, acc_g);
    \\          acc_u = fma(du, sc3, acc_u);
    \\        }
    \\      }
    \\    }
    \\
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (0u < rn) { tg.red.g[sg][0][lane] = acc_g.x; tg.red.u[sg][0][lane] = acc_u.x; }
    \\    if (1u < rn) { tg.red.g[sg][1][lane] = acc_g.y; tg.red.u[sg][1][lane] = acc_u.y; }
    \\    if (2u < rn) { tg.red.g[sg][2][lane] = acc_g.z; tg.red.u[sg][2][lane] = acc_u.z; }
    \\    if (3u < rn) { tg.red.g[sg][3][lane] = acc_g.w; tg.red.u[sg][3][lane] = acc_u.w; }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (uint(sg) < rn) {
    \\      const uint r = uint(sg);
    \\      const float gv = (tg.red.g[0][r][lane] + tg.red.g[1][r][lane]) + (tg.red.g[2][r][lane] + tg.red.g[3][r][lane]);
    \\      const float uv = (tg.red.u[0][r][lane] + tg.red.u[1][r][lane]) + (tg.red.u[2][r][lane] + tg.red.u[3][r][lane]);
    \\      const float wt = wts[pairs[first + r0 + r]];
    \\      const float z = ds_swiglu_weighted(gv, uv, a.limit, wt);
    \\      const ulong off_a = ulong(first + r0 + r) * ulong(a.inter) + out_r;
    \\      if (w2_hot) hot_act[off_a] = bfloat(z);
    \\      else        act_rot[off_a] = half(z);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Stripe32 CurveTQ ROT_NONE fast decode down projection:
    \\// Grid: (hidden/32, max_slots, 1), 4-way K-split, ONLY 4 KB TG SRAM (8 TGs/core!), constant 4 KB LUT, ZERO stack allocas!
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_down_dec_s32(
    \\    const device uint*       W2          [[buffer(0)]],
    \\    const device half*       S2          [[buffer(1)]],
    \\    const device half*       act_rot     [[buffer(2)]],
    \\    const device ExpertPtrs* table       [[buffer(3)]],
    \\    const device uint*       slots       [[buffer(4)]],
    \\    const device uint*       nslots      [[buffer(5)]],
    \\    const device float*      signs_l2    [[buffer(6)]],
    \\    device bfloat*           eout        [[buffer(7)]],
    \\    constant DownArgs&       a           [[buffer(8)]],
    \\    constant char*           cpt_lut12_i8[[buffer(9)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
    \\    uint2                    gid         [[threadgroup_position_in_grid]],
    \\    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane        [[thread_index_in_simdgroup]])
    \\{
    \\  (void)signs_l2;
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w2p != nullptr) return;
    \\
    \\  const uint sg_row = gid.x;
    \\  const uint tr = sg_row >> 2u;
    \\  const uint out_r = sg_row * 32u + uint(lane);
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  uint nw;
    \\  const device uint* w2_e;
    \\  const device half* s2_base;
    \\  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\
    \\  union S32DnTg {
    \\    half  x[4][4][128];
    \\    float y[4][4][32];
    \\  };
    \\  threadgroup S32DnTg tg;
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    float4 acc = float4(0.0f);
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 4u) {
    \\      const uint tc = tc_base + uint(sg);
    \\      if (tc < tc_cnt) {
    \\        const uint c0 = uint(lane) * 4u;
    \\        for (uint r = 0u; r < rn; ++r) {
    \\          *(threadgroup half4*)(&tg.x[sg][r][c0]) = *(const device half4*)(act_rot + ulong(first + r0 + r) * ulong(a.inter) + ulong(tc) * 128ul + ulong(c0));
    \\        }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        const float sc2 = sioq_trellis_scale(s2_base, out_r, a.hidden, tr, tc, tc_cnt, a.scale_mode);
    \\        if (rn == 1u) {
    \\          const float4 d = cpt_s32_dot_rn<char, 1u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12_i8, nw, lane);
    \\          acc.x = fma(d.x, sc2, acc.x);
    \\        } else if (rn == 2u) {
    \\          const float4 d = cpt_s32_dot_rn<char, 2u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12_i8, nw, lane);
    \\          acc.xy = fma(d.xy, sc2, acc.xy);
    \\        } else if (rn == 3u) {
    \\          const float4 d = cpt_s32_dot_rn<char, 3u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12_i8, nw, lane);
    \\          acc.xyz = fma(d.xyz, sc2, acc.xyz);
    \\        } else {
    \\          const float4 d = cpt_s32_dot_rn<char, 4u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12_i8, nw, lane);
    \\          acc = fma(d, sc2, acc);
    \\        }
    \\      }
    \\    }
    \\
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (0u < rn) tg.y[sg][0][lane] = acc.x;
    \\    if (1u < rn) tg.y[sg][1][lane] = acc.y;
    \\    if (2u < rn) tg.y[sg][2][lane] = acc.z;
    \\    if (3u < rn) tg.y[sg][3][lane] = acc.w;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (uint(sg) < rn) {
    \\      const uint r = uint(sg);
    \\      const float v = (tg.y[0][r][lane] + tg.y[1][r][lane]) + (tg.y[2][r][lane] + tg.y[3][r][lane]);
    \\      eout[ulong(first + r0 + r) * ulong(a.hidden) + out_r] = bfloat(v);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Stripe32 CurveTQ ROT_NONE fast decode up+gate+SwiGLU for CPT-FP8 (8 KB constant half* LUT, 0 char truncation!)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_up_dec_s32_f16(
    \\    const device uint*       W1          [[buffer(0)]],
    \\    const device half*       S1          [[buffer(1)]],
    \\    const device uint*       W3          [[buffer(2)]],
    \\    const device half*       S3          [[buffer(3)]],
    \\    const device half*       X_rot       [[buffer(4)]],
    \\    const device ExpertPtrs* table       [[buffer(5)]],
    \\    const device uint*       slots       [[buffer(6)]],
    \\    const device uint*       nslots      [[buffer(7)]],
    \\    const device uint*       pairs       [[buffer(8)]],
    \\    const device float*      wts         [[buffer(9)]],
    \\    const device float*      signs_l1    [[buffer(10)]],
    \\    const device float*      signs_l3    [[buffer(11)]],
    \\    const device float*      signs_r2    [[buffer(12)]],
    \\    device half*             act_rot     [[buffer(13)]],
    \\    constant UpArgs&         a           [[buffer(14)]],
    \\    constant half*           cpt_lut12   [[buffer(15)]],
    \\    device bfloat*           hot_act     [[buffer(16)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    \\    uint2                    gid         [[threadgroup_position_in_grid]],
    \\    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane        [[thread_index_in_simdgroup]])
    \\{
    \\  (void)signs_l1; (void)signs_l3; (void)signs_r2;
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w1p != nullptr) return;
    \\  const bool w2_hot = (table[eid].w2p != nullptr);
    \\
    \\  const uint tid = uint(sg) * 32u + uint(lane);
    \\  const uint sg_row = gid.x;
    \\  const uint tr = sg_row >> 2u;
    \\  const uint out_r = sg_row * 32u + uint(lane);
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  uint nw1, nw3;
    \\  const device uint* w1_e; const device uint* w3_e;
    \\  const device half* s1_base; const device half* s3_base;
    \\  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
    \\  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
    \\  const ulong sg_words_1 = ulong(nw1) * 32ul;
    \\  const ulong sg_words_3 = ulong(nw3) * 32ul;
    \\
    \\  union S32UpTg {
    \\    half  x[4][4][128];
    \\    struct { float g[4][4][32]; float u[4][4][32]; } red;
    \\  };
    \\  threadgroup S32UpTg tg;
    \\  threadgroup uint tg_rows[4];
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    if (tid < 4u) tg_rows[tid] = pairs[first + r0 + min(tid, rn - 1u)] / a.topk;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    float4 acc_g = float4(0.0f);
    \\    float4 acc_u = float4(0.0f);
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 4u) {
    \\      const uint tc = tc_base + uint(sg);
    \\      if (tc < tc_cnt) {
    \\        const uint c0 = uint(lane) * 4u;
    \\        for (uint r = 0u; r < rn; ++r) {
    \\          const ulong x_off = ulong(tg_rows[r]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(c0);
    \\          if (a.x_is_bf16 != 0u) {
    \\            const bfloat4 bf4 = *(const device bfloat4*)((const device bfloat*)X_rot + x_off);
    \\            *(threadgroup half4*)(&tg.x[sg][r][c0]) = half4(bf4);
    \\          } else {
    \\            *(threadgroup half4*)(&tg.x[sg][r][c0]) = *(const device half4*)(X_rot + x_off);
    \\          }
    \\        }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        const float sc1 = sioq_trellis_scale(s1_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w1);
    \\        const float sc3 = sioq_trellis_scale(s3_base, out_r, a.inter, tr, tc, tc_cnt, a.scale_mode_w3);
    \\        if (rn == 1u) {
    \\          const float4 dg = cpt_s32_dot_rn<half, 1u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12, nw1, lane);
    \\          const float4 du = cpt_s32_dot_rn<half, 1u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12, nw3, lane);
    \\          acc_g.x = fma(dg.x, sc1, acc_g.x);
    \\          acc_u.x = fma(du.x, sc3, acc_u.x);
    \\        } else if (rn == 2u) {
    \\          const float4 dg = cpt_s32_dot_rn<half, 2u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12, nw1, lane);
    \\          const float4 du = cpt_s32_dot_rn<half, 2u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12, nw3, lane);
    \\          acc_g.xy = fma(dg.xy, sc1, acc_g.xy);
    \\          acc_u.xy = fma(du.xy, sc3, acc_u.xy);
    \\        } else if (rn == 3u) {
    \\          const float4 dg = cpt_s32_dot_rn<half, 3u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12, nw1, lane);
    \\          const float4 du = cpt_s32_dot_rn<half, 3u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12, nw3, lane);
    \\          acc_g.xyz = fma(dg.xyz, sc1, acc_g.xyz);
    \\          acc_u.xyz = fma(du.xyz, sc3, acc_u.xyz);
    \\        } else {
    \\          const float4 dg = cpt_s32_dot_rn<half, 4u>(w1_e + sg_idx * sg_words_1, tg.x[sg], cpt_lut12, nw1, lane);
    \\          const float4 du = cpt_s32_dot_rn<half, 4u>(w3_e + sg_idx * sg_words_3, tg.x[sg], cpt_lut12, nw3, lane);
    \\          acc_g = fma(dg, sc1, acc_g);
    \\          acc_u = fma(du, sc3, acc_u);
    \\        }
    \\      }
    \\    }
    \\
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (0u < rn) { tg.red.g[sg][0][lane] = acc_g.x; tg.red.u[sg][0][lane] = acc_u.x; }
    \\    if (1u < rn) { tg.red.g[sg][1][lane] = acc_g.y; tg.red.u[sg][1][lane] = acc_u.y; }
    \\    if (2u < rn) { tg.red.g[sg][2][lane] = acc_g.z; tg.red.u[sg][2][lane] = acc_u.z; }
    \\    if (3u < rn) { tg.red.g[sg][3][lane] = acc_g.w; tg.red.u[sg][3][lane] = acc_u.w; }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (uint(sg) < rn) {
    \\      const uint r = uint(sg);
    \\      const float gv = (tg.red.g[0][r][lane] + tg.red.g[1][r][lane]) + (tg.red.g[2][r][lane] + tg.red.g[3][r][lane]);
    \\      const float uv = (tg.red.u[0][r][lane] + tg.red.u[1][r][lane]) + (tg.red.u[2][r][lane] + tg.red.u[3][r][lane]);
    \\      const float wt = wts[pairs[first + r0 + r]];
    \\      const float z = ds_swiglu_weighted(gv, uv, a.limit, wt);
    \\      const ulong off_a = ulong(first + r0 + r) * ulong(a.inter) + out_r;
    \\      if (w2_hot) hot_act[off_a] = bfloat(z);
    \\      else        act_rot[off_a] = half(z);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Stripe32 CurveTQ ROT_NONE fast decode down projection for CPT-FP8 (8 KB constant half* LUT, 0 char truncation!)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_down_dec_s32_f16(
    \\    const device uint*       W2          [[buffer(0)]],
    \\    const device half*       S2          [[buffer(1)]],
    \\    const device half*       act_rot     [[buffer(2)]],
    \\    const device ExpertPtrs* table       [[buffer(3)]],
    \\    const device uint*       slots       [[buffer(4)]],
    \\    const device uint*       nslots      [[buffer(5)]],
    \\    const device float*      signs_l2    [[buffer(6)]],
    \\    device bfloat*           eout        [[buffer(7)]],
    \\    constant DownArgs&       a           [[buffer(8)]],
    \\    constant half*           cpt_lut12   [[buffer(9)]],
    \\    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
    \\    uint2                    gid         [[threadgroup_position_in_grid]],
    \\    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort                   lane        [[thread_index_in_simdgroup]])
    \\{
    \\  (void)signs_l2;
    \\  if (gid.y >= nslots[0]) return;
    \\  const uint eid   = slots[3u * gid.y + 0u];
    \\  const uint first = slots[3u * gid.y + 1u];
    \\  const uint count = slots[3u * gid.y + 2u];
    \\  if (eid >= a.experts || count == 0u || count > a.max_count || table[eid].w2p != nullptr) return;
    \\
    \\  const uint sg_row = gid.x;
    \\  const uint tr = sg_row >> 2u;
    \\  const uint out_r = sg_row * 32u + uint(lane);
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  uint nw;
    \\  const device uint* w2_e;
    \\  const device half* s2_base;
    \\  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\
    \\  union S32DnTg {
    \\    half  x[4][4][128];
    \\    float y[4][4][32];
    \\  };
    \\  threadgroup S32DnTg tg;
    \\
    \\  for (uint r0 = 0u; r0 < count; r0 += 4u) {
    \\    const uint rn = min(4u, count - r0);
    \\    float4 acc = float4(0.0f);
    \\
    \\    for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 4u) {
    \\      const uint tc = tc_base + uint(sg);
    \\      if (tc < tc_cnt) {
    \\        const uint c0 = uint(lane) * 4u;
    \\        for (uint r = 0u; r < rn; ++r) {
    \\          *(threadgroup half4*)(&tg.x[sg][r][c0]) = *(const device half4*)(act_rot + ulong(first + r0 + r) * ulong(a.inter) + ulong(tc) * 128ul + ulong(c0));
    \\        }
    \\        simdgroup_barrier(mem_flags::mem_threadgroup);
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        const float sc2 = sioq_trellis_scale(s2_base, out_r, a.hidden, tr, tc, tc_cnt, a.scale_mode);
    \\        if (rn == 1u) {
    \\          const float4 d = cpt_s32_dot_rn<half, 1u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12, nw, lane);
    \\          acc.x = fma(d.x, sc2, acc.x);
    \\        } else if (rn == 2u) {
    \\          const float4 d = cpt_s32_dot_rn<half, 2u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12, nw, lane);
    \\          acc.xy = fma(d.xy, sc2, acc.xy);
    \\        } else if (rn == 3u) {
    \\          const float4 d = cpt_s32_dot_rn<half, 3u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12, nw, lane);
    \\          acc.xyz = fma(d.xyz, sc2, acc.xyz);
    \\        } else {
    \\          const float4 d = cpt_s32_dot_rn<half, 4u>(w2_e + sg_idx * sg_words, tg.x[sg], cpt_lut12, nw, lane);
    \\          acc = fma(d, sc2, acc);
    \\        }
    \\      }
    \\    }
    \\
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (0u < rn) tg.y[sg][0][lane] = acc.x;
    \\    if (1u < rn) tg.y[sg][1][lane] = acc.y;
    \\    if (2u < rn) tg.y[sg][2][lane] = acc.z;
    \\    if (3u < rn) tg.y[sg][3][lane] = acc.w;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (uint(sg) < rn) {
    \\      const uint r = uint(sg);
    \\      const float v = (tg.y[0][r][lane] + tg.y[1][r][lane]) + (tg.y[2][r][lane] + tg.y[3][r][lane]);
    \\      eout[ulong(first + r0 + r) * ulong(a.hidden) + out_r] = bfloat(v);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// W2 Amortized post-sum MoE output inverse-FWHT (prefill): applies 1x inverse FWHT-128 + signs_l2 in-place on FP32 `yr`!
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_pop25_inv_fwht_yr(
    \\    device float*            yr       [[buffer(0)]],
    \\    const device float*      signs_l2 [[buffer(1)]],
    \\    constant InvFwhtYrArgs&  a        [[buffer(2)]],
    \\    uint2                    gid      [[threadgroup_position_in_grid]],
    \\    ushort                   lane     [[thread_index_in_simdgroup]])
    \\{
    \\  const uint row = gid.y, c0 = gid.x * 128u;
    \\  if (row >= a.rows) return;
    \\  device float* p = yr + ulong(row) * ulong(a.hidden) + c0;
    \\  float4 v = float4(p[lane + 0u], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
    \\  fwht128_simd4(v, lane);
    \\  const device float* sl = signs_l2 + c0;
    \\  p[lane +  0u] = v.x * sl[lane +  0u];
    \\  p[lane + 32u] = v.y * sl[lane + 32u];
    \\  p[lane + 64u] = v.z * sl[lane + 64u];
    \\  p[lane + 96u] = v.w * sl[lane + 96u];
    \\}
    \\
    \\// W2 Amortized post-sum MoE output combine + single inverse-FWHT (decode):
    \\// Sums topk rotated expert partials in Kimi 8-group tree order -> 1x FWHT-128 + signs_l2 -> BF16 out (into dead x_rot)!
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_pop25_combine_inv_fwht(
    \\    const device bfloat*      eout     [[buffer(0)]],
    \\    const device uint*        where    [[buffer(1)]],
    \\    const device uint*        ids      [[buffer(2)]],
    \\    const device float*       signs_l2 [[buffer(3)]],
    \\    device bfloat*            out_bf16 [[buffer(4)]],
    \\    constant CombInvFwhtArgs& a        [[buffer(5)]],
    \\    uint2                     gid      [[threadgroup_position_in_grid]],
    \\    ushort                    lane     [[thread_index_in_simdgroup]])
    \\{
    \\  const uint row = gid.y, c0 = gid.x * 128u;
    \\  if (row >= a.rows) return;
    \\  float4 part[8];
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < 8u; ++g) part[g] = float4(0.0f);
    \\  for (uint k = 0u; k < a.topk; ++k) {
    \\    const uint pos = where[row * a.topk + k];
    \\    if (pos == 0xFFFFFFFFu) continue;
    \\    const uint grp = ids[row * a.topk + k] / a.per_group;
    \\    const device bfloat* src = eout + ulong(pos) * ulong(a.hidden) + c0;
    \\    part[grp] += float4(float(src[lane + 0u]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
    \\  }
    \\  for (uint w = 8u; w > 1u; w >>= 1u) {
    \\    for (uint i = 0u; i < (w >> 1u); ++i) part[i] = part[2u * i] + part[2u * i + 1u];
    \\  }
    \\  float4 v = part[0];
    \\  fwht128_simd4(v, lane);
    \\  const device float* sl = signs_l2 + c0;
    \\  device bfloat* dst = out_bf16 + ulong(row) * ulong(a.hidden) + c0;
    \\  dst[lane +  0u] = bfloat(v.x * sl[lane +  0u]);
    \\  dst[lane + 32u] = bfloat(v.y * sl[lane + 32u]);
    \\  dst[lane + 64u] = bfloat(v.z * sl[lane + 64u]);
    \\  dst[lane + 96u] = bfloat(v.w * sl[lane + 96u]);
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
    pinned: bool = false,
    kind: proto.SlotKind = .triple,
    layer: u16 = 0,
    expert: u16 = 0,
    last_touch_step: u64 = 0,
    last_touch_ns: u64 = 0,
    pin_until_step: u64 = 0,
};

const SwapJob = struct {
    layer: u16,
    expert: u16,
    staging_slot: u32,
    victim_slot: u32, // invalid if filling a free active slot
    kind: proto.SlotKind = .triple,
    ok: bool = false,
    has_ptrs: bool = false,
    ptrs: ExpertPtrs = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 },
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

pub fn fillCptLut12I8(dst: []i8) void {
    std.debug.assert(dst.len == 4096);
    for (0..4096) |s| {
        const st16: u16 = @as(u16, @intCast(s)) << 4;
        dst[s] = sioq.cptEvalI8(st16);
    }
}

/// Exact v0.9.3/v0.9.6 SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8 = 2) 64-byte E4M3 Gaussian LUT
/// matching sioq_math.c:SIOQ_CPT_LUT_FP8 and dsv41_sioq_cpt.cu:CPT_LUT_FP8 bit-for-bit.
pub const CPT_LUT_FP8_E4M3: [64]u8 = .{
    0xDD, 0xDC, 0xDA, 0xDA, 0xD9, 0xD8, 0xD8, 0xD7,
    0xD6, 0xD5, 0xD5, 0xD4, 0xD3, 0xD2, 0xD2, 0xD1,
    0xD1, 0xD0, 0xCF, 0xCE, 0xCD, 0xCB, 0xCA, 0xC9,
    0xC8, 0xC6, 0xC4, 0xC2, 0xBE, 0xBA, 0xB2, 0x00,
    0x32, 0x3A, 0x3E, 0x42, 0x44, 0x46, 0x48, 0x49,
    0x4A, 0x4B, 0x4D, 0x4E, 0x4F, 0x50, 0x51, 0x51,
    0x52, 0x52, 0x53, 0x54, 0x55, 0x55, 0x56, 0x57,
    0x58, 0x58, 0x59, 0x5A, 0x5A, 0x5C, 0x5D, 0x00,
};

pub fn cptFp8ToF32(b: u8) f32 {
    if (b == 0) return 0.0;
    const s: u32 = @as(u32, b & 0x80) << 24;
    const em: u32 = @as(u32, b & 0x7F) + (@as(u32, 120) << 3);
    return @bitCast(s | (em << 20));
}

pub fn cptEvalFp8F32(state16: u16) f32 {
    const p1: u32 = (@as(u32, state16) *% 0x9E3779B1 +% 0x243F6A88) >> 27;
    const p2: u32 = (@as(u32, state16) *% 0x85EBCA77 +% 0xB7E15162) >> 27;
    return cptFp8ToF32(CPT_LUT_FP8_E4M3[p1 + p2]);
}

pub fn fillCptLut12Fp8(dst: []f16) void {
    std.debug.assert(dst.len == 4096);
    for (0..4096) |s| {
        const st16: u16 = @as(u16, @intCast(s)) << 4;
        dst[s] = @floatCast(cptEvalFp8F32(st16));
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

fn slotPtrsFor(pool_gpu_addr: u64, layout: proto.SlabLayout, slot: u32, kind: proto.SlotKind, use_e8m0_lut: bool) ExpertPtrs {
    if (use_e8m0_lut) {
        const base = pool_gpu_addr + @as(u64, slotByteOffsetLut(layout, slot));
        if (kind == .down) {
            return .{
                .w1p = 0,
                .w1s = 0,
                .w3p = 0,
                .w3s = 0,
                .w2p = base,
                .w2s = (base + e8m0_lut.SLAB_WEIGHT_BYTES) | 1,
            };
        }
        const s1 = base;
        const s3 = base + e8m0_lut.SLAB_BYTES_LUT;
        const s2 = base + 2 * e8m0_lut.SLAB_BYTES_LUT;
        return .{
            .w1p = s1,
            .w1s = (s1 + e8m0_lut.SLAB_WEIGHT_BYTES) | 1,
            .w3p = s3,
            .w3s = (s3 + e8m0_lut.SLAB_WEIGHT_BYTES) | 1,
            .w2p = s2,
            .w2s = (s2 + e8m0_lut.SLAB_WEIGHT_BYTES) | 1,
        };
    }
    const base = pool_gpu_addr + @as(u64, layout.slotByteOffset(slot));
    if (kind == .down) {
        return .{
            .w1p = 0,
            .w1s = 0,
            .w3p = 0,
            .w3s = 0,
            .w2p = base,
            .w2s = base + OFF_W2S_REL,
        };
    }
    return .{
        .w1p = base + OFF_W1P,
        .w1s = base + OFF_W1S,
        .w3p = base + OFF_W3P,
        .w3s = base + OFF_W3S,
        .w2p = base + OFF_W2P,
        .w2s = base + OFF_W2S,
    };
}

fn slotByteOffsetLut(l: proto.SlabLayout, slot: u32) usize {
    if (slot < l.triple_active) {
        return @as(usize, slot) * e8m0_lut.TRIPLE_SLAB_BYTES_LUT;
    }
    const triple_bytes = @as(usize, l.triple_active) * e8m0_lut.TRIPLE_SLAB_BYTES_LUT;
    if (slot < l.active_slots) {
        return triple_bytes + @as(usize, slot - l.triple_active) * e8m0_lut.SLAB_BYTES_LUT;
    }
    const down_bytes = @as(usize, l.down_active) * e8m0_lut.SLAB_BYTES_LUT;
    const st_stride: usize = if (l.staging_kind == .triple) e8m0_lut.TRIPLE_SLAB_BYTES_LUT else e8m0_lut.SLAB_BYTES_LUT;
    return triple_bytes + down_bytes + @as(usize, slot - l.active_slots) * st_stride;
}

fn poolBytesLut(l: proto.SlabLayout) usize {
    const st_stride: usize = if (l.staging_kind == .triple) e8m0_lut.TRIPLE_SLAB_BYTES_LUT else e8m0_lut.SLAB_BYTES_LUT;
    return @as(usize, l.triple_active) * e8m0_lut.TRIPLE_SLAB_BYTES_LUT +
        @as(usize, l.down_active) * e8m0_lut.SLAB_BYTES_LUT +
        @as(usize, l.staging) * st_stride;
}

pub fn parseHotSplitEnv() proto.HotSplit {
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_HOT_SPLIT") orelse return .hybrid21;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "triple") or std.ascii.eqlIgnoreCase(s, "full")) return .triple;
    if (std.ascii.eqlIgnoreCase(s, "down") or std.ascii.eqlIgnoreCase(s, "w2")) return .down;
    return .hybrid21;
}

fn parseModeEnv() Mode {
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_MODE") orelse return .adaptive;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "cold") or std.mem.eql(u8, s, "0")) return .off;
    if (std.ascii.eqlIgnoreCase(s, "pinned")) return .pinned;
    if (std.ascii.eqlIgnoreCase(s, "static") or std.ascii.eqlIgnoreCase(s, "hot")) return .static;
    return .adaptive;
}

fn parseCommitModeEnv() CommitMode {
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_COMMIT") orelse return .async;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "prefill_sync")) return .prefill_sync;
    return .async;
}

fn parseBoolEnv(name: [*:0]const u8, default_val: bool) bool {
    const raw = std.c.getenv(name) orelse return default_val;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "no") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return default_val;
}

fn parsePinPctEnv(mode: Mode) u32 {
    if (mode == .pinned or mode == .static) return 100;
    const raw = std.c.getenv("TF_DSV41_DYNAMOE_PIN_PCT") orelse return 70;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const v = std.fmt.parseInt(u32, s, 10) catch return 70;
    return @min(v, 100);
}

pub const AUTO_TRUNK_AND_HEADROOM_GIB: u64 = 36;
pub const AUTO_HOT_GIB_CAP: u64 = 256;

pub fn computeAutoHotGib(ws_gib: u64, cold_gib: u64) u64 {
    const reserve_gib = cold_gib +| AUTO_TRUNK_AND_HEADROOM_GIB;
    return @min(ws_gib -| reserve_gib, AUTO_HOT_GIB_CAP);
}

pub fn parseHotGibStr(raw_opt: ?[]const u8, ws_gib: u64, cold_gib: u64) !u64 {
    if (raw_opt) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0 and !std.ascii.eqlIgnoreCase(s, "auto")) {
            return std.fmt.parseInt(u64, s, 10) catch {
                if (!@import("builtin").is_test) std.log.err("dsv41 metal sioq-dynamoe: invalid TF_DSV41_DYNAMOE_HOT_GIB='{s}' (expected whole integer GiB or 'auto')", .{s});
                return error.InvalidHotGib;
            };
        }
    }
    return computeAutoHotGib(ws_gib, cold_gib);
}

fn parseHotGibEnv(device: mtl.Device, cold_total_bytes: u64, ws_gib_out: ?*u64) !u64 {
    const ws_gib = device.maxWorkingSet() >> 30;
    if (ws_gib_out) |p| p.* = ws_gib;
    const cold_gib = (cold_total_bytes + ((@as(u64, 1) << 30) - 1)) >> 30;
    const raw_opt: ?[]const u8 = if (std.c.getenv("TF_DSV41_DYNAMOE_HOT_GIB")) |raw| std.mem.span(raw) else null;
    return parseHotGibStr(raw_opt, ws_gib, cold_gib);
}

pub const CptNaxChoice = enum { none, i8, bf };

pub fn selectCptNaxTiled(can_i8: bool, can_bf: bool) CptNaxChoice {
    if (can_bf) return .bf;
    if (can_i8) return .i8;
    return .none;
}

pub fn isSupportedRateQ4(rate_q4: u32) bool {
    return rate_q4 >= 8 and rate_q4 <= 16 and rate_q4 != 15;
}

/// Even-only rate_q4 set accepted in `SIOQ_TIER_MIXED_EXPERT_BANK (14)` banks: `{4, 6, 8, 10, 12}`.
pub fn isSupportedMixedRateQ4(rate_q4: u32) bool {
    return switch (rate_q4) {
        4, 6, 8, 10, 12 => true,
        else => false,
    };
}

/// Exact packed trellis data bytes for one expert of shape `(rows, cols)` at quarter-step `rate_q4`.
pub fn expectedExpertDataBytes(rows: u32, cols: u32, rate_q4: u32) u64 {
    return (@as(u64, rows) / 32) * @as(u64, cols) * @as(u64, rate_q4);
}

/// Minimum exact trellis scale bytes for one expert of shape `(rows, cols)` under `scale_mode`.
pub fn expectedExpertScaleBytes(rows: u32, cols: u32, scale_mode: u32) !u64 {
    if ((rows & 127) != 0 or (cols & 127) != 0) return error.BadExpertShape;
    const tr_cnt: u64 = rows / 128;
    const tc_cnt: u64 = cols / 128;
    return switch (scale_mode) {
        @backingInt(sioq.ScaleMode.tile128_fp16) => tr_cnt * tc_cnt * 2,
        @backingInt(sioq.ScaleMode.trellis_g128_f16) => @as(u64, rows) * tc_cnt * 2,
        @backingInt(sioq.ScaleMode.trellis_row_u4_g128) => @as(u64, rows) * (2 + ((tc_cnt + 1) >> 1)),
        else => error.Unsupported,
    };
}

/// Fail-closed parser & validator for `SIOQ_TIER_MIXED_EXPERT_BANK (14)` per-expert aux table
/// (`sioq_expert_tier_entry_t[num_experts]`, 32 B/entry), ported from `sioq_dynamoe_cuda.zig`.
pub fn parseMixedExpertAux(
    gpa: std.mem.Allocator,
    aux_raw: []const u8,
    num_experts: u32,
    ep_lo: u32,
    ep_len: u32,
    rows: u32,
    cols: u32,
    layer_cb: u32,
    scale_mode: u32,
    td_data_bytes: u64,
    td_scale_bytes: u64,
) ![]sioq.ExpertTierEntry {
    const entry_sz = @sizeOf(sioq.ExpertTierEntry);
    const want_aux_bytes = std.math.mul(usize, num_experts, entry_sz) catch return error.BadSioqHeader;
    if (num_experts == 0 or ep_len == 0 or aux_raw.len != want_aux_bytes) return error.BadSioqHeader;
    if (@as(u64, ep_lo) + @as(u64, ep_len) > num_experts) return error.BadExpertShape;

    const min_scale = try expectedExpertScaleBytes(rows, cols, scale_mode);
    const out = try gpa.alloc(sioq.ExpertTierEntry, ep_len);
    errdefer gpa.free(out);

    for (0..ep_len) |loc| {
        const global_e: u32 = ep_lo + @as(u32, @intCast(loc));
        var ent: sioq.ExpertTierEntry = undefined;
        @memcpy(std.mem.asBytes(&ent), aux_raw[@as(usize, global_e) * entry_sz ..][0..entry_sz]);
        if (ent.expert_id != global_e) return error.BadSioqHeader;
        if (ent.sub_tier != @backingInt(sioq.Tier.trellis_i8)) return error.Unsupported;
        if (!isSupportedMixedRateQ4(ent.rate_q4)) return error.Unsupported;
        if (ent.codebook != layer_cb) return error.Unsupported;
        if ((ent.data_rel_off & 127) != 0) return error.BadSioqHeader;
        const want_data = expectedExpertDataBytes(rows, cols, ent.rate_q4);
        if (@as(u64, ent.data_bytes) != want_data) return error.BadSioqHeader;
        const data_end = std.math.add(u64, ent.data_rel_off, ent.data_bytes) catch return error.BadSioqHeader;
        if (data_end > td_data_bytes) return error.BadSioqHeader;
        if ((ent.scale_rel_off & 1) != 0 or @as(u64, ent.scale_bytes) < min_scale) return error.BadSioqHeader;
        const scale_end = std.math.add(u64, ent.scale_rel_off, ent.scale_bytes) catch return error.BadSioqHeader;
        if (scale_end > td_scale_bytes) return error.BadSioqHeader;
        out[loc] = ent;
    }
    return out;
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
    hot_split: proto.HotSplit = .hybrid21,
    slab_layout: proto.SlabLayout = .{},
    commit_mode: CommitMode = .async,
    freeze: bool = false,
    /// When false (default, P14 exllamav3 #764 / ds41-gufo E105), prefill bursts never update decode EWMA/streaks
    /// or trigger promotions/evictions. Opt in via TF_DSV41_DYNAMOE_PREFILL_PROMOTE=1.
    prefill_promote: bool = false,
    pin_pct: u32 = 70,
    pinned_slots: u32 = 0,
    has_sensitivity: bool = false,
    layer_psi: [MAX_LAYERS]f32 = @splat(1.0),
    dump_tally_path: ?[:0]u8 = null,
    expert_routed_total: []u64 = &.{},

    // Cold POP25 SIOQ0001 shards (zero-copy mmap -> MTLBuffer)
    cold_shards: []ColdShard,
    cold_weights_sha256: [32]u8,
    cold_source_sha256: [32]u8 = @splat(0),
    cold_total_bytes: u64,
    layers: []LayerViews,
    signs_buf: mtl.Buffer,
    mixed_meta_buf: mtl.Buffer,
    cpt_lut12: mtl.Buffer,
    cpt_lut12_fp8: mtl.Buffer,
    cpt_lut12_i8: mtl.Buffer,

    // Scratch buffers for cold POP25 forward (pre-sized to prompt chunk rows; retired buffers kept alive until deinit)
    x_rot: mtl.Buffer,
    act_rot: mtl.Buffer,
    cpt_tiles: mtl.Buffer,
    iota_buf: mtl.Buffer,
    scratch_max_rows: u32,
    retired_scratch: std.ArrayList(mtl.Buffer) = .empty,

    // Routing tally buffer [num_layers * num_experts] u32
    tally_buf: mtl.Buffer,

    // Compiled Metal 4.1 POP25 + MMA + NAX + tally pipelines
    p_fwht_x: mtl.Pipeline,
    p_inv_fwht_yr: mtl.Pipeline,
    p_combine_inv_fwht: mtl.Pipeline,
    p_cpt_tiles: ?mtl.Pipeline = null,
    p_up: mtl.Pipeline,
    p_up_mma: mtl.Pipeline,
    p_up_nax: ?mtl.Pipeline = null,
    p_up_nax64: ?mtl.Pipeline = null,
    p_up_nax128_i8: ?mtl.Pipeline = null,
    p_up_nax_bf64: ?mtl.Pipeline = null,
    p_up_dec_s32: ?mtl.Pipeline = null,
    p_up_dec_s32_f16: ?mtl.Pipeline = null,
    p_down: mtl.Pipeline,
    p_down_mma: mtl.Pipeline,
    p_down_nax: ?mtl.Pipeline = null,
    p_down_nax64: ?mtl.Pipeline = null,
    p_down_nax128_i8: ?mtl.Pipeline = null,
    p_down_nax_h64: ?mtl.Pipeline = null,
    p_down_dec_s32: ?mtl.Pipeline = null,
    p_down_dec_s32_f16: ?mtl.Pipeline = null,
    use_cpt_nax: bool = false,
    use_cpt_nax_i8: bool = false,
    use_cpt_nax_bf64: bool = false,
    use_cpt_s32: bool = true,
    use_w2_amort: bool = true,
    p_tally: mtl.Pipeline,

    // Hot lossless MXFP4 SIOQHI01 companion + single fixed wired MTLBuffer pool
    hi_files: [MAX_LAYERS]HiLayerFile = @splat(.{}),
    has_hi: bool = false,
    use_e8m0_lut: bool = false,
    overflow_scale_bufs: std.ArrayList(mtl.Buffer) = .empty,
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
    engram_busy: std.atomic.Value(bool) = .init(false),
    workers: [2]?std.Thread = .{ null, null },
    max_prom_per_step: usize = 8,
    q_lock: SpinLock = .{},
    req_q: [Q_CAP]SwapJob = undefined,
    req_head: usize = 0,
    req_tail: usize = 0,
    done_q: [Q_CAP]SwapJob = undefined,
    done_head: usize = 0,
    done_tail: usize = 0,
    free_staging: [STAGING_SLOTS]u32 = undefined,
    free_staging_len: u32 = 0,

    // Stats & Soft-LRU / SIQPROF2 state
    lru_cfg: proto.SoftLruConfig = proto.SoftLruConfig.stepOnly(),
    proto_bank: ?proto.ProtoBank = null,
    last_prompt_sketch: [proto.SKETCH_DIM]f32 = @splat(0.0),
    has_prompt_sketch: bool = false,
    chosen_hot_gib: u64 = 0,
    ws_gib_at_boot: u64 = 0,
    stats_verbose: bool = false,
    logged_step64: bool = false,
    step: u64 = 0,
    total_routed: u64 = 0,
    total_hits: u64 = 0,
    first64_routed: u64 = 0,
    first64_hits: u64 = 0,
    layer_routed: [MAX_LAYERS]u64 = @splat(0),
    layer_hits: [MAX_LAYERS]u64 = @splat(0),
    first64_layer_routed: [MAX_LAYERS]u64 = @splat(0),
    first64_layer_hits: [MAX_LAYERS]u64 = @splat(0),
    promotions: u64 = 0,
    evictions: u64 = 0,
    soft_lru_evictions: u64 = 0,
    proto_switch_hits: u64 = 0,
    proto_preloads: u64 = 0,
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
        const hdr0 = try validateColdShardHeader(map0.bytes[0..map0.size], 0, null);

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
            _ = try validateColdShardHeader(mf.bytes[0..mf.size], @intCast(si), &hdr0);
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

        var mixed_meta_host: ?[]MixedExpertMeta = null;
        defer if (mixed_meta_host) |mm| a.free(mm);
        const total_meta_entries: usize = @as(usize, c.layers) * 3 * @as(usize, c.experts);

        const desc_sz = @sizeOf(sioq.TensorDesc);
        const table_end = hdr0.tensor_table_offset + @as(u64, hdr0.tensor_count) * desc_sz;
        if (table_end > cold_shards[0].file.size) return error.BadSioqHeader;
        for (0..hdr0.tensor_count) |ti| {
            var d: sioq.TensorDesc = undefined;
            const doff: usize = @intCast(hdr0.tensor_table_offset + @as(u64, ti) * desc_sz);
            @memcpy(std.mem.asBytes(&d), cold_shards[0].file.bytes[doff..][0..desc_sz]);
            const lp = parseLayerAndProj(d.nameSlice()) orelse continue;
            if (lp.layer >= c.layers) continue;
            const is_trellis = (d.tier == @backingInt(sioq.Tier.trellis_i8));
            const is_mixed = (d.tier == @backingInt(sioq.Tier.mixed_expert_bank));
            const is_prq = (d.tier == @backingInt(sioq.Tier.prq_i8));
            if (!is_trellis and !is_mixed and !is_prq) return error.Unsupported;
            if (d.rotation != SIOQ_ROT_H128 and d.rotation != SIOQ_ROT_NONE) return error.Unsupported;
            if (is_trellis or is_mixed) {
                if (d.codebook != @backingInt(sioq.Codebook.pop25) and
                    d.codebook != @backingInt(sioq.Codebook.cpt_i8) and
                    d.codebook != @backingInt(sioq.Codebook.cpt_fp8))
                    return error.Unsupported;
                if (d.scale_mode != @backingInt(sioq.ScaleMode.tile128_fp16) and
                    d.scale_mode != @backingInt(sioq.ScaleMode.trellis_g128_f16) and
                    d.scale_mode != @backingInt(sioq.ScaleMode.trellis_row_u4_g128))
                    return error.Unsupported;
                if (d.state_bits != 12 and d.state_bits != 16) return error.Unsupported;
                if (is_trellis and !isSupportedRateQ4(d.rate_q4)) {
                    std.log.err("dsv41 metal sioq-dynamoe: unsupported cold rate_q4={d} on layer {d} proj {d} (supported: 8..14, 16)", .{ d.rate_q4, lp.layer, lp.proj });
                    return error.Unsupported;
                }
            } else {
                if (d.scale_mode != @backingInt(sioq.ScaleMode.hi_row_f16)) return error.Unsupported;
            }
            if (d.shard_index >= n_shards or d.num_experts != c.experts) return error.BadSioqHeader;
            const want_rows: u32 = if (lp.proj == 2) c.hidden else c.expert_width;
            const want_cols: u32 = if (lp.proj == 2) c.expert_width else c.hidden;
            if (d.rows != want_rows or d.cols != want_cols) return error.BadExpertShape;

            var min_r: u16 = if (is_prq and d.rate_q4 == 0) 8 else d.rate_q4;
            var max_r: u16 = min_r;
            var sum_r: u64 = @as(u64, min_r) * @as(u64, d.num_experts);
            var all_fast: bool = (is_trellis and isFastCptRate(min_r));
            const meta_base: u32 = @intCast((@as(usize, lp.layer) * 3 + @as(usize, lp.proj)) * @as(usize, c.experts));
            if (is_mixed) {
                if ((hdr0.flags & sioq.HdrFlags.PER_EXPERT_TIER) == 0) return error.BadSioqHeader;
                const want_aux: u64 = @as(u64, d.num_experts) * @sizeOf(sioq.ExpertTierEntry);
                if (d.aux_bytes != want_aux) return error.BadSioqHeader;
                const aux_end = std.math.add(u64, d.aux_offset, d.aux_bytes) catch return error.BadSioqHeader;
                if (aux_end > cold_shards[d.shard_index].file.size) return error.BadSioqHeader;
                const aux_raw = cold_shards[d.shard_index].file.bytes[@intCast(d.aux_offset)..@intCast(aux_end)];
                const entries = try parseMixedExpertAux(a, aux_raw, d.num_experts, 0, d.num_experts, d.rows, d.cols, d.codebook, d.scale_mode, d.data_bytes, d.scale_bytes);
                defer a.free(entries);
                if (mixed_meta_host == null) {
                    const mm = try a.alloc(MixedExpertMeta, total_meta_entries);
                    @memset(mm, .{ .data_rel_off = 0, .scale_rel_off = 0, .rate_q4 = 0, .pad0 = 0 });
                    mixed_meta_host = mm;
                }
                const mm = mixed_meta_host.?;
                min_r = std.math.maxInt(u16);
                max_r = 0;
                sum_r = 0;
                all_fast = true;
                for (entries, 0..) |ent, ei| {
                    mm[@as(usize, meta_base) + ei] = .{
                        .data_rel_off = ent.data_rel_off,
                        .scale_rel_off = ent.scale_rel_off,
                        .rate_q4 = ent.rate_q4,
                        .pad0 = 0,
                    };
                    min_r = @min(min_r, ent.rate_q4);
                    max_r = @max(max_r, ent.rate_q4);
                    sum_r += ent.rate_q4;
                    if (!isFastCptRate(ent.rate_q4)) all_fast = false;
                }
            }

            const tv = TensorView{
                .shard_idx = d.shard_index,
                .data_off = @intCast(d.data_offset),
                .scale_off = @intCast(d.scale_offset),
                .per_expert_data = if (is_mixed) 0 else @intCast(d.data_bytes / d.num_experts),
                .per_expert_scale = if (is_mixed) 0 else @intCast(d.scale_bytes / d.num_experts),
                .tier = d.tier,
                .scale_mode = d.scale_mode,
                .codebook = d.codebook,
                .rotation = d.rotation,
                .tensor_flags = d.reserved[0],
                .rate_q4 = if (is_mixed) min_r else (if (is_prq and d.rate_q4 == 0) 8 else d.rate_q4),
                .state_bits = d.state_bits,
                .rot_seed_left = d.rot_seed_left,
                .rot_seed_right = d.rot_seed_right,
                .min_rate_q4 = min_r,
                .max_rate_q4 = max_r,
                .sum_rate_q4 = sum_r,
                .all_fast_cpt = all_fast,
                .meta_base = if (is_mixed) meta_base else 0,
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
            if (isTrellisOrMixed(layer_views[li].w1.tier) and w1_rot) {
                fillSigns(layer_views[li].w1.rot_seed_left, signs_f32[cur..][0..c.expert_width]);
            } else {
                @memset(signs_f32[cur..][0..c.expert_width], 1.0);
            }
            cur += c.expert_width;

            layer_views[li].signs_l_w3_off = cur * @sizeOf(f32);
            if (isTrellisOrMixed(layer_views[li].w3.tier) and w3_rot) {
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
            if (isTrellisOrMixed(layer_views[li].w2.tier) and w2_rot) {
                fillSigns(layer_views[li].w2.rot_seed_left, signs_f32[cur..][0..c.hidden]);
            } else {
                @memset(signs_f32[cur..][0..c.hidden], 1.0);
            }
        }

        const mixed_meta_bytes: usize = if (mixed_meta_host) |mm| mm.len * @sizeOf(MixedExpertMeta) else 64;
        const mixed_meta_buf = try device.buffer(mixed_meta_bytes, mtl.ResourceOptions.shared);
        errdefer mixed_meta_buf.deinit();
        if (mixed_meta_host) |mm| {
            @memcpy(mixed_meta_buf.contents()[0..mixed_meta_bytes], std.mem.sliceAsBytes(mm));
        } else {
            @memset(mixed_meta_buf.contents()[0..mixed_meta_bytes], 0);
        }

        // 4. Scratch, CPT_LUT12 (8 KiB f16 I8 + 8 KiB f16 FP8 + 4 KiB i8), and telemetry buffers
        const cpt_lut12 = try device.buffer(4096 * @sizeOf(f16), mtl.ResourceOptions.shared);
        errdefer cpt_lut12.deinit();
        fillCptLut12(cpt_lut12.slice(f16, 4096));
        const cpt_lut12_fp8 = try device.buffer(4096 * @sizeOf(f16), mtl.ResourceOptions.shared);
        errdefer cpt_lut12_fp8.deinit();
        fillCptLut12Fp8(cpt_lut12_fp8.slice(f16, 4096));
        const cpt_lut12_i8 = try device.buffer(4096, mtl.ResourceOptions.shared);
        errdefer cpt_lut12_i8.deinit();
        fillCptLut12I8(cpt_lut12_i8.slice(i8, 4096));

        const init_rows: u32 = blk: {
            var r: u32 = 4096;
            if (std.c.getenv("TF_DSV41_PROMPT_CHUNK")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (std.fmt.parseInt(u32, s, 10)) |v| {
                    if (v >= 256 and v <= 16384 and (v % 64) == 0) r = @max(r, v);
                } else |_| {}
            }
            break :blk r;
        };
        const x_rot = try device.buffer(@as(usize, init_rows) * c.hidden * 2, mtl.ResourceOptions.private);
        errdefer x_rot.deinit();
        const act_rot = try device.buffer(@as(usize, init_rows) * c.topk * c.expert_width * 2, mtl.ResourceOptions.private);
        errdefer act_rot.deinit();
        const init_max_tiles: usize = (@as(usize, init_rows) * c.topk) / 64 + @min(c.experts, init_rows * c.topk) + 1;
        const cpt_tiles = try device.buffer(init_max_tiles * 16, mtl.ResourceOptions.private);
        errdefer cpt_tiles.deinit();
        const iota_buf = try device.buffer(@as(usize, init_rows) * @sizeOf(u32), mtl.ResourceOptions.shared);
        errdefer iota_buf.deinit();
        for (iota_buf.slice(u32, init_rows), 0..) |*v, i| v.* = @intCast(i);
        const tally_bytes = @as(usize, c.layers) * c.experts * @sizeOf(u32);
        const tally_buf = try device.buffer(@max(tally_bytes, 256), mtl.ResourceOptions.shared);
        errdefer tally_buf.deinit();
        @memset(tally_buf.contents()[0..tally_bytes], 0);

        // 5. Compile Metal 4.1 POP25 + MMA + tally pipelines
        const lib = try mtl.Library.fromSource(device, metal_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const p_fwht_x = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_fwht_x", false);
        errdefer p_fwht_x.deinit();
        const p_inv_fwht_yr = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_inv_fwht_yr", false);
        errdefer p_inv_fwht_yr.deinit();
        const p_combine_inv_fwht = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_combine_inv_fwht", false);
        errdefer p_combine_inv_fwht.deinit();
        const p_up = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up", false);
        errdefer p_up.deinit();
        const p_up_mma = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up_mma", false);
        errdefer p_up_mma.deinit();
        const p_down = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down", false);
        errdefer p_down.deinit();
        const p_down_mma = try mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down_mma", false);
        errdefer p_down_mma.deinit();
        const p_up_nax: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up_nax", false) catch null;
        errdefer if (p_up_nax) |p| p.deinit();
        const p_up_nax64: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_up_nax64", false) catch null;
        errdefer if (p_up_nax64) |p| p.deinit();
        const p_down_nax: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down_nax", false) catch null;
        errdefer if (p_down_nax) |p| p.deinit();
        const p_down_nax64: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_pop25_down_nax64", false) catch null;
        errdefer if (p_down_nax64) |p| p.deinit();
        const p_up_nax128_i8: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_up_nax128_i8", false) catch null;
        errdefer if (p_up_nax128_i8) |p| p.deinit();
        const p_down_nax128_i8: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_down_nax128_i8", false) catch null;
        errdefer if (p_down_nax128_i8) |p| p.deinit();
        const p_cpt_tiles: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_tiles", false) catch null;
        errdefer if (p_cpt_tiles) |p| p.deinit();
        const p_up_nax_bf64: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_up_nax_bf64", false) catch null;
        errdefer if (p_up_nax_bf64) |p| p.deinit();
        const p_down_nax_h64: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_down_nax_h64", false) catch null;
        errdefer if (p_down_nax_h64) |p| p.deinit();
        const p_up_dec_s32: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_up_dec_s32", false) catch null;
        errdefer if (p_up_dec_s32) |p| p.deinit();
        const p_up_dec_s32_f16: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_up_dec_s32_f16", false) catch null;
        errdefer if (p_up_dec_s32_f16) |p| p.deinit();
        const p_down_dec_s32: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_down_dec_s32", false) catch null;
        errdefer if (p_down_dec_s32) |p| p.deinit();
        const p_down_dec_s32_f16: ?mtl.Pipeline = mtl.Pipeline.init(device, lib, "tf_dsv41_cpt_down_dec_s32_f16", false) catch null;
        errdefer if (p_down_dec_s32_f16) |p| p.deinit();
        const cpt_nax_env: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_CPT_NAX") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        };
        const cpt_nax_i8_env: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_CPT_NAX_I8") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        };
        const cpt_nax_bf64_env: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_CPT_NAX_BF64") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        };
        const cpt_s32_env: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_CPT_S32") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        };
        const w2_amort_env: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_W2_AMORT") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        };
        const use_cpt_nax = cpt_nax_env and p_up_nax != null and p_down_nax != null;
        const use_cpt_nax_i8 = use_cpt_nax and cpt_nax_i8_env and p_cpt_tiles != null and p_up_nax128_i8 != null and p_down_nax128_i8 != null;
        const use_cpt_nax_bf64 = use_cpt_nax and cpt_nax_bf64_env and p_cpt_tiles != null and p_up_nax_bf64 != null and p_down_nax_h64 != null;
        const use_cpt_s32 = cpt_s32_env and p_up_dec_s32 != null and p_down_dec_s32 != null;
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
            .hot_split = parseHotSplitEnv(),
            .cold_shards = cold_shards,
            .cold_weights_sha256 = hdr0.weights_sha256,
            .cold_source_sha256 = hdr0.source_sha256,
            .cold_total_bytes = total_cold,
            .layers = layer_views,
            .signs_buf = signs_buf,
            .mixed_meta_buf = mixed_meta_buf,
            .cpt_lut12 = cpt_lut12,
            .cpt_lut12_fp8 = cpt_lut12_fp8,
            .cpt_lut12_i8 = cpt_lut12_i8,
            .x_rot = x_rot,
            .act_rot = act_rot,
            .cpt_tiles = cpt_tiles,
            .iota_buf = iota_buf,
            .scratch_max_rows = init_rows,
            .tally_buf = tally_buf,
            .p_fwht_x = p_fwht_x,
            .p_inv_fwht_yr = p_inv_fwht_yr,
            .p_combine_inv_fwht = p_combine_inv_fwht,
            .p_cpt_tiles = p_cpt_tiles,
            .p_up = p_up,
            .p_up_mma = p_up_mma,
            .p_up_nax = p_up_nax,
            .p_up_nax64 = p_up_nax64,
            .p_up_nax128_i8 = p_up_nax128_i8,
            .p_up_nax_bf64 = p_up_nax_bf64,
            .p_up_dec_s32 = p_up_dec_s32,
            .p_up_dec_s32_f16 = p_up_dec_s32_f16,
            .p_down = p_down,
            .p_down_mma = p_down_mma,
            .p_down_nax = p_down_nax,
            .p_down_nax64 = p_down_nax64,
            .p_down_nax128_i8 = p_down_nax128_i8,
            .p_down_nax_h64 = p_down_nax_h64,
            .p_down_dec_s32 = p_down_dec_s32,
            .p_down_dec_s32_f16 = p_down_dec_s32_f16,
            .use_cpt_nax = use_cpt_nax,
            .use_cpt_nax_i8 = use_cpt_nax_i8,
            .use_cpt_nax_bf64 = use_cpt_nax_bf64,
            .use_cpt_s32 = use_cpt_s32,
            .use_w2_amort = w2_amort_env,
            .p_tally = p_tally,
            .commit_mode = parseCommitModeEnv(),
            .freeze = parseBoolEnv("TF_DSV41_DYNAMOE_FREEZE", false),
            .prefill_promote = parseBoolEnv("TF_DSV41_DYNAMOE_PREFILL_PROMOTE", false),
            .pin_pct = parsePinPctEnv(parseModeEnv()),
            .dump_tally_path = if (std.c.getenv("TF_DSV41_DYNAMOE_DUMP_TALLY")) |raw| blk: {
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                break :blk if (s.len > 0) try a.dupeSentinel(u8, s, 0) else null;
            } else null,
            .ws_gib_at_boot = device.maxWorkingSet() >> 30,
            .stats_verbose = parseBoolEnv("TF_DSV41_DYNAMOE_STATS", false),
        };
        if (dm.dump_tally_path != null) {
            dm.expert_routed_total = try a.alloc(u64, @as(usize, c.layers) * c.experts);
            @memset(dm.expert_routed_total, 0);
        }

        // 6. Optional SIOQHI01 hot lossless MXFP4 companion + fixed wired MTLBuffer pool
        if (dm.mode != .off) {
            try dm.initHotCompanion(dir, model_layers);
        }

        var sum_rq4: u64 = 0;
        var min_w1: u32 = std.math.maxInt(u32);
        var max_w1: u32 = 0;
        var min_w3: u32 = std.math.maxInt(u32);
        var max_w3: u32 = 0;
        var min_w2: u32 = std.math.maxInt(u32);
        var max_w2: u32 = 0;
        for (dm.layers) |lv| {
            sum_rq4 += lv.w1.sum_rate_q4 + lv.w3.sum_rate_q4 + lv.w2.sum_rate_q4;
            min_w1 = @min(min_w1, lv.w1.min_rate_q4);
            max_w1 = @max(max_w1, lv.w1.max_rate_q4);
            min_w3 = @min(min_w3, lv.w3.min_rate_q4);
            max_w3 = @max(max_w3, lv.w3.max_rate_q4);
            min_w2 = @min(min_w2, lv.w2.min_rate_q4);
            max_w2 = @max(max_w2, lv.w2.max_rate_q4);
        }
        const mean_bpw: f64 = @as(f64, @floatFromInt(sum_rq4)) / (12.0 * @as(f64, @floatFromInt(dm.layers.len)) * @as(f64, @floatFromInt(dm.num_experts)));

        const any_mixed_tier = for (dm.layers) |lv| {
            if (lv.w1.tier == @backingInt(sioq.Tier.mixed_expert_bank) or
                lv.w3.tier == @backingInt(sioq.Tier.mixed_expert_bank) or
                lv.w2.tier == @backingInt(sioq.Tier.mixed_expert_bank)) break true;
        } else false;
        const cold_codec: []const u8 = if (dm.layers[0].w1.tier == @backingInt(sioq.Tier.prq_i8))
            "PRQ-I8"
        else if (dm.layers[0].w1.codebook == @backingInt(sioq.Codebook.cpt_fp8))
            (if (any_mixed_tier) (if (!hasRotation(dm.layers[0].w1)) "MixedK-CPT-FP8/CurveTQ" else "MixedK-CPT-FP8") else (if (!hasRotation(dm.layers[0].w1)) "CPT-FP8/CurveTQ" else "CPT-FP8"))
        else if (dm.layers[0].w1.codebook == @backingInt(sioq.Codebook.cpt_i8))
            (if (any_mixed_tier) (if (!hasRotation(dm.layers[0].w1)) "MixedK-CPT-I8/CurveTQ" else "MixedK-CPT-I8") else (if (!hasRotation(dm.layers[0].w1)) "CPT-I8/CurveTQ" else "CPT-I8"))
        else if (!hasRotation(dm.layers[0].w1))
            "POP25/CurveTQ"
        else
            "POP25";
        std.log.info(
            "dsv41 sioq-dynamoe: cold {s} ({d} shards, {d} MiB zero-copy, mean_bpw={d:.2}, rate_q4 w1={d}..{d} w3={d}..{d} w2={d}..{d}, state={d}b, prefill={s}) | ws={d} GiB -> hot_gib={d} GiB mode={s} split={s} ({d} triple + {d} down + {d} staging, {d} MiB fixed pool)",
            .{
                cold_codec,
                dm.cold_shards.len,
                dm.cold_total_bytes >> 20,
                mean_bpw,
                min_w1,
                max_w1,
                min_w3,
                max_w3,
                min_w2,
                max_w2,
                dm.layers[0].w1.state_bits,
                if (dm.use_cpt_nax_bf64 and !hasRotation(dm.layers[0].w1)) "NAX-BF64-TILES" else if (dm.use_cpt_nax_i8 and !hasRotation(dm.layers[0].w1) and dm.layers[0].w1.codebook == @backingInt(sioq.Codebook.cpt_i8)) "NAX-BK128-I8-TILES" else if (dm.use_cpt_nax) (if (dm.p_up_nax64 != null and !hasRotation(dm.layers[0].w1)) "NAX-64x64x32" else "NAX-32x64x32") else "SIMD-16x32",
                dm.ws_gib_at_boot,
                dm.chosen_hot_gib,
                @tagName(dm.mode),
                @tagName(dm.hot_split),
                dm.slab_layout.triple_active,
                dm.slab_layout.down_active,
                dm.slab_layout.staging,
                dm.slab_layout.pool_bytes >> 20,
            },
        );
        return dm;
    }

    fn initHotCompanion(dm: *DynaMoE, dir: []const u8, model_layers: []weights_mod.Layer) !void {
        const hot_gib = try parseHotGibEnv(dm.device, dm.cold_total_bytes, &dm.ws_gib_at_boot);
        dm.chosen_hot_gib = hot_gib;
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
            const hdr = validateHiHeaderFd(fd, dm.cold_weights_sha256, dm.cold_source_sha256) catch |err| {
                _ = posix_c.close(fd);
                return err;
            };
            if (hdr.hot_tier != @backingInt(sioq.Tier.mxfp4) or
                hdr.companion_kind != @backingInt(sioq.HiCompanionKind.full_replace) or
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

        // Allocate ONE fixed wired MTLBuffer hot pool (16 KiB-aligned zero-fragmentation slabs)
        const layout = proto.computeSlabLayout(
            hot_gib,
            n_total,
            dm.num_layers,
            MIN_LAYER_FLOOR,
            dm.hot_split,
            dm.mode == .adaptive,
            STAGING_SLOTS,
        );
        if (layout.active_slots < dm.num_layers) {
            dm.mode = .off;
            dm.has_hi = false;
            return;
        }
        dm.slab_layout = layout;
        dm.use_e8m0_lut = e8m0_lut.enabled();
        const staging: u32 = layout.staging;
        dm.total_slots = layout.total_slots;
        dm.active_slots = layout.active_slots;
        dm.slots = try dm.a.alloc(PoolSlot, dm.total_slots);
        @memset(dm.slots, .{});

        const alloc_pool_bytes: usize = if (dm.use_e8m0_lut) poolBytesLut(layout) else layout.pool_bytes;
        const pool_buf = try dm.device.buffer(alloc_pool_bytes, mtl.ResourceOptions.shared);
        dm.hot_pool = pool_buf;
        dm.hot_pool_gpu_addr = pool_buf.gpuAddress();
        if (dm.use_e8m0_lut and !@import("builtin").is_test) {
            const saved_bytes = layout.pool_bytes -| alloc_pool_bytes;
            std.log.info(
                "dsv41 metal sioq-dynamoe e8m0_lut: pool {d:.2} GiB (saved {d:.2} GiB / {d:.1} MiB wired vs {d:.2} GiB raw across {d} triple + {d} down + {d} staging slots)",
                .{
                    @as(f64, @floatFromInt(alloc_pool_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(saved_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(saved_bytes)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(layout.pool_bytes)) / (1024.0 * 1024.0 * 1024.0),
                    layout.triple_active,
                    layout.down_active,
                    layout.staging,
                },
            );
        }

        for (0..staging) |i| {
            dm.free_staging[i] = dm.active_slots + @as(u32, @intCast(i));
        }
        dm.free_staging_len = staging;

        // Pre-warm top-sensitivity experts across all layers (guaranteed MIN_LAYER_FLOOR per layer)
        try dm.prewarmPool(model_layers);

        // Start async F_NOCACHE pread worker thread(s) in adaptive mode (engram_busy + IOPOL_UTILITY + 256KiB chunks prevent Engram stalls)
        dm.max_prom_per_step = blk: {
            const raw = std.c.getenv("TF_DSV41_DYNAMOE_MAX_PROM") orelse break :blk 8;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const v = std.fmt.parseInt(usize, s, 10) catch 8;
            break :blk @max(@as(usize, 1), @min(@as(usize, 8), v));
        };
        if (dm.mode == .adaptive and staging > 0) {
            const n_workers: usize = blk: {
                const raw = std.c.getenv("TF_DSV41_DYNAMOE_WORKERS") orelse break :blk 2;
                const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                const v = std.fmt.parseInt(usize, s, 10) catch 2;
                break :blk @max(@as(usize, 1), @min(dm.workers.len, v));
            };
            for (0..n_workers) |wi| {
                dm.workers[wi] = try std.Thread.spawn(.{}, workerMain, .{dm});
            }
        }
    }

    fn loadSensitivity(dm: *DynaMoE, dir: []const u8) void {
        const sp = std.fmt.allocPrintSentinel(dm.a, "{s}/sensitivity.siqsens", .{dir}, 0) catch return;
        defer dm.a.free(sp);
        const fd = posix_c.open(sp, O_RDONLY);
        if (fd < 0) {
            if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: sensitivity.siqsens missing in {s}; falling back to uniform 1.0 sensitivity (Turn-1 hot-hit share will be suboptimal)", .{dir});
            return;
        }
        defer _ = posix_c.close(fd);
        var hdr_buf: [64]u8 = undefined;
        if (posix_c.pread(fd, &hdr_buf, hdr_buf.len, 0) != hdr_buf.len) {
            if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: failed reading sensitivity.siqsens header in {s}; falling back to uniform 1.0", .{dir});
            return;
        }
        const hdr = validateSensHeader(&hdr_buf) catch |e| {
            if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: invalid sensitivity.siqsens ({t}) in {s}; falling back to uniform 1.0", .{ e, dir });
            return;
        };
        if (hdr.num_model_layers != dm.num_layers or hdr.num_experts != dm.num_experts) {
            if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: sensitivity.siqsens shape mismatch ({d}x{d} vs {d}x{d}); falling back to uniform 1.0", .{ hdr.num_model_layers, hdr.num_experts, dm.num_layers, dm.num_experts });
            return;
        }
        var psi_tmp: [MAX_LAYERS]f32 = @splat(1.0);
        const psi_bytes = std.mem.sliceAsBytes(psi_tmp[0..dm.num_layers]);
        if (posix_c.pread(fd, psi_bytes.ptr, psi_bytes.len, @intCast(hdr.data_offset)) != @as(isize, @intCast(psi_bytes.len))) {
            if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: failed reading layer_psi from sensitivity.siqsens; falling back to uniform 1.0", .{});
            return;
        }
        const bytes = std.mem.sliceAsBytes(dm.sens_score);
        // SPEC.md §7.3: data_offset holds [L] FP32 layer_psi followed by [L][E] FP32 expert sensitivities.
        const exp_off: i64 = @intCast(hdr.data_offset + @as(u64, dm.num_layers) * @sizeOf(f32));
        if (posix_c.pread(fd, bytes.ptr, bytes.len, exp_off) != @as(isize, @intCast(bytes.len))) {
            @memset(dm.sens_score, 1.0);
            if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: failed reading expert_sens from sensitivity.siqsens; falling back to uniform 1.0", .{});
            return;
        }
        for (0..dm.num_layers) |li| {
            dm.layer_psi[li] = if (std.math.isFinite(psi_tmp[li]) and psi_tmp[li] > 0.0) psi_tmp[li] else 1.0;
        }
        dm.has_sensitivity = true;
    }

    fn preadExact(fd: c_int, dst: [*]u8, len: usize, foff: i64) bool {
        var off: usize = 0;
        while (off < len) {
            const nr = posix_c.pread(fd, dst + off, len - off, foff + @as(i64, @intCast(off)));
            if (nr <= 0) return false;
            off += @intCast(nr);
        }
        return true;
    }

    fn preadChunked(dm: *DynaMoE, fd: c_int, dst: [*]u8, len: usize, foff: i64) bool {
        const chunk_bytes: usize = 256 * 1024;
        var off: usize = 0;
        while (off < len) {
            while (dm.engram_busy.load(.acquire) and !dm.stop_flag.load(.acquire)) {
                _ = posix_c.usleep(100);
            }
            if (dm.stop_flag.load(.acquire)) return false;
            const want = @min(chunk_bytes, len - off);
            const nr = posix_c.pread(fd, dst + off, want, foff + @as(i64, @intCast(off)));
            if (nr != @as(isize, @intCast(want))) return false;
            off += want;
        }
        return true;
    }

    fn allocOverflowRawScale(dm: *DynaMoE, raw_scales: []const u8) !u64 {
        const buf = try dm.device.buffer(raw_scales.len, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        @memcpy(buf.contents()[0..raw_scales.len], raw_scales);
        dm.q_lock.lock();
        defer dm.q_lock.unlock();
        try dm.overflow_scale_bufs.append(dm.a, buf);
        return buf.gpuAddress();
    }

    fn loadMatLut(dm: *DynaMoE, fd: c_int, base_foff: u64, w_off: usize, s_off: usize, dst_sub: [*]u8, dst_gpu_base: u64, scratch: []u8, chunked: bool) ?u64 {
        const w_ok = if (chunked)
            dm.preadChunked(fd, dst_sub, e8m0_lut.SLAB_WEIGHT_BYTES, @intCast(base_foff + w_off))
        else
            preadExact(fd, dst_sub, e8m0_lut.SLAB_WEIGHT_BYTES, @intCast(base_foff + w_off));
        if (!w_ok) return null;
        const s_ok = if (chunked)
            dm.preadChunked(fd, scratch.ptr, e8m0_lut.SLAB_SCALE_RAW_BYTES, @intCast(base_foff + s_off))
        else
            preadExact(fd, scratch.ptr, e8m0_lut.SLAB_SCALE_RAW_BYTES, @intCast(base_foff + s_off));
        if (!s_ok) return null;
        const lut_dst = dst_sub[e8m0_lut.SLAB_WEIGHT_BYTES..e8m0_lut.SLAB_BYTES_LUT];
        _ = e8m0_lut.encode(scratch[0..e8m0_lut.SLAB_SCALE_RAW_BYTES], lut_dst, e8m0_lut.SLAB_LUT_MAX_ESC) catch |err| switch (err) {
            error.EscapeOverflow => {
                return dm.allocOverflowRawScale(scratch[0..e8m0_lut.SLAB_SCALE_RAW_BYTES]) catch null;
            },
            else => return null,
        };
        return (dst_gpu_base + e8m0_lut.SLAB_WEIGHT_BYTES) | 1;
    }

    fn loadSlotLut(dm: *DynaMoE, hf: HiLayerFile, ei: usize, slot: u32, kind: proto.SlotKind, scratch: []u8, chunked: bool) ?ExpertPtrs {
        const pool_ptr = dm.hot_pool.?.contents();
        const slot_off = slotByteOffsetLut(dm.slab_layout, slot);
        const dst = pool_ptr + slot_off;
        const gpu_base = dm.hot_pool_gpu_addr + @as(u64, slot_off);
        const base_foff = hf.payload_offset + @as(u64, ei) * hf.expert_stride;
        if (kind == .down) {
            const w2s_addr = dm.loadMatLut(hf.fd, base_foff, OFF_W2P, OFF_W2S, dst, gpu_base, scratch, chunked) orelse return null;
            return .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = gpu_base, .w2s = w2s_addr };
        }
        const s1_off: usize = 0;
        const s3_off: usize = e8m0_lut.SLAB_BYTES_LUT;
        const s2_off: usize = 2 * e8m0_lut.SLAB_BYTES_LUT;
        const w1s_addr = dm.loadMatLut(hf.fd, base_foff, OFF_W1P, OFF_W1S, dst + s1_off, gpu_base + s1_off, scratch, chunked) orelse return null;
        const w3s_addr = dm.loadMatLut(hf.fd, base_foff, OFF_W3P, OFF_W3S, dst + s3_off, gpu_base + s3_off, scratch, chunked) orelse return null;
        const w2s_addr = dm.loadMatLut(hf.fd, base_foff, OFF_W2P, OFF_W2S, dst + s2_off, gpu_base + s2_off, scratch, chunked) orelse return null;
        return .{
            .w1p = gpu_base + s1_off,
            .w1s = w1s_addr,
            .w3p = gpu_base + s3_off,
            .w3s = w3s_addr,
            .w2p = gpu_base + s2_off,
            .w2s = w2s_addr,
        };
    }

    fn prewarmPool(dm: *DynaMoE, model_layers: []weights_mod.Layer) !void {
        const pool_ptr = dm.hot_pool.?.contents();
        const picks = try proto.selectGlobalPrewarm(
            dm.a,
            dm.num_layers,
            dm.num_experts,
            dm.active_slots,
            MIN_LAYER_FLOOR,
            dm.layer_psi[0..dm.num_layers],
            dm.sens_score,
            dm.pin_pct,
        );
        defer dm.a.free(picks);

        const n_fill = @min(picks.len, dm.active_slots);
        if (dm.use_e8m0_lut) {
            const loaded_ptrs = try dm.a.alloc(?ExpertPtrs, n_fill);
            defer dm.a.free(loaded_ptrs);
            @memset(loaded_ptrs, null);

            const n_threads = @min(@as(usize, 8), @max(@as(usize, 1), std.Thread.getCpuCount() catch 1));
            var cursor = std.atomic.Value(usize).init(0);
            const WorkerCtx = struct {
                dm: *DynaMoE,
                picks: []const proto.PrewarmPick,
                out: []?ExpertPtrs,
                cursor: *std.atomic.Value(usize),
                fn run(ctx: @This()) void {
                    const scratch = ctx.dm.a.alloc(u8, e8m0_lut.SLAB_SCALE_RAW_BYTES) catch return;
                    defer ctx.dm.a.free(scratch);
                    while (true) {
                        const slot_idx = ctx.cursor.fetchAdd(1, .monotonic);
                        if (slot_idx >= ctx.out.len) break;
                        const slot: u32 = @intCast(slot_idx);
                        const pk = ctx.picks[slot_idx];
                        const kind = ctx.dm.slab_layout.slotKind(slot);
                        const hf = ctx.dm.hi_files[pk.layer];
                        ctx.out[slot_idx] = ctx.dm.loadSlotLut(hf, pk.local_slot, slot, kind, scratch, false);
                    }
                }
            };
            const wctx: WorkerCtx = .{ .dm = dm, .picks = picks, .out = loaded_ptrs, .cursor = &cursor };
            var threads: [8]?std.Thread = @splat(null);
            for (1..n_threads) |ti| {
                threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{wctx}) catch null;
            }
            WorkerCtx.run(wctx);
            for (1..n_threads) |ti| {
                if (threads[ti]) |t| t.join();
            }

            var n_pinned: u32 = 0;
            for (0..n_fill) |slot_idx| {
                const ptrs = loaded_ptrs[slot_idx] orelse {
                    dm.pread_errors += 1;
                    continue;
                };
                const next_slot: u32 = @intCast(slot_idx);
                const pk = picks[slot_idx];
                const kind = dm.slab_layout.slotKind(next_slot);
                const li: usize = pk.layer;
                const ei: usize = pk.local_slot;
                const tbl = model_layers[li].table.slice(ExpertPtrs, dm.num_experts);
                const is_pinned = pk.pinned or (kind != dm.slab_layout.staging_kind);
                dm.slots[next_slot] = .{
                    .in_use = true,
                    .pinned = is_pinned,
                    .kind = kind,
                    .layer = pk.layer,
                    .expert = pk.local_slot,
                    .last_touch_step = 0,
                    .pin_until_step = GRACE_STEPS,
                };
                dm.expert_to_slot[li * dm.num_experts + ei] = next_slot;
                dm.layer_hot_count[li] += 1;
                if (is_pinned) n_pinned += 1;
                tbl[ei] = ptrs;
            }
            dm.pinned_slots = n_pinned;
        } else {
            var next_slot: u32 = 0;
            var n_pinned: u32 = 0;
            for (picks) |pk| {
                if (next_slot >= dm.active_slots) break;
                const kind = dm.slab_layout.slotKind(next_slot);
                const li: usize = pk.layer;
                const ei: usize = pk.local_slot;
                const tbl = model_layers[li].table.slice(ExpertPtrs, dm.num_experts);
                const hf = dm.hi_files[li];
                const dst = pool_ptr + dm.slab_layout.slotByteOffset(next_slot);
                const copy_bytes: usize = if (kind == .down) proto.SLAB_BYTES else SLOT_BYTES;
                const foff: i64 = @intCast(hf.payload_offset + @as(u64, ei) * hf.expert_stride +
                    (if (kind == .down) @as(u64, OFF_W2P) else 0));
                if (posix_c.pread(hf.fd, dst, copy_bytes, foff) != @as(isize, @intCast(copy_bytes))) {
                    dm.pread_errors += 1;
                    continue;
                }
                const is_pinned = pk.pinned or (kind != dm.slab_layout.staging_kind);
                dm.slots[next_slot] = .{
                    .in_use = true,
                    .pinned = is_pinned,
                    .kind = kind,
                    .layer = pk.layer,
                    .expert = pk.local_slot,
                    .last_touch_step = 0,
                    .pin_until_step = GRACE_STEPS,
                };
                dm.expert_to_slot[li * dm.num_experts + ei] = next_slot;
                dm.layer_hot_count[li] += 1;
                if (is_pinned) n_pinned += 1;
                tbl[ei] = slotPtrsFor(dm.hot_pool_gpu_addr, dm.slab_layout, next_slot, kind, false);
                next_slot += 1;
            }
            dm.pinned_slots = n_pinned;
        }
        if (!@import("builtin").is_test) {
            var min_c: u32 = std.math.maxInt(u32);
            var max_c: u32 = 0;
            var sum_c: u32 = 0;
            for (0..dm.num_layers) |li| {
                const c = dm.layer_hot_count[li];
                min_c = @min(min_c, c);
                max_c = @max(max_c, c);
                sum_c += c;
            }
            std.log.info(
                "dsv41 metal sioq-dynamoe prewarm: {d}/{d} active slots filled ({d} pinned {d}%, {d} adaptive, per_layer={d}..{d}, siqsens={s}, e8m0_lut={s}, overflow={d})",
                .{ sum_c, dm.active_slots, dm.pinned_slots, dm.pin_pct, sum_c -| dm.pinned_slots, min_c, max_c, if (dm.has_sensitivity) "loaded" else "uniform", if (dm.use_e8m0_lut) "on" else "off", dm.overflow_scale_bufs.items.len },
            );
        }
    }

    /// Pause background DynaMoE NVMe preads during latency-critical Engram L1/L14 fetches (~1.5 ms/round).
    pub fn setEngramBusy(dm: *DynaMoE, busy: bool) void {
        dm.engram_busy.store(busy, .release);
    }

    fn workerMain(dm: *DynaMoE) void {
        // IOPOL_TYPE_DISK=0, IOPOL_SCOPE_THREAD=1, IOPOL_UTILITY=4: yield NVMe queue immediately to Engram reads.
        _ = posix_c.setiopolicy_np(0, 1, 4);
        const pool_ptr = dm.hot_pool.?.contents();
        const lut_scratch: ?[]u8 = if (dm.use_e8m0_lut) (dm.a.alloc(u8, e8m0_lut.SLAB_SCALE_RAW_BYTES) catch null) else null;
        defer if (lut_scratch) |s| dm.a.free(s);
        const chunk_bytes: usize = 256 * 1024;
        while (!dm.stop_flag.load(.acquire)) {
            if (dm.engram_busy.load(.acquire)) {
                _ = posix_c.usleep(100);
                continue;
            }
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
            var ok = true;
            if (dm.use_e8m0_lut) {
                if (lut_scratch) |sc| {
                    if (dm.loadSlotLut(hf, job.expert, job.staging_slot, job.kind, sc, true)) |ptrs| {
                        job.ptrs = ptrs;
                        job.has_ptrs = true;
                    } else {
                        ok = false;
                    }
                } else {
                    ok = false;
                }
            } else {
                const is_down = (job.kind == .down);
                const copy_bytes: usize = if (is_down) proto.SLAB_BYTES else SLOT_BYTES;
                const dst = pool_ptr + dm.slab_layout.slotByteOffset(job.staging_slot);
                const foff: i64 = @intCast(hf.payload_offset + @as(u64, job.expert) * hf.expert_stride +
                    (if (is_down) @as(u64, OFF_W2P) else 0));
                var off: usize = 0;
                while (off < copy_bytes) {
                    while (dm.engram_busy.load(.acquire) and !dm.stop_flag.load(.acquire)) {
                        _ = posix_c.usleep(100);
                    }
                    if (dm.stop_flag.load(.acquire)) {
                        ok = false;
                        break;
                    }
                    const want = @min(chunk_bytes, copy_bytes - off);
                    const nr = posix_c.pread(hf.fd, dst + off, want, foff + @as(i64, @intCast(off)));
                    if (nr != @as(isize, @intCast(want))) {
                        ok = false;
                        break;
                    }
                    off += want;
                }
            }
            job.ok = ok;

            dm.q_lock.lock();
            dm.done_q[dm.done_tail & Q_MASK] = job;
            dm.done_tail += 1;
            dm.q_lock.unlock();
        }
    }

    /// Append all zero-copy cold shards + fixed hot pool + sign/LUT/scratch/tally buffers for ResidencySet pinning.
    pub fn collectBuffers(dm: *const DynaMoE, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (dm.cold_shards) |s| try out.append(a, s.buf);
        try out.append(a, dm.signs_buf);
        try out.append(a, dm.cpt_lut12);
        try out.append(a, dm.cpt_lut12_fp8);
        try out.append(a, dm.cpt_lut12_i8);
        try out.append(a, dm.x_rot);
        try out.append(a, dm.act_rot);
        try out.append(a, dm.cpt_tiles);
        try out.append(a, dm.iota_buf);
        try out.append(a, dm.tally_buf);
        if (dm.hot_pool) |hp| try out.append(a, hp);
        for (dm.overflow_scale_bufs.items) |ob| try out.append(a, ob);
    }

    /// Ensure cold scratch buffers hold at least `rows` tokens.
    /// Pre-sized at init to max prompt chunk rows (4096..16384); if a larger call ever arrives mid-chunk,
    /// grows geometrically (`max(aligned_rows, scratch_max_rows * 2)`) and retains old buffers in
    /// `retired_scratch` until `deinit` to avoid GPU use-after-free while a CB is in flight.
    /// Because chunk sizes are bounded (`<= 16384`) and growth is strictly monotonic + geometric,
    /// at most 2–3 growths (8–12 buffers) can ever retire over process lifetime.
    pub fn ensureScratch(dm: *DynaMoE, rows: u32) !void {
        if (rows <= dm.scratch_max_rows) return;
        const aligned = std.mem.alignForward(u32, rows, 256);
        const cap = @max(aligned, dm.scratch_max_rows *| 2);
        try dm.retired_scratch.ensureUnusedCapacity(dm.a, 4);
        const new_x = try dm.device.buffer(@as(usize, cap) * dm.hidden * 2, mtl.ResourceOptions.private);
        errdefer new_x.deinit();
        const new_a = try dm.device.buffer(@as(usize, cap) * dm.topk * dm.inter * 2, mtl.ResourceOptions.private);
        errdefer new_a.deinit();
        const max_tiles: usize = (@as(usize, cap) * dm.topk) / 64 + @min(dm.num_experts, cap * dm.topk) + 1;
        const new_t = try dm.device.buffer(max_tiles * 16, mtl.ResourceOptions.private);
        errdefer new_t.deinit();
        const new_iota = try dm.device.buffer(@as(usize, cap) * @sizeOf(u32), mtl.ResourceOptions.shared);
        for (new_iota.slice(u32, cap), 0..) |*v, i| v.* = @intCast(i);
        dm.retired_scratch.appendAssumeCapacity(dm.x_rot);
        dm.retired_scratch.appendAssumeCapacity(dm.act_rot);
        dm.retired_scratch.appendAssumeCapacity(dm.cpt_tiles);
        dm.retired_scratch.appendAssumeCapacity(dm.iota_buf);
        dm.x_rot = new_x;
        dm.act_rot = new_a;
        dm.cpt_tiles = new_t;
        dm.iota_buf = new_iota;
        dm.scratch_max_rows = cap;
    }

    pub fn useColdResources(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32) void {
        const lv = &dm.layers[layer];
        var ids: [10]mtl.objc.Id = undefined;
        var n: usize = 0;
        const cand = [_]mtl.Buffer{
            dm.cold_shards[lv.w1.shard_idx].buf,
            dm.cold_shards[lv.w3.shard_idx].buf,
            dm.cold_shards[lv.w2.shard_idx].buf,
            dm.signs_buf,
            dm.cpt_lut12,
            dm.cpt_lut12_fp8,
            dm.cpt_lut12_i8,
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
        const rw = mtl.ResourceUsage.read | mtl.ResourceUsage.write;
        e.useResource(dm.x_rot, rw);
        e.useResource(dm.act_rot, rw);
        e.useResource(dm.cpt_tiles, rw);
        e.useResource(dm.iota_buf, rw);
    }

    /// True when prefill chunks should run the GPU routing tally (only if prefill promotion or tally dump is enabled).
    pub fn shouldTallyPrefill(dm: *const DynaMoE) bool {
        return (dm.has_hi and dm.mode == .adaptive and dm.prefill_promote) or dm.dump_tally_path != null;
    }

    pub fn encodeTally(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32, slots: experts_mod.Ref, nslots: experts_mod.Ref) void {
        const want_tally = (dm.has_hi and (dm.mode == .adaptive or dm.stats_verbose)) or dm.dump_tally_path != null;
        if (!want_tally or layer >= dm.num_layers) return;
        e.setPipeline(dm.p_tally);
        e.setBuffer(slots.buf, slots.off, 0);
        e.setBuffer(nslots.buf, nslots.off, 1);
        e.setBuffer(dm.tally_buf, 0, 2);
        e.setValue(TallyArgs{ .layer = layer, .experts = dm.num_experts }, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    fn isFastCptRate(r: u16) bool {
        return (r >= 8 and r <= 14) or r == 16;
    }

    /// W2: True when all active experts in `layer` are cold rotated trellis experts sharing `signs_l_w2`,
    /// allowing inverse-FWHT to be amortized ONCE after expert summation (eliminating (top_k-1)/top_k FWHTs
    /// and unlocking fast `s32` / `nax_h64` / `nax128_i8` down kernels on ROT_H128 packs!).
    pub fn canAmortizeDownRot(dm: *const DynaMoE, layer: u32, run_hot: bool) bool {
        if (!dm.use_w2_amort) return false;
        if (run_hot and dm.layer_hot_count[layer] > 0) return false;
        const lv = &dm.layers[layer];
        return isTrellisOrMixed(lv.w2.tier) and hasRotation(lv.w2);
    }

    pub fn encodeInvFwhtYr(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32, yr: experts_mod.Ref, rows: u32) void {
        const lv = &dm.layers[layer];
        e.setPipeline(dm.p_inv_fwht_yr);
        e.setBuffer(yr.buf, yr.off, 0);
        e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 1);
        e.setValue(InvFwhtYrArgs{ .rows = rows, .hidden = dm.hidden }, 2);
        e.dispatchGroups(mtl.Size.of(dm.hidden / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn encodeCombineInvFwht(
        dm: *const DynaMoE,
        e: mtl.ComputeEncoder,
        layer: u32,
        eout: experts_mod.Ref,
        route: experts_mod.Route,
        topk: u32,
        per_group: u32,
        rows: u32,
    ) void {
        const lv = &dm.layers[layer];
        e.setPipeline(dm.p_combine_inv_fwht);
        e.setBuffer(eout.buf, eout.off, 0);
        e.setBuffer(route.where.buf, route.where.off, 1);
        e.setBuffer(route.ids.buf, route.ids.off, 2);
        e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 3);
        e.setBuffer(dm.x_rot, 0, 4);
        e.setValue(CombInvFwhtArgs{ .rows = rows, .hidden = dm.hidden, .topk = topk, .per_group = per_group }, 5);
        e.dispatchGroups(mtl.Size.of(dm.hidden / 128, rows, 1), mtl.Size.of(32, 1, 1));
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
        hot_act: experts_mod.Ref,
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
            isTrellisOrMixed(lv.w1.tier) and
            isTrellisOrMixed(lv.w3.tier);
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
            .rot_l_w1 = if (isTrellisOrMixed(lv.w1.tier) and w1_rot) 1 else 0,
            .rot_l_w3 = if (isTrellisOrMixed(lv.w3.tier) and w3_rot) 1 else 0,
            .rot_r_w2 = if (w2_rot) 1 else 0,
            .state_bits_w3 = lv.w3.state_bits,
            .x_is_bf16 = if (use_bf16_x) 1 else 0,
            .max_count = 0xFFFFFFFF,
            .scale_mode_w1 = lv.w1.scale_mode,
            .scale_mode_w3 = lv.w3.scale_mode,
            .meta_base_w1 = lv.w1.meta_base,
            .meta_base_w3 = lv.w3.meta_base,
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
        const up_lut_is_fp8 = (lv.w1.codebook == @backingInt(sioq.Codebook.cpt_fp8)) or
            (lv.w1.codebook != @backingInt(sioq.Codebook.cpt_i8) and lv.w3.codebook == @backingInt(sioq.Codebook.cpt_fp8));
        const up_lut12 = if (up_lut_is_fp8) dm.cpt_lut12_fp8 else dm.cpt_lut12;
        e.setBuffer(dm.signs_buf, lv.signs_l_w1_off, 10);
        e.setBuffer(dm.signs_buf, lv.signs_l_w3_off, 11);
        e.setBuffer(dm.signs_buf, lv.signs_r_w2_off, 12);
        e.setBuffer(dm.act_rot, 0, 13);
        e.setBuffer(up_lut12, 0, 15);
        e.setBuffer(hot_act.buf, hot_act.off, 16);
        e.setBuffer(dm.mixed_meta_buf, 0, 17);
        const can_cpt12_up = !w1_rot and !w3_rot and !w2_rot and
            isTrellisOrMixed(lv.w1.tier) and isTrellisOrMixed(lv.w3.tier) and
            lv.w1.codebook == lv.w3.codebook and
            (lv.w1.codebook == @backingInt(sioq.Codebook.cpt_i8) or lv.w1.codebook == @backingInt(sioq.Codebook.cpt_fp8)) and
            lv.w1.state_bits == 12 and lv.w3.state_bits == 12 and
            lv.w1.all_fast_cpt and lv.w3.all_fast_cpt;
        const is_cpt_fp8_up = (lv.w1.codebook == @backingInt(sioq.Codebook.cpt_fp8));
        const can_s32_up = dm.use_cpt_s32 and can_cpt12_up and (!is_cpt_fp8_up or dm.p_up_dec_s32_f16 != null);
        if (can_mma) {
            if (dm.use_cpt_nax) {
                const can_bf64_up = dm.use_cpt_nax_bf64 and can_cpt12_up and use_bf16_x;
                // INT8 NAX kernel is strictly restricted to cb == 1 (CPT-I8); CPT-FP8 (cb == 2) always routes to FP16 NAX!
                const can_i8_up = dm.use_cpt_nax_i8 and !w1_rot and !w3_rot and !w2_rot and
                    lv.w1.codebook == @backingInt(sioq.Codebook.cpt_i8) and
                    lv.w3.codebook == @backingInt(sioq.Codebook.cpt_i8);
                const tiled_choice = selectCptNaxTiled(can_i8_up, can_bf64_up);
                if (tiled_choice != .none) {
                    const use_i8 = (tiled_choice == .i8);
                    const max_tiles: u32 = (rows * dm.topk) / 64 + @min(dm.num_experts, rows * dm.topk);
                    const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };
                    e.setPipeline(dm.p_cpt_tiles.?);
                    e.setBuffer(route.slots.buf, route.slots.off, 0);
                    e.setBuffer(route.nslots.buf, route.nslots.off, 1);
                    e.setBuffer(table, 0, 2);
                    e.setBuffer(dm.cpt_tiles, 0, 3);
                    e.setValue(CptTileArgs{ .experts = dm.num_experts, .max_tiles = max_tiles, .check_down = 0 }, 4);
                    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
                    if (e.dispatchType() == .concurrent) e.barrier();

                    e.setPipeline(if (use_i8) dm.p_up_nax128_i8.? else dm.p_up_nax_bf64.?);
                    e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.data_off, 0);
                    e.setBuffer(dm.cold_shards[lv.w1.shard_idx].buf, lv.w1.scale_off, 1);
                    e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.data_off, 2);
                    e.setBuffer(dm.cold_shards[lv.w3.shard_idx].buf, lv.w3.scale_off, 3);
                    if (use_bf16_x) {
                        e.setBuffer(hn2.buf, hn2.off, 4);
                    } else {
                        e.setBuffer(dm.x_rot, 0, 4);
                    }
                    e.setBuffer(dm.cpt_tiles, 0, 5);
                    e.setBuffer(route.pairs.buf, route.pairs.off, 6);
                    e.setBuffer(route.weights.buf, route.weights.off, 7);
                    e.setBuffer(dm.act_rot, 0, 8);
                    e.setValue(base_args, 9);
                    e.setBuffer(if (use_i8) dm.cpt_lut12_i8 else up_lut12, 0, 10);
                    e.setBuffer(table, 0, 11);
                    e.setBuffer(hot_act.buf, hot_act.off, 12);
                    e.setBuffer(dm.mixed_meta_buf, 0, 13);
                    e.dispatchGroups(mtl.Size.of(if (use_i8) dm.inter / 64 else dm.inter / 32, max_tiles, 1), mtl.Size.of(128, 1, 1));

                    // Rebind buffers for tail s32 / fallback dispatch below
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
                    e.setBuffer(hot_act.buf, hot_act.off, 16);
                    e.setBuffer(dm.mixed_meta_buf, 0, 17);
                } else if (dm.p_up_nax64 != null and !w1_rot and !w3_rot and !w2_rot) {
                    e.setPipeline(dm.p_up_nax64.?);
                    e.setValue(base_args, 14);
                    e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
                } else {
                    e.setPipeline(dm.p_up_nax.?);
                    e.setValue(base_args, 14);
                    e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
                }
            } else {
                e.setPipeline(dm.p_up_mma);
                e.setValue(base_args, 14);
                e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
            }
            var tail_args = base_args;
            tail_args.max_count = 7;
            if (can_s32_up) {
                if (is_cpt_fp8_up) {
                    e.setBuffer(dm.cpt_lut12_fp8, 0, 15);
                    e.setPipeline(dm.p_up_dec_s32_f16.?);
                } else {
                    e.setBuffer(dm.cpt_lut12_i8, 0, 15);
                    e.setPipeline(dm.p_up_dec_s32.?);
                }
                e.setValue(tail_args, 14);
                e.dispatchGroups(mtl.Size.of(dm.inter / 32, max_slots, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setBuffer(up_lut12, 0, 15);
                e.setPipeline(dm.p_up);
                e.setValue(tail_args, 14);
                e.dispatchGroups(mtl.Size.of(dm.inter / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
            }
        } else if (can_s32_up) {
            if (is_cpt_fp8_up) {
                e.setBuffer(dm.cpt_lut12_fp8, 0, 15);
                e.setPipeline(dm.p_up_dec_s32_f16.?);
            } else {
                e.setBuffer(dm.cpt_lut12_i8, 0, 15);
                e.setPipeline(dm.p_up_dec_s32.?);
            }
            e.setValue(base_args, 14);
            e.dispatchGroups(mtl.Size.of(dm.inter / 32, max_slots, 1), mtl.Size.of(128, 1, 1));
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
        defer_rot_l: bool,
    ) void {
        const lv = &dm.layers[layer];
        const w2_rot = hasRotation(lv.w2) and !defer_rot_l;
        const max_slots = @min(dm.num_experts, rows * dm.topk);
        const can_mma = allow_mma and rows >= 8 and isTrellisOrMixed(lv.w2.tier);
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
            .rot_l = if (isTrellisOrMixed(lv.w2.tier) and w2_rot) 1 else 0,
            .max_count = 0xFFFFFFFF,
            .scale_mode = lv.w2.scale_mode,
            .meta_base = lv.w2.meta_base,
        };
        e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.data_off, 0);
        e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.scale_off, 1);
        e.setBuffer(dm.act_rot, 0, 2);
        e.setBuffer(table, 0, 3);
        e.setBuffer(route.slots.buf, route.slots.off, 4);
        e.setBuffer(route.nslots.buf, route.nslots.off, 5);
        const is_cpt_fp8_dn = (lv.w2.codebook == @backingInt(sioq.Codebook.cpt_fp8));
        const dn_lut12 = if (is_cpt_fp8_dn) dm.cpt_lut12_fp8 else dm.cpt_lut12;
        e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 6);
        e.setBuffer(eout.buf, eout.off, 7);
        e.setBuffer(dn_lut12, 0, 9);
        e.setBuffer(dm.mixed_meta_buf, 0, 10);
        const can_cpt12_dn = !w2_rot and
            isTrellisOrMixed(lv.w2.tier) and
            (lv.w2.codebook == @backingInt(sioq.Codebook.cpt_i8) or lv.w2.codebook == @backingInt(sioq.Codebook.cpt_fp8)) and
            lv.w2.state_bits == 12 and lv.w2.all_fast_cpt;
        const can_s32_dn = dm.use_cpt_s32 and can_cpt12_dn and (!is_cpt_fp8_dn or dm.p_down_dec_s32_f16 != null);
        if (can_mma) {
            if (dm.use_cpt_nax) {
                const can_h64_dn = dm.use_cpt_nax_bf64 and can_cpt12_dn;
                // INT8 NAX kernel is strictly restricted to cb == 1 (CPT-I8); CPT-FP8 (cb == 2) always routes to FP16 NAX!
                const can_i8_dn = dm.use_cpt_nax_i8 and !w2_rot and
                    lv.w2.codebook == @backingInt(sioq.Codebook.cpt_i8);
                const tiled_choice = selectCptNaxTiled(can_i8_dn, can_h64_dn);
                if (tiled_choice != .none) {
                    const use_i8 = (tiled_choice == .i8);
                    const max_tiles: u32 = (rows * dm.topk) / 64 + @min(dm.num_experts, rows * dm.topk);
                    // Always rebuild cold down tiles checking w2p != nullptr (handles down-only & hybrid21 slots!)
                    const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };
                    e.setPipeline(dm.p_cpt_tiles.?);
                    e.setBuffer(route.slots.buf, route.slots.off, 0);
                    e.setBuffer(route.nslots.buf, route.nslots.off, 1);
                    e.setBuffer(table, 0, 2);
                    e.setBuffer(dm.cpt_tiles, 0, 3);
                    e.setValue(CptTileArgs{ .experts = dm.num_experts, .max_tiles = max_tiles, .check_down = 1 }, 4);
                    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
                    if (e.dispatchType() == .concurrent) e.barrier();

                    e.setPipeline(if (use_i8) dm.p_down_nax128_i8.? else dm.p_down_nax_h64.?);
                    e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.data_off, 0);
                    e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.scale_off, 1);
                    e.setBuffer(dm.act_rot, 0, 2);
                    e.setBuffer(dm.cpt_tiles, 0, 3);
                    e.setBuffer(eout.buf, eout.off, 4);
                    e.setValue(base_args, 5);
                    e.setBuffer(if (use_i8) dm.cpt_lut12_i8 else dn_lut12, 0, 6);
                    e.setBuffer(dm.mixed_meta_buf, 0, 7);
                    e.dispatchGroups(mtl.Size.of(dm.hidden / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));

                    // Rebind buffers for tail s32 / fallback dispatch below
                    e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.data_off, 0);
                    e.setBuffer(dm.cold_shards[lv.w2.shard_idx].buf, lv.w2.scale_off, 1);
                    e.setBuffer(dm.act_rot, 0, 2);
                    e.setBuffer(table, 0, 3);
                    e.setBuffer(route.slots.buf, route.slots.off, 4);
                    e.setBuffer(route.nslots.buf, route.nslots.off, 5);
                    e.setBuffer(dm.signs_buf, lv.signs_l_w2_off, 6);
                    e.setBuffer(eout.buf, eout.off, 7);
                    e.setBuffer(dm.mixed_meta_buf, 0, 10);
                } else if (dm.p_down_nax64 != null and !w2_rot) {
                    e.setPipeline(dm.p_down_nax64.?);
                    e.setValue(base_args, 8);
                    e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
                } else {
                    e.setPipeline(dm.p_down_nax.?);
                    e.setValue(base_args, 8);
                    e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
                }
            } else {
                e.setPipeline(dm.p_down_mma);
                e.setValue(base_args, 8);
                e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
            }
            var tail_args = base_args;
            tail_args.max_count = 7;
            if (can_s32_dn) {
                if (is_cpt_fp8_dn) {
                    e.setBuffer(dm.cpt_lut12_fp8, 0, 9);
                    e.setPipeline(dm.p_down_dec_s32_f16.?);
                } else {
                    e.setBuffer(dm.cpt_lut12_i8, 0, 9);
                    e.setPipeline(dm.p_down_dec_s32.?);
                }
                e.setValue(tail_args, 8);
                e.dispatchGroups(mtl.Size.of(dm.hidden / 32, max_slots, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setBuffer(dn_lut12, 0, 9);
                e.setPipeline(dm.p_down);
                e.setValue(tail_args, 8);
                e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
            }
        } else if (can_s32_dn) {
            if (is_cpt_fp8_dn) {
                e.setBuffer(dm.cpt_lut12_fp8, 0, 9);
                e.setPipeline(dm.p_down_dec_s32_f16.?);
            } else {
                e.setBuffer(dm.cpt_lut12_i8, 0, 9);
                e.setPipeline(dm.p_down_dec_s32.?);
            }
            e.setValue(base_args, 8);
            e.dispatchGroups(mtl.Size.of(dm.hidden / 32, max_slots, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(dm.p_down);
            e.setValue(base_args, 8);
            e.dispatchGroups(mtl.Size.of(dm.hidden / 128, max_slots, 1), mtl.Size.of(256, 1, 1));
        }
    }

    fn commitDoneJobs(dm: *DynaMoE, model_layers: []const weights_mod.Layer) void {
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

            // Check INVALID_SLOT BEFORE evicting victim_slot so duplicate completions never leak a slot.
            if (dm.expert_to_slot[idx] != INVALID_SLOT) {
                if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
                    dm.slots[job.victim_slot].pin_until_step = dm.step;
                }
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
            dm.slots[job.staging_slot] = .{
                .in_use = true,
                .pinned = false,
                .kind = job.kind,
                .layer = job.layer,
                .expert = job.expert,
                .last_touch_step = dm.step,
                .last_touch_ns = if (dm.lru_cfg.step_clock_only) 0 else proto.monotonicNs(),
                .pin_until_step = dm.step + GRACE_STEPS,
            };
            dm.expert_to_slot[idx] = job.staging_slot;
            dm.layer_hot_count[job.layer] += 1;
            const ntbl = model_layers[job.layer].table.slice(ExpertPtrs, dm.num_experts);
            ntbl[job.expert] = if (job.has_ptrs) job.ptrs else slotPtrsFor(dm.hot_pool_gpu_addr, dm.slab_layout, job.staging_slot, job.kind, dm.use_e8m0_lut);
            dm.promotions += 1;
        }
    }

    /// Called strictly AFTER `cb.wait()` (zero GPU in-flight access to `model_layers[L].table`).
    /// Commits completed async F_NOCACHE staging swaps atomically and schedules new promotions.
    pub fn stepAndCommit(dm: *DynaMoE, model_layers: []const weights_mod.Layer, is_prefill: bool) void {
        const can_adapt = (dm.has_hi and dm.mode == .adaptive and dm.hot_pool != null and !dm.freeze);
        const want_stats = (dm.has_hi and dm.stats_verbose) or dm.dump_tally_path != null;
        if (!can_adapt and !want_stats) return;

        // 1. Always commit completed background pread jobs into live GPU ExpertPtrs tables
        if (dm.has_hi and dm.mode == .adaptive and dm.hot_pool != null) {
            dm.commitDoneJobs(model_layers);
        }

        // P14 (exllamav3 #764 / ds41-gufo E105): isolate prefill bursts from decode EWMA/streak/eviction tallies
        // by default so long prefills cannot evict hot decode experts.
        const n_total: usize = @as(usize, dm.num_layers) * dm.num_experts;
        const tally: []u32 = @alignCast(std.mem.bytesAsSlice(u32, dm.tally_buf.contents()[0 .. n_total * 4]));
        if (is_prefill and !dm.prefill_promote) {
            if (dm.dump_tally_path != null and dm.expert_routed_total.len > 0) {
                for (0..n_total) |idx| {
                    dm.expert_routed_total[idx] += tally[idx];
                    tally[idx] = 0;
                }
            } else {
                @memset(tally, 0);
            }
            return;
        }

        dm.step += 1;

        // 2. Read & reset GPU routing tally, update EWMA + step-clock Soft-LRU touch, pick cold candidates
        const now_ns: u64 = if (dm.lru_cfg.step_clock_only) 0 else proto.monotonicNs();
        const decay: f32 = 0.96;

        var step_routed: u64 = 0;
        for (tally) |cnt| step_routed += cnt;
        const denom_tok: u64 = @max(@as(u64, 1), @as(u64, dm.num_layers) * dm.topk);
        const est_chunk_tokens: u64 = step_routed / denom_tok;
        const burst_thresh: u32 = @intCast(@max(@as(u64, 8), est_chunk_tokens / 64));

        const Cand = struct { layer: u16, expert: u16, score: f32 };
        var top_cands: [64]Cand = undefined;
        const step_prom_cap: usize = if (is_prefill) @min(dm.max_prom_per_step, 8) else dm.max_prom_per_step;
        const max_cands = @min(top_cands.len, step_prom_cap);
        var n_cands: usize = 0;

        for (0..dm.num_layers) |li| {
            const base = li * dm.num_experts;
            const psi = dm.layer_psi[li];
            for (0..dm.num_experts) |ei| {
                const idx = base + ei;
                const cnt = tally[idx];
                tally[idx] = 0;
                if (dm.expert_routed_total.len > 0) dm.expert_routed_total[idx] += cnt;
                if (dm.ewma.len > 0) {
                    const damped: f32 = if (cnt == 0)
                        0.0
                    else if (is_prefill and cnt > 4)
                        2.0 + @sqrt(@as(f32, @floatFromInt(cnt)))
                    else
                        @as(f32, @floatFromInt(cnt));
                    dm.ewma[idx] = dm.ewma[idx] * decay + damped;
                }

                if (cnt > 0) {
                    dm.total_routed += cnt;
                    dm.layer_routed[li] += cnt;
                    if (dm.step <= 64) {
                        dm.first64_routed += cnt;
                        dm.first64_layer_routed[li] += cnt;
                    }
                    const slot = if (dm.expert_to_slot.len > 0) dm.expert_to_slot[idx] else INVALID_SLOT;
                    if (slot != INVALID_SLOT) {
                        dm.total_hits += cnt;
                        dm.layer_hits[li] += cnt;
                        if (dm.step <= 64) {
                            dm.first64_hits += cnt;
                            dm.first64_layer_hits[li] += cnt;
                        }
                        dm.slots[slot].last_touch_step = dm.step;
                        dm.slots[slot].last_touch_ns = now_ns;
                        dm.hit_streak[idx] = 0;
                    } else if (can_adapt and !dm.inflight[idx]) {
                        dm.hit_streak[idx] +|= 1;
                        const prefill_burst = is_prefill and cnt >= burst_thresh;
                        // 2-hit filter suppresses 1-off decode noise; prefill burst bypasses only for high-tally experts
                        if (dm.hit_streak[idx] >= 2 or prefill_burst) {
                            const sc = dm.ewma[idx] * psi * dm.sens_score[idx];
                            if (n_cands < max_cands) {
                                top_cands[n_cands] = .{ .layer = @intCast(li), .expert = @intCast(ei), .score = sc };
                                n_cands += 1;
                            } else {
                                var min_i: usize = 0;
                                for (1..max_cands) |ci| if (top_cands[ci].score < top_cands[min_i].score) {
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

        if (!dm.logged_step64 and dm.step >= 64 and dm.first64_routed > 0) {
            dm.logged_step64 = true;
            dm.logHitStats("first64", dm.first64_hits, dm.first64_routed, &dm.first64_layer_hits, &dm.first64_layer_routed);
        } else if (dm.stats_verbose and (dm.step & 255) == 0 and dm.total_routed > 0) {
            dm.logHitStats("steady", dm.total_hits, dm.total_routed, &dm.layer_hits, &dm.layer_routed);
        }

        if (!can_adapt) return;

        // Update SIQPROF2 domain prototype bank with live EWMA distribution
        if (dm.proto_bank) |*pb| {
            if (dm.has_prompt_sketch and (is_prefill or (dm.step & 31) == 0)) {
                _ = pb.updateFromScores(&dm.last_prompt_sketch, dm.ewma, dm.ewma, null, now_ns);
            }
        }

        // 3. Schedule promotions strictly inside non-pinned adaptive ring (30% by default) with 1.5x hysteresis & MIN_LAYER_FLOOR
        var scheduled: usize = 0;
        for (top_cands[0..n_cands]) |cand| {
            if (scheduled >= step_prom_cap or dm.free_staging_len == 0) break;
            var best_victim: u32 = INVALID_SLOT;
            var best_vscore: f32 = std.math.inf(f32);
            var best_stale: bool = false;
            for (0..dm.total_slots) |si| {
                const s = dm.slots[si];
                if (!s.in_use or s.pinned or s.kind != dm.slab_layout.staging_kind or dm.step < s.pin_until_step or s.last_touch_step == dm.step) continue;
                if (dm.layer_hot_count[s.layer] <= MIN_LAYER_FLOOR) continue;
                const vidx = @as(usize, s.layer) * dm.num_experts + s.expert;
                const idle_steps = dm.step -| s.last_touch_step;
                const idle_ns = now_ns -| s.last_touch_ns;
                const stale = proto.isStale(idle_steps, idle_ns, dm.lru_cfg);
                const mult = proto.staleMult(idle_steps, idle_ns, dm.lru_cfg);
                const vsc = dm.ewma[vidx] * dm.layer_psi[s.layer] * dm.sens_score[vidx] * mult;
                if (vsc < best_vscore) {
                    best_vscore = vsc;
                    best_victim = @intCast(si);
                    best_stale = stale;
                }
            }
            if (best_victim == INVALID_SLOT) break;
            if (!best_stale and cand.score < best_vscore * 1.5) continue;
            if (best_stale) dm.soft_lru_evictions += 1;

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
                    .kind = dm.slab_layout.staging_kind,
                };
                dm.req_tail += 1;
                scheduled += 1;
            } else {
                dm.inflight[cidx] = false;
                dm.free_staging[dm.free_staging_len] = st_slot;
                dm.free_staging_len += 1;
            }
            dm.q_lock.unlock();
        }

        // COMMIT=prefill_sync: drain prefill burst synchronously before decode token 0
        if (is_prefill and dm.commit_mode == .prefill_sync and scheduled > 0) {
            var waited: usize = 0;
            while (waited < 4000) : (waited += 1) {
                dm.commitDoneJobs(model_layers);
                dm.q_lock.lock();
                const empty = (dm.req_head == dm.req_tail) and (dm.done_head == dm.done_tail);
                dm.q_lock.unlock();
                if (empty) {
                    var any_inflight = false;
                    for (dm.inflight) |inf| if (inf) {
                        any_inflight = true;
                        break;
                    };
                    if (!any_inflight) break;
                }
                _ = posix_c.usleep(250);
            }
            dm.commitDoneJobs(model_layers);
        }
    }

    fn logHitStats(
        dm: *const DynaMoE,
        tag: []const u8,
        hits: u64,
        routed: u64,
        l_hits: *const [MAX_LAYERS]u64,
        l_routed: *const [MAX_LAYERS]u64,
    ) void {
        if (routed == 0) return;
        const pct = 100.0 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(routed));
        var min_p: f64 = 100.0;
        var max_p: f64 = 0.0;
        var min_l: u32 = 0;
        var max_l: u32 = 0;
        for (0..dm.num_layers) |li| {
            if (l_routed[li] == 0) continue;
            const lp = 100.0 * @as(f64, @floatFromInt(l_hits[li])) / @as(f64, @floatFromInt(l_routed[li]));
            if (lp < min_p) {
                min_p = lp;
                min_l = @intCast(li);
            }
            if (lp > max_p) {
                max_p = lp;
                max_l = @intCast(li);
            }
        }
        std.log.info(
            "dsv41 metal sioq-dynamoe [{s}] step={d} hot_hit={d:.1}% ({d}/{d}) per_layer=[L{d}:{d:.1}%..L{d}:{d:.1}%] prom={d} evict={d} soft_lru={d} proto_hits={d} proto_preloads={d} err={d}",
            .{ tag, dm.step, pct, hits, routed, min_l, min_p, max_l, max_p, dm.promotions, dm.evictions, dm.soft_lru_evictions, dm.proto_switch_hits, dm.proto_preloads, dm.pread_errors },
        );
    }

    pub fn deinit(dm: *DynaMoE) void {
        dm.stop_flag.store(true, .release);
        for (&dm.workers) |*w| {
            if (w.*) |t| {
                t.join();
                w.* = null;
            }
        }
        if (dm.first64_routed > 0 and !dm.logged_step64) {
            dm.logHitStats("first64", dm.first64_hits, dm.first64_routed, &dm.first64_layer_hits, &dm.first64_layer_routed);
        }
        if (dm.total_routed > 0) {
            dm.logHitStats("summary", dm.total_hits, dm.total_routed, &dm.layer_hits, &dm.layer_routed);
        }
        if (dm.dump_tally_path) |dp| {
            if (dm.expert_routed_total.len > 0) {
                const fd = posix_c.open(dp.ptr, O_WRONLY_CREAT_TRUNC, @as(c_uint, 0o644));
                if (fd >= 0) {
                    const raw = std.mem.sliceAsBytes(dm.expert_routed_total);
                    var off: usize = 0;
                    while (off < raw.len) {
                        const nw = posix_c.write(fd, raw.ptr + off, raw.len - off);
                        if (nw <= 0) break;
                        off += @intCast(nw);
                    }
                    _ = posix_c.close(fd);
                    std.log.info("dsv41 metal sioq-dynamoe: dumped {d} bytes router tallies to {s}", .{ off, dp });
                }
            }
            dm.a.free(dp);
            dm.dump_tally_path = null;
        }
        if (dm.expert_routed_total.len > 0) dm.a.free(dm.expert_routed_total);
        if (dm.proto_bank) |*pb| pb.deinit();
        for (&dm.hi_files) |*hf| {
            if (hf.fd >= 0) {
                _ = posix_c.close(hf.fd);
                hf.fd = -1;
            }
        }
        if (dm.hot_pool) |hp| hp.deinit();
        for (dm.overflow_scale_bufs.items) |ob| ob.deinit();
        dm.overflow_scale_bufs.deinit(dm.a);
        if (dm.slots.len > 0) dm.a.free(dm.slots);
        if (dm.expert_to_slot.len > 0) dm.a.free(dm.expert_to_slot);
        if (dm.sens_score.len > 0) dm.a.free(dm.sens_score);
        if (dm.ewma.len > 0) dm.a.free(dm.ewma);
        if (dm.hit_streak.len > 0) dm.a.free(dm.hit_streak);
        if (dm.inflight.len > 0) dm.a.free(dm.inflight);
        dm.p_tally.deinit();
        if (dm.p_down_dec_s32_f16) |p| p.deinit();
        if (dm.p_down_dec_s32) |p| p.deinit();
        if (dm.p_down_nax_h64) |p| p.deinit();
        if (dm.p_down_nax128_i8) |p| p.deinit();
        if (dm.p_down_nax64) |p| p.deinit();
        if (dm.p_down_nax) |p| p.deinit();
        dm.p_down_mma.deinit();
        dm.p_down.deinit();
        if (dm.p_up_dec_s32_f16) |p| p.deinit();
        if (dm.p_up_dec_s32) |p| p.deinit();
        if (dm.p_up_nax_bf64) |p| p.deinit();
        if (dm.p_up_nax128_i8) |p| p.deinit();
        if (dm.p_up_nax64) |p| p.deinit();
        if (dm.p_up_nax) |p| p.deinit();
        dm.p_up_mma.deinit();
        dm.p_up.deinit();
        if (dm.p_cpt_tiles) |p| p.deinit();
        dm.p_combine_inv_fwht.deinit();
        dm.p_inv_fwht_yr.deinit();
        dm.p_fwht_x.deinit();
        dm.tally_buf.deinit();
        for (dm.retired_scratch.items) |b| b.deinit();
        dm.retired_scratch.deinit(dm.a);
        dm.iota_buf.deinit();
        dm.cpt_tiles.deinit();
        dm.act_rot.deinit();
        dm.x_rot.deinit();
        dm.cpt_lut12_i8.deinit();
        dm.cpt_lut12_fp8.deinit();
        dm.cpt_lut12.deinit();
        dm.mixed_meta_buf.deinit();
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
    // Dynamic Metal HOT_GIB=auto sizing: ws_gib - (cold_gib + 36 GiB trunk+KV+residency margin), capped at 256 GiB.
    try std.testing.expectEqual(@as(u64, 71), try parseHotGibStr(null, 243, 136)); // 256GB Mac (243G WS) + 2.1bpw cold -> <= 225.3G residency
    try std.testing.expectEqual(@as(u64, 49), try parseHotGibStr("auto", 243, 158)); // 256GB Mac (243G WS) + 2.5bpw cold
    try std.testing.expectEqual(@as(u64, 53), try parseHotGibStr(" AUTO \n", 225, 136)); // Stock 256GB Mac (225G WS) + 2.1bpw cold
    try std.testing.expectEqual(@as(u64, 256), try parseHotGibStr("auto", 460, 136)); // 512GB Mac + 2.1bpw capped at 256
    try std.testing.expectEqual(@as(u64, 256), try parseHotGibStr(null, 460, 158)); // 512GB Mac + 2.5bpw capped at 256
    try std.testing.expectEqual(@as(u64, 0), try parseHotGibStr("auto", 140, 136)); // Tight WS saturates cleanly to 0
    try std.testing.expectEqual(@as(u64, 72), try parseHotGibStr("72", 225, 136)); // Explicit numeric override
    try std.testing.expectEqual(@as(u64, 0), try parseHotGibStr("0", 225, 136)); // Explicit disable
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("16G", 225, 136));
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("16GiB", 225, 136));
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("-4", 225, 136));
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("auto2", 225, 136));
    try std.testing.expectError(error.InvalidHotGib, parseHotGibStr("12.5", 225, 136));
    // Tiled NAX BF64/H64 primary with INT8 fallback selection matrix
    try std.testing.expectEqual(CptNaxChoice.bf, selectCptNaxTiled(true, true));
    try std.testing.expectEqual(CptNaxChoice.i8, selectCptNaxTiled(true, false));
    try std.testing.expectEqual(CptNaxChoice.bf, selectCptNaxTiled(false, true));
    try std.testing.expectEqual(CptNaxChoice.none, selectCptNaxTiled(false, false));
    try std.testing.expect(!isSupportedRateQ4(7));
    try std.testing.expect(!isSupportedRateQ4(15));
    try std.testing.expect(isSupportedRateQ4(8));
    try std.testing.expect(isSupportedRateQ4(16));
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
        13 => .{ 3, 3, 3, 4 },
        14 => .{ 3, 4, 3, 4 },
        16 => .{ 4, 4, 4, 4 },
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
            out[g * 4 + j] = if (cb == 2)
                cptEvalFp8F32(st16)
            else
                @floatFromInt(if (cb == 1) sioq.cptEvalI8(st16) else sioq.pop25EvalI8(st16));
        }
    }
}

fn cpuDecodePop25Row(sg_ptr: []const u32, lane: usize, nw: usize, s_bits: u5, out: *[128]f32) void {
    cpuDecodeTrellisRow(sg_ptr, lane, nw, s_bits, @backingInt(sioq.Codebook.pop25), out);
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
    sl[0] = 0;
    sl[1] = 0;
    sl[2] = 5;
    sl[3] = 1;
    sl[4] = 5;
    sl[5] = 2;
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = 2;
    const pairs = try dev.buffer(7 * 4, opts);
    defer pairs.deinit();
    const pa = pairs.slice(u32, 7);
    pa[0] = 0 * TOPK + 0;
    pa[1] = 1 * TOPK + 0;
    pa[2] = 2 * TOPK + 0;
    pa[3] = 3 * TOPK + 0;
    pa[4] = 4 * TOPK + 0;
    pa[5] = 0 * TOPK + 1;
    pa[6] = 2 * TOPK + 1;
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
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4_w1 = NW,
        .rate_q4_w3 = NW,
        .state_bits = SBITS,
        .limit = LIMIT,
        .per_expert_data_w1 = w_up_exp_words * 4,
        .per_expert_data_w3 = w_up_exp_words * 4,
        .per_expert_scale_w1 = s_up_exp_cnt * 2,
        .per_expert_scale_w3 = s_up_exp_cnt * 2,
    };
    enc.setBytes(std.mem.asBytes(&ua), 14);
    enc.setBuffer(cpt_lut12, 0, 15);
    enc.setBuffer(act_rot, 0, 16);
    enc.setBuffer(table, 0, 17);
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
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4 = NW,
        .state_bits = SBITS,
        .per_expert_data = w_dn_exp_words * 4,
        .per_expert_scale = s_dn_exp_cnt * 2,
    };
    enc.setBytes(std.mem.asBytes(&da), 8);
    enc.setBuffer(cpt_lut12, 0, 9);
    enc.setBuffer(table, 0, 10);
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
    sl[0] = 0;
    sl[1] = 0;
    sl[2] = ROWS;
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
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = NW,
            .rate_q4_w3 = NW,
            .state_bits = SBITS,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_words * 4,
            .per_expert_data_w3 = w_up_words * 4,
            .per_expert_scale_w1 = s_up_cnt * 2,
            .per_expert_scale_w3 = s_up_cnt * 2,
            .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
            .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
            .cb_w1 = @backingInt(sioq.Codebook.cpt_i8),
            .cb_w3 = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l_w1 = 0,
            .rot_l_w3 = 0,
            .rot_r_w2 = 0,
            .state_bits_w3 = SBITS,
        };
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setBuffer(act_rot, 0, 16);
        enc.setBuffer(table, 0, 17);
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
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = SBITS,
            .per_expert_data = w_dn_words * 4,
            .per_expert_scale = s_dn_cnt * 2,
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l = 0,
        };
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
    enc.setBuffer(table, 0, 10);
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
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = 8,
            .rate_q4_w3 = 8,
            .state_bits = 16,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_seeds * 2,
            .per_expert_data_w3 = w_up_seeds * 2,
            .per_expert_scale_w1 = N * 2,
            .per_expert_scale_w3 = N * 2,
            .tier_w1 = @backingInt(sioq.Tier.prq_i8),
            .tier_w3 = @backingInt(sioq.Tier.prq_i8),
            .cb_w1 = 0,
            .cb_w3 = 0,
            .rot_l_w1 = 0,
            .rot_l_w3 = 0,
            .rot_r_w2 = 1,
            .state_bits_w3 = 16,
        };
        enc.setBytes(std.mem.asBytes(&ua), 14);
        enc.setBuffer(cpt_lut12, 0, 15);
        enc.setBuffer(act_rot, 0, 16);
        enc.setBuffer(table, 0, 17);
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
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = 8,
            .state_bits = 16,
            .per_expert_data = w_dn_seeds * 2,
            .per_expert_scale = H * 2,
            .tier = @backingInt(sioq.Tier.prq_i8),
            .cb = 0,
            .rot_l = 0,
        };
        enc.setBytes(std.mem.asBytes(&da), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
    enc.setBuffer(table, 0, 10);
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
        sl[0] = 0;
        sl[1] = 0;
        sl[2] = cnt;
        sl[3] = 1;
        sl[4] = cnt;
        sl[5] = 5;
        sl[6] = 2;
        sl[7] = cnt + 5;
        sl[8] = 3;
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
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = NW,
            .rate_q4_w3 = NW,
            .state_bits = 12,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_exp_words * 4,
            .per_expert_data_w3 = w_up_exp_words * 4,
            .per_expert_scale_w1 = s_up_exp_cnt * 2,
            .per_expert_scale_w3 = s_up_exp_cnt * 2,
            .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
            .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
            .cb_w1 = @backingInt(sioq.Codebook.cpt_i8),
            .cb_w3 = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l_w1 = 0,
            .rot_l_w3 = 0,
            .rot_r_w2 = 0,
            .state_bits_w3 = 12,
            .x_is_bf16 = 0,
            .max_count = 0xFFFFFFFF,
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
        enc.setBuffer(act_scalar, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 3, 1), mtl.Size.of(256, 1, 1));

        var da_ref = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = 12,
            .per_expert_data = w_dn_exp_words * 4,
            .per_expert_scale = s_dn_exp_cnt * 2,
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l = 0,
            .max_count = 0xFFFFFFFF,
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
    enc.setBuffer(table, 0, 10);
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
        enc.setBuffer(act_mma, 0, 16);
        enc.setBuffer(table, 0, 17);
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
    enc.setBuffer(table, 0, 10);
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
        for (cnt + 5..cnt + 8) |pos| {
            for (0..H) |h| try std.testing.expectEqual(sentinel, got_u16[pos * H + h]);
        }
        // Scalar tail slot 1 (direct BF16 X vs fwht_x(use_rot=0)) must be 0-ULP bit-identical!
        for (cnt..cnt + 5) |pos| {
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
        sl[0] = 0;
        sl[1] = 0;
        sl[2] = cnt;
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
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = NW,
            .rate_q4_w3 = NW,
            .state_bits = 16,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_exp_words * 4,
            .per_expert_data_w3 = w_up_exp_words * 4,
            .per_expert_scale_w1 = s_up_exp_cnt * 2,
            .per_expert_scale_w3 = s_up_exp_cnt * 2,
            .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
            .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
            .cb_w1 = @backingInt(sioq.Codebook.pop25),
            .cb_w3 = @backingInt(sioq.Codebook.pop25),
            .rot_l_w1 = 1,
            .rot_l_w3 = 1,
            .rot_r_w2 = 1,
            .state_bits_w3 = 16,
            .x_is_bf16 = 0,
            .max_count = 0xFFFFFFFF,
        };
        const da = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = 16,
            .per_expert_data = w_dn_exp_words * 4,
            .per_expert_scale = s_dn_exp_cnt * 2,
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.pop25),
            .rot_l = 1,
            .max_count = 0xFFFFFFFF,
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
        enc.setBuffer(act_scalar, 0, 16);
        enc.setBuffer(table, 0, 17);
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
    enc.setBuffer(table, 0, 10);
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
        enc.setBuffer(act_mma, 0, 16);
        enc.setBuffer(table, 0, 17);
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
    enc.setBuffer(table, 0, 10);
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

test "dsv41 sioq_dynamoe GPU parity: W2 amortized inv-FWHT + W3 rates 14/16 + G128_F16 scale_mode=16" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, metal_source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();
    const p_dn_s32 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_dec_s32", false);
    defer p_dn_s32.deinit();
    const p_comb = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_combine_inv_fwht", false);
    defer p_comb.deinit();
    const p_yr = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_inv_fwht_yr", false);
    defer p_yr.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 4;
    const TOPK: u32 = 4;
    const ROWS: u32 = 3;
    const opts = mtl.ResourceOptions.shared;

    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));
    const cpt_lut12_i8 = try dev.buffer(4096, opts);
    defer cpt_lut12_i8.deinit();
    fillCptLut12I8(cpt_lut12_i8.slice(i8, 4096));

    const signs_l2 = try dev.buffer(H * 4, opts);
    defer signs_l2.deinit();
    fillSigns(0x55AA_7711, signs_l2.slice(f32, H));

    const act_rot = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_rot.deinit();
    const eout_ref = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_ref.deinit();
    const eout_rot = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_rot.deinit();
    const out_comb = try dev.buffer(ROWS * H * 2, opts);
    defer out_comb.deinit();
    const yr_buf = try dev.buffer(ROWS * H * 4, opts);
    defer yr_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xC703_2026);
    const rand = prng.random();
    for (act_rot.slice(f16, ROWS * TOPK * N)) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 0.5);

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    @memset(table.contents()[0 .. E * @sizeOf(ExpertPtrs)], 0);

    const slots = try dev.buffer(E * 3 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, E * 3);
    for (0..E) |ei| {
        sl[3 * ei + 0] = @intCast(ei);
        sl[3 * ei + 1] = @intCast(ei * ROWS);
        sl[3 * ei + 2] = ROWS;
    }
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = E;

    const where = try dev.buffer(ROWS * TOPK * 4, opts);
    defer where.deinit();
    const ids = try dev.buffer(ROWS * TOPK * 4, opts);
    defer ids.deinit();
    for (0..ROWS) |r| {
        for (0..TOPK) |k| {
            where.slice(u32, ROWS * TOPK)[r * TOPK + k] = @intCast(k * ROWS + r);
            ids.slice(u32, ROWS * TOPK)[r * TOPK + k] = @intCast(k);
        }
    }

    for ([_]u32{ 14, 16 }) |nw| {
        const sg_words: usize = @as(usize, nw) * 32;
        const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
        const s_g128_cnt: usize = @as(usize, H) * (N / 128); // scale_mode = 16 (G128_F16)

        const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
        defer w2_buf.deinit();
        const s2_buf = try dev.buffer(E * s_g128_cnt * 2, opts);
        defer s2_buf.deinit();
        for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);
        for (s2_buf.slice(f16, E * s_g128_cnt)) |*x| x.* = @floatCast(0.002 + 0.0015 * rand.float(f32));

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);

        // Reference: per-expert rot_l=1 with scale_mode=16 (G128_F16)
        const da_ref = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = nw,
            .state_bits = 12,
            .per_expert_data = w_dn_exp_words * 4,
            .per_expert_scale = s_g128_cnt * 2,
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.cpt_i8),
            .rot_l = 1,
            .max_count = 0xFFFFFFFF,
            .scale_mode = @backingInt(sioq.ScaleMode.trellis_g128_f16),
        };
        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_ref, 0, 7);
        enc.setBytes(std.mem.asBytes(&da_ref), 8);
        enc.setBuffer(cpt_lut12, 0, 9);
    enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, E, 1), mtl.Size.of(256, 1, 1));

        // W2+W3 fast path: s32 down (rot_l=0) + single amortized combine_inv_fwht!
        var da_w2 = da_ref;
        da_w2.rot_l = 0;
        enc.setPipeline(p_dn_s32);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_rot, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(signs_l2, 0, 6);
        enc.setBuffer(eout_rot, 0, 7);
        enc.setBytes(std.mem.asBytes(&da_w2), 8);
        enc.setBuffer(cpt_lut12_i8, 0, 9);
    enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 32, E, 1), mtl.Size.of(128, 1, 1));

        enc.setPipeline(p_comb);
        enc.setBuffer(eout_rot, 0, 0);
        enc.setBuffer(where, 0, 1);
        enc.setBuffer(ids, 0, 2);
        enc.setBuffer(signs_l2, 0, 3);
        enc.setBuffer(out_comb, 0, 4);
        const ca = CombInvFwhtArgs{ .rows = ROWS, .hidden = H, .topk = TOPK, .per_group = 1 };
        enc.setBytes(std.mem.asBytes(&ca), 5);
        enc.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));

        enc.end();
        cb.commit();
        cb.wait();

        // Also test prefill in-place inv_fwht_yr on CPU-summed eout_rot
        const erot = eout_rot.slice(u16, ROWS * TOPK * H);
        const yr_s = yr_buf.slice(f32, ROWS * H);
        for (0..ROWS) |r| {
            for (0..H) |h| {
                var sum: f32 = 0;
                for (0..TOPK) |k| sum += bf16ToF32(erot[(k * ROWS + r) * H + h]);
                yr_s[r * H + h] = sum;
            }
        }
        const cb2 = q.commandBuffer();
        const enc2 = cb2.compute(.serial);
        enc2.setPipeline(p_yr);
        enc2.setBuffer(yr_buf, 0, 0);
        enc2.setBuffer(signs_l2, 0, 1);
        const ya = InvFwhtYrArgs{ .rows = ROWS, .hidden = H };
        enc2.setBytes(std.mem.asBytes(&ya), 2);
        enc2.dispatchGroups(mtl.Size.of(H / 128, ROWS, 1), mtl.Size.of(32, 1, 1));
        enc2.end();
        cb2.commit();
        cb2.wait();

        const eref = eout_ref.slice(u16, ROWS * TOPK * H);
        const got_comb = out_comb.slice(u16, ROWS * H);
        var max_diff_comb: f32 = 0.0;
        var max_diff_yr: f32 = 0.0;
        for (0..ROWS) |r| {
            for (0..H) |h| {
                var ref_sum: f32 = 0;
                for (0..TOPK) |k| ref_sum += bf16ToF32(eref[(k * ROWS + r) * H + h]);
                const dc = @abs(ref_sum - bf16ToF32(got_comb[r * H + h]));
                const dy = @abs(ref_sum - yr_s[r * H + h]);
                if (dc > max_diff_comb) max_diff_comb = dc;
                if (dy > max_diff_yr) max_diff_yr = dy;
            }
        }
        try std.testing.expect(max_diff_comb < 0.02);
        try std.testing.expect(max_diff_yr < 0.02);
    }
}

test "dsv41 sioq_dynamoe Phase2 GPU parity: NAX bf64/h64 vs s32 (ROW_U4_G128 + w2_hot s.act bridge)" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, metal_source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_tiles = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_tiles", false) catch return;
    defer p_tiles.deinit();
    const p_up_bf64 = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_nax_bf64", false) catch return;
    defer p_up_bf64.deinit();
    const p_dn_h64 = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_nax_h64", false) catch return;
    defer p_dn_h64.deinit();
    const p_up_s32 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_dec_s32", false);
    defer p_up_s32.deinit();
    const p_dn_s32 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_dec_s32", false);
    defer p_dn_s32.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 2; // E=0 cold triple, E=1 cold up + w2_hot=true
    const TOPK: u32 = 2;
    const ROWS: u32 = 12; // >= 8 so NAX bf64/h64 triggers!
    const opts = mtl.ResourceOptions.shared;
    const nw: u32 = 8;

    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));
    const cpt_lut12_i8 = try dev.buffer(4096, opts);
    defer cpt_lut12_i8.deinit();
    fillCptLut12I8(cpt_lut12_i8.slice(i8, 4096));

    const sg_words: usize = @as(usize, nw) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    // ROW_U4_G128 (scale_mode=17): rows * 2 B (f16 super-scale) + rows * ((tc_cnt+1)/2) B (u4 nibbles)
    const tc_up: usize = H / 128;
    const tc_dn: usize = N / 128;
    const s_up_exp_bytes: usize = N * 2 + N * ((tc_up + 1) / 2);
    const s_dn_exp_bytes: usize = H * 2 + H * ((tc_dn + 1) / 2);

    const w1_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(E * s_up_exp_bytes, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(E * s_up_exp_bytes, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(E * s_dn_exp_bytes, opts);
    defer s2_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xD2A0_1216);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);

    // Fill realistic ROW_U4_G128 scales (varying per row and per tc!)
    inline for (.{ .{ s1_buf, N, tc_up, s_up_exp_bytes }, .{ s3_buf, N, tc_up, s_up_exp_bytes }, .{ s2_buf, H, tc_dn, s_dn_exp_bytes } }) |spec| {
        const sb = spec[0];
        const rows_m = spec[1];
        const tcc = spec[2];
        const exp_b = spec[3];
        const u4_rb = (tcc + 1) / 2;
        const raw = sb.contents();
        for (0..E) |ei| {
            const base = ei * exp_b;
            const sup_slice: []f16 = @alignCast(std.mem.bytesAsSlice(f16, raw[base .. base + rows_m * 2]));
            for (sup_slice) |*sv| sv.* = @floatCast(0.001 + 0.004 * rand.float(f32));
            for (0..rows_m * u4_rb) |bi| {
                raw[base + rows_m * 2 + bi] = rand.int(u8);
            }
        }
    }

    // Input X_bf (BF16) with realistic magnitudes including outliers up to 8.0
    const x_bf = try dev.buffer(ROWS * H * 2, opts);
    defer x_bf.deinit();
    for (x_bf.slice(u16, ROWS * H)) |*v| {
        const f: f32 = (rand.float(f32) - 0.5) * 6.0;
        const bits: u32 = @bitCast(f);
        v.* = @truncate(bits >> 16);
    }

    const pairs = try dev.buffer(ROWS * TOPK * 4, opts);
    defer pairs.deinit();
    const wts = try dev.buffer(ROWS * TOPK * 4, opts);
    defer wts.deinit();
    for (0..ROWS) |r| {
        for (0..TOPK) |k| {
            pairs.slice(u32, ROWS * TOPK)[k * ROWS + r] = @intCast(r * TOPK + k);
            wts.slice(f32, ROWS * TOPK)[r * TOPK + k] = 0.25 + 0.5 * @as(f32, @floatFromInt(k));
        }
    }

    const slots = try dev.buffer(E * 3 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, E * 3);
    for (0..E) |ei| {
        sl[3 * ei + 0] = @intCast(ei);
        sl[3 * ei + 1] = @intCast(ei * ROWS);
        sl[3 * ei + 2] = ROWS;
    }
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = E;

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    const tbl = table.slice(ExpertPtrs, E);
    tbl[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 }; // pure cold
    tbl[1] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0x1000, .w2s = 0x2000 }; // down-only hot!

    const tiles = try dev.buffer(64 * 16, opts);
    defer tiles.deinit();
    const act_nax = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_nax.deinit();
    const hot_act_nax = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer hot_act_nax.deinit();
    const act_s32 = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_s32.deinit();
    const hot_act_s32 = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer hot_act_s32.deinit();
    const eout_nax = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_nax.deinit();
    const eout_s32 = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_s32.deinit();
    const dummy_signs = try dev.buffer(H * 4, opts);
    defer dummy_signs.deinit();
    @memset(act_nax.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(hot_act_nax.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(act_s32.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(hot_act_s32.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(eout_nax.contents()[0 .. ROWS * TOPK * H * 2], 0);
    @memset(eout_s32.contents()[0 .. ROWS * TOPK * H * 2], 0);

    const ua = UpArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4_w1 = nw,
        .rate_q4_w3 = nw,
        .state_bits = 12,
        .limit = 7.0,
        .per_expert_data_w1 = w_up_exp_words * 4,
        .per_expert_data_w3 = w_up_exp_words * 4,
        .per_expert_scale_w1 = @intCast(s_up_exp_bytes),
        .per_expert_scale_w3 = @intCast(s_up_exp_bytes),
        .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
        .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
        .cb_w1 = @backingInt(sioq.Codebook.cpt_i8),
        .cb_w3 = @backingInt(sioq.Codebook.cpt_i8),
        .rot_l_w1 = 0,
        .rot_l_w3 = 0,
        .rot_r_w2 = 0,
        .state_bits_w3 = 12,
        .x_is_bf16 = 1,
        .max_count = 0xFFFFFFFF,
        .scale_mode_w1 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
        .scale_mode_w3 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
    };
    const da = DownArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4 = nw,
        .state_bits = 12,
        .per_expert_data = w_dn_exp_words * 4,
        .per_expert_scale = @intCast(s_dn_exp_bytes),
        .tier = @backingInt(sioq.Tier.trellis_i8),
        .cb = @backingInt(sioq.Codebook.cpt_i8),
        .rot_l = 0,
        .max_count = 0xFFFFFFFF,
        .scale_mode = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
    };
    const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };

    const cb = q.commandBuffer();
    const enc = cb.compute(.serial);
    // 1. NAX bf64 up (both E=0 -> act_nax, E=1 -> hot_act_nax)
    enc.setPipeline(p_tiles);
    enc.setBuffer(slots, 0, 0);
    enc.setBuffer(nslots, 0, 1);
    enc.setBuffer(table, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setValue(CptTileArgs{ .experts = E, .max_tiles = 32, .check_down = 0 }, 4);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    enc.setPipeline(p_up_bf64);
    enc.setBuffer(w1_buf, 0, 0);
    enc.setBuffer(s1_buf, 0, 1);
    enc.setBuffer(w3_buf, 0, 2);
    enc.setBuffer(s3_buf, 0, 3);
    enc.setBuffer(x_bf, 0, 4);
    enc.setBuffer(tiles, 0, 5);
    enc.setBuffer(pairs, 0, 6);
    enc.setBuffer(wts, 0, 7);
    enc.setBuffer(act_nax, 0, 8);
    enc.setValue(ua, 9);
    enc.setBuffer(cpt_lut12, 0, 10);
    enc.setBuffer(table, 0, 11);
    enc.setBuffer(hot_act_nax, 0, 12);
    enc.setBuffer(table, 0, 13);
    enc.dispatchGroups(mtl.Size.of(N / 32, 32, 1), mtl.Size.of(128, 1, 1));

    // 2. NAX h64 down (check_down=1 -> ONLY E=0 should run, E=1 stays 0!)
    enc.setPipeline(p_tiles);
    enc.setBuffer(slots, 0, 0);
    enc.setBuffer(nslots, 0, 1);
    enc.setBuffer(table, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setValue(CptTileArgs{ .experts = E, .max_tiles = 32, .check_down = 1 }, 4);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    enc.setPipeline(p_dn_h64);
    enc.setBuffer(w2_buf, 0, 0);
    enc.setBuffer(s2_buf, 0, 1);
    enc.setBuffer(act_nax, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setBuffer(eout_nax, 0, 4);
    enc.setValue(da, 5);
    enc.setBuffer(cpt_lut12, 0, 6);
    enc.setBuffer(table, 0, 7);
    enc.dispatchGroups(mtl.Size.of(H / 64, 32, 1), mtl.Size.of(128, 1, 1));

    // 3. Reference s32 up + down
    enc.setPipeline(p_up_s32);
    enc.setBuffer(w1_buf, 0, 0);
    enc.setBuffer(s1_buf, 0, 1);
    enc.setBuffer(w3_buf, 0, 2);
    enc.setBuffer(s3_buf, 0, 3);
    enc.setBuffer(x_bf, 0, 4);
    enc.setBuffer(table, 0, 5);
    enc.setBuffer(slots, 0, 6);
    enc.setBuffer(nslots, 0, 7);
    enc.setBuffer(pairs, 0, 8);
    enc.setBuffer(wts, 0, 9);
    enc.setBuffer(dummy_signs, 0, 10);
    enc.setBuffer(dummy_signs, 0, 11);
    enc.setBuffer(dummy_signs, 0, 12);
    enc.setBuffer(act_s32, 0, 13);
    enc.setValue(ua, 14);
    enc.setBuffer(cpt_lut12_i8, 0, 15);
    enc.setBuffer(hot_act_s32, 0, 16);
    enc.setBuffer(table, 0, 17);
    enc.dispatchGroups(mtl.Size.of(N / 32, E, 1), mtl.Size.of(128, 1, 1));

    enc.setPipeline(p_dn_s32);
    enc.setBuffer(w2_buf, 0, 0);
    enc.setBuffer(s2_buf, 0, 1);
    enc.setBuffer(act_s32, 0, 2);
    enc.setBuffer(table, 0, 3);
    enc.setBuffer(slots, 0, 4);
    enc.setBuffer(nslots, 0, 5);
    enc.setBuffer(dummy_signs, 0, 6);
    enc.setBuffer(eout_s32, 0, 7);
    enc.setValue(da, 8);
    enc.setBuffer(cpt_lut12_i8, 0, 9);
    enc.setBuffer(table, 0, 10);
    enc.dispatchGroups(mtl.Size.of(H / 32, E, 1), mtl.Size.of(128, 1, 1));

    enc.end();
    cb.commit();
    cb.wait();

    // Check E=0 (cold up -> act_rot, cold down -> eout)
    var max_up_cold: f32 = 0;
    const an = act_nax.slice(f16, ROWS * TOPK * N);
    const as = act_s32.slice(f16, ROWS * TOPK * N);
    for (0..ROWS * N) |i| {
        const d = @abs(@as(f32, an[i]) - @as(f32, as[i]));
        if (d > max_up_cold) max_up_cold = d;
    }
    // Check E=1 (cold up -> hot_act BF16 bridge! And act_rot for E=1 must be 0!)
    var max_up_hot: f32 = 0;
    const hn = hot_act_nax.slice(u16, ROWS * TOPK * N);
    const hs = hot_act_s32.slice(u16, ROWS * TOPK * N);
    for (ROWS * N..2 * ROWS * N) |i| {
        try std.testing.expectEqual(@as(f16, 0.0), an[i]);
        try std.testing.expectEqual(@as(f16, 0.0), as[i]);
        const d = @abs(bf16ToF32(hn[i]) - bf16ToF32(hs[i]));
        if (d > max_up_hot) max_up_hot = d;
    }
    // Check E=0 eout parity & E=1 eout must stay 0 (skipped by check_down=1!)
    var max_dn_cold: f32 = 0;
    const en = eout_nax.slice(u16, ROWS * TOPK * H);
    const es = eout_s32.slice(u16, ROWS * TOPK * H);
    for (0..ROWS * H) |i| {
        const d = @abs(bf16ToF32(en[i]) - bf16ToF32(es[i]));
        if (d > max_dn_cold) max_dn_cold = d;
    }
    for (ROWS * H..2 * ROWS * H) |i| {
        try std.testing.expectEqual(@as(u16, 0), en[i]);
        try std.testing.expectEqual(@as(u16, 0), es[i]);
    }
    std.debug.print("NAX bf64/h64 vs s32 (ROW_U4_G128): max_up_cold={d:.6} max_up_hot={d:.6} max_dn_cold={d:.6}\n", .{ max_up_cold, max_up_hot, max_dn_cold });
    try std.testing.expect(max_up_cold < 0.05);
    try std.testing.expect(max_up_hot < 0.05);
    try std.testing.expect(max_dn_cold < 0.05);
}

test "dsv41 sioq_dynamoe Phase2b GPU parity: tiled NAX nax128_i8 vs bf64/h64 (multi-tile ROW_U4_G128 + w2_hot bridge)" {
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, metal_source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_tiles = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_tiles", false) catch return;
    defer p_tiles.deinit();
    const p_up_i8 = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_nax128_i8", false) catch return;
    defer p_up_i8.deinit();
    const p_dn_i8 = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_nax128_i8", false) catch return;
    defer p_dn_i8.deinit();
    const p_up_bf64 = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_nax_bf64", false) catch return;
    defer p_up_bf64.deinit();
    const p_dn_h64 = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_nax_h64", false) catch return;
    defer p_dn_h64.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 2; // E=0 cold triple, E=1 cold up + w2_hot=true
    const TOPK: u32 = 2;
    const ROWS: u32 = 80; // > 64 -> exercises 2 parallel 64-row tiles per expert (64 + 16)!
    const opts = mtl.ResourceOptions.shared;
    const nw: u32 = 8;

    const cpt_lut12 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12.deinit();
    fillCptLut12(cpt_lut12.slice(f16, 4096));
    const cpt_lut12_i8 = try dev.buffer(4096, opts);
    defer cpt_lut12_i8.deinit();
    fillCptLut12I8(cpt_lut12_i8.slice(i8, 4096));

    const sg_words: usize = @as(usize, nw) * 32;
    const w_up_exp_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_exp_words: usize = (H / 32) * (N / 128) * sg_words;
    const tc_up: usize = H / 128;
    const tc_dn: usize = N / 128;
    const s_up_exp_bytes: usize = N * 2 + N * ((tc_up + 1) / 2);
    const s_dn_exp_bytes: usize = H * 2 + H * ((tc_dn + 1) / 2);

    const w1_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(E * w_up_exp_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(E * w_dn_exp_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(E * s_up_exp_bytes, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(E * s_up_exp_bytes, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(E * s_dn_exp_bytes, opts);
    defer s2_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xD2A0_2218);
    const rand = prng.random();
    for (w1_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, E * w_up_exp_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, E * w_dn_exp_words)) |*x| x.* = rand.int(u32);

    inline for (.{ .{ s1_buf, N, tc_up, s_up_exp_bytes }, .{ s3_buf, N, tc_up, s_up_exp_bytes }, .{ s2_buf, H, tc_dn, s_dn_exp_bytes } }) |spec| {
        const sb = spec[0];
        const rows_m = spec[1];
        const tcc = spec[2];
        const exp_b = spec[3];
        const u4_rb = (tcc + 1) / 2;
        const raw = sb.contents();
        for (0..E) |ei| {
            const base = ei * exp_b;
            const sup_slice: []f16 = @alignCast(std.mem.bytesAsSlice(f16, raw[base .. base + rows_m * 2]));
            for (sup_slice) |*sv| sv.* = @floatCast(0.001 + 0.004 * rand.float(f32));
            for (0..rows_m * u4_rb) |bi| {
                raw[base + rows_m * 2 + bi] = rand.int(u8);
            }
        }
    }

    const x_bf = try dev.buffer(ROWS * H * 2, opts);
    defer x_bf.deinit();
    for (x_bf.slice(u16, ROWS * H)) |*v| {
        const f: f32 = (rand.float(f32) - 0.5) * 6.0;
        const bits: u32 = @bitCast(f);
        v.* = @truncate(bits >> 16);
    }

    const pairs = try dev.buffer(ROWS * TOPK * 4, opts);
    defer pairs.deinit();
    const wts = try dev.buffer(ROWS * TOPK * 4, opts);
    defer wts.deinit();
    for (0..ROWS) |r| {
        for (0..TOPK) |k| {
            pairs.slice(u32, ROWS * TOPK)[k * ROWS + r] = @intCast(r * TOPK + k);
            wts.slice(f32, ROWS * TOPK)[r * TOPK + k] = 0.25 + 0.5 * @as(f32, @floatFromInt(k));
        }
    }

    const slots = try dev.buffer(E * 3 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, E * 3);
    for (0..E) |ei| {
        sl[3 * ei + 0] = @intCast(ei);
        sl[3 * ei + 1] = @intCast(ei * ROWS);
        sl[3 * ei + 2] = ROWS;
    }
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = E;

    const table = try dev.buffer(E * @sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    const tbl = table.slice(ExpertPtrs, E);
    tbl[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    tbl[1] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0x1000, .w2s = 0x2000 };

    const max_tiles: u32 = (ROWS * TOPK) / 64 + E;
    const tiles = try dev.buffer((max_tiles + 1) * 16, opts);
    defer tiles.deinit();
    const act_i8 = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_i8.deinit();
    const hot_act_i8 = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer hot_act_i8.deinit();
    const act_bf = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer act_bf.deinit();
    const hot_act_bf = try dev.buffer(ROWS * TOPK * N * 2, opts);
    defer hot_act_bf.deinit();
    const eout_i8 = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_i8.deinit();
    const eout_bf = try dev.buffer(ROWS * TOPK * H * 2, opts);
    defer eout_bf.deinit();
    @memset(act_i8.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(hot_act_i8.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(act_bf.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(hot_act_bf.contents()[0 .. ROWS * TOPK * N * 2], 0);
    @memset(eout_i8.contents()[0 .. ROWS * TOPK * H * 2], 0);
    @memset(eout_bf.contents()[0 .. ROWS * TOPK * H * 2], 0);

    const ua = UpArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4_w1 = nw,
        .rate_q4_w3 = nw,
        .state_bits = 12,
        .limit = 7.0,
        .per_expert_data_w1 = w_up_exp_words * 4,
        .per_expert_data_w3 = w_up_exp_words * 4,
        .per_expert_scale_w1 = @intCast(s_up_exp_bytes),
        .per_expert_scale_w3 = @intCast(s_up_exp_bytes),
        .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
        .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
        .cb_w1 = @backingInt(sioq.Codebook.cpt_i8),
        .cb_w3 = @backingInt(sioq.Codebook.cpt_i8),
        .rot_l_w1 = 0,
        .rot_l_w3 = 0,
        .rot_r_w2 = 0,
        .state_bits_w3 = 12,
        .x_is_bf16 = 1,
        .max_count = 0xFFFFFFFF,
        .scale_mode_w1 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
        .scale_mode_w3 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
    };
    const da = DownArgs{
        .hidden = H,
        .inter = N,
        .experts = E,
        .topk = TOPK,
        .rate_q4 = nw,
        .state_bits = 12,
        .per_expert_data = w_dn_exp_words * 4,
        .per_expert_scale = @intCast(s_dn_exp_bytes),
        .tier = @backingInt(sioq.Tier.trellis_i8),
        .cb = @backingInt(sioq.Codebook.cpt_i8),
        .rot_l = 0,
        .max_count = 0xFFFFFFFF,
        .scale_mode = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
    };
    const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };

    const cb = q.commandBuffer();
    const enc = cb.compute(.serial);
    // 1. Build up tiles (check_down=0 -> 4 tiles: 2 for E=0, 2 for E=1)
    enc.setPipeline(p_tiles);
    enc.setBuffer(slots, 0, 0);
    enc.setBuffer(nslots, 0, 1);
    enc.setBuffer(table, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setValue(CptTileArgs{ .experts = E, .max_tiles = max_tiles, .check_down = 0 }, 4);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    // 1a. Tiled nax128_i8 up
    enc.setPipeline(p_up_i8);
    enc.setBuffer(w1_buf, 0, 0);
    enc.setBuffer(s1_buf, 0, 1);
    enc.setBuffer(w3_buf, 0, 2);
    enc.setBuffer(s3_buf, 0, 3);
    enc.setBuffer(x_bf, 0, 4);
    enc.setBuffer(tiles, 0, 5);
    enc.setBuffer(pairs, 0, 6);
    enc.setBuffer(wts, 0, 7);
    enc.setBuffer(act_i8, 0, 8);
    enc.setValue(ua, 9);
    enc.setBuffer(cpt_lut12_i8, 0, 10);
    enc.setBuffer(table, 0, 11);
    enc.setBuffer(hot_act_i8, 0, 12);
    enc.setBuffer(table, 0, 13);
    enc.dispatchGroups(mtl.Size.of(N / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));

    // 1b. Reference tiled bf64 up
    enc.setPipeline(p_up_bf64);
    enc.setBuffer(w1_buf, 0, 0);
    enc.setBuffer(s1_buf, 0, 1);
    enc.setBuffer(w3_buf, 0, 2);
    enc.setBuffer(s3_buf, 0, 3);
    enc.setBuffer(x_bf, 0, 4);
    enc.setBuffer(tiles, 0, 5);
    enc.setBuffer(pairs, 0, 6);
    enc.setBuffer(wts, 0, 7);
    enc.setBuffer(act_bf, 0, 8);
    enc.setValue(ua, 9);
    enc.setBuffer(cpt_lut12, 0, 10);
    enc.setBuffer(table, 0, 11);
    enc.setBuffer(hot_act_bf, 0, 12);
    enc.setBuffer(table, 0, 13);
    enc.dispatchGroups(mtl.Size.of(N / 32, max_tiles, 1), mtl.Size.of(128, 1, 1));

    // 2. Build down tiles (check_down=1 -> 2 tiles for E=0 only; E=1 skipped!)
    enc.setPipeline(p_tiles);
    enc.setBuffer(slots, 0, 0);
    enc.setBuffer(nslots, 0, 1);
    enc.setBuffer(table, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setValue(CptTileArgs{ .experts = E, .max_tiles = max_tiles, .check_down = 1 }, 4);
    enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

    // 2a. Tiled nax128_i8 down
    enc.setPipeline(p_dn_i8);
    enc.setBuffer(w2_buf, 0, 0);
    enc.setBuffer(s2_buf, 0, 1);
    enc.setBuffer(act_i8, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setBuffer(eout_i8, 0, 4);
    enc.setValue(da, 5);
    enc.setBuffer(cpt_lut12_i8, 0, 6);
    enc.setBuffer(table, 0, 7);
    enc.dispatchGroups(mtl.Size.of(H / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));

    // 2b. Reference tiled h64 down
    enc.setPipeline(p_dn_h64);
    enc.setBuffer(w2_buf, 0, 0);
    enc.setBuffer(s2_buf, 0, 1);
    enc.setBuffer(act_bf, 0, 2);
    enc.setBuffer(tiles, 0, 3);
    enc.setBuffer(eout_bf, 0, 4);
    enc.setValue(da, 5);
    enc.setBuffer(cpt_lut12, 0, 6);
    enc.setBuffer(table, 0, 7);
    enc.dispatchGroups(mtl.Size.of(H / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));

    enc.end();
    cb.commit();
    cb.wait();

    const ai = act_i8.slice(f16, ROWS * TOPK * N);
    const ab = act_bf.slice(f16, ROWS * TOPK * N);
    const hi = hot_act_i8.slice(u16, ROWS * TOPK * N);
    const hb = hot_act_bf.slice(u16, ROWS * TOPK * N);
    const ei = eout_i8.slice(u16, ROWS * TOPK * H);
    const eb = eout_bf.slice(u16, ROWS * TOPK * H);

    var max_up_cold: f64 = 0;
    var dot_uc: f64 = 0;
    var na_uc: f64 = 0;
    var nb_uc: f64 = 0;
    for (0..ROWS * N) |i| {
        const a_v: f64 = @floatCast(ai[i]);
        const b_v: f64 = @floatCast(ab[i]);
        max_up_cold = @max(max_up_cold, @abs(a_v - b_v));
        dot_uc += a_v * b_v;
        na_uc += a_v * a_v;
        nb_uc += b_v * b_v;
    }
    const cos_up_cold = dot_uc / (@sqrt(na_uc) * @sqrt(nb_uc));

    var max_up_hot: f64 = 0;
    var dot_uh: f64 = 0;
    var na_uh: f64 = 0;
    var nb_uh: f64 = 0;
    for (ROWS * N..2 * ROWS * N) |i| {
        try std.testing.expectEqual(@as(f16, 0.0), ai[i]);
        try std.testing.expectEqual(@as(f16, 0.0), ab[i]);
        const a_v: f64 = bf16ToF32(hi[i]);
        const b_v: f64 = bf16ToF32(hb[i]);
        max_up_hot = @max(max_up_hot, @abs(a_v - b_v));
        dot_uh += a_v * b_v;
        na_uh += a_v * a_v;
        nb_uh += b_v * b_v;
    }
    const cos_up_hot = dot_uh / (@sqrt(na_uh) * @sqrt(nb_uh));

    var max_dn_cold: f64 = 0;
    var dot_dc: f64 = 0;
    var na_dc: f64 = 0;
    var nb_dc: f64 = 0;
    for (0..ROWS * H) |i| {
        const a_v: f64 = bf16ToF32(ei[i]);
        const b_v: f64 = bf16ToF32(eb[i]);
        max_dn_cold = @max(max_dn_cold, @abs(a_v - b_v));
        dot_dc += a_v * b_v;
        na_dc += a_v * a_v;
        nb_dc += b_v * b_v;
    }
    const cos_dn_cold = dot_dc / (@sqrt(na_dc) * @sqrt(nb_dc));
    for (ROWS * H..2 * ROWS * H) |i| {
        try std.testing.expectEqual(@as(u16, 0), ei[i]);
        try std.testing.expectEqual(@as(u16, 0), eb[i]);
    }

    std.debug.print(
        "NAX nax128_i8 vs bf64/h64 (ROWS=80 2-tile ROW_U4_G128): cos_up_cold={d:.6} max={d:.5} | cos_up_hot={d:.6} max={d:.5} | cos_dn_cold={d:.6} max={d:.5}\n",
        .{ cos_up_cold, max_up_cold, cos_up_hot, max_up_hot, cos_dn_cold, max_dn_cold },
    );
    try std.testing.expect(na_uc > 1.0 and nb_uc > 1.0);
    try std.testing.expect(na_uh > 1.0 and nb_uh > 1.0);
    try std.testing.expect(na_dc > 1.0 and nb_dc > 1.0);
    try std.testing.expect(cos_up_cold > 0.999);
    try std.testing.expect(cos_up_hot > 0.999);
    try std.testing.expect(cos_dn_cold > 0.999);
}

fn cpuRowU4G128Scale(raw: []const u8, out_r: usize, rows: usize, tc: usize, tc_cnt: usize) f32 {
    const sup_slice: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, raw[0 .. rows * 2]));
    const sup: f32 = @floatCast(sup_slice[out_r]);
    const u4_bytes: usize = (tc_cnt + 1) / 2;
    const b: u8 = raw[rows * 2 + out_r * u4_bytes + (tc >> 1)];
    const q: u32 = if ((tc & 1) != 0) ((b >> 4) & 0xF) else (b & 0xF);
    return sup * (@as(f32, @floatFromInt(q + 1)) * (1.0 / 16.0));
}

test "dsv41 sioq_dynamoe Phase3 GPU parity: CPT-FP8 (cb=2) + ROW_U4_G128 (scale_mode=17) 12b & 16b" {
    // 0. Verify all 64 canonical E4M3 LUT entries are 0-ULP exact in FP16 and all 4096 LUT12 entries match bit-for-bit.
    for (CPT_LUT_FP8_E4M3) |b| {
        const f: f32 = cptFp8ToF32(b);
        const h: f16 = @floatCast(f);
        try std.testing.expectEqual(f, @as(f32, @floatCast(h)));
    }
    var lut_fp8_chk: [4096]f16 = undefined;
    fillCptLut12Fp8(&lut_fp8_chk);
    for (0..4096) |s| {
        const want = cptEvalFp8F32(@as(u16, @intCast(s)) << 4);
        try std.testing.expectEqual(want, @as(f32, @floatCast(lut_fp8_chk[s])));
    }

    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const lib = try mtl.Library.fromSource(dev, metal_source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_up = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up", false);
    defer p_up.deinit();
    const p_dn = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down", false);
    defer p_dn.deinit();
    const p_up_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up_mma", false);
    defer p_up_mma.deinit();
    const p_dn_mma = try mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down_mma", false);
    defer p_dn_mma.deinit();
    const p_up_s32_f16 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_dec_s32_f16", false);
    defer p_up_s32_f16.deinit();
    const p_dn_s32_f16 = try mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_dec_s32_f16", false);
    defer p_dn_s32_f16.deinit();
    const p_tiles: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_tiles", false) catch null;
    defer if (p_tiles) |p| p.deinit();
    const p_up_bf64: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_up_nax_bf64", false) catch null;
    defer if (p_up_bf64) |p| p.deinit();
    const p_dn_h64: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_cpt_down_nax_h64", false) catch null;
    defer if (p_dn_h64) |p| p.deinit();
    const p_up_nax64: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_up_nax64", false) catch null;
    defer if (p_up_nax64) |p| p.deinit();
    const p_dn_nax64: ?mtl.Pipeline = mtl.Pipeline.init(dev, lib, "tf_dsv41_pop25_down_nax64", false) catch null;
    defer if (p_dn_nax64) |p| p.deinit();

    const H: u32 = 256;
    const N: u32 = 256;
    const E: u32 = 1;
    const TOPK: u32 = 1;
    const ROWS: u32 = 12; // >= 8 so MMA and NAX paths both execute
    const NW: u32 = 10;
    const LIMIT: f32 = 10.0;
    const opts = mtl.ResourceOptions.shared;

    const cpt_lut12_fp8 = try dev.buffer(4096 * @sizeOf(f16), opts);
    defer cpt_lut12_fp8.deinit();
    fillCptLut12Fp8(cpt_lut12_fp8.slice(f16, 4096));

    const sg_words: usize = @as(usize, NW) * 32;
    const w_up_words: usize = (N / 32) * (H / 128) * sg_words;
    const w_dn_words: usize = (H / 32) * (N / 128) * sg_words;
    const tc_up: usize = H / 128;
    const tc_dn: usize = N / 128;
    const s_up_bytes: usize = N * 2 + N * ((tc_up + 1) / 2);
    const s_dn_bytes: usize = H * 2 + H * ((tc_dn + 1) / 2);

    const w1_buf = try dev.buffer(w_up_words * 4, opts);
    defer w1_buf.deinit();
    const w3_buf = try dev.buffer(w_up_words * 4, opts);
    defer w3_buf.deinit();
    const w2_buf = try dev.buffer(w_dn_words * 4, opts);
    defer w2_buf.deinit();
    const s1_buf = try dev.buffer(s_up_bytes, opts);
    defer s1_buf.deinit();
    const s3_buf = try dev.buffer(s_up_bytes, opts);
    defer s3_buf.deinit();
    const s2_buf = try dev.buffer(s_dn_bytes, opts);
    defer s2_buf.deinit();

    var prng = std.Random.DefaultPrng.init(0xF8C0_3017);
    const rand = prng.random();
    for (w1_buf.slice(u32, w_up_words)) |*x| x.* = rand.int(u32);
    for (w3_buf.slice(u32, w_up_words)) |*x| x.* = rand.int(u32);
    for (w2_buf.slice(u32, w_dn_words)) |*x| x.* = rand.int(u32);

    inline for (.{ .{ s1_buf, N, tc_up }, .{ s3_buf, N, tc_up }, .{ s2_buf, H, tc_dn } }) |spec| {
        const sb = spec[0];
        const rows_m = spec[1];
        const tcc = spec[2];
        const u4_rb = (tcc + 1) / 2;
        const raw = sb.contents();
        const sup_slice: []f16 = @alignCast(std.mem.bytesAsSlice(f16, raw[0 .. rows_m * 2]));
        for (sup_slice) |*sv| sv.* = @floatCast(0.002 + 0.003 * rand.float(f32));
        for (0..rows_m * u4_rb) |bi| raw[rows_m * 2 + bi] = rand.int(u8);
    }

    const x_bf = try dev.buffer(ROWS * H * 2, opts);
    defer x_bf.deinit();
    for (x_bf.slice(u16, ROWS * H)) |*v| v.* = f32ToBf16((rand.float(f32) - 0.5) * 0.8);

    const table = try dev.buffer(@sizeOf(ExpertPtrs), opts);
    defer table.deinit();
    table.slice(ExpertPtrs, 1)[0] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
    const slots = try dev.buffer(3 * 4, opts);
    defer slots.deinit();
    const sl = slots.slice(u32, 3);
    sl[0] = 0;
    sl[1] = 0;
    sl[2] = ROWS;
    const nslots = try dev.buffer(16, opts);
    defer nslots.deinit();
    nslots.slice(u32, 1)[0] = 1;
    const pairs = try dev.buffer(ROWS * 4, opts);
    defer pairs.deinit();
    for (pairs.slice(u32, ROWS), 0..) |*p, i| p.* = @intCast(i);
    const wts = try dev.buffer(ROWS * 4, opts);
    defer wts.deinit();
    for (wts.slice(f32, ROWS)) |*w| w.* = 0.25 + 0.5 * rand.float(f32);
    const dummy_signs = try dev.buffer(H * 4, opts);
    defer dummy_signs.deinit();
    const tiles = try dev.buffer(32 * 16, opts);
    defer tiles.deinit();

    const act_buf = try dev.buffer(ROWS * N * 2, opts);
    defer act_buf.deinit();
    const eout_sc = try dev.buffer(ROWS * H * 2, opts);
    defer eout_sc.deinit();
    const eout_s32 = try dev.buffer(ROWS * H * 2, opts);
    defer eout_s32.deinit();
    const eout_mma = try dev.buffer(ROWS * H * 2, opts);
    defer eout_mma.deinit();
    const eout_nax_bf = try dev.buffer(ROWS * H * 2, opts);
    defer eout_nax_bf.deinit();
    const eout_nax64 = try dev.buffer(ROWS * H * 2, opts);
    defer eout_nax64.deinit();

    const w1_u32 = w1_buf.slice(u32, w_up_words);
    const w3_u32 = w3_buf.slice(u32, w_up_words);
    const w2_u32 = w2_buf.slice(u32, w_dn_words);
    const s1_raw = s1_buf.contents()[0..s_up_bytes];
    const s3_raw = s3_buf.contents()[0..s_up_bytes];
    const s2_raw = s2_buf.contents()[0..s_dn_bytes];
    const x_u16 = x_bf.slice(u16, ROWS * H);
    const wts_f = wts.slice(f32, ROWS);

    const CptTileArgs = extern struct { experts: u32, max_tiles: u32, check_down: u32, pad0: u32 = 0 };

    for ([_]u32{ 12, 16 }) |sbits| {
        const ua = UpArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4_w1 = NW,
            .rate_q4_w3 = NW,
            .state_bits = sbits,
            .limit = LIMIT,
            .per_expert_data_w1 = w_up_words * 4,
            .per_expert_data_w3 = w_up_words * 4,
            .per_expert_scale_w1 = @intCast(s_up_bytes),
            .per_expert_scale_w3 = @intCast(s_up_bytes),
            .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
            .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
            .cb_w1 = @backingInt(sioq.Codebook.cpt_fp8),
            .cb_w3 = @backingInt(sioq.Codebook.cpt_fp8),
            .rot_l_w1 = 0,
            .rot_l_w3 = 0,
            .rot_r_w2 = 0,
            .state_bits_w3 = sbits,
            .x_is_bf16 = 1,
            .max_count = 0xFFFFFFFF,
            .scale_mode_w1 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
            .scale_mode_w3 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
        };
        const da = DownArgs{
            .hidden = H,
            .inter = N,
            .experts = E,
            .topk = TOPK,
            .rate_q4 = NW,
            .state_bits = sbits,
            .per_expert_data = w_dn_words * 4,
            .per_expert_scale = @intCast(s_dn_bytes),
            .tier = @backingInt(sioq.Tier.trellis_i8),
            .cb = @backingInt(sioq.Codebook.cpt_fp8),
            .rot_l = 0,
            .max_count = 0xFFFFFFFF,
            .scale_mode = @backingInt(sioq.ScaleMode.trellis_row_u4_g128),
        };

        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);

        // 1. Scalar pop25 up + down (works for both 12b LUT and 16b SIOQ_CPT_LUT_FP8_F16!)
        enc.setPipeline(p_up);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_bf, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(dummy_signs, 0, 10);
        enc.setBuffer(dummy_signs, 0, 11);
        enc.setBuffer(dummy_signs, 0, 12);
        enc.setBuffer(act_buf, 0, 13);
        enc.setValue(ua, 14);
        enc.setBuffer(cpt_lut12_fp8, 0, 15);
        enc.setBuffer(act_buf, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_buf, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(dummy_signs, 0, 6);
        enc.setBuffer(eout_sc, 0, 7);
        enc.setValue(da, 8);
        enc.setBuffer(cpt_lut12_fp8, 0, 9);
    enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));

        // 2. MMA up + down (works for both 12b and 16b!)
        enc.setPipeline(p_up_mma);
        enc.setBuffer(w1_buf, 0, 0);
        enc.setBuffer(s1_buf, 0, 1);
        enc.setBuffer(w3_buf, 0, 2);
        enc.setBuffer(s3_buf, 0, 3);
        enc.setBuffer(x_bf, 0, 4);
        enc.setBuffer(table, 0, 5);
        enc.setBuffer(slots, 0, 6);
        enc.setBuffer(nslots, 0, 7);
        enc.setBuffer(pairs, 0, 8);
        enc.setBuffer(wts, 0, 9);
        enc.setBuffer(dummy_signs, 0, 10);
        enc.setBuffer(dummy_signs, 0, 11);
        enc.setBuffer(dummy_signs, 0, 12);
        enc.setBuffer(act_buf, 0, 13);
        enc.setValue(ua, 14);
        enc.setBuffer(cpt_lut12_fp8, 0, 15);
        enc.setBuffer(act_buf, 0, 16);
        enc.setBuffer(table, 0, 17);
        enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(256, 1, 1));

        enc.setPipeline(p_dn_mma);
        enc.setBuffer(w2_buf, 0, 0);
        enc.setBuffer(s2_buf, 0, 1);
        enc.setBuffer(act_buf, 0, 2);
        enc.setBuffer(table, 0, 3);
        enc.setBuffer(slots, 0, 4);
        enc.setBuffer(nslots, 0, 5);
        enc.setBuffer(dummy_signs, 0, 6);
        enc.setBuffer(eout_mma, 0, 7);
        enc.setValue(da, 8);
        enc.setBuffer(cpt_lut12_fp8, 0, 9);
    enc.setBuffer(table, 0, 10);
        enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(256, 1, 1));

        // 3. NAX64 FP16 up + down (works for both 12b and 16b when Metal 4 NAX is available)
        if (p_up_nax64 != null and p_dn_nax64 != null) {
            enc.setPipeline(p_up_nax64.?);
            enc.setBuffer(w1_buf, 0, 0);
            enc.setBuffer(s1_buf, 0, 1);
            enc.setBuffer(w3_buf, 0, 2);
            enc.setBuffer(s3_buf, 0, 3);
            enc.setBuffer(x_bf, 0, 4);
            enc.setBuffer(table, 0, 5);
            enc.setBuffer(slots, 0, 6);
            enc.setBuffer(nslots, 0, 7);
            enc.setBuffer(pairs, 0, 8);
            enc.setBuffer(wts, 0, 9);
            enc.setBuffer(dummy_signs, 0, 10);
            enc.setBuffer(dummy_signs, 0, 11);
            enc.setBuffer(dummy_signs, 0, 12);
            enc.setBuffer(act_buf, 0, 13);
            enc.setValue(ua, 14);
            enc.setBuffer(cpt_lut12_fp8, 0, 15);
            enc.setBuffer(act_buf, 0, 16);
            enc.dispatchGroups(mtl.Size.of(N / 128, 1, 1), mtl.Size.of(128, 1, 1));

            enc.setPipeline(p_dn_nax64.?);
            enc.setBuffer(w2_buf, 0, 0);
            enc.setBuffer(s2_buf, 0, 1);
            enc.setBuffer(act_buf, 0, 2);
            enc.setBuffer(table, 0, 3);
            enc.setBuffer(slots, 0, 4);
            enc.setBuffer(nslots, 0, 5);
            enc.setBuffer(dummy_signs, 0, 6);
            enc.setBuffer(eout_nax64, 0, 7);
            enc.setValue(da, 8);
            enc.setBuffer(cpt_lut12_fp8, 0, 9);
    enc.setBuffer(table, 0, 10);
            enc.dispatchGroups(mtl.Size.of(H / 128, 1, 1), mtl.Size.of(128, 1, 1));
        }

        // 4. 12-bit fast decode (s32_f16) + 12-bit FP16 NAX tiled prefill (bf64/h64)
        if (sbits == 12) {
            enc.setPipeline(p_up_s32_f16);
            enc.setBuffer(w1_buf, 0, 0);
            enc.setBuffer(s1_buf, 0, 1);
            enc.setBuffer(w3_buf, 0, 2);
            enc.setBuffer(s3_buf, 0, 3);
            enc.setBuffer(x_bf, 0, 4);
            enc.setBuffer(table, 0, 5);
            enc.setBuffer(slots, 0, 6);
            enc.setBuffer(nslots, 0, 7);
            enc.setBuffer(pairs, 0, 8);
            enc.setBuffer(wts, 0, 9);
            enc.setBuffer(dummy_signs, 0, 10);
            enc.setBuffer(dummy_signs, 0, 11);
            enc.setBuffer(dummy_signs, 0, 12);
            enc.setBuffer(act_buf, 0, 13);
            enc.setValue(ua, 14);
            enc.setBuffer(cpt_lut12_fp8, 0, 15);
            enc.setBuffer(act_buf, 0, 16);
            enc.dispatchGroups(mtl.Size.of(N / 32, 1, 1), mtl.Size.of(128, 1, 1));

            enc.setPipeline(p_dn_s32_f16);
            enc.setBuffer(w2_buf, 0, 0);
            enc.setBuffer(s2_buf, 0, 1);
            enc.setBuffer(act_buf, 0, 2);
            enc.setBuffer(table, 0, 3);
            enc.setBuffer(slots, 0, 4);
            enc.setBuffer(nslots, 0, 5);
            enc.setBuffer(dummy_signs, 0, 6);
            enc.setBuffer(eout_s32, 0, 7);
            enc.setValue(da, 8);
            enc.setBuffer(cpt_lut12_fp8, 0, 9);
    enc.setBuffer(table, 0, 10);
            enc.dispatchGroups(mtl.Size.of(H / 32, 1, 1), mtl.Size.of(128, 1, 1));

            if (p_tiles != null and p_up_bf64 != null and p_dn_h64 != null) {
                enc.setPipeline(p_tiles.?);
                enc.setBuffer(slots, 0, 0);
                enc.setBuffer(nslots, 0, 1);
                enc.setBuffer(table, 0, 2);
                enc.setBuffer(tiles, 0, 3);
                enc.setValue(CptTileArgs{ .experts = E, .max_tiles = 16, .check_down = 0 }, 4);
                enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

                enc.setPipeline(p_up_bf64.?);
                enc.setBuffer(w1_buf, 0, 0);
                enc.setBuffer(s1_buf, 0, 1);
                enc.setBuffer(w3_buf, 0, 2);
                enc.setBuffer(s3_buf, 0, 3);
                enc.setBuffer(x_bf, 0, 4);
                enc.setBuffer(tiles, 0, 5);
                enc.setBuffer(pairs, 0, 6);
                enc.setBuffer(wts, 0, 7);
                enc.setBuffer(act_buf, 0, 8);
                enc.setValue(ua, 9);
                enc.setBuffer(cpt_lut12_fp8, 0, 10);
                enc.setBuffer(table, 0, 11);
                enc.setBuffer(act_buf, 0, 12);
                enc.setBuffer(table, 0, 13);
                enc.dispatchGroups(mtl.Size.of(N / 32, 16, 1), mtl.Size.of(128, 1, 1));

                enc.setPipeline(p_tiles.?);
                enc.setBuffer(slots, 0, 0);
                enc.setBuffer(nslots, 0, 1);
                enc.setBuffer(table, 0, 2);
                enc.setBuffer(tiles, 0, 3);
                enc.setValue(CptTileArgs{ .experts = E, .max_tiles = 16, .check_down = 1 }, 4);
                enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));

                enc.setPipeline(p_dn_h64.?);
                enc.setBuffer(w2_buf, 0, 0);
                enc.setBuffer(s2_buf, 0, 1);
                enc.setBuffer(act_buf, 0, 2);
                enc.setBuffer(tiles, 0, 3);
                enc.setBuffer(eout_nax_bf, 0, 4);
                enc.setValue(da, 5);
                enc.setBuffer(cpt_lut12_fp8, 0, 6);
    enc.setBuffer(table, 0, 7);
                enc.dispatchGroups(mtl.Size.of(H / 64, 16, 1), mtl.Size.of(128, 1, 1));
            }
        }

        enc.end();
        cb.commit();
        cb.wait();

        const sc_u16 = eout_sc.slice(u16, ROWS * H);
        const s32_u16 = eout_s32.slice(u16, ROWS * H);
        const mma_u16 = eout_mma.slice(u16, ROWS * H);
        const bf_u16 = eout_nax_bf.slice(u16, ROWS * H);
        const n64_u16 = eout_nax64.slice(u16, ROWS * H);

        var max_err_sc: f32 = 0.0;
        var max_err_s32: f32 = 0.0;
        var max_err_mma: f32 = 0.0;
        var max_err_bf: f32 = 0.0;
        var max_err_n64: f32 = 0.0;

        for (0..ROWS) |r| {
            var xr: [H]f32 = undefined;
            for (0..H) |j| xr[j] = @floatCast(@as(f16, @floatCast(bf16ToF32(x_u16[r * H + j]))));

            var g_v: [N]f32 = @splat(0.0);
            var u_v: [N]f32 = @splat(0.0);
            for (0..(N / 32)) |rsg| {
                for (0..tc_up) |tc| {
                    const sg_idx = rsg * tc_up + tc;
                    for (0..32) |lane| {
                        const out_r = rsg * 32 + lane;
                        const sc1 = cpuRowU4G128Scale(s1_raw, out_r, N, tc, tc_up);
                        const sc3 = cpuRowU4G128Scale(s3_raw, out_r, N, tc, tc_up);
                        var dec1: [128]f32 = undefined;
                        var dec3: [128]f32 = undefined;
                        cpuDecodeTrellisRow(w1_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, @intCast(sbits), 2, &dec1);
                        cpuDecodeTrellisRow(w3_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, @intCast(sbits), 2, &dec3);
                        var d1: f32 = 0.0;
                        var d3: f32 = 0.0;
                        for (0..128) |j| {
                            d1 += dec1[j] * xr[tc * 128 + j];
                            d3 += dec3[j] * xr[tc * 128 + j];
                        }
                        g_v[out_r] += d1 * sc1;
                        u_v[out_r] += d3 * sc3;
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
            for (0..(H / 32)) |rsg| {
                for (0..32) |lane| {
                    const out_r = rsg * 32 + lane;
                    var y_acc: f32 = 0.0;
                    for (0..tc_dn) |tc| {
                        const sg_idx = rsg * tc_dn + tc;
                        const sc2 = cpuRowU4G128Scale(s2_raw, out_r, H, tc, tc_dn);
                        var dec2: [128]f32 = undefined;
                        cpuDecodeTrellisRow(w2_u32[sg_idx * sg_words ..][0..sg_words], lane, NW, @intCast(sbits), 2, &dec2);
                        var d2: f32 = 0.0;
                        for (0..128) |j| d2 += dec2[j] * z_v[tc * 128 + j];
                        y_acc += d2 * sc2;
                    }
                    const ref_val = bf16ToF32(f32ToBf16(y_acc));
                    const idx = r * H + out_r;
                    max_err_sc = @max(max_err_sc, @abs(ref_val - bf16ToF32(sc_u16[idx])));
                    max_err_mma = @max(max_err_mma, @abs(ref_val - bf16ToF32(mma_u16[idx])));
                    if (p_up_nax64 != null and p_dn_nax64 != null) {
                        max_err_n64 = @max(max_err_n64, @abs(ref_val - bf16ToF32(n64_u16[idx])));
                    }
                    if (sbits == 12) {
                        max_err_s32 = @max(max_err_s32, @abs(ref_val - bf16ToF32(s32_u16[idx])));
                        if (p_tiles != null and p_up_bf64 != null and p_dn_h64 != null) {
                            max_err_bf = @max(max_err_bf, @abs(ref_val - bf16ToF32(bf_u16[idx])));
                        }
                    }
                }
            }
        }
        std.debug.print(
            "CPT-FP8 (cb=2) + ROW_U4_G128 (s={d}b): max_err scalar={d:.6} s32_f16={d:.6} mma={d:.6} nax_bf64={d:.6} nax64={d:.6}\n",
            .{ sbits, max_err_sc, max_err_s32, max_err_mma, max_err_bf, max_err_n64 },
        );
        try std.testing.expect(max_err_sc < 1e-3);
        try std.testing.expect(max_err_mma < 1e-3);
        if (p_up_nax64 != null and p_dn_nax64 != null) {
            try std.testing.expect(max_err_n64 < 1e-3);
        }
        if (sbits == 12) {
            try std.testing.expect(max_err_s32 < 1e-3);
            if (p_tiles != null and p_up_bf64 != null and p_dn_h64 != null) {
                try std.testing.expect(max_err_bf < 1e-3);
            }
        }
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
            w1: mtl.Buffer,
            s1: mtl.Buffer,
            w3: mtl.Buffer,
            s3: mtl.Buffer,
            w2: mtl.Buffer,
            s2: mtl.Buffer,
            xb: mtl.Buffer,
            xr: mtl.Buffer,
            ar: mtl.Buffer,
            eo: mtl.Buffer,
            sh: mtl.Buffer,
            sn: mtl.Buffer,
            tbl: mtl.Buffer,
            sl: mtl.Buffer,
            nsl: mtl.Buffer,
            pa: mtl.Buffer,
            wt: mtl.Buffer,
            lut: mtl.Buffer,
            rows: u32,
            sbits: u32,
            use_bf16_x: bool,
            use_mma: bool,
        ) f64 {
            const ua = UpArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .rate_q4_w1 = NW,
                .rate_q4_w3 = NW,
                .state_bits = sbits,
                .limit = LIMIT,
                .per_expert_data_w1 = w_up_exp_words * 4,
                .per_expert_data_w3 = w_up_exp_words * 4,
                .per_expert_scale_w1 = s_up_exp_cnt * 2,
                .per_expert_scale_w3 = s_up_exp_cnt * 2,
                .tier_w1 = @backingInt(sioq.Tier.trellis_i8),
                .tier_w3 = @backingInt(sioq.Tier.trellis_i8),
                .cb_w1 = @backingInt(sioq.Codebook.cpt_i8),
                .cb_w3 = @backingInt(sioq.Codebook.cpt_i8),
                .rot_l_w1 = 0,
                .rot_l_w3 = 0,
                .rot_r_w2 = 0,
                .state_bits_w3 = sbits,
                .x_is_bf16 = if (use_bf16_x) 1 else 0,
                .max_count = 0xFFFFFFFF,
            };
            const da = DownArgs{
                .hidden = H,
                .inter = N,
                .experts = E,
                .topk = TOPK,
                .rate_q4 = NW,
                .state_bits = sbits,
                .per_expert_data = w_dn_exp_words * 4,
                .per_expert_scale = s_dn_exp_cnt * 2,
                .tier = @backingInt(sioq.Tier.trellis_i8),
                .cb = @backingInt(sioq.Codebook.cpt_i8),
                .rot_l = 0,
                .max_count = 0xFFFFFFFF,
            };
            _ = use_mma;
            const tg_x: u32 = 256;
            const warmup: usize = 5;
            const iters: usize = 25;
            var total_s: f64 = 0.0;
            for (0..warmup + iters) |it| {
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
                enc.setBuffer(ar, 0, 16);
                enc.setBuffer(tbl, 0, 17);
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
                enc.setBuffer(tbl, 0, 10);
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

test "dsv41 sioq_dynamoe cold header parser rejects corrupt and mismatched headers fail-closed" {
    const t = std.testing;
    const makeValid = struct {
        fn build(shard_idx: u32, shard_count: u32) sioq.FileHeader {
            var h = std.mem.zeroes(sioq.FileHeader);
            h.magic = sioq.MAGIC_V9;
            h.version_major = sioq.VERSION_MAJOR_V9;
            h.header_bytes = @sizeOf(sioq.FileHeader);
            h.shard_count = shard_count;
            h.shard_index = shard_idx;
            h.layout_abi = @backingInt(sioq.LayoutAbi.apple_nax);
            h.payload_align_bytes = 16384;
            h.header_crc32 = computeHeaderCrc(&h);
            return h;
        }
    }.build;

    // Valid shard 0 and shard 1 pass
    const h0 = makeValid(0, 2);
    const parsed0 = try validateColdShardHeader(std.mem.asBytes(&h0), 0, null);
    try t.expectEqual(h0.layout_abi, parsed0.layout_abi);
    try t.expectEqual(@as(u32, 16384), parsed0.payload_align_bytes);
    const h1 = makeValid(1, 2);
    _ = try validateColdShardHeader(std.mem.asBytes(&h1), 1, &parsed0);

    // Valid v8 + canonical ABI + 65536 align passes
    var h_v8 = makeValid(0, 1);
    h_v8.version_major = sioq.VERSION_MAJOR_V8;
    h_v8.layout_abi = @backingInt(sioq.LayoutAbi.canonical);
    h_v8.payload_align_bytes = 65536;
    h_v8.header_crc32 = computeHeaderCrc(&h_v8);
    _ = try validateColdShardHeader(std.mem.asBytes(&h_v8), 0, null);

    // Truncated header
    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&h0)[0..128], 0, null));

    // Bad magic
    var bad_magic = h0;
    bad_magic.magic ^= 1;
    bad_magic.header_crc32 = computeHeaderCrc(&bad_magic);
    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&bad_magic), 0, null));

    // Unsupported version (< V8 or > V9)
    var bad_ver_lo = h0;
    bad_ver_lo.version_major = sioq.VERSION_MAJOR_V7;
    bad_ver_lo.header_crc32 = computeHeaderCrc(&bad_ver_lo);
    try t.expectError(error.Unsupported, validateColdShardHeader(std.mem.asBytes(&bad_ver_lo), 0, null));
    var bad_ver_hi = h0;
    bad_ver_hi.version_major = sioq.VERSION_MAJOR_V9 + 1;
    bad_ver_hi.header_crc32 = computeHeaderCrc(&bad_ver_hi);
    try t.expectError(error.Unsupported, validateColdShardHeader(std.mem.asBytes(&bad_ver_hi), 0, null));

    // Corrupt CRC
    var bad_crc = h0;
    bad_crc.header_crc32 ^= 0x1;
    try t.expectError(error.BadCrc, validateColdShardHeader(std.mem.asBytes(&bad_crc), 0, null));

    // Invalid layout_abi (gap value 14 and out-of-range 99)
    for ([_]u32{ 14, 15, 99 }) |abi| {
        var bad_abi = h0;
        bad_abi.layout_abi = abi;
        bad_abi.header_crc32 = computeHeaderCrc(&bad_abi);
        try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&bad_abi), 0, null));
    }

    // Unknown abi_flags
    var bad_flags = h0;
    bad_flags.abi_flags = ~sioq.AbiFlags.KNOWN_MASK;
    bad_flags.header_crc32 = computeHeaderCrc(&bad_flags);
    try t.expectError(error.Unsupported, validateColdShardHeader(std.mem.asBytes(&bad_flags), 0, null));

    // Zero or non-power-of-2 payload_align_bytes
    for ([_]u32{ 0, 3, 1000, 12288, 24576 }) |al| {
        var bad_align = h0;
        bad_align.payload_align_bytes = al;
        bad_align.header_crc32 = computeHeaderCrc(&bad_align);
        try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&bad_align), 0, null));
    }

    // Cross-shard mismatches (layout_abi, payload_align_bytes, version_major, shard_index)
    var mis_abi = h1;
    mis_abi.layout_abi = @backingInt(sioq.LayoutAbi.nv_sm12x);
    mis_abi.header_crc32 = computeHeaderCrc(&mis_abi);
    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&mis_abi), 1, &parsed0));

    var mis_align = h1;
    mis_align.payload_align_bytes = 4096;
    mis_align.header_crc32 = computeHeaderCrc(&mis_align);
    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&mis_align), 1, &parsed0));

    try t.expectError(error.BadSioqHeader, validateColdShardHeader(std.mem.asBytes(&h1), 0, null));
}

test "dsv41 metal sioq_dynamoe parseMixedExpertAux validation" {
    const t = std.testing;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const cb: u32 = @backingInt(sioq.Codebook.cpt_fp8);
    const sm: u32 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128);
    const min_sc = try expectedExpertScaleBytes(rows, cols, sm);
    const rates = [_]u16{ 8, 10, 12 };
    var entries: [3]sioq.ExpertTierEntry = undefined;
    var d_off: u64 = 0;
    var s_off: u64 = 0;
    for (rates, 0..) |rq, i| {
        const db: u64 = expectedExpertDataBytes(rows, cols, rq);
        entries[i] = .{
            .expert_id = @intCast(i),
            .sub_tier = @backingInt(sioq.Tier.trellis_i8),
            .codebook = @intCast(cb),
            .rate_q4 = rq,
            .flags = 0,
            .data_rel_off = d_off,
            .data_bytes = @intCast(db),
            .scale_rel_off = @intCast(s_off),
            .scale_bytes = @intCast(min_sc),
        };
        d_off += (db + 127) & ~@as(u64, 127);
        s_off += (min_sc + 1) & ~@as(u64, 1);
    }

    const parsed = try parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), 3, 0, 3, rows, cols, cb, sm, d_off, s_off);
    defer t.allocator.free(parsed);
    try t.expectEqual(@as(usize, 3), parsed.len);
    try t.expectEqual(@as(u16, 8), parsed[0].rate_q4);
    try t.expectEqual(@as(u16, 10), parsed[1].rate_q4);
    try t.expectEqual(@as(u16, 12), parsed[2].rate_q4);
    try t.expectEqual(entries[2].data_rel_off, parsed[2].data_rel_off);

    // Reject truncated aux table
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries)[0..32], 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject bad expert_id
    var bad = entries;
    bad[1].expert_id = 9;
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject odd rate_q4
    bad = entries;
    bad[0].rate_q4 = 9;
    bad[0].data_bytes = @intCast(expectedExpertDataBytes(rows, cols, 9));
    try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject wrong sub_tier
    bad = entries;
    bad[0].sub_tier = @backingInt(sioq.Tier.prq_i8);
    try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject mixed codebook
    bad = entries;
    bad[0].codebook = @backingInt(sioq.Codebook.cpt_i8);
    try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off, s_off));

    // Reject misaligned data_rel_off
    bad = entries;
    bad[1].data_rel_off += 4;
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), 3, 0, 3, rows, cols, cb, sm, d_off + 128, s_off));

    // Reject OOB data_bytes / scale_bytes
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), 3, 0, 3, rows, cols, cb, sm, d_off - 1, s_off));
    try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), 3, 0, 3, rows, cols, cb, sm, d_off, s_off - 1));
}

test "dsv41 metal sioq_dynamoe validateHiHeaderFd shared-source accept and fail-closed reject" {
    const t = std.testing;
    const weights_sha: [32]u8 = @splat(0xAB);
    const source_sha: [32]u8 = @splat(0x5A);
    const zero_sha: [32]u8 = @splat(0);
    const bad_sha: [32]u8 = @splat(0xCD);
    const fsz: usize = 65536 * 2;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const fname = "layer_00.sioqhi";
    var fbuf: [std.fs.max_path_bytes]u8 = undefined;
    const fpath_len = try std.Io.Dir.realPathFile(tmp.dir, t.io, ".", &fbuf);
    const full = try std.fmt.allocPrintSentinel(t.allocator, "{s}/{s}", .{ fbuf[0..fpath_len], fname }, 0);
    defer t.allocator.free(full);

    const writeHdr = struct {
        fn run(io: std.Io, dir: std.Io.Dir, name: []const u8, h_in: sioq.HiCompanionHeader, size: usize) !void {
            var h = h_in;
            h.header_crc32 = 0;
            h.header_crc32 = sioq.crc32c(std.mem.asBytes(&h), 0);
            const wf = try dir.createFile(io, name, .{ .truncate = true });
            defer wf.close(io);
            try wf.writeStreamingAll(io, std.mem.asBytes(&h));
            var z: [256]u8 = @splat(0);
            try wf.writePositionalAll(io, &z, size - z.len);
        }
    }.run;

    var hdr: sioq.HiCompanionHeader = std.mem.zeroes(sioq.HiCompanionHeader);
    hdr.magic = sioq.HI_COMPANION_MAGIC;
    hdr.version_major = sioq.HI_HEADER_VERSION;
    hdr.header_bytes = @sizeOf(sioq.HiCompanionHeader);
    hdr.layout_abi = @backingInt(sioq.LayoutAbi.apple_nax);
    hdr.payload_align_bytes = sioq.HI_ALIGN_UNIVERSAL;
    hdr.cold_tier = @backingInt(sioq.Tier.trellis_i8);
    hdr.hot_tier = @backingInt(sioq.Tier.mxfp4);
    hdr.companion_kind = @backingInt(sioq.HiCompanionKind.full_replace);
    hdr.flags = sioq.HI_FLAG_SEALED | sioq.HI_FLAG_SHARED_SOURCE;
    hdr.num_model_layers = 1;
    hdr.num_moe_layers = 1;
    hdr.num_experts = 1;
    hdr.hidden_dim = 128;
    hdr.moe_inter_dim = 128;
    hdr.sub_n_cols = 128;
    hdr.file_bytes = fsz;
    hdr.payload_offset = 65536;
    hdr.up_bytes = 32768;
    hdr.dn_bytes = 32768;
    hdr.expert_stride = 65536;
    hdr.target_weights_sha256 = source_sha;

    try writeHdr(t.io, tmp.dir, fname, hdr, fsz);
    const fd = posix_c.open(full, O_RDONLY);
    try t.expect(fd >= 0);
    defer _ = posix_c.close(fd);

    // Accept FULL_REPLACE with matching non-zero source_sha (even when weights_sha differs)
    const parsed = try validateHiHeaderFd(fd, weights_sha, source_sha);
    try t.expect((parsed.flags & sioq.HI_FLAG_SHARED_SOURCE) != 0);
    // Reject zero or mismatched source_sha
    try t.expectError(error.KeyMismatch, validateHiHeaderFd(fd, weights_sha, zero_sha));
    try t.expectError(error.KeyMismatch, validateHiHeaderFd(fd, weights_sha, bad_sha));

    // Reject non-FULL_REPLACE kinds
    hdr.companion_kind = @backingInt(sioq.HiCompanionKind.refinement_plane);
    try writeHdr(t.io, tmp.dir, fname, hdr, fsz);
    try t.expectError(error.Unsupported, validateHiHeaderFd(fd, weights_sha, source_sha));

    // Without SHARED_SOURCE, match strictly against weights_sha
    hdr.companion_kind = @backingInt(sioq.HiCompanionKind.full_replace);
    hdr.flags = sioq.HI_FLAG_SEALED;
    hdr.target_weights_sha256 = weights_sha;
    try writeHdr(t.io, tmp.dir, fname, hdr, fsz);
    _ = try validateHiHeaderFd(fd, weights_sha, zero_sha);
    try t.expectError(error.KeyMismatch, validateHiHeaderFd(fd, bad_sha, source_sha));
}
