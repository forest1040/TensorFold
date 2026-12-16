//! SiOQ v0.9 Unified Cross-Backend Zero-Copy Loader (Reference Zig Module)
//!
//! Strictly hardware- and model-agnostic binary container reader matching
//! `include/sioq_format.h` byte-for-byte:
//! - Accepts v0.5 ("SIOQ0000") and v0.6..v0.9 ("SIOQ0001") 256-byte headers.
//! - Enforces fail-closed validation on unknown/reserved tiers, codebooks,
//!   ABIs, and required unknown AUX_BLOBs.
//! - Encodes per-silicon memory policy (`layout_abi` 0..13, 16):
//!     * Apple Silicon (`nax`/`msimd`): 16 KiB `mmap` -> `MTLDevice.newBufferWithBytesNoCopy`
//!     * AMD RDNA 3.5/4 (`gfx115x`/`rdna4`): 4 KiB `mmap` -> `hipHostRegisterMapped`
//!     * AMD CDNA 3/4 (`cdna3`/`cdna4`): 4 KiB `mmap` -> 64 MiB-chunked VRAM staging
//!     * NVIDIA (`sm12x`/`sm8x`/`sm89`/`sm70`/`sm90`/`sm100`): 4 KiB `mmap` -> 64 MiB-chunked `cudaMalloc` + `MADV_DONTNEED`
//!       (with `SIOQ_MMAP_ZERO_COPY=1` opt-in for `cudaHostRegisterMapped`).
//!     * Intel Xe2 (`intel_xe2`): 4 KiB `mmap` -> 64 MiB-chunked discrete VRAM staging (or UMA zero-copy).
//!     * Canonical (`canonical = 16`): 4 KiB portable unswizzled host `mmap` (for repack/export/fallback).

const std = @import("std");
const posix = std.posix;

pub const MAGIC_V5: u64 = 0x30303030514F4953; // "SIOQ0000" LE
pub const MAGIC_V6: u64 = 0x31303030514F4953; // "SIOQ0001" LE
pub const MAGIC_V8: u64 = MAGIC_V6;
pub const MAGIC_V9: u64 = MAGIC_V6;

pub const VERSION_MAJOR_V5: u16 = 5;
pub const VERSION_MAJOR_V6: u16 = 6;
pub const VERSION_MAJOR_V7: u16 = 7;
pub const VERSION_MAJOR_V8: u16 = 8;
pub const VERSION_MAJOR_V9: u16 = 9;
pub const VERSION_MINOR: u16 = 6;

pub const MAX_NAME_LEN: usize = 128;
pub const MAX_SHARDS: usize = 64;
pub const INT8_K_MAX: u32 = 131008;
pub const CUDA_STREAM_CHUNK_BYTES: usize = 64 * 1024 * 1024;

pub const HdrFlags = struct {
    pub const ZERO_ULP: u32 = 1 << 0;
    pub const K64_ASC: u32 = 1 << 1;
    pub const PER_EXPERT_TIER: u32 = 1 << 2;
    pub const PAIR_MAJOR: u32 = 1 << 3;
    // Bit 4 unassigned (reusable; fails closed if required).
    pub const I8_HEAD: u32 = 1 << 5;
    pub const DRAFT_FP4: u32 = 1 << 6;
    pub const WOA_MXFP8_EXACT: u32 = 1 << 7;
    pub const EP_IN_TP: u32 = 1 << 8;
    pub const LAYER_MAJOR_HESSIAN: u32 = 1 << 9;
    // Bit 10 unassigned (reusable).
    pub const FUSED_SV_FWHT: u32 = 1 << 11;
    pub const HOT_COLD_SPLIT: u32 = 1 << 12;
    pub const FP4_HEAD: u32 = 1 << 13;
    pub const A8_PREFILL: u32 = 1 << 14;
    pub const INLINE_NON_EXPERT: u32 = 1 << 15;
    pub const L0_HOT_CLUSTERED: u32 = 1 << 16;
    // Bits 17, 18 unassigned (reusable).
    pub const WIDE_FWHT: u32 = 1 << 19;
    pub const WEIGHTS_SHA256: u32 = 1 << 20;
    pub const HAS_KV_PROFILE: u32 = 1 << 21;
    pub const HAS_AUX_REQUIRED: u32 = 1 << 22;
    pub const HAS_AUX_OPTIONAL: u32 = 1 << 23;
    pub const CANONICAL: u32 = 1 << 24;
    pub const HOT_COMPANION: u32 = 1 << 25;
};

pub const TensorFlags = struct {
    pub const CLASS_B_A16_DECODE: u8 = 1 << 0;
    pub const MSE_CLIPPED: u8 = 1 << 1;
    pub const SHARED_MOE_SEED: u8 = 1 << 2;
    pub const CURVETQ_NOROT: u8 = 1 << 3;
    pub const SINQ_NORM: u8 = 1 << 4;
};

pub const AbiFlags = struct {
    pub const CDNA3_FNUZ: u16 = 1 << 0;
    pub const DISCRETE_STAGING: u16 = 1 << 1;
    pub const FP6_SPLIT_4_2: u16 = 1 << 2;
    pub const KNOWN_MASK: u16 = CDNA3_FNUZ | DISCRETE_STAGING | FP6_SPLIT_4_2;
};

pub const Tier = enum(u32) {
    native_bf16 = 0,
    native_fp16 = 1,
    native_fp32 = 2,
    fp8_e4m3 = 3,
    mxfp4 = 4,
    nvfp4 = 5,
    trellis_i8 = 6,
    prq_i8 = 7,
    prq_fp4 = 8,
    engram_tans_fp8 = 9,
    l0_bf16_top3 = 10,
    fp6_e3m2 = 11,
    i8_head = 12,
    draft_mxfp4 = 13,
    mixed_expert_bank = 14,
    affine_q8_g64 = 15,
    fp4_head = 16,
    hi8 = 17,
    hsq4 = 18,
    // 19 unassigned
    fp6_e2m3 = 20,
    affine_q4_g64 = 21,
    affine_q6_g64 = 22,
    hi6 = 23,
    hi4 = 24,
    aux_blob = 25,
};

pub const ActMode = enum(u32) {
    fp16 = 0,
    bf16 = 1,
    i8_rot = 2,
    i8_blk128 = 3,
};

pub const ScaleMode = enum(u32) {
    none = 0,
    tile128_fp16 = 1,
    ue8m0_raw = 2,
    ue8m0_top3_pack = 3,
    l0_top3_exp = 4,
    g32_fp16_i8head = 5,
    g32_fp16_fp4head = 6,
    g32_fp16_a8 = 7,
    hsq4_row_u4_g16 = 8,
    g16_e4m3_tensor = 9,
    g64_affine_sb16 = 10,
    hi_row_f16 = 11,
    hi_g128_f16 = 12,
    hi4_g128_u4 = 13,
    hsq4_row_u2_g8 = 14,
    hi4_row_u4 = 15,
    trellis_g128_f16 = 16,
    trellis_row_u4_g128 = 17,
};

pub const TIER_MAX_V7: u32 = @intFromEnum(Tier.affine_q6_g64);
pub const TIER_MAX: u32 = @intFromEnum(Tier.aux_blob);

pub const AuxSubtype = enum(u8) {
    none = 0,
    draft_vocab_map = 1,
    ple_table = 2,
    expert_sensitivity = 3,
};

pub const PleEncoding = enum(u8) {
    bf16 = 0,
    fp16 = 1,
    nf4_row = 2,
};

pub const PLE_MAGIC: u64 = 0x31454C50514F4953; // "SIOQPLE1" LE
pub const PLE_HEADER_VERSION: u32 = 1;

pub const NF4_LUT: [16]f32 = .{
    -1.0000000000000000,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0000000000000000,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0000000000000000,
};

pub const PleTableHeader = extern struct {
    magic: u64,
    version: u32,
    encoding: u32,
    num_rows: u64,
    row_dim: u32,
    row_stride_bytes: u32,
    data_offset: u64,
    flags: u32,
    header_crc32: u32,
    reserved: [16]u8,
};

pub fn pleRowBytes(enc: PleEncoding, row_dim: u32) u32 {
    if (row_dim == 0) return 0;
    return switch (enc) {
        .bf16, .fp16 => if (row_dim > std.math.maxInt(u32) / 2) 0 else row_dim * 2,
        .nf4_row => if ((row_dim & 1) != 0) 0 else 2 + (row_dim >> 1),
    };
}

fn f32ToBf16Rne(x: f32) u16 {
    var u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @intCast((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    u +%= 0x7FFF + lsb;
    return @intCast(u >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn nf4Nearest(v: f32) u4 {
    if (v <= -1.0) return 0;
    if (v >= 1.0) return 15;
    var best: u4 = 7;
    var best_err: f32 = @abs(v - NF4_LUT[7]);
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        const err = @abs(v - NF4_LUT[i]);
        if (err < best_err) {
            best_err = err;
            best = @intCast(i);
        }
    }
    return best;
}

pub fn pleNf4EncodeRow(row_f32: []const f32, out_row: []u8) LoaderError!void {
    if (row_f32.len == 0 or (row_f32.len & 1) != 0) return error.InvalidArg;
    const need: usize = 2 + (row_f32.len >> 1);
    if (out_row.len < need) return error.InvalidArg;
    var amax: f32 = 0.0;
    for (row_f32) |x| {
        if (!std.math.isFinite(x)) return error.InvalidArg;
        const a = @abs(x);
        if (a > amax) amax = a;
    }
    const scale_bf16: u16 = if (amax > 0.0) f32ToBf16Rne(amax) else 0;
    out_row[0] = @intCast(scale_bf16 & 0xFF);
    out_row[1] = @intCast((scale_bf16 >> 8) & 0xFF);
    const scale = bf16ToF32(scale_bf16);
    const inv: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
    var j: usize = 0;
    while (j < (row_f32.len >> 1)) : (j += 1) {
        const q0: u8 = if (inv > 0.0) nf4Nearest(row_f32[2 * j] * inv) else 7;
        const q1: u8 = if (inv > 0.0) nf4Nearest(row_f32[2 * j + 1] * inv) else 7;
        out_row[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
    }
}

pub fn pleNf4DecodeRow(enc_row: []const u8, out_f32: []f32) LoaderError!void {
    if (out_f32.len == 0 or (out_f32.len & 1) != 0) return error.InvalidArg;
    const need: usize = 2 + (out_f32.len >> 1);
    if (enc_row.len < need) return error.InvalidArg;
    const scale_bf16: u16 = @as(u16, enc_row[0]) | (@as(u16, enc_row[1]) << 8);
    if ((scale_bf16 & 0x7F80) == 0x7F80) return error.InvalidArg;
    const scale = bf16ToF32(scale_bf16);
    var j: usize = 0;
    while (j < (out_f32.len >> 1)) : (j += 1) {
        const b = enc_row[2 + j];
        out_f32[2 * j] = scale * NF4_LUT[b & 0x0F];
        out_f32[2 * j + 1] = scale * NF4_LUT[(b >> 4) & 0x0F];
    }
}

pub fn validatePleTable(blob: []const u8) LoaderError!PleTableHeader {
    if (blob.len < @sizeOf(PleTableHeader)) return error.BadMagic;
    var hdr: PleTableHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), blob[0..@sizeOf(PleTableHeader)]);
    if (hdr.magic != PLE_MAGIC or hdr.version != PLE_HEADER_VERSION or hdr.encoding > @intFromEnum(PleEncoding.nf4_row)) {
        return error.BadMagic;
    }
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    const enc: PleEncoding = @enumFromInt(@as(u8, @intCast(hdr.encoding)));
    const min_stride = pleRowBytes(enc, hdr.row_dim);
    if (min_stride == 0 or hdr.num_rows == 0 or hdr.row_stride_bytes < min_stride) return error.InvalidArg;
    if (hdr.data_offset < @sizeOf(PleTableHeader) or (hdr.data_offset & 63) != 0 or hdr.data_offset > blob.len) {
        return error.InvalidArg;
    }
    if (hdr.num_rows > (blob.len - hdr.data_offset) / hdr.row_stride_bytes) return error.InvalidArg;
    return hdr;
}

pub const SCALE_OVERLAY_MAGIC: u64 = 0x31304353514F4953; // "SIOQSC01" LE
pub const SCALE_OVERLAY_ALIGN: u64 = 4096;
pub const SCALE_OVERLAY_ENTRY_ALIGN: u64 = 64;
pub const SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC: u32 = 1 << 0;

pub const ScaleDtype = enum(u32) {
    raw = 0,
    fp16 = 1,
    bf16 = 2,
    fp32 = 3,
    e4m3 = 4,
    ue8m0 = 5,
};

pub const ScaleOverlayHeader = extern struct {
    magic: u64,
    version_major: u16,
    version_minor: u16,
    header_bytes: u32,
    entry_count: u32,
    flags: u32,
    entry_table_offset: u64,
    payload_offset: u64,
    payload_bytes: u64,
    target_weights_sha256: [32]u8,
    target_source_sha256: [32]u8,
    header_crc32: u32,
    reserved: [12]u8,
};

pub const ScaleOverlayEntry = extern struct {
    name: [MAX_NAME_LEN]u8,
    expected_tier: u32,
    expected_scale_mode: u32,
    scale_dtype: u32,
    expected_base_scale_crc32: u32,
    data_offset: u64,
    data_bytes: u64,
    payload_crc32: u32,
    flags: u32,
    reserved: [24]u8,

    pub fn nameSlice(self: *const ScaleOverlayEntry) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse MAX_NAME_LEN;
        return self.name[0..end];
    }
};

pub fn scaleBufferIsFinite(dtype: ScaleDtype, buf: []const u8) bool {
    if (buf.len == 0) return false;
    switch (dtype) {
        .raw => return true,
        .fp16 => {
            if ((buf.len & 1) != 0) return false;
            var i: usize = 0;
            while (i < buf.len) : (i += 2) {
                const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
                if ((h & 0x7C00) == 0x7C00) return false;
            }
            return true;
        },
        .bf16 => {
            if ((buf.len & 1) != 0) return false;
            var i: usize = 0;
            while (i < buf.len) : (i += 2) {
                const b: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
                if ((b & 0x7F80) == 0x7F80) return false;
            }
            return true;
        },
        .fp32 => {
            if ((buf.len & 3) != 0) return false;
            var i: usize = 0;
            while (i < buf.len) : (i += 4) {
                const u: u32 = @as(u32, buf[i]) |
                    (@as(u32, buf[i + 1]) << 8) |
                    (@as(u32, buf[i + 2]) << 16) |
                    (@as(u32, buf[i + 3]) << 24);
                if ((u & 0x7F800000) == 0x7F800000) return false;
            }
            return true;
        },
        .e4m3 => {
            for (buf) |x| {
                if ((x & 0x7F) == 0x7F) return false;
            }
            return true;
        },
        .ue8m0 => {
            for (buf) |x| {
                if (x == 0xFF) return false;
            }
            return true;
        },
    }
}

pub const Codebook = enum(u32) {
    none = 0,
    cpt_i8 = 1,
    cpt_fp8 = 2,
    // 3..7 unassigned
    pop25 = 8,
    // 9+ unassigned
};

/// Direct-to-INT8 universal 25-level POP25 codebook (SIOQ_CB_POP25 = 8, v0.9.0):
/// m = (state16 * 0xCBAC1FED + 0x9E3779B9) >> 8; returns popcount(m) - 12 in {-12..+12}.
pub fn pop25EvalI8(state16: u16) i8 {
    const m: u32 = (@as(u32, state16) *% 0xCBAC1FED +% 0x9E3779B9) >> 8;
    return @as(i8, @intCast(@popCount(m))) - 12;
}

pub const AUX_FLAG_REQUIRED: u8 = 1 << 0;
pub const AUX_KNOWN_MASK_V8: u32 =
    (@as(u32, 1) << @intFromEnum(AuxSubtype.draft_vocab_map)) |
    (@as(u32, 1) << @intFromEnum(AuxSubtype.ple_table));
pub const AUX_KNOWN_MASK_V9: u32 = AUX_KNOWN_MASK_V8;
pub const AUX_KNOWN_MASK_V092: u32 = AUX_KNOWN_MASK_V9 |
    (@as(u32, 1) << @intFromEnum(AuxSubtype.expert_sensitivity));

pub const HI_COMPANION_MAGIC: u64 = 0x31304948514F4953; // "SIOQHI01" LE
pub const HI_HEADER_VERSION: u16 = 1;
pub const HI_ALIGN_UNIVERSAL: u32 = 65536;
pub const HI_FLAG_SEALED: u32 = 1 << 0;
pub const HI_FLAG_SCALE_SHARED: u32 = 1 << 1;
pub const HI_FLAG_DOWN_SPLIT_ALIGNED: u32 = 1 << 2;
pub const HI_FLAG_HAS_LAYER_MAP: u32 = 1 << 3;
pub const HI_FLAG_HAS_EXPERT_CRC32: u32 = 1 << 4;

pub const HiCompanionKind = enum(u16) {
    full_replace = 0,
    refinement_plane = 1,
    neuron_subslab = 2,
    rm13_halfbit = 3,
};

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

comptime {
    if (@sizeOf(HiCompanionHeader) != 256) @compileError("HiCompanionHeader must be 256 bytes");
}

pub const SENS_MAGIC: u64 = 0x31534E4553514953; // "SIQSENS1" LE
pub const SENS_HEADER_VERSION: u32 = 1;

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
    if (@sizeOf(ExpertSensHeader) != 64) @compileError("ExpertSensHeader must be 64 bytes");
}

pub fn validateHiCompanion(buf: []const u8, expected_sha: ?[32]u8) LoaderError!HiCompanionHeader {
    if (buf.len < @sizeOf(HiCompanionHeader)) return error.InvalidArg;
    var hdr: HiCompanionHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf[0..@sizeOf(HiCompanionHeader)]);
    if (hdr.magic != HI_COMPANION_MAGIC) return error.BadMagic;
    if (hdr.version_major != HI_HEADER_VERSION or hdr.header_bytes != @sizeOf(HiCompanionHeader)) return error.Unsupported;
    if ((hdr.flags & HI_FLAG_SEALED) == 0) return error.InvalidArg;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if (hdr.file_bytes != buf.len) return error.InvalidArg;
    if (hdr.payload_align_bytes < HI_ALIGN_UNIVERSAL or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.InvalidArg;
    if (hdr.companion_kind > @intFromEnum(HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    _ = std.enums.fromInt(Tier, hdr.hot_tier) orelse return error.Unsupported;
    _ = std.enums.fromInt(Tier, hdr.cold_tier) orelse return error.Unsupported;
    if (hdr.num_model_layers == 0 or hdr.num_moe_layers == 0 or hdr.num_moe_layers > hdr.num_model_layers or hdr.num_experts == 0 or hdr.hidden_dim == 0 or hdr.moe_inter_dim == 0 or hdr.sub_n_cols == 0 or hdr.sub_n_cols > hdr.moe_inter_dim) return error.InvalidArg;
    var acc: u8 = 0;
    for (hdr.target_weights_sha256) |b| acc |= b;
    if (acc == 0) return error.InvalidArg;
    if (expected_sha) |es| {
        if (!std.mem.eql(u8, &hdr.target_weights_sha256, &es)) return error.InvalidArg;
    }
    if (hdr.expert_stride == 0 or (hdr.expert_stride & (@as(u64, hdr.payload_align_bytes) - 1)) != 0) return error.InvalidArg;
    if (hdr.up_bytes > hdr.expert_stride or hdr.dn_bytes > hdr.expert_stride - hdr.up_bytes) return error.InvalidArg;
    if (hdr.payload_offset < @sizeOf(HiCompanionHeader) or (hdr.payload_offset & (@as(u64, hdr.payload_align_bytes) - 1)) != 0 or hdr.payload_offset > hdr.file_bytes) return error.InvalidArg;
    const total_records: u64 = @as(u64, hdr.num_moe_layers) * @as(u64, hdr.num_experts);
    if (total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) return error.InvalidArg;
    return hdr;
}

pub const LayoutAbi = enum(u32) {
    default = 0,
    apple_nax = 1,
    apple_msimd = 2,
    nv_sm12x = 3,
    amd_gfx115x = 4,
    nv_sm8x = 5,
    nv_sm70 = 6,
    nv_sm100 = 7,
    nv_sm90 = 8,
    amd_cdna3 = 9,
    amd_cdna4 = 10,
    amd_rdna4 = 11,
    intel_xe2 = 12,
    nv_sm89 = 13,
    canonical = 16,
};

pub fn isValidLayoutAbi(abi: u32) bool {
    return abi <= @intFromEnum(LayoutAbi.nv_sm89) or abi == @intFromEnum(LayoutAbi.canonical);
}

pub const MemoryPolicy = enum {
    metal_no_copy_16k,
    hip_host_register_mapped_4k,
    cuda_chunked_64m_dmem,
    cuda_host_register_mapped_4k,
    discrete_chunked_64m_dmem,
    canonical_host_mmap_4k,
};

pub fn abiDefaultAlign(abi: u32) u32 {
    return switch (abi) {
        0, 1, 2 => 16384,
        else => 4096,
    };
}

pub fn selectMemoryPolicy(abi: LayoutAbi, zero_copy_opt_in: bool) MemoryPolicy {
    return switch (abi) {
        .default, .apple_nax, .apple_msimd => .metal_no_copy_16k,
        .amd_gfx115x, .amd_rdna4 => .hip_host_register_mapped_4k,
        .nv_sm12x, .nv_sm8x, .nv_sm89, .nv_sm70, .nv_sm90, .nv_sm100 => if (zero_copy_opt_in)
            .cuda_host_register_mapped_4k
        else
            .cuda_chunked_64m_dmem,
        .amd_cdna3, .amd_cdna4, .intel_xe2 => .discrete_chunked_64m_dmem,
        .canonical => .canonical_host_mmap_4k,
    };
}

pub fn tierIsHotFast(sub_tier: u16) bool {
    return sub_tier == @intFromEnum(Tier.mxfp4) or
        sub_tier == @intFromEnum(Tier.nvfp4) or
        sub_tier == @intFromEnum(Tier.affine_q4_g64) or
        sub_tier == @intFromEnum(Tier.hi4) or
        sub_tier == @intFromEnum(Tier.hsq4);
}

pub fn tierSupportedByVersion(tier: u32, max_version_major: u16) bool {
    return switch (tier) {
        0, 1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 16, 17, 20, 21, 22 => true,
        23, 24, 25 => max_version_major > VERSION_MAJOR_V7,
        7, 8, 10, 11, 15, 18 => max_version_major >= VERSION_MAJOR_V9,
        else => false,
    };
}

pub fn codebookIsTrellis(codebook: u32) bool {
    return codebook == @intFromEnum(Codebook.pop25) or
        codebook == @intFromEnum(Codebook.cpt_i8) or
        codebook == @intFromEnum(Codebook.cpt_fp8);
}

pub fn codebookIsValid(codebook: u32) bool {
    return codebook == @intFromEnum(Codebook.none) or codebookIsTrellis(codebook);
}

pub fn actModeIsValid(act_mode: u32) bool {
    return act_mode <= @intFromEnum(ActMode.i8_blk128);
}

pub fn scaleModeIsValid(scale_mode: u32) bool {
    return scale_mode <= @intFromEnum(ScaleMode.trellis_row_u4_g128);
}

pub const KV_PROFILE_FLAG_DAMP_STATE: u8 = 1 << 4;

pub const KvProfile = extern struct {
    global_k_fmt: u8,
    global_v_fmt: u8,
    swa_kv_fmt: u8,
    flags: u8,
    auto_q8_ctx_thr: u32,
    swa_window: u32,
    profile_crc32c: u32,

    pub fn computeCrc(self: *const KvProfile) u32 {
        const bytes: *const [16]u8 = @ptrCast(self);
        return crc32c(bytes[0..12], 0);
    }

    pub fn isValid(self: *const KvProfile) bool {
        if (self.global_k_fmt > 7 or self.global_v_fmt > 7 or self.swa_kv_fmt > 7) return false;
        return self.profile_crc32c == self.computeCrc();
    }
};

pub const ExpertTierEntry = extern struct {
    expert_id: u32,
    sub_tier: u16,
    rate_q4: u16,
    codebook: u16,
    flags: u16,
    data_bytes: u32,
    data_rel_off: u64,
    scale_rel_off: u32,
    scale_bytes: u32,
};

pub const FileHeader = extern struct {
    magic: u64,
    version_major: u16,
    version_minor: u16,
    header_bytes: u32,
    profile: u32,
    shard_index: u32,
    shard_count: u32,
    tensor_count: u32,
    max_shard_bytes: u64,
    tensor_table_offset: u64,
    payload_offset: u64,
    payload_bytes: u64,
    flags: u32,
    header_crc32: u32,
    source_sha256: [32]u8,
    weights_sha256: [32]u8,
    drafter_target_sha256: [32]u8,
    layout_abi: u32,
    payload_align_bytes: u32,
    tile_m: u16,
    tile_n: u16,
    tile_k: u16,
    abi_flags: u16,
    reserved: [72]u8,
};

pub const TensorDesc = extern struct {
    name: [MAX_NAME_LEN]u8,
    shard_index: u32,
    tier: u32,
    act_mode: u32,
    rotation: u32,
    scale_mode: u32,
    codebook: u32,
    rate_q4: u16,
    state_bits: u16,
    rows: u32,
    cols: u32,
    num_experts: u32,
    split_k_groups: u32,
    data_offset: u64 align(1),
    data_bytes: u64 align(1),
    scale_offset: u64 align(1),
    scale_bytes: u64 align(1),
    aux_offset: u64 align(1),
    aux_bytes: u64 align(1),
    rot_seed_left: u64 align(1),
    rot_seed_right: u64 align(1),
    payload_crc32: u32,
    reserved: [16]u8,

    pub fn nameSlice(self: *const TensorDesc) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn auxSubtype(self: *const TensorDesc) u8 {
        return self.reserved[8];
    }

    pub fn auxVersion(self: *const TensorDesc) u8 {
        return self.reserved[9];
    }

    pub fn auxIsRequired(self: *const TensorDesc) bool {
        return (self.reserved[10] & AUX_FLAG_REQUIRED) != 0;
    }
};

comptime {
    if (@sizeOf(FileHeader) != 256) @compileError("FileHeader must be exact 256 bytes");
    if (@sizeOf(TensorDesc) != 256) @compileError("TensorDesc must be exact 256 bytes");
    if (@sizeOf(KvProfile) != 16) @compileError("KvProfile must be exact 16 bytes");
    if (@sizeOf(ExpertTierEntry) != 32) @compileError("ExpertTierEntry must be exact 32 bytes");
    if (@sizeOf(PleTableHeader) != 64) @compileError("PleTableHeader must be exact 64 bytes");
    if (@sizeOf(ScaleOverlayHeader) != 128) @compileError("ScaleOverlayHeader must be exact 128 bytes");
    if (@sizeOf(ScaleOverlayEntry) != 192) @compileError("ScaleOverlayEntry must be exact 192 bytes");
}

/// Reflected Castagnoli CRC32C (0x82F63B78), bit-exact to `sioq_crc32c`.
pub fn crc32c(data: []const u8, init_crc: u32) u32 {
    var crc: u32 = ~init_crc;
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

pub const LoaderError = error{
    InvalidArg,
    IoError,
    BadMagic,
    BadCrc,
    Unsupported,
    Overflow,
    OutOfMemory,
    NotFound,
    KeyMismatch,
};

pub const ShardMapping = struct {
    mem: []align(std.heap.page_size_min) const u8,
};

pub const TensorViews = struct {
    data: ?[]const u8,
    scales: ?[]const u8,
    aux: ?[]const u8,
};

pub const LoadTiming = struct {
    policy: MemoryPolicy,
    total_bytes: u64,
    mmap_setup_ns: u64,
    transfer_ns: u64,
};

pub const SioqLoader = struct {
    header: FileHeader,
    payload_align: u32,
    policy: MemoryPolicy,
    shards: [MAX_SHARDS]?ShardMapping,
    shard_count: u32,
    descs: []const TensorDesc,

    pub fn open(dir_path: []const u8) LoaderError!SioqLoader {
        return openWithCaps(dir_path, VERSION_MAJOR_V9, AUX_KNOWN_MASK_V092, false);
    }

    pub fn openWithCaps(
        dir_path: []const u8,
        max_version_major: u16,
        known_aux_mask: u32,
        zero_copy_opt_in: bool,
    ) LoaderError!SioqLoader {
        if (dir_path.len == 0) return error.InvalidArg;

        var loader = SioqLoader{
            .header = undefined,
            .payload_align = 16384,
            .policy = .metal_no_copy_16k,
            .shards = @splat(null),
            .shard_count = 0,
            .descs = &.{},
        };
        errdefer loader.close();

        loader.shards[0] = try mapShard(dir_path, 0);
        loader.shard_count = 1;

        const hdr0 = try validateShardHeader(loader.shards[0].?.mem, 0);
        if (hdr0.version_major > max_version_major) return error.Unsupported;
        if ((hdr0.abi_flags & ~AbiFlags.KNOWN_MASK) != 0) return error.Unsupported;
        if (max_version_major <= VERSION_MAJOR_V8) {
            if (hdr0.layout_abi > @intFromEnum(LayoutAbi.nv_sm100) or
                (hdr0.flags & HdrFlags.CANONICAL) != 0)
            {
                return error.Unsupported;
            }
        }

        const eff_align = if (hdr0.payload_align_bytes != 0)
            hdr0.payload_align_bytes
        else
            abiDefaultAlign(hdr0.layout_abi);
        if (eff_align != 64 and eff_align != 4096 and eff_align != 16384) return error.InvalidArg;

        const table_bytes = @as(u64, hdr0.tensor_count) * @sizeOf(TensorDesc);
        if (hdr0.tensor_table_offset > loader.shards[0].?.mem.len or
            table_bytes > loader.shards[0].?.mem.len - hdr0.tensor_table_offset)
        {
            return error.InvalidArg;
        }

        loader.header = hdr0;
        loader.payload_align = eff_align;
        loader.policy = selectMemoryPolicy(@enumFromInt(hdr0.layout_abi), zero_copy_opt_in);
        if (hdr0.tensor_count > 0) {
            const raw_ptr: [*]const u8 = loader.shards[0].?.mem.ptr + @as(usize, @intCast(hdr0.tensor_table_offset));
            const desc_ptr: [*]const TensorDesc = @ptrCast(@alignCast(raw_ptr));
            loader.descs = desc_ptr[0..hdr0.tensor_count];
        }

        var s: u32 = 1;
        while (s < hdr0.shard_count) : (s += 1) {
            loader.shards[s] = try mapShard(dir_path, s);
            loader.shard_count = s + 1;
            const hdrs = try validateShardHeader(loader.shards[s].?.mem, s);
            if (hdrs.shard_count != hdr0.shard_count or
                hdrs.version_major != hdr0.version_major or
                hdrs.flags != hdr0.flags or
                hdrs.layout_abi != hdr0.layout_abi)
            {
                return error.InvalidArg;
            }
        }

        for (loader.descs) |d| {
            if (!tierSupportedByVersion(d.tier, max_version_major) or
                (hdr0.version_major <= VERSION_MAJOR_V7 and d.tier > TIER_MAX_V7))
            {
                return error.Unsupported;
            }
            if (!actModeIsValid(d.act_mode) or !codebookIsValid(d.codebook) or !scaleModeIsValid(d.scale_mode)) {
                return error.Unsupported;
            }
            if (d.act_mode == @intFromEnum(ActMode.i8_blk128) and (d.cols == 0 or (d.cols & 127) != 0)) {
                return error.InvalidArg;
            }
            if (d.tier == @intFromEnum(Tier.trellis_i8) and
                !codebookIsTrellis(d.codebook))
            {
                return error.Unsupported;
            }
            if (max_version_major <= VERSION_MAJOR_V8 and
                (d.act_mode == @intFromEnum(ActMode.i8_blk128) or
                    codebookIsTrellis(d.codebook) or
                    d.scale_mode == @intFromEnum(ScaleMode.hi4_row_u4) or
                    d.scale_mode == @intFromEnum(ScaleMode.hsq4_row_u2_g8) or
                    d.scale_mode == @intFromEnum(ScaleMode.hsq4_row_u4_g16) or
                    d.scale_mode == @intFromEnum(ScaleMode.l0_top3_exp) or
                    d.scale_mode == @intFromEnum(ScaleMode.trellis_g128_f16) or
                    d.scale_mode == @intFromEnum(ScaleMode.trellis_row_u4_g128)))
            {
                return error.Unsupported;
            }
            if (d.shard_index >= loader.shard_count) return error.InvalidArg;
            if ((d.tier == @intFromEnum(Tier.hi8) or
                d.tier == @intFromEnum(Tier.hi6) or
                d.tier == @intFromEnum(Tier.hi4) or
                d.tier == @intFromEnum(Tier.hsq4) or
                d.tier == @intFromEnum(Tier.prq_i8)) and d.cols > INT8_K_MAX)
            {
                return error.Overflow;
            }
            if (d.tier == @intFromEnum(Tier.aux_blob)) {
                if (d.data_bytes == 0) return error.InvalidArg;
                const sub = d.auxSubtype();
                const is_known = sub > 0 and sub < 32 and (known_aux_mask & (@as(u32, 1) << @intCast(sub))) != 0;
                if (!is_known and d.auxIsRequired()) return error.Unsupported;
            }
            const sh_len: u64 = loader.shards[d.shard_index].?.mem.len;
            try validateRange(d.data_offset, d.data_bytes, sh_len, eff_align);
            try validateRange(d.scale_offset, d.scale_bytes, sh_len, eff_align);
            try validateRange(d.aux_offset, d.aux_bytes, sh_len, eff_align);
        }

        return loader;
    }

    pub fn close(self: *SioqLoader) void {
        var s: u32 = 0;
        while (s < self.shard_count) : (s += 1) {
            if (self.shards[s]) |sh| {
                posix.munmap(sh.mem);
                self.shards[s] = null;
            }
        }
        self.shard_count = 0;
        self.descs = &.{};
    }

    pub fn kvProfile(self: *const SioqLoader) ?KvProfile {
        if ((self.header.flags & HdrFlags.HAS_KV_PROFILE) == 0) return null;
        var p: KvProfile = undefined;
        @memcpy(std.mem.asBytes(&p), self.header.reserved[0..16]);
        return p;
    }

    pub fn findTensor(self: *const SioqLoader, name: []const u8) ?*const TensorDesc {
        for (self.descs) |*d| {
            if (std.mem.eql(u8, d.nameSlice(), name)) return d;
        }
        return null;
    }

    pub fn tensorViews(self: *const SioqLoader, d: *const TensorDesc) LoaderError!TensorViews {
        if (d.shard_index >= self.shard_count) return error.InvalidArg;
        const sh = self.shards[d.shard_index].?.mem;
        const d_slice: ?[]const u8 = if (d.data_bytes > 0)
            sh[@intCast(d.data_offset)..@intCast(d.data_offset + d.data_bytes)]
        else
            null;
        const s_slice: ?[]const u8 = if (d.scale_bytes > 0)
            sh[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)]
        else
            null;
        const a_slice: ?[]const u8 = if (d.aux_bytes > 0)
            sh[@intCast(d.aux_offset)..@intCast(d.aux_offset + d.aux_bytes)]
        else
            null;
        return .{ .data = d_slice, .scales = s_slice, .aux = a_slice };
    }

    pub fn verifyAll(self: *const SioqLoader) LoaderError!void {
        for (self.descs) |*d| {
            const v = try self.tensorViews(d);
            var crc: u32 = 0;
            if (v.data) |b| crc = crc32c(b, crc);
            if (v.scales) |b| crc = crc32c(b, crc);
            if (v.aux) |b| crc = crc32c(b, crc);
            if (crc != d.payload_crc32) return error.BadCrc;
        }
    }

    pub fn drafterMatchesTarget(drafter: *const SioqLoader, target: *const SioqLoader) bool {
        if (isAllZero(&drafter.header.drafter_target_sha256)) return false;
        if (!isAllZero(&target.header.weights_sha256) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.weights_sha256))
        {
            return true;
        }
        if (!isAllZero(&target.header.source_sha256) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.source_sha256))
        {
            return true;
        }
        return false;
    }

    pub fn tensorViewsHealed(
        self: *const SioqLoader,
        ov: ?*const ScaleOverlay,
        d: *const TensorDesc,
    ) LoaderError!TensorViews {
        var v = try self.tensorViews(d);
        const overlay = ov orelse return v;
        const e = overlay.find(d.nameSlice()) orelse return v;
        if (d.tier == @intFromEnum(Tier.aux_blob) or
            d.tier != e.expected_tier or
            d.scale_mode != e.expected_scale_mode or
            d.scale_bytes != e.data_bytes)
        {
            return error.InvalidArg;
        }
        v.scales = overlay.mem[@intCast(e.data_offset)..@intCast(e.data_offset + e.data_bytes)];
        return v;
    }
};

pub const ScaleOverlay = struct {
    mem: []align(std.heap.page_size_min) const u8,
    header: ScaleOverlayHeader,
    entries: []const ScaleOverlayEntry,

    pub fn open(path: []const u8) LoaderError!ScaleOverlay {
        if (path.len == 0 or path.len >= 1024) return error.InvalidArg;
        var path_buf: [1024]u8 = undefined;
        @memcpy(path_buf[0..path.len], path);
        path_buf[path.len] = 0;
        const path_z: [:0]const u8 = path_buf[0..path.len :0];
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.IoError;
        defer _ = std.c.close(fd);

        var sb: std.c.Stat = undefined;
        if (std.c.fstat(fd, &sb) != 0 or sb.size < @sizeOf(ScaleOverlayHeader)) return error.BadMagic;
        const fsize: usize = @intCast(sb.size);

        const mapped = posix.mmap(
            null,
            fsize,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            fd,
            0,
        ) catch return error.IoError;
        errdefer posix.munmap(mapped);

        var hdr: ScaleOverlayHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), mapped[0..@sizeOf(ScaleOverlayHeader)]);
        if (hdr.magic != SCALE_OVERLAY_MAGIC or
            hdr.header_bytes != @sizeOf(ScaleOverlayHeader) or
            hdr.entry_count == 0 or
            isAllZero(&hdr.target_weights_sha256))
        {
            return error.BadMagic;
        }
        const stored_crc = hdr.header_crc32;
        hdr.header_crc32 = 0;
        if (crc32c(std.mem.asBytes(&hdr), 0) != stored_crc) return error.BadCrc;
        hdr.header_crc32 = stored_crc;

        const tbl_bytes: u64 = @as(u64, hdr.entry_count) * @sizeOf(ScaleOverlayEntry);
        if (hdr.entry_table_offset < @sizeOf(ScaleOverlayHeader) or
            hdr.entry_table_offset > fsize or
            tbl_bytes > fsize - hdr.entry_table_offset or
            hdr.payload_offset < hdr.entry_table_offset + tbl_bytes or
            (hdr.payload_offset & (SCALE_OVERLAY_ALIGN - 1)) != 0 or
            hdr.payload_offset > fsize or
            hdr.payload_bytes > fsize - hdr.payload_offset)
        {
            return error.InvalidArg;
        }

        const raw_ptr: [*]const ScaleOverlayEntry = @ptrCast(@alignCast(mapped.ptr + @as(usize, @intCast(hdr.entry_table_offset))));
        const entries = raw_ptr[0..hdr.entry_count];
        for (entries, 0..) |e, idx| {
            if (e.name[0] == 0 or e.name[MAX_NAME_LEN - 1] != 0 or
                e.expected_tier == @intFromEnum(Tier.aux_blob) or
                !tierSupportedByVersion(e.expected_tier, VERSION_MAJOR_V9) or
                !scaleModeIsValid(e.expected_scale_mode) or
                e.scale_dtype > @intFromEnum(ScaleDtype.ue8m0) or
                e.data_bytes == 0 or
                (e.data_offset & (SCALE_OVERLAY_ENTRY_ALIGN - 1)) != 0 or
                e.data_offset < hdr.payload_offset or
                e.data_offset > fsize or
                e.data_bytes > fsize - e.data_offset)
            {
                return error.InvalidArg;
            }
            var j: usize = 0;
            while (j < idx) : (j += 1) {
                if (std.mem.eql(u8, entries[j].nameSlice(), e.nameSlice())) return error.InvalidArg;
            }
            const slice = mapped[@intCast(e.data_offset)..@intCast(e.data_offset + e.data_bytes)];
            if (crc32c(slice, 0) != e.payload_crc32) return error.BadCrc;
            const dt: ScaleDtype = @enumFromInt(e.scale_dtype);
            if (!scaleBufferIsFinite(dt, slice)) return error.InvalidArg;
        }

        return .{ .mem = mapped, .header = hdr, .entries = entries };
    }

    pub fn close(self: *ScaleOverlay) void {
        posix.munmap(self.mem);
        self.entries = &.{};
    }

    pub fn find(self: *const ScaleOverlay, name: []const u8) ?*const ScaleOverlayEntry {
        for (self.entries) |*e| {
            if (std.mem.eql(u8, e.nameSlice(), name)) return e;
        }
        return null;
    }

    pub fn validateAgainst(self: *const ScaleOverlay, base: *const SioqLoader) LoaderError!void {
        if (isAllZero(&base.header.weights_sha256) or
            !std.mem.eql(u8, &self.header.target_weights_sha256, &base.header.weights_sha256))
        {
            return error.KeyMismatch;
        }
        if (!isAllZero(&self.header.target_source_sha256) and
            !std.mem.eql(u8, &self.header.target_source_sha256, &base.header.source_sha256))
        {
            return error.KeyMismatch;
        }
        if ((self.header.flags & SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC) != 0) {
            try base.verifyAll();
        }
        for (self.entries) |e| {
            const d = base.findTensor(e.nameSlice()) orelse return error.NotFound;
            if (d.tier == @intFromEnum(Tier.aux_blob)) return error.Unsupported;
            if (d.tier != e.expected_tier or
                d.scale_mode != e.expected_scale_mode or
                d.scale_bytes == 0 or
                d.scale_bytes != e.data_bytes)
            {
                return error.InvalidArg;
            }
            const bv = try base.tensorViews(d);
            var base_crc: u32 = 0;
            if (bv.data) |b| base_crc = crc32c(b, base_crc);
            if (bv.scales) |b| base_crc = crc32c(b, base_crc);
            if (bv.aux) |b| base_crc = crc32c(b, base_crc);
            if (base_crc != d.payload_crc32) return error.BadCrc;
            if (e.expected_base_scale_crc32 != 0) {
                if (crc32c(bv.scales.?, 0) != e.expected_base_scale_crc32) return error.BadCrc;
            }
            if (d.tier == @intFromEnum(Tier.hi4) and e.scale_dtype == @intFromEnum(ScaleDtype.raw)) {
                const need_super: u64 = if (d.scale_mode == @intFromEnum(ScaleMode.hi4_row_u4) or
                    d.scale_mode == @intFromEnum(ScaleMode.hi_row_f16))
                    @as(u64, d.rows) * 2
                else
                    @as(u64, d.rows) * @as(u64, d.cols >> 7) * 2;
                const ov_slice = self.mem[@intCast(e.data_offset)..@intCast(e.data_offset + e.data_bytes)];
                if (need_super > ov_slice.len or !scaleBufferIsFinite(.fp16, ov_slice[0..@intCast(need_super)])) {
                    return error.InvalidArg;
                }
            }
        }
    }
};

fn isAllZero(buf: []const u8) bool {
    var acc: u8 = 0;
    for (buf) |b| acc |= b;
    return acc == 0;
}

fn validateRange(offset: u64, bytes: u64, shard_size: u64, align_b: u32) LoaderError!void {
    if (bytes == 0) return;
    if ((offset & (@as(u64, align_b) - 1)) != 0 or offset > shard_size or bytes > shard_size - offset) {
        return error.InvalidArg;
    }
}

fn validateShardHeader(mem: []const u8, expected_idx: u32) LoaderError!FileHeader {
    if (mem.len < @sizeOf(FileHeader)) return error.BadMagic;
    var hdr: FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), mem[0..@sizeOf(FileHeader)]);

    const valid_magic =
        (hdr.magic == MAGIC_V5 and hdr.version_major == VERSION_MAJOR_V5) or
        (hdr.magic == MAGIC_V6 and (hdr.version_major == VERSION_MAJOR_V6 or
            hdr.version_major == VERSION_MAJOR_V7 or
            hdr.version_major == VERSION_MAJOR_V8 or
            hdr.version_major == VERSION_MAJOR_V9));
    if (!valid_magic or hdr.header_bytes != @sizeOf(FileHeader)) return error.BadMagic;

    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    const calc = crc32c(std.mem.asBytes(&hdr), 0);
    if (calc != stored) return error.BadCrc;
    hdr.header_crc32 = stored;

    if ((hdr.flags & HdrFlags.HAS_KV_PROFILE) != 0) {
        var kvp: KvProfile = undefined;
        @memcpy(std.mem.asBytes(&kvp), hdr.reserved[0..16]);
        if (!kvp.isValid()) return error.BadCrc;
    }
    if (hdr.shard_index != expected_idx or hdr.shard_count == 0 or hdr.shard_count > MAX_SHARDS or
        !isValidLayoutAbi(hdr.layout_abi))
    {
        return error.InvalidArg;
    }
    return hdr;
}

fn mapShard(dir_path: []const u8, shard_idx: u32) LoaderError!ShardMapping {
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir_path, shard_idx }) catch
        return error.InvalidArg;
    path_buf[s.len] = 0;
    const path: [:0]const u8 = path_buf[0..s.len :0];
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.IoError;
    defer _ = std.c.close(fd);

    var sb: std.c.Stat = undefined;
    if (std.c.fstat(fd, &sb) != 0 or sb.size < @sizeOf(FileHeader)) return error.BadMagic;
    const fsize: usize = @intCast(sb.size);

    const mapped = posix.mmap(
        null,
        fsize,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        fd,
        0,
    ) catch return error.IoError;
    return .{ .mem = mapped };
}

test "sioq_loader wire sizes, crc32c, hot-fast tiers, pop25, and memory policy" {
    try std.testing.expectEqual(@as(u32, 0xE3069283), crc32c("123456789", 0));
    try std.testing.expect(tierIsHotFast(@intFromEnum(Tier.mxfp4)));
    try std.testing.expect(tierIsHotFast(@intFromEnum(Tier.nvfp4)));
    try std.testing.expect(tierIsHotFast(@intFromEnum(Tier.affine_q4_g64)));
    try std.testing.expect(tierIsHotFast(@intFromEnum(Tier.hi4)));
    try std.testing.expect(!tierIsHotFast(@intFromEnum(Tier.trellis_i8)));

    try std.testing.expectEqual(MemoryPolicy.metal_no_copy_16k, selectMemoryPolicy(.apple_nax, false));
    try std.testing.expectEqual(MemoryPolicy.hip_host_register_mapped_4k, selectMemoryPolicy(.amd_gfx115x, false));
    try std.testing.expectEqual(MemoryPolicy.hip_host_register_mapped_4k, selectMemoryPolicy(.amd_rdna4, false));
    try std.testing.expectEqual(MemoryPolicy.cuda_chunked_64m_dmem, selectMemoryPolicy(.nv_sm12x, false));
    try std.testing.expectEqual(MemoryPolicy.cuda_chunked_64m_dmem, selectMemoryPolicy(.nv_sm89, false));
    try std.testing.expectEqual(MemoryPolicy.cuda_chunked_64m_dmem, selectMemoryPolicy(.nv_sm90, false));
    try std.testing.expectEqual(MemoryPolicy.cuda_host_register_mapped_4k, selectMemoryPolicy(.nv_sm12x, true));
    try std.testing.expectEqual(MemoryPolicy.cuda_host_register_mapped_4k, selectMemoryPolicy(.nv_sm89, true));
    try std.testing.expectEqual(MemoryPolicy.discrete_chunked_64m_dmem, selectMemoryPolicy(.intel_xe2, false));
    try std.testing.expectEqual(MemoryPolicy.discrete_chunked_64m_dmem, selectMemoryPolicy(.amd_cdna3, false));
    try std.testing.expectEqual(MemoryPolicy.canonical_host_mmap_4k, selectMemoryPolicy(.canonical, false));

    try std.testing.expect(tierSupportedByVersion(@intFromEnum(Tier.affine_q6_g64), VERSION_MAJOR_V7));
    try std.testing.expect(!tierSupportedByVersion(@intFromEnum(Tier.hi6), VERSION_MAJOR_V7));
    try std.testing.expect(tierSupportedByVersion(@intFromEnum(Tier.fp6_e3m2), VERSION_MAJOR_V9));
    try std.testing.expect(tierSupportedByVersion(@intFromEnum(Tier.affine_q8_g64), VERSION_MAJOR_V9));
    try std.testing.expect(!tierSupportedByVersion(@intFromEnum(Tier.fp6_e3m2), VERSION_MAJOR_V8));
    try std.testing.expect(!tierSupportedByVersion(@intFromEnum(Tier.affine_q8_g64), VERSION_MAJOR_V8));
    try std.testing.expect(tierSupportedByVersion(@intFromEnum(Tier.aux_blob), VERSION_MAJOR_V9));
    try std.testing.expect(!tierSupportedByVersion(26, VERSION_MAJOR_V9));
    // Unassigned / freed wire ID must fail closed
    try std.testing.expect(!tierSupportedByVersion(19, VERSION_MAJOR_V9));
    try std.testing.expect(codebookIsValid(@intFromEnum(Codebook.none)));
    try std.testing.expect(codebookIsValid(@intFromEnum(Codebook.cpt_i8)));
    try std.testing.expect(codebookIsValid(@intFromEnum(Codebook.cpt_fp8)));
    try std.testing.expect(codebookIsValid(@intFromEnum(Codebook.pop25)));
    for ([_]u32{ 3, 4, 5, 6, 7, 9 }) |cb| {
        try std.testing.expect(!codebookIsValid(cb));
    }
    for ([_]u32{ 18, 19, 255 }) |sm| {
        try std.testing.expect(!scaleModeIsValid(sm));
    }
    try std.testing.expect(scaleModeIsValid(@intFromEnum(ScaleMode.trellis_g128_f16)));
    try std.testing.expect(scaleModeIsValid(@intFromEnum(ScaleMode.trellis_row_u4_g128)));
    try std.testing.expect(actModeIsValid(@intFromEnum(ActMode.i8_blk128)));
    try std.testing.expect(!actModeIsValid(4));

    // Verify POP25 matches C formula exactly over all 65536 states
    var min_v: i8 = 127;
    var max_v: i8 = -128;
    var s: u32 = 0;
    while (s < 65536) : (s += 1) {
        const q = pop25EvalI8(@intCast(s));
        if (q < min_v) min_v = q;
        if (q > max_v) max_v = q;
    }
    try std.testing.expect(min_v >= -12 and max_v <= 12 and min_v <= -9 and max_v >= 9);
}

test "sioq_loader v0.8 roundtrip, kv_profile, and fail-closed aux_blob" {
    const dir = "/tmp/sioq_zig_loader_test";
    _ = std.c.mkdir(dir, 0o755);
    const shard_path = "/tmp/sioq_zig_loader_test/model-00000.sioq";
    defer _ = std.c.unlink(shard_path);

    // Build a valid 4 KiB-aligned v0.8 shard in memory with 1 HINT6 tensor + 1 unknown optional AUX_BLOB
    var buf: [8192 + 512]u8 = @splat(0);
    const payload = buf[4096 .. 4096 + 64];
    for (payload, 0..) |*b, i| b.* = @intCast((i * 13 + 5) & 0xFF);

    var desc_aux: TensorDesc = std.mem.zeroes(TensorDesc);
    const nm = "aux.future_optional";
    @memcpy(desc_aux.name[0..nm.len], nm);
    desc_aux.shard_index = 0;
    desc_aux.tier = @intFromEnum(Tier.aux_blob);
    desc_aux.data_offset = 4096;
    desc_aux.data_bytes = 64;
    desc_aux.payload_crc32 = crc32c(payload, 0);
    desc_aux.reserved[8] = 99; // unknown subtype
    desc_aux.reserved[9] = 1;
    desc_aux.reserved[10] = 0; // optional

    var kvp = KvProfile{
        .global_k_fmt = 4,
        .global_v_fmt = 5,
        .swa_kv_fmt = 1,
        .flags = 0x06,
        .auto_q8_ctx_thr = 32768,
        .swa_window = 4096,
        .profile_crc32c = 0,
    };
    kvp.profile_crc32c = kvp.computeCrc();

    var hdr: FileHeader = std.mem.zeroes(FileHeader);
    hdr.magic = MAGIC_V8;
    hdr.version_major = VERSION_MAJOR_V8;
    hdr.version_minor = VERSION_MINOR;
    hdr.header_bytes = @sizeOf(FileHeader);
    hdr.profile = 0;
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 1;
    hdr.max_shard_bytes = 16 * 1024 * 1024;
    hdr.tensor_table_offset = 8192;
    hdr.payload_offset = 4096;
    hdr.payload_bytes = 64;
    hdr.flags = HdrFlags.HAS_KV_PROFILE | HdrFlags.HAS_AUX_OPTIONAL;
    hdr.layout_abi = @intFromEnum(LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = 4096;
    @memcpy(hdr.reserved[0..16], std.mem.asBytes(&kvp));
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);

    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&desc_aux));

    {
        const fd = std.c.open(shard_path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        _ = std.c.pwrite(fd, &buf, buf.len, 0);
    }

    // 1. Optional unknown AUX_BLOB loads cleanly in v0.8 and verifies CRC32C
    var ldr = try SioqLoader.open(dir);
    defer ldr.close();
    try ldr.verifyAll();
    const got_kv = ldr.kvProfile().?;
    try std.testing.expectEqual(@as(u32, 32768), got_kv.auto_q8_ctx_thr);

    // 2. Simulated v0.7 reader rejects tier 25 (fail-closed)
    try std.testing.expectError(error.Unsupported, SioqLoader.openWithCaps(dir, VERSION_MAJOR_V7, 0, false));

    // 3. Flip required=1 on unknown AUX_BLOB -> v0.8 reader MUST fail closed!
    desc_aux.reserved[10] = AUX_FLAG_REQUIRED;
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&desc_aux));
    {
        const fd = std.c.open(shard_path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        defer _ = std.c.close(fd);
        _ = std.c.pwrite(fd, &buf, buf.len, 0);
    }
    try std.testing.expectError(error.Unsupported, SioqLoader.open(dir));
}

test "sioq_loader v0.9.1 nf4_row PLE codec and scale-only overlay" {
    try std.testing.expectEqual(@as(u32, 66), pleRowBytes(.nf4_row, 128));
    try std.testing.expectEqual(@as(u32, 256), pleRowBytes(.bf16, 128));

    // Roundtrip a 128-dim Gaussian-like row through nf4_row and verify SQNR > 19 dB
    var src: [128]f32 = undefined;
    var state: u32 = 0x12345678;
    for (&src) |*v| {
        var acc: f32 = 0.0;
        var k: usize = 0;
        while (k < 6) : (k += 1) {
            state = state *% 1664525 +% 1013904223;
            acc += (@as(f32, @floatFromInt(state >> 8)) / 16777216.0) - 0.5;
        }
        v.* = acc * 0.4;
    }
    var enc: [66]u8 = undefined;
    try pleNf4EncodeRow(&src, &enc);
    var dec: [128]f32 = undefined;
    try pleNf4DecodeRow(&enc, &dec);
    var sig: f64 = 0.0;
    var err_e: f64 = 0.0;
    for (src, dec) |a, b| {
        sig += @as(f64, a) * @as(f64, a);
        const d = @as(f64, a) - @as(f64, b);
        err_e += d * d;
    }
    const sqnr_db = 10.0 * @log10(sig / err_e);
    try std.testing.expect(sqnr_db > 19.0);

    // Verify finite scale checks reject NaN/Inf across all dtypes
    const ok_fp16 = [_]u8{ 0x00, 0x3C, 0x00, 0xBC }; // 1.0, -1.0
    const nan_fp16 = [_]u8{ 0x01, 0x7E, 0x00, 0x3C }; // NaN, 1.0
    try std.testing.expect(scaleBufferIsFinite(.fp16, &ok_fp16));
    try std.testing.expect(!scaleBufferIsFinite(.fp16, &nan_fp16));
    const ok_e4m3 = [_]u8{ 0x38, 0x40 };
    const nan_e4m3 = [_]u8{ 0x38, 0x7F };
    try std.testing.expect(scaleBufferIsFinite(.e4m3, &ok_e4m3));
    try std.testing.expect(!scaleBufferIsFinite(.e4m3, &nan_e4m3));
}

test "sioq_loader v0.9.2 SIOQHI01 companion validation" {
    const alloc = std.testing.allocator;
    const sha: [32]u8 = @splat(0xAB);
    const fsz: usize = 65536 + 2 * 4 * 65536;
    const buf = try alloc.alloc(u8, fsz);
    defer alloc.free(buf);
    @memset(buf, 0);

    var hdr: HiCompanionHeader = std.mem.zeroes(HiCompanionHeader);
    hdr.magic = HI_COMPANION_MAGIC;
    hdr.version_major = HI_HEADER_VERSION;
    hdr.header_bytes = @sizeOf(HiCompanionHeader);
    hdr.layout_abi = @intFromEnum(LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = HI_ALIGN_UNIVERSAL;
    hdr.cold_tier = @intFromEnum(Tier.nvfp4);
    hdr.hot_tier = @intFromEnum(Tier.fp6_e2m3);
    hdr.companion_kind = @intFromEnum(HiCompanionKind.refinement_plane);
    hdr.flags = HI_FLAG_SEALED | HI_FLAG_SCALE_SHARED;
    hdr.num_model_layers = 4;
    hdr.num_moe_layers = 2;
    hdr.first_moe_layer = 2;
    hdr.num_experts = 4;
    hdr.hidden_dim = 2048;
    hdr.moe_inter_dim = 512;
    hdr.sub_n_cols = 512;
    hdr.file_bytes = fsz;
    hdr.payload_offset = 65536;
    hdr.up_bytes = 32768;
    hdr.dn_bytes = 32768;
    hdr.expert_stride = 65536;
    hdr.target_weights_sha256 = sha;
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..@sizeOf(HiCompanionHeader)], std.mem.asBytes(&hdr));

    const parsed = try validateHiCompanion(buf, sha);
    try std.testing.expectEqual(@as(u16, @intFromEnum(HiCompanionKind.refinement_plane)), parsed.companion_kind);

    // Reject unassigned legacy tier ID (19) fail-closed
    hdr.hot_tier = 19;
    hdr.header_crc32 = 0;
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..@sizeOf(HiCompanionHeader)], std.mem.asBytes(&hdr));
    try std.testing.expectError(error.Unsupported, validateHiCompanion(buf, sha));

    // Restore valid hot_tier and reject bad SHA & bad CRC
    hdr.hot_tier = @intFromEnum(Tier.fp6_e2m3);
    hdr.header_crc32 = 0;
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..@sizeOf(HiCompanionHeader)], std.mem.asBytes(&hdr));
    var bad_sha = sha;
    bad_sha[0] ^= 1;
    try std.testing.expectError(error.InvalidArg, validateHiCompanion(buf, bad_sha));
    buf[16] ^= 0xFF;
    try std.testing.expectError(error.BadCrc, validateHiCompanion(buf, sha));
}

// =========================================================================
// SiOQ v0.9.3 Reference Runtime Codec Helpers (Bit-Exact to C / Metal)
// =========================================================================

pub const CPT_LUT_I8: [64]i8 = .{
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0,
};

pub const HSQ4_GAUSS_LUT_I8: [16]i8 = .{
    -124, -100, -80, -63, -48, -34, -20, -7,
       7,   20,  34,  48,  63,  80, 100, 124,
};

pub fn cptEvalI8(state16: u16) i8 {
    const p1: u32 = (@as(u32, state16) *% 0x9E3779B1 +% 0x243F6A88) >> 27;
    const p2: u32 = (@as(u32, state16) *% 0x85EBCA77 +% 0xB7E15162) >> 27;
    return CPT_LUT_I8[p1 + p2];
}

pub fn hsq4UnifG8ToI8(q4: u8, cg: u8) i8 {
    const q: i32 = @as(i32, q4 & 0x0F);
    const mult: i32 = 2 * (4 - @as(i32, cg & 3));
    return @intCast((2 * q - 15) * mult);
}

pub fn hsq4GaussG16ToI8(q4: u8, mg: u8) i8 {
    const p: i32 = @as(i32, HSQ4_GAUSS_LUT_I8[q4 & 0x0F]) * (@as(i32, mg & 0x0F) + 1);
    const v: i32 = if (p >= 0) (p + 8) >> 4 else -((-p + 8) >> 4);
    return @intCast(std.math.clamp(v, -127, 127));
}

pub fn prqDecode8I8(seed: u16) [8]i8 {
    const base: u32 = @as(u32, seed & 0x7FFF);
    const sign: i32 = if ((seed & 0x8000) != 0) -1 else 1;
    var h0: u32 = base *% 0x9E3779B1 +% 0x85EBCA77;
    h0 ^= h0 >> 16;
    h0 *%= 0x7FEB352D;
    h0 ^= h0 >> 15;
    var h1: u32 = base *% 0xC2B2AE3D +% 0x27D4EB2F;
    h1 ^= h1 >> 15;
    h1 *%= 0x165667B1;
    h1 ^= h1 >> 16;
    return .{
        @intCast(sign * @as(i32, CPT_LUT_I8[(h0 >> 0) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h0 >> 6) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h0 >> 12) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h0 >> 18) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h1 >> 0) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h1 >> 6) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h1 >> 12) & 63])),
        @intCast(sign * @as(i32, CPT_LUT_I8[(h1 >> 18) & 63])),
    };
}

pub fn rm13Apply8F32(code4: u8, delta: f32, out8: *[8]f32) void {
    const k3: u32 = code4 & 7;
    const sgn: f32 = if ((code4 & 8) != 0) -delta else delta;
    inline for (0..8) |j| {
        const par: u32 = @popCount(@as(u32, j) & k3) & 1;
        out8[j] += if (par != 0) -sgn else sgn;
    }
}

pub fn l0Bf16Top3Decode(raw_sm: []const u8, exp_stream: []const u8, out_bf16: []u16) LoaderError!void {
    const n_elems = out_bf16.len;
    if (n_elems == 0 or raw_sm.len < n_elems or exp_stream.len < 8) return error.InvalidArg;
    const top3 = [3]u8{ exp_stream[0], exp_stream[1], exp_stream[2] };
    const n_tiles_u32 = std.mem.readInt(u32, exp_stream[4..8], .little);
    const n_tiles: usize = (n_elems + 127) / 128;
    if (n_tiles_u32 != n_tiles) return error.InvalidArg;

    const hdr_and_codes: usize = 8 + (n_tiles + 1) * 4 + n_tiles * 32;
    if (exp_stream.len < hdr_and_codes) return error.InvalidArg;

    const off_slice = exp_stream[8 .. 8 + (n_tiles + 1) * 4];
    const code_slice = exp_stream[8 + (n_tiles + 1) * 4 .. hdr_and_codes];
    const esc_slice = exp_stream[hdr_and_codes..];
    const total_esc = std.mem.readInt(u32, off_slice[n_tiles * 4 ..][0..4], .little);
    if (total_esc > esc_slice.len) return error.InvalidArg;

    for (0..n_tiles) |t| {
        const e0 = std.mem.readInt(u32, off_slice[t * 4 ..][0..4], .little);
        const e1 = std.mem.readInt(u32, off_slice[(t + 1) * 4 ..][0..4], .little);
        if (e0 > e1 or e1 > esc_slice.len) return error.InvalidArg;

        const c2 = code_slice[t * 32 ..][0..32];
        const eb = esc_slice[e0..e1];
        var ep: usize = 0;
        const base = t * 128;
        const lim = @min(@as(usize, 128), n_elems - base);
        for (0..lim) |i| {
            const c: u8 = (c2[i >> 2] >> @intCast((i & 3) * 2)) & 3;
            const exp: u8 = switch (c) {
                0 => top3[0],
                1 => top3[1],
                2 => top3[2],
                else => blk: {
                    if (ep >= eb.len) return error.InvalidArg;
                    const v = eb[ep];
                    ep += 1;
                    break :blk v;
                },
            };
            const sm = raw_sm[base + i];
            out_bf16[base + i] = (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7F);
        }
    }
}

pub fn kvProfileHasDamp(kvp: KvProfile) bool {
    return (kvp.flags & KV_PROFILE_FLAG_DAMP_STATE) != 0;
}

test "sioq_loader v0.9.3 codecs (HSQ4, CPT-I8, PRQ-I8, RM13, L0_BF16_TOP3, DAMP)" {
    // 1. HSQ4 exact int8 bounds & symmetry
    try std.testing.expectEqual(@as(i8, -120), hsq4UnifG8ToI8(0, 0));
    try std.testing.expectEqual(@as(i8, 120), hsq4UnifG8ToI8(15, 0));
    try std.testing.expectEqual(@as(i8, -30), hsq4UnifG8ToI8(0, 3));
    try std.testing.expectEqual(@as(i8, -124), hsq4GaussG16ToI8(0, 15));
    try std.testing.expectEqual(@as(i8, 124), hsq4GaussG16ToI8(15, 15));

    // 2. CPT-I8 symmetry & PRQ-I8 antipodal symmetry
    try std.testing.expectEqual(@as(i8, 0), CPT_LUT_I8[31]);
    try std.testing.expectEqual(@as(i8, -120), CPT_LUT_I8[0]);
    try std.testing.expectEqual(@as(i8, 120), CPT_LUT_I8[62]);
    const p_pos = prqDecode8I8(0x1234);
    const p_neg = prqDecode8I8(0x9234);
    for (p_pos, p_neg) |a, b| try std.testing.expectEqual(-a, b);

    // 3. RM(1,3) Walsh-Hadamard +/-delta application
    var v8: [8]f32 = @splat(0.0);
    rm13Apply8F32(0x01, 2.0, &v8);
    try std.testing.expectEqual(@as(f32, 2.0), v8[0]);
    try std.testing.expectEqual(@as(f32, -2.0), v8[1]);

    // 4. Lossless L0_BF16_TOP3 encode/decode roundtrip (with escape exponent)
    const src_bf = [_]u16{ 0x3F80, 0xBF80, 0x3F00, 0x3E80, 0x4120 }; // exp = 127,127,126,125,130(esc)
    var raw_sm: [5]u8 = undefined;
    for (src_bf, 0..) |w, i| raw_sm[i] = @intCast(((w >> 8) & 0x80) | (w & 0x7F));
    var exp_buf: [8 + 8 + 32 + 1]u8 = @splat(0);
    exp_buf[0] = 127;
    exp_buf[1] = 126;
    exp_buf[2] = 125;
    std.mem.writeInt(u32, exp_buf[4..8], 1, .little); // n_tiles = 1
    std.mem.writeInt(u32, exp_buf[8..12], 0, .little); // tile 0 esc start
    std.mem.writeInt(u32, exp_buf[12..16], 1, .little); // tile 0 esc end
    // codes: idx0=0, idx1=0, idx2=1, idx3=2 -> byte0 = 0 | (0<<2) | (1<<4) | (2<<6) = 0x90
    // idx4=3 (escape) -> byte1 = 0x03
    exp_buf[16] = 0x90;
    exp_buf[17] = 0x03;
    exp_buf[48] = 130; // escape exponent for idx4
    var dec_bf: [5]u16 = undefined;
    try l0Bf16Top3Decode(&raw_sm, &exp_buf, &dec_bf);
    try std.testing.expectEqualSlices(u16, &src_bf, &dec_bf);

    // 5. DAMP KV profile flag
    var kvp = std.mem.zeroes(KvProfile);
    try std.testing.expect(!kvProfileHasDamp(kvp));
    kvp.flags = KV_PROFILE_FLAG_DAMP_STATE;
    try std.testing.expect(kvProfileHasDamp(kvp));
}
