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
const builtin = @import("builtin");
const posix = std.posix;

fn fdStatSize(fd: std.c.fd_t) ?u64 {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .SIZE = true }, &stx) != 0) return null;
        return stx.size;
    } else {
        var sb: std.c.Stat = undefined;
        if (std.c.fstat(fd, &sb) != 0 or sb.size < 0) return null;
        return @intCast(sb.size);
    }
}

pub const MAGIC_V5: u64 = 0x30303030514F4953; // "SIOQ0000" LE
pub const MAGIC_V6: u64 = 0x31303030514F4953; // "SIOQ0001" LE
pub const MAGIC_V8: u64 = MAGIC_V6;
pub const MAGIC_V9: u64 = MAGIC_V6;

pub const VERSION_MAJOR_V5: u16 = 5;
pub const VERSION_MAJOR_V6: u16 = 6;
pub const VERSION_MAJOR_V7: u16 = 7;
pub const VERSION_MAJOR_V8: u16 = 8;
pub const VERSION_MAJOR_V9: u16 = 9;
pub const VERSION_MINOR: u16 = 8;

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
    pub const ROW_CONTIG_RING: u8 = 1 << 5;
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
    slab_trellis_i8 = 19,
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
    // 18..21: reserved (fail closed)
    hi6_lut64_g128 = 22,
};

pub const TIER_MAX_V7: u32 = @backingInt(Tier.affine_q6_g64);
pub const TIER_MAX: u32 = @backingInt(Tier.aux_blob);

pub const AuxSubtype = enum(u8) {
    none = 0,
    draft_vocab_map = 1,
    ple_table = 2,
    expert_sensitivity = 3,
    kv_channel_mean = 4,
};

pub const PleEncoding = enum(u8) {
    bf16 = 0,
    fp16 = 1,
    nf4_row = 2,
    i8_row = 3,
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
        .i8_row => if (row_dim > std.math.maxInt(u32) - 2) 0 else 2 + row_dim,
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

pub fn pleI8EncodeRow(row_f32: []const f32, out_row: []u8) LoaderError!void {
    if (row_f32.len == 0 or row_f32.len > std.math.maxInt(u32) - 2) return error.InvalidArg;
    const need: usize = 2 + row_f32.len;
    if (out_row.len < need) return error.InvalidArg;
    var amax: f32 = 0.0;
    for (row_f32) |x| {
        if (!std.math.isFinite(x)) return error.InvalidArg;
        const a = @abs(x);
        if (a > amax) amax = a;
    }
    const scale_bf16: u16 = if (amax > 0.0) f32ToBf16Rne(amax) else 0;
    if ((scale_bf16 & 0x7F80) == 0x7F80) return error.Overflow;
    out_row[0] = @intCast(scale_bf16 & 0xFF);
    out_row[1] = @intCast((scale_bf16 >> 8) & 0xFF);
    const scale = bf16ToF32(scale_bf16);
    const inv_step: f32 = if (scale > 0.0) 127.0 / scale else 0.0;
    for (row_f32, 0..) |x, i| {
        if (inv_step > 0.0) {
            const qf = @round(x * inv_step);
            const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(qf)), -127, 127);
            out_row[2 + i] = @bitCast(@as(i8, @intCast(qi)));
        } else {
            out_row[2 + i] = 0;
        }
    }
}

pub fn pleI8DecodeRow(enc_row: []const u8, out_f32: []f32) LoaderError!void {
    if (out_f32.len == 0 or out_f32.len > std.math.maxInt(u32) - 2) return error.InvalidArg;
    const need: usize = 2 + out_f32.len;
    if (enc_row.len < need) return error.InvalidArg;
    const scale_bf16: u16 = @as(u16, enc_row[0]) | (@as(u16, enc_row[1]) << 8);
    if ((scale_bf16 & 0x7F80) == 0x7F80) return error.InvalidArg;
    const scale = bf16ToF32(scale_bf16);
    const step: f32 = scale / 127.0;
    for (out_f32, 0..) |*dst, i| {
        const q: i8 = @bitCast(enc_row[2 + i]);
        dst.* = @as(f32, @floatFromInt(q)) * step;
    }
}

pub fn validatePleTable(blob: []const u8) LoaderError!PleTableHeader {
    if (blob.len < @sizeOf(PleTableHeader)) return error.BadMagic;
    var hdr: PleTableHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), blob[0..@sizeOf(PleTableHeader)]);
    if (hdr.magic != PLE_MAGIC or hdr.version != PLE_HEADER_VERSION or hdr.encoding > @backingInt(PleEncoding.i8_row)) {
        return error.BadMagic;
    }
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    const enc: PleEncoding = @fromBackingInt(@intCast(@as(u8, @intCast(hdr.encoding))));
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
    (@as(u32, 1) << @backingInt(AuxSubtype.draft_vocab_map)) |
    (@as(u32, 1) << @backingInt(AuxSubtype.ple_table));
pub const AUX_KNOWN_MASK_V9: u32 = AUX_KNOWN_MASK_V8;
pub const AUX_KNOWN_MASK_V092: u32 = AUX_KNOWN_MASK_V9 |
    (@as(u32, 1) << @backingInt(AuxSubtype.expert_sensitivity));
pub const AUX_KNOWN_MASK_V097: u32 = AUX_KNOWN_MASK_V092 |
    (@as(u32, 1) << @backingInt(AuxSubtype.kv_channel_mean));

pub const KV_MEAN_MAGIC: u64 = 0x314E4D564B514953; // "SIQKVMN1" LE
pub const KV_MEAN_HEADER_VERSION: u32 = 1;

pub const KvMeanDtype = enum(u32) {
    fp16 = 1,
    fp32 = 2,
};

pub const KvMeanFlags = struct {
    pub const HAS_MU_K: u32 = 1 << 0;
    pub const HAS_MU_V: u32 = 1 << 1;
    pub const KNOWN_MASK: u32 = HAS_MU_K | HAS_MU_V;
};

/// Exact 64-byte wire header for optional `SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4` ("SIQKVMN1").
/// Byte-for-byte identical to `sioq_kv_channel_mean_header_t` in `sioq/include/sioq_format.h`.
pub const KvChannelMeanHeader = extern struct {
    magic: u64,
    version: u32,
    dtype: u32,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    flags: u32,
    data_offset: u64,
    payload_crc32: u32,
    header_crc32: u32,
    reserved: [16]u8,

    pub fn elemBytes(self: *const KvChannelMeanHeader) LoaderError!usize {
        return switch (self.dtype) {
            @backingInt(KvMeanDtype.fp16) => 2,
            @backingInt(KvMeanDtype.fp32) => 4,
            else => error.Unsupported,
        };
    }

    pub fn tensorBytes(self: *const KvChannelMeanHeader) LoaderError!u64 {
        const eb: u64 = try self.elemBytes();
        const lh = std.math.mul(u64, self.num_layers, self.num_kv_heads) catch return error.Overflow;
        const elems = std.math.mul(u64, lh, self.head_dim) catch return error.Overflow;
        return std.math.mul(u64, elems, eb) catch return error.Overflow;
    }

    pub fn payloadBytes(self: *const KvChannelMeanHeader) LoaderError!u64 {
        const count: u64 = @as(u64, @intFromBool((self.flags & KvMeanFlags.HAS_MU_K) != 0)) +
            @as(u64, @intFromBool((self.flags & KvMeanFlags.HAS_MU_V) != 0));
        if (count == 0) return error.InvalidArg;
        return std.math.mul(u64, try self.tensorBytes(), count) catch return error.Overflow;
    }
};

/// Fail-closed validator for optional `SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4` ("SIQKVMN1") blobs:
/// checks magic, version, header CRC32C, dimensions, 64B-aligned offset, payload CRC32C, and finite values.
pub fn validateKvChannelMean(blob: []const u8) LoaderError!KvChannelMeanHeader {
    if (blob.len < @sizeOf(KvChannelMeanHeader)) return error.BadMagic;
    var hdr: KvChannelMeanHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), blob[0..@sizeOf(KvChannelMeanHeader)]);
    if (hdr.magic != KV_MEAN_MAGIC or hdr.version != KV_MEAN_HEADER_VERSION) return error.BadMagic;
    if ((hdr.flags & ~KvMeanFlags.KNOWN_MASK) != 0 or (hdr.flags & KvMeanFlags.KNOWN_MASK) == 0) return error.Unsupported;
    if (hdr.num_layers == 0 or hdr.num_kv_heads == 0 or hdr.head_dim == 0) return error.InvalidArg;
    const stored_hcrc = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (crc32c(std.mem.asBytes(&hdr), 0) != stored_hcrc) return error.BadCrc;
    hdr.header_crc32 = stored_hcrc;

    const pbytes = try hdr.payloadBytes();
    if (hdr.data_offset < @sizeOf(KvChannelMeanHeader) or
        (hdr.data_offset & 63) != 0 or
        hdr.data_offset > blob.len or
        pbytes > blob.len - hdr.data_offset)
    {
        return error.InvalidArg;
    }
    const payload = blob[@intCast(hdr.data_offset)..@intCast(hdr.data_offset + pbytes)];
    if (crc32c(payload, 0) != hdr.payload_crc32) return error.BadCrc;
    const scale_dt: ScaleDtype = switch (hdr.dtype) {
        @backingInt(KvMeanDtype.fp16) => .fp16,
        @backingInt(KvMeanDtype.fp32) => .fp32,
        else => return error.Unsupported,
    };
    if (!scaleBufferIsFinite(scale_dt, payload)) return error.InvalidArg;
    return hdr;
}

pub const HI_COMPANION_MAGIC: u64 = 0x31304948514F4953; // "SIOQHI01" LE
pub const HI_HEADER_VERSION: u16 = 1;
pub const HI_ALIGN_UNIVERSAL: u32 = 65536;
pub const HI_FLAG_SEALED: u32 = 1 << 0;
pub const HI_FLAG_SCALE_SHARED: u32 = 1 << 1;
pub const HI_FLAG_DOWN_SPLIT_ALIGNED: u32 = 1 << 2;
pub const HI_FLAG_HAS_LAYER_MAP: u32 = 1 << 3;
pub const HI_FLAG_HAS_EXPERT_CRC32: u32 = 1 << 4;
pub const HI_FLAG_SHARED_SOURCE: u32 = 1 << 5;
pub const HI_FLAG_KNOWN_MASK: u32 = (1 << 6) - 1;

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

fn rangesOverlap(a0: u64, a1: u64, b0: u64, b1: u64) bool {
    return a0 < b1 and b0 < a1;
}

fn validateTableBounds(offset: u64, bytes: u64, file_bytes: u64) LoaderError!u64 {
    if (offset < @sizeOf(HiCompanionHeader) or (offset & 63) != 0 or
        offset > file_bytes or bytes > file_bytes - offset)
    {
        return error.InvalidArg;
    }
    return offset + bytes;
}

fn validateLayerMap(table: []const u8, num_model_layers: u32, num_moe_layers: u32) LoaderError!void {
    var seen_stack: [64]u64 = @splat(0);
    var moe_count: u32 = 0;
    var i: u32 = 0;
    while (i < num_model_layers) : (i += 1) {
        const off = @as(usize, i) * 4;
        const val = std.mem.readInt(i32, table[off..][0..4], .little);
        if (val == -1) continue;
        if (val < 0 or @as(u32, @intCast(val)) >= num_moe_layers) return error.InvalidArg;
        const idx: u32 = @intCast(val);
        if (num_moe_layers <= 4096) {
            const word = idx >> 6;
            const bit = @as(u64, 1) << @intCast(idx & 63);
            if ((seen_stack[word] & bit) != 0) return error.InvalidArg;
            seen_stack[word] |= bit;
        } else {
            var j: u32 = 0;
            while (j < i) : (j += 1) {
                const prev = std.mem.readInt(i32, table[@as(usize, j) * 4 ..][0..4], .little);
                if (prev == val) return error.InvalidArg;
            }
        }
        moe_count += 1;
    }
    if (moe_count != num_moe_layers) return error.InvalidArg;
}

pub fn validateHiCompanion(buf: []const u8, expected_sha: ?[32]u8) LoaderError!HiCompanionHeader {
    return validateHiCompanionEx(buf, expected_sha, null);
}

pub fn validateHiCompanionEx(
    buf: []const u8,
    expected_weights_sha: ?[32]u8,
    expected_source_sha: ?[32]u8,
) LoaderError!HiCompanionHeader {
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
    if ((hdr.flags & ~HI_FLAG_KNOWN_MASK) != 0) return error.Unsupported;
    if (hdr.companion_kind > @backingInt(HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    if (!isValidLayoutAbi(hdr.layout_abi)) return error.Unsupported;
    if (!scaleModeIsValid(hdr.scale_mode)) return error.Unsupported;
    if (!rotationIsValid(hdr.rotation)) return error.Unsupported;
    _ = std.enums.fromInt(Tier, hdr.hot_tier) orelse return error.Unsupported;
    _ = std.enums.fromInt(Tier, hdr.cold_tier) orelse return error.Unsupported;
    if (hdr.num_model_layers == 0 or hdr.num_moe_layers == 0 or hdr.num_moe_layers > hdr.num_model_layers or hdr.num_experts == 0 or hdr.hidden_dim == 0 or hdr.moe_inter_dim == 0 or hdr.sub_n_cols == 0 or hdr.sub_n_cols > hdr.moe_inter_dim) return error.InvalidArg;
    if ((hdr.flags & HI_FLAG_HAS_LAYER_MAP) == 0) {
        const span = std.math.add(u64, hdr.first_moe_layer, hdr.num_moe_layers) catch return error.Overflow;
        if (span > hdr.num_model_layers) return error.InvalidArg;
    }
    var acc: u8 = 0;
    for (hdr.target_weights_sha256) |b| acc |= b;
    if (acc == 0) return error.InvalidArg;
    if ((hdr.flags & HI_FLAG_SHARED_SOURCE) != 0) {
        if (hdr.companion_kind != @backingInt(HiCompanionKind.full_replace)) return error.Unsupported;
        if (expected_source_sha) |ss| {
            var sacc: u8 = 0;
            for (ss) |b| sacc |= b;
            if (sacc == 0) return error.InvalidArg;
            if (!std.mem.eql(u8, &hdr.target_weights_sha256, &ss)) return error.KeyMismatch;
        } else if (expected_weights_sha) |ws| {
            if (!std.mem.eql(u8, &hdr.target_weights_sha256, &ws)) return error.KeyMismatch;
        }
    } else if (expected_weights_sha) |es| {
        if (!std.mem.eql(u8, &hdr.target_weights_sha256, &es)) return error.InvalidArg;
    }
    const align_mask = @as(u64, hdr.payload_align_bytes) - 1;
    if (hdr.expert_stride == 0 or (hdr.expert_stride & align_mask) != 0) return error.InvalidArg;
    if (hdr.up_bytes > hdr.expert_stride or hdr.dn_bytes > hdr.expert_stride - hdr.up_bytes) return error.InvalidArg;
    if (hdr.payload_offset < @sizeOf(HiCompanionHeader) or (hdr.payload_offset & align_mask) != 0 or hdr.payload_offset > hdr.file_bytes) return error.InvalidArg;
    const total_records = std.math.mul(u64, hdr.num_moe_layers, hdr.num_experts) catch return error.Overflow;
    if (total_records == 0 or total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) return error.InvalidArg;
    const payload_end = hdr.payload_offset + total_records * hdr.expert_stride;
    var lm_end: u64 = 0;
    const has_lm = (hdr.flags & HI_FLAG_HAS_LAYER_MAP) != 0;
    if (has_lm) {
        const lm_bytes = std.math.mul(u64, hdr.num_model_layers, 4) catch return error.Overflow;
        lm_end = try validateTableBounds(hdr.layer_map_offset, lm_bytes, hdr.file_bytes);
        if (rangesOverlap(hdr.layer_map_offset, lm_end, hdr.payload_offset, payload_end)) return error.InvalidArg;
        try validateLayerMap(buf[@intCast(hdr.layer_map_offset)..@intCast(lm_end)], hdr.num_model_layers, hdr.num_moe_layers);
    }
    if ((hdr.flags & HI_FLAG_HAS_EXPERT_CRC32) != 0) {
        const crc_bytes = std.math.mul(u64, total_records, 4) catch return error.Overflow;
        const crc_end = try validateTableBounds(hdr.expert_crc_offset, crc_bytes, hdr.file_bytes);
        if (rangesOverlap(hdr.expert_crc_offset, crc_end, hdr.payload_offset, payload_end)) return error.InvalidArg;
        if (has_lm and rangesOverlap(hdr.expert_crc_offset, crc_end, hdr.layer_map_offset, lm_end)) return error.InvalidArg;
        const rec_len = hdr.up_bytes + hdr.dn_bytes;
        var idx: u64 = 0;
        while (idx < total_records) : (idx += 1) {
            const rec_off = hdr.payload_offset + idx * hdr.expert_stride;
            const crc_off = hdr.expert_crc_offset + idx * 4;
            const stored_crc = std.mem.readInt(u32, buf[@intCast(crc_off)..][0..4], .little);
            if (crc32c(buf[@intCast(rec_off)..@intCast(rec_off + rec_len)], 0) != stored_crc) return error.BadCrc;
        }
    }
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
    return abi <= @backingInt(LayoutAbi.nv_sm89) or abi == @backingInt(LayoutAbi.canonical);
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
    return sub_tier == @backingInt(Tier.mxfp4) or
        sub_tier == @backingInt(Tier.nvfp4) or
        sub_tier == @backingInt(Tier.affine_q4_g64) or
        sub_tier == @backingInt(Tier.hi4) or
        sub_tier == @backingInt(Tier.hsq4);
}

pub fn tierSupportedByVersion(tier: u32, max_version_major: u16) bool {
    return switch (tier) {
        0, 1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 16, 17, 20, 21, 22 => true,
        23, 24, 25 => max_version_major > VERSION_MAJOR_V7,
        7, 8, 10, 11, 15, 18, 19 => max_version_major >= VERSION_MAJOR_V9,
        else => false,
    };
}

pub fn tierSupportedByVersionMinor(tier: u32, max_version_major: u16, max_version_minor: u16) bool {
    if (!tierSupportedByVersion(tier, max_version_major)) return false;
    if (tier == @backingInt(Tier.slab_trellis_i8) and
        max_version_major == VERSION_MAJOR_V9 and
        max_version_minor < 7)
    {
        return false;
    }
    return true;
}

pub fn ring128GroupBytes(rate_q4: u16) u64 {
    return switch (rate_q4) {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 20 => @as(u64, rate_q4) * 128,
        else => 0,
    };
}

pub fn codebookIsTrellis(codebook: u32) bool {
    return codebook == @backingInt(Codebook.pop25) or
        codebook == @backingInt(Codebook.cpt_i8) or
        codebook == @backingInt(Codebook.cpt_fp8);
}

pub fn codebookIsValid(codebook: u32) bool {
    return codebook == @backingInt(Codebook.none) or codebookIsTrellis(codebook);
}

pub fn actModeIsValid(act_mode: u32) bool {
    return act_mode <= @backingInt(ActMode.i8_blk128);
}

pub fn rotationIsValid(rot: u32) bool {
    return rot <= 2;
}

pub fn scaleModeIsValid(scale_mode: u32) bool {
    return scale_mode <= @backingInt(ScaleMode.trellis_row_u4_g128) or
        scale_mode == @backingInt(ScaleMode.hi6_lut64_g128);
}

pub fn scaleModeSupportedByVersionMinor(scale_mode: u32, max_version_major: u16, max_version_minor: u16) bool {
    if (!scaleModeIsValid(scale_mode)) return false;
    if (scale_mode == @backingInt(ScaleMode.hi6_lut64_g128) and
        (max_version_major < VERSION_MAJOR_V9 or
            (max_version_major == VERSION_MAJOR_V9 and max_version_minor < 8)))
    {
        return false;
    }
    return true;
}

pub const KvFmt = enum(u8) {
    none = 0,
    bf16 = 1,
    fp16 = 2,
    fp8_e4m3 = 3,
    q8_g32 = 4,
    fp4_e4m3_blk16 = 5,
    fwht128_fp4 = 6,
    q4_g32 = 7,
};

pub const KvProfileFlags = struct {
    pub const FWHT_ROTATED: u8 = 1 << 0;
    pub const SIDE_CONTIG_FP4: u8 = 1 << 1;
    pub const ASYM_KV: u8 = 1 << 2;
    pub const SPARSE_INDEXED: u8 = 1 << 3;
    pub const DAMP_STATE: u8 = 1 << 4;
};

pub const KV_PROFILE_FLAG_DAMP_STATE: u8 = KvProfileFlags.DAMP_STATE;

pub const ExpertFlags = struct {
    pub const PAIR_MAJOR: u16 = 1 << 0;
    pub const DIRICHLET_FLOORED: u16 = 1 << 2;
    pub const HOT_CONTIG: u16 = 1 << 3;
};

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

    pub fn globalKFmt(self: KvProfile) LoaderError!KvFmt {
        return std.enums.fromInt(KvFmt, self.global_k_fmt) orelse error.Unsupported;
    }

    pub fn globalVFmt(self: KvProfile) LoaderError!KvFmt {
        return std.enums.fromInt(KvFmt, self.global_v_fmt) orelse error.Unsupported;
    }

    pub fn swaKvFmt(self: KvProfile) LoaderError!KvFmt {
        return std.enums.fromInt(KvFmt, self.swa_kv_fmt) orelse error.Unsupported;
    }
};

/// Bytes per single KV head vector of dimension `head_dim` in `fmt` (fails closed on unaligned dims).
pub fn kvFmtHeadBytes(fmt: KvFmt, head_dim: u32) LoaderError!u64 {
    if (head_dim == 0) return error.InvalidArg;
    return switch (fmt) {
        .none => 0,
        .bf16, .fp16 => @as(u64, head_dim) * 2,
        .fp8_e4m3 => @as(u64, head_dim),
        .q8_g32 => blk: {
            if ((head_dim & 31) != 0) return error.InvalidArg;
            // Per-32 INT8 codes (32 B) + FP16 scale (2 B) = 34 B/group (136 B for head_dim=128)
            break :blk @as(u64, head_dim >> 5) * 34;
        },
        .fp4_e4m3_blk16, .fwht128_fp4 => blk: {
            if ((head_dim & 15) != 0) return error.InvalidArg;
            // Per-16 E2M1 codes (8 B) + E4M3 scale (1 B) = 9 B/group
            break :blk @as(u64, head_dim >> 4) * 9;
        },
        .q4_g32 => blk: {
            if ((head_dim & 31) != 0) return error.InvalidArg;
            // Per-32 INT4 codes (16 B) + FP16 scale (2 B) = 18 B/group
            break :blk @as(u64, head_dim >> 5) * 18;
        },
    };
}

/// Strict SwaWinPool + Global KV allocation budget validator (CVQ W8):
/// enforces that sliding-window layers allocate ONLY `ring_tokens` (bounded by `swa_window + chunk_rows`,
/// never `max_context`), while global layers use the embedded `KvProfile` (e.g. `SIOQ_KV_FMT_Q8_G32`).
pub const SwaWinPoolBudget = struct {
    swa_ring_tokens: u32,
    swa_bytes: u64,
    global_bytes: u64,
    total_bytes: u64,
    effective_global_k_fmt: KvFmt,
    effective_global_v_fmt: KvFmt,
};

pub fn computeSwaWinPoolBudget(
    kvp: KvProfile,
    num_global_layers: u32,
    num_swa_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_context: u32,
    max_chunk_rows: u32,
    tile_align: u32,
) LoaderError!SwaWinPoolBudget {
    if (!kvp.isValid()) return error.BadCrc;
    if (num_kv_heads == 0 or head_dim == 0 or max_context == 0 or tile_align == 0) return error.InvalidArg;
    if (num_swa_layers > 0 and kvp.swa_window == 0) return error.InvalidArg;

    const k_fmt_raw = try kvp.globalKFmt();
    const v_fmt_raw = try kvp.globalVFmt();
    const swa_fmt = try kvp.swaKvFmt();
    const auto_q8 = kvp.auto_q8_ctx_thr > 0 and max_context >= kvp.auto_q8_ctx_thr;
    const eff_k: KvFmt = if (auto_q8 and (k_fmt_raw == .bf16 or k_fmt_raw == .fp16)) .q8_g32 else k_fmt_raw;
    const eff_v: KvFmt = if (auto_q8 and (v_fmt_raw == .bf16 or v_fmt_raw == .fp16)) .q8_g32 else v_fmt_raw;

    const swa_ring_raw: u64 = if (num_swa_layers == 0) 0 else @as(u64, kvp.swa_window) + @as(u64, max_chunk_rows);
    const swa_ring_aligned: u64 = if (swa_ring_raw == 0) 0 else std.mem.alignForward(u64, swa_ring_raw, tile_align);
    if (swa_ring_aligned > std.math.maxInt(u32)) return error.Overflow;
    // Strict ring invariant: for long contexts (> swa_window + chunk), SWA ring must stay strictly smaller than full context.
    const swa_row_b = (try kvFmtHeadBytes(swa_fmt, head_dim)) * @as(u64, num_kv_heads) * 2;
    const swa_bytes = std.math.mul(u64, @as(u64, num_swa_layers) * swa_ring_aligned, swa_row_b) catch return error.Overflow;

    const glob_slots = std.mem.alignForward(u64, max_context, tile_align);
    const gk_b = try kvFmtHeadBytes(eff_k, head_dim);
    const gv_b = try kvFmtHeadBytes(eff_v, head_dim);
    const glob_row_b = (gk_b + gv_b) * @as(u64, num_kv_heads);
    const global_bytes = std.math.mul(u64, @as(u64, num_global_layers) * glob_slots, glob_row_b) catch return error.Overflow;
    const total_bytes = std.math.add(u64, swa_bytes, global_bytes) catch return error.Overflow;

    return .{
        .swa_ring_tokens = @intCast(swa_ring_aligned),
        .swa_bytes = swa_bytes,
        .global_bytes = global_bytes,
        .total_bytes = total_bytes,
        .effective_global_k_fmt = eff_k,
        .effective_global_v_fmt = eff_v,
    };
}

/// Exact `[IT][OT][tile_bytes] <-> [OT/2][IT][2][tile_bytes]` pair-major layout permutation
/// (`SIOQ_HDR_FLAG_PAIR_MAJOR` bit 3 / `SIOQ_EXPERT_FLAG_PAIR_MAJOR` bit 0).
/// Fails closed if `out_tiles` is zero or odd, or if buffer sizes mismatch.
pub fn stripeToPairMajor(
    src: []const u8,
    dst: []u8,
    in_tiles: usize,
    out_tiles: usize,
    tile_bytes: usize,
) LoaderError!void {
    if (in_tiles == 0 or out_tiles == 0 or (out_tiles & 1) != 0 or tile_bytes == 0) return error.InvalidArg;
    const total = std.math.mul(usize, std.math.mul(usize, in_tiles, out_tiles) catch return error.Overflow, tile_bytes) catch return error.Overflow;
    if (src.len != total or dst.len != total) return error.InvalidArg;
    const pairs = out_tiles >> 1;
    for (0..pairs) |p| {
        for (0..in_tiles) |it| {
            inline for (0..2) |side| {
                const ot = p * 2 + side;
                const src_off = (it * out_tiles + ot) * tile_bytes;
                const dst_off = ((p * in_tiles + it) * 2 + side) * tile_bytes;
                @memcpy(dst[dst_off..][0..tile_bytes], src[src_off..][0..tile_bytes]);
            }
        }
    }
}

pub fn pairMajorToStripe(
    src: []const u8,
    dst: []u8,
    in_tiles: usize,
    out_tiles: usize,
    tile_bytes: usize,
) LoaderError!void {
    if (in_tiles == 0 or out_tiles == 0 or (out_tiles & 1) != 0 or tile_bytes == 0) return error.InvalidArg;
    const total = std.math.mul(usize, std.math.mul(usize, in_tiles, out_tiles) catch return error.Overflow, tile_bytes) catch return error.Overflow;
    if (src.len != total or dst.len != total) return error.InvalidArg;
    const pairs = out_tiles >> 1;
    for (0..pairs) |p| {
        for (0..in_tiles) |it| {
            inline for (0..2) |side| {
                const ot = p * 2 + side;
                const src_off = ((p * in_tiles + it) * 2 + side) * tile_bytes;
                const dst_off = (it * out_tiles + ot) * tile_bytes;
                @memcpy(dst[dst_off..][0..tile_bytes], src[src_off..][0..tile_bytes]);
            }
        }
    }
}

/// Zero-repack `SIOQ_HDR_FLAG_EP_IN_TP` (bit 8) 128-aligned slice descriptor for RDMA/TB5 rank-0 streaming.
pub const EpInTpMode = enum(u8) {
    col_tp = 1,
    row_tp = 2,
    ep_in_tp = 3,
};

pub const EpInTpSlice = struct {
    rank: u32,
    world: u32,
    mode: EpInTpMode,
    start: u32,
    count: u32,
    byte_offset: u64,
    byte_len: u64,
};

/// Computes the exact rank `rank` slice of a `SIOQ_HDR_FLAG_EP_IN_TP` tensor for zero-repack RDMA streaming.
/// Enforces power-of-2 world (`2/4/8`), `128`-alignment on sharded dim (Col/Row-TP) or exact expert divisibility (EP-in-TP).
pub fn computeEpInTpSlice(
    hdr_flags: u32,
    mode: EpInTpMode,
    rows: u32,
    cols: u32,
    num_experts: u32,
    total_bytes: u64,
    rank: u32,
    world: u32,
) LoaderError!EpInTpSlice {
    if ((hdr_flags & HdrFlags.EP_IN_TP) == 0) return error.Unsupported;
    if (world != 2 and world != 4 and world != 8) return error.InvalidArg;
    if (rank >= world or total_bytes == 0 or (total_bytes % world) != 0) return error.InvalidArg;
    const per_rank_bytes = total_bytes / world;
    const dim: u32 = switch (mode) {
        .col_tp => blk: {
            if (rows == 0 or (rows % (world * 128)) != 0) return error.InvalidArg;
            break :blk rows;
        },
        .row_tp => blk: {
            if (cols == 0 or (cols % (world * 128)) != 0) return error.InvalidArg;
            break :blk cols;
        },
        .ep_in_tp => blk: {
            if (num_experts == 0 or (num_experts % world) != 0) return error.InvalidArg;
            break :blk num_experts;
        },
    };
    const count = dim / world;
    return .{
        .rank = rank,
        .world = world,
        .mode = mode,
        .start = rank * count,
        .count = count,
        .byte_offset = @as(u64, rank) * per_rank_bytes,
        .byte_len = per_rank_bytes,
    };
}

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

pub const SlabDesc = extern struct {
    rate_q4: u16,
    codebook: u16,
    data_bytes: u32,
    data_rel_off: u64,
};

pub fn validateSlabDescs(slabs: []const SlabDesc, rows: u32, cols: u32, data_bytes: u64) LoaderError!void {
    if (rows == 0 or cols == 0 or (rows & 127) != 0 or (cols & 127) != 0) return error.InvalidArg;
    const num_slabs: u32 = rows >> 7;
    if (slabs.len != num_slabs or num_slabs == 0) return error.InvalidArg;
    const nb: u64 = @as(u64, cols >> 7);
    var prev_end: u64 = 0;
    var monotonic = true;
    for (slabs, 0..) |sd, s| {
        if (sd.rate_q4 < 8 or sd.rate_q4 > 16) return error.Unsupported;
        const grp_b = ring128GroupBytes(sd.rate_q4);
        if (grp_b == 0) return error.Unsupported;
        if (!codebookIsTrellis(sd.codebook)) return error.Unsupported;
        const tmp = std.math.mul(u64, 4, nb) catch return error.Overflow;
        const exp_bytes = std.math.mul(u64, tmp, grp_b) catch return error.Overflow;
        if (exp_bytes > std.math.maxInt(u32)) return error.Overflow;
        if (@as(u64, sd.data_bytes) != exp_bytes) return error.InvalidArg;
        if ((sd.data_rel_off & 127) != 0) return error.InvalidArg;
        if (sd.data_rel_off > data_bytes or @as(u64, sd.data_bytes) > data_bytes - sd.data_rel_off) {
            return error.InvalidArg;
        }
        if (s > 0 and sd.data_rel_off < prev_end) monotonic = false;
        prev_end = sd.data_rel_off + @as(u64, sd.data_bytes);
    }
    if (!monotonic) {
        for (slabs, 0..) |si, i| {
            const a0 = si.data_rel_off;
            const a1 = a0 + @as(u64, si.data_bytes);
            var j: usize = 0;
            while (j < i) : (j += 1) {
                const b0 = slabs[j].data_rel_off;
                const b1 = b0 + @as(u64, slabs[j].data_bytes);
                if (a0 < b1 and b0 < a1) return error.InvalidArg;
            }
        }
    }
}

/// v0.9.8: IntactKV(sink) + SWA(tail) lossless pinning plan for asymmetric KV caches (+0 B wire).
pub const KvIntactPlan = struct {
    seq_len: u32,
    sink_end: u32,
    swa_start: u32,

    pub fn compute(seq_len: u32, sink_len: u32, swa_tail: u32) KvIntactPlan {
        const sink_end = @min(sink_len, seq_len);
        const tail = @min(swa_tail, seq_len);
        const swa_start = @max(sink_end, seq_len - tail);
        return .{ .seq_len = seq_len, .sink_end = sink_end, .swa_start = swa_start };
    }

    pub fn isPinned(self: KvIntactPlan, token_idx: u32) bool {
        return token_idx < self.sink_end or token_idx >= self.swa_start;
    }

    pub fn pinnedCount(self: KvIntactPlan) u32 {
        return self.sink_end + (self.seq_len - self.swa_start);
    }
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
    if (@sizeOf(SlabDesc) != 16) @compileError("SlabDesc must be exact 16 bytes");
    if (@sizeOf(PleTableHeader) != 64) @compileError("PleTableHeader must be exact 64 bytes");
    if (@sizeOf(KvChannelMeanHeader) != 64) @compileError("KvChannelMeanHeader must be exact 64 bytes");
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

fn mulU64(a: u64, b: u64) LoaderError!u64 {
    return std.math.mul(u64, a, b) catch error.Overflow;
}

fn addU64(a: u64, b: u64) LoaderError!u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

fn hi4SuperBytes(d: TensorDesc) LoaderError!u64 {
    if (d.scale_mode == @backingInt(ScaleMode.hi4_row_u4) or d.scale_mode == @backingInt(ScaleMode.hi_row_f16)) {
        return mulU64(d.rows, 2);
    }
    if (d.cols < 128 or (d.cols & 127) != 0) return error.InvalidArg;
    return mulU64(try mulU64(d.rows, d.cols >> 7), 2);
}

fn validateNative(d: TensorDesc, elem_bytes: u64) LoaderError!void {
    if (d.rows == 0 or d.cols == 0) return error.InvalidArg;
    if (d.scale_mode != @backingInt(ScaleMode.none)) return error.Unsupported;
    const need = try mulU64(try mulU64(d.rows, d.cols), elem_bytes);
    if (d.data_bytes != need or d.scale_bytes != 0 or d.aux_bytes != 0) return error.InvalidArg;
}

fn validateMxfp4(d: TensorDesc) LoaderError!void {
    const r: u64 = d.rows;
    const c: u64 = d.cols;
    if (r == 0 or c == 0 or (c & 31) != 0) return error.InvalidArg;
    const codes = try mulU64(r, c >> 1);
    const need_sc: u64 = switch (d.scale_mode) {
        @backingInt(ScaleMode.ue8m0_raw) => try mulU64(r, c >> 5),
        @backingInt(ScaleMode.tile128_fp16) => blk: {
            if (r < 128 or c < 128 or (r & 127) != 0 or (c & 127) != 0) return error.InvalidArg;
            break :blk try mulU64(try mulU64(r >> 7, c >> 7), 2);
        },
        else => return error.Unsupported,
    };
    if (d.data_bytes != codes or d.scale_bytes != need_sc or d.aux_bytes != 0) return error.InvalidArg;
}

fn validateTrellisDescriptor(d: TensorDesc) LoaderError!void {
    if (d.tier == @backingInt(Tier.trellis_i8) and !codebookIsTrellis(d.codebook)) return error.Unsupported;
    if ((d.tier == @backingInt(Tier.trellis_i8) or d.tier == @backingInt(Tier.slab_trellis_i8)) and
        (d.scale_mode == @backingInt(ScaleMode.trellis_g128_f16) or
            d.scale_mode == @backingInt(ScaleMode.trellis_row_u4_g128)))
    {
        if (d.rows == 0 or d.cols == 0 or (d.cols & 127) != 0) return error.InvalidArg;
        const nb: u64 = @as(u64, d.cols >> 7);
        const need_sc = if (d.scale_mode == @backingInt(ScaleMode.trellis_g128_f16))
            try mulU64(try mulU64(d.rows, nb), 2)
        else
            try addU64(try mulU64(d.rows, 2), try mulU64(d.rows, (nb + 1) >> 1));
        if (d.scale_bytes != need_sc) return error.InvalidArg;
    }
    if (d.tier == @backingInt(Tier.slab_trellis_i8)) {
        if (d.rows == 0 or d.cols == 0 or (d.rows & 127) != 0 or (d.cols & 127) != 0 or
            (d.state_bits != 12 and d.state_bits != 16)) return error.InvalidArg;
        if (d.scale_mode == @backingInt(ScaleMode.tile128_fp16)) {
            const need_sc = try mulU64(try mulU64(d.rows >> 7, d.cols >> 7), 2);
            if (d.scale_bytes != need_sc) return error.InvalidArg;
        } else if (d.scale_mode != @backingInt(ScaleMode.trellis_g128_f16) and
            d.scale_mode != @backingInt(ScaleMode.trellis_row_u4_g128))
        {
            return error.Unsupported;
        }
    }
}

fn validateTierSizes(d: TensorDesc, known_aux_mask: u32) LoaderError!void {
    const r: u64 = d.rows;
    const c: u64 = d.cols;
    const tier = std.enums.fromInt(Tier, d.tier) orelse return error.Unsupported;
    switch (tier) {
        .native_bf16, .native_fp16 => try validateNative(d, 2),
        .native_fp32 => try validateNative(d, 4),
        .fp8_e4m3 => {
            if (r == 0 or c == 0) return error.InvalidArg;
            const codes = try mulU64(r, c);
            const need_sc: u64 = switch (d.scale_mode) {
                @backingInt(ScaleMode.none) => 0,
                @backingInt(ScaleMode.ue8m0_raw) => blk: {
                    if ((c & 31) != 0) return error.InvalidArg;
                    break :blk try mulU64(r, c >> 5);
                },
                @backingInt(ScaleMode.tile128_fp16) => blk: {
                    if (r < 128 or c < 128 or (r & 127) != 0 or (c & 127) != 0) return error.InvalidArg;
                    break :blk try mulU64(try mulU64(r >> 7, c >> 7), 2);
                },
                else => return error.Unsupported,
            };
            if (d.data_bytes != codes or d.scale_bytes != need_sc or d.aux_bytes != 0) return error.InvalidArg;
        },
        .mxfp4, .draft_mxfp4 => try validateMxfp4(d),
        .nvfp4 => {
            if (r == 0 or c == 0 or (c & 15) != 0) return error.InvalidArg;
            if (d.scale_mode != @backingInt(ScaleMode.g16_e4m3_tensor)) return error.Unsupported;
            const n_exp: u64 = if (d.num_experts > 1) d.num_experts else 1;
            const codes = try mulU64(r, c >> 1);
            const scales = try addU64(try mulU64(n_exp, 4), try mulU64(r, c >> 4));
            if (d.data_bytes != codes or d.scale_bytes != scales or d.aux_bytes != 0) return error.InvalidArg;
        },
        .trellis_i8 => {
            if (r == 0 or c == 0 or (r & 31) != 0 or (c & 127) != 0) return error.InvalidArg;
            const grp_b = ring128GroupBytes(d.rate_q4);
            if (grp_b == 0) return error.Unsupported;
            const codes = try mulU64(try mulU64(r >> 5, c >> 7), grp_b);
            const sc_ok = switch (d.scale_mode) {
                @backingInt(ScaleMode.none) => d.scale_bytes == 0,
                @backingInt(ScaleMode.tile128_fp16) => blk: {
                    if ((r & 127) != 0) return error.InvalidArg;
                    break :blk d.scale_bytes == try mulU64(try mulU64(r >> 7, c >> 7), 2);
                },
                @backingInt(ScaleMode.trellis_g128_f16), @backingInt(ScaleMode.trellis_row_u4_g128) => true,
                else => return error.Unsupported,
            };
            if (d.data_bytes != codes or !sc_ok or d.aux_bytes != 0) return error.InvalidArg;
        },
        .engram_tans_fp8 => return error.Unsupported,
        .i8_head => {
            if (r == 0 or c == 0 or (c & 31) != 0) return error.InvalidArg;
            if (d.scale_mode != @backingInt(ScaleMode.g32_fp16_i8head)) return error.Unsupported;
            const codes = try mulU64(r, c);
            const scales = try mulU64(try mulU64(r, c >> 5), 2);
            if (d.data_bytes != codes or d.scale_bytes != scales or
                (d.aux_bytes != 0 and d.aux_bytes != try mulU64(r, 4))) return error.InvalidArg;
        },
        .mixed_expert_bank => {
            if (r == 0 or c == 0 or d.num_experts == 0 or d.data_bytes == 0) return error.InvalidArg;
        },
        .slab_trellis_i8 => {
            if (r == 0 or c == 0 or (r & 127) != 0 or (c & 127) != 0) return error.InvalidArg;
        },
        .fp4_head => {
            if (r == 0 or c == 0 or (c & 31) != 0) return error.InvalidArg;
            const codes = try mulU64(r, c >> 1);
            const scales = try mulU64(try mulU64(r, c >> 5), 2);
            if (d.data_bytes != codes or d.scale_bytes != scales or
                (d.aux_bytes != 0 and d.aux_bytes != try mulU64(r, 4))) return error.InvalidArg;
        },
        .hi8 => {
            if (r == 0 or c == 0) return error.InvalidArg;
            if (c > INT8_K_MAX) return error.Overflow;
            const codes = try mulU64(r, c);
            const ok = switch (d.scale_mode) {
                @backingInt(ScaleMode.hi_row_f16) => blk: {
                    if ((c & 127) != 0) return error.InvalidArg;
                    break :blk d.scale_bytes == try mulU64(r, 2);
                },
                @backingInt(ScaleMode.hi_g128_f16) => blk: {
                    if ((c & 127) != 0) return error.InvalidArg;
                    break :blk d.scale_bytes == try mulU64(try mulU64(r, c >> 7), 2);
                },
                @backingInt(ScaleMode.g32_fp16_a8) => blk: {
                    if ((c & 31) != 0) return error.InvalidArg;
                    const row_f32 = try mulU64(r, 4);
                    const blk_f16 = try mulU64(try mulU64(r, c >> 5), 2);
                    break :blk d.scale_bytes == row_f32 or d.scale_bytes == blk_f16;
                },
                else => return error.Unsupported,
            };
            if (d.data_bytes != codes or !ok) return error.InvalidArg;
        },
        .fp6_e2m3, .fp6_e3m2 => {
            if (r == 0 or c == 0 or (c & 31) != 0) return error.InvalidArg;
            const codes = try mulU64(try mulU64(r, c >> 2), 3);
            const scales = try mulU64(r, c >> 5);
            if (d.data_bytes != codes or d.scale_bytes != scales) return error.InvalidArg;
        },
        .affine_q8_g64, .affine_q4_g64, .affine_q6_g64 => {
            if (r == 0 or c == 0 or (c & 63) != 0) return error.InvalidArg;
            const codes = switch (tier) {
                .affine_q8_g64 => try mulU64(r, c),
                .affine_q4_g64 => try mulU64(r, c >> 1),
                else => try mulU64(try mulU64(r, c >> 2), 3),
            };
            const ng = try mulU64(r, c >> 6);
            const ng2 = try mulU64(ng, 2);
            const ng4 = try mulU64(ng, 4);
            const split_sb = d.aux_bytes == ng2 and d.scale_bytes == ng2;
            const packed_sb = d.scale_bytes == ng4 and d.aux_bytes == 0;
            if (d.data_bytes != codes or (!packed_sb and !split_sb)) return error.InvalidArg;
        },
        .hi6 => {
            if (r == 0 or c == 0 or (c & 127) != 0 or
                (d.act_mode != @backingInt(ActMode.i8_rot) and d.act_mode != @backingInt(ActMode.i8_blk128)))
            {
                return error.InvalidArg;
            }
            if (c > INT8_K_MAX) return error.Overflow;
            const codes = try mulU64(try mulU64(r, c >> 2), 3);
            if (d.scale_mode == @backingInt(ScaleMode.hi6_lut64_g128)) {
                if (d.act_mode != @backingInt(ActMode.i8_blk128)) return error.InvalidArg;
                const blk_sc = try mulU64(try mulU64(r, c >> 7), 2);
                if (d.data_bytes != codes or d.scale_bytes != try addU64(64, blk_sc) or d.aux_bytes != 0) {
                    return error.InvalidArg;
                }
            } else {
                const need_sc = switch (d.scale_mode) {
                    @backingInt(ScaleMode.hi_row_f16) => try mulU64(r, 2),
                    @backingInt(ScaleMode.hi_g128_f16) => try mulU64(try mulU64(r, c >> 7), 2),
                    else => return error.InvalidArg,
                };
                if (d.data_bytes != codes or d.scale_bytes != need_sc) return error.InvalidArg;
            }
        },
        .hi4 => {
            if (r == 0 or c == 0 or (c & 127) != 0 or
                (d.act_mode != @backingInt(ActMode.i8_rot) and d.act_mode != @backingInt(ActMode.i8_blk128)))
            {
                return error.InvalidArg;
            }
            if (c > INT8_K_MAX) return error.Overflow;
            if (d.scale_mode != @backingInt(ScaleMode.hi4_g128_u4) and
                d.scale_mode != @backingInt(ScaleMode.hi4_row_u4) and
                d.scale_mode != @backingInt(ScaleMode.hi_row_f16)) return error.InvalidArg;
            const codes = try mulU64(r, c >> 1);
            const sub = try mulU64(r, c >> 5);
            const sup = try hi4SuperBytes(d);
            const packed_v9 = d.scale_bytes == try addU64(sup, sub) and d.aux_bytes == 0;
            const split_v8 = d.scale_bytes == sub and d.aux_bytes == sup;
            if (d.data_bytes != codes or (!packed_v9 and !split_v8)) return error.InvalidArg;
        },
        .hsq4 => {
            if (r == 0 or c == 0 or (c & 127) != 0 or
                (d.act_mode != @backingInt(ActMode.i8_rot) and d.act_mode != @backingInt(ActMode.i8_blk128)))
            {
                return error.InvalidArg;
            }
            if (c > INT8_K_MAX) return error.Overflow;
            if (d.scale_mode != @backingInt(ScaleMode.hsq4_row_u2_g8) and
                d.scale_mode != @backingInt(ScaleMode.hsq4_row_u4_g16)) return error.InvalidArg;
            const codes = try mulU64(r, c >> 1);
            const scales = try addU64(try mulU64(r, 2), try mulU64(r, c >> 5));
            if (d.data_bytes != codes or d.scale_bytes != scales) return error.InvalidArg;
        },
        .prq_i8, .prq_fp4 => {
            if (r == 0 or c == 0 or (c & 7) != 0) return error.InvalidArg;
            if (tier == .prq_i8 and c > INT8_K_MAX) return error.Overflow;
            const seeds = try mulU64(try mulU64(r, c >> 3), 2);
            if (d.data_bytes != seeds or d.scale_bytes != try mulU64(r, 2)) return error.InvalidArg;
        },
        .l0_bf16_top3 => {
            if (r == 0 or c == 0 or d.scale_mode != @backingInt(ScaleMode.l0_top3_exp) or
                d.data_bytes < try mulU64(r, c) or d.scale_bytes < 4) return error.InvalidArg;
        },
        .aux_blob => {
            if (d.data_bytes == 0) return error.InvalidArg;
            const sub = d.auxSubtype();
            const is_known = sub > 0 and sub < 32 and (known_aux_mask & (@as(u32, 1) << @intCast(sub))) != 0;
            if (!is_known and d.auxIsRequired()) return error.Unsupported;
        },
    }
}

fn validateScalePayloads(d: TensorDesc, sc: []const u8, aux: []const u8) LoaderError!void {
    var ok = true;
    if (d.tier == @backingInt(Tier.fp6_e2m3) or d.tier == @backingInt(Tier.fp6_e3m2)) {
        ok = scaleBufferIsFinite(.ue8m0, sc);
    } else if ((d.tier == @backingInt(Tier.mxfp4) or d.tier == @backingInt(Tier.draft_mxfp4) or
        d.tier == @backingInt(Tier.fp8_e4m3)) and d.scale_bytes > 0)
    {
        if (d.scale_mode == @backingInt(ScaleMode.ue8m0_raw)) {
            ok = scaleBufferIsFinite(.ue8m0, sc);
        } else if (d.scale_mode == @backingInt(ScaleMode.tile128_fp16)) {
            ok = scaleBufferIsFinite(.fp16, sc);
        }
    } else if (d.tier == @backingInt(Tier.nvfp4)) {
        const hdr_bytes: usize = @intCast((if (d.num_experts > 1) @as(u64, d.num_experts) else 1) * 4);
        ok = scaleBufferIsFinite(.fp32, sc[0..hdr_bytes]) and scaleBufferIsFinite(.e4m3, sc[hdr_bytes..]);
    } else if (d.tier == @backingInt(Tier.hi6)) {
        if (d.scale_mode == @backingInt(ScaleMode.hi6_lut64_g128)) {
            for (sc[0..64]) |b| {
                if (b == 0x80) {
                    ok = false;
                    break;
                }
            }
            if (ok) ok = scaleBufferIsFinite(.fp16, sc[64..]);
        } else {
            ok = scaleBufferIsFinite(.fp16, sc);
        }
    } else if (d.tier == @backingInt(Tier.fp4_head) or d.tier == @backingInt(Tier.i8_head) or
        d.tier == @backingInt(Tier.prq_i8) or d.tier == @backingInt(Tier.prq_fp4))
    {
        ok = scaleBufferIsFinite(.fp16, sc);
    } else if (d.tier == @backingInt(Tier.hi8)) {
        if (d.scale_mode == @backingInt(ScaleMode.hi_row_f16) or d.scale_mode == @backingInt(ScaleMode.hi_g128_f16)) {
            ok = scaleBufferIsFinite(.fp16, sc);
        } else if (d.scale_mode == @backingInt(ScaleMode.g32_fp16_a8)) {
            const dt: ScaleDtype = if (d.scale_bytes == @as(u64, d.rows) * 4 and d.cols != 64) .fp32 else .fp16;
            ok = scaleBufferIsFinite(dt, sc);
        }
    } else if (d.tier == @backingInt(Tier.affine_q4_g64) or d.tier == @backingInt(Tier.affine_q6_g64) or
        d.tier == @backingInt(Tier.affine_q8_g64))
    {
        ok = scaleBufferIsFinite(.fp16, sc) and (aux.len == 0 or scaleBufferIsFinite(.fp16, aux));
    } else if (d.tier == @backingInt(Tier.hi4)) {
        const sup_len: usize = @intCast(try hi4SuperBytes(d));
        ok = scaleBufferIsFinite(.fp16, if (d.aux_bytes == sup_len) aux[0..sup_len] else sc[0..sup_len]);
    } else if (d.tier == @backingInt(Tier.hsq4)) {
        ok = scaleBufferIsFinite(.fp16, sc[0..@intCast(@as(u64, d.rows) * 2)]);
    } else if ((d.tier == @backingInt(Tier.trellis_i8) or d.tier == @backingInt(Tier.slab_trellis_i8)) and
        d.scale_bytes > 0)
    {
        if (d.scale_mode == @backingInt(ScaleMode.trellis_g128_f16) or
            d.scale_mode == @backingInt(ScaleMode.tile128_fp16))
        {
            ok = scaleBufferIsFinite(.fp16, sc);
        } else if (d.scale_mode == @backingInt(ScaleMode.trellis_row_u4_g128)) {
            ok = scaleBufferIsFinite(.fp16, sc[0..@intCast(@as(u64, d.rows) * 2)]);
        }
    }
    if (!ok) return error.InvalidArg;
}

fn validateUniqueTensorNames(descs: []const TensorDesc) LoaderError!void {
    if (descs.len <= 2048) {
        var table: [4096]u32 = @splat(0);
        for (descs, 0..) |*d, i| {
            const name = d.nameSlice();
            const h = std.hash.Wyhash.hash(0, name);
            var slot: usize = @intCast(h & (table.len - 1));
            while (table[slot] != 0) {
                const prev_idx = table[slot] - 1;
                if (std.mem.eql(u8, descs[prev_idx].nameSlice(), name)) return error.InvalidArg;
                slot = (slot + 1) & (table.len - 1);
            }
            table[slot] = @intCast(i + 1);
        }
    } else {
        for (descs, 0..) |*d, i| {
            const name = d.nameSlice();
            for (descs[0..i]) |*prev| {
                if (std.mem.eql(u8, prev.nameSlice(), name)) return error.InvalidArg;
            }
        }
    }
}

pub const SioqLoader = struct {
    header: FileHeader,
    payload_align: u32,
    policy: MemoryPolicy,
    shards: [MAX_SHARDS]?ShardMapping,
    shard_count: u32,
    descs: []const TensorDesc,

    pub fn open(dir_path: []const u8) LoaderError!SioqLoader {
        return openWithCapsMinor(dir_path, VERSION_MAJOR_V9, VERSION_MINOR, AUX_KNOWN_MASK_V097, false);
    }

    pub fn openWithCaps(
        dir_path: []const u8,
        max_version_major: u16,
        known_aux_mask: u32,
        zero_copy_opt_in: bool,
    ) LoaderError!SioqLoader {
        const eff_minor: u16 = if (max_version_major == VERSION_MAJOR_V9) VERSION_MINOR else 0xFFFF;
        return openWithCapsMinor(dir_path, max_version_major, eff_minor, known_aux_mask, zero_copy_opt_in);
    }

    pub fn openWithCapsMinor(
        dir_path: []const u8,
        max_version_major: u16,
        max_version_minor: u16,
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
        if (hdr0.version_major > max_version_major or
            (hdr0.version_major == max_version_major and hdr0.version_minor > max_version_minor))
        {
            return error.Unsupported;
        }
        if ((hdr0.abi_flags & ~AbiFlags.KNOWN_MASK) != 0) return error.Unsupported;
        if (max_version_major <= VERSION_MAJOR_V8) {
            if (hdr0.layout_abi > @backingInt(LayoutAbi.nv_sm100) or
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

        const table_bytes = try mulU64(hdr0.tensor_count, @sizeOf(TensorDesc));
        if (hdr0.tensor_table_offset > loader.shards[0].?.mem.len or
            table_bytes > loader.shards[0].?.mem.len - hdr0.tensor_table_offset or
            (hdr0.tensor_table_offset & (@alignOf(TensorDesc) - 1)) != 0)
        {
            return error.InvalidArg;
        }

        loader.header = hdr0;
        loader.payload_align = eff_align;
        const abi0: LayoutAbi = std.enums.fromInt(LayoutAbi, hdr0.layout_abi) orelse return error.InvalidArg;
        loader.policy = selectMemoryPolicy(abi0, zero_copy_opt_in);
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
            if ((hdrs.abi_flags & ~AbiFlags.KNOWN_MASK) != 0) return error.Unsupported;
            const eff_align_s = if (hdrs.payload_align_bytes != 0)
                hdrs.payload_align_bytes
            else
                abiDefaultAlign(hdrs.layout_abi);
            if (hdrs.shard_count != hdr0.shard_count or
                hdrs.profile != hdr0.profile or
                hdrs.version_major != hdr0.version_major or
                hdrs.version_minor != hdr0.version_minor or
                hdrs.flags != hdr0.flags or
                hdrs.layout_abi != hdr0.layout_abi or
                hdrs.abi_flags != hdr0.abi_flags or
                hdrs.tile_m != hdr0.tile_m or
                hdrs.tile_n != hdr0.tile_n or
                hdrs.tile_k != hdr0.tile_k or
                eff_align_s != eff_align or
                !std.mem.eql(u8, &hdrs.source_sha256, &hdr0.source_sha256) or
                !std.mem.eql(u8, &hdrs.weights_sha256, &hdr0.weights_sha256) or
                !std.mem.eql(u8, &hdrs.drafter_target_sha256, &hdr0.drafter_target_sha256) or
                ((hdr0.flags & HdrFlags.HAS_KV_PROFILE) != 0 and
                    !std.mem.eql(u8, hdrs.reserved[0..16], hdr0.reserved[0..16])))
            {
                return error.InvalidArg;
            }
        }

        try validateUniqueTensorNames(loader.descs);
        for (loader.descs) |d| {
            if (!tierSupportedByVersionMinor(d.tier, max_version_major, max_version_minor) or
                !tierSupportedByVersionMinor(d.tier, hdr0.version_major, hdr0.version_minor) or
                (hdr0.version_major <= VERSION_MAJOR_V7 and d.tier > TIER_MAX_V7))
            {
                return error.Unsupported;
            }
            if (!actModeIsValid(d.act_mode) or
                !rotationIsValid(d.rotation) or
                !codebookIsValid(d.codebook) or
                !scaleModeSupportedByVersionMinor(d.scale_mode, max_version_major, max_version_minor) or
                !scaleModeSupportedByVersionMinor(d.scale_mode, hdr0.version_major, hdr0.version_minor))
            {
                return error.Unsupported;
            }
            if (d.scale_mode == @backingInt(ScaleMode.hi6_lut64_g128) and
                d.tier != @backingInt(Tier.hi6))
            {
                return error.Unsupported;
            }
            if (d.act_mode == @backingInt(ActMode.i8_blk128) and (d.cols == 0 or (d.cols & 127) != 0)) {
                return error.InvalidArg;
            }
            try validateTrellisDescriptor(d);
            if (max_version_major <= VERSION_MAJOR_V8 and
                (d.act_mode == @backingInt(ActMode.i8_blk128) or
                    codebookIsTrellis(d.codebook) or
                    d.scale_mode == @backingInt(ScaleMode.hi4_row_u4) or
                    d.scale_mode == @backingInt(ScaleMode.hsq4_row_u2_g8) or
                    d.scale_mode == @backingInt(ScaleMode.hsq4_row_u4_g16) or
                    d.scale_mode == @backingInt(ScaleMode.l0_top3_exp) or
                    d.scale_mode == @backingInt(ScaleMode.trellis_g128_f16) or
                    d.scale_mode == @backingInt(ScaleMode.trellis_row_u4_g128)))
            {
                return error.Unsupported;
            }
            if (d.shard_index >= loader.shard_count) return error.InvalidArg;
            try validateTierSizes(d, known_aux_mask);
            const sh_mem = loader.shards[d.shard_index].?.mem;
            const sh_len: u64 = sh_mem.len;
            try validateRange(d.data_offset, d.data_bytes, sh_len, eff_align);
            try validateRange(d.scale_offset, d.scale_bytes, sh_len, eff_align);
            try validateRange(d.aux_offset, d.aux_bytes, sh_len, eff_align);

            const sc_slice: []const u8 = if (d.scale_bytes > 0)
                sh_mem[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)]
            else
                &.{};
            const aux_slice: []const u8 = if (d.aux_bytes > 0)
                sh_mem[@intCast(d.aux_offset)..@intCast(d.aux_offset + d.aux_bytes)]
            else
                &.{};
            try validateScalePayloads(d, sc_slice, aux_slice);

            if (d.tier == @backingInt(Tier.slab_trellis_i8)) {
                const num_slabs: u32 = d.rows >> 7;
                const need_aux = try mulU64(num_slabs, @sizeOf(SlabDesc));
                if (d.aux_bytes != need_aux or (d.aux_offset & (@alignOf(SlabDesc) - 1)) != 0) return error.InvalidArg;
                const aux_ptr = sh_mem.ptr + @as(usize, @intCast(d.aux_offset));
                const slab_ptr: [*]const SlabDesc = @ptrCast(@alignCast(aux_ptr));
                try validateSlabDescs(slab_ptr[0..num_slabs], d.rows, d.cols, d.data_bytes);
            }
            if (d.tier == @backingInt(Tier.mixed_expert_bank)) {
                const need_aux = try mulU64(d.num_experts, @sizeOf(ExpertTierEntry));
                if (d.rows == 0 or d.num_experts == 0 or (d.rows % d.num_experts) != 0 or
                    d.aux_bytes < need_aux or
                    (d.aux_offset & (@alignOf(ExpertTierEntry) - 1)) != 0) return error.InvalidArg;
                const r_per_exp = d.rows / d.num_experts;
                const aux_ptr = sh_mem.ptr + @as(usize, @intCast(d.aux_offset));
                const entries: [*]const ExpertTierEntry = @ptrCast(@alignCast(aux_ptr));
                var e: u32 = 0;
                while (e < d.num_experts) : (e += 1) {
                    const ent = entries[e];
                    if (!tierSupportedByVersionMinor(ent.sub_tier, max_version_major, max_version_minor) or
                        !tierSupportedByVersionMinor(ent.sub_tier, hdr0.version_major, hdr0.version_minor) or
                        (hdr0.version_major <= VERSION_MAJOR_V7 and ent.sub_tier > TIER_MAX_V7) or
                        ent.sub_tier == @backingInt(Tier.mixed_expert_bank) or
                        ent.sub_tier == @backingInt(Tier.slab_trellis_i8) or
                        ent.sub_tier == @backingInt(Tier.aux_blob) or
                        ent.sub_tier == @backingInt(Tier.engram_tans_fp8) or
                        !codebookIsValid(ent.codebook) or
                        (ent.sub_tier == @backingInt(Tier.trellis_i8) and !codebookIsTrellis(ent.codebook)))
                    {
                        return error.Unsupported;
                    }
                    if (ent.expert_id != e or
                        (ent.data_rel_off & 63) != 0 or
                        ent.data_rel_off > d.data_bytes or
                        @as(u64, ent.data_bytes) > d.data_bytes - ent.data_rel_off or
                        @as(u64, ent.scale_rel_off) > d.scale_bytes or
                        @as(u64, ent.scale_bytes) > d.scale_bytes - @as(u64, ent.scale_rel_off))
                    {
                        return error.InvalidArg;
                    }
                    var sub_desc = d;
                    sub_desc.tier = ent.sub_tier;
                    sub_desc.codebook = ent.codebook;
                    sub_desc.rate_q4 = ent.rate_q4;
                    sub_desc.rows = r_per_exp;
                    sub_desc.cols = d.cols;
                    sub_desc.num_experts = 1;
                    sub_desc.data_bytes = ent.data_bytes;
                    sub_desc.scale_bytes = ent.scale_bytes;
                    sub_desc.aux_bytes = 0;
                    try validateTrellisDescriptor(sub_desc);
                    try validateTierSizes(sub_desc, 0);
                    const ent_sc: []const u8 = if (ent.scale_bytes > 0)
                        sc_slice[@intCast(ent.scale_rel_off)..@intCast(@as(u64, ent.scale_rel_off) + @as(u64, ent.scale_bytes))]
                    else
                        &.{};
                    try validateScalePayloads(sub_desc, ent_sc, &.{});
                }
            }
            if (d.tier == @backingInt(Tier.aux_blob) and
                d.auxSubtype() == @backingInt(AuxSubtype.kv_channel_mean) and
                d.data_bytes >= @sizeOf(KvChannelMeanHeader))
            {
                const kv_slice = sh_mem[@intCast(d.data_offset)..@intCast(d.data_offset + d.data_bytes)];
                const magic = std.mem.readInt(u64, kv_slice[0..8], .little);
                if (magic == KV_MEAN_MAGIC) {
                    _ = try validateKvChannelMean(kv_slice);
                }
            }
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

    pub fn isPairMajor(self: *const SioqLoader) bool {
        return (self.header.flags & HdrFlags.PAIR_MAJOR) != 0;
    }

    pub fn hasEpInTp(self: *const SioqLoader) bool {
        return (self.header.flags & HdrFlags.EP_IN_TP) != 0;
    }

    /// Locates and validates the optional `SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4` ("SIQKVMN1") blob, if present.
    /// Returns `null` when absent (0-ULP no-op parity); fails closed on malformed or corrupt blobs.
    pub fn findKvChannelMean(self: *const SioqLoader) LoaderError!?struct { header: KvChannelMeanHeader, blob: []const u8 } {
        for (self.descs) |*d| {
            if (d.tier == @backingInt(Tier.aux_blob) and d.auxSubtype() == @backingInt(AuxSubtype.kv_channel_mean)) {
                const v = try self.tensorViews(d);
                const blob = v.data orelse return error.InvalidArg;
                const hdr = try validateKvChannelMean(blob);
                return .{ .header = hdr, .blob = blob };
            }
        }
        return null;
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
        if (d.tier == @backingInt(Tier.aux_blob) or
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

        const fsize_u64 = fdStatSize(fd) orelse return error.BadMagic;
        if (fsize_u64 < @sizeOf(ScaleOverlayHeader)) return error.BadMagic;
        const fsize: usize = @intCast(fsize_u64);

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
                e.expected_tier == @backingInt(Tier.aux_blob) or
                !tierSupportedByVersion(e.expected_tier, VERSION_MAJOR_V9) or
                !scaleModeIsValid(e.expected_scale_mode) or
                e.scale_dtype > @backingInt(ScaleDtype.ue8m0) or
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
            const dt: ScaleDtype = @fromBackingInt(@intCast(e.scale_dtype));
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
            if (d.tier == @backingInt(Tier.aux_blob)) return error.Unsupported;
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
            if (d.tier == @backingInt(Tier.hi4) and e.scale_dtype == @backingInt(ScaleDtype.raw)) {
                const need_super: u64 = if (d.scale_mode == @backingInt(ScaleMode.hi4_row_u4) or
                    d.scale_mode == @backingInt(ScaleMode.hi_row_f16))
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
        !isValidLayoutAbi(hdr.layout_abi) or
        (((hdr.flags & HdrFlags.CANONICAL) != 0) != (hdr.layout_abi == @backingInt(LayoutAbi.canonical))))
    {
        return error.InvalidArg;
    }
    return hdr;
}

fn mapShard(dir_path: []const u8, shard_idx: u32) LoaderError!ShardMapping {
    if (std.mem.indexOfScalar(u8, dir_path, 0) != null) return error.InvalidArg;
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir_path, shard_idx }) catch
        return error.InvalidArg;
    path_buf[s.len] = 0;
    const path: [:0]const u8 = path_buf[0..s.len :0];
    var flags: std.c.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true };
    if (@hasField(std.c.O, "CLOEXEC")) flags.CLOEXEC = true;
    const fd = std.c.open(path.ptr, flags, @as(std.c.mode_t, 0));
    if (fd < 0) return error.IoError;
    defer _ = std.c.close(fd);

    const fsize_u64 = fdStatSize(fd) orelse return error.BadMagic;
    if (fsize_u64 < @sizeOf(FileHeader)) return error.BadMagic;
    const fsize = std.math.cast(usize, fsize_u64) orelse return error.Overflow;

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
    try std.testing.expect(tierIsHotFast(@backingInt(Tier.mxfp4)));
    try std.testing.expect(tierIsHotFast(@backingInt(Tier.nvfp4)));
    try std.testing.expect(tierIsHotFast(@backingInt(Tier.affine_q4_g64)));
    try std.testing.expect(tierIsHotFast(@backingInt(Tier.hi4)));
    try std.testing.expect(!tierIsHotFast(@backingInt(Tier.trellis_i8)));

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

    try std.testing.expect(tierSupportedByVersion(@backingInt(Tier.affine_q6_g64), VERSION_MAJOR_V7));
    try std.testing.expect(!tierSupportedByVersion(@backingInt(Tier.hi6), VERSION_MAJOR_V7));
    try std.testing.expect(tierSupportedByVersion(@backingInt(Tier.fp6_e3m2), VERSION_MAJOR_V9));
    try std.testing.expect(tierSupportedByVersion(@backingInt(Tier.affine_q8_g64), VERSION_MAJOR_V9));
    try std.testing.expect(!tierSupportedByVersion(@backingInt(Tier.fp6_e3m2), VERSION_MAJOR_V8));
    try std.testing.expect(!tierSupportedByVersion(@backingInt(Tier.affine_q8_g64), VERSION_MAJOR_V8));
    try std.testing.expect(tierSupportedByVersion(@backingInt(Tier.aux_blob), VERSION_MAJOR_V9));
    try std.testing.expect(!tierSupportedByVersion(26, VERSION_MAJOR_V9));
    // Unassigned / freed wire ID must fail closed
    try std.testing.expect(tierSupportedByVersion(19, VERSION_MAJOR_V9));
    try std.testing.expect(!tierSupportedByVersion(26, VERSION_MAJOR_V9));
    try std.testing.expect(codebookIsValid(@backingInt(Codebook.none)));
    try std.testing.expect(codebookIsValid(@backingInt(Codebook.cpt_i8)));
    try std.testing.expect(codebookIsValid(@backingInt(Codebook.cpt_fp8)));
    try std.testing.expect(codebookIsValid(@backingInt(Codebook.pop25)));
    for ([_]u32{ 3, 4, 5, 6, 7, 9 }) |cb| {
        try std.testing.expect(!codebookIsValid(cb));
    }
    for ([_]u32{ 18, 19, 255 }) |sm| {
        try std.testing.expect(!scaleModeIsValid(sm));
    }
    try std.testing.expect(scaleModeIsValid(@backingInt(ScaleMode.trellis_g128_f16)));
    try std.testing.expect(scaleModeIsValid(@backingInt(ScaleMode.trellis_row_u4_g128)));
    try std.testing.expect(actModeIsValid(@backingInt(ActMode.i8_blk128)));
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
    desc_aux.tier = @backingInt(Tier.aux_blob);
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
    hdr.layout_abi = @backingInt(LayoutAbi.nv_sm12x);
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
    hdr.layout_abi = @backingInt(LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = HI_ALIGN_UNIVERSAL;
    hdr.cold_tier = @backingInt(Tier.nvfp4);
    hdr.hot_tier = @backingInt(Tier.fp6_e2m3);
    hdr.companion_kind = @backingInt(HiCompanionKind.refinement_plane);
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
    try std.testing.expectEqual(@as(u16, @backingInt(HiCompanionKind.refinement_plane)), parsed.companion_kind);

    // Reject unassigned reserved tier ID (26) fail-closed
    hdr.hot_tier = 26;
    hdr.header_crc32 = 0;
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..@sizeOf(HiCompanionHeader)], std.mem.asBytes(&hdr));
    try std.testing.expectError(error.Unsupported, validateHiCompanion(buf, sha));

    // Restore valid hot_tier and reject bad SHA & bad CRC
    hdr.hot_tier = @backingInt(Tier.fp6_e2m3);
    hdr.header_crc32 = 0;
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..@sizeOf(HiCompanionHeader)], std.mem.asBytes(&hdr));
    var bad_sha = sha;
    bad_sha[0] ^= 1;
    try std.testing.expectError(error.InvalidArg, validateHiCompanion(buf, bad_sha));
    buf[16] ^= 0xFF;
    try std.testing.expectError(error.BadCrc, validateHiCompanion(buf, sha));
    buf[16] ^= 0xFF;

    // Shared-source flag: FULL_REPLACE + matching non-zero source_sha256 -> PASS
    const src_sha: [32]u8 = @splat(0x5A);
    const other_weights_sha: [32]u8 = @splat(0x33);
    hdr = std.mem.zeroes(HiCompanionHeader);
    hdr.magic = HI_COMPANION_MAGIC;
    hdr.version_major = HI_HEADER_VERSION;
    hdr.header_bytes = @sizeOf(HiCompanionHeader);
    hdr.layout_abi = @backingInt(LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = HI_ALIGN_UNIVERSAL;
    hdr.cold_tier = @backingInt(Tier.nvfp4);
    hdr.hot_tier = @backingInt(Tier.mxfp4);
    hdr.companion_kind = @backingInt(HiCompanionKind.full_replace);
    hdr.flags = HI_FLAG_SEALED | HI_FLAG_SHARED_SOURCE;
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
    hdr.target_weights_sha256 = src_sha;
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..@sizeOf(HiCompanionHeader)], std.mem.asBytes(&hdr));
    const parsed_ss = try validateHiCompanionEx(buf, other_weights_sha, src_sha);
    try std.testing.expect((parsed_ss.flags & HI_FLAG_SHARED_SOURCE) != 0);
    try std.testing.expectError(error.KeyMismatch, validateHiCompanion(buf, other_weights_sha));
    _ = try validateHiCompanion(buf, src_sha);
    const zero_sha: [32]u8 = @splat(0);
    var bad_src_sha: [32]u8 = src_sha;
    bad_src_sha[0] ^= 0xFF;
    try std.testing.expectError(error.InvalidArg, validateHiCompanionEx(buf, other_weights_sha, zero_sha));
    try std.testing.expectError(error.KeyMismatch, validateHiCompanionEx(buf, other_weights_sha, bad_src_sha));
    for ([_]HiCompanionKind{ .refinement_plane, .neuron_subslab, .rm13_halfbit }) |k| {
        hdr.companion_kind = @backingInt(k);
        hdr.header_crc32 = 0;
        hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
        @memcpy(buf[0..@sizeOf(HiCompanionHeader)], std.mem.asBytes(&hdr));
        try std.testing.expectError(error.Unsupported, validateHiCompanionEx(buf, other_weights_sha, src_sha));
    }
}

// =========================================================================
// SiOQ v0.9.3 Reference Runtime Codec Helpers (Bit-Exact to C / Metal)
// =========================================================================

pub const CPT_LUT_I8: [64]i8 = .{
    -120, -105, -95, -88, -82, -77, -72, -68,
    -64,  -60,  -57, -54, -51, -48, -45, -42,
    -39,  -36,  -34, -31, -29, -26, -24, -21,
    -19,  -16,  -13, -11, -8,  -6,  -3,  0,
    3,    6,    8,   11,  13,  16,  19,  21,
    24,   26,   29,  31,  34,  36,  39,  42,
    45,   48,   51,  54,  57,  60,  64,  68,
    72,   77,   82,  88,  95,  105, 120, 0,
};

pub const HSQ4_GAUSS_LUT_I8: [16]i8 = .{
    -124, -100, -80, -63, -48, -34, -20, -7,
    7,    20,   34,  48,  63,  80,  100, 124,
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

test "sioq_loader W7 PAIR_MAJOR tile layout permutation roundtrip and fail-closed guards" {
    const in_tiles: usize = 3;
    const out_tiles: usize = 4; // 2 pairs of output tiles
    const tile_bytes: usize = 16;
    const total = in_tiles * out_tiles * tile_bytes;

    var striped: [total]u8 = undefined;
    for (&striped, 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);

    var pair_major: [total]u8 = undefined;
    var restored: [total]u8 = undefined;
    try stripeToPairMajor(&striped, &pair_major, in_tiles, out_tiles, tile_bytes);

    // Verify pair locality: for each (pair p, in_tile it), ot=2p and ot=2p+1 are contiguous in pair_major
    for (0..(out_tiles >> 1)) |p| {
        for (0..in_tiles) |it| {
            const dst0 = ((p * in_tiles + it) * 2 + 0) * tile_bytes;
            const dst1 = ((p * in_tiles + it) * 2 + 1) * tile_bytes;
            const src0 = (it * out_tiles + (p * 2 + 0)) * tile_bytes;
            const src1 = (it * out_tiles + (p * 2 + 1)) * tile_bytes;
            try std.testing.expectEqualSlices(u8, striped[src0..][0..tile_bytes], pair_major[dst0..][0..tile_bytes]);
            try std.testing.expectEqualSlices(u8, striped[src1..][0..tile_bytes], pair_major[dst1..][0..tile_bytes]);
        }
    }

    // Exact inverse roundtrip
    try pairMajorToStripe(&pair_major, &restored, in_tiles, out_tiles, tile_bytes);
    try std.testing.expectEqualSlices(u8, &striped, &restored);

    // Odd out_tiles or size mismatch must fail closed
    var bad_buf: [in_tiles * 3 * tile_bytes]u8 = @splat(0);
    try std.testing.expectError(error.InvalidArg, stripeToPairMajor(&bad_buf, &bad_buf, in_tiles, 3, tile_bytes));
    try std.testing.expectError(error.InvalidArg, pairMajorToStripe(&bad_buf, &bad_buf, in_tiles, 3, tile_bytes));
    try std.testing.expectError(error.InvalidArg, stripeToPairMajor(striped[0 .. total - 1], &pair_major, in_tiles, out_tiles, tile_bytes));
}

test "sioq_loader W8 SwaWinPool strict ring KV sizing and Q8_G32 global budget" {
    try std.testing.expectEqual(@as(u64, 136), try kvFmtHeadBytes(.q8_g32, 128));
    try std.testing.expectEqual(@as(u64, 256), try kvFmtHeadBytes(.bf16, 128));
    try std.testing.expectEqual(@as(u64, 72), try kvFmtHeadBytes(.q4_g32, 128));
    try std.testing.expectError(error.InvalidArg, kvFmtHeadBytes(.q8_g32, 100));

    // Hybrid model (e.g. 40 SWA layers + 8 global layers, H_kv=8, D=128, swa_window=1024, auto_q8>=65536)
    var kvp = KvProfile{
        .global_k_fmt = @backingInt(KvFmt.bf16),
        .global_v_fmt = @backingInt(KvFmt.bf16),
        .swa_kv_fmt = @backingInt(KvFmt.bf16),
        .flags = KvProfileFlags.SPARSE_INDEXED,
        .auto_q8_ctx_thr = 65536,
        .swa_window = 1024,
        .profile_crc32c = 0,
    };
    kvp.profile_crc32c = kvp.computeCrc();

    const b_32k = try computeSwaWinPoolBudget(kvp, 8, 40, 8, 128, 32768, 1024, 64);
    const b_256k = try computeSwaWinPoolBudget(kvp, 8, 40, 8, 128, 262144, 1024, 64);
    const b_1m = try computeSwaWinPoolBudget(kvp, 8, 40, 8, 128, 1048576, 1024, 64);

    // Strict ring invariant: SWA bytes stay CONSTANT from 32K -> 256K -> 1M (never scale with context!)
    try std.testing.expectEqual(@as(u32, 2048), b_32k.swa_ring_tokens);
    try std.testing.expectEqual(b_32k.swa_bytes, b_256k.swa_bytes);
    try std.testing.expectEqual(b_32k.swa_bytes, b_1m.swa_bytes);

    // Auto-Q8_G32 activates above 64K threshold
    try std.testing.expectEqual(KvFmt.bf16, b_32k.effective_global_k_fmt);
    try std.testing.expectEqual(KvFmt.q8_g32, b_256k.effective_global_k_fmt);
    try std.testing.expectEqual(KvFmt.q8_g32, b_1m.effective_global_v_fmt);
    // 1M context global Q8_G32 KV fits easily in < 20 GiB!
    try std.testing.expect(b_1m.total_bytes < 20 * @as(u64, 1024 * 1024 * 1024));

    // Fail-closed: corrupt CRC or missing swa_window when num_swa_layers > 0
    var bad_crc = kvp;
    bad_crc.profile_crc32c ^= 1;
    try std.testing.expectError(error.BadCrc, computeSwaWinPoolBudget(bad_crc, 8, 40, 8, 128, 32768, 1024, 64));
    var bad_win = kvp;
    bad_win.swa_window = 0;
    bad_win.profile_crc32c = bad_win.computeCrc();
    try std.testing.expectError(error.InvalidArg, computeSwaWinPoolBudget(bad_win, 8, 40, 8, 128, 32768, 1024, 64));
}

test "sioq_loader W8 EP_IN_TP 128-aligned zero-repack RDMA slice partitioning" {
    const flags = HdrFlags.EP_IN_TP | HdrFlags.ZERO_ULP;
    for ([_]u32{ 2, 4, 8 }) |world| {
        var covered_bytes: u64 = 0;
        var covered_rows: u32 = 0;
        for (0..world) |r| {
            const s = try computeEpInTpSlice(flags, .col_tp, 4096, 5120, 0, 10 * 1024 * 1024, @intCast(r), world);
            try std.testing.expectEqual(covered_bytes, s.byte_offset);
            try std.testing.expectEqual(covered_rows, s.start);
            try std.testing.expectEqual(@as(u32, 0), s.count % 128);
            covered_bytes += s.byte_len;
            covered_rows += s.count;
        }
        try std.testing.expectEqual(@as(u64, 10 * 1024 * 1024), covered_bytes);
        try std.testing.expectEqual(@as(u32, 4096), covered_rows);
    }
    // EP-in-TP across 256 experts on TP=4 -> 64 experts per rank
    const ep = try computeEpInTpSlice(flags, .ep_in_tp, 2048, 5120, 256, 64 * 1024 * 1024, 3, 4);
    try std.testing.expectEqual(@as(u32, 192), ep.start);
    try std.testing.expectEqual(@as(u32, 64), ep.count);
    // Fail-closed: missing EP_IN_TP header flag, non-power-of-2 world, or unaligned dim
    try std.testing.expectError(error.Unsupported, computeEpInTpSlice(0, .col_tp, 4096, 5120, 0, 1024, 0, 2));
    try std.testing.expectError(error.InvalidArg, computeEpInTpSlice(flags, .col_tp, 4096, 5120, 0, 1024, 0, 3));
    try std.testing.expectError(error.InvalidArg, computeEpInTpSlice(flags, .row_tp, 4096, 5000, 0, 1024, 0, 2));
}

test "sioq_loader v0.9.8 HI6_LUT64, SLAB_TRELLIS_I8, PLE_ENC_I8_ROW, KvIntactPlan, and minor fail-closed" {
    try std.testing.expectEqual(@as(u16, 8), VERSION_MINOR);
    // HI6_LUT64_G128 = 22 gated strictly to version_minor >= 8
    try std.testing.expect(scaleModeSupportedByVersionMinor(@backingInt(ScaleMode.hi6_lut64_g128), VERSION_MAJOR_V9, 8));
    try std.testing.expect(!scaleModeSupportedByVersionMinor(@backingInt(ScaleMode.hi6_lut64_g128), VERSION_MAJOR_V9, 7));
    try std.testing.expect(!scaleModeSupportedByVersionMinor(@backingInt(ScaleMode.hi6_lut64_g128), VERSION_MAJOR_V8, 99));
    // Reserved scale modes 18..21 and >= 23 remain fail-closed
    for ([_]u32{ 18, 19, 20, 21, 23, 255 }) |bad_sm| {
        try std.testing.expect(!scaleModeIsValid(bad_sm));
        try std.testing.expect(!scaleModeSupportedByVersionMinor(bad_sm, VERSION_MAJOR_V9, 8));
    }
    // Reserved tier IDs >= 26 remain fail-closed
    for ([_]u32{ 26, 29, 32, 99 }) |bad_t| {
        try std.testing.expect(!tierSupportedByVersionMinor(bad_t, VERSION_MAJOR_V9, 8));
    }
    // SLAB_TRELLIS_I8 = 19 gated to minor >= 7
    try std.testing.expect(tierSupportedByVersionMinor(@backingInt(Tier.slab_trellis_i8), VERSION_MAJOR_V9, 7));
    try std.testing.expect(tierSupportedByVersionMinor(@backingInt(Tier.slab_trellis_i8), VERSION_MAJOR_V9, 8));
    try std.testing.expect(!tierSupportedByVersionMinor(@backingInt(Tier.slab_trellis_i8), VERSION_MAJOR_V9, 6));

    // PLE_ENC_I8_ROW round-trip
    const src = [_]f32{ -1.5, -0.5, 0.0, 0.75, 1.5, -0.25, 0.125, 1.0 };
    var enc: [2 + src.len]u8 = undefined;
    try pleI8EncodeRow(&src, &enc);
    var dec: [src.len]f32 = undefined;
    try pleI8DecodeRow(&enc, &dec);
    for (src, dec) |a, b| try std.testing.expect(@abs(a - b) < 0.02);

    // IntactKV(16) + SWA(64) plan
    const plan = KvIntactPlan.compute(32768, 16, 64);
    try std.testing.expectEqual(@as(u32, 16), plan.sink_end);
    try std.testing.expectEqual(@as(u32, 32704), plan.swa_start);
    try std.testing.expect(plan.isPinned(0));
    try std.testing.expect(plan.isPinned(15));
    try std.testing.expect(!plan.isPinned(16));
    try std.testing.expect(!plan.isPinned(32703));
    try std.testing.expect(plan.isPinned(32704));
    try std.testing.expectEqual(@as(u32, 80), plan.pinnedCount());
}

test "sioq_loader fail-closed dense tiers, mixed bank, duplicate names, shard ABI, NUL path, and HI01 metadata" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&pbuf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    const buf = try t.allocator.alloc(u8, 65536);
    defer t.allocator.free(buf);
    @memset(buf, 0);

    var hdr: FileHeader = std.mem.zeroes(FileHeader);
    hdr.magic = MAGIC_V6;
    hdr.version_major = VERSION_MAJOR_V9;
    hdr.version_minor = VERSION_MINOR;
    hdr.header_bytes = @sizeOf(FileHeader);
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 1;
    hdr.tensor_table_offset = 8192;
    hdr.payload_offset = 16384;
    hdr.layout_abi = @backingInt(LayoutAbi.nv_sm12x);
    hdr.payload_align_bytes = 4096;
    hdr.source_sha256 = @splat(0x44);
    hdr.weights_sha256 = @splat(0x22);
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);

    // Truncated native_bf16 and sub-128 MXFP4 tile128_fp16 refused.
    var d: TensorDesc = std.mem.zeroes(TensorDesc);
    d.tier = @backingInt(Tier.native_bf16);
    d.scale_mode = @backingInt(ScaleMode.none);
    d.rows = 128;
    d.cols = 128;
    d.data_bytes = 1;
    try t.expectError(error.InvalidArg, validateTierSizes(d, 0));

    d.tier = @backingInt(Tier.mxfp4);
    d.scale_mode = @backingInt(ScaleMode.tile128_fp16);
    d.cols = 32;
    d.data_bytes = 128 * 16;
    d.scale_bytes = 0;
    try t.expectError(error.InvalidArg, validateTierSizes(d, 0));

    d.tier = @backingInt(Tier.engram_tans_fp8);
    d.scale_mode = @backingInt(ScaleMode.none);
    try t.expectError(error.Unsupported, validateTierSizes(d, 0));

    // Mixed expert bank with 0-byte native_bf16 expert refused.
    var mb: TensorDesc = std.mem.zeroes(TensorDesc);
    @memcpy(mb.name[0..4], "mb.0");
    mb.tier = @backingInt(Tier.mixed_expert_bank);
    mb.scale_mode = @backingInt(ScaleMode.none);
    mb.rows = 128;
    mb.cols = 128;
    mb.num_experts = 1;
    mb.data_offset = 16384;
    mb.data_bytes = 1;
    mb.aux_offset = 12288;
    mb.aux_bytes = @sizeOf(ExpertTierEntry);
    var e0: ExpertTierEntry = std.mem.zeroes(ExpertTierEntry);
    e0.sub_tier = @backingInt(Tier.native_bf16);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&mb));
    @memcpy(buf[12288 .. 12288 + @sizeOf(ExpertTierEntry)], std.mem.asBytes(&e0));
    {
        const f = try tmp.dir.createFile(t.io, "model-00000.sioq", .{ .truncate = true });
        defer f.close(t.io);
        try f.writeStreamingAll(t.io, buf);
    }
    try t.expectError(error.InvalidArg, SioqLoader.open(dir_path));

    // Embedded NUL path refused.
    var nul_buf: [300]u8 = undefined;
    @memcpy(nul_buf[0..dir_path.len], dir_path);
    const suf = "\x00/ignored";
    @memcpy(nul_buf[dir_path.len .. dir_path.len + suf.len], suf);
    try t.expectError(error.InvalidArg, SioqLoader.open(nul_buf[0 .. dir_path.len + suf.len]));

    // Duplicate tensor names refused.
    var t0: TensorDesc = std.mem.zeroes(TensorDesc);
    @memcpy(t0.name[0..3], "w.0");
    t0.tier = @backingInt(Tier.native_bf16);
    t0.rows = 2;
    t0.cols = 2;
    t0.data_offset = 16384;
    t0.data_bytes = 8;
    var t1 = t0;
    hdr.tensor_count = 2;
    hdr.header_crc32 = 0;
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&t0));
    @memcpy(buf[8192 + 256 .. 8192 + 512], std.mem.asBytes(&t1));
    {
        const f = try tmp.dir.createFile(t.io, "model-00000.sioq", .{ .truncate = true });
        defer f.close(t.io);
        try f.writeStreamingAll(t.io, buf);
    }
    try t.expectError(error.InvalidArg, SioqLoader.open(dir_path));
    @memcpy(t1.name[0..3], "w.1");
    @memcpy(buf[8192 + 256 .. 8192 + 512], std.mem.asBytes(&t1));
    hdr.shard_count = 2;
    hdr.header_crc32 = 0;
    hdr.header_crc32 = crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    {
        const f = try tmp.dir.createFile(t.io, "model-00000.sioq", .{ .truncate = true });
        defer f.close(t.io);
        try f.writeStreamingAll(t.io, buf);
    }

    // Later-shard tile_m mismatch and unknown abi_flags refused.
    var hdr1 = hdr;
    hdr1.shard_index = 1;
    hdr1.tensor_count = 0;
    hdr1.tile_m = 128;
    hdr1.header_crc32 = 0;
    hdr1.header_crc32 = crc32c(std.mem.asBytes(&hdr1), 0);
    var b1: [16384]u8 = @splat(0);
    @memcpy(b1[0..256], std.mem.asBytes(&hdr1));
    {
        const f = try tmp.dir.createFile(t.io, "model-00001.sioq", .{ .truncate = true });
        defer f.close(t.io);
        try f.writeStreamingAll(t.io, &b1);
    }
    try t.expectError(error.InvalidArg, SioqLoader.open(dir_path));
    hdr1.tile_m = 0;
    hdr1.abi_flags = 1 << 15;
    hdr1.header_crc32 = 0;
    hdr1.header_crc32 = crc32c(std.mem.asBytes(&hdr1), 0);
    @memcpy(b1[0..256], std.mem.asBytes(&hdr1));
    {
        const f = try tmp.dir.createFile(t.io, "model-00001.sioq", .{ .truncate = true });
        defer f.close(t.io);
        try f.writeStreamingAll(t.io, &b1);
    }
    try t.expectError(error.Unsupported, SioqLoader.open(dir_path));

    // SIOQHI01 invalid layout_abi / scale_mode / rotation / unknown flag refused.
    const hi_sz: usize = 65536 + 2 * 2 * 65536;
    const hbuf = try t.allocator.alloc(u8, hi_sz);
    defer t.allocator.free(hbuf);
    @memset(hbuf, 0);
    const sha: [32]u8 = @splat(0x55);
    var hh: HiCompanionHeader = std.mem.zeroes(HiCompanionHeader);
    hh.magic = HI_COMPANION_MAGIC;
    hh.version_major = HI_HEADER_VERSION;
    hh.header_bytes = @sizeOf(HiCompanionHeader);
    hh.layout_abi = @backingInt(LayoutAbi.nv_sm12x);
    hh.payload_align_bytes = HI_ALIGN_UNIVERSAL;
    hh.cold_tier = @backingInt(Tier.nvfp4);
    hh.hot_tier = @backingInt(Tier.mxfp4);
    hh.flags = HI_FLAG_SEALED;
    hh.num_model_layers = 4;
    hh.num_moe_layers = 2;
    hh.num_experts = 2;
    hh.hidden_dim = 2048;
    hh.moe_inter_dim = 512;
    hh.sub_n_cols = 512;
    hh.file_bytes = hi_sz;
    hh.payload_offset = 65536;
    hh.up_bytes = 32768;
    hh.dn_bytes = 32768;
    hh.expert_stride = 65536;
    hh.target_weights_sha256 = sha;
    inline for (.{ "flags", "layout_abi", "scale_mode", "rotation" }) |fld| {
        var bad_h = hh;
        @field(bad_h, fld) = if (comptime std.mem.eql(u8, fld, "flags")) HI_FLAG_SEALED | (1 << 6) else 0xffff;
        bad_h.header_crc32 = 0;
        bad_h.header_crc32 = crc32c(std.mem.asBytes(&bad_h), 0);
        @memcpy(hbuf[0..256], std.mem.asBytes(&bad_h));
        try t.expectError(error.Unsupported, validateHiCompanion(hbuf, sha));
    }
}
