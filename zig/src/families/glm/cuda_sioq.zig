//! Pure-`.sioq` (`SIOQ0001 v0.9.8`) CUDA loader and dispatcher for GLM-5.3-Flash (`sm_121a`, `layout_abi = 3`):
//!   - `NVFP4` (`tier=5, scale_mode=9, act_mode=1 [BF16]`): per-expert FP32 `weight_scale_2` (`ws2` in `aux` or `scales` prefix),
//!     TP=2 row/col sliced and packed directly into GLM's native grouped `cuda.experts.Nvfp4Experts` via `cuda_load_pack`.
//!     Optional `TF_SIOQ_RESET_NVFP4=1` enables canonical ReSET small-M CUDA-core `nvfp4r` decode helper.
//!   - `HI6_LUT64` (`tier=23, scale_mode=22, act_mode=3 [I8_BLK128]`): sensitive attention (`q_proj`, `q_a_proj`, `q_b_proj`,
//!     `o_proj`) and `lm_head`, supporting `ROT_NONE=0`, `ROT_H128=1`, and `ROT_HWIDE=2` (`rot_width <= 4096`).
//!   - Uniform `HI6` (`tier=23, scale_mode=12/11`): bulk dense (`k_proj`, `v_proj`, `f_a/b`, `g_a/b`, `b_proj`,
//!     `kv_a_proj_with_mqa`, `shared_experts.*`, dense `L00..02 mlp.*`, `indexer.{wk,wq_b}`).
//!   - Lossless `NATIVE_BF16` (`tier=0`) & `NATIVE_FP32` (`tier=2`): `embed_tokens`, `kv_b_proj`, norms, routers,
//!     `hc_*`, `conv1d`, `A_log`, `dt_bias`, `indexer.k_norm`, `indexer.weights_proj`, MTP non-MoE.
//!
//! For TP=2 column splits of `ROT_HWIDE` matrices whose cut straddles a `rot_width` block (e.g. `dense.down_proj`
//! `K=12288, rw=4096, split=6144`), each rank pads its active slice to `[blk_lo, blk_hi)` with zeros and runs
//! exact normalized FWHT over the aligned block(s); summing the two ranks' FP32 partials recovers the exact full-K result.

const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const shard = @import("cuda_shard.zig");
const weights = @import("cuda_weights.zig");
const kda_block = @import("cuda_kda_block.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const sparse = @import("cuda_sparse.zig");
const mlp = @import("cuda_mlp.zig");
const moe = @import("cuda_moe.zig");
const projection = @import("cuda_proj.zig");
const glue = @import("cuda_glue.zig");
const formats = @import("cuda_formats.zig");
const packing = @import("cuda_load_pack.zig");
const sioq_fmt = core.sioq_loader;

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";
const toBf16 = core.bf16_round.bits;

pub const shard0_filename = "model-00000.sioq";
pub const header_size: usize = 256;
pub const desc_size: usize = 256;
pub const chunk_bytes: usize = 64 * 1024 * 1024;
pub const abi_nv_sm12x: u32 = 3; // SIOQ_ABI_NV_SM12X

pub const rot_none: u32 = 0;
pub const rot_h128: u32 = 1;
pub const rot_hwide: u32 = 2;

comptime {
    if (@sizeOf(sioq_fmt.FileHeader) != header_size) @compileError("sioq FileHeader size mismatch");
    if (@sizeOf(sioq_fmt.TensorDesc) != desc_size) @compileError("sioq TensorDesc size mismatch");
}

/// A quantized `HI6` (`HI6_LUT64` or uniform `HI6`) dense/head matrix (or TP slice) resident on device.
pub const Weight = struct {
    codes: u64,
    scales: u64,
    sign_ptr: u64,
    n: u32,
    k: u32, // effective padded width (`blk_hi - blk_lo`) passed to HI6 GEMM
    use_lut64: bool,
    per_row_act: bool,
    rot_mode: u32,
    rot_width: u32, // 0 for ROT_NONE, 128 for ROT_H128, 128..4096 for ROT_HWIDE
    blk_lo: u32 = 0, // start col in full original K space (multiple of eff rot_width)
    valid_lo: u32 = 0, // start col owned by this rank
    valid_hi: u32 = 0, // end col owned by this rank
};

/// Exact match to `sioq_gen_signs` (`sioq/src/core/sioq_math.c`):
/// 1 SplitMix64 word per 64 signs, bit 1 -> +1.0f, bit 0 -> -1.0f.
pub fn fillSplitMixSignsF32(seed: u64, out: []f32) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var x: u64 = st;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1.0 else -1.0;
    }
}

pub fn rotWideWidth(cols: u32) u32 {
    var w: u32 = 4096;
    while (w > 128 and (w > cols or (cols % w) != 0)) : (w >>= 1) {}
    return w;
}

pub fn effectiveRotWidth(rot_mode: u32, full_k: u32) u32 {
    return switch (rot_mode) {
        rot_none => 0,
        rot_h128 => 128,
        rot_hwide => rotWideWidth(full_k),
        else => 0,
    };
}

/// Computes the block-aligned column window `[blk_lo, blk_hi)` covering `[lo, hi)` for exact TP linearity.
pub const ColPlan = struct {
    blk_lo: u32,
    blk_hi: u32,
    valid_lo: u32,
    valid_hi: u32,
    rot_width: u32,

    pub fn effK(p: ColPlan) u32 {
        return p.blk_hi - p.blk_lo;
    }

    pub fn isContiguous(p: ColPlan) bool {
        return p.valid_lo == p.blk_lo and p.valid_hi == p.blk_hi;
    }
};

pub fn planColSlice(lo: usize, hi: usize, full_k: usize, rot_mode: u32) !ColPlan {
    if (lo >= hi or hi > full_k or (full_k & 127) != 0) return error.InvalidSioqShape;
    const fk: u32 = @intCast(full_k);
    const l: u32 = @intCast(lo);
    const h: u32 = @intCast(hi);
    if (rot_mode == rot_none) {
        if ((l & 127) != 0 or (h & 127) != 0) return error.UnalignedSioqSlice;
        return .{ .blk_lo = l, .blk_hi = h, .valid_lo = l, .valid_hi = h, .rot_width = 0 };
    }
    if (rot_mode == rot_h128) {
        if ((l & 127) != 0 or (h & 127) != 0) return error.UnalignedSioqSlice;
        return .{ .blk_lo = l, .blk_hi = h, .valid_lo = l, .valid_hi = h, .rot_width = 128 };
    }
    if (rot_mode != rot_hwide) return error.InvalidSioqRotation;
    const rw = rotWideWidth(fk);
    const blk_lo = (l / rw) * rw;
    const blk_hi = ((h + rw - 1) / rw) * rw;
    if (blk_hi > fk) return error.InvalidSioqShape;
    return .{ .blk_lo = blk_lo, .blk_hi = blk_hi, .valid_lo = l, .valid_hi = h, .rot_width = rw };
}

fn readU16(buf: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}

fn readU32(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}

fn readU64(buf: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, buf[off..][0..8], .little);
}

fn readScalarF32LeAllowZero(bytes: []const u8, off: usize) !f32 {
    if (off + 4 > bytes.len) return error.BadSioqRange;
    const v: f32 = @bitCast(std.mem.readInt(u32, bytes[off..][0..4], .little));
    if (!std.math.isFinite(v) or v < 0) return error.NonFiniteScale;
    return v;
}

fn fp16BufFinite(buf: []const u8) bool {
    if ((buf.len & 1) != 0) return false;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
        if ((h & 0x7C00) == 0x7C00) return false;
    }
    return true;
}

pub const HeaderInfo = struct {
    ver_major: u16,
    ver_minor: u16,
    profile: u32,
    shard_index: u32,
    shard_count: u32,
    tensor_count: u32,
    table_off: u64,
    payload_off: u64,
    payload_bytes: u64,
    flags: u32,
    weights_sha256: [32]u8,
    layout_abi: u32,
    eff_align: u32,
    file_size: u64,
};

pub fn shardPath(buf: []u8, dir: []const u8, idx: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/model-{d:0>5}.sioq", .{ dir, idx });
}

pub fn readAndValidateHeader(io: std.Io, path: []const u8, expect_idx: u32) !HeaderInfo {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const fsize = try f.length(io);
    if (fsize < header_size) return error.BadSioqHeader;
    var hdr: [header_size]u8 = undefined;
    if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return error.BadSioqHeader;

    if (readU64(&hdr, 0) != sioq_fmt.MAGIC_V9) return error.BadSioqHeader;
    const ver_major = readU16(&hdr, 8);
    const ver_minor = readU16(&hdr, 10);
    if (ver_major != 9 or ver_minor < 8) return error.UnsupportedSioqVersion;
    if (readU32(&hdr, 12) != header_size) return error.BadSioqHeader;

    var copy = hdr;
    @memset(copy[68..72], 0);
    if (Crc32c.hash(&copy) != readU32(&hdr, 68)) return error.BadSioqHeader;

    const shard_index = readU32(&hdr, 20);
    const shard_count = readU32(&hdr, 24);
    const tensor_count = readU32(&hdr, 28);
    const table_off = readU64(&hdr, 40);
    const payload_off = readU64(&hdr, 48);
    const payload_bytes = readU64(&hdr, 56);
    if (shard_index != expect_idx or shard_count == 0 or shard_count > sioq_fmt.MAX_SHARDS) return error.BadSioqHeader;
    if (expect_idx == 0 and tensor_count == 0) return error.BadSioqHeader;
    if (tensor_count > 0 and table_off < header_size) return error.BadSioqHeader;
    if (table_off > fsize or payload_off > fsize or payload_bytes > fsize - payload_off) return error.BadSioqHeader;

    var weights_sha256: [32]u8 = undefined;
    @memcpy(&weights_sha256, hdr[104..136]);

    return .{
        .ver_major = ver_major,
        .ver_minor = ver_minor,
        .profile = readU32(&hdr, 16),
        .shard_index = shard_index,
        .shard_count = shard_count,
        .tensor_count = tensor_count,
        .table_off = table_off,
        .payload_off = payload_off,
        .payload_bytes = payload_bytes,
        .flags = readU32(&hdr, 64),
        .weights_sha256 = weights_sha256,
        .layout_abi = readU32(&hdr, 168),
        .eff_align = readU32(&hdr, 172),
        .file_size = fsize,
    };
}

/// Fast detection for pure-`SIOQ0001 v0.9.8+` directories (`model-00000.sioq`, no safetensors required).
pub fn hasPureSioq(io: std.Io, dir: []const u8) bool {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const p0 = shardPath(&pbuf, dir, 0) catch return false;
    _ = readAndValidateHeader(io, p0, 0) catch return false;
    return true;
}

/// TP checkpoint identity computed directly from shard-0's 256B `SIOQ0001` header (indexless packs).
pub fn checkpointIdentity(io: std.Io, dir: []const u8) ![32]u8 {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const p0 = try shardPath(&pbuf, dir, 0);
    const h = try readAndValidateHeader(io, p0, 0);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update("GLM-SIOQ-V098-ID");
    hash.update(&h.weights_sha256);
    hash.update(std.mem.asBytes(&h.ver_major));
    hash.update(std.mem.asBytes(&h.ver_minor));
    hash.update(std.mem.asBytes(&h.layout_abi));
    hash.update(std.mem.asBytes(&h.eff_align));
    hash.update(std.mem.asBytes(&h.shard_count));
    hash.update(std.mem.asBytes(&h.tensor_count));
    return hash.finalResult();
}

pub const Desc = struct {
    name: []const u8,
    shard_idx: u32,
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
    data_off: u64,
    data_bytes: u64,
    scale_off: u64,
    scale_bytes: u64,
    aux_off: u64,
    aux_bytes: u64,
    rot_seed_left: u64,
    rot_seed_right: u64,
    payload_crc32: u32,
    tensor_flags: u8,

    pub fn isNativeBf16(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.native_bf16);
    }

    pub fn isNativeFp32(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.native_fp32);
    }

    pub fn isNative(self: Desc) bool {
        return self.isNativeBf16() or self.isNativeFp32() or self.tier == @backingInt(sioq_fmt.Tier.native_fp16);
    }

    pub fn isHi6Lut64(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.hi6) and
            self.scale_mode == @backingInt(sioq_fmt.ScaleMode.hi6_lut64_g128);
    }

    pub fn isHi6Unif(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.hi6) and
            (self.scale_mode == @backingInt(sioq_fmt.ScaleMode.hi_g128_f16) or
                self.scale_mode == @backingInt(sioq_fmt.ScaleMode.hi_row_f16));
    }

    pub fn isNvfp4(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.nvfp4) and
            self.scale_mode == @backingInt(sioq_fmt.ScaleMode.g16_e4m3_tensor);
    }

    pub fn usesRotation(self: Desc) bool {
        return self.rotation == rot_h128 or self.rotation == rot_hwide;
    }
};

pub fn parseDesc(raw: []const u8) !Desc {
    if (raw.len < desc_size) return error.BadSioqDesc;
    const raw_name = raw[0..128];
    const name = raw_name[0 .. std.mem.indexOfScalar(u8, raw_name, 0) orelse 128];
    return .{
        .name = name,
        .shard_idx = readU32(raw, 128),
        .tier = readU32(raw, 132),
        .act_mode = readU32(raw, 136),
        .rotation = readU32(raw, 140),
        .scale_mode = readU32(raw, 144),
        .codebook = readU32(raw, 148),
        .rate_q4 = readU16(raw, 152),
        .state_bits = readU16(raw, 154),
        .rows = readU32(raw, 156),
        .cols = readU32(raw, 160),
        .num_experts = readU32(raw, 164),
        .split_k_groups = readU32(raw, 168),
        .data_off = readU64(raw, 172),
        .data_bytes = readU64(raw, 180),
        .scale_off = readU64(raw, 188),
        .scale_bytes = readU64(raw, 196),
        .aux_off = readU64(raw, 204),
        .aux_bytes = readU64(raw, 212),
        .rot_seed_left = readU64(raw, 220),
        .rot_seed_right = readU64(raw, 228),
        .payload_crc32 = readU32(raw, 236),
        .tensor_flags = raw[240],
    };
}

pub fn validateDescBounds(d: Desc, shard_len: u64) !void {
    if (d.data_off > shard_len or d.data_bytes > shard_len - d.data_off) return error.BadSioqRange;
    if (d.scale_bytes > 0 and (d.scale_off > shard_len or d.scale_bytes > shard_len - d.scale_off)) return error.BadSioqRange;
    if (d.aux_bytes > 0 and (d.aux_off > shard_len or d.aux_bytes > shard_len - d.aux_off)) return error.BadSioqRange;
    if (d.data_bytes > 0 and (d.data_off & 15) != 0) return error.BadSioqAlign;
}

pub fn validateHi6(d: Desc, scales: []const u8) !void {
    if (d.rows == 0 or d.cols == 0 or (d.cols & 127) != 0) return error.InvalidSioqShape;
    if (d.rotation != rot_none and d.rotation != rot_h128 and d.rotation != rot_hwide) return error.InvalidSioqRotation;
    if (d.act_mode != @backingInt(sioq_fmt.ActMode.i8_blk128) and d.act_mode != @backingInt(sioq_fmt.ActMode.i8_rot)) {
        return error.InvalidActMode;
    }
    const need_data: u64 = @as(u64, d.rows) * @as(u64, d.cols >> 2) * 3;
    if (d.data_bytes != need_data) return error.BadSioqRange;
    if (d.isHi6Lut64()) {
        const need_scale: u64 = 64 + @as(u64, d.rows) * @as(u64, d.cols >> 7) * 2;
        if (scales.len != need_scale or d.aux_bytes != 0) return error.BadSioqRange;
        for (scales[0..64]) |b| {
            if (b == 0x80) return error.InvalidLut;
        }
        if (!fp16BufFinite(scales[64..])) return error.NonFiniteScale;
        return;
    }
    if (d.isHi6Unif()) {
        const need_scale: u64 = if (d.scale_mode == @backingInt(sioq_fmt.ScaleMode.hi_row_f16))
            @as(u64, d.rows) * 2
        else
            @as(u64, d.rows) * @as(u64, d.cols >> 7) * 2;
        if (scales.len != need_scale or !fp16BufFinite(scales)) return error.NonFiniteScale;
        return;
    }
    return error.UnsupportedSioqTier;
}

/// Resolves NVFP4 `(ws2_f32_bytes, e4m3_bytes)` supporting both `aux`-separated and `scales`-prefixed layouts.
pub fn splitNvfp4Scales(e_count: usize, scales: []const u8, aux: []const u8) !struct { ws2: []const u8, e4m3: []const u8 } {
    const need_ws2 = e_count * 4;
    if (aux.len >= need_ws2) return .{ .ws2 = aux, .e4m3 = scales };
    if (scales.len < need_ws2) return error.BadSioqRange;
    return .{ .ws2 = scales[0..need_ws2], .e4m3 = scales[need_ws2..] };
}

pub const PayloadSlices = struct { data: []const u8, scales: []const u8, aux: []const u8 };

pub const ShardMap = struct {
    bytes: [*]align(std.heap.page_size_min) const u8,
    size: usize,

    pub fn slice(self: ShardMap) []const u8 {
        return self.bytes[0..self.size];
    }

    pub fn deinit(self: *ShardMap) void {
        if (self.size > 0) std.posix.munmap(self.bytes[0..self.size]);
        self.* = .{ .bytes = undefined, .size = 0 };
    }
};

pub const Store = struct {
    a: std.mem.Allocator,
    header_info: HeaderInfo,
    maps: [sioq_fmt.MAX_SHARDS]?ShardMap = @splat(null),
    by_name: std.StringHashMapUnmanaged(Desc) = .empty,
    shard_count: u32,
    total_bytes: u64 = 0,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Store {
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const p0 = try shardPath(&pbuf, dir, 0);
        const h0 = try readAndValidateHeader(io, p0, 0);
        if (h0.layout_abi != abi_nv_sm12x) return error.SioqAbiMismatch;
        if (h0.eff_align != 4096 and h0.eff_align != 16384) return error.BadSioqAlign;

        var self: Store = .{
            .a = a,
            .header_info = h0,
            .shard_count = h0.shard_count,
        };
        errdefer self.close();

        for (0..h0.shard_count) |si| {
            const sp = try shardPath(&pbuf, dir, @intCast(si));
            const hi = if (si == 0) h0 else try readAndValidateHeader(io, sp, @intCast(si));
            if (hi.layout_abi != h0.layout_abi) return error.SioqAbiMismatch;
            const f = try std.Io.Dir.cwd().openFile(io, sp, .{});
            defer f.close(io);
            const sz: usize = @intCast(hi.file_size);
            const ptr = try std.posix.mmap(null, sz, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
            self.maps[si] = .{ .bytes = ptr.ptr, .size = sz };
            self.total_bytes += hi.file_size;
        }

        const raw0 = self.maps[0].?.slice();
        const tbl_bytes = @as(usize, h0.tensor_count) * desc_size;
        if (h0.table_off + tbl_bytes > raw0.len) return error.BadSioqHeader;
        for (0..h0.tensor_count) |i| {
            const d = try parseDesc(raw0[@intCast(h0.table_off + i * desc_size)..][0..desc_size]);
            if (d.shard_idx >= h0.shard_count) return error.BadSioqDesc;
            const sm = self.maps[d.shard_idx].?.slice();
            try validateDescBounds(d, sm.len);
            try self.by_name.put(a, d.name, d);
        }
        return self;
    }

    pub fn close(self: *Store) void {
        self.by_name.deinit(self.a);
        for (&self.maps) |*m| if (m.*) |*sm| {
            sm.deinit();
            m.* = null;
        };
        self.* = undefined;
    }

    pub fn get(self: *const Store, name: []const u8) ?Desc {
        return self.by_name.get(name);
    }

    pub fn has(self: *const Store, name: []const u8) bool {
        return self.by_name.contains(name);
    }

    pub fn slices(self: *const Store, d: Desc) !PayloadSlices {
        const raw = self.maps[d.shard_idx].?.slice();
        try validateDescBounds(d, raw.len);
        return .{
            .data = raw[@intCast(d.data_off)..][0..@intCast(d.data_bytes)],
            .scales = if (d.scale_bytes > 0) raw[@intCast(d.scale_off)..][0..@intCast(d.scale_bytes)] else &.{},
            .aux = if (d.aux_bytes > 0) raw[@intCast(d.aux_off)..][0..@intCast(d.aux_bytes)] else &.{},
        };
    }
};

/// Slices an HI6 matrix's codes and scales (either row-slice `[r0, r1)` over full `K`, or col-slice `[blk_lo, blk_hi)` over all `N` rows).
pub fn sliceHi6Host(
    a: std.mem.Allocator,
    d: Desc,
    src_data: []const u8,
    src_scales: []const u8,
    row_lo: usize,
    row_hi: usize,
    col_lo: usize,
    col_hi: usize,
) !struct { codes: []u8, scales: []u8 } {
    const full_k: usize = d.cols;
    const out_n = row_hi - row_lo;
    const out_k = col_hi - col_lo;
    if (out_n == 0 or out_k == 0 or (out_k & 127) != 0) return error.InvalidSioqShape;
    if (row_hi > d.rows or col_hi > full_k or (col_lo & 127) != 0) return error.InvalidSioqShape;

    const src_lo_bytes = full_k / 2;
    const src_row_stride = src_lo_bytes + full_k / 4;
    const dst_lo_bytes = out_k / 2;
    const dst_row_stride = dst_lo_bytes + out_k / 4;

    const codes = try a.alloc(u8, out_n * dst_row_stride);
    errdefer a.free(codes);

    const is_lut64 = d.isHi6Lut64();
    const hdr_bytes: usize = if (is_lut64) 64 else 0;
    const is_row_sc = d.scale_mode == @backingInt(sioq_fmt.ScaleMode.hi_row_f16);
    const src_nb = full_k / 128;
    const dst_nb = out_k / 128;
    const dst_sc_row_bytes: usize = if (is_row_sc) 2 else dst_nb * 2;

    const scales = try a.alloc(u8, hdr_bytes + out_n * dst_sc_row_bytes);
    errdefer a.free(scales);
    if (is_lut64) @memcpy(scales[0..64], src_scales[0..64]);

    if (col_lo == 0 and col_hi == full_k) {
        @memcpy(codes, src_data[row_lo * src_row_stride ..][0 .. out_n * src_row_stride]);
        const s_off = hdr_bytes + row_lo * dst_sc_row_bytes;
        @memcpy(scales[hdr_bytes..], src_scales[s_off..][0 .. out_n * dst_sc_row_bytes]);
    } else {
        if (is_row_sc) return error.CannotColSliceRowScale;
        for (0..out_n) |ri| {
            const sr = src_data[(row_lo + ri) * src_row_stride ..][0..src_row_stride];
            const dr = codes[ri * dst_row_stride ..][0..dst_row_stride];
            @memcpy(dr[0..dst_lo_bytes], sr[col_lo / 2 ..][0..dst_lo_bytes]);
            @memcpy(dr[dst_lo_bytes..], sr[src_lo_bytes + col_lo / 4 ..][0 .. out_k / 4]);
            const ss = src_scales[hdr_bytes + (row_lo + ri) * src_nb * 2 + (col_lo / 128) * 2 ..][0 .. dst_nb * 2];
            @memcpy(scales[hdr_bytes + ri * dst_nb * 2 ..][0 .. dst_nb * 2], ss);
        }
    }
    return .{ .codes = codes, .scales = scales };
}

/// Device runtime owning `sioq_hi6_lut64.Kernels`, deduplicated SplitMix64 sign vectors, and reusable scratch.
pub const Runtime = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    kernels: cuda.sioq_hi6_lut64.Kernels,
    copy_rows: cuda.Function,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    sign_bufs: std.AutoHashMapUnmanaged(SignKey, u64) = .empty,
    act_i8: ?cuda.DeviceBuffer = null,
    act_scales: ?cuda.DeviceBuffer = null,
    tmp_out: ?cuda.DeviceBuffer = null,
    act_i8_cap: usize = 0,
    act_scales_cap: usize = 0,
    tmp_out_cap: usize = 0,
    reset_nvfp4: bool = false,

    const SignKey = struct { seed: u64, cols: u32 };

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, copy_rows: cuda.Function) !*Runtime {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const self = try gpa.create(Runtime);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .d = d,
            .kernels = try cuda.sioq_hi6_lut64.Kernels.load(d),
            .copy_rows = copy_rows,
            .reset_nvfp4 = @import("sys").environment.read(bool, "TF_SIOQ_RESET_NVFP4", false) catch false,
        };
        return self;
    }

    pub fn deinit(self: *Runtime) void {
        if (self.tmp_out) |*b| b.free();
        if (self.act_scales) |*b| b.free();
        if (self.act_i8) |*b| b.free();
        for (self.buffers.items) |*b| b.free();
        self.buffers.deinit(self.gpa);
        self.sign_bufs.deinit(self.gpa);
        self.kernels.unload();
        const gpa = self.gpa;
        self.* = undefined;
        gpa.destroy(self);
    }

    pub fn uploadChunked(self: *Runtime, src: []const u8) !u64 {
        var buf = try cuda.DeviceBuffer.alloc(self.d, src.len);
        errdefer buf.free();
        var off: usize = 0;
        while (off < src.len) {
            const n = @min(chunk_bytes, src.len - off);
            try buf.upload(off, src[off..][0..n]);
            off += n;
        }
        try self.buffers.append(self.gpa, buf);
        return buf.ptr;
    }

    pub fn signPtr(self: *Runtime, seed: u64, cols: u32) !u64 {
        if (seed == 0 or cols == 0) return 0;
        const key: SignKey = .{ .seed = seed, .cols = cols };
        if (self.sign_bufs.get(key)) |p| return p;
        const host = try self.gpa.alloc(f32, cols);
        defer self.gpa.free(host);
        fillSplitMixSignsF32(seed, host);
        const ptr = try self.uploadChunked(std.mem.sliceAsBytes(host));
        try self.sign_bufs.put(self.gpa, key, ptr);
        return ptr;
    }

    pub fn ensureScratch(self: *Runtime, stream: cuda.Stream, m: usize, k: usize, out_bytes: usize) !void {
        const nb = k / 128;
        const need_i8 = try std.math.mul(usize, m, k);
        const need_sc = try std.math.mul(usize, m, nb);
        if (need_i8 > self.act_i8_cap) {
            try stream.synchronize();
            var b = try cuda.DeviceBuffer.alloc(self.d, need_i8);
            errdefer b.free();
            if (self.act_i8) |*old| old.free();
            self.act_i8 = b;
            self.act_i8_cap = need_i8;
        }
        if (need_sc > self.act_scales_cap) {
            try stream.synchronize();
            var b = try cuda.DeviceBuffer.alloc(self.d, need_sc * @sizeOf(f32));
            errdefer b.free();
            if (self.act_scales) |*old| old.free();
            self.act_scales = b;
            self.act_scales_cap = need_sc;
        }
        if (out_bytes > self.tmp_out_cap) {
            try stream.synchronize();
            var b = try cuda.DeviceBuffer.alloc(self.d, out_bytes);
            errdefer b.free();
            if (self.tmp_out) |*old| old.free();
            self.tmp_out = b;
            self.tmp_out_cap = out_bytes;
        }
    }

    /// Projects `x [m, x_stride]` (BF16) by `w [n, k]` into contiguous `out [m, n]` (BF16 or FP32 if `wide`).
    pub fn project(self: *Runtime, stream: cuda.Stream, w: Weight, x: u64, x_stride: usize, out: u64, m: usize, wide: bool) !void {
        return self.projectTo(stream, w, x, x_stride, out, w.n, m, wide);
    }

    /// Projects `x [m, x_stride]` (BF16) by `w [n, k]` into strided `out [m, out_ldo]` (BF16 or FP32 if `wide`).
    pub fn projectTo(self: *Runtime, stream: cuda.Stream, w: Weight, x: u64, x_stride: usize, out: u64, out_ldo: usize, m: usize, wide: bool) !void {
        if (m == 0 or w.n == 0 or w.k == 0 or (w.k & 127) != 0) return error.InvalidSioqShape;
        const elem: usize = if (wide) 4 else 2;
        const need_tmp = out_ldo != w.n;
        const tmp_bytes = if (need_tmp) try std.math.mul(usize, m, @as(usize, w.n) * elem) else 0;
        try self.ensureScratch(stream, m, w.k, tmp_bytes);

        const m32: u32 = @intCast(m);
        const fast_128 = w.rot_width <= 128 and
            x_stride == w.k and
            w.valid_lo == w.blk_lo and
            w.valid_hi == w.blk_lo + w.k;
        if (fast_128) {
            const sp = if (w.sign_ptr != 0) w.sign_ptr + @as(u64, w.blk_lo) * @sizeOf(f32) else 0;
            try self.kernels.quantFwht128I8(
                stream,
                w.per_row_act,
                false, // x is bf16
                w.rot_mode != rot_none,
                x,
                sp,
                self.act_i8.?.ptr,
                self.act_scales.?.ptr,
                m32,
                w.k,
            );
        } else {
            try self.kernels.quantFwhtWideI8(
                stream,
                w.per_row_act,
                false, // x is bf16
                w.rot_mode != rot_none,
                x,
                w.sign_ptr,
                self.act_i8.?.ptr,
                self.act_scales.?.ptr,
                m32,
                @intCast(x_stride),
                w.k,
                w.rot_width,
                w.blk_lo,
                w.valid_lo,
                w.valid_hi,
            );
        }

        const dst = if (need_tmp) self.tmp_out.?.ptr else out;
        try self.kernels.hi6GemmQ4(
            stream,
            w.use_lut64,
            w.per_row_act,
            !wide, // bf16_out
            self.act_i8.?.ptr,
            self.act_scales.?.ptr,
            w.codes,
            w.scales,
            dst,
            m32,
            w.n,
            w.k,
        );

        if (need_tmp) {
            var args: cuda.Args = .{};
            args.add(dst);
            args.add(@as(c_longlong, @intCast(@as(usize, w.n) * elem)));
            args.add(out);
            args.add(@as(c_longlong, @intCast(out_ldo * elem)));
            args.add(@as(c_int, @intCast(m)));
            args.add(@as(c_int, @intCast(@as(usize, w.n) * elem)));
            try @import("cuda_pdl.zig").launch(self.copy_rows, .{
                .grid = .{ .x = @intCast((m * @as(usize, w.n) * elem + 255) / 256) },
                .block = .{ .x = 256 },
            }, stream, &args);
        }
    }

    /// Opt-in canonical ReSET small-M CUDA-core `nvfp4r` decode helper (`TF_SIOQ_RESET_NVFP4=1`).
    pub fn resetNvfp4rDecode(
        self: *const Runtime,
        stream: cuda.Stream,
        x_f32: u64,
        w_e2m1: u64,
        w_e4m3: u64,
        global_scale: f32,
        out_y: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        return self.kernels.resetNvfp4rDecode(stream, x_f32, w_e2m1, w_e4m3, global_scale, out_y, m, n, k);
    }

    /// Uploads a BF16 device copy from a `NATIVE_BF16` or `NATIVE_FP32` descriptor (RNE conversion for FP32->BF16).
    fn uploadBf16Slice(self: *Runtime, store: *const Store, name: []const u8, lo: usize, hi: usize, total: usize) !u64 {
        const d = store.get(name) orelse {
            std.log.err("glm cuda sioq: missing tensor {s}", .{name});
            return error.MissingSioqTensor;
        };
        const sl = try store.slices(d);
        const elem_bytes: usize = if (d.isNativeBf16()) 2 else if (d.isNativeFp32()) 4 else return error.UnexpectedTensor;
        const count = sl.data.len / elem_bytes;
        const per = count / total;
        if (per * total != count or hi > total) return error.UnexpectedTensor;
        const start = lo * per;
        const len = (hi - lo) * per;
        if (d.isNativeBf16()) {
            return self.uploadChunked(sl.data[start * 2 ..][0 .. len * 2]);
        }
        const host = try self.gpa.alloc(u16, len);
        defer self.gpa.free(host);
        for (host, 0..) |*dst, i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, sl.data[(start + i) * 4 ..][0..4], .little));
            dst.* = toBf16(v);
        }
        return self.uploadChunked(std.mem.sliceAsBytes(host));
    }

    fn uploadBf16Cols(self: *Runtime, store: *const Store, name: []const u8, col_lo: usize, col_hi: usize, rows: usize, full_cols: usize) !u64 {
        const d = store.get(name) orelse return error.MissingSioqTensor;
        const sl = try store.slices(d);
        const is_f32 = d.isNativeFp32();
        if (!d.isNativeBf16() and !is_f32) return error.UnexpectedTensor;
        const width = col_hi - col_lo;
        const host = try self.gpa.alloc(u16, rows * width);
        defer self.gpa.free(host);
        for (0..rows) |r| {
            for (0..width) |c_i| {
                const idx = r * full_cols + col_lo + c_i;
                host[r * width + c_i] = if (is_f32)
                    toBf16(@bitCast(std.mem.readInt(u32, sl.data[idx * 4 ..][0..4], .little)))
                else
                    std.mem.readInt(u16, sl.data[idx * 2 ..][0..2], .little);
            }
        }
        return self.uploadChunked(std.mem.sliceAsBytes(host));
    }

    fn uploadF32Slice(self: *Runtime, store: *const Store, name: []const u8, lo: usize, hi: usize, total: usize) !u64 {
        const d = store.get(name) orelse return error.MissingSioqTensor;
        const sl = try store.slices(d);
        if (d.isNativeFp32()) {
            const count = sl.data.len / 4;
            const per = count / total;
            if (per * total != count or hi > total) return error.UnexpectedTensor;
            return self.uploadChunked(sl.data[lo * per * 4 ..][0 .. (hi - lo) * per * 4]);
        }
        if (!d.isNativeBf16()) return error.UnexpectedTensor;
        const count = sl.data.len / 2;
        const per = count / total;
        if (per * total != count or hi > total) return error.UnexpectedTensor;
        const len = (hi - lo) * per;
        const host = try self.gpa.alloc(f32, len);
        defer self.gpa.free(host);
        for (host, 0..) |*dst, i| {
            const h = std.mem.readInt(u16, sl.data[(lo * per + i) * 2 ..][0..2], .little);
            dst.* = @bitCast(@as(u32, h) << 16);
        }
        return self.uploadChunked(std.mem.sliceAsBytes(host));
    }

    fn uploadBf16Pair(
        self: *Runtime,
        store: *const Store,
        name_a: []const u8,
        a_lo: usize,
        a_hi: usize,
        a_total: usize,
        name_b: []const u8,
        b_lo: usize,
        b_hi: usize,
        b_total: usize,
    ) !u64 {
        const da = store.get(name_a) orelse return error.MissingSioqTensor;
        const db = store.get(name_b) orelse return error.MissingSioqTensor;
        const sla = try store.slices(da);
        const slb = try store.slices(db);
        const ea: usize = if (da.isNativeBf16()) 2 else if (da.isNativeFp32()) 4 else return error.UnexpectedTensor;
        const eb: usize = if (db.isNativeBf16()) 2 else if (db.isNativeFp32()) 4 else return error.UnexpectedTensor;
        const ca = sla.data.len / ea;
        const cb = slb.data.len / eb;
        const pa = ca / a_total;
        const pb = cb / b_total;
        if (pa * a_total != ca or pb * b_total != cb or pa != pb or a_hi > a_total or b_hi > b_total) return error.UnexpectedTensor;
        const la = (a_hi - a_lo) * pa;
        const lb = (b_hi - b_lo) * pb;
        const host = try self.gpa.alloc(u16, la + lb);
        defer self.gpa.free(host);
        if (da.isNativeBf16()) {
            @memcpy(std.mem.sliceAsBytes(host[0..la]), sla.data[a_lo * pa * 2 ..][0 .. la * 2]);
        } else {
            for (0..la) |i| {
                const v: f32 = @bitCast(std.mem.readInt(u32, sla.data[(a_lo * pa + i) * 4 ..][0..4], .little));
                host[i] = toBf16(v);
            }
        }
        if (db.isNativeBf16()) {
            @memcpy(std.mem.sliceAsBytes(host[la..]), slb.data[b_lo * pb * 2 ..][0 .. lb * 2]);
        } else {
            for (0..lb) |i| {
                const v: f32 = @bitCast(std.mem.readInt(u32, slb.data[(b_lo * pb + i) * 4 ..][0..4], .little));
                host[la + i] = toBf16(v);
            }
        }
        return self.uploadChunked(std.mem.sliceAsBytes(host));
    }

    fn uploadNorm(self: *Runtime, store: *const Store, name: []const u8, hidden: usize) !glue.Norm {
        const d = store.get(name) orelse return error.MissingSioqTensor;
        if (d.isNativeFp32()) {
            return .{ .f32 = try self.uploadF32Slice(store, name, 0, hidden, hidden) };
        }
        return .{ .bf16 = try self.uploadBf16Slice(store, name, 0, hidden, hidden) };
    }

    fn loadHi6OrBf16(
        self: *Runtime,
        store: *const Store,
        name: []const u8,
        row_lo: usize,
        row_hi: usize,
        col_lo: usize,
        col_hi: usize,
        full_n: usize,
        full_k: usize,
    ) !projection.Proj {
        const d = store.get(name) orelse {
            std.log.err("glm cuda sioq: missing tensor {s}", .{name});
            return error.MissingSioqTensor;
        };
        if (d.rows != full_n or d.cols != full_k) {
            std.log.err("glm cuda sioq: shape mismatch on {s}: got {d}x{d}, want {d}x{d}", .{ name, d.rows, d.cols, full_n, full_k });
            return error.UnexpectedTensor;
        }
        if (d.isNativeBf16() or d.isNativeFp32()) {
            if (col_lo == 0 and col_hi == full_k) {
                return .{ .bf16 = try self.uploadBf16Slice(store, name, row_lo, row_hi, full_n) };
            }
            return .{ .bf16 = try self.uploadBf16Cols(store, name, col_lo, col_hi, full_n, full_k) };
        }
        const sl = try store.slices(d);
        try validateHi6(d, sl.scales);
        const cp = try planColSlice(col_lo, col_hi, full_k, d.rotation);
        const sliced = try sliceHi6Host(self.gpa, d, sl.data, sl.scales, row_lo, row_hi, cp.blk_lo, cp.blk_hi);
        defer {
            self.gpa.free(sliced.codes);
            self.gpa.free(sliced.scales);
        }
        const codes_ptr = try self.uploadChunked(sliced.codes);
        const scales_ptr = try self.uploadChunked(sliced.scales);
        const sp = if (d.usesRotation()) try self.signPtr(d.rot_seed_right, d.cols) else 0;
        return .{ .sioq = .{
            .codes = codes_ptr,
            .scales = scales_ptr,
            .sign_ptr = sp,
            .n = @intCast(row_hi - row_lo),
            .k = cp.effK(),
            .use_lut64 = d.isHi6Lut64(),
            .per_row_act = d.act_mode == @backingInt(sioq_fmt.ActMode.i8_rot),
            .rot_mode = d.rotation,
            .rot_width = cp.rot_width,
            .blk_lo = cp.blk_lo,
            .valid_lo = cp.valid_lo,
            .valid_hi = cp.valid_hi,
        } };
    }
};

fn loadHc(sr: *Runtime, store: *const Store, prefix: []const u8, i: u32, site: []const u8) !weights.Hc {
    var buf: [192]u8 = undefined;
    const fn_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.hc_{s}_fn", .{ prefix, i, site });
    const fn_d = store.get(fn_n) orelse return error.MissingSioqTensor;
    const fn_w = try sr.uploadBf16Slice(store, fn_n, 0, fn_d.rows, fn_d.rows);

    const base_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.hc_{s}_base", .{ prefix, i, site });
    const base_d = store.get(base_n) orelse return error.MissingSioqTensor;
    const base_elems = @max(@as(usize, 1), base_d.data_bytes / (if (base_d.isNativeFp32()) @as(usize, 4) else 2));
    const base = try sr.uploadF32Slice(store, base_n, 0, base_elems, base_elems);

    const sc_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.hc_{s}_scale", .{ prefix, i, site });
    const sc_d = store.get(sc_n) orelse return error.MissingSioqTensor;
    const sc_elems = @max(@as(usize, 1), sc_d.data_bytes / (if (sc_d.isNativeFp32()) @as(usize, 4) else 2));
    const scale = try sr.uploadF32Slice(store, sc_n, 0, sc_elems, sc_elems);
    return .{ .fn_w = fn_w, .base = base, .scale = scale };
}

fn loadKda(sr: *Runtime, store: *const Store, prefix: []const u8, c: *const cfg.Config, share: shard.Share, i: u32) !kda_block.Layer {
    const h = share.kda;
    const dk = c.kda_dim;
    const all = c.kda_heads * dk;
    const hr0 = h.lo * dk;
    const hr1 = h.hi * dk;
    var buf: [192]u8 = undefined;

    const specs = [_]struct { suffix: []const u8, lo: usize, hi: usize, full: usize }{
        .{ .suffix = "q_proj.weight", .lo = hr0, .hi = hr1, .full = all },
        .{ .suffix = "k_proj.weight", .lo = hr0, .hi = hr1, .full = all },
        .{ .suffix = "v_proj.weight", .lo = hr0, .hi = hr1, .full = all },
        .{ .suffix = "f_a_proj.weight", .lo = 0, .hi = dk, .full = dk },
        .{ .suffix = "g_a_proj.weight", .lo = 0, .hi = dk, .full = dk },
        .{ .suffix = "b_proj.weight", .lo = h.lo, .hi = h.hi, .full = c.kda_heads },
    };
    var parts: [6]projection.Proj = undefined;
    var widths: [6]usize = undefined;
    inline for (specs, 0..) |sp, idx| {
        const name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.{s}", .{ prefix, i, sp.suffix });
        parts[idx] = try sr.loadHi6OrBf16(store, name, sp.lo, sp.hi, 0, c.hidden, sp.full, c.hidden);
        widths[idx] = sp.hi - sp.lo;
    }

    const fb_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.f_b_proj.weight", .{ prefix, i });
    const fb_p = try sr.loadHi6OrBf16(store, fb_n, hr0, hr1, 0, dk, all, dk);
    const gb_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.g_b_proj.weight", .{ prefix, i });
    const gb_p = try sr.loadHi6OrBf16(store, gb_n, hr0, hr1, 0, dk, all, dk);

    const o_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, i });
    const o_p = try sr.loadHi6OrBf16(store, o_n, 0, c.hidden, hr0, hr1, c.hidden, all);

    // Concatenated [q_conv1d | k_conv1d | v_conv1d] (fp32), rank's heads' rows.
    const conv_host = try sr.gpa.alloc(f32, 3 * (hr1 - hr0) * c.conv);
    defer sr.gpa.free(conv_host);
    const part_len = (hr1 - hr0) * c.conv;
    inline for (.{ "q", "k", "v" }, 0..) |p_nm, pi| {
        const cn = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.{s}_conv1d.weight", .{ prefix, i, p_nm });
        const cd = store.get(cn) orelse return error.MissingSioqTensor;
        const csl = try store.slices(cd);
        const is_f32 = cd.isNativeFp32();
        const per = c.conv;
        for (hr0..hr1, 0..) |ch, li| {
            for (0..per) |tap| {
                const idx = ch * per + tap;
                conv_host[pi * part_len + li * per + tap] = if (is_f32)
                    @bitCast(std.mem.readInt(u32, csl.data[idx * 4 ..][0..4], .little))
                else
                    @bitCast(@as(u32, std.mem.readInt(u16, csl.data[idx * 2 ..][0..2], .little)) << 16);
            }
        }
    }
    const conv_w = try sr.uploadChunked(std.mem.sliceAsBytes(conv_host));

    const a_log = try sr.uploadF32Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.A_log", .{ prefix, i }), h.lo, h.hi, c.kda_heads);
    const dt_bias = try sr.uploadF32Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.dt_bias", .{ prefix, i }), hr0, hr1, all);
    const o_norm = try sr.uploadBf16Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.o_norm.weight", .{ prefix, i }), 0, dk, dk);

    return .{
        .proj = .{ .sioq_split = .{ .parts = parts, .widths = widths } },
        .fb = if (fb_p == .bf16) fb_p.bf16 else 0,
        .gb = if (gb_p == .bf16) gb_p.bf16 else 0,
        .fb_sioq = if (fb_p == .sioq) fb_p.sioq else null,
        .gb_sioq = if (gb_p == .sioq) gb_p.sioq else null,
        .o = o_p,
        .conv_w = conv_w,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .norm_w = o_norm,
        .eps = c.eps,
        .lower = c.lower_bound,
        .heads = h.len(),
        .dims = c.hidden,
    };
}

fn loadDsa(sr: *Runtime, store: *const Store, prefix: []const u8, c: *const cfg.Config, share: shard.Share, i: u32) !dsa_block.Layer {
    const h = share.mla;
    const qk = c.nope;
    const qh = qk + c.rope;
    const per = qk + c.v_dim;
    const total_kv = c.mla_heads * per;
    var buf: [192]u8 = undefined;

    var qa_buf: [192]u8 = undefined;
    var kva_buf: [192]u8 = undefined;
    const qa_n = try std.fmt.bufPrint(&qa_buf, "{s}layers.{d}.self_attn.q_a_proj.weight", .{ prefix, i });
    const kva_n = try std.fmt.bufPrint(&kva_buf, "{s}layers.{d}.self_attn.kv_a_proj_with_mqa.weight", .{ prefix, i });
    const qa_d = store.get(qa_n) orelse return error.MissingSioqTensor;
    const kva_d = store.get(kva_n) orelse return error.MissingSioqTensor;
    const proj: projection.Proj = if (qa_d.isNative() and kva_d.isNative())
        .{ .bf16 = try sr.uploadBf16Pair(store, qa_n, 0, c.q_lora, c.q_lora, kva_n, 0, c.kv_lora, c.kv_lora) }
    else blk: {
        const qa_p = try sr.loadHi6OrBf16(store, qa_n, 0, c.q_lora, 0, c.hidden, c.q_lora, c.hidden);
        const kva_p = try sr.loadHi6OrBf16(store, kva_n, 0, c.kv_lora, 0, c.hidden, c.kv_lora, c.hidden);
        break :blk if (qa_p == .sioq and kva_p == .sioq)
            .{ .sioq_pair = .{ qa_p.sioq, kva_p.sioq } }
        else
            return error.UnsupportedSioqTier;
    };

    const q_norm = try sr.uploadBf16Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.q_a_layernorm.weight", .{ prefix, i }), 0, c.q_lora, c.q_lora);
    const kv_norm = try sr.uploadBf16Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.kv_a_layernorm.weight", .{ prefix, i }), 0, c.kv_lora, c.kv_lora);

    const qb_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.q_b_proj.weight", .{ prefix, i });
    const q_b = try sr.loadHi6OrBf16(store, qb_n, h.lo * qh, h.hi * qh, 0, c.q_lora, c.mla_heads * qh, c.q_lora);

    // Split intact BF16 kv_b_proj into per-head wk and wv absorb matrices.
    const kvb_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.kv_b_proj.weight", .{ prefix, i });
    const kvb_d = store.get(kvb_n) orelse return error.MissingSioqTensor;
    const kvb_sl = try store.slices(kvb_d);
    if (!kvb_d.isNativeBf16() or kvb_d.rows != total_kv or kvb_d.cols != c.kv_lora) return error.UnexpectedTensor;
    const row_bytes = c.kv_lora * 2;
    const wk_host = try sr.gpa.alloc(u8, h.len() * qk * row_bytes);
    defer sr.gpa.free(wk_host);
    const wv_host = try sr.gpa.alloc(u8, h.len() * c.v_dim * row_bytes);
    defer sr.gpa.free(wv_host);
    for (h.lo..h.hi, 0..) |head, li| {
        @memcpy(wk_host[li * qk * row_bytes ..][0 .. qk * row_bytes], kvb_sl.data[(head * per) * row_bytes ..][0 .. qk * row_bytes]);
        @memcpy(wv_host[li * c.v_dim * row_bytes ..][0 .. c.v_dim * row_bytes], kvb_sl.data[(head * per + qk) * row_bytes ..][0 .. c.v_dim * row_bytes]);
    }
    const wk = try sr.uploadChunked(wk_host);
    const wv = try sr.uploadChunked(wv_host);

    const o_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, i });
    const o_p = try sr.loadHi6OrBf16(store, o_n, 0, c.hidden, h.lo * c.v_dim, h.hi * c.v_dim, c.hidden, c.mla_heads * c.v_dim);

    // Indexer: [wk | weights_proj], wq_b, k_norm.{weight,bias}, pool gate & ape.
    var iwk_buf: [192]u8 = undefined;
    var iwp_buf: [192]u8 = undefined;
    const iwk_n = try std.fmt.bufPrint(&iwk_buf, "{s}layers.{d}.self_attn.indexer.wk.weight", .{ prefix, i });
    const iwp_n = try std.fmt.bufPrint(&iwp_buf, "{s}layers.{d}.self_attn.indexer.weights_proj.weight", .{ prefix, i });
    const iwk_d = store.get(iwk_n) orelse return error.MissingSioqTensor;
    const iwp_d = store.get(iwp_n) orelse return error.MissingSioqTensor;
    const kw: projection.Proj = if (iwk_d.isNative() and iwp_d.isNative())
        .{ .bf16 = try sr.uploadBf16Pair(store, iwk_n, 0, c.i_dim, c.i_dim, iwp_n, 0, c.i_heads, c.i_heads) }
    else blk: {
        const iwk_p = try sr.loadHi6OrBf16(store, iwk_n, 0, c.i_dim, 0, c.hidden, c.i_dim, c.hidden);
        const iwp_p = try sr.loadHi6OrBf16(store, iwp_n, 0, c.i_heads, 0, c.hidden, c.i_heads, c.hidden);
        break :blk if (iwk_p == .sioq and iwp_p == .bf16)
            .{ .sioq_bf16 = .{ .a = iwk_p.sioq, .b = iwp_p.bf16, .b_n = @intCast(c.i_heads) } }
        else if (iwk_p == .sioq and iwp_p == .sioq)
            .{ .sioq_pair = .{ iwk_p.sioq, iwp_p.sioq } }
        else
            return error.UnsupportedSioqTier;
    };

    const iqb_n = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.indexer.wq_b.weight", .{ prefix, i });
    const iqb = try sr.loadHi6OrBf16(store, iqb_n, 0, c.i_heads * c.i_dim, 0, c.q_lora, c.i_heads * c.i_dim, c.q_lora);
    const ln_w = try sr.uploadBf16Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.indexer.k_norm.weight", .{ prefix, i }), 0, c.i_dim, c.i_dim);
    const ln_b = try sr.uploadBf16Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.indexer.k_norm.bias", .{ prefix, i }), 0, c.i_dim, c.i_dim);

    var gate: u64 = 0;
    var ape: u64 = 0;
    if (c.kpool != 1) {
        const gn = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.indexer.index_kpool_compress_gate", .{ prefix, i });
        gate = try sr.uploadBf16Slice(store, gn, 0, c.i_dim, c.i_dim);
        const an = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.indexer.index_kpool_compress_ape", .{ prefix, i });
        ape = try sr.uploadBf16Slice(store, an, 0, c.kpool, c.kpool);
    }

    const g: sparse.Geometry = .{ .pool = c.kpool, .topk = c.i_topk / c.kpool };
    return .{
        .proj = proj,
        .q_norm = q_norm,
        .kv_norm = kv_norm,
        .q_b = q_b,
        .wk = wk,
        .wv = wv,
        .o = o_p,
        .index = .{ .kw = kw, .gate = gate, .ln_w = ln_w, .ln_b = ln_b, .ape = ape, .qb = iqb, .heads = c.i_heads, .d = c.i_dim, .geom = g },
        .heads = h.len(),
        .qk = qk,
        .dv = c.v_dim,
        .lw = c.kv_lora,
        .rope = c.rope,
        .rope_inv = 0,
        .q_lora = c.q_lora,
        .dims = c.hidden,
        .eps = c.eps,
        .dense_limit = c.keyWidth(),
    };
}

fn loadDenseMlp(sr: *Runtime, store: *const Store, prefix: []const u8, c: *const cfg.Config, share: shard.Share, i: u32) !mlp.Layer {
    const s = share.dense;
    const d = c.hidden;
    var buf: [192]u8 = undefined;
    const gp = try sr.loadHi6OrBf16(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, i }), s.lo, s.hi, 0, d, c.dense_inter, d);
    const up = try sr.loadHi6OrBf16(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, i }), s.lo, s.hi, 0, d, c.dense_inter, d);
    const dn = try sr.loadHi6OrBf16(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, i }), 0, d, s.lo, s.hi, d, c.dense_inter);
    if (gp != .sioq or up != .sioq or dn != .sioq) return error.UnsupportedSioqTier;
    return .{
        .w = .{ .sioq = .{ .gate = gp.sioq, .up = up.sioq, .down = dn.sioq } },
        .width = s.len(),
        .dims = d,
        .limit = c.swiglu_limit,
    };
}

fn loadMoe(
    sr: *Runtime,
    store: *const Store,
    staging: *packing.Staging,
    stream: cuda.Stream,
    prefix: []const u8,
    c: *const cfg.Config,
    share: shard.Share,
    i: u32,
) !moe.Layer {
    const d: usize = c.hidden;
    const cut = try share.moeAt(c, i);
    const ni = cut.len();
    const E: usize = c.experts;
    var buf: [192]u8 = undefined;

    const router = try sr.uploadBf16Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.gate.weight", .{ prefix, i }), 0, E, E);
    const bias = try sr.uploadF32Slice(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.gate.e_score_correction_bias", .{ prefix, i }), 0, E, E);

    const lens = try packing.wordsOf(false, cut.lo, ni, d);
    const up_len = lens[0];
    const down_len = lens[1];
    var up_buf = try cuda.DeviceBuffer.alloc(sr.d, E * up_len * 4);
    errdefer up_buf.free();
    var dn_buf = try cuda.DeviceBuffer.alloc(sr.d, E * down_len * 4);
    errdefer dn_buf.free();

    const up_scale = try sr.gpa.alloc(f32, E * 2);
    defer sr.gpa.free(up_scale);
    const dn_scale = try sr.gpa.alloc(f32, E);
    defer sr.gpa.free(dn_scale);

    const pending = try sr.gpa.alloc([3]formats.Pending, E);
    defer sr.gpa.free(pending);

    const names = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
    inline for (names, 0..) |proj, m| {
        const tn = try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{s}", .{ prefix, i, proj });
        const td = store.get(tn) orelse {
            std.log.err("glm cuda sioq: missing MoE tensor {s}", .{tn});
            return error.MissingSioqTensor;
        };
        const out_dim = if (m < 2) c.moe_inter else d;
        const in_dim = if (m < 2) d else c.moe_inter;
        if (!td.isNvfp4() or td.num_experts != E or td.rows != E * out_dim or td.cols != in_dim) {
            std.log.err("glm cuda sioq: bad NVFP4 MoE {s}: tier={d} sm={d} E={d} {d}x{d}", .{ tn, td.tier, td.scale_mode, td.num_experts, td.rows, td.cols });
            return error.UnexpectedTensor;
        }
        const sl = try store.slices(td);
        const parts = try splitNvfp4Scales(E, sl.scales, sl.aux);
        const code_exp = out_dim * (in_dim / 2);
        const scale_exp = out_dim * (in_dim / 16);
        if (sl.data.len < E * code_exp or parts.e4m3.len < E * scale_exp) return error.BadSioqRange;
        for (0..E) |ei| {
            const ws2 = try readScalarF32LeAllowZero(parts.ws2, ei * 4);
            pending[ei][m] = .{ .plain = .{
                .n = out_dim,
                .k = in_dim,
                .codes = sl.data[ei * code_exp ..][0..code_exp],
                .scales = parts.e4m3[ei * scale_exp ..][0..scale_exp],
                .global = ws2,
            } };
        }
    }

    const threads = packing.packers(@import("cuda_ranks.zig").environment("TF_GLM_LOAD_PACK")) catch packing.default_packers;
    const at: packing.Cut = .{ .index = i, .d = d, .ni = ni, .lo = cut.lo, .per = c.moe_inter * d / 16 };
    try packing.pieces(sr.gpa, staging, sr.d, stream, pending, at, up_buf, dn_buf, up_scale, dn_scale, threads);

    try sr.buffers.append(sr.gpa, up_buf);
    try sr.buffers.append(sr.gpa, dn_buf);
    const us = try sr.uploadChunked(std.mem.sliceAsBytes(up_scale));
    const ds = try sr.uploadChunked(std.mem.sliceAsBytes(dn_scale));

    const routed: cuda.experts.Layer = .{
        .format = .nvfp4,
        .up = up_buf.ptr,
        .down = dn_buf.ptr,
        .up_scale = us,
        .down_scale = ds,
        .width = ni,
        .dims = d,
        .experts = E,
        .limit = c.swiglu_limit,
    };

    const sh = share.shared;
    var shg_buf: [192]u8 = undefined;
    var shu_buf: [192]u8 = undefined;
    const shg_n = try std.fmt.bufPrint(&shg_buf, "{s}layers.{d}.mlp.shared_experts.gate_proj.weight", .{ prefix, i });
    const shu_n = try std.fmt.bufPrint(&shu_buf, "{s}layers.{d}.mlp.shared_experts.up_proj.weight", .{ prefix, i });
    const shg_d = store.get(shg_n) orelse return error.MissingSioqTensor;
    const shu_d = store.get(shu_n) orelse return error.MissingSioqTensor;
    const shared_gu: projection.Proj = if (shg_d.isNative() and shu_d.isNative())
        .{ .bf16 = try sr.uploadBf16Pair(store, shg_n, sh.lo, sh.hi, c.shared_inter, shu_n, sh.lo, sh.hi, c.shared_inter) }
    else blk: {
        const sh_g = try sr.loadHi6OrBf16(store, shg_n, sh.lo, sh.hi, 0, d, c.shared_inter, d);
        const sh_u = try sr.loadHi6OrBf16(store, shu_n, sh.lo, sh.hi, 0, d, c.shared_inter, d);
        break :blk if (sh_g == .sioq and sh_u == .sioq)
            .{ .sioq_pair = .{ sh_g.sioq, sh_u.sioq } }
        else
            return error.UnsupportedSioqTier;
    };
    const sh_d = try sr.loadHi6OrBf16(store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.shared_experts.down_proj.weight", .{ prefix, i }), 0, d, sh.lo, sh.hi, d, c.shared_inter);

    return .{
        .router = router,
        .bias = bias,
        .routed = routed,
        .count = E,
        .shared_gu = shared_gu,
        .shared_down = sh_d,
        .shared = sh.len(),
        .top_k = c.topk,
        .scale = c.routed_scale,
        .norm = c.norm_topk,
    };
}

/// Loads a pure-`SIOQ0001 v0.9.8` `GLM-5.3-Flash-SiOQ-4.6bpw-sm12x` checkpoint onto one TP rank.
pub fn loadWeights(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    copy_rows: cuda.Function,
    dir: []const u8,
    c: cfg.Config,
    share: shard.Share,
    layers: []const u32,
    with_mtp: bool,
) !weights.Weights {
    var store = try Store.open(gpa, io, dir);
    defer store.close();

    const sr = try Runtime.init(gpa, d, copy_rows);

    var w: weights.Weights = .{ .gpa = gpa, .config = c, .share = share, .sioq = sr };
    errdefer w.deinit();

    var staging: packing.Staging = .{};
    defer staging.deinit();

    const prefix = weights.prefixOf(&c);
    var buf: [192]u8 = undefined;

    w.embed = try sr.uploadBf16Slice(&store, try std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{prefix}), 0, c.vocab, c.vocab);
    w.norm = try sr.uploadNorm(&store, try std.fmt.bufPrint(&buf, "{s}norm.weight", .{prefix}), c.hidden);
    w.head = try sr.loadHi6OrBf16(&store, "lm_head.weight", share.vocab.lo, share.vocab.hi, 0, c.hidden, c.vocab, c.hidden);

    w.layers = try gpa.alloc(weights.Layer, layers.len);
    for (layers, 0..) |li, idx| {
        const in_norm = try sr.uploadNorm(&store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, li }), c.hidden);
        const post_norm = try sr.uploadNorm(&store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, li }), c.hidden);
        w.layers[idx] = .{
            .index = li,
            .attn_hc = if (c.dsa) weights.none else try loadHc(sr, &store, prefix, li, "attn"),
            .ffn_hc = if (c.dsa) weights.none else try loadHc(sr, &store, prefix, li, "ffn"),
            .in_norm = in_norm,
            .post_norm = post_norm,
            .mixer = switch (c.kind(li)) {
                .kda => .{ .kda = try loadKda(sr, &store, prefix, &c, share, li) },
                .mla => .{ .mla = try loadDsa(sr, &store, prefix, &c, share, li) },
            },
            .ffn = if (c.isMoe(li))
                .{ .moe = try loadMoe(sr, &store, &staging, stream, prefix, &c, share, li) }
            else
                .{ .dense = try loadDenseMlp(sr, &store, prefix, &c, share, li) },
        };
    }

    if (with_mtp and c.mtp > 0) {
        const mi = c.layers;
        var eh_buf: [192]u8 = undefined;
        const eh_n = try std.fmt.bufPrint(&eh_buf, "{s}layers.{d}.eh_proj.weight", .{ prefix, mi });
        if (store.has(eh_n)) {
            const in_norm = try sr.uploadNorm(&store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, mi }), c.hidden);
            const post_norm = try sr.uploadNorm(&store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, mi }), c.hidden);
            const layer_w: weights.Layer = .{
                .index = mi,
                .attn_hc = weights.none,
                .ffn_hc = weights.none,
                .in_norm = in_norm,
                .post_norm = post_norm,
                .mixer = .{ .mla = try loadDsa(sr, &store, prefix, &c, share, mi) },
                .ffn = .{ .moe = try loadMoe(sr, &store, &staging, stream, prefix, &c, share, mi) },
            };
            const enorm = try sr.uploadBf16Slice(&store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.enorm.weight", .{ prefix, mi }), 0, c.hidden, c.hidden);
            const hnorm = try sr.uploadBf16Slice(&store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.hnorm.weight", .{ prefix, mi }), 0, c.hidden, c.hidden);
            const eh = try sr.uploadBf16Slice(&store, eh_n, 0, c.hidden, c.hidden);
            const norm = try sr.uploadBf16Slice(&store, try std.fmt.bufPrint(&buf, "{s}layers.{d}.shared_head.norm.weight", .{ prefix, mi }), 0, c.hidden, c.hidden);
            const draft: @import("cuda_tfq3.zig").DraftHead = switch (w.head) {
                .sioq => |sw| .{ .sioq = sw },
                .bf16 => |bw| .{ .bf16 = .{ .w = bw, .n = share.vocab.len(), .k = c.hidden } },
                else => return error.UnsupportedSioqTier,
            };
            w.mtp = .{ .enorm = enorm, .hnorm = hnorm, .eh = eh, .norm = norm, .layer = layer_w, .draft = draft };
        }
    }

    try stream.synchronize();
    std.log.info(
        "glm cuda sioq: loaded abi={d} shards={d} tensors={d} layers={d} rank={d}/{d} mtp={any} reset_nvfp4={any}",
        .{
            store.header_info.layout_abi,
            store.header_info.shard_count,
            store.header_info.tensor_count,
            layers.len,
            share.rank,
            share.world,
            w.mtp != null,
            sr.reset_nvfp4,
        },
    );
    return w;
}

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "GLM SiOQ CUDA: planColSlice handles ROT_NONE, ROT_H128, and TP=2 ROT_HWIDE straddling (K=12288, rw=4096)" {
    const t = std.testing;
    // KDA o_proj: K=8192, rw=4096, TP=2 exact alignment
    const kda0 = try planColSlice(0, 4096, 8192, rot_hwide);
    try t.expectEqual(@as(u32, 0), kda0.blk_lo);
    try t.expectEqual(@as(u32, 4096), kda0.blk_hi);
    try t.expect(kda0.isContiguous());
    // DSA o_proj: K=16384, rw=4096, TP=2 exact alignment
    const dsa1 = try planColSlice(8192, 16384, 16384, rot_hwide);
    try t.expectEqual(@as(u32, 8192), dsa1.blk_lo);
    try t.expectEqual(@as(u32, 16384), dsa1.blk_hi);
    try t.expect(dsa1.isContiguous());
    // Dense MLP down_proj: K=12288, rw=4096, TP=2 splits at 6144 (straddles middle 4096-block!)
    const mlp0 = try planColSlice(0, 6144, 12288, rot_hwide);
    try t.expectEqual(@as(u32, 0), mlp0.blk_lo);
    try t.expectEqual(@as(u32, 8192), mlp0.blk_hi);
    try t.expectEqual(@as(u32, 8192), mlp0.effK());
    try t.expect(!mlp0.isContiguous());
    const mlp1 = try planColSlice(6144, 12288, 12288, rot_hwide);
    try t.expectEqual(@as(u32, 4096), mlp1.blk_lo);
    try t.expectEqual(@as(u32, 12288), mlp1.blk_hi);
    try t.expectEqual(@as(u32, 8192), mlp1.effK());
    try t.expect(!mlp1.isContiguous());
    // Shared expert down_proj: K=2048, ROT_H128 -> exact 128-aligned slice
    const sh1 = try planColSlice(1024, 2048, 2048, rot_h128);
    try t.expectEqual(@as(u32, 1024), sh1.blk_lo);
    try t.expectEqual(@as(u32, 2048), sh1.blk_hi);
    try t.expect(sh1.isContiguous());
    // Unaligned ROT_NONE fails closed
    try t.expectError(error.UnalignedSioqSlice, planColSlice(64, 1024, 2048, rot_none));
}

test "GLM SiOQ CUDA: splitNvfp4Scales handles aux-separated and scales-prefixed ws2 and allows zero dead-expert ws2" {
    const t = std.testing;
    const ws2_bytes = [_]u8{ 0, 0, 0, 0, 0, 0, 0x80, 0x3f }; // 0.0f (dead expert), 1.0f
    const e4m3 = [_]u8{ 0x30, 0x31, 0x32, 0x33 };
    const p1 = try splitNvfp4Scales(2, &e4m3, &ws2_bytes);
    try t.expectEqualSlices(u8, &ws2_bytes, p1.ws2);
    try t.expectEqualSlices(u8, &e4m3, p1.e4m3);
    try t.expectEqual(@as(f32, 0.0), try readScalarF32LeAllowZero(p1.ws2, 0));
    try t.expectEqual(@as(f32, 1.0), try readScalarF32LeAllowZero(p1.ws2, 4));
    const combined = ws2_bytes ++ e4m3;
    const p2 = try splitNvfp4Scales(2, &combined, &.{});
    try t.expectEqualSlices(u8, &ws2_bytes, p2.ws2);
    try t.expectEqualSlices(u8, &e4m3, p2.e4m3);
    const neg = [_]u8{ 0, 0, 0x80, 0xbf }; // -1.0f
    try t.expectError(error.NonFiniteScale, readScalarF32LeAllowZero(&neg, 0));
}

test "GLM SiOQ CUDA: validateHi6 rejects 0x80 LUT64 entry and non-finite FP16 scales" {
    const t = std.testing;
    const d_lut: Desc = .{
        .name = "q_proj.weight",
        .shard_idx = 0,
        .tier = 23,
        .act_mode = 3,
        .rotation = 0,
        .scale_mode = 22,
        .codebook = 0,
        .rate_q4 = 0,
        .state_bits = 0,
        .rows = 1,
        .cols = 128,
        .num_experts = 1,
        .split_k_groups = 1,
        .data_off = 0,
        .data_bytes = 96,
        .scale_off = 0,
        .scale_bytes = 66,
        .aux_off = 0,
        .aux_bytes = 0,
        .rot_seed_left = 0,
        .rot_seed_right = 0,
        .payload_crc32 = 0,
        .tensor_flags = 0,
    };
    var sc: [66]u8 = @splat(1);
    try validateHi6(d_lut, &sc);
    sc[5] = 0x80;
    try t.expectError(error.InvalidLut, validateHi6(d_lut, &sc));
    sc[5] = 1;
    sc[64] = 0x00;
    sc[65] = 0x7c; // +inf
    try t.expectError(error.NonFiniteScale, validateHi6(d_lut, &sc));
}

test "GLM SiOQ CUDA: sliceHi6Host produces exact row and 128-aligned column slices for HI6_LUT64" {
    const t = std.testing;
    const a = t.allocator;
    const n: usize = 2;
    const k: usize = 256;
    const d: Desc = .{
        .name = "o_proj.weight",
        .shard_idx = 0,
        .tier = 23,
        .act_mode = 3,
        .rotation = 1,
        .scale_mode = 22,
        .codebook = 0,
        .rate_q4 = 0,
        .state_bits = 0,
        .rows = n,
        .cols = k,
        .num_experts = 1,
        .split_k_groups = 1,
        .data_off = 0,
        .data_bytes = n * (k / 2 + k / 4),
        .scale_off = 0,
        .scale_bytes = 64 + n * (k / 128) * 2,
        .aux_off = 0,
        .aux_bytes = 0,
        .rot_seed_left = 0,
        .rot_seed_right = 0x510C000800000001,
        .payload_crc32 = 0,
        .tensor_flags = 0,
    };
    const codes = try a.alloc(u8, @intCast(d.data_bytes));
    defer a.free(codes);
    for (codes, 0..) |*b, i| b.* = @truncate(i);
    const scales = try a.alloc(u8, @intCast(d.scale_bytes));
    defer a.free(scales);
    for (scales, 0..) |*b, i| b.* = @truncate(i + 1);

    const col = try sliceHi6Host(a, d, codes, scales, 0, 2, 128, 256);
    defer a.free(col.codes);
    defer a.free(col.scales);
    try t.expectEqual(@as(usize, 2 * 96), col.codes.len);
    try t.expectEqual(@as(usize, 64 + 4), col.scales.len);
    try t.expectEqualSlices(u8, scales[0..64], col.scales[0..64]);
    try t.expectEqualSlices(u8, codes[64..128], col.codes[0..64]);
    try t.expectEqualSlices(u8, codes[128 + 32 .. 128 + 64], col.codes[64..96]);
    try t.expectEqualSlices(u8, scales[66..68], col.scales[64..66]);
    try t.expectEqualSlices(u8, scales[70..72], col.scales[66..68]);
}

test "GLM SiOQ CUDA: fillSplitMixSignsF32 produces deterministic +/-1 signs matching sioq_gen_signs" {
    var out: [128]f32 = undefined;
    fillSplitMixSignsF32(0x510C000800000001, &out);
    for (out) |v| try std.testing.expect(v == 1.0 or v == -1.0);
    var out2: [128]f32 = undefined;
    fillSplitMixSignsF32(0x510C000800000001, &out2);
    try std.testing.expectEqualSlices(f32, &out, &out2);
}

test "GLM SiOQ CUDA: Store opens v0.9.8 container with empty continuation shard table_off=0 and rejects wrong ABI" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var dbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dbuf[0..try tmp.dir.realPath(io, &dbuf)];

    var hdr0: [256]u8 = @splat(0);
    std.mem.writeInt(u64, hdr0[0..8], sioq_fmt.MAGIC_V9, .little);
    std.mem.writeInt(u16, hdr0[8..10], 9, .little);
    std.mem.writeInt(u16, hdr0[10..12], 8, .little);
    std.mem.writeInt(u32, hdr0[12..16], 256, .little);
    std.mem.writeInt(u32, hdr0[20..24], 0, .little);
    std.mem.writeInt(u32, hdr0[24..28], 2, .little);
    std.mem.writeInt(u32, hdr0[28..32], 1, .little);
    std.mem.writeInt(u64, hdr0[40..48], 256, .little);
    std.mem.writeInt(u64, hdr0[48..56], 4096, .little);
    std.mem.writeInt(u64, hdr0[56..64], 256, .little);
    std.mem.writeInt(u32, hdr0[168..172], abi_nv_sm12x, .little);
    std.mem.writeInt(u32, hdr0[172..176], 4096, .little);
    std.mem.writeInt(u32, hdr0[68..72], Crc32c.hash(&hdr0), .little);

    var desc: [256]u8 = @splat(0);
    const nm = "embed_tokens.weight";
    @memcpy(desc[0..nm.len], nm);
    std.mem.writeInt(u32, desc[128..132], 1, .little); // lives in continuation shard 1
    std.mem.writeInt(u32, desc[132..136], 0, .little); // NATIVE_BF16
    std.mem.writeInt(u32, desc[156..160], 8, .little);
    std.mem.writeInt(u32, desc[160..164], 16, .little);
    std.mem.writeInt(u64, desc[172..180], 4096, .little);
    std.mem.writeInt(u64, desc[180..188], 256, .little);

    const img0 = try a.alloc(u8, 4096 + 256);
    defer a.free(img0);
    @memset(img0, 0);
    @memcpy(img0[0..256], &hdr0);
    @memcpy(img0[256..512], &desc);
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const f0 = try std.Io.Dir.cwd().createFile(io, try shardPath(&pbuf, dir, 0), .{});
    defer f0.close(io);
    try f0.writePositionalAll(io, img0, 0);

    var hdr1: [256]u8 = @splat(0);
    std.mem.writeInt(u64, hdr1[0..8], sioq_fmt.MAGIC_V9, .little);
    std.mem.writeInt(u16, hdr1[8..10], 9, .little);
    std.mem.writeInt(u16, hdr1[10..12], 8, .little);
    std.mem.writeInt(u32, hdr1[12..16], 256, .little);
    std.mem.writeInt(u32, hdr1[20..24], 1, .little);
    std.mem.writeInt(u32, hdr1[24..28], 2, .little);
    std.mem.writeInt(u32, hdr1[28..32], 0, .little); // empty table
    std.mem.writeInt(u64, hdr1[40..48], 0, .little); // table_off=0
    std.mem.writeInt(u64, hdr1[48..56], 4096, .little);
    std.mem.writeInt(u64, hdr1[56..64], 256, .little);
    std.mem.writeInt(u32, hdr1[168..172], abi_nv_sm12x, .little);
    std.mem.writeInt(u32, hdr1[172..176], 4096, .little);
    std.mem.writeInt(u32, hdr1[68..72], Crc32c.hash(&hdr1), .little);

    const img1 = try a.alloc(u8, 4096 + 256);
    defer a.free(img1);
    @memset(img1, 0);
    @memcpy(img1[0..256], &hdr1);
    const f1 = try std.Io.Dir.cwd().createFile(io, try shardPath(&pbuf, dir, 1), .{});
    defer f1.close(io);
    try f1.writePositionalAll(io, img1, 0);

    try t.expect(hasPureSioq(io, dir));
    var store = try Store.open(a, io, dir);
    defer store.close();
    try t.expect(store.has("embed_tokens.weight"));
    const id = try checkpointIdentity(io, dir);
    try t.expect(!std.mem.allEqual(u8, &id, 0));

    // Wrong ABI fails closed.
    std.mem.writeInt(u32, hdr0[168..172], 6, .little);
    @memset(hdr0[68..72], 0);
    std.mem.writeInt(u32, hdr0[68..72], Crc32c.hash(&hdr0), .little);
    @memcpy(img0[0..256], &hdr0);
    try f0.writePositionalAll(io, img0, 0);
    try t.expectError(error.SioqAbiMismatch, Store.open(a, io, dir));
}
