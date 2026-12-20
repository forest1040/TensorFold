//! GLM-5.3-Flash SiOQ v0.8 Zero-Copy SIOQ0001 Loader & Hadamard Direct-to-INT8 NAX Dispatch.
//!
//! Maps 16 KiB-aligned `model-NNNNN.sioq` shards via `mmap` -> `MTLDevice.newBufferWithBytesNoCopy`
//! and dispatches:
//!   - `HINT4_U4_LINEAR` (SIOQ_TIER_HINT4_G16, group=1026): MoE routed experts
//!   - `HINT8_G128`      (SIOQ_TIER_A8_PREFILL + FWHT128, group=1024): dense / attn / shared / lm_head
//!   - `INT8_G128`       (SIOQ_TIER_A8_PREFILL unrotated, group=1025): embed_tokens & intact kv_b_proj
//!   - Lossless BF16/FP32 norms, routers, hyper-connections, KDA conv/scalars, and MTP eh_proj.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const sioq = @import("../../core/sioq_loader.zig");
const MetalDynaMoe = @import("metal_sioq_dynamoe.zig").MetalDynaMoe;
const cfg = @import("config.zig");
const affine = @import("affine.zig");
const wts = @import("weights.zig");
const tfq3 = @import("tfq3.zig");

const Ref = affine.Ref;
const Affine = affine.Affine;

pub const HINT8_GROUP: u16 = 1024;
pub const INT8_UNROT_GROUP: u16 = 1025;
pub const HINT4_GROUP: u16 = 1026;
pub const HI8_ROW_GROUP: u16 = 1027;
pub const HI4_ROW_GROUP: u16 = 1028;
pub const HI8_HWIDE_GROUP: u16 = 1029;
pub const HSQ4_UNIF_G8_GROUP: u16 = 1030;
pub const HSQ4_GAUSS_G16_GROUP: u16 = 1031;
pub const HI6_LUT64_GROUP: u16 = 1032;
pub const HI6_LUT64_UNROT_GROUP: u16 = 1033;
pub const HI6_LUT64_HWIDE_GROUP: u16 = 1034;
pub const HI6_G128_GROUP: u16 = 1035;
pub const HI6_G128_HWIDE_GROUP: u16 = 1036;
pub const HI6_ROW_GROUP: u16 = 1037;
pub const HI6_ROW_HWIDE_GROUP: u16 = 1038;
pub const BF16_PLAIN_GROUP: u16 = 1039;
pub const SEED_RIGHT: u64 = 0x510C000800000001;

const ROT_NONE: u32 = 0;
const ROT_H128: u32 = 1;
const ROT_HWIDE: u32 = 2;

pub var last_loaded_has_damp_kv: bool = false;
pub var last_loaded_ver_major: u16 = 0;
pub var last_loaded_ver_minor: u16 = 0;
var last_loaded_dir_buf: [1024]u8 = undefined;
var last_loaded_dir_len: usize = 0;

const MAX_K: usize = 16384;
const XROT_F32_BYTES: usize = 256 * 2048 * 4; // 2 MiB: covers 16*16384 dense AND (128+16)*2048 MoE routed+shared
const ACT_I8_BYTES: usize = 288 * 1024 * 1024; // 288 MiB: covers 16384x16384 dense AND 16384*8x2048 MoE prefill chunks
const ACT_SC_BYTES: usize = 16 * 1024 * 1024; // 16 MiB: covers up to 4M float scales

pub fn isHint8(q: Affine) bool {
    return q.group == HINT8_GROUP or q.group == HI8_ROW_GROUP or q.group == HI8_HWIDE_GROUP;
}

pub fn isInt8Unrot(q: Affine) bool {
    return q.group == INT8_UNROT_GROUP;
}

pub fn isHsq4(q: Affine) bool {
    return q.group == HSQ4_UNIF_G8_GROUP or q.group == HSQ4_GAUSS_G16_GROUP;
}

pub fn isHint4(q: Affine) bool {
    return q.group == HINT4_GROUP or q.group == HI4_ROW_GROUP or isHsq4(q);
}

pub fn isHi6Group(group: u16) bool {
    return group >= HI6_LUT64_GROUP and group <= HI6_ROW_HWIDE_GROUP;
}

pub fn isHi6(q: Affine) bool {
    return isHi6Group(q.group);
}

pub fn isDenseSioq(q: Affine) bool {
    return isHint8(q) or isHi6(q) or isBf16Plain(q);
}

pub fn isBf16Plain(q: Affine) bool {
    return q.group == BF16_PLAIN_GROUP;
}

pub fn isKvPlain(q: Affine) bool {
    return isInt8Unrot(q) or isBf16Plain(q);
}

pub fn hi6ScaleMode(group: u16) u32 {
    return switch (group) {
        HI6_LUT64_GROUP, HI6_LUT64_UNROT_GROUP, HI6_LUT64_HWIDE_GROUP => @backingInt(sioq.ScaleMode.hi6_lut64_g128),
        HI6_G128_GROUP, HI6_G128_HWIDE_GROUP => @backingInt(sioq.ScaleMode.hi_g128_f16),
        HI6_ROW_GROUP, HI6_ROW_HWIDE_GROUP => @backingInt(sioq.ScaleMode.hi_row_f16),
        else => 0,
    };
}

pub fn hi6Rotation(group: u16) u32 {
    return switch (group) {
        HI6_LUT64_UNROT_GROUP => ROT_NONE,
        HI6_LUT64_HWIDE_GROUP, HI6_G128_HWIDE_GROUP, HI6_ROW_HWIDE_GROUP => ROT_HWIDE,
        else => ROT_H128,
    };
}

pub fn isSioqAffine(q: Affine) bool {
    return isHint8(q) or isHi6(q) or isInt8Unrot(q) or isBf16Plain(q) or isHint4(q);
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

/// Fail-closed validator for `SIOQ_TIER_HI6 (23)` descriptors (`HI6_LUT64_G128 = 22`,
/// `HI_G128_F16 = 12`, `HI_ROW_F16 = 11`). Returns the mapped `u16` group constant.
pub fn validateHi6Desc(
    ver_major: u16,
    ver_minor: u16,
    d: *const sioq.TensorDesc,
    shard_len: usize,
    scale_slice: []const u8,
) !u16 {
    if (d.tier != @backingInt(sioq.Tier.hi6)) return error.UnexpectedTensor;
    if (d.rows == 0 or d.cols == 0 or (d.cols & 127) != 0) return error.UnexpectedTensor;
    if (d.rotation != ROT_NONE and d.rotation != ROT_H128 and d.rotation != ROT_HWIDE) return error.UnexpectedTensor;
    if ((d.data_offset & 15) != 0 or (d.scale_offset & 15) != 0) return error.BadSioq;
    if (d.data_offset + d.data_bytes > shard_len or d.scale_offset + d.scale_bytes > shard_len) return error.BadSioq;
    if (scale_slice.len != d.scale_bytes) return error.BadSioq;

    const need_data: u64 = @as(u64, d.rows) * @as(u64, d.cols >> 2) * 3;
    if (d.data_bytes != need_data) return error.BadSioq;

    if (d.scale_mode == @backingInt(sioq.ScaleMode.hi6_lut64_g128)) {
        if (ver_major < 9 or ver_minor < 8) return error.UnsupportedVersion;
        if (d.act_mode != @backingInt(sioq.ActMode.i8_blk128)) return error.InvalidActMode;
        const need_scale: u64 = 64 + @as(u64, d.rows) * @as(u64, d.cols >> 7) * 2;
        if (d.scale_bytes != need_scale or d.aux_bytes != 0) return error.BadSioq;
        for (scale_slice[0..64]) |b| {
            if (b == 0x80) return error.InvalidLut;
        }
        if (!fp16BufFinite(scale_slice[64..])) return error.NonFiniteScale;
        return switch (d.rotation) {
            ROT_NONE => HI6_LUT64_UNROT_GROUP,
            ROT_H128 => HI6_LUT64_GROUP,
            ROT_HWIDE => HI6_LUT64_HWIDE_GROUP,
            else => error.UnexpectedTensor,
        };
    }

    if (d.rotation == ROT_NONE) return error.UnexpectedTensor;
    if (d.scale_mode == @backingInt(sioq.ScaleMode.hi_g128_f16)) {
        const need_scale: u64 = @as(u64, d.rows) * @as(u64, d.cols >> 7) * 2;
        if (d.scale_bytes != need_scale or !fp16BufFinite(scale_slice)) return error.NonFiniteScale;
        return if (d.rotation == ROT_HWIDE) HI6_G128_HWIDE_GROUP else HI6_G128_GROUP;
    }
    if (d.scale_mode == @backingInt(sioq.ScaleMode.hi_row_f16)) {
        const need_scale: u64 = @as(u64, d.rows) * 2;
        if (d.scale_bytes != need_scale or !fp16BufFinite(scale_slice)) return error.NonFiniteScale;
        return if (d.rotation == ROT_HWIDE) HI6_ROW_HWIDE_GROUP else HI6_ROW_GROUP;
    }
    return error.UnexpectedTensor;
}

fn hsq4Mode(group: u16) i32 {
    if (group == HSQ4_UNIF_G8_GROUP) return 1;
    if (group == HSQ4_GAUSS_G16_GROUP) return 2;
    return 0;
}

pub fn headerKvProfile(hdr: *const sioq.FileHeader) ?sioq.KvProfile {
    if ((hdr.flags & sioq.HdrFlags.HAS_KV_PROFILE) == 0) return null;
    var p: sioq.KvProfile = undefined;
    @memcpy(std.mem.asBytes(&p), hdr.reserved[0..16]);
    if (!p.isValid()) return null;
    return p;
}

fn rotWideWidth(k: u32) u32 {
    var w: u32 = 4096;
    while (w > 128 and (w > k or (k % w) != 0)) : (w >>= 1) {}
    return w;
}

/// Deterministic SplitMix64 sign sequence in {-1, +1} matching legacy v0.8/v0.9.3 packs (1 step/element).
pub fn fillSplitMixSigns(seed: u64, out: []i8) void {
    var z: u64 = seed;
    for (out) |*dst| {
        z = z +% 0x9E3779B97F4A7C15;
        var x: u64 = z;
        x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
        x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
        x = x ^ (x >> 31);
        dst.* = if ((x & 1) != 0) -1 else 1;
    }
}

/// Deterministic SplitMix64 sign sequence in {-1, +1} matching `sioq_math.c:sioq_gen_signs`
/// (1 SplitMix64 word per 64 elements, bit 1 -> +1, bit 0 -> -1) used by v0.9.8+ packs.
pub fn fillSplitMixSignsV098(seed: u64, out: []i8) void {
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
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1 else -1;
    }
}

/// Fast check whether `dir` contains a valid v0.8 `SIOQ0001` container (`model-00000.sioq`).
pub fn hasContainer(dir: []const u8) bool {
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-00000.sioq", .{dir}) catch return false;
    path_buf[s.len] = 0;
    const fd = platform.c.open(path_buf[0..s.len :0].ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return false;
    defer _ = platform.c.close(fd);
    var hdr_bytes: [@sizeOf(sioq.FileHeader)]u8 = undefined;
    var got: usize = 0;
    while (got < hdr_bytes.len) {
        const n = platform.c.pread(fd, (&hdr_bytes)[got..].ptr, hdr_bytes.len - got, @intCast(got));
        if (n <= 0) return false;
        got += @intCast(n);
    }
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_bytes);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return false;
    if (hdr.version_major < sioq.VERSION_MAJOR_V6 or hdr.version_major > sioq.VERSION_MAJOR_V9) return false;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return false;
    return hdr.shard_count > 0 and hdr.shard_count <= sioq.MAX_SHARDS;
}

// ============================================================================
// Zero-Copy SIOQ0001 Loader (16 KiB mmap -> MTLDevice.newBufferWithBytesNoCopy)
// ============================================================================

const MappedFile = struct {
    mem: []align(std.heap.page_size_min) u8,
    file_len: usize,
    standby_hit: bool = false,
};

fn mapShardRWPrivate(dir: []const u8, idx: u32) !MappedFile {
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir, idx }) catch return error.NameTooLong;
    path_buf[s.len] = 0;
    // Metal newBufferWithBytesNoCopy requires PROT_READ|PROT_WRITE + MAP_PRIVATE (COW, never mutates file).
    // Route through mtl.sioq_standby so TF_SIOQ_KEEP_PAGE_CACHE=1 defers munmap and keeps XNU UBC warm.
    const acq = try mtl.sioq_standby.acquire(path_buf[0..s.len :0].ptr, true);
    if (acq.file_len < @sizeOf(sioq.FileHeader)) {
        mtl.sioq_standby.release(acq.bytes);
        return error.BadSioq;
    }
    return .{ .mem = acq.bytes, .file_len = acq.file_len, .standby_hit = acq.hit };
}

fn validateHeader(mem: []const u8, expected_idx: u32) !sioq.FileHeader {
    if (mem.len < @sizeOf(sioq.FileHeader)) return error.BadSioq;
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), mem[0..@sizeOf(sioq.FileHeader)]);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadSioq;
    if (hdr.version_major < sioq.VERSION_MAJOR_V6 or hdr.version_major > sioq.VERSION_MAJOR_V9) return error.BadSioq;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if (hdr.shard_index != expected_idx or hdr.shard_count == 0 or hdr.shard_count > sioq.MAX_SHARDS) return error.BadSioq;
    return hdr;
}

const AuxAlloc = struct {
    buf: ?mtl.Buffer = null,
    len: usize = 0,
    at: usize = 0,
    dry: bool = false,

    fn take(a: *AuxAlloc, n: usize) Ref {
        const off = a.at;
        a.at = std.mem.alignForward(usize, off + n, 256);
        if (!a.dry and a.at > a.len) std.debug.panic("glm sioq-hint: aux buffer {d} < {d}", .{ a.len, a.at });
        return .{ .buf = a.buf orelse .{ .id = undefined }, .off = off };
    }
};

pub fn f32ToBf16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x0040); // NaN
    const lsb = (u >> 16) & 1;
    const rounded = u +% 0x7FFF +% lsb;
    return @truncate(rounded >> 16);
}

fn bf16FromBytes(src: []const u8, is_f32: bool, idx: usize) u16 {
    if (!is_f32) return std.mem.readInt(u16, src[idx * 2 ..][0..2], .little);
    const f: f32 = @bitCast(std.mem.readInt(u32, src[idx * 4 ..][0..4], .little));
    return f32ToBf16Rne(f);
}

const ContainerCtx = struct {
    maps: [sioq.MAX_SHARDS]?MappedFile = @splat(null),
    bufs: [sioq.MAX_SHARDS]?mtl.Buffer = @splat(null),
    shard_count: u32 = 0,
    hdr0: sioq.FileHeader = undefined,
    has_damp_kv: bool = false,
    by_name: std.StringHashMapUnmanaged(*const sioq.TensorDesc) = .empty,
    aux: AuxAlloc = .{},
    dry: bool = false,

    fn getDesc(ctx: *const ContainerCtx, comptime fmt: []const u8, args: anytype) !*const sioq.TensorDesc {
        var nb: [200]u8 = undefined;
        const name = try std.fmt.bufPrint(&nb, fmt, args);
        return ctx.by_name.get(name) orelse {
            std.log.err("glm sioq-hint: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    fn hasDesc(ctx: *const ContainerCtx, comptime fmt: []const u8, args: anytype) bool {
        var nb: [200]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, fmt, args) catch return false;
        return ctx.by_name.contains(name);
    }

    fn sliceData(ctx: *const ContainerCtx, d: *const sioq.TensorDesc) []const u8 {
        const m = ctx.maps[d.shard_index].?.mem;
        return m[@intCast(d.data_offset)..@intCast(d.data_offset + d.data_bytes)];
    }

    fn sliceScales(ctx: *const ContainerCtx, d: *const sioq.TensorDesc) []const u8 {
        const m = ctx.maps[d.shard_index].?.mem;
        return m[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)];
    }

    fn dataRef(ctx: *const ContainerCtx, d: *const sioq.TensorDesc) Ref {
        if (ctx.dry) return .{ .buf = .{ .id = undefined }, .off = @intCast(d.data_offset) };
        return .{ .buf = ctx.bufs[d.shard_index].?, .off = @intCast(d.data_offset) };
    }

    fn scaleRef(ctx: *const ContainerCtx, d: *const sioq.TensorDesc) Ref {
        if (ctx.dry) return .{ .buf = .{ .id = undefined }, .off = @intCast(d.scale_offset) };
        return .{ .buf = ctx.bufs[d.shard_index].?, .off = @intCast(d.scale_offset) };
    }

    fn auxRef(ctx: *const ContainerCtx, d: *const sioq.TensorDesc) Ref {
        if (ctx.dry) return .{ .buf = .{ .id = undefined }, .off = @intCast(d.aux_offset) };
        return .{ .buf = ctx.bufs[d.shard_index].?, .off = @intCast(d.aux_offset) };
    }

    fn plainBf16(ctx: *ContainerCtx, comptime fmt: []const u8, args: anytype) !Ref {
        const d = try ctx.getDesc(fmt, args);
        if (d.tier == @backingInt(sioq.Tier.native_bf16)) return ctx.dataRef(d);
        if (d.tier == @backingInt(sioq.Tier.l0_bf16_top3)) {
            const n: usize = @intCast(d.data_bytes);
            const r = ctx.aux.take(n * 2);
            if (!ctx.dry) {
                const dst: [*]u16 = @ptrCast(@alignCast(r.addr()));
                try sioq.l0Bf16Top3Decode(ctx.sliceData(d), ctx.sliceScales(d), dst[0..n]);
            }
            return r;
        }
        if (d.tier == @backingInt(sioq.Tier.native_fp32)) {
            const n = @as(usize, @intCast(d.data_bytes)) / 4;
            const r = ctx.aux.take(n * 2);
            if (!ctx.dry) {
                const src = ctx.sliceData(d);
                const dst: [*]u16 = @ptrCast(@alignCast(r.addr()));
                for (0..n) |i| dst[i] = bf16FromBytes(src, true, i);
            }
            return r;
        }
        return error.UnexpectedTensor;
    }

    /// Copies small FP32 tensors (like KDA `A_log`, 8.7–11.5 KiB) into `aux_buf` so `e.prepare()`
    /// never binds all 12 monolithic 14 GiB shard MTLBuffers just to run `exp(a_log)` (R3 W2).
    fn plainF32Aux(ctx: *ContainerCtx, comptime fmt: []const u8, args: anytype) !Ref {
        const d = try ctx.getDesc(fmt, args);
        if (d.tier == @backingInt(sioq.Tier.native_fp32)) {
            const r = ctx.aux.take(@intCast(d.data_bytes));
            if (!ctx.dry) {
                const src = ctx.sliceData(d);
                const dst: [*]u8 = @ptrCast(r.addr());
                @memcpy(dst[0..src.len], src);
            }
            return r;
        }
        return ctx.plainF32(fmt, args);
    }

    fn plainF32(ctx: *ContainerCtx, comptime fmt: []const u8, args: anytype) !Ref {
        const d = try ctx.getDesc(fmt, args);
        if (d.tier == @backingInt(sioq.Tier.native_fp32)) return ctx.dataRef(d);
        if (d.tier == @backingInt(sioq.Tier.l0_bf16_top3)) {
            const n: usize = @intCast(d.data_bytes);
            const r = ctx.aux.take(n * 4);
            if (!ctx.dry) {
                const dst_f32: [*]f32 = @ptrCast(@alignCast(r.addr()));
                const dst_u16: [*]u16 = @ptrCast(@alignCast(r.addr()));
                const tmp_bf16 = dst_u16[n .. 2 * n];
                try sioq.l0Bf16Top3Decode(ctx.sliceData(d), ctx.sliceScales(d), tmp_bf16);
                for (0..n) |i| {
                    dst_f32[i] = @bitCast(@as(u32, tmp_bf16[i]) << 16);
                }
            }
            return r;
        }
        if (d.tier == @backingInt(sioq.Tier.native_bf16)) {
            const n = @as(usize, @intCast(d.data_bytes)) / 2;
            const r = ctx.aux.take(n * 4);
            if (!ctx.dry) {
                const src = ctx.sliceData(d);
                const dst: [*]f32 = @ptrCast(@alignCast(r.addr()));
                for (0..n) |i| {
                    const b16 = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
                    dst[i] = @bitCast(@as(u32, b16) << 16);
                }
            }
            return r;
        }
        return error.UnexpectedTensor;
    }

    fn hcPack(ctx: *ContainerCtx, i: usize, site: []const u8) !wts.Hc {
        const f = try ctx.getDesc(wts.prefix ++ "layers.{d}.hc_{s}_fn", .{ i, site });
        const packed_bytes = 24 * 4 * 4096 * 2;
        const r = ctx.aux.take(packed_bytes);
        if (!ctx.dry) {
            const src = ctx.sliceData(f);
            const is_f32 = f.tier == @backingInt(sioq.Tier.native_fp32);
            const out: [*]u16 = @ptrCast(@alignCast(r.addr()));
            var o: usize = 0;
            for (0..6) |og| for (0..8) |sgn| for (0..32) |lane| for (0..16) |ii| for (0..4) |tm| for (0..4) |tn| {
                out[o] = bf16FromBytes(src, is_f32, (og * 4 + tm) * 16384 + ii * 1024 + sgn * 128 + lane * 4 + tn);
                o += 1;
            };
        }
        return .{
            .fnp = r,
            .base = try ctx.plainF32(wts.prefix ++ "layers.{d}.hc_{s}_base", .{ i, site }),
            .scale = try ctx.plainF32(wts.prefix ++ "layers.{d}.hc_{s}_scale", .{ i, site }),
        };
    }

    fn routerPack(ctx: *ContainerCtx, d: *const sioq.TensorDesc, E: usize, K: usize) Ref {
        const r = ctx.aux.take(E * K * 2);
        if (!ctx.dry) {
            const src = ctx.sliceData(d);
            const is_f32 = d.tier == @backingInt(sioq.Tier.native_fp32);
            const out: [*]u16 = @ptrCast(@alignCast(r.addr()));
            var o: usize = 0;
            for (0..E / 4) |q| for (0..8) |thr| for (0..K / 32) |ii| for (0..4) |tm| for (0..4) |tn| {
                out[o] = bf16FromBytes(src, is_f32, (4 * q + tn) * K + 32 * ii + 4 * thr + tm);
                o += 1;
            };
        }
        return r;
    }

    fn convPack(ctx: *ContainerCtx, i: usize, channels: usize, taps: usize) !Ref {
        const r = ctx.aux.take(3 * channels * taps * 4);
        if (!ctx.dry) {
            const out: [*]f32 = @ptrCast(@alignCast(r.addr()));
            inline for (.{ "q", "k", "v" }, 0..) |p_nm, part| {
                const d = try ctx.getDesc(wts.prefix ++ "layers.{d}.self_attn." ++ p_nm ++ "_conv1d.weight", .{i});
                const src = ctx.sliceData(d);
                const is_f32 = d.tier == @backingInt(sioq.Tier.native_fp32);
                for (0..channels) |ch| for (0..taps) |tap| {
                    const idx = ch * taps + tap;
                    out[tap * 3 * channels + part * channels + ch] = if (is_f32)
                        @bitCast(std.mem.readInt(u32, src[idx * 4 ..][0..4], .little))
                    else
                        @bitCast(@as(u32, std.mem.readInt(u16, src[idx * 2 ..][0..2], .little)) << 16);
                };
            }
        }
        return r;
    }

    fn resolveDense(ctx: *const ContainerCtx, d: *const sioq.TensorDesc, expected_n: usize, expected_k: usize) !struct { bits: u8, group: u16 } {
        if (d.rows != expected_n or d.cols != expected_k) {
            std.log.err("glm sioq-hint: unexpected shape on {s}: tier={d} {d}x{d} want {d}x{d}", .{ d.nameSlice(), d.tier, d.rows, d.cols, expected_n, expected_k });
            return error.UnexpectedTensor;
        }
        if (d.tier == @backingInt(sioq.Tier.native_bf16)) {
            const need_bytes: u64 = @as(u64, expected_n) * @as(u64, expected_k) * 2;
            if (d.data_bytes != need_bytes or (d.data_offset & 1) != 0) {
                std.log.err("glm sioq-hint: bad bf16 dense {s}: {d}x{d} bytes={d} off={d}", .{ d.nameSlice(), d.rows, d.cols, d.data_bytes, d.data_offset });
                return error.UnexpectedTensor;
            }
            const sh_mem = ctx.maps[d.shard_index].?.mem;
            if (d.data_offset + d.data_bytes > sh_mem.len) return error.BadSioq;
            return .{ .bits = 16, .group = BF16_PLAIN_GROUP };
        }
        if (d.tier == @backingInt(sioq.Tier.hi6)) {
            const sh_mem = ctx.maps[d.shard_index].?.mem;
            if (d.scale_offset + d.scale_bytes > sh_mem.len) return error.BadSioq;
            const grp = try validateHi6Desc(ctx.hdr0.version_major, ctx.hdr0.version_minor, d, sh_mem.len, ctx.sliceScales(d));
            return .{ .bits = 6, .group = grp };
        }
        if (d.tier != @backingInt(sioq.Tier.hi8)) {
            std.log.err("glm sioq-hint: unexpected tier on {s}: tier={d} {d}x{d}", .{ d.nameSlice(), d.tier, d.rows, d.cols });
            return error.UnexpectedTensor;
        }
        const grp: u16 = if (d.rotation == ROT_NONE)
            INT8_UNROT_GROUP
        else if (d.scale_mode == @backingInt(sioq.ScaleMode.hi_row_f16))
            (if (d.rotation == ROT_HWIDE) HI8_HWIDE_GROUP else HI8_ROW_GROUP)
        else
            HINT8_GROUP;
        return .{ .bits = 8, .group = grp };
    }

    fn hint8Single(ctx: *ContainerCtx, comptime fmt: []const u8, args: anytype, expected_n: usize, expected_k: usize) !Affine {
        const d = try ctx.getDesc(fmt, args);
        const info = try ctx.resolveDense(d, expected_n, expected_k);
        const dummy = ctx.dataRef(d);
        const s_ref = if (info.group == BF16_PLAIN_GROUP) dummy else ctx.scaleRef(d);
        return .{ .w = dummy, .s = s_ref, .b = dummy, .n = @intCast(expected_n), .k = @intCast(expected_k), .bits = info.bits, .group = info.group };
    }

    fn plainBf16MatrixOrInt8(ctx: *ContainerCtx, comptime fmt: []const u8, args: anytype, expected_n: usize, expected_k: usize) !Affine {
        const d = try ctx.getDesc(fmt, args);
        if (d.tier == @backingInt(sioq.Tier.native_bf16)) {
            if (d.rows != expected_n or d.cols != expected_k or d.data_bytes != @as(u64, expected_n) * @as(u64, expected_k) * 2) {
                std.log.err("glm sioq-hint: bad bf16 matrix {s}: {d}x{d} bytes={d}", .{ d.nameSlice(), d.rows, d.cols, d.data_bytes });
                return error.UnexpectedTensor;
            }
            const ref = ctx.dataRef(d);
            return .{ .w = ref, .s = ref, .b = ref, .n = @intCast(expected_n), .k = @intCast(expected_k), .bits = 16, .group = BF16_PLAIN_GROUP };
        }
        return ctx.hint8Single(fmt, args, expected_n, expected_k);
    }

    fn hint8Stack(ctx: *ContainerCtx, k: usize, comptime fmt: []const u8, parts: []const []const u8, ns: []const usize, args: anytype) !Affine {
        var base_buf: [200]u8 = undefined;
        const base = try std.fmt.bufPrint(&base_buf, fmt, args);
        var out: Affine = undefined;
        var row: usize = 0;
        for (parts, ns, 0..) |p, n, ri| {
            var full_buf: [240]u8 = undefined;
            const full = try std.fmt.bufPrint(&full_buf, "{s}{s}.weight", .{ base, p });
            const d = ctx.by_name.get(full) orelse {
                std.log.err("glm sioq-hint: missing tensor {s}", .{full});
                return error.MissingTensor;
            };
            const info = try ctx.resolveDense(d, n, k);
            const d_ref = ctx.dataRef(d);
            const s_ref = if (info.group == BF16_PLAIN_GROUP) d_ref else ctx.scaleRef(d);
            const run: affine.Run = .{
                .w = d_ref,
                .s = s_ref,
                .b = d_ref,
                .row = @intCast(row),
                .n = @intCast(n),
                .bits = info.bits,
                .group = info.group,
            };
            if (ri == 0) {
                out = .{ .w = run.w, .s = run.s, .b = run.b, .n = 0, .k = @intCast(k), .bits = info.bits, .group = info.group };
            } else {
                out.runs[ri - 1] = run;
            }
            row += n;
        }
        out.n = @intCast(row);
        out.more = @intCast(parts.len - 1);
        return out;
    }

    fn hint4Expert(ctx: *ContainerCtx, i: usize, proj: []const u8, n: usize, k: usize, experts: usize) !Affine {
        const d = try ctx.getDesc(wts.prefix ++ "layers.{d}.mlp.experts.{s}", .{ i, proj });
        const is_hsq4 = d.tier == @backingInt(sioq.Tier.hsq4);
        if ((!is_hsq4 and d.tier != @backingInt(sioq.Tier.hi4)) or d.num_experts != experts or d.rows != experts * n or d.cols != k) {
            std.log.err("glm sioq-hint: bad MoE tensor {s}: tier={d} E={d} {d}x{d}", .{ d.nameSlice(), d.tier, d.num_experts, d.rows, d.cols });
            return error.UnexpectedTensor;
        }
        const grp: u16 = if (is_hsq4) blk: {
            if (d.scale_mode == @backingInt(sioq.ScaleMode.hsq4_row_u2_g8)) break :blk HSQ4_UNIF_G8_GROUP;
            if (d.scale_mode == @backingInt(sioq.ScaleMode.hsq4_row_u4_g16)) break :blk HSQ4_GAUSS_G16_GROUP;
            std.log.err("glm sioq-hint: unsupported HSQ4 scale_mode={d} on {s}", .{ d.scale_mode, d.nameSlice() });
            return error.UnexpectedTensor;
        } else if (d.scale_mode == @backingInt(sioq.ScaleMode.hi4_row_u4))
            HI4_ROW_GROUP
        else
            HINT4_GROUP;
        const is_row_super = grp != HINT4_GROUP;
        // v0.9/v0.9.3 packs [super_f16 | sub_u2/u4] contiguously inside `scales` (aux_bytes == 0);
        // v0.8 legacy stores super-scales in `scales` and sub-scales in `aux` (aux_bytes > 0).
        const s_ref = ctx.scaleRef(d);
        const sub_ref = if (d.aux_bytes > 0)
            ctx.auxRef(d)
        else blk: {
            const super_bytes: usize = if (is_row_super)
                @as(usize, d.rows) * 2
            else
                @as(usize, d.rows) * (@as(usize, d.cols) / 128) * 2;
            break :blk s_ref.at(super_bytes);
        };
        return .{ .w = ctx.dataRef(d), .s = s_ref, .b = sub_ref, .n = @intCast(n), .k = @intCast(k), .bits = 4, .group = grp };
    }
};

fn populateWeights(ctx: *ContainerCtx, c: *const cfg.Config, w: *wts.Weights) !void {
    const D: usize = c.hidden;
    const V: usize = c.vocab;
    w.embed = try ctx.plainBf16MatrixOrInt8(wts.prefix ++ "embed_tokens.weight", .{}, V, D);
    w.head = try ctx.hint8Single("lm_head.weight", .{}, V, D);
    w.norm = try ctx.plainBf16(wts.prefix ++ "norm.weight", .{});

    const has_mtp = c.mtp > 0 and ctx.hasDesc(wts.prefix ++ "layers.{d}.eh_proj.weight", .{c.layers});
    const total_layers: usize = if (has_mtp) c.run + 1 else c.run;
    for (0..total_layers) |idx| {
        const i: usize = if (idx == c.run) c.layers else idx;
        const plain_layer = i == c.layers;
        var L: wts.Layer = .{
            .hc = if (plain_layer) null else .{ try ctx.hcPack(i, "attn"), try ctx.hcPack(i, "ffn") },
            .in_norm = try ctx.plainBf16(wts.prefix ++ "layers.{d}.input_layernorm.weight", .{i}),
            .post_norm = try ctx.plainBf16(wts.prefix ++ "layers.{d}.post_attention_layernorm.weight", .{i}),
            .attn = undefined,
            .mlp = undefined,
        };
        const a = wts.prefix ++ "layers.{d}.self_attn.";
        switch (c.kind(@intCast(i))) {
            .kda => {
                const W: usize = c.kdaWidth();
                const H: usize = c.kda_heads;
                const dk: usize = c.kda_dim;
                L.attn = .{ .kda = .{
                    .in_proj = try ctx.hint8Stack(D, a, &wts.kda_in, &.{ W, W, W, dk, dk, H }, .{i}),
                    .f_b = try ctx.hint8Single(a ++ "f_b_proj.weight", .{i}, W, dk),
                    .g_b = try ctx.hint8Single(a ++ "g_b_proj.weight", .{i}, W, dk),
                    .o_proj = try ctx.hint8Single(a ++ "o_proj.weight", .{i}, D, W),
                    .conv_w = try ctx.convPack(i, W, c.conv),
                    .a_log = try ctx.plainF32Aux(a ++ "A_log", .{i}),
                    .a = ctx.aux.take(H * 4),
                    .dt_bias = try ctx.plainF32(a ++ "dt_bias", .{i}),
                    .o_norm = try ctx.plainF32(a ++ "o_norm.weight", .{i}),
                } };
            },
            .mla => {
                const H: usize = c.mla_heads;
                const ig_d = try ctx.getDesc(a ++ "indexer.index_kpool_compress_gate", .{i});
                L.attn = .{ .mla = .{
                    .x_proj = try ctx.hint8Stack(D, a, &wts.mla_x, &.{ c.q_lora, c.kv_lora, c.i_dim, c.i_heads }, .{i}),
                    .qr_proj = try ctx.hint8Stack(c.q_lora, a, &wts.mla_qr, &.{ H * c.nope, c.i_heads * c.i_dim }, .{i}),
                    .kv_b = try ctx.plainBf16MatrixOrInt8(a ++ "kv_b_proj.weight", .{i}, H * (c.nope + c.v_dim), c.kv_lora),
                    .o_proj = try ctx.hint8Single(a ++ "o_proj.weight", .{i}, D, H * c.v_dim),
                    .q_norm = try ctx.plainBf16(a ++ "q_a_layernorm.weight", .{i}),
                    .kv_norm = try ctx.plainBf16(a ++ "kv_a_layernorm.weight", .{i}),
                    .k_norm_w = try ctx.plainBf16(a ++ "indexer.k_norm.weight", .{i}),
                    .k_norm_b = try ctx.plainBf16(a ++ "indexer.k_norm.bias", .{i}),
                    .ape = try ctx.plainBf16(a ++ "indexer.index_kpool_compress_ape", .{i}),
                    .igate = ctx.routerPack(ig_d, c.i_dim, D),
                } };
            },
        }
        if (plain_layer) {
            const p = wts.prefix ++ "layers.{d}.";
            const none_ref: Ref = .{ .buf = .{ .id = undefined }, .off = 0 };
            w.mtp = .{
                .eh_proj = .{ .w = none_ref, .s = none_ref, .b = none_ref, .n = 0, .k = @intCast(2 * D), .bits = 0, .group = 0 },
                .eh_bf16 = try ctx.plainBf16(p ++ "eh_proj.weight", .{i}),
                .enorm = try ctx.plainBf16(p ++ "enorm.weight", .{i}),
                .hnorm = try ctx.plainBf16(p ++ "hnorm.weight", .{i}),
                .norm = try ctx.plainBf16(p ++ "shared_head.norm.weight", .{i}),
            };
        }
        const m = wts.prefix ++ "layers.{d}.mlp.";
        if (c.isMoe(@intCast(i))) {
            const rt_d = try ctx.getDesc(m ++ "gate.weight", .{i});
            L.mlp = .{ .moe = .{
                .router = ctx.routerPack(rt_d, c.experts, D),
                .bias = try ctx.plainF32(m ++ "gate.e_score_correction_bias", .{i}),
                .sh_gate_up = try ctx.hint8Stack(D, m ++ "shared_experts.", &wts.gate_up, &.{ c.moe_inter, c.moe_inter }, .{i}),
                .sh_down = try ctx.hint8Single(m ++ "shared_experts.down_proj.weight", .{i}, D, c.moe_inter),
                .gate = try ctx.hint4Expert(i, "gate_proj", c.moe_inter, D, c.experts),
                .up = try ctx.hint4Expert(i, "up_proj", c.moe_inter, D, c.experts),
                .down = try ctx.hint4Expert(i, "down_proj", D, c.moe_inter, c.experts),
            } };
        } else {
            L.mlp = .{ .dense = .{
                .gate_up = try ctx.hint8Stack(D, m, &wts.gate_up, &.{ c.dense_inter, c.dense_inter }, .{i}),
                .down = try ctx.hint8Single(m ++ "down_proj.weight", .{i}, D, c.dense_inter),
            } };
        }
        w.layers[i] = L;
    }
}

pub fn loadWeights(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    dir: []const u8,
    c: *const cfg.Config,
    w: *wts.Weights,
    dry: bool,
) !void {
    if (c.tp != 1 or c.byRows() or c.own[1] - c.own[0] != c.experts) {
        std.log.err("glm sioq-hint: single-host Apple Silicon NAX loader (got tp={d})", .{c.tp});
        return error.UnsupportedWidth;
    }
    var ctx: ContainerCtx = .{ .dry = dry };
    var mapped_bytes: usize = 0;
    var ownership_transferred = false;
    defer {
        ctx.by_name.deinit(gpa);
        if (!ownership_transferred) {
            for (0..ctx.shard_count) |si| {
                if (ctx.bufs[si]) |b| b.deinit();
                if (ctx.maps[si]) |m| mtl.sioq_standby.release(m.mem);
            }
        }
    }

    ctx.maps[0] = try mapShardRWPrivate(dir, 0);
    ctx.shard_count = 1;
    ctx.hdr0 = try validateHeader(ctx.maps[0].?.mem[0..ctx.maps[0].?.file_len], 0);
    const kvp = headerKvProfile(&ctx.hdr0);
    ctx.has_damp_kv = if (kvp) |p| sioq.kvProfileHasDamp(p) else false;
    last_loaded_has_damp_kv = ctx.has_damp_kv;
    last_loaded_ver_major = ctx.hdr0.version_major;
    last_loaded_ver_minor = ctx.hdr0.version_minor;
    if (dir.len <= last_loaded_dir_buf.len) {
        @memcpy(last_loaded_dir_buf[0..dir.len], dir);
        last_loaded_dir_len = dir.len;
    } else {
        last_loaded_dir_len = 0;
    }
    mapped_bytes += ctx.maps[0].?.mem.len;

    const table_off: usize = @intCast(ctx.hdr0.tensor_table_offset);
    const table_bytes: usize = @as(usize, ctx.hdr0.tensor_count) * @sizeOf(sioq.TensorDesc);
    if (table_off + table_bytes > ctx.maps[0].?.file_len) return error.BadSioq;
    const descs_ptr: [*]const sioq.TensorDesc = @ptrCast(@alignCast(ctx.maps[0].?.mem.ptr + table_off));
    const descs = descs_ptr[0..ctx.hdr0.tensor_count];

    for (1..ctx.hdr0.shard_count) |si| {
        ctx.maps[si] = try mapShardRWPrivate(dir, @intCast(si));
        ctx.shard_count = @intCast(si + 1);
        const hs = try validateHeader(ctx.maps[si].?.mem[0..ctx.maps[si].?.file_len], @intCast(si));
        if (hs.shard_count != ctx.hdr0.shard_count) return error.BadSioq;
        mapped_bytes += ctx.maps[si].?.mem.len;
    }

    try ctx.by_name.ensureTotalCapacity(gpa, ctx.hdr0.tensor_count);
    for (descs) |*d| {
        if (d.shard_index >= ctx.shard_count) return error.BadSioq;
        ctx.by_name.putAssumeCapacity(d.nameSlice(), d);
    }

    // Pass 1 (dry): measure exact aux repack buffer size
    ctx.dry = true;
    ctx.aux.dry = true;
    try populateWeights(&ctx, c, w);
    const aux_need = std.mem.alignForward(usize, @max(ctx.aux.at, 4096), 16384);
    w.bytes = mapped_bytes + aux_need;
    w.has_sioq_hint = true;
    if (dry) return;

    // Pass 2 (live): wrap every 16 KiB-aligned mmap shard with MTLDevice.newBufferWithBytesNoCopy
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    for (0..ctx.shard_count) |si| {
        const m = ctx.maps[si].?;
        ctx.bufs[si] = try device.bufferNoCopy(@ptrCast(m.mem.ptr), m.mem.len, opts);
    }
    const aux_buf = try device.buffer(aux_need, opts);
    errdefer aux_buf.deinit();

    ctx.dry = false;
    ctx.aux = .{ .buf = aux_buf, .len = aux_need, .at = 0, .dry = false };
    try populateWeights(&ctx, c, w);

    try w.buffers.ensureUnusedCapacity(gpa, ctx.shard_count + 1);
    try w.tfq3_maps.ensureUnusedCapacity(gpa, ctx.shard_count);
    for (0..ctx.shard_count) |si| {
        w.buffers.appendAssumeCapacity(ctx.bufs[si].?);
        w.tfq3_maps.appendAssumeCapacity(.{ .bytes = ctx.maps[si].?.mem });
    }
    w.buffers.appendAssumeCapacity(aux_buf);
    ownership_transferred = true;

    if (!@import("builtin").is_test) {
        var standby_hits: usize = 0;
        for (0..ctx.shard_count) |si| {
            if (ctx.maps[si]) |m| if (m.standby_hit) {
                standby_hits += 1;
            };
        }
        std.log.info(
            "glm sioq-hint: SIOQ0001 v0.{d}.{d} zero-copy mmap {d} shards ({d:.2} GiB + {d:.1} MiB aux, {d} tensors, standby_hits={d}/{d}, damp_kv={}, weights_sha256={x})",
            .{
                ctx.hdr0.version_major,
                ctx.hdr0.version_minor,
                ctx.shard_count,
                @as(f64, @floatFromInt(mapped_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(aux_need)) / (1024.0 * 1024.0),
                ctx.hdr0.tensor_count,
                standby_hits,
                ctx.shard_count,
                ctx.has_damp_kv,
                ctx.hdr0.weights_sha256[0..8],
            },
        );
    }
}

// ============================================================================
// Metal 4.1 Direct-to-INT8 NAX & Decode Pipelines + Dispatchers
// ============================================================================

const FwhtArgs = extern struct { rows: u32, k: u32, ldx: u32, pad: u32 = 0 };
const HwideArgs = extern struct { rows: u32, k: u32, ldx: u32, rot_width: u32 };
const FwhtDualArgs = extern struct { rows0: u32, rows1: u32, k: u32, pad: u32 = 0 };
const MmArgs = extern struct { rows: i32, n: i32, k: i32, ldy: i32, experts: i32, topk: i32, lim: f32, pad: i32 = 0 };
const DecArgs = extern struct { rows: i32, n: i32, k: i32, ldo: i32, experts: i32, topk: i32, lim: f32, row_scale: i32 = 0 };
const StackArgs = extern struct {
    rows: i32,
    n_total: i32,
    k: i32,
    ldo: i32,
    nparts: i32,
    row_scale: i32 = 0,
    row_off: [6]i32,
    row_end: [6]i32,
};
const KvInt8Args = extern struct { stride: u32, heads: u32, rows: u32, k: u32, n: u32, per_head: u32, row_off: u32 };
const Hi6DecArgs = extern struct { rows: i32, n: i32, k: i32, ldo: i32, sm_g: i32, sm_u: i32, x_bf16: i32, pad: i32 = 0, lim: f32 = 0, pad2: i32 = 0 };
const Hi6MmArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, scale_mode: u32, a_per_blk: u32, pad0: u32 = 0, pad1: u32 = 0 };
const Bf16MmArgs = extern struct { rows: u32, n: u32, k: u32, ldx: u32, ldo: u32, lim: f32 = 0, pad0: u32 = 0, pad1: u32 = 0 };

pub const Pipes = struct {
    fwht_f32: mtl.Pipeline,
    fwht_f32_dual: mtl.Pipeline,
    fwht_quant_i8: mtl.Pipeline,
    hint8_mm_nax: mtl.Pipeline,
    hint4_gather_glu_32: mtl.Pipeline,
    hint4_gather_glu_64: mtl.Pipeline,
    hint4_gather_scatter_32: mtl.Pipeline,
    hint4_gather_scatter_64: mtl.Pipeline,
    hint8_decode_u4: mtl.Pipeline,
    hint8_stack6_decode_u4: mtl.Pipeline,
    hint8_glu_decode_u4: mtl.Pipeline,
    hint4_moe_glu_decode_2c: mtl.Pipeline,
    hint4_moe_glu_decode_64: mtl.Pipeline,
    hint4_moe_down_decode_2c: mtl.Pipeline,
    hint4_moe_down_decode_64: mtl.Pipeline,
    int8_embed: mtl.Pipeline,
    absorb_int8: mtl.Pipeline,
    unabsorb_int8: mtl.Pipeline,
    absorb_nax_int8: mtl.Pipeline,
    unabsorb_nax_int8: mtl.Pipeline,
    // SiOQ v0.9.0 zero-drain NAX & POP25 pipelines
    act_rot_h128_i8_tok: mtl.Pipeline,
    act_rot_hwide_f32: mtl.Pipeline,
    act_rot_hwide_i8_tok: mtl.Pipeline,
    hi8_prefill_row: mtl.Pipeline,
    moe_hi4_glu_row_32: mtl.Pipeline,
    moe_hi4_glu_row_64: mtl.Pipeline,
    moe_hi4_down_row_32: mtl.Pipeline,
    moe_hi4_down_row_64: mtl.Pipeline,
    pop25_decode: mtl.Pipeline,
    dynamoe_glu_decode_2c: mtl.Pipeline,
    dynamoe_down_decode_2c: mtl.Pipeline,
    // SiOQ v0.9.3 HSQ4-Unif-G8 & HSQ4-Gauss-G16 MoE decode & zero-drain NAX prefill pipelines
    hsq4_g8_moe_glu_decode_2c: mtl.Pipeline,
    hsq4_g8_moe_glu_decode_64: mtl.Pipeline,
    hsq4_g8_moe_down_decode_2c: mtl.Pipeline,
    hsq4_g8_moe_down_decode_64: mtl.Pipeline,
    hsq4_g16_moe_glu_decode_2c: mtl.Pipeline,
    hsq4_g16_moe_glu_decode_64: mtl.Pipeline,
    hsq4_g16_moe_down_decode_2c: mtl.Pipeline,
    hsq4_g16_moe_down_decode_64: mtl.Pipeline,
    moe_hsq4_g8_glu_row_32: mtl.Pipeline,
    moe_hsq4_g8_glu_row_64: mtl.Pipeline,
    moe_hsq4_g8_down_row_32: mtl.Pipeline,
    moe_hsq4_g8_down_row_64: mtl.Pipeline,
    moe_hsq4_g16_glu_row_32: mtl.Pipeline,
    moe_hsq4_g16_glu_row_64: mtl.Pipeline,
    moe_hsq4_g16_down_row_32: mtl.Pipeline,
    moe_hsq4_g16_down_row_64: mtl.Pipeline,
    // SiOQ v0.9.8 HI6 + 64B int8 LUT & lossless BF16 embed/kv_b pipelines
    act_quant_i8_blk128: mtl.Pipeline,
    hi6_decode_u4: mtl.Pipeline,
    hi6_glu_decode_u4: mtl.Pipeline,
    hi6_mm_nax: mtl.Pipeline,
    bf16_embed: mtl.Pipeline,
    absorb_bf16: mtl.Pipeline,
    unabsorb_bf16: mtl.Pipeline,
    bf16_mm: mtl.Pipeline,
    bf16_glu_mm: mtl.Pipeline,
    has_damp_kv: bool = false,
    dynamoe: ?*MetalDynaMoe = null,
    kda_hint8: ?[2]mtl.Pipeline = null,
    signs_buf: mtl.Buffer,
    xrot_f32: mtl.Buffer,
    act_i8: mtl.Buffer,
    act_sc: mtl.Buffer,
    hash: u64,

    pub fn init(device: mtl.Device) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const src = sources.glm_hint;
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const names = [_][:0]const u8{
            "glm_hint_fwht_f32",
            "glm_hint_fwht_f32_dual",
            "glm_hint_fwht_quant_i8",
            "glm_hint8_mm_nax",
            "glm_hint4_gather_glu_nax_32",
            "glm_hint4_gather_glu_nax_64",
            "glm_hint4_gather_scatter_nax_32",
            "glm_hint4_gather_scatter_nax_64",
            "glm_hint8_decode_u4",
            "glm_hint8_stack6_decode_u4",
            "glm_hint8_glu_decode_u4",
            "glm_hint4_moe_glu_decode_2c",
            "glm_hint4_moe_glu_decode_64",
            "glm_hint4_moe_down_decode_2c",
            "glm_hint4_moe_down_decode_64",
            "glm_int8_embed",
            "glm_absorb_int8_g128",
            "glm_unabsorb_int8_g128",
            "glm_absorb_nax_int8_g128",
            "glm_unabsorb_nax_int8_g128",
            "k_sioq_act_rot_h128_i8_tok",
            "k_sioq_act_rot_hwide_f32",
            "k_sioq_act_rot_hwide_i8_tok",
            "k_sioq_hi8_prefill_row",
            "k_sioq_moe_hi4_gather_glu_row_32",
            "k_sioq_moe_hi4_gather_glu_row_64",
            "k_sioq_moe_hi4_gather_scatter_row_32",
            "k_sioq_moe_hi4_gather_scatter_row_64",
            "k_sioq_pop25_decode",
            "glm_hint4_dynamoe_glu_decode_2c",
            "glm_hint4_dynamoe_down_decode_2c",
            "glm_hsq4_g8_moe_glu_decode_2c",
            "glm_hsq4_g8_moe_glu_decode_64",
            "glm_hsq4_g8_moe_down_decode_2c",
            "glm_hsq4_g8_moe_down_decode_64",
            "glm_hsq4_g16_moe_glu_decode_2c",
            "glm_hsq4_g16_moe_glu_decode_64",
            "glm_hsq4_g16_moe_down_decode_2c",
            "glm_hsq4_g16_moe_down_decode_64",
            "k_sioq_moe_hsq4_g8_gather_glu_row_32",
            "k_sioq_moe_hsq4_g8_gather_glu_row_64",
            "k_sioq_moe_hsq4_g8_gather_scatter_row_32",
            "k_sioq_moe_hsq4_g8_gather_scatter_row_64",
            "k_sioq_moe_hsq4_g16_gather_glu_row_32",
            "k_sioq_moe_hsq4_g16_gather_glu_row_64",
            "k_sioq_moe_hsq4_g16_gather_scatter_row_32",
            "k_sioq_moe_hsq4_g16_gather_scatter_row_64",
            "k_sioq_act_quant_i8_blk128",
            "glm_hi6_decode_u4",
            "glm_hi6_glu_decode_u4",
            "glm_hi6_mm_nax",
            "glm_bf16_embed",
            "glm_absorb_bf16",
            "glm_unabsorb_bf16",
            "glm_bf16_mm",
            "glm_bf16_glu_mm",
        };
        var made: [names.len]mtl.Pipeline = undefined;
        var built: usize = 0;
        errdefer for (made[0..built]) |p| p.deinit();
        for (names, 0..) |nm, i| {
            made[i] = try mtl.Pipeline.init(device, lib, nm, false);
            built += 1;
        }

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const signs_buf = try device.buffer(MAX_K, opts);
        errdefer signs_buf.deinit();
        const use_v098_signs = last_loaded_ver_major == 9 and last_loaded_ver_minor >= 8;
        if (use_v098_signs) {
            fillSplitMixSignsV098(SEED_RIGHT, signs_buf.slice(i8, MAX_K));
        } else {
            fillSplitMixSigns(SEED_RIGHT, signs_buf.slice(i8, MAX_K));
        }
        if (!@import("builtin").is_test) {
            std.log.info("glm sioq-hint: signs={s} (pack v0.{d}.{d})", .{
                if (use_v098_signs) "v098_64b" else "legacy_1b",
                last_loaded_ver_major,
                last_loaded_ver_minor,
            });
        }

        const xrot_f32 = try device.buffer(XROT_F32_BYTES, opts);
        errdefer xrot_f32.deinit();
        const act_i8 = try device.buffer(ACT_I8_BYTES, opts);
        errdefer act_i8.deinit();
        const act_sc = try device.buffer(ACT_SC_BYTES, opts);
        errdefer act_sc.deinit();

        return .{
            .fwht_f32 = made[0],
            .fwht_f32_dual = made[1],
            .fwht_quant_i8 = made[2],
            .hint8_mm_nax = made[3],
            .hint4_gather_glu_32 = made[4],
            .hint4_gather_glu_64 = made[5],
            .hint4_gather_scatter_32 = made[6],
            .hint4_gather_scatter_64 = made[7],
            .hint8_decode_u4 = made[8],
            .hint8_stack6_decode_u4 = made[9],
            .hint8_glu_decode_u4 = made[10],
            .hint4_moe_glu_decode_2c = made[11],
            .hint4_moe_glu_decode_64 = made[12],
            .hint4_moe_down_decode_2c = made[13],
            .hint4_moe_down_decode_64 = made[14],
            .int8_embed = made[15],
            .absorb_int8 = made[16],
            .unabsorb_int8 = made[17],
            .absorb_nax_int8 = made[18],
            .unabsorb_nax_int8 = made[19],
            .act_rot_h128_i8_tok = made[20],
            .act_rot_hwide_f32 = made[21],
            .act_rot_hwide_i8_tok = made[22],
            .hi8_prefill_row = made[23],
            .moe_hi4_glu_row_32 = made[24],
            .moe_hi4_glu_row_64 = made[25],
            .moe_hi4_down_row_32 = made[26],
            .moe_hi4_down_row_64 = made[27],
            .pop25_decode = made[28],
            .dynamoe_glu_decode_2c = made[29],
            .dynamoe_down_decode_2c = made[30],
            .hsq4_g8_moe_glu_decode_2c = made[31],
            .hsq4_g8_moe_glu_decode_64 = made[32],
            .hsq4_g8_moe_down_decode_2c = made[33],
            .hsq4_g8_moe_down_decode_64 = made[34],
            .hsq4_g16_moe_glu_decode_2c = made[35],
            .hsq4_g16_moe_glu_decode_64 = made[36],
            .hsq4_g16_moe_down_decode_2c = made[37],
            .hsq4_g16_moe_down_decode_64 = made[38],
            .moe_hsq4_g8_glu_row_32 = made[39],
            .moe_hsq4_g8_glu_row_64 = made[40],
            .moe_hsq4_g8_down_row_32 = made[41],
            .moe_hsq4_g8_down_row_64 = made[42],
            .moe_hsq4_g16_glu_row_32 = made[43],
            .moe_hsq4_g16_glu_row_64 = made[44],
            .moe_hsq4_g16_down_row_32 = made[45],
            .moe_hsq4_g16_down_row_64 = made[46],
            .act_quant_i8_blk128 = made[47],
            .hi6_decode_u4 = made[48],
            .hi6_glu_decode_u4 = made[49],
            .hi6_mm_nax = made[50],
            .bf16_embed = made[51],
            .absorb_bf16 = made[52],
            .unabsorb_bf16 = made[53],
            .bf16_mm = made[54],
            .bf16_glu_mm = made[55],
            .has_damp_kv = last_loaded_has_damp_kv,
            .dynamoe = MetalDynaMoe.initAuto(
                std.heap.c_allocator,
                device,
                if (last_loaded_dir_len > 0) last_loaded_dir_buf[0..last_loaded_dir_len] else null,
            ) catch |err| blk: {
                std.log.warn("sioq-dynamoe metal: disabled ({})", .{err});
                break :blk null;
            },
            .kda_hint8 = null,
            .signs_buf = signs_buf,
            .xrot_f32 = xrot_f32,
            .act_i8 = act_i8,
            .act_sc = act_sc,
            .hash = std.hash.Wyhash.hash(0x510C0009, src),
        };
    }

    pub fn deinit(p: *Pipes) void {
        p.fwht_f32.deinit();
        p.fwht_f32_dual.deinit();
        p.fwht_quant_i8.deinit();
        p.hint8_mm_nax.deinit();
        p.hint4_gather_glu_32.deinit();
        p.hint4_gather_glu_64.deinit();
        p.hint4_gather_scatter_32.deinit();
        p.hint4_gather_scatter_64.deinit();
        p.hint8_decode_u4.deinit();
        p.hint8_stack6_decode_u4.deinit();
        p.hint8_glu_decode_u4.deinit();
        p.hint4_moe_glu_decode_2c.deinit();
        p.hint4_moe_glu_decode_64.deinit();
        p.hint4_moe_down_decode_2c.deinit();
        p.hint4_moe_down_decode_64.deinit();
        p.int8_embed.deinit();
        p.absorb_int8.deinit();
        p.unabsorb_int8.deinit();
        p.absorb_nax_int8.deinit();
        p.unabsorb_nax_int8.deinit();
        p.act_rot_h128_i8_tok.deinit();
        p.act_rot_hwide_f32.deinit();
        p.act_rot_hwide_i8_tok.deinit();
        p.hi8_prefill_row.deinit();
        p.moe_hi4_glu_row_32.deinit();
        p.moe_hi4_glu_row_64.deinit();
        p.moe_hi4_down_row_32.deinit();
        p.moe_hi4_down_row_64.deinit();
        p.pop25_decode.deinit();
        p.dynamoe_glu_decode_2c.deinit();
        p.dynamoe_down_decode_2c.deinit();
        p.hsq4_g8_moe_glu_decode_2c.deinit();
        p.hsq4_g8_moe_glu_decode_64.deinit();
        p.hsq4_g8_moe_down_decode_2c.deinit();
        p.hsq4_g8_moe_down_decode_64.deinit();
        p.hsq4_g16_moe_glu_decode_2c.deinit();
        p.hsq4_g16_moe_glu_decode_64.deinit();
        p.hsq4_g16_moe_down_decode_2c.deinit();
        p.hsq4_g16_moe_down_decode_64.deinit();
        p.moe_hsq4_g8_glu_row_32.deinit();
        p.moe_hsq4_g8_glu_row_64.deinit();
        p.moe_hsq4_g8_down_row_32.deinit();
        p.moe_hsq4_g8_down_row_64.deinit();
        p.moe_hsq4_g16_glu_row_32.deinit();
        p.moe_hsq4_g16_glu_row_64.deinit();
        p.moe_hsq4_g16_down_row_32.deinit();
        p.moe_hsq4_g16_down_row_64.deinit();
        p.act_quant_i8_blk128.deinit();
        p.hi6_decode_u4.deinit();
        p.hi6_glu_decode_u4.deinit();
        p.hi6_mm_nax.deinit();
        p.bf16_embed.deinit();
        p.absorb_bf16.deinit();
        p.unabsorb_bf16.deinit();
        p.bf16_mm.deinit();
        p.bf16_glu_mm.deinit();
        if (p.dynamoe) |dm| dm.deinit();
        if (p.kda_hint8) |kp| for (kp) |x| x.deinit();
        p.signs_buf.deinit();
        p.xrot_f32.deinit();
        p.act_i8.deinit();
        p.act_sc.deinit();
    }
};

fn bind(e: mtl.ComputeEncoder, first: usize, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, first + i);
}

fn fwhtF32At(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, dst_off: usize, rows: u32, k: u32, ldx: u32) void {
    e.setPipeline(p.fwht_f32);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(p.signs_buf, 0, 1);
    e.setBuffer(p.xrot_f32, dst_off, 2);
    e.setValue(FwhtArgs{ .rows = rows, .k = k, .ldx = ldx }, 3);
    e.dispatchGroups(mtl.Size.of(k / 128, rows, 1), mtl.Size.of(32, 1, 1));
}

fn fwhtF32(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, rows: u32, k: u32, ldx: u32) void {
    fwhtF32At(p, e, in, 0, rows, k, ldx);
}

fn fwhtF32Dual(p: *const Pipes, e: mtl.ComputeEncoder, x0: Ref, rows0: u32, x1: Ref, rows1: u32, dst1_off: usize, k: u32) void {
    e.setPipeline(p.fwht_f32_dual);
    e.setBuffer(x0.buf, x0.off, 0);
    e.setBuffer(x1.buf, x1.off, 1);
    e.setBuffer(p.signs_buf, 0, 2);
    e.setBuffer(p.xrot_f32, 0, 3);
    e.setBuffer(p.xrot_f32, dst1_off, 4);
    e.setValue(FwhtDualArgs{ .rows0 = rows0, .rows1 = rows1, .k = k }, 5);
    e.dispatchGroups(mtl.Size.of(k / 128, rows0 + rows1, 1), mtl.Size.of(32, 1, 1));
}

fn fwhtQuantI8(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, rows: u32, k: u32, ldx: u32) void {
    e.setPipeline(p.fwht_quant_i8);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(p.signs_buf, 0, 1);
    e.setBuffer(p.act_i8, 0, 2);
    e.setBuffer(p.act_sc, 0, 3);
    e.setValue(FwhtArgs{ .rows = rows, .k = k, .ldx = ldx }, 4);
    e.dispatchGroups(mtl.Size.of(k / 128, rows, 1), mtl.Size.of(32, 1, 1));
}

fn actRotH128I8Tok(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, rows: u32, k: u32, ldx: u32) void {
    e.setPipeline(p.act_rot_h128_i8_tok);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(p.signs_buf, 0, 1);
    e.setBuffer(p.act_i8, 0, 2);
    e.setBuffer(p.act_sc, 0, 3);
    e.setValue(FwhtArgs{ .rows = rows, .k = k, .ldx = ldx }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn actRotHwideF32(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, rows: u32, k: u32, ldx: u32) void {
    e.setPipeline(p.act_rot_hwide_f32);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(p.signs_buf, 0, 1);
    e.setBuffer(p.xrot_f32, 0, 2);
    e.setValue(HwideArgs{ .rows = rows, .k = k, .ldx = ldx, .rot_width = rotWideWidth(k) }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn actRotHwideI8Tok(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, rows: u32, k: u32, ldx: u32) void {
    e.setPipeline(p.act_rot_hwide_i8_tok);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(p.signs_buf, 0, 1);
    e.setBuffer(p.act_i8, 0, 2);
    e.setBuffer(p.act_sc, 0, 3);
    e.setValue(HwideArgs{ .rows = rows, .k = k, .ldx = ldx, .rot_width = rotWideWidth(k) }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn hi8PrefillRowRun(p: *const Pipes, e: mtl.ComputeEncoder, w: Ref, s: Ref, out: Ref, rows: u32, n: u32, k: u32, ldy: u32) void {
    const T: u32 = (rows + 63) / 64;
    const NC: u32 = (n + 63) / 64;
    e.setPipeline(p.hi8_prefill_row);
    e.setBuffer(p.act_i8, 0, 0);
    e.setBuffer(p.act_sc, 0, 1);
    e.setBuffer(w.buf, w.off, 2);
    e.setBuffer(s.buf, s.off, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setValue(MmArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(ldy), .experts = 1, .topk = 1, .lim = 0 }, 5);
    e.dispatchGroups(mtl.Size.of(T * NC, 1, 1), mtl.Size.of(128, 1, 1));
}

fn hint8DecodeRun(p: *const Pipes, e: mtl.ComputeEncoder, w: Ref, s: Ref, out: Ref, rows: u32, n: u32, k: u32, ldo: u32, row_scale: i32) void {
    e.setPipeline(p.hint8_decode_u4);
    e.setBuffer(p.xrot_f32, 0, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.setValue(DecArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldo = @intCast(ldo), .experts = 1, .topk = 1, .lim = 0, .row_scale = row_scale }, 4);
    e.dispatchGroups(mtl.Size.of((n + 3) / 4, 1, 1), mtl.Size.of(64, 1, 1));
}

fn hint8MmNaxRun(p: *const Pipes, e: mtl.ComputeEncoder, w: Ref, s: Ref, out: Ref, rows: u32, n: u32, k: u32, ldy: u32) void {
    const T: u32 = (rows + 63) / 64;
    const NC: u32 = (n + 63) / 64;
    e.setPipeline(p.hint8_mm_nax);
    e.setBuffer(p.act_i8, 0, 0);
    e.setBuffer(p.act_sc, 0, 1);
    e.setBuffer(w.buf, w.off, 2);
    e.setBuffer(s.buf, s.off, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setValue(MmArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(ldy), .experts = 1, .topk = 1, .lim = 0 }, 5);
    e.dispatchGroups(mtl.Size.of(T * NC, 1, 1), mtl.Size.of(128, 1, 1));
}

fn actQuantI8Blk128(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, rows: u32, k: u32, ldx: u32) void {
    e.setPipeline(p.act_quant_i8_blk128);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(p.act_i8, 0, 1);
    e.setBuffer(p.act_sc, 0, 2);
    e.setValue(FwhtArgs{ .rows = rows, .k = k, .ldx = ldx }, 3);
    e.dispatchGroups(mtl.Size.of(k / 128, rows, 1), mtl.Size.of(32, 1, 1));
}

fn hi6DecodeRun(p: *const Pipes, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, out: Ref, rows: u32, n: u32, k: u32, ldo: u32, sm: u32, x_bf16: i32) void {
    e.setPipeline(p.hi6_decode_u4);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.setValue(Hi6DecArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldo = @intCast(ldo), .sm_g = @intCast(sm), .sm_u = 0, .x_bf16 = x_bf16 }, 4);
    e.dispatchGroups(mtl.Size.of((n + 3) / 4, 1, 1), mtl.Size.of(64, 1, 1));
}

fn hi6GluDecodeRun(p: *const Pipes, e: mtl.ComputeEncoder, xrot: Ref, wg: Ref, sg: Ref, wu: Ref, su: Ref, out: Ref, rows: u32, n: u32, k: u32, sm_g: u32, sm_u: u32, lim: f32) void {
    e.setPipeline(p.hi6_glu_decode_u4);
    e.setBuffer(xrot.buf, xrot.off, 0);
    e.setBuffer(wg.buf, wg.off, 1);
    e.setBuffer(sg.buf, sg.off, 2);
    e.setBuffer(wu.buf, wu.off, 3);
    e.setBuffer(su.buf, su.off, 4);
    e.setBuffer(out.buf, out.off, 5);
    e.setValue(Hi6DecArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .ldo = @intCast(n), .sm_g = @intCast(sm_g), .sm_u = @intCast(sm_u), .x_bf16 = 0, .lim = lim }, 6);
    e.dispatchGroups(mtl.Size.of((n + 1) / 2, 1, 1), mtl.Size.of(64, 1, 1));
}

fn hi6MmNaxRun(p: *const Pipes, e: mtl.ComputeEncoder, w: Ref, s: Ref, out: Ref, rows: u32, n: u32, k: u32, ldy: u32, sm: u32, a_per_blk: u32) void {
    e.setPipeline(p.hi6_mm_nax);
    e.setBuffer(p.act_i8, 0, 0);
    e.setBuffer(p.act_sc, 0, 1);
    e.setBuffer(w.buf, w.off, 2);
    e.setBuffer(s.buf, s.off, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setValue(Hi6MmArgs{ .rows = rows, .n = n, .k = k, .ldy = ldy, .scale_mode = sm, .a_per_blk = a_per_blk }, 5);
    e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
}

fn bf16MmRun(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, w: Ref, out: Ref, rows: u32, n: u32, k: u32, ldx: u32, ldo: u32) void {
    e.setPipeline(p.bf16_mm);
    bind(e, 0, .{ in, w, out });
    e.setValue(Bf16MmArgs{ .rows = rows, .n = n, .k = k, .ldx = ldx, .ldo = ldo }, 3);
    e.dispatchGroups(mtl.Size.of((n + 3) / 4, (rows + 3) / 4, 1), mtl.Size.of(32, 4, 1));
}

fn bf16GluMmRun(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, wg: Ref, wu: Ref, out: Ref, rows: u32, n: u32, k: u32, ldx: u32, ldo: u32, lim: f32) void {
    e.setPipeline(p.bf16_glu_mm);
    bind(e, 0, .{ in, wg, wu, out });
    e.setValue(Bf16MmArgs{ .rows = rows, .n = n, .k = k, .ldx = ldx, .ldo = ldo, .lim = lim }, 4);
    e.dispatchGroups(mtl.Size.of((n + 1) / 2, (rows + 3) / 4, 1), mtl.Size.of(32, 4, 1));
}

fn groupRot(group: u16) u32 {
    if (isHi6Group(group)) return hi6Rotation(group);
    if (group == HI8_HWIDE_GROUP) return ROT_HWIDE;
    if (group == INT8_UNROT_GROUP or group == BF16_PLAIN_GROUP) return ROT_NONE;
    return ROT_H128;
}

/// Decode dense projection for HINT8 / HI8_ROW / HI8_HWIDE / HI6 / HI6_LUT64 / BF16_PLAIN.
pub fn denseDecode(p: *const Pipes, e: mtl.ComputeEncoder, q: Affine, in: Ref, ldx: u32, out: Ref, ldo: u32, rows: u32) void {
    std.debug.assert(rows <= 16);
    const nparts: usize = @as(usize, q.more) + 1;
    var any_sep = false;
    for (0..nparts) |i| {
        const g = q.run(i).group;
        if (isHi6Group(g) or g == BF16_PLAIN_GROUP) any_sep = true;
    }
    if (any_sep) {
        const xrot_ref: Ref = .{ .buf = p.xrot_f32, .off = 0 };
        var cur_rot: u32 = 99;
        for (0..nparts) |i| {
            const r = q.run(i);
            const n_use: u32 = if (nparts == 1) q.n else r.n;
            const part_out = out.at(@as(usize, r.row) * 2);
            if (r.group == BF16_PLAIN_GROUP) {
                bf16MmRun(p, e, in, r.w, part_out, rows, n_use, q.k, ldx, ldo);
                continue;
            }
            const rot = groupRot(r.group);
            if (rot != ROT_NONE and rot != cur_rot) {
                if (rot == ROT_HWIDE) actRotHwideF32(p, e, in, rows, q.k, ldx) else fwhtF32(p, e, in, rows, q.k, ldx);
                cur_rot = rot;
            }
            if (isHi6Group(r.group)) {
                const use_bf16: i32 = if (rot == ROT_NONE) 1 else 0;
                const x_ref = if (rot == ROT_NONE) in else xrot_ref;
                std.debug.assert(rot != ROT_NONE or ldx == q.k);
                hi6DecodeRun(p, e, x_ref, r.w, r.s, part_out, rows, n_use, q.k, ldo, hi6ScaleMode(r.group), use_bf16);
            } else {
                const row_scale: i32 = if (r.group == HI8_ROW_GROUP or r.group == HI8_HWIDE_GROUP) 1 else 0;
                hint8DecodeRun(p, e, r.w, r.s, part_out, rows, n_use, q.k, ldo, row_scale);
            }
        }
        return;
    }
    const row_scale: i32 = if (q.group == HI8_ROW_GROUP or q.group == HI8_HWIDE_GROUP) 1 else 0;
    if (q.group == HI8_HWIDE_GROUP) {
        actRotHwideF32(p, e, in, rows, q.k, ldx);
    } else {
        fwhtF32(p, e, in, rows, q.k, ldx);
    }
    if (nparts == 1) {
        return hint8DecodeRun(p, e, q.w, q.s, out, rows, q.n, q.k, ldo, row_scale);
    }
    if (nparts <= 6) {
        var sa: StackArgs = .{
            .rows = @intCast(rows),
            .n_total = @intCast(q.n),
            .k = @intCast(q.k),
            .ldo = @intCast(ldo),
            .nparts = @intCast(nparts),
            .row_scale = row_scale,
            .row_off = @splat(0),
            .row_end = @splat(0),
        };
        e.setPipeline(p.hint8_stack6_decode_u4);
        e.setBuffer(p.xrot_f32, 0, 0);
        const r0 = q.run(0);
        for (0..6) |i| {
            const r = if (i < nparts) q.run(i) else r0;
            e.setBuffer(r.w.buf, r.w.off, 1 + i * 2);
            e.setBuffer(r.s.buf, r.s.off, 2 + i * 2);
            if (i < nparts) {
                sa.row_off[i] = @intCast(r.row);
                sa.row_end[i] = @intCast(r.row + r.n);
            }
        }
        e.setBuffer(out.buf, out.off, 13);
        e.setValue(sa, 14);
        e.dispatchGroups(mtl.Size.of((q.n + 3) / 4, 1, 1), mtl.Size.of(64, 1, 1));
        return;
    }
    for (0..nparts) |i| {
        const r = q.run(i);
        hint8DecodeRun(p, e, r.w, r.s, out.at(@as(usize, r.row) * 2), rows, r.n, q.k, ldo, row_scale);
    }
}

/// Fused HINT8_G128 / HI8_ROW / HI6 Gate + Up + Clipped SwiGLU decode (Dense MLP).
pub fn denseGluDecode(p: *const Pipes, e: mtl.ComputeEncoder, gu: Affine, in: Ref, out: Ref, n: u32, rows: u32, lim: f32) void {
    std.debug.assert(gu.more == 1 and rows <= 16);
    const rg = gu.run(0);
    const ru = gu.run(1);
    if (rg.group == BF16_PLAIN_GROUP and ru.group == BF16_PLAIN_GROUP) {
        bf16GluMmRun(p, e, in, rg.w, ru.w, out, rows, n, gu.k, gu.k, n, lim);
        return;
    }
    if (isHi6Group(rg.group) or isHi6Group(ru.group)) {
        std.debug.assert(isHi6Group(rg.group) and isHi6Group(ru.group));
        const rot_g = hi6Rotation(rg.group);
        std.debug.assert(rot_g == hi6Rotation(ru.group) and rot_g != ROT_NONE);
        if (rot_g == ROT_HWIDE) actRotHwideF32(p, e, in, rows, gu.k, gu.k) else fwhtF32(p, e, in, rows, gu.k, gu.k);
        hi6GluDecodeRun(p, e, .{ .buf = p.xrot_f32, .off = 0 }, rg.w, rg.s, ru.w, ru.s, out, rows, n, gu.k, hi6ScaleMode(rg.group), hi6ScaleMode(ru.group), lim);
        return;
    }
    const row_scale: i32 = if (gu.group == HI8_ROW_GROUP or gu.group == HI8_HWIDE_GROUP) 1 else 0;
    fwhtF32(p, e, in, rows, gu.k, gu.k);
    e.setPipeline(p.hint8_glu_decode_u4);
    e.setBuffer(p.xrot_f32, 0, 0);
    e.setBuffer(rg.w.buf, rg.w.off, 1);
    e.setBuffer(rg.s.buf, rg.s.off, 2);
    e.setBuffer(ru.w.buf, ru.w.off, 3);
    e.setBuffer(ru.s.buf, ru.s.off, 4);
    e.setBuffer(out.buf, out.off, 5);
    e.setValue(DecArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(gu.k), .ldo = @intCast(n), .experts = 1, .topk = 1, .lim = lim, .row_scale = row_scale }, 6);
    e.dispatchGroups(mtl.Size.of((n + 1) / 2, 1, 1), mtl.Size.of(64, 1, 1));
}

/// Prefill dense projection for HI8_G128 (v0.8), HI8_ROW/HI8_HWIDE (v0.9), HI6/HI6_LUT64 (v0.9.8), or BF16_PLAIN via Metal 4.1 NAX.
pub fn densePrefill(p: *const Pipes, e: mtl.ComputeEncoder, q: Affine, in: Ref, ldx: u32, out: Ref, ldo: u32, rows: u32) void {
    if (rows <= 16) return denseDecode(p, e, q, in, ldx, out, ldo, rows);
    var all_bf16 = true;
    for (0..@as(usize, q.more) + 1) |i| {
        if (q.run(i).group != BF16_PLAIN_GROUP) all_bf16 = false;
    }
    if (all_bf16) {
        for (0..@as(usize, q.more) + 1) |i| {
            const r = q.run(i);
            const n_use: u32 = if (q.more == 0) q.n else r.n;
            bf16MmRun(p, e, in, r.w, out.at(@as(usize, r.row) * 2), rows, n_use, q.k, ldx, ldo);
        }
        return;
    }
    const max_chunk: u32 = @intCast(@min(ACT_I8_BYTES / q.k, ACT_SC_BYTES / (4 * (q.k / 128))));
    var row0: u32 = 0;
    while (row0 < rows) {
        const nb = @min(max_chunk, rows - row0);
        const in_off = in.at(@as(usize, row0) * ldx * 2);
        const out_off = out.at(@as(usize, row0) * ldo * 2);
        var last_mode: u32 = 99;
        for (0..@as(usize, q.more) + 1) |i| {
            const r = q.run(i);
            const n_use: u32 = if (q.more == 0) q.n else r.n;
            const part_out = out_off.at(@as(usize, r.row) * 2);
            if (r.group == BF16_PLAIN_GROUP) {
                bf16MmRun(p, e, in_off, r.w, part_out, nb, n_use, q.k, ldx, ldo);
            } else if (isHi6Group(r.group)) {
                const rot = hi6Rotation(r.group);
                const qmode: u32 = switch (rot) {
                    ROT_NONE => 3, // unrotated per-128-block
                    ROT_HWIDE => 2, // hwide per-token
                    else => 0, // h128 per-128-block
                };
                if (qmode != last_mode) {
                    switch (qmode) {
                        3 => actQuantI8Blk128(p, e, in_off, nb, q.k, ldx),
                        2 => actRotHwideI8Tok(p, e, in_off, nb, q.k, ldx),
                        else => fwhtQuantI8(p, e, in_off, nb, q.k, ldx),
                    }
                    last_mode = qmode;
                }
                const a_per_blk: u32 = if (qmode == 2) 0 else 1;
                hi6MmNaxRun(p, e, r.w, r.s, part_out, nb, n_use, q.k, ldo, hi6ScaleMode(r.group), a_per_blk);
            } else if (r.group == HI8_HWIDE_GROUP) {
                if (last_mode != 2) {
                    actRotHwideI8Tok(p, e, in_off, nb, q.k, ldx);
                    last_mode = 2;
                }
                hi8PrefillRowRun(p, e, r.w, r.s, part_out, nb, n_use, q.k, ldo);
            } else if (r.group == HI8_ROW_GROUP) {
                if (last_mode != 1) {
                    actRotH128I8Tok(p, e, in_off, nb, q.k, ldx);
                    last_mode = 1;
                }
                hi8PrefillRowRun(p, e, r.w, r.s, part_out, nb, n_use, q.k, ldo);
            } else {
                if (last_mode != 0) {
                    fwhtQuantI8(p, e, in_off, nb, q.k, ldx);
                    last_mode = 0;
                }
                hint8MmNaxRun(p, e, r.w, r.s, part_out, nb, n_use, q.k, ldo);
            }
        }
        row0 += nb;
    }
}

/// Decode MoE block for HINT4_U4_LINEAR routed experts + HINT8_G128 shared expert (M = 1..16).
pub fn moeDecode(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    w: *const wts.Moe,
    x_in: Ref,
    pick: Ref,
    uids: Ref,
    umem: Ref,
    ucount: Ref,
    act: Ref,
    acts: Ref,
    ye: Ref,
    ys: Ref,
    rows: u32,
    topk: u32,
    experts: u32,
    lim: f32,
) void {
    std.debug.assert(rows <= 16);
    const D = w.gate.k;
    const N = w.gate.n;
    const slots = rows * topk;
    const id_buf = if (rows == 1) pick else uids;

    // 1. ONE FWHT128(x_in) serves BOTH shared expert gate/up AND all routed experts gate/up!
    fwhtF32(p, e, x_in, rows, D, D);

    // 1b. FUSED Routed (HINT4_U4_LINEAR / HI4_ROW_U4) + Shared (HINT8_G128 / HI8_ROW) Gate+Up+SwiGLU in ONE dispatch!
    const rg = w.sh_gate_up.run(0);
    const ru = w.sh_gate_up.run(1);
    const shared_hi6_gu = isHi6Group(rg.group) or isHi6Group(ru.group);
    const shared_bf16_gu = rg.group == BF16_PLAIN_GROUP or ru.group == BF16_PLAIN_GROUP;
    const shared_sep_gu = shared_hi6_gu or shared_bf16_gu;
    const shared_hi6_dn = isHi6(w.sh_down);
    const shared_bf16_dn = isBf16Plain(w.sh_down);
    const shared_sep_dn = shared_hi6_dn or shared_bf16_dn;
    const small_m = rows <= 4;
    const dm_layer: ?usize = if (small_m and !shared_sep_gu and !shared_sep_dn and p.dynamoe != null) p.dynamoe.?.resolveLayer(@intFromPtr(w.gate.w.buf.id) ^ w.gate.w.off) else null;
    if (dm_layer) |li| {
        const dm = p.dynamoe.?;
        if (li == 0) dm.maybeAdaptOnLayer0();
        const gu_rs: i32 = (if (w.gate.group == HI4_ROW_GROUP or isHsq4(w.gate)) @as(i32, 1) else 0) |
            (if (w.sh_gate_up.group == HI8_ROW_GROUP or w.sh_gate_up.group == HI8_HWIDE_GROUP) @as(i32, 2) else 0) |
            (if (dm.hot_row_scale) @as(i32, 4) else 0) |
            (if (dm.hot_plus2b) @as(i32, 8) else 0) |
            (hsq4Mode(w.gate.group) << 4);
        const map_off = li * dm.n_experts * 4;
        e.setPipeline(p.dynamoe_glu_decode_2c);
        e.setBuffer(p.xrot_f32, 0, 0);
        bind(e, 1, .{ w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, id_buf, umem, ucount, act, rg.w, rg.s, ru.w, ru.s, acts });
        e.setValue(DecArgs{ .rows = @intCast(rows), .n = @intCast(N), .k = @intCast(D), .ldo = @intCast(N), .experts = @intCast(experts), .topk = @intCast(topk), .lim = lim, .row_scale = gu_rs }, 16);
        e.setBuffer(dm.buf_hot_map, map_off, 17);
        e.setBuffer(dm.buf_hwg, 0, 18);
        e.setBuffer(dm.buf_hsg, 0, 19);
        e.setBuffer(dm.buf_hwu, 0, 20);
        e.setBuffer(dm.buf_hsu, 0, 21);
        e.setBuffer(dm.buf_hist, map_off, 22);
        e.setBuffer(dm.buf_hit_tot, 0, 23);
        e.dispatchGroups(mtl.Size.of((N + 1) / 2, slots + 1, 1), mtl.Size.of(32, rows, 1));

        // 2. ONE dual FWHT128(act, acts) launch, then ONE FUSED Single-Pass HI4+HI8 Down dispatch!
        const dn_rs: i32 = (if (w.down.group == HI4_ROW_GROUP or isHsq4(w.down)) @as(i32, 1) else 0) |
            (if (w.sh_down.group == HI8_ROW_GROUP or w.sh_down.group == HI8_HWIDE_GROUP) @as(i32, 2) else 0) |
            (if (dm.hot_row_scale) @as(i32, 4) else 0) |
            (if (dm.hot_plus2b) @as(i32, 8) else 0) |
            (hsq4Mode(w.down.group) << 4);
        const shared_xrot_off: usize = @as(usize, slots) * N * 4;
        fwhtF32Dual(p, e, act, slots, acts, rows, shared_xrot_off, N);
        e.setPipeline(p.dynamoe_down_decode_2c);
        e.setBuffer(p.xrot_f32, 0, 0);
        bind(e, 1, .{ w.down.w, w.down.s, w.down.b, id_buf, umem, ucount, ye });
        e.setBuffer(p.xrot_f32, shared_xrot_off, 8);
        bind(e, 9, .{ w.sh_down.w, w.sh_down.s, ys });
        e.setValue(DecArgs{ .rows = @intCast(rows), .n = @intCast(D), .k = @intCast(N), .ldo = @intCast(D), .experts = @intCast(experts), .topk = @intCast(topk), .lim = 0, .row_scale = dn_rs }, 12);
        e.setBuffer(dm.buf_hot_map, map_off, 13);
        e.setBuffer(dm.buf_hwd, 0, 14);
        e.setBuffer(dm.buf_hsd, 0, 15);
        e.dispatchGroups(mtl.Size.of((D + 1) / 2, slots + 1, 1), mtl.Size.of(32, rows, 1));
        return;
    }
    const gu_rs: i32 = (if (w.gate.group == HI4_ROW_GROUP or isHsq4(w.gate)) @as(i32, 1) else 0) |
        (if (w.sh_gate_up.group == HI8_ROW_GROUP or w.sh_gate_up.group == HI8_HWIDE_GROUP) @as(i32, 2) else 0);
    const gu_pipe = switch (w.gate.group) {
        HSQ4_UNIF_G8_GROUP => if (small_m) p.hsq4_g8_moe_glu_decode_2c else p.hsq4_g8_moe_glu_decode_64,
        HSQ4_GAUSS_G16_GROUP => if (small_m) p.hsq4_g16_moe_glu_decode_2c else p.hsq4_g16_moe_glu_decode_64,
        else => if (small_m) p.hint4_moe_glu_decode_2c else p.hint4_moe_glu_decode_64,
    };
    e.setPipeline(gu_pipe);
    e.setBuffer(p.xrot_f32, 0, 0);
    bind(e, 1, .{ w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, id_buf, umem, ucount, act, rg.w, rg.s, ru.w, ru.s, acts });
    e.setValue(DecArgs{ .rows = @intCast(rows), .n = @intCast(N), .k = @intCast(D), .ldo = @intCast(N), .experts = @intCast(experts), .topk = @intCast(topk), .lim = lim, .row_scale = gu_rs }, 16);
    const gu_y: u32 = if (shared_sep_gu) slots else slots + 1;
    if (small_m) {
        e.dispatchGroups(mtl.Size.of((N + 1) / 2, gu_y, 1), mtl.Size.of(32, rows, 1));
    } else {
        e.dispatchGroups(mtl.Size.of((N + 3) / 4, gu_y, 1), mtl.Size.of(64, 1, 1));
    }
    if (shared_bf16_gu) {
        std.debug.assert(rg.group == BF16_PLAIN_GROUP and ru.group == BF16_PLAIN_GROUP);
        bf16GluMmRun(p, e, x_in, rg.w, ru.w, acts, rows, N, D, D, N, lim);
    } else if (shared_hi6_gu) {
        std.debug.assert(isHi6Group(rg.group) and isHi6Group(ru.group));
        std.debug.assert(hi6Rotation(rg.group) == ROT_H128 and hi6Rotation(ru.group) == ROT_H128);
        hi6GluDecodeRun(p, e, .{ .buf = p.xrot_f32, .off = 0 }, rg.w, rg.s, ru.w, ru.s, acts, rows, N, D, hi6ScaleMode(rg.group), hi6ScaleMode(ru.group), lim);
    }

    // 2. ONE dual FWHT128(act, acts) launch, then ONE FUSED Down dispatch!
    const dn_rs: i32 = (if (w.down.group == HI4_ROW_GROUP or isHsq4(w.down)) @as(i32, 1) else 0) |
        (if (w.sh_down.group == HI8_ROW_GROUP or w.sh_down.group == HI8_HWIDE_GROUP) @as(i32, 2) else 0);
    const shared_xrot_off: usize = @as(usize, slots) * N * 4;
    fwhtF32Dual(p, e, act, slots, acts, rows, shared_xrot_off, N);
    const dn_pipe = switch (w.down.group) {
        HSQ4_UNIF_G8_GROUP => if (small_m) p.hsq4_g8_moe_down_decode_2c else p.hsq4_g8_moe_down_decode_64,
        HSQ4_GAUSS_G16_GROUP => if (small_m) p.hsq4_g16_moe_down_decode_2c else p.hsq4_g16_moe_down_decode_64,
        else => if (small_m) p.hint4_moe_down_decode_2c else p.hint4_moe_down_decode_64,
    };
    e.setPipeline(dn_pipe);
    e.setBuffer(p.xrot_f32, 0, 0);
    bind(e, 1, .{ w.down.w, w.down.s, w.down.b, id_buf, umem, ucount, ye });
    e.setBuffer(p.xrot_f32, shared_xrot_off, 8);
    bind(e, 9, .{ w.sh_down.w, w.sh_down.s, ys });
    e.setValue(DecArgs{ .rows = @intCast(rows), .n = @intCast(D), .k = @intCast(N), .ldo = @intCast(D), .experts = @intCast(experts), .topk = @intCast(topk), .lim = 0, .row_scale = dn_rs }, 12);
    const dn_y: u32 = if (shared_sep_dn) slots else slots + 1;
    if (small_m) {
        e.dispatchGroups(mtl.Size.of((D + 1) / 2, dn_y, 1), mtl.Size.of(32, rows, 1));
    } else {
        e.dispatchGroups(mtl.Size.of((D + 3) / 4, dn_y, 1), mtl.Size.of(64, 1, 1));
    }
    if (shared_bf16_dn) {
        bf16MmRun(p, e, acts, w.sh_down.w, ys, rows, D, N, N, D);
    } else if (shared_hi6_dn) {
        std.debug.assert(hi6Rotation(w.sh_down.group) == ROT_H128);
        hi6DecodeRun(p, e, .{ .buf = p.xrot_f32, .off = shared_xrot_off }, w.sh_down.w, w.sh_down.s, ys, rows, D, N, D, hi6ScaleMode(w.sh_down.group), 0);
    }
}

/// Prefill MoE routed experts for HINT4_U4_LINEAR via Direct-to-INT8 Metal 4.1 NAX.
pub fn moePrefill(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    w: *const wts.Moe,
    x_in: Ref,
    offsets: Ref,
    order: Ref,
    act: Ref,
    yp: Ref,
    M: u32,
    topk: u32,
    experts: u32,
    lim: f32,
) void {
    const D = w.gate.k;
    const N = w.gate.n;
    const n_pairs = M * topk;
    const bm_gu: u32 = if (n_pairs / experts < 200) 32 else 64;
    const bm_dn: u32 = if (n_pairs / experts < 64) 32 else 64;

    const is_v09_row = w.gate.group == HI4_ROW_GROUP or isHsq4(w.gate);

    // 1. Online FWHT128 + INT8 quant of X [M, D] (per-token for v0.9/v0.9.3 zero-drain, per-128 for v0.8)
    if (is_v09_row) {
        actRotH128I8Tok(p, e, x_in, M, D, D);
    } else {
        fwhtQuantI8(p, e, x_in, M, D, D);
    }

    // 2. Direct-to-INT8 NAX HI4/HSQ4 gate+up+SwiGLU (zero-drain full-K for v0.9 HI4_ROW_U4 / v0.9.3 HSQ4)
    {
        const tiles = @min(n_pairs, (n_pairs + bm_gu - 1) / bm_gu + experts - 1);
        const ct_tot = (N + 31) / 32;
        const groups = (ct_tot + 31) / 32;
        const gu_pipe = switch (w.gate.group) {
            HI4_ROW_GROUP => if (bm_gu == 64) p.moe_hi4_glu_row_64 else p.moe_hi4_glu_row_32,
            HSQ4_UNIF_G8_GROUP => if (bm_gu == 64) p.moe_hsq4_g8_glu_row_64 else p.moe_hsq4_g8_glu_row_32,
            HSQ4_GAUSS_G16_GROUP => if (bm_gu == 64) p.moe_hsq4_g16_glu_row_64 else p.moe_hsq4_g16_glu_row_32,
            else => if (bm_gu == 64) p.hint4_gather_glu_64 else p.hint4_gather_glu_32,
        };
        e.setPipeline(gu_pipe);
        e.setBuffer(p.act_i8, 0, 0);
        e.setBuffer(p.act_sc, 0, 1);
        bind(e, 2, .{ w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, act, offsets, order });
        e.setValue(MmArgs{ .rows = @intCast(n_pairs), .n = @intCast(N), .k = @intCast(D), .ldy = @intCast(N), .experts = @intCast(experts), .topk = @intCast(topk), .lim = lim }, 11);
        e.dispatchGroups(mtl.Size.of(groups * 32 * tiles, 1, 1), mtl.Size.of(128, 1, 1));
    }

    // 3. Online FWHT128 + INT8 quant of act [n_pairs, N]
    const is_dn_v09_row = w.down.group == HI4_ROW_GROUP or isHsq4(w.down);
    if (is_dn_v09_row) {
        actRotH128I8Tok(p, e, act, n_pairs, N, N);
    } else {
        fwhtQuantI8(p, e, act, n_pairs, N, N);
    }

    // 4. Direct-to-INT8 NAX HI4/HSQ4 down + scatter (zero-drain full-K for v0.9 HI4_ROW_U4 / v0.9.3 HSQ4)
    {
        const tiles = @min(n_pairs, (n_pairs + bm_dn - 1) / bm_dn + experts - 1);
        const ct_tot = (D + 63) / 64;
        const groups = (ct_tot + 31) / 32;
        const dn_pipe = switch (w.down.group) {
            HI4_ROW_GROUP => if (bm_dn == 64) p.moe_hi4_down_row_64 else p.moe_hi4_down_row_32,
            HSQ4_UNIF_G8_GROUP => if (bm_dn == 64) p.moe_hsq4_g8_down_row_64 else p.moe_hsq4_g8_down_row_32,
            HSQ4_GAUSS_G16_GROUP => if (bm_dn == 64) p.moe_hsq4_g16_down_row_64 else p.moe_hsq4_g16_down_row_32,
            else => if (bm_dn == 64) p.hint4_gather_scatter_64 else p.hint4_gather_scatter_32,
        };
        e.setPipeline(dn_pipe);
        e.setBuffer(p.act_i8, 0, 0);
        e.setBuffer(p.act_sc, 0, 1);
        bind(e, 2, .{ w.down.w, w.down.s, w.down.b, yp, offsets, order });
        e.setValue(MmArgs{ .rows = @intCast(n_pairs), .n = @intCast(D), .k = @intCast(N), .ldy = @intCast(D), .experts = @intCast(experts), .topk = 1, .lim = 0 }, 8);
        e.dispatchGroups(mtl.Size.of(groups * 32 * tiles, 1, 1), mtl.Size.of(128, 1, 1));
    }
}

/// Unrotated INT8_G128 or lossless BF16 embedding lookup.
pub fn embed(p: *const Pipes, e: mtl.ComputeEncoder, ids: Ref, q: Affine, out: Ref, rows: u32, D: u32) void {
    if (isBf16Plain(q)) {
        e.setPipeline(p.bf16_embed);
        bind(e, 0, .{ ids, q.w });
        e.setValue(@as(i32, @intCast(D)), 2);
        bind(e, 3, .{out});
        e.dispatchThreads(mtl.Size.of(D, rows, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    e.setPipeline(p.int8_embed);
    bind(e, 0, .{ ids, q.w, q.s });
    e.setValue(@as(i32, @intCast(D)), 3);
    bind(e, 4, .{out});
    e.dispatchThreads(mtl.Size.of(D, rows, 1), mtl.Size.of(256, 1, 1));
}

/// Intact unrotated INT8_G128 or lossless BF16 MLA kv_b_proj decode/verify absorb.
pub fn absorbDecode(p: *const Pipes, e: mtl.ComputeEncoder, kv_b: Affine, x: Ref, y: Ref, stride: u32, heads: u32, rows: u32, k: u32, n: u32, per_head: u32) void {
    if (isBf16Plain(kv_b)) {
        e.setPipeline(p.absorb_bf16);
        bind(e, 0, .{ kv_b.w, x, y });
        e.setValue(KvInt8Args{ .stride = stride, .heads = heads, .rows = rows, .k = k, .n = n, .per_head = per_head, .row_off = 0 }, 3);
        e.dispatchGroups(mtl.Size.of((rows + 15) / 16, n / 32, heads), mtl.Size.of(32, @min(rows, 16), 1));
        return;
    }
    e.setPipeline(p.absorb_int8);
    bind(e, 0, .{ kv_b.w, kv_b.s, x, y });
    e.setValue(KvInt8Args{ .stride = stride, .heads = heads, .rows = rows, .k = k, .n = n, .per_head = per_head, .row_off = 0 }, 4);
    e.dispatchGroups(mtl.Size.of((rows + 15) / 16, n / 32, heads), mtl.Size.of(32, @min(rows, 16), 1));
}

/// Intact unrotated INT8_G128 or lossless BF16 MLA kv_b_proj decode/verify unabsorb.
pub fn unabsorbDecode(p: *const Pipes, e: mtl.ComputeEncoder, kv_b: Affine, x: Ref, out: Ref, heads: u32, rows: u32, k: u32, n: u32, per_head: u32, row_off: u32) void {
    if (isBf16Plain(kv_b)) {
        e.setPipeline(p.unabsorb_bf16);
        bind(e, 0, .{ kv_b.w, x, out });
        e.setValue(KvInt8Args{ .stride = heads * k, .heads = heads, .rows = rows, .k = k, .n = n, .per_head = per_head, .row_off = row_off }, 3);
        e.dispatchGroups(mtl.Size.of((rows + 15) / 16, (n + 3) / 4, heads), mtl.Size.of(32, @min(rows, 16), 1));
        return;
    }
    e.setPipeline(p.unabsorb_int8);
    bind(e, 0, .{ kv_b.w, kv_b.s, x, out });
    e.setValue(KvInt8Args{ .stride = heads * k, .heads = heads, .rows = rows, .k = k, .n = n, .per_head = per_head, .row_off = row_off }, 4);
    e.dispatchGroups(mtl.Size.of((rows + 15) / 16, (n + 3) / 4, heads), mtl.Size.of(32, @min(rows, 16), 1));
}

/// Intact unrotated INT8_G128 or lossless BF16 MLA kv_b_proj prefill absorb.
pub fn absorbPrefill(p: *const Pipes, e: mtl.ComputeEncoder, kv_b: Affine, x: Ref, y: Ref, stride: u32, heads: u32, rows: u32, k: u32, n: u32, per_head: u32) void {
    if (isBf16Plain(kv_b)) return absorbDecode(p, e, kv_b, x, y, stride, heads, rows, k, n, per_head);
    e.setPipeline(p.absorb_nax_int8);
    bind(e, 0, .{ kv_b.w, kv_b.s, x, y });
    e.setValue(KvInt8Args{ .stride = stride, .heads = heads, .rows = rows, .k = k, .n = n, .per_head = per_head, .row_off = 0 }, 4);
    e.dispatchGroups(mtl.Size.of(n / 64, (rows + 63) / 64, heads), mtl.Size.of(128, 1, 1));
}

/// Intact unrotated INT8_G128 or lossless BF16 MLA kv_b_proj prefill unabsorb.
pub fn unabsorbPrefill(p: *const Pipes, e: mtl.ComputeEncoder, kv_b: Affine, x: Ref, y: Ref, heads: u32, rows: u32, k: u32, n: u32, per_head: u32, row_off: u32) void {
    if (isBf16Plain(kv_b)) return unabsorbDecode(p, e, kv_b, x, y, heads, rows, k, n, per_head, row_off);
    e.setPipeline(p.unabsorb_nax_int8);
    bind(e, 0, .{ kv_b.w, kv_b.s, x, y });
    e.setValue(KvInt8Args{ .stride = heads * k, .heads = heads, .rows = rows, .k = k, .n = n, .per_head = per_head, .row_off = row_off }, 4);
    e.dispatchGroups(mtl.Size.of(n / 64, (rows + 63) / 64, heads), mtl.Size.of(128, 1, 1));
}

/// CPU helper for `draft_head_q4.zig`: inverse-rotate one 128-element block of HINT8_G128 back to original weights.
pub fn unrotateHint8Block128(w_i8: [*]const i8, scale_f16: u16, signs: [*]const i8, out: *[128]f32) void {
    const s = f16BitsToF32(scale_f16);
    for (0..128) |i| out[i] = @as(f32, @floatFromInt(w_i8[i])) * s;
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h << 1) {
            for (0..h) |j| {
                const u = out[i + j];
                const v = out[i + j + h];
                out[i + j] = u + v;
                out[i + j + h] = u - v;
            }
        }
    }
    const inv: f32 = 0.08838834764831845;
    for (0..128) |i| out[i] = out[i] * inv * @as(f32, @floatFromInt(signs[i]));
}

fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

test "validateHi6Desc accepts valid HI6_LUT64 and uniform HI6, fail-closes invalid descriptors" {
    const testing = std.testing;
    var desc = std.mem.zeroes(sioq.TensorDesc);
    desc.tier = @backingInt(sioq.Tier.hi6);
    desc.scale_mode = @backingInt(sioq.ScaleMode.hi6_lut64_g128);
    desc.act_mode = @backingInt(sioq.ActMode.i8_blk128);
    desc.rotation = ROT_H128;
    desc.rows = 4;
    desc.cols = 256;
    desc.data_offset = 0;
    desc.data_bytes = 4 * (256 >> 2) * 3;
    desc.scale_offset = 1024;
    desc.scale_bytes = 64 + 4 * (256 >> 7) * 2;
    desc.aux_bytes = 0;

    var sc: [64 + 16]u8 = @splat(0);
    // Symmetric valid int8 LUT (no 0x80)
    for (0..64) |i| sc[i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i)) - 32)));
    // Finite FP16 scales (1.0 = 0x3C00)
    for (0..8) |i| std.mem.writeInt(u16, sc[64 + i * 2 ..][0..2], 0x3C00, .little);
    const shard_len: usize = 2048;

    // Valid ROT_H128, ROT_NONE, ROT_HWIDE
    try testing.expectEqual(HI6_LUT64_GROUP, try validateHi6Desc(9, 8, &desc, shard_len, &sc));
    desc.rotation = ROT_NONE;
    try testing.expectEqual(HI6_LUT64_UNROT_GROUP, try validateHi6Desc(9, 8, &desc, shard_len, &sc));
    desc.rotation = ROT_HWIDE;
    try testing.expectEqual(HI6_LUT64_HWIDE_GROUP, try validateHi6Desc(9, 8, &desc, shard_len, &sc));
    desc.rotation = ROT_H128;

    // Fail-closed: version < 9.8
    try testing.expectError(error.UnsupportedVersion, validateHi6Desc(9, 7, &desc, shard_len, &sc));
    try testing.expectError(error.UnsupportedVersion, validateHi6Desc(8, 9, &desc, shard_len, &sc));

    // Fail-closed: wrong act_mode
    desc.act_mode = @backingInt(sioq.ActMode.i8_rot);
    try testing.expectError(error.InvalidActMode, validateHi6Desc(9, 8, &desc, shard_len, &sc));
    desc.act_mode = @backingInt(sioq.ActMode.i8_blk128);

    // Fail-closed: forbidden 0x80 byte in 64B int8 LUT
    sc[17] = 0x80;
    try testing.expectError(error.InvalidLut, validateHi6Desc(9, 8, &desc, shard_len, &sc));
    sc[17] = 0;

    // Fail-closed: NaN/Inf FP16 block scale
    std.mem.writeInt(u16, sc[64..][0..2], 0x7C00, .little);
    try testing.expectError(error.NonFiniteScale, validateHi6Desc(9, 8, &desc, shard_len, &sc));
    std.mem.writeInt(u16, sc[64..][0..2], 0x7E01, .little);
    try testing.expectError(error.NonFiniteScale, validateHi6Desc(9, 8, &desc, shard_len, &sc));
    std.mem.writeInt(u16, sc[64..][0..2], 0x3C00, .little);

    // Fail-closed: aux_bytes != 0
    desc.aux_bytes = 16;
    try testing.expectError(error.BadSioq, validateHi6Desc(9, 8, &desc, shard_len, &sc));
    desc.aux_bytes = 0;

    // Fail-closed: unaligned scale_offset
    desc.scale_offset = 1028;
    try testing.expectError(error.BadSioq, validateHi6Desc(9, 8, &desc, shard_len, &sc));
    desc.scale_offset = 1024;

    // Valid uniform HI6_G128_F16
    desc.scale_mode = @backingInt(sioq.ScaleMode.hi_g128_f16);
    desc.scale_bytes = 4 * (256 >> 7) * 2;
    try testing.expectEqual(HI6_G128_GROUP, try validateHi6Desc(9, 8, &desc, shard_len, sc[64..]));
    desc.rotation = ROT_HWIDE;
    try testing.expectEqual(HI6_G128_HWIDE_GROUP, try validateHi6Desc(9, 8, &desc, shard_len, sc[64..]));
    desc.rotation = ROT_NONE;
    try testing.expectError(error.UnexpectedTensor, validateHi6Desc(9, 8, &desc, shard_len, sc[64..]));
}
