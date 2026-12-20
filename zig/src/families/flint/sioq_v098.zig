//! Zero-copy multi-shard `SIOQ0001 v0.9.8` loader, Metal pipelines, and encoders for Flint-1.1.
//!
//! Unlocks `Flint-1.1-SiOQ-4.5bpw-nax` (2 shards, 20.5629 GiB, 632 tensors, layout_abi=1, 16 KiB aligned):
//!   - `HSQ4_GAUSS_G16` (tier=18, scale=8):  141 stacked 3D MoE banks (L2..L48 x 256E x {gate,up,down})
//!   - `HI6_LUT64`      (tier=23, scale=22):  99 sensitive linears (`lm_head`, 49x `qkv_proj`, 49x `o_proj`)
//!   - uniform `HI6`    (tier=23, scale=12):  98 bulk dense/shared linears (L0/L1 MLP + 47x `shared_expert`)
//!   - `BF16`           (tier=0,  scale=0):  294 lossless (`embed_tokens`, `norm`, norms, sinks, 47x routers)
//!
//! Per-tensor rotation tracking (`ROT_NONE = 0` or `ROT_H128 = 1` + `rot_seed_right`) guarantees that
//! even Flint's 4 mixed-rotation MoE layers (L18, L25, L30, L32 where `gate_proj` and `up_proj` differ)
//! execute with 0-ULP parity: `canShareInput(a, b)` returns `false` whenever rotation or seed differs.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const sioq = @import("../../core/sioq_loader.zig");
const route = @import("../../core/moe_route.zig");
const cfg = @import("config.zig");
const st = @import("state.zig");

pub const header_bytes: usize = 256;
pub const desc_bytes: usize = 256;
pub const nax_align_bytes: usize = 16384;

pub const tier_bf16: u32 = @backingInt(sioq.Tier.native_bf16);
pub const tier_hsq4: u32 = @backingInt(sioq.Tier.hsq4);
pub const tier_hi6: u32 = @backingInt(sioq.Tier.hi6);

pub const act_i8_blk128: u32 = @backingInt(sioq.ActMode.i8_blk128);

pub const scale_none: u32 = @backingInt(sioq.ScaleMode.none);
pub const scale_hsq4_row_u4_g16: u32 = @backingInt(sioq.ScaleMode.hsq4_row_u4_g16);
pub const scale_hi_g128_f16: u32 = @backingInt(sioq.ScaleMode.hi_g128_f16);
pub const scale_hi6_lut64_g128: u32 = @backingInt(sioq.ScaleMode.hi6_lut64_g128);

pub const rot_none: u32 = 0;
pub const rot_h128: u32 = 1;

pub const layout_abi_nax: u32 = @backingInt(sioq.LayoutAbi.apple_nax);

pub const GemmArgs = extern struct {
    M: u32,
    N: u32,
    K: u32,
    expert_id: u32 = 0,
    num_experts: u32 = 1,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const MoeArgs = extern struct {
    slots: u32,
    N: u32,
    K: u32,
    tok_div: u32,
    num_experts: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const QuantArgs = extern struct {
    rows: u32,
    K: u32,
    rot_mode: u32,
    x_is_bf16: u32,
    x_stride: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const EmbedArgs = extern struct {
    rows: u32,
    width: u32,
    y_stride: u32,
    pad0: u32 = 0,
};

pub const CastArgs = extern struct {
    M: u32,
    N: u32,
    ldy: u32,
    col_off: u32 = 0,
    row_off: u32 = 0,
    pad0: u32 = 0,
};

pub const NaxArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    scale_mode: u32,
    ldy: u32,
    col_off: u32 = 0,
    num_experts: u32 = 1,
    has_order: u32 = 0,
};

pub const TensorEntry = struct {
    name: []u8,
    shard_index: u32,
    tier: u32,
    scale_mode: u32,
    act_mode: u32,
    rotation: u32,
    /// Per-expert output rows `N` (for stacked 3D MoE, `total_rows = num_experts * rows`).
    rows: u32,
    cols: u32,
    num_experts: u32,
    total_rows: u64,
    data_offset: u64,
    data_bytes: u64,
    scale_offset: u64,
    scale_bytes: u64,
    /// Byte offset inside shard to HSQ4 G16 u4 sub-scales (`scale_offset + total_rows * 2`).
    sub_scale_offset: u64,
    rot_seed_right: u64,

    pub fn isStackedMoe(e: *const TensorEntry) bool {
        return e.num_experts > 1;
    }

    pub fn expertCount(e: *const TensorEntry) u32 {
        return if (e.num_experts == 0) 1 else e.num_experts;
    }
};

/// True iff two projections share the exact same input width, rotation mode, and sign seed.
/// Returns `false` for mixed-rotation MoE layers (e.g. Flint L18, L25, L30, L32 gate vs up).
pub fn canShareInput(a: *const TensorEntry, b: *const TensorEntry) bool {
    if (a.cols != b.cols or a.rotation != b.rotation) return false;
    if (a.rotation == rot_none) return true;
    return a.rot_seed_right == b.rot_seed_right;
}

pub const Summary = struct {
    shards: u32 = 0,
    descriptors: u32 = 0,
    hsq4_count: u32 = 0,
    hsq4_rot_none: u32 = 0,
    hsq4_rot_h128: u32 = 0,
    hi6_lut64_count: u32 = 0,
    hi6_count: u32 = 0,
    bf16_count: u32 = 0,
    other_count: u32 = 0,
    total_params: u64 = 0,
    total_file_bytes: u64 = 0,
};

/// Exact match to `sioq_math.c:sioq_gen_signs`: 1 SplitMix64 word per 64 elements, bit 1 -> +1, bit 0 -> -1.
pub fn fillSplitMixSignsI8(seed: u64, out: []i8) void {
    var st_rng: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st_rng +%= 0x9E3779B97F4A7C15;
            var x: u64 = st_rng;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1 else -1;
    }
}

fn fp16SliceFiniteNonNeg(buf: []const u8) bool {
    if ((buf.len & 1) != 0) return false;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
        if ((h & 0x7C00) == 0x7C00) return false; // NaN or Inf
        if ((h & 0x8000) != 0 and (h & 0x7FFF) != 0) return false; // negative non-zero
    }
    return true;
}

fn readHeader(raw: []const u8) !sioq.FileHeader {
    if (raw.len < @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), raw[0..@sizeOf(sioq.FileHeader)]);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
    if (hdr.version_major != sioq.VERSION_MAJOR_V9 or hdr.version_minor < 8) return error.UnsupportedSioqVersion;
    const stored_crc = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored_crc) return error.BadSioqCrc;
    hdr.header_crc32 = stored_crc;
    if (hdr.shard_count == 0 or hdr.shard_count > sioq.MAX_SHARDS) return error.BadSioqHeader;
    return hdr;
}

/// Canonical tensor lookup key: strip leading `model.` prefix and trailing `.weight` suffix.
pub fn canonicalKey(name: []const u8) []const u8 {
    var s = name;
    if (std.mem.startsWith(u8, s, "model.")) s = s["model.".len..];
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    return s;
}

/// Fast non-mapping probe: returns true when `dir/model-00000.sioq` is a valid `SIOQ0001 v0.9.8+` NAX header.
pub fn hasV098Container(io: std.Io, dir: []const u8) bool {
    var path_buf: [1024]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}/model-00000.sioq", .{dir}) catch return false;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    defer f.close(io);
    var hdr_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
    const n = f.readPositionalAll(io, &hdr_buf, 0) catch return false;
    if (n != hdr_buf.len) return false;
    const hdr = readHeader(&hdr_buf) catch return false;
    return hdr.shard_index == 0 and hdr.layout_abi == layout_abi_nax;
}

fn validateRange(total: usize, off: u64, len: u64) !void {
    const end = std.math.add(u64, off, len) catch return error.SioqOutOfBounds;
    if (end > total) return error.SioqOutOfBounds;
}

/// Multi-shard zero-copy `SIOQ0001 v0.9.8` container backed by `mtl.MappedFile` + Metal no-copy buffers.
pub const Container = struct {
    gpa: std.mem.Allocator,
    shards: []mtl.MappedFile,
    buffers: ?[]mtl.Buffer = null,
    entries: []TensorEntry,
    by_key: std.StringHashMapUnmanaged(usize) = .empty,
    header0: sioq.FileHeader,
    summary: Summary = .{},

    pub fn open(gpa: std.mem.Allocator, dir: []const u8) !Container {
        return openWithOptions(gpa, dir, true);
    }

    pub fn openWithOptions(gpa: std.mem.Allocator, dir: []const u8, validate_scales: bool) !Container {
        var path_buf: [1024]u8 = undefined;
        const p0s = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-00000.sioq", .{dir});
        path_buf[p0s.len] = 0;
        const map0 = try mtl.MappedFile.open(path_buf[0..p0s.len :0].ptr);
        var map0_owned = true;
        errdefer if (map0_owned) map0.deinit();

        const hdr0 = try readHeader(map0.bytes[0..map0.size]);
        if (hdr0.shard_index != 0) return error.BadSioqHeader;
        if (hdr0.layout_abi != layout_abi_nax) return error.UnsupportedLayoutAbi;
        if (hdr0.payload_align_bytes != 0 and hdr0.payload_align_bytes != nax_align_bytes) return error.UnsupportedPayloadAlign;

        const shard_count: usize = hdr0.shard_count;
        const shards = try gpa.alloc(mtl.MappedFile, shard_count);
        var opened: usize = 1;
        errdefer {
            for (shards[0..opened]) |sh| sh.deinit();
            gpa.free(shards);
        }
        shards[0] = map0;
        map0_owned = false;

        var summary: Summary = .{
            .shards = hdr0.shard_count,
            .descriptors = hdr0.tensor_count,
            .total_file_bytes = map0.size,
        };

        for (1..shard_count) |si| {
            const pss = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir, si });
            path_buf[pss.len] = 0;
            const sh = try mtl.MappedFile.open(path_buf[0..pss.len :0].ptr);
            shards[si] = sh;
            opened += 1;
            const sh_hdr = try readHeader(sh.bytes[0..sh.size]);
            if (sh_hdr.shard_index != si or sh_hdr.shard_count != hdr0.shard_count or
                sh_hdr.layout_abi != hdr0.layout_abi)
            {
                return error.BadSioqHeader;
            }
            summary.total_file_bytes += sh.size;
        }

        const table_len = try std.math.mul(usize, hdr0.tensor_count, @sizeOf(sioq.TensorDesc));
        try validateRange(map0.size, hdr0.tensor_table_offset, table_len);

        const entries = try gpa.alloc(TensorEntry, hdr0.tensor_count);
        var built: usize = 0;
        errdefer {
            for (entries[0..built]) |e| gpa.free(e.name);
            gpa.free(entries);
        }

        var by_key: std.StringHashMapUnmanaged(usize) = .empty;
        errdefer by_key.deinit(gpa);
        try by_key.ensureTotalCapacity(gpa, hdr0.tensor_count);

        const table_base: usize = @intCast(hdr0.tensor_table_offset);
        for (0..hdr0.tensor_count) |i| {
            var d: sioq.TensorDesc = undefined;
            @memcpy(std.mem.asBytes(&d), map0.bytes[table_base + i * @sizeOf(sioq.TensorDesc) ..][0..@sizeOf(sioq.TensorDesc)]);
            if (d.shard_index >= shard_count) return error.SioqOutOfBounds;
            if (d.rotation != rot_none and d.rotation != rot_h128) return error.UnsupportedSioqRotation;
            const sh = shards[d.shard_index];
            try validateRange(sh.size, d.data_offset, d.data_bytes);
            try validateRange(sh.size, d.scale_offset, d.scale_bytes);

            const n_exp: u64 = if (d.num_experts == 0) 1 else d.num_experts;
            const rows_u64: u64 = d.rows;
            const cols_u64: u64 = d.cols;
            if (rows_u64 == 0 or cols_u64 == 0) return error.BadSioqShape;

            var total_rows: u64 = rows_u64;
            var per_expert_rows: u32 = d.rows;
            var sub_scale_off: u64 = d.scale_offset;

            switch (d.tier) {
                tier_hsq4 => {
                    if (d.scale_mode != scale_hsq4_row_u4_g16) return error.UnsupportedSioqScale;
                    if ((d.cols & 127) != 0) return error.BadSioqShape;
                    // Canonical SIOQ0001 stores d.rows = E * N; also accept d.rows = N when data_bytes matches E * N * K / 2.
                    const row_data_b = cols_u64 >> 1;
                    const stacked_rows = std.math.mul(u64, n_exp, rows_u64) catch return error.SioqOutOfBounds;
                    if (n_exp > 1 and d.data_bytes == (std.math.mul(u64, stacked_rows, row_data_b) catch return error.SioqOutOfBounds)) {
                        total_rows = stacked_rows;
                        per_expert_rows = d.rows;
                    } else if (n_exp > 1) {
                        if (rows_u64 % n_exp != 0) return error.BadSioqShape;
                        total_rows = rows_u64;
                        per_expert_rows = @intCast(rows_u64 / n_exp);
                    }
                    const elems = std.math.mul(u64, total_rows, cols_u64) catch return error.SioqOutOfBounds;
                    const need_data = elems >> 1;
                    const super_bytes = std.math.mul(u64, total_rows, 2) catch return error.SioqOutOfBounds;
                    const sub_bytes = elems >> 5;
                    if (d.data_bytes != need_data or d.scale_bytes != super_bytes + sub_bytes) return error.SioqOutOfBounds;
                    sub_scale_off = d.scale_offset + super_bytes;
                    if (validate_scales) {
                        const sup_slice = sh.bytes[@intCast(d.scale_offset)..@intCast(d.scale_offset + super_bytes)];
                        if (!fp16SliceFiniteNonNeg(sup_slice)) return error.InvalidSioqScale;
                    }
                    summary.hsq4_count += 1;
                    if (d.rotation == rot_none) summary.hsq4_rot_none += 1 else summary.hsq4_rot_h128 += 1;
                },
                tier_hi6 => {
                    if ((d.cols & 127) != 0) return error.BadSioqShape;
                    const elems = std.math.mul(u64, rows_u64, cols_u64) catch return error.SioqOutOfBounds;
                    const need_data = (elems >> 2) * 3;
                    const blk_sc_bytes = (elems >> 7) * 2;
                    if (d.scale_mode == scale_hi6_lut64_g128) {
                        if (d.act_mode != act_i8_blk128 or d.aux_bytes != 0) return error.UnsupportedSioqScale;
                        if (d.data_bytes != need_data or d.scale_bytes != 64 + blk_sc_bytes) return error.SioqOutOfBounds;
                        if (validate_scales) {
                            const sc = sh.bytes[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)];
                            for (sc[0..64]) |b| if (b == 0x80) return error.InvalidSioqLut;
                            if (!fp16SliceFiniteNonNeg(sc[64..])) return error.InvalidSioqScale;
                        }
                        summary.hi6_lut64_count += 1;
                    } else if (d.scale_mode == scale_hi_g128_f16) {
                        if (d.data_bytes != need_data or d.scale_bytes != blk_sc_bytes) return error.SioqOutOfBounds;
                        if (validate_scales) {
                            const sc = sh.bytes[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)];
                            if (!fp16SliceFiniteNonNeg(sc)) return error.InvalidSioqScale;
                        }
                        summary.hi6_count += 1;
                    } else {
                        return error.UnsupportedSioqScale;
                    }
                },
                tier_bf16 => {
                    if (d.scale_mode != scale_none) return error.UnsupportedSioqScale;
                    const elems = std.math.mul(u64, rows_u64, cols_u64) catch return error.SioqOutOfBounds;
                    if (d.data_bytes != elems * 2) return error.SioqOutOfBounds;
                    summary.bf16_count += 1;
                },
                else => {
                    summary.other_count += 1;
                },
            }

            summary.total_params += std.math.mul(u64, total_rows, cols_u64) catch return error.SioqOutOfBounds;

            const name_copy = try gpa.dupe(u8, d.nameSlice());
            entries[i] = .{
                .name = name_copy,
                .shard_index = d.shard_index,
                .tier = d.tier,
                .scale_mode = d.scale_mode,
                .act_mode = d.act_mode,
                .rotation = d.rotation,
                .rows = per_expert_rows,
                .cols = d.cols,
                .num_experts = @intCast(n_exp),
                .total_rows = total_rows,
                .data_offset = d.data_offset,
                .data_bytes = d.data_bytes,
                .scale_offset = d.scale_offset,
                .scale_bytes = d.scale_bytes,
                .sub_scale_offset = sub_scale_off,
                .rot_seed_right = d.rot_seed_right,
            };
            built += 1;
            by_key.putAssumeCapacity(canonicalKey(name_copy), i);
        }

        return .{
            .gpa = gpa,
            .shards = shards,
            .entries = entries,
            .by_key = by_key,
            .header0 = hdr0,
            .summary = summary,
        };
    }

    /// Wrap every mmap'd shard as a zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy`).
    pub fn bindMetal(self: *Container, device: mtl.Device) !void {
        if (self.buffers != null) return;
        const page = std.heap.pageSize();
        const bufs = try self.gpa.alloc(mtl.Buffer, self.shards.len);
        var bound: usize = 0;
        errdefer {
            for (bufs[0..bound]) |b| b.deinit();
            self.gpa.free(bufs);
        }
        for (self.shards, 0..) |sh, i| {
            const aligned_len = std.mem.alignForward(usize, sh.size, page);
            bufs[i] = try device.bufferNoCopy(@ptrCast(sh.bytes.ptr), aligned_len, mtl.ResourceOptions.shared);
            bound += 1;
        }
        self.buffers = bufs;
    }

    pub fn lookup(self: *const Container, name: []const u8) ?*const TensorEntry {
        const idx = self.by_key.get(canonicalKey(name)) orelse return null;
        return &self.entries[idx];
    }

    pub fn shardBuffer(self: *const Container, e: *const TensorEntry) mtl.Buffer {
        return self.buffers.?[e.shard_index];
    }

    pub fn shardBytes(self: *const Container, e: *const TensorEntry) []const u8 {
        const sh = self.shards[e.shard_index];
        return sh.bytes[@intCast(e.data_offset)..@intCast(e.data_offset + e.data_bytes)];
    }

    pub fn deinit(self: *Container) void {
        if (self.buffers) |bufs| {
            for (bufs) |b| b.deinit();
            self.gpa.free(bufs);
        }
        self.by_key.deinit(self.gpa);
        for (self.entries) |e| self.gpa.free(e.name);
        self.gpa.free(self.entries);
        for (self.shards) |sh| sh.deinit();
        self.gpa.free(self.shards);
    }
};

/// Deduplicated GPU sign cache keyed by `(rot_seed_right, cols)` for `ROT_H128`.
pub const SignCache = struct {
    const Key = struct { seed: u64, cols: u32 };
    gpa: std.mem.Allocator,
    device: mtl.Device,
    dummy: mtl.Buffer,
    map: std.AutoHashMapUnmanaged(Key, mtl.Buffer) = .empty,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device) !SignCache {
        const dummy = try device.buffer(128, mtl.ResourceOptions.shared);
        @memset(dummy.contents()[0..128], 1);
        return .{ .gpa = gpa, .device = device, .dummy = dummy };
    }

    pub fn get(self: *SignCache, e: *const TensorEntry) !mtl.Buffer {
        if (e.rotation == rot_none or e.rot_seed_right == 0) return self.dummy;
        const key: Key = .{ .seed = e.rot_seed_right, .cols = e.cols };
        if (self.map.get(key)) |buf| return buf;
        const len: usize = @max(@as(usize, e.cols), 128);
        const buf = try self.device.buffer(len, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const dst: []i8 = @ptrCast(buf.contents()[0..len]);
        fillSplitMixSignsI8(e.rot_seed_right, dst);
        try self.map.put(self.gpa, key, buf);
        return buf;
    }

    pub fn appendBuffers(self: *const SignCache, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.append(gpa, self.dummy);
        var it = self.map.valueIterator();
        while (it.next()) |buf| try list.append(gpa, buf.*);
    }

    pub fn residentBytes(self: *const SignCache) u64 {
        var total: u64 = self.dummy.length();
        var it = self.map.valueIterator();
        while (it.next()) |buf| total += buf.length();
        return total;
    }

    pub fn deinit(self: *SignCache) void {
        var it = self.map.valueIterator();
        while (it.next()) |buf| buf.deinit();
        self.map.deinit(self.gpa);
        self.dummy.deinit();
    }
};

/// Strict `0-ULP` Metal compute pipelines compiled with `MTLMathModeSafe` + `MathFunctions.precise`.
pub const Pipelines = struct {
    lib: mtl.Library,
    fwht128_f32: mtl.Pipeline,
    quant_row_i8: mtl.Pipeline,
    fwht_quant_blk128: mtl.Pipeline,
    hsq4_g16_decode: mtl.Pipeline,
    moe_hsq4_g16_decode: mtl.Pipeline,
    hi6_lut64_decode: mtl.Pipeline,
    hi6_g128_decode: mtl.Pipeline,
    embed_bf16: mtl.Pipeline,
    f32_to_bf16: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var opts = mtl.CompileOptions.mlx();
        opts.math_mode = .safe;
        opts.math_functions = .precise;
        const lib = try mtl.Library.fromSource(device, sources.flint_sioq_v098, opts);
        errdefer lib.deinit();
        return .{
            .lib = lib,
            .fwht128_f32 = try mtl.Pipeline.init(device, lib, "fl_sioq_fwht128_f32", false),
            .quant_row_i8 = try mtl.Pipeline.init(device, lib, "fl_sioq_quant_row_i8", false),
            .fwht_quant_blk128 = try mtl.Pipeline.init(device, lib, "fl_sioq_fwht_quant_blk128", false),
            .hsq4_g16_decode = try mtl.Pipeline.init(device, lib, "fl_sioq_hsq4_g16_decode", false),
            .moe_hsq4_g16_decode = try mtl.Pipeline.init(device, lib, "fl_sioq_moe_hsq4_g16_decode", false),
            .hi6_lut64_decode = try mtl.Pipeline.init(device, lib, "fl_sioq_hi6_lut64_decode", false),
            .hi6_g128_decode = try mtl.Pipeline.init(device, lib, "fl_sioq_hi6_g128_decode", false),
            .embed_bf16 = try mtl.Pipeline.init(device, lib, "fl_sioq_embed_bf16", false),
            .f32_to_bf16 = try mtl.Pipeline.init(device, lib, "fl_sioq_f32_to_bf16", false),
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.fwht128_f32.deinit();
        p.quant_row_i8.deinit();
        p.fwht_quant_blk128.deinit();
        p.hsq4_g16_decode.deinit();
        p.moe_hsq4_g16_decode.deinit();
        p.hi6_lut64_decode.deinit();
        p.hi6_g128_decode.deinit();
        p.embed_bf16.deinit();
        p.f32_to_bf16.deinit();
        p.lib.deinit();
    }
};

/// Metal 4.1 NAX (`matmul2d`) prefill pipelines compiled with `MTLMathModeSafe` + `MathFunctions.precise`.
pub const NaxPipelines = struct {
    lib: mtl.Library,
    hi6: mtl.Pipeline,
    hsq4_g16: mtl.Pipeline,
    hsq4_g16_gather: mtl.Pipeline,

    pub fn load(device: mtl.Device) ?NaxPipelines {
        if (!device.tensorUnits()) return null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var opts = mtl.CompileOptions.mlx();
        opts.math_mode = .safe;
        opts.math_functions = .precise;
        const lib = mtl.Library.fromSource(device, sources.flint_sioq_v098_nax, opts) catch |err| {
            std.log.warn("flint sioq_v098: NAX prefill shaders unavailable ({s}); using 0-ULP decode fallback", .{@errorName(err)});
            return null;
        };
        const hi6 = mtl.Pipeline.init(device, lib, "fl_sioq_nax_hi6", false) catch {
            lib.deinit();
            return null;
        };
        const hsq4_g16 = mtl.Pipeline.init(device, lib, "fl_sioq_nax_hsq4_g16", false) catch {
            hi6.deinit();
            lib.deinit();
            return null;
        };
        const hsq4_g16_gather = mtl.Pipeline.init(device, lib, "fl_sioq_nax_hsq4_g16_gather", false) catch {
            hsq4_g16.deinit();
            hi6.deinit();
            lib.deinit();
            return null;
        };
        return .{ .lib = lib, .hi6 = hi6, .hsq4_g16 = hsq4_g16, .hsq4_g16_gather = hsq4_g16_gather };
    }

    pub fn deinit(p: *NaxPipelines) void {
        p.hsq4_g16_gather.deinit();
        p.hsq4_g16.deinit();
        p.hi6.deinit();
        p.lib.deinit();
    }
};

pub const Attention = struct {
    qkv: *const TensorEntry,
    o: *const TensorEntry,
    q_norm: *const TensorEntry,
    k_norm: *const TensorEntry,
    sinks: *const TensorEntry,
};

pub const Mlp = struct {
    gu: *const TensorEntry,
    down: *const TensorEntry,
};

pub const Moe = struct {
    router: mtl.Buffer,
    gate: *const TensorEntry,
    up: *const TensorEntry,
    down: *const TensorEntry,
    shared: Mlp,
    /// Pre-resolved per-tensor sign buffers (zero hash lookups on decode hot path).
    gate_signs: mtl.Buffer,
    up_signs: mtl.Buffer,
    down_signs: mtl.Buffer,
};

pub const Layer = struct {
    input_norm: *const TensorEntry,
    post_norm: *const TensorEntry,
    attn: Attention,
    ffn: union(enum) { dense: Mlp, moe: Moe },
};

pub const Weights = struct {
    embed: *const TensorEntry,
    head: *const TensorEntry,
    norm: *const TensorEntry,
    layers: []Layer,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        for (w.layers) |l| if (l.ffn == .moe) l.ffn.moe.router.deinit();
        gpa.free(w.layers);
    }
};

fn lookupLayer(c: *const Container, layer: usize, suffix: []const u8) ?*const TensorEntry {
    var buf: [256]u8 = undefined;
    const k0 = std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ layer, suffix }) catch return null;
    if (c.lookup(k0)) |e| return e;
    const k1 = std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ layer, suffix }) catch return null;
    return c.lookup(k1);
}

fn requireLayer(c: *const Container, layer: usize, suffix: []const u8) !*const TensorEntry {
    return lookupLayer(c, layer, suffix) orelse {
        std.log.err("flint sioq_v098: missing layer {d} tensor {s}", .{ layer, suffix });
        return error.MissingFlintSioqTensor;
    };
}

fn requireBf16(e: *const TensorEntry, count: u64) !*const TensorEntry {
    if (e.tier != tier_bf16 or @as(u64, e.rows) * @as(u64, e.cols) != count) return error.UnexpectedFlintTensor;
    return e;
}

fn requireHi6(e: *const TensorEntry, rows: u32, cols: u32) !*const TensorEntry {
    if (e.tier != tier_hi6 or e.rows != rows or e.cols != cols) return error.UnexpectedFlintTensor;
    if (e.scale_mode != scale_hi6_lut64_g128 and e.scale_mode != scale_hi_g128_f16) return error.UnsupportedSioqScale;
    return e;
}

fn requireHsq4Moe(e: *const TensorEntry, experts: u32, rows: u32, cols: u32) !*const TensorEntry {
    if (e.tier != tier_hsq4 or e.scale_mode != scale_hsq4_row_u4_g16) return error.UnexpectedFlintTensor;
    if (e.expertCount() != experts or e.rows != rows or e.cols != cols) return error.UnexpectedFlintTensor;
    return e;
}

pub fn resolveWeights(gpa: std.mem.Allocator, device: mtl.Device, c: *const Container, f: *const cfg.Config, signs: *SignCache) !Weights {
    try cfg.validateExperts(f);
    const h: u32 = f.hidden;
    const qn: u32 = f.heads * f.head_dim;
    const kvn: u32 = f.kvWidth();
    const embed = try requireBf16(c.lookup("embed_tokens") orelse return error.MissingFlintSioqTensor, @as(u64, f.vocab) * h);
    const head = try requireHi6(c.lookup("lm_head") orelse return error.MissingFlintSioqTensor, f.vocab, h);
    const norm = try requireBf16(c.lookup("norm") orelse return error.MissingFlintSioqTensor, h);
    _ = try signs.get(head);

    const layers = try gpa.alloc(Layer, f.layers);
    var made: usize = 0;
    errdefer {
        for (layers[0..made]) |l| if (l.ffn == .moe) l.ffn.moe.router.deinit();
        gpa.free(layers);
    }

    for (layers, 0..) |*l, i| {
        const attn: Attention = .{
            .qkv = try requireHi6(try requireLayer(c, i, "self_attn.qkv_proj"), qn + 2 * kvn, h),
            .o = try requireHi6(try requireLayer(c, i, "self_attn.o_proj"), h, qn),
            .q_norm = try requireBf16(try requireLayer(c, i, "self_attn.q_norm.weight"), f.head_dim),
            .k_norm = try requireBf16(try requireLayer(c, i, "self_attn.k_norm.weight"), f.head_dim),
            .sinks = try requireBf16(try requireLayer(c, i, "self_attn.softmax_offset"), f.heads),
        };
        _ = try signs.get(attn.qkv);
        _ = try signs.get(attn.o);
        l.input_norm = try requireBf16(try requireLayer(c, i, "input_layernorm.weight"), h);
        l.post_norm = try requireBf16(try requireLayer(c, i, "post_attention_layernorm.weight"), h);
        l.attn = attn;

        if (!f.layer[i].moe) {
            const gu = try requireHi6(try requireLayer(c, i, "mlp.gate_up_proj"), 2 * f.intermediate, h);
            const down = try requireHi6(try requireLayer(c, i, "mlp.down_proj"), h, f.intermediate);
            _ = try signs.get(gu);
            _ = try signs.get(down);
            l.ffn = .{ .dense = .{ .gu = gu, .down = down } };
            made += 1;
            continue;
        }

        const r_ent = try requireBf16(try requireLayer(c, i, "mlp.gate.weight"), @as(u64, f.experts) * h);
        const r_bytes = c.shardBytes(r_ent);
        const r_src: [*]const u16 = @ptrCast(@alignCast(r_bytes.ptr));
        const r_buf = try device.buffer(@as(usize, f.experts) * h * 2, mtl.ResourceOptions.shared);
        errdefer r_buf.deinit();
        route.pack(r_src[0 .. @as(usize, f.experts) * h], r_buf.slice(u16, @as(usize, f.experts) * h), f.experts, h);

        const gate_e = try requireHsq4Moe(lookupLayer(c, i, "mlp.experts.gate_proj") orelse try requireLayer(c, i, "mlp.switch_mlp.gate_proj"), f.experts, f.moe_intermediate, h);
        const up_e = try requireHsq4Moe(lookupLayer(c, i, "mlp.experts.up_proj") orelse try requireLayer(c, i, "mlp.switch_mlp.up_proj"), f.experts, f.moe_intermediate, h);
        const down_e = try requireHsq4Moe(lookupLayer(c, i, "mlp.experts.down_proj") orelse try requireLayer(c, i, "mlp.switch_mlp.down_proj"), f.experts, h, f.moe_intermediate);
        const sh_gu = try requireHi6(try requireLayer(c, i, "mlp.shared_expert.gate_up_proj"), 2 * f.shared_intermediate, h);
        const sh_down = try requireHi6(try requireLayer(c, i, "mlp.shared_expert.down_proj"), h, f.shared_intermediate);

        const g_sg = try signs.get(gate_e);
        const u_sg = try signs.get(up_e);
        const d_sg = try signs.get(down_e);
        _ = try signs.get(sh_gu);
        _ = try signs.get(sh_down);

        if (!canShareInput(gate_e, up_e)) {
            std.log.info("flint sioq_v098: layer {d} has mixed MoE gate/up rotation (gate={d}, up={d}); using separate activation passes", .{ i, gate_e.rotation, up_e.rotation });
        }

        l.ffn = .{ .moe = .{
            .router = r_buf,
            .gate = gate_e,
            .up = up_e,
            .down = down_e,
            .shared = .{ .gu = sh_gu, .down = sh_down },
            .gate_signs = g_sg,
            .up_signs = u_sg,
            .down_signs = d_sg,
        } };
        made += 1;
    }

    return .{ .embed = embed, .head = head, .norm = norm, .layers = layers };
}

/// GPU-private scratch sized once for Flint's `prompt_rows` and decode chunks (`M <= 8`).
pub const Scratch = struct {
    x_rot: mtl.Buffer,
    act_i8: mtl.Buffer,
    act_sc: mtl.Buffer,
    out_f32: mtl.Buffer,
    max_elems: usize,
    max_out_n: usize,

    pub fn init(device: mtl.Device, f: *const cfg.Config) !Scratch {
        const dense_elems = @as(usize, st.prompt_rows) * @as(usize, @max(f.hidden, @max(f.intermediate, f.heads * f.head_dim)));
        const moe_elems = @as(usize, st.prompt_rows) * @as(usize, f.topk) * @as(usize, @max(f.hidden, f.moe_intermediate));
        const max_elems = @max(dense_elems, moe_elems);
        const max_out_n: usize = @max(f.vocab, @max(2 * f.intermediate, f.heads * f.head_dim + 2 * f.kvWidth()));
        const x_rot = try device.buffer(max_elems * 4, mtl.ResourceOptions.private);
        errdefer x_rot.deinit();
        const act_i8 = try device.buffer(max_elems, mtl.ResourceOptions.private);
        errdefer act_i8.deinit();
        const act_sc = try device.buffer((max_elems / 128 + 16) * 4, mtl.ResourceOptions.private);
        errdefer act_sc.deinit();
        const out_f32 = try device.buffer(8 * max_out_n * 4, mtl.ResourceOptions.private);
        return .{ .x_rot = x_rot, .act_i8 = act_i8, .act_sc = act_sc, .out_f32 = out_f32, .max_elems = max_elems, .max_out_n = max_out_n };
    }

    pub fn bytes(s: *const Scratch) u64 {
        return s.x_rot.length() + s.act_i8.length() + s.act_sc.length() + s.out_f32.length();
    }

    pub fn appendBuffers(s: *const Scratch, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.appendSlice(gpa, &.{ s.x_rot, s.act_i8, s.act_sc, s.out_f32 });
    }

    pub fn deinit(s: *Scratch) void {
        s.out_f32.deinit();
        s.act_sc.deinit();
        s.act_i8.deinit();
        s.x_rot.deinit();
    }
};

/// Owns the mapped zero-copy SiOQ container, resolved weights, sign cache, scratch, and Metal pipelines.
pub const Runtime = struct {
    gpa: std.mem.Allocator,
    container: Container,
    signs: SignCache,
    weights: Weights,
    pipes: Pipelines,
    nax: ?NaxPipelines,
    scratch: Scratch,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, dir: []const u8, f: *const cfg.Config) !Runtime {
        var container = try Container.open(gpa, dir);
        errdefer container.deinit();
        try container.bindMetal(device);
        var signs = try SignCache.init(gpa, device);
        errdefer signs.deinit();
        var w = try resolveWeights(gpa, device, &container, f, &signs);
        errdefer w.deinit(gpa);
        var pipes = try Pipelines.load(device);
        errdefer pipes.deinit();
        var nax = NaxPipelines.load(device);
        errdefer if (nax) |*n| n.deinit();
        var scratch = try Scratch.init(device, f);
        errdefer scratch.deinit();

        std.log.info(
            "flint sioq_v098: loaded {d} shards, {d} tensors (hsq4={d} [norot={d}, h128={d}], hi6_lut64={d}, hi6={d}, bf16={d}, nax={s})",
            .{
                container.summary.shards,
                container.summary.descriptors,
                container.summary.hsq4_count,
                container.summary.hsq4_rot_none,
                container.summary.hsq4_rot_h128,
                container.summary.hi6_lut64_count,
                container.summary.hi6_count,
                container.summary.bf16_count,
                if (nax != null) "ON" else "OFF",
            },
        );

        return .{
            .gpa = gpa,
            .container = container,
            .signs = signs,
            .weights = w,
            .pipes = pipes,
            .nax = nax,
            .scratch = scratch,
        };
    }

    pub fn residentBytes(rt: *const Runtime) u64 {
        var total: u64 = rt.container.summary.total_file_bytes + rt.signs.residentBytes() + rt.scratch.bytes();
        for (rt.weights.layers) |l| if (l.ffn == .moe) {
            total += l.ffn.moe.router.length();
        };
        return total;
    }

    pub fn appendBuffers(rt: *const Runtime, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        if (rt.container.buffers) |bufs| try list.appendSlice(gpa, bufs);
        try rt.signs.appendBuffers(gpa, list);
        for (rt.weights.layers) |l| if (l.ffn == .moe) try list.append(gpa, l.ffn.moe.router);
        try rt.scratch.appendBuffers(gpa, list);
    }

    pub fn deinit(rt: *Runtime) void {
        rt.scratch.deinit();
        if (rt.nax) |*n| n.deinit();
        rt.pipes.deinit();
        rt.weights.deinit(rt.gpa);
        rt.signs.deinit();
        rt.container.deinit();
    }

    // ---- Compute Encoders ----

    pub fn encodeEmbed(rt: *const Runtime, e: mtl.ComputeEncoder, ids: mtl.Buffer, ids_off: usize, out_resid: mtl.Buffer, rows: usize, width: u32) void {
        const ent = rt.weights.embed;
        e.setPipeline(rt.pipes.embed_bf16);
        e.setBuffer(ids, ids_off, 0);
        e.setBuffer(rt.container.shardBuffer(ent), @intCast(ent.data_offset), 1);
        e.setValue(EmbedArgs{ .rows = @intCast(rows), .width = width, .y_stride = width }, 2);
        e.setBuffer(out_resid, 0, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeRotQuantBlk128(rt: *const Runtime, e: mtl.ComputeEncoder, ent: *const TensorEntry, signs_buf: mtl.Buffer, x_bf16: mtl.Buffer, x_off: usize, rows: u32) void {
        e.setPipeline(rt.pipes.fwht_quant_blk128);
        e.setBuffer(x_bf16, x_off, 0);
        e.setBuffer(signs_buf, 0, 1);
        e.setBuffer(rt.scratch.act_i8, 0, 2);
        e.setBuffer(rt.scratch.act_sc, 0, 3);
        e.setValue(QuantArgs{ .rows = rows, .K = ent.cols, .rot_mode = ent.rotation, .x_is_bf16 = 1, .x_stride = ent.cols }, 4);
        e.dispatchGroups(mtl.Size.of(ent.cols / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn encodeRotQuantRowI8(rt: *const Runtime, e: mtl.ComputeEncoder, ent: *const TensorEntry, signs_buf: mtl.Buffer, x_bf16: mtl.Buffer, x_off: usize, rows: u32) void {
        const qa = QuantArgs{ .rows = rows, .K = ent.cols, .rot_mode = ent.rotation, .x_is_bf16 = 1, .x_stride = ent.cols };
        e.setPipeline(rt.pipes.fwht128_f32);
        e.setBuffer(x_bf16, x_off, 0);
        e.setBuffer(signs_buf, 0, 1);
        e.setBuffer(rt.scratch.x_rot, 0, 2);
        e.setValue(qa, 3);
        e.dispatchGroups(mtl.Size.of(ent.cols / 128, rows, 1), mtl.Size.of(32, 1, 1));
        e.setPipeline(rt.pipes.quant_row_i8);
        e.setBuffer(rt.scratch.x_rot, 0, 0);
        e.setBuffer(rt.scratch.act_i8, 0, 1);
        e.setBuffer(rt.scratch.act_sc, 0, 2);
        e.setValue(qa, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Encode a HI6 (`HI6_LUT64` or uniform `HI6_G128`) projection from BF16 `in` to BF16 `out`.
    /// Uses Metal 4.1 NAX `matmul2d` when `nax != null and n_rows > st.batch_rows`, else exact 0-ULP decode chunks (M <= 8).
    pub fn encodeHi6(rt: *const Runtime, e: mtl.ComputeEncoder, ent: *const TensorEntry, in: mtl.Buffer, in_off: usize, out: mtl.Buffer, out_off: usize, n_rows: usize) !void {
        const sbuf = rt.container.shardBuffer(ent);
        const sg_buf = rt.signs.map.get(.{ .seed = ent.rot_seed_right, .cols = ent.cols }) orelse rt.signs.dummy;
        if (n_rows > st.batch_rows) if (rt.nax) |nax| {
            rt.encodeRotQuantBlk128(e, ent, sg_buf, in, in_off, @intCast(n_rows));
            e.setPipeline(nax.hi6);
            e.setBuffer(rt.scratch.act_i8, 0, 0);
            e.setBuffer(rt.scratch.act_sc, 0, 1);
            e.setBuffer(sbuf, @intCast(ent.data_offset), 2);
            e.setBuffer(sbuf, @intCast(ent.scale_offset), 3);
            e.setBuffer(out, out_off, 4);
            e.setValue(NaxArgs{ .rows = @intCast(n_rows), .n = ent.rows, .k = ent.cols, .scale_mode = ent.scale_mode, .ldy = ent.rows }, 5);
            e.dispatchGroups(mtl.Size.of((ent.rows + 63) / 64, (n_rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
            return;
        };

        const pipe = if (ent.scale_mode == scale_hi6_lut64_g128) rt.pipes.hi6_lut64_decode else rt.pipes.hi6_g128_decode;
        var r0: usize = 0;
        while (r0 < n_rows) {
            const cnt: u32 = @intCast(@min(@as(usize, 8), n_rows - r0));
            rt.encodeRotQuantBlk128(e, ent, sg_buf, in, in_off + r0 * ent.cols * 2, cnt);
            e.setPipeline(pipe);
            e.setBuffer(rt.scratch.act_i8, 0, 0);
            e.setBuffer(rt.scratch.act_sc, 0, 1);
            e.setBuffer(sbuf, @intCast(ent.data_offset), 2);
            e.setBuffer(sbuf, @intCast(ent.scale_offset), 3);
            e.setBuffer(rt.scratch.out_f32, 0, 4);
            e.setValue(GemmArgs{ .M = cnt, .N = ent.rows, .K = ent.cols }, 5);
            e.dispatchGroups(mtl.Size.of((ent.rows + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
            e.setPipeline(rt.pipes.f32_to_bf16);
            e.setBuffer(rt.scratch.out_f32, 0, 0);
            e.setBuffer(out, out_off, 1);
            e.setValue(CastArgs{ .M = cnt, .N = ent.rows, .ldy = ent.rows, .row_off = @intCast(r0) }, 2);
            e.dispatchThreads(mtl.Size.of(ent.rows, cnt, 1), mtl.Size.of(32, 1, 1));
            r0 += cnt;
        }
    }

    /// Encode indexed stacked 3D MoE HSQ4-G16 decode (`slots = n * topk`, `tok_div = topk` for gate/up, `1` for down).
    /// Assumes `act_i8`/`act_sc` have already been prepared with `ent`'s exact `(rotation, rot_seed_right)`.
    pub fn encodeMoeHsq4Decode(rt: *const Runtime, e: mtl.ComputeEncoder, ent: *const TensorEntry, pick: mtl.Buffer, out_bf16: mtl.Buffer, slots: u32, tok_div: u32) void {
        const sbuf = rt.container.shardBuffer(ent);
        e.setPipeline(rt.pipes.moe_hsq4_g16_decode);
        e.setBuffer(rt.scratch.act_i8, 0, 0);
        e.setBuffer(rt.scratch.act_sc, 0, 1);
        e.setBuffer(sbuf, @intCast(ent.data_offset), 2);
        e.setBuffer(sbuf, @intCast(ent.scale_offset), 3);
        e.setBuffer(sbuf, @intCast(ent.sub_scale_offset), 4);
        e.setBuffer(pick, 0, 5);
        e.setBuffer(out_bf16, 0, 6);
        e.setValue(MoeArgs{ .slots = slots, .N = ent.rows, .K = ent.cols, .tok_div = tok_div, .num_experts = ent.expertCount() }, 7);
        e.dispatchGroups(mtl.Size.of((ent.rows + 7) / 8, slots, 1), mtl.Size.of(128, 1, 1));
    }

    /// Encode grouped-by-expert NAX HSQ4-G16 MoE prefill (`has_order = true` scatters outputs via `order`).
    pub fn encodeMoeHsq4Gather(rt: *const Runtime, e: mtl.ComputeEncoder, nax: NaxPipelines, ent: *const TensorEntry, offsets: mtl.Buffer, order: mtl.Buffer, out_bf16: mtl.Buffer, slots: u32, has_order: bool) void {
        const sbuf = rt.container.shardBuffer(ent);
        e.setPipeline(nax.hsq4_g16_gather);
        e.setBuffer(rt.scratch.act_i8, 0, 0);
        e.setBuffer(rt.scratch.act_sc, 0, 1);
        e.setBuffer(sbuf, @intCast(ent.data_offset), 2);
        e.setBuffer(sbuf, @intCast(ent.scale_offset), 3);
        e.setBuffer(sbuf, @intCast(ent.sub_scale_offset), 4);
        e.setBuffer(offsets, 0, 5);
        e.setBuffer(order, 0, 6);
        e.setBuffer(out_bf16, 0, 7);
        e.setValue(NaxArgs{
            .rows = slots,
            .n = ent.rows,
            .k = ent.cols,
            .scale_mode = ent.scale_mode,
            .ldy = ent.rows,
            .num_experts = ent.expertCount(),
            .has_order = @intFromBool(has_order),
        }, 8);
        e.dispatchGroups(mtl.Size.of((ent.rows + 63) / 64, ent.expertCount(), 1), mtl.Size.of(128, 1, 1));
    }
};

// ============================================================================
// Host Unit Tests (no GPU required)
// ============================================================================

fn writeSyntheticShard(
    tmp: std.Io.Dir,
    io: std.Io,
    name: []const u8,
    shard_index: u32,
    shard_count: u32,
    layout_abi: u32,
    descs: []const sioq.TensorDesc,
    payload: []const u8,
) !void {
    var hdr = std.mem.zeroes(sioq.FileHeader);
    hdr.magic = sioq.MAGIC_V9;
    hdr.version_major = sioq.VERSION_MAJOR_V9;
    hdr.version_minor = 8;
    hdr.header_bytes = @sizeOf(sioq.FileHeader);
    hdr.shard_index = shard_index;
    hdr.shard_count = shard_count;
    hdr.tensor_count = @intCast(descs.len);
    hdr.tensor_table_offset = header_bytes;
    hdr.payload_offset = nax_align_bytes;
    hdr.payload_bytes = payload.len;
    hdr.layout_abi = layout_abi;
    hdr.payload_align_bytes = nax_align_bytes;
    hdr.header_crc32 = sioq.crc32c(std.mem.asBytes(&hdr), 0);

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.testing.allocator);
    try buf.appendSlice(std.testing.allocator, std.mem.asBytes(&hdr));
    for (descs) |d| try buf.appendSlice(std.testing.allocator, std.mem.asBytes(&d));
    if (buf.items.len < nax_align_bytes) try buf.appendNTimes(std.testing.allocator, 0, nax_align_bytes - buf.items.len);
    try buf.appendSlice(std.testing.allocator, payload);
    try tmp.writeFile(io, .{ .sub_path = name, .data = buf.items });
}

fn makeDesc(
    name: []const u8,
    shard: u32,
    tier: u32,
    scale_mode: u32,
    act_mode: u32,
    rotation: u32,
    seed: u64,
    rows: u32,
    cols: u32,
    num_experts: u32,
    d_off: u64,
    d_len: u64,
    s_off: u64,
    s_len: u64,
) sioq.TensorDesc {
    var d = std.mem.zeroes(sioq.TensorDesc);
    @memcpy(d.name[0..name.len], name);
    d.shard_index = shard;
    d.tier = tier;
    d.act_mode = act_mode;
    d.rotation = rotation;
    d.scale_mode = scale_mode;
    d.rows = rows;
    d.cols = cols;
    d.num_experts = num_experts;
    d.data_offset = d_off;
    d.data_bytes = d_len;
    d.scale_offset = s_off;
    d.scale_bytes = s_len;
    d.rot_seed_right = seed;
    return d;
}

test "flint sioq_v098: SplitMix64 sign sequence matches sioq_math.c:sioq_gen_signs" {
    var got: [128]i8 = undefined;
    const seed: u64 = 0x510C000800000001;
    fillSplitMixSignsI8(seed, &got);

    var st_rng: u64 = seed +% 0x9E3779B97F4A7C15;
    st_rng = (st_rng ^ (st_rng >> 30)) *% 0xBF58476D1CE4E5B9;
    st_rng = (st_rng ^ (st_rng >> 27)) *% 0x94D049BB133111EB;
    const w0 = st_rng ^ (st_rng >> 31);
    for (0..64) |i| {
        const exp: i8 = if (((w0 >> @as(u6, @intCast(i))) & 1) != 0) 1 else -1;
        try std.testing.expectEqual(exp, got[i]);
    }
}

test "flint sioq_v098: multi-shard loader validates tiers, odd-N, mixed MoE rotations L18/L25/L30/L32, and rejects corruption" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);

    // Shard 0: HI6_LUT64 (odd N=5, K=128) + uniform HI6 (N=3, K=128) + BF16 embed (2x128)
    var p0: [nax_align_bytes]u8 = @splat(0);
    const lut_off: usize = 5 * 96; // 480 code bytes
    for (0..64) |i| p0[lut_off + i] = @intCast(i + 1);
    for (0..5) |i| {
        p0[lut_off + 64 + i * 2] = 0x00;
        p0[lut_off + 64 + i * 2 + 1] = 0x3C; // fp16 1.0
    }
    const uhi_sc_off: usize = 1024 + 3 * 96;
    for (0..3) |i| {
        p0[uhi_sc_off + i * 2] = 0x00;
        p0[uhi_sc_off + i * 2 + 1] = 0x3C;
    }

    // Shard 1: canonical stacked 3D HSQ4-G16 (d.rows = E * N = 2 * 3 = 6, K = 128, num_experts = 2)
    // for mixed-rotation MoE layers L18 (gate=NONE, up=H128), L25 (gate=H128, up=NONE), L30, L32.
    var p1: [nax_align_bytes]u8 = @splat(0);
    // Each bank: data = 6 * 64 = 384 B; super = 6 * 2 = 12 B; sub = 6 * 4 = 24 B; stride = 512 B
    for (0..8) |b| {
        const base = b * 512 + 384;
        for (0..6) |r| {
            p1[base + r * 2] = 0x00;
            p1[base + r * 2 + 1] = 0x38; // fp16 0.5
        }
    }

    const seed_a: u64 = 0x1111222233334444;
    const seed_b: u64 = 0x5555666677778888;
    const descs = [_]sioq.TensorDesc{
        makeDesc("lm_head", 0, tier_hi6, scale_hi6_lut64_g128, act_i8_blk128, rot_h128, seed_a, 5, 128, 1, nax_align_bytes, 480, nax_align_bytes + lut_off, 74),
        makeDesc("model.layers.0.mlp.gate_up_proj", 0, tier_hi6, scale_hi_g128_f16, act_i8_blk128, rot_h128, seed_a, 3, 128, 1, nax_align_bytes + 1024, 288, nax_align_bytes + uhi_sc_off, 6),
        makeDesc("model.embed_tokens.weight", 0, tier_bf16, scale_none, 0, rot_none, 0, 2, 128, 1, nax_align_bytes + 2048, 512, nax_align_bytes + 2048, 0),
        makeDesc("model.layers.18.mlp.experts.gate_proj", 1, tier_hsq4, scale_hsq4_row_u4_g16, 2, rot_none, 0, 6, 128, 2, nax_align_bytes + 0 * 512, 384, nax_align_bytes + 0 * 512 + 384, 36),
        makeDesc("model.layers.18.mlp.experts.up_proj", 1, tier_hsq4, scale_hsq4_row_u4_g16, 2, rot_h128, seed_a, 6, 128, 2, nax_align_bytes + 1 * 512, 384, nax_align_bytes + 1 * 512 + 384, 36),
        makeDesc("model.layers.25.mlp.experts.gate_proj", 1, tier_hsq4, scale_hsq4_row_u4_g16, 2, rot_h128, seed_a, 6, 128, 2, nax_align_bytes + 2 * 512, 384, nax_align_bytes + 2 * 512 + 384, 36),
        makeDesc("model.layers.25.mlp.experts.up_proj", 1, tier_hsq4, scale_hsq4_row_u4_g16, 2, rot_none, 0, 6, 128, 2, nax_align_bytes + 3 * 512, 384, nax_align_bytes + 3 * 512 + 384, 36),
        makeDesc("model.layers.30.mlp.experts.gate_proj", 1, tier_hsq4, scale_hsq4_row_u4_g16, 2, rot_h128, seed_a, 6, 128, 2, nax_align_bytes + 4 * 512, 384, nax_align_bytes + 4 * 512 + 384, 36),
        makeDesc("model.layers.30.mlp.experts.up_proj", 1, tier_hsq4, scale_hsq4_row_u4_g16, 2, rot_h128, seed_b, 6, 128, 2, nax_align_bytes + 5 * 512, 384, nax_align_bytes + 5 * 512 + 384, 36),
        makeDesc("model.layers.32.mlp.experts.gate_proj", 1, tier_hsq4, scale_hsq4_row_u4_g16, 2, rot_none, 0, 6, 128, 2, nax_align_bytes + 6 * 512, 384, nax_align_bytes + 6 * 512 + 384, 36),
        makeDesc("model.layers.32.mlp.experts.up_proj", 1, tier_hsq4, scale_hsq4_row_u4_g16, 2, rot_h128, seed_a, 6, 128, 2, nax_align_bytes + 7 * 512, 384, nax_align_bytes + 7 * 512 + 384, 36),
    };
    try writeSyntheticShard(tmp.dir, t.io, "model-00000.sioq", 0, 2, layout_abi_nax, &descs, &p0);
    try writeSyntheticShard(tmp.dir, t.io, "model-00001.sioq", 1, 2, layout_abi_nax, &.{}, &p1);

    try t.expect(hasV098Container(t.io, path));
    var c = try Container.open(t.allocator, path);
    defer c.deinit();

    try t.expectEqual(@as(u32, 2), c.summary.shards);
    try t.expectEqual(@as(u32, 8), c.summary.hsq4_count);
    try t.expectEqual(@as(u32, 3), c.summary.hsq4_rot_none);
    try t.expectEqual(@as(u32, 5), c.summary.hsq4_rot_h128);
    try t.expectEqual(@as(u32, 1), c.summary.hi6_lut64_count);
    try t.expectEqual(@as(u32, 1), c.summary.hi6_count);
    try t.expectEqual(@as(u32, 1), c.summary.bf16_count);

    // Every one of L18, L25, L30, L32 must report canShareInput == false!
    for ([_][]const u8{ "18", "25", "30", "32" }) |lid| {
        var gb: [64]u8 = undefined;
        var ub: [64]u8 = undefined;
        const g = c.lookup(try std.fmt.bufPrint(&gb, "layers.{s}.mlp.experts.gate_proj", .{lid})).?;
        const u = c.lookup(try std.fmt.bufPrint(&ub, "layers.{s}.mlp.experts.up_proj", .{lid})).?;
        try t.expectEqual(@as(u32, 3), g.rows); // per-expert N = 3 (odd-N!)
        try t.expectEqual(@as(u64, 6), g.total_rows);
        try t.expectEqual(@as(u32, 2), g.num_experts);
        try t.expect(!canShareInput(g, u));
    }
    // Identical rotation & seed shares safely.
    try t.expect(canShareInput(c.lookup("layers.18.mlp.experts.gate_proj").?, c.lookup("layers.25.mlp.experts.up_proj").?));
    try t.expect(canShareInput(c.lookup("layers.18.mlp.experts.up_proj").?, c.lookup("layers.25.mlp.experts.gate_proj").?));

    // Reject illegal 0x80 LUT byte.
    p0[lut_off + 3] = 0x80;
    try writeSyntheticShard(tmp.dir, t.io, "model-00000.sioq", 0, 2, layout_abi_nax, &descs, &p0);
    try t.expectError(error.InvalidSioqLut, Container.open(t.allocator, path));
    p0[lut_off + 3] = 4;

    // Reject negative FP16 scale.
    p0[lut_off + 64 + 1] = 0xBC; // -1.0
    try writeSyntheticShard(tmp.dir, t.io, "model-00000.sioq", 0, 2, layout_abi_nax, &descs, &p0);
    try t.expectError(error.InvalidSioqScale, Container.open(t.allocator, path));
    p0[lut_off + 64 + 1] = 0x3C;

    // Reject non-NAX layout_abi.
    try writeSyntheticShard(tmp.dir, t.io, "model-00000.sioq", 0, 2, 4, &descs, &p0);
    try t.expect(!hasV098Container(t.io, path));
    try t.expectError(error.UnsupportedLayoutAbi, Container.open(t.allocator, path));

    // Reject unknown rotation mode.
    var bad_descs = descs;
    bad_descs[3].rotation = 2;
    try writeSyntheticShard(tmp.dir, t.io, "model-00000.sioq", 0, 2, layout_abi_nax, &bad_descs, &p0);
    try t.expectError(error.UnsupportedSioqRotation, Container.open(t.allocator, path));
}
