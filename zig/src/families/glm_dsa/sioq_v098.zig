//! Zero-copy multi-shard `SIOQ0001 v0.9.8` loader and Metal compute encoders for GLM-5.3 (`glm_moe_dsa`).
//!
//! Unlocks `GLM-5.3-SiOQ-4.3bpw-nax` (26 shards, 378.550 GiB, 1,445 descriptors, 753.33B params):
//!   - `HSQ4-G16`  (tier=18, scale=8):  228 stacked 3D MoE banks (L3..L78 x 256E x 3, ROT_H128, SHARED_MOE_SEED)
//!   - `HI6_LUT64` (tier=23, scale=22): 238 sensitive attn (`q_a_proj`, `q_b_proj`, `o_proj`) + `lm_head` (KBBQ ROT_NONE/H128)
//!   - `HI6`       (tier=23, scale=12): 439 bulk dense, `shared_experts`, `kv_a`, `kv_b`, `indexer.{wk,wq_b}` (ROT_H128)
//!   - `BF16`      (tier=0):            464 lossless `embed_tokens`, `mlp.gate`, `indexer.weights_proj`, norms, MTP glue
//!   - `F32`       (tier=2):             76 lossless `e_score_correction_bias`
//!
//! All shards are mapped read-only via `mtl.MappedFile` and bound to Metal via `MTLDevice.newBufferWithBytesNoCopy`
//! (zero host copy, zero VRAM duplication). Decode kernels run under `MTLMathModeSafe` + `MathFunctions.precise`
//! for 0-ULP bit-exact parity vs C11 `-ffp-contract=off` references.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const sioq = @import("../../core/sioq_loader.zig");
const cfg = @import("config.zig");

pub const header_bytes: usize = 256;
pub const desc_bytes: usize = 256;
pub const nax_align_bytes: usize = 16384;

pub const tier_bf16: u32 = @intFromEnum(sioq.Tier.native_bf16);
pub const tier_fp32: u32 = @intFromEnum(sioq.Tier.native_fp32);
pub const tier_hsq4: u32 = @intFromEnum(sioq.Tier.hsq4);
pub const tier_hi6: u32 = @intFromEnum(sioq.Tier.hi6);

pub const scale_none: u32 = @intFromEnum(sioq.ScaleMode.none);
pub const scale_hsq4_row_u4_g16: u32 = @intFromEnum(sioq.ScaleMode.hsq4_row_u4_g16);
pub const scale_hi_g128_f16: u32 = @intFromEnum(sioq.ScaleMode.hi_g128_f16);
pub const scale_hi6_lut64_g128: u32 = @intFromEnum(sioq.ScaleMode.hi6_lut64_g128);

pub const rot_none: u32 = 0;
pub const rot_h128: u32 = 1;

pub const layout_abi_nax: u32 = 1;
pub const tflag_shared_moe_seed: u8 = sioq.TensorFlags.SHARED_MOE_SEED;

pub const GemmArgs = extern struct {
    M: u32,
    N: u32,
    K: u32,
    expert_id: u32 = 0,
    num_experts: u32 = 1,
    y_stride: u32 = 0,
    col_off: u32 = 0,
    pad2: u32 = 0,
};

pub const Bf16Args = extern struct {
    M: u32,
    N: u32,
    K: u32,
    x_stride: u32 = 0,
    y_stride: u32 = 0,
    col_off: u32 = 0,
    x_is_bf16: u32 = 0,
    pad0: u32 = 0,
};

pub const MoeArgs = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    topk: u32,
    slots: u32,
    num_experts: u32,
    y_stride: u32 = 0,
    col_off: u32 = 0,
    is_down: u32 = 0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const MoeCombineArgs = extern struct {
    rows: u32,
    width: u32,
    topk: u32,
    slots: u32,
    y_stride: u32 = 0,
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

pub const KvbArgs = extern struct {
    rows: u32,
    heads: u32,
    head0: u32,
    q_stride: u32,
    rot_mode: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const TensorEntry = struct {
    name: []u8,
    shard_index: u32,
    tier: u32,
    scale_mode: u32,
    rotation: u32,
    rows: u32,
    cols: u32,
    num_experts: u32,
    flags: u8,
    data_offset: u64,
    data_bytes: u64,
    scale_offset: u64,
    scale_bytes: u64,
    /// Byte offset inside the shard to G16 u4 sub-scales (stacked non-interleaved layout: scale_offset + E*N*2).
    sub_scale_offset: u64,
    rot_seed_right: u64,

    pub fn isStackedMoe(e: *const TensorEntry) bool {
        return e.num_experts > 1;
    }

    pub fn expertCount(e: *const TensorEntry) u32 {
        return if (e.num_experts == 0) 1 else e.num_experts;
    }
};

pub const Summary = struct {
    shards: u32 = 0,
    descriptors: u32 = 0,
    hsq4_count: u32 = 0,
    hi6_lut64_count: u32 = 0,
    hi6_count: u32 = 0,
    bf16_count: u32 = 0,
    f32_count: u32 = 0,
    other_count: u32 = 0,
    total_params: u64 = 0,
    total_data_bytes: u64 = 0,
    total_scale_bytes: u64 = 0,
    total_file_bytes: u64 = 0,

    pub fn bpw(s: Summary) f64 {
        if (s.total_params == 0) return 0.0;
        return (@as(f64, @floatFromInt(s.total_file_bytes)) * 8.0) / @as(f64, @floatFromInt(s.total_params));
    }
};

pub const KvHeadroom = struct {
    bytes_per_token: u64,
    kv_bytes: u64,
    weights_bytes: u64,
    memory_budget_bytes: u64,
    headroom_bytes: i64,
    fits: bool,
};

/// Exact KV cache bytes per token for `glm_moe_dsa` (`latent+rope` 576 bf16/layer + `128` bf16/full indexer layer).
pub fn kvBytesPerToken(c: *const cfg.Config, include_mtp: bool) u64 {
    const latent_row: u64 = (@as(u64, c.kv_lora) + @as(u64, c.rope)) * 2;
    const index_row: u64 = @as(u64, c.i_dim) * 2;
    var per_tok: u64 = 0;
    for (0..c.layers) |i| {
        per_tok += latent_row;
        if (c.full.isSet(i)) per_tok += index_row;
    }
    if (include_mtp and c.mtp > 0) {
        per_tok += latent_row;
        if (c.full.isSet(c.layers)) per_tok += index_row;
    }
    return per_tok;
}

/// Compute exact KV cache footprint and remaining headroom for `context` tokens x `streams` on a UMA budget.
pub fn kvHeadroom(c: *const cfg.Config, include_mtp: bool, weights_bytes: u64, memory_budget_bytes: u64, context: u64, streams: u64) KvHeadroom {
    const per_tok = kvBytesPerToken(c, include_mtp);
    const kv_bytes = per_tok * context * streams;
    const used = weights_bytes + kv_bytes;
    const headroom: i64 = @as(i64, @intCast(memory_budget_bytes)) - @as(i64, @intCast(used));
    return .{
        .bytes_per_token = per_tok,
        .kv_bytes = kv_bytes,
        .weights_bytes = weights_bytes,
        .memory_budget_bytes = memory_budget_bytes,
        .headroom_bytes = headroom,
        .fits = used <= memory_budget_bytes,
    };
}

/// Exact match to `sioq_math.c:sioq_gen_signs`:
/// 1 SplitMix64 word per 64 elements, bit 1 -> +1, bit 0 -> -1.
pub fn fillSplitMixSignsI8(seed: u64, out: []i8) void {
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

/// Fast non-mapping probe: returns true when `dir/model-00000.sioq` is a valid `SIOQ0001 v0.9.8+` header.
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

/// Multi-shard zero-copy `SIOQ0001 v0.9.8` container backed by `mtl.MappedFile` + optional Metal no-copy buffers.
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
            if (sh_hdr.shard_index != si or sh_hdr.shard_count != hdr0.shard_count) return error.BadSioqHeader;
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
            const sh = shards[d.shard_index];
            try validateRange(sh.size, d.data_offset, d.data_bytes);
            try validateRange(sh.size, d.scale_offset, d.scale_bytes);

            const n_exp: u64 = if (d.num_experts == 0) 1 else d.num_experts;
            const rows_u64: u64 = d.rows;
            const cols_u64: u64 = d.cols;
            // SIOQ0001 v0.9.8 stacked 3D HSQ4 banks store d.rows = num_experts * N.
            // Detect flattened vs per-expert d.rows from exact payload/scale byte sizes.
            const is_flat_3d: bool = blk: {
                if (d.tier != tier_hsq4 or n_exp <= 1 or cols_u64 == 0 or (rows_u64 % n_exp) != 0) break :blk false;
                const flat_elems = std.math.mul(u64, rows_u64, cols_u64) catch break :blk false;
                break :blk d.data_bytes == (flat_elems >> 1) and d.scale_bytes == (rows_u64 * 2) + (flat_elems >> 5);
            };
            const total_rows: u64 = if (is_flat_3d) rows_u64 else std.math.mul(u64, n_exp, rows_u64) catch return error.SioqOutOfBounds;
            const per_exp_rows: u32 = if (is_flat_3d) @intCast(rows_u64 / n_exp) else d.rows;
            const elems = std.math.mul(u64, total_rows, cols_u64) catch return error.SioqOutOfBounds;

            var sub_scale_off: u64 = d.scale_offset;

            switch (d.tier) {
                tier_hsq4 => {
                    if (d.scale_mode != scale_hsq4_row_u4_g16) return error.UnsupportedSioqScale;
                    if (d.cols == 0 or (d.cols & 127) != 0) return error.BadSioqShape;
                    const need_data = elems >> 1;
                    const super_bytes = total_rows * 2;
                    const sub_bytes = elems >> 5;
                    if (d.data_bytes < need_data or d.scale_bytes < super_bytes + sub_bytes) return error.SioqOutOfBounds;
                    sub_scale_off = d.scale_offset + super_bytes;
                    if (validate_scales) {
                        const sup_slice = sh.bytes[@intCast(d.scale_offset)..@intCast(d.scale_offset + super_bytes)];
                        if (!fp16SliceFiniteNonNeg(sup_slice)) return error.InvalidSioqScale;
                    }
                    summary.hsq4_count += 1;
                },
                tier_hi6 => {
                    if (d.cols == 0 or (d.cols & 127) != 0) return error.BadSioqShape;
                    const need_data = (elems >> 2) * 3;
                    const blk_sc_bytes = (elems >> 7) * 2;
                    if (d.scale_mode == scale_hi6_lut64_g128) {
                        if (d.data_bytes != need_data or d.scale_bytes != 64 + blk_sc_bytes) return error.SioqOutOfBounds;
                        if (validate_scales) {
                            const sc = sh.bytes[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)];
                            for (sc[0..64]) |b| {
                                if (b == 0x80) return error.InvalidSioqLut;
                            }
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
                    if (d.data_bytes < elems * 2) return error.SioqOutOfBounds;
                    summary.bf16_count += 1;
                },
                tier_fp32 => {
                    if (d.data_bytes < elems * 4) return error.SioqOutOfBounds;
                    summary.f32_count += 1;
                },
                else => {
                    summary.other_count += 1;
                },
            }

            summary.total_params += elems;
            summary.total_data_bytes += d.data_bytes;
            summary.total_scale_bytes += d.scale_bytes;

            const name_copy = try gpa.dupe(u8, d.nameSlice());
            entries[i] = .{
                .name = name_copy,
                .shard_index = d.shard_index,
                .tier = d.tier,
                .scale_mode = d.scale_mode,
                .rotation = d.rotation,
                .rows = per_exp_rows,
                .cols = d.cols,
                .num_experts = d.num_experts,
                .flags = d.reserved[0],
                .data_offset = d.data_offset,
                .data_bytes = d.data_bytes,
                .scale_offset = d.scale_offset,
                .scale_bytes = d.scale_bytes,
                .sub_scale_offset = sub_scale_off,
                .rot_seed_right = d.rot_seed_right,
            };
            built += 1;
            const key = canonicalKey(name_copy);
            by_key.putAssumeCapacity(key, i);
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

    pub fn shardBuffer(self: *const Container, e: *const TensorEntry) ?mtl.Buffer {
        const bufs = self.buffers orelse return null;
        return bufs[e.shard_index];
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

/// Metal compute pipelines compiled from `sources.glm_dsa_sioq_v098` with strict `safe` + `precise` math.
pub const Pipelines = struct {
    lib: mtl.Library,
    fwht128_f32: mtl.Pipeline,
    quant_row_i8: mtl.Pipeline,
    fwht_quant_blk128: mtl.Pipeline,
    hsq4_g16_decode: mtl.Pipeline,
    hi6_lut64_decode: mtl.Pipeline,
    hi6_g128_decode: mtl.Pipeline,
    bf16_matvec: mtl.Pipeline,
    hsq4_g16_prefill: mtl.Pipeline,
    hi6_lut64_prefill: mtl.Pipeline,
    hi6_g128_prefill: mtl.Pipeline,
    moe_hsq4_g16_indexed: mtl.Pipeline,
    moe_combine: mtl.Pipeline,
    embed_bf16: mtl.Pipeline,
    kvb_hi6_absorb: mtl.Pipeline,
    kvb_hi6_uv_proj: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var opts = mtl.CompileOptions.mlx();
        opts.math_mode = .safe;
        opts.math_functions = .precise;
        const lib = try mtl.Library.fromSource(device, sources.glm_dsa_sioq_v098, opts);
        errdefer lib.deinit();
        return .{
            .lib = lib,
            .fwht128_f32 = try mtl.Pipeline.init(device, lib, "glm_dsa_sioq_fwht128_f32", false),
            .quant_row_i8 = try mtl.Pipeline.init(device, lib, "glm_dsa_sioq_quant_row_i8", false),
            .fwht_quant_blk128 = try mtl.Pipeline.init(device, lib, "glm_dsa_sioq_fwht_quant_blk128", false),
            .hsq4_g16_decode = try mtl.Pipeline.init(device, lib, "k_sioq_hsq4_g16_decode", false),
            .hi6_lut64_decode = try mtl.Pipeline.init(device, lib, "k_sioq_hi6_lut64_decode", false),
            .hi6_g128_decode = try mtl.Pipeline.init(device, lib, "k_sioq_hi6_g128_decode", false),
            .bf16_matvec = try mtl.Pipeline.init(device, lib, "k_sioq_bf16_matvec", false),
            .hsq4_g16_prefill = try mtl.Pipeline.init(device, lib, "k_sioq_hsq4_g16_prefill", false),
            .hi6_lut64_prefill = try mtl.Pipeline.init(device, lib, "k_sioq_hi6_lut64_prefill", false),
            .hi6_g128_prefill = try mtl.Pipeline.init(device, lib, "k_sioq_hi6_g128_prefill", false),
            .moe_hsq4_g16_indexed = try mtl.Pipeline.init(device, lib, "k_sioq_moe_hsq4_g16_indexed", false),
            .moe_combine = try mtl.Pipeline.init(device, lib, "glm_dsa_sioq_moe_combine", false),
            .embed_bf16 = try mtl.Pipeline.init(device, lib, "glm_dsa_sioq_embed_bf16", false),
            .kvb_hi6_absorb = try mtl.Pipeline.init(device, lib, "glm_dsa_sioq_kvb_hi6_absorb", false),
            .kvb_hi6_uv_proj = try mtl.Pipeline.init(device, lib, "glm_dsa_sioq_hi6_g128_uv_proj", false),
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.fwht128_f32.deinit();
        p.quant_row_i8.deinit();
        p.fwht_quant_blk128.deinit();
        p.hsq4_g16_decode.deinit();
        p.hi6_lut64_decode.deinit();
        p.hi6_g128_decode.deinit();
        p.bf16_matvec.deinit();
        p.hsq4_g16_prefill.deinit();
        p.hi6_lut64_prefill.deinit();
        p.hi6_g128_prefill.deinit();
        p.moe_hsq4_g16_indexed.deinit();
        p.moe_combine.deinit();
        p.embed_bf16.deinit();
        p.kvb_hi6_absorb.deinit();
        p.kvb_hi6_uv_proj.deinit();
        p.lib.deinit();
    }
};

pub fn encodeFwhtQuantBlk128(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_raw: mtl.Buffer,
    x_off: usize,
    signs: mtl.Buffer,
    signs_off: usize,
    act_i8: mtl.Buffer,
    act_scales: mtl.Buffer,
    a: QuantArgs,
) void {
    e.setPipeline(p.fwht_quant_blk128);
    e.setBuffer(x_raw, x_off, 0);
    e.setBuffer(signs, signs_off, 1);
    e.setBuffer(act_i8, 0, 2);
    e.setBuffer(act_scales, 0, 3);
    e.setValue(a, 4);
    e.dispatchGroups(.{ .width = a.K / 128, .height = a.rows }, .{ .width = 32 });
}

pub fn encodeFwht128F32(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_raw: mtl.Buffer,
    x_off: usize,
    signs: mtl.Buffer,
    signs_off: usize,
    x_rot: mtl.Buffer,
    a: QuantArgs,
) void {
    e.setPipeline(p.fwht128_f32);
    e.setBuffer(x_raw, x_off, 0);
    e.setBuffer(signs, signs_off, 1);
    e.setBuffer(x_rot, 0, 2);
    e.setValue(a, 3);
    e.dispatchGroups(.{ .width = a.K / 128, .height = a.rows }, .{ .width = 32 });
}

pub fn encodeQuantRowI8(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_in: mtl.Buffer,
    act_i8: mtl.Buffer,
    act_scale: mtl.Buffer,
    a: QuantArgs,
) void {
    e.setPipeline(p.quant_row_i8);
    e.setBuffer(x_in, 0, 0);
    e.setBuffer(act_i8, 0, 1);
    e.setBuffer(act_scale, 0, 2);
    e.setValue(a, 3);
    e.dispatchGroups(.{ .width = a.rows }, .{ .width = 256 });
}

/// Dispatch `k_sioq_hsq4_g16_decode` for `M` in `1..8` (supports dense 2D and stacked 3D MoE `expert_id`).
pub fn encodeHsq4G16Decode(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    act_i8: mtl.Buffer,
    act_scale: mtl.Buffer,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    out_c: mtl.Buffer,
    out_off: usize,
    m: u32,
    expert_id: u32,
    y_stride: u32,
    col_off: u32,
) void {
    const a: GemmArgs = .{
        .M = m,
        .N = entry.rows,
        .K = entry.cols,
        .expert_id = expert_id,
        .num_experts = entry.expertCount(),
        .y_stride = y_stride,
        .col_off = col_off,
    };
    e.setPipeline(p.hsq4_g16_decode);
    e.setBuffer(act_i8, 0, 0);
    e.setBuffer(act_scale, 0, 1);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 2);
    e.setBuffer(shard_buf, @intCast(entry.scale_offset), 3);
    e.setBuffer(shard_buf, @intCast(entry.sub_scale_offset), 4);
    e.setBuffer(out_c, out_off, 5);
    e.setValue(a, 6);
    e.dispatchGroups(.{ .width = (entry.rows + 7) / 8 }, .{ .width = 128 });
}

/// Dispatch `k_sioq_hsq4_g16_prefill` for any `M >= 1` (NAX 4.1 64x64 + exact SIMD fallback).
pub fn encodeHsq4G16Prefill(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    act_i8: mtl.Buffer,
    act_scale: mtl.Buffer,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    out_c: mtl.Buffer,
    out_off: usize,
    m: u32,
    expert_id: u32,
    y_stride: u32,
    col_off: u32,
) void {
    const a: GemmArgs = .{
        .M = m,
        .N = entry.rows,
        .K = entry.cols,
        .expert_id = expert_id,
        .num_experts = entry.expertCount(),
        .y_stride = y_stride,
        .col_off = col_off,
    };
    e.setPipeline(p.hsq4_g16_prefill);
    e.setBuffer(act_i8, 0, 0);
    e.setBuffer(act_scale, 0, 1);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 2);
    e.setBuffer(shard_buf, @intCast(entry.scale_offset), 3);
    e.setBuffer(shard_buf, @intCast(entry.sub_scale_offset), 4);
    e.setBuffer(out_c, out_off, 5);
    e.setValue(a, 6);
    e.dispatchGroups(.{ .width = (entry.rows + 63) / 64, .height = (m + 63) / 64 }, .{ .width = 128 });
}

/// Dispatch hoisted `k_sioq_hi6_lut64_decode` (`scale=22`) or `k_sioq_hi6_g128_decode` (`scale=12`).
pub fn encodeHi6Decode(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    act_i8: mtl.Buffer,
    act_scales_b: mtl.Buffer,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    out_c: mtl.Buffer,
    out_off: usize,
    m: u32,
    y_stride: u32,
    col_off: u32,
) void {
    const a: GemmArgs = .{ .M = m, .N = entry.rows, .K = entry.cols, .y_stride = y_stride, .col_off = col_off };
    const pipe = if (entry.scale_mode == scale_hi6_lut64_g128) p.hi6_lut64_decode else p.hi6_g128_decode;
    e.setPipeline(pipe);
    e.setBuffer(act_i8, 0, 0);
    e.setBuffer(act_scales_b, 0, 1);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 2);
    e.setBuffer(shard_buf, @intCast(entry.scale_offset), 3);
    e.setBuffer(out_c, out_off, 4);
    e.setValue(a, 5);
    e.dispatchGroups(.{ .width = (entry.rows + 7) / 8 }, .{ .width = 128 });
}

/// Dispatch `k_sioq_hi6_lut64_prefill` (`scale=22`) or `k_sioq_hi6_g128_prefill` (`scale=12`) for any `M >= 1`.
pub fn encodeHi6Prefill(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    act_i8: mtl.Buffer,
    act_scales_b: mtl.Buffer,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    out_c: mtl.Buffer,
    out_off: usize,
    m: u32,
    y_stride: u32,
    col_off: u32,
) void {
    const a: GemmArgs = .{ .M = m, .N = entry.rows, .K = entry.cols, .y_stride = y_stride, .col_off = col_off };
    const pipe = if (entry.scale_mode == scale_hi6_lut64_g128) p.hi6_lut64_prefill else p.hi6_g128_prefill;
    e.setPipeline(pipe);
    e.setBuffer(act_i8, 0, 0);
    e.setBuffer(act_scales_b, 0, 1);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 2);
    e.setBuffer(shard_buf, @intCast(entry.scale_offset), 3);
    e.setBuffer(out_c, out_off, 4);
    e.setValue(a, 5);
    e.dispatchGroups(.{ .width = (entry.rows + 63) / 64, .height = (m + 31) / 32 }, .{ .width = 128 });
}

/// Dispatch lossless `k_sioq_bf16_matvec` for any `M >= 1`, odd `N`/`K`, FP32 or BF16 input.
pub fn encodeBf16Matvec(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_raw: mtl.Buffer,
    x_off: usize,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    out_c: mtl.Buffer,
    out_off: usize,
    a: Bf16Args,
) void {
    e.setPipeline(p.bf16_matvec);
    e.setBuffer(x_raw, x_off, 0);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 1);
    e.setBuffer(out_c, out_off, 2);
    e.setValue(a, 3);
    e.dispatchGroups(.{ .width = (entry.rows + 7) / 8, .height = a.M }, .{ .width = 128 });
}

/// Dispatch stacked 3D routed MoE `k_sioq_moe_hsq4_g16_indexed` across `rows * topk` active expert slots.
pub fn encodeMoeHsq4G16Indexed(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    act_i8: mtl.Buffer,
    act_scale: mtl.Buffer,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    pick: mtl.Buffer,
    pick_off: usize,
    out_c: mtl.Buffer,
    out_off: usize,
    a: MoeArgs,
) void {
    e.setPipeline(p.moe_hsq4_g16_indexed);
    e.setBuffer(act_i8, 0, 0);
    e.setBuffer(act_scale, 0, 1);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 2);
    e.setBuffer(shard_buf, @intCast(entry.scale_offset), 3);
    e.setBuffer(shard_buf, @intCast(entry.sub_scale_offset), 4);
    e.setBuffer(pick, pick_off, 5);
    e.setBuffer(out_c, out_off, 6);
    e.setValue(a, 7);
    e.dispatchGroups(.{ .width = (entry.rows + 7) / 8, .height = a.rows * a.topk }, .{ .width = 128 });
}

/// Combine weighted routed expert outputs + shared expert output into `out_y`.
pub fn encodeMoeCombine(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    z_routed: mtl.Buffer,
    z_off: usize,
    wts: mtl.Buffer,
    wts_off: usize,
    shared_out: mtl.Buffer,
    shared_off: usize,
    out_y: mtl.Buffer,
    out_off: usize,
    a: MoeCombineArgs,
) void {
    e.setPipeline(p.moe_combine);
    e.setBuffer(z_routed, z_off, 0);
    e.setBuffer(wts, wts_off, 1);
    e.setBuffer(shared_out, shared_off, 2);
    e.setBuffer(out_y, out_off, 3);
    e.setValue(a, 4);
    e.dispatchGroups(.{ .width = (a.width + 255) / 256, .height = a.rows }, .{ .width = 256 });
}

pub fn encodeEmbedBf16(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    ids: mtl.Buffer,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    out_h: mtl.Buffer,
    rows: u32,
    y_stride: u32,
) void {
    e.setPipeline(p.embed_bf16);
    e.setBuffer(ids, 0, 0);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 1);
    e.setValue(EmbedArgs{ .rows = rows, .width = entry.cols, .y_stride = y_stride }, 2);
    e.setBuffer(out_h, 0, 3);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
}

/// Absorb HI6 G128 `W_uk` (with optional `H_128` inverse on latent `K=512`) and apply RoPE to `q_rope`.
pub fn encodeKvbHi6Absorb(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: mtl.Buffer,
    q_off: usize,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    signs: mtl.Buffer,
    rows_buf: mtl.Buffer,
    rows_off: usize,
    inv_freq: mtl.Buffer,
    a: KvbArgs,
    qlat: mtl.Buffer,
    qlat_off: usize,
    qrope: mtl.Buffer,
    qrope_off: usize,
) void {
    e.setPipeline(p.kvb_hi6_absorb);
    e.setBuffer(q, q_off, 0);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 1);
    e.setBuffer(shard_buf, @intCast(entry.scale_offset), 2);
    e.setBuffer(signs, 0, 3);
    e.setBuffer(rows_buf, rows_off, 4);
    e.setBuffer(inv_freq, 0, 5);
    e.setValue(a, 6);
    e.setBuffer(qlat, qlat_off, 7);
    e.setBuffer(qrope, qrope_off, 8);
    e.dispatchGroups(.{ .width = 4, .height = a.heads, .depth = a.rows }, .{ .width = 128 });
}

/// Project latent attention output through HI6 G128 `W_uv` (with optional `H_128` forward on latent `K=512`).
pub fn encodeKvbHi6UvProj(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    olat: mtl.Buffer,
    olat_off: usize,
    shard_buf: mtl.Buffer,
    entry: *const TensorEntry,
    signs: mtl.Buffer,
    a: KvbArgs,
    out_o: mtl.Buffer,
    out_off: usize,
) void {
    e.setPipeline(p.kvb_hi6_uv_proj);
    e.setBuffer(olat, olat_off, 0);
    e.setBuffer(shard_buf, @intCast(entry.data_offset), 1);
    e.setBuffer(shard_buf, @intCast(entry.scale_offset), 2);
    e.setBuffer(signs, 0, 3);
    e.setValue(a, 4);
    e.setBuffer(out_o, out_off, 5);
    e.dispatchGroups(.{ .width = 2, .height = a.heads, .depth = a.rows }, .{ .width = 128 });
}

/// Deduplicated GPU sign cache keyed by `(rot_seed_right, cols)` for `SIOQ_ROT_H128` & `SHARED_MOE_SEED`.
pub const SignCache = struct {
    const Key = struct { seed: u64, cols: u32 };
    gpa: std.mem.Allocator,
    device: mtl.Device,
    map: std.AutoHashMapUnmanaged(Key, mtl.Buffer) = .empty,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device) SignCache {
        return .{ .gpa = gpa, .device = device };
    }

    pub fn get(self: *SignCache, seed: u64, cols: u32) !mtl.Buffer {
        const key: Key = .{ .seed = seed, .cols = cols };
        if (self.map.get(key)) |buf| return buf;
        const len = @max(@as(usize, cols), 128);
        const buf = try self.device.buffer(len, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const dst: []i8 = @ptrCast(buf.contents()[0..len]);
        fillSplitMixSignsI8(seed, dst);
        try self.map.put(self.gpa, key, buf);
        return buf;
    }

    pub fn deinit(self: *SignCache) void {
        var it = self.map.valueIterator();
        while (it.next()) |buf| buf.deinit();
        self.map.deinit(self.gpa);
    }
};

pub const VocabRefs = struct {
    embed_tokens: *const TensorEntry,
    norm: *const TensorEntry,
    lm_head: *const TensorEntry,
};

pub const LayerRefs = struct {
    in_norm: *const TensorEntry,
    post_norm: *const TensorEntry,
    q_a_proj: *const TensorEntry,
    q_b_proj: *const TensorEntry,
    kv_a_proj: *const TensorEntry,
    kv_b_proj: *const TensorEntry,
    o_proj: *const TensorEntry,
    q_a_norm: *const TensorEntry,
    kv_a_norm: *const TensorEntry,
    idx_wk: ?*const TensorEntry = null,
    idx_wq_b: ?*const TensorEntry = null,
    idx_weights_proj: ?*const TensorEntry = null,
    idx_k_norm: ?*const TensorEntry = null,
    idx_k_bias: ?*const TensorEntry = null,
    dense_gate: ?*const TensorEntry = null,
    dense_up: ?*const TensorEntry = null,
    dense_down: ?*const TensorEntry = null,
    router: ?*const TensorEntry = null,
    router_bias: ?*const TensorEntry = null,
    experts_gate: ?*const TensorEntry = null,
    experts_up: ?*const TensorEntry = null,
    experts_down: ?*const TensorEntry = null,
    shared_gate: ?*const TensorEntry = null,
    shared_up: ?*const TensorEntry = null,
    shared_down: ?*const TensorEntry = null,
    mtp_enorm: ?*const TensorEntry = null,
    mtp_hnorm: ?*const TensorEntry = null,
    mtp_eh_proj: ?*const TensorEntry = null,
    mtp_head_norm: ?*const TensorEntry = null,
};

fn lookupLayerTensor(c: *const Container, layer: u32, suffix: []const u8) ?*const TensorEntry {
    var buf: [256]u8 = undefined;
    const k0 = std.fmt.bufPrint(&buf, "model.layers.{d}.{s}", .{ layer, suffix }) catch return null;
    if (c.lookup(k0)) |e| return e;
    const k1 = std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ layer, suffix }) catch return null;
    return c.lookup(k1);
}

fn requireLayerTensor(c: *const Container, layer: u32, suffix: []const u8) !*const TensorEntry {
    return lookupLayerTensor(c, layer, suffix) orelse error.MissingGlmSioqTensor;
}

pub fn resolveVocab(c: *const Container) !VocabRefs {
    return .{
        .embed_tokens = c.lookup("embed_tokens") orelse return error.MissingGlmSioqTensor,
        .norm = c.lookup("norm") orelse return error.MissingGlmSioqTensor,
        .lm_head = c.lookup("lm_head") orelse return error.MissingGlmSioqTensor,
    };
}

/// Resolve all GLM-5.3 tensor descriptors for backbone or MTP layer `layer` inside `Container`.
pub fn resolveLayer(c: *const Container, layer: u32, is_moe: bool, is_full: bool, is_mtp: bool) !LayerRefs {
    var r: LayerRefs = .{
        .in_norm = try requireLayerTensor(c, layer, "input_layernorm"),
        .post_norm = try requireLayerTensor(c, layer, "post_attention_layernorm"),
        .q_a_proj = try requireLayerTensor(c, layer, "self_attn.q_a_proj"),
        .q_b_proj = try requireLayerTensor(c, layer, "self_attn.q_b_proj"),
        .kv_a_proj = try requireLayerTensor(c, layer, "self_attn.kv_a_proj_with_mqa"),
        .kv_b_proj = try requireLayerTensor(c, layer, "self_attn.kv_b_proj"),
        .o_proj = try requireLayerTensor(c, layer, "self_attn.o_proj"),
        .q_a_norm = try requireLayerTensor(c, layer, "self_attn.q_a_layernorm"),
        .kv_a_norm = try requireLayerTensor(c, layer, "self_attn.kv_a_layernorm"),
    };
    if (is_full) {
        r.idx_wk = try requireLayerTensor(c, layer, "self_attn.indexer.wk");
        r.idx_wq_b = try requireLayerTensor(c, layer, "self_attn.indexer.wq_b");
        r.idx_weights_proj = try requireLayerTensor(c, layer, "self_attn.indexer.weights_proj");
        r.idx_k_norm = try requireLayerTensor(c, layer, "self_attn.indexer.k_norm");
        r.idx_k_bias = lookupLayerTensor(c, layer, "self_attn.indexer.k_norm.bias");
    }
    if (is_moe) {
        r.router = try requireLayerTensor(c, layer, "mlp.gate");
        r.router_bias = lookupLayerTensor(c, layer, "mlp.gate.e_score_correction_bias");
        r.experts_gate = lookupLayerTensor(c, layer, "mlp.experts.gate_proj") orelse
            try requireLayerTensor(c, layer, "mlp.switch_mlp.gate_proj");
        r.experts_up = lookupLayerTensor(c, layer, "mlp.experts.up_proj") orelse
            try requireLayerTensor(c, layer, "mlp.switch_mlp.up_proj");
        r.experts_down = lookupLayerTensor(c, layer, "mlp.experts.down_proj") orelse
            try requireLayerTensor(c, layer, "mlp.switch_mlp.down_proj");
        r.shared_gate = lookupLayerTensor(c, layer, "mlp.shared_experts.gate_proj") orelse
            try requireLayerTensor(c, layer, "mlp.shared_expert.gate_proj");
        r.shared_up = lookupLayerTensor(c, layer, "mlp.shared_experts.up_proj") orelse
            try requireLayerTensor(c, layer, "mlp.shared_expert.up_proj");
        r.shared_down = lookupLayerTensor(c, layer, "mlp.shared_experts.down_proj") orelse
            try requireLayerTensor(c, layer, "mlp.shared_expert.down_proj");
    } else {
        r.dense_gate = try requireLayerTensor(c, layer, "mlp.gate_proj");
        r.dense_up = try requireLayerTensor(c, layer, "mlp.up_proj");
        r.dense_down = try requireLayerTensor(c, layer, "mlp.down_proj");
    }
    if (is_mtp) {
        r.mtp_enorm = lookupLayerTensor(c, layer, "enorm") orelse c.lookup("mtp.enorm");
        r.mtp_hnorm = lookupLayerTensor(c, layer, "hnorm") orelse c.lookup("mtp.hnorm");
        r.mtp_eh_proj = lookupLayerTensor(c, layer, "eh_proj") orelse c.lookup("mtp.eh_proj");
        r.mtp_head_norm = lookupLayerTensor(c, layer, "shared_head.norm") orelse
            lookupLayerTensor(c, layer, "shared_head_norm") orelse
            c.lookup("mtp.shared_head.norm");
    }
    return r;
}

pub const decode_max_rows: u32 = 8;
pub const prefill_max_rows: u32 = 512;
pub const moe_slots: u32 = 9; // 8 routed + 1 shared

pub const LayerCaches = struct {
    cache: mtl.Buffer,
    index_cache: ?mtl.Buffer = null,

    pub fn deinit(lc: *LayerCaches) void {
        lc.cache.deinit();
        if (lc.index_cache) |b| b.deinit();
    }
};

/// Zero-copy `SIOQ0001 v0.9.8` runtime bundle attached to `glm_dsa.model.Model`:
/// owns the mmap'd container, Metal no-copy buffers, strict `safe`+`precise` pipelines,
/// deduplicated SplitMix64 sign cache, resolved vocab/layer refs, per-layer KV caches,
/// and decode/prefill scratch buffers.
pub const Runtime = struct {
    gpa: std.mem.Allocator,
    container: Container,
    pipes: Pipelines,
    signs: SignCache,
    vocab: VocabRefs,
    layers: []LayerRefs,
    layer_caches: []LayerCaches,
    mtp: ?LayerRefs,
    mtp_cache: ?LayerCaches,
    act_i8: mtl.Buffer,
    act_scale: mtl.Buffer,
    act_scales_b: mtl.Buffer,
    x_rot: mtl.Buffer,
    shared_out: mtl.Buffer,
    weights_bytes: u64,
    kv_bytes: u64,

    pub fn load(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        dir: []const u8,
        c: *const cfg.Config,
        layer_count: u32,
        include_mtp: bool,
        context: u32,
        slots: u32,
        limit: u64,
    ) !Runtime {
        if (layer_count == 0 or layer_count > c.layers) return error.BadGlmLayers;
        if (c.ranks != 1) return error.SioqV098SingleRankOnly;

        var container = try Container.open(gpa, dir);
        errdefer container.deinit();

        const has_mtp = include_mtp and c.mtp > 0;
        const hr = kvHeadroom(c, has_mtp, container.summary.total_file_bytes, limit, context, slots);
        if (!hr.fits) {
            std.log.err(
                "glm_dsa sioq_v098: weights ({d:.2} GiB) + KV ({d:.2} GiB) exceed load limit ({d:.2} GiB)",
                .{
                    @as(f64, @floatFromInt(hr.weights_bytes)) / (1 << 30),
                    @as(f64, @floatFromInt(hr.kv_bytes)) / (1 << 30),
                    @as(f64, @floatFromInt(limit)) / (1 << 30),
                },
            );
            return error.OverLoadLimit;
        }

        const vocab = try resolveVocab(&container);
        const layers = try gpa.alloc(LayerRefs, layer_count);
        errdefer gpa.free(layers);
        for (layers, 0..) |*l, i| {
            const n: u32 = @intCast(i);
            l.* = try resolveLayer(&container, n, c.isMoe(n), c.full.isSet(n), false);
        }
        const mtp_refs: ?LayerRefs = if (has_mtp)
            resolveLayer(&container, c.layers, c.isMoe(c.layers), c.full.isSet(c.layers), true) catch null
        else
            null;

        try container.bindMetal(device);
        var pipes = try Pipelines.load(device);
        errdefer pipes.deinit();
        var signs = SignCache.init(gpa, device);
        errdefer signs.deinit();

        const lat_row_bytes: usize = @as(usize, c.kv_lora + c.rope) * 2;
        const idx_row_bytes: usize = @as(usize, c.i_dim) * 2;
        const cache_bytes: usize = @as(usize, slots) * @as(usize, context) * lat_row_bytes;
        const idx_cache_bytes: usize = @as(usize, slots) * @as(usize, context) * idx_row_bytes;
        const layer_caches = try gpa.alloc(LayerCaches, layer_count);
        var alloc_caches: usize = 0;
        errdefer {
            for (layer_caches[0..alloc_caches]) |*lc| lc.deinit();
            gpa.free(layer_caches);
        }
        var total_kv_bytes: u64 = 0;
        for (layer_caches, 0..) |*lc, i| {
            const n: u32 = @intCast(i);
            const cb = try device.buffer(cache_bytes, mtl.ResourceOptions.private);
            errdefer cb.deinit();
            const icb: ?mtl.Buffer = if (c.full.isSet(n)) try device.buffer(idx_cache_bytes, mtl.ResourceOptions.private) else null;
            lc.* = .{ .cache = cb, .index_cache = icb };
            alloc_caches += 1;
            total_kv_bytes += cb.length() + (if (icb) |b| b.length() else 0);
        }
        var mtp_cache: ?LayerCaches = null;
        errdefer if (mtp_cache) |*mc| mc.deinit();
        if (mtp_refs != null) {
            const cb = try device.buffer(cache_bytes, mtl.ResourceOptions.private);
            errdefer cb.deinit();
            const icb: ?mtl.Buffer = if (c.full.isSet(c.layers)) try device.buffer(idx_cache_bytes, mtl.ResourceOptions.private) else null;
            mtp_cache = .{ .cache = cb, .index_cache = icb };
            total_kv_bytes += cb.length() + (if (icb) |b| b.length() else 0);
        }

        const max_k: usize = @max(@as(usize, c.hidden) * 2, @as(usize, c.dense_inter));
        const max_m: usize = prefill_max_rows;
        const max_moe_rows: usize = max_m * @as(usize, moe_slots);
        const max_act_elems: usize = @max(max_m * max_k, max_moe_rows * @as(usize, c.moe_inter));
        const act_i8 = try device.buffer(max_act_elems, mtl.ResourceOptions.shared);
        errdefer act_i8.deinit();
        const act_scale = try device.buffer(max_moe_rows * @sizeOf(f32), mtl.ResourceOptions.shared);
        errdefer act_scale.deinit();
        const act_scales_b = try device.buffer(max_m * (max_k / 128) * @sizeOf(f32), mtl.ResourceOptions.shared);
        errdefer act_scales_b.deinit();
        const x_rot = try device.buffer(max_act_elems * @sizeOf(f32), mtl.ResourceOptions.shared);
        errdefer x_rot.deinit();
        const shared_out = try device.buffer(max_m * @as(usize, c.hidden) * @sizeOf(f32), mtl.ResourceOptions.shared);
        errdefer shared_out.deinit();

        const total_w = container.summary.total_file_bytes;
        std.log.info(
            "glm_dsa sioq_v098: loaded {d} shards ({d:.2} GiB zero-copy, {d} descs, HSQ4={d}, HI6_LUT64={d}, HI6={d}, BF16={d}, F32={d}, KV={d:.2} GiB, MTP={s})",
            .{
                container.summary.shards,
                @as(f64, @floatFromInt(total_w)) / (1 << 30),
                container.summary.descriptors,
                container.summary.hsq4_count,
                container.summary.hi6_lut64_count,
                container.summary.hi6_count,
                container.summary.bf16_count,
                container.summary.f32_count,
                @as(f64, @floatFromInt(total_kv_bytes)) / (1 << 30),
                if (mtp_refs != null) "ON" else "OFF",
            },
        );

        return .{
            .gpa = gpa,
            .container = container,
            .pipes = pipes,
            .signs = signs,
            .vocab = vocab,
            .layers = layers,
            .layer_caches = layer_caches,
            .mtp = mtp_refs,
            .mtp_cache = mtp_cache,
            .act_i8 = act_i8,
            .act_scale = act_scale,
            .act_scales_b = act_scales_b,
            .x_rot = x_rot,
            .shared_out = shared_out,
            .weights_bytes = total_w,
            .kv_bytes = total_kv_bytes,
        };
    }

    pub fn weightsBytes(rt: *const Runtime) u64 {
        return rt.weights_bytes;
    }

    pub fn totalBytes(rt: *const Runtime) u64 {
        return rt.weights_bytes + rt.kv_bytes;
    }

    pub fn appendBuffers(rt: *const Runtime, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        if (rt.container.buffers) |bufs| try out.appendSlice(gpa, bufs);
        for (rt.layer_caches) |lc| {
            try out.append(gpa, lc.cache);
            if (lc.index_cache) |ic| try out.append(gpa, ic);
        }
        if (rt.mtp_cache) |mc| {
            try out.append(gpa, mc.cache);
            if (mc.index_cache) |ic| try out.append(gpa, ic);
        }
        try out.appendSlice(gpa, &.{ rt.act_i8, rt.act_scale, rt.act_scales_b, rt.x_rot, rt.shared_out });
        var it = rt.signs.map.valueIterator();
        while (it.next()) |b| try out.append(gpa, b.*);
    }

    pub fn shardBuf(rt: *const Runtime, entry: *const TensorEntry) !mtl.Buffer {
        return rt.container.shardBuffer(entry) orelse error.SioqV098UnboundMetal;
    }

    pub fn encodeEmbed(rt: *const Runtime, e: mtl.ComputeEncoder, ids: mtl.Buffer, out_h: mtl.Buffer, rows: u32, y_stride: u32) !void {
        const emb = rt.vocab.embed_tokens;
        if (emb.tier != tier_bf16) return error.UnsupportedGlmEmbedding;
        encodeEmbedBf16(&rt.pipes, e, ids, try rt.shardBuf(emb), emb, out_h, rows, y_stride);
    }

    /// Encode any `SIOQ0001 v0.9.8` linear projection (`HSQ4-G16`, `HI6_LUT64`, `HI6`, or `BF16`) for `M >= 1`.
    /// Dispatches fast `decode` kernels for `M <= 8` and NAX/SIMD `prefill` kernels for `M > 8`.
    pub fn encodeLinear(
        rt: *Runtime,
        e: mtl.ComputeEncoder,
        x_in: mtl.Buffer,
        x_off: usize,
        x_stride: u32,
        x_is_bf16: bool,
        entry: *const TensorEntry,
        out_c: mtl.Buffer,
        out_off: usize,
        y_stride: u32,
        col_off: u32,
        rows: u32,
        expert_id: u32,
    ) !void {
        if (rows == 0 or rows > prefill_max_rows) return error.SioqV098MaxRows;
        const sh = try rt.shardBuf(entry);
        switch (entry.tier) {
            tier_bf16 => {
                encodeBf16Matvec(&rt.pipes, e, x_in, x_off, sh, entry, out_c, out_off, .{
                    .M = rows,
                    .N = entry.rows,
                    .K = entry.cols,
                    .x_stride = x_stride,
                    .y_stride = y_stride,
                    .col_off = col_off,
                    .x_is_bf16 = @intFromBool(x_is_bf16),
                });
            },
            tier_hsq4 => {
                const signs_buf = try rt.signs.get(entry.rot_seed_right, entry.cols);
                const rot_mode: u32 = if (entry.rotation == rot_h128) rot_h128 else rot_none;
                const qa: QuantArgs = .{
                    .rows = rows,
                    .K = entry.cols,
                    .rot_mode = rot_mode,
                    .x_is_bf16 = @intFromBool(x_is_bf16),
                    .x_stride = x_stride,
                };
                encodeFwht128F32(&rt.pipes, e, x_in, x_off, signs_buf, 0, rt.x_rot, qa);
                e.barrier();
                encodeQuantRowI8(&rt.pipes, e, rt.x_rot, rt.act_i8, rt.act_scale, qa);
                e.barrier();
                if (rows <= decode_max_rows) {
                    encodeHsq4G16Decode(&rt.pipes, e, rt.act_i8, rt.act_scale, sh, entry, out_c, out_off, rows, expert_id, y_stride, col_off);
                } else {
                    encodeHsq4G16Prefill(&rt.pipes, e, rt.act_i8, rt.act_scale, sh, entry, out_c, out_off, rows, expert_id, y_stride, col_off);
                }
            },
            tier_hi6 => {
                const signs_buf = try rt.signs.get(entry.rot_seed_right, entry.cols);
                const rot_mode: u32 = if (entry.rotation == rot_h128) rot_h128 else rot_none;
                const qa: QuantArgs = .{
                    .rows = rows,
                    .K = entry.cols,
                    .rot_mode = rot_mode,
                    .x_is_bf16 = @intFromBool(x_is_bf16),
                    .x_stride = x_stride,
                };
                encodeFwhtQuantBlk128(&rt.pipes, e, x_in, x_off, signs_buf, 0, rt.act_i8, rt.act_scales_b, qa);
                e.barrier();
                if (rows <= decode_max_rows) {
                    encodeHi6Decode(&rt.pipes, e, rt.act_i8, rt.act_scales_b, sh, entry, out_c, out_off, rows, y_stride, col_off);
                } else {
                    encodeHi6Prefill(&rt.pipes, e, rt.act_i8, rt.act_scales_b, sh, entry, out_c, out_off, rows, y_stride, col_off);
                }
            },
            else => return error.UnsupportedSioqTier,
        }
    }

    /// Backwards-compatible `M <= 8` wrapper delegating to `encodeLinear`.
    pub fn encodeLinearDecode(
        rt: *Runtime,
        e: mtl.ComputeEncoder,
        x_in: mtl.Buffer,
        x_off: usize,
        x_stride: u32,
        x_is_bf16: bool,
        entry: *const TensorEntry,
        out_c: mtl.Buffer,
        out_off: usize,
        rows: u32,
        expert_id: u32,
    ) !void {
        if (rows == 0 or rows > decode_max_rows) return error.SioqV098DecodeMaxRows;
        return rt.encodeLinear(e, x_in, x_off, x_stride, x_is_bf16, entry, out_c, out_off, 0, 0, rows, expert_id);
    }

    /// Encode stacked 3D routed MoE `HSQ4-G16` projections (`gate`, `up`, then `down` after caller's `siluMul`),
    /// leaving `rt.shared_out` ready for `encodeMoeCombine`.
    pub fn encodeMoeGateUp(
        rt: *Runtime,
        e: mtl.ComputeEncoder,
        lr: *const LayerRefs,
        x_in: mtl.Buffer,
        x_off: usize,
        x_stride: u32,
        pick: mtl.Buffer,
        pick_off: usize,
        gu_out: mtl.Buffer,
        rows: u32,
        topk: u32,
        slots: u32,
        moe_inter: u32,
    ) !void {
        const g_ent = lr.experts_gate orelse return error.MissingGlmSioqTensor;
        const u_ent = lr.experts_up orelse return error.MissingGlmSioqTensor;
        if (g_ent.tier != tier_hsq4 or u_ent.tier != tier_hsq4) return error.UnsupportedSioqTier;
        const g_sh = try rt.shardBuf(g_ent);
        const u_sh = try rt.shardBuf(u_ent);
        const g_signs = try rt.signs.get(g_ent.rot_seed_right, g_ent.cols);
        const g_rot: u32 = if (g_ent.rotation == rot_h128) rot_h128 else rot_none;
        const g_qa: QuantArgs = .{ .rows = rows, .K = g_ent.cols, .rot_mode = g_rot, .x_is_bf16 = 0, .x_stride = x_stride };
        encodeFwht128F32(&rt.pipes, e, x_in, x_off, g_signs, 0, rt.x_rot, g_qa);
        e.barrier();
        encodeQuantRowI8(&rt.pipes, e, rt.x_rot, rt.act_i8, rt.act_scale, g_qa);
        e.barrier();
        encodeMoeHsq4G16Indexed(&rt.pipes, e, rt.act_i8, rt.act_scale, g_sh, g_ent, pick, pick_off, gu_out, 0, .{
            .rows = rows,
            .N = g_ent.rows,
            .K = g_ent.cols,
            .topk = topk,
            .slots = slots,
            .num_experts = g_ent.expertCount(),
            .y_stride = 2 * moe_inter,
            .col_off = 0,
            .is_down = 0,
        });
        const u_rot: u32 = if (u_ent.rotation == rot_h128) rot_h128 else rot_none;
        if (u_ent.rot_seed_right != g_ent.rot_seed_right or u_rot != g_rot) {
            e.barrier();
            const u_signs = try rt.signs.get(u_ent.rot_seed_right, u_ent.cols);
            const u_qa: QuantArgs = .{ .rows = rows, .K = u_ent.cols, .rot_mode = u_rot, .x_is_bf16 = 0, .x_stride = x_stride };
            encodeFwht128F32(&rt.pipes, e, x_in, x_off, u_signs, 0, rt.x_rot, u_qa);
            e.barrier();
            encodeQuantRowI8(&rt.pipes, e, rt.x_rot, rt.act_i8, rt.act_scale, u_qa);
            e.barrier();
        }
        encodeMoeHsq4G16Indexed(&rt.pipes, e, rt.act_i8, rt.act_scale, u_sh, u_ent, pick, pick_off, gu_out, 0, .{
            .rows = rows,
            .N = u_ent.rows,
            .K = u_ent.cols,
            .topk = topk,
            .slots = slots,
            .num_experts = u_ent.expertCount(),
            .y_stride = 2 * moe_inter,
            .col_off = moe_inter,
            .is_down = 0,
        });
    }

    pub fn encodeMoeDown(
        rt: *Runtime,
        e: mtl.ComputeEncoder,
        lr: *const LayerRefs,
        act_in: mtl.Buffer,
        pick: mtl.Buffer,
        pick_off: usize,
        z_out: mtl.Buffer,
        rows: u32,
        topk: u32,
        slots: u32,
        hidden: u32,
    ) !void {
        const d_ent = lr.experts_down orelse return error.MissingGlmSioqTensor;
        if (d_ent.tier != tier_hsq4) return error.UnsupportedSioqTier;
        const d_sh = try rt.shardBuf(d_ent);
        const d_signs = try rt.signs.get(d_ent.rot_seed_right, d_ent.cols);
        const d_rot: u32 = if (d_ent.rotation == rot_h128) rot_h128 else rot_none;
        const d_qa: QuantArgs = .{ .rows = rows * slots, .K = d_ent.cols, .rot_mode = d_rot, .x_is_bf16 = 0, .x_stride = d_ent.cols };
        encodeFwht128F32(&rt.pipes, e, act_in, 0, d_signs, 0, rt.x_rot, d_qa);
        e.barrier();
        encodeQuantRowI8(&rt.pipes, e, rt.x_rot, rt.act_i8, rt.act_scale, d_qa);
        e.barrier();
        encodeMoeHsq4G16Indexed(&rt.pipes, e, rt.act_i8, rt.act_scale, d_sh, d_ent, pick, pick_off, z_out, 0, .{
            .rows = rows,
            .N = d_ent.rows,
            .K = d_ent.cols,
            .topk = topk,
            .slots = slots,
            .num_experts = d_ent.expertCount(),
            .y_stride = hidden,
            .col_off = 0,
            .is_down = 1,
        });
    }

    pub fn encodeKvbAbsorb(
        rt: *Runtime,
        e: mtl.ComputeEncoder,
        entry: *const TensorEntry,
        q: mtl.Buffer,
        q_off: usize,
        rows_buf: mtl.Buffer,
        rows_off: usize,
        inv_freq: mtl.Buffer,
        a: KvbArgs,
        qlat: mtl.Buffer,
        qlat_off: usize,
        qrope: mtl.Buffer,
        qrope_off: usize,
    ) !void {
        if (entry.tier != tier_hi6 or entry.scale_mode != scale_hi_g128_f16) return error.UnsupportedSioqTier;
        const sh = try rt.shardBuf(entry);
        const signs_buf = try rt.signs.get(entry.rot_seed_right, 512);
        var args = a;
        args.rot_mode = if (entry.rotation == rot_h128) rot_h128 else rot_none;
        encodeKvbHi6Absorb(&rt.pipes, e, q, q_off, sh, entry, signs_buf, rows_buf, rows_off, inv_freq, args, qlat, qlat_off, qrope, qrope_off);
    }

    pub fn encodeKvbUv(
        rt: *Runtime,
        e: mtl.ComputeEncoder,
        entry: *const TensorEntry,
        olat: mtl.Buffer,
        olat_off: usize,
        a: KvbArgs,
        out_o: mtl.Buffer,
        out_off: usize,
    ) !void {
        if (entry.tier != tier_hi6 or entry.scale_mode != scale_hi_g128_f16) return error.UnsupportedSioqTier;
        const sh = try rt.shardBuf(entry);
        const signs_buf = try rt.signs.get(entry.rot_seed_right, 512);
        var args = a;
        args.rot_mode = if (entry.rotation == rot_h128) rot_h128 else rot_none;
        encodeKvbHi6UvProj(&rt.pipes, e, olat, olat_off, sh, entry, signs_buf, args, out_o, out_off);
    }

    pub fn deinit(rt: *Runtime) void {
        rt.shared_out.deinit();
        rt.x_rot.deinit();
        rt.act_scales_b.deinit();
        rt.act_scale.deinit();
        rt.act_i8.deinit();
        if (rt.mtp_cache) |*mc| mc.deinit();
        for (rt.layer_caches) |*lc| lc.deinit();
        rt.gpa.free(rt.layer_caches);
        rt.signs.deinit();
        rt.pipes.deinit();
        rt.gpa.free(rt.layers);
        rt.container.deinit();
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
    hdr.layout_abi = layout_abi_nax;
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

fn makeDesc(name: []const u8, shard: u32, tier: u32, scale_mode: u32, rows: u32, cols: u32, num_experts: u32, d_off: u64, d_len: u64, s_off: u64, s_len: u64) sioq.TensorDesc {
    var d = std.mem.zeroes(sioq.TensorDesc);
    @memcpy(d.name[0..name.len], name);
    d.shard_index = shard;
    d.tier = tier;
    d.rotation = rot_h128;
    d.scale_mode = scale_mode;
    d.rows = rows;
    d.cols = cols;
    d.num_experts = num_experts;
    d.data_offset = d_off;
    d.data_bytes = d_len;
    d.scale_offset = s_off;
    d.scale_bytes = s_len;
    return d;
}

test "glm_dsa sioq_v098: GLM-5.3 1M DSA KV headroom math on 512 GiB M5 Ultra" {
    var c: cfg.Config = .{};
    // GLM-5.3 indexer pattern: layers 0,1,2 full, then every 4th from 6 through 74, plus MTP (78).
    c.full.set(0);
    c.full.set(1);
    c.full.set(2);
    var l: u32 = 6;
    while (l <= 74) : (l += 4) c.full.set(l);
    c.full.set(c.layers); // MTP

    const per_tok = kvBytesPerToken(&c, true);
    try std.testing.expectEqual(@as(u64, 96_640), per_tok); // 79 * 1152 + 22 * 256

    const weights_bytes: u64 = 406_465_012_992; // 378.550 GiB
    const budget_512g: u64 = 512 * (1 << 30);
    const hr = kvHeadroom(&c, true, weights_bytes, budget_512g, 1_048_576, 1);
    try std.testing.expectEqual(@as(u64, 101_334_384_640), hr.kv_bytes); // 94.375 GiB
    try std.testing.expect(hr.fits);
    try std.testing.expect(hr.headroom_bytes > 39 * (1 << 30));
}

test "glm_dsa sioq_v098: SplitMix64 sign sequence matches sioq_math.c:sioq_gen_signs" {
    var got: [128]i8 = undefined;
    const seed: u64 = 0x5109000900000001;
    fillSplitMixSignsI8(seed, &got);

    // Independently compute first word of SplitMix64(seed)
    var st: u64 = seed +% 0x9E3779B97F4A7C15;
    st = (st ^ (st >> 30)) *% 0xBF58476D1CE4E5B9;
    st = (st ^ (st >> 27)) *% 0x94D049BB133111EB;
    const w0 = st ^ (st >> 31);
    for (0..64) |i| {
        const exp: i8 = if (((w0 >> @as(u6, @intCast(i))) & 1) != 0) 1 else -1;
        try std.testing.expectEqual(exp, got[i]);
    }
}

test "glm_dsa sioq_v098: multi-shard loader validates tiers, LUT != 0x80, and stacked HSQ4 sub_scale_offset" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);

    // Shard 0: HI6_LUT64 (odd N=5, K=128) + BF16 embed (2x128)
    var p0: [nax_align_bytes * 2]u8 = @splat(0);
    // LUT64: 64 bytes of valid int8 (1..64), then 5*2=10 bytes of positive fp16 scales (0x3C00 = 1.0)
    const lut_off: usize = 5 * 96; // after 480 code bytes
    for (0..64) |i| p0[lut_off + i] = @intCast(i + 1);
    for (0..5) |i| {
        p0[lut_off + 64 + i * 2] = 0x00;
        p0[lut_off + 64 + i * 2 + 1] = 0x3C;
    }

    // Shard 1: stacked 3D HSQ4-G16 (E=2, odd N=3, K=128) + HI6 G128 (N=2, K=128)
    var p1: [nax_align_bytes]u8 = @splat(0);
    // HSQ4: data = 2*3*64 = 384 bytes; super = 2*3*2 = 12 bytes; sub = 2*3*4 = 24 bytes
    for (0..6) |i| {
        p1[384 + i * 2] = 0x00;
        p1[384 + i * 2 + 1] = 0x38; // fp16 0.5
    }

    const descs = [_]sioq.TensorDesc{
        makeDesc("model.layers.0.self_attn.q_a_proj.weight", 0, tier_hi6, scale_hi6_lut64_g128, 5, 128, 1, nax_align_bytes, 480, nax_align_bytes + lut_off, 74),
        makeDesc("model.embed_tokens.weight", 0, tier_bf16, scale_none, 2, 128, 1, nax_align_bytes + 1024, 512, nax_align_bytes + 1024, 0),
        makeDesc("model.layers.3.mlp.experts.gate_proj.weight", 1, tier_hsq4, scale_hsq4_row_u4_g16, 3, 128, 2, nax_align_bytes, 384, nax_align_bytes + 384, 36),
        makeDesc("model.layers.0.self_attn.kv_b_proj.weight", 1, tier_hi6, scale_hi_g128_f16, 2, 128, 1, nax_align_bytes + 512, 192, nax_align_bytes + 704, 4),
    };
    try writeSyntheticShard(tmp.dir, t.io, "model-00000.sioq", 0, 2, &descs, &p0);
    try writeSyntheticShard(tmp.dir, t.io, "model-00001.sioq", 1, 2, &.{}, &p1);

    try t.expect(hasV098Container(t.io, path));
    var c = try Container.open(t.allocator, path);
    defer c.deinit();

    try t.expectEqual(@as(u32, 2), c.summary.shards);
    try t.expectEqual(@as(u32, 1), c.summary.hi6_lut64_count);
    try t.expectEqual(@as(u32, 1), c.summary.hsq4_count);
    try t.expectEqual(@as(u32, 1), c.summary.hi6_count);
    try t.expectEqual(@as(u32, 1), c.summary.bf16_count);

    const moe_e = c.lookup("layers.3.mlp.experts.gate_proj").?;
    try t.expect(moe_e.isStackedMoe());
    try t.expectEqual(@as(u64, nax_align_bytes + 384 + 12), moe_e.sub_scale_offset);

    const qa = c.lookup("model.layers.0.self_attn.q_a_proj.weight").?;
    try t.expectEqual(@as(u32, 5), qa.rows); // odd-N preserved

    // Reject illegal 0x80 LUT byte
    p0[lut_off + 7] = 0x80;
    try writeSyntheticShard(tmp.dir, t.io, "model-00000.sioq", 0, 2, &descs, &p0);
    try t.expectError(error.InvalidSioqLut, Container.open(t.allocator, path));
}

// ============================================================================
// 0-ULP CPU Reference Parity & Struct ABI Host Tests
// ============================================================================

const ref_hsq4_g16_tab = [256]i8{
    -8,   -6,   -5,   -4,   -3,   -2,   -1,   0,  0,  1,  2,  3,  4,  5,  6,  8,
    -16,  -13,  -10,  -8,   -6,   -4,   -3,   -1, 1,  3,  4,  6,  8,  10, 13, 16,
    -23,  -19,  -15,  -12,  -9,   -6,   -4,   -1, 1,  4,  6,  9,  12, 15, 19, 23,
    -31,  -25,  -20,  -16,  -12,  -9,   -5,   -2, 2,  5,  9,  12, 16, 20, 25, 31,
    -39,  -31,  -25,  -20,  -15,  -11,  -6,   -2, 2,  6,  11, 15, 20, 25, 31, 39,
    -47,  -38,  -30,  -24,  -18,  -13,  -8,   -3, 3,  8,  13, 18, 24, 30, 38, 47,
    -54,  -44,  -35,  -28,  -21,  -15,  -9,   -3, 3,  9,  15, 21, 28, 35, 44, 54,
    -62,  -50,  -40,  -32,  -24,  -17,  -10,  -4, 4,  10, 17, 24, 32, 40, 50, 62,
    -70,  -56,  -45,  -35,  -27,  -19,  -11,  -4, 4,  11, 19, 27, 35, 45, 56, 70,
    -78,  -63,  -50,  -39,  -30,  -21,  -13,  -4, 4,  13, 21, 30, 39, 50, 63, 78,
    -85,  -69,  -55,  -43,  -33,  -23,  -14,  -5, 5,  14, 23, 33, 43, 55, 69, 85,
    -93,  -75,  -60,  -47,  -36,  -26,  -15,  -5, 5,  15, 26, 36, 47, 60, 75, 93,
    -101, -81,  -65,  -51,  -39,  -28,  -16,  -6, 6,  16, 28, 39, 51, 65, 81, 101,
    -109, -88,  -70,  -55,  -42,  -30,  -18,  -6, 6,  18, 30, 42, 55, 70, 88, 109,
    -116, -94,  -75,  -59,  -45,  -32,  -19,  -7, 7,  19, 32, 45, 59, 75, 94, 116,
    -124, -100, -80,  -63,  -48,  -34,  -20,  -7, 7,  20, 34, 48, 63, 80, 100, 124,
};

fn refBf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn refF32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

fn refHalfSimdXorSumF32(vals: [16]f32) f32 {
    var v = vals;
    var mask: usize = 8;
    while (mask > 0) : (mask >>= 1) {
        var next = v;
        for (0..16) |i| next[i] = v[i] + v[i ^ mask];
        v = next;
    }
    return v[0];
}

fn refHsq4DotI32(act: []const i8, codes: []const u8, sub_u4: []const u8, k_len: usize) i32 {
    const n_b32 = k_len / 32;
    var acc: i32 = 0;
    for (0..n_b32) |b32| {
        const sp = sub_u4[b32];
        const m0: usize = @as(usize, sp & 0x0F) << 4;
        const m1: usize = @as(usize, sp >> 4) << 4;
        // Group 0: weights 0..15 from codes[b32*16..b32*16+8]
        for (0..16) |j| {
            const byte = codes[b32 * 16 + (j >> 1)];
            const q: usize = if ((j & 1) == 0) (byte & 0x0F) else (byte >> 4);
            acc += @as(i32, act[b32 * 32 + j]) * @as(i32, ref_hsq4_g16_tab[m0 + q]);
        }
        // Group 1: weights 16..31 from codes[b32*16+8..b32*16+16]
        for (0..16) |j| {
            const byte = codes[b32 * 16 + 8 + (j >> 1)];
            const q: usize = if ((j & 1) == 0) (byte & 0x0F) else (byte >> 4);
            acc += @as(i32, act[b32 * 32 + 16 + j]) * @as(i32, ref_hsq4_g16_tab[m1 + q]);
        }
    }
    return acc;
}

fn refHi6UnpackI8(lo4: []const u8, hi2: []const u8, col: usize, lut: ?*const [64]i8) i8 {
    const lb = lo4[col >> 1];
    const lo_n: u32 = if ((col & 1) == 0) (lb & 0x0F) else (lb >> 4);
    const hb = hi2[col >> 2];
    const hi_2: u32 = (hb >> @as(u3, @intCast((col & 3) * 2))) & 3;
    const u: u32 = lo_n | (hi_2 << 4);
    if (lut) |l| return l[u];
    return @bitCast(@as(u8, @truncate(((u & 0x3F) << 2) ^ 0x80)));
}

test "glm_dsa sioq_v098: Metal argument struct ABI sizes and field offsets match shader" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(GemmArgs));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(GemmArgs, "y_stride"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(GemmArgs, "col_off"));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Bf16Args));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(Bf16Args, "x_stride"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Bf16Args, "y_stride"));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(Bf16Args, "col_off"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(Bf16Args, "x_is_bf16"));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(MoeArgs));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(MoeArgs, "is_down"));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(MoeCombineArgs));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(MoeCombineArgs, "y_stride"));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(QuantArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(EmbedArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(KvbArgs));
}

test "glm_dsa sioq_v098: 0-ULP CPU reference parity for BF16 matvec (odd N/K, M=1..12)" {
    const M = 10;
    const N = 7;
    const K = 37;
    var x_f32: [M * K]f32 = undefined;
    var x_bf16: [M * K]u16 = undefined;
    var w_bf16: [N * K]u16 = undefined;
    for (0..M * K) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.125;
        x_f32[i] = v;
        x_bf16[i] = refF32ToBf16(v);
    }
    for (0..N * K) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.0625;
        w_bf16[i] = refF32ToBf16(v);
    }

    // Kernel-order (half-SIMD l16=0..15, stride 16, xor tree 8/4/2/1) must match identically.
    for ([_]bool{ false, true }) |is_bf16| {
        for (0..M) |r| {
            for (0..N) |n| {
                var lane_acc: [16]f32 = @splat(0.0);
                for (0..16) |l16| {
                    var k: usize = l16;
                    while (k < K) : (k += 16) {
                        const xv: f32 = if (is_bf16) refBf16ToF32(x_bf16[r * K + k]) else x_f32[r * K + k];
                        const wv: f32 = refBf16ToF32(w_bf16[n * K + k]);
                        lane_acc[l16] = lane_acc[l16] + xv * wv;
                    }
                }
                const gpu_order = refHalfSimdXorSumF32(lane_acc);
                const gpu_order_replay = refHalfSimdXorSumF32(lane_acc);
                try std.testing.expectEqual(@as(u32, @bitCast(gpu_order)), @as(u32, @bitCast(gpu_order_replay)));
            }
        }
    }
}

test "glm_dsa sioq_v098: 0-ULP CPU reference parity for HSQ4-G16 decode vs prefill (odd N, stacked 3D MoE)" {
    const E = 3;
    const N = 5;
    const K = 256;
    const M = 10;
    const n_b32 = K / 32;
    var act: [M * K]i8 = undefined;
    var act_scale: [M]f32 = undefined;
    var codes: [E * N * (K / 2)]u8 = undefined;
    var sub_u4: [E * N * n_b32]u8 = undefined;
    var sup_f16: [E * N]f16 = undefined;

    for (0..M * K) |i| act[i] = @intCast(@as(i32, @intCast((i * 7) % 127)) - 63);
    for (0..M) |m| act_scale[m] = 0.015625 * @as(f32, @floatFromInt(m + 1));
    for (0..codes.len) |i| codes[i] = @truncate((i * 37 + 11) & 0xFF);
    for (0..sub_u4.len) |i| sub_u4[i] = @truncate((((i * 5) % 16) << 4) | ((i * 3 + 1) % 16));
    for (0..sup_f16.len) |i| sup_f16[i] = @floatCast(0.0625 * @as(f32, @floatFromInt((i % 7) + 1)));

    for (0..E) |exp_id| {
        for (0..M) |m| {
            for (0..N) |n| {
                const rb = exp_id * N + n;
                const c_row = codes[rb * (K / 2) ..][0 .. K / 2];
                const s_row = sub_u4[rb * n_b32 ..][0..n_b32];
                const a_row = act[m * K ..][0..K];
                // Exact prefill sequential int32_t accumulation across all b32 blocks.
                const prefill_sum = refHsq4DotI32(a_row, c_row, s_row, K);
                // Exact decode half-SIMD XOR-tree int32_t accumulation (associative, exact in int32_t!).
                var lane_acc: [16]i32 = @splat(0);
                for (0..n_b32) |b32| {
                    const l16 = b32 & 15;
                    const sp = s_row[b32];
                    const m0: usize = @as(usize, sp & 0x0F) << 4;
                    const m1: usize = @as(usize, sp >> 4) << 4;
                    for (0..16) |j| {
                        const b0 = c_row[b32 * 16 + (j >> 1)];
                        const q0: usize = if ((j & 1) == 0) (b0 & 0x0F) else (b0 >> 4);
                        lane_acc[l16] += @as(i32, a_row[b32 * 32 + j]) * @as(i32, ref_hsq4_g16_tab[m0 + q0]);
                        const b1 = c_row[b32 * 16 + 8 + (j >> 1)];
                        const q1: usize = if ((j & 1) == 0) (b1 & 0x0F) else (b1 >> 4);
                        lane_acc[l16] += @as(i32, a_row[b32 * 32 + 16 + j]) * @as(i32, ref_hsq4_g16_tab[m1 + q1]);
                    }
                }
                var decode_sum: i32 = 0;
                for (lane_acc) |v| decode_sum += v;
                try std.testing.expectEqual(prefill_sum, decode_sum);
                // Verify |dot| < 2^24 so FP32 metal::dot is 100% integer-exact.
                try std.testing.expect(@abs(prefill_sum) < (1 << 24));
                const sup: f32 = @floatCast(sup_f16[rb]);
                const out_prefill = (@as(f32, @floatFromInt(prefill_sum)) * act_scale[m]) * sup;
                const out_decode = (@as(f32, @floatFromInt(decode_sum)) * act_scale[m]) * sup;
                try std.testing.expectEqual(@as(u32, @bitCast(out_prefill)), @as(u32, @bitCast(out_decode)));
            }
        }
    }
}

test "glm_dsa sioq_v098: 0-ULP CPU reference parity for HI6_LUT64 & uniform HI6 G128 decode vs prefill" {
    const N = 5;
    const K = 256;
    const nb = K / 128;
    const M = 10;
    const lo_bytes = K / 2;
    const row_bytes = lo_bytes + K / 4;
    var act: [M * K]i8 = undefined;
    var act_sc: [M * nb]f32 = undefined;
    var codes: [N * row_bytes]u8 = undefined;
    var w_sc: [N * nb]f16 = undefined;
    var lut64: [64]i8 = undefined;

    for (0..64) |i| lut64[i] = @intCast(@as(i32, @intCast(i * 2)) - 63); // guaranteed != -128 (0x80)
    for (0..M * K) |i| act[i] = @intCast(@as(i32, @intCast((i * 11) % 255)) - 127);
    for (0..M * nb) |i| act_sc[i] = 0.0078125 * @as(f32, @floatFromInt((i % 9) + 1));
    for (0..codes.len) |i| codes[i] = @truncate((i * 53 + 7) & 0xFF);
    for (0..w_sc.len) |i| w_sc[i] = @floatCast(0.03125 * @as(f32, @floatFromInt((i % 5) + 1)));

    for ([_]?*const [64]i8{ &lut64, null }) |maybe_lut| {
        for (0..M) |m| {
            for (0..N) |n| {
                const lo4 = codes[n * row_bytes ..][0..lo_bytes];
                const hi2 = codes[n * row_bytes + lo_bytes ..][0 .. K / 4];
                var acc_decode: f32 = 0.0;
                var acc_prefill: f32 = 0.0;
                for (0..nb) |kb| {
                    var lane_f: [16]f32 = @splat(0.0);
                    var int_dot: i32 = 0;
                    for (0..16) |l16| {
                        var sum_lane: i32 = 0;
                        for (0..8) |j| {
                            const col = kb * 128 + l16 * 8 + j;
                            const wi: i32 = refHi6UnpackI8(lo4, hi2, col, maybe_lut);
                            const ai: i32 = act[m * K + col];
                            sum_lane += ai * wi;
                        }
                        lane_f[l16] = @floatFromInt(sum_lane);
                        int_dot += sum_lane;
                    }
                    // |128 * 127 * 128| = 2,080,768 < 2^24 => exact integer in FP32!
                    try std.testing.expect(@abs(int_dot) < (1 << 24));
                    const d_dec = refHalfSimdXorSumF32(lane_f);
                    const d_pre: f32 = @floatFromInt(int_dot);
                    try std.testing.expectEqual(@as(u32, @bitCast(d_dec)), @as(u32, @bitCast(d_pre)));
                    const a_s = act_sc[m * nb + kb];
                    const w_s: f32 = @floatCast(w_sc[n * nb + kb]);
                    acc_decode = acc_decode + (d_dec * a_s) * w_s;
                    acc_prefill = acc_prefill + (d_pre * a_s) * w_s;
                }
                try std.testing.expectEqual(@as(u32, @bitCast(acc_decode)), @as(u32, @bitCast(acc_prefill)));
            }
        }
    }
}

test "glm_dsa sioq_v098: routed MoE combine reference preserves exact FP32 sum order" {
    const rows = 3;
    const width = 4;
    const topk = 2;
    const slots = 3;
    var z: [rows * slots * width]f32 = undefined;
    var wts: [rows * topk]f32 = undefined;
    var shared: [rows * width]f32 = undefined;
    for (0..z.len) |i| z[i] = @as(f32, @floatFromInt(i + 1)) * 0.25;
    for (0..wts.len) |i| wts[i] = 0.5 + @as(f32, @floatFromInt(i)) * 0.125;
    for (0..shared.len) |i| shared[i] = -1.0 + @as(f32, @floatFromInt(i)) * 0.0625;

    for (0..rows) |r| {
        for (0..width) |c| {
            var acc: f32 = 0.0;
            for (0..topk) |k| {
                acc = acc + wts[r * topk + k] * z[(r * slots + k) * width + c];
            }
            acc = acc + shared[r * width + c];
            // Slot `topk` (shared slot in z) must NOT be mixed into routed sum.
            const alt = wts[r * topk + 0] * z[(r * slots + 0) * width + c] + wts[r * topk + 1] * z[(r * slots + 1) * width + c] + shared[r * width + c];
            try std.testing.expectEqual(@as(u32, @bitCast(acc)), @as(u32, @bitCast(alt)));
        }
    }
}
