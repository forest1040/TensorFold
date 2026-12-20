//! A layer's tensors and the model's embed, norm and head from the release's or an EXL3 pack into Metal buffers.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const e8m0_lut = @import("e8m0_lut.zig");
const mapped = @import("mapped.zig");
const x3w = @import("weights_exl3.zig");
const tfq6w = @import("weights_tfq6.zig");
const sources = @import("kernel_sources");
pub const Tfq6Desc = tfq6w.ExpertDesc;

const Config = host.config.Config;
const Pack = host.pack.Pack;
const Info = host.pack.Info;
const names = host.names;
const projection = host.projection;

pub const Ref = glue.Ref;
pub const Map = mapped.Map;
pub const X3 = x3w.Layer;
pub const X3Matrix = x3w.Matrix;

/// Kernel load widths: dense FP8 weights are read as uint4, every other raw tensor as uint2 at most.
const align_fp8: u32 = 16;
const align_raw: u32 = 8;
/// Distinct buffers one layer's addresses and Refs may span (its arena and the mapped shards it touches).
pub const max_backing = 8;
/// Distinct mapped shard buffers one layer may read while keeping slot 0 for its arena.
pub const max_shard_backing = max_backing - 1;

/// A dense FP8 projection: E4M3 codes [n][k] and E8M0 scales [n/32][k/32].
pub const Fp8 = struct { w: Ref, s: Ref, k: u32, n: u32 };

/// A dense bf16 projection `{block}.{suffix}.weight` [n][k], its f16 source rounded once at fill.
pub const DenseHalf = struct { w: Ref, k: u32, n: u32 };

/// A named dense FP8 projection of one layer for timing runs.
pub const NamedFp8 = struct { name: []const u8, w: Fp8 };

/// An Engram layer's GPU half: wkv FP8 or a dense bf16 fallback, q_weight and k_weight [hc][hidden] bf16.
pub const Engram = struct { wkv: Fp8, wkv_bf16: ?DenseHalf = null, q: Ref, k: Ref };

/// How a tensor is stored: as read, widened to fp32, rounded to bf16, or narrowed to bf16 only where no bit is lost.
pub const Into = enum { raw, f32, bf16, bf16_exact };
const Item = struct { info: Info, into: Into, at: usize };

/// Where a tensor lands: in a mapped shard's own buffer (zero-copy), or at `off` in the layer's arena (buf null).
pub const Place = struct {
    buf: ?mtl.Buffer = null,
    off: usize,

    pub fn ref(p: Place, arena: mtl.Buffer) Ref {
        return .{ .buf = p.buf orelse arena, .off = p.off };
    }

    fn addr(p: Place, arena: mtl.Buffer) u64 {
        return (p.buf orelse arena).gpuAddress() + p.off;
    }
};
pub const Fp8Place = struct { w: Place, s: Place, k: u32, n: u32 };

pub fn bf16Round(v: f32) u16 {
    const b: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

/// The forward's names for a layer's tensors, in the order weights.Layer holds them.
pub const Layer = struct {
    arena: mtl.Buffer,
    table: mtl.Buffer,
    layer: u32,
    attn_norm: Ref,
    ffn_norm: Ref,
    q_norm: Ref,
    kv_norm: Ref,
    hc_attn: [3]Ref,
    hc_ffn: [3]Ref,
    sink: Ref,
    wq_a: Fp8,
    wkv: Fp8,
    wq_b: Fp8,
    wo_a: Fp8,
    wo_b: Fp8,
    /// the compressor's wkv and wgate and the indexer's wk: bf16 [n][k] in the release
    comp_wkv: ?Ref = null,
    comp_wgate: ?Ref = null,
    comp_norm: ?Ref = null,
    ix_wk: ?Ref = null,
    ix_k_norm: ?Ref = null,
    ix_wq_b: ?Fp8 = null,
    ix_wp: ?Ref = null,
    gate_w: Ref,
    gate_b: Ref,
    /// the image rows' routing bias (`ffn.gate.bias_vl`), set when the vision tower is loaded; null: text only
    gate_bvl: ?Ref = null,
    shared: [3]Fp8,
    engram: ?Engram = null,
    /// an EXL3 pack's trellises, read in place of the FP8 fields above (left empty); null for the release's format
    x3: ?x3w.Layer = null,
    /// optional zero-copy TFQ (`moe_L{ll}.tffp6`) routed expert shard replacing MXFP4 on backbone layers
    tfq6: ?tfq6w.Layer = null,
    /// true when routed experts live in a SiOQ v0.9.2 POP25 + SIOQHI01 DynaMoE container (`table` starts zeroed)
    has_pop25_moe: bool = false,

    /// the arena, then each mapped shard buffer a tensor of this layer lives in
    back: [max_backing]mtl.Buffer = undefined,
    nback: u8 = 0,

    /// The arena and table are the layer's own; mapped shards belong to their `Map`.
    pub fn deinit(l: *Layer) void {
        if (l.tfq6) |*t| t.deinit();
        l.arena.deinit();
        l.table.deinit();
    }

    /// Record the layer's arena and the mapped shards noted by `l` without exceeding `max_backing`.
    pub fn setBacking(w: *Layer, arena: mtl.Buffer, l: *const Loader) void {
        std.debug.assert(l.nback <= max_shard_backing);
        w.back[0] = arena;
        @memcpy(w.back[1 .. 1 + l.nback], l.back[0..l.nback]);
        w.nback = l.nback + 1;
    }

    /// The buffers a launch reads through addresses (the expert table points into them).
    pub fn backing(l: *const Layer) []const mtl.Buffer {
        return l.back[0..l.nback];
    }

    /// The bytes behind a GPU address of one of this layer's backing buffers.
    pub fn bytesAt(l: *const Layer, addr: u64) [*]const u8 {
        for (l.backing()) |b| {
            const base = b.gpuAddress();
            if (addr >= base and addr - base < b.length()) return b.contents() + (addr - base);
        }
        unreachable;
    }

    /// Dense FP8 projections timed per layer; appends `ix_wq_b` only when present.
    pub fn fp8ProjectionShapes(l: *const Layer, out: *[7]NamedFp8) []const NamedFp8 {
        out[0..6].* = .{
            .{ .name = "wq_a", .w = l.wq_a },
            .{ .name = "wkv", .w = l.wkv },
            .{ .name = "wq_b", .w = l.wq_b },
            .{ .name = "wo_b", .w = l.wo_b },
            .{ .name = "shared w1", .w = l.shared[0] },
            .{ .name = "shared w2", .w = l.shared[1] },
        };
        if (l.ix_wq_b) |ix| {
            out[6] = .{ .name = "ix_wq_b", .w = ix };
            return out[0..7];
        }
        return out[0..6];
    }
};

/// Tensors queued by name, then read into one arena in a single pass (`fill`).
pub const Loader = struct {
    a: std.mem.Allocator,
    pack: *const Pack,
    map: ?*Map = null,
    items: std.ArrayList(Item) = .empty,
    size: usize = 0,
    buf: [256]u8 = undefined,
    back: [max_shard_backing]mtl.Buffer = undefined,
    nback: u8 = 0,

    /// A mapped shard buffer this layer reads, once.
    pub fn note(l: *Loader, b: mtl.Buffer) !void {
        for (l.back[0..l.nback]) |x| if (x.id == b.id) return;
        if (l.nback == max_shard_backing) return error.TooManyBackingBuffers;
        l.back[l.nback] = b;
        l.nback += 1;
    }

    /// Bytes as stored go to a mapped shard when the map is on and `al` divides the tensor's file offset.
    pub fn add(l: *Loader, info: Info, into: Into, al: u32) !Place {
        if (into == .raw) if (l.map) |m| if (try m.place(info, al)) |p| {
            try l.note(p.buf);
            return .{ .buf = p.buf, .off = p.off };
        };
        const n: usize = @intCast(info.nbytes);
        const bytes = switch (into) {
            .raw => n,
            .f32 => n / info.dtype.size() * 4,
            .bf16, .bf16_exact => n / info.dtype.size() * 2,
        };
        const off = std.mem.alignForward(usize, l.size, 256);
        l.size = off + bytes;
        try l.items.append(l.a, .{ .info = info, .into = into, .at = off });
        return .{ .off = off };
    }

    pub fn native(l: *Loader, block: []const u8, spec: names.NativeSpec) !Place {
        const name = try std.fmt.bufPrint(&l.buf, "{s}.{s}", .{ block, spec.suffix });
        const info = try l.pack.need(name);
        if (!spec.store.accepts(info.dtype) or info.rank != spec.rank) return error.BadNativeTensor;
        for (spec.dims(), info.dims()) |want, got| if (want != got) return error.BadNativeTensor;
        const into: Into = switch (spec.store) {
            .norm, .f32, .bias => .f32,
            .half => .bf16,
            // an EXL3 pack widens the release's bf16 parameters to fp32; any other value is refused at the fill
            .param => switch (info.dtype) {
                .bf16 => .raw,
                .f32 => .bf16_exact,
                else => return error.UnsupportedNative,
            },
        };
        return l.add(info, into, align_raw);
    }

    pub fn fp8(l: *Loader, block: []const u8, suffix: []const u8, k: u32, n: u32) !Fp8Place {
        const prefix = try std.fmt.bufPrint(&l.buf, "{s}.{s}", .{ block, suffix });
        const p = try projection.read(l.pack, prefix);
        if (p != .fp8_block) return error.UnsupportedProjection;
        const f = p.fp8_block;
        if (f.k != k or f.n != n) return error.BadProjectionShape;
        return .{ .w = try l.add(f.weight, .raw, align_fp8), .s = try l.add(f.scale, .raw, align_raw), .k = k, .n = n };
    }

    /// A BF16/F16 projection [n][k], kept as BF16 only when every source value is exact.
    pub fn half(l: *Loader, block: []const u8, suffix: []const u8, k: u32, n: u32) !Place {
        const name = try std.fmt.bufPrint(&l.buf, "{s}.{s}.weight", .{ block, suffix });
        const info = try l.pack.need(name);
        if (info.is(.bf16, &.{ n, k })) return l.add(info, .raw, align_fp8);
        if (info.is(.f16, &.{ n, k })) return l.add(info, .bf16_exact, align_fp8);
        return error.BadProjectionShape;
    }

    pub fn mxfp4(l: *Loader, block: []const u8, e: u32, p: names.ExpertProj, c: *const Config) ![2]Place {
        const prefix = try std.fmt.bufPrint(&l.buf, "{s}.ffn.experts.{d}.{t}", .{ block, e, p });
        const pr = try projection.read(l.pack, prefix);
        if (pr != .mxfp4) return error.UnsupportedProjection;
        const kn = p.kn(c);
        if (pr.mxfp4.k != kn[0] or pr.mxfp4.n != kn[1]) return error.BadProjectionShape;
        return .{ try l.add(pr.mxfp4.weight, .raw, align_raw), try l.add(pr.mxfp4.scale, .raw, align_raw) };
    }

    pub fn fill(l: *Loader, io: std.Io, dst: []u8) !void {
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(l.a);
        for (l.items.items) |it| {
            const n: usize = @intCast(it.info.nbytes);
            if (it.into == .raw) {
                try l.pack.read(io, it.info, .{ .offset = 0, .len = it.info.nbytes }, dst[it.at..][0..n]);
                continue;
            }
            try tmp.resize(l.a, n);
            try l.pack.read(io, it.info, .{ .offset = 0, .len = it.info.nbytes }, tmp.items);
            const count = n / it.info.dtype.size();
            for (0..count) |i| {
                const v: f32 = switch (it.info.dtype) {
                    .f32 => @bitCast(std.mem.readInt(u32, tmp.items[4 * i ..][0..4], .little)),
                    .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, tmp.items[2 * i ..][0..2], .little)) << 16),
                    .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, tmp.items[2 * i ..][0..2], .little)))),
                    else => return error.BadNativeTensor,
                };
                const bits: u32 = @bitCast(v);
                if (it.into == .bf16_exact and bits & 0xffff != 0) return error.InexactNative;
                switch (it.into) {
                    .f32 => std.mem.writeInt(u32, dst[it.at + 4 * i ..][0..4], bits, .little),
                    .bf16_exact => std.mem.writeInt(u16, dst[it.at + 2 * i ..][0..2], @truncate(bits >> 16), .little),
                    .bf16 => std.mem.writeInt(u16, dst[it.at + 2 * i ..][0..2], bf16Round(v), .little),
                    .raw => unreachable,
                }
            }
        }
    }
};

pub fn fix(arena: mtl.Buffer, f: Fp8Place) Fp8 {
    return .{ .w = f.w.ref(arena), .s = f.s.ref(arena), .k = f.k, .n = f.n };
}

fn fixOpt(arena: mtl.Buffer, f: ?Fp8Place) ?Fp8 {
    return if (f) |v| fix(arena, v) else null;
}

fn refOpt(arena: mtl.Buffer, p: ?Place) ?Ref {
    return if (p) |v| v.ref(arena) else null;
}

/// Layer `layer`'s tensors from `pack` in the config's format (past the backbone: a DSpark block, its heads apart).
pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32) !Layer {
    return loadFrom(a, io, device, pack, c, layer, null);
}

/// The release's FP8 projections and MXFP4 experts of a layer: queued in `l`, filled into `w`'s arena and table.
fn loadFp8(w: *Layer, l: *Loader, a: std.mem.Allocator, io: std.Io, device: mtl.Device, block: []const u8, c: *const Config, layer: u32, use_tfq6: bool) !void {
    const ex = c.expertsOf(layer);
    const per_group_k = c.heads / c.o_groups * c.head_dim;
    const wq_a = try l.fp8(block, "attn.wq_a", c.hidden, c.q_lora);
    const wkv = try l.fp8(block, "attn.wkv", c.hidden, c.head_dim);
    const wq_b = try l.fp8(block, "attn.wq_b", c.q_lora, c.heads * c.head_dim);
    const wo_a = try l.fp8(block, "attn.wo_a", per_group_k, c.o_groups * c.o_lora);
    const wo_b = try l.fp8(block, "attn.wo_b", c.o_groups * c.o_lora, c.hidden);
    var comp_wkv: ?Place = null;
    var comp_wgate: ?Place = null;
    var ix_wk: ?Place = null;
    var ix_wq_b: ?Fp8Place = null;
    if (c.isKvSource(layer)) {
        comp_wkv = try l.half(block, "attn.compressor.wkv", c.hidden, c.head_dim);
        if (c.compressRatio(layer) > 1) comp_wgate = try l.half(block, "attn.compressor.wgate", c.hidden, c.head_dim);
        ix_wk = try l.half(block, "attn.indexer.wk", c.head_dim, c.index_dim);
    }
    if (c.isIndexSource(layer)) ix_wq_b = try l.fp8(block, "attn.indexer.wq_b", c.q_lora, c.index_heads * c.index_dim);
    const shared = [3]Fp8Place{
        try l.fp8(block, "ffn.shared_experts.w1", c.hidden, c.expert_width),
        try l.fp8(block, "ffn.shared_experts.w2", c.expert_width, c.hidden),
        try l.fp8(block, "ffn.shared_experts.w3", c.hidden, c.expert_width),
    };
    var eng_wkv: ?Fp8Place = null;
    if (c.isEngram(layer)) eng_wkv = try l.fp8(block, "engram.wkv", c.hashCols() * c.engram_head_dim, (c.hc_mult + 1) * c.hidden);
    if (use_tfq6 and l.pack.bound != null) return error.BoundTfq6Unsupported;
    const has_mxfp4 = if (use_tfq6) false else blk: {
        var check_buf: [128]u8 = undefined;
        const probe = std.fmt.bufPrint(&check_buf, "{s}.ffn.experts.0.w1.weight", .{block}) catch break :blk true;
        break :blk l.pack.has(probe);
    };
    const use_pop25 = !use_tfq6 and !has_mxfp4 and layer < c.layers;
    const compress_arena_scales = !use_tfq6 and !use_pop25 and l.map == null and e8m0_lut.enabled();
    const ptrs: [][6]Place = if (use_tfq6) &.{} else try a.alloc([6]Place, ex.count);
    defer if (!use_tfq6) a.free(ptrs);
    var lut_blob: std.ArrayList(u8) = .empty;
    defer lut_blob.deinit(a);
    const scale_lut_off = try a.alloc([3]usize, if (compress_arena_scales) ex.count else 0);
    defer a.free(scale_lut_off);
    const scale_is_lut = try a.alloc([3]bool, if (compress_arena_scales) ex.count else 0);
    defer a.free(scale_is_lut);
    if (!use_tfq6 and !use_pop25) {
        if (compress_arena_scales) {
            var raw_tmp: std.ArrayList(u8) = .empty;
            defer raw_tmp.deinit(a);
            var enc_tmp: std.ArrayList(u8) = .empty;
            defer enc_tmp.deinit(a);
            const projs = [3]names.ExpertProj{ .w1, .w3, .w2 };
            for (ptrs, 0..) |*p, e| {
                for (projs, 0..) |pr_kind, pi| {
                    const prefix = try std.fmt.bufPrint(&l.buf, "{s}.ffn.experts.{d}.{t}", .{ block, e, pr_kind });
                    const pr = try projection.read(l.pack, prefix);
                    if (pr != .mxfp4) return error.UnsupportedProjection;
                    const kn = pr_kind.kn(c);
                    if (pr.mxfp4.k != kn[0] or pr.mxfp4.n != kn[1]) return error.BadProjectionShape;
                    const wp = try l.add(pr.mxfp4.weight, .raw, align_raw);
                    p.*[pi * 2] = wp;
                    const s_len: usize = @intCast(pr.mxfp4.scale.nbytes);
                    try raw_tmp.resize(a, s_len);
                    try l.pack.read(io, pr.mxfp4.scale, .{ .offset = 0, .len = pr.mxfp4.scale.nbytes }, raw_tmp.items);
                    const info = e8m0_lut.analyze(raw_tmp.items);
                    const enc_len = e8m0_lut.encodedBytesFor(s_len, info.n_esc);
                    if (enc_len < s_len) {
                        try enc_tmp.resize(a, enc_len);
                        _ = try e8m0_lut.encode(raw_tmp.items, enc_tmp.items, info.n_esc);
                        const aligned_off = std.mem.alignForward(usize, lut_blob.items.len, 16);
                        try lut_blob.appendNTimes(a, 0, aligned_off - lut_blob.items.len);
                        scale_lut_off[e][pi] = aligned_off;
                        scale_is_lut[e][pi] = true;
                        try lut_blob.appendSlice(a, enc_tmp.items);
                        p.*[pi * 2 + 1] = .{ .off = 0 };
                    } else {
                        scale_lut_off[e][pi] = 0;
                        scale_is_lut[e][pi] = false;
                        p.*[pi * 2 + 1] = try l.add(pr.mxfp4.scale, .raw, align_raw);
                    }
                }
            }
        } else {
            for (ptrs, 0..) |*p, e| {
                const w1 = try l.mxfp4(block, @intCast(e), .w1, c);
                const w3 = try l.mxfp4(block, @intCast(e), .w3, c);
                const w2 = try l.mxfp4(block, @intCast(e), .w2, c);
                p.* = .{ w1[0], w1[1], w3[0], w3[1], w2[0], w2[1] };
            }
        }
    }
    const lut_base = std.mem.alignForward(usize, l.size, 256);
    const total_arena = if (lut_blob.items.len > 0) lut_base + lut_blob.items.len else @max(l.size, 256);
    const arena = try device.buffer(total_arena, mtl.ResourceOptions.shared_untracked);
    errdefer arena.deinit();
    try l.fill(io, arena.contents()[0..l.size]);
    if (lut_blob.items.len > 0) {
        @memcpy(arena.contents()[lut_base..][0..lut_blob.items.len], lut_blob.items);
    }
    const table = try device.buffer(if (use_tfq6) 256 else ex.count * @sizeOf(experts.ExpertPtrs), mtl.ResourceOptions.shared_untracked);
    errdefer table.deinit();
    if (use_tfq6) {
        w.tfq6 = try tfq6w.load(a, device, l.pack.dir, c, layer);
    } else if (use_pop25) {
        @memset(table.contents()[0 .. ex.count * @sizeOf(experts.ExpertPtrs)], 0);
    } else if (compress_arena_scales) {
        const abase = arena.gpuAddress();
        for (table.slice(experts.ExpertPtrs, ex.count), ptrs, 0..) |*t, p, e| {
            t.* = .{
                .w1p = p[0].addr(arena),
                .w1s = if (scale_is_lut[e][0]) (abase + lut_base + scale_lut_off[e][0]) | 1 else p[1].addr(arena),
                .w3p = p[2].addr(arena),
                .w3s = if (scale_is_lut[e][1]) (abase + lut_base + scale_lut_off[e][1]) | 1 else p[3].addr(arena),
                .w2p = p[4].addr(arena),
                .w2s = if (scale_is_lut[e][2]) (abase + lut_base + scale_lut_off[e][2]) | 1 else p[5].addr(arena),
            };
        }
    } else {
        for (table.slice(experts.ExpertPtrs, ex.count), ptrs) |*t, p| {
            t.* = .{ .w1p = p[0].addr(arena), .w1s = p[1].addr(arena), .w3p = p[2].addr(arena), .w3s = p[3].addr(arena), .w2p = p[4].addr(arena), .w2s = p[5].addr(arena) };
        }
    }
    w.has_pop25_moe = use_pop25;
    w.arena = arena;
    w.table = table;
    w.setBacking(arena, l);
    w.wq_a = fix(arena, wq_a);
    w.wkv = fix(arena, wkv);
    w.wq_b = fix(arena, wq_b);
    w.wo_a = fix(arena, wo_a);
    w.wo_b = fix(arena, wo_b);
    w.ix_wq_b = fixOpt(arena, ix_wq_b);
    w.comp_wkv = refOpt(arena, comp_wkv);
    w.comp_wgate = refOpt(arena, comp_wgate);
    w.ix_wk = refOpt(arena, ix_wk);
    for (&w.shared, shared) |*d, v| d.* = fix(arena, v);
    w.comp_norm = null;
    w.ix_k_norm = null;
    w.ix_wp = null;
    w.engram = if (eng_wkv) |v| .{ .wkv = fix(arena, v), .q = undefined, .k = undefined } else null;
}

/// As `load`, with raw tensors wrapped in `map`'s shard buffers where their file offsets allow, the rest copied.
pub fn loadFrom(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map) !Layer {
    const use_tfq6 = if (c.format == .release_fp8 and layer < c.layers) try tfq6w.shardExists(io, pack.dir, layer) else false;
    if (use_tfq6 and pack.bound != null) return error.BoundTfq6Unsupported;
    return loadFromWith(a, io, device, pack, c, layer, map, use_tfq6);
}

/// As `loadFrom`, using the caller's validated TFQ sidecar decision.
pub fn loadFromWith(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map, use_tfq6: bool) !Layer {
    var l: Loader = .{ .a = a, .pack = pack, .map = map };
    defer l.items.deinit(a);
    var block_buf: [32]u8 = undefined;
    const block = try names.blockPrefix(c, layer, &block_buf);
    const nat = try names.blockNatives(c, layer);
    var off: [24]Place = undefined;
    for (nat.items(), 0..) |spec, i| off[i] = try l.native(block, spec);
    var w: Layer = undefined;
    w.layer = layer;
    w.gate_bvl = null;
    w.x3 = null;
    w.tfq6 = null;
    w.has_pop25_moe = false;
    // the checkpoint's format picks the projections: the release's FP8 and MXFP4, or an EXL3 pack's trellises
    switch (c.format) {
        .release_fp8 => try loadFp8(&w, &l, a, io, device, block, c, layer, use_tfq6),
        .exl3 => try x3w.load(&w, &l, a, io, device, block, c, layer),
    }
    for (nat.items(), 0..) |spec, i| {
        const r = off[i].ref(w.arena);
        const s = spec.suffix;
        if (std.mem.eql(u8, s, "attn_norm.weight")) w.attn_norm = r;
        if (std.mem.eql(u8, s, "ffn_norm.weight")) w.ffn_norm = r;
        if (std.mem.eql(u8, s, "hc_attn_fn")) w.hc_attn[0] = r;
        if (std.mem.eql(u8, s, "hc_attn_scale")) w.hc_attn[1] = r;
        if (std.mem.eql(u8, s, "hc_attn_base")) w.hc_attn[2] = r;
        if (std.mem.eql(u8, s, "hc_ffn_fn")) w.hc_ffn[0] = r;
        if (std.mem.eql(u8, s, "hc_ffn_scale")) w.hc_ffn[1] = r;
        if (std.mem.eql(u8, s, "hc_ffn_base")) w.hc_ffn[2] = r;
        if (std.mem.eql(u8, s, "attn.q_norm.weight")) w.q_norm = r;
        if (std.mem.eql(u8, s, "attn.kv_norm.weight")) w.kv_norm = r;
        if (std.mem.eql(u8, s, "attn.attn_sink")) w.sink = r;
        if (std.mem.eql(u8, s, "attn.compressor.norm.weight")) w.comp_norm = r;
        if (std.mem.eql(u8, s, "attn.indexer.k_norm.weight")) w.ix_k_norm = r;
        if (std.mem.eql(u8, s, "attn.indexer.weights_proj.weight")) w.ix_wp = r;
        if (std.mem.eql(u8, s, "ffn.gate.weight")) w.gate_w = r;
        if (std.mem.eql(u8, s, "ffn.gate.bias")) w.gate_b = r;
        if (std.mem.eql(u8, s, "engram.q_weight")) w.engram.?.q = r;
        if (std.mem.eql(u8, s, "engram.k_weight")) w.engram.?.k = r;
    }
    return w;
}

/// Wave 1 P2: Certified zero-KLD INT8 shadow + per-row Cauchy-Schwarz `c_r` bounds for target `lm_head`.
/// Built once at load ONLY when `TF_DSV41_LM_HEAD_SCREEN=1`; null by default (0-byte A/B/B/A invariance).
pub const HeadI8Screen = struct {
    buf: mtl.Buffer,
    q_codes: Ref,
    scales: Ref,
    c_bounds: Ref,

    pub fn deinit(s: *HeadI8Screen) void {
        s.buf.deinit();
    }
};

/// The model's tensors outside the blocks: embed and head [vocab][hidden] bf16, the final norm in fp32.
pub const Top = struct {
    arena: mtl.Buffer,
    embed: Ref,
    norm: Ref,
    /// the release's bf16 head; unread when `head_x3` holds an EXL3 pack's head
    head: Ref,
    head_x3: ?x3w.Matrix = null,
    /// Lossless LBF11 packed copy of BF16 head.weight (memcmp == 0, -30% DRAM); null off tensor-unit GPUs or EXL3.
    head_lbf11: ?mtl.lbf11.PackedWeight = null,
    /// Optional certified zero-KLD INT8 Cauchy-Schwarz shadow for target `lm_head` (`TF_DSV41_LM_HEAD_SCREEN=1`).
    head_screen: ?HeadI8Screen = null,

    pub fn deinit(t: *Top) void {
        if (t.head_lbf11) |*h| h.deinit();
        if (t.head_screen) |*hs| hs.deinit();
        t.arena.deinit();
    }
};

/// The release keeps embed and head in bf16 and the norm in bf16 (widened to fp32 here).
pub fn loadTop(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config) !Top {
    return loadTopFrom(a, io, device, pack, c, null);
}

/// As `loadTop`, embed and head in `map`'s shard buffers when their file offsets allow.
pub fn loadTopFrom(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, map: ?*Map) !Top {
    var l: Loader = .{ .a = a, .pack = pack, .map = map };
    defer l.items.deinit(a);
    var off: [3]Place = undefined;
    // an EXL3 pack keeps embed in bf16 and its head as a trellis group
    const heads: []const []const u8 = if (c.format == .exl3) &.{"embed.weight"} else &.{ "embed.weight", "head.weight" };
    for (heads, 0..) |name, i| {
        const info = try pack.need(name);
        if (!info.is(.bf16, &.{ c.vocab, c.hidden })) return error.BadNativeTensor;
        off[i] = try l.add(info, .raw, align_fp8);
    }
    const head = if (c.format == .exl3) try x3w.group(&l, "head", c.hidden, c.vocab) else null;
    const norm = try pack.need("norm.weight");
    if (!(norm.is(.bf16, &.{c.hidden}) or norm.is(.f32, &.{c.hidden}))) return error.BadNativeTensor;
    off[2] = try l.add(norm, .f32, align_raw);
    const arena = try device.buffer(@max(l.size, 256), mtl.ResourceOptions.shared_untracked);
    errdefer arena.deinit();
    try l.fill(io, arena.contents()[0..l.size]);
    if (head) |h| try x3w.checkMarker(h, arena.contents()[0..l.size]);
    const head_ref = if (head == null) off[1].ref(arena) else Ref{ .buf = arena };
    var head_lbf11: ?mtl.lbf11.PackedWeight = null;
    if (head == null and device.tensorUnits() and c.vocab >= 128 and c.hidden >= 256 and (c.hidden & 7) == 0 and
        (@import("sys").environment.read(bool, "TF_DSV41_LBF11", true) catch true))
    {
        if (mtl.lbf11.Packer.load(device, sources.lbf11_pack)) |packer_val| {
            var packer = packer_val;
            defer packer.deinit();
            head_lbf11 = packer.packBuffer(device, head_ref.buf, head_ref.off, c.vocab, c.hidden) catch null;
        } else |_| {}
    }
    var head_screen: ?HeadI8Screen = null;
    errdefer if (head_screen) |*hs| hs.deinit();
    if (head == null and host.p2_head_markov.lmHeadScreenEnabled() and c.hidden % 32 == 0) {
        const w_bytes = (head_ref.buf.contents() + head_ref.off)[0 .. @as(usize, c.vocab) * c.hidden * 2];
        const w_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, w_bytes));
        var shadow = try host.p2_head_markov.shortlist.I8ShadowHead.buildFromBf16(a, w_bf16, c.vocab, c.hidden);
        defer shadow.deinit(a);
        const q_bytes = shadow.q_codes.len;
        const s_off = std.mem.alignForward(usize, q_bytes, 256);
        const s_bytes = shadow.scales.len * @sizeOf(f32);
        const c_off = std.mem.alignForward(usize, s_off + s_bytes, 256);
        const c_bytes = shadow.c_bounds.len * @sizeOf(f32);
        const sbuf = try device.buffer(c_off + c_bytes, mtl.ResourceOptions.shared);
        errdefer sbuf.deinit();
        const dst = sbuf.contents();
        @memcpy(dst[0..q_bytes], std.mem.sliceAsBytes(shadow.q_codes));
        @memcpy(dst[s_off..][0..s_bytes], std.mem.sliceAsBytes(shadow.scales));
        @memcpy(dst[c_off..][0..c_bytes], std.mem.sliceAsBytes(shadow.c_bounds));
        head_screen = .{
            .buf = sbuf,
            .q_codes = .{ .buf = sbuf, .off = 0 },
            .scales = .{ .buf = sbuf, .off = s_off },
            .c_bounds = .{ .buf = sbuf, .off = c_off },
        };
        std.log.info("dsv41 metal: certified zero-KLD lm_head INT8 shadow enabled ({d:.1} MiB)", .{@as(f64, @floatFromInt(c_off + c_bytes)) / (1024.0 * 1024.0)});
    }
    return .{
        .arena = arena,
        .embed = off[0].ref(arena),
        .head = head_ref,
        .norm = off[2].ref(arena),
        .head_x3 = if (head) |h| x3w.matrix(h, arena) else null,
        .head_lbf11 = head_lbf11,
        .head_screen = head_screen,
    };
}

test "fp8 projection shapes omit indexer on non-index layers and include it when present" {
    var l: Layer = undefined;
    l.wq_a = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 32 };
    l.wkv = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 64 };
    l.wq_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 32, .n = 96 };
    l.wo_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 64, .n = 16 };
    l.shared = @splat(.{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 128 });
    l.ix_wq_b = null;
    var out: [7]NamedFp8 = undefined;
    const non_index = l.fp8ProjectionShapes(&out);
    try std.testing.expectEqual(@as(usize, 6), non_index.len);
    for (non_index) |sh| try std.testing.expect(!std.mem.eql(u8, sh.name, "ix_wq_b"));
    try std.testing.expectEqualStrings("shared w2", non_index[5].name);
    l.ix_wq_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 32, .n = 256 };
    const indexed = l.fp8ProjectionShapes(&out);
    try std.testing.expectEqual(@as(usize, 7), indexed.len);
    try std.testing.expectEqualStrings("ix_wq_b", indexed[6].name);
    try std.testing.expectEqual(@as(u32, 256), indexed[6].w.n);
}
