//! GLM-5.3's MLX checkpoint (mlx-community/GLM-5.3-4bit and an MTP head beside it) as affine row matrices and norms.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../core/checkpoint_metal.zig");
const rows = @import("../../core/row_projection.zig");
const mlx_affine = @import("../../core/quant/mlx_affine.zig");
const route = @import("../../core/moe_route.zig");
const cfg = @import("engine_config.zig");

pub const Tensor = ck.Tensor;
pub const Linear = rows.Weights;

/// The index head weights' rows as the kernels read them: 32 real rows padded to a 64-row matrix.
pub const iw_rows = 64;

/// x's projections stacked into one matrix at load: q_a [0, 2048), kv_a [2048, 2624), then a full layer's indexer
/// wk [2624, 2752) and weights_proj padded to 64 rows [2752, 2816).
pub const kv_col = 2048;
pub const wk_col = 2624;
pub const wp_col = 2752;

/// A full layer's DSA indexer: wq_b [32 * 128, q_lora] and the key LayerNorm (wk and weights_proj are in Attention.x).
pub const Indexer = struct { wq_b: Linear, k_norm: Tensor, k_bias: Tensor };
pub const Attention = struct {
    /// q_a, kv_a (and wk, weights_proj) stacked: the x projections' one product, rows `x.n` wide.
    x: Linear,
    q_b: Linear,
    /// [heads] matrices [kv_lora, nope] and [v_dim, kv_lora], back to back.
    embed_q: Linear,
    unembed: Linear,
    o: Linear,
    q_norm: Tensor,
    kv_norm: Tensor,
    indexer: ?Indexer = null,
};
/// gate and up stacked into one [2 * inter, hidden] matrix at load (gate rows first), and down.
pub const Mlp = struct { gate_up: Linear, down: Linear };
/// `gate`: the router as stored (bf16 [experts, hidden]) for the prompt chunks' GEMM; `router` its 16-row repack.
pub const Moe = struct { router: mtl.Buffer, gate_w: Tensor, bias: mtl.Buffer, gate: rows.Experts, up: rows.Experts, down: rows.Experts, shared: Mlp, pairs: [3]?AffinePairs = @splat(null), prompt_params: [3]?mtl.Buffer = @splat(null), shared_packed: [2]?mtl.Buffer = @splat(null), compressed: bool = false };

pub const AffinePairs = struct {
    buffer: mtl.Buffer,
    table_offset: usize,
    count: usize,

    // One FP32 pair per entry, shared by every group with those exact BF16 parameters.
    pub fn correctedDownTable(pairs: AffinePairs, device: mtl.Device) !mtl.Buffer {
        const offset = pairs.table_offset / 4;
        const keys = pairs.buffer.slice(u32, offset + pairs.count)[offset..];
        const result = try device.buffer(pairs.count * 8, mtl.ResourceOptions.shared);
        const table = result.slice([2]f32, pairs.count);
        for (keys, table) |key, *slot| {
            const scale: f32 = @bitCast(key << 16);
            const bias: f32 = @bitCast(key & 0xffff0000);
            slot.* = .{ scale, bias - 128.0 * scale };
        }
        return result;
    }

    pub fn encode(gpa: std.mem.Allocator, device: mtl.Device, bank: rows.Experts, direct: ?[]u32) !AffinePairs {
        const w = bank.one;
        if (w.group != 64 or w.bits != 4 or bank.experts != 256) return error.UnexpectedBankShape;
        const n = bank.experts * w.k * w.n / w.group;
        const offset = std.mem.alignForward(usize, n * 2, 256);
        const buffer = try device.buffer(offset + 65536 * 4, mtl.ResourceOptions.shared);
        errdefer buffer.deinit();
        const codes = buffer.slice(u16, n);
        const table = buffer.slice(u32, offset / 4 + 65536)[offset / 4 ..];
        const scales = w.scales.slice(u16, w.s_off / 2 + n)[w.s_off / 2 ..];
        const biases = w.biases.slice(u16, w.b_off / 2 + n)[w.b_off / 2 ..];
        var seen: std.AutoHashMapUnmanaged(u32, u16) = .empty;
        defer seen.deinit(gpa);
        for (codes, scales, biases, 0..) |*code, scale, bias, i| {
            const pair = @as(u32, scale) | (@as(u32, bias) << 16);
            if (direct) |dst| dst[i] = pair;
            const entry = try seen.getOrPut(gpa, pair);
            if (!entry.found_existing) {
                const id = seen.count() - 1;
                if (id >= table.len) return error.TooManyAffinePairs;
                table[id] = pair;
                entry.value_ptr.* = @intCast(id);
            }
            code.* = entry.value_ptr.*;
        }
        return .{ .buffer = buffer, .table_offset = offset, .count = seen.count() };
    }
};

pub const Mtp = struct { eh: Linear, enorm: Tensor, hnorm: Tensor, norm: Tensor };
pub const Layer = struct { input_norm: Tensor, post_norm: Tensor, attn: Attention, ffn: union(enum) { dense: Mlp, moe: Moe } };

pub const Weights = struct {
    embed: Linear,
    head: ?Linear,
    head_hi4: ?Linear = null,
    norm: ?Tensor,
    layers: []Layer, // the main stack's first layers, then the MTP layer when loaded
    main: usize, // main-stack layers in `layers`
    mtp: ?Mtp,
    packed_meta: ?mtl.Buffer = null,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        for (w.layers) |l| if (l.ffn == .moe) {
            l.ffn.moe.router.deinit();
            l.ffn.moe.bias.deinit();
        };
        gpa.free(w.layers);
        if (w.packed_meta) |buffer| buffer.deinit();
    }
};

/// Main MoE layers starting at layer 3. Zero/missing leaves the original path intact.
pub fn packedLayers() !usize {
    const raw = std.c.getenv("GLM_AX_PACK_EXPERT_LAYERS") orelse return 0;
    const n = try std.fmt.parseInt(usize, std.mem.span(raw), 10);
    if (n > 75) return error.InvalidPackedExpertLayers;
    return n;
}

fn packedName(n: []const u8) bool {
    if (!std.mem.startsWith(u8, n, "model.layers.")) return false;
    const rest = n["model.layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const layer_id = std.fmt.parseInt(usize, rest[0..dot], 10) catch return false;
    if (layer_id < 3 or layer_id >= 3 + (packedLayers() catch return false)) return false;
    const tail = rest[dot..];
    return std.mem.indexOf(u8, tail, ".mlp.switch_mlp.") != null and
        (std.mem.endsWith(u8, tail, ".scales") or std.mem.endsWith(u8, tail, ".biases"));
}

fn name(buf: []u8, a: []const u8, b: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ a, b });
}

fn tensor(c: *const ck.Checkpoint, prefix: []const u8, suffix: []const u8, count: usize) !Tensor {
    var buf: [256]u8 = undefined;
    const n = try name(&buf, prefix, suffix);
    const t = try c.get(n);
    if (t.dtype != .bf16 or t.count() != count) {
        std.log.err("glm_ax: {s} is not bf16[{d}]", .{ n, count });
        return error.UnexpectedGlmTensor;
    }
    return t;
}

fn affine(c: *const ck.Checkpoint, prefix: []const u8, suffix: []const u8, stack: usize, n: usize, k: usize) !Linear {
    var buf: [256]u8 = undefined;
    const w = try rows.affine(try mlx_affine.read(c, try name(&buf, prefix, suffix), .{ .stack = stack, .n = n, .k = k }));
    if (w.bits != 4 or w.group != 64) {
        std.log.err("glm_ax: {s}{s} is {d}-bit in groups of {d}; this engine takes MLX 4-bit, groups of 64", .{ prefix, suffix, w.bits, w.group });
        return error.UnsupportedGlmQuantization;
    }
    return w;
}

fn mlp(c: *ck.Checkpoint, device: mtl.Device, p: []const u8, hidden: usize, inter: usize) !Mlp {
    var gb: [128]u8 = undefined;
    var ub: [128]u8 = undefined;
    const parts = [_]Part{ .{ .module = try name(&gb, p, ".gate_proj"), .n = inter }, .{ .module = try name(&ub, p, ".up_proj"), .n = inter } };
    return .{ .gate_up = try stacked(c, device, &parts, hidden), .down = try affine(c, p, ".down_proj", 1, hidden, inter) };
}

/// The modules `stacked` reads from their files: a checkpoint keeps them out of its shard buffers.
pub fn later(n: []const u8, _: usize) bool {
    if (packedName(n)) return true;
    const parts = [_][]const u8{ ".self_attn.q_a_proj.", ".self_attn.kv_a_proj_with_mqa.", ".indexer.wk.", ".indexer.weights_proj.", ".shared_experts.gate_proj.", ".shared_experts.up_proj.", ".mlp.gate_proj.", ".mlp.up_proj." };
    for (parts) |x| if (std.mem.indexOf(u8, n, x) != null) return true;
    return false;
}

/// One module of a stacked matrix: its rows (`n`), and the rows it takes (`pad`, zero past `n`; 0: n).
const Part = struct { module: []const u8, n: usize, pad: usize = 0 };

/// MLX 4-bit modules (each [n, k], left in their files) stacked by rows into one matrix in owned buffers.
fn stacked(c: *ck.Checkpoint, device: mtl.Device, parts: []const Part, k: usize) !Linear {
    var rows_: usize = 0;
    for (parts) |p| rows_ += if (p.pad > 0) p.pad else p.n;
    const words = k / 8; // u32 words a row at 4 bits
    const groups = k / 64;
    const wn = rows_ * words * 4;
    const tn = rows_ * groups * 2;
    const wb = try device.buffer(wn, mtl.ResourceOptions.shared);
    try c.own(wb, wn);
    const sb = try device.buffer(tn, mtl.ResourceOptions.shared);
    try c.own(sb, tn);
    const bb = try device.buffer(tn, mtl.ResourceOptions.shared);
    try c.own(bb, tn);
    @memset(wb.contents()[0..wn], 0);
    @memset(sb.contents()[0..tn], 0);
    @memset(bb.contents()[0..tn], 0);
    var at: usize = 0;
    for (parts) |p| {
        var nb: [320]u8 = undefined;
        inline for (.{ ".weight", ".scales", ".biases" }, 0..) |suffix, i| {
            const full = try std.fmt.bufPrint(&nb, "{s}{s}", .{ p.module, suffix });
            const d = c.deferred.get(full) orelse {
                std.log.err("glm_ax: {s} is not in a file to stack", .{full});
                return error.MissingGlmTensor;
            };
            const per: usize = if (i == 0) words * 4 else groups * 2;
            const dt: ck.DType = if (i == 0) .u32 else .bf16;
            if (d.dtype != dt or d.rank != 2 or d.shape[0] != p.n or d.shape[1] * dt.size() != per or d.bytes != p.n * per) {
                std.log.err("glm_ax: {s} is not an MLX 4-bit [{d}, {d}] part (groups of 64)", .{ full, p.n, k });
                return error.UnsupportedGlmQuantization;
            }
            const buf = if (i == 0) wb else if (i == 1) sb else bb;
            try c.read(full, 0, buf.contents()[at * per ..][0 .. p.n * per]);
        }
        at += if (p.pad > 0) p.pad else p.n;
    }
    return .{ .w = wb, .scales = sb, .biases = bb, .n = rows_, .k = k, .group = 64, .bits = 4 };
}

/// The bf16 router [experts, hidden] repacked into a new shared buffer in moe_route's block order.
fn router(device: mtl.Device, t: Tensor, experts: usize, hidden: usize) !mtl.Buffer {
    if (t.dtype != .bf16 or t.count() != experts * hidden) return error.UnexpectedGlmTensor;
    const buf = try device.buffer(experts * hidden * 2, mtl.ResourceOptions.shared);
    route.pack(t.host(u16), buf.slice(u16, experts * hidden), experts, hidden);
    return buf;
}

/// The selection bias as fp32 in its own buffer (the pack holds fp32; an MTP head converted apart may hold bf16).
fn biasF32(device: mtl.Device, t: Tensor, experts: usize) !mtl.Buffer {
    if (t.count() != experts) return error.UnexpectedGlmTensor;
    const buf = try device.buffer(experts * 4, mtl.ResourceOptions.shared);
    const out = buf.slice(f32, experts);
    switch (t.dtype) {
        .f32 => @memcpy(out, t.host(f32)),
        .bf16 => for (out, t.host(u16)) |*o, h| {
            o.* = @bitCast(@as(u32, h) << 16);
        },
        else => {
            buf.deinit();
            return error.UnexpectedGlmTensor;
        },
    }
    return buf;
}

/// Replace source BF16 coefficient pairs with a 16-bit ID stream. The original
/// coefficients are deferred by `later`, so no retained checkpoint buffer owns them.
fn packedExpert(gpa: std.mem.Allocator, c: *ck.Checkpoint, device: mtl.Device, module: []const u8,
    experts: usize, n: usize, k: usize, meta: mtl.Buffer, bank: usize, one_bytes: usize) !struct { linear: Linear, pairs: AffinePairs }
{
    var names: [3][320]u8 = undefined;
    const wn = try std.fmt.bufPrint(&names[0], "{s}.weight", .{module});
    const sn = try std.fmt.bufPrint(&names[1], "{s}.scales", .{module});
    const bn = try std.fmt.bufPrint(&names[2], "{s}.biases", .{module});
    const weight = try c.get(wn);
    const scales = c.deferred.get(sn) orelse return error.MissingPackedCoefficient;
    const biases = c.deferred.get(bn) orelse return error.MissingPackedCoefficient;
    const groups = k / 64;
    const count = experts * n * groups;
    if (weight.dtype != .u32 or weight.rank != 3 or weight.shape[0] != experts or weight.shape[1] != n or
        weight.shape[2] != k / 8 or weight.bytes != experts * n * k / 2 or
        scales.dtype != .bf16 or biases.dtype != .bf16 or scales.rank != 3 or biases.rank != 3 or
        scales.shape[0] != experts or biases.shape[0] != experts or scales.shape[1] != n or biases.shape[1] != n or
        scales.shape[2] != groups or biases.shape[2] != groups or scales.bytes != count * 2 or biases.bytes != count * 2 or
        one_bytes != count * 2) return error.UnexpectedPackedCoefficient;
    const table_offset = std.mem.alignForward(usize, count * 2, 256);
    const pairs_buf = try device.buffer(table_offset + 65536 * 4, mtl.ResourceOptions.shared);
    errdefer pairs_buf.deinit();
    const codes = pairs_buf.slice(u16, count);
    const table = pairs_buf.slice(u32, table_offset / 4 + 65536)[table_offset / 4 ..];
    var seen: std.AutoHashMapUnmanaged(u32, u16) = .empty;
    defer seen.deinit(gpa);
    const s_chunk = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(s_chunk);
    const b_chunk = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(b_chunk);
    var at: usize = 0;
    while (at < count) {
        const take = @min(count - at, s_chunk.len / 2);
        try c.read(sn, at * 2, s_chunk[0 .. take * 2]);
        try c.read(bn, at * 2, b_chunk[0 .. take * 2]);
        for (0..take) |j| {
            const scale = std.mem.readInt(u16, s_chunk[j * 2 ..][0..2], .little);
            const bias = std.mem.readInt(u16, b_chunk[j * 2 ..][0..2], .little);
            const value = @as(u32, scale) | (@as(u32, bias) << 16);
            const entry = try seen.getOrPut(gpa, value);
            if (!entry.found_existing) {
                const id = seen.count() - 1;
                if (id >= 65536) return error.TooManyAffinePairs;
                table[id] = value;
                entry.value_ptr.* = @intCast(id);
            }
            codes[at + j] = entry.value_ptr.*;
        }
        at += take;
    }
    const linear = Linear{ .w = weight.buffer, .w_off = weight.offset,
        .scales = meta, .s_off = bank * one_bytes,
        .biases = meta, .b_off = (3 + bank) * one_bytes,
        .n = n, .k = k, .group = 64, .bits = 4 };
    try linear.validate();
    try c.own(pairs_buf, table_offset + 65536 * 4);
    return .{ .linear = linear, .pairs = .{ .buffer = pairs_buf, .table_offset = table_offset, .count = seen.count() } };
}

fn layer(gpa: std.mem.Allocator, c: *ck.Checkpoint, device: mtl.Device, f: *const cfg.Config, p: []const u8, full: bool, moe: bool,
    packed_meta: ?mtl.Buffer, compressed: bool) !Layer {
    const h: usize = f.hidden;
    var ab: [96]u8 = undefined;
    const a = try name(&ab, p, "self_attn");
    var l: Layer = undefined;
    l.input_norm = try tensor(c, p, "input_layernorm.weight", h);
    l.post_norm = try tensor(c, p, "post_attention_layernorm.weight", h);
    var xb: [4][128]u8 = undefined;
    const xparts = [_]Part{
        .{ .module = try name(&xb[0], a, ".q_a_proj"), .n = f.q_lora },
        .{ .module = try name(&xb[1], a, ".kv_a_proj_with_mqa"), .n = f.kv_lora + f.rope },
        .{ .module = try name(&xb[2], a, ".indexer.wk"), .n = f.i_dim },
        .{ .module = try name(&xb[3], a, ".indexer.weights_proj"), .n = f.i_heads, .pad = iw_rows },
    };
    l.attn = .{
        .x = try stacked(c, device, xparts[0..if (full) 4 else 2], h),
        .q_b = try affine(c, a, ".q_b_proj", 1, f.heads * f.qHead(), f.q_lora),
        .embed_q = try affine(c, a, ".embed_q", f.heads, f.kv_lora, f.nope),
        .unembed = try affine(c, a, ".unembed_out", f.heads, f.v_dim, f.kv_lora),
        .o = try affine(c, a, ".o_proj", 1, h, f.heads * f.v_dim),
        .q_norm = try tensor(c, a, ".q_a_layernorm.weight", f.q_lora),
        .kv_norm = try tensor(c, a, ".kv_a_layernorm.weight", f.kv_lora),
    };
    if (full) {
        l.attn.indexer = .{
            .wq_b = try affine(c, a, ".indexer.wq_b", 1, f.i_heads * f.i_dim, f.q_lora),
            .k_norm = try tensor(c, a, ".indexer.k_norm.weight", f.i_dim),
            .k_bias = try tensor(c, a, ".indexer.k_norm.bias", f.i_dim),
        };
    }
    var mb: [96]u8 = undefined;
    const m = try name(&mb, p, "mlp");
    if (!moe) {
        l.ffn = .{ .dense = try mlp(c, device, m, h, f.dense_inter) };
        return l;
    }
    const e: usize = f.experts;
    var rb: [128]u8 = undefined;
    const r = try router(device, try c.get(try name(&rb, m, ".gate.weight")), e, h);
    errdefer r.deinit();
    const bias = try biasF32(device, try c.get(try name(&rb, m, ".gate.e_score_correction_bias")), e);
    errdefer bias.deinit();
    var sb: [128]u8 = undefined;
    const gate = if (compressed) try packedExpert(gpa, c, device, try name(&sb, m, ".switch_mlp.gate_proj"), e, f.moe_inter, h, packed_meta.?, 0, e * f.moe_inter * h / 64 * 2) else null;
    const up = if (compressed) try packedExpert(gpa, c, device, try name(&sb, m, ".switch_mlp.up_proj"), e, f.moe_inter, h, packed_meta.?, 1, e * f.moe_inter * h / 64 * 2) else null;
    const down = if (compressed) try packedExpert(gpa, c, device, try name(&sb, m, ".switch_mlp.down_proj"), e, h, f.moe_inter, packed_meta.?, 2, e * f.moe_inter * h / 64 * 2) else null;
    l.ffn = .{ .moe = .{
        .router = r,
        .gate_w = try c.get(try name(&rb, m, ".gate.weight")),
        .bias = bias,
        .gate = .{ .one = if (gate) |x| x.linear else try affine(c, m, ".switch_mlp.gate_proj", e, f.moe_inter, h), .experts = e },
        .up = .{ .one = if (up) |x| x.linear else try affine(c, m, ".switch_mlp.up_proj", e, f.moe_inter, h), .experts = e },
        .down = .{ .one = if (down) |x| x.linear else try affine(c, m, ".switch_mlp.down_proj", e, h, f.moe_inter), .experts = e },
        .shared = try mlp(c, device, try name(&sb, m, ".shared_experts"), h, f.moe_inter),
        .pairs = .{ if (gate) |x| x.pairs else null, if (up) |x| x.pairs else null, if (down) |x| x.pairs else null },
        .compressed = compressed,
    } };
    return l;
}

/// The first `layers` main layers (all of them: the head and final norm too) and, with `mtp`, the MTP layer.
pub fn load(gpa: std.mem.Allocator, device: mtl.Device, c: *ck.Checkpoint, f: *const cfg.Config, layers: usize, mtp: bool) !Weights {
    const h: usize = f.hidden;
    const whole = layers == f.layers;
    const packed_count = try packedLayers();
    const one_bytes: usize = @as(usize, f.experts) * f.moe_inter * h / 64 * 2;
    const packed_meta: ?mtl.Buffer = if (packed_count > 0) try device.buffer(6 * one_bytes, mtl.ResourceOptions.shared) else null;
    errdefer if (packed_meta) |buffer| buffer.deinit();
    var w = Weights{
        .embed = try affine(c, "model.", "embed_tokens", 1, f.vocab, h),
        .head = if (whole) try affine(c, "", "lm_head", 1, f.vocab, h) else null,
        .norm = if (whole) try tensor(c, "model.", "norm.weight", h) else null,
        .layers = try gpa.alloc(Layer, layers + @intFromBool(mtp)),
        .main = layers,
        .mtp = null,
        .packed_meta = packed_meta,
    };
    var made: usize = 0;
    errdefer {
        for (w.layers[0..made]) |l| if (l.ffn == .moe) {
            l.ffn.moe.router.deinit();
            l.ffn.moe.bias.deinit();
        };
        gpa.free(w.layers);
    }
    for (w.layers[0..layers], 0..) |*l, i| {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{i});
        l.* = try layer(gpa, c, device, f, p, f.full.isSet(i), f.isMoe(@intCast(i)), packed_meta, i >= 3 and i < 3 + packed_count);
        made += 1;
    }
    if (mtp) {
        w.layers[layers] = try layer(gpa, c, device, f, "mtp.", true, true, packed_meta, false);
        made += 1;
        w.mtp = .{
            .eh = try affine(c, "mtp.", "eh_proj", 1, h, 2 * h),
            .enorm = try tensor(c, "mtp.", "enorm.weight", h),
            .hnorm = try tensor(c, "mtp.", "hnorm.weight", h),
            .norm = try tensor(c, "mtp.", "shared_head_norm.weight", h),
        };
    }
    return w;
}
