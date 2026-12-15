//! Non-looped Inkling 2 Small EXL3 forward encoded on Metal for prompt chunks, verify windows and decode.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const exl3_proj = @import("core").exl3_projection;
const layer_plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const dense_mma = @import("dense.zig");
const small_ops = @import("small_ops.zig");
const state = @import("small_state.zig");
const model_file = @import("small_model.zig");
const Model = model_file.Model;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

pub fn profEnabled() bool {
    const raw = getenv("TF_INK2_SMALL_PROF") orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

const StageTimer = struct {
    queue: mtl.Queue,
    cb: mtl.CommandBuffer,
    e: mtl.ComputeEncoder,
    embed: f64 = 0,
    prep_attn: f64 = 0,
    attn_proj: f64 = 0,
    conv_kv: f64 = 0,
    attn: f64 = 0,
    wo: f64 = 0,
    post_conv_attn: f64 = 0,
    mlp_prep: f64 = 0,
    router: f64 = 0,
    experts: f64 = 0,
    post_conv_mlp: f64 = 0,
    final_head: f64 = 0,
    commit_hist: f64 = 0,

    fn flush(t: *StageTimer, dst: *f64) !void {
        t.e.end();
        t.cb.commit();
        t.cb.wait();
        if (t.cb.failure()) |msg| {
            std.log.err("inkling2_small prof: {s}", .{msg});
            return error.GpuFailed;
        }
        dst.* += t.cb.gpuSeconds() * 1e3;
        t.cb = t.queue.commandBuffer();
        t.e = t.cb.compute(.concurrent);
    }
};

var prof_seen_m1: bool = false;
var prof_seen_m4: bool = false;
var prof_seen_m8: bool = false;
var prof_seen_m256: bool = false;

pub const Ref = state.Ref;
pub const Segment = struct { cache: *state.Cache, rows: usize };
pub const ImageRows = struct { row: u32, rows: u32, buf: mtl.Buffer, off: usize = 0 };
pub const Options = struct {
    all: bool = false,
    ids: ?Ref = null,
    flight: ?*mtl.CommandBuffer = null,
    taps: ?state.Ref = null,
    images: []const ImageRows = &.{},
};

pub const FinalPlan = struct { work_rows: usize, logits_rows: usize, logits_row: usize, capture_rows: usize };

pub fn finalPlan(rows: usize, all: bool, taps: bool) FinalPlan {
    std.debug.assert(rows > 0);
    return .{
        .work_rows = if (all or taps) rows else 1,
        .logits_rows = if (all) rows else 1,
        .logits_row = if (!all and taps) rows - 1 else 0,
        .capture_rows = if (taps) rows else 0,
    };
}

/// DSpark tap channel for a non-looped Small layer index (layers 5,11,17,23,29,35,41 -> 0..6; final -> 7).
pub fn tapChannel(layer: u32) ?usize {
    return switch (layer) {
        5 => 0,
        11 => 1,
        17 => 2,
        23 => 3,
        29 => 4,
        35 => 5,
        41 => 6,
        else => null,
    };
}

const RArgs = extern struct { count: u32, boundary: u32 = 0 };
const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 };
pub const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
pub const DenseStep = struct { variant: usize, rows: usize };

pub fn denseStep(left: usize) DenseStep {
    std.debug.assert(left > 0);
    const take = @min(left, 32);
    const variant: usize = if (take <= 1) 0 else if (take <= 2) 1 else if (take <= 4) 2 else if (take <= 8) 3 else if (take <= 16) 4 else 5;
    return .{ .variant = variant, .rows = take };
}

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}
fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}
fn row(buf: mtl.Buffer, i: usize, row_bytes: usize) Ref {
    return at(buf, i * row_bytes);
}
fn a(x_: Ref) attention.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
fn xRef(x_: Ref) experts.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
fn view(x_: Ref) exl3_proj.View {
    return .{ .buffer = x_.buf, .offset = x_.off };
}
fn arRow(s: *state.Scratch, role: usize, rows: usize, i: usize) Ref {
    return at(s.ar, (role * rows + i) * state.hidden * 4);
}
fn arBatch(rows: usize) small_ops.ARRows {
    return .{ .rows = @intCast(rows), .blocks_stride = state.block_slots * state.hidden, .partial_stride = state.hidden, .out_stride = state.hidden };
}

fn runtime(m: *const Model, e: mtl.ComputeEncoder, op: model_file.RuntimeOp, refs: []const Ref, count: usize) void {
    e.setPipeline(m.pipes.runtime[@backingInt(op)]);
    for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
    e.setValue(RArgs{ .count = @intCast(count), .boundary = 0 }, refs.len);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

fn copyBf16(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .copy_bf16, &.{ from, to }, count);
}
fn widen(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .widen, &.{ from, to }, count);
}

fn norm(m: *const Model, e: mtl.ComputeEncoder, input: Ref, weight: ck.Tensor, out: Ref, rows: usize) void {
    e.setPipeline(m.pipes.norm);
    e.setBuffer(input.buf, input.off, 0);
    e.setBuffer(weight.buffer, weight.offset, 1);
    e.setValue(NormArgs{ .rows = @intCast(rows), .width = state.hidden, .eps = 1e-6 }, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn dense(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const k = weight.shape[weight.rank - 1];
    const n = weight.shape[weight.rank - 2];
    var base: usize = 0;
    while (base < rows) {
        const step = denseStep(rows - base);
        e.setPipeline(if (dense_mma.multiIndex(step.variant, m.pipes.matvec_outputs)) |multi| m.pipes.dense_multi[multi] else m.pipes.dense[step.variant]);
        e.setBuffer(input.buf, input.off + base * k * 2, 0);
        e.setBuffer(weight.buffer, weight.offset, 1);
        e.setValue(DenseArgs{ .rows = @intCast(step.rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n) }, 2);
        e.setBuffer(out.buf, out.off + base * n * 2, 3);
        e.dispatchGroups(mtl.Size.of(dense_mma.groups(n, step.rows, m.pipes.matvec_outputs), 1, 1), mtl.Size.of(256, 1, 1));
        base += step.rows;
    }
}

fn project(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const n: u32 = @intCast(weight.shape[weight.rank - 2]);
    const call = dense_mma.Call{ .rows = @intCast(rows), .n = n, .k = @intCast(weight.shape[weight.rank - 1]), .ldy = n };
    if (m.pipes.dense_tiled) |tiled| {
        if (dense_mma.Tiled.serves(call)) return tiled.launch(e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call);
    }
    if (m.pipes.dense_mma) |mma| {
        if (dense_mma.Mma.serves(call)) return mma.launch(e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call);
    }
    dense(m, e, weight, input, out, rows);
}

fn prepareAttentionInputs(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, layer_idx: u32, rows: usize) void {
    const lp = m.weight_plan.at(layer_idx);
    const w = &m.weights.layers[layer_idx];
    if (layer_idx == 0) {
        widen(m, e, at(s.p, 0), at(s.ar, 0), rows * state.hidden);
        e.barrier();
        norm(m, e, arRow(s, 0, rows, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
        return;
    }
    const q = m.weights.attn_queries[layer_idx - 1];
    for (0..lp.attn_queries) |role| {
        const query = at(q.buffer, q.offset + role * state.hidden * 4);
        small_ops.ar(&m.pipes.small, e, at(s.blocks, 0), at(s.partial, 0), query, arRow(s, role, rows, 0), lp.attn_sources, 1, arBatch(rows));
    }
    e.barrier();
    if (lp.kind == .local) {
        norm(m, e, arRow(s, 0, rows, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
    } else {
        norm(m, e, arRow(s, 0, rows, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
        norm(m, e, arRow(s, 1, rows, 0), w.attn.k_norm, at(s.k_norm, 0), rows);
        norm(m, e, arRow(s, 2, rows, 0), w.attn.v_norm, at(s.v_norm, 0), rows);
    }
}

fn staticPostConv(m: *const Model, e: mtl.ComputeEncoder, cache: *state.Cache, slot: usize, conv_state: usize, raw: Ref, weight: ck.Tensor, out: Ref, base: usize, rows: usize) void {
    const channels = state.convWidth(conv_state);
    const taps = cache.staged(slot, conv_state, 0);
    if (m.pipes.small.stage_conv_static != null) {
        small_ops.stageConvStatic(&m.pipes.small, e, cache.history(slot, conv_state), at(raw.buf, raw.off + base * channels * 2), taps, r(weight), at(out.buf, out.off + base * channels * 2), @intCast(rows), @intCast(channels));
        return;
    }
    copyBf16(m, e, cache.history(slot, conv_state), taps, 3 * channels);
    copyBf16(m, e, at(raw.buf, raw.off + base * channels * 2), cache.staged(slot, conv_state, 3), rows * channels);
    e.barrier();
    glue.convStatic(&m.pipes.glue, e, taps, r(weight), at(out.buf, out.off + base * channels * 2), @intCast(rows), @intCast(channels));
}

fn convKvForAttention(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize) void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    const k_out = at(s.k_conv, base * state.kv_width * 2);
    const v_out = at(s.v_conv, base * state.kv_width * 2);
    const k_raw = at(s.k_raw, base * state.kv_width * 2);
    const v_raw = at(s.v_raw, base * state.kv_width * 2);
    const k_taps = cache.staged(v.cache_slot, 0, 0);
    const v_taps = cache.staged(v.cache_slot, 1, 0);
    if (w.attn.k_conv == .static and w.attn.v_conv == .static and m.pipes.small.stage_conv_static != null) {
        small_ops.stageConvStatic(&m.pipes.small, e, cache.history(v.cache_slot, 0), k_raw, k_taps, r(w.attn.k_conv.static), k_out, @intCast(rows), state.kv_width);
        small_ops.stageConvStatic(&m.pipes.small, e, cache.history(v.cache_slot, 1), v_raw, v_taps, r(w.attn.v_conv.static), v_out, @intCast(rows), state.kv_width);
        return;
    }
    if (m.pipes.small.stage_conv_kv != null) {
        small_ops.stageConvKv(&m.pipes.small, e, cache.history(v.cache_slot, 0), k_raw, k_taps, cache.history(v.cache_slot, 1), v_raw, v_taps, @intCast(rows), state.kv_width);
    } else {
        copyBf16(m, e, cache.history(v.cache_slot, 0), k_taps, 3 * state.kv_width);
        copyBf16(m, e, k_raw, cache.staged(v.cache_slot, 0, 3), rows * state.kv_width);
        copyBf16(m, e, cache.history(v.cache_slot, 1), v_taps, 3 * state.kv_width);
        copyBf16(m, e, v_raw, cache.staged(v.cache_slot, 1, 3), rows * state.kv_width);
    }
    e.barrier();
    const knorm = if (lp.kind == .global) at(s.k_norm, 0) else at(s.q_norm, 0);
    const vnorm = if (lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    switch (w.attn.k_conv) {
        .static => |weight| glue.convStatic(&m.pipes.glue, e, k_taps, r(weight), k_out, @intCast(rows), state.kv_width),
        .dynamic => |d| small_ops.convDynamic(&m.pipes.small, e, k_taps, at(knorm.buf, knorm.off + base * state.hidden * 2), r(d.static_w), r(d.projection), k_out, @intCast(rows), state.kv_width),
    }
    switch (w.attn.v_conv) {
        .static => |weight| glue.convStatic(&m.pipes.glue, e, v_taps, r(weight), v_out, @intCast(rows), state.kv_width),
        .dynamic => |d| small_ops.convDynamic(&m.pipes.small, e, v_taps, at(vnorm.buf, vnorm.off + base * state.hidden * 2), r(d.static_w), r(d.projection), v_out, @intCast(rows), state.kv_width),
    }
}

fn attendSegments(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment) !void {
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        const rows = seg.rows;
        const cache = seg.cache;
        const layer0 = cache.attentionLayer(&m.weight_plan, v.cache_slot, rows);
        const layer = ap.Layer{ .window = layer0.window, .ring = @intCast(cache.ring(v.cache_slot)), .chunk = layer0.chunk, .tau = layer0.tau };
        const start = cache.len;
        const rr = ap.Rows{ .rows = @intCast(rows), .heads = state.heads, .kv_heads = state.kv_heads, .last_pos = @intCast(start + rows - 1), .streams = 1 };
        const prep = ap.Prep{ .qk_clip = m.config.text.qk_clip, .rel_clip = m.config.text.rel_clip, .floor = @floatFromInt(m.config.text.log_floor), .alpha = m.config.text.log_alpha, .eps = m.config.text.eps };
        const meta = attention.RowMeta{
            .pos = a(at(s.pos, base * 4)),
            .seg_of = a(at(s.seg_of, base * 4)),
            .segs = a(at(s.segs, si * @sizeOf(ap.Seg))),
        };
        const kv = attention.Cache{ .k = a(cache.keys(v.cache_slot)), .v = a(cache.values(v.cache_slot)) };
        convKvForAttention(m, e, s, cache, v, base, rows);
        e.barrier();
        attention.prep(&m.pipes.attention, e, rr, layer, prep, meta, .{ a(at(s.q_raw, base * state.query_width * 2)), a(at(s.k_conv, base * state.kv_width * 2)), a(at(s.v_conv, base * state.kv_width * 2)), a(at(s.rel_raw, base * state.rel_width * 2)) }, .{ a(r(m.weights.layers[v.layer].attn.q_scale)), a(r(m.weights.layers[v.layer].attn.rel_scale)) }, a(at(s.q_prep, base * state.query_width * 2)), a(at(s.rel_prep, base * state.rel_width * 2)), kv);
        e.barrier();
        try attention.attend(&m.pipes.attention, e, rr, layer, state.max_attention_stride, 0, meta, a(at(s.q_prep, base * state.query_width * 2)), kv, a(at(s.rel_prep, base * state.rel_width * 2)), a(r(m.weights.layers[v.layer].attn.rel_projection)), a(at(s.part_o, base * state.heads * state.max_attention_stride * ap.head_dim * 4)), a(at(s.part_ml, base * state.heads * state.max_attention_stride * 8)), a(at(s.sink, base * state.heads * 2)), a(at(s.gate, base * state.query_width * 2)), a(at(s.att, base * state.query_width * 2)));
        e.barrier();
        base += rows;
    }
}

fn routedExperts(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, layer_idx: usize, rows: usize) !void {
    if (m.weights.layers[layer_idx].modelopt) |mo| {
        const ex = if (m.pipes.experts) |*p| p else return error.UnsupportedInkling2ExpertFormat;
        const lp = m.weight_plan.at(@intCast(layer_idx)).precision;
        const precision: experts.Format = if (lp == .nvfp4) .nvfp4 else if (lp == .mxfp8) .mxfp8 else return error.UnsupportedInkling2ExpertFormat;
        const gu_call = experts.Call{ .rows = @intCast(rows), .k = state.hidden, .n = state.intermediate, .experts = state.expert_count, .topk = state.experts_per_token, .format = precision };
        const down_call = experts.Call{ .rows = @intCast(rows), .k = state.intermediate, .n = state.hidden, .experts = state.expert_count, .topk = state.experts_per_token, .format = precision };
        if (ex.small_nax != null and rows > 32) {
            const nv = precision == .nvfp4;
            const gu_globals: ?experts.Globals = if (nv) .{ .amax = xRef(r(mo.gu.amax.?)), .denominator = xRef(r(mo.gu.denominator.?)) } else null;
            const down_globals: ?experts.Globals = if (nv) .{ .amax = xRef(r(mo.down.amax.?)), .denominator = xRef(r(mo.down.denominator.?)) } else null;
            try experts.group(ex, e, xRef(at(s.route_ids, 0)), gu_call);
            e.barrier();
            try experts.naxCompact(ex, e, gu_call);
            e.barrier();
            try experts.naxMma(ex, e, false, xRef(at(s.mlp_normed, 0)), xRef(r(mo.gu.weight)), xRef(r(mo.gu.scale)), gu_globals, xRef(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.naxMma(ex, e, true, xRef(at(s.gu, 0)), xRef(r(mo.down.weight)), xRef(r(mo.down.scale)), down_globals, xRef(at(s.down, 0)), down_call);
            e.barrier();
        } else if (ex.mma != null and rows >= experts.mma_rows) {
            const nv = precision == .nvfp4;
            const gu_globals: ?experts.Globals = if (nv) .{ .amax = xRef(r(mo.gu.amax.?)), .denominator = xRef(r(mo.gu.denominator.?)) } else null;
            const down_globals: ?experts.Globals = if (nv) .{ .amax = xRef(r(mo.down.amax.?)), .denominator = xRef(r(mo.down.denominator.?)) } else null;
            try experts.group(ex, e, xRef(at(s.route_ids, 0)), gu_call);
            e.barrier();
            try experts.mma(ex, e, false, xRef(at(s.mlp_normed, 0)), xRef(r(mo.gu.weight)), xRef(r(mo.gu.scale)), gu_globals, xRef(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.mma(ex, e, true, xRef(at(s.gu, 0)), xRef(r(mo.down.weight)), xRef(r(mo.down.scale)), down_globals, xRef(at(s.down, 0)), down_call);
            e.barrier();
        } else if (rows >= 2) {
            var row0: usize = 0;
            while (row0 < rows) {
                const take: usize = @min(rows - row0, experts.max_grouped_rows);
                const chunk_gu = experts.Call{ .rows = @intCast(take), .k = state.hidden, .n = state.intermediate, .experts = state.expert_count, .topk = state.experts_per_token, .format = precision };
                const chunk_down = experts.Call{ .rows = @intCast(take), .k = state.intermediate, .n = state.hidden, .experts = state.expert_count, .topk = state.experts_per_token, .format = precision };
                const x_in = xRef(row(s.mlp_normed, row0, state.hidden * 2));
                const ids_in = xRef(row(s.route_ids, row0, state.experts_per_token * 4));
                const gu_out = xRef(row(s.gu, row0, state.experts_per_token * state.intermediate * 2));
                const down_out = xRef(row(s.down, row0, state.experts_per_token * state.hidden * 2));
                try experts.groupBuckets(ex, e, ids_in, xRef(at(s.expert_group, 0)), chunk_gu);
                e.barrier();
                if (precision == .nvfp4) {
                    try experts.guGrouped(ex, e, x_in, xRef(r(mo.gu.weight)), xRef(r(mo.gu.scale)), .{ .amax = xRef(r(mo.gu.amax.?)), .denominator = xRef(r(mo.gu.denominator.?)) }, xRef(at(s.expert_group, 0)), gu_out, chunk_gu);
                    e.barrier();
                    try experts.nvfp4DownGrouped(ex, e, gu_out, xRef(r(mo.down.weight)), xRef(r(mo.down.scale)), xRef(r(mo.down.amax.?)), xRef(r(mo.down.denominator.?)), xRef(at(s.expert_group, 0)), down_out, chunk_down);
                } else {
                    try experts.guGrouped(ex, e, x_in, xRef(r(mo.gu.weight)), xRef(r(mo.gu.scale)), null, xRef(at(s.expert_group, 0)), gu_out, chunk_gu);
                    e.barrier();
                    try experts.mxfp8DownGrouped(ex, e, gu_out, xRef(r(mo.down.weight)), xRef(r(mo.down.scale)), xRef(at(s.expert_group, 0)), down_out, chunk_down);
                }
                e.barrier();
                row0 += take;
            }
        } else {
            try experts.gu(ex, e, xRef(at(s.mlp_normed, 0)), xRef(r(mo.gu.weight)), xRef(r(mo.gu.scale)), if (precision == .nvfp4) .{ .amax = xRef(r(mo.gu.amax.?)), .denominator = xRef(r(mo.gu.denominator.?)) } else null, xRef(at(s.route_ids, 0)), xRef(at(s.gu, 0)), gu_call);
            e.barrier();
            switch (precision) {
                .nvfp4 => try experts.nvfp4Down(ex, e, xRef(at(s.gu, 0)), xRef(r(mo.down.weight)), xRef(r(mo.down.scale)), xRef(r(mo.down.amax.?)), xRef(r(mo.down.denominator.?)), xRef(at(s.route_ids, 0)), xRef(at(s.down, 0)), down_call),
                .mxfp8 => try experts.mxfp8Down(ex, e, xRef(at(s.gu, 0)), xRef(r(mo.down.weight)), xRef(r(mo.down.scale)), xRef(at(s.route_ids, 0)), xRef(at(s.down, 0)), down_call),
            }
            e.barrier();
        }
        return experts.combine(ex, e, xRef(at(s.down, 0)), xRef(at(s.route_ids, 0)), xRef(at(s.route_weights, 0)), xRef(at(s.mlp_out, 0)), down_call);
    }
    const exp = &m.weights.layers[layer_idx].experts;
    if (exp.shard_ids.len > 0) e.useResources(exp.shard_ids, mtl.ResourceUsage.read);
    const total_rows = rows * state.experts_per_token;
    const w13 = exl3_proj.Experts{
        .descriptors = .{ .buffer = exp.w13_descs, .offset = 0 },
        .count = exp.count,
        .k = state.hidden,
        .n = 2 * state.intermediate,
    };
    const w2 = exl3_proj.Experts{
        .descriptors = .{ .buffer = exp.w2_descs, .offset = 0 },
        .count = exp.count,
        .k = state.intermediate,
        .n = state.hidden,
    };
    try exl3_proj.encodeIndexed(&m.pipes.exl3, e, w13, view(at(s.mlp_normed, 0)), view(at(s.gu_raw, 0)), view(at(s.exl3_scratch, 0)), .{
        .count = total_rows,
        .x_stride = state.hidden,
        .y_stride = 2 * state.intermediate,
        .output = .bf16,
        .routes = .{ .ids = view(at(s.route_ids, 0)), .repeat = state.experts_per_token },
    });
    e.barrier();
    glue.swiglu(&m.pipes.glue, e, at(s.gu_raw, 0), at(s.gu, 0), @intCast(total_rows), state.intermediate);
    e.barrier();
    try exl3_proj.encodeIndexed(&m.pipes.exl3, e, w2, view(at(s.gu, 0)), view(at(s.down, 0)), view(at(s.exl3_scratch, 0)), .{
        .count = total_rows,
        .x_stride = state.intermediate,
        .y_stride = state.hidden,
        .output = .bf16,
        .routes = .{ .ids = view(at(s.route_ids, 0)), .repeat = 1 },
    });
    e.barrier();
    glue.expertCombine(&m.pipes.glue, e, at(s.down, 0), at(s.route_weights, 0), at(s.mlp_out, 0), @intCast(rows), state.hidden);
}

fn visit(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, next_v: ?*const layer_plan.Visit, final: FinalPlan, segments: []const Segment, rows: usize, taps: ?state.Ref) !void {
    const lp = m.weight_plan.at(v.layer);
    if (taps) |to| {
        if (tapChannel(v.layer)) |ch| small_ops.captureTap(&m.pipes.small, e, at(s.p, 0), to, rows, ch);
    }
    const w = &m.weights.layers[v.layer];
    const fused_ar = m.pipes.small.attn_partial_ar_norm != null and m.pipes.small.mlp_partial_ar_norm != null and m.pipes.small.mlp_partial_ar3_norm != null;
    if (v.layer == 0) {
        widen(m, e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
        e.barrier();
        norm(m, e, at(s.partial, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
        e.barrier();
    } else if (!fused_ar) {
        widen(m, e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
        e.barrier();
        prepareAttentionInputs(m, e, s, v.layer, rows);
        e.barrier();
    }
    const knorm = if (lp.kind == .global) at(s.k_norm, 0) else at(s.q_norm, 0);
    const vnorm = if (lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    if (m.sioq_trunk) |*st| {
        st.encodeAttn(e, v.layer, at(s.q_norm, 0), knorm, vnorm, at(s.q_raw, 0), at(s.k_raw, 0), at(s.v_raw, 0), at(s.rel_raw, 0), at(s.gate, 0), @intCast(rows));
        project(m, e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
    } else {
        project(m, e, w.attn.wq, at(s.q_norm, 0), at(s.q_raw, 0), rows);
        project(m, e, w.attn.wk, knorm, at(s.k_raw, 0), rows);
        project(m, e, w.attn.wv, vnorm, at(s.v_raw, 0), rows);
        project(m, e, w.attn.wr, at(s.q_norm, 0), at(s.rel_raw, 0), rows);
        project(m, e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
        project(m, e, w.attn.gate, at(s.q_norm, 0), at(s.gate, 0), rows);
    }
    e.barrier();
    try attendSegments(m, e, s, v, segments);
    if (m.sioq_trunk) |*st| {
        st.encodeWo(e, v.layer, at(s.att, 0), at(s.attn_dense, 0), @intCast(rows));
    } else {
        project(m, e, w.attn.wo, at(s.att, 0), at(s.attn_dense, 0), rows);
    }
    e.barrier();
    var base: usize = 0;
    for (segments) |seg| {
        staticPostConv(m, e, seg.cache, v.cache_slot, 2, at(s.attn_dense, 0), w.attn_conv, at(s.attn_conv, 0), base, seg.rows);
        base += seg.rows;
    }
    e.barrier();
    if (fused_ar) {
        small_ops.attnPartialArNorm(&m.pipes.small, e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), r(w.mlp_norm), at(s.mlp_normed, 0), @intCast(rows), lp.mlp_sources, if (lp.boundary) lp.blocks_in + 1 else 0);
        e.barrier();
    } else {
        small_ops.attentionPartial(&m.pipes.small, e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.partial, 0), rows, if (lp.boundary) lp.blocks_in + 1 else 0);
        e.barrier();
        small_ops.ar(&m.pipes.small, e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), lp.mlp_sources, 1, arBatch(rows));
        e.barrier();
        norm(m, e, at(s.mlp_ar, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
        e.barrier();
    }
    small_ops.routerFast(&m.pipes.small, e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_scores, 0), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
    e.barrier();
    try routedExperts(m, e, s, v.layer, rows);
    e.barrier();
    base = 0;
    for (segments) |seg| {
        staticPostConv(m, e, seg.cache, v.cache_slot, 3, at(s.mlp_out, 0), w.mlp_conv, at(s.mlp_conv, 0), base, seg.rows);
        base += seg.rows;
    }
    e.barrier();
    if (fused_ar) {
        if (next_v) |nv| {
            const nlp = m.weight_plan.at(nv.layer);
            const nw = &m.weights.layers[nv.layer];
            if (nlp.kind == .local) {
                small_ops.mlpPartialArNorm(&m.pipes.small, e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.attn_queries[nv.layer - 1]), r(nw.attn.q_norm), at(s.p, 0), at(s.partial, 0), at(s.q_norm, 0), @intCast(rows), nlp.attn_sources);
            } else {
                small_ops.mlpPartialAr3Norm(&m.pipes.small, e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.attn_queries[nv.layer - 1]), r(nw.attn.q_norm), r(nw.attn.k_norm), r(nw.attn.v_norm), at(s.p, 0), at(s.partial, 0), at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0), @intCast(rows), nlp.attn_sources);
            }
        } else if (final.work_rows == rows) {
            small_ops.mlpPartialArNorm(&m.pipes.small, e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.output_query), r(m.weights.norm), at(s.p, 0), at(s.partial, 0), at(s.mlp_normed, 0), @intCast(rows), m.weight_plan.final_sources);
        } else {
            const last = rows - 1;
            runtime(m, e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, last * state.hidden);
            small_ops.mlpPartialArNorm(
                &m.pipes.small,
                e,
                row(s.partial, last, state.hidden * 4),
                row(s.mlp_conv, last, state.hidden * 2),
                at(s.blocks, last * state.block_slots * state.hidden * 2),
                at(s.block_inv_rms, last * state.block_slots * 4),
                r(m.weights.output_query),
                r(m.weights.norm),
                row(s.p, last, state.hidden * 2),
                row(s.partial, last, state.hidden * 4),
                at(s.mlp_normed, 0),
                1,
                m.weight_plan.final_sources,
            );
        }
    } else {
        runtime(m, e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, rows * state.hidden);
    }
    e.barrier();
}

fn commitFullHistories(m: *const Model, e: mtl.ComputeEncoder, segments: []const Segment) void {
    if (m.pipes.small.commit_histories != null) {
        for (segments) |seg| {
            small_ops.commitHistories(&m.pipes.small, e, seg.cache.taps, seg.cache.conv, @intCast(seg.rows), @intCast(seg.cache.slots), @intCast(3 + seg.cache.max_chunk_rows));
        }
        return;
    }
    for (segments) |seg| for (0..seg.cache.slots) |slot| for (0..state.conv_states) |cs| {
        copyBf16(m, e, seg.cache.staged(slot, cs, seg.rows), seg.cache.history(slot, cs), 3 * state.convWidth(cs));
    };
}

pub fn run(m: *const Model, s: *state.Scratch, cache: *state.Cache, ids: []const u32, options: Options) !void {
    return runShared(m, s, &.{.{ .cache = cache, .rows = ids.len }}, ids, options);
}

fn runSharedProfiled(m: *const Model, s: *state.Scratch, segments: []const Segment, rows: usize, options: Options) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var st_t = StageTimer{
        .queue = m.queue,
        .cb = m.queue.commandBuffer(),
        .e = undefined,
    };
    st_t.e = st_t.cb.compute(.concurrent);
    small_ops.embedNorm(&m.pipes.small, st_t.e, options.ids orelse at(s.ids, 0), r(m.weights.embed), r(m.weights.embed_norm), at(s.p, 0), @intCast(rows));
    if (options.images.len > 0) {
        st_t.e.barrier();
        for (options.images) |im| copyBf16(m, st_t.e, at(im.buf, im.off), at(s.p, @as(usize, im.row) * state.hidden * 2), @as(usize, im.rows) * state.hidden);
    }
    try st_t.flush(&st_t.embed);
    const fused_ar = m.pipes.small.attn_partial_ar_norm != null and m.pipes.small.mlp_partial_ar_norm != null and m.pipes.small.mlp_partial_ar3_norm != null;
    const final = finalPlan(rows, options.all, options.taps != null);
    const visits = m.weight_plan.visits[0..m.weight_plan.n_visits];
    for (visits, 0..) |*v, vi| {
        const next_v: ?*const layer_plan.Visit = if (vi + 1 < visits.len) &visits[vi + 1] else null;
        const lp = m.weight_plan.at(v.layer);
        if (options.taps) |to| {
            if (tapChannel(v.layer)) |ch| small_ops.captureTap(&m.pipes.small, st_t.e, at(s.p, 0), to, rows, ch);
        }
        const w = &m.weights.layers[v.layer];
        if (v.layer == 0) {
            widen(m, st_t.e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
            st_t.e.barrier();
            norm(m, st_t.e, at(s.partial, 0), w.attn.q_norm, at(s.q_norm, 0), rows);
            try st_t.flush(&st_t.prep_attn);
        } else if (!fused_ar) {
            widen(m, st_t.e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
            st_t.e.barrier();
            prepareAttentionInputs(m, st_t.e, s, v.layer, rows);
            try st_t.flush(&st_t.prep_attn);
        }

        const knorm = if (lp.kind == .global) at(s.k_norm, 0) else at(s.q_norm, 0);
        const vnorm = if (lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
        if (m.sioq_trunk) |*st| {
            st.encodeAttn(st_t.e, v.layer, at(s.q_norm, 0), knorm, vnorm, at(s.q_raw, 0), at(s.k_raw, 0), at(s.v_raw, 0), at(s.rel_raw, 0), at(s.gate, 0), @intCast(rows));
            project(m, st_t.e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
        } else {
            project(m, st_t.e, w.attn.wq, at(s.q_norm, 0), at(s.q_raw, 0), rows);
            project(m, st_t.e, w.attn.wk, knorm, at(s.k_raw, 0), rows);
            project(m, st_t.e, w.attn.wv, vnorm, at(s.v_raw, 0), rows);
            project(m, st_t.e, w.attn.wr, at(s.q_norm, 0), at(s.rel_raw, 0), rows);
            project(m, st_t.e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
            project(m, st_t.e, w.attn.gate, at(s.q_norm, 0), at(s.gate, 0), rows);
        }
        try st_t.flush(&st_t.attn_proj);

        var base: usize = 0;
        for (segments, 0..) |seg, si| {
            const srows = seg.rows;
            const cache = seg.cache;
            const layer0 = cache.attentionLayer(&m.weight_plan, v.cache_slot, srows);
            const layer = ap.Layer{ .window = layer0.window, .ring = @intCast(cache.ring(v.cache_slot)), .chunk = layer0.chunk, .tau = layer0.tau };
            const start = cache.len;
            const rr = ap.Rows{ .rows = @intCast(srows), .heads = state.heads, .kv_heads = state.kv_heads, .last_pos = @intCast(start + srows - 1), .streams = 1 };
            const prep = ap.Prep{ .qk_clip = m.config.text.qk_clip, .rel_clip = m.config.text.rel_clip, .floor = @floatFromInt(m.config.text.log_floor), .alpha = m.config.text.log_alpha, .eps = m.config.text.eps };
            const meta = attention.RowMeta{
                .pos = a(at(s.pos, base * 4)),
                .seg_of = a(at(s.seg_of, base * 4)),
                .segs = a(at(s.segs, si * @sizeOf(ap.Seg))),
            };
            const kv = attention.Cache{ .k = a(cache.keys(v.cache_slot)), .v = a(cache.values(v.cache_slot)) };
            convKvForAttention(m, st_t.e, s, cache, v, base, srows);
            try st_t.flush(&st_t.conv_kv);
            attention.prep(&m.pipes.attention, st_t.e, rr, layer, prep, meta, .{ a(at(s.q_raw, base * state.query_width * 2)), a(at(s.k_conv, base * state.kv_width * 2)), a(at(s.v_conv, base * state.kv_width * 2)), a(at(s.rel_raw, base * state.rel_width * 2)) }, .{ a(r(m.weights.layers[v.layer].attn.q_scale)), a(r(m.weights.layers[v.layer].attn.rel_scale)) }, a(at(s.q_prep, base * state.query_width * 2)), a(at(s.rel_prep, base * state.rel_width * 2)), kv);
            st_t.e.barrier();
            try attention.attend(&m.pipes.attention, st_t.e, rr, layer, state.max_attention_stride, 0, meta, a(at(s.q_prep, base * state.query_width * 2)), kv, a(at(s.rel_prep, base * state.rel_width * 2)), a(r(m.weights.layers[v.layer].attn.rel_projection)), a(at(s.part_o, base * state.heads * state.max_attention_stride * ap.head_dim * 4)), a(at(s.part_ml, base * state.heads * state.max_attention_stride * 8)), a(at(s.sink, base * state.heads * 2)), a(at(s.gate, base * state.query_width * 2)), a(at(s.att, base * state.query_width * 2)));
            try st_t.flush(&st_t.attn);
            base += srows;
        }
        if (m.sioq_trunk) |*st| {
            st.encodeWo(st_t.e, v.layer, at(s.att, 0), at(s.attn_dense, 0), @intCast(rows));
        } else {
            project(m, st_t.e, w.attn.wo, at(s.att, 0), at(s.attn_dense, 0), rows);
        }
        try st_t.flush(&st_t.wo);

        base = 0;
        for (segments) |seg| {
            staticPostConv(m, st_t.e, seg.cache, v.cache_slot, 2, at(s.attn_dense, 0), w.attn_conv, at(s.attn_conv, 0), base, seg.rows);
            base += seg.rows;
        }
        try st_t.flush(&st_t.post_conv_attn);

        if (fused_ar) {
            small_ops.attnPartialArNorm(&m.pipes.small, st_t.e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), r(w.mlp_norm), at(s.mlp_normed, 0), @intCast(rows), lp.mlp_sources, if (lp.boundary) lp.blocks_in + 1 else 0);
        } else {
            small_ops.attentionPartial(&m.pipes.small, st_t.e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.partial, 0), rows, if (lp.boundary) lp.blocks_in + 1 else 0);
            st_t.e.barrier();
            small_ops.ar(&m.pipes.small, st_t.e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), lp.mlp_sources, 1, arBatch(rows));
            st_t.e.barrier();
            norm(m, st_t.e, at(s.mlp_ar, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
        }
        try st_t.flush(&st_t.mlp_prep);

        small_ops.routerFast(&m.pipes.small, st_t.e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_scores, 0), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
        try st_t.flush(&st_t.router);

        try routedExperts(m, st_t.e, s, v.layer, rows);
        try st_t.flush(&st_t.experts);

        base = 0;
        for (segments) |seg| {
            staticPostConv(m, st_t.e, seg.cache, v.cache_slot, 3, at(s.mlp_out, 0), w.mlp_conv, at(s.mlp_conv, 0), base, seg.rows);
            base += seg.rows;
        }
        st_t.e.barrier();
        if (fused_ar) {
            if (next_v) |nv| {
                const nlp = m.weight_plan.at(nv.layer);
                const nw = &m.weights.layers[nv.layer];
                if (nlp.kind == .local) {
                    small_ops.mlpPartialArNorm(&m.pipes.small, st_t.e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.attn_queries[nv.layer - 1]), r(nw.attn.q_norm), at(s.p, 0), at(s.partial, 0), at(s.q_norm, 0), @intCast(rows), nlp.attn_sources);
                } else {
                    small_ops.mlpPartialAr3Norm(&m.pipes.small, st_t.e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.attn_queries[nv.layer - 1]), r(nw.attn.q_norm), r(nw.attn.k_norm), r(nw.attn.v_norm), at(s.p, 0), at(s.partial, 0), at(s.q_norm, 0), at(s.k_norm, 0), at(s.v_norm, 0), @intCast(rows), nlp.attn_sources);
                }
            } else if (final.work_rows == rows) {
                small_ops.mlpPartialArNorm(&m.pipes.small, st_t.e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.output_query), r(m.weights.norm), at(s.p, 0), at(s.partial, 0), at(s.mlp_normed, 0), @intCast(rows), m.weight_plan.final_sources);
            } else {
                const last = rows - 1;
                runtime(m, st_t.e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, last * state.hidden);
                small_ops.mlpPartialArNorm(&m.pipes.small, st_t.e, row(s.partial, last, state.hidden * 4), row(s.mlp_conv, last, state.hidden * 2), at(s.blocks, last * state.block_slots * state.hidden * 2), at(s.block_inv_rms, last * state.block_slots * 4), r(m.weights.output_query), r(m.weights.norm), row(s.p, last, state.hidden * 2), row(s.partial, last, state.hidden * 4), at(s.mlp_normed, 0), 1, m.weight_plan.final_sources);
            }
        } else {
            runtime(m, st_t.e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, rows * state.hidden);
        }
        try st_t.flush(&st_t.post_conv_mlp);
    }
    if (!fused_ar) {
        widen(m, st_t.e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
        st_t.e.barrier();
        const first: usize = if (final.work_rows == rows) 0 else rows - 1;
        small_ops.ar(&m.pipes.small, st_t.e, at(s.blocks, first * state.block_slots * state.hidden * 2), row(s.partial, first, state.hidden * 4), r(m.weights.output_query), at(s.mlp_ar, 0), m.weight_plan.final_sources, 1, arBatch(final.work_rows));
        st_t.e.barrier();
        norm(m, st_t.e, at(s.mlp_ar, 0), m.weights.norm, at(s.mlp_normed, 0), final.work_rows);
        st_t.e.barrier();
    }
    if (options.taps) |to| small_ops.captureTap(&m.pipes.small, st_t.e, at(s.mlp_normed, 0), to, final.capture_rows, state.feature_taps - 1);
    const logits = if (options.all) at(s.logits_all, 0) else at(segments[0].cache.logits, 0);
    if (m.sioq_trunk) |*st| {
        st.encodeLogits(st_t.e, at(s.mlp_normed, final.logits_row * state.hidden * 2), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
    } else {
        small_ops.logits(&m.pipes.small, st_t.e, at(s.mlp_normed, final.logits_row * state.hidden * 2), r(m.weights.unembed), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
    }
    try st_t.flush(&st_t.final_head);
    commitFullHistories(m, st_t.e, segments);
    st_t.e.end();
    st_t.cb.commit();
    st_t.cb.wait();
    st_t.commit_hist += st_t.cb.gpuSeconds() * 1e3;
    const sum = st_t.embed + st_t.prep_attn + st_t.attn_proj + st_t.conv_kv + st_t.attn + st_t.wo + st_t.post_conv_attn + st_t.mlp_prep + st_t.router + st_t.experts + st_t.post_conv_mlp + st_t.final_head + st_t.commit_hist;
    std.log.info(
        "[SMALL_PROF_STAGES] rows={d} gpu_sum={d:.2}ms | emb={d:.2} prep={d:.2} proj={d:.2} ckv={d:.2} attn={d:.2} wo={d:.2} pca={d:.2} mprep={d:.2} rtr={d:.2} exp={d:.2} pcm={d:.2} head={d:.2} chist={d:.2}",
        .{ rows, sum, st_t.embed, st_t.prep_attn, st_t.attn_proj, st_t.conv_kv, st_t.attn, st_t.wo, st_t.post_conv_attn, st_t.mlp_prep, st_t.router, st_t.experts, st_t.post_conv_mlp, st_t.final_head, st_t.commit_hist },
    );
}

pub fn runShared(m: *const Model, s: *state.Scratch, segments: []const Segment, ids: []const u32, options: Options) !void {
    const rows = ids.len;
    if (rows == 0 or rows > s.rows or segments.len == 0 or segments.len > state.max_segments or (!options.all and segments.len != 1)) return error.Inkling2RowsExceeded;
    var total: usize = 0;
    for (segments) |seg| {
        if (seg.rows == 0 or seg.rows > seg.cache.max_chunk_rows or seg.cache.len + seg.rows > seg.cache.capacity) return error.Inkling2ContextFull;
        if (seg.rows > state.window_rows and seg.cache.pending != null) return error.Inkling2CacheTransaction;
        if (seg.cache.pending) |pending| if (pending != seg.rows) return error.Inkling2CacheTransaction;
        total = std.math.add(usize, total, seg.rows) catch return error.Inkling2Segments;
    }
    if (total != rows) return error.Inkling2Segments;
    if (options.ids == null) {
        for (ids) |id| if (id >= m.config.text.vocab) return error.Inkling2Token;
        @memcpy(s.ids.slice(u32, rows), ids);
    }
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        for (0..seg.rows) |i| {
            s.pos.slice(i32, rows)[base + i] = @intCast(seg.cache.len + i);
            s.seg_of.slice(i32, rows)[base + i] = 0;
        }
        s.segs.slice(ap.Seg, state.max_segments)[si] = .{ .row0 = 0, .n = @intCast(seg.rows), .p0 = @intCast(seg.cache.len), .off = 0 };
        base += seg.rows;
    }

    if (options.images.len > 0) {
        if (segments.len != 1 or options.ids != null) return error.Inkling2ImageRows;
        for (options.images) |im| {
            const end = @as(usize, im.row) + im.rows;
            if (im.rows == 0 or end > ids.len or im.off + @as(usize, im.rows) * state.hidden * 2 > im.buf.length()) return error.Inkling2ImageRows;
            for (ids[im.row..end]) |id| if (id != m.config.image_token) return error.Inkling2ImageRows;
        }
    }
    if (profEnabled() and options.flight == null and segments.len == 1) {
        if (rows == 1 and !prof_seen_m1) {
            prof_seen_m1 = true;
            return runSharedProfiled(m, s, segments, rows, options);
        } else if (rows == 4 and !prof_seen_m4) {
            prof_seen_m4 = true;
            return runSharedProfiled(m, s, segments, rows, options);
        } else if (rows == 8 and !prof_seen_m8) {
            prof_seen_m8 = true;
            return runSharedProfiled(m, s, segments, rows, options);
        } else if (rows == state.prompt_rows and !prof_seen_m256) {
            prof_seen_m256 = true;
            return runSharedProfiled(m, s, segments, rows, options);
        }
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.concurrent);
    small_ops.embedNorm(&m.pipes.small, e, options.ids orelse at(s.ids, 0), r(m.weights.embed), r(m.weights.embed_norm), at(s.p, 0), @intCast(rows));
    if (options.images.len > 0) {
        e.barrier();
        for (options.images) |im| copyBf16(m, e, at(im.buf, im.off), at(s.p, @as(usize, im.row) * state.hidden * 2), @as(usize, im.rows) * state.hidden);
    }
    e.barrier();
    const fused_ar = m.pipes.small.attn_partial_ar_norm != null and m.pipes.small.mlp_partial_ar_norm != null and m.pipes.small.mlp_partial_ar3_norm != null;
    const final = finalPlan(rows, options.all, options.taps != null);
    const visits = m.weight_plan.visits[0..m.weight_plan.n_visits];
    for (visits, 0..) |*v, vi| {
        const next_v: ?*const layer_plan.Visit = if (vi + 1 < visits.len) &visits[vi + 1] else null;
        try visit(m, e, s, v, next_v, final, segments, rows, options.taps);
    }
    if (!fused_ar) {
        widen(m, e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
        e.barrier();
        const first: usize = if (final.work_rows == rows) 0 else rows - 1;
        small_ops.ar(&m.pipes.small, e, at(s.blocks, first * state.block_slots * state.hidden * 2), row(s.partial, first, state.hidden * 4), r(m.weights.output_query), at(s.mlp_ar, 0), m.weight_plan.final_sources, 1, arBatch(final.work_rows));
        e.barrier();
        norm(m, e, at(s.mlp_ar, 0), m.weights.norm, at(s.mlp_normed, 0), final.work_rows);
        e.barrier();
    }
    if (options.taps) |to| small_ops.captureTap(&m.pipes.small, e, at(s.mlp_normed, 0), to, final.capture_rows, state.feature_taps - 1);
    const logits = if (options.all) at(s.logits_all, 0) else at(segments[0].cache.logits, 0);
    if (m.sioq_trunk) |*st| {
        st.encodeLogits(e, at(s.mlp_normed, final.logits_row * state.hidden * 2), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
    } else {
        small_ops.logits(&m.pipes.small, e, at(s.mlp_normed, final.logits_row * state.hidden * 2), r(m.weights.unembed), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
    }
    commitFullHistories(m, e, segments);
    e.end();
    cb.commit();
    if (options.flight) |flight| {
        flight.* = cb.retain();
        return;
    }
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_small forward: {s}", .{msg});
        return error.GpuFailed;
    }
}
