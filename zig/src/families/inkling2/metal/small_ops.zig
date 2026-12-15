//! Inkling 2 Small (H=4608, E=384, 8 blocks/taps) Metal pipelines and encoders.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_metal");
pub const plan = @import("inkling2_small_ops_plan");

pub const Ref = @import("inkling2_metal_ref").Ref;

pub const Pipelines = struct {
    embed_norm: mtl.Pipeline,
    ar: mtl.Pipeline,
    conv_dynamic: mtl.Pipeline,
    router: mtl.Pipeline,
    logits: mtl.Pipeline,
    attention_partial: mtl.Pipeline,
    capture_tap: mtl.Pipeline,
    route_scores: ?mtl.Pipeline = null,
    route_select: ?mtl.Pipeline = null,
    attn_partial_ar_norm: ?mtl.Pipeline = null,
    mlp_partial_ar_norm: ?mtl.Pipeline = null,
    mlp_partial_ar3_norm: ?mtl.Pipeline = null,
    stage_conv_static: ?mtl.Pipeline = null,
    stage_conv_kv: ?mtl.Pipeline = null,
    commit_histories: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.small_ops);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const kinds = std.enums.values(plan.Kind);
        var pipes: [kinds.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (kinds, 0..) |k, i| {
            pipes[i] = try mtl.Pipeline.init(device, lib, k.symbol(), false);
            made += 1;
            if (pipes[i].maxThreads() < k.threads()) return error.SmallOpsThreads;
        }
        var out: Pipelines = .{
            .embed_norm = pipes[0],
            .ar = pipes[1],
            .conv_dynamic = pipes[2],
            .router = pipes[3],
            .logits = pipes[4],
            .attention_partial = pipes[5],
            .capture_tap = pipes[6],
        };
        errdefer out.deinitExtras();
        out.route_scores = mtl.Pipeline.init(device, lib, "tf_ink2_small_route_scores", false) catch null;
        out.route_select = mtl.Pipeline.init(device, lib, "tf_ink2_small_route_select", false) catch null;
        out.attn_partial_ar_norm = mtl.Pipeline.init(device, lib, "tf_ink2_small_attn_partial_ar_norm", false) catch null;
        out.mlp_partial_ar_norm = mtl.Pipeline.init(device, lib, "tf_ink2_small_mlp_partial_ar_norm", false) catch null;
        out.mlp_partial_ar3_norm = mtl.Pipeline.init(device, lib, "tf_ink2_small_mlp_partial_ar3_norm", false) catch null;
        out.stage_conv_static = mtl.Pipeline.init(device, lib, "tf_ink2_small_stage_conv_static", false) catch null;
        out.stage_conv_kv = mtl.Pipeline.init(device, lib, "tf_ink2_small_stage_conv_kv", false) catch null;
        out.commit_histories = mtl.Pipeline.init(device, lib, "tf_ink2_small_commit_histories", false) catch null;
        return out;
    }

    fn deinitExtras(p: *Pipelines) void {
        if (p.commit_histories) |x| x.deinit();
        if (p.stage_conv_kv) |x| x.deinit();
        if (p.stage_conv_static) |x| x.deinit();
        if (p.mlp_partial_ar3_norm) |x| x.deinit();
        if (p.mlp_partial_ar_norm) |x| x.deinit();
        if (p.attn_partial_ar_norm) |x| x.deinit();
        if (p.route_select) |x| x.deinit();
        if (p.route_scores) |x| x.deinit();
    }

    pub fn deinit(p: *Pipelines) void {
        p.deinitExtras();
        p.embed_norm.deinit();
        p.ar.deinit();
        p.conv_dynamic.deinit();
        p.router.deinit();
        p.logits.deinit();
        p.attention_partial.deinit();
        p.capture_tap.deinit();
    }
};

const EmbedArgs = extern struct { rows: u32 };
pub fn embedNorm(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, table: Ref, weight: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0);
    e.setPipeline(p.embed_norm);
    inline for (.{ ids, table, weight, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(EmbedArgs{ .rows = rows }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const ARArgs = extern struct { sources: u32, queries: u32, rows: u32, blocks_stride: u32, partial_stride: u32, out_stride: u32 };
pub const ARRows = struct { rows: u32 = 1, blocks_stride: u32 = 0, partial_stride: u32 = 0, out_stride: u32 = 0 };
pub fn ar(p: *const Pipelines, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources_: u32, queries_: u32, batch: ARRows) void {
    std.debug.assert(sources_ > 0 and sources_ <= plan.max_sources and queries_ > 0 and queries_ <= 3 and batch.rows > 0);
    e.setPipeline(p.ar);
    inline for (.{ blocks, partial, queries, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ARArgs{
        .sources = sources_,
        .queries = queries_,
        .rows = batch.rows,
        .blocks_stride = batch.blocks_stride,
        .partial_stride = batch.partial_stride,
        .out_stride = batch.out_stride,
    }, 4);
    e.dispatchGroups(mtl.Size.of(queries_, batch.rows, 1), mtl.Size.of(256, 1, 1));
}

const ConvArgs = extern struct { rows: u32, channels: u32 };
pub fn convDynamic(p: *const Pipelines, e: mtl.ComputeEncoder, taps: Ref, input: Ref, static_w: Ref, projection: Ref, out: Ref, rows: u32, channels: u32) void {
    std.debug.assert(rows > 0 and channels > 0 and channels % 128 == 0);
    e.setPipeline(p.conv_dynamic);
    inline for (.{ taps, input, static_w, projection, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(ConvArgs{ .rows = rows, .channels = channels }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const RouteArgs = extern struct { rows: u32 };
pub fn router(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, weight: Ref, bias: Ref, ids: Ref, weights: Ref, rows: u32) void {
    std.debug.assert(rows > 0);
    e.setPipeline(p.router);
    inline for (.{ x, weight, bias, ids, weights }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RouteArgs{ .rows = rows }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const LogitArgs = extern struct { rows: u32, vocab: u32 };
pub fn logits(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, unembed: Ref, out: Ref, rows: u32, vocab: u32) void {
    std.debug.assert(rows > 0 and vocab > 0);
    e.setPipeline(p.logits);
    inline for (.{ h, unembed, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(LogitArgs{ .rows = rows, .vocab = vocab }, 3);
    e.dispatchThreads(mtl.Size.of(vocab, rows, 1), mtl.Size.of(32, 1, 1));
}

const RuntimeArgs = extern struct { count: u32, boundary: u32 };
pub fn attentionPartial(p: *const Pipelines, e: mtl.ComputeEncoder, prev: Ref, x: Ref, blocks: Ref, out: Ref, rows: usize, boundary: usize) void {
    const count: u32 = @intCast(rows * plan.hidden);
    e.setPipeline(p.attention_partial);
    inline for (.{ prev, x, blocks, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RuntimeArgs{ .count = count, .boundary = @intCast(boundary) }, 4);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn captureTap(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, out: Ref, rows: usize, channel: usize) void {
    std.debug.assert(channel < plan.tap_channels);
    const count: u32 = @intCast(rows * plan.hidden);
    e.setPipeline(p.capture_tap);
    inline for (.{ x, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(RuntimeArgs{ .count = count, .boundary = @intCast(channel) }, 2);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn routerFast(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, weight: Ref, bias: Ref, scores: Ref, ids: Ref, weights: Ref, rows: u32) void {
    if (p.route_scores != null and p.route_select != null) {
        e.setPipeline(p.route_scores.?);
        inline for (.{ x, weight, scores }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(RouteArgs{ .rows = rows }, 3);
        e.dispatchGroups(mtl.Size.of((plan.expert_count + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        e.setPipeline(p.route_select.?);
        inline for (.{ scores, bias, ids, weights }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(RouteArgs{ .rows = rows }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, 1, 1));
        return;
    }
    router(p, e, x, weight, bias, ids, weights, rows);
}

const AttnPartialArNormArgs = extern struct { rows: u32, sources: u32, boundary: u32 };
pub fn attnPartialArNorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    prev: Ref,
    attn_conv: Ref,
    blocks: Ref,
    block_inv_rms: Ref,
    partial: Ref,
    query: Ref,
    norm_w: Ref,
    out: Ref,
    rows: u32,
    sources_: u32,
    boundary: u32,
) void {
    e.setPipeline(p.attn_partial_ar_norm.?);
    inline for (.{ prev, attn_conv, blocks, block_inv_rms, partial, query, norm_w, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(AttnPartialArNormArgs{ .rows = rows, .sources = sources_, .boundary = boundary }, 8);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const MlpPartialArNormArgs = extern struct { rows: u32, sources: u32 };
pub fn mlpPartialArNorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    partial_in: Ref,
    mlp_conv: Ref,
    blocks: Ref,
    block_inv_rms: Ref,
    query: Ref,
    norm_w: Ref,
    p_out: Ref,
    partial_out: Ref,
    norm_out: Ref,
    rows: u32,
    sources_: u32,
) void {
    e.setPipeline(p.mlp_partial_ar_norm.?);
    inline for (.{ partial_in, mlp_conv, blocks, block_inv_rms, query, norm_w, p_out, partial_out, norm_out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(MlpPartialArNormArgs{ .rows = rows, .sources = sources_ }, 9);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn mlpPartialAr3Norm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    partial_in: Ref,
    mlp_conv: Ref,
    blocks: Ref,
    block_inv_rms: Ref,
    queries: Ref,
    q_norm_w: Ref,
    k_norm_w: Ref,
    v_norm_w: Ref,
    p_out: Ref,
    partial_out: Ref,
    q_out: Ref,
    k_out: Ref,
    v_out: Ref,
    rows: u32,
    sources_: u32,
) void {
    e.setPipeline(p.mlp_partial_ar3_norm.?);
    inline for (.{ partial_in, mlp_conv, blocks, block_inv_rms, queries, q_norm_w, k_norm_w, v_norm_w, p_out, partial_out, q_out, k_out, v_out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(MlpPartialArNormArgs{ .rows = rows, .sources = sources_ }, 13);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

const StageConvArgs = extern struct { rows: u32, channels: u32 };
pub fn stageConvStatic(p: *const Pipelines, e: mtl.ComputeEncoder, hist: Ref, raw: Ref, staged: Ref, weight: Ref, out: Ref, rows: u32, channels: u32) void {
    e.setPipeline(p.stage_conv_static.?);
    inline for (.{ hist, raw, staged, weight, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(StageConvArgs{ .rows = rows, .channels = channels }, 5);
    e.dispatchThreads(mtl.Size.of(channels, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageConvKv(p: *const Pipelines, e: mtl.ComputeEncoder, k_hist: Ref, k_raw: Ref, k_staged: Ref, v_hist: Ref, v_raw: Ref, v_staged: Ref, rows: u32, channels: u32) void {
    e.setPipeline(p.stage_conv_kv.?);
    inline for (.{ k_hist, k_raw, k_staged, v_hist, v_raw, v_staged }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(StageConvArgs{ .rows = rows, .channels = channels }, 6);
    e.dispatchThreads(mtl.Size.of(2 * channels, 1, 1), mtl.Size.of(256, 1, 1));
}

const CommitHistArgs = extern struct { offset: u32, slots: u32, tap_rows: u32 };
pub fn commitHistories(p: *const Pipelines, e: mtl.ComputeEncoder, taps: mtl.Buffer, conv: mtl.Buffer, offset: u32, slots: u32, tap_rows: u32) void {
    e.setPipeline(p.commit_histories.?);
    e.setBuffer(taps, 0, 0);
    e.setBuffer(conv, 0, 1);
    e.setValue(CommitHistArgs{ .offset = offset, .slots = slots, .tap_rows = tap_rows }, 2);
    e.dispatchThreads(mtl.Size.of(slots * 3 * 11264, 1, 1), mtl.Size.of(256, 1, 1));
}
