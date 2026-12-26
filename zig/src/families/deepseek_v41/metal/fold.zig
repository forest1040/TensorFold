//! Decode launches that fold a dependent glue launch into its neighbour (fold.metal): the same bits, one wave fewer.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

/// The widest row `prenorm` takes (its threadgroup holds the row in fp32).
pub const max_dim = 5120;
/// Threads of the prenorm's group: the collapse a thread a value, the sum of squares on the first 256.
pub const prenorm_threads = 1024;
pub const post_threads = 64;

pub const Pipelines = struct {
    combpost: mtl.Pipeline,
    combpost_lora: mtl.Pipeline,
    combpost_prenorm: mtl.Pipeline,
    combpost_prenorm_lora: mtl.Pipeline,
    prenorm: mtl.Pipeline,
    postnorm: mtl.Pipeline,
    postnorm_lora: mtl.Pipeline,
    postnorm_xq: mtl.Pipeline,
    postnorm_xq_lora: mtl.Pipeline,
    mxfp4_head_r5: mtl.Pipeline,
    mxfp4_head_mma: mtl.Pipeline,
    q2_s64_head: mtl.Pipeline,
    bf16_head_rerank_top128: mtl.Pipeline,
    head_i8_screen: mtl.Pipeline,
    head_cs_rescore: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.fold);
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.combpost = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost", false);
        errdefer p.combpost.deinit();
        p.combpost_lora = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost_lora", false);
        errdefer p.combpost_lora.deinit();
        p.combpost_prenorm = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost_prenorm", false);
        errdefer p.combpost_prenorm.deinit();
        p.combpost_prenorm_lora = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost_prenorm_lora", false);
        errdefer p.combpost_prenorm_lora.deinit();
        p.prenorm = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prenorm", false);
        errdefer p.prenorm.deinit();
        p.postnorm = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm", false);
        errdefer p.postnorm.deinit();
        p.postnorm_lora = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_lora", false);
        errdefer p.postnorm_lora.deinit();
        p.postnorm_xq = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_xq", false);
        errdefer p.postnorm_xq.deinit();
        p.postnorm_xq_lora = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_xq_lora", false);
        errdefer p.postnorm_xq_lora.deinit();
        p.mxfp4_head_r5 = try mtl.Pipeline.init(device, lib, "tf_dsv41_mxfp4_head_r5", false);
        errdefer p.mxfp4_head_r5.deinit();
        p.mxfp4_head_mma = try mtl.Pipeline.init(device, lib, "tf_dsv41_mxfp4_head_mma", false);
        errdefer p.mxfp4_head_mma.deinit();
        p.q2_s64_head = try mtl.Pipeline.init(device, lib, "tf_dsv41_q2_s64_head", false);
        errdefer p.q2_s64_head.deinit();
        p.bf16_head_rerank_top128 = try mtl.Pipeline.init(device, lib, "tf_dsv41_bf16_head_rerank_top128", false);
        errdefer p.bf16_head_rerank_top128.deinit();
        p.head_i8_screen = try mtl.Pipeline.init(device, lib, "tf_dsv41_head_i8_screen", false);
        errdefer p.head_i8_screen.deinit();
        p.head_cs_rescore = try mtl.Pipeline.init(device, lib, "tf_dsv41_head_cs_rescore", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.combpost.deinit();
        p.combpost_lora.deinit();
        p.combpost_prenorm.deinit();
        p.combpost_prenorm_lora.deinit();
        p.prenorm.deinit();
        p.postnorm.deinit();
        p.postnorm_lora.deinit();
        p.postnorm_xq.deinit();
        p.postnorm_xq_lora.deinit();
        p.mxfp4_head_r5.deinit();
        p.mxfp4_head_mma.deinit();
        p.q2_s64_head.deinit();
        p.bf16_head_rerank_top128.deinit();
        p.head_i8_screen.deinit();
        p.head_cs_rescore.deinit();
    }
};

/// P13 fused mHC post-residual LoRA B-projection binding (`ds41-gufo E106`).
pub const LoraAdd = struct {
    h: Ref,
    b: Ref,
    rank: u32,
    scale: f32,
    row_mask: u32,
};

const LoraArgs = extern struct {
    rank: u32,
    scale: f32,
    row_mask: u32,
    _pad: u32 = 0,
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

/// The routed experts' outputs [pair position][dim] (bf16), where, picks and weights; their fp32 sum goes to `sum`.
pub const Routed = struct { out: Ref, where: Ref, weights: Ref, ids: Ref, sum: Ref, topk: u32, per_group: u32 };

/// Kimi's combine of `r` plus the shared expert sh into b (bf16), then hc_post of b and res by post and comb into y.
pub fn combpost(p: *const Pipelines, e: mtl.ComputeEncoder, r: Routed, sh: Ref, b: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, rows: u32, dim: u32) void {
    e.setPipeline(p.combpost);
    bind(e, &.{ r.out, r.where, r.weights, r.ids, sh, b, res, post, comb, y });
    e.setValue([5]u32{ dim, rows, r.topk, r.per_group, 8 }, 10);
    e.setBuffer(r.sum.buf, r.sum.off, 11);
    e.dispatchThreads(mtl.Size.of(dim, rows, 1), mtl.Size.of(post_threads, 1, 1));
}

/// P13 fused `combpost` + `shared_w2` LoRA B-projection add (0-ULP exact, 1 launch + 1 barrier fewer per layer).
pub fn combpostLora(p: *const Pipelines, e: mtl.ComputeEncoder, r: Routed, sh: Ref, b: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, rows: u32, dim: u32, la: LoraAdd) void {
    e.setPipeline(p.combpost_lora);
    bind(e, &.{ r.out, r.where, r.weights, r.ids, sh, b, res, post, comb, y });
    e.setValue([5]u32{ dim, rows, r.topk, r.per_group, 8 }, 10);
    e.setBuffer(r.sum.buf, r.sum.off, 11);
    e.setBuffer(la.h.buf, la.h.off, 12);
    e.setBuffer(la.b.buf, la.b.off, 13);
    e.setValue(LoraArgs{ .rank = la.rank, .scale = la.scale, .row_mask = la.row_mask }, 14);
    e.dispatchThreads(mtl.Size.of(dim, rows, 1), mtl.Size.of(post_threads, 1, 1));
}

/// Kimi's combine of `r` plus the shared expert sh into b (bf16), then hc_post into y, fused with next layer's hc_pre + rmsnorm + act_quant.
pub fn combpostPrenorm(p: *const Pipelines, e: mtl.ComputeEncoder, r: Routed, sh: Ref, b: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32) void {
    e.setPipeline(p.combpost_prenorm);
    bind(e, &.{ r.out, r.where, r.weights, r.ids, sh, b, res, post, comb, y });
    e.setValue(extern struct { dim: u32, rows: u32, topk: u32, per_group: u32, groups: u32, eps: f32 }{ .dim = dim, .rows = rows, .topk = r.topk, .per_group = r.per_group, .groups = 8, .eps = eps }, 10);
    e.setBuffer(r.sum.buf, r.sum.off, 11);
    e.setBuffer(pre.buf, pre.off, 12);
    e.setBuffer(w.buf, w.off, 13);
    e.setBuffer(h.buf, h.off, 14);
    e.setBuffer(hn.buf, hn.off, 15);
    e.setBuffer(hq.buf, hq.off, 16);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(prenorm_threads, 1, 1));
}

/// P13 fused `combpostPrenorm` + `shared_w2` LoRA B-projection add (0-ULP exact, preserves cross-layer fusion under LoRA).
pub fn combpostPrenormLora(p: *const Pipelines, e: mtl.ComputeEncoder, r: Routed, sh: Ref, b: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32, la: LoraAdd) void {
    e.setPipeline(p.combpost_prenorm_lora);
    bind(e, &.{ r.out, r.where, r.weights, r.ids, sh, b, res, post, comb, y });
    e.setValue(extern struct { dim: u32, rows: u32, topk: u32, per_group: u32, groups: u32, eps: f32 }{ .dim = dim, .rows = rows, .topk = r.topk, .per_group = r.per_group, .groups = 8, .eps = eps }, 10);
    e.setBuffer(r.sum.buf, r.sum.off, 11);
    e.setBuffer(pre.buf, pre.off, 12);
    e.setBuffer(w.buf, w.off, 13);
    e.setBuffer(h.buf, h.off, 14);
    e.setBuffer(hn.buf, hn.off, 15);
    e.setBuffer(hq.buf, hq.off, 16);
    e.setBuffer(la.h.buf, la.h.off, 17);
    e.setBuffer(la.b.buf, la.b.off, 18);
    e.setValue(LoraArgs{ .rank = la.rank, .scale = la.scale, .row_mask = la.row_mask }, 19);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(prenorm_threads, 1, 1));
}

/// hc_pre of x [rows][4][dim] by pre [rows][4] into h, its RMS norm (fp32 weight w) into hn and act_quant into hq.
pub fn prenorm(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.prenorm);
    bind(e, &.{ x, pre, w, h, hn, hq, x, x, x, x, x, hq, hq });
    norm(e, rows, dim, eps);
}

/// hc_post's inputs: the branch [rows][dim] bf16, post [rows][4], comb [rows][4][4]; its streams go to x1.
pub const Post = struct { branch: Ref, post: Ref, comb: Ref, x1: Ref };

/// `prenorm` of hc_post(branch, x) (written to q.x1) instead of x: x is then the residual streams [rows][4][dim].
pub fn prenormPost(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, q: Post, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.postnorm);
    bind(e, &.{ x, pre, w, h, hn, hq, x, q.branch, q.post, q.comb, q.x1, hq, hq });
    norm(e, rows, dim, eps);
}

/// `prenormPost` additionally emitting MoE routed-expert E4M3 halves (`xh`) and block scales (`xs`) in the same launch.
pub fn prenormPostXq(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, q: Post, xh: Ref, xs: Ref, rows: u32, dim: u32, eps: f32) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.postnorm_xq);
    bind(e, &.{ x, pre, w, h, hn, hq, x, q.branch, q.post, q.comb, q.x1, xh, xs });
    norm(e, rows, dim, eps);
}

/// P13 fused `prenormPost` + `wo_b` LoRA B-projection add into `q.branch` before `hc_post` (`ds41-gufo E106`).
pub fn prenormPostLora(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, q: Post, rows: u32, dim: u32, eps: f32, la: LoraAdd) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.postnorm_lora);
    bind(e, &.{ x, pre, w, h, hn, hq, x, q.branch, q.post, q.comb, q.x1, hq, hq, la.h, la.b });
    e.setValue(LoraArgs{ .rank = la.rank, .scale = la.scale, .row_mask = la.row_mask }, 15);
    norm(e, rows, dim, eps);
}

/// P13 fused `prenormPostXq` + `wo_b` LoRA B-projection add (keeps `prenormPostXq` active under LoRA, 0 extra barriers!).
pub fn prenormPostXqLora(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, h: Ref, hn: Ref, hq: Ref, q: Post, xh: Ref, xs: Ref, rows: u32, dim: u32, eps: f32, la: LoraAdd) !void {
    if (dim % 32 != 0 or dim > max_dim or dim < 256) return error.BadNormShape;
    e.setPipeline(p.postnorm_xq_lora);
    bind(e, &.{ x, pre, w, h, hn, hq, x, q.branch, q.post, q.comb, q.x1, xh, xs, la.h, la.b });
    e.setValue(LoraArgs{ .rank = la.rank, .scale = la.scale, .row_mask = la.row_mask }, 15);
    norm(e, rows, dim, eps);
}

pub fn mxfp4Head(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, rows: u32, k: u32, n: u32) void {
    const groups = k / 32;
    const tiles = (groups + 31) / 32;
    const args = extern struct { K: u32, N: u32, R: u32, groups: u32 }{ .K = k, .N = n, .R = rows, .groups = groups };
    if (rows <= 5) {
        e.setPipeline(p.mxfp4_head_r5);
        bind(e, &.{ x, w, s, y });
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of((n + 1) / 2, 1, 1), mtl.Size.of(32 * tiles, 1, 1));
    } else {
        e.setPipeline(p.mxfp4_head_mma);
        bind(e, &.{ x, w, s, y });
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of((n + 31) / 32, 1, 1), mtl.Size.of(128, 1, 1));
    }
}

/// The rows one dispatch of `tf_dsv41_q2_s64_head` or `tf_dsv41_head_i8_screen` scores (their MAXR).
const screen_rows = 16;

/// A quantized head's score of every token for each of `rows` rows of x (bf16) into y, its kernel's rows at a time.
fn screenHead(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, x: Ref, codes: Ref, scales: Ref, y: Ref, rows: u32, k: u32, n: u32, group: u32, threads: u32) void {
    e.setPipeline(pipe);
    bind(e, &.{ x, codes, scales, y });
    var at: u32 = 0;
    while (at < rows) : (at += screen_rows) {
        e.setBuffer(x.buf, x.off + @as(usize, at) * k * 2, 0);
        e.setBuffer(y.buf, y.off + @as(usize, at) * n * 4, 3);
        e.setValue(extern struct { K: u32, N: u32, R: u32, groups: u32 }{ .K = k, .N = n, .R = @min(rows - at, screen_rows), .groups = k / group }, 4);
        e.dispatchGroups(mtl.Size.of((n + 1) / 2, 1, 1), mtl.Size.of(threads, 1, 1));
    }
    e.barrier();
}

/// Wave 1 P2: Q2_S64 draft screen (165 MiB codes + f16 scales) followed by exact BF16 top-128 target rerank.
pub fn q2S64HeadRerank(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w_q2: Ref, s_q2: Ref, target_bf16_head: Ref, y: Ref, rows: u32, k: u32, n: u32) void {
    screenHead(p.q2_s64_head, e, x, w_q2, s_q2, y, rows, k, n, 64, 128);
    e.setPipeline(p.bf16_head_rerank_top128);
    bind(e, &.{ x, target_bf16_head, y });
    e.setValue(extern struct { K: u32, N: u32, R: u32, groups: u32 }{ .K = k, .N = n, .R = rows, .groups = k / 64 }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Wave 1 P2: Certified zero-KLD target lm_head screening (INT8 shadow + Cauchy-Schwarz exact BF16 survivor rescore).
pub fn headI8ScreenRescore(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, q_i8: Ref, s_i8: Ref, c_bounds: Ref, w_bf16: Ref, y: Ref, rows: u32, k: u32, n: u32, top_k: u32, max_survivors: u32) void {
    const sgs: u32 = @min(@max((k / 32 + 31) / 32, 1), 5);
    screenHead(p.head_i8_screen, e, x, q_i8, s_i8, y, rows, k, n, 32, 32 * sgs);
    const args2 = extern struct { K: u32, N: u32, R: u32, top_k: u32, max_survivors: u32 }{ .K = k, .N = n, .R = rows, .top_k = top_k, .max_survivors = max_survivors };
    e.setPipeline(p.head_cs_rescore);
    bind(e, &.{ x, w_bf16, c_bounds, y });
    e.setValue(args2, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn norm(e: mtl.ComputeEncoder, rows: u32, dim: u32, eps: f32) void {
    e.setValue(extern struct { dim: u32, rows: u32, eps: f32 }{ .dim = dim, .rows = rows, .eps = eps }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(prenorm_threads, 1, 1));
}

test "P2 Metal shaders: fold & markov P2 pipelines compile cleanly and pass live GPU certified zero-KLD parity" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const host = @import("dsv41");
    const mkv = @import("markov.zig");
    const dev = mtl.Device.init() catch return;
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();

    // 1. Compile ALL P2 fold.metal + markov.metal pipelines through Apple's live Metal compiler!
    var fp = try Pipelines.load(dev);
    defer fp.deinit();
    var mp = try mkv.Pipelines.load(dev, 256);
    defer mp.deinit();

    // 2. Live Metal GPU parity test for Certified Zero-KLD lm_head INT8 screen + Cauchy-Schwarz exact BF16 rescore!
    const V: u32 = 256;
    const K: u32 = 128;
    const R: u32 = 2;
    const w_bf16 = try alloc.alloc(u16, V * K);
    defer alloc.free(w_bf16);
    const x_bf16 = try alloc.alloc(u16, R * K);
    defer alloc.free(x_bf16);
    var prng = std.Random.DefaultPrng.init(0xA991E_510C);
    const rnd = prng.random();
    const sl = host.p2_head_markov.shortlist;
    for (w_bf16) |*b| b.* = sl.f32ToBf16Rne(rnd.floatNorm(f32) * 0.3);
    // Align row 0 with vocab 17 and row 1 with vocab 211 (clear winners)
    for (0..K) |j| {
        x_bf16[0 * K + j] = sl.f32ToBf16Rne(sl.bf16ToF32(w_bf16[17 * K + j]) * 2.0 + rnd.floatNorm(f32) * 0.1);
        x_bf16[1 * K + j] = sl.f32ToBf16Rne(sl.bf16ToF32(w_bf16[211 * K + j]) * 2.0 + rnd.floatNorm(f32) * 0.1);
    }

    var shadow = try sl.I8ShadowHead.buildFromBf16(alloc, w_bf16, V, K);
    defer shadow.deinit(alloc);

    const bx = try dev.buffer(x_bf16.len * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    const bw = try dev.buffer(w_bf16.len * 2, mtl.ResourceOptions.shared);
    defer bw.deinit();
    const bq = try dev.buffer(shadow.q_codes.len, mtl.ResourceOptions.shared);
    defer bq.deinit();
    const bs = try dev.buffer(shadow.scales.len * 4, mtl.ResourceOptions.shared);
    defer bs.deinit();
    const bc = try dev.buffer(shadow.c_bounds.len * 4, mtl.ResourceOptions.shared);
    defer bc.deinit();
    const by = try dev.buffer(R * V * 4, mtl.ResourceOptions.shared);
    defer by.deinit();

    @memcpy(bx.contents()[0 .. x_bf16.len * 2], std.mem.sliceAsBytes(x_bf16));
    @memcpy(bw.contents()[0 .. w_bf16.len * 2], std.mem.sliceAsBytes(w_bf16));
    @memcpy(bq.contents()[0..shadow.q_codes.len], std.mem.sliceAsBytes(shadow.q_codes));
    @memcpy(bs.contents()[0 .. shadow.scales.len * 4], std.mem.sliceAsBytes(shadow.scales));
    @memcpy(bc.contents()[0 .. shadow.c_bounds.len * 4], std.mem.sliceAsBytes(shadow.c_bounds));

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    headI8ScreenRescore(&fp, enc, .{ .buf = bx }, .{ .buf = bq }, .{ .buf = bs }, .{ .buf = bc }, .{ .buf = bw }, .{ .buf = by }, R, K, V, 8, 1024);
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);

    const gpu_y: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, by.contents()[0 .. R * V * 4]));
    for (0..R) |r| {
        const ref = try sl.evalFullBf16TopKRef(w_bf16, x_bf16[r * K ..][0..K], V, 8, null);
        // Verify top-8 tokens on Metal GPU match exact BF16 reference bit-for-bit!
        for (0..8) |i| {
            const tok = ref.items[i].token_id;
            const gpu_logit = gpu_y[r * V + tok];
            try std.testing.expectEqual(@as(u32, @bitCast(ref.items[i].logit)), @as(u32, @bitCast(gpu_logit)));
        }
    }

    // 3. Live Metal GPU test for Q2_S64 draft screen + exact BF16 top-128 target rerank!
    var q2 = try host.p2_head_markov.Q2S64Table.buildFromBf16(alloc, w_bf16, V, K);
    defer q2.deinit(alloc);
    const bq2 = try dev.buffer(q2.codes.len, mtl.ResourceOptions.shared);
    defer bq2.deinit();
    const bq2s = try dev.buffer(q2.scales.len * 2, mtl.ResourceOptions.shared);
    defer bq2s.deinit();
    @memcpy(bq2.contents()[0..q2.codes.len], q2.codes);
    @memcpy(bq2s.contents()[0 .. q2.scales.len * 2], std.mem.sliceAsBytes(q2.scales));

    const cb2 = queue.commandBuffer();
    const enc2 = cb2.compute(.serial);
    q2S64HeadRerank(&fp, enc2, .{ .buf = bx }, .{ .buf = bq2 }, .{ .buf = bq2s }, .{ .buf = bw }, .{ .buf = by }, R, K, V);
    enc2.end();
    cb2.commit();
    cb2.wait();
    try std.testing.expect(cb2.failure() == null);

    const gpu_q2: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, by.contents()[0 .. R * V * 4]));
    for (0..R) |r| {
        const ref = try sl.evalFullBf16TopKRef(w_bf16, x_bf16[r * K ..][0..K], V, 1, null);
        const top_tok = ref.items[0].token_id;
        // Top-1 reranked logit MUST match exact BF16 target head bit-for-bit!
        try std.testing.expectEqual(@as(u32, @bitCast(ref.items[0].logit)), @as(u32, @bitCast(gpu_q2[r * V + top_tok])));
    }
}

test "P2 Metal shaders: the INT8 and 2-bit head screens rank every row of a window, whatever the last one left" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const p2 = @import("dsv41").p2_head_markov;
    const sl = p2.shortlist;
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();
    var fp = try Pipelines.load(dev);
    defer fp.deinit();
    const V = 256;
    const K = 128;
    const most = 64;
    var prng = std.Random.DefaultPrng.init(0x5C_4EE7);
    const rnd = prng.random();
    const w = try a.alloc(u16, V * K);
    defer a.free(w);
    for (w) |*b| b.* = sl.f32ToBf16Rne(rnd.floatNorm(f32) * 0.3);
    var i8s = try sl.I8ShadowHead.buildFromBf16(a, w, V, K);
    defer i8s.deinit(a);
    var q2 = try p2.Q2S64Table.buildFromBf16(a, w, V, K);
    defer q2.deinit(a);
    const held = [_][]const u8{ std.mem.sliceAsBytes(w), std.mem.sliceAsBytes(i8s.q_codes), std.mem.sliceAsBytes(i8s.scales), std.mem.sliceAsBytes(i8s.c_bounds), std.mem.sliceAsBytes(q2.codes), std.mem.sliceAsBytes(q2.scales) };
    var r: [held.len]Ref = undefined;
    for (held, &r) |bytes, *to| {
        to.* = .{ .buf = try dev.buffer(bytes.len, mtl.ResourceOptions.shared) };
        @memcpy(to.buf.contents()[0..bytes.len], bytes);
    }
    defer for (r) |x| x.buf.deinit();
    const bx = try dev.buffer(most * K * 2, mtl.ResourceOptions.shared);
    defer bx.deinit();
    const by = try dev.buffer(most * V * 4, mtl.ResourceOptions.shared);
    defer by.deinit();
    @memset(by.contents()[0 .. most * V * 4], 0);
    const xs: []u16 = @alignCast(std.mem.bytesAsSlice(u16, bx.contents()[0 .. most * K * 2]));
    const ys: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, by.contents()[0 .. most * V * 4]));
    var wrong: [2]usize = @splat(0);
    for ([_]u32{ most, 16, 17, 40, most }) |rows| for (&wrong, 0..) |*bad, two_bit| {
        for (0..rows) |at| {
            const near = rnd.uintLessThan(usize, V); // the row's best token, by a wide margin
            for (xs[at * K ..][0..K], w[near * K ..][0..K]) |*x, b| x.* = sl.f32ToBf16Rne(sl.bf16ToF32(b) * 2.0 + rnd.floatNorm(f32) * 0.1);
        }
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        if (two_bit == 1) q2S64HeadRerank(&fp, e, .{ .buf = bx }, r[4], r[5], r[0], .{ .buf = by }, rows, K, V) else headI8ScreenRescore(&fp, e, .{ .buf = bx }, r[1], r[2], r[3], r[0], .{ .buf = by }, rows, K, V, 1, 1024);
        e.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
        for (0..rows) |at| {
            const best = (try sl.evalFullBf16TopKRef(w, xs[at * K ..][0..K], V, 1, null)).items[0];
            const row = ys[at * V ..][0..V];
            bad.* += @intFromBool(std.mem.findMax(f32, row) != best.token_id or row[best.token_id] != best.logit);
        }
    };
    try std.testing.expectEqual([2]usize{ 0, 0 }, wrong);
}
