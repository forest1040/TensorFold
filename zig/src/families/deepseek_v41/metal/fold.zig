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
    combpost_prenorm: mtl.Pipeline,
    prenorm: mtl.Pipeline,
    postnorm: mtl.Pipeline,
    postnorm_xq: mtl.Pipeline,
    mxfp4_head_r5: mtl.Pipeline,
    mxfp4_head_mma: mtl.Pipeline,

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
        p.combpost_prenorm = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_combpost_prenorm", false);
        errdefer p.combpost_prenorm.deinit();
        p.prenorm = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_prenorm", false);
        errdefer p.prenorm.deinit();
        p.postnorm = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm", false);
        errdefer p.postnorm.deinit();
        p.postnorm_xq = try mtl.Pipeline.init(device, lib, "tf_dsv41_o_postnorm_xq", false);
        errdefer p.postnorm_xq.deinit();
        p.mxfp4_head_r5 = try mtl.Pipeline.init(device, lib, "tf_dsv41_mxfp4_head_r5", false);
        errdefer p.mxfp4_head_r5.deinit();
        p.mxfp4_head_mma = try mtl.Pipeline.init(device, lib, "tf_dsv41_mxfp4_head_mma", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.combpost.deinit();
        p.combpost_prenorm.deinit();
        p.prenorm.deinit();
        p.postnorm.deinit();
        p.postnorm_xq.deinit();
        p.mxfp4_head_r5.deinit();
        p.mxfp4_head_mma.deinit();
    }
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

fn norm(e: mtl.ComputeEncoder, rows: u32, dim: u32, eps: f32) void {
    e.setValue(extern struct { dim: u32, rows: u32, eps: f32 }{ .dim = dim, .rows = rows, .eps = eps }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(prenorm_threads, 1, 1));
}
