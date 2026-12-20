//! Replays the other kernels' extension calls: attention, top-k, mHC, router, prefill dense GEMM and L2 prefetch.

const ops = @import("kernels_ops.zig");
const attn_pf = @import("kernels_attn_pf.zig");
const replay = @import("kernels_replay.zig");

const Call = replay.Call;
const Tensor = replay.Tensor;
const Arg = replay.Arg;
const Kw = replay.Kw;
const numel = replay.numel;
const dim = replay.dim;
const is = replay.is;

/// The bindings' `tp<T>(t)`: an empty tensor is nullptr.
fn tp(t: Tensor) u64 {
    return if (numel(t) == 0) 0 else t.ptr;
}

fn stride0(t: Tensor) i64 {
    return if (numel(t) == 0 or t.stride.len == 0) 0 else t.stride[0];
}

// tf_dsv41_attn_cuda_v1 (csa2/attn_cuda.cpp): attn and topk as dsv41_attn_run_cuda / dsv41_topk_run_cuda fill Args
pub fn attnExt(o: ops.Ops, func: []const u8, args: []const Arg, kwargs: []const Kw) !bool {
    if (is(func, "attn")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "q", "cv", "csc", "tok", "cnt", "sv", "ssc", "lo", "hi", "pos", "sl", "pt", "sink", "cs", "po", "pm", "pl", "out", "ticket", "ring", "psh", "pts", "kw", "split", "qrope" } };
        const q = try c.tensor(0);
        const cv = try c.tensor(1);
        const csc = try c.tensor(2);
        const tok = try c.tensor(3);
        const sv = try c.tensor(5);
        const ssc = try c.tensor(6);
        const hi = try c.tensor(8);
        const sl = try c.tensor(10);
        const cs = try c.tensor(13);
        const a: ops.attn.Args = .{
            .q = tp(q),
            .has_comp = @intFromBool(numel(cv) != 0),
            .cv = tp(cv),
            .csc = tp(csc),
            .cvs = stride0(cv),
            .css = stride0(csc),
            .tok = tp(tok),
            .ts = stride0(tok),
            .cnt = tp(try c.tensor(4)),
            .sv = tp(sv),
            .ssc = tp(ssc),
            .svs = sv.stride[0],
            .sss = ssc.stride[0],
            .lo = tp(try c.tensor(7)),
            .hi = tp(hi),
            .pos = (try c.tensor(9)).ptr,
            .sl = tp(sl),
            .pt = tp(try c.tensor(11)),
            .pts = try c.int(21),
            .psh = @intCast(try c.int(20)),
            .sink = tp(try c.tensor(12)),
            .cs = tp(cs),
            .csst = cs.stride[0],
            .po = tp(try c.tensor(14)),
            .pm = tp(try c.tensor(15)),
            .pl = tp(try c.tensor(16)),
            .out = tp(try c.tensor(17)),
            .ticket = tp(try c.tensor(18)),
            .R = @intCast(try dim(q, 0)),
            .H = @intCast(try dim(q, 1)),
            .ring = @intCast(try c.int(19)),
        };
        const split: u32 = if (try c.opt(23)) |v| switch (v) {
            .int => |x| @intCast(x),
            else => return error.WrongArgument,
        } else 0; // captures before R1 have no split: today's launch
        var b = a;
        const qrope: i64 = if (try c.opt(24)) |v| switch (v) {
            .int => |n| n,
            else => return error.WrongArgument,
        } else 0;
        b.qrope = @intFromBool(qrope != 0 and split > 0);
        try o.attention(b, try c.u(22), numel(sl) > 0, numel(hi) > 0, split);
        return true;
    }
    if (is(func, "topk")) return topkCall(o, args, kwargs, false);
    return false;
}

/// tf_dsv41_attn_cuda_v1.pf (attn_pf.cuh, TF_DSV41_ATTN_PF_CUDA): fused native CUDA CSA2/SWA prefill attention.
pub fn attnPfExt(o: ops.Ops, set: ?attn_pf.Set, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "q", "cv", "csc", "tok", "cnt", "sv", "ssc", "lo", "pos", "pt", "sink", "cs", "out", "ring", "psh", "hg", "or_rows" } };
    const q = try c.tensor(0);
    if (q.dtype != .bf16 or try dim(q, 2) != attn_pf.D) return error.WrongArgument;
    const out = try c.tensor(12);
    if (out.dtype != .bf16) return error.WrongArgument;
    const cv_opt = try c.opt(1);
    const has_comp = if (cv_opt) |v| switch (v) {
        .tensor => |t| numel(t) != 0,
        else => return error.WrongArgument,
    } else false;
    const sv = try c.tensor(5);
    const ssc = try c.tensor(6);
    const cs = try c.tensor(11);
    var a: attn_pf.Args = .{
        .q = tp(q),
        .sv = tp(sv),
        .ssc = tp(ssc),
        .svs = stride0(sv),
        .sss = stride0(ssc),
        .lo = try c.ptr(7),
        .pos = try c.ptr(8),
        .pt = try c.ptrOrNull(9),
        .sink = try c.ptr(10),
        .cs = tp(cs),
        .csst = stride0(cs),
        .out = tp(out),
        .R = @intCast(try dim(q, 0)),
        .H = @intCast(try dim(q, 1)),
        .ring = @intCast(try c.int(13)),
        .psh = @intCast(try c.int(14)),
        .hg = @intCast(try c.int(15)),
        .or_rows = @intCast(try c.int(16)),
    };
    if (has_comp) {
        const cv = cv_opt.?.tensor;
        const csc = try c.tensor(2);
        const tok = try c.tensor(3);
        const cnt = try c.tensor(4);
        a.cv = tp(cv);
        a.csc = tp(csc);
        a.cvs = stride0(cv);
        a.css = stride0(csc);
        a.tok = tp(tok);
        a.ts = stride0(tok);
        a.cnt = tp(cnt);
    }
    try attn_pf.launch(o, set, a, has_comp);
    return true;
}

/// tf_dsv41_attn_cuda_v1.stream_topk (attn_pf_stream.cuh): native CUDA RB=4 streaming top-k indexer.
pub fn streamTopkExt(o: ops.Ops, set: ?attn_pf.Set, args: []const Arg, kwargs: []const Kw) !bool {
    const s = set orelse return error.AttnPfNotLoaded;
    const st = attn_pf.stream;
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "qi", "w", "ik", "pos", "pt", "buf", "psh", "split_keys", "ratio" } };
    const qi = try c.tensor(0);
    const w = try c.tensor(1);
    const ik = try c.tensor(2);
    const pos = try c.tensor(3);
    const buf = try c.tensor(5);
    const R = try dim(qi, 0);
    if (qi.dtype != .bf16 or try dim(qi, 1) != st.H or try dim(qi, 2) != st.D or qi.stride.len != 3 or qi.stride[0] != st.H * st.D or qi.stride[1] != st.D or qi.stride[2] != 1) return error.WrongArgument;
    if (w.dtype != .f32 or try dim(w, 0) != R or try dim(w, 1) != st.H or w.stride.len != 2 or w.stride[1] != 1) return error.WrongArgument;
    if (ik.dtype != .u8 or ik.stride.len < 2 or ik.stride[0] != st.IKB or ik.stride[1] != 1 or pos.dtype != .i32 or buf.dtype != .i64 or try dim(buf, 0) != R or try dim(buf, 2) != st.CAP) return error.WrongArgument;
    try st.launch(o, s.stream, .{ .qi = tp(qi), .w = tp(w), .ik = tp(ik), .pos = tp(pos), .pt = try c.ptrOrNull(4), .buf = tp(buf), .w_stride = w.stride[0], .R = @intCast(R), .nsplit = @intCast(try dim(buf, 1)), .psh = @intCast(try c.int(6)), .split_keys = @intCast(try c.int(7)), .ratio = @intCast(try c.int(8)) });
    return true;
}

/// tf_dsv41_attn_cuda_v1.topk, or with `bounded` tf_dsv41_topk_b_v1.topk (TF_DSV41_INDEX_BOUND, same arguments)
pub fn topkCall(o: ops.Ops, args: []const Arg, kwargs: []const Kw, bounded: bool) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "s0", "c0", "o0", "n0", "nk0", "k0", "m0", "e0", "s1", "c1", "o1", "n1", "nk1", "k1", "m1", "e1", "jobs", "pos", "ratio", "bs", "R", "CL" } };
    const jobs = try c.usz(16);
    const pos = try c.tensor(17);
    var a: ops.topk.Args = .{ .job = undefined, .pos = pos.ptr, .pos64 = @intFromBool(pos.dtype == .i64), .ratio = @intCast(try c.int(18)), .bs = @intCast(try c.int(19)) };
    a.job[0] = try topkJob(c, 0);
    a.job[1] = if (jobs > 1) try topkJob(c, 8) else a.job[0];
    const e0 = try c.usz(7);
    const ept = if (jobs > 1) @max(e0, try c.usz(15)) else e0;
    try o.topK(a, jobs, try c.usz(20), try c.usz(21), ept, if (bounded) .bound else .served);
    return true;
}

fn topkJob(c: Call, at: usize) !ops.topk.Job {
    const sc = try c.tensor(at);
    const cand = try c.tensor(at + 1);
    const out = try c.tensor(at + 2);
    return .{ .s = sc.ptr, .ss = sc.stride[0], .cand = tp(cand), .cs = stride0(cand), .out = out.ptr, .os = out.stride[0], .cnt = tp(try c.tensor(at + 3)), .nk = @intCast(try c.int(at + 4)), .k = @intCast(try c.int(at + 5)), .mode = @intCast(try c.int(at + 6)), .ept = @intCast(try c.int(at + 7)) };
}

// tf_dsv41_mhc_cuda_v1.run (mhc_cuda.cpp / dsv41_mhc_run_cuda)
pub fn mhcRun(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "xout", "g", "post", "comb", "pre", "fn", "base", "scale", "part", "c", "tap", "nw", "out", "opre", "opost", "ocomb", "cnt", "R", "mode", "eps", "hc_eps", "post_alpha", "iters", "spin", "defer" } };
    const x = try c.tensor(0);
    const g = try c.tensor(2);
    const f = try c.tensor(6);
    const tap = try c.tensor(11);
    const nw = try c.tensor(12);
    const a: ops.mhc.Args = .{
        .x = tp(x),
        .xs = x.stride[0],
        .xout = tp(try c.tensor(1)),
        .g = tp(g),
        .gr = stride0(g),
        .world = if (numel(g) != 0) @intCast(try dim(g, 0)) else 1,
        .gbf16 = @intFromBool(g.dtype == .bf16),
        .post = tp(try c.tensor(3)),
        .comb = tp(try c.tensor(4)),
        .pre = tp(try c.tensor(5)),
        .@"fn" = tp(f),
        .base = tp(try c.tensor(7)),
        .scale = tp(try c.tensor(8)),
        .part = tp(try c.tensor(9)),
        .c = tp(try c.tensor(10)),
        .tap = tp(tap),
        .ts = stride0(tap),
        .nw = nw.ptr,
        .nwbf16 = @intFromBool(nw.dtype == .bf16),
        .out = tp(try c.tensor(13)),
        .opre = tp(try c.tensor(14)),
        .opost = tp(try c.tensor(15)),
        .ocomb = tp(try c.tensor(16)),
        .cnt = tp(try c.tensor(17)),
        .R = @intCast(try c.int(18)),
        .eps = @floatCast(try c.float(20)),
        .hc_eps = @floatCast(try c.float(21)),
        .post_alpha = @floatCast(try c.float(22)),
        .iters = @intCast(try c.int(23)),
    };
    // R1: spin < 0 (or no spin: a capture before R1) is today's finish; defer only with the tail
    var b = a;
    b.spin = if (try c.opt(24)) |v| switch (v) {
        .int => |n| n,
        else => return error.WrongArgument,
    } else -1;
    b.@"defer" = @intFromBool(b.spin >= 0 and (if (try c.opt(25)) |v| switch (v) {
        .int => |n| n != 0,
        .boolean => |t| t,
        else => return error.WrongArgument,
    } else false));
    try o.mhcBoundary(b, try c.u(19), numel(f) != 0 and f.dtype == .f32);
    return true;
}

// tf_dsv41_mhc_cuda_v1.coef (R1: dsv41_mhc_coef_cuda): a deferred boundary's coefficients
pub fn mhcCoef(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "part", "base", "scale", "opre", "opost", "ocomb", "R", "eps", "hc_eps", "post_alpha", "iters" } };
    const a: ops.mhc.Args = .{
        .part = try c.ptr(0),
        .base = try c.ptr(1),
        .scale = try c.ptr(2),
        .opre = try c.ptr(3),
        .opost = try c.ptr(4),
        .ocomb = try c.ptr(5),
        .R = @intCast(try c.int(6)),
        .eps = @floatCast(try c.float(7)),
        .hc_eps = @floatCast(try c.float(8)),
        .post_alpha = @floatCast(try c.float(9)),
        .iters = @intCast(try c.int(10)),
    };
    try o.mhcCoef(a);
    return true;
}

// tf_dsv41_mhc_cuda_v1.proj_coef (0059): fused deferred mHC projection (kinds 0..24) + coef_item
pub fn mhcProjCoef(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "xout", "fn", "base", "scale", "part", "opre", "opost", "ocomb", "cnt", "R", "eps", "hc_eps", "post_alpha", "iters", "spin" } };
    const x = try c.tensor(0);
    const a: ops.mhc.Args = .{
        .x = tp(x),
        .xs = x.stride[0],
        .@"fn" = try c.ptr(1),
        .base = try c.ptr(2),
        .scale = try c.ptr(3),
        .part = try c.ptr(4),
        .opre = try c.ptr(5),
        .opost = try c.ptr(6),
        .ocomb = try c.ptr(7),
        .cnt = try c.ptr(8),
        .R = @intCast(try c.int(9)),
        .eps = @floatCast(try c.float(10)),
        .hc_eps = @floatCast(try c.float(11)),
        .post_alpha = @floatCast(try c.float(12)),
        .iters = @intCast(try c.int(13)),
        .spin = try c.int(14),
    };
    try o.mhcProjCoef(a);
    return true;
}

// tf_dsv41_mhc_pf_v1.run (mhc_pf.cpp / dsv41_mhc_pf_run_cuda)
pub fn mhcPfRun(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "xout", "g", "post", "comb", "pre", "fn", "part", "c", "tap", "R", "mode" } };
    const x = try c.tensor(0);
    const g = try c.tensor(2);
    const f = try c.tensor(6);
    const tap = try c.tensor(9);
    const a: ops.mhc_pf.Args = .{
        .x = tp(x),
        .xs = x.stride[0],
        .xout = tp(try c.tensor(1)),
        .g = tp(g),
        .gr = stride0(g),
        .world = if (numel(g) != 0) @intCast(try dim(g, 0)) else 1,
        .gbf16 = @intFromBool(g.dtype == .bf16),
        .post = tp(try c.tensor(3)),
        .comb = tp(try c.tensor(4)),
        .pre = tp(try c.tensor(5)),
        .@"fn" = f.ptr,
        .part = tp(try c.tensor(7)),
        .c = tp(try c.tensor(8)),
        .tap = tp(tap),
        .ts = stride0(tap),
        .R = @intCast(try c.int(10)),
    };
    try o.mhcSite(a, try c.u(11), f.dtype == .f32, numel(tap) > 0);
    return true;
}

pub fn mhcPfFused(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const mf = @import("kernels_mhc_pf.zig");
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "xout", "g", "g1", "post", "comb", "pre", "fn", "base", "scale", "nw", "out", "opre", "opost", "ocomb", "tap", "R", "mode", "eps", "hc_eps", "post_alpha", "iters" } };
    const x = try c.tensor(0);
    const g = try c.tensor(2);
    const g1 = try c.tensor(3);
    const f = try c.tensor(7);
    const nw = try c.tensor(10);
    const out = try c.tensor(11);
    const tap = try c.tensor(15);
    const mode = try c.u(17);
    if (f.dtype != .bf16 or (nw.dtype != .f32 and nw.dtype != .bf16)) return error.Unsupported;
    const has_g1 = numel(g1) != 0;
    if (mode == 0 and numel(g) == 0) return error.WrongArgument;
    if (has_g1 and g1.dtype != g.dtype) return error.WrongArgument;
    const a: mf.FusedArgs = .{
        .x = tp(x),
        .xs = x.stride[0],
        .xout = tp(try c.tensor(1)),
        .g = tp(g),
        .gr = stride0(g),
        .g1 = if (has_g1) tp(g1) else 0,
        .post = tp(try c.tensor(4)),
        .comb = tp(try c.tensor(5)),
        .pre = tp(try c.tensor(6)),
        .@"fn" = f.ptr,
        .base = tp(try c.tensor(8)),
        .scale = tp(try c.tensor(9)),
        .nw = tp(nw),
        .out = tp(out),
        .os = out.stride[0],
        .opre = tp(try c.tensor(12)),
        .opost = tp(try c.tensor(13)),
        .ocomb = tp(try c.tensor(14)),
        .tap = tp(tap),
        .ts = stride0(tap),
        .R = @intCast(try c.int(16)),
        .world = if (has_g1) 2 else if (numel(g) != 0) @intCast(try dim(g, 0)) else 1,
        .gbf16 = @intFromBool(g.dtype == .bf16),
        .nwbf16 = @intFromBool(nw.dtype == .bf16),
        .eps = @floatCast(try c.float(18)),
        .hc_eps = @floatCast(try c.float(19)),
        .post_alpha = @floatCast(try c.float(20)),
        .iters = @intCast(try c.int(21)),
    };
    try mf.siteFinish(o, a, mode, numel(tap) > 0);
    return true;
}

pub fn mhcPfPost(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const mf = @import("kernels_mhc_pf.zig");
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "xout", "g", "g1", "post", "comb", "R" } };
    const x = try c.tensor(0);
    const g = try c.tensor(2);
    const g1 = try c.tensor(3);
    const has_g1 = numel(g1) != 0;
    if (numel(g) == 0 or (has_g1 and g1.dtype != g.dtype)) return error.WrongArgument;
    const a: mf.PostArgs = .{
        .x = tp(x),
        .xs = x.stride[0],
        .xout = tp(try c.tensor(1)),
        .g = tp(g),
        .gr = stride0(g),
        .g1 = if (has_g1) tp(g1) else 0,
        .post = tp(try c.tensor(4)),
        .comb = tp(try c.tensor(5)),
        .R = @intCast(try c.int(6)),
        .world = if (has_g1) 2 else if (numel(g) != 0) @intCast(try dim(g, 0)) else 1,
        .gbf16 = @intFromBool(g.dtype == .bf16),
    };
    try mf.postOnly(o, a);
    return true;
}

/// route's `prune` (R1c): a list of 7 floats, absent or empty = off.
fn pruneArg(c: Call, i: usize) !ops.rg.Prune {
    const l = (try c.opt(i)) orelse return .{};
    const items = switch (l) {
        .list => |x| x,
        else => return error.WrongArgument,
    };
    var v: [7]f64 = undefined;
    if (items.len != 0 and items.len != 7) return error.WrongArgument;
    for (items, 0..) |it, j| v[j] = switch (it) {
        .float => |f| f,
        .int => |n| @floatFromInt(n),
        else => return error.WrongArgument,
    };
    return ops.rg.pruneOf(v[0..items.len]);
}

// tf_dsv41_router_gemv_v2.route (router_gemv.cpp / dsv41_rg_route_cuda)
pub fn route(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "X", "W", "B", "pick", "wts", "LG", "cnt", "K", "slots", "scale", "rt", "nw", "ew", "select", "kit", "gid", "gcnt", "gmem", "GE", "group", "prune", "eps" } };
    const x = try c.tensor(0);
    const w = try c.tensor(1);
    const lg = try c.tensor(5);
    const cnt = try c.tensor(6);
    const group = try c.boolean(19, false);
    const gmem = try c.tensor(17);
    if (try dim(x, 1) != ops.rg.D or try dim(w, 1) != ops.rg.D) return error.WrongArgument;
    const a: ops.rg.Args = .{
        .x = x.ptr,
        .xs = x.stride[0],
        .w = w.ptr,
        .bias = try c.ptr(2),
        .pick = try c.ptr(3),
        .wts = try c.ptr(4),
        .lg = lg.ptr,
        .cnt = cnt.ptr,
        .R = @intCast(try dim(x, 0)),
        .E = @intCast(try dim(w, 0)),
        .K = @intCast(try c.int(7)),
        .slots = @intCast(try c.int(8)),
        .select = @intFromBool(try c.boolean(13, false)),
        .scale = @floatCast(try c.float(9)),
        .kit = @intFromBool(try c.boolean(14, false)),
        .group = @intFromBool(group),
        .gid = if (group) try c.ptr(15) else 0,
        .gcnt = if (group) try c.ptr(16) else 0,
        .gmem = if (group) gmem.ptr else 0,
        .GE = @intCast(try c.int(18)),
        .maxm = if (group) @intCast(try dim(gmem, 1)) else 0,
        .prune = try pruneArg(c, 20),
        .eps = if (try c.opt(21)) |_| @floatCast(try c.float(21)) else 0,
    };
    try o.route(a, try c.u(10), try c.u(11), try c.u(12), @intCast(numel(lg)), @intCast(numel(cnt)));
    return true;
}

// tf_dsv41_router_gemv_v2.ix_wp (TF_DSV41_RG_TC): L.ix_w [R, IH] = bf16(x . ix_wp^T) on router_tc.cuh
pub fn ixWp(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "X", "W", "OUT" } };
    const x = try c.tensor(0);
    const w = try c.tensor(1);
    const out = try c.tensor(2);
    const R = try dim(x, 0);
    const N = try dim(w, 0);
    if (try dim(x, 1) != ops.rg.D or try dim(w, 1) != ops.rg.D or try dim(out, 0) != R or try dim(out, 1) != N) return error.WrongArgument;
    if (out.stride[0] != N or w.stride[0] != ops.rg.D) return error.WrongArgument;
    try o.ixWp(.{ .x = x.ptr, .xs = x.stride[0], .w = w.ptr, .out = out.ptr, .R = @intCast(R), .N = @intCast(N) });
    return true;
}

// tf_dsv41_pfdense_v1 (pfdense.cpp)
pub fn pfdenseExt(o: ops.Ops, func: []const u8, args: []const Arg, kwargs: []const Kw) !bool {
    if (is(func, "gemm")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "xh", "T", "stride_k", "stride_nb", "svh", "bias", "out", "K2", "lanes", "cfg", "group" } };
        const xh = try c.tensor(0);
        const T = try c.tensor(1);
        const out = try c.tensor(6);
        const ot: ops.pfd.OutType = switch (out.dtype) {
            .f32 => .f32,
            .bf16 => .bf16,
            .f16 => .f16,
            else => return error.WrongArgument,
        };
        const a: ops.pfd.Args = .{ .xh = xh.ptr, .T = T.ptr, .stride_k = try c.int(2), .stride_nb = try c.int(3), .svh = try c.ptr(4), .bias = try c.ptrOrNull(5), .out = out.ptr, .o_stride = out.stride[0], .M = @intCast(try dim(xh, 0)), .K = @intCast(try dim(xh, 1)), .N = @intCast(try dim(out, 1)), .group = @intCast(try c.int(10)), .out_type = @backingInt(ot) };
        try o.pfdGemm(a, try c.u(7), try c.boolean(8, false), try c.usz(9), @intCast(numel(T)));
        return true;
    }
    if (is(func, "dequant")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "T", "W", "stride_k", "stride_nb", "K2", "lanes" } };
        const w = try c.tensor(1);
        try o.pfdDequant(try c.ptr(0), try c.int(2), try c.int(3), w.ptr, try dim(w, 0), try dim(w, 1), try c.u(4), try c.boolean(5, false));
        return true;
    }
    return false;
}

// tf_dsv41_l2pace_v1.paced / tf_dsv41_l2pf_v1.segments: L2 prefetch only (no outputs; replayed for timing parity)
pub fn paced(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "table", "ctas", "chunk", "ns_per_piece", "delay_ns" } };
    const t = try c.tensor(0);
    const n = try dim(t, 0);
    if (n == 0) return true;
    try o.l2Paced(t.ptr, n, try c.usz(1), try c.u(2), @intCast(try c.int(3)), @intCast(try c.int(4)));
    return true;
}

pub fn segments(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "table", "grid", "threads", "chunk", "bulk" } };
    const t = try c.tensor(0);
    const n = try dim(t, 0);
    if (n == 0) return true;
    try o.l2Segments(t.ptr, n, try c.usz(1), try c.usz(2), try c.u(3), try c.boolean(4, false));
    return true;
}

/// tf_dsv41_glue_v1.engram_fuse_dec: native CUDA Engram _fuse_dec epilogue.
pub fn engramFuseDec(o: ops.Ops, args: []const Arg, kwargs: []const Kw) !bool {
    const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "x", "x_stride", "kv", "kv_stride", "qk", "keep", "gate", "eps", "clamp", "sqrt_d", "D", "has_keep", "has_gate" } };
    const x = try c.tensor(0);
    const kv = try c.tensor(2);
    const qk = try c.tensor(4);
    if (x.dtype != .bf16 or kv.dtype != .bf16 or qk.dtype != .f32) return error.WrongArgument;
    const has_keep = try c.boolean(11, false);
    const has_gate = try c.boolean(12, false);
    if (has_keep and (try c.tensor(5)).dtype != .f32) return error.WrongArgument;
    if (has_gate and (try c.tensor(6)).dtype != .f32) return error.WrongArgument;
    try @import("kernels_glue_ops.zig").engramFuseDec(
        o,
        x.ptr,
        try c.int(1),
        kv.ptr,
        try c.int(3),
        qk.ptr,
        if (has_keep) try c.ptr(5) else 0,
        if (has_gate) try c.ptr(6) else 0,
        try dim(x, 0),
        try c.usz(10),
        @floatCast(try c.float(7)),
        @floatCast(try c.float(8)),
        @floatCast(try c.float(9)),
        has_keep,
        has_gate,
    );
    return true;
}

// tf_dsv41_csa2_tc_v1: Wave 2 P1 2D TC throwaway-logit indexer + 8-query BlockUnion shared-KV sparse prefill.
pub fn csa2TcExt(o: ops.Ops, func: []const u8, args: []const Arg, kwargs: []const Kw) !bool {
    if (is(func, "index_tc")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "qi", "w", "ik", "pt", "pos", "ring", "sel", "cnt", "rows", "nk", "ratio", "psh", "nsplits", "w_scale" } };
        const pos = try c.tensor(4);
        const a: ops.csa2_tc.IndexArgs = .{
            .qi = try c.ptr(0),
            .w = try c.ptr(1),
            .ik = try c.ptr(2),
            .pt = try c.ptrOrNull(3),
            .pos = pos.ptr,
            .ring = try c.ptr(5),
            .sel = try c.ptr(6),
            .cnt = try c.ptrOrNull(7),
            .rows = @intCast(try c.int(8)),
            .nk = @intCast(try c.int(9)),
            .ratio = @intCast(try c.int(10)),
            .psh = @intCast(try c.int(11)),
            .pos64 = @intFromBool(pos.dtype == .i64),
            .nsplits = @intCast(try c.int(12)),
            .w_scale = @floatCast(try c.float(13)),
        };
        try o.csa2TcIndex(a);
        return true;
    }
    if (is(func, "block_union_plan")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "tok", "cnt", "pt", "u_phys", "u_mask", "u_cnt", "rows", "psh" } };
        const tok = try c.tensor(0);
        const a: ops.csa2_tc.UnionPlanArgs = .{
            .tok = tok.ptr,
            .cnt = try c.ptr(1),
            .pt = try c.ptrOrNull(2),
            .u_phys = try c.ptr(3),
            .u_mask = try c.ptr(4),
            .u_cnt = try c.ptr(5),
            .t_stride = stride0(tok),
            .rows = @intCast(try c.int(6)),
            .psh = @intCast(try c.int(7)),
        };
        try o.csa2BlockUnionPlan(a);
        return true;
    }
    if (is(func, "block_union_attn")) {
        const c: Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "q", "cv", "csc", "tok", "cnt", "u_phys", "u_mask", "u_cnt", "sv", "ssc", "lo", "pos", "pt", "sink", "cs", "out", "rows", "H", "hg", "out_rows", "ring", "window", "psh", "scale" } };
        const cv = try c.tensor(1);
        const csc = try c.tensor(2);
        const tok = try c.tensor(3);
        const sv = try c.tensor(8);
        const ssc = try c.tensor(9);
        const cs = try c.tensor(14);
        const a: ops.csa2_tc.UnionAttnArgs = .{
            .q = try c.ptr(0),
            .cv = cv.ptr,
            .csc = csc.ptr,
            .cvs = stride0(cv),
            .css = stride0(csc),
            .tok = tok.ptr,
            .t_stride = stride0(tok),
            .cnt = try c.ptr(4),
            .u_phys = try c.ptr(5),
            .u_mask = try c.ptr(6),
            .u_cnt = try c.ptr(7),
            .sv = sv.ptr,
            .ssc = ssc.ptr,
            .svs = stride0(sv),
            .sss = stride0(ssc),
            .lo = try c.ptr(10),
            .pos = try c.ptr(11),
            .pt = try c.ptrOrNull(12),
            .sink = try c.ptr(13),
            .cs = cs.ptr,
            .cs_stride = stride0(cs),
            .out = try c.ptr(15),
            .rows = @intCast(try c.int(16)),
            .H = @intCast(try c.int(17)),
            .hg = @intCast(try c.int(18)),
            .out_rows = @intCast(try c.int(19)),
            .ring = @intCast(try c.int(20)),
            .window = @intCast(try c.int(21)),
            .psh = @intCast(try c.int(22)),
            .scale = @floatCast(try c.float(23)),
        };
        try o.csa2BlockUnionAttn(a);
        return true;
    }
    return false;
}
