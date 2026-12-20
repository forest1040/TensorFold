//! router_gemv dispatch helpers: bit-exact parallel selection/grouping and SM-aware grid widening.

const std = @import("std");
const cuda = @import("cuda");
const rg = @import("kernels_shapes.zig").rg;
const Ops = @import("kernels_ops.zig").Ops;

pub const SelectSet = struct {
    group: [rg.select_wprs.len]cuda.Function,
    row: cuda.Function,

    pub fn resolve(m: cuda.Module) !SelectSet {
        var s: SelectSet = undefined;
        inline for (rg.select_wprs, 0..) |wpr, i| s.group[i] = try m.function(rg.selectGroupSymbol(wpr));
        s.row = try m.function(rg.select_row_symbol);
        return s;
    }
};

/// Index into `rg.select_wprs` (`{1, 2, 4, 8, 16}`) assigning 16 / ceil_pow2(R) warps per row for R <= 16.
pub fn selectWprIdx(R: usize) usize {
    if (R <= 1) return 4;
    if (R == 2) return 3;
    if (R <= 4) return 2;
    if (R <= 8) return 1;
    return 0;
}

/// Block size for `select_row_kernel`: fixed `rg.select_row_warps` warps per CTA (one warp per row).
pub fn selectRowThreads(E: usize) usize {
    _ = E;
    return rg.select_row_threads;
}

/// Grid x dimension for `select_row_kernel`: ceil(R / rg.select_row_warps).
pub fn selectRowGrid(R: usize) usize {
    return (R + rg.select_row_warps - 1) / rg.select_row_warps;
}

/// Bit-exact SM-aware widening when a high-SM GPU is underfilled (preserves <= 48-SM configs verbatim).
pub fn planGemv(E: usize, R: usize, rt: u32, nw: u32, ew: u32, sms: usize, can_widen: bool) [3]u32 {
    if (sms <= 48 or !can_widen) return .{ rt, nw, ew };
    const gy = (R + rt - 1) / rt;
    if (ew == 0) {
        if (nw > 1 and rg.extraIdx(rt) == null and ((E + nw - 1) / nw) * gy < sms) return .{ rt, 1, 0 };
        return .{ rt, nw, 0 };
    }
    const cur = ((E + nw * ew - 1) / (nw * ew)) * gy;
    if (cur >= sms) return .{ rt, nw, ew };
    const wide_rt: u32 = if (R <= 32) 8 else 16;
    const next_gy = (R + wide_rt - 1) / wide_rt;
    const next = ((E + 3) / 4) * next_gy;
    if (next > cur) return .{ wide_rt, 4, 1 };
    return .{ rt, nw, ew };
}

fn launchSelect(o: Ops, s: SelectSet, a: rg.Args, E: usize, R: usize) !void {
    var args: cuda.Args = .{};
    args.add(a);
    if (a.group != 0) {
        return o.go(s.group[selectWprIdx(R)], .{ 1, 1, 1 }, rg.select_threads, 0, null, &args);
    }
    return o.go(s.row, .{ selectRowGrid(R), 1, 1 }, selectRowThreads(E), 0, null, &args);
}

/// dsv41_rg_route_cuda: launches GEMV (widened on high-SM GPUs) plus parallel select/group when resolved.
pub fn route(o: Ops, a: rg.Args, rt: u32, nw: u32, ew: u32, lg_len: usize, cnt_len: usize) !void {
    try rg.check(a, rt, nw, ew, lg_len, cnt_len);
    if (a.R == 0) return;
    const E: usize = @intCast(a.E);
    const R: usize = @intCast(a.R);
    const sel = if (a.select != 0) o.f.rg_sel else null;
    var ga = a;
    if (sel != null) ga.select = 0;
    if (rt == rg.tc_rows) {
        try @import("kernels_rg_tc.zig").route(o, ga);
    } else {
        const cfg = planGemv(E, R, rt, nw, ew, o.sms, a.select == 0 or sel != null);
        var args: cuda.Args = .{};
        args.add(ga);
        if (cfg[2] == 0) {
            const fun = if (cfg[1] == 2 and rg.extraIdx(cfg[0]) != null)
                o.f.narrow_extra[rg.extraIdx(cfg[0]).?]
            else
                o.f.narrow[std.mem.indexOfScalar(u32, &rg.rts, cfg[0]).?][std.mem.indexOfScalar(u32, &rg.narrow, cfg[1]).?];
            try o.go(fun, .{ (E + cfg[1] - 1) / cfg[1], (R + cfg[0] - 1) / cfg[0], 1 }, cfg[1] * 32, 0, null, &args);
        } else {
            const fun = o.f.gemv[std.mem.indexOfScalar(u32, &rg.rts, cfg[0]).?][rg.wideIdx(cfg[1], cfg[2])];
            try o.go(fun, .{ (E + cfg[1] * cfg[2] - 1) / (cfg[1] * cfg[2]), (R + cfg[0] - 1) / cfg[0], 1 }, cfg[1] * 32, 0, null, &args);
        }
    }
    if (sel) |s| try launchSelect(o, s, a, E, R);
}

test "router_gemv_ops: select geometry covers R=1..16 and E=1..512" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 16), rg.select_wprs[selectWprIdx(1)]);
    try t.expectEqual(@as(u32, 8), rg.select_wprs[selectWprIdx(2)]);
    try t.expectEqual(@as(u32, 4), rg.select_wprs[selectWprIdx(3)]);
    try t.expectEqual(@as(u32, 4), rg.select_wprs[selectWprIdx(4)]);
    try t.expectEqual(@as(u32, 2), rg.select_wprs[selectWprIdx(5)]);
    try t.expectEqual(@as(u32, 2), rg.select_wprs[selectWprIdx(8)]);
    try t.expectEqual(@as(u32, 1), rg.select_wprs[selectWprIdx(9)]);
    try t.expectEqual(@as(u32, 1), rg.select_wprs[selectWprIdx(16)]);
    for ([_]usize{ 1, 32, 33, 128, 384, 512 }) |e| try t.expectEqual(@as(usize, 256), selectRowThreads(e));
    try t.expectEqual(@as(usize, 1), selectRowGrid(1));
    try t.expectEqual(@as(usize, 1), selectRowGrid(8));
    try t.expectEqual(@as(usize, 2), selectRowGrid(9));
    try t.expectEqual(@as(usize, 1008), selectRowGrid(8064));
}

test "router_gemv_ops: planGemv preserves 48-SM and widens underfilled 188-SM grids" {
    const t = std.testing;
    try t.expectEqual([3]u32{ 16, 8, 2 }, planGemv(384, 32, 16, 8, 2, 48, true));
    try t.expectEqual([3]u32{ 4, 2, 0 }, planGemv(128, 4, 4, 2, 0, 48, true));
    try t.expectEqual([3]u32{ 16, 8, 2 }, planGemv(384, 32, 16, 8, 2, 188, false));
    try t.expectEqual([3]u32{ 8, 2, 0 }, planGemv(384, 8, 8, 2, 0, 188, true));
    try t.expectEqual([3]u32{ 10, 2, 0 }, planGemv(128, 10, 10, 2, 0, 188, true));
    try t.expectEqual([3]u32{ 4, 1, 0 }, planGemv(128, 4, 4, 2, 0, 188, true));
    try t.expectEqual([3]u32{ 8, 4, 1 }, planGemv(384, 20, 16, 8, 2, 188, true));
    try t.expectEqual([3]u32{ 8, 4, 1 }, planGemv(384, 32, 16, 8, 2, 188, true));
    try t.expectEqual([3]u32{ 16, 4, 1 }, planGemv(384, 48, 16, 8, 2, 188, true));
    try t.expectEqual([3]u32{ 16, 4, 1 }, planGemv(384, 64, 16, 8, 2, 188, true));
    try t.expectEqual([3]u32{ 16, 4, 1 }, planGemv(384, 112, 16, 8, 2, 188, true));
    try t.expectEqual([3]u32{ 16, 8, 2 }, planGemv(384, 128, 16, 8, 2, 188, true));
    try t.expectEqual([3]u32{ 16, 8, 2 }, planGemv(384, 2048, 16, 8, 2, 188, true));
}

test "router_gemv_ops: route dispatches GEMV + parallel select and falls back cleanly" {
    const t = std.testing;
    const Rec = struct { tag: usize, gx: u32, gy: u32, bx: u32, sel: c_int, grp: c_int };
    const Mock = struct {
        var recs: [8]Rec = undefined;
        var n: usize = 0;
        fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            const a = @as(*const rg.Args, @ptrCast(@alignCast(args.?[0].?))).*;
            recs[n] = .{ .tag = @intFromPtr(f.?), .gx = gx, .gy = gy, .bx = bx, .sel = a.select, .grp = a.group };
            n += 1;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Mock.launch;
    const mk = struct {
        fn fn_(drv: *const cuda.Driver, id: usize) cuda.Function {
            return .{ .d = drv, .handle = @ptrFromInt(id) };
        }
    }.fn_;
    var fns: @import("kernels_ops.zig").Functions = undefined;
    var next_id: usize = 1;
    for (&fns.gemv) |*row| for (row) |*slot| {
        slot.* = mk(&d, next_id);
        next_id += 1;
    };
    for (&fns.narrow) |*row| for (row) |*slot| {
        slot.* = mk(&d, next_id);
        next_id += 1;
    };
    for (&fns.narrow_extra) |*slot| {
        slot.* = mk(&d, next_id);
        next_id += 1;
    }
    fns.rg_tc = .{ .route = mk(&d, 500), .ix_wp = mk(&d, 501) };
    fns.rg_sel = .{
        .group = .{ mk(&d, 600), mk(&d, 601), mk(&d, 602), mk(&d, 603), mk(&d, 604) },
        .row = mk(&d, 610),
    };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const o188: Ops = .{ .f = &fns, .s = stream, .sms = 188 };
    const o48: Ops = .{ .f = &fns, .s = stream, .sms = 48 };

    Mock.n = 0;
    try route(o188, .{ .R = 1, .E = 384, .K = 6, .slots = 7, .select = 1, .group = 1, .GE = 385 }, 1, 2, 0, 384, 1);
    try t.expectEqual(@as(usize, 2), Mock.n);
    try t.expectEqual(@as(u32, 192), Mock.recs[0].gx);
    try t.expectEqual(@as(c_int, 0), Mock.recs[0].sel);
    try t.expectEqual(@as(usize, 604), Mock.recs[1].tag);
    try t.expectEqual(@as(u32, 1), Mock.recs[1].gx);
    try t.expectEqual(@as(u32, 512), Mock.recs[1].bx);
    try t.expectEqual(@as(c_int, 1), Mock.recs[1].grp);

    Mock.n = 0;
    try route(o188, .{ .R = 12, .E = 384, .K = 6, .slots = 7, .select = 1, .group = 1, .GE = 385 }, 12, 2, 0, 12 * 384, 1);
    try t.expectEqual(@as(usize, 2), Mock.n);
    try t.expectEqual(@intFromPtr(fns.narrow_extra[2].handle.?), Mock.recs[0].tag);
    try t.expectEqual(@as(usize, 600), Mock.recs[1].tag);

    Mock.n = 0;
    try route(o188, .{ .R = 32, .E = 384, .K = 6, .slots = 7, .select = 1 }, 16, 8, 2, 32 * 384, 2);
    try t.expectEqual(@as(usize, 2), Mock.n);
    try t.expectEqual(@as(u32, 96), Mock.recs[0].gx);
    try t.expectEqual(@as(u32, 4), Mock.recs[0].gy);
    try t.expectEqual(@as(u32, 128), Mock.recs[0].bx);
    try t.expectEqual(@as(usize, 610), Mock.recs[1].tag);
    try t.expectEqual(@as(u32, 4), Mock.recs[1].gx);
    try t.expectEqual(@as(u32, 256), Mock.recs[1].bx);

    Mock.n = 0;
    try route(o48, .{ .R = 32, .E = 384, .K = 6, .slots = 7, .select = 1 }, 16, 8, 2, 32 * 384, 2);
    try t.expectEqual(@as(usize, 2), Mock.n);
    try t.expectEqual(@as(u32, 24), Mock.recs[0].gx);
    try t.expectEqual(@as(u32, 2), Mock.recs[0].gy);
    try t.expectEqual(@as(u32, 256), Mock.recs[0].bx);
    try t.expectEqual(@as(usize, 610), Mock.recs[1].tag);

    Mock.n = 0;
    try route(o188, .{ .R = 64, .E = 384, .K = 6, .slots = 7, .select = 1 }, rg.tc_rows, 0, 0, 64 * 384, 1);
    try t.expectEqual(@as(usize, 2), Mock.n);
    try t.expectEqual(@as(usize, 500), Mock.recs[0].tag);
    try t.expectEqual(@as(u32, 3), Mock.recs[0].gx);
    try t.expectEqual(@as(u32, 1), Mock.recs[0].gy);
    try t.expectEqual(@as(u32, 256), Mock.recs[0].bx);
    try t.expectEqual(@as(c_int, 0), Mock.recs[0].sel);
    try t.expectEqual(@as(usize, 610), Mock.recs[1].tag);
    try t.expectEqual(@as(u32, 8), Mock.recs[1].gx);
    try t.expectEqual(@as(u32, 256), Mock.recs[1].bx);

    fns.rg_sel = null;
    Mock.n = 0;
    try route(o188, .{ .R = 32, .E = 384, .K = 6, .slots = 7, .select = 1 }, 16, 8, 2, 32 * 384, 2);
    try t.expectEqual(@as(usize, 1), Mock.n);
    try t.expectEqual(@as(u32, 24), Mock.recs[0].gx);
    try t.expectEqual(@as(c_int, 1), Mock.recs[0].sel);

    Mock.n = 0;
    try route(o188, .{ .R = 0, .E = 384, .K = 6, .slots = 7, .select = 1 }, 1, 2, 0, 0, 0);
    try t.expectEqual(@as(usize, 0), Mock.n);
}

test "router_gemv_ops: two-level top-K matches flat single-warp total order including ties and NaN" {
    const t = std.testing;
    const neg_inf = -std.math.inf(f32);
    const nan = std.math.nan(f32);
    const sent: i32 = 0x7fffffff;
    var prng = std.Random.DefaultPrng.init(0x5eed_d541);
    const rnd = prng.random();
    for ([_]usize{ 1, 6, 31, 32, 33, 35, 128, 384, 512 }) |E| {
        var ch: [512]f32 = @splat(neg_inf);
        var s: [512]f32 = @splat(0);
        for (0..E) |e| {
            const pick = rnd.uintLessThan(u8, 12);
            ch[e] = if (pick == 0) 0.5 else if (pick == 1) -0.25 else if (pick == 2) neg_inf else if (pick == 3) nan else @as(f32, @floatFromInt(rnd.intRangeAtMost(i8, -4, 4))) * 0.25;
            s[e] = @as(f32, @floatFromInt(e)) * 0.001;
        }
        const K = @min(E, 8);
        var ref_i: [8]i32 = @splat(sent);
        var ref_s: [8]f32 = @splat(0);
        var used: [512]bool = @splat(false);
        for (0..K) |k| {
            var bv: f32 = neg_inf;
            var bi: i32 = sent;
            for (0..E) |e| {
                if (!used[e] and ch[e] > bv) {
                    bv = ch[e];
                    bi = @intCast(e);
                }
            }
            if (bi != sent) {
                used[@intCast(bi)] = true;
                ref_s[k] = s[@intCast(bi)];
            }
            ref_i[k] = bi;
        }
        for (rg.select_wprs) |wpr| {
            if (wpr == 1) continue;
            const per = 16 / wpr;
            var c_ch: [128]f32 = @splat(neg_inf);
            var c_s: [128]f32 = @splat(0);
            var c_e: [128]i32 = @splat(sent);
            var wused: [512]bool = @splat(false);
            for (0..wpr) |rw| {
                const lo = rw * per * 32;
                const hi = lo + per * 32;
                for (0..K) |k| {
                    var bv: f32 = neg_inf;
                    var bs: f32 = 0;
                    var bi: i32 = sent;
                    for (lo..hi) |e| {
                        if (e < E and !wused[e] and ch[e] > bv) {
                            bv = ch[e];
                            bs = s[e];
                            bi = @intCast(e);
                        }
                    }
                    if (bi != sent) wused[@intCast(bi)] = true;
                    c_ch[rw * K + k] = bv;
                    c_s[rw * K + k] = bs;
                    c_e[rw * K + k] = bi;
                }
            }
            const nc = wpr * K;
            var cused: [128]bool = @splat(false);
            for (0..K) |k| {
                var bv: f32 = neg_inf;
                var bs: f32 = 0;
                var bi: i32 = sent;
                for (0..nc) |c| {
                    if (!cused[c] and (c_ch[c] > bv or (c_ch[c] == bv and c_e[c] < bi))) {
                        bv = c_ch[c];
                        bs = c_s[c];
                        bi = c_e[c];
                    }
                }
                for (0..nc) |c| if (c_e[c] == bi) {
                    cused[c] = true;
                };
                try t.expectEqual(ref_i[k], bi);
                try t.expectEqual(@as(u32, @bitCast(ref_s[k])), @as(u32, @bitCast(bs)));
            }
        }
    }
}
