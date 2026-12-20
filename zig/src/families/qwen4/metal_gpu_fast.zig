//! Fast Metal BF16 projection batching, fused HC boundaries, and fused routed EXL3 MoE helpers for Qwen4.
const std = @import("std");
const core = @import("core");
const Bf16Mod = @import("metal_bf16.zig");

fn enabled(g: anytype) bool {
    const M = @TypeOf(g.*).Metal;
    const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4") and @hasDecl(M, "Device") and @hasDecl(M.Device, "tensorUnits");
    return if (has_m4) g.backend.metal4_kernels and g.backend.device.tensorUnits() else false;
}

pub fn projectPair(g: anytype, w0: anytype, w1: anytype, x: anytype, y0: anytype, y1: anytype) !bool {
    if (w0.sioq_hi_id != 0 and w1.sioq_hi_id != 0) {
        if (comptime @hasField(@TypeOf(g.*), "sioq_hi")) {
            if (g.sioq_hi) |*hi| if (comptime @TypeOf(hi.*) != void) {
                return hi.projectPair(try g.encoder(), w0.sioq_hi_id - 1, w1.sioq_hi_id - 1, x, y0, y1);
            };
        }
        return false;
    }
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(@TypeOf(g.*).Metal);
    if (w0.sioq_hi_id != 0 or w1.sioq_hi_id != 0) {
        // Mixed SiOQ Family H + BF16 pair: dispatch both with one shared barrier.
        if (comptime @hasField(@TypeOf(g.*), "sioq_hi")) {
            if (g.sioq_hi) |*hi| if (comptime @TypeOf(hi.*) != void) {
                const hi_w = if (w0.sioq_hi_id != 0) w0 else w1;
                const bf_w = if (w0.sioq_hi_id != 0) w1 else w0;
                const hi_y = if (w0.sioq_hi_id != 0) y0 else y1;
                const bf_y = if (w0.sioq_hi_id != 0) y1 else y0;
                const hi_id = hi_w.sioq_hi_id - 1;
                const rows_u32: u32 = @intCast(x.rows);
                if (bf_w.exl3_halves != 0 or rows_u32 == 0 or hi_id >= hi.entries.len or @as(usize, rows_u32) * x.width > hi.x_rot_cap_elems) return false;
                const ent = hi.entries[hi_id];
                if (ent.cols != @as(u32, @intCast(x.width)) or ent.rows != @as(u32, @intCast(hi_y.width)) or hi_y.rows != x.rows) return false;
                var bp = bf_w.params;
                bp.rows = @intCast(x.rows);
                if (!Bf16.canHandle(bp, x.offset) or bp.k != @as(c_int, @intCast(x.width)) or bf_y.rows != x.rows or bf_y.width != bf_w.params.n) return false;
                const use_nax = hi.nax != null and rows_u32 >= hi.nax_min_rows and @TypeOf(hi.*).supportsNax(ent);
                const enc = try g.encoder();
                try hi.encodeRotate(enc, ent, x, use_nax);
                hi.encodeLinear(enc, ent, rows_u32, hi_y, ent.rows, 0, use_nax);
                fast.encode(enc, bp, x.buffer, x.offset, bf_w.weight, bf_y.buffer, bf_y.offset, bf_y.width, 0, false);
                enc.barrier();
                return true;
            };
        }
        return false;
    }
    var p0 = w0.params;
    var p1 = w1.params;
    p0.rows = @intCast(x.rows);
    p1.rows = @intCast(x.rows);
    if (!Bf16.canHandle(p0, x.offset) or !Bf16.canHandle(p1, x.offset)) return false;
    if (y0.rows != x.rows or y0.width != w0.params.n or y1.rows != x.rows or y1.width != w1.params.n) return error.Qwen4ProjectionShape;
    const enc = try g.encoder();
    fast.encode(enc, p0, x.buffer, x.offset, w0.weight, y0.buffer, y0.offset, y0.width, 0, false);
    fast.encode(enc, p1, x.buffer, x.offset, w1.weight, y1.buffer, y1.offset, y1.width, 0, false);
    enc.barrier();
    return true;
}

pub fn projectPacked(g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    const G = @TypeOf(g.*);
    if (matrices.len > 0 and matrices.len <= 8) {
        var any_hi = false;
        var all_hi = true;
        for (matrices) |m| {
            if (m.sioq_hi_id != 0) any_hi = true else all_hi = false;
        }
        if (any_hi) {
            if (@hasField(@TypeOf(g.*), "sioq_hi")) {
                if (g.sioq_hi) |*hi| {
                    if (all_hi) {
                        var ids: [8]usize = undefined;
                        for (matrices, 0..) |m, i| ids[i] = m.sioq_hi_id - 1;
                        return hi.projectPacked(try g.encoder(), ids[0..matrices.len], x, out);
                    }
                    // Mixed SiOQ Family H + small BF16 sibling matrices (e.g. GDN qkv+z+b+a, QSA q+k+v+index):
                    // write directly into strided `out[:, col_off..]` with ZERO per-row blits!
                    const Bf16 = Bf16Mod.Kernels(G.Metal);
                    const fast_opt: ?*Bf16 = if (enabled(g)) (if (g.bf16) |*f| f else null) else null;
                    const rows_u32: u32 = @intCast(x.rows);
                    if (rows_u32 > 0 and @as(usize, rows_u32) * x.width <= hi.x_rot_cap_elems) {
                        var total_n: u32 = 0;
                        var first_hi_id: ?usize = null;
                        var can_mixed = true;
                        var all_hi_nax = hi.nax != null and rows_u32 >= hi.nax_min_rows;
                        for (matrices) |m| {
                            if (m.sioq_hi_id != 0) {
                                const id = m.sioq_hi_id - 1;
                                if (id >= hi.entries.len) {
                                    can_mixed = false;
                                    break;
                                }
                                const e = hi.entries[id];
                                if (e.cols != @as(u32, @intCast(x.width))) {
                                    can_mixed = false;
                                    break;
                                }
                                if (e.tier == 19) {
                                    can_mixed = false;
                                    break;
                                }
                                if (first_hi_id == null) first_hi_id = id;
                                if (!@TypeOf(hi.*).supportsNax(e)) all_hi_nax = false;
                                total_n += e.rows;
                            } else {
                                if (fast_opt == null or m.exl3_halves != 0 or x.rows > G.projection_rows) {
                                    can_mixed = false;
                                    break;
                                }
                                var mp = m.params;
                                mp.rows = @intCast(x.rows);
                                if (!Bf16.canHandle(mp, x.offset) or mp.k != @as(c_int, @intCast(x.width))) {
                                    can_mixed = false;
                                    break;
                                }
                                total_n += @intCast(m.params.n);
                            }
                        }
                        if (can_mixed and first_hi_id != null and out.rows == x.rows and @as(u32, @intCast(out.width)) == total_n) {
                            const enc = try g.encoder();
                            var last_hi_id: ?usize = null;
                            var col_off: u32 = 0;
                            for (matrices) |m| {
                                if (m.sioq_hi_id != 0) {
                                    const id = m.sioq_hi_id - 1;
                                    const e = hi.entries[id];
                                    if (last_hi_id == null or !hi.canShareInput(last_hi_id.?, id)) {
                                        if (last_hi_id != null) enc.barrier();
                                        try hi.encodeRotate(enc, e, x, all_hi_nax);
                                        last_hi_id = id;
                                    }
                                    hi.encodeLinear(enc, e, rows_u32, out, total_n, col_off, all_hi_nax);
                                    col_off += e.rows;
                                } else {
                                    var mp = m.params;
                                    mp.rows = @intCast(x.rows);
                                    fast_opt.?.encode(enc, mp, x.buffer, x.offset, m.weight, out.buffer, out.offset, total_n, col_off, false);
                                    col_off += @intCast(m.params.n);
                                }
                            }
                            enc.barrier();
                            return true;
                        }
                    }
                }
            }
            return false;
        }
    }
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (x.rows == 0 or x.rows > G.projection_rows) return false;
    var total_n: usize = 0;
    for (matrices) |m| {
        if (m.exl3_halves != 0 or m.sioq_hi_id != 0 or !Bf16.canHandle(m.params, x.offset) or m.params.k != @as(c_int, @intCast(x.width))) return false;
        total_n += @intCast(m.params.n);
    }
    if (out.rows != x.rows or out.width != total_n) return error.Qwen4ProjectionShape;
    const enc = try g.encoder();
    var col: usize = 0;
    for (matrices) |m| {
        var p = m.params;
        p.rows = @intCast(x.rows);
        fast.encode(enc, p, x.buffer, x.offset, m.weight, out.buffer, out.offset, out.width, col, false);
        col += @intCast(m.params.n);
    }
    enc.barrier();
    return true;
}

fn hcRunMixedOrBf16(
    g: anytype,
    fast: anytype,
    comptime Bf16: type,
    hc: anytype,
    rows: usize,
    x_buf: anytype,
    x_off: usize,
    low: anytype,
    mixed: anytype,
    inject_out: anytype,
    pre_norm: ?struct { h: @TypeOf(low), eps: f32 },
) !bool {
    const G = @TypeOf(g.*);
    if (hc.down.exl3_halves != 0 or hc.up.exl3_halves != 0 or hc.up.sioq_hi_id != 0) return false;
    var up_p = hc.up.params;
    up_p.rows = @intCast(rows);
    if (!Bf16.canHandle(up_p, low.offset)) return false;

    const down_hi = hc.down.sioq_hi_id != 0;
    var down_p = hc.down.params;
    down_p.rows = @intCast(rows);
    if (!down_hi and !Bf16.canHandle(down_p, x_off)) return false;

    var inj_p: core.weight_only.Params = undefined;
    var inj_hi = false;
    if (inject_out != null) {
        const iw = hc.inject orelse return error.Qwen4InjectionMissing;
        if (iw.exl3_halves != 0) return false;
        inj_hi = iw.sioq_hi_id != 0;
        if (!inj_hi) {
            inj_p = iw.params;
            inj_p.rows = @intCast(rows);
            if (!Bf16.canHandle(inj_p, x_off)) return false;
        }
    }

    if (!down_hi and !inj_hi) {
        const enc = try g.encoder();
        if (pre_norm) |pn| {
            fast.hcNormFused(enc, rows, g.c.hidden, g.c.streams, pn.eps, pn.h.buffer, pn.h.offset, hc.norm.buffer, x_buf, x_off);
        }
        if (inject_out) |inj| {
            fast.encodeHcDownInject(enc, down_p, inj_p, x_buf, x_off, hc.down.weight, hc.inject.?.weight, low.buffer, low.offset, low.width, inj.buffer, inj.offset, inj.width, @intCast(g.c.streams));
        } else {
            fast.encodeAct(enc, down_p, x_buf, x_off, hc.down.weight, low.buffer, low.offset, low.width, 0, 1, @intCast(g.c.streams), true);
        }
        fast.hcUpMix(enc, rows, g.c.hidden, low.width, g.c.streams, low.buffer, low.offset, hc.up.weight, x_buf, x_off, mixed.buffer, mixed.offset);
        return true;
    }

    // SiOQ Family H hc.down / hc.inject with BF16 hc.up: preserve pre_normed / hcNormFused and fused hcUpMix!
    if (comptime !@hasField(G, "sioq_hi")) return false;
    const hi = if (g.sioq_hi) |*v| v else return false;
    if (comptime @TypeOf(hi.*) == void) return false;
    if (g.activation == null) return false;
    const wide = g.c.wide();
    if (rows * wide > hi.x_rot_cap_elems) return false;
    if (down_hi) {
        const did = hc.down.sioq_hi_id - 1;
        if (did >= hi.entries.len) return false;
        const de = hi.entries[did];
        if (de.cols != @as(u32, @intCast(wide)) or de.rows != @as(u32, @intCast(low.width))) return false;
    }
    if (inject_out) |inj| if (inj_hi) {
        const iid = hc.inject.?.sioq_hi_id - 1;
        if (iid >= hi.entries.len) return false;
        const ie = hi.entries[iid];
        if (ie.cols != @as(u32, @intCast(wide)) or ie.rows != @as(u32, @intCast(inj.width))) return false;
    };

    const enc = try g.encoder();
    if (pre_norm) |pn| {
        fast.hcNormFused(enc, rows, g.c.hidden, g.c.streams, pn.eps, pn.h.buffer, pn.h.offset, hc.norm.buffer, x_buf, x_off);
    }
    const x_view = .{ .buffer = x_buf, .offset = x_off, .rows = rows, .width = wide };
    if (down_hi and inj_hi and hi.canShareInput(hc.down.sioq_hi_id - 1, hc.inject.?.sioq_hi_id - 1)) {
        const inj = inject_out.?;
        const did = hc.down.sioq_hi_id - 1;
        const iid = hc.inject.?.sioq_hi_id - 1;
        const de = hi.entries[did];
        const ie = hi.entries[iid];
        const rows_u32: u32 = @intCast(rows);
        const use_nax = hi.nax != null and rows_u32 >= hi.nax_min_rows and @TypeOf(hi.*).supportsNax(de) and @TypeOf(hi.*).supportsNax(ie);
        try hi.encodeRotate(enc, de, x_view, use_nax);
        hi.encodeLinear(enc, de, rows_u32, low, de.rows, 0, use_nax);
        hi.encodeLinear(enc, ie, rows_u32, inj, ie.rows, 0, use_nax);
        enc.barrier();
        if (g.hc_fast_barrier) {
            try g.hcActivationNoBarrier(low, low, g.c.streams, false);
            try g.hcActivationNoBarrier(inj, inj, g.c.streams, true);
            enc.barrier();
        } else {
            try g.hcActivation(low, low, g.c.streams, false);
            try g.hcActivation(inj, inj, g.c.streams, true);
        }
    } else if (g.hc_fast_barrier and down_hi and inject_out != null and !inj_hi) {
        const inj = inject_out.?;
        const did = hc.down.sioq_hi_id - 1;
        const de = hi.entries[did];
        const rows_u32: u32 = @intCast(rows);
        const use_nax = hi.nax != null and rows_u32 >= hi.nax_min_rows and @TypeOf(hi.*).supportsNax(de);
        try hi.encodeRotate(enc, de, x_view, use_nax);
        hi.encodeLinear(enc, de, rows_u32, low, de.rows, 0, use_nax);
        fast.encodeAct(enc, inj_p, x_buf, x_off, hc.inject.?.weight, inj.buffer, inj.offset, inj.width, 0, 2, @intCast(g.c.streams), false);
        enc.barrier();
        try g.hcActivation(low, low, g.c.streams, false);
    } else {
        if (down_hi) {
            try hi.project(enc, hc.down.sioq_hi_id - 1, x_view, low);
            try g.hcActivation(low, low, g.c.streams, false);
        } else {
            fast.encodeAct(enc, down_p, x_buf, x_off, hc.down.weight, low.buffer, low.offset, low.width, 0, 1, @intCast(g.c.streams), true);
        }
        if (inject_out) |inj| {
            if (inj_hi) {
                try hi.project(enc, hc.inject.?.sioq_hi_id - 1, x_view, inj);
                try g.hcActivation(inj, inj, g.c.streams, true);
            } else {
                fast.encodeAct(enc, inj_p, x_buf, x_off, hc.inject.?.weight, inj.buffer, inj.offset, inj.width, 0, 2, @intCast(g.c.streams), true);
            }
        }
    }
    fast.hcUpMix(enc, rows, g.c.hidden, low.width, g.c.streams, low.buffer, low.offset, hc.up.weight, x_buf, x_off, mixed.buffer, mixed.offset);
    return true;
}

pub fn hcFused(g: anytype, hc: anytype, h: anytype, normed: anytype, low: anytype, mixed: anytype, inject_out: anytype, eps: f32) !bool {
    if (!enabled(g)) return false;
    const G = @TypeOf(g.*);
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (!hc.norm.prepared or h.rows == 0 or h.rows > G.projection_rows) return false;
    if ((h.offset & 7) != 0 or (normed.offset & 15) != 0 or (low.offset & 15) != 0 or (g.c.hidden & 3) != 0) return false;
    return hcRunMixedOrBf16(g, fast, Bf16, hc, h.rows, normed.buffer, normed.offset, low, mixed, inject_out, .{ .h = h, .eps = eps });
}

pub fn embedBroadcast(g: anytype, src: anytype, dst: anytype, hidden: usize, streams: usize) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    if ((hidden & 7) != 0 or (src.offset & 15) != 0 or (dst.offset & 15) != 0 or src.rows == 0) return false;
    fast.embedBroadcast(try g.encoder(), src.buffer, src.offset, dst.buffer, dst.offset, src.rows, hidden, streams);
    return true;
}

pub fn hcWritebackNorm(g: anytype, h: anytype, branch: anytype, injection: anytype, next_norm: anytype, eps: f32) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const pn = g.pre_normed orelse return false;
    if (!next_norm.prepared or h.rows == 0 or h.rows > g.pre_normed_rows) return false;
    if ((h.offset & 7) != 0 or (branch.offset & 7) != 0 or (g.c.hidden & 3) != 0) return false;
    fast.hcWritebackNorm(
        try g.encoder(),
        h.rows,
        g.c.hidden,
        g.c.streams,
        @intFromBool(g.rounding == .hf),
        eps,
        h.buffer,
        h.offset,
        branch.buffer,
        branch.offset,
        injection.buffer,
        injection.offset,
        next_norm.buffer,
        pn,
    );
    return true;
}

pub fn hcFusedPreNormed(g: anytype, hc: anytype, rows: usize, low: anytype, mixed: anytype, inject_out: anytype) !bool {
    if (!enabled(g)) return false;
    const G = @TypeOf(g.*);
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    const pn = g.pre_normed orelse return false;
    if (rows == 0 or rows > g.pre_normed_rows or rows > G.projection_rows or (low.offset & 15) != 0 or (g.c.hidden & 3) != 0) return false;
    return hcRunMixedOrBf16(g, fast, Bf16, hc, rows, pn, 0, low, mixed, inject_out, null);
}

pub fn routedFused(
    g: anytype,
    layer: usize,
    router_w: anytype,
    shared_router_w: anytype,
    dense: anytype,
    x: anytype,
    logits: anytype,
    shared_gate: anytype,
    shared_act: anytype,
    shared: anytype,
    picks: anytype,
    weights: anytype,
    y: anytype,
) !bool {
    if (!enabled(g)) return false;
    const G = @TypeOf(g.*);
    if (comptime !@hasDecl(core, "exl3_projection")) return false;
    const exw = if (g.exl3) |*v| v else return false;
    if (comptime !@hasField(@TypeOf(exw.*), "nax_moe")) return false;
    const ex = if (exw.nax_moe) |*nax| nax else return false;
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (layer >= ex.layers.items.len or x.rows == 0 or x.rows > ex.max_rows or x.rows > G.projection_rows) return false;
    if (router_w.exl3_halves != 0 or shared_router_w.exl3_halves != 0 or dense.gate.exl3_halves != 0 or dense.up.exl3_halves != 0 or dense.down.exl3_halves != 0 or
        router_w.sioq_hi_id != 0 or shared_router_w.sioq_hi_id != 0 or dense.gate.sioq_hi_id != 0 or dense.up.sioq_hi_id != 0 or dense.down.sioq_hi_id != 0) return false;
    var rp = router_w.params;
    var srp = shared_router_w.params;
    var gp = dense.gate.params;
    var up = dense.up.params;
    var dp = dense.down.params;
    rp.rows = @intCast(x.rows);
    srp.rows = @intCast(x.rows);
    gp.rows = @intCast(x.rows);
    up.rows = @intCast(x.rows);
    dp.rows = @intCast(x.rows);
    if (!Bf16.canHandle(rp, x.offset) or !Bf16.canHandle(srp, x.offset) or !Bf16.canHandle(gp, x.offset) or !Bf16.canHandle(up, x.offset) or !Bf16.canHandle(dp, shared_act.offset) or gp.n != up.n or gp.k != up.k) return false;
    const enc = try g.encoder();
    if (x.rows == 1 and g.c.experts <= 256) {
        fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
        fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, true);
        ex.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, false);
        fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
        if (ex.canFusedR1(g, layer, 1)) {
            ex.encodeGuSwigluR1(enc, g, layer, picks, false);
            fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
            ex.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
            return true;
        }
        ex.encodeGu(enc, g, layer, x, picks, true);
        ex.encodeSwigluRot(enc, g, layer, x.rows, picks, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        ex.encodeDown(enc, g, layer, x.rows, picks, true);
        ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
        return true;
    }
    fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
    fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, false);
    fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
    if (ex.canRouteBucket(g, layer, x.rows)) {
        ex.encodeRouteBucket(enc, g, x.rows, logits, picks, weights, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        if (!ex.canGuFused(layer, x.rows)) ex.encodeRotGuIn(enc, g, layer, x, picks, true);
        ex.encodeGu(enc, g, layer, x, picks, true);
    } else {
        ex.encodeRoute(enc, g, x.rows, logits, picks, weights, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        ex.encodePreMatmul(enc, g, layer, x, picks, true);
        ex.encodeGu(enc, g, layer, x, picks, true);
    }
    ex.encodeSwigluRot(enc, g, layer, x.rows, picks, true);
    ex.encodeDown(enc, g, layer, x.rows, picks, true);
    ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
    return true;
}

pub fn enableQ8(comptime Bf16: type, comptime Q8: type, g: anytype, a: std.mem.Allocator) void {
    if (comptime Bf16 != void) if (g.bf16) |*b| {
        b.enableQ8(a, g.backend.device);
        return;
    };
    if (comptime Q8 != void) if (g.q8 == null) {
        g.q8 = Q8.load(a, g.backend.device);
    };
}
