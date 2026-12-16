//! A layer's MoE for one launch: the route, the routed MXFP4 experts, the shared FP8 expert and their join.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const lora_ = @import("lora.zig");

const Ctx = ctx_.Ctx;
const g = pipelines.glue;
const ex = pipelines.experts;
const f = pipelines.fused;
const cv = ctx_.cv;

/// A block's routed experts: count, picks a token and route kernel; `plan`: gate, route and plan as one launch.
pub const Shape = struct { experts: u32, topk: u32, route: mtl.Pipeline, plan: ?mtl.Pipeline = null, plan_256: ?mtl.Pipeline = null };

/// Where the MoE's output goes: hc_post of it with the residual streams `res` by `post` and `comb` into `out`,
/// optionally fused with the next layer's attention hc_pre + rmsnorm + act_quant (`next_pre` & `next_w`).
pub const Join = struct { res: ctx_.Ref, post: ctx_.Ref, comb: ctx_.Ref, out: ctx_.Ref, next_pre: ?ctx_.Ref = null, next_w: ?ctx_.Ref = null };

/// hn2 and hq2 [rows][hidden] through the routed and shared experts, joined and hc_post'ed into `j.out`.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, j: Join) !void {
    return encodeWith(x, e, w, .{ .experts = x.c.experts, .topk = x.c.topk, .route = x.p.route, .plan = x.p.gate_plan, .plan_256 = x.p.gate_plan_256 }, j, null);
}

/// The same for a block of another shape (a DSpark stage); `fin`: hc mixes whose sums ran beside the first wave.
pub fn encodeWith(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, sh: Shape, j: Join, fin: ?f.Mix) !void {
    return encodeWithXq(x, e, w, sh, j, fin, false);
}

/// True when routed MXFP4 hot experts need to run (L0 release pack, or DynaMoE with an active hot pool).
pub fn runsHot(x: *const Ctx, w: *const weights.Layer) bool {
    return !w.has_pop25_moe or (if (x.dynamoe) |dm| (dm.has_hi and dm.mode != .off) else true);
}

/// Same as `encodeWith`, skipping `ex.quant` when `xq_ready` is true (already fused into `fold.prenormPostXq`).
pub fn encodeWithXq(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, sh: Shape, j: Join, fin: ?f.Mix, xq_ready: bool) !void {
    const c = x.c;
    if (sh.plan != null) try checkPlanTopk(sh.topk, c.topk);
    if (w.x3) |*m| return @import("moe_exl3.zig").encode(x, e, w, m, sh, j, fin);
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const run_hot = runsHot(x, w);
    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const rt: g.Route = .{ .logits = s.logits, .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = s.image, .picks = s.picks, .weights = s.wts };
    const table: ex.Ref = .{ .buf = w.table };
    if (sh.plan) |pp| {
        // the gate's logits, route and plan in one launch beside the shared FP8 w1 and w3 and act_quant(x)
        const use_indirect = sh.plan_256 != null and sh.experts <= 512 and R <= 64;
        if (use_indirect) {
            g.gatePlan256Indirect(sh.plan_256.?, e, rt, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale, c.expert_width / 32, c.hidden / 32);
        } else {
            g.gatePlan(pp, e, rt, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale);
        }
        try sharedUpBase(x, e, w, s.hq2);
        if (run_hot and !xq_ready) ex.quant(&x.p.experts, e, cv(ex.Ref, s.hn2), cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), call);
        if (w.has_pop25_moe) if (x.dynamoe) |dm| {
            try dm.ensureScratch(R);
            if (dm.needsFwhtX(w.layer)) dm.encodeFwhtX(e, w.layer, cv(ex.Ref, s.hn2), R);
        };
        const la_w1 = if (x.lora) |la| la.applyA(&x.p.lora, e, w.layer, .shared_w1, s.hq2, x.rows, x.lora_mask, 0) else false;
        const la_w3 = if (x.lora) |la| la.applyA(&x.p.lora, e, w.layer, .shared_w3, s.hq2, x.rows, x.lora_mask, 1) else false;
        e.barrier();
        if (la_w1 or la_w3) {
            const la = x.lora.?;
            if (la_w1) la.applyB(&x.p.lora, e, w.layer, .shared_w1, s.sg, x.rows, false, x.lora_mask, 0);
            if (la_w3) la.applyB(&x.p.lora, e, w.layer, .shared_w3, s.su, x.rows, false, x.lora_mask, 1);
            e.barrier();
        }
        // gate/up (the route weight inside) beside the shared SwiGLU and the hc mixes; then down beside the shared w2
        if (fin) |m| f.mixFinish(&x.p.fused, e, m, R);
        f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
        if (run_hot and !x.resident) ex.use(e, w.backing());
        if (w.has_pop25_moe) if (x.dynamoe) |dm| {
            if (!x.resident) dm.useColdResources(e, w.layer);
            dm.encodeTally(e, w.layer, route.slots, route.nslots);
            dm.encodeUp(e, w.layer, w.table, route, cv(ex.Ref, s.hn2), cv(ex.Ref, s.act), R, false);
        };
        if (run_hot) {
            if (use_indirect) {
                ex.upCodedIndirect(&x.p.experts, e, cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), table, route, cv(ex.Ref, s.act), call);
            } else {
                ex.upCoded(&x.p.experts, e, cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), table, route, cv(ex.Ref, s.act), call);
            }
        }
        e.barrier();
        const amort_w2 = w.has_pop25_moe and (if (x.dynamoe) |dm| dm.canAmortizeDownRot(w.layer, run_hot) else false);
        try x.proj(e, s.sactq, w.shared[1], s.sout, false);
        if (w.has_pop25_moe) if (x.dynamoe) |dm| {
            dm.encodeDown(e, w.layer, w.table, route, cv(ex.Ref, s.eout), R, false, amort_w2);
        };
        if (run_hot) {
            if (use_indirect) {
                ex.downIndirect(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
            } else {
                ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
            }
        }
        const la_w2 = if (x.lora) |la| la.applyA(&x.p.lora, e, w.layer, .shared_w2, s.sactq, x.rows, x.lora_mask, 0) else false;
        e.barrier();
        if (la_w2 or amort_w2) {
            if (la_w2) x.lora.?.applyB(&x.p.lora, e, w.layer, .shared_w2, s.sout, x.rows, false, x.lora_mask, 0);
            if (amort_w2) x.dynamoe.?.encodeCombineInvFwht(e, w.layer, cv(ex.Ref, s.eout), route, sh.topk, ex.perGroup(call), R);
            e.barrier();
        }
        return joinWith(x, e, sh, j, call, amort_w2);
    }
    // the gate's fp32 logits of the bf16 weight beside the shared expert's FP8 w1 and w3 on act_quant(x)
    try g.mv(gp, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    try sharedUp(x, e, w, s.hq2);
    e.barrier();
    if (fin) |m| f.mixFinish(&x.p.fused, e, m, R);
    // sqrt(softplus) + bias, top-k, weights times the route scale; the shared clamped SwiGLU and its act_quant
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
    e.barrier();
    // the routed plan and act_quant beside the shared FP8 w2; then gate/up with the route weight inside, down, the sum
    if (run_hot and !x.resident) ex.use(e, w.backing());
    ex.plan(&x.p.experts, e, route, call);
    if (run_hot and !xq_ready) ex.quant(&x.p.experts, e, cv(ex.Ref, s.hn2), cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), call);
    if (w.has_pop25_moe) if (x.dynamoe) |dm| {
        try dm.ensureScratch(R);
        if (dm.needsFwhtX(w.layer)) dm.encodeFwhtX(e, w.layer, cv(ex.Ref, s.hn2), R);
    };
    try x.proj(e, s.sactq, w.shared[1], s.sout, false);
    if (x.lora) |la| if (x.lora_mask != 0) la.apply(&x.p.lora, e, w.layer, .shared_w2, s.sactq, s.sout, x.rows, false, x.lora_mask, true);
    e.barrier();
    if (w.has_pop25_moe) if (x.dynamoe) |dm| {
        if (!x.resident) dm.useColdResources(e, w.layer);
        dm.encodeTally(e, w.layer, route.slots, route.nslots);
        dm.encodeUp(e, w.layer, w.table, route, cv(ex.Ref, s.hn2), cv(ex.Ref, s.act), R, false);
    };
    if (run_hot) ex.upCoded(&x.p.experts, e, cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), table, route, cv(ex.Ref, s.act), call);
    e.barrier();
    const amort_w2 = w.has_pop25_moe and (if (x.dynamoe) |dm| dm.canAmortizeDownRot(w.layer, run_hot) else false);
    if (w.has_pop25_moe) if (x.dynamoe) |dm| {
        dm.encodeDown(e, w.layer, w.table, route, cv(ex.Ref, s.eout), R, false, amort_w2);
    };
    if (run_hot) ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
    e.barrier();
    if (amort_w2) {
        x.dynamoe.?.encodeCombineInvFwht(e, w.layer, cv(ex.Ref, s.eout), route, sh.topk, ex.perGroup(call), R);
        e.barrier();
    }
    joinWith(x, e, sh, j, call, amort_w2);
}

/// Kimi's combine, the join with the shared expert and hc_post (optionally fused with next layer's prenorm) in one launch.
pub fn join(x: *const Ctx, e: mtl.ComputeEncoder, sh: Shape, j: Join, call: ex.Call) void {
    joinWith(x, e, sh, j, call, false);
}

fn joinWith(x: *const Ctx, e: mtl.ComputeEncoder, sh: Shape, j: Join, call: ex.Call, amort_w2: bool) void {
    const s = x.s;
    const o = pipelines.fold;
    const r: o.Routed = if (amort_w2) blk: {
        const dm = x.dynamoe.?;
        break :blk .{
            .out = .{ .buf = dm.x_rot, .off = 0 },
            .where = .{ .buf = dm.iota_buf, .off = 0 },
            .weights = cv(o.Ref, s.ones),
            .ids = .{ .buf = dm.iota_buf, .off = 0 },
            .sum = cv(o.Ref, s.yr),
            .topk = 1,
            .per_group = 65536,
        };
    } else .{
        .out = cv(o.Ref, s.eout),
        .where = cv(o.Ref, s.plan[3]),
        .weights = cv(o.Ref, s.ones),
        .ids = cv(o.Ref, s.picks),
        .sum = cv(o.Ref, s.yr),
        .topk = sh.topk,
        .per_group = ex.perGroup(call),
    };
    if (j.next_pre != null and j.next_w != null) {
        o.combpostPrenorm(&x.p.fold, e, r, cv(o.Ref, s.sout), cv(o.Ref, s.mout), cv(o.Ref, j.res), cv(o.Ref, j.post), cv(o.Ref, j.comb), cv(o.Ref, j.out), cv(o.Ref, j.next_pre.?), cv(o.Ref, j.next_w.?), cv(o.Ref, s.h), cv(o.Ref, s.hn), cv(o.Ref, s.hq), x.rows, x.c.hidden, x.c.eps);
    } else {
        o.combpost(&x.p.fold, e, r, cv(o.Ref, s.sout), cv(o.Ref, s.mout), cv(o.Ref, j.res), cv(o.Ref, j.post), cv(o.Ref, j.comb), cv(o.Ref, j.out), x.rows, x.c.hidden);
    }
}

/// The shared expert's w1 and w3 on one input without inline LoRA (for wave-concurrent split applyA/applyB).
fn sharedUpBase(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, in: ctx_.Ref) !void {
    const s = x.s;
    const w1 = w.shared[0];
    const w3 = w.shared[2];
    if (w1.w.buf.id != w3.w.buf.id or w1.s.buf.id != w3.s.buf.id) {
        try x.proj(e, in, w1, s.sg, false);
        try x.proj(e, in, w3, s.su, false);
    } else {
        const d = struct {
            fn of(a: ctx_.Ref, b: ctx_.Ref) i64 {
                return @as(i64, @intCast(b.off)) - @as(i64, @intCast(a.off));
            }
        };
        try x.projBatch(e, in, w1, s.sg, false, .{ .n = 2, .ws = d.of(w1.w, w3.w), .ss = d.of(w1.s, w3.s), .ys = d.of(s.sg, s.su) });
    }
}

/// The shared expert's w1 and w3 on one input: one dispatch of two launches when both live in the same buffers.
fn sharedUp(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, in: ctx_.Ref) !void {
    const s = x.s;
    try sharedUpBase(x, e, w, in);
    if (x.lora) |la| if (x.lora_mask != 0) {
        la.apply(&x.p.lora, e, w.layer, .shared_w1, in, s.sg, x.rows, false, x.lora_mask, true);
        la.apply(&x.p.lora, e, w.layer, .shared_w3, in, s.su, x.rows, false, x.lora_mask, true);
    };
}

/// The fused route kernels are compiled with TF_DSV41_TOPK equal to the config's topk.
pub fn checkPlanTopk(topk: u32, compiled_topk: u32) !void {
    if (topk > compiled_topk) return error.BadRouteTopk;
}

test "fused route accepts the published Flash topk and refuses a larger count" {
    const Config = @import("dsv41").config.Config;
    const c: Config = .{};
    try std.testing.expectEqual(@as(u32, 6), c.topk);
    try checkPlanTopk(c.topk, c.topk);
    try checkPlanTopk(c.dspark_topk, c.topk);
    try std.testing.expectError(error.BadRouteTopk, checkPlanTopk(c.topk + 1, c.topk));
    var x: Ctx = undefined;
    x.c = &c;
    try std.testing.expectError(error.BadRouteTopk, encodeWith(&x, undefined, undefined, .{
        .experts = c.experts,
        .topk = c.topk + 1,
        .route = undefined,
        .plan = .{ .id = @ptrFromInt(1) },
    }, undefined, null));
}

test "runsHot skips hot MXFP4 path on static non-DynaMoE or mode=off packs and preserves L0/DynaMoE" {
    const sioq_dynamoe = @import("sioq_dynamoe.zig");
    var x: Ctx = undefined;
    x.dynamoe = null;
    var w: weights.Layer = undefined;
    w.has_pop25_moe = false;
    try std.testing.expect(runsHot(&x, &w));

    var dm: sioq_dynamoe.DynaMoE = undefined;
    dm.has_hi = false;
    dm.mode = .adaptive;
    x.dynamoe = &dm;
    w.has_pop25_moe = true;
    try std.testing.expect(!runsHot(&x, &w));

    dm.has_hi = true;
    dm.mode = .off;
    try std.testing.expect(!runsHot(&x, &w));

    dm.mode = .static;
    try std.testing.expect(runsHot(&x, &w));

    dm.mode = .adaptive;
    try std.testing.expect(runsHot(&x, &w));
}
