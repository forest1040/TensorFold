//! The release MoE as calls (D§5.3): route, FFN-input round trip, MXFP4 routed experts, FP8 shared expert, combine.

const std = @import("std");
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const rd = @import("release_dense.zig");
const wide = @import("block_wide.zig");
const partition = @import("partition.zig");
const Arg = calls.Arg;
const Dt = calls.Dt;
const E = block.Emitter;

/// The reference's routing-weight denominator guard: weights are s / (sum(s) + 1e-20), then x routed_scale.
pub const route_eps: f64 = 1e-20;
/// Rows a route launch takes (its 128 row-tile counters at 16 rows a tile).
const route_rows: i64 = 2048;

var cached_shared_branch: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var cached_shared_branch_max_rows: std.atomic.Value(i64) = std.atomic.Value(i64).init(-1);

/// `TF_DSV41_SHARED_BRANCH`: run shared_expert concurrently with routed MoE on the side stream when branching (default ON; =0 to disable).
pub fn sharedBranchEnabled() bool {
    const cur = cached_shared_branch.load(.acquire);
    if (cur != 0) return cur == 2;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DSV41_SHARED_BRANCH")) |s| std.mem.span(s) else null;
    const on = if (raw) |txt| blk: {
        const trimmed = std.mem.trim(u8, txt, " \t\r\n");
        if (trimmed.len == 0) break :blk true;
        break :blk !(std.mem.eql(u8, trimmed, "0") or
            std.ascii.eqlIgnoreCase(trimmed, "false") or
            std.ascii.eqlIgnoreCase(trimmed, "no") or
            std.ascii.eqlIgnoreCase(trimmed, "off"));
    } else true;
    cached_shared_branch.store(if (on) 2 else 1, .release);
    return on;
}

/// `TF_DSV41_SHARED_BRANCH_MAX_ROWS`: max decode rows for side-stream shared_expert overlap (default 32; 0 disables, 1..64).
/// Covers c=1..c=4 (n_rows <= 24) decode windows on GB10 so shared_expert overlaps routed MoE.
pub fn sharedBranchMaxRows() i64 {
    const cur = cached_shared_branch_max_rows.load(.acquire);
    if (cur >= 0) return cur;
    const raw: ?[]const u8 = if (std.c.getenv("TF_DSV41_SHARED_BRANCH_MAX_ROWS")) |s| std.mem.span(s) else null;
    const parsed: i64 = if (raw) |txt| blk: {
        const v = std.fmt.parseInt(i64, std.mem.trim(u8, txt, " \t\r\n"), 10) catch break :blk 32;
        break :blk if (v >= 0 and v <= 64) v else 32;
    } else 32;
    cached_shared_branch_max_rows.store(parsed, .release);
    return parsed;
}

fn takesBf16Input(f: rd.Form) bool {
    return f == .int8_g32 or f == .bf16 or f == .hi6_lut64 or f == .hi6_lut64_h128;
}

fn emitShared(e: *E, L: u32, n: i64, D: i64, I: i64, x: Arg, xq: rd.Operands) !Arg {
    const sh = try e.fmt("L{d}.moe.shared.0", .{L});
    const g = try e.buf("L.rel.sg", .{}, .bf16, &.{ n, I });
    const u = try e.buf("L.rel.su", .{}, .bf16, &.{ n, I });
    const w1 = try e.fmt("{s}.w1", .{sh});
    const w3 = try e.fmt("{s}.w3", .{sh});
    const f1 = try rd.formOf(e, w1);
    try rd.project(e, w1, f1, if (takesBf16Input(f1)) .{ .bf16 = x } else .{ .fp8 = xq }, n, D, I, g, 0);
    if (e.o.has_lora and e.cfg.isBackbone(L)) {
        try e.glue("lora_apply", &.{ x, g, .{ .i = L }, .{ .i = @backingInt(@import("cuda_lora.zig").Slot.shared_w1) }, .{ .i = n }, .{ .i = 0 } });
    }
    const f3 = try rd.formOf(e, w3);
    try rd.project(e, w3, f3, if (takesBf16Input(f3)) .{ .bf16 = x } else .{ .fp8 = xq }, n, D, I, u, 0);
    if (e.o.has_lora and e.cfg.isBackbone(L)) {
        try e.glue("lora_apply", &.{ x, u, .{ .i = L }, .{ .i = @backingInt(@import("cuda_lora.zig").Slot.shared_w3) }, .{ .i = n }, .{ .i = 0 } });
    }
    const sq = try e.buf("L.rel.sq", .{}, .u8, &.{ n, I });
    const ss = try e.buf("L.rel.sqs", .{}, .u8, &.{ n, @divExact(I, 32) });
    const shared = try e.buf("L.rel.sy", .{}, .bf16, &.{ n, D });
    const w2 = try e.fmt("{s}.w2", .{sh});
    const f2 = try rd.formOf(e, w2);
    if (takesBf16Input(f2)) {
        const sv = try e.buf("L.rel.sv", .{}, .bf16, &.{ n, I });
        try e.ext(rd.ext ++ ".swiglu_bf16", &.{ g, u, sq, ss, sv });
        try rd.project(e, w2, f2, .{ .bf16 = sv }, n, I, D, shared, 0);
    } else {
        try e.ext(rd.ext ++ ".swiglu", &.{ g, u, sq, ss });
        try rd.project(e, w2, f2, .{ .fp8 = .{ .codes = sq, .scales = ss } }, n, I, D, shared, 0);
    }
    if (e.o.has_lora and e.cfg.isBackbone(L)) {
        try e.glue("lora_apply_fp8", &.{ sq, ss, shared, .{ .i = L }, .{ .i = @backingInt(@import("cuda_lora.zig").Slot.shared_w2) }, .{ .i = n }, .{ .i = 0 } });
    }
    return shared;
}

fn rowsOf(e: *E, x: Arg, dt: Dt, a: i64, rows: i64, cols: i64) !Arg {
    if (a == 0 and rows == x.t.shape[0]) return x;
    return e.view(x.t.role, dt, &.{ rows, cols }, &.{ cols, 1 }, x.t.offset + a * cols * @as(i64, @intCast(@import("buffers.zig").dtSize(dt))));
}

/// The rank's slot of every expert id of a layer with `count` experts (-1 for ids it does not hold), built at boot.
pub fn slotRole(e: *E, count: i64) !Arg {
    return e.buf("s.rel.slot_of{d}", .{count}, .i32, &.{count});
}

/// The rank's Expert-Parallel slot table for SiOQ v0.9.3 backbone routed experts (`[ep_lo..ep_lo+held)` -> `0..held-1`, else -1).
pub fn epSlotRole(e: *E, count: i64) !Arg {
    return e.buf("s.rel.ep_slot_of{d}", .{count}, .i32, &.{count});
}

/// Block L's MoE over `n` FFN-normed rows `x` into `out` [n, D] (bf16 / fp32), rank-local, before the exchange.
pub fn body(e: *E, L: u32, n: i64, x: Arg, comptime bias: []const u8, out: Arg) !void {
    return bodyImpl(e, null, 0, L, n, x, bias, out);
}

/// Prefill entry point supporting `TF_DSV41_PF_OVERLAP` row-piece L2-strip shared+combine+exchange overlap.
pub fn bodyPrefill(s: *@import("block_prefill.zig").Seg, L: u32, n: i64, x: Arg, comptime bias: []const u8, out: Arg, seg_rows: i64) !void {
    return bodyImpl(s.e, s, seg_rows, L, n, x, bias, out);
}

fn bodyImpl(e: *E, seg: ?*@import("block_prefill.zig").Seg, seg_rows: i64, L: u32, n: i64, x: Arg, comptime bias: []const u8, out: Arg) !void {
    const D: i64 = e.cfg.hidden;
    const ex = e.cfg.expertsOf(L);
    const topk: i64 = ex.topk;
    const count: i64 = ex.count;
    const use_sioq = if (e.cfg.isBackbone(L)) e.o.sioq_moe else e.o.mtp_sioq_moe;
    const held: i64 = if (use_sioq) @divExact(count, e.o.world) else count;
    const I: i64 = (try partition.expertShare(e.cfg, e.o.rank, e.o.world)).len;
    const I_routed: i64 = if (use_sioq) e.cfg.expert_width else I;
    const P = n * topk;
    // P4 Lever 4C: when side-stream branching is active on low-row decode (n <= SHARED_BRANCH_MAX_ROWS),
    // run actq on main, fork shared_expert onto the side stream concurrently with routed MoE on main,
    // and join right before combine. NEVER serialize shared-before-routed!
    // Guard against tfq6_moe (which returns early before join) and backbone LoRA (which shares cuda_lora mid scratch).
    const use_branch = sharedBranchEnabled() and n <= sharedBranchMaxRows() and e.branching() and !e.br_side and e.marks == null and e.cfg.shared_experts > 0 and !(e.o.tfq6_moe and e.cfg.isBackbone(L)) and !(e.o.has_lora and e.cfg.isBackbone(L));
    var xq: rd.Operands = undefined;
    var shared: Arg = try e.empty(.bf16);
    if (use_branch) {
        xq = try rd.actq(e, "moe", 0, x, n, D);
        e.fork();
        shared = try emitShared(e, L, n, D, I, x, xq);
        e.onMain();
    }
    // route: ids and FP32 weights [n, topk], no kit rounding and no shared slot (the shared expert runs dense)
    const pick = try e.buf("L.rel.pick", .{}, .i32, &.{ n, topk });
    const wts = try e.buf("L.rel.wts", .{}, .f32, &.{ n, topk });
    const logits = try e.buf("L.logits", .{}, .f32, &.{ n, count });
    const gate = try e.weight("L{d}.moe.gate", .{L}, .bf16, &.{ count, D });
    const b = try e.weight("L{d}.moe." ++ bias, .{L}, .f32, &.{count});
    const pf_mod = @import("block_prefill.zig");
    const chunk: i64 = if (e.o.rg_tc) pf_mod.router_tc_chunk else route_rows;
    var c0: i64 = 0;
    while (c0 < n) : (c0 += chunk) {
        const m = @min(chunk, n - c0);
        const rc: [3]i64 = if (e.o.batch_invariant) @import("batch_invariance.zig").routerCfg(m, true) else if (e.o.rg_tc and m >= pf_mod.rg_tc_rows) .{ pf_mod.rg_tc_rows, 8, 2 } else wide.routerCfg(m);
        try e.ext("tf_dsv41_router_gemv_v2.route", &.{
            try rowsOf(e, x, .bf16, c0, m, D),             gate,                                  b,
            try rowsOf(e, pick, .i32, c0, m, topk),        try rowsOf(e, wts, .f32, c0, m, topk), try rowsOf(e, logits, .f32, c0, m, count),
            try e.buf("s.router.cnt", .{}, .i32, &.{128}), .{ .i = topk },                        .{ .i = topk },
            .{ .f = E.dec(e.cfg.routed_scale) },           .{ .i = rc[0] },                       .{ .i = rc[1] },
            .{ .i = rc[2] },                               .{ .b = true },                        .{ .b = false },
            try e.empty(.i32),                             try e.empty(.i32),                     try e.t(.empty, .i32, &.{ 0, 1 }),
            .{ .i = 0 },                                   .{ .b = false },
            .{ .list = if (e.o.tfq6_moe and e.cfg.isBackbone(L) and e.o.expert_topp != null) try e.a.dupe(Arg, &.{
                .{ .f = 0.0 }, .{ .f = e.o.expert_topp.? }, .{ .f = E.dec(e.cfg.routed_scale) }, .{ .i = 3 }, .{ .i = 0 }, .{ .i = count }, .{ .i = 0 },
            }) else &.{} },
            .{ .f = route_eps },
        });
    }
    if (e.o.tfq6_moe and e.cfg.isBackbone(L)) {
        if (e.cfg.shared_experts > 0) {
            const sh = try e.fmt("L{d}.moe.shared.0", .{L});
            const g = try e.buf("L.rel.sg", .{}, .bf16, &.{ n, I });
            const u = try e.buf("L.rel.su", .{}, .bf16, &.{ n, I });
            try rd.fused(e, "moe", &.{
                .{ .w = try e.fmt("{s}.w1", .{sh}), .x = x, .y = g, .k = @intCast(D), .n = @intCast(I) },
                .{ .w = try e.fmt("{s}.w3", .{sh}), .x = x, .y = u, .k = @intCast(D), .n = @intCast(I) },
            });
            const sq = try e.buf("L.rel.sq", .{}, .u8, &.{ n, I });
            const ss = try e.buf("L.rel.sqs", .{}, .u8, &.{ n, @divExact(I, 32) });
            try e.ext(rd.ext ++ ".swiglu", &.{ g, u, sq, ss });
            shared = try e.buf("L.rel.sy", .{}, .bf16, &.{ n, D });
            const w2 = try e.fmt("{s}.w2", .{sh});
            try rd.project(e, w2, try rd.formOf(e, w2), .{ .fp8 = .{ .codes = sq, .scales = ss } }, n, I, D, shared, 0);
        }
        const ey = try e.buf("L.rel.ypart", .{}, .bf16, &.{ P, D });
        try e.ext(rd.ext ++ ".tfq6_moe", &.{ x, pick, wts, ey, shared, out, .{ .i = L } });
        return;
    }
    // the FFN input's round trip, read by the routed (MXFP4/hot) and the shared experts
    if (!use_branch) xq = try rd.actq(e, "moe", 0, x, n, D);
    // grouping: pairs (row, k) bucketed by the rank's slot, ascending (slot, row, k)
    const offs = try e.buf("L.rel.offs", .{}, .i32, &.{held + 1});
    const pair_tok = try e.buf("L.rel.pair_tok", .{}, .i32, &.{P});
    const pair_of = try e.buf("L.rel.pair_of", .{}, .i32, &.{ n, topk });
    const active = try e.buf("L.rel.active", .{}, .i32, &.{held + 1});
    const nactive = try e.buf("L.rel.nactive", .{}, .i32, &.{1});
    try e.ext(rd.ext ++ ".group", &.{ pick, if (use_sioq) try epSlotRole(e, count) else try slotRole(e, count), offs, pair_tok, pair_of, active, nactive });
    const part = try e.buf("L.rel.ypart", .{}, .bf16, &.{ P, D });
    if (use_sioq) {
        // SiOQ v0.9.3 EP routed experts (cold CPT-I8 CurveTQ + optional hot DynaMoE MXFP4) at full inter width
        const hq = try e.buf("L.rel.hq", .{}, .u8, &.{ P, I_routed });
        const hs = try e.buf("L.rel.hqs", .{}, .u8, &.{ P, @divExact(I_routed, 32) });
        const act_cold = try e.buf("L.rel.sioq_act", .{}, .bf16, &.{ P, I_routed });
        try e.glue("sioq_moe", &.{
            .{ .i = L }, x, xq.codes, xq.scales, wts, pair_tok, offs, active, nactive, hq, hs, act_cold, part,
        });
    } else {
        // gate / up of every pair, the epilogue and the round trip of v: the pairs' w2 operands
        const hq = try e.buf("L.rel.hq", .{}, .u8, &.{ P, I });
        const hs = try e.buf("L.rel.hqs", .{}, .u8, &.{ P, @divExact(I, 32) });
        try e.ext(rd.ext ++ ".gateup", &.{
            xq.codes,                                                                 xq.scales,
            try e.weight("L{d}.moe.w1.w", .{L}, .u8, &.{ held, I, @divExact(D, 2) }), try e.weight("L{d}.moe.w1.s", .{L}, .u8, &.{ held, I, @divExact(D, 32) }),
            try e.weight("L{d}.moe.w3.w", .{L}, .u8, &.{ held, I, @divExact(D, 2) }), try e.weight("L{d}.moe.w3.s", .{L}, .u8, &.{ held, I, @divExact(D, 32) }),
            wts,                                                                      pair_tok,
            offs,                                                                     active,
            nactive,                                                                  hq,
            hs,
        });
        // down: each pair's bf16 partial over the rank's columns of the expert width
        try e.ext(rd.ext ++ ".down", &.{
            hq,                                                                       hs,
            try e.weight("L{d}.moe.w2.w", .{L}, .u8, &.{ held, D, @divExact(I, 2) }), try e.weight("L{d}.moe.w2.s", .{L}, .u8, &.{ held, D, @divExact(I, 32) }),
            offs,                                                                     active,
            nactive,                                                                  part,
        });
        if (e.o.has_lora and e.cfg.isBackbone(L)) {
            try e.glue("lora_expert_bank", &.{ hq, hs, pair_tok, pick, part, .{ .i = L }, .{ .i = P }, .{ .i = topk } });
        }
    }
    if (seg) |s| {
        const k: i64 = if (!use_branch and !(e.o.has_lora and e.cfg.isBackbone(L)) and e.cfg.shared_experts > 0 and n == seg_rows and out.t.role == .buf and std.mem.eql(u8, out.t.role.buf, "L.moe16")) s.pieces() else 1;
        if (k > 1) {
            const Seg = @import("block_prefill.zig").Seg;
            const gath = try s.recv("moe");
            var p: i64 = 0;
            while (p < k) : (p += 1) {
                const r = Seg.pieceAt(n, k, p);
                const m = r[1] - r[0];
                e.n = m;
                const x_piece = try rowsOf(e, x, .bf16, r[0], m, D);
                const xq_piece: rd.Operands = .{
                    .codes = try rowsOf(e, xq.codes, .u8, r[0], m, D),
                    .scales = try rowsOf(e, xq.scales, .u8, r[0], m, @divExact(D, 32)),
                };
                const sh_piece = try emitShared(e, L, m, D, I, x_piece, xq_piece);
                try e.ext(rd.ext ++ ".combine", &.{
                    part,
                    try rowsOf(e, pair_of, .i32, r[0], m, topk),
                    sh_piece,
                    try rowsOf(e, out, out.t.dt, r[0], m, D),
                    .{ .i = 0 },
                });
                e.n = n;
                try s.sendPiece(out, gath, r[0], m, p, k);
            }
            s.sent_moe = true;
            return;
        }
    }
    if (use_branch) {
        e.join();
    } else if (e.cfg.shared_experts > 0) {
        // P3 Step 2: L2-resident row-strip shared_expert + combine (no NCCL split, 0-ULP exact).
        const strip = e.o.prefill_l2_strip;
        if (seg != null and strip > 0 and n > strip and !(e.o.has_lora and e.cfg.isBackbone(L))) {
            defer e.n = n;
            var r0: i64 = 0;
            while (r0 < n) : (r0 += strip) {
                const m = @min(strip, n - r0);
                e.n = m;
                const x_piece = try rowsOf(e, x, .bf16, r0, m, D);
                const xq_piece: rd.Operands = .{
                    .codes = try rowsOf(e, xq.codes, .u8, r0, m, D),
                    .scales = try rowsOf(e, xq.scales, .u8, r0, m, @divExact(D, 32)),
                };
                const sh_piece = try emitShared(e, L, m, D, I, x_piece, xq_piece);
                try e.ext(rd.ext ++ ".combine", &.{
                    part,
                    try rowsOf(e, pair_of, .i32, r0, m, topk),
                    sh_piece,
                    try rowsOf(e, out, out.t.dt, r0, m, D),
                    .{ .i = 0 },
                });
            }
            return;
        }
        // the shared expert: w1 / w3 FP8 on the same round trip, SwiGLU and its round trip, w2 (bf16 partial)
        shared = try emitShared(e, L, n, D, I, x, xq);
    }
    // per row: its top-k partials in rank order into one FP32 sum, then the shared partial; out bf16 or fp32
    try e.ext(rd.ext ++ ".combine", &.{ part, pair_of, shared, out, .{ .i = 0 } });
}

const testing = std.testing;

test "the release MoE: route without kit or shared slot, one round trip, routed MXFP4 and shared FP8, combine" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    var w: block.Widths = .{};
    const L: u32 = 3;
    inline for (.{ "w1", "w2", "w3" }) |p| try w.release.put(a, "L3.moe.shared.0." ++ p, .fp8);
    var e: E = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .world = 4 }, .n = 5, .start = 0 };
    const x = try e.buf("w.out", .{}, .bf16, &.{ 5, cfg.hidden });
    const out = try e.buf("L.moe", .{}, .f32, &.{ 5, cfg.hidden });
    try body(&e, L, 5, x, "bias", out);
    var names: std.ArrayList([]const u8) = .empty;
    for (e.out.items) |c| try names.append(a, c.name);
    const want = [_][]const u8{
        "tf_dsv41_router_gemv_v2.route", rd.ext ++ ".actq", rd.ext ++ ".group",  rd.ext ++ ".gateup", rd.ext ++ ".down",
        rd.ext ++ ".fp8",                rd.ext ++ ".fp8",  rd.ext ++ ".swiglu", rd.ext ++ ".fp8",    rd.ext ++ ".combine",
    };
    try testing.expectEqual(want.len, names.items.len);
    for (want, names.items) |x_, y| try testing.expectEqualStrings(x_, y);
    const route = e.out.items[0].args;
    try testing.expectEqual(false, route[14].arg.b); // kit off: FP32 weights
    try testing.expectEqual(@as(i64, 6), route[8].arg.i); // slots = top-k, no shared slot
    try testing.expectEqual(route_eps, route[21].arg.f);
    // the shared experts read the routed experts' round trip, and the combine writes the fp32 L.moe
    try testing.expectEqualStrings("L.moe.q0", e.out.items[5].args[0].arg.t.role.buf);
    try testing.expectEqualStrings("L.moe.q0", e.out.items[3].args[0].arg.t.role.buf);
    try testing.expectEqualStrings("L.moe", e.out.items[9].args[3].arg.t.role.buf);
    try testing.expectEqualStrings("L.rel.sy", e.out.items[9].args[2].arg.t.role.buf);
}

test "SiOQ v0.9.3 TP2 EP MoE: backbone routes 192 EP slots to glue.sioq_moe at full width, MTP stays lossless MXFP4" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    var w: block.Widths = .{};
    inline for (.{ "w1", "w2", "w3" }) |p| {
        try w.release.put(a, "L3.moe.shared.0." ++ p, .fp8);
        try w.release.put(a, "L40.moe.shared.0." ++ p, .fp8);
    }
    // Backbone layer L=3 at TP2 with sioq_moe=true -> EP 192 slots + glue.sioq_moe + shared FP8 (width 1152)
    var e: E = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .sioq_moe = true, .world = 2, .rank = 1 }, .n = 4, .start = 0 };
    try body(&e, 3, 4, try e.buf("w.out", .{}, .bf16, &.{ 4, cfg.hidden }), "bias", try e.buf("L.moe", .{}, .f32, &.{ 4, cfg.hidden }));
    try testing.expectEqualStrings("s.rel.ep_slot_of384", e.out.items[2].args[1].arg.t.role.buf);
    try testing.expectEqual(@as(i64, 193), e.out.items[2].args[2].arg.t.shape[0]);
    try testing.expectEqualStrings("glue.sioq_moe", e.out.items[3].name);
    try testing.expectEqual(@as(i64, cfg.expert_width), e.out.items[3].args[11].arg.t.shape[1]); // full inter=2304
    // DSpark MTP layer L=40 without mtp_sioq_moe -> still lossless MXFP4 (gateup + down) with s.rel.slot_of128
    var e_mtp: E = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .sioq_moe = true, .world = 2, .rank = 1 }, .n = 4, .start = 0 };
    try body(&e_mtp, 40, 4, try e_mtp.buf("w.out", .{}, .bf16, &.{ 4, cfg.hidden }), "bias", try e_mtp.buf("L.moe", .{}, .f32, &.{ 4, cfg.hidden }));
    try testing.expectEqualStrings("s.rel.slot_of128", e_mtp.out.items[2].args[1].arg.t.role.buf);
    try testing.expectEqualStrings(rd.ext ++ ".gateup", e_mtp.out.items[3].name);
    try testing.expectEqualStrings(rd.ext ++ ".down", e_mtp.out.items[4].name);
    // DSpark MTP layer L=40 with mtp_sioq_moe=true -> routes through s.rel.ep_slot_of128 + glue.sioq_moe
    var e_mtp_sioq: E = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .sioq_moe = true, .mtp_sioq_moe = true, .world = 1, .rank = 0 }, .n = 4, .start = 0 };
    try body(&e_mtp_sioq, 40, 4, try e_mtp_sioq.buf("w.out", .{}, .bf16, &.{ 4, cfg.hidden }), "bias", try e_mtp_sioq.buf("L.moe", .{}, .f32, &.{ 4, cfg.hidden }));
    try testing.expectEqualStrings("s.rel.ep_slot_of128", e_mtp_sioq.out.items[2].args[1].arg.t.role.buf);
    try testing.expectEqualStrings("glue.sioq_moe", e_mtp_sioq.out.items[3].name);
}

test "P13 CUDA MoE LoRA hooks: backbone emits shared w1/w3/w2 + routed _ExpertLoRABank; base & MTP emit 0 LoRA calls" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    var w: block.Widths = .{};
    inline for (.{ "w1", "w2", "w3" }) |p| {
        try w.release.put(a, "L3.moe.shared.0." ++ p, .fp8);
        try w.release.put(a, "L40.moe.shared.0." ++ p, .fp8);
    }

    var e_lora: E = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .has_lora = true, .world = 2, .rank = 0 }, .n = 4, .start = 0 };
    try body(&e_lora, 3, 4, try e_lora.buf("w.out", .{}, .bf16, &.{ 4, cfg.hidden }), "bias", try e_lora.buf("L.moe", .{}, .f32, &.{ 4, cfg.hidden }));
    var n_dense: usize = 0;
    var n_fp8: usize = 0;
    var n_bank: usize = 0;
    for (e_lora.out.items) |c| {
        if (std.mem.eql(u8, c.name, "glue.lora_apply")) n_dense += 1;
        if (std.mem.eql(u8, c.name, "glue.lora_apply_fp8")) n_fp8 += 1;
        if (std.mem.eql(u8, c.name, "glue.lora_expert_bank")) n_bank += 1;
    }
    try testing.expectEqual(@as(usize, 2), n_dense); // shared_w1 + shared_w3
    try testing.expectEqual(@as(usize, 1), n_fp8); // shared_w2
    try testing.expectEqual(@as(usize, 1), n_bank); // routed _ExpertLoRABank

    // MTP layer L=40 never emits LoRA even with has_lora = true.
    var e_mtp: E = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .format = .release_fp8, .has_lora = true, .world = 2, .rank = 0 }, .n = 4, .start = 0 };
    try body(&e_mtp, 40, 4, try e_mtp.buf("w.out", .{}, .bf16, &.{ 4, cfg.hidden }), "bias", try e_mtp.buf("L.moe", .{}, .f32, &.{ 4, cfg.hidden }));
    for (e_mtp.out.items) |c| {
        try testing.expect(!std.mem.startsWith(u8, c.name, "glue.lora_"));
    }
}

test "P4 Lever 4C: side-stream shared_expert runs concurrently with routed MoE and shares only read-only actq inputs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: @import("config.zig").Config = .{};
    var w: block.Widths = .{};
    inline for (.{ "w1", "w2", "w3" }) |p| try w.release.put(a, "L3.moe.shared.0." ++ p, .fp8);
    var e: E = .{
        .a = a,
        .cfg = &cfg,
        .w = &w,
        .o = .{ .format = .release_fp8, .sioq_moe = true, .world = 2, .rank = 0, .branches = true, .branch_rows = 64 },
        .n = 4,
        .start = 0,
    };
    try body(&e, 3, 4, try e.buf("w.out", .{}, .bf16, &.{ 4, cfg.hidden }), "bias", try e.buf("L.moe", .{}, .f32, &.{ 4, cfg.hidden }));
    const cs = e.out.items;
    // actq on main, then fork 4 shared ops on side, then 3 routed ops on main, then join on combine
    try testing.expectEqualStrings(rd.ext ++ ".actq", cs[0].name);
    try testing.expect(!cs[0].side and !cs[0].fork);
    try testing.expect(cs[1].fork and cs[1].side);
    try testing.expect(cs[2].side and cs[3].side and cs[4].side);
    try testing.expect(!cs[5].side and std.mem.eql(u8, "tf_dsv41_router_gemv_v2.route", cs[5].name));
    try testing.expect(cs[cs.len - 1].join and std.mem.eql(u8, rd.ext ++ ".combine", cs[cs.len - 1].name));
    // Verify only read-only actq outputs are shared across the fork region
    const shared_roles = try @import("branches.zig").shared(a, cs);
    for (shared_roles) |role| {
        const ok = std.mem.eql(u8, role, "L.moe.q0") or std.mem.eql(u8, role, "L.moe.qs0");
        try testing.expect(ok);
    }
}
