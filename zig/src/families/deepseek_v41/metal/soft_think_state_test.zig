//! LatentLoop slot state without a device: forced tokens, tree and long windows, the draft gate, early exit, knobs.
const std = @import("std");
const host = @import("dsv41");
const soft = @import("soft_think.zig");

const Config = host.config.Config;
const testing = std.testing;
const c: Config = .{};

/// `n` rows of flat logits.
fn flat(n: usize) ![]f32 {
    const lg = try testing.allocator.alloc(f32, n * @as(usize, c.vocab));
    @memset(lg, 0.0);
    return lg;
}

fn runtime(mode: soft.SwitchMode) soft.Runtime {
    return .{ .cfg = .{ .enabled = true, .mode = mode } };
}

/// A slot whose prompt ended in `<think>` and chose `choice`.
fn thinking(rt: *soft.Runtime, lg: []const f32, choice: u32) soft.SlotState {
    var ss: soft.SlotState = .{};
    rt.beginPrompt(&ss);
    rt.observePromptEnd(&ss, 0, &c, undefined, &.{ c.bos, c.user, 100, c.assistant, c.think_open }, lg[0..c.vocab], choice);
    return ss;
}

/// A chain window whose rows chose `choices`; their final choices (the early exit's in them).
fn window(rt: *soft.Runtime, ss: *soft.SlotState, toks: []const u32, lg: []const f32, choices: []const u32) [soft.max_rows]u32 {
    var out: [soft.max_rows]u32 = undefined;
    @memcpy(out[0..choices.len], choices);
    rt.observeWindowSegment(ss, 0, &c, undefined, toks, lg, &.{}, out[0..choices.len]);
    return out;
}

test "soft_think state: a think_close the engine forces ends thinking; the choice it replaced does not go on" {
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = runtime(.segment);
    var ss = thinking(&rt, lg, 50);
    try testing.expect(ss.next.on and ss.pending.mode != 0 and ss.pending.rep_id == 50);
    // the budget's close, one token a window, while the target keeps choosing its own next thought
    _ = window(&rt, &ss, &.{201}, lg, &.{60});
    try testing.expect(ss.next.on);
    _ = window(&rt, &ss, &.{c.think_close}, lg, &.{61});
    try testing.expect(!ss.kept.on and !ss.next.on and ss.pending.mode == 0);
    try testing.expect(!ss.shouldSkipDraft(&c, null) and ss.armAllowed());
    _ = window(&rt, &ss, &.{201}, lg, &.{62});
    try testing.expect(!ss.next.on and ss.pending.mode == 0);
    try testing.expectEqual(@as(u32, 1), ss.kept.steps);
}

test "soft_think state: a choice of think_close the engine replaces leaves the slot thinking" {
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = runtime(.segment);
    var ss = thinking(&rt, lg, c.think_close);
    try testing.expect(!ss.next.on);
    _ = window(&rt, &ss, &.{201}, lg, &.{60});
    try testing.expect(ss.kept.on and ss.next.on and ss.pending.rep_id == 60);
}

test "soft_think state: a tree window kept after think_close stays out of thinking" {
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = runtime(.segment);
    var ss = thinking(&rt, lg, 50);
    _ = window(&rt, &ss, &.{50}, lg, &.{c.think_close});
    rt.keepTo(&ss, &c, 0);
    try testing.expect(!ss.next.on);
    // think_close, a main chain of two rows and a sibling of its first; the kept path is the sibling's
    ss.beginWindow(&c, &.{ c.think_close, 70, 71, 72 }, &.{ -1, 0, 1, 0 });
    for ([_]u32{ 72, 80, 81, 82 }, 0..) |ch, r| rt.observeRow(&ss, 0, &c, undefined, r, lg, ch);
    for ([_]usize{ 2, 3 }) |last| {
        rt.keepTo(&ss, &c, last);
        try testing.expect(!ss.kept.on and !ss.next.on and ss.pending.mode == 0);
    }
}

test "soft_think state: a tree's kept branch gives the state and mixture of its own rows" {
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = runtime(.dynamic);
    var ss = thinking(&rt, lg, 50);
    // row 1 closes thinking on the main chain; rows 3 and 4 are a branch that goes on
    ss.beginWindow(&c, &.{ 50, c.think_close, 71, 72, 73 }, &.{ -1, 0, 1, 0, 3 });
    for ([_]u32{ 72, 80, 81, 73, 83 }, 0..) |ch, r| rt.observeRow(&ss, 0, &c, undefined, r, lg, ch);
    try testing.expect(!ss.shouldSkipDraft(&c, 2) and ss.shouldSkipDraft(&c, 4));
    rt.keepTo(&ss, &c, 2);
    try testing.expect(!ss.next.on and ss.pending.mode == 0);
    rt.keepTo(&ss, &c, 4);
    try testing.expect(ss.next.on and ss.pending.mode != 0 and ss.pending.rep_id == 83);
    try testing.expectEqual(soft.Think{ .on = true, .steps = 3 }, ss.kept);
}

test "soft_think state: a window as wide as a launch takes fits a slot, and keeps any prefix" {
    const n = soft.max_rows;
    const lg = try flat(n);
    defer testing.allocator.free(lg);
    var rt = runtime(.dynamic);
    var ss = thinking(&rt, lg, 50);
    var toks: [n]u32 = undefined;
    var picks: [n]u32 = undefined;
    for (&toks, &picks, 0..) |*t, *p, r| {
        t.* = @intCast(50 + r);
        p.* = @intCast(51 + r);
    }
    _ = window(&rt, &ss, &toks, lg, &picks);
    try testing.expectEqual(picks[n - 1], ss.pending.rep_id);
    rt.keepTo(&ss, &c, 39);
    try testing.expectEqual(picks[39], ss.pending.rep_id);
    try testing.expectEqual(@as(u32, 40), ss.kept.steps);
}

/// Rows of logits: `top` leads, `drawn` is what sampling took, `</think>` sits `gap` under the top.
fn scored(lg: []f32, row: usize, top: u32, drawn: u32, gap: f32) void {
    const at = lg[row * @as(usize, c.vocab) ..][0..c.vocab];
    at[top] = 20.0;
    at[drawn] = @max(at[drawn], 10.5);
    at[c.think_close] = 20.0 - gap;
}

fn closing(gap: f32, min_steps: u32) soft.Runtime {
    return .{ .cfg = .{ .enabled = true, .close_gap = gap, .close_min_steps = min_steps } };
}

test "soft_think early exit: the gap is to the best logit, not to the token sampling drew" {
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = closing(1.0, 0);
    var ss = thinking(&rt, lg, 50);
    scored(lg, 0, 300, 301, 10.0); // the draw is 0.5 over </think>, the best is 10 over it
    try testing.expectEqual(@as(u32, 301), window(&rt, &ss, &.{50}, lg, &.{301})[0]);
    try testing.expect(ss.next.on);
    ss = thinking(&rt, lg, 50);
    scored(lg, 0, 300, 301, 0.75);
    for ([_]u32{ 300, 301 }) |choice| {
        var at = ss;
        try testing.expectEqual(c.think_close, window(&rt, &at, &.{50}, lg, &.{choice})[0]);
        try testing.expect(!at.next.on and at.pending.mode == 0);
    }
    // a structured reply's mask: a best token it forbids does not count, and a forbidden </think> is never chosen
    scored(lg, 0, 300, 301, 10.0);
    const mask = try testing.allocator.alloc(u32, (c.vocab + 31) / 32);
    defer testing.allocator.free(mask);
    @memset(mask, std.math.maxInt(u32));
    mask[300 / 32] &= ~(@as(u32, 1) << (300 % 32));
    try testing.expectEqual(c.think_close, ss.earlyClose(&c, 0, lg, mask, 301));
    mask[c.think_close / 32] &= ~(@as(u32, 1) << @intCast(c.think_close % 32));
    try testing.expectEqual(@as(u32, 301), ss.earlyClose(&c, 0, lg, mask, 301));
}

test "soft_think early exit: a window's rows leave thinking as the same rows run one at a time" {
    const V: usize = c.vocab;
    const lg = try flat(6);
    defer testing.allocator.free(lg);
    const toks = [_]u32{ 50, 51, 52, c.think_close, 54, 55 };
    const picks = [_]u32{ 51, 52, 53, 54, 55, 56 };
    for (picks, 0..) |p, r| scored(lg, r, p, p, 0.5);
    var rt = closing(1.0, 3);
    var ss = thinking(&rt, lg, 50);
    const got = window(&rt, &ss, &toks, lg, &picks);
    // three steps in at row 2; thinking is over from row 3 on
    try testing.expectEqualSlices(u32, &.{ 51, 52, c.think_close, 54, 55, 56 }, got[0..6]);
    var one = thinking(&rt, lg, 50);
    for (toks, picks, got[0..6], 0..) |tok, p, want, r|
        try testing.expectEqual(want, window(&rt, &one, &.{tok}, lg[r * V ..][0..V], &.{p})[0]);
    try testing.expectEqual(ss.kept, one.kept);
}

test "soft_think state: a row that chose a mixed token stops the drafts after it; the others do not" {
    const lg = try flat(4);
    defer testing.allocator.free(lg);
    var rt = runtime(.segment);
    var ss = thinking(&rt, lg, 50);
    _ = window(&rt, &ss, &.{ 50, 51, c.think_close, 53 }, lg, &.{ 51, c.think_close, 53, 54 });
    var stops: [4]bool = @splat(false);
    ss.markStops(&stops);
    try testing.expectEqualSlices(bool, &.{ true, false, false, false }, &stops);
    ss.markStops(&.{}); // a caller that takes none
    var off: soft.SlotState = .{};
    stops = @splat(false);
    off.markStops(&stops);
    try testing.expectEqualSlices(bool, &.{ false, false, false, false }, &stops);
}

/// Row `r` of `lg` gives `first` the weight `p` of a two-token mixture and `second` the rest.
fn pair(lg: []f32, r: usize, first: u32, second: u32, p: f32) void {
    const row = lg[r * c.vocab ..][0..c.vocab];
    row[first] = 50.0;
    row[second] = 50.0 + @log((1.0 - p) / p);
}

test "soft_think speculative: a row that ran discrete is kept while the target's mixture is near its token" {
    const lg = try flat(4);
    defer testing.allocator.free(lg);
    pair(lg, 0, 51, 90, 0.95);
    pair(lg, 1, 52, 91, 0.6);
    pair(lg, 2, 53, 92, 0.95);
    var rt = runtime(.speculative);
    rt.cfg.k = 2;
    rt.cfg.spec_tau = 0.8;
    var ss = thinking(&rt, lg, 50);
    // no drafter mixtures for this window: its rows after the first run on their tokens alone
    try testing.expect(ss.stageWindowSpecs(4, &.{ 50, 51, 52, 53 }, false) and ss.staged_specs[1].mode == 0);
    _ = window(&rt, &ss, &.{ 50, 51, 52, 53 }, lg, &.{ 51, 52, 53, 54 });
    var stops: [4]bool = undefined;
    ss.markStops(&stops);
    try testing.expectEqualSlices(bool, &.{ false, true, false, false }, &stops);
    // a gate nothing passes stops at the first
    rt.cfg.spec_tau = 1.01;
    ss = thinking(&rt, lg, 50);
    _ = ss.stageWindowSpecs(4, &.{ 50, 51, 52, 53 }, false);
    _ = window(&rt, &ss, &.{ 50, 51, 52, 53 }, lg, &.{ 51, 52, 53, 54 });
    ss.markStops(&stops);
    try testing.expectEqualSlices(bool, &.{ true, false, false, false }, &stops);
}

test "soft_think speculative: the probe counts the rows a window can keep, not those after its path ends" {
    const lg = try flat(5);
    defer testing.allocator.free(lg);
    const drafts = [_]u32{ 51, 52, 53, 54 };
    for (0..4) |r| pair(lg, r, drafts[r], 90, 0.9);
    var rt = runtime(.speculative);
    rt.cfg.k = 2;
    rt.cfg.spec_tau = 0.8;
    var specs: [4]soft.RowSpec = undefined;
    for (&specs, drafts) |*sp, id| {
        sp.* = .{ .mode = 1, .rep_id = id, .k = 2, .alpha = 0.5 };
        sp.ids[0..2].* = .{ id, 90 };
        sp.weights[0..2].* = .{ 0.9, 0.1 };
    }
    const toks = [_]u32{ 50, 51, 52, 53, 54 };
    // row 1 chose another token than its draft, and rows 2 and 3 chose theirs again: one draft of the four lands
    var ss = thinking(&rt, lg, 50);
    ss.recordDraftSpecs(&c, 4, 50, &drafts, &specs);
    _ = ss.stageWindowSpecs(4, &toks, false);
    _ = window(&rt, &ss, &toks, lg, &.{ 51, 99, 53, 54, 60 });
    try testing.expectEqual(@as(u64, 1), ss.probe.windows);
    try testing.expectEqual(@as(u64, 2), ss.probe.drafted);
    try testing.expectEqual(@as(u64, 1), ss.probe.vec_accepted);
    // a refused mixture ends the path as well
    ss = thinking(&rt, lg, 50);
    specs[1].ids[1] = 95;
    specs[1].weights[0..2].* = .{ 0.3, 0.7 };
    ss.recordDraftSpecs(&c, 4, 50, &drafts, &specs);
    _ = ss.stageWindowSpecs(4, &toks, false);
    _ = window(&rt, &ss, &toks, lg, &.{ 51, 52, 53, 54, 60 });
    try testing.expectEqual(@as(u64, 2), ss.probe.drafted);
    try testing.expectEqual(@as(u64, 1), ss.probe.vec_accepted);
    try testing.expectEqual(@as(u64, 1), ss.probe.vec_rejected);
    // every draft lands
    ss = thinking(&rt, lg, 50);
    specs[1] = specs[0];
    specs[1].rep_id = 52;
    specs[1].ids[0] = 52;
    ss.recordDraftSpecs(&c, 4, 50, &drafts, &specs);
    _ = ss.stageWindowSpecs(4, &toks, false);
    _ = window(&rt, &ss, &toks, lg, &.{ 51, 52, 53, 54, 60 });
    try testing.expectEqual(@as(u64, 4), ss.probe.vec_accepted);
}

test "soft_think levels: near mixtures step to the same one, in one order, and a token alone is its discrete row" {
    const stepped = soft.spec.stepped;
    const mix = struct {
        fn mix(ids: []const u32, weights: []const f32) soft.RowSpec {
            var sp: soft.RowSpec = .{ .mode = 1, .rep_id = 7, .k = @intCast(ids.len), .alpha = 0.5, .rms_mode = 1, .target_rms = 0.1 };
            @memcpy(sp.ids[0..ids.len], ids);
            @memcpy(sp.weights[0..ids.len], weights);
            return sp;
        }
    }.mix;
    const a = stepped(mix(&.{ 7, 9, 3, 5 }, &.{ 0.52, 0.25, 0.2, 0.03 }), 4);
    try testing.expectEqualSlices(u32, &.{ 7, 3, 9 }, a.ids[0..a.k]);
    try testing.expectEqualSlices(f32, &.{ 0.5, 0.25, 0.25 }, a.weights[0..a.k]);
    try testing.expectEqualDeep(a, stepped(mix(&.{ 7, 3, 9, 8 }, &.{ 0.47, 0.27, 0.22, 0.04 }), 4));
    try testing.expectEqualDeep(a, stepped(a, 4));
    try testing.expectEqual(@as(u32, 0), stepped(mix(&.{ 7, 9 }, &.{ 0.9, 0.1 }), 4).mode);
    // another token alone is a mixture still, and weights too even for a step leave the best one
    const other = stepped(mix(&.{ 9, 7 }, &.{ 0.9, 0.1 }), 4);
    try testing.expect(other.mode == 1 and other.k == 1 and other.ids[0] == 9 and other.weights[0] == 1.0);
    try testing.expectEqual(@as(u32, 0), stepped(mix(&.{ 7, 9, 3 }, &.{ 0.34, 0.33, 0.33 }), 1).mode);
    // a drafter whose scores are a little off the target's row builds that row's own mixture
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    pair(lg, 0, 51, 90, 0.72);
    var rt = runtime(.speculative);
    rt.cfg.k = 2;
    rt.cfg.levels = 4;
    const want = thinking(&rt, lg, 51).pending;
    try testing.expect(want.mode == 1 and want.weights[0] == 0.75);
    try testing.expectEqualDeep(want, soft.spec.buildDraftRowSpec(rt.cfg, &c, rt.mean_rms, &.{ 90, 51 }, &.{ 3.0, 4.2 }, 51, null));
    const k = soft.Knobs.fromKeyValues(.{ .enabled = true, .use_gpu = false }, "TF_DSV41_SOFT_MODE=speculative\nTF_DSV41_SOFT_SPEC_METRIC=exact\n");
    try testing.expect(k.resolved().levels.? == 4 and k.resolved().use_gpu);
    try testing.expectEqual(@as(?u32, 8), soft.Knobs.fromKeyValues(k, "TF_DSV41_SOFT_LEVELS=8").resolved().levels);
    try testing.expectEqual(@as(?u32, null), (soft.Knobs{ .enabled = true, .mode = .speculative }).resolved().levels);
}

test "soft_think knobs: the hot file's names go over the environment's, and the rest stay" {
    const env: soft.Knobs = .{ .enabled = true, .k = 16, .alpha = 0.3, .close_gap = 0.5, .rms_mode = .post };
    try testing.expectEqualDeep(env, soft.Knobs.fromKeyValues(env, ""));
    var want = env;
    want.alpha = 0.7;
    try testing.expectEqualDeep(want, soft.Knobs.fromKeyValues(env, "# sweep\n TF_DSV41_SOFT_ALPHA = 0.7 \r\nTF_DSV41_SOFT_K=\nTF_DSV41_THINK_CLOSE_GAP=x\n"));
    for ([_][]const u8{ "0", "no", "OFF", "False" }) |off| {
        var buf: [64]u8 = undefined;
        const line = try std.fmt.bufPrint(&buf, "TF_DSV41_SOFT_THINK={s}\n", .{off});
        try testing.expect(!soft.Knobs.fromKeyValues(env, line).enabled);
    }
    try testing.expect(soft.Knobs.fromKeyValues(.{}, "TF_DSV41_SOFT_THINK=1").enabled);
    try testing.expectEqual(@as(?f32, null), soft.Knobs.fromKeyValues(env, "TF_DSV41_THINK_CLOSE_GAP=none").close_gap);
    // dynamic switching's own trigger goes with it, and a trigger that is set stays the only one
    const dynamic = soft.Knobs.fromKeyValues(env, "TF_DSV41_SOFT_MODE=dynamic");
    try testing.expectEqual(@as(?f32, 2.0), dynamic.resolved().margin_max);
    try testing.expectEqual(@as(?f32, null), soft.Knobs.fromKeyValues(dynamic, "TF_DSV41_SOFT_MODE=segment").resolved().margin_max);
    try testing.expectEqual(@as(?f32, null), soft.Knobs.fromKeyValues(dynamic, "TF_DSV41_SOFT_ENTROPY_MIN=1").resolved().margin_max);
}

test "soft_think knobs: a hot file read at one prompt's start leaves the replies already running alone" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "hot", .data = "TF_DSV41_SOFT_ALPHA=0.25\n" });
    const path = try tmp.dir.realPathFileAlloc(io, "hot", testing.allocator);
    defer testing.allocator.free(path);
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = runtime(.segment);
    rt.env = .{ .enabled = true, .k = 4 };
    rt.hot_file = path.ptr;
    var a = thinking(&rt, lg, 50);
    try testing.expect(a.cfg.enabled and a.cfg.alpha == 0.25 and a.cfg.k == 4);
    try tmp.dir.writeFile(io, .{ .sub_path = "hot", .data = "TF_DSV41_SOFT_THINK=0\n" });
    var b = thinking(&rt, lg, 50);
    try testing.expect(!b.cfg.enabled and !b.next.on and b.pending.mode == 0);
    // `a` goes on as it began: still soft, still counting, and out of thinking at its own </think>
    _ = window(&rt, &a, &.{50}, lg, &.{60});
    try testing.expect(a.next.on and a.pending.mode != 0 and a.pending.alpha == 0.25 and a.kept.steps == 1);
    // switched on again while `a` answers: `a` is not thinking, and a new prompt is
    _ = window(&rt, &a, &.{c.think_close}, lg, &.{61});
    try tmp.dir.writeFile(io, .{ .sub_path = "hot", .data = "TF_DSV41_SOFT_THINK=1\n" });
    b = thinking(&rt, lg, 50);
    try testing.expect(b.cfg.enabled and b.cfg.alpha == 0.5 and b.next.on);
    _ = window(&rt, &a, &.{61}, lg, &.{62});
    try testing.expect(!a.next.on and a.pending.mode == 0 and a.cfg.alpha == 0.25);
}

test "soft_think Phase S5: needsFullHead zero-overhead outside <think>, continuous margin/step alpha, and smooth gate" {
    const lg = try flat(3);
    defer testing.allocator.free(lg);
    var rt = runtime(.speculative);
    rt.cfg = soft.Knobs.fromKeyValues(
        rt.cfg,
        "TF_DSV41_SOFT_MARGIN_RANGE=1.0,3.5\nTF_DSV41_SOFT_STEP_DECAY=4,8\nTF_DSV41_SOFT_SPEC_TAU=0.80\n",
    ).resolved();
    try testing.expectEqual(soft.MarginRange{ .lo = 1.0, .hi = 3.5 }, rt.cfg.margin_range.?);
    try testing.expectEqual(soft.StepRange{ .start = 4, .end = 8 }, rt.cfg.step_decay.?);

    // 1. Non-thinking slot and `</think>` window restore INT8 lm_head screen (`needsFullHead == false`)
    var non_th: soft.SlotState = .{ .cfg = rt.cfg };
    try testing.expect(!non_th.needsFullHead(&c, &.{ 50, 51, 52 }));
    try testing.expect(non_th.needsFullHead(&c, &.{ 50, c.think_open, 52 }));

    var ss = thinking(&rt, lg, 50);
    try testing.expect(ss.needsFullHead(&c, &.{ 50, 51 }));
    try testing.expect(!ss.needsFullHead(&c, &.{ c.think_close, 60, 61 }));

    // 2. Continuous margin ramp: margin=1.0 -> full alpha 0.50; margin=2.25 -> 0.25; margin=3.6 -> discrete (mode=0)
    try testing.expectApproxEqAbs(@as(f32, 0.50), rt.cfg.rowAlpha(1.0, 1, 0.0).?, 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.25), rt.cfg.rowAlpha(2.25, 1, 0.0).?, 1e-5);
    try testing.expectEqual(@as(?f32, null), rt.cfg.rowAlpha(3.6, 1, 0.0));
    // Step decay: steps=6 is halfway between 4 and 8 -> 0.5 * 0.50 = 0.25; steps=8 -> null (pure discrete)
    try testing.expectApproxEqAbs(@as(f32, 0.25), rt.cfg.rowAlpha(0.5, 6, 0.0).?, 1e-5);
    try testing.expectEqual(@as(?f32, null), rt.cfg.rowAlpha(0.5, 8, 0.0));
    // High-temperature dampening: temp=1.0 scales down by 0.8; temp=1.2 bypasses
    try testing.expectApproxEqAbs(@as(f32, 0.40), rt.cfg.rowAlpha(0.5, 1, 1.0).?, 1e-5);
    try testing.expectEqual(@as(?f32, null), rt.cfg.rowAlpha(0.5, 1, 1.2));

    // 3. Smooth boundary judge: tiny residual mixture (`alpha=0.04`) vs snapped discrete (`mode=0`) passes smoothly,
    //    whereas a genuine low-margin branch (`alpha=0.48`) vs overconfident discrete (`mode=0`) rejects!
    var near_sp: soft.RowSpec = .{ .mode = 1, .rep_id = 51, .k = 2, .alpha = 0.04 };
    near_sp.ids[0..2].* = .{ 51, 90 };
    near_sp.weights[0..2].* = .{ 0.65, 0.35 };
    const disc_sp: soft.RowSpec = .{ .mode = 0, .rep_id = 51 };
    try testing.expect(soft.spec.judge(rt.cfg, &near_sp, &disc_sp, null, 64).pass);

    var branch_sp = near_sp;
    branch_sp.alpha = 0.48;
    branch_sp.weights[0..2].* = .{ 0.45, 0.55 };
    try testing.expect(!soft.spec.judge(rt.cfg, &branch_sp, &disc_sp, null, 64).pass);

    // 4. Once `steps >= step_decay.end`, `needsFullHead`, `wantsSpeculativeDraft`, and `shouldHoldCopies` all return false
    ss.kept = .{ .on = true, .steps = 7 };
    ss.next = .{ .on = true, .steps = 8 };
    ss.pending = .{ .mode = 0, .rep_id = 50 };
    try testing.expect(!ss.needsFullHead(&c, &.{ 50, 51 }));
    try testing.expect(!ss.wantsSpeculativeDraft());
    try testing.expect(!ss.shouldHoldCopies(&c, null));
}

test "soft_think state: a reply that can mix no more drafts and screens as a discrete one, but for its early exit" {
    var ss: soft.SlotState = .{ .cfg = .{ .enabled = true, .mode = .segment }, .kept = .{ .on = true, .steps = 7 }, .next = .{ .on = true, .steps = 8 } };
    const Case = struct { temp: f32 = 0, decay: ?soft.StepRange = null, mixes: bool };
    for ([_]Case{
        .{ .mixes = true },
        .{ .temp = 1.0, .mixes = true },
        .{ .temp = 1.01, .mixes = false },
        .{ .decay = .{ .start = 4, .end = 40 }, .mixes = true },
        .{ .decay = .{ .start = 4, .end = 8 }, .mixes = false },
    }) |k| for ([_]soft.SwitchMode{ .plain, .segment, .speculative }) |mode| {
        ss.cfg.mode = mode;
        ss.cfg.step_decay = k.decay;
        ss.req_temp = k.temp;
        try testing.expectEqual(k.mixes and mode != .speculative, ss.shouldSkipDraft(&c, null));
        try testing.expectEqual(k.mixes, ss.shouldHoldCopies(&c, null));
        try testing.expectEqual(k.mixes and mode == .speculative, ss.wantsSpeculativeDraft());
        try testing.expectEqual(!k.mixes, ss.armAllowed());
        try testing.expectEqual(k.mixes, ss.needsFullHead(&c, &.{ 50, 51 }));
    };
    // the early exit reads </think>'s logit from close_min_steps on, on any row of the window, and not after thinking
    ss.cfg.close_gap = 1.0;
    ss.req_temp = 1.2;
    for ([_]u32{ 8, 9, 10 }) |least| {
        ss.cfg.close_min_steps = least;
        try testing.expectEqual(least <= 9, ss.needsFullHead(&c, &.{ 50, 51 }));
        try testing.expect(!ss.needsFullHead(&c, &.{ c.think_close, 51 }));
    }
}

test "soft_think cacheTag & snapshots isolation: TF_DSV41_SOFT_CACHE_KEEP isolates soft KV from discrete cache and hits tool turns" {
    const snapshots = @import("snapshots.zig");
    const a = testing.allocator;

    // Default (`cache_keep = false`), disabled, or `alpha = 0` all use base namespace tag `0`
    const k_def = (soft.Knobs{ .enabled = true, .mode = .speculative, .rms_mode = .pre }).resolved();
    try testing.expectEqual(@as(u64, 0), k_def.cacheTag());
    const k_off = soft.Knobs.fromKeyValues(k_def, "TF_DSV41_SOFT_THINK=0\nTF_DSV41_SOFT_CACHE_KEEP=1\n").resolved();
    try testing.expectEqual(@as(u64, 0), k_off.cacheTag());
    const k_a0 = soft.Knobs.fromKeyValues(k_def, "TF_DSV41_SOFT_ALPHA=0.0\nTF_DSV41_SOFT_CACHE_KEEP=1\n").resolved();
    try testing.expectEqual(@as(u64, 0), k_a0.cacheTag());

    // `TF_DSV41_SOFT_CACHE_KEEP=1` produces a deterministic non-zero tag partitioned by active soft parameters
    const k_keep = soft.Knobs.fromKeyValues(k_def, "TF_DSV41_SOFT_CACHE_KEEP=1\n").resolved();
    const soft_tag = k_keep.cacheTag();
    try testing.expect(soft_tag != 0);
    const k_exact = soft.Knobs.fromKeyValues(k_keep, "TF_DSV41_SOFT_SPEC_METRIC=exact\n").resolved();
    try testing.expect(k_exact.cacheTag() != 0 and k_exact.cacheTag() != soft_tag);

    // Verify `snapshots.Store` keeps soft-tagged post-reply KV 100% invisible to `SOFT_THINK=0` (`tag = 0`),
    // while serving BOTH raw `reasoning_content` tool turns AND `<think>`-stripped visible-transcript turns,
    // even when the system prompt (`tools_head`) contains literal `<think>` and `</think>` instruction tokens!
    var st: snapshots.Store = .{ .a = a, .cap = 1 << 20 };
    defer st.deinit();
    st.eos_tok = c.eos;
    st.user_tok = c.user;
    st.assistant_tok = c.assistant;
    st.think_open = c.think_open;
    st.think_close = c.think_close;
    st.max_slice = 32;

    // System prompt at [0..5] mentions literal `c.think_open` and `c.think_close` (just like `template.zig` `tools_head`)!
    const turn1_full = [_]u32{ 10, c.think_open, 11, c.think_close, 20, c.assistant, c.think_open, 51, 52, 53, c.think_close, 80, 81 };
    const soft_kv = [_]u8{ 0x50, 0xF7, 0x11, 0x22 };
    const taps = [_]u16{ 7, 8 };
    try st.saveOwnedBytes(&turn1_full, try a.dupe(u8, &soft_kv), &taps, null, soft_tag);

    // 1. `SOFT_THINK=0` (`tag = 0`) never sees the soft-mixed KV under either raw or stripped transcript
    const turn2_with_reasoning = [_]u32{ 10, c.think_open, 11, c.think_close, 20, c.assistant, c.think_open, 51, 52, 53, c.think_close, 80, 81, c.user, 90, 91 };
    const turn2_stripped = [_]u32{ 10, c.think_open, 11, c.think_close, 20, c.assistant, c.think_close, 80, 81, c.user, 90, 91 };
    try testing.expectEqual(@as(?snapshots.Store.Hit, null), st.best(&turn2_with_reasoning, 0));
    try testing.expectEqual(@as(?snapshots.Store.Hit, null), st.best(&turn2_stripped, 0));

    // 2. `SOFT_THINK=1, SOFT_CACHE_KEEP=1` (`soft_tag`) hits 100% of Turn 1 on tool turns with `reasoning_content`
    const h_raw = st.best(&turn2_with_reasoning, soft_tag).?;
    try testing.expect(h_raw.exact and !h_raw.aliased and h_raw.len == turn1_full.len and h_raw.kv_len == turn1_full.len);
    try testing.expectEqualSlices(u8, &soft_kv, h_raw.entry.bytes);

    // 3. And also hits via visible-transcript alias when `reasoning_content` is omitted, preserving system-prompt `<think>`!
    const h_alias = st.best(&turn2_stripped, soft_tag).?;
    try testing.expect(h_alias.exact and h_alias.aliased and h_alias.len == 9 and h_alias.kv_len == turn1_full.len);
}

test "soft_think NVMe eviction lifetime & canonical BPE/DSML tool-turn alias regression" {
    const snapshots = @import("snapshots.zig");
    const core = @import("core");
    const a = testing.allocator;

    // Part A (SOFT_KV_CACHE_REVIEW_JA.md §5.1): Small RAM cache holding ONLY 1 entry + `.sioq-kv` NVMe DiskStore
    // holding a shorter discrete `base_tag=0` entry (256 tokens so cold aligned prefix cut `256` reloads it).
    // Sequential lookup (`active_tag` first; skip `base_tag` when `active_tag` hits!) guarantees `tryLoadDisk`
    // never evicts/frees the selected `soft_tag` `*Entry` before restore completes!
    var tmp_dir = testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const disk_dir = path_buf[0..try tmp_dir.dir.realPath(testing.io, &path_buf)];

    const soft_tag: u64 = 0x50F7_CAFE_0001;
    var base_ids: [256]u32 = undefined;
    for (&base_ids, 0..) |*x, idx| x.* = @intCast(100 + (idx % 50));
    var soft_ids: [300]u32 = undefined;
    @memcpy(soft_ids[0..256], &base_ids);
    for (256..300) |idx| soft_ids[idx] = @intCast(200 + idx - 256);

    const base_kv: [512]u8 = @splat(0xBA);
    const soft_kv: [512]u8 = @splat(0x5F);
    const taps = [_]u16{ 3, 4 };

    // Single-entry RAM cap: `300 * 4 + 512 + 4 = 1716` fits 1 entry (< 3250 bytes for 2 entries)
    var st: snapshots.Store = .{ .a = a, .cap = 2400, .disk_coalesce_tokens = 0 };
    defer st.deinit();
    st.disk = try core.sioq_kv.DiskStore.init(a, disk_dir, 64 << 20, false);

    // 1. Save shorter `base_tag = 0` entry (persists to NVMe) and flush async disk writer
    try st.saveOwnedBytes(&base_ids, try a.dupe(u8, &base_kv), &taps, null, 0);
    st.disk.?.flush();
    // 2. Save longer `soft_tag` entry -> evicts `base_tag` from tiny 1-entry RAM cache!
    try st.saveOwnedBytes(&soft_ids, try a.dupe(u8, &soft_kv), &taps, null, soft_tag);
    try testing.expectEqual(@as(usize, 1), st.entries.items.len);
    try testing.expectEqual(soft_tag, st.entries.items[0].adapter_tag);

    // 3. Query extending `soft_ids`: sequential lookup checks `soft_tag` FIRST, gets a valid hit,
    //    and NEVER calls `best(..., 0)` (which would reload `base_ids` from NVMe and evict `soft_ids`!).
    var query_soft: [306]u32 = undefined;
    @memcpy(query_soft[0..300], &soft_ids);
    for (300..306) |idx| query_soft[idx] = @intCast(90 + idx - 300);
    const h_soft = st.best(&query_soft, soft_tag).?;
    try testing.expectEqual(@as(usize, 300), h_soft.len);
    try testing.expectEqualSlices(u8, &soft_kv, h_soft.entry.bytes);

    // 4. On a new conversation (`query_new`, > max_slice=32 short of `soft_ids`) where `soft_tag` misses,
    //    fallback `best(..., 0)` cleanly reloads `base_ids` from NVMe!
    var query_new: [270]u32 = undefined;
    @memcpy(query_new[0..256], &base_ids);
    for (256..270) |idx| query_new[idx] = @intCast(70 + idx - 256);
    try testing.expectEqual(@as(?snapshots.Store.Hit, null), st.best(&query_new, soft_tag));
    const h_base_disk = st.best(&query_new, 0).?;
    try testing.expectEqual(@as(usize, 256), h_base_disk.len);
    try testing.expectEqualSlices(u8, &base_kv, h_base_disk.entry.bytes);

    // Part B: Non-canonical BPE splits inside Soft Thinking `<think>` (`"e" + "r"` = [101, 114] vs canonical `"er"` = [256])
    // AND `<think>`-omitted visible-transcript alias over the committed DeepSeek-V4.1 `mini_tokenizer` fixture!
    const mini_with_bl = try std.mem.replaceOwned(
        u8,
        a,
        host.serve.fixtures.mini_tokenizer,
        "\"model\":",
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},\"decoder\":{\"type\":\"ByteLevel\"},\"model\":",
    );
    defer a.free(mini_with_bl);
    var mini_tok = try host.tokenizer.parse(a, mini_with_bl);
    defer mini_tok.deinit();

    const m_bos = mini_tok.specialTokenId("<｜begin▁of▁sentence｜>").?;
    const m_eos = mini_tok.specialTokenId("<｜end▁of▁sentence｜>").?;
    const m_user = mini_tok.specialTokenId("<｜User｜>").?;
    const m_asst = mini_tok.specialTokenId("<｜Assistant｜>").?;
    const m_open = mini_tok.specialTokenId("<think>").?;
    const m_close = mini_tok.specialTokenId("</think>").?;

    var cst: snapshots.Store = .{
        .a = a,
        .cap = 1 << 20,
        .eos_tok = m_eos,
        .user_tok = m_user,
        .assistant_tok = m_asst,
        .think_open = m_open,
        .think_close = m_close,
        .tok = &mini_tok,
    };
    defer cst.deinit();

    // Turn 1 raw tokens generated with non-canonical BPE splits `[101, 114]` ("e","r") + `[116, 104, 101]` ("t","h","e")
    // inside `<think>`, instead of canonical `[256]` ("er") + `[263]` ("the")!
    const raw_noncanon = [_]u32{ m_bos, m_user, 99, m_asst, m_open, 101, 114, 116, 104, 101, m_close, 99 };
    try cst.saveOwnedBytes(&raw_noncanon, try a.dupe(u8, &soft_kv), &taps, null, soft_tag);

    // Turn 2 client sends `reasoning_content: "erthe"`, `content: "c"`, encoded canonically by `HfText` as `[256, 263]`!
    const turn2_canon = [_]u32{ m_bos, m_user, 99, m_asst, m_open, 256, 263, m_close, 99, m_eos, m_user, 97, m_asst, m_open };
    try testing.expectEqual(@as(?snapshots.Store.Hit, null), cst.best(&turn2_canon, 0));
    const h_canon = cst.best(&turn2_canon, soft_tag).?;
    try testing.expect(h_canon.exact and h_canon.aliased);
    try testing.expectEqual(@as(usize, 9), h_canon.len); // matched canonical prefix `[bos,user,99,asst,open,256,263,close,99]`
    try testing.expectEqual(raw_noncanon.len, h_canon.kv_len); // restores full 12-token physical KV!

    // And when `reasoning_content` is omitted on Turn 2 (`[bos,user,99,asst,close,99,...]`), `alias_ids` also hits!
    const turn2_no_think = [_]u32{ m_bos, m_user, 99, m_asst, m_close, 99, m_eos, m_user, 97, m_asst, m_open };
    const h_nothink = cst.best(&turn2_no_think, soft_tag).?;
    try testing.expect(h_nothink.exact and h_nothink.aliased and h_nothink.len == 6 and h_nothink.kv_len == raw_noncanon.len);

    // Already-canonical reply (`out.items == ids`) returns `canon_ids == null` cleanly (no double-free or leak)
    const already_canon = [_]u32{ m_bos, m_user, 97, m_asst, m_open, 256, 263, m_close, 99 };
    try cst.saveOwnedBytes(&already_canon, try a.dupe(u8, &base_kv), &taps, null, 0);
    try testing.expectEqual(@as(?[]u32, null), cst.entries.items[1].canon_ids);
}
