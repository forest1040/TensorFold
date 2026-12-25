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
