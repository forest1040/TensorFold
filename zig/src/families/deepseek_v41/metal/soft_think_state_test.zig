//! LatentLoop slot state without a device: forced tokens, tree windows, long windows and the draft gate.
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
    rt.observePromptEnd(&ss, 0, &c, undefined, &.{ c.bos, c.user, 100, c.assistant, c.think_open }, lg[0..c.vocab], choice);
    return ss;
}

test "soft_think state: a think_close the engine forces ends thinking; the choice it replaced does not go on" {
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = runtime(.segment);
    var ss = thinking(&rt, lg, 50);
    try testing.expect(ss.next.on and ss.pending.mode != 0 and ss.pending.rep_id == 50);
    // the budget's close, one token a window, while the target keeps choosing its own next thought
    rt.observeWindowSegment(&ss, 0, &c, undefined, &.{201}, lg, &.{60});
    try testing.expect(ss.next.on);
    rt.observeWindowSegment(&ss, 0, &c, undefined, &.{c.think_close}, lg, &.{61});
    try testing.expect(!ss.kept.on and !ss.next.on and ss.pending.mode == 0);
    try testing.expect(!rt.shouldSkipDraft(&ss, &c, null) and rt.armAllowed(&ss));
    rt.observeWindowSegment(&ss, 0, &c, undefined, &.{201}, lg, &.{62});
    try testing.expect(!ss.next.on and ss.pending.mode == 0);
    try testing.expectEqual(@as(u32, 1), ss.kept.steps);
}

test "soft_think state: a choice of think_close the engine replaces leaves the slot thinking" {
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = runtime(.segment);
    var ss = thinking(&rt, lg, c.think_close);
    try testing.expect(!ss.next.on);
    rt.observeWindowSegment(&ss, 0, &c, undefined, &.{201}, lg, &.{60});
    try testing.expect(ss.kept.on and ss.next.on and ss.pending.rep_id == 60);
}

test "soft_think state: a tree window kept after think_close stays out of thinking" {
    const lg = try flat(1);
    defer testing.allocator.free(lg);
    var rt = runtime(.segment);
    var ss = thinking(&rt, lg, 50);
    rt.observeWindowSegment(&ss, 0, &c, undefined, &.{50}, lg, &.{c.think_close});
    rt.keepTo(&ss, &c, 0);
    try testing.expect(!ss.next.on);
    // think_close, a main chain of two rows and a sibling of its first; the kept path is the sibling's
    rt.beginWindow(&ss, &c, &.{ c.think_close, 70, 71, 72 }, &.{ -1, 0, 1, 0 });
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
    rt.beginWindow(&ss, &c, &.{ 50, c.think_close, 71, 72, 73 }, &.{ -1, 0, 1, 0, 3 });
    for ([_]u32{ 72, 80, 81, 73, 83 }, 0..) |ch, r| rt.observeRow(&ss, 0, &c, undefined, r, lg, ch);
    try testing.expect(!rt.shouldSkipDraft(&ss, &c, 2) and rt.shouldSkipDraft(&ss, &c, 4));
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
    rt.observeWindowSegment(&ss, 0, &c, undefined, &toks, lg, &picks);
    try testing.expectEqual(picks[n - 1], ss.pending.rep_id);
    rt.keepTo(&ss, &c, 39);
    try testing.expectEqual(picks[39], ss.pending.rep_id);
    try testing.expectEqual(@as(u32, 40), ss.kept.steps);
}
