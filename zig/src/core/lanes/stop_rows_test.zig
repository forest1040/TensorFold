//! Verified.stops: a backend whose rows must sometimes run as a window's row 0 keeps drafted == plain, token for token.
const std = @import("std");
const accept = @import("accept.zig");
const be = @import("backend.zig");
const cfg = @import("config.zig");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const Suffix = @import("proposer.zig").SuffixLookup;
const fake = @import("fake.zig");
const t = std.testing;
const a = t.allocator;

test "stops: a path ends at its first stopped row, a forced window only where the row drew the forced token" {
    var path = [_]u32{ 0, 2, 3 };
    try t.expectEqualSlices(u32, &.{ 0, 2, 3 }, accept.stopPath(&path, &.{}));
    try t.expectEqualSlices(u32, &.{ 0, 2, 3 }, accept.stopPath(&path, &.{ false, true, false, false }));
    try t.expectEqualSlices(u32, &.{ 0, 2 }, accept.stopPath(&path, &.{ false, false, true, true }));
    try t.expectEqualSlices(u32, &.{0}, accept.stopPath(&path, &.{ true, false, false, false }));
    const picks = [_]u32{ 7, 21, 22, 9 };
    try t.expectEqual(@as(usize, 4), accept.forcedRows(&.{ 20, 21, 22 }, &picks, &.{}));
    try t.expectEqual(@as(usize, 4), accept.forcedRows(&.{ 20, 21, 22 }, &picks, &.{ true, false, false, true }));
    try t.expectEqual(@as(usize, 2), accept.forcedRows(&.{ 20, 21, 22 }, &picks, &.{ true, true, true, true }));
}

/// A target whose stopped choice reads differently as a window's row 0 than as a draft: drafts after it are wrong.
const Target = struct {
    inner: fake.Fake,
    table: be.Backend.VTable = undefined,
    on: bool = true, // report the stopped rows
    marks: [64]bool = undefined,
    stopped: usize = 0,

    const Self = @This();

    fn backend(x: *Self) be.Backend {
        x.table = x.inner.backend().vtable.*;
        x.table.verify = verify;
        return .{ .ptr = &x.inner, .vtable = &x.table, .first_before_draft = true };
    }

    fn mixed(token: u32) bool {
        return token == 12;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const inner: *fake.Fake = @ptrCast(@alignCast(ptr));
        const x: *Self = @fieldParentPtr("inner", inner);
        try inner.backend().verify(windows, out);
        try t.expectEqual(@as(usize, 1), windows.len);
        // a draft that is its parent row's mixed choice ran without the mixture: the rows from it on are wrong
        var plain = false;
        for (out[0].sampled, x.marks[0..out[0].sampled.len], 0..) |*got, *mark, r| {
            if (r > 0 and x.marks[r - 1] and out[0].drafts[r - 1] == out[0].sampled[r - 1]) plain = true;
            if (plain) got.* = 40;
            mark.* = mixed(got.*);
            x.stopped += @intFromBool(mark.*);
        }
        if (x.on) out[0].stops = x.marks[0..out[0].sampled.len];
    }
};

fn reply(drafts: bool, on: bool, forced: []const u32, drafted: *u64) ![48]u32 {
    var prompt: [120]u32 = undefined;
    for (&prompt, 0..) |*v, i| v.* = @intCast(11 + i % 3);
    var conf = try cfg.Config.init(a, .{ .exact_width = 16, .hidden_rows = true, .mtp = true, .speculate = true, .drafts = 6 }, 16, 15);
    defer conf.deinit(a);
    var target: Target = .{ .inner = .{ .gpa = a, .probe_prompt = prompt.len, .cycle_after = 0 }, .on = on };
    defer target.inner.deinit();
    var clock: fake.FixedClock = .{};
    var core = Engine.init(a, &conf, target.backend(), clock.clock());
    defer core.deinit();
    var suffix = try Suffix.init(a, .{ .indexed_suffix = true });
    defer suffix.deinit();
    var s = try Stream.init(a, .{ .id = "stops", .prompt = &prompt, .max_new = 48, .drafts = drafts, .proposer = suffix.proposer() });
    defer s.deinit(a);
    try core.addStream(&s);
    try t.expect(s.emitted().len <= 1); // the forced tokens start at one position, drafts or not
    try s.force.appendSlice(a, forced);
    for (0..200) |_| {
        if (s.finished) break;
        try core.step();
    }
    drafted.* = core.drafted;
    var out: [48]u32 = undefined;
    @memcpy(&out, s.emitted());
    return out;
}

test "stops: copied, drafted and forced windows give the reply of one row at a time; without them they do not" {
    // forced tokens the target would draw itself, and ones it would not
    for ([_][]const u32{ &.{}, &.{ 12, 13, 11, 12, 13 }, &.{ 13, 11, 12, 13, 11 } }) |forced| {
        var none: u64 = 0;
        var some: u64 = 0;
        const plain = try reply(false, true, forced, &none);
        const got = try reply(true, true, forced, &some);
        try t.expect(none == 0 and some > 0);
        try t.expectEqualSlices(u32, &plain, &got);
        const wrong = try reply(true, false, forced, &some);
        try t.expect(!std.mem.eql(u32, &plain, &wrong));
    }
}
