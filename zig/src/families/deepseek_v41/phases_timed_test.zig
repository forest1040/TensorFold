//! The phase wrapper passes a target's draft gates through.
const std = @import("std");
const iface = @import("draft/iface.zig");
const TimedTarget = @import("phases_timed.zig").TimedTarget;

const testing = std.testing;

/// Slot 1 must not draft once its window keeps row 3; slot 0 holds copies on row 2; slot 2 must not arm.
const Gate = struct {
    fn skip(_: *anyopaque, slot: u32, path: []const u32) bool {
        return slot == 1 and path.len > 0 and path[path.len - 1] == 3;
    }
    fn hold(_: *anyopaque, slot: u32, path: []const u32) bool {
        return slot == 0 and path.len > 0 and path[path.len - 1] == 2;
    }
    fn arm(_: *anyopaque, slot: u32) bool {
        return slot != 2;
    }
};

test "phase wrapper: the target's draft gates pass through; a target without them never holds a draft back" {
    var ctx: u8 = 0;
    var table: iface.Target.VTable = undefined;
    table.scored_prompt = null;
    table.skip_draft = Gate.skip;
    table.hold_copies = Gate.hold;
    table.arm_allowed = Gate.arm;
    var timed: TimedTarget = .{ .inner = .{ .ptr = &ctx, .vtable = &table }, .p = undefined, .gpa = testing.allocator, .io = testing.io };
    const t = timed.target();
    try testing.expect(t.skipDraft(1, &.{ 0, 3 }) and !t.skipDraft(1, &.{0}) and !t.skipDraft(0, &.{ 0, 3 }));
    try testing.expect(t.holdCopies(0, &.{ 0, 2 }) and !t.holdCopies(0, &.{0}));
    try testing.expect(t.armAllowed(1) and !t.armAllowed(2));
    table.skip_draft = null;
    table.hold_copies = null;
    table.arm_allowed = null;
    try testing.expect(!t.skipDraft(1, &.{ 0, 3 }) and !t.holdCopies(0, &.{ 0, 2 }) and t.armAllowed(2));
}
