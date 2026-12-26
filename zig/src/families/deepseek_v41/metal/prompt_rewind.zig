//! The state a prompt chunk overwrites in place, kept so its rows can run again (a failed Neural Engine evaluation).
const std = @import("std");
const mtl = @import("metal");
const kv = @import("kv.zig");

pub const Rewind = struct {
    bytes: std.ArrayList(u8) = .empty,
    const a = std.heap.page_allocator;

    /// The regions before the chunk. Pool rows and index keys stay out: a run writes only its own positions' rows.
    pub fn take(r: *Rewind, regions: []const kv.Region) !void {
        r.bytes.clearRetainingCapacity();
        for (regions) |*g| for (inPlace(g)) |b| if (b) |buf| try r.bytes.appendSlice(a, buf.contents()[0..buf.length()]);
    }

    /// The same regions back as `take` found them, with no launch of theirs still running.
    pub fn back(r: *const Rewind, regions: []const kv.Region) void {
        var at: usize = 0;
        for (regions) |*g| for (inPlace(g)) |b| if (b) |buf| {
            const n = buf.length();
            @memcpy(buf.contents()[0..n], r.bytes.items[at..][0..n]);
            at += n;
        };
    }

    pub fn deinit(r: *Rewind) void {
        r.bytes.deinit(a);
    }

    fn inPlace(g: *const kv.Region) [3]?mtl.Buffer {
        return .{ g.window, g.carry, g.sink };
    }
};
