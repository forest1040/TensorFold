//! Rows a lookup will read from a mapped table, advised to the OS first so page-ins overlap without triggering
//! macOS Darwin sequential UBC readahead storms on large cold prefills.
const std = @import("std");
const builtin = @import("builtin");

/// One run of whole pages, [lo, hi) as addresses.
pub const Range = struct { lo: usize, hi: usize };

/// On macOS Darwin, only issue MADV_WILLNEED for small decode/lookup batches (< 1024 rows);
/// larger cold-prefill batches receive MADV_RANDOM only so the kernel does not amplify I/O via readahead.
pub const darwin_willneed_max_rows: usize = 1024;

pub const MacosAdvice = enum { random_and_willneed, random_only };

pub fn macosAdviceFor(row_count: usize) MacosAdvice {
    return if (row_count < darwin_willneed_max_rows) .random_and_willneed else .random_only;
}

/// The call that gives the advice over one range: madvise by default, a test's recorder in its place.
pub const Advise = struct {
    call: *const fn (ctx: ?*anyopaque, lo: usize, len: usize) void = willNeed,
    ctx: ?*anyopaque = null,
};

/// madvise(MADV_RANDOM): suppresses sequential kernel readahead on random-access tables (e.g. Engram/PLE).
pub fn random(_: ?*anyopaque, lo: usize, len: usize) void {
    if (comptime builtin.os.tag != .macos and builtin.os.tag != .linux) return;
    _ = std.c.madvise(@ptrFromInt(lo), len, std.c.MADV.RANDOM);
}

/// Advises one range: on macOS, always sets MADV_RANDOM first and only issues MADV_WILLNEED for decode-sized
/// ranges (< darwin_willneed_max_rows pages); on Linux, issues MADV_WILLNEED. Failures are ignored (advice only).
pub fn willNeed(_: ?*anyopaque, lo: usize, len: usize) void {
    if (comptime builtin.os.tag == .macos) {
        _ = std.c.madvise(@ptrFromInt(lo), len, std.c.MADV.RANDOM);
        if (len < darwin_willneed_max_rows * std.heap.pageSize()) {
            _ = std.c.madvise(@ptrFromInt(lo), len, std.c.MADV.WILLNEED);
        }
        return;
    }
    if (comptime builtin.os.tag == .linux) {
        _ = std.c.madvise(@ptrFromInt(lo), len, std.c.MADV.WILLNEED);
    }
}

/// The pages of the rows a window will read: collected before the first read, then advised once each in address order.
pub const Ahead = struct {
    ranges: std.ArrayList(Range) = .empty,
    row_count: usize = 0,

    pub fn deinit(h: *Ahead, a: std.mem.Allocator) void {
        h.ranges.deinit(a);
    }

    /// Adds the whole pages holding `row`, bytes of a mapped tensor.
    pub fn add(h: *Ahead, a: std.mem.Allocator, row: []const u8) !void {
        if (row.len == 0) return;
        const page = std.heap.pageSize();
        const at = @intFromPtr(row.ptr);
        try h.ranges.append(a, .{ .lo = std.mem.alignBackward(usize, at, page), .hi = std.mem.alignForward(usize, at + row.len, page) });
        h.row_count += 1;
    }

    /// The added pages as sorted runs, overlapping and touching runs joined: every page once.
    pub fn merged(h: *Ahead) []const Range {
        const items = h.ranges.items;
        std.mem.sort(Range, items, {}, lower);
        var n: usize = 0;
        for (items) |r| {
            if (n > 0 and r.lo <= items[n - 1].hi) {
                items[n - 1].hi = @max(items[n - 1].hi, r.hi);
                continue;
            }
            items[n] = r;
            n += 1;
        }
        h.ranges.items.len = n;
        return h.ranges.items;
    }

    /// Advises every page added since the last send, then forgets them.
    pub fn send(h: *Ahead, advise: Advise) void {
        const count = h.row_count;
        const effective: Advise = if (comptime builtin.os.tag == .macos)
            (if (advise.call == willNeed and macosAdviceFor(count) == .random_only)
                .{ .call = random, .ctx = null }
            else
                advise)
        else
            advise;
        for (h.merged()) |r| effective.call(effective.ctx, r.lo, r.hi - r.lo);
        h.ranges.clearRetainingCapacity();
        h.row_count = 0;
    }
};

fn lower(_: void, x: Range, y: Range) bool {
    return x.lo < y.lo;
}

test "mapped_rows: Darwin advice gates WILLNEED strictly below 1024 rows" {
    try std.testing.expectEqual(MacosAdvice.random_and_willneed, macosAdviceFor(0));
    try std.testing.expectEqual(MacosAdvice.random_and_willneed, macosAdviceFor(1));
    try std.testing.expectEqual(MacosAdvice.random_and_willneed, macosAdviceFor(darwin_willneed_max_rows - 1));
    try std.testing.expectEqual(MacosAdvice.random_only, macosAdviceFor(darwin_willneed_max_rows));
    try std.testing.expectEqual(MacosAdvice.random_only, macosAdviceFor(8192));
}
