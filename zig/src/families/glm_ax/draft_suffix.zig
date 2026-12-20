//! Match the current neural prefix against previously committed tokens in this request.
const std = @import("std");

pub const Match = struct { tokens: []const u32, length: usize };

pub fn find(history: []const u32, follow: []const u32, neural: []const u32, base: usize, minimum: usize, limit: usize) ?Match {
    if (limit == 0 or base > history.len) return null;
    // The lane can ask before appending its first token. Reconstruct the query
    // by position so a repeated pending ID is neither dropped nor added twice.
    var query: [24]u32 = undefined;
    const total = base + follow.len + neural.len;
    const n = @min(query.len, total);
    if (n < minimum or history.len <= minimum) return null;
    for (query[0..n], total - n..) |*out, i| {
        out.* = if (i < base) history[i] else if (i < base + follow.len) follow[i - base] else neural[i - base - follow.len];
    }
    var best: ?Match = null;
    var end = history.len;
    while (end > minimum) {
        end -= 1;
        if (history[end - 1] != query[n - 1]) continue;
        var length: usize = 1;
        while (length < @min(n, end) and history[end - 1 - length] == query[n - 1 - length]) length += 1;
        if (length >= minimum and (best == null or length > best.?.length)) {
            best = .{ .length = length, .tokens = history[end..][0..@min(limit, history.len - end)] };
            if (length == n) break;
        }
    }
    return best;
}

pub const Stats = struct {
    const Bin = struct { hits: u32 = 0, trials: u32 = 0 };
    bins: [2][8]Bin = @splat(@splat(.{})),
    copied: usize = 0,
    first_copy: usize = 8,
    bucket: usize = 0,
    windows: usize = 0,

    pub fn chance(s: *const Stats, bucket: usize, offset: usize) f64 {
        const prior: f64 = if (bucket == 1) 0.90 else 0.78;
        const bin = s.bins[bucket][offset];
        return (@as(f64, @floatFromInt(bin.hits)) + 8 * prior) / @as(f64, @floatFromInt(bin.trials + 8));
    }
    pub fn observe(s: *Stats, offset: usize, hit: bool) void {
        const bin = &s.bins[s.bucket][offset];
        bin.trials += 1;
        bin.hits += @intFromBool(hit);
    }
};

test "seeded match uses committed continuations and reconstructs the pending position" {
    const past = [_]u32{ 7, 2, 3, 4, 8, 9, 7, 2 };
    const m = find(&past, &.{3}, &.{4}, 8, 4, 2).?;
    try std.testing.expectEqualSlices(u32, &.{ 8, 9 }, m.tokens);
    try std.testing.expectEqual(@as(usize, 4), m.length);
    try std.testing.expect(find(&past, &.{3}, &.{4}, 8, 5, 2) == null);
    try std.testing.expect(find(&.{ 7, 2, 3, 4 }, &.{3}, &.{4}, 2, 4, 2) == null);
    const committed = past ++ [_]u32{3};
    try std.testing.expectEqualSlices(u32, m.tokens, find(&committed, &.{3}, &.{4}, 8, 4, 2).?.tokens);
}
