//! A bounded list of legal vocabulary IDs from a staged grammar mask.
const std = @import("std");

pub const default_limit = 512;

pub fn capacity(enabled: bool, vocab: usize, threshold: usize) usize {
    return if (enabled) @min(threshold, vocab) else 0;
}

test "head subset switch and threshold" {
    try std.testing.expectEqual(0, capacity(false, 131072, default_limit));
    try std.testing.expectEqual(default_limit, capacity(true, 131072, default_limit));
    try std.testing.expectEqual(0, capacity(true, 131072, 0));
    try std.testing.expectEqual(31, capacity(true, 31, default_limit));
}

/// Returns zero for a dead or over-limit row. The destination capacity is the threshold.
pub fn collect(bits: []const u32, vocab: usize, ids: []u32) usize {
    var count: usize = 0;
    for (bits, 0..) |word, i| {
        const base = i * 32;
        if (base >= vocab) break;
        const tail = @min(vocab - base, 32);
        const mask = @as(u32, std.math.maxInt(u32)) >> @as(u5, @intCast(32 - tail));
        var legal = word & mask;
        while (legal != 0) : (legal &= legal - 1) {
            if (count == ids.len) return 0;
            ids[count] = @intCast(base + @ctz(legal));
            count += 1;
        }
    }
    return if (count == vocab) 0 else count;
}

/// Deterministic JSON structural-token bypass (CVQ W7.4):
/// When a grammar/JSON-schema mask permits **exactly 1** legal token (e.g. mandatory `:`, `"`, `{`, `}`, `,`,
/// or a deterministic schema field key token), returns that forced token ID so callers can bypass the full
/// `lm_head` matvec & softmax/sampling stall with `0-ULP` identical output and zero speculative break.
/// Returns `null` when 0 or >= 2 tokens are legal (fail-closed to normal masked head evaluation).
pub fn singletonBypass(bits: []const u32, vocab: usize) ?u32 {
    if (vocab == 0) return null;
    var found: ?u32 = null;
    for (bits, 0..) |word, i| {
        const base = i * 32;
        if (base >= vocab) break;
        const tail = @min(vocab - base, 32);
        const mask = @as(u32, std.math.maxInt(u32)) >> @as(u5, @intCast(32 - tail));
        const legal = word & mask;
        if (legal == 0) continue;
        // More than one bit set in this word -> not a deterministic singleton
        if ((legal & (legal - 1)) != 0) return null;
        // Second legal token across words -> not a singleton
        if (found != null) return null;
        found = @intCast(base + @ctz(legal));
    }
    return found;
}

test "singletonBypass detects deterministic 1-token JSON structural states and fails closed otherwise" {
    const vocab = 1031;
    var bits: [(vocab + 31) / 32]u32 = @splat(0);
    // Out-of-vocab trailing bits in final word must be ignored (never create false positives)
    bits[bits.len - 1] = 0xffff_ff80;
    // Dead mask (0 legal tokens) -> null
    try std.testing.expectEqual(@as(?u32, null), singletonBypass(&bits, vocab));
    // Exactly 1 legal structural token (e.g. ':' at id 517) -> returns 517
    const tok: u32 = 517;
    bits[tok / 32] |= @as(u32, 1) << @as(u5, @truncate(tok));
    try std.testing.expectEqual(@as(?u32, tok), singletonBypass(&bits, vocab));
    // Second legal token in the same word -> null
    bits[tok / 32] |= @as(u32, 1) << @as(u5, @truncate(tok + 1));
    try std.testing.expectEqual(@as(?u32, null), singletonBypass(&bits, vocab));
    // Remove same-word token, add legal token in another word -> null
    bits[tok / 32] &= ~(@as(u32, 1) << @as(u5, @truncate(tok + 1)));
    bits[0] |= 1;
    try std.testing.expectEqual(@as(?u32, null), singletonBypass(&bits, vocab));
}

test "legal head rows produce the same logits and mask bytes" {
    const vocab = 1031;
    const neg_inf = 0xff80;
    const x = [_]f32{ 0.25, -0.5, 0.75, 1 };
    const Ref = struct {
        fn dot(weights: [4]f32) u16 {
            var sum: f32 = 0;
            for (weights, x) |w, v| sum = @mulAdd(f32, w, v, sum);
            return @truncate(@as(u32, @bitCast(sum)) >> 16);
        }
    };
    var weights: [vocab][4]f32 = undefined;
    var full: [vocab]u16 = undefined;
    for (&weights, &full, 0..) |*w, *out, id| {
        w.* = .{ @floatFromInt(id % 7), @floatFromInt(id), -0.75, @floatFromInt(id % 23) };
        out.* = Ref.dot(w.*);
    }
    for ([_]usize{ 1, 7, 512 }) |legal| {
        var bits: [(vocab + 31) / 32]u32 = @splat(0);
        bits[bits.len - 1] = 0xffff_ff80; // outside this vocabulary
        for (0..legal) |i| {
            const id = vocab - 1 - i * 2;
            bits[id / 32] |= @as(u32, 1) << @as(u5, @truncate(id));
        }
        var ids: [default_limit]u32 = undefined;
        const count = collect(&bits, vocab, &ids);
        try std.testing.expectEqual(legal, count);
        var result: [vocab]u16 = @splat(neg_inf);
        for (ids[0..count]) |id| result[id] = Ref.dot(weights[id]);
        for (full, result, 0..) |expected, actual, id| {
            const allowed = bits[id / 32] & (@as(u32, 1) << @as(u5, @truncate(id))) != 0;
            try std.testing.expectEqual(if (allowed) expected else neg_inf, actual);
        }
        try std.testing.expectEqual(0, collect(&bits, vocab, ids[0 .. legal - 1]));
        try std.testing.expectEqual(legal, collect(&bits, vocab, ids[0..legal]));
    }
    var ids: [default_limit]u32 = undefined;
    try std.testing.expectEqual(0, collect(&.{0}, vocab, &ids));
    try std.testing.expectEqual(0, collect(&(@as([33]u32, @splat(0xffffffff))), vocab, &ids));
}
