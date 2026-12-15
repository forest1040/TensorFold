//! Interpolate the native draft distribution with continuations seen earlier in this request.
const std = @import("std");

pub const Verdict = struct { token: u32, probability: f64, matched: bool = false };
const Vote = struct { id: u32, weight: f64 };

pub fn choose(history: []const u32, base: usize, follow: []const u32, neural: []const u32, scores: []const u16, winner: u32, probability: f64, strength: f64) Verdict {
    const original: Verdict = .{ .token = winner, .probability = probability };
    if (base > history.len or history.len < 3) return original;
    // The lane may already have appended the pending token. Use absolute offsets.
    const end = base + follow.len + neural.len;
    var query: [8]u32 = undefined;
    const n = @min(end, query.len);
    if (n < 2) return original;
    for (query[0..n], end - n..) |*id, pos|
        id.* = if (pos < base) history[pos] else if (pos < base + follow.len) follow[pos - base] else neural[pos - base - follow.len];

    var votes: [64]Vote = undefined;
    var distinct: usize = 0;
    var matches: usize = 0;
    var longest: usize = 0;
    var total: f64 = 0;
    var pos = @min(history.len, base + follow.len);
    while (pos > 2 and matches < votes.len) {
        pos -= 1;
        if (history[pos - 1] != query[n - 1] or history[pos - 2] != query[n - 2]) continue;
        const id = history[pos];
        if (id >= scores.len) continue;
        var length: usize = 2;
        while (length < @min(n, pos) and history[pos - length - 1] == query[n - length - 1]) length += 1;
        longest = @max(longest, length);
        matches += 1;
        const weight: f64 = @floatFromInt(@as(usize, 1) << @intCast(2 * (length - 2)));
        total += weight;
        var at: usize = 0;
        while (at < distinct and votes[at].id != id) at += 1;
        if (at == distinct) {
            votes[at] = .{ .id = id, .weight = 0 };
            distinct += 1;
        }
        votes[at].weight += weight;
    }
    if (distinct == 0) return original;
    // One bigram observation has little influence. Longer matches carry more mass.
    const support: f64 = @floatFromInt(@min(matches, 8) + 3 * (longest - 2));
    const mix = strength * support / (support + 6);
    const remaining = (1 - mix) * probability;
    const top: f32 = @bitCast(@as(u32, scores[winner]) << 16);
    var best: Verdict = .{ .token = winner, .probability = remaining, .matched = true };
    for (votes[0..distinct]) |vote| {
        const logit: f32 = @bitCast(@as(u32, scores[vote.id]) << 16);
        const p = remaining * @exp(@as(f64, logit - top)) + mix * vote.weight / total;
        if (p > best.probability or (p == best.probability and vote.id < best.token)) {
            best.token = vote.id;
            best.probability = p;
        }
    }
    return best;
}

test "request-local continuations can overtake a close neural guess" {
    const logits = [_]u16{ 0, 0, 0, 0x3f80, 0x3f70 };
    const past = [_]u32{ 0, 1, 2, 4, 0, 1, 2, 4, 0, 1 };
    const vote = choose(&past, past.len, &.{2}, &.{}, &logits, 3, 0.4, 0.6);
    try std.testing.expectEqual(@as(u32, 4), vote.token);
    try std.testing.expect(vote.probability > 0 and vote.probability <= 1);
    const none = choose(&past, 1, &.{4}, &.{3}, &logits, 3, 0.4, 0.6);
    try std.testing.expect(!none.matched);
}
