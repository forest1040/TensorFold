//! Recalibrate draft token biases from full target logits on the reached prefix of each window.
const std = @import("std");
const limit = 8;
const Parameter = struct { bias: f64 = 0, curvature: f64 = 1 };
const Candidate = struct { id: u32, raw: f64, adjusted: f64 };
const Row = struct { top: u32, pick: u32, entries: [limit]Candidate = undefined, n: usize = 0 };

fn logit(word: u16) f64 {
    return @as(f32, @bitCast(@as(u32, word) << 16));
}

pub const Teacher = struct {
    allocator: std.mem.Allocator,
    params: []Parameter,
    pending: [8]Row = undefined,
    labeled: usize = 0,
    opportunities: usize = 0,
    decisions: usize = 0,
    changed: usize = 0,
    gains: usize = 0,
    losses: usize = 0,

    pub fn init(gpa: std.mem.Allocator, vocab: usize) !Teacher {
        const params = try gpa.alloc(Parameter, vocab);
        @memset(params, .{});
        return .{ .allocator = gpa, .params = params };
    }

    pub fn deinit(t: *Teacher) void {
        t.allocator.free(t.params);
    }

    pub fn propose(t: *Teacher, depth: usize, scores: []const u16, winner: u32, probability: *f64) u32 {
        var row: Row = .{ .top = winner, .pick = winner };
        const peak = logit(scores[winner]);
        var floor = peak - 4;
        for (scores, 0..) |word, id| {
            const value = logit(word);
            if (value < floor or (row.n == limit and value == floor)) continue;
            const last = @min(row.n, limit - 1);
            var i = last;
            while (i > 0 and row.entries[i - 1].raw < value) : (i -= 1) row.entries[i] = row.entries[i - 1];
            row.entries[i] = .{ .id = @intCast(id), .raw = value, .adjusted = value + t.params[id].bias };
            row.n = @min(limit, row.n + 1);
            if (row.n == limit) floor = row.entries[limit - 1].raw;
        }
        var mass = 1 / probability.*;
        var best: f64 = -std.math.inf(f64);
        for (row.entries[0..row.n]) |entry| {
            mass += @exp(entry.adjusted - peak) - @exp(entry.raw - peak);
            if (entry.adjusted > best or (entry.adjusted == best and entry.id < row.pick)) {
                best = entry.adjusted;
                row.pick = entry.id;
            }
        }
        probability.* = @min(1, @exp(best - peak) / mass);
        t.pending[depth] = row;
        t.decisions += 1;
        return row.pick;
    }

    pub fn observe(t: *Teacher, depth: usize, scores: []const u16, gold: u32) void {
        const r = &t.pending[depth];
        const entries = r.entries[0..r.n];
        t.labeled += 1;
        if (r.pick != r.top) {
            t.changed += 1;
            t.gains += @intFromBool(r.pick == gold);
            t.losses += @intFromBool(r.top == gold);
        }
        var target_peak: f64 = -std.math.inf(f64);
        var draft_peak: f64 = -std.math.inf(f64);
        var contains = false;
        for (entries) |e| {
            target_peak = @max(target_peak, logit(scores[e.id]));
            draft_peak = @max(draft_peak, e.adjusted);
            contains = contains or e.id == gold;
        }
        t.opportunities += @intFromBool(contains and r.top != gold);
        var target_sum: f64 = 0;
        var draft_sum: f64 = 0;
        for (entries) |e| {
            target_sum += @exp(logit(scores[e.id]) - target_peak);
            draft_sum += @exp(e.adjusted - draft_peak);
        }
        for (entries) |e| {
            const soft = @exp(logit(scores[e.id]) - target_peak) / target_sum;
            const target = if (contains) 0.5 * (soft + @as(f64, @floatFromInt(@intFromBool(gold == e.id)))) else soft;
            const draft = @exp(e.adjusted - draft_peak) / draft_sum;
            const param = &t.params[e.id];
            param.curvature += draft * (1 - draft);
            param.bias = std.math.clamp(param.bias + (target - draft) / param.curvature, -1.5, 1.5);
        }
    }
};

test "verified preferences change a later close draft decision" {
    var t = try Teacher.init(std.testing.allocator, 3);
    defer t.deinit();
    const draft = [_]u16{ 0x4080, 0x4070, 0 };
    const target = [_]u16{ 0, 0x4080, 0 };
    for (0..8) |i| {
        var p: f64 = 0.55;
        const selected = t.propose(0, &draft, 0, &p);
        if (i == 0) try std.testing.expectEqual(@as(u32, 0), selected);
        if (i == 7) try std.testing.expectEqual(@as(u32, 1), selected);
        try std.testing.expect(p > 0 and p <= 1);
        t.observe(0, &target, 1);
    }
    try std.testing.expectEqual(@as(usize, 8), t.opportunities);
}
