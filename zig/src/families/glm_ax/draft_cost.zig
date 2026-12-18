//! Single-stream M5 Ultra draft decisions. Confidence is conditional on the
//! already proposed prefix. Timing and reliability data are local to a request.
const std = @import("std");
const Bin = struct { trials: u32 = 0, hits: u32 = 0 };
const Mean = struct {
    count: u32 = 0,
    total: f64 = 0,
    fn add(m: *Mean, v: f64) void {
        m.count += 1;
        m.total += v;
    }
    fn estimate(m: Mean, prior: f64, weight: f64) f64 {
        return (m.total + weight * prior) / (@as(f64, @floatFromInt(m.count)) + weight);
    }
};

pub const History = struct {
    bins: [8][8]Bin = @splat(@splat(.{})),
    next_confidence: [8][8]Mean = @splat(@splat(.{})),
    outcomes: [8][8][4]Mean = @splat(@splat(@splat(.{}))),
    inspected_extra: usize = 0,
    stopped_early: usize = 0,
    verifier_ms: [9]Mean = @splat(.{}),
    extra_per_row: Mean = .{},
    width_extra: [9]Mean = @splat(.{}),
    generated: u64 = 0,
    offered: u64 = 0,
    labeled: u64 = 0,

    fn bin(p: f64) usize {
        return @min(7, @as(usize, @intFromFloat(@max(0.0, p) * 8)));
    }
    pub fn label(h: *History, depth: usize, raw: f64, correct: bool) void {
        const b = &h.bins[depth][bin(raw)];
        b.trials += 1;
        b.hits += @intFromBool(correct);
        h.labeled += 1;
    }
    pub fn observeVerify(h: *History, rows: usize, ms: f64) void {
        if (rows >= 1 and rows <= h.verifier_ms.len) h.verifier_ms[rows - 1].add(ms);
    }
    pub fn observePrice(h: *History, rows: usize, elapsed_ms: f64, startup_ms: f64) void {
        const extra = (elapsed_ms - startup_ms) / @as(f64, @floatFromInt(rows));
        h.extra_per_row.add(extra);
        h.width_extra[rows - 1].add(extra);
    }
    pub fn observeNext(h: *History, previous: usize, p: f64, next: f64) void {
        h.next_confidence[previous][bin(p)].add(next);
    }
    pub fn observeOutcome(h: *History, prev: usize, p: f64, next: f64) void {
        h.outcomes[prev][bin(p)][bin(next) / 2].add(next);
    }
    pub fn chance(h: *const History, depth: usize, raw: f64, calibrated: bool) f64 {
        if (!calibrated) return raw;
        const b = h.bins[depth][bin(raw)];
        // Eight pseudo-observations prevent a single early miss from deciding a bin.
        return (8 * raw + @as(f64, @floatFromInt(b.hits))) / (8 + @as(f64, @floatFromInt(b.trials)));
    }
    pub fn cost(h: *const History, rows: usize, start_ms: f64, draft_ms: f64) f64 {
        // Only other widths recenter this prior. Its own observations enter once below.
        const own = h.width_extra[rows - 1];
        const other_n = h.extra_per_row.count - own.count;
        const extra = (h.extra_per_row.total - own.total) / (8.0 + @as(f64, @floatFromInt(other_n)));
        const prior = @max(1.1, start_ms + @as(f64, @floatFromInt(rows)) * extra);
        return h.verifier_ms[rows - 1].estimate(prior, 8) + @as(f64, @floatFromInt(rows - 1)) * draft_ms;
    }
};

pub const reference_rate: f64 = 0.04704;

/// Estimate the request's emitted intervals per millisecond using completed
/// rounds only. Eight startup-priced rounds give the initial reference a
/// diminishing weight. The server already clears these counters on KV reuse.
pub fn requestRate(verify_passes: u64, accepted: u64, elapsed_ms: f64, startup_ms: f64) f64 {
    if (verify_passes == 0 or !(elapsed_ms > 0) or !(startup_ms > 0)) return reference_rate;
    const prior_ms = 8 * startup_ms;
    const intervals: f64 = @floatFromInt(verify_passes + accepted);
    return (reference_rate * prior_ms + intervals) / (prior_ms + elapsed_ms);
}

test "request opportunity starts at the reference and follows realized interval yield" {
    try std.testing.expectEqual(reference_rate, requestRate(0, 0, 200, 60));
    try std.testing.expectEqual(reference_rate, requestRate(2, 4, 0, 60));
    const slower = requestRate(12, 24, 1000, 60);
    try std.testing.expect(slower > 0.036 and slower < reference_rate);
    const more_observations = requestRate(120, 240, 10000, 60);
    try std.testing.expect(more_observations < slower and more_observations > 0.036);
    try std.testing.expect(requestRate(12, 60, 1000, 60) > reference_rate);
}

pub const Window = struct {
    mass: f64 = 1,
    useful: f64 = 1,
    // Generated tokens per millisecond on the reference workload. Zero selects per-window throughput.
    opportunity_rate: f64 = 0,
    best_score: f64 = -std.math.inf(f64),
    best_count: usize = 1,

    fn score(w: Window, useful: f64, price_ms: f64) f64 {
        if (w.opportunity_rate == 0) return useful / price_ms;
        return useful - w.opportunity_rate * price_ms;
    }

    pub fn includePlain(w: *Window, price_ms: f64) void {
        w.best_score = w.score(1, price_ms);
        w.best_count = 0;
    }

    pub fn add(w: *Window, count: usize, chance: f64, price: f64) void {
        w.mass *= chance;
        w.useful += w.mass;
        const value = w.score(w.useful, price);
        if (value > w.best_score) {
            w.best_score = value;
            w.best_count = count;
        }
    }

    /// Expected net value of inspecting another prediction. Its actual confidence
    /// is available before choosing which prefix to verify, including the current prefix.
    pub fn inspect(w: Window, h: *const History, count: usize, limit: usize, last: f64, prices: anytype, draft_ms: f64) f64 {
        if (count == limit) return -std.math.inf(f64);
        const forecasts = h.outcomes[count - 1][History.bin(last)];
        // Sparse bins fall back to six observations centered on the historical forecast.
        const prior = @min(0.96, 0.52 + 0.40 * last);
        const centers = [_]f64{ 0.125, 0.375, 0.625, 0.925 };
        var weights: [4]f64 = undefined;
        var sum: f64 = 0;
        for (centers, 0..) |center, i| {
            const d = (center - prior) / 0.26;
            weights[i] = @exp(-0.5 * d * d);
            sum += weights[i];
        }
        const price = h.cost(count + 2, prices[count + 1].ms, 0);
        var expected: f64 = 0;
        var observations: f64 = 0;
        for (forecasts, 0..) |distribution, i| {
            const pseudo = 6 * weights[i] / sum;
            const weight = pseudo + @as(f64, @floatFromInt(distribution.count));
            const p = distribution.estimate(centers[i], pseudo);
            var next = w;
            next.add(count + 1, h.chance(count, p, true), price);
            const future = next.inspect(h, count + 1, limit, p, prices, draft_ms);
            expected += weight * @max(next.best_score, future);
            observations += weight;
        }
        return expected / observations - w.opportunity_rate * draft_ms;
    }

    /// Price the option of buying another MTP step. A strong prefix can sustain
    /// several cheap later rows even when the immediately next row is expensive.
    pub fn extend(w: Window, h: *const History, count: usize, limit: usize, last: f64, prices: anytype, draft_ms: f64, calibrated: bool) bool {
        var mass = w.mass;
        var useful = w.useful;
        var previous = last;
        for (count..limit) |j| {
            const prior = @min(0.96, 0.52 + 0.40 * previous);
            const forecast = h.next_confidence[j - 1][History.bin(previous)].estimate(prior, 12);
            previous = forecast;
            mass *= h.chance(j, forecast, calibrated);
            useful += mass;
            // Already computed proposals have no remaining draft cost. Only a future step must pay it.
            const price = if (w.opportunity_rate == 0) h.cost(j + 2, prices[j + 1].ms, draft_ms) else h.cost(j + 2, prices[j + 1].ms, 0) + @as(f64, @floatFromInt(j + 1 - count)) * draft_ms;
            if (w.score(useful, price) > w.best_score) return true;
        }
        return false;
    }
};

test "a costly low-confidence proposal retains the previous best prefix" {
    var w: Window = .{};
    w.add(1, 0.95, 45);
    w.add(2, 0.95, 56);
    w.add(3, 0.1, 70);
    try std.testing.expectEqual(@as(usize, 2), w.best_count);
    var h: History = .{};
    h.label(1, 0.8, false);
    try std.testing.expect(h.chance(1, 0.8, true) < 0.8);
    try std.testing.expectEqual(@as(f64, 0.8), h.chance(1, 0.8, false));
}

test "marginal verification gain pays only for future drafting" {
    var w: Window = .{ .opportunity_rate = 0.04704 };
    w.add(1, 0.90, 43);
    try std.testing.expect(w.best_score < 0);
    const h: History = .{};
    const prices = [_]struct { ms: f64 }{ .{ .ms = 34 }, .{ .ms = 43 }, .{ .ms = 54 } };
    try std.testing.expect(w.extend(&h, 1, 2, 0.90, prices, 1, true));
    try std.testing.expect(!w.extend(&h, 1, 2, 0.90, prices, 10, true));
    w.add(2, 0.70, 54);
    try std.testing.expectEqual(@as(usize, 2), w.best_count);
}

test "a plain verifier pass can beat a weak first guess while a strong guess pays for its row" {
    var low: Window = .{ .opportunity_rate = 0.04704 };
    low.includePlain(35);
    var high = low;
    low.add(1, 0.25, 44);
    high.add(1, 0.80, 44);
    try std.testing.expectEqual(@as(usize, 0), low.best_count);
    try std.testing.expectEqual(@as(usize, 1), high.best_count);
}

test "inspection can buy a draw when only its confident outcome is worth verifying" {
    var h: History = .{};
    var w: Window = .{ .opportunity_rate = 0.05 };
    w.add(1, 1, 40);
    const prices = [_]struct { ms: f64 }{ .{ .ms = 30 }, .{ .ms = 40 }, .{ .ms = 52 } };
    for (0..100) |_| {
        h.observeNext(0, 1, 0.1);
        h.observeNext(0, 1, 0.99);
        h.observeOutcome(0, 1, 0.1);
        h.observeOutcome(0, 1, 0.99);
    }
    try std.testing.expect(!w.extend(&h, 1, 2, 1, prices, 1, true));
    try std.testing.expect(w.inspect(&h, 1, 2, 1, prices, 1) > w.best_score);
    try std.testing.expect(w.inspect(&h, 1, 2, 1, prices, 10) < w.best_score);
}

test "forecast pools only observations from other widths" {
    var h: History = .{};
    h.observeVerify(2, 64);
    h.observePrice(2, 64, 46);
    try std.testing.expectEqual(@as(f64, 64), h.cost(4, 60, 0));
    try std.testing.expectEqual(@as(f64, 48), h.cost(2, 46, 0));
}
