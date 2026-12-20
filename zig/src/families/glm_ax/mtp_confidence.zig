//! Host normalization of a single native BF16 MTP head on the 80-core M5 Ultra.
const std = @import("std");

pub const Table = [65536]f64;

fn value(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

pub fn init(table: *Table) void {
    for (table, 0..) |*entry, i| {
        const x = value(@intCast(i));
        entry.* = if (x >= -96 and x <= 72) @exp(@as(f64, x)) else 0;
    }
}

pub fn reference(scores: []const u16, winner: usize) f64 {
    const peak = value(scores[winner]);
    var mass: f64 = 0;
    for (scores) |word| {
        const delta = value(word) - peak;
        if (delta > -24) mass += @exp(delta);
    }
    return 1 / mass;
}

pub fn probability(table: *const Table, scores: []const u16, winner: usize) f64 {
    const peak = value(scores[winner]);
    if (!(peak >= -72 and peak <= 72)) return reference(scores, winner);
    // Four independent accumulators keep scalar table lookups off a single dependency chain.
    var sums: [4]f64 = @splat(0);
    var i: usize = 0;
    while (i + 4 <= scores.len) : (i += 4) {
        inline for (0..4) |j| {
            const word = scores[i + j];
            if (value(word) - peak > -24) sums[j] += table[word];
        }
    }
    for (scores[i..]) |word| {
        if (value(word) - peak > -24) sums[0] += table[word];
    }
    return table[scores[winner]] / ((sums[0] + sums[1]) + (sums[2] + sums[3]));
}

test "BF16 normalization covers ties, the truncation boundary and an extreme peak" {
    const t = try std.testing.allocator.create(Table);
    defer std.testing.allocator.destroy(t);
    init(t);
    const rows = [_][7]f32{
        .{ 9, 1, 9, -15, -14.9375, 0, -80 },
        .{ -72, -96, -95.5, -72, -73, -90, -100 },
        .{ 100, 99, 100, 50, 0, -40, -100 },
    };
    for (rows) |row| {
        var words: [7]u16 = undefined;
        for (row, &words) |x, *w| w.* = @truncate(@as(u32, @bitCast(x)) >> 16);
        try std.testing.expectApproxEqAbs(reference(&words, 0), probability(t, &words, 0), 2e-7);
    }
}
