// The greedy and sampled picks over a logits row; kept apart from target.zig to keep it under the 600-line cap.
const std = @import("std");
const host = @import("dsv41");
const target_ = @import("target.zig");
const lanes = host.lanes;
const Target = target_.Target;

/// The keyed choice of a logits row over the whole vocabulary (greedy: the first maximum, ties to the lower id).
pub fn choose(t: *const Target, row: []const f32, draw: u64, smp: ?lanes.Sampling) !u32 {
    return chooseMasked(t, row, &.{}, draw, smp);
}

/// True when `bits` leaves every token in `0..vocab` allowed (empty slice = unconstrained).
pub fn allowsAllFor(bits: []const u32, vocab: usize) bool {
    if (bits.len == 0) return true;
    if (bits.len * 32 < vocab) return false;
    const full = vocab / 32;
    for (bits[0..full]) |w| if (w != std.math.maxInt(u32)) return false;
    const rem = vocab % 32;
    if (rem != 0) {
        const need = (@as(u32, 1) << @intCast(rem)) - 1;
        if ((bits[full] & need) != need) return false;
    }
    return true;
}

/// True when token `tok` is allowed by `bits` (tokens past `bits.len * 32` are disallowed).
pub fn allows(bits: []const u32, tok: usize) bool {
    const word = tok / 32;
    return word < bits.len and ((bits[word] >> @intCast(tok % 32)) & 1) != 0;
}

/// The keyed choice of a logits row restricted to tokens allowed by `bits` (empty `bits`: unconstrained).
/// Never mutates `row` so cached prompt logits and raw logprob extraction remain untouched.
pub fn chooseMasked(t: *const Target, row: []const f32, bits: []const u32, draw: u64, smp: ?lanes.Sampling) !u32 {
    const masked = !allowsAllFor(bits, row.len);
    const s = smp orelse return if (masked) argmaxMasked(row, bits) else argmax(row);
    if (s.temperature <= 0) return if (masked) argmaxMasked(row, bits) else argmax(row);
    const vals = t.pick_vals[0..row.len];
    fillVals(vals, row, if (masked) bits else &.{});
    var stack_buf: [128 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const id = lanes.sampling.choose(fba.allocator(), vals, t.pick_ids[0..row.len], draw, s) catch |err| blk: {
        if (err != error.OutOfMemory) return err;
        fillVals(vals, row, if (masked) bits else &.{});
        var arena = std.heap.ArenaAllocator.init(t.a);
        defer arena.deinit();
        break :blk try lanes.sampling.choose(arena.allocator(), vals, t.pick_ids[0..row.len], draw, s);
    };
    return @intCast(id);
}

/// Copies `row` into `vals`, setting grammar-disallowed tokens to `-inf` when `bits` is non-empty.
pub fn fillVals(vals: []f64, row: []const f32, bits: []const u32) void {
    if (bits.len == 0) {
        for (vals, row) |*v, x| v.* = x;
        return;
    }
    var i: usize = 0;
    while (i < row.len) {
        const w: u32 = if (i / 32 < bits.len) bits[i / 32] else 0;
        const end = @min(row.len, i + 32);
        if (w == std.math.maxInt(u32)) {
            for (vals[i..end], row[i..end]) |*v, x| v.* = x;
        } else if (w == 0) {
            @memset(vals[i..end], -std.math.inf(f64));
        } else {
            for (vals[i..end], row[i..end], 0..) |*v, x, b| {
                v.* = if (((w >> @intCast(b)) & 1) != 0) x else -std.math.inf(f64);
            }
        }
        i = end;
    }
}

/// The first maximum among tokens allowed by `bits` (ties to the lower id; all-disallowed returns 0).
pub fn argmaxMasked(row: []const f32, bits: []const u32) u32 {
    if (allowsAllFor(bits, row.len)) return argmax(row);
    var best: usize = 0;
    var best_val: f32 = -std.math.inf(f32);
    const words = @min(bits.len, (row.len + 31) / 32);
    for (bits[0..words], 0..) |w, wi| {
        if (w == 0) continue;
        var m = w;
        const base = wi * 32;
        while (m != 0) {
            const bit = @ctz(m);
            m &= m - 1;
            const tok = base + bit;
            if (tok >= row.len) break;
            const x = row[tok];
            if (x > best_val) {
                best_val = x;
                best = tok;
            }
        }
    }
    return @intCast(best);
}

/// The first maximum, ties to the lower id, in 16-wide steps; a row holding a NaN takes the scalar scan.
pub fn argmax(row: []const f32) u32 {
    const L = 16;
    const V = @Vector(L, f32);
    var top: V = @splat(-std.math.inf(f32));
    var nan = false;
    var i: usize = 0;
    while (i + L <= row.len) : (i += L) {
        const v: V = row[i..][0..L].*;
        nan = nan or @reduce(.Or, v != v);
        top = @max(top, v);
    }
    var m = @reduce(.Max, top);
    for (row[i..]) |x| {
        nan = nan or x != x;
        m = @max(m, x);
    }
    if (nan) return scan(row);
    var j: usize = 0;
    while (j + L <= row.len) : (j += L) {
        const v: V = row[j..][0..L].*;
        if (@reduce(.Or, v == @as(V, @splat(m)))) break;
    }
    while (j < row.len) : (j += 1) if (row[j] == m) return @intCast(j);
    return 0;
}

pub fn scan(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |x, i| if (x > row[best]) {
        best = i;
    };
    return @intCast(best);
}

test "argmax: the first maximum, NaN rows as the scalar scan" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const row = try a.alloc(f32, 129280);
    defer a.free(row);
    for (0..200) |k| {
        for (row) |*x| x.* = rnd.floatNorm(f32);
        if (k % 5 == 1) row[rnd.uintLessThan(usize, row.len)] = 9.0;
        if (k % 5 == 2) row[rnd.uintLessThan(usize, row.len)] = std.math.nan(f32);
        if (k % 5 == 3) @memset(row, -std.math.inf(f32));
        if (k % 5 == 4) row[rnd.uintLessThan(usize, 7)] = std.math.nan(f32);
        try std.testing.expectEqual(scan(row), argmax(row));
    }
}

test "argmaxMasked and fillVals: match explicit -inf masking including short masks and ties" {
    const a = std.testing.allocator;
    const V: usize = 100;
    var row: [V]f32 = undefined;
    for (&row, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) - 50.0;
    // Token 99 has highest logit (+49), but allow only tokens {3, 35, 67}
    var bits = [_]u32{ 0, 0, 0, 0 };
    bits[3 / 32] |= @as(u32, 1) << (3 % 32);
    bits[35 / 32] |= @as(u32, 1) << (35 % 32);
    bits[67 / 32] |= @as(u32, 1) << (67 % 32);
    try std.testing.expectEqual(@as(u32, 67), argmaxMasked(&row, &bits));
    // Tie break to lower allowed id
    row[35] = row[67];
    try std.testing.expectEqual(@as(u32, 35), argmaxMasked(&row, &bits));
    // Short bitmask (only 1 word, all 1s): tokens >= 32 are disallowed!
    const short_all = [_]u32{std.math.maxInt(u32)};
    try std.testing.expect(!allowsAllFor(&short_all, V));
    try std.testing.expectEqual(@as(u32, 31), argmaxMasked(&row, &short_all));
    // Full allow mask (trailing bits outside V ignored)
    const full_mask = [_]u32{ std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32), 0xF };
    try std.testing.expect(allowsAllFor(&full_mask, V));
    try std.testing.expectEqual(@as(u32, 99), argmaxMasked(&row, &full_mask));
    // fillVals sets disallowed to -inf and leaves allowed intact
    const vals = try a.alloc(f64, V);
    defer a.free(vals);
    fillVals(vals, &row, &bits);
    for (vals, 0..) |v, i| {
        if (i == 3 or i == 35 or i == 67) {
            try std.testing.expectEqual(@as(f64, row[i]), v);
        } else {
            try std.testing.expect(std.math.isNegativeInf(v));
        }
    }
}
