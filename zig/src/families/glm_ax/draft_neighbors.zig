//! Request-local correction of native MTP logits using earlier states with the same input token.
const std = @import("std");
const Signature = [4]u64;

pub fn signature(hidden: []const u16) Signature {
    std.debug.assert(hidden.len == 6144);
    var sig: Signature = @splat(0);
    for (0..256) |i| {
        // 941 is coprime to 6144; the selected channels span the whole hidden row.
        const word = hidden[(941 * i + 37) % 6144];
        sig[i / 64] |= @as(u64, word >> 15) << @intCast(i % 64);
    }
    return sig;
}

const Entry = struct { sig: Signature, input: u32, next: u32 };
pub const Query = struct { sig: Signature, input: u32, original: u32, alternative: ?u32 = null };
pub const Memory = struct {
    allocator: std.mem.Allocator,
    wide: bool = false,
    alternatives: usize = 0,
    recoverable: usize = 0,
    records: [8192]Entry = undefined,
    written: usize = 0,
    pending: [8]Query = undefined,
    decisions: usize = 0,
    changed: usize = 0,
    gains: usize = 0,
    losses: usize = 0,

    pub fn store(m: *Memory, sig: Signature, input: u32, next: u32) void {
        m.records[m.written % m.records.len] = .{ .sig = sig, .input = input, .next = next };
        m.written += 1;
    }

    fn nearest(m: *const Memory, input: u32, sig: Signature) ?struct { id: u32, distance: usize } {
        var best: usize = if (m.wide) 112 else 68;
        var next: ?u32 = null;
        for (m.records[0..@min(m.records.len, m.written)]) |entry| {
            if (entry.input != input) continue;
            var dist: usize = 0;
            for (entry.sig, sig) |v, w| dist += @popCount(v ^ w);
            if (dist < best) {
                best = dist;
                next = entry.next;
            }
        }
        return .{ .id = next orelse return null, .distance = best };
    }

    fn score(word: u16) f32 {
        return @bitCast(@as(u32, word) << 16);
    }

    pub fn choose(m: *Memory, depth: usize, sig: Signature, input: u32, scores: []const u16, winner: u32, probability: *f64) u32 {
        m.pending[depth] = .{ .sig = sig, .input = input, .original = winner };
        const match = m.nearest(input, sig) orelse return winner;
        if (match.id >= scores.len) return winner;
        m.pending[depth].alternative = match.id;
        const gap: f64 = score(scores[winner]) - score(scores[match.id]);
        const boost = if (m.wide)
            @min(4.0, @as(f64, @floatFromInt(112 - match.distance)) / 8.0)
        else
            @min(3.0, @as(f64, @floatFromInt(68 - match.distance)) / 14.0);
        if (gap > boost) return winner;
        const old_mass = probability.* * @exp(-gap);
        const factor = @exp(boost);
        probability.* = @min(1.0, old_mass * factor / (1.0 + old_mass * (factor - 1.0)));
        m.decisions += 1;
        m.changed += @intFromBool(match.id != winner);
        return match.id;
    }

    pub fn observe(m: *Memory, depth: usize, offered: u32, teacher: u32) void {
        const q = m.pending[depth];
        if (q.alternative) |alt| {
            m.alternatives += @intFromBool(alt != q.original);
            m.recoverable += @intFromBool(alt != q.original and alt == teacher);
        }
        if (offered != q.original) {
            m.gains += @intFromBool(offered == teacher);
            m.losses += @intFromBool(q.original == teacher);
        }
        m.store(q.sig, q.input, teacher);
    }
};

test "an identical hidden signature corrects a near tie only after an observed continuation" {
    const a = std.testing.allocator;
    const m = try a.create(Memory);
    defer a.destroy(m);
    m.* = .{ .allocator = a };
    const scores = [_]u16{ 0x4000, 0x3f80, 0xc000 };
    const sig: Signature = @splat(0);
    var prob: f64 = 0.70;
    try std.testing.expectEqual(@as(u32, 0), m.choose(0, sig, 4, &scores, 0, &prob));
    m.observe(0, 0, 1);
    try std.testing.expectEqual(@as(u32, 0), m.choose(0, sig, 8, &scores, 0, &prob));
    try std.testing.expectEqual(@as(u32, 1), m.choose(1, sig, 4, &scores, 0, &prob));
    try std.testing.expect(prob > 0.8 and prob < 1);
    m.observe(1, 1, 1);
    try std.testing.expectEqual(@as(usize, 1), m.gains);
}

test "broader search reports an unchosen candidate later confirmed by the target" {
    const a = std.testing.allocator;
    const m = try a.create(Memory);
    defer a.destroy(m);
    m.* = .{ .allocator = a, .wide = true };
    const sig: Signature = @splat(0);
    const previous = Signature{ ~@as(u64, 0), 0xffff, 0, 0 };
    m.store(previous, 8, 1);
    var prob: f64 = 0.95;
    const chosen = m.choose(0, sig, 8, &.{ 0x4100, 0x4000 }, 0, &prob);
    try std.testing.expectEqual(@as(u32, 0), chosen);
    m.observe(0, chosen, 1);
    try std.testing.expectEqual(@as(usize, 1), m.recoverable);
    try std.testing.expectEqual(@as(usize, 0), m.gains);
}
