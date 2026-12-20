//! Choose between four-row and wide verification using observed useful tokens per wall millisecond.
const std = @import("std");

const Arm = struct {
    trials: u32 = 0,
    tokens: u64 = 0,
    ms: f64 = 0,
    recent_tokens: f64 = 0,
    recent_ms: f64 = 0,

    fn add(a: *Arm, tokens: usize, ms: f64) void {
        a.trials += 1;
        a.tokens += tokens;
        a.ms += ms;
        a.recent_tokens = 0.96 * a.recent_tokens + @as(f64, @floatFromInt(tokens));
        a.recent_ms = 0.96 * a.recent_ms + ms;
    }
    fn price(a: Arm) f64 {
        // A common prior dampens decisions made from a few easy or difficult positions.
        return (24 + a.recent_tokens) / (510 + a.recent_ms);
    }
};

pub const Policy = struct {
    arms: [2]Arm = @splat(.{}),
    active: usize = 0,
    anchor: usize = 0,
    began: ?i128 = null,
    random: u32 = 0xa8835e71,

    pub fn begin(h: *Policy, pos: usize, now_ns: i128) usize {
        if (h.began) |prev| {
            if (pos > h.anchor and now_ns > prev) {
                const elapsed = @as(f64, @floatFromInt(now_ns - prev)) / 1e6;
                h.arms[h.active].add(pos - h.anchor, elapsed);
            }
        }
        h.began = now_ns;
        h.anchor = pos;
        h.random ^= h.random << 13;
        h.random ^= h.random >> 17;
        h.random ^= h.random << 5;
        if (@min(h.arms[0].trials, h.arms[1].trials) < 10) {
            h.active = if (h.arms[0].trials == h.arms[1].trials) h.random & 1 else @intFromBool(h.arms[1].trials < h.arms[0].trials);
        } else {
            const faster: usize = @intFromBool(h.arms[1].price() >= h.arms[0].price());
            h.active = if (h.random & 7 == 0) 1 - faster else faster;
        }
        return h.active;
    }
};

test "equal-cost arms favor the one actually committing more tokens" {
    var h: Policy = .{};
    var pos: usize = 4096;
    var t: i128 = 100;
    for (0..120) |_| {
        const arm = h.begin(pos, t);
        pos += if (arm == 1) @as(usize, 4) else 2;
        t += 60_000_000;
    }
    try std.testing.expect(h.arms[1].trials > 75);
    try std.testing.expect(h.arms[0].trials >= 10);
    try std.testing.expectEqual(@as(u32, 119), h.arms[0].trials + h.arms[1].trials);
}
