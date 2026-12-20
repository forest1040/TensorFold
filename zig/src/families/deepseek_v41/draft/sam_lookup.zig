//! O(1) Online Suffix Automaton (`SamLookup`) for zero-GPU-DRAM copy drafting (< 5 us per step).
//! Maintains exact longest-matching suffix end positions online as prompt and generated tokens arrive.
const std = @import("std");

pub const Match = struct {
    len: usize = 0,
    end: usize = 0, // index in `tokens` immediately AFTER the earlier match (continuation starts here)
};

const InlineEdge = struct { tok: u32, to: u32 };
const inline_cap = 4;

const State = struct {
    len: u32 = 0,
    link: i32 = -1,
    end_pos: u32 = 0, // latest end index (+1) where this state occurred in history
    prev_end_pos: u32 = 0, // previous end index (+1) strictly before latest update
    n_inline: u8 = 0,
    edges: [inline_cap]InlineEdge = undefined,
    overflow: ?std.AutoHashMapUnmanaged(u32, u32) = null,

    fn get(s: *const State, tok: u32) ?u32 {
        for (s.edges[0..s.n_inline]) |e| if (e.tok == tok) return e.to;
        if (s.overflow) |*ov| return ov.get(tok);
        return null;
    }

    fn put(s: *State, gpa: std.mem.Allocator, tok: u32, to: u32) !void {
        for (s.edges[0..s.n_inline]) |*e| if (e.tok == tok) {
            e.to = to;
            return;
        };
        if (s.n_inline < inline_cap) {
            s.edges[s.n_inline] = .{ .tok = tok, .to = to };
            s.n_inline += 1;
            return;
        }
        if (s.overflow == null) s.overflow = .empty;
        try s.overflow.?.put(gpa, tok, to);
    }

    fn cloneEdges(src: *const State, gpa: std.mem.Allocator, dst: *State) !void {
        dst.n_inline = src.n_inline;
        dst.edges = src.edges;
        if (src.overflow) |*ov| {
            var copy: std.AutoHashMapUnmanaged(u32, u32) = .empty;
            try copy.ensureTotalCapacity(gpa, ov.count());
            var it = ov.iterator();
            while (it.next()) |kv| copy.putAssumeCapacity(kv.key_ptr.*, kv.value_ptr.*);
            dst.overflow = copy;
        } else {
            dst.overflow = null;
        }
    }

    fn deinit(s: *State, gpa: std.mem.Allocator) void {
        if (s.overflow) |*ov| ov.deinit(gpa);
    }
};

pub const SamLookup = struct {
    gpa: std.mem.Allocator,
    tokens: std.ArrayList(u32) = .empty,
    states: std.ArrayList(State) = .empty,
    last: u32 = 0,
    /// Online query cursor tracking the longest suffix of `tokens` that already appeared earlier.
    cur_state: u32 = 0,
    cur_len: usize = 0,
    match_end: usize = 0,
    /// Cap total states to bound RAM on extreme contexts (e.g., 1M tokens).
    max_states: usize = 524_288,

    pub fn init(gpa: std.mem.Allocator) !SamLookup {
        var sam: SamLookup = .{ .gpa = gpa };
        try sam.states.append(gpa, .{ .len = 0, .link = -1, .end_pos = 0 });
        return sam;
    }

    pub fn deinit(sam: *SamLookup) void {
        for (sam.states.items) |*st| st.deinit(sam.gpa);
        sam.states.deinit(sam.gpa);
        sam.tokens.deinit(sam.gpa);
    }

    pub fn reset(sam: *SamLookup) void {
        for (sam.states.items) |*st| st.deinit(sam.gpa);
        sam.states.clearRetainingCapacity();
        sam.tokens.clearRetainingCapacity();
        sam.states.appendAssumeCapacity(.{ .len = 0, .link = -1, .end_pos = 0 });
        sam.last = 0;
        sam.cur_state = 0;
        sam.cur_len = 0;
        sam.match_end = 0;
    }

    /// Append a slice of tokens, updating both the SAM and the online match cursor in amortized O(1)/token.
    pub fn extend(sam: *SamLookup, toks: []const u32) !void {
        for (toks) |tok| try sam.push(tok);
    }

    /// Append one token: first advance the match cursor against the EXISTING automaton (strictly earlier occurrences),
    /// then insert the token into the automaton so future tokens can match it.
    pub fn push(sam: *SamLookup, tok: u32) !void {
        // 1. Advance online match cursor on existing history (strictly before current token!)
        var st = sam.cur_state;
        var l = sam.cur_len;
        while (st != 0 and sam.states.items[st].get(tok) == null) {
            const lnk = sam.states.items[st].link;
            st = if (lnk < 0) 0 else @intCast(lnk);
            l = sam.states.items[st].len;
        }
        if (sam.states.items[st].get(tok)) |nxt| {
            st = nxt;
            l += 1;
        } else {
            st = 0;
            l = 0;
        }
        sam.cur_state = st;
        sam.cur_len = l;
        sam.match_end = if (st != 0) sam.states.items[st].end_pos else 0;

        // 2. Append token to history buffer
        try sam.tokens.append(sam.gpa, tok);
        const end_pos: u32 = @intCast(sam.tokens.items.len);

        // 3. Standard online SAM extension (bounded by max_states)
        if (sam.states.items.len + 2 > sam.max_states) return;
        const cur: u32 = @intCast(sam.states.items.len);
        try sam.states.append(sam.gpa, .{
            .len = sam.states.items[sam.last].len + 1,
            .link = 0,
            .end_pos = end_pos,
        });

        var p: i32 = @intCast(sam.last);
        while (p != -1) {
            const pu: u32 = @intCast(p);
            if (sam.states.items[pu].get(tok) != null) break;
            try sam.states.items[pu].put(sam.gpa, tok, cur);
            p = sam.states.items[pu].link;
        }
        if (p == -1) {
            sam.states.items[cur].link = 0;
        } else {
            const pu: u32 = @intCast(p);
            const q = sam.states.items[pu].get(tok).?;
            if (sam.states.items[pu].len + 1 == sam.states.items[q].len) {
                sam.states.items[cur].link = @intCast(q);
            } else {
                const clone: u32 = @intCast(sam.states.items.len);
                try sam.states.append(sam.gpa, .{
                    .len = sam.states.items[pu].len + 1,
                    .link = sam.states.items[q].link,
                    .end_pos = sam.states.items[q].end_pos,
                    .prev_end_pos = sam.states.items[q].prev_end_pos,
                });
                try State.cloneEdges(&sam.states.items[q], sam.gpa, &sam.states.items[clone]);
                while (p != -1) {
                    const pu2: u32 = @intCast(p);
                    if (sam.states.items[pu2].get(tok) != q) break;
                    try sam.states.items[pu2].put(sam.gpa, tok, clone);
                    p = sam.states.items[pu2].link;
                }
                sam.states.items[q].link = @intCast(clone);
                sam.states.items[cur].link = @intCast(clone);
            }
        }
        sam.last = cur;
        // Propagate latest end_pos up the suffix link chain, preserving prev_end_pos for strictly-earlier queries.
        var up = sam.states.items[cur].link;
        var hops: usize = 0;
        while (up > 0 and hops < 4096) : (hops += 1) {
            const uu: u32 = @intCast(up);
            if (sam.states.items[uu].end_pos != end_pos) {
                sam.states.items[uu].prev_end_pos = sam.states.items[uu].end_pos;
                sam.states.items[uu].end_pos = end_pos;
            }
            up = sam.states.items[uu].link;
        }
        // Keep cur_state normalized if it was split by a clone above.
        while (sam.cur_state != 0) {
            const lnk = sam.states.items[sam.cur_state].link;
            if (lnk > 0 and sam.states.items[@intCast(lnk)].len >= sam.cur_len) {
                sam.cur_state = @intCast(lnk);
            } else break;
        }
    }

    /// O(1) longest earlier suffix match: returns match length and continuation start index in `tokens`.
    pub fn longestMatch(sam: *const SamLookup) Match {
        if (sam.cur_len == 0 or sam.cur_state == 0) return .{};
        const ep = sam.match_end;
        if (ep == 0 or ep >= sam.tokens.items.len) return .{};
        return .{ .len = sam.cur_len, .end = ep };
    }

    /// Longest earlier suffix match capped at `max_n`, returning the latest earlier occurrence of that exact length.
    pub fn longestMatchMax(sam: *const SamLookup, max_n: usize) Match {
        if (sam.cur_len == 0 or sam.cur_state == 0 or max_n == 0) return .{};
        const want = @min(sam.cur_len, max_n);
        if (want == sam.cur_len) return sam.longestMatch();
        var st = sam.cur_state;
        while (st != 0) {
            const lnk = sam.states.items[st].link;
            if (lnk > 0 and sam.states.items[@intCast(lnk)].len >= want) {
                st = @intCast(lnk);
            } else break;
        }
        const s = sam.states.items[st];
        const cur_len_toks: u32 = @intCast(sam.tokens.items.len);
        const ep: usize = if (s.end_pos < cur_len_toks) s.end_pos else s.prev_end_pos;
        if (ep == 0 or ep >= sam.tokens.items.len) return .{};
        return .{ .len = want, .end = ep };
    }

    /// P12 (`lapilli #40`): Most-recent-match biased O(1) suffix match.
    /// Walks bounded suffix links (`<= 64` hops) from `cur_state` and prefers a strictly more recent earlier
    /// occurrence whenever its match length satisfies `len >= min_match` and `len * 2 >= longest_len` (so local
    /// edits / recent JSON/code blocks win over stale earlier occurrences without discarding long verbatim copies).
    pub fn recentMatch(sam: *const SamLookup, min_match: usize) Match {
        const longest = sam.longestMatch();
        if (sam.cur_len == 0 or sam.cur_state == 0) return .{};
        const cur_len_toks: u32 = @intCast(sam.tokens.items.len);
        var best = longest;
        const floor_len = @max(min_match, 1);
        var up: i32 = sam.states.items[sam.cur_state].link;
        var hops: usize = 0;
        while (up > 0 and hops < 64) : (hops += 1) {
            const u: u32 = @intCast(up);
            const s = sam.states.items[u];
            if (s.len < floor_len) break;
            const ep: usize = if (s.end_pos < cur_len_toks) s.end_pos else s.prev_end_pos;
            if (ep > 0 and ep < cur_len_toks) {
                if (best.len == 0) {
                    best = .{ .len = s.len, .end = ep };
                } else if (ep > best.end and @as(usize, s.len) * 2 >= longest.len) {
                    best = .{ .len = s.len, .end = ep };
                }
            }
            up = s.link;
        }
        return best;
    }

    /// O(1) draft proposal: copies up to `out.len` continuation tokens using most-recent-match bias when match_len >= `min_match`.
    pub fn propose(sam: *const SamLookup, min_match: usize, out: []u32) struct { count: usize, match_len: usize } {
        const m = sam.recentMatch(min_match);
        if (m.len < min_match or out.len == 0) return .{ .count = 0, .match_len = m.len };
        const t = sam.tokens.items;
        var n: usize = 0;
        while (n < out.len) : (n += 1) {
            const idx = m.end + n;
            const tok = if (idx < t.len) t[idx] else out[idx - t.len];
            if (tok >= (1 << 24)) break; // never draft virtual image IDs
            out[n] = tok;
        }
        return .{ .count = n, .match_len = m.len };
    }
};

test "SamLookup finds exact longest suffix match and continuation in O(1)" {
    const gpa = std.testing.allocator;
    var sam = try SamLookup.init(gpa);
    defer sam.deinit();

    // Prompt contains a function pattern, then generation repeats its prefix
    try sam.extend(&.{ 10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40 });
    var buf: [4]u32 = undefined;
    const p = sam.propose(4, &buf);
    try std.testing.expectEqual(@as(usize, 4), p.match_len);
    try std.testing.expectEqual(@as(usize, 4), p.count);
    try std.testing.expectEqualSlices(u32, &.{ 50, 60, 70, 99 }, buf[0..p.count]);
}

test "P12 SamLookup recentMatch biases toward most-recent edited occurrence without breaking long verbatim copies" {
    const gpa = std.testing.allocator;
    var sam = try SamLookup.init(gpa);
    defer sam.deinit();

    // Earlier stale occurrence (6-token match [1,2,3,4,5,6] -> old continuation [90,91])
    // Later edited occurrence (4-token suffix [3,4,5,6] -> fresh continuation [70,71], 4*2 >= 6)
    try sam.extend(&.{
        1, 2, 3, 4, 5, 6, 90, 91, 92, // stale version
        80, 81, 3, 4, 5, 6, 70, 71, 72, // newer edited version
        1, 2, 3, 4, 5, 6, // query suffix matches 6 tokens stale AND 4 tokens recent
    });
    const longest = sam.longestMatch();
    try std.testing.expectEqual(@as(usize, 6), longest.len);
    try std.testing.expectEqual(@as(usize, 6), longest.end); // points at stale 90

    var buf: [3]u32 = undefined;
    const p = sam.propose(4, &buf);
    try std.testing.expectEqual(@as(usize, 4), p.match_len);
    try std.testing.expectEqualSlices(u32, &.{ 70, 71, 72 }, buf[0..p.count]);

    // Long verbatim copy (10 tokens) must NOT be overridden by a short 3-token recent suffix (3*2 < 10).
    sam.reset();
    try sam.extend(&.{
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 200, 201, // 10-token verbatim block
        99, 17, 18, 19, 300, 301, // tiny 3-token recent echo
        10, 11, 12, 13, 14,  15,
        16, 17, 18, 19,
    });
    const p2 = sam.propose(3, &buf);
    try std.testing.expectEqual(@as(usize, 10), p2.match_len);
    try std.testing.expectEqualSlices(u32, &.{ 200, 201, 99 }, buf[0..p2.count]);
}
