//! SiOQ v0.8 `SamLookup` — O(1) Amortized Suffix Automaton Speculative Draft Matcher
//!
//! Zero-GPU-DRAM suffix matcher over `u32` token streams for code/JSON editing and
//! repetitive generation bursts. Designed for sub-5 µs lookups with fixed-arena storage
//! (zero heap allocations during `extend` or `matchContinuation` hot paths).

const std = @import("std");

pub const SamLookup = struct {
    const Edge = struct {
        token: u32,
        next: u32,
    };

    const State = struct {
        len: u32 = 0,
        link: i32 = -1,
        first_pos: u32 = 0,
        last_pos: u32 = 0,
        prev_last_pos: u32 = 0,
        edge_head: u32 = INVALID,
    };

    const EdgeNode = struct {
        token: u32,
        target: u32,
        next_edge: u32,
    };

    const INVALID: u32 = std.math.maxInt(u32);

    alloc: std.mem.Allocator,
    max_tokens: u32,
    tokens: []u32,
    token_len: u32 = 0,
    states: []State,
    state_count: u32 = 1,
    edges: []EdgeNode,
    edge_count: u32 = 0,
    last_state: u32 = 0,

    pub fn init(alloc: std.mem.Allocator, max_tokens: u32) !SamLookup {
        if (max_tokens < 4) return error.InvalidArg;
        const max_states = max_tokens * 2 + 2;
        const max_edges = max_tokens * 3 + 4;
        const tokens = try alloc.alloc(u32, max_tokens);
        errdefer alloc.free(tokens);
        const states = try alloc.alloc(State, max_states);
        errdefer alloc.free(states);
        const edges = try alloc.alloc(EdgeNode, max_edges);
        errdefer alloc.free(edges);

        var sam = SamLookup{
            .alloc = alloc,
            .max_tokens = max_tokens,
            .tokens = tokens,
            .states = states,
            .edges = edges,
        };
        sam.reset();
        return sam;
    }

    pub fn deinit(self: *SamLookup) void {
        self.alloc.free(self.tokens);
        self.alloc.free(self.states);
        self.alloc.free(self.edges);
    }

    pub fn reset(self: *SamLookup) void {
        self.token_len = 0;
        self.state_count = 1;
        self.edge_count = 0;
        self.last_state = 0;
        self.states[0] = .{
            .len = 0,
            .link = -1,
            .first_pos = 0,
            .last_pos = 0,
            .prev_last_pos = 0,
            .edge_head = INVALID,
        };
    }

    fn findEdge(self: *const SamLookup, state_idx: u32, tok: u32) ?u32 {
        var e = self.states[state_idx].edge_head;
        while (e != INVALID) {
            if (self.edges[e].token == tok) return self.edges[e].target;
            e = self.edges[e].next_edge;
        }
        return null;
    }

    fn setEdge(self: *SamLookup, state_idx: u32, tok: u32, target: u32) void {
        var e = self.states[state_idx].edge_head;
        while (e != INVALID) {
            if (self.edges[e].token == tok) {
                self.edges[e].target = target;
                return;
            }
            e = self.edges[e].next_edge;
        }
        const idx = self.edge_count;
        self.edge_count += 1;
        self.edges[idx] = .{
            .token = tok,
            .target = target,
            .next_edge = self.states[state_idx].edge_head,
        };
        self.states[state_idx].edge_head = idx;
    }

    fn cloneEdges(self: *SamLookup, dst_state: u32, src_state: u32) void {
        var e = self.states[src_state].edge_head;
        while (e != INVALID) {
            const node = self.edges[e];
            self.setEdge(dst_state, node.token, node.target);
            e = node.next_edge;
        }
    }

    /// Append a single token in O(1) amortized time (zero heap allocations).
    pub fn extend(self: *SamLookup, tok: u32) void {
        if (self.token_len >= self.max_tokens or
            self.state_count + 2 >= self.states.len or
            self.edge_count + 64 >= self.edges.len)
        {
            // Keep the most recent half of the window when capacity is reached
            const keep = self.token_len / 2;
            const start = self.token_len - keep;
            var tmp_start = start;
            var saved: [2048]u32 = undefined;
            const n_keep = @min(keep, @as(u32, saved.len));
            tmp_start = self.token_len - n_keep;
            @memcpy(saved[0..n_keep], self.tokens[tmp_start..self.token_len]);
            self.reset();
            for (saved[0..n_keep]) |t| self.extendUnchecked(t);
        }
        self.extendUnchecked(tok);
    }

    fn extendUnchecked(self: *SamLookup, tok: u32) void {
        const pos = self.token_len;
        self.tokens[pos] = tok;
        self.token_len += 1;

        const cur = self.state_count;
        self.state_count += 1;
        self.states[cur] = .{
            .len = self.states[self.last_state].len + 1,
            .link = 0,
            .first_pos = pos,
            .last_pos = pos,
            .prev_last_pos = pos,
            .edge_head = INVALID,
        };

        var p: i32 = @intCast(self.last_state);
        while (p != -1) {
            const pu: u32 = @intCast(p);
            if (self.findEdge(pu, tok) != null) break;
            self.setEdge(pu, tok, cur);
            p = self.states[pu].link;
        }

        if (p == -1) {
            self.states[cur].link = 0;
        } else {
            const pu: u32 = @intCast(p);
            const q = self.findEdge(pu, tok).?;
            if (self.states[pu].len + 1 == self.states[q].len) {
                self.states[cur].link = @intCast(q);
            } else {
                const clone = self.state_count;
                self.state_count += 1;
                self.states[clone] = .{
                    .len = self.states[pu].len + 1,
                    .link = self.states[q].link,
                    .first_pos = self.states[q].first_pos,
                    .last_pos = self.states[q].last_pos,
                    .prev_last_pos = self.states[q].prev_last_pos,
                    .edge_head = INVALID,
                };
                self.cloneEdges(clone, q);
                var pp: i32 = p;
                while (pp != -1) {
                    const ppu: u32 = @intCast(pp);
                    if (self.findEdge(ppu, tok) != q) break;
                    self.setEdge(ppu, tok, clone);
                    pp = self.states[ppu].link;
                }
                self.states[q].link = @intCast(clone);
                self.states[cur].link = @intCast(clone);
            }
        }
        self.last_state = cur;
        // P12 (`lapilli #40`): propagate most recent occurrence position up suffix links (bounded depth for O(1) lookup),
        // preserving `prev_last_pos` so queries ending at `token_len - 1` still hit the second-most-recent match rather than `first_pos`.
        var up: i32 = self.states[cur].link;
        var steps: u32 = 0;
        while (up > 0 and steps < 64) : (steps += 1) {
            const u: u32 = @intCast(up);
            if (self.states[u].last_pos == pos) break;
            self.states[u].prev_last_pos = self.states[u].last_pos;
            self.states[u].last_pos = pos;
            up = self.states[u].link;
        }
    }

    pub fn appendTokens(self: *SamLookup, toks: []const u32) void {
        for (toks) |t| self.extend(t);
    }

    pub const MatchResult = struct {
        matched_len: u32,
        draft_len: usize,
    };

    /// Finds the longest suffix of `query` present in the automaton (with >= `min_match_len` tokens)
    /// that has at least 1 continuation token, and copies up to `out_draft.len` continuation tokens.
    pub fn matchContinuation(
        self: *const SamLookup,
        query: []const u32,
        min_match_len: u32,
        out_draft: []u32,
    ) MatchResult {
        if (query.len < min_match_len or out_draft.len == 0 or self.token_len == 0) {
            return .{ .matched_len = 0, .draft_len = 0 };
        }

        // Walk the automaton from the tail of `query` (using at most the last 64 tokens for O(1) latency)
        const window_len = @min(query.len, 64);
        const tail = query[query.len - window_len ..];

        var state: u32 = 0;
        var cur_len: u32 = 0;
        for (tail) |tok| {
            while (state != 0 and self.findEdge(state, tok) == null) {
                const lnk = self.states[state].link;
                state = if (lnk < 0) 0 else @intCast(lnk);
                cur_len = self.states[state].len;
            }
            if (self.findEdge(state, tok)) |nxt| {
                state = nxt;
                cur_len += 1;
            } else {
                state = 0;
                cur_len = 0;
            }
        }

        // P12 (`lapilli #40`): climb suffix links with most-recent-match bias.
        // Prefer `last_pos` -> `prev_last_pos` -> `first_pos`, and allow a strictly more recent suffix-link
        // ancestor when its match length is >= `min_match_len` and at least half the longest valid match.
        var best_len: u32 = 0;
        var best_end: u32 = 0;
        var longest_valid: u32 = 0;
        var hops: u32 = 0;
        while (state != 0 and cur_len >= min_match_len and hops < 64) : (hops += 1) {
            const st = self.states[state];
            const candidates = [_]u32{ st.last_pos, st.prev_last_pos, st.first_pos };
            var cand_end: ?u32 = null;
            for (candidates) |end_pos| {
                if (end_pos + 1 < self.token_len) {
                    if (cand_end == null or end_pos > cand_end.?) cand_end = end_pos;
                }
            }
            if (cand_end) |ep| {
                if (best_len == 0) {
                    best_len = cur_len;
                    best_end = ep;
                    longest_valid = cur_len;
                } else if (ep > best_end and cur_len * 2 >= longest_valid) {
                    best_len = cur_len;
                    best_end = ep;
                }
            }
            const lnk = st.link;
            if (lnk <= 0) break;
            state = @intCast(lnk);
            cur_len = self.states[state].len;
        }
        if (best_len > 0) {
            const avail = self.token_len - (best_end + 1);
            const n = @min(@as(usize, avail), out_draft.len);
            @memcpy(out_draft[0..n], self.tokens[best_end + 1 .. best_end + 1 + n]);
            return .{ .matched_len = best_len, .draft_len = n };
        }
        return .{ .matched_len = 0, .draft_len = 0 };
    }
};

test "sam_lookup exact code/json continuation match, no-match fallback, and reset" {
    const alloc = std.testing.allocator;
    var sam = try SamLookup.init(alloc, 4096);
    defer sam.deinit();

    // Repeated JSON/code pattern: {"name": "sioq", "version": 8}
    const corpus = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30, 40, 99, 100 };
    sam.appendTokens(&corpus);

    var draft: [4]u32 = undefined;
    // Query ends with [10, 20, 30, 40] -> most recent occurrence is followed by [99, 100]
    const query1 = [_]u32{ 7, 8, 10, 20, 30, 40 };
    const m1 = sam.matchContinuation(&query1, 3, &draft);
    try std.testing.expectEqual(@as(u32, 4), m1.matched_len);
    try std.testing.expectEqual(@as(usize, 2), m1.draft_len);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 99, 100 }, draft[0..m1.draft_len]);

    // Query ends with [40, 50, 60] -> unique occurrence followed by [70, 80, 90, 10]
    const query2 = [_]u32{ 40, 50, 60 };
    const m2 = sam.matchContinuation(&query2, 3, &draft);
    try std.testing.expectEqual(@as(u32, 3), m2.matched_len);
    try std.testing.expectEqual(@as(usize, 4), m2.draft_len);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 70, 80, 90, 10 }, draft[0..m2.draft_len]);

    // Unseen suffix -> zero draft
    const query3 = [_]u32{ 500, 501, 502 };
    const m3 = sam.matchContinuation(&query3, 3, &draft);
    try std.testing.expectEqual(@as(u32, 0), m3.matched_len);
    try std.testing.expectEqual(@as(usize, 0), m3.draft_len);

    // Reset and reuse
    sam.reset();
    try std.testing.expectEqual(@as(u32, 0), sam.token_len);
    sam.appendTokens(&[_]u32{ 1, 2, 3, 4, 5 });
    const m4 = sam.matchContinuation(&[_]u32{ 1, 2, 3 }, 2, &draft);
    try std.testing.expectEqual(@as(u32, 3), m4.matched_len);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 4, 5 }, draft[0..m4.draft_len]);

    // P12 (lapilli #40): when the latest occurrence is the query itself (at token_len - 1),
    // prev_last_pos must select the second-most-recent occurrence rather than falling all the way back to first_pos!
    sam.reset();
    sam.appendTokens(&[_]u32{
        10, 20, 30, 100, 101, // first_pos (oldest)
        10, 20, 30, 200, 201, // prev_last_pos (second-most-recent)
        10, 20, 30, // last_pos == token_len - 1 (no continuation)
    });
    const m5 = sam.matchContinuation(&[_]u32{ 10, 20, 30 }, 3, &draft);
    try std.testing.expectEqual(@as(u32, 3), m5.matched_len);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 200, 201 }, draft[0..2]);
}
