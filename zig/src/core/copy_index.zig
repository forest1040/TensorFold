//! decode.CopyIndex: O(1) amortized SamLookup (Suffix Automaton + 8-gram hash chain) draft search over a context.

const std = @import("std");

pub const min_match = 8;
const INVALID: u32 = std.math.maxInt(u32);
const SAM_MAX_PROPAGATE: u32 = 32;

/// A match's length, and where the tokens that followed it start.
pub const Match = struct { n: usize = 0, at: usize = 0 };

pub const CopyIndex = struct {
    const SamState = struct {
        len: u32 = 0,
        link: i32 = -1,
        last_pos: u32 = INVALID,
        prev_pos: u32 = INVALID,
        edge_head: u32 = INVALID,
    };

    const SamEdge = struct {
        token: u32,
        target: u32,
        next_edge: u32,
    };

    gpa: std.mem.Allocator,
    ctx: std.ArrayList(u32) = .empty,
    /// Online Suffix Automaton (SamLookup) for O(1) longest-suffix continuation lookup.
    states: std.ArrayList(SamState) = .empty,
    edges: std.ArrayList(SamEdge) = .empty,
    last_state: u32 = 0,
    /// O(1) 8-gram hash index for exact `chain()` lookup (latest end-pos + backward link).
    gram8_head: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    gram8_prev: std.ArrayList(u32) = .empty,
    /// O(1) k-gram latest & previous positions for k=1..8 (guarantees exact latest-pos even on deep chains).
    kgram_last: [8]std.AutoHashMapUnmanaged(u64, [2]u32) = @splat(.empty),

    pub fn init(gpa: std.mem.Allocator, context: []const u32) !CopyIndex {
        var x: CopyIndex = .{ .gpa = gpa };
        errdefer x.deinit();
        try x.states.append(gpa, .{});
        try x.extend(context);
        return x;
    }

    pub fn deinit(x: *CopyIndex) void {
        for (&x.kgram_last) |*m| m.deinit(x.gpa);
        x.gram8_prev.deinit(x.gpa);
        x.gram8_head.deinit(x.gpa);
        x.edges.deinit(x.gpa);
        x.states.deinit(x.gpa);
        x.ctx.deinit(x.gpa);
    }

    fn hashSlice(slice: []const u32) u64 {
        return std.hash.Wyhash.hash(0x9e37_79b9_7f4a_7c15, std.mem.sliceAsBytes(slice));
    }

    fn findEdge(x: *const CopyIndex, st: u32, tok: u32) ?u32 {
        var e = x.states.items[st].edge_head;
        while (e != INVALID) {
            const node = x.edges.items[e];
            if (node.token == tok) return node.target;
            e = node.next_edge;
        }
        return null;
    }

    fn setEdge(x: *CopyIndex, st: u32, tok: u32, target: u32) !void {
        var e = x.states.items[st].edge_head;
        while (e != INVALID) {
            if (x.edges.items[e].token == tok) {
                x.edges.items[e].target = target;
                return;
            }
            e = x.edges.items[e].next_edge;
        }
        const idx: u32 = @intCast(x.edges.items.len);
        try x.edges.append(x.gpa, .{
            .token = tok,
            .target = target,
            .next_edge = x.states.items[st].edge_head,
        });
        x.states.items[st].edge_head = idx;
    }

    fn cloneEdges(x: *CopyIndex, dst: u32, src: u32) !void {
        var e = x.states.items[src].edge_head;
        while (e != INVALID) {
            const node = x.edges.items[e];
            try x.setEdge(dst, node.token, node.target);
            e = node.next_edge;
        }
    }

    fn recordPos(st: *SamState, pos: u32) void {
        if (st.last_pos != pos) {
            st.prev_pos = st.last_pos;
            st.last_pos = pos;
        }
    }

    fn extendOne(x: *CopyIndex, tok: u32) !void {
        if (x.states.items.len == 0) try x.states.append(x.gpa, .{});
        const pos: u32 = @intCast(x.ctx.items.len);
        try x.ctx.append(x.gpa, tok);

        // Update O(1) k-gram latest/previous positions for k=1..8.
        const max_k = @min(@as(usize, 8), @as(usize, pos) + 1);
        for (1..max_k + 1) |k| {
            const h = if (k == 1) @as(u64, tok) else hashSlice(x.ctx.items[@as(usize, pos) + 1 - k .. @as(usize, pos) + 1]);
            const kg = try x.kgram_last[k - 1].getOrPut(x.gpa, h);
            if (!kg.found_existing) {
                kg.value_ptr.* = .{ pos, INVALID };
            } else {
                kg.value_ptr[1] = kg.value_ptr[0];
                kg.value_ptr[0] = pos;
            }
        }

        // Update 8-gram hash chain for O(1) `chain()`.
        var prev_p: u32 = INVALID;
        if (pos + 1 >= min_match) {
            const h = hashSlice(x.ctx.items[pos + 1 - min_match .. pos + 1]);
            const hg = try x.gram8_head.getOrPut(x.gpa, h);
            if (hg.found_existing) prev_p = hg.value_ptr.*;
            hg.value_ptr.* = pos;
        }
        try x.gram8_prev.append(x.gpa, prev_p);

        // Extend Suffix Automaton (SamLookup).
        const cur: u32 = @intCast(x.states.items.len);
        const cur_len = x.states.items[x.last_state].len + 1;
        try x.states.append(x.gpa, .{
            .len = cur_len,
            .link = 0,
            .last_pos = pos,
            .prev_pos = INVALID,
            .edge_head = INVALID,
        });

        var p: i32 = @intCast(x.last_state);
        while (p != -1) {
            const pu: u32 = @intCast(p);
            if (x.findEdge(pu, tok) != null) break;
            try x.setEdge(pu, tok, cur);
            p = x.states.items[pu].link;
        }

        if (p == -1) {
            x.states.items[cur].link = 0;
        } else {
            const pu: u32 = @intCast(p);
            const q = x.findEdge(pu, tok).?;
            if (x.states.items[pu].len + 1 == x.states.items[q].len) {
                x.states.items[cur].link = @intCast(q);
            } else {
                const clone: u32 = @intCast(x.states.items.len);
                const q_state = x.states.items[q];
                try x.states.append(x.gpa, .{
                    .len = x.states.items[pu].len + 1,
                    .link = q_state.link,
                    .last_pos = q_state.last_pos,
                    .prev_pos = q_state.prev_pos,
                    .edge_head = INVALID,
                });
                try x.cloneEdges(clone, q);
                var pp: i32 = p;
                while (pp != -1) {
                    const ppu: u32 = @intCast(pp);
                    if (x.findEdge(ppu, tok) != q) break;
                    try x.setEdge(ppu, tok, clone);
                    pp = x.states.items[ppu].link;
                }
                x.states.items[q].link = @intCast(clone);
                x.states.items[cur].link = @intCast(clone);
            }
        }
        x.last_state = cur;

        // Propagate latest occurrence up suffix links for all states with len <= SAM_MAX_PROPAGATE.
        var up: i32 = x.states.items[cur].link;
        var steps: u32 = 0;
        while (up > 0 and steps < SAM_MAX_PROPAGATE) : (steps += 1) {
            const u: u32 = @intCast(up);
            if (x.states.items[u].last_pos == pos) break;
            recordPos(&x.states.items[u], pos);
            up = x.states.items[u].link;
        }
    }

    pub fn extend(x: *CopyIndex, tokens: []const u32) !void {
        for (tokens) |t| try x.extendOne(t);
    }

    /// The longest earlier match of the context's last tokens, up to `max_n` deep (the latest of equal length), in O(1).
    pub fn longest(x: *const CopyIndex, max_n: usize) Match {
        const ctx = x.ctx.items;
        if (ctx.len < 2 or max_n < 1) return .{};
        const last: u32 = @intCast(ctx.len - 1);
        if (x.states.items.len <= 1) return .{};
        const link = x.states.items[x.last_state].link;
        if (link <= 0) return .{};
        var u: u32 = @intCast(link);
        const target_len: usize = @min(max_n, @as(usize, x.states.items[u].len));
        if (target_len == 0) return .{};
        if (target_len <= 8) {
            const h = if (target_len == 1) @as(u64, ctx[last]) else hashSlice(ctx[ctx.len - target_len ..]);
            if (x.kgram_last[target_len - 1].get(h)) |pair| {
                const p = if (pair[0] < last) pair[0] else pair[1];
                if (p != INVALID) return .{ .n = target_len, .at = @as(usize, p) + 1 };
            }
        }
        while (x.states.items[u].link > 0) {
            const parent: u32 = @intCast(x.states.items[u].link);
            if (x.states.items[parent].len >= target_len) {
                u = parent;
            } else break;
        }
        const st = x.states.items[u];
        const p = if (st.last_pos < last) st.last_pos else st.prev_pos;
        if (p == INVALID) return .{};
        return .{ .n = target_len, .at = @as(usize, p) + 1 };
    }

    /// Up to `out.len` tokens that followed the latest earlier copy of the last 8 (none shorter than 8), in O(1).
    pub fn chain(x: *const CopyIndex, out: []u32) []const u32 {
        const max_nodes = out.len;
        const ctx = x.ctx.items;
        if (ctx.len < 2 * min_match or max_nodes < 1) return &.{};
        const key = ctx[ctx.len - min_match ..];
        const h = hashSlice(key);
        var cur = x.gram8_head.get(h) orelse return &.{};
        var best: []const u32 = &.{};
        while (cur != INVALID) {
            const p: usize = cur;
            cur = x.gram8_prev.items[p];
            if (p + 1 < min_match or p + 1 >= ctx.len) continue;
            if (!std.mem.eql(u32, ctx[p + 1 - min_match .. p + 1], key)) continue;
            const cont = ctx[p + 1 .. @min(ctx.len, p + 1 + max_nodes)];
            if (cont.len > best.len) {
                best = cont;
                if (best.len == max_nodes) break;
            }
        }
        if (best.len < min_match) return &.{};
        @memcpy(out[0..best.len], best);
        return out[0..best.len];
    }
};

test "copies the continuation of the latest earlier match" {
    const a = std.testing.allocator;
    var seq: [40]u32 = undefined;
    for (&seq, 0..) |*v, i| v.* = @intCast(i % 20);
    var x = try CopyIndex.init(a, &seq);
    defer x.deinit();
    var buf: [15]u32 = undefined;
    const got = x.chain(&buf);
    try std.testing.expectEqual(@as(usize, 15), got.len);
    try std.testing.expectEqual(@as(u32, 0), got[0]);
    try std.testing.expectEqual(@as(usize, 0), x.chain(buf[0..0]).len);
}

// Plain scans of the whole context: what `longest` and `chain` must return.
fn scanLongest(ctx: []const u32, max_n: usize) Match {
    var best: Match = .{};
    if (ctx.len < 2 or max_n < 1) return best;
    const last = ctx.len - 1;
    var p = last;
    while (p > 0) {
        p -= 1;
        var n: usize = 0;
        while (n < max_n and p >= n and ctx[p - n] == ctx[last - n]) n += 1;
        if (n > best.n) {
            best = .{ .n = n, .at = p + 1 };
            if (n == max_n) break;
        }
    }
    return best;
}

fn scanChain(ctx: []const u32, max_nodes: usize) []const u32 {
    if (ctx.len < 2 * min_match or max_nodes < 1) return &.{};
    const key = ctx[ctx.len - min_match ..];
    var best: []const u32 = &.{};
    var s = ctx.len - min_match;
    while (s > 0) {
        s -= 1;
        if (!std.mem.eql(u32, ctx[s .. s + min_match], key)) continue;
        const cont = ctx[s + min_match .. @min(ctx.len, s + min_match + max_nodes)];
        if (cont.len > best.len) {
            best = cont;
            if (best.len == max_nodes) break;
        }
    }
    return if (best.len < min_match) &.{} else best;
}

test "longest and chain match plain scans as the context grows" {
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    for (0..200) |_| {
        const symbols = r.intRangeAtMost(u32, 1, 4);
        var x = try CopyIndex.init(a, &.{});
        defer x.deinit();
        for (0..r.intRangeAtMost(usize, 1, 300)) |_| {
            try x.extend(&.{r.uintLessThan(u32, symbols)});
            const ctx = x.ctx.items;
            for ([_]usize{ 1, 3, 8 }) |max_n| {
                const want = scanLongest(ctx, max_n);
                const got = x.longest(max_n);
                try std.testing.expectEqual(want.n, got.n);
                if (want.n > 0) try std.testing.expectEqual(want.at, got.at);
            }
            var buf: [15]u32 = undefined;
            try std.testing.expectEqualSlices(u32, scanChain(ctx, 15), x.chain(&buf));
        }
    }
}
