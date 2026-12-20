//! Backend.tree for the DeepSeek lanes: a stream's held drafts as host tokens and parents.
const std = @import("std");
const lanes = @import("lanes");
const ln = @import("lanes.zig");

/// The held drafts as host tokens: the main chain, then each sibling's root and its chain (gpa-owned).
pub fn tree(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
    const x: *ln.Lanes = @ptrCast(@alignCast(ptr));
    const st = x.state(s) orelse return error.UnknownStream;
    if (st.n == 0) return .{ .count = 0 }; // no ask this round (the plain switch): the engine plans a plain window
    const total = st.nodes();
    const tokens = try gpa.alloc(u32, total);
    errdefer gpa.free(tokens);
    @memcpy(tokens[0..st.n], st.held[0..st.n]);
    if (st.n_sib == 0) return .{ .count = total, .tokens = tokens };
    const parents = try gpa.alloc(i32, total);
    for (parents[0..st.n], 0..) |*q, i| q.* = @as(i32, @intCast(i)) - 1;
    var at: usize = st.n;
    for (st.sib_tokens[0..st.n_sib], st.sib_len[0..st.n_sib]) |toks, len| {
        for (0..len) |i| {
            tokens[at + i] = toks[i];
            parents[at + i] = if (i == 0) -1 else @intCast(at + i - 1);
        }
        at += len;
    }
    return .{ .count = total, .tokens = tokens, .parents = parents };
}
