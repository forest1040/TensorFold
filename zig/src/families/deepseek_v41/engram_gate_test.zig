//! Unit tests for Gate async bulk issue offload, urgent rowsFn priority, bounded queue, error isolation, and close.
const std = @import("std");
const t = std.testing;
const eh = @import("engram_host.zig");
const eg = @import("engram_gate.zig");

const Probe = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cv: std.c.pthread_cond_t = .{},
    hold_first: bool = false,
    first_entered: bool = false,
    release_first: bool = false,
    fail_issue: bool = false,
    issues: usize = 0,
    last_len: usize = 0,
    first_val: i64 = -1,
    rows_calls: usize = 0,
    rows_ran_while_queued: bool = false,

    fn source(p: *Probe) eh.Source {
        return .{ .ptr = p, .vtable = &.{ .issue = issue, .rows = rows } };
    }

    fn issue(ptr: *anyopaque, _: usize, idx: []const i64) anyerror!void {
        const p: *Probe = @ptrCast(@alignCast(ptr));
        _ = std.c.pthread_mutex_lock(&p.mu);
        if (p.hold_first and !p.first_entered and idx.len >= eg.async_issue_min) {
            p.first_entered = true;
            _ = std.c.pthread_cond_broadcast(&p.cv);
            while (!p.release_first) _ = std.c.pthread_cond_wait(&p.cv, &p.mu);
        }
        p.issues += 1;
        p.last_len = idx.len;
        if (idx.len > 0) p.first_val = idx[0];
        const should_fail = p.fail_issue;
        _ = std.c.pthread_cond_broadcast(&p.cv);
        _ = std.c.pthread_mutex_unlock(&p.mu);
        if (should_fail) return error.EngramReadFailed;
    }

    fn rows(ptr: *anyopaque, _: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        const p: *Probe = @ptrCast(@alignCast(ptr));
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.rows_calls += 1;
        p.rows_ran_while_queued = (p.issues == 2);
        _ = std.c.pthread_cond_broadcast(&p.cv);
        _ = std.c.pthread_mutex_unlock(&p.mu);
        for (idx, 0..) |r, i| for (0..dim) |j| {
            out[i * dim + j] = @truncate(@as(u64, @bitCast(r)) +% j);
        };
    }

    fn waitIssues(p: *Probe, want: usize) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
        while (p.issues < want) _ = std.c.pthread_cond_wait(&p.cv, &p.mu);
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }

    fn waitFirstEntered(p: *Probe) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
        while (!p.first_entered) _ = std.c.pthread_cond_wait(&p.cv, &p.mu);
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }

    fn release(p: *Probe) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.release_first = true;
        _ = std.c.pthread_cond_broadcast(&p.cv);
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }
};

fn makeHost(layers_buf: *[2]u32, tok_map: *[8]u32) eh.Host {
    layers_buf.* = .{ 1, 14 };
    for (tok_map, 0..) |*x, i| x.* = @intCast(i);
    var h: eh.Host = .{ .layer_ids = layers_buf, .max_ngram = 4, .heads = 2, .token_map = tok_map, .pad_id = 0 };
    h.mult = .{ .{ 3, 5, 7, 11, 0, 0, 0, 0 }, .{ 13, 17, 19, 23, 0, 0, 0, 0 }, @splat(0), @splat(0) };
    h.layout(16);
    return h;
}

test "engram_gate: small issue stays sync, bulk issue offloads async, rowsFn preempts, errors stay isolated, close drops queued" {
    const a = std.heap.c_allocator;
    var layers_buf: [2]u32 = undefined;
    var tok_map: [8]u32 = undefined;
    const h = makeHost(&layers_buf, &tok_map);
    const dim: usize = 4;
    const cols = h.headShard(0, 2)[1] * dim;
    const s: eg.Settings = .{ .on = true, .rows = 8 };
    var ctl: [eg.ctl_n]i64 = undefined;
    const staging = try a.alloc(u16, 2 * h.layer_ids.len * s.rows * cols);
    defer a.free(staging);

    var probe: Probe = .{ .hold_first = true };
    const g = try eg.Gate.init(a, &h, probe.source(), h.layer_ids, 0, 2, dim, s, .{ .ctl = &ctl, .staging = staging });
    const src = g.source();

    // Small issue (< async_issue_min) completes synchronously before return.
    var small: [12]i64 = @splat(7);
    try src.vtable.issue(src.ptr, 0, &small);
    try t.expectEqual(@as(usize, 1), probe.issues);

    // Bulk issue returns immediately even while worker blocks inside it; mutating caller slice is safe.
    var bulk: [eg.async_issue_min]i64 = @splat(42);
    try src.vtable.issue(src.ptr, 0, &bulk);
    bulk[0] = 999;
    probe.waitFirstEntered();
    try t.expectEqual(@as(usize, 1), probe.issues);

    // Overflowing queue caps at max_queued_issues by dropping oldest queued bulk issue.
    for (0..eg.max_queued_issues + 4) |k| {
        bulk[0] = @intCast(100 + k);
        try src.vtable.issue(src.ptr, 1, &bulk);
    }
    _ = std.c.pthread_mutex_lock(&g.mu);
    try t.expectEqual(eg.max_queued_issues, g.queued_issues);
    _ = std.c.pthread_mutex_unlock(&g.mu);

    // Spawn rowsFn while worker finishes first bulk issue; urgent flag preempts the queued bulk issues.
    const Reader = struct {
        src: eh.Source,
        probe: *Probe,
        fn run(x: @This()) void {
            var out: [4 * 4]u16 = undefined;
            const ids = [_]i64{ 1, 2, 3, 4 };
            x.src.vtable.rows(x.src.ptr, 0, &ids, 4, &out) catch unreachable;
        }
    };
    const rt = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, Reader.run, .{Reader{ .src = src, .probe = &probe }});
    while (true) {
        _ = std.c.pthread_mutex_lock(&g.mu);
        const u = g.urgent;
        _ = std.c.pthread_mutex_unlock(&g.mu);
        if (u > 0) break;
        std.atomic.spinLoopHint();
    }
    probe.release();
    rt.join();
    try t.expectEqual(@as(usize, 1), probe.rows_calls);
    try t.expect(probe.rows_ran_while_queued);
    const warm0 = g.stats.warm;
    g.close();
    try t.expectEqual(@as(u64, 0), warm0);

    // Separate gate: failing async bulk issue does not increment stats.failed, and armed round preempts bulk issue.
    var p2: Probe = .{ .fail_issue = true };
    const g2 = try eg.Gate.init(a, &h, p2.source(), h.layer_ids, 0, 2, dim, s, .{ .ctl = &ctl, .staging = staging });
    defer g2.close();
    const s2 = g2.source();
    bulk[0] = 55;
    try s2.vtable.issue(s2.ptr, 0, &bulk);
    p2.waitIssues(1);
    try t.expectEqual(@as(i64, 55), p2.first_val);
    try g2.arm(&.{.{ .ids = &.{ 1, 2 }, .tail = &.{} }}, 2);
    try g2.check();
    try t.expectEqual(@as(u64, 0), g2.stats.failed);
    try t.expectEqual(@as(u64, 0), g2.stats.warm);
}
