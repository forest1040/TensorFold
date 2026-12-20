//! Unit tests for Linux Engram WorkerPool CPU-affinity restoration and pinned-core exclusion.
const std = @import("std");
const t = std.testing;
const linux = std.os.linux;
const aff = @import("sys").cpu_affinity;
const work = @import("engram_work.zig");

const wb = @bitSizeOf(usize);

fn setBit(m: *linux.cpu_set_t, c: u32) void {
    m[c / wb] |= @as(usize, 1) << @intCast(c % wb);
}

fn hasBit(m: linux.cpu_set_t, c: u32) bool {
    return (m[c / wb] >> @intCast(c % wb)) & 1 == 1;
}

fn countBits(m: linux.cpu_set_t) usize {
    var n: usize = 0;
    for (m) |w| n += @popCount(w);
    return n;
}

test "engram_work: cpu_affinity.workerMask excludes pinned CPUs and guards empty/single-CPU fallback" {
    var base: linux.cpu_set_t = @splat(0);
    for (0..20) |c| setBit(&base, @intCast(c));
    const m = aff.workerMask(base, &.{ 10, 11, 12, null, 10, 4095 }).?;
    try t.expectEqual(@as(usize, 17), countBits(m));
    try t.expect(!hasBit(m, 10) and !hasBit(m, 11) and !hasBit(m, 12));
    try t.expect(hasBit(m, 0) and hasBit(m, 9) and hasBit(m, 13) and hasBit(m, 19));

    var four: linux.cpu_set_t = @splat(0);
    for ([_]u32{ 0, 1, 10, 11 }) |c| setBit(&four, c);
    const two = aff.workerMask(four, &.{ 10, 11 }).?;
    try t.expectEqual(@as(usize, 2), countBits(two));
    try t.expect(hasBit(two, 0) and hasBit(two, 1));
    try t.expectEqual(@as(?linux.cpu_set_t, null), aff.workerMask(four, &.{ 1, 10, 11 }));
    try t.expectEqual(@as(?linux.cpu_set_t, null), aff.workerMask(four, &.{ 0, 1, 10, 11 }));
    try t.expectEqual(@as(?linux.cpu_set_t, null), aff.workerMask(@splat(0), &.{}));

    aff.recordPinned(.roce, 4095);
    try t.expectEqual(@as(?u32, null), aff.pinnedCpus()[@backingInt(aff.Role.roce)]);
}

test "engram_work: WorkerPool restores pre-pin affinity minus pinned plan/roce/bulk cores" {
    var host: linux.cpu_set_t = @splat(0);
    if (linux.errno(linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &host)) != .SUCCESS or countBits(host) < 3) {
        return error.SkipZigTest;
    }
    var first: u32 = 0;
    for (host, 0..) |w, i| if (w != 0) {
        first = @intCast(i * wb + @ctz(w));
        break;
    };
    aff.captureAllowedOnce();
    aff.recordPinned(.plan, first);
    defer aff.clearPinned(.plan);

    const Probe = struct {
        cpu: u32,
        w_cnt: std.atomic.Value(usize) = .init(0),
        w_has: std.atomic.Value(bool) = .init(true),
        c_cnt: std.atomic.Value(usize) = .init(0),

        fn job(ptr: *const anyopaque, p0: usize, _: usize) void {
            const s: *@This() = @ptrCast(@alignCast(@constCast(ptr)));
            var cur: linux.cpu_set_t = @splat(0);
            _ = linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &cur);
            if (p0 == 0) {
                s.c_cnt.store(countBits(cur), .release);
            } else {
                s.w_cnt.store(countBits(cur), .release);
                s.w_has.store(hasBit(cur, s.cpu), .release);
            }
        }

        fn run(s: *@This(), a: std.mem.Allocator) void {
            var one: linux.cpu_set_t = @splat(0);
            setBit(&one, s.cpu);
            linux.sched_setaffinity(0, &one) catch return;
            var slot: ?*work.WorkerPool = null;
            var tried = false;
            const wp = work.WorkerPool.ensure(&slot, &tried, a) orelse return;
            defer wp.deinit(a);
            work.WorkerPool.run(wp, 2 * work.decode_share, work.decode_share, job, s);
        }
    };
    var p: Probe = .{ .cpu = first };
    const th = try std.Thread.spawn(.{}, Probe.run, .{ &p, t.allocator });
    th.join();
    try t.expectEqual(@as(usize, 1), p.c_cnt.load(.acquire));
    try t.expect(p.w_cnt.load(.acquire) >= 2 and !p.w_has.load(.acquire));
}
