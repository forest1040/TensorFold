//! An encoder chunk's command buffers on one queue, and the wait that reports a failed buffer.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");

/// An encoder chunk's command buffers, committed in order on one queue; its open encoder is `e`.
pub const Chunk = struct {
    /// at most metal4.ring (64) buffers may be open at once; cap stays well under it.
    pub const cap = 32;
    cbs: [cap]mtl.CommandBuffer = undefined,
    /// each buffer's commit on the host clock Metal's GPU times use
    at: [cap]f64 = undefined,
    n: usize = 0,
    e: mtl.ComputeEncoder = undefined,
    dispatch: mtl.DispatchType = .serial,
    live: bool = false,
    /// GPU seconds of the buffers already waited out and dropped from `cbs`
    gpu_s: f64 = 0,
    /// seconds those dropped buffers waited to start
    late_s: f64 = 0,
    /// constants the last encoded group added, the next split's size estimate
    last: usize = 0,

    /// A shared event's value, set or waited for at a buffer's edge.
    pub const Edge = struct { event: mtl.SharedEvent, value: u64 };

    pub fn open(ch: *Chunk, q: mtl.Queue) void {
        ch.openAfter(q, null);
    }

    fn openAfter(ch: *Chunk, q: mtl.Queue, ready: ?Edge) void {
        ch.cbs[ch.n] = q.commandBuffer();
        if (ready) |r| ch.cbs[ch.n].waitFor(r.event, r.value);
        ch.e = ch.cbs[ch.n].compute(.serial);
        ch.dispatch = .serial;
        ch.n += 1;
        ch.live = true;
        ch.last = 0;
    }

    /// Switches the open compute encoder's dispatch type on the current command buffer.
    pub fn setDispatch(ch: *Chunk, dispatch: mtl.DispatchType) void {
        if (!ch.live or ch.n == 0 or ch.dispatch == dispatch) return;
        ch.e.end();
        ch.e = ch.cbs[ch.n - 1].compute(dispatch);
        ch.dispatch = dispatch;
    }

    pub fn close(ch: *Chunk) void {
        ch.closeWith(null);
    }

    /// Metal 3 takes an event only while no encoder is open: `done` is set after the end, `ready` awaited before the start.
    fn closeWith(ch: *Chunk, done: ?Edge) void {
        ch.e.end();
        if (done) |d| ch.cbs[ch.n - 1].signal(d.event, d.value);
        ch.at[ch.n - 1] = mtl.clock.seconds();
        ch.cbs[ch.n - 1].commit();
        ch.dispatch = .serial;
        ch.live = false;
    }

    /// Waits out every committed buffer, banks its seconds, and frees the set for reuse.
    pub fn flush(ch: *Chunk) !void {
        if (ch.n == 0) return;
        try ch.wait();
        ch.gpu_s += ch.liveGpu();
        ch.late_s += ch.liveLate();
        ch.n = 0;
        ch.last = 0;
    }

    /// The open buffer's constants bytes; 0 off Metal 4.
    pub fn used(ch: *const Chunk) usize {
        return if (ch.n == 0) 0 else ch.cbs[ch.n - 1].constantsBytes();
    }

    /// Closes the open buffer and opens the next one, waiting the set out when it is full.
    pub fn reopen(ch: *Chunk, q: mtl.Queue) !void {
        ch.close();
        if (ch.n == cap) try ch.flush();
        ch.open(q);
    }

    /// Retires the oldest `count` committed buffers so `n < cap` while keeping recent GPU/ANE buffers in flight.
    pub fn retireOldest(ch: *Chunk, count: usize) !void {
        const m = @min(count, ch.n);
        if (m == 0) return;
        for (ch.cbs[0..m]) |cb| cb.wait();
        for (ch.cbs[0..m]) |cb| try submitted(cb);
        for (ch.cbs[0..m], ch.at[0..m], 0..) |cb, at, k| {
            ch.gpu_s += cb.gpuSeconds();
            const ready = if (k == 0) at else @max(at, ch.cbs[k - 1].gpuEnd());
            ch.late_s += @max(0, cb.gpuStart() - ready);
        }
        std.mem.copyForwards(mtl.CommandBuffer, ch.cbs[0 .. ch.n - m], ch.cbs[m..ch.n]);
        std.mem.copyForwards(f64, ch.at[0 .. ch.n - m], ch.at[m..ch.n]);
        ch.n -= m;
    }

    /// The open buffer closes setting `done`, the next opens after `ready`; a full set waits out only its oldest half.
    pub fn handOff(ch: *Chunk, q: mtl.Queue, done: ?Edge, ready: ?Edge) !void {
        ch.closeWith(done);
        if (ch.n == cap) try ch.retireOldest(cap / 2);
        ch.openAfter(q, ready);
    }

    /// Splits the open buffer when its constants reach the watermark; returns true if reopened.
    pub fn room(ch: *Chunk, q: mtl.Queue) !bool {
        if (!ch.live or ch.n == 0) return false;
        if (!crowded(ch.used(), ch.last, ch.cbs[ch.n - 1].constantsBudget())) return false;
        try ch.reopen(q);
        return true;
    }

    /// Watchdog-safe split for >100K prefill contexts (ollama #20546): closes the current CB,
    /// optionally flushes the queue every 4 splits to keep GPU flight bounded, and opens a fresh CB.
    pub fn watchdogReopen(ch: *Chunk, q: mtl.Queue, split_idx: u32) !void {
        if (!ch.live or ch.n == 0) return;
        ch.close();
        if (ch.n == cap or (split_idx % 4) == 3) try ch.flush();
        ch.open(q);
    }

    /// Records what the group that began at `mark` added, for the next split's estimate.
    pub fn spent(ch: *Chunk, mark: usize) void {
        const u = ch.used();
        // a group that began on a fresh buffer records nothing rather than underflowing
        if (u >= mark) ch.last = @max(ch.last, u - mark);
    }

    /// An encode error: the open buffer is dropped, the committed ones run out before the caller's buffers go.
    pub fn abandon(ch: *Chunk) void {
        if (ch.live) {
            ch.e.end();
            ch.n -= 1;
            ch.dispatch = .serial;
            ch.live = false;
        }
        for (ch.cbs[0..ch.n]) |cb| cb.wait();
    }

    /// Waits for every buffer, then reports the first failure (none still runs when the caller reuses the set).
    pub fn wait(ch: *const Chunk) !void {
        for (ch.cbs[0..ch.n]) |cb| cb.wait();
        for (ch.cbs[0..ch.n]) |cb| try submitted(cb);
    }

    pub fn gpuSeconds(ch: *const Chunk) f64 {
        return ch.gpu_s + ch.liveGpu();
    }

    /// Seconds the buffers waited to start after both their commit and the previous buffer's end.
    pub fn lateSeconds(ch: *const Chunk) f64 {
        return ch.late_s + ch.liveLate();
    }

    fn liveGpu(ch: *const Chunk) f64 {
        var t: f64 = 0;
        for (ch.cbs[0..ch.n]) |cb| t += cb.gpuSeconds();
        return t;
    }

    fn liveLate(ch: *const Chunk) f64 {
        var t: f64 = 0;
        for (ch.cbs[0..ch.n], ch.at[0..ch.n], 0..) |cb, at, k| {
            const ready = if (k == 0) at else @max(at, ch.cbs[k - 1].gpuEnd());
            t += @max(0, cb.gpuStart() - ready);
        }
        return t;
    }
};

comptime {
    std.debug.assert(Chunk.cap >= 2 + host.engram_host.max_layers);
}

/// Whether a buffer holding `used` constants must split before a group binding `next` more.
pub fn crowded(used: usize, next: usize, budget: usize) bool {
    if (budget == 0 or used == 0) return false;
    return used >= budget / 2 or used +| next >= budget * 7 / 8;
}

/// macOS IOGPU command-buffer watchdog thresholds for >100K context prefill launches (ollama #20546).
/// Completely inert (returns 0) below 65,536 context positions so short/medium prefills incur zero overhead.
pub const watchdog_min_pos: u32 = 100_000;
pub const watchdog_work_pos: u32 = 65_536;
pub const watchdog_work_pairs: u64 = 64_000_000;

pub fn watchdogLayersPerCb(end_pos: u32, chunk_rows: u32) u32 {
    if (end_pos >= 200_000) return 1;
    if (end_pos >= watchdog_min_pos) return 2;
    if (end_pos >= watchdog_work_pos and @as(u64, end_pos) * @as(u64, chunk_rows) >= watchdog_work_pairs) return 2;
    return 0;
}

pub fn watchdogSplit(end_pos: u32, chunk_rows: u32, layers_in_cb: u32) bool {
    const lim = watchdogLayersPerCb(end_pos, chunk_rows);
    return lim != 0 and layers_in_cb >= lim;
}

test "dsv41 metal prompt chunk: watchdog split stays inert <=32K and activates >=100K" {
    try std.testing.expectEqual(@as(u32, 0), watchdogLayersPerCb(32768, 4096));
    try std.testing.expect(!watchdogSplit(32768, 4096, 40));
    try std.testing.expectEqual(@as(u32, 0), watchdogLayersPerCb(65536, 512));
    try std.testing.expectEqual(@as(u32, 2), watchdogLayersPerCb(65536, 4096));
    try std.testing.expectEqual(@as(u32, 2), watchdogLayersPerCb(100_000, 128));
    try std.testing.expect(!watchdogSplit(100_000, 128, 1));
    try std.testing.expect(watchdogSplit(100_000, 128, 2));
    try std.testing.expectEqual(@as(u32, 1), watchdogLayersPerCb(200_000, 128));
    try std.testing.expect(watchdogSplit(200_000, 128, 1));
}

test "dsv41 metal prompt chunk: a layer's constants never reach the page cap" {
    // metal4.max_pages (32) * metal4.page_bytes (256 KiB): the cap pageAt panics at
    const budget: usize = 8192 << 10;
    const layer: usize = 1536 << 10; // one layer's constants at the default chunk

    // an empty buffer, or a build without Metal 4, never splits
    try std.testing.expect(!crowded(0, 1 << 30, budget));
    try std.testing.expect(!crowded(1 << 30, 1 << 30, 0));

    // the half-budget backstop: below it a group starts, so it may bind up to half the budget
    try std.testing.expect(!crowded(budget / 2 - 1, 0, budget));
    try std.testing.expect(crowded(budget / 2, 0, budget));
    try std.testing.expect(crowded(budget - 1, 0, budget));

    // the seven-eighths predictor: under half the budget, a group that would cross it splits
    try std.testing.expect(!crowded(budget / 2 - 1, budget * 3 / 8, budget));
    try std.testing.expect(crowded(budget / 2 - 1, budget * 3 / 8 + 1, budget));

    // the add saturates: an absurd `next` cannot wrap back under the budget and skip the split
    try std.testing.expect(crowded(budget / 2 - 1, std.math.maxInt(usize), budget));

    // 40 layers at the widest served chunk: the buffer splits, and no group starts near the cap
    var used: usize = 0;
    var last: usize = 0;
    var splits: usize = 0;
    for (0..40) |_| {
        if (crowded(used, last, budget)) {
            used = 0;
            last = 0;
            splits += 1;
        }
        try std.testing.expect(used + layer < budget);
        used += layer;
        last = layer;
    }
    try std.testing.expect(splits > 0);
}

test "dsv41 metal prompt chunk: empty-chunk totals and spent underflow guard" {
    var ch: Chunk = .{};
    // no buffer is open and none is committed, so the banked totals stand alone
    try std.testing.expectEqual(@as(usize, 0), ch.n);
    try std.testing.expectEqual(@as(f64, 0), ch.gpuSeconds());
    try std.testing.expectEqual(@as(f64, 0), ch.lateSeconds());
    try std.testing.expectEqual(@as(usize, 0), ch.used());
    // a group that began on an empty buffer records nothing rather than underflowing
    ch.spent(4096);
    try std.testing.expectEqual(@as(usize, 0), ch.last);
    // default dispatch is serial and setDispatch on a non-live chunk is a safe no-op
    try std.testing.expectEqual(mtl.DispatchType.serial, ch.dispatch);
    ch.setDispatch(.concurrent);
    try std.testing.expectEqual(mtl.DispatchType.serial, ch.dispatch);
}

test "dsv41 metal prompt chunk: the decoder's saturated cone splits its buffer" {
    // the decoder's 20 layers at the widest cone any prompt reaches, layer k binding 255 + (19 - k) * 127 rows
    const budget: usize = 8192 << 10;
    var used: usize = 0;
    var last: usize = 0;
    var splits: usize = 0;
    var total: usize = 0;
    for (0..20) |k| {
        const rows = 255 + (19 - k) * 127;
        const group = 18 * 1024 + rows * 460; // a modelled 18 KiB a layer plus 460 bytes a row
        // no group may reach the half-budget backstop, or one could start past it
        try std.testing.expect(group < budget / 2);
        if (crowded(used, last, budget)) {
            used = 0;
            last = 0;
            splits += 1;
        }
        try std.testing.expect(used + group < budget);
        used += group;
        last = group;
        total += group;
    }
    // the cone binds more than one buffer's worth, so the split has to fire
    try std.testing.expect(total > budget);
    try std.testing.expect(splits > 0);
}

/// Waits for a committed command buffer and reports its failure.
fn submitted(cb: mtl.CommandBuffer) !void {
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("prompt command buffer failed: {s}\n", .{msg});
        return error.CommandBufferFailed;
    }
}
