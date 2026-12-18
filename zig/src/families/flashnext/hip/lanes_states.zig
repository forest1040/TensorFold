//! The prompt cache's hooks for Flash Next's lanes: a kept state's bytes, its save, restore and drop on every rank.
const std = @import("std");
const cache = @import("cache.zig");
const snapshot = @import("snapshot.zig");
const worker = @import("worker.zig");
const lanes = @import("lanes.zig");
const Stream = @import("lanes").Stream;
const pc = @import("engine_api").prompt_cache;

const Fx = lanes.Fx;
const Lane = lanes.Lane;

/// A prompt chunk's kept rows not saved yet: its marks and the row at its end.
pub const Keeps = struct {
    lane: *Lane,
    s: *Stream,
    marks: [cache.max_window]lanes.Marked,
    n: usize,
    live: ?usize,
};

/// The keeps a prompt chunk left (Fx.keeps) saved, before any step that writes a stream's caches or window.
pub fn settle(f: *Fx) void {
    const k = f.keeps orelse return;
    f.keeps = null;
    if (f.lanes.get(k.s) != k.lane) return; // its stream gone without a release: nothing to save from
    const hook = k.s.reuse.hook orelse return;
    for (k.marks[0..k.n]) |mk| {
        f.marked = mk;
        hook.at(hook.ptr, k.s, @intCast(mk.at));
    }
    f.marked = null; // a kept row at the chunk's end saves the live caches
    if (k.live) |at| hook.at(hook.ptr, k.s, @intCast(at));
}

pub fn bytes(ptr: *anyopaque, at: u32) u64 {
    const f: *Fx = @ptrCast(@alignCast(ptr));
    var buf: [64]bool = undefined;
    const kinds = f.e.kinds(&buf) catch return std.math.maxInt(u64);
    const main = cache.Layout.ofWith(f.e.weights.model.dims, kinds, 64, f.e.act, f.e.kv_q8).stateBytes(at);
    const head = if (f.e.weights.model.taps.n == 0) if (f.e.weights.model.mtp) |h|
        cache.Layout.ofWith(h.dims, &.{false}, 64, f.e.act, false).stateBytes(at)
    else
        0 else 0;
    return main + head;
}

pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
    const stream: *Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
    const f = Fx.of(ptr);
    const lane = f.lanes.get(stream) orelse return error.UnknownStream;
    if (f.marked == null) try f.e.flushPending(&lane.caches);
    const head = if (lane.head) |*h| h else null;
    const saved = if (f.marked) |mk| if (mk.at == at)
        try snapshot.saveMarked(f.gpa, f.copy(), f.e.stream, &lane.caches, head, at, f.e.cfg.index_ratio, mk.side, mk.history)
    else
        return error.SnapshotNotAtMark else if ((if (lane.fill) |fill| fill.at else stream.prompt_len) != at)
        return error.NotAtMark
    else
        try snapshot.save(f.gpa, f.copy(), f.e.stream, &lane.caches, head, at, f.e.cfg.index_ratio);
    saved.slot = f.next_slot;
    f.next_slot += 1;
    if (f.link != null) try f.send(&.{ @backingInt(worker.Op.snap), lane.id, saved.slot, at });
    return saved;
}

/// Every rank resumes from the state, or every rank starts the prompt over; a group that cannot do either stops.
pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: pc.Saved) anyerror!void {
    const stream: *Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
    const f = Fx.of(ptr);
    const lane = f.lanes.get(stream) orelse return error.UnknownStream;
    const s: *snapshot.Saved = @ptrCast(@alignCast(saved));
    // a follower that got the step waits for every rank's word on it: a rank 0 that cannot send stops too
    if (f.link != null) f.send(&.{ @backingInt(worker.Op.restore), lane.id, s.slot }) catch |err| {
        f.e.stopped = true;
        return err;
    };
    if (f.e.anchor) |st| st.resetSlot(lane.caches.id);
    snapshot.restoreAgreed(
        f.gpa,
        f.copy(),
        f.e.stream,
        s,
        &lane.caches,
        if (lane.head) |*h| h else null,
        f.e.cfg.index_ratio,
        f.e.eos,
        f.link,
    ) catch |err| {
        if (err == error.GroupStopped) f.e.stopped = true;
        return err;
    };
}

pub fn drop(ptr: *anyopaque, saved: pc.Saved) void {
    const f: *Fx = @ptrCast(@alignCast(ptr));
    const s: *snapshot.Saved = @ptrCast(@alignCast(saved));
    if (f.link != null) f.send(&.{ @backingInt(worker.Op.drop), s.slot }) catch {};
    snapshot.drop(f.gpa, s);
}

/// Disk KV-park row-image serialization (`TF_SIOQ_KV_DIR` / `--learn-conversations`) for Flash Next HIP.
/// Flat image layout: `[16 B history: [2]i64][main: []u8][head: []u8]`.
pub const image: pc.rows.Image = .{
    .parts = imageParts,
    .gather = imageGather,
    .blank = imageBlank,
    .scatter = imageScatter,
};

const hist_bytes: u64 = @sizeOf([2]i64);

fn layouts(f: *const Fx) !struct { main: cache.Layout, head: ?cache.Layout } {
    var buf: [64]bool = undefined;
    const kinds = try f.e.kinds(&buf);
    const main = cache.Layout.ofWith(f.e.weights.model.dims, kinds, 64, f.e.act, f.e.kv_q8);
    const head: ?cache.Layout = if (f.e.weights.model.taps.n == 0) if (f.e.weights.model.mtp) |h|
        cache.Layout.ofWith(h.dims, &.{false}, 64, f.e.act, false)
    else
        null else null;
    return .{ .main = main, .head = head };
}

fn imageParts(ptr: *anyopaque, at: u32, out: *std.ArrayList(pc.rows.image.Part), a: std.mem.Allocator) anyerror!void {
    const f: *Fx = @ptrCast(@alignCast(ptr));
    const ly = try layouts(f);
    try out.append(a, .{ .bytes = hist_bytes });
    try snapshot.appendLayoutParts(ly.main, at, f.e.cfg.index_ratio, out, a);
    if (ly.head) |hl| try snapshot.appendLayoutParts(hl, at, f.e.cfg.index_ratio, out, a);
}

fn imageBlank(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
    const f: *Fx = @ptrCast(@alignCast(ptr));
    const ly = try layouts(f);
    const main_len = ly.main.stateBytes(at);
    const head_len = if (ly.head) |hl| hl.stateBytes(at) else 0;
    const s = try snapshot.blank(f.gpa, main_len, head_len, at, f.e.cfg.index_ratio);
    s.slot = f.next_slot;
    f.next_slot += 1;
    return s;
}

fn imageGather(_: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, out: []u8) anyerror!void {
    const s: *const snapshot.Saved = @ptrCast(@alignCast(saved));
    const segs = [3][]const u8{ std.mem.asBytes(&s.history), s.main, s.head };
    var dst_at: usize = 0;
    for (ranges) |g| {
        var off: u64 = g.off;
        var rem: usize = @intCast(g.len);
        for (segs) |seg| {
            if (rem == 0) break;
            if (off >= seg.len) {
                off -= seg.len;
                continue;
            }
            const start: usize = @intCast(off);
            const take = @min(rem, seg.len - start);
            @memcpy(out[dst_at..][0..take], seg[start..][0..take]);
            dst_at += take;
            rem -= take;
            off = 0;
        }
        if (rem != 0) return error.SnapshotMismatch;
    }
}

fn imageScatter(_: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, in: []const u8) anyerror!void {
    const s: *snapshot.Saved = @ptrCast(@alignCast(saved));
    const segs = [3][]u8{ std.mem.asBytes(&s.history), s.main, s.head };
    var src_at: usize = 0;
    for (ranges) |g| {
        var off: u64 = g.off;
        var rem: usize = @intCast(g.len);
        for (segs) |seg| {
            if (rem == 0) break;
            if (off >= seg.len) {
                off -= seg.len;
                continue;
            }
            const start: usize = @intCast(off);
            const take = @min(rem, seg.len - start);
            @memcpy(seg[start..][0..take], in[src_at..][0..take]);
            src_at += take;
            rem -= take;
            off = 0;
        }
        if (rem != 0) return error.SnapshotMismatch;
    }
}
