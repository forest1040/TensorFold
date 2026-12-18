//! Own copy sources through completion. Failed disposal moves them to context/stream quarantine.
const custody_sync = @import("copy_source_sync.zig");
const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const memory = @import("memory.zig");
const streams = @import("stream.zig");
const budget = @import("copy_source_budget.zig");
const durable = std.heap.page_allocator;
const capture_scope = @import("copy_source_capture.zig");
threadlocal var current_context: abi.Context = null;
var mutex: custody_sync.Mutex = .{};
var changed: custody_sync.Condition = .{};
var head: ?*Node = null;
var next_ticket: u64 = 1;
/// Tests only: called under the lock each time keepDriver is about to wait on a busy owner.
pub var on_close_wait: ?*const fn () void = null;
/// Completed temporary stages kept for the next upload in their driver and context (none in tests unless one sets it).
pub const SpareLimits = struct { count: usize = 64, bytes: usize = 64 << 20 };
var spare_limits: SpareLimits = if (builtin.is_test) .{ .count = 0, .bytes = 0 } else .{};
var spares: ?*Node = null;
var spare_count: usize = 0;
var spare_bytes: usize = 0;

/// Persistent 2x32 MiB pinned upload slabs for `pinnedDoubleBufferedCopy` (eliminates repeated `cuMemFreeHost` stalls).
const UploadSlabs = struct {
    in_use: bool = false,
    driver: usize = 0,
    context: abi.Context = null,
    free_host: ?@FieldType(abi.Api, "cuMemFreeHost") = null,
    destroy_ev: ?@FieldType(abi.Api, "cuEventDestroy_v2") = null,
    ptrs: [2]?*anyopaque = .{ null, null },
    evs: [2]abi.Event = .{ null, null },
    len: usize = 0,

    fn hasAlloc(s: *const UploadSlabs) bool {
        return s.ptrs[0] != null or s.ptrs[1] != null or s.evs[0] != null or s.evs[1] != null;
    }

    fn releaseUnlocked(s: UploadSlabs) void {
        if (s.destroy_ev) |drop_ev| {
            for (s.evs) |ev| if (ev != null) {
                _ = drop_ev(ev);
            };
        }
        if (s.free_host) |free_fn| {
            for (s.ptrs) |mp| if (mp) |p| {
                _ = free_fn(p);
            };
        }
    }
};
const MAX_UPLOAD_SLAB_SLOTS = 8;
var upload_slabs: [MAX_UPLOAD_SLAB_SLOTS]UploadSlabs = @splat(.{});
var upload_slab_cache_override: std.atomic.Value(u8) = std.atomic.Value(u8).init(0); // 0=auto, 1=off, 2=on

const DetachedUploadSlabs = struct {
    items: [MAX_UPLOAD_SLAB_SLOTS]UploadSlabs = @splat(.{}),
    count: usize = 0,

    fn releaseAllUnlocked(self: DetachedUploadSlabs) void {
        for (self.items[0..self.count]) |s| s.releaseUnlocked();
    }
};

fn uploadSlabCacheEnabled() bool {
    const ov = upload_slab_cache_override.load(.acquire);
    if (ov != 0) return ov == 2;
    if (builtin.is_test) return false;
    if (std.c.getenv("TF_CUDA_PINNED_SLAB_CACHE")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "no")) {
            upload_slab_cache_override.store(1, .release);
            return false;
        }
    }
    upload_slab_cache_override.store(2, .release);
    return true;
}

pub fn setUploadSlabCacheForTest(enabled: bool) void {
    if (!builtin.is_test) @compileError("test only");
    upload_slab_cache_override.store(if (enabled) 2 else 1, .release);
}

fn detachUploadSlabsLocked(d: *const Driver, context: abi.Context, all: bool) DetachedUploadSlabs {
    var out: DetachedUploadSlabs = .{};
    for (&upload_slabs) |*s| {
        if (s.in_use or !s.hasAlloc()) continue;
        if (s.driver != @intFromPtr(d)) continue;
        if (!all and s.context != context) continue;
        out.items[out.count] = s.*;
        out.count += 1;
        s.* = .{};
    }
    return out;
}
const Node = struct {
    charge: usize = @sizeOf(Node),
    next: ?*Node = null,
    work_next: ?*Node = null,
    busy: bool = false,
    ticket: u64 = 0,
    driver: usize = 0,
    context: abi.Context = null,
    stream: abi.Stream = null,
    failed: bool = false,
    reusable: bool = false, // a temporary upload's stage: completion returns it to the spares
    data: union(enum) {
        none,
        cpu: []align(16) u8,
        pinned: struct {
            bytes: []align(16) u8,
            free: @FieldType(abi.Api, "cuMemFreeHost"),
            event: ?abi.Event,
            destroy: ?@FieldType(abi.Api, "cuEventDestroy_v2"),
            query: ?@FieldType(abi.Api, "cuEventQuery"),
        },
    } = .none,
    fn releaseData(n: *Node) void {
        const a = durable;
        switch (n.data) {
            .none => {},
            .cpu => |bytes| a.free(bytes),
            .pinned => |p| {
                if (p.destroy) |drop| _ = drop(p.event.?);
                _ = p.free(p.bytes.ptr);
                memory.releaseRetainedHost(p.bytes.len);
            },
        }
    }
    fn destroy(n: *Node) void {
        const charge = n.charge;
        durable.destroy(n);
        budget.release(charge, 1);
    }
    fn release(n: *Node) void {
        n.releaseData();
        n.destroy();
    }
};
fn newNode() !*Node {
    try budget.acquire(@sizeOf(Node), 1);
    errdefer budget.release(@sizeOf(Node), 1);
    const n = try durable.create(Node);
    n.* = .{};
    return n;
}
fn lock() void {
    mutex.lock();
}
fn unlock() void {
    mutex.unlock();
}
pub fn setCurrent(context: abi.Context) void {
    current_context = context;
}
pub fn current() abi.Context {
    return current_context;
}
fn cutoff() u64 {
    lock();
    defer unlock();
    return next_ticket;
}
fn publish(n: *Node) void {
    lock();
    defer unlock();
    n.ticket = next_ticket;
    next_ticket +%= 1;
    n.next = head;
    head = n;
}
// Busy owners stay registered until every CUDA callback has returned.
fn releaseTracked(n: *Node) void {
    if (keepSpare(n)) return;
    n.releaseData();
    lock();
    var at = &head;
    while (at.* != n) at = &at.*.?.next;
    at.* = n.next;
    changed.broadcast();
    unlock();
    n.destroy();
}
/// A completed temporary stage into the spares, its buffer and event kept and its charge still held; false if full.
fn keepSpare(n: *Node) bool {
    if (!n.reusable or n.data != .pinned or n.data.pinned.event == null) return false;
    const len = n.data.pinned.bytes.len;
    lock();
    defer unlock();
    if (n.failed or spare_count >= spare_limits.count or len > spare_limits.bytes - spare_bytes) return false;
    var at = &head;
    while (at.* != n) at = &at.*.?.next;
    at.* = n.next;
    n.next = spares;
    n.busy = false;
    spares = n;
    spare_count += 1;
    spare_bytes += len;
    changed.broadcast();
    return true;
}
/// The smallest spare of `d` in this thread's context that holds `need` bytes, out of the spares.
fn takeSpare(d: *const Driver, need: usize) ?*Node {
    lock();
    defer unlock();
    var best: ?*?*Node = null;
    var at = &spares;
    while (at.*) |n| : (at = &n.next) {
        if (n.driver != @intFromPtr(d) or n.context != current_context or n.data.pinned.bytes.len < need) continue;
        if (best == null or n.data.pinned.bytes.len < best.?.*.?.data.pinned.bytes.len) best = at;
    }
    const slot = best orelse return null;
    const n = slot.*.?;
    slot.* = n.next;
    n.next = null;
    spare_count -= 1;
    spare_bytes -= n.data.pinned.bytes.len;
    return n;
}
/// Frees the spares of `d` in `context`: a context's end calls it before the context goes.
pub fn dropSpares(d: *const Driver, context: abi.Context) void {
    dropMatching(d, context, false);
}
fn dropMatching(d: *const Driver, context: abi.Context, all: bool) void {
    lock();
    const out = unlinkSpares(d, context, all);
    const slabs = detachUploadSlabsLocked(d, context, all);
    unlock();
    releaseList(out);
    slabs.releaseAllUnlocked();
}
/// The spares of `d` (in `context` unless `all`) out of the list, the lock held; the caller frees them unlocked.
fn unlinkSpares(d: *const Driver, context: abi.Context, all: bool) ?*Node {
    var out: ?*Node = null;
    var at = &spares;
    while (at.*) |n| {
        if (n.driver != @intFromPtr(d) or (!all and n.context != context)) {
            at = &n.next;
            continue;
        }
        at.* = n.next;
        spare_count -= 1;
        spare_bytes -= n.data.pinned.bytes.len;
        n.next = out;
        out = n;
    }
    return out;
}
fn releaseList(list: ?*Node) void {
    var out = list;
    while (out) |n| {
        out = n.next;
        n.release();
    }
}
pub fn spareCount() usize {
    lock();
    defer unlock();
    return spare_count;
}
pub fn setSparesForTest(value: SpareLimits) void {
    if (!builtin.is_test) @compileError("test only");
    lock();
    defer unlock();
    std.debug.assert(spare_count == 0);
    spare_limits = value;
}
fn completed(d: *const Driver, context: abi.Context, stream: abi.Stream, all: bool, before: u64) void {
    var released: ?*Node = null;
    lock();
    var at = head;
    while (at) |n| {
        if (!n.busy and n.driver == @intFromPtr(d) and n.context == context and (all or n.stream == stream) and n.ticket < before) {
            n.busy = true;
            n.work_next = released;
            released = n;
        }
        at = n.next;
    }
    unlock();
    while (released) |n| {
        released = n.work_next;
        releaseTracked(n);
    }
}
fn hasRetained(d: *const Driver, context: abi.Context) bool {
    lock();
    defer unlock();
    var at = head;
    while (at) |n| {
        if (n.driver == @intFromPtr(d) and n.context == context and n.failed) return true;
        at = n.next;
    }
    return false;
}
pub fn captureBegin(stream: streams.Stream, mode: abi.CaptureMode) !void {
    try capture_scope.begin(stream, current_context, mode);
}
pub fn captureEnd(stream: streams.Stream) void {
    capture_scope.end(stream, current_context);
}
pub fn keepDriver(d: *const Driver) bool {
    lock();
    defer unlock();
    while (true) {
        // spares are complete, so they go first; a reaper close waits on may park one, so look again after each wait
        const out_spares = unlinkSpares(d, null, true);
        const out_slabs = detachUploadSlabsLocked(d, null, true);
        if (out_spares != null or out_slabs.count > 0) {
            unlock();
            releaseList(out_spares);
            out_slabs.releaseAllUnlocked();
            lock();
            continue;
        }
        var kept = false;
        var busy = false;
        for (upload_slabs) |s| {
            if (s.in_use and s.driver == @intFromPtr(d)) {
                busy = true;
                break;
            }
        }
        var at = head;
        while (at) |n| {
            if (n.driver == @intFromPtr(d)) {
                kept = true;
                busy = busy or n.busy;
            }
            at = n.next;
        }
        if (!busy) return kept;
        if (comptime builtin.is_test) if (on_close_wait) |hook| hook(); // the close fixture's signal: close is waiting
        changed.wait(&mutex);
    }
}
/// A pinned buffer no wait proved free: quarantine counts it and frees it after a later wait on its stream succeeds.
pub fn retainPinned(d: *const Driver, host: memory.HostBuffer, stream: streams.Stream) void {
    const n = newNode() catch {
        std.log.warn("copy source: {d} pinned bytes stay allocated: no quarantine node for them", .{host.bytes.len});
        return;
    };
    budget.charge(host.bytes.len);
    n.* = .{ .charge = n.charge + host.bytes.len, .failed = true, .driver = @intFromPtr(d), .context = current_context, .stream = stream.handle, .data = .{ .pinned = .{
        .bytes = host.bytes,
        .free = d.api.cuMemFreeHost,
        .event = null,
        .destroy = null,
        .query = null,
    } } };
    publish(n);
}
pub fn retained() usize {
    lock();
    defer unlock();
    var n: usize = 0;
    var at = head;
    while (at) |p| {
        n += 1;
        at = p.next;
    }
    return n;
}
pub fn synchronizeStream(d: *const Driver, stream: abi.Stream) @import("driver.zig").Error!void {
    const before = cutoff();
    const context = current_context;
    d.check(d.api.cuStreamSynchronize(stream), "cuStreamSynchronize") catch |e| {
        failed(d, context, stream, false, before);
        return e;
    };
    completed(d, context, stream, false, before);
}
pub fn synchronizeContext(d: *const Driver) @import("driver.zig").Error!void {
    const before = cutoff();
    const context = current_context;
    d.check(d.api.cuCtxSynchronize(), "cuCtxSynchronize") catch |e| {
        failed(d, context, null, true, before);
        return e;
    };
    completed(d, context, null, true, before);
}
pub fn streamDone(d: *const Driver, stream: abi.Stream) @import("driver.zig").Error!bool {
    const before = cutoff();
    const context = current_context;
    d.check(d.api.cuStreamQuery(stream), "cuStreamQuery") catch |e| switch (e) {
        error.NotReady => return false,
        else => return e,
    };
    completed(d, context, stream, false, before);
    return true;
}
fn quarantinePinnedSlab(d: *const Driver, raw_ptr: *anyopaque, len: usize, ev: abi.Event) void {
    const bytes: []align(16) u8 = @as([*]align(16) u8, @ptrCast(@alignCast(raw_ptr)))[0..len];
    memory.retainHost(len);
    if (ev == null) {
        retainPinned(d, .{ .d = d, .bytes = bytes }, .{ .d = d, .handle = null });
        return;
    }
    const n = newNode() catch {
        std.log.warn("copy source: {d} pinned bytes stay allocated: no quarantine node for them", .{len});
        return;
    };
    budget.charge(len);
    n.* = .{
        .charge = n.charge + len,
        .failed = true,
        .driver = @intFromPtr(d),
        .context = current_context,
        .stream = null,
        .data = .{ .pinned = .{
            .bytes = bytes,
            .free = d.api.cuMemFreeHost,
            .event = ev,
            .destroy = d.api.cuEventDestroy_v2,
            .query = null,
        } },
    };
    publish(n);
}

/// Double-buffered 2x32 MiB pinned async H2D upload for large weight transfers (>= 4 MiB; R3 W4 Volta 2x speedup).
/// Overlaps CPU page-cache memcpy with PCIe DMA (~11-12 GB/s on Gen3 x16) and caches both 32 MiB pinned slabs
/// per (driver, context) in a fixed 8-slot table (freed on `dropSpares` / `keepDriver`) without evicting foreign contexts.
fn pinnedDoubleBufferedCopy(d: *const Driver, dst: u64, bytes: []const u8) @import("driver.zig").Error!bool {
    const chunk_cap: usize = 32 << 20;
    if (bytes.len < (4 << 20)) return false;
    if (hasRetained(d, current_context)) try synchronizeContext(d);

    const use_cache = uploadSlabCacheEnabled();
    const want_len = if (use_cache) chunk_cap else @min(chunk_cap, bytes.len);

    var raw_ptrs: [2]?*anyopaque = .{ null, null };
    var evs: [2]abi.Event = .{ null, null };
    var alloc_len: usize = want_len;
    var owned_slot_idx: ?usize = null;

    if (use_cache) {
        lock();
        for (&upload_slabs, 0..) |*s, idx| {
            if (!s.in_use and s.ptrs[0] != null and s.ptrs[1] != null and
                s.evs[0] != null and s.evs[1] != null and
                s.driver == @intFromPtr(d) and s.context == current_context and
                s.len >= @min(chunk_cap, bytes.len))
            {
                s.in_use = true;
                raw_ptrs = s.ptrs;
                evs = s.evs;
                alloc_len = s.len;
                owned_slot_idx = idx;
                break;
            }
        }
        unlock();
    }

    if (raw_ptrs[0] == null) {
        const try_len = want_len;
        const fallback_len = @min(chunk_cap, bytes.len);
        alloc_len = try_len;
        var alloc_ok = true;
        for (0..2) |i| {
            if (d.api.cuMemHostAlloc(&raw_ptrs[i], alloc_len, abi.host_alloc_portable) != 0) {
                for (0..i) |j| if (raw_ptrs[j]) |p| {
                    _ = d.api.cuMemFreeHost(p);
                    raw_ptrs[j] = null;
                };
                alloc_ok = false;
                break;
            }
        }
        if (!alloc_ok and fallback_len < try_len) {
            alloc_len = fallback_len;
            alloc_ok = true;
            for (0..2) |i| {
                if (d.api.cuMemHostAlloc(&raw_ptrs[i], alloc_len, abi.host_alloc_portable) != 0) {
                    for (0..i) |j| if (raw_ptrs[j]) |p| {
                        _ = d.api.cuMemFreeHost(p);
                        raw_ptrs[j] = null;
                    };
                    alloc_ok = false;
                    break;
                }
            }
        }
        if (!alloc_ok) return false;

        for (0..2) |i| {
            if (d.api.cuEventCreate(&evs[i], abi.event_disable_timing) != 0) {
                for (0..i) |j| if (evs[j] != null) {
                    _ = d.api.cuEventDestroy_v2(evs[j]);
                };
                for (raw_ptrs) |mp| if (mp) |p| {
                    _ = d.api.cuMemFreeHost(p);
                };
                return false;
            }
        }
    }

    // Only cache full chunk_cap (32 MiB) slabs so an early 4 MiB copy or low-mem fallback never caches undersized slabs.
    const can_park = use_cache and (owned_slot_idx != null or alloc_len == chunk_cap);
    var pending: [2]bool = .{ false, false };
    var unrecorded_dma: [2]bool = .{ false, false };
    var sync_failed: [2]bool = .{ false, false };
    var completed_ok = false;
    defer {
        if (completed_ok and can_park) {
            var parked = false;
            lock();
            if (owned_slot_idx) |idx| {
                upload_slabs[idx].in_use = false;
                changed.broadcast();
                parked = true;
            } else {
                var already_cached = false;
                for (upload_slabs) |s| {
                    if (s.hasAlloc() and s.driver == @intFromPtr(d) and s.context == current_context) {
                        already_cached = true;
                        break;
                    }
                }
                if (!already_cached) {
                    for (&upload_slabs) |*s| {
                        if (!s.in_use and !s.hasAlloc()) {
                            s.* = .{
                                .in_use = false,
                                .driver = @intFromPtr(d),
                                .context = current_context,
                                .free_host = d.api.cuMemFreeHost,
                                .destroy_ev = d.api.cuEventDestroy_v2,
                                .ptrs = raw_ptrs,
                                .evs = evs,
                                .len = alloc_len,
                            };
                            parked = true;
                            break;
                        }
                    }
                }
            }
            unlock();
            if (!parked) {
                for (evs) |ev| if (ev != null) {
                    _ = d.api.cuEventDestroy_v2(ev);
                };
                for (raw_ptrs) |mp| if (mp) |p| {
                    _ = d.api.cuMemFreeHost(p);
                };
            }
        } else {
            if (owned_slot_idx) |idx| {
                lock();
                upload_slabs[idx] = .{};
                changed.broadcast();
                unlock();
            }
            // P0-1 safety: on any error path, NEVER destroy an in-flight event or free pinned memory while
            // async PCIe DMA may still be reading it. Sync recorded events (or stream for unrecorded DMA);
            // if synchronization fails, quarantine via retainPinned / pinned quarantine node instead of freeing!
            for (0..2) |i| {
                var safe_to_free = true;
                var quarantine_ev: abi.Event = null;
                if (unrecorded_dma[i]) {
                    if (d.api.cuStreamSynchronize(null) != 0) safe_to_free = false;
                } else if (pending[i]) {
                    if (sync_failed[i] or evs[i] == null or d.api.cuEventSynchronize(evs[i]) != 0) {
                        safe_to_free = false;
                        quarantine_ev = evs[i];
                    }
                }
                if (safe_to_free) {
                    if (evs[i] != null) _ = d.api.cuEventDestroy_v2(evs[i]);
                    if (raw_ptrs[i]) |p| _ = d.api.cuMemFreeHost(p);
                } else {
                    if (quarantine_ev == null and evs[i] != null) _ = d.api.cuEventDestroy_v2(evs[i]);
                    if (raw_ptrs[i]) |p| quarantinePinnedSlab(d, p, alloc_len, quarantine_ev);
                }
            }
        }
    }

    var at: usize = 0;
    var step: usize = 0;
    while (at < bytes.len) {
        const slot = step & 1;
        if (pending[slot]) {
            d.check(d.api.cuEventSynchronize(evs[slot]), "cuEventSynchronize") catch |e| {
                sync_failed[slot] = true;
                return e;
            };
            pending[slot] = false;
        }
        const n = @min(bytes.len - at, alloc_len);
        const p: [*]u8 = @ptrCast(raw_ptrs[slot].?);
        @memcpy(p[0..n], bytes[at..][0..n]);
        const target = std.math.add(u64, dst, at) catch return error.Invalid;
        try d.check(d.api.cuMemcpyHtoDAsync_v2(target, p, n, null), "cuMemcpyHtoDAsync");
        unrecorded_dma[slot] = true;
        try d.check(d.api.cuEventRecord(evs[slot], null), "cuEventRecord");
        unrecorded_dma[slot] = false;
        pending[slot] = true;
        at += n;
        step += 1;
    }
    for (0..2) |i| {
        if (pending[i]) {
            d.check(d.api.cuEventSynchronize(evs[i]), "cuEventSynchronize") catch |e| {
                sync_failed[i] = true;
                return e;
            };
            pending[i] = false;
        }
    }
    try synchronizeStream(d, null);
    completed_ok = true;
    return true;
}

/// The allocator argument is a compatibility hint; escaped custody never borrows it.
pub fn synchronousCopy(d: *const Driver, dst: u64, bytes: []const u8, gpa: std.mem.Allocator) @import("driver.zig").Error!void {
    if (capture_scope.active(d, current_context)) return error.UnownedCaptureSource;
    if (try pinnedDoubleBufferedCopy(d, dst, bytes)) return;
    var at: usize = 0;
    while (at < bytes.len) {
        const n = @min(bytes.len - at, 64 << 20);
        try syncChunk(d, std.math.add(u64, dst, at) catch return error.Invalid, bytes[at..][0..n], gpa);
        at += n;
    }
}
fn syncChunk(d: *const Driver, dst: u64, bytes: []const u8, _: std.mem.Allocator) @import("driver.zig").Error!void {
    if (bytes.len == 0) return;
    if (hasRetained(d, current_context)) try synchronizeContext(d);
    const n = try newNode();
    var transferred = false;
    defer if (!transferred) n.release();
    try budget.acquire(bytes.len, 0);
    n.charge += bytes.len;
    const owned = try durable.alignedAlloc(u8, .@"16", bytes.len);
    n.driver = @intFromPtr(d);
    n.context = current_context;
    n.data = .{ .cpu = owned };
    @memcpy(owned, bytes);
    const result = d.api.cuMemcpyHtoD_v2(dst, owned.ptr, owned.len);
    synchronizeStream(d, null) catch |e| {
        transferred = true;
        n.failed = true;
        publish(n);
        return e;
    };
    try d.check(result, "cuMemcpyHtoD");
}

/// Reusable pinned storage. take waits before mutation; close waits before release; deinit quarantines on failure.
pub const Stage = struct {
    // Compatibility hint only: custody storage always uses the durable core allocator.
    gpa: std.mem.Allocator = std.heap.page_allocator,
    buf: ?memory.HostBuffer = null,
    ev: ?streams.Event = null,
    pending: bool = false,
    stream: ?streams.Stream = null,
    context: abi.Context = null,
    event_valid: bool = false,
    used: usize = 0,
    holder: ?*Node = null,
    reusable: bool = false,
    /// A different current context leaves the saved owner pending for retry or quarantine.
    pub fn wait(s: *Stage) !void {
        if (!s.pending) return;
        if (s.context != current_context) return error.StageBusy;
        if (s.event_valid) try s.ev.?.synchronize() else try s.stream.?.synchronize();
        s.pending = false;
        s.event_valid = false;
    }
    pub fn take(s: *Stage, d: *const Driver, bytes: usize) ![]u8 {
        try s.wait();
        if (s.holder == null) {
            s.holder = try newNode();
        }
        if (s.buf == null or s.buf.?.bytes.len < bytes) {
            if (s.buf) |*b| {
                const len = b.bytes.len;
                b.free();
                budget.release(len, 0);
                s.holder.?.charge -= len;
            }
            s.buf = null;
            const len = @max(bytes, 4096);
            try budget.acquire(len, 0);
            errdefer budget.release(len, 0);
            s.buf = try memory.HostBuffer.alloc(d, len);
            s.holder.?.charge += len;
        }
        s.used = bytes;
        return s.buf.?.bytes[0..bytes];
    }
    pub fn issued(s: *Stage, d: *const Driver, stream: streams.Stream) !void {
        if (s.holder == null) return error.StageUnprepared;
        if (s.pending and s.context != current_context) return error.StageBusy;
        s.stream = stream;
        s.context = current_context;
        s.pending = true;
        s.event_valid = false;
        if (s.ev == null) s.ev = try streams.Event.init(d, false);
        try s.ev.?.record(stream);
        s.event_valid = true;
    }
    pub fn begin(s: *Stage, stream: streams.Stream) !void {
        if (s.buf == null or s.holder == null) return error.StageUnprepared;
        if (s.pending and (s.stream.?.d != stream.d or s.stream.?.handle != stream.handle or s.context != current_context)) try s.wait();
        s.stream = stream;
        s.context = current_context;
        s.pending = true;
        s.event_valid = false;
    }
    pub fn copyRangeTo(s: *Stage, destination: memory.DeviceBuffer, offset: usize, from: usize, len: usize, stream: streams.Stream) !void {
        if (s.buf == null or from > s.used or len > s.used - from) return error.Invalid;
        if (len == 0) return;
        try s.begin(stream);
        const dst = try destination.at(offset);
        if (len > destination.len - offset) return error.Invalid;
        try destination.d.check(destination.d.api.cuMemcpyHtoDAsync_v2(dst, s.buf.?.bytes[from..].ptr, len, stream.handle), "cuMemcpyHtoDAsync");
        try s.issued(destination.d, stream);
    }
    pub fn copyTo(s: *Stage, destination: memory.DeviceBuffer, offset: usize, stream: streams.Stream) !void {
        try s.copyRangeTo(destination, offset, 0, s.used, stream);
    }
    pub fn close(s: *Stage) !void {
        try s.wait();
        if (s.ev) |*e| e.deinit();
        if (s.buf) |*b| b.free();
        if (s.holder) |n| n.release();
        s.* = .{};
    }
    pub fn abandon(s: *Stage) void {
        s.retire(false);
    }
    fn retire(s: *Stage, bad: bool) void {
        if (!s.pending) {
            s.close() catch unreachable;
            return;
        }
        const n = s.holder.?;
        const b = s.buf.?;
        n.* = .{ .charge = n.charge, .failed = bad, .reusable = s.reusable, .driver = @intFromPtr(s.stream.?.d), .context = s.context, .stream = s.stream.?.handle, .data = .{ .pinned = .{
            .bytes = b.bytes,
            .free = b.d.api.cuMemFreeHost,
            .event = if (s.ev) |e| e.handle else null,
            .destroy = if (s.ev) |e| e.d.api.cuEventDestroy_v2 else null,
            .query = if (s.event_valid) s.ev.?.d.api.cuEventQuery else null,
        } } };
        publish(n);
        s.* = .{};
    }
    pub fn deinit(s: *Stage) void {
        s.close() catch s.retire(true);
    }
};
/// Stable pinned storage. Graph owners keep it until graph disposal and mark each replay before release.
pub const Buffer = struct {
    d: *const Driver,
    bytes: []align(16) u8,
    stage: Stage,
    pub fn alloc(d: *const Driver, len: usize) !Buffer {
        return allocKind(d, len, false);
    }
    pub fn allocMapped(d: *const Driver, len: usize) !Buffer {
        return allocKind(d, len, true);
    }
    fn allocKind(d: *const Driver, len: usize, mapped: bool) !Buffer {
        var s: Stage = .{};
        errdefer s.deinit();
        s.holder = try newNode();
        try budget.acquire(len, 0);
        errdefer budget.release(len, 0);
        s.buf = if (mapped) try memory.HostBuffer.allocMapped(d, len) else try memory.HostBuffer.alloc(d, len);
        s.holder.?.charge += len;
        s.used = len;
        return .{ .d = d, .bytes = s.buf.?.bytes, .stage = s };
    }
    pub fn slice(b: Buffer, comptime T: type) []T {
        return std.mem.bytesAsSlice(T, b.bytes[0 .. b.bytes.len / @sizeOf(T) * @sizeOf(T)]);
    }
    pub fn device(b: Buffer) !abi.DevicePtr {
        return b.stage.buf.?.device();
    }
    pub fn wait(b: *Buffer) !void {
        try b.stage.wait();
    }
    pub fn mark(b: *Buffer, stream: streams.Stream) !void {
        try b.stage.begin(stream);
    }
    pub fn copyTo(b: *Buffer, destination: memory.DeviceBuffer, offset: usize, bytes: []const u8, stream: streams.Stream) !void {
        const start = @intFromPtr(bytes.ptr);
        const base = @intFromPtr(b.bytes.ptr);
        if (start < base or start - base > b.bytes.len or bytes.len > b.bytes.len - (start - base)) return error.Invalid;
        try b.stage.copyRangeTo(destination, offset, start - base, bytes.len, stream);
    }
    pub fn free(b: *Buffer) void {
        b.stage.deinit();
        b.* = undefined;
    }
};

/// Temporary inputs transfer ownership to quarantine immediately; stream completion releases the private copy.
pub fn enqueue(d: *const Driver, dst: u64, bytes: []const u8, stream: streams.Stream) @import("driver.zig").Error!void {
    var at: usize = 0;
    while (at < bytes.len) {
        const n = @min(bytes.len - at, 64 << 20);
        try asyncChunk(d, std.math.add(u64, dst, at) catch return error.Invalid, bytes[at..][0..n], stream);
        at += n;
        if (at < bytes.len) try stream.synchronize();
    }
}
fn asyncChunk(d: *const Driver, dst: u64, bytes: []const u8, stream: streams.Stream) @import("driver.zig").Error!void {
    if (bytes.len == 0) return;
    if (capture_scope.active(d, current_context)) return error.UnownedCaptureSource;
    reap(d);
    if (hasRetained(d, current_context)) try synchronizeContext(d);
    if (takeSpare(d, bytes.len)) |n| return reissue(n, d, dst, bytes, stream);
    var s: Stage = .{};
    defer s.deinit();
    const room = if (spare_limits.count == 0) bytes.len else std.math.ceilPowerOfTwo(usize, bytes.len) catch bytes.len;
    const buf = s.take(d, room) catch |e| retry: {
        if (e != error.CopySourceLimit or spareCount() == 0) return e;
        dropSpares(d, current_context); // a spare's bytes count against the bound: free them, then try once more
        break :retry try s.take(d, room);
    };
    @memcpy(buf[0..bytes.len], bytes);
    s.copyRangeTo(.{ .d = d, .ptr = dst, .len = bytes.len }, 0, 0, bytes.len, stream) catch |e| {
        if (s.pending) s.retire(true);
        return e;
    };
    s.reusable = true;
    s.abandon();
}
/// A spare's buffer and event for another copy, tracked again until completion; a failed call quarantines it.
fn reissue(n: *Node, d: *const Driver, dst: u64, bytes: []const u8, stream: streams.Stream) @import("driver.zig").Error!void {
    const p = &n.data.pinned;
    @memcpy(p.bytes[0..bytes.len], bytes);
    n.stream = stream.handle;
    p.query = null;
    errdefer {
        n.failed = true;
        publish(n);
    }
    try d.check(d.api.cuMemcpyHtoDAsync_v2(dst, p.bytes.ptr, bytes.len, stream.handle), "cuMemcpyHtoDAsync");
    try d.check(d.api.cuEventRecord(p.event.?, stream.handle), "cuEventRecord");
    p.query = d.api.cuEventQuery;
    publish(n);
}
fn failed(d: *const Driver, context: abi.Context, stream: abi.Stream, all: bool, before: u64) void {
    lock();
    defer unlock();
    var at = head;
    while (at) |n| {
        if (n.driver == @intFromPtr(d) and n.context == context and (all or n.stream == stream) and n.ticket < before)
            n.failed = true;
        at = n.next;
    }
}
fn reap(d: *const Driver) void {
    var pending: ?*Node = null;
    lock();
    var at = head;
    while (at) |n| {
        if (!n.busy and n.driver == @intFromPtr(d) and n.context == current_context and n.data == .pinned and n.data.pinned.query != null) {
            n.busy = true;
            n.work_next = pending;
            pending = n;
        }
        at = n.next;
    }
    unlock();
    while (pending) |n| {
        pending = n.work_next;
        const p = n.data.pinned;
        const result = p.query.?(p.event.?);
        if (result == 0) releaseTracked(n) else {
            @import("context_health.zig").observe(d, n.context, result);
            lock();
            if (result != abi.error_not_ready) n.failed = true;
            n.busy = false;
            changed.broadcast();
            unlock();
        }
    }
}

test {
    _ = @import("copy_source_test.zig");
    _ = @import("copy_source_context_test.zig");
    _ = @import("copy_source_limits_test.zig");
    _ = @import("copy_source_capture_test.zig");
    _ = @import("copy_source_spare_test.zig");
}

test "driver close waits through reaper query, event destruction and host release" {
    try @import("copy_source_race_test.zig").run(reap, false);
}
test "driver close waits through completion release callbacks" {
    try @import("copy_source_race_test.zig").run(reap, true);
}
test "driver close frees the spare a reaper parks while close waits on it" {
    try @import("copy_source_close_test.zig").run(reap);
}

test "cached pinned upload slabs reuse allocations across large copies and release on dropSpares" {
    const t = std.testing;
    const SlabFake = struct {
        var allocs: usize = 0;
        var frees: usize = 0;
        var ev_creates: usize = 0;
        var ev_destroys: usize = 0;
        var next_ptr: usize = 1;
        var next_ev: usize = 1;
        var slabs: [2]?[]align(16) u8 = .{ null, null };

        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            // Back only the first 4 MiB + remainder check? Allocate real tiny page-backed buffer?
            // Use page_allocator for 32 MiB virtual slice (zero-cost COW until touched) so memcpy succeeds!
            const buf = std.heap.page_allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
            for (&slabs) |*s| if (s.* == null) {
                s.* = buf;
                break;
            };
            allocs += 1;
            next_ptr += 1;
            out.* = buf.ptr;
            return 0;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
            for (&slabs) |*s| if (s.*) |b| if (@intFromPtr(b.ptr) == @intFromPtr(ptr)) {
                std.heap.page_allocator.free(b);
                s.* = null;
                frees += 1;
                return 0;
            };
            return abi.error_not_ready;
        }
        fn evCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
            ev_creates += 1;
            out.* = @ptrFromInt(next_ev);
            next_ev += 1;
            return 0;
        }
        fn evDestroy(_: abi.Event) callconv(.c) abi.Result {
            ev_destroys += 1;
            return 0;
        }
        fn evOk(_: abi.Event) callconv(.c) abi.Result {
            return 0;
        }
        fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn copyAsync(_: u64, _: ?*const anyopaque, _: usize, _: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
    };
    var d: Driver = undefined;
    d.api.cuMemHostAlloc = SlabFake.hostAlloc;
    d.api.cuMemFreeHost = SlabFake.hostFree;
    d.api.cuEventCreate = SlabFake.evCreate;
    d.api.cuEventDestroy_v2 = SlabFake.evDestroy;
    d.api.cuEventRecord = SlabFake.evRecord;
    d.api.cuEventSynchronize = SlabFake.evOk;
    d.api.cuMemcpyHtoDAsync_v2 = SlabFake.copyAsync;
    d.api.cuStreamSynchronize = SlabFake.streamSync;

    setCurrent(@ptrFromInt(77));
    setUploadSlabCacheForTest(true);
    defer {
        dropSpares(&d, @ptrFromInt(77));
        setUploadSlabCacheForTest(false);
    }

    const payload = try std.heap.page_allocator.alloc(u8, 4 << 20);
    defer std.heap.page_allocator.free(payload);
    @memset(payload, 0xAB);

    // Three consecutive 4 MiB uploads must allocate the 2 slabs only ONCE (0 intermediate frees).
    for (0..3) |_| try synchronousCopy(&d, 4096, payload, t.allocator);
    try t.expectEqual(@as(usize, 2), SlabFake.allocs);
    try t.expectEqual(@as(usize, 0), SlabFake.frees);
    try t.expectEqual(@as(usize, 2), SlabFake.ev_creates);
    try t.expectEqual(@as(usize, 0), SlabFake.ev_destroys);

    // Context teardown frees both cached slabs and events cleanly.
    dropSpares(&d, @ptrFromInt(77));
    try t.expectEqual(@as(usize, 2), SlabFake.frees);
    try t.expectEqual(@as(usize, 2), SlabFake.ev_destroys);
}

test "cached upload slabs isolate contexts without evicting foreign events and always allocate 32 MiB" {
    const t = std.testing;
    const MultiFake = struct {
        var allocs: usize = 0;
        var frees: usize = 0;
        var ev_destroys: usize = 0;
        var last_alloc_len: usize = 0;
        var next_ev: usize = 100;
        var bufs: [8]?[]align(16) u8 = @splat(null);

        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            const buf = std.heap.page_allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
            for (&bufs) |*b| if (b.* == null) {
                b.* = buf;
                break;
            };
            allocs += 1;
            last_alloc_len = len;
            out.* = buf.ptr;
            return 0;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
            for (&bufs) |*b| if (b.*) |slice| if (@intFromPtr(slice.ptr) == @intFromPtr(ptr)) {
                std.heap.page_allocator.free(slice);
                b.* = null;
                frees += 1;
                return 0;
            };
            return abi.error_not_ready;
        }
        fn evCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
            out.* = @ptrFromInt(next_ev);
            next_ev += 1;
            return 0;
        }
        fn evDestroy(_: abi.Event) callconv(.c) abi.Result {
            ev_destroys += 1;
            return 0;
        }
        fn evOk(_: abi.Event) callconv(.c) abi.Result {
            return 0;
        }
        fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn copyAsync(_: u64, _: ?*const anyopaque, _: usize, _: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
    };

    var d: Driver = undefined;
    d.api.cuMemHostAlloc = MultiFake.hostAlloc;
    d.api.cuMemFreeHost = MultiFake.hostFree;
    d.api.cuEventCreate = MultiFake.evCreate;
    d.api.cuEventDestroy_v2 = MultiFake.evDestroy;
    d.api.cuEventRecord = MultiFake.evRecord;
    d.api.cuEventSynchronize = MultiFake.evOk;
    d.api.cuMemcpyHtoDAsync_v2 = MultiFake.copyAsync;
    d.api.cuStreamSynchronize = MultiFake.streamSync;

    setUploadSlabCacheForTest(true);
    defer {
        dropSpares(&d, @ptrFromInt(101));
        dropSpares(&d, @ptrFromInt(102));
        setUploadSlabCacheForTest(false);
    }

    const payload4 = try std.heap.page_allocator.alloc(u8, 4 << 20);
    defer std.heap.page_allocator.free(payload4);
    @memset(payload4, 0x11);
    const payload8 = try std.heap.page_allocator.alloc(u8, 8 << 20);
    defer std.heap.page_allocator.free(payload8);
    @memset(payload8, 0x22);

    // Context 101: 4 MiB copy allocates 32 MiB cached slabs.
    setCurrent(@ptrFromInt(101));
    try synchronousCopy(&d, 4096, payload4, t.allocator);
    try t.expectEqual(@as(usize, 2), MultiFake.allocs);
    try t.expectEqual(@as(usize, 32 << 20), MultiFake.last_alloc_len);
    try t.expectEqual(@as(usize, 0), MultiFake.frees);
    try t.expectEqual(@as(usize, 0), MultiFake.ev_destroys);

    // Context 102: allocates its own 2 slabs WITHOUT evicting or destroying Context 101's events/slabs!
    setCurrent(@ptrFromInt(102));
    try synchronousCopy(&d, 4096, payload4, t.allocator);
    try t.expectEqual(@as(usize, 4), MultiFake.allocs);
    try t.expectEqual(@as(usize, 0), MultiFake.frees);
    try t.expectEqual(@as(usize, 0), MultiFake.ev_destroys);

    // Context 101: 8 MiB copy reuses its cached 32 MiB slabs with 0 new allocs!
    setCurrent(@ptrFromInt(101));
    try synchronousCopy(&d, 4096, payload8, t.allocator);
    try t.expectEqual(@as(usize, 4), MultiFake.allocs);
    try t.expectEqual(@as(usize, 0), MultiFake.frees);

    // Dropping Context 101 frees ONLY Context 101's 2 slabs; Context 102 remains live and reusable.
    dropSpares(&d, @ptrFromInt(101));
    try t.expectEqual(@as(usize, 2), MultiFake.frees);
    try t.expectEqual(@as(usize, 2), MultiFake.ev_destroys);

    setCurrent(@ptrFromInt(102));
    try synchronousCopy(&d, 4096, payload8, t.allocator);
    try t.expectEqual(@as(usize, 4), MultiFake.allocs);

    dropSpares(&d, @ptrFromInt(102));
    try t.expectEqual(@as(usize, 4), MultiFake.frees);
    try t.expectEqual(@as(usize, 4), MultiFake.ev_destroys);
}

test "pinnedDoubleBufferedCopy error path syncs or quarantines in-flight slabs before free" {
    const t = std.testing;
    const ErrFake = struct {
        var copy_calls: usize = 0;
        var fail_copy_on: usize = 0;
        var fail_ev_sync: bool = false;
        var ev_sync_before_free: bool = false;
        var ev_sync_calls: usize = 0;
        var frees: usize = 0;
        var ev_destroys: usize = 0;
        var next_ev: usize = 500;
        var bufs: [4]?[]align(16) u8 = @splat(null);

        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            const buf = std.heap.page_allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
            for (&bufs) |*b| if (b.* == null) {
                b.* = buf;
                break;
            };
            out.* = buf.ptr;
            return 0;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
            for (&bufs) |*b| if (b.*) |slice| if (@intFromPtr(slice.ptr) == @intFromPtr(ptr)) {
                std.heap.page_allocator.free(slice);
                b.* = null;
                frees += 1;
                return 0;
            };
            return abi.error_not_ready;
        }
        fn evCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
            out.* = @ptrFromInt(next_ev);
            next_ev += 1;
            return 0;
        }
        fn evDestroy(_: abi.Event) callconv(.c) abi.Result {
            ev_destroys += 1;
            return 0;
        }
        fn evSync(_: abi.Event) callconv(.c) abi.Result {
            ev_sync_calls += 1;
            if (frees == 0 and ev_destroys == 0) ev_sync_before_free = true;
            return if (fail_ev_sync) abi.error_not_ready else 0;
        }
        fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn copyAsync(_: u64, _: ?*const anyopaque, _: usize, _: abi.Stream) callconv(.c) abi.Result {
            copy_calls += 1;
            return if (copy_calls == fail_copy_on) abi.error_not_ready else 0;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn ctxSync() callconv(.c) abi.Result {
            return 0;
        }
        fn errName(_: abi.Result, out: *?[*:0]const u8) callconv(.c) abi.Result {
            out.* = "CUDA_ERROR_ILLEGAL_ADDRESS";
            return 0;
        }
        fn errStr(_: abi.Result, out: *?[*:0]const u8) callconv(.c) abi.Result {
            out.* = "fake error";
            return 0;
        }
    };

    var d: Driver = undefined;
    d.api.cuGetErrorName = ErrFake.errName;
    d.api.cuGetErrorString = ErrFake.errStr;
    d.api.cuMemHostAlloc = ErrFake.hostAlloc;
    d.api.cuMemFreeHost = ErrFake.hostFree;
    d.api.cuEventCreate = ErrFake.evCreate;
    d.api.cuEventDestroy_v2 = ErrFake.evDestroy;
    d.api.cuEventRecord = ErrFake.evRecord;
    d.api.cuEventSynchronize = ErrFake.evSync;
    d.api.cuMemcpyHtoDAsync_v2 = ErrFake.copyAsync;
    d.api.cuStreamSynchronize = ErrFake.streamSync;
    d.api.cuCtxSynchronize = ErrFake.ctxSync;

    setCurrent(@ptrFromInt(201));
    setUploadSlabCacheForTest(false);

    // 36 MiB forces 2 chunks (32 MiB on slot 0 + 4 MiB on slot 1).
    const payload = try std.heap.page_allocator.alloc(u8, 36 << 20);
    defer std.heap.page_allocator.free(payload);

    // Case 1: 2nd chunk copyAsync fails while slot 0 event is in-flight; evSync succeeds -> sync runs BEFORE free/destroy.
    ErrFake.copy_calls = 0;
    ErrFake.fail_copy_on = 2;
    ErrFake.fail_ev_sync = false;
    ErrFake.ev_sync_before_free = false;
    ErrFake.ev_sync_calls = 0;
    ErrFake.frees = 0;
    ErrFake.ev_destroys = 0;
    try t.expectError(error.NotReady, synchronousCopy(&d, 4096, payload, t.allocator));
    try t.expect(ErrFake.ev_sync_before_free);
    try t.expectEqual(@as(usize, 1), ErrFake.ev_sync_calls);
    try t.expectEqual(@as(usize, 2), ErrFake.frees);
    try t.expectEqual(@as(usize, 2), ErrFake.ev_destroys);
    try t.expectEqual(@as(usize, 0), retained());

    // Case 2: 2nd chunk copyAsync fails AND cuEventSynchronize(slot 0) fails -> slot 0 MUST be quarantined, NOT freed!
    ErrFake.copy_calls = 0;
    ErrFake.fail_copy_on = 2;
    ErrFake.fail_ev_sync = true;
    ErrFake.ev_sync_calls = 0;
    ErrFake.frees = 0;
    ErrFake.ev_destroys = 0;
    try t.expectError(error.NotReady, synchronousCopy(&d, 4096, payload, t.allocator));
    try t.expectEqual(@as(usize, 1), ErrFake.ev_sync_calls);
    try t.expectEqual(@as(usize, 1), ErrFake.frees); // Only idle slot 1 freed; in-flight slot 0 quarantined!
    try t.expectEqual(@as(usize, 1), ErrFake.ev_destroys);
    try t.expectEqual(@as(usize, 1), retained());

    // Later context sync drains quarantine cleanly and frees slot 0 + its event.
    try synchronizeContext(&d);
    try t.expectEqual(@as(usize, 0), retained());
    try t.expectEqual(@as(usize, 2), ErrFake.frees);
    try t.expectEqual(@as(usize, 2), ErrFake.ev_destroys);
}
