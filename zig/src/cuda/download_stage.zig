//! A thread's page-locked bounce for synchronous downloads on integrated GPUs.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Error = @import("driver.zig").Error;
const memory = @import("memory.zig");

/// The largest piece one copy takes; larger downloads go through in pieces.
pub const most: usize = 4 << 20;

const Held = struct { tid: std.Thread.Id, d: *const Driver, bytes: []align(16) u8 };
const Device = struct { d: *const Driver, integrated: bool };
var mu: std.atomic.Mutex = .unlocked;
var held_slots: [32]?Held = @splat(null);
threadlocal var device: ?Device = null;

fn lockSlots() void {
    while (!mu.tryLock()) std.Thread.yield() catch {};
}

/// Whether this thread's current device shares memory with the host; read once per driver.
pub fn integrated(d: *const Driver) Error!bool {
    if (device) |one| if (one.d == d) return one.integrated;
    var dev: abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
    var v: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&v, .integrated, dev), "cuDeviceGetAttribute");
    device = .{ .d = d, .integrated = v != 0 };
    return v != 0;
}

/// This thread's page-locked buffer of at least `len` bytes; tracked globally so `closeDriver` frees across all threads (R3 P0-A).
pub fn take(d: *const Driver, len: usize) Error![]align(16) u8 {
    const tid = std.Thread.getCurrentId();
    lockSlots();
    for (&held_slots) |*slot| {
        if (slot.*) |h| {
            if (h.tid == tid) {
                if (h.d == d and h.bytes.len >= len) {
                    mu.unlock();
                    return h.bytes[0..len];
                }
                slot.* = null;
                mu.unlock();
                _ = h.d.api.cuMemFreeHost(h.bytes.ptr);
                memory.releaseRetainedHost(h.bytes.len);
                break;
            }
        }
    } else {
        mu.unlock();
    }
    const size = @min(most, std.math.ceilPowerOfTwoAssert(usize, @max(len, 64 << 10)));
    var p: ?*anyopaque = null;
    try d.check(d.api.cuMemHostAlloc(&p, size, abi.host_alloc_portable), "cuMemHostAlloc");
    const base: [*]align(16) u8 = @ptrCast(@alignCast(p.?));
    const slice = base[0..size];
    memory.retainHost(size);
    lockSlots();
    var stored = false;
    for (&held_slots) |*slot| {
        if (slot.* == null) {
            slot.* = .{ .tid = tid, .d = d, .bytes = slice };
            stored = true;
            break;
        }
    }
    mu.unlock();
    if (!stored) {
        _ = d.api.cuMemFreeHost(slice.ptr);
        memory.releaseRetainedHost(size);
        return error.OutOfDeviceMemory;
    }
    return slice[0..len];
}

/// Frees this thread's buffer, if one is held.
pub fn drop() void {
    const tid = std.Thread.getCurrentId();
    lockSlots();
    var found: ?Held = null;
    for (&held_slots) |*slot| {
        if (slot.*) |h| {
            if (h.tid == tid) {
                found = h;
                slot.* = null;
                break;
            }
        }
    }
    mu.unlock();
    if (found) |h| {
        _ = h.d.api.cuMemFreeHost(h.bytes.ptr);
        memory.releaseRetainedHost(h.bytes.len);
    }
}

/// Forgets the cached device reading (tests use distinct drivers, but a fake may reuse one).
pub fn forget() void {
    device = null;
}

/// Releases ALL threads' bounce buffers belonging to driver `d` before its library closes (fixes R3 P0-A 512 KiB host leak!).
pub fn closeDriver(d: *const Driver) void {
    var to_free: [32]?Held = @splat(null);
    var n: usize = 0;
    lockSlots();
    for (&held_slots) |*slot| {
        if (slot.*) |h| {
            if (h.d == d) {
                to_free[n] = h;
                n += 1;
                slot.* = null;
            }
        }
    }
    mu.unlock();
    for (to_free[0..n]) |mh| if (mh) |h| {
        _ = h.d.api.cuMemFreeHost(h.bytes.ptr);
        memory.releaseRetainedHost(h.bytes.len);
    };
    if (device) |one| if (one.d == d) forget();
}
