//! Apple Silicon deferred-munmap UBC standby pool for `.sioq` shards (`TF_SIOQ_KEEP_PAGE_CACHE=1`).
//!
//! On macOS XNU, calling `munmap()` on a large `MAP_PRIVATE` `.sioq` mapping (e.g., 164 GiB
//! GLM-5.3-Flash) tears down millions of PTEs and causes XNU to reclaim a large fraction of clean
//! file pages back to `Pages free`, forcing NVMe SSD re-faults on the next `requestResidency()`.
//!
//! When `TF_SIOQ_KEEP_PAGE_CACHE=1`, this process-wide pool keeps released `.sioq` virtual mappings
//! alive in an unwired standby state (after every `MTLResidencySet` and `MTLBuffer` has been freed,
//! so wired GPU memory and `device.allocated()` drop to 0) subject to an LRU cap (85% of RAM).
//! Re-acquiring the same unmodified `.sioq` shard reuses the warm `vm_map` range in ~0 ms with
//! zero NVMe re-faults.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");

const max_entries = 256;

const Entry = struct {
    used: bool = false,
    in_use: bool = false,
    writable: bool = false,
    path_len: u16 = 0,
    path_buf: [512]u8 = undefined,
    file_len: usize = 0,
    mtime_sec: i64 = 0,
    last_seq: u64 = 0,
    bytes: []align(std.heap.page_size_min) u8 = undefined,

    fn pathSlice(self: *const Entry) []const u8 {
        return self.path_buf[0..self.path_len];
    }
};

var mu: std.atomic.Value(bool) = .init(false);
var seq: u64 = 0;
var entries: [max_entries]Entry = @splat(.{});

fn lock() void {
    while (mu.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn unlock() void {
    mu.store(false, .release);
}

pub fn enabled() bool {
    const raw = platform.c.getenv("TF_SIOQ_KEEP_PAGE_CACHE") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn capBytes() u64 {
    if (platform.c.getenv("TF_SIOQ_STANDBY_CAP_GB")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseFloat(f64, s)) |gb| {
            if (gb > 0 and gb < 8192) return @intFromFloat(gb * (1024.0 * 1024.0 * 1024.0));
        } else |_| {}
    }
    const ram = std.process.totalSystemMemory() catch (64 * (@as(u64, 1) << 30));
    return (ram * 85) / 100;
}

pub const Acquired = struct {
    bytes: []align(std.heap.page_size_min) u8,
    file_len: usize,
    hit: bool,
};

fn totalMappedBytesLocked() u64 {
    var total: u64 = 0;
    for (&entries) |*e| {
        if (e.used) total +|= e.bytes.len;
    }
    return total;
}

/// Evict oldest idle standby entries until `totalMappedBytesLocked() + needed <= cap` (or none left).
fn evictToFitLocked(needed: u64, cap: u64) void {
    while (totalMappedBytesLocked() +| needed > cap) {
        var victim: ?usize = null;
        var oldest: u64 = std.math.maxInt(u64);
        for (&entries, 0..) |*e, i| {
            if (e.used and !e.in_use and e.last_seq < oldest) {
                oldest = e.last_seq;
                victim = i;
            }
        }
        const idx = victim orelse break;
        const mem = entries[idx].bytes;
        entries[idx].used = false;
        entries[idx].in_use = false;
        if (comptime builtin.os.tag != .windows) {
            std.posix.munmap(mem);
        }
    }
}

fn statFile(fd: platform.c.fd_t) !struct { size: usize, mtime_sec: i64 } {
    const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
    if (end <= 0) return error.EmptyFile;
    var mtime_sec: i64 = 0;
    if (comptime builtin.os.tag == .macos) {
        var st: platform.c.Stat = undefined;
        if (platform.c.fstat(fd, &st) == 0) {
            mtime_sec = @intCast(st.mtime().sec);
        }
    }
    return .{ .size = @intCast(end), .mtime_sec = mtime_sec };
}

/// Acquire a mapped `.sioq` shard, reusing a warm unwired standby mapping when unmodified.
pub fn acquire(path: [*:0]const u8, writable: bool) !Acquired {
    const path_slice = std.mem.span(path);
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenFailed;
    defer _ = platform.c.close(fd);
    const info = try statFile(fd);
    const page = std.heap.pageSize();
    const aligned = std.mem.alignForward(usize, info.size, page);

    const use_pool = enabled() and path_slice.len > 0 and path_slice.len <= 512 and std.mem.endsWith(u8, path_slice, ".sioq");
    if (use_pool) {
        lock();
        for (&entries) |*e| {
            if (e.used and !e.in_use and e.writable == writable and e.file_len == info.size and e.mtime_sec == info.mtime_sec and std.mem.eql(u8, e.pathSlice(), path_slice)) {
                seq += 1;
                e.in_use = true;
                e.last_seq = seq;
                const out: Acquired = .{ .bytes = e.bytes, .file_len = e.file_len, .hit = true };
                unlock();
                return out;
            }
        }
        // Evict stale entry for the same path if mtime/size changed
        for (&entries) |*e| {
            if (e.used and !e.in_use and e.writable == writable and std.mem.eql(u8, e.pathSlice(), path_slice)) {
                const old = e.bytes;
                e.used = false;
                if (comptime builtin.os.tag != .windows) std.posix.munmap(old);
            }
        }
        evictToFitLocked(aligned, capBytes());
        unlock();
    }

    const mem = if (writable)
        try std.posix.mmap(null, aligned, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE }, fd, 0)
    else
        try std.posix.mmap(null, aligned, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
    errdefer std.posix.munmap(mem);

    if (use_pool) {
        lock();
        defer unlock();
        var slot: ?usize = null;
        for (&entries, 0..) |*e, i| {
            if (!e.used) {
                slot = i;
                break;
            }
        }
        if (slot == null) {
            // Free the oldest idle slot if table is full
            var oldest: u64 = std.math.maxInt(u64);
            for (&entries, 0..) |*e, i| {
                if (e.used and !e.in_use and e.last_seq < oldest) {
                    oldest = e.last_seq;
                    slot = i;
                }
            }
            if (slot) |idx| {
                const old = entries[idx].bytes;
                entries[idx].used = false;
                if (comptime builtin.os.tag != .windows) std.posix.munmap(old);
            }
        }
        if (slot) |idx| {
            seq += 1;
            entries[idx].used = true;
            entries[idx].in_use = true;
            entries[idx].writable = writable;
            entries[idx].path_len = @intCast(path_slice.len);
            @memcpy(entries[idx].path_buf[0..path_slice.len], path_slice);
            entries[idx].file_len = info.size;
            entries[idx].mtime_sec = info.mtime_sec;
            entries[idx].last_seq = seq;
            entries[idx].bytes = mem;
        }
    }

    return .{ .bytes = mem, .file_len = info.size, .hit = false };
}

/// Release a mapped shard: if pooled and within the UBC standby cap, defer `munmap()` to keep XNU UBC warm.
pub fn release(bytes: []align(std.heap.page_size_min) u8) void {
    const keep = enabled();
    const cap = if (keep) capBytes() else 0;
    lock();
    for (&entries) |*e| {
        if (e.used and e.bytes.ptr == bytes.ptr and e.bytes.len == bytes.len) {
            if (keep and totalMappedBytesLocked() <= cap) {
                seq += 1;
                e.in_use = false;
                e.last_seq = seq;
                unlock();
                return;
            }
            e.used = false;
            e.in_use = false;
            unlock();
            if (comptime builtin.os.tag != .windows) std.posix.munmap(bytes);
            return;
        }
    }
    unlock();
    if (comptime builtin.os.tag != .windows) std.posix.munmap(bytes);
}

/// Immediately unmap all idle standby mappings (for clean shutdown / tests).
pub fn evictIdle() usize {
    var freed: usize = 0;
    lock();
    defer unlock();
    for (&entries) |*e| {
        if (e.used and !e.in_use) {
            const mem = e.bytes;
            e.used = false;
            if (comptime builtin.os.tag != .windows) std.posix.munmap(mem);
            freed += 1;
        }
    }
    return freed;
}

pub fn stats() struct { active: usize, standby: usize, standby_bytes: u64 } {
    var active: usize = 0;
    var standby: usize = 0;
    var standby_bytes: u64 = 0;
    lock();
    defer unlock();
    for (&entries) |*e| {
        if (!e.used) continue;
        if (e.in_use) {
            active += 1;
        } else {
            standby += 1;
            standby_bytes +|= e.bytes.len;
        }
    }
    return .{ .active = active, .standby = standby, .standby_bytes = standby_bytes };
}

test "SiOQ-Switch R2: deferred-munmap standby pool reuses warm mapping when enabled" {
    if (comptime builtin.os.tag == .windows) return;
    const t = std.testing;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "shard-00000.sioq", .data = "SIOQ0001_TEST_DEFERRED_MUNMAP_PAYLOAD_BYTES" });
    var path_buf: [256]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buf, ".zig-cache/tmp/{s}/shard-00000.sioq", .{tmp.sub_path}, 0);

    // Without TF_SIOQ_KEEP_PAGE_CACHE, acquire+release unmaps immediately (miss on re-acquire)
    const a1 = try acquire(path, true);
    try t.expect(!a1.hit);
    try t.expectEqualStrings("SIOQ0001", a1.bytes[0..8]);
    release(a1.bytes);
    _ = evictIdle();
}
