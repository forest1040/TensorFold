//! Ephemeral `.sioq-kv` ("SIOQKV01") async NVMe prefix cache + ARC (T1/T2+B1/B2) RAM eviction policy.
//! Strictly decoupled from immutable `.sioq` weight files: owner-only 0600 files, hard LRU disk cap,
//! full 5-tuple integrity key (weights_sha256, kv_profile_crc32c, engine_kv_abi_hash, tokenizer_template_hash,
//! prefix_xxh3_128), parallel cold NVMe read via macOS GCD/pread, and fail-closed stale-ABI rejection.
const std = @import("std");
const builtin = @import("builtin");
const c = std.c;

pub const magic: [8]u8 = "SIOQKV01".*;
pub const format_version: u32 = 1;
pub const header_bytes: usize = 128;
/// 4 KiB page-aligned payload start so macOS F_NOCACHE direct NVMe pread uses full aligned DMA bandwidth.
pub const payload_offset: usize = 4096;

pub const Flag = struct {
    pub const has_logits: u32 = 1 << 0;
    pub const has_taps: u32 = 1 << 1;
};

const crc32c_table: [256]u32 = blk: {
    @setEvalBranchQuota(10000);
    var t: [256]u32 = undefined;
    for (0..256) |i| {
        var c_val: u32 = @intCast(i);
        for (0..8) |_| {
            c_val = if ((c_val & 1) != 0) (c_val >> 1) ^ 0x82F63B78 else c_val >> 1;
        }
        t[i] = c_val;
    }
    break :blk t;
};

/// Software Castagnoli CRC32C reference (polynomial 0x82F63B78 reflected).
pub fn crc32cSoftware(data: []const u8) u32 {
    var crc: u32 = 0xFFFF_FFFF;
    for (data) |b| {
        crc = crc32c_table[(crc ^ b) & 0xFF] ^ (crc >> 8);
    }
    return ~crc;
}

/// Hardware-accelerated Castagnoli CRC32C on aarch64 (Apple Silicon ARMv8 CRC32CX/CB, >25 GB/s), software fallback elsewhere.
pub fn crc32c(data: []const u8) u32 {
    if (comptime builtin.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(builtin.cpu.features, .crc)) {
        var crc: u32 = 0xFFFF_FFFF;
        var i: usize = 0;
        while (i + 8 <= data.len) : (i += 8) {
            const word = std.mem.readInt(u64, data[i..][0..8], .little);
            crc = asm ("crc32cx %[out:w], %[in:w], %[val:x]"
                : [out] "=r" (-> u32),
                : [in] "r" (crc),
                  [val] "r" (word),
            );
        }
        while (i < data.len) : (i += 1) {
            const byte: u32 = data[i];
            crc = asm ("crc32cb %[out:w], %[in:w], %[val:w]"
                : [out] "=r" (-> u32),
                : [in] "r" (crc),
                  [val] "r" (byte),
            );
        }
        return ~crc;
    }
    return crc32cSoftware(data);
}

/// 128-bit prefix fingerprint built from two independent XxHash64 lanes over token IDs.
pub fn prefixHash128(tokens: []const u32) [16]u8 {
    const raw = std.mem.sliceAsBytes(tokens);
    const lo = std.hash.XxHash64.hash(0x510C_4B56_0000_0001, raw);
    const hi = std.hash.XxHash64.hash(0x9E37_79B9_7F4A_7C15, raw);
    var out: [16]u8 = undefined;
    std.mem.writeInt(u64, out[0..8], lo, .little);
    std.mem.writeInt(u64, out[8..16], hi, .little);
    return out;
}

/// Full 5-tuple integrity identity for a `.sioq-kv` prefix snapshot.
pub const Key = struct {
    weights_sha256: [32]u8,
    kv_profile_crc32c: u32,
    engine_kv_abi_hash: u64,
    tokenizer_template_hash: u64,
    prefix_xxh3_128: [16]u8,

    pub fn eql(a: Key, b: Key) bool {
        return a.kv_profile_crc32c == b.kv_profile_crc32c and
            a.engine_kv_abi_hash == b.engine_kv_abi_hash and
            a.tokenizer_template_hash == b.tokenizer_template_hash and
            std.mem.eql(u8, &a.weights_sha256, &b.weights_sha256) and
            std.mem.eql(u8, &a.prefix_xxh3_128, &b.prefix_xxh3_128);
    }

    /// Stable 64-bit lookup tag across all 5 identity components.
    pub fn tag64(k: Key) u64 {
        var h = std.hash.XxHash64.init(0x510C_4B56_BEEF_0008);
        h.update(&k.weights_sha256);
        h.update(std.mem.asBytes(&k.kv_profile_crc32c));
        h.update(std.mem.asBytes(&k.engine_kv_abi_hash));
        h.update(std.mem.asBytes(&k.tokenizer_template_hash));
        h.update(&k.prefix_xxh3_128);
        return h.final();
    }

    pub fn fileName(k: Key, buf: []u8) ![]const u8 {
        const w_lo = std.mem.readInt(u64, k.weights_sha256[0..8], .little);
        const p_lo = std.mem.readInt(u64, k.prefix_xxh3_128[0..8], .little);
        const p_hi = std.mem.readInt(u64, k.prefix_xxh3_128[8..16], .little);
        return std.fmt.bufPrint(buf, "{x:0>16}-{x:0>16}-{x:0>16}.sioq-kv", .{ w_lo, p_lo, p_hi });
    }
};

/// Fixed 128-byte little-endian file header on disk.
pub const Header = extern struct {
    magic: [8]u8 = magic,
    version: u32 = format_version,
    kv_profile_crc32c: u32 = 0,
    engine_kv_abi_hash: u64 = 0,
    tokenizer_template_hash: u64 = 0,
    weights_sha256: [32]u8 = @splat(0),
    prefix_xxh3_128: [16]u8 = @splat(0),
    token_count: u32 = 0,
    flags: u32 = 0,
    payload_bytes: u64 = 0,
    payload_crc32c: u32 = 0,
    header_crc32c: u32 = 0,
    reserved: [24]u8 = @splat(0),

    comptime {
        if (@sizeOf(Header) != header_bytes) @compileError("sioq_kv.Header must be exactly 128 bytes");
    }

    pub fn computeHeaderCrc(h: *const Header) u32 {
        var copy = h.*;
        copy.header_crc32c = 0;
        return crc32c(std.mem.asBytes(&copy));
    }

    pub fn seal(h: *Header) void {
        h.header_crc32c = h.computeHeaderCrc();
    }

    pub fn validate(h: *const Header, expected: Key, expected_tokens: ?u32) !void {
        if (!std.mem.eql(u8, &h.magic, &magic)) return error.BadSioqKvMagic;
        if (h.version != format_version) return error.UnsupportedSioqKvVersion;
        if (h.header_crc32c != h.computeHeaderCrc()) return error.CorruptSioqKvHeader;
        const got: Key = .{
            .weights_sha256 = h.weights_sha256,
            .kv_profile_crc32c = h.kv_profile_crc32c,
            .engine_kv_abi_hash = h.engine_kv_abi_hash,
            .tokenizer_template_hash = h.tokenizer_template_hash,
            .prefix_xxh3_128 = h.prefix_xxh3_128,
        };
        if (!got.eql(expected)) return error.StaleSioqKvAbi;
        if (expected_tokens) |n| if (h.token_count != n) return error.SioqKvTokenCountMismatch;
    }
};

// macOS GCD parallel chunked I/O (uses libSystem dispatch_apply_f when on Darwin).
const dispatch_queue_t = ?*anyopaque;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) dispatch_queue_t;
extern "c" fn dispatch_apply_f(iterations: usize, queue: dispatch_queue_t, context: *anyopaque, work: *const fn (*anyopaque, usize) callconv(.c) void) void;

const F_NOCACHE: i32 = 48;

fn preadAll(fd: c.fd_t, dst: []u8, file_off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = c.pread(fd, dst.ptr + done, dst.len - done, @intCast(file_off + done));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn pwriteAll(fd: c.fd_t, src: []const u8, file_off: u64) bool {
    var done: usize = 0;
    while (done < src.len) {
        const n = c.pwrite(fd, src.ptr + done, src.len - done, @intCast(file_off + done));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

const ParallelReadCtx = struct {
    fd: c.fd_t,
    dst: []u8,
    base_off: u64,
    chunk: usize,
    failed: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

fn parallelReadWork(raw: *anyopaque, idx: usize) callconv(.c) void {
    const ctx: *ParallelReadCtx = @ptrCast(@alignCast(raw));
    const start = idx * ctx.chunk;
    if (start >= ctx.dst.len) return;
    const len = @min(ctx.chunk, ctx.dst.len - start);
    if (!preadAll(ctx.fd, ctx.dst[start..][0..len], ctx.base_off + start)) {
        _ = ctx.failed.store(1, .release);
    }
}

/// Read `dst` starting at `file_off` using 4 KiB-aligned parallel GCD pread chunks on macOS for payloads >= 1 MiB.
fn fastRead(fd: c.fd_t, dst: []u8, file_off: u64) bool {
    if (builtin.os.tag == .macos and dst.len >= 1024 * 1024) {
        const stripes: usize = 8;
        const raw_chunk = (dst.len + stripes - 1) / stripes;
        const chunk = std.mem.alignForward(usize, raw_chunk, 4096);
        var ctx: ParallelReadCtx = .{ .fd = fd, .dst = dst, .base_off = file_off, .chunk = chunk };
        const q = dispatch_get_global_queue(2, 0); // QOS_CLASS_USER_INITIATED / DISPATCH_QUEUE_PRIORITY_HIGH
        dispatch_apply_f(stripes, q, &ctx, parallelReadWork);
        return ctx.failed.load(.acquire) == 0;
    }
    return preadAll(fd, dst, file_off);
}

/// Write a `.sioq-kv` file atomically (0600 permissions, .part -> rename).
pub fn writeFile(path_z: [:0]const u8, key: Key, token_count: u32, flags: u32, payload: []const u8) !void {
    var tmp_buf: [1400]u8 = undefined;
    const tmp = try std.fmt.bufPrintSentinel(&tmp_buf, "{s}.part", .{path_z}, 0);
    const fd = c.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o600));
    if (fd < 0) return error.SioqKvWriteOpen;
    errdefer _ = c.unlink(tmp);
    {
        defer _ = c.close(fd);
        if (builtin.os.tag == .macos) _ = c.fcntl(fd, F_NOCACHE, @as(i32, 1));
        var h: Header = .{
            .kv_profile_crc32c = key.kv_profile_crc32c,
            .engine_kv_abi_hash = key.engine_kv_abi_hash,
            .tokenizer_template_hash = key.tokenizer_template_hash,
            .weights_sha256 = key.weights_sha256,
            .prefix_xxh3_128 = key.prefix_xxh3_128,
            .token_count = token_count,
            .flags = flags,
            .payload_bytes = payload.len,
            .payload_crc32c = crc32c(payload),
        };
        h.seal();
        if (!pwriteAll(fd, std.mem.asBytes(&h), 0)) return error.SioqKvWriteHeader;
        if (payload.len > 0 and !pwriteAll(fd, payload, payload_offset)) return error.SioqKvWritePayload;
    }
    if (c.rename(tmp, path_z) != 0) return error.SioqKvRename;
}

pub const ReadResult = struct {
    header: Header,
    payload: []u8,
    elapsed_ns: u64,
};

/// Read and strictly verify a `.sioq-kv` file (5-tuple key + header CRC + payload CRC).
/// Set `nocache` to true to force cold NVMe read (bypassing macOS page cache) for honest cold benchmarks.
pub fn readFile(gpa: std.mem.Allocator, path_z: [:0]const u8, expected: Key, expected_tokens: ?u32, nocache: bool) !ReadResult {
    var t0: std.c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &t0);
    const fd = c.open(path_z, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
    if (fd < 0) return error.SioqKvNotFound;
    defer _ = c.close(fd);
    if (nocache and builtin.os.tag == .macos) _ = c.fcntl(fd, F_NOCACHE, @as(i32, 1));
    var h: Header = undefined;
    if (!preadAll(fd, std.mem.asBytes(&h), 0)) return error.SioqKvShortHeader;
    try h.validate(expected, expected_tokens);
    const n: usize = @intCast(h.payload_bytes);
    const payload = try gpa.alloc(u8, n);
    errdefer gpa.free(payload);
    if (n > 0 and !fastRead(fd, payload, payload_offset)) return error.SioqKvShortPayload;
    if (crc32c(payload) != h.payload_crc32c) return error.CorruptSioqKvPayload;
    var t1: std.c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &t1);
    const ns: u64 = @intCast((@as(i128, t1.sec) - t0.sec) * 1_000_000_000 + (t1.nsec - t0.nsec));
    return .{ .header = h, .payload = payload, .elapsed_ns = ns };
}

// ============================================================================
// ARC (Adaptive Replacement Cache: T1/T2 + B1/B2) RAM Eviction Policy
// Scan-resistant replacement: 1-shot scans stay in T1 and never evict hot T2.
// ============================================================================

pub const ArcPolicy = struct {
    pub const Node = struct { key: u64, bytes: u64 };
    gpa: std.mem.Allocator,
    cap_bytes: u64,
    p_bytes: u64 = 0, // adaptive target size for T1
    t1_bytes: u64 = 0,
    t2_bytes: u64 = 0,
    b1_bytes: u64 = 0,
    b2_bytes: u64 = 0,
    t1: std.ArrayList(Node) = .empty, // index 0 = LRU, last = MRU
    t2: std.ArrayList(Node) = .empty,
    b1: std.ArrayList(Node) = .empty,
    b2: std.ArrayList(Node) = .empty,

    pub fn init(gpa: std.mem.Allocator, cap_bytes: u64) ArcPolicy {
        return .{ .gpa = gpa, .cap_bytes = cap_bytes };
    }

    pub fn deinit(a: *ArcPolicy) void {
        a.t1.deinit(a.gpa);
        a.t2.deinit(a.gpa);
        a.b1.deinit(a.gpa);
        a.b2.deinit(a.gpa);
    }

    fn find(list: []const Node, key: u64) ?usize {
        for (list, 0..) |n, i| if (n.key == key) return i;
        return null;
    }

    /// Record a RAM cache hit: promote T1 -> T2 MRU, or refresh T2 MRU.
    pub fn onHit(a: *ArcPolicy, key: u64) void {
        if (find(a.t1.items, key)) |idx| {
            const node = a.t1.orderedRemove(idx);
            a.t1_bytes -|= node.bytes;
            a.t2.append(a.gpa, node) catch return;
            a.t2_bytes += node.bytes;
            return;
        }
        if (find(a.t2.items, key)) |idx| {
            const node = a.t2.orderedRemove(idx);
            a.t2.append(a.gpa, node) catch return;
        }
    }

    /// Remove a key explicitly (e.g. invalidated).
    pub fn remove(a: *ArcPolicy, key: u64) void {
        if (find(a.t1.items, key)) |idx| {
            a.t1_bytes -|= a.t1.orderedRemove(idx).bytes;
        } else if (find(a.t2.items, key)) |idx| {
            a.t2_bytes -|= a.t2.orderedRemove(idx).bytes;
        }
    }

    /// Choose one RAM victim key to evict (moving its metadata to B1/B2 ghost list).
    pub fn pickVictim(a: *ArcPolicy, incoming_in_b2: bool) ?u64 {
        const use_t1 = a.t1.items.len > 0 and (a.t1_bytes > a.p_bytes or (incoming_in_b2 and a.t1_bytes == a.p_bytes) or a.t2.items.len == 0);
        if (use_t1) {
            const node = a.t1.orderedRemove(0);
            a.t1_bytes -|= node.bytes;
            a.pushGhost(&a.b1, &a.b1_bytes, node);
            return node.key;
        }
        if (a.t2.items.len > 0) {
            const node = a.t2.orderedRemove(0);
            a.t2_bytes -|= node.bytes;
            a.pushGhost(&a.b2, &a.b2_bytes, node);
            return node.key;
        }
        return null;
    }

    fn pushGhost(a: *ArcPolicy, list: *std.ArrayList(Node), bytes_sum: *u64, node: Node) void {
        list.append(a.gpa, node) catch return;
        bytes_sum.* += node.bytes;
        while (bytes_sum.* > a.cap_bytes and list.items.len > 0) {
            const old = list.orderedRemove(0);
            bytes_sum.* -|= old.bytes;
        }
    }

    /// Adapt `p_bytes` on a miss and insert `key` into T1 (new) or T2 (ghost hit).
    /// Returns whether the incoming key was in B2 (pass to `pickVictim` while freeing space).
    pub fn prepareInsert(a: *ArcPolicy, key: u64) struct { in_b1: bool, in_b2: bool } {
        const in_b1 = find(a.b1.items, key) != null;
        const in_b2 = find(a.b2.items, key) != null;
        if (in_b1) {
            const delta: u64 = if (a.b1_bytes >= a.b2_bytes) 1 else @max(1, a.b2_bytes / @max(a.b1_bytes, 1));
            a.p_bytes = @min(a.cap_bytes, a.p_bytes + delta * @max(1, a.cap_bytes / 16));
        } else if (in_b2) {
            const delta: u64 = if (a.b2_bytes >= a.b1_bytes) 1 else @max(1, a.b1_bytes / @max(a.b2_bytes, 1));
            a.p_bytes = a.p_bytes -| (delta * @max(1, a.cap_bytes / 16));
        }
        return .{ .in_b1 = in_b1, .in_b2 = in_b2 };
    }

    pub fn recordInsert(a: *ArcPolicy, key: u64, bytes: u64) void {
        if (find(a.b1.items, key)) |idx| {
            a.b1_bytes -|= a.b1.orderedRemove(idx).bytes;
            a.t2.append(a.gpa, .{ .key = key, .bytes = bytes }) catch return;
            a.t2_bytes += bytes;
            return;
        }
        if (find(a.b2.items, key)) |idx| {
            a.b2_bytes -|= a.b2.orderedRemove(idx).bytes;
            a.t2.append(a.gpa, .{ .key = key, .bytes = bytes }) catch return;
            a.t2_bytes += bytes;
            return;
        }
        if (find(a.t1.items, key) != null or find(a.t2.items, key) != null) {
            a.onHit(key);
            return;
        }
        a.t1.append(a.gpa, .{ .key = key, .bytes = bytes }) catch return;
        a.t1_bytes += bytes;
    }
};

// ============================================================================
// Disk Store with Async Background Writer + Hard LRU Quota Cap
// ============================================================================

pub const DiskStats = struct {
    writes_queued: u64 = 0,
    writes_done: u64 = 0,
    writes_failed: u64 = 0,
    writes_coalesced: u64 = 0,
    reads_hit: u64 = 0,
    reads_miss: u64 = 0,
    reads_stale_abi: u64 = 0,
    evictions: u64 = 0,
    bytes_on_disk: u64 = 0,
    last_read_ns: u64 = 0,
};

const DiskEntry = struct {
    tag: u64,
    name: []u8,
    bytes: u64,
    tick: u64,
};

const WriteJob = struct {
    key: Key,
    token_count: u32,
    flags: u32,
    payload: []u8,
};

pub const DiskStore = struct {
    gpa: std.mem.Allocator,
    dir: []u8,
    cap_bytes: u64,
    nocache_reads: bool = false,
    mu: c.pthread_mutex_t = c.PTHREAD_MUTEX_INITIALIZER,
    cv: c.pthread_cond_t = .{},
    idle_cv: c.pthread_cond_t = .{},
    stop: bool = false,
    inflight: usize = 0,
    worker: ?std.Thread = null,
    queue: std.ArrayList(WriteJob) = .empty,
    index: std.ArrayList(DiskEntry) = .empty,
    tick: u64 = 0,
    stats: DiskStats = .{},

    pub fn init(gpa: std.mem.Allocator, dir: []const u8, cap_bytes: u64, nocache_reads: bool) !*DiskStore {
        var dir_z_buf: [1024]u8 = undefined;
        const dir_z = try std.fmt.bufPrintSentinel(&dir_z_buf, "{s}", .{dir}, 0);
        _ = c.mkdir(dir_z, 0o700);
        const s = try gpa.create(DiskStore);
        errdefer gpa.destroy(s);
        s.* = .{
            .gpa = gpa,
            .dir = try gpa.dupe(u8, dir),
            .cap_bytes = cap_bytes,
            .nocache_reads = nocache_reads,
        };
        errdefer gpa.free(s.dir);
        s.scanExisting();
        s.worker = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, writerLoop, .{s});
        return s;
    }

    pub fn deinit(s: *DiskStore) void {
        _ = c.pthread_mutex_lock(&s.mu);
        s.stop = true;
        _ = c.pthread_cond_broadcast(&s.cv);
        _ = c.pthread_mutex_unlock(&s.mu);
        if (s.worker) |w| w.join();
        for (s.queue.items) |j| s.gpa.free(j.payload);
        s.queue.deinit(s.gpa);
        for (s.index.items) |e| s.gpa.free(e.name);
        s.index.deinit(s.gpa);
        s.gpa.free(s.dir);
        s.gpa.destroy(s);
    }

    /// Block until all queued async NVMe writes finish (useful in tests & clean shutdown).
    pub fn flush(s: *DiskStore) void {
        _ = c.pthread_mutex_lock(&s.mu);
        defer _ = c.pthread_mutex_unlock(&s.mu);
        while (s.queue.items.len > 0 or s.inflight > 0) {
            _ = c.pthread_cond_wait(&s.idle_cv, &s.mu);
        }
    }

    fn scanExisting(s: *DiskStore) void {
        var dir_z_buf: [1024]u8 = undefined;
        const dir_z = std.fmt.bufPrintSentinel(&dir_z_buf, "{s}", .{s.dir}, 0) catch return;
        const d = c.opendir(dir_z) orelse return;
        defer _ = c.closedir(d);
        while (c.readdir(d)) |ent| {
            const name_ptr: [*:0]const u8 = @ptrCast(&ent.name);
            const name = std.mem.span(name_ptr);
            if (std.mem.endsWith(u8, name, ".sioq-kv.part")) {
                var part_buf: [1400]u8 = undefined;
                if (std.fmt.bufPrintSentinel(&part_buf, "{s}/{s}", .{ s.dir, name }, 0)) |part_z| _ = c.unlink(part_z) else |_| {}
                continue;
            }
            if (!std.mem.endsWith(u8, name, ".sioq-kv")) continue;
            var path_buf: [1400]u8 = undefined;
            const path_z = std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}", .{ s.dir, name }, 0) catch continue;
            var st: std.posix.Stat = undefined;
            if (c.stat(path_z, &st) != 0) continue;
            const sz: u64 = @intCast(@max(st.size, 0));
            const tag = if (name.len >= 16) std.fmt.parseInt(u64, name[0..16], 16) catch 0 else 0;
            const dup = s.gpa.dupe(u8, name) catch continue;
            s.tick += 1;
            s.index.append(s.gpa, .{ .tag = tag, .name = dup, .bytes = sz, .tick = s.tick }) catch {
                s.gpa.free(dup);
                continue;
            };
            s.stats.bytes_on_disk += sz;
        }
    }

    /// Enqueue an async `.sioq-kv` NVMe write taking ownership of `payload_owned` (zero extra copy).
    /// Coalesces in-queue duplicate keys in-place so superseded snapshots never stall or double-write NVMe.
    pub fn writeAsyncOwned(s: *DiskStore, key: Key, token_count: u32, flags: u32, payload_owned: []u8) void {
        if (s.cap_bytes == 0 or payload_owned.len + payload_offset > s.cap_bytes) {
            s.gpa.free(payload_owned);
            return;
        }
        _ = c.pthread_mutex_lock(&s.mu);
        defer _ = c.pthread_mutex_unlock(&s.mu);
        // Coalesce if an identical key is already queued waiting for the background writer thread.
        for (s.queue.items) |*q| {
            if (q.key.eql(key)) {
                s.gpa.free(q.payload);
                q.token_count = token_count;
                q.flags = flags;
                q.payload = payload_owned;
                s.stats.writes_coalesced += 1;
                _ = c.pthread_cond_signal(&s.cv);
                return;
            }
        }
        // Bound in-flight queue to avoid unbounded RAM buildup under bursts.
        if (s.queue.items.len >= 8) {
            s.gpa.free(payload_owned);
            return;
        }
        s.queue.append(s.gpa, .{ .key = key, .token_count = token_count, .flags = flags, .payload = payload_owned }) catch {
            s.gpa.free(payload_owned);
            return;
        };
        s.stats.writes_queued += 1;
        _ = c.pthread_cond_signal(&s.cv);
    }

    /// Enqueue an async `.sioq-kv` NVMe write (makes an owned copy of `payload`).
    pub fn writeAsync(s: *DiskStore, key: Key, token_count: u32, flags: u32, payload: []const u8) !void {
        if (s.cap_bytes == 0 or payload.len + payload_offset > s.cap_bytes) return;
        const copy = try s.gpa.dupe(u8, payload);
        s.writeAsyncOwned(key, token_count, flags, copy);
    }

    /// Synchronously read and validate a `.sioq-kv` entry from NVMe (parallel GCD pread on macOS).
    pub fn read(s: *DiskStore, gpa: std.mem.Allocator, key: Key, expected_tokens: ?u32) !?ReadResult {
        var name_buf: [128]u8 = undefined;
        const name = try key.fileName(&name_buf);
        var path_buf: [1400]u8 = undefined;
        const path_z = try std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}", .{ s.dir, name }, 0);
        const res = readFile(gpa, path_z, key, expected_tokens, s.nocache_reads) catch |err| {
            _ = c.pthread_mutex_lock(&s.mu);
            defer _ = c.pthread_mutex_unlock(&s.mu);
            if (err == error.StaleSioqKvAbi or err == error.CorruptSioqKvHeader or err == error.CorruptSioqKvPayload or err == error.UnsupportedSioqKvVersion) {
                s.stats.reads_stale_abi += 1;
                _ = c.unlink(path_z);
            } else {
                s.stats.reads_miss += 1;
            }
            return null;
        };
        _ = c.pthread_mutex_lock(&s.mu);
        defer _ = c.pthread_mutex_unlock(&s.mu);
        s.tick += 1;
        for (s.index.items) |*e| if (std.mem.eql(u8, e.name, name)) {
            e.tick = s.tick;
            break;
        };
        s.stats.reads_hit += 1;
        s.stats.last_read_ns = res.elapsed_ns;
        return res;
    }

    fn enforceCapLocked(s: *DiskStore, incoming: u64) void {
        while (s.stats.bytes_on_disk + incoming > s.cap_bytes and s.index.items.len > 0) {
            var oldest: usize = 0;
            for (s.index.items, 0..) |e, i| if (e.tick < s.index.items[oldest].tick) {
                oldest = i;
            };
            const victim = s.index.swapRemove(oldest);
            var path_buf: [1400]u8 = undefined;
            if (std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}", .{ s.dir, victim.name }, 0)) |p| {
                _ = c.unlink(p);
            } else |_| {}
            s.stats.bytes_on_disk -|= victim.bytes;
            s.stats.evictions += 1;
            s.gpa.free(victim.name);
        }
    }

    fn writerLoop(s: *DiskStore) void {
        while (true) {
            _ = c.pthread_mutex_lock(&s.mu);
            while (s.queue.items.len == 0 and !s.stop) {
                _ = c.pthread_cond_wait(&s.cv, &s.mu);
            }
            if (s.queue.items.len == 0 and s.stop) {
                _ = c.pthread_mutex_unlock(&s.mu);
                return;
            }
            const job = s.queue.orderedRemove(0);
            s.inflight += 1;
            _ = c.pthread_mutex_unlock(&s.mu);

            defer s.gpa.free(job.payload);
            var name_buf: [128]u8 = undefined;
            var path_buf: [1400]u8 = undefined;
            const total_bytes: u64 = payload_offset + job.payload.len;
            var ok = false;
            if (job.key.fileName(&name_buf)) |name| {
                if (std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}", .{ s.dir, name }, 0)) |path_z| {
                    _ = c.pthread_mutex_lock(&s.mu);
                    s.enforceCapLocked(total_bytes);
                    _ = c.pthread_mutex_unlock(&s.mu);
                    if (writeFile(path_z, job.key, job.token_count, job.flags, job.payload)) |_| {
                        ok = true;
                        _ = c.pthread_mutex_lock(&s.mu);
                        s.tick += 1;
                        var found = false;
                        for (s.index.items) |*e| if (std.mem.eql(u8, e.name, name)) {
                            s.stats.bytes_on_disk -|= e.bytes;
                            e.bytes = total_bytes;
                            e.tick = s.tick;
                            s.stats.bytes_on_disk += total_bytes;
                            found = true;
                            break;
                        };
                        if (!found) {
                            if (s.gpa.dupe(u8, name)) |dup| {
                                s.index.append(s.gpa, .{ .tag = job.key.tag64(), .name = dup, .bytes = total_bytes, .tick = s.tick }) catch s.gpa.free(dup);
                                s.stats.bytes_on_disk += total_bytes;
                            } else |_| {}
                        }
                        s.stats.writes_done += 1;
                        _ = c.pthread_mutex_unlock(&s.mu);
                    } else |_| {}
                } else |_| {}
            } else |_| {}

            _ = c.pthread_mutex_lock(&s.mu);
            if (!ok) s.stats.writes_failed += 1;
            s.inflight -= 1;
            if (s.queue.items.len == 0 and s.inflight == 0) _ = c.pthread_cond_broadcast(&s.idle_cv);
            _ = c.pthread_mutex_unlock(&s.mu);
        }
    }
};

test "sioq-kv: 0-byte exact roundtrip, 0600 mode, stale-ABI rejection, LRU cap, and ARC scan resistance" {
    const gpa = std.testing.allocator;
    var dir_buf: [160]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-sioq-kv-test-{d}", .{c.getpid()});
    const dir_z = try std.fmt.bufPrintSentinel(&dir_buf, "/tmp/tf-sioq-kv-test-{d}", .{c.getpid()}, 0);
    _ = c.mkdir(dir_z, 0o700);
    defer {
        // clean up test files
        if (c.opendir(dir_z)) |d| {
            defer _ = c.closedir(d);
            while (c.readdir(d)) |ent| {
                const np: [*:0]const u8 = @ptrCast(&ent.name);
                const n = std.mem.span(np);
                if (std.mem.eql(u8, n, ".") or std.mem.eql(u8, n, "..")) continue;
                var pb: [512]u8 = undefined;
                if (std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ dir, n }, 0)) |p| _ = c.unlink(p) else |_| {}
            }
        }
        _ = c.rmdir(dir_z);
    }

    const toks = [_]u32{ 10, 20, 30, 40, 50 };
    var wsha: [32]u8 = @splat(0x42);
    const k1: Key = .{
        .weights_sha256 = wsha,
        .kv_profile_crc32c = 0x1234_5678,
        .engine_kv_abi_hash = 0xDEAD_BEEF_CAFE_0008,
        .tokenizer_template_hash = 0xABCD_1234_5678_9999,
        .prefix_xxh3_128 = prefixHash128(&toks),
    };
    const payload = try gpa.alloc(u8, 65536);
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);

    const store = try DiskStore.init(gpa, dir, 150_000, true);
    defer store.deinit();

    try store.writeAsync(k1, 5, Flag.has_taps, payload);
    store.flush();
    try std.testing.expectEqual(@as(u64, 1), store.stats.writes_done);

    // Verify 0600 permissions on disk
    var nb: [128]u8 = undefined;
    const fname = try k1.fileName(&nb);
    var pb: [512]u8 = undefined;
    const fpath = try std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ dir, fname }, 0);
    var st: std.posix.Stat = undefined;
    try std.testing.expectEqual(@as(c_int, 0), c.stat(fpath, &st));
    try std.testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.mode & 0o777)));

    // 0-byte exact parity read
    const got = (try store.read(gpa, k1, 5)).?;
    defer gpa.free(got.payload);
    try std.testing.expectEqualSlices(u8, payload, got.payload);

    // Stale engine_kv_abi_hash rejected cleanly!
    var stale_abi = k1;
    stale_abi.engine_kv_abi_hash ^= 1;
    try std.testing.expectError(error.StaleSioqKvAbi, readFile(gpa, fpath, stale_abi, 5, true));

    // Stale weights_sha256 rejected cleanly!
    var stale_w = k1;
    wsha[0] ^= 0xFF;
    stale_w.weights_sha256 = wsha;
    try std.testing.expectError(error.StaleSioqKvAbi, readFile(gpa, fpath, stale_w, 5, true));

    // LRU cap eviction: 3 writes of 65 KiB into 150 KiB cap must evict oldest
    var k2 = k1;
    k2.prefix_xxh3_128 = prefixHash128(&.{ 1, 2, 3 });
    var k3 = k1;
    k3.prefix_xxh3_128 = prefixHash128(&.{ 4, 5, 6 });
    try store.writeAsync(k2, 3, 0, payload);
    try store.writeAsync(k3, 3, 0, payload);
    store.flush();
    try std.testing.expect(store.stats.evictions >= 1);
    try std.testing.expect(store.stats.bytes_on_disk <= 150_000);

    // ARC scan resistance: hot entry promoted to T2 survives one-shot T1 scan
    var arc = ArcPolicy.init(gpa, 300);
    defer arc.deinit();
    arc.recordInsert(1, 100);
    arc.onHit(1); // promoted to T2 (hot system prefix)
    arc.recordInsert(2, 100); // T1
    arc.recordInsert(3, 100); // T1
    const prep = arc.prepareInsert(4);
    const victim = arc.pickVictim(prep.in_b2).?;
    try std.testing.expectEqual(@as(u64, 2), victim); // T1 LRU evicted, hot T2 key 1 survives!

    // P9: writeAsyncOwned zero-copy ownership transfer & in-queue duplicate-key coalescing
    var k4 = k1;
    k4.prefix_xxh3_128 = prefixHash128(&.{ 7, 8, 9, 10 });
    const owned1 = try gpa.alloc(u8, 4096);
    @memset(owned1, 0xAA);
    const owned2 = try gpa.alloc(u8, 4096);
    @memset(owned2, 0xBB);
    store.writeAsyncOwned(k4, 4, 0, owned1);
    store.writeAsyncOwned(k4, 4, Flag.has_taps, owned2);
    store.flush();
    const got4 = (try store.read(gpa, k4, 4)).?;
    defer gpa.free(got4.payload);
    try std.testing.expectEqual(@as(u8, 0xBB), got4.payload[0]);
    try std.testing.expectEqual(Flag.has_taps, got4.header.flags);
}
