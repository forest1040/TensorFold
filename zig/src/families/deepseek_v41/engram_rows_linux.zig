//! Linux physical reader from @jayleaton's 08b, over shared row format and math.
const std = @import("std");
const quiet = @import("builtin").is_test;
const linux = std.os.linux;
const eh = @import("engram_host.zig");
const format = @import("engram_rows.zig");
pub const Header = format.Header;
const header_bytes = format.header_bytes;
const sector = format.sector;
const row_bytes = format.row_bytes;
const values = format.values;
const merge_gap = format.merge_gap;
const page = format.page;
const fillTable = format.fillTable;
const engram_io = @import("engram_io.zig");
const work = @import("engram_work.zig");
const Batch = engram_io.Batch;
const Table = engram_io.Table;
const Pool = engram_io.Pool;
const Aio = engram_io.Aio;
const map_prefetch = engram_io.map_prefetch;
pub const pollEnv = engram_io.pollEnv;
pub const aioEnv = engram_io.aioEnv;
pub const reapBatchEnv = engram_io.reapBatchEnv;
/// TF_DSV41_ENGRAM_DEDUP: 0 (default) | 1 (decode each unique row once and memcpy to duplicate outputs).
pub fn dedupEnv() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_ENGRAM_DEDUP", false);
}
pub const poolThreads = engram_io.poolThreads;
const nowNs = engram_io.nowNs;

/// Nonzero while Engram NVMe reads/waits are active; lets DynaMoE background pread yield cleanly.
pub var engram_io_busy: std.atomic.Value(u32) = .init(0);

pub const Stats = struct { hits: u64 = 0, waited: u64 = 0, misses: u64 = 0, issued: u64 = 0, reads: u64 = 0, bytes: u64 = 0, wait_ns: u64 = 0, reap_calls: u64 = 0, reap_max_ask: u32 = 0, decoded: u64 = 0 };

pub const Rows = struct {
    pub const max_spare_bufs = 2;
    const spare_min_bytes: usize = 1 << 20;
    const spare_granularity: usize = 16 << 20;

    gpa: std.mem.Allocator,
    tables: []Table,
    ring: ?linux.IoUring,
    /// no io_uring: the reader threads (null: serial reads on the engine thread)
    pool: ?*Pool = null,
    /// no io_uring, TF_DSV41_ENGRAM_AIO=1: native AIO (in place of the pool)
    aio: ?Aio = null,
    /// TF_DSV41_ENGRAM_REAP_BATCH=1: wait/drain reap up to 64 completions at a time (default off: 1)
    reap_batch: bool = false,
    /// TF_DSV41_ENGRAM_DEDUP=1: decode each unique row once and scatter copies to duplicate positions (default off)
    dedup: bool = false,
    batches: std.ArrayList(Batch) = .empty,
    lut: *[65536]u16,
    cap: u32,
    stats: Stats = .{},
    /// scratch reused by `rows` (sorted unique ids, packed (local_id, pos) for dedup scatter, their records)
    uniq: std.ArrayList(u64) = .empty,
    ord: std.ArrayList(u64) = .empty,
    rep: std.ArrayList(u32) = .empty,
    recs: std.ArrayList([*]const u8) = .empty,
    want: std.ArrayList(u32) = .empty,
    sort_tmp: std.ArrayList(u64) = .empty,
    pend: std.ArrayList(u32) = .empty,
    slot_out: std.ArrayList(u32) = .empty,
    /// Persistent decode/scatter/settle workers lazily started on first large batch.
    workers: ?*work.WorkerPool = null,
    workers_tried: bool = false,
    /// Reusable page-aligned O_DIRECT staging buffers enabled when TF_DSV41_PREFETCH_AHEAD=1 (0 when off).
    spares: [max_spare_bufs][]align(page) u8 = @splat(&.{}),
    spare_len: usize = 0,
    spare_cap: u8 = 0,
    last_io_ns: std.atomic.Value(u64) = .init(0),
    ka: ?*engram_io.Keepalive = null,

    /// Opens rank `rank` of `world`'s shard of every Engram layer in `layer_ids` under `dir`, `cap` records a layer.
    pub fn open(gpa: std.mem.Allocator, dir: []const u8, rank: u32, world: u32, layer_ids: []const u32, cap: u32) !*Rows {
        if (cap < 4096) return error.EngramCacheTooSmall;
        const r = try gpa.create(Rows);
        errdefer gpa.destroy(r);
        const owned = try format.storage(Table, gpa, layer_ids.len);
        const tables = owned.tables;
        errdefer gpa.free(tables);
        const lut = owned.lut;
        errdefer gpa.destroy(lut);
        r.* = .{ .gpa = gpa, .tables = tables, .ring = null, .lut = lut, .cap = cap };
        fillTable(r.lut);
        var made: usize = 0;
        errdefer {
            for (r.tables[0..made]) |*t| r.closeTable(t);
        }
        for (layer_ids, r.tables) |l, *t| {
            var nb: [4096]u8 = undefined;
            const p = try std.fmt.bufPrint(nb[0 .. nb.len - 1], "{s}/engram-l{d}-r{d}of{d}.bin", .{ dir, l, rank, world });
            nb[p.len] = 0;
            const path = nb[0..p.len :0];
            t.* = try openTable(gpa, path, cap);
            made += 1;
            if (t.h.layer != l) return error.BadEngramShard;
            if (!quiet) std.log.scoped(.dsv41).info("engram: layer {d} shard r{d}/{d} opened (cap={d}, O_DIRECT={})", .{ l, rank, world, cap, t.direct });
        }
        r.reap_batch = try reapBatchEnv();
        r.dedup = try dedupEnv();
        // TF_DSV41_ENGRAM_URING=0: the reader threads even where io_uring works (a container that allows it, A/B)
        const uring_off = !try @import("sys").environment.read(bool, "TF_DSV41_ENGRAM_URING", true);
        r.ring = (if (uring_off) error.PermissionDenied else initRing()) catch |e| blk: {
            if ((try aioEnv())) {
                if (Aio.init()) |a| {
                    r.aio = a;
                    std.log.scoped(.dsv41).info("engram: no io_uring ({t}); rows read by native AIO (TF_DSV41_ENGRAM_AIO, {d} in flight), waits {s}", .{ e, Aio.depth, if (a.poll) "polled (TF_DSV41_ENGRAM_POLL)" else "asleep in the kernel" });
                    break :blk null;
                } else |ae| if (!quiet) std.log.scoped(.dsv41).warn("engram: TF_DSV41_ENGRAM_AIO=1 but io_setup failed ({t}): the reader threads", .{ae});
            }
            const n = (try poolThreads());
            if (n > 0) {
                try r.startPool(n);
                std.log.scoped(.dsv41).info("engram: no io_uring ({t}); rows read by {d} threads (TF_DSV41_ENGRAM_QD)", .{ e, n });
            } else if (!quiet) std.log.scoped(.dsv41).warn("engram: no io_uring ({t}) and TF_DSV41_ENGRAM_QD=0; rows are read when a window needs them", .{e});
            break :blk null;
        };
        const ka_ms = engram_io.keepaliveMsEnv() catch 25;
        if (ka_ms > 0 and r.tables.len > 0 and r.tables[0].direct and r.tables[0].size >= page) {
            r.ka = engram_io.Keepalive.start(gpa, r.tables[0].fd, &r.last_io_ns, ka_ms) catch |e| blk: {
                if (!quiet) std.log.scoped(.dsv41).warn("engram: keepalive start failed ({t}); continuing without keepalive", .{e});
                break :blk null;
            };
            if (r.ka != null and !quiet) {
                std.log.scoped(.dsv41).info("engram: NVMe keepalive on (interval={d} ms, active-only, O_DIRECT)", .{ka_ms});
            }
        }
        return r;
    }

    pub fn reapCap(r: *const Rows) u32 {
        return if (r.reap_batch) 64 else 1;
    }

    pub fn noteReap(r: *Rows, at_least: u32) void {
        if (r.ring == null and r.aio == null) return;
        r.stats.reap_calls += 1;
        r.stats.reap_max_ask = @max(r.stats.reap_max_ask, at_least);
    }

    pub const startAio = engram_io.startAio;
    pub const startPool = engram_io.startPool;
    pub const stopPool = engram_io.stopPool;
    const worker = engram_io.worker;
    const openTable = engram_io.openTable;
    const closeTable = engram_io.closeTable;

    pub fn close(r: *Rows) void {
        r.closeChecked() catch {}; // Failed drains retain the Rows owner, tables, fd and every destination.
    }
    pub fn closeChecked(r: *Rows) !void {
        if (r.stats.hits + r.stats.misses + r.stats.waited > 0) {
            std.log.scoped(.dsv41).info("engram stats: hits={d} waited={d} misses={d} issued={d} reads={d} wait_ms={d:.2} reap_calls={d}", .{ r.stats.hits, r.stats.waited, r.stats.misses, r.stats.issued, r.stats.reads, @as(f64, @floatFromInt(r.stats.wait_ns)) / 1e6, r.stats.reap_calls });
        }
        if (r.ka) |ka| {
            ka.deinit(r.gpa);
            r.ka = null;
        }
        // every read in flight lands before its buffer goes
        for (r.batches.items, 0..) |*b, i| if (b.in_use) {
            try r.drain(@intCast(i));
            b.read = true;
        };
        r.settle(null);
        for (r.spares[0..r.spare_len]) |buf| r.gpa.free(buf);
        r.spare_len = 0;
        r.stopPool();
        if (r.ring) |*g| g.deinit();
        if (r.aio) |*a| a.deinit();
        for (r.tables) |*t| r.closeTable(t);
        r.gpa.free(r.tables);
        r.batches.deinit(r.gpa);
        r.uniq.deinit(r.gpa);
        r.ord.deinit(r.gpa);
        r.rep.deinit(r.gpa);
        r.recs.deinit(r.gpa);
        r.want.deinit(r.gpa);
        r.sort_tmp.deinit(r.gpa);
        r.pend.deinit(r.gpa);
        r.slot_out.deinit(r.gpa);
        if (r.workers) |wp| wp.deinit(r.gpa);
        r.gpa.destroy(r.lut);
        r.gpa.destroy(r);
    }

    /// engram_host's interface to these rows.
    pub fn source(r: *Rows) eh.Source {
        return .{ .ptr = r, .vtable = &.{ .issue = issueFn, .rows = rowsFn, .keepalive = keepaliveFn } };
    }

    fn keepaliveFn(p: *anyopaque, now_ns: u64) void {
        const r: *Rows = @ptrCast(@alignCast(p));
        if (r.ka) |ka| ka.touch(now_ns);
    }

    fn issueFn(p: *anyopaque, li: usize, idx: []const i64) anyerror!void {
        const r: *Rows = @ptrCast(@alignCast(p));
        return r.issue(li, idx);
    }

    fn rowsFn(p: *anyopaque, li: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        const r: *Rows = @ptrCast(@alignCast(p));
        return r.rows(li, idx, dim, out);
    }

    /// Sorted unique `idx` into r.uniq (checked against the shard's range).
    pub fn unique(r: anytype, t: *const Table, idx: []const i64) !void {
        r.uniq.clearRetainingCapacity();
        if (idx.len == 0) return;
        try r.uniq.ensureTotalCapacity(r.gpa, idx.len);
        const lo = t.h.lo;
        const hi = t.h.hi;
        var max_local: u64 = 0;
        for (idx) |i| {
            if (i < 0 or @as(u64, @intCast(i)) < lo or @as(u64, @intCast(i)) >= hi) return error.EngramRowOutsideShard;
            const local = @as(u64, @intCast(i)) - lo;
            if (local > max_local) max_local = local;
            r.uniq.appendAssumeCapacity(local);
        }
        var sorted = false;
        if (comptime @hasField(@TypeOf(r.*), "sort_tmp")) {
            if (idx.len >= work.radix_min and max_local <= std.math.maxInt(u32)) {
                if (r.sort_tmp.resize(r.gpa, idx.len)) |_| {
                    work.radixSortLow32(r.uniq.items, r.sort_tmp.items[0..idx.len], @intCast(max_local));
                    sorted = true;
                } else |_| {}
            }
        }
        if (!sorted) std.mem.sort(u64, r.uniq.items, {}, std.sort.asc(u64));
        var m: usize = 0;
        var prev: u64 = std.math.maxInt(u64);
        for (r.uniq.items) |local| if (m == 0 or prev != local) {
            prev = local;
            r.uniq.items[m] = lo + local;
            m += 1;
        };
        r.uniq.shrinkRetainingCapacity(m);
    }

    /// Packed ascending (local_id << 32 | pos) sort yielding `r.uniq` and first position `r.rep`; false if > u32.
    fn uniqueIndexed(r: anytype, t: *const Table, idx: []const i64) !bool {
        if (t.h.hi - t.h.lo > std.math.maxInt(u32) or idx.len > std.math.maxInt(u32)) {
            try r.unique(t, idx);
            return false;
        }
        r.uniq.clearRetainingCapacity();
        r.ord.clearRetainingCapacity();
        r.rep.clearRetainingCapacity();
        if (idx.len == 0) return true;
        try r.ord.ensureTotalCapacity(r.gpa, idx.len);
        const lo = t.h.lo;
        const hi = t.h.hi;
        var max_hi: u32 = 0;
        for (idx, 0..) |i, p| {
            if (i < 0 or @as(u64, @intCast(i)) < lo or @as(u64, @intCast(i)) >= hi) return error.EngramRowOutsideShard;
            const local: u32 = @intCast(@as(u64, @intCast(i)) - lo);
            if (local > max_hi) max_hi = local;
            r.ord.appendAssumeCapacity((@as(u64, local) << 32) | @as(u64, @intCast(p)));
        }
        var sorted = false;
        if (comptime @hasField(@TypeOf(r.*), "sort_tmp")) {
            if (idx.len >= work.radix_min) {
                if (r.sort_tmp.resize(r.gpa, idx.len)) |_| {
                    work.radixSortUpper32(r.ord.items, r.sort_tmp.items[0..idx.len], max_hi);
                    sorted = true;
                } else |_| {}
            }
        }
        if (!sorted) std.mem.sort(u64, r.ord.items, {}, std.sort.asc(u64));
        try r.uniq.ensureTotalCapacity(r.gpa, idx.len);
        try r.rep.ensureTotalCapacity(r.gpa, idx.len);
        for (r.ord.items) |entry| {
            const x = lo + (entry >> 32);
            if (r.uniq.items.len == 0 or r.uniq.items[r.uniq.items.len - 1] != x) {
                r.uniq.appendAssumeCapacity(x);
                r.rep.appendAssumeCapacity(@truncate(entry));
            }
        }
        return true;
    }

    /// Starts reading layer `li`'s rows `idx` that are neither cached nor in flight; returns at once.
    pub fn issue(r: *Rows, li: usize, idx: []const i64) !void {
        const t = &r.tables[li];
        try r.unique(t, idx);
        try r.reapReady();
        try engram_io.recover(r);
        r.settle(null);
        var m: usize = 0;
        for (r.uniq.items) |x| if (!t.map.contains(x)) {
            r.uniq.items[m] = x;
            m += 1;
        };
        if (m == 0) return;
        r.stats.issued += m;
        _ = engram_io_busy.fetchAdd(1, .acquire);
        defer _ = engram_io_busy.fetchSub(1, .release);
        _ = try r.start(@intCast(li), r.uniq.items[0..m], false);
    }
    const start = engram_io.start;

    pub fn acquireBuf(r: *Rows, need: usize) ![]align(page) u8 {
        const limit = @min(@as(usize, r.spare_cap), max_spare_bufs);
        if (limit == 0 or need < spare_min_bytes) return r.gpa.alignedAlloc(u8, .fromByteUnits(page), need);
        var best: ?usize = null;
        for (r.spares[0..r.spare_len], 0..) |buf, i| {
            if (buf.len >= need and (best == null or buf.len < r.spares[best.?].len)) best = i;
        }
        if (best) |i| {
            const buf = r.spares[i];
            r.spare_len -= 1;
            r.spares[i] = r.spares[r.spare_len];
            r.spares[r.spare_len] = &.{};
            return buf;
        }
        if (r.spare_len >= limit) {
            const si = r.smallestSpare();
            r.gpa.free(r.spares[si]);
            r.spare_len -= 1;
            r.spares[si] = r.spares[r.spare_len];
            r.spares[r.spare_len] = &.{};
        }
        const cap_bytes = if (need <= std.math.maxInt(usize) - (spare_granularity - 1))
            std.mem.alignForward(usize, need, spare_granularity)
        else
            need;
        return r.gpa.alignedAlloc(u8, .fromByteUnits(page), cap_bytes);
    }

    pub fn releaseBuf(r: *Rows, buf: []align(page) u8, failed: bool) void {
        if (buf.len == 0) return;
        const limit = @min(@as(usize, r.spare_cap), max_spare_bufs);
        if (failed or limit == 0 or buf.len < spare_min_bytes) {
            r.gpa.free(buf);
            return;
        }
        if (r.spare_len < limit) {
            r.spares[r.spare_len] = buf;
            r.spare_len += 1;
            return;
        }
        const si = r.smallestSpare();
        if (buf.len > r.spares[si].len) {
            r.gpa.free(r.spares[si]);
            r.spares[si] = buf;
            return;
        }
        r.gpa.free(buf);
    }

    fn smallestSpare(r: *const Rows) usize {
        var si: usize = 0;
        for (1..r.spare_len) |i| if (r.spares[i].len < r.spares[si].len) {
            si = i;
        };
        return si;
    }

    pub fn submitBatch(r: *Rows, bi: u32) !void {
        const bp = &r.batches.items[bi];
        const t = &r.tables[bp.table];
        if (r.ring) |*g| {
            for (bp.ext, 0..) |e, k| {
                const ud = @as(u64, bi) << 32 | k;
                while (true) {
                    _ = g.read(ud, t.fd, .{ .buffer = bp.buf[e.at..][0..@intCast(e.len)] }, e.off) catch {
                        try r.flushRing(g, true);
                        continue;
                    };
                    break;
                }
                bp.left += 1;
            }
            while (g.sq_ready() > 0) try r.flushRing(g, false);
        } else if (r.aio != null) {
            try r.aioSubmit(bi, t);
        } else {
            for (bp.ext) |e| try r.readExtent(t, bp.buf[e.at..][0..@intCast(e.len)], e.off);
        }
    }

    fn flushRing(r: *Rows, g: *linux.IoUring, reap_ready: bool) !void {
        while (g.sq_ready() > 0) {
            const submitted = g.submit() catch |err| switch (err) {
                error.SignalInterrupt => continue,
                error.SystemResources, error.CompletionQueueOvercommitted => {
                    const before = r.inFlightRing();
                    try r.drainReady(g);
                    if (r.inFlightRing() < before) continue;
                    if (r.inFlightRing() > g.sq_ready()) try r.reap(1) else return err;
                    continue;
                },
                else => return err,
            };
            if (reap_ready) try r.drainReady(g);
            if (submitted > 0 or g.sq_ready() == 0) return;
            if (r.inFlightRing() > g.sq_ready()) try r.reap(1) else return error.EngramReadFailed;
        }
        if (reap_ready) try r.drainReady(g);
    }

    fn drainReady(r: *Rows, g: *linux.IoUring) !void {
        while (g.cq_ready() > 0 or g.cq_ring_needs_flush()) {
            const before = r.inFlightRing();
            try r.reap(0);
            if (r.inFlightRing() == before) break;
        }
    }

    fn inFlightRing(r: *const Rows) u32 {
        var total: u32 = 0;
        for (r.batches.items) |b| if (b.in_use) {
            total +|= b.left;
        };
        return total;
    }
    pub const slotFor = engram_io.slotFor;
    pub const queue = engram_io.queue;
    pub const readExtent = engram_io.readExtent;
    pub const aioSubmit = engram_io.aioSubmit;
    pub const aioReap = engram_io.aioReap;
    pub const reapReady = engram_io.reapReady;
    pub const reap = engram_io.reap;
    const wait = engram_io.wait;
    pub const drain = engram_io.drain;

    /// Finished batches into the caches (bulk read through); `li`: the table whose `rows` call settles (null: none).
    pub fn settle(r: anytype, li: ?usize) void {
        // the pool's workers write `left` / `failed`: settled under its lock (the batches' list stays put)
        if (r.pool) |p| p.lock();
        defer if (r.pool) |p| p.unlock();
        for (r.batches.items) |*b| {
            if (!b.in_use or b.left > 0) continue;
            const t = &r.tables[b.table];
            // Cap bulk read-through admission so larger decode LRU caches (e.g. 512K) are not flushed by prefill batches.
            const bulk_limit = @min(r.cap / 4, 16384);
            const keep = !b.failed and b.rows.len <= bulk_limit;
            // a settle on another table never drops it: segments read layer 1 then 14, so the next 14 batch sees both
            if (!keep and !b.failed and !b.read and (b.unread < 1 or li != b.table)) {
                if (li == b.table) b.unread += 1;
                continue;
            }
            if (!keep) {
                for (b.rows, 0..) |x, k| {
                    if (k + map_prefetch < b.rows.len) t.map.prefetchWrite(b.rows[k + map_prefetch]);
                    t.drop(x);
                }
            } else work.settleBatchKeep(r, poolFor(r, b.rows.len), t, b);
            r.gpa.free(b.rows);
            r.gpa.free(b.ext);
            if (@hasDecl(@TypeOf(r.*), "releaseBuf")) r.releaseBuf(b.buf, b.failed) else r.gpa.free(b.buf);
            b.in_use = false;
        }
    }

    /// Layer `li`'s rows `idx` (global row ids this rank owns, any order, duplicates allowed) as bf16 [idx.len, dim].
    pub fn rows(r: anytype, li: usize, idx: []const i64, dim: usize, out: []u16) !void {
        if (dim > values or dim % 32 != 0 or out.len != idx.len * dim) return error.BadEngramRows;
        const t = &r.tables[li];
        const has_dedup = comptime @hasField(@TypeOf(r.*), "dedup");
        const indexed = if (has_dedup) (if (r.dedup) try r.uniqueIndexed(t, idx) else blk: {
            try r.unique(t, idx);
            break :blk false;
        }) else blk: {
            try r.unique(t, idx);
            break :blk false;
        };
        if (@hasDecl(@TypeOf(r.*), "reapReady")) try r.reapReady();
        try engram_io.recover(r);
        if (@hasDecl(@TypeOf(r.*), "reapReady")) r.settle(null);
        const u = r.uniq.items;
        try r.recs.resize(r.gpa, u.len);
        r.want.clearRetainingCapacity();
        errdefer for (r.want.items) |bi| {
            r.batches.items[bi].taken = 0;
        };
        const has_pend = comptime @hasField(@TypeOf(r.*), "pend");
        var pend_local: []u32 = &.{};
        defer if (!has_pend and pend_local.len > 0) r.gpa.free(pend_local);
        const pend: []u32 = if (has_pend) blk: {
            try r.pend.resize(r.gpa, u.len);
            break :blk r.pend.items;
        } else blk: {
            pend_local = try r.gpa.alloc(u32, u.len);
            break :blk pend_local;
        };
        const ready_tag: u32 = work.none;
        const miss_tag: u32 = work.none - 1;
        // cached records now; in-flight ones after their batches; the rest read as one batch
        var miss: std.ArrayList(u64) = .empty;
        defer miss.deinit(r.gpa);
        for (u, 0..) |x, k| {
            if (k + map_prefetch < u.len) t.map.prefetchRead(u[k + map_prefetch]);
            if (t.map.get(x)) |e| switch (e) {
                .ready => |s| {
                    r.recs.items[k] = t.recs[s * row_bytes ..].ptr;
                    t.unlink(s);
                    t.front(s);
                    r.stats.hits += 1;
                    pend[k] = ready_tag;
                },
                .pending => |bi| {
                    r.batches.items[bi].taken += 1;
                    const wi = std.mem.indexOfScalar(u32, r.want.items, bi) orelse blk: {
                        try r.want.append(r.gpa, bi);
                        break :blk r.want.items.len - 1;
                    };
                    pend[k] = @intCast(wi);
                    r.stats.waited += 1;
                },
            } else {
                try miss.append(r.gpa, x);
                pend[k] = miss_tag;
            }
        }
        const has_io = (miss.items.len > 0 or r.want.items.len > 0);
        if (has_io) _ = engram_io_busy.fetchAdd(1, .acquire);
        defer if (has_io) {
            _ = engram_io_busy.fetchSub(1, .release);
        };
        var miss_wi: ?usize = null;
        if (miss.items.len > 0) {
            r.stats.misses += miss.items.len;
            const bi = try r.start(@intCast(li), miss.items, true);
            r.batches.items[bi].read = true;
            miss_wi = r.want.items.len;
            try r.want.append(r.gpa, bi);
        }
        const can_fuse = comptime has_dedup and @hasField(@TypeOf(r.*), "slot_out") and @hasField(@TypeOf(r.*), "workers");
        var fused_wi: ?usize = null;
        const t0 = nowNs();
        for (r.want.items, 0..) |bi, wi| {
            try r.wait(bi);
            const b = &r.batches.items[bi];
            const matched: usize = if (miss_wi != null and wi == miss_wi.?) miss.items.len else b.taken;
            if (2 * @as(usize, b.taken) >= b.rows.len) b.read = true;
            b.taken = 0;
            if (can_fuse) {
                if (fused_wi == null and indexed and dim > 0 and !b.failed and b.rows.len > 0 and b.rows.len <= r.cap / 4 and matched == b.rows.len and b.rows.len <= t.ids.len - t.used) fused_wi = wi;
            }
        }
        r.stats.wait_ns += nowNs() - t0;
        var cur_stack: [64][2]usize = undefined;
        var cur_heap: [][2]usize = &.{};
        defer if (cur_heap.len > 0) r.gpa.free(cur_heap);
        const curs: [][2]usize = if (r.want.items.len <= cur_stack.len) cur_stack[0..r.want.items.len] else blk: {
            cur_heap = try r.gpa.alloc([2]usize, r.want.items.len);
            break :blk cur_heap;
        };
        @memset(curs, .{ 0, 0 });
        const fused_s0: u32 = t.used;
        var slots_out: []u32 = &.{};
        if (can_fuse) {
            if (fused_wi != null) {
                if (r.slot_out.resize(r.gpa, u.len)) |_| {
                    slots_out = r.slot_out.items;
                } else |_| {
                    fused_wi = null;
                }
            }
        }
        if (r.want.items.len > 0) work.resolvePending(u, pend, r.want.items, r.batches.items, t.h.lo, miss_wi, fused_wi, fused_s0, curs, r.recs.items, slots_out);
        if (has_dedup) if (indexed) {
            if (u.len > 0) {
                const wp = poolFor(r, u.len);
                var fused = false;
                if (can_fuse) if (fused_wi) |fwi| {
                    const fb = &r.batches.items[r.want.items[fwi]];
                    work.linkContig(t, fb.rows, fused_s0);
                    work.decodeDedupFused(wp, r.lut, u, r.recs.items, r.rep.items, slots_out, t.recs, &t.map, dim, out);
                    if (r.pool) |p| p.lock();
                    r.gpa.free(fb.rows);
                    r.gpa.free(fb.ext);
                    r.releaseBuf(fb.buf, false);
                    fb.in_use = false;
                    if (r.pool) |p| p.unlock();
                    fused = true;
                };
                if (!fused) work.decodeDedup(wp, r.lut, r.recs.items, r.rep.items, dim, out);
                r.stats.decoded += u.len;
                if (u.len < idx.len) work.scatterDuplicates(poolFor(r, r.ord.items.len), r.ord.items, dim, out);
            }
            r.settle(li);
            return;
        };
        work.decodePlain(poolFor(r, idx.len), r.lut, idx, u, r.recs.items, dim, out);
        r.stats.decoded += idx.len;
        r.settle(li);
    }
};

fn initRing() !linux.IoUring {
    var last_err: anyerror = error.PermissionDenied;
    for ([_]u13{ 4096, 1024, 256 }) |qd| {
        return linux.IoUring.init(qd, 0) catch |e| {
            last_err = e;
            continue;
        };
    }
    return last_err;
}

fn poolFor(r: anytype, len: usize) ?*work.WorkerPool {
    if (comptime !@hasField(@TypeOf(r.*), "workers")) return null;
    if (len < 2 * decode_share) return null;
    return work.WorkerPool.ensure(&r.workers, &r.workers_tried, r.gpa);
}

pub const decode_share = work.decode_share;
pub const decode_threads = work.decode_threads;
pub const spawnDecode = work.spawnDecode;
pub const runDecode = work.runDecode;
pub const decodeAllDedup = work.decodeAllDedup;
pub const decodeAll = work.decodeAll;
