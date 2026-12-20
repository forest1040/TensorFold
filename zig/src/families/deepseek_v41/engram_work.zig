//! Linux Engram host workers: persistent pool, SIMD E4M3FN->BF16 decode, LSD radix sort, scatter, and settle copy.
const std = @import("std");
const format = @import("engram_rows.zig");
const engram_io = @import("engram_io.zig");
const RecordMap = engram_io.RecordMap;
const Extent = engram_io.Extent;
const header_bytes = format.header_bytes;
const row_bytes = format.row_bytes;
const values = format.values;
const map_prefetch = engram_io.map_prefetch;

pub const decode_share = 1024;
pub const decode_threads = 8;
pub const radix_min = 512;
pub const none: u32 = std.math.maxInt(u32);

pub const WorkFn = *const fn (*const anyopaque, usize, usize) void;

/// Persistent bounded worker pool lazily created on first large Linux Engram batch; falls back inline on failure.
pub const WorkerPool = struct {
    const max_workers = decode_threads - 1;

    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cv_go: std.c.pthread_cond_t = .{},
    cv_done: std.c.pthread_cond_t = .{},
    threads: [max_workers]std.Thread = undefined,
    n_workers: usize = 0,
    gen: u64 = 0,
    pending: usize = 0,
    stop: bool = false,
    func: WorkFn = undefined,
    ctx: *const anyopaque = undefined,
    total_len: usize = 0,
    active_n: usize = 0,

    pub fn ensure(slot: *?*WorkerPool, tried: *bool, gpa: std.mem.Allocator) ?*WorkerPool {
        if (slot.*) |p| return p;
        if (tried.*) return null;
        tried.* = true;
        const p = gpa.create(WorkerPool) catch return null;
        p.* = .{};
        for (0..max_workers) |i| {
            p.threads[i] = std.Thread.spawn(.{ .stack_size = 1 << 20 }, worker, .{ p, i + 1 }) catch break;
            p.n_workers += 1;
        }
        slot.* = p;
        return p;
    }

    pub fn deinit(p: *WorkerPool, gpa: std.mem.Allocator) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.stop = true;
        _ = std.c.pthread_cond_broadcast(&p.cv_go);
        _ = std.c.pthread_mutex_unlock(&p.mu);
        for (p.threads[0..p.n_workers]) |t| t.join();
        gpa.destroy(p);
    }

    fn worker(p: *WorkerPool, tid: usize) void {
        if (comptime @import("builtin").os.tag == .linux) @import("sys").cpu_affinity.restoreWorker();
        var seen: u64 = 0;
        while (true) {
            _ = std.c.pthread_mutex_lock(&p.mu);
            while (p.gen == seen and !p.stop) _ = std.c.pthread_cond_wait(&p.cv_go, &p.mu);
            if (p.stop) {
                _ = std.c.pthread_mutex_unlock(&p.mu);
                return;
            }
            seen = p.gen;
            const active = tid < p.active_n;
            const f = p.func;
            const c = p.ctx;
            const len = p.total_len;
            const an = p.active_n;
            _ = std.c.pthread_mutex_unlock(&p.mu);
            if (active) {
                const per = (len + an - 1) / an;
                const p0 = @min(len, tid * per);
                const p1 = @min(len, (tid + 1) * per);
                if (p0 < p1) f(c, p0, p1);
                _ = std.c.pthread_mutex_lock(&p.mu);
                p.pending -= 1;
                const last = p.pending == 0;
                _ = std.c.pthread_mutex_unlock(&p.mu);
                if (last) _ = std.c.pthread_cond_signal(&p.cv_done);
            }
        }
    }

    pub fn run(self: ?*WorkerPool, len: usize, min_share: usize, f: WorkFn, ctx: *const anyopaque) void {
        if (len == 0) return;
        const want = @min(decode_threads, len / min_share);
        if (want < 2) return f(ctx, 0, len);
        const p = self orelse return f(ctx, 0, len);
        const an = @min(want, p.n_workers + 1);
        if (an < 2) return f(ctx, 0, len);
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.func = f;
        p.ctx = ctx;
        p.total_len = len;
        p.active_n = an;
        p.pending = an - 1;
        p.gen += 1;
        _ = std.c.pthread_cond_broadcast(&p.cv_go);
        _ = std.c.pthread_mutex_unlock(&p.mu);
        const per = (len + an - 1) / an;
        f(ctx, 0, @min(len, per));
        _ = std.c.pthread_mutex_lock(&p.mu);
        while (p.pending > 0) _ = std.c.pthread_cond_wait(&p.cv_done, &p.mu);
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }
};

fn radixSort32(src: []u64, tmp: []u64, max_key: u32, comptime base_shift: u6) void {
    const n = src.len;
    if (n < 2) return;
    var a = src;
    var b = tmp[0..n];
    inline for (.{ .{ 0, 11 }, .{ 11, 11 }, .{ 22, 10 } }) |spec| {
        const key_shift: u5 = spec[0];
        const bits = spec[1];
        if (key_shift == 0 or (max_key >> key_shift) != 0) {
            const shift: u6 = base_shift + key_shift;
            const buckets = 1 << bits;
            const mask: u64 = buckets - 1;
            var cnt: [buckets]u32 = @splat(0);
            for (a) |v| cnt[@intCast((v >> shift) & mask)] += 1;
            var sum: u32 = 0;
            for (&cnt) |*c| {
                const x = c.*;
                c.* = sum;
                sum += x;
            }
            for (a) |v| {
                const d: usize = @intCast((v >> shift) & mask);
                b[cnt[d]] = v;
                cnt[d] += 1;
            }
            std.mem.swap([]u64, &a, &b);
        }
    }
    if (a.ptr != src.ptr) @memcpy(src, a);
}

/// Stable ascending LSD radix sort on the lower 32 bits of `src` (caller guarantees upper 32 bits are 0).
pub fn radixSortLow32(src: []u64, tmp: []u64, max_key: u32) void {
    radixSort32(src, tmp, max_key, 0);
}

/// Stable ascending LSD radix sort on the upper 32 bits of `src` (preserves ascending lower-32-bit ties).
pub fn radixSortUpper32(src: []u64, tmp: []u64, max_hi: u32) void {
    radixSort32(src, tmp, max_hi, 32);
}

/// Galloping search for `target` known to reside in sorted ascending `sorted[start..]`.
pub inline fn gallopU64(sorted: []const u64, start: usize, target: u64) usize {
    if (sorted[start] == target) return start;
    var lo = start + 1;
    var step: usize = 1;
    while (step < sorted.len - lo and sorted[lo + step] < target) {
        lo += step + 1;
        step <<= 1;
    }
    var hi = lo + @min(step + 1, sorted.len - lo);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (sorted[mid] < target) lo = mid + 1 else hi = mid;
    }
    return lo;
}

/// Galloping search for the unique extent covering sorted `row_idx` starting at `start`.
pub inline fn gallopExt(ext: []const Extent, start: usize, row_idx: usize) usize {
    const n = ext.len;
    if (start + 1 >= n or ext[start + 1].first > row_idx) return start;
    if (start + 2 >= n or ext[start + 2].first > row_idx) return start + 1;
    var lo = start + 2;
    var step: usize = 2;
    while (step < n - lo and ext[lo + step].first <= row_idx) {
        lo += step;
        step <<= 1;
    }
    var hi = lo + @min(step, n - lo);
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        if (ext[mid].first <= row_idx) lo = mid else hi = mid;
    }
    return lo;
}

const V16u16 = @Vector(16, u16);
const V16u4 = @Vector(16, u4);

inline fn decodeHalf16(raw: *const [16]u8, s: u8) V16u16 {
    const b8: @Vector(16, u8) = raw.*;
    const b: V16u16 = b8;
    const sign = (b & @as(V16u16, @splat(0x80))) << @as(V16u4, @splat(8));
    const mag = b & @as(V16u16, @splat(0x7f));
    const bias_shift: u16 = @as(u16, s - 7) << 7;
    const normal = sign | ((mag << @as(V16u4, @splat(4))) +% @as(V16u16, @splat(bias_shift)));
    const lz: V16u16 = @clz(mag);
    const sh: V16u4 = @intCast(lz -| @as(V16u16, @splat(8)));
    const mant = (mag << sh) & @as(V16u16, @splat(0x70));
    const sub_exp = (@as(V16u16, @splat(@as(u16, s) +% 6)) -% lz) << @as(V16u4, @splat(7));
    var r = @select(u16, mag < @as(V16u16, @splat(8)), sign | sub_exp | mant, normal);
    r = @select(u16, mag == @as(V16u16, @splat(0)), sign, r);
    return @select(u16, mag == @as(V16u16, @splat(0x7f)), @as(V16u16, @splat(0xFFFF)), r);
}

/// Bit-exact E4M3FN + UE8M0 -> BF16 decode matching `lut[scale << 8 | code]` for all 65,536 pairs (`len % 32 == 0`).
pub inline fn decodeRecord(lut: *const [65536]u16, rec: [*]const u8, out_row: []u16) void {
    const groups = out_row.len / 32;
    for (0..groups) |g| {
        const s = rec[values + g];
        const base = g * 32;
        if (s >= 10 and s <= 246) {
            out_row[base..][0..16].* = decodeHalf16(rec[base..][0..16], s);
            out_row[base + 16 ..][0..16].* = decodeHalf16(rec[base + 16 ..][0..16], s);
        } else {
            const rl = lut[@as(usize, s) << 8 ..][0..256];
            for (0..32) |j| out_row[base + j] = rl[rec[base + j]];
        }
    }
}

pub fn decodeDedup(pool: ?*WorkerPool, lut: *const [65536]u16, recs: []const [*]const u8, rep: []const u32, dim: usize, out: []u16) void {
    if (dim == 0 or recs.len == 0) return;
    const Ctx = struct {
        lut: *const [65536]u16,
        recs: []const [*]const u8,
        rep: []const u32,
        dim: usize,
        out: []u16,
        fn run(ptr: *const anyopaque, p0: usize, p1: usize) void {
            const c: *const @This() = @ptrCast(@alignCast(ptr));
            for (c.recs[p0..p1], c.rep[p0..p1]) |rec, rp| {
                decodeRecord(c.lut, rec, c.out[@as(usize, rp) * c.dim ..][0..c.dim]);
            }
        }
    };
    const ctx: Ctx = .{ .lut = lut, .recs = recs, .rep = rep, .dim = dim, .out = out };
    WorkerPool.run(pool, recs.len, decode_share, Ctx.run, &ctx);
}

/// Fused dedup decode + cache record copy + in-place `RecordMap` `.ready` update in a single pass over `recs`.
pub fn decodeDedupFused(
    pool: ?*WorkerPool,
    lut: *const [65536]u16,
    u: []const u64,
    recs: []const [*]const u8,
    rep: []const u32,
    slots: []const u32,
    t_recs: []u8,
    map: *RecordMap,
    dim: usize,
    out: []u16,
) void {
    const Ctx = struct {
        lut: *const [65536]u16,
        u: []const u64,
        recs: []const [*]const u8,
        rep: []const u32,
        slots: []const u32,
        t_recs: []u8,
        map: *RecordMap,
        dim: usize,
        out: []u16,
        fn run(ptr: *const anyopaque, p0: usize, p1: usize) void {
            const c: *const @This() = @ptrCast(@alignCast(ptr));
            for (p0..p1) |k| {
                if (k + 4 < p1) @prefetch(c.recs[k + 4], .{ .rw = .read, .locality = 1, .cache = .data });
                if (k + map_prefetch < p1 and c.slots[k + map_prefetch] != none) c.map.prefetchWrite(c.u[k + map_prefetch]);
                const rec = c.recs[k];
                decodeRecord(c.lut, rec, c.out[@as(usize, c.rep[k]) * c.dim ..][0..c.dim]);
                const dst_s = c.slots[k];
                if (dst_s != none) {
                    @memcpy(c.t_recs[@as(usize, dst_s) * row_bytes ..][0..row_bytes], rec[0..row_bytes]);
                    c.map.setExisting(c.u[k], .{ .ready = dst_s });
                }
            }
        }
    };
    const ctx: Ctx = .{ .lut = lut, .u = u, .recs = recs, .rep = rep, .slots = slots, .t_recs = t_recs, .map = map, .dim = dim, .out = out };
    WorkerPool.run(pool, u.len, decode_share, Ctx.run, &ctx);
}

fn orderU64(a: u64, b: u64) std.math.Order {
    return std.math.order(a, b);
}

pub fn decodePlain(pool: ?*WorkerPool, lut: *const [65536]u16, idx: []const i64, u: []const u64, recs: []const [*]const u8, dim: usize, out: []u16) void {
    if (dim == 0 or idx.len == 0) return;
    const Ctx = struct {
        lut: *const [65536]u16,
        idx: []const i64,
        u: []const u64,
        recs: []const [*]const u8,
        dim: usize,
        out: []u16,
        fn run(ptr: *const anyopaque, p0: usize, p1: usize) void {
            const c: *const @This() = @ptrCast(@alignCast(ptr));
            for (c.idx[p0..p1], p0..) |i, p| {
                const rec = c.recs[std.sort.binarySearch(u64, c.u, @as(u64, @intCast(i)), orderU64).?];
                decodeRecord(c.lut, rec, c.out[p * c.dim ..][0..c.dim]);
            }
        }
    };
    const ctx: Ctx = .{ .lut = lut, .idx = idx, .u = u, .recs = recs, .dim = dim, .out = out };
    WorkerPool.run(pool, idx.len, decode_share, Ctx.run, &ctx);
}

/// Scatters decoded representative rows to duplicate positions across disjoint output rows in parallel.
pub fn scatterDuplicates(pool: ?*WorkerPool, ord: []const u64, dim: usize, out: []u16) void {
    if (dim == 0 or ord.len < 2) return;
    const Ctx = struct {
        ord: []const u64,
        dim: usize,
        out: []u16,
        fn run(ptr: *const anyopaque, p0: usize, p1: usize) void {
            const c: *const @This() = @ptrCast(@alignCast(ptr));
            var cur = c.ord[p0] >> 32;
            var rep_pos: u32 = @truncate(c.ord[p0]);
            var start = p0 + 1;
            if (p0 > 0 and (c.ord[p0 - 1] >> 32) == cur) {
                var lo: usize = 0;
                var hi: usize = p0;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if ((c.ord[mid] >> 32) < cur) lo = mid + 1 else hi = mid;
                }
                rep_pos = @truncate(c.ord[lo]);
                start = p0;
            }
            for (c.ord[start..p1]) |entry| {
                const key = entry >> 32;
                const pos: u32 = @truncate(entry);
                if (key == cur) {
                    @memcpy(c.out[@as(usize, pos) * c.dim ..][0..c.dim], c.out[@as(usize, rep_pos) * c.dim ..][0..c.dim]);
                } else {
                    cur = key;
                    rep_pos = pos;
                }
            }
        }
    };
    const ctx: Ctx = .{ .ord = ord, .dim = dim, .out = out };
    WorkerPool.run(pool, ord.len, decode_share, Ctx.run, &ctx);
}

/// Copies a non-evicting batch into contiguous `t_recs[s0..]` and flips existing `map` entries to `.ready`.
pub fn settleCopyContig(pool: ?*WorkerPool, rows: []const u64, ext: []const Extent, buf: [*]const u8, lo: u64, t_recs: []u8, s0: u32, map: *RecordMap) void {
    const Ctx = struct {
        rows: []const u64,
        ext: []const Extent,
        buf: [*]const u8,
        lo: u64,
        t_recs: []u8,
        s0: u32,
        map: *RecordMap,
        fn run(ptr: *const anyopaque, p0: usize, p1: usize) void {
            const c: *const @This() = @ptrCast(@alignCast(ptr));
            var ec = gallopExt(c.ext, 0, p0);
            for (p0..p1) |k| {
                if (k + map_prefetch < p1) c.map.prefetchWrite(c.rows[k + map_prefetch]);
                ec = gallopExt(c.ext, ec, k);
                const e = c.ext[ec];
                const x = c.rows[k];
                const at = e.at + @as(usize, @intCast(header_bytes + (x - c.lo) * row_bytes - e.off));
                const s = c.s0 + @as(u32, @intCast(k));
                @memcpy(c.t_recs[@as(usize, s) * row_bytes ..][0..row_bytes], (c.buf + at)[0..row_bytes]);
                c.map.setExisting(x, .{ .ready = s });
            }
        }
    };
    const ctx: Ctx = .{ .rows = rows, .ext = ext, .buf = buf, .lo = lo, .t_recs = t_recs, .s0 = s0, .map = map };
    WorkerPool.run(pool, rows.len, decode_share, Ctx.run, &ctx);
}

/// Copies an evicting batch into pairwise-distinct `slots[k]` positions of `t_recs` (map/LRU already updated).
pub fn settleCopySlots(pool: ?*WorkerPool, rows: []const u64, ext: []const Extent, buf: [*]const u8, lo: u64, t_recs: []u8, slots: []const u32) void {
    const Ctx = struct {
        rows: []const u64,
        ext: []const Extent,
        buf: [*]const u8,
        lo: u64,
        t_recs: []u8,
        slots: []const u32,
        fn run(ptr: *const anyopaque, p0: usize, p1: usize) void {
            const c: *const @This() = @ptrCast(@alignCast(ptr));
            var ec = gallopExt(c.ext, 0, p0);
            for (p0..p1) |k| {
                ec = gallopExt(c.ext, ec, k);
                const e = c.ext[ec];
                const at = e.at + @as(usize, @intCast(header_bytes + (c.rows[k] - c.lo) * row_bytes - e.off));
                @memcpy(c.t_recs[@as(usize, c.slots[k]) * row_bytes ..][0..row_bytes], (c.buf + at)[0..row_bytes]);
            }
        }
    };
    const ctx: Ctx = .{ .rows = rows, .ext = ext, .buf = buf, .lo = lo, .t_recs = t_recs, .slots = slots };
    WorkerPool.run(pool, rows.len, decode_share, Ctx.run, &ctx);
}

pub fn linkContig(t: anytype, rows: []const u64, s0: u32) void {
    t.used += @intCast(rows.len);
    for (rows, 0..) |x, k| {
        const s = s0 + @as(u32, @intCast(k));
        t.ids[s] = x;
        t.front(s);
    }
}

pub fn resolvePending(
    u: []const u64,
    pend: []const u32,
    want: []const u32,
    batches: []const engram_io.Batch,
    lo: u64,
    miss_wi: ?usize,
    fused_wi: ?usize,
    fused_s0: u32,
    curs: [][2]usize,
    recs: [][*]const u8,
    slots_out: []u32,
) void {
    const ready_tag: u32 = none;
    const miss_tag: u32 = none - 1;
    for (u, 0..) |x, k| {
        const tag = pend[k];
        if (tag == ready_tag) {
            if (fused_wi != null) slots_out[k] = none;
            continue;
        }
        const wi: usize = if (tag == miss_tag) miss_wi.? else tag;
        const b = &batches[want[wi]];
        const rc = gallopU64(b.rows, curs[wi][0], x);
        const ec = gallopExt(b.ext, curs[wi][1], rc);
        curs[wi] = .{ rc + 1, ec };
        const e = b.ext[ec];
        recs[k] = b.buf.ptr + e.at + @as(usize, @intCast(header_bytes + (x - lo) * row_bytes - e.off));
        if (fused_wi) |fwi| slots_out[k] = if (wi == fwi) fused_s0 + @as(u32, @intCast(rc)) else none;
    }
}

pub fn settleBatchKeep(r: anytype, pool: ?*WorkerPool, t: anytype, b: *const engram_io.Batch) void {
    if (b.rows.len <= t.ids.len - t.used) {
        const s0 = t.used;
        linkContig(t, b.rows, s0);
        settleCopyContig(pool, b.rows, b.ext, b.buf.ptr, t.h.lo, t.recs, s0, &t.map);
        return;
    }
    if (comptime @hasField(@TypeOf(r.*), "slot_out")) {
        if (b.rows.len >= 2 * decode_share) if (r.slot_out.resize(r.gpa, b.rows.len)) |_| {
            const slots = r.slot_out.items[0..b.rows.len];
            for (b.rows, 0..) |x, k| {
                if (k + map_prefetch < b.rows.len) t.map.prefetchWrite(b.rows[k + map_prefetch]);
                const s = t.take();
                t.ids[s] = x;
                t.front(s);
                t.map.setExisting(x, .{ .ready = s });
                slots[k] = s;
            }
            settleCopySlots(pool, b.rows, b.ext, b.buf.ptr, t.h.lo, t.recs, slots);
            return;
        } else |_| {};
    }
    var ec: usize = 0;
    for (b.rows, 0..) |x, k| {
        if (k + map_prefetch < b.rows.len) t.map.prefetchWrite(b.rows[k + map_prefetch]);
        ec = gallopExt(b.ext, ec, k);
        const e = b.ext[ec];
        const at = e.at + @as(usize, @intCast(header_bytes + (x - t.h.lo) * row_bytes - e.off));
        const s = t.take();
        @memcpy(t.recs[s * row_bytes ..][0..row_bytes], b.buf[at..][0..row_bytes]);
        t.ids[s] = x;
        t.front(s);
        t.map.setExisting(x, .{ .ready = s });
    }
}

pub fn spawnDecode(comptime work_fn: anytype, ctx: anytype, p0: usize, p1: usize) ?std.Thread {
    // 1 MiB leaves room for process TLS and 64 KiB-page PTHREAD_STACK_MIN; null falls back inline.
    return std.Thread.spawn(.{ .stack_size = 1 << 20 }, work_fn, .{ ctx, p0, p1 }) catch null;
}

pub fn runDecode(len: usize, dim: usize, comptime work_fn: anytype, ctx: anytype, comptime spawn: anytype) void {
    if (dim == 0 or len == 0) return;
    const n = @min(decode_threads, len / decode_share);
    if (n < 2) return work_fn(ctx, 0, len);
    var threads: [decode_threads]?std.Thread = @splat(null);
    const per = (len + n - 1) / n;
    for (1..n) |k| threads[k] = spawn(work_fn, ctx, @min(len, k * per), @min(len, (k + 1) * per));
    work_fn(ctx, 0, per);
    for (1..n) |k| if (threads[k] == null) work_fn(ctx, @min(len, k * per), @min(len, (k + 1) * per));
    for (1..n) |k| if (threads[k]) |t| t.join();
}

/// Decodes unique records into pairwise-disjoint `rep` positions on up to `decode_threads` threads.
pub fn decodeAllDedup(lut: *const [65536]u16, recs: []const [*]const u8, rep: []const u32, dim: usize, out: []u16) void {
    std.debug.assert(recs.len == rep.len);
    const Ctx = struct {
        lut: *const [65536]u16,
        recs: []const [*]const u8,
        rep: []const u32,
        dim: usize,
        out: []u16,
        fn run(c: @This(), p0: usize, p1: usize) void {
            for (c.recs[p0..p1], c.rep[p0..p1]) |rec, rp| decodeRecord(c.lut, rec, c.out[@as(usize, rp) * c.dim ..][0..c.dim]);
        }
    };
    runDecode(recs.len, dim, Ctx.run, Ctx{ .lut = lut, .recs = recs, .rep = rep, .dim = dim, .out = out }, spawnDecode);
}

/// Decodes every position's record into its disjoint output row on up to `decode_threads` threads.
pub fn decodeAll(lut: *const [65536]u16, idx: []const i64, u: []const u64, recs: []const [*]const u8, dim: usize, out: []u16) void {
    const Ctx = struct {
        lut: *const [65536]u16,
        idx: []const i64,
        u: []const u64,
        recs: []const [*]const u8,
        dim: usize,
        out: []u16,
        fn run(c: @This(), p0: usize, p1: usize) void {
            for (c.idx[p0..p1], p0..) |i, p| {
                const rec = c.recs[std.sort.binarySearch(u64, c.u, @as(u64, @intCast(i)), orderU64).?];
                decodeRecord(c.lut, rec, c.out[p * c.dim ..][0..c.dim]);
            }
        }
    };
    runDecode(idx.len, dim, Ctx.run, Ctx{ .lut = lut, .idx = idx, .u = u, .recs = recs, .dim = dim, .out = out }, spawnDecode);
}
