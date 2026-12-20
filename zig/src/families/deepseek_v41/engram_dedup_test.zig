//! Unit tests for TF_DSV41_ENGRAM_DEDUP decode-once / scatter exactness and cache-size parity on Linux.
const std = @import("std");
const t = std.testing;
const er = @import("engram_rows.zig");
const fx = @import("engram_fixture.zig");
const env_validate = @import("env_validate.zig");
const env = @import("sys").env;

const Mode = enum { sync, pool, uring, aio, aio_poll };
const modes = [_]Mode{ .sync, .pool, .uring, .aio, .aio_poll };

fn openRows(a: std.mem.Allocator, io: std.Io, tmp: *t.TmpDir, mode: Mode, cap: u32, dedup: ?[:0]const u8) !?*er.Rows {
    if (dedup) |v| _ = env.setenv("TF_DSV41_ENGRAM_DEDUP", v, 1) else _ = env.unsetenv("TF_DSV41_ENGRAM_DEDUP");
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const r = try er.Rows.open(a, root, 0, 2, &.{1}, cap);
    if (mode == .aio or mode == .aio_poll) {
        r.startAio() catch |e| {
            r.close();
            if (e == error.AioRefused) return null;
            return e;
        };
        r.aio.?.poll = mode == .aio_poll;
        return r;
    }
    if (r.aio) |*x| {
        x.deinit();
        r.aio = null;
    }
    if (mode != .uring) {
        if (r.ring) |*g| {
            g.deinit();
            r.ring = null;
        }
    } else if (r.ring == null) {
        r.close();
        return null;
    }
    if (mode == .pool and r.pool == null) try r.startPool(4);
    if (mode == .sync) r.stopPool();
    return r;
}

fn saveDedup(a: std.mem.Allocator) !?[:0]u8 {
    return if (@import("sys").environment.rawText("TF_DSV41_ENGRAM_DEDUP")) |v| try a.dupeSentinel(u8, v, 0) else null;
}

fn restoreDedup(a: std.mem.Allocator, saved: ?[:0]u8) void {
    if (saved) |v| {
        _ = env.setenv("TF_DSV41_ENGRAM_DEDUP", v, 1);
        a.free(v);
    } else _ = env.unsetenv("TF_DSV41_ENGRAM_DEDUP");
}

test "engram dedup: duplicate, empty, single, unsorted, partial-dim and mixed cached/pending/miss parity across modes" {
    const a = t.allocator;
    const io = t.io;
    const saved = try saveDedup(a);
    defer restoreDedup(a, saved);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var lut_sha: [32]u8 = undefined;
    const fixture = try fx.parseFx(arena.allocator(), &lut_sha);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fx.writeShard(a, io, tmp.dir, fixture);
    const lo: i64 = @intCast(fixture.lo);
    const hi: i64 = @intCast(fixture.lo + fixture.rows);

    const dup_unsorted = [_]i64{ lo + 50, lo + 3, lo + 50, lo + 500, lo + 3, lo + 12, lo + 50, lo + 500, lo + 3 };
    const all_same = [_]i64{ lo + 77, lo + 77, lo + 77, lo + 77, lo + 77, lo + 77 };
    const single = [_]i64{lo + 19};
    const empty = [_]i64{};
    const cases = [_]struct { ids: []const i64, uniq: u64, dim: usize }{
        .{ .ids = &empty, .uniq = 0, .dim = 256 },
        .{ .ids = &empty, .uniq = 0, .dim = 0 },
        .{ .ids = &single, .uniq = 1, .dim = 256 },
        .{ .ids = &all_same, .uniq = 1, .dim = 256 },
        .{ .ids = &all_same, .uniq = 1, .dim = 32 },
        .{ .ids = &all_same, .uniq = 1, .dim = 0 },
        .{ .ids = &dup_unsorted, .uniq = 4, .dim = 256 },
        .{ .ids = &dup_unsorted, .uniq = 4, .dim = 64 },
    };

    var ran: usize = 0;
    for (modes) |mode| {
        const plain = (try openRows(a, io, &tmp, mode, 4096, null)) orelse continue;
        defer plain.close();
        const dedup = (try openRows(a, io, &tmp, mode, 4096, "1")) orelse continue;
        defer dedup.close();
        try t.expect(!plain.dedup);
        try t.expect(dedup.dedup);
        ran += 1;

        for (cases) |c| {
            const want = try a.alloc(u16, c.ids.len * c.dim);
            defer a.free(want);
            const got = try a.alloc(u16, c.ids.len * c.dim);
            defer a.free(got);
            @memset(want, 0xaaaa);
            @memset(got, 0x5555);
            plain.stats = .{};
            dedup.stats = .{};
            try plain.rows(0, c.ids, c.dim, want);
            try dedup.rows(0, c.ids, c.dim, got);
            try t.expectEqualSlices(u16, want, got);
            try t.expectEqual(c.ids.len, plain.stats.decoded);
            try t.expectEqual(c.uniq, dedup.stats.decoded);
            try t.expectEqual(plain.stats.reads, dedup.stats.reads);
            try t.expectEqual(plain.stats.misses, dedup.stats.misses);
            try t.expectEqual(plain.stats.hits, dedup.stats.hits);
        }

        // Mixed cached + pending (issued ahead) + missed unsorted batch with duplicates.
        try plain.issue(0, &.{ lo + 201, lo + 202, lo + 201 });
        try dedup.issue(0, &.{ lo + 201, lo + 202, lo + 201 });
        const mixed = [_]i64{ lo + 305, lo + 50, lo + 202, lo + 305, lo + 201, lo + 50, lo + 202, lo + 999 };
        var mw: [mixed.len * 256]u16 = undefined;
        var mg: [mixed.len * 256]u16 = undefined;
        plain.stats = .{};
        dedup.stats = .{};
        try plain.rows(0, &mixed, 256, &mw);
        try dedup.rows(0, &mixed, 256, &mg);
        try t.expectEqualSlices(u16, &mw, &mg);
        try t.expectEqual(@as(u64, mixed.len), plain.stats.decoded);
        try t.expectEqual(@as(u64, 5), dedup.stats.decoded);
        try t.expectEqual(plain.stats.reads, dedup.stats.reads);
        try t.expectEqual(plain.stats.waited, dedup.stats.waited);

        // Out-of-shard and mismatched output length errors match.
        var one: [256]u16 = undefined;
        for ([_]i64{ -1, lo - 1, hi }) |bad| {
            try t.expectError(error.EngramRowOutsideShard, dedup.rows(0, &.{ lo, bad, lo }, 256, (try arena.allocator().alloc(u16, 3 * 256))));
        }
        try t.expectError(error.BadEngramRows, dedup.rows(0, &.{lo}, 256, one[0..128]));
        try t.expectError(error.BadEngramRows, dedup.rows(0, &.{lo}, 30, one[0..30]));
    }
    try t.expect(ran >= 2);
}

test "engram dedup: bulk read-through, default 65536 and Wave 4B 4194304 cache caps all match bit-exact" {
    const a = t.allocator;
    const io = t.io;
    const saved = try saveDedup(a);
    defer restoreDedup(a, saved);
    try t.expectEqual(@as(u32, 65536), try env_validate.engramCache(null));
    try t.expectEqual(@as(u32, 4_194_304), try env_validate.engramCache("4194304"));

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var lut_sha: [32]u8 = undefined;
    const fixture = try fx.parseFx(arena.allocator(), &lut_sha);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fx.writeShard(a, io, tmp.dir, fixture);

    // Build an unsorted 2x-duplicated slice of every shard row (exceeds 4096/4, admitted at 65536 and 4194304).
    const n_uniq: usize = @intCast(fixture.rows);
    const ids = try a.alloc(i64, n_uniq * 2);
    defer a.free(ids);
    for (0..n_uniq) |k| ids[k] = @intCast(fixture.lo + k);
    var prng = std.Random.DefaultPrng.init(1337);
    prng.random().shuffle(i64, ids[0..n_uniq]);
    for (0..n_uniq) |k| ids[ids.len - 1 - k] = ids[k];
    const want = try a.alloc(u16, ids.len * 256);
    defer a.free(want);
    const got = try a.alloc(u16, ids.len * 256);
    defer a.free(got);

    {
        const base = (try openRows(a, io, &tmp, .sync, 65536, "0")).?;
        defer base.close();
        try t.expect(!base.dedup);
        try base.rows(0, ids, 256, want);
        try t.expectEqual(@as(u64, ids.len), base.stats.decoded);
    }

    for ([_]struct { cap: u32, alloc: std.mem.Allocator }{
        .{ .cap = 4096, .alloc = a },
        .{ .cap = 65536, .alloc = a },
        .{ .cap = 4_194_304, .alloc = std.heap.page_allocator },
    }) |cfg| {
        const r = (try openRows(cfg.alloc, io, &tmp, .sync, cfg.cap, "1")).?;
        defer r.close();
        try t.expect(r.dedup);
        try r.rows(0, ids, 256, got);
        try t.expectEqualSlices(u16, want, got);
        try t.expectEqual(@as(u64, n_uniq), r.stats.decoded);
        try t.expectEqual(@as(u64, n_uniq), r.stats.misses);
        if (cfg.cap >= 65536) {
            try r.rows(0, ids, 256, got);
            try t.expectEqualSlices(u16, want, got);
            try t.expectEqual(@as(u64, n_uniq), r.stats.hits);
            try t.expectEqual(@as(u64, n_uniq * 2), r.stats.decoded);
        } else {
            try t.expectEqual(@as(u32, 0), r.tables[0].used); // bulk read-through past cap / 4
        }
    }
}

test "engram_rows_linux: parallel decodeAll and decodeAllDedup match serial bit-for-bit and fall back inline" {
    const rl = @import("engram_rows_linux.zig");
    const a = t.allocator;
    const lut = try a.create([65536]u16);
    defer a.destroy(lut);
    er.fillTable(lut);
    const max_u: usize = 8 * rl.decode_share + 13;
    const raw = try a.alloc(u8, max_u * er.row_bytes);
    defer a.free(raw);
    for (0..max_u) |k| for (0..er.row_bytes) |j| {
        raw[k * er.row_bytes + j] = @truncate((k *% 131 +% j *% 17 +% (k >> 3)) & 0xff);
    };
    const ordU64 = struct {
        fn cmp(x: u64, y: u64) std.math.Order {
            return std.math.order(x, y);
        }
    }.cmp;
    var rng = std.Random.DefaultPrng.init(0x9109);
    const rand = rng.random();
    const counts = [_]usize{ 0, 1, 32, rl.decode_share - 1, rl.decode_share, rl.decode_share + 1, 2 * rl.decode_share - 1, 2 * rl.decode_share, 2 * rl.decode_share + 1, 4 * rl.decode_share + 37, max_u };
    for ([_]usize{ 0, 32, 256 }) |dim| for (counts) |n| {
        const recs = try a.alloc([*]const u8, n);
        defer a.free(recs);
        const u = try a.alloc(u64, n);
        defer a.free(u);
        for (0..n) |k| {
            u[k] = @intCast(k * 7 + 5);
            recs[k] = raw[k * er.row_bytes ..].ptr;
        }
        const total = n + (n / 3);
        const perm = try a.alloc(u32, total);
        defer a.free(perm);
        for (perm, 0..) |*p, i| p.* = @intCast(i);
        rand.shuffle(u32, perm);
        const want_d = try a.alloc(u16, total * dim);
        defer a.free(want_d);
        const got_d = try a.alloc(u16, total * dim);
        defer a.free(got_d);
        @memset(want_d, 0xbeef);
        @memset(got_d, 0xbeef);
        for (recs, perm[0..n]) |rec, rp| for (0..dim) |j| {
            want_d[@as(usize, rp) * dim + j] = lut[@as(usize, rec[er.values + j / 32]) << 8 | rec[j]];
        };
        rl.decodeAllDedup(lut, recs, perm[0..n], dim, got_d);
        try t.expectEqualSlices(u16, want_d, got_d);
        const idx = try a.alloc(i64, n);
        defer a.free(idx);
        for (idx) |*x| x.* = @intCast(u[rand.uintLessThan(usize, n)]);
        const want_p = try a.alloc(u16, n * dim);
        defer a.free(want_p);
        const got_p = try a.alloc(u16, n * dim);
        defer a.free(got_p);
        @memset(want_p, 0xaaaa);
        @memset(got_p, 0x5555);
        for (idx, 0..) |i, p| {
            const rec = recs[std.sort.binarySearch(u64, u, @as(u64, @intCast(i)), ordU64).?];
            for (0..dim) |j| want_p[p * dim + j] = lut[@as(usize, rec[er.values + j / 32]) << 8 | rec[j]];
        }
        rl.decodeAll(lut, idx, u, recs, dim, got_p);
        try t.expectEqualSlices(u16, want_p, got_p);
    };
    const SpawnMode = enum { all, half, none };
    const Probe = struct {
        hits: []std.atomic.Value(u32),
        calls: *std.atomic.Value(usize),
        ok: *std.atomic.Value(usize),
        mode: SpawnMode,
        fn work(p: @This(), p0: usize, p1: usize) void {
            for (p.hits[p0..p1]) |*h| _ = h.fetchAdd(1, .monotonic);
        }
        fn spawn(comptime w: anytype, p: @This(), p0: usize, p1: usize) ?std.Thread {
            const k = p.calls.fetchAdd(1, .monotonic);
            if (p.mode == .none or (p.mode == .half and (k % 2 == 0))) return null;
            const th = rl.spawnDecode(w, p, p0, p1);
            if (th != null) _ = p.ok.fetchAdd(1, .monotonic);
            return th;
        }
    };
    const hits = try a.alloc(std.atomic.Value(u32), max_u);
    defer a.free(hits);
    for ([_]usize{ 0, 1, 32, rl.decode_share, rl.decode_share + 1, 2 * rl.decode_share - 1, max_u }) |n| {
        const dim: usize = if (n == max_u) 0 else 256;
        for (hits[0..n]) |*h| h.* = .init(0);
        var calls = std.atomic.Value(usize).init(0);
        var ok = std.atomic.Value(usize).init(0);
        rl.runDecode(n, dim, Probe.work, Probe{ .hits = hits, .calls = &calls, .ok = &ok, .mode = .all }, Probe.spawn);
        try t.expectEqual(@as(usize, 0), calls.load(.monotonic));
        const exp: u32 = if (dim == 0) 0 else 1;
        for (hits[0..n]) |h| try t.expectEqual(exp, h.load(.monotonic));
    }
    for ([_]SpawnMode{ .all, .half, .none }) |mode| for ([_]usize{ 2 * rl.decode_share, 4 * rl.decode_share + 37, max_u }) |n| {
        for (hits[0..n]) |*h| h.* = .init(0);
        var calls = std.atomic.Value(usize).init(0);
        var ok = std.atomic.Value(usize).init(0);
        rl.runDecode(n, 256, Probe.work, Probe{ .hits = hits, .calls = &calls, .ok = &ok, .mode = mode }, Probe.spawn);
        const want_calls = @min(rl.decode_threads, n / rl.decode_share) - 1;
        try t.expectEqual(want_calls, calls.load(.monotonic));
        if (mode == .none) try t.expectEqual(@as(usize, 0), ok.load(.monotonic));
        if (mode == .half and want_calls >= 2) try t.expect(ok.load(.monotonic) < want_calls);
        for (hits[0..n]) |h| try t.expectEqual(@as(u32, 1), h.load(.monotonic));
    };
}

test "engram_work: SIMD decode matches all 65536 LUT pairs, radix sort, gallop, scatter, and WorkerPool parity" {
    const work = @import("engram_work.zig");
    const eio = @import("engram_io.zig");
    const a = t.allocator;
    const lut = try a.create([65536]u16);
    defer a.destroy(lut);
    er.fillTable(lut);
    var rec: [er.row_bytes]u8 = undefined;
    for (0..256) |i| rec[i] = @intCast(i);
    for (0..256) |s| {
        @memset(rec[er.values..], @intCast(s));
        var got: [256]u16 = undefined;
        work.decodeRecord(lut, &rec, &got);
        for (0..256) |b| try t.expectEqual(lut[s << 8 | b], got[b]);
    }
    var rng = std.Random.DefaultPrng.init(0x10c7);
    const rand = rng.random();
    for ([_]usize{ 0, 1, 2, 511, 512, 513, 4097 }) |n| {
        const low = try a.alloc(u64, n);
        defer a.free(low);
        const low_ref = try a.alloc(u64, n);
        defer a.free(low_ref);
        const up = try a.alloc(u64, n);
        defer a.free(up);
        const up_ref = try a.alloc(u64, n);
        defer a.free(up_ref);
        const tmp = try a.alloc(u64, n);
        defer a.free(tmp);
        var max_low: u32 = 0;
        var max_up: u32 = 0;
        for (0..n) |i| {
            const v: u32 = if (i % 7 == 0) 0 else if (i % 13 == 0) std.math.maxInt(u32) else rand.int(u32);
            if (v > max_low) max_low = v;
            low[i] = v;
            low_ref[i] = v;
            const k: u32 = rand.uintLessThan(u32, 256);
            if (k > max_up) max_up = k;
            const packed_v = (@as(u64, k) << 32) | @as(u64, @intCast(i));
            up[i] = packed_v;
            up_ref[i] = packed_v;
        }
        std.mem.sort(u64, low_ref, {}, std.sort.asc(u64));
        work.radixSortLow32(low, tmp, max_low);
        try t.expectEqualSlices(u64, low_ref, low);
        std.mem.sort(u64, up_ref, {}, std.sort.asc(u64));
        work.radixSortUpper32(up, tmp, max_up);
        try t.expectEqualSlices(u64, up_ref, up);
    }
    // Single-pass 11-bit and all-zero radix edge cases.
    var small: [600]u64 = undefined;
    var small_tmp: [600]u64 = undefined;
    for (&small, 0..) |*x, i| x.* = (600 - i) & 63;
    work.radixSortLow32(&small, &small_tmp, 63);
    for (1..small.len) |i| try t.expect(small[i - 1] <= small[i]);
    @memset(&small, 0);
    work.radixSortLow32(&small, &small_tmp, 0);
    for (small) |x| try t.expectEqual(@as(u64, 0), x);
    // Gallop search over dense and sparse ascending arrays and extents.
    var sorted: [2048]u64 = undefined;
    var exts: [512]eio.Extent = undefined;
    for (&sorted, 0..) |*x, i| x.* = i * 3 + 7;
    for (&exts, 0..) |*e, i| e.* = .{ .off = 0, .len = 512, .at = 0, .first = @intCast(i * 4), .count = 4 };
    var rc: usize = 0;
    var ec: usize = 0;
    for ([_]usize{ 0, 1, 2, 19, 500, 501, 2047 }) |idx| {
        rc = work.gallopU64(&sorted, rc, sorted[idx]);
        try t.expectEqual(idx, rc);
        ec = work.gallopExt(&exts, ec, rc);
        try t.expectEqual(idx / 4, ec);
        rc += 1;
    }
    // WorkerPool lazy lifecycle, inline fallback (n_workers == 0), and parallel scatter incl. single-key run.
    var slot: ?*work.WorkerPool = null;
    var tried = false;
    const wp = work.WorkerPool.ensure(&slot, &tried, a).?;
    defer wp.deinit(a);
    try t.expectEqual(wp, work.WorkerPool.ensure(&slot, &tried, a).?);
    var zero_pool: work.WorkerPool = .{};
    const dim: usize = 32;
    const total: usize = 4 * work.decode_share + 19;
    const ord = try a.alloc(u64, total);
    defer a.free(ord);
    const out = try a.alloc(u16, total * dim);
    defer a.free(out);
    const ref = try a.alloc(u16, total * dim);
    defer a.free(ref);
    for ([_]bool{ true, false }) |all_same| {
        for (ord, 0..) |*e, p| {
            const k: u32 = if (all_same) 42 else @intCast(p % 5);
            e.* = (@as(u64, k) << 32) | @as(u64, @intCast(p));
        }
        std.mem.sort(u64, ord, {}, std.sort.asc(u64));
        @memset(out, 0);
        @memset(ref, 0);
        var cur = ord[0] >> 32;
        var rp: u32 = @truncate(ord[0]);
        for (0..dim) |j| {
            out[@as(usize, rp) * dim + j] = @truncate(cur * 17 + j + 1);
            ref[@as(usize, rp) * dim + j] = @truncate(cur * 17 + j + 1);
        }
        for (ord[1..]) |e| {
            const k = e >> 32;
            const p: u32 = @truncate(e);
            if (k == cur) {
                @memcpy(ref[@as(usize, p) * dim ..][0..dim], ref[@as(usize, rp) * dim ..][0..dim]);
            } else {
                cur = k;
                rp = p;
                for (0..dim) |j| {
                    out[@as(usize, rp) * dim + j] = @truncate(cur * 17 + j + 1);
                    ref[@as(usize, rp) * dim + j] = @truncate(cur * 17 + j + 1);
                }
            }
        }
        work.scatterDuplicates(wp, ord, dim, out);
        try t.expectEqualSlices(u16, ref, out);
        @memset(out[5 * dim ..], 0);
        work.scatterDuplicates(&zero_pool, ord, dim, out);
        try t.expectEqualSlices(u16, ref, out);
    }
}

test "engram_rows_linux: fused settle, parallel eviction, >64 pending batches, and lazy zero-spawn for small decode" {
    const a = t.allocator;
    const io = t.io;
    const saved = try saveDedup(a);
    defer restoreDedup(a, saved);
    const n_rows: usize = 6200;
    const lo: u64 = 1000;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw_file = try a.alloc(u8, @intCast(er.header_bytes + n_rows * er.row_bytes));
    defer a.free(raw_file);
    @memset(raw_file, 0);
    for ([_]u64{ er.magic, 1, lo, lo + n_rows, lo + n_rows, er.row_bytes }, 0..) |v, i| std.mem.writeInt(u64, raw_file[8 * i ..][0..8], v, .little);
    for (0..n_rows) |k| for (0..er.row_bytes) |j| {
        raw_file[er.header_bytes + k * er.row_bytes + j] = @truncate((k *% 97 +% j *% 31 +% (j / 32) * 19) & 0xff);
    };
    try tmp.dir.writeFile(io, .{ .sub_path = "engram-l1-r0of2.bin", .data = raw_file });

    const r = (try openRows(a, io, &tmp, .sync, 8192, "1")).?;
    defer r.close();
    // Small decode batch never spawns persistent workers.
    var small_out: [32 * 256]u16 = undefined;
    var small_ids: [32]i64 = undefined;
    for (&small_ids, 0..) |*x, i| x.* = @intCast(lo + i);
    try r.rows(0, &small_ids, 256, &small_out);
    try t.expect(r.workers == null and !r.workers_tried);

    // Fused large batch (2048 <= 8192/4, non-evicting) triggers persistent pool and matches LUT bits on miss + hit.
    const batch_n: usize = 2048;
    const ids = try a.alloc(i64, batch_n + 256);
    defer a.free(ids);
    for (0..batch_n) |i| ids[i] = @intCast(lo + 100 + (batch_n - 1 - i));
    for (0..256) |i| ids[batch_n + i] = ids[i * 7];
    const out = try a.alloc(u16, ids.len * 256);
    defer a.free(out);
    try r.rows(0, ids, 256, out);
    try t.expect(r.workers != null);
    for (r.batches.items) |b| try t.expect(!b.in_use);
    for (ids, 0..) |id, p| {
        const k: usize = @intCast(@as(u64, @intCast(id)) - lo);
        const rec = raw_file[er.header_bytes + k * er.row_bytes ..][0..er.row_bytes];
        for (0..256) |j| try t.expectEqual(r.lut[@as(usize, rec[256 + j / 32]) << 8 | rec[j]], out[p * 256 + j]);
    }
    const out2 = try a.alloc(u16, ids.len * 256);
    defer a.free(out2);
    const misses_before = r.stats.misses;
    try r.rows(0, ids, 256, out2);
    try t.expectEqual(misses_before, r.stats.misses);
    try t.expectEqualSlices(u16, out, out2);

    // Fill remaining cache and force parallel eviction settle (2048 > 8192 - used).
    const r_ev = (try openRows(a, io, &tmp, .sync, 8192, "1")).?;
    defer r_ev.close();
    const fill_ids = try a.alloc(i64, batch_n);
    defer a.free(fill_ids);
    const fill_out = try a.alloc(u16, batch_n * 32);
    defer a.free(fill_out);
    for (0..2) |blk| {
        for (0..batch_n) |i| fill_ids[i] = @intCast(lo + blk * batch_n + i);
        try r_ev.rows(0, fill_ids, 32, fill_out);
    }
    r_ev.tables[0].used = 7000;
    for (0..batch_n) |i| fill_ids[i] = @intCast(lo + 4096 + i);
    try r_ev.rows(0, fill_ids, 32, fill_out);
    for (fill_ids, 0..) |id, p| {
        const k: usize = @intCast(@as(u64, @intCast(id)) - lo);
        const rec = raw_file[er.header_bytes + k * er.row_bytes ..][0..er.row_bytes];
        for (0..32) |j| try t.expectEqual(r_ev.lut[@as(usize, rec[256]) << 8 | rec[j]], fill_out[p * 32 + j]);
    }

    // Non-dedup 2048-row batch (Spark path) also exercises parallel contiguous settleCopyContig.
    const r_pl = (try openRows(a, io, &tmp, .sync, 8192, "0")).?;
    defer r_pl.close();
    try r_pl.rows(0, fill_ids, 32, fill_out);
    for (fill_ids, 0..) |id, p| {
        const k: usize = @intCast(@as(u64, @intCast(id)) - lo);
        const rec = raw_file[er.header_bytes + k * er.row_bytes ..][0..er.row_bytes];
        for (0..32) |j| try t.expectEqual(r_pl.lut[@as(usize, rec[256]) << 8 | rec[j]], fill_out[p * 32 + j]);
    }

    // >64 distinct pending batches (70) exercise the heap cursor path in resolvePending.
    const rp = (try openRows(a, io, &tmp, .pool, 4096, "0")).?;
    defer rp.close();
    var all70: [70]i64 = undefined;
    for (&all70, 0..) |*x, i| {
        x.* = @intCast(lo + i);
        try rp.issue(0, x[0..1]);
    }
    var out70: [70 * 32]u16 = undefined;
    try rp.rows(0, &all70, 32, &out70);
    for (all70, 0..) |id, p| {
        const k: usize = @intCast(@as(u64, @intCast(id)) - lo);
        const rec = raw_file[er.header_bytes + k * er.row_bytes ..][0..er.row_bytes];
        for (0..32) |j| try t.expectEqual(rp.lut[@as(usize, rec[256]) << 8 | rec[j]], out70[p * 32 + j]);
    }
    // Larger io_uring ring falls back cleanly to >=256 and 256-entry ring still drains mid-batch SubmissionQueueFull.
    if (try openRows(a, io, &tmp, .uring, 4096, "0")) |ru| {
        defer ru.close();
        try t.expect(ru.ring.?.sq.sqes.len >= 256);
        ru.ring.?.deinit();
        ru.ring = try std.os.linux.IoUring.init(256, 0);
        const n_ext: usize = 300;
        var eids: [n_ext]i64 = undefined;
        for (&eids, 0..) |*x, i| x.* = @intCast(lo + i * 20);
        const eout = try a.alloc(u16, n_ext * 32);
        defer a.free(eout);
        try ru.rows(0, &eids, 32, eout);
        try t.expectEqual(@as(u32, 0), ru.ring.?.cq.overflow.*);
        for (eids, 0..) |id, p| {
            const k: usize = @intCast(@as(u64, @intCast(id)) - lo);
            const rec = raw_file[er.header_bytes + k * er.row_bytes ..][0..er.row_bytes];
            for (0..32) |j| try t.expectEqual(ru.lut[@as(usize, rec[256]) << 8 | rec[j]], eout[p * 32 + j]);
        }
    }
}
