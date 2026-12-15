//! Kept prompt states on the host: ARC (T1/T2+B1/B2) RAM eviction + decoupled `.sioq-kv` async NVMe prefix cache.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const sioq_kv = core.sioq_kv;
const Config = @import("dsv41").config.Config;
const kv = @import("kv.zig");

/// One kept state: the slot after `ids` (every row run), and the choice's logits when it ended a prompt.
pub const Entry = struct {
    ids: []u32,
    key_tag: u64 = 0,
    /// each region's window, pool rows, index key rows and carry, in layer order
    bytes: []u8,
    /// the taps ring: position p's row at p % ring rows
    taps: []u16,
    logits: ?[]f32,
    tick: u64 = 0,

    fn size(e: *const Entry) u64 {
        return e.ids.len * 4 + e.bytes.len + e.taps.len * 2 + if (e.logits) |l| l.len * 4 else 0;
    }

    fn free(e: *Entry, a: std.mem.Allocator) void {
        a.free(e.ids);
        a.free(e.bytes);
        a.free(e.taps);
        if (e.logits) |l| a.free(l);
        a.destroy(e);
    }
};

/// The pool and key rows a state of `len` positions has written at a KV source (and the row it may be filling).
pub fn poolRowsOf(c: *const Config, slot: *const kv.Slot, layer: u32, len: u64) usize {
    const ratio = c.compressRatio(layer);
    if (!slot.regions[layer].owned) return @intCast(std.math.divCeil(u64, @min(len, slot.limit), ratio) catch unreachable);
    return @min(kv.poolRows(c, layer, slot.limit), @as(usize, @intCast(len / ratio)) + 1);
}

/// Every region's bytes a state of `len` positions reads, as (buffer, bytes) runs in order.
fn runs(c: *const Config, slot: *const kv.Slot, len: u64, out: *[4 * 64]Run) []Run {
    var n: usize = 0;
    for (slot.regions, 0..) |r, l| {
        out[n] = .{ .buf = r.window, .off = 0, .len = r.window.length() };
        n += 1;
        if (r.pool) |p| {
            const rows = poolRowsOf(c, slot, @intCast(l), len);
            out[n] = .{ .buf = p, .off = r.pool_off, .len = rows * c.head_dim * 2 };
            out[n + 1] = .{ .buf = r.keys.?, .off = r.keys_off, .len = rows * kv.index_key_bytes };
            n += 2;
        }
        if (r.carry) |k| {
            out[n] = .{ .buf = k, .off = 0, .len = k.length() };
            n += 1;
        }
    }
    return out[0..n];
}

const Run = struct {
    buf: mtl.Buffer,
    off: usize,
    len: usize,

    fn bytes(r: Run) []u8 {
        return r.buf.contents()[r.off..][0..r.len];
    }
};

/// Zeroes what a state of up to `high` positions may have written: a reused slot reads as a new one.
pub fn clear(c: *const Config, slot: *const kv.Slot, high: u64) void {
    var buf: [4 * 64]Run = undefined;
    for (runs(c, slot, high, &buf)) |r| @memset(r.bytes(), 0);
    for (slot.regions) |*r| kv.resetCarry(r, c);
}

/// The bytes `clear` zeroes for a state of up to `high` positions.
pub fn clearedBytes(c: *const Config, slot: *const kv.Slot, high: u64) u64 {
    var buf: [4 * 64]Run = undefined;
    var n: u64 = 0;
    for (runs(c, slot, high, &buf)) |r| n += r.len;
    return n;
}

/// Wire layout inside `.sioq-kv` payload for a DeepSeek-V4.1 Metal snapshot.
const PayloadHead = extern struct {
    bytes_len: u64,
    taps_len: u64,
    logits_len: u64,
    reserved: u64 = 0,
};

pub const Store = struct {
    a: std.mem.Allocator,
    /// bytes the entries may hold (0: no prompt cache)
    cap: u64,
    held: u64 = 0,
    tick: u64 = 0,
    entries: std.ArrayList(*Entry) = .empty,
    /// Scan-resistant ARC (T1/T2 + B1/B2) RAM eviction tracker.
    arc: ?sioq_kv.ArcPolicy = null,
    /// Optional decoupled `.sioq-kv` async NVMe disk tier (TF_SIOQ_KV_DIR).
    disk: ?*sioq_kv.DiskStore = null,
    /// Base 5-tuple identity fields (prefix_xxh3_128 filled per entry).
    weights_sha256: [32]u8 = @splat(0),
    kv_profile_crc32c: u32 = 0,
    engine_kv_abi_hash: u64 = 0,
    tokenizer_template_hash: u64 = 0,
    user_tok: u32 = 0,
    max_slice: usize = 32,

    pub fn openDisk(st: *Store, c: *const Config, identity: u64) void {
        st.user_tok = c.user;
        st.max_slice = kv.windowSlots(c) - c.window;
        if (st.cap > 0 and st.arc == null) {
            st.arc = sioq_kv.ArcPolicy.init(st.a, st.cap);
        }
        // Build deterministic 5-tuple ABI identity for this model + Metal KV layout
        var wh = std.crypto.hash.sha2.Sha256.init(.{});
        wh.update(std.mem.asBytes(&identity));
        wh.update(std.mem.asBytes(&c.layers));
        wh.update(std.mem.asBytes(&c.hidden));
        wh.update(std.mem.asBytes(&c.vocab));
        wh.final(&st.weights_sha256);

        var prof_buf: [24]u8 = undefined;
        std.mem.writeInt(u32, prof_buf[0..4], c.layers, .little);
        std.mem.writeInt(u32, prof_buf[4..8], c.head_dim, .little);
        std.mem.writeInt(u32, prof_buf[8..12], c.window, .little);
        std.mem.writeInt(u32, prof_buf[12..16], kv.index_key_bytes, .little);
        std.mem.writeInt(u32, prof_buf[16..20], c.vocab, .little);
        std.mem.writeInt(u32, prof_buf[20..24], 0x510C_0008, .little);
        st.kv_profile_crc32c = sioq_kv.crc32c(&prof_buf);

        var abih = std.hash.XxHash64.init(0xD541_A810_0008_0001);
        abih.update(&prof_buf);
        abih.update("dsv41-metal-snapshots-v0.8-arc");
        if (std.c.getenv("TF_SIOQ_KV_ABI_SALT")) |salt_z| abih.update(std.mem.span(salt_z));
        st.engine_kv_abi_hash = abih.final();
        st.tokenizer_template_hash = std.hash.XxHash64.hash(0x706B_0008, std.mem.asBytes(&c.vocab));

        const dir_z = std.c.getenv("TF_SIOQ_KV_DIR") orelse return;
        const dir = std.mem.span(dir_z);
        if (dir.len == 0) return;
        var cap_gib: u64 = 8;
        if (std.c.getenv("TF_SIOQ_KV_MAX_GIB")) |g_z| {
            cap_gib = std.fmt.parseInt(u64, std.mem.span(g_z), 10) catch 8;
        }
        const nocache = if (std.c.getenv("TF_SIOQ_KV_NOCACHE")) |nc_z| std.mem.eql(u8, std.mem.span(nc_z), "1") else false;
        st.disk = sioq_kv.DiskStore.init(st.a, dir, cap_gib * (1 << 30), nocache) catch |err| {
            if (!@import("builtin").is_test) std.log.scoped(.dsv41).warn("sioq-kv: failed to open {s} ({s}); RAM-only ARC cache active", .{ dir, @errorName(err) });
            return;
        };
        if (!@import("builtin").is_test) std.log.scoped(.dsv41).info("sioq-kv: async NVMe prefix cache enabled at {s} (cap {d} GiB, nocache={}, abi=0x{x:0>16})", .{ dir, cap_gib, nocache, st.engine_kv_abi_hash });
    }

    fn keyFor(st: *const Store, ids: []const u32) sioq_kv.Key {
        return .{
            .weights_sha256 = st.weights_sha256,
            .kv_profile_crc32c = st.kv_profile_crc32c,
            .engine_kv_abi_hash = st.engine_kv_abi_hash,
            .tokenizer_template_hash = st.tokenizer_template_hash,
            .prefix_xxh3_128 = sioq_kv.prefixHash128(ids),
        };
    }

    pub fn deinit(st: *Store) void {
        if (st.disk) |d| {
            d.flush();
            if (!@import("builtin").is_test) std.log.scoped(.dsv41).info(
                "sioq-kv stats: writes={d} hits={d} misses={d} stale_abi={d} evictions={d} disk_bytes={d} last_read={d:.2}ms",
                .{ d.stats.writes_done, d.stats.reads_hit, d.stats.reads_miss, d.stats.reads_stale_abi, d.stats.evictions, d.stats.bytes_on_disk, @as(f64, @floatFromInt(d.stats.last_read_ns)) / 1e6 },
            );
            d.deinit();
        }
        if (st.arc) |*arc| arc.deinit();
        for (st.entries.items) |e| e.free(st.a);
        st.entries.deinit(st.a);
    }

    pub fn on(st: *const Store) bool {
        return st.cap > 0;
    }

    /// Result of a prompt cache lookup: either an exact prefix match or a bit-exact (memcmp==0) bounded LCP slice.
    pub const Hit = struct {
        entry: *Entry,
        len: usize,
        exact: bool,
    };

    fn commonPrefix(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        while (i < n and a[i] == b[i]) : (i += 1) {}
        return i;
    }

    /// The longest bit-exact cached prefix of `ids`: exact entry match, or Tier-1 bounded even-L LCP slice
    /// within `max_slice` (32 tokens) of an entry's end (0 extra RAM, memcmp == 0).
    /// On RAM miss, checks the decoupled `.sioq-kv` NVMe tier and promotes cold hits into ARC RAM.
    pub fn best(st: *Store, ids: []const u32) ?Hit {
        var out: ?Hit = null;
        for (st.entries.items) |e| {
            const lcp = commonPrefix(e.ids, ids);
            if (lcp == e.ids.len) {
                if (e.ids.len == ids.len and e.logits == null) continue;
                const cand = Hit{ .entry = e, .len = e.ids.len, .exact = true };
                if (out == null or cand.len > out.?.len or (cand.len == out.?.len and !out.?.exact)) out = cand;
            } else if (ids.len > 1 and st.max_slice > 0) {
                // Tier-1 0-RAM memcmp==0 LCP rewind: even L <= min(lcp, ids.len - 1) within window ring slack (<= 32 tokens)
                const max_l = @min(lcp, ids.len - 1);
                const l_even = max_l & ~@as(usize, 1);
                if (l_even >= 2 and e.ids.len > l_even and (e.ids.len - l_even) <= st.max_slice) {
                    const cand = Hit{ .entry = e, .len = l_even, .exact = false };
                    if (out == null or cand.len > out.?.len) out = cand;
                }
            }
        }
        if (out) |h| {
            st.tick += 1;
            h.entry.tick = st.tick;
            if (st.arc) |*arc| arc.onHit(h.entry.key_tag);
            return h;
        }
        // Cold NVMe `.sioq-kv` lookup: exact full prompt (with logits), then keepPoints (before <think>, before user turn), then aligned prefix cuts
        const disk = st.disk orelse return null;
        if (ids.len == 0) return null;
        if (st.tryLoadDisk(disk, ids, true)) |e| return .{ .entry = e, .len = e.ids.len, .exact = true };
        if (ids.len >= 2) {
            if (st.tryLoadDisk(disk, ids[0 .. ids.len - 1], false)) |e| return .{ .entry = e, .len = e.ids.len, .exact = true };
        }
        if (ids.len >= 3) {
            if (st.tryLoadDisk(disk, ids[0 .. ids.len - 2], false)) |e| return .{ .entry = e, .len = e.ids.len, .exact = true };
        }
        if (st.user_tok != 0) {
            if (std.mem.indexOfScalar(u32, ids, st.user_tok)) |u| {
                if (u >= 64 and u < ids.len) {
                    if (st.tryLoadDisk(disk, ids[0..u], false)) |e| return .{ .entry = e, .len = e.ids.len, .exact = true };
                }
            }
        }
        // Probe longest aligned prefix cuts descending
        var cut: usize = (ids.len - 1) & ~@as(usize, 255);
        while (cut >= 256) : (cut -|= 256) {
            if (st.tryLoadDisk(disk, ids[0..cut], false)) |e| return .{ .entry = e, .len = e.ids.len, .exact = true };
            if (cut > 4096) cut &= ~@as(usize, 1023);
        }
        return null;
    }

    fn tryLoadDisk(st: *Store, disk: *sioq_kv.DiskStore, prefix: []const u32, need_logits: bool) ?*Entry {
        const key = st.keyFor(prefix);
        const res = (disk.read(st.a, key, @intCast(prefix.len)) catch return null) orelse return null;
        defer st.a.free(res.payload);
        if (res.payload.len < @sizeOf(PayloadHead)) return null;
        var ph: PayloadHead = undefined;
        @memcpy(std.mem.asBytes(&ph), res.payload[0..@sizeOf(PayloadHead)]);
        const b_len: usize = @intCast(ph.bytes_len);
        const t_len: usize = @intCast(ph.taps_len);
        const l_len: usize = @intCast(ph.logits_len);
        if (need_logits and l_len == 0) return null;
        const expected = @sizeOf(PayloadHead) + b_len + t_len * 2 + l_len * 4;
        if (res.payload.len != expected) return null;

        const size_needed: u64 = prefix.len * 4 + b_len + t_len * 2 + l_len * 4;
        if (size_needed > st.cap) return null;
        const tag = key.tag64();
        const in_b2 = if (st.arc) |*arc| arc.prepareInsert(tag).in_b2 else false;
        while (st.held + size_needed > st.cap and st.entries.items.len > 0) st.evict(in_b2);

        const e = st.a.create(Entry) catch return null;
        errdefer st.a.destroy(e);
        const ids_copy = st.a.dupe(u32, prefix) catch return null;
        errdefer st.a.free(ids_copy);
        const bytes_copy = st.a.alloc(u8, b_len) catch return null;
        errdefer st.a.free(bytes_copy);
        const taps_copy = st.a.alloc(u16, t_len) catch return null;
        errdefer st.a.free(taps_copy);

        var off: usize = @sizeOf(PayloadHead);
        @memcpy(bytes_copy, res.payload[off..][0..b_len]);
        off += b_len;
        @memcpy(std.mem.sliceAsBytes(taps_copy), res.payload[off..][0 .. t_len * 2]);
        off += t_len * 2;
        var logits_copy: ?[]f32 = null;
        if (l_len > 0) {
            const lc = st.a.alloc(f32, l_len) catch return null;
            @memcpy(std.mem.sliceAsBytes(lc), res.payload[off..][0 .. l_len * 4]);
            logits_copy = lc;
        }
        st.tick += 1;
        e.* = .{ .ids = ids_copy, .key_tag = tag, .bytes = bytes_copy, .taps = taps_copy, .logits = logits_copy, .tick = st.tick };
        st.entries.append(st.a, e) catch {
            e.free(st.a);
            return null;
        };
        st.held += e.size();
        if (st.arc) |*arc| arc.recordInsert(tag, e.size());
        if (!@import("builtin").is_test) std.log.scoped(.dsv41).info(
            "sioq-kv: cold NVMe reload {d} tokens ({d:.2} MiB) in {d:.2} ms",
            .{ prefix.len, @as(f64, @floatFromInt(res.payload.len)) / (1024.0 * 1024.0), @as(f64, @floatFromInt(res.elapsed_ns)) / 1e6 },
        );
        return e;
    }

    fn persistAsync(st: *Store, e: *const Entry) void {
        const disk = st.disk orelse return;
        const l_len: usize = if (e.logits) |l| l.len else 0;
        const total = @sizeOf(PayloadHead) + e.bytes.len + e.taps.len * 2 + l_len * 4;
        const buf = st.a.alloc(u8, total) catch return;
        defer st.a.free(buf);
        const ph: PayloadHead = .{
            .bytes_len = e.bytes.len,
            .taps_len = e.taps.len,
            .logits_len = l_len,
        };
        var off: usize = 0;
        @memcpy(buf[off..][0..@sizeOf(PayloadHead)], std.mem.asBytes(&ph));
        off += @sizeOf(PayloadHead);
        @memcpy(buf[off..][0..e.bytes.len], e.bytes);
        off += e.bytes.len;
        @memcpy(buf[off..][0 .. e.taps.len * 2], std.mem.sliceAsBytes(e.taps));
        off += e.taps.len * 2;
        if (e.logits) |l| @memcpy(buf[off..][0 .. l.len * 4], std.mem.sliceAsBytes(l));
        const flags: u32 = sioq_kv.Flag.has_taps | (if (e.logits != null) sioq_kv.Flag.has_logits else 0);
        disk.writeAsync(st.keyFor(e.ids), @intCast(e.ids.len), flags, buf) catch {};
    }

    /// The slot's state after `ids` kept (ARC RAM eviction + async `.sioq-kv` NVMe write); one entry a distinct `ids`.
    pub fn save(st: *Store, c: *const Config, slot: *const kv.Slot, ids: []const u32, ring: []const u16, logits: ?[]const f32) !void {
        if (!st.on() or ids.len == 0) return;
        if (st.arc == null) st.arc = sioq_kv.ArcPolicy.init(st.a, st.cap);
        st.tick += 1;
        for (st.entries.items) |e| if (std.mem.eql(u32, e.ids, ids)) {
            e.tick = st.tick;
            if (st.arc) |*arc| arc.onHit(e.key_tag);
            if (e.logits != null or logits == null) return;
            e.logits = try st.a.dupe(f32, logits.?);
            st.held += logits.?.len * 4;
            st.persistAsync(e);
            return;
        };
        var buf: [4 * 64]Run = undefined;
        const rs = runs(c, slot, ids.len, &buf);
        var total: usize = 0;
        for (rs) |r| total += r.len;
        const size = ids.len * 4 + total + ring.len * 2 + if (logits) |l| l.len * 4 else 0;
        if (size > st.cap) return;
        const key = st.keyFor(ids);
        const tag = key.tag64();
        const in_b2 = if (st.arc) |*arc| arc.prepareInsert(tag).in_b2 else false;
        while (st.held + size > st.cap and st.entries.items.len > 0) st.evict(in_b2);
        const e = try st.a.create(Entry);
        errdefer st.a.destroy(e);
        e.* = .{ .ids = try st.a.dupe(u32, ids), .key_tag = tag, .bytes = undefined, .taps = undefined, .logits = null, .tick = st.tick };
        errdefer st.a.free(e.ids);
        e.bytes = try st.a.alloc(u8, total);
        errdefer st.a.free(e.bytes);
        var at: usize = 0;
        for (rs) |r| {
            @memcpy(e.bytes[at..][0..r.len], r.bytes());
            at += r.len;
        }
        e.taps = try st.a.dupe(u16, ring);
        errdefer st.a.free(e.taps);
        if (logits) |l| e.logits = try st.a.dupe(f32, l);
        try st.entries.append(st.a, e);
        st.held += e.size();
        if (st.arc) |*arc| arc.recordInsert(tag, e.size());
        st.persistAsync(e);
    }

    /// Restore an exact hit or a Tier-1 bounded even-L LCP slice into `slot` (bit-exact memcmp==0).
    pub fn restoreHit(st: *const Store, c: *const Config, hit: Hit, slot: *const kv.Slot, high: u64, ring: []u16) void {
        if (hit.exact) {
            st.restore(c, hit.entry, slot, high, ring);
            return;
        }
        const e = hit.entry;
        const slice_len: u64 = @intCast(hit.len);
        const hi_bound: u64 = @max(high, slice_len);
        var at: usize = 0;
        for (slot.regions, 0..) |*r, l| {
            const layer: u32 = @intCast(l);
            const wlen = r.window.length();
            @memcpy(r.window.contents()[0..wlen], e.bytes[at..][0..wlen]);
            at += wlen;
            if (r.pool) |p| {
                const saved_rows = poolRowsOf(c, slot, layer, e.ids.len);
                const ratio = c.compressRatio(layer);
                // At even slice_len, rows [0 .. slice_len / ratio) are complete and append-only; zero row slice_len/ratio..hi!
                const keep_rows: usize = @min(saved_rows, @as(usize, @intCast(slice_len / ratio)));
                const hi_rows = poolRowsOf(c, slot, layer, hi_bound);
                const p_saved = saved_rows * c.head_dim * 2;
                const p_keep = keep_rows * c.head_dim * 2;
                const p_hi = hi_rows * c.head_dim * 2;
                const p_dst = p.contents()[r.pool_off..];
                if (p_keep > 0) @memcpy(p_dst[0..p_keep], e.bytes[at..][0..p_keep]);
                if (p_hi > p_keep) @memset(p_dst[p_keep..p_hi], 0);
                at += p_saved;

                const k_saved = saved_rows * kv.index_key_bytes;
                const k_keep = keep_rows * kv.index_key_bytes;
                const k_hi = hi_rows * kv.index_key_bytes;
                const k_dst = r.keys.?.contents()[r.keys_off..];
                if (k_keep > 0) @memcpy(k_dst[0..k_keep], e.bytes[at..][0..k_keep]);
                if (k_hi > k_keep) @memset(k_dst[k_keep..k_hi], 0);
                at += k_saved;
            }
            if (r.carry) |k| {
                at += k.length();
                kv.resetCarry(r, c);
            }
        }
        @memcpy(ring, e.taps);
    }

    /// The entry's state into `slot` (zeroing only excess tail beyond `e.ids.len` up to `high`) and its taps into `ring`.
    pub fn restore(_: *const Store, c: *const Config, e: *const Entry, slot: *const kv.Slot, high: u64, ring: []u16) void {
        var buf_lo: [4 * 64]Run = undefined;
        const r_lo = runs(c, slot, e.ids.len, &buf_lo);
        if (high > e.ids.len) {
            var buf_hi: [4 * 64]Run = undefined;
            const r_hi = runs(c, slot, high, &buf_hi);
            if (r_hi.len == r_lo.len) {
                for (r_hi, r_lo) |hi_r, lo_r| {
                    if (hi_r.len > lo_r.len) @memset(hi_r.bytes()[lo_r.len..], 0);
                }
            } else {
                clear(c, slot, high);
            }
        }
        var at: usize = 0;
        for (r_lo) |r| {
            @memcpy(r.bytes(), e.bytes[at..][0..r.len]);
            at += r.len;
        }
        @memcpy(ring, e.taps);
    }

    fn evict(st: *Store, incoming_in_b2: bool) void {
        if (st.arc) |*arc| {
            if (arc.pickVictim(incoming_in_b2)) |victim_tag| {
                for (st.entries.items, 0..) |e, i| if (e.key_tag == victim_tag) {
                    const dropped = st.entries.swapRemove(i);
                    st.held -|= dropped.size();
                    dropped.free(st.a);
                    return;
                };
            }
        }
        var old: usize = 0;
        for (st.entries.items, 0..) |e, i| if (e.tick < st.entries.items[old].tick) {
            old = i;
        };
        const e = st.entries.swapRemove(old);
        st.held -|= e.size();
        e.free(st.a);
    }
};
