//! Kept prompt states on the host: ARC (T1/T2+B1/B2) RAM eviction + decoupled `.sioq-kv` async NVMe prefix cache.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const host = @import("dsv41");
const sioq_kv = core.sioq_kv;
const Config = host.config.Config;
const kv = @import("kv.zig");

/// Strips balanced `<think> ... </think>` spans from `ids` to build visible-transcript alias keys (`ds4-entrpi #4`).
/// - `keep_close = true`: DeepSeek-V4.1 `template.zig` (`drop_thinking=true`) form `<｜Assistant｜></think>answer`.
/// - `keep_close = false`: generic client form `<｜Assistant｜>answer`.
/// Returns `null` when `ids` contains no closed `<think>...</think>` span (zero allocation on non-thinking turns).
pub fn stripThinkingSpans(
    a: std.mem.Allocator,
    ids: []const u32,
    think_open: u32,
    think_close: u32,
    keep_close: bool,
) !?[]u32 {
    return stripAssistantThinkingSpans(a, ids, 0, think_open, think_close, keep_close);
}

/// Like `stripThinkingSpans`, but when `assistant_tok != 0` only strips `<think>...</think>` blocks immediately
/// following `<｜Assistant｜>` (`ids[i - 1] == assistant_tok`) and bounded within that assistant turn, so literal
/// `<think>` / `</think>` instructions inside system/tool schemas (`tools_head`) or user prompts are never touched.
pub fn stripAssistantThinkingSpans(
    a: std.mem.Allocator,
    ids: []const u32,
    assistant_tok: u32,
    think_open: u32,
    think_close: u32,
    keep_close: bool,
) !?[]u32 {
    if (ids.len < 2 or think_open == 0 or think_close == 0 or think_open == think_close) return null;
    var has_span = false;
    var scan: usize = 0;
    while (scan < ids.len) {
        const is_open = ids[scan] == think_open and (assistant_tok == 0 or (scan > 0 and ids[scan - 1] == assistant_tok));
        if (is_open) {
            const turn_limit = if (assistant_tok != 0)
                (std.mem.indexOfScalarPos(u32, ids, scan + 1, assistant_tok) orelse ids.len)
            else
                ids.len;
            if (std.mem.indexOfScalarPos(u32, ids[0..turn_limit], scan + 1, think_close)) |close_idx| {
                has_span = true;
                scan = close_idx + 1;
                continue;
            }
            scan = turn_limit;
            continue;
        }
        scan += 1;
    }
    if (!has_span) return null;

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, ids.len);
    var i: usize = 0;
    while (i < ids.len) {
        const is_open = ids[i] == think_open and (assistant_tok == 0 or (i > 0 and ids[i - 1] == assistant_tok));
        if (is_open) {
            const turn_limit = if (assistant_tok != 0)
                (std.mem.indexOfScalarPos(u32, ids, i + 1, assistant_tok) orelse ids.len)
            else
                ids.len;
            if (std.mem.indexOfScalarPos(u32, ids[0..turn_limit], i + 1, think_close)) |close_idx| {
                if (keep_close) out.appendAssumeCapacity(think_close);
                i = close_idx + 1;
                continue;
            }
        }
        out.appendAssumeCapacity(ids[i]);
        i += 1;
    }
    if (out.items.len == 0 or out.items.len >= ids.len) {
        out.deinit(a);
        return null;
    }
    return try out.toOwnedSlice(a);
}

/// TF_DSV41_CANON_ALIAS (default off): also find a reply by its text tokenized again, whatever tokens its state is of.
pub fn canonAlias() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_CANON_ALIAS", false);
}

/// One kept state: the slot after `ids` (every row run), and the choice's logits when it ended a prompt.
pub const Entry = struct {
    ids: []u32,
    /// Optional canonical BPE + DSML re-rendered transcript alias (matches Turn 2+ OpenAI client round-trip with `reasoning_content`).
    canon_ids: ?[]u32 = null,
    /// Optional `<think>`-stripped visible-transcript alias (DeepSeek template form, keeping `</think>`).
    alias_ids: ?[]u32 = null,
    /// Optional `<think>...</think>`-stripped visible-transcript alias (generic client form, omitting `</think>`).
    alias_bare_ids: ?[]u32 = null,
    key_tag: u64 = 0,
    adapter_tag: u64 = 0,
    /// each region's window, pool rows, index key rows and carry, in layer order
    bytes: []u8,
    /// the taps ring: position p's row at p % ring rows
    taps: []u16,
    logits: ?[]f32,
    tick: u64 = 0,
    disk_persisted: bool = false,

    pub fn size(e: *const Entry) u64 {
        const canon_b: u64 = if (e.canon_ids) |cn| cn.len * 4 else 0;
        const alias_b: u64 = canon_b + (if (e.alias_ids) |al| al.len * 4 else 0) + (if (e.alias_bare_ids) |ab| ab.len * 4 else 0);
        return e.ids.len * 4 + alias_b + e.bytes.len + e.taps.len * 2 + if (e.logits) |l| l.len * 4 else 0;
    }

    pub fn free(e: *Entry, a: std.mem.Allocator) void {
        a.free(e.ids);
        if (e.canon_ids) |cn| a.free(cn);
        if (e.alias_ids) |al| a.free(al);
        if (e.alias_bare_ids) |ab| a.free(ab);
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
            out[n] = .{ .buf = p, .off = r.pool_off, .len = rows * kv.poolRowBytes(c) };
            out[n + 1] = .{ .buf = r.keys.?, .off = r.keys_off, .len = rows * kv.index_key_bytes };
            n += 2;
        }
        if (r.sink) |sb| {
            out[n] = .{ .buf = sb, .off = 0, .len = sb.length() };
            n += 1;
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
    eos_tok: u32 = 1,
    user_tok: u32 = 0,
    assistant_tok: u32 = 128804,
    think_open: u32 = 128821,
    think_close: u32 = 128822,
    /// The checkpoint's tokenizer for canonical BPE + DSML reply keys (`canonAlias`); null: no such keys.
    tok: ?*const host.tokenizer.Tokenizer = null,
    /// Enable visible-transcript `<think>`-stripped alias keys (`ds4-entrpi #4`, TF_DSV41_THINK_ALIAS, default on).
    think_alias: bool = true,
    max_slice: usize = 32,
    /// Coalesce non-blocking `.sioq-kv` disk saves whose token delta over an already-persisted prefix is `< 128` (`sinter #8`).
    disk_coalesce_tokens: usize = 128,
    disk_coalesced: u64 = 0,

    pub fn openDisk(st: *Store, c: *const Config, identity: u64) void {
        st.eos_tok = c.eos;
        st.user_tok = c.user;
        st.assistant_tok = c.assistant;
        st.think_open = c.think_open;
        st.think_close = c.think_close;
        if (std.c.getenv("TF_DSV41_THINK_ALIAS")) |ta_z| {
            const s = std.mem.trim(u8, std.mem.span(ta_z), " \t\r\n");
            if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) {
                st.think_alias = false;
            }
        }
        if (std.c.getenv("TF_SIOQ_KV_COALESCE_TOKENS")) |ct_z| {
            const s = std.mem.trim(u8, std.mem.span(ct_z), " \t\r\n");
            if (std.fmt.parseInt(usize, s, 10)) |v| st.disk_coalesce_tokens = v else |_| {}
        }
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

    pub fn keyFor(st: *const Store, ids: []const u32, adapter_tag: u64) sioq_kv.Key {
        var weights = st.weights_sha256;
        var abi = st.engine_kv_abi_hash;
        if (adapter_tag != 0) {
            // Mix `adapter_tag` into `weights_sha256` so `.sioq-kv` disk filenames never collide with base
            // (or other adapters/scales), and into `engine_kv_abi_hash` for strict header & ARC tag isolation.
            var wh = std.crypto.hash.sha2.Sha256.init(.{});
            wh.update("dsv41-lora-kv-weights\x00");
            wh.update(&st.weights_sha256);
            wh.update(std.mem.asBytes(&adapter_tag));
            wh.final(&weights);

            var ah = std.hash.XxHash64.init(0xD541_10DA_0008_0001);
            ah.update(std.mem.asBytes(&st.engine_kv_abi_hash));
            ah.update(std.mem.asBytes(&adapter_tag));
            abi = ah.final();
        }
        return .{
            .weights_sha256 = weights,
            .kv_profile_crc32c = st.kv_profile_crc32c,
            .engine_kv_abi_hash = abi,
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

    /// Result of a prompt cache lookup: either an exact prefix match, a Tier-1 LCP slice, or a `<think>`-stripped visible-transcript alias.
    pub const Hit = struct {
        entry: *Entry,
        /// Matched prefix length in the caller's `ids`.
        len: usize,
        /// Restored KV position length (`len` for raw/LCP hits; `entry.ids.len` for visible-transcript alias hits).
        kv_len: usize = 0,
        exact: bool,
        aliased: bool = false,
    };

    fn commonPrefix(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        while (i < n and a[i] == b[i]) : (i += 1) {}
        return i;
    }

    pub fn hitBetter(cand: Hit, cur: ?Hit) bool {
        const prev = cur orelse return true;
        if (cand.len != prev.len) return cand.len > prev.len;
        if (cand.aliased != prev.aliased) return !cand.aliased;
        if (cand.exact != prev.exact) return cand.exact;
        return false;
    }

    /// The longest cached prefix of `ids` under `adapter_tag` (0 = base, non-zero = LoRA):
    /// exact entry match, Tier-1 bounded even-L LCP slice within `max_slice` (32 tokens) of an entry's end
    /// (0 extra RAM, memcmp == 0), or `<think>`-stripped visible-transcript alias (`ds4-entrpi #4`).
    /// On RAM miss, checks the decoupled `.sioq-kv` NVMe tier and promotes cold hits.
    pub fn best(st: *Store, ids: []const u32, adapter_tag: u64) ?Hit {
        return st.bestOf(ids, adapter_tag, st.think_alias);
    }

    /// As `best`; without `aliases` only states of the prompt's own tokens.
    pub fn bestOf(st: *Store, ids: []const u32, adapter_tag: u64, aliases: bool) ?Hit {
        var out: ?Hit = null;
        for (st.entries.items) |e| {
            if (e.adapter_tag != adapter_tag) continue;
            const lcp = commonPrefix(e.ids, ids);
            if (lcp == e.ids.len) {
                if (e.ids.len == ids.len and e.logits == null) continue;
                const cand = Hit{ .entry = e, .len = e.ids.len, .kv_len = e.ids.len, .exact = true, .aliased = false };
                if (hitBetter(cand, out)) out = cand;
            } else if (ids.len > 1 and st.max_slice > 0) {
                // Tier-1 0-RAM memcmp==0 LCP rewind: even L <= min(lcp, ids.len - 1) within window ring slack (<= 32 tokens)
                const max_l = @min(lcp, ids.len - 1);
                const l_even = max_l & ~@as(usize, 1);
                if (l_even >= 2 and e.ids.len > l_even and (e.ids.len - l_even) <= st.max_slice) {
                    const cand = Hit{ .entry = e, .len = l_even, .kv_len = l_even, .exact = false, .aliased = false };
                    if (hitBetter(cand, out)) out = cand;
                }
            }
            if (aliases) {
                inline for (.{ e.canon_ids, e.alias_ids, e.alias_bare_ids }) |maybe_alias| {
                    if (maybe_alias) |al| {
                        if (al.len <= ids.len and commonPrefix(al, ids) == al.len) {
                            if (al.len < ids.len or e.logits != null) {
                                const cand = Hit{ .entry = e, .len = al.len, .kv_len = e.ids.len, .exact = true, .aliased = true };
                                if (hitBetter(cand, out)) out = cand;
                            }
                        }
                    }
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
        if (st.tryLoadDisk(disk, ids, true, adapter_tag)) |e| return .{ .entry = e, .len = e.ids.len, .kv_len = e.ids.len, .exact = true };
        if (ids.len >= 2) {
            if (st.tryLoadDisk(disk, ids[0 .. ids.len - 1], false, adapter_tag)) |e| return .{ .entry = e, .len = e.ids.len, .kv_len = e.ids.len, .exact = true };
        }
        if (ids.len >= 3) {
            if (st.tryLoadDisk(disk, ids[0 .. ids.len - 2], false, adapter_tag)) |e| return .{ .entry = e, .len = e.ids.len, .kv_len = e.ids.len, .exact = true };
        }
        if (st.user_tok != 0) {
            if (std.mem.indexOfScalar(u32, ids, st.user_tok)) |u| {
                if (u >= 64 and u < ids.len) {
                    if (st.tryLoadDisk(disk, ids[0..u], false, adapter_tag)) |e| return .{ .entry = e, .len = e.ids.len, .kv_len = e.ids.len, .exact = true };
                }
            }
        }
        // Probe longest aligned prefix cuts descending
        var cut: usize = (ids.len - 1) & ~@as(usize, 255);
        while (cut >= 256) : (cut -|= 256) {
            if (st.tryLoadDisk(disk, ids[0..cut], false, adapter_tag)) |e| return .{ .entry = e, .len = e.ids.len, .kv_len = e.ids.len, .exact = true };
            if (cut > 4096) cut &= ~@as(usize, 1023);
        }
        return null;
    }

    fn tryLoadDisk(st: *Store, disk: *sioq_kv.DiskStore, prefix: []const u32, need_logits: bool, adapter_tag: u64) ?*Entry {
        const key = st.keyFor(prefix, adapter_tag);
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
        e.* = .{ .ids = ids_copy, .key_tag = tag, .adapter_tag = adapter_tag, .bytes = bytes_copy, .taps = taps_copy, .logits = logits_copy, .tick = st.tick, .disk_persisted = true };
        if (st.think_alias) {
            e.canon_ids = st.canonicalizeAssistantSpans(st.a, e.ids) catch null;
            const src_ids = e.canon_ids orelse e.ids;
            e.alias_ids = stripAssistantThinkingSpans(st.a, src_ids, st.assistant_tok, st.think_open, st.think_close, true) catch null;
            e.alias_bare_ids = stripAssistantThinkingSpans(st.a, src_ids, st.assistant_tok, st.think_open, st.think_close, false) catch null;
        }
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

    /// Returns true when persisting `e` to `.sioq-kv` disk should be coalesced (`sinter #8`):
    /// - `< disk_coalesce_tokens` (128) turn-only entries (no logits) stay RAM-only, and
    /// - incremental saves within `< disk_coalesce_tokens` of an already-persisted prefix under the
    ///   EXACT SAME `adapter_tag` (and not upgrading logits on the same entry) are skipped.
    fn shouldCoalesceDisk(st: *const Store, e: *const Entry, logits_upgrade: bool) bool {
        const min_delta = st.disk_coalesce_tokens;
        if (min_delta == 0 or logits_upgrade) return false;
        if (e.logits == null and e.ids.len < min_delta) return true;
        for (st.entries.items) |prev| {
            if (prev == e or !prev.disk_persisted or prev.adapter_tag != e.adapter_tag) continue;
            if (prev.ids.len <= e.ids.len and (e.ids.len - prev.ids.len) < min_delta) {
                if (commonPrefix(prev.ids, e.ids) == prev.ids.len) {
                    if (prev.ids.len == e.ids.len and prev.logits == null and e.logits != null) continue;
                    return true;
                }
            }
        }
        return false;
    }

    fn persistAsync(st: *Store, e: *Entry, logits_upgrade: bool) void {
        const disk = st.disk orelse return;
        if (st.shouldCoalesceDisk(e, logits_upgrade)) {
            st.disk_coalesced += 1;
            return;
        }
        const l_len: usize = if (e.logits) |l| l.len else 0;
        const total = @sizeOf(PayloadHead) + e.bytes.len + e.taps.len * 2 + l_len * 4;
        const buf = disk.gpa.alloc(u8, total) catch return;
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
        // Zero-copy handoff to background writer thread (0 ms decode stall).
        disk.writeAsyncOwned(st.keyFor(e.ids, e.adapter_tag), @intCast(e.ids.len), flags, buf);
        e.disk_persisted = true;
    }

    /// The slot's state after `ids` kept under `adapter_tag` (ARC RAM eviction + async `.sioq-kv` NVMe write);
    /// one entry per distinct `(adapter_tag, ids)` pair.
    pub fn save(st: *Store, c: *const Config, slot: *const kv.Slot, ids: []const u32, ring: []const u16, logits: ?[]const f32, adapter_tag: u64) !void {
        if (!st.on() or ids.len == 0) return;
        var buf: [4 * 64]Run = undefined;
        const rs = runs(c, slot, ids.len, &buf);
        var total: usize = 0;
        for (rs) |r| total += r.len;
        const raw = try st.a.alloc(u8, total);
        errdefer st.a.free(raw);
        var at: usize = 0;
        for (rs) |r| {
            @memcpy(raw[at..][0..r.len], r.bytes());
            at += r.len;
        }
        try st.saveOwnedBytes(ids, raw, ring, logits, adapter_tag);
    }

    /// Builds the canonical OpenAI round-trip token sequence for `ids` by running `tools.parse` +
    /// `template.renderProvenance` + `Tokenizer.encodeMasked` on each generated `<｜Assistant｜>` span.
    /// Reconciles non-canonical BPE splits inside Soft Thinking `<think>`, provenance-masked added tokens
    /// inside `reasoning_content`, and DSML `<｜DSML｜function_calls>` -> `<｜DSML｜ calls>` normalization.
    /// Returns `null` when `ids` has no generated assistant reply or is already canonical (0 extra RAM), or a reply's calls are not whole.
    pub fn canonicalizeAssistantSpans(st: *const Store, a: std.mem.Allocator, ids: []const u32) !?[]u32 {
        const tok = st.tok orelse return null;
        if (st.assistant_tok == 0 or ids.len < 3) return null;
        var has_gen_turn = false;
        var scan: usize = 0;
        while (std.mem.indexOfScalarPos(u32, ids, scan, st.assistant_tok)) |a_pos| {
            var end = a_pos + 1;
            while (end < ids.len and ids[end] != st.eos_tok and ids[end] != st.user_tok and ids[end] != st.assistant_tok) : (end += 1) {}
            const span = ids[a_pos + 1 .. end];
            if (span.len > @intFromBool(st.opensReply(span))) {
                has_gen_turn = true;
                break;
            }
            scan = end;
        }
        if (!has_gen_turn) return null;

        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const sa = arena.allocator();

        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        try out.ensureTotalCapacity(a, ids.len + 16);

        const dummy_tools: host.serve.tools.Tools = .{ .names = &.{""}, .props = &.{null}, .unknown_calls = true };
        var i: usize = 0;
        while (i < ids.len) {
            if (ids[i] != st.assistant_tok) {
                try out.append(a, ids[i]);
                i += 1;
                continue;
            }
            try out.append(a, st.assistant_tok);
            var end = i + 1;
            while (end < ids.len and ids[end] != st.eos_tok and ids[end] != st.user_tok and ids[end] != st.assistant_tok) : (end += 1) {}
            const span = ids[i + 1 .. end];
            const opened = @intFromBool(st.opensReply(span));
            if (span.len == opened) {
                try out.appendSlice(a, span);
                i = end;
                continue;
            }

            const started_with_think = (span[0] == st.think_open);
            const body_ids = span[opened..]; // the template writes a turn's opening `<think>` or `</think>` itself
            const gen_text = tok.decode(sa, body_ids, false) catch return null;
            const has_think_end = std.mem.indexOf(u8, gen_text, host.serve.tools.THINK_END) != null;
            const rep = try host.serve.tools.parse(sa, gen_text, started_with_think, dummy_tools, .{});
            if (!host.serve.tools.wholeCalls(gen_text, rep)) return null;

            const msg_obj = try host.json.newObject(sa);
            try msg_obj.put(sa, "role", .{ .string = "assistant" });
            try msg_obj.put(sa, "content", if (rep.content.len > 0) .{ .string = rep.content } else .null);
            if (started_with_think and (rep.reasoning.len > 0 or has_think_end)) {
                try msg_obj.put(sa, "reasoning_content", .{ .string = rep.reasoning });
            } else {
                try msg_obj.put(sa, "reasoning_content", .null);
            }
            if (rep.calls.len > 0) {
                const calls_arr = try sa.alloc(host.json.Value, rep.calls.len);
                for (rep.calls, 0..) |*call, ci| {
                    const fn_obj = try host.json.newObject(sa);
                    try fn_obj.put(sa, "name", .{ .string = call.name });
                    try fn_obj.put(sa, "arguments", .{ .string = try call.arguments(sa) });
                    const c_obj = try host.json.newObject(sa);
                    try c_obj.put(sa, "id", .{ .string = call.id });
                    try c_obj.put(sa, "type", .{ .string = "function" });
                    try c_obj.put(sa, "function", .{ .object = fn_obj });
                    calls_arr[ci] = .{ .object = c_obj };
                }
                try msg_obj.put(sa, "tool_calls", .{ .array = calls_arr });
            }
            const msgs_arr = try sa.alloc(host.json.Value, 1);
            msgs_arr[0] = .{ .object = msg_obj };
            var prob: host.serve.template.Problem = .{};
            const rendered = host.serve.template.renderProvenance(
                sa,
                .{ .array = msgs_arr },
                .{ .thinking = started_with_think, .drop_thinking = false, .add_generation_prompt = false },
                &prob,
            ) catch return null;
            const enc = tok.encodeMasked(sa, rendered.text, rendered.spans) catch return null;
            const a_off = std.mem.indexOfScalar(u32, enc, st.assistant_tok) orelse return null;
            var end_off = enc.len;
            if (end_off > a_off + 1 and enc[end_off - 1] == st.eos_tok) end_off -= 1;
            if (started_with_think and !has_think_end and rep.calls.len == 0 and end_off > a_off + 1 and enc[end_off - 1] == st.think_close) {
                end_off -= 1;
            }
            try out.appendSlice(a, enc[a_off + 1 .. end_off]);
            i = end;
        }
        if (std.mem.eql(u32, out.items, ids)) return null;
        return try out.toOwnedSlice(a);
    }

    /// The turn starts with the tag the template puts after `<｜Assistant｜>`: `<think>`, or `</think>` without thinking.
    fn opensReply(st: *const Store, span: []const u32) bool {
        return span.len > 0 and (span[0] == st.think_open or span[0] == st.think_close);
    }

    pub fn saveOwnedBytes(st: *Store, ids: []const u32, bytes_owned: []u8, ring: []const u16, logits: ?[]const f32, adapter_tag: u64) !void {
        if (!st.on() or ids.len == 0) {
            st.a.free(bytes_owned);
            return;
        }
        if (st.arc == null) st.arc = sioq_kv.ArcPolicy.init(st.a, st.cap);
        st.tick += 1;
        for (st.entries.items) |e| if (e.adapter_tag == adapter_tag and std.mem.eql(u32, e.ids, ids)) {
            st.a.free(bytes_owned);
            e.tick = st.tick;
            if (st.arc) |*arc| arc.onHit(e.key_tag);
            if (e.logits != null or logits == null) return;
            e.logits = try st.a.dupe(f32, logits.?);
            st.held += logits.?.len * 4;
            st.persistAsync(e, true);
            return;
        };
        const canon_ids: ?[]u32 = if (st.think_alias) (st.canonicalizeAssistantSpans(st.a, ids) catch null) else null;
        errdefer if (canon_ids) |cn| st.a.free(cn);
        const alias_src = canon_ids orelse ids;
        const alias_ids: ?[]u32 = if (st.think_alias) try stripAssistantThinkingSpans(st.a, alias_src, st.assistant_tok, st.think_open, st.think_close, true) else null;
        errdefer if (alias_ids) |al| st.a.free(al);
        const alias_bare_ids: ?[]u32 = if (st.think_alias) try stripAssistantThinkingSpans(st.a, alias_src, st.assistant_tok, st.think_open, st.think_close, false) else null;
        errdefer if (alias_bare_ids) |ab| st.a.free(ab);
        const canon_bytes: u64 = if (canon_ids) |cn| cn.len * 4 else 0;
        const alias_bytes: u64 = canon_bytes + (if (alias_ids) |al| al.len * 4 else 0) + (if (alias_bare_ids) |ab| ab.len * 4 else 0);
        const size = ids.len * 4 + alias_bytes + bytes_owned.len + ring.len * 2 + if (logits) |l| l.len * 4 else 0;
        if (size > st.cap) {
            if (canon_ids) |cn| st.a.free(cn);
            if (alias_ids) |al| st.a.free(al);
            if (alias_bare_ids) |ab| st.a.free(ab);
            st.a.free(bytes_owned);
            return;
        }
        const key = st.keyFor(ids, adapter_tag);
        const tag = key.tag64();
        const in_b2 = if (st.arc) |*arc| arc.prepareInsert(tag).in_b2 else false;
        while (st.held + size > st.cap and st.entries.items.len > 0) st.evict(in_b2);
        const e = try st.a.create(Entry);
        errdefer st.a.destroy(e);
        errdefer st.a.free(bytes_owned);
        e.* = .{
            .ids = try st.a.dupe(u32, ids),
            .canon_ids = canon_ids,
            .alias_ids = alias_ids,
            .alias_bare_ids = alias_bare_ids,
            .key_tag = tag,
            .adapter_tag = adapter_tag,
            .bytes = bytes_owned,
            .taps = undefined,
            .logits = null,
            .tick = st.tick,
        };
        errdefer st.a.free(e.ids);
        e.taps = try st.a.dupe(u16, ring);
        errdefer st.a.free(e.taps);
        if (logits) |l| e.logits = try st.a.dupe(f32, l);
        try st.entries.append(st.a, e);
        st.held += e.size();
        if (st.arc) |*arc| arc.recordInsert(tag, e.size());
        st.persistAsync(e, false);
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
                const prow = kv.poolRowBytes(c);
                const p_saved = saved_rows * prow;
                const p_keep = keep_rows * prow;
                const p_hi = hi_rows * prow;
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
            if (r.sink) |sb| {
                const slen = sb.length();
                const ratio = c.compressRatio(layer);
                const keep_sink: usize = @min(@as(usize, @intCast(slice_len / ratio)), kv.q5_sink_rows) * c.head_dim * 2;
                const s_dst = sb.contents()[0..slen];
                if (keep_sink > 0) @memcpy(s_dst[0..keep_sink], e.bytes[at..][0..keep_sink]);
                if (slen > keep_sink) @memset(s_dst[keep_sink..slen], 0);
                at += slen;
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

/// In-flight shared-prefix waiter coalescer (`sfnx #28`, `voltasm #18`, `omlx #6465`).
/// Tracks active cold prefills strictly partitioned by `adapter_tag` (0 = base, non-zero = LoRA)
/// so concurrent requests sharing a `>= min_shared`-token prefix wait for the donor to publish
/// its prefix snapshot instead of redundantly prefilling identical prefixes in parallel.
pub const InflightCoalescer = struct {
    pub const Donor = struct {
        key: u64,
        adapter_tag: u64,
        prefix: []u32,
        started_s: f64,
        published: bool = false,
    };

    pub const Match = struct {
        donor_key: u64,
        shared_tokens: usize,
    };

    donors: std.ArrayList(Donor) = .empty,
    min_shared: usize = 256,
    max_wait_s: f64 = 30.0,
    coalesced_waits: u64 = 0,

    pub fn deinit(c: *InflightCoalescer, a: std.mem.Allocator) void {
        for (c.donors.items) |d| a.free(d.prefix);
        c.donors.deinit(a);
    }

    pub fn register(c: *InflightCoalescer, a: std.mem.Allocator, key: u64, adapter_tag: u64, ids: []const u32, now_s: f64) !void {
        if (c.min_shared == 0 or ids.len < c.min_shared) return;
        c.unregister(a, key);
        const cap_len = @min(ids.len, 16384);
        const copy = try a.dupe(u32, ids[0..cap_len]);
        errdefer a.free(copy);
        try c.donors.append(a, .{
            .key = key,
            .adapter_tag = adapter_tag,
            .prefix = copy,
            .started_s = now_s,
            .published = false,
        });
    }

    pub fn markPublished(c: *InflightCoalescer, key: u64) void {
        for (c.donors.items) |*d| if (d.key == key) {
            d.published = true;
            return;
        };
    }

    pub fn unregister(c: *InflightCoalescer, a: std.mem.Allocator, key: u64) void {
        for (c.donors.items, 0..) |d, i| if (d.key == key) {
            a.free(d.prefix);
            _ = c.donors.swapRemove(i);
            return;
        };
    }

    /// Returns the active unpublished donor to coalesce behind if one shares `>= min_shared` exact tokens
    /// strictly longer than `cached_len` under the exact same `adapter_tag` and within `max_wait_s`.
    pub fn findDonor(
        c: *InflightCoalescer,
        waiter_key: u64,
        adapter_tag: u64,
        ids: []const u32,
        cached_len: usize,
        now_s: f64,
    ) ?Match {
        if (c.min_shared == 0 or ids.len < c.min_shared) return null;
        var best_match: ?Match = null;
        for (c.donors.items) |d| {
            if (d.published or d.key == waiter_key) continue;
            if (d.adapter_tag != adapter_tag) continue;
            if (now_s - d.started_s > c.max_wait_s) continue;
            const lcp = Store.commonPrefix(d.prefix, ids);
            if (lcp < c.min_shared or lcp <= cached_len) continue;
            if (best_match == null or lcp > best_match.?.shared_tokens) {
                best_match = .{ .donor_key = d.key, .shared_tokens = lcp };
            }
        }
        if (best_match != null) c.coalesced_waits += 1;
        return best_match;
    }
};

test "metal snapshots: adapter_tag isolates RAM exact hits, Tier-1 LCP rewinds, and .sioq-kv disk roundtrip" {
    const t = std.testing;
    const a = t.allocator;
    const cfg: Config = .{};

    var st: Store = .{ .a = a, .cap = 1 << 20 };
    defer st.deinit();
    // Initialize deterministic ABI fields without env-driven disk open.
    st.user_tok = cfg.user;
    st.max_slice = 32;
    st.weights_sha256 = @splat(0x42);
    st.kv_profile_crc32c = 0x12345678;
    st.engine_kv_abi_hash = 0xD541_A810_0008_0001;
    st.tokenizer_template_hash = 0x706B_0008;

    const prompt = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120 };
    const base_bytes = [_]u8{ 0x11, 0x22, 0x33, 0x44 };
    const lora_bytes = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD };
    const base_taps = [_]u16{ 1, 2 };
    const lora_taps = [_]u16{ 9, 8 };
    const base_logits = [_]f32{ 1.0, 2.0 };
    const lora_logits = [_]f32{ -3.5, 4.25 };

    // Key compatibility: adapter_tag=0 leaves weights_sha256 and engine_kv_abi_hash untouched;
    // non-zero tags produce distinct keys, tag64s, and .sioq-kv disk filenames.
    const k_base = st.keyFor(&prompt, 0);
    const k_lora_a = st.keyFor(&prompt, 0xABCD);
    const k_lora_b = st.keyFor(&prompt, 0x1234);
    try t.expectEqualSlices(u8, &st.weights_sha256, &k_base.weights_sha256);
    try t.expectEqual(st.engine_kv_abi_hash, k_base.engine_kv_abi_hash);
    try t.expect(!k_base.eql(k_lora_a));
    try t.expect(!k_lora_a.eql(k_lora_b));
    try t.expect(k_base.tag64() != k_lora_a.tag64());
    var nb_base: [128]u8 = undefined;
    var nb_lora: [128]u8 = undefined;
    try t.expect(!std.mem.eql(u8, try k_base.fileName(&nb_base), try k_lora_a.fileName(&nb_lora)));

    // Save identical token sequence under base (0) and LoRA (0xABCD) with distinct KV/logits.
    try st.saveOwnedBytes(&prompt, try a.dupe(u8, &base_bytes), &base_taps, &base_logits, 0);
    try st.saveOwnedBytes(&prompt, try a.dupe(u8, &lora_bytes), &lora_taps, &lora_logits, 0xABCD);
    try t.expectEqual(@as(usize, 2), st.entries.items.len);

    // Exact lookup returns the matching tag's bytes & logits; unknown tag misses.
    const h_base = st.best(&prompt, 0).?;
    try t.expect(h_base.exact);
    try t.expectEqual(prompt.len, h_base.len);
    try t.expectEqualSlices(u8, &base_bytes, h_base.entry.bytes);
    try t.expectEqualSlices(f32, &base_logits, h_base.entry.logits.?);

    const h_lora = st.best(&prompt, 0xABCD).?;
    try t.expect(h_lora.exact);
    try t.expectEqual(prompt.len, h_lora.len);
    try t.expectEqualSlices(u8, &lora_bytes, h_lora.entry.bytes);
    try t.expectEqualSlices(f32, &lora_logits, h_lora.entry.logits.?);

    try t.expectEqual(@as(?Store.Hit, null), st.best(&prompt, 0x1234));

    // Tier-1 LCP rewind must never cross adapter tags.
    var alt_lora = prompt;
    alt_lora[10] = 999; // shares 10 tokens with `prompt` (even LCP = 10, slack = 2 <= 32)
    // Save a LoRA-only longer prompt under 0xBEEF and verify base (0) cannot LCP-rewind onto it.
    const lora_only = [_]u32{ 500, 501, 502, 503, 504, 505, 506, 507, 508, 509 };
    const lora_only_query = [_]u32{ 500, 501, 502, 503, 504, 505, 506, 507, 777, 888 };
    try st.saveOwnedBytes(&lora_only, try a.dupe(u8, &lora_bytes), &lora_taps, &lora_logits, 0xBEEF);
    try t.expectEqual(@as(?Store.Hit, null), st.best(&lora_only_query, 0));
    try t.expectEqual(@as(?Store.Hit, null), st.best(&lora_only_query, 0xABCD));
    const lcp_hit = st.best(&lora_only_query, 0xBEEF).?;
    try t.expect(!lcp_hit.exact);
    try t.expectEqual(@as(usize, 8), lcp_hit.len);
    try t.expectEqualSlices(u8, &lora_bytes, lcp_hit.entry.bytes);

    // Also verify LCP hit on shared prompt returns each tag's own entry.
    const lcp_base = st.best(&alt_lora, 0).?;
    try t.expect(!lcp_base.exact and lcp_base.len == 10);
    try t.expectEqualSlices(u8, &base_bytes, lcp_base.entry.bytes);
    const lcp_lora = st.best(&alt_lora, 0xABCD).?;
    try t.expect(!lcp_lora.exact and lcp_lora.len == 10);
    try t.expectEqualSlices(u8, &lora_bytes, lcp_lora.entry.bytes);

    // .sioq-kv disk persistence roundtrip & cross-tag rejection on cold restart.
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const disk_dir_len = try tmp_dir.dir.realPath(t.io, &path_buf);
    const disk_dir = path_buf[0..disk_dir_len];

    {
        var writer: Store = .{ .a = a, .cap = 1 << 20 };
        defer writer.deinit();
        writer.weights_sha256 = st.weights_sha256;
        writer.kv_profile_crc32c = st.kv_profile_crc32c;
        writer.engine_kv_abi_hash = st.engine_kv_abi_hash;
        writer.tokenizer_template_hash = st.tokenizer_template_hash;
        writer.disk = try sioq_kv.DiskStore.init(a, disk_dir, 64 << 20, false);

        try writer.saveOwnedBytes(&prompt, try a.dupe(u8, &base_bytes), &base_taps, &base_logits, 0);
        try writer.saveOwnedBytes(&prompt, try a.dupe(u8, &lora_bytes), &lora_taps, &lora_logits, 0xABCD);
        writer.disk.?.flush();
    }

    {
        var reader: Store = .{ .a = a, .cap = 1 << 20 };
        defer reader.deinit();
        reader.weights_sha256 = st.weights_sha256;
        reader.kv_profile_crc32c = st.kv_profile_crc32c;
        reader.engine_kv_abi_hash = st.engine_kv_abi_hash;
        reader.tokenizer_template_hash = st.tokenizer_template_hash;
        reader.disk = try sioq_kv.DiskStore.init(a, disk_dir, 64 << 20, false);

        // Cold reload of unrelated tag must miss and not disturb stored files.
        try t.expectEqual(@as(?Store.Hit, null), reader.best(&prompt, 0x1234));

        // Cold reload of LoRA tag restores LoRA payload.
        const r_lora = reader.best(&prompt, 0xABCD).?;
        try t.expect(r_lora.exact and r_lora.entry.adapter_tag == 0xABCD);
        try t.expectEqualSlices(u8, &lora_bytes, r_lora.entry.bytes);
        try t.expectEqualSlices(f32, &lora_logits, r_lora.entry.logits.?);

        // Cold reload of base tag restores base payload intact (never overwritten or unlinked by LoRA).
        const r_base = reader.best(&prompt, 0).?;
        try t.expect(r_base.exact and r_base.entry.adapter_tag == 0);
        try t.expectEqualSlices(u8, &base_bytes, r_base.entry.bytes);
        try t.expectEqualSlices(f32, &base_logits, r_base.entry.logits.?);
    }
}

test "P9 metal snapshots: <think> visible-transcript alias keys, <128-tok disk coalescing, and in-flight coalescer preserve LoRA isolation" {
    const t = std.testing;
    const a = t.allocator;

    const think_open: u32 = 128821;
    const think_close: u32 = 128822;
    const asst: u32 = 128804;
    const user: u32 = 128803;

    // 1. stripThinkingSpans: both DeepSeek template form (keep_close=true) and generic form (keep_close=false)
    const turn1_raw = [_]u32{ 10, 20, 30, asst, think_open, 500, 501, 502, think_close, 60, 61, 62 };
    const kept_close = (try stripThinkingSpans(a, &turn1_raw, think_open, think_close, true)).?;
    defer a.free(kept_close);
    try t.expectEqualSlices(u32, &[_]u32{ 10, 20, 30, asst, think_close, 60, 61, 62 }, kept_close);

    const bare = (try stripThinkingSpans(a, &turn1_raw, think_open, think_close, false)).?;
    defer a.free(bare);
    try t.expectEqualSlices(u32, &[_]u32{ 10, 20, 30, asst, 60, 61, 62 }, bare);

    // Unclosed <think> returns null (zero allocation)
    const unclosed = [_]u32{ 10, 20, asst, think_open, 500, 501 };
    try t.expectEqual(@as(?[]u32, null), try stripThinkingSpans(a, &unclosed, think_open, think_close, true));

    // 2. Visible-transcript alias lookup & strict adapter_tag isolation
    var st: Store = .{ .a = a, .cap = 1 << 20 };
    defer st.deinit();
    st.think_open = think_open;
    st.think_close = think_close;
    st.max_slice = 32;

    const base_kv = [_]u8{ 0x10, 0x20, 0x30, 0x40 };
    const lora_kv = [_]u8{ 0xA0, 0xB0, 0xC0, 0xD0 };
    const taps = [_]u16{ 1, 2 };
    try st.saveOwnedBytes(&turn1_raw, try a.dupe(u8, &base_kv), &taps, null, 0);
    try st.saveOwnedBytes(&turn1_raw, try a.dupe(u8, &lora_kv), &taps, null, 0xCAFE);

    // Turn-2 prompt strips <think>...</think> (DeepSeek template form: keeps </think>) + appends new user turn
    const turn2_tmpl = [_]u32{ 10, 20, 30, asst, think_close, 60, 61, 62, user, 70, 71 };
    const hit_base = st.best(&turn2_tmpl, 0).?;
    try t.expect(hit_base.aliased and hit_base.exact);
    try t.expectEqual(kept_close.len, hit_base.len);
    try t.expectEqual(turn1_raw.len, hit_base.kv_len);
    try t.expectEqualSlices(u8, &base_kv, hit_base.entry.bytes);

    // LoRA tag 0xCAFE hits its own aliased KV, while unrelated tag 0xBEEF misses completely!
    const hit_lora = st.best(&turn2_tmpl, 0xCAFE).?;
    try t.expect(hit_lora.aliased and hit_lora.entry.adapter_tag == 0xCAFE);
    try t.expectEqualSlices(u8, &lora_kv, hit_lora.entry.bytes);
    try t.expectEqual(@as(?Store.Hit, null), st.best(&turn2_tmpl, 0xBEEF));

    // Generic OpenAI client stripping both <think> and </think> also hits!
    const turn2_bare = [_]u32{ 10, 20, 30, asst, 60, 61, 62, user, 70, 71 };
    const hit_bare = st.best(&turn2_bare, 0).?;
    try t.expect(hit_bare.aliased and hit_bare.len == bare.len and hit_bare.kv_len == turn1_raw.len);

    // Raw exact match still takes precedence over alias when full raw tokens are sent
    const turn2_raw = [_]u32{ 10, 20, 30, asst, think_open, 500, 501, 502, think_close, 60, 61, 62, user, 70 };
    const hit_raw = st.best(&turn2_raw, 0).?;
    try t.expect(!hit_raw.aliased and hit_raw.len == turn1_raw.len and hit_raw.kv_len == turn1_raw.len);

    // 3. Async .sioq-kv disk save coalescing (<128-tok) with LoRA isolation
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const disk_dir = path_buf[0..try tmp_dir.dir.realPath(t.io, &path_buf)];

    var dst: Store = .{ .a = a, .cap = 1 << 20 };
    defer dst.deinit();
    dst.weights_sha256 = @splat(0x55);
    dst.kv_profile_crc32c = 0x11223344;
    dst.engine_kv_abi_hash = 0xD541_A810_0008_0001;
    dst.tokenizer_template_hash = 0x706B_0008;
    dst.disk_coalesce_tokens = 128;
    dst.disk = try sioq_kv.DiskStore.init(a, disk_dir, 64 << 20, false);

    var tok_buf: [400]u32 = undefined;
    for (&tok_buf, 0..) |*tok, i| tok.* = @intCast(100 + i);

    // <128-tok turn-only save (logits == null) is coalesced (RAM-only, 0 disk writes)
    try dst.saveOwnedBytes(tok_buf[0..64], try a.dupe(u8, &base_kv), &taps, null, 0);
    dst.disk.?.flush();
    try t.expectEqual(@as(u64, 0), dst.disk.?.stats.writes_done);
    try t.expectEqual(@as(u64, 1), dst.disk_coalesced);

    // >=128-tok save persists asynchronously to disk
    try dst.saveOwnedBytes(tok_buf[0..160], try a.dupe(u8, &base_kv), &taps, null, 0);
    dst.disk.?.flush();
    try t.expectEqual(@as(u64, 1), dst.disk.?.stats.writes_done);

    // Incremental save +64 tokens (<128 delta) under same adapter_tag=0 coalesces!
    try dst.saveOwnedBytes(tok_buf[0..224], try a.dupe(u8, &base_kv), &taps, null, 0);
    dst.disk.?.flush();
    try t.expectEqual(@as(u64, 1), dst.disk.?.stats.writes_done);
    try t.expectEqual(@as(u64, 2), dst.disk_coalesced);

    // Same 224-token prefix under LoRA adapter_tag=0xCAFE MUST NOT coalesce against base!
    try dst.saveOwnedBytes(tok_buf[0..224], try a.dupe(u8, &lora_kv), &taps, null, 0xCAFE);
    dst.disk.?.flush();
    try t.expectEqual(@as(u64, 2), dst.disk.?.stats.writes_done);

    // Incremental save +128 tokens (>=128 delta) under base persists!
    try dst.saveOwnedBytes(tok_buf[0..288], try a.dupe(u8, &base_kv), &taps, null, 0);
    dst.disk.?.flush();
    try t.expectEqual(@as(u64, 3), dst.disk.?.stats.writes_done);

    // 4. In-flight shared-prefix waiter coalescer with LoRA isolation & timeout
    var coal: InflightCoalescer = .{ .min_shared = 64, .max_wait_s = 10.0 };
    defer coal.deinit(a);
    try coal.register(a, 1, 0, tok_buf[0..300], 100.0);

    // Waiter 2 sharing 300 tokens under base (tag=0) coalesces behind donor 1
    const m1 = coal.findDonor(2, 0, tok_buf[0..350], 0, 102.0).?;
    try t.expectEqual(@as(u64, 1), m1.donor_key);
    try t.expectEqual(@as(usize, 300), m1.shared_tokens);

    // Waiter 3 under LoRA (tag=0xCAFE) MUST NOT coalesce behind base donor 1!
    try t.expectEqual(@as(?InflightCoalescer.Match, null), coal.findDonor(3, 0xCAFE, tok_buf[0..350], 0, 102.0));

    // Donor itself never waits on itself; already-cached >= shared skips wait
    try t.expectEqual(@as(?InflightCoalescer.Match, null), coal.findDonor(1, 0, tok_buf[0..350], 0, 102.0));
    try t.expectEqual(@as(?InflightCoalescer.Match, null), coal.findDonor(2, 0, tok_buf[0..350], 300, 102.0));

    // Past max_wait_s timeout -> deadlock-free bypass
    try t.expectEqual(@as(?InflightCoalescer.Match, null), coal.findDonor(2, 0, tok_buf[0..350], 0, 115.0));

    // Once donor publishes snapshot, waiter wakes immediately
    coal.markPublished(1);
    try t.expectEqual(@as(?InflightCoalescer.Match, null), coal.findDonor(2, 0, tok_buf[0..350], 0, 102.0));
}
