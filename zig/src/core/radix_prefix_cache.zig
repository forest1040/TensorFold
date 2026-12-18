//! Token-Block Compressed Radix Prefix Tree with Segmented On-Disk Storage (`siokv_cache.zig`).
//!
//! Indexes fixed-granularity token segments (`segment_tokens = 256` default, configurable for tests)
//! in a path-compressed radix tree:
//! - `longestPrefixMatch(tokens)` runs in `O(L / segment_tokens)` via `O(1)` child edge lookup
//!   with exact token-slice verification (zero hash-collision false positives).
//! - Ref-counted `pinPrefix(...)` / `unpinPrefix(...)` guarantees active serving slots can never be evicted.
//! - Capacity-bounded RAM tier with scan-resistant ARC (`T1`/`T2` + `B1`/`B2`) leaf-first eviction.
//! - When `disk_dir` is configured, evicting a clean unpinned RAM leaf spills its KV payload + token
//!   segment metadata to `<disk_dir>/seg_<seg_hash_hex16>.siokv` (`0600` mode, CRC32C-striped,
//!   `model_hash`-locked via `siokv_cache`) while keeping the lightweight radix node in memory (`.disk`).
//! - On a `.disk` hit, `loadSegment(...)` validates `model_hash` + header CRC32C + all stripe CRC32Cs,
//!   promotes back to RAM, and fails closed (evicts corrupt node and returns `null`, never garbage)
//!   on any corruption or ABI/model mismatch.
//! - `scanDiskDir()` reloads persisted segment index metadata on startup so warm prefix trees
//!   survive server restarts without reading KV payloads into RAM until matched.

const std = @import("std");
const builtin = @import("builtin");
const siokv = @import("siokv_cache.zig");
const loader = @import("sioq_loader.zig");

pub const DEFAULT_SEGMENT_TOKENS: u32 = 256;

const SEG_ENVELOPE_MAGIC: u64 = 0x3130474553584452; // "RDXSEG01" LE
const SEG_ENVELOPE_VERSION: u32 = 1;
const ROOT_ID: NodeId = 0;

const NodeId = u32;

pub const Tier = enum {
    ram,
    disk,
};

const SegState = enum {
    empty,
    ram,
    disk,
};

pub const Error = error{
    InvalidConfig,
    UnalignedPrefix,
    EmptyPrefix,
    PayloadTooLarge,
    CachePinnedFull,
    DiskIoFailed,
    OutOfMemory,
};

pub fn defaultKvProfile() loader.KvProfile {
    @setEvalBranchQuota(20000);
    var p: loader.KvProfile = .{
        .global_k_fmt = 1,
        .global_v_fmt = 1,
        .swa_kv_fmt = 1,
        .flags = 0,
        .auto_q8_ctx_thr = 0,
        .swa_window = 128,
        .profile_crc32c = 0,
    };
    p.profile_crc32c = p.computeCrc();
    return p;
}

pub fn defaultEngineAbiHash() [32]u8 {
    @setEvalBranchQuota(20000);
    var out: [32]u8 = undefined;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sioq-radix-prefix-cache-v1");
    h.final(&out);
    return out;
}

pub const Config = struct {
    segment_tokens: u32 = DEFAULT_SEGMENT_TOKENS,
    ram_cap_bytes: u64 = 4 << 30,
    /// Optional directory for segmented `.siokv` spill files (`null` = pure in-RAM mode).
    disk_dir: ?[]const u8 = null,
    /// Model weight identity bound into `siokv_cache.KvKey.target_weights_sha256`.
    model_hash: [32]u8 = @splat(0),
    /// Engine KV layout ABI hash bound into `siokv_cache.KvKey.engine_kv_abi_hash`.
    engine_kv_abi_hash: [32]u8 = defaultEngineAbiHash(),
    /// Tokenizer template hash bound into `siokv_cache.KvKey.tokenizer_template_hash`.
    tokenizer_template_hash: [32]u8 = @splat(0),
    kv_profile: loader.KvProfile = defaultKvProfile(),
    num_layers: u32 = 1,
    num_kv_heads: u32 = 1,
    head_dim: u32 = 128,
    stripe_bytes: u32 = siokv.KV_STRIPE_BYTES,
};

pub const PrefixMatch = struct {
    matched_tokens: usize,
    segment_ids: []u64,
    tier: Tier,
    ram_segments: usize,
    disk_segments: usize,

    pub fn deinit(self: *PrefixMatch, alloc: std.mem.Allocator) void {
        if (self.segment_ids.len > 0) alloc.free(self.segment_ids);
        self.segment_ids = &.{};
        self.matched_tokens = 0;
        self.ram_segments = 0;
        self.disk_segments = 0;
    }
};

pub const Stats = struct {
    ram_bytes: u64 = 0,
    ram_segments: usize = 0,
    disk_segments: usize = 0,
    nodes: usize = 0,
    splits: u64 = 0,
    spills: u64 = 0,
    disk_reloads: u64 = 0,
    corrupt_evictions: u64 = 0,
    ram_evictions: u64 = 0,
    scan_loaded: u64 = 0,
    scan_rejected: u64 = 0,
};

const SegmentDiskEnvelope = extern struct {
    magic: u64,
    version: u32,
    segment_tokens: u32,
    prefix_depth: u32,
    /// Number of token IDs stored immediately after this header: either `segment_tokens` (incremental)
    /// or `prefix_depth * segment_tokens` (self-contained checkpoint with empty ancestors).
    stored_tokens: u32,
    seg_id: u64,
    parent_seg_id: u64,
    kv_bytes: u64,
};

comptime {
    if (@sizeOf(SegmentDiskEnvelope) != 48) {
        @compileError("SegmentDiskEnvelope must be exact 48 bytes");
    }
}

const SegEntry = struct {
    seg_id: u64,
    parent_seg_id: u64,
    prefix_depth: u32,
    state: SegState = .empty,
    on_disk: bool = false,
    ram_payload: ?[]u8 = null,
    payload_bytes: u64 = 0,
    pin_count: u32 = 0,
    last_access_tick: u64 = 0,
};

const SegLoc = struct {
    node_id: NodeId,
    offset: u32,
};

const Node = struct {
    id: NodeId,
    parent: ?NodeId,
    /// Flattened token IDs for all compressed segments on this edge: `tokens.items.len == segs.items.len * segment_tokens`.
    tokens: std.ArrayListUnmanaged(u32) = .empty,
    /// Compressed sequence of contiguous segments (`len >= 1` for non-root nodes).
    segs: std.ArrayListUnmanaged(SegEntry) = .empty,
    /// Child edges keyed by the first segment's `seg_id` (chained prefix hash).
    children: std.AutoHashMapUnmanaged(u64, NodeId) = .empty,

    fn deinit(self: *Node, alloc: std.mem.Allocator) void {
        for (self.segs.items) |*s| {
            if (s.ram_payload) |p| alloc.free(p);
            s.ram_payload = null;
        }
        self.segs.deinit(alloc);
        self.tokens.deinit(alloc);
        self.children.deinit(alloc);
    }
};

const ArcEntry = struct {
    seg_id: u64,
    bytes: u64,
};

/// Scan-resistant ARC (`T1`/`T2` + `B1`/`B2`) eviction policy that respects leaf-only & pin constraints.
const LeafArc = struct {
    alloc: std.mem.Allocator,
    cap_bytes: u64,
    p_target: u64 = 0,
    t1: std.ArrayListUnmanaged(ArcEntry) = .empty, // index 0 = LRU, tail = MRU
    t2: std.ArrayListUnmanaged(ArcEntry) = .empty,
    b1: std.ArrayListUnmanaged(ArcEntry) = .empty,
    b2: std.ArrayListUnmanaged(ArcEntry) = .empty,
    t1_bytes: u64 = 0,
    t2_bytes: u64 = 0,
    b1_bytes: u64 = 0,
    b2_bytes: u64 = 0,

    fn init(alloc: std.mem.Allocator, cap_bytes: u64) LeafArc {
        return .{ .alloc = alloc, .cap_bytes = cap_bytes };
    }

    fn deinit(self: *LeafArc) void {
        self.t1.deinit(self.alloc);
        self.t2.deinit(self.alloc);
        self.b1.deinit(self.alloc);
        self.b2.deinit(self.alloc);
    }

    fn findIdx(items: []const ArcEntry, seg_id: u64) ?usize {
        for (items, 0..) |e, i| {
            if (e.seg_id == seg_id) return i;
        }
        return null;
    }

    fn onHit(self: *LeafArc, seg_id: u64, new_bytes: ?u64) void {
        if (findIdx(self.t1.items, seg_id)) |idx| {
            var e = self.t1.orderedRemove(idx);
            self.t1_bytes -|= e.bytes;
            if (new_bytes) |b| e.bytes = b;
            self.t2.append(self.alloc, e) catch return;
            self.t2_bytes += e.bytes;
            return;
        }
        if (findIdx(self.t2.items, seg_id)) |idx| {
            var e = self.t2.orderedRemove(idx);
            self.t2_bytes -|= e.bytes;
            if (new_bytes) |b| e.bytes = b;
            self.t2.append(self.alloc, e) catch return;
            self.t2_bytes += e.bytes;
        }
    }

    fn remove(self: *LeafArc, seg_id: u64) void {
        if (findIdx(self.t1.items, seg_id)) |idx| {
            self.t1_bytes -|= self.t1.orderedRemove(idx).bytes;
        } else if (findIdx(self.t2.items, seg_id)) |idx| {
            self.t2_bytes -|= self.t2.orderedRemove(idx).bytes;
        }
    }

    fn prepareInsert(self: *LeafArc, seg_id: u64, entry_bytes: u64) bool {
        if (findIdx(self.b1.items, seg_id) != null) {
            const delta = if (self.b1_bytes >= self.b2_bytes or self.b1_bytes == 0)
                entry_bytes
            else
                (self.b2_bytes / self.b1_bytes) * entry_bytes;
            self.p_target = @min(self.cap_bytes, self.p_target +| delta);
            return false;
        }
        if (findIdx(self.b2.items, seg_id) != null) {
            const delta = if (self.b2_bytes >= self.b1_bytes or self.b2_bytes == 0)
                entry_bytes
            else
                (self.b1_bytes / self.b2_bytes) * entry_bytes;
            self.p_target = self.p_target -| delta;
            return true;
        }
        return false;
    }

    fn recordInsert(self: *LeafArc, seg_id: u64, bytes: u64) void {
        if (findIdx(self.b1.items, seg_id)) |idx| {
            self.b1_bytes -|= self.b1.orderedRemove(idx).bytes;
            self.t2.append(self.alloc, .{ .seg_id = seg_id, .bytes = bytes }) catch return;
            self.t2_bytes += bytes;
            self.trimGhosts();
            return;
        }
        if (findIdx(self.b2.items, seg_id)) |idx| {
            self.b2_bytes -|= self.b2.orderedRemove(idx).bytes;
            self.t2.append(self.alloc, .{ .seg_id = seg_id, .bytes = bytes }) catch return;
            self.t2_bytes += bytes;
            self.trimGhosts();
            return;
        }
        if (findIdx(self.t1.items, seg_id) != null or findIdx(self.t2.items, seg_id) != null) {
            self.onHit(seg_id, bytes);
            return;
        }
        self.t1.append(self.alloc, .{ .seg_id = seg_id, .bytes = bytes }) catch return;
        self.t1_bytes += bytes;
        self.trimGhosts();
    }

    fn pickVictimFrom(
        self: *LeafArc,
        list: *std.ArrayListUnmanaged(ArcEntry),
        list_bytes: *u64,
        ghost: *std.ArrayListUnmanaged(ArcEntry),
        ghost_bytes: *u64,
        ctx: anytype,
    ) ?u64 {
        for (list.items, 0..) |e, idx| {
            if (ctx.isEligibleVictim(e.seg_id)) {
                const victim = list.orderedRemove(idx);
                list_bytes.* -|= victim.bytes;
                ghost.append(self.alloc, victim) catch {};
                ghost_bytes.* += victim.bytes;
                self.trimGhosts();
                return victim.seg_id;
            }
        }
        return null;
    }

    fn pickEligibleVictim(self: *LeafArc, incoming_in_b2: bool, ctx: anytype) ?u64 {
        const prefer_t1 = self.t1.items.len > 0 and
            (self.t1_bytes > self.p_target or (incoming_in_b2 and self.t1_bytes == self.p_target) or self.t2.items.len == 0);
        if (prefer_t1) {
            if (self.pickVictimFrom(&self.t1, &self.t1_bytes, &self.b1, &self.b1_bytes, ctx)) |v| return v;
            return self.pickVictimFrom(&self.t2, &self.t2_bytes, &self.b2, &self.b2_bytes, ctx);
        } else {
            if (self.pickVictimFrom(&self.t2, &self.t2_bytes, &self.b2, &self.b2_bytes, ctx)) |v| return v;
            return self.pickVictimFrom(&self.t1, &self.t1_bytes, &self.b1, &self.b1_bytes, ctx);
        }
    }

    fn trimGhosts(self: *LeafArc) void {
        while (self.t1_bytes + self.b1_bytes > self.cap_bytes and self.b1.items.len > 0) {
            self.b1_bytes -|= self.b1.orderedRemove(0).bytes;
        }
        while (self.t1_bytes + self.t2_bytes + self.b1_bytes + self.b2_bytes > 2 * self.cap_bytes and self.b2.items.len > 0) {
            self.b2_bytes -|= self.b2.orderedRemove(0).bytes;
        }
    }
};

/// Deterministic chained prefix segment hash: binds `(parent_seg_id, seg_tokens)` so identical
/// token blocks at different causal prefixes always map to distinct segment IDs.
pub fn chainSegmentHash(parent_seg_id: u64, seg_tokens: []const u32) u64 {
    var h = std.hash.XxHash64.init(0x5244_5853_4547_0001 ^ parent_seg_id);
    h.update(std.mem.asBytes(&parent_seg_id));
    h.update(std.mem.sliceAsBytes(seg_tokens));
    const v = h.final();
    return if (v == 0) 1 else v;
}

fn encodePrefixKey(seg_id: u64, parent_seg_id: u64) [16]u8 {
    var out: [16]u8 = undefined;
    std.mem.writeInt(u64, out[0..8], seg_id, .little);
    std.mem.writeInt(u64, out[8..16], parent_seg_id, .little);
    return out;
}

pub const RadixPrefixCache = struct {
    alloc: std.mem.Allocator,
    segment_tokens: u32,
    ram_cap_bytes: u64,
    disk_dir: ?[]u8,
    model_hash: [32]u8,
    engine_kv_abi_hash: [32]u8,
    tokenizer_template_hash: [32]u8,
    kv_profile: loader.KvProfile,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    stripe_bytes: u32,

    nodes: std.ArrayListUnmanaged(?Node) = .empty,
    free_node_ids: std.ArrayListUnmanaged(NodeId) = .empty,
    seg_index: std.AutoHashMapUnmanaged(u64, SegLoc) = .empty,
    arc: LeafArc,
    tick: u64 = 0,
    stats: Stats = .{},

    pub fn init(alloc: std.mem.Allocator, cfg: Config) Error!RadixPrefixCache {
        if (cfg.segment_tokens == 0) return error.InvalidConfig;
        if (cfg.stripe_bytes < 4096 or (cfg.stripe_bytes & 4095) != 0) return error.InvalidConfig;

        var kvp = cfg.kv_profile;
        kvp.profile_crc32c = kvp.computeCrc();
        if (!kvp.isValid()) return error.InvalidConfig;

        var owned_dir: ?[]u8 = null;
        if (cfg.disk_dir) |d| {
            if (d.len == 0 or d.len > 900) return error.InvalidConfig;
            owned_dir = alloc.dupe(u8, d) catch return error.OutOfMemory;
            ensureDirExists(owned_dir.?) catch {
                alloc.free(owned_dir.?);
                return error.DiskIoFailed;
            };
        }
        errdefer if (owned_dir) |d| alloc.free(d);

        var self = RadixPrefixCache{
            .alloc = alloc,
            .segment_tokens = cfg.segment_tokens,
            .ram_cap_bytes = cfg.ram_cap_bytes,
            .disk_dir = owned_dir,
            .model_hash = cfg.model_hash,
            .engine_kv_abi_hash = cfg.engine_kv_abi_hash,
            .tokenizer_template_hash = cfg.tokenizer_template_hash,
            .kv_profile = kvp,
            .num_layers = @max(cfg.num_layers, 1),
            .num_kv_heads = @max(cfg.num_kv_heads, 1),
            .head_dim = @max(cfg.head_dim, 16),
            .stripe_bytes = cfg.stripe_bytes,
            .arc = LeafArc.init(alloc, cfg.ram_cap_bytes),
        };
        errdefer self.deinit();

        // Allocate root node at index 0.
        self.nodes.append(alloc, Node{ .id = ROOT_ID, .parent = null }) catch return error.OutOfMemory;
        return self;
    }

    pub fn deinit(self: *RadixPrefixCache) void {
        for (self.nodes.items) |*maybe_node| {
            if (maybe_node.*) |*n| {
                n.deinit(self.alloc);
                maybe_node.* = null;
            }
        }
        self.nodes.deinit(self.alloc);
        self.free_node_ids.deinit(self.alloc);
        self.seg_index.deinit(self.alloc);
        self.arc.deinit();
        if (self.disk_dir) |d| self.alloc.free(d);
        self.disk_dir = null;
    }

    pub fn segmentPath(self: *const RadixPrefixCache, seg_id: u64, buf: []u8) Error![:0]const u8 {
        const dir = self.disk_dir orelse return error.InvalidConfig;
        return std.fmt.bufPrintSentinel(buf, "{s}/seg_{x:0>16}.siokv", .{ dir, seg_id }, 0) catch return error.InvalidConfig;
    }

    fn kvKeyFor(self: *const RadixPrefixCache, seg_id: u64, parent_seg_id: u64) siokv.KvKey {
        return .{
            .target_weights_sha256 = self.model_hash,
            .kv_profile_crc32c = self.kv_profile.profile_crc32c,
            .engine_kv_abi_hash = self.engine_kv_abi_hash,
            .tokenizer_template_hash = self.tokenizer_template_hash,
            .prefix_xxh3_128 = encodePrefixKey(seg_id, parent_seg_id),
        };
    }

    fn nextTick(self: *RadixPrefixCache) u64 {
        self.tick += 1;
        return self.tick;
    }

    fn allocNode(self: *RadixPrefixCache, parent: NodeId) Error!NodeId {
        if (self.free_node_ids.items.len > 0) {
            const id = self.free_node_ids.pop().?;
            self.nodes.items[id] = Node{ .id = id, .parent = parent };
            self.stats.nodes += 1;
            return id;
        }
        const id: NodeId = @intCast(self.nodes.items.len);
        self.nodes.append(self.alloc, Node{ .id = id, .parent = parent }) catch return error.OutOfMemory;
        self.stats.nodes += 1;
        return id;
    }

    fn freeNodeSlot(self: *RadixPrefixCache, id: NodeId) void {
        if (id == ROOT_ID) return;
        if (self.nodes.items[id]) |*n| {
            n.deinit(self.alloc);
            self.nodes.items[id] = null;
            self.stats.nodes -|= 1;
            self.free_node_ids.append(self.alloc, id) catch {};
        }
    }

    /// Walk the compressed radix tree in `O(L / segment_tokens)` and return the longest matched
    /// sequence of full token segments that have resident (`.ram`) or persisted (`.disk`) KV state.
    pub fn longestPrefixMatch(self: *RadixPrefixCache, out_alloc: std.mem.Allocator, tokens: []const u32) Error!PrefixMatch {
        const S: usize = self.segment_tokens;
        const num_full = tokens.len / S;
        if (num_full == 0) {
            return .{
                .matched_tokens = 0,
                .segment_ids = &.{},
                .tier = .ram,
                .ram_segments = 0,
                .disk_segments = 0,
            };
        }

        var matched_ids: std.ArrayListUnmanaged(u64) = .empty;
        errdefer matched_ids.deinit(out_alloc);

        var cur_id: NodeId = ROOT_ID;
        var seg_idx: usize = 0;
        var prev_hash: u64 = 0;
        var ram_segs: usize = 0;
        var disk_segs: usize = 0;
        var best_matched_tokens: usize = 0;
        var best_ids_len: usize = 0;
        var best_ram_segs: usize = 0;
        var best_disk_segs: usize = 0;

        outer: while (seg_idx < num_full) {
            const seg_toks = tokens[seg_idx * S ..][0..S];
            const h = chainSegmentHash(prev_hash, seg_toks);
            const cur = &self.nodes.items[cur_id].?;
            const child_id = cur.children.get(h) orelse break;
            const child = &self.nodes.items[child_id].?;

            var j: usize = 0;
            while (j < child.segs.items.len) : (j += 1) {
                if (seg_idx >= num_full) break :outer;
                const want = tokens[seg_idx * S ..][0..S];
                const have = child.tokens.items[j * S ..][0..S];
                if (!std.mem.eql(u32, want, have)) break :outer;

                const seg = &child.segs.items[j];
                switch (seg.state) {
                    .empty => {
                        // Intermediate path segment without its own KV snapshot: keep walking deeper!
                    },
                    .ram => {
                        ram_segs += 1;
                        seg.last_access_tick = self.nextTick();
                        self.arc.onHit(seg.seg_id, null);
                        matched_ids.append(out_alloc, seg.seg_id) catch return error.OutOfMemory;
                        best_matched_tokens = (seg_idx + 1) * S;
                        best_ids_len = matched_ids.items.len;
                        best_ram_segs = ram_segs;
                        best_disk_segs = disk_segs;
                    },
                    .disk => {
                        disk_segs += 1;
                        seg.last_access_tick = self.nextTick();
                        matched_ids.append(out_alloc, seg.seg_id) catch return error.OutOfMemory;
                        best_matched_tokens = (seg_idx + 1) * S;
                        best_ids_len = matched_ids.items.len;
                        best_ram_segs = ram_segs;
                        best_disk_segs = disk_segs;
                    },
                }
                prev_hash = seg.seg_id;
                seg_idx += 1;
            }
            cur_id = child_id;
        }

        matched_ids.items.len = best_ids_len;
        const ids_slice = matched_ids.toOwnedSlice(out_alloc) catch return error.OutOfMemory;
        return .{
            .matched_tokens = best_matched_tokens,
            .segment_ids = ids_slice,
            .tier = if (best_disk_segs > 0) .disk else .ram,
            .ram_segments = best_ram_segs,
            .disk_segments = best_disk_segs,
        };
    }

    /// Increment ref-counts on every segment ID in `segment_ids` so active serving slots can never be evicted.
    pub fn pinPrefix(self: *RadixPrefixCache, segment_ids: []const u64) void {
        for (segment_ids) |sid| {
            if (self.seg_index.get(sid)) |loc| {
                if (self.nodes.items[loc.node_id]) |*n| {
                    if (loc.offset < n.segs.items.len) {
                        n.segs.items[loc.offset].pin_count +|= 1;
                    }
                }
            }
        }
    }

    /// Decrement ref-counts on every segment ID in `segment_ids` when a serving slot finishes.
    pub fn unpinPrefix(self: *RadixPrefixCache, segment_ids: []const u64) void {
        for (segment_ids) |sid| {
            if (self.seg_index.get(sid)) |loc| {
                if (self.nodes.items[loc.node_id]) |*n| {
                    if (loc.offset < n.segs.items.len) {
                        n.segs.items[loc.offset].pin_count -|= 1;
                    }
                }
            }
        }
    }

    /// Query the current pin count of a segment (0 if not present).
    pub fn pinCount(self: *const RadixPrefixCache, seg_id: u64) u32 {
        const loc = self.seg_index.get(seg_id) orelse return 0;
        const n = &(self.nodes.items[loc.node_id] orelse return 0);
        if (loc.offset >= n.segs.items.len) return 0;
        return n.segs.items[loc.offset].pin_count;
    }

    /// Query the current storage tier of a segment (`null` if absent or metadata-only).
    pub fn segmentTier(self: *const RadixPrefixCache, seg_id: u64) ?Tier {
        const loc = self.seg_index.get(seg_id) orelse return null;
        const n = &(self.nodes.items[loc.node_id] orelse return null);
        if (loc.offset >= n.segs.items.len) return null;
        return switch (n.segs.items[loc.offset].state) {
            .ram => .ram,
            .disk => .disk,
            .empty => null,
        };
    }

    /// Return the RAM payload slice for a currently resident segment without triggering disk I/O.
    pub fn getRamPayload(self: *const RadixPrefixCache, seg_id: u64) ?[]const u8 {
        const loc = self.seg_index.get(seg_id) orelse return null;
        const n = &(self.nodes.items[loc.node_id] orelse return null);
        if (loc.offset >= n.segs.items.len) return null;
        const seg = &n.segs.items[loc.offset];
        if (seg.state != .ram) return null;
        return seg.ram_payload;
    }

    /// Insert (or update) the KV payload for the terminal segment of `prefix_tokens`.
    /// `prefix_tokens.len` must be a positive multiple of `segment_tokens`.
    /// Automatically splits compressed radix nodes on branch divergence and evicts/spills
    /// unpinned RAM leaves to stay within `ram_cap_bytes`.
    /// Returns the deterministic `seg_id` of the inserted terminal segment.
    pub fn insertSegment(self: *RadixPrefixCache, prefix_tokens: []const u32, payload: []const u8) Error!u64 {
        const S: usize = self.segment_tokens;
        if (prefix_tokens.len == 0) return error.EmptyPrefix;
        if (prefix_tokens.len % S != 0) return error.UnalignedPrefix;
        if (self.ram_cap_bytes > 0 and payload.len > self.ram_cap_bytes) return error.PayloadTooLarge;

        const num_segs = prefix_tokens.len / S;

        // Compute the full chain of segment hashes up front so we know target seg_id and ancestors.
        var hashes_stack: [64]u64 = undefined;
        const hashes: []u64 = if (num_segs <= hashes_stack.len)
            hashes_stack[0..num_segs]
        else
            self.alloc.alloc(u64, num_segs) catch return error.OutOfMemory;
        defer if (num_segs > hashes_stack.len) self.alloc.free(hashes);

        var prev_h: u64 = 0;
        for (0..num_segs) |i| {
            prev_h = chainSegmentHash(prev_h, prefix_tokens[i * S ..][0..S]);
            hashes[i] = prev_h;
        }
        const target_seg_id = hashes[num_segs - 1];

        // Determine extra RAM bytes needed (accounting for replacing an existing RAM payload).
        var existing_ram_bytes: u64 = 0;
        if (self.seg_index.get(target_seg_id)) |loc| {
            if (self.nodes.items[loc.node_id]) |*n| {
                const seg = &n.segs.items[loc.offset];
                if (seg.state == .ram) existing_ram_bytes = seg.payload_bytes;
            }
        }
        const net_extra: u64 = if (payload.len > existing_ram_bytes) payload.len - existing_ram_bytes else 0;
        const in_b2 = self.arc.prepareInsert(target_seg_id, payload.len);

        // Protect ancestors from being pruned in pure-RAM mode (disk_dir == null) while attaching below them.
        const protect_ancestors: []const u64 = if (self.disk_dir == null) hashes[0..num_segs] else hashes[num_segs - 1 .. num_segs];
        if (net_extra > 0) {
            try self.ensureRamSpace(net_extra, in_b2, protect_ancestors);
        }

        // Duplicate payload before mutating tree so OOM leaves the tree untouched.
        const payload_copy = self.alloc.dupe(u8, payload) catch return error.OutOfMemory;
        errdefer self.alloc.free(payload_copy);

        // Walk/insert into compressed radix tree.
        var cur_id: NodeId = ROOT_ID;
        var seg_idx: usize = 0;

        while (seg_idx < num_segs) {
            const h = hashes[seg_idx];
            const maybe_child = self.nodes.items[cur_id].?.children.get(h);
            if (maybe_child == null) {
                // Attach remaining segments [seg_idx .. num_segs).
                if (cur_id != ROOT_ID and self.nodes.items[cur_id].?.children.count() == 0) {
                    // Path compression: append directly onto existing single-chain node.
                    try self.appendSegmentsToNode(cur_id, prefix_tokens, hashes, seg_idx, num_segs, payload_copy);
                } else {
                    const child_id = try self.allocNode(cur_id);
                    errdefer self.freeNodeSlot(child_id);
                    try self.appendSegmentsToNode(child_id, prefix_tokens, hashes, seg_idx, num_segs, payload_copy);
                    self.nodes.items[cur_id].?.children.put(self.alloc, h, child_id) catch return error.OutOfMemory;
                }
                self.stats.ram_bytes += payload_copy.len;
                self.stats.ram_segments += 1;
                self.arc.recordInsert(target_seg_id, payload_copy.len);
                return target_seg_id;
            }

            const child_id = maybe_child.?;
            const child_len = self.nodes.items[child_id].?.segs.items.len;
            var j: usize = 0;
            while (j < child_len and seg_idx < num_segs) : ({
                j += 1;
                seg_idx += 1;
            }) {
                const want = prefix_tokens[seg_idx * S ..][0..S];
                const have = self.nodes.items[child_id].?.tokens.items[j * S ..][0..S];
                if (!std.mem.eql(u32, want, have)) {
                    // Partial node split at index `j` (guaranteed j > 0 because first segment matched h,
                    // or j == 0 only on a 64-bit hash collision which we still handle safely).
                    if (j > 0) {
                        try self.splitNode(child_id, j);
                        const branch_id = try self.allocNode(child_id);
                        errdefer self.freeNodeSlot(branch_id);
                        try self.appendSegmentsToNode(branch_id, prefix_tokens, hashes, seg_idx, num_segs, payload_copy);
                        self.nodes.items[child_id].?.children.put(self.alloc, hashes[seg_idx], branch_id) catch return error.OutOfMemory;
                        self.stats.ram_bytes += payload_copy.len;
                        self.stats.ram_segments += 1;
                        self.arc.recordInsert(target_seg_id, payload_copy.len);
                        return target_seg_id;
                    } else {
                        return error.InvalidConfig;
                    }
                }
            }

            if (seg_idx == num_segs) {
                // Prefix ends inside (or at the end of) `child_id` at segment index `j - 1`.
                const target_off = j - 1;
                const seg = &self.nodes.items[child_id].?.segs.items[target_off];
                switch (seg.state) {
                    .ram => {
                        if (seg.ram_payload) |old| {
                            self.stats.ram_bytes -|= old.len;
                            self.alloc.free(old);
                        }
                        seg.ram_payload = payload_copy;
                        seg.payload_bytes = payload_copy.len;
                        seg.on_disk = false;
                        seg.last_access_tick = self.nextTick();
                        self.stats.ram_bytes += payload_copy.len;
                        self.arc.onHit(target_seg_id, payload_copy.len);
                    },
                    .disk => {
                        seg.ram_payload = payload_copy;
                        seg.payload_bytes = payload_copy.len;
                        seg.state = .ram;
                        seg.on_disk = false;
                        seg.last_access_tick = self.nextTick();
                        self.stats.disk_segments -|= 1;
                        self.stats.ram_segments += 1;
                        self.stats.ram_bytes += payload_copy.len;
                        self.arc.recordInsert(target_seg_id, payload_copy.len);
                    },
                    .empty => {
                        seg.ram_payload = payload_copy;
                        seg.payload_bytes = payload_copy.len;
                        seg.state = .ram;
                        seg.on_disk = false;
                        seg.last_access_tick = self.nextTick();
                        self.stats.ram_segments += 1;
                        self.stats.ram_bytes += payload_copy.len;
                        self.arc.recordInsert(target_seg_id, payload_copy.len);
                    },
                }
                return target_seg_id;
            }

            // Matched entire `child_id`; continue descending from `child_id`.
            cur_id = child_id;
        }

        unreachable;
    }

    fn appendSegmentsToNode(
        self: *RadixPrefixCache,
        node_id: NodeId,
        prefix_tokens: []const u32,
        hashes: []const u64,
        start_idx: usize,
        num_segs: usize,
        terminal_payload: []u8,
    ) Error!void {
        const S: usize = self.segment_tokens;
        const count = num_segs - start_idx;
        const node = &self.nodes.items[node_id].?;
        const base_off: u32 = @intCast(node.segs.items.len);

        node.tokens.ensureUnusedCapacity(self.alloc, count * S) catch return error.OutOfMemory;
        node.segs.ensureUnusedCapacity(self.alloc, count) catch return error.OutOfMemory;
        self.seg_index.ensureUnusedCapacity(self.alloc, @intCast(count)) catch return error.OutOfMemory;

        const tick = self.nextTick();
        for (start_idx..num_segs) |i| {
            const is_last = (i == num_segs - 1);
            const seg_toks = prefix_tokens[i * S ..][0..S];
            const sid = hashes[i];
            const parent_sid: u64 = if (i == 0) 0 else hashes[i - 1];
            const off: u32 = base_off + @as(u32, @intCast(i - start_idx));

            node.tokens.appendSliceAssumeCapacity(seg_toks);
            node.segs.appendAssumeCapacity(.{
                .seg_id = sid,
                .parent_seg_id = parent_sid,
                .prefix_depth = @intCast(i + 1),
                .state = if (is_last) .ram else .empty,
                .on_disk = false,
                .ram_payload = if (is_last) terminal_payload else null,
                .payload_bytes = if (is_last) terminal_payload.len else 0,
                .pin_count = 0,
                .last_access_tick = tick,
            });
            self.seg_index.putAssumeCapacity(sid, .{ .node_id = node_id, .offset = off });
        }
    }

    /// Split compressed `node_id` at segment index `split_idx` (`0 < split_idx < node.segs.items.len`).
    /// Preserves all payloads, pin counts, states, ARC tracking, and children with zero KV byte copies.
    fn splitNode(self: *RadixPrefixCache, node_id: NodeId, split_idx: usize) Error!void {
        const S: usize = self.segment_tokens;
        const tail_id = try self.allocNode(node_id);
        errdefer self.freeNodeSlot(tail_id);

        // Re-fetch pointers after allocNode (which may reallocate self.nodes).
        const orig_len = self.nodes.items[node_id].?.segs.items.len;
        const tail_len = orig_len - split_idx;

        self.nodes.items[tail_id].?.segs.ensureTotalCapacity(self.alloc, tail_len) catch return error.OutOfMemory;
        self.nodes.items[tail_id].?.tokens.ensureTotalCapacity(self.alloc, tail_len * S) catch return error.OutOfMemory;

        const node = &self.nodes.items[node_id].?;
        const tail = &self.nodes.items[tail_id].?;

        tail.segs.appendSliceAssumeCapacity(node.segs.items[split_idx..orig_len]);
        tail.tokens.appendSliceAssumeCapacity(node.tokens.items[split_idx * S .. orig_len * S]);

        // Move existing children map to tail_node and update their parent pointers.
        tail.children = node.children;
        node.children = .{};

        var cit = tail.children.valueIterator();
        while (cit.next()) |cid_ptr| {
            if (self.nodes.items[cid_ptr.*]) |*child_node| {
                child_node.parent = tail_id;
            }
        }

        // Truncate original node to [0 .. split_idx).
        node.segs.items.len = split_idx;
        node.tokens.items.len = split_idx * S;

        // Link tail_node as child of original node.
        const tail_first_sid = tail.segs.items[0].seg_id;
        node.children.put(self.alloc, tail_first_sid, tail_id) catch {
            // Rollback children map on OOM (rare).
            return error.OutOfMemory;
        };

        // Update seg_index for all segments moved to tail_node.
        for (tail.segs.items, 0..) |s, j| {
            self.seg_index.put(self.alloc, s.seg_id, .{ .node_id = tail_id, .offset = @intCast(j) }) catch return error.OutOfMemory;
        }
        self.stats.splits += 1;
    }

    fn hasRamDescendant(self: *const RadixPrefixCache, node_id: NodeId, after_offset: usize) bool {
        const node = &(self.nodes.items[node_id] orelse return false);
        for (node.segs.items[after_offset + 1 ..]) |s| {
            if (s.state == .ram) return true;
        }
        var it = node.children.valueIterator();
        while (it.next()) |cid_ptr| {
            if (self.subtreeHasRam(cid_ptr.*)) return true;
        }
        return false;
    }

    fn subtreeHasRam(self: *const RadixPrefixCache, node_id: NodeId) bool {
        const node = &(self.nodes.items[node_id] orelse return false);
        for (node.segs.items) |s| {
            if (s.state == .ram) return true;
        }
        var it = node.children.valueIterator();
        while (it.next()) |cid_ptr| {
            if (self.subtreeHasRam(cid_ptr.*)) return true;
        }
        return false;
    }

    fn isRamLeaf(self: *const RadixPrefixCache, loc: SegLoc) bool {
        const node = &(self.nodes.items[loc.node_id] orelse return false);
        if (loc.offset >= node.segs.items.len) return false;
        const seg = &node.segs.items[loc.offset];
        if (seg.state != .ram) return false;
        if (seg.pin_count > 0) return false;
        return !self.hasRamDescendant(loc.node_id, loc.offset);
    }

    const VictimFilter = struct {
        cache: *const RadixPrefixCache,
        protected: []const u64,

        fn isEligibleVictim(self: VictimFilter, seg_id: u64) bool {
            for (self.protected) |p| {
                if (p == seg_id) return false;
            }
            const loc = self.cache.seg_index.get(seg_id) orelse return false;
            return self.cache.isRamLeaf(loc);
        }
    };

    fn ensureRamSpace(self: *RadixPrefixCache, need_bytes: u64, incoming_in_b2: bool, protected: []const u64) Error!void {
        if (self.ram_cap_bytes == 0) return;
        while (self.stats.ram_bytes + need_bytes > self.ram_cap_bytes) {
            const evicted = try self.evictOneRamLeaf(incoming_in_b2, protected);
            if (!evicted) return error.CachePinnedFull;
        }
    }

    fn evictOneRamLeaf(self: *RadixPrefixCache, incoming_in_b2: bool, protected: []const u64) Error!bool {
        const filter = VictimFilter{ .cache = self, .protected = protected };
        const victim_sid = self.arc.pickEligibleVictim(incoming_in_b2, filter) orelse return false;
        const loc = self.seg_index.get(victim_sid) orelse return false;
        const node = &self.nodes.items[loc.node_id].?;
        const seg = &node.segs.items[loc.offset];
        std.debug.assert(seg.state == .ram and seg.pin_count == 0);

        if (self.disk_dir != null) {
            if (!seg.on_disk) {
                try self.writeSegmentToDisk(node, loc.offset);
                seg.on_disk = true;
                self.stats.spills += 1;
            }
            if (seg.ram_payload) |p| {
                self.stats.ram_bytes -|= p.len;
                self.alloc.free(p);
                seg.ram_payload = null;
            }
            seg.state = .disk;
            self.stats.ram_segments -|= 1;
            self.stats.disk_segments += 1;
            self.stats.ram_evictions += 1;
        } else {
            if (seg.ram_payload) |p| {
                self.stats.ram_bytes -|= p.len;
                self.alloc.free(p);
                seg.ram_payload = null;
            }
            seg.state = .empty;
            seg.payload_bytes = 0;
            self.stats.ram_segments -|= 1;
            self.stats.ram_evictions += 1;
            self.pruneEmptyLeavesUpward(loc.node_id);
        }
        return true;
    }

    fn collectFullPrefixTokens(self: *const RadixPrefixCache, node_id: NodeId, offset: u32, depth: u32) Error![]u32 {
        const S: usize = self.segment_tokens;
        const total = @as(usize, depth) * S;
        const out = self.alloc.alloc(u32, total) catch return error.OutOfMemory;
        var remaining: usize = depth;
        var cur_id: NodeId = node_id;
        var cur_end: usize = @as(usize, offset) + 1;
        while (remaining > 0) {
            const n = &(self.nodes.items[cur_id] orelse return error.InvalidConfig);
            const take = @min(remaining, cur_end);
            const src_start = (cur_end - take) * S;
            const dst_start = (remaining - take) * S;
            @memcpy(out[dst_start..][0 .. take * S], n.tokens.items[src_start..][0 .. take * S]);
            remaining -= take;
            if (remaining == 0) break;
            cur_id = n.parent orelse return error.InvalidConfig;
            cur_end = self.nodes.items[cur_id].?.segs.items.len;
        }
        return out;
    }

    fn parentHasState(self: *const RadixPrefixCache, parent_seg_id: u64) bool {
        if (parent_seg_id == 0) return true;
        const ploc = self.seg_index.get(parent_seg_id) orelse return false;
        const pn = &(self.nodes.items[ploc.node_id] orelse return false);
        if (ploc.offset >= pn.segs.items.len) return false;
        return pn.segs.items[ploc.offset].state != .empty;
    }

    fn writeSegmentToDisk(self: *const RadixPrefixCache, node: *const Node, offset: u32) Error!void {
        const S: usize = self.segment_tokens;
        const seg = &node.segs.items[offset];
        const kv_payload = seg.ram_payload orelse return error.InvalidConfig;

        const need_full_prefix = !self.parentHasState(seg.parent_seg_id);
        const full_toks: ?[]u32 = if (need_full_prefix) try self.collectFullPrefixTokens(node.id, offset, seg.prefix_depth) else null;
        defer if (full_toks) |ft| self.alloc.free(ft);

        const toks_to_store: []const u32 = full_toks orelse node.tokens.items[@as(usize, offset) * S ..][0..S];

        const env_bytes = @sizeOf(SegmentDiskEnvelope);
        const toks_bytes = toks_to_store.len * @sizeOf(u32);
        const total = env_bytes + toks_bytes + kv_payload.len;

        const buf = self.alloc.alloc(u8, total) catch return error.OutOfMemory;
        defer self.alloc.free(buf);

        const env: SegmentDiskEnvelope = .{
            .magic = SEG_ENVELOPE_MAGIC,
            .version = SEG_ENVELOPE_VERSION,
            .segment_tokens = self.segment_tokens,
            .prefix_depth = seg.prefix_depth,
            .stored_tokens = @intCast(toks_to_store.len),
            .seg_id = seg.seg_id,
            .parent_seg_id = seg.parent_seg_id,
            .kv_bytes = kv_payload.len,
        };
        @memcpy(buf[0..env_bytes], std.mem.asBytes(&env));
        var tok_off: usize = env_bytes;
        for (toks_to_store) |t| {
            std.mem.writeInt(u32, buf[tok_off..][0..4], t, .little);
            tok_off += 4;
        }
        if (kv_payload.len > 0) {
            @memcpy(buf[tok_off..][0..kv_payload.len], kv_payload);
        }

        var path_buf: [1024]u8 = undefined;
        const path_z = try self.segmentPath(seg.seg_id, &path_buf);

        siokv.writeFile(self.alloc, path_z, .{
            .key = self.kvKeyFor(seg.seg_id, seg.parent_seg_id),
            .kv_profile = self.kv_profile,
            .layout_kind = .standard,
            .num_layers = self.num_layers,
            .num_kv_heads = self.num_kv_heads,
            .head_dim = self.head_dim,
            .seq_len = seg.prefix_depth * self.segment_tokens,
            .stripe_bytes = self.stripe_bytes,
            .flags = 0,
        }, buf) catch return error.DiskIoFailed;
    }

    /// Persist all clean in-RAM segments not yet written to disk without evicting them from RAM.
    /// Useful on graceful server shutdown so hot prefixes also survive restart.
    pub fn flushAllToDisk(self: *RadixPrefixCache) Error!usize {
        if (self.disk_dir == null) return 0;
        var flushed: usize = 0;
        for (self.nodes.items) |*maybe_node| {
            if (maybe_node.*) |*n| {
                for (n.segs.items, 0..) |*seg, off| {
                    if (seg.state == .ram and !seg.on_disk) {
                        try self.writeSegmentToDisk(n, @intCast(off));
                        seg.on_disk = true;
                        self.stats.spills += 1;
                        flushed += 1;
                    }
                }
            }
        }
        return flushed;
    }

    /// Load a segment's KV payload, validating `model_hash` + header CRC32C + all stripe CRC32Cs
    /// via `siokv_cache` when currently on `.disk`, and promoting it back into RAM.
    /// Fails closed on any CRC corruption, model-hash/ABI mismatch, or envelope error:
    /// evicts the corrupt node from the radix tree and returns `null` (never garbage!).
    pub fn loadSegment(self: *RadixPrefixCache, seg_id: u64) Error!?[]const u8 {
        const loc = self.seg_index.get(seg_id) orelse return null;
        const node = &(self.nodes.items[loc.node_id] orelse return null);
        if (loc.offset >= node.segs.items.len) return null;
        const seg = &node.segs.items[loc.offset];

        switch (seg.state) {
            .empty => return null,
            .ram => {
                seg.last_access_tick = self.nextTick();
                self.arc.onHit(seg_id, null);
                return seg.ram_payload.?;
            },
            .disk => {},
        }

        if (self.disk_dir == null) {
            self.evictCorruptSegment(seg_id);
            self.stats.corrupt_evictions += 1;
            return null;
        }

        const expected_parent = seg.parent_seg_id;
        const expected_depth = seg.prefix_depth;
        const S: usize = self.segment_tokens;
        const expected_key = self.kvKeyFor(seg_id, expected_parent);

        var path_buf: [1024]u8 = undefined;
        const path_z = self.segmentPath(seg_id, &path_buf) catch {
            self.evictCorruptSegment(seg_id);
            self.stats.corrupt_evictions += 1;
            return null;
        };

        var reader = siokv.KvCacheReader.openChecked(path_z, expected_key) catch {
            self.evictCorruptSegment(seg_id);
            self.stats.corrupt_evictions += 1;
            return null;
        };
        defer reader.close();

        reader.verifyAllStripes() catch {
            self.evictCorruptSegment(seg_id);
            self.stats.corrupt_evictions += 1;
            return null;
        };

        const raw = reader.payload();
        const env_bytes = @sizeOf(SegmentDiskEnvelope);
        if (raw.len < env_bytes) {
            self.evictCorruptSegment(seg_id);
            self.stats.corrupt_evictions += 1;
            return null;
        }

        var env: SegmentDiskEnvelope = undefined;
        @memcpy(std.mem.asBytes(&env), raw[0..env_bytes]);
        const valid_tok_count = env.stored_tokens == self.segment_tokens or
            env.stored_tokens == expected_depth * self.segment_tokens;
        const toks_bytes = @as(usize, env.stored_tokens) * @sizeOf(u32);
        if (env.magic != SEG_ENVELOPE_MAGIC or
            env.version != SEG_ENVELOPE_VERSION or
            env.segment_tokens != self.segment_tokens or
            !valid_tok_count or
            env.seg_id != seg_id or
            env.parent_seg_id != expected_parent or
            env.prefix_depth != expected_depth or
            raw.len != env_bytes + toks_bytes + env.kv_bytes)
        {
            self.evictCorruptSegment(seg_id);
            self.stats.corrupt_evictions += 1;
            return null;
        }

        // Verify terminal segment's token IDs stored in disk envelope match the radix node's token slice.
        const term_tok_byte_off = env_bytes + (@as(usize, env.stored_tokens) - S) * 4;
        const node_toks = node.tokens.items[@as(usize, loc.offset) * S ..][0..S];
        for (node_toks, 0..) |want_tok, i| {
            const got_tok = std.mem.readInt(u32, raw[term_tok_byte_off + i * 4 ..][0..4], .little);
            if (got_tok != want_tok) {
                self.evictCorruptSegment(seg_id);
                self.stats.corrupt_evictions += 1;
                return null;
            }
        }

        const kv_slice = raw[env_bytes + toks_bytes ..][0..@intCast(env.kv_bytes)];
        if (self.ram_cap_bytes > 0 and kv_slice.len > self.ram_cap_bytes) {
            return error.PayloadTooLarge;
        }

        const in_b2 = self.arc.prepareInsert(seg_id, kv_slice.len);
        const protect = [_]u64{seg_id};
        try self.ensureRamSpace(kv_slice.len, in_b2, &protect);

        const copy = self.alloc.dupe(u8, kv_slice) catch return error.OutOfMemory;

        // Re-fetch location after potential evictions.
        const loc2 = self.seg_index.get(seg_id) orelse {
            self.alloc.free(copy);
            return null;
        };
        const seg2 = &self.nodes.items[loc2.node_id].?.segs.items[loc2.offset];
        seg2.ram_payload = copy;
        seg2.payload_bytes = copy.len;
        seg2.state = .ram;
        seg2.on_disk = true;
        seg2.last_access_tick = self.nextTick();
        self.stats.ram_bytes += copy.len;
        self.stats.ram_segments += 1;
        self.stats.disk_segments -|= 1;
        self.stats.disk_reloads += 1;
        self.arc.recordInsert(seg_id, copy.len);
        return copy;
    }

    const DiscoveredSeg = struct {
        seg_id: u64,
        parent_seg_id: u64,
        prefix_depth: u32,
        kv_bytes: u64,
        tokens: []u32,
    };

    /// Scan `disk_dir` on startup to rebuild the compressed radix tree index from persisted
    /// `seg_<hex16>.siokv` files. Validates model hash, ABI, header CRC32C, stripe CRC32Cs,
    /// and chained prefix hashes; rejects stale/corrupt/orphan files fail-closed.
    /// Does not load KV payloads into RAM (indexed nodes start in `.disk` tier).
    pub fn scanDiskDir(self: *RadixPrefixCache) Error!usize {
        const dir = self.disk_dir orelse return 0;
        var dir_z_buf: [1024]u8 = undefined;
        const dir_z = std.fmt.bufPrintSentinel(&dir_z_buf, "{s}", .{dir}, 0) catch return error.InvalidConfig;
        const d = std.c.opendir(dir_z) orelse return 0;
        defer _ = std.c.closedir(d);

        const S: usize = self.segment_tokens;
        const env_bytes = @sizeOf(SegmentDiskEnvelope);

        var discovered: std.ArrayListUnmanaged(DiscoveredSeg) = .empty;
        defer {
            for (discovered.items) |item| self.alloc.free(item.tokens);
            discovered.deinit(self.alloc);
        }

        while (std.c.readdir(d)) |ent| {
            const name_ptr: [*:0]const u8 = @ptrCast(&ent.name);
            const name = std.mem.span(name_ptr);
            // Expected exact pattern: "seg_" + 16 hex chars + ".siokv" = 26 chars.
            if (name.len != 26) continue;
            if (!std.mem.startsWith(u8, name, "seg_") or !std.mem.endsWith(u8, name, ".siokv")) continue;
            const file_seg_id = std.fmt.parseInt(u64, name[4..20], 16) catch {
                self.stats.scan_rejected += 1;
                continue;
            };

            var path_buf: [1024]u8 = undefined;
            const path_z = std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}", .{ dir, name }, 0) catch continue;

            var reader = siokv.KvCacheReader.openChecked(path_z, null) catch {
                self.stats.scan_rejected += 1;
                continue;
            };
            defer reader.close();

            // Strict model-hash + ABI + profile binding check.
            const key_ok =
                std.mem.eql(u8, &reader.hdr.target_weights_sha256, &self.model_hash) and
                reader.hdr.kv_profile_crc32c == self.kv_profile.profile_crc32c and
                std.mem.eql(u8, &reader.hdr.engine_kv_abi_hash, &self.engine_kv_abi_hash) and
                std.mem.eql(u8, &reader.hdr.tokenizer_template_hash, &self.tokenizer_template_hash);
            if (!key_ok) {
                self.stats.scan_rejected += 1;
                continue;
            }

            reader.verifyAllStripes() catch {
                self.stats.scan_rejected += 1;
                continue;
            };

            const raw = reader.payload();
            if (raw.len < env_bytes) {
                self.stats.scan_rejected += 1;
                continue;
            }

            var env: SegmentDiskEnvelope = undefined;
            @memcpy(std.mem.asBytes(&env), raw[0..env_bytes]);
            const expected_prefix_key = encodePrefixKey(env.seg_id, env.parent_seg_id);
            const valid_tok_count = env.prefix_depth > 0 and
                (env.stored_tokens == self.segment_tokens or
                    env.stored_tokens == env.prefix_depth * self.segment_tokens);
            const toks_bytes = @as(usize, env.stored_tokens) * @sizeOf(u32);
            if (env.magic != SEG_ENVELOPE_MAGIC or
                env.version != SEG_ENVELOPE_VERSION or
                env.segment_tokens != self.segment_tokens or
                !valid_tok_count or
                env.seg_id != file_seg_id or
                !std.mem.eql(u8, &reader.hdr.prefix_xxh3_128, &expected_prefix_key) or
                raw.len != env_bytes + toks_bytes + env.kv_bytes)
            {
                self.stats.scan_rejected += 1;
                continue;
            }

            const toks = self.alloc.alloc(u32, env.stored_tokens) catch return error.OutOfMemory;
            for (toks, 0..) |*t, i| {
                t.* = std.mem.readInt(u32, raw[env_bytes + i * 4 ..][0..4], .little);
            }
            const hash_ok = blk: {
                if (toks.len == S) {
                    break :blk chainSegmentHash(env.parent_seg_id, toks) == env.seg_id;
                }
                var ph: u64 = 0;
                var prev_parent: u64 = 0;
                var si: usize = 0;
                while (si < env.prefix_depth) : (si += 1) {
                    prev_parent = ph;
                    ph = chainSegmentHash(ph, toks[si * S ..][0..S]);
                }
                break :blk ph == env.seg_id and prev_parent == env.parent_seg_id;
            };
            if (!hash_ok) {
                self.alloc.free(toks);
                self.stats.scan_rejected += 1;
                continue;
            }

            discovered.append(self.alloc, .{
                .seg_id = env.seg_id,
                .parent_seg_id = env.parent_seg_id,
                .prefix_depth = env.prefix_depth,
                .kv_bytes = env.kv_bytes,
                .tokens = toks,
            }) catch {
                self.alloc.free(toks);
                return error.OutOfMemory;
            };
        }

        // Sort by prefix_depth ascending so parents are always attached before children.
        std.mem.sort(DiscoveredSeg, discovered.items, {}, struct {
            fn lessThan(_: void, a: DiscoveredSeg, b: DiscoveredSeg) bool {
                if (a.prefix_depth != b.prefix_depth) return a.prefix_depth < b.prefix_depth;
                return a.seg_id < b.seg_id;
            }
        }.lessThan);

        var loaded: usize = 0;
        for (discovered.items) |item| {
            if (self.seg_index.get(item.seg_id)) |existing_loc| {
                const seg = &self.nodes.items[existing_loc.node_id].?.segs.items[existing_loc.offset];
                if (seg.state == .empty) {
                    seg.state = .disk;
                    seg.on_disk = true;
                    seg.payload_bytes = item.kv_bytes;
                    self.stats.disk_segments += 1;
                    self.stats.scan_loaded += 1;
                    loaded += 1;
                }
                continue;
            }
            if (item.tokens.len > S) {
                // Self-contained checkpoint segment: materialize any missing empty ancestor path segments.
                try self.attachFullPrefixDiskSeg(item);
                self.stats.disk_segments += 1;
                self.stats.scan_loaded += 1;
                loaded += 1;
                continue;
            }
            if (item.prefix_depth == 1) {
                if (item.parent_seg_id != 0) {
                    self.stats.scan_rejected += 1;
                    continue;
                }
                const cid = try self.allocNode(ROOT_ID);
                errdefer self.freeNodeSlot(cid);
                try self.appendDiskSeg(cid, item);
                self.nodes.items[ROOT_ID].?.children.put(self.alloc, item.seg_id, cid) catch return error.OutOfMemory;
            } else {
                const ploc = self.seg_index.get(item.parent_seg_id) orelse {
                    self.stats.scan_rejected += 1;
                    continue;
                };
                const pnode_len = self.nodes.items[ploc.node_id].?.segs.items.len;
                const pdepth = self.nodes.items[ploc.node_id].?.segs.items[ploc.offset].prefix_depth;
                if (pdepth + 1 != item.prefix_depth) {
                    self.stats.scan_rejected += 1;
                    continue;
                }
                if (ploc.offset + 1 < pnode_len) {
                    try self.splitNode(ploc.node_id, ploc.offset + 1);
                }
                const parent_has_children = self.nodes.items[ploc.node_id].?.children.count() > 0;
                if (!parent_has_children) {
                    // Path-compress onto parent node.
                    try self.appendDiskSeg(ploc.node_id, item);
                } else {
                    const cid = try self.allocNode(ploc.node_id);
                    errdefer self.freeNodeSlot(cid);
                    try self.appendDiskSeg(cid, item);
                    self.nodes.items[ploc.node_id].?.children.put(self.alloc, item.seg_id, cid) catch return error.OutOfMemory;
                }
            }
            self.stats.disk_segments += 1;
            self.stats.scan_loaded += 1;
            loaded += 1;
        }
        return loaded;
    }

    fn attachFullPrefixDiskSeg(self: *RadixPrefixCache, item: DiscoveredSeg) Error!void {
        const S: usize = self.segment_tokens;
        const num_segs: usize = item.prefix_depth;
        var prev_h: u64 = 0;
        var cur_id: NodeId = ROOT_ID;
        var seg_idx: usize = 0;

        while (seg_idx < num_segs) {
            const seg_toks = item.tokens[seg_idx * S ..][0..S];
            const h = chainSegmentHash(prev_h, seg_toks);
            const maybe_child = self.nodes.items[cur_id].?.children.get(h);
            if (maybe_child == null) {
                const target_node = if (cur_id != ROOT_ID and self.nodes.items[cur_id].?.children.count() == 0)
                    cur_id
                else blk: {
                    const cid = try self.allocNode(cur_id);
                    self.nodes.items[cur_id].?.children.put(self.alloc, h, cid) catch return error.OutOfMemory;
                    break :blk cid;
                };
                var ph = prev_h;
                for (seg_idx..num_segs) |k| {
                    const k_toks = item.tokens[k * S ..][0..S];
                    const kh = chainSegmentHash(ph, k_toks);
                    const is_last = (k == num_segs - 1);
                    const node = &self.nodes.items[target_node].?;
                    const off: u32 = @intCast(node.segs.items.len);
                    node.tokens.appendSlice(self.alloc, k_toks) catch return error.OutOfMemory;
                    node.segs.append(self.alloc, .{
                        .seg_id = kh,
                        .parent_seg_id = ph,
                        .prefix_depth = @intCast(k + 1),
                        .state = if (is_last) .disk else .empty,
                        .on_disk = is_last,
                        .ram_payload = null,
                        .payload_bytes = if (is_last) item.kv_bytes else 0,
                        .pin_count = 0,
                        .last_access_tick = self.nextTick(),
                    }) catch return error.OutOfMemory;
                    self.seg_index.put(self.alloc, kh, .{ .node_id = target_node, .offset = off }) catch return error.OutOfMemory;
                    ph = kh;
                }
                return;
            }
            const child_id = maybe_child.?;
            const child_len = self.nodes.items[child_id].?.segs.items.len;
            var j: usize = 0;
            while (j < child_len and seg_idx < num_segs) : ({
                j += 1;
                seg_idx += 1;
            }) {
                const want = item.tokens[seg_idx * S ..][0..S];
                const have = self.nodes.items[child_id].?.tokens.items[j * S ..][0..S];
                if (!std.mem.eql(u32, want, have)) {
                    if (j > 0) {
                        try self.splitNode(child_id, j);
                        const branch_id = try self.allocNode(child_id);
                        const start_h = chainSegmentHash(prev_h, want);
                        self.nodes.items[child_id].?.children.put(self.alloc, start_h, branch_id) catch return error.OutOfMemory;
                        var ph = prev_h;
                        for (seg_idx..num_segs) |k| {
                            const k_toks = item.tokens[k * S ..][0..S];
                            const kh = chainSegmentHash(ph, k_toks);
                            const is_last = (k == num_segs - 1);
                            const node = &self.nodes.items[branch_id].?;
                            const off: u32 = @intCast(node.segs.items.len);
                            node.tokens.appendSlice(self.alloc, k_toks) catch return error.OutOfMemory;
                            node.segs.append(self.alloc, .{
                                .seg_id = kh,
                                .parent_seg_id = ph,
                                .prefix_depth = @intCast(k + 1),
                                .state = if (is_last) .disk else .empty,
                                .on_disk = is_last,
                                .ram_payload = null,
                                .payload_bytes = if (is_last) item.kv_bytes else 0,
                                .pin_count = 0,
                                .last_access_tick = self.nextTick(),
                            }) catch return error.OutOfMemory;
                            self.seg_index.put(self.alloc, kh, .{ .node_id = branch_id, .offset = off }) catch return error.OutOfMemory;
                            ph = kh;
                        }
                        return;
                    }
                    return error.InvalidConfig;
                }
                prev_h = self.nodes.items[child_id].?.segs.items[j].seg_id;
            }
            if (seg_idx == num_segs) {
                const seg = &self.nodes.items[child_id].?.segs.items[j - 1];
                seg.state = .disk;
                seg.on_disk = true;
                seg.payload_bytes = item.kv_bytes;
                return;
            }
            cur_id = child_id;
        }
    }

    fn appendDiskSeg(self: *RadixPrefixCache, node_id: NodeId, item: DiscoveredSeg) Error!void {
        const node = &self.nodes.items[node_id].?;
        const off: u32 = @intCast(node.segs.items.len);
        node.tokens.appendSlice(self.alloc, item.tokens) catch return error.OutOfMemory;
        node.segs.append(self.alloc, .{
            .seg_id = item.seg_id,
            .parent_seg_id = item.parent_seg_id,
            .prefix_depth = item.prefix_depth,
            .state = .disk,
            .on_disk = true,
            .ram_payload = null,
            .payload_bytes = item.kv_bytes,
            .pin_count = 0,
            .last_access_tick = self.nextTick(),
        }) catch return error.OutOfMemory;
        self.seg_index.put(self.alloc, item.seg_id, .{ .node_id = node_id, .offset = off }) catch return error.OutOfMemory;
    }

    /// Evict a corrupt segment and its unpinned descendant subtree so future matches never return it.
    fn evictCorruptSegment(self: *RadixPrefixCache, seg_id: u64) void {
        const loc = self.seg_index.get(seg_id) orelse return;
        const node = &(self.nodes.items[loc.node_id] orelse return);
        if (loc.offset >= node.segs.items.len) return;

        // First clear all descendant child subtrees under this node.
        var child_ids: std.ArrayListUnmanaged(NodeId) = .empty;
        defer child_ids.deinit(self.alloc);
        var it = node.children.valueIterator();
        while (it.next()) |cid| child_ids.append(self.alloc, cid.*) catch {};

        var any_pinned_below = false;
        for (child_ids.items) |cid| {
            if (!self.destroySubtreeIfUnpinned(cid)) {
                any_pinned_below = true;
            } else {
                // Remove from parent's children map.
                var key_to_remove: ?u64 = null;
                var kit = self.nodes.items[loc.node_id].?.children.iterator();
                while (kit.next()) |kv| {
                    if (kv.value_ptr.* == cid) {
                        key_to_remove = kv.key_ptr.*;
                        break;
                    }
                }
                if (key_to_remove) |k| _ = self.nodes.items[loc.node_id].?.children.remove(k);
            }
        }

        // Clear segments from loc.offset to end of this node.
        const n = &self.nodes.items[loc.node_id].?;
        var i: usize = n.segs.items.len;
        while (i > loc.offset) {
            i -= 1;
            const s = &n.segs.items[i];
            if (s.pin_count > 0 and i > loc.offset) {
                any_pinned_below = true;
                continue;
            }
            self.clearSegPayload(s);
            if (!any_pinned_below) {
                _ = self.seg_index.remove(s.seg_id);
            }
        }

        if (!any_pinned_below) {
            const S: usize = self.segment_tokens;
            n.segs.items.len = loc.offset;
            n.tokens.items.len = @as(usize, loc.offset) * S;
            self.pruneEmptyLeavesUpward(loc.node_id);
        }
    }

    fn destroySubtreeIfUnpinned(self: *RadixPrefixCache, node_id: NodeId) bool {
        if (self.subtreeHasPinned(node_id)) return false;
        self.destroySubtreeUnchecked(node_id);
        return true;
    }

    fn subtreeHasPinned(self: *const RadixPrefixCache, node_id: NodeId) bool {
        const node = &(self.nodes.items[node_id] orelse return false);
        for (node.segs.items) |s| if (s.pin_count > 0) return true;
        var it = node.children.valueIterator();
        while (it.next()) |cid| if (self.subtreeHasPinned(cid.*)) return true;
        return false;
    }

    fn destroySubtreeUnchecked(self: *RadixPrefixCache, node_id: NodeId) void {
        const node = &(self.nodes.items[node_id] orelse return);
        var child_ids: std.ArrayListUnmanaged(NodeId) = .empty;
        defer child_ids.deinit(self.alloc);
        var it = node.children.valueIterator();
        while (it.next()) |cid| child_ids.append(self.alloc, cid.*) catch {};
        for (child_ids.items) |cid| self.destroySubtreeUnchecked(cid);

        const n = &(self.nodes.items[node_id] orelse return);
        for (n.segs.items) |*s| {
            self.clearSegPayload(s);
            _ = self.seg_index.remove(s.seg_id);
        }
        self.freeNodeSlot(node_id);
    }

    fn clearSegPayload(self: *RadixPrefixCache, seg: *SegEntry) void {
        switch (seg.state) {
            .ram => {
                self.arc.remove(seg.seg_id);
                if (seg.ram_payload) |p| {
                    self.stats.ram_bytes -|= p.len;
                    self.alloc.free(p);
                    seg.ram_payload = null;
                }
                self.stats.ram_segments -|= 1;
            },
            .disk => {
                self.stats.disk_segments -|= 1;
            },
            .empty => {},
        }
        seg.state = .empty;
        seg.on_disk = false;
        seg.payload_bytes = 0;
    }

    fn pruneEmptyLeavesUpward(self: *RadixPrefixCache, start_node_id: NodeId) void {
        const S: usize = self.segment_tokens;
        var cur_id = start_node_id;
        while (cur_id != ROOT_ID) {
            const node = &(self.nodes.items[cur_id] orelse return);
            if (node.children.count() > 0) return;

            while (node.segs.items.len > 0) {
                const last = &node.segs.items[node.segs.items.len - 1];
                if (last.state != .empty or last.pin_count > 0) break;
                _ = self.seg_index.remove(last.seg_id);
                node.segs.items.len -= 1;
                node.tokens.items.len -= S;
            }

            if (node.segs.items.len > 0) return;

            const parent_id = node.parent orelse return;
            // Remove `cur_id` from parent's children map.
            var key_to_remove: ?u64 = null;
            var it = self.nodes.items[parent_id].?.children.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.* == cur_id) {
                    key_to_remove = kv.key_ptr.*;
                    break;
                }
            }
            if (key_to_remove) |k| _ = self.nodes.items[parent_id].?.children.remove(k);
            self.freeNodeSlot(cur_id);
            cur_id = parent_id;
        }
    }
};

fn ensureDirExists(dir: []const u8) !void {
    var buf: [1024]u8 = undefined;
    if (dir.len >= buf.len) return error.InvalidConfig;
    // Recursively ensure parent components exist (mkdir -p semantics).
    var i: usize = 1;
    while (i <= dir.len) : (i += 1) {
        if (i == dir.len or dir[i] == '/') {
            @memcpy(buf[0..i], dir[0..i]);
            buf[i] = 0;
            const p: [:0]const u8 = buf[0..i :0];
            _ = std.c.mkdir(p.ptr, 0o700);
        }
    }
    const dir_z = try std.fmt.bufPrintSentinel(&buf, "{s}", .{dir}, 0);
    const d = std.c.opendir(dir_z) orelse return error.DiskIoFailed;
    _ = std.c.closedir(d);
}

// ============================================================================
// Unit Tests
// ============================================================================

fn testCleanupDir(dir: []const u8) void {
    var dir_z_buf: [1024]u8 = undefined;
    const dir_z = std.fmt.bufPrintSentinel(&dir_z_buf, "{s}", .{dir}, 0) catch return;
    if (std.c.opendir(dir_z)) |d| {
        defer _ = std.c.closedir(d);
        while (std.c.readdir(d)) |ent| {
            const name_ptr: [*:0]const u8 = @ptrCast(&ent.name);
            const name = std.mem.span(name_ptr);
            if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
            var pbuf: [1200]u8 = undefined;
            if (std.fmt.bufPrintSentinel(&pbuf, "{s}/{s}", .{ dir, name }, 0)) |pz| {
                _ = std.c.unlink(pz);
            } else |_| {}
        }
    }
    _ = std.c.rmdir(dir_z);
}

fn makePayload(alloc: std.mem.Allocator, len: usize, seed: u8) ![]u8 {
    const buf = try alloc.alloc(u8, len);
    for (buf, 0..) |*b, i| {
        b.* = @truncate((i *% 37 +% seed) ^ (i >> 3));
    }
    return buf;
}

fn makeTestDir(buf: []u8, tag: []const u8) ![]const u8 {
    const pid = std.c.getpid();
    return std.fmt.bufPrint(buf, "/tmp/tf_radix_prefix_test_{d}_{s}", .{ pid, tag });
}

test "1. multi-branch shared system-prompt longest-prefix match & partial node split" {
    const alloc = std.testing.allocator;
    var cache = try RadixPrefixCache.init(alloc, .{
        .segment_tokens = 4,
        .ram_cap_bytes = 1 << 20,
    });
    defer cache.deinit();

    // Shared system prompt: 2 segments (8 tokens), then Branch A (2 more segs) vs Branch B (1 more seg).
    const sys_seg0 = [_]u32{ 10, 11, 12, 13 };
    const sys_seg1 = [_]u32{ 20, 21, 22, 23 };
    const brA_seg2 = [_]u32{ 30, 31, 32, 33 };
    const brA_seg3 = [_]u32{ 40, 41, 42, 43 };
    const brB_seg2 = [_]u32{ 90, 91, 92, 93 };

    const p0 = try makePayload(alloc, 128, 1);
    defer alloc.free(p0);
    const p1 = try makePayload(alloc, 128, 2);
    defer alloc.free(p1);
    const pA2 = try makePayload(alloc, 128, 3);
    defer alloc.free(pA2);
    const pA3 = try makePayload(alloc, 128, 4);
    defer alloc.free(pA3);
    const pB2 = try makePayload(alloc, 128, 5);
    defer alloc.free(pB2);

    const s0 = try cache.insertSegment(&sys_seg0, p0);
    const s1 = try cache.insertSegment(&(sys_seg0 ++ sys_seg1), p1);
    const sA2 = try cache.insertSegment(&(sys_seg0 ++ sys_seg1 ++ brA_seg2), pA2);
    const sA3 = try cache.insertSegment(&(sys_seg0 ++ sys_seg1 ++ brA_seg2 ++ brA_seg3), pA3);

    // Path compression: single chain [s0, s1, sA2, sA3] lives in 1 compressed node before branching!
    try std.testing.expectEqual(@as(usize, 1), cache.stats.nodes);
    try std.testing.expectEqual(@as(u64, 0), cache.stats.splits);

    // Insert diverging Branch B sharing [sys_seg0, sys_seg1] -> forces partial node split at offset 2!
    const sB2 = try cache.insertSegment(&(sys_seg0 ++ sys_seg1 ++ brB_seg2), pB2);
    try std.testing.expectEqual(@as(u64, 1), cache.stats.splits);
    try std.testing.expectEqual(@as(usize, 3), cache.stats.nodes);

    // Match Branch A with 2 unaligned trailing tokens -> matches all 4 full segments (16 tokens).
    var mA = try cache.longestPrefixMatch(alloc, &(sys_seg0 ++ sys_seg1 ++ brA_seg2 ++ brA_seg3 ++ [_]u32{ 999, 1000 }));
    defer mA.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 16), mA.matched_tokens);
    try std.testing.expectEqual(Tier.ram, mA.tier);
    try std.testing.expectEqualSlices(u64, &.{ s0, s1, sA2, sA3 }, mA.segment_ids);

    // Match Branch B -> matches 3 segments (12 tokens).
    var mB = try cache.longestPrefixMatch(alloc, &(sys_seg0 ++ sys_seg1 ++ brB_seg2));
    defer mB.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 12), mB.matched_tokens);
    try std.testing.expectEqual(Tier.ram, mB.tier);
    try std.testing.expectEqualSlices(u64, &.{ s0, s1, sB2 }, mB.segment_ids);

    // Match a brand-new Branch C sharing only the system prompt -> matches 2 segments (8 tokens).
    var mC = try cache.longestPrefixMatch(alloc, &(sys_seg0 ++ sys_seg1 ++ [_]u32{ 77, 78, 79, 80 }));
    defer mC.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 8), mC.matched_tokens);
    try std.testing.expectEqualSlices(u64, &.{ s0, s1 }, mC.segment_ids);

    // Exact payloads preserved across the partial split.
    try std.testing.expectEqualSlices(u8, p0, cache.getRamPayload(s0).?);
    try std.testing.expectEqualSlices(u8, p1, cache.getRamPayload(s1).?);
    try std.testing.expectEqualSlices(u8, pA2, cache.getRamPayload(sA2).?);
    try std.testing.expectEqualSlices(u8, pA3, cache.getRamPayload(sA3).?);
    try std.testing.expectEqualSlices(u8, pB2, cache.getRamPayload(sB2).?);
}

test "2. ref-counted pin protection against eviction" {
    const alloc = std.testing.allocator;
    // Cap = 256 bytes: fits exactly 2 segments of 128 bytes.
    var cache = try RadixPrefixCache.init(alloc, .{
        .segment_tokens = 4,
        .ram_cap_bytes = 256,
    });
    defer cache.deinit();

    const segA = [_]u32{ 1, 2, 3, 4 };
    const segB = [_]u32{ 5, 6, 7, 8 };
    const segC = [_]u32{ 9, 10, 11, 12 };
    const segD = [_]u32{ 13, 14, 15, 16 };

    const pA = try makePayload(alloc, 128, 10);
    defer alloc.free(pA);
    const pB = try makePayload(alloc, 128, 20);
    defer alloc.free(pB);
    const pC = try makePayload(alloc, 128, 30);
    defer alloc.free(pC);
    const pD = try makePayload(alloc, 128, 40);
    defer alloc.free(pD);

    const idA = try cache.insertSegment(&segA, pA);
    const idB = try cache.insertSegment(&segB, pB);

    // Double-pin A (ref_count = 2); B remains unpinned.
    cache.pinPrefix(&.{idA});
    cache.pinPrefix(&.{idA});
    try std.testing.expectEqual(@as(u32, 2), cache.pinCount(idA));

    // Insert C: even though A is LRU (inserted before B), A is pinned so B MUST be evicted!
    const idC = try cache.insertSegment(&segC, pC);
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(idA).?);
    try std.testing.expectEqual(@as(?Tier, null), cache.segmentTier(idB));
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(idC).?);

    // Now pin C as well; both resident slots are pinned -> inserting D must fail with CachePinnedFull!
    cache.pinPrefix(&.{idC});
    try std.testing.expectError(error.CachePinnedFull, cache.insertSegment(&segD, pD));
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(idA).?);
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(idC).?);

    // Unpin A once -> ref_count drops to 1 (still pinned!) -> D still refused!
    cache.unpinPrefix(&.{idA});
    try std.testing.expectEqual(@as(u32, 1), cache.pinCount(idA));
    try std.testing.expectError(error.CachePinnedFull, cache.insertSegment(&segD, pD));

    // Second unpin drops A's ref_count to 0 -> D now succeeds and evicts A while preserving pinned C!
    cache.unpinPrefix(&.{idA});
    try std.testing.expectEqual(@as(u32, 0), cache.pinCount(idA));
    const idD = try cache.insertSegment(&segD, pD);
    try std.testing.expectEqual(@as(?Tier, null), cache.segmentTier(idA));
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(idC).?);
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(idD).?);
    cache.unpinPrefix(&.{idC});
}

test "3. RAM-to-Disk segmented spill, reload, and exact byte parity" {
    const alloc = std.testing.allocator;
    var dir_buf: [256]u8 = undefined;
    const dir = try makeTestDir(&dir_buf, "spill_reload");
    testCleanupDir(dir);
    defer testCleanupDir(dir);

    // Cap = 512 bytes: holds 2 segments of 256 bytes in RAM; inserting 3rd spills LRU leaf to disk.
    var cache = try RadixPrefixCache.init(alloc, .{
        .segment_tokens = 4,
        .ram_cap_bytes = 512,
        .disk_dir = dir,
        .model_hash = @splat(0xA5),
    });
    defer cache.deinit();

    const s0 = [_]u32{ 100, 101, 102, 103 };
    const s1 = [_]u32{ 200, 201, 202, 203 };
    const s2 = [_]u32{ 300, 301, 302, 303 };

    const p0 = try makePayload(alloc, 256, 0x11);
    defer alloc.free(p0);
    const p1 = try makePayload(alloc, 256, 0x22);
    defer alloc.free(p1);
    const p2 = try makePayload(alloc, 256, 0x33);
    defer alloc.free(p2);

    const id0 = try cache.insertSegment(&s0, p0);
    const id1 = try cache.insertSegment(&(s0 ++ s1), p1);
    try std.testing.expectEqual(@as(u64, 512), cache.stats.ram_bytes);
    try std.testing.expectEqual(@as(u64, 0), cache.stats.spills);

    // Insert unrelated branch s2: s0 has RAM descendant s1, so leaf s1 MUST spill to disk!
    const id2 = try cache.insertSegment(&s2, p2);
    try std.testing.expectEqual(@as(u64, 1), cache.stats.spills);
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(id0).?);
    try std.testing.expectEqual(Tier.disk, cache.segmentTier(id1).?);
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(id2).?);
    try std.testing.expectEqual(@as(u64, 512), cache.stats.ram_bytes);

    // Radix match for [s0, s1] still succeeds and reports `.disk` tier!
    var m = try cache.longestPrefixMatch(alloc, &(s0 ++ s1));
    defer m.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 8), m.matched_tokens);
    try std.testing.expectEqual(Tier.disk, m.tier);
    try std.testing.expectEqual(@as(usize, 1), m.ram_segments);
    try std.testing.expectEqual(@as(usize, 1), m.disk_segments);
    try std.testing.expectEqualSlices(u64, &.{ id0, id1 }, m.segment_ids);

    // Reload id1 from disk -> verifies CRC32C & model_hash, spills id2, promotes id1 with exact byte parity!
    const reloaded = (try cache.loadSegment(id1)).?;
    try std.testing.expectEqualSlices(u8, p1, reloaded);
    try std.testing.expectEqual(Tier.ram, cache.segmentTier(id1).?);
    try std.testing.expectEqual(@as(u64, 1), cache.stats.disk_reloads);
    try std.testing.expectEqual(@as(u64, 512), cache.stats.ram_bytes);
}

test "4. server restart (deinit + fresh init + scanDiskDir) warm reload" {
    const alloc = std.testing.allocator;
    var dir_buf: [256]u8 = undefined;
    const dir = try makeTestDir(&dir_buf, "restart_warm");
    testCleanupDir(dir);
    defer testCleanupDir(dir);

    const model_hash: [32]u8 = @splat(0x5C);
    const sys = [_]u32{ 1, 2, 3, 4 };
    const turnA = [_]u32{ 10, 11, 12, 13 };
    const turnB = [_]u32{ 20, 21, 22, 23 };

    const p_sys = try makePayload(alloc, 300, 0x41);
    defer alloc.free(p_sys);
    const p_A = try makePayload(alloc, 300, 0x42);
    defer alloc.free(p_A);
    const p_B = try makePayload(alloc, 300, 0x43);
    defer alloc.free(p_B);

    var id_sys: u64 = 0;
    var id_A: u64 = 0;
    var id_B: u64 = 0;

    // Session 1: populate branching prefix tree and flush/spill to disk, then shut down cleanly.
    {
        var cache1 = try RadixPrefixCache.init(alloc, .{
            .segment_tokens = 4,
            .ram_cap_bytes = 2048,
            .disk_dir = dir,
            .model_hash = model_hash,
        });
        defer cache1.deinit();

        id_sys = try cache1.insertSegment(&sys, p_sys);
        id_A = try cache1.insertSegment(&(sys ++ turnA), p_A);
        id_B = try cache1.insertSegment(&(sys ++ turnB), p_B);
        try std.testing.expectEqual(@as(usize, 3), try cache1.flushAllToDisk());
    }

    // Session 2: brand-new cache instance on same disk_dir + model_hash.
    {
        var cache2 = try RadixPrefixCache.init(alloc, .{
            .segment_tokens = 4,
            .ram_cap_bytes = 2048,
            .disk_dir = dir,
            .model_hash = model_hash,
        });
        defer cache2.deinit();

        const scanned = try cache2.scanDiskDir();
        try std.testing.expectEqual(@as(usize, 3), scanned);
        try std.testing.expectEqual(@as(u64, 0), cache2.stats.ram_bytes); // index only; KV stays on disk until loaded!
        try std.testing.expectEqual(@as(usize, 3), cache2.stats.disk_segments);

        // Warm prefix match works immediately across both branches!
        var mA = try cache2.longestPrefixMatch(alloc, &(sys ++ turnA));
        defer mA.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 8), mA.matched_tokens);
        try std.testing.expectEqual(Tier.disk, mA.tier);
        try std.testing.expectEqualSlices(u64, &.{ id_sys, id_A }, mA.segment_ids);

        var mB = try cache2.longestPrefixMatch(alloc, &(sys ++ turnB));
        defer mB.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 8), mB.matched_tokens);
        try std.testing.expectEqual(Tier.disk, mB.tier);
        try std.testing.expectEqualSlices(u64, &.{ id_sys, id_B }, mB.segment_ids);

        // Load segments from disk and verify exact byte parity!
        try std.testing.expectEqualSlices(u8, p_sys, (try cache2.loadSegment(id_sys)).?);
        try std.testing.expectEqualSlices(u8, p_A, (try cache2.loadSegment(id_A)).?);
        try std.testing.expectEqualSlices(u8, p_B, (try cache2.loadSegment(id_B)).?);
        try std.testing.expectEqual(@as(u64, 900), cache2.stats.ram_bytes);
    }
}

test "5. fail-closed CRC corruption detection and model-hash mismatch rejection" {
    const alloc = std.testing.allocator;
    var dir_buf: [256]u8 = undefined;
    const dir = try makeTestDir(&dir_buf, "corrupt_mismatch");
    testCleanupDir(dir);
    defer testCleanupDir(dir);

    const model_a: [32]u8 = @splat(0x11);
    const model_b: [32]u8 = @splat(0x22);

    const s0 = [_]u32{ 5, 6, 7, 8 };
    const s1 = [_]u32{ 9, 10, 11, 12 };
    const p0 = try makePayload(alloc, 256, 0x77);
    defer alloc.free(p0);
    const p1 = try makePayload(alloc, 256, 0x88);
    defer alloc.free(p1);

    var id0: u64 = 0;
    var id1: u64 = 0;
    var path1_buf: [1024]u8 = undefined;
    var path1_len: usize = 0;

    {
        var cache = try RadixPrefixCache.init(alloc, .{
            .segment_tokens = 4,
            .ram_cap_bytes = 1024,
            .disk_dir = dir,
            .model_hash = model_a,
        });
        defer cache.deinit();

        id0 = try cache.insertSegment(&s0, p0);
        id1 = try cache.insertSegment(&(s0 ++ s1), p1);
        _ = try cache.flushAllToDisk();
        const pz = try cache.segmentPath(id1, &path1_buf);
        path1_len = pz.len;
    }

    // 5a. Model-hash mismatch: Model B scanning Model A's disk_dir MUST reject all segments!
    {
        var cache_b = try RadixPrefixCache.init(alloc, .{
            .segment_tokens = 4,
            .ram_cap_bytes = 1024,
            .disk_dir = dir,
            .model_hash = model_b,
        });
        defer cache_b.deinit();

        try std.testing.expectEqual(@as(usize, 0), try cache_b.scanDiskDir());
        try std.testing.expectEqual(@as(u64, 2), cache_b.stats.scan_rejected);
        var m = try cache_b.longestPrefixMatch(alloc, &(s0 ++ s1));
        defer m.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 0), m.matched_tokens);
    }

    // 5b. Payload bit-flip CRC corruption after indexing: loadSegment MUST fail closed (null) and evict corrupt node!
    {
        var cache_a = try RadixPrefixCache.init(alloc, .{
            .segment_tokens = 4,
            .ram_cap_bytes = 1024,
            .disk_dir = dir,
            .model_hash = model_a,
        });
        defer cache_a.deinit();

        try std.testing.expectEqual(@as(usize, 2), try cache_a.scanDiskDir());

        // Corrupt a single payload byte inside seg_<id1>.siokv (past the 4096-byte header).
        const path1_z: [:0]const u8 = path1_buf[0..path1_len :0];
        const fd = std.c.open(path1_z.ptr, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        var byte: [1]u8 = undefined;
        const off: i64 = @intCast(siokv.KV_HEADER_BYTES + @sizeOf(SegmentDiskEnvelope) + 16 + 10);
        try std.testing.expectEqual(@as(isize, 1), std.c.pread(fd, &byte, 1, off));
        byte[0] ^= 0xFF;
        try std.testing.expectEqual(@as(isize, 1), std.c.pwrite(fd, &byte, 1, off));

        // loadSegment(id1) MUST detect BadCrc, evict corrupt node, and return null (never garbage!).
        const res = try cache_a.loadSegment(id1);
        try std.testing.expectEqual(@as(?[]const u8, null), res);
        try std.testing.expectEqual(@as(u64, 1), cache_a.stats.corrupt_evictions);
        try std.testing.expectEqual(@as(?Tier, null), cache_a.segmentTier(id1));

        // Ancestor s0 remains intact and valid; longestPrefixMatch stops cleanly at s0 (4 tokens)!
        var m = try cache_a.longestPrefixMatch(alloc, &(s0 ++ s1));
        defer m.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 4), m.matched_tokens);
        try std.testing.expectEqualSlices(u64, &.{id0}, m.segment_ids);
        try std.testing.expectEqualSlices(u8, p0, (try cache_a.loadSegment(id0)).?);
    }

    // 5c. Startup scanDiskDir also rejects the already-corrupted seg_<id1>.siokv file fail-closed!
    {
        var cache_a2 = try RadixPrefixCache.init(alloc, .{
            .segment_tokens = 4,
            .ram_cap_bytes = 1024,
            .disk_dir = dir,
            .model_hash = model_a,
        });
        defer cache_a2.deinit();

        try std.testing.expectEqual(@as(usize, 1), try cache_a2.scanDiskDir());
        try std.testing.expectEqual(@as(u64, 1), cache_a2.stats.scan_rejected);
    }
}

test "6. strict 0600 file permissions on spilled segments" {
    const alloc = std.testing.allocator;
    var dir_buf: [256]u8 = undefined;
    const dir = try makeTestDir(&dir_buf, "perm_0600");
    testCleanupDir(dir);
    defer testCleanupDir(dir);

    var cache = try RadixPrefixCache.init(alloc, .{
        .segment_tokens = 4,
        .ram_cap_bytes = 256,
        .disk_dir = dir,
        .model_hash = @splat(0x7E),
    });
    defer cache.deinit();

    const s0 = [_]u32{ 41, 42, 43, 44 };
    const s1 = [_]u32{ 51, 52, 53, 54 };
    const p0 = try makePayload(alloc, 256, 0xA1);
    defer alloc.free(p0);
    const p1 = try makePayload(alloc, 256, 0xB2);
    defer alloc.free(p1);

    const id0 = try cache.insertSegment(&s0, p0);
    // Inserting s1 exceeds 256-byte cap -> forces spill of s0 to disk.
    _ = try cache.insertSegment(&s1, p1);
    try std.testing.expectEqual(Tier.disk, cache.segmentTier(id0).?);

    var path_buf: [1024]u8 = undefined;
    const path_z = try cache.segmentPath(id0, &path_buf);

    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);

    const mode: std.c.mode_t = blk: {
        if (builtin.os.tag == .linux) {
            var sx: std.os.linux.Statx = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.statx(fd, "", 0x1000, .{ .MODE = true }, &sx));
            break :blk @intCast(sx.mode);
        } else {
            var sb: std.c.Stat = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.fstat(fd, &sb));
            break :blk sb.mode;
        }
    };
    try std.testing.expectEqual(@as(std.c.mode_t, 0o600), mode & 0o777);
}

test "7. sparse multi-segment checkpoint spill, restart warm reload, and branched-parent split" {
    const alloc = std.testing.allocator;
    var dir_buf: [256]u8 = undefined;
    const dir = try makeTestDir(&dir_buf, "sparse_ckpt");
    testCleanupDir(dir);
    defer testCleanupDir(dir);

    const s0 = [_]u32{ 1, 2, 3, 4 };
    const s1 = [_]u32{ 5, 6, 7, 8 };
    const s2 = [_]u32{ 9, 10, 11, 12 };
    const s2b = [_]u32{ 19, 20, 21, 22 };
    const s1c = [_]u32{ 35, 36, 37, 38 };

    const pA = try makePayload(alloc, 320, 0x31);
    defer alloc.free(pA);
    const pB = try makePayload(alloc, 320, 0x32);
    defer alloc.free(pB);
    const pC = try makePayload(alloc, 320, 0x33);
    defer alloc.free(pC);

    var idA: u64 = 0;
    var idB: u64 = 0;
    var idC: u64 = 0;

    {
        // Cap = 640 bytes: holds 2 checkpoints of 320 bytes; inserting 3rd spills oldest to disk!
        var cache1 = try RadixPrefixCache.init(alloc, .{
            .segment_tokens = 4,
            .ram_cap_bytes = 640,
            .disk_dir = dir,
            .model_hash = @splat(0x99),
        });
        defer cache1.deinit();

        // Insert sparse 3-segment checkpoint directly without inserting segments 0 or 1 first!
        idA = try cache1.insertSegment(&(s0 ++ s1 ++ s2), pA);
        // Diverge at segment 2 -> splits [s0, s1, s2] into [s0, s1] -> { [s2], [s2b] }.
        idB = try cache1.insertSegment(&(s0 ++ s1 ++ s2b), pB);
        // Diverge at segment 1 -> splits ALREADY-BRANCHED internal node [s0, s1] into [s0] -> { [s1] -> { [s2], [s2b] }, [s1c] }!
        // Also exceeds 640-byte RAM cap -> spills idA to disk with full prefix tokens!
        idC = try cache1.insertSegment(&(s0 ++ s1c), pC);
        try std.testing.expectEqual(@as(u64, 2), cache1.stats.splits);
        try std.testing.expectEqual(Tier.disk, cache1.segmentTier(idA).?);
        _ = try cache1.flushAllToDisk();
    }

    // Restart and scanDiskDir: all 3 sparse checkpoints reload cleanly and match!
    {
        var cache2 = try RadixPrefixCache.init(alloc, .{
            .segment_tokens = 4,
            .ram_cap_bytes = 1024,
            .disk_dir = dir,
            .model_hash = @splat(0x99),
        });
        defer cache2.deinit();

        try std.testing.expectEqual(@as(usize, 3), try cache2.scanDiskDir());

        var mA = try cache2.longestPrefixMatch(alloc, &(s0 ++ s1 ++ s2 ++ [_]u32{999}));
        defer mA.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 12), mA.matched_tokens);
        try std.testing.expectEqual(Tier.disk, mA.tier);
        try std.testing.expectEqualSlices(u64, &.{idA}, mA.segment_ids);
        try std.testing.expectEqualSlices(u8, pA, (try cache2.loadSegment(idA)).?);

        var mB = try cache2.longestPrefixMatch(alloc, &(s0 ++ s1 ++ s2b));
        defer mB.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 12), mB.matched_tokens);
        try std.testing.expectEqualSlices(u64, &.{idB}, mB.segment_ids);
        try std.testing.expectEqualSlices(u8, pB, (try cache2.loadSegment(idB)).?);

        var mC = try cache2.longestPrefixMatch(alloc, &(s0 ++ s1c));
        defer mC.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 8), mC.matched_tokens);
        try std.testing.expectEqualSlices(u64, &.{idC}, mC.segment_ids);
        try std.testing.expectEqualSlices(u8, pC, (try cache2.loadSegment(idC)).?);
    }
}
