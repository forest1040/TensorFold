//! SiOQ-Switch R3 W3 (S3.2): Unified Host-RAM KV Park across single-slot evictions.
//! - Reuses TensorFold's existing imprint / host_snaps KV state bytes (no bespoke KV tensor format).
//! - Keyed by immutable `(weights_sha256, kv_layout_digest, adapter_content_salt, dynmoe_epoch)` (build hash is disk-only).
//! - Accounted under R3 N1 `.kv_park` process-lifetime pool so `proveRelease` stays exact.
//! - Enabled on discrete <=40 GiB GPUs (V100, default 16 GiB) AND 256 GB UMA Macs (m5-mesh, default 6 GiB);
//!   default 0 on N>=2 co-resident nodes where KV stays live in VRAM!
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const ParkKey = struct {
    weights_sha256: [32]u8,
    kv_layout_digest: [32]u8,
    adapter_salt: u64 = 0,
    dynmoe_epoch: u64 = 0,
    prefix_hash: u64 = 0,

    pub fn hash(self: ParkKey) [32]u8 {
        var h = Sha256.init(.{});
        h.update("tensorfold.sioq.kv_park.v1\x00");
        h.update(&self.weights_sha256);
        h.update(&self.kv_layout_digest);
        h.update(std.mem.asBytes(&self.adapter_salt));
        h.update(std.mem.asBytes(&self.dynmoe_epoch));
        h.update(std.mem.asBytes(&self.prefix_hash));
        return h.finalResult();
    }
};

pub const Entry = struct {
    digest: [32]u8,
    payload: []u8,
    tokens: u32,
    last_used_seq: u64,
};

pub const PoolHook = struct {
    retain: *const fn (bytes: usize) void,
    release: *const fn (bytes: usize) void,
};

pub const HostKvPark = struct {
    gpa: Allocator,
    budget_bytes: u64,
    used_bytes: u64 = 0,
    seq: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    entries: std.ArrayListUnmanaged(Entry) = .empty,
    hook: ?PoolHook = null,

    pub fn init(gpa: Allocator, budget_bytes: u64, hook: ?PoolHook) HostKvPark {
        return .{ .gpa = gpa, .budget_bytes = budget_bytes, .hook = hook };
    }

    pub fn defaultBudgetBytes(is_uma: bool, total_ram_bytes: u64, device_cap_bytes: u64) u64 {
        if (std.c.getenv("TF_SIOQ_KV_PARK_GIB")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.fmt.parseInt(u64, s, 10)) |gib| return gib << 30 else |_| {}
        }
        if (!is_uma and device_cap_bytes <= (@as(u64, 40) << 30)) {
            // Discrete V100 32 GB with abundant host RAM -> 16 GiB park (capped at 10% host RAM).
            return @min(@as(u64, 16) << 30, total_ram_bytes / 10);
        }
        if (is_uma and total_ram_bytes > (@as(u64, 192) << 30) and total_ram_bytes < (@as(u64, 400) << 30)) {
            // 256 GB Mac (m5-mesh, single-slot 30s switch): keep 6 GiB of KV alive across evictions!
            return @as(u64, 6) << 30;
        }
        return 0;
    }

    pub fn deinit(self: *HostKvPark) void {
        for (self.entries.items) |e| {
            if (self.hook) |hk| hk.release(e.payload.len);
            self.gpa.free(e.payload);
        }
        self.entries.deinit(self.gpa);
        self.used_bytes = 0;
    }

    /// Parks a KV state snapshot (evicting LRU entries if needed to stay strictly within `budget_bytes`).
    pub fn put(self: *HostKvPark, key: ParkKey, data: []const u8, tokens: u32) !bool {
        if (self.budget_bytes == 0 or data.len == 0 or data.len > self.budget_bytes) return false;
        const d = key.hash();
        // Replace existing entry if same key
        for (self.entries.items, 0..) |e, idx| {
            if (std.mem.eql(u8, &e.digest, &d)) {
                self.removeAt(idx);
                break;
            }
        }
        while (self.used_bytes + data.len > self.budget_bytes and self.entries.items.len > 0) {
            self.evictOldest();
        }
        if (self.used_bytes + data.len > self.budget_bytes) return false;
        const copy = try self.gpa.dupe(u8, data);
        errdefer self.gpa.free(copy);
        self.seq += 1;
        try self.entries.append(self.gpa, .{
            .digest = d,
            .payload = copy,
            .tokens = tokens,
            .last_used_seq = self.seq,
        });
        self.used_bytes += copy.len;
        if (self.hook) |hk| hk.retain(copy.len);
        return true;
    }

    /// Looks up a parked KV snapshot; returns exact byte slice (zero-copy view) and updates LRU recency.
    pub fn get(self: *HostKvPark, key: ParkKey) ?[]const u8 {
        const d = key.hash();
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, &e.digest, &d)) {
                self.seq += 1;
                e.last_used_seq = self.seq;
                self.hits += 1;
                return e.payload;
            }
        }
        self.misses += 1;
        return null;
    }

    fn evictOldest(self: *HostKvPark) void {
        if (self.entries.items.len == 0) return;
        var oldest_idx: usize = 0;
        var oldest_seq = self.entries.items[0].last_used_seq;
        for (self.entries.items, 0..) |e, i| {
            if (e.last_used_seq < oldest_seq) {
                oldest_seq = e.last_used_seq;
                oldest_idx = i;
            }
        }
        self.removeAt(oldest_idx);
        self.evictions += 1;
    }

    fn removeAt(self: *HostKvPark, idx: usize) void {
        const e = self.entries.swapRemove(idx);
        self.used_bytes -|= e.payload.len;
        if (self.hook) |hk| hk.release(e.payload.len);
        self.gpa.free(e.payload);
    }
};

test "SiOQ-Switch R2 W3 HostKvPark: key isolation (adapter_salt + dynmoe_epoch), LRU budget, and N1 accounting" {
    const gpa = std.testing.allocator;
    const Tracker = struct {
        var bytes: usize = 0;
        fn retain(n: usize) void {
            bytes += n;
        }
        fn release(n: usize) void {
            bytes -= n;
        }
    };
    Tracker.bytes = 0;
    var park = HostKvPark.init(gpa, 1024, .{ .retain = Tracker.retain, .release = Tracker.release });
    defer {
        park.deinit();
        std.testing.expectEqual(@as(usize, 0), Tracker.bytes) catch unreachable;
    }

    const w_sha: [32]u8 = @splat(0xAA);
    const l_sha: [32]u8 = @splat(0xBB);
    const k_base: ParkKey = .{ .weights_sha256 = w_sha, .kv_layout_digest = l_sha, .adapter_salt = 0, .dynmoe_epoch = 1, .prefix_hash = 42 };
    const k_lora: ParkKey = .{ .weights_sha256 = w_sha, .kv_layout_digest = l_sha, .adapter_salt = 999, .dynmoe_epoch = 1, .prefix_hash = 42 };
    const k_ep2: ParkKey = .{ .weights_sha256 = w_sha, .kv_layout_digest = l_sha, .adapter_salt = 0, .dynmoe_epoch = 2, .prefix_hash = 42 };

    const p1: [512]u8 = @splat(1);
    const p2: [512]u8 = @splat(2);
    const p3: [512]u8 = @splat(3);
    try std.testing.expect(try park.put(k_base, &p1, 32768));
    try std.testing.expect(try park.put(k_lora, &p2, 32768));
    try std.testing.expectEqual(@as(usize, 1024), Tracker.bytes);
    // Distinct adapter_salt and dynmoe_epoch never collide!
    try std.testing.expectEqualSlices(u8, &p1, park.get(k_base).?);
    try std.testing.expectEqualSlices(u8, &p2, park.get(k_lora).?);
    try std.testing.expect(park.get(k_ep2) == null);
    // Touch k_base so k_lora becomes LRU, then insert k_ep2 -> evicts k_lora only!
    _ = park.get(k_base);
    try std.testing.expect(try park.put(k_ep2, &p3, 32768));
    try std.testing.expectEqual(@as(u64, 1), park.evictions);
    try std.testing.expectEqual(@as(usize, 1024), Tracker.bytes);
    try std.testing.expect(park.get(k_lora) == null);
    try std.testing.expectEqualSlices(u8, &p3, park.get(k_ep2).?);
    // Default budgets: V100 discrete 32 GB -> 16 GiB, m5-mesh 256 GB UMA -> 6 GiB, spark/m5u512 -> 0
    try std.testing.expectEqual(@as(u64, 16) << 30, HostKvPark.defaultBudgetBytes(false, 256 << 30, 32 << 30));
    try std.testing.expectEqual(@as(u64, 6) << 30, HostKvPark.defaultBudgetBytes(true, 256 << 30, 256 << 30));
    try std.testing.expectEqual(@as(u64, 0), HostKvPark.defaultBudgetBytes(true, 128 << 30, 128 << 30));
}
