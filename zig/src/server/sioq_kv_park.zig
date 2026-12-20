//! Bounded Host-RAM KV park keyed by immutable model, layout, adapter, and prefix digests.
const std = @import("std");
const env = @import("sys").environment;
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

    /// Reads the optional KV persistence directory from `TF_SIOQ_KV_DIR`.
    pub fn configuredDir() env.Error!?[]const u8 {
        return try env.path("TF_SIOQ_KV_DIR", env.rawText("TF_SIOQ_KV_DIR"));
    }

    /// Returns a conservative default host KV park budget based on memory topology.
    pub fn defaultBudgetBytes(is_uma: bool, total_ram_bytes: u64, device_cap_bytes: u64) u64 {
        if (!is_uma and device_cap_bytes <= (@as(u64, 40) << 30)) {
            return @min(@as(u64, 16) << 30, total_ram_bytes / 10);
        }
        if (is_uma and total_ram_bytes > (@as(u64, 192) << 30) and total_ram_bytes < (@as(u64, 400) << 30)) {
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

    /// Parks a KV state snapshot, evicting LRU entries to remain within `budget_bytes`.
    pub fn put(self: *HostKvPark, key: ParkKey, data: []const u8, tokens: u32) !bool {
        if (self.budget_bytes == 0 or data.len == 0 or data.len > self.budget_bytes) return false;
        const d = key.hash();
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

    /// Looks up a parked KV snapshot and updates its LRU recency.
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
