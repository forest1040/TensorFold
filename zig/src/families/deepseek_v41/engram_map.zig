//! Zero-tombstone linear-probing hash map with backward-shift deletion for the Engram record cache.

const std = @import("std");

pub const Entry = union(enum) { ready: u32, pending: u32 };

/// Open-addressed map keyed by u64 (excluding `empty_key`); deletions shift entries back without tombstones.
pub const RecordMap = struct {
    pub const empty_key: u64 = std.math.maxInt(u64);
    const Slot = struct { key: u64, val: Entry };

    slots: []align(64) Slot = &.{},
    len: u32 = 0,
    grows: u64 = 0,
    max_shifts: u32 = 0,

    pub const empty: RecordMap = .{};

    fn hashKey(x: u64) usize {
        var h = x;
        h ^= h >> 30;
        h *%= 0xbf58476d1ce4e5b9;
        h ^= h >> 27;
        h *%= 0x94d049bb133111eb;
        h ^= h >> 31;
        return @truncate(h);
    }

    pub fn deinit(m: *RecordMap, gpa: std.mem.Allocator) void {
        if (m.slots.len > 0) gpa.free(m.slots);
        m.* = .empty;
    }

    pub fn count(m: *const RecordMap) u32 {
        return m.len;
    }

    pub fn capacity(m: *const RecordMap) u32 {
        return @intCast(m.slots.len);
    }

    pub fn freeCount(m: *const RecordMap) usize {
        return m.slots.len - m.len;
    }

    pub inline fn prefetchRead(m: *const RecordMap, key: u64) void {
        if (m.slots.len == 0) return;
        @prefetch(&m.slots[hashKey(key) & (m.slots.len - 1)], .{ .rw = .read, .locality = 0, .cache = .data });
    }

    pub inline fn prefetchWrite(m: *const RecordMap, key: u64) void {
        if (m.slots.len == 0) return;
        @prefetch(&m.slots[hashKey(key) & (m.slots.len - 1)], .{ .rw = .write, .locality = 0, .cache = .data });
    }

    pub fn ensureUnusedCapacity(m: *RecordMap, gpa: std.mem.Allocator, extra: u32) !void {
        const needed: u64 = @as(u64, m.len) + @as(u64, extra);
        if (needed == 0) return;
        const cur: u64 = m.slots.len;
        if (cur > 0 and needed * 10 <= cur * 7 and needed < cur) return;
        // Minimum power-of-2 capacity keeping occupancy <= 70% with at least one empty slot.
        const min_slots = try std.math.divCeil(u64, try std.math.mul(u64, needed, 10), 7);
        var new_cap: usize = @max(@as(usize, 16), m.slots.len);
        while (@as(u64, new_cap) < min_slots or @as(u64, new_cap) <= needed) {
            new_cap = try std.math.mul(usize, new_cap, 2);
        }
        const new_slots = try gpa.alignedAlloc(Slot, .@"64", new_cap);
        for (new_slots) |*s| s.key = empty_key;
        const mask = new_cap - 1;
        for (m.slots) |s| {
            if (s.key == empty_key) continue;
            var idx = hashKey(s.key) & mask;
            while (new_slots[idx].key != empty_key) idx = (idx + 1) & mask;
            new_slots[idx] = s;
        }
        if (m.slots.len > 0) {
            gpa.free(m.slots);
            m.grows += 1;
        }
        m.slots = new_slots;
    }

    pub fn get(m: *const RecordMap, key: u64) ?Entry {
        if (m.slots.len == 0 or key == empty_key) return null;
        const mask = m.slots.len - 1;
        var idx = hashKey(key) & mask;
        while (true) {
            const s = m.slots[idx];
            if (s.key == key) return s.val;
            if (s.key == empty_key) return null;
            idx = (idx + 1) & mask;
        }
    }

    pub fn getPtr(m: *RecordMap, key: u64) ?*Entry {
        if (m.slots.len == 0 or key == empty_key) return null;
        const mask = m.slots.len - 1;
        var idx = hashKey(key) & mask;
        while (true) {
            const s = &m.slots[idx];
            if (s.key == key) return &s.val;
            if (s.key == empty_key) return null;
            idx = (idx + 1) & mask;
        }
    }

    /// Updates an existing key's value in place; safe across threads for disjoint keys while structure is frozen.
    pub fn setExisting(m: *RecordMap, key: u64, val: Entry) void {
        const mask = m.slots.len - 1;
        var idx = hashKey(key) & mask;
        while (m.slots[idx].key != key) idx = (idx + 1) & mask;
        m.slots[idx].val = val;
    }

    pub fn contains(m: *const RecordMap, key: u64) bool {
        return m.get(key) != null;
    }

    pub fn putAssumeCapacity(m: *RecordMap, key: u64, val: Entry) void {
        std.debug.assert(key != empty_key);
        std.debug.assert(m.slots.len > 0 and m.len < m.slots.len);
        const mask = m.slots.len - 1;
        var idx = hashKey(key) & mask;
        while (true) {
            const s = &m.slots[idx];
            if (s.key == key) {
                s.val = val;
                return;
            }
            if (s.key == empty_key) {
                s.* = .{ .key = key, .val = val };
                m.len += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Removes `key` with backward-shift deletion so zero tombstones ever accumulate.
    pub fn remove(m: *RecordMap, key: u64) bool {
        if (m.slots.len == 0 or key == empty_key) return false;
        const mask = m.slots.len - 1;
        var hole = hashKey(key) & mask;
        while (true) {
            const k = m.slots[hole].key;
            if (k == key) break;
            if (k == empty_key) return false;
            hole = (hole + 1) & mask;
        }
        m.len -= 1;
        var scan = (hole + 1) & mask;
        var shifts: u32 = 0;
        while (m.slots[scan].key != empty_key) {
            const home = hashKey(m.slots[scan].key) & mask;
            if (((hole -% home) & mask) < ((scan -% home) & mask)) {
                m.slots[hole] = m.slots[scan];
                hole = scan;
                shifts += 1;
            }
            scan = (scan + 1) & mask;
        }
        m.slots[hole].key = empty_key;
        if (shifts > m.max_shifts) m.max_shifts = shifts;
        return true;
    }
};

test "engram RecordMap: backward-shift deletion keeps probe chains intact with zero growth" {
    const t = std.testing;
    var m: RecordMap = .empty;
    defer m.deinit(t.allocator);
    try m.ensureUnusedCapacity(t.allocator, 11);
    try t.expectEqual(@as(u32, 16), m.capacity());
    var ref: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    defer ref.deinit(t.allocator);
    var rng = std.Random.DefaultPrng.init(42);
    for (0..4000) |step| {
        const k = rng.random().uintLessThan(u64, 64);
        if (ref.count() < 11 and (ref.count() < 4 or rng.random().boolean())) {
            const v: u32 = @intCast(step);
            if (!ref.contains(k)) try m.ensureUnusedCapacity(t.allocator, 1);
            m.putAssumeCapacity(k, .{ .ready = v });
            try ref.put(t.allocator, k, v);
        } else {
            try t.expectEqual(ref.remove(k), m.remove(k));
        }
        try t.expectEqual(ref.count(), m.count());
        var it = ref.iterator();
        while (it.next()) |e| {
            m.prefetchRead(e.key_ptr.*);
            try t.expectEqual(e.value_ptr.*, m.get(e.key_ptr.*).?.ready);
        }
    }
    var it = ref.iterator();
    while (it.next()) |e| {
        const next_v = e.value_ptr.* +% 100;
        m.prefetchWrite(e.key_ptr.*);
        m.setExisting(e.key_ptr.*, .{ .ready = next_v });
        try t.expectEqual(next_v, m.get(e.key_ptr.*).?.ready);
    }
    try t.expectEqual(@as(u64, 0), m.grows);
    try t.expect(m.max_shifts > 0);
}
