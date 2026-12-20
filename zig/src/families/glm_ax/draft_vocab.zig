//! Original affine rows for a prompt-specific auxiliary vocabulary. Target weights are shared as before.
const std = @import("std");
const mtl = @import("metal");
const Linear = @import("weights.zig").Linear;

/// The local lexicon contains sorted, little-endian uint32 token IDs (native on Apple Silicon).
pub fn readSeed(gpa: std.mem.Allocator, path: [*:0]const u8, count: usize, vocab: usize) ![]u32 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return error.CannotOpenDraftVocabulary;
    defer _ = std.c.close(fd);
    const ids = try gpa.alloc(u32, count);
    errdefer gpa.free(ids);
    const bytes = std.mem.sliceAsBytes(ids);
    var at: usize = 0;
    while (at < bytes.len) {
        const n = std.c.read(fd, bytes[at..].ptr, bytes.len - at);
        if (n <= 0) return error.InvalidDraftVocabulary;
        at += @intCast(n);
    }
    var extra: [1]u8 = undefined;
    if (std.c.read(fd, &extra, 1) != 0) return error.InvalidDraftVocabulary;
    for (ids, 0..) |id, i| if (id >= vocab or (i != 0 and id <= ids[i - 1])) return error.InvalidDraftVocabulary;
    return ids;
}

pub const Packed = struct {
    storage: mtl.Buffer,
    owns_storage: bool = true,
    projection: Linear,
    ids: []u32,
    fixed: usize,
    cursor: usize,
    present: []u8,
    inserted: usize = 0,
    proposals: usize = 0,
    reached: usize = 0,
    hits: usize = 0,

    fn useHi4Draft(head: Linear) bool {
        if (head.group != 2049 or head.bits != 8 or (head.k % 32) != 0) return false;
        if (std.c.getenv("GLM_AX_DRAFT_HI4")) |v| {
            if (std.mem.eql(u8, std.mem.span(v), "0")) return false;
        }
        return true;
    }

    pub fn reserveBytes(head: Linear, head_tail: ?Linear, base: usize, extra: usize) usize {
        const total_v = head.n + (if (head_tail) |t| t.n else 0);
        const n = @min(total_v, base + 1024 + extra);
        const is_sioq = head.group >= 1024;
        const sioq_hi4 = is_sioq and head.bits == 4;
        if (useHi4Draft(head) or sioq_hi4) {
            const wb = head.k / 2;
            const sub_b = head.k / 32;
            return n * (wb + 2 + sub_b + @sizeOf(u32)) + 16 + if (extra > 0) total_v else 0;
        }
        const sb: usize = if (is_sioq) 2 else 4 * head.k / head.group;
        return n * (head.k * head.bits / 8 + sb + @sizeOf(u32)) + if (extra > 0) total_v else 0;
    }

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, head: Linear, head_tail: ?Linear, base: usize, seed: ?[]const u32, prompt: []const u32, extra: usize) !Packed {
        // Add up to 1024 distinct prompt IDs to an independent base list or the lowest token IDs.
        const total_v = head.n + (if (head_tail) |t| t.n else 0);
        const limit = @min(total_v, base + 1024);
        const table = try gpa.alloc(bool, total_v);
        defer gpa.free(table);
        @memset(table, false);
        if (seed) |ids| {
            for (ids) |id| table[id] = true;
        } else @memset(table[0..base], true);
        var n = base;
        for (prompt) |id| {
            if (id >= total_v) return error.InvalidGlmToken;
            if (n < limit and !table[id]) {
                table[id] = true;
                n += 1;
            }
        }
        const aligned = std.mem.alignForward(usize, n, 8);
        for (table) |*included| {
            if (n == aligned) break;
            if (!included.*) {
                included.* = true;
                n += 1;
            }
        }
        const fixed = n;
        n = @min(total_v, fixed + extra);
        const hi4_draft = useHi4Draft(head) or (head_tail != null and head.group >= 1024);
        const is_sioq = head.group >= 1024;
        const sioq_hi4 = is_sioq and head.bits == 4;
        const wb: usize = if (hi4_draft) head.k / 2 else head.k * head.bits / 8;
        const sb: usize = if (is_sioq) 2 else head.k / head.group * 2;
        const sub_b: usize = if (hi4_draft or sioq_hi4) head.k / 32 else if (is_sioq) 0 else sb;
        const w_bytes = n * wb;
        const s_off = w_bytes;
        const b_off = if (hi4_draft or sioq_hi4) s_off + n * sb else if (is_sioq) s_off else s_off + n * sb;
        const ids_bytes = std.mem.alignForward(usize, b_off + n * sub_b, @alignOf(u32));
        const present_off = ids_bytes + n * @sizeOf(u32);
        const storage = try device.buffer(present_off + if (extra > 0) total_v else 0, mtl.ResourceOptions.shared);
        errdefer storage.deinit();
        const dest = storage.contents();
        const ids: []u32 = @as([*]u32, @ptrCast(@alignCast(dest + ids_bytes)))[0..n];
        var w = head;
        w.w = storage;
        w.scales = storage;
        w.biases = storage;
        w.w_off = 0;
        w.s_off = s_off;
        w.b_off = b_off;
        w.n = n;
        if (hi4_draft) {
            w.bits = 4;
            w.group = 4097; // HI4_HWIDE_GROUP
        }
        const present = (dest + present_off)[0..if (extra > 0) total_v else 0];
        var pack = Packed{ .storage = storage, .projection = w, .ids = ids, .present = present, .cursor = fixed, .fixed = fixed };
        if (present.len != 0) @memset(present, 0);
        var idx: usize = 0;
        for (table, 0..) |included, id| {
            if (!included) continue;
            ids[idx] = @intCast(id);
            if (present.len != 0) present[id] = 1;
            idx += 1;
        }
        std.debug.assert(idx == fixed);
        for (table, 0..) |included, id| {
            if (idx == n) break;
            if (!included) {
                ids[idx] = @intCast(id);
                if (present.len != 0) present[id] = 1;
                idx += 1;
            }
        }
        std.debug.assert(idx == n);
        if (hi4_draft) {
            // Parallel pack into HI4_HWIDE_U4 across up to 16 threads (quantize HI8 core rows, direct memcpy HI4 tail rows!)
            const Worker = struct {
                pack_ptr: *Packed,
                head_w: Linear,
                tail_w: ?Linear,
                lo: usize,
                hi: usize,
                fn run(self: @This()) void {
                    for (self.lo..self.hi) |slot| {
                        self.pack_ptr.copyRowData(self.head_w, self.tail_w, slot, self.pack_ptr.ids[slot]);
                    }
                }
            };
            const n_threads: usize = @min(@as(usize, 16), @max(@as(usize, 1), n / 2048));
            var threads: [16]?std.Thread = @splat(null);
            const chunk = (n + n_threads - 1) / n_threads;
            for (1..n_threads) |ti| {
                const lo = ti * chunk;
                const hi = @min(n, lo + chunk);
                if (lo < hi) {
                    threads[ti] = std.Thread.spawn(.{}, Worker.run, .{Worker{ .pack_ptr = &pack, .head_w = head, .tail_w = head_tail, .lo = lo, .hi = hi }}) catch null;
                    if (threads[ti] == null) {
                        for (lo..hi) |slot| pack.copyRowData(head, head_tail, slot, ids[slot]);
                    }
                }
            }
            for (0..@min(n, chunk)) |slot| pack.copyRowData(head, head_tail, slot, ids[slot]);
            for (threads[1..n_threads]) |th| if (th) |t| t.join();
        } else {
            for (0..n) |slot| pack.copyRowData(head, head_tail, slot, ids[slot]);
        }
        return pack;
    }

    fn quantizeHi8ToHi4Row(p: *Packed, head: Linear, slot: usize, id: u32) void {
        const k = head.k;
        const wb = k / 2;
        const sub_b = k / 32;
        const n_blk = k / 16;
        const src_w: [*]const i8 = @ptrCast(head.w.contents() + head.w_off + id * k);
        const src_s_f16: f16 = @as(*const f16, @ptrCast(@alignCast(head.scales.contents() + head.s_off + id * 2))).*;
        const src_s: f32 = @floatCast(src_s_f16);
        const dest = p.storage.contents();
        const dst_w = (dest + slot * wb)[0..wb];
        const dst_s: *f16 = @ptrCast(@alignCast(dest + p.projection.s_off + slot * 2));
        const dst_sub = (dest + p.projection.b_off + slot * sub_b)[0..sub_b];

        var blk_max: [1024]u8 = undefined;
        var row_max: u8 = 0;
        for (0..n_blk) |b| {
            var bm: u8 = 0;
            const base = b * 16;
            for (0..16) |j| {
                const v: i16 = src_w[base + j];
                const a: u8 = @intCast(if (v < 0) -v else v);
                if (a > bm) bm = a;
            }
            blk_max[b] = bm;
            if (bm > row_max) row_max = bm;
        }
        if (row_max == 0 or src_s == 0.0) {
            @memset(dst_w, 0x88);
            dst_s.* = @floatCast(@as(f32, 0.0));
            @memset(dst_sub, 0);
            return;
        }
        const super_unit: f32 = @as(f32, @floatFromInt(row_max)) / (16.0 * 7.0);
        const s_hi4_f16: f16 = @floatCast(super_unit * src_s);
        dst_s.* = s_hi4_f16;
        const eff_s: f32 = @floatCast(s_hi4_f16);
        const eff_unit: f32 = if (eff_s != 0.0) (eff_s / src_s) else super_unit;

        for (0..sub_b) |sb| {
            const b0 = sb * 2;
            const b1 = b0 + 1;
            const m0_f = @ceil(@as(f32, @floatFromInt(blk_max[b0])) / (7.0 * eff_unit));
            const m1_f = @ceil(@as(f32, @floatFromInt(blk_max[b1])) / (7.0 * eff_unit));
            const m0: u32 = @intFromFloat(std.math.clamp(m0_f, 1.0, 16.0));
            const m1: u32 = @intFromFloat(std.math.clamp(m1_f, 1.0, 16.0));
            dst_sub[sb] = @as(u8, @intCast(m0 - 1)) | (@as(u8, @intCast(m1 - 1)) << 4);
            const inv0: f32 = 1.0 / (@as(f32, @floatFromInt(m0)) * eff_unit);
            const inv1: f32 = 1.0 / (@as(f32, @floatFromInt(m1)) * eff_unit);
            const base0 = b0 * 16;
            const wbase0 = b0 * 8;
            for (0..8) |j| {
                const v0: f32 = @floatFromInt(src_w[base0 + j * 2]);
                const v1: f32 = @floatFromInt(src_w[base0 + j * 2 + 1]);
                const q0: u8 = @intFromFloat(std.math.clamp(@round(v0 * inv0), -8.0, 7.0) + 8.0);
                const q1: u8 = @intFromFloat(std.math.clamp(@round(v1 * inv0), -8.0, 7.0) + 8.0);
                dst_w[wbase0 + j] = q0 | (q1 << 4);
            }
            const base1 = b1 * 16;
            const wbase1 = b1 * 8;
            for (0..8) |j| {
                const v0: f32 = @floatFromInt(src_w[base1 + j * 2]);
                const v1: f32 = @floatFromInt(src_w[base1 + j * 2 + 1]);
                const q0: u8 = @intFromFloat(std.math.clamp(@round(v0 * inv1), -8.0, 7.0) + 8.0);
                const q1: u8 = @intFromFloat(std.math.clamp(@round(v1 * inv1), -8.0, 7.0) + 8.0);
                dst_w[wbase1 + j] = q0 | (q1 << 4);
            }
        }
    }

    fn copyRowData(p: *Packed, head: Linear, head_tail: ?Linear, slot: usize, id: u32) void {
        if (id >= head.n) {
            const tail = head_tail.?;
            const tid: usize = id - head.n;
            const wb = tail.k / 2;
            const sub_b = tail.k / 32;
            const dest = p.storage.contents();
            @memcpy((dest + slot * wb)[0..wb], (tail.w.contents() + tail.w_off + tid * wb)[0..wb]);
            @memcpy((dest + p.projection.s_off + slot * 2)[0..2], (tail.scales.contents() + tail.s_off + tid * 2)[0..2]);
            @memcpy((dest + p.projection.b_off + slot * sub_b)[0..sub_b], (tail.biases.contents() + tail.b_off + tid * sub_b)[0..sub_b]);
            return;
        }
        if (p.projection.group == 4097 and head.group == 2049 and head.bits == 8) {
            p.quantizeHi8ToHi4Row(head, slot, id);
            return;
        }
        const is_sioq = head.group >= 1024;
        const sioq_hi4 = is_sioq and head.bits == 4;
        const wb = head.k * head.bits / 8;
        const sb: usize = if (is_sioq) 2 else head.k / head.group * 2;
        const dest = p.storage.contents();
        @memcpy((dest + slot * wb)[0..wb], (head.w.contents() + head.w_off + id * wb)[0..wb]);
        @memcpy((dest + p.projection.s_off + slot * sb)[0..sb], (head.scales.contents() + head.s_off + id * sb)[0..sb]);
        if (sioq_hi4) {
            const sub_b = head.k / 32;
            @memcpy((dest + p.projection.b_off + slot * sub_b)[0..sub_b], (head.biases.contents() + head.b_off + id * sub_b)[0..sub_b]);
        } else if (!is_sioq) {
            @memcpy((dest + p.projection.b_off + slot * sb)[0..sb], (head.biases.contents() + head.b_off + id * sb)[0..sb]);
        }
    }

    fn copyRow(p: *Packed, head: Linear, head_tail: ?Linear, slot: usize, id: u32) void {
        p.copyRowData(head, head_tail, slot, id);
        p.ids[slot] = id;
        if (p.present.len != 0) p.present[id] = 1;
    }

    pub fn learn(p: *Packed, head: Linear, head_tail: ?Linear, id: u32) void {
        if (p.fixed == p.ids.len or p.present[id] != 0) return;
        p.present[p.ids[p.cursor]] = 0;
        p.copyRow(head, head_tail, p.cursor, id);
        p.present[id] = 2;
        p.inserted += 1;
        p.cursor += 1;
        if (p.cursor == p.ids.len) p.cursor = p.fixed;
    }

    /// Near alternatives at a reached target correction or bonus. The complete GLM
    /// verifier has already produced this row, so only the shortlist is modified.
    pub fn learnAlternatives(p: *Packed, head: Linear, head_tail: ?Linear, scores: []const u16, winner: u32) void {
        if (p.fixed == p.ids.len) return;
        const peak: f32 = @bitCast(@as(u32, scores[winner]) << 16);
        if (!(peak > 2 and std.math.isFinite(peak))) return;
        const threshold: u16 = @truncate(@as(u32, @bitCast(peak - 2)) >> 16);
        const V = @Vector(16, u16);
        var added: usize = 0;
        var i: usize = 0;
        while (i + 16 <= scores.len) : (i += 16) {
            const words: V = scores[i..][0..16].*;
            var mask = @as(u16, @bitCast(words >= @as(V, @splat(threshold)))) &
                @as(u16, @bitCast(words < @as(V, @splat(0x7f80))));
            while (mask != 0) {
                const id: u32 = @intCast(i + @ctz(mask));
                if (p.present[id] == 0) {
                    p.learn(head, head_tail, id);
                    added += 1;
                    if (added == 64) return;
                }
                mask &= mask - 1;
            }
        }
        for (scores[i..], i..) |word, id| {
            if (word >= threshold and word < 0x7f80) p.learn(head, head_tail, @intCast(id));
        }
    }
};
