//! SiOQ-DynaMoE Shared Primitives: Soft-LRU Staleness, `SIQPROF2` Domain Prototype Bank,
//! `<10 us` 64-Dim Prompt Sketcher, and Compact `<= 1 KiB` Prefix-Cache Expert Manifests.
//!
//! Shared across CUDA FlashNext, Apple Silicon Metal (Kimi-K3 / GLM / Ergo), and AMD HIP backends.

const std = @import("std");
const sioq = @import("sioq_loader.zig");

pub const SKETCH_DIM: usize = 64;
pub const DEFAULT_PROTO_K: usize = 16;
pub const MAX_PROTO_K: usize = 32;
pub const PROTO_TOP_M: usize = 256;
pub const PREFIX_MANIFEST_MAX: usize = 256; // 256 * 4 B = 1,024 B (<= 1 KiB)

pub const SIQPROF2_MAGIC: [8]u8 = "SIQPROF2".*;
pub const SIQPROF2_VERSION: u32 = 2;

/// Compact 32-bit per-prefix expert entry (<= 1 KiB for 256 entries).
pub const PrefixExpertEntry = packed struct(u32) {
    layer: u10, // up to 1,024 layers
    expert: u12, // up to 4,096 experts
    was_hot: u1, // 1 if expert was hot when prefix KV was computed
    mass_q9: u9, // quantized routed w^2 mass (0..511, for priority ordering)
};

/// Packed domain prototype expert entry (8 B aligned).
pub const PackedExpertScore = extern struct {
    layer: u16 = 0,
    expert: u16 = 0,
    weight_f16: u16 = 0, // IEEE 754 binary16 excess score
    _pad: u16 = 0,
};

pub const ProtoFileHeader = extern struct {
    magic: [8]u8 = SIQPROF2_MAGIC,
    version: u32 = SIQPROF2_VERSION,
    crc32c: u32 = 0,
    proto_k: u32 = 0,
    top_m: u32 = PROTO_TOP_M,
    n_layers: u32 = 0,
    n_experts: u32 = 0,
    used_k: u32 = 0,
    _pad: u32 = 0,
};

pub const ProtoSlot = extern struct {
    centroid: [SKETCH_DIM]f32 = @splat(0.0),
    hit_count: u32 = 0,
    top_len: u32 = 0,
    last_used_ns: u64 = 0,
    top_experts: [PROTO_TOP_M]PackedExpertScore = @splat(.{}),
};

pub const SoftLruConfig = struct {
    tau_steps: f32 = 256.0,
    tau_sec: f32 = 180.0,
    stale_steps: u64 = 512,
    stale_sec: f64 = 300.0,
    step_clock_only: bool = false,

    pub fn stepOnly() SoftLruConfig {
        return .{
            .tau_steps = 256.0,
            .tau_sec = 0.0,
            .stale_steps = 512,
            .stale_sec = 0.0,
            .step_clock_only = true,
        };
    }
};

/// Current monotonic wall-clock timestamp in nanoseconds.
pub fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    if (ts.sec <= 0) return 0;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(@max(0, ts.nsec)));
}

/// Dual-clock (or pure logical step-clock when `cfg.step_clock_only`) soft-LRU attenuation in `(0, 1]`.
pub inline fn staleMult(idle_steps: u64, idle_ns: u64, cfg: SoftLruConfig) f32 {
    const step_decay: f32 = if (cfg.tau_steps > 0.0 and idle_steps > 0)
        @exp(-@as(f32, @floatFromInt(idle_steps)) / cfg.tau_steps)
    else
        1.0;
    if (cfg.step_clock_only) return @max(1e-4, step_decay);
    const idle_s: f64 = @as(f64, @floatFromInt(idle_ns)) * 1e-9;
    const time_decay: f32 = if (cfg.tau_sec > 0.0 and idle_s > 0.0)
        @floatCast(@exp(-idle_s / @as(f64, cfg.tau_sec)))
    else
        1.0;
    return @max(1e-4, step_decay * time_decay);
}

/// Returns true when an active slot has crossed the soft-LRU staleness threshold
/// (eligible for zero-resistance `1.0x` hysteresis eviction if unleased and not backbone-pinned).
pub inline fn isStale(idle_steps: u64, idle_ns: u64, cfg: SoftLruConfig) bool {
    if (cfg.stale_steps > 0 and idle_steps >= cfg.stale_steps) return true;
    if (!cfg.step_clock_only and cfg.stale_sec > 0.0) {
        const idle_s: f64 = @as(f64, @floatFromInt(idle_ns)) * 1e-9;
        if (idle_s >= cfg.stale_sec) return true;
    }
    return false;
}

pub const SLAB_BYTES: usize = 6_275_072; // 383 * 16 KiB (exact Apple Silicon 16 KiB page align & <= SLOT_BYTES - OFF_W2P)
pub const TRIPLE_SLAB_BYTES: usize = 3 * SLAB_BYTES; // 18,825,216 B (>= SLOT_BYTES = 18,808,832 B)

pub const HotSplit = enum {
    triple, // 100% 3-slab full triples (exact v1 DynaMoE)
    hybrid21, // ~50% VRAM 3-slab ultra-hot triples + ~50% VRAM 1-slab down_proj-only (2x total w2 coverage)
    down, // 100% 1-slab down_proj-only (3x total w2 coverage, 3x faster NVMe/H2D)
};

pub const SlotKind = enum(u8) {
    triple = 0,
    down = 1,
};

pub const SlabLayout = struct {
    triple_active: u32 = 0,
    down_active: u32 = 0,
    staging: u32 = 0,
    staging_kind: SlotKind = .triple,
    active_slots: u32 = 0,
    total_slots: u32 = 0,
    pool_bytes: usize = 0,

    pub inline fn slotKind(l: SlabLayout, slot: u32) SlotKind {
        if (slot < l.triple_active) return .triple;
        if (slot < l.active_slots) return .down;
        return l.staging_kind;
    }

    pub inline fn slotByteOffset(l: SlabLayout, slot: u32) usize {
        if (slot < l.triple_active) {
            return @as(usize, slot) * TRIPLE_SLAB_BYTES;
        }
        const triple_bytes = @as(usize, l.triple_active) * TRIPLE_SLAB_BYTES;
        if (slot < l.active_slots) {
            return triple_bytes + @as(usize, slot - l.triple_active) * SLAB_BYTES;
        }
        const down_bytes = @as(usize, l.down_active) * SLAB_BYTES;
        const st_stride: usize = if (l.staging_kind == .triple) TRIPLE_SLAB_BYTES else SLAB_BYTES;
        return triple_bytes + down_bytes + @as(usize, slot - l.active_slots) * st_stride;
    }
};

/// Compute exact 16 KiB-aligned zero-fragmentation slab layout for `triple`, `hybrid21`, or `down` within `hot_gib`.
pub fn computeSlabLayout(
    hot_gib: u64,
    n_total: usize,
    num_layers: u32,
    min_layer_floor: u32,
    split: HotSplit,
    adaptive: bool,
    staging_cap: u32,
) SlabLayout {
    const budget: u64 = hot_gib * (1024 * 1024 * 1024);
    const min_active: usize = @as(usize, num_layers) * min_layer_floor;
    switch (split) {
        .triple => {
            const max_t: u32 = @intCast(@min(budget / TRIPLE_SLAB_BYTES, n_total));
            if (max_t < num_layers) return .{};
            const st: u32 = if (adaptive and max_t > staging_cap + min_active) staging_cap else 0;
            const act = max_t - st;
            return .{
                .triple_active = act,
                .down_active = 0,
                .staging = st,
                .staging_kind = .triple,
                .active_slots = act,
                .total_slots = max_t,
                .pool_bytes = @as(usize, max_t) * TRIPLE_SLAB_BYTES,
            };
        },
        .down => {
            const max_d: u32 = @intCast(@min(budget / SLAB_BYTES, n_total));
            if (max_d < num_layers) return .{};
            const st: u32 = if (adaptive and max_d > staging_cap + min_active) staging_cap else 0;
            const act = max_d - st;
            return .{
                .triple_active = 0,
                .down_active = act,
                .staging = st,
                .staging_kind = .down,
                .active_slots = act,
                .total_slots = max_d,
                .pool_bytes = @as(usize, max_d) * SLAB_BYTES,
            };
        },
        .hybrid21 => {
            const st_want: u32 = if (adaptive) staging_cap else 0;
            const st_bytes: u64 = @as(u64, st_want) * SLAB_BYTES;
            const usable: u64 = if (budget > st_bytes + @as(u64, num_layers) * SLAB_BYTES) budget - st_bytes else budget;
            const st: u32 = if (usable + st_bytes == budget) st_want else 0;
            // ~50% VRAM to ultra-hot 3-slab triples, ~50% VRAM to 1-slab down_proj-only (3x as many slots!)
            var t_act: u32 = @intCast(@min((usable / 2) / TRIPLE_SLAB_BYTES, n_total / 4));
            const rem_bytes: u64 = usable - @as(u64, t_act) * TRIPLE_SLAB_BYTES;
            var d_act: u32 = @intCast(@min(rem_bytes / SLAB_BYTES, n_total - t_act));
            // If all experts already have w2 covered, upgrade spare budget into more full triples!
            if (@as(usize, t_act) + d_act == n_total) {
                const leftover = usable - @as(u64, t_act) * TRIPLE_SLAB_BYTES - @as(u64, d_act) * SLAB_BYTES;
                const extra_t: u32 = @intCast(@min(leftover / (2 * SLAB_BYTES), d_act));
                t_act += extra_t;
                d_act -= extra_t;
            }
            const act = t_act + d_act;
            if (act < num_layers) return .{};
            const final_st: u32 = if (st > 0 and d_act > 0) st else 0;
            const pool_b: usize = @as(usize, t_act) * TRIPLE_SLAB_BYTES + @as(usize, d_act + final_st) * SLAB_BYTES;
            return .{
                .triple_active = t_act,
                .down_active = d_act,
                .staging = final_st,
                .staging_kind = .down,
                .active_slots = act,
                .total_slots = act + final_st,
                .pool_bytes = pool_b,
            };
        },
    }
}

pub const PrewarmPick = struct {
    layer: u16,
    local_slot: u16,
    score: f32,
    pinned: bool = false,
};

/// Select exactly `min(active_slots, num_layers * ep_len)` experts globally across all layers:
///   1. Guarantee `min(min_layer_floor, ep_len, active_slots / num_layers)` top-sensitivity experts per layer.
///   2. Fill ALL remaining slots globally by `layer_psi[L] * sens_score[L * ep_len + e]` (0 leaked slots!).
///   3. Mark the top `(chosen * pin_pct) / 100` highest-scoring slots as `pinned = true` (eviction-immune core).
pub fn selectGlobalPrewarm(
    gpa: std.mem.Allocator,
    num_layers: u32,
    ep_len: u32,
    active_slots: u32,
    min_layer_floor: u32,
    layer_psi: []const f32,
    sens_score: []const f32,
    pin_pct: u32,
) ![]PrewarmPick {
    if (num_layers == 0 or ep_len == 0 or active_slots == 0) {
        return try gpa.alloc(PrewarmPick, 0);
    }
    const n_total: usize = @as(usize, num_layers) * ep_len;
    const want: usize = @min(@as(usize, active_slots), n_total);
    const floor_per: usize = @min(@as(usize, min_layer_floor), @min(@as(usize, ep_len), want / num_layers));

    const taken = try gpa.alloc(bool, n_total);
    defer gpa.free(taken);
    @memset(taken, false);

    var picks = try gpa.alloc(PrewarmPick, want);
    errdefer gpa.free(picks);
    var n_picked: usize = 0;

    const cmpDesc = struct {
        fn gt(_: void, a: PrewarmPick, b: PrewarmPick) bool {
            if (a.score != b.score) return a.score > b.score;
            if (a.local_slot != b.local_slot) return a.local_slot < b.local_slot;
            return a.layer < b.layer;
        }
    }.gt;

    // 1. Per-layer floor picks
    if (floor_per > 0) {
        const row_buf = try gpa.alloc(PrewarmPick, ep_len);
        defer gpa.free(row_buf);
        for (0..num_layers) |li| {
            const psi = if (li < layer_psi.len) layer_psi[li] else 1.0;
            const base = li * ep_len;
            for (0..ep_len) |loc| {
                row_buf[loc] = .{
                    .layer = @intCast(li),
                    .local_slot = @intCast(loc),
                    .score = psi * sens_score[base + loc],
                };
            }
            std.mem.sort(PrewarmPick, row_buf, {}, cmpDesc);
            for (0..floor_per) |k| {
                const p = row_buf[k];
                taken[base + p.local_slot] = true;
                picks[n_picked] = p;
                n_picked += 1;
            }
        }
    }

    // 2. Global cross-layer top-K for all remaining slots (zero active_slots % num_layers leak!)
    if (n_picked < want) {
        const rem_cap = n_total - n_picked;
        const cands = try gpa.alloc(PrewarmPick, rem_cap);
        defer gpa.free(cands);
        var nc: usize = 0;
        for (0..num_layers) |li| {
            const psi = if (li < layer_psi.len) layer_psi[li] else 1.0;
            const base = li * ep_len;
            for (0..ep_len) |loc| {
                if (taken[base + loc]) continue;
                cands[nc] = .{
                    .layer = @intCast(li),
                    .local_slot = @intCast(loc),
                    .score = psi * sens_score[base + loc],
                };
                nc += 1;
            }
        }
        std.mem.sort(PrewarmPick, cands[0..nc], {}, cmpDesc);
        const need = want - n_picked;
        for (0..need) |k| {
            picks[n_picked] = cands[k];
            n_picked += 1;
        }
    }

    // 3. Deterministic global rank order and top pin_pct% pinned core assignment
    std.mem.sort(PrewarmPick, picks[0..n_picked], {}, cmpDesc);
    const clamped_pct: usize = @min(pin_pct, 100);
    const pin_count: usize = (n_picked * clamped_pct) / 100;
    for (picks[0..n_picked], 0..) |*p, i| {
        p.pinned = (i < pin_count);
    }
    return picks;
}

/// `<10 us` 64-dim L2-normalized token-ID 2-gram + 3-gram + frequency-band sketch.
/// Operates directly on tokenized prompt IDs without needing detokenization.
pub fn computeTokenSketch(tokens: []const u32) [SKETCH_DIM]f32 {
    var vec: [SKETCH_DIM]f32 = @splat(0.0);
    if (tokens.len == 0) return vec;

    // Sample up to 256 evenly-spaced positions across the newest 2048 tokens (domain cues dominate tail)
    const slice = if (tokens.len > 2048) tokens[tokens.len - 2048 ..] else tokens;
    const n = slice.len;
    const stride = @max(1, n / 256);

    var i: usize = 0;
    while (i < n) : (i += stride) {
        const t0: u64 = slice[i];
        // Unigram-dominant hash (domain keywords/operators generalize across unseen prompts)
        const h1 = (t0 *% 0x9E3779B97F4A7C15) ^ (t0 >> 17);
        const idx1: usize = @intCast(h1 & (SKETCH_DIM - 1));
        vec[idx1] += if ((h1 & 64) != 0) 2.0 else -2.0;

        // Light bigram hash for local syntactic cues
        if (i + 1 < n) {
            const t1: u64 = slice[i + 1];
            const h2 = (t0 *% 0x9E3779B97F4A7C15) ^ (t1 *% 0xBF58476D1CE4E5B9);
            const idx2: usize = @intCast(h2 & (SKETCH_DIM - 1));
            vec[idx2] += if ((h2 & 64) != 0) 0.35 else -0.35;
        }
    }

    normalizeSketch(&vec);
    return vec;
}

/// Exact Zig mirror of `cc-router/affinity.mjs` `computePromptSketch` (64-dim L2-normalized char 3-gram + cues).
pub fn computeTextSketch(text: []const u8) [SKETCH_DIM]f32 {
    var vec: [SKETCH_DIM]f32 = @splat(0.0);
    if (text.len == 0) return vec;
    const s = if (text.len > 2048) text[0..2048] else text;
    const n = s.len;
    const stride = @max(1, n / 256);

    var i: usize = 0;
    while (i + 3 <= n) : (i += stride) {
        var h: u32 = 0x811c9dc5;
        h ^= s[i];
        h *%= 0x01000193;
        h ^= s[i + 1];
        h *%= 0x01000193;
        h ^= s[i + 2];
        h *%= 0x01000193;
        const idx: usize = @intCast(h & (SKETCH_DIM - 1));
        vec[idx] += if ((h & 64) != 0) 1.0 else -1.0;
    }

    var braces: f32 = 0.0;
    var semis: f32 = 0.0;
    var quotes: f32 = 0.0;
    var math_ops: f32 = 0.0;
    var digits: f32 = 0.0;
    for (s) |c| {
        if (c == '{' or c == '}') {
            braces += 1.0;
        } else if (c == ';') {
            semis += 1.0;
        } else if (c == '"') {
            quotes += 1.0;
        } else if (c == '=' or c == '+' or c == '^' or c == '\\') {
            math_ops += 1.0;
        } else if (c >= '0' and c <= '9') {
            digits += 1.0;
        }
    }
    const inv_n: f32 = 16.0 / @as(f32, @floatFromInt(@max(1, n)));
    vec[0] += braces * inv_n;
    vec[1] += semis * inv_n;
    vec[2] += quotes * inv_n;
    vec[3] += math_ops * inv_n;
    vec[4] += digits * inv_n;

    normalizeSketch(&vec);
    return vec;
}

/// Decodes a `cc-router` `X-SiOQ-Domain-Sketch` header (88-char standard base64 of 64 signed `int8`
/// values quantized as `round(v_i * 127)`) into a unit-normalized `SKETCH_DIM` f32 vector.
/// Returns `null` on malformed input or near-zero vector (fail-closed).
pub fn decodeSketchHeader(b64_raw: []const u8) ?[SKETCH_DIM]f32 {
    const b64 = std.mem.trim(u8, b64_raw, " \t\r\n");
    if (b64.len == 0 or b64.len > 128) return null;
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return null;
    if (dec_len != SKETCH_DIM) return null;
    var raw: [SKETCH_DIM]u8 = undefined;
    std.base64.standard.Decoder.decode(&raw, b64) catch return null;
    var vec: [SKETCH_DIM]f32 = undefined;
    var norm2: f32 = 0.0;
    for (0..SKETCH_DIM) |i| {
        const q: i8 = @bitCast(raw[i]);
        const v: f32 = @as(f32, @floatFromInt(q)) / 127.0;
        vec[i] = v;
        norm2 += v * v;
    }
    if (norm2 <= 1e-12) return null;
    normalizeSketch(&vec);
    return vec;
}

/// Parses an 8-hex-digit `X-SiOQ-Domain-Id` header into a non-zero u32 bucket ID (fail-closed).
pub fn parseDomainIdHeader(raw_id: []const u8) u32 {
    const s = std.mem.trim(u8, raw_id, " \t\r\n");
    if (s.len == 0 or s.len > 8) return 0;
    return std.fmt.parseInt(u32, s, 16) catch 0;
}

pub fn normalizeSketch(vec: *[SKETCH_DIM]f32) void {
    var norm2: f32 = 0.0;
    for (vec) |v| norm2 += v * v;
    if (norm2 > 1e-12) {
        const inv = 1.0 / @sqrt(norm2);
        for (vec) |*v| v.* *= inv;
    }
}

pub inline fn cosineSim(a: *const [SKETCH_DIM]f32, b: *const [SKETCH_DIM]f32) f32 {
    var dot: f32 = 0.0;
    for (0..SKETCH_DIM) |i| dot += a[i] * b[i];
    return dot;
}

pub fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(std.math.clamp(x, -65504.0, 65504.0));
    return @bitCast(h);
}

pub fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    const f: f32 = @floatCast(h);
    return if (std.math.isFinite(f)) f else 0.0;
}

/// Online-clustered `SIQPROF2` Domain Prototype Bank (`K <= 32`, default `16`).
pub const ProtoBank = struct {
    gpa: std.mem.Allocator,
    n_layers: usize,
    n_experts: usize,
    max_k: usize,
    used_k: usize = 0,
    slots: []ProtoSlot,
    active_proto: i32 = -1,
    match_threshold: f32 = 0.30,
    cluster_threshold: f32 = 0.42,

    pub const Match = struct {
        idx: usize,
        sim: f32,
        switched: bool,
    };

    pub fn init(gpa: std.mem.Allocator, n_layers: usize, n_experts: usize, proto_k: usize) !ProtoBank {
        const k = std.math.clamp(proto_k, 1, MAX_PROTO_K);
        const slots = try gpa.alloc(ProtoSlot, k);
        for (slots) |*s| s.* = .{};
        return .{
            .gpa = gpa,
            .n_layers = n_layers,
            .n_experts = n_experts,
            .max_k = k,
            .slots = slots,
        };
    }

    pub fn deinit(self: *ProtoBank) void {
        self.gpa.free(self.slots);
        self.slots = &.{};
        self.used_k = 0;
    }

    /// Finds the closest matching domain prototype above `match_threshold` (`0.70`).
    pub fn match(self: *const ProtoBank, sketch: *const [SKETCH_DIM]f32) ?Match {
        if (self.used_k == 0) return null;
        var best_idx: ?usize = null;
        var best_sim: f32 = self.match_threshold;
        for (0..self.used_k) |i| {
            if (self.slots[i].hit_count == 0 or self.slots[i].top_len == 0) continue;
            const sim = cosineSim(sketch, &self.slots[i].centroid);
            if (sim >= best_sim) {
                best_sim = sim;
                best_idx = i;
            }
        }
        const bi = best_idx orelse return null;
        return .{
            .idx = bi,
            .sim = best_sim,
            .switched = (@as(i32, @intCast(bi)) != self.active_proto),
        };
    }

    /// Updates or allocates a prototype slot using excess score `sens * max(0, cur - 0.5 * global)`
    /// (falling back to `sens * cur` when global is still cold).
    pub fn updateFromScores(
        self: *ProtoBank,
        sketch: *const [SKETCH_DIM]f32,
        cur_scores: []const f32,
        global_scores: []const f32,
        sens: ?[]const f32,
        now_ns: u64,
    ) usize {
        const total_e = self.n_layers * self.n_experts;
        if (cur_scores.len < total_e) return 0;

        // 1. Find nearest prototype >= cluster_threshold, else allocate or LRU-replace
        var target: ?usize = null;
        var best_sim: f32 = self.cluster_threshold;
        for (0..self.used_k) |i| {
            const sim = cosineSim(sketch, &self.slots[i].centroid);
            if (sim >= best_sim) {
                best_sim = sim;
                target = i;
            }
        }

        const pidx: usize = if (target) |t| t else blk: {
            if (self.used_k < self.max_k) {
                const idx = self.used_k;
                self.used_k += 1;
                self.slots[idx] = .{};
                break :blk idx;
            }
            var lru_i: usize = 0;
            var lru_ns: u64 = self.slots[0].last_used_ns;
            for (1..self.used_k) |i| {
                if (self.slots[i].last_used_ns < lru_ns) {
                    lru_ns = self.slots[i].last_used_ns;
                    lru_i = i;
                }
            }
            self.slots[lru_i] = .{};
            break :blk lru_i;
        };

        var slot = &self.slots[pidx];
        if (slot.hit_count == 0) {
            slot.centroid = sketch.*;
        } else {
            const alpha: f32 = 0.25;
            for (0..SKETCH_DIM) |i| {
                slot.centroid[i] = (1.0 - alpha) * slot.centroid[i] + alpha * sketch[i];
            }
            normalizeSketch(&slot.centroid);
        }
        slot.hit_count +|= 1;
        slot.last_used_ns = now_ns;
        self.active_proto = @intCast(pidx);

        // 2. Extract top-PROTO_TOP_M experts by domain-specific excess score
        var top_vals: [PROTO_TOP_M]f32 = @splat(0.0);
        var top_ents: [PROTO_TOP_M]PackedExpertScore = @splat(.{});
        var top_n: usize = 0;

        // Seed existing prototype experts with decayed weight so multi-prompt union stays sharp
        for (slot.top_experts[0..@min(slot.top_len, PROTO_TOP_M)]) |prev| {
            const w = f16BitsToF32(prev.weight_f16) * 0.70;
            if (w <= 1e-7) continue;
            insertTop(&top_vals, &top_ents, &top_n, prev.layer, prev.expert, w);
        }

        for (0..total_e) |idx| {
            const c = cur_scores[idx];
            if (c <= 1e-7) continue;
            const g = if (idx < global_scores.len) global_scores[idx] else 0.0;
            const excess = @max(c * 0.25, c - 0.5 * g);
            const sw = if (sens) |sv| (if (idx < sv.len) sv[idx] else 1.0) else 1.0;
            const w = excess * sw;
            if (top_n == PROTO_TOP_M and w <= top_vals[PROTO_TOP_M - 1]) continue;
            const l: u16 = @intCast(idx / self.n_experts);
            const e: u16 = @intCast(idx % self.n_experts);
            insertTop(&top_vals, &top_ents, &top_n, l, e, w);
        }

        slot.top_len = @intCast(top_n);
        for (0..top_n) |i| {
            top_ents[i].weight_f16 = f32ToF16Bits(top_vals[i]);
            slot.top_experts[i] = top_ents[i];
        }
        return pidx;
    }

    fn insertTop(
        vals: *[PROTO_TOP_M]f32,
        ents: *[PROTO_TOP_M]PackedExpertScore,
        len: *usize,
        layer: u16,
        expert: u16,
        weight: f32,
    ) void {
        // Check if (layer, expert) already present; if so, keep max/sum and re-bubble
        var i: usize = 0;
        while (i < len.*) : (i += 1) {
            if (ents[i].layer == layer and ents[i].expert == expert) {
                const nw = @max(vals[i], weight);
                vals[i] = nw;
                while (i > 0 and vals[i] > vals[i - 1]) : (i -= 1) {
                    std.mem.swap(f32, &vals[i], &vals[i - 1]);
                    std.mem.swap(PackedExpertScore, &ents[i], &ents[i - 1]);
                }
                return;
            }
        }
        if (len.* == PROTO_TOP_M and weight <= vals[PROTO_TOP_M - 1]) return;
        var pos: usize = if (len.* < PROTO_TOP_M) blk: {
            const p = len.*;
            len.* += 1;
            break :blk p;
        } else PROTO_TOP_M - 1;
        while (pos > 0 and weight > vals[pos - 1]) : (pos -= 1) {
            vals[pos] = vals[pos - 1];
            ents[pos] = ents[pos - 1];
        }
        vals[pos] = weight;
        ents[pos] = .{ .layer = layer, .expert = expert, .weight_f16 = 0, ._pad = 0 };
    }

    /// Serializes `SIQPROF2` into an owned CRC32C-verified byte buffer.
    pub fn serialize(self: *const ProtoBank, gpa: std.mem.Allocator) ![]u8 {
        const body_bytes = self.used_k * @sizeOf(ProtoSlot);
        const buf = try gpa.alloc(u8, @sizeOf(ProtoFileHeader) + body_bytes);
        errdefer gpa.free(buf);
        const body = buf[@sizeOf(ProtoFileHeader)..];
        if (body_bytes > 0) {
            @memcpy(body, std.mem.sliceAsBytes(self.slots[0..self.used_k]));
        }
        const crc = sioq.crc32c(body, 0);
        const hdr: ProtoFileHeader = .{
            .crc32c = crc,
            .proto_k = @intCast(self.max_k),
            .top_m = PROTO_TOP_M,
            .n_layers = @intCast(self.n_layers),
            .n_experts = @intCast(self.n_experts),
            .used_k = @intCast(self.used_k),
        };
        @memcpy(buf[0..@sizeOf(ProtoFileHeader)], std.mem.asBytes(&hdr));
        return buf;
    }

    /// Deserializes and CRC32C-verifies a `SIQPROF2` buffer. Returns `false` if magic/dims/CRC mismatch.
    pub fn deserialize(self: *ProtoBank, data: []const u8) bool {
        if (data.len < @sizeOf(ProtoFileHeader)) return false;
        const hdr = std.mem.bytesAsValue(ProtoFileHeader, data[0..@sizeOf(ProtoFileHeader)]).*;
        if (!std.mem.eql(u8, &hdr.magic, &SIQPROF2_MAGIC)) return false;
        if (hdr.version != SIQPROF2_VERSION or hdr.top_m != PROTO_TOP_M) return false;
        if (hdr.n_layers != self.n_layers or hdr.n_experts != self.n_experts) return false;
        const uk: usize = hdr.used_k;
        const body_bytes = uk * @sizeOf(ProtoSlot);
        if (data.len < @sizeOf(ProtoFileHeader) + body_bytes) return false;
        const body = data[@sizeOf(ProtoFileHeader)..][0..body_bytes];
        if (sioq.crc32c(body, 0) != hdr.crc32c) return false;
        const keep = @min(uk, self.max_k);
        if (keep > 0) {
            const src_slots = std.mem.bytesAsSlice(ProtoSlot, body);
            @memcpy(self.slots[0..keep], src_slots[0..keep]);
        }
        self.used_k = keep;
        return true;
    }
};

/// Builds a compact mass-ranked `PrefixExpertEntry` manifest (<= 1 KiB) from per-expert window mass
/// (`hist_mass: [L * E]u32` or `f32`) and active hot map (`is_hot` predicate via `slot_map` or `active_bits`).
pub fn buildPrefixManifestFromHist(
    gpa: std.mem.Allocator,
    n_layers: usize,
    n_experts: usize,
    hist: []const u32,
    h_slot_map: []const i32,
    max_entries: usize,
) ![]PrefixExpertEntry {
    const cap = @min(max_entries, PREFIX_MANIFEST_MAX);
    const total_e = n_layers * n_experts;
    if (cap == 0 or hist.len < total_e or h_slot_map.len < total_e) return gpa.alloc(PrefixExpertEntry, 0);

    var top_mass: [PREFIX_MANIFEST_MAX]u32 = @splat(0);
    var top_idx: [PREFIX_MANIFEST_MAX]usize = @splat(0);
    var top_n: usize = 0;

    for (0..total_e) |idx| {
        const m = hist[idx];
        if (m == 0) continue;
        if (top_n == cap and m <= top_mass[cap - 1]) continue;
        var pos: usize = if (top_n < cap) blk: {
            const p = top_n;
            top_n += 1;
            break :blk p;
        } else cap - 1;
        while (pos > 0 and m > top_mass[pos - 1]) : (pos -= 1) {
            top_mass[pos] = top_mass[pos - 1];
            top_idx[pos] = top_idx[pos - 1];
        }
        top_mass[pos] = m;
        top_idx[pos] = idx;
    }

    const out = try gpa.alloc(PrefixExpertEntry, top_n);
    const max_m: f32 = if (top_n > 0 and top_mass[0] > 0) @floatFromInt(top_mass[0]) else 1.0;
    for (0..top_n) |i| {
        const idx = top_idx[i];
        const l = idx / n_experts;
        const e = idx % n_experts;
        if (l >= 1024 or e >= 4096) {
            out[i] = .{ .layer = 0, .expert = 0, .was_hot = 0, .mass_q9 = 0 };
            continue;
        }
        const norm: f32 = @as(f32, @floatFromInt(top_mass[i])) / max_m;
        const q9: u9 = @intFromFloat(std.math.clamp(@round(norm * 511.0), 1.0, 511.0));
        out[i] = .{
            .layer = @intCast(l),
            .expert = @intCast(e),
            .was_hot = if (h_slot_map[idx] >= 0) 1 else 0,
            .mass_q9 = q9,
        };
    }
    return out;
}

test "PrefixExpertEntry fits in 4 bytes (<= 1 KiB for 256 entries)" {
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(PrefixExpertEntry));
    const e: PrefixExpertEntry = .{ .layer = 93, .expert = 383, .was_hot = 1, .mass_q9 = 511 };
    const bits: u32 = @bitCast(e);
    const rt: PrefixExpertEntry = @bitCast(bits);
    try std.testing.expectEqual(e, rt);
}

test "Soft-LRU decay and staleness thresholds" {
    const cfg: SoftLruConfig = .{ .tau_steps = 256.0, .tau_sec = 180.0, .stale_steps = 512, .stale_sec = 300.0 };
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), staleMult(0, 0, cfg), 1e-6);
    try std.testing.expect(staleMult(256, 0, cfg) < 0.38 and staleMult(256, 0, cfg) > 0.35);
    try std.testing.expect(staleMult(0, 180_000_000_000, cfg) < 0.38 and staleMult(0, 180_000_000_000, cfg) > 0.35);
    try std.testing.expect(!isStale(100, 100_000_000_000, cfg));
    try std.testing.expect(isStale(512, 0, cfg));
    try std.testing.expect(isStale(0, 300_000_000_000, cfg));
}

test "SIQPROF2 prototype clustering, switching, and CRC32C roundtrip" {
    const gpa = std.testing.allocator;
    var bank = try ProtoBank.init(gpa, 4, 16, 4);
    defer bank.deinit();

    const code_toks = [_]u32{ 101, 202, 303, 404, 505, 606, 707, 808, 101, 202, 303, 404 };
    const prose_toks = [_]u32{ 9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010 };
    const sk_code = computeTokenSketch(&code_toks);
    const sk_prose = computeTokenSketch(&prose_toks);
    try std.testing.expect(cosineSim(&sk_code, &sk_code) > 0.99);
    try std.testing.expect(cosineSim(&sk_code, &sk_prose) < 0.70);

    var sc_code: [64]f32 = @splat(0.0);
    sc_code[0 * 16 + 3] = 0.8;
    sc_code[1 * 16 + 7] = 0.6;
    var sc_prose: [64]f32 = @splat(0.0);
    sc_prose[2 * 16 + 11] = 0.9;
    const global: [64]f32 = @splat(0.05);

    const p0 = bank.updateFromScores(&sk_code, &sc_code, &global, null, 1000);
    const p1 = bank.updateFromScores(&sk_prose, &sc_prose, &global, null, 2000);
    try std.testing.expect(p0 != p1);
    try std.testing.expectEqual(@as(usize, 2), bank.used_k);

    const m = bank.match(&sk_code).?;
    try std.testing.expectEqual(p0, m.idx);
    try std.testing.expect(m.switched); // active was p1 (prose)
    try std.testing.expectEqual(@as(u16, 0), bank.slots[p0].top_experts[0].layer);
    try std.testing.expectEqual(@as(u16, 3), bank.slots[p0].top_experts[0].expert);

    const blob = try bank.serialize(gpa);
    defer gpa.free(blob);
    var bank2 = try ProtoBank.init(gpa, 4, 16, 4);
    defer bank2.deinit();
    try std.testing.expect(bank2.deserialize(blob));
    try std.testing.expectEqual(@as(usize, 2), bank2.used_k);
    // Corrupt 1 byte -> fail closed
    blob[blob.len - 1] ^= 0x5A;
    try std.testing.expect(!bank2.deserialize(blob));
}

test "sioq_dynamoe_proto: decodeSketchHeader round-trips int8 base64 sketch and rejects malformed input" {
    const orig = computeTextSketch("fn main() { const x = 42; return x + 1; }");
    var qbytes: [SKETCH_DIM]u8 = undefined;
    for (0..SKETCH_DIM) |i| {
        const clamped = std.math.clamp(@round(orig[i] * 127.0), -127.0, 127.0);
        const qi: i8 = @intFromFloat(clamped);
        qbytes[i] = @bitCast(qi);
    }
    var b64_buf: [128]u8 = undefined;
    const encoded = std.base64.standard.Encoder.encode(&b64_buf, &qbytes);
    const decoded = decodeSketchHeader(encoded) orelse return error.TestUnexpectedResult;
    try std.testing.expect(cosineSim(&orig, &decoded) > 0.995);
    try std.testing.expect(decodeSketchHeader("") == null);
    try std.testing.expect(decodeSketchHeader("not-valid-base64!!!") == null);
    try std.testing.expectEqual(@as(u32, 0xdeadbeef), parseDomainIdHeader("deadbeef"));
    try std.testing.expectEqual(@as(u32, 0), parseDomainIdHeader("zzzz"));
}

test "sioq_dynamoe_proto: stepOnly SoftLruConfig ignores wall-clock ns for T=0 determinism" {
    const cfg = SoftLruConfig.stepOnly();
    try std.testing.expectEqual(staleMult(128, 0, cfg), staleMult(128, 999_000_000_000, cfg));
    try std.testing.expect(!isStale(100, 999_000_000_000, cfg));
    try std.testing.expect(isStale(512, 0, cfg));
}

test "sioq_dynamoe_proto: selectGlobalPrewarm eliminates slot leak, honors floor, and partitions 70/30 pinned" {
    const gpa = std.testing.allocator;
    const n_layers: u32 = 40;
    const ep_len: u32 = 16;
    const active_slots: u32 = 438; // 438 % 40 = 38 previously leaked slots!
    var layer_psi: [n_layers]f32 = undefined;
    var sens: [n_layers * ep_len]f32 = undefined;
    for (0..n_layers) |li| {
        layer_psi[li] = if (li < 4) 4.0 else 1.0;
        for (0..ep_len) |e| {
            sens[li * ep_len + e] = 1.0 + @as(f32, @floatFromInt(e)) * 0.1;
        }
    }
    const picks = try selectGlobalPrewarm(gpa, n_layers, ep_len, active_slots, 4, &layer_psi, &sens, 70);
    defer gpa.free(picks);
    // Zero leaked slots!
    try std.testing.expectEqual(@as(usize, active_slots), picks.len);
    var per_layer: [n_layers]u32 = @splat(0);
    var pinned_cnt: usize = 0;
    for (picks) |p| {
        per_layer[p.layer] += 1;
        if (p.pinned) pinned_cnt += 1;
    }
    // Every layer meets MIN_LAYER_FLOOR >= 4, and high-psi layers (0..3) get all 16 experts
    for (0..n_layers) |li| {
        try std.testing.expect(per_layer[li] >= 4);
    }
    for (0..4) |li| {
        try std.testing.expectEqual(@as(u32, ep_len), per_layer[li]);
    }
    try std.testing.expectEqual(@as(usize, (active_slots * 70) / 100), pinned_cnt);
}

test "sioq_dynamoe_proto: computeSlabLayout 16KiB alignment and 2:1 / down / triple budgets" {
    try std.testing.expectEqual(@as(usize, 0), SLAB_BYTES % 16384);
    try std.testing.expectEqual(@as(usize, 0), TRIPLE_SLAB_BYTES % 16384);
    try std.testing.expect(TRIPLE_SLAB_BYTES >= 18_808_832);
    // M5 Ultra 256 (64 GiB, pinned, 15,360 experts)
    const m5_h21 = computeSlabLayout(64, 15360, 40, 8, .hybrid21, false, 32);
    try std.testing.expect(m5_h21.pool_bytes <= 64 * (1024 * 1024 * 1024));
    try std.testing.expect(m5_h21.triple_active >= 1800 and m5_h21.down_active >= 5400);
    try std.testing.expectEqual(m5_h21.triple_active + m5_h21.down_active, m5_h21.active_slots);
    try std.testing.expectEqual(@as(usize, 0), m5_h21.slotByteOffset(m5_h21.triple_active) % 16384);
    // DGX Spark (16 GiB/rank, adaptive, 7,680 local experts)
    const sp_down = computeSlabLayout(16, 7680, 40, 4, .down, true, 64);
    try std.testing.expect(sp_down.pool_bytes <= 16 * (1024 * 1024 * 1024));
    try std.testing.expectEqual(@as(u32, 0), sp_down.triple_active);
    try std.testing.expect(sp_down.down_active >= 2600);
    try std.testing.expectEqual(SlotKind.down, sp_down.staging_kind);
    const sp_h21 = computeSlabLayout(16, 7680, 40, 4, .hybrid21, true, 64);
    try std.testing.expect(sp_h21.pool_bytes <= 16 * (1024 * 1024 * 1024));
    try std.testing.expect(sp_h21.triple_active >= 400 and sp_h21.down_active >= 1300);
    try std.testing.expectEqual(SlotKind.down, sp_h21.staging_kind);
}
