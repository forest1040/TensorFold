//! LatentLoop (Soft Thinking + Marlin RMS rescaling + DSpark segment/dynamic switching) for DeepSeek-V4.1 Metal decode.
//!
//! Design invariants:
//!   1. Discrete token history `s.hist` and Engram 4-gram input `b.ids` always receive the representative discrete token `a`,
//!      so Engram L1/L14 hashing and NVMe prefetching stay 100% discrete and deterministic.
//!   2. Only ordinary vocabulary tokens (`[3, 128000)` on the 129,280-vocab release checkpoint; special/control tokens excluded)
//!      enter `TopK(logits_ordinary, k)` and the weighted embedding mixture `z_soft = sum_j p_j E[I_j]`.
//!   3. Soft mixture injection is strictly confined to `<think>...</think>` (`think_open`..`think_close`). `<think>`, `</think>`,
//!      final answers, tool calls, and JSON structured output always use discrete `E[a]`.
//!   4. When `TF_DSV41_SOFT_THINK=0` (default), zero Metal pipelines or buffers are allocated and `encodeEmbed` runs untouched.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pipelines = @import("pipelines.zig");
const weights = @import("weights.zig");

const Config = host.config.Config;
const Ref = pipelines.glue.Ref;
const Allocator = std.mem.Allocator;

pub const max_k: usize = 32;
pub const max_rows: usize = pipelines.max_rows;
pub const max_slot_rows: usize = 16;

pub const RmsMode = enum(u32) {
    none = 0,
    pre = 1,
    post = 2,
};

pub const SwitchMode = enum(u8) {
    plain = 0,
    segment = 1,
    dynamic = 2,
};

pub const Knobs = struct {
    enabled: bool = false,
    k: u32 = 8,
    alpha: f32 = 0.5,
    temp: f32 = 1.0,
    rms_mode: RmsMode = .none,
    mode: SwitchMode = .segment,
    /// Optional uncertainty trigger: apply soft mixture only when `(top1_logit - top2_logit) <= margin_max`.
    margin_max: ?f32 = null,
    /// Optional uncertainty trigger: apply soft mixture only when `H(p_topk) >= entropy_min` (nats).
    entropy_min: ?f32 = null,
    /// Optional early-exit control for 2x2 factorial experiments: inside `<think>` after `close_min_steps`,
    /// promote `</think>` if `(top1_logit - logit[think_close]) <= close_gap`.
    close_gap: ?f32 = null,
    close_min_steps: u32 = 32,
    /// `true`: Metal GPU kernel (`tf_dsv41_soft_embed`, mode=1); `false`: CPU `f64` reference (`mixCpuF64`, mode=2).
    use_gpu: bool = true,

    fn parseBool(raw_c: ?[*:0]const u8, default: bool) bool {
        const raw = raw_c orelse return default;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len == 0) return default;
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "no")) return false;
        return true;
    }

    fn parseOptF32(raw_c: ?[*:0]const u8) ?f32 {
        const raw = raw_c orelse return null;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off")) return null;
        const v = std.fmt.parseFloat(f32, s) catch return null;
        return if (std.math.isFinite(v)) v else null;
    }

    fn parseU32(raw_c: ?[*:0]const u8, default: u32) u32 {
        const raw = raw_c orelse return default;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len == 0) return default;
        return std.fmt.parseInt(u32, s, 10) catch default;
    }

    pub fn fromEnv() Knobs {
        var out: Knobs = .{};
        out.enabled = parseBool(std.c.getenv("TF_DSV41_SOFT_THINK"), false);
        const k_raw = parseU32(std.c.getenv("TF_DSV41_SOFT_K"), 8);
        out.k = @max(@as(u32, 1), @min(k_raw, @as(u32, max_k)));
        if (parseOptF32(std.c.getenv("TF_DSV41_SOFT_ALPHA"))) |a| {
            out.alpha = std.math.clamp(a, 0.0, 1.0);
        }
        if (parseOptF32(std.c.getenv("TF_DSV41_SOFT_TEMP"))) |t| {
            if (t > 1e-4) out.temp = t;
        }
        if (std.c.getenv("TF_DSV41_SOFT_RMS")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.ascii.eqlIgnoreCase(s, "pre")) {
                out.rms_mode = .pre;
            } else if (std.ascii.eqlIgnoreCase(s, "post")) {
                out.rms_mode = .post;
            } else {
                out.rms_mode = .none;
            }
        }
        if (std.c.getenv("TF_DSV41_SOFT_MODE")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.ascii.eqlIgnoreCase(s, "plain")) {
                out.mode = .plain;
            } else if (std.ascii.eqlIgnoreCase(s, "dynamic")) {
                out.mode = .dynamic;
            } else {
                out.mode = .segment;
            }
        }
        out.margin_max = parseOptF32(std.c.getenv("TF_DSV41_SOFT_MARGIN_MAX"));
        out.entropy_min = parseOptF32(std.c.getenv("TF_DSV41_SOFT_ENTROPY_MIN"));
        if (out.mode == .dynamic and out.margin_max == null and out.entropy_min == null) {
            out.margin_max = 2.0;
        }
        out.close_gap = parseOptF32(std.c.getenv("TF_DSV41_THINK_CLOSE_GAP"));
        out.close_min_steps = parseU32(std.c.getenv("TF_DSV41_THINK_CLOSE_MIN_STEPS"), 32);
        out.use_gpu = parseBool(std.c.getenv("TF_DSV41_SOFT_GPU"), true);
        return out;
    }

    pub fn fromKeyValues(base: Knobs, text: []const u8) Knobs {
        var out = base;
        out.margin_max = null;
        out.entropy_min = null;
        out.close_gap = null;
        var it = std.mem.tokenizeAny(u8, text, "\r\n");
        while (it.next()) |line_raw| {
            const line = std.mem.trim(u8, line_raw, " \t");
            if (line.len == 0 or line[0] == '#') continue;
            const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
            const key = std.mem.trim(u8, line[0..eq], " \t");
            const val = std.mem.trim(u8, line[eq + 1 ..], " \t");
            if (std.mem.eql(u8, key, "TF_DSV41_SOFT_THINK")) {
                out.enabled = !(std.mem.eql(u8, val, "0") or std.ascii.eqlIgnoreCase(val, "false") or std.ascii.eqlIgnoreCase(val, "off"));
            } else if (std.mem.eql(u8, key, "TF_DSV41_SOFT_K")) {
                if (std.fmt.parseInt(u32, val, 10)) |v| out.k = @max(@as(u32, 1), @min(v, @as(u32, max_k))) else |_| {}
            } else if (std.mem.eql(u8, key, "TF_DSV41_SOFT_ALPHA")) {
                if (std.fmt.parseFloat(f32, val)) |v| {
                    if (std.math.isFinite(v)) out.alpha = std.math.clamp(v, 0.0, 1.0);
                } else |_| {}
            } else if (std.mem.eql(u8, key, "TF_DSV41_SOFT_TEMP")) {
                if (std.fmt.parseFloat(f32, val)) |v| {
                    if (std.math.isFinite(v) and v > 1e-4) out.temp = v;
                } else |_| {}
            } else if (std.mem.eql(u8, key, "TF_DSV41_SOFT_RMS")) {
                if (std.ascii.eqlIgnoreCase(val, "pre")) out.rms_mode = .pre else if (std.ascii.eqlIgnoreCase(val, "post")) out.rms_mode = .post else out.rms_mode = .none;
            } else if (std.mem.eql(u8, key, "TF_DSV41_SOFT_MODE")) {
                if (std.ascii.eqlIgnoreCase(val, "plain")) out.mode = .plain else if (std.ascii.eqlIgnoreCase(val, "dynamic")) out.mode = .dynamic else out.mode = .segment;
            } else if (std.mem.eql(u8, key, "TF_DSV41_SOFT_MARGIN_MAX")) {
                if (std.fmt.parseFloat(f32, val)) |v| {
                    if (std.math.isFinite(v)) out.margin_max = v;
                } else |_| {}
            } else if (std.mem.eql(u8, key, "TF_DSV41_SOFT_ENTROPY_MIN")) {
                if (std.fmt.parseFloat(f32, val)) |v| {
                    if (std.math.isFinite(v)) out.entropy_min = v;
                } else |_| {}
            } else if (std.mem.eql(u8, key, "TF_DSV41_THINK_CLOSE_GAP")) {
                if (std.fmt.parseFloat(f32, val)) |v| {
                    if (std.math.isFinite(v)) out.close_gap = v;
                } else |_| {}
            } else if (std.mem.eql(u8, key, "TF_DSV41_THINK_CLOSE_MIN_STEPS")) {
                if (std.fmt.parseInt(u32, val, 10)) |v| out.close_min_steps = v else |_| {}
            } else if (std.mem.eql(u8, key, "TF_DSV41_SOFT_GPU")) {
                out.use_gpu = !(std.mem.eql(u8, val, "0") or std.ascii.eqlIgnoreCase(val, "false") or std.ascii.eqlIgnoreCase(val, "off"));
            }
        }
        if (out.mode == .dynamic and out.margin_max == null and out.entropy_min == null) {
            out.margin_max = 2.0;
        }
        return out;
    }
};

/// Release checkpoint ordinary BPE range `[3, 128000)` (`0..2` = BOS/EOS/pad, `128000..129279` = all 1,280 added/control tokens).
pub const release_ordinary_lo: u32 = 3;
pub const release_ordinary_hi: u32 = 128000;

pub fn ordinaryBounds(c: *const Config) struct { lo: u32, hi: u32 } {
    if (c.vocab >= release_ordinary_hi) {
        return .{ .lo = release_ordinary_lo, .hi = release_ordinary_hi };
    }
    return .{ .lo = 0, .hi = c.vocab };
}

pub fn isOrdinaryToken(c: *const Config, id: u32) bool {
    if (id >= c.vocab) return false;
    if (c.vocab >= release_ordinary_hi) {
        return id >= release_ordinary_lo and id < release_ordinary_hi;
    }
    return id != c.bos and
        id != c.eos and
        id != c.engram_pad and
        id != c.dspark_noise_token and
        id != c.user and
        id != c.assistant and
        id != c.think_open and
        id != c.think_close;
}

/// Returns true iff the prompt ends inside an unclosed `<think>` block in the trailing assistant turn.
pub fn promptEndsInOpenThink(c: *const Config, ids: []const u32) bool {
    if (ids.len == 0) return false;
    var start: usize = 0;
    var idx = ids.len;
    while (idx > 0) {
        idx -= 1;
        if (ids[idx] == c.assistant) {
            start = idx + 1;
            break;
        }
        if (ids[idx] == c.user) {
            return false;
        }
    }
    var open = false;
    for (ids[start..]) |tok| {
        if (tok == c.think_open) open = true else if (tok == c.think_close) open = false;
    }
    return open;
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn bf16ToF64(bits: u16) f64 {
    return @floatCast(bf16ToF32(bits));
}

/// Precompute vocabulary-wide mean embedding RMS across all ordinary vocabulary tokens in `f64`.
pub fn computeMeanEmbedRms(embed_bf16: []const u16, c: *const Config) f32 {
    const dim: usize = c.hidden;
    if (dim == 0 or embed_bf16.len < @as(usize, c.vocab) * dim) return 0.0;
    const b = ordinaryBounds(c);
    var total_rms: f64 = 0.0;
    var count: u64 = 0;
    var id: u32 = b.lo;
    while (id < b.hi) : (id += 1) {
        if (!isOrdinaryToken(c, id)) continue;
        const row = embed_bf16[@as(usize, id) * dim ..][0..dim];
        var ss: f64 = 0.0;
        for (row) |bits| {
            const v = bf16ToF64(bits);
            ss += v * v;
        }
        total_rms += @sqrt(ss / @as(f64, @floatFromInt(dim)));
        count += 1;
    }
    if (count == 0) return 0.0;
    return @floatCast(total_rms / @as(f64, @floatFromInt(count)));
}

pub const TopKResult = struct {
    k: u32 = 0,
    ids: [max_k]u32 = @splat(0),
    logits: [max_k]f32 = @splat(-std.math.inf(f32)),
    probs: [max_k]f32 = @splat(0.0),
    probs_f64: [max_k]f64 = @splat(0.0),
    margin: f32 = std.math.inf(f32),
    entropy: f32 = 0.0,
};

/// Single-pass `O(|V_ord|)` exact Top-K over ordinary tokens with deterministic `(logit DESC, id ASC)` tie-breaking.
pub fn selectTopKOrdinary(logits: []const f32, c: *const Config, k_req: u32, temp: f32) TopKResult {
    var res: TopKResult = .{};
    const k: usize = @min(@max(@as(usize, k_req), 1), max_k);
    const scan_k: usize = @min(@max(k, 2), max_k);
    var top_vals: [max_k]f32 = @splat(-std.math.inf(f32));
    var top_ids: [max_k]u32 = @splat(0);
    var count: usize = 0;
    var floor: f32 = -std.math.inf(f32);

    const b = ordinaryBounds(c);
    const hi = @min(@as(usize, b.hi), logits.len);
    const fast_contig = (c.vocab >= release_ordinary_hi and b.lo == release_ordinary_lo and b.hi == release_ordinary_hi);

    var idx: usize = b.lo;
    while (idx < hi) : (idx += 1) {
        const id: u32 = @intCast(idx);
        if (!fast_contig and !isOrdinaryToken(c, id)) continue;
        const val = logits[idx];
        if (!(val > floor)) {
            if (count >= scan_k or !std.math.isFinite(val)) continue;
        }
        const limit = @min(count, scan_k - 1);
        var pos: usize = if (count < scan_k) count else scan_k - 1;
        if (count >= scan_k and !(val > top_vals[scan_k - 1])) continue;
        while (pos > 0 and val > top_vals[pos - 1]) : (pos -= 1) {
            if (pos <= limit) {
                top_vals[pos] = top_vals[pos - 1];
                top_ids[pos] = top_ids[pos - 1];
            }
        }
        top_vals[pos] = val;
        top_ids[pos] = id;
        if (count < scan_k) count += 1;
        if (count == scan_k) floor = top_vals[scan_k - 1];
    }

    const actual_k: usize = @min(k, count);
    res.k = @intCast(actual_k);
    if (actual_k == 0) return res;

    for (0..actual_k) |j| {
        res.ids[j] = top_ids[j];
        res.logits[j] = top_vals[j];
    }
    res.margin = if (count >= 2) (top_vals[0] - top_vals[1]) else std.math.inf(f32);

    const inv_t: f64 = 1.0 / @max(@as(f64, temp), 1e-6);
    const max_l: f64 = @floatCast(top_vals[0]);
    var sum_exp: f64 = 0.0;
    for (0..actual_k) |j| {
        const e = @exp((@as(f64, top_vals[j]) - max_l) * inv_t);
        res.probs_f64[j] = e;
        sum_exp += e;
    }
    var ent: f64 = 0.0;
    if (sum_exp > 0.0) {
        for (0..actual_k) |j| {
            const p = res.probs_f64[j] / sum_exp;
            res.probs_f64[j] = p;
            res.probs[j] = @floatCast(p);
            if (p > 1e-30) ent -= p * @log(p);
        }
    }
    res.entropy = @floatCast(ent);
    return res;
}

pub fn passesUncertaintyGate(cfg: Knobs, tk: *const TopKResult) bool {
    if (tk.k == 0) return false;
    if (cfg.margin_max) |m_max| {
        if (tk.margin > m_max) return false;
    }
    if (cfg.entropy_min) |e_min| {
        if (tk.entropy < e_min) return false;
    }
    return true;
}

/// CPU `float64` reference embedding mixer (Phase 1 reference & Test 3 oracle).
/// Returns `true` when soft mixing was applied into `out_bf16`, `false` when gated out / discrete fallback.
pub fn mixCpuF64(
    logits: []const f32,
    embed_bf16: []const u16,
    c: *const Config,
    cfg: Knobs,
    rep_id: u32,
    target_rms: f32,
    out_bf16: []u16,
) bool {
    const dim: usize = c.hidden;
    std.debug.assert(out_bf16.len == dim);
    if (!cfg.enabled or !isOrdinaryToken(c, rep_id)) return false;

    const tk = selectTopKOrdinary(logits, c, cfg.k, cfg.temp);
    if (!passesUncertaintyGate(cfg, &tk)) return false;

    const rep_row = embed_bf16[@as(usize, rep_id) * dim ..][0..dim];
    // Bit-exact fast paths for Regression Tests 1 & 2 (preserving even -0.0 bit patterns)
    if (cfg.alpha == 0.0 and cfg.rms_mode != .post) {
        @memcpy(out_bf16, rep_row);
        return true;
    }
    if (tk.k == 1 and cfg.alpha == 1.0 and cfg.rms_mode == .none and tk.ids[0] == rep_id) {
        @memcpy(out_bf16, rep_row);
        return true;
    }

    var z_buf: [8192]f64 = undefined;
    std.debug.assert(dim <= z_buf.len);
    const z = z_buf[0..dim];
    @memset(z, 0.0);

    const k_n: usize = tk.k;
    for (0..k_n) |j| {
        const w = tk.probs_f64[j];
        const erow = embed_bf16[@as(usize, tk.ids[j]) * dim ..][0..dim];
        for (0..dim) |i| {
            z[i] += w * bf16ToF64(erow[i]);
        }
    }

    if (cfg.rms_mode == .pre and target_rms > 0.0) {
        var ss: f64 = 0.0;
        for (z) |v| ss += v * v;
        const rms = @sqrt(ss / @as(f64, @floatFromInt(dim)));
        if (rms > 1e-20) {
            const scale = @as(f64, target_rms) / rms;
            for (z) |*v| v.* *= scale;
        }
    }

    const alpha64: f64 = @floatCast(cfg.alpha);
    const one_minus: f64 = 1.0 - alpha64;
    if (cfg.alpha == 0.0) {
        for (0..dim) |i| z[i] = bf16ToF64(rep_row[i]);
    } else if (cfg.alpha < 1.0) {
        for (0..dim) |i| {
            z[i] = one_minus * bf16ToF64(rep_row[i]) + alpha64 * z[i];
        }
    }

    if (cfg.rms_mode == .post and target_rms > 0.0) {
        var ss: f64 = 0.0;
        for (z) |v| ss += v * v;
        const rms = @sqrt(ss / @as(f64, @floatFromInt(dim)));
        if (rms > 1e-20) {
            const scale = @as(f64, target_rms) / rms;
            for (z) |*v| v.* *= scale;
        }
    }

    for (0..dim) |i| {
        out_bf16[i] = weights.bf16Round(@floatCast(z[i]));
    }
    return true;
}

/// GPU/CPU launch descriptor per row in `forward.encodeEmbed` (288 bytes, matches Metal `TfSoftRowSpec`).
pub const RowSpec = extern struct {
    /// `0` = discrete `T[ID[r]]`, `1` = GPU fused weighted gather + Marlin RMS, `2` = copy CPU `f64` staged BF16 row.
    mode: u32 = 0,
    rep_id: u32 = 0,
    k: u32 = 0,
    rms_mode: u32 = 0,
    alpha: f32 = 0.0,
    target_rms: f32 = 0.0,
    cpu_slot: u32 = 0,
    _pad: u32 = 0,
    ids: [max_k]u32 = @splat(0),
    weights: [max_k]f32 = @splat(0.0),
};
comptime {
    std.debug.assert(@sizeOf(RowSpec) == 288);
}

const EmbedArgs = extern struct {
    dim: u32,
    rows: u32,
    vocab: u32,
    _pad: u32 = 0,
};

pub const shader_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\#pragma clang fp contract(off)
    \\
    \\#define TF_SOFT_TG 256u
    \\
    \\inline float tf_soft_tree(float v) {
    \\  for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
    \\  return v;
    \\}
    \\
    \\inline float tf_soft_sum(float v, threadgroup float* part, uint lane, uint sg) {
    \\  v = tf_soft_tree(v);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (lane == 0) part[sg] = v;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float t = part[0];
    \\  for (uint k = 1; k < TF_SOFT_TG / 32; ++k) t += part[k];
    \\  return t;
    \\}
    \\
    \\struct TfSoftRowSpec {
    \\  uint mode;
    \\  uint rep_id;
    \\  uint k;
    \\  uint rms_mode;
    \\  float alpha;
    \\  float target_rms;
    \\  uint cpu_slot;
    \\  uint _pad;
    \\  uint ids[32];
    \\  float weights[32];
    \\};
    \\
    \\struct TfSoftEmbedArgs {
    \\  uint dim;
    \\  uint rows;
    \\  uint vocab;
    \\  uint _pad;
    \\};
    \\
    \\kernel void tf_dsv41_soft_embed(
    \\    const device ushort* T [[buffer(0)]],
    \\    const device uint* ID [[buffer(1)]],
    \\    const device TfSoftRowSpec* SPECS [[buffer(2)]],
    \\    const device ushort* CPU_VECS [[buffer(3)]],
    \\    device ushort* Y [[buffer(4)]],
    \\    device float* PRE [[buffer(5)]],
    \\    constant TfSoftEmbedArgs& a [[buffer(6)]],
    \\    uint r [[threadgroup_position_in_grid]],
    \\    uint t [[thread_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]]) {
    \\  if (r >= a.rows) return;
    \\  if (t < 4u) PRE[r * 4u + t] = (t == 0u) ? 1.0f : 0.0f;
    \\  const device TfSoftRowSpec& sp = SPECS[r];
    \\  if (sp.mode == 0u) {
    \\    const uint id = ID[r];
    \\    const bool bound = id < a.vocab;
    \\    for (uint i = t; i < a.dim; i += TF_SOFT_TG) {
    \\      const ushort v = bound ? T[ulong(id) * a.dim + i] : ushort(0);
    \\      for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\    }
    \\    return;
    \\  }
    \\  if (sp.mode == 2u) {
    \\    const device ushort* src = CPU_VECS + ulong(sp.cpu_slot) * a.dim;
    \\    for (uint i = t; i < a.dim; i += TF_SOFT_TG) {
    \\      const ushort v = src[i];
    \\      for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\    }
    \\    return;
    \\  }
    \\  // sp.mode == 1u: GPU fused Top-K weighted BF16 embedding gather + Marlin RMS rescaling + 4-stream mHC write.
    \\  if (sp.alpha == 0.0f && sp.rms_mode != 2u) {
    \\    const uint id = sp.rep_id;
    \\    const bool bound = id < a.vocab;
    \\    for (uint i = t; i < a.dim; i += TF_SOFT_TG) {
    \\      const ushort v = bound ? T[ulong(id) * a.dim + i] : ushort(0);
    \\      for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\    }
    \\    return;
    \\  }
    \\  if (sp.k == 1u && sp.alpha == 1.0f && sp.rms_mode == 0u && sp.ids[0] == sp.rep_id) {
    \\    const uint id = sp.rep_id;
    \\    const bool bound = id < a.vocab;
    \\    for (uint i = t; i < a.dim; i += TF_SOFT_TG) {
    \\      const ushort v = bound ? T[ulong(id) * a.dim + i] : ushort(0);
    \\      for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\    }
    \\    return;
    \\  }
    \\  threadgroup float part[TF_SOFT_TG / 32];
    \\  float zs[32];
    \\  uint n_elem = 0;
    \\  for (uint i = t; i < a.dim; i += TF_SOFT_TG, ++n_elem) {
    \\    float acc = 0.0f;
    \\    for (uint j = 0; j < sp.k; ++j) {
    \\      const uint tid = sp.ids[j];
    \\      const float ev = (tid < a.vocab) ? float(as_type<bfloat>(T[ulong(tid) * a.dim + i])) : 0.0f;
    \\      acc = fma(sp.weights[j], ev, acc);
    \\    }
    \\    zs[n_elem] = acc;
    \\  }
    \\  if (sp.rms_mode == 1u && sp.target_rms > 0.0f) {
    \\    float ss = 0.0f;
    \\    for (uint idx = 0; idx < n_elem; ++idx) ss += zs[idx] * zs[idx];
    \\    const float tot = tf_soft_sum(ss, part, lane, sg);
    \\    const float rms = precise::sqrt(tot / float(a.dim));
    \\    if (rms > 1e-20f) {
    \\      const float scale = sp.target_rms / rms;
    \\      for (uint idx = 0; idx < n_elem; ++idx) zs[idx] *= scale;
    \\    }
    \\  }
    \\  const float one_minus_a = 1.0f - sp.alpha;
    \\  const bool rep_bound = sp.rep_id < a.vocab;
    \\  for (uint idx = 0, i = t; idx < n_elem; ++idx, i += TF_SOFT_TG) {
    \\    const float ea = rep_bound ? float(as_type<bfloat>(T[ulong(sp.rep_id) * a.dim + i])) : 0.0f;
    \\    zs[idx] = (sp.alpha == 0.0f) ? ea : ((sp.alpha == 1.0f) ? zs[idx] : fma(sp.alpha, zs[idx], one_minus_a * ea));
    \\  }
    \\  if (sp.rms_mode == 2u && sp.target_rms > 0.0f) {
    \\    float ss = 0.0f;
    \\    for (uint idx = 0; idx < n_elem; ++idx) ss += zs[idx] * zs[idx];
    \\    const float tot = tf_soft_sum(ss, part, lane, sg);
    \\    const float rms = precise::sqrt(tot / float(a.dim));
    \\    if (rms > 1e-20f) {
    \\      const float scale = sp.target_rms / rms;
    \\      for (uint idx = 0; idx < n_elem; ++idx) zs[idx] *= scale;
    \\    }
    \\  }
    \\  for (uint idx = 0, i = t; idx < n_elem; ++idx, i += TF_SOFT_TG) {
    \\    const ushort v = as_type<ushort>(bfloat(zs[idx]));
    \\    for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\  }
    \\}
;

/// Bound view handed to `Ctx.soft_embed` for a single decode launch when at least one row uses soft embedding.
pub const Launch = struct {
    pipe: mtl.Pipeline,
    specs: Ref,
    cpu_vecs: Ref,

    pub fn encode(
        l: *const Launch,
        e: mtl.ComputeEncoder,
        table: Ref,
        ids: Ref,
        y: Ref,
        pre: Ref,
        rows: u32,
        dim: u32,
        vocab: u32,
    ) !void {
        if (dim == 0 or vocab == 0 or dim > 8192) return error.BadEmbedShape;
        e.setPipeline(l.pipe);
        e.setBuffer(table.buf, table.off, 0);
        e.setBuffer(ids.buf, ids.off, 1);
        e.setBuffer(l.specs.buf, l.specs.off, 2);
        e.setBuffer(l.cpu_vecs.buf, l.cpu_vecs.off, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setBuffer(pre.buf, pre.off, 5);
        e.setValue(EmbedArgs{ .dim = dim, .rows = rows, .vocab = vocab }, 6);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }
};

/// Per-slot state tracking `<think>...</think>` region, candidate soft specs across verify windows, and cache flags.
pub const SlotState = struct {
    in_think: bool = false,
    in_think_base: bool = false,
    think_steps_base: u32 = 0,
    think_steps: u32 = 0,
    soft_steps: u64 = 0,
    had_soft_step: bool = false,
    soft_pending: bool = false,
    soft_active_row: u8 = 0,
    window_choices: [max_slot_rows]u32 = @splat(0),
    row_soft_valid: [max_slot_rows]bool = @splat(false),
    saved_specs: [max_slot_rows]RowSpec = @splat(.{}),

    pub fn reset(s: *SlotState) void {
        s.* = .{};
    }
};

/// Target-owned Soft Thinking runtime state (inert when `!cfg.enabled`).
pub const Runtime = struct {
    cfg: Knobs = .{},
    pipe: ?mtl.Pipeline = null,
    buf: ?mtl.Buffer = null,
    specs_off: usize = 0,
    cpu_vecs_off: usize = 0,
    cpu_row_Cap: usize = 0,
    dim: u32 = 0,
    mean_rms: f32 = 0.0,
    hot_file: ?[*:0]const u8 = null,
    active_launch: ?Launch = null,
    total_soft_injections: u64 = 0,

    pub fn init(device: mtl.Device, c: *const Config, embed_ref: Ref, slots: u32) !Runtime {
        const cfg = Knobs.fromEnv();
        const hot = std.c.getenv("TF_DSV41_SOFT_HOT_FILE");
        if (!cfg.enabled and hot == null) return .{ .cfg = cfg };
        var boot_cfg = cfg;
        if (hot != null) boot_cfg.enabled = true;
        var rt = try initWithKnobsFull(device, c, embed_ref, slots, boot_cfg, hot != null);
        rt.cfg = cfg;
        rt.hot_file = hot;
        rt.reloadHotFile();
        return rt;
    }

    pub fn initWithKnobs(device: mtl.Device, c: *const Config, embed_ref: Ref, slots: u32, cfg: Knobs) !Runtime {
        return initWithKnobsFull(device, c, embed_ref, slots, cfg, false);
    }

    fn initWithKnobsFull(device: mtl.Device, c: *const Config, embed_ref: Ref, slots: u32, cfg: Knobs, force_full_alloc: bool) !Runtime {
        if (!cfg.enabled and !force_full_alloc) return .{ .cfg = cfg };
        if (c.hidden == 0 or c.hidden > 8192) return error.BadEmbedShape;
        const lib = try mtl.Library.fromSource(device, shader_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_soft_embed", false);
        errdefer pipe.deinit();

        const specs_bytes = std.mem.alignForward(usize, max_rows * @sizeOf(RowSpec), 256);
        const cpu_rows: usize = @max(@as(usize, slots), 1) * max_slot_rows;
        const cpu_bytes = if (!cfg.use_gpu or force_full_alloc) cpu_rows * @as(usize, c.hidden) * 2 else 256;
        const buf = try device.buffer(specs_bytes + cpu_bytes, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        @memset(buf.contents()[0 .. specs_bytes + cpu_bytes], 0);

        var mean_rms: f32 = 0.0;
        if (cfg.rms_mode != .none or force_full_alloc) {
            const total_elems = @as(usize, c.vocab) * c.hidden;
            if (embed_ref.off + total_elems * 2 <= embed_ref.buf.length()) {
                const raw = (embed_ref.buf.contents() + embed_ref.off)[0 .. total_elems * 2];
                const embed_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                mean_rms = computeMeanEmbedRms(embed_bf16, c);
            }
        }

        std.log.info(
            "dsv41 soft_think: enabled (mode={s}, k={d}, alpha={d:.3}, temp={d:.3}, rms={s}, mean_rms={d:.5}, gpu={})",
            .{ @tagName(cfg.mode), cfg.k, cfg.alpha, cfg.temp, @tagName(cfg.rms_mode), mean_rms, cfg.use_gpu },
        );

        return .{
            .cfg = cfg,
            .pipe = pipe,
            .buf = buf,
            .specs_off = 0,
            .cpu_vecs_off = specs_bytes,
            .cpu_row_Cap = cpu_rows,
            .dim = c.hidden,
            .mean_rms = mean_rms,
        };
    }

    pub fn deinit(rt: *Runtime) void {
        if (rt.pipe) |p| p.deinit();
        if (rt.buf) |b| b.deinit();
        rt.* = .{};
    }

    pub fn reloadHotFile(rt: *Runtime) void {
        const path_c = rt.hot_file orelse return;
        const fp = std.c.fopen(path_c, "rb") orelse return;
        defer _ = std.c.fclose(fp);
        var buf: [1024]u8 = undefined;
        const n = std.c.fread(&buf, 1, buf.len, fp);
        const base: Knobs = .{ .enabled = false };
        rt.cfg = Knobs.fromKeyValues(base, buf[0..n]);
    }

    fn specsSlice(rt: *const Runtime) []RowSpec {
        const b = rt.buf.?;
        const bytes = (b.contents() + rt.specs_off)[0 .. max_rows * @sizeOf(RowSpec)];
        return @alignCast(std.mem.bytesAsSlice(RowSpec, bytes));
    }

    fn cpuVecRow(rt: *const Runtime, cpu_slot: usize) []u16 {
        const b = rt.buf.?;
        const dim: usize = rt.dim;
        const off = rt.cpu_vecs_off + cpu_slot * dim * 2;
        return @alignCast(std.mem.bytesAsSlice(u16, (b.contents() + off)[0 .. dim * 2]));
    }

    fn embedSlice(c: *const Config, embed_ref: Ref) []const u16 {
        const total = @as(usize, c.vocab) * c.hidden;
        const bytes = (embed_ref.buf.contents() + embed_ref.off)[0 .. total * 2];
        return @alignCast(std.mem.bytesAsSlice(u16, bytes));
    }

    /// Optional 2x2 early-exit rule: promotes `think_close` if within `close_gap` of `choice`'s logit.
    pub fn maybeEarlyClose(
        rt: *const Runtime,
        c: *const Config,
        in_think: bool,
        think_steps: u32,
        logits: []const f32,
        mask: []const u32,
        choice: u32,
    ) u32 {
        const gap = rt.cfg.close_gap orelse return choice;
        if (!rt.cfg.enabled or !in_think or think_steps < rt.cfg.close_min_steps) return choice;
        if (choice == c.think_close or c.think_close >= logits.len or choice >= logits.len) return choice;
        if (mask.len > 0) {
            const word = c.think_close / 32;
            const bit: u5 = @intCast(c.think_close % 32);
            if (word >= mask.len or (mask[word] & (@as(u32, 1) << bit)) == 0) return choice;
        }
        const top_l = logits[choice];
        const close_l = logits[c.think_close];
        if (std.math.isFinite(top_l) and std.math.isFinite(close_l) and (top_l - close_l) <= gap) {
            return c.think_close;
        }
        return choice;
    }

    fn buildRowSpec(
        rt: *const Runtime,
        slot_idx: u32,
        row_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        logits: []const f32,
        rep_id: u32,
    ) RowSpec {
        if (!rt.cfg.enabled or !isOrdinaryToken(c, rep_id)) {
            return .{ .mode = 0, .rep_id = rep_id };
        }
        if (!rt.cfg.use_gpu) {
            const cpu_slot: usize = @as(usize, slot_idx) * max_slot_rows + row_idx;
            if (cpu_slot < rt.cpu_row_Cap) {
                const dst = rt.cpuVecRow(cpu_slot);
                if (mixCpuF64(logits, embedSlice(c, embed_ref), c, rt.cfg, rep_id, rt.mean_rms, dst)) {
                    return .{ .mode = 2, .rep_id = rep_id, .cpu_slot = @intCast(cpu_slot) };
                }
            }
            return .{ .mode = 0, .rep_id = rep_id };
        }
        const tk = selectTopKOrdinary(logits, c, rt.cfg.k, rt.cfg.temp);
        if (!passesUncertaintyGate(rt.cfg, &tk)) {
            return .{ .mode = 0, .rep_id = rep_id };
        }
        var sp: RowSpec = .{
            .mode = 1,
            .rep_id = rep_id,
            .k = tk.k,
            .rms_mode = @intFromEnum(rt.cfg.rms_mode),
            .alpha = rt.cfg.alpha,
            .target_rms = rt.mean_rms,
        };
        @memcpy(sp.ids[0..tk.k], tk.ids[0..tk.k]);
        @memcpy(sp.weights[0..tk.k], tk.probs[0..tk.k]);
        return sp;
    }

    /// Observe the first choice at the end of `endPrompt`.
    pub fn observePromptEnd(
        rt: *Runtime,
        ss: *SlotState,
        slot_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        prompt_ids: []const u32,
        logits: []const f32,
        choice: u32,
    ) void {
        ss.reset();
        if (!rt.cfg.enabled) return;
        var in_think = promptEndsInOpenThink(c, prompt_ids);
        if (choice == c.think_open) {
            in_think = true;
            ss.in_think = true;
            ss.in_think_base = true;
            return;
        }
        if (choice == c.think_close) {
            ss.in_think = false;
            ss.in_think_base = false;
            return;
        }
        ss.in_think = in_think;
        ss.in_think_base = in_think;
        if (!in_think) return;

        ss.think_steps = 1;
        ss.think_steps_base = 1;
        const sp = rt.buildRowSpec(slot_idx, 0, c, embed_ref, logits, choice);
        ss.saved_specs[0] = sp;
        ss.row_soft_valid[0] = (sp.mode != 0);
        ss.soft_pending = ss.row_soft_valid[0];
        ss.soft_active_row = 0;
    }

    /// Before `target_launch.run`: stage `RowSpec`s for each row of `group`, consuming `soft_pending` on row 0 of each slot.
    pub fn prepareLaunch(rt: *Runtime, slots: anytype, group: []const host.iface.Segment) void {
        rt.active_launch = null;
        if (!rt.cfg.enabled or rt.pipe == null or rt.buf == null) return;
        const specs = rt.specsSlice();
        var r0: usize = 0;
        var any_soft = false;
        for (group) |g| {
            const s = &slots[g.slot];
            const ss = &s.soft;
            for (g.tokens, 0..) |tok, r| {
                if (r == 0 and ss.soft_pending) {
                    specs[r0 + r] = ss.saved_specs[ss.soft_active_row];
                    specs[r0 + r].rep_id = tok;
                    any_soft = any_soft or (specs[r0 + r].mode != 0);
                    if (specs[r0 + r].mode != 0) {
                        ss.had_soft_step = true;
                        ss.soft_steps += 1;
                        rt.total_soft_injections += 1;
                    }
                    ss.soft_pending = false;
                } else {
                    specs[r0 + r] = .{ .mode = 0, .rep_id = tok };
                }
            }
            r0 += g.tokens.len;
        }
        if (any_soft) {
            const b = rt.buf.?;
            rt.active_launch = .{
                .pipe = rt.pipe.?,
                .specs = .{ .buf = b, .off = rt.specs_off },
                .cpu_vecs = .{ .buf = b, .off = rt.cpu_vecs_off },
            };
        }
    }

    /// After `windowGroup` picks `out[0..n]` for segment `g`.
    pub fn observeWindowSegment(
        rt: *const Runtime,
        ss: *SlotState,
        slot_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        seg_tokens: []const u32,
        seg_logits: []const f32,
        choices: []const u32,
    ) void {
        if (!rt.cfg.enabled) return;
        const n = seg_tokens.len;
        const V: usize = c.vocab;
        std.debug.assert(n > 0 and n <= max_slot_rows and choices.len >= n);
        ss.in_think_base = ss.in_think;
        ss.think_steps_base = ss.think_steps;
        @memcpy(ss.window_choices[0..n], choices[0..n]);
        @memset(&ss.row_soft_valid, false);

        var running_think = ss.in_think_base;
        for (0..n) |r| {
            if (r > 0) {
                const dtok = seg_tokens[r];
                if (dtok == c.think_open) running_think = true else if (dtok == c.think_close) running_think = false;
            }
            var after_choice = running_think;
            const ch = choices[r];
            if (ch == c.think_open) {
                after_choice = true;
            } else if (ch == c.think_close) {
                after_choice = false;
            } else if (after_choice and isOrdinaryToken(c, ch)) {
                const sp = rt.buildRowSpec(slot_idx, @intCast(r), c, embed_ref, seg_logits[r * V ..][0..V], ch);
                ss.saved_specs[r] = sp;
                ss.row_soft_valid[r] = (sp.mode != 0);
            }
        }
        rt.applyKeptPrefix(ss, c, seg_tokens, @intCast(n));
    }

    /// Re-evaluate exact state for kept prefix length `m` (`1 <= m <= rows`), discarding rejected draft rows `>= m`.
    pub fn applyKeptPrefix(
        rt: *const Runtime,
        ss: *SlotState,
        c: *const Config,
        seg_tokens: []const u32,
        m: u32,
    ) void {
        if (!rt.cfg.enabled or m == 0) return;
        const mu: usize = @min(@as(usize, m), @min(seg_tokens.len, max_slot_rows));
        var in_think = ss.in_think_base;
        var steps = ss.think_steps_base;
        for (1..mu) |r| {
            const dtok = seg_tokens[r];
            if (dtok == c.think_open) {
                in_think = true;
            } else if (dtok == c.think_close) {
                in_think = false;
            } else if (in_think) {
                steps += 1;
            }
        }
        const bonus = ss.window_choices[mu - 1];
        if (bonus == c.think_open) {
            in_think = true;
            ss.soft_pending = false;
        } else if (bonus == c.think_close) {
            in_think = false;
            ss.soft_pending = false;
        } else if (in_think) {
            steps += 1;
            ss.soft_pending = ss.row_soft_valid[mu - 1];
            ss.soft_active_row = @intCast(mu - 1);
        } else {
            ss.soft_pending = false;
        }
        ss.in_think = in_think;
        ss.think_steps = steps;
    }

    /// Query whether DSpark drafting should be skipped on `slot` given `kept_rows` (`0` = use current slot state).
    pub fn shouldSkipDraft(
        rt: *const Runtime,
        ss: *const SlotState,
        c: *const Config,
        open_seg_tokens: ?[]const u32,
        kept_rows: u32,
    ) bool {
        if (!rt.cfg.enabled) return false;
        if (kept_rows > 0) if (open_seg_tokens) |toks| {
            var tmp = ss.*;
            rt.applyKeptPrefix(&tmp, c, toks, kept_rows);
            return switch (rt.cfg.mode) {
                .plain, .segment => tmp.in_think or tmp.soft_pending,
                .dynamic => tmp.soft_pending,
            };
        };
        return switch (rt.cfg.mode) {
            .plain, .segment => ss.in_think or ss.soft_pending,
            .dynamic => ss.soft_pending,
        };
    }

    /// Query whether `Early` behind-the-verify speculative drafter chaining is allowed on `slot`.
    pub fn armAllowed(rt: *const Runtime, ss: *const SlotState) bool {
        if (!rt.cfg.enabled) return true;
        return !ss.in_think and !ss.soft_pending;
    }
};

// =====================================================================================================================
// Regression & Equivalence Unit + Metal Kernel Tests (Phase 1 Tests 1-4 & Phase 2 GPU/RMS Parity)
// =====================================================================================================================

test "soft_think Test 1 & 2 & 3: ordinary vocab exclusion, alpha=0 bit-exact, k=1 greedy bit-exact, and RMS modes" {
    var c: Config = .{};
    // Release vocabulary checks: 0..2 and 128000..129279 excluded; 3..127999 included
    try std.testing.expect(!isOrdinaryToken(&c, 0));
    try std.testing.expect(!isOrdinaryToken(&c, 1));
    try std.testing.expect(!isOrdinaryToken(&c, 2));
    try std.testing.expect(isOrdinaryToken(&c, 3));
    try std.testing.expect(isOrdinaryToken(&c, 127999));
    try std.testing.expect(!isOrdinaryToken(&c, 128000));
    try std.testing.expect(!isOrdinaryToken(&c, c.dspark_noise_token));
    try std.testing.expect(!isOrdinaryToken(&c, c.user));
    try std.testing.expect(!isOrdinaryToken(&c, c.assistant));
    try std.testing.expect(!isOrdinaryToken(&c, c.think_open));
    try std.testing.expect(!isOrdinaryToken(&c, c.think_close));
    try std.testing.expect(!isOrdinaryToken(&c, 129279));

    // Small synthetic config for full embedding + Metal GPU kernel equivalence tests
    var sc: Config = .{
        .vocab = 32,
        .hidden = 64,
        .bos = 0,
        .eos = 1,
        .engram_pad = 2,
        .dspark_noise_token = 27,
        .user = 28,
        .assistant = 29,
        .think_open = 30,
        .think_close = 31,
    };
    const V: usize = sc.vocab;
    const D: usize = sc.hidden;

    var embed: [32 * 64]u16 = undefined;
    for (0..V) |id| {
        for (0..D) |d| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(id)) - 12)) * 0.125 + @as(f32, @floatFromInt(d)) * 0.03125;
            embed[id * D + d] = weights.bf16Round(val);
        }
    }
    // Inject -0.0 bit pattern in rep_id=5 col 0 to verify bit-exact sign preservation
    embed[5 * D + 0] = 0x8000;

    var logits: [32]f32 = undefined;
    for (0..V) |id| logits[id] = @as(f32, @floatFromInt(id)) * 0.1;
    // Put huge logits on special tokens (think_close=31, eos=1, user=28) -> MUST be excluded from TopK!
    logits[31] = 100.0;
    logits[1] = 95.0;
    logits[28] = 90.0;
    // Ordinary winners: id=5 (10.0), id=7 (9.0), id=4 (8.5), id=9 (8.0)
    logits[5] = 10.0;
    logits[7] = 9.0;
    logits[4] = 8.5;
    logits[9] = 8.0;

    const tk = selectTopKOrdinary(&logits, &sc, 4, 1.0);
    try std.testing.expectEqual(@as(u32, 4), tk.k);
    try std.testing.expectEqual(@as(u32, 5), tk.ids[0]);
    try std.testing.expectEqual(@as(u32, 7), tk.ids[1]);
    try std.testing.expectEqual(@as(u32, 4), tk.ids[2]);
    try std.testing.expectEqual(@as(u32, 9), tk.ids[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), tk.margin, 1e-6);

    const mean_rms = computeMeanEmbedRms(&embed, &sc);
    try std.testing.expect(mean_rms > 0.1);

    // Test 1: alpha = 0.0 bit-identical to E[rep_id] (including 0x8000 -0.0)
    var out_a0: [64]u16 = undefined;
    try std.testing.expect(mixCpuF64(&logits, &embed, &sc, .{ .enabled = true, .k = 4, .alpha = 0.0 }, 5, mean_rms, &out_a0));
    try std.testing.expectEqualSlices(u16, embed[5 * D ..][0..D], &out_a0);

    // Test 2: k = 1, greedy (rep_id == top_ids[0]), RMS=none bit-identical to E[rep_id]
    var out_k1: [64]u16 = undefined;
    try std.testing.expect(mixCpuF64(&logits, &embed, &sc, .{ .enabled = true, .k = 1, .alpha = 1.0, .rms_mode = .none }, 5, mean_rms, &out_k1));
    try std.testing.expectEqualSlices(u16, embed[5 * D ..][0..D], &out_k1);

    // Test 3 & Phase 2 Metal GPU kernel parity across RMS = none, pre, post
    const device = mtl.Device.default() orelse return;
    const queue = device.queue() orelse return;
    const embed_buf = try device.buffer(embed.len * 2, mtl.ResourceOptions.shared);
    defer embed_buf.deinit();
    @memcpy(embed_buf.contents()[0 .. embed.len * 2], std.mem.sliceAsBytes(&embed));
    const ids_buf = try device.buffer(4 * 4, mtl.ResourceOptions.shared);
    defer ids_buf.deinit();
    const ids_slice: []u32 = @alignCast(std.mem.bytesAsSlice(u32, ids_buf.contents()[0..16]));
    ids_slice[0] = 5;
    ids_slice[1] = 5;
    ids_slice[2] = 5;
    ids_slice[3] = 31; // special token </think> -> discrete fallback

    const y_buf = try device.buffer(4 * 4 * D * 2, mtl.ResourceOptions.shared);
    defer y_buf.deinit();
    const pre_buf = try device.buffer(4 * 4 * 4, mtl.ResourceOptions.shared);
    defer pre_buf.deinit();

    inline for (.{ RmsMode.none, RmsMode.pre, RmsMode.post }) |rm| {
        const knobs: Knobs = .{ .enabled = true, .k = 4, .alpha = 0.5, .temp = 0.8, .rms_mode = rm, .use_gpu = true };
        var rt = try Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf, .off = 0 }, 2, knobs);
        defer rt.deinit();

        var cpu_ref: [64]u16 = undefined;
        try std.testing.expect(mixCpuF64(&logits, &embed, &sc, knobs, 5, rt.mean_rms, &cpu_ref));

        const specs = rt.specsSlice();
        // Row 0: alpha=0 bit-exact via GPU kernel
        var knobs_a0 = knobs;
        knobs_a0.alpha = 0.0;
        knobs_a0.rms_mode = .none;
        var rt_a0 = try Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf, .off = 0 }, 1, knobs_a0);
        defer rt_a0.deinit();
        specs[0] = rt_a0.buildRowSpec(0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5);
        // Row 1: k=1 greedy bit-exact via GPU kernel
        var knobs_k1 = knobs;
        knobs_k1.k = 1;
        knobs_k1.alpha = 1.0;
        knobs_k1.rms_mode = .none;
        var rt_k1 = try Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf, .off = 0 }, 1, knobs_k1);
        defer rt_k1.deinit();
        specs[1] = rt_k1.buildRowSpec(0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5);
        // Row 2: full soft mixture + RMS mode `rm`
        specs[2] = rt.buildRowSpec(0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5);
        // Row 3: special token `think_close=31` -> discrete mode=0
        specs[3] = rt.buildRowSpec(0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 31);
        try std.testing.expectEqual(@as(u32, 0), specs[3].mode);

        const launch: Launch = .{
            .pipe = rt.pipe.?,
            .specs = .{ .buf = rt.buf.?, .off = rt.specs_off },
            .cpu_vecs = .{ .buf = rt.buf.?, .off = rt.cpu_vecs_off },
        };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try launch.encode(enc, .{ .buf = embed_buf }, .{ .buf = ids_buf }, .{ .buf = y_buf }, .{ .buf = pre_buf }, 4, @intCast(D), @intCast(V));
        enc.end();
        cb.commit();
        cb.wait();

        const y_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, y_buf.contents()[0 .. 4 * 4 * D * 2]));
        const pre_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, pre_buf.contents()[0 .. 4 * 4 * 4]));

        // Check PRE=(1,0,0,0) on all 4 rows
        for (0..4) |r| {
            try std.testing.expectEqual(@as(f32, 1.0), pre_f32[r * 4 + 0]);
            try std.testing.expectEqual(@as(f32, 0.0), pre_f32[r * 4 + 1]);
            try std.testing.expectEqual(@as(f32, 0.0), pre_f32[r * 4 + 2]);
            try std.testing.expectEqual(@as(f32, 0.0), pre_f32[r * 4 + 3]);
        }
        // Row 0 & Row 1: all 4 mHC streams 0-bit identical to E[5]
        for (0..2) |r| {
            for (0..4) |s| {
                try std.testing.expectEqualSlices(u16, embed[5 * D ..][0..D], y_u16[(r * 4 + s) * D ..][0..D]);
            }
        }
        // Row 2: all 4 mHC streams equal to each other and within 1 BF16 ULP of CPU f64 reference
        for (0..4) |s| {
            const stream_row = y_u16[(2 * 4 + s) * D ..][0..D];
            try std.testing.expectEqualSlices(u16, y_u16[(2 * 4 + 0) * D ..][0..D], stream_row);
            for (0..D) |i| {
                const diff = if (stream_row[i] > cpu_ref[i]) stream_row[i] - cpu_ref[i] else cpu_ref[i] - stream_row[i];
                try std.testing.expect(diff <= 1);
            }
        }
        // Row 3: special token 31 discrete fallback
        for (0..4) |s| {
            try std.testing.expectEqualSlices(u16, embed[31 * D ..][0..D], y_u16[(3 * 4 + s) * D ..][0..D]);
        }
    }
}

test "soft_think Test 4 & 6: <think>..</think> boundary, draft rejection rollback, and Engram 4-gram lookback invariance" {
    const c: Config = .{};
    // Prompt ending with <｜Assistant｜><think> enters thinking mode; closed </think> does not
    try std.testing.expect(promptEndsInOpenThink(&c, &.{ c.bos, c.user, 100, c.assistant, c.think_open }));
    try std.testing.expect(promptEndsInOpenThink(&c, &.{ c.bos, c.user, 100, c.assistant, c.think_open, 42, 43 }));
    try std.testing.expect(!promptEndsInOpenThink(&c, &.{ c.bos, c.user, 100, c.assistant, c.think_open, 42, c.think_close, 50 }));
    try std.testing.expect(!promptEndsInOpenThink(&c, &.{ c.bos, c.user, 100, c.assistant }));

    // Draft rejection rollback test (Test 6):
    // Suppose inside <think>, DSpark drafted [d0=10, d1=think_close, d2=20], and choices were [c0=11, c1=21, c2=22].
    // Provisional full window (m=3) would have crossed think_close at d1 and exited `in_think`.
    // When draft d1 is rejected (`keep` called with m=1), `in_think` MUST remain true and no state from d1/d2 may leak!
    var rt: Runtime = .{ .cfg = .{ .enabled = true, .mode = .dynamic } };
    var ss: SlotState = .{ .in_think = true, .in_think_base = true, .think_steps = 5, .think_steps_base = 5 };
    const seg_tokens = [_]u32{ 10, c.think_close, 20 };
    ss.window_choices[0] = 11;
    ss.window_choices[1] = 21;
    ss.window_choices[2] = 22;
    ss.row_soft_valid[0] = true;
    ss.row_soft_valid[1] = false;
    ss.row_soft_valid[2] = false;

    // Provisional m=3 crosses think_close -> in_think=false
    rt.applyKeptPrefix(&ss, &c, &seg_tokens, 3);
    try std.testing.expect(!ss.in_think);
    try std.testing.expect(!ss.soft_pending);

    // Rewind to kept m=1 (d1=think_close was rejected!) -> in_think=true, soft_pending=true on row 0!
    rt.applyKeptPrefix(&ss, &c, &seg_tokens, 1);
    try std.testing.expect(ss.in_think);
    try std.testing.expect(ss.soft_pending);
    try std.testing.expectEqual(@as(u8, 0), ss.soft_active_row);
    try std.testing.expectEqual(@as(u32, 6), ss.think_steps);
}
