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
pub const spec = @import("soft_think_spec.zig");

const Config = host.config.Config;
const Ref = pipelines.glue.Ref;
const Allocator = std.mem.Allocator;

pub const max_k: usize = 32;
pub const max_rows: usize = pipelines.max_rows;
/// staged CPU rows per slot: one per window row, then the pending mixture's own
const cpu_seats: usize = max_rows + 1;

pub const RmsMode = enum(u32) {
    none = 0,
    pre = 1,
    post = 2,
};

pub const SwitchMode = enum(u8) {
    plain = 0,
    segment = 1,
    dynamic = 2,
    speculative = 3,
};

pub const MarginRange = struct { lo: f32, hi: f32 };
pub const StepRange = struct { start: u32, end: u32 };

pub const Knobs = struct {
    enabled: bool = false,
    k: u32 = 8,
    alpha: f32 = 0.5,
    temp: f32 = 1.0,
    rms_mode: RmsMode = .none,
    /// Mixture weights in steps of 1/`levels`, a token under half a step left out; null: as the softmax gives them.
    levels: ?u32 = null,
    mode: SwitchMode = .segment,
    /// Optional uncertainty trigger: apply soft mixture only when `(top1_logit - top2_logit) <= margin_max`.
    margin_max: ?f32 = null,
    /// Optional continuous margin ramp `lo,hi`: full `alpha` at `margin <= lo`, linearly decaying to `0` at `margin >= hi`.
    margin_range: ?MarginRange = null,
    /// Optional thinking-step decay `start,end`: full `alpha` through `start`, linearly decaying to `0` at `end`.
    step_decay: ?StepRange = null,
    /// Optional uncertainty trigger: apply soft mixture only when `H(p_topk) >= entropy_min` (nats).
    entropy_min: ?f32 = null,
    /// Optional early-exit control for 2x2 factorial experiments: inside `<think>` after `close_min_steps`,
    /// promote `</think>` if `(top1_logit - logit[think_close]) <= close_gap`, whatever sampling drew.
    close_gap: ?f32 = null,
    close_min_steps: u32 = 32,
    /// `true`: Metal GPU kernel (`tf_dsv41_soft_embed`, mode=1); `false`: CPU `f64` reference (`mixCpuF64`, mode=2).
    use_gpu: bool = true,
    /// Speculative Soft Thinking (`mode == .speculative`) relaxed vector acceptance knobs.
    spec_metric: spec.SpecMetric = .soft_cos,
    spec_tau: f32 = 0.95,
    spec_anchor: bool = true,
    spec_early: bool = false,
    spec_probe: bool = false,
    /// When true (`TF_DSV41_SOFT_CACHE_KEEP=1`), save completed soft-thinking KV snapshots under an isolated non-zero
    /// `adapter_tag` namespace so multi-turn tool calls hit full post-reply KV without polluting `SOFT_THINK=0` cache.
    cache_keep: bool = false,

    fn boolean(s: []const u8) bool {
        for ([_][]const u8{ "0", "false", "off", "no" }) |x| if (std.ascii.eqlIgnoreCase(s, x)) return false;
        return true;
    }

    fn float(s: []const u8) ?f32 {
        const v = std.fmt.parseFloat(f32, s) catch return null;
        return if (std.math.isFinite(v)) v else null;
    }

    /// An optional threshold: `none` or `off` unsets it, and what is no number leaves it.
    fn threshold(old: ?f32, s: []const u8) ?f32 {
        if (std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off")) return null;
        return float(s) orelse old;
    }

    fn marginRange(old: ?MarginRange, s: []const u8) ?MarginRange {
        if (std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off")) return null;
        const sep = std.mem.indexOfAny(u8, s, ",:") orelse return old;
        const lo = float(std.mem.trim(u8, s[0..sep], " \t")) orelse return old;
        const hi = float(std.mem.trim(u8, s[sep + 1 ..], " \t")) orelse return old;
        if (lo < 0.0 or hi < lo) return old;
        return .{ .lo = lo, .hi = hi };
    }

    fn stepRange(old: ?StepRange, s: []const u8) ?StepRange {
        if (std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off")) return null;
        const sep = std.mem.indexOfAny(u8, s, ",-:") orelse return old;
        const st = std.fmt.parseInt(u32, std.mem.trim(u8, s[0..sep], " \t"), 10) catch return old;
        const en = std.fmt.parseInt(u32, std.mem.trim(u8, s[sep + 1 ..], " \t"), 10) catch return old;
        if (en < st) return old;
        return .{ .start = st, .end = en };
    }

    /// One variable's text into its knob, from the environment and the hot file alike; blank text leaves the knob.
    fn set(k: *Knobs, key: []const u8, text: []const u8) void {
        const s = std.mem.trim(u8, text, " \t\r\n");
        if (s.len == 0) return;
        const is = struct {
            fn is(a: []const u8, b: []const u8) bool {
                return std.mem.eql(u8, a, b);
            }
        }.is;
        if (is(key, "TF_DSV41_SOFT_THINK")) {
            k.enabled = boolean(s);
        } else if (is(key, "TF_DSV41_SOFT_K")) {
            k.k = @intCast(std.math.clamp(std.fmt.parseInt(u32, s, 10) catch k.k, 1, max_k));
        } else if (is(key, "TF_DSV41_SOFT_ALPHA")) {
            k.alpha = std.math.clamp(float(s) orelse k.alpha, 0.0, 1.0);
        } else if (is(key, "TF_DSV41_SOFT_TEMP")) {
            const v = float(s) orelse k.temp;
            if (v > 1e-4) k.temp = v;
        } else if (is(key, "TF_DSV41_SOFT_RMS")) {
            k.rms_mode = if (std.ascii.eqlIgnoreCase(s, "pre")) .pre else if (std.ascii.eqlIgnoreCase(s, "post")) .post else .none;
        } else if (is(key, "TF_DSV41_SOFT_LEVELS")) {
            const off = std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off");
            k.levels = if (off) null else if (std.fmt.parseInt(u32, s, 10)) |n| std.math.clamp(n, 1, 64) else |_| k.levels;
        } else if (is(key, "TF_DSV41_SOFT_MODE")) {
            k.mode = if (std.ascii.eqlIgnoreCase(s, "plain"))
                .plain
            else if (std.ascii.eqlIgnoreCase(s, "dynamic"))
                .dynamic
            else if (std.ascii.eqlIgnoreCase(s, "speculative") or std.ascii.eqlIgnoreCase(s, "spec"))
                .speculative
            else
                .segment;
        } else if (is(key, "TF_DSV41_SOFT_MARGIN_MAX")) {
            k.margin_max = threshold(k.margin_max, s);
        } else if (is(key, "TF_DSV41_SOFT_MARGIN_RANGE")) {
            k.margin_range = marginRange(k.margin_range, s);
        } else if (is(key, "TF_DSV41_SOFT_STEP_DECAY")) {
            k.step_decay = stepRange(k.step_decay, s);
        } else if (is(key, "TF_DSV41_SOFT_ENTROPY_MIN")) {
            k.entropy_min = threshold(k.entropy_min, s);
        } else if (is(key, "TF_DSV41_THINK_CLOSE_GAP")) {
            k.close_gap = threshold(k.close_gap, s);
        } else if (is(key, "TF_DSV41_THINK_CLOSE_MIN_STEPS")) {
            k.close_min_steps = std.fmt.parseInt(u32, s, 10) catch k.close_min_steps;
        } else if (is(key, "TF_DSV41_SOFT_GPU")) {
            k.use_gpu = boolean(s);
        } else if (is(key, "TF_DSV41_SOFT_SPEC_METRIC")) {
            if (spec.SpecMetric.parse(s)) |m| k.spec_metric = m;
        } else if (is(key, "TF_DSV41_SOFT_SPEC_TAU")) {
            if (float(s)) |v| k.spec_tau = v;
        } else if (is(key, "TF_DSV41_SOFT_SPEC_ANCHOR")) {
            k.spec_anchor = boolean(s);
        } else if (is(key, "TF_DSV41_SOFT_SPEC_EARLY")) {
            k.spec_early = boolean(s);
        } else if (is(key, "TF_DSV41_SOFT_SPEC_PROBE")) {
            k.spec_probe = boolean(s);
        } else if (is(key, "TF_DSV41_SOFT_CACHE_KEEP")) {
            k.cache_keep = boolean(s);
        }
    }

    /// The environment's knobs, before `resolved`.
    pub fn fromEnv() Knobs {
        var out: Knobs = .{};
        inline for (.{
            .{ "TF_DSV41_SOFT_THINK", std.c.getenv("TF_DSV41_SOFT_THINK") },
            .{ "TF_DSV41_SOFT_K", std.c.getenv("TF_DSV41_SOFT_K") },
            .{ "TF_DSV41_SOFT_ALPHA", std.c.getenv("TF_DSV41_SOFT_ALPHA") },
            .{ "TF_DSV41_SOFT_TEMP", std.c.getenv("TF_DSV41_SOFT_TEMP") },
            .{ "TF_DSV41_SOFT_RMS", std.c.getenv("TF_DSV41_SOFT_RMS") },
            .{ "TF_DSV41_SOFT_LEVELS", std.c.getenv("TF_DSV41_SOFT_LEVELS") },
            .{ "TF_DSV41_SOFT_MODE", std.c.getenv("TF_DSV41_SOFT_MODE") },
            .{ "TF_DSV41_SOFT_MARGIN_MAX", std.c.getenv("TF_DSV41_SOFT_MARGIN_MAX") },
            .{ "TF_DSV41_SOFT_MARGIN_RANGE", std.c.getenv("TF_DSV41_SOFT_MARGIN_RANGE") },
            .{ "TF_DSV41_SOFT_STEP_DECAY", std.c.getenv("TF_DSV41_SOFT_STEP_DECAY") },
            .{ "TF_DSV41_SOFT_ENTROPY_MIN", std.c.getenv("TF_DSV41_SOFT_ENTROPY_MIN") },
            .{ "TF_DSV41_THINK_CLOSE_GAP", std.c.getenv("TF_DSV41_THINK_CLOSE_GAP") },
            .{ "TF_DSV41_THINK_CLOSE_MIN_STEPS", std.c.getenv("TF_DSV41_THINK_CLOSE_MIN_STEPS") },
            .{ "TF_DSV41_SOFT_GPU", std.c.getenv("TF_DSV41_SOFT_GPU") },
            .{ "TF_DSV41_SOFT_SPEC_METRIC", std.c.getenv("TF_DSV41_SOFT_SPEC_METRIC") },
            .{ "TF_DSV41_SOFT_SPEC_TAU", std.c.getenv("TF_DSV41_SOFT_SPEC_TAU") },
            .{ "TF_DSV41_SOFT_SPEC_ANCHOR", std.c.getenv("TF_DSV41_SOFT_SPEC_ANCHOR") },
            .{ "TF_DSV41_SOFT_SPEC_EARLY", std.c.getenv("TF_DSV41_SOFT_SPEC_EARLY") },
            .{ "TF_DSV41_SOFT_SPEC_PROBE", std.c.getenv("TF_DSV41_SOFT_SPEC_PROBE") },
            .{ "TF_DSV41_SOFT_CACHE_KEEP", std.c.getenv("TF_DSV41_SOFT_CACHE_KEEP") },
        }) |v| if (v[1]) |text| out.set(v[0], std.mem.span(text));
        return out;
    }

    /// `base` with the hot file's `NAME=value` lines over it: a name the file leaves out keeps `base`'s value.
    pub fn fromKeyValues(base: Knobs, text: []const u8) Knobs {
        var out = base;
        var it = std.mem.tokenizeAny(u8, text, "\r\n");
        while (it.next()) |line_raw| {
            const line = std.mem.trim(u8, line_raw, " \t");
            if (line.len == 0 or line[0] == '#') continue;
            const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
            out.set(std.mem.trim(u8, line[0..eq], " \t"), line[eq + 1 ..]);
        }
        return out;
    }

    /// As requests run them: dynamic switching without a trigger of its own takes the top-2 margin at 2.
    pub fn resolved(k: Knobs) Knobs {
        var out = k;
        if (k.mode == .dynamic and k.margin_max == null and k.entropy_min == null) out.margin_max = 2.0;
        // drafts can equal the target's mixtures only in steps, which the CPU reference mixer does not take
        if (k.mode == .speculative and k.spec_metric == .exact and k.levels == null) out.levels = 4;
        if (out.levels != null) out.use_gpu = true;
        return out;
    }

    pub fn hasAdaptiveAlpha(k: Knobs) bool {
        return k.margin_range != null or k.step_decay != null;
    }

    /// Non-zero isolated prompt-cache namespace tag when `enabled`, `cache_keep`, and `alpha > 0`, else `0` (base discrete cache).
    pub fn cacheTag(k: Knobs) u64 {
        if (!k.enabled or !k.cache_keep or k.alpha <= 0.0) return 0;
        var h = std.hash.XxHash64.init(0x50F7_CAC4_E000_0001);
        h.update(std.mem.asBytes(&k.k));
        h.update(std.mem.asBytes(&k.alpha));
        h.update(std.mem.asBytes(&k.temp));
        h.update(std.mem.asBytes(&k.rms_mode));
        const lv: u32 = k.levels orelse 0;
        h.update(std.mem.asBytes(&lv));
        h.update(std.mem.asBytes(&k.mode));
        const mm: f32 = k.margin_max orelse -1.0;
        h.update(std.mem.asBytes(&mm));
        const mr_lo: f32 = if (k.margin_range) |r| r.lo else -1.0;
        const mr_hi: f32 = if (k.margin_range) |r| r.hi else -1.0;
        h.update(std.mem.asBytes(&mr_lo));
        h.update(std.mem.asBytes(&mr_hi));
        const sd_st: u32 = if (k.step_decay) |r| r.start else 0;
        const sd_en: u32 = if (k.step_decay) |r| r.end else 0;
        h.update(std.mem.asBytes(&sd_st));
        h.update(std.mem.asBytes(&sd_en));
        const em: f32 = k.entropy_min orelse -1.0;
        h.update(std.mem.asBytes(&em));
        const cg: f32 = k.close_gap orelse -1.0;
        h.update(std.mem.asBytes(&cg));
        h.update(std.mem.asBytes(&k.close_min_steps));
        const ug: u8 = @intFromBool(k.use_gpu);
        h.update(std.mem.asBytes(&ug));
        h.update(std.mem.asBytes(&k.spec_metric));
        h.update(std.mem.asBytes(&k.spec_tau));
        const sa: u8 = @intFromBool(k.spec_anchor);
        h.update(std.mem.asBytes(&sa));
        const tag = h.final();
        return if (tag == 0) 1 else tag;
    }

    pub fn marginScale(k: Knobs, margin: f32) f32 {
        const mr = k.margin_range orelse return 1.0;
        if (!(margin > mr.lo)) return 1.0;
        if (margin >= mr.hi) return 0.0;
        return (mr.hi - margin) / (mr.hi - mr.lo);
    }

    pub fn stepScale(k: Knobs, steps: u32) f32 {
        const sd = k.step_decay orelse return 1.0;
        if (steps <= sd.start) return 1.0;
        if (steps >= sd.end) return 0.0;
        return @as(f32, @floatFromInt(sd.end - steps)) / @as(f32, @floatFromInt(sd.end - sd.start));
    }

    /// Effective per-row `alpha(margin, steps)` under continuous margin/step schedules and high-temperature guard;
    /// returns `null` when the row snaps to pure discrete (`mode = 0`).
    pub fn rowAlpha(k: Knobs, margin: f32, steps: u32, req_temp: f32) ?f32 {
        if (!k.hasAdaptiveAlpha() and !(req_temp > 0.8)) return k.alpha;
        if (req_temp > 1.0) return null;
        const t_scale: f32 = if (req_temp > 0.8) std.math.clamp(0.8 / req_temp, 0.0, 1.0) else 1.0;
        const w = k.marginScale(margin) * k.stepScale(steps) * t_scale;
        if (w <= 0.0) return null;
        if (k.alpha == 0.0) return 0.0;
        const a = k.alpha * w;
        return if (a < 0.02) null else a;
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
    return mixCpuF64At(logits, embed_bf16, c, cfg, rep_id, target_rms, 0, 0.0, out_bf16);
}

pub fn mixCpuF64At(
    logits: []const f32,
    embed_bf16: []const u16,
    c: *const Config,
    cfg: Knobs,
    rep_id: u32,
    target_rms: f32,
    steps: u32,
    req_temp: f32,
    out_bf16: []u16,
) bool {
    const dim: usize = c.hidden;
    std.debug.assert(out_bf16.len == dim);
    if (!cfg.enabled or !isOrdinaryToken(c, rep_id)) return false;

    const tk = selectTopKOrdinary(logits, c, cfg.k, cfg.temp);
    if (!passesUncertaintyGate(cfg, &tk)) return false;
    const eff_alpha = cfg.rowAlpha(tk.margin, steps, req_temp) orelse return false;

    const rep_row = embed_bf16[@as(usize, rep_id) * dim ..][0..dim];
    // Bit-exact fast paths for Regression Tests 1 & 2 (preserving even -0.0 bit patterns)
    if (eff_alpha == 0.0 and cfg.rms_mode != .post) {
        @memcpy(out_bf16, rep_row);
        return true;
    }
    if (tk.k == 1 and eff_alpha == 1.0 and cfg.rms_mode == .none and tk.ids[0] == rep_id) {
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

    const alpha64: f64 = @floatCast(eff_alpha);
    const one_minus: f64 = 1.0 - alpha64;
    if (eff_alpha == 0.0) {
        for (0..dim) |i| z[i] = bf16ToF64(rep_row[i]);
    } else if (eff_alpha < 1.0) {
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

/// Thinking as of one token: inside `<think>`, and the reply's thinking tokens so far.
pub const Think = struct {
    on: bool = false,
    steps: u32 = 0,

    /// The state after `tok`.
    pub fn after(t: Think, c: *const Config, tok: u32) Think {
        if (tok == c.think_open) return .{ .on = true, .steps = t.steps };
        if (tok == c.think_close) return .{ .on = false, .steps = t.steps };
        return .{ .on = t.on, .steps = t.steps + @intFromBool(t.on) };
    }
};

/// One slot's thinking state and mixtures: its last window's by row (a chain's or a tree's), and what its keep left.
pub const SlotState = struct {
    /// the request's knobs, as they stood when its prompt began
    cfg: Knobs = .{},
    /// active request's sampling temperature (`0` when greedy) for high-temperature soft dampening
    req_temp: f32 = 0.0,
    /// after the kept tokens: the next window's row 0 continues it with its real token, forced or chosen
    kept: Think = .{},
    /// `kept` and the choice after it, which the engine may still replace
    next: Think = .{},
    /// that choice's mixture (`rep_id`: the choice; mode 0: none)
    pending: RowSpec = .{},
    /// `pending` went into a launch of the open window
    injected: bool = false,
    soft_steps: u64 = 0,
    had_soft_step: bool = false,
    /// the last window by row: the state after the row's token, its choice and that choice's mixture
    n_rows: usize = 0,
    rows: [max_rows]Think = @splat(.{}),
    choices: [max_rows]u32 = @splat(0),
    specs: [max_rows]RowSpec = @splat(.{}),
    /// Speculative Soft Thinking (`mode == .speculative`) draft and verify-window tracking.
    staged_specs: [max_rows]RowSpec = @splat(.{}),
    stop_flags: [max_rows]bool = @splat(false),
    last_was_chain_spec: bool = false,
    draft_valid: bool = false,
    draft_start: u64 = 0,
    draft_anchor: u32 = 0,
    draft_n: u32 = 0,
    draft_tokens: [max_rows]u32 = @splat(0),
    draft_specs: [max_rows]RowSpec = @splat(.{}),
    /// the staged window is `draft_tokens` to its end, so its kept path ends at the first row that chose otherwise
    drafted_window: bool = false,
    probe: spec.ProbeStats = .{},

    /// A window's rows, each under its parent row (null: a chain), continue the kept state with their real tokens.
    pub fn beginWindow(ss: *SlotState, c: *const Config, tokens: []const u32, parents: ?[]const i32) void {
        if (!ss.cfg.enabled) return;
        std.debug.assert(tokens.len > 0 and tokens.len <= max_rows);
        ss.last_was_chain_spec = false;
        ss.rows[0] = ss.kept.after(c, tokens[0]);
        for (tokens[1..], 1..) |tok, r| {
            const p: usize = if (parents) |ps| @intCast(ps[r]) else r - 1;
            ss.rows[r] = ss.rows[p].after(c, tok);
        }
        ss.n_rows = tokens.len;
    }

    /// Row `row`'s early exit: `</think>` for `choice` when its logit is within `close_gap` of the best allowed one.
    pub fn earlyClose(ss: *const SlotState, c: *const Config, row: usize, logits: []const f32, mask: []const u32, choice: u32) u32 {
        const gap = ss.cfg.close_gap orelse return choice;
        const at = ss.rows[row];
        if (!ss.cfg.enabled or !at.on or at.steps < ss.cfg.close_min_steps) return choice;
        const id = c.think_close;
        if (choice == id or id >= logits.len or choice >= logits.len) return choice;
        if (!allowed(mask, id)) return choice;
        const close = logits[id];
        // the choice is one of the allowed, so most rows end here without the scan
        if (!std.math.isFinite(close) or !(logits[choice] - close <= gap)) return choice;
        for (logits, 0..) |x, i| if (x - close > gap and allowed(mask, i)) return choice;
        return id;
    }

    /// Whether structured output's `mask` (empty: none) lets a row choose `id`.
    fn allowed(mask: []const u32, id: usize) bool {
        return mask.len == 0 or (id / 32 < mask.len and mask[id / 32] >> @intCast(id % 32) & 1 == 1);
    }

    /// The last window's rows whose choice the next window embeds as a mixture: a draft after one ran without it.
    pub fn markStops(ss: *const SlotState, stops: []bool) void {
        if (!ss.cfg.enabled or stops.len == 0) return;
        if (ss.cfg.mode == .speculative and ss.last_was_chain_spec) {
            @memcpy(stops, ss.stop_flags[0..stops.len]);
            return;
        }
        for (stops, ss.specs[0..stops.len]) |*stop, sp| stop.* = sp.mode != 0;
    }

    /// Whether the choice after `at` can still be fed as a mixture; once false, it stays so for the request.
    fn mayMix(ss: *const SlotState, at: Think) bool {
        return at.on and ss.cfg.rowAlpha(0.0, at.steps + 1, ss.req_temp) != null;
    }

    /// Whether `slot` must not draft with DSpark; `last`: the open window's last kept row (null: its keep has run).
    pub fn shouldSkipDraft(ss: *const SlotState, c: *const Config, last: ?usize) bool {
        if (!ss.cfg.enabled) return false;
        const open = if (last) |r| r < ss.n_rows else false;
        const next = if (open) ss.rows[last.?].after(c, ss.choices[last.?]) else ss.next;
        const soft = (if (open) ss.specs[last.?].mode else ss.pending.mode) != 0;
        return switch (ss.cfg.mode) {
            .plain, .segment => ss.mayMix(next) or soft,
            .dynamic => soft,
            .speculative => false,
        };
    }

    /// Whether non-DSpark verbatim copy-drafters / tree siblings must be suppressed so every draft carries a RowSpec.
    pub fn shouldHoldCopies(ss: *const SlotState, c: *const Config, last: ?usize) bool {
        if (!ss.cfg.enabled) return false;
        const open = if (last) |r| r < ss.n_rows else false;
        const next = if (open) ss.rows[last.?].after(c, ss.choices[last.?]) else ss.next;
        const soft = (if (open) ss.specs[last.?].mode else ss.pending.mode) != 0;
        return switch (ss.cfg.mode) {
            .plain, .segment, .speculative => ss.mayMix(next) or soft,
            .dynamic => soft,
        };
    }

    /// Whether DSpark `propose` should extract Top-K Markov-adjusted `RowSpec`s for this slot's upcoming `<think>` block.
    pub fn wantsSpeculativeDraft(ss: *const SlotState) bool {
        if (!ss.cfg.enabled or ss.cfg.mode != .speculative) return false;
        if (ss.pending.mode != 0) return true;
        return ss.mayMix(ss.next);
    }

    /// Whether a row of `tokens` (a window from `ss.kept`) reads more logits than its best: one that may mix, or one
    /// late enough to leave thinking on `</think>`'s. When false, `lm_head` may run the INT8 screen.
    pub fn needsFullHead(ss: *const SlotState, c: *const Config, tokens: []const u32) bool {
        if (!ss.cfg.enabled) return false;
        const closes = ss.cfg.close_gap != null and ss.kept.steps + tokens.len >= ss.cfg.close_min_steps;
        var th = ss.kept;
        for (tokens) |tok| {
            th = th.after(c, tok);
            if (ss.mayMix(th) or (closes and th.on)) return true;
        }
        return false;
    }

    pub fn setSamplingTemp(ss: *SlotState, smp: ?host.lanes.Sampling) void {
        ss.req_temp = if (smp) |sm| @floatCast(sm.temperature) else 0.0;
    }

    /// Record DSpark's `drafts` and candidate-derived `raw_specs` for the window starting at `(start, anchor)`.
    pub fn recordDraftSpecs(
        ss: *SlotState,
        c: *const Config,
        start: u64,
        anchor: u32,
        drafts: []const u32,
        raw_specs: []const RowSpec,
    ) void {
        if (!ss.cfg.enabled or ss.cfg.mode != .speculative) return;
        const n = @min(@min(drafts.len, raw_specs.len), max_rows);
        ss.draft_valid = n > 0;
        ss.draft_start = start;
        ss.draft_anchor = anchor;
        ss.draft_n = @intCast(n);
        var think = ss.next;
        for (0..n) |i| {
            const tok = drafts[i];
            ss.draft_tokens[i] = tok;
            think = think.after(c, tok);
            const allow_soft = think.on and isOrdinaryToken(c, tok);
            ss.draft_specs[i] = if (allow_soft) raw_specs[i] else .{ .mode = 0, .rep_id = tok };
        }
    }

    /// Stage the `RowSpec`s for an upcoming verify window `ids` at `seg_start` into `ss.staged_specs[0..ids.len]`.
    /// Returns true when at least one row uses soft embedding (`mode != 0`).
    pub fn stageWindowSpecs(ss: *SlotState, seg_start: u64, ids: []const u32, is_tree: bool) bool {
        const n = @min(ids.len, max_rows);
        for (0..n) |r| ss.staged_specs[r] = .{ .mode = 0, .rep_id = ids[r] };
        ss.drafted_window = false;
        if (n == 0 or !ss.cfg.enabled) return false;
        var any_soft = false;
        if (ss.pending.mode != 0 and ss.pending.rep_id == ids[0]) {
            ss.staged_specs[0] = ss.pending;
            any_soft = true;
        }
        if (ss.cfg.mode == .speculative and !is_tree and ss.draft_valid and seg_start == ss.draft_start and ids[0] == ss.draft_anchor) {
            var r: usize = 1;
            while (r < n and (r - 1) < ss.draft_n and ids[r] == ss.draft_tokens[r - 1]) : (r += 1) {
                ss.staged_specs[r] = ss.draft_specs[r - 1];
                if (ss.staged_specs[r].mode != 0) any_soft = true;
            }
            ss.drafted_window = r == n;
        }
        return any_soft;
    }

    /// Query whether `Early` behind-the-verify speculative drafter chaining is allowed on `slot`.
    pub fn armAllowed(ss: *const SlotState) bool {
        if (!ss.cfg.enabled) return true;
        if (ss.cfg.mode == .speculative and ss.cfg.spec_early) return true;
        return !ss.mayMix(ss.next) and ss.pending.mode == 0;
    }
};

/// Target-owned Soft Thinking runtime state (inert when `!cfg.enabled`).
pub const Runtime = struct {
    /// the knobs the next prompt takes: the hot file's over the environment's
    cfg: Knobs = .{},
    env: Knobs = .{},
    pipe: ?mtl.Pipeline = null,
    buf: ?mtl.Buffer = null,
    specs_off: usize = 0,
    dspark_specs_off: usize = 0,
    cpu_vecs_off: usize = 0,
    cpu_row_Cap: usize = 0,
    dim: u32 = 0,
    mean_rms: f32 = 0.0,
    hot_file: ?[*:0]const u8 = null,
    test_embed: ?[]const u16 = null,
    /// the launch being built, when one of its rows is soft (`target_launch.run` clears it: never the next launch's)
    active_launch: ?Launch = null,
    /// separate DSpark row-0 soft anchor launch descriptor (never races with Target's `specs_off`)
    active_dspark_launch: ?Launch = null,
    /// rows staged for the launch being built
    staged: usize = 0,
    total_soft_injections: u64 = 0,

    pub fn init(device: mtl.Device, c: *const Config, embed_ref: Ref, slots: u32) !Runtime {
        const env = Knobs.fromEnv();
        const hot = std.c.getenv("TF_DSV41_SOFT_HOT_FILE");
        if (!env.enabled and hot == null) return .{};
        var rt = try initWithKnobsFull(device, c, embed_ref, slots, env.resolved(), hot != null);
        rt.env = env;
        rt.hot_file = hot;
        rt.reloadHotFile();
        const k = rt.cfg;
        std.log.info(
            "dsv41 soft_think: {s} (mode={s}, k={d}, alpha={d:.3}, temp={d:.3}, rms={s}, mean_rms={d:.5}, gpu={}, hot file {s})",
            .{ if (k.enabled) "enabled" else "off", @tagName(k.mode), k.k, k.alpha, k.temp, @tagName(k.rms_mode), rt.mean_rms, k.use_gpu, if (hot != null) "read at each prompt" else "none" },
        );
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
        const total_specs_bytes = 2 * specs_bytes;
        const cpu_rows: usize = @max(@as(usize, slots), 1) * cpu_seats;
        const cpu_bytes = if (!cfg.use_gpu or force_full_alloc) cpu_rows * @as(usize, c.hidden) * 2 else 256;
        const buf = try device.buffer(total_specs_bytes + cpu_bytes, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        @memset(buf.contents()[0 .. total_specs_bytes + cpu_bytes], 0);

        var mean_rms: f32 = 0.0;
        if (cfg.rms_mode != .none or force_full_alloc) {
            const total_elems = @as(usize, c.vocab) * c.hidden;
            if (embed_ref.off + total_elems * 2 <= embed_ref.buf.length()) {
                const raw = (embed_ref.buf.contents() + embed_ref.off)[0 .. total_elems * 2];
                const embed_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
                mean_rms = computeMeanEmbedRms(embed_bf16, c);
            }
        }

        return .{
            .cfg = cfg,
            .pipe = pipe,
            .buf = buf,
            .specs_off = 0,
            .dspark_specs_off = specs_bytes,
            .cpu_vecs_off = total_specs_bytes,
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
        rt.cfg = Knobs.fromKeyValues(rt.env, buf[0..n]).resolved();
    }

    /// A prompt begins on `ss`'s slot: it takes the knobs of now to its end, whatever later prompts read.
    pub fn beginPrompt(rt: *Runtime, ss: *SlotState) void {
        rt.reloadHotFile();
        ss.* = .{ .cfg = rt.cfg };
    }

    fn specsSlice(rt: *const Runtime) []RowSpec {
        const b = rt.buf.?;
        const bytes = (b.contents() + rt.specs_off)[0 .. max_rows * @sizeOf(RowSpec)];
        return @alignCast(std.mem.bytesAsSlice(RowSpec, bytes));
    }

    fn dsparkSpecsSlice(rt: *const Runtime) []RowSpec {
        const b = rt.buf.?;
        const bytes = (b.contents() + rt.dspark_specs_off)[0 .. max_rows * @sizeOf(RowSpec)];
        return @alignCast(std.mem.bytesAsSlice(RowSpec, bytes));
    }

    /// Stage DSpark block rows `[anchor, noise x (block - 1)]` per ask so row 0 (`anchor`) uses `ss.pending` when active.
    pub fn stageDsparkAnchors(rt: *Runtime, slots: anytype, asks: anytype, block: u32, noise_id: u32) bool {
        rt.active_dspark_launch = null;
        if (rt.pipe == null or rt.buf == null or block == 0) return false;
        const total = asks.len * @as(usize, block);
        if (total == 0 or total > max_rows) return false;
        const specs = rt.dsparkSpecsSlice()[0..total];
        var any_soft = false;
        for (asks, 0..) |a, j| {
            const base = j * @as(usize, block);
            specs[base] = .{ .mode = 0, .rep_id = a.anchor };
            for (1..block) |i| specs[base + i] = .{ .mode = 0, .rep_id = noise_id };
            if (a.slot < slots.len) {
                const ss = &slots[a.slot].soft;
                if (ss.cfg.enabled and ss.cfg.mode == .speculative and ss.cfg.spec_anchor and ss.pending.mode != 0 and ss.pending.rep_id == a.anchor) {
                    specs[base] = ss.pending;
                    any_soft = true;
                }
            }
        }
        if (!any_soft) return false;
        const b = rt.buf.?;
        rt.active_dspark_launch = .{
            .pipe = rt.pipe.?,
            .specs = .{ .buf = b, .off = rt.dspark_specs_off },
            .cpu_vecs = .{ .buf = b, .off = rt.cpu_vecs_off },
        };
        return true;
    }

    pub fn finishPrompt(rt: *const Runtime, ss: *SlotState, slot_idx: u32) void {
        _ = rt;
        if (ss.cfg.enabled and ss.cfg.spec_probe) {
            ss.probe.emitStderr(slot_idx, ss.cfg);
        }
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

    fn buildRowSpec(
        rt: *const Runtime,
        cfg: Knobs,
        slot_idx: u32,
        row_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        logits: []const f32,
        rep_id: u32,
    ) RowSpec {
        return rt.buildRowSpecAt(cfg, slot_idx, row_idx, c, embed_ref, logits, rep_id, 0, 0.0);
    }

    fn buildRowSpecAt(
        rt: *const Runtime,
        cfg: Knobs,
        slot_idx: u32,
        row_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        logits: []const f32,
        rep_id: u32,
        steps: u32,
        req_temp: f32,
    ) RowSpec {
        if (!cfg.enabled or !isOrdinaryToken(c, rep_id)) {
            return .{ .mode = 0, .rep_id = rep_id };
        }
        if (!cfg.use_gpu) {
            const cpu_slot: usize = @as(usize, slot_idx) * cpu_seats + row_idx;
            if (cpu_slot < rt.cpu_row_Cap) {
                const dst = rt.cpuVecRow(cpu_slot);
                if (mixCpuF64At(logits, embedSlice(c, embed_ref), c, cfg, rep_id, rt.mean_rms, steps, req_temp, dst)) {
                    return .{ .mode = 2, .rep_id = rep_id, .cpu_slot = @intCast(cpu_slot) };
                }
            }
            return .{ .mode = 0, .rep_id = rep_id };
        }
        const tk = selectTopKOrdinary(logits, c, cfg.k, cfg.temp);
        if (!passesUncertaintyGate(cfg, &tk)) {
            return .{ .mode = 0, .rep_id = rep_id };
        }
        const eff_alpha = cfg.rowAlpha(tk.margin, steps, req_temp) orelse return .{ .mode = 0, .rep_id = rep_id };
        var sp: RowSpec = .{
            .mode = 1,
            .rep_id = rep_id,
            .k = tk.k,
            .rms_mode = @backingInt(cfg.rms_mode),
            .alpha = eff_alpha,
            .target_rms = rt.mean_rms,
        };
        @memcpy(sp.ids[0..tk.k], tk.ids[0..tk.k]);
        @memcpy(sp.weights[0..tk.k], tk.probs[0..tk.k]);
        return if (cfg.levels) |n| spec.stepped(sp, n) else sp;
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
        if (!ss.cfg.enabled) return;
        ss.rows[0] = .{ .on = promptEndsInOpenThink(c, prompt_ids) };
        ss.n_rows = 1;
        rt.observeRow(ss, slot_idx, c, embed_ref, 0, logits, choice);
        rt.keepTo(ss, c, 0);
    }

    /// Start a launch's rows: none is soft until `stageRun` says so.
    pub fn beginLaunch(rt: *Runtime) void {
        rt.active_launch = null;
        rt.staged = 0;
    }

    /// The launch's next `ids.len` rows run on `ss`'s slot: the first is soft when it is `pending`'s choice.
    pub fn stageRun(rt: *Runtime, ss: *SlotState, ids: []const u32) void {
        rt.stageRunSpec(ss, 0, ids, true);
    }

    /// Stage a chain or tree segment's rows (`is_tree=false` enables multi-row Draft-Soft staging in `.speculative`).
    pub fn stageRunSpec(rt: *Runtime, ss: *SlotState, seg_start: u64, ids: []const u32, is_tree: bool) void {
        const any_soft = ss.stageWindowSpecs(seg_start, ids, is_tree);
        if (rt.pipe == null or rt.buf == null) return;
        const specs = rt.specsSlice()[rt.staged..][0..ids.len];
        @memcpy(specs, ss.staged_specs[0..ids.len]);
        rt.staged += ids.len;
        if (!any_soft) return;
        ss.injected = true;
        ss.had_soft_step = true;
        const b = rt.buf.?;
        rt.active_launch = .{
            .pipe = rt.pipe.?,
            .specs = .{ .buf = b, .off = rt.specs_off },
            .cpu_vecs = .{ .buf = b, .off = rt.cpu_vecs_off },
        };
    }

    /// Before `target_launch.run`: stage the rows of `group`'s windows.
    pub fn prepareLaunch(rt: *Runtime, slots: anytype, group: []const host.iface.Segment) void {
        rt.beginLaunch();
        for (group) |g| rt.stageRunSpec(&slots[g.slot].soft, g.start, g.tokens, false);
    }

    /// Row `row` chose `choice` from `logits`: its mixture is the next window's row 0 when this row is the last kept.
    pub fn observeRow(
        rt: *const Runtime,
        ss: *SlotState,
        slot_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        row: usize,
        logits: []const f32,
        choice: u32,
    ) void {
        if (!ss.cfg.enabled) return;
        ss.choices[row] = choice;
        const after = ss.rows[row].after(c, choice);
        const soft = after.on and isOrdinaryToken(c, choice);
        ss.specs[row] = if (soft) rt.buildRowSpecAt(ss.cfg, slot_idx, @intCast(row), c, embed_ref, logits, choice, after.steps, ss.req_temp) else .{ .rep_id = choice };
    }

    /// After `windowGroup` picks `choices` for a chain: the early exit row by row, then every row kept until `keep`.
    pub fn observeWindowSegment(
        rt: *Runtime,
        ss: *SlotState,
        slot_idx: u32,
        c: *const Config,
        embed_ref: Ref,
        seg_tokens: []const u32,
        seg_logits: []const f32,
        masks: []const u32,
        choices: []u32,
    ) void {
        if (!ss.cfg.enabled) return;
        const n = seg_tokens.len;
        const V: usize = c.vocab;
        const words = masks.len / n;
        ss.beginWindow(c, seg_tokens, null);
        for (choices[0..n], 0..) |*ch, r| {
            const logits = seg_logits[r * V ..][0..V];
            ch.* = ss.earlyClose(c, r, logits, masks[r * words ..][0..words], ch.*);
            rt.observeRow(ss, slot_idx, c, embed_ref, r, logits, ch.*);
        }
        if (ss.cfg.mode == .speculative) {
            ss.last_was_chain_spec = true;
            const emb_opt: ?[]const u16 = if (rt.test_embed) |te| te else if (rt.buf != null and rt.dim > 0) embedSlice(c, embed_ref) else null;
            if (n > 1 and ss.rows[0].on) ss.probe.windows += 1;
            @memset(ss.stop_flags[0..n], false);
            for (0..n - 1) |r| {
                const want = &ss.specs[r];
                const ran = &ss.staged_specs[r + 1];
                if (choices[r] != seg_tokens[r + 1]) {
                    if (want.mode != 0) ss.probe.recordRow(r, false, false, null);
                    // a forced window keeps its rows whatever they chose; a drafted one ends here
                    if (ss.drafted_window) break;
                    continue;
                }
                if (want.mode == 0 and ran.mode == 0) continue;
                const v = spec.judge(ss.cfg, want, ran, emb_opt, c.hidden);
                ss.probe.recordRow(r, true, v.pass, v.ag);
                if (v.pass) continue;
                ss.stop_flags[r] = true; // the kept path ends here: the rows after it ran on a mixture the target refused
                break;
            }
            ss.draft_valid = false;
        }
        rt.keepTo(ss, c, n - 1);
    }

    /// The last window's kept rows end at `last`: the slot takes that row's state, choice and mixture.
    pub fn keepTo(rt: *Runtime, ss: *SlotState, c: *const Config, last: usize) void {
        if (!ss.cfg.enabled or last >= ss.n_rows) return;
        if (ss.injected) {
            ss.injected = false;
            ss.soft_steps += 1;
            rt.total_soft_injections += 1;
        }
        ss.kept = ss.rows[last];
        ss.next = ss.kept.after(c, ss.choices[last]);
        ss.pending = ss.specs[last];
        if (ss.pending.mode != 2) return;
        // the next window's launches may write this row's staged vector before its last one reads it
        const seat = @as(usize, ss.pending.cpu_slot) / cpu_seats * cpu_seats + max_rows;
        @memcpy(rt.cpuVecRow(seat), rt.cpuVecRow(ss.pending.cpu_slot));
        ss.pending.cpu_slot = @intCast(seat);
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
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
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
        specs[0] = rt_a0.buildRowSpec(knobs_a0, 0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5);
        // Row 1: k=1 greedy bit-exact via GPU kernel
        var knobs_k1 = knobs;
        knobs_k1.k = 1;
        knobs_k1.alpha = 1.0;
        knobs_k1.rms_mode = .none;
        var rt_k1 = try Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf, .off = 0 }, 1, knobs_k1);
        defer rt_k1.deinit();
        specs[1] = rt_k1.buildRowSpec(knobs_k1, 0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5);
        // Row 2: full soft mixture + RMS mode `rm`
        specs[2] = rt.buildRowSpec(knobs, 0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5);
        // Row 3: special token `think_close=31` -> discrete mode=0
        specs[3] = rt.buildRowSpec(knobs, 0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 31);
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
    // Inside <think>, DSpark drafted [d1=think_close, d2=20] after d0=10; the choices were [c0=11, c1=21, c2=22].
    // Provisional full window (m=3) would have crossed think_close at d1 and exited thinking.
    // When draft d1 is rejected (`keep` called with row 0 alone), thinking MUST go on and no state from d1/d2 may leak!
    const lg = try std.testing.allocator.alloc(f32, 3 * @as(usize, c.vocab));
    defer std.testing.allocator.free(lg);
    @memset(lg, 0.0);
    var rt: Runtime = .{ .cfg = .{ .enabled = true, .mode = .dynamic } };
    var ss: SlotState = .{ .cfg = rt.cfg, .kept = .{ .on = true, .steps = 4 } };
    var picks = [_]u32{ 11, 21, 22 };

    // Provisional m=3 crosses think_close -> thinking is over
    rt.observeWindowSegment(&ss, 0, &c, undefined, &.{ 10, c.think_close, 20 }, lg, &.{}, &picks);
    try std.testing.expect(!ss.next.on);
    try std.testing.expectEqual(@as(u32, 0), ss.pending.mode);

    // Rewind to kept m=1 (d1=think_close was rejected!) -> still thinking, row 0's mixture pending!
    try std.testing.expect(ss.shouldSkipDraft(&c, 0));
    rt.keepTo(&ss, &c, 0);
    try std.testing.expect(ss.next.on);
    try std.testing.expect(ss.pending.mode != 0);
    try std.testing.expectEqual(@as(u32, 11), ss.pending.rep_id);
    try std.testing.expectEqual(@as(u32, 6), ss.next.steps);
}
