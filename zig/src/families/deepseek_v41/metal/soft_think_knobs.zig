//! Soft Thinking's settings: TF_DSV41_SOFT_* and TF_DSV41_THINK_CLOSE_*, from the environment and the hot file.
const std = @import("std");
const environment = @import("sys").environment;
const spec = @import("soft_think_spec.zig");

pub const max_k: usize = 32;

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
    /// mixture weights in steps of 1/`levels`, a token under half a step left out; null: as the softmax gives them
    levels: ?u32 = null,
    mode: SwitchMode = .segment,
    /// mix only a row whose best two logits are within this
    margin_max: ?f32 = null,
    /// `alpha` in full up to margin `lo`, falling to 0 at `hi`
    margin_range: ?MarginRange = null,
    /// `alpha` in full through thinking step `start`, falling to 0 at `end`
    step_decay: ?StepRange = null,
    /// mix only a row whose top-k entropy is at least this (nats)
    entropy_min: ?f32 = null,
    /// after `close_min_steps`, `</think>` within this of the best logit ends thinking, whatever sampling drew
    close_gap: ?f32 = null,
    close_min_steps: u32 = 32,
    /// mix on the GPU (`RowSpec` mode 1), or by the CPU's float64 reference (mode 2)
    use_gpu: bool = true,
    /// `mode == .speculative`: how near a draft's mixture must be to the target's
    spec_metric: spec.SpecMetric = .soft_cos,
    spec_tau: f32 = 0.95,
    spec_anchor: bool = true,
    spec_early: bool = false,
    spec_probe: bool = false,
    /// keep finished replies' states in the prompt cache, under a tag of their own (`cacheTag`)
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
            .{ "TF_DSV41_SOFT_THINK", environment.rawText("TF_DSV41_SOFT_THINK") },
            .{ "TF_DSV41_SOFT_K", environment.rawText("TF_DSV41_SOFT_K") },
            .{ "TF_DSV41_SOFT_ALPHA", environment.rawText("TF_DSV41_SOFT_ALPHA") },
            .{ "TF_DSV41_SOFT_TEMP", environment.rawText("TF_DSV41_SOFT_TEMP") },
            .{ "TF_DSV41_SOFT_RMS", environment.rawText("TF_DSV41_SOFT_RMS") },
            .{ "TF_DSV41_SOFT_LEVELS", environment.rawText("TF_DSV41_SOFT_LEVELS") },
            .{ "TF_DSV41_SOFT_MODE", environment.rawText("TF_DSV41_SOFT_MODE") },
            .{ "TF_DSV41_SOFT_MARGIN_MAX", environment.rawText("TF_DSV41_SOFT_MARGIN_MAX") },
            .{ "TF_DSV41_SOFT_MARGIN_RANGE", environment.rawText("TF_DSV41_SOFT_MARGIN_RANGE") },
            .{ "TF_DSV41_SOFT_STEP_DECAY", environment.rawText("TF_DSV41_SOFT_STEP_DECAY") },
            .{ "TF_DSV41_SOFT_ENTROPY_MIN", environment.rawText("TF_DSV41_SOFT_ENTROPY_MIN") },
            .{ "TF_DSV41_THINK_CLOSE_GAP", environment.rawText("TF_DSV41_THINK_CLOSE_GAP") },
            .{ "TF_DSV41_THINK_CLOSE_MIN_STEPS", environment.rawText("TF_DSV41_THINK_CLOSE_MIN_STEPS") },
            .{ "TF_DSV41_SOFT_GPU", environment.rawText("TF_DSV41_SOFT_GPU") },
            .{ "TF_DSV41_SOFT_SPEC_METRIC", environment.rawText("TF_DSV41_SOFT_SPEC_METRIC") },
            .{ "TF_DSV41_SOFT_SPEC_TAU", environment.rawText("TF_DSV41_SOFT_SPEC_TAU") },
            .{ "TF_DSV41_SOFT_SPEC_ANCHOR", environment.rawText("TF_DSV41_SOFT_SPEC_ANCHOR") },
            .{ "TF_DSV41_SOFT_SPEC_EARLY", environment.rawText("TF_DSV41_SOFT_SPEC_EARLY") },
            .{ "TF_DSV41_SOFT_SPEC_PROBE", environment.rawText("TF_DSV41_SOFT_SPEC_PROBE") },
            .{ "TF_DSV41_SOFT_CACHE_KEEP", environment.rawText("TF_DSV41_SOFT_CACHE_KEEP") },
        }) |v| if (v[1]) |text| out.set(v[0], text);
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

    /// The prompt cache tag of the states these knobs mix into; 0, the base cache's, when they keep or mix nothing.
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

    /// A row's `alpha` after the margin and step ramps and the temperature rule; null when the row stays discrete.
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
