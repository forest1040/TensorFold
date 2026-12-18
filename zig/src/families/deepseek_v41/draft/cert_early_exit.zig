//! CertHead Early-Exit Controller for DeepSeek-V4.1:
//! 1. Zero-weight calibrated certainty early-exit for speculative DSpark draft rollouts (`shouldStopDraft` / `trimDraftDepth`).
//! 2. Fail-closed target-layer early-exit gate (`shouldExitTargetLayer` / `evalLayerExit`) for checkpoints with
//!    trained mid-layer CertHead projection weights.
//!
//! Strictly gated by `TF_DSV41_CERT_EARLY_EXIT=1` (default `false` for 0-byte A-B-B-A invariance).

const std = @import("std");
const builtin = @import("builtin");

pub const default_draft_min_prob: f64 = 0.35;
pub const default_target_min_prob: f64 = 0.95;
pub const default_target_min_margin: f64 = 2.5;
pub const default_min_draft_tokens: usize = 1;

pub const Config = struct {
    /// TF_DSV41_CERT_EARLY_EXIT: master switch (default false for 0-byte A-B-B-A).
    enabled: bool = false,
    /// TF_DSV41_CERT_DRAFT_MIN_PROB: minimum step certainty & cumulative survival prob for draft extension.
    draft_min_prob: f64 = default_draft_min_prob,
    /// TF_DSV41_CERT_TARGET_MIN_PROB: minimum calibrated CertHead probability for target mid-layer early-exit.
    target_min_prob: f64 = default_target_min_prob,
    /// TF_DSV41_CERT_TARGET_MIN_MARGIN: minimum top-1 vs top-2 logit margin for target mid-layer early-exit.
    target_min_margin: f64 = default_target_min_margin,
    /// Minimum draft tokens preserved before early-exit can halt a speculative rollout.
    min_draft_tokens: usize = default_min_draft_tokens,
};

pub const Telemetry = struct {
    draft_early_exits: u64 = 0,
    draft_tokens_saved: u64 = 0,
    target_early_exits: u64 = 0,
    target_exit_layer_sum: u64 = 0,
    mean_exit_layer: f64 = 0.0,

    pub fn recordDraftExit(self: *Telemetry, tokens_saved: usize) void {
        if (tokens_saved == 0) return;
        self.draft_early_exits += 1;
        self.draft_tokens_saved += @intCast(tokens_saved);
    }

    pub fn recordTargetExit(self: *Telemetry, layer_idx: usize) void {
        self.target_early_exits += 1;
        self.target_exit_layer_sum += @intCast(layer_idx);
        self.mean_exit_layer = @as(f64, @floatFromInt(self.target_exit_layer_sum)) /
            @as(f64, @floatFromInt(self.target_early_exits));
    }
};

pub const CertEarlyExit = struct {
    cfg: Config = .{},
    telemetry: Telemetry = .{},

    pub fn init(cfg: Config) CertEarlyExit {
        return .{ .cfg = cfg };
    }

    pub fn isEnabled(self: *const CertEarlyExit) bool {
        return self.cfg.enabled;
    }

    pub fn fromEnv() error{InvalidEnvironment}!CertEarlyExit {
        return parse(osGetenv);
    }

    pub fn parse(get: *const fn ([:0]const u8) ?[]const u8) error{InvalidEnvironment}!CertEarlyExit {
        var cfg: Config = .{};
        cfg.enabled = try parseBool(get("TF_DSV41_CERT_EARLY_EXIT"), false);
        cfg.draft_min_prob = try parseProb(get("TF_DSV41_CERT_DRAFT_MIN_PROB"), default_draft_min_prob);
        cfg.target_min_prob = try parseProb(get("TF_DSV41_CERT_TARGET_MIN_PROB"), default_target_min_prob);
        cfg.target_min_margin = try parseNonNeg(get("TF_DSV41_CERT_TARGET_MIN_MARGIN"), default_target_min_margin);
        return .{ .cfg = cfg };
    }

    /// Numerically stable sigmoid converting a finite CertHead logit to probability in [0, 1].
    /// Non-finite inputs return NaN so downstream checks fail closed.
    pub fn sigmoid(logit: f64) f64 {
        if (!std.math.isFinite(logit)) return std.math.nan(f64);
        if (logit >= 0.0) {
            return 1.0 / (1.0 + @exp(-logit));
        }
        const e = @exp(logit);
        return e / (1.0 + e);
    }

    /// Halts speculative draft extension cleanly before draft `step_idx` (0-based) once step certainty,
    /// coupled-Gumbel margin-adjusted certainty, or cumulative survival probability drops below
    /// `cfg.draft_min_prob`.
    ///
    /// - When disabled: always returns `false` (strict 0-byte A-B-B-A).
    /// - Preserves minimum `cfg.min_draft_tokens` (default 1) draft floor when enabled.
    /// - `coupled_gumbel_margin < 0.0` signals margin unavailable (e.g. greedy T=0) and is ignored.
    /// - Non-finite `step_conf`, `cum_prob`, or `coupled_gumbel_margin` halts extension (for `step_idx >= min_draft_tokens`).
    pub fn shouldStopDraft(
        self: *const CertEarlyExit,
        step_idx: usize,
        step_conf: f64,
        coupled_gumbel_margin: f64,
        cum_prob: f64,
    ) bool {
        if (!self.cfg.enabled) return false;
        if (step_idx < self.cfg.min_draft_tokens) return false;
        if (!std.math.isFinite(step_conf) or !std.math.isFinite(cum_prob) or !std.math.isFinite(coupled_gumbel_margin)) {
            return true;
        }
        if (step_conf < self.cfg.draft_min_prob) return true;
        if (cum_prob < self.cfg.draft_min_prob) return true;
        if (coupled_gumbel_margin >= 0.0) {
            const margin_scale = sigmoid(coupled_gumbel_margin);
            if (!std.math.isFinite(margin_scale)) return true;
            if (step_conf * margin_scale < self.cfg.draft_min_prob) return true;
            if (cum_prob * margin_scale < self.cfg.draft_min_prob) return true;
        }
        return false;
    }

    /// Evaluates a draft chain `[0..proposed_k)` with per-step calibrated confidences `conf` and
    /// optional coupled-Gumbel margins `margins`, returning the surviving draft count and updating
    /// draft early-exit telemetry if shortened.
    ///
    /// When disabled: returns `proposed_k` unchanged with zero telemetry side effects.
    pub fn trimDraftDepth(
        self: *CertEarlyExit,
        proposed_k: usize,
        conf: []const f64,
        margins: []const f64,
    ) usize {
        if (!self.cfg.enabled or proposed_k == 0) return proposed_k;
        const limit = @min(proposed_k, conf.len);
        if (limit == 0) return proposed_k;
        var cum_prob: f64 = 1.0;
        var keep_k: usize = 0;
        for (0..limit) |step_idx| {
            const p = conf[step_idx];
            const m: f64 = if (step_idx < margins.len) margins[step_idx] else -1.0;
            if (std.math.isFinite(p) and std.math.isFinite(cum_prob)) {
                cum_prob *= @min(@max(p, 0.0), 1.0);
            } else {
                cum_prob = std.math.nan(f64);
            }
            if (self.shouldStopDraft(step_idx, p, m, cum_prob)) break;
            keep_k = step_idx + 1;
        }
        if (keep_k < limit) {
            self.telemetry.recordDraftExit(limit - keep_k);
        }
        return keep_k;
    }

    /// Fail-closed target-layer early-exit decision.
    ///
    /// Never exits if:
    /// - controller is disabled,
    /// - a grammar / structured mask constraint is active (`grammar_masked == true`),
    /// - `num_layers == 0`, `layer_idx < min_exit_layer`, or `layer_idx + 1 >= num_layers` (final layer),
    /// - `cert_prob` or `top1_margin` is NaN / non-finite,
    /// - `cert_prob` is outside `[0.0, 1.0]` or `< cfg.target_min_prob`,
    /// - `top1_margin < cfg.target_min_margin`.
    pub fn shouldExitTargetLayer(
        self: *const CertEarlyExit,
        layer_idx: usize,
        min_exit_layer: usize,
        num_layers: usize,
        cert_prob: f64,
        top1_margin: f64,
        grammar_masked: bool,
    ) bool {
        if (!self.cfg.enabled) return false;
        if (grammar_masked) return false;
        if (num_layers == 0 or layer_idx < min_exit_layer or layer_idx + 1 >= num_layers) return false;
        if (!std.math.isFinite(cert_prob) or !std.math.isFinite(top1_margin)) return false;
        if (cert_prob < 0.0 or cert_prob > 1.0) return false;
        if (cert_prob < self.cfg.target_min_prob) return false;
        if (top1_margin < self.cfg.target_min_margin) return false;
        return true;
    }

    /// Stateful target-layer CertHead evaluation: converts raw `cert_logit` via sigmoid, runs
    /// fail-closed `shouldExitTargetLayer`, and updates target telemetry when exit triggers.
    pub fn evalLayerExit(
        self: *CertEarlyExit,
        layer_idx: usize,
        min_exit_layer: usize,
        num_layers: usize,
        cert_logit: f64,
        top1_margin: f64,
        grammar_masked: bool,
    ) bool {
        const cert_prob = sigmoid(cert_logit);
        if (!self.shouldExitTargetLayer(layer_idx, min_exit_layer, num_layers, cert_prob, top1_margin, grammar_masked)) {
            return false;
        }
        self.telemetry.recordTargetExit(layer_idx);
        return true;
    }

    pub fn describe(self: *const CertEarlyExit, buf: []u8) []const u8 {
        if (!self.cfg.enabled) return "off";
        return std.fmt.bufPrint(
            buf,
            "on (draft_min_prob={d:.2}, target_min_prob={d:.2}, target_min_margin={d:.2}, draft_exits={d}, saved={d}, target_exits={d}, mean_exit_layer={d:.2})",
            .{
                self.cfg.draft_min_prob,
                self.cfg.target_min_prob,
                self.cfg.target_min_margin,
                self.telemetry.draft_early_exits,
                self.telemetry.draft_tokens_saved,
                self.telemetry.target_early_exits,
                self.telemetry.mean_exit_layer,
            },
        ) catch "on";
    }
};

fn osGetenv(name: [:0]const u8) ?[]const u8 {
    if (comptime builtin.link_libc) {
        return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
    }
    return null;
}

fn trimmed(raw: ?[]const u8) ?[]const u8 {
    const s = std.mem.trim(u8, raw orelse return null, " \t\r\n");
    return if (s.len == 0) null else s;
}

fn parseBool(raw: ?[]const u8, default: bool) error{InvalidEnvironment}!bool {
    const s = trimmed(raw) orelse return default;
    if (std.ascii.eqlIgnoreCase(s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.ascii.eqlIgnoreCase(s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return error.InvalidEnvironment;
}

fn parseProb(raw: ?[]const u8, default: f64) error{InvalidEnvironment}!f64 {
    const s = trimmed(raw) orelse return default;
    const v = std.fmt.parseFloat(f64, s) catch return error.InvalidEnvironment;
    if (!std.math.isFinite(v) or !(v > 0.0 and v <= 1.0)) return error.InvalidEnvironment;
    return v;
}

fn parseNonNeg(raw: ?[]const u8, default: f64) error{InvalidEnvironment}!f64 {
    const s = trimmed(raw) orelse return default;
    const v = std.fmt.parseFloat(f64, s) catch return error.InvalidEnvironment;
    if (!std.math.isFinite(v) or v < 0.0) return error.InvalidEnvironment;
    return v;
}

test "cert_early_exit: default-off preserves exact invariance for draft and target paths" {
    const t = std.testing;
    var c = CertEarlyExit{};
    try t.expect(!c.isEnabled());
    try t.expect(!c.shouldStopDraft(0, 0.01, 0.0, 0.01));
    try t.expect(!c.shouldStopDraft(3, 0.01, 0.0, 0.0001));
    try t.expect(!c.shouldStopDraft(2, std.math.nan(f64), std.math.nan(f64), std.math.nan(f64)));

    const conf = [_]f64{ 0.10, 0.05, 0.02, 0.01, 0.01 };
    const margins = [_]f64{ 0.01, 0.01, 0.01, 0.01, 0.01 };
    try t.expectEqual(@as(usize, 5), c.trimDraftDepth(5, &conf, &margins));
    try t.expect(!c.shouldExitTargetLayer(24, 16, 61, 0.999, 10.0, false));
    try t.expect(!c.evalLayerExit(24, 16, 61, 10.0, 10.0, false));
    try t.expectEqual(@as(u64, 0), c.telemetry.draft_early_exits);
    try t.expectEqual(@as(u64, 0), c.telemetry.draft_tokens_saved);
    try t.expectEqual(@as(u64, 0), c.telemetry.target_early_exits);
    try t.expectEqual(@as(f64, 0.0), c.telemetry.mean_exit_layer);
}

test "cert_early_exit: env parsing defaults, valid overrides, and invalid rejections" {
    const t = std.testing;
    const Env = struct {
        var pairs: []const [2][]const u8 = &.{};
        fn get(name: [:0]const u8) ?[]const u8 {
            for (pairs) |kv| if (std.mem.eql(u8, kv[0], name)) return kv[1];
            return null;
        }
    };

    Env.pairs = &.{};
    const def = try CertEarlyExit.parse(&Env.get);
    try t.expect(!def.isEnabled());
    try t.expectApproxEqAbs(default_draft_min_prob, def.cfg.draft_min_prob, 1e-12);
    try t.expectApproxEqAbs(default_target_min_prob, def.cfg.target_min_prob, 1e-12);
    try t.expectApproxEqAbs(default_target_min_margin, def.cfg.target_min_margin, 1e-12);

    Env.pairs = &.{
        .{ "TF_DSV41_CERT_EARLY_EXIT", "1" },
        .{ "TF_DSV41_CERT_DRAFT_MIN_PROB", "0.42" },
        .{ "TF_DSV41_CERT_TARGET_MIN_PROB", "0.97" },
        .{ "TF_DSV41_CERT_TARGET_MIN_MARGIN", "3.25" },
    };
    const on = try CertEarlyExit.parse(&Env.get);
    try t.expect(on.isEnabled());
    try t.expectApproxEqAbs(@as(f64, 0.42), on.cfg.draft_min_prob, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0.97), on.cfg.target_min_prob, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 3.25), on.cfg.target_min_margin, 1e-12);

    Env.pairs = &.{.{ "TF_DSV41_CERT_EARLY_EXIT", "maybe" }};
    try t.expectError(error.InvalidEnvironment, CertEarlyExit.parse(&Env.get));

    Env.pairs = &.{.{ "TF_DSV41_CERT_DRAFT_MIN_PROB", "0.0" }};
    try t.expectError(error.InvalidEnvironment, CertEarlyExit.parse(&Env.get));

    Env.pairs = &.{.{ "TF_DSV41_CERT_TARGET_MIN_PROB", "1.5" }};
    try t.expectError(error.InvalidEnvironment, CertEarlyExit.parse(&Env.get));

    Env.pairs = &.{.{ "TF_DSV41_CERT_TARGET_MIN_MARGIN", "-0.1" }};
    try t.expectError(error.InvalidEnvironment, CertEarlyExit.parse(&Env.get));
}

test "cert_early_exit: calibrated draft halting preserves 1-token floor and honors margins and survival" {
    const t = std.testing;
    var c = CertEarlyExit.init(.{ .enabled = true, .draft_min_prob = 0.35 });

    // 1. Minimum 1-token floor: step 0 never stops even at very low confidence, step 1 halts.
    try t.expect(!c.shouldStopDraft(0, 0.05, 0.0, 0.05));
    try t.expect(c.shouldStopDraft(1, 0.05, 0.0, 0.0025));
    const weak = [_]f64{ 0.10, 0.10, 0.10, 0.10, 0.10 };
    try t.expectEqual(@as(usize, 1), c.trimDraftDepth(5, &weak, &.{}));
    try t.expectEqual(@as(u64, 1), c.telemetry.draft_early_exits);
    try t.expectEqual(@as(u64, 4), c.telemetry.draft_tokens_saved);

    // 2. Cumulative survival probability halts mediocre chains: 0.65, 0.4225, 0.2746 < 0.35 -> keep 2.
    const mediocre = [_]f64{ 0.65, 0.65, 0.65, 0.65, 0.65 };
    try t.expectEqual(@as(usize, 2), c.trimDraftDepth(5, &mediocre, &.{}));
    try t.expectEqual(@as(u64, 2), c.telemetry.draft_early_exits);
    try t.expectEqual(@as(u64, 7), c.telemetry.draft_tokens_saved);

    // 3. Coupled-Gumbel margin modulates certainty when available (>= 0):
    // step_conf=0.45, cum_prob=0.45 -> passes greedy (-1.0) and strong margin (2.5), halts near-tie margin (0.05).
    try t.expect(!c.shouldStopDraft(1, 0.45, -1.0, 0.45));
    try t.expect(!c.shouldStopDraft(1, 0.45, 2.5, 0.45));
    try t.expect(c.shouldStopDraft(1, 0.45, 0.05, 0.45));

    // 4. High-certainty chain runs full depth with no spurious exit counter bump.
    const strong = [_]f64{ 0.96, 0.95, 0.94, 0.93, 0.92 };
    const exits_before = c.telemetry.draft_early_exits;
    const saved_before = c.telemetry.draft_tokens_saved;
    try t.expectEqual(@as(usize, 5), c.trimDraftDepth(5, &strong, &.{}));
    try t.expectEqual(exits_before, c.telemetry.draft_early_exits);
    try t.expectEqual(saved_before, c.telemetry.draft_tokens_saved);

    // 5. NaN step confidence halts extension fail-safely after step 0.
    try t.expect(c.shouldStopDraft(1, std.math.nan(f64), -1.0, 0.9));
}

test "cert_early_exit: target layer gate is fail-closed on NaN, min_layer, final_layer, grammar mask, and updates telemetry" {
    const t = std.testing;
    var c = CertEarlyExit.init(.{
        .enabled = true,
        .target_min_prob = 0.95,
        .target_min_margin = 2.5,
    });

    const num_layers: usize = 61;
    const min_exit: usize = 20;

    // Below min_exit_layer: refused.
    try t.expect(!c.shouldExitTargetLayer(19, min_exit, num_layers, 0.99, 5.0, false));
    // At final layer or beyond: refused.
    try t.expect(!c.shouldExitTargetLayer(60, min_exit, num_layers, 0.99, 5.0, false));
    try t.expect(!c.shouldExitTargetLayer(61, min_exit, num_layers, 0.99, 5.0, false));
    try t.expect(!c.shouldExitTargetLayer(0, 0, 0, 0.99, 5.0, false));
    // Grammar / mask constraint active: strictly refused even at extreme certainty.
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, 0.9999, 12.0, true));
    try t.expect(!c.evalLayerExit(30, min_exit, num_layers, 12.0, 12.0, true));
    // NaN / +/-Inf / out-of-range probabilities or margins: fail-closed.
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, std.math.nan(f64), 5.0, false));
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, 0.99, std.math.nan(f64), false));
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, std.math.inf(f64), 5.0, false));
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, 0.99, std.math.inf(f64), false));
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, 1.01, 5.0, false));
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, -0.01, 5.0, false));
    try t.expect(!c.evalLayerExit(30, min_exit, num_layers, std.math.nan(f64), 5.0, false));
    try t.expect(!c.evalLayerExit(30, min_exit, num_layers, std.math.inf(f64), 5.0, false));
    // Below threshold: refused.
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, 0.949, 5.0, false));
    try t.expect(!c.shouldExitTargetLayer(30, min_exit, num_layers, 0.99, 2.49, false));
    try t.expectEqual(@as(u64, 0), c.telemetry.target_early_exits);

    // Valid target exits at layer 24 and layer 36 -> mean_exit_layer = 30.0.
    // sigmoid(4.0) ~= 0.9820 > 0.95.
    try t.expect(c.evalLayerExit(24, min_exit, num_layers, 4.0, 3.0, false));
    try t.expect(c.evalLayerExit(36, min_exit, num_layers, 5.0, 4.0, false));
    try t.expectEqual(@as(u64, 2), c.telemetry.target_early_exits);
    try t.expectApproxEqAbs(@as(f64, 30.0), c.telemetry.mean_exit_layer, 1e-12);
}
