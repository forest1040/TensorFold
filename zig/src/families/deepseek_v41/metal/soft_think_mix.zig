//! Soft Thinking's mixture of a row: its best ordinary tokens, their weights, and the float64 reference mixer.
const std = @import("std");
const host = @import("dsv41");
const weights = @import("weights.zig");
const knobs = @import("soft_think_knobs.zig");

const Config = host.config.Config;
const Knobs = knobs.Knobs;
const max_k = knobs.max_k;

/// The release vocabulary's ordinary tokens: 0..2 are BOS, EOS and pad, 128000..129279 the added and control tokens.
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

/// The float64 reference mixer: whether the row mixes, and then its vector into `out_bf16`.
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
