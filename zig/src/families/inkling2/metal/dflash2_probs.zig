//! Per-slot candidate-selector probabilities and keyed β-correlated Gumbel walk for Inkling 2 Mini DFlash 2.
const std = @import("std");
const w = @import("dflash2_weights.zig");
const df2_tree = @import("../dflash2_tree.zig");

pub const SoftcapMode = w.SoftcapMode;
pub const GumbelCtx = df2_tree.GumbelCtx;

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn bf16Round(x: f32) f32 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7f800000) == 0x7f800000) return x;
    return @bitCast((u +% (0x7fff + ((u >> 16) & 1))) & 0xffff0000);
}

fn applySoftcap(raw: f64, softcap: f32) f64 {
    return if (softcap > 0) @as(f64, softcap) * std.math.tanh(raw / @as(f64, softcap)) else raw;
}

/// Computes per-slot softmax probabilities over the top-k walk candidates using the exact softcap walk score.
pub fn computeSlotProbs(
    tval: []const f32,
    tid: []const u32,
    hid: []const u16,
    pred_cb: [*]align(1) const u16,
    succ_cb: [*]align(1) const u16,
    seq: []const u32,
    depth: usize,
    rank: usize,
    top: usize,
    vocab: usize,
    softcap: f32,
    out: []f32,
) void {
    computeSlotProbsMode(tval, tid, hid, pred_cb, succ_cb, seq, depth, rank, top, vocab, softcap, .after_correction, out);
}

pub fn computeSlotProbsMode(
    tval: []const f32,
    tid: []const u32,
    hid: []const u16,
    pred_cb: [*]align(1) const u16,
    succ_cb: [*]align(1) const u16,
    seq: []const u32,
    depth: usize,
    rank: usize,
    top: usize,
    vocab: usize,
    softcap: f32,
    mode: SoftcapMode,
    out: []f32,
) void {
    var ah: [w.rank]f32 = undefined;
    var scores: [w.top_k]f64 = undefined;
    for (0..depth) |e| {
        const prev = seq[e];
        const chosen = seq[1 + e];
        if (prev >= vocab or chosen >= vocab) {
            out[e] = 0;
            continue;
        }
        const a_row = pred_cb[@as(usize, prev) * rank ..][0..rank];
        const h_row = hid[e * rank ..][0..rank];
        for (0..rank) |t| ah[t] = bf16Round(bf16ToF32(a_row[t]) * bf16ToF32(h_row[t]));
        var max_s: f64 = -std.math.inf(f64);
        var chosen_s: f64 = -std.math.inf(f64);
        for (0..top) |c| {
            const cand = tid[e * top + c];
            if (cand >= vocab) {
                scores[c] = -std.math.inf(f64);
                continue;
            }
            const b_row = succ_cb[@as(usize, cand) * rank ..][0..rank];
            var corr: f32 = 0;
            for (0..rank) |t| corr += ah[t] * bf16ToF32(b_row[t]);
            const base: f64 = tval[e * top + c];
            const sf: f64 = switch (mode) {
                .after_correction => applySoftcap(base + @as(f64, corr), softcap),
                .before_correction => applySoftcap(base, softcap) + @as(f64, corr),
                .none => base + @as(f64, corr),
            };
            if (!std.math.isFinite(sf)) {
                scores[c] = -std.math.inf(f64);
                continue;
            }
            scores[c] = sf;
            if (sf > max_s) max_s = sf;
            if (cand == chosen and sf > chosen_s) chosen_s = sf;
        }
        if (!std.math.isFinite(max_s) or !std.math.isFinite(chosen_s)) {
            out[e] = 0;
            continue;
        }
        var sum_exp: f64 = 0;
        for (scores[0..top]) |sf| if (std.math.isFinite(sf)) {
            sum_exp += @exp(sf - max_s);
        };
        out[e] = if (sum_exp > 0) @floatCast(@min(1.0, @max(0.0, @exp(chosen_s - max_s) / sum_exp))) else 0;
    }
}

/// Keyed β-correlated Gumbel walk over the DFlash2 top-16 candidate selector (T > 0).
/// Uses the exact same SplitMix64 keyed Gumbel race as the target verifier (`dflash2_tree.keyBase` + `gumbelNoise`)
/// so drafted tokens align with target sampled draws while preserving lossless verification.
pub fn walkCoupledGumbel(
    tval: []const f32,
    tid: []const u32,
    hid: []const u16,
    pred_cb: [*]align(1) const u16,
    succ_cb: [*]align(1) const u16,
    pending: u32,
    depth: usize,
    rank: usize,
    top: usize,
    vocab: usize,
    softcap: f32,
    mode: SoftcapMode,
    gctx: GumbelCtx,
    out_tokens: []u32,
    out_probs: []f32,
) bool {
    const Entry = struct { tok: u32, sc: f64, z: f64 };
    var ah: [w.rank]f32 = undefined;
    var entries: [w.top_k]Entry = undefined;
    const t_scale = 1.0 / @max(gctx.inv_t, 1e-6);

    var prev = pending;
    for (0..depth) |e| {
        if (prev >= vocab) return false;
        const a_row = pred_cb[@as(usize, prev) * rank ..][0..rank];
        const h_row = hid[e * rank ..][0..rank];
        for (0..rank) |t| ah[t] = bf16Round(bf16ToF32(a_row[t]) * bf16ToF32(h_row[t]));

        var n: usize = 0;
        for (0..top) |c| {
            const cand = tid[e * top + c];
            if (cand >= vocab) continue;
            var dup = false;
            for (entries[0..n]) |ex| if (ex.tok == cand) {
                dup = true;
                break;
            };
            if (dup) continue;
            const b_row = succ_cb[@as(usize, cand) * rank ..][0..rank];
            var corr: f32 = 0;
            for (0..rank) |t| corr += ah[t] * bf16ToF32(b_row[t]);
            const base: f64 = tval[e * top + c];
            const sc: f64 = switch (mode) {
                .after_correction => applySoftcap(base + @as(f64, corr), softcap),
                .before_correction => applySoftcap(base, softcap) + @as(f64, corr),
                .none => base + @as(f64, corr),
            };
            const z = sc * gctx.inv_t;
            if (!std.math.isFinite(sc) or !std.math.isFinite(z)) continue;
            entries[n] = .{ .tok = cand, .sc = sc, .z = z };
            n += 1;
        }
        if (n == 0) return false;

        // Sort descending by z (deterministic tie-break: smaller token ID).
        for (1..n) |i| {
            const cur = entries[i];
            var j = i;
            while (j > 0) : (j -= 1) {
                const p = entries[j - 1];
                const better = cur.z > p.z or (cur.z == p.z and cur.tok < p.tok);
                if (!better) break;
                entries[j] = p;
            }
            entries[j] = cur;
        }

        var keep: usize = n;
        if (gctx.top_k > 0 and gctx.top_k < keep) keep = gctx.top_k;
        const eff_top_p = if (gctx.top_p > 0.0 and gctx.top_p < 1.0) @min(1.0, gctx.top_p + df2_tree.coupled_top_p_slack) else gctx.top_p;
        if (eff_top_p > 0.0 and eff_top_p < 1.0) {
            var probs_w: [w.top_k]f64 = undefined;
            var total: f64 = 0.0;
            for (0..keep) |j| {
                probs_w[j] = @exp(entries[j].z - entries[0].z);
                total += probs_w[j];
            }
            if (total > 0.0 and std.math.isFinite(total)) {
                var cum: f64 = 0.0;
                var below: usize = 0;
                for (0..keep) |j| {
                    cum += probs_w[j] / total;
                    if (cum < eff_top_p) below += 1;
                }
                keep = @min(keep, below + 1);
            }
        }
        if (std.math.isFinite(gctx.min_log)) {
            const fl = entries[0].z + gctx.min_log;
            var m: usize = 0;
            for (0..keep) |j| {
                if (entries[j].z >= fl) m += 1 else break;
            }
            keep = @max(1, m);
        }

        const kb = df2_tree.keyBase(gctx.seed, gctx.pos0 + @as(u32, @intCast(e)));
        var scores: [w.top_k]f64 = undefined;
        var best_idx: usize = 0;
        var best_s: f64 = -std.math.inf(f64);
        for (0..keep) |j| {
            const g = df2_tree.gumbelNoise(kb, entries[j].tok);
            const s = entries[j].sc + gctx.alpha * t_scale * g;
            scores[j] = s;
            if (s > best_s or (s == best_s and entries[j].tok < entries[best_idx].tok)) {
                best_s = s;
                best_idx = j;
            }
        }
        if (!std.math.isFinite(best_s)) return false;

        var mass: f64 = 0.0;
        for (0..keep) |j| {
            if (std.math.isFinite(scores[j])) mass += @exp(scores[j] - best_s);
        }
        out_tokens[e] = entries[best_idx].tok;
        out_probs[e] = if (mass > 0.0 and std.math.isFinite(mass)) @floatCast(@min(0.995, 1.0 / mass)) else 0.0;
        prev = entries[best_idx].tok;
    }
    return true;
}

test "DFlash2 computeSlotProbs matches walk softcap softmax and guards invalid tokens" {
    const f32ToBf16 = struct {
        fn call(x: f32) u16 {
            return @truncate(@as(u32, @bitCast(bf16Round(x))) >> 16);
        }
    }.call;
    const rank = 4;
    const top = 3;
    const vocab = 4;
    var pred: [vocab * rank]u16 = @splat(0);
    var succ: [vocab * rank]u16 = @splat(0);
    var hid: [2 * rank]u16 = @splat(0);
    for (0..rank) |t| {
        pred[1 * rank + t] = f32ToBf16(1.0);
        hid[0 * rank + t] = f32ToBf16(0.5);
        succ[2 * rank + t] = f32ToBf16(1.0);
        succ[3 * rank + t] = f32ToBf16(0.0);
    }
    const tval = [_]f32{ 1.0, 1.0, std.math.nan(f32), 0.5, 0.5, 0.5 };
    const tid = [_]u32{ 2, 3, 0, 1, 99, 2 };
    const seq = [_]u32{ 1, 2, 1 };
    var out = [_]f32{ -1, -1 };
    computeSlotProbs(&tval, &tid, &hid, &pred, &succ, &seq, 2, rank, top, vocab, 30.0, &out);
    const s2 = 30.0 * std.math.tanh(@as(f64, 3.0 / 30.0));
    const s3 = 30.0 * std.math.tanh(@as(f64, 1.0 / 30.0));
    const expect0: f32 = @floatCast(1.0 / (1.0 + @exp(s3 - s2)));
    try std.testing.expectApproxEqAbs(expect0, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[1], 1e-6);
    const bad_seq = [_]u32{ 99, 2 };
    var bad_out = [_]f32{-1};
    computeSlotProbs(&tval, &tid, &hid, &pred, &succ, &bad_seq, 1, rank, top, vocab, 30.0, &bad_out);
    try std.testing.expectEqual(@as(f32, 0), bad_out[0]);
}
