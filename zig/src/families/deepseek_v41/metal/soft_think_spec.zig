//! Speculative Soft Thinking (Draft-Soft Batch Verify): candidate-to-RowSpec builder, relaxed vector agreement
//! (`soft_cos` / `full_cos` / `tv`), Phase S0 diagnostic quantile probe, and unit/GPU equivalence tests S1-S5.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const soft = @import("soft_think.zig");
const weights = @import("weights.zig");

const Config = host.config.Config;
const Knobs = soft.Knobs;
const RowSpec = soft.RowSpec;

pub const SpecMetric = enum(u8) {
    /// Cosine similarity between pre-anchor soft mixtures `z_soft` and `z_hat_soft` (avoids `(1-alpha)E[a]` inflation).
    soft_cos = 0,
    /// Cosine similarity between full post-interpolation embeddings `z` and `z_hat`.
    full_cos = 1,
    /// Sparse Total Variation distance `0.5 * sum_u |p(u) - p_hat(u)|` over Top-K ordinary mixtures.
    tv = 2,
    /// The same mixture to the bit (`SOFT_LEVELS` steps): a drafted reply is the undrafted one, whatever was drafted.
    exact = 3,

    pub fn parse(s: []const u8) ?SpecMetric {
        if (std.ascii.eqlIgnoreCase(s, "soft_cos") or std.ascii.eqlIgnoreCase(s, "soft")) return .soft_cos;
        if (std.ascii.eqlIgnoreCase(s, "full_cos") or std.ascii.eqlIgnoreCase(s, "full")) return .full_cos;
        if (std.ascii.eqlIgnoreCase(s, "tv")) return .tv;
        if (std.ascii.eqlIgnoreCase(s, "exact")) return .exact;
        return null;
    }
};

pub const Agreement = struct {
    soft_cos: f32 = 1.0,
    full_cos: f32 = 1.0,
    tv: f32 = 0.0,
    topk_overlap: u32 = 0,
};

pub fn passesSpecGate(metric: SpecMetric, tau: f32, ag: Agreement) bool {
    return switch (metric) {
        .soft_cos => ag.soft_cos >= tau,
        .full_cos => ag.full_cos >= tau,
        .tv => ag.tv <= tau,
        .exact => false, // `judge` compares the mixtures themselves
    };
}

/// `sp` in steps of 1/`levels`, ordered by weight and id: near mixtures mostly agree; its own token alone is discrete.
pub fn stepped(sp: RowSpec, levels: u32) RowSpec {
    if (sp.mode != 1) return sp;
    var out = sp;
    out.k = 0;
    out.ids = @splat(0);
    out.weights = @splat(0.0);
    var steps: [soft.max_k]u32 = undefined;
    var total: u32 = 0;
    for (sp.ids[0..sp.k], sp.weights[0..sp.k]) |id, w| {
        const n: u32 = @intFromFloat(@round(w * @as(f32, @floatFromInt(levels))));
        if (n == 0) continue;
        var at: usize = out.k;
        while (at > 0 and (steps[at - 1] < n or (steps[at - 1] == n and out.ids[at - 1] > id))) : (at -= 1) {
            steps[at] = steps[at - 1];
            out.ids[at] = out.ids[at - 1];
        }
        steps[at] = n;
        out.ids[at] = id;
        out.k += 1;
        total += n;
    }
    if (total == 0) { // too even for any step: the best token alone
        out.k = 1;
        out.ids[0] = sp.ids[0];
        steps[0] = 1;
        total = 1;
    }
    if (out.k == 1 and out.ids[0] == sp.rep_id) return .{ .rep_id = sp.rep_id };
    for (out.weights[0..out.k], steps[0..out.k]) |*w, n| w.* = @as(f32, @floatFromInt(n)) / @as(f32, @floatFromInt(total));
    return out;
}

fn same(a: *const RowSpec, b: *const RowSpec) bool {
    if (a.mode != b.mode or a.rep_id != b.rep_id or a.mode > 1) return false;
    return a.mode == 0 or (a.k == b.k and a.alpha == b.alpha and a.rms_mode == b.rms_mode and a.target_rms == b.target_rms and
        std.mem.eql(u32, a.ids[0..a.k], b.ids[0..b.k]) and std.mem.eql(f32, a.weights[0..a.k], b.weights[0..b.k]));
}

pub const Verdict = struct { pass: bool, ag: ?Agreement = null };

/// Whether a row that ran on the draft's mixture stands for one on the target's.
pub fn judge(cfg: Knobs, want: *const RowSpec, ran: *const RowSpec, embed_opt: ?[]const u16, dim: usize) Verdict {
    if (cfg.spec_metric == .exact) return .{ .pass = same(want, ran) };
    const ag = agreement(want, ran, embed_opt, dim) orelse return .{ .pass = false };
    if ((cfg.hasAdaptiveAlpha() or (want.mode == 1 and want.alpha < cfg.alpha) or (ran.mode == 1 and ran.alpha < cfg.alpha)) and cfg.spec_metric == .soft_cos and cfg.alpha > 1e-6) {
        const aw: f32 = if (want.mode == 1) want.alpha else 0.0;
        const ar: f32 = if (ran.mode == 1) ran.alpha else 0.0;
        const a_max = @max(aw, ar);
        const scale = std.math.clamp(a_max / cfg.alpha, 0.0, 1.0);
        const gap = std.math.clamp(@abs(aw - ar) / cfg.alpha, 0.0, 1.0);
        const eff_cos = 1.0 - scale * (1.0 - ag.soft_cos) - 0.25 * gap;
        return .{ .pass = eff_cos >= cfg.spec_tau, .ag = ag };
    }
    return .{ .pass = passesSpecGate(cfg.spec_metric, cfg.spec_tau, ag), .ag = ag };
}

/// Build a DSpark draft `RowSpec` from Top-M Markov-adjusted candidates `(cand_ids, cand_z)` plus optional exact
/// `rep_id` logit (when `rep_id` was chosen outside the base pre-Markov Top-M shortlist).
pub fn buildDraftRowSpec(
    cfg: Knobs,
    c: *const Config,
    mean_rms: f32,
    cand_ids: []const i32,
    cand_z: []const f32,
    rep_id: u32,
    extra_rep_logit: ?f32,
) RowSpec {
    return buildDraftRowSpecAt(cfg, c, mean_rms, cand_ids, cand_z, rep_id, extra_rep_logit, 0, 0.0);
}

pub fn buildDraftRowSpecAt(
    cfg: Knobs,
    c: *const Config,
    mean_rms: f32,
    cand_ids: []const i32,
    cand_z: []const f32,
    rep_id: u32,
    extra_rep_logit: ?f32,
    steps: u32,
    req_temp: f32,
) RowSpec {
    if (!cfg.enabled or !soft.isOrdinaryToken(c, rep_id)) {
        return .{ .mode = 0, .rep_id = rep_id };
    }
    const k: usize = @min(@max(@as(usize, cfg.k), 1), soft.max_k);
    const scan_k: usize = @min(@max(k, 2), soft.max_k);
    var top_vals: [soft.max_k]f32 = @splat(-std.math.inf(f32));
    var top_ids: [soft.max_k]u32 = @splat(0);
    var count: usize = 0;

    const insert = struct {
        fn add(
            c_cfg: *const Config,
            id: u32,
            val: f32,
            sk: usize,
            vals: *[soft.max_k]f32,
            ids: *[soft.max_k]u32,
            cnt: *usize,
        ) void {
            if (!soft.isOrdinaryToken(c_cfg, id) or !std.math.isFinite(val)) return;
            for (0..cnt.*) |e| {
                if (ids[e] == id) return;
            }
            if (cnt.* >= sk) {
                const last_v = vals[sk - 1];
                const last_id = ids[sk - 1];
                if (val < last_v or (val == last_v and id >= last_id)) return;
            }
            const limit = @min(cnt.*, sk - 1);
            var pos: usize = if (cnt.* < sk) cnt.* else sk - 1;
            while (pos > 0 and (val > vals[pos - 1] or (val == vals[pos - 1] and id < ids[pos - 1]))) : (pos -= 1) {
                if (pos <= limit) {
                    vals[pos] = vals[pos - 1];
                    ids[pos] = ids[pos - 1];
                }
            }
            vals[pos] = val;
            ids[pos] = id;
            if (cnt.* < sk) cnt.* += 1;
        }
    }.add;

    const n = @min(cand_ids.len, cand_z.len);
    var saw_rep = false;
    for (0..n) |i| {
        const raw_id = cand_ids[i];
        if (raw_id < 0) continue;
        const id: u32 = @intCast(raw_id);
        if (id == rep_id) saw_rep = true;
        insert(c, id, cand_z[i], scan_k, &top_vals, &top_ids, &count);
    }
    if (!saw_rep) {
        if (extra_rep_logit) |rv| {
            insert(c, rep_id, rv, scan_k, &top_vals, &top_ids, &count);
        }
    }

    const actual_k: usize = @min(k, count);
    if (actual_k == 0) return .{ .mode = 0, .rep_id = rep_id };

    var tk: soft.TopKResult = .{ .k = @intCast(actual_k) };
    for (0..actual_k) |j| {
        tk.ids[j] = top_ids[j];
        tk.logits[j] = top_vals[j];
    }
    tk.margin = if (count >= 2) (top_vals[0] - top_vals[1]) else std.math.inf(f32);

    const inv_t: f64 = 1.0 / @max(@as(f64, cfg.temp), 1e-6);
    const max_l: f64 = @floatCast(top_vals[0]);
    var sum_exp: f64 = 0.0;
    for (0..actual_k) |j| {
        const e = @exp((@as(f64, top_vals[j]) - max_l) * inv_t);
        tk.probs_f64[j] = e;
        sum_exp += e;
    }
    var ent: f64 = 0.0;
    if (sum_exp > 0.0) {
        for (0..actual_k) |j| {
            const p = tk.probs_f64[j] / sum_exp;
            tk.probs_f64[j] = p;
            tk.probs[j] = @floatCast(p);
            if (p > 1e-30) ent -= p * @log(p);
        }
    }
    tk.entropy = @floatCast(ent);
    if (!soft.passesUncertaintyGate(cfg, &tk)) {
        return .{ .mode = 0, .rep_id = rep_id };
    }
    const eff_alpha = cfg.rowAlpha(tk.margin, steps, req_temp) orelse return .{ .mode = 0, .rep_id = rep_id };

    var sp: RowSpec = .{
        .mode = 1,
        .rep_id = rep_id,
        .k = tk.k,
        .rms_mode = @backingInt(cfg.rms_mode),
        .alpha = eff_alpha,
        .target_rms = mean_rms,
    };
    @memcpy(sp.ids[0..tk.k], tk.ids[0..tk.k]);
    @memcpy(sp.weights[0..tk.k], tk.probs[0..tk.k]);
    return if (cfg.levels) |steps_per_one| stepped(sp, steps_per_one) else sp;
}

/// `sp` as a mixture: a discrete row is its own token at full weight. Null for a CPU row, whose weights are not kept.
fn asMixture(sp: *const RowSpec) ?RowSpec {
    if (sp.mode == 1) return sp.*;
    if (sp.mode != 0) return null;
    var out: RowSpec = .{ .mode = 1, .rep_id = sp.rep_id, .k = 1 };
    out.ids[0] = sp.rep_id;
    out.weights[0] = 1.0;
    return out;
}

/// How near the mixture a row ran with is to the target's, either of them discrete; null when it cannot be told.
pub fn agreement(want: *const RowSpec, ran: *const RowSpec, embed_opt: ?[]const u16, dim: usize) ?Agreement {
    const w = asMixture(want) orelse return null;
    const r = asMixture(ran) orelse return null;
    return computeAgreement(&w, &r, embed_opt, dim);
}

/// Compute `soft_cos`, `full_cos`, sparse `tv`, and Top-K overlap between Target's `RowSpec` and DSpark's `RowSpec`.
pub fn computeAgreement(
    target_sp: *const RowSpec,
    draft_sp: *const RowSpec,
    embed_opt: ?[]const u16,
    dim: usize,
) Agreement {
    const kt: usize = @min(@as(usize, target_sp.k), soft.max_k);
    const kd: usize = @min(@as(usize, draft_sp.k), soft.max_k);

    // Bit-exact discrete fast path (Test S1: alpha == 0.0, RMS != post)
    if (target_sp.alpha == 0.0 and draft_sp.alpha == 0.0 and target_sp.rms_mode != 2 and draft_sp.rms_mode != 2) {
        if (target_sp.rep_id == draft_sp.rep_id) {
            return .{ .soft_cos = 1.0, .full_cos = 1.0, .tv = 0.0, .topk_overlap = @intCast(kt) };
        }
    }

    // 1. Sparse Top-K Total Variation distance & ID overlap
    var l1: f64 = 0.0;
    var overlap: u32 = 0;
    for (0..kt) |i| {
        const tid = target_sp.ids[i];
        const tw: f64 = target_sp.weights[i];
        var dw: f64 = 0.0;
        for (0..kd) |j| {
            if (draft_sp.ids[j] == tid) {
                dw = draft_sp.weights[j];
                overlap += 1;
                break;
            }
        }
        l1 += @abs(tw - dw);
    }
    for (0..kd) |j| {
        const did = draft_sp.ids[j];
        var seen = false;
        for (0..kt) |i| {
            if (target_sp.ids[i] == did) {
                seen = true;
                break;
            }
        }
        if (!seen) l1 += @as(f64, draft_sp.weights[j]);
    }
    const tv: f32 = @floatCast(std.math.clamp(0.5 * l1, 0.0, 1.0));

    const embed = embed_opt orelse {
        const sc: f32 = std.math.clamp(1.0 - tv, -1.0, 1.0);
        const fc: f32 = std.math.clamp(1.0 - target_sp.alpha * tv, -1.0, 1.0);
        return .{ .soft_cos = sc, .full_cos = fc, .tv = tv, .topk_overlap = overlap };
    };
    if (dim == 0 or dim > 8192 or kt == 0 or kd == 0) {
        return .{ .soft_cos = 1.0 - tv, .full_cos = 1.0 - tv, .tv = tv, .topk_overlap = overlap };
    }
    const vocab = embed.len / dim;

    // 2. Reconstruct L1-resident pure soft vectors u_soft and v_soft in f32, accumulate cosine in f64
    var u_buf: [8192]f32 = undefined;
    var v_buf: [8192]f32 = undefined;
    const u = u_buf[0..dim];
    const v = v_buf[0..dim];
    @memset(u, 0.0);
    @memset(v, 0.0);

    for (0..kt) |j| {
        const tid: usize = target_sp.ids[j];
        if (tid >= vocab) continue;
        const w = target_sp.weights[j];
        const row = embed[tid * dim ..][0..dim];
        for (0..dim) |d| u[d] = @mulAdd(f32, w, soft.bf16ToF32(row[d]), u[d]);
    }
    for (0..kd) |j| {
        const did: usize = draft_sp.ids[j];
        if (did >= vocab) continue;
        const w = draft_sp.weights[j];
        const row = embed[did * dim ..][0..dim];
        for (0..dim) |d| v[d] = @mulAdd(f32, w, soft.bf16ToF32(row[d]), v[d]);
    }

    var uu_soft: f64 = 0.0;
    var vv_soft: f64 = 0.0;
    var uv_soft: f64 = 0.0;
    for (0..dim) |d| {
        const ud: f64 = u[d];
        const vd: f64 = v[d];
        uu_soft += ud * ud;
        vv_soft += vd * vd;
        uv_soft += ud * vd;
    }
    const soft_cos: f32 = if (uu_soft > 1e-30 and vv_soft > 1e-30)
        @floatCast(std.math.clamp(uv_soft / @sqrt(uu_soft * vv_soft), -1.0, 1.0))
    else
        0.0;

    // 3. Apply Marlin RMS=pre and anchor interpolation `(1 - alpha) E[rep_id] + alpha z_soft` for `full_cos`
    const applyFull = struct {
        fn run(vec: []f32, ss_init: f64, sp: *const RowSpec, emb: []const u16, d_len: usize, v_cap: usize) void {
            if (sp.rms_mode == 1 and sp.target_rms > 0.0) {
                const rms = @sqrt(ss_init / @as(f64, @floatFromInt(d_len)));
                if (rms > 1e-20) {
                    const sc: f32 = @floatCast(@as(f64, sp.target_rms) / rms);
                    for (vec) |*x| x.* *= sc;
                }
            }
            const rep: usize = sp.rep_id;
            const rep_ok = rep < v_cap;
            const a = sp.alpha;
            const oma = 1.0 - a;
            if (a == 0.0) {
                for (0..d_len) |i| vec[i] = if (rep_ok) soft.bf16ToF32(emb[rep * d_len + i]) else 0.0;
            } else if (a < 1.0) {
                for (0..d_len) |i| {
                    const ea = if (rep_ok) soft.bf16ToF32(emb[rep * d_len + i]) else 0.0;
                    vec[i] = @mulAdd(f32, a, vec[i], oma * ea);
                }
            }
            if (sp.rms_mode == 2 and sp.target_rms > 0.0) {
                var ss2: f64 = 0.0;
                for (vec) |x| ss2 += @as(f64, x) * @as(f64, x);
                const rms2 = @sqrt(ss2 / @as(f64, @floatFromInt(d_len)));
                if (rms2 > 1e-20) {
                    const sc2: f32 = @floatCast(@as(f64, sp.target_rms) / rms2);
                    for (vec) |*x| x.* *= sc2;
                }
            }
        }
    }.run;

    applyFull(u, uu_soft, target_sp, embed, dim, vocab);
    applyFull(v, vv_soft, draft_sp, embed, dim, vocab);

    var uu_full: f64 = 0.0;
    var vv_full: f64 = 0.0;
    var uv_full: f64 = 0.0;
    for (0..dim) |d| {
        const ud: f64 = u[d];
        const vd: f64 = v[d];
        uu_full += ud * ud;
        vv_full += vd * vd;
        uv_full += ud * vd;
    }
    const full_cos: f32 = if (uu_full > 1e-30 and vv_full > 1e-30)
        @floatCast(std.math.clamp(uv_full / @sqrt(uu_full * vv_full), -1.0, 1.0))
    else
        0.0;

    return .{
        .soft_cos = soft_cos,
        .full_cos = full_cos,
        .tv = tv,
        .topk_overlap = overlap,
    };
}

/// Per-request Phase S0 / S2 diagnostic probe collector (`TF_DSV41_SOFT_SPEC_PROBE=1`).
pub const ProbeStats = struct {
    pub const sample_cap: usize = 2048;
    pub const depth_cap: usize = 8;

    windows: u64 = 0,
    drafted: u64 = 0,
    tok_matched: u64 = 0,
    vec_accepted: u64 = 0,
    vec_rejected: u64 = 0,
    overlap_sum: u64 = 0,
    depth_drafted: [depth_cap]u64 = @splat(0),
    depth_tok_matched: [depth_cap]u64 = @splat(0),
    depth_vec_accepted: [depth_cap]u64 = @splat(0),
    n_samples: usize = 0,
    write_idx: usize = 0,
    soft_cos_ring: [sample_cap]f32 = @splat(0.0),
    full_cos_ring: [sample_cap]f32 = @splat(0.0),
    tv_ring: [sample_cap]f32 = @splat(0.0),

    pub fn recordRow(
        p: *ProbeStats,
        depth: usize,
        tok_match: bool,
        vec_accept: bool,
        ag: ?Agreement,
    ) void {
        p.drafted += 1;
        if (depth < depth_cap) p.depth_drafted[depth] += 1;
        if (!tok_match) return;
        p.tok_matched += 1;
        if (depth < depth_cap) p.depth_tok_matched[depth] += 1;
        if (vec_accept) {
            p.vec_accepted += 1;
            if (depth < depth_cap) p.depth_vec_accepted[depth] += 1;
        } else {
            p.vec_rejected += 1;
        }
        if (ag) |a| {
            p.overlap_sum += a.topk_overlap;
            p.soft_cos_ring[p.write_idx] = a.soft_cos;
            p.full_cos_ring[p.write_idx] = a.full_cos;
            p.tv_ring[p.write_idx] = a.tv;
            p.write_idx = (p.write_idx + 1) % sample_cap;
            if (p.n_samples < sample_cap) p.n_samples += 1;
        }
    }

    fn quantile(vals: []const f32, q: f32) f32 {
        if (vals.len == 0) return 0.0;
        var tmp: [sample_cap]f32 = undefined;
        @memcpy(tmp[0..vals.len], vals);
        std.mem.sort(f32, tmp[0..vals.len], {}, std.sort.asc(f32));
        const pos = std.math.clamp(q, 0.0, 1.0) * @as(f32, @floatFromInt(vals.len - 1));
        const lo: usize = @intFromFloat(@floor(pos));
        const hi: usize = @min(lo + 1, vals.len - 1);
        const frac = pos - @as(f32, @floatFromInt(lo));
        return tmp[lo] * (1.0 - frac) + tmp[hi] * frac;
    }

    pub fn emitStderr(p: *const ProbeStats, slot: u32, cfg: Knobs) void {
        if (p.drafted == 0) return;
        const sc = p.soft_cos_ring[0..p.n_samples];
        const fc = p.full_cos_ring[0..p.n_samples];
        const tv = p.tv_ring[0..p.n_samples];
        const mean_ov: f64 = if (p.tok_matched > 0)
            @as(f64, @floatFromInt(p.overlap_sum)) / @as(f64, @floatFromInt(p.tok_matched))
        else
            0.0;
        std.debug.print(
            "[spec_soft_probe] {{\"slot\":{d},\"metric\":\"{s}\",\"tau\":{d:.4},\"anchor\":{},\"early\":{},\"windows\":{d},\"drafted\":{d},\"tok_matched\":{d},\"vec_accepted\":{d},\"vec_rejected\":{d},\"mean_topk_overlap\":{d:.3},\"soft_cos_p10\":{d:.4},\"soft_cos_p25\":{d:.4},\"soft_cos_p50\":{d:.4},\"soft_cos_p75\":{d:.4},\"full_cos_p10\":{d:.4},\"full_cos_p50\":{d:.4},\"tv_p50\":{d:.4},\"tv_p90\":{d:.4},\"d0\":[{d},{d},{d}],\"d1\":[{d},{d},{d}],\"d2\":[{d},{d},{d}],\"d3\":[{d},{d},{d}]}}\n",
            .{
                slot,
                @tagName(cfg.spec_metric),
                cfg.spec_tau,
                cfg.spec_anchor,
                cfg.spec_early,
                p.windows,
                p.drafted,
                p.tok_matched,
                p.vec_accepted,
                p.vec_rejected,
                mean_ov,
                quantile(sc, 0.10),
                quantile(sc, 0.25),
                quantile(sc, 0.50),
                quantile(sc, 0.75),
                quantile(fc, 0.10),
                quantile(fc, 0.50),
                quantile(tv, 0.50),
                quantile(tv, 0.90),
                p.depth_drafted[0],
                p.depth_tok_matched[0],
                p.depth_vec_accepted[0],
                p.depth_drafted[1],
                p.depth_tok_matched[1],
                p.depth_vec_accepted[1],
                p.depth_drafted[2],
                p.depth_tok_matched[2],
                p.depth_vec_accepted[2],
                p.depth_drafted[3],
                p.depth_tok_matched[3],
                p.depth_vec_accepted[3],
            },
        );
    }
};

// =====================================================================================================================
// Phase S1 Unit & Metal GPU Equivalence Tests (Tests S1 - S5)
// =====================================================================================================================

test "speculative soft Test S3: buildDraftRowSpec matches selectTopKOrdinary and computeAgreement separates soft_cos vs full_cos" {
    const sc: Config = .{
        .vocab = 16,
        .hidden = 16,
        .bos = 0,
        .eos = 1,
        .engram_pad = 2,
        .dspark_noise_token = 12,
        .user = 13,
        .assistant = 14,
        .think_open = 15,
        .think_close = 11,
    };
    // Build 16 orthogonal 16-dim unit-RMS basis rows: token `id` has value 4.0 at dimension `id` (RMS = sqrt(16/16) = 1.0)
    var embed: [16 * 16]u16 = @splat(0);
    for (0..16) |id| {
        embed[id * 16 + id] = weights.bf16Round(4.0);
    }

    var full_logits: [16]f32 = @splat(-5.0);
    full_logits[3] = 8.0;
    full_logits[4] = 7.0;
    full_logits[5] = 6.5;
    full_logits[6] = 6.0;
    full_logits[11] = 20.0; // special think_close must be excluded from ordinary Top-K

    const cfg: Knobs = .{ .enabled = true, .k = 4, .alpha = 0.5, .temp = 1.0, .rms_mode = .pre, .mode = .speculative };
    const tk = soft.selectTopKOrdinary(&full_logits, &sc, cfg.k, cfg.temp);

    const cand_ids = [_]i32{ 11, 3, 4, 5, 6, 7 };
    const cand_z = [_]f32{ 20.0, 8.0, 7.0, 6.5, 6.0, -5.0 };
    const draft_sp = buildDraftRowSpec(cfg, &sc, 1.0, &cand_ids, &cand_z, 3, null);

    try std.testing.expectEqual(@as(u32, 1), draft_sp.mode);
    try std.testing.expectEqual(tk.k, draft_sp.k);
    try std.testing.expectEqualSlices(u32, tk.ids[0..tk.k], draft_sp.ids[0..draft_sp.k]);
    for (tk.probs[0..tk.k], draft_sp.weights[0..draft_sp.k]) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-6);
    }

    // Identical RowSpec -> soft_cos == 1.0, full_cos == 1.0, tv == 0.0
    const ag_same = computeAgreement(&draft_sp, &draft_sp, &embed, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ag_same.soft_cos, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ag_same.full_cos, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ag_same.tv, 1e-6);

    // Completely orthogonal soft mixtures sharing the SAME representative token `rep_id = 3`:
    // Target soft = {4, 5}, Draft soft = {6, 7} -> soft_cos MUST be 0.0 while full_cos is inflated to ~0.50!
    var sp_a: RowSpec = .{ .mode = 1, .rep_id = 3, .k = 2, .rms_mode = 1, .alpha = 0.5, .target_rms = 1.0 };
    sp_a.ids[0] = 4;
    sp_a.ids[1] = 5;
    sp_a.weights[0] = 0.6;
    sp_a.weights[1] = 0.4;

    var sp_b: RowSpec = .{ .mode = 1, .rep_id = 3, .k = 2, .rms_mode = 1, .alpha = 0.5, .target_rms = 1.0 };
    sp_b.ids[0] = 6;
    sp_b.ids[1] = 7;
    sp_b.weights[0] = 0.6;
    sp_b.weights[1] = 0.4;

    const ag_orth = computeAgreement(&sp_a, &sp_b, &embed, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ag_orth.soft_cos, 1e-6);
    try std.testing.expect(ag_orth.full_cos > 0.45);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ag_orth.tv, 1e-6);
    try std.testing.expect(!passesSpecGate(.soft_cos, 0.90, ag_orth));
}

test "speculative soft Tests S1, S2 & S4: alpha=0 discrete equivalence, tau=1.01 full rollback, and mid-window </think> boundary" {
    const c: Config = .{};
    const V: usize = c.vocab;
    const lg = try std.testing.allocator.alloc(f32, 5 * V);
    defer std.testing.allocator.free(lg);
    @memset(lg, 0.0);
    for (0..5) |r| {
        lg[r * V + 100 + r] = 10.0;
        lg[r * V + 200 + r] = 9.0;
    }

    // Test S1: alpha = 0.0 in speculative mode keeps all matching drafts with stops = all false
    {
        var rt: soft.Runtime = .{ .cfg = .{ .enabled = true, .k = 4, .alpha = 0.0, .rms_mode = .pre, .mode = .speculative, .spec_tau = 0.99 } };
        var ss: soft.SlotState = .{};
        rt.beginPrompt(&ss);
        rt.observePromptEnd(&ss, 0, &c, undefined, &.{ c.bos, c.assistant, c.think_open }, lg[0..V], 50);
        try std.testing.expect(!ss.shouldSkipDraft(&c, null));
        try std.testing.expect(ss.shouldHoldCopies(&c, null));

        var d_specs: [3]RowSpec = undefined;
        for (0..3) |i| d_specs[i] = .{ .mode = 1, .rep_id = @intCast(51 + i), .k = 1, .rms_mode = 1, .alpha = 0.0, .target_rms = 1.0 };
        ss.recordDraftSpecs(&c, 10, 50, &.{ 51, 52, 53 }, &d_specs);

        var choices = [_]u32{ 51, 52, 53, 54 };
        try std.testing.expect(ss.stageWindowSpecs(10, &.{ 50, 51, 52, 53 }, false));
        rt.observeWindowSegment(&ss, 0, &c, undefined, &.{ 50, 51, 52, 53 }, lg[0 .. 4 * V], &.{}, &choices);
        var stops = [_]bool{ true, true, true, true };
        ss.markStops(&stops);
        try std.testing.expectEqualSlices(bool, &.{ false, false, false, false }, &stops);
    }

    // Test S2: tau = 1.01 rejects every soft draft row (stops[0] = true) and keepTo(0) rewinds cleanly to Target's row 0 mixture
    {
        var rt: soft.Runtime = .{ .cfg = .{ .enabled = true, .k = 4, .alpha = 0.5, .rms_mode = .pre, .mode = .speculative, .spec_tau = 1.01 } };
        var ss: soft.SlotState = .{};
        rt.beginPrompt(&ss);
        rt.observePromptEnd(&ss, 0, &c, undefined, &.{ c.bos, c.assistant, c.think_open }, lg[0..V], 50);

        var d_specs: [3]RowSpec = undefined;
        for (0..3) |i| {
            d_specs[i] = .{ .mode = 1, .rep_id = @intCast(51 + i), .k = 2, .rms_mode = 1, .alpha = 0.5, .target_rms = 1.0 };
            d_specs[i].ids[0] = @intCast(100 + i);
            d_specs[i].ids[1] = @intCast(200 + i);
            d_specs[i].weights[0] = 0.73;
            d_specs[i].weights[1] = 0.27;
        }
        ss.recordDraftSpecs(&c, 10, 50, &.{ 51, 52, 53 }, &d_specs);
        try std.testing.expect(ss.stageWindowSpecs(10, &.{ 50, 51, 52, 53 }, false));

        var choices = [_]u32{ 51, 52, 53, 54 };
        rt.observeWindowSegment(&ss, 0, &c, undefined, &.{ 50, 51, 52, 53 }, lg[0 .. 4 * V], &.{}, &choices);
        var stops = [_]bool{ false, false, false, false };
        ss.markStops(&stops);
        try std.testing.expect(stops[0]);
        rt.keepTo(&ss, &c, 0);
        try std.testing.expectEqual(@as(u32, 51), ss.pending.rep_id);
        try std.testing.expectEqual(@as(u32, 100), ss.pending.ids[0]);
        try std.testing.expectEqual(@as(u32, 1), ss.kept.steps);
    }

    // Test S4: Mid-window `</think>` boundary: [50, 51, think_close, 60, 61]
    // Rows 0 & 1 are soft; row 2 (`think_close`) and rows 3 & 4 (`60, 61`) MUST stage discrete `mode = 0` and pass with `stops[1..4] = false`!
    {
        var rt: soft.Runtime = .{ .cfg = .{ .enabled = true, .k = 2, .alpha = 0.5, .rms_mode = .pre, .mode = .speculative, .spec_tau = -1.0 } };
        var ss: soft.SlotState = .{};
        rt.beginPrompt(&ss);
        rt.observePromptEnd(&ss, 0, &c, undefined, &.{ c.bos, c.assistant, c.think_open }, lg[0..V], 50);

        var raw_specs: [4]RowSpec = undefined;
        for (0..4) |i| {
            raw_specs[i] = .{ .mode = 1, .rep_id = @intCast(51 + i), .k = 2, .rms_mode = 1, .alpha = 0.5, .target_rms = 1.0 };
            raw_specs[i].ids[0] = 100;
            raw_specs[i].ids[1] = 200;
            raw_specs[i].weights[0] = 0.7;
            raw_specs[i].weights[1] = 0.3;
        }
        const drafts = [_]u32{ 51, c.think_close, 60, 61 };
        ss.recordDraftSpecs(&c, 20, 50, &drafts, &raw_specs);
        try std.testing.expectEqual(@as(u32, 1), ss.draft_specs[0].mode);
        try std.testing.expectEqual(@as(u32, 0), ss.draft_specs[1].mode); // think_close itself
        try std.testing.expectEqual(@as(u32, 0), ss.draft_specs[2].mode); // post-think answer
        try std.testing.expectEqual(@as(u32, 0), ss.draft_specs[3].mode); // post-think answer

        const win_toks = [_]u32{ 50, 51, c.think_close, 60, 61 };
        try std.testing.expect(ss.stageWindowSpecs(20, &win_toks, false));
        try std.testing.expectEqual(@as(u32, 1), ss.staged_specs[0].mode);
        try std.testing.expectEqual(@as(u32, 1), ss.staged_specs[1].mode);
        try std.testing.expectEqual(@as(u32, 0), ss.staged_specs[2].mode);
        try std.testing.expectEqual(@as(u32, 0), ss.staged_specs[3].mode);
        try std.testing.expectEqual(@as(u32, 0), ss.staged_specs[4].mode);

        var choices = [_]u32{ 51, c.think_close, 60, 61, 62 };
        rt.observeWindowSegment(&ss, 0, &c, undefined, &win_toks, lg[0 .. 5 * V], &.{}, &choices);
        var stops = [_]bool{ true, true, true, true, true };
        ss.markStops(&stops);
        try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, false }, &stops);
        try std.testing.expect(!ss.next.on and ss.pending.mode == 0);
    }
}

test "speculative soft Test S5: multi-row Metal GPU tf_dsv41_soft_embed verifies mixed soft+discrete batch in 1 launch" {
    const sc: Config = .{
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
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(id)) - 10)) * 0.125 + @as(f32, @floatFromInt(d)) * 0.03125;
            embed[id * D + d] = weights.bf16Round(val);
        }
    }
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const embed_buf = try device.buffer(embed.len * 2, mtl.ResourceOptions.shared);
    defer embed_buf.deinit();
    @memcpy(embed_buf.contents()[0 .. embed.len * 2], std.mem.sliceAsBytes(&embed));

    const cfg: Knobs = .{ .enabled = true, .k = 4, .alpha = 0.5, .temp = 1.0, .rms_mode = .pre, .mode = .speculative };
    var rt = try soft.Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf }, 1, cfg);
    defer rt.deinit();

    var lg0: [32]f32 = @splat(-2.0);
    lg0[4] = 8.0;
    lg0[5] = 7.5;
    lg0[6] = 7.0;
    lg0[7] = 6.5;

    var lg1: [32]f32 = @splat(-2.0);
    lg1[8] = 9.0;
    lg1[9] = 8.2;
    lg1[10] = 7.8;
    lg1[11] = 7.1;

    var ss: soft.SlotState = .{};
    rt.beginPrompt(&ss);
    rt.observePromptEnd(&ss, 0, &sc, .{ .buf = embed_buf }, &.{ sc.bos, sc.assistant, sc.think_open }, &lg0, 4);

    const cand_ids = [_]i32{ 8, 9, 10, 11 };
    const cand_z = [_]f32{ 9.0, 8.2, 7.8, 7.1 };
    const sp1 = buildDraftRowSpec(cfg, &sc, rt.mean_rms, &cand_ids, &cand_z, 8, null);
    const dummy_sp: RowSpec = .{ .mode = 0, .rep_id = sc.think_close };
    const dummy_ans: RowSpec = .{ .mode = 0, .rep_id = 12 };
    ss.recordDraftSpecs(&sc, 5, 4, &.{ 8, sc.think_close, 12 }, &.{ sp1, dummy_sp, dummy_ans });

    const win_ids = [_]u32{ 4, 8, sc.think_close, 12 };
    rt.beginLaunch();
    rt.stageRunSpec(&ss, 5, &win_ids, false);
    try std.testing.expect(rt.active_launch != null);

    const ids_buf = try device.buffer(4 * 4, mtl.ResourceOptions.shared);
    defer ids_buf.deinit();
    @memcpy(ids_buf.contents()[0..16], std.mem.sliceAsBytes(&win_ids));
    const y_buf = try device.buffer(4 * 4 * D * 2, mtl.ResourceOptions.shared);
    defer y_buf.deinit();
    const pre_buf = try device.buffer(4 * 4 * 4, mtl.ResourceOptions.shared);
    defer pre_buf.deinit();

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    try rt.active_launch.?.encode(enc, .{ .buf = embed_buf }, .{ .buf = ids_buf }, .{ .buf = y_buf }, .{ .buf = pre_buf }, 4, @intCast(D), @intCast(V));
    enc.end();
    cb.commit();
    cb.wait();

    const y_out: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, y_buf.contents()[0 .. 4 * 4 * D * 2]));
    var ref0: [64]u16 = undefined;
    var ref1: [64]u16 = undefined;
    try std.testing.expect(soft.mixCpuF64(&lg0, &embed, &sc, cfg, 4, rt.mean_rms, &ref0));
    try std.testing.expect(soft.mixCpuF64(&lg1, &embed, &sc, cfg, 8, rt.mean_rms, &ref1));

    // Row 0 & Row 1: soft mixtures within 1 BF16 ULP of float64 CPU oracle across all 4 mHC streams
    for (0..4) |stream| {
        for (0..D) |d| {
            const g0 = y_out[(0 * 4 + stream) * D + d];
            const g1 = y_out[(1 * 4 + stream) * D + d];
            try std.testing.expect(@abs(@as(i32, g0) - @as(i32, ref0[d])) <= 1);
            try std.testing.expect(@abs(@as(i32, g1) - @as(i32, ref1[d])) <= 1);
            // Row 2 (`think_close=31`) and Row 3 (`12`): bit-exact discrete embeddings
            try std.testing.expectEqual(embed[sc.think_close * D + d], y_out[(2 * 4 + stream) * D + d]);
            try std.testing.expectEqual(embed[12 * D + d], y_out[(3 * 4 + stream) * D + d]);
        }
    }
}
