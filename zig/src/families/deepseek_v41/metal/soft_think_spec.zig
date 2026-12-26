//! Speculative Soft Thinking: a draft's own mixture, how near it must be to the target's, and the probe of both.
const std = @import("std");
const host = @import("dsv41");
const soft = @import("soft_think.zig");

const Config = host.config.Config;
const Knobs = soft.Knobs;
const RowSpec = soft.RowSpec;

pub const SpecMetric = enum(u8) {
    /// cosine of the mixtures alone, before the chosen token's share, which would hide their difference
    soft_cos = 0,
    /// cosine of the embeddings as launched
    full_cos = 1,
    /// total variation distance of the two sets of weights
    tv = 2,
    /// the same mixture to the bit (`SOFT_LEVELS` steps): a drafted reply is the undrafted one, whatever was drafted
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

/// A draft's mixture from DSpark's candidates; `extra_rep_logit` is `rep_id`'s own when they leave it out.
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

/// How near two mixtures are by every metric; without the embeddings, the cosines are guessed from the weights.
pub fn computeAgreement(
    target_sp: *const RowSpec,
    draft_sp: *const RowSpec,
    embed_opt: ?[]const u16,
    dim: usize,
) Agreement {
    const kt: usize = @min(@as(usize, target_sp.k), soft.max_k);
    const kd: usize = @min(@as(usize, draft_sp.k), soft.max_k);

    // neither mixes: the same token is the same row
    if (target_sp.alpha == 0.0 and draft_sp.alpha == 0.0 and target_sp.rms_mode != 2 and draft_sp.rms_mode != 2) {
        if (target_sp.rep_id == draft_sp.rep_id) {
            return .{ .soft_cos = 1.0, .full_cos = 1.0, .tv = 0.0, .topk_overlap = @intCast(kt) };
        }
    }

    // the weights' distance, and the tokens both hold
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

    // the mixtures alone in fp32, their cosine in float64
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

    // as launched: rescaled, and with the chosen token's share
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

/// One request's counts and samples for TF_DSV41_SOFT_SPEC_PROBE=1.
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
