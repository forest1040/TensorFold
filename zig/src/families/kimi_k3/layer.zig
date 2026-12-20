//! One decoder layer on a round: attention residual + norm, KDA or MLA, attention residual + norm, dense or MoE.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const kernels = @import("kernels.zig");
const weights = @import("weights.zig");
const Scratch = @import("round.zig").Scratch;
const State = @import("state.zig").State;
const experts_mod = @import("experts.zig");
const store = @import("store.zig");
const sioq_dynamoe = @import("sioq_dynamoe.zig");
const sioq_v098 = @import("sioq_v098.zig");
const Ref = kernels.Ref;

pub const Ctx = struct {
    k: *const kernels.Kernels,
    c: *const Config,
    sc: *Scratch,
    st: *const State,
    experts: experts_mod.Experts,
    dyn: ?*sioq_dynamoe.Controller = null,
};

fn pop25NaxMin() u32 {
    const v = std.c.getenv("TF_K3_POP25_NAX_MIN") orelse return 4;
    return std.fmt.parseInt(u32, std.mem.span(v), 10) catch 4;
}

fn rows(x: Ctx, e: mtl.ComputeEncoder, in: Ref, w: store.Tensor, out: Ref, K: u32, N: u32, x_stride: u32, y_stride: u32) void {
    if (w.sioq) |meta| {
        if (meta.tier == sioq_v098.TIER_HI6) {
            const ga: kernels.V098GemmArgs = .{
                .M = x.sc.rows,
                .N = N,
                .K = K,
                .scale_mode = meta.scale_mode,
                .out_bf16 = 1,
                .x_stride = x_stride,
                .y_stride = y_stride,
                .use_rot = @intFromBool(meta.rotation != 0),
                .rot_seed = meta.rot_seed_right,
            };
            e.barrier();
            x.k.v098ActQuant(e, in, x.sc.ref("act_i8"), x.sc.ref("act_sc"), ga);
            e.barrier();
            x.k.v098Hi6(e, x.sc.ref("act_i8"), x.sc.ref("act_sc"), w.ref, w.scale_ref.?, out, ga);
            e.barrier();
            return;
        }
    }
    const a: kernels.RowsArgs = .{ .K = K, .N = N, .rows = x.sc.rows, .x_stride = x_stride, .y_stride = y_stride };
    if (w.scale_ref) |sr| {
        if (w.dtype == .u8) {
            x.k.rowsQ4(e, in, w.ref, sr, out, x.sc.ref("part"), false, a);
        } else {
            x.k.rowsQ8(e, in, w.ref, sr, out, x.sc.ref("part"), false, a);
        }
    } else {
        x.k.rows(e, in, w.ref, out, x.sc.ref("part"), false, a);
    }
}

/// The residual step before attention (`pre`) or before the MLP, ending in that sublayer's normed input (xin).
pub fn residual(x: Ctx, e: mtl.ComputeEncoder, i: u32, w: *const weights.Layer, pre: bool) void {
    const c = x.c;
    const boundary = i % c.block == 0;
    var flags: u32 = kernels.res_delta | kernels.res_prefix;
    if (pre and i == 0) flags = kernels.res_prefix;
    if (pre and boundary) flags |= kernels.res_append;
    if (!pre and boundary) flags = kernels.res_delta;
    const blocks = if (pre) c.blocksBefore(i) else i / c.block + 1;
    const nw = if (pre) w.sa_res_norm else w.mlp_res_norm;
    const pw = if (pre) w.sa_res_proj else w.mlp_res_proj;
    if (pre and x.sc.delta2_pending) {
        flags |= kernels.res_delta2;
        x.sc.delta2_pending = false;
        x.k.resNorm2(e, x.sc.ref("prefix"), x.sc.ref("up"), x.sc.ref("sh"), x.sc.ref("blocks"), nw.ref, pw.ref, w.in_norm.ref, x.sc.ref("xin"), .{ .D = c.hidden, .rows = x.sc.rows, .blocks = blocks, .flags = flags, .eps = c.eps });
    } else {
        x.k.resNorm(e, x.sc.ref("prefix"), x.sc.ref("delta"), x.sc.ref("blocks"), nw.ref, pw.ref, (if (pre) w.in_norm else w.post_norm).ref, x.sc.ref("xin"), .{ .D = c.hidden, .rows = x.sc.rows, .blocks = blocks, .flags = flags, .eps = c.eps });
    }
}

pub fn kda(x: Ctx, e: mtl.ComputeEncoder, i: u32, w: *const weights.Kda) void {
    const c = x.c;
    const H = c.hidden;
    const W = c.kdaWidth();
    const sc = x.sc;
    const xin = sc.ref("xin");
    const par = sc.rows < kernels.mma_rows;
    // Wave 1: q, k, v, fa, b, g all read xin and write disjoint outputs (scalar path doesn't touch `part`!)
    for ([_]store.Tensor{ w.q, w.k, w.v }, 0..) |t, j| {
        rows(x, e, xin, t, sc.ref("proj").at(j * W * 2), H, W, H, 3 * W);
        if (!par) e.barrier();
    }
    rows(x, e, xin, w.fa, sc.ref("fa"), H, c.kda_dim, H, c.kda_dim);
    if (!par) e.barrier();
    rows(x, e, xin, w.b, sc.ref("braw"), H, c.kda_heads, H, c.kda_heads);
    if (!par) e.barrier();
    rows(x, e, xin, w.g, sc.ref("g2"), H, W, H, W);
    e.barrier();
    rows(x, e, sc.ref("fa"), w.fb, sc.ref("f"), c.kda_dim, W, c.kda_dim, W);
    e.barrier();
    const kw = kernels.KdaWeights{ .conv_q = kernels.addr(w.conv_q.ref), .conv_k = kernels.addr(w.conv_k.ref), .conv_v = kernels.addr(w.conv_v.ref), .A_log = kernels.addr(w.A_log.ref), .dt_bias = kernels.addr(w.dt_bias.ref), .o_norm = kernels.addr(w.o_norm.ref) };
    x.k.kdaRound(e, sc.ref("proj"), sc.ref("f"), sc.ref("braw"), sc.ref("g2"), sc.ref("y"), sc.ref("kseg"), sc.nseg, x.st.kdaState(i), kw, .{ .heads = c.kda_heads, .head0 = 0, .proj_stride = 3 * W, .gate_stride = W, .out_stride = W, .log_rows = x.st.limits.log_rows, .lower_bound = c.lower_bound, .eps = c.eps });
    e.barrier();
    rows(x, e, sc.ref("y"), w.o, sc.ref("delta"), W, H, W, H);
    e.barrier();
}

pub fn mlaArgs(x: Ctx, i: u32) kernels.MlaArgs {
    const c = x.c;
    return .{ .cache = x.st.mlaCache(i), .slot_keys = x.st.limits.max_ctx, .heads = c.mla_heads, .head0 = 0, .rows = x.sc.rows, .q_stride = c.mla_heads * c.qHead(), .kv_stride = c.kv_lora + c.rope, .gate_stride = c.mla_heads * c.v_dim, .out_stride = c.mla_heads * c.v_dim, .eps = c.eps, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.qHead()))) };
}

pub fn mla(x: Ctx, e: mtl.ComputeEncoder, i: u32, w: *const weights.Mla) void {
    const c = x.c;
    const H = c.hidden;
    const sc = x.sc;
    const xin = sc.ref("xin");
    const a = mlaArgs(x, i);
    const qw = c.mla_heads * c.qHead();
    const ow = c.mla_heads * c.v_dim;
    const par = sc.rows < kernels.mma_rows;
    const dsa_active = (w.indexer != null and sc.max_pos >= c.dsa.?.topk);
    // Wave 1: qa, kva, g (and idx.k / idx.weights if present) all read xin -> disjoint outputs
    rows(x, e, xin, w.qa, sc.ref("qa"), H, c.q_lora, H, c.q_lora);
    if (!par) e.barrier();
    rows(x, e, xin, w.kva, sc.ref("kv"), H, c.kv_lora + c.rope, H, c.kv_lora + c.rope);
    if (!par) e.barrier();
    rows(x, e, xin, w.g, sc.ref("g2"), H, ow, H, ow);
    if (w.indexer) |ix| {
        const d = c.dsa.?;
        if (!par) e.barrier();
        rows(x, e, xin, ix.k, sc.ref("idx_k"), H, d.dim, H, d.dim);
        if (dsa_active) {
            if (!par) e.barrier();
            rows(x, e, xin, ix.weights, sc.ref("idx_w"), H, d.heads, H, d.heads);
        }
    }
    e.barrier();
    // Wave 2: rmsNorm(qa->qan) + mlaCache(kv) + dsaIndexKey(idx_k) all disjoint!
    x.k.rmsNorm(e, sc.ref("qa"), w.qa_norm.ref, sc.ref("qan"), sc.rows, .{ .D = c.q_lora, .x_stride = c.q_lora, .y_stride = c.q_lora, .eps = c.eps });
    x.k.mlaCache(e, sc.ref("kv"), w.kva_norm.ref, sc.ref("mrows"), a);
    var da: kernels.DsaArgs = undefined;
    if (w.indexer) |ix| {
        const d = c.dsa.?;
        da = .{
            .idx_cache = x.st.idxCache(i),
            .rows = sc.rows,
            .slot_keys = x.st.limits.max_ctx,
            .score_stride = @import("dsa_config.zig").prefix_limit,
            .eps = c.eps,
            .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.dim))),
            .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.heads))),
        };
        x.k.dsaIndexKey(e, sc.ref("idx_k"), ix.norm.ref, ix.bias.ref, sc.ref("mrows"), da);
    }
    e.barrier();
    // Wave 3: q_b(qan->q) + (if dsa_active: ix.q(qan->idx_q))
    rows(x, e, sc.ref("qan"), w.qb, sc.ref("q"), c.q_lora, qw, c.q_lora, qw);
    if (dsa_active) {
        const ix = w.indexer.?;
        const d = c.dsa.?;
        if (!par) e.barrier();
        rows(x, e, sc.ref("qan"), ix.q, sc.ref("idx_q"), c.q_lora, d.heads * d.dim, c.q_lora, d.heads * d.dim);
    }
    e.barrier();
    // Wave 4: mlaQlat + (if dsa_active: dsaScores)
    x.k.mlaQlat(e, sc.ref("q"), w.kvb.ref, sc.ref("qlat"), a);
    if (dsa_active) {
        x.k.dsaScores(e, sc.ref("idx_q"), sc.ref("idx_w"), sc.ref("mrows"), sc.ref("idx_score"), sc.max_pos, da);
        e.barrier();
        x.k.dsaTopk(e, sc.ref("idx_score"), sc.ref("mrows"), sc.ref("idx_list"), da);
        e.barrier();
        x.k.mlaAttendSparse(e, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), sc.ref("idx_list"), sc.ref("partial"), a);
        e.barrier();
        x.k.mlaMergeSparse(e, sc.ref("partial"), sc.ref("mrows"), sc.ref("olat"), a);
    } else {
        e.barrier();
        x.k.mlaAttend(e, sc.ref("q"), sc.ref("qlat"), sc.ref("mrows"), sc.ref("partial"), a);
        e.barrier();
        x.k.mlaMerge(e, sc.ref("partial"), sc.ref("mrows"), sc.ref("olat"), a);
    }
    e.barrier();
    x.k.mlaUv(e, sc.ref("olat"), w.kvb.ref, sc.ref("g2"), sc.ref("y"), a);
    e.barrier();
    rows(x, e, sc.ref("y"), w.o, sc.ref("delta"), ow, H, ow, H);
    e.barrier();
}

pub fn dense(x: Ctx, e: mtl.ComputeEncoder, w: *const weights.Dense) void {
    const c = x.c;
    const sc = x.sc;
    const ga: kernels.RowsArgs = .{ .K = c.hidden, .N = c.dense_inter, .rows = sc.rows, .x_stride = c.hidden, .y_stride = c.dense_inter, .beta = c.situ_beta, .lin = c.situ_linear };
    if (w.gate.sioq != null) {
        rows(x, e, sc.ref("xin"), w.gate, sc.ref("g_tmp"), c.hidden, c.dense_inter, c.hidden, c.dense_inter);
        rows(x, e, sc.ref("xin"), w.up, sc.ref("u_tmp"), c.hidden, c.dense_inter, c.hidden, c.dense_inter);
        x.k.v098Situ(e, sc.ref("g_tmp"), sc.ref("u_tmp"), sc.ref("dact"), .{ .count = sc.rows * c.dense_inter, .beta = c.situ_beta, .lin = c.situ_linear });
    } else if (w.gate.scale_ref) |gs| {
        if (w.gate.dtype == .u8) {
            x.k.gluQ4(e, sc.ref("xin"), w.gate.ref, gs, w.up.ref, w.up.scale_ref.?, sc.ref("dact"), sc.ref("part"), ga);
        } else {
            x.k.gluQ8(e, sc.ref("xin"), w.gate.ref, gs, w.up.ref, w.up.scale_ref.?, sc.ref("dact"), sc.ref("part"), ga);
        }
    } else {
        x.k.glu(e, sc.ref("xin"), w.gate.ref, w.up.ref, sc.ref("dact"), sc.ref("part"), ga);
    }
    e.barrier();
    rows(x, e, sc.ref("dact"), w.down, sc.ref("delta"), c.dense_inter, c.hidden, c.dense_inter, c.hidden);
    e.barrier();
}

/// Latent MoE: router, the routed experts through `x.experts` (local, remote, or SiOQ-DynaMoE), norm and up-projection, shared GLU.
pub fn moe(x: Ctx, e: mtl.ComputeEncoder, i: u32, w: *const weights.Moe) !void {
    const c = x.c;
    const H = c.hidden;
    const sc = x.sc;
    const xin = sc.ref("xin");
    const par = sc.rows < kernels.mma_rows;
    const sga: kernels.RowsArgs = .{ .K = H, .N = c.shared_inter, .rows = sc.rows, .x_stride = H, .y_stride = c.shared_inter, .beta = c.situ_beta, .lin = c.situ_linear };
    // Wave 1: router + w.down (lat) + shared GLU (sact) all read xin -> disjoint outputs!
    x.k.rows(e, xin, w.router.ref, sc.ref("rlogits"), sc.ref("part"), true, .{ .K = H, .N = c.experts, .rows = sc.rows, .x_stride = H, .y_stride = c.experts });
    if (!par) e.barrier();
    rows(x, e, xin, w.down, sc.ref("lat"), H, c.latent, H, c.latent);
    if (!par) e.barrier();
    if (w.sh_gate.sioq != null) {
        rows(x, e, xin, w.sh_gate, sc.ref("g_tmp"), H, c.shared_inter, H, c.shared_inter);
        rows(x, e, xin, w.sh_up, sc.ref("u_tmp"), H, c.shared_inter, H, c.shared_inter);
        x.k.v098Situ(e, sc.ref("g_tmp"), sc.ref("u_tmp"), sc.ref("sact"), .{ .count = sc.rows * c.shared_inter, .beta = c.situ_beta, .lin = c.situ_linear });
    } else if (w.sh_gate.scale_ref) |gs| {
        if (w.sh_gate.dtype == .u8) {
            x.k.gluQ4(e, xin, w.sh_gate.ref, gs, w.sh_up.ref, w.sh_up.scale_ref.?, sc.ref("sact"), sc.ref("part"), sga);
        } else {
            x.k.gluQ8(e, xin, w.sh_gate.ref, gs, w.sh_up.ref, w.sh_up.scale_ref.?, sc.ref("sact"), sc.ref("part"), sga);
        }
    } else {
        x.k.glu(e, xin, w.sh_gate.ref, w.sh_up.ref, sc.ref("sact"), sc.ref("part"), sga);
    }
    e.barrier();
    if (w.is_sioq_v098) {
        const pairs = sc.rows * c.topk;
        const max_slots = @min(c.experts, pairs);
        const dyn_buf: Ref = if (x.dyn) |d| .{ .buf = d.dyn_counts } else sc.ref("nslots");
        const rec: u32 = if (x.dyn != null) 1 else 0;
        const tbl_ref: Ref = .{ .buf = w.table };
        const m1 = w.sioq_w1_meta.?;
        const m2 = w.sioq_w2_meta.?;
        x.k.routeTopk(e, sc.ref("rlogits"), w.bias.ref, sc.ref("tids"), sc.ref("tw"), sc.rows, .{ .experts = c.experts, .topk = c.topk });
        x.k.v098ActQuant(e, sc.ref("lat"), sc.ref("act_i8"), sc.ref("act_sc"), .{
            .M = sc.rows,
            .N = c.moe_inter,
            .K = c.latent,
            .scale_mode = m1.scale_mode,
            .use_rot = @intFromBool(m1.rotation != 0),
            .rot_seed = m1.rot_seed_right,
        });
        e.barrier();
        x.k.sioqPlan(e, sc.ref("tids"), tbl_ref, sc.ref("slots"), sc.ref("nslots"), sc.ref("hot_slots"), sc.ref("hot_nslots"), sc.ref("pairs"), sc.ref("where"), dyn_buf, sc.ref("ind"), sc.ref("nax_slots"), sc.ref("nax_nslots"), .{
            .pairs = pairs,
            .experts = c.experts,
            .first = 0,
            .last = c.experts,
            .layer_idx = i,
            .record_hits = rec,
            .n_up_tg = c.moe_inter / 128,
            .n_dn_tg = c.latent / 128,
            .nax_min = 0xFFFFFFFF,
        });
        e.barrier();
        // Run routed POP25 k=1 up (with in-TG H128*D_L + SiTU) while keeping shared down serialized cleanly
        x.k.v098Pop25K1XpUp(e, sc.ref("act_i8"), sc.ref("act_sc"), tbl_ref, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("act"), max_slots, .{
            .K = c.latent,
            .N = c.moe_inter,
            .topk = c.topk,
            .rows_max = sc.rows,
            .scale_mode = m1.scale_mode,
            .use_rot = @intFromBool(m1.rotation != 0),
            .beta = c.situ_beta,
            .lin = c.situ_linear,
            .rot_seed_l = m1.rot_seed_left,
            .rot_seed_r = m1.rot_seed_right,
        });
        e.barrier();
        x.k.v098ActQuant(e, sc.ref("act"), sc.ref("act_i8"), sc.ref("act_sc"), .{
            .M = pairs,
            .N = c.latent,
            .K = c.moe_inter,
            .scale_mode = m2.scale_mode,
            .use_rot = @intFromBool(m2.rotation != 0),
            .rot_seed = m2.rot_seed_right,
        });
        e.barrier();
        x.k.v098Pop25K1XpDown(e, sc.ref("act_i8"), sc.ref("act_sc"), tbl_ref, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xout"), max_slots, .{
            .K = c.moe_inter,
            .N = c.latent,
            .topk = c.topk,
            .rows_max = sc.rows,
            .scale_mode = m2.scale_mode,
            .use_rot = @intFromBool(m2.rotation != 0),
            .beta = c.situ_beta,
            .lin = c.situ_linear,
            .rot_seed_l = m2.rot_seed_left,
            .rot_seed_r = m2.rot_seed_right,
        });
        e.barrier();
        rows(x, e, sc.ref("sact"), w.sh_down, sc.ref("sh"), c.shared_inter, H, c.shared_inter, H);
        e.barrier();
        const per = c.experts / 8;
        x.k.combineNorm(e, sc.ref("xout"), sc.ref("where"), sc.ref("tw"), sc.ref("tids"), w.norm.ref, sc.ref("ynorm"), sc.rows, .{
            .N = c.latent,
            .topk = c.topk,
            .per_group = per,
            .group0 = 0,
            .ngroups = c.experts / per,
            .eps = c.eps,
        });
        e.barrier();
        rows(x, e, sc.ref("ynorm"), w.up, sc.ref("up"), c.latent, H, c.latent, H);
        e.barrier();
        sc.delta2_pending = true;
    } else if (w.is_sioq) {
        const pairs = sc.rows * c.topk;
        const many = sc.rows > 1;
        const dyn_buf: Ref = if (x.dyn) |d| .{ .buf = d.dyn_counts } else sc.ref("nslots");
        const rec: u32 = if (x.dyn != null) 1 else 0;
        const has_hot: bool = if (x.dyn) |d| (d.mode != .off and d.active_hot_total > 0) else false;
        const tbl_ref: Ref = .{ .buf = w.table };
        // Wave 2: routeTopk + sioqFwhtRev(lat->lat_rot) run in parallel!
        x.k.routeTopk(e, sc.ref("rlogits"), w.bias.ref, sc.ref("tids"), sc.ref("tw"), sc.rows, .{ .experts = c.experts, .topk = c.topk });
        x.k.sioqFwhtRev(e, sc.ref("lat"), sc.ref("lat_rot"), sc.rows, c.latent);
        e.barrier();
        // Wave 3: sioqPlan (1 TG!) hidden under shared down projection (sact->sh)!
        const nax_min: u32 = if (many) pop25NaxMin() else 0xFFFFFFFF;
        x.k.sioqPlan(e, sc.ref("tids"), tbl_ref, sc.ref("slots"), sc.ref("nslots"), sc.ref("hot_slots"), sc.ref("hot_nslots"), sc.ref("pairs"), sc.ref("where"), dyn_buf, sc.ref("ind"), sc.ref("nax_slots"), sc.ref("nax_nslots"), .{
            .pairs = pairs,
            .experts = c.experts,
            .first = 0,
            .last = c.experts,
            .layer_idx = i,
            .record_hits = rec,
            .n_up_tg = c.moe_inter / 32,
            .n_dn_tg = c.latent / 32,
            .nax_min = nax_min,
        });
        rows(x, e, sc.ref("sact"), w.sh_down, sc.ref("sh"), c.shared_inter, H, c.shared_inter, H);
        e.barrier();
        // Wave 4 (ALL rows!): Cold POP25 scalar + Cold POP25 NAX + Hot MXFP4 up run CONCURRENTLY!
        const g_up: f32 = if (x.dyn) |d| d.pop25_gain_up else 1.0;
        const g_dn: f32 = if (x.dyn) |d| d.pop25_gain_dn else 1.0;
        const up = kernels.SioqXpArgs{ .K = c.latent, .N = c.moe_inter, .topk = c.topk, .rows_max = sc.rows, .beta = c.situ_beta, .lin = c.situ_linear, .pop25_gain_up = g_up, .pop25_gain_dn = g_dn };
        x.k.sioqExpertsUpPop25(e, sc.ref("lat_rot"), tbl_ref, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("act"), sc.ref("ind"), many, up);
        if (many and nax_min < 0xFFFFFFFF) {
            x.k.sioqExpertsUpPop25Nax(e, sc.ref("lat_rot"), tbl_ref, sc.ref("nax_slots"), sc.ref("nax_nslots"), sc.ref("pairs"), sc.ref("act"), sc.ref("ind"), up);
        }
        if (has_hot) {
            x.k.sioqExpertsUpMxfp4(e, sc.ref("lat"), tbl_ref, sc.ref("hot_slots"), sc.ref("hot_nslots"), sc.ref("pairs"), sc.ref("act"), sc.ref("ind"), many, up);
        }
        e.barrier();
        // Wave 5 (ALL rows!): act->act_rot FWHT runs CONCURRENTLY with Hot MXFP4 down!
        var down = up;
        down.K = c.moe_inter;
        down.N = c.latent;
        x.k.sioqFwhtRev(e, sc.ref("act"), sc.ref("act_rot"), pairs, c.moe_inter);
        if (has_hot) {
            x.k.sioqExpertsDownMxfp4(e, sc.ref("act"), tbl_ref, sc.ref("hot_slots"), sc.ref("hot_nslots"), sc.ref("pairs"), sc.ref("xout"), sc.ref("ind"), many, down);
        }
        e.barrier();
        // Wave 6: Cold POP25 scalar + Cold POP25 NAX down -> combine -> rmsNorm -> w.up -> add(up, sh -> delta)
        x.k.sioqExpertsDownPop25(e, sc.ref("act_rot"), tbl_ref, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xout"), sc.ref("ind"), many, down);
        if (many and nax_min < 0xFFFFFFFF) {
            x.k.sioqExpertsDownPop25Nax(e, sc.ref("act_rot"), tbl_ref, sc.ref("nax_slots"), sc.ref("nax_nslots"), sc.ref("pairs"), sc.ref("xout"), sc.ref("ind"), down);
        }
        e.barrier();
        const per = c.experts / 8;
        x.k.combineNorm(e, sc.ref("xout"), sc.ref("where"), sc.ref("tw"), sc.ref("tids"), w.norm.ref, sc.ref("ynorm"), sc.rows, .{
            .N = c.latent,
            .topk = c.topk,
            .per_group = per,
            .group0 = 0,
            .ngroups = c.experts / per,
            .eps = c.eps,
        });
        e.barrier();
        rows(x, e, sc.ref("ynorm"), w.up, sc.ref("up"), c.latent, H, c.latent, H);
        e.barrier();
        sc.delta2_pending = true;
    } else {
        x.k.routeTopk(e, sc.ref("rlogits"), w.bias.ref, sc.ref("tids"), sc.ref("tw"), sc.rows, .{ .experts = c.experts, .topk = c.topk });
        e.barrier();
        try x.experts.run(e, w.table, sc);
        e.barrier();
        x.k.rmsNorm(e, sc.ref("ysum"), w.norm.ref, sc.ref("ynorm"), sc.rows, .{ .D = c.latent, .x_stride = c.latent, .y_stride = c.latent, .eps = c.eps });
        e.barrier();
        rows(x, e, sc.ref("ynorm"), w.up, sc.ref("up"), c.latent, H, c.latent, H);
        if (!par) e.barrier();
        rows(x, e, sc.ref("sact"), w.sh_down, sc.ref("sh"), c.shared_inter, H, c.shared_inter, H);
        e.barrier();
        x.k.add(e, sc.ref("up"), sc.ref("sh"), sc.ref("delta"), sc.rows * H);
        e.barrier();
    }
}

/// Layer i on the round: prefix, blocks and delta in the scratch carry the residual stream between layers.
pub fn encode(x: Ctx, e: mtl.ComputeEncoder, i: u32, w: *const weights.Layer) !void {
    if (x.c.dsa != null) for (x.sc.mrows.slice(kernels.MlaRow, x.sc.rows)) |r| try x.c.checkEnd(r.pos, 1);
    residual(x, e, i, w, true);
    e.barrier();
    switch (w.attn) {
        .kda => |*a| kda(x, e, i, a),
        .mla => |*a| mla(x, e, i, a),
    }
    residual(x, e, i, w, false);
    e.barrier();
    switch (w.mlp) {
        .dense => |*d| dense(x, e, d),
        .moe => |*m| try moe(x, e, i, m),
    }
}

/// After the last layer: the output attention residual, the final norm and the LM head's bf16 logits.
pub fn head(x: Ctx, e: mtl.ComputeEncoder, h: *const weights.Head, layers: u32) void {
    headMode(x, e, h, layers, false);
}

pub fn headMode(x: Ctx, e: mtl.ComputeEncoder, h: *const weights.Head, layers: u32, last_only: bool) void {
    const c = x.c;
    const sc = x.sc;
    if (sc.delta2_pending) {
        sc.delta2_pending = false;
        x.k.resNorm2(e, sc.ref("prefix"), sc.ref("up"), sc.ref("sh"), sc.ref("blocks"), h.res_norm.ref, h.res_proj.ref, h.norm.ref, sc.ref("xin"), .{ .D = c.hidden, .rows = sc.rows, .blocks = (layers - 1) / c.block + 1, .flags = kernels.res_delta | kernels.res_prefix | kernels.res_delta2, .eps = c.eps });
    } else {
        x.k.resNorm(e, sc.ref("prefix"), sc.ref("delta"), sc.ref("blocks"), h.res_norm.ref, h.res_proj.ref, h.norm.ref, sc.ref("xin"), .{ .D = c.hidden, .rows = sc.rows, .blocks = (layers - 1) / c.block + 1, .flags = kernels.res_delta | kernels.res_prefix, .eps = c.eps });
    }
    e.barrier();
    if (last_only and sc.rows > 1) {
        const last: usize = sc.rows - 1;
        if (h.lm_head.sioq) |meta| {
            const ga: kernels.V098GemmArgs = .{
                .M = 1,
                .N = c.vocab,
                .K = c.hidden,
                .scale_mode = meta.scale_mode,
                .out_bf16 = 1,
                .use_rot = @intFromBool(meta.rotation != 0),
                .rot_seed = meta.rot_seed_right,
            };
            x.k.v098ActQuant(e, sc.ref("xin").at(last * c.hidden * 2), sc.ref("act_i8"), sc.ref("act_sc"), ga);
            e.barrier();
            x.k.v098Hi6(e, sc.ref("act_i8"), sc.ref("act_sc"), h.lm_head.ref, h.lm_head.scale_ref.?, sc.ref("logits").at(last * c.vocab * 2), ga);
        } else if (h.lm_head.scale_ref) |sr| {
            const a: kernels.RowsArgs = .{ .K = c.hidden, .N = c.vocab, .rows = 1, .x_stride = c.hidden, .y_stride = c.vocab };
            x.k.rowsQ8(e, sc.ref("xin").at(last * c.hidden * 2), h.lm_head.ref, sr, sc.ref("logits").at(last * c.vocab * 2), sc.ref("part"), false, a);
        } else {
            const a: kernels.RowsArgs = .{ .K = c.hidden, .N = c.vocab, .rows = 1, .x_stride = c.hidden, .y_stride = c.vocab };
            x.k.rows(e, sc.ref("xin").at(last * c.hidden * 2), h.lm_head.ref, sc.ref("logits").at(last * c.vocab * 2), sc.ref("part"), false, a);
        }
    } else {
        if (h.lm_head.sioq) |meta| {
            const ga: kernels.V098GemmArgs = .{
                .M = sc.rows,
                .N = c.vocab,
                .K = c.hidden,
                .scale_mode = meta.scale_mode,
                .out_bf16 = 1,
                .use_rot = @intFromBool(meta.rotation != 0),
                .rot_seed = meta.rot_seed_right,
            };
            x.k.v098ActQuant(e, sc.ref("xin"), sc.ref("act_i8"), sc.ref("act_sc"), ga);
            e.barrier();
            x.k.v098Hi6(e, sc.ref("act_i8"), sc.ref("act_sc"), h.lm_head.ref, h.lm_head.scale_ref.?, sc.ref("logits"), ga);
        } else if (h.lm_head.scale_ref) |sr| {
            const a: kernels.RowsArgs = .{ .K = c.hidden, .N = c.vocab, .rows = sc.rows, .x_stride = c.hidden, .y_stride = c.vocab };
            x.k.rowsQ8(e, sc.ref("xin"), h.lm_head.ref, sr, sc.ref("logits"), sc.ref("part"), false, a);
        } else {
            const a: kernels.RowsArgs = .{ .K = c.hidden, .N = c.vocab, .rows = sc.rows, .x_stride = c.hidden, .y_stride = c.vocab };
            x.k.rows(e, sc.ref("xin"), h.lm_head.ref, sc.ref("logits"), sc.ref("part"), false, a);
        }
    }
    e.barrier();
}

test {
    std.testing.refAllDecls(@This());
}
