//! Native Ergo forward pass encoder over `ergo_sioq_v098.metal`.
//! Dispatches exact `SIOQ0001 v0.9.8` `CPT-I8 r13` (stacked 3D MoE), `HI6_LUT64`
//! (`wqkv`/`wo`/`lm_head`), uniform `HI6` (L0 dense + shared experts), lossless
//! `BF16` routers, FP32 norms/spherical residuals, hybrid local-RoPE / global-NoPE
//! GQA attention (BF16 or Q8 KV), and deterministic argmax.
const std = @import("std");
const mtl = @import("metal");
const ergo = @import("ergo");
const sv98 = ergo.sioq_v098;
const ms = ergo.metal_sioq_v098;
const model_mod = @import("model.zig");
const state = @import("state.zig");
const sioq_loader = @import("tensorfold").sioq_loader;

const Model = model_mod.Model;
const Cache = state.Cache;
const Scratch = state.Scratch;

fn isBf16(e: sv98.TensorEntry) bool {
    return e.tier == sioq_loader.Tier.native_bf16;
}

fn encodeRotQuant(
    enc: mtl.ComputeEncoder,
    m: *const Model,
    x_buf: mtl.Buffer,
    x_off: usize,
    entry: sv98.TensorEntry,
    rows: u32,
    s: *const Scratch,
) !void {
    const k: u32 = entry.cols;
    if (k == 0 or (k & 127) != 0) return error.BadSioqShape;
    const has_signs: u32 = if (entry.rotation == 1) 1 else 0;
    const signs_buf = if (has_signs != 0)
        m.signs.map.get(.{ .seed = entry.rot_seed_right, .cols = k }) orelse return error.MissingSignBuffer
    else
        s.dummy_zero;

    const plan = try ms.rotH128Dispatch(rows, k);
    enc.setPipeline(m.pipes.rot_h128_i8_blk128);
    enc.setBuffer(x_buf, x_off, 0);
    enc.setBuffer(signs_buf, 0, 1);
    enc.setBuffer(s.act_i8, 0, 2);
    enc.setBuffer(s.act_sc, 0, 3);
    const args: ms.RotArgs = .{ .rows = rows, .cols = k, .has_signs = has_signs };
    enc.setValue(args, 4);
    enc.dispatchGroups(.of(plan.grid[0], plan.grid[1], 1), .of(plan.tg[0], 1, 1));
}

fn encodeLinearHi6(
    enc: mtl.ComputeEncoder,
    m: *const Model,
    entry: sv98.TensorEntry,
    x_buf: mtl.Buffer,
    x_off: usize,
    y_buf: mtl.Buffer,
    y_off: usize,
    rows: u32,
    s: *const Scratch,
) !void {
    try encodeRotQuant(enc, m, x_buf, x_off, entry, rows, s);
    const ts = m.slice(entry);
    const scale_sel = try sv98.scaleModeToSel(entry.tier, entry.scale_mode);
    const args: ms.GemmArgs = .{ .m = rows, .n = entry.rows, .k = entry.cols, .scale_sel = scale_sel };

    if (entry.scale_mode == .hi6_lut64_g128) {
        const plan = try ms.hi6Lut64Dispatch(rows, entry.rows, entry.cols);
        const pipe = if (rows <= 8) m.pipes.hi6_lut64_decode else m.pipes.hi6_lut64_prefill;
        enc.setPipeline(pipe);
        enc.setBuffer(s.act_i8, 0, 0);
        enc.setBuffer(s.act_sc, 0, 1);
        enc.setBuffer(ts.buf, ts.data_off, 2);
        enc.setBuffer(ts.buf, ts.scale_off, 3);
        enc.setBuffer(y_buf, y_off, 4);
        enc.setValue(args, 5);
        enc.dispatchGroups(.of(plan.grid[0], plan.grid[1], 1), .of(plan.tg[0], 1, 1));
    } else {
        const plan = try ms.hi6Dispatch(rows, entry.rows, entry.cols);
        const pipe = if (rows == 1) m.pipes.hi6_decode else m.pipes.hi6_prefill;
        enc.setPipeline(pipe);
        enc.setBuffer(s.act_i8, 0, 0);
        enc.setBuffer(s.act_sc, 0, 1);
        enc.setBuffer(ts.buf, ts.data_off, 2);
        enc.setBuffer(ts.buf, ts.scale_off, 3);
        enc.setBuffer(y_buf, y_off, 4);
        enc.setValue(args, 5);
        enc.dispatchGroups(.of(plan.grid[0], plan.grid[1], 1), .of(plan.tg[0], 1, 1));
    }
}

fn encodeMoeCpt(
    enc: mtl.ComputeEncoder,
    m: *const Model,
    entry: sv98.TensorEntry,
    x_buf: mtl.Buffer,
    x_off: usize,
    y_buf: mtl.Buffer,
    rows: u32,
    topk: u32,
    is_down: bool,
    s: *const Scratch,
) !void {
    const act_rows: u32 = if (is_down) rows * topk else rows;
    try encodeRotQuant(enc, m, x_buf, x_off, entry, act_rows, s);
    const ts = m.slice(entry);
    const erows = entry.expertRows();
    const scale_sel = try sv98.scaleModeToSel(entry.tier, entry.scale_mode);
    const plan = try ms.cptR13MoeIndexedDispatch(rows, topk, erows, entry.cols);
    enc.setPipeline(m.pipes.cpt_r13_moe_indexed);
    enc.setBuffer(s.act_i8, 0, 0);
    enc.setBuffer(s.act_sc, 0, 1);
    enc.setBuffer(ts.buf, ts.data_off, 2);
    enc.setBuffer(ts.buf, ts.scale_off, 3);
    enc.setBuffer(s.pick, 0, 4);
    enc.setBuffer(y_buf, 0, 5);
    const args: ms.MoeCptArgs = .{
        .rows = rows,
        .n = erows,
        .k = entry.cols,
        .topk = topk,
        .num_experts = entry.num_experts,
        .scale_sel = scale_sel,
        .is_down = @intFromBool(is_down),
    };
    enc.setValue(args, 6);
    enc.dispatchGroups(.of(plan.grid[0], plan.grid[1], 1), .of(plan.tg[0], 1, 1));
}

fn encodeNorm(
    enc: mtl.ComputeEncoder,
    m: *const Model,
    x_buf: mtl.Buffer,
    w_entry: sv98.TensorEntry,
    y_buf: mtl.Buffer,
    rows: u32,
    cols: u32,
    eps: f32,
) void {
    const wts = m.slice(w_entry);
    enc.setPipeline(m.pipes.rmsnorm_f32);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(wts.buf, wts.data_off, 1);
    enc.setBuffer(y_buf, 0, 2);
    const flags: u32 = @intFromBool(isBf16(w_entry));
    const args: ms.NormArgs = .{ .rows = rows, .cols = cols, .eps = eps, .flags = flags };
    enc.setValue(args, 3);
    enc.dispatchGroups(.of(1, rows, 1), .of(256, 1, 1));
}

fn encodeResNorm(
    enc: mtl.ComputeEncoder,
    m: *const Model,
    branch_buf: mtl.Buffer,
    res_buf: mtl.Buffer,
    post_w: sv98.TensorEntry,
    res_scale: sv98.TensorEntry,
    next_w: ?sv98.TensorEntry,
    shared_buf: ?mtl.Buffer,
    shared_w: ?sv98.TensorEntry,
    next_out: mtl.Buffer,
    rows: u32,
    hidden: u32,
    eps: f32,
    dummy: mtl.Buffer,
) void {
    const pts = m.slice(post_w);
    const rts = m.slice(res_scale);
    const has_shared = (shared_buf != null and shared_w != null);
    const has_next = (next_w != null);
    const per_dim = (@as(u64, res_scale.rows) * @as(u64, @max(res_scale.cols, 1))) >= hidden;

    var flags: u32 = 0;
    if (has_shared) flags |= 1;
    if (has_next) flags |= 2;
    if (isBf16(post_w)) flags |= 4;
    if (next_w) |nw| if (isBf16(nw)) {
        flags |= 8;
    };
    if (shared_w) |sw| if (isBf16(sw)) {
        flags |= 16;
    };
    if (per_dim) flags |= 32;

    enc.setPipeline(m.pipes.residual_norm_f32);
    enc.setBuffer(branch_buf, 0, 0);
    enc.setBuffer(res_buf, 0, 1);
    enc.setBuffer(pts.buf, pts.data_off, 2);
    enc.setBuffer(rts.buf, rts.data_off, 3);
    if (next_w) |nw| {
        const nts = m.slice(nw);
        enc.setBuffer(nts.buf, nts.data_off, 4);
    } else enc.setBuffer(dummy, 0, 4);
    if (has_shared) {
        const sts = m.slice(shared_w.?);
        enc.setBuffer(shared_buf.?, 0, 5);
        enc.setBuffer(sts.buf, sts.data_off, 6);
    } else {
        enc.setBuffer(dummy, 0, 5);
        enc.setBuffer(dummy, 0, 6);
    }
    enc.setBuffer(res_buf, 0, 7);
    enc.setBuffer(next_out, 0, 8);
    const args: ms.ResNormArgs = .{ .rows = rows, .hidden = hidden, .eps = eps, .flags = flags };
    enc.setValue(args, 9);
    enc.dispatchGroups(.of(1, rows, 1), .of(256, 1, 1));
}

fn encodeRelu2(enc: mtl.ComputeEncoder, m: *const Model, buf: mtl.Buffer, rows: u32, cols: u32, dummy: mtl.Buffer) void {
    enc.setPipeline(m.pipes.relu2_expert_norm);
    enc.setBuffer(buf, 0, 0);
    enc.setBuffer(dummy, 0, 1);
    enc.setBuffer(buf, 0, 2);
    const args: ms.Relu2NormArgs = .{ .rows = rows, .cols = cols, .eps = m.config.rms_norm_eps, .apply_norm = 0 };
    enc.setValue(args, 3);
    enc.dispatchGroups(.of(1, rows, 1), .of(256, 1, 1));
}

/// Encodes a full `rows`-token Ergo forward pass (writes last-row logits into `cache.logits`
/// and argmax token id(s) into `cache.argmax_out`).
/// Caller populates `s.ids[0..rows]` and `s.positions[0..rows]` before submitting.
pub fn encodeForward(
    enc: mtl.ComputeEncoder,
    m: *const Model,
    cache: *Cache,
    s: *const Scratch,
    rows: u32,
    want_logits: bool,
) !void {
    const cfg = m.config;
    const mf = m.manifest;
    const h: u32 = cfg.hidden_size;
    const nq: u32 = cfg.num_attention_heads;
    const nkv: u32 = cfg.num_key_value_heads;
    const hd: u32 = cfg.head_dim;
    const eps: f32 = cfg.rms_norm_eps;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // 1. Token embedding lookup -> resid[rows, H].
    {
        const emb = mf.tok_embeddings orelse return error.MissingEmbeddings;
        const ets = m.slice(emb);
        enc.setPipeline(m.pipes.embed_lookup);
        enc.setBuffer(ets.buf, ets.data_off, 0);
        enc.setBuffer(s.ids, 0, 1);
        enc.setBuffer(s.resid, 0, 2);
        const args: ms.EmbedArgs = .{ .rows = rows, .hidden = h, .vocab = cfg.vocab_size, .is_bf16 = @intFromBool(isBf16(emb)) };
        enc.setValue(args, 3);
        enc.dispatchGroups(.of((h + 255) / 256, rows, 1), .of(256, 1, 1));
    }

    // 2. Initial pre-attention RMSNorm -> x_norm[rows, H].
    encodeNorm(enc, m, s.resid, mf.layers[0].attn_norm.?, s.x_norm, rows, h, eps);

    // 3. 64 transformer layers (1 dense + 63 MoE; 48 local sliding-window RoPE + 16 global causal NoPE).
    for (0..cfg.num_hidden_layers) |li| {
        const l = mf.layers[li];
        const lkv = &cache.layers[li];
        const is_local = cfg.isLocalLayer(@intCast(li));
        const qkv_entry = l.wqkv.?;
        const wo_entry = l.wo.?;

        // Attention QKV projection (HI6_LUT64).
        try encodeLinearHi6(enc, m, qkv_entry, s.x_norm, 0, s.qkv, 0, rows, s);

        // Per-head QK RMSNorm + RoPE (local) / NoPE + qk_scale (global) + KV cache store.
        {
            const qn = l.q_norm.?;
            const kn = l.k_norm.?;
            const qnts = m.slice(qn);
            const knts = m.slice(kn);
            const flags: u32 = @as(u32, @intFromBool(isBf16(qn))) | (@as(u32, @intFromBool(isBf16(kn))) << 1);
            enc.setPipeline(m.pipes.qk_norm_rope_store);
            enc.setBuffer(s.qkv, 0, 0);
            enc.setBuffer(qnts.buf, qnts.data_off, 1);
            enc.setBuffer(knts.buf, knts.data_off, 2);
            enc.setBuffer(s.positions, 0, 3);
            enc.setBuffer(s.q, 0, 4);
            enc.setBuffer(lkv.k, 0, 5);
            enc.setBuffer(lkv.v, 0, 6);
            enc.setBuffer(lkv.k_scales orelse s.dummy_zero, 0, 7);
            enc.setBuffer(lkv.v_scales orelse s.dummy_zero, 0, 8);
            const args: ms.QkRopeArgs = .{
                .rows = rows,
                .n_q_heads = nq,
                .n_kv_heads = nkv,
                .head_dim = hd,
                .ring_slots = lkv.ring_slots,
                .is_local = @intFromBool(is_local),
                .kv_is_q8 = @intFromBool(cache.kv_is_q8),
                .flags = flags,
                .eps = eps,
                .rope_theta = cfg.rope_theta,
                .qk_scale = if (is_local) 1.0 else m.qk_scale_global,
            };
            enc.setValue(args, 9);
            enc.dispatchGroups(.of(nq + 2 * nkv, rows, 1), .of(32, 1, 1));
        }

        // Hybrid GQA attention (local sliding-window or global causal).
        {
            enc.setPipeline(m.pipes.gqa_attn_f32);
            enc.setBuffer(s.q, 0, 0);
            enc.setBuffer(lkv.k, 0, 1);
            enc.setBuffer(lkv.v, 0, 2);
            enc.setBuffer(lkv.k_scales orelse s.dummy_zero, 0, 3);
            enc.setBuffer(lkv.v_scales orelse s.dummy_zero, 0, 4);
            enc.setBuffer(s.positions, 0, 5);
            enc.setBuffer(s.attn_out, 0, 6);
            const args: ms.AttnArgs = .{
                .rows = rows,
                .n_q_heads = nq,
                .n_kv_heads = nkv,
                .head_dim = hd,
                .ring_slots = lkv.ring_slots,
                .window = if (is_local) cfg.sliding_window else 0,
                .kv_is_q8 = @intFromBool(cache.kv_is_q8),
                .scale_bits = attn_scale,
            };
            enc.setValue(args, 7);
            enc.dispatchGroups(.of(nq, rows, 1), .of(128, 1, 1));
        }

        // Attention output projection (HI6_LUT64).
        try encodeLinearHi6(enc, m, wo_entry, s.attn_out, 0, s.branch, 0, rows, s);

        // Post-attention norm + gated spherical residual + pre-FFN norm.
        encodeResNorm(enc, m, s.branch, s.resid, l.post_attn_norm.?, l.post_attn_res_scale.?, l.ffn_norm, null, null, s.x_norm, rows, h, eps, s.dummy_zero);

        const next_norm: ?sv98.TensorEntry = if (li + 1 < cfg.num_hidden_layers) mf.layers[li + 1].attn_norm else mf.final_norm;

        if (!cfg.isMoeLayer(@intCast(li))) {
            // Dense FFN (layer 0): HI6 up -> ReLU^2 -> HI6 down.
            const dup = l.dense_up.?;
            const ddn = l.dense_down.?;
            try encodeLinearHi6(enc, m, dup, s.x_norm, 0, s.dense_h, 0, rows, s);
            encodeRelu2(enc, m, s.dense_h, rows, dup.rows, s.dummy_zero);
            try encodeLinearHi6(enc, m, ddn, s.dense_h, 0, s.branch, 0, rows, s);
            encodeResNorm(enc, m, s.branch, s.resid, l.post_ffn_norm.?, l.post_ffn_res_scale.?, next_norm, null, null, s.x_norm, rows, h, eps, s.dummy_zero);
        } else {
            // MoE FFN (layers 1..63): routed CPT-I8 r13 experts (in sub-batches <= s.moe_rows) + HI6 shared expert.
            const gate = l.router_gate.?;
            const gts = m.slice(gate);
            const gate_k_major = (gate.rows == h and gate.cols == cfg.num_experts);
            const moe_up = l.moe_up.?;
            const moe_dn = l.moe_down.?;
            const exp_norm = l.expert_out_norm;

            var r0: u32 = 0;
            while (r0 < rows) {
                const sub_r = @min(s.moe_rows, rows - r0);
                const x_off = @as(usize, r0) * h * 4;
                const b_off = @as(usize, r0) * h * 4;

                // Router logits (lossless BF16).
                enc.setPipeline(m.pipes.bf16_matvec);
                enc.setBuffer(s.x_norm, x_off, 0);
                enc.setBuffer(gts.buf, gts.data_off, 1);
                enc.setBuffer(s.router_logits, 0, 2);
                const b_args: ms.Bf16Args = .{ .m = sub_r, .n = cfg.num_experts, .k = h, .flags = @intFromBool(gate_k_major) };
                enc.setValue(b_args, 3);
                enc.dispatchGroups(.of((cfg.num_experts + 7) / 8, sub_r, 1), .of(128, 1, 1));

                // Sigmoid + router_bias top-k selection.
                enc.setPipeline(m.pipes.sigmoid_topk_router);
                enc.setBuffer(s.router_logits, 0, 0);
                var r_flags: u32 = 4; // round routed weights to BF16 (matching ergo_round.routerWeight)
                if (l.router_bias) |rb| {
                    const rbts = m.slice(rb);
                    enc.setBuffer(rbts.buf, rbts.data_off, 1);
                    r_flags |= 1;
                    if (isBf16(rb)) r_flags |= 2;
                } else enc.setBuffer(s.dummy_zero, 0, 1);
                enc.setBuffer(s.pick, 0, 2);
                enc.setBuffer(s.wts, 0, 3);
                const r_args: ms.RouterArgs = .{
                    .rows = sub_r,
                    .num_experts = cfg.num_experts,
                    .top_k = cfg.top_k,
                    .flags = r_flags,
                    .routed_scaling_factor = cfg.routed_scaling_factor,
                };
                enc.setValue(r_args, 4);
                enc.dispatchGroups(.of(sub_r, 1, 1), .of(32, 1, 1));

                // Routed experts: up -> ReLU^2 -> down.
                try encodeMoeCpt(enc, m, moe_up, s.x_norm, x_off, s.moe_up, sub_r, cfg.top_k, false, s);
                encodeRelu2(enc, m, s.moe_up, sub_r * cfg.top_k, cfg.moe_intermediate_size, s.dummy_zero);
                try encodeMoeCpt(enc, m, moe_dn, s.moe_up, 0, s.moe_dn, sub_r, cfg.top_k, true, s);

                // Per-expert output RMSNorm + weighted top-k sum -> branch[r0..r0+sub_r].
                enc.setPipeline(m.pipes.expert_rmsnorm_sum_f32);
                enc.setBuffer(s.moe_dn, 0, 0);
                var e_flags: u32 = 4; // BF16 rounding after expert norm (matches ergo.cu)
                if (exp_norm) |en| {
                    const ents = m.slice(en);
                    enc.setBuffer(ents.buf, ents.data_off, 1);
                    const per_exp = (en.rows == cfg.num_experts and en.cols == h) or (en.rows == cfg.num_experts * h);
                    if (per_exp) e_flags |= 1;
                    if (isBf16(en)) e_flags |= 2;
                } else enc.setBuffer(s.dummy_zero, 0, 1);
                enc.setBuffer(s.pick, 0, 2);
                enc.setBuffer(s.wts, 0, 3);
                enc.setBuffer(s.branch, b_off, 4);
                const e_args: ms.ExpertSumArgs = .{
                    .rows = sub_r,
                    .dims = h,
                    .num_experts = cfg.num_experts,
                    .top_k = cfg.top_k,
                    .eps = eps,
                    .flags = e_flags,
                };
                enc.setValue(e_args, 5);
                enc.dispatchGroups(.of(sub_r, 1, 1), .of(256, 1, 1));
                r0 += sub_r;
            }

            // Shared expert (optional in minimal synthetic packs, always present in real Ergo-SiOQ-3.4bpw-nax).
            const has_shared = (l.shared_up != null and l.shared_down != null);
            if (has_shared) {
                const sup = l.shared_up.?;
                const sdn = l.shared_down.?;
                try encodeLinearHi6(enc, m, sup, s.x_norm, 0, s.dense_h, 0, rows, s);
                encodeRelu2(enc, m, s.dense_h, rows, sup.rows, s.dummy_zero);
                try encodeLinearHi6(enc, m, sdn, s.dense_h, 0, s.shared_out, 0, rows, s);
            }

            // Post-FFN norm (with optional shared expert norm+add) + gated spherical residual + next attn_norm/final_norm.
            encodeResNorm(
                enc,
                m,
                s.branch,
                s.resid,
                l.post_ffn_norm.?,
                l.post_ffn_res_scale.?,
                next_norm,
                if (has_shared) s.shared_out else null,
                if (has_shared) (l.shared_out_norm orelse l.post_ffn_norm) else null,
                s.x_norm,
                rows,
                h,
                eps,
                s.dummy_zero,
            );
        }
    }

    // 4. LM head + deterministic argmax (last row only during prefill, or all rows during decode <= window_rows).
    if (want_logits) {
        const head = mf.lm_head orelse return error.MissingLmHead;
        const last_off = @as(usize, rows - 1) * h * 4;
        try encodeLinearHi6(enc, m, head, s.x_norm, last_off, cache.logits, 0, 1, s);

        enc.setPipeline(m.pipes.argmax_f32);
        enc.setBuffer(cache.logits, 0, 0);
        enc.setBuffer(cache.argmax_out, 0, 1);
        const a_args: ms.ArgmaxArgs = .{ .rows = 1, .vocab = cfg.vocab_size };
        enc.setValue(a_args, 2);
        enc.dispatchGroups(.of(1, 1, 1), .of(256, 1, 1));
    }
}
