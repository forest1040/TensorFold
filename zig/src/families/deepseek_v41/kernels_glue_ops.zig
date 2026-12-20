//! DeepSeek-V4.1 glue launches: the window's and the prefill segment's torch glue as kernels_ops.Ops methods.

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");

const Ops = ops.Ops;
const glue = ops.glue;
const pfglue = ops.pfglue;

pub fn glueGo(o: Ops, kind: glue.Kind, n: u64, args: *cuda.Args) !void {
    try o.go(o.f.glue[@backingInt(kind)], .{ glue.grid(n), 1, 1 }, 256, 0, null, args);
}

/// Embedding send: rows [n, D] bf16 = embed[ids - vocab_lo] when in this rank's slice [0, V), else +0.
pub fn embedSend(o: Ops, ids: u64, n: usize, embed: u64, vocab_lo: i64, V: usize, D: usize, rows: u64) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(ids);
    a.add(@as(c_int, @intCast(n)));
    a.add(embed);
    a.add(vocab_lo);
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(D)));
    a.add(rows);
    try o.glueGo(.embed_send, @as(u64, n) * D, &a);
}

/// Embedding sum: recv [W, n, D] bf16 -> out [n, 4 D] bf16 (fp32 adds in rank order, one rounding).
pub fn embedSum(o: Ops, recv: u64, W: usize, n: usize, D: usize, out: u64) !void {
    if (n == 0) return;
    if (W < 1) return error.Shape;
    var a: cuda.Args = .{};
    a.add(recv);
    for ([_]usize{ W, n, D }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(out);
    try o.glueGo(.embed_sum, @as(u64, n) * D, &a);
}

/// y bf16 = x.to(bf16) over n elements (the MoE partial into the exchange).
pub fn castBf16(o: Ops, x: u64, y: u64, n: usize) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(n)));
    try o.glueGo(.cast_bf16, n, &a);
}

/// pick.kit_weights: y = x.to(fp16).to(fp32) over n elements (y may be x).
pub fn kitWeights(o: Ops, x: u64, y: u64, n: usize) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(n)));
    try o.glueGo(.kit_weights, n, &a);
}

/// pick.kit_logits in place: x = x.to(bf16).to(fp32) over n elements.
pub fn kitLogits(o: Ops, x: u64, n: usize) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(n)));
    try o.glueGo(.kit_logits, n, &a);
}

/// Win.make's tensors: pos int32 [1] = start, pos64 int64 [n] = start + i, lo int32 [n] = 0.
pub fn positions(o: Ops, start: i32, n: usize, pos: u64, pos64: u64, lo: u64) !void {
    var a: cuda.Args = .{};
    a.add(start);
    a.add(@as(c_int, @intCast(n)));
    a.add(pos);
    a.add(pos64);
    a.add(lo);
    try o.go(o.f.glue[@backingInt(glue.Kind.positions)], .{ (@max(n, 1) + 255) / 256, 1, 1 }, 256, 0, null, &a);
}

/// DSpark's candidates (glue.cu ds_cands): each row's best k as packed [rows][2 k] fp32 (values, then ids).
pub fn dsCandidates(o: Ops, lg: u64, ld: usize, rows: usize, V: usize, k: usize, id0: u32, out: u64) !void {
    const f = o.f.ds_cands orelse return error.Unsupported;
    if (k < 1 or k > glue.ds_cands_max or V < 1) return error.Shape;
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(lg);
    a.add(@as(i64, @intCast(ld)));
    a.add(@as(i32, @intCast(V)));
    a.add(@as(i32, @intCast(k)));
    a.add(@as(i32, @intCast(id0)));
    a.add(out);
    try o.go(f, .{ rows, 1, 1 }, 1024, 0, null, &a);
}

/// Parallel 2-stage DSpark candidates (parts=8 -> 40 CTAs at C=1, bit-identical to dsCandidates).
pub fn dsCandidatesFast(o: Ops, lg: u64, ld: usize, rows: usize, V: usize, k: usize, id0: u32, scratch: u64, out: u64) !void {
    const fp = o.f.ds_cands_part orelse return dsCandidates(o, lg, ld, rows, V, k, id0, out);
    const fm = o.f.ds_cands_merge orelse return dsCandidates(o, lg, ld, rows, V, k, id0, out);
    if (k < 1 or k > glue.ds_cands_max or V < 1) return error.Shape;
    if (rows == 0) return;
    const parts: usize = 8;
    if (V < 4096 or parts * k > 1024 or scratch == 0) return dsCandidates(o, lg, ld, rows, V, k, id0, out);
    var a1: cuda.Args = .{};
    a1.add(lg);
    a1.add(@as(i64, @intCast(ld)));
    a1.add(@as(i32, @intCast(V)));
    a1.add(@as(i32, @intCast(k)));
    a1.add(@as(i32, @intCast(parts)));
    a1.add(scratch);
    try o.go(fp, .{ parts, rows, 1 }, 256, 0, null, &a1);
    var a2: cuda.Args = .{};
    a2.add(lg);
    a2.add(@as(i64, @intCast(ld)));
    a2.add(@as(i32, @intCast(V)));
    a2.add(@as(i32, @intCast(k)));
    a2.add(@as(i32, @intCast(id0)));
    a2.add(@as(i32, @intCast(parts)));
    a2.add(scratch);
    a2.add(out);
    try o.go(fm, .{ rows, 1, 1 }, 512, 0, null, &a2);
}

/// Full-vocab Markov scoring for step step_i across S <= 4 slots (0048/0049 FULL3/FULL5).
pub fn dsMarkovScoresFull(o: Ops, lg: u64, ld: usize, V: usize, id0: u32, n_slots: usize, width: usize, step_i: usize, vocab: u32, row_ids: u64, prev_toks: u64, w1: u64, w2: u64, markov_rank: u32, alpha: f32, beta: f32, out_scores: u64) !void {
    const f = o.f.ds_markov_scores_full orelse return error.NoMarkovFull;
    if (n_slots == 0 or n_slots > 4 or V == 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(lg);
    a.add(@as(i64, @intCast(ld)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(id0)));
    a.add(@as(c_int, @intCast(n_slots)));
    a.add(@as(c_int, @intCast(width)));
    a.add(@as(c_int, @intCast(step_i)));
    a.add(@as(c_int, @intCast(vocab)));
    a.add(row_ids);
    a.add(prev_toks);
    a.add(w1);
    a.add(w2);
    a.add(@as(c_int, @intCast(markov_rank)));
    a.add(alpha);
    a.add(beta);
    a.add(out_scores);
    try o.go(f, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// One-time rank-local packer: BF16 W2 -> E4M3 q[V, R_mk] + UE8M0 scales[(V+31)/32, R_mk/32] (0070).
pub fn dsMarkovPackFp8(o: Ops, w2: u64, id0: u32, V: usize, vocab: u32, markov_rank: u32, out_q: u64, out_s: u64) !void {
    const f = o.f.ds_markov_pack_fp8 orelse return error.NoMarkovFp8;
    if (V == 0 or markov_rank == 0 or (markov_rank & 31) != 0) return error.Shape;
    const n_vblk = (V + 31) / 32;
    const n_kblk = @as(usize, markov_rank) / 32;
    const n_blks = n_vblk * n_kblk;
    var a: cuda.Args = .{};
    a.add(w2);
    a.add(@as(c_int, @intCast(id0)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(vocab)));
    a.add(@as(c_int, @intCast(markov_rank)));
    a.add(out_q);
    a.add(out_s);
    try o.go(f, .{ (n_blks + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// FP8 E4M3+UE8M0 full-vocab Markov scoring for step step_i across S <= 4 slots (0070).
pub fn dsMarkovScoresFullFp8(o: Ops, lg: u64, ld: usize, V: usize, id0: u32, n_slots: usize, width: usize, logit_width: usize, step_i: usize, vocab: u32, row_ids: u64, prev_toks: u64, w1: u64, w2_q: u64, w2_s: u64, markov_rank: u32, alpha: f32, beta: f32, out_scores: u64) !void {
    const f = o.f.ds_markov_scores_full_fp8 orelse return error.NoMarkovFp8;
    if (n_slots == 0 or n_slots > 4 or V == 0 or logit_width == 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(lg);
    a.add(@as(i64, @intCast(ld)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(id0)));
    a.add(@as(c_int, @intCast(n_slots)));
    a.add(@as(c_int, @intCast(width)));
    a.add(@as(c_int, @intCast(logit_width)));
    a.add(@as(c_int, @intCast(step_i)));
    a.add(@as(c_int, @intCast(vocab)));
    a.add(row_ids);
    a.add(prev_toks);
    a.add(w1);
    a.add(w2_q);
    a.add(w2_s);
    a.add(@as(c_int, @intCast(markov_rank)));
    a.add(alpha);
    a.add(beta);
    a.add(out_scores);
    try o.go(f, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: One-time rank-local Q4_M256 Markov W2 packer (66.2 -> 16.3 MiB total, 100% L2-resident on GB10).
pub fn dsMarkovPackQ4M256(o: Ops, w2: u64, id0: u32, V: usize, vocab: u32, markov_rank: u32, out_q: u64, out_sm: u64) !void {
    const f = o.f.ds_markov_pack_q4_m256 orelse return error.Unsupported;
    if (V == 0 or markov_rank != 256) return error.Shape;
    var a: cuda.Args = .{};
    a.add(w2);
    a.add(@as(c_int, @intCast(id0)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(vocab)));
    a.add(@as(c_int, @intCast(markov_rank)));
    a.add(out_q);
    a.add(out_sm);
    try o.go(f, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: L2-resident Q4_M256 full-vocab Markov scoring + single-launch folded confidence hop.
pub fn dsMarkovScoresFullQ4M256(
    o: Ops,
    lg: u64,
    ld: usize,
    V: usize,
    id0: u32,
    n_slots: usize,
    width: usize,
    logit_width: usize,
    step_i: usize,
    vocab: u32,
    row_ids: u64,
    prev_toks: u64,
    w1: u64,
    w2_q4: u64,
    w2_sm: u64,
    markov_rank: u32,
    alpha: f32,
    beta: f32,
    hid: u64,
    cw: u64,
    dim: usize,
    out_scores: u64,
    out_conf: u64,
) !void {
    const f = o.f.ds_markov_scores_full_q4_m256 orelse return error.Unsupported;
    if (n_slots == 0 or n_slots > 4 or V == 0 or logit_width == 0 or markov_rank != 256) return error.Shape;
    var a: cuda.Args = .{};
    a.add(lg);
    a.add(@as(i64, @intCast(ld)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(id0)));
    a.add(@as(c_int, @intCast(n_slots)));
    a.add(@as(c_int, @intCast(width)));
    a.add(@as(c_int, @intCast(logit_width)));
    a.add(@as(c_int, @intCast(step_i)));
    a.add(@as(c_int, @intCast(vocab)));
    a.add(row_ids);
    a.add(prev_toks);
    a.add(w1);
    a.add(w2_q4);
    a.add(w2_sm);
    a.add(@as(c_int, @intCast(markov_rank)));
    a.add(alpha);
    a.add(beta);
    a.add(hid);
    a.add(cw);
    a.add(@as(c_int, @intCast(dim)));
    a.add(out_scores);
    a.add(out_conf);
    try o.go(f, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: TP2 dspark_dist_topk Stage 1 — pack local topk(k_dist <= 4096) as u32 (f16_order_key, ~local_id).
pub fn dsDistTopKPack(o: Ops, lg: u64, ld: usize, rows: usize, V: usize, k_dist: usize, out_packed: u64) !void {
    const f = o.f.ds_dist_topk_pack orelse return error.Unsupported;
    if (rows == 0 or V == 0 or V > 65536 or k_dist == 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(lg);
    a.add(@as(i64, @intCast(ld)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(k_dist)));
    a.add(out_packed);
    try o.go(f, .{ rows, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: TP2 dspark_dist_topk Stage 2 — merge W gathered packed u32 slices -> packed [rows][2 * out_k] f32.
pub fn dsDistTopKMerge(o: Ops, gathered: u64, world: usize, rows: usize, k_dist: usize, vocab_lo_stride: usize, out_k: usize, out_cands: u64) !void {
    const f = o.f.ds_dist_topk_merge orelse return error.Unsupported;
    if (world == 0 or rows == 0 or k_dist == 0 or out_k == 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(gathered);
    a.add(@as(c_int, @intCast(world)));
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(k_dist)));
    a.add(@as(c_int, @intCast(vocab_lo_stride)));
    a.add(@as(c_int, @intCast(out_k)));
    a.add(out_cands);
    try o.go(f, .{ rows, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: One-time BF16 -> per-32 INT8 shadow + Cauchy-Schwarz c_r packer for certified zero-KLD lm_head.
pub fn headPackI8Cs(o: Ops, w_bf16: u64, V: usize, D: usize, out_q: u64, out_s: u64, out_c: u64) !void {
    const f = o.f.head_pack_i8_cs orelse return error.Unsupported;
    if (V == 0 or D == 0 or (D & 31) != 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(w_bf16);
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(D)));
    a.add(out_q);
    a.add(out_s);
    a.add(out_c);
    try o.go(f, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: Certified zero-KLD target lm_head Stage 1 (INT8 shadow dot products).
pub fn headI8Screen(o: Ops, x_bf16: u64, q_i8: u64, s_f32: u64, y_f32: u64, rows: usize, V: usize, D: usize) !void {
    const f = o.f.head_i8_screen orelse return error.Unsupported;
    if (rows == 0 or V == 0 or D == 0 or (D & 31) != 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(x_bf16);
    a.add(q_i8);
    a.add(s_f32);
    a.add(y_f32);
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(D)));
    try o.go(f, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: Certified zero-KLD target lm_head Stage 2 (Cauchy-Schwarz pruner + exact BF16 fixed split-K rescore).
pub fn headCsRescore(o: Ops, x_bf16: u64, w_bf16: u64, c_bounds: u64, y_f32: u64, rows: usize, V: usize, D: usize, top_k: usize, max_survivors: usize) !void {
    const f = o.f.head_cs_rescore orelse return error.Unsupported;
    if (rows == 0 or V == 0 or D == 0 or top_k == 0 or top_k > 64) return error.Shape;
    var a: cuda.Args = .{};
    a.add(x_bf16);
    a.add(w_bf16);
    a.add(c_bounds);
    a.add(y_f32);
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(D)));
    a.add(@as(c_int, @intCast(top_k)));
    a.add(@as(c_int, @intCast(max_survivors)));
    try o.go(f, .{ rows, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: One-time Q2_S64 packer for draft head screening (~165 MiB codes vs 662 MiB FP8).
pub fn q2S64Pack(o: Ops, w_bf16: u64, V: usize, D: usize, out_codes: u64, out_scales: u64) !void {
    const f = o.f.q2_s64_pack orelse return error.Unsupported;
    if (V == 0 or D == 0 or (D & 63) != 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(w_bf16);
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(D)));
    a.add(out_codes);
    a.add(out_scales);
    try o.go(f, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: Q2_S64 draft-head screen -> approximate logits[rows, V].
pub fn q2S64HeadScreen(o: Ops, x_bf16: u64, w_q2: u64, s_f16: u64, y_f32: u64, rows: usize, V: usize, D: usize) !void {
    const f = o.f.q2_s64_head_screen orelse return error.Unsupported;
    if (rows == 0 or V == 0 or D == 0 or (D & 63) != 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(x_bf16);
    a.add(w_q2);
    a.add(s_f16);
    a.add(y_f32);
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(D)));
    try o.go(f, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// Wave 1 P2: Exact BF16 top-128 target rerank over screened logits[rows, V].
pub fn bf16HeadRerankTop128(o: Ops, x_bf16: u64, w_bf16: u64, y_f32: u64, rows: usize, V: usize, D: usize) !void {
    const f = o.f.bf16_head_rerank_top128 orelse return error.Unsupported;
    if (rows == 0 or V == 0 or D == 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(x_bf16);
    a.add(w_bf16);
    a.add(y_f32);
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(V)));
    a.add(@as(c_int, @intCast(D)));
    try o.go(f, .{ rows, 1, 1 }, 256, 0, null, &a);
}

/// Parallel 2-stage DSpark candidates with Pos-0 Markov rescue (union or full-vocab) + wide tail packing (0041 + 0044).
pub fn dsCandidatesFastMarkov(o: Ops, lg: u64, ld: usize, rows: usize, V: usize, k: usize, id0: u32, parts: usize, scratch: u64, out: u64, row_ids: u64, width: usize, vocab: u32, w1: u64, w2: u64, markov_rank: u32, alpha: f32, beta: f32, anchor_mode: u8, anchor_scores: u64, tail_k: usize, tail_out: u64) !void {
    return dsCandidatesFastMarkovImpl(o, lg, ld, rows, V, k, id0, parts, scratch, out, row_ids, width, vocab, w1, w2, 0, 0, markov_rank, alpha, beta, anchor_mode, anchor_scores, tail_k, tail_out);
}

/// P2 Q4_M256 L2-resident variant of `dsCandidatesFastMarkov` (activates cleanly under `TF_DSV41_TREE=2` + `EMC=1`).
pub fn dsCandidatesFastMarkovQ4(o: Ops, lg: u64, ld: usize, rows: usize, V: usize, k: usize, id0: u32, parts: usize, scratch: u64, out: u64, row_ids: u64, width: usize, vocab: u32, w1: u64, w2_bf16: u64, w2_q4: u64, w2_sm: u64, markov_rank: u32, alpha: f32, beta: f32, anchor_mode: u8, anchor_scores: u64, tail_k: usize, tail_out: u64) !void {
    return dsCandidatesFastMarkovImpl(o, lg, ld, rows, V, k, id0, parts, scratch, out, row_ids, width, vocab, w1, w2_bf16, w2_q4, w2_sm, markov_rank, alpha, beta, anchor_mode, anchor_scores, tail_k, tail_out);
}

fn dsCandidatesFastMarkovImpl(o: Ops, lg: u64, ld: usize, rows: usize, V: usize, k: usize, id0: u32, parts: usize, scratch: u64, out: u64, row_ids: u64, width: usize, vocab: u32, w1: u64, w2: u64, w2_q4: u64, w2_sm: u64, markov_rank: u32, alpha: f32, beta: f32, anchor_mode: u8, anchor_scores: u64, tail_k: usize, tail_out: u64) !void {
    const fp = o.f.ds_cands_part orelse return dsCandidatesFast(o, lg, ld, rows, V, k, id0, scratch, out);
    const fm = o.f.ds_cands_merge_markov orelse return dsCandidatesFast(o, lg, ld, rows, V, k, id0, scratch, out);
    if (k < 1 or k > glue.ds_cands_max or V < 1) return error.Shape;
    if (rows == 0) return;
    if (V < 4096 or parts == 0 or parts * k > 2048 or scratch == 0) return dsCandidatesFast(o, lg, ld, rows, V, k, id0, scratch, out);
    const n_slots: usize = if (width > 0) (rows / width) else 0;
    const use_q4_anc = (w2_q4 != 0 and w2_sm != 0 and markov_rank == 256 and o.f.ds_markov_anchor_scores_q4_m256 != null);
    const use_full = (anchor_mode == 2 and anchor_scores != 0 and width > 0 and n_slots > 0 and n_slots <= 16 and
        (use_q4_anc or o.f.ds_markov_anchor_scores != null) and o.f.ds_cands_part_anchor != null and row_ids != 0 and w1 != 0 and (use_q4_anc or w2 != 0));
    if (use_full) {
        var a0: cuda.Args = .{};
        a0.add(lg);
        a0.add(@as(i64, @intCast(ld)));
        a0.add(@as(c_int, @intCast(V)));
        a0.add(@as(c_int, @intCast(id0)));
        a0.add(row_ids);
        a0.add(@as(c_int, @intCast(width)));
        a0.add(@as(c_int, @intCast(n_slots)));
        a0.add(@as(c_int, @intCast(vocab)));
        a0.add(w1);
        if (use_q4_anc) {
            a0.add(w2_q4);
            a0.add(w2_sm);
        } else {
            a0.add(w2);
        }
        a0.add(@as(c_int, @intCast(markov_rank)));
        a0.add(alpha);
        a0.add(beta);
        a0.add(anchor_scores);
        try o.go(if (use_q4_anc) o.f.ds_markov_anchor_scores_q4_m256.? else o.f.ds_markov_anchor_scores.?, .{ (V + 7) / 8, 1, 1 }, 256, 0, null, &a0);

        var a1: cuda.Args = .{};
        a1.add(lg);
        a1.add(@as(i64, @intCast(ld)));
        a1.add(@as(c_int, @intCast(V)));
        a1.add(@as(c_int, @intCast(k)));
        a1.add(@as(c_int, @intCast(parts)));
        a1.add(@as(c_int, @intCast(width)));
        a1.add(anchor_scores);
        a1.add(scratch);
        try o.go(o.f.ds_cands_part_anchor.?, .{ parts, rows, 1 }, 256, 0, null, &a1);
    } else {
        var a1: cuda.Args = .{};
        a1.add(lg);
        a1.add(@as(i64, @intCast(ld)));
        a1.add(@as(c_int, @intCast(V)));
        a1.add(@as(c_int, @intCast(k)));
        a1.add(@as(c_int, @intCast(parts)));
        a1.add(scratch);
        try o.go(fp, .{ parts, rows, 1 }, 256, 0, null, &a1);
    }
    const skip_mk: c_int = if (use_full or anchor_mode == 0) 1 else 0;
    var a2: cuda.Args = .{};
    a2.add(lg);
    a2.add(@as(i64, @intCast(ld)));
    a2.add(@as(c_int, @intCast(V)));
    a2.add(@as(c_int, @intCast(k)));
    a2.add(@as(c_int, @intCast(id0)));
    a2.add(@as(c_int, @intCast(parts)));
    a2.add(scratch);
    a2.add(out);
    a2.add(row_ids);
    a2.add(@as(c_int, @intCast(width)));
    a2.add(@as(c_int, @intCast(vocab)));
    a2.add(w1);
    a2.add(w2);
    a2.add(@as(c_int, @intCast(markov_rank)));
    a2.add(alpha);
    a2.add(beta);
    a2.add(skip_mk);
    a2.add(@as(c_int, @intCast(tail_k)));
    a2.add(tail_out);
    try o.go(fm, .{ rows, 1, 1 }, 512, 0, null, &a2);
}

/// DSpark's one-slot statics from the device pick `pick` into "w.ds.i64" / "w.ds.i32" at offsets `off`.
pub fn dsStage(o: Ops, pick: u64, nw: usize, s64: u64, s32: u64, n: usize, W: usize, ring: usize, valid: u64, noise: u32, off: [6]i64) !void {
    const f = o.f.ds_stage orelse return error.Unsupported;
    var a: cuda.Args = .{};
    a.add(pick);
    a.add(@as(i32, @intCast(nw)));
    a.add(s64);
    a.add(s32);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intCast(W)));
    a.add(@as(i32, @intCast(ring)));
    a.add(@as(i64, @intCast(valid)));
    a.add(@as(i32, @intCast(noise)));
    for (off) |x| a.add(@as(i32, @intCast(x)));
    try o.go(f, .{ 1, 1, 1 }, 256, 0, null, &a);
}

/// A row window's slots' (accepted, bonus, next position) into `acc` [k][3] from `picks`, `ids` and `segs`.
pub fn dsAcceptRows(o: Ops, picks: u64, ids: u64, segs: u64, k: usize, acc: u64) !void {
    const f = o.f.ds_accept_rows orelse return error.Unsupported;
    if (k < 1 or k > 32) return error.Shape;
    var a: cuda.Args = .{};
    a.add(picks);
    a.add(ids);
    a.add(segs);
    a.add(@as(i32, @intCast(k)));
    a.add(acc);
    try o.go(f, .{ 1, 1, 1 }, 32, 0, null, &a);
}

/// A several-slot pass's position-dependent statics for `g` members `mem` [g][3], from acc's bonus and position.
pub fn dsStageRows(o: Ops, acc: u64, mem: u64, g: usize, s64: u64, s32: u64, n: usize, W: usize, ring: usize, noise: u32, off: [6]i64) !void {
    const f = o.f.ds_stage_rows orelse return error.Unsupported;
    var a: cuda.Args = .{};
    a.add(acc);
    a.add(mem);
    a.add(@as(i32, @intCast(g)));
    a.add(s64);
    a.add(s32);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intCast(W)));
    a.add(@as(i32, @intCast(ring)));
    a.add(@as(i32, @intCast(noise)));
    for (off) |x| a.add(@as(i32, @intCast(x)));
    try o.go(f, .{ 1, 1, 1 }, 256, 0, null, &a);
}

/// vsample.choose over gathered candidates `g` for `n` rows: tokens into `out` int64 [n] (-1: a nucleus row).
pub fn vsChoose(o: Ops, g: u64, W: usize, n: usize, k: usize, count: usize, seed: u64, pos0: u64, top_k: u32, temp: f64, top_p: f64, min_p: f64, out: u64) !void {
    const f = o.f.vs_choose orelse return error.Unsupported;
    if (W * k > glue.vs_max or n == 0) return error.Shape;
    var a: cuda.Args = .{};
    a.add(g);
    a.add(@as(i32, @intCast(W)));
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intCast(k)));
    a.add(@as(i32, @intCast(count)));
    a.add(seed);
    a.add(@as(i64, @bitCast(pos0))); // the kernel draws at pos0 + r in int64: a pos0 below 0 (a row-shifted start) wraps back
    a.add(@as(i32, @intCast(top_k)));
    a.add(temp);
    a.add(top_p);
    a.add(min_p);
    a.add(out);
    try o.go(f, .{ n, 1, 1 }, 256, 0, null, &a);
}

/// Vision row fill on rank 0 (0074).
pub fn visionFill(o: Ops, ids: u64, n: usize, vbase: i64, src_rows: u64, n_src: usize, D: usize, dst_rows: u64) !void {
    const f = o.f.vision_fill orelse return error.NoVisionKernel;
    if (n == 0 or n_src == 0 or (D & 7) != 0) return;
    var a: cuda.Args = .{};
    a.add(ids);
    a.add(@as(c_int, @intCast(n)));
    a.add(vbase);
    a.add(src_rows);
    a.add(@as(c_int, @intCast(n_src)));
    a.add(@as(c_int, @intCast(D)));
    a.add(dst_rows);
    try o.go(f, .{ n, 1, 1 }, 256, 0, null, &a);
}

/// Engram image keep mask (0074).
pub fn imageKeep(o: Ops, ids: u64, n: usize, vbase: i64, keep: u64) !void {
    const f = o.f.image_keep orelse return error.NoVisionKernel;
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(ids);
    a.add(@as(c_int, @intCast(n)));
    a.add(vbase);
    a.add(keep);
    try o.go(f, .{ (n + 255) / 256, 1, 1 }, 256, 0, null, &a);
}

/// MoE bias_vl row split (0074).
pub fn imageSplit(o: Ops, x: u64, map: u64, n: usize, D: usize, xi: u64, xt: u64) !void {
    const f = o.f.image_split orelse return error.NoVisionKernel;
    if (n == 0 or (D & 7) != 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(map);
    a.add(@as(c_int, @intCast(n)));
    a.add(@as(c_int, @intCast(D)));
    a.add(xi);
    a.add(xt);
    try o.go(f, .{ n, 1, 1 }, 256, 0, null, &a);
}

/// MoE bias_vl row merge (0074).
pub fn imageMerge(o: Ops, pi: u64, pt: u64, map: u64, n: usize, D: usize, out: u64) !void {
    const f = o.f.image_merge orelse return error.NoVisionKernel;
    if (n == 0 or (D & 7) != 0) return;
    var a: cuda.Args = .{};
    a.add(pi);
    a.add(pt);
    a.add(map);
    a.add(@as(c_int, @intCast(n)));
    a.add(@as(c_int, @intCast(D)));
    a.add(out);
    try o.go(f, .{ n, 1, 1 }, 256, 0, null, &a);
}

/// Runtime PEFT LoRA stage A: H[R, rank] = X[R, K] @ A[rank, K]^T (Phase C).
pub fn loraA(o: Ops, x: u64, a_mat: u64, h: u64, K: usize, R: usize, rank: usize, row_mask: u64) !void {
    const f = o.f.lora_a orelse return error.NoLoraKernel;
    if (R == 0 or rank == 0 or row_mask == 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(a_mat);
    a.add(h);
    a.add(@as(c_int, @intCast(K)));
    a.add(@as(c_int, @intCast(R)));
    a.add(@as(c_int, @intCast(rank)));
    a.add(row_mask);
    try o.go(f, .{ (rank + 3) / 4, R, 1 }, 128, 0, null, &a);
}

/// Runtime PEFT LoRA stage B (BF16): Y[R, N] += scale * H[R, rank] @ B[rank, N] (Phase C).
pub fn loraBAddBf16(o: Ops, h: u64, b_mat: u64, y: u64, N: usize, R: usize, rank: usize, scale: f32, row_mask: u64) !void {
    const f = o.f.lora_b_bf16 orelse return error.NoLoraKernel;
    if (R == 0 or rank == 0 or N == 0 or row_mask == 0) return;
    var a: cuda.Args = .{};
    a.add(h);
    a.add(b_mat);
    a.add(y);
    a.add(@as(c_int, @intCast(N)));
    a.add(@as(c_int, @intCast(R)));
    a.add(@as(c_int, @intCast(rank)));
    a.add(scale);
    a.add(row_mask);
    try o.go(f, .{ ((N >> 2) + 255) / 256, R, 1 }, 256, 0, null, &a);
}

/// Runtime PEFT LoRA stage B (F32): Y[R, N] += scale * H[R, rank] @ B[rank, N] (Phase C).
pub fn loraBAddF32(o: Ops, h: u64, b_mat: u64, y: u64, N: usize, R: usize, rank: usize, scale: f32, row_mask: u64) !void {
    const f = o.f.lora_b_f32 orelse return error.NoLoraKernel;
    if (R == 0 or rank == 0 or N == 0 or row_mask == 0) return;
    var a: cuda.Args = .{};
    a.add(h);
    a.add(b_mat);
    a.add(y);
    a.add(@as(c_int, @intCast(N)));
    a.add(@as(c_int, @intCast(R)));
    a.add(@as(c_int, @intCast(rank)));
    a.add(scale);
    a.add(row_mask);
    try o.go(f, .{ ((N >> 2) + 255) / 256, R, 1 }, 256, 0, null, &a);
}

/// P13 graph-captured LoRA Stage A (BF16 X): reads fixed device `entries4` + `meta` (0 graph breaks).
pub fn loraAGraph(o: Ops, x: u64, entries4: u64, h: u64, meta: u64, K: usize, R: usize, rank_stride: usize, row_offset: usize) !void {
    const f = o.f.lora_a_graph orelse return error.NoLoraKernel;
    if (R == 0 or rank_stride == 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(entries4);
    a.add(h);
    a.add(meta);
    a.add(@as(c_int, @intCast(K)));
    a.add(@as(c_int, @intCast(R)));
    a.add(@as(c_int, @intCast(rank_stride)));
    a.add(@as(c_int, @intCast(row_offset)));
    try o.go(f, .{ (rank_stride + 3) / 4, R, 1 }, 128, 0, null, &a);
}

/// P13 graph-captured LoRA Stage A (FP8 E4M3 + UE8M0 X): used for shared_w2 without extra BF16 buffer.
pub fn loraAFp8Graph(o: Ops, x_codes: u64, x_scales: u64, entries4: u64, h: u64, meta: u64, K: usize, R: usize, rank_stride: usize, row_offset: usize) !void {
    const f = o.f.lora_a_fp8_graph orelse return error.NoLoraKernel;
    if (R == 0 or rank_stride == 0) return;
    var a: cuda.Args = .{};
    a.add(x_codes);
    a.add(x_scales);
    a.add(entries4);
    a.add(h);
    a.add(meta);
    a.add(@as(c_int, @intCast(K)));
    a.add(@as(c_int, @intCast(R)));
    a.add(@as(c_int, @intCast(rank_stride)));
    a.add(@as(c_int, @intCast(row_offset)));
    try o.go(f, .{ (rank_stride + 3) / 4, R, 1 }, 128, 0, null, &a);
}

/// P13 graph-captured LoRA Stage B (BF16 Y): Y += scale * H @ B (0-ULP no-op when meta.active_mask == 0).
pub fn loraBAddBf16Graph(o: Ops, h: u64, entries4: u64, y: u64, meta: u64, N: usize, R: usize, rank_stride: usize, row_offset: usize) !void {
    const f = o.f.lora_b_bf16_graph orelse return error.NoLoraKernel;
    if (R == 0 or rank_stride == 0 or N == 0) return;
    var a: cuda.Args = .{};
    a.add(h);
    a.add(entries4);
    a.add(y);
    a.add(meta);
    a.add(@as(c_int, @intCast(N)));
    a.add(@as(c_int, @intCast(R)));
    a.add(@as(c_int, @intCast(rank_stride)));
    a.add(@as(c_int, @intCast(row_offset)));
    try o.go(f, .{ ((N >> 2) + 255) / 256, R, 1 }, 256, 0, null, &a);
}

/// P13 graph-captured LoRA Stage B (F32 Y): Y += scale * H @ B (0-ULP no-op when meta.active_mask == 0).
pub fn loraBAddF32Graph(o: Ops, h: u64, entries4: u64, y: u64, meta: u64, N: usize, R: usize, rank_stride: usize, row_offset: usize) !void {
    const f = o.f.lora_b_f32_graph orelse return error.NoLoraKernel;
    if (R == 0 or rank_stride == 0 or N == 0) return;
    var a: cuda.Args = .{};
    a.add(h);
    a.add(entries4);
    a.add(y);
    a.add(meta);
    a.add(@as(c_int, @intCast(N)));
    a.add(@as(c_int, @intCast(R)));
    a.add(@as(c_int, @intCast(rank_stride)));
    a.add(@as(c_int, @intCast(row_offset)));
    try o.go(f, .{ ((N >> 2) + 255) / 256, R, 1 }, 256, 0, null, &a);
}

/// P13 grouped _ExpertLoRABank Stage A (FP8 pair activations): 1 launch over all R * topk pairs.
pub fn loraExpertBankAFp8Graph(o: Ops, x_codes: u64, x_scales: u64, pair_tok: u64, picks: u64, banks4: u64, h: u64, meta: u64, K: usize, pairs: usize, topk: usize, rank_stride: usize) !void {
    const f = o.f.lora_expert_bank_a_fp8_graph orelse return error.NoLoraKernel;
    if (pairs == 0 or rank_stride == 0) return;
    var a: cuda.Args = .{};
    a.add(x_codes);
    a.add(x_scales);
    a.add(pair_tok);
    a.add(picks);
    a.add(banks4);
    a.add(h);
    a.add(meta);
    a.add(@as(c_int, @intCast(K)));
    a.add(@as(c_int, @intCast(pairs)));
    a.add(@as(c_int, @intCast(topk)));
    a.add(@as(c_int, @intCast(rank_stride)));
    try o.go(f, .{ (rank_stride + 3) / 4, pairs, 1 }, 128, 0, null, &a);
}

/// P13 grouped _ExpertLoRABank Stage B (BF16 pair partials): 1 launch over all R * topk pairs.
pub fn loraExpertBankBAddBf16Graph(o: Ops, h: u64, pair_tok: u64, picks: u64, banks4: u64, y_part: u64, meta: u64, N: usize, pairs: usize, topk: usize, rank_stride: usize) !void {
    const f = o.f.lora_expert_bank_b_bf16_graph orelse return error.NoLoraKernel;
    if (pairs == 0 or rank_stride == 0 or N == 0) return;
    var a: cuda.Args = .{};
    a.add(h);
    a.add(pair_tok);
    a.add(picks);
    a.add(banks4);
    a.add(y_part);
    a.add(meta);
    a.add(@as(c_int, @intCast(N)));
    a.add(@as(c_int, @intCast(pairs)));
    a.add(@as(c_int, @intCast(topk)));
    a.add(@as(c_int, @intCast(rank_stride)));
    try o.go(f, .{ ((N >> 2) + 255) / 256, pairs, 1 }, 256, 0, null, &a);
}

/// Short-context exact visible-prefix selection (MiaAI 0050): sel[r, j] = j < nvis ? j : -1, cnt[r] = nvis.
pub fn iotaVis(o: Ops, sel: u64, cnt: u64, pos64: u64, rows: usize, K: usize, ratio: u32) !void {
    const f = o.f.iota_vis orelse return error.Unsupported;
    if (rows == 0) return;
    if (ratio < 1 or K < 1) return error.Shape;
    var a: cuda.Args = .{};
    a.add(sel);
    a.add(cnt);
    a.add(pos64);
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(K)));
    a.add(@as(c_int, @intCast(ratio)));
    try o.go(f, .{ rows, 1, 1 }, 256, 0, null, &a);
}

/// bf16 [n] -> fp32 [n], exact (the DSpark pass's q before _rope).
pub fn widenF32(o: Ops, src: u64, dst: u64, n: usize) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(@as(i64, @intCast(n)));
    try o.glueGo(.widen_f32, n, &a);
}

pub fn pfGo(o: Ops, kind: pfglue.Kind, n: u64, args: *cuda.Args) !void {
    try o.go(o.f.pfglue[@backingInt(kind)], .{ glue.grid(n), 1, 1 }, 256, 0, null, args);
}

/// Each of R rows' `count` largest int64 keys as ascending positions, -1 padded: out int32 [R, count].
pub fn topPositions(o: Ops, keys: u64, ld: usize, R: usize, n: usize, count: usize, out: u64) !void {
    if (count < 1 or count > pfglue.max_count) return error.Shape;
    if (R == 0) return;
    var a: cuda.Args = .{};
    a.add(keys);
    a.add(@as(i64, @intCast(ld)));
    a.add(@as(c_int, @intCast(n)));
    a.add(@as(c_int, @intCast(count)));
    a.add(out);
    try o.go(o.f.pfglue[@backingInt(pfglue.Kind.top_positions)], .{ R, 1, 1 }, 1024, 0, null, &a);
}

/// index.candidate_keys: blocks int32 [R, nb] (row stride ld) -> out int32 [R, nb * bs].
pub fn candKeys(o: Ops, blocks: u64, ld: usize, R: usize, nb: usize, bs: usize, out: u64) !void {
    if (R * nb == 0) return;
    var a: cuda.Args = .{};
    a.add(blocks);
    a.add(@as(i64, @intCast(ld)));
    for ([_]usize{ R, nb, bs }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(out);
    try o.pfGo(.cand_keys, R * nb * bs, &a);
}

/// out int32 [R] = #(sel >= 0 and sel < (pos + 1) / ratio), sel int32 [R, K], pos int64 [R].
pub fn visibleCounts(o: Ops, sel: u64, K: usize, pos: u64, ratio: u32, R: usize, out: u64) !void {
    if (R == 0) return;
    if (ratio < 1) return error.Shape;
    var a: cuda.Args = .{};
    a.add(sel);
    a.add(@as(c_int, @intCast(K)));
    a.add(pos);
    a.add(@as(c_int, @intCast(ratio)));
    a.add(@as(c_int, @intCast(R)));
    a.add(out);
    try o.go(o.f.pfglue[@backingInt(pfglue.Kind.counts)], .{ (R + 7) / 8, 1, 1 }, 256, 0, null, &a);
}

/// Routed picks: pk int32 [n, routed] = pick[:, :routed], w6 fp32 = f32(f16(wts[:, :routed])) (shared slot after).
pub fn gmPicks(o: Ops, pick: u64, wts: u64, ld: usize, routed: usize, n: usize, pk: u64, w6: u64) !void {
    if (n * routed == 0) return;
    var a: cuda.Args = .{};
    a.add(pick);
    a.add(wts);
    for ([_]usize{ ld, routed, n }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(pk);
    a.add(w6);
    try o.pfGo(.gm_picks, n * routed, &a);
}

/// One width's picks: out[p] = k2tab[pick[p]] == k2 ? pick[p] : E (the input of gmPlan).
pub fn widthMask(o: Ops, pick: u64, P: usize, k2tab: u64, E: usize, k2: u32, out: u64) !void {
    if (P == 0) return;
    var a: cuda.Args = .{};
    a.add(pick);
    a.add(@as(i64, @intCast(P)));
    a.add(k2tab);
    a.add(@as(c_int, @intCast(E)));
    a.add(@as(c_int, @intCast(k2)));
    a.add(out);
    try o.pfGo(.width_mask, P, &a);
}

/// The indexer head weights' casts: y fp32 = f32(bf16(f32(x fp64))), n elements (glue step ix_w).
pub fn f64Bf16F32(o: Ops, x: u64, y: u64, n: usize) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(n)));
    try o.pfGo(.f64_bf16_f32, n, &a);
}

/// blocks._projection's fp32: out [n, hd] = f32(kv), or (gate != 0, ratio 2) [n, 2 hd] = [f32(kv) | f32(gate)].
pub fn widenCat(o: Ops, kv: u64, gate: u64, n: usize, hd: usize, out: u64) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    a.add(kv);
    a.add(gate);
    a.add(@as(c_int, @intCast(n)));
    a.add(@as(c_int, @intCast(hd)));
    a.add(out);
    try o.pfGo(.widen_cat, n * hd * @as(usize, if (gate != 0) 2 else 1), &a);
}

/// Stage rows of one tensor: dst row p % dst_ring = src row p % src_ring for p in [lo, hi).
pub fn ringCopy(o: Ops, src: u64, src_ring: usize, dst: u64, dst_ring: usize, row_bytes: usize, lo: u64, hi: u64) !void {
    if (hi <= lo) return;
    var a: cuda.Args = .{};
    a.add(src);
    a.add(@as(c_int, @intCast(src_ring)));
    a.add(dst);
    a.add(@as(c_int, @intCast(dst_ring)));
    a.add(@as(i64, @intCast(row_bytes)));
    a.add(@as(i64, @intCast(lo)));
    a.add(@as(i64, @intCast(hi)));
    try o.pfGo(.ring_copy, (hi - lo) * (row_bytes / 4 + 1), &a);
}

/// positions with `start` read from the device (int32 at `start_dev`): a graphed window's form, the same values.
pub fn positionsDev(o: Ops, start_dev: u64, n: usize, pos: u64, pos64: u64, lo: u64) !void {
    var a: cuda.Args = .{};
    a.add(start_dev);
    a.add(@as(c_int, @intCast(n)));
    a.add(pos);
    a.add(pos64);
    a.add(lo);
    try o.go(o.f.glue[@backingInt(glue.Kind.positions_dev)], .{ (@max(n, 1) + 255) / 256, 1, 1 }, 256, 0, null, &a);
}

/// forward.gather_cols after the all-gather: recv [W, n, c] -> out [n, W c] (2-byte elements, rank order).
pub fn gatherCols(o: Ops, recv: u64, W: usize, n: usize, c: usize, out: u64) !void {
    if (n == 0 or c == 0) return;
    var a: cuda.Args = .{};
    a.add(recv);
    for ([_]usize{ W, n, c }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(out);
    try o.glueGo(.gather_cols, @as(u64, W) * n * c, &a);
}

/// glue.cu pick_pack: f64 (value, column + id0) pairs [n][2] from topk_keys' k-1 vals fp32 [n] / cols int64 [n].
pub fn pickPack(o: Ops, vals: u64, cols: u64, n: usize, id0: u64, pairs: u64) !void {
    const f = o.f.pick_pack orelse return error.NoPickKernel;
    var a: cuda.Args = .{};
    a.add(vals);
    a.add(cols);
    a.add(@as(c_int, @intCast(n)));
    a.add(@as(i64, @intCast(id0)));
    a.add(pairs);
    try o.go(f, .{ glue.grid(n), 1, 1 }, 256, 0, null, &a);
}

/// glue.cu pick_merge: out int64 [n + 3] = each row's pick over the ranks, then accepted rows, bonus, next start.
pub fn pickMerge(o: Ops, all: u64, W: usize, n: usize, ids: u64, start: i64, out: u64) !void {
    const f = o.f.pick_merge orelse return error.NoPickKernel;
    if (n == 0 or n > glue.pick_max_rows) return error.Shape;
    var a: cuda.Args = .{};
    a.add(all);
    a.add(@as(c_int, @intCast(W)));
    a.add(@as(c_int, @intCast(n)));
    a.add(ids);
    a.add(start);
    a.add(out);
    try o.go(f, .{ 1, 1, 1 }, @intCast(@max(32, std.mem.alignForward(usize, n, 32))), 0, null, &a);
}

/// The compressor's carry: carry fp32 [cols] = bf16 row of src; row *accepted (device int32) if `accepted` != 0.
pub fn carry(o: Ops, src: u64, ld: usize, accepted: u64, row: usize, cols: usize, out: u64) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(@as(i64, @intCast(ld)));
    a.add(accepted);
    a.add(@as(c_int, @intCast(row)));
    a.add(@as(c_int, @intCast(cols)));
    a.add(out);
    try o.glueGo(.carry, cols, &a);
}

/// Native CUDA Engram _fuse_dec epilogue (TF_DSV41_CUDA_FUSE_DEC).
pub fn engramFuseDec(o: Ops, x: u64, x_stride: i64, kv: u64, kv_stride: i64, qk: u64, keep: u64, gate: u64, rows: usize, D: usize, eps: f32, clamp: f32, sqrt_d: f32, has_keep: bool, has_gate: bool) !void {
    const f = o.f.engram_fuse_dec orelse return error.Unsupported;
    if (rows == 0) return;
    if (D == 0 or (D & 7) != 0 or x_stride < @as(i64, @intCast(4 * D)) or kv_stride < @as(i64, @intCast(5 * D))) return error.Shape;
    if ((has_keep and keep == 0) or (has_gate and gate == 0)) return error.Shape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(x_stride);
    a.add(kv);
    a.add(kv_stride);
    a.add(qk);
    a.add(keep);
    a.add(gate);
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(D)));
    a.add(eps);
    a.add(clamp);
    a.add(sqrt_d);
    a.add(@as(c_int, @intFromBool(has_keep)));
    a.add(@as(c_int, @intFromBool(has_gate)));
    try o.go(f, .{ 4, rows, 1 }, 128, 0, null, &a);
}
