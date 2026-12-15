
// ============================================================================
// 5. Fused Ergo Sigmoid + Router-Bias Top-K Router
//    Computes FP32 logits from gate_kernel_T [E, H] (transposed on load),
//    probs = sigmoid(logits), sel_scores = probs + router_bias, top_k selection,
//    and renormalization * routed_scaling_factor (2.8284271247461903 = 2*sqrt(2)).
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoRouterParams {
    uint  rows;
    uint  hidden;
    uint  n_experts;             // <= ERGO_MAX_ROUTER_EXPERTS (256 for Ergo)
    uint  top_k;                 // <= ERGO_MAX_ROUTER_TOPK (8 for Ergo)
    uint  has_bias;              // 1 for Ergo router_bias
    float routed_scaling_factor; // 2.8284271247461903
};

kernel void ergo_sigmoid_topk_router(
    const device bfloat* X              [[buffer(0)]],
    const device bfloat* gate_kernel_T  [[buffer(1)]],
    const device float* router_bias     [[buffer(2)]],
    device uint* out_ids                [[buffer(3)]],
    device float* out_weights           [[buffer(4)]],
    constant ErgoRouterParams& p        [[buffer(5)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;

    threadgroup float probs_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float score_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    const device bfloat* x_row = X + ulong(row) * p.hidden;
    uint k4 = p.hidden >> 2;
    const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)x_row;

    // 1. FP32 logits = X[row] @ gate_kernel_T^T -> sigmoid + bias
    for (uint e = uint(sg); e < p.n_experts; e += 8u) {
        const device vec<bfloat, 4>* w4 = (const device vec<bfloat, 4>*)(gate_kernel_T + ulong(e) * p.hidden);
        float4 acc = float4(0.0f);
        for (uint i = uint(lane); i < k4; i += 32u) {
            acc = fma(float4(x4[i]), float4(w4[i]), acc);
        }
        float logit = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (lane == 0u) {
            float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                         : (exp(logit) / (1.0f + exp(logit)));
            probs_s[e] = prob;
            score_s[e] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact deterministic top-k selection by sel_scores (tie-break: lower expert id)
    threadgroup uint  sel_idx[ERGO_MAX_ROUTER_TOPK];
    threadgroup float sel_prob[ERGO_MAX_ROUTER_TOPK];

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = uint(tid); e < p.n_experts; e += 256u) {
            float v = score_s[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        // Simdgroup argmax reduction
        ERGO_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_v[sg] = best_v;
            sg_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sg_v[0];
            uint  gi = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                    gv = sg_v[s];
                    gi = sg_i[s];
                }
            }
            sel_idx[k]  = gi;
            sel_prob[k] = probs_s[gi];
            score_s[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Renormalize selected probabilities & apply routed_scaling_factor (2*sqrt(2))
    if (tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) denom += sel_prob[k];
        device uint*  id_dst = out_ids     + ulong(row) * p.top_k;
        device float* w_dst  = out_weights + ulong(row) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            id_dst[k] = sel_idx[k];
            w_dst[k]  = float(bfloat(sel_prob[k] / (denom + 1e-20f) * p.routed_scaling_factor)); // :404-405
        }
    }
}

// ============================================================================
// 6. Exact ReLU^2 Activation: bf16(relu(f32(x))^2) (Layer 0 dense & shared expert)
//    Grid: threads(count, 1, 1) of 256 threads. Supports in-place (in == out).
// ============================================================================
kernel void ergo_relu2_bf16(
    const device bfloat* in  [[buffer(0)]],
    device bfloat* out       [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float v = float(in[tid]);
    float r = max(v, 0.0f);
    out[tid] = bfloat(r * r);
}

// ============================================================================
// 7. Standalone Per-Expert Output RMSNorm (eps=1e-12, BF16-rounded) + Weighted Sum
//    - ergo_expert_rmsnorm_weighted_sum     : for BF16 expert outputs [rows, top_k, H]
//    - ergo_expert_rmsnorm_weighted_sum_f32 : for FP32 expert outputs [rows, top_k, H]
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoExpertCombineParams {
    uint  rows;
    uint  hidden;
    uint  top_k;   // <= ERGO_MAX_ROUTER_TOPK (8 for Ergo)
    float eps;     // 1e-12
};

kernel void ergo_expert_rmsnorm_weighted_sum(
    const device bfloat* expert_out        [[buffer(0)]],
    const device uint* expert_inds         [[buffer(1)]],
    const device float* expert_weights     [[buffer(2)]],
    const device bfloat* expert_norm_scale [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant ErgoExpertCombineParams& p    [[buffer(5)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    // Each simdgroup computes inv_rms for expert slots sg, sg+8, ... in parallel!
    for (uint k = uint(sg); k < p.top_k; k += 8u) {
        const device bfloat* yk = expert_out + (ulong(row) * p.top_k + k) * H;
        float sq = 0.0f;
        for (uint c = uint(lane); c < H; c += 32u) {
            float v = float(yk[c]);
            sq = fma(v, v, sq);
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_inv_rms[k] = rsqrt(tot / float(H) + p.eps);
            tg_eids[k]    = expert_inds[ulong(row) * p.top_k + k];
            tg_w[k]       = expert_weights[ulong(row) * p.top_k + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = out + ulong(row) * H;
    for (uint c = uint(tid); c < H; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_eids[k];
            float yv = float(expert_out[(ulong(row) * p.top_k + k) * H + c]);
            bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + c]));
            acc = fma(tg_w[k], float(y_norm), acc);
        }
        dst[c] = bfloat(acc);
    }
}

kernel void ergo_expert_rmsnorm_weighted_sum_f32(
    const device float* expert_out         [[buffer(0)]],
    const device uint* expert_inds         [[buffer(1)]],
    const device float* expert_weights     [[buffer(2)]],
    const device bfloat* expert_norm_scale [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant ErgoExpertCombineParams& p    [[buffer(5)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    for (uint k = uint(sg); k < p.top_k; k += 8u) {
        const device float* yk = expert_out + (ulong(row) * p.top_k + k) * H;
        float sq = 0.0f;
        for (uint c = uint(lane); c < H; c += 32u) {
            float v = yk[c];
            sq = fma(v, v, sq);
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_inv_rms[k] = rsqrt(tot / float(H) + p.eps);
            tg_eids[k]    = expert_inds[ulong(row) * p.top_k + k];
            tg_w[k]       = expert_weights[ulong(row) * p.top_k + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = out + ulong(row) * H;
    for (uint c = uint(tid); c < H; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_eids[k];
            float yv = expert_out[(ulong(row) * p.top_k + k) * H + c];
            bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + c]));
            acc = fma(tg_w[k], float(y_norm), acc);
        }
        dst[c] = bfloat(acc);
    }
}

// ============================================================================
// 8. FP32 Residual -> BF16 Aux Hidden State Capture (for Ergo-dspark drafter)
// ============================================================================
kernel void ergo_f32_to_bf16(
    const device float* in   [[buffer(0)]],
    device bfloat* out       [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    out[tid] = bfloat(in[tid]);
}

// ============================================================================
// 9. High-Occupancy 4-Row Tiled 2-Stage Ergo Router (0-ULP bit-identical!)
//    Stage 1 (ergo_router_logits): Grid ((n_experts + 3) / 4, (rows + 3) / 4, 1) of 128 threads
//      Reads gate_kernel_T ONCE per 4 rows (4x less router weight DRAM on M=4..512!).
//    Stage 2 (ergo_router_topk):   Grid (1, rows, 1) of 256 threads reading 256 floats from L2.
// ============================================================================
kernel void ergo_router_logits(
    const device bfloat* X              [[buffer(0)]],
    const device bfloat* gate_kernel_T  [[buffer(1)]],
    const device float* router_bias     [[buffer(2)]],
    device float* probs_out             [[buffer(3)]],
    device float* scores_out            [[buffer(4)]],
    constant ErgoRouterParams& p        [[buffer(5)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    const uint row0 = gid.y * 4u;
    const uint e = gid.x * 4u + uint(sg);
    if (row0 >= p.rows || e >= p.n_experts) return;

    const uint cnt = min(4u, p.rows - row0);
    const uint k4 = p.hidden >> 2;
    const device vec<bfloat, 4>* w4 = (const device vec<bfloat, 4>*)(gate_kernel_T + ulong(e) * p.hidden);
    const device vec<bfloat, 4>* x0 = (const device vec<bfloat, 4>*)(X + ulong(row0) * p.hidden);
    const device vec<bfloat, 4>* x1 = (cnt >= 2u) ? (const device vec<bfloat, 4>*)(X + ulong(row0 + 1u) * p.hidden) : x0;
    const device vec<bfloat, 4>* x2 = (cnt >= 3u) ? (const device vec<bfloat, 4>*)(X + ulong(row0 + 2u) * p.hidden) : x0;
    const device vec<bfloat, 4>* x3 = (cnt >= 4u) ? (const device vec<bfloat, 4>*)(X + ulong(row0 + 3u) * p.hidden) : x0;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    if (cnt == 1u) {
        for (uint i = uint(lane); i < k4; i += 32u) {
            a0 = fma(float4(x0[i]), float4(w4[i]), a0);
        }
    } else if (cnt == 4u) {
        for (uint i = uint(lane); i < k4; i += 32u) {
            float4 wv = float4(w4[i]);
            a0 = fma(float4(x0[i]), wv, a0);
            a1 = fma(float4(x1[i]), wv, a1);
            a2 = fma(float4(x2[i]), wv, a2);
            a3 = fma(float4(x3[i]), wv, a3);
        }
    } else {
        for (uint i = uint(lane); i < k4; i += 32u) {
            float4 wv = float4(w4[i]);
            a0 = fma(float4(x0[i]), wv, a0);
            a1 = fma(float4(x1[i]), wv, a1);
            if (cnt >= 3u) a2 = fma(float4(x2[i]), wv, a2);
        }
    }

    const float bias = (p.has_bias != 0u) ? router_bias[e] : 0.0f;
    const float l0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
    const float l1 = (cnt >= 2u) ? simd_sum((a1.x + a1.y) + (a1.z + a1.w)) : 0.0f;
    const float l2 = (cnt >= 3u) ? simd_sum((a2.x + a2.y) + (a2.z + a2.w)) : 0.0f;
    const float l3 = (cnt >= 4u) ? simd_sum((a3.x + a3.y) + (a3.z + a3.w)) : 0.0f;
    if (lane == 0u) {
        const float ls[4] = { l0, l1, l2, l3 };
        for (uint r = 0u; r < cnt; ++r) {
            const float logit = ls[r];
            const float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                               : (exp(logit) / (1.0f + exp(logit)));
            const ulong idx = ulong(row0 + r) * p.n_experts + e;
            probs_out[idx] = prob;
            scores_out[idx] = prob + bias;
        }
    }
}

kernel void ergo_router_topk(
    const device float* probs_in        [[buffer(0)]],
    const device float* scores_in       [[buffer(1)]],
    device uint* out_ids                [[buffer(2)]],
    device float* out_weights           [[buffer(3)]],
    constant ErgoRouterParams& p        [[buffer(4)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y;
    if (row >= p.rows) return;

    threadgroup float probs_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float score_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    const ulong base = ulong(row) * p.n_experts;
    for (uint e = uint(tid); e < p.n_experts; e += 256u) {
        probs_s[e] = probs_in[base + e];
        score_s[e] = scores_in[base + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint  sel_idx[ERGO_MAX_ROUTER_TOPK];
    threadgroup float sel_prob[ERGO_MAX_ROUTER_TOPK];

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = uint(tid); e < p.n_experts; e += 256u) {
            float v = score_s[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        ERGO_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_v[sg] = best_v;
            sg_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sg_v[0];
            uint  gi = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                    gv = sg_v[s];
                    gi = sg_i[s];
                }
            }
            sel_idx[k]  = gi;
            sel_prob[k] = probs_s[gi];
            score_s[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) denom += sel_prob[k];
        device uint*  id_dst = out_ids     + ulong(row) * p.top_k;
        device float* w_dst  = out_weights + ulong(row) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            id_dst[k] = sel_idx[k];
            w_dst[k]  = float(bfloat(sel_prob[k] / (denom + 1e-20f) * p.routed_scaling_factor));
        }
    }
}

// ============================================================================
// 10. High-Occupancy 2-Stage Per-Expert RMSNorm + Weighted Top-K Sum (FP32 input)
//     Stage 1 (ergo_expert_inv_rms_f32): Grid (top_k, rows, 1) of 256 threads (float4 coalesced).
//     Stage 2 (ergo_expert_combine_tiled_f32): Grid ((H + 127) / 128, rows, 1) of 128 threads
//       (64 TGs/row across all 80 GPU cores instead of 1 TG!).
// ============================================================================
kernel void ergo_expert_inv_rms_f32(
    const device float* expert_out      [[buffer(0)]],
    device float* inv_rms_out           [[buffer(1)]],
    constant ErgoExpertCombineParams& p [[buffer(2)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    const uint k = gid.x;
    const uint row = gid.y;
    if (row >= p.rows || k >= p.top_k) return;

    const uint H = p.hidden;
    const uint h4 = H >> 2;
    const device float4* y4 = (const device float4*)(expert_out + (ulong(row) * p.top_k + k) * H);

    float4 sq4 = float4(0.0f);
    for (uint i = uint(tid); i < h4; i += 256u) {
        float4 v = y4[i];
        sq4 = fma(v, v, sq4);
    }
    float sq = (sq4.x + sq4.y) + (sq4.z + sq4.w);
    threadgroup float sg_buf[8];
    float tot = ergo_tg_sum_256(sq, sg_buf, sg, lane);
    if (tid == 0u) {
        inv_rms_out[ulong(row) * p.top_k + k] = rsqrt(tot / float(H) + p.eps);
    }
}

kernel void ergo_expert_combine_tiled_f32(
    const device float* expert_out         [[buffer(0)]],
    const device float* inv_rms_in         [[buffer(1)]],
    const device uint* expert_inds         [[buffer(2)]],
    const device float* expert_weights     [[buffer(3)]],
    const device bfloat* expert_norm_scale [[buffer(4)]],
    device bfloat* out                     [[buffer(5)]],
    constant ErgoExpertCombineParams& p    [[buffer(6)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]]
) {
    const uint row = gid.y;
    const uint col = gid.x * 128u + uint(tid);
    if (row >= p.rows) return;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    if (uint(tid) < p.top_k) {
        const ulong s = ulong(row) * p.top_k + uint(tid);
        tg_inv_rms[tid] = inv_rms_in[s];
        tg_eids[tid]    = expert_inds[s];
        tg_w[tid]       = expert_weights[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col >= p.hidden) return;
    const uint H = p.hidden;
    const ulong row_base = ulong(row) * p.top_k;
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint e = tg_eids[k];
        const float yv = expert_out[(row_base + k) * H + col];
        const bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + col]));
        acc = fma(tg_w[k], float(y_norm), acc);
    }
    out[ulong(row) * H + col] = bfloat(acc);
}

// ============================================================================
// 10b. Zero-Barrier Vectorized Single-Pass Per-Expert RMSNorm + Weighted Top-K Sum
//      1 simdgroup (32 threads) per 128 cols -> ZERO TGEM, ZERO threadgroup_barrier!
//      Uses 16-byte coalesced float4 loads + 8-byte vec<bfloat,4> norm_scale & output!
//      Grid: ((H + 127) / 128, rows, 1) of 32 threads (1 simdgroup).
// ============================================================================
kernel void ergo_expert_combine_sq_f32(
    const device float* expert_out         [[buffer(0)]],
    const device float* sq_partial         [[buffer(1)]],
    const device uint* expert_inds         [[buffer(2)]],
    const device float* expert_weights     [[buffer(3)]],
    const device bfloat* expert_norm_scale [[buffer(4)]],
    device bfloat* out                     [[buffer(5)]],
    constant ErgoExpertCombineParams& p    [[buffer(6)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y;
    const uint H = p.hidden;
    const uint col4 = gid.x * 32u + uint(lane);
    const uint h4 = H >> 2;
    if (row >= p.rows) return;

    const uint ng = H >> 7;
    const ulong row_base = ulong(row) * p.top_k;
    const bool valid = (col4 < h4);

    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.top_k; ++k) {
        const ulong slot = row_base + k;
        const device float* sqp = sq_partial + slot * ng;
        float acc_sq = 0.0f;
        for (uint g = uint(lane); g < ng; g += 32u) {
            acc_sq += sqp[g];
        }
        const float inv_rms = rsqrt(simd_sum(acc_sq) / float(H) + p.eps);
        if (valid) {
            const uint e = expert_inds[slot];
            const float w = expert_weights[slot];
            const device float4* y4 = (const device float4*)(expert_out + slot * H);
            const device vec<bfloat, 4>* sc4 = (const device vec<bfloat, 4>*)(expert_norm_scale + ulong(e) * H);
            const float4 yv = y4[col4];
            const float4 sc = float4(sc4[col4]);
            const vec<bfloat, 4> y_norm = vec<bfloat, 4>(yv * inv_rms * sc);
            acc = fma(float4(w), float4(y_norm), acc);
        }
    }
    if (valid) {
        device vec<bfloat, 4>* out4 = (device vec<bfloat, 4>*)(out + ulong(row) * H);
        out4[col4] = vec<bfloat, 4>(acc);
    }
}

// ============================================================================
// 11. Group-64 Row Sums for Q4_g64 (`qk4` NAX) Dense Projections
//     Computes SUMS[g * sums_stride + row] = sum_{i=0..63} float(X[row, g*64 + i]).
//     Grid: (width / 64, rows, 1) of 32 threads.
// ============================================================================
struct ErgoRowSumsParams {
    uint rows;
    uint width;
    uint sums_stride;
    uint pad0;
};

kernel void ergo_row_sums(
    const device bfloat* X           [[buffer(0)]],
    device float* sums_out           [[buffer(1)]],
    constant ErgoRowSumsParams& p    [[buffer(2)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    const uint g = gid.x;
    const uint row = gid.y;
    const uint base = g * 64u;
    if (row >= p.rows || base >= p.width) return;
    const device bfloat* xr = X + ulong(row) * p.width + base;
    const float s = float(xr[lane]) + float(xr[lane + 32u]);
    const float tot = simd_sum(s);
    if (lane == 0u) {
        sums_out[ulong(g) * p.sums_stride + row] = tot;
    }
}

// ============================================================================
// 12. Coalesced 32x32 Tiled Layout Conversions for Async ANE Shared Expert
//     - ergo_bf16_to_ane_fp16: [total_rows, H] bf16 -> [H, slice_s] fp16 planar (zero-padded tail)
//     - ergo_ane_fp16_to_bf16: [H, slice_s] fp16 planar -> [total_rows, H] bf16
//     Grid: (slice_s / 32, H / 32, 1) of 256 threads (32x8 block, 4 elems/thread).
// ============================================================================
struct ErgoAneLayoutParams {
    uint row_offset;
    uint row_count;
    uint hidden;
    uint slice_s;
    float scale;
    uint pad0;
};

// Per-row dynamic FP16 headroom scale for ANE shared_expert:
// Computes in_scale[r] = clamp(target_rms / rms(x[r]), 1/64, 64) so every token
// (both tiny BOS tokens and huge ReLU^2 outliers) enters ANE at optimal FP16 RMS.
// Grid: (1, rows, 1) of 256 threads.
kernel void ergo_ane_row_scale(
    const device bfloat* src         [[buffer(0)]],
    device float* row_in_scale       [[buffer(1)]],
    constant ErgoAneLayoutParams& p  [[buffer(2)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    const uint row = gid.y;
    if (row >= p.row_count) return;
    const uint H = p.hidden;
    const uint h4 = H >> 2;
    const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)(src + ulong(row) * H);
    float4 sq4 = float4(0.0f);
    for (uint i = uint(tid); i < h4; i += 256u) {
        float4 v = float4(x4[i]);
        sq4 = fma(v, v, sq4);
    }
    threadgroup float sg_buf[8];
    const float tot = ergo_tg_sum_256((sq4.x + sq4.y) + (sq4.z + sq4.w), sg_buf, sg, lane);
    if (tid == 0u) {
        const float rms = sqrt(tot / float(H) + 1e-12f);
        row_in_scale[row] = clamp(p.scale / rms, 0.015625f, 64.0f);
    }
}

kernel void ergo_bf16_to_ane_fp16(
    const device bfloat* src         [[buffer(0)]],
    const device float* row_in_scale [[buffer(1)]],
    device half* dst                 [[buffer(2)]],
    constant ErgoAneLayoutParams& p  [[buffer(3)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint2 lid                        [[thread_position_in_threadgroup]]
) {
    threadgroup half tile[32][33];
    const uint s_base = gid.x * 32u;
    const uint h_base = gid.y * 32u;
    const uint lx = lid.x; // 0..31
    const uint ly = lid.y; // 0..7

    const uint h_in = h_base + lx;
    for (uint dr = 0u; dr < 32u; dr += 8u) {
        const uint r_loc = s_base + ly + dr;
        half v = half(0.0h);
        if (r_loc < p.row_count && h_in < p.hidden) {
            const uint row = p.row_offset + r_loc;
            v = half(float(src[ulong(row) * p.hidden + h_in]) * row_in_scale[row]);
        }
        tile[ly + dr][lx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s_out = s_base + lx;
    if (s_out < p.slice_s) {
        for (uint dh = 0u; dh < 32u; dh += 8u) {
            const uint h_out = h_base + ly + dh;
            if (h_out < p.hidden) {
                dst[ulong(h_out) * p.slice_s + s_out] = tile[lx][ly + dh];
            }
        }
    }
}

kernel void ergo_ane_fp16_to_bf16(
    const device half* src           [[buffer(0)]],
    const device float* row_in_scale [[buffer(1)]],
    device bfloat* dst               [[buffer(2)]],
    constant ErgoAneLayoutParams& p  [[buffer(3)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    uint2 lid                        [[thread_position_in_threadgroup]]
) {
    threadgroup half tile[32][33];
    const uint s_base = gid.x * 32u;
    const uint h_base = gid.y * 32u;
    const uint lx = lid.x; // 0..31
    const uint ly = lid.y; // 0..7

    const uint s_in = s_base + lx;
    for (uint dh = 0u; dh < 32u; dh += 8u) {
        const uint h_in = h_base + ly + dh;
        half v = half(0.0h);
        if (h_in < p.hidden && s_in < p.slice_s) {
            v = src[ulong(h_in) * p.slice_s + s_in];
        }
        tile[ly + dh][lx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint h_out = h_base + lx;
    if (h_out < p.hidden) {
        for (uint dr = 0u; dr < 32u; dr += 8u) {
            const uint r_loc = s_base + ly + dr;
            if (r_loc < p.row_count) {
                const uint row = p.row_offset + r_loc;
                const float sc = row_in_scale[row];
                const float inv_sq = 1.0f / (sc * sc);
                dst[ulong(row) * p.hidden + h_out] = bfloat(float(tile[lx][ly + dr]) * inv_sq);
            }
        }
    }
}
