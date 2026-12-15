
// ============================================================================
// 9. Bit-Exact Batched Ergo MoE Prefill Kernels (M >= 16, Expert-Tiled)
//    Buckets (row, slot) assignments by expert into flat work-tiles of up to
//    TFQ5_MOE_TILE_BM = 20 tokens so each TFQ5 weight block is read and decoded
//    once per tile, while executing the exact FP32 FMA sequence, block-scale
//    accumulation, post-K 4-lane simd_shuffle_xor reduction, and FWHT-128 of
//    tfq5_rowblk_dot_fused / tfq5_eval_rowblk for 0-ULP bit-for-bit equality
//    with single-token tfq5_moe_up_relu2_bf16 and tfq5_moe_down_f32.
// ============================================================================
constant constexpr uint TFQ5_MOE_TILE_BM     = 20u;
constant constexpr uint TFQ5_MOE_TILE_STRIDE = 20u; // 40 bytes = 10 banks (conflict-free for t = 0,2,4,6)

struct Tfq5MoeBucketParams {
    uint rows;
    uint top_k;
    uint n_experts;
    uint pad0;
};

struct Tfq5MoeTile {
    uint expert;
    uint off;
    uint nb;
    uint pad0;
};

union Tfq5MoeExactSmBuf {
    half  a[128u * TFQ5_MOE_TILE_STRIDE];
    half4 a4[128u * (TFQ5_MOE_TILE_STRIDE / 4u)];
    float out[TFQ5_MOE_TILE_BM * 128u];
};

// GPU-resident parallel expert token bucketing and flat work-tile table generation (<= 512 experts).
// Grid: threadgroups(1, 1, 1) of 256 threads.
kernel void tfq5_moe_bucket_tokens(
    const device uint* expert_inds  [[buffer(0)]],
    device Tfq5MoeTile* tiles       [[buffer(1)]],
    device uint* bucket_slots       [[buffer(2)]],
    constant Tfq5MoeBucketParams& P [[buffer(3)]],
    ushort tid                      [[thread_index_in_threadgroup]]
) {
    if (P.n_experts > 512u) return;
    threadgroup atomic_uint cnt[512];
    threadgroup atomic_uint cur[512];
    threadgroup uint tg_nt;

    for (uint e = uint(tid); e < P.n_experts; e += 256u) {
        atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = P.rows * P.top_k;
    const uint tile_bm = (P.pad0 != 0u) ? P.pad0 : TFQ5_MOE_TILE_BM;
    const uint max_tiles = (total + tile_bm - 1u) / tile_bm + P.n_experts;

    for (uint s = uint(tid); s < total; s += 256u) {
        const uint e = expert_inds[s];
        if (e < P.n_experts) {
            atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint nt = 0u;
        for (uint e = 0u; e < P.n_experts; ++e) {
            atomic_store_explicit(&cur[e], acc, memory_order_relaxed);
            const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            for (uint m = 0u; m < c; m += tile_bm) {
                tiles[nt++] = { e, acc + m, min(tile_bm, c - m), 0u };
            }
            acc += c;
        }
        tg_nt = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nt = tg_nt;
    for (uint t = nt + uint(tid); t < max_tiles; t += 256u) {
        tiles[t] = { 0u, 0u, 0u, 0u };
    }
    for (uint s = uint(tid); s < total; s += 256u) {
        const uint e = expert_inds[s];
        if (e < P.n_experts) {
            const uint pos = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
            bucket_slots[pos] = s;
        }
    }
}

// Split of tfq5_decode_lane8 into word-prefetch + bit-identical Weyl LUT decode
// so global/L2 loads for tc8+1 overlap the exact FP32 FMAs of tc8.
template <uint RATE_X2>
inline uint3 tfq5_load_lane_words(const device uint* w, ushort lane) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint NW = 4u * RATE_X2;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint widx = b0 >> 5;
    uint t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? w[widx - 1u] : 0u);
    uint t1 = ((widx + 1u) <= NW) ? w[widx] : 0u;
    uint t2 = ((widx + 2u) <= NW) ? w[widx + 1u] : 0u;
    return uint3(t0, t1, t2);
}

template <uint RATE_X2>
inline void tfq5_decode_words8(
    uint3 tw, constant half* lut_fp16, ushort lane, thread half (&wv)[8]
) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint KO = (RATE_X2 + 1u) >> 1;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint off = b0 & 31u;
    ulong hi = (ulong(tw.x) << 32) | ulong(tw.y);
    ulong bits = (hi << off) | ((ulong(tw.z) << off) >> 32);
    TFQ5_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint se = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        uint so = uint((bits >> (48u - pair * RATE_X2 - KO)) & 0xFFFFul);
        wv[2u * pair + 0u] = lut_fp16[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = lut_fp16[(so * 0x61C88647u) >> 21];
    }
}

template <uint RATE_X2, uint VEC_M, bool IS_UP>
inline void tfq5_moe_exact_vec(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    constant half* lut_fp16,
    bool has_su,
    bool has_sv,
    const device bfloat* X_in,
    device bfloat* ACT_OUT,
    device float* Y_OUT,
    constant Tfq5MoeParams& P,
    threadgroup Tfq5MoeExactSmBuf& sm,
    const threadgroup uint* sm_slots,
    uint rb,
    uint nb,
    ushort sg,
    ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    constexpr uint BM_V = VEC_M * 4u;
    constexpr uint STRIDE4 = TFQ5_MOE_TILE_STRIDE / 4u;
    uint r0 = rb * 128u;
    uint n_bc = P.k >> 7;
    uint g  = uint(lane) >> 2;
    uint t  = (uint(lane) & 3u) << 1;

    float4 acc_lo[VEC_M];
    float4 acc_hi[VEC_M];
    float4 q_lo[VEC_M];
    float4 q_hi[VEC_M];
    TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
        acc_lo[v] = float4(0.0f);
        acc_hi[v] = float4(0.0f);
        q_lo[v] = float4(0.0f);
        q_hi[v] = float4(0.0f);
    }
    const bool sk4_parity = (IS_UP && P.add_res == 2u && (n_bc & 3u) == 0u);
    const uint q_len = n_bc >> 2;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < BM_V; rl += 8u) {
            if (rl < nb) {
                uint sl = sm_slots[rl];
                uint src_row = IS_UP ? (sl / P.top_k) : sl;
                float4 vx = tfq5_load4_padded(X_in + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
                if (has_su) {
                    vx.x *= float(su_ptr[c0 + lane +  0u]);
                    vx.y *= float(su_ptr[c0 + lane + 32u]);
                    vx.z *= float(su_ptr[c0 + lane + 64u]);
                    vx.w *= float(su_ptr[c0 + lane + 96u]);
                }
                tfq5_fwht128_simd4(vx, lane);
                sm.a[(uint(lane) +  0u) * TFQ5_MOE_TILE_STRIDE + rl] = half(clamp(vx.x, -65504.0f, 65504.0f));
                sm.a[(uint(lane) + 32u) * TFQ5_MOE_TILE_STRIDE + rl] = half(clamp(vx.y, -65504.0f, 65504.0f));
                sm.a[(uint(lane) + 64u) * TFQ5_MOE_TILE_STRIDE + rl] = half(clamp(vx.z, -65504.0f, 65504.0f));
                sm.a[(uint(lane) + 96u) * TFQ5_MOE_TILE_STRIDE + rl] = half(clamp(vx.w, -65504.0f, 65504.0f));
            } else {
                sm.a[(uint(lane) +  0u) * TFQ5_MOE_TILE_STRIDE + rl] = half(0.0h);
                sm.a[(uint(lane) + 32u) * TFQ5_MOE_TILE_STRIDE + rl] = half(0.0h);
                sm.a[(uint(lane) + 64u) * TFQ5_MOE_TILE_STRIDE + rl] = half(0.0h);
                sm.a[(uint(lane) + 96u) * TFQ5_MOE_TILE_STRIDE + rl] = half(0.0h);
            }
        }
        ulong blk_w = ulong(bc) * (64ul * TW);
        uint3 cur_tw = tfq5_load_lane_words<RATE_X2>(W_rb + blk_w + ulong(uint(sg)) * TW, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 blk_lo[VEC_M];
        float4 blk_hi[VEC_M];
        TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
            blk_lo[v] = float4(0.0f);
            blk_hi[v] = float4(0.0f);
        }

        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint3 next_tw = (tc8 + 1u < 8u)
                ? tfq5_load_lane_words<RATE_X2>(W_rb + blk_w + ulong(8u * (tc8 + 1u) + uint(sg)) * TW, lane)
                : uint3(0u);
            half wv[8];
            tfq5_decode_words8<RATE_X2>(cur_tw, lut_fp16, lane, wv);
            cur_tw = next_tw;
            uint k_base = tc8 * 16u + t;

            // Exact nested FMA order matching tfq5_rowblk_dot_fused:
            // fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blk)))) -> x3, x2, x1, x0.
            #define TFQ5_MOE_EXACT_FMA_STEP(KOFF, WL, WH)                                    \
                {                                                                            \
                    const threadgroup half4* xa = sm.a4 + (k_base + (KOFF)) * STRIDE4;       \
                    float4 wl = float4(float(wv[WL]));                                       \
                    float4 wh = float4(float(wv[WH]));                                       \
                    TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {                          \
                        float4 x = float4(xa[v]);                                            \
                        blk_lo[v] = fma(wl, x, blk_lo[v]);                                   \
                        blk_hi[v] = fma(wh, x, blk_hi[v]);                                   \
                    }                                                                        \
                }
            TFQ5_MOE_EXACT_FMA_STEP(9u, 3u, 7u)
            TFQ5_MOE_EXACT_FMA_STEP(8u, 2u, 6u)
            TFQ5_MOE_EXACT_FMA_STEP(1u, 1u, 5u)
            TFQ5_MOE_EXACT_FMA_STEP(0u, 0u, 4u)
            #undef TFQ5_MOE_EXACT_FMA_STEP
        }
        float4 fsc = float4(float(sc_row[bc]));
        if (sk4_parity) {
            TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
                q_lo[v] = fma(blk_lo[v], fsc, q_lo[v]);
                q_hi[v] = fma(blk_hi[v], fsc, q_hi[v]);
            }
            if (((bc + 1u) % q_len) == 0u) {
                TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
                    q_lo[v] += simd_shuffle_xor(q_lo[v], 1);
                    q_lo[v] += simd_shuffle_xor(q_lo[v], 2);
                    q_hi[v] += simd_shuffle_xor(q_hi[v], 1);
                    q_hi[v] += simd_shuffle_xor(q_hi[v], 2);
                    acc_lo[v] += q_lo[v];
                    acc_hi[v] += q_hi[v];
                    q_lo[v] = float4(0.0f);
                    q_hi[v] = float4(0.0f);
                }
            }
        } else {
            TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
                acc_lo[v] = fma(blk_lo[v], fsc, acc_lo[v]);
                acc_hi[v] = fma(blk_hi[v], fsc, acc_hi[v]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
        if (!sk4_parity) {
            acc_lo[v] += simd_shuffle_xor(acc_lo[v], 1);
            acc_lo[v] += simd_shuffle_xor(acc_lo[v], 2);
            acc_hi[v] += simd_shuffle_xor(acc_hi[v], 1);
            acc_hi[v] += simd_shuffle_xor(acc_hi[v], 2);
        }
        if ((lane & 3u) == 0u) {
            uint mb = v * 4u;
            if (mb + 0u < nb) {
                sm.out[(mb + 0u) * 128u + uint(sg) * 16u + g]      = acc_lo[v].x;
                sm.out[(mb + 0u) * 128u + uint(sg) * 16u + g + 8u] = acc_hi[v].x;
            }
            if (mb + 1u < nb) {
                sm.out[(mb + 1u) * 128u + uint(sg) * 16u + g]      = acc_lo[v].y;
                sm.out[(mb + 1u) * 128u + uint(sg) * 16u + g + 8u] = acc_hi[v].y;
            }
            if (mb + 2u < nb) {
                sm.out[(mb + 2u) * 128u + uint(sg) * 16u + g]      = acc_lo[v].z;
                sm.out[(mb + 2u) * 128u + uint(sg) * 16u + g + 8u] = acc_hi[v].z;
            }
            if (mb + 3u < nb) {
                sm.out[(mb + 3u) * 128u + uint(sg) * 16u + g]      = acc_lo[v].w;
                sm.out[(mb + 3u) * 128u + uint(sg) * 16u + g + 8u] = acc_hi[v].w;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rl = uint(sg); rl < nb; rl += 8u) {
        const threadgroup float* ys = sm.out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[r0 + lane +  0u]);
            v.y *= float(sv_ptr[r0 + lane + 32u]);
            v.z *= float(sv_ptr[r0 + lane + 64u]);
            v.w *= float(sv_ptr[r0 + lane + 96u]);
        }
        uint sl = sm_slots[rl];
        if (IS_UP) {
            float4 r = max(v, float4(0.0f));
            float4 a = r * r;
            tfq5_store4_padded(ACT_OUT + ulong(sl) * P.orig_n, r0, P.orig_n, lane, a, 0u);
        } else {
            device float* dst = Y_OUT + ulong(sl) * P.orig_n;
            uint i0 = r0 + uint(lane);
            if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
            if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
            if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
            if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
        }
    }
}

template <uint RATE_X2, bool IS_UP>
inline void tfq5_moe_exact_adapt(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    constant half* lut_fp16,
    bool has_su,
    bool has_sv,
    const device bfloat* X_in,
    device bfloat* ACT_OUT,
    device float* Y_OUT,
    const device uint* bucket_slots,
    constant Tfq5MoeParams& P,
    threadgroup Tfq5MoeExactSmBuf& sm,
    threadgroup uint* sm_slots,
    uint rb,
    uint tile_off,
    uint nb,
    ushort tid,
    ushort sg,
    ushort lane
) {
    if (uint(tid) < nb) sm_slots[tid] = bucket_slots[tile_off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (nb <= 4u) {
        tfq5_moe_exact_vec<RATE_X2, 1u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    } else if (nb <= 8u) {
        tfq5_moe_exact_vec<RATE_X2, 2u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    } else if (nb <= 12u) {
        tfq5_moe_exact_vec<RATE_X2, 3u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    } else if (nb <= 16u) {
        tfq5_moe_exact_vec<RATE_X2, 4u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    } else {
        tfq5_moe_exact_vec<RATE_X2, 5u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    }
}

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads (8 simdgroups).
// Tile-major X order co-schedules tiles of the same (rb, expert) in L2 cache.
kernel void tfq5_moe_up_relu2_batched_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* X             [[buffer(7)]],
    const device Tfq5MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device bfloat* ACT_OUT             [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    if (rb * 128u >= P.n) return;
    Tfq5MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq5ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq5MoeExactSmBuf sm;
    threadgroup uint sm_slots[TFQ5_MOE_TILE_BM];
    device float* unused_y = nullptr;

    switch (r2) {
        case 3u:  tfq5_moe_exact_adapt<3u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 4u:  tfq5_moe_exact_adapt<4u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 5u:  tfq5_moe_exact_adapt<5u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 6u:  tfq5_moe_exact_adapt<6u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 7u:  tfq5_moe_exact_adapt<7u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 8u:  tfq5_moe_exact_adapt<8u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 9u:  tfq5_moe_exact_adapt<9u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        default:  tfq5_moe_exact_adapt<10u, true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
    }
}

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads (8 simdgroups).
kernel void tfq5_moe_down_batched_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* ACT_IN        [[buffer(7)]],
    const device Tfq5MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device float* Y_OUT                [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    if (rb * 128u >= P.n) return;
    Tfq5MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq5ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq5MoeExactSmBuf sm;
    threadgroup uint sm_slots[TFQ5_MOE_TILE_BM];
    device bfloat* unused_act = nullptr;

    switch (r2) {
        case 3u:  tfq5_moe_exact_adapt<3u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 4u:  tfq5_moe_exact_adapt<4u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 5u:  tfq5_moe_exact_adapt<5u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 6u:  tfq5_moe_exact_adapt<6u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 7u:  tfq5_moe_exact_adapt<7u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 8u:  tfq5_moe_exact_adapt<8u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 9u:  tfq5_moe_exact_adapt<9u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        default:  tfq5_moe_exact_adapt<10u, false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
    }
}

// ============================================================================
// 10. High-BW Pre-FWHT + Split-K Routed MoE Decode Kernels (M = 1)
//     - Eliminates 16x/64x redundant input FWHT-128 & all K-loop TG barriers
//     - Threadgroup-cached 4 KiB Weyl LUT + word-prefetch overlapping ALU decode
//     - Split-K = 4 on up_proj (128 -> 512 TGs saturating all 80 M5 Ultra cores!)
// ============================================================================
template <uint RATE_X2>
inline void tfq5_decode_words8_tg(
    uint3 tw, const threadgroup half* sm_lut, ushort lane, thread half (&wv)[8]
) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint KO = (RATE_X2 + 1u) >> 1;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint off = b0 & 31u;
    ulong hi = (ulong(tw.x) << 32) | ulong(tw.y);
    ulong bits = (hi << off) | ((ulong(tw.z) << off) >> 32);
    TFQ5_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint se = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        uint so = uint((bits >> (48u - pair * RATE_X2 - KO)) & 0xFFFFul);
        wv[2u * pair + 0u] = sm_lut[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = sm_lut[(so * 0x61C88647u) >> 21];
    }
}

// Per-expert input Sinkhorn su + FWHT-128 -> half X_ROT[rows * top_k, k]
// P.add_res == 0: up_proj (reads X[row]); P.add_res == 1: down_proj (reads X[row * top_k + slot])
// Grid: (k / 128, top_k, rows) of 32 threads.
kernel void tfq5_moe_fwht_x_bf16(
    const device half* su_sv           [[buffer(0)]],
    const device Tfq5ExpertDesc* descs [[buffer(1)]],
    const device bfloat* X_IN          [[buffer(2)]],
    const device uint* expert_inds     [[buffer(3)]],
    device half* X_ROT                 [[buffer(4)]],
    constant Tfq5MoeParams& P          [[buffer(5)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint bc = gid.x;
    const uint slot = gid.y;
    const uint row = gid.z;
    const uint c0 = bc * 128u;
    if (row >= P.rows || slot >= P.top_k || c0 >= P.k) return;

    const ulong sl = ulong(row) * P.top_k + slot;
    const uint e = expert_inds[sl];
    const Tfq5ExpertDesc desc = descs[e];
    const bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;

    const ulong src_row = (P.add_res == 0u) ? ulong(row) : sl;
    float4 vx = tfq5_load4_padded(X_IN + src_row * P.orig_k, c0, P.orig_k, lane);
    if (has_su) {
        vx.x *= float(su_ptr[c0 + lane +  0u]);
        vx.y *= float(su_ptr[c0 + lane + 32u]);
        vx.z *= float(su_ptr[c0 + lane + 64u]);
        vx.w *= float(su_ptr[c0 + lane + 96u]);
    }
    tfq5_fwht128_simd4(vx, lane);
    device half* dst = X_ROT + sl * P.k + c0;
    dst[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
}

template <uint RATE_X2>
inline void tfq5_moe_dot_rot_range(
    const device uint* W_rb,
    const device half* sc_row,
    const threadgroup half* sm_lut,
    const device half* x_rot_row,
    uint bc_start,
    uint bc_end,
    ushort sg,
    ushort lane,
    thread float& out_lo,
    thread float& out_hi
) {
    constexpr uint TW = 4u * RATE_X2;
    const uint t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = bc_start; bc < bc_end; ++bc) {
        const ulong blk_w = ulong(bc) * (64ul * TW);
        const device half* x_blk = x_rot_row + ulong(bc) * 128u;
        uint3 cur_tw = tfq5_load_lane_words<RATE_X2>(W_rb + blk_w + ulong(uint(sg)) * TW, lane);

        float blk_lo = 0.0f, blk_hi = 0.0f;
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint3 next_tw = (tc8 + 1u < 8u)
                ? tfq5_load_lane_words<RATE_X2>(W_rb + blk_w + ulong(8u * (tc8 + 1u) + uint(sg)) * TW, lane)
                : uint3(0u);
            half wv[8];
            tfq5_decode_words8_tg<RATE_X2>(cur_tw, sm_lut, lane, wv);
            cur_tw = next_tw;
            const device half* xp = x_blk + tc8 * 16u + t;
            const float x0 = float(xp[0]), x1 = float(xp[1]);
            const float x2 = float(xp[8]), x3 = float(xp[9]);
            blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
            blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
        }
        const float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
    }
    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);
    out_lo = acc_lo;
    out_hi = acc_hi;
}

// Split-K = 4 routed up_proj partial (rows == 1): 512 TGs saturating all 80 cores, 0 K-loop barriers!
// Grid: (P.n / 128, P.top_k, 4) of 256 threads.
kernel void tfq5_moe_up_sk4_partial_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16            [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device half* X_ROT           [[buffer(6)]],
    const device uint* expert_inds     [[buffer(7)]],
    device float* YR_PARTIAL           [[buffer(8)]],
    constant Tfq5MoeParams& P          [[buffer(9)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x;
    const uint slot = gid.y;
    const uint kp = gid.z;
    const uint r0 = rb * 128u;
    if (r0 >= P.n || slot >= P.top_k || kp >= 4u) return;

    threadgroup half sm_lut[2048];
    for (uint i = uint(tid); i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e = expert_inds[slot];
    const Tfq5ExpertDesc desc = descs[e];
    const uint n_bc = P.k >> 7;
    const uint bc_start = (kp * n_bc) >> 2;
    const uint bc_end   = ((kp + 1u) * n_bc) >> 2;

    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* x_rot_row = X_ROT + ulong(slot) * P.k;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    switch (r2) {
        case 3u:  tfq5_moe_dot_rot_range<3u> (W_rb, sc_row, sm_lut, x_rot_row, bc_start, bc_end, sg, lane, acc_lo, acc_hi); break;
        case 4u:  tfq5_moe_dot_rot_range<4u> (W_rb, sc_row, sm_lut, x_rot_row, bc_start, bc_end, sg, lane, acc_lo, acc_hi); break;
        case 5u:  tfq5_moe_dot_rot_range<5u> (W_rb, sc_row, sm_lut, x_rot_row, bc_start, bc_end, sg, lane, acc_lo, acc_hi); break;
        case 6u:  tfq5_moe_dot_rot_range<6u> (W_rb, sc_row, sm_lut, x_rot_row, bc_start, bc_end, sg, lane, acc_lo, acc_hi); break;
        case 7u:  tfq5_moe_dot_rot_range<7u> (W_rb, sc_row, sm_lut, x_rot_row, bc_start, bc_end, sg, lane, acc_lo, acc_hi); break;
        case 8u:  tfq5_moe_dot_rot_range<8u> (W_rb, sc_row, sm_lut, x_rot_row, bc_start, bc_end, sg, lane, acc_lo, acc_hi); break;
        case 9u:  tfq5_moe_dot_rot_range<9u> (W_rb, sc_row, sm_lut, x_rot_row, bc_start, bc_end, sg, lane, acc_lo, acc_hi); break;
        default:  tfq5_moe_dot_rot_range<10u>(W_rb, sc_row, sm_lut, x_rot_row, bc_start, bc_end, sg, lane, acc_lo, acc_hi); break;
    }

    if ((lane & 3u) == 0u) {
        const uint g = uint(lane) >> 2;
        device float* dst = YR_PARTIAL + (ulong(kp) * P.top_k + slot) * P.n + r0;
        dst[uint(sg) * 16u + g]      = acc_lo;
        dst[uint(sg) * 16u + g + 8u] = acc_hi;
    }
}

// Split-K = 4 reduce + invFWHT-128 + sv + ReLU^2 -> ACT_OUT (rows == 1..16)
// Grid: (P.n / 128, P.rows * P.top_k, 1) of 32 threads.
kernel void tfq5_moe_up_sk4_reduce_relu2_bf16(
    const device float* YR_PARTIAL     [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds     [[buffer(3)]],
    device bfloat* ACT_OUT             [[buffer(4)]],
    constant Tfq5MoeParams& P          [[buffer(5)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x;
    const uint slot = gid.y;
    const uint r0 = rb * 128u;
    const uint total_slots = P.rows * P.top_k;
    if (r0 >= P.n || slot >= total_slots) return;

    const ulong plane = ulong(total_slots) * P.n;
    const ulong off = ulong(slot) * P.n + r0;
    float4 v = float4(0.0f);
    TFQ5_UNROLL for (uint kp = 0u; kp < 4u; ++kp) {
        const device float* p = YR_PARTIAL + ulong(kp) * plane + off;
        v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);

    const uint e = expert_inds[slot];
    const Tfq5ExpertDesc desc = descs[e];
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    if (has_sv) {
        const device half* sv_ptr = su_sv + desc.sv_off;
        v.x *= float(sv_ptr[r0 + lane +  0u]);
        v.y *= float(sv_ptr[r0 + lane + 32u]);
        v.z *= float(sv_ptr[r0 + lane + 64u]);
        v.w *= float(sv_ptr[r0 + lane + 96u]);
    }
    const float4 r = max(v, float4(0.0f));
    const float4 a = r * r;
    tfq5_store4_padded(ACT_OUT + ulong(slot) * P.orig_n, r0, P.orig_n, lane, a, 0u);
}

template <uint RATE_X2, uint MAX_M>
inline void tfq5_moe_dot_rot_batched_range(
    const device uint* W_rb,
    const device half* sc_row,
    const threadgroup half* sm_lut,
    const device half* x_rot,
    const threadgroup uint* sm_slots,
    uint nb,
    uint k_stride,
    uint bc_start,
    uint bc_end,
    ushort sg,
    ushort lane,
    thread float (&out_lo)[MAX_M],
    thread float (&out_hi)[MAX_M]
) {
    constexpr uint TW = 4u * RATE_X2;
    const uint t = (uint(lane) & 3u) << 1;

    float acc_lo[MAX_M];
    float acc_hi[MAX_M];
    TFQ5_UNROLL for (uint m = 0u; m < MAX_M; ++m) {
        acc_lo[m] = 0.0f;
        acc_hi[m] = 0.0f;
    }

    for (uint bc = bc_start; bc < bc_end; ++bc) {
        const ulong blk_w = ulong(bc) * (64ul * TW);
        uint3 cur_tw = tfq5_load_lane_words<RATE_X2>(W_rb + blk_w + ulong(uint(sg)) * TW, lane);

        float blk_lo[MAX_M];
        float blk_hi[MAX_M];
        TFQ5_UNROLL for (uint m = 0u; m < MAX_M; ++m) {
            blk_lo[m] = 0.0f;
            blk_hi[m] = 0.0f;
        }

        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint3 next_tw = (tc8 + 1u < 8u)
                ? tfq5_load_lane_words<RATE_X2>(W_rb + blk_w + ulong(8u * (tc8 + 1u) + uint(sg)) * TW, lane)
                : uint3(0u);
            half wv[8];
            tfq5_decode_words8_tg<RATE_X2>(cur_tw, sm_lut, lane, wv);
            cur_tw = next_tw;
            const ulong x_off = ulong(bc) * 128u + tc8 * 16u + t;
            const float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
            const float w4 = float(wv[4]), w5 = float(wv[5]), w6 = float(wv[6]), w7 = float(wv[7]);
            for (uint m = 0u; m < MAX_M; ++m) {
                if (m < nb) {
                    const device half* xp = x_rot + ulong(sm_slots[m]) * k_stride + x_off;
                    const float x0 = float(xp[0]), x1 = float(xp[1]);
                    const float x2 = float(xp[8]), x3 = float(xp[9]);
                    blk_lo[m] = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blk_lo[m]))));
                    blk_hi[m] = fma(w4, x0, fma(w5, x1, fma(w6, x2, fma(w7, x3, blk_hi[m]))));
                }
            }
        }
        const float fsc = float(sc_row[bc]);
        TFQ5_UNROLL for (uint m = 0u; m < MAX_M; ++m) {
            acc_lo[m] = fma(blk_lo[m], fsc, acc_lo[m]);
            acc_hi[m] = fma(blk_hi[m], fsc, acc_hi[m]);
        }
    }
    TFQ5_UNROLL for (uint m = 0u; m < MAX_M; ++m) {
        acc_lo[m] += simd_shuffle_xor(acc_lo[m], 1);
        acc_lo[m] += simd_shuffle_xor(acc_lo[m], 2);
        acc_hi[m] += simd_shuffle_xor(acc_hi[m], 1);
        acc_hi[m] += simd_shuffle_xor(acc_hi[m], 2);
        out_lo[m] = acc_lo[m];
        out_hi[m] = acc_hi[m];
    }
}

template <uint RATE_X2>
inline void tfq5_moe_up_sk4_batched_dispatch(
    const device uint* W_rb,
    const device half* sc_row,
    const threadgroup half* sm_lut,
    const device half* X_ROT,
    const threadgroup uint* sm_slots,
    device float* YR_PARTIAL,
    constant Tfq5MoeParams& P,
    uint r0,
    uint nb,
    uint kp,
    uint bc_start,
    uint bc_end,
    ushort sg,
    ushort lane
) {
    const uint total_slots = P.rows * P.top_k;
    const ulong kp_base = ulong(kp) * total_slots * P.n + r0;
    const uint g = uint(lane) >> 2;
    if (nb == 1u) {
        float lo = 0.0f, hi = 0.0f;
        tfq5_moe_dot_rot_range<RATE_X2>(W_rb, sc_row, sm_lut, X_ROT + ulong(sm_slots[0]) * P.k, bc_start, bc_end, sg, lane, lo, hi);
        if ((lane & 3u) == 0u) {
            device float* dst = YR_PARTIAL + kp_base + ulong(sm_slots[0]) * P.n;
            dst[uint(sg) * 16u + g]      = lo;
            dst[uint(sg) * 16u + g + 8u] = hi;
        }
    } else if (nb <= 4u) {
        float lo[4], hi[4];
        tfq5_moe_dot_rot_batched_range<RATE_X2, 4u>(W_rb, sc_row, sm_lut, X_ROT, sm_slots, nb, P.k, bc_start, bc_end, sg, lane, lo, hi);
        if ((lane & 3u) == 0u) {
            for (uint m = 0u; m < nb; ++m) {
                device float* dst = YR_PARTIAL + kp_base + ulong(sm_slots[m]) * P.n;
                dst[uint(sg) * 16u + g]      = lo[m];
                dst[uint(sg) * 16u + g + 8u] = hi[m];
            }
        }
    } else if (nb <= 8u) {
        float lo[8], hi[8];
        tfq5_moe_dot_rot_batched_range<RATE_X2, 8u>(W_rb, sc_row, sm_lut, X_ROT, sm_slots, nb, P.k, bc_start, bc_end, sg, lane, lo, hi);
        if ((lane & 3u) == 0u) {
            for (uint m = 0u; m < nb; ++m) {
                device float* dst = YR_PARTIAL + kp_base + ulong(sm_slots[m]) * P.n;
                dst[uint(sg) * 16u + g]      = lo[m];
                dst[uint(sg) * 16u + g + 8u] = hi[m];
            }
        }
    } else {
        float lo[16], hi[16];
        tfq5_moe_dot_rot_batched_range<RATE_X2, 16u>(W_rb, sc_row, sm_lut, X_ROT, sm_slots, nb, P.k, bc_start, bc_end, sg, lane, lo, hi);
        if ((lane & 3u) == 0u) {
            for (uint m = 0u; m < nb; ++m) {
                device float* dst = YR_PARTIAL + kp_base + ulong(sm_slots[m]) * P.n;
                dst[uint(sg) * 16u + g]      = lo[m];
                dst[uint(sg) * 16u + g + 8u] = hi[m];
            }
        }
    }
}

// Batched Split-K = 4 routed up_proj partial (rows == 2..16, tile_bm <= 16):
// 0-ULP bit-identical to M=1 tfq5_moe_up_sk4_partial_f32!
// Grid: (dispatch_tiles, P.n / 128, 4) of 256 threads.
kernel void tfq5_moe_up_sk4_batched_partial_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16            [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq5ExpertDesc* descs [[buffer(5)]],
    const device half* X_ROT           [[buffer(6)]],
    const device Tfq5MoeTile* tiles    [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device float* YR_PARTIAL           [[buffer(9)]],
    constant Tfq5MoeParams& P          [[buffer(10)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.y;
    const uint kp = gid.z;
    const uint r0 = rb * 128u;
    if (r0 >= P.n || kp >= 4u) return;
    const Tfq5MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u || tl.nb > 16u) return;

    threadgroup half sm_lut[2048];
    threadgroup uint sm_slots[16];
    for (uint i = uint(tid); i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const Tfq5ExpertDesc desc = descs[tl.expert];
    const uint n_bc = P.k >> 7;
    const uint bc_start = (kp * n_bc) >> 2;
    const uint bc_end   = ((kp + 1u) * n_bc) >> 2;
    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;

    switch (r2) {
        case 3u:  tfq5_moe_up_sk4_batched_dispatch<3u> (W_rb, sc_row, sm_lut, X_ROT, sm_slots, YR_PARTIAL, P, r0, tl.nb, kp, bc_start, bc_end, sg, lane); break;
        case 4u:  tfq5_moe_up_sk4_batched_dispatch<4u> (W_rb, sc_row, sm_lut, X_ROT, sm_slots, YR_PARTIAL, P, r0, tl.nb, kp, bc_start, bc_end, sg, lane); break;
        case 5u:  tfq5_moe_up_sk4_batched_dispatch<5u> (W_rb, sc_row, sm_lut, X_ROT, sm_slots, YR_PARTIAL, P, r0, tl.nb, kp, bc_start, bc_end, sg, lane); break;
        case 6u:  tfq5_moe_up_sk4_batched_dispatch<6u> (W_rb, sc_row, sm_lut, X_ROT, sm_slots, YR_PARTIAL, P, r0, tl.nb, kp, bc_start, bc_end, sg, lane); break;
        case 7u:  tfq5_moe_up_sk4_batched_dispatch<7u> (W_rb, sc_row, sm_lut, X_ROT, sm_slots, YR_PARTIAL, P, r0, tl.nb, kp, bc_start, bc_end, sg, lane); break;
        case 8u:  tfq5_moe_up_sk4_batched_dispatch<8u> (W_rb, sc_row, sm_lut, X_ROT, sm_slots, YR_PARTIAL, P, r0, tl.nb, kp, bc_start, bc_end, sg, lane); break;
        case 9u:  tfq5_moe_up_sk4_batched_dispatch<9u> (W_rb, sc_row, sm_lut, X_ROT, sm_slots, YR_PARTIAL, P, r0, tl.nb, kp, bc_start, bc_end, sg, lane); break;
        default:  tfq5_moe_up_sk4_batched_dispatch<10u>(W_rb, sc_row, sm_lut, X_ROT, sm_slots, YR_PARTIAL, P, r0, tl.nb, kp, bc_start, bc_end, sg, lane); break;
    }
}

template <uint RATE_X2>
inline void tfq5_moe_down_fast_batched_dispatch(
    const device uint* W_rb,
    const device half* sc_row,
    const threadgroup half* sm_lut,
    const device half* ACT_ROT,
    const threadgroup uint* sm_slots,
    threadgroup float* sm_out,
    uint nb,
    uint k_stride,
    uint n_bc,
    ushort sg,
    ushort lane
) {
    const uint g = uint(lane) >> 2;
    if (nb == 1u) {
        float lo = 0.0f, hi = 0.0f;
        tfq5_moe_dot_rot_range<RATE_X2>(W_rb, sc_row, sm_lut, ACT_ROT + ulong(sm_slots[0]) * k_stride, 0u, n_bc, sg, lane, lo, hi);
        if ((lane & 3u) == 0u) {
            sm_out[uint(sg) * 16u + g]      = lo;
            sm_out[uint(sg) * 16u + g + 8u] = hi;
        }
    } else if (nb <= 4u) {
        float lo[4], hi[4];
        tfq5_moe_dot_rot_batched_range<RATE_X2, 4u>(W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, nb, k_stride, 0u, n_bc, sg, lane, lo, hi);
        if ((lane & 3u) == 0u) {
            for (uint m = 0u; m < nb; ++m) {
                sm_out[m * 128u + uint(sg) * 16u + g]      = lo[m];
                sm_out[m * 128u + uint(sg) * 16u + g + 8u] = hi[m];
            }
        }
    } else if (nb <= 8u) {
        float lo[8], hi[8];
        tfq5_moe_dot_rot_batched_range<RATE_X2, 8u>(W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, nb, k_stride, 0u, n_bc, sg, lane, lo, hi);
        if ((lane & 3u) == 0u) {
            for (uint m = 0u; m < nb; ++m) {
                sm_out[m * 128u + uint(sg) * 16u + g]      = lo[m];
                sm_out[m * 128u + uint(sg) * 16u + g + 8u] = hi[m];
            }
        }
    } else {
        float lo[16], hi[16];
        tfq5_moe_dot_rot_batched_range<RATE_X2, 16u>(W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, nb, k_stride, 0u, n_bc, sg, lane, lo, hi);
        if ((lane & 3u) == 0u) {
            for (uint m = 0u; m < nb; ++m) {
                sm_out[m * 128u + uint(sg) * 16u + g]      = lo[m];
                sm_out[m * 128u + uint(sg) * 16u + g + 8u] = hi[m];
            }
        }
    }
}

// Fast Pre-FWHT Batched Routed down_proj -> FP32 (rows == 2..16, tile_bm <= 16):
// 0 K-loop barriers, word-prefetch + TG LUT, 0-ULP bit-identical to M=1 tfq5_moe_down_fast_f32!
// Grid: (dispatch_tiles, P.n / 128, 1) of 256 threads.
kernel void tfq5_moe_down_fast_batched_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device half* ACT_ROT         [[buffer(7)]],
    const device Tfq5MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device float* Y_OUT                [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.y;
    const uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    const Tfq5MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u || tl.nb > 16u) return;

    threadgroup half sm_lut[2048];
    threadgroup float sm_out[16 * 128];
    threadgroup uint sm_slots[16];
    for (uint i = uint(tid); i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const Tfq5ExpertDesc desc = descs[tl.expert];
    const uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;

    switch (r2) {
        case 3u:  tfq5_moe_down_fast_batched_dispatch<3u> (W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, sm_out, tl.nb, P.k, n_bc, sg, lane); break;
        case 4u:  tfq5_moe_down_fast_batched_dispatch<4u> (W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, sm_out, tl.nb, P.k, n_bc, sg, lane); break;
        case 5u:  tfq5_moe_down_fast_batched_dispatch<5u> (W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, sm_out, tl.nb, P.k, n_bc, sg, lane); break;
        case 6u:  tfq5_moe_down_fast_batched_dispatch<6u> (W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, sm_out, tl.nb, P.k, n_bc, sg, lane); break;
        case 7u:  tfq5_moe_down_fast_batched_dispatch<7u> (W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, sm_out, tl.nb, P.k, n_bc, sg, lane); break;
        case 8u:  tfq5_moe_down_fast_batched_dispatch<8u> (W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, sm_out, tl.nb, P.k, n_bc, sg, lane); break;
        case 9u:  tfq5_moe_down_fast_batched_dispatch<9u> (W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, sm_out, tl.nb, P.k, n_bc, sg, lane); break;
        default:  tfq5_moe_down_fast_batched_dispatch<10u>(W_rb, sc_row, sm_lut, ACT_ROT, sm_slots, sm_out, tl.nb, P.k, n_bc, sg, lane); break;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;
    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = sm_out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[r0 + lane +  0u]);
            v.y *= float(sv_ptr[r0 + lane + 32u]);
            v.z *= float(sv_ptr[r0 + lane + 64u]);
            v.w *= float(sv_ptr[r0 + lane + 96u]);
        }
        device float* dst = Y_OUT + ulong(sm_slots[rl]) * P.orig_n;
        const uint i0 = r0 + uint(lane);
        if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
        if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
        if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
        if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
    }
}

// Fast Pre-FWHT Routed down_proj -> FP32 (rows == 1): 512 TGs, 0 K-loop barriers, word-prefetch + TG LUT!
// 0-ULP bit-identical to tfq5_moe_down_f32!
// Grid: (P.n / 128, P.top_k, 1) of 256 threads.
kernel void tfq5_moe_down_fast_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device half* ACT_ROT         [[buffer(7)]],
    const device uint* expert_inds     [[buffer(8)]],
    device float* Y_OUT                [[buffer(9)]],
    constant Tfq5MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x;
    const uint slot = gid.y;
    const uint r0 = rb * 128u;
    if (r0 >= P.n || slot >= P.top_k) return;

    threadgroup half sm_lut[2048];
    threadgroup float sm_out[128];
    for (uint i = uint(tid); i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e = expert_inds[slot];
    const Tfq5ExpertDesc desc = descs[e];
    const uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* x_rot_row = ACT_ROT + ulong(slot) * P.k;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    switch (r2) {
        case 3u:  tfq5_moe_dot_rot_range<3u> (W_rb, sc_row, sm_lut, x_rot_row, 0u, n_bc, sg, lane, acc_lo, acc_hi); break;
        case 4u:  tfq5_moe_dot_rot_range<4u> (W_rb, sc_row, sm_lut, x_rot_row, 0u, n_bc, sg, lane, acc_lo, acc_hi); break;
        case 5u:  tfq5_moe_dot_rot_range<5u> (W_rb, sc_row, sm_lut, x_rot_row, 0u, n_bc, sg, lane, acc_lo, acc_hi); break;
        case 6u:  tfq5_moe_dot_rot_range<6u> (W_rb, sc_row, sm_lut, x_rot_row, 0u, n_bc, sg, lane, acc_lo, acc_hi); break;
        case 7u:  tfq5_moe_dot_rot_range<7u> (W_rb, sc_row, sm_lut, x_rot_row, 0u, n_bc, sg, lane, acc_lo, acc_hi); break;
        case 8u:  tfq5_moe_dot_rot_range<8u> (W_rb, sc_row, sm_lut, x_rot_row, 0u, n_bc, sg, lane, acc_lo, acc_hi); break;
        case 9u:  tfq5_moe_dot_rot_range<9u> (W_rb, sc_row, sm_lut, x_rot_row, 0u, n_bc, sg, lane, acc_lo, acc_hi); break;
        default:  tfq5_moe_dot_rot_range<10u>(W_rb, sc_row, sm_lut, x_rot_row, 0u, n_bc, sg, lane, acc_lo, acc_hi); break;
    }

    if ((lane & 3u) == 0u) {
        const uint g = uint(lane) >> 2;
        sm_out[uint(sg) * 16u + g]      = acc_lo;
        sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
        if (has_sv) {
            const device half* sv_ptr = su_sv + desc.sv_off;
            v.x *= float(sv_ptr[r0 + lane +  0u]);
            v.y *= float(sv_ptr[r0 + lane + 32u]);
            v.z *= float(sv_ptr[r0 + lane + 64u]);
            v.w *= float(sv_ptr[r0 + lane + 96u]);
        }
        device float* dst = Y_OUT + ulong(slot) * P.orig_n;
        const uint i0 = r0 + uint(lane);
        if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
        if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
        if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
        if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
    }
}
