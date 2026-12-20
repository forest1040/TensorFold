// Parallel router selection and grouping kernels for router_gemv.cu, inside namespace dsv41_rg.
#pragma once

constexpr int GROUP16_INTS = 2 * GE_MAX + PICKS_MAX + 16;

// Finalizes one row's normalized (and optionally pruned / fp16-rounded) picks and weights on lane 0.
__device__ __forceinline__ void select_finalize(const Args& a, int r, const float (&sp)[KMAX], const int (&ip)[KMAX],
                                                float total, int* psh_row, float* wsh_row) {
    int* pick_out = a.pick + (size_t)r * a.slots;
    float* wts_out = a.wts + (size_t)r * a.slots;
    const float denom = __fadd_rn(total, a.eps);
    if (a.prune.on) {
#pragma unroll
        for (int t = 0; t < KMAX; ++t) {
            if (t >= a.K) break;
            psh_row[t] = ip[t];
            wsh_row[t] = __fmul_rn(a.scale, __fdiv_rn(sp[t], denom));
        }
        prune_pass(a.prune, a.K, a.kit, psh_row, wsh_row, psh_row);
#pragma unroll
        for (int t = 0; t < KMAX; ++t) {
            if (t >= a.K) break;
            pick_out[t] = psh_row[t];
            wts_out[t] = wsh_row[t];
        }
    } else {
#pragma unroll
        for (int t = 0; t < KMAX; ++t) {
            if (t >= a.K) break;
            float w = __fmul_rn(a.scale, __fdiv_rn(sp[t], denom));
            if (a.kit) w = __half2float(__float2half_rn(w));
            pick_out[t] = ip[t];
            wts_out[t] = w;
            psh_row[t] = ip[t];
        }
    }
    if (a.slots > a.K) {
        pick_out[a.K] = a.E;
        wts_out[a.K] = 1.0f;
        psh_row[a.K] = a.E;
    }
}

// Extracts one warp's top-K under strict total order (score desc, id asc), storing into (out_ch, out_s, out_e).
template <int PER>
__device__ __forceinline__ void warp_topk_slice(const float* lg, const float* __restrict__ bias, int E, int K, int rw,
                                                int lane, float* out_ch, float* out_s, int* out_e) {
    float s[PER], ch[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int e = (rw * PER + i) * 32 + lane;
        s[i] = e < E ? __ldcg(lg + e) : 0.0f;
        ch[i] = e < E ? __ldg(bias + e) : -INFINITY;
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        if ((rw * PER + i) * 32 + lane < E) {
            const float sv = __fsqrt_rn(softplus(s[i]));
            ch[i] = __fadd_rn(sv, ch[i]);
            s[i] = sv;
        }
    }
#pragma unroll
    for (int t = 0; t < KMAX; ++t) {
        if (t >= K) break;
        float bv = -INFINITY, bs = 0.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = (rw * PER + i) * 32 + lane;
            if (ch[i] > bv) { bv = ch[i]; bs = s[i]; bi = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float os = __shfl_xor_sync(0xffffffffu, bs, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bs = os; bi = oi; }
        }
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if ((rw * PER + i) * 32 + lane == bi) ch[i] = -INFINITY;
        if (lane == 0) { out_ch[t] = bv; out_s[t] = bs; out_e[t] = bi; }
    }
}

// Merges nc <= 32 * CM per-warp top-K candidates in one warp under strict total order (score desc, id asc).
template <int CM>
__device__ __forceinline__ void warp_merge_cands(const float* cch, const float* cs, const int* ce, int nc, int K,
                                                 int lane, float (&sp)[KMAX], int (&ip)[KMAX], float& total) {
    float bv_arr[CM], bs_arr[CM];
    int bi_arr[CM];
#pragma unroll
    for (int i = 0; i < CM; ++i) {
        const int c = lane + 32 * i;
        if (c < nc) {
            bv_arr[i] = cch[c];
            bs_arr[i] = cs[c];
            bi_arr[i] = ce[c];
        } else {
            bv_arr[i] = -INFINITY;
            bs_arr[i] = 0.0f;
            bi_arr[i] = 0x7fffffff;
        }
    }
    total = 0.0f;
#pragma unroll
    for (int t = 0; t < KMAX; ++t) {
        if (t >= K) break;
        float bv = -INFINITY, bs = 0.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < CM; ++i)
            if (bv_arr[i] > bv || (bv_arr[i] == bv && bi_arr[i] < bi)) {
                bv = bv_arr[i]; bs = bs_arr[i]; bi = bi_arr[i];
            }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float os = __shfl_xor_sync(0xffffffffu, bs, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bs = os; bi = oi; }
        }
#pragma unroll
        for (int i = 0; i < CM; ++i)
            if (bi_arr[i] == bi) { bv_arr[i] = -INFINITY; bi_arr[i] = 0x7fffffff; }
        sp[t] = bs;
        ip[t] = bi;
        total = __fadd_rn(total, bs);
    }
}

// Single-CTA 16-warp selection + optional grouping for R <= 16 (WPR warps a row, exact total order).
template <int WPR>
__global__ void __launch_bounds__(512) select_group_kernel(const Args a) {
    constexpr int PER = EPL / WPR;
    constexpr int CM = (WPR * KMAX + 31) / 32;
    static_assert(EPL % WPR == 0 && WPR >= 1 && WPR <= 16, "WPR divides 16");
    __shared__ union {
        struct {
            float ch[16 * KMAX];
            float s[16 * KMAX];
            int e[16 * KMAX];
        } cand;
        int gsh[GROUP16_INTS];
    } sh;
    __shared__ int psh[PICKS_MAX];
    __shared__ float wsh[16][KMAX];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = warp / WPR, rw = warp % WPR;
    if constexpr (WPR == 1) {
        if (r < a.R) {
            const float* lg = a.lg + (size_t)r * a.E;
            float s[EPL], ch[EPL];
#pragma unroll
            for (int i = 0; i < EPL; ++i) {
                const int e = lane + 32 * i;
                s[i] = e < a.E ? __ldcg(lg + e) : 0.0f;
                ch[i] = e < a.E ? __ldg(a.bias + e) : -INFINITY;
            }
#pragma unroll
            for (int i = 0; i < EPL; ++i) {
                if (lane + 32 * i < a.E) {
                    const float sv = __fsqrt_rn(softplus(s[i]));
                    ch[i] = __fadd_rn(sv, ch[i]);
                    s[i] = sv;
                }
            }
            float sp[KMAX];
            int ip[KMAX];
            float total = 0.0f;
#pragma unroll
            for (int t = 0; t < KMAX; ++t) {
                if (t >= a.K) break;
                float bv = -INFINITY, bs = 0.0f;
                int bi = 0x7fffffff;
#pragma unroll
                for (int i = 0; i < EPL; ++i)
                    if (ch[i] > bv) { bv = ch[i]; bs = s[i]; bi = lane + 32 * i; }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const float os = __shfl_xor_sync(0xffffffffu, bs, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bs = os; bi = oi; }
                }
#pragma unroll
                for (int i = 0; i < EPL; ++i)
                    if (lane + 32 * i == bi) ch[i] = -INFINITY;
                sp[t] = bs;
                ip[t] = bi;
                total = __fadd_rn(total, bs);
            }
            if (lane == 0) select_finalize(a, r, sp, ip, total, psh + r * a.slots, wsh[r]);
        }
    } else {
        const int base = r * WPR * KMAX;
        if (r < a.R) {
            const int off = base + rw * a.K;
            warp_topk_slice<PER>(a.lg + (size_t)r * a.E, a.bias, a.E, a.K, rw, lane,
                                 sh.cand.ch + off, sh.cand.s + off, sh.cand.e + off);
        }
        __syncthreads();
        if (r < a.R && rw == 0) {
            float sp[KMAX];
            int ip[KMAX];
            float total = 0.0f;
            warp_merge_cands<CM>(sh.cand.ch + base, sh.cand.s + base, sh.cand.e + base,
                                 WPR * a.K, a.K, lane, sp, ip, total);
            if (lane == 0) select_finalize(a, r, sp, ip, total, psh + r * a.slots, wsh[r]);
        }
    }
    if (a.group) {
        __syncthreads();
        group_rows<16>(a, psh, sh.gsh, tid);
    }
}

constexpr int SEL_ROW_WARPS = 8;

// Multi-row vectorized selection for group == 0: 1 warp per row, 8 warps per CTA, exact (score desc, id asc).
__global__ void __launch_bounds__(SEL_ROW_WARPS * 32) select_row_kernel(const Args a) {
    __shared__ int psh[SEL_ROW_WARPS][KMAX + 1];
    __shared__ float wsh[SEL_ROW_WARPS][KMAX];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = blockIdx.x * SEL_ROW_WARPS + warp;
    if (r >= a.R) return;
    const float* lg = a.lg + (size_t)r * a.E;
    const bool vec4 = ((a.E & 3) == 0) && ((reinterpret_cast<uintptr_t>(lg) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(a.bias) & 15u) == 0u);
    float s[EPL], ch[EPL];
    if (vec4) {
#pragma unroll
        for (int p = 0; p < EPL / 4; ++p) {
            const int e0 = p * 128 + lane * 4;
            if (e0 < a.E) {
                const float4 lv = __ldcg(reinterpret_cast<const float4*>(lg + e0));
                const float4 bv = __ldg(reinterpret_cast<const float4*>(a.bias + e0));
                s[p * 4 + 0] = lv.x; s[p * 4 + 1] = lv.y; s[p * 4 + 2] = lv.z; s[p * 4 + 3] = lv.w;
                ch[p * 4 + 0] = bv.x; ch[p * 4 + 1] = bv.y; ch[p * 4 + 2] = bv.z; ch[p * 4 + 3] = bv.w;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) { s[p * 4 + q] = 0.0f; ch[p * 4 + q] = -INFINITY; }
            }
        }
#pragma unroll
        for (int p = 0; p < EPL / 4; ++p) {
            if (p * 128 + lane * 4 < a.E) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float sv = __fsqrt_rn(softplus(s[p * 4 + q]));
                    ch[p * 4 + q] = __fadd_rn(sv, ch[p * 4 + q]);
                    s[p * 4 + q] = sv;
                }
            }
        }
    } else {
#pragma unroll
        for (int p = 0; p < EPL / 4; ++p) {
            const int e0 = p * 128 + lane * 4;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int e = e0 + q;
                if (e < a.E) {
                    const float sv = __fsqrt_rn(softplus(__ldcg(lg + e)));
                    s[p * 4 + q] = sv;
                    ch[p * 4 + q] = __fadd_rn(sv, __ldg(a.bias + e));
                } else {
                    s[p * 4 + q] = 0.0f;
                    ch[p * 4 + q] = -INFINITY;
                }
            }
        }
    }
    float sp[KMAX];
    int ip[KMAX];
    float total = 0.0f;
#pragma unroll
    for (int t = 0; t < KMAX; ++t) {
        if (t >= a.K) break;
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int p = 0; p < EPL / 4; ++p) {
            const int e0 = p * 128 + lane * 4;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (ch[p * 4 + q] > bv) { bv = ch[p * 4 + q]; bi = e0 + q; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int p = 0; p < EPL / 4; ++p) {
            const int e0 = p * 128 + lane * 4;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (e0 + q == bi) { mine = s[p * 4 + q]; ch[p * 4 + q] = -INFINITY; }
        }
        const float bs = (bi == 0x7fffffff) ? 0.0f : __shfl_sync(0xffffffffu, mine, (bi >> 2) & 31);
        sp[t] = bs;
        ip[t] = bi;
        total = __fadd_rn(total, bs);
    }
    if (lane == 0) select_finalize(a, r, sp, ip, total, psh[warp], wsh[warp]);
}
