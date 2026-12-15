// tf_ink2_loop_ar with a thread's columns in registers (C <= 2560): loop_math.cu includes it after ar().
#pragma once
#include "common/warp_scatter.cuh"

namespace ink2l {

constexpr int kArRegCols = 5;  // columns a thread holds: C <= kArRegCols x 512 (loop_math_cuda.zig ar_reg_width)

// ar()'s sums and roundings with one load of each input and one block reduction a pass for all sources and queries
template <int KC>
__device__ __forceinline__ void arReg(const ArArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Volta sm_70 zero-spill compact register path (<=48 regs -> 2 CTAs/SM, 0 LDL/STL spills, IEEE-rounded).
    constexpr int kN = kMaxBlocks + 1, kQ = kMaxQueries;
    constexpr int kPairs = (kMaxBlocks + 1) / 2;
    __shared__ float sh[16 * kN * kQ];
    __shared__ float wts[kQ][kN];
    __shared__ float rr[kN];
    const size_t row = blockIdx.x;
    const int nb = a.n_blocks, n = nb + 1, t = threadIdx.x, C = a.C;
    const int lane = t & 31, warp = t >> 5;
    auto wsum = [](float v) -> float {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
        return v;
    };
    float xp[KC];
#pragma unroll
    for (int k = 0; k < KC; ++k) {
        const int c = t + k * 512;
        float v = 0.0f;
        if (c < C) {
            v = a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                               : static_cast<const float*>(a.partial)[row * C + c];
        }
        xp[k] = v;
    }
    uint32_t xpair[kPairs][KC];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        const int j0 = p * 2, j1 = p * 2 + 1;
        const bool h0 = j0 < nb, h1 = j1 < nb;
        if (!h0) {
#pragma unroll
            for (int k = 0; k < KC; ++k) xpair[p][k] = 0u;
            continue;
        }
        const uint16_t* b0 = a.blocks[j0] + row * C;
        const uint16_t* b1 = h1 ? (a.blocks[j1] + row * C) : nullptr;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c < C) {
                const uint32_t u0 = b0[c];
                const uint32_t u1 = h1 ? static_cast<uint32_t>(b1[c]) : 0u;
                xpair[p][k] = u0 | (u1 << 16);
            } else {
                xpair[p][k] = 0u;
            }
        }
    }
    auto getx = [&](int j, int k) -> float {
        if (j == nb) return xp[k];
        const uint32_t u = xpair[j >> 1][k];
        return __uint_as_float((j & 1) ? (u & 0xFFFF0000u) : ((u & 0xFFFFu) << 16));
    };
    for (int j = 0; j < n; ++j) {
        float sj = 0.0f;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const float xv = getx(j, k);
            sj = __fmaf_rn(xv, xv, sj);
        }
        sj = wsum(sj);
        if (lane == 0) sh[j * 16 + warp] = sj;
    }
    __syncthreads();
    if (warp < n) {
        float tot = (lane < 16) ? sh[warp * 16 + lane] : 0.0f;
        tot = wsum(tot);
        if (lane == 0) rr[warp] = rsqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(C)), a.eps));
    }
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        const float rj = rr[j];
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c < C) {
                const float nv = __fmul_rn(getx(j, k), rj);
                d0 = __fmaf_rn(__ldg(a.query + c), nv, d0);
                if (a.nq > 1) d1 = __fmaf_rn(__ldg(a.query + static_cast<size_t>(C) + c), nv, d1);
                if (a.nq > 2) d2 = __fmaf_rn(__ldg(a.query + static_cast<size_t>(2) * C + c), nv, d2);
            }
        }
        d0 = wsum(d0);
        if (lane == 0) sh[(j * kQ + 0) * 16 + warp] = d0;
        if (a.nq > 1) {
            d1 = wsum(d1);
            if (lane == 0) sh[(j * kQ + 1) * 16 + warp] = d1;
        }
        if (a.nq > 2) {
            d2 = wsum(d2);
            if (lane == 0) sh[(j * kQ + 2) * 16 + warp] = d2;
        }
    }
    __syncthreads();
    const int n_pairs = n * a.nq;
    for (int idx = warp; idx < n_pairs; idx += 16) {
        const int j = idx / a.nq, q = idx % a.nq;
        float tot = (lane < 16) ? sh[(j * kQ + q) * 16 + lane] : 0.0f;
        tot = wsum(tot);
        if (lane == 0) wts[q][j] = __fmul_rn(tot, queryScale(C));
    }
    __syncthreads();
    if (t < a.nq) {
        float* l = wts[t];
        float m = -INFINITY, d = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
        for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
    }
    __syncthreads();
    for (int q = 0; q < a.nq; ++q) {
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c >= C) continue;
            float h = 0.0f;
            for (int j = 0; j < n; ++j) h = __fmaf_rn(wts[q][j], __fmul_rn(getx(j, k), rr[j]), h);
            out[c] = h;
        }
    }
    return;
#else
    constexpr int kN = kMaxBlocks + 1, kQ = kMaxQueries;
    __shared__ float sh[32 * kN * kQ];
    __shared__ float wts[kQ][kN];
    __shared__ float rr[kN];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1, t = threadIdx.x, C = a.C;
    // slot p < kMaxBlocks holds block p, slot kMaxBlocks the partial: source n_blocks, the last in every sum
    const auto on = [&](int p) { return p < a.n_blocks || p == kMaxBlocks; };
    const auto lg = [&](int p) { return p < kMaxBlocks ? p : a.n_blocks; };
    float x[kN][KC], qc[kQ][KC];
#pragma unroll
    for (int k = 0; k < KC; ++k) {
        const int c = t + k * 512;
#pragma unroll
        for (int j = 0; j < kN; ++j) {
            float v = 0.0f;
            if (c < C) {
                if (j < a.n_blocks) v = bf(a.blocks[j][row * C + c]);
                else if (j == kMaxBlocks)
                    v = a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                                       : static_cast<const float*>(a.partial)[row * C + c];
            }
            x[j][k] = v;
        }
#pragma unroll
        for (int q = 0; q < kQ; ++q) qc[q][k] = q < a.nq && c < C ? a.query[static_cast<size_t>(q) * C + c] : 0.0f;
    }
    float ss[kN] = {};
#pragma unroll
    for (int k = 0; k < KC; ++k)
        if (t + k * 512 < C)
#pragma unroll
            for (int j = 0; j < kN; ++j)
                if (on(j)) ss[j] = __fmaf_rn(x[j][k], x[j][k], ss[j]);
    tf_common::block_sums_stage1(ss, sh, on);
    __syncthreads();
    if (t < 32) {
        const float tot = tf_common::block_sums_stage2<kN>(sh);
        if (t < kN && on(t)) rr[lg(t)] = rsqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(C)), a.eps));
    }
    __syncthreads();
    float dots[kN * kQ] = {};
    const auto live = [&](int i) { return on(i / kQ) && i % kQ < a.nq; };
#pragma unroll
    for (int k = 0; k < KC; ++k)
        if (t + k * 512 < C)
#pragma unroll
            for (int j = 0; j < kN; ++j)
                if (on(j)) {
                    const float normalized = __fmul_rn(x[j][k], rr[lg(j)]);
#pragma unroll
                    for (int q = 0; q < kQ; ++q)
                        if (q < a.nq) dots[j * kQ + q] = __fmaf_rn(qc[q][k], normalized, dots[j * kQ + q]);
                }
    tf_common::block_sums_stage1(dots, sh, live);
    __syncthreads();
    if (t < 32) {
        const float tot = tf_common::block_sums_stage2<kN * kQ>(sh);
        if (t < kN * kQ && live(t)) wts[t % kQ][lg(t / kQ)] = __fmul_rn(tot, queryScale(C));
        __syncwarp();
        if (t < a.nq) {  // ar()'s softmax, a thread a query, over the sources in order
            float* l = wts[t];
            float m = -INFINITY, d = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
            for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        if (q >= a.nq) break;
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c >= C) continue;
            float h = 0.0f;
#pragma unroll
            for (int j = 0; j < kN; ++j)
                if (on(j)) h = __fmaf_rn(wts[q][lg(j)], __fmul_rn(x[j][k], rr[lg(j)]), h);
            out[c] = h;
        }
    }
#endif
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar_reg(const ink2l::ArArgs a) {
    ink2l::arReg<ink2l::kArRegCols>(a);
}
