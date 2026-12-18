// tf_ink2_mix with a thread's columns in registers (C <= 2560): ops.cu includes it after mix.cuh.
#pragma once
#include "common/warp_scatter.cuh"

constexpr int kMixRegCols = 5;  // columns a thread holds: C <= kMixRegCols x 512 (ops.zig mix_reg_width)

// mixRow's sums and roundings with one load of each input: thread t holds columns t + 512 k, sources in slots
template <int KC>
__device__ __forceinline__ void mixRowReg(const MixArgs& a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Volta sm_70 zero-spill compact register path (<=48 regs -> 2 CTAs/SM, 0 LDL/STL spills, bit-exact reductions).
    constexpr int kN = kMaxBlocks + 1, kQ = kMaxQueries;
    constexpr int kPairs = (kMaxBlocks + 1) / 2;
    __shared__ float sh[16 * kN * kQ];
    __shared__ float wts[kQ][kN];
    __shared__ float rr[kN];
    __shared__ float rq[kQ];
    const size_t row = blockIdx.x;
    const int C = a.C, nb = a.n_blocks, n = nb + 1, t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    auto wsum = [](float v) -> float {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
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
    if (!a.query) {
        float s0 = 0.0f;
#pragma unroll
        for (int k = 0; k < KC; ++k) s0 += xp[k] * xp[k];
        s0 = wsum(s0);
        if (lane == 0) sh[warp] = s0;
        __syncthreads();
        if (t < 32) {
            float tot = (t < 16) ? sh[t] : 0.0f;
            tot = wsum(tot);
            if (t == 0) rq[0] = rsqrtf(tot / C + a.eps);
        }
        __syncthreads();
        const float r = rq[0];
        uint16_t* o = a.out + row * C;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c < C) o[c] = tobf(bf(a.norm[0][c]) * (xp[k] * r));
        }
        return;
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
    // Pass 1: per-source sum of squares (one source at a time -> 1 reg!)
    for (int j = 0; j < n; ++j) {
        float sj = 0.0f;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const float xv = getx(j, k);
            sj += xv * xv;
        }
        sj = wsum(sj);
        if (lane == 0) sh[j * 16 + warp] = sj;
    }
    __syncthreads();
    if (warp < n) {
        float tot = (lane < 16) ? sh[warp * 16 + lane] : 0.0f;
        tot = wsum(tot);
        if (lane == 0) rr[warp] = rsqrtf(tot / C + 1e-6f);
    }
    __syncthreads();
    // Pass 2: query-source dots using __ldg(a.query) (0 qc regs!)
    for (int j = 0; j < n; ++j) {
        const float rj = rr[j];
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c < C) {
                const float nv = getx(j, k) * rj;
                d0 += __ldg(a.query + c) * nv;
                if (a.nq > 1) d1 += __ldg(a.query + static_cast<size_t>(C) + c) * nv;
                if (a.nq > 2) d2 += __ldg(a.query + static_cast<size_t>(2) * C + c) * nv;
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
        if (lane == 0) wts[q][j] = tot * rsqrtf(static_cast<float>(C));
    }
    __syncthreads();
    if (t < a.nq) {
        float* l = wts[t];
        float m = -INFINITY, s = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) s += expf(l[j] - m);
        for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / s;
    }
    __syncthreads();
    // Pass 3: sequential per-query mix + RMSNorm + BF16 write (5 regs instead of 15!)
    for (int q = 0; q < a.nq; ++q) {
        float hq[KC];
        float sq = 0.0f;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            float h = 0.0f;
            if (c < C) {
                for (int j = 0; j < n; ++j) h += wts[q][j] * (getx(j, k) * rr[j]);
            }
            sq += h * h;
            hq[k] = h;
        }
        sq = wsum(sq);
        if (lane == 0) sh[warp] = sq;
        __syncthreads();
        if (t < 32) {
            float tot = (t < 16) ? sh[t] : 0.0f;
            tot = wsum(tot);
            if (t == 0) rq[q] = rsqrtf(tot / C + a.eps);
        }
        __syncthreads();
        const float r = rq[q];
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c < C) o[c] = tobf(bf(a.norm[q][c]) * (hq[k] * r));
        }
    }
    return;
#else
    constexpr int kN = kMaxBlocks + 1, kQ = kMaxQueries;
    __shared__ float sh[32 * kN * kQ];
    __shared__ float wts[kQ][kN];
    __shared__ float rr[kN];
    __shared__ float rq[kQ];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1, t = threadIdx.x;
    // slot p < kMaxBlocks holds block p, slot kMaxBlocks the partial: source n_blocks, the last in every sum
    const auto on = [&](int p) { return p < a.n_blocks || p == kMaxBlocks; };
    const auto lg = [&](int p) { return p < kMaxBlocks ? p : a.n_blocks; };
    float x[kN][KC];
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
    }
    if (a.query) {
        float qc[kQ][KC];
#pragma unroll
        for (int k = 0; k < KC; ++k)
#pragma unroll
            for (int q = 0; q < kQ; ++q)
                qc[q][k] = q < a.nq && t + k * 512 < C ? a.query[static_cast<size_t>(q) * C + t + k * 512] : 0.0f;
        float ss[kN] = {};
#pragma unroll
        for (int k = 0; k < KC; ++k)
            if (t + k * 512 < C)
#pragma unroll
                for (int j = 0; j < kN; ++j)
                    if (on(j)) ss[j] += x[j][k] * x[j][k];
        tf_common::block_sums_stage1(ss, sh, on);
        __syncthreads();
        if (t < 32) {
            const float tot = tf_common::block_sums_stage2<kN>(sh);
            if (t < kN && on(t)) rr[lg(t)] = rsqrtf(tot / C + 1e-6f);
        }
        __syncthreads();
        float v[kN * kQ] = {};
        const auto live = [&](int i) { return on(i / kQ) && i % kQ < a.nq; };
#pragma unroll
        for (int k = 0; k < KC; ++k)
            if (t + k * 512 < C)
#pragma unroll
                for (int j = 0; j < kN; ++j)
                    if (on(j)) {
                        const float normalized = x[j][k] * rr[lg(j)];
#pragma unroll
                        for (int q = 0; q < kQ; ++q)
                            if (q < a.nq) v[j * kQ + q] += qc[q][k] * normalized;
                    }
        tf_common::block_sums_stage1(v, sh, live);
        __syncthreads();
        if (t < 32) {
            const float tot = tf_common::block_sums_stage2<kN * kQ>(sh);
            if (t < kN * kQ && live(t)) wts[t % kQ][lg(t / kQ)] = tot * rsqrtf(static_cast<float>(C));
            __syncwarp();
            if (t < a.nq) {  // mixRow's softmax, a thread a query, over the sources in order
                float* l = wts[t];
                float m = -INFINITY, s = 0.0f;
                for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
                for (int j = 0; j < n; ++j) s += expf(l[j] - m);
                for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / s;
            }
        }
        __syncthreads();
    }
    float s[kQ] = {0.0f, 0.0f, 0.0f};
    float hc[kQ][KC];
#pragma unroll
    for (int k = 0; k < KC; ++k) {
        const int c = t + k * 512;
        float h[kQ] = {0.0f, 0.0f, 0.0f};
        if (c < C) {
            if (a.query) {
#pragma unroll
                for (int j = 0; j < kN; ++j)
                    if (on(j))
#pragma unroll
                        for (int q = 0; q < kQ; ++q)
                            if (q < a.nq) h[q] += wts[q][lg(j)] * (x[j][k] * rr[lg(j)]);
            } else {
                h[0] = x[kMaxBlocks][k];
            }
        }
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            s[q] += h[q] * h[q];  // columns past C add 0.0f * 0.0f, as in mixRow
            hc[q][k] = h[q];
        }
    }
    const auto qlive = [&](int q) { return q < a.nq; };
    tf_common::block_sums_stage1(s, sh, qlive);
    __syncthreads();
    if (t < 32) {
        const float tot = tf_common::block_sums_stage2<kQ>(sh);
        if (t < a.nq) rq[t] = rsqrtf(tot / C + a.eps);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        if (q >= a.nq) break;
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const int c = t + k * 512;
            if (c < C) o[c] = tobf(bf(a.norm[q][c]) * (hc[q][k] * rq[q]));
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_reg(const MixArgs a) { mixRowReg<kMixRegCols>(a); }

extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_roles_reg(const MixRoles r) {
    mixRowReg<kMixRegCols>(r.a[blockIdx.z]);
}
