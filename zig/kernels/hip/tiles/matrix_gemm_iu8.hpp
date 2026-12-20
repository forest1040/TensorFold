#pragma once

// gfx11 Wave32 iu8 WMMA prefill GEMM (A8W4 / A8W6, BM=128, BN=128, BK=64, group=64, M >= 128):
// Matches affine_wmma_skew's 128x128 data reuse & band_tile L2 swizzling with HALF the LDS (16 KiB double-buffered
// XOR-swizzled int8 smA, ZERO smW LDS) + wave-register Q4/Q6 unpack feeding v_wmma_i32_16x16x16_iu8_w32 (2x BF16 TOPS).

#include "common/wmma.hpp"
#include "tiles/gemm.hpp"
#include "tiles/plan.hpp"

namespace tf {
namespace rocm {

typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t iu8_quant_f4(float a, float b, float c, float d, float inv_sc) {
    auto q = [&](float v) -> uint32_t {
        int iv = __float2int_rn(v * inv_sc);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv)));
    };
    return q(a) | (q(b) << 8u) | (q(c) << 16u) | (q(d) << 24u);
}

__device__ __forceinline__ i32x4 iu8_unpack_q6_u3(uint32_t u0, uint32_t u1, uint32_t u2) {
    const uint32_t b0 = u0 & 0xFFFFFFu;
    const uint32_t b1 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
    const uint32_t b2 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
    const uint32_t b3 = u2 >> 8u;
    auto pack4 = [](uint32_t b) -> int {
        const uint32_t p = (b & 63u) | (((b >> 6u) & 63u) << 8u) | (((b >> 12u) & 63u) << 16u) |
                           (((b >> 18u) & 63u) << 24u);
        return static_cast<int>(p);
    };
    return i32x4{pack4(b0), pack4(b1), pack4(b2), pack4(b3)};
}

__device__ __forceinline__ i32x4 iu8_unpack_q4_u2(uint32_t u0, uint32_t u1) {
    auto lo4 = [](uint32_t u) -> int {
        const uint32_t p = (u & 0xFu) | (((u >> 4u) & 0xFu) << 8u) | (((u >> 8u) & 0xFu) << 16u) |
                           (((u >> 12u) & 0xFu) << 24u);
        return static_cast<int>(p);
    };
    return i32x4{lo4(u0), lo4(u0 >> 16u), lo4(u1), lo4(u1 >> 16u)};
}

// SiOQ v0.8 Hoisted BF16 -> per-64 int8 quantization kernel (run ONCE per activation tensor, outside GEMM K-loop!):
// 256 threads = 8 waves; each wave quantizes one 64-elem BF16 group (2 elems/lane) -> Xi8 + Xsc + Xsum.
extern "C" __global__ void __launch_bounds__(256) tf_quant_bf16_i8_g64(
    const uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_sc,
    float* __restrict__ x_sum,
    int m, int k) {
    const int n_groups = k >> 6;
    const int g_idx = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= m || g_idx >= n_groups) return;

    const uint32_t pair = *reinterpret_cast<const uint32_t*>(
        x_bf16 + static_cast<long long>(row) * k + static_cast<long long>(g_idx) * 64 + lane * 2);
    const float f0 = __uint_as_float((pair & 0xFFFFu) << 16);
    const float f1 = __uint_as_float(pair & 0xFFFF0000u);
    float sum = f0 + f1;
    float amax = fmaxf(fabsf(f0), fabsf(f1));
    sum += __shfl_xor(sum, 16, 32);
    sum += __shfl_xor(sum, 8, 32);
    sum += __shfl_xor(sum, 4, 32);
    sum += __shfl_xor(sum, 2, 32);
    sum += __shfl_xor(sum, 1, 32);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        const long long sidx = static_cast<long long>(row) * n_groups + g_idx;
        x_sc[sidx] = amax * (1.0f / 127.0f);
        x_sum[sidx] = sum;
    }
    int q0 = __float2int_rn(f0 * inv_sc);
    int q1 = __float2int_rn(f1 * inv_sc);
    q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
    q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
    int8_t* dst = x_i8 + static_cast<long long>(row) * k + static_cast<long long>(g_idx) * 64 + lane * 2;
    dst[0] = static_cast<int8_t>(q0);
    dst[1] = static_cast<int8_t>(q1);
}

// Hoisted-i8 Wave32 iu8 WMMA GEMM tile: reads pre-quantized (x_i8, x_sc, x_sum) when x_i8 != nullptr,
// eliminating N/128 redundant BF16->int8 quantization passes inside the K-loop!
template <class Dec, class Act, class Epi>
__device__ __forceinline__ void wmma_iu8_hoisted_tile(typename Dec::Args& a, const int8_t* __restrict__ x_i8,
                                                      const float* __restrict__ x_sc,
                                                      const float* __restrict__ x_sum) {
#if TF_DEVICE_WMMA_GFX11
    static_assert(Dec::kBits == 4 || Dec::kBits == 6, "wmma_iu8_hoisted_tile supports Q4 and Q6 only");
    if (!Dec::take_item(a, blockIdx.z)) return;
    constexpr int BM = 128, BN = 128;
    constexpr int kGrpW = Dec::kBits * 2;
    constexpr int kHalfW = Dec::kBits;

    int bx, by;
    band_tile(bx, by);
    const int bm = by * BM;
    if (bm >= a.m) return;
    const int bn = bx * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int wm = wave & 3;
    const int wn = wave >> 2;
    const int wave_m = wm * 32;
    const int wave_n = wn * 64;
    const int rows_left = a.m - bm;
    const bool live0 = wave_m < rows_left;
    const bool live1 = wave_m + 16 < rows_left;

    const int n_groups = a.k >> 6;
    const long long words_row = Dec::template row_words<long long>(a);

    __shared__ __attribute__((aligned(16))) int8_t smA[2][BM][64];
    __shared__ float smASc[2][BM];
    __shared__ float smSumX[2][BM];

    f32x8 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[mi][nt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int ar = tid >> 1;
    const int ah = tid & 1;
    const bool xlive = (bm + ar) < a.m;
    const long long x_row_idx = xlive ? x_row(a, bm + ar) : 0;

    const uint32_t* w_base[4];
    long long s_base[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gr = bn + wave_n + nt * 16 + lane16;
        const int col_c = gr < a.n ? gr : a.n - 1;
        w_base[nt] = Dec::words(a) + static_cast<long long>(col_c) * words_row;
        s_base[nt] = static_cast<long long>(col_c) * n_groups;
    }

    const int swiz_row = lane16 & 3;

    for (int g = 0; g < n_groups; ++g) {
        const int buf = g & 1;
        const int k0 = g << 6;
        const long long g_off = static_cast<long long>(g) * kGrpW + half_w * kHalfW;

        // Pure 16B coalesced uint4 copies from hoisted x_i8 -> XOR-swizzled smA (ZERO BF16 quant in K-loop!)
        u32x4 v0 = {0u, 0u, 0u, 0u}, v1 = {0u, 0u, 0u, 0u};
        if (xlive) {
            const u32x4* xp = reinterpret_cast<const u32x4*>(x_i8 + x_row_idx * a.k + k0 + ah * 32);
            v0 = xp[0];
            v1 = xp[1];
            if (ah == 0) {
                const long long sidx = x_row_idx * n_groups + g;
                smASc[buf][ar] = x_sc[sidx];
                smSumX[buf][ar] = x_sum[sidx];
            }
        } else if (ah == 0) {
            smASc[buf][ar] = 0.f;
            smSumX[buf][ar] = 0.f;
        }
        *reinterpret_cast<u32x4*>(&smA[buf][ar][((ah * 2 + 0) ^ (ar & 3)) << 4]) = v0;
        *reinterpret_cast<u32x4*>(&smA[buf][ar][((ah * 2 + 1) ^ (ar & 3)) << 4]) = v1;

        uint32_t wh_cur[kHalfW];
        typename Dec::Term tm_cur;
        if (live0) {
            Dec::template load<true>(w_base[0] + g_off, wh_cur);
            tm_cur = Dec::term(a, s_base[0] + g);
        }
        __syncthreads();

        if (live0) {
            float asc0[8], sx0[8], asc1[8], sx1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ml0 = wave_m + 2 * i + half_w;
                asc0[i] = smASc[buf][ml0];
                sx0[i] = smSumX[buf][ml0];
                if (live1) {
                    const int ml1 = wave_m + 16 + 2 * i + half_w;
                    asc1[i] = smASc[buf][ml1];
                    sx1[i] = smSumX[buf][ml1];
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t wh_nxt[kHalfW];
                typename Dec::Term tm_nxt;
                if (nt + 1 < 4) {
                    Dec::template load<true>(w_base[nt + 1] + g_off, wh_nxt);
                    tm_nxt = Dec::term(a, s_base[nt + 1] + g);
                }
                uint32_t wk[kGrpW];
#pragma unroll
                for (int i = 0; i < kHalfW; ++i) {
                    const uint32_t other = __shfl_xor(wh_cur[i], 16, 32);
                    wk[i] = (half_w == 0) ? wh_cur[i] : other;
                    wk[i + kHalfW] = (half_w == 0) ? other : wh_cur[i];
                }
                i32x8 iq0 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8 iq1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int swiz = (ks ^ swiz_row) << 4;
                    const u32x4 a0 = *reinterpret_cast<const u32x4*>(&smA[buf][wave_m + lane16][swiz]);
                    const i32x4 af0 = {static_cast<int>(a0.x), static_cast<int>(a0.y), static_cast<int>(a0.z),
                                       static_cast<int>(a0.w)};
                    i32x4 bf;
                    if constexpr (Dec::kBits == 6) {
                        bf = iu8_unpack_q6_u3(wk[ks * 3 + 0], wk[ks * 3 + 1], wk[ks * 3 + 2]);
                    } else {
                        bf = iu8_unpack_q4_u2(wk[ks * 2 + 0], wk[ks * 2 + 1]);
                    }
                    iq0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf, iq0, false);
                    if (live1) {
                        const u32x4 a1 = *reinterpret_cast<const u32x4*>(&smA[buf][wave_m + 16 + lane16][swiz]);
                        const i32x4 af1 = {static_cast<int>(a1.x), static_cast<int>(a1.y), static_cast<int>(a1.z),
                                           static_cast<int>(a1.w)};
                        iq1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf, iq1, false);
                    }
                }
                const float sc = Dec::scale_value(a, tm_cur);
                const float bi = Dec::bias_value(a, tm_cur);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][nt][i] = fmaf(sc * asc0[i], static_cast<float>(iq0[i]), fmaf(bi, sx0[i], acc[0][nt][i]));
                }
                if (live1) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[1][nt][i] = fmaf(sc * asc1[i], static_cast<float>(iq1[i]), fmaf(bi, sx1[i], acc[1][nt][i]));
                    }
                }
                if (nt + 1 < 4) {
#pragma unroll
                    for (int i = 0; i < kHalfW; ++i) wh_cur[i] = wh_nxt[i];
                    tm_cur = tm_nxt;
                }
            }
        }
    }

    if (!live0) return;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        if (mi == 1 && !live1) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = bm + wave_m + mi * 16 + 2 * i + half_w;
            if (row >= a.m) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = bn + wave_n + nt * 16 + lane16;
                if (col < a.n) Epi::store(a, row, col, acc[mi][nt][i]);
            }
        }
    }
#else
    (void)a; (void)x_i8; (void)x_sc; (void)x_sum;
    __builtin_trap();
#endif
}

template <class Dec, class Act, class Epi>
__device__ __forceinline__ void wmma_iu8_gemm_tile(typename Dec::Args& a) {
#if TF_DEVICE_WMMA_GFX11
    static_assert(Dec::kBits == 4 || Dec::kBits == 6, "wmma_iu8_gemm_tile supports Q4 and Q6 only");
    if (!Dec::take_item(a, blockIdx.z)) return;
    constexpr int BM = 128, BN = 128;
    constexpr int kGrpW = Dec::kBits * 2;  // 8 (Q4) or 12 (Q6)
    constexpr int kHalfW = Dec::kBits;     // 4 (Q4) or 6 (Q6)

    int bx, by;
    band_tile(bx, by);
    const int bm = by * BM;
    if (bm >= a.m) return;
    const int bn = bx * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int wm = wave & 3;               // 0..3 -> 32 rows/wave
    const int wn = wave >> 2;              // 0..1 -> 64 cols/wave (4 x 16-col tiles)
    const int wave_m = wm * 32;
    const int wave_n = wn * 64;
    const int rows_left = a.m - bm;
    const bool live0 = wave_m < rows_left;
    const bool live1 = wave_m + 16 < rows_left;

    const int n_groups = a.k >> 6;
    const long long words_row = Dec::template row_words<long long>(a);

    __shared__ __attribute__((aligned(16))) int8_t smA[2][BM][64];
    __shared__ float smASc[2][BM];
    __shared__ float smSumX[2][BM];

    f32x8 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[mi][nt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int ar = tid >> 1;  // 0..127
    const int ah = tid & 1;   // 0: k 0..31, 1: k 32..63
    const bool xlive = (bm + ar) < a.m;
    const uint16_t* xrow_ptr = xlive ? reinterpret_cast<const uint16_t*>(Act::row(a, bm + ar)) : nullptr;

    const uint32_t* w_base[4];
    long long s_base[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int gr = bn + wave_n + nt * 16 + lane16;
        const int col_c = gr < a.n ? gr : a.n - 1;
        w_base[nt] = Dec::words(a) + static_cast<long long>(col_c) * words_row;
        s_base[nt] = static_cast<long long>(col_c) * n_groups;
    }

    const int swiz_row = lane16 & 3;

    for (int g = 0; g < n_groups; ++g) {
        const int buf = g & 1;
        const int k0 = g << 6;
        const long long g_off = static_cast<long long>(g) * kGrpW + half_w * kHalfW;

        // 1. 256 threads cooperatively load & quantize 128 rows x 64 BF16 elems into smA[buf] (16 KiB, XOR-swizzled).
        float fv[32];
        float psum = 0.f, pmax = 0.f;
        if (xlive) {
            const u32x4* xp = reinterpret_cast<const u32x4*>(xrow_ptr + k0 + ah * 32);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const u32x4 u = xp[v];
                const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float f0 = __uint_as_float((ws[h] & 0xFFFFu) << 16);
                    const float f1 = __uint_as_float(ws[h] & 0xFFFF0000u);
                    fv[v * 8 + h * 2 + 0] = f0;
                    fv[v * 8 + h * 2 + 1] = f1;
                    psum += f0 + f1;
                    pmax = fmaxf(pmax, fmaxf(fabsf(f0), fabsf(f1)));
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) fv[i] = 0.f;
        }
        const float rsum = psum + __shfl_xor(psum, 1, 32);
        const float rmax = fmaxf(pmax, __shfl_xor(pmax, 1, 32));
        const float asc = rmax * (1.0f / 127.0f);
        const float inv_sc = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
        if (ah == 0) {
            smASc[buf][ar] = asc;
            smSumX[buf][ar] = rsum;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int ks = ah * 2 + h;
            const int swiz = (ks ^ (ar & 3)) << 4;
            u32x4 q4;
            q4.x = iu8_quant_f4(fv[h * 16 + 0], fv[h * 16 + 1], fv[h * 16 + 2], fv[h * 16 + 3], inv_sc);
            q4.y = iu8_quant_f4(fv[h * 16 + 4], fv[h * 16 + 5], fv[h * 16 + 6], fv[h * 16 + 7], inv_sc);
            q4.z = iu8_quant_f4(fv[h * 16 + 8], fv[h * 16 + 9], fv[h * 16 + 10], fv[h * 16 + 11], inv_sc);
            q4.w = iu8_quant_f4(fv[h * 16 + 12], fv[h * 16 + 13], fv[h * 16 + 14], fv[h * 16 + 15], inv_sc);
            *reinterpret_cast<u32x4*>(&smA[buf][ar][swiz]) = q4;
        }

        // Prefetch first column-tile's weights while barrier drains.
        uint32_t wh_cur[kHalfW];
        typename Dec::Term tm_cur;
        if (live0) {
            Dec::template load<true>(w_base[0] + g_off, wh_cur);
            tm_cur = Dec::term(a, s_base[0] + g);
        }
        __syncthreads();

        if (live0) {
            // Preload activation scales & sums once for this wave's 32 rows across all 4 column tiles.
            float asc0[8], sx0[8], asc1[8], sx1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ml0 = wave_m + 2 * i + half_w;
                asc0[i] = smASc[buf][ml0];
                sx0[i] = smSumX[buf][ml0];
                if (live1) {
                    const int ml1 = wave_m + 16 + 2 * i + half_w;
                    asc1[i] = smASc[buf][ml1];
                    sx1[i] = smSumX[buf][ml1];
                }
            }
            // Software-pipelined over nt = 0..3: prefetch next column-tile while running 8 iu8 WMMAs!
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t wh_nxt[kHalfW];
                typename Dec::Term tm_nxt;
                if (nt + 1 < 4) {
                    Dec::template load<true>(w_base[nt + 1] + g_off, wh_nxt);
                    tm_nxt = Dec::term(a, s_base[nt + 1] + g);
                }
                uint32_t wk[kGrpW];
#pragma unroll
                for (int i = 0; i < kHalfW; ++i) {
                    const uint32_t other = __shfl_xor(wh_cur[i], 16, 32);
                    wk[i] = (half_w == 0) ? wh_cur[i] : other;
                    wk[i + kHalfW] = (half_w == 0) ? other : wh_cur[i];
                }
                i32x8 iq0 = {0, 0, 0, 0, 0, 0, 0, 0};
                i32x8 iq1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int swiz = (ks ^ swiz_row) << 4;
                    const u32x4 v0 = *reinterpret_cast<const u32x4*>(&smA[buf][wave_m + lane16][swiz]);
                    const i32x4 af0 = {static_cast<int>(v0.x), static_cast<int>(v0.y), static_cast<int>(v0.z),
                                       static_cast<int>(v0.w)};
                    i32x4 bf;
                    if constexpr (Dec::kBits == 6) {
                        bf = iu8_unpack_q6_u3(wk[ks * 3 + 0], wk[ks * 3 + 1], wk[ks * 3 + 2]);
                    } else {
                        bf = iu8_unpack_q4_u2(wk[ks * 2 + 0], wk[ks * 2 + 1]);
                    }
                    iq0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf, iq0, false);
                    if (live1) {
                        const u32x4 v1 = *reinterpret_cast<const u32x4*>(&smA[buf][wave_m + 16 + lane16][swiz]);
                        const i32x4 af1 = {static_cast<int>(v1.x), static_cast<int>(v1.y), static_cast<int>(v1.z),
                                           static_cast<int>(v1.w)};
                        iq1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf, iq1, false);
                    }
                }
                const float sc = Dec::scale_value(a, tm_cur);
                const float bi = Dec::bias_value(a, tm_cur);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][nt][i] = fmaf(sc * asc0[i], static_cast<float>(iq0[i]), fmaf(bi, sx0[i], acc[0][nt][i]));
                }
                if (live1) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[1][nt][i] = fmaf(sc * asc1[i], static_cast<float>(iq1[i]), fmaf(bi, sx1[i], acc[1][nt][i]));
                    }
                }
                if (nt + 1 < 4) {
#pragma unroll
                    for (int i = 0; i < kHalfW; ++i) wh_cur[i] = wh_nxt[i];
                    tm_cur = tm_nxt;
                }
            }
        }
    }

    if (!live0) return;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        if (mi == 1 && !live1) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = bm + wave_m + mi * 16 + 2 * i + half_w;
            if (row >= a.m) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = bn + wave_n + nt * 16 + lane16;
                if (col < a.n) Epi::store(a, row, col, acc[mi][nt][i]);
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace rocm
}  // namespace tf
