// Volta sm_70 zero-shuffle HMMA.884 fast kernels:
//   1. QPN6 (OCP FP6 E2M3): M=1..16 zero-HMUL2 decode/verify + fast QPN6->FP16 prefill dequant
//   2. QPN2-MoE (NVFP4 routed experts): Decode (SPLITK=1/2/4) + Prefill (RGRP=4 double-buffered)
//   3. Chunkwise WY C=32 HMMA.884 GDN Prefill (fused conv1d+SiLU+norm+WY prep + HMMA recurrence)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace tf_sm70 {

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ __half f32_to_f16_clamped(float f) {
    return __float2half_rn(fminf(fmaxf(f, -65504.0f), 65504.0f));
}

__device__ __forceinline__ __half2 bf2_to_h2_clamped(uint32_t u) {
    const float f0 = fminf(fmaxf(__uint_as_float((u & 0xFFFFu) << 16), -65504.0f), 65504.0f);
    const float f1 = fminf(fmaxf(__uint_as_float(u & 0xFFFF0000u), -65504.0f), 65504.0f);
    return __floats2half2_rn(f0, f1);
}

__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t u) {
    const __half2 h = bf2_to_h2_clamped(u);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float ue8m0_2p14(uint32_t b) {
    if (b == 0u) return __uint_as_float(0x07400000u);
    if (__builtin_expect(b >= 241u, 0))
        return (b == 255u) ? __uint_as_float(0x7FC00000u) : (__uint_as_float(b << 23) * 16384.0f);
    return __uint_as_float((b + 14u) << 23);
}

// Raw 0-ULP OCP E2M3 pair (bits [5:0] and [11:6]) -> exact FP16x2 * 2^-14 (0 HMUL2, 0 I2F).
__device__ __forceinline__ uint32_t e2m3_pair_raw(uint32_t p12) {
    const uint32_t x = (p12 & 0x3Fu) | ((p12 & 0xFC0u) << 10);
    return ((x & 0x001F001Fu) << 7) | ((x & 0x00200020u) << 10);
}

// Raw 0-ULP OCP E2M1 pair (bits [3:0] and [7:4]) -> exact FP16x2 * 2^-14 (0 HMUL2, 0 I2F).
__device__ __forceinline__ uint32_t e2m1_pair_raw(uint32_t b8) {
    const uint32_t x = (b8 & 0xFu) | ((b8 & 0xF0u) << 12);
    return ((x & 0x00070007u) << 9) | ((x & 0x00080008u) << 12);
}

__device__ __forceinline__ float e4m3_to_f32_scaled(uint8_t b, float gs14) {
    const uint32_t u = ((uint32_t)(b & 0x80u) << 24) | ((uint32_t)(b & 0x7Fu) << 20);
    return (__uint_as_float(u) * 0x1p120f) * gs14;
}

// Pure-FP16 E4M3FN -> half2 * 2^7 (3 SASS ops, 0 FP32, 0 F2F, 0 overflow/underflow for all 254 finite codes).
__device__ __forceinline__ __half2 e4m3_to_h2_2p7(uint8_t b) {
    const uint32_t hb = (((uint32_t)b & 0x80u) << 8) | (((uint32_t)b & 0x7Fu) << 7);
    const uint32_t pk = hb | (hb << 16);
    const uint32_t k2p15 = 0x78007800u;
    return __hmul2(*reinterpret_cast<const __half2*>(&pk), *reinterpret_cast<const __half2*>(&k2p15));
}

__device__ __forceinline__ __half2 e4m3_to_h2(uint8_t b) {
    const uint32_t u = ((uint32_t)(b & 0x80u) << 24) | ((uint32_t)(b & 0x7Fu) << 20);
    return __float2half2_rn(__uint_as_float(u) * 0x1p120f);
}

// Bit-parallel contiguous-pair NVFP4 (6 ALU + 1 HMUL2/pair, 0 overflow/underflow with sc2 = e4m3 * 2^7).
__device__ __forceinline__ void dequant8_fp4_tm(uint32_t q, __half2 sc2, __half2 (&out)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (i == 0) ? q : (q >> (i * 8));
        const uint32_t t = (b & 0x0Fu) | ((b << 12) & 0x000F0000u);
        const uint32_t pk = ((t << 9) & 0x0E000E00u) | ((t << 12) & 0x80008000u);
        out[i] = __hmul2(*reinterpret_cast<const __half2*>(&pk), sc2);
    }
}

// SiOQ v0.9.2 DynaMoE (+2b nested E2M1->E2M3) raw pre-rebias FP16 LUT entry (val * 2^-14, 0-ULP for all 64 codes).
// Matches dequant8_fp4_tm's * 16384.0f scale compensation with ZERO extra rebias multiply!
__device__ __forceinline__ uint16_t fp4_plus2b_raw_h16(uint32_t idx6) {
    const uint32_t v = (idx6 >> 2) & 0xFu;
    const uint32_t rv = idx6 & 0x3u;
    const uint32_t mag = v & 0x7u;
    const uint32_t nz = (mag != 0u) ? 1u : 0u;
    const uint32_t z = nz ^ 1u;
    const uint32_t e2m3_mag = ((mag << 2) + rv) - ((nz << 1) | ((rv >> 1) & z));
    const uint32_t keep_s = nz | ((rv & (rv >> 1)) & z);
    const uint32_t s_bit = (((v >> 3) & 1u) & keep_s) | (((rv >> 1) & (~rv & 1u)) & z);
    return static_cast<uint16_t>((e2m3_mag << 7) | (s_bit << 15));
}

__device__ __forceinline__ void dequant8_fp4_plus2b_tm(
    uint32_t q, uint32_t r16, __half2 sc2, __half2 (&out)[4], const uint16_t* __restrict__ lut) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (i == 0) ? q : (q >> (i * 8));
        const uint32_t rb = (i == 0) ? r16 : (r16 >> (i * 4));
        const uint32_t i0 = ((b & 0xFu) << 2) | (rb & 0x3u);
        const uint32_t i1 = (((b >> 4) & 0xFu) << 2) | ((rb >> 2) & 0x3u);
        const uint32_t pk = static_cast<uint32_t>(lut[i0]) | (static_cast<uint32_t>(lut[i1]) << 16);
        out[i] = __hmul2(*reinterpret_cast<const __half2*>(&pk), sc2);
    }
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float bf_round(float x) {
    const uint16_t b = f32_to_bf16(x);
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// ============================================================================
// 1A. QPN6 v3 (E2M3) HIGH-OCCUPANCY DECODE/VERIFY KERNEL (M = 1..16)
//     Takes pre-cast FP16 X [M, K] (zero bf2_to_h2 in K-loop!), WPT_K=8/16 warps/CTA + optional grid.y Split-K!
// ============================================================================
template <int WPT_K, int MMAX, bool OUT_F32, bool GRID_SK>
__device__ __forceinline__ void qpn6_v3_body(
    const unsigned char* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    const __half* __restrict__ X,
    void* __restrict__ Y,
    void* __restrict__ Y_final,
    unsigned int* __restrict__ sk_bar,
    int M, int N, int K, int npad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int RGRP = (MMAX + 7) / 8;
    const int tile = blockIdx.x;
    const int sk_id = GRID_SK ? blockIdx.y : 0;
    const int sk_grid = GRID_SK ? gridDim.y : 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int G = K >> 5;
    const int total_slices = sk_grid * WPT_K;
    const int slice_id = sk_id * WPT_K + warp;
    const int g0 = (G * slice_id) / total_slices;
    const int g1 = (G * (slice_id + 1)) / total_slices;

    const uint4* lo_base = reinterpret_cast<const uint4*>(w_codes) + (size_t)tile * G * 32u + lane;
    const uint2* hi_base = reinterpret_cast<const uint2*>(w_codes + (size_t)npad * (size_t)K / 2u) + (size_t)tile * G * 32u + lane;
    const uint8_t* sc_base = w_scales + (size_t)tile * G * 32u + lane;

    const int col_c0 = ((lane >> 1) & 1) << 1;
    const int src0 = (qp << 2) | (col_c0 & 3);
    const int src1 = (qp << 2) | ((col_c0 | 1) & 3);
    const int src4 = src0 | 16;
    const int src5 = src1 | 16;

    float acc[RGRP][8];
#pragma unroll
    for (int rg = 0; rg < RGRP; ++rg)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[rg][i] = 0.0f;

    if (g0 < g1) {
        uint4 lo = __ldcs(lo_base + (size_t)g0 * 32u);
        uint2 hi = __ldcs(hi_base + (size_t)g0 * 32u);
        uint8_t scb = __ldg(sc_base + (size_t)g0 * 32u);
        for (int g = g0; g < g1; ++g) {
            uint4 lo_n;
            uint2 hi_n;
            uint8_t scb_n = 0;
            if (g + 1 < g1) {
                lo_n = __ldcs(lo_base + (size_t)(g + 1) * 32u);
                hi_n = __ldcs(hi_base + (size_t)(g + 1) * 32u);
                scb_n = __ldg(sc_base + (size_t)(g + 1) * 32u);
            }
            const float sc = ue8m0_2p14(scb);
            const float s0 = __shfl_sync(0xffffffffu, sc, src0);
            const float s1 = __shfl_sync(0xffffffffu, sc, src1);
            const float s4 = __shfl_sync(0xffffffffu, sc, src4);
            const float s5 = __shfl_sync(0xffffffffu, sc, src5);
            const uint32_t u[8] = {
                lo.x, (lo.x >> 24) | (lo.y << 8), (lo.y >> 16) | (lo.z << 16), lo.z >> 8,
                lo.w, (lo.w >> 24) | (hi.x << 8), (hi.x >> 16) | (hi.y << 16), hi.y >> 8
            };
            float d[RGRP][8];
#pragma unroll
            for (int rg = 0; rg < RGRP; ++rg)
#pragma unroll
                for (int i = 0; i < 8; ++i) d[rg][i] = 0.0f;
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) {
                const uint32_t b0 = e2m3_pair_raw(u[sl * 2 + 0] & 0xFFFu);
                const uint32_t b1 = e2m3_pair_raw((u[sl * 2 + 0] >> 12) & 0xFFFu);
                const uint32_t b2 = e2m3_pair_raw(u[sl * 2 + 1] & 0xFFFu);
                const uint32_t b3 = e2m3_pair_raw((u[sl * 2 + 1] >> 12) & 0xFFFu);
#pragma unroll
                for (int rg = 0; rg < RGRP; ++rg) {
                    const int r = rg * 8 + r8;
                    const uint4 xv = (r < M) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)r * (size_t)K + (size_t)g * 32u) + sl)
                                             : make_uint4(0, 0, 0, 0);
                    mma884(d[rg], xv.x, xv.y, b0, b1);
                    mma884(d[rg], xv.z, xv.w, b2, b3);
                }
            }
#pragma unroll
            for (int rg = 0; rg < RGRP; ++rg) {
                acc[rg][0] = __fmaf_rn(d[rg][0], s0, acc[rg][0]);
                acc[rg][1] = __fmaf_rn(d[rg][1], s1, acc[rg][1]);
                acc[rg][2] = __fmaf_rn(d[rg][2], s0, acc[rg][2]);
                acc[rg][3] = __fmaf_rn(d[rg][3], s1, acc[rg][3]);
                acc[rg][4] = __fmaf_rn(d[rg][4], s4, acc[rg][4]);
                acc[rg][5] = __fmaf_rn(d[rg][5], s5, acc[rg][5]);
                acc[rg][6] = __fmaf_rn(d[rg][6], s4, acc[rg][6]);
                acc[rg][7] = __fmaf_rn(d[rg][7], s5, acc[rg][7]);
            }
            lo = lo_n;
            hi = hi_n;
            scb = scb_n;
        }
    }

    __shared__ float cs[WPT_K][RGRP * 256];
#pragma unroll
    for (int rg = 0; rg < RGRP; ++rg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = rg * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int c32 = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            cs[warp][rr * 32 + c32] = acc[rg][i];
        }
    }
    __syncthreads();
    const int tot = M * 32;
    for (int idx = threadIdx.x; idx < tot; idx += WPT_K * 32) {
        const int rr = idx >> 5, c32 = idx & 31;
        const int cc = tile * 32 + c32;
        if (cc < N) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WPT_K; ++w) sum += cs[w][idx];
            if constexpr (GRID_SK) {
                __stcg(reinterpret_cast<float*>(Y) + ((size_t)sk_id * M + rr) * N + cc, sum);
            } else if constexpr (OUT_F32) {
                reinterpret_cast<float*>(Y)[(size_t)rr * N + cc] = sum;
            } else {
                reinterpret_cast<uint16_t*>(Y)[(size_t)rr * N + cc] = f32_to_bf16(sum);
            }
        }
    }
    if constexpr (GRID_SK) {
        if (sk_bar != nullptr && Y_final != nullptr) {
            __syncthreads();
            __threadfence();
            __shared__ int is_last;
            if (threadIdx.x == 0) {
                unsigned int prev = atomicAdd(&sk_bar[tile], 1u);
                if (prev == (unsigned int)(sk_grid - 1)) {
                    atomicExch(&sk_bar[tile], 0u);
                    is_last = 1;
                } else {
                    is_last = 0;
                }
            }
            __syncthreads();
            if (is_last) {
                const float* part = reinterpret_cast<const float*>(Y);
                const size_t stride = (size_t)M * (size_t)N;
                for (int idx = threadIdx.x; idx < tot; idx += WPT_K * 32) {
                    const int rr = idx >> 5, c32 = idx & 31;
                    const int cc = tile * 32 + c32;
                    if (cc < N) {
                        const size_t off = (size_t)rr * (size_t)N + (size_t)cc;
                        float total = 0.0f;
                        for (int s = 0; s < sk_grid; ++s) total += __ldcg(part + (size_t)s * stride + off);
                        if constexpr (OUT_F32) reinterpret_cast<float*>(Y_final)[off] = total;
                        else reinterpret_cast<uint16_t*>(Y_final)[off] = f32_to_bf16(total);
                    }
                }
            }
        }
    }
#else
    (void)w_codes; (void)w_scales; (void)X; (void)Y; (void)Y_final; (void)sk_bar; (void)M; (void)N; (void)K; (void)npad;
#endif
}

// ============================================================================
// 1A1b. QPN6 FUSED SHARED-EXPERT GATE + UP + SWIGLU (M = 1..8, WPT_K=8, sk=1)
//       Zero Y_part / zero sk_bar -> 100% side-stream-safe alongside runQpn2Moe!
//       Emits bit-identical BF16 + FP16 ACT (matching qpn6_v3 + shared_swiglu_f16).
// ============================================================================
template <int WPT_K>
__device__ __forceinline__ void qpn6_shared_gu_swiglu_body(
    const unsigned char* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    const unsigned char* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    const __half* __restrict__ X,
    __nv_bfloat16* __restrict__ Y_bf16,
    __half* __restrict__ Y_f16,
    int M, int N, int K, int npad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int tile = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int G = K >> 5;
    const int g0 = (G * warp) / WPT_K;
    const int g1 = (G * (warp + 1)) / WPT_K;

    const size_t hi_off = (size_t)npad * (size_t)K / 2u;
    const size_t t_off = (size_t)tile * (size_t)G * 32u + lane;
    const uint4* lo_g = reinterpret_cast<const uint4*>(g_codes) + t_off;
    const uint2* hi_g = reinterpret_cast<const uint2*>(g_codes + hi_off) + t_off;
    const uint8_t* sc_g = g_scales + t_off;
    const uint4* lo_u = reinterpret_cast<const uint4*>(u_codes) + t_off;
    const uint2* hi_u = reinterpret_cast<const uint2*>(u_codes + hi_off) + t_off;
    const uint8_t* sc_u = u_scales + t_off;

    const int col_c0 = ((lane >> 1) & 1) << 1;
    const int src0 = (qp << 2) | (col_c0 & 3);
    const int src1 = (qp << 2) | ((col_c0 | 1) & 3);
    const int src4 = src0 | 16;
    const int src5 = src1 | 16;

    float acc_g[8] = {0,0,0,0,0,0,0,0};
    float acc_u[8] = {0,0,0,0,0,0,0,0};
    for (int g = g0; g < g1; ++g) {
        const size_t goff = (size_t)g * 32u;
        const uint4 lg = __ldcs(lo_g + goff);
        const uint2 hg = __ldcs(hi_g + goff);
        const uint8_t sg_b = __ldg(sc_g + goff);
        const uint4 lu = __ldcs(lo_u + goff);
        const uint2 hu = __ldcs(hi_u + goff);
        const uint8_t su_b = __ldg(sc_u + goff);

        uint4 xv[4];
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            xv[sl] = (r8 < M) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)r8 * (size_t)K + (size_t)g * 32u) + sl)
                              : make_uint4(0, 0, 0, 0);
        }
        {
            const float sc = ue8m0_2p14(sg_b);
            const float s0 = __shfl_sync(0xffffffffu, sc, src0);
            const float s1 = __shfl_sync(0xffffffffu, sc, src1);
            const float s4 = __shfl_sync(0xffffffffu, sc, src4);
            const float s5 = __shfl_sync(0xffffffffu, sc, src5);
            const uint32_t u[8] = {
                lg.x, (lg.x >> 24) | (lg.y << 8), (lg.y >> 16) | (lg.z << 16), lg.z >> 8,
                lg.w, (lg.w >> 24) | (hg.x << 8), (hg.x >> 16) | (hg.y << 16), hg.y >> 8
            };
            float d[8] = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) {
                const uint32_t b0 = e2m3_pair_raw(u[sl * 2 + 0] & 0xFFFu);
                const uint32_t b1 = e2m3_pair_raw((u[sl * 2 + 0] >> 12) & 0xFFFu);
                const uint32_t b2 = e2m3_pair_raw(u[sl * 2 + 1] & 0xFFFu);
                const uint32_t b3 = e2m3_pair_raw((u[sl * 2 + 1] >> 12) & 0xFFFu);
                mma884(d, xv[sl].x, xv[sl].y, b0, b1);
                mma884(d, xv[sl].z, xv[sl].w, b2, b3);
            }
            acc_g[0] = __fmaf_rn(d[0], s0, acc_g[0]);
            acc_g[1] = __fmaf_rn(d[1], s1, acc_g[1]);
            acc_g[2] = __fmaf_rn(d[2], s0, acc_g[2]);
            acc_g[3] = __fmaf_rn(d[3], s1, acc_g[3]);
            acc_g[4] = __fmaf_rn(d[4], s4, acc_g[4]);
            acc_g[5] = __fmaf_rn(d[5], s5, acc_g[5]);
            acc_g[6] = __fmaf_rn(d[6], s4, acc_g[6]);
            acc_g[7] = __fmaf_rn(d[7], s5, acc_g[7]);
        }
        {
            const float sc = ue8m0_2p14(su_b);
            const float s0 = __shfl_sync(0xffffffffu, sc, src0);
            const float s1 = __shfl_sync(0xffffffffu, sc, src1);
            const float s4 = __shfl_sync(0xffffffffu, sc, src4);
            const float s5 = __shfl_sync(0xffffffffu, sc, src5);
            const uint32_t u[8] = {
                lu.x, (lu.x >> 24) | (lu.y << 8), (lu.y >> 16) | (lu.z << 16), lu.z >> 8,
                lu.w, (lu.w >> 24) | (hu.x << 8), (hu.x >> 16) | (hu.y << 16), hu.y >> 8
            };
            float d[8] = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) {
                const uint32_t b0 = e2m3_pair_raw(u[sl * 2 + 0] & 0xFFFu);
                const uint32_t b1 = e2m3_pair_raw((u[sl * 2 + 0] >> 12) & 0xFFFu);
                const uint32_t b2 = e2m3_pair_raw(u[sl * 2 + 1] & 0xFFFu);
                const uint32_t b3 = e2m3_pair_raw((u[sl * 2 + 1] >> 12) & 0xFFFu);
                mma884(d, xv[sl].x, xv[sl].y, b0, b1);
                mma884(d, xv[sl].z, xv[sl].w, b2, b3);
            }
            acc_u[0] = __fmaf_rn(d[0], s0, acc_u[0]);
            acc_u[1] = __fmaf_rn(d[1], s1, acc_u[1]);
            acc_u[2] = __fmaf_rn(d[2], s0, acc_u[2]);
            acc_u[3] = __fmaf_rn(d[3], s1, acc_u[3]);
            acc_u[4] = __fmaf_rn(d[4], s4, acc_u[4]);
            acc_u[5] = __fmaf_rn(d[5], s5, acc_u[5]);
            acc_u[6] = __fmaf_rn(d[6], s4, acc_u[6]);
            acc_u[7] = __fmaf_rn(d[7], s5, acc_u[7]);
        }
    }

    __shared__ float cs[WPT_K][256];
    const int tot = M * 32;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int c32 = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        cs[warp][rr * 32 + c32] = acc_g[i];
    }
    __syncthreads();
    float sum_g = 0.0f;
    if ((int)threadIdx.x < tot) {
#pragma unroll
        for (int w = 0; w < WPT_K; ++w) sum_g += cs[w][threadIdx.x];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int c32 = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        cs[warp][rr * 32 + c32] = acc_u[i];
    }
    __syncthreads();
    if ((int)threadIdx.x < tot) {
        const int rr = (int)threadIdx.x >> 5, c32 = (int)threadIdx.x & 31;
        const int cc = tile * 32 + c32;
        if (cc < N) {
            float sum_u = 0.0f;
#pragma unroll
            for (int w = 0; w < WPT_K; ++w) sum_u += cs[w][threadIdx.x];
            const float g = bf_round(sum_g);
            const float u = bf_round(sum_u);
            const float s = g / (1.0f + __expf(-g));
            const float o = bf_round(bf_round(s) * u);
            const size_t off = (size_t)rr * (size_t)N + (size_t)cc;
            reinterpret_cast<uint16_t*>(Y_bf16)[off] = f32_to_bf16(o);
            if (Y_f16 != nullptr) Y_f16[off] = f32_to_f16_clamped(o);
        }
    }
#else
    (void)g_codes; (void)g_scales; (void)u_codes; (void)u_scales; (void)X; (void)Y_bf16; (void)Y_f16; (void)M; (void)N; (void)K; (void)npad;
#endif
}

// ============================================================================
// 1A2. QPN2 v3 (NVFP4 Dense) HIGH-OCCUPANCY DECODE/VERIFY KERNEL (M = 1..16)
//      Layout: codes [npad/32][K/16][32] uint2, scales [npad/32][K/16][32] u8 (E4M3FN).
//      Overflow-free 2^7 scale shift (max 448*128=57344 < 65504), epilogue mul by global_scale*128.0f!
// ============================================================================
template <int WPT_K, int MMAX, bool OUT_F32, bool GRID_SK>
__device__ __forceinline__ void qpn2_v3_body(
    const unsigned char* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ X,
    void* __restrict__ Y,
    void* __restrict__ Y_final,
    unsigned int* __restrict__ sk_bar,
    int M, int N, int K)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int RGRP = (MMAX + 7) / 8;
    const int tile = blockIdx.x;
    const int sk_id = GRID_SK ? blockIdx.y : 0;
    const int sk_grid = GRID_SK ? gridDim.y : 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int G = K >> 4;
    const int total_slices = sk_grid * WPT_K;
    const int slice_id = sk_id * WPT_K + warp;
    const int g0 = (G * slice_id) / total_slices;
    const int g1 = (G * (slice_id + 1)) / total_slices;

    const uint2* c_base = reinterpret_cast<const uint2*>(w_codes) + (size_t)tile * G * 32u + lane;
    const uint8_t* s_base = w_scales + (size_t)tile * G * 32u + lane;
    const float gs7 = global_scale * 128.0f;

    float acc[RGRP][8];
#pragma unroll
    for (int rg = 0; rg < RGRP; ++rg)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[rg][i] = 0.0f;

    for (int g = g0; g < g1; ++g) {
        const uint2 q = __ldg(c_base + (size_t)g * 32u);
        const __half2 sc2 = e4m3_to_h2_2p7(__ldg(s_base + (size_t)g * 32u));
        __half2 w0[4], w1[4];
        dequant8_fp4_tm(q.x, sc2, w0);
        dequant8_fp4_tm(q.y, sc2, w1);
        const uint32_t* b0 = reinterpret_cast<const uint32_t*>(w0);
        const uint32_t* b1 = reinterpret_cast<const uint32_t*>(w1);

#pragma unroll
        for (int rg = 0; rg < RGRP; ++rg) {
            const int r = rg * 8 + r8;
            uint4 a01 = make_uint4(0,0,0,0), a23 = make_uint4(0,0,0,0);
            if (r < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)r * (size_t)K + (size_t)g * 16u);
                a01 = __ldg(xp + 0);
                a23 = __ldg(xp + 1);
            }
            mma884(acc[rg], a01.x, a01.y, b0[0], b0[1]);
            mma884(acc[rg], a01.z, a01.w, b0[2], b0[3]);
            mma884(acc[rg], a23.x, a23.y, b1[0], b1[1]);
            mma884(acc[rg], a23.z, a23.w, b1[2], b1[3]);
        }
    }

    __shared__ float cs[WPT_K][RGRP * 256];
#pragma unroll
    for (int rg = 0; rg < RGRP; ++rg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = rg * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int c32 = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            cs[warp][rr * 32 + c32] = acc[rg][i] * gs7;
        }
    }
    __syncthreads();
    const int tot = M * 32;
    for (int idx = threadIdx.x; idx < tot; idx += WPT_K * 32) {
        const int rr = idx >> 5, c32 = idx & 31;
        const int cc = tile * 32 + c32;
        if (cc < N) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WPT_K; ++w) sum += cs[w][idx];
            if constexpr (GRID_SK) {
                __stcg(reinterpret_cast<float*>(Y) + ((size_t)sk_id * M + rr) * N + cc, sum);
            } else {
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)rr * N + cc] = sum;
                else reinterpret_cast<uint16_t*>(Y)[(size_t)rr * N + cc] = f32_to_bf16(sum);
            }
        }
    }
    if constexpr (GRID_SK) {
        if (sk_bar != nullptr && Y_final != nullptr) {
            __syncthreads();
            __threadfence();
            __shared__ int is_last;
            if (threadIdx.x == 0) {
                unsigned int prev = atomicAdd(&sk_bar[tile], 1u);
                if (prev == (unsigned int)(sk_grid - 1)) {
                    atomicExch(&sk_bar[tile], 0u);
                    is_last = 1;
                } else {
                    is_last = 0;
                }
            }
            __syncthreads();
            if (is_last) {
                const float* part = reinterpret_cast<const float*>(Y);
                const size_t stride = (size_t)M * (size_t)N;
                for (int idx = threadIdx.x; idx < tot; idx += WPT_K * 32) {
                    const int rr = idx >> 5, c32 = idx & 31;
                    const int cc = tile * 32 + c32;
                    if (cc < N) {
                        const size_t off = (size_t)rr * (size_t)N + (size_t)cc;
                        float total = 0.0f;
                        for (int s = 0; s < sk_grid; ++s) total += __ldcg(part + (size_t)s * stride + off);
                        if constexpr (OUT_F32) reinterpret_cast<float*>(Y_final)[off] = total;
                        else reinterpret_cast<uint16_t*>(Y_final)[off] = f32_to_bf16(total);
                    }
                }
            }
        }
    }
#else
    (void)w_codes; (void)w_scales; (void)global_scale; (void)X; (void)Y; (void)Y_final; (void)sk_bar; (void)M; (void)N; (void)K;
#endif
}

// 1B. Coalesced smem-staged QPN6 -> contiguous row-major [N_pad8, K] FP16 dequant (730 GB/s!).
extern "C" __global__ void __launch_bounds__(128)
tf_sm70_dequant_qpn6_f16(
    const unsigned char* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __half* __restrict__ dst,
    int N, int N_pad8, int K, int npad)
{
    __shared__ uint4 sm[4][32][4];
    const int kg = K >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp;
    const int total_blks = ((N_pad8 + 31) / 32) * kg;
    if (blk >= total_blks) return;
    const int tile = blk / kg;
    const int g = blk - tile * kg;
    const int qp = (lane >> 2) & 3;
    const int c_in_tile = qp * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col = tile * 32 + c_in_tile;

    if (col < N) {
        const size_t idx = ((size_t)tile * kg + g) * 32u + lane;
        const uint4 lo = __ldg(reinterpret_cast<const uint4*>(w_codes) + idx);
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(w_codes + (size_t)npad * (size_t)K / 2u) + idx);
        const float sc = ue8m0_2p14(__ldg(w_scales + idx));
        const __half2 sc2 = __float2half2_rn(sc);
        const bool safe_h2 = (sc <= 65000.0f);
        const uint32_t u[8] = {
            lo.x, (lo.x >> 24) | (lo.y << 8), (lo.y >> 16) | (lo.z << 16), lo.z >> 8,
            lo.w, (lo.w >> 24) | (hi.x << 8), (hi.x >> 16) | (hi.y << 16), hi.y >> 8
        };
        uint32_t pk[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t p0 = e2m3_pair_raw(u[i] & 0xFFFu);
            const uint32_t p1 = e2m3_pair_raw((u[i] >> 12) & 0xFFFu);
            if (safe_h2) {
                const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&p0), sc2);
                const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&p1), sc2);
                pk[i * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
                pk[i * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            } else {
                const __half2 r0 = *reinterpret_cast<const __half2*>(&p0);
                const __half2 r1 = *reinterpret_cast<const __half2*>(&p1);
                const __half2 h0 = __floats2half2_rn(__low2float(r0) * sc, __high2float(r0) * sc);
                const __half2 h1 = __floats2half2_rn(__low2float(r1) * sc, __high2float(r1) * sc);
                pk[i * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
                pk[i * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
        }
        sm[warp][c_in_tile][0] = make_uint4(pk[0],  pk[1],  pk[2],  pk[3]);
        sm[warp][c_in_tile][1] = make_uint4(pk[4],  pk[5],  pk[6],  pk[7]);
        sm[warp][c_in_tile][2] = make_uint4(pk[8],  pk[9],  pk[10], pk[11]);
        sm[warp][c_in_tile][3] = make_uint4(pk[12], pk[13], pk[14], pk[15]);
    } else if (col < N_pad8) {
        sm[warp][c_in_tile][0] = make_uint4(0,0,0,0);
        sm[warp][c_in_tile][1] = make_uint4(0,0,0,0);
        sm[warp][c_in_tile][2] = make_uint4(0,0,0,0);
        sm[warp][c_in_tile][3] = make_uint4(0,0,0,0);
    }
    __syncwarp();
    const int r_sub = lane >> 2;
    const int v4 = lane & 3;
#pragma unroll
    for (int rb = 0; rb < 32; rb += 8) {
        const int r = rb + r_sub;
        const int gc = tile * 32 + r;
        if (gc < N_pad8) {
            reinterpret_cast<uint4*>(dst + (size_t)gc * (size_t)K + (size_t)g * 32u)[v4] = sm[warp][r][v4];
        }
    }
}

// 1C. Coalesced smem-staged QPN2 (NVFP4) -> contiguous row-major [N_pad8, K] FP16 * 2^-7 dequant!
extern "C" __global__ void __launch_bounds__(128)
tf_sm70_dequant_qpn2_f16(
    const unsigned char* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __half* __restrict__ dst,
    int N, int N_pad8, int K)
{
    __shared__ uint4 sm[4][32][2];
    const int kg = K >> 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp;
    const int total_blks = ((N_pad8 + 31) / 32) * kg;
    if (blk >= total_blks) return;
    const int tile = blk / kg;
    const int g = blk - tile * kg;
    const int qp = (lane >> 2) & 3;
    const int c_in_tile = qp * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col = tile * 32 + c_in_tile;

    if (col < N) {
        const size_t idx = ((size_t)tile * kg + g) * 32u + lane;
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(w_codes) + idx);
        const __half2 sc = e4m3_to_h2_2p7(__ldg(w_scales + idx));
        __half2 bf[8];
        dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
        dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
        const uint32_t* pk = reinterpret_cast<const uint32_t*>(bf);
        sm[warp][c_in_tile][0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        sm[warp][c_in_tile][1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    } else if (col < N_pad8) {
        sm[warp][c_in_tile][0] = make_uint4(0,0,0,0);
        sm[warp][c_in_tile][1] = make_uint4(0,0,0,0);
    }
    __syncwarp();
    const int r_sub = lane >> 1;
    const int v4 = lane & 1;
#pragma unroll
    for (int rb = 0; rb < 32; rb += 16) {
        const int r = rb + r_sub;
        const int gc = tile * 32 + r;
        if (gc < N_pad8) {
            reinterpret_cast<uint4*>(dst + (size_t)gc * (size_t)K + (size_t)g * 16u)[v4] = sm[warp][r][v4];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_sm70_reduce_sk_f32(const float* __restrict__ part, float* __restrict__ Y, int total, int sk_grid, float scale) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    float sum = 0.0f;
    for (int s = 0; s < sk_grid; ++s) sum += part[(size_t)s * total + i];
    Y[i] = sum * scale;
}

extern "C" __global__ void __launch_bounds__(256)
tf_sm70_reduce_sk_bf16(const float* __restrict__ part, uint16_t* __restrict__ Y, int total, int sk_grid, float scale) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    float sum = 0.0f;
    for (int s = 0; s < sk_grid; ++s) sum += part[(size_t)s * total + i];
    Y[i] = f32_to_bf16(sum * scale);
}

extern "C" __global__ void __launch_bounds__(256)
tf_sm70_crop_f32(const float* __restrict__ src, float* __restrict__ dst, int M, int N, int N_pad) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= M * N) return;
    const int r = idx / N;
    const int c = idx - r * N;
    dst[idx] = src[(size_t)r * N_pad + c];
}

extern "C" __global__ void __launch_bounds__(256)
tf_sm70_crop_f32_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int M, int N, int N_pad) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= M * N) return;
    const int r = idx / N;
    const int c = idx - r * N;
    dst[idx] = f32_to_bf16(src[(size_t)r * N_pad + c]);
}

// ============================================================================
// 2. QPN2-MoE KERNELS (NVFP4 Routed Experts: Decode M=1..32 + Prefill M>=32)
//    Per-expert layout inside existing up / down DeviceBuffer (0 B extra VRAM!):
//      up:   expert e starts at e * up_bytes;   codes = [N/32][2][K/16][32] uint2 (first 8/9), scales = u8 (last 1/9)
//      down: expert e starts at e * down_bytes; codes = [N/32][K/16][32] uint2    (first 8/9), scales = u8 (last 1/9)
// ============================================================================
template <int SPLITK>
__device__ __forceinline__ void qpn2_moe_w13_dec_body(
    const unsigned char* __restrict__ up_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    __half* __restrict__ out,
    int N, int K, int slots, int skip)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int tile = blockIdx.x % nt;
    const int rblk = blockIdx.x / nt;
    const int r0 = rblk * 8;
    if (r0 >= cnt) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const bool rvalid = (r0 + r8) < cnt;
    const int pr = rvalid ? __ldg(members + first + r0 + r8) : 0;
    const __half* xrow = X + (size_t)(pr / slots) * (size_t)K;

    const int G = K >> 4;
    const int Gq = G / SPLITK;
    const int g0 = warp * Gq;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 8u;
    const size_t codes_bytes = (size_t)N * (size_t)K;
    const unsigned char* ep = up_buf + (size_t)e * exp_bytes;
    const size_t tile_elems = (size_t)G * 32u;
    const uint32_t te32 = (uint32_t)tile_elems;
    const size_t off = (size_t)tile * 2u * tile_elems + lane;
    const uint2* cg = reinterpret_cast<const uint2*>(ep) + off;
    const uint8_t* sg = ep + codes_bytes + off;

    float cg_acc[8] = {0,0,0,0,0,0,0,0};
    float cu_acc[8] = {0,0,0,0,0,0,0,0};
    for (int g = g0; g < g0 + Gq; ++g) {
        // Issue gate + up loads together for 2x HBM2 MLP, while keeping live regs <= 64 (8 CTAs/SM)!
        const size_t goff = (size_t)g * 32u;
        const uint2 qg = __ldcs(cg + goff);
        const uint8_t sgb = __ldg(sg + goff);
        const uint2 qu = __ldcs(cg + goff + te32);
        const uint8_t sub = __ldg(sg + goff + te32);
        const __half2 scg = e4m3_to_h2_2p7(sgb);
        const __half2 scu = e4m3_to_h2_2p7(sub);
        __half2 w[4];
        const uint32_t* b = reinterpret_cast<const uint32_t*>(w);
        {
            const uint4 a = rvalid ? __ldg(reinterpret_cast<const uint4*>(xrow + g * 16)) : make_uint4(0,0,0,0);
            dequant8_fp4_tm(qg.x, scg, w);
            mma884(cg_acc, a.x, a.y, b[0], b[1]);
            mma884(cg_acc, a.z, a.w, b[2], b[3]);
            dequant8_fp4_tm(qu.x, scu, w);
            mma884(cu_acc, a.x, a.y, b[0], b[1]);
            mma884(cu_acc, a.z, a.w, b[2], b[3]);
        }
        {
            const uint4 a = rvalid ? __ldg(reinterpret_cast<const uint4*>(xrow + g * 16 + 8)) : make_uint4(0,0,0,0);
            dequant8_fp4_tm(qg.y, scg, w);
            mma884(cg_acc, a.x, a.y, b[0], b[1]);
            mma884(cg_acc, a.z, a.w, b[2], b[3]);
            dequant8_fp4_tm(qu.y, scu, w);
            mma884(cu_acc, a.x, a.y, b[0], b[1]);
            mma884(cu_acc, a.z, a.w, b[2], b[3]);
        }
    }

    const float gs7_g = gscales[e * 2 + 0] * 128.0f;
    const float gs7_u = gscales[e * 2 + 1] * 128.0f;

    if constexpr (SPLITK == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = r0 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            if (rr < cnt) {
                const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                const int oslot = __ldg(members + first + rr);
                const float gv = cg_acc[i] * gs7_g;
                out[(size_t)oslot * N + col] = f32_to_f16_clamped((gv / (1.0f + __expf(-gv))) * (cu_acc[i] * gs7_u));
            }
        }
        return;
    }

    // Single cs[SPLITK][256] (4,128 B total SMEM -> 8 CTAs/SM under 64 KiB carveout!) with 2-pass scatter.
    __shared__ float cs[SPLITK][256];
    __shared__ int s_oslot[8];
    const int rows_loc = min(cnt - r0, 8);
    if ((int)threadIdx.x < rows_loc) s_oslot[threadIdx.x] = __ldg(members + first + r0 + threadIdx.x);
    const int tot = rows_loc * 32;
    constexpr int EPT = (SPLITK > 1) ? (256 / (SPLITK * 32)) : 1;
    float gv_buf[EPT];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rloc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        if (rloc < rows_loc) {
            const int c32 = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            cs[warp][rloc * 32 + c32] = cg_acc[i];
        }
    }
    __syncthreads();
    for (int k = 0, idx = threadIdx.x; idx < tot; idx += SPLITK * 32, ++k) {
        float gv = 0.0f;
#pragma unroll
        for (int w = 0; w < SPLITK; ++w) gv += cs[w][idx];
        gv_buf[k] = gv;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rloc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        if (rloc < rows_loc) {
            const int c32 = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            cs[warp][rloc * 32 + c32] = cu_acc[i];
        }
    }
    __syncthreads();
    for (int k = 0, idx = threadIdx.x; idx < tot; idx += SPLITK * 32, ++k) {
        const int rloc = idx >> 5, c32 = idx & 31;
        float uv = 0.0f;
#pragma unroll
        for (int w = 0; w < SPLITK; ++w) uv += cs[w][idx];
        const float gv = gv_buf[k] * gs7_g;
        uv *= gs7_u;
        out[(size_t)s_oslot[rloc] * N + tile * 32 + c32] = f32_to_f16_clamped((gv / (1.0f + __expf(-gv))) * uv);
    }
#else
    (void)up_buf; (void)gscales; (void)X; (void)items; (void)counts; (void)members; (void)out; (void)N; (void)K; (void)slots; (void)skip;
#endif
}

template <int SPLITK>
__device__ __forceinline__ void qpn2_moe_w2_dec_body(
    const unsigned char* __restrict__ dn_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    float* __restrict__ out,
    int N, int K, int skip)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int tile = blockIdx.x % nt;
    const int rblk = blockIdx.x / nt;
    const int r0 = rblk * 8;
    if (r0 >= cnt) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const bool rvalid = (r0 + r8) < cnt;
    const int pr = rvalid ? __ldg(members + first + r0 + r8) : 0;
    const __half* xrow = X + (size_t)pr * (size_t)K;

    const int G = K >> 4;
    const int Gq = G / SPLITK;
    const int g0 = warp * Gq;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 16u;
    const size_t codes_bytes = (size_t)N * (size_t)K / 2u;
    const unsigned char* ep = dn_buf + (size_t)e * exp_bytes;
    const size_t off = (size_t)tile * (size_t)G * 32u + lane;
    const uint2* cd = reinterpret_cast<const uint2*>(ep) + off;
    const uint8_t* sd = ep + codes_bytes + off;

    float acc[8] = {0,0,0,0,0,0,0,0};
#pragma unroll 2
    for (int g = g0; g < g0 + Gq; ++g) {
        const uint2 q = __ldcs(cd + (size_t)g * 32u);
        const __half2 sc2 = e4m3_to_h2_2p7(__ldg(sd + (size_t)g * 32u));
        __half2 w[4];
        const uint32_t* b = reinterpret_cast<const uint32_t*>(w);
        {
            const uint4 a = rvalid ? __ldg(reinterpret_cast<const uint4*>(xrow + g * 16)) : make_uint4(0,0,0,0);
            dequant8_fp4_tm(q.x, sc2, w);
            mma884(acc, a.x, a.y, b[0], b[1]);
            mma884(acc, a.z, a.w, b[2], b[3]);
        }
        {
            const uint4 a = rvalid ? __ldg(reinterpret_cast<const uint4*>(xrow + g * 16 + 8)) : make_uint4(0,0,0,0);
            dequant8_fp4_tm(q.y, sc2, w);
            mma884(acc, a.x, a.y, b[0], b[1]);
            mma884(acc, a.z, a.w, b[2], b[3]);
        }
    }

    const float gs7 = gscales[e] * 128.0f;

    if constexpr (SPLITK == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = r0 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            if (rr < cnt) {
                const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                const int oslot = __ldg(members + first + rr);
                out[(size_t)oslot * N + col] = acc[i] * gs7;
            }
        }
        return;
    }

    __shared__ float cs[SPLITK][256];
    __shared__ int s_oslot[8];
    const int rows_loc = min(cnt - r0, 8);
    if (threadIdx.x < rows_loc) s_oslot[threadIdx.x] = __ldg(members + first + r0 + threadIdx.x);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rloc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        if (rloc < rows_loc) {
            const int c32 = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            cs[warp][rloc * 32 + c32] = acc[i];
        }
    }
    __syncthreads();
    const int tot = rows_loc * 32;
    for (int idx = threadIdx.x; idx < tot; idx += SPLITK * 32) {
        const int rloc = idx >> 5, c32 = idx & 31;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < SPLITK; ++w) v += cs[w][idx];
        out[(size_t)s_oslot[rloc] * N + tile * 32 + c32] = v * gs7;
    }
#else
    (void)dn_buf; (void)gscales; (void)X; (void)items; (void)counts; (void)members; (void)out; (void)N; (void)K; (void)skip;
#endif
}

// 2B. QPN2-MoE PREFILL (RGRP=4 -> 32 rows x 128 cols/CTA, double-buffered K=32 smem staging!)
extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qpn2_moe_w13_pf(
    const unsigned char* __restrict__ up_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X_f16,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    __half* __restrict__ out,
    int N, int K, int slots, int skip)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int RGRP = 4;
    constexpr int ROWS = RGRP * 8; // 32 rows/CTA
    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int n_ctas_n = (nt + 3) >> 2;
    const int nt_blk = blockIdx.x % n_ctas_n;
    const int rblk = blockIdx.x / n_ctas_n;
    const int r0 = rblk * ROWS;
    if (r0 >= cnt) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = nt_blk * 4 + warp;
    const bool tile_ok = tile < nt;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);

    __shared__ int s_tok[ROWS];
    __shared__ int s_pr[ROWS];
    __shared__ __align__(16) __half sX[2][ROWS][40]; // 2 x 32 x 40 halfs = 5,120 B: double-buffered + 80B stride (0 LDS.128 bank conflicts, 2x fewer barriers!)
    if (tid < ROWS) {
        const bool ok = (r0 + tid) < cnt;
        const int pr = ok ? __ldg(members + first + r0 + tid) : -1;
        s_pr[tid] = pr;
        s_tok[tid] = ok ? (pr / slots) : -1;
    }
    __syncthreads();

    const int G = K >> 4;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 8u;
    const size_t codes_bytes = (size_t)N * (size_t)K;
    const unsigned char* ep = up_buf + (size_t)e * exp_bytes;
    const size_t tile_elems = (size_t)G * 32u;
    const size_t off = (size_t)(tile_ok ? tile : 0) * 2u * tile_elems + lane;
    const uint2* cg = reinterpret_cast<const uint2*>(ep) + off;
    const uint2* cu = cg + tile_elems;
    const uint8_t* sg = ep + codes_bytes + off;
    const uint8_t* su = sg + tile_elems;

    float cg_acc[RGRP][8], cu_acc[RGRP][8];
#pragma unroll
    for (int rg = 0; rg < RGRP; ++rg)
#pragma unroll
        for (int i = 0; i < 8; ++i) { cg_acc[rg][i] = 0.0f; cu_acc[rg][i] = 0.0f; }

    // 128 threads load 32 rows x 32 halfs = 128 uint4 (1 uint4/thread!)
    const int lrow = tid >> 2;
    const int h8 = tid & 3;
    const int tok = s_tok[lrow];
    const __half* x_base = (tok >= 0) ? (X_f16 + (size_t)tok * K + h8 * 8) : nullptr;
    if (G > 0) {
        *reinterpret_cast<uint4*>(&sX[0][lrow][h8 * 8]) =
            (x_base != nullptr) ? __ldg(reinterpret_cast<const uint4*>(x_base))
                                : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    for (int g = 0, step = 0; g < G; g += 2, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        uint4 next_x = make_uint4(0, 0, 0, 0);
        if (g + 2 < G && x_base != nullptr) {
            next_x = __ldg(reinterpret_cast<const uint4*>(x_base + (size_t)(g + 2) * 16u));
        }

        if (tile_ok) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gs = g + sub;
                const uint2 qg = __ldg(cg + (size_t)gs * 32u);
                const __half2 scg = e4m3_to_h2_2p7(__ldg(sg + (size_t)gs * 32u));
                __half2 bfg[8];
                dequant8_fp4_tm(qg.x, scg, *reinterpret_cast<__half2(*)[4]>(bfg));
                dequant8_fp4_tm(qg.y, scg, *reinterpret_cast<__half2(*)[4]>(bfg + 4));
                const uint32_t* Bg = reinterpret_cast<const uint32_t*>(bfg);

                const uint2 qu = __ldg(cu + (size_t)gs * 32u);
                const __half2 scu = e4m3_to_h2_2p7(__ldg(su + (size_t)gs * 32u));
                __half2 bfu[8];
                dequant8_fp4_tm(qu.x, scu, *reinterpret_cast<__half2(*)[4]>(bfu));
                dequant8_fp4_tm(qu.y, scu, *reinterpret_cast<__half2(*)[4]>(bfu + 4));
                const uint32_t* Bu = reinterpret_cast<const uint32_t*>(bfu);

                const int k_off = sub * 16;
#pragma unroll
                for (int rg = 0; rg < RGRP; ++rg) {
                    const int r = rg * 8 + r8;
                    const uint4 a01 = *reinterpret_cast<const uint4*>(&sX[cur][r][k_off + 0]);
                    const uint4 a23 = *reinterpret_cast<const uint4*>(&sX[cur][r][k_off + 8]);
                    mma884(cg_acc[rg], a01.x, a01.y, Bg[0], Bg[1]);
                    mma884(cg_acc[rg], a01.z, a01.w, Bg[2], Bg[3]);
                    mma884(cg_acc[rg], a23.x, a23.y, Bg[4], Bg[5]);
                    mma884(cg_acc[rg], a23.z, a23.w, Bg[6], Bg[7]);
                    mma884(cu_acc[rg], a01.x, a01.y, Bu[0], Bu[1]);
                    mma884(cu_acc[rg], a01.z, a01.w, Bu[2], Bu[3]);
                    mma884(cu_acc[rg], a23.x, a23.y, Bu[4], Bu[5]);
                    mma884(cu_acc[rg], a23.z, a23.w, Bu[6], Bu[7]);
                }
            }
        }
        if (g + 2 < G) {
            *reinterpret_cast<uint4*>(&sX[nxt][lrow][h8 * 8]) = next_x;
            __syncthreads();
        }
    }

    if (!tile_ok) return;
    const float gs7_g = gscales[e * 2 + 0] * 128.0f;
    const float gs7_u = gscales[e * 2 + 1] * 128.0f;
#pragma unroll
    for (int rg = 0; rg < RGRP; ++rg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = rg * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int oslot = s_pr[rr];
            if (oslot >= 0) {
                const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                const float gv = cg_acc[rg][i] * gs7_g;
                out[(size_t)oslot * N + col] = f32_to_f16_clamped((gv / (1.0f + __expf(-gv))) * (cu_acc[rg][i] * gs7_u));
            }
        }
    }
#else
    (void)up_buf; (void)gscales; (void)X_f16; (void)items; (void)counts; (void)members; (void)out; (void)N; (void)K; (void)slots; (void)skip;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qpn2_moe_w2_pf(
    const unsigned char* __restrict__ dn_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X_f16,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    float* __restrict__ out,
    int N, int K, int skip)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int RGRP = 4;
    constexpr int ROWS = RGRP * 8;
    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int n_ctas_n = (nt + 3) >> 2;
    const int nt_blk = blockIdx.x % n_ctas_n;
    const int rblk = blockIdx.x / n_ctas_n;
    const int r0 = rblk * ROWS;
    if (r0 >= cnt) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = nt_blk * 4 + warp;
    const bool tile_ok = tile < nt;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);

    __shared__ int s_pr[ROWS];
    __shared__ __align__(16) __half sX[2][ROWS][40]; // 2 x 32 x 40 halfs = 5,120 B: double-buffered + 80B stride (0 LDS.128 bank conflicts, 2x fewer barriers!)
    if (tid < ROWS) {
        const bool ok = (r0 + tid) < cnt;
        s_pr[tid] = ok ? __ldg(members + first + r0 + tid) : -1;
    }
    __syncthreads();

    const int G = K >> 4;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 16u;
    const size_t codes_bytes = (size_t)N * (size_t)K / 2u;
    const unsigned char* ep = dn_buf + (size_t)e * exp_bytes;
    const size_t off = (size_t)(tile_ok ? tile : 0) * (size_t)G * 32u + lane;
    const uint2* cd = reinterpret_cast<const uint2*>(ep) + off;
    const uint8_t* sd = ep + codes_bytes + off;

    float acc[RGRP][8];
#pragma unroll
    for (int rg = 0; rg < RGRP; ++rg)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[rg][i] = 0.0f;

    const int lrow = tid >> 2;
    const int h8 = tid & 3;
    const int pr = s_pr[lrow];
    const __half* x_base = (pr >= 0) ? (X_f16 + (size_t)pr * K + h8 * 8) : nullptr;
    if (G > 0) {
        *reinterpret_cast<uint4*>(&sX[0][lrow][h8 * 8]) =
            (x_base != nullptr) ? __ldg(reinterpret_cast<const uint4*>(x_base))
                                : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    for (int g = 0, step = 0; g < G; g += 2, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        uint4 next_x = make_uint4(0, 0, 0, 0);
        if (g + 2 < G && x_base != nullptr) {
            next_x = __ldg(reinterpret_cast<const uint4*>(x_base + (size_t)(g + 2) * 16u));
        }

        if (tile_ok) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gs = g + sub;
                const uint2 q = __ldg(cd + (size_t)gs * 32u);
                const __half2 sc = e4m3_to_h2_2p7(__ldg(sd + (size_t)gs * 32u));
                __half2 bf[8];
                dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
                dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
                const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
                const int k_off = sub * 16;
#pragma unroll
                for (int rg = 0; rg < RGRP; ++rg) {
                    const int r = rg * 8 + r8;
                    const uint4 a01 = *reinterpret_cast<const uint4*>(&sX[cur][r][k_off + 0]);
                    const uint4 a23 = *reinterpret_cast<const uint4*>(&sX[cur][r][k_off + 8]);
                    mma884(acc[rg], a01.x, a01.y, B[0], B[1]);
                    mma884(acc[rg], a01.z, a01.w, B[2], B[3]);
                    mma884(acc[rg], a23.x, a23.y, B[4], B[5]);
                    mma884(acc[rg], a23.z, a23.w, B[6], B[7]);
                }
            }
        }
        if (g + 2 < G) {
            *reinterpret_cast<uint4*>(&sX[nxt][lrow][h8 * 8]) = next_x;
            __syncthreads();
        }
    }

    if (!tile_ok) return;
    const float gs7 = gscales[e] * 128.0f;
#pragma unroll
    for (int rg = 0; rg < RGRP; ++rg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = rg * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int oslot = s_pr[rr];
            if (oslot >= 0) {
                const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                out[(size_t)oslot * N + col] = acc[rg][i] * gs7;
            }
        }
    }
#else
    (void)dn_buf; (void)gscales; (void)X_f16; (void)items; (void)counts; (void)members; (void)out; (void)N; (void)K; (void)skip;
#endif
}

// ============================================================================
// 3. CHUNKWISE WY C=32 HMMA.884 GDN PREFILL (works for NV=32/NK=16 & NV=16/NK=8!)
//    Stage 1: tf_sm70_gdn_wy_front_prep (grid=(NV, NC), block=128)
//             Fuses conv1d + SiLU + L2-norm(Q, K) + g/beta + WY prep (HMMA.884 K@K^T + forward sub)!
//    Stage 2: tf_sm70_gdn_wy_recur (grid=(NV, 4), block=128)
//             HMMA.884 chunk recurrence -> writes FP32 ys[rows, NV*128] + updates state_out!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_sm70_gdn_wy_front_prep(
    const __nv_bfloat16* __restrict__ P,
    const __nv_bfloat16* __restrict__ cs,
    const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ Q_h,  // [NV, NC, 32, 128]
    __half* __restrict__ K_h,  // [NV, NC, 32, 128]
    __half* __restrict__ W_h,  // [NV, NC, 32, 128]
    __half* __restrict__ U_h,  // [NV, NC, 32, 128]
    float* __restrict__ G_out, // [NV, NC, 32]
    int rows, int row_off, int NK, int NV)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int C = 32, D = 128, TAPS = 4;
    const int hv = blockIdx.x;
    const int ci = blockIdx.y;
    const int NC = gridDim.y;
    const int t0 = ci * C;
    const int n = min(C, rows - t0);
    const int hk = hv / (NV / NK);
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, r8 = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int conv_dim = (2 * NK + NV) * D;
    const int pw = conv_dim + NV * D + 2 * NV;
    const int ch_q = hk * D + tid;
    const int ch_k = NK * D + hk * D + tid;
    const int ch_v = 2 * NK * D + hv * D + tid;

    float wq[TAPS], wk[TAPS], wv[TAPS];
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        wq[tap] = __bfloat162float(cw[ch_q * TAPS + tap]);
        wk[tap] = __bfloat162float(cw[ch_k * TAPS + tap]);
        wv[tap] = __bfloat162float(cw[ch_v * TAPS + tap]);
    }
    const float nea = -__expf(a_log[hv]);
    const float dtb = dt_bias[hv];

    __shared__ __half sK[C][D];       // 8 KiB
    __shared__ float sBuf[C][D];      // 16 KiB (reused for Q, then K, then W, then U!)
    __shared__ float sG[C], sB[C];
    __shared__ float sA[C][C + 1];    // 4.2 KiB -> total 28.5 KiB (3 CTAs/SM!)

    // 1. g and beta + prefix sum of log-decay g_log
    if (tid < C) {
        if (tid < n) {
            const int r = row_off + t0 + tid;
            const float b_in = __bfloat162float(P[(size_t)r * pw + conv_dim + NV * D + hv]);
            const float a_in = __bfloat162float(P[(size_t)r * pw + conv_dim + NV * D + NV + hv]);
            sG[tid] = nea * softplus_f(a_in + dtb);
            sB[tid] = bf_round(sigmoid_f(b_in));
        } else {
            sG[tid] = 0.0f;
            sB[tid] = 0.0f;
        }
    }

    auto conv_silu = [&](int ch, const float (&wt)[TAPS], int j) -> float {
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < TAPS; ++tap) {
            const int at = row_off + t0 + j + tap;
            const float xv = (at < TAPS - 1)
                ? __bfloat162float(cs[(size_t)at * conv_dim + ch])
                : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * pw + ch]);
            acc += wt[tap] * xv;
        }
        return bf_round(acc / (1.0f + __expf(-acc)));
    };

    const size_t cbase = ((size_t)hv * NC + ci) * C * D;

    // 2. Q: conv + SiLU + L2-norm * rsqrt(128) -> Q_h
    for (int j = 0; j < C; ++j) sBuf[j][tid] = (j < n) ? conv_silu(ch_q, wq, j) : 0.0f;
    __syncthreads();
    for (int j = warp; j < C; j += 4) {
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { v4[i] = sBuf[j][lane * 4 + i]; ss += v4[i] * v4[i]; }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = (j < n) ? (rsqrtf(ss + 1e-6f) * 0.08838834764831845f) : 0.0f; // 1/sqrt(128)
#pragma unroll
        for (int i = 0; i < 4; ++i) Q_h[cbase + j * D + lane * 4 + i] = __float2half_rn(v4[i] * inv);
    }
    __syncthreads();

    // 3. K: conv + SiLU + L2-norm -> sK & K_h
    for (int j = 0; j < C; ++j) sBuf[j][tid] = (j < n) ? conv_silu(ch_k, wk, j) : 0.0f;
    __syncthreads();
    for (int j = warp; j < C; j += 4) {
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { v4[i] = sBuf[j][lane * 4 + i]; ss += v4[i] * v4[i]; }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv = (j < n) ? rsqrtf(ss + 1e-6f) : 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half kh = __float2half_rn(v4[i] * inv);
            sK[j][lane * 4 + i] = kh;
            K_h[cbase + j * D + lane * 4 + i] = kh;
        }
    }
    if (tid == 0) {
        float acc = 0.0f;
        for (int r = 0; r < C; ++r) { acc += sG[r]; sG[r] = acc; }
    }
    __syncthreads();
    if (tid < C) G_out[((size_t)hv * NC + ci) * C + tid] = sG[tid];

    // 4. HMMA.884 strictly lower-triangular A = beta_i * exp(G_i - G_j) * (K @ K^T)
    const int row0 = warp * 8;
    const __half* ka = &sK[row0 + r8][0];
    const __half* kb = &sK[qp * 8 + r8][0];
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k = 0; k < D; k += 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(ka + k);
        const uint4 b = *reinterpret_cast<const uint4*>(kb + k);
        mma884(acc, a.x, a.y, b.x, b.y);
        mma884(acc, a.z, a.w, b.z, b.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = row0 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int cc = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        sA[rr][cc] = (cc < rr && rr < n && cc < n) ? (sB[rr] * __expf(sG[rr] - sG[cc]) * acc[i]) : 0.0f;
    }
    __syncthreads();

    // 5. Forward substitution for W -> W_h
    for (int i = 0; i < C; ++i) {
        float wi = (i < n) ? (sB[i] * __expf(sG[i]) * __half2float(sK[i][tid])) : 0.0f;
        for (int j = 0; j < i; ++j) wi -= sA[i][j] * sBuf[j][tid];
        sBuf[i][tid] = wi;
        W_h[cbase + i * D + tid] = f32_to_f16_clamped(wi);
    }
    // 6. V conv + SiLU + forward substitution for U -> U_h
    for (int i = 0; i < C; ++i) {
        float ui = (i < n) ? (sB[i] * conv_silu(ch_v, wv, i)) : 0.0f;
        for (int j = 0; j < i; ++j) ui -= sA[i][j] * sBuf[j][tid];
        sBuf[i][tid] = ui;
        U_h[cbase + i * D + tid] = f32_to_f16_clamped(ui);
    }
#else
    (void)P; (void)cs; (void)cw; (void)a_log; (void)dt_bias; (void)Q_h; (void)K_h; (void)W_h; (void)U_h; (void)G_out; (void)rows; (void)NK; (void)NV;
#endif
}

extern "C" __global__ void __launch_bounds__(128, 3)
tf_sm70_gdn_wy_recur(
    const __half* __restrict__ Q_h,
    const __half* __restrict__ K_h,
    const __half* __restrict__ W_h,
    const __half* __restrict__ U_h,
    const float* __restrict__ G_in,
    const float* __restrict__ S_in,
    float* __restrict__ S_out,
    float* __restrict__ ys_out, // [rows, NV * 128] FP32 (exact fn_gdn_norm input layout!)
    int rows, int NV, int NC)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // R4 Volta DV_T=32 kernel: grid=(NV, 4) = 128 CTAs (0 idle SMs!), blk=128 (4 warps, 100% active!), 28 KiB SMEM (3 CTAs/SM), 4 barriers/chunk!
    constexpr int C = 32, D = 128, DV_T = 32;
    const int hv = blockIdx.x, dv0 = blockIdx.y * DV_T;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = warp * 8;
    const int qp = (lane >> 2) & 3, r8 = (lane & 3) + ((lane & 16) ? 4 : 0);

    __shared__ float sS[DV_T][D];            // 16 KiB
    __shared__ union {
        __half sS_h[DV_T][D];                //  8 KiB (Phase 1)
        __half sKdecT[D][C];                 //  8 KiB (Phase 3 reuse!)
    } su;
    __shared__ __half sVnewT[DV_T][C];       //  2 KiB
    __shared__ __half sMat[C][C];            //  2 KiB

    for (int i = tid; i < DV_T * D; i += 128) {
        const int r = i >> 7, c = i & 127;
        sS[r][c] = S_in[((size_t)hv * D + (dv0 + r)) * D + c];
    }
    __syncthreads();

    for (int ci = 0; ci < NC; ++ci) {
        const int t0 = ci * C;
        const int n = min(C, rows - t0);
        const size_t cbase = ((size_t)hv * NC + ci) * C * D;
        const __half* Qc = Q_h + cbase;
        const __half* Kc = K_h + cbase;
        const __half* Wc = W_h + cbase;
        const __half* Uc = U_h + cbase;
        const float* Gc = G_in + ((size_t)hv * NC + ci) * C;

        // Convert 32 state rows sS[0..31] -> su.sS_h[0..31]
        for (int i = tid; i < DV_T * D; i += 128) {
            const int r = i >> 7, c = i & 127;
            su.sS_h[r][c] = f32_to_f16_clamped(sS[r][c]);
        }
        __syncthreads(); // Barrier #1

        // Phase 1 (all 4 warps active): V_new, Attn, and O_inter (kept in regs!)
        float acc_inter[8] = {0,0,0,0,0,0,0,0};
        {
            const __half* wrow = Wc + (row0 + r8) * D;
            const __half* qrow = Qc + (row0 + r8) * D;
            const __half* srow = &su.sS_h[qp * 8 + r8][0];
            float acc_w[8] = {0,0,0,0,0,0,0,0};
#pragma unroll 2
            for (int k = 0; k < D; k += 8) {
                const uint4 aw = *reinterpret_cast<const uint4*>(wrow + k);
                const uint4 aq = *reinterpret_cast<const uint4*>(qrow + k);
                const uint4 b  = *reinterpret_cast<const uint4*>(srow + k);
                mma884(acc_w, aw.x, aw.y, b.x, b.y);
                mma884(acc_w, aw.z, aw.w, b.z, b.w);
                mma884(acc_inter, aq.x, aq.y, b.x, b.y);
                mma884(acc_inter, aq.z, aq.w, b.z, b.w);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = row0 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
                const int cc = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                sVnewT[cc][rr] = (rr < n) ? f32_to_f16_clamped(__half2float(Uc[rr * D + dv0 + cc]) - acc_w[i]) : __float2half_rn(0.0f);
            }
        }
        {
            const __half* qrow = Qc + (row0 + r8) * D;
            const __half* krow = Kc + (qp * 8 + r8) * D;
            float acc_a[8] = {0,0,0,0,0,0,0,0};
#pragma unroll 2
            for (int k = 0; k < D; k += 8) {
                const uint4 a = *reinterpret_cast<const uint4*>(qrow + k);
                const uint4 b = *reinterpret_cast<const uint4*>(krow + k);
                mma884(acc_a, a.x, a.y, b.x, b.y);
                mma884(acc_a, a.z, a.w, b.z, b.w);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = row0 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
                const int cc = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                sMat[rr][cc] = __float2half_rn((cc <= rr && rr < n && cc < n) ? (acc_a[i] * __expf(Gc[rr] - Gc[cc])) : 0.0f);
            }
        }
        __syncthreads(); // Barrier #2

        // Phase 2 (all 4 warps active): O_intra = sMat @ sVnewT^T -> write ys_out + stage full su.sKdecT[128][32]!
        {
            const __half* arow = &sMat[row0 + r8][0];
            const __half* vtrow = &sVnewT[qp * 8 + r8][0];
            float acc_intra[8] = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int k = 0; k < C; k += 8) {
                const uint4 a = *reinterpret_cast<const uint4*>(arow + k);
                const uint4 b = *reinterpret_cast<const uint4*>(vtrow + k);
                mma884(acc_intra, a.x, a.y, b.x, b.y);
                mma884(acc_intra, a.z, a.w, b.z, b.w);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = row0 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
                const int cc = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                if (rr < n) {
                    ys_out[((size_t)(t0 + rr) * NV + hv) * D + dv0 + cc] = acc_inter[i] * __expf(Gc[rr]) + acc_intra[i];
                }
            }
        }
        const float g_last = Gc[n - 1];
        const float decay_chunk = __expf(g_last);
        for (int i = tid; i < C * D; i += 128) {
            const int r = i >> 7, c = i & 127;
            su.sKdecT[c][r] = (r < n) ? f32_to_f16_clamped(__half2float(Kc[r * D + c]) * __expf(g_last - Gc[r])) : __float2half_rn(0.0f);
        }
        __syncthreads(); // Barrier #3

        // Phase 3 (all 4 warps active, ZERO inner barriers!): Update full sS[32][128]
        const __half* vtrow = &sVnewT[row0 + r8][0];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k0 = kt * 32;
            const __half* ktrow = &su.sKdecT[k0 + qp * 8 + r8][0];
            float acc[8] = {0,0,0,0,0,0,0,0};
#pragma unroll
            for (int c = 0; c < C; c += 8) {
                const uint4 a = *reinterpret_cast<const uint4*>(vtrow + c);
                const uint4 b = *reinterpret_cast<const uint4*>(ktrow + c);
                mma884(acc, a.x, a.y, b.x, b.y);
                mma884(acc, a.z, a.w, b.z, b.w);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int vr = row0 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
                const int kc = k0 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                sS[vr][kc] = sS[vr][kc] * decay_chunk + acc[i];
            }
        }
        __syncthreads(); // Barrier #4
    }

    for (int i = tid; i < DV_T * D; i += 128) {
        const int r = i >> 7, c = i & 127;
        S_out[((size_t)hv * D + (dv0 + r)) * D + c] = sS[r][c];
    }
#else
    (void)Q_h; (void)K_h; (void)W_h; (void)U_h; (void)G_in; (void)S_in; (void)S_out; (void)ys_out; (void)rows; (void)NV; (void)NC;
#endif
}

// ============================================================================
// 4. HMMA.884 FLASH-ATTN-2 QSA PREFILL (Dense Br=32 + General Sparse 1-row x G=8)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qsa_prefill_dense_hmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    const int* __restrict__ POS0,
    __nv_bfloat16* __restrict__ AO,
    int n, int H, int HK, float scale)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int D = 256;
    constexpr int STRIDE = 264;
    __shared__ __half sQ[32][STRIDE];
    __shared__ __half sKV[32][STRIDE];
    __shared__ __half sP[32][32];

    const int pos0 = POS0[0];
    const int r0 = blockIdx.x * 32;
    const int hq = blockIdx.y;
    const int G = H / HK;
    const int hk = hq / G;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r_in_w = (lane & 3) + ((lane & 16) ? 4 : 0);

    for (int e = threadIdx.x; e < 32 * 32; e += 128) {
        const int r = e >> 5;
        const int d8 = (e & 31) * 8;
        const int gr = r0 + r;
        if (gr < n) {
            const uint4 v = *reinterpret_cast<const uint4*>(Q + ((size_t)gr * H + hq) * D + d8);
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            __half2 out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[j] = bf2_to_h2_clamped(words[j]);
            }
            *reinterpret_cast<uint4*>(&sQ[r][d8]) = *reinterpret_cast<const uint4*>(out);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][d8]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    float O[8][8];
#pragma unroll
    for (int db = 0; db < 8; ++db)
#pragma unroll
        for (int i = 0; i < 8; ++i) O[db][i] = 0.0f;

    const int w_r_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int w_r_hi = w_r_lo | 2;
    const int gr_lo = r0 + warp * 8 + w_r_lo;
    const int gr_hi = r0 + warp * 8 + w_r_hi;
    const int pos_lo = pos0 + gr_lo;
    const int pos_hi = pos0 + gr_hi;

    float m_lo = -INFINITY, l_lo = 0.0f;
    float m_hi = -INFINITY, l_hi = 0.0f;
    const int max_key = min(pos0 + min(r0 + 32, n), pos0 + n);

    for (int t0 = 0; t0 < max_key; t0 += 32) {
        for (int e = threadIdx.x; e < 32 * 32; e += 128) {
            const int k = e >> 5;
            const int d8 = (e & 31) * 8;
            const int gk = t0 + k;
            if (gk < max_key) {
                const uint4 v = *reinterpret_cast<const uint4*>(KC + ((size_t)gk * HK + hk) * D + d8);
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                __half2 out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out[j] = bf2_to_h2_clamped(words[j]);
                }
                *reinterpret_cast<uint4*>(&sKV[k][d8]) = *reinterpret_cast<const uint4*>(out);
            } else {
                *reinterpret_cast<uint4*>(&sKV[k][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float S[8] = {0,0,0,0,0,0,0,0};
        const __half* q_row = &sQ[warp * 8 + r_in_w][0];
        const __half* k_row = &sKV[qp * 8 + r_in_w][0];
#pragma unroll 4
        for (int k4 = 0; k4 < D; k4 += 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(q_row + k4);
            const uint2 b = *reinterpret_cast<const uint2*>(k_row + k4);
            mma884(S, a.x, a.y, b.x, b.y);
        }

        const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
        const int c[4] = { col0, col0 + 1, col0 + 4, col0 + 5 };
        float slo[4] = {
            (t0 + c[0] <= pos_lo) ? S[0] * scale : -INFINITY,
            (t0 + c[1] <= pos_lo) ? S[1] * scale : -INFINITY,
            (t0 + c[2] <= pos_lo) ? S[4] * scale : -INFINITY,
            (t0 + c[3] <= pos_lo) ? S[5] * scale : -INFINITY
        };
        float shi[4] = {
            (t0 + c[0] <= pos_hi) ? S[2] * scale : -INFINITY,
            (t0 + c[1] <= pos_hi) ? S[3] * scale : -INFINITY,
            (t0 + c[2] <= pos_hi) ? S[6] * scale : -INFINITY,
            (t0 + c[3] <= pos_hi) ? S[7] * scale : -INFINITY
        };

        float ml = fmaxf(fmaxf(slo[0], slo[1]), fmaxf(slo[2], slo[3]));
        float mh = fmaxf(fmaxf(shi[0], shi[1]), fmaxf(shi[2], shi[3]));
        ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 2));
        ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 4));
        ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 8));
        mh = fmaxf(mh, __shfl_xor_sync(0xffffffffu, mh, 2));
        mh = fmaxf(mh, __shfl_xor_sync(0xffffffffu, mh, 4));
        mh = fmaxf(mh, __shfl_xor_sync(0xffffffffu, mh, 8));

        const float m_lo_new = fmaxf(m_lo, ml);
        const float m_hi_new = fmaxf(m_hi, mh);
        const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : expf(m_lo - m_lo_new);
        const float alpha_hi = (m_hi == -INFINITY) ? 0.0f : expf(m_hi - m_hi_new);

        float plo[4], phi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            plo[j] = (slo[j] == -INFINITY) ? 0.0f : expf(slo[j] - m_lo_new);
            phi[j] = (shi[j] == -INFINITY) ? 0.0f : expf(shi[j] - m_hi_new);
        }
        float ll = (plo[0] + plo[1]) + (plo[2] + plo[3]);
        float lh = (phi[0] + phi[1]) + (phi[2] + phi[3]);
        ll += __shfl_xor_sync(0xffffffffu, ll, 2);
        ll += __shfl_xor_sync(0xffffffffu, ll, 4);
        ll += __shfl_xor_sync(0xffffffffu, ll, 8);
        lh += __shfl_xor_sync(0xffffffffu, lh, 2);
        lh += __shfl_xor_sync(0xffffffffu, lh, 4);
        lh += __shfl_xor_sync(0xffffffffu, lh, 8);

        l_lo = l_lo * alpha_lo + ll;
        l_hi = l_hi * alpha_hi + lh;
        m_lo = m_lo_new;
        m_hi = m_hi_new;

#pragma unroll
        for (int db = 0; db < 8; ++db) {
            O[db][0] *= alpha_lo; O[db][1] *= alpha_lo; O[db][4] *= alpha_lo; O[db][5] *= alpha_lo;
            O[db][2] *= alpha_hi; O[db][3] *= alpha_hi; O[db][6] *= alpha_hi; O[db][7] *= alpha_hi;
        }

        sP[warp * 8 + w_r_lo][c[0]] = __float2half_rn(plo[0]);
        sP[warp * 8 + w_r_lo][c[1]] = __float2half_rn(plo[1]);
        sP[warp * 8 + w_r_lo][c[2]] = __float2half_rn(plo[2]);
        sP[warp * 8 + w_r_lo][c[3]] = __float2half_rn(plo[3]);
        sP[warp * 8 + w_r_hi][c[0]] = __float2half_rn(phi[0]);
        sP[warp * 8 + w_r_hi][c[1]] = __float2half_rn(phi[1]);
        sP[warp * 8 + w_r_hi][c[2]] = __float2half_rn(phi[2]);
        sP[warp * 8 + w_r_hi][c[3]] = __float2half_rn(phi[3]);
        __syncthreads();

        for (int e = threadIdx.x; e < 32 * 32; e += 128) {
            const int k = e >> 5;
            const int d8 = (e & 31) * 8;
            const int gk = t0 + k;
            if (gk < max_key) {
                const uint4 v = *reinterpret_cast<const uint4*>(VC + ((size_t)gk * HK + hk) * D + d8);
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                __half2 out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out[j] = bf2_to_h2_clamped(words[j]);
                }
                *reinterpret_cast<uint4*>(&sKV[k][d8]) = *reinterpret_cast<const uint4*>(out);
            } else {
                *reinterpret_cast<uint4*>(&sKV[k][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const __half* p_row = &sP[warp * 8 + r_in_w][0];
        const int d_in_32 = qp * 8 + r_in_w;
#pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(p_row + k4);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int dcol = db * 32 + d_in_32;
                const __half2 b0 = __halves2half2(sKV[k4 + 0][dcol], sKV[k4 + 1][dcol]);
                const __half2 b1 = __halves2half2(sKV[k4 + 2][dcol], sKV[k4 + 3][dcol]);
                mma884(O[db], a.x, a.y, *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
            }
        }
        __syncthreads();
    }

    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    const int d0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const int ds[4] = { d0, d0 + 1, d0 + 4, d0 + 5 };
#pragma unroll
    for (int db = 0; db < 8; ++db) {
        if (gr_lo < n) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(AO + ((size_t)gr_lo * H + hq) * D + db * 32);
            dst[ds[0]] = f32_to_bf16(O[db][0] * inv_lo);
            dst[ds[1]] = f32_to_bf16(O[db][1] * inv_lo);
            dst[ds[2]] = f32_to_bf16(O[db][4] * inv_lo);
            dst[ds[3]] = f32_to_bf16(O[db][5] * inv_lo);
        }
        if (gr_hi < n) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(AO + ((size_t)gr_hi * H + hq) * D + db * 32);
            dst[ds[0]] = f32_to_bf16(O[db][2] * inv_hi);
            dst[ds[1]] = f32_to_bf16(O[db][3] * inv_hi);
            dst[ds[2]] = f32_to_bf16(O[db][6] * inv_hi);
            dst[ds[3]] = f32_to_bf16(O[db][7] * inv_hi);
        }
    }
#else
    (void)Q; (void)KC; (void)VC; (void)POS0; (void)AO; (void)n; (void)H; (void)HK; (void)scale;
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_sm70_qsa_prefill_sparse_hmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    const int* __restrict__ POS0,
    const int* __restrict__ IDS,
    const int* __restrict__ NKR,
    const int* __restrict__ SPR,
    __nv_bfloat16* __restrict__ AO,
    int n, int H, int HK, int IDW, float scale)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int D = 256;
    constexpr int STRIDE = 264;
    // 46,560 B = 45.47 KiB static SMEM -> 2 CTAs/SM (16 warps/SM) in 96 KiB Volta SMEM!
    __shared__ __half sQ[8][STRIDE];
    __shared__ __half sK[32][STRIDE];
    __shared__ __half sV_T[256][32];
    __shared__ float sS[8][8][32];
    __shared__ __half sP[8][32];
    __shared__ int sKeys[2][32];
    __shared__ float sM[8], sL[8], sAlpha[8];

    // Bank-conflict-free 8B-aligned XOR swizzle for sV_T[d][k]:
    // Across each 16-lane half-warp, dcol takes 8 even + 8 odd rows whose bits {1,3,4} span 0..7 uniquely!
    auto vt_xor = [](int d) -> int { return (((d >> 1) & 1) | (((d >> 3) & 3) << 1)) << 2; };

    const int r = blockIdx.x;
    const int hk = blockIdx.y;
    const int G = H / HK;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r_in_w = (lane & 3) + ((lane & 16) ? 4 : 0);

    const bool sparse = (__ldg(SPR + r) != 0);
    const int nk = sparse ? __ldg(NKR + r) : (__ldg(POS0) + r + 1);

    for (int e = threadIdx.x; e < 8 * 32; e += 256) {
        const int g = e >> 5;
        const int d8 = (e & 31) * 8;
        if (g < G) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(Q + ((size_t)r * H + hk * G + g) * D + d8));
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            __half2 out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[j] = bf2_to_h2_clamped(words[j]);
            }
            *reinterpret_cast<uint4*>(&sQ[g][d8]) = *reinterpret_cast<const uint4*>(out);
        } else {
            *reinterpret_cast<uint4*>(&sQ[g][d8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (threadIdx.x < 8) { sM[threadIdx.x] = -INFINITY; sL[threadIdx.x] = 0.0f; }
    if (threadIdx.x < 32) {
        const int ki = threadIdx.x;
        sKeys[0][threadIdx.x] = (ki < nk) ? (sparse ? __ldg(IDS + (size_t)r * IDW + ki) : ki) : -1;
    }
    __syncthreads();

    float O[8] = {0,0,0,0,0,0,0,0};
    const int d_base = warp * 32;
    const int w_r_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int w_r_hi = w_r_lo | 2;
    const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const int cs[4] = { col0, col0 + 1, col0 + 4, col0 + 5 };
    const int dcol = d_base + qp * 8 + r_in_w;
    const int v_xor = vt_xor(dcol);

    for (int t0 = 0, step = 0; t0 < nk; t0 += 32, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        // Simultaneous K + V global load (__ldg + 4x bf2_to_h2_clamped, 2x HBM2 MLP; sKeys double-buffered!)
        for (int e = threadIdx.x; e < 32 * 32; e += 256) {
            const int k = e >> 5;
            const int d8 = (e & 31) * 8;
            const int key = sKeys[cur][k];
            if (key >= 0) {
                const size_t kv_off = ((size_t)key * HK + hk) * D + d8;
                const uint4 vk = __ldg(reinterpret_cast<const uint4*>(KC + kv_off));
                const uint4 vv = __ldg(reinterpret_cast<const uint4*>(VC + kv_off));
                const uint32_t wk[4] = {vk.x, vk.y, vk.z, vk.w};
                const uint32_t wv[4] = {vv.x, vv.y, vv.z, vv.w};
                __half2 ok[4];
                __half2 ov[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ok[j] = bf2_to_h2_clamped(wk[j]);
                    ov[j] = bf2_to_h2_clamped(wv[j]);
                }
                *reinterpret_cast<uint4*>(&sK[k][d8]) = *reinterpret_cast<const uint4*>(ok);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d0 = d8 + j * 2;
                    sV_T[d0 + 0][k ^ vt_xor(d0 + 0)] = __low2half(ov[j]);
                    sV_T[d0 + 1][k ^ vt_xor(d0 + 1)] = __high2half(ov[j]);
                }
            } else {
                *reinterpret_cast<uint4*>(&sK[k][d8]) = make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int dj = d8 + j;
                    sV_T[dj][k ^ vt_xor(dj)] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        float S[8] = {0,0,0,0,0,0,0,0};
        const __half* q_row = &sQ[r_in_w][d_base];
        const __half* k_row = &sK[qp * 8 + r_in_w][d_base];
#pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(q_row + k4);
            const uint2 b = *reinterpret_cast<const uint2*>(k_row + k4);
            mma884(S, a.x, a.y, b.x, b.y);
        }
        sS[warp][w_r_lo][cs[0]] = S[0]; sS[warp][w_r_lo][cs[1]] = S[1];
        sS[warp][w_r_lo][cs[2]] = S[4]; sS[warp][w_r_lo][cs[3]] = S[5];
        sS[warp][w_r_hi][cs[0]] = S[2]; sS[warp][w_r_hi][cs[1]] = S[3];
        sS[warp][w_r_hi][cs[2]] = S[6]; sS[warp][w_r_hi][cs[3]] = S[7];
        __syncthreads();

        // All 8 query heads in parallel (1 warp per head)
        const int gh = warp;
        const bool valid = (sKeys[cur][lane] >= 0) && (gh < G);
        const float val = valid
            ? ((sS[0][gh][lane] + sS[1][gh][lane] + sS[2][gh][lane] + sS[3][gh][lane]) +
               (sS[4][gh][lane] + sS[5][gh][lane] + sS[6][gh][lane] + sS[7][gh][lane])) * scale
            : -INFINITY;
        float mx = val;
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        const float m_old = sM[gh];
        const float m_new = fmaxf(m_old, mx);
        const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
        const float pv = (val == -INFINITY) ? 0.0f : __expf(val - m_new);
        float ls = pv;
        ls += __shfl_xor_sync(0xffffffffu, ls, 16);
        ls += __shfl_xor_sync(0xffffffffu, ls, 8);
        ls += __shfl_xor_sync(0xffffffffu, ls, 4);
        ls += __shfl_xor_sync(0xffffffffu, ls, 2);
        ls += __shfl_xor_sync(0xffffffffu, ls, 1);
        sP[gh][lane] = __float2half_rn(pv);
        if (lane == 0) {
            sAlpha[gh] = alpha;
            sM[gh] = m_new;
            sL[gh] = sL[gh] * alpha + ls;
        }
        __syncthreads();

        // Prefetch next tile's sKeys into disjoint sKeys[nxt] while P * V^T runs (0 race, 0 extra barrier!)
        int next_key = -1;
        if (t0 + 32 < nk && threadIdx.x < 32) {
            const int ki = t0 + 32 + threadIdx.x;
            next_key = (ki < nk) ? (sparse ? __ldg(IDS + (size_t)r * IDW + ki) : ki) : -1;
        }

        const float a_lo = sAlpha[w_r_lo];
        const float a_hi = sAlpha[w_r_hi];
        O[0] *= a_lo; O[1] *= a_lo; O[4] *= a_lo; O[5] *= a_lo;
        O[2] *= a_hi; O[3] *= a_hi; O[6] *= a_hi; O[7] *= a_hi;

        // Vectorized uint2 LDS.64 (0 bank conflicts!) for P * V^T
        const __half* p_row = &sP[r_in_w][0];
#pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(p_row + k4);
            const uint2 b = *reinterpret_cast<const uint2*>(&sV_T[dcol][k4 ^ v_xor]);
            mma884(O, a.x, a.y, b.x, b.y);
        }
        if (t0 + 32 < nk) {
            if (threadIdx.x < 32) sKeys[nxt][threadIdx.x] = next_key;
            __syncthreads();
        }
    }

    const float inv_lo = (sL[w_r_lo] > 0.0f) ? (1.0f / sL[w_r_lo]) : 0.0f;
    const float inv_hi = (sL[w_r_hi] > 0.0f) ? (1.0f / sL[w_r_hi]) : 0.0f;
    if (w_r_lo < G) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(AO + ((size_t)r * H + hk * G + w_r_lo) * D + d_base);
        dst[cs[0]] = f32_to_bf16(O[0] * inv_lo);
        dst[cs[1]] = f32_to_bf16(O[1] * inv_lo);
        dst[cs[2]] = f32_to_bf16(O[4] * inv_lo);
        dst[cs[3]] = f32_to_bf16(O[5] * inv_lo);
    }
    if (w_r_hi < G) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(AO + ((size_t)r * H + hk * G + w_r_hi) * D + d_base);
        dst[cs[0]] = f32_to_bf16(O[2] * inv_hi);
        dst[cs[1]] = f32_to_bf16(O[3] * inv_hi);
        dst[cs[2]] = f32_to_bf16(O[6] * inv_hi);
        dst[cs[3]] = f32_to_bf16(O[7] * inv_hi);
    }
#else
    (void)Q; (void)KC; (void)VC; (void)POS0; (void)IDS; (void)NKR; (void)SPR; (void)AO; (void)n; (void)H; (void)HK; (void)IDW; (void)scale;
#endif
}

// 2A-fast: 4-warp 4-N-tile/CTA QPN2-MoE Decode (M >= 3, SPLITK=1, 100% occupancy, 4x fewer empty CTAs!)
extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qpn2_moe_w13_4w(
    const unsigned char* __restrict__ up_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    __half* __restrict__ out,
    int N, int K, int slots, int skip)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + warp;
    if (tile >= nt) return;

    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const bool rvalid = r8 < cnt;
    const int pr = rvalid ? __ldg(members + first + r8) : 0;
    const __half* xrow = X + (size_t)(pr / slots) * (size_t)K;

    const int G = K >> 4;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 8u;
    const size_t codes_bytes = (size_t)N * (size_t)K;
    const unsigned char* ep = up_buf + (size_t)e * exp_bytes;
    const size_t tile_elems = (size_t)G * 32u;
    const size_t off = (size_t)tile * 2u * tile_elems + lane;
    const uint2* cg = reinterpret_cast<const uint2*>(ep) + off;
    const uint2* cu = cg + tile_elems;
    const uint8_t* sg = ep + codes_bytes + off;
    const uint8_t* su = sg + tile_elems;

    float cg_acc[8] = {0,0,0,0,0,0,0,0};
    float cu_acc[8] = {0,0,0,0,0,0,0,0};
#pragma unroll 2
    for (int g = 0; g < G; ++g) {
        uint4 a01 = make_uint4(0,0,0,0), a23 = make_uint4(0,0,0,0);
        if (rvalid) {
            a01 = __ldg(reinterpret_cast<const uint4*>(xrow + g * 16));
            a23 = __ldg(reinterpret_cast<const uint4*>(xrow + g * 16 + 8));
        }
        {
            const uint2 q = __ldcs(cg + (size_t)g * 32u);
            const __half2 sc = e4m3_to_h2_2p7(__ldg(sg + (size_t)g * 32u));
            __half2 bf[8];
            dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
            dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
            const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
            mma884(cg_acc, a01.x, a01.y, B[0], B[1]);
            mma884(cg_acc, a01.z, a01.w, B[2], B[3]);
            mma884(cg_acc, a23.x, a23.y, B[4], B[5]);
            mma884(cg_acc, a23.z, a23.w, B[6], B[7]);
        }
        {
            const uint2 q = __ldcs(cu + (size_t)g * 32u);
            const __half2 sc = e4m3_to_h2_2p7(__ldg(su + (size_t)g * 32u));
            __half2 bf[8];
            dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
            dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
            const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
            mma884(cu_acc, a01.x, a01.y, B[0], B[1]);
            mma884(cu_acc, a01.z, a01.w, B[2], B[3]);
            mma884(cu_acc, a23.x, a23.y, B[4], B[5]);
            mma884(cu_acc, a23.z, a23.w, B[6], B[7]);
        }
    }
    const float gs7_g = gscales[e * 2 + 0] * 128.0f;
    const float gs7_u = gscales[e * 2 + 1] * 128.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        if (rr < cnt) {
            const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            const int oslot = __ldg(members + first + rr);
            const float gv = cg_acc[i] * gs7_g;
            out[(size_t)oslot * N + col] = f32_to_f16_clamped((gv / (1.0f + __expf(-gv))) * (cu_acc[i] * gs7_u));
        }
    }
#else
    (void)up_buf; (void)gscales; (void)X; (void)items; (void)counts; (void)members; (void)out; (void)N; (void)K; (void)slots; (void)skip;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qpn2_moe_w2_4w(
    const unsigned char* __restrict__ dn_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    float* __restrict__ out,
    int N, int K, int skip)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + warp;
    if (tile >= nt) return;

    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const bool rvalid = r8 < cnt;
    const int pr = rvalid ? __ldg(members + first + r8) : 0;
    const __half* xrow = X + (size_t)pr * (size_t)K;

    const int G = K >> 4;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 16u;
    const size_t codes_bytes = (size_t)N * (size_t)K / 2u;
    const unsigned char* ep = dn_buf + (size_t)e * exp_bytes;
    const size_t off = (size_t)tile * (size_t)G * 32u + lane;
    const uint2* cd = reinterpret_cast<const uint2*>(ep) + off;
    const uint8_t* sd = ep + codes_bytes + off;

    float acc[8] = {0,0,0,0,0,0,0,0};
#pragma unroll 4
    for (int g = 0; g < G; ++g) {
        uint4 a01 = make_uint4(0,0,0,0), a23 = make_uint4(0,0,0,0);
        if (rvalid) {
            a01 = __ldg(reinterpret_cast<const uint4*>(xrow + g * 16));
            a23 = __ldg(reinterpret_cast<const uint4*>(xrow + g * 16 + 8));
        }
        const uint2 q = __ldcs(cd + (size_t)g * 32u);
        const __half2 sc = e4m3_to_h2_2p7(__ldg(sd + (size_t)g * 32u));
        __half2 bf[8];
        dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
        dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
        const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
        mma884(acc, a01.x, a01.y, B[0], B[1]);
        mma884(acc, a01.z, a01.w, B[2], B[3]);
        mma884(acc, a23.x, a23.y, B[4], B[5]);
        mma884(acc, a23.z, a23.w, B[6], B[7]);
    }
    const float gs7 = gscales[e] * 128.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        if (rr < cnt) {
            const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            const int oslot = __ldg(members + first + rr);
            out[(size_t)oslot * N + col] = acc[i] * gs7;
        }
    }
#else
    (void)dn_buf; (void)gscales; (void)X; (void)items; (void)counts; (void)members; (void)out; (void)N; (void)K; (void)skip;
#endif
}

// ============================================================================
// 5. VECTORIZED 4-CTA-PER-ROW HC WRITEBACK + RMS NORM (D=2048, S=4)
//    Grid: (M, 4), Block: 256 -> 1 CTA per (row, stream), 128-bit float4/uint4 loads & stores!
//    4x more CTAs at M=8 decode (32 vs 8) + 4x wider memory transactions -> ~4x faster!
// ============================================================================
template <int MODE>
__device__ __forceinline__ void hc_wb_norm_vec(
    const __nv_bfloat16* __restrict__ H,
    __nv_bfloat16* __restrict__ HOUT,
    float* __restrict__ PSS,
    const float* __restrict__ BR,
    const __nv_bfloat16* __restrict__ INJ,
    const float* __restrict__ Y,
    const float* __restrict__ WTS,
    const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ NORM,
    __half* __restrict__ NORM_F16,
    long long RS, float eps, int TOPK, int SLOTS, int WORLD)
{
    constexpr int D = 2048;
    constexpr int S = 4;
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x; // 0..255, owns 8 contiguous elements [tid*8 .. tid*8+7]!
    const int d0 = tid * 8;
    const int c_blk = d0 >> 8; // 0..7 (chunk of 256 elems, 32 threads = 1 warp!)

    float br[8] = {0,0,0,0,0,0,0,0};
    if constexpr (MODE == 4) {
        const float4* bp = reinterpret_cast<const float4*>(BR + (size_t)r * D + d0);
        float4 a0 = bp[0], a1 = bp[1];
        for (int k = 1; k < WORLD; ++k) {
            const float4* bk = reinterpret_cast<const float4*>(BR + (size_t)k * (size_t)RS + (size_t)r * D + d0);
            const float4 t0 = bk[0], t1 = bk[1];
            a0.x = __fadd_rn(a0.x, t0.x); a0.y = __fadd_rn(a0.y, t0.y);
            a0.z = __fadd_rn(a0.z, t0.z); a0.w = __fadd_rn(a0.w, t0.w);
            a1.x = __fadd_rn(a1.x, t1.x); a1.y = __fadd_rn(a1.y, t1.y);
            a1.z = __fadd_rn(a1.z, t1.z); a1.w = __fadd_rn(a1.w, t1.w);
        }
        br[0] = bf_round(a0.x); br[1] = bf_round(a0.y); br[2] = bf_round(a0.z); br[3] = bf_round(a0.w);
        br[4] = bf_round(a1.x); br[5] = bf_round(a1.y); br[6] = bf_round(a1.z); br[7] = bf_round(a1.w);
    } else if constexpr (MODE == 2) {
        float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = (long long)r * SLOTS + k;
            const float w = WTS[at];
            const float4* yp = reinterpret_cast<const float4*>(Y + (size_t)at * D + d0);
            const float4 y0 = yp[0], y1 = yp[1];
            a0.x = __fmaf_rn(y0.x, w, a0.x); a0.y = __fmaf_rn(y0.y, w, a0.y);
            a0.z = __fmaf_rn(y0.z, w, a0.z); a0.w = __fmaf_rn(y0.w, w, a0.w);
            a1.x = __fmaf_rn(y1.x, w, a1.x); a1.y = __fmaf_rn(y1.y, w, a1.y);
            a1.z = __fmaf_rn(y1.z, w, a1.z); a1.w = __fmaf_rn(y1.w, w, a1.w);
        }
        br[0] = bf_round(a0.x); br[1] = bf_round(a0.y); br[2] = bf_round(a0.z); br[3] = bf_round(a0.w);
        br[4] = bf_round(a1.x); br[5] = bf_round(a1.y); br[6] = bf_round(a1.z); br[7] = bf_round(a1.w);
    }

    const size_t h_off = ((size_t)r * S + s) * D + d0;
    const uint4 hraw = *reinterpret_cast<const uint4*>(H + h_off);
    const uint32_t hw[4] = {hraw.x, hraw.y, hraw.z, hraw.w};
    float hv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        hv[j * 2 + 0] = __uint_as_float((hw[j] & 0xFFFFu) << 16);
        hv[j * 2 + 1] = __uint_as_float(hw[j] & 0xFFFF0000u);
    }

    if constexpr (MODE != 0) {
        const float inj_v = __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(INJ)[r * S + s] << 16);
        uint32_t hout_w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = bf_round(__fmaf_rn(br[j * 2 + 0], inj_v, hv[j * 2 + 0]));
            const float v1 = bf_round(__fmaf_rn(br[j * 2 + 1], inj_v, hv[j * 2 + 1]));
            hv[j * 2 + 0] = v0;
            hv[j * 2 + 1] = v1;
            hout_w[j] = (uint32_t)f32_to_bf16(v0) | ((uint32_t)f32_to_bf16(v1) << 16);
        }
        *reinterpret_cast<uint4*>(HOUT + h_off) = make_uint4(hout_w[0], hout_w[1], hout_w[2], hout_w[3]);
    }

    // Sum of squares across 8 elements -> warp sum (each warp IS one 256-elem chunk c_blk = 0..7!)
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss = __fmaf_rn(hv[j], hv[j], ss);
    for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));

    __shared__ float w_ss[8];
    __shared__ float s_rinv;
    if ((tid & 31) == 0) {
        w_ss[c_blk] = ss;
        PSS[((size_t)r * 8u + (size_t)c_blk) * S + s] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float all = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) all = __fadd_rn(all, w_ss[c]);
        s_rinv = rsqrtf(__fadd_rn(all * (1.0f / (float)D), eps));
    }
    __syncthreads();

    const float rinv = s_rinv;
    const float4* sp = reinterpret_cast<const float4*>(SCALE + (size_t)s * D + d0);
    const float4 sc0 = sp[0], sc1 = sp[1];
    const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
    uint32_t nw[4];
    uint32_t hw16[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint16_t b0 = f32_to_bf16(__fmul_rn(__fmul_rn(hv[j * 2 + 0], rinv), sc[j * 2 + 0]));
        const uint16_t b1 = f32_to_bf16(__fmul_rn(__fmul_rn(hv[j * 2 + 1], rinv), sc[j * 2 + 1]));
        nw[j] = (uint32_t)b0 | ((uint32_t)b1 << 16);
        if (NORM_F16 != nullptr) {
            const __half2 h2 = bf2_to_h2_clamped(nw[j]);
            hw16[j] = *reinterpret_cast<const uint32_t*>(&h2);
        }
    }
    *reinterpret_cast<uint4*>(NORM + h_off) = make_uint4(nw[0], nw[1], nw[2], nw[3]);
    if (NORM_F16 != nullptr) {
        *reinterpret_cast<uint4*>(NORM_F16 + h_off) = make_uint4(hw16[0], hw16[1], hw16[2], hw16[3]);
    }
}

// Prefill 1-CTA-per-row HC writeback+norm (reads Y/BR ONCE per row instead of 4x -> 4x less HBM2 traffic for M >= 64!)
template <int MODE>
__device__ __forceinline__ void hc_wb_norm_pf_vec(
    const __nv_bfloat16* __restrict__ H,
    __nv_bfloat16* __restrict__ HOUT,
    float* __restrict__ PSS,
    const float* __restrict__ BR,
    const __nv_bfloat16* __restrict__ INJ,
    const float* __restrict__ Y,
    const float* __restrict__ WTS,
    const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ NORM,
    long long RS, float eps, int TOPK, int SLOTS, int WORLD)
{
    constexpr int D = 2048;
    constexpr int S = 4;
    const int r = blockIdx.x;
    const int tid = threadIdx.x; // 0..255, owns 8 contiguous elements [tid*8 .. tid*8+7]
    const int d0 = tid * 8;
    const int c_blk = d0 >> 8;   // 0..7

    float br[8] = {0,0,0,0,0,0,0,0};
    if constexpr (MODE == 4) {
        const float4* bp = reinterpret_cast<const float4*>(BR + (size_t)r * D + d0);
        float4 a0 = bp[0], a1 = bp[1];
        for (int k = 1; k < WORLD; ++k) {
            const float4* bk = reinterpret_cast<const float4*>(BR + (size_t)k * (size_t)RS + (size_t)r * D + d0);
            const float4 t0 = bk[0], t1 = bk[1];
            a0.x = __fadd_rn(a0.x, t0.x); a0.y = __fadd_rn(a0.y, t0.y);
            a0.z = __fadd_rn(a0.z, t0.z); a0.w = __fadd_rn(a0.w, t0.w);
            a1.x = __fadd_rn(a1.x, t1.x); a1.y = __fadd_rn(a1.y, t1.y);
            a1.z = __fadd_rn(a1.z, t1.z); a1.w = __fadd_rn(a1.w, t1.w);
        }
        br[0] = bf_round(a0.x); br[1] = bf_round(a0.y); br[2] = bf_round(a0.z); br[3] = bf_round(a0.w);
        br[4] = bf_round(a1.x); br[5] = bf_round(a1.y); br[6] = bf_round(a1.z); br[7] = bf_round(a1.w);
    } else if constexpr (MODE == 2) {
        float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = (long long)r * SLOTS + k;
            const float w = WTS[at];
            const float4* yp = reinterpret_cast<const float4*>(Y + (size_t)at * D + d0);
            const float4 y0 = yp[0], y1 = yp[1];
            a0.x = __fmaf_rn(y0.x, w, a0.x); a0.y = __fmaf_rn(y0.y, w, a0.y);
            a0.z = __fmaf_rn(y0.z, w, a0.z); a0.w = __fmaf_rn(y0.w, w, a0.w);
            a1.x = __fmaf_rn(y1.x, w, a1.x); a1.y = __fmaf_rn(y1.y, w, a1.y);
            a1.z = __fmaf_rn(y1.z, w, a1.z); a1.w = __fmaf_rn(y1.w, w, a1.w);
        }
        br[0] = bf_round(a0.x); br[1] = bf_round(a0.y); br[2] = bf_round(a0.z); br[3] = bf_round(a0.w);
        br[4] = bf_round(a1.x); br[5] = bf_round(a1.y); br[6] = bf_round(a1.z); br[7] = bf_round(a1.w);
    }

    __shared__ float w_ss[S][8];
    __shared__ float s_rinv[S];
    float hv_all[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const size_t h_off = ((size_t)r * S + s) * D + d0;
        const uint4 hraw = *reinterpret_cast<const uint4*>(H + h_off);
        const uint32_t hw[4] = {hraw.x, hraw.y, hraw.z, hraw.w};
        float hv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hv[j * 2 + 0] = __uint_as_float((hw[j] & 0xFFFFu) << 16);
            hv[j * 2 + 1] = __uint_as_float(hw[j] & 0xFFFF0000u);
        }
        if constexpr (MODE != 0) {
            const float inj_v = __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(INJ)[r * S + s] << 16);
            uint32_t hout_w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = bf_round(__fmaf_rn(br[j * 2 + 0], inj_v, hv[j * 2 + 0]));
                const float v1 = bf_round(__fmaf_rn(br[j * 2 + 1], inj_v, hv[j * 2 + 1]));
                hv[j * 2 + 0] = v0;
                hv[j * 2 + 1] = v1;
                hout_w[j] = (uint32_t)f32_to_bf16(v0) | ((uint32_t)f32_to_bf16(v1) << 16);
            }
            *reinterpret_cast<uint4*>(HOUT + h_off) = make_uint4(hout_w[0], hout_w[1], hout_w[2], hout_w[3]);
        }
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            hv_all[s][j] = hv[j];
            ss = __fmaf_rn(hv[j], hv[j], ss);
        }
        for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));
        if ((tid & 31) == 0) {
            w_ss[s][c_blk] = ss;
            PSS[((size_t)r * 8u + (size_t)c_blk) * S + s] = ss;
        }
    }
    __syncthreads();
    if (tid < S) {
        float all = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) all = __fadd_rn(all, w_ss[tid][c]);
        s_rinv[tid] = rsqrtf(__fadd_rn(all * (1.0f / (float)D), eps));
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float rinv = s_rinv[s];
        const size_t h_off = ((size_t)r * S + s) * D + d0;
        const float4* sp = reinterpret_cast<const float4*>(SCALE + (size_t)s * D + d0);
        const float4 sc0 = sp[0], sc1 = sp[1];
        const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
        uint32_t nw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t b0 = f32_to_bf16(__fmul_rn(__fmul_rn(hv_all[s][j * 2 + 0], rinv), sc[j * 2 + 0]));
            const uint16_t b1 = f32_to_bf16(__fmul_rn(__fmul_rn(hv_all[s][j * 2 + 1], rinv), sc[j * 2 + 1]));
            nw[j] = (uint32_t)b0 | ((uint32_t)b1 << 16);
        }
        *reinterpret_cast<uint4*>(NORM + h_off) = make_uint4(nw[0], nw[1], nw[2], nw[3]);
    }
}

} // namespace tf_sm70

extern "C" __global__ void __launch_bounds__(256) tf_sm70_hc_wb_norm_0(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
    const float* BR, const __nv_bfloat16* INJ, const float* Y, const float* WTS,
    const float* SCALE, __nv_bfloat16* NORM, __half* NORM_F16, long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    tf_sm70::hc_wb_norm_vec<0>(H, HOUT, PSS, BR, INJ, Y, WTS, SCALE, NORM, NORM_F16, RS, eps, TOPK, SLOTS, WORLD);
}
extern "C" __global__ void __launch_bounds__(256) tf_sm70_hc_wb_norm_moe(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
    const float* BR, const __nv_bfloat16* INJ, const float* Y, const float* WTS,
    const float* SCALE, __nv_bfloat16* NORM, __half* NORM_F16, long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    tf_sm70::hc_wb_norm_vec<2>(H, HOUT, PSS, BR, INJ, Y, WTS, SCALE, NORM, NORM_F16, RS, eps, TOPK, SLOTS, WORLD);
}
extern "C" __global__ void __launch_bounds__(256) tf_sm70_hc_wb_norm_slices(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
    const float* BR, const __nv_bfloat16* INJ, const float* Y, const float* WTS,
    const float* SCALE, __nv_bfloat16* NORM, __half* NORM_F16, long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    tf_sm70::hc_wb_norm_vec<4>(H, HOUT, PSS, BR, INJ, Y, WTS, SCALE, NORM, NORM_F16, RS, eps, TOPK, SLOTS, WORLD);
}
extern "C" __global__ void __launch_bounds__(256) tf_sm70_hc_wb_norm_moe_pf(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
    const float* BR, const __nv_bfloat16* INJ, const float* Y, const float* WTS,
    const float* SCALE, __nv_bfloat16* NORM, __half* NORM_F16, long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    (void)NORM_F16;
    tf_sm70::hc_wb_norm_pf_vec<2>(H, HOUT, PSS, BR, INJ, Y, WTS, SCALE, NORM, RS, eps, TOPK, SLOTS, WORLD);
}
extern "C" __global__ void __launch_bounds__(256) tf_sm70_hc_wb_norm_slices_pf(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
    const float* BR, const __nv_bfloat16* INJ, const float* Y, const float* WTS,
    const float* SCALE, __nv_bfloat16* NORM, __half* NORM_F16, long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    (void)NORM_F16;
    tf_sm70::hc_wb_norm_pf_vec<4>(H, HOUT, PSS, BR, INJ, Y, WTS, SCALE, NORM, RS, eps, TOPK, SLOTS, WORLD);
}

// Vectorized 16-CTA/row HC Dense Mix (D=2048, S=4) with optional dual FP16 emission!
extern "C" __global__ void __launch_bounds__(32) tf_sm70_hc_dense_mix8(
    const __nv_bfloat16* __restrict__ UP,
    const __nv_bfloat16* __restrict__ NORMED,
    __nv_bfloat16* __restrict__ MIXED,
    __half* __restrict__ MIXED_F16,
    float* __restrict__ XSM)
{
    constexpr int D = 2048;
    constexpr int S = 4;
    const int r = blockIdx.x;
    const int tid = threadIdx.x; // 0..31
    const int d0 = blockIdx.y * 128 + tid * 4;

    float tot[4] = {0,0,0,0};
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const size_t at = ((size_t)r * S + s) * D + d0;
        const uint2 u = *reinterpret_cast<const uint2*>(UP + at);
        const uint2 n = *reinterpret_cast<const uint2*>(NORMED + at);
        const uint32_t uw[2] = {u.x, u.y};
        const uint32_t nw[2] = {n.x, n.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float u0 = __uint_as_float((uw[j] & 0xFFFFu) << 16);
            const float u1 = __uint_as_float(uw[j] & 0xFFFF0000u);
            const float n0 = __uint_as_float((nw[j] & 0xFFFFu) << 16);
            const float n1 = __uint_as_float(nw[j] & 0xFFFF0000u);
            const float s0 = tf_sm70::bf_round(__fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-u0))));
            const float s1 = tf_sm70::bf_round(__fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-u1))));
            tot[j * 2 + 0] = __fadd_rn(tot[j * 2 + 0], tf_sm70::bf_round(__fmul_rn(s0, n0)));
            tot[j * 2 + 1] = __fadd_rn(tot[j * 2 + 1], tf_sm70::bf_round(__fmul_rn(s1, n1)));
        }
    }
    uint32_t out_w[2];
    uint32_t out_h[2];
    float gsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m0 = tf_sm70::bf_round(tot[j * 2 + 0] * 0.25f);
        const float m1 = tf_sm70::bf_round(tot[j * 2 + 1] * 0.25f);
        gsum = __fadd_rn(gsum, __fadd_rn(m0, m1));
        out_w[j] = (uint32_t)tf_sm70::f32_to_bf16(m0) | ((uint32_t)tf_sm70::f32_to_bf16(m1) << 16);
        if (MIXED_F16 != nullptr) {
            const __half2 h2 = tf_sm70::bf2_to_h2_clamped(out_w[j]);
            out_h[j] = *reinterpret_cast<const uint32_t*>(&h2);
        }
    }
    *reinterpret_cast<uint2*>(MIXED + (size_t)r * D + d0) = make_uint2(out_w[0], out_w[1]);
    if (MIXED_F16 != nullptr) {
        *reinterpret_cast<uint2*>(MIXED_F16 + (size_t)r * D + d0) = make_uint2(out_h[0], out_h[1]);
    }
    // 8 consecutive threads = 32 elements = 1 XSM group!
    gsum = __fadd_rn(gsum, __shfl_xor_sync(0xffffffffu, gsum, 1));
    gsum = __fadd_rn(gsum, __shfl_xor_sync(0xffffffffu, gsum, 2));
    gsum = __fadd_rn(gsum, __shfl_xor_sync(0xffffffffu, gsum, 4));
    if ((tid & 7) == 0) {
        const int group = blockIdx.y * 4 + (tid >> 3);
        XSM[(size_t)r * 64u + group] = gsum;
    }
}

// ============================================================================
// 6. WAVE 6 FUSED SM_70 DECODE/VERIFY KERNELS:
//    - tf_sm70_hc_reduce_act_f16 (SK=1, dual BF16+FP16 ACT + INJ + XS)
//    - tf_sm70_shared_swiglu_f16 (dual BF16+FP16 shared expert act)
//    - tf_sm70_qsa_decode_splitkv_hmma + tf_sm70_qsa_merge_gate_f16 (Split-KV HMMA + fused gate+F16)
//    - tf_sm70_gdn_rows_late_v4 + tf_sm70_gdn_rows_v4 + tf_sm70_gdn_norm_f16 (float4 __ldg/__stcs)
//    - tf_sm70_align_small (1-CTA 256-thread shared-memory MoE align for pairs <= 256)
// ============================================================================
extern "C" __global__ void __launch_bounds__(384) tf_sm70_hc_reduce_act_f16(
    const float* __restrict__ PART,
    __nv_bfloat16* __restrict__ ACT,
    __half* __restrict__ ACT_F16,
    float* __restrict__ XS,
    __nv_bfloat16* __restrict__ INJ,
    int M, int S, int LOW, int HAS_INJ, int NDN)
{
    const int r = blockIdx.x, i = threadIdx.x;
    if (r >= M) return;
    float a_val = 0.0f;
    if (i < LOW + (HAS_INJ ? S : 0)) {
        const float raw = PART[(size_t)r * NDN + i];
        const float v = tf_sm70::bf_round(__fdiv_rn(tf_sm70::bf_round(raw), (float)S));
        if (i < LOW) {
            const float sig = tf_sm70::bf_round(__fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-v))));
            a_val = tf_sm70::bf_round(__fmul_rn(v, sig));
            reinterpret_cast<uint16_t*>(ACT)[(size_t)r * LOW + i] = tf_sm70::f32_to_bf16(a_val);
            if (ACT_F16 != nullptr) ACT_F16[(size_t)r * LOW + i] = tf_sm70::f32_to_f16_clamped(a_val);
        } else {
            const float sig = tf_sm70::bf_round(__fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-v))));
            reinterpret_cast<uint16_t*>(INJ)[(size_t)r * S + (i - LOW)] = tf_sm70::f32_to_bf16(__fmul_rn(2.0f, sig));
        }
    }
    // Each warp of 32 threads IS one 32-elem XS group (LOW = 320 -> warps 0..9)!
    if (i < LOW) {
        float ws = a_val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ws = __fadd_rn(ws, __shfl_xor_sync(0xffffffffu, ws, off));
        if ((i & 31) == 0) XS[(size_t)r * (LOW >> 5) + (i >> 5)] = ws;
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_sm70_shared_swiglu_f16(
    const __nv_bfloat16* __restrict__ GATE,
    const __nv_bfloat16* __restrict__ UP,
    __nv_bfloat16* __restrict__ ACT,
    __half* __restrict__ ACT_F16,
    int total)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const float g = __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(GATE)[i] << 16);
    const float u = __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(UP)[i] << 16);
    const float s = g / (1.0f + __expf(-g));
    const float o = tf_sm70::bf_round(tf_sm70::bf_round(s) * u);
    reinterpret_cast<uint16_t*>(ACT)[i] = tf_sm70::f32_to_bf16(o);
    if (ACT_F16 != nullptr) ACT_F16[i] = tf_sm70::f32_to_f16_clamped(o);
}

// Split-KV HMMA.884 QSA Decode/Verify (G=8, D=256): grid=(M, HK, SK_KV), block=128 (4 warps)
extern "C" __global__ void __launch_bounds__(128) tf_sm70_qsa_decode_splitkv_hmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    const int* __restrict__ POS0,
    const int* __restrict__ IDS,
    const int* __restrict__ NKR,
    const int* __restrict__ SPR,
    float* __restrict__ PO,
    float* __restrict__ PM,
    float* __restrict__ PL,
    int n, int H, int HK, int IDW, int SK_KV, float scale)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int D = 256;
    const int r = blockIdx.x;
    const int hk = blockIdx.y;
    const int sk = blockIdx.z;
    if (r >= n || hk >= HK) return;
    const int G = H / HK; // <= 8
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r_in_w = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int sparse = (SPR[r] != 0) ? 1 : 0;
    const int nk = sparse ? NKR[r] : (POS0[0] + r + 1);
    const int total_tiles = (nk + 31) >> 5;
    const int tile_start = (total_tiles * sk) / SK_KV;
    const int tile_end = (total_tiles * (sk + 1)) / SK_KV;
    const int t_start = tile_start * 32;
    const int t_end = min(nk, tile_end * 32);

    const size_t part_base = ((size_t)r * SK_KV + sk) * H + hk * G;
    if (t_start >= t_end) {
        if (threadIdx.x < G) {
            PM[part_base + threadIdx.x] = -INFINITY;
            PL[part_base + threadIdx.x] = 0.0f;
        }
        return;
    }

    __shared__ __half sQ[8][D + 8];
    __shared__ __half sKV[32][D + 8];
    __shared__ float sS[4][8][32];
    __shared__ __half sP[8][32];
    __shared__ float sM[8];
    __shared__ float sL[8];
    __shared__ float sAlpha[8];
    __shared__ int sKeys[32];

    for (int e = threadIdx.x; e < 8 * 32; e += 128) {
        const int g = e >> 5;
        const int d8 = (e & 31) * 8;
        if (g < G) {
            const uint4 v = *reinterpret_cast<const uint4*>(Q + ((size_t)r * H + hk * G + g) * D + d8);
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            __half2 out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[j] = tf_sm70::bf2_to_h2_clamped(words[j]);
            }
            *reinterpret_cast<uint4*>(&sQ[g][d8]) = *reinterpret_cast<const uint4*>(out);
        } else {
            *reinterpret_cast<uint4*>(&sQ[g][d8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (threadIdx.x < 8) {
        sM[threadIdx.x] = -INFINITY;
        sL[threadIdx.x] = 0.0f;
        sAlpha[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float O[2][8] = {};
    const int d_base = warp * 64;
    const int w_r_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int w_r_hi = w_r_lo | 2;
    const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const int cs[4] = { col0, col0 + 1, col0 + 4, col0 + 5 };

    for (int t0 = t_start; t0 < t_end; t0 += 32) {
        if (threadIdx.x < 32) {
            const int ki = t0 + threadIdx.x;
            sKeys[threadIdx.x] = (ki < t_end) ? (sparse ? __ldg(IDS + (size_t)r * IDW + ki) : ki) : -1;
        }
        __syncthreads();

        for (int e = threadIdx.x; e < 32 * 32; e += 128) {
            const int k = e >> 5;
            const int d8 = (e & 31) * 8;
            const int key = sKeys[k];
            if (key >= 0) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(KC + ((size_t)key * HK + hk) * D + d8));
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                __half2 out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out[j] = tf_sm70::bf2_to_h2_clamped(words[j]);
                }
                *reinterpret_cast<uint4*>(&sKV[k][d8]) = *reinterpret_cast<const uint4*>(out);
            } else {
                *reinterpret_cast<uint4*>(&sKV[k][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float S[8] = {0,0,0,0,0,0,0,0};
        const __half* q_row = &sQ[r_in_w][d_base];
        const __half* k_row = &sKV[qp * 8 + r_in_w][d_base];
#pragma unroll
        for (int k4 = 0; k4 < 64; k4 += 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(q_row + k4);
            const uint2 b = *reinterpret_cast<const uint2*>(k_row + k4);
            tf_sm70::mma884(S, a.x, a.y, b.x, b.y);
        }
        sS[warp][w_r_lo][cs[0]] = S[0]; sS[warp][w_r_lo][cs[1]] = S[1];
        sS[warp][w_r_lo][cs[2]] = S[4]; sS[warp][w_r_lo][cs[3]] = S[5];
        sS[warp][w_r_hi][cs[0]] = S[2]; sS[warp][w_r_hi][cs[1]] = S[3];
        sS[warp][w_r_hi][cs[2]] = S[6]; sS[warp][w_r_hi][cs[3]] = S[7];
        __syncthreads();

        const int h0 = warp * 2;
        for (int dh = 0; dh < 2; ++dh) {
            const int gh = h0 + dh;
            const bool valid = (sKeys[lane] >= 0) && (gh < G);
            const float val = valid ? (sS[0][gh][lane] + sS[1][gh][lane] + sS[2][gh][lane] + sS[3][gh][lane]) * scale : -INFINITY;
            float mx = val;
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float m_old = sM[gh];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
            const float pv = (val == -INFINITY) ? 0.0f : __expf(val - m_new);
            float ls = pv;
            ls += __shfl_xor_sync(0xffffffffu, ls, 16);
            ls += __shfl_xor_sync(0xffffffffu, ls, 8);
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
            ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            sP[gh][lane] = __float2half_rn(pv);
            if (lane == 0) {
                sAlpha[gh] = alpha;
                sM[gh] = m_new;
                sL[gh] = sL[gh] * alpha + ls;
            }
        }
        __syncthreads();

        const float a_lo = sAlpha[w_r_lo];
        const float a_hi = sAlpha[w_r_hi];
#pragma unroll
        for (int db = 0; db < 2; ++db) {
            O[db][0] *= a_lo; O[db][1] *= a_lo; O[db][4] *= a_lo; O[db][5] *= a_lo;
            O[db][2] *= a_hi; O[db][3] *= a_hi; O[db][6] *= a_hi; O[db][7] *= a_hi;
        }

        for (int e = threadIdx.x; e < 32 * 32; e += 128) {
            const int k = e >> 5;
            const int d8 = (e & 31) * 8;
            const int key = sKeys[k];
            if (key >= 0) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(VC + ((size_t)key * HK + hk) * D + d8));
                const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                __half2 out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out[j] = tf_sm70::bf2_to_h2_clamped(words[j]);
                }
                *reinterpret_cast<uint4*>(&sKV[k][d8]) = *reinterpret_cast<const uint4*>(out);
            } else {
                *reinterpret_cast<uint4*>(&sKV[k][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const __half* p_row = &sP[r_in_w][0];
        const int d_in_32 = qp * 8 + r_in_w;
#pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(p_row + k4);
#pragma unroll
            for (int db = 0; db < 2; ++db) {
                const int dcol = d_base + db * 32 + d_in_32;
                const __half2 b0 = __halves2half2(sKV[k4 + 0][dcol], sKV[k4 + 1][dcol]);
                const __half2 b1 = __halves2half2(sKV[k4 + 2][dcol], sKV[k4 + 3][dcol]);
                tf_sm70::mma884(O[db], a.x, a.y, *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < G) {
        PM[part_base + threadIdx.x] = sM[threadIdx.x];
        PL[part_base + threadIdx.x] = sL[threadIdx.x];
    }
#pragma unroll
    for (int db = 0; db < 2; ++db) {
        if (w_r_lo < G) {
            float* dst = PO + (part_base + w_r_lo) * D + d_base + db * 32;
            dst[cs[0]] = O[db][0]; dst[cs[1]] = O[db][1]; dst[cs[2]] = O[db][4]; dst[cs[3]] = O[db][5];
        }
        if (w_r_hi < G) {
            float* dst = PO + (part_base + w_r_hi) * D + d_base + db * 32;
            dst[cs[0]] = O[db][2]; dst[cs[1]] = O[db][3]; dst[cs[2]] = O[db][6]; dst[cs[3]] = O[db][7];
        }
    }
#else
    (void)Q; (void)KC; (void)VC; (void)POS0; (void)IDS; (void)NKR; (void)SPR; (void)PO; (void)PM; (void)PL; (void)n; (void)H; (void)HK; (void)IDW; (void)SK_KV; (void)scale;
#endif
}

// Fused Split-KV QSA Merge + Attention Gate + Dual BF16/FP16 Output: grid=(M, H), block=256
extern "C" __global__ void __launch_bounds__(256) tf_sm70_qsa_merge_gate_f16(
    const float* __restrict__ PO,
    const float* __restrict__ PM,
    const float* __restrict__ PL,
    const __nv_bfloat16* __restrict__ PA,
    __nv_bfloat16* __restrict__ GATED,
    __half* __restrict__ GATED_F16,
    float* __restrict__ XS,
    int H, int PW, int SK_KV)
{
    constexpr int D = 256;
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    for (int c = 0; c < SK_KV; ++c) {
        const size_t base = ((size_t)r * SK_KV + c) * H + head;
        const float cm = PM[base], cl = PL[base];
        if (cl > 0.0f) {
            const float co = PO[base * D + d];
            const float next = fmaxf(m, cm);
            const float a = (m == -INFINITY) ? 0.0f : expf(m - next);
            const float b = expf(cm - next);
            o = __fmaf_rn(co, b, __fmul_rn(o, a));
            l = __fmaf_rn(cl, b, __fmul_rn(l, a));
            m = next;
        }
    }
    const float attn_v = (l > 0.0f) ? tf_sm70::bf_round(__fdiv_rn(o, l)) : 0.0f;
    const float g = __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(PA)[(size_t)r * PW + head * 2 * D + D + d] << 16);
    const float out_v = tf_sm70::bf_round(__fdiv_rn(attn_v, __fadd_rn(1.0f, __expf(-g))));
    const size_t oidx = ((size_t)r * H + head) * D + d;
    reinterpret_cast<uint16_t*>(GATED)[oidx] = tf_sm70::f32_to_bf16(out_v);
    if (GATED_F16 != nullptr) GATED_F16[oidx] = tf_sm70::f32_to_f16_clamped(out_v);
    float ws = out_v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ws = __fadd_rn(ws, __shfl_xor_sync(0xffffffffu, ws, off));
    if ((d & 31) == 0) XS[(size_t)r * (H * (D / 32)) + head * (D / 32) + (d >> 5)] = ws;
}

// Vectorized 128-bit float4 __ldg/__stcs GDN Decode/Verify (Late & Direct)
extern "C" __global__ void __launch_bounds__(128) tf_sm70_gdn_rows_late_v4(
    const float* __restrict__ qn,
    const float* __restrict__ log,
    const unsigned int* __restrict__ ctl,
    int log_rows, int store_above,
    float* __restrict__ state_in,
    float* __restrict__ state_out,
    int rows, int HNK, int HNV,
    float* __restrict__ ys_out)
{
    constexpr int DK = 128, DV = 128;
    const int hv = blockIdx.x, hk = hv / (HNV / HNK), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 16 + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;
    const float* vl = log + (size_t)log_rows * HNK * DK;
    const float* gl = vl + (size_t)log_rows * HNV * DV;
    const unsigned int cword = __ldg(ctl);
    const unsigned int first = cword & 0xffffu, np = cword >> 16;

    float4 sv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __ldg(reinterpret_cast<const float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4));
    }

    const unsigned int total = np + (unsigned int)rows;
    for (unsigned int p = 0; p < total; ++p) {
        if (p == np && (int)np > store_above) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                __stcs(reinterpret_cast<float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4), sv[j]);
            }
        }
        const size_t lr = (first + p) % (unsigned int)log_rows;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(log + (lr * HNK + hk) * DK + lane * 4));
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(vl + lr * HNV * DV + hv * DV + row0));
        const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
        const float g = __ldg(gl + (lr * HNV + hv) * 2);
        const float beta = __ldg(gl + (lr * HNV + hv) * 2 + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sv[j].x *= g; sv[j].y *= g; sv[j].z *= g; sv[j].w *= g;
            float kv = __fmaf_rn(sv[j].w, k4.w, __fmaf_rn(sv[j].z, k4.z, __fmaf_rn(sv[j].y, k4.y, sv[j].x * k4.x)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) kv += __shfl_xor_sync(0xffffffffu, kv, o);
            const float delta = (vv[j] - kv) * beta;
            sv[j].x = __fmaf_rn(k4.x, delta, sv[j].x);
            sv[j].y = __fmaf_rn(k4.y, delta, sv[j].y);
            sv[j].z = __fmaf_rn(k4.z, delta, sv[j].z);
            sv[j].w = __fmaf_rn(k4.w, delta, sv[j].w);
        }
        if (p < np) continue;
        const int r = (int)(p - np);
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qn + ((size_t)r * HNK + hk) * DK + lane * 4));
        float o4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __fmaf_rn(sv[j].w, q4.w, __fmaf_rn(sv[j].z, q4.z, __fmaf_rn(sv[j].y, q4.y, sv[j].x * q4.x)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
            o4[j] = tf_sm70::bf_round(o);
        }
        if (lane == 0) *reinterpret_cast<float4*>(ys_out + ((size_t)r * HNV + hv) * DV + row0) = make_float4(o4[0], o4[1], o4[2], o4[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __stcs(reinterpret_cast<float4*>(state_out + sbase + (size_t)(row0 + j) * DK + lane * 4), sv[j]);
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_sm70_gdn_rows_v4(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ v,
    const float* __restrict__ gb,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    int rows, int HNK, int HNV,
    float* __restrict__ ys_out)
{
    constexpr int DK = 128, DV = 128;
    const int hv = blockIdx.x, hk = hv / (HNV / HNK), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 16 + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;

    float4 sv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __ldg(reinterpret_cast<const float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4));
    }

    for (int r = 0; r < rows; ++r) {
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(kn + ((size_t)r * HNK + hk) * DK + lane * 4));
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qn + ((size_t)r * HNK + hk) * DK + lane * 4));
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(v + (size_t)r * HNV * DV + hv * DV + row0));
        const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
        const float g = __ldg(gb + ((size_t)r * HNV + hv) * 2);
        const float beta = __ldg(gb + ((size_t)r * HNV + hv) * 2 + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sv[j].x *= g; sv[j].y *= g; sv[j].z *= g; sv[j].w *= g;
            float kv = __fmaf_rn(sv[j].w, k4.w, __fmaf_rn(sv[j].z, k4.z, __fmaf_rn(sv[j].y, k4.y, sv[j].x * k4.x)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) kv += __shfl_xor_sync(0xffffffffu, kv, o);
            const float delta = (vv[j] - kv) * beta;
            sv[j].x = __fmaf_rn(k4.x, delta, sv[j].x);
            sv[j].y = __fmaf_rn(k4.y, delta, sv[j].y);
            sv[j].z = __fmaf_rn(k4.z, delta, sv[j].z);
            sv[j].w = __fmaf_rn(k4.w, delta, sv[j].w);
        }
        float o4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __fmaf_rn(sv[j].w, q4.w, __fmaf_rn(sv[j].z, q4.z, __fmaf_rn(sv[j].y, q4.y, sv[j].x * q4.x)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
            o4[j] = tf_sm70::bf_round(o);
        }
        if (lane == 0) *reinterpret_cast<float4*>(ys_out + ((size_t)r * HNV + hv) * DV + row0) = make_float4(o4[0], o4[1], o4[2], o4[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __stcs(reinterpret_cast<float4*>(state_out + sbase + (size_t)(row0 + j) * DK + lane * 4), sv[j]);
    }
}

// Dual-output GDN Gated RMSNorm (BF16 + FP16): grid=(M, HNV), block=128
extern "C" __global__ void __launch_bounds__(128) tf_sm70_gdn_norm_f16(
    const float* __restrict__ ys_in,
    const __nv_bfloat16* __restrict__ P,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps, int C, int PW, int HNV,
    __nv_bfloat16* __restrict__ out,
    __half* __restrict__ out_f16,
    float* __restrict__ xs)
{
    constexpr int DV = 128;
    const int r = blockIdx.x, hv = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float ys[DV];
    __shared__ float rinv;
    const float y_val = ys_in[((size_t)r * HNV + hv) * DV + t];
    ys[t] = y_val;
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = __fmaf_rn(y, y, ss);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) rinv = rsqrtf(ss * (1.0f / (float)DV) + eps);
    }
    __syncthreads();
    const float nw = __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(norm_w)[t] << 16);
    const float yn = tf_sm70::bf_round(tf_sm70::bf_round(y_val * rinv) * nw);
    const float z = __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(P)[(size_t)r * PW + C + hv * DV + t] << 16);
    const float o = tf_sm70::bf_round(yn * (1.0f / (1.0f + __expf(-z))));
    const size_t oidx = ((size_t)r * HNV + hv) * DV + t;
    reinterpret_cast<uint16_t*>(out)[oidx] = tf_sm70::f32_to_bf16(o);
    if (out_f16 != nullptr) out_f16[oidx] = tf_sm70::f32_to_f16_clamped(o);
    float gs = o;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) gs += __shfl_xor_sync(0xffffffffu, gs, off);
    if (lane == 0) xs[(size_t)r * (HNV * 4) + hv * 4 + warp] = gs;
}

// 1-CTA 256-thread Shared-Memory Small-M MoE Align (pairs <= 256, E <= 257, tile = 8): ~2.5 us vs 14 us!
extern "C" __global__ void __launch_bounds__(256) tf_sm70_align_small(
    const int* __restrict__ picks,
    int pairs, int E, int tile,
    int* __restrict__ members,
    int* __restrict__ items,
    int* __restrict__ counts)
{
    __shared__ int cnt[260];
    __shared__ int off[260];
    __shared__ int it_off[260];
    __shared__ int cursor[260];
    __shared__ int w_cnt[9];
    __shared__ int w_it[9];
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;

    cnt[t] = 0;
    if (t < 4) cnt[256 + t] = 0;
    __syncthreads();

    if (t < pairs) {
        const int e = __ldg(picks + t);
        if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    // Exclusive scan of cnt[0..255] and n_items[0..255] across 8 warps, plus expert 256 if E == 257
    const int c = (t < E) ? cnt[t] : 0;
    const int ni = (c > 0) ? ((c + tile - 1) / tile) : 0;
    int sc = c, si = ni;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int vc = __shfl_up_sync(0xffffffffu, sc, d);
        const int vi = __shfl_up_sync(0xffffffffu, si, d);
        if (lane >= d) { sc += vc; si += vi; }
    }
    if (lane == 31) { w_cnt[warp] = sc; w_it[warp] = si; }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 8) ? w_cnt[lane] : 0;
        int wi = (lane < 8) ? w_it[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int vc = __shfl_up_sync(0xffffffffu, wc, d);
            const int vi = __shfl_up_sync(0xffffffffu, wi, d);
            if (lane >= d) { wc += vc; wi += vi; }
        }
        if (lane < 8) { w_cnt[lane] = wc; w_it[lane] = wi; }
    }
    __syncthreads();
    const int c_base = (warp > 0) ? w_cnt[warp - 1] : 0;
    const int i_base = (warp > 0) ? w_it[warp - 1] : 0;
    const int c_ex = c_base + sc - c;
    const int i_ex = i_base + si - ni;
    off[t] = c_ex;
    cursor[t] = c_ex;
    it_off[t] = i_ex;
    if (t == 0) {
        const int c256 = (E > 256) ? cnt[256] : 0;
        const int ni256 = (c256 > 0) ? ((c256 + tile - 1) / tile) : 0;
        off[256] = w_cnt[7];
        cursor[256] = w_cnt[7];
        it_off[256] = w_it[7];
        counts[0] = w_it[7] + ni256;
    }
    __syncthreads();

    // Emit items for experts 0..E-1
    if (t < E && c > 0) {
        int base_it = it_off[t];
        int rem = c, first = off[t];
        while (rem > 0) {
            const int take = (rem > tile) ? tile : rem;
            items[3 * base_it + 0] = t;
            items[3 * base_it + 1] = first;
            items[3 * base_it + 2] = take;
            first += take;
            rem -= take;
            base_it++;
        }
    }
    if (t == 0 && E > 256 && cnt[256] > 0) {
        int base_it = it_off[256];
        int rem = cnt[256], first = off[256];
        while (rem > 0) {
            const int take = (rem > tile) ? tile : rem;
            items[3 * base_it + 0] = 256;
            items[3 * base_it + 1] = first;
            items[3 * base_it + 2] = take;
            first += take;
            rem -= take;
            base_it++;
        }
    }
    // Scatter members (ascending pair order isn't required by MoE, atomicAdd in smem is ~10 cycles!)
    if (t < pairs) {
        const int e = __ldg(picks + t);
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&cursor[e], 1);
            members[pos] = t;
        }
    }
}

// Fast HMMA.884 FP16-input Router Logits for M <= 32: 8 warps/CTA (32 quadpairs split over K), 8 experts/CTA!
extern "C" __global__ void __launch_bounds__(256) tf_sm70_router_f16(
    const __half* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ OUT,
    int M, int D, int E)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int m0 = blockIdx.x * 8;
    const int e0 = blockIdx.y * 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int slice = warp * 4 + qp; // 0..31 K-slices across 256 threads
    const int row = m0 + r8;
    const int exp = e0 + r8;
    const bool rvalid = (row < M);
    const bool evalid = (exp < E);
    const __half* xrow = rvalid ? (X + (size_t)row * (size_t)D) : X;
    const __nv_bfloat16* wrow = evalid ? (W + (size_t)exp * (size_t)D) : W;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k = slice * 8; k < D; k += 256) {
        uint4 ux = make_uint4(0,0,0,0);
        uint4 uw = make_uint4(0,0,0,0);
        if (rvalid) ux = __ldg(reinterpret_cast<const uint4*>(xrow + k));
        if (evalid) uw = __ldg(reinterpret_cast<const uint4*>(wrow + k));
        const uint32_t b0 = tf_sm70::bf2_to_h2(uw.x);
        const uint32_t b1 = tf_sm70::bf2_to_h2(uw.y);
        const uint32_t b2 = tf_sm70::bf2_to_h2(uw.z);
        const uint32_t b3 = tf_sm70::bf2_to_h2(uw.w);
        tf_sm70::mma884(acc, ux.x, ux.y, b0, b1);
        tf_sm70::mma884(acc, ux.z, ux.w, b2, b3);
    }

    __shared__ float cs[32][64];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rloc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int eloc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        cs[slice][rloc * 8 + eloc] = acc[i];
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        const int rloc = threadIdx.x >> 3;
        const int eloc = threadIdx.x & 7;
        if (m0 + rloc < M && e0 + eloc < E) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 32; ++s) sum += cs[s][threadIdx.x];
            OUT[(size_t)(m0 + rloc) * (size_t)E + (size_t)(e0 + eloc)] = sum;
        }
    }
#else
    (void)X; (void)W; (void)OUT; (void)M; (void)D; (void)E;
#endif
}

// Exported C entry points (qmmf.fatbin)
#define TF_SM70_QPN6_V3(NAME, WPT, MM, F32, GSK) \
extern "C" __global__ void __launch_bounds__((WPT) * 32) NAME( \
    const unsigned char* w_codes, const uint8_t* w_scales, const __half* X, void* Y, \
    int M, int N, int K, int npad) { \
    tf_sm70::qpn6_v3_body<WPT, MM, F32, GSK>(w_codes, w_scales, X, Y, nullptr, nullptr, M, N, K, npad); \
}
#define TF_SM70_QPN6_V3_FUSED_SK(NAME, WPT, MM, F32) \
extern "C" __global__ void __launch_bounds__((WPT) * 32) NAME( \
    const unsigned char* w_codes, const uint8_t* w_scales, const __half* X, void* Y_part, void* Y_final, unsigned int* sk_bar, \
    int M, int N, int K, int npad) { \
    tf_sm70::qpn6_v3_body<WPT, MM, F32, true>(w_codes, w_scales, X, Y_part, Y_final, sk_bar, M, N, K, npad); \
}
TF_SM70_QPN6_V3(tf_sm70_qpn6_w4_m8_bf16,   4,  8, false, false)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w4_m8_f32,    4,  8, true,  false)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w4_m8_sk,     4,  8, true,  true)
TF_SM70_QPN6_V3_FUSED_SK(tf_sm70_qpn6_w4_m8_sk_bf16,  4,  8, false)
TF_SM70_QPN6_V3_FUSED_SK(tf_sm70_qpn6_w4_m8_sk_f32,   4,  8, true)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w8_m8_bf16,   8,  8, false, false)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w8_m8_f32,    8,  8, true,  false)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w16_m8_bf16, 16,  8, false, false)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w16_m8_f32,  16,  8, true,  false)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w8_m8_sk,     8,  8, true,  true)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w8_m16_bf16,  8, 16, false, false)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w8_m16_f32,   8, 16, true,  false)
TF_SM70_QPN6_V3(tf_sm70_qpn6_w8_m16_sk,    8, 16, true,  true)
TF_SM70_QPN6_V3_FUSED_SK(tf_sm70_qpn6_w8_m8_sk_bf16,  8,  8, false)
TF_SM70_QPN6_V3_FUSED_SK(tf_sm70_qpn6_w8_m8_sk_f32,   8,  8, true)
TF_SM70_QPN6_V3_FUSED_SK(tf_sm70_qpn6_w8_m16_sk_bf16, 8, 16, false)
TF_SM70_QPN6_V3_FUSED_SK(tf_sm70_qpn6_w8_m16_sk_f32,  8, 16, true)
#undef TF_SM70_QPN6_V3
#undef TF_SM70_QPN6_V3_FUSED_SK

extern "C" __global__ void __launch_bounds__(256) tf_sm70_qpn6_shared_gu_swiglu_m8(
    const unsigned char* g_codes, const uint8_t* g_scales,
    const unsigned char* u_codes, const uint8_t* u_scales,
    const __half* X, __nv_bfloat16* Y_bf16, __half* Y_f16,
    int M, int N, int K, int npad) {
    tf_sm70::qpn6_shared_gu_swiglu_body<8>(g_codes, g_scales, u_codes, u_scales, X, Y_bf16, Y_f16, M, N, K, npad);
}

#define TF_SM70_QPN2_V3(NAME, WPT, MM, F32, GSK) \
extern "C" __global__ void __launch_bounds__((WPT) * 32) NAME( \
    const unsigned char* w_codes, const uint8_t* w_scales, float gscale, const __half* X, void* Y, \
    int M, int N, int K) { \
    tf_sm70::qpn2_v3_body<WPT, MM, F32, GSK>(w_codes, w_scales, gscale, X, Y, nullptr, nullptr, M, N, K); \
}
#define TF_SM70_QPN2_V3_FUSED_SK(NAME, WPT, MM, F32) \
extern "C" __global__ void __launch_bounds__((WPT) * 32) NAME( \
    const unsigned char* w_codes, const uint8_t* w_scales, float gscale, const __half* X, void* Y_part, void* Y_final, unsigned int* sk_bar, \
    int M, int N, int K) { \
    tf_sm70::qpn2_v3_body<WPT, MM, F32, true>(w_codes, w_scales, gscale, X, Y_part, Y_final, sk_bar, M, N, K); \
}
TF_SM70_QPN2_V3(tf_sm70_qpn2_w8_m8_bf16,   8,  8, false, false)
TF_SM70_QPN2_V3(tf_sm70_qpn2_w8_m8_f32,    8,  8, true,  false)
TF_SM70_QPN2_V3(tf_sm70_qpn2_w16_m8_bf16, 16,  8, false, false)
TF_SM70_QPN2_V3(tf_sm70_qpn2_w16_m8_f32,  16,  8, true,  false)
TF_SM70_QPN2_V3(tf_sm70_qpn2_w8_m8_sk,     8,  8, true,  true)
TF_SM70_QPN2_V3(tf_sm70_qpn2_w8_m16_bf16,  8, 16, false, false)
TF_SM70_QPN2_V3(tf_sm70_qpn2_w8_m16_f32,   8, 16, true,  false)
TF_SM70_QPN2_V3(tf_sm70_qpn2_w8_m16_sk,    8, 16, true,  true)
TF_SM70_QPN2_V3_FUSED_SK(tf_sm70_qpn2_w8_m8_sk_bf16,  8,  8, false)
TF_SM70_QPN2_V3_FUSED_SK(tf_sm70_qpn2_w8_m8_sk_f32,   8,  8, true)
TF_SM70_QPN2_V3_FUSED_SK(tf_sm70_qpn2_w8_m16_sk_bf16, 8, 16, false)
TF_SM70_QPN2_V3_FUSED_SK(tf_sm70_qpn2_w8_m16_sk_f32,  8, 16, true)
#undef TF_SM70_QPN2_V3
#undef TF_SM70_QPN2_V3_FUSED_SK

extern "C" __global__ void __launch_bounds__(128, 8) tf_sm70_qpn2_moe_w13_sk4(
    const unsigned char* up_buf, const float* gscales, const __half* X,
    const int* items, const int* counts, const int* members, __half* out, int N, int K, int slots, int skip) {
    tf_sm70::qpn2_moe_w13_dec_body<4>(up_buf, gscales, X, items, counts, members, out, N, K, slots, skip);
}
extern "C" __global__ void __launch_bounds__(64) tf_sm70_qpn2_moe_w13_sk2(
    const unsigned char* up_buf, const float* gscales, const __half* X,
    const int* items, const int* counts, const int* members, __half* out, int N, int K, int slots, int skip) {
    tf_sm70::qpn2_moe_w13_dec_body<2>(up_buf, gscales, X, items, counts, members, out, N, K, slots, skip);
}
extern "C" __global__ void __launch_bounds__(64) tf_sm70_qpn2_moe_w2_sk2(
    const unsigned char* dn_buf, const float* gscales, const __half* X,
    const int* items, const int* counts, const int* members, float* out, int N, int K, int skip) {
    tf_sm70::qpn2_moe_w2_dec_body<2>(dn_buf, gscales, X, items, counts, members, out, N, K, skip);
}
extern "C" __global__ void __launch_bounds__(32, 32) tf_sm70_qpn2_moe_w2_sk1(
    const unsigned char* dn_buf, const float* gscales, const __half* X,
    const int* items, const int* counts, const int* members, float* out, int N, int K, int skip) {
    tf_sm70::qpn2_moe_w2_dec_body<1>(dn_buf, gscales, X, items, counts, members, out, N, K, skip);
}

// ============================================================================
// 7. SiOQ v0.9.2 DynaMoE Native Volta QPN2 +2b HMMA.884 Tensor Core Kernels
//    Zero-overhead cold fallback, 128B per-CTA LUT, exact 0-B decode/prefill parity!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qpn2_p2b_moe_w13_4w(
    const unsigned char* __restrict__ up_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    __half* __restrict__ out,
    int N, int K, int slots, int skip,
    const uint32_t* __restrict__ ref_up,
    const int* __restrict__ slot_map)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __shared__ uint16_t s_p2b[64];
    if (threadIdx.x < 64) s_p2b[threadIdx.x] = tf_sm70::fp4_plus2b_raw_h16(threadIdx.x);
    __syncthreads();

    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + warp;
    if (tile >= nt) return;

    const int raw_s = (ref_up && slot_map) ? __ldg(slot_map + e) : -1;
    const int gslot = (raw_s >= 0) ? (raw_s & 0xFFFF) : -1;

    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const bool rvalid = r8 < cnt;
    const int pr = rvalid ? __ldg(members + first + r8) : 0;
    const __half* xrow = X + (size_t)(pr / slots) * (size_t)K;

    const int G = K >> 4;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 8u;
    const size_t codes_bytes = (size_t)N * (size_t)K;
    const unsigned char* ep = up_buf + (size_t)e * exp_bytes;
    const size_t tile_elems = (size_t)G * 32u;
    const size_t off = (size_t)tile * 2u * tile_elems + lane;
    const uint2* cg = reinterpret_cast<const uint2*>(ep) + off;
    const uint2* cu = cg + tile_elems;
    const uint8_t* sg = ep + codes_bytes + off;
    const uint8_t* su = sg + tile_elems;
    const size_t ref_exp_u32 = (size_t)N * (size_t)K / 8u;
    const uint32_t* rg = (gslot >= 0) ? (ref_up + (size_t)gslot * ref_exp_u32 + off) : nullptr;
    const uint32_t* ru = (gslot >= 0) ? (rg + tile_elems) : nullptr;

    float cg_acc[8] = {0,0,0,0,0,0,0,0};
    float cu_acc[8] = {0,0,0,0,0,0,0,0};
#pragma unroll 2
    for (int g = 0; g < G; ++g) {
        uint4 a01 = make_uint4(0,0,0,0), a23 = make_uint4(0,0,0,0);
        if (rvalid) {
            a01 = __ldg(reinterpret_cast<const uint4*>(xrow + g * 16));
            a23 = __ldg(reinterpret_cast<const uint4*>(xrow + g * 16 + 8));
        }
        {
            const uint2 q = __ldcs(cg + (size_t)g * 32u);
            const __half2 sc = tf_sm70::e4m3_to_h2_2p7(__ldg(sg + (size_t)g * 32u));
            __half2 bf[8];
            if (rg) {
                const uint32_t r32 = __ldcs(rg + (size_t)g * 32u);
                tf_sm70::dequant8_fp4_plus2b_tm(q.x, r32 & 0xFFFFu, sc, *reinterpret_cast<__half2(*)[4]>(bf), s_p2b);
                tf_sm70::dequant8_fp4_plus2b_tm(q.y, r32 >> 16, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4), s_p2b);
            } else {
                tf_sm70::dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
                tf_sm70::dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
            }
            const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
            tf_sm70::mma884(cg_acc, a01.x, a01.y, B[0], B[1]);
            tf_sm70::mma884(cg_acc, a01.z, a01.w, B[2], B[3]);
            tf_sm70::mma884(cg_acc, a23.x, a23.y, B[4], B[5]);
            tf_sm70::mma884(cg_acc, a23.z, a23.w, B[6], B[7]);
        }
        {
            const uint2 q = __ldcs(cu + (size_t)g * 32u);
            const __half2 sc = tf_sm70::e4m3_to_h2_2p7(__ldg(su + (size_t)g * 32u));
            __half2 bf[8];
            if (ru) {
                const uint32_t r32 = __ldcs(ru + (size_t)g * 32u);
                tf_sm70::dequant8_fp4_plus2b_tm(q.x, r32 & 0xFFFFu, sc, *reinterpret_cast<__half2(*)[4]>(bf), s_p2b);
                tf_sm70::dequant8_fp4_plus2b_tm(q.y, r32 >> 16, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4), s_p2b);
            } else {
                tf_sm70::dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
                tf_sm70::dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
            }
            const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
            tf_sm70::mma884(cu_acc, a01.x, a01.y, B[0], B[1]);
            tf_sm70::mma884(cu_acc, a01.z, a01.w, B[2], B[3]);
            tf_sm70::mma884(cu_acc, a23.x, a23.y, B[4], B[5]);
            tf_sm70::mma884(cu_acc, a23.z, a23.w, B[6], B[7]);
        }
    }
    const float gs7_g = gscales[e * 2 + 0] * 128.0f;
    const float gs7_u = gscales[e * 2 + 1] * 128.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        if (rr < cnt) {
            const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            const int oslot = __ldg(members + first + rr);
            const float gv = cg_acc[i] * gs7_g;
            out[(size_t)oslot * N + col] = tf_sm70::f32_to_f16_clamped((gv / (1.0f + __expf(-gv))) * (cu_acc[i] * gs7_u));
        }
    }
#else
    (void)up_buf; (void)gscales; (void)X; (void)items; (void)counts; (void)members; (void)out;
    (void)N; (void)K; (void)slots; (void)skip; (void)ref_up; (void)slot_map;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qpn2_p2b_moe_w2_4w(
    const unsigned char* __restrict__ dn_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    float* __restrict__ out,
    int N, int K, int skip,
    const uint32_t* __restrict__ ref_dn,
    const int* __restrict__ slot_map)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __shared__ uint16_t s_p2b[64];
    if (threadIdx.x < 64) s_p2b[threadIdx.x] = tf_sm70::fp4_plus2b_raw_h16(threadIdx.x);
    __syncthreads();

    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + warp;
    if (tile >= nt) return;

    const int raw_s = (ref_dn && slot_map) ? __ldg(slot_map + e) : -1;
    const int gslot = (raw_s >= 0) ? (raw_s & 0xFFFF) : -1;

    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const bool rvalid = r8 < cnt;
    const int pr = rvalid ? __ldg(members + first + r8) : 0;
    const __half* xrow = X + (size_t)pr * (size_t)K;

    const int G = K >> 4;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 16u;
    const size_t codes_bytes = (size_t)N * (size_t)K / 2u;
    const unsigned char* ep = dn_buf + (size_t)e * exp_bytes;
    const size_t off = (size_t)tile * (size_t)G * 32u + lane;
    const uint2* cd = reinterpret_cast<const uint2*>(ep) + off;
    const uint8_t* sd = ep + codes_bytes + off;
    const size_t ref_exp_u32 = (size_t)N * (size_t)K / 16u;
    const uint32_t* rd = (gslot >= 0) ? (ref_dn + (size_t)gslot * ref_exp_u32 + off) : nullptr;

    float acc[8] = {0,0,0,0,0,0,0,0};
#pragma unroll 4
    for (int g = 0; g < G; ++g) {
        uint4 a01 = make_uint4(0,0,0,0), a23 = make_uint4(0,0,0,0);
        if (rvalid) {
            a01 = __ldg(reinterpret_cast<const uint4*>(xrow + g * 16));
            a23 = __ldg(reinterpret_cast<const uint4*>(xrow + g * 16 + 8));
        }
        const uint2 q = __ldcs(cd + (size_t)g * 32u);
        const __half2 sc = tf_sm70::e4m3_to_h2_2p7(__ldg(sd + (size_t)g * 32u));
        __half2 bf[8];
        if (rd) {
            const uint32_t r32 = __ldcs(rd + (size_t)g * 32u);
            tf_sm70::dequant8_fp4_plus2b_tm(q.x, r32 & 0xFFFFu, sc, *reinterpret_cast<__half2(*)[4]>(bf), s_p2b);
            tf_sm70::dequant8_fp4_plus2b_tm(q.y, r32 >> 16, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4), s_p2b);
        } else {
            tf_sm70::dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
            tf_sm70::dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
        }
        const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
        tf_sm70::mma884(acc, a01.x, a01.y, B[0], B[1]);
        tf_sm70::mma884(acc, a01.z, a01.w, B[2], B[3]);
        tf_sm70::mma884(acc, a23.x, a23.y, B[4], B[5]);
        tf_sm70::mma884(acc, a23.z, a23.w, B[6], B[7]);
    }
    const float gs7 = gscales[e] * 128.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        if (rr < cnt) {
            const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            const int oslot = __ldg(members + first + rr);
            out[(size_t)oslot * N + col] = acc[i] * gs7;
        }
    }
#else
    (void)dn_buf; (void)gscales; (void)X; (void)items; (void)counts; (void)members; (void)out;
    (void)N; (void)K; (void)skip; (void)ref_dn; (void)slot_map;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qpn2_p2b_moe_w13_pf(
    const unsigned char* __restrict__ up_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X_f16,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    __half* __restrict__ out,
    int N, int K, int slots, int skip,
    const uint32_t* __restrict__ ref_up,
    const int* __restrict__ slot_map)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int RGRP = 4;
    constexpr int ROWS = RGRP * 8;
    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int n_ctas_n = (nt + 3) >> 2;
    const int nt_blk = blockIdx.x % n_ctas_n;
    const int rblk = blockIdx.x / n_ctas_n;
    const int r0 = rblk * ROWS;
    if (r0 >= cnt) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = nt_blk * 4 + warp;
    const bool tile_ok = tile < nt;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);

    __shared__ uint16_t s_p2b[64];
    __shared__ int s_tok[ROWS];
    __shared__ int s_pr[ROWS];
    __shared__ __half sX[ROWS][32];
    if (tid < 64) s_p2b[tid] = tf_sm70::fp4_plus2b_raw_h16(tid);
    if (tid < ROWS) {
        const bool ok = (r0 + tid) < cnt;
        const int pr = ok ? __ldg(members + first + r0 + tid) : -1;
        s_pr[tid] = pr;
        s_tok[tid] = ok ? (pr / slots) : -1;
    }
    __syncthreads();

    const int raw_s = (ref_up && slot_map) ? __ldg(slot_map + e) : -1;
    const int gslot = (raw_s >= 0) ? (raw_s & 0xFFFF) : -1;
    const int G = K >> 4;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 8u;
    const size_t codes_bytes = (size_t)N * (size_t)K;
    const unsigned char* ep = up_buf + (size_t)e * exp_bytes;
    const size_t tile_elems = (size_t)G * 32u;
    const size_t off = (size_t)(tile_ok ? tile : 0) * 2u * tile_elems + lane;
    const uint2* cg = reinterpret_cast<const uint2*>(ep) + off;
    const uint2* cu = cg + tile_elems;
    const uint8_t* sg = ep + codes_bytes + off;
    const uint8_t* su = sg + tile_elems;
    const size_t ref_exp_u32 = (size_t)N * (size_t)K / 8u;
    const uint32_t* rg = (gslot >= 0) ? (ref_up + (size_t)gslot * ref_exp_u32 + off) : nullptr;
    const uint32_t* ru = (gslot >= 0) ? (rg + tile_elems) : nullptr;

    float cg_acc[RGRP][8], cu_acc[RGRP][8];
#pragma unroll
    for (int rg_i = 0; rg_i < RGRP; ++rg_i)
#pragma unroll
        for (int i = 0; i < 8; ++i) { cg_acc[rg_i][i] = 0.0f; cu_acc[rg_i][i] = 0.0f; }

    for (int g = 0; g < G; g += 2) {
        const int rr = tid >> 2;
        const int h8 = tid & 3;
        const int tok = s_tok[rr];
        *reinterpret_cast<uint4*>(&sX[rr][h8 * 8]) =
            (tok >= 0) ? __ldg(reinterpret_cast<const uint4*>(X_f16 + (size_t)tok * K + g * 16 + h8 * 8))
                       : make_uint4(0, 0, 0, 0);
        __syncthreads();

        if (tile_ok) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gs = g + sub;
                const uint2 qg = __ldg(cg + (size_t)gs * 32u);
                const __half2 scg = tf_sm70::e4m3_to_h2_2p7(__ldg(sg + (size_t)gs * 32u));
                __half2 bfg[8];
                if (rg) {
                    const uint32_t r32 = __ldg(rg + (size_t)gs * 32u);
                    tf_sm70::dequant8_fp4_plus2b_tm(qg.x, r32 & 0xFFFFu, scg, *reinterpret_cast<__half2(*)[4]>(bfg), s_p2b);
                    tf_sm70::dequant8_fp4_plus2b_tm(qg.y, r32 >> 16, scg, *reinterpret_cast<__half2(*)[4]>(bfg + 4), s_p2b);
                } else {
                    tf_sm70::dequant8_fp4_tm(qg.x, scg, *reinterpret_cast<__half2(*)[4]>(bfg));
                    tf_sm70::dequant8_fp4_tm(qg.y, scg, *reinterpret_cast<__half2(*)[4]>(bfg + 4));
                }
                const uint32_t* Bg = reinterpret_cast<const uint32_t*>(bfg);

                const uint2 qu = __ldg(cu + (size_t)gs * 32u);
                const __half2 scu = tf_sm70::e4m3_to_h2_2p7(__ldg(su + (size_t)gs * 32u));
                __half2 bfu[8];
                if (ru) {
                    const uint32_t r32 = __ldg(ru + (size_t)gs * 32u);
                    tf_sm70::dequant8_fp4_plus2b_tm(qu.x, r32 & 0xFFFFu, scu, *reinterpret_cast<__half2(*)[4]>(bfu), s_p2b);
                    tf_sm70::dequant8_fp4_plus2b_tm(qu.y, r32 >> 16, scu, *reinterpret_cast<__half2(*)[4]>(bfu + 4), s_p2b);
                } else {
                    tf_sm70::dequant8_fp4_tm(qu.x, scu, *reinterpret_cast<__half2(*)[4]>(bfu));
                    tf_sm70::dequant8_fp4_tm(qu.y, scu, *reinterpret_cast<__half2(*)[4]>(bfu + 4));
                }
                const uint32_t* Bu = reinterpret_cast<const uint32_t*>(bfu);

                const int k_off = sub * 16;
#pragma unroll
                for (int rg_i = 0; rg_i < RGRP; ++rg_i) {
                    const int r = rg_i * 8 + r8;
                    const uint4 a01 = *reinterpret_cast<const uint4*>(&sX[r][k_off + 0]);
                    const uint4 a23 = *reinterpret_cast<const uint4*>(&sX[r][k_off + 8]);
                    tf_sm70::mma884(cg_acc[rg_i], a01.x, a01.y, Bg[0], Bg[1]);
                    tf_sm70::mma884(cg_acc[rg_i], a01.z, a01.w, Bg[2], Bg[3]);
                    tf_sm70::mma884(cg_acc[rg_i], a23.x, a23.y, Bg[4], Bg[5]);
                    tf_sm70::mma884(cg_acc[rg_i], a23.z, a23.w, Bg[6], Bg[7]);
                    tf_sm70::mma884(cu_acc[rg_i], a01.x, a01.y, Bu[0], Bu[1]);
                    tf_sm70::mma884(cu_acc[rg_i], a01.z, a01.w, Bu[2], Bu[3]);
                    tf_sm70::mma884(cu_acc[rg_i], a23.x, a23.y, Bu[4], Bu[5]);
                    tf_sm70::mma884(cu_acc[rg_i], a23.z, a23.w, Bu[6], Bu[7]);
                }
            }
        }
        __syncthreads();
    }

    if (!tile_ok) return;
    const float gs7_g = gscales[e * 2 + 0] * 128.0f;
    const float gs7_u = gscales[e * 2 + 1] * 128.0f;
#pragma unroll
    for (int rg_i = 0; rg_i < RGRP; ++rg_i) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = rg_i * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int oslot = s_pr[rr];
            if (oslot >= 0) {
                const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                const float gv = cg_acc[rg_i][i] * gs7_g;
                out[(size_t)oslot * N + col] = tf_sm70::f32_to_f16_clamped((gv / (1.0f + __expf(-gv))) * (cu_acc[rg_i][i] * gs7_u));
            }
        }
    }
#else
    (void)up_buf; (void)gscales; (void)X_f16; (void)items; (void)counts; (void)members; (void)out;
    (void)N; (void)K; (void)slots; (void)skip; (void)ref_up; (void)slot_map;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_sm70_qpn2_p2b_moe_w2_pf(
    const unsigned char* __restrict__ dn_buf,
    const float* __restrict__ gscales,
    const __half* __restrict__ X_f16,
    const int* __restrict__ items,
    const int* __restrict__ counts,
    const int* __restrict__ members,
    float* __restrict__ out,
    int N, int K, int skip,
    const uint32_t* __restrict__ ref_dn,
    const int* __restrict__ slot_map)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int RGRP = 4;
    constexpr int ROWS = RGRP * 8;
    const int n_items = __ldg(counts);
    const int it = blockIdx.y;
    if (it >= n_items) return;
    const int e = __ldg(items + 3 * it);
    if (e == skip) return;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int nt = N >> 5;
    const int n_ctas_n = (nt + 3) >> 2;
    const int nt_blk = blockIdx.x % n_ctas_n;
    const int rblk = blockIdx.x / n_ctas_n;
    const int r0 = rblk * ROWS;
    if (r0 >= cnt) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = nt_blk * 4 + warp;
    const bool tile_ok = tile < nt;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);

    __shared__ uint16_t s_p2b[64];
    __shared__ int s_pr[ROWS];
    __shared__ __half sX[ROWS][32];
    if (tid < 64) s_p2b[tid] = tf_sm70::fp4_plus2b_raw_h16(tid);
    if (tid < ROWS) {
        const bool ok = (r0 + tid) < cnt;
        s_pr[tid] = ok ? __ldg(members + first + r0 + tid) : -1;
    }
    __syncthreads();

    const int raw_s = (ref_dn && slot_map) ? __ldg(slot_map + e) : -1;
    const int gslot = (raw_s >= 0) ? (raw_s & 0xFFFF) : -1;
    const int G = K >> 4;
    const size_t exp_bytes = (size_t)N * (size_t)K * 9u / 16u;
    const size_t codes_bytes = (size_t)N * (size_t)K / 2u;
    const unsigned char* ep = dn_buf + (size_t)e * exp_bytes;
    const size_t off = (size_t)(tile_ok ? tile : 0) * (size_t)G * 32u + lane;
    const uint2* cd = reinterpret_cast<const uint2*>(ep) + off;
    const uint8_t* sd = ep + codes_bytes + off;
    const size_t ref_exp_u32 = (size_t)N * (size_t)K / 16u;
    const uint32_t* rd = (gslot >= 0) ? (ref_dn + (size_t)gslot * ref_exp_u32 + off) : nullptr;

    float acc[RGRP][8];
#pragma unroll
    for (int rg_i = 0; rg_i < RGRP; ++rg_i)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[rg_i][i] = 0.0f;

    for (int g = 0; g < G; g += 2) {
        const int rr = tid >> 2;
        const int h8 = tid & 3;
        const int pr = s_pr[rr];
        *reinterpret_cast<uint4*>(&sX[rr][h8 * 8]) =
            (pr >= 0) ? __ldg(reinterpret_cast<const uint4*>(X_f16 + (size_t)pr * K + g * 16 + h8 * 8))
                      : make_uint4(0, 0, 0, 0);
        __syncthreads();

        if (tile_ok) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gs = g + sub;
                const uint2 q = __ldg(cd + (size_t)gs * 32u);
                const __half2 sc = tf_sm70::e4m3_to_h2_2p7(__ldg(sd + (size_t)gs * 32u));
                __half2 bf[8];
                if (rd) {
                    const uint32_t r32 = __ldg(rd + (size_t)gs * 32u);
                    tf_sm70::dequant8_fp4_plus2b_tm(q.x, r32 & 0xFFFFu, sc, *reinterpret_cast<__half2(*)[4]>(bf), s_p2b);
                    tf_sm70::dequant8_fp4_plus2b_tm(q.y, r32 >> 16, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4), s_p2b);
                } else {
                    tf_sm70::dequant8_fp4_tm(q.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
                    tf_sm70::dequant8_fp4_tm(q.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
                }
                const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
                const int k_off = sub * 16;
#pragma unroll
                for (int rg_i = 0; rg_i < RGRP; ++rg_i) {
                    const int r = rg_i * 8 + r8;
                    const uint4 a01 = *reinterpret_cast<const uint4*>(&sX[r][k_off + 0]);
                    const uint4 a23 = *reinterpret_cast<const uint4*>(&sX[r][k_off + 8]);
                    tf_sm70::mma884(acc[rg_i], a01.x, a01.y, B[0], B[1]);
                    tf_sm70::mma884(acc[rg_i], a01.z, a01.w, B[2], B[3]);
                    tf_sm70::mma884(acc[rg_i], a23.x, a23.y, B[4], B[5]);
                    tf_sm70::mma884(acc[rg_i], a23.z, a23.w, B[6], B[7]);
                }
            }
        }
        __syncthreads();
    }

    if (!tile_ok) return;
    const float gs7 = gscales[e] * 128.0f;
#pragma unroll
    for (int rg_i = 0; rg_i < RGRP; ++rg_i) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = rg_i * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int oslot = s_pr[rr];
            if (oslot >= 0) {
                const int col = tile * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
                out[(size_t)oslot * N + col] = acc[rg_i][i] * gs7;
            }
        }
    }
#else
    (void)dn_buf; (void)gscales; (void)X_f16; (void)items; (void)counts; (void)members; (void)out;
    (void)N; (void)K; (void)skip; (void)ref_dn; (void)slot_map;
#endif
}

// ============================================================================
// 8. Volta V4 Round-1 Win:
//    QKV-Fused Conv1d + SiLU + Q/K RMSNorm + g/beta + In-Place Conv Shift
//    (1 CTA/head = NK+NV CTAs; loops r=0..rows-1 with 3-tap history in regs;
//     eliminates fn_shift_window launch = 30 fewer launches/step on Qwen4!)
// ============================================================================
namespace tf_sm70 {

__device__ __forceinline__ float gdn_conv4_silu_exact(
    float w0, float w1, float w2, float w3,
    float f0, float f1, float f2, float x_f)
{
    const float a0 = __fmul_rn(w0, f0);
    const float a1 = __fadd_rn(a0, __fmul_rn(w1, f1));
    const float a2 = __fadd_rn(a1, __fmul_rn(w2, f2));
    const float acc = __fadd_rn(a2, __fmul_rn(w3, x_f));
    return bf_round(__fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc))));
}

} // namespace tf_sm70

extern "C" __global__ void __launch_bounds__(256)
tf_sm70_gdn_front_shift(
    const __nv_bfloat16* __restrict__ P,
    __nv_bfloat16* __restrict__ cs,
    const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ qn,
    float* __restrict__ kn,
    float* __restrict__ v,
    float* __restrict__ gb,
    int rows, int nk, int nv)
{
    constexpr int DK = 128;
    constexpr int DV = 128;
    const int C = 2 * nk * DK + nv * DV;
    const int PW = C + nv * DV + 2 * nv;
    const int u = blockIdx.x;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    if (u < nk) {
        __shared__ float x_sm[2][DK];
        const int hk = u;
        const int c = (t < DK) ? (hk * DK + t) : (nk * DK + hk * DK + (t - DK));
        __nv_bfloat16 h0 = cs[c];
        __nv_bfloat16 h1 = cs[C + c];
        __nv_bfloat16 h2 = cs[2 * C + c];
        float f0 = __bfloat162float(h0);
        float f1 = __bfloat162float(h1);
        float f2 = __bfloat162float(h2);
        const float w0 = __bfloat162float(cw[c * 4 + 0]);
        const float w1 = __bfloat162float(cw[c * 4 + 1]);
        const float w2 = __bfloat162float(cw[c * 4 + 2]);
        const float w3 = __bfloat162float(cw[c * 4 + 3]);

        for (int r = 0; r < rows; ++r) {
            const __nv_bfloat16 x_bf = P[(size_t)r * PW + c];
            const float x_f = __bfloat162float(x_bf);
            const float act = tf_sm70::gdn_conv4_silu_exact(w0, w1, w2, w3, f0, f1, f2, x_f);
            h0 = h1; h1 = h2; h2 = x_bf;
            f0 = f1; f1 = f2; f2 = x_f;
            x_sm[t >> 7][t & 127] = act;
            __syncthreads();
            if (warp < 2) {
                float v4[4];
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v4[i] = x_sm[warp][lane * 4 + i];
                    ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
                float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(ss, 1e-6f)));
                if (warp == 0) inv = __fmul_rn(inv, __fdiv_rn(1.0f, sqrtf((float)DK)));
                float* dst = (warp == 0) ? (qn + ((size_t)r * nk + hk) * DK) : (kn + ((size_t)r * nk + hk) * DK);
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __fmul_rn(v4[i], inv);
            }
            if (r + 1 < rows) __syncthreads();
        }
        cs[c] = h0;
        cs[C + c] = h1;
        cs[2 * C + c] = h2;
    } else {
        const int hv = u - nk;
        if (t < DV) {
            const int c = 2 * nk * DK + hv * DV + t;
            __nv_bfloat16 h0 = cs[c];
            __nv_bfloat16 h1 = cs[C + c];
            __nv_bfloat16 h2 = cs[2 * C + c];
            float f0 = __bfloat162float(h0);
            float f1 = __bfloat162float(h1);
            float f2 = __bfloat162float(h2);
            const float w0 = __bfloat162float(cw[c * 4 + 0]);
            const float w1 = __bfloat162float(cw[c * 4 + 1]);
            const float w2 = __bfloat162float(cw[c * 4 + 2]);
            const float w3 = __bfloat162float(cw[c * 4 + 3]);
            for (int r = 0; r < rows; ++r) {
                const __nv_bfloat16 x_bf = P[(size_t)r * PW + c];
                const float x_f = __bfloat162float(x_bf);
                v[(size_t)r * nv * DV + hv * DV + t] = tf_sm70::gdn_conv4_silu_exact(w0, w1, w2, w3, f0, f1, f2, x_f);
                h0 = h1; h1 = h2; h2 = x_bf;
                f0 = f1; f1 = f2; f2 = x_f;
            }
            cs[c] = h0;
            cs[C + c] = h1;
            cs[2 * C + c] = h2;
        } else if (t == DV) {
            const float alog = a_log[hv];
            const float dtb = dt_bias[hv];
            const float neg_exp_a = -expf(alog);
            for (int r = 0; r < rows; ++r) {
                const float b = __bfloat162float(P[(size_t)r * PW + C + nv * DV + hv]);
                const float a = __bfloat162float(P[(size_t)r * PW + C + nv * DV + nv + hv]);
                const float xsp = __fadd_rn(a, dtb);
                const float sp = (xsp > 20.0f) ? xsp : log1pf(expf(xsp));
                gb[((size_t)r * nv + hv) * 2] = expf(__fmul_rn(neg_exp_a, sp));
                gb[((size_t)r * nv + hv) * 2 + 1] = tf_sm70::bf_round(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
            }
        }
    }
}
