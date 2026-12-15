/* =========================================================================
 * Native Flint 1.1 + Flint-DFlash2 ROCm/HIP Kernels for AMD gfx1151 (Strix Halo)
 * Wave32 (RDNA 3.5):
 *   - Backed by SiOQ v0.7 sioq_gfx115x.o (Q6_g64 210.5 GB/s, Q4_g64 198.7 GB/s)
 *   - Wave32 BF16 WMMA (__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32) for
 *     BF16 (router + DFlash2), Grouped MoE Q4_g64 (M=2..16 & prefill), FlashAttn
 *   - r_len == 1 zero-WMMA contiguous fast path inside Grouped MoE (200+ GB/s)
 *   - True 513-token SWA ring buffers + 14 global NoPE layers + learned sinks
 *   - Branchless -0.0 -> +0.0 BF16 guard for gfx1151 v_dot2 / WMMA safety
 * ========================================================================= */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

#include "sioq_gfx115x.h"
#include "flint_sioq_common.h"

typedef __bf16 h_bf16x16 __attribute__((ext_vector_type(16)));
typedef float  h_f32x8   __attribute__((ext_vector_type(8)));
typedef int    h_i32x4   __attribute__((ext_vector_type(4)));
typedef int    h_i32x8   __attribute__((ext_vector_type(8)));

/* ---- Wave32 Device Helpers (with -0.0 guard!) ---- */

__device__ __forceinline__ float hd_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16u);
}

__device__ __forceinline__ uint16_t hd_f32_to_bf16_u16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t is_zero = ((u & 0x7FFFFFFFu) == 0u);
    uint32_t lsb = (u >> 16u) & 1u;
    return is_zero ? (uint16_t)0u : (uint16_t)((u + 0x7FFFu + lsb) >> 16u);
}

__device__ __forceinline__ __bf16 hd_f32_to_bf16(float f) {
    uint16_t b = hd_f32_to_bf16_u16(f);
    __bf16 out;
    memcpy(&out, &b, 2);
    return out;
}

__device__ __forceinline__ float hd_round_bf16(float x) {
    return hd_bf16_to_f32(hd_f32_to_bf16_u16(x));
}

__device__ __forceinline__ float hd_f16_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ uint16_t hd_f32_to_f16_u16(float f) {
    __half hv = __float2half_rn(f);
    uint16_t out;
    memcpy(&out, &hv, 2);
    return out;
}

/* Wave-register 4-bit -> int8x8 unpack (4 ALU ops using v_perm_b32) */
__device__ __forceinline__ void hd_unpack_q4_u32_to_i8x8(uint32_t w, int &o0, int &o1) {
    uint32_t lo = w & 0x0F0F0F0Fu;
    uint32_t hi = (w >> 4u) & 0x0F0F0F0Fu;
    o0 = (int)__byte_perm(lo, hi, 0x5140u);
    o1 = (int)__byte_perm(lo, hi, 0x7362u);
}

/* Wave-register 6-bit (3 x uint32 = 16 weights) -> int8x16 (h_i32x4) */
__device__ __forceinline__ h_i32x4 hd_unpack_q6_u3_to_i8x16(uint32_t u0, uint32_t u1, uint32_t u2) {
    uint32_t b0 = u0 & 0xFFFFFFu;
    uint32_t b1 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
    uint32_t b2 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
    uint32_t b3 = u2 >> 8u;
    uint32_t p0 = (b0 & 63u) | (((b0 >> 6u) & 63u) << 8u) | (((b0 >> 12u) & 63u) << 16u) | (((b0 >> 18u) & 63u) << 24u);
    uint32_t p1 = (b1 & 63u) | (((b1 >> 6u) & 63u) << 8u) | (((b1 >> 12u) & 63u) << 16u) | (((b1 >> 18u) & 63u) << 24u);
    uint32_t p2 = (b2 & 63u) | (((b2 >> 6u) & 63u) << 8u) | (((b2 >> 12u) & 63u) << 16u) | (((b2 >> 18u) & 63u) << 24u);
    uint32_t p3 = (b3 & 63u) | (((b3 >> 6u) & 63u) << 8u) | (((b3 >> 12u) & 63u) << 16u) | (((b3 >> 18u) & 63u) << 24u);
    return {(int)p0, (int)p1, (int)p2, (int)p3};
}

__device__ __forceinline__ uint32_t hd_quant_f4_to_i8x4(float4 v, float inv_sc) {
    int32_t q0 = max(-127, min(127, __float2int_rn(v.x * inv_sc)));
    int32_t q1 = max(-127, min(127, __float2int_rn(v.y * inv_sc)));
    int32_t q2 = max(-127, min(127, __float2int_rn(v.z * inv_sc)));
    int32_t q3 = max(-127, min(127, __float2int_rn(v.w * inv_sc)));
    return ((uint32_t)(q0 & 0xFF)) | ((uint32_t)(q1 & 0xFF) << 8u) |
           ((uint32_t)(q2 & 0xFF) << 16u) | ((uint32_t)(q3 & 0xFF) << 24u);
}

__device__ __forceinline__ float2 hd_unpack_q4_pair_0x6400(uint8_t byte_val) {
    uint32_t q0 = (uint32_t)(byte_val & 0xFu);
    uint32_t q1 = (uint32_t)(byte_val >> 4u);
    uint32_t raw = (0x6400u | q0) | ((0x6400u | q1) << 16u);
    __half2 h_bias;
    memcpy(&h_bias, &raw, 4);
    const __half2 ones = __float2half2_rn(1.0f);
    const __half2 neg1024 = __float2half2_rn(-1024.0f);
    __half2 q_h2 = __hfma2(h_bias, ones, neg1024);
    return __half22float2(q_h2);
}

__device__ __forceinline__ float hd_wave_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

__device__ __forceinline__ float hd_wave_sum_bcast(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float hd_sigmoid(float x) {
    float y = 1.0f / (1.0f + expf(fabsf(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

/* =========================================================================
 * 1. BF16 GEMV (M=1) & Wave32 WMMA (M>=2) — Router + All 5 DFlash2 Layers
 * ========================================================================= */

template <int MAX_M>
__global__ void __launch_bounds__(64) k_flint_hip_bf16_gemv_m(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 2u + wave;
    if (n >= N) return;

    const uint4 *w_row = (const uint4 *)(W_bf16 + (size_t)n * K);
    const uint32_t k8 = K >> 3u;
    const uint32_t n_it = (k8 + 31u) >> 5u;
    const uint32_t it_off = (n_it > 0u) ? (n % n_it) : 0u;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t it = 0u; it < n_it; ++it) {
        uint32_t idx_it = it + it_off;
        if (idx_it >= n_it) idx_it -= n_it;
        const uint32_t g = (idx_it << 5u) + lane;
        if (g < k8) {
            uint4 wv = w_row[g];
            float w0 = hd_bf16_to_f32(wv.x & 0xFFFFu), w1 = hd_bf16_to_f32(wv.x >> 16u);
            float w2 = hd_bf16_to_f32(wv.y & 0xFFFFu), w3 = hd_bf16_to_f32(wv.y >> 16u);
            float w4 = hd_bf16_to_f32(wv.z & 0xFFFFu), w5 = hd_bf16_to_f32(wv.z >> 16u);
            float w6 = hd_bf16_to_f32(wv.w & 0xFFFFu), w7 = hd_bf16_to_f32(wv.w >> 16u);
            const uint32_t k_off = g << 3u;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const float4 *xp = (const float4 *)(X + (size_t)m * K + k_off);
                    float4 x0 = xp[0], x1 = xp[1];
                    float a = acc[m];
                    a = fmaf(x0.x, w0, a); a = fmaf(x0.y, w1, a);
                    a = fmaf(x0.z, w2, a); a = fmaf(x0.w, w3, a);
                    a = fmaf(x1.x, w4, a); a = fmaf(x1.y, w5, a);
                    a = fmaf(x1.z, w6, a); a = fmaf(x1.w, w7, a);
                    acc[m] = a;
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = hd_wave_sum(acc[m]);
            if (lane == 0u) Out[(size_t)m * N + n] = v;
        }
    }
}

__global__ void __launch_bounds__(64) k_flint_hip_bf16_gemv_m1(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 2u + wave;
    if (n >= N) return;

    const uint4 *w_row = (const uint4 *)(W_bf16 + (size_t)n * K);
    const uint32_t k8 = K >> 3u;
    const uint32_t n_it = (k8 + 31u) >> 5u;
    const uint32_t it_off = (n_it > 0u) ? (n % n_it) : 0u;
    float acc = 0.0f;
    for (uint32_t it = 0u; it < n_it; ++it) {
        uint32_t idx_it = it + it_off;
        if (idx_it >= n_it) idx_it -= n_it;
        const uint32_t g = (idx_it << 5u) + lane;
        if (g < k8) {
            uint4 wv = w_row[g];
            const float4 *xp = (const float4 *)(X + (g << 3u));
            float4 x0 = xp[0], x1 = xp[1];
            acc = fmaf(x0.x, hd_bf16_to_f32(wv.x & 0xFFFFu), acc);
            acc = fmaf(x0.y, hd_bf16_to_f32(wv.x >> 16u), acc);
            acc = fmaf(x0.z, hd_bf16_to_f32(wv.y & 0xFFFFu), acc);
            acc = fmaf(x0.w, hd_bf16_to_f32(wv.y >> 16u), acc);
            acc = fmaf(x1.x, hd_bf16_to_f32(wv.z & 0xFFFFu), acc);
            acc = fmaf(x1.y, hd_bf16_to_f32(wv.z >> 16u), acc);
            acc = fmaf(x1.z, hd_bf16_to_f32(wv.w & 0xFFFFu), acc);
            acc = fmaf(x1.w, hd_bf16_to_f32(wv.w >> 16u), acc);
        }
    }
    float v = hd_wave_sum(acc);
    if (lane == 0u) Out[n] = v;
}

/* Wave32 WMMA BM=16, BN=64, BK=64 BF16 GEMM (M=2..16: Router + DFlash2!) */
__global__ void __launch_bounds__(128) k_flint_hip_bf16_m16_wmma(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 64, BK = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];

    h_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        /* Load smA[16][64]: 256 float4 -> 2 iters */
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (r < M) {
                float4 v = *(const float4 *)(X + (size_t)r * K + k0 + c);
                smA[r][c + 0u] = hd_f32_to_bf16(v.x);
                smA[r][c + 1u] = hd_f32_to_bf16(v.y);
                smA[r][c + 2u] = hd_f32_to_bf16(v.z);
                smA[r][c + 3u] = hd_f32_to_bf16(v.w);
            } else {
                smA[r][c + 0u] = hd_f32_to_bf16(0.0f);
                smA[r][c + 1u] = hd_f32_to_bf16(0.0f);
                smA[r][c + 2u] = hd_f32_to_bf16(0.0f);
                smA[r][c + 3u] = hd_f32_to_bf16(0.0f);
            }
        }
        /* Load smW[64][64]: 512 uint4 (8 bf16) -> 4 iters */
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c8 = (tid & 7u) << 3u;
            const uint32_t gr = bn + r;
            *(uint4 *)&smW[r][c8] = (gr < N)
                ? *(const uint4 *)(W_bf16 + (size_t)gr * K + k0 + c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t n_local = wave * 16u + lane16;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            h_bf16x16 a_frag = *(const h_bf16x16 *)&smA[lane16][k_sub];
            h_bf16x16 b_frag = *(const h_bf16x16 *)&smW[n_local][k_sub];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc);
        }
        __syncthreads();
    }

    const uint32_t col = bn + wave * 16u + lane16;
    if (col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row = (uint32_t)(2 * i) + half_w;
            if (row < M) Out[(size_t)row * N + col] = acc[i];
        }
    }
}

/* Wave32 WMMA BM=64, BN=64, BK=64 BF16 Prefill GEMM (M > 16) */
__global__ void __launch_bounds__(128) k_flint_hip_bf16_gemm_wmma(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 64;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 32u;
    const uint32_t wave_n = (wave & 1u) * 32u;

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];

    h_f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (bm + r < M) {
                float4 v = *(const float4 *)(X + (size_t)(bm + r) * K + k0 + c);
                smA[r][c + 0u] = hd_f32_to_bf16(v.x);
                smA[r][c + 1u] = hd_f32_to_bf16(v.y);
                smA[r][c + 2u] = hd_f32_to_bf16(v.z);
                smA[r][c + 3u] = hd_f32_to_bf16(v.w);
            } else {
                smA[r][c + 0u] = hd_f32_to_bf16(0.0f);
                smA[r][c + 1u] = hd_f32_to_bf16(0.0f);
                smA[r][c + 2u] = hd_f32_to_bf16(0.0f);
                smA[r][c + 3u] = hd_f32_to_bf16(0.0f);
            }
        }
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c8 = (tid & 7u) << 3u;
            const uint32_t gr = bn + r;
            *(uint4 *)&smW[r][c8] = (gr < N)
                ? *(const uint4 *)(W_bf16 + (size_t)gr * K + k0 + c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            h_bf16x16 a_frag[2], b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) a_frag[mi] = *(const h_bf16x16 *)&smA[wave_m + mi * 16u + lane16][k_sub];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_frag[ni] = *(const h_bf16x16 *)&smW[wave_n + ni * 16u + lane16][k_sub];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) Out[(size_t)row * N + col] = acc[mi][ni][i];
            }
        }
    }
}

/* =========================================================================
 * 1B. Peak-Bandwidth 4-Lanes/Group Coalesced Q6_g64 & Q4_g64 M=1 Decode
 *     (100% Wave32 utilization for ALL K >= 512, 0 byte-strided loads!)
 * ========================================================================= */

__device__ __forceinline__ float hd_dot16_q4_u2(const float4 *xp, uint2 pk, uint32_t sb) {
    const float sc = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
    const float bi = hd_f16_to_f32((uint16_t)(sb >> 16u));
    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float2 p0 = hd_unpack_q4_pair_0x6400(pk.x & 0xFFu);
    float2 p1 = hd_unpack_q4_pair_0x6400((pk.x >> 8u) & 0xFFu);
    float2 p2 = hd_unpack_q4_pair_0x6400((pk.x >> 16u) & 0xFFu);
    float2 p3 = hd_unpack_q4_pair_0x6400(pk.x >> 24u);
    float2 p4 = hd_unpack_q4_pair_0x6400(pk.y & 0xFFu);
    float2 p5 = hd_unpack_q4_pair_0x6400((pk.y >> 8u) & 0xFFu);
    float2 p6 = hd_unpack_q4_pair_0x6400((pk.y >> 16u) & 0xFFu);
    float2 p7 = hd_unpack_q4_pair_0x6400(pk.y >> 24u);
    float dq = 0.0f;
    dq = fmaf(x0.x, p0.x, dq); dq = fmaf(x0.y, p0.y, dq); dq = fmaf(x0.z, p1.x, dq); dq = fmaf(x0.w, p1.y, dq);
    dq = fmaf(x1.x, p2.x, dq); dq = fmaf(x1.y, p2.y, dq); dq = fmaf(x1.z, p3.x, dq); dq = fmaf(x1.w, p3.y, dq);
    dq = fmaf(x2.x, p4.x, dq); dq = fmaf(x2.y, p4.y, dq); dq = fmaf(x2.z, p5.x, dq); dq = fmaf(x2.w, p5.y, dq);
    dq = fmaf(x3.x, p6.x, dq); dq = fmaf(x3.y, p6.y, dq); dq = fmaf(x3.z, p7.x, dq); dq = fmaf(x3.w, p7.y, dq);
    float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
             + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
    return fmaf(sc, dq, bi * sx);
}

/* R2-3c: 2-rows/wave + 1-ahead prefetched Q6_g64 M=1 Decode (0-ULP exact match with q6_decode_m<1>!) */
__global__ void __launch_bounds__(128) k_flint_hip_q6_decode_m1_2row(
    const float    *__restrict__ X,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * 4u + wave) * 2u;
    if (n0 >= N) return;
    const uint32_t n1   = n0 + 1u;
    const bool has1     = (n1 < N);

    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = lane >> 2u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_u32    = (size_t)(K >> 4u) * 3u;
    const uint32_t *w0_u32  = (const uint32_t *)W_codes + (size_t)n0 * row_u32;
    const uint32_t *s0_row  = W_sb + (size_t)n0 * n_groups;
    const uint32_t *w1_u32  = (const uint32_t *)W_codes + (size_t)n1 * row_u32;
    const uint32_t *s1_row  = W_sb + (size_t)n1 * n_groups;

    float acc0 = 0.0f, acc1 = 0.0f;

    /* Prefetch group 0 */
    uint32_t u00 = 0u, u01 = 0u, u02 = 0u, sb0 = 0u;
    uint32_t u10 = 0u, u11 = 0u, u12 = 0u, sb1 = 0u;
    if (g_lane < n_groups) {
        const uint32_t *wp0 = w0_u32 + (size_t)g_lane * 12u + sub * 3u;
        u00 = wp0[0]; u01 = wp0[1]; u02 = wp0[2]; sb0 = s0_row[g_lane];
        if (has1) {
            const uint32_t *wp1 = w1_u32 + (size_t)g_lane * 12u + sub * 3u;
            u10 = wp1[0]; u11 = wp1[1]; u12 = wp1[2]; sb1 = s1_row[g_lane];
        }
    }

    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        const uint32_t ngrp = grp + 8u;
        uint32_t nu00 = 0u, nu01 = 0u, nu02 = 0u, nsb0 = 0u;
        uint32_t nu10 = 0u, nu11 = 0u, nu12 = 0u, nsb1 = 0u;
        if (ngrp < n_groups) {
            const uint32_t *wp0 = w0_u32 + (size_t)ngrp * 12u + sub * 3u;
            nu00 = wp0[0]; nu01 = wp0[1]; nu02 = wp0[2]; nsb0 = s0_row[ngrp];
            if (has1) {
                const uint32_t *wp1 = w1_u32 + (size_t)ngrp * 12u + sub * 3u;
                nu10 = wp1[0]; nu11 = wp1[1]; nu12 = wp1[2]; nsb1 = s1_row[ngrp];
            }
        }
        if (grp < n_groups) {
            const uint32_t k_off = (grp << 6u) + (sub << 4u);
            const float4 *xp = (const float4 *)(X + k_off);
            float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                     + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
            {
                const float sc = hd_f16_to_f32((uint16_t)(sb0 & 0xFFFFu));
                const float bi = hd_f16_to_f32((uint16_t)(sb0 >> 16u));
                const uint32_t b0 = u00 & 0xFFFFFFu;
                const uint32_t b1 = (u00 >> 24u) | ((u01 & 0xFFFFu) << 8u);
                const uint32_t b2 = (u01 >> 16u) | ((u02 & 0xFFu) << 16u);
                const uint32_t b3 = u02 >> 8u;
                float dq = 0.0f;
                dq = fmaf(x0.x, (float)(b0 & 63u), dq); dq = fmaf(x0.y, (float)((b0 >> 6u) & 63u), dq);
                dq = fmaf(x0.z, (float)((b0 >> 12u) & 63u), dq); dq = fmaf(x0.w, (float)((b0 >> 18u) & 63u), dq);
                dq = fmaf(x1.x, (float)(b1 & 63u), dq); dq = fmaf(x1.y, (float)((b1 >> 6u) & 63u), dq);
                dq = fmaf(x1.z, (float)((b1 >> 12u) & 63u), dq); dq = fmaf(x1.w, (float)((b1 >> 18u) & 63u), dq);
                dq = fmaf(x2.x, (float)(b2 & 63u), dq); dq = fmaf(x2.y, (float)((b2 >> 6u) & 63u), dq);
                dq = fmaf(x2.z, (float)((b2 >> 12u) & 63u), dq); dq = fmaf(x2.w, (float)((b2 >> 18u) & 63u), dq);
                dq = fmaf(x3.x, (float)(b3 & 63u), dq); dq = fmaf(x3.y, (float)((b3 >> 6u) & 63u), dq);
                dq = fmaf(x3.z, (float)((b3 >> 12u) & 63u), dq); dq = fmaf(x3.w, (float)((b3 >> 18u) & 63u), dq);
                acc0 += fmaf(sc, dq, bi * sx);
            }
            if (has1) {
                const float sc = hd_f16_to_f32((uint16_t)(sb1 & 0xFFFFu));
                const float bi = hd_f16_to_f32((uint16_t)(sb1 >> 16u));
                const uint32_t b0 = u10 & 0xFFFFFFu;
                const uint32_t b1 = (u10 >> 24u) | ((u11 & 0xFFFFu) << 8u);
                const uint32_t b2 = (u11 >> 16u) | ((u12 & 0xFFu) << 16u);
                const uint32_t b3 = u12 >> 8u;
                float dq = 0.0f;
                dq = fmaf(x0.x, (float)(b0 & 63u), dq); dq = fmaf(x0.y, (float)((b0 >> 6u) & 63u), dq);
                dq = fmaf(x0.z, (float)((b0 >> 12u) & 63u), dq); dq = fmaf(x0.w, (float)((b0 >> 18u) & 63u), dq);
                dq = fmaf(x1.x, (float)(b1 & 63u), dq); dq = fmaf(x1.y, (float)((b1 >> 6u) & 63u), dq);
                dq = fmaf(x1.z, (float)((b1 >> 12u) & 63u), dq); dq = fmaf(x1.w, (float)((b1 >> 18u) & 63u), dq);
                dq = fmaf(x2.x, (float)(b2 & 63u), dq); dq = fmaf(x2.y, (float)((b2 >> 6u) & 63u), dq);
                dq = fmaf(x2.z, (float)((b2 >> 12u) & 63u), dq); dq = fmaf(x2.w, (float)((b2 >> 18u) & 63u), dq);
                dq = fmaf(x3.x, (float)(b3 & 63u), dq); dq = fmaf(x3.y, (float)((b3 >> 6u) & 63u), dq);
                dq = fmaf(x3.z, (float)((b3 >> 12u) & 63u), dq); dq = fmaf(x3.w, (float)((b3 >> 18u) & 63u), dq);
                acc1 += fmaf(sc, dq, bi * sx);
            }
        }
        u00 = nu00; u01 = nu01; u02 = nu02; sb0 = nsb0;
        u10 = nu10; u11 = nu11; u12 = nu12; sb1 = nsb1;
    }
    float v0 = hd_wave_sum(acc0);
    if (lane == 0u) Out[n0] = v0;
    if (has1) {
        float v1 = hd_wave_sum(acc1);
        if (lane == 0u) Out[n1] = v1;
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_flint_hip_q6_decode_m(
    const float    *__restrict__ X,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t sub      = lane & 3u;  /* 0..3 -> 16 weights = 12 bytes */
    const uint32_t g_lane   = lane >> 2u; /* 0..7 -> 8 groups per wave step */
    const uint32_t n_groups = K >> 6u;
    const uint32_t *w_u32   = (const uint32_t *)(W_codes + (size_t)n * (size_t)(K >> 2u) * 3u);
    const uint32_t *s_row   = W_sb + (size_t)n * n_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        if (grp < n_groups) {
            const uint32_t sb = s_row[grp];
            const float sc = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            const float bi = hd_f16_to_f32((uint16_t)(sb >> 16u));
            const uint32_t *wp = w_u32 + (size_t)grp * 12u + sub * 3u;
            const uint32_t u0 = wp[0], u1 = wp[1], u2 = wp[2];
            const uint32_t b0 = u0 & 0xFFFFFFu;
            const uint32_t b1 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
            const uint32_t b2 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
            const uint32_t b3 = u2 >> 8u;

            const uint32_t k_off = (grp << 6u) + (sub << 4u);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const float4 *xp = (const float4 *)(X + (size_t)m * K + k_off);
                    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    float dq = 0.0f;
                    dq = fmaf(x0.x, (float)(b0 & 63u), dq); dq = fmaf(x0.y, (float)((b0 >> 6u) & 63u), dq);
                    dq = fmaf(x0.z, (float)((b0 >> 12u) & 63u), dq); dq = fmaf(x0.w, (float)((b0 >> 18u) & 63u), dq);
                    dq = fmaf(x1.x, (float)(b1 & 63u), dq); dq = fmaf(x1.y, (float)((b1 >> 6u) & 63u), dq);
                    dq = fmaf(x1.z, (float)((b1 >> 12u) & 63u), dq); dq = fmaf(x1.w, (float)((b1 >> 18u) & 63u), dq);
                    dq = fmaf(x2.x, (float)(b2 & 63u), dq); dq = fmaf(x2.y, (float)((b2 >> 6u) & 63u), dq);
                    dq = fmaf(x2.z, (float)((b2 >> 12u) & 63u), dq); dq = fmaf(x2.w, (float)((b2 >> 18u) & 63u), dq);
                    dq = fmaf(x3.x, (float)(b3 & 63u), dq); dq = fmaf(x3.y, (float)((b3 >> 6u) & 63u), dq);
                    dq = fmaf(x3.z, (float)((b3 >> 12u) & 63u), dq); dq = fmaf(x3.w, (float)((b3 >> 18u) & 63u), dq);
                    float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                             + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
                    acc[m] += fmaf(sc, dq, bi * sx);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = hd_wave_sum(acc[m]);
            if (lane == 0u) Out[(size_t)m * N + n] = v;
        }
    }
}

__global__ void __launch_bounds__(128) k_flint_hip_q4_decode_m1(
    const float    *__restrict__ X,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = lane >> 2u;
    const uint32_t n_groups = K >> 6u;
    const uint2    *w_u2    = (const uint2 *)(W_codes + (size_t)n * (K >> 1u));
    const uint32_t *s_row   = W_sb + (size_t)n * n_groups;

    float acc = 0.0f;
    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        if (grp < n_groups) {
            const uint2 pk = w_u2[(size_t)grp * 4u + sub];
            acc += hd_dot16_q4_u2((const float4 *)(X + (grp << 6u) + (sub << 4u)), pk, s_row[grp]);
        }
    }
    float v = hd_wave_sum(acc);
    if (lane == 0u) Out[n] = v;
}

/* Wave32 WMMA BM=16, BN=64, BK=64 Q6_g64 GEMM (for M=2..16: c=4 & DFlash2 verify/lm_head!) */
__global__ void __launch_bounds__(128) k_flint_hip_q6_m16_wmma(
    const float    *__restrict__ X,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 64, BK = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_u32 = (size_t)(K >> 4u) * 3u;

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];
    __shared__ float  smSumX[BM];
    __shared__ float  smSc[BN];
    __shared__ float  smBi[BN];

    h_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t n_local = wave * 16u + lane16;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t k0 = g << 6u;
        {
            const uint32_t r = tid >> 3u;
            const uint32_t c8 = (tid & 7u) << 3u;
            float ps = 0.0f;
            if (r < M) {
                const float4 *xp = (const float4 *)(X + (size_t)r * K + k0 + c8);
                float4 v0 = xp[0], v1 = xp[1];
                smA[r][c8 + 0] = hd_f32_to_bf16(v0.x); smA[r][c8 + 1] = hd_f32_to_bf16(v0.y);
                smA[r][c8 + 2] = hd_f32_to_bf16(v0.z); smA[r][c8 + 3] = hd_f32_to_bf16(v0.w);
                smA[r][c8 + 4] = hd_f32_to_bf16(v1.x); smA[r][c8 + 5] = hd_f32_to_bf16(v1.y);
                smA[r][c8 + 6] = hd_f32_to_bf16(v1.z); smA[r][c8 + 7] = hd_f32_to_bf16(v1.w);
                ps = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) smA[r][c8 + i] = hd_f32_to_bf16(0.0f);
            }
            ps += __shfl_xor(ps, 4, 32);
            ps += __shfl_xor(ps, 2, 32);
            ps += __shfl_xor(ps, 1, 32);
            if ((tid & 7u) == 0u) smSumX[r] = ps;
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            uint32_t sb = (gr < N) ? W_sb[(size_t)gr * n_groups + g] : 0u;
            smSc[tid] = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            smBi[tid] = hd_f16_to_f32((uint16_t)(sb >> 16u));
        }
        /* Unpack smW[64][64] Q6_g64: 2 threads per row -> each handles 32 weights (6 uint32 = 24 bytes)! */
        {
            const uint32_t r = tid >> 1u;
            const uint32_t half_c = (tid & 1u) * 32u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint32_t *wp = (const uint32_t *)W_codes + (size_t)gr * row_u32 + (size_t)g * 12u + (tid & 1u) * 6u;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t u0 = wp[h * 3 + 0], u1 = wp[h * 3 + 1], u2 = wp[h * 3 + 2];
                    const uint32_t b0 = u0 & 0xFFFFFFu;
                    const uint32_t b1 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
                    const uint32_t b2 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
                    const uint32_t b3 = u2 >> 8u;
                    const uint32_t base_c = half_c + h * 16u;
                    smW[r][base_c + 0]  = hd_f32_to_bf16((float)(b0 & 63u));
                    smW[r][base_c + 1]  = hd_f32_to_bf16((float)((b0 >> 6u) & 63u));
                    smW[r][base_c + 2]  = hd_f32_to_bf16((float)((b0 >> 12u) & 63u));
                    smW[r][base_c + 3]  = hd_f32_to_bf16((float)((b0 >> 18u) & 63u));
                    smW[r][base_c + 4]  = hd_f32_to_bf16((float)(b1 & 63u));
                    smW[r][base_c + 5]  = hd_f32_to_bf16((float)((b1 >> 6u) & 63u));
                    smW[r][base_c + 6]  = hd_f32_to_bf16((float)((b1 >> 12u) & 63u));
                    smW[r][base_c + 7]  = hd_f32_to_bf16((float)((b1 >> 18u) & 63u));
                    smW[r][base_c + 8]  = hd_f32_to_bf16((float)(b2 & 63u));
                    smW[r][base_c + 9]  = hd_f32_to_bf16((float)((b2 >> 6u) & 63u));
                    smW[r][base_c + 10] = hd_f32_to_bf16((float)((b2 >> 12u) & 63u));
                    smW[r][base_c + 11] = hd_f32_to_bf16((float)((b2 >> 18u) & 63u));
                    smW[r][base_c + 12] = hd_f32_to_bf16((float)(b3 & 63u));
                    smW[r][base_c + 13] = hd_f32_to_bf16((float)((b3 >> 6u) & 63u));
                    smW[r][base_c + 14] = hd_f32_to_bf16((float)((b3 >> 12u) & 63u));
                    smW[r][base_c + 15] = hd_f32_to_bf16((float)((b3 >> 18u) & 63u));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smW[r][half_c + i] = hd_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        h_f32x8 gq = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            h_bf16x16 af = *(const h_bf16x16 *)&smA[lane16][ks * 16u];
            h_bf16x16 bf = *(const h_bf16x16 *)&smW[n_local][ks * 16u];
            gq = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, gq);
        }
        const float sc = smSc[n_local], bi = smBi[n_local];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += fmaf(sc, gq[i], bi * smSumX[(uint32_t)(2 * i) + half_w]);
        }
        __syncthreads();
    }

    const uint32_t col = bn + n_local;
    if (col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row = (uint32_t)(2 * i) + half_w;
            if (row < M) Out[(size_t)row * N + col] = acc[i];
        }
    }
}

/* =========================================================================
 * 1C. R2-3c Wave32 iu8 WMMA Prefill for Q6_g64 (BM=64, BN=64, BK=64)
 *     - Double-buffered smA_i8[2][64][64] (1 __syncthreads per K=64 group!)
 *     - Wave-register Q6 unpack + __shfl_xor(16) exchange (ZERO smW LDS!)
 *     - Native v_wmma_i32_16x16x16_iu8_w32 (2x BF16 WMMA throughput!)
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_flint_hip_q6_prefill_iu8_wmma(
    const float    *__restrict__ X,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 32u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_u32 = (size_t)(K >> 4u) * 3u;

    __shared__ int8_t smA[2][BM][64];
    __shared__ float  smASc[2][BM];
    __shared__ float  smSumX[2][BM];

    h_f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t ar = tid >> 1u;
    const uint32_t ahc = (tid & 1u) * 32u;
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;
    const uint32_t *w_base0 = (const uint32_t *)W_codes + (size_t)gr0 * row_u32;
    const uint32_t *w_base1 = (const uint32_t *)W_codes + (size_t)gr1 * row_u32;
    const uint32_t *s_base0 = W_sb + (size_t)gr0 * n_groups;
    const uint32_t *s_base1 = W_sb + (size_t)gr1 * n_groups;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t k0 = g << 6u;

        /* 1. Cooperative load + per-group-64 int8 quantization into smA[buf] */
        float4 xv[8];
        float psum = 0.0f, pmax = 0.0f;
        if (bm + ar < M) {
            const float4 *xp = (const float4 *)(X + (size_t)(bm + ar) * K + k0 + ahc);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 v = xp[i];
                xv[i] = v;
                psum += (v.x + v.y) + (v.z + v.w);
                pmax = fmaxf(pmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        float rsum = psum + __shfl_xor(psum, 1, 32);
        float rmax = fmaxf(pmax, __shfl_xor(pmax, 1, 32));
        float asc = rmax * (1.0f / 127.0f);
        float inv_sc = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
        if ((tid & 1u) == 0u) {
            smASc[buf][ar] = asc;
            smSumX[buf][ar] = rsum;
        }
        uint32_t *smA_u32 = (uint32_t *)&smA[buf][ar][ahc];
        #pragma unroll
        for (int i = 0; i < 8; ++i) smA_u32[i] = hd_quant_f4_to_i8x4(xv[i], inv_sc);

        /* Prefetch wave's Q6 weights (6 uint32/lane) while barrier drains */
        uint32_t w0_h[6], w1_h[6];
        uint32_t sb0 = 0u, sb1 = 0u;
        if (gr0 < N) {
            const uint32_t *wp = w_base0 + (size_t)g * 12u + half_w * 6u;
            #pragma unroll
            for (int i = 0; i < 6; ++i) w0_h[i] = wp[i];
            sb0 = s_base0[g];
        } else {
            #pragma unroll
            for (int i = 0; i < 6; ++i) w0_h[i] = 0u;
        }
        if (gr1 < N) {
            const uint32_t *wp = w_base1 + (size_t)g * 12u + half_w * 6u;
            #pragma unroll
            for (int i = 0; i < 6; ++i) w1_h[i] = wp[i];
            sb1 = s_base1[g];
        } else {
            #pragma unroll
            for (int i = 0; i < 6; ++i) w1_h[i] = 0u;
        }
        __syncthreads();

        /* Exchange K halves across lane ^ 16 -> full 12 uint32 (64 weights) per lane in VGPRs! */
        uint32_t w0_k[12], w1_k[12];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            uint32_t o0 = __shfl_xor(w0_h[i], 16, 32);
            uint32_t o1 = __shfl_xor(w1_h[i], 16, 32);
            w0_k[i]     = (half_w == 0u) ? w0_h[i] : o0;
            w0_k[i + 6] = (half_w == 0u) ? o0 : w0_h[i];
            w1_k[i]     = (half_w == 0u) ? w1_h[i] : o1;
            w1_k[i + 6] = (half_w == 0u) ? o1 : w1_h[i];
        }

        h_i32x8 iq[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                iq[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = (uint32_t)ks * 16u;
            h_i32x4 af0, af1;
            {
                uint4 v0 = *(const uint4 *)&smA[buf][wave_m + lane16][k_sub];
                uint4 v1 = *(const uint4 *)&smA[buf][wave_m + 16u + lane16][k_sub];
                af0 = {(int)v0.x, (int)v0.y, (int)v0.z, (int)v0.w};
                af1 = {(int)v1.x, (int)v1.y, (int)v1.z, (int)v1.w};
            }
            h_i32x4 bf0 = hd_unpack_q6_u3_to_i8x16(w0_k[ks * 3 + 0], w0_k[ks * 3 + 1], w0_k[ks * 3 + 2]);
            h_i32x4 bf1 = hd_unpack_q6_u3_to_i8x16(w1_k[ks * 3 + 0], w1_k[ks * 3 + 1], w1_k[ks * 3 + 2]);
            iq[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq[0][0], false);
            iq[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq[0][1], false);
            iq[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq[1][0], false);
            iq[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq[1][1], false);
        }

        const float sc0 = hd_f16_to_f32((uint16_t)(sb0 & 0xFFFFu));
        const float bi0 = hd_f16_to_f32((uint16_t)(sb0 >> 16u));
        const float sc1 = hd_f16_to_f32((uint16_t)(sb1 & 0xFFFFu));
        const float bi1 = hd_f16_to_f32((uint16_t)(sb1 >> 16u));
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml = wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                const float a_sc = smASc[buf][ml];
                const float sx   = smSumX[buf][ml];
                acc[mi][0][i] += fmaf(sc0 * a_sc, (float)iq[mi][0][i], bi0 * sx);
                acc[mi][1][i] += fmaf(sc1 * a_sc, (float)iq[mi][1][i], bi1 * sx);
            }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + (uint32_t)ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) Out[(size_t)row * N + col] = acc[mi][ni][i];
            }
        }
    }
}

/* =========================================================================
 * 1D. SiOQ v0.8 Hoisted Per-64 int8 Activation Quantization + Hoisted Q6 iu8 WMMA
 *     - Eliminates N/64 redundant FP32 loads & quantization inside K-loop!
 *     - Reads 1B/elem Xi8 via pure uint4 copies + XOR bank-conflict-free smA!
 * ========================================================================= */

__global__ void __launch_bounds__(256) k_flint_hip_quant_x_i8_g64(
    const float *__restrict__ X,
    int8_t      *__restrict__ X_i8,
    float       *__restrict__ X_sc,
    float       *__restrict__ X_sum,
    uint32_t M, uint32_t K) {
    const uint32_t n_groups = K >> 6u;
    const uint32_t g_idx = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t row   = blockIdx.y;
    const uint32_t lane  = threadIdx.x & 31u;
    if (row >= M || g_idx >= n_groups) return;

    const float2 v = *(const float2 *)(X + (size_t)row * K + (size_t)g_idx * 64u + lane * 2u);
    float sum = v.x + v.y;
    float amax = fmaxf(fabsf(v.x), fabsf(v.y));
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
    if (lane == 0u) {
        const size_t sidx = (size_t)row * n_groups + g_idx;
        X_sc[sidx]  = amax * (1.0f / 127.0f);
        X_sum[sidx] = sum;
    }
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv_sc)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv_sc)));
    int8_t *dst = X_i8 + (size_t)row * K + (size_t)g_idx * 64u + lane * 2u;
    dst[0] = (int8_t)q0;
    dst[1] = (int8_t)q1;
}

__global__ void __launch_bounds__(256) k_flint_hip_gather_quant_i8(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    int8_t        *__restrict__ XS_i8,
    float         *__restrict__ XS_sc,
    float         *__restrict__ XS_sum,
    uint32_t slots, uint32_t K, uint32_t topk) {
    const uint32_t n_groups = K >> 6u;
    const uint32_t g_idx = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t s_row = blockIdx.y;
    const uint32_t lane  = threadIdx.x & 31u;
    if (s_row >= slots || g_idx >= n_groups) return;

    const uint32_t src_tok = (uint32_t)order[s_row] / topk;
    const float2 v = *(const float2 *)(X + (size_t)src_tok * K + (size_t)g_idx * 64u + lane * 2u);
    float sum = v.x + v.y;
    float amax = fmaxf(fabsf(v.x), fabsf(v.y));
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
    if (lane == 0u) {
        const size_t sidx = (size_t)s_row * n_groups + g_idx;
        XS_sc[sidx]  = amax * (1.0f / 127.0f);
        XS_sum[sidx] = sum;
    }
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv_sc)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv_sc)));
    int8_t *dst = XS_i8 + (size_t)s_row * K + (size_t)g_idx * 64u + lane * 2u;
    dst[0] = (int8_t)q0;
    dst[1] = (int8_t)q1;
}

__global__ void __launch_bounds__(128) k_flint_hip_q6_prefill_hoisted_iu8_wmma(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const float    *__restrict__ X_sum,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 32u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_u32 = (size_t)(K >> 4u) * 3u;

    __shared__ __attribute__((aligned(16))) int8_t smA[2][BM][64];
    __shared__ float smASc[2][BM];
    __shared__ float smSumX[2][BM];

    h_f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t ar = tid >> 1u;
    const uint32_t ah = tid & 1u;
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;
    const uint32_t *w_base0 = (const uint32_t *)W_codes + (size_t)gr0 * row_u32;
    const uint32_t *w_base1 = (const uint32_t *)W_codes + (size_t)gr1 * row_u32;
    const uint32_t *s_base0 = W_sb + (size_t)gr0 * n_groups;
    const uint32_t *s_base1 = W_sb + (size_t)gr1 * n_groups;
    const uint32_t swiz_row = lane16 & 3u;
    const bool xlive = (bm + ar < M);

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t k0 = g << 6u;

        uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = make_uint4(0u, 0u, 0u, 0u);
        if (xlive) {
            const uint4 *xp = (const uint4 *)(X_i8 + (size_t)(bm + ar) * K + k0 + ah * 32u);
            v0 = xp[0]; v1 = xp[1];
            if (ah == 0u) {
                const size_t sidx = (size_t)(bm + ar) * n_groups + g;
                smASc[buf][ar]  = X_sc[sidx];
                smSumX[buf][ar] = X_sum[sidx];
            }
        } else if (ah == 0u) {
            smASc[buf][ar] = 0.0f;
            smSumX[buf][ar] = 0.0f;
        }
        *(uint4 *)&smA[buf][ar][((ah * 2u + 0u) ^ (ar & 3u)) << 4u] = v0;
        *(uint4 *)&smA[buf][ar][((ah * 2u + 1u) ^ (ar & 3u)) << 4u] = v1;

        uint32_t w0_h[6], w1_h[6];
        uint32_t sb0 = 0u, sb1 = 0u;
        if (gr0 < N) {
            const uint32_t *wp = w_base0 + (size_t)g * 12u + half_w * 6u;
            #pragma unroll
            for (int i = 0; i < 6; ++i) w0_h[i] = wp[i];
            sb0 = s_base0[g];
        } else {
            #pragma unroll
            for (int i = 0; i < 6; ++i) w0_h[i] = 0u;
        }
        if (gr1 < N) {
            const uint32_t *wp = w_base1 + (size_t)g * 12u + half_w * 6u;
            #pragma unroll
            for (int i = 0; i < 6; ++i) w1_h[i] = wp[i];
            sb1 = s_base1[g];
        } else {
            #pragma unroll
            for (int i = 0; i < 6; ++i) w1_h[i] = 0u;
        }
        __syncthreads();

        uint32_t w0_k[12], w1_k[12];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            uint32_t o0 = __shfl_xor(w0_h[i], 16, 32);
            uint32_t o1 = __shfl_xor(w1_h[i], 16, 32);
            w0_k[i]     = (half_w == 0u) ? w0_h[i] : o0;
            w0_k[i + 6] = (half_w == 0u) ? o0 : w0_h[i];
            w1_k[i]     = (half_w == 0u) ? w1_h[i] : o1;
            w1_k[i + 6] = (half_w == 0u) ? o1 : w1_h[i];
        }

        h_i32x8 iq[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                iq[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t swiz = ((uint32_t)ks ^ swiz_row) << 4u;
            uint4 a0 = *(const uint4 *)&smA[buf][wave_m + lane16][swiz];
            uint4 a1 = *(const uint4 *)&smA[buf][wave_m + 16u + lane16][swiz];
            h_i32x4 af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
            h_i32x4 af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
            h_i32x4 bf0 = hd_unpack_q6_u3_to_i8x16(w0_k[ks * 3 + 0], w0_k[ks * 3 + 1], w0_k[ks * 3 + 2]);
            h_i32x4 bf1 = hd_unpack_q6_u3_to_i8x16(w1_k[ks * 3 + 0], w1_k[ks * 3 + 1], w1_k[ks * 3 + 2]);
            iq[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq[0][0], false);
            iq[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq[0][1], false);
            iq[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq[1][0], false);
            iq[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq[1][1], false);
        }

        const float sc0 = hd_f16_to_f32((uint16_t)(sb0 & 0xFFFFu));
        const float bi0 = hd_f16_to_f32((uint16_t)(sb0 >> 16u));
        const float sc1 = hd_f16_to_f32((uint16_t)(sb1 & 0xFFFFu));
        const float bi1 = hd_f16_to_f32((uint16_t)(sb1 >> 16u));
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml = wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                const float a_sc = smASc[buf][ml];
                const float sx   = smSumX[buf][ml];
                acc[mi][0][i] += fmaf(sc0 * a_sc, (float)iq[mi][0][i], bi0 * sx);
                acc[mi][1][i] += fmaf(sc1 * a_sc, (float)iq[mi][1][i], bi1 * sx);
            }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + (uint32_t)ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) Out[(size_t)row * N + col] = acc[mi][ni][i];
            }
        }
    }
}

/* Fast Wave32 iu8 WMMA BM=16, BN=64, BK=64 Q4_g64 GEMM (for DFlash2 B=8 body -> 200+ GB/s!) */
__global__ void __launch_bounds__(128) k_flint_hip_q4_m16_iu8_wmma(
    const float    *__restrict__ X,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_str = K >> 1u;

    __shared__ int8_t smA[2][BM][64];
    __shared__ float  smASc[2][BM];
    __shared__ float  smSumX[2][BM];

    h_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t ar = tid >> 3u;        /* 0..15 */
    const uint32_t ac8 = (tid & 7u) << 3u;/* 0, 8, .., 56 */
    const uint32_t gr = bn + wave * 16u + lane16;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t k0 = g << 6u;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float ps = 0.0f, pm = 0.0f;
        if (ar < M) {
            const float4 *xp = (const float4 *)(X + (size_t)ar * K + k0 + ac8);
            v0 = xp[0]; v1 = xp[1];
            ps = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
            pm = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                       fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
        ps += __shfl_xor(ps, 4, 32); ps += __shfl_xor(ps, 2, 32); ps += __shfl_xor(ps, 1, 32);
        pm = fmaxf(pm, __shfl_xor(pm, 4, 32)); pm = fmaxf(pm, __shfl_xor(pm, 2, 32)); pm = fmaxf(pm, __shfl_xor(pm, 1, 32));
        float asc = pm * (1.0f / 127.0f);
        float inv_sc = (pm > 1e-12f) ? (127.0f / pm) : 0.0f;
        if ((tid & 7u) == 0u) { smASc[buf][ar] = asc; smSumX[buf][ar] = ps; }
        uint32_t *smA_u32 = (uint32_t *)&smA[buf][ar][ac8];
        smA_u32[0] = hd_quant_f4_to_i8x4(v0, inv_sc);
        smA_u32[1] = hd_quant_f4_to_i8x4(v1, inv_sc);

        uint4 w_h = (gr < N) ? *(const uint4 *)(W_codes + (size_t)gr * row_w_str + (k0 >> 1u) + half_w * 16u) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sb = (gr < N) ? W_sb[(size_t)gr * n_groups + g] : 0u;
        __syncthreads();

        uint32_t ox = __shfl_xor(w_h.x, 16, 32), oy = __shfl_xor(w_h.y, 16, 32);
        uint32_t oz = __shfl_xor(w_h.z, 16, 32), ow = __shfl_xor(w_h.w, 16, 32);
        uint32_t words[8] = {
            (half_w == 0u) ? w_h.x : ox, (half_w == 0u) ? w_h.y : oy,
            (half_w == 0u) ? w_h.z : oz, (half_w == 0u) ? w_h.w : ow,
            (half_w == 0u) ? ox : w_h.x, (half_w == 0u) ? oy : w_h.y,
            (half_w == 0u) ? oz : w_h.z, (half_w == 0u) ? ow : w_h.w,
        };
        h_i32x8 iq = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av = *(const uint4 *)&smA[buf][lane16][(uint32_t)ks * 16u];
            h_i32x4 af = {(int)av.x, (int)av.y, (int)av.z, (int)av.w};
            int b0, b1, b2, b3;
            hd_unpack_q4_u32_to_i8x8(words[ks * 2 + 0], b0, b1);
            hd_unpack_q4_u32_to_i8x8(words[ks * 2 + 1], b2, b3);
            h_i32x4 bf = {b0, b1, b2, b3};
            iq = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, iq, false);
        }
        const float sc = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
        const float bi = hd_f16_to_f32((uint16_t)(sb >> 16u));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t ml = (uint32_t)(2 * i) + half_w;
            acc[i] += fmaf(sc * smASc[buf][ml], (float)iq[i], bi * smSumX[buf][ml]);
        }
    }
    if (gr < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row = (uint32_t)(2 * i) + half_w;
            if (row < M) Out[(size_t)row * N + gr] = acc[i];
        }
    }
}

/* Multi-row Q4_g64 wave-register GEMV (register-lean: zero VGPR spills!) */
template <int MAX_M>
__global__ void __launch_bounds__(128) k_flint_hip_q4_decode_m(
    const float    *__restrict__ X,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = lane >> 2u;
    const uint32_t n_groups = K >> 6u;
    const uint2    *w_u2    = (const uint2 *)(W_codes + (size_t)n * (K >> 1u));
    const uint32_t *s_row   = W_sb + (size_t)n * n_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        if (grp < n_groups) {
            const uint2 pk = w_u2[(size_t)grp * 4u + sub];
            const uint32_t sb = s_row[grp];
            const uint32_t k_off = (grp << 6u) + (sub << 4u);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    acc[m] += hd_dot16_q4_u2((const float4 *)(X + (size_t)m * K + k_off), pk, sb);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = hd_wave_sum(acc[m]);
            if (lane == 0u) Out[(size_t)m * N + n] = v;
        }
    }
}

/* =========================================================================
 * 2. Q4_g64 MoE Kernels (M=1 Fused + Prefetch, M=2..8 Bit-Exact Wave-Reg, M>16 iu8 WMMA)
 * ========================================================================= */

__device__ __forceinline__ float hd_dot64_q4_g64(
    const float *x_g, const uint8_t *w_g, uint32_t sb) {
    const float sc = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
    const float bi = hd_f16_to_f32((uint16_t)(sb >> 16u));
    const float4 *xp = (const float4 *)x_g;
    float dot_q = 0.0f, sum_x = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float4 xv = xp[i];
        float2 p0 = hd_unpack_q4_pair_0x6400(w_g[2 * i + 0]);
        float2 p1 = hd_unpack_q4_pair_0x6400(w_g[2 * i + 1]);
        dot_q = fmaf(xv.x, p0.x, dot_q);
        dot_q = fmaf(xv.y, p0.y, dot_q);
        dot_q = fmaf(xv.z, p1.x, dot_q);
        dot_q = fmaf(xv.w, p1.y, dot_q);
        sum_x += (xv.x + xv.y) + (xv.z + xv.w);
    }
    return fmaf(sc, dot_q, bi * sum_x);
}

__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_gate_up_swiglu_m1(
    const float    *__restrict__ X,
    const int32_t  *__restrict__ pick,
    const uint8_t  *__restrict__ Wg_codes,
    const uint32_t *__restrict__ Wg_sb,
    const uint8_t  *__restrict__ Wu_codes,
    const uint32_t *__restrict__ Wu_sb,
    float          *__restrict__ EA,
    uint32_t N, uint32_t K) {
    const uint32_t slot = blockIdx.y;
    const uint32_t e    = (uint32_t)pick[slot];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = lane >> 2u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_off  = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_s_off  = ((size_t)e * N + n) * n_groups;
    const uint2    *wg_u2   = (const uint2 *)(Wg_codes + row_w_off);
    const uint32_t *sg_row  = Wg_sb + row_s_off;
    const uint2    *wu_u2   = (const uint2 *)(Wu_codes + row_w_off);
    const uint32_t *su_row  = Wu_sb + row_s_off;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        if (grp < n_groups) {
            const float4 *xp = (const float4 *)(X + (grp << 6u) + (sub << 4u));
            acc_g += hd_dot16_q4_u2(xp, wg_u2[(size_t)grp * 4u + sub], sg_row[grp]);
            acc_u += hd_dot16_q4_u2(xp, wu_u2[(size_t)grp * 4u + sub], su_row[grp]);
        }
    }
    float gv = hd_wave_sum(acc_g);
    float uv = hd_wave_sum(acc_u);
    if (lane == 0u) {
        EA[(size_t)slot * N + n] = hd_round_bf16((gv * hd_sigmoid(gv)) * uv);
    }
}

__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_down_m1(
    const float    *__restrict__ EA,
    const int32_t  *__restrict__ pick,
    const uint8_t  *__restrict__ Wd_codes,
    const uint32_t *__restrict__ Wd_sb,
    float          *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t slot = blockIdx.y;
    const uint32_t e    = (uint32_t)pick[slot];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = lane >> 2u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_off  = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_s_off  = ((size_t)e * N + n) * n_groups;
    const uint2    *w_u2    = (const uint2 *)(Wd_codes + row_w_off);
    const uint32_t *s_row   = Wd_sb + row_s_off;
    const float *xs = EA + (size_t)slot * K;

    float acc = 0.0f;
    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        if (grp < n_groups) {
            acc += hd_dot16_q4_u2((const float4 *)(xs + (grp << 6u) + (sub << 4u)), w_u2[(size_t)grp * 4u + sub], s_row[grp]);
        }
    }
    float v = hd_wave_sum(acc);
    if (lane == 0u) EY[(size_t)slot * N + n] = v;
}

__global__ void __launch_bounds__(256) k_flint_hip_moe_build_tiles(
    const int32_t *__restrict__ pick,
    int32_t       *__restrict__ offsets,
    int32_t       *__restrict__ order,
    int32_t       *__restrict__ tile_exp,
    int32_t       *__restrict__ tile_start,
    int32_t       *__restrict__ tile_len,
    int32_t       *__restrict__ num_tiles,
    uint32_t slots, uint32_t experts, int32_t tile_bm) {
    __shared__ int32_t counts[256];
    __shared__ int32_t starts[256];
    const uint32_t t = threadIdx.x;
    if (t < 256u) counts[t] = 0;
    __syncthreads();
    for (uint32_t i = t; i < slots; i += 256u) {
        int32_t e = pick[i];
        if ((uint32_t)e < experts) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (t == 0u) {
        int32_t sum = 0, nt = 0;
        for (uint32_t e = 0u; e < experts; ++e) {
            starts[e] = sum;
            offsets[e] = sum;
            int32_t cnt = counts[e];
            for (int32_t off = 0; off < cnt; off += tile_bm) {
                int32_t len = (cnt - off < tile_bm) ? (cnt - off) : tile_bm;
                tile_exp[nt] = (int32_t)e;
                tile_start[nt] = sum + off;
                tile_len[nt] = len;
                ++nt;
            }
            sum += cnt;
        }
        offsets[experts] = sum;
        num_tiles[0] = nt;
    }
    __syncthreads();
    for (uint32_t i = t; i < slots; i += 256u) {
        int32_t e = pick[i];
        if ((uint32_t)e < experts) {
            int32_t pos = atomicAdd(&starts[e], 1);
            order[pos] = (int32_t)i;
        }
    }
}

__global__ void k_flint_hip_gather_rows(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    float         *__restrict__ XS,
    uint32_t slots, uint32_t hidden, uint32_t topk) {
    const uint32_t s = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= slots || c >= hidden) return;
    const uint32_t m = (uint32_t)order[s] / topk;
    XS[(size_t)s * hidden + c] = X[(size_t)m * hidden + c];
}

/* Deduplicated Grouped-Expert Q4_g64 Fused Gate+Up+SwiGLU BM=16 BN=64 BK=64 Wave32 WMMA + r_len==1 fast path */
__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_gu_m16(
    const float    *__restrict__ XS,
    const uint8_t  *__restrict__ Wg_codes,
    const uint32_t *__restrict__ Wg_sb,
    const uint8_t  *__restrict__ Wu_codes,
    const uint32_t *__restrict__ Wu_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    float          *__restrict__ EA,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 16, BN = 64, BK = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t n_groups = K >> 6u;

    const size_t exp_w_off = (size_t)e * N * (K >> 1u);
    const size_t exp_s_off = (size_t)e * N * n_groups;
    const uint8_t  *wg_base = Wg_codes + exp_w_off;
    const uint32_t *sg_base = Wg_sb + exp_s_off;
    const uint8_t  *wu_base = Wu_codes + exp_w_off;
    const uint32_t *su_base = Wu_sb + exp_s_off;

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];
    __shared__ float  smSumX[BM];
    __shared__ float  smSc[BN];
    __shared__ float  smBi[BN];

    if (r_len == 1u) {
        /* 200+ GB/s zero-WMMA 4-lanes/group coalesced uint2 fast path for single-token expert tiles! */
        const float *x_src = XS + (size_t)r_base * K;
        const uint32_t sub = lane & 3u, g_lane = lane >> 2u;
        for (uint32_t rr = 0u; rr < 16u; ++rr) {
            const uint32_t n = bn + rr * 4u + wave;
            if (n >= N) break;
            const uint2    *wg_u2  = (const uint2 *)(wg_base + (size_t)n * (K >> 1u));
            const uint32_t *sg_row = sg_base + (size_t)n * n_groups;
            const uint2    *wu_u2  = (const uint2 *)(wu_base + (size_t)n * (K >> 1u));
            const uint32_t *su_row = su_base + (size_t)n * n_groups;
            float ag = 0.0f, au = 0.0f;
            for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
                const uint32_t grp = g0 + g_lane;
                if (grp < n_groups) {
                    const float4 *xp = (const float4 *)(x_src + (grp << 6u) + (sub << 4u));
                    ag += hd_dot16_q4_u2(xp, wg_u2[(size_t)grp * 4u + sub], sg_row[grp]);
                    au += hd_dot16_q4_u2(xp, wu_u2[(size_t)grp * 4u + sub], su_row[grp]);
                }
            }
            float gv = hd_wave_sum(ag);
            float uv = hd_wave_sum(au);
            if (lane == 0u) EA[(size_t)r_base * N + n] = hd_round_bf16((gv * hd_sigmoid(gv)) * uv);
        }
        return;
    }

    h_f32x8 acc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    h_f32x8 acc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t n_local = wave * 16u + lane16;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t k0 = g << 6u;
        /* Load smA[16][64] & smSumX[16]: 8 threads per row (128/16 = 8), each handles 8 floats! */
        {
            const uint32_t r = tid >> 3u;
            const uint32_t c8 = (tid & 7u) << 3u;
            float ps = 0.0f;
            if (r < r_len) {
                const float4 *xp = (const float4 *)(XS + (size_t)(r_base + r) * K + k0 + c8);
                float4 v0 = xp[0], v1 = xp[1];
                smA[r][c8 + 0] = hd_f32_to_bf16(v0.x); smA[r][c8 + 1] = hd_f32_to_bf16(v0.y);
                smA[r][c8 + 2] = hd_f32_to_bf16(v0.z); smA[r][c8 + 3] = hd_f32_to_bf16(v0.w);
                smA[r][c8 + 4] = hd_f32_to_bf16(v1.x); smA[r][c8 + 5] = hd_f32_to_bf16(v1.y);
                smA[r][c8 + 6] = hd_f32_to_bf16(v1.z); smA[r][c8 + 7] = hd_f32_to_bf16(v1.w);
                ps = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) smA[r][c8 + i] = hd_f32_to_bf16(0.0f);
            }
            ps += __shfl_xor(ps, 4, 32);
            ps += __shfl_xor(ps, 2, 32);
            ps += __shfl_xor(ps, 1, 32);
            if ((tid & 7u) == 0u) smSumX[r] = ps;
        }

        /* Pass 1: Gate */
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            uint32_t sb = (gr < N) ? sg_base[(size_t)gr * n_groups + g] : 0u;
            smSc[tid] = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            smBi[tid] = hd_f16_to_f32((uint16_t)(sb >> 16u));
        }
        {
            const uint32_t r = tid >> 1u;
            const uint32_t hb = (tid & 1u) * 16u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *gp = wg_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + hb;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float2 qp = hd_unpack_q4_pair_0x6400(gp[i]);
                    smW[r][hb * 2u + 2 * i + 0] = hd_f32_to_bf16(qp.x);
                    smW[r][hb * 2u + 2 * i + 1] = hd_f32_to_bf16(qp.y);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smW[r][hb * 2u + i] = hd_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();
        {
            h_f32x8 gq = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                h_bf16x16 af = *(const h_bf16x16 *)&smA[lane16][ks * 16u];
                h_bf16x16 bf = *(const h_bf16x16 *)&smW[n_local][ks * 16u];
                gq = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, gq);
            }
            const float sc = smSc[n_local], bi = smBi[n_local];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_g[i] += fmaf(sc, gq[i], bi * smSumX[(uint32_t)(2 * i) + half_w]);
            }
        }
        __syncthreads();

        /* Pass 2: Up */
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            uint32_t sb = (gr < N) ? su_base[(size_t)gr * n_groups + g] : 0u;
            smSc[tid] = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            smBi[tid] = hd_f16_to_f32((uint16_t)(sb >> 16u));
        }
        {
            const uint32_t r = tid >> 1u;
            const uint32_t hb = (tid & 1u) * 16u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *gp = wu_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + hb;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float2 qp = hd_unpack_q4_pair_0x6400(gp[i]);
                    smW[r][hb * 2u + 2 * i + 0] = hd_f32_to_bf16(qp.x);
                    smW[r][hb * 2u + 2 * i + 1] = hd_f32_to_bf16(qp.y);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smW[r][hb * 2u + i] = hd_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();
        {
            h_f32x8 gq = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                h_bf16x16 af = *(const h_bf16x16 *)&smA[lane16][ks * 16u];
                h_bf16x16 bf = *(const h_bf16x16 *)&smW[n_local][ks * 16u];
                gq = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, gq);
            }
            const float sc = smSc[n_local], bi = smBi[n_local];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc_u[i] += fmaf(sc, gq[i], bi * smSumX[(uint32_t)(2 * i) + half_w]);
            }
        }
        __syncthreads();
    }

    const uint32_t col = bn + n_local;
    if (col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r = (uint32_t)(2 * i) + half_w;
            if (r < r_len) {
                float gv = acc_g[i];
                EA[(size_t)(r_base + r) * N + col] = hd_round_bf16((gv * hd_sigmoid(gv)) * acc_u[i]);
            }
        }
    }
}

/* Deduplicated Grouped-Expert Q4_g64 Down BM=16 BN=64 BK=64 Wave32 WMMA + r_len==1 fast path */
__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_down_m16(
    const float    *__restrict__ EA,
    const uint8_t  *__restrict__ Wd_codes,
    const uint32_t *__restrict__ Wd_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    const int32_t  *__restrict__ scatter_order,
    float          *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 16, BN = 64, BK = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t n_groups = K >> 6u;

    const uint8_t  *w_base = Wd_codes + (size_t)e * N * (K >> 1u);
    const uint32_t *s_base = Wd_sb + (size_t)e * N * n_groups;

    if (r_len == 1u) {
        const float *x_src = EA + (size_t)r_base * K;
        const uint32_t dst0 = (uint32_t)scatter_order[r_base];
        const uint32_t sub = lane & 3u, g_lane = lane >> 2u;
        for (uint32_t rr = 0u; rr < 16u; ++rr) {
            const uint32_t n = bn + rr * 4u + wave;
            if (n >= N) break;
            const uint2    *w_u2  = (const uint2 *)(w_base + (size_t)n * (K >> 1u));
            const uint32_t *s_row = s_base + (size_t)n * n_groups;
            float acc = 0.0f;
            for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
                const uint32_t grp = g0 + g_lane;
                if (grp < n_groups) {
                    acc += hd_dot16_q4_u2((const float4 *)(x_src + (grp << 6u) + (sub << 4u)), w_u2[(size_t)grp * 4u + sub], s_row[grp]);
                }
            }
            float v = hd_wave_sum(acc);
            if (lane == 0u) EY[(size_t)dst0 * N + n] = v;
        }
        return;
    }

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];
    __shared__ float  smSumX[BM];
    __shared__ float  smSc[BN];
    __shared__ float  smBi[BN];

    h_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t n_local = wave * 16u + lane16;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t k0 = g << 6u;
        {
            const uint32_t r = tid >> 3u;
            const uint32_t c8 = (tid & 7u) << 3u;
            float ps = 0.0f;
            if (r < r_len) {
                const float4 *xp = (const float4 *)(EA + (size_t)(r_base + r) * K + k0 + c8);
                float4 v0 = xp[0], v1 = xp[1];
                smA[r][c8 + 0] = hd_f32_to_bf16(v0.x); smA[r][c8 + 1] = hd_f32_to_bf16(v0.y);
                smA[r][c8 + 2] = hd_f32_to_bf16(v0.z); smA[r][c8 + 3] = hd_f32_to_bf16(v0.w);
                smA[r][c8 + 4] = hd_f32_to_bf16(v1.x); smA[r][c8 + 5] = hd_f32_to_bf16(v1.y);
                smA[r][c8 + 6] = hd_f32_to_bf16(v1.z); smA[r][c8 + 7] = hd_f32_to_bf16(v1.w);
                ps = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) smA[r][c8 + i] = hd_f32_to_bf16(0.0f);
            }
            ps += __shfl_xor(ps, 4, 32);
            ps += __shfl_xor(ps, 2, 32);
            ps += __shfl_xor(ps, 1, 32);
            if ((tid & 7u) == 0u) smSumX[r] = ps;
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            uint32_t sb = (gr < N) ? s_base[(size_t)gr * n_groups + g] : 0u;
            smSc[tid] = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            smBi[tid] = hd_f16_to_f32((uint16_t)(sb >> 16u));
        }
        {
            const uint32_t r = tid >> 1u;
            const uint32_t hb = (tid & 1u) * 16u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *gp = w_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + hb;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float2 qp = hd_unpack_q4_pair_0x6400(gp[i]);
                    smW[r][hb * 2u + 2 * i + 0] = hd_f32_to_bf16(qp.x);
                    smW[r][hb * 2u + 2 * i + 1] = hd_f32_to_bf16(qp.y);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smW[r][hb * 2u + i] = hd_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();
        {
            h_f32x8 gq = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                h_bf16x16 af = *(const h_bf16x16 *)&smA[lane16][ks * 16u];
                h_bf16x16 bf = *(const h_bf16x16 *)&smW[n_local][ks * 16u];
                gq = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, gq);
            }
            const float sc = smSc[n_local], bi = smBi[n_local];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] += fmaf(sc, gq[i], bi * smSumX[(uint32_t)(2 * i) + half_w]);
            }
        }
        __syncthreads();
    }

    const uint32_t col = bn + n_local;
    if (col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r = (uint32_t)(2 * i) + half_w;
            if (r < r_len) {
                const uint32_t dst = (uint32_t)scatter_order[r_base + r];
                EY[(size_t)dst * N + col] = acc[i];
            }
        }
    }
}

/* Prefill Grouped-Expert Q4_g64 BM=32, BN=64, BK=64 Wave32 WMMA */
__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_m32_wmma(
    const float    *__restrict__ XS,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    const int32_t  *__restrict__ scatter_order,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 32, BN = 64, BK = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 16u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_groups = K >> 6u;

    const uint8_t  *w_base = W_codes + (size_t)e * N * (K >> 1u);
    const uint32_t *s_base = W_sb + (size_t)e * N * n_groups;

    __shared__ __bf16 smA[BM][BK];
    __shared__ __bf16 smW[BN][BK];
    __shared__ float  smSumX[BM];
    __shared__ float  smSc[BN];
    __shared__ float  smBi[BN];

    h_f32x8 acc[2];
    acc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t k0 = g << 6u;
        /* Load smA[32][64]: 4 threads/row -> each handles 16 floats (4 float4)! */
        {
            const uint32_t r = tid >> 2u;
            const uint32_t c16 = (tid & 3u) << 4u;
            float ps = 0.0f;
            if (r < r_len) {
                const float4 *xp = (const float4 *)(XS + (size_t)(r_base + r) * K + k0 + c16);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float4 v = xp[i];
                    smA[r][c16 + 4 * i + 0] = hd_f32_to_bf16(v.x);
                    smA[r][c16 + 4 * i + 1] = hd_f32_to_bf16(v.y);
                    smA[r][c16 + 4 * i + 2] = hd_f32_to_bf16(v.z);
                    smA[r][c16 + 4 * i + 3] = hd_f32_to_bf16(v.w);
                    ps += (v.x + v.y) + (v.z + v.w);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) smA[r][c16 + i] = hd_f32_to_bf16(0.0f);
            }
            ps += __shfl_xor(ps, 2, 32);
            ps += __shfl_xor(ps, 1, 32);
            if ((tid & 3u) == 0u) smSumX[r] = ps;
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            uint32_t sb = (gr < N) ? s_base[(size_t)gr * n_groups + g] : 0u;
            smSc[tid] = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            smBi[tid] = hd_f16_to_f32((uint16_t)(sb >> 16u));
        }
        {
            const uint32_t r = tid >> 1u;
            const uint32_t hb = (tid & 1u) * 16u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *gp = w_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + hb;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float2 qp = hd_unpack_q4_pair_0x6400(gp[i]);
                    smW[r][hb * 2u + 2 * i + 0] = hd_f32_to_bf16(qp.x);
                    smW[r][hb * 2u + 2 * i + 1] = hd_f32_to_bf16(qp.y);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) smW[r][hb * 2u + i] = hd_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        h_f32x8 gq[2];
        gq[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        gq[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            h_bf16x16 af = *(const h_bf16x16 *)&smA[wave_m + lane16][ks * 16u];
            h_bf16x16 bf0 = *(const h_bf16x16 *)&smW[wave_n + lane16][ks * 16u];
            h_bf16x16 bf1 = *(const h_bf16x16 *)&smW[wave_n + 16u + lane16][ks * 16u];
            gq[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf0, gq[0]);
            gq[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf1, gq[1]);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint32_t nl = wave_n + ni * 16u + lane16;
            const float sc = smSc[nl], bi = smBi[nl];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[ni][i] += fmaf(sc, gq[ni][i], bi * smSumX[wave_m + (uint32_t)(2 * i) + half_w]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r = wave_m + (uint32_t)(2 * i) + half_w;
            if (r < r_len) {
                const uint32_t dst = scatter_order ? (uint32_t)scatter_order[r_base + r] : (r_base + r);
                Out[(size_t)dst * N + col] = acc[ni][i];
            }
        }
    }
}

/* R2-3c: 4-rows/wave software-prefetched down_proj M=1 (K=512 -> 1 group step, reuses EA in regs 4x!) */
__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_down_m1_prefetch(
    const float    *__restrict__ EA,
    const int32_t  *__restrict__ pick,
    const uint8_t  *__restrict__ Wd_codes,
    const uint32_t *__restrict__ Wd_sb,
    float          *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t slot = blockIdx.y;
    const uint32_t e    = (uint32_t)pick[slot];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * 4u + wave) * 4u;
    if (n0 >= N) return;

    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = lane >> 2u;
    const uint32_t n_groups = K >> 6u; /* 8 for K=512 */
    const size_t row_w_str  = K >> 1u;
    const uint8_t  *w_base  = Wd_codes + (size_t)e * N * row_w_str;
    const uint32_t *s_base  = Wd_sb + (size_t)e * N * n_groups;
    const float *xs = EA + (size_t)slot * K;

    if (n_groups == 8u) {
        /* Fast K=512 path: load x0..x3 ONCE, issue all 4 rows' weight+scale loads up front! */
        const float4 *xp = (const float4 *)(xs + (g_lane << 6u) + (sub << 4u));
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                 + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
        uint2 pk[4];
        uint32_t sb[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n < N) {
                pk[rr] = ((const uint2 *)(w_base + (size_t)n * row_w_str))[(size_t)g_lane * 4u + sub];
                sb[rr] = s_base[(size_t)n * 8u + g_lane];
            } else {
                pk[rr] = make_uint2(0u, 0u);
                sb[rr] = 0u;
            }
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n >= N) break;
            float sc = hd_f16_to_f32((uint16_t)(sb[rr] & 0xFFFFu));
            float bi = hd_f16_to_f32((uint16_t)(sb[rr] >> 16u));
            float2 p0 = hd_unpack_q4_pair_0x6400(pk[rr].x & 0xFFu);
            float2 p1 = hd_unpack_q4_pair_0x6400((pk[rr].x >> 8u) & 0xFFu);
            float2 p2 = hd_unpack_q4_pair_0x6400((pk[rr].x >> 16u) & 0xFFu);
            float2 p3 = hd_unpack_q4_pair_0x6400(pk[rr].x >> 24u);
            float2 p4 = hd_unpack_q4_pair_0x6400(pk[rr].y & 0xFFu);
            float2 p5 = hd_unpack_q4_pair_0x6400((pk[rr].y >> 8u) & 0xFFu);
            float2 p6 = hd_unpack_q4_pair_0x6400((pk[rr].y >> 16u) & 0xFFu);
            float2 p7 = hd_unpack_q4_pair_0x6400(pk[rr].y >> 24u);
            float dq = 0.0f;
            dq = fmaf(x0.x, p0.x, dq); dq = fmaf(x0.y, p0.y, dq); dq = fmaf(x0.z, p1.x, dq); dq = fmaf(x0.w, p1.y, dq);
            dq = fmaf(x1.x, p2.x, dq); dq = fmaf(x1.y, p2.y, dq); dq = fmaf(x1.z, p3.x, dq); dq = fmaf(x1.w, p3.y, dq);
            dq = fmaf(x2.x, p4.x, dq); dq = fmaf(x2.y, p4.y, dq); dq = fmaf(x2.z, p5.x, dq); dq = fmaf(x2.w, p5.y, dq);
            dq = fmaf(x3.x, p6.x, dq); dq = fmaf(x3.y, p6.y, dq); dq = fmaf(x3.z, p7.x, dq); dq = fmaf(x3.w, p7.y, dq);
            float v = hd_wave_sum(fmaf(sc, dq, bi * sx));
            if (lane == 0u) EY[(size_t)slot * N + n] = v;
        }
        return;
    }
    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        uint32_t n = n0 + rr;
        if (n >= N) break;
        const uint2    *w_u2  = (const uint2 *)(w_base + (size_t)n * row_w_str);
        const uint32_t *s_row = s_base + (size_t)n * n_groups;
        float acc = 0.0f;
        for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
            const uint32_t grp = g0 + g_lane;
            if (grp < n_groups) {
                acc += hd_dot16_q4_u2((const float4 *)(xs + (grp << 6u) + (sub << 4u)), w_u2[(size_t)grp * 4u + sub], s_row[grp]);
            }
        }
        float v = hd_wave_sum(acc);
        if (lane == 0u) EY[(size_t)slot * N + n] = v;
    }
}

/* R2-3a/3c/R1-Opt: Zero-Spill Wave32 LDS + Ballot Tile Builder for M<=8 (slots <= 48, ~2 us vs 50 us!) */
__global__ void __launch_bounds__(32) k_flint_hip_moe_build_tiles_small(
    const int32_t *__restrict__ pick,
    int32_t       *__restrict__ order,
    int32_t       *__restrict__ tile_exp,
    int32_t       *__restrict__ tile_start,
    int32_t       *__restrict__ tile_len,
    int32_t       *__restrict__ num_tiles,
    uint32_t slots) {
    __shared__ int32_t s_pick[48];
    __shared__ int32_t s_exps[48];
    __shared__ int32_t s_cnts[48];
    __shared__ int32_t s_starts[48];
    const uint32_t lane = threadIdx.x;
    if (lane < slots) s_pick[lane] = pick[lane];
    if (lane + 32u < slots) s_pick[lane + 32u] = pick[lane + 32u];
    s_exps[lane] = -1;
    s_cnts[lane] = 0;
    if (lane < 16u) { s_exps[lane + 32u] = -1; s_cnts[lane + 32u] = 0; }

    uint32_t nt = 0u;
    for (uint32_t i = 0u; i < slots; ++i) {
        const int32_t e = s_pick[i];
        uint64_t m0 = __ballot(lane < nt && s_exps[lane] == e);
        int32_t found = (m0 != 0ULL) ? (__ffsll((long long)m0) - 1) : -1;
        if (found < 0 && nt > 32u) {
            uint64_t m1 = __ballot((lane + 32u) < nt && s_exps[lane + 32u] == e);
            if (m1 != 0ULL) found = 32 + (__ffsll((long long)m1) - 1);
        }
        if (found >= 0) {
            if (lane == 0u) s_cnts[found]++;
        } else {
            if (lane == 0u) { s_exps[nt] = e; s_cnts[nt] = 1; }
            ++nt;
        }
    }
    if (lane == 0u) {
        int32_t sum = 0;
        for (uint32_t j = 0u; j < nt; ++j) {
            s_starts[j] = sum;
            sum += s_cnts[j];
        }
        num_tiles[0] = (int32_t)nt;
    }
    if (lane < nt) {
        tile_exp[lane]   = s_exps[lane];
        tile_start[lane] = s_starts[lane];
        tile_len[lane]   = s_cnts[lane];
    }
    if (lane + 32u < nt) {
        tile_exp[lane + 32u]   = s_exps[lane + 32u];
        tile_start[lane + 32u] = s_starts[lane + 32u];
        tile_len[lane + 32u]   = s_cnts[lane + 32u];
    }
    for (uint32_t i = 0u; i < slots; ++i) {
        const int32_t e = s_pick[i];
        uint64_t m0 = __ballot(lane < nt && s_exps[lane] == e);
        int32_t j = (m0 != 0ULL) ? (__ffsll((long long)m0) - 1) : -1;
        if (j < 0 && nt > 32u) {
            uint64_t m1 = __ballot((lane + 32u) < nt && s_exps[lane + 32u] == e);
            if (m1 != 0ULL) j = 32 + (__ffsll((long long)m1) - 1);
        }
        if (lane == 0u && j >= 0) {
            order[s_starts[j]++] = (int32_t)i;
        }
    }
}

/* R2-3a/3c: BIT-EXACT Zero-Spill Wave-Register Grouped MoE Gate+Up+SwiGLU for M=2..8 (0-ULP vs M=1!)
 * - High-parallelism 1-row/wave grid: ((N + 3) / 4, max_tiles) -> 4x more CTAs!
 * - Zero gather_rows: indexes X directly via order[r_base + r] / topk!
 * - Zero VGPR spill: never holds Gate & Up unpacked simultaneously, specializes r_len=1,2,3,4! */
__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_gu_small(
    const float    *__restrict__ X,
    const int32_t  *__restrict__ order,
    const uint8_t  *__restrict__ Wg_codes,
    const uint32_t *__restrict__ Wg_sb,
    const uint8_t  *__restrict__ Wu_codes,
    const uint32_t *__restrict__ Wu_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    float          *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t n      = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const uint32_t sub    = lane & 3u;
    const uint32_t g_lane = lane >> 2u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_off  = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_s_off  = ((size_t)e * N + n) * n_groups;
    const uint2    *wg_u2   = (const uint2 *)(Wg_codes + row_w_off);
    const uint32_t *sg_row  = Wg_sb + row_s_off;
    const uint2    *wu_u2   = (const uint2 *)(Wu_codes + row_w_off);
    const uint32_t *su_row  = Wu_sb + row_s_off;

    if (r_len == 1u) {
        const uint32_t m0 = (uint32_t)order[r_base] / topk;
        const float *x0 = X + (size_t)m0 * K;
        float ag = 0.0f, au = 0.0f;
        for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
            const uint32_t grp = g0 + g_lane;
            if (grp < n_groups) {
                const float4 *xp = (const float4 *)(x0 + (grp << 6u) + (sub << 4u));
                ag += hd_dot16_q4_u2(xp, wg_u2[(size_t)grp * 4u + sub], sg_row[grp]);
                au += hd_dot16_q4_u2(xp, wu_u2[(size_t)grp * 4u + sub], su_row[grp]);
            }
        }
        float gv = hd_wave_sum(ag), uv = hd_wave_sum(au);
        if (lane == 0u) EA[(size_t)r_base * N + n] = hd_round_bf16((gv * hd_sigmoid(gv)) * uv);
        return;
    }

    if (r_len == 2u) {
        const float *x0 = X + (size_t)((uint32_t)order[r_base + 0u] / topk) * K;
        const float *x1 = X + (size_t)((uint32_t)order[r_base + 1u] / topk) * K;
        float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
        for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
            const uint32_t grp = g0 + g_lane;
            if (grp < n_groups) {
                const uint32_t ko = (grp << 6u) + (sub << 4u);
                const uint2 pkg = wg_u2[(size_t)grp * 4u + sub]; const uint32_t sbg = sg_row[grp];
                ag0 += hd_dot16_q4_u2((const float4 *)(x0 + ko), pkg, sbg);
                ag1 += hd_dot16_q4_u2((const float4 *)(x1 + ko), pkg, sbg);
                const uint2 pku = wu_u2[(size_t)grp * 4u + sub]; const uint32_t sbu = su_row[grp];
                au0 += hd_dot16_q4_u2((const float4 *)(x0 + ko), pku, sbu);
                au1 += hd_dot16_q4_u2((const float4 *)(x1 + ko), pku, sbu);
            }
        }
        float gv0 = hd_wave_sum(ag0), uv0 = hd_wave_sum(au0);
        float gv1 = hd_wave_sum(ag1), uv1 = hd_wave_sum(au1);
        if (lane == 0u) {
            EA[(size_t)(r_base + 0u) * N + n] = hd_round_bf16((gv0 * hd_sigmoid(gv0)) * uv0);
            EA[(size_t)(r_base + 1u) * N + n] = hd_round_bf16((gv1 * hd_sigmoid(gv1)) * uv1);
        }
        return;
    }

    if (r_len == 3u) {
        const float *x0 = X + (size_t)((uint32_t)order[r_base + 0u] / topk) * K;
        const float *x1 = X + (size_t)((uint32_t)order[r_base + 1u] / topk) * K;
        const float *x2 = X + (size_t)((uint32_t)order[r_base + 2u] / topk) * K;
        float ag0 = 0.f, ag1 = 0.f, ag2 = 0.f, au0 = 0.f, au1 = 0.f, au2 = 0.f;
        for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
            const uint32_t grp = g0 + g_lane;
            if (grp < n_groups) {
                const uint32_t ko = (grp << 6u) + (sub << 4u);
                const uint2 pkg = wg_u2[(size_t)grp * 4u + sub]; const uint32_t sbg = sg_row[grp];
                ag0 += hd_dot16_q4_u2((const float4 *)(x0 + ko), pkg, sbg);
                ag1 += hd_dot16_q4_u2((const float4 *)(x1 + ko), pkg, sbg);
                ag2 += hd_dot16_q4_u2((const float4 *)(x2 + ko), pkg, sbg);
                const uint2 pku = wu_u2[(size_t)grp * 4u + sub]; const uint32_t sbu = su_row[grp];
                au0 += hd_dot16_q4_u2((const float4 *)(x0 + ko), pku, sbu);
                au1 += hd_dot16_q4_u2((const float4 *)(x1 + ko), pku, sbu);
                au2 += hd_dot16_q4_u2((const float4 *)(x2 + ko), pku, sbu);
            }
        }
        float gv0 = hd_wave_sum(ag0), uv0 = hd_wave_sum(au0);
        float gv1 = hd_wave_sum(ag1), uv1 = hd_wave_sum(au1);
        float gv2 = hd_wave_sum(ag2), uv2 = hd_wave_sum(au2);
        if (lane == 0u) {
            EA[(size_t)(r_base + 0u) * N + n] = hd_round_bf16((gv0 * hd_sigmoid(gv0)) * uv0);
            EA[(size_t)(r_base + 1u) * N + n] = hd_round_bf16((gv1 * hd_sigmoid(gv1)) * uv1);
            EA[(size_t)(r_base + 2u) * N + n] = hd_round_bf16((gv2 * hd_sigmoid(gv2)) * uv2);
        }
        return;
    }

    uint32_t m_idx[8];
    for (uint32_t r = 0u; r < r_len; ++r) m_idx[r] = (uint32_t)order[r_base + r] / topk;
    float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        if (grp < n_groups) {
            const uint32_t ko = (grp << 6u) + (sub << 4u);
            const uint2 pkg = wg_u2[(size_t)grp * 4u + sub]; const uint32_t sbg = sg_row[grp];
            for (uint32_t r = 0u; r < r_len; ++r) ag[r] += hd_dot16_q4_u2((const float4 *)(X + (size_t)m_idx[r] * K + ko), pkg, sbg);
            const uint2 pku = wu_u2[(size_t)grp * 4u + sub]; const uint32_t sbu = su_row[grp];
            for (uint32_t r = 0u; r < r_len; ++r) au[r] += hd_dot16_q4_u2((const float4 *)(X + (size_t)m_idx[r] * K + ko), pku, sbu);
        }
    }
    for (uint32_t r = 0u; r < r_len; ++r) {
        float gv = hd_wave_sum(ag[r]), uv = hd_wave_sum(au[r]);
        if (lane == 0u) EA[(size_t)(r_base + r) * N + n] = hd_round_bf16((gv * hd_sigmoid(gv)) * uv);
    }
}

__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_down_small(
    const float    *__restrict__ EA,
    const uint8_t  *__restrict__ Wd_codes,
    const uint32_t *__restrict__ Wd_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    const int32_t  *__restrict__ scatter_order,
    float          *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub    = lane & 3u;
    const uint32_t g_lane = lane >> 2u;
    const uint32_t n0     = (blockIdx.x * 4u + wave) * 4u;
    if (n0 >= N) return;

    const uint32_t n_groups = K >> 6u; /* 8 for K=512 */
    const size_t row_w_str  = K >> 1u;
    const uint8_t  *w_base  = Wd_codes + (size_t)e * N * row_w_str;
    const uint32_t *s_base  = Wd_sb + (size_t)e * N * n_groups;

    if (r_len == 1u && n_groups == 8u) {
        /* 4-row prefetched single-token fast path */
        const float *x_src = EA + (size_t)r_base * K;
        const uint32_t dst0 = (uint32_t)scatter_order[r_base];
        const float4 *xp = (const float4 *)(x_src + (g_lane << 6u) + (sub << 4u));
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                 + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
        uint2 pk[4];
        uint32_t sb[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n < N) {
                pk[rr] = ((const uint2 *)(w_base + (size_t)n * row_w_str))[(size_t)g_lane * 4u + sub];
                sb[rr] = s_base[(size_t)n * 8u + g_lane];
            } else { pk[rr] = make_uint2(0u, 0u); sb[rr] = 0u; }
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n >= N) break;
            float sc = hd_f16_to_f32((uint16_t)(sb[rr] & 0xFFFFu));
            float bi = hd_f16_to_f32((uint16_t)(sb[rr] >> 16u));
            float2 p0 = hd_unpack_q4_pair_0x6400(pk[rr].x & 0xFFu);
            float2 p1 = hd_unpack_q4_pair_0x6400((pk[rr].x >> 8u) & 0xFFu);
            float2 p2 = hd_unpack_q4_pair_0x6400((pk[rr].x >> 16u) & 0xFFu);
            float2 p3 = hd_unpack_q4_pair_0x6400(pk[rr].x >> 24u);
            float2 p4 = hd_unpack_q4_pair_0x6400(pk[rr].y & 0xFFu);
            float2 p5 = hd_unpack_q4_pair_0x6400((pk[rr].y >> 8u) & 0xFFu);
            float2 p6 = hd_unpack_q4_pair_0x6400((pk[rr].y >> 16u) & 0xFFu);
            float2 p7 = hd_unpack_q4_pair_0x6400(pk[rr].y >> 24u);
            float dq = 0.0f;
            dq = fmaf(x0.x, p0.x, dq); dq = fmaf(x0.y, p0.y, dq); dq = fmaf(x0.z, p1.x, dq); dq = fmaf(x0.w, p1.y, dq);
            dq = fmaf(x1.x, p2.x, dq); dq = fmaf(x1.y, p2.y, dq); dq = fmaf(x1.z, p3.x, dq); dq = fmaf(x1.w, p3.y, dq);
            dq = fmaf(x2.x, p4.x, dq); dq = fmaf(x2.y, p4.y, dq); dq = fmaf(x2.z, p5.x, dq); dq = fmaf(x2.w, p5.y, dq);
            dq = fmaf(x3.x, p6.x, dq); dq = fmaf(x3.y, p6.y, dq); dq = fmaf(x3.z, p7.x, dq); dq = fmaf(x3.w, p7.y, dq);
            float v = hd_wave_sum(fmaf(sc, dq, bi * sx));
            if (lane == 0u) EY[(size_t)dst0 * N + n] = v;
        }
        return;
    }

    uint32_t dst_id[8];
    for (uint32_t r = 0u; r < r_len; ++r) dst_id[r] = (uint32_t)scatter_order[r_base + r];

    if (n_groups == 8u) {
        /* Prefetch all 4 rows' weights up front, reuse W across r_len tokens! */
        uint2 pk[4];
        uint32_t sb[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n < N) {
                pk[rr] = ((const uint2 *)(w_base + (size_t)n * row_w_str))[(size_t)g_lane * 4u + sub];
                sb[rr] = s_base[(size_t)n * 8u + g_lane];
            } else { pk[rr] = make_uint2(0u, 0u); sb[rr] = 0u; }
        }
        const uint32_t k_off = (g_lane << 6u) + (sub << 4u);
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n >= N) break;
            float sc = hd_f16_to_f32((uint16_t)(sb[rr] & 0xFFFFu));
            float bi = hd_f16_to_f32((uint16_t)(sb[rr] >> 16u));
            float2 p0 = hd_unpack_q4_pair_0x6400(pk[rr].x & 0xFFu);
            float2 p1 = hd_unpack_q4_pair_0x6400((pk[rr].x >> 8u) & 0xFFu);
            float2 p2 = hd_unpack_q4_pair_0x6400((pk[rr].x >> 16u) & 0xFFu);
            float2 p3 = hd_unpack_q4_pair_0x6400(pk[rr].x >> 24u);
            float2 p4 = hd_unpack_q4_pair_0x6400(pk[rr].y & 0xFFu);
            float2 p5 = hd_unpack_q4_pair_0x6400((pk[rr].y >> 8u) & 0xFFu);
            float2 p6 = hd_unpack_q4_pair_0x6400((pk[rr].y >> 16u) & 0xFFu);
            float2 p7 = hd_unpack_q4_pair_0x6400(pk[rr].y >> 24u);
            for (uint32_t r = 0u; r < r_len; ++r) {
                const float4 *xp = (const float4 *)(EA + (size_t)(r_base + r) * K + k_off);
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                         + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
                float dq = 0.0f;
                dq = fmaf(x0.x, p0.x, dq); dq = fmaf(x0.y, p0.y, dq); dq = fmaf(x0.z, p1.x, dq); dq = fmaf(x0.w, p1.y, dq);
                dq = fmaf(x1.x, p2.x, dq); dq = fmaf(x1.y, p2.y, dq); dq = fmaf(x1.z, p3.x, dq); dq = fmaf(x1.w, p3.y, dq);
                dq = fmaf(x2.x, p4.x, dq); dq = fmaf(x2.y, p4.y, dq); dq = fmaf(x2.z, p5.x, dq); dq = fmaf(x2.w, p5.y, dq);
                dq = fmaf(x3.x, p6.x, dq); dq = fmaf(x3.y, p6.y, dq); dq = fmaf(x3.z, p7.x, dq); dq = fmaf(x3.w, p7.y, dq);
                float v = hd_wave_sum(fmaf(sc, dq, bi * sx));
                if (lane == 0u) EY[(size_t)dst_id[r] * N + n] = v;
            }
        }
        return;
    }

    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        const uint32_t n = n0 + rr;
        if (n >= N) break;
        const uint2    *w_u2  = (const uint2 *)(w_base + (size_t)n * row_w_str);
        const uint32_t *s_row = s_base + (size_t)n * n_groups;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
            const uint32_t grp = g0 + g_lane;
            if (grp < n_groups) {
                const uint2 pk = w_u2[(size_t)grp * 4u + sub];
                const uint32_t sb = s_row[grp];
                const float sc = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
                const float bi = hd_f16_to_f32((uint16_t)(sb >> 16u));
                float2 p0 = hd_unpack_q4_pair_0x6400(pk.x & 0xFFu);
                float2 p1 = hd_unpack_q4_pair_0x6400((pk.x >> 8u) & 0xFFu);
                float2 p2 = hd_unpack_q4_pair_0x6400((pk.x >> 16u) & 0xFFu);
                float2 p3 = hd_unpack_q4_pair_0x6400(pk.x >> 24u);
                float2 p4 = hd_unpack_q4_pair_0x6400(pk.y & 0xFFu);
                float2 p5 = hd_unpack_q4_pair_0x6400((pk.y >> 8u) & 0xFFu);
                float2 p6 = hd_unpack_q4_pair_0x6400((pk.y >> 16u) & 0xFFu);
                float2 p7 = hd_unpack_q4_pair_0x6400(pk.y >> 24u);
                const uint32_t k_off = (grp << 6u) + (sub << 4u);
                for (uint32_t r = 0u; r < r_len; ++r) {
                    const float4 *xp = (const float4 *)(EA + (size_t)(r_base + r) * K + k_off);
                    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                             + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
                    float dq = 0.0f;
                    dq = fmaf(x0.x, p0.x, dq); dq = fmaf(x0.y, p0.y, dq); dq = fmaf(x0.z, p1.x, dq); dq = fmaf(x0.w, p1.y, dq);
                    dq = fmaf(x1.x, p2.x, dq); dq = fmaf(x1.y, p2.y, dq); dq = fmaf(x1.z, p3.x, dq); dq = fmaf(x1.w, p3.y, dq);
                    dq = fmaf(x2.x, p4.x, dq); dq = fmaf(x2.y, p4.y, dq); dq = fmaf(x2.z, p5.x, dq); dq = fmaf(x2.w, p5.y, dq);
                    dq = fmaf(x3.x, p6.x, dq); dq = fmaf(x3.y, p6.y, dq); dq = fmaf(x3.z, p7.x, dq); dq = fmaf(x3.w, p7.y, dq);
                    acc[r] += fmaf(sc, dq, bi * sx);
                }
            }
        }
        for (uint32_t r = 0u; r < r_len; ++r) {
            float v = hd_wave_sum(acc[r]);
            if (lane == 0u) EY[(size_t)dst_id[r] * N + n] = v;
        }
    }
}

/* R2-3c: Fused Gate+Up+SwiGLU Grouped-Expert Q4_g64 BM=32, BN=64, BK=64 Wave32 iu8 WMMA!
 * - Double-buffered smA[2][32][64] (int8) -> 1 __syncthreads per K=64 group!
 * - Wave-register uint4 Q4 load + __shfl_xor(16) exchange + 4-op v_perm_b32 unpack -> ZERO smW LDS!
 * - Eliminates d_eg / d_eu DRAM traffic and separate SwiGLU kernel launch! */
__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_gu_m32_iu8_wmma(
    const float    *__restrict__ XS,
    const uint8_t  *__restrict__ Wg_codes,
    const uint32_t *__restrict__ Wg_sb,
    const uint8_t  *__restrict__ Wu_codes,
    const uint32_t *__restrict__ Wu_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    float          *__restrict__ EA,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 32, BN = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 16u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_str = K >> 1u;

    const size_t exp_w_off = (size_t)e * N * row_w_str;
    const size_t exp_s_off = (size_t)e * N * n_groups;
    const uint8_t  *wg_base = Wg_codes + exp_w_off;
    const uint32_t *sg_base = Wg_sb + exp_s_off;
    const uint8_t  *wu_base = Wu_codes + exp_w_off;
    const uint32_t *su_base = Wu_sb + exp_s_off;

    __shared__ int8_t smA[2][BM][64];
    __shared__ float  smASc[2][BM];
    __shared__ float  smSumX[2][BM];

    h_f32x8 acc_g[2], acc_u[2];
    acc_g[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_g[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_u[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_u[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t ar = tid >> 2u;
    const uint32_t ac16 = (tid & 3u) << 4u;
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t k0 = g << 6u;

        /* 1. Cooperative load + per-64 int8 quantize smA[buf][32][64] */
        float4 xv[4];
        float psum = 0.0f, pmax = 0.0f;
        if (ar < r_len) {
            const float4 *xp = (const float4 *)(XS + (size_t)(r_base + ar) * K + k0 + ac16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v = xp[i];
                xv[i] = v;
                psum += (v.x + v.y) + (v.z + v.w);
                pmax = fmaxf(pmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        psum += __shfl_xor(psum, 2, 32);
        psum += __shfl_xor(psum, 1, 32);
        pmax = fmaxf(pmax, __shfl_xor(pmax, 2, 32));
        pmax = fmaxf(pmax, __shfl_xor(pmax, 1, 32));
        float asc = pmax * (1.0f / 127.0f);
        float inv_sc = (pmax > 1e-12f) ? (127.0f / pmax) : 0.0f;
        if ((tid & 3u) == 0u) {
            smASc[buf][ar] = asc;
            smSumX[buf][ar] = psum;
        }
        uint32_t *smA_u32 = (uint32_t *)&smA[buf][ar][ac16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) smA_u32[i] = hd_quant_f4_to_i8x4(xv[i], inv_sc);

        /* Prefetch Gate weights (1 uint4 per lane per ni) before barrier! */
        const size_t w_k_off = (k0 >> 1u) + half_w * 16u;
        uint4 wg0_h = (gr0 < N) ? *(const uint4 *)(wg_base + (size_t)gr0 * row_w_str + w_k_off) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wg1_h = (gr1 < N) ? *(const uint4 *)(wg_base + (size_t)gr1 * row_w_str + w_k_off) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sbg0 = (gr0 < N) ? sg_base[(size_t)gr0 * n_groups + g] : 0u;
        uint32_t sbg1 = (gr1 < N) ? sg_base[(size_t)gr1 * n_groups + g] : 0u;
        __syncthreads();

        /* Load all 4 K=16 activation fragments once into VGPRs for BOTH Gate & Up! */
        h_i32x4 af[4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 v = *(const uint4 *)&smA[buf][wave_m + lane16][(uint32_t)ks * 16u];
            af[ks] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
        }

        /* Issue Up weight loads right now to overlap with Gate WMMA! */
        uint4 wu0_h = (gr0 < N) ? *(const uint4 *)(wu_base + (size_t)gr0 * row_w_str + w_k_off) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wu1_h = (gr1 < N) ? *(const uint4 *)(wu_base + (size_t)gr1 * row_w_str + w_k_off) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sbu0 = (gr0 < N) ? su_base[(size_t)gr0 * n_groups + g] : 0u;
        uint32_t sbu1 = (gr1 < N) ? su_base[(size_t)gr1 * n_groups + g] : 0u;

        /* Gate WMMA (unconditional __shfl_xor so all 32 Wave32 lanes participate!) */
        {
            uint32_t g0_ox = __shfl_xor(wg0_h.x, 16, 32), g0_oy = __shfl_xor(wg0_h.y, 16, 32);
            uint32_t g0_oz = __shfl_xor(wg0_h.z, 16, 32), g0_ow = __shfl_xor(wg0_h.w, 16, 32);
            uint32_t g1_ox = __shfl_xor(wg1_h.x, 16, 32), g1_oy = __shfl_xor(wg1_h.y, 16, 32);
            uint32_t g1_oz = __shfl_xor(wg1_h.z, 16, 32), g1_ow = __shfl_xor(wg1_h.w, 16, 32);
            uint32_t g0_words[8] = {
                (half_w == 0u) ? wg0_h.x : g0_ox, (half_w == 0u) ? wg0_h.y : g0_oy,
                (half_w == 0u) ? wg0_h.z : g0_oz, (half_w == 0u) ? wg0_h.w : g0_ow,
                (half_w == 0u) ? g0_ox : wg0_h.x, (half_w == 0u) ? g0_oy : wg0_h.y,
                (half_w == 0u) ? g0_oz : wg0_h.z, (half_w == 0u) ? g0_ow : wg0_h.w,
            };
            uint32_t g1_words[8] = {
                (half_w == 0u) ? wg1_h.x : g1_ox, (half_w == 0u) ? wg1_h.y : g1_oy,
                (half_w == 0u) ? wg1_h.z : g1_oz, (half_w == 0u) ? wg1_h.w : g1_ow,
                (half_w == 0u) ? g1_ox : wg1_h.x, (half_w == 0u) ? g1_oy : wg1_h.y,
                (half_w == 0u) ? g1_oz : wg1_h.z, (half_w == 0u) ? g1_ow : wg1_h.w,
            };
            h_i32x8 iq0 = {0, 0, 0, 0, 0, 0, 0, 0}, iq1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int b00, b01, b02, b03, b10, b11, b12, b13;
                hd_unpack_q4_u32_to_i8x8(g0_words[ks * 2 + 0], b00, b01);
                hd_unpack_q4_u32_to_i8x8(g0_words[ks * 2 + 1], b02, b03);
                hd_unpack_q4_u32_to_i8x8(g1_words[ks * 2 + 0], b10, b11);
                hd_unpack_q4_u32_to_i8x8(g1_words[ks * 2 + 1], b12, b13);
                h_i32x4 bf0 = {b00, b01, b02, b03};
                h_i32x4 bf1 = {b10, b11, b12, b13};
                iq0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af[ks], true, bf0, iq0, false);
                iq1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af[ks], true, bf1, iq1, false);
            }
            const float sc0 = hd_f16_to_f32((uint16_t)(sbg0 & 0xFFFFu)), bi0 = hd_f16_to_f32((uint16_t)(sbg0 >> 16u));
            const float sc1 = hd_f16_to_f32((uint16_t)(sbg1 & 0xFFFFu)), bi1 = hd_f16_to_f32((uint16_t)(sbg1 >> 16u));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml = wave_m + (uint32_t)(2 * i) + half_w;
                const float a_sc = smASc[buf][ml], sx = smSumX[buf][ml];
                acc_g[0][i] += fmaf(sc0 * a_sc, (float)iq0[i], bi0 * sx);
                acc_g[1][i] += fmaf(sc1 * a_sc, (float)iq1[i], bi1 * sx);
            }
        }

        /* Up WMMA (unconditional __shfl_xor!) */
        {
            uint32_t u0_ox = __shfl_xor(wu0_h.x, 16, 32), u0_oy = __shfl_xor(wu0_h.y, 16, 32);
            uint32_t u0_oz = __shfl_xor(wu0_h.z, 16, 32), u0_ow = __shfl_xor(wu0_h.w, 16, 32);
            uint32_t u1_ox = __shfl_xor(wu1_h.x, 16, 32), u1_oy = __shfl_xor(wu1_h.y, 16, 32);
            uint32_t u1_oz = __shfl_xor(wu1_h.z, 16, 32), u1_ow = __shfl_xor(wu1_h.w, 16, 32);
            uint32_t u0_words[8] = {
                (half_w == 0u) ? wu0_h.x : u0_ox, (half_w == 0u) ? wu0_h.y : u0_oy,
                (half_w == 0u) ? wu0_h.z : u0_oz, (half_w == 0u) ? wu0_h.w : u0_ow,
                (half_w == 0u) ? u0_ox : wu0_h.x, (half_w == 0u) ? u0_oy : wu0_h.y,
                (half_w == 0u) ? u0_oz : wu0_h.z, (half_w == 0u) ? u0_ow : wu0_h.w,
            };
            uint32_t u1_words[8] = {
                (half_w == 0u) ? wu1_h.x : u1_ox, (half_w == 0u) ? wu1_h.y : u1_oy,
                (half_w == 0u) ? wu1_h.z : u1_oz, (half_w == 0u) ? wu1_h.w : u1_ow,
                (half_w == 0u) ? u1_ox : wu1_h.x, (half_w == 0u) ? u1_oy : wu1_h.y,
                (half_w == 0u) ? u1_oz : wu1_h.z, (half_w == 0u) ? u1_ow : wu1_h.w,
            };
            h_i32x8 iq0 = {0, 0, 0, 0, 0, 0, 0, 0}, iq1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int b00, b01, b02, b03, b10, b11, b12, b13;
                hd_unpack_q4_u32_to_i8x8(u0_words[ks * 2 + 0], b00, b01);
                hd_unpack_q4_u32_to_i8x8(u0_words[ks * 2 + 1], b02, b03);
                hd_unpack_q4_u32_to_i8x8(u1_words[ks * 2 + 0], b10, b11);
                hd_unpack_q4_u32_to_i8x8(u1_words[ks * 2 + 1], b12, b13);
                h_i32x4 bf0 = {b00, b01, b02, b03};
                h_i32x4 bf1 = {b10, b11, b12, b13};
                iq0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af[ks], true, bf0, iq0, false);
                iq1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af[ks], true, bf1, iq1, false);
            }
            const float sc0 = hd_f16_to_f32((uint16_t)(sbu0 & 0xFFFFu)), bi0 = hd_f16_to_f32((uint16_t)(sbu0 >> 16u));
            const float sc1 = hd_f16_to_f32((uint16_t)(sbu1 & 0xFFFFu)), bi1 = hd_f16_to_f32((uint16_t)(sbu1 >> 16u));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml = wave_m + (uint32_t)(2 * i) + half_w;
                const float a_sc = smASc[buf][ml], sx = smSumX[buf][ml];
                acc_u[0][i] += fmaf(sc0 * a_sc, (float)iq0[i], bi0 * sx);
                acc_u[1][i] += fmaf(sc1 * a_sc, (float)iq1[i], bi1 * sx);
            }
        }
    }

    /* Fused SwiGLU epilogue directly to EA! */
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + (uint32_t)ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r = wave_m + (uint32_t)(2 * i) + half_w;
            if (r < r_len) {
                float gv = acc_g[ni][i];
                EA[(size_t)(r_base + r) * N + col] = hd_round_bf16((gv * hd_sigmoid(gv)) * acc_u[ni][i]);
            }
        }
    }
}

/* R2-3c: Grouped-Expert Q4_g64 Down BM=32, BN=64, BK=64 Wave32 iu8 WMMA + g+1 Prefetch! */
__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_down_m32_iu8_wmma(
    const float    *__restrict__ EA,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    const int32_t  *__restrict__ scatter_order,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 32, BN = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 16u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_str = K >> 1u;

    const uint8_t  *w_base = W_codes + (size_t)e * N * row_w_str;
    const uint32_t *s_base = W_sb + (size_t)e * N * n_groups;

    __shared__ int8_t smA[2][BM][64];
    __shared__ float  smASc[2][BM];
    __shared__ float  smSumX[2][BM];

    h_f32x8 acc[2];
    acc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t ar = tid >> 2u;
    const uint32_t ac16 = (tid & 3u) << 4u;
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;

    /* Prefetch group 0 weights before entering K loop */
    uint4 w0_h = (gr0 < N) ? *(const uint4 *)(w_base + (size_t)gr0 * row_w_str + half_w * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_h = (gr1 < N) ? *(const uint4 *)(w_base + (size_t)gr1 * row_w_str + half_w * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sb0 = (gr0 < N) ? s_base[(size_t)gr0 * n_groups] : 0u;
    uint32_t sb1 = (gr1 < N) ? s_base[(size_t)gr1 * n_groups] : 0u;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t k0 = g << 6u;

        float4 xv[4];
        float psum = 0.0f, pmax = 0.0f;
        if (ar < r_len) {
            const float4 *xp = (const float4 *)(EA + (size_t)(r_base + ar) * K + k0 + ac16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v = xp[i];
                xv[i] = v;
                psum += (v.x + v.y) + (v.z + v.w);
                pmax = fmaxf(pmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        psum += __shfl_xor(psum, 2, 32);
        psum += __shfl_xor(psum, 1, 32);
        pmax = fmaxf(pmax, __shfl_xor(pmax, 2, 32));
        pmax = fmaxf(pmax, __shfl_xor(pmax, 1, 32));
        float asc = pmax * (1.0f / 127.0f);
        float inv_sc = (pmax > 1e-12f) ? (127.0f / pmax) : 0.0f;
        if ((tid & 3u) == 0u) {
            smASc[buf][ar] = asc;
            smSumX[buf][ar] = psum;
        }
        uint32_t *smA_u32 = (uint32_t *)&smA[buf][ar][ac16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) smA_u32[i] = hd_quant_f4_to_i8x4(xv[i], inv_sc);
        __syncthreads();

        /* Prefetch g+1 weights to hide GTT latency behind current group's 8 WMMA ops! */
        uint4 nw0_h = make_uint4(0u, 0u, 0u, 0u), nw1_h = make_uint4(0u, 0u, 0u, 0u);
        uint32_t nsb0 = 0u, nsb1 = 0u;
        if (g + 1u < n_groups) {
            const size_t nk_off = ((g + 1u) << 5u) + half_w * 16u;
            if (gr0 < N) { nw0_h = *(const uint4 *)(w_base + (size_t)gr0 * row_w_str + nk_off); nsb0 = s_base[(size_t)gr0 * n_groups + g + 1u]; }
            if (gr1 < N) { nw1_h = *(const uint4 *)(w_base + (size_t)gr1 * row_w_str + nk_off); nsb1 = s_base[(size_t)gr1 * n_groups + g + 1u]; }
        }

        uint32_t w0_ox = __shfl_xor(w0_h.x, 16, 32), w0_oy = __shfl_xor(w0_h.y, 16, 32);
        uint32_t w0_oz = __shfl_xor(w0_h.z, 16, 32), w0_ow = __shfl_xor(w0_h.w, 16, 32);
        uint32_t w1_ox = __shfl_xor(w1_h.x, 16, 32), w1_oy = __shfl_xor(w1_h.y, 16, 32);
        uint32_t w1_oz = __shfl_xor(w1_h.z, 16, 32), w1_ow = __shfl_xor(w1_h.w, 16, 32);
        uint32_t w0_words[8] = {
            (half_w == 0u) ? w0_h.x : w0_ox, (half_w == 0u) ? w0_h.y : w0_oy,
            (half_w == 0u) ? w0_h.z : w0_oz, (half_w == 0u) ? w0_h.w : w0_ow,
            (half_w == 0u) ? w0_ox : w0_h.x, (half_w == 0u) ? w0_oy : w0_h.y,
            (half_w == 0u) ? w0_oz : w0_h.z, (half_w == 0u) ? w0_ow : w0_h.w,
        };
        uint32_t w1_words[8] = {
            (half_w == 0u) ? w1_h.x : w1_ox, (half_w == 0u) ? w1_h.y : w1_oy,
            (half_w == 0u) ? w1_h.z : w1_oz, (half_w == 0u) ? w1_h.w : w1_ow,
            (half_w == 0u) ? w1_ox : w1_h.x, (half_w == 0u) ? w1_oy : w1_h.y,
            (half_w == 0u) ? w1_oz : w1_h.z, (half_w == 0u) ? w1_ow : w1_h.w,
        };

        h_i32x8 iq0 = {0, 0, 0, 0, 0, 0, 0, 0}, iq1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 v = *(const uint4 *)&smA[buf][wave_m + lane16][(uint32_t)ks * 16u];
            h_i32x4 af = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            int b00, b01, b02, b03, b10, b11, b12, b13;
            hd_unpack_q4_u32_to_i8x8(w0_words[ks * 2 + 0], b00, b01);
            hd_unpack_q4_u32_to_i8x8(w0_words[ks * 2 + 1], b02, b03);
            hd_unpack_q4_u32_to_i8x8(w1_words[ks * 2 + 0], b10, b11);
            hd_unpack_q4_u32_to_i8x8(w1_words[ks * 2 + 1], b12, b13);
            h_i32x4 bf0 = {b00, b01, b02, b03};
            h_i32x4 bf1 = {b10, b11, b12, b13};
            iq0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf0, iq0, false);
            iq1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf1, iq1, false);
        }
        const float sc0 = hd_f16_to_f32((uint16_t)(sb0 & 0xFFFFu)), bi0 = hd_f16_to_f32((uint16_t)(sb0 >> 16u));
        const float sc1 = hd_f16_to_f32((uint16_t)(sb1 & 0xFFFFu)), bi1 = hd_f16_to_f32((uint16_t)(sb1 >> 16u));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t ml = wave_m + (uint32_t)(2 * i) + half_w;
            const float a_sc = smASc[buf][ml], sx = smSumX[buf][ml];
            acc[0][i] += fmaf(sc0 * a_sc, (float)iq0[i], bi0 * sx);
            acc[1][i] += fmaf(sc1 * a_sc, (float)iq1[i], bi1 * sx);
        }
        w0_h = nw0_h; w1_h = nw1_h; sb0 = nsb0; sb1 = nsb1;
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + (uint32_t)ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r = wave_m + (uint32_t)(2 * i) + half_w;
            if (r < r_len) {
                const uint32_t dst = scatter_order ? (uint32_t)scatter_order[r_base + r] : (r_base + r);
                Out[(size_t)dst * N + col] = acc[ni][i];
            }
        }
    }
}

/* =========================================================================
 * SiOQ v0.8 Grouped MoE BM=64, BN=64 Hoisted-i8 Wave32 iu8 WMMA (2x Weight Reuse!)
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_gu_m64_iu8_wmma(
    const int8_t   *__restrict__ XS_i8,
    const float    *__restrict__ XS_sc,
    const float    *__restrict__ XS_sum,
    const uint8_t  *__restrict__ Wg_codes,
    const uint32_t *__restrict__ Wg_sb,
    const uint8_t  *__restrict__ Wu_codes,
    const uint32_t *__restrict__ Wu_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    int8_t         *__restrict__ EA_i8,
    float          *__restrict__ EA_sc,
    float          *__restrict__ EA_sum,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 64, BN = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 32u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_str = K >> 1u;

    const size_t exp_w_off = (size_t)e * N * row_w_str;
    const size_t exp_s_off = (size_t)e * N * n_groups;
    const uint8_t  *wg_base = Wg_codes + exp_w_off;
    const uint32_t *sg_base = Wg_sb + exp_s_off;
    const uint8_t  *wu_base = Wu_codes + exp_w_off;
    const uint32_t *su_base = Wu_sb + exp_s_off;

    __shared__ union {
        struct {
            __attribute__((aligned(16))) int8_t smA[2][BM][64];
            float smASc[2][BM];
            float smSumX[2][BM];
        } k;
        float smEA[BM][64];
    } sm;

    h_f32x8 acc_g[2][2], acc_u[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc_g[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc_u[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

    const uint32_t ar = tid >> 1u;
    const uint32_t ah = tid & 1u;
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;
    const uint32_t swiz_row = lane16 & 3u;
    const bool xlive = (ar < r_len);
    const bool live1 = (wave_m + 16u < r_len);

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t k0 = g << 6u;

        uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = make_uint4(0u, 0u, 0u, 0u);
        if (xlive) {
            const uint4 *xp = (const uint4 *)(XS_i8 + (size_t)(r_base + ar) * K + k0 + ah * 32u);
            v0 = xp[0]; v1 = xp[1];
            if (ah == 0u) {
                const size_t sidx = (size_t)(r_base + ar) * n_groups + g;
                sm.k.smASc[buf][ar]  = XS_sc[sidx];
                sm.k.smSumX[buf][ar] = XS_sum[sidx];
            }
        } else if (ah == 0u) {
            sm.k.smASc[buf][ar] = 0.0f;
            sm.k.smSumX[buf][ar] = 0.0f;
        }
        *(uint4 *)&sm.k.smA[buf][ar][((ah * 2u + 0u) ^ (ar & 3u)) << 4u] = v0;
        *(uint4 *)&sm.k.smA[buf][ar][((ah * 2u + 1u) ^ (ar & 3u)) << 4u] = v1;

        const size_t w_k_off = (k0 >> 1u) + half_w * 16u;
        uint4 wg0_h = (gr0 < N) ? *(const uint4 *)(wg_base + (size_t)gr0 * row_w_str + w_k_off) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wg1_h = (gr1 < N) ? *(const uint4 *)(wg_base + (size_t)gr1 * row_w_str + w_k_off) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sbg0 = (gr0 < N) ? sg_base[(size_t)gr0 * n_groups + g] : 0u;
        uint32_t sbg1 = (gr1 < N) ? sg_base[(size_t)gr1 * n_groups + g] : 0u;
        __syncthreads();

        uint4 wu0_h = (gr0 < N) ? *(const uint4 *)(wu_base + (size_t)gr0 * row_w_str + w_k_off) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wu1_h = (gr1 < N) ? *(const uint4 *)(wu_base + (size_t)gr1 * row_w_str + w_k_off) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sbu0 = (gr0 < N) ? su_base[(size_t)gr0 * n_groups + g] : 0u;
        uint32_t sbu1 = (gr1 < N) ? su_base[(size_t)gr1 * n_groups + g] : 0u;

        {
            uint32_t g0_ox = __shfl_xor(wg0_h.x, 16, 32), g0_oy = __shfl_xor(wg0_h.y, 16, 32);
            uint32_t g0_oz = __shfl_xor(wg0_h.z, 16, 32), g0_ow = __shfl_xor(wg0_h.w, 16, 32);
            uint32_t g1_ox = __shfl_xor(wg1_h.x, 16, 32), g1_oy = __shfl_xor(wg1_h.y, 16, 32);
            uint32_t g1_oz = __shfl_xor(wg1_h.z, 16, 32), g1_ow = __shfl_xor(wg1_h.w, 16, 32);
            uint32_t g0_words[8] = {
                (half_w == 0u) ? wg0_h.x : g0_ox, (half_w == 0u) ? wg0_h.y : g0_oy,
                (half_w == 0u) ? wg0_h.z : g0_oz, (half_w == 0u) ? wg0_h.w : g0_ow,
                (half_w == 0u) ? g0_ox : wg0_h.x, (half_w == 0u) ? g0_oy : wg0_h.y,
                (half_w == 0u) ? g0_oz : wg0_h.z, (half_w == 0u) ? g0_ow : wg0_h.w,
            };
            uint32_t g1_words[8] = {
                (half_w == 0u) ? wg1_h.x : g1_ox, (half_w == 0u) ? wg1_h.y : g1_oy,
                (half_w == 0u) ? wg1_h.z : g1_oz, (half_w == 0u) ? wg1_h.w : g1_ow,
                (half_w == 0u) ? g1_ox : wg1_h.x, (half_w == 0u) ? g1_oy : wg1_h.y,
                (half_w == 0u) ? g1_oz : wg1_h.z, (half_w == 0u) ? g1_ow : wg1_h.w,
            };
            h_i32x8 iq00 = {0,0,0,0,0,0,0,0}, iq01 = {0,0,0,0,0,0,0,0};
            h_i32x8 iq10 = {0,0,0,0,0,0,0,0}, iq11 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t swiz = ((uint32_t)ks ^ swiz_row) << 4u;
                uint4 a0 = *(const uint4 *)&sm.k.smA[buf][wave_m + lane16][swiz];
                h_i32x4 af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                int b00, b01, b02, b03, b10, b11, b12, b13;
                hd_unpack_q4_u32_to_i8x8(g0_words[ks * 2 + 0], b00, b01);
                hd_unpack_q4_u32_to_i8x8(g0_words[ks * 2 + 1], b02, b03);
                hd_unpack_q4_u32_to_i8x8(g1_words[ks * 2 + 0], b10, b11);
                hd_unpack_q4_u32_to_i8x8(g1_words[ks * 2 + 1], b12, b13);
                h_i32x4 bf0 = {b00, b01, b02, b03};
                h_i32x4 bf1 = {b10, b11, b12, b13};
                iq00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq00, false);
                iq01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq01, false);
                if (live1) {
                    uint4 a1 = *(const uint4 *)&sm.k.smA[buf][wave_m + 16u + lane16][swiz];
                    h_i32x4 af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                    iq10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq10, false);
                    iq11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq11, false);
                }
            }
            const float sc0 = hd_f16_to_f32((uint16_t)(sbg0 & 0xFFFFu)), bi0 = hd_f16_to_f32((uint16_t)(sbg0 >> 16u));
            const float sc1 = hd_f16_to_f32((uint16_t)(sbg1 & 0xFFFFu)), bi1 = hd_f16_to_f32((uint16_t)(sbg1 >> 16u));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml0 = wave_m + (uint32_t)(2 * i) + half_w;
                const float a_sc0 = sm.k.smASc[buf][ml0], sx0 = sm.k.smSumX[buf][ml0];
                acc_g[0][0][i] += fmaf(sc0 * a_sc0, (float)iq00[i], bi0 * sx0);
                acc_g[0][1][i] += fmaf(sc1 * a_sc0, (float)iq01[i], bi1 * sx0);
                if (live1) {
                    const uint32_t ml1 = ml0 + 16u;
                    const float a_sc1 = sm.k.smASc[buf][ml1], sx1 = sm.k.smSumX[buf][ml1];
                    acc_g[1][0][i] += fmaf(sc0 * a_sc1, (float)iq10[i], bi0 * sx1);
                    acc_g[1][1][i] += fmaf(sc1 * a_sc1, (float)iq11[i], bi1 * sx1);
                }
            }
        }

        {
            uint32_t u0_ox = __shfl_xor(wu0_h.x, 16, 32), u0_oy = __shfl_xor(wu0_h.y, 16, 32);
            uint32_t u0_oz = __shfl_xor(wu0_h.z, 16, 32), u0_ow = __shfl_xor(wu0_h.w, 16, 32);
            uint32_t u1_ox = __shfl_xor(wu1_h.x, 16, 32), u1_oy = __shfl_xor(wu1_h.y, 16, 32);
            uint32_t u1_oz = __shfl_xor(wu1_h.z, 16, 32), u1_ow = __shfl_xor(wu1_h.w, 16, 32);
            uint32_t u0_words[8] = {
                (half_w == 0u) ? wu0_h.x : u0_ox, (half_w == 0u) ? wu0_h.y : u0_oy,
                (half_w == 0u) ? wu0_h.z : u0_oz, (half_w == 0u) ? wu0_h.w : u0_ow,
                (half_w == 0u) ? u0_ox : wu0_h.x, (half_w == 0u) ? u0_oy : wu0_h.y,
                (half_w == 0u) ? u0_oz : wu0_h.z, (half_w == 0u) ? u0_ow : wu0_h.w,
            };
            uint32_t u1_words[8] = {
                (half_w == 0u) ? wu1_h.x : u1_ox, (half_w == 0u) ? wu1_h.y : u1_oy,
                (half_w == 0u) ? wu1_h.z : u1_oz, (half_w == 0u) ? wu1_h.w : u1_ow,
                (half_w == 0u) ? u1_ox : wu1_h.x, (half_w == 0u) ? u1_oy : wu1_h.y,
                (half_w == 0u) ? u1_oz : wu1_h.z, (half_w == 0u) ? u1_ow : wu1_h.w,
            };
            h_i32x8 iq00 = {0,0,0,0,0,0,0,0}, iq01 = {0,0,0,0,0,0,0,0};
            h_i32x8 iq10 = {0,0,0,0,0,0,0,0}, iq11 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t swiz = ((uint32_t)ks ^ swiz_row) << 4u;
                uint4 a0 = *(const uint4 *)&sm.k.smA[buf][wave_m + lane16][swiz];
                h_i32x4 af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                int b00, b01, b02, b03, b10, b11, b12, b13;
                hd_unpack_q4_u32_to_i8x8(u0_words[ks * 2 + 0], b00, b01);
                hd_unpack_q4_u32_to_i8x8(u0_words[ks * 2 + 1], b02, b03);
                hd_unpack_q4_u32_to_i8x8(u1_words[ks * 2 + 0], b10, b11);
                hd_unpack_q4_u32_to_i8x8(u1_words[ks * 2 + 1], b12, b13);
                h_i32x4 bf0 = {b00, b01, b02, b03};
                h_i32x4 bf1 = {b10, b11, b12, b13};
                iq00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq00, false);
                iq01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq01, false);
                if (live1) {
                    uint4 a1 = *(const uint4 *)&sm.k.smA[buf][wave_m + 16u + lane16][swiz];
                    h_i32x4 af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                    iq10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq10, false);
                    iq11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq11, false);
                }
            }
            const float sc0 = hd_f16_to_f32((uint16_t)(sbu0 & 0xFFFFu)), bi0 = hd_f16_to_f32((uint16_t)(sbu0 >> 16u));
            const float sc1 = hd_f16_to_f32((uint16_t)(sbu1 & 0xFFFFu)), bi1 = hd_f16_to_f32((uint16_t)(sbu1 >> 16u));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml0 = wave_m + (uint32_t)(2 * i) + half_w;
                const float a_sc0 = sm.k.smASc[buf][ml0], sx0 = sm.k.smSumX[buf][ml0];
                acc_u[0][0][i] += fmaf(sc0 * a_sc0, (float)iq00[i], bi0 * sx0);
                acc_u[0][1][i] += fmaf(sc1 * a_sc0, (float)iq01[i], bi1 * sx0);
                if (live1) {
                    const uint32_t ml1 = ml0 + 16u;
                    const float a_sc1 = sm.k.smASc[buf][ml1], sx1 = sm.k.smSumX[buf][ml1];
                    acc_u[1][0][i] += fmaf(sc0 * a_sc1, (float)iq10[i], bi0 * sx1);
                    acc_u[1][1][i] += fmaf(sc1 * a_sc1, (float)iq11[i], bi1 * sx1);
                }
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint32_t lc = wave_n + (uint32_t)ni * 16u + lane16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                float gv = acc_g[mi][ni][i];
                sm.smEA[r][lc] = (r < r_len && bn + lc < N) ? hd_round_bf16((gv * hd_sigmoid(gv)) * acc_u[mi][ni][i]) : 0.0f;
            }
        }
    }
    __syncthreads();

    if (ar < r_len) {
        float4 xv[8];
        float psum = 0.0f, pmax = 0.0f;
        const float4 *sp = (const float4 *)&sm.smEA[ar][ah * 32u];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 v = sp[i];
            xv[i] = v;
            psum += (v.x + v.y) + (v.z + v.w);
            pmax = fmaxf(pmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        const float rsum = psum + __shfl_xor(psum, 1, 32);
        const float rmax = fmaxf(pmax, __shfl_xor(pmax, 1, 32));
        const float inv_sc = (rmax > 1e-12f) ? (127.0f / rmax) : 0.0f;
        const uint32_t n_ea_groups = N >> 6u;
        const uint32_t g_col = bn >> 6u;
        if (ah == 0u) {
            const size_t sidx = (size_t)(r_base + ar) * n_ea_groups + g_col;
            EA_sc[sidx]  = rmax * (1.0f / 127.0f);
            EA_sum[sidx] = rsum;
        }
        uint32_t *dst_u32 = (uint32_t *)(EA_i8 + (size_t)(r_base + ar) * N + bn + ah * 32u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst_u32[i] = hd_quant_f4_to_i8x4(xv[i], inv_sc);
    }
}

__global__ void __launch_bounds__(128) k_flint_hip_moe_q4_grouped_down_m64_iu8_wmma(
    const int8_t   *__restrict__ EA_i8,
    const float    *__restrict__ EA_sc,
    const float    *__restrict__ EA_sum,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    const int32_t  *__restrict__ scatter_order,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 64, BN = 64;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 32u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_str = K >> 1u;

    const uint8_t  *w_base = W_codes + (size_t)e * N * row_w_str;
    const uint32_t *s_base = W_sb + (size_t)e * N * n_groups;

    __shared__ __attribute__((aligned(16))) int8_t smA[2][BM][64];
    __shared__ float smASc[2][BM];
    __shared__ float smSumX[2][BM];

    h_f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t ar = tid >> 1u;
    const uint32_t ah = tid & 1u;
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;
    const uint32_t swiz_row = lane16 & 3u;
    const bool xlive = (ar < r_len);
    const bool live1 = (wave_m + 16u < r_len);

    uint4 w0_h = (gr0 < N) ? *(const uint4 *)(w_base + (size_t)gr0 * row_w_str + half_w * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_h = (gr1 < N) ? *(const uint4 *)(w_base + (size_t)gr1 * row_w_str + half_w * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sb0 = (gr0 < N) ? s_base[(size_t)gr0 * n_groups] : 0u;
    uint32_t sb1 = (gr1 < N) ? s_base[(size_t)gr1 * n_groups] : 0u;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t k0 = g << 6u;

        uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = make_uint4(0u, 0u, 0u, 0u);
        if (xlive) {
            const uint4 *xp = (const uint4 *)(EA_i8 + (size_t)(r_base + ar) * K + k0 + ah * 32u);
            v0 = xp[0]; v1 = xp[1];
            if (ah == 0u) {
                const size_t sidx = (size_t)(r_base + ar) * n_groups + g;
                smASc[buf][ar]  = EA_sc[sidx];
                smSumX[buf][ar] = EA_sum[sidx];
            }
        } else if (ah == 0u) {
            smASc[buf][ar] = 0.0f;
            smSumX[buf][ar] = 0.0f;
        }
        *(uint4 *)&smA[buf][ar][((ah * 2u + 0u) ^ (ar & 3u)) << 4u] = v0;
        *(uint4 *)&smA[buf][ar][((ah * 2u + 1u) ^ (ar & 3u)) << 4u] = v1;
        __syncthreads();

        uint4 nw0_h = make_uint4(0u, 0u, 0u, 0u), nw1_h = make_uint4(0u, 0u, 0u, 0u);
        uint32_t nsb0 = 0u, nsb1 = 0u;
        if (g + 1u < n_groups) {
            const size_t nk_off = ((g + 1u) << 5u) + half_w * 16u;
            if (gr0 < N) { nw0_h = *(const uint4 *)(w_base + (size_t)gr0 * row_w_str + nk_off); nsb0 = s_base[(size_t)gr0 * n_groups + g + 1u]; }
            if (gr1 < N) { nw1_h = *(const uint4 *)(w_base + (size_t)gr1 * row_w_str + nk_off); nsb1 = s_base[(size_t)gr1 * n_groups + g + 1u]; }
        }

        uint32_t w0_ox = __shfl_xor(w0_h.x, 16, 32), w0_oy = __shfl_xor(w0_h.y, 16, 32);
        uint32_t w0_oz = __shfl_xor(w0_h.z, 16, 32), w0_ow = __shfl_xor(w0_h.w, 16, 32);
        uint32_t w1_ox = __shfl_xor(w1_h.x, 16, 32), w1_oy = __shfl_xor(w1_h.y, 16, 32);
        uint32_t w1_oz = __shfl_xor(w1_h.z, 16, 32), w1_ow = __shfl_xor(w1_h.w, 16, 32);
        uint32_t w0_words[8] = {
            (half_w == 0u) ? w0_h.x : w0_ox, (half_w == 0u) ? w0_h.y : w0_oy,
            (half_w == 0u) ? w0_h.z : w0_oz, (half_w == 0u) ? w0_h.w : w0_ow,
            (half_w == 0u) ? w0_ox : w0_h.x, (half_w == 0u) ? w0_oy : w0_h.y,
            (half_w == 0u) ? w0_oz : w0_h.z, (half_w == 0u) ? w0_ow : w0_h.w,
        };
        uint32_t w1_words[8] = {
            (half_w == 0u) ? w1_h.x : w1_ox, (half_w == 0u) ? w1_h.y : w1_oy,
            (half_w == 0u) ? w1_h.z : w1_oz, (half_w == 0u) ? w1_h.w : w1_ow,
            (half_w == 0u) ? w1_ox : w1_h.x, (half_w == 0u) ? w1_oy : w1_h.y,
            (half_w == 0u) ? w1_oz : w1_h.z, (half_w == 0u) ? w1_ow : w1_h.w,
        };

        h_i32x8 iq00 = {0,0,0,0,0,0,0,0}, iq01 = {0,0,0,0,0,0,0,0};
        h_i32x8 iq10 = {0,0,0,0,0,0,0,0}, iq11 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t swiz = ((uint32_t)ks ^ swiz_row) << 4u;
            uint4 a0 = *(const uint4 *)&smA[buf][wave_m + lane16][swiz];
            h_i32x4 af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
            int b00, b01, b02, b03, b10, b11, b12, b13;
            hd_unpack_q4_u32_to_i8x8(w0_words[ks * 2 + 0], b00, b01);
            hd_unpack_q4_u32_to_i8x8(w0_words[ks * 2 + 1], b02, b03);
            hd_unpack_q4_u32_to_i8x8(w1_words[ks * 2 + 0], b10, b11);
            hd_unpack_q4_u32_to_i8x8(w1_words[ks * 2 + 1], b12, b13);
            h_i32x4 bf0 = {b00, b01, b02, b03};
            h_i32x4 bf1 = {b10, b11, b12, b13};
            iq00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq00, false);
            iq01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq01, false);
            if (live1) {
                uint4 a1 = *(const uint4 *)&smA[buf][wave_m + 16u + lane16][swiz];
                h_i32x4 af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                iq10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq10, false);
                iq11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq11, false);
            }
        }
        const float sc0 = hd_f16_to_f32((uint16_t)(sb0 & 0xFFFFu)), bi0 = hd_f16_to_f32((uint16_t)(sb0 >> 16u));
        const float sc1 = hd_f16_to_f32((uint16_t)(sb1 & 0xFFFFu)), bi1 = hd_f16_to_f32((uint16_t)(sb1 >> 16u));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t ml0 = wave_m + (uint32_t)(2 * i) + half_w;
            const float a_sc0 = smASc[buf][ml0], sx0 = smSumX[buf][ml0];
            acc[0][0][i] += fmaf(sc0 * a_sc0, (float)iq00[i], bi0 * sx0);
            acc[0][1][i] += fmaf(sc1 * a_sc0, (float)iq01[i], bi1 * sx0);
            if (live1) {
                const uint32_t ml1 = ml0 + 16u;
                const float a_sc1 = smASc[buf][ml1], sx1 = smSumX[buf][ml1];
                acc[1][0][i] += fmaf(sc0 * a_sc1, (float)iq10[i], bi0 * sx1);
                acc[1][1][i] += fmaf(sc1 * a_sc1, (float)iq11[i], bi1 * sx1);
            }
        }
        w0_h = nw0_h; w1_h = nw1_h; sb0 = nsb0; sb1 = nsb1;
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + (uint32_t)ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (mi == 1 && !live1) continue;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                if (r < r_len) {
                    const uint32_t dst = scatter_order ? (uint32_t)scatter_order[r_base + r] : (r_base + r);
                    Out[(size_t)dst * N + col] = acc[mi][ni][i];
                }
            }
        }
    }
}

/* =========================================================================
 * 3. Elementwise, Norms, SwiGLU, Router, QK Prep+RoPE, SWA/Full Attention
 * ========================================================================= */

__global__ void k_flint_hip_embed_bf16(
    const uint32_t *__restrict__ ids,
    const uint16_t *__restrict__ embed,
    float          *__restrict__ out,
    uint32_t rows, uint32_t hidden) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= hidden) return;
    const uint32_t tid = ids[r];
    out[(size_t)r * hidden + c] = hd_bf16_to_f32(embed[(size_t)tid * hidden + c]);
}

__global__ void k_flint_hip_rms_norm(
    const float    *__restrict__ in,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, float eps) {
    __shared__ float part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    const float *x = in + (size_t)row * width;
    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float v = x[i];
        sum = fmaf(v, v, sum);
    }
    sum = hd_wave_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = hd_round_bf16(x[i] * inv * hd_bf16_to_f32(w[i]));
    }
}

__global__ void k_flint_hip_add_norm(
    float          *__restrict__ R,
    const float    *__restrict__ X,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, float eps) {
    __shared__ float part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    float *r_row = R + (size_t)row * width;
    const float *x_row = X + (size_t)row * width;
    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float v = r_row[i] + x_row[i];
        r_row[i] = v;
        sum = fmaf(v, v, sum);
    }
    if (!w || !out) return;
    sum = hd_wave_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = hd_round_bf16(r_row[i] * inv * hd_bf16_to_f32(w[i]));
    }
}

__global__ void k_flint_hip_moe_add_norm(
    float          *__restrict__ R,
    const float    *__restrict__ EY,
    const float    *__restrict__ wts,
    const float    *__restrict__ shared,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, uint32_t topk, float eps) {
    __shared__ float part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    float *r_row = R + (size_t)row * width;
    const float *sh_row = shared + (size_t)row * width;
    float local_w[8];
    for (uint32_t j = 0; j < topk; ++j) local_w[j] = wts[row * topk + j];
    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float routed = 0.0f;
        for (uint32_t j = 0; j < topk; ++j) {
            routed = fmaf(local_w[j], EY[((size_t)row * topk + j) * width + i], routed);
        }
        float v = r_row[i] + routed + sh_row[i];
        r_row[i] = v;
        sum = fmaf(v, v, sum);
    }
    if (!w || !out) return;
    sum = hd_wave_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = hd_round_bf16(r_row[i] * inv * hd_bf16_to_f32(w[i]));
    }
}

__global__ void k_flint_hip_swiglu_gu(
    const float *__restrict__ GU, float *__restrict__ A, uint32_t rows, uint32_t inter) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= inter) return;
    const size_t base = (size_t)r * 2u * inter + c;
    const float g = GU[base];
    A[(size_t)r * inter + c] = hd_round_bf16((g * hd_sigmoid(g)) * GU[base + inter]);
}

__global__ void k_flint_hip_swiglu_pair(
    const float *__restrict__ G, const float *__restrict__ U, float *__restrict__ A,
    uint32_t rows, uint32_t inter) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= inter) return;
    const size_t i = (size_t)r * inter + c;
    const float g = G[i];
    A[i] = hd_round_bf16((g * hd_sigmoid(g)) * U[i]);
}

/* Fused Route-Pick + Wave32 LDS/Ballot Tile Builder for M=2..8 (eliminates 47 launches/step, 0-ULP exact!) */
__global__ void __launch_bounds__(256) k_flint_hip_route_pick_build_tiles_small(
    const float *__restrict__ L,
    int32_t     *__restrict__ PICK,
    float       *__restrict__ W,
    int32_t     *__restrict__ order,
    int32_t     *__restrict__ tile_exp,
    int32_t     *__restrict__ tile_start,
    int32_t     *__restrict__ tile_len,
    int32_t     *__restrict__ num_tiles,
    uint32_t rows, uint32_t experts, uint32_t topk) {
    __shared__ int32_t s_pick[48];
    __shared__ int32_t s_exps[48];
    __shared__ int32_t s_cnts[48];
    __shared__ int32_t s_starts[48];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;

    if (wave < rows) {
        float sc[8];
        uint32_t taken = 0u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t id = j * 32u + lane;
            if (id < experts) { sc[j] = hd_sigmoid(L[(size_t)wave * experts + id]); }
            else { sc[j] = -INFINITY; taken |= (1u << j); }
        }
        float best_w[8];
        for (uint32_t k = 0u; k < topk; ++k) {
            float best = -INFINITY;
            uint32_t bid = experts;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t id = j * 32u + lane;
                if (!(taken & (1u << j)) && (sc[j] > best || (sc[j] == best && id < bid))) {
                    best = sc[j]; bid = id;
                }
            }
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                float ob = __shfl_xor(best, off, 32);
                uint32_t oi = __shfl_xor(bid, off, 32);
                if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
            }
            best_w[k] = best;
            if ((bid & 31u) == lane) taken |= (1u << (bid >> 5u));
            if (lane == 0u) {
                s_pick[wave * topk + k] = (int32_t)bid;
                PICK[wave * topk + k] = (int32_t)bid;
            }
        }
        if (lane == 0u) {
            float total = 0.0f;
            for (uint32_t k = 0u; k < topk; ++k) total += best_w[k];
            const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
            for (uint32_t k = 0u; k < topk; ++k) W[wave * topk + k] = best_w[k] * inv;
        }
    }
    __syncthreads();

    if (wave == 0u) {
        const uint32_t slots = rows * topk;
        int32_t my_exp0 = -1, my_exp1 = -1;
        int32_t my_cnt0 = 0,  my_cnt1 = 0;
        uint32_t nt = 0u;
        for (uint32_t i = 0u; i < slots; ++i) {
            const int32_t e = s_pick[i];
            uint64_t m0 = __ballot(lane < nt && my_exp0 == e);
            int32_t found = (m0 != 0ULL) ? (__ffsll((long long)m0) - 1) : -1;
            if (found < 0 && nt > 32u) {
                uint64_t m1 = __ballot((lane + 32u) < nt && my_exp1 == e);
                if (m1 != 0ULL) found = 32 + (__ffsll((long long)m1) - 1);
            }
            if (found >= 0) {
                if ((int32_t)lane == found) my_cnt0++;
                else if ((int32_t)(lane + 32u) == found) my_cnt1++;
            } else {
                if (lane == nt) { my_exp0 = e; my_cnt0 = 1; }
                else if (lane + 32u == nt) { my_exp1 = e; my_cnt1 = 1; }
                ++nt;
            }
        }
        /* Inclusive/exclusive prefix sum of counts via LDS in wave 0 */
        s_cnts[lane] = my_cnt0;
        if (lane < 16u) s_cnts[lane + 32u] = my_cnt1;
        __threadfence_block();
        if (lane == 0u) {
            int32_t sum = 0;
            for (uint32_t j = 0u; j < nt; ++j) {
                s_starts[j] = sum;
                sum += s_cnts[j];
            }
            num_tiles[0] = (int32_t)nt;
        }
        __threadfence_block();
        int32_t my_st0 = s_starts[lane];
        int32_t my_st1 = (lane < 16u) ? s_starts[lane + 32u] : 0;
        if (lane < nt) {
            tile_exp[lane]   = my_exp0;
            tile_start[lane] = my_st0;
            tile_len[lane]   = my_cnt0;
        }
        if (lane + 32u < nt) {
            tile_exp[lane + 32u]   = my_exp1;
            tile_start[lane + 32u] = my_st1;
            tile_len[lane + 32u]   = my_cnt1;
        }
        for (uint32_t i = 0u; i < slots; ++i) {
            const int32_t e = s_pick[i];
            uint64_t m0 = __ballot(lane < nt && my_exp0 == e);
            int32_t j = (m0 != 0ULL) ? (__ffsll((long long)m0) - 1) : -1;
            if (j < 0 && nt > 32u) {
                uint64_t m1 = __ballot((lane + 32u) < nt && my_exp1 == e);
                if (m1 != 0ULL) j = 32 + (__ffsll((long long)m1) - 1);
            }
            if ((int32_t)lane == j) {
                order[my_st0++] = (int32_t)i;
            } else if ((int32_t)(lane + 32u) == j) {
                order[my_st1++] = (int32_t)i;
            }
        }
    }
}

__global__ void k_flint_hip_route_pick(
    const float *__restrict__ L, int32_t *__restrict__ PICK, float *__restrict__ W,
    uint32_t rows, uint32_t experts, uint32_t topk) {
    const uint32_t row  = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    float sc[8];
    uint32_t taken = 0u;
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t id = j * 32u + lane;
        if (id < experts) { sc[j] = hd_sigmoid(L[(size_t)row * experts + id]); }
        else { sc[j] = -INFINITY; taken |= (1u << j); }
    }
    float best_w[16];
    for (uint32_t k = 0u; k < topk; ++k) {
        float best = -INFINITY;
        uint32_t bid = experts;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t id = j * 32u + lane;
            if (!(taken & (1u << j)) && (sc[j] > best || (sc[j] == best && id < bid))) {
                best = sc[j]; bid = id;
            }
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ob = __shfl_xor(best, off, 32);
            uint32_t oi = __shfl_xor(bid, off, 32);
            if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
        }
        best_w[k] = best;
        if ((bid & 31u) == lane) taken |= (1u << (bid >> 5u));
        if (lane == 0u) PICK[row * topk + k] = (int32_t)bid;
    }
    if (lane == 0u) {
        float total = 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) total += best_w[k];
        const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) W[row * topk + k] = best_w[k] * inv;
    }
}

__global__ void k_flint_hip_qk_prep(
    const float     *__restrict__ QKV,
    const uint16_t  *__restrict__ qw,
    const uint16_t  *__restrict__ kw,
    float           *__restrict__ QN,
    uint16_t        *__restrict__ KC_single,
    uint16_t        *__restrict__ VC_single,
    uint16_t *const *__restrict__ KC_ptrs,
    uint16_t *const *__restrict__ VC_ptrs,
    const int32_t   *__restrict__ d_pos,
    uint32_t pos_add,
    uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t dim,
    uint32_t ring, uint32_t use_rope, float eps, float theta) {
    const uint32_t unit = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (unit >= heads + kv_heads || row >= rows) return;

    const bool is_q = (unit < heads);
    const uint32_t head = is_q ? unit : (unit - heads);
    const uint32_t stride = (heads + 2u * kv_heads) * dim;
    const float *src = QKV + (size_t)row * stride + (is_q ? 0u : heads * dim) + (size_t)head * dim;
    const uint16_t *w = is_q ? qw : kw;

    const uint32_t pos = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + pos_add + row);
    const size_t slot  = ring ? (size_t)(pos % ring) : (size_t)pos;
    const size_t kvw   = (size_t)kv_heads * dim;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = src[lane + 32u * j]; sum = fmaf(v[j], v[j], sum); }
    const float inv = rsqrtf(hd_wave_sum_bcast(sum) / (float)dim + eps);

    __shared__ float nrm[128];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        nrm[d] = v[j] * inv * hd_bf16_to_f32(w[d]);
    }
    __syncthreads();

    const uint32_t half_dim = dim >> 1u;
    const float fpos = (float)pos;
    const float log2_theta = log2f(theta);

    if (is_q) {
        float *dst = QN + ((size_t)row * heads + head) * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = lane + 32u * j;
            if (!use_rope) { dst[d] = nrm[d]; }
            else {
                uint32_t i = d % half_dim;
                float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
                float c = cosf(angle), s = sinf(angle);
                float re = nrm[i], im = nrm[i + half_dim];
                dst[d] = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
            }
        }
    } else {
        uint16_t *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
        uint16_t *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
        uint16_t *kd = KC + slot * kvw + (size_t)head * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = lane + 32u * j;
            float val;
            if (!use_rope) { val = nrm[d]; }
            else {
                uint32_t i = d % half_dim;
                float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
                float c = cosf(angle), s = sinf(angle);
                float re = nrm[i], im = nrm[i + half_dim];
                val = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
            }
            kd[d] = hd_f32_to_bf16_u16(val);
        }
        const float *vs = QKV + (size_t)row * stride + (heads + kv_heads) * dim + (size_t)head * dim;
        uint16_t *vd = VC + slot * kvw + (size_t)head * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) vd[lane + 32u * j] = hd_f32_to_bf16_u16(vs[lane + 32u * j]);
    }
}

__global__ void k_flint_hip_decode_attn_split(
    const float     *__restrict__ QN,
    const uint16_t  *__restrict__ KC_single,
    const uint16_t  *__restrict__ VC_single,
    uint16_t *const *__restrict__ KC_ptrs,
    uint16_t *const *__restrict__ VC_ptrs,
    const int32_t   *__restrict__ d_pos,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, uint32_t num_splits, float scale) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t g     = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p  = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t lo = (window > 0u && p + 1u > window) ? (p + 1u - window) : 0u;
    const uint32_t hi = p + 1u;
    const uint32_t total_keys = hi - lo;

    const uint32_t per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint32_t from = lo + split * per_split;
    const uint32_t to   = (from + per_split < hi) ? (from + per_split) : hi;

    const size_t slot_out = ((size_t)head * rows + row) * num_splits + split;
    if (from >= to) {
        if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
        *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint16_t *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
    const uint16_t *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
    const size_t ld = (size_t)kv_heads * 128u;

    const float4 qv4 = *(const float4 *)(QN + ((size_t)row * heads + head) * 128u + lane * 4u);
    const float q0 = qv4.x * scale, q1 = qv4.y * scale, q2 = qv4.z * scale, q3 = qv4.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    __shared__ uint16_t smK[8][128];
    __shared__ uint16_t smV[8][128];
    const uint32_t tid = threadIdx.x;

    for (uint32_t k0 = from; k0 < to; k0 += 8u) {
        const uint32_t cnt = (to - k0 < 8u) ? (to - k0) : 8u;
        const uint32_t kr = tid >> 5u;
        const uint32_t kc = (tid & 31u) << 2u;
        if (kr < cnt) {
            const uint32_t pos_k = k0 + kr;
            const size_t at = (size_t)(ring ? (pos_k % ring) : pos_k) * ld + (size_t)kv * 128u + kc;
            *(uint2 *)&smK[kr][kc] = *(const uint2 *)(KC + at);
            *(uint2 *)&smV[kr][kc] = *(const uint2 *)(VC + at);
        }
        __syncthreads();

        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint2 kv_pk = *(const uint2 *)&smK[u][lane * 4u];
            float dot = q0 * hd_bf16_to_f32(kv_pk.x & 0xFFFFu) + q1 * hd_bf16_to_f32(kv_pk.x >> 16u)
                      + q2 * hd_bf16_to_f32(kv_pk.y & 0xFFFFu) + q3 * hd_bf16_to_f32(kv_pk.y >> 16u);
            float sc = hd_wave_sum_bcast(dot);
            float peak = fmaxf(top, sc);
            float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
            float w = expf(sc - peak);
            mass = mass * rsc + w;
            a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
            const uint2 vv_pk = *(const uint2 *)&smV[u][lane * 4u];
            a0 = fmaf(w, hd_bf16_to_f32(vv_pk.x & 0xFFFFu), a0);
            a1 = fmaf(w, hd_bf16_to_f32(vv_pk.x >> 16u), a1);
            a2 = fmaf(w, hd_bf16_to_f32(vv_pk.y & 0xFFFFu), a2);
            a3 = fmaf(w, hd_bf16_to_f32(vv_pk.y >> 16u), a3);
            top = peak;
        }
        __syncthreads();
    }

    if (lane == 0u) { PM[slot_out] = top; PL[slot_out] = mass; }
    *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0, a1, a2, a3);
}

__global__ void k_flint_hip_decode_attn_merge(
    const float    *__restrict__ PM,
    const float    *__restrict__ PL,
    const float    *__restrict__ PO,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t rows, uint32_t heads, uint32_t num_splits) {
    const uint32_t head = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t d    = threadIdx.x;
    if (head >= heads || row >= rows || d >= 128u) return;

    const size_t at = (size_t)head * rows + row;
    const float *ms = PM + at * num_splits;
    const float *ls = PL + at * num_splits;
    const float sink = hd_bf16_to_f32(sinks[head]);

    float top = sink;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (ls[s] > 0.0f) top = fmaxf(top, ms[s]);
    }
    float total = expf(sink - top);
    float acc = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float l = ls[s];
        if (l > 0.0f) {
            float f = expf(ms[s] - top);
            total += l * f;
            acc = fmaf(f, PO[(at * num_splits + s) * 128u + d], acc);
        }
    }
    O[((size_t)row * heads + head) * 128u + d] = hd_round_bf16(acc / total);
}

/* Wave32 Prefill FlashAttention (8 GQA heads/CTA, shared KV tile, SWA-513 ring + learned sinks!) */
__global__ void __launch_bounds__(256) k_flint_hip_prefill_flash(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ KC,
    const uint16_t *__restrict__ VC,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t rows, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, float scale) {
    /* 1 CTA per (row, kv_head): 8 waves = 8 GQA query heads sharing smK/smV[16][128]! */
    const uint32_t row = blockIdx.x;
    const uint32_t kv  = blockIdx.y;
    if (row >= rows || kv >= kv_heads) return;

    const uint32_t g    = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = heads / kv_heads;
    const uint32_t head = kv * G + g;

    const uint32_t p  = start_pos + row;
    const uint32_t lo = (window > 0u && p + 1u > window) ? (p + 1u - window) : 0u;
    const uint32_t hi = p + 1u;
    const size_t ld   = (size_t)kv_heads * 128u;

    const float4 qv4 = *(const float4 *)(QN + ((size_t)row * heads + head) * 128u + lane * 4u);
    const float q0 = qv4.x * scale, q1 = qv4.y * scale, q2 = qv4.z * scale, q3 = qv4.w * scale;

    float top = hd_bf16_to_f32(sinks[head]);
    float mass = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ uint16_t smK[16][128];
    __shared__ uint16_t smV[16][128];
    const uint32_t tid = threadIdx.x;

    for (uint32_t k0 = lo; k0 < hi; k0 += 16u) {
        const uint32_t cnt = (hi - k0 < 16u) ? (hi - k0) : 16u;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint32_t kr = step * 8u + (tid >> 5u);
            const uint32_t kc = (tid & 31u) << 2u;
            if (kr < cnt) {
                const uint32_t pos_k = k0 + kr;
                const size_t at = (size_t)(ring ? (pos_k % ring) : pos_k) * ld + (size_t)kv * 128u + kc;
                *(uint2 *)&smK[kr][kc] = *(const uint2 *)(KC + at);
                *(uint2 *)&smV[kr][kc] = *(const uint2 *)(VC + at);
            }
        }
        __syncthreads();

        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint2 kv_pk = *(const uint2 *)&smK[u][lane * 4u];
            float dot = q0 * hd_bf16_to_f32(kv_pk.x & 0xFFFFu) + q1 * hd_bf16_to_f32(kv_pk.x >> 16u)
                      + q2 * hd_bf16_to_f32(kv_pk.y & 0xFFFFu) + q3 * hd_bf16_to_f32(kv_pk.y >> 16u);
            float sc = hd_wave_sum_bcast(dot);
            float peak = fmaxf(top, sc);
            float rsc = expf(top - peak);
            float w = expf(sc - peak);
            mass = mass * rsc + w;
            a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
            const uint2 vv_pk = *(const uint2 *)&smV[u][lane * 4u];
            a0 = fmaf(w, hd_bf16_to_f32(vv_pk.x & 0xFFFFu), a0);
            a1 = fmaf(w, hd_bf16_to_f32(vv_pk.x >> 16u), a1);
            a2 = fmaf(w, hd_bf16_to_f32(vv_pk.y & 0xFFFFu), a2);
            a3 = fmaf(w, hd_bf16_to_f32(vv_pk.y >> 16u), a3);
            top = peak;
        }
        __syncthreads();
    }

    const float inv_m = 1.0f / mass;
    *(float4 *)(O + ((size_t)row * heads + head) * 128u + lane * 4u) = make_float4(
        hd_round_bf16(a0 * inv_m), hd_round_bf16(a1 * inv_m),
        hd_round_bf16(a2 * inv_m), hd_round_bf16(a3 * inv_m));
}

/* =========================================================================
 * 3B. R2-3b Q8_g64 Global NoPE KV Cache + R2-3c 4-Head Tiled WMMA FlashAttn
 * ========================================================================= */

__device__ __forceinline__ float hd_wave_max_bcast(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float hd_wave_min_bcast(float v) {
    v = fminf(v, __shfl_xor(v, 16, 32));
    v = fminf(v, __shfl_xor(v, 8, 32));
    v = fminf(v, __shfl_xor(v, 4, 32));
    v = fminf(v, __shfl_xor(v, 2, 32));
    v = fminf(v, __shfl_xor(v, 1, 32));
    return v;
}

__global__ void k_flint_hip_qk_prep_q8(
    const float     *__restrict__ QKV,
    const uint16_t  *__restrict__ qw,
    const uint16_t  *__restrict__ kw,
    float           *__restrict__ QN,
    int8_t          *__restrict__ KC_q8_single,
    int8_t          *__restrict__ VC_q8_single,
    uint16_t        *__restrict__ KS_single,
    uint16_t        *__restrict__ VS_single,
    int8_t *const   *__restrict__ KC_q8_ptrs,
    int8_t *const   *__restrict__ VC_q8_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const int32_t   *__restrict__ d_pos,
    uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t dim,
    float eps) {
    /* Used strictly for Global NoPE layers (use_rope=0, ring=0, dim=128) */
    const uint32_t unit = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (unit >= heads + kv_heads || row >= rows) return;

    const bool is_q = (unit < heads);
    const uint32_t head = is_q ? unit : (unit - heads);
    const uint32_t stride = (heads + 2u * kv_heads) * dim;
    const float *src = QKV + (size_t)row * stride + (is_q ? 0u : heads * dim) + (size_t)head * dim;
    const uint16_t *w = is_q ? qw : kw;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = src[lane + 32u * j]; sum = fmaf(v[j], v[j], sum); }
    const float inv = rsqrtf(hd_wave_sum_bcast(sum) / (float)dim + eps);

    float nrm[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        nrm[j] = v[j] * inv * hd_bf16_to_f32(w[d]);
    }

    if (is_q) {
        float *dst = QN + ((size_t)row * heads + head) * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + 32u * j] = nrm[j];
    } else {
        const size_t pos = KC_q8_ptrs ? (size_t)d_pos[row] : ((size_t)d_pos[0] + row);
        const size_t kvw = (size_t)kv_heads * dim;
        int8_t   *KC = KC_q8_ptrs ? KC_q8_ptrs[row] : KC_q8_single;
        int8_t   *VC = VC_q8_ptrs ? VC_q8_ptrs[row] : VC_q8_single;
        uint16_t *KS = KS_ptrs    ? KS_ptrs[row]    : KS_single;
        uint16_t *VS = VS_ptrs    ? VS_ptrs[row]    : VS_single;

        /* Quantize K in four 32-element groups (Q8_g32): j=0..3 each span 32 lanes = 1 exact group! */
        float km0 = hd_wave_max_bcast(fabsf(nrm[0]));
        float km1 = hd_wave_max_bcast(fabsf(nrm[1]));
        float km2 = hd_wave_max_bcast(fabsf(nrm[2]));
        float km3 = hd_wave_max_bcast(fabsf(nrm[3]));
        float ki0 = (km0 > 1e-12f) ? (127.0f / km0) : 0.0f;
        float ki1 = (km1 > 1e-12f) ? (127.0f / km1) : 0.0f;
        float ki2 = (km2 > 1e-12f) ? (127.0f / km2) : 0.0f;
        float ki3 = (km3 > 1e-12f) ? (127.0f / km3) : 0.0f;
        int8_t *kd = KC + pos * kvw + (size_t)head * dim;
        kd[lane +  0u] = (int8_t)max(-127, min(127, __float2int_rn(nrm[0] * ki0)));
        kd[lane + 32u] = (int8_t)max(-127, min(127, __float2int_rn(nrm[1] * ki1)));
        kd[lane + 64u] = (int8_t)max(-127, min(127, __float2int_rn(nrm[2] * ki2)));
        kd[lane + 96u] = (int8_t)max(-127, min(127, __float2int_rn(nrm[3] * ki3)));
        if (lane == 0u) {
            uint16_t *ksd = KS + (pos * kv_heads + head) * 4u;
            ksd[0] = hd_f32_to_f16_u16(km0 * (1.0f / 127.0f));
            ksd[1] = hd_f32_to_f16_u16(km1 * (1.0f / 127.0f));
            ksd[2] = hd_f32_to_f16_u16(km2 * (1.0f / 127.0f));
            ksd[3] = hd_f32_to_f16_u16(km3 * (1.0f / 127.0f));
        }

        /* Quantize V in four 32-element groups (Q8_g32) */
        const float *vs = QKV + (size_t)row * stride + (heads + kv_heads) * dim + (size_t)head * dim;
        float vv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) vv[j] = vs[lane + 32u * j];
        float vm0 = hd_wave_max_bcast(fabsf(vv[0]));
        float vm1 = hd_wave_max_bcast(fabsf(vv[1]));
        float vm2 = hd_wave_max_bcast(fabsf(vv[2]));
        float vm3 = hd_wave_max_bcast(fabsf(vv[3]));
        float vi0 = (vm0 > 1e-12f) ? (127.0f / vm0) : 0.0f;
        float vi1 = (vm1 > 1e-12f) ? (127.0f / vm1) : 0.0f;
        float vi2 = (vm2 > 1e-12f) ? (127.0f / vm2) : 0.0f;
        float vi3 = (vm3 > 1e-12f) ? (127.0f / vm3) : 0.0f;
        int8_t *vd = VC + pos * kvw + (size_t)head * dim;
        vd[lane +  0u] = (int8_t)max(-127, min(127, __float2int_rn(vv[0] * vi0)));
        vd[lane + 32u] = (int8_t)max(-127, min(127, __float2int_rn(vv[1] * vi1)));
        vd[lane + 64u] = (int8_t)max(-127, min(127, __float2int_rn(vv[2] * vi2)));
        vd[lane + 96u] = (int8_t)max(-127, min(127, __float2int_rn(vv[3] * vi3)));
        if (lane == 0u) {
            uint16_t *vsd = VS + (pos * kv_heads + head) * 4u;
            vsd[0] = hd_f32_to_f16_u16(vm0 * (1.0f / 127.0f));
            vsd[1] = hd_f32_to_f16_u16(vm1 * (1.0f / 127.0f));
            vsd[2] = hd_f32_to_f16_u16(vm2 * (1.0f / 127.0f));
            vsd[3] = hd_f32_to_f16_u16(vm3 * (1.0f / 127.0f));
        }
    }
}

/* R2-3b: Zero-Spill Register-Prefetched Q8_g32 Wave32 Decode Split Attention (BKV=16 const, sp=40 -> 144+ GB/s!) */
__global__ void __launch_bounds__(256) k_flint_hip_decode_attn_split_q8(
    const float     *__restrict__ QN,
    const int8_t    *__restrict__ KC_q8_single,
    const int8_t    *__restrict__ VC_q8_single,
    const uint16_t  *__restrict__ KS_single,
    const uint16_t  *__restrict__ VS_single,
    int8_t *const   *__restrict__ KC_q8_ptrs,
    int8_t *const   *__restrict__ VC_q8_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const uint16_t  *__restrict__ sinks,
    const int32_t   *__restrict__ d_pos,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t num_splits, float scale) {
    (void)sinks;
    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t g     = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t grp   = lane >> 3u; /* 0..3 -> 32-elem group */
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p  = KC_q8_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t hi = p + 1u;
    const uint32_t per_split = (hi + num_splits - 1u) / num_splits;
    const uint32_t from = split * per_split;
    const uint32_t to   = (from + per_split < hi) ? (from + per_split) : hi;

    const size_t slot_out = ((size_t)head * rows + row) * num_splits + split;
    if (from >= to) {
        if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
        *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const int8_t   *KC = KC_q8_ptrs ? KC_q8_ptrs[row] : KC_q8_single;
    const int8_t   *VC = VC_q8_ptrs ? VC_q8_ptrs[row] : VC_q8_single;
    const uint16_t *KS = KS_ptrs    ? KS_ptrs[row]    : KS_single;
    const uint16_t *VS = VS_ptrs    ? VS_ptrs[row]    : VS_single;
    const size_t ld = (size_t)kv_heads * 128u;
    constexpr float LOG2E = 1.4426950408889634f;

    const float4 qv4 = *(const float4 *)(QN + ((size_t)row * heads + head) * 128u + lane * 4u);
    const float q0 = qv4.x * scale, q1 = qv4.y * scale, q2 = qv4.z * scale, q3 = qv4.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    /* v0.8 Double-buffered single-barrier Q8_g32 decode attention (cuts barriers 2->1 per 16 keys!) */
    __shared__ int8_t smK[2][16][128];
    __shared__ int8_t smV[2][16][128];
    __shared__ float  smKS[2][16][4];
    __shared__ float  smVS[2][16][4];
    const uint32_t tid = threadIdx.x;
    const bool is_v = (tid >= 128u);
    const uint32_t lt = tid & 127u;
    const uint32_t kr = lt >> 3u;         /* 0..15 */
    const uint32_t kc = (lt & 7u) << 4u;  /* 0, 16, .., 112 */
    const int8_t   *base_kv = (is_v ? VC : KC) + (size_t)kv * 128u + kc;
    const uint16_t *base_sc = (is_v ? VS : KS) + (size_t)kv * 4u + (lt & 3u);
    const bool load_sc = ((lt & 7u) < 4u);

    uint4 kv_reg = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc_reg = 0u;
    if (from + kr < to) {
        const uint32_t pk = from + kr;
        kv_reg = *(const uint4 *)(base_kv + (size_t)pk * ld);
        if (load_sc) sc_reg = base_sc[(size_t)pk * kv_heads * 4u];
    }

    uint32_t k0 = from;
    uint32_t stage = 0u;
    for (; k0 + 16u <= to; k0 += 16u, stage ^= 1u) {
        int8_t *dst_sm = is_v ? &smV[stage][kr][kc] : &smK[stage][kr][kc];
        float  *dst_sc = is_v ? &smVS[stage][kr][lt & 3u] : &smKS[stage][kr][lt & 3u];
        *(uint4 *)dst_sm = kv_reg;
        if (load_sc) *dst_sc = hd_f16_to_f32(sc_reg);
        __syncthreads();

        const uint32_t nk0 = k0 + 16u;
        if (nk0 + kr < to) {
            const uint32_t pk = nk0 + kr;
            kv_reg = *(const uint4 *)(base_kv + (size_t)pk * ld);
            if (load_sc) sc_reg = base_sc[(size_t)pk * kv_heads * 4u];
        }

        float sc_tile[16];
        float tile_max = -INFINITY;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            const uint32_t kp = *(const uint32_t *)&smK[stage][u][lane * 4u];
            float dot = (q0 * (float)(int8_t)(kp & 0xFFu) + q1 * (float)(int8_t)((kp >> 8u) & 0xFFu)
                       + q2 * (float)(int8_t)((kp >> 16u) & 0xFFu) + q3 * (float)(int8_t)(kp >> 24u)) * smKS[stage][u][grp];
            float sc = hd_wave_sum_bcast(dot);
            sc_tile[u] = sc;
            tile_max = fmaxf(tile_max, sc);
        }

        float new_top = fmaxf(top, tile_max);
        float rsc = (top == -INFINITY) ? 0.0f : exp2f((top - new_top) * LOG2E);
        mass *= rsc;
        a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
        top = new_top;

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            float w = exp2f((sc_tile[u] - new_top) * LOG2E);
            mass += w;
            const uint32_t vp = *(const uint32_t *)&smV[stage][u][lane * 4u];
            const float wv = w * smVS[stage][u][grp];
            a0 = fmaf(wv, (float)(int8_t)(vp & 0xFFu), a0);
            a1 = fmaf(wv, (float)(int8_t)((vp >> 8u) & 0xFFu), a1);
            a2 = fmaf(wv, (float)(int8_t)((vp >> 16u) & 0xFFu), a2);
            a3 = fmaf(wv, (float)(int8_t)(vp >> 24u), a3);
        }
    }

    if (k0 < to) {
        const uint32_t cnt = to - k0;
        if (kr < cnt) {
            int8_t *dst_sm = is_v ? &smV[stage][kr][kc] : &smK[stage][kr][kc];
            float  *dst_sc = is_v ? &smVS[stage][kr][lt & 3u] : &smKS[stage][kr][lt & 3u];
            *(uint4 *)dst_sm = kv_reg;
            if (load_sc) *dst_sc = hd_f16_to_f32(sc_reg);
        }
        __syncthreads();
        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint32_t kp = *(const uint32_t *)&smK[stage][u][lane * 4u];
            float dot = (q0 * (float)(int8_t)(kp & 0xFFu) + q1 * (float)(int8_t)((kp >> 8u) & 0xFFu)
                       + q2 * (float)(int8_t)((kp >> 16u) & 0xFFu) + q3 * (float)(int8_t)(kp >> 24u)) * smKS[stage][u][grp];
            float sc = hd_wave_sum_bcast(dot);
            float peak = fmaxf(top, sc);
            float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
            float w = expf(sc - peak);
            mass = mass * rsc + w;
            a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
            const uint32_t vp = *(const uint32_t *)&smV[stage][u][lane * 4u];
            const float wv = w * smVS[stage][u][grp];
            a0 = fmaf(wv, (float)(int8_t)(vp & 0xFFu), a0);
            a1 = fmaf(wv, (float)(int8_t)((vp >> 8u) & 0xFFu), a1);
            a2 = fmaf(wv, (float)(int8_t)((vp >> 16u) & 0xFFu), a2);
            a3 = fmaf(wv, (float)(int8_t)(vp >> 24u), a3);
            top = peak;
        }
    }

    if (lane == 0u) { PM[slot_out] = top; PL[slot_out] = mass; }
    *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0, a1, a2, a3);
}

/* R2d: 4-Head Shared-KV Tiled BQ=16 BKV=32 Wave32 WMMA Prefill FlashAttention (32 KiB LDS = 2 CTAs/CU!):
 * - Grid: ((rows + 15) / 16, kv_heads * 2), 128 threads = 4 Wave32s
 * - Unions smK[32][128] & smP[4][16][32] + 0-bank-conflict XOR-swizzled smV_T[128][32] = exact 32.0 KiB!
 * - Vectorized uint4 BF16 V loads, 2x shared smQ reads, 2x fewer softmax rescalings, 3x fewer barriers! */
template <bool IS_Q8>
__global__ void __launch_bounds__(128, 2) k_flint_hip_prefill_flash_wmma(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ KC_bf16,
    const uint16_t *__restrict__ VC_bf16,
    const int8_t   *__restrict__ KC_q8,
    const int8_t   *__restrict__ VC_q8,
    const uint16_t *__restrict__ KS_f16,
    const uint16_t *__restrict__ VS_f16,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t rows, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, float scale, uint32_t min_k_pos = 0u) {
    const uint32_t q_base = blockIdx.x * 16u;
    if (q_base >= rows) return;
    const uint32_t kv       = blockIdx.y >> 1u;
    const uint32_t half_grp = blockIdx.y & 1u;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t lane16   = lane & 15u;
    const uint32_t half_w   = lane >> 4u;
    const uint32_t head     = kv * 8u + half_grp * 4u + wave;

    const uint32_t q_cnt   = (rows - q_base < 16u) ? (rows - q_base) : 16u;
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    uint32_t lo_tile = (window > 0u && p_first + 1u > window) ? (p_first + 1u - window) : 0u;
    if (lo_tile < min_k_pos) lo_tile = min_k_pos;
    const uint32_t hi_tile = p_last + 1u;
    const size_t ld = (size_t)kv_heads * 128u;
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __attribute__((aligned(16))) __bf16 smQ[4][16][128]; /* 16 KiB */
    __shared__ __attribute__((aligned(16))) union {
        __bf16 K[32][128];
        __bf16 P[4][16][32];
    } smKP;                                                         /*  8 KiB */
    __shared__ __attribute__((aligned(16))) __bf16 smV_T[128][32];  /*  8 KiB (0-conflict XOR swizzled) */

    const float scale_log2e = scale * LOG2E;
    for (uint32_t r = 0u; r < 16u; ++r) {
        if (r < q_cnt) {
            float4 qv = *(const float4 *)(QN + ((size_t)(q_base + r) * heads + head) * 128u + lane * 4u);
            smQ[wave][r][lane * 4u + 0u] = hd_f32_to_bf16(qv.x * scale_log2e);
            smQ[wave][r][lane * 4u + 1u] = hd_f32_to_bf16(qv.y * scale_log2e);
            smQ[wave][r][lane * 4u + 2u] = hd_f32_to_bf16(qv.z * scale_log2e);
            smQ[wave][r][lane * 4u + 3u] = hd_f32_to_bf16(qv.w * scale_log2e);
        } else {
            smQ[wave][r][lane * 4u + 0u] = hd_f32_to_bf16(0.0f);
            smQ[wave][r][lane * 4u + 1u] = hd_f32_to_bf16(0.0f);
            smQ[wave][r][lane * 4u + 2u] = hd_f32_to_bf16(0.0f);
            smQ[wave][r][lane * 4u + 3u] = hd_f32_to_bf16(0.0f);
        }
    }

    const float sink = hd_bf16_to_f32(sinks[head]) * LOG2E;
    float top[8], mass[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { top[i] = sink; mass[i] = 1.0f; }

    h_f32x8 o_acc[8];
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) o_acc[dn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t kr0 = tid >> 3u;        /* 0..15 */
    const uint32_t kc  = (tid & 7u) << 4u; /* 0, 16, .., 112 */

    auto store_v_bf16_pair = [&](uint32_t d, uint32_t kr, uint32_t pair_bits) {
        uint16_t b0 = (uint16_t)(pair_bits & 0xFFFFu);
        uint16_t b1 = (uint16_t)(pair_bits >> 16u);
        if ((b0 & 0x7FFFu) == 0u) b0 = 0u;
        if ((b1 & 0x7FFFu) == 0u) b1 = 0u;
        __bf16 v0, v1;
        memcpy(&v0, &b0, 2);
        memcpy(&v1, &b1, 2);
        const uint32_t sw = ((d >> 1u) & 3u) << 3u;
        smV_T[d + 0u][kr ^ sw] = v0;
        smV_T[d + 1u][kr ^ sw] = v1;
    };

    for (uint32_t k0 = lo_tile; k0 < hi_tile; k0 += 32u) {
        const uint32_t cnt = (hi_tile - k0 < 32u) ? (hi_tile - k0) : 32u;

        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t kr = kr0 + (kh << 4u);
            if (kr < cnt) {
                const uint32_t pos_k = k0 + kr;
                const size_t slot = ring ? (size_t)(pos_k % ring) : (size_t)pos_k;
                const size_t at = slot * ld + (size_t)kv * 128u + kc;
                if constexpr (!IS_Q8) {
                    const uint4 k0v = *(const uint4 *)(KC_bf16 + at);
                    const uint4 k1v = *(const uint4 *)(KC_bf16 + at + 8u);
                    *(uint4 *)&smKP.K[kr][kc]      = k0v;
                    *(uint4 *)&smKP.K[kr][kc + 8u] = k1v;
                    const uint4 v0v = *(const uint4 *)(VC_bf16 + at);
                    const uint4 v1v = *(const uint4 *)(VC_bf16 + at + 8u);
                    store_v_bf16_pair(kc +  0u, kr, v0v.x);
                    store_v_bf16_pair(kc +  2u, kr, v0v.y);
                    store_v_bf16_pair(kc +  4u, kr, v0v.z);
                    store_v_bf16_pair(kc +  6u, kr, v0v.w);
                    store_v_bf16_pair(kc +  8u, kr, v1v.x);
                    store_v_bf16_pair(kc + 10u, kr, v1v.y);
                    store_v_bf16_pair(kc + 12u, kr, v1v.z);
                    store_v_bf16_pair(kc + 14u, kr, v1v.w);
                } else {
                    const uint32_t grp = kc >> 5u;
                    const size_t sat = ((size_t)pos_k * kv_heads + kv) * 4u + grp;
                    const float ksc = hd_f16_to_f32(KS_f16[sat]);
                    const float vsc = hd_f16_to_f32(VS_f16[sat]);
                    const uint4 kr4 = *(const uint4 *)(KC_q8 + at);
                    const uint4 vr4 = *(const uint4 *)(VC_q8 + at);
                    auto store4 = [&](uint32_t kp, uint32_t vp, uint32_t off) {
                        const uint32_t d = kc + off;
                        smKP.K[kr][d + 0u] = hd_f32_to_bf16((float)(int8_t)(kp & 0xFFu) * ksc);
                        smKP.K[kr][d + 1u] = hd_f32_to_bf16((float)(int8_t)((kp >> 8u) & 0xFFu) * ksc);
                        smKP.K[kr][d + 2u] = hd_f32_to_bf16((float)(int8_t)((kp >> 16u) & 0xFFu) * ksc);
                        smKP.K[kr][d + 3u] = hd_f32_to_bf16((float)(int8_t)(kp >> 24u) * ksc);
                        const uint32_t sw0 = (((d + 0u) >> 1u) & 3u) << 3u;
                        const uint32_t sw2 = (((d + 2u) >> 1u) & 3u) << 3u;
                        smV_T[d + 0u][kr ^ sw0] = hd_f32_to_bf16((float)(int8_t)(vp & 0xFFu) * vsc);
                        smV_T[d + 1u][kr ^ sw0] = hd_f32_to_bf16((float)(int8_t)((vp >> 8u) & 0xFFu) * vsc);
                        smV_T[d + 2u][kr ^ sw2] = hd_f32_to_bf16((float)(int8_t)((vp >> 16u) & 0xFFu) * vsc);
                        smV_T[d + 3u][kr ^ sw2] = hd_f32_to_bf16((float)(int8_t)(vp >> 24u) * vsc);
                    };
                    store4(kr4.x, vr4.x, 0u);
                    store4(kr4.y, vr4.y, 4u);
                    store4(kr4.z, vr4.z, 8u);
                    store4(kr4.w, vr4.w, 12u);
                }
            } else {
                *(uint4 *)&smKP.K[kr][kc]      = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)&smKP.K[kr][kc + 8u] = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint32_t d = kc + j;
                    smV_T[d][kr ^ (((d >> 1u) & 3u) << 3u)] = hd_f32_to_bf16(0.0f);
                }
            }
        }
        __syncthreads();

        /* Compute BOTH 16x16 QK^T tiles sharing every smQ load! */
        h_f32x8 s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        h_f32x8 s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const bool has_k1 = (cnt > 16u);
        #pragma unroll
        for (int kd = 0; kd < 128; kd += 16) {
            h_bf16x16 qf = *(const h_bf16x16 *)&smQ[wave][lane16][kd];
            h_bf16x16 kf0 = *(const h_bf16x16 *)&smKP.K[lane16][kd];
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf, kf0, s0);
            if (has_k1) {
                h_bf16x16 kf1 = *(const h_bf16x16 *)&smKP.K[16u + lane16][kd];
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf, kf1, s1);
            }
        }
        __syncthreads(); /* All 4 waves done reading smKP.K -> safe to overwrite with smKP.P! */

        const uint32_t pos_k0 = k0 + lane16;
        const uint32_t pos_k1 = k0 + 16u + lane16;
        const bool k0_in = (lane16 < cnt);
        const bool k1_in = (16u + lane16 < cnt);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = (uint32_t)(2 * i) + half_w;
            const uint32_t pos_q = start_pos + q_base + r_loc;
            const bool v0 = k0_in && (r_loc < q_cnt) && (pos_k0 >= min_k_pos) && (pos_k0 <= pos_q) &&
                            (window == 0u || pos_q < window || pos_k0 > pos_q - window);
            const bool v1 = k1_in && (r_loc < q_cnt) && (pos_k1 >= min_k_pos) && (pos_k1 <= pos_q) &&
                            (window == 0u || pos_q < window || pos_k1 > pos_q - window);
            float sc0 = v0 ? s0[i] : -INFINITY;
            float sc1 = v1 ? s1[i] : -INFINITY;
            float rmax = fmaxf(sc0, sc1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
            float new_top = fmaxf(top[i], rmax);
            float rsc = (new_top > top[i]) ? exp2f(top[i] - new_top) : 1.0f;
            float w0 = v0 ? exp2f(sc0 - new_top) : 0.0f;
            float w1 = v1 ? exp2f(sc1 - new_top) : 0.0f;
            float wsum = w0 + w1;
            wsum += __shfl_xor(wsum, 8, 32);
            wsum += __shfl_xor(wsum, 4, 32);
            wsum += __shfl_xor(wsum, 2, 32);
            wsum += __shfl_xor(wsum, 1, 32);
            mass[i] = mass[i] * rsc + wsum;
            top[i] = new_top;
            if (rsc != 1.0f) {
                #pragma unroll
                for (int dn = 0; dn < 8; ++dn) o_acc[dn][i] *= rsc;
            }
            smKP.P[wave][r_loc][lane16]       = hd_f32_to_bf16(w0);
            smKP.P[wave][r_loc][16u + lane16] = hd_f32_to_bf16(w1);
        }
        /* Each wave reads ONLY its own smKP.P[wave] -> wave-local LDS order only, NO __syncthreads()! */
        __threadfence_block();

        const uint32_t d_sw = (lane16 >> 1u) & 3u;
        {
            const uint32_t c00 = (0u ^ d_sw) << 3u;
            const uint32_t c01 = (1u ^ d_sw) << 3u;
            h_bf16x16 pf0 = *(const h_bf16x16 *)&smKP.P[wave][lane16][0];
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const uint32_t d = (uint32_t)dn * 16u + lane16;
                uint4 vl0 = *(const uint4 *)&smV_T[d][c00];
                uint4 vh0 = *(const uint4 *)&smV_T[d][c01];
                h_bf16x16 vf0;
                memcpy((uint8_t *)&vf0 +  0, &vl0, 16);
                memcpy((uint8_t *)&vf0 + 16, &vh0, 16);
                o_acc[dn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf0, vf0, o_acc[dn]);
            }
        }
        if (has_k1) {
            const uint32_t c10 = (2u ^ d_sw) << 3u;
            const uint32_t c11 = (3u ^ d_sw) << 3u;
            h_bf16x16 pf1 = *(const h_bf16x16 *)&smKP.P[wave][lane16][16];
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const uint32_t d = (uint32_t)dn * 16u + lane16;
                uint4 vl1 = *(const uint4 *)&smV_T[d][c10];
                uint4 vh1 = *(const uint4 *)&smV_T[d][c11];
                h_bf16x16 vf1;
                memcpy((uint8_t *)&vf1 +  0, &vl1, 16);
                memcpy((uint8_t *)&vf1 + 16, &vh1, 16);
                o_acc[dn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf1, vf1, o_acc[dn]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r_loc = (uint32_t)(2 * i) + half_w;
        if (r_loc >= q_cnt) continue;
        const float inv_m = 1.0f / mass[i];
        float *dst = O + ((size_t)(q_base + r_loc) * heads + head) * 128u;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            dst[dn * 16u + lane16] = hd_round_bf16(o_acc[dn][i] * inv_m);
        }
    }
}

/* =========================================================================
 * SiOQ v0.8 Asymmetric Q8V4 (K=Q8_g32, V=Q4_g32) & FWHT-128 Q4_g32 Global NoPE KV
 * ========================================================================= */

__device__ __forceinline__ void hd_wave_fwht128(float v[4], uint32_t lane) {
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sgn = (lane & (uint32_t)mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float other = __shfl_xor(v[j], mask, 32);
            v[j] = other + sgn * v[j];
        }
    }
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = (a0 + a2) * INV_SQRT128;
    v[1] = (a1 + a3) * INV_SQRT128;
    v[2] = (a0 - a2) * INV_SQRT128;
    v[3] = (a1 - a3) * INV_SQRT128;
}

template <bool USE_FWHT_K4>
__global__ void k_flint_hip_qk_prep_v4(
    const float     *__restrict__ QKV,
    const uint16_t  *__restrict__ qw,
    const uint16_t  *__restrict__ kw,
    float           *__restrict__ QN,
    uint8_t         *__restrict__ KC_single,
    uint8_t         *__restrict__ VC_single,
    uint16_t        *__restrict__ KS_single,
    uint16_t        *__restrict__ VS_single,
    uint8_t *const  *__restrict__ KC_ptrs,
    uint8_t *const  *__restrict__ VC_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const int32_t   *__restrict__ d_pos,
    uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t dim,
    float eps) {
    const uint32_t unit = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (unit >= heads + kv_heads || row >= rows) return;

    const bool is_q = (unit < heads);
    const uint32_t head = is_q ? unit : (unit - heads);
    const uint32_t stride = (heads + 2u * kv_heads) * dim;
    const float *src = QKV + (size_t)row * stride + (is_q ? 0u : heads * dim) + (size_t)head * dim;
    const uint16_t *w = is_q ? qw : kw;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = src[lane + 32u * j]; sum = fmaf(v[j], v[j], sum); }
    const float inv = rsqrtf(hd_wave_sum_bcast(sum) / (float)dim + eps);

    float nrm[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        nrm[j] = v[j] * inv * hd_bf16_to_f32(w[d]);
    }
    if constexpr (USE_FWHT_K4) hd_wave_fwht128(nrm, lane);

    if (is_q) {
        float *dst = QN + ((size_t)row * heads + head) * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + 32u * j] = nrm[j];
    } else {
        const size_t pos = KC_ptrs ? (size_t)d_pos[row] : ((size_t)d_pos[0] + row);
        uint8_t  *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
        uint8_t  *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
        uint16_t *KS = KS_ptrs ? KS_ptrs[row] : KS_single;
        uint16_t *VS = VS_ptrs ? VS_ptrs[row] : VS_single;

        if constexpr (!USE_FWHT_K4) {
            const size_t kvw = (size_t)kv_heads * 128u;
            int8_t *kd = (int8_t *)(KC + pos * kvw + (size_t)head * 128u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float km = hd_wave_max_bcast(fabsf(nrm[j]));
                float ki = (km > 1e-12f) ? (127.0f / km) : 0.0f;
                kd[lane + 32u * j] = (int8_t)max(-127, min(127, __float2int_rn(nrm[j] * ki)));
                if (lane == 0u) KS[(pos * kv_heads + head) * 4u + j] = hd_f32_to_f16_u16(km * (1.0f / 127.0f));
            }
        } else {
            const size_t kvw4 = (size_t)kv_heads * 64u;
            uint8_t *kd = KC + pos * kvw4 + (size_t)head * 64u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float km = hd_wave_max_bcast(fabsf(nrm[j]));
                float ki = (km > 1e-12f) ? (7.0f / km) : 0.0f;
                int q = max(-7, min(7, __float2int_rn(nrm[j] * ki))) + 8;
                int q_odd = __shfl_xor(q, 1, 32);
                if ((lane & 1u) == 0u) kd[16u * j + (lane >> 1u)] = (uint8_t)((q & 0xF) | ((q_odd & 0xF) << 4));
                if (lane == 0u) KS[(pos * kv_heads + head) * 4u + j] = hd_f32_to_f16_u16(km * (1.0f / 7.0f));
            }
        }

        const float *vs = QKV + (size_t)row * stride + (heads + kv_heads) * dim + (size_t)head * dim;
        const size_t vvw4 = (size_t)kv_heads * 64u;
        uint8_t *vd = VC + pos * vvw4 + (size_t)head * 64u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float vv = vs[lane + 32u * j];
            float vm = hd_wave_max_bcast(fabsf(vv));
            float vi = (vm > 1e-12f) ? (7.0f / vm) : 0.0f;
            int q = max(-7, min(7, __float2int_rn(vv * vi))) + 8;
            int q_odd = __shfl_xor(q, 1, 32);
            if ((lane & 1u) == 0u) vd[16u * j + (lane >> 1u)] = (uint8_t)((q & 0xF) | ((q_odd & 0xF) << 4));
            if (lane == 0u) VS[(pos * kv_heads + head) * 4u + j] = hd_f32_to_f16_u16(vm * (1.0f / 7.0f));
        }
    }
}

template <bool USE_FWHT_K4>
__global__ void __launch_bounds__(256) k_flint_hip_decode_attn_split_v4(
    const float     *__restrict__ QN,
    const uint8_t   *__restrict__ KC_single,
    const uint8_t   *__restrict__ VC_single,
    const uint16_t  *__restrict__ KS_single,
    const uint16_t  *__restrict__ VS_single,
    uint8_t *const  *__restrict__ KC_ptrs,
    uint8_t *const  *__restrict__ VC_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const uint16_t  *__restrict__ sinks,
    const int32_t   *__restrict__ d_pos,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t num_splits, float scale) {
    (void)sinks;
    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t g     = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t grp   = lane >> 3u;
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p  = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t hi = p + 1u;
    const uint32_t per_split = (hi + num_splits - 1u) / num_splits;
    const uint32_t from = split * per_split;
    const uint32_t to   = (from + per_split < hi) ? (from + per_split) : hi;

    const size_t slot_out = ((size_t)head * rows + row) * num_splits + split;
    if (from >= to) {
        if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
        *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint8_t  *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
    const uint8_t  *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
    const uint16_t *KS = KS_ptrs ? KS_ptrs[row] : KS_single;
    const uint16_t *VS = VS_ptrs ? VS_ptrs[row] : VS_single;
    const size_t k_head_b = USE_FWHT_K4 ? 64u : 128u;
    const size_t ld_k = (size_t)kv_heads * k_head_b;
    const size_t ld_v = (size_t)kv_heads * 64u;
    constexpr float LOG2E = 1.4426950408889634f;

    const float4 qv4 = *(const float4 *)(QN + ((size_t)row * heads + head) * 128u + lane * 4u);
    const float q0 = qv4.x * scale, q1 = qv4.y * scale, q2 = qv4.z * scale, q3 = qv4.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    __shared__ uint8_t smK[2][16][128];
    __shared__ uint8_t smV[2][16][64];
    __shared__ float   smKS[2][16][4];
    __shared__ float   smVS[2][16][4];

    const uint32_t tid = threadIdx.x;
    const uint32_t lt = tid & 127u;
    const uint32_t kr = lt >> 3u;
    const uint32_t col_i = lt & 7u;
    const bool is_v = (tid >= 128u);

    uint4 kv_reg = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc_reg = 0u;
    const bool active_kv = is_v ? (col_i < 4u) : (USE_FWHT_K4 ? (col_i < 4u) : true);
    const bool load_sc = (col_i < 4u);
    if (from + kr < to) {
        const uint32_t pk = from + kr;
        if (active_kv) {
            if (is_v) kv_reg = *(const uint4 *)(VC + (size_t)pk * ld_v + (size_t)kv * 64u + col_i * 16u);
            else      kv_reg = *(const uint4 *)(KC + (size_t)pk * ld_k + (size_t)kv * k_head_b + col_i * 16u);
        }
        if (load_sc) sc_reg = (is_v ? VS : KS)[((size_t)pk * kv_heads + kv) * 4u + col_i];
    }

    uint32_t k0 = from;
    uint32_t stage = 0u;
    for (; k0 + 16u <= to; k0 += 16u, stage ^= 1u) {
        if (active_kv) {
            if (is_v) *(uint4 *)&smV[stage][kr][col_i * 16u] = kv_reg;
            else      *(uint4 *)&smK[stage][kr][col_i * 16u] = kv_reg;
        }
        if (load_sc) {
            if (is_v) smVS[stage][kr][col_i] = hd_f16_to_f32(sc_reg);
            else      smKS[stage][kr][col_i] = hd_f16_to_f32(sc_reg);
        }
        __syncthreads();

        const uint32_t nk0 = k0 + 16u;
        if (nk0 + kr < to) {
            const uint32_t pk = nk0 + kr;
            if (active_kv) {
                if (is_v) kv_reg = *(const uint4 *)(VC + (size_t)pk * ld_v + (size_t)kv * 64u + col_i * 16u);
                else      kv_reg = *(const uint4 *)(KC + (size_t)pk * ld_k + (size_t)kv * k_head_b + col_i * 16u);
            }
            if (load_sc) sc_reg = (is_v ? VS : KS)[((size_t)pk * kv_heads + kv) * 4u + col_i];
        }

        float sc_tile[16];
        float tile_max = -INFINITY;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            float dot;
            if constexpr (!USE_FWHT_K4) {
                const uint32_t kp = *(const uint32_t *)&smK[stage][u][lane * 4u];
                dot = (q0 * (float)(int8_t)(kp & 0xFFu) + q1 * (float)(int8_t)((kp >> 8u) & 0xFFu)
                     + q2 * (float)(int8_t)((kp >> 16u) & 0xFFu) + q3 * (float)(int8_t)(kp >> 24u)) * smKS[stage][u][grp];
            } else {
                const uint16_t kp = *(const uint16_t *)&smK[stage][u][lane * 2u];
                dot = (q0 * (float)((int)(kp & 0xFu) - 8) + q1 * (float)((int)((kp >> 4u) & 0xFu) - 8)
                     + q2 * (float)((int)((kp >> 8u) & 0xFu) - 8) + q3 * (float)((int)((kp >> 12u) & 0xFu) - 8)) * smKS[stage][u][grp];
            }
            float sc = hd_wave_sum_bcast(dot);
            sc_tile[u] = sc;
            tile_max = fmaxf(tile_max, sc);
        }

        float new_top = fmaxf(top, tile_max);
        float rsc = (top == -INFINITY) ? 0.0f : exp2f((top - new_top) * LOG2E);
        mass *= rsc;
        a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
        top = new_top;

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            float w = exp2f((sc_tile[u] - new_top) * LOG2E);
            mass += w;
            const uint16_t vp = *(const uint16_t *)&smV[stage][u][lane * 2u];
            const float wv = w * smVS[stage][u][grp];
            a0 = fmaf(wv, (float)((int)(vp & 0xFu) - 8), a0);
            a1 = fmaf(wv, (float)((int)((vp >> 4u) & 0xFu) - 8), a1);
            a2 = fmaf(wv, (float)((int)((vp >> 8u) & 0xFu) - 8), a2);
            a3 = fmaf(wv, (float)((int)((vp >> 12u) & 0xFu) - 8), a3);
        }
    }

    if (k0 < to) {
        const uint32_t cnt = to - k0;
        if (kr < cnt) {
            if (active_kv) {
                if (is_v) *(uint4 *)&smV[stage][kr][col_i * 16u] = kv_reg;
                else      *(uint4 *)&smK[stage][kr][col_i * 16u] = kv_reg;
            }
            if (load_sc) {
                if (is_v) smVS[stage][kr][col_i] = hd_f16_to_f32(sc_reg);
                else      smKS[stage][kr][col_i] = hd_f16_to_f32(sc_reg);
            }
        }
        __syncthreads();
        for (uint32_t u = 0u; u < cnt; ++u) {
            float dot;
            if constexpr (!USE_FWHT_K4) {
                const uint32_t kp = *(const uint32_t *)&smK[stage][u][lane * 4u];
                dot = (q0 * (float)(int8_t)(kp & 0xFFu) + q1 * (float)(int8_t)((kp >> 8u) & 0xFFu)
                     + q2 * (float)(int8_t)((kp >> 16u) & 0xFFu) + q3 * (float)(int8_t)(kp >> 24u)) * smKS[stage][u][grp];
            } else {
                const uint16_t kp = *(const uint16_t *)&smK[stage][u][lane * 2u];
                dot = (q0 * (float)((int)(kp & 0xFu) - 8) + q1 * (float)((int)((kp >> 4u) & 0xFu) - 8)
                     + q2 * (float)((int)((kp >> 8u) & 0xFu) - 8) + q3 * (float)((int)((kp >> 12u) & 0xFu) - 8)) * smKS[stage][u][grp];
            }
            float sc = hd_wave_sum_bcast(dot);
            float peak = fmaxf(top, sc);
            float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
            float w = expf(sc - peak);
            mass = mass * rsc + w;
            a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
            const uint16_t vp = *(const uint16_t *)&smV[stage][u][lane * 2u];
            const float wv = w * smVS[stage][u][grp];
            a0 = fmaf(wv, (float)((int)(vp & 0xFu) - 8), a0);
            a1 = fmaf(wv, (float)((int)((vp >> 4u) & 0xFu) - 8), a1);
            a2 = fmaf(wv, (float)((int)((vp >> 8u) & 0xFu) - 8), a2);
            a3 = fmaf(wv, (float)((int)((vp >> 12u) & 0xFu) - 8), a3);
            top = peak;
        }
    }

    if (lane == 0u) { PM[slot_out] = top; PL[slot_out] = mass; }
    *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0, a1, a2, a3);
}

template <bool USE_FWHT_K4>
__global__ void __launch_bounds__(128) k_flint_hip_prefill_flash_wmma_v4(
    const float    *__restrict__ QN,
    const uint8_t  *__restrict__ KC,
    const uint8_t  *__restrict__ VC,
    const uint16_t *__restrict__ KS_f16,
    const uint16_t *__restrict__ VS_f16,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t rows, uint32_t start_pos, uint32_t heads, uint32_t kv_heads, float scale) {
    const uint32_t q_base = blockIdx.x * 16u;
    if (q_base >= rows) return;
    const uint32_t kv       = blockIdx.y >> 1u;
    const uint32_t half_grp = blockIdx.y & 1u;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave     = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t lane16   = lane & 15u;
    const uint32_t half_w   = lane >> 4u;
    const uint32_t head     = kv * 8u + half_grp * 4u + wave;

    const uint32_t q_cnt   = (rows - q_base < 16u) ? (rows - q_base) : 16u;
    const uint32_t hi_tile = start_pos + q_base + q_cnt;
    const size_t k_head_b = USE_FWHT_K4 ? 64u : 128u;
    const size_t ld_k = (size_t)kv_heads * k_head_b;
    const size_t ld_v = (size_t)kv_heads * 64u;

    __shared__ __bf16 smQ[4][16][128];
    __shared__ __bf16 smK[16][128];
    __shared__ __bf16 smV_T[128][24];
    __shared__ __bf16 smP[4][16][16];

    for (uint32_t r = 0u; r < 16u; ++r) {
        if (r < q_cnt) {
            float4 qv = *(const float4 *)(QN + ((size_t)(q_base + r) * heads + head) * 128u + lane * 4u);
            smQ[wave][r][lane * 4u + 0u] = hd_f32_to_bf16(qv.x * scale);
            smQ[wave][r][lane * 4u + 1u] = hd_f32_to_bf16(qv.y * scale);
            smQ[wave][r][lane * 4u + 2u] = hd_f32_to_bf16(qv.z * scale);
            smQ[wave][r][lane * 4u + 3u] = hd_f32_to_bf16(qv.w * scale);
        } else {
            smQ[wave][r][lane * 4u + 0u] = hd_f32_to_bf16(0.0f);
            smQ[wave][r][lane * 4u + 1u] = hd_f32_to_bf16(0.0f);
            smQ[wave][r][lane * 4u + 2u] = hd_f32_to_bf16(0.0f);
            smQ[wave][r][lane * 4u + 3u] = hd_f32_to_bf16(0.0f);
        }
    }

    const float sink = hd_bf16_to_f32(sinks[head]);
    float top[8], mass[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { top[i] = sink; mass[i] = 1.0f; }
    h_f32x8 o_acc[8];
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) o_acc[dn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t kr = tid >> 3u;
    const uint32_t kc = (tid & 7u) << 4u;
    const uint32_t grp = kc >> 5u;

    for (uint32_t k0 = 0u; k0 < hi_tile; k0 += 16u) {
        const uint32_t cnt = (hi_tile - k0 < 16u) ? (hi_tile - k0) : 16u;
        if (kr < cnt) {
            const uint32_t pos_k = k0 + kr;
            const size_t sat = ((size_t)pos_k * kv_heads + kv) * 4u + grp;
            const float ksc = hd_f16_to_f32(KS_f16[sat]);
            const float vsc = hd_f16_to_f32(VS_f16[sat]);
            if constexpr (!USE_FWHT_K4) {
                const uint4 kr4 = *(const uint4 *)(KC + (size_t)pos_k * ld_k + (size_t)kv * 128u + kc);
                const uint32_t kw[4] = {kr4.x, kr4.y, kr4.z, kr4.w};
                #pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    uint32_t kp = kw[wj];
                    smK[kr][kc + wj * 4 + 0] = hd_f32_to_bf16((float)(int8_t)(kp & 0xFFu) * ksc);
                    smK[kr][kc + wj * 4 + 1] = hd_f32_to_bf16((float)(int8_t)((kp >> 8u) & 0xFFu) * ksc);
                    smK[kr][kc + wj * 4 + 2] = hd_f32_to_bf16((float)(int8_t)((kp >> 16u) & 0xFFu) * ksc);
                    smK[kr][kc + wj * 4 + 3] = hd_f32_to_bf16((float)(int8_t)(kp >> 24u) * ksc);
                }
            } else {
                const uint2 kr2 = *(const uint2 *)(KC + (size_t)pos_k * ld_k + (size_t)kv * 64u + (kc >> 1u));
                const uint32_t kw[2] = {kr2.x, kr2.y};
                #pragma unroll
                for (int wj = 0; wj < 2; ++wj) {
                    uint32_t kp = kw[wj];
                    #pragma unroll
                    for (int nib = 0; nib < 8; ++nib) {
                        int qv = (int)((kp >> (nib * 4)) & 0xFu) - 8;
                        smK[kr][kc + wj * 8 + nib] = hd_f32_to_bf16((float)qv * ksc);
                    }
                }
            }
            const uint2 vr2 = *(const uint2 *)(VC + (size_t)pos_k * ld_v + (size_t)kv * 64u + (kc >> 1u));
            const uint32_t vw[2] = {vr2.x, vr2.y};
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                uint32_t vp = vw[wj];
                #pragma unroll
                for (int nib = 0; nib < 8; ++nib) {
                    int qv = (int)((vp >> (nib * 4)) & 0xFu) - 8;
                    smV_T[kc + wj * 8 + nib][kr] = hd_f32_to_bf16((float)qv * vsc);
                }
            }
        } else {
            *(uint4 *)&smK[kr][kc]      = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)&smK[kr][kc + 8u] = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int j = 0; j < 16; ++j) smV_T[kc + (uint32_t)j][kr] = hd_f32_to_bf16(0.0f);
        }
        __syncthreads();

        h_f32x8 s_frag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kd = 0; kd < 128; kd += 16) {
            h_bf16x16 qf = *(const h_bf16x16 *)&smQ[wave][lane16][kd];
            h_bf16x16 kf = *(const h_bf16x16 *)&smK[lane16][kd];
            s_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf, kf, s_frag);
        }

        const uint32_t pos_k = k0 + lane16;
        const bool k_in = (lane16 < cnt);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = (uint32_t)(2 * i) + half_w;
            const uint32_t pos_q = start_pos + q_base + r_loc;
            const bool valid = k_in && (r_loc < q_cnt) && (pos_k <= pos_q);
            float sc = valid ? s_frag[i] : -INFINITY;
            float rmax = sc;
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
            float new_top = fmaxf(top[i], rmax);
            float rsc = expf(top[i] - new_top);
            float w = valid ? expf(sc - new_top) : 0.0f;
            float wsum = w;
            wsum += __shfl_xor(wsum, 8, 32);
            wsum += __shfl_xor(wsum, 4, 32);
            wsum += __shfl_xor(wsum, 2, 32);
            wsum += __shfl_xor(wsum, 1, 32);
            mass[i] = mass[i] * rsc + wsum;
            top[i] = new_top;
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) o_acc[dn][i] *= rsc;
            smP[wave][r_loc][lane16] = hd_f32_to_bf16(w);
        }
        __syncthreads();

        h_bf16x16 pf = *(const h_bf16x16 *)&smP[wave][lane16][0];
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            h_bf16x16 vf = *(const h_bf16x16 *)&smV_T[dn * 16 + lane16][0];
            o_acc[dn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, vf, o_acc[dn]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r_loc = (uint32_t)(2 * i) + half_w;
        if (r_loc >= q_cnt) continue;
        const float inv_m = 1.0f / mass[i];
        float *dst = O + ((size_t)(q_base + r_loc) * heads + head) * 128u;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            dst[dn * 16u + lane16] = hd_round_bf16(o_acc[dn][i] * inv_m);
        }
    }
}

__global__ void k_flint_hip_argmax_f32(
    const float *__restrict__ logits, uint32_t *__restrict__ out_id, uint32_t vocab) {
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const float *L = logits + (size_t)row * vocab;
    float best = -INFINITY;
    uint32_t bid = 0u;
    for (uint32_t i = t; i < vocab; i += blockDim.x) {
        float v = L[i];
        if (v > best || (v == best && i < bid)) { best = v; bid = i; }
    }
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_xor(best, off, 32);
        uint32_t oi = __shfl_xor(bid, off, 32);
        if (ov > best || (ov == best && oi < bid)) { best = ov; bid = oi; }
    }
    __shared__ float sm_v[32];
    __shared__ uint32_t sm_i[32];
    if ((t & 31u) == 0u) { sm_v[t >> 5u] = best; sm_i[t >> 5u] = bid; }
    __syncthreads();
    if (t < 32u) {
        float v = (t < (blockDim.x >> 5u)) ? sm_v[t] : -INFINITY;
        uint32_t id = (t < (blockDim.x >> 5u)) ? sm_i[t] : 0xFFFFFFFFu;
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor(v, off, 32);
            uint32_t oi = __shfl_xor(id, off, 32);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (t == 0u) out_id[row] = id;
    }
}

__global__ void k_flint_hip_tap_copy(
    const float *__restrict__ resid, float *__restrict__ taps,
    uint32_t rows, uint32_t hidden, uint32_t tap_idx) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= hidden) return;
    taps[(size_t)r * (FLINT_NUM_TAPS * hidden) + (size_t)tap_idx * hidden + c] = resid[(size_t)r * hidden + c];
}

/* =========================================================================
 * 4. Flint-DFlash2 Drafter Kernels (Wave32 HIP)
 * ========================================================================= */

__global__ void k_dflash2_hip_conv(
    const float    *__restrict__ x,
    const float    *__restrict__ dyn,
    const uint16_t *__restrict__ base,
    const float    *__restrict__ res,
    float          *__restrict__ y,
    uint32_t rows, uint32_t width, uint32_t group, uint32_t block, int branch) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r  = blockIdx.y;
    if (ch >= width || r >= rows) return;
    const uint32_t groups = width / group;
    const uint32_t g = ch / group;
    float total = 0.0f;
    for (uint32_t lag = 0u; lag < 2u; ++lag) {
        const float xv = (lag == 1u && (r % block) == 0u) ? 0.0f : x[(size_t)(r - lag) * width + ch];
        const float b = hd_bf16_to_f32(base[(size_t)((uint32_t)branch * 2u + lag) * width + ch]);
        const float d = dyn[(size_t)r * 4u * groups + ((uint32_t)branch * 2u + lag) * groups + g];
        total += (b + d) * xv;
    }
    y[(size_t)r * width + ch] = res ? (res[(size_t)r * width + ch] + total) : total;
}

__global__ void k_dflash2_hip_norm_rope(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out_f32,
    uint16_t       *__restrict__ out_ring,
    const uint32_t *__restrict__ d_ctx_state,
    uint32_t rows, uint32_t heads, uint32_t dim,
    uint32_t start_pos_const, uint32_t ring_cap,
    float eps, float theta) {
    const uint32_t head = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (head >= heads || row >= rows) return;

    const uint32_t base_pos = d_ctx_state ? d_ctx_state[1] : start_pos_const;
    const uint32_t pos = base_pos + row;
    const float *src = X + ((size_t)row * heads + head) * dim;
    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = src[lane + 32u * j]; sum = fmaf(v[j], v[j], sum); }
    const float inv = rsqrtf(hd_wave_sum_bcast(sum) / (float)dim + eps);

    __shared__ float nrm[128];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        nrm[d] = v[j] * inv * hd_bf16_to_f32(w[d]);
    }
    __syncthreads();

    const uint32_t half_dim = dim >> 1u;
    const float fpos = (float)pos;
    const float log2_theta = log2f(theta);

    if (out_f32) {
        float *dst = out_f32 + ((size_t)row * heads + head) * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = lane + 32u * j;
            uint32_t i = d % half_dim;
            float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
            float c = cosf(angle), s = sinf(angle);
            float re = nrm[i], im = nrm[i + half_dim];
            dst[d] = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
        }
    }
    if (out_ring) {
        const size_t slot = (size_t)(pos % ring_cap);
        uint16_t *dst = out_ring + (slot * heads + head) * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = lane + 32u * j;
            uint32_t i = d % half_dim;
            float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
            float c = cosf(angle), s = sinf(angle);
            float re = nrm[i], im = nrm[i + half_dim];
            float val = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
            dst[d] = hd_f32_to_bf16_u16(val);
        }
    }
}

__global__ void k_dflash2_hip_write_v_ring(
    const float *__restrict__ V, uint16_t *__restrict__ V_ring,
    uint32_t rows, uint32_t width, uint32_t start_pos, uint32_t ring_cap) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= width) return;
    const size_t slot = (size_t)((start_pos + r) % ring_cap);
    V_ring[slot * width + c] = hd_f32_to_bf16_u16(V[(size_t)r * width + c]);
}

__global__ void k_dflash2_hip_attend(
    const float    *__restrict__ Q,
    const float    *__restrict__ KB,
    const float    *__restrict__ VB,
    const uint16_t *__restrict__ KR,
    const uint16_t *__restrict__ VR,
    const uint32_t *__restrict__ d_ctx_state,
    float          *__restrict__ O,
    uint32_t B, uint32_t heads, uint32_t kv_heads,
    uint32_t ring_cap, uint32_t window, float scale) {
    const uint32_t kv   = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t g    = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t G    = heads / kv_heads;
    const uint32_t head = kv * G + g;

    const uint32_t ctx_begin = d_ctx_state[0];
    const uint32_t ctx_end   = d_ctx_state[1];
    const uint32_t lo = (ctx_end > window && ctx_end - window > ctx_begin) ? (ctx_end - window) : ctx_begin;

    constexpr float LOG2E = 1.4426950408889634f;
    const float4 qv4 = *(const float4 *)(Q + ((size_t)row * heads + head) * 128u + lane * 4u);
    const float sc2 = scale * LOG2E;
    const float q0 = qv4.x * sc2, q1 = qv4.y * sc2, q2 = qv4.z * sc2, q3 = qv4.w * sc2;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float top = -INFINITY, mass = 0.0f;
    const size_t ld = (size_t)kv_heads * 128u;

    for (uint32_t pos = lo; pos < ctx_end; ++pos) {
        const size_t at = (size_t)(pos % ring_cap) * ld + (size_t)kv * 128u + lane * 4u;
        const uint2 kv_pk = *(const uint2 *)(KR + at);
        const uint2 vv_pk = *(const uint2 *)(VR + at);
        float dot = fmaf(q0, hd_bf16_to_f32(kv_pk.x & 0xFFFFu),
                    fmaf(q1, hd_bf16_to_f32(kv_pk.x >> 16u),
                    fmaf(q2, hd_bf16_to_f32(kv_pk.y & 0xFFFFu),
                         q3 * hd_bf16_to_f32(kv_pk.y >> 16u))));
        float sc = hd_wave_sum_bcast(dot);
        float peak = fmaxf(top, sc);
        float rsc = (top == -INFINITY) ? 0.0f : exp2f(top - peak);
        float w = exp2f(sc - peak);
        mass = fmaf(mass, rsc, w);
        a0 = fmaf(w, hd_bf16_to_f32(vv_pk.x & 0xFFFFu), a0 * rsc);
        a1 = fmaf(w, hd_bf16_to_f32(vv_pk.x >> 16u), a1 * rsc);
        a2 = fmaf(w, hd_bf16_to_f32(vv_pk.y & 0xFFFFu), a2 * rsc);
        a3 = fmaf(w, hd_bf16_to_f32(vv_pk.y >> 16u), a3 * rsc);
        top = peak;
    }
    for (uint32_t j = 0u; j < B; ++j) {
        const size_t at = ((size_t)j * kv_heads + kv) * 128u + lane * 4u;
        const float4 kv4 = *(const float4 *)(KB + at);
        const float4 vv4 = *(const float4 *)(VB + at);
        float dot = fmaf(q0, kv4.x, fmaf(q1, kv4.y, fmaf(q2, kv4.z, q3 * kv4.w)));
        float sc = hd_wave_sum_bcast(dot);
        float peak = fmaxf(top, sc);
        float rsc = (top == -INFINITY) ? 0.0f : exp2f(top - peak);
        float w = exp2f(sc - peak);
        mass = fmaf(mass, rsc, w);
        a0 = fmaf(w, vv4.x, a0 * rsc);
        a1 = fmaf(w, vv4.y, a1 * rsc);
        a2 = fmaf(w, vv4.z, a2 * rsc);
        a3 = fmaf(w, vv4.w, a3 * rsc);
        top = peak;
    }

    const float inv_m = 1.0f / mass;
    *(float4 *)(O + ((size_t)row * heads + head) * 128u + lane * 4u) =
        make_float4(a0 * inv_m, a1 * inv_m, a2 * inv_m, a3 * inv_m);
}

__global__ void __launch_bounds__(1024) k_dflash2_hip_topk16_fast(
    const float *__restrict__ logits,
    uint32_t    *__restrict__ out_ids,
    float       *__restrict__ out_vals,
    uint32_t vocab) {
    const uint32_t row  = blockIdx.x;
    const uint32_t t    = threadIdx.x;
    const uint32_t wave = t >> 5u;
    const uint32_t lane = t & 31u;
    const float *L = logits + (size_t)row * vocab;

    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint32_t ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

    for (uint32_t i = t; i < vocab; i += 1024u) {
        float v = L[i];
        if (v > tv[3] || (v == tv[3] && i < ti[3])) {
            tv[3] = v; ti[3] = i;
            if (tv[3] > tv[2] || (tv[3] == tv[2] && ti[3] < ti[2])) {
                float f = tv[2]; tv[2] = tv[3]; tv[3] = f;
                uint32_t u = ti[2]; ti[2] = ti[3]; ti[3] = u;
                if (tv[2] > tv[1] || (tv[2] == tv[1] && ti[2] < ti[1])) {
                    f = tv[1]; tv[1] = tv[2]; tv[2] = f;
                    u = ti[1]; ti[1] = ti[2]; ti[2] = u;
                    if (tv[1] > tv[0] || (tv[1] == tv[0] && ti[1] < ti[0])) {
                        f = tv[0]; tv[0] = tv[1]; tv[1] = f;
                        u = ti[0]; ti[0] = ti[1]; ti[1] = u;
                    }
                }
            }
        }
    }

    __shared__ float    sm_val[32 * 16];
    __shared__ uint32_t sm_idx[32 * 16];

    int ptr = 0;
    for (int k = 0; k < 16; ++k) {
        float cv = (ptr < 4) ? tv[ptr] : -INFINITY;
        uint32_t ci = (ptr < 4) ? ti[ptr] : 0xFFFFFFFFu;
        float bv = cv; uint32_t bi = ci;
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ci == bi && ptr < 4) ++ptr;
        if (lane == 0u) { sm_val[wave * 16u + k] = bv; sm_idx[wave * 16u + k] = bi; }
    }
    __syncthreads();

    if (wave == 0u) {
        int wptr = 0;
        const float *my_v = sm_val + lane * 16u;
        const uint32_t *my_i = sm_idx + lane * 16u;
        for (int k = 0; k < 16; ++k) {
            float cv = (wptr < 16) ? my_v[wptr] : -INFINITY;
            uint32_t ci = (wptr < 16) ? my_i[wptr] : 0xFFFFFFFFu;
            float bv = cv; uint32_t bi = ci;
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                float ov = __shfl_xor(bv, off, 32);
                uint32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (ci == bi && wptr < 16) ++wptr;
            if (lane == 0u) { out_ids[row * 16u + k] = bi; out_vals[row * 16u + k] = bv; }
        }
    }
}

/* =========================================================================
 * 4B. R2-3a Quantized DFlash2 (Q4_g64) + Vocab-Trimmed Q4_g64 Draft lm_head
 * ========================================================================= */

__global__ void __launch_bounds__(32) k_flint_hip_quant_bf16_to_q4_g64(
    const uint16_t *__restrict__ W_bf16,
    uint8_t        *__restrict__ W_codes,
    uint32_t       *__restrict__ W_sb,
    uint32_t N, uint32_t K) {
    const uint32_t n = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_groups = K >> 6u;
    if (n >= N || g >= n_groups) return;

    const size_t base = (size_t)n * K + ((size_t)g << 6u);
    const float w0 = hd_bf16_to_f32(W_bf16[base + lane * 2u + 0u]);
    const float w1 = hd_bf16_to_f32(W_bf16[base + lane * 2u + 1u]);
    const float wmin = hd_wave_min_bcast(fminf(w0, w1));
    const float wmax = hd_wave_max_bcast(fmaxf(w0, w1));
    const float sc   = (wmax > wmin + 1e-12f) ? ((wmax - wmin) * (1.0f / 15.0f)) : 0.0f;
    const float inv  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = (uint32_t)max(0, min(15, __float2int_rn((w0 - wmin) * inv)));
    const uint32_t q1 = (uint32_t)max(0, min(15, __float2int_rn((w1 - wmin) * inv)));
    W_codes[(size_t)n * (K >> 1u) + (size_t)g * 32u + lane] = (uint8_t)(q0 | (q1 << 4u));
    if (lane == 0u) {
        W_sb[(size_t)n * n_groups + g] = (uint32_t)hd_f32_to_f16_u16(sc) | ((uint32_t)hd_f32_to_f16_u16(wmin) << 16u);
    }
}

__global__ void __launch_bounds__(32) k_flint_hip_requant_q6_to_q4_g64(
    const uint8_t  *__restrict__ Q6_codes,
    const uint32_t *__restrict__ Q6_sb,
    uint8_t        *__restrict__ Q4_codes,
    uint32_t       *__restrict__ Q4_sb,
    uint32_t N, uint32_t K) {
    const uint32_t n = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_groups = K >> 6u;
    if (n >= N || g >= n_groups) return;

    const uint32_t sb6 = Q6_sb[(size_t)n * n_groups + g];
    const float sc6 = hd_f16_to_f32((uint16_t)(sb6 & 0xFFFFu));
    const float bi6 = hd_f16_to_f32((uint16_t)(sb6 >> 16u));

    const size_t row_bytes6 = (size_t)(K >> 2u) * 3u;
    const uint8_t *gp6 = Q6_codes + (size_t)n * row_bytes6 + (size_t)g * 48u;
    /* Each 4 weights = 3 bytes; lane handles weights (2*lane, 2*lane+1) inside chunk (lane >> 1) */
    const uint32_t chunk = lane >> 1u; /* 0..15 */
    const uint32_t half  = lane & 1u;  /* 0 -> (0,1), 1 -> (2,3) */
    const uint32_t bits24 = (uint32_t)gp6[chunk * 3u + 0u] |
                            ((uint32_t)gp6[chunk * 3u + 1u] << 8u) |
                            ((uint32_t)gp6[chunk * 3u + 2u] << 16u);
    const uint32_t i0 = (half == 0u) ? (bits24 & 63u) : ((bits24 >> 12u) & 63u);
    const uint32_t i1 = (half == 0u) ? ((bits24 >> 6u) & 63u) : ((bits24 >> 18u) & 63u);
    const float w0 = fmaf(sc6, (float)i0, bi6);
    const float w1 = fmaf(sc6, (float)i1, bi6);

    const float wmin = hd_wave_min_bcast(fminf(w0, w1));
    const float wmax = hd_wave_max_bcast(fmaxf(w0, w1));
    const float sc   = (wmax > wmin + 1e-12f) ? ((wmax - wmin) * (1.0f / 15.0f)) : 0.0f;
    const float inv  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = (uint32_t)max(0, min(15, __float2int_rn((w0 - wmin) * inv)));
    const uint32_t q1 = (uint32_t)max(0, min(15, __float2int_rn((w1 - wmin) * inv)));
    Q4_codes[(size_t)n * (K >> 1u) + (size_t)g * 32u + lane] = (uint8_t)(q0 | (q1 << 4u));
    if (lane == 0u) {
        Q4_sb[(size_t)n * n_groups + g] = (uint32_t)hd_f32_to_f16_u16(sc) | ((uint32_t)hd_f32_to_f16_u16(wmin) << 16u);
    }
}

/* Zero-LDS, Zero-Barrier, Channel-Swizzled Hoisted-i8 Q4_g64 v_dot4 Kernel (DFlash2 B<=8 -> 200+ GB/s!) */
template <int MAX_M>
__global__ void __launch_bounds__(128) k_flint_hip_q4_m8_hoisted_dot4(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const float    *__restrict__ X_sum,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out0,
    float          *__restrict__ Out1,
    float          *__restrict__ Out2,
    uint32_t M, uint32_t N0, uint32_t N1, uint32_t N2, uint32_t K) {
    const uint32_t N = N0 + N1 + N2;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = ((lane >> 2u) + wave) & 7u;
    const uint32_t n_groups = K >> 6u;
    const uint32_t n_steps  = (n_groups + 7u) >> 3u;
    const uint32_t step_off = ((n_steps & (n_steps - 1u)) == 0u) ? (blockIdx.x & (n_steps - 1u)) : (blockIdx.x % n_steps);
    const uint2    *w_u2    = (const uint2 *)(W_codes + (size_t)n * (K >> 1u));
    const uint32_t *s_row   = W_sb + (size_t)n * n_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t stp = 0u; stp < n_steps; ++stp) {
        uint32_t idx_s = stp + step_off;
        if (idx_s >= n_steps) idx_s -= n_steps;
        const uint32_t grp = (idx_s << 3u) + g_lane;
        if (grp < n_groups) {
            const uint2 pk = w_u2[(size_t)grp * 4u + sub];
            const uint32_t sb = s_row[grp];
            const float sc = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            const float bi = hd_f16_to_f32((uint16_t)(sb >> 16u));
            int b0, b1, b2, b3;
            hd_unpack_q4_u32_to_i8x8(pk.x, b0, b1);
            hd_unpack_q4_u32_to_i8x8(pk.y, b2, b3);
            const size_t x_idx = (size_t)grp * 4u + sub;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const uint4 a = ((const uint4 *)(X_i8 + (size_t)m * K))[x_idx];
                    const float a_sc = X_sc[(size_t)m * n_groups + grp];
                    const float a_sum = (sub == 0u) ? X_sum[(size_t)m * n_groups + grp] : 0.0f;
                    int32_t d = __builtin_amdgcn_sudot4(true, (int)a.x, true, b0,
                                __builtin_amdgcn_sudot4(true, (int)a.y, true, b1,
                                __builtin_amdgcn_sudot4(true, (int)a.z, true, b2,
                                __builtin_amdgcn_sudot4(true, (int)a.w, true, b3, 0, false), false), false), false);
                    acc[m] += fmaf(sc * a_sc, (float)d, bi * a_sum);
                }
            }
        }
    }

    float *dst_base = Out0;
    uint32_t dst_col = n;
    uint32_t dst_N   = N0;
    if (n >= N0) {
        if (n < N0 + N1) { dst_base = Out1; dst_col = n - N0; dst_N = N1; }
        else { dst_base = Out2; dst_col = n - N0 - N1; dst_N = N2; }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = hd_wave_sum(acc[m]);
            if (lane == 0u) dst_base[(size_t)m * dst_N + dst_col] = v;
        }
    }
}

/* Hoisted-i8 Wave32 Q4_g64 M<=8 Kernel for DFlash2 (zero in-loop X quantization, 200+ GB/s!)
 * Supports optional split outputs (up to 3 slices: e.g. Q+K+V or Gate+Up) in a single launch! */
__global__ void __launch_bounds__(128) k_flint_hip_q4_m8_hoisted_iu8_wmma(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const float    *__restrict__ X_sum,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    float          *__restrict__ Out0,
    float          *__restrict__ Out1,
    float          *__restrict__ Out2,
    uint32_t M, uint32_t N0, uint32_t N1, uint32_t N2, uint32_t K) {
    constexpr int BN = 64;
    const uint32_t N = N0 + N1 + N2;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t n_groups = K >> 6u;
    const size_t row_w_str = K >> 1u;

    __shared__ __attribute__((aligned(16))) int8_t smA[2][16][64];
    __shared__ float smASc[2][16];
    __shared__ float smSumX[2][16];

    h_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t gr = bn + wave * 16u + lane16;
    const uint32_t ar = tid >> 2u;       /* 0..31 (only 0..7 used for M<=8) */
    const uint32_t ac = tid & 3u;        /* 0..3 -> 16B each = 64B! */

    /* Prefetch group 0 */
    if (ar < M) {
        *(uint4 *)&smA[0][ar][ac << 4u] = ((const uint4 *)(X_i8 + (size_t)ar * K))[ac];
        if (ac == 0u) { smASc[0][ar] = X_sc[(size_t)ar * n_groups]; smSumX[0][ar] = X_sum[(size_t)ar * n_groups]; }
    } else if (ar < 16u) {
        *(uint4 *)&smA[0][ar][ac << 4u] = make_uint4(0u, 0u, 0u, 0u);
        if (ac == 0u) { smASc[0][ar] = 0.0f; smSumX[0][ar] = 0.0f; }
    }
    uint4 w_cur = (gr < N) ? *(const uint4 *)(W_codes + (size_t)gr * row_w_str + half_w * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sb_cur = (gr < N) ? W_sb[(size_t)gr * n_groups] : 0u;
    __syncthreads();

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t buf = g & 1u;
        const uint32_t nbuf = buf ^ 1u;
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sb_nxt = 0u;
        if (g + 1u < n_groups) {
            const uint32_t nk0 = (g + 1u) << 6u;
            if (ar < M) {
                *(uint4 *)&smA[nbuf][ar][ac << 4u] = ((const uint4 *)(X_i8 + (size_t)ar * K + nk0))[ac];
                if (ac == 0u) {
                    smASc[nbuf][ar] = X_sc[(size_t)ar * n_groups + (g + 1u)];
                    smSumX[nbuf][ar] = X_sum[(size_t)ar * n_groups + (g + 1u)];
                }
            }
            if (gr < N) {
                w_nxt = *(const uint4 *)(W_codes + (size_t)gr * row_w_str + (nk0 >> 1u) + half_w * 16u);
                sb_nxt = W_sb[(size_t)gr * n_groups + (g + 1u)];
            }
        }

        uint32_t ox = __shfl_xor(w_cur.x, 16, 32), oy = __shfl_xor(w_cur.y, 16, 32);
        uint32_t oz = __shfl_xor(w_cur.z, 16, 32), ow = __shfl_xor(w_cur.w, 16, 32);
        uint32_t words[8] = {
            (half_w == 0u) ? w_cur.x : ox, (half_w == 0u) ? w_cur.y : oy,
            (half_w == 0u) ? w_cur.z : oz, (half_w == 0u) ? w_cur.w : ow,
            (half_w == 0u) ? ox : w_cur.x, (half_w == 0u) ? oy : w_cur.y,
            (half_w == 0u) ? oz : w_cur.z, (half_w == 0u) ? ow : w_cur.w,
        };
        h_i32x8 iq = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 av = *(const uint4 *)&smA[buf][lane16][(uint32_t)ks * 16u];
            h_i32x4 af = {(int)av.x, (int)av.y, (int)av.z, (int)av.w};
            int b0, b1, b2, b3;
            hd_unpack_q4_u32_to_i8x8(words[ks * 2 + 0], b0, b1);
            hd_unpack_q4_u32_to_i8x8(words[ks * 2 + 1], b2, b3);
            h_i32x4 bf = {b0, b1, b2, b3};
            iq = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, iq, false);
        }
        const float sc = hd_f16_to_f32((uint16_t)(sb_cur & 0xFFFFu));
        const float bi = hd_f16_to_f32((uint16_t)(sb_cur >> 16u));
        #pragma unroll
        for (int i = 0; i < 4; ++i) { /* M <= 8 -> rows 0..7 = i in 0..3! */
            const uint32_t ml = (uint32_t)(2 * i) + half_w;
            acc[i] += fmaf(sc * smASc[buf][ml], (float)iq[i], bi * smSumX[buf][ml]);
        }
        w_cur = w_nxt;
        sb_cur = sb_nxt;
        __syncthreads();
    }

    if (gr < N) {
        float *dst_base = Out0;
        uint32_t dst_col = gr;
        uint32_t dst_N   = N0;
        if (gr >= N0) {
            if (gr < N0 + N1) { dst_base = Out1; dst_col = gr - N0; dst_N = N1; }
            else { dst_base = Out2; dst_col = gr - N0 - N1; dst_N = N2; }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t row = (uint32_t)(2 * i) + half_w;
            if (row < M) dst_base[(size_t)row * dst_N + dst_col] = acc[i];
        }
    }
}

/* Fast INT8 v_dot4 Vocab-Trimmed Q4_g64 Draft lm_head (2-row/wave + software prefetch!) */
template <int MAX_M>
__global__ void __launch_bounds__(128) k_flint_hip_q4_indexed_lmhead_i8(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const float    *__restrict__ X_sum,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    const uint32_t *__restrict__ extra_ids,
    float          *__restrict__ Out,
    uint32_t M, uint32_t base_vocab, uint32_t trim_n, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t out0 = (blockIdx.x * 4u + wave) * 2u;
    if (out0 >= trim_n) return;
    const uint32_t out1 = out0 + 1u;
    const bool has1 = (out1 < trim_n);

    const uint32_t r0 = (out0 < base_vocab) ? out0 : extra_ids[out0 - base_vocab];
    const uint32_t r1 = has1 ? ((out1 < base_vocab) ? out1 : extra_ids[out1 - base_vocab]) : r0;
    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = lane >> 2u;
    const uint32_t n_groups = K >> 6u;
    const uint2    *w0_u2   = (const uint2 *)(W_codes + (size_t)r0 * (K >> 1u));
    const uint32_t *s0_row  = W_sb + (size_t)r0 * n_groups;
    const uint2    *w1_u2   = (const uint2 *)(W_codes + (size_t)r1 * (K >> 1u));
    const uint32_t *s1_row  = W_sb + (size_t)r1 * n_groups;

    float acc0[MAX_M], acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        if (grp < n_groups) {
            const uint2 pk0 = w0_u2[(size_t)grp * 4u + sub];
            const uint32_t sb0 = s0_row[grp];
            const float sc0 = hd_f16_to_f32((uint16_t)(sb0 & 0xFFFFu));
            const float bi0 = hd_f16_to_f32((uint16_t)(sb0 >> 16u));
            int b00, b01, b02, b03;
            hd_unpack_q4_u32_to_i8x8(pk0.x, b00, b01);
            hd_unpack_q4_u32_to_i8x8(pk0.y, b02, b03);

            int b10 = 0, b11 = 0, b12 = 0, b13 = 0;
            float sc1 = 0.0f, bi1 = 0.0f;
            if (has1) {
                const uint2 pk1 = w1_u2[(size_t)grp * 4u + sub];
                const uint32_t sb1 = s1_row[grp];
                sc1 = hd_f16_to_f32((uint16_t)(sb1 & 0xFFFFu));
                bi1 = hd_f16_to_f32((uint16_t)(sb1 >> 16u));
                hd_unpack_q4_u32_to_i8x8(pk1.x, b10, b11);
                hd_unpack_q4_u32_to_i8x8(pk1.y, b12, b13);
            }

            const size_t x_idx = (size_t)grp * 4u + sub;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const uint4 a = ((const uint4 *)(X_i8 + (size_t)m * K))[x_idx];
                    const float a_sc = X_sc[(size_t)m * n_groups + grp];
                    const float a_sum = (sub == 0u) ? X_sum[(size_t)m * n_groups + grp] : 0.0f;
                    int32_t d0 = __builtin_amdgcn_sudot4(true, (int)a.x, true, b00,
                                 __builtin_amdgcn_sudot4(true, (int)a.y, true, b01,
                                 __builtin_amdgcn_sudot4(true, (int)a.z, true, b02,
                                 __builtin_amdgcn_sudot4(true, (int)a.w, true, b03, 0, false), false), false), false);
                    acc0[m] += fmaf(sc0 * a_sc, (float)d0, bi0 * a_sum);
                    if (has1) {
                        int32_t d1 = __builtin_amdgcn_sudot4(true, (int)a.x, true, b10,
                                     __builtin_amdgcn_sudot4(true, (int)a.y, true, b11,
                                     __builtin_amdgcn_sudot4(true, (int)a.z, true, b12,
                                     __builtin_amdgcn_sudot4(true, (int)a.w, true, b13, 0, false), false), false), false);
                        acc1[m] += fmaf(sc1 * a_sc, (float)d1, bi1 * a_sum);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v0 = hd_wave_sum(acc0[m]);
            if (lane == 0u) Out[(size_t)m * trim_n + out0] = v0;
            if (has1) {
                float v1 = hd_wave_sum(acc1[m]);
                if (lane == 0u) Out[(size_t)m * trim_n + out1] = v1;
            }
        }
    }
}

/* Vocab-Trimmed Q4_g64 Draft lm_head: contiguous base [0..base_vocab) + dynamic extra_ids[] */
template <int MAX_M>
__global__ void __launch_bounds__(128) k_flint_hip_q4_indexed_lmhead(
    const float    *__restrict__ X,
    const uint8_t  *__restrict__ W_codes,
    const uint32_t *__restrict__ W_sb,
    const uint32_t *__restrict__ extra_ids,
    float          *__restrict__ Out,
    uint32_t M, uint32_t base_vocab, uint32_t trim_n, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t out_idx = blockIdx.x * 4u + wave;
    if (out_idx >= trim_n) return;

    const uint32_t row_id = (out_idx < base_vocab) ? out_idx : extra_ids[out_idx - base_vocab];
    const uint32_t sub      = lane & 3u;
    const uint32_t g_lane   = lane >> 2u;
    const uint32_t n_groups = K >> 6u;
    const uint2    *w_u2    = (const uint2 *)(W_codes + (size_t)row_id * (K >> 1u));
    const uint32_t *s_row   = W_sb + (size_t)row_id * n_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 8u) {
        const uint32_t grp = g0 + g_lane;
        if (grp < n_groups) {
            const uint2 pk = w_u2[(size_t)grp * 4u + sub];
            const uint32_t sb = s_row[grp];
            const float sc = hd_f16_to_f32((uint16_t)(sb & 0xFFFFu));
            const float bi = hd_f16_to_f32((uint16_t)(sb >> 16u));
            float2 p0 = hd_unpack_q4_pair_0x6400(pk.x & 0xFFu);
            float2 p1 = hd_unpack_q4_pair_0x6400((pk.x >> 8u) & 0xFFu);
            float2 p2 = hd_unpack_q4_pair_0x6400((pk.x >> 16u) & 0xFFu);
            float2 p3 = hd_unpack_q4_pair_0x6400(pk.x >> 24u);
            float2 p4 = hd_unpack_q4_pair_0x6400(pk.y & 0xFFu);
            float2 p5 = hd_unpack_q4_pair_0x6400((pk.y >> 8u) & 0xFFu);
            float2 p6 = hd_unpack_q4_pair_0x6400((pk.y >> 16u) & 0xFFu);
            float2 p7 = hd_unpack_q4_pair_0x6400(pk.y >> 24u);
            const uint32_t k_off = (grp << 6u) + (sub << 4u);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const float4 *xp = (const float4 *)(X + (size_t)m * K + k_off);
                    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                    float dq = 0.0f;
                    dq = fmaf(x0.x, p0.x, dq); dq = fmaf(x0.y, p0.y, dq); dq = fmaf(x0.z, p1.x, dq); dq = fmaf(x0.w, p1.y, dq);
                    dq = fmaf(x1.x, p2.x, dq); dq = fmaf(x1.y, p2.y, dq); dq = fmaf(x1.z, p3.x, dq); dq = fmaf(x1.w, p3.y, dq);
                    dq = fmaf(x2.x, p4.x, dq); dq = fmaf(x2.y, p4.y, dq); dq = fmaf(x2.z, p5.x, dq); dq = fmaf(x2.w, p5.y, dq);
                    dq = fmaf(x3.x, p6.x, dq); dq = fmaf(x3.y, p6.y, dq); dq = fmaf(x3.z, p7.x, dq); dq = fmaf(x3.w, p7.y, dq);
                    float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                             + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
                    acc[m] += fmaf(sc, dq, bi * sx);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = hd_wave_sum(acc[m]);
            if (lane == 0u) Out[(size_t)m * trim_n + out_idx] = v;
        }
    }
}

static void launch_flint_hip_q4_indexed_lmhead(
    const float *X, const uint8_t *W_codes, const uint32_t *W_sb, const uint32_t *extra_ids,
    float *Out, uint32_t M, uint32_t base_vocab, uint32_t trim_n, uint32_t K, hipStream_t stream) {
    dim3 grid((trim_n + 3u) / 4u);
    if (M == 1u) {
        hipLaunchKernelGGL(k_flint_hip_q4_indexed_lmhead<1>, grid, dim3(128), 0, stream, X, W_codes, W_sb, extra_ids, Out, M, base_vocab, trim_n, K);
    } else if (M == 2u) {
        hipLaunchKernelGGL(k_flint_hip_q4_indexed_lmhead<2>, grid, dim3(128), 0, stream, X, W_codes, W_sb, extra_ids, Out, M, base_vocab, trim_n, K);
    } else if (M == 3u) {
        hipLaunchKernelGGL(k_flint_hip_q4_indexed_lmhead<3>, grid, dim3(128), 0, stream, X, W_codes, W_sb, extra_ids, Out, M, base_vocab, trim_n, K);
    } else if (M == 4u) {
        hipLaunchKernelGGL(k_flint_hip_q4_indexed_lmhead<4>, grid, dim3(128), 0, stream, X, W_codes, W_sb, extra_ids, Out, M, base_vocab, trim_n, K);
    } else {
        hipLaunchKernelGGL(k_flint_hip_q4_indexed_lmhead<7>, grid, dim3(128), 0, stream, X, W_codes, W_sb, extra_ids, Out, M, base_vocab, trim_n, K);
    }
}

/* =========================================================================
 * Dispatch Wrappers (Backed Directly by SiOQ sioq_gfx115x.o!)
 * ========================================================================= */

static int g_flint_prefill_iu8 = 1;

static void launch_flint_hip_linear(
    const flint_linear_t *lin, const float *X, float *Out, uint32_t M, hipStream_t stream) {
    if (lin->tier == 22u /* Q6_G64 */) {
        if (M == 1u) {
            hipLaunchKernelGGL(k_flint_hip_q6_decode_m<1>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M == 2u) {
            hipLaunchKernelGGL(k_flint_hip_q6_decode_m<2>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M == 3u) {
            hipLaunchKernelGGL(k_flint_hip_q6_decode_m<3>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M == 4u) {
            hipLaunchKernelGGL(k_flint_hip_q6_decode_m<4>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M == 5u) {
            hipLaunchKernelGGL(k_flint_hip_q6_decode_m<5>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M <= 8u) {
            hipLaunchKernelGGL(k_flint_hip_q6_decode_m<8>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M <= 16u) {
            hipLaunchKernelGGL(k_flint_hip_q6_m16_wmma, dim3((lin->rows + 63u) / 64u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M >= 64u && (g_flint_prefill_iu8 & 1)) {
            hipLaunchKernelGGL(k_flint_hip_q6_prefill_iu8_wmma, dim3((lin->rows + 63u) / 64u, (M + 63u) / 64u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else {
            (void)sioq_gfx115x_q6_aff_g64(X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales,
                                          Out, M, lin->rows, lin->cols, stream);
        }
    } else if (lin->tier == 21u /* Q4_G64 */) {
        if (M == 1u) {
            hipLaunchKernelGGL(k_flint_hip_q4_decode_m1, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, lin->rows, lin->cols);
        } else if (M == 2u) {
            hipLaunchKernelGGL(k_flint_hip_q4_decode_m<2>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M == 3u) {
            hipLaunchKernelGGL(k_flint_hip_q4_decode_m<3>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M <= 4u) {
            hipLaunchKernelGGL(k_flint_hip_q4_decode_m<4>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else if (M <= 16u) {
            hipLaunchKernelGGL(k_flint_hip_q4_m16_iu8_wmma, dim3((lin->rows + 63u) / 64u), dim3(128), 0, stream,
                               X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales, Out, M, lin->rows, lin->cols);
        } else {
            (void)sioq_gfx115x_q4_aff_g64(X, (const uint8_t *)lin->data, (const uint32_t *)lin->scales,
                                          Out, M, lin->rows, lin->cols, stream);
        }
    } else if (lin->tier == 5u /* NVFP4 */) {
        (void)sioq_gfx115x_nvfp4_swar(X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales,
                                      lin->scale2_host[0], Out, M, lin->rows, lin->cols, stream);
    }
}

static void launch_flint_hip_bf16_linear(
    const float *X, const uint16_t *W, float *Out, uint32_t M, uint32_t N, uint32_t K, hipStream_t stream) {
    if (M == 1u) {
        hipLaunchKernelGGL(k_flint_hip_bf16_gemv_m1, dim3((N + 1u) / 2u), dim3(64), 0, stream, X, W, Out, N, K);
    } else if (M == 2u) {
        hipLaunchKernelGGL(k_flint_hip_bf16_gemv_m<2>, dim3((N + 1u) / 2u), dim3(64), 0, stream, X, W, Out, M, N, K);
    } else if (M == 3u) {
        hipLaunchKernelGGL(k_flint_hip_bf16_gemv_m<3>, dim3((N + 1u) / 2u), dim3(64), 0, stream, X, W, Out, M, N, K);
    } else if (M == 4u) {
        hipLaunchKernelGGL(k_flint_hip_bf16_gemv_m<4>, dim3((N + 1u) / 2u), dim3(64), 0, stream, X, W, Out, M, N, K);
    } else if (M == 5u) {
        hipLaunchKernelGGL(k_flint_hip_bf16_gemv_m<5>, dim3((N + 1u) / 2u), dim3(64), 0, stream, X, W, Out, M, N, K);
    } else if (M <= 8u) {
        hipLaunchKernelGGL(k_flint_hip_bf16_gemv_m<8>, dim3((N + 1u) / 2u), dim3(64), 0, stream, X, W, Out, M, N, K);
    } else if (M <= 16u) {
        hipLaunchKernelGGL(k_flint_hip_bf16_m16_wmma, dim3((N + 63u) / 64u), dim3(128), 0, stream, X, W, Out, M, N, K);
    } else {
        hipLaunchKernelGGL(k_flint_hip_bf16_gemm_wmma, dim3((N + 63u) / 64u, (M + 63u) / 64u), dim3(128), 0, stream, X, W, Out, M, N, K);
    }
}
