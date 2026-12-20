/*
 * SiOQ v0.9.8 NVIDIA Volta (sm_70) HI6 + 64B int8 LUT & Uniform HI6 Backend
 *
 * Optimized Volta sm_70 implementation:
 *   - Decode (M <= 8):
 *       * __shared__ uint8_t sm_lut[64] (0 bank conflicts on Volta: u/4 in 0..15 < 32,
 *         eliminates scalar 1B __ldg L1/TEX LSU contention vs e30f97a)
 *       * Wide streaming __ldcs (ld.global.cs) on uint4 lo (16B) + uint2 hi (8B) to
 *         protect V100's 6.0 MiB L2 cache and maximize HBM2 bandwidth
 *       * 4 consecutive lanes per K=128 block (32 weights/lane, 4 blocks/iter for
 *         RPW=16 half-warp or 8 blocks/iter for RPW=32 full-warp) with kAhead=2
 *         double-buffered global loads and exact ascending-kb 0-ULP accumulation
 *       * Half-warp odd-N safety: clamp row index + guard final store only so all
 *         32 lanes stay active across __shfl_sync / __shfl_down_sync
 *   - Prefill (M > 8):
 *       * Exact INT8 -> FP16 Tensor Core HMMA.884 (mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32)
 *         using fnfl-v100-qwen4's biased16 trick (__byte_perm + __hsub2 by 1152.0) for A & uniform B,
 *         and pre-converted __shared__ uint16_t sm_lut_h[64] FP16 table for LUT64 B
 *       * All int8 * int8 products and K=128 sums (|sum| <= 2^21 << 2^24) are exact in FP32
 *       * XOR-swizzled 16B shared-memory layout (0 bank conflicts), double-buffered SMEM scales
 *         (sm_as[2][BM], sm_ws[2][BN]), and branchless FULL_TILE fast path
 *       * Tile dispatch: BM=64xBN=64 (128 thr, 4 CTAs/SM) for M <= 64;
 *                        BM=128xBN=64 (256 thr, 2 CTAs/SM) for M > 64
 *
 * All kernels target sm_70 cleanly with 0 B register spills and strict 0-ULP parity
 * vs C11 sioq_hi6_lut64_gemm_i8_blk128_ref / sioq_hi6_gemm_i8_blk128_ref.
 */

#include "sioq_sm70_hi6.h"

#include <cuda_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float d_sm70_f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

static __device__ __forceinline__ uint32_t d_sm70_hsub2_u32(uint32_t a, uint32_t b) {
    const half2 r = __hsub2(*reinterpret_cast<const half2 *>(&a),
                            *reinterpret_cast<const half2 *>(&b));
    return *reinterpret_cast<const uint32_t *>(&r);
}

/* Exact lossless INT8x8 -> FP16x8 via Volta biased16 trick:
 *   u = s8 ^ 0x80 = s8 + 128 in [0, 255]
 *   (0x6400 | u) is exact 1024.0 + u in FP16
 *   subtract 1152.0 (0x6480) -> exact s8 in [-128, 127] in FP16. */
static __device__ __forceinline__ uint4 d_sm70_i8x8_to_f16x8(uint2 v) {
    constexpr uint32_t b1152 = 0x64806480u;
    const uint32_t u0 = v.x ^ 0x80808080u;
    const uint32_t u1 = v.y ^ 0x80808080u;
    return make_uint4(
        d_sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5140u), b1152),
        d_sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5342u), b1152),
        d_sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5140u), b1152),
        d_sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5342u), b1152));
}

static __device__ __forceinline__ uint32_t d_sm70_hi6_lut64_pack4_smem(
    const uint8_t *__restrict__ sm_lut, uint32_t lo16, uint32_t h8) {
    const uint32_t u0 = ((lo16 >>  0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = ((lo16 >>  4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = ((lo16 >>  8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
    return ((uint32_t)sm_lut[u0])
         | ((uint32_t)sm_lut[u1] <<  8u)
         | ((uint32_t)sm_lut[u2] << 16u)
         | ((uint32_t)sm_lut[u3] << 24u);
}

static __device__ __forceinline__ uint32_t d_sm70_hi6_unif_pack4(
    uint32_t lo16, uint32_t h8) {
    const uint32_t u0 = ((lo16 >>  0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = ((lo16 >>  4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = ((lo16 >>  8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
    const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
    return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

/* Uniform HI6 x8 directly to exact FP16x8:
 * (u6 << 2) is in [0, 252]; biased16(u6 << 2) - 1152.0 = exact (u6 << 2) - 128 in [-128, 124]. */
static __device__ __forceinline__ uint4 d_sm70_hi6_unif_x8_to_f16x8(uint32_t lo32, uint32_t hi16) {
    auto p4 = [](uint32_t l16, uint32_t h8) -> uint32_t {
        const uint32_t u = (((l16 >>  0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u))
                         | ((((l16 >>  4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u)) <<  8u)
                         | ((((l16 >>  8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u)) << 16u)
                         | ((((l16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u)) << 24u);
        return (u << 2u) & 0xFCFCFCFCu;
    };
    constexpr uint32_t b1152 = 0x64806480u;
    const uint32_t p0 = p4(lo32 & 0xFFFFu, hi16 & 0xFFu);
    const uint32_t p1 = p4(lo32 >> 16u,    hi16 >> 8u);
    return make_uint4(
        d_sm70_hsub2_u32(__byte_perm(p0, 0x64646464u, 0x5140u), b1152),
        d_sm70_hsub2_u32(__byte_perm(p0, 0x64646464u, 0x5342u), b1152),
        d_sm70_hsub2_u32(__byte_perm(p1, 0x64646464u, 0x5140u), b1152),
        d_sm70_hsub2_u32(__byte_perm(p1, 0x64646464u, 0x5342u), b1152));
}

/* LUT64 x8 directly to exact FP16x8 via 128B __shared__ uint16_t sm_lut_h[64] (0 bank conflicts). */
static __device__ __forceinline__ uint4 d_sm70_hi6_lut64_x8_to_f16x8(
    const uint16_t *__restrict__ smh, uint32_t lo32, uint32_t hi16) {
    return make_uint4(
        (uint32_t)smh[((lo32 >>  0u) & 0x0Fu) | (((hi16 >>  0u) & 3u) << 4u)]
            | ((uint32_t)smh[((lo32 >>  4u) & 0x0Fu) | (((hi16 >>  2u) & 3u) << 4u)] << 16u),
        (uint32_t)smh[((lo32 >>  8u) & 0x0Fu) | (((hi16 >>  4u) & 3u) << 4u)]
            | ((uint32_t)smh[((lo32 >> 12u) & 0x0Fu) | (((hi16 >>  6u) & 3u) << 4u)] << 16u),
        (uint32_t)smh[((lo32 >> 16u) & 0x0Fu) | (((hi16 >>  8u) & 3u) << 4u)]
            | ((uint32_t)smh[((lo32 >> 20u) & 0x0Fu) | (((hi16 >> 10u) & 3u) << 4u)] << 16u),
        (uint32_t)smh[((lo32 >> 24u) & 0x0Fu) | (((hi16 >> 12u) & 3u) << 4u)]
            | ((uint32_t)smh[((lo32 >> 28u) & 0x0Fu) | (((hi16 >> 14u) & 3u) << 4u)] << 16u));
}

static __device__ __forceinline__ void d_sm70_mma884(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)b0; (void)b1;
    __trap(); // HMMA.884 is sm_70-only; sm_80+ / sm_121a dispatches sioq_hi6_lut64.cu instead.
#endif
}

static __device__ __forceinline__ int32_t d_sm70_swz(int32_t x) {
    return ((x >> 1) & 1) | ((x >> 2) & 2);
}

static __device__ __forceinline__ uint32_t d_sm70_saddr(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ uint4 d_sm70_lds128(uint32_t a) {
    uint4 v;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(a));
    return v;
}

static __device__ __forceinline__ void d_sm70_sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

/* =========================================================================
 * Decode Kernels: RPW=16 half-warp/row (8 rows/CTA, 128 threads),
 *   uint4 lo (16B) + uint2 hi (8B) via __ldcs, kAhead=2 double-buffered,
 *   __shared__ uint8_t sm_lut[64] (0 bank conflicts on Volta),
 *   strict 0-ULP ascending-kb accumulation.
 *   Odd-N safe: row index is clamped so all 32 lanes execute __shfl_sync.
 * ========================================================================= */
template <int MAX_M, bool USE_LUT64, bool HAS_TAIL>
static __device__ __forceinline__ void d_sm70_hi6_decode_impl(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes,
    const uint8_t *__restrict__ scales_packed,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int RPW = 16;
    constexpr int THREADS = 128;
    constexpr int ROWS_PER_CTA = THREADS / RPW;   /* 8 rows/CTA */
    constexpr int BLKS_PER_ITER = RPW / 4;        /* 4 K=128 blocks/iter */
    constexpr int K_PER_ITER = BLKS_PER_ITER * 128; /* 512 K elements/iter */

    const uint32_t tid      = threadIdx.x;
    const uint32_t lane     = tid & 31u;
    const uint32_t row_in   = tid >> 4u;          /* 0..7 */
    const uint32_t rlane    = tid & 15u;          /* 0..15 */
    const uint32_t sub_id   = rlane >> 2u;        /* 0..3 */
    const uint32_t sub_lane = rlane & 3u;         /* 0..3 */
    const uint32_t row_base = lane & 16u;         /* 0 or 16 */

    __shared__ uint8_t sm_lut[64];
    if constexpr (USE_LUT64) {
        if (tid < 64u) sm_lut[tid] = scales_packed[tid];
        __syncthreads();
    }

    const uint32_t n = blockIdx.x * ROWS_PER_CTA + row_in;
    const bool row_valid = (n < N);
    const uint32_t n_safe = row_valid ? n : (N - 1u);

    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);
    const uint8_t  *rp = hi6_codes + (size_t)n_safe * row_stride;
    const uint16_t *sf = (const uint16_t *)(USE_LUT64 ? (scales_packed + 64u) : scales_packed)
                         + (size_t)n_safe * nb;

    auto unpack4 = [&](uint32_t lo16, uint32_t h8) -> uint32_t {
        if constexpr (USE_LUT64) return d_sm70_hi6_lut64_pack4_smem(sm_lut, lo16, h8);
        else return d_sm70_hi6_unif_pack4(lo16, h8);
    };

    float facc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) facc[m] = 0.0f;

    const uint32_t n_iters = nb / BLKS_PER_ITER;
    const uint32_t base_lo_off = rlane << 4u; /* 16 B per lane */
    const uint32_t base_hi_off = rlane << 3u; /*  8 B per lane */
    const uint32_t base_k      = rlane << 5u; /* 32 K elements per lane */

    auto process_iter = [&](uint32_t it, uint4 lo, uint2 hi, uint16_t ws_h) {
        const uint32_t kb = it * BLKS_PER_ITER;
        const uint32_t k_idx = it * K_PER_ITER + base_k;
        const float ws_val = (sub_lane == 0u) ? d_sm70_f16_to_f32(ws_h) : 0.0f;

        if constexpr (MAX_M == 1) {
            const uint4 a0 = __ldg((const uint4 *)(act_i8 + k_idx));
            const uint4 a1 = __ldg((const uint4 *)(act_i8 + k_idx + 16u));
            int32_t d = 0;
            d = __dp4a((int)a0.x, (int)unpack4(lo.x & 0xFFFFu,  hi.x & 0xFFu), d);
            d = __dp4a((int)a0.y, (int)unpack4(lo.x >> 16u,    (hi.x >>  8u) & 0xFFu), d);
            d = __dp4a((int)a0.z, (int)unpack4(lo.y & 0xFFFFu, (hi.x >> 16u) & 0xFFu), d);
            d = __dp4a((int)a0.w, (int)unpack4(lo.y >> 16u,     hi.x >> 24u), d);
            d = __dp4a((int)a1.x, (int)unpack4(lo.z & 0xFFFFu,  hi.y & 0xFFu), d);
            d = __dp4a((int)a1.y, (int)unpack4(lo.z >> 16u,    (hi.y >>  8u) & 0xFFu), d);
            d = __dp4a((int)a1.z, (int)unpack4(lo.w & 0xFFFFu, (hi.y >> 16u) & 0xFFu), d);
            d = __dp4a((int)a1.w, (int)unpack4(lo.w >> 16u,     hi.y >> 24u), d);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            float term = 0.0f;
            if (sub_lane == 0u) {
                const float as_val = __ldg(act_scales_blk128 + kb + sub_id);
                term = __fmul_rn(__fmul_rn((float)d, as_val), ws_val);
            }
            #pragma unroll
            for (int b = 0; b < BLKS_PER_ITER; ++b) {
                const float tb = __shfl_sync(0xFFFFFFFFu, term, row_base + (uint32_t)(b << 2));
                if (rlane == 0u) facc[0] = __fadd_rn(facc[0], tb);
            }
        } else {
            uint32_t w[8];
            w[0] = unpack4(lo.x & 0xFFFFu,  hi.x & 0xFFu);
            w[1] = unpack4(lo.x >> 16u,    (hi.x >>  8u) & 0xFFu);
            w[2] = unpack4(lo.y & 0xFFFFu, (hi.x >> 16u) & 0xFFu);
            w[3] = unpack4(lo.y >> 16u,     hi.x >> 24u);
            w[4] = unpack4(lo.z & 0xFFFFu,  hi.y & 0xFFu);
            w[5] = unpack4(lo.z >> 16u,    (hi.y >>  8u) & 0xFFu);
            w[6] = unpack4(lo.w & 0xFFFFu, (hi.y >> 16u) & 0xFFu);
            w[7] = unpack4(lo.w >> 16u,     hi.y >> 24u);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const uint4 a0 = __ldg((const uint4 *)(act_i8 + (size_t)m * K + k_idx));
                    const uint4 a1 = __ldg((const uint4 *)(act_i8 + (size_t)m * K + k_idx + 16u));
                    int32_t d = 0;
                    d = __dp4a((int)a0.x, (int)w[0], d);
                    d = __dp4a((int)a0.y, (int)w[1], d);
                    d = __dp4a((int)a0.z, (int)w[2], d);
                    d = __dp4a((int)a0.w, (int)w[3], d);
                    d = __dp4a((int)a1.x, (int)w[4], d);
                    d = __dp4a((int)a1.y, (int)w[5], d);
                    d = __dp4a((int)a1.z, (int)w[6], d);
                    d = __dp4a((int)a1.w, (int)w[7], d);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                    float term = 0.0f;
                    if (sub_lane == 0u) {
                        const float as_val = __ldg(act_scales_blk128 + (size_t)m * nb + kb + sub_id);
                        term = __fmul_rn(__fmul_rn((float)d, as_val), ws_val);
                    }
                    #pragma unroll
                    for (int b = 0; b < BLKS_PER_ITER; ++b) {
                        const float tb = __shfl_sync(0xFFFFFFFFu, term, row_base + (uint32_t)(b << 2));
                        if (rlane == 0u) facc[m] = __fadd_rn(facc[m], tb);
                    }
                }
            }
        }
    };

    if (n_iters > 0u) {
        uint4 lo_cur = __ldcs((const uint4 *)(rp + base_lo_off));
        uint2 hi_cur = __ldcs((const uint2 *)(rp + lo_bytes + base_hi_off));
        uint16_t ws_cur = (sub_lane == 0u) ? __ldg(sf + sub_id) : 0u;
        for (uint32_t it = 0u; it < n_iters; ++it) {
            uint4 lo_nxt;
            uint2 hi_nxt;
            uint16_t ws_nxt = 0u;
            if (it + 1u < n_iters) {
                const uint32_t nit = it + 1u;
                lo_nxt = __ldcs((const uint4 *)(rp + nit * (K_PER_ITER >> 1u) + base_lo_off));
                hi_nxt = __ldcs((const uint2 *)(rp + lo_bytes + nit * (K_PER_ITER >> 2u) + base_hi_off));
                if (sub_lane == 0u) ws_nxt = __ldg(sf + nit * BLKS_PER_ITER + sub_id);
            }
            process_iter(it, lo_cur, hi_cur, ws_cur);
            lo_cur = lo_nxt;
            hi_cur = hi_nxt;
            ws_cur = ws_nxt;
        }
    }

    /* Tail loop: handles nb % 4 != 0 (e.g., K=128, 256, 384). 16 lanes = 128 weights. */
    if constexpr (HAS_TAIL) for (uint32_t kb = n_iters * BLKS_PER_ITER; kb < nb; ++kb) {
        const uint32_t k_idx = (kb << 7u) + (rlane << 3u);
        const uint32_t lo32  = __ldg((const uint32_t *)(rp + (k_idx >> 1u)));
        const uint32_t hi16  = (uint32_t)__ldg((const uint16_t *)(rp + lo_bytes + (k_idx >> 2u)));
        const uint32_t w0    = unpack4(lo32 & 0xFFFFu, hi16 & 0xFFu);
        const uint32_t w1    = unpack4(lo32 >> 16u,    hi16 >> 8u);
        const float ws       = (rlane == 0u) ? d_sm70_f16_to_f32(__ldg(sf + kb)) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || (uint32_t)m < M) {
                const uint2 a8 = __ldg((const uint2 *)(act_i8 + (size_t)m * K + k_idx));
                int32_t d = __dp4a((int)a8.x, (int)w0, 0);
                d = __dp4a((int)a8.y, (int)w1, d);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (rlane == 0u) {
                    const float as = __ldg(act_scales_blk128 + (size_t)m * nb + kb);
                    facc[m] = __fadd_rn(facc[m], __fmul_rn(__fmul_rn((float)d, as), ws));
                }
            }
        }
    }

    if (rlane == 0u && row_valid) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || (uint32_t)m < M) out_C[(size_t)m * N + n] = facc[m];
        }
    }
}

template <int MAX_M, bool HAS_TAIL>
__global__ void __launch_bounds__(128) k_sioq_sm70_hi6_lut64_decode(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes,
    const uint8_t *__restrict__ hi_scales_packed,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    d_sm70_hi6_decode_impl<MAX_M, true, HAS_TAIL>(
        act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
}

template <int MAX_M, bool HAS_TAIL>
__global__ void __launch_bounds__(128) k_sioq_sm70_hi6_unif_decode(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scales_blk128,
    const uint8_t  *__restrict__ hi6_codes,
    const uint16_t *__restrict__ hi_scales_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    d_sm70_hi6_decode_impl<MAX_M, false, HAS_TAIL>(
        act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
}

/* =========================================================================
 * Prefill Kernels: Exact INT8 -> FP16 Tensor Core HMMA.884 (mma.sync.m8n8k4)
 *   - WM x WN warps, MI=2, NI=2 (32x32/warp -> BM=32*WM, BN=32*WN, BK=32)
 *   - XOR-swizzled 16B shared-memory layout (0 bank conflicts)
 *   - Double-buffered SMEM scales (sm_as[2][BM], sm_ws[2][BN])
 *   - Exact 0-ULP accumulation per K=128 block (4 stages)
 * ========================================================================= */
template <int WM, int WN, bool USE_LUT64, bool FULL_TILE>
static __device__ __forceinline__ void d_sm70_hmma_prefill_body(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scales_blk128,
    const uint8_t  *__restrict__ hi6_codes,
    const uint16_t *__restrict__ sf,
    uint8_t        *__restrict__ sm_buf,
    const uint16_t *__restrict__ sm_lut_h,
    float          (*sm_as)[32 * WM],
    float          (*sm_ws)[32 * WN],
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 32 * WM;
    constexpr int BN = 32 * WN;
    constexpr int T  = WM * WN * 32;
    constexpr int A_ITER = (BM * 4) / T;
    constexpr int B_ITER = (BN * 4) / T;
    constexpr int SB = (BM + BN) * 64;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp % WM;
    const int wn   = warp / WM;
    const int q    = (lane >> 2) & 3;
    const int ra   = (lane & 3) | ((lane >> 2) & 4);
    const int row0 = (int)blockIdx.y * BM;
    const int col0 = (int)blockIdx.x * BN;
    const uint32_t nb = K >> 7u;
    const int steps = (int)(K >> 5u);
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);

    const uint32_t s0 = d_sm70_saddr(sm_buf);
    uint32_t a_off[2], b_off[2];
    int a_swz[2], b_swz[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r = 32 * wm + 16 * mi + 8 * (q & 1) + ra;
        a_off[mi] = (uint32_t)(r * 64);
        a_swz[mi] = d_sm70_swz(r);
    }
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c = 32 * wn + 16 * ni + 8 * (q >> 1) + ra;
        b_off[ni] = (uint32_t)(BM * 64 + c * 64);
        b_swz[ni] = d_sm70_swz(c);
    }
    const int lr = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = 2 * ((lane >> 1) & 1);

    float iacc[4][8], facc[4][8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            iacc[t][i] = 0.0f;
            facc[t][i] = 0.0f;
        }
    }

    uint2    sa[A_ITER];
    uint32_t sbl[B_ITER];
    uint16_t sbh[B_ITER];

    auto fetch = [&](int s) {
        const int k0 = s * 32;
        #pragma unroll
        for (int i = 0; i < A_ITER; ++i) {
            const int ci = tid + i * T;
            const int r = ci >> 2, c = ci & 3;
            const int gr = row0 + r;
            sa[i] = (FULL_TILE || gr < (int)M)
                  ? __ldg((const uint2 *)(act_i8 + (size_t)gr * K + k0 + 8 * c))
                  : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int i = 0; i < B_ITER; ++i) {
            const int ci = tid + i * T;
            const int col = ci >> 2, c = ci & 3;
            const int gc = col0 + col;
            if (FULL_TILE || gc < (int)N) {
                const uint8_t *pw = hi6_codes + (size_t)gc * row_stride;
                const int gk = k0 + 8 * c;
                sbl[i] = __ldg((const uint32_t *)(pw + (gk >> 1)));
                sbh[i] = __ldg((const uint16_t *)(pw + lo_bytes + (gk >> 2)));
            } else {
                sbl[i] = 0u;
                sbh[i] = 0u;
            }
        }
    };

    auto store = [&](int buf) {
        const uint32_t base = s0 + (uint32_t)(buf * SB);
        #pragma unroll
        for (int i = 0; i < A_ITER; ++i) {
            const int ci = tid + i * T;
            const int r = ci >> 2, c = ci & 3;
            d_sm70_sts128(base + (uint32_t)(r * 64 + 16 * (c ^ d_sm70_swz(r))),
                          d_sm70_i8x8_to_f16x8(sa[i]));
        }
        #pragma unroll
        for (int i = 0; i < B_ITER; ++i) {
            const int ci = tid + i * T;
            const int col = ci >> 2, c = ci & 3;
            const uint4 bh = (FULL_TILE || col0 + col < (int)N)
                ? (USE_LUT64 ? d_sm70_hi6_lut64_x8_to_f16x8(sm_lut_h, sbl[i], (uint32_t)sbh[i])
                             : d_sm70_hi6_unif_x8_to_f16x8(sbl[i], (uint32_t)sbh[i]))
                : make_uint4(0u, 0u, 0u, 0u);
            d_sm70_sts128(base + (uint32_t)(BM * 64 + col * 64 + 16 * (c ^ d_sm70_swz(col))), bh);
        }
    };

    fetch(0);
    store(0);
    __syncthreads();

    #pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        const uint32_t base = s0 + (uint32_t)(buf * SB);
        if (s + 1 < steps) fetch(s + 1);

        if ((s & 3) == 2 && s + 2 < steps) {
            const uint32_t nkb = (uint32_t)((s >> 2) + 1);
            const int sbuf = (int)(nkb & 1u);
            #pragma unroll
            for (int i = tid; i < BM; i += T) {
                sm_as[sbuf][i] = (FULL_TILE || row0 + i < (int)M)
                    ? __ldg(act_scales_blk128 + (size_t)(row0 + i) * nb + nkb)
                    : 0.0f;
            }
            #pragma unroll
            for (int i = tid; i < BN; i += T) {
                sm_ws[sbuf][i] = (FULL_TILE || col0 + i < (int)N)
                    ? d_sm70_f16_to_f32(__ldg(sf + (size_t)(col0 + i) * nb + nkb))
                    : 0.0f;
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 bf[2], af[2];
            bf[0] = d_sm70_lds128(base + b_off[0] + (uint32_t)(16 * (c ^ b_swz[0])));
            bf[1] = d_sm70_lds128(base + b_off[1] + (uint32_t)(16 * (c ^ b_swz[1])));
            af[0] = d_sm70_lds128(base + a_off[0] + (uint32_t)(16 * (c ^ a_swz[0])));
            af[1] = d_sm70_lds128(base + a_off[1] + (uint32_t)(16 * (c ^ a_swz[1])));
            d_sm70_mma884(iacc[0], af[0].x, af[0].y, bf[0].x, bf[0].y);
            d_sm70_mma884(iacc[1], af[0].x, af[0].y, bf[1].x, bf[1].y);
            d_sm70_mma884(iacc[2], af[1].x, af[1].y, bf[0].x, bf[0].y);
            d_sm70_mma884(iacc[3], af[1].x, af[1].y, bf[1].x, bf[1].y);
            d_sm70_mma884(iacc[0], af[0].z, af[0].w, bf[0].z, bf[0].w);
            d_sm70_mma884(iacc[1], af[0].z, af[0].w, bf[1].z, bf[1].w);
            d_sm70_mma884(iacc[2], af[1].z, af[1].w, bf[0].z, bf[0].w);
            d_sm70_mma884(iacc[3], af[1].z, af[1].w, bf[1].z, bf[1].w);
        }

        if ((s & 3) == 3) {
            const int sbuf = (s >> 2) & 1;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rl0 = 32 * wm + 16 * mi + 8 * (q & 1) + lr;
                const float a0 = sm_as[sbuf][rl0];
                const float a1 = sm_as[sbuf][rl0 + 2];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int cl0 = 32 * wn + 16 * ni + 8 * (q >> 1) + cc;
                    const float w0 = sm_ws[sbuf][cl0 + 0];
                    const float w1 = sm_ws[sbuf][cl0 + 1];
                    const float w4 = sm_ws[sbuf][cl0 + 4];
                    const float w5 = sm_ws[sbuf][cl0 + 5];
                    float *it = iacc[2 * mi + ni];
                    float *ft = facc[2 * mi + ni];
                    ft[0] = __fadd_rn(ft[0], __fmul_rn(__fmul_rn(it[0], a0), w0));
                    ft[1] = __fadd_rn(ft[1], __fmul_rn(__fmul_rn(it[1], a0), w1));
                    ft[2] = __fadd_rn(ft[2], __fmul_rn(__fmul_rn(it[2], a1), w0));
                    ft[3] = __fadd_rn(ft[3], __fmul_rn(__fmul_rn(it[3], a1), w1));
                    ft[4] = __fadd_rn(ft[4], __fmul_rn(__fmul_rn(it[4], a0), w4));
                    ft[5] = __fadd_rn(ft[5], __fmul_rn(__fmul_rn(it[5], a0), w5));
                    ft[6] = __fadd_rn(ft[6], __fmul_rn(__fmul_rn(it[6], a1), w4));
                    ft[7] = __fadd_rn(ft[7], __fmul_rn(__fmul_rn(it[7], a1), w5));
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) it[i] = 0.0f;
                }
            }
        }

        if (s + 1 < steps) {
            store(buf ^ 1);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr0 = row0 + 32 * wm + 16 * mi + 8 * (q & 1) + lr;
        const int gr1 = gr0 + 2;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gc0 = col0 + 32 * wn + 16 * ni + 8 * (q >> 1) + cc;
            const float *ft = facc[2 * mi + ni];
            if constexpr (FULL_TILE) {
                float *r0 = out_C + (size_t)gr0 * N + gc0;
                float *r1 = out_C + (size_t)gr1 * N + gc0;
                r0[0] = ft[0]; r0[1] = ft[1]; r0[4] = ft[4]; r0[5] = ft[5];
                r1[0] = ft[2]; r1[1] = ft[3]; r1[4] = ft[6]; r1[5] = ft[7];
            } else {
                if (gr0 < (int)M) {
                    if (gc0 + 0 < (int)N) out_C[(size_t)gr0 * N + gc0 + 0] = ft[0];
                    if (gc0 + 1 < (int)N) out_C[(size_t)gr0 * N + gc0 + 1] = ft[1];
                    if (gc0 + 4 < (int)N) out_C[(size_t)gr0 * N + gc0 + 4] = ft[4];
                    if (gc0 + 5 < (int)N) out_C[(size_t)gr0 * N + gc0 + 5] = ft[5];
                }
                if (gr1 < (int)M) {
                    if (gc0 + 0 < (int)N) out_C[(size_t)gr1 * N + gc0 + 0] = ft[2];
                    if (gc0 + 1 < (int)N) out_C[(size_t)gr1 * N + gc0 + 1] = ft[3];
                    if (gc0 + 4 < (int)N) out_C[(size_t)gr1 * N + gc0 + 4] = ft[6];
                    if (gc0 + 5 < (int)N) out_C[(size_t)gr1 * N + gc0 + 5] = ft[7];
                }
            }
        }
    }
}

template <int WM, int WN, bool USE_LUT64, bool FULL_TILE, int MIN_BLK>
__global__ void __launch_bounds__(WM * WN * 32, MIN_BLK) k_sioq_sm70_hmma_prefill(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes,
    const uint8_t *__restrict__ scales_packed,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 32 * WM;
    constexpr int BN = 32 * WN;
    constexpr int T  = WM * WN * 32;
    constexpr int SB = (BM + BN) * 64;

    __shared__ __align__(16) uint8_t  sm_buf[2 * SB];
    __shared__ __align__(16) uint16_t sm_lut_h[64];
    __shared__ __align__(16) float    sm_as[2][BM];
    __shared__ __align__(16) float    sm_ws[2][BN];

    const int tid = (int)threadIdx.x;
    const int row0 = (int)blockIdx.y * BM;
    const int col0 = (int)blockIdx.x * BN;
    const uint32_t nb = K >> 7u;
    const uint16_t *sf = (const uint16_t *)(USE_LUT64 ? (scales_packed + 64u) : scales_packed);

    /* Stage LUT64 FP16 table + block-0 scales BEFORE any branch (odd-M/N safe) */
    if constexpr (USE_LUT64) {
        if (tid < 64) {
            const int8_t v = ((const int8_t *)scales_packed)[tid];
            sm_lut_h[tid] = __half_as_ushort(__float2half_rn((float)v));
        }
    }
    for (int i = tid; i < BM; i += T) {
        sm_as[0][i] = (FULL_TILE || row0 + i < (int)M)
            ? __ldg(act_scales_blk128 + (size_t)(row0 + i) * nb) : 0.0f;
    }
    for (int i = tid; i < BN; i += T) {
        sm_ws[0][i] = (FULL_TILE || col0 + i < (int)N)
            ? d_sm70_f16_to_f32(__ldg(sf + (size_t)(col0 + i) * nb)) : 0.0f;
    }
    __syncthreads();

    d_sm70_hmma_prefill_body<WM, WN, USE_LUT64, FULL_TILE>(
        act_i8, act_scales_blk128, hi6_codes, sf,
        sm_buf, sm_lut_h, sm_as, sm_ws, out_C, M, N, K);
}

/* =========================================================================
 * Public Host Dispatch Entry Points
 * ========================================================================= */
extern "C" cudaError_t sioq_sm70_hi6_lut64_gemm(
    const int8_t  *act_i8,
    const float   *act_scales_blk128,
    const uint8_t *hi6_codes,
    const uint8_t *hi_scales_packed,
    float         *out_C,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream) {
    if (!act_i8 || !act_scales_blk128 || !hi6_codes || !hi_scales_packed || !out_C ||
        M == 0u || N == 0u || K == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const bool has_tail = ((K & 511u) != 0u);
    if (M == 1u) {
        dim3 grid((N + 7u) / 8u);
        if (!has_tail) k_sioq_sm70_hi6_lut64_decode<1, false><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
        else k_sioq_sm70_hi6_lut64_decode<1, true><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
    } else if (M <= 4u) {
        dim3 grid((N + 7u) / 8u);
        if (!has_tail) k_sioq_sm70_hi6_lut64_decode<4, false><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
        else k_sioq_sm70_hi6_lut64_decode<4, true><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 7u) / 8u);
        if (!has_tail) k_sioq_sm70_hi6_lut64_decode<8, false><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
        else k_sioq_sm70_hi6_lut64_decode<8, true><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
    } else if (M <= 64u) {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        if ((M & 63u) == 0u && (N & 63u) == 0u) {
            k_sioq_sm70_hmma_prefill<2, 2, true, true, 4><<<grid, 128, 0, stream>>>(
                act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
        } else {
            k_sioq_sm70_hmma_prefill<2, 2, true, false, 4><<<grid, 128, 0, stream>>>(
                act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
        }
    } else {
        dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
        if ((M & 127u) == 0u && (N & 63u) == 0u) {
            k_sioq_sm70_hmma_prefill<4, 2, true, true, 2><<<grid, 256, 0, stream>>>(
                act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
        } else {
            k_sioq_sm70_hmma_prefill<4, 2, true, false, 2><<<grid, 256, 0, stream>>>(
                act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
        }
    }
    return cudaGetLastError();
}

extern "C" cudaError_t sioq_sm70_hi6_unif_gemm(
    const int8_t   *act_i8,
    const float    *act_scales_blk128,
    const uint8_t  *hi6_codes,
    const uint16_t *hi_scales_f16,
    float          *out_C,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream) {
    if (!act_i8 || !act_scales_blk128 || !hi6_codes || !hi_scales_f16 || !out_C ||
        M == 0u || N == 0u || K == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const bool has_tail = ((K & 511u) != 0u);
    if (M == 1u) {
        dim3 grid((N + 7u) / 8u);
        if (!has_tail) k_sioq_sm70_hi6_unif_decode<1, false><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_f16, out_C, M, N, K);
        else k_sioq_sm70_hi6_unif_decode<1, true><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_f16, out_C, M, N, K);
    } else if (M <= 4u) {
        dim3 grid((N + 7u) / 8u);
        if (!has_tail) k_sioq_sm70_hi6_unif_decode<4, false><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_f16, out_C, M, N, K);
        else k_sioq_sm70_hi6_unif_decode<4, true><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_f16, out_C, M, N, K);
    } else if (M <= 8u) {
        dim3 grid((N + 7u) / 8u);
        if (!has_tail) k_sioq_sm70_hi6_unif_decode<8, false><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_f16, out_C, M, N, K);
        else k_sioq_sm70_hi6_unif_decode<8, true><<<grid, 128, 0, stream>>>(
            act_i8, act_scales_blk128, hi6_codes, hi_scales_f16, out_C, M, N, K);
    } else if (M <= 64u) {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        if ((M & 63u) == 0u && (N & 63u) == 0u) {
            k_sioq_sm70_hmma_prefill<2, 2, false, true, 4><<<grid, 128, 0, stream>>>(
                act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
        } else {
            k_sioq_sm70_hmma_prefill<2, 2, false, false, 4><<<grid, 128, 0, stream>>>(
                act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
        }
    } else {
        dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
        if ((M & 127u) == 0u && (N & 63u) == 0u) {
            k_sioq_sm70_hmma_prefill<4, 2, false, true, 2><<<grid, 256, 0, stream>>>(
                act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
        } else {
            k_sioq_sm70_hmma_prefill<4, 2, false, false, 2><<<grid, 256, 0, stream>>>(
                act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
        }
    }
    return cudaGetLastError();
}

/* =========================================================================
 * Unmangled extern "C" __global__ Entry Points for CUDA Driver API
 * (cuModuleGetFunction in TensorFold Zig runtime)
 * ========================================================================= */
extern "C" {

__global__ void __launch_bounds__(128) tf_sioq_sm70_hi6_lut64_decode_m1(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint8_t *__restrict__ hi_scales_packed,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 511u) == 0u) d_sm70_hi6_decode_impl<1, true, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
    else d_sm70_hi6_decode_impl<1, true, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_sm70_hi6_lut64_decode_m4(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint8_t *__restrict__ hi_scales_packed,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 511u) == 0u) d_sm70_hi6_decode_impl<4, true, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
    else d_sm70_hi6_decode_impl<4, true, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_sm70_hi6_lut64_decode_m8(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint8_t *__restrict__ hi_scales_packed,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 511u) == 0u) d_sm70_hi6_decode_impl<8, true, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
    else d_sm70_hi6_decode_impl<8, true, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_sm70_hi6_unif_decode_m1(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint16_t *__restrict__ hi_scales_f16,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 511u) == 0u) d_sm70_hi6_decode_impl<1, false, false>(act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
    else d_sm70_hi6_decode_impl<1, false, true>(act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_sm70_hi6_unif_decode_m4(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint16_t *__restrict__ hi_scales_f16,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 511u) == 0u) d_sm70_hi6_decode_impl<4, false, false>(act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
    else d_sm70_hi6_decode_impl<4, false, true>(act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_sm70_hi6_unif_decode_m8(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint16_t *__restrict__ hi_scales_f16,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    if ((K & 511u) == 0u) d_sm70_hi6_decode_impl<8, false, false>(act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
    else d_sm70_hi6_decode_impl<8, false, true>(act_i8, act_scales_blk128, hi6_codes, (const uint8_t *)hi_scales_f16, out_C, M, N, K);
}

__global__ void __launch_bounds__(128, 4) tf_sioq_sm70_hi6_lut64_prefill_64(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint8_t *__restrict__ scales_packed,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, T = 128, SB = (BM + BN) * 64;
    __shared__ __align__(16) uint8_t  sm_buf[2 * SB];
    __shared__ __align__(16) uint16_t sm_lut_h[64];
    __shared__ __align__(16) float    sm_as[2][BM];
    __shared__ __align__(16) float    sm_ws[2][BN];
    const int tid = (int)threadIdx.x;
    const int row0 = (int)blockIdx.y * BM;
    const int col0 = (int)blockIdx.x * BN;
    const uint32_t nb = K >> 7u;
    const uint16_t *sf = (const uint16_t *)(scales_packed + 64u);
    if (tid < 64) sm_lut_h[tid] = __half_as_ushort(__float2half_rn((float)((const int8_t *)scales_packed)[tid]));
    for (int i = tid; i < BM; i += T) sm_as[0][i] = (row0 + i < (int)M) ? __ldg(act_scales_blk128 + (size_t)(row0 + i) * nb) : 0.0f;
    for (int i = tid; i < BN; i += T) sm_ws[0][i] = (col0 + i < (int)N) ? d_sm70_f16_to_f32(__ldg(sf + (size_t)(col0 + i) * nb)) : 0.0f;
    __syncthreads();
    d_sm70_hmma_prefill_body<2, 2, true, false>(act_i8, act_scales_blk128, hi6_codes, sf, sm_buf, sm_lut_h, sm_as, sm_ws, out_C, M, N, K);
}

__global__ void __launch_bounds__(256, 2) tf_sioq_sm70_hi6_lut64_prefill_128(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint8_t *__restrict__ scales_packed,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, T = 256, SB = (BM + BN) * 64;
    __shared__ __align__(16) uint8_t  sm_buf[2 * SB];
    __shared__ __align__(16) uint16_t sm_lut_h[64];
    __shared__ __align__(16) float    sm_as[2][BM];
    __shared__ __align__(16) float    sm_ws[2][BN];
    const int tid = (int)threadIdx.x;
    const int row0 = (int)blockIdx.y * BM;
    const int col0 = (int)blockIdx.x * BN;
    const uint32_t nb = K >> 7u;
    const uint16_t *sf = (const uint16_t *)(scales_packed + 64u);
    if (tid < 64) sm_lut_h[tid] = __half_as_ushort(__float2half_rn((float)((const int8_t *)scales_packed)[tid]));
    for (int i = tid; i < BM; i += T) sm_as[0][i] = (row0 + i < (int)M) ? __ldg(act_scales_blk128 + (size_t)(row0 + i) * nb) : 0.0f;
    for (int i = tid; i < BN; i += T) sm_ws[0][i] = (col0 + i < (int)N) ? d_sm70_f16_to_f32(__ldg(sf + (size_t)(col0 + i) * nb)) : 0.0f;
    __syncthreads();
    d_sm70_hmma_prefill_body<4, 2, true, false>(act_i8, act_scales_blk128, hi6_codes, sf, sm_buf, sm_lut_h, sm_as, sm_ws, out_C, M, N, K);
}

__global__ void __launch_bounds__(128, 4) tf_sioq_sm70_hi6_unif_prefill_64(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint16_t *__restrict__ scales_f16,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, T = 128, SB = (BM + BN) * 64;
    __shared__ __align__(16) uint8_t  sm_buf[2 * SB];
    __shared__ __align__(16) uint16_t sm_lut_h[64];
    __shared__ __align__(16) float    sm_as[2][BM];
    __shared__ __align__(16) float    sm_ws[2][BN];
    const int tid = (int)threadIdx.x;
    const int row0 = (int)blockIdx.y * BM;
    const int col0 = (int)blockIdx.x * BN;
    const uint32_t nb = K >> 7u;
    for (int i = tid; i < BM; i += T) sm_as[0][i] = (row0 + i < (int)M) ? __ldg(act_scales_blk128 + (size_t)(row0 + i) * nb) : 0.0f;
    for (int i = tid; i < BN; i += T) sm_ws[0][i] = (col0 + i < (int)N) ? d_sm70_f16_to_f32(__ldg(scales_f16 + (size_t)(col0 + i) * nb)) : 0.0f;
    __syncthreads();
    d_sm70_hmma_prefill_body<2, 2, false, false>(act_i8, act_scales_blk128, hi6_codes, scales_f16, sm_buf, sm_lut_h, sm_as, sm_ws, out_C, M, N, K);
}

__global__ void __launch_bounds__(256, 2) tf_sioq_sm70_hi6_unif_prefill_128(
    const int8_t *__restrict__ act_i8, const float *__restrict__ act_scales_blk128,
    const uint8_t *__restrict__ hi6_codes, const uint16_t *__restrict__ scales_f16,
    float *__restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 128, BN = 64, T = 256, SB = (BM + BN) * 64;
    __shared__ __align__(16) uint8_t  sm_buf[2 * SB];
    __shared__ __align__(16) uint16_t sm_lut_h[64];
    __shared__ __align__(16) float    sm_as[2][BM];
    __shared__ __align__(16) float    sm_ws[2][BN];
    const int tid = (int)threadIdx.x;
    const int row0 = (int)blockIdx.y * BM;
    const int col0 = (int)blockIdx.x * BN;
    const uint32_t nb = K >> 7u;
    for (int i = tid; i < BM; i += T) sm_as[0][i] = (row0 + i < (int)M) ? __ldg(act_scales_blk128 + (size_t)(row0 + i) * nb) : 0.0f;
    for (int i = tid; i < BN; i += T) sm_ws[0][i] = (col0 + i < (int)N) ? d_sm70_f16_to_f32(__ldg(scales_f16 + (size_t)(col0 + i) * nb)) : 0.0f;
    __syncthreads();
    d_sm70_hmma_prefill_body<4, 2, false, false>(act_i8, act_scales_blk128, hi6_codes, scales_f16, sm_buf, sm_lut_h, sm_as, sm_ws, out_C, M, N, K);
}

} // extern "C"

#define TF_SM70_DEC_ENTRY(NAME, MAX_M, USE_LUT, HAS_TAIL)                         \
    extern "C" __global__ void __launch_bounds__(128) NAME(                       \
        const int8_t *__restrict__ act_i8,                                        \
        const float *__restrict__ act_scales_blk128,                              \
        const uint8_t *__restrict__ hi6_codes,                                    \
        const uint8_t *__restrict__ scales_packed,                                \
        float *__restrict__ out_C,                                                \
        uint32_t M, uint32_t N, uint32_t K) {                                     \
        d_sm70_hi6_decode_impl<MAX_M, USE_LUT, HAS_TAIL>(                         \
            act_i8, act_scales_blk128, hi6_codes, scales_packed, out_C, M, N, K); \
    }

TF_SM70_DEC_ENTRY(tf_sioq_sm70_hi6_lut64_decode_m1_tail, 1, true, true)
TF_SM70_DEC_ENTRY(tf_sioq_sm70_hi6_lut64_decode_m4_tail, 4, true, true)
TF_SM70_DEC_ENTRY(tf_sioq_sm70_hi6_lut64_decode_m8_tail, 8, true, true)
TF_SM70_DEC_ENTRY(tf_sioq_sm70_hi6_unif_decode_m1_tail, 1, false, true)
TF_SM70_DEC_ENTRY(tf_sioq_sm70_hi6_unif_decode_m4_tail, 4, false, true)
TF_SM70_DEC_ENTRY(tf_sioq_sm70_hi6_unif_decode_m8_tail, 8, false, true)
#undef TF_SM70_DEC_ENTRY

#define TF_SM70_PREFILL_ENTRY(NAME, WM, WN, USE_LUT, MIN_BLK)                        \
    extern "C" __global__ void __launch_bounds__(WM * WN * 32, MIN_BLK) NAME(        \
        const int8_t *__restrict__ act_i8,                                           \
        const float *__restrict__ act_scales_blk128,                                 \
        const uint8_t *__restrict__ hi6_codes,                                       \
        const uint8_t *__restrict__ scales_packed,                                   \
        float *__restrict__ out_C,                                                   \
        uint32_t M, uint32_t N, uint32_t K) {                                        \
        constexpr int BM = 32 * WM;                                                  \
        constexpr int BN = 32 * WN;                                                  \
        constexpr int T = WM * WN * 32;                                              \
        constexpr int SB = (BM + BN) * 64;                                           \
        __shared__ __align__(16) uint8_t sm_buf[2 * SB];                             \
        __shared__ __align__(16) uint16_t sm_lut_h[64];                              \
        __shared__ __align__(16) float sm_as[2][BM];                                 \
        __shared__ __align__(16) float sm_ws[2][BN];                                 \
        const int tid = (int)threadIdx.x;                                            \
        const int row0 = (int)blockIdx.y * BM;                                       \
        const int col0 = (int)blockIdx.x * BN;                                       \
        const uint32_t nb = K >> 7u;                                                 \
        const uint16_t *sf = (const uint16_t *)(USE_LUT ? (scales_packed + 64u) : scales_packed); \
        if constexpr (USE_LUT) {                                                     \
            if (tid < 64) {                                                          \
                const int8_t v = ((const int8_t *)scales_packed)[tid];               \
                sm_lut_h[tid] = __half_as_ushort(__float2half_rn((float)v));         \
            }                                                                        \
        }                                                                            \
        for (int i = tid; i < BM; i += T) {                                          \
            sm_as[0][i] = (row0 + i < (int)M)                                        \
                ? __ldg(act_scales_blk128 + (size_t)(row0 + i) * nb) : 0.0f;         \
        }                                                                            \
        for (int i = tid; i < BN; i += T) {                                          \
            sm_ws[0][i] = (col0 + i < (int)N)                                        \
                ? d_sm70_f16_to_f32(__ldg(sf + (size_t)(col0 + i) * nb)) : 0.0f;     \
        }                                                                            \
        __syncthreads();                                                             \
        d_sm70_hmma_prefill_body<WM, WN, USE_LUT, false>(                            \
            act_i8, act_scales_blk128, hi6_codes, sf,                                \
            sm_buf, sm_lut_h, sm_as, sm_ws, out_C, M, N, K);                         \
    }

TF_SM70_PREFILL_ENTRY(tf_sioq_sm70_hi6_lut64_prefill_64x64, 2, 2, true, 4)
TF_SM70_PREFILL_ENTRY(tf_sioq_sm70_hi6_lut64_prefill_128x64, 4, 2, true, 2)
TF_SM70_PREFILL_ENTRY(tf_sioq_sm70_hi6_unif_prefill_64x64, 2, 2, false, 4)
TF_SM70_PREFILL_ENTRY(tf_sioq_sm70_hi6_unif_prefill_128x64, 4, 2, false, 2)
#undef TF_SM70_PREFILL_ENTRY
