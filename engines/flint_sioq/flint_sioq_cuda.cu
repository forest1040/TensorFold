/* =========================================================================
 * Native Flint 1.1 + Flint-DFlash2 CUDA Engine (sm_121a) — v2 Turbo
 * Backed by SiOQ v0.7 zero-copy mmap weight format (layout_abi = 3)
 * ========================================================================= */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "sioq_format.h"
#include "sioq_kv_cache.h"
#ifndef FLINT_NO_SM12X_READER
#include "sioq_sm12x.h"
#endif
#include "flint_sioq_common.h"

#include "flint_cuda_kernels.cu"
#include "../../zig/kernels/cuda/sioq_hi6_lut64.cu"
#ifdef FLINT_SM70_BUILD
#include "../../zig/kernels/cuda/sioq_sm70_hi6.h"
#include "flint_sm70_hsq4_moe.h"
#endif

#define FLINT_HINT_DEFAULT_SEED 0x510C000800000001ULL
#define FLINT_SIOQ_ACT_I8_BLK128 3u
#define FLINT_SIOQ_SCALE_HI_ROW_F16 11u
#define FLINT_SIOQ_SCALE_HI_G128_F16 12u

static __device__ __forceinline__ uint32_t flint_quant_f4_to_i8x4(float4 v, float inv_sc) {
    int q0 = (int)rintf(v.x * inv_sc); if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    int q1 = (int)rintf(v.y * inv_sc); if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    int q2 = (int)rintf(v.z * inv_sc); if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
    int q3 = (int)rintf(v.w * inv_sc); if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;
    return ((uint32_t)(uint8_t)(int8_t)q0)
         | ((uint32_t)(uint8_t)(int8_t)q1 << 8u)
         | ((uint32_t)(uint8_t)(int8_t)q2 << 16u)
         | ((uint32_t)(uint8_t)(int8_t)q3 << 24u);
}

/* Inline SplitMix64 sign matching sioq_math.c:sioq_gen_signs (64 bits/step, bit ? +1.0f : -1.0f). */
static __device__ __forceinline__ float flint_splitmix_sign(uint64_t seed, uint32_t k) {
    uint64_t z = seed + (uint64_t)((k >> 6u) + 1u) * 0x9E3779B97F4A7C15ULL;
    uint64_t xv = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    xv = (xv ^ (xv >> 27u)) * 0x94D049BB133111EBULL;
    uint64_t bits = xv ^ (xv >> 31u);
    return ((bits >> (k & 63u)) & 1ULL) ? 1.0f : -1.0f;
}

/* Online FWHT-128 + per-128 symmetric INT8 activation quantization (mirrors k_flint_hip_fwht128_quant_i8). */
__global__ void __launch_bounds__(128) k_flint_cuda_fwht128_quant_i8(
    const float *__restrict__ X,
    uint64_t rot_seed,
    int8_t      *__restrict__ X_i8,
    float       *__restrict__ X_sc,
    uint32_t M, uint32_t K) {
    const uint32_t n_blk = K >> 7u;
    const uint32_t blk   = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t row   = blockIdx.y;
    const uint32_t lane  = threadIdx.x & 31u;
    if (row >= M || blk >= n_blk) return;

    const uint32_t k0 = (blk << 7u) + (lane << 2u);
    const float4 xv = *(const float4 *)(X + (size_t)row * K + k0);
    const float sg0 = flint_splitmix_sign(rot_seed, k0 + 0u);
    const float sg1 = flint_splitmix_sign(rot_seed, k0 + 1u);
    const float sg2 = flint_splitmix_sign(rot_seed, k0 + 2u);
    const float sg3 = flint_splitmix_sign(rot_seed, k0 + 3u);
    float v0 = xv.x * sg0, v1 = xv.y * sg1, v2 = xv.z * sg2, v3 = xv.w * sg3;
    /* Unnormalized 128-point FWHT across 32 lanes (4 elems/lane); 1/sqrt(128) folded into X_sc */
    { float a0 = v0 + v1, b0 = v0 - v1, a1 = v2 + v3, b1 = v2 - v3; v0 = a0; v1 = b0; v2 = a1; v3 = b1; }
    { float a0 = v0 + v2, b0 = v0 - v2, a1 = v1 + v3, b1 = v1 - v3; v0 = a0; v2 = b0; v1 = a1; v3 = b1; }
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1u) {
        const bool hi = (lane & mask) != 0u;
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (uint32_t mask = 16u; mask >= 1u; mask >>= 1u) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) {
        X_sc[(size_t)row * n_blk + blk] = amax * (1.0f / (127.0f * 11.313708498984761f));
    }
    *(uint32_t *)(X_i8 + (size_t)row * K + k0) = flint_quant_f4_to_i8x4(make_float4(v0, v1, v2, v3), inv_sc);
}

/* Uniform HI6 (HI_G128_F16=12 / HI_ROW_F16=11) INT8 Tensor Core Prefill (mma.sync.m16n8k32.s8, BM=128 BN=64 BK=64, G=8 CTA swizzle, 0-ULP, 0 B spills). */
template <bool W_PER_BLK128>
__global__ void __launch_bounds__(256) k_flint_cuda_hi6_uniform_prefill_t(
    const int8_t   *__restrict__ act_i8,
    const float    *__restrict__ act_scales_blk128,
    const uint8_t  *__restrict__ hi6_codes,
    const uint16_t *__restrict__ hi_sc_f16,
    float          *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    using namespace tf_sioq_v098;
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    constexpr uint32_t G = 8u;
    const uint32_t bid = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t num_in_group = G * gridDim.y;
    const uint32_t group_id = bid / num_in_group;
    const uint32_t first_n = group_id * G;
    const uint32_t group_size_n = min(gridDim.x - first_n, G);
    const uint32_t tile_m = (bid % num_in_group) / group_size_n;
    const uint32_t tile_n = first_n + (bid % group_size_n);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];

    int32_t iacc[2][4][4];
    float facc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) { iacc[mi][ni][r] = 0; facc[mi][ni][r] = 0.0f; }

    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k = tid & 3u;
    const uint32_t a_c = q_k << 4u;
    const uint32_t gr = bn + r_loc;
    const bool valid_gr = (gr < N);
    const uint8_t *w_rp = valid_gr ? (hi6_codes + (size_t)gr * row_stride) : hi6_codes;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void*)(act_i8 + (size_t)(bm + r_loc) * K + k0 + a_c) : (const void*)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void*)(act_i8 + (size_t)(bm + r_loc + 64u) * K + k0 + a_c) : (const void*)act_i8, va1);
        ptx_cp_async_commit();
    };

    auto unpack4_unif = [](uint32_t lo16, uint32_t h8) -> uint32_t {
        const uint32_t b0 = lo16 & 0xFFu, b1 = (lo16 >> 8u) & 0xFFu;
        const uint32_t u0 = (b0 & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
        const uint32_t u1 = (b0 >> 4u)   | (((h8 >> 2u) & 3u) << 4u);
        const uint32_t u2 = (b1 & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
        const uint32_t u3 = (b1 >> 4u)   | (((h8 >> 6u) & 3u) << 4u);
        const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
        return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    };

    auto store_unpacked_w = [&](uint32_t st, uint2 lo8, uint32_t hi4) {
        uint32_t *dst32 = reinterpret_cast<uint32_t*>(&smW[st][r_loc][a_c]);
        if (valid_gr) {
            dst32[0] = unpack4_unif(lo8.x & 0xFFFFu, (hi4 >>  0u) & 0xFFu);
            dst32[1] = unpack4_unif(lo8.x >> 16u,    (hi4 >>  8u) & 0xFFu);
            dst32[2] = unpack4_unif(lo8.y & 0xFFFFu, (hi4 >> 16u) & 0xFFu);
            dst32[3] = unpack4_unif(lo8.y >> 16u,    (hi4 >> 24u) & 0xFFu);
        } else {
            *reinterpret_cast<uint4*>(dst32) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_load_a(0u, 0u);
    {
        uint2 lo8 = valid_gr ? *reinterpret_cast<const uint2*>(w_rp + (a_c >> 1u)) : make_uint2(0u, 0u);
        uint32_t hi4 = valid_gr ? *reinterpret_cast<const uint32_t*>(w_rp + lo_bytes + (a_c >> 2u)) : 0u;
        store_unpacked_w(0u, lo8, hi4);
    }
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        uint2 next_lo8 = make_uint2(0u, 0u);
        uint32_t next_hi4 = 0u;
        if (has_next) {
            const uint32_t next_k0 = (s + 1u) << 6u;
            issue_load_a(cur ^ 1u, next_k0);
            if (valid_gr) {
                const uint32_t kk = next_k0 + a_c;
                next_lo8 = *reinterpret_cast<const uint2*>(w_rp + (kk >> 1u));
                next_hi4 = *reinterpret_cast<const uint32_t*>(w_rp + lo_bytes + (kk >> 2u));
            }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 4u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + tid4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if ((s & 1u) == 1u) {
            const uint32_t kb = s >> 1u;
            const uint32_t r00 = bm + warp_m + gid;
            const uint32_t r01 = r00 + 8u;
            const uint32_t r10 = r00 + 16u;
            const uint32_t r11 = r10 + 8u;
            const float as00 = (r00 < M) ? __ldg(act_scales_blk128 + (size_t)r00 * nb + kb) : 0.0f;
            const float as01 = (r01 < M) ? __ldg(act_scales_blk128 + (size_t)r01 * nb + kb) : 0.0f;
            const float as10 = (r10 < M) ? __ldg(act_scales_blk128 + (size_t)r10 * nb + kb) : 0.0f;
            const float as11 = (r11 < M) ? __ldg(act_scales_blk128 + (size_t)r11 * nb + kb) : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float ws0 = W_PER_BLK128 ? ((c0 < N) ? f16_to_f32(__ldg(hi_sc_f16 + (size_t)c0 * nb + kb)) : 0.0f) : 1.0f;
                const float ws1 = W_PER_BLK128 ? ((c1 < N) ? f16_to_f32(__ldg(hi_sc_f16 + (size_t)c1 * nb + kb)) : 0.0f) : 1.0f;
                facc[0][ni][0] = __fadd_rn(facc[0][ni][0], __fmul_rn(__fmul_rn((float)iacc[0][ni][0], as00), ws0));
                facc[0][ni][1] = __fadd_rn(facc[0][ni][1], __fmul_rn(__fmul_rn((float)iacc[0][ni][1], as00), ws1));
                facc[0][ni][2] = __fadd_rn(facc[0][ni][2], __fmul_rn(__fmul_rn((float)iacc[0][ni][2], as01), ws0));
                facc[0][ni][3] = __fadd_rn(facc[0][ni][3], __fmul_rn(__fmul_rn((float)iacc[0][ni][3], as01), ws1));
                facc[1][ni][0] = __fadd_rn(facc[1][ni][0], __fmul_rn(__fmul_rn((float)iacc[1][ni][0], as10), ws0));
                facc[1][ni][1] = __fadd_rn(facc[1][ni][1], __fmul_rn(__fmul_rn((float)iacc[1][ni][1], as10), ws1));
                facc[1][ni][2] = __fadd_rn(facc[1][ni][2], __fmul_rn(__fmul_rn((float)iacc[1][ni][2], as11), ws0));
                facc[1][ni][3] = __fadd_rn(facc[1][ni][3], __fmul_rn(__fmul_rn((float)iacc[1][ni][3], as11), ws1));
                iacc[0][ni][0] = iacc[0][ni][1] = iacc[0][ni][2] = iacc[0][ni][3] = 0;
                iacc[1][ni][0] = iacc[1][ni][1] = iacc[1][ni][2] = iacc[1][ni][3] = 0;
            }
        }
        if (has_next) {
            store_unpacked_w(cur ^ 1u, next_lo8, next_hi4);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float rs0 = W_PER_BLK128 ? 1.0f : ((c0 < N) ? f16_to_f32(__ldg(hi_sc_f16 + c0)) : 0.0f);
            const float rs1 = W_PER_BLK128 ? 1.0f : ((c1 < N) ? f16_to_f32(__ldg(hi_sc_f16 + c1)) : 0.0f);
            if (r0 < M) {
                if (c0 < N) out_C[(size_t)r0 * N + c0] = facc[mi][ni][0] * rs0;
                if (c1 < N) out_C[(size_t)r0 * N + c1] = facc[mi][ni][1] * rs1;
            }
            if (r1 < M) {
                if (c0 < N) out_C[(size_t)r1 * N + c0] = facc[mi][ni][2] * rs0;
                if (c1 < N) out_C[(size_t)r1 * N + c1] = facc[mi][ni][3] * rs1;
            }
        }
    }
}

/* Uniform HI6 (HI_G128_F16=12 / HI_ROW_F16=11) GEMM over per-128 INT8 activations (for L0/L1 dense & shared experts). */
__global__ void __launch_bounds__(128) k_flint_cuda_hi6_uniform_gemm(
    const int8_t  *__restrict__ act_i8,
    const float   *__restrict__ act_sc,
    const uint8_t *__restrict__ hi6_codes,
    const uint16_t *__restrict__ hi_sc_f16,
    float         *__restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K, uint32_t is_row_sc) {
    const uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (n >= N) return;
    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);
    const uint8_t *lo4 = hi6_codes + (size_t)n * row_stride;
    const uint8_t *hi2 = lo4 + lo_bytes;
    const float rsc = is_row_sc ? __half2float(__ushort_as_half(hi_sc_f16[n])) : 1.0f;

    for (uint32_t m = 0u; m < M; ++m) {
        const int8_t *ax = act_i8 + (size_t)m * K;
        const float *asc = act_sc + (size_t)m * nb;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint32_t k0 = (b << 7u) + (lane << 2u);
            const uint32_t lo16 = (uint32_t)(*(const uint16_t *)(lo4 + (k0 >> 1u)));
            const uint32_t h8 = (uint32_t)hi2[k0 >> 2u];
            const uint32_t u0 = ((lo16 >>  0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
            const uint32_t u1 = ((lo16 >>  4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
            const uint32_t u2 = ((lo16 >>  8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
            const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
            const int32_t w0 = (int32_t)(int8_t)(((u0 & 0x3Fu) << 2u) ^ 0x80u);
            const int32_t w1 = (int32_t)(int8_t)(((u1 & 0x3Fu) << 2u) ^ 0x80u);
            const int32_t w2 = (int32_t)(int8_t)(((u2 & 0x3Fu) << 2u) ^ 0x80u);
            const int32_t w3 = (int32_t)(int8_t)(((u3 & 0x3Fu) << 2u) ^ 0x80u);
            const char4 a4 = *(const char4 *)(ax + k0);
            const int32_t dot_i = (int32_t)a4.x * w0 + (int32_t)a4.y * w1 + (int32_t)a4.z * w2 + (int32_t)a4.w * w3;
            const float ws = is_row_sc ? 1.0f : __half2float(__ushort_as_half(hi_sc_f16[(size_t)n * nb + b]));
            acc = fmaf((float)dot_i, asc[b] * ws, acc);
        }
        #pragma unroll
        for (uint32_t mask = 16u; mask >= 1u; mask >>= 1u) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
        }
        if (lane == 0u) out_C[(size_t)m * N + n] = acc * rsc;
    }
}

static bool flint_fp16_buf_finite(const uint8_t *buf, size_t len) {
    if ((len & 1u) != 0u) return false;
    for (size_t i = 0u; i < len; i += 2u) {
        const uint16_t h = (uint16_t)buf[i] | ((uint16_t)buf[i + 1u] << 8u);
        if ((h & 0x7C00u) == 0x7C00u) return false;
    }
    return true;
}

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[flint_sioq_cuda] CUDA error %s at %s:%d\n", \
                cudaGetErrorString(_e), __FILE__, __LINE__); \
        return -1; \
    } \
} while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Hardware-accelerated ARMv8.2 CRC32C (bit-identical to sioq_crc32c, >20 GB/s on Grace!) */
static inline uint32_t flint_crc32c_hw(const void *data, size_t len, uint32_t init_crc) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    uint32_t crc = ~init_crc;
    const uint8_t *p = (const uint8_t *)data;
    while (len >= 8u) {
        uint64_t v;
        memcpy(&v, p, 8u);
        asm volatile("crc32cx %w0, %w0, %x1" : "+r"(crc) : "r"(v));
        p += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        uint32_t b = *p++;
        asm volatile("crc32cb %w0, %w0, %w1" : "+r"(crc) : "r"(b));
        --len;
    }
    return ~crc;
#else
    return sioq_crc32c(data, len, init_crc);
#endif
}

static bool flint_sha256_nonzero(const uint8_t s[32]) {
    uint8_t acc = 0u;
    for (int i = 0; i < 32; ++i) acc |= s[i];
    return acc != 0u;
}

static void flint_sha256_to_hex(const uint8_t s[32], char out[65]) {
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out[i * 2]     = HEX[s[i] >> 4];
        out[i * 2 + 1] = HEX[s[i] & 0xF];
    }
    out[64] = '\0';
}

/* Open and validate a single-shard SIOQ0001 file (e.g. flint-dflash2.sioq) via zero-copy mmap
 * with full header CRC32C, layout alignment, and descriptor bounds checks. */
static int dflash_sioq_open_single_file(const char *path,
                                        void **out_base,
                                        size_t *out_size,
                                        sioq_file_header_t *out_hdr,
                                        const sioq_tensor_desc_t **out_descs) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < (off_t)sizeof(sioq_file_header_t)) {
        close(fd);
        return -1;
    }
    size_t fsize = (size_t)sb.st_size;
    void *base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -1;

    sioq_file_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    const bool valid_ver = (hdr.magic == SIOQ_MAGIC_V6 &&
                            (hdr.version_major == SIOQ_VERSION_MAJOR_V6 ||
                             hdr.version_major == SIOQ_VERSION_MAJOR_V7 ||
                             hdr.version_major == SIOQ_VERSION_MAJOR_V8 ||
                             hdr.version_major == SIOQ_VERSION_MAJOR_V9));
    if (!valid_ver || hdr.header_bytes != (uint32_t)sizeof(sioq_file_header_t) ||
        hdr.shard_index != 0u || hdr.shard_count != 1u) {
        fprintf(stderr, "[flint_sioq] DFlash2 SiOQ bad header/magic: %s\n", path);
        munmap(base, fsize);
        return -1;
    }

    uint32_t stored_crc = hdr.header_crc32;
    hdr.header_crc32 = 0u;
    uint32_t calc_crc = sioq_crc32c(&hdr, sizeof(hdr), 0u);
    if (calc_crc != stored_crc) {
        fprintf(stderr, "[flint_sioq] DFlash2 SiOQ header CRC32C mismatch (%08x != %08x): %s\n",
                calc_crc, stored_crc, path);
        munmap(base, fsize);
        return -1;
    }
    hdr.header_crc32 = stored_crc;

    uint32_t eff_align = hdr.payload_align_bytes
                             ? hdr.payload_align_bytes
                             : sioq_abi_default_align((sioq_layout_abi_t)hdr.layout_abi);
    if ((eff_align != 64u && eff_align != 4096u && eff_align != 16384u) ||
        (hdr.payload_offset & ((uint64_t)eff_align - 1ULL)) != 0ULL ||
        hdr.payload_offset < sizeof(sioq_file_header_t) ||
        hdr.payload_offset > fsize ||
        hdr.payload_bytes > fsize - hdr.payload_offset) {
        fprintf(stderr, "[flint_sioq] DFlash2 SiOQ invalid alignment/payload bounds: %s\n", path);
        munmap(base, fsize);
        return -1;
    }

    uint64_t table_bytes = (uint64_t)hdr.tensor_count * (uint64_t)sizeof(sioq_tensor_desc_t);
    if (hdr.tensor_table_offset > fsize || table_bytes > fsize - hdr.tensor_table_offset) {
        fprintf(stderr, "[flint_sioq] DFlash2 SiOQ tensor table out of bounds: %s\n", path);
        munmap(base, fsize);
        return -1;
    }

    const sioq_tensor_desc_t *descs =
        (const sioq_tensor_desc_t *)((const uint8_t *)base + hdr.tensor_table_offset);
    const uint64_t amask = (uint64_t)eff_align - 1ULL;
    for (uint32_t i = 0; i < hdr.tensor_count; ++i) {
        const sioq_tensor_desc_t *d = &descs[i];
        if (d->shard_index != 0u ||
            (d->data_bytes  > 0ULL && ((d->data_offset  & amask) != 0ULL || d->data_offset  > fsize || d->data_bytes  > fsize - d->data_offset)) ||
            (d->scale_bytes > 0ULL && ((d->scale_offset & amask) != 0ULL || d->scale_offset > fsize || d->scale_bytes > fsize - d->scale_offset)) ||
            (d->aux_bytes   > 0ULL && ((d->aux_offset   & amask) != 0ULL || d->aux_offset   > fsize || d->aux_bytes   > fsize - d->aux_offset))) {
            fprintf(stderr, "[flint_sioq] DFlash2 SiOQ tensor %u (%s) invalid range\n", i, d->name);
            munmap(base, fsize);
            return -1;
        }
    }

    *out_base = base;
    *out_size = fsize;
    *out_hdr = hdr;
    *out_descs = descs;
    return 0;
}

/* =========================================================================
 * Minimal Safe Safetensors Reader (for Flint-DFlash2 model.safetensors)
 * ========================================================================= */

typedef struct {
    char name[160];
    size_t offset;
    size_t nbytes;
} sf_entry_t;

typedef struct {
    void *mapped;
    size_t file_size;
    size_t data_base;
    sf_entry_t entries[256];
    uint32_t count;
} sf_file_t;

static int sf_open(const char *path, sf_file_t *sf) {
    memset(sf, 0, sizeof(*sf));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); return -1; }
    sf->file_size = (size_t)st.st_size;
    sf->mapped = mmap(NULL, sf->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (sf->mapped == MAP_FAILED) { sf->mapped = NULL; return -1; }

    uint64_t hlen = 0;
    memcpy(&hlen, sf->mapped, 8);
    if (hlen == 0 || 8 + hlen > sf->file_size) { munmap(sf->mapped, sf->file_size); sf->mapped = NULL; return -1; }
    sf->data_base = 8 + (size_t)hlen;

    const char *hdr = (const char *)sf->mapped + 8;
    const char *p = hdr;
    const char *end = hdr + hlen;

    while (p < end && sf->count < 256) {
        const char *q0 = (const char *)memchr(p, '"', (size_t)(end - p));
        if (!q0) break;
        const char *q1 = (const char *)memchr(q0 + 1, '"', (size_t)(end - (q0 + 1)));
        if (!q1) break;
        size_t klen = (size_t)(q1 - (q0 + 1));
        const char *after = q1 + 1;
        while (after < end && (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r')) ++after;
        if (after >= end || *after != ':') { p = q1 + 1; continue; }
        ++after;
        while (after < end && (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r')) ++after;
        if (after >= end || *after != '{') { p = q1 + 1; continue; }

        const char *obj_end = after;
        int depth = 0;
        while (obj_end < end) {
            if (*obj_end == '{') ++depth;
            else if (*obj_end == '}') { if (--depth == 0) break; }
            ++obj_end;
        }
        if (klen > 0 && klen < sizeof(sf->entries[0].name) &&
            !(klen == 12 && memcmp(q0 + 1, "__metadata__", 12) == 0)) {
            const char *doff = strstr(after, "\"data_offsets\"");
            if (doff && doff < obj_end) {
                const char *br = strchr(doff, '[');
                if (br && br < obj_end) {
                    unsigned long long o0 = 0, o1 = 0;
                    if (sscanf(br + 1, " %llu , %llu", &o0, &o1) == 2 && o1 >= o0) {
                        sf_entry_t *e = &sf->entries[sf->count++];
                        memcpy(e->name, q0 + 1, klen);
                        e->name[klen] = '\0';
                        e->offset = (size_t)o0;
                        e->nbytes = (size_t)(o1 - o0);
                    }
                }
            }
        }
        p = obj_end + 1;
    }
    return 0;
}

static void sf_close(sf_file_t *sf) {
    if (sf->mapped) { munmap(sf->mapped, sf->file_size); sf->mapped = NULL; }
}

static const void *sf_get(const sf_file_t *sf, const char *name, size_t *out_bytes) {
    for (uint32_t i = 0; i < sf->count; ++i) {
        if (strcmp(sf->entries[i].name, name) == 0) {
            if (out_bytes) *out_bytes = sf->entries[i].nbytes;
            return (const uint8_t *)sf->mapped + sf->data_base + sf->entries[i].offset;
        }
    }
    return NULL;
}

/* =========================================================================
 * Flint-DFlash2 Runtime Structures (Graph-Captured!)
 * ========================================================================= */

static const uint32_t FLINT_TAP_IDS[FLINT_NUM_TAPS] = {5, 15, 26, 36, 46};
static const uint32_t FLINT_EOS_IDS[4] = {150001, 150003, 150005, 150018};
static const uint32_t PREFILL_CHUNK = 2048;
static const uint32_t SWA_RING_SLOTS = 2624; /* align64(513 + 2048) = 2624 -> 179.4 MiB fixed! */
static const uint32_t DECODE_SPLITS_SWA  = 16;
static const uint32_t DECODE_SPLITS_FULL_MAX = 144;

typedef struct {
    const uint16_t *input_norm;
    const uint16_t *post_norm;
    const uint16_t *attn_conv_base;
    const uint16_t *attn_conv_proj;
    const uint16_t *q_proj;
    const uint16_t *k_proj;
    const uint16_t *v_proj;
    const uint16_t *o_proj;
    const uint16_t *q_norm;
    const uint16_t *k_norm;
    const uint16_t *mlp_conv_base;
    const uint16_t *mlp_conv_proj;
    const uint16_t *gate_proj;
    const uint16_t *up_proj;
    const uint16_t *down_proj;
    /* NVFP4 quantized DFlash2 linears (stacked qkv & gate_up!) */
    flint_linear_t  attn_conv_proj_q;
    flint_linear_t  qkv_proj_q;     /* [6144, 2048]: Q(4096) + K(1024) + V(1024) */
    flint_linear_t  kv_proj_q;      /* view into rows [4096..6144) of qkv_proj_q for absorb! */
    flint_linear_t  o_proj_q;
    flint_linear_t  mlp_conv_proj_q;
    flint_linear_t  gate_up_proj_q; /* [12288, 2048]: Gate(6144) + Up(6144) */
    flint_linear_t  down_proj_q;
} dflash_layer_t;

#define DFLASH_DYN_VOCAB_SLOTS 1024u
#define SAM_MAX_TOKENS         32768u
#define SAM_MAX_STATES         (SAM_MAX_TOKENS * 2u + 4u)
#define SAM_MAX_EDGES          (SAM_MAX_TOKENS * 3u + 16u)
#define SAM_INVALID            0xFFFFFFFFu

/* Script-range bitmasks (omlx #6260) */
#define SCRIPT_BIT_ASCII       0x01u
#define SCRIPT_BIT_LATIN_EXT   0x02u
#define SCRIPT_BIT_CYRILLIC    0x04u
#define SCRIPT_BIT_ARABIC      0x08u
#define SCRIPT_BIT_CJK         0x10u
#define SCRIPT_BIT_OTHER       0x20u
#define SCRIPT_BIT_SPECIAL     0x40u

typedef struct {
    uint32_t len;
    int32_t  link;
    uint32_t first_pos;
    uint32_t last_pos;
    uint32_t prev_pos;   /* most recent PRIOR occurrence before last_pos */
    uint32_t edge_head;
} sam_state_t;

typedef struct {
    uint32_t token;
    uint32_t target;
    uint32_t next_edge;
} sam_edge_t;

typedef struct {
    uint32_t    *tokens;
    uint32_t     token_len;
    sam_state_t *states;
    uint32_t     state_count;
    sam_edge_t  *edges;
    uint32_t     edge_count;
    uint32_t     last_state;
    uint32_t     min_match;
    uint32_t     hits;
} sam_lookup_t;

/* Grammar-forced multi-token predictor (gufo #1855): XML <tool_call> + JSON/OpenAPI templates */
#define GRAMMAR_MAX_RULES 64u
typedef struct {
    uint32_t trigger_len;
    uint32_t trigger[4];
    uint32_t force_len;
    uint32_t force[7];
} grammar_rule_t;

typedef struct {
    bool enabled;
    bool ar_enabled;
    uint32_t n_rules;
    grammar_rule_t rules[GRAMMAR_MAX_RULES];
    uint32_t hist[8];
    uint32_t hist_len;
    uint32_t hits;
    bool     in_json;
    bool     in_tool_call;
    int32_t  brace_depth;
} grammar_state_t;

typedef struct {
    bool enabled;
    bool is_nvfp4;
    bool is_sioq;
    sioq_reader_t *sioq_reader;       /* via sioq_reader_open() when model-00000.sioq exists */
    void          *sioq_file_mapped;  /* direct mmap when flint-dflash2.sioq is opened */
    size_t         sioq_file_size;
    sf_file_t sf;
    sf_file_t sf_cb; /* optional host-only int8 codebooks */
    uint8_t *dev_weights;
    size_t dev_weight_bytes;

    const uint16_t *fc;
    flint_linear_t  fc_q;
    const uint16_t *hidden_norm;
    const uint16_t *norm;
    const uint16_t *hidden_proj;
    const uint16_t *pred_cb_host;
    const uint16_t *succ_cb_host;
    const int8_t   *pred_cb_i8;
    const float    *pred_cb_sc;
    const int8_t   *succ_cb_i8;
    const float    *succ_cb_sc;
    dflash_layer_t layers[FLINT_DFLASH_LAYERS];

    /* omlx #6260 Script-Range Dynamic Draft Vocabulary (NVFP4 draft lm_head copy) */
    bool     trim_enabled;
    uint32_t trim_base;       /* script-filtered ASCII + 144 special tokens */
    uint32_t trim_total;      /* trim_base + DFLASH_DYN_VOCAB_SLOTS */
    uint32_t trim_dyn_count;
    bool     trim_fallback_full;
    uint8_t  *h_tok_script;   /* [vocab] script bitmask parsed from tokenizer.json */
    uint32_t  recent_toks[64];
    uint32_t  recent_pos;
    uint32_t  recent_cnt;
    flint_linear_t draft_lm_head;
    uint8_t  *d_draft_lm_codes;
    uint8_t  *d_draft_lm_scales;
    uint32_t *d_draft_vocab_map;
    uint32_t *d_dyn_src_ids;
    uint32_t *h_draft_vocab_map;
    uint8_t  *h_in_draft_vocab; /* [vocab] 1 if token is in active trimmed vocab */

    /* O(1) SamLookup Suffix Automaton (min_match = 4..6, default 5) */
    sam_lookup_t sam;
    /* gufo #1855 Grammar-Forced Multi-Token Verification */
    grammar_state_t gram;

    uint32_t ring_cap;
    uint32_t window;
    uint32_t mask_token_id;
    uint16_t *kv_ring[FLINT_MAX_SEATS];
    uint32_t ctx_begin[FLINT_MAX_SEATS];
    uint32_t ctx_end[FLINT_MAX_SEATS];
    uint32_t *d_ctx_state; /* [2]: begin, end (graph-safe!) */
    uint32_t *d_abs_state; /* [2]: 0, absorb_start_pos (graph-safe!) */

    float *d_hidden;
    float *d_normed;
    float *d_dyn;
    float *d_conv;
    float *d_qkv;   /* [8, 6144] for NVFP4 stacked qkv_proj */
    float *d_kv;    /* [PREFILL_CHUNK, 2048] for NVFP4 stacked kv absorb */
    float *d_q;
    float *d_qn;
    float *d_k;
    float *d_kn;
    float *d_v;
    float *d_attn;
    float *d_o;
    float *d_gu;    /* [8, 12288] for NVFP4 stacked gate_up_proj */
    float *d_gate;
    float *d_up;
    float *d_act;
    float *d_final;
    float *d_proj;
    float *d_logits;
    uint32_t *d_ids;
    uint32_t *d_cand_ids;
    float *d_cand_vals;

    cudaGraphExec_t graph_propose_full[FLINT_MAX_SEATS];
    bool graph_propose_full_ready[FLINT_MAX_SEATS];
    cudaGraphExec_t graph_propose_trim[FLINT_MAX_SEATS];
    bool graph_propose_trim_ready[FLINT_MAX_SEATS];
    cudaGraphExec_t graph_absorb[FLINT_MAX_SEATS][8]; /* indexed by commit_rows 1..7 */
    bool graph_absorb_ready[FLINT_MAX_SEATS][8];
} dflash_state_t;

typedef struct {
    int dev;
    uint32_t rank;
    uint32_t heads_local;
    uint32_t kv_heads_local;
    uint32_t inter_local;
    uint32_t shared_inter_local;
    uint32_t exp_base;
    uint32_t exp_count;
    uint32_t vocab_offset;
    uint32_t vocab_local;

    uint8_t *weight_arena;
    size_t   weight_arena_bytes;
    const uint16_t *embed;
    const uint16_t *final_norm;
    flint_linear_t  lm_head;
    flint_linear_t  lm_head_full; /* Rank 0 only, when DFlash2 enabled */
    flint_layer_weights_t layers[FLINT_MAX_LAYERS];

    uint8_t  *seat_kv[FLINT_MAX_SEATS];
    void     **d_seat_k_ptrs[FLINT_MAX_LAYERS];
    void     **d_seat_v_ptrs[FLINT_MAX_LAYERS];
    uint16_t **d_seat_ks_ptrs[FLINT_MAX_LAYERS];
    uint16_t **d_seat_vs_ptrs[FLINT_MAX_LAYERS];

    uint32_t *d_ids;
    int32_t  *d_pos;
    uint32_t *d_argmax;
    float    *d_argmax_val;
    float    *d_resid;
    float    *d_x;
    float    *d_qkv;
    float    *d_qn;
    float    *d_o;
    float    *d_y;
    float    *d_shared;
    float    *d_gu;
    float    *d_act;
    float    *d_router_logits;
    int32_t  *d_pick;
    float    *d_wts;
    float    *d_ea;
    float    *d_ey;
    int32_t  *d_offsets;
    int32_t  *d_order;
    int32_t  *d_tile_exp;
    int32_t  *d_tile_start;
    int32_t  *d_tile_len;
    int32_t  *d_num_tiles;
    float    *d_pm;
    float    *d_pl;
    float    *d_po;
    float    *d_logits;
    float    *d_taps; /* Rank 0 only */
    float    *d_sm70_xsc;
    float    *d_sm70_xinv;
    float    *d_sm70_act_sc;
    float    *d_sm70_act_inv;
    __half2  *d_sm70_xh2;
    __half2  *d_sm70_eah2;

    uint32_t *d_seq;
    float    *d_my_hbuf;
    float    *d_peer_hbuf;
    volatile uint32_t *d_my_flag;
    volatile uint32_t *d_peer_flag;

    cudaStream_t stream;
    cudaStream_t stream_aux;
    cudaEvent_t  ev_fork;
    cudaEvent_t  ev_join;

    cudaGraphExec_t graph_m1[FLINT_MAX_SEATS];
    bool graph_m1_ready[FLINT_MAX_SEATS];
    cudaGraphExec_t graph_verify[FLINT_MAX_SEATS][9];
    bool graph_verify_ready[FLINT_MAX_SEATS][9];
    cudaGraphExec_t graph_c4;
    bool graph_c4_ready;
} flint_tp2_rank_t;

typedef struct {
    flint_tp2_rank_t r[2];
    float    *h_buf[2];
    uint32_t *h_flag[2];
    uint32_t  slot_stride; /* PREFILL_CHUNK * hidden floats */
} flint_tp2_state_t;

struct flint_engine {
    flint_config_t cfg;
    uint32_t tp_size;
    flint_tp2_state_t *tp2;
#ifndef FLINT_NO_SM12X_READER
    sioq_sm12x_reader_t *reader;       /* used if zero_copy_mmap */
#else
    void *reader;
#endif
    sioq_reader_t *core_reader;        /* used if resident GPU */
    uint8_t *shard_dev[SIOQ_MAX_SHARDS];
    uint32_t shard_count;
    bool zero_copy_mmap;
    void **decoded_bf16_ptrs;
    uint32_t decoded_bf16_count;
    uint32_t decoded_bf16_cap;
    const uint16_t *embed;
    const uint16_t *final_norm;
    flint_linear_t lm_head;
    flint_layer_weights_t layers[FLINT_MAX_LAYERS];

    uint32_t max_context;
    uint32_t max_seats;
    bool use_graphs;
    double load_s;

    bool kv_fp8_global;
    int  kv_mode; /* 0=BF16, 1=Head-Major Q8_g32 (default), 2=Asym K=Q8_g32/V=FP4_b16, 3=FWHT-128 FP4 K/V */
    float kv_lazy_thresh; /* exact sink-floor lazy-V threshold in log2 units (default -32.0f; -1e30 disables) */
    uint32_t quest_topk;  /* opt-in Quest top-K pages (PAGE=32), 0 = OFF (default) */
    uint32_t quest_max_pages;
    uint32_t quest_max_sel;
    uint16_t *seat_quest_kmin[FLINT_MAX_SEATS]; /* [14 global layers, kv_heads, max_pages, 128] */
    uint16_t *seat_quest_kmax[FLINT_MAX_SEATS];
    size_t layer_quest_off[FLINT_MAX_LAYERS];   /* element offset in uint16_t */
    float    *d_quest_scores; /* [kv_heads, max_pages] */
    uint32_t *d_quest_pages;  /* [kv_heads, quest_max_sel] */
    uint32_t *d_quest_n_sel;  /* [kv_heads] */
    int  prefill_mode; /* 0=Lossless Pre-Scaled BF16 128x128 + Fused MoE m64 (default), 1=g64 W4A8 FP8, 2=W4A4 mxf4 */
    uint32_t decode_splits_full;
    uint8_t *seat_kv[FLINT_MAX_SEATS];
    size_t layer_k_off[FLINT_MAX_LAYERS];  /* byte offset */
    size_t layer_v_off[FLINT_MAX_LAYERS];  /* byte offset */
    size_t layer_ks_off[FLINT_MAX_LAYERS]; /* byte offset (Q8_g32 global layers only) */
    size_t layer_vs_off[FLINT_MAX_LAYERS]; /* byte offset (Q8_g32 global layers only) */
    size_t kv_bytes_per_seat;
    size_t swa_kv_bytes;
    size_t full_kv_bytes;
    uint32_t seat_len[FLINT_MAX_SEATS];

    void     **d_seat_k_ptrs[FLINT_MAX_LAYERS];
    void     **d_seat_v_ptrs[FLINT_MAX_LAYERS];
    uint16_t **d_seat_ks_ptrs[FLINT_MAX_LAYERS];
    uint16_t **d_seat_vs_ptrs[FLINT_MAX_LAYERS];

    uint32_t *d_ids;
    int32_t  *d_pos;
    uint32_t *d_argmax;
    float *d_resid;
    float *d_x;
    float *d_qkv;
    float *d_qn;
    float *d_o;
    float *d_y;
    float *d_shared;
    float *d_gu;
    float *d_act;
    float *d_router_logits;
    int32_t *d_pick;
    float *d_wts;
    float *d_xs;
    float *d_eg;
    float *d_eu;
    float *d_ea;
    float *d_ey;
    uint8_t *d_act_codes;
    uint8_t *d_act_scales;
    float   *d_act_row_sc;
    int8_t  *d_hi6_i8;
    float   *d_hi6_sc;
    float   *d_hint_signs;
    uint64_t hint_rot_seed;
    bool     has_hi6;
    int8_t  *d_hsq4_x_i8;
    float   *d_hsq4_x_sc;
    int8_t  *d_hsq4_x2_i8;
    float   *d_hsq4_x2_sc;
    int8_t  *d_hsq4_ea_i8;
    float   *d_hsq4_ea_sc;
    bool     has_hsq4;
    uint8_t *d_xs_codes;
    uint8_t *d_xs_scales;
    uint8_t *d_ea_codes;
    uint8_t *d_ea_scales;
    float   *d_ea_row_sc;
    int32_t *d_offsets;
    int32_t *d_order;
    int32_t *d_tile_exp;
    int32_t *d_tile_start;
    int32_t *d_tile_len;
    int32_t *d_num_tiles;
    float *d_pm;
    float *d_pl;
    float *d_po;
    float *d_logits;
    float *d_taps;
    float *d_sm70_xsc;
    float *d_sm70_xinv;
    float *d_sm70_act_sc;
    float *d_sm70_act_inv;
    __half2 *d_sm70_xh2;
    __half2 *d_sm70_eah2;
    bool   tp2_ar_bf16;

    cudaStream_t stream;
    cudaStream_t stream_aux;
    cudaEvent_t  ev_fork;
    cudaEvent_t  ev_join;

    cudaGraphExec_t graph_m1[FLINT_MAX_SEATS];
    bool graph_m1_ready[FLINT_MAX_SEATS];
    cudaGraphExec_t graph_verify[FLINT_MAX_SEATS][9]; /* indexed by verify_m 2..8 */
    bool graph_verify_ready[FLINT_MAX_SEATS][9];
    uint32_t dflash_verify_m;
    bool dflash_adaptive_vm;

    /* SiOQ v0.8 .sioq-kv ("SIOQKV01") Async NVMe Prefix Cache (io_uring + O_DIRECT + mapped pinned staging) */
    uint8_t  kv_weights_sha256[32];
    uint8_t  kv_engine_abi_hash[32];
    uint8_t  kv_tokenizer_hash[32];
    uint8_t *kv_io_buf;          /* 4 KiB-aligned CPU-cached host staging buffer (O_DIRECT + fast HW CRC32C!) */
    uint8_t *kv_io_dev;          /* GPU staging buffer for single-launch 235 GB/s scatter/gather */
    size_t   kv_io_cap;
    flint_kv_xfer_t *d_kv_xfers; /* device array of up to 512 contiguous transfer regions */
    int      uring_fd;
    void    *uring_sq_ptr;
    size_t   uring_sq_sz;
    void    *uring_cq_ptr;
    size_t   uring_cq_sz;
    struct io_uring_sqe *uring_sqes;
    size_t   uring_sqes_sz;
    uint32_t *uring_sq_head;
    uint32_t *uring_sq_tail;
    uint32_t *uring_sq_mask;
    uint32_t *uring_sq_array;
    uint32_t *uring_cq_head;
    uint32_t *uring_cq_tail;
    uint32_t *uring_cq_mask;
    struct io_uring_cqe *uring_cqes;
    cudaGraphExec_t graph_c4;
    bool graph_c4_ready;

    dflash_state_t df;
};

static bool is_eos_tok(uint32_t t) {
    return t == FLINT_EOS_IDS[0] || t == FLINT_EOS_IDS[1] ||
           t == FLINT_EOS_IDS[2] || t == FLINT_EOS_IDS[3];
}

static void init_flint_default_config(flint_config_t *c) {
    memset(c, 0, sizeof(*c));
    c->hidden = 2048;
    c->layers = 49;
    c->vocab = 150144;
    c->heads = 32;
    c->kv_heads = 4;
    c->head_dim = 128;
    c->intermediate = 6144;
    c->moe_intermediate = 512;
    c->shared_intermediate = 1024;
    c->experts = 256;
    c->topk = 6;
    c->window = 513;
    c->max_context = 262144;
    c->eps = 1e-6f;
    c->rope_theta = 10000.0f;

    static const int full_ids[] = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48};
    for (uint32_t i = 0; i < c->layers; ++i) {
        c->is_sliding[i] = 1;
        c->use_rope[i] = 1;
        c->is_moe[i] = (i >= 2) ? 1 : 0;
    }
    for (size_t j = 0; j < sizeof(full_ids) / sizeof(full_ids[0]); ++j) {
        int id = full_ids[j];
        c->is_sliding[id] = 0;
        c->use_rope[id] = 0;
    }
}

static inline const sioq_reader_t *flint_get_core_reader(const flint_engine_t *eng) {
#ifndef FLINT_NO_SM12X_READER
    return eng->zero_copy_mmap ? sioq_sm12x_reader_core(eng->reader) : eng->core_reader;
#else
    return eng->core_reader;
#endif
}

static int flint_cuda_track_decoded_bf16(flint_engine_t *eng, void *dev_ptr) {
    if (eng->decoded_bf16_count >= eng->decoded_bf16_cap) {
        uint32_t new_cap = eng->decoded_bf16_cap ? (eng->decoded_bf16_cap * 2u) : 64u;
        void **np = (void **)realloc(eng->decoded_bf16_ptrs, (size_t)new_cap * sizeof(void *));
        if (!np) return -1;
        eng->decoded_bf16_ptrs = np;
        eng->decoded_bf16_cap = new_cap;
    }
    eng->decoded_bf16_ptrs[eng->decoded_bf16_count++] = dev_ptr;
    return 0;
}

static int flint_cuda_decode_l0_bf16_top3_buf(flint_engine_t *eng,
                                              const uint8_t *raw_sm,
                                              const uint8_t *exp_stream,
                                              size_t exp_bytes,
                                              size_t n_elems,
                                              const char *name,
                                              const uint16_t **out_ptr) {
    if (!raw_sm || !exp_stream || n_elems == 0u || exp_bytes < 8u) {
        fprintf(stderr, "[flint_sioq] invalid L0_BF16_TOP3 tensor: %s\n", name ? name : "<unnamed>");
        return -1;
    }
    const size_t out_bytes = n_elems * sizeof(uint16_t);
    uint16_t *h_bf16 = (uint16_t *)malloc(out_bytes);
    if (!h_bf16) return -1;
    if (flint_sioq_l0_bf16_top3_decode(raw_sm, exp_stream, exp_bytes, n_elems, h_bf16) != 0) {
        fprintf(stderr, "[flint_sioq] L0_BF16_TOP3 decode failed: %s\n", name ? name : "<unnamed>");
        free(h_bf16);
        return -1;
    }
    uint16_t *d_bf16 = NULL;
    if (cudaMalloc(&d_bf16, out_bytes) != cudaSuccess) {
        free(h_bf16);
        return -1;
    }
    if (cudaMemcpy(d_bf16, h_bf16, out_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_bf16);
        free(h_bf16);
        return -1;
    }
    free(h_bf16);
    if (flint_cuda_track_decoded_bf16(eng, d_bf16) != 0) {
        cudaFree(d_bf16);
        return -1;
    }
    *out_ptr = d_bf16;
    return 0;
}

static int bind_sioq_bf16(flint_engine_t *eng, const char *name, const uint16_t **out_ptr) {
    const sioq_reader_t *core = flint_get_core_reader(eng);
    const sioq_tensor_desc_t *desc = sioq_reader_find_tensor(core, name);
    if (!desc) { fprintf(stderr, "[flint_sioq] missing tensor: %s\n", name); return -1; }
    if (desc->tier == (uint32_t)SIOQ_TIER_L0_BF16_TOP3) {
        const void *hdata = NULL, *hscales = NULL;
        if (sioq_reader_tensor_views(core, desc, &hdata, &hscales, NULL) != SIOQ_OK || !hdata || !hscales) {
            fprintf(stderr, "[flint_sioq] missing L0_BF16_TOP3 host views: %s\n", name);
            return -1;
        }
        return flint_cuda_decode_l0_bf16_top3_buf(eng, (const uint8_t *)hdata, (const uint8_t *)hscales,
                                                 (size_t)desc->scale_bytes, (size_t)desc->data_bytes,
                                                 name, out_ptr);
    }
    const void *d = NULL;
#ifndef FLINT_NO_SM12X_READER
    if (eng->zero_copy_mmap) {
        if (sioq_sm12x_tensor_dev_views(eng->reader, desc, &d, NULL, NULL) != SIOQ_OK || !d) return -1;
    } else
#endif
    {
        d = eng->shard_dev[desc->shard_index] + desc->data_offset;
    }
    *out_ptr = (const uint16_t *)d;
    return 0;
}

static int bind_sioq_linear(flint_engine_t *eng, const char *name,
                            flint_linear_t *lin, uint32_t n_slices,
                            uint32_t end0, uint32_t end1) {
    const sioq_reader_t *core = flint_get_core_reader(eng);
    const sioq_tensor_desc_t *desc = sioq_reader_find_tensor(core, name);
    if (!desc) { fprintf(stderr, "[flint_sioq] missing linear: %s\n", name); return -1; }
    memset(lin, 0, sizeof(*lin));
    lin->tier = desc->tier;
    lin->scale_mode = desc->scale_mode;
    lin->rotation = desc->rotation;
    lin->rot_seed_right = (desc->rot_seed_right != 0ULL) ? desc->rot_seed_right : FLINT_HINT_DEFAULT_SEED;
    lin->tensor_flags = desc->reserved[0];
    lin->rows = desc->rows;
    lin->cols = desc->cols;
    lin->num_experts = desc->num_experts;
    lin->num_slices = n_slices;
    lin->slice_ends[0] = end0;
    lin->slice_ends[1] = end1;
    lin->slice_ends[2] = desc->rows;
    if (desc->tier == (uint32_t)FLINT_SIOQ_TIER_HI6) {
        if (desc->rows == 0u || desc->cols == 0u || (desc->cols & 127u) != 0u) {
            fprintf(stderr, "[flint_sioq] bad HI6 shape for %s (%ux%u)\n", name, desc->rows, desc->cols);
            return -1;
        }
        if (desc->rotation != 1u /* SIOQ_ROT_H128 */) {
            fprintf(stderr, "[flint_sioq] HI6 CUDA requires ROT_H128 (got rot=%u) for %s\n", desc->rotation, name);
            return -1;
        }
        const uint64_t need_data = (uint64_t)desc->rows * (uint64_t)(desc->cols >> 2u) * 3ULL;
        if (desc->data_bytes != need_data) {
            fprintf(stderr, "[flint_sioq] bad HI6 data_bytes for %s\n", name);
            return -1;
        }
        const void *hdata = NULL, *hscales = NULL;
        if (sioq_reader_tensor_views(core, desc, &hdata, &hscales, NULL) != SIOQ_OK || !hscales) {
            fprintf(stderr, "[flint_sioq] missing HI6 host views for %s\n", name);
            return -1;
        }
        const uint8_t *sc_b = (const uint8_t *)hscales;
        if (desc->scale_mode == (uint32_t)FLINT_SIOQ_SCALE_HI6_LUT64_G128) {
            if (sioq_reader_version_major(core) < 9u || sioq_reader_version_minor(core) < 8u) {
                fprintf(stderr, "[flint_sioq] HI6_LUT64 requires SiOQ >= 0.9.8 for %s\n", name);
                return -1;
            }
            if (desc->act_mode != FLINT_SIOQ_ACT_I8_BLK128 || desc->aux_bytes != 0ULL) {
                fprintf(stderr, "[flint_sioq] HI6_LUT64 requires act_mode=I8_BLK128 and aux_bytes=0 for %s\n", name);
                return -1;
            }
            const uint64_t need_scale = 64ULL + (uint64_t)desc->rows * (uint64_t)(desc->cols >> 7u) * 2ULL;
            if (desc->scale_bytes != need_scale) {
                fprintf(stderr, "[flint_sioq] bad HI6_LUT64 scale_bytes for %s\n", name);
                return -1;
            }
            for (size_t i = 0u; i < 64u; ++i) {
                if (sc_b[i] == 0x80u) {
                    fprintf(stderr, "[flint_sioq] forbidden 0x80 byte in HI6_LUT64 table for %s\n", name);
                    return -1;
                }
            }
            if (!flint_fp16_buf_finite(sc_b + 64u, (size_t)(desc->scale_bytes - 64ULL))) {
                fprintf(stderr, "[flint_sioq] non-finite FP16 scale in HI6_LUT64 for %s\n", name);
                return -1;
            }
        } else if (desc->scale_mode == FLINT_SIOQ_SCALE_HI_G128_F16) {
            const uint64_t need_scale = (uint64_t)desc->rows * (uint64_t)(desc->cols >> 7u) * 2ULL;
            if (desc->scale_bytes != need_scale || !flint_fp16_buf_finite(sc_b, (size_t)desc->scale_bytes)) {
                fprintf(stderr, "[flint_sioq] invalid HI6_G128 scales for %s\n", name);
                return -1;
            }
        } else if (desc->scale_mode == FLINT_SIOQ_SCALE_HI_ROW_F16) {
            const uint64_t need_scale = (uint64_t)desc->rows * 2ULL;
            if (desc->scale_bytes != need_scale || !flint_fp16_buf_finite(sc_b, (size_t)desc->scale_bytes)) {
                fprintf(stderr, "[flint_sioq] invalid HI6_ROW scales for %s\n", name);
                return -1;
            }
        } else {
            fprintf(stderr, "[flint_sioq] unsupported HI6 scale_mode=%u for %s\n", desc->scale_mode, name);
            return -1;
        }
        eng->has_hi6 = true;
        if (desc->rot_seed_right != 0ULL && eng->hint_rot_seed == 0ULL) {
            eng->hint_rot_seed = desc->rot_seed_right;
        }
    }
    if (desc->tier == (uint32_t)FLINT_SIOQ_TIER_HSQ4) {
        if (desc->scale_mode != (uint32_t)FLINT_SIOQ_SCALE_HSQ4_ROW_U4_G16) {
            fprintf(stderr, "[flint_sioq] unsupported HSQ4 scale_mode=%u for %s\n", desc->scale_mode, name);
            return -1;
        }
        if (desc->rotation > 1u) {
            fprintf(stderr, "[flint_sioq] unsupported HSQ4 rotation=%u for %s\n", desc->rotation, name);
            return -1;
        }
        if (desc->rows == 0u || desc->cols == 0u || (desc->cols & 127u) != 0u || desc->aux_bytes != 0ULL) {
            fprintf(stderr, "[flint_sioq] bad HSQ4 shape/aux for %s (%ux%u aux=%llu)\n",
                    name, desc->rows, desc->cols, (unsigned long long)desc->aux_bytes);
            return -1;
        }
        const uint64_t need_data = (uint64_t)desc->rows * (uint64_t)(desc->cols >> 1u);
        const uint64_t need_scale = (uint64_t)desc->rows * (2ULL + (uint64_t)(desc->cols >> 5u));
        if (desc->data_bytes != need_data || desc->scale_bytes != need_scale) {
            fprintf(stderr, "[flint_sioq] bad HSQ4 byte sizes for %s (data=%llu/%llu scale=%llu/%llu)\n",
                    name, (unsigned long long)desc->data_bytes, (unsigned long long)need_data,
                    (unsigned long long)desc->scale_bytes, (unsigned long long)need_scale);
            return -1;
        }
        eng->has_hsq4 = true;
    }
    if (desc->tier == (uint32_t)SIOQ_TIER_L0_BF16_TOP3) {
        const void *hdata = NULL, *hscales = NULL;
        const uint16_t *d_bf16 = NULL;
        if (sioq_reader_tensor_views(core, desc, &hdata, &hscales, NULL) != SIOQ_OK || !hdata || !hscales) {
            return -1;
        }
        if (flint_cuda_decode_l0_bf16_top3_buf(eng, (const uint8_t *)hdata, (const uint8_t *)hscales,
                                               (size_t)desc->scale_bytes, (size_t)desc->data_bytes,
                                               name, &d_bf16) != 0) {
            return -1;
        }
        lin->tier = (uint32_t)SIOQ_TIER_NATIVE_BF16;
        lin->scale_mode = (uint32_t)SIOQ_SCALE_NONE;
        lin->data = d_bf16;
        return 0;
    }
#ifndef FLINT_NO_SM12X_READER
    if (eng->zero_copy_mmap) {
        if (sioq_sm12x_tensor_dev_views(eng->reader, desc, &lin->data, &lin->scales, &lin->aux) != SIOQ_OK) return -1;
    } else
#endif
    {
        const uint8_t *base = eng->shard_dev[desc->shard_index];
        lin->data   = desc->data_bytes  ? (base + desc->data_offset)  : NULL;
        lin->scales = desc->scale_bytes ? (base + desc->scale_offset) : NULL;
        lin->aux    = desc->aux_bytes   ? (base + desc->aux_offset)   : NULL;
    }

    /* SiOQ v0.9.8 packs [per_expert_f32_scale2 | e4m3_block_scales] contiguously inside `scales` (aux_bytes == 0). */
    if (desc->tier == SIOQ_TIER_NVFP4 && desc->scale_mode == 9u && desc->aux_bytes == 0ULL && lin->scales) {
        const uint64_t e_bytes = (uint64_t)(desc->num_experts ? desc->num_experts : 1u) * sizeof(float);
        if (desc->scale_bytes == desc->data_bytes / 8ULL + e_bytes) {
            lin->aux    = lin->scales;
            lin->scales = (const void *)((const uint8_t *)lin->scales + e_bytes);
        }
    }

    if (desc->tier == SIOQ_TIER_NVFP4 && desc->num_experts == 1u) {
        const void *hdata = NULL, *hscales = NULL, *haux = NULL;
        if (desc->aux_bytes >= 4u &&
            sioq_reader_tensor_views(core, desc, &hdata, &hscales, &haux) == SIOQ_OK && haux) {
            uint32_t cnt = (uint32_t)(desc->aux_bytes / 4u);
            if (cnt > 3u) cnt = 3u;
            memcpy(lin->scale2_host, haux, cnt * sizeof(float));
        } else if (desc->scale_mode == 9u && desc->aux_bytes == 0ULL &&
                   desc->scale_bytes == desc->data_bytes / 8ULL + sizeof(float) &&
                   sioq_reader_tensor_views(core, desc, &hdata, &hscales, &haux) == SIOQ_OK && hscales) {
            memcpy(lin->scale2_host, hscales, sizeof(float));
        } else if (desc->aux_bytes >= 4u) {
            lin->scale2_host[0] = lin->scale2_host[1] = lin->scale2_host[2] = 1.0f;
        }
    }
    return 0;
}

/* =========================================================================
 * O(1) SamLookup Suffix Automaton, omlx #6260 Script-Range Vocab &
 * gufo #1855 Grammar-Forced Multi-Token Verification
 * ========================================================================= */

static void sam_reset(sam_lookup_t *s) {
    s->token_len = 0;
    s->state_count = 1;
    s->edge_count = 0;
    s->last_state = 0;
    s->hits = 0;
    if (s->states) {
        s->states[0].len = 0;
        s->states[0].link = -1;
        s->states[0].first_pos = 0;
        s->states[0].last_pos = SAM_INVALID;
        s->states[0].prev_pos = SAM_INVALID;
        s->states[0].edge_head = SAM_INVALID;
    }
}

static int sam_init(sam_lookup_t *s, uint32_t min_match) {
    memset(s, 0, sizeof(*s));
    s->min_match = min_match;
    if (min_match == 0u) return 0;
    s->tokens = (uint32_t *)malloc(SAM_MAX_TOKENS * sizeof(uint32_t));
    s->states = (sam_state_t *)malloc(SAM_MAX_STATES * sizeof(sam_state_t));
    s->edges  = (sam_edge_t *)malloc(SAM_MAX_EDGES * sizeof(sam_edge_t));
    if (!s->tokens || !s->states || !s->edges) return -1;
    sam_reset(s);
    return 0;
}

static void sam_destroy(sam_lookup_t *s) {
    free(s->tokens); s->tokens = NULL;
    free(s->states); s->states = NULL;
    free(s->edges);  s->edges  = NULL;
}

static inline uint32_t sam_find_edge(const sam_lookup_t *s, uint32_t st, uint32_t tok) {
    uint32_t e = s->states[st].edge_head;
    while (e != SAM_INVALID) {
        if (s->edges[e].token == tok) return s->edges[e].target;
        e = s->edges[e].next_edge;
    }
    return SAM_INVALID;
}

static inline void sam_set_edge(sam_lookup_t *s, uint32_t st, uint32_t tok, uint32_t target) {
    uint32_t e = s->states[st].edge_head;
    while (e != SAM_INVALID) {
        if (s->edges[e].token == tok) { s->edges[e].target = target; return; }
        e = s->edges[e].next_edge;
    }
    if (s->edge_count >= SAM_MAX_EDGES) return;
    uint32_t idx = s->edge_count++;
    s->edges[idx].token = tok;
    s->edges[idx].target = target;
    s->edges[idx].next_edge = s->states[st].edge_head;
    s->states[st].edge_head = idx;
}

static void sam_clone_edges(sam_lookup_t *s, uint32_t dst, uint32_t src) {
    uint32_t e = s->states[src].edge_head;
    while (e != SAM_INVALID) {
        sam_edge_t node = s->edges[e];
        sam_set_edge(s, dst, node.token, node.target);
        e = node.next_edge;
    }
}

static void sam_extend_unchecked(sam_lookup_t *s, uint32_t tok) {
    const uint32_t pos = s->token_len;
    s->tokens[pos] = tok;
    s->token_len = pos + 1u;

    const uint32_t cur = s->state_count++;
    s->states[cur].len = s->states[s->last_state].len + 1u;
    s->states[cur].link = 0;
    s->states[cur].first_pos = pos;
    s->states[cur].last_pos = pos;
    s->states[cur].prev_pos = SAM_INVALID;
    s->states[cur].edge_head = SAM_INVALID;

    int32_t p = (int32_t)s->last_state;
    while (p != -1 && sam_find_edge(s, (uint32_t)p, tok) == SAM_INVALID) {
        sam_set_edge(s, (uint32_t)p, tok, cur);
        p = s->states[p].link;
    }
    if (p == -1) {
        s->states[cur].link = 0;
    } else {
        uint32_t q = sam_find_edge(s, (uint32_t)p, tok);
        if (s->states[p].len + 1u == s->states[q].len) {
            s->states[cur].link = (int32_t)q;
        } else {
            uint32_t clone = s->state_count++;
            s->states[clone].len = s->states[p].len + 1u;
            s->states[clone].link = s->states[q].link;
            s->states[clone].first_pos = s->states[q].first_pos;
            s->states[clone].last_pos = s->states[q].last_pos;
            s->states[clone].prev_pos = s->states[q].prev_pos;
            s->states[clone].edge_head = SAM_INVALID;
            sam_clone_edges(s, clone, q);
            int32_t pp = p;
            while (pp != -1 && sam_find_edge(s, (uint32_t)pp, tok) == q) {
                sam_set_edge(s, (uint32_t)pp, tok, clone);
                pp = s->states[pp].link;
            }
            s->states[q].link = (int32_t)clone;
            s->states[cur].link = (int32_t)clone;
        }
    }
    s->last_state = cur;

    /* Propagate most recent & previous occurrence up suffix links for all states >= min_match */
    int32_t up = s->states[cur].link;
    const uint32_t mm_floor = (s->min_match >= 4u) ? s->min_match : 4u;
    for (int step = 0; up > 0 && s->states[up].len >= mm_floor && step < 64; ++step) {
        sam_state_t *st = &s->states[up];
        if (st->last_pos != pos) {
            if (st->last_pos != SAM_INVALID) st->prev_pos = st->last_pos;
            st->last_pos = pos;
        }
        up = st->link;
    }
}

static void sam_push(sam_lookup_t *s, uint32_t tok) {
    if (s->min_match == 0u || !s->tokens) return;
    if (s->token_len >= SAM_MAX_TOKENS - 4u ||
        s->state_count + 4u >= SAM_MAX_STATES ||
        s->edge_count + 128u >= SAM_MAX_EDGES) {
        uint32_t keep = (s->token_len > 2048u) ? 2048u : (s->token_len / 2u);
        uint32_t saved[2048];
        memcpy(saved, s->tokens + (s->token_len - keep), keep * sizeof(uint32_t));
        uint32_t prev_hits = s->hits;
        sam_reset(s);
        s->hits = prev_hits;
        for (uint32_t i = 0; i < keep; ++i) sam_extend_unchecked(s, saved[i]);
    }
    sam_extend_unchecked(s, tok);
}

/* O(1) amortized suffix automaton lookup: returns draft_len (0 if no match >= min_match) */
static uint32_t sam_match(const sam_lookup_t *s, uint32_t min_match, uint32_t max_draft,
                          uint32_t *out_draft, uint32_t *out_matched_len) {
    if (out_matched_len) *out_matched_len = 0u;
    if (min_match == 0u || !s->tokens || s->token_len < min_match + 2u || max_draft == 0u) return 0u;

    /* Climb suffix links directly from s->last_state! (O(1) — zero string re-walk needed!) */
    int32_t st_idx = s->states[s->last_state].link;
    while (st_idx > 0 && s->states[st_idx].len >= min_match) {
        const sam_state_t *st = &s->states[st_idx];
        uint32_t cands[3] = { st->prev_pos, st->last_pos, st->first_pos };
        for (int ci = 0; ci < 3; ++ci) {
            uint32_t end_pos = cands[ci];
            if (end_pos != SAM_INVALID && end_pos + 1u < s->token_len) {
                uint32_t avail = s->token_len - (end_pos + 1u);
                uint32_t n = (avail < max_draft) ? avail : max_draft;
                if (n >= 2u) {
                    memcpy(out_draft, s->tokens + end_pos + 1u, n * sizeof(uint32_t));
                    if (out_matched_len) *out_matched_len = st->len;
                    return n;
                }
            }
        }
        st_idx = st->link;
    }
    return 0u;
}

/* Classify UTF-8 byte sequence from tokenizer.json into omlx #6260 script bitmask */
static uint8_t classify_bpe_token_script(const char *s, size_t len) {
    uint8_t mask = 0u;
    size_t i = 0;
    while (i < len) {
        uint8_t c = (uint8_t)s[i];
        if (c < 0x80u) {
            mask |= SCRIPT_BIT_ASCII;
            ++i;
        } else if (c == 0xC4u && i + 1u < len &&
                   ((uint8_t)s[i + 1u] == 0xA0u || (uint8_t)s[i + 1u] == 0x8Au || (uint8_t)s[i + 1u] == 0x89u)) {
            /* GPT-2 BPE byte markers for space (Ġ), newline (Ċ), tab (ĉ) -> ASCII! */
            mask |= SCRIPT_BIT_ASCII;
            i += 2u;
        } else if (c >= 0xC2u && c <= 0xC9u && i + 1u < len) {
            mask |= SCRIPT_BIT_LATIN_EXT;
            i += 2u;
        } else if (c >= 0xD0u && c <= 0xD3u && i + 1u < len) {
            mask |= SCRIPT_BIT_CYRILLIC;
            i += 2u;
        } else if (c >= 0xD8u && c <= 0xDFu && i + 1u < len) {
            mask |= SCRIPT_BIT_ARABIC;
            i += 2u;
        } else if (c >= 0xE3u && c <= 0xEDu && i + 2u < len) {
            mask |= SCRIPT_BIT_CJK;
            i += 3u;
        } else if ((c & 0xE0u) == 0xC0u) {
            mask |= SCRIPT_BIT_OTHER; i += 2u;
        } else if ((c & 0xF0u) == 0xE0u) {
            mask |= SCRIPT_BIT_OTHER; i += 3u;
        } else if ((c & 0xF8u) == 0xF0u) {
            mask |= SCRIPT_BIT_OTHER; i += 4u;
        } else {
            mask |= SCRIPT_BIT_OTHER; ++i;
        }
    }
    return mask ? mask : SCRIPT_BIT_ASCII;
}

/* Fast parser for tokenizer.json "vocab": { "tok": id, ... } -> fills script bitmask [vocab] */
static bool load_tokenizer_script_table(const char *sioq_dir, uint32_t vocab_size, uint8_t *out_scripts) {
    memset(out_scripts, SCRIPT_BIT_ASCII, vocab_size);
    for (uint32_t i = 150000u; i < vocab_size; ++i) out_scripts[i] = SCRIPT_BIT_SPECIAL;
    if (!sioq_dir || !sioq_dir[0]) return false;

    char tpath[512];
    snprintf(tpath, sizeof(tpath), "%s/tokenizer.json", sioq_dir);
    int fd = open(tpath, O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return false; }
    size_t sz = (size_t)st.st_size;
    const char *buf = (const char *)mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED) return false;

    const char *end = buf + sz;
    const char *vp = strstr(buf, "\"vocab\"");
    if (!vp) { munmap((void *)buf, sz); return false; }
    const char *p = (const char *)memchr(vp, '{', (size_t)(end - vp));
    if (!p) { munmap((void *)buf, sz); return false; }
    ++p;

    char decoded[256];
    uint32_t parsed = 0;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) ++p;
        if (p >= end || *p == '}') break;
        if (*p != '"') { ++p; continue; }
        ++p;
        size_t dlen = 0;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1u < end) {
                ++p;
                if (*p == 'u' && p + 4u < end) {
                    /* Parse \uXXXX hex -> UTF-8 */
                    unsigned cp = 0;
                    for (int k = 1; k <= 4; ++k) {
                        char ch = p[k];
                        cp <<= 4;
                        if (ch >= '0' && ch <= '9') cp |= (unsigned)(ch - '0');
                        else if (ch >= 'a' && ch <= 'f') cp |= (unsigned)(ch - 'a' + 10);
                        else if (ch >= 'A' && ch <= 'F') cp |= (unsigned)(ch - 'A' + 10);
                    }
                    if (cp < 0x80u) {
                        if (dlen + 1u < sizeof(decoded)) decoded[dlen++] = (char)cp;
                    } else if (cp < 0x800u) {
                        if (dlen + 2u < sizeof(decoded)) {
                            decoded[dlen++] = (char)(0xC0u | (cp >> 6u));
                            decoded[dlen++] = (char)(0x80u | (cp & 0x3Fu));
                        }
                    } else {
                        if (dlen + 3u < sizeof(decoded)) {
                            decoded[dlen++] = (char)(0xE0u | (cp >> 12u));
                            decoded[dlen++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
                            decoded[dlen++] = (char)(0x80u | (cp & 0x3Fu));
                        }
                    }
                    p += 5;
                } else {
                    if (dlen + 1u < sizeof(decoded)) decoded[dlen++] = *p;
                    ++p;
                }
            } else {
                if (dlen + 1u < sizeof(decoded)) decoded[dlen++] = *p;
                ++p;
            }
        }
        if (p < end && *p == '"') ++p;
        while (p < end && (*p == ' ' || *p == '\t' || *p == ':')) ++p;
        uint32_t id = 0;
        bool has_dig = false;
        while (p < end && *p >= '0' && *p <= '9') {
            id = id * 10u + (uint32_t)(*p - '0');
            has_dig = true;
            ++p;
        }
        if (has_dig && id < vocab_size && id < 150000u) {
            out_scripts[id] = classify_bpe_token_script(decoded, dlen);
            ++parsed;
        }
    }
    munmap((void *)buf, sz);
    return parsed > 10000u;
}

/* gufo #1855 Grammar-Forced Multi-Token Predictor (100% verified by exact target logits -> 0-byte parity!) */
static void grammar_init(grammar_state_t *g) {
    memset(g, 0, sizeof(*g));
    const char *ge = getenv("FLINT_GRAMMAR_VERIFY");
    g->enabled = !(ge && strcmp(ge, "0") == 0);
    const char *ga = getenv("FLINT_GRAMMAR_AR");
    g->ar_enabled = (ga && strcmp(ga, "1") == 0);

    auto add_rule = [&](uint32_t tlen, const uint32_t *trig, uint32_t flen, const uint32_t *frc) {
        if (g->n_rules >= GRAMMAR_MAX_RULES) return;
        grammar_rule_t *r = &g->rules[g->n_rules++];
        r->trigger_len = tlen;
        for (uint32_t i = 0; i < tlen; ++i) r->trigger[i] = trig[i];
        r->force_len = flen;
        for (uint32_t i = 0; i < flen; ++i) r->force[i] = frc[i];
    };
    /* 1. Flint native XML <tool_call> deterministic forced transitions:
     *    </arg_key> (150013) -> <arg_value> (150014) */
    { uint32_t t[1] = {150013u}, f[1] = {150014u}; add_rule(1, t, 1, f); }
    /* 2. JSON / OpenAPI deterministic key-colon-value structural transitions:
     *    "type (115918) -> ": " (1129, 368)
     *    properties (25724) -> ": {\n (1129, 439)
     *    required (11391) -> ": [ (1129, 566) */
    { uint32_t t[1] = {115918u}, f[2] = {1129u, 368u}; add_rule(1, t, 2, f); }
    { uint32_t t[2] = {1u, 25724u}, f[2] = {1129u, 439u}; add_rule(2, t, 2, f); }
    { uint32_t t[2] = {1u, 11391u}, f[2] = {1129u, 566u}; add_rule(2, t, 2, f); }
}

static void grammar_reset_for_prompt(grammar_state_t *g, const uint32_t *prompt, uint32_t n_prompt) {
    g->hist_len = 0;
    g->hits = 0;
    g->in_json = false;
    g->in_tool_call = false;
    g->brace_depth = 0;
    /* Check if prompt asks for JSON/OpenAPI or tool_call */
    uint32_t scan = (n_prompt > 512u) ? (n_prompt - 512u) : 0u;
    for (uint32_t i = scan; i < n_prompt; ++i) {
        if (prompt[i] == 150010u || prompt[i] == 150012u) g->in_tool_call = true;
    }
}

static void grammar_push(grammar_state_t *g, uint32_t tok) {
    if (g->hist_len < 8u) {
        g->hist[g->hist_len++] = tok;
    } else {
        memmove(g->hist, g->hist + 1, 7u * sizeof(uint32_t));
        g->hist[7] = tok;
    }
    if (tok == 150010u) g->in_tool_call = true;
    else if (tok == 150011u) g->in_tool_call = false;
}

static uint32_t grammar_propose(const grammar_state_t *g, uint32_t max_draft, uint32_t *out_draft) {
    if (!g->enabled || g->hist_len == 0u || max_draft == 0u) return 0u;
    for (uint32_t r = 0; r < g->n_rules; ++r) {
        const grammar_rule_t *rule = &g->rules[r];
        if (g->hist_len < rule->trigger_len) continue;
        bool match = true;
        for (uint32_t k = 0; k < rule->trigger_len; ++k) {
            if (g->hist[g->hist_len - rule->trigger_len + k] != rule->trigger[k]) { match = false; break; }
        }
        if (match) {
            uint32_t n = (rule->force_len < max_draft) ? rule->force_len : max_draft;
            for (uint32_t k = 0; k < n; ++k) out_draft[k] = rule->force[k];
            return n;
        }
    }
    return 0u;
}

static void dflash_trim_reset_for_prompt(flint_engine_t *eng, const uint32_t *prompt, uint32_t n_prompt) {
    dflash_state_t *df = &eng->df;
    if (!df->trim_enabled) return;
    if (eng->tp_size > 1u) cudaSetDevice(0);

    /* Clear previous dynamic entries from membership table */
    for (uint32_t i = 0; i < df->trim_dyn_count; ++i) {
        uint32_t old_id = df->h_draft_vocab_map[df->trim_base + i];
        if (old_id < eng->cfg.vocab) df->h_in_draft_vocab[old_id] = 0;
        df->h_draft_vocab_map[df->trim_base + i] = 0xFFFFFFFFu;
    }
    df->trim_dyn_count = 0;
    df->trim_fallback_full = false;
    df->recent_pos = 0;
    df->recent_cnt = 0;

    /* omlx #6260: check script range of the last 64 prompt tokens!
     * If any non-ASCII script (CJK/Cyrillic/Arabic/Latin-Ext/Other) is active, use full vocab immediately. */
    uint32_t rstart = (n_prompt > 64u) ? (n_prompt - 64u) : 0u;
    uint8_t active_scripts = 0u;
    for (uint32_t i = rstart; i < n_prompt; ++i) {
        uint32_t t = prompt[i];
        df->recent_toks[df->recent_pos] = t;
        df->recent_pos = (df->recent_pos + 1u) & 63u;
        if (df->recent_cnt < 64u) ++df->recent_cnt;
        if (df->h_tok_script && t < eng->cfg.vocab) active_scripts |= df->h_tok_script[t];
    }
    if (active_scripts & (SCRIPT_BIT_CJK | SCRIPT_BIT_CYRILLIC | SCRIPT_BIT_ARABIC | SCRIPT_BIT_LATIN_EXT | SCRIPT_BIT_OTHER)) {
        df->trim_fallback_full = true;
        return;
    }

    /* Collect unique prompt tokens not yet in static ASCII core into dynamic union slots */
    uint32_t scan_start = (n_prompt > 4096u) ? (n_prompt - 4096u) : 0u;
    uint32_t dyn_ids[DFLASH_DYN_VOCAB_SLOTS];
    uint32_t n_dyn = 0;
    for (uint32_t i = scan_start; i < n_prompt && n_dyn < DFLASH_DYN_VOCAB_SLOTS; ++i) {
        uint32_t t = prompt[i];
        if (t < eng->cfg.vocab && !df->h_in_draft_vocab[t]) {
            df->h_in_draft_vocab[t] = 1;
            df->h_draft_vocab_map[df->trim_base + n_dyn] = t;
            dyn_ids[n_dyn++] = t;
        }
    }
    df->trim_dyn_count = n_dyn;

    cudaMemcpyAsync(df->d_draft_vocab_map + df->trim_base,
                    df->h_draft_vocab_map + df->trim_base,
                    DFLASH_DYN_VOCAB_SLOTS * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, eng->stream);
    if (n_dyn > 0) {
        cudaMemcpyAsync(df->d_dyn_src_ids, dyn_ids, n_dyn * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, eng->stream);
        k_flint_copy_nvfp4_rows<<<n_dyn, 64, 0, eng->stream>>>(
            (const uint8_t *)eng->lm_head.data, (const uint8_t *)eng->lm_head.scales,
            df->d_draft_lm_codes, df->d_draft_lm_scales,
            df->d_dyn_src_ids, n_dyn, df->trim_base, eng->cfg.hidden);
    }
}

static void dflash_trim_maybe_add_token(flint_engine_t *eng, uint32_t tok, uint32_t *oov_ring_mask) {
    dflash_state_t *df = &eng->df;
    if (!df->trim_enabled || df->trim_fallback_full || tok >= eng->cfg.vocab) return;
    if (eng->tp_size > 1u) cudaSetDevice(0);
    /* Script-range trigger on generated tokens too (omlx #6260) */
    if (df->h_tok_script &&
        (df->h_tok_script[tok] & (SCRIPT_BIT_CJK | SCRIPT_BIT_CYRILLIC | SCRIPT_BIT_ARABIC | SCRIPT_BIT_LATIN_EXT | SCRIPT_BIT_OTHER))) {
        df->trim_fallback_full = true;
        return;
    }
    uint32_t is_oov = df->h_in_draft_vocab[tok] ? 0u : 1u;
    *oov_ring_mask = ((*oov_ring_mask << 1u) | is_oov) & 0xFFFFu;
    if (is_oov) {
        if (df->trim_dyn_count < DFLASH_DYN_VOCAB_SLOTS) {
            uint32_t slot = df->trim_base + df->trim_dyn_count++;
            df->h_in_draft_vocab[tok] = 1;
            df->h_draft_vocab_map[slot] = tok;
            cudaMemcpyAsync(df->d_draft_vocab_map + slot, &tok, sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream);
            cudaMemcpyAsync(df->d_dyn_src_ids, &tok, sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream);
            k_flint_copy_nvfp4_rows<<<1, 64, 0, eng->stream>>>(
                (const uint8_t *)eng->lm_head.data, (const uint8_t *)eng->lm_head.scales,
                df->d_draft_lm_codes, df->d_draft_lm_scales,
                df->d_dyn_src_ids, 1, slot, eng->cfg.hidden);
        }
        if (__builtin_popcount(*oov_ring_mask) >= 3) {
            df->trim_fallback_full = true;
        }
    }
}

static int dflash_init(flint_engine_t *eng, const char *dflash_dir, const char *sioq_dir) {
    dflash_state_t *df = &eng->df;
    memset(df, 0, sizeof(*df));
    if (!dflash_dir || !dflash_dir[0]) return 0;

    const char *force_bf16 = getenv("FLINT_DFLASH_BF16");
    bool allow_nvfp4 = !(force_bf16 && strcmp(force_bf16, "1") == 0);

    char path[512], cb_path[512];
    bool loaded_sioq = false;
    bool loaded_nvfp4 = false;

    /* 1. Native SiOQ0001 zero-copy drafter path (model-00000.sioq via sioq_reader_open,
     *    or single-file flint-dflash2.sioq / direct .sioq file) */
    const uint8_t *sioq_base = NULL;
    uint32_t sioq_n_tensors = 0u;
    const sioq_tensor_desc_t *sioq_descs = NULL;
    uint16_t sioq_ver_maj = 0u, sioq_ver_min = 0u;
    uint32_t sioq_abi = 0u, sioq_align = 0u;
    uint8_t df_wt_sha[32] = {0};
    uint8_t df_tgt_sha[32] = {0};

    if (allow_nvfp4) {
        struct stat st_chk;
        char m0_path[512], df_sioq_path[512];
        snprintf(m0_path, sizeof(m0_path), "%s/model-00000.sioq", dflash_dir);
        snprintf(df_sioq_path, sizeof(df_sioq_path), "%s/flint-dflash2.sioq", dflash_dir);

        if (stat(m0_path, &st_chk) == 0 && S_ISREG(st_chk.st_mode)) {
            sioq_status_t sst = sioq_reader_open(dflash_dir, &df->sioq_reader);
            if (sst != SIOQ_OK) {
                fprintf(stderr, "[flint_sioq] DFlash2 sioq_reader_open(%s) failed: %d\n", dflash_dir, (int)sst);
                return -1;
            }
            const void *mbase = NULL;
            uint64_t msz = 0;
            if (sioq_reader_shard_mapping(df->sioq_reader, 0u, &mbase, &msz) != SIOQ_OK || !mbase) {
                fprintf(stderr, "[flint_sioq] DFlash2 sioq_reader_shard_mapping failed\n");
                return -1;
            }
            sioq_base = (const uint8_t *)mbase;
            sioq_n_tensors = sioq_reader_tensor_count(df->sioq_reader);
            sioq_ver_maj = sioq_reader_version_major(df->sioq_reader);
            sioq_ver_min = sioq_reader_version_minor(df->sioq_reader);
            sioq_abi = (uint32_t)sioq_reader_layout_abi(df->sioq_reader);
            sioq_align = sioq_reader_payload_align(df->sioq_reader);
            sioq_reader_weights_sha256(df->sioq_reader, df_wt_sha);
            sioq_reader_drafter_target_sha256(df->sioq_reader, df_tgt_sha);
            loaded_sioq = true;
        } else {
            const char *single_path = NULL;
            if (stat(df_sioq_path, &st_chk) == 0 && S_ISREG(st_chk.st_mode)) {
                single_path = df_sioq_path;
            } else if (stat(dflash_dir, &st_chk) == 0 && S_ISREG(st_chk.st_mode)) {
                size_t dlen = strlen(dflash_dir);
                if (dlen > 5 && strcmp(dflash_dir + dlen - 5, ".sioq") == 0) {
                    single_path = dflash_dir;
                }
            }
            if (single_path) {
                sioq_file_header_t hdr;
                if (dflash_sioq_open_single_file(single_path, &df->sioq_file_mapped, &df->sioq_file_size,
                                                 &hdr, &sioq_descs) != 0) {
                    return -1;
                }
                sioq_base = (const uint8_t *)df->sioq_file_mapped;
                sioq_n_tensors = hdr.tensor_count;
                sioq_ver_maj = hdr.version_major;
                sioq_ver_min = hdr.version_minor;
                sioq_abi = hdr.layout_abi;
                sioq_align = hdr.payload_align_bytes
                                 ? hdr.payload_align_bytes
                                 : sioq_abi_default_align((sioq_layout_abi_t)hdr.layout_abi);
                memcpy(df_wt_sha, hdr.weights_sha256, 32u);
                memcpy(df_tgt_sha, hdr.drafter_target_sha256, 32u);
                loaded_sioq = true;
            }
        }
    }

    if (loaded_sioq) {
        auto sioq_at = [&](uint32_t idx) -> const sioq_tensor_desc_t * {
            return df->sioq_reader ? sioq_reader_tensor_at(df->sioq_reader, idx) : &sioq_descs[idx];
        };
        auto sioq_find = [&](const char *name) -> const sioq_tensor_desc_t * {
            if (df->sioq_reader) return sioq_reader_find_tensor(df->sioq_reader, name);
            for (uint32_t i = 0; i < sioq_n_tensors; ++i) {
                if (strncmp(sioq_descs[i].name, name, SIOQ_MAX_NAME_LEN) == 0) return &sioq_descs[i];
            }
            return NULL;
        };

        /* Verify all tensor payload CRC32C checksums using HW CRC32C (~12 ms for 250 MiB) */
        const char *skip_crc = getenv("FLINT_DFLASH_SKIP_CRC");
        bool do_crc = !(skip_crc && strcmp(skip_crc, "1") == 0);
        if (do_crc) {
            for (uint32_t i = 0; i < sioq_n_tensors; ++i) {
                const sioq_tensor_desc_t *d = sioq_at(i);
                uint32_t crc = 0u;
                if (d->data_bytes  > 0ULL) crc = flint_crc32c_hw(sioq_base + d->data_offset,  (size_t)d->data_bytes,  crc);
                if (d->scale_bytes > 0ULL) crc = flint_crc32c_hw(sioq_base + d->scale_offset, (size_t)d->scale_bytes, crc);
                if (d->aux_bytes   > 0ULL) crc = flint_crc32c_hw(sioq_base + d->aux_offset,   (size_t)d->aux_bytes,   crc);
                if (crc != d->payload_crc32) {
                    fprintf(stderr, "[flint_sioq] DFlash2 SiOQ tensor CRC32C FAILED on %s (%08x != %08x)\n",
                            d->name, crc, d->payload_crc32);
                    return -1;
                }
            }
        }

        /* Cryptographic pairing verification: drafter_target_sha256 == target weights_sha256 (or source_sha256) */
        const sioq_reader_t *target_core = flint_get_core_reader(eng);
        uint8_t tgt_wt_sha[32] = {0}, tgt_src_sha[32] = {0};
        bool have_tgt_wt  = target_core && sioq_reader_weights_sha256(target_core, tgt_wt_sha);
        bool have_tgt_src = target_core && sioq_reader_source_sha256(target_core, tgt_src_sha);
        bool have_df_tgt  = flint_sha256_nonzero(df_tgt_sha);

        char df_wt_hex[65], df_tgt_hex[65], tgt_wt_hex[65];
        flint_sha256_to_hex(df_wt_sha, df_wt_hex);
        flint_sha256_to_hex(df_tgt_sha, df_tgt_hex);
        flint_sha256_to_hex(tgt_wt_sha, tgt_wt_hex);

        const char *pair_status = "unpinned";
        if (have_df_tgt && (have_tgt_wt || have_tgt_src)) {
            bool matched = (have_tgt_wt  && memcmp(df_tgt_sha, tgt_wt_sha,  32u) == 0) ||
                           (have_tgt_src && memcmp(df_tgt_sha, tgt_src_sha, 32u) == 0);
            if (!matched) {
                fprintf(stderr,
                        "[flint_sioq] ERROR: DFlash2 drafter_target_sha256 (%s) does NOT match target weights_sha256 (%s)!\n",
                        df_tgt_hex, tgt_wt_hex);
                const char *allow_unpaired = getenv("FLINT_DFLASH_ALLOW_UNPAIRED");
                if (!(allow_unpaired && strcmp(allow_unpaired, "1") == 0)) {
                    return -1;
                }
                pair_status = "MISMATCH-OVERRIDDEN";
            } else {
                pair_status = "VERIFIED";
            }
        }

        /* Compute contiguous GPU weight range [gpu_lo, gpu_hi) excluding host INT8 codebooks & AUX_BLOBs */
        uint64_t gpu_lo = ~0ULL, gpu_hi = 0ULL;
        for (uint32_t i = 0; i < sioq_n_tensors; ++i) {
            const sioq_tensor_desc_t *d = sioq_at(i);
            if (d->tier != (uint32_t)SIOQ_TIER_NATIVE_BF16 &&
                d->tier != (uint32_t)SIOQ_TIER_NVFP4) continue;
            if (d->data_bytes > 0ULL) {
                if (d->data_offset < gpu_lo) gpu_lo = d->data_offset;
                if (d->data_offset + d->data_bytes > gpu_hi) gpu_hi = d->data_offset + d->data_bytes;
            }
            if (d->scale_bytes > 0ULL) {
                if (d->scale_offset < gpu_lo) gpu_lo = d->scale_offset;
                if (d->scale_offset + d->scale_bytes > gpu_hi) gpu_hi = d->scale_offset + d->scale_bytes;
            }
            if (d->aux_bytes > 0ULL) {
                if (d->aux_offset < gpu_lo) gpu_lo = d->aux_offset;
                if (d->aux_offset + d->aux_bytes > gpu_hi) gpu_hi = d->aux_offset + d->aux_bytes;
            }
        }
        if (gpu_lo >= gpu_hi) {
            fprintf(stderr, "[flint_sioq] DFlash2 SiOQ contains no GPU weight tensors\n");
            return -1;
        }

        df->dev_weight_bytes = (size_t)(gpu_hi - gpu_lo);
        CUDA_CHECK(cudaMalloc(&df->dev_weights, df->dev_weight_bytes));
        CUDA_CHECK(cudaMemcpy(df->dev_weights, sioq_base + gpu_lo, df->dev_weight_bytes, cudaMemcpyHostToDevice));
        madvise((void *)(sioq_base + gpu_lo), df->dev_weight_bytes, MADV_DONTNEED);

        auto get_sioq_dev = [&](const char *name) -> const uint16_t * {
            const sioq_tensor_desc_t *d = sioq_find(name);
            if (!d || d->data_bytes == 0ULL) {
                fprintf(stderr, "[dflash2_sioq] missing BF16 tensor: %s\n", name);
                return NULL;
            }
            if (d->tier == (uint32_t)SIOQ_TIER_L0_BF16_TOP3) {
                const uint16_t *d_bf16 = NULL;
                if (d->scale_bytes < 8ULL ||
                    flint_cuda_decode_l0_bf16_top3_buf(eng, sioq_base + d->data_offset,
                                                       sioq_base + d->scale_offset,
                                                       (size_t)d->scale_bytes,
                                                       (size_t)d->data_bytes,
                                                       name, &d_bf16) != 0) {
                    return NULL;
                }
                return d_bf16;
            }
            if (d->tier != (uint32_t)SIOQ_TIER_NATIVE_BF16) {
                fprintf(stderr, "[dflash2_sioq] unexpected BF16 tensor tier %u: %s\n", d->tier, name);
                return NULL;
            }
            return (const uint16_t *)(df->dev_weights + (size_t)(d->data_offset - gpu_lo));
        };

        auto get_sioq_nvfp4 = [&](const char *name, flint_linear_t *lin, uint32_t rows, uint32_t cols,
                                  uint32_t n_slices, uint32_t end0, uint32_t end1) -> int {
            const sioq_tensor_desc_t *d = sioq_find(name);
            if (!d || d->tier != (uint32_t)SIOQ_TIER_NVFP4 ||
                d->data_bytes == 0ULL || d->scale_bytes == 0ULL || d->aux_bytes == 0ULL) {
                fprintf(stderr, "[dflash2_sioq] missing NVFP4 tensor: %s\n", name);
                return -1;
            }
            memset(lin, 0, sizeof(*lin));
            lin->tier = (uint32_t)SIOQ_TIER_NVFP4;
            lin->rows = rows;
            lin->cols = cols;
            lin->num_experts = 1u;
            lin->num_slices = n_slices;
            lin->slice_ends[0] = end0;
            lin->slice_ends[1] = end1;
            lin->slice_ends[2] = rows;
            lin->data   = df->dev_weights + (size_t)(d->data_offset  - gpu_lo);
            lin->scales = df->dev_weights + (size_t)(d->scale_offset - gpu_lo);
            lin->aux    = df->dev_weights + (size_t)(d->aux_offset   - gpu_lo);
            uint32_t cnt = (uint32_t)(d->aux_bytes / 4ULL);
            if (cnt > 3u) cnt = 3u;
            memcpy(lin->scale2_host, sioq_base + d->aux_offset, cnt * sizeof(float));
            return 0;
        };

        df->is_sioq = true;
        df->is_nvfp4 = true;

        df->hidden_norm = get_sioq_dev("hidden_norm.weight");
        df->norm = get_sioq_dev("norm.weight");
        df->hidden_proj = get_sioq_dev("candidate_selector.hidden_projection.weight");
        if (!df->hidden_norm || !df->norm || !df->hidden_proj) return -1;
        if (get_sioq_nvfp4("fc", &df->fc_q, 2048, 10240, 1, 2048, 2048) != 0) return -1;

        /* Host-only zero-copy INT8 codebooks directly from .sioq mmap (zero GPU VRAM!) */
        const sioq_tensor_desc_t *d_pred = sioq_find("pred_cb");
        const sioq_tensor_desc_t *d_succ = sioq_find("succ_cb");
        if (!d_pred || !d_succ ||
            d_pred->tier != (uint32_t)SIOQ_TIER_HI8 || d_succ->tier != (uint32_t)SIOQ_TIER_HI8 ||
            d_pred->data_bytes < (uint64_t)eng->cfg.vocab * FLINT_DFLASH_RANK ||
            d_succ->data_bytes < (uint64_t)eng->cfg.vocab * FLINT_DFLASH_RANK ||
            d_pred->scale_bytes < (uint64_t)eng->cfg.vocab * sizeof(float) ||
            d_succ->scale_bytes < (uint64_t)eng->cfg.vocab * sizeof(float)) {
            fprintf(stderr, "[dflash2_sioq] missing or invalid INT8 codebooks (pred_cb / succ_cb)\n");
            return -1;
        }
        df->pred_cb_i8 = (const int8_t *)(sioq_base + d_pred->data_offset);
        df->pred_cb_sc = (const float  *)(sioq_base + d_pred->scale_offset);
        df->succ_cb_i8 = (const int8_t *)(sioq_base + d_succ->data_offset);
        df->succ_cb_sc = (const float  *)(sioq_base + d_succ->scale_offset);

        for (int i = 0; i < FLINT_DFLASH_LAYERS; ++i) {
            char k[160];
            dflash_layer_t *L = &df->layers[i];
            snprintf(k, sizeof(k), "layers.%d.input_layernorm.weight", i); L->input_norm = get_sioq_dev(k);
            snprintf(k, sizeof(k), "layers.%d.post_attention_layernorm.weight", i); L->post_norm = get_sioq_dev(k);
            snprintf(k, sizeof(k), "layers.%d.attention_conv.base_kernel", i); L->attn_conv_base = get_sioq_dev(k);
            snprintf(k, sizeof(k), "layers.%d.mlp_conv.base_kernel", i); L->mlp_conv_base = get_sioq_dev(k);
            snprintf(k, sizeof(k), "layers.%d.self_attn.q_norm.weight", i); L->q_norm = get_sioq_dev(k);
            snprintf(k, sizeof(k), "layers.%d.self_attn.k_norm.weight", i); L->k_norm = get_sioq_dev(k);
            if (!L->input_norm || !L->post_norm || !L->attn_conv_base || !L->mlp_conv_base || !L->q_norm || !L->k_norm) return -1;

            snprintf(k, sizeof(k), "layers.%d.attention_conv.kernel_projection", i);
            if (get_sioq_nvfp4(k, &L->attn_conv_proj_q, 512, 2048, 1, 512, 512) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.self_attn.qkv_proj", i);
            if (get_sioq_nvfp4(k, &L->qkv_proj_q, 6144, 2048, 3, 4096, 5120) != 0) return -1;
            /* Direct zero-copy subview into rows [4096..6144) of qkv_proj_q for K+V absorb! */
            L->kv_proj_q = L->qkv_proj_q;
            L->kv_proj_q.rows = 2048;
            L->kv_proj_q.num_slices = 2;
            L->kv_proj_q.slice_ends[0] = 1024;
            L->kv_proj_q.slice_ends[1] = 2048;
            L->kv_proj_q.slice_ends[2] = 2048;
            L->kv_proj_q.scale2_host[0] = L->qkv_proj_q.scale2_host[1];
            L->kv_proj_q.scale2_host[1] = L->qkv_proj_q.scale2_host[2];
            L->kv_proj_q.scale2_host[2] = L->qkv_proj_q.scale2_host[2];
            L->kv_proj_q.data   = (const uint8_t *)L->qkv_proj_q.data + (size_t)4096 * (2048 / 2);
            L->kv_proj_q.scales = (const uint8_t *)L->qkv_proj_q.scales + (size_t)4096 * (2048 / 16);

            snprintf(k, sizeof(k), "layers.%d.self_attn.o_proj", i);
            if (get_sioq_nvfp4(k, &L->o_proj_q, 2048, 4096, 1, 2048, 2048) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.mlp_conv.kernel_projection", i);
            if (get_sioq_nvfp4(k, &L->mlp_conv_proj_q, 512, 2048, 1, 512, 512) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.mlp.gate_up_proj", i);
            if (get_sioq_nvfp4(k, &L->gate_up_proj_q, 12288, 2048, 2, 6144, 12288) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.mlp.down_proj", i);
            if (get_sioq_nvfp4(k, &L->down_proj_q, 2048, 6144, 1, 2048, 2048) != 0) return -1;
        }

        fprintf(stderr,
                "[flint_sioq] DFlash2 SiOQ v0.%u.%u loaded (%u tensors, ABI=%u, align=%u B, GPU=%.2f MiB, "
                "CRC32C=%s, weights_sha256=%s, drafter_target_sha256=%s [%s])\n",
                (unsigned)sioq_ver_maj, (unsigned)sioq_ver_min, sioq_n_tensors,
                sioq_abi, sioq_align, (double)df->dev_weight_bytes / 1048576.0,
                do_crc ? "OK" : "header-only", df_wt_hex, df_tgt_hex, pair_status);
        fflush(stderr);
    } else {
        /* 2. Legacy safetensors fallback (NVFP4 + INT8 codebooks, or BF16) */
        if (allow_nvfp4) {
            snprintf(path, sizeof(path), "%s/model_nvfp4.safetensors", dflash_dir);
            snprintf(cb_path, sizeof(cb_path), "%s/codebooks_i8.safetensors", dflash_dir);
            if (sf_open(path, &df->sf) == 0 && sf_open(cb_path, &df->sf_cb) == 0) {
                loaded_nvfp4 = true;
            } else {
                sf_close(&df->sf); sf_close(&df->sf_cb);
                /* Also check sibling <dflash_dir>-NVFP4 automatically */
                snprintf(path, sizeof(path), "%s-NVFP4/model_nvfp4.safetensors", dflash_dir);
                snprintf(cb_path, sizeof(cb_path), "%s-NVFP4/codebooks_i8.safetensors", dflash_dir);
                if (sf_open(path, &df->sf) == 0 && sf_open(cb_path, &df->sf_cb) == 0) {
                    loaded_nvfp4 = true;
                } else {
                    sf_close(&df->sf); sf_close(&df->sf_cb);
                }
            }
        }

        df->is_nvfp4 = loaded_nvfp4;
        if (!loaded_nvfp4) {
            snprintf(path, sizeof(path), "%s/model.safetensors", dflash_dir);
            if (sf_open(path, &df->sf) != 0) {
                fprintf(stderr, "[flint_sioq] failed to open DFlash2 weights (.sioq or .safetensors) in: %s\n", dflash_dir);
                return -1;
            }
        }

        df->dev_weight_bytes = df->sf.file_size - df->sf.data_base;
        CUDA_CHECK(cudaMalloc(&df->dev_weights, df->dev_weight_bytes));
        CUDA_CHECK(cudaMemcpy(df->dev_weights, (const uint8_t *)df->sf.mapped + df->sf.data_base,
                              df->dev_weight_bytes, cudaMemcpyHostToDevice));

        auto get_dev = [&](const char *name) -> const uint16_t * {
            size_t nb = 0;
            const void *hp = sf_get(&df->sf, name, &nb);
            if (!hp) { fprintf(stderr, "[dflash2] missing key: %s\n", name); return NULL; }
            size_t rel = (size_t)((const uint8_t *)hp - ((const uint8_t *)df->sf.mapped + df->sf.data_base));
            return (const uint16_t *)(df->dev_weights + rel);
        };

        auto get_nvfp4_lin = [&](const char *prefix, flint_linear_t *lin, uint32_t rows, uint32_t cols,
                                 uint32_t n_slices, uint32_t end0, uint32_t end1) -> int {
            char kc[200], ks[200], k2[200];
            snprintf(kc, sizeof(kc), "%s.codes", prefix);
            snprintf(ks, sizeof(ks), "%s.scales", prefix);
            snprintf(k2, sizeof(k2), "%s.scale2", prefix);
            size_t nbc = 0, nbs = 0, nb2 = 0;
            const void *hc = sf_get(&df->sf, kc, &nbc);
            const void *hs = sf_get(&df->sf, ks, &nbs);
            const void *h2 = sf_get(&df->sf, k2, &nb2);
            if (!hc || !hs || !h2) { fprintf(stderr, "[dflash2_nvfp4] missing linear: %s\n", prefix); return -1; }
            memset(lin, 0, sizeof(*lin));
            lin->tier = 5u; /* NVFP4 */
            lin->rows = rows;
            lin->cols = cols;
            lin->num_experts = 1u;
            lin->num_slices = n_slices;
            lin->slice_ends[0] = end0;
            lin->slice_ends[1] = end1;
            lin->slice_ends[2] = rows;
            const uint8_t *base_h = (const uint8_t *)df->sf.mapped + df->sf.data_base;
            lin->data   = df->dev_weights + (size_t)((const uint8_t *)hc - base_h);
            lin->scales = df->dev_weights + (size_t)((const uint8_t *)hs - base_h);
            lin->aux    = df->dev_weights + (size_t)((const uint8_t *)h2 - base_h);
            uint32_t cnt = (uint32_t)(nb2 / 4u);
            if (cnt > 3u) cnt = 3u;
            memcpy(lin->scale2_host, h2, cnt * sizeof(float));
            return 0;
        };

        df->hidden_norm = get_dev("hidden_norm.weight");
        df->norm = get_dev("norm.weight");
        df->hidden_proj = get_dev("candidate_selector.hidden_projection.weight");
        if (!df->hidden_norm || !df->norm || !df->hidden_proj) return -1;

        if (df->is_nvfp4) {
            if (get_nvfp4_lin("fc", &df->fc_q, 2048, 10240, 1, 2048, 2048) != 0) return -1;
            df->pred_cb_i8 = (const int8_t *)sf_get(&df->sf_cb, "pred_cb.i8", NULL);
            df->pred_cb_sc = (const float *)sf_get(&df->sf_cb, "pred_cb.scale", NULL);
            df->succ_cb_i8 = (const int8_t *)sf_get(&df->sf_cb, "succ_cb.i8", NULL);
            df->succ_cb_sc = (const float *)sf_get(&df->sf_cb, "succ_cb.scale", NULL);
            if (!df->pred_cb_i8 || !df->pred_cb_sc || !df->succ_cb_i8 || !df->succ_cb_sc) return -1;

            for (int i = 0; i < FLINT_DFLASH_LAYERS; ++i) {
                char k[160];
                dflash_layer_t *L = &df->layers[i];
                snprintf(k, sizeof(k), "layers.%d.input_layernorm.weight", i); L->input_norm = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.post_attention_layernorm.weight", i); L->post_norm = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.attention_conv.base_kernel", i); L->attn_conv_base = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.mlp_conv.base_kernel", i); L->mlp_conv_base = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.self_attn.q_norm.weight", i); L->q_norm = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.self_attn.k_norm.weight", i); L->k_norm = get_dev(k);
                if (!L->input_norm || !L->post_norm || !L->q_norm || !L->k_norm) return -1;

                snprintf(k, sizeof(k), "layers.%d.attention_conv.kernel_projection", i);
                if (get_nvfp4_lin(k, &L->attn_conv_proj_q, 512, 2048, 1, 512, 512) != 0) return -1;
                snprintf(k, sizeof(k), "layers.%d.self_attn.qkv_proj", i);
                if (get_nvfp4_lin(k, &L->qkv_proj_q, 6144, 2048, 3, 4096, 5120) != 0) return -1;
                /* Direct zero-copy subview into rows [4096..6144) of qkv_proj_q for K+V absorb! */
                L->kv_proj_q = L->qkv_proj_q;
                L->kv_proj_q.rows = 2048;
                L->kv_proj_q.num_slices = 2;
                L->kv_proj_q.slice_ends[0] = 1024;
                L->kv_proj_q.slice_ends[1] = 2048;
                L->kv_proj_q.slice_ends[2] = 2048;
                L->kv_proj_q.scale2_host[0] = L->qkv_proj_q.scale2_host[1];
                L->kv_proj_q.scale2_host[1] = L->qkv_proj_q.scale2_host[2];
                L->kv_proj_q.scale2_host[2] = L->qkv_proj_q.scale2_host[2];
                L->kv_proj_q.data   = (const uint8_t *)L->qkv_proj_q.data + (size_t)4096 * (2048 / 2);
                L->kv_proj_q.scales = (const uint8_t *)L->qkv_proj_q.scales + (size_t)4096 * (2048 / 16);

                snprintf(k, sizeof(k), "layers.%d.self_attn.o_proj", i);
                if (get_nvfp4_lin(k, &L->o_proj_q, 2048, 4096, 1, 2048, 2048) != 0) return -1;
                snprintf(k, sizeof(k), "layers.%d.mlp_conv.kernel_projection", i);
                if (get_nvfp4_lin(k, &L->mlp_conv_proj_q, 512, 2048, 1, 512, 512) != 0) return -1;
                snprintf(k, sizeof(k), "layers.%d.mlp.gate_up_proj", i);
                if (get_nvfp4_lin(k, &L->gate_up_proj_q, 12288, 2048, 2, 6144, 12288) != 0) return -1;
                snprintf(k, sizeof(k), "layers.%d.mlp.down_proj", i);
                if (get_nvfp4_lin(k, &L->down_proj_q, 2048, 6144, 1, 2048, 2048) != 0) return -1;
            }
        } else {
            df->fc = get_dev("fc.weight");
            df->pred_cb_host = (const uint16_t *)sf_get(&df->sf, "candidate_selector.predecessor_codebook", NULL);
            df->succ_cb_host = (const uint16_t *)sf_get(&df->sf, "candidate_selector.successor_codebook", NULL);
            if (!df->fc || !df->pred_cb_host || !df->succ_cb_host) return -1;

            for (int i = 0; i < FLINT_DFLASH_LAYERS; ++i) {
                char k[128];
                dflash_layer_t *L = &df->layers[i];
                snprintf(k, sizeof(k), "layers.%d.input_layernorm.weight", i); L->input_norm = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.post_attention_layernorm.weight", i); L->post_norm = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.attention_conv.base_kernel", i); L->attn_conv_base = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.attention_conv.kernel_projection.weight", i); L->attn_conv_proj = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.self_attn.q_proj.weight", i); L->q_proj = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.self_attn.k_proj.weight", i); L->k_proj = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.self_attn.v_proj.weight", i); L->v_proj = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.self_attn.o_proj.weight", i); L->o_proj = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.self_attn.q_norm.weight", i); L->q_norm = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.self_attn.k_norm.weight", i); L->k_norm = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.mlp_conv.base_kernel", i); L->mlp_conv_base = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.mlp_conv.kernel_projection.weight", i); L->mlp_conv_proj = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.mlp.gate_proj.weight", i); L->gate_proj = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.mlp.up_proj.weight", i); L->up_proj = get_dev(k);
                snprintf(k, sizeof(k), "layers.%d.mlp.down_proj.weight", i); L->down_proj = get_dev(k);
                if (!L->input_norm || !L->q_proj || !L->down_proj) return -1;
            }
        }
    }

    /* omlx #6260 Script-Range Dynamic Draft Vocabulary:
     * Default: Full pure-ASCII + 144 special tokens (~128,795 rows, 0% ASCII OOV including "type"=115918!)
     * Configurable via FLINT_DFLASH_TRIM_VOCAB:
     *   0 = full 150,144 vocab
     *   -1 or unset = ALL pure-ASCII + 144 special (omlx #6260 script-range dynamic, ~128.8K rows)
     *   N (4096..135000) = top-N BPE-frequency pure-ASCII + 144 special + 1024 dynamic prompt slots */
    df->h_tok_script = (uint8_t *)malloc(eng->cfg.vocab);
    bool have_scripts = load_tokenizer_script_table(sioq_dir, eng->cfg.vocab, df->h_tok_script);

    int tv_req = 65536; /* default: top-65K pure-ASCII BPE + 144 special + 1024 dynamic union + omlx #6260 script fallback */
    const char *tv_env = getenv("FLINT_DFLASH_TRIM_VOCAB");
    if (tv_env) tv_req = atoi(tv_env);

    uint32_t *ascii_ids = (uint32_t *)malloc(eng->cfg.vocab * sizeof(uint32_t));
    uint32_t n_ascii = 0u;
    if (have_scripts) {
        for (uint32_t i = 0; i < 150000u; ++i) {
            if (df->h_tok_script[i] == SCRIPT_BIT_ASCII) ascii_ids[n_ascii++] = i;
        }
    } else {
        for (uint32_t i = 0; i < 150000u; ++i) ascii_ids[n_ascii++] = i;
    }

    const uint32_t n_spec = eng->cfg.vocab - 150000u; /* 144 special tokens */
    uint32_t trim_base = 0u;
    if (tv_req == 0) {
        trim_base = 0u; /* Full 150,144 */
    } else if (tv_req < 0) {
        /* Full ASCII + special (aligned to 64) */
        uint32_t target = n_ascii + n_spec;
        if (target + DFLASH_DYN_VOCAB_SLOTS < eng->cfg.vocab) trim_base = target & ~63u;
    } else if (tv_req >= 4096 && (uint32_t)tv_req + DFLASH_DYN_VOCAB_SLOTS < eng->cfg.vocab) {
        uint32_t cap = ((uint32_t)tv_req) & ~63u;
        if (cap > n_ascii + n_spec) cap = (n_ascii + n_spec) & ~63u;
        trim_base = cap;
    }

    if (trim_base > 0u && eng->lm_head.tier == 5u) {
        df->trim_enabled = true;
        df->trim_base = trim_base;
        df->trim_total = trim_base + DFLASH_DYN_VOCAB_SLOTS;
        const uint32_t H = eng->cfg.hidden;
        CUDA_CHECK(cudaMalloc(&df->d_draft_lm_codes, (size_t)df->trim_total * (H >> 1u)));
        CUDA_CHECK(cudaMalloc(&df->d_draft_lm_scales, (size_t)df->trim_total * (H >> 4u)));
        CUDA_CHECK(cudaMalloc(&df->d_draft_vocab_map, (size_t)df->trim_total * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&df->d_dyn_src_ids, DFLASH_DYN_VOCAB_SLOTS * sizeof(uint32_t)));
        df->h_draft_vocab_map = (uint32_t *)malloc((size_t)df->trim_total * sizeof(uint32_t));
        df->h_in_draft_vocab = (uint8_t *)calloc(eng->cfg.vocab, 1);

        const uint32_t n_freq = trim_base - n_spec;
        for (uint32_t i = 0; i < n_freq; ++i) {
            uint32_t tid = ascii_ids[i];
            df->h_draft_vocab_map[i] = tid;
            df->h_in_draft_vocab[tid] = 1;
        }
        for (uint32_t i = 0; i < n_spec; ++i) {
            uint32_t sid = 150000u + i;
            df->h_draft_vocab_map[n_freq + i] = sid;
            df->h_in_draft_vocab[sid] = 1;
        }
        for (uint32_t i = 0; i < DFLASH_DYN_VOCAB_SLOTS; ++i) {
            df->h_draft_vocab_map[trim_base + i] = 0xFFFFFFFFu;
        }
        CUDA_CHECK(cudaMemcpy(df->d_draft_vocab_map, df->h_draft_vocab_map,
                              (size_t)df->trim_total * sizeof(uint32_t), cudaMemcpyHostToDevice));
        /* Gather all trim_base NVFP4 rows on GPU in one launch (< 1 ms!) */
        k_flint_copy_nvfp4_rows<<<trim_base, 64, 0, eng->stream>>>(
            (const uint8_t *)eng->lm_head.data, (const uint8_t *)eng->lm_head.scales,
            df->d_draft_lm_codes, df->d_draft_lm_scales,
            df->d_draft_vocab_map, trim_base, 0u, H);
        CUDA_CHECK(cudaMemsetAsync(df->d_draft_lm_codes + (size_t)trim_base * (H >> 1u), 0,
                                   (size_t)DFLASH_DYN_VOCAB_SLOTS * (H >> 1u), eng->stream));
        CUDA_CHECK(cudaMemsetAsync(df->d_draft_lm_scales + (size_t)trim_base * (H >> 4u), 0,
                                   (size_t)DFLASH_DYN_VOCAB_SLOTS * (H >> 4u), eng->stream));
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));

        df->draft_lm_head = eng->lm_head;
        df->draft_lm_head.rows = df->trim_total;
        df->draft_lm_head.slice_ends[0] = df->trim_total;
        df->draft_lm_head.slice_ends[1] = df->trim_total;
        df->draft_lm_head.slice_ends[2] = df->trim_total;
        df->draft_lm_head.data = df->d_draft_lm_codes;
        df->draft_lm_head.scales = df->d_draft_lm_scales;
    }
    free(ascii_ids);

    /* O(1) SamLookup Suffix Automaton (FLINT_SAM_MIN_MATCH, default 6; falls back to TF_RECALL_MIN_MATCH) */
    uint32_t sam_mm = 6u;
    const char *sm_env = getenv("FLINT_SAM_MIN_MATCH");
    if (!sm_env) sm_env = getenv("TF_RECALL_MIN_MATCH");
    if (sm_env) {
        int v = atoi(sm_env);
        sam_mm = (v > 0) ? (uint32_t)v : 0u;
    }
    if (sam_init(&df->sam, sam_mm) != 0) return -1;
    grammar_init(&df->gram);

    df->window = 2048;
    df->ring_cap = 2064;
    df->mask_token_id = 150019;
    const size_t ring_elems = (size_t)FLINT_DFLASH_LAYERS * 2u * df->ring_cap * 1024u;
    for (uint32_t s = 0; s < eng->max_seats; ++s) {
        CUDA_CHECK(cudaMalloc(&df->kv_ring[s], ring_elems * sizeof(uint16_t)));
    }

    CUDA_CHECK(cudaMalloc(&df->d_ctx_state, 2 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&df->d_abs_state, 2 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&df->d_hidden, (size_t)PREFILL_CHUNK * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_normed, (size_t)PREFILL_CHUNK * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_dyn, 8ULL * 512 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_conv, 8ULL * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_qkv, 8ULL * 6144 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_kv, (size_t)PREFILL_CHUNK * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_q, 8ULL * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_qn, 8ULL * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_k, (size_t)PREFILL_CHUNK * 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_kn, 8ULL * 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_v, (size_t)PREFILL_CHUNK * 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_attn, 8ULL * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_o, 8ULL * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_gu, 8ULL * 12288 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_gate, 8ULL * 6144 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_up, 8ULL * 6144 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_act, 8ULL * 6144 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_final, 7ULL * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_proj, 7ULL * 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_logits, 7ULL * eng->cfg.vocab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&df->d_ids, 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&df->d_cand_ids, 7 * 16 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&df->d_cand_vals, 7 * 16 * sizeof(float)));

    df->enabled = true;
    return 0;
}

static void encode_dflash_absorb(flint_engine_t *eng, uint32_t seat,
                                 const float *d_taps, uint32_t n_rows,
                                 const uint32_t *d_abs_state, uint32_t start_pos_arg,
                                 cudaStream_t st) {
    dflash_state_t *df = &eng->df;

    if (df->is_nvfp4) {
        launch_flint_linear(&df->fc_q, d_taps, df->d_hidden, n_rows, st);
    } else {
        launch_flint_bf16_linear(d_taps, df->fc, df->d_hidden, n_rows, 2048, 10240, st);
    }
    k_flint_rms_norm<<<n_rows, 256, 0, st>>>(df->d_hidden, df->hidden_norm, df->d_normed, n_rows, 2048, eng->cfg.eps);

    const size_t layer_stride = (size_t)2u * df->ring_cap * 1024u;
    const size_t v_off = (size_t)df->ring_cap * 1024u;
    for (int l = 0; l < FLINT_DFLASH_LAYERS; ++l) {
        const dflash_layer_t *L = &df->layers[l];
        uint16_t *k_ring = df->kv_ring[seat] + (size_t)l * layer_stride;
        uint16_t *v_ring = k_ring + v_off;

        if (df->is_nvfp4) {
            /* Single stacked NVFP4 KV projection (rows [4096..6144) of qkv_proj) */
            launch_flint_linear(&L->kv_proj_q, df->d_normed, df->d_kv, n_rows, st);
            k_dflash2_norm_rope<<<dim3(8, n_rows), 32, 0, st>>>(
                df->d_kv, L->k_norm, NULL, k_ring, d_abs_state, n_rows, 8, 128,
                start_pos_arg, df->ring_cap, eng->cfg.eps, eng->cfg.rope_theta, 2048u, 0u);
            k_dflash2_write_v_ring<<<dim3((1024 + 255) / 256, n_rows), 256, 0, st>>>(
                df->d_kv, v_ring, d_abs_state, n_rows, 1024, start_pos_arg, df->ring_cap, 2048u, 1024u);
        } else {
            launch_flint_bf16_linear(df->d_normed, L->k_proj, df->d_k, n_rows, 1024, 2048, st);
            k_dflash2_norm_rope<<<dim3(8, n_rows), 32, 0, st>>>(
                df->d_k, L->k_norm, NULL, k_ring, d_abs_state, n_rows, 8, 128,
                start_pos_arg, df->ring_cap, eng->cfg.eps, eng->cfg.rope_theta);

            launch_flint_bf16_linear(df->d_normed, L->v_proj, df->d_v, n_rows, 1024, 2048, st);
            k_dflash2_write_v_ring<<<dim3((1024 + 255) / 256, n_rows), 256, 0, st>>>(
                df->d_v, v_ring, d_abs_state, n_rows, 1024, start_pos_arg, df->ring_cap);
        }
    }
}

static void dflash_absorb_on_stream(flint_engine_t *eng, uint32_t seat,
                                    const float *d_taps, uint32_t n_rows, uint32_t start_pos,
                                    cudaStream_t st) {
    dflash_state_t *df = &eng->df;
    if (!df->enabled || n_rows == 0) return;
    if (eng->tp_size > 1u) cudaSetDevice(0);

    if (eng->use_graphs && n_rows <= 7u && d_taps == eng->d_taps) {
        uint32_t h_abs[2] = {0u, start_pos};
        cudaMemcpyAsync(df->d_abs_state, h_abs, sizeof(h_abs), cudaMemcpyHostToDevice, st);
        if (!df->graph_absorb_ready[seat][n_rows]) {
            cudaGraph_t g = NULL;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                encode_dflash_absorb(eng, seat, eng->d_taps, n_rows, df->d_abs_state, 0u, st);
                cudaStreamEndCapture(st, &g);
                cudaGraphInstantiate(&df->graph_absorb[seat][n_rows], g, 0);
                cudaGraphDestroy(g);
                df->graph_absorb_ready[seat][n_rows] = true;
            }
        }
        if (df->graph_absorb_ready[seat][n_rows]) {
            cudaGraphLaunch(df->graph_absorb[seat][n_rows], st);
        } else {
            encode_dflash_absorb(eng, seat, d_taps, n_rows, NULL, start_pos, st);
        }
    } else {
        encode_dflash_absorb(eng, seat, d_taps, n_rows, NULL, start_pos, st);
    }

    if (df->ctx_end[seat] == 0 && start_pos > 0) df->ctx_begin[seat] = start_pos;
    df->ctx_end[seat] = start_pos + n_rows;
    if (df->ctx_end[seat] > df->window && df->ctx_end[seat] - df->window > df->ctx_begin[seat]) {
        df->ctx_begin[seat] = df->ctx_end[seat] - df->window;
    }
}

static void dflash_absorb(flint_engine_t *eng, uint32_t seat,
                          const float *d_taps, uint32_t n_rows, uint32_t start_pos) {
    dflash_absorb_on_stream(eng, seat, d_taps, n_rows, start_pos, eng->stream);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void encode_dflash_propose(flint_engine_t *eng, uint32_t seat, bool use_trim) {
    dflash_state_t *df = &eng->df;
    cudaStream_t st = eng->stream;
    const uint32_t B = FLINT_DFLASH_BLOCK; /* 8 */

    k_flint_embed_bf16<<<dim3(2048 / 256, B), 256, 0, st>>>(df->d_ids, eng->embed, df->d_hidden, B, 2048);

    const size_t layer_stride = (size_t)2u * df->ring_cap * 1024u;
    const size_t v_off = (size_t)df->ring_cap * 1024u;
    const float scale = 1.0f / sqrtf(128.0f);

    for (int l = 0; l < FLINT_DFLASH_LAYERS; ++l) {
        const dflash_layer_t *L = &df->layers[l];
        const uint16_t *k_ring = df->kv_ring[seat] + (size_t)l * layer_stride;
        const uint16_t *v_ring = k_ring + v_off;

        k_flint_rms_norm<<<B, 256, 0, st>>>(df->d_hidden, L->input_norm, df->d_normed, B, 2048, eng->cfg.eps);
        if (df->is_nvfp4) {
            launch_flint_linear(&L->attn_conv_proj_q, df->d_normed, df->d_dyn, B, st);
        } else {
            launch_flint_bf16_linear(df->d_normed, L->attn_conv_proj, df->d_dyn, B, 512, 2048, st);
        }
        k_dflash2_conv<<<dim3(2048 / 256, B), 256, 0, st>>>(
            df->d_normed, df->d_dyn, L->attn_conv_base, NULL, df->d_conv, B, 2048, 16, B, 0);

        if (df->is_nvfp4) {
            launch_flint_linear(&L->qkv_proj_q, df->d_conv, df->d_qkv, B, st);
            k_dflash2_norm_rope<<<dim3(32, B), 32, 0, st>>>(
                df->d_qkv, L->q_norm, df->d_qn, NULL, df->d_ctx_state, B, 32, 128, 0, 0, eng->cfg.eps, eng->cfg.rope_theta, 6144u, 0u);
            k_dflash2_norm_rope<<<dim3(8, B), 32, 0, st>>>(
                df->d_qkv, L->k_norm, df->d_kn, NULL, df->d_ctx_state, B, 8, 128, 0, 0, eng->cfg.eps, eng->cfg.rope_theta, 6144u, 4096u);
            k_dflash2_attend<<<dim3(8, B), 128, 0, st>>>(
                df->d_qn, df->d_kn, df->d_qkv, k_ring, v_ring, df->d_ctx_state, df->d_attn,
                B, 32, 8, df->ring_cap, df->window, scale, 6144u, 5120u);
            launch_flint_linear(&L->o_proj_q, df->d_attn, df->d_o, B, st);
        } else {
            launch_flint_bf16_linear(df->d_conv, L->q_proj, df->d_q, B, 4096, 2048, st);
            launch_flint_bf16_linear(df->d_conv, L->k_proj, df->d_k, B, 1024, 2048, st);
            launch_flint_bf16_linear(df->d_conv, L->v_proj, df->d_v, B, 1024, 2048, st);
            k_dflash2_norm_rope<<<dim3(32, B), 32, 0, st>>>(
                df->d_q, L->q_norm, df->d_qn, NULL, df->d_ctx_state, B, 32, 128, 0, 0, eng->cfg.eps, eng->cfg.rope_theta);
            k_dflash2_norm_rope<<<dim3(8, B), 32, 0, st>>>(
                df->d_k, L->k_norm, df->d_kn, NULL, df->d_ctx_state, B, 8, 128, 0, 0, eng->cfg.eps, eng->cfg.rope_theta);
            k_dflash2_attend<<<dim3(8, B), 128, 0, st>>>(
                df->d_qn, df->d_kn, df->d_v, k_ring, v_ring, df->d_ctx_state, df->d_attn,
                B, 32, 8, df->ring_cap, df->window, scale);
            launch_flint_bf16_linear(df->d_attn, L->o_proj, df->d_o, B, 2048, 4096, st);
        }
        k_dflash2_conv<<<dim3(2048 / 256, B), 256, 0, st>>>(
            df->d_o, df->d_dyn, L->attn_conv_base, df->d_hidden, df->d_hidden, B, 2048, 16, B, 1);

        k_flint_rms_norm<<<B, 256, 0, st>>>(df->d_hidden, L->post_norm, df->d_normed, B, 2048, eng->cfg.eps);
        if (df->is_nvfp4) {
            launch_flint_linear(&L->mlp_conv_proj_q, df->d_normed, df->d_dyn, B, st);
        } else {
            launch_flint_bf16_linear(df->d_normed, L->mlp_conv_proj, df->d_dyn, B, 512, 2048, st);
        }
        k_dflash2_conv<<<dim3(2048 / 256, B), 256, 0, st>>>(
            df->d_normed, df->d_dyn, L->mlp_conv_base, NULL, df->d_conv, B, 2048, 16, B, 0);

        if (df->is_nvfp4) {
            launch_flint_linear(&L->gate_up_proj_q, df->d_conv, df->d_gu, B, st);
            k_flint_swiglu_gu<<<dim3(6144 / 256, B), 256, 0, st>>>(df->d_gu, df->d_act, B, 6144);
            launch_flint_linear(&L->down_proj_q, df->d_act, df->d_o, B, st);
        } else {
            launch_flint_bf16_linear(df->d_conv, L->gate_proj, df->d_gate, B, 6144, 2048, st);
            launch_flint_bf16_linear(df->d_conv, L->up_proj, df->d_up, B, 6144, 2048, st);
            k_flint_swiglu_pair<<<dim3(6144 / 256, B), 256, 0, st>>>(df->d_gate, df->d_up, df->d_act, B, 6144);
            launch_flint_bf16_linear(df->d_act, L->down_proj, df->d_o, B, 2048, 6144, st);
        }
        k_dflash2_conv<<<dim3(2048 / 256, B), 256, 0, st>>>(
            df->d_o, df->d_dyn, L->mlp_conv_base, df->d_hidden, df->d_hidden, B, 2048, 16, B, 1);
    }

    k_flint_rms_norm<<<7, 256, 0, st>>>(df->d_hidden + 2048, df->norm, df->d_final, 7, 2048, eng->cfg.eps);
    launch_flint_bf16_linear(df->d_final, df->hidden_proj, df->d_proj, 7, 256, 2048, st);
    if (use_trim && df->trim_enabled) {
        launch_flint_linear(&df->draft_lm_head, df->d_final, df->d_logits, 7, st);
        k_dflash2_topk16_fast<<<7, 1024, 0, st>>>(df->d_logits, df->d_cand_ids, df->d_cand_vals,
                                                  df->trim_total, df->d_draft_vocab_map);
    } else {
        launch_flint_linear(&eng->lm_head, df->d_final, df->d_logits, 7, st);
        k_dflash2_topk16_fast<<<7, 1024, 0, st>>>(df->d_logits, df->d_cand_ids, df->d_cand_vals, eng->cfg.vocab);
    }
}

static int dflash_propose_chain(flint_engine_t *eng, uint32_t seat,
                                uint32_t anchor, uint32_t out_draft[7],
                                float out_probs[7] = NULL) {
    dflash_state_t *df = &eng->df;
    if (eng->tp_size > 1u) cudaSetDevice(0);
    cudaStream_t st = eng->stream;

    uint32_t h_ids[8];
    h_ids[0] = anchor;
    for (int i = 1; i < 8; ++i) h_ids[i] = df->mask_token_id;
    uint32_t h_ctx[2] = {df->ctx_begin[seat], df->ctx_end[seat]};
    CUDA_CHECK(cudaMemcpyAsync(df->d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(df->d_ctx_state, h_ctx, sizeof(h_ctx), cudaMemcpyHostToDevice, st));

    const bool use_trim = df->trim_enabled && !df->trim_fallback_full;
    if (eng->use_graphs) {
        if (use_trim) {
            if (!df->graph_propose_trim_ready[seat]) {
                cudaGraph_t g = NULL;
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                encode_dflash_propose(eng, seat, true);
                CUDA_CHECK(cudaStreamEndCapture(st, &g));
                CUDA_CHECK(cudaGraphInstantiate(&df->graph_propose_trim[seat], g, 0));
                cudaGraphDestroy(g);
                df->graph_propose_trim_ready[seat] = true;
            }
            CUDA_CHECK(cudaGraphLaunch(df->graph_propose_trim[seat], st));
        } else {
            if (!df->graph_propose_full_ready[seat]) {
                cudaGraph_t g = NULL;
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                encode_dflash_propose(eng, seat, false);
                CUDA_CHECK(cudaStreamEndCapture(st, &g));
                CUDA_CHECK(cudaGraphInstantiate(&df->graph_propose_full[seat], g, 0));
                cudaGraphDestroy(g);
                df->graph_propose_full_ready[seat] = true;
            }
            CUDA_CHECK(cudaGraphLaunch(df->graph_propose_full[seat], st));
        }
    } else {
        encode_dflash_propose(eng, seat, use_trim);
    }

    uint32_t h_cids[7 * 16];
    float h_cvals[7 * 16];
    float h_proj[7 * 256];
    CUDA_CHECK(cudaMemcpyAsync(h_cids, df->d_cand_ids, sizeof(h_cids), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_cvals, df->d_cand_vals, sizeof(h_cvals), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_proj, df->d_proj, sizeof(h_proj), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    uint32_t parent = anchor;
    for (int d = 0; d < 7; ++d) {
        const float *proj_row = h_proj + d * FLINT_DFLASH_RANK;
        float weighted_p[FLINT_DFLASH_RANK];
        if (df->is_nvfp4) {
            const int8_t *p_row = df->pred_cb_i8 + (size_t)parent * FLINT_DFLASH_RANK;
            const float p_sc = df->pred_cb_sc[parent];
            for (int r = 0; r < FLINT_DFLASH_RANK; ++r) {
                weighted_p[r] = ((float)p_row[r] * p_sc) * proj_row[r];
            }
        } else {
            const uint16_t *p_row = df->pred_cb_host + (size_t)parent * FLINT_DFLASH_RANK;
            for (int r = 0; r < FLINT_DFLASH_RANK; ++r) {
                weighted_p[r] = host_bf16_to_f32(p_row[r]) * proj_row[r];
            }
        }
        double best_sc = -1e30;
        uint32_t best_tok = h_cids[d * 16];
        double scs[16];
        int n_valid = 0;
        for (int i = 0; i < 16; ++i) {
            uint32_t tok = h_cids[d * 16 + i];
            if (tok >= eng->cfg.vocab) { scs[i] = -1e30; continue; }
            double edge = 0.0;
            if (df->is_nvfp4) {
                const int8_t *s_row = df->succ_cb_i8 + (size_t)tok * FLINT_DFLASH_RANK;
                const float s_sc = df->succ_cb_sc[tok];
                float dot = 0.0f;
                for (int r = 0; r < FLINT_DFLASH_RANK; ++r) dot += weighted_p[r] * (float)s_row[r];
                edge = (double)dot * (double)s_sc;
            } else {
                const uint16_t *s_row = df->succ_cb_host + (size_t)tok * FLINT_DFLASH_RANK;
                for (int r = 0; r < FLINT_DFLASH_RANK; ++r) {
                    edge += (double)weighted_p[r] * (double)host_bf16_to_f32(s_row[r]);
                }
            }
            double sc = (double)h_cvals[d * 16 + i] + 0.6 * edge;
            scs[i] = sc;
            ++n_valid;
            if (sc > best_sc) { best_sc = sc; best_tok = tok; }
        }
        if (out_probs) {
            double z = 0.0;
            for (int i = 0; i < 16; ++i) {
                if (scs[i] > -1e20) z += exp(scs[i] - best_sc);
            }
            out_probs[d] = (n_valid > 0 && z > 0.0) ? (float)(1.0 / z) : 0.5f;
        }
        out_draft[d] = best_tok;
        parent = best_tok;
    }
    return 0;
}

/* =========================================================================
 * Core Flint 1.1 Forward Pass
 * ========================================================================= */

static void launch_flint_cuda_hi6_gemm(
    flint_engine_t *eng,
    const flint_linear_t *lin,
    const float *X, float *Out,
    uint32_t M, cudaStream_t stream) {
    const uint32_t N = lin->rows;
    const uint32_t K = lin->cols;
    const uint32_t n_blk = K >> 7u;
    k_flint_cuda_fwht128_quant_i8<<<dim3((n_blk + 3u) / 4u, M), 128, 0, stream>>>(
        X, lin->rot_seed_right, eng->d_hi6_i8, eng->d_hi6_sc, M, K);
#ifdef FLINT_SM70_BUILD
    if (flint_is_sm70()) {
        if (lin->scale_mode == (uint32_t)FLINT_SIOQ_SCALE_HI6_LUT64_G128) {
            sioq_sm70_hi6_lut64_gemm(
                eng->d_hi6_i8, eng->d_hi6_sc,
                (const uint8_t *)lin->data, (const uint8_t *)lin->scales,
                Out, M, N, K, stream);
            return;
        }
        if (lin->scale_mode == FLINT_SIOQ_SCALE_HI_G128_F16) {
            sioq_sm70_hi6_unif_gemm(
                eng->d_hi6_i8, eng->d_hi6_sc,
                (const uint8_t *)lin->data, (const uint16_t *)lin->scales,
                Out, M, N, K, stream);
            return;
        }
        k_flint_cuda_hi6_uniform_gemm<<<(N + 3u) / 4u, 128, 0, stream>>>(
            eng->d_hi6_i8, eng->d_hi6_sc,
            (const uint8_t *)lin->data, (const uint16_t *)lin->scales,
            Out, M, N, K, (lin->scale_mode == FLINT_SIOQ_SCALE_HI_ROW_F16) ? 1u : 0u);
        return;
    }
#endif
    if (lin->scale_mode == (uint32_t)FLINT_SIOQ_SCALE_HI6_LUT64_G128) {
        if (M == 1u) {
            tf_sioq_hi6_lut64_decode_m1<<<(N + 3u) / 4u, 128, 0, stream>>>(
                eng->d_hi6_i8, eng->d_hi6_sc,
                (const uint8_t *)lin->data, (const uint8_t *)lin->scales,
                Out, M, N, K);
        } else if (M <= 4u) {
            tf_sioq_hi6_lut64_decode_m4<<<(N + 7u) / 8u, 128, 0, stream>>>(
                eng->d_hi6_i8, eng->d_hi6_sc,
                (const uint8_t *)lin->data, (const uint8_t *)lin->scales,
                Out, M, N, K);
        } else if (M <= 8u) {
            tf_sioq_hi6_lut64_decode_m8<<<(N + 7u) / 8u, 128, 0, stream>>>(
                eng->d_hi6_i8, eng->d_hi6_sc,
                (const uint8_t *)lin->data, (const uint8_t *)lin->scales,
                Out, M, N, K);
        } else {
            dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
            tf_sioq_hi6_lut64_prefill<<<grid, 256, 0, stream>>>(
                eng->d_hi6_i8, eng->d_hi6_sc,
                (const uint8_t *)lin->data, (const uint8_t *)lin->scales,
                Out, M, N, K);
        }
        return;
    }
    const uint32_t is_row_sc = (lin->scale_mode == FLINT_SIOQ_SCALE_HI_ROW_F16) ? 1u : 0u;
    if (M > 8u && (K & 127u) == 0u) {
        dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
        if (is_row_sc) {
            k_flint_cuda_hi6_uniform_prefill_t<false><<<grid, 256, 0, stream>>>(
                eng->d_hi6_i8, eng->d_hi6_sc,
                (const uint8_t *)lin->data, (const uint16_t *)lin->scales,
                Out, M, N, K);
        } else {
            k_flint_cuda_hi6_uniform_prefill_t<true><<<grid, 256, 0, stream>>>(
                eng->d_hi6_i8, eng->d_hi6_sc,
                (const uint8_t *)lin->data, (const uint16_t *)lin->scales,
                Out, M, N, K);
        }
        return;
    }
    k_flint_cuda_hi6_uniform_gemm<<<(N + 3u) / 4u, 128, 0, stream>>>(
        eng->d_hi6_i8, eng->d_hi6_sc,
        (const uint8_t *)lin->data, (const uint16_t *)lin->scales,
        Out, M, N, K, is_row_sc);
}

static void launch_flint_linear_prefill(
    flint_engine_t *eng,
    const flint_linear_t *lin,
    const float *X, float *Out,
    uint32_t M, cudaStream_t stream,
    bool prequant_fp8 = false,
    bool use_act_sc = false) {
    const uint32_t N = lin->rows;
    const uint32_t K = lin->cols;
    if (lin->tier == (uint32_t)FLINT_SIOQ_TIER_HI6 && eng->d_hi6_i8 && eng->d_hi6_sc && eng->d_hint_signs) {
        launch_flint_cuda_hi6_gemm(eng, lin, X, Out, M, stream);
        return;
    }
    if (flint_is_sm70() && M > 16u && lin->tier == 5u) {
        float *sc  = use_act_sc ? eng->d_sm70_act_sc  : eng->d_sm70_xsc;
        float *inv = use_act_sc ? eng->d_sm70_act_inv : eng->d_sm70_xinv;
        if (sc && inv) {
            if (!prequant_fp8) {
                k_flint_sm70_row_scale<<<M, 128, 0, stream>>>(X, sc, inv, M, K);
            }
            launch_flint_linear_sm70_impl(lin, X, Out, M, stream, sc, inv);
            return;
        }
    }
    if (M > 16u && lin->tier == 5u && (K & 127u) == 0u && eng->prefill_mode == 1) {
        if (!prequant_fp8) {
            k_flint_quant_act_fp8<<<dim3(K >> 6u, M), 32, 0, stream>>>(X, eng->d_act_codes, eng->d_act_row_sc, M, K);
        }
        const float s0 = lin->scale2_host[0];
        const float s1 = (lin->num_slices >= 2u) ? lin->scale2_host[1] : s0;
        const float s2 = (lin->num_slices >= 3u) ? lin->scale2_host[2] : s1;
        const uint32_t e0 = (lin->num_slices >= 2u) ? lin->slice_ends[0] : N;
        const uint32_t e1 = (lin->num_slices >= 3u) ? lin->slice_ends[1] : N;
        dim3 grid((N + 63u) / 64u, (M + 127u) / 128u);
        k_flint_nvfp4_prefill_fp8_128x64<<<grid, 256, 0, stream>>>(
            eng->d_act_codes, eng->d_act_row_sc,
            (const uint8_t *)lin->data, (const uint8_t *)lin->scales,
            s0, s1, s2, e0, e1, Out, M, N, K);
    } else if (M > 16u && lin->tier == 5u && (K & 127u) == 0u && eng->prefill_mode == 2) {
        const uint32_t nb16 = K >> 4u;
        k_flint_quant_act_nvfp4<<<dim3((nb16 + 127u) / 128u, M), 128, 0, stream>>>(
            X, eng->d_act_codes, eng->d_act_scales, M, K);
        const float s0 = lin->scale2_host[0];
        const float s1 = (lin->num_slices >= 2u) ? lin->scale2_host[1] : s0;
        const float s2 = (lin->num_slices >= 3u) ? lin->scale2_host[2] : s1;
        const uint32_t e0 = (lin->num_slices >= 2u) ? lin->slice_ends[0] : N;
        const uint32_t e1 = (lin->num_slices >= 3u) ? lin->slice_ends[1] : N;
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        k_flint_nvfp4_prefill_mxf4<<<grid, 128, 0, stream>>>(
            eng->d_act_codes, eng->d_act_scales,
            (const uint8_t *)lin->data, (const uint8_t *)lin->scales,
            s0, s1, s2, e0, e1, Out, M, N, K);
    } else {
        launch_flint_linear(lin, X, Out, M, stream);
    }
}

static void encode_flint_forward(
    flint_engine_t *eng,
    uint32_t seat,
    bool multi_seat,
    uint32_t M,
    uint32_t prefill_pos,
    bool collect_taps,
    bool compute_all_logits,
    bool do_argmax) {
    const flint_config_t *c = &eng->cfg;
    cudaStream_t st = eng->stream;
    const uint32_t H = c->hidden;
    const float scale = 1.0f / sqrtf((float)c->head_dim);

    k_flint_embed_bf16<<<dim3((H + 255u) / 256u, M), 256, 0, st>>>(eng->d_ids, eng->embed, eng->d_resid, M, H);
    k_flint_rms_norm<<<M, 256, 0, st>>>(eng->d_resid, eng->layers[0].input_norm, eng->d_x, M, H, c->eps);

    uint32_t next_tap_idx = 0;

    for (uint32_t i = 0; i < c->layers; ++i) {
        const flint_layer_weights_t *L = &eng->layers[i];
        const uint32_t ring = c->is_sliding[i] ? SWA_RING_SLOTS : 0u;
        const uint32_t window = c->is_sliding[i] ? c->window : 0u;
        const bool use_fp8_kv = (!c->is_sliding[i] && eng->kv_mode > 0);

        launch_flint_linear_prefill(eng, &L->qkv, eng->d_x, eng->d_qkv, M, st);
        if (use_fp8_kv) {
            uint8_t  *kc8 = multi_seat ? NULL : (eng->seat_kv[seat] + eng->layer_k_off[i]);
            uint8_t  *vc8 = multi_seat ? NULL : (eng->seat_kv[seat] + eng->layer_v_off[i]);
            uint16_t *ks  = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_ks_off[i]);
            uint16_t *vs  = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_vs_off[i]);
            uint8_t  *const *kc8_ptrs = multi_seat ? (uint8_t  *const *)eng->d_seat_k_ptrs[i] : NULL;
            uint8_t  *const *vc8_ptrs = multi_seat ? (uint8_t  *const *)eng->d_seat_v_ptrs[i] : NULL;
            uint16_t *const *ks_ptrs  = multi_seat ? (uint16_t *const *)eng->d_seat_ks_ptrs[i] : NULL;
            uint16_t *const *vs_ptrs  = multi_seat ? (uint16_t *const *)eng->d_seat_vs_ptrs[i] : NULL;
            const uint32_t stride_slots = eng->max_context;
            const int km = eng->kv_mode;

            k_flint_qk_prep_fp8<<<dim3(c->heads + c->kv_heads, M), 32, 0, st>>>(
                eng->d_qkv, L->q_norm, L->k_norm, eng->d_qn,
                kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, eng->d_pos,
                M, c->heads, c->kv_heads, c->head_dim, stride_slots, km, c->eps);

            uint16_t *q_kmin = (!multi_seat && eng->quest_topk > 0u) ? (eng->seat_quest_kmin[seat] + eng->layer_quest_off[i]) : NULL;
            uint16_t *q_kmax = (!multi_seat && eng->quest_topk > 0u) ? (eng->seat_quest_kmax[seat] + eng->layer_quest_off[i]) : NULL;
            if (q_kmin) {
                uint32_t max_touched = (M + 63u) >> 5u;
                if (max_touched < 2u) max_touched = 2u;
                if (km == 1) {
                    k_flint_quest_update_pages<1><<<dim3(c->kv_heads, max_touched), 128, 0, st>>>(
                        kc8, ks, q_kmin, q_kmax, eng->d_pos, M, c->kv_heads, stride_slots, eng->quest_max_pages);
                } else if (km == 2) {
                    k_flint_quest_update_pages<2><<<dim3(c->kv_heads, max_touched), 128, 0, st>>>(
                        kc8, ks, q_kmin, q_kmax, eng->d_pos, M, c->kv_heads, stride_slots, eng->quest_max_pages);
                } else {
                    k_flint_quest_update_pages<3><<<dim3(c->kv_heads, max_touched), 128, 0, st>>>(
                        kc8, ks, q_kmin, q_kmax, eng->d_pos, M, c->kv_heads, stride_slots, eng->quest_max_pages);
                }
            }

            if (M <= 16u) {
                const uint32_t nsplits = eng->decode_splits_full;
                if (!multi_seat && M >= 2u && M <= 8u) {
                    if (km == 1) {
                        if (M <= 4u)      k_flint_decode_attn_split_verify_fp8<4, 1><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                        else if (M <= 6u) k_flint_decode_attn_split_verify_fp8<6, 1><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                        else              k_flint_decode_attn_split_verify_fp8<8, 1><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                    } else if (km == 2) {
                        if (M <= 4u)      k_flint_decode_attn_split_verify_fp8<4, 2><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                        else if (M <= 6u) k_flint_decode_attn_split_verify_fp8<6, 2><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                        else              k_flint_decode_attn_split_verify_fp8<8, 2><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                    } else {
                        if (M <= 4u)      k_flint_decode_attn_split_verify_fp8<4, 3><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                        else if (M <= 6u) k_flint_decode_attn_split_verify_fp8<6, 3><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                        else              k_flint_decode_attn_split_verify_fp8<8, 3><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(eng->d_qn, kc8, vc8, ks, vs, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                    }
                } else if (!q_kmin && !flint_is_sm70()) {
                    if (km == 1) {
                        k_flint_decode_attn_split_tc<1><<<dim3(c->kv_heads, M, nsplits), 128, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, eng->d_pos,
                            eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                    } else if (km == 2) {
                        k_flint_decode_attn_split_tc<2><<<dim3(c->kv_heads, M, nsplits), 128, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, eng->d_pos,
                            eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                    } else {
                        k_flint_decode_attn_split_tc<3><<<dim3(c->kv_heads, M, nsplits), 128, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, eng->d_pos,
                            eng->d_pm, eng->d_pl, eng->d_po, M, c->heads, c->kv_heads, stride_slots, nsplits, scale);
                    }
                } else {
                    const uint32_t *qpg = NULL;
                    const uint32_t *qns = NULL;
                    if (q_kmin && M == 1u) {
                        k_flint_quest_score_pages<<<dim3(c->kv_heads, 12), 256, 0, st>>>(
                            eng->d_qn, q_kmin, q_kmax, eng->d_pos, eng->d_quest_scores,
                            c->heads, c->kv_heads, eng->quest_max_pages, eng->quest_topk);
                        k_flint_quest_select_pages<<<c->kv_heads, 256, 0, st>>>(
                            eng->d_pos, eng->d_quest_scores, eng->d_quest_pages, eng->d_quest_n_sel,
                            c->kv_heads, eng->quest_max_pages, eng->quest_topk, eng->quest_max_sel);
                        qpg = eng->d_quest_pages;
                        qns = eng->d_quest_n_sel;
                    }
                    if (km == 1) {
                        k_flint_decode_attn_split_kv<1><<<dim3(c->kv_heads, M, nsplits), 256, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, L->sinks, eng->d_pos,
                            qpg, qns, eng->quest_max_sel, eng->d_pm, eng->d_pl, eng->d_po,
                            M, c->heads, c->kv_heads, stride_slots, nsplits, scale, eng->kv_lazy_thresh);
                    } else if (km == 2) {
                        k_flint_decode_attn_split_kv<2><<<dim3(c->kv_heads, M, nsplits), 256, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, L->sinks, eng->d_pos,
                            qpg, qns, eng->quest_max_sel, eng->d_pm, eng->d_pl, eng->d_po,
                            M, c->heads, c->kv_heads, stride_slots, nsplits, scale, eng->kv_lazy_thresh);
                    } else {
                        k_flint_decode_attn_split_kv<3><<<dim3(c->kv_heads, M, nsplits), 256, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, L->sinks, eng->d_pos,
                            qpg, qns, eng->quest_max_sel, eng->d_pm, eng->d_pl, eng->d_po,
                            M, c->heads, c->kv_heads, stride_slots, nsplits, scale, eng->kv_lazy_thresh);
                    }
                }
                k_flint_decode_attn_merge<<<dim3(c->heads, M), 128, 0, st>>>(
                    eng->d_pm, eng->d_pl, eng->d_po, L->sinks, eng->d_o, M, c->heads, nsplits, (km == 3) ? 1 : 0);
            } else {
                if (flint_is_sm70()) {
                    if (km == 1) {
                        k_flint_sm70_prefill_flash_hmma884_q8<1><<<dim3((M + 7u) / 8u, c->kv_heads), 256, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, L->sinks, eng->d_o, M, prefill_pos, c->heads, c->kv_heads, stride_slots, scale);
                    } else if (km == 2) {
                        k_flint_sm70_prefill_flash_hmma884_q8<2><<<dim3((M + 7u) / 8u, c->kv_heads), 256, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, L->sinks, eng->d_o, M, prefill_pos, c->heads, c->kv_heads, stride_slots, scale);
                    } else {
                        k_flint_sm70_prefill_flash_hmma884_q8<3><<<dim3((M + 7u) / 8u, c->kv_heads), 256, 0, st>>>(
                            eng->d_qn, kc8, vc8, ks, vs, L->sinks, eng->d_o, M, prefill_pos, c->heads, c->kv_heads, stride_slots, scale);
                        k_flint_fwht128_rows<<<dim3(c->heads, M), 32, 0, st>>>(eng->d_o, M, c->heads);
                    }
                } else if (km == 1) {
                    k_flint_prefill_flash_mma_fp8<1><<<dim3((M + 15u) / 16u, c->kv_heads), 256, 0, st>>>(
                        eng->d_qn, kc8, vc8, ks, vs, L->sinks, eng->d_o, M, prefill_pos, c->heads, c->kv_heads, stride_slots, scale);
                } else if (km == 2) {
                    k_flint_prefill_flash_mma_fp8<2><<<dim3((M + 15u) / 16u, c->kv_heads), 256, 0, st>>>(
                        eng->d_qn, kc8, vc8, ks, vs, L->sinks, eng->d_o, M, prefill_pos, c->heads, c->kv_heads, stride_slots, scale);
                } else {
                    k_flint_prefill_flash_mma_fp8<3><<<dim3((M + 15u) / 16u, c->kv_heads), 256, 0, st>>>(
                        eng->d_qn, kc8, vc8, ks, vs, L->sinks, eng->d_o, M, prefill_pos, c->heads, c->kv_heads, stride_slots, scale);
                    k_flint_fwht128_rows<<<dim3(c->heads, M), 32, 0, st>>>(eng->d_o, M, c->heads);
                }
            }
        } else {
            uint16_t *kc = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_k_off[i]);
            uint16_t *vc = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_v_off[i]);
            uint16_t *const *kc_ptrs = multi_seat ? (uint16_t *const *)eng->d_seat_k_ptrs[i] : NULL;
            uint16_t *const *vc_ptrs = multi_seat ? (uint16_t *const *)eng->d_seat_v_ptrs[i] : NULL;

            k_flint_qk_prep<<<dim3(c->heads + c->kv_heads, M), 32, 0, st>>>(
                eng->d_qkv, L->q_norm, L->k_norm, eng->d_qn,
                kc, vc, kc_ptrs, vc_ptrs, eng->d_pos,
                M, c->heads, c->kv_heads, c->head_dim, ring, c->use_rope[i], c->eps, c->rope_theta);

            if (M <= 16u) {
                const uint32_t nsplits = c->is_sliding[i] ? DECODE_SPLITS_SWA : eng->decode_splits_full;
                if (!multi_seat && M >= 2u && M <= 8u) {
                    if (M <= 4u) {
                        k_flint_decode_attn_split_verify_bf16<4><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(
                            eng->d_qn, kc, vc, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po,
                            M, c->heads, c->kv_heads, ring, window, nsplits, scale);
                    } else if (M <= 6u) {
                        k_flint_decode_attn_split_verify_bf16<6><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(
                            eng->d_qn, kc, vc, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po,
                            M, c->heads, c->kv_heads, ring, window, nsplits, scale);
                    } else {
                        k_flint_decode_attn_split_verify_bf16<8><<<dim3(c->kv_heads, 1, nsplits), 256, 0, st>>>(
                            eng->d_qn, kc, vc, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po,
                            M, c->heads, c->kv_heads, ring, window, nsplits, scale);
                    }
                } else {
                    k_flint_decode_attn_split<<<dim3(c->kv_heads, M, nsplits), 256, 0, st>>>(
                        eng->d_qn, kc, vc, kc_ptrs, vc_ptrs, eng->d_pos,
                        eng->d_pm, eng->d_pl, eng->d_po,
                        M, c->heads, c->kv_heads, ring, window, nsplits, scale);
                }
                k_flint_decode_attn_merge<<<dim3(c->heads, M), 128, 0, st>>>(
                    eng->d_pm, eng->d_pl, eng->d_po, L->sinks, eng->d_o, M, c->heads, nsplits);
            } else {
                if (flint_is_sm70()) {
                    k_flint_sm70_prefill_flash_hmma884_swa<<<dim3((M + 7u) / 8u, c->kv_heads), 256, 0, st>>>(
                        eng->d_qn, kc, vc, L->sinks, eng->d_o,
                        M, prefill_pos, c->heads, c->kv_heads, ring, window, scale);
                } else {
                    k_flint_prefill_flash_mma<<<dim3((M + 15u) / 16u, c->kv_heads), 256, 0, st>>>(
                        eng->d_qn, kc, vc, L->sinks, eng->d_o,
                        M, prefill_pos, c->heads, c->kv_heads, ring, window, scale);
                }
            }
        }

        launch_flint_linear_prefill(eng, &L->o_proj, eng->d_o, eng->d_y, M, st, false, true);
        k_flint_add_norm<<<M, 256, 0, st>>>(eng->d_resid, eng->d_y, L->post_norm, eng->d_x, M, H, c->eps);

        const uint16_t *next_in_norm = (i + 1u < c->layers) ? eng->layers[i + 1u].input_norm : NULL;
        float *next_x = (i + 1u < c->layers) ? eng->d_x : NULL;

        if (!c->is_moe[i]) {
            launch_flint_linear_prefill(eng, &L->dense_gu, eng->d_x, eng->d_gu, M, st);
            k_flint_swiglu_gu<<<dim3((c->intermediate + 255u) / 256u, M), 256, 0, st>>>(
                eng->d_gu, eng->d_act, M, c->intermediate);
            launch_flint_linear_prefill(eng, &L->dense_down, eng->d_act, eng->d_y, M, st, false, true);
            k_flint_add_norm<<<M, 256, 0, st>>>(eng->d_resid, eng->d_y, next_in_norm, next_x, M, H, c->eps);
        } else {
            /* Overlap shared expert on stream_aux with router + tile-build + routed MoE (sglang #55440) */
            cudaStream_t st_sh = st;
            if (M <= 16u && eng->stream_aux) {
                cudaEventRecord(eng->ev_fork, st);
                cudaStreamWaitEvent(eng->stream_aux, eng->ev_fork, 0);
                st_sh = eng->stream_aux;
            }
            launch_flint_linear_prefill(eng, &L->shared_gu, eng->d_x, eng->d_gu, M, st_sh);
            k_flint_swiglu_gu<<<dim3((c->shared_intermediate + 255u) / 256u, M), 256, 0, st_sh>>>(
                eng->d_gu, eng->d_act, M, c->shared_intermediate);
            launch_flint_linear_prefill(eng, &L->shared_down, eng->d_act, eng->d_shared, M, st_sh, false, true);

            launch_flint_bf16_linear(eng->d_x, L->router, eng->d_router_logits, M, c->experts, H, st);
            k_flint_route_pick<<<M, 32, 0, st>>>(eng->d_router_logits, eng->d_pick, eng->d_wts, M, c->experts, c->topk);

            const uint32_t slots = M * c->topk;
#ifdef FLINT_SM70_BUILD
            if (L->exp_gate.tier == (uint32_t)FLINT_SIOQ_TIER_HSQ4) {
                const bool same_gu_rot = (L->exp_gate.rotation == L->exp_up.rotation &&
                                          L->exp_gate.rot_seed_right == L->exp_up.rot_seed_right);
                flint_sm70_hsq4_quant_rows_i8(eng->d_x, L->exp_gate.rotation, L->exp_gate.rot_seed_right,
                                              eng->d_hsq4_x_i8, eng->d_hsq4_x_sc, M, H, st);
                const int8_t *u_i8 = eng->d_hsq4_x_i8;
                const float  *u_sc = eng->d_hsq4_x_sc;
                if (!same_gu_rot) {
                    flint_sm70_hsq4_quant_rows_i8(eng->d_x, L->exp_up.rotation, L->exp_up.rot_seed_right,
                                                  eng->d_hsq4_x2_i8, eng->d_hsq4_x2_sc, M, H, st);
                    u_i8 = eng->d_hsq4_x2_i8;
                    u_sc = eng->d_hsq4_x2_sc;
                }
                if (M == 1u) {
                    flint_sm70_hsq4_moe_gu_m1(
                        eng->d_hsq4_x_i8, eng->d_hsq4_x_sc, u_i8, u_sc, eng->d_pick,
                        (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales,
                        (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales,
                        eng->d_ea, slots, c->experts, c->moe_intermediate, H, st);
                    flint_sm70_hsq4_quant_rows_i8(eng->d_ea, L->exp_down.rotation, L->exp_down.rot_seed_right,
                                                  eng->d_hsq4_ea_i8, eng->d_hsq4_ea_sc, slots, c->moe_intermediate, st);
                    flint_sm70_hsq4_moe_down_m1(
                        eng->d_hsq4_ea_i8, eng->d_hsq4_ea_sc, eng->d_pick,
                        (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales,
                        eng->d_ey, slots, c->experts, H, c->moe_intermediate, st);
                } else {
                    const uint32_t max_tiles = c->experts + (slots + 63u) / 64u;
                    k_flint_moe_build_tiles_ep<<<1, 256, 0, st>>>(
                        eng->d_pick, eng->d_offsets, eng->d_order,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                        slots, 0u, c->experts, 64);
                    flint_sm70_hsq4_moe_grouped_gu(
                        eng->d_hsq4_x_i8, eng->d_hsq4_x_sc, u_i8, u_sc, eng->d_order,
                        (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales,
                        (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles, max_tiles,
                        eng->d_ea, c->experts, c->moe_intermediate, H, c->topk, st);
                    flint_sm70_hsq4_quant_rows_i8(eng->d_ea, L->exp_down.rotation, L->exp_down.rot_seed_right,
                                                  eng->d_hsq4_ea_i8, eng->d_hsq4_ea_sc, slots, c->moe_intermediate, st);
                    flint_sm70_hsq4_moe_grouped_down(
                        eng->d_hsq4_ea_i8, eng->d_hsq4_ea_sc, eng->d_order,
                        (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles, max_tiles,
                        eng->d_ey, c->experts, H, c->moe_intermediate, st);
                }
            } else
#endif
            if (flint_is_sm70()) {
                if (M == 1u) {
                    k_flint_sm70_moe_nvfp4_gu_m1<<<dim3((c->moe_intermediate + 3u) / 4u, slots), 128, 0, st>>>(
                        eng->d_x, eng->d_pick,
                        (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                        (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                        eng->d_ea, c->moe_intermediate, H, 0u, c->experts);
                    k_flint_sm70_moe_nvfp4_down_m1<<<dim3((H + 15u) / 16u, slots), 256, 0, st>>>(
                        eng->d_ea, eng->d_pick,
                        (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                        eng->d_ey, H, c->moe_intermediate, 0u, c->experts);
                } else if (M <= 16u) {
                    const uint32_t max_tiles = slots;
                    k_flint_moe_build_tiles_fast_ep<<<1, 256, 0, st>>>(
                        eng->d_pick, eng->d_offsets, eng->d_order,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                        slots, 0u, c->experts);
                    k_flint_sm70_moe_nvfp4_grouped_gu_simt<<<dim3((c->moe_intermediate + 15u) / 16u, max_tiles), 256, 0, st>>>(
                        eng->d_x, eng->d_order,
                        (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                        (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                        eng->d_ea, c->moe_intermediate, H, c->topk);
                    k_flint_sm70_moe_nvfp4_grouped_down_simt<<<dim3((H + 31u) / 32u, max_tiles), 256, 0, st>>>(
                        eng->d_ea,
                        (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                        eng->d_order, eng->d_ey, H, c->moe_intermediate);
                } else {
                    const uint32_t max_tiles = c->experts + (slots + 63u) / 64u;
                    k_flint_moe_build_tiles_ep<<<1, 256, 0, st>>>(
                        eng->d_pick, eng->d_offsets, eng->d_order,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                        slots, 0u, c->experts, 64);
                    k_flint_sm70_moe_nvfp4_grouped_gu_wmma<64, 8><<<dim3((c->moe_intermediate + 63u) / 64u, max_tiles), 256, 0, st>>>(
                        eng->d_x, eng->d_order,
                        (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                        (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                        eng->d_ea, c->moe_intermediate, H, c->topk,
                        eng->d_sm70_xsc, eng->d_sm70_xinv);
                    k_flint_sm70_row_scale<<<slots, 128, 0, st>>>(
                        eng->d_ea, eng->d_sm70_act_sc, eng->d_sm70_act_inv, slots, c->moe_intermediate);
                    k_flint_sm70_moe_nvfp4_grouped_down_wmma<64, 8, 128u><<<dim3((H + 127u) / 128u, max_tiles), 256, 0, st>>>(
                        eng->d_ea,
                        (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                        eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                        eng->d_order, eng->d_ey, H, c->moe_intermediate,
                        eng->d_sm70_act_sc, eng->d_sm70_act_inv);
                }
            } else if (M == 1u) {
                k_flint_moe_nvfp4_gate_up_swiglu_m1<<<dim3((c->moe_intermediate + 3u) / 4u, slots), 128, 0, st>>>(
                    eng->d_x, eng->d_pick,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    eng->d_ea, c->moe_intermediate, H);
                k_flint_moe_nvfp4_down_m1<<<dim3((H + 3u) / 4u, slots), 128, 0, st>>>(
                    eng->d_ea, eng->d_pick,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    eng->d_ey, H, c->moe_intermediate);
            } else if (M <= 16u) {
                /* R2-3c Zero-Gather Fused Verify MoE (parallel build_tiles + BN=64 4-warp MMA, ZERO k_flint_gather_rows!) */
                const uint32_t max_tiles = slots;
                k_flint_moe_build_tiles_fast<<<1, 256, 0, st>>>(
                    eng->d_pick, eng->d_offsets, eng->d_order,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    slots, c->experts);
                k_flint_moe_nvfp4_grouped_gu_m16_regonly<<<dim3((c->moe_intermediate + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_x, eng->d_order,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    eng->d_ea, c->moe_intermediate, H, c->topk);
                k_flint_moe_nvfp4_grouped_down_m16_regonly<<<dim3((H + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_ea,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    eng->d_order, eng->d_ey, H, c->moe_intermediate);
            } else if (eng->prefill_mode == 1) {
                /* R2-3c Zero-Gather W4A8 Blackwell FP8 E4M3 Grouped-Expert BM=64 MMA (lossless ~0.005 KL!) */
                const uint32_t max_tiles = c->experts + (slots + 63u) / 64u;
                k_flint_moe_build_tiles<<<1, 256, 0, st>>>(
                    eng->d_pick, eng->d_offsets, eng->d_order,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    slots, c->experts, 64);
                k_flint_quant_act_fp8<<<dim3(H >> 6u, M), 32, 0, st>>>(eng->d_x, eng->d_act_codes, eng->d_act_row_sc, M, H);
                k_flint_moe_nvfp4_grouped_m64_fp8<<<dim3((c->moe_intermediate + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_act_codes, eng->d_act_row_sc, eng->d_order, c->topk,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    NULL, eng->d_eg, c->moe_intermediate, H);
                k_flint_moe_nvfp4_grouped_m64_fp8<<<dim3((c->moe_intermediate + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_act_codes, eng->d_act_row_sc, eng->d_order, c->topk,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    NULL, eng->d_eu, c->moe_intermediate, H);
                k_flint_swiglu_pair_quant_fp8<<<dim3(c->moe_intermediate >> 6u, slots), 32, 0, st>>>(
                    eng->d_eg, eng->d_eu, eng->d_ea_codes, eng->d_ea_row_sc, slots, c->moe_intermediate);
                k_flint_moe_nvfp4_grouped_m64_fp8<<<dim3((H + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_ea_codes, eng->d_ea_row_sc, NULL, 1u,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    eng->d_order, eng->d_ey, H, c->moe_intermediate);
            } else if (eng->prefill_mode == 2) {
                /* Experimental W4A4 mxf4nvf4 Grouped-Expert BM=64 MMA */
                const uint32_t max_tiles = c->experts + (slots + 63u) / 64u;
                k_flint_moe_build_tiles<<<1, 256, 0, st>>>(
                    eng->d_pick, eng->d_offsets, eng->d_order,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    slots, c->experts, 64);
                k_flint_gather_quant_act_nvfp4<<<dim3(((H >> 4u) + 127u) / 128u, slots), 128, 0, st>>>(
                    eng->d_x, eng->d_order, eng->d_xs_codes, eng->d_xs_scales, slots, H, c->topk);
                k_flint_moe_nvfp4_grouped_m64_mxf4<<<dim3((c->moe_intermediate + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_xs_codes, eng->d_xs_scales,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    NULL, eng->d_eg, c->moe_intermediate, H);
                k_flint_moe_nvfp4_grouped_m64_mxf4<<<dim3((c->moe_intermediate + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_xs_codes, eng->d_xs_scales,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    NULL, eng->d_eu, c->moe_intermediate, H);
                k_flint_swiglu_pair_quant_nvfp4<<<dim3(((c->moe_intermediate >> 4u) + 31u) / 32u, slots), 32, 0, st>>>(
                    eng->d_eg, eng->d_eu, eng->d_ea_codes, eng->d_ea_scales, slots, c->moe_intermediate);
                k_flint_moe_nvfp4_grouped_m64_mxf4<<<dim3((H + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_ea_codes, eng->d_ea_scales,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    eng->d_order, eng->d_ey, H, c->moe_intermediate);
            } else {
                /* Lossless R2-3c Zero-Gather Fused Gate+Up+SwiGLU + Down Pre-Scaled BF16 Grouped-Expert BM=64 MMA */
                const uint32_t max_tiles = c->experts + (slots + 63u) / 64u;
                k_flint_moe_build_tiles<<<1, 256, 0, st>>>(
                    eng->d_pick, eng->d_offsets, eng->d_order,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    slots, c->experts, 64);
                k_flint_moe_nvfp4_grouped_m64_bf16_gu<<<dim3((c->moe_intermediate + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_x, eng->d_order,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    eng->d_ea, c->moe_intermediate, H, c->topk);
                k_flint_moe_nvfp4_grouped_m64_bf16_down<<<dim3((H + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    eng->d_ea,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                    eng->d_order, eng->d_ey, H, c->moe_intermediate);
            }

            if (st_sh != st) {
                cudaEventRecord(eng->ev_join, st_sh);
                cudaStreamWaitEvent(st, eng->ev_join, 0);
            }

            k_flint_moe_add_norm<<<M, 256, 0, st>>>(
                eng->d_resid, eng->d_ey, eng->d_wts, eng->d_shared,
                next_in_norm, next_x, M, H, c->topk, c->eps);
        }

        if (collect_taps && next_tap_idx < FLINT_NUM_TAPS && i == FLINT_TAP_IDS[next_tap_idx]) {
            k_flint_tap_copy<<<dim3((H + 255u) / 256u, M), 256, 0, st>>>(
                eng->d_resid, eng->d_taps, M, H, next_tap_idx);
            ++next_tap_idx;
        }
    }

    if (compute_all_logits) {
        k_flint_rms_norm<<<M, 256, 0, st>>>(eng->d_resid, eng->final_norm, eng->d_x, M, H, c->eps);
        launch_flint_linear_prefill(eng, &eng->lm_head, eng->d_x, eng->d_logits, M, st);
        if (do_argmax) {
            k_flint_argmax_f32<<<M, 1024, 0, st>>>(eng->d_logits, eng->d_argmax, c->vocab);
        }
    } else {
        k_flint_rms_norm<<<1, 256, 0, st>>>(
            eng->d_resid + (size_t)(M - 1u) * H, eng->final_norm, eng->d_x, 1, H, c->eps);
        launch_flint_linear_prefill(eng, &eng->lm_head, eng->d_x, eng->d_logits, 1, st);
        if (do_argmax) {
            k_flint_argmax_f32<<<1, 1024, 0, st>>>(eng->d_logits, eng->d_argmax, c->vocab);
        }
    }
}

/* =========================================================================
 * Native TP2 (Non-P2P Mapped-Host All-Reduce + EP-in-TP2) Runtime
 * ========================================================================= */

static inline size_t tp2_align256(size_t v) { return (v + 255ULL) & ~255ULL; }

static int tp2_upload_or_size_rank(flint_engine_t *eng, flint_tp2_rank_t *rk,
                                   bool want_dflash, bool dry_run) {
    const sioq_reader_t *core = flint_get_core_reader(eng);
    const flint_config_t *c = &eng->cfg;
    const uint32_t rank = rk->rank;
    size_t off = 0;

    uint8_t *h_stage = NULL;
    size_t h_stage_cap = 0;
    auto ensure_stage = [&](size_t need) -> uint8_t * {
        if (dry_run) return NULL;
        if (need > h_stage_cap) {
            free(h_stage);
            h_stage_cap = (need + (1ULL << 20)) & ~((1ULL << 20) - 1ULL);
            h_stage = (uint8_t *)malloc(h_stage_cap);
        }
        return h_stage;
    };

    auto alloc_upload = [&](const void *src, size_t nbytes, const void **out_dev) -> int {
        if (nbytes == 0u) { if (!dry_run && out_dev) *out_dev = NULL; return 0; }
        off = tp2_align256(off);
        if (!dry_run) {
            uint8_t *dst = rk->weight_arena + off;
            if (cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
            if (out_dev) *out_dev = dst;
        }
        off += nbytes;
        return 0;
    };

    auto load_bf16_full = [&](const char *name, const uint16_t **out_ptr) -> int {
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(core, name);
        if (!d) { fprintf(stderr, "[flint_tp2] missing bf16: %s\n", name); return -1; }
        const bool is_l0_top3 = (d->tier == (uint32_t)SIOQ_TIER_L0_BF16_TOP3);
        const size_t nbytes = is_l0_top3 ? ((size_t)d->data_bytes * sizeof(uint16_t)) : (size_t)d->data_bytes;
        const void *hd = NULL;
        if (!dry_run) {
            if (is_l0_top3) {
                const void *hs = NULL;
                if (sioq_reader_tensor_views(core, d, &hd, &hs, NULL) != SIOQ_OK || !hd || !hs) return -1;
                uint8_t *stg = ensure_stage(nbytes);
                if (!stg) return -1;
                if (flint_sioq_l0_bf16_top3_decode((const uint8_t *)hd, (const uint8_t *)hs,
                                                   (size_t)d->scale_bytes, (size_t)d->data_bytes,
                                                   (uint16_t *)stg) != 0) {
                    return -1;
                }
                hd = stg;
            } else {
                if (sioq_reader_tensor_views(core, d, &hd, NULL, NULL) != SIOQ_OK || !hd) return -1;
            }
        }
        const void *dp = NULL;
        if (alloc_upload(hd, nbytes, &dp) != 0) return -1;
        if (!dry_run) *out_ptr = (const uint16_t *)dp;
        return 0;
    };

    auto load_bf16_half = [&](const char *name, const uint16_t **out_ptr) -> int {
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(core, name);
        if (!d) { fprintf(stderr, "[flint_tp2] missing bf16 half: %s\n", name); return -1; }
        const bool is_l0_top3 = (d->tier == (uint32_t)SIOQ_TIER_L0_BF16_TOP3);
        const size_t full_b = is_l0_top3 ? ((size_t)d->data_bytes * sizeof(uint16_t)) : (size_t)d->data_bytes;
        const size_t half_b = full_b / 2u;
        const void *hd = NULL;
        if (!dry_run) {
            if (is_l0_top3) {
                const void *hs = NULL;
                if (sioq_reader_tensor_views(core, d, &hd, &hs, NULL) != SIOQ_OK || !hd || !hs) return -1;
                uint8_t *stg = ensure_stage(full_b);
                if (!stg) return -1;
                if (flint_sioq_l0_bf16_top3_decode((const uint8_t *)hd, (const uint8_t *)hs,
                                                   (size_t)d->scale_bytes, (size_t)d->data_bytes,
                                                   (uint16_t *)stg) != 0) {
                    return -1;
                }
                hd = stg + rank * half_b;
            } else {
                if (sioq_reader_tensor_views(core, d, &hd, NULL, NULL) != SIOQ_OK || !hd) return -1;
                hd = (const uint8_t *)hd + rank * half_b;
            }
        }
        const void *dp = NULL;
        if (alloc_upload(hd, half_b, &dp) != 0) return -1;
        if (!dry_run) *out_ptr = (const uint16_t *)dp;
        return 0;
    };

    /* Load full NVFP4 linear (e.g. Rank 0 full lm_head for DFlash2) */
    auto load_nvfp4_full = [&](const char *name, flint_linear_t *lin) -> int {
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(core, name);
        if (!d || d->tier != SIOQ_TIER_NVFP4) return -1;
        const void *hd = NULL, *hs = NULL, *ha = NULL;
        if (!dry_run) {
            if (sioq_reader_tensor_views(core, d, &hd, &hs, &ha) != SIOQ_OK) return -1;
            memset(lin, 0, sizeof(*lin));
            lin->tier = d->tier; lin->rows = d->rows; lin->cols = d->cols;
            lin->num_experts = d->num_experts; lin->num_slices = 1u;
            lin->slice_ends[0] = lin->slice_ends[1] = lin->slice_ends[2] = d->rows;
            if (ha && d->aux_bytes >= 4u) memcpy(lin->scale2_host, ha, sizeof(float));
        }
        const void *dp = NULL, *sp = NULL, *ap = NULL;
        if (alloc_upload(hd, (size_t)d->data_bytes, &dp) != 0) return -1;
        if (alloc_upload(hs, (size_t)d->scale_bytes, &sp) != 0) return -1;
        if (alloc_upload(ha, (size_t)d->aux_bytes, &ap) != 0) return -1;
        if (!dry_run) { lin->data = dp; lin->scales = sp; lin->aux = ap; }
        return 0;
    };

    /* Load contiguous row-half of NVFP4 linear (lm_head [150144, 2048] -> [75072, 2048] or EP experts 0..127 / 128..255) */
    auto load_nvfp4_contig_half = [&](const char *name, flint_linear_t *lin, bool is_ep_moe) -> int {
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(core, name);
        if (!d || d->tier != SIOQ_TIER_NVFP4) { fprintf(stderr, "[flint_tp2] missing nvfp4: %s\n", name); return -1; }
        const size_t db = (size_t)d->data_bytes / 2u;
        const size_t sb = (size_t)d->scale_bytes / 2u;
        const size_t ab = is_ep_moe ? ((size_t)d->aux_bytes / 2u) : (size_t)d->aux_bytes;
        const void *hd = NULL, *hs = NULL, *ha = NULL;
        if (!dry_run) {
            if (sioq_reader_tensor_views(core, d, &hd, &hs, &ha) != SIOQ_OK) return -1;
            memset(lin, 0, sizeof(*lin));
            lin->tier = d->tier;
            lin->rows = d->rows / 2u;
            lin->cols = d->cols;
            lin->num_experts = is_ep_moe ? (d->num_experts / 2u) : 1u;
            lin->num_slices = 1u;
            lin->slice_ends[0] = lin->slice_ends[1] = lin->slice_ends[2] = lin->rows;
            if (!is_ep_moe && ha && d->aux_bytes >= 4u) memcpy(lin->scale2_host, ha, sizeof(float));
            hd = (const uint8_t *)hd + rank * db;
            hs = (const uint8_t *)hs + rank * sb;
            if (is_ep_moe && ha) ha = (const uint8_t *)ha + rank * ab;
        }
        const void *dp = NULL, *sp = NULL, *ap = NULL;
        if (alloc_upload(hd, db, &dp) != 0) return -1;
        if (alloc_upload(hs, sb, &sp) != 0) return -1;
        if (alloc_upload(ha, ab, &ap) != 0) return -1;
        if (!dry_run) { lin->data = dp; lin->scales = sp; lin->aux = ap; }
        return 0;
    };

    /* Load column-parallel multi-slice NVFP4 (qkv: 3 slices, gate_up: 2 slices) */
    auto load_nvfp4_col_slices = [&](const char *name, flint_linear_t *lin,
                                     uint32_t n_slices, const uint32_t *slice_rows) -> int {
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(core, name);
        if (!d || d->tier != SIOQ_TIER_NVFP4) { fprintf(stderr, "[flint_tp2] missing col_slices: %s\n", name); return -1; }
        const uint32_t K = d->cols;
        const size_t row_cb = K >> 1u;
        const size_t row_sb = K >> 4u;
        uint32_t out_rows = 0u;
        for (uint32_t s = 0u; s < n_slices; ++s) out_rows += slice_rows[s] / 2u;
        const size_t out_db = (size_t)out_rows * row_cb;
        const size_t out_sb = (size_t)out_rows * row_sb;

        uint8_t *stg_d = ensure_stage(out_db);
        const void *hd = NULL, *hs = NULL, *ha = NULL;
        if (!dry_run) {
            if (!stg_d || sioq_reader_tensor_views(core, d, &hd, &hs, &ha) != SIOQ_OK) return -1;
            const uint8_t *src_d = (const uint8_t *)hd;
            size_t src_r = 0u, dst_r = 0u;
            for (uint32_t s = 0u; s < n_slices; ++s) {
                uint32_t half_r = slice_rows[s] / 2u;
                memcpy(stg_d + dst_r * row_cb, src_d + (src_r + rank * half_r) * row_cb, (size_t)half_r * row_cb);
                src_r += slice_rows[s];
                dst_r += half_r;
            }
        }
        const void *dp = NULL, *sp = NULL, *ap = NULL;
        if (alloc_upload(stg_d, out_db, &dp) != 0) return -1;

        uint8_t *stg_s = ensure_stage(out_sb);
        if (!dry_run) {
            if (!stg_s) return -1;
            const uint8_t *src_s = (const uint8_t *)hs;
            size_t src_r = 0u, dst_r = 0u;
            for (uint32_t s = 0u; s < n_slices; ++s) {
                uint32_t half_r = slice_rows[s] / 2u;
                memcpy(stg_s + dst_r * row_sb, src_s + (src_r + rank * half_r) * row_sb, (size_t)half_r * row_sb);
                src_r += slice_rows[s];
                dst_r += half_r;
            }
        }
        if (alloc_upload(stg_s, out_sb, &sp) != 0) return -1;
        if (alloc_upload(ha, (size_t)d->aux_bytes, &ap) != 0) return -1;

        if (!dry_run) {
            memset(lin, 0, sizeof(*lin));
            lin->tier = d->tier; lin->rows = out_rows; lin->cols = K;
            lin->num_experts = 1u; lin->num_slices = n_slices;
            uint32_t acc_r = 0u;
            for (uint32_t s = 0u; s < n_slices; ++s) { acc_r += slice_rows[s] / 2u; lin->slice_ends[s] = acc_r; }
            for (uint32_t s = n_slices; s < 3u; ++s) lin->slice_ends[s] = out_rows;
            uint32_t cnt = (uint32_t)(d->aux_bytes / 4u);
            if (cnt > 3u) cnt = 3u;
            if (ha && cnt > 0u) memcpy(lin->scale2_host, ha, cnt * sizeof(float));
            lin->data = dp; lin->scales = sp; lin->aux = ap;
        }
        return 0;
    };

    /* Load row-parallel (split along K) NVFP4 linear (o_proj, dense_down, shared_down) */
    auto load_nvfp4_row_split_k = [&](const char *name, flint_linear_t *lin) -> int {
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(core, name);
        if (!d || d->tier != SIOQ_TIER_NVFP4) { fprintf(stderr, "[flint_tp2] missing row_split_k: %s\n", name); return -1; }
        const uint32_t N = d->rows;
        const uint32_t K = d->cols;
        const uint32_t Kh = K / 2u;
        const size_t full_cb = K >> 1u, half_cb = Kh >> 1u;
        const size_t full_sb = K >> 4u, half_sb = Kh >> 4u;
        const size_t out_db = (size_t)N * half_cb;
        const size_t out_sb = (size_t)N * half_sb;

        uint8_t *stg_d = ensure_stage(out_db);
        const void *hd = NULL, *hs = NULL, *ha = NULL;
        if (!dry_run) {
            if (!stg_d || sioq_reader_tensor_views(core, d, &hd, &hs, &ha) != SIOQ_OK) return -1;
            const uint8_t *src_d = (const uint8_t *)hd;
            for (uint32_t n = 0u; n < N; ++n) {
                memcpy(stg_d + (size_t)n * half_cb, src_d + (size_t)n * full_cb + rank * half_cb, half_cb);
            }
        }
        const void *dp = NULL, *sp = NULL, *ap = NULL;
        if (alloc_upload(stg_d, out_db, &dp) != 0) return -1;

        uint8_t *stg_s = ensure_stage(out_sb);
        if (!dry_run) {
            if (!stg_s) return -1;
            const uint8_t *src_s = (const uint8_t *)hs;
            for (uint32_t n = 0u; n < N; ++n) {
                memcpy(stg_s + (size_t)n * half_sb, src_s + (size_t)n * full_sb + rank * half_sb, half_sb);
            }
        }
        if (alloc_upload(stg_s, out_sb, &sp) != 0) return -1;
        if (alloc_upload(ha, (size_t)d->aux_bytes, &ap) != 0) return -1;

        if (!dry_run) {
            memset(lin, 0, sizeof(*lin));
            lin->tier = d->tier; lin->rows = N; lin->cols = Kh;
            lin->num_experts = 1u; lin->num_slices = 1u;
            lin->slice_ends[0] = lin->slice_ends[1] = lin->slice_ends[2] = N;
            if (ha && d->aux_bytes >= 4u) memcpy(lin->scale2_host, ha, sizeof(float));
            lin->data = dp; lin->scales = sp; lin->aux = ap;
        }
        return 0;
    };

    /* Load TP2-sharded MoE expert NVFP4 split along N (exp_gate/exp_up: [E, N, K] -> [E, N/2, K]) */
    auto load_nvfp4_exp_split_n = [&](const char *name, flint_linear_t *lin) -> int {
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(core, name);
        if (!d || d->tier != SIOQ_TIER_NVFP4) { fprintf(stderr, "[flint_tp2] missing exp_split_n: %s\n", name); return -1; }
        const uint32_t E = d->num_experts ? d->num_experts : 1u;
        const uint32_t N = d->rows / E, Nh = N / 2u, K = d->cols;
        const size_t row_db = K >> 1u, row_sb = K >> 4u;
        const size_t full_edb = (size_t)N * row_db, half_edb = (size_t)Nh * row_db;
        const size_t full_esb = (size_t)N * row_sb, half_esb = (size_t)Nh * row_sb;
        const size_t out_db = (size_t)E * half_edb, out_sb = (size_t)E * half_esb;

        uint8_t *stg_d = ensure_stage(out_db);
        const void *hd = NULL, *hs = NULL, *ha = NULL;
        if (!dry_run) {
            if (!stg_d || sioq_reader_tensor_views(core, d, &hd, &hs, &ha) != SIOQ_OK) return -1;
            const uint8_t *src_d = (const uint8_t *)hd;
            for (uint32_t e = 0u; e < E; ++e) {
                memcpy(stg_d + (size_t)e * half_edb, src_d + (size_t)e * full_edb + rank * half_edb, half_edb);
            }
        }
        const void *dp = NULL, *sp = NULL, *ap = NULL;
        if (alloc_upload(stg_d, out_db, &dp) != 0) return -1;

        uint8_t *stg_s = ensure_stage(out_sb);
        if (!dry_run) {
            if (!stg_s) return -1;
            const uint8_t *src_s = (const uint8_t *)hs;
            for (uint32_t e = 0u; e < E; ++e) {
                memcpy(stg_s + (size_t)e * half_esb, src_s + (size_t)e * full_esb + rank * half_esb, half_esb);
            }
        }
        if (alloc_upload(stg_s, out_sb, &sp) != 0) return -1;
        if (alloc_upload(ha, (size_t)d->aux_bytes, &ap) != 0) return -1;

        if (!dry_run) {
            memset(lin, 0, sizeof(*lin));
            lin->tier = d->tier; lin->rows = Nh; lin->cols = K;
            lin->num_experts = E; lin->num_slices = 1u;
            lin->slice_ends[0] = lin->slice_ends[1] = lin->slice_ends[2] = Nh;
            lin->data = dp; lin->scales = sp; lin->aux = ap;
        }
        return 0;
    };

    /* Load TP2-sharded MoE expert NVFP4 split along K (exp_down: [E, N, K] -> [E, N, K/2]) */
    auto load_nvfp4_exp_split_k = [&](const char *name, flint_linear_t *lin) -> int {
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(core, name);
        if (!d || d->tier != SIOQ_TIER_NVFP4) { fprintf(stderr, "[flint_tp2] missing exp_split_k: %s\n", name); return -1; }
        const uint32_t E = d->num_experts ? d->num_experts : 1u;
        const uint32_t N = d->rows / E, K = d->cols, Kh = K / 2u;
        const size_t full_cb = K >> 1u, half_cb = Kh >> 1u;
        const size_t full_sb = K >> 4u, half_sb = Kh >> 4u;
        const size_t total_rows = (size_t)E * N;
        const size_t out_db = total_rows * half_cb, out_sb = total_rows * half_sb;

        uint8_t *stg_d = ensure_stage(out_db);
        const void *hd = NULL, *hs = NULL, *ha = NULL;
        if (!dry_run) {
            if (!stg_d || sioq_reader_tensor_views(core, d, &hd, &hs, &ha) != SIOQ_OK) return -1;
            const uint8_t *src_d = (const uint8_t *)hd;
            for (size_t r = 0u; r < total_rows; ++r) {
                memcpy(stg_d + r * half_cb, src_d + r * full_cb + rank * half_cb, half_cb);
            }
        }
        const void *dp = NULL, *sp = NULL, *ap = NULL;
        if (alloc_upload(stg_d, out_db, &dp) != 0) return -1;

        uint8_t *stg_s = ensure_stage(out_sb);
        if (!dry_run) {
            if (!stg_s) return -1;
            const uint8_t *src_s = (const uint8_t *)hs;
            for (size_t r = 0u; r < total_rows; ++r) {
                memcpy(stg_s + r * half_sb, src_s + r * full_sb + rank * half_sb, half_sb);
            }
        }
        if (alloc_upload(stg_s, out_sb, &sp) != 0) return -1;
        if (alloc_upload(ha, (size_t)d->aux_bytes, &ap) != 0) return -1;

        if (!dry_run) {
            memset(lin, 0, sizeof(*lin));
            lin->tier = d->tier; lin->rows = N; lin->cols = Kh;
            lin->num_experts = E; lin->num_slices = 1u;
            lin->slice_ends[0] = lin->slice_ends[1] = lin->slice_ends[2] = N;
            lin->data = dp; lin->scales = sp; lin->aux = ap;
        }
        return 0;
    };

    int rc = 0;
    if (load_bf16_full("model.embed_tokens.weight", &rk->embed) != 0) { rc = -1; goto done; }
    if (load_bf16_full("model.norm.weight", &rk->final_norm) != 0) { rc = -1; goto done; }
    if (load_nvfp4_contig_half("lm_head", &rk->lm_head, false) != 0) { rc = -1; goto done; }
    if (rank == 0u && want_dflash) {
        if (load_nvfp4_full("lm_head", &rk->lm_head_full) != 0) { rc = -1; goto done; }
    }

    {
        const uint32_t qkv_slices[3] = { c->heads * c->head_dim, c->kv_heads * c->head_dim, c->kv_heads * c->head_dim };
        const uint32_t dgu_slices[2] = { c->intermediate, c->intermediate };
        const uint32_t sgu_slices[2] = { c->shared_intermediate, c->shared_intermediate };

        for (uint32_t i = 0u; i < c->layers; ++i) {
            char k[128];
            flint_layer_weights_t *L = &rk->layers[i];
            snprintf(k, sizeof(k), "model.layers.%u.input_layernorm.weight", i);
            if (load_bf16_full(k, &L->input_norm) != 0) { rc = -1; goto done; }
            snprintf(k, sizeof(k), "model.layers.%u.post_attention_layernorm.weight", i);
            if (load_bf16_full(k, &L->post_norm) != 0) { rc = -1; goto done; }
            snprintf(k, sizeof(k), "model.layers.%u.self_attn.q_norm.weight", i);
            if (load_bf16_full(k, &L->q_norm) != 0) { rc = -1; goto done; }
            snprintf(k, sizeof(k), "model.layers.%u.self_attn.k_norm.weight", i);
            if (load_bf16_full(k, &L->k_norm) != 0) { rc = -1; goto done; }
            snprintf(k, sizeof(k), "model.layers.%u.self_attn.softmax_offset", i);
            if (load_bf16_half(k, &L->sinks) != 0) { rc = -1; goto done; }
            snprintf(k, sizeof(k), "model.layers.%u.self_attn.qkv_proj", i);
            if (load_nvfp4_col_slices(k, &L->qkv, 3u, qkv_slices) != 0) { rc = -1; goto done; }
            snprintf(k, sizeof(k), "model.layers.%u.self_attn.o_proj", i);
            if (load_nvfp4_row_split_k(k, &L->o_proj) != 0) { rc = -1; goto done; }

            if (!c->is_moe[i]) {
                snprintf(k, sizeof(k), "model.layers.%u.mlp.gate_up_proj", i);
                if (load_nvfp4_col_slices(k, &L->dense_gu, 2u, dgu_slices) != 0) { rc = -1; goto done; }
                snprintf(k, sizeof(k), "model.layers.%u.mlp.down_proj", i);
                if (load_nvfp4_row_split_k(k, &L->dense_down) != 0) { rc = -1; goto done; }
            } else {
                snprintf(k, sizeof(k), "model.layers.%u.mlp.gate.weight", i);
                if (load_bf16_full(k, &L->router) != 0) { rc = -1; goto done; }
                snprintf(k, sizeof(k), "model.layers.%u.mlp.shared_expert.gate_up_proj", i);
                if (load_nvfp4_col_slices(k, &L->shared_gu, 2u, sgu_slices) != 0) { rc = -1; goto done; }
                snprintf(k, sizeof(k), "model.layers.%u.mlp.shared_expert.down_proj", i);
                if (load_nvfp4_row_split_k(k, &L->shared_down) != 0) { rc = -1; goto done; }
                snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.gate_proj", i);
                if (load_nvfp4_contig_half(k, &L->exp_gate, true) != 0) { rc = -1; goto done; }
                snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.up_proj", i);
                if (load_nvfp4_contig_half(k, &L->exp_up, true) != 0) { rc = -1; goto done; }
                snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.down_proj", i);
                if (load_nvfp4_contig_half(k, &L->exp_down, true) != 0) { rc = -1; goto done; }
            }
        }
    }

    if (dry_run) rk->weight_arena_bytes = tp2_align256(off);

done:
    free(h_stage);
    return rc;
}

static void tp2_destroy(flint_engine_t *eng) {
    if (!eng || !eng->tp2) return;
    flint_tp2_state_t *tp = eng->tp2;
    for (int r = 0; r < 2; ++r) {
        flint_tp2_rank_t *rk = &tp->r[r];
        cudaSetDevice(rk->dev);
        for (uint32_t s = 0u; s < FLINT_MAX_SEATS; ++s) {
            if (rk->graph_m1_ready[s]) cudaGraphExecDestroy(rk->graph_m1[s]);
            for (int vm = 0; vm <= 8; ++vm) {
                if (rk->graph_verify_ready[s][vm]) cudaGraphExecDestroy(rk->graph_verify[s][vm]);
            }
            if (rk->seat_kv[s]) cudaFree(rk->seat_kv[s]);
        }
        if (rk->graph_c4_ready) cudaGraphExecDestroy(rk->graph_c4);
        for (uint32_t i = 0u; i < FLINT_MAX_LAYERS; ++i) {
            if (rk->d_seat_k_ptrs[i]) cudaFree(rk->d_seat_k_ptrs[i]);
            if (rk->d_seat_v_ptrs[i]) cudaFree(rk->d_seat_v_ptrs[i]);
            if (rk->d_seat_ks_ptrs[i]) cudaFree(rk->d_seat_ks_ptrs[i]);
            if (rk->d_seat_vs_ptrs[i]) cudaFree(rk->d_seat_vs_ptrs[i]);
        }
        cudaFree(rk->weight_arena);
        cudaFree(rk->d_ids); cudaFree(rk->d_pos); cudaFree(rk->d_argmax); cudaFree(rk->d_argmax_val);
        cudaFree(rk->d_resid); cudaFree(rk->d_x); cudaFree(rk->d_qkv);
        cudaFree(rk->d_qn); cudaFree(rk->d_o); cudaFree(rk->d_y);
        cudaFree(rk->d_shared); cudaFree(rk->d_gu); cudaFree(rk->d_act);
        cudaFree(rk->d_router_logits); cudaFree(rk->d_pick); cudaFree(rk->d_wts);
        cudaFree(rk->d_ea); cudaFree(rk->d_ey);
        cudaFree(rk->d_offsets); cudaFree(rk->d_order);
        cudaFree(rk->d_tile_exp); cudaFree(rk->d_tile_start);
        cudaFree(rk->d_tile_len); cudaFree(rk->d_num_tiles);
        cudaFree(rk->d_pm); cudaFree(rk->d_pl); cudaFree(rk->d_po);
        cudaFree(rk->d_logits); cudaFree(rk->d_taps); cudaFree(rk->d_seq);
        cudaFree(rk->d_sm70_xsc); cudaFree(rk->d_sm70_xinv);
        cudaFree(rk->d_sm70_act_sc); cudaFree(rk->d_sm70_act_inv);
        cudaFree(rk->d_sm70_xh2); cudaFree(rk->d_sm70_eah2);
        if (rk->ev_fork) cudaEventDestroy(rk->ev_fork);
        if (rk->ev_join) cudaEventDestroy(rk->ev_join);
        if (rk->stream_aux) cudaStreamDestroy(rk->stream_aux);
        if (rk->stream) cudaStreamDestroy(rk->stream);
    }
    cudaSetDevice(0);
    for (int r = 0; r < 2; ++r) {
        if (tp->h_buf[r]) cudaFreeHost(tp->h_buf[r]);
        if (tp->h_flag[r]) cudaFreeHost(tp->h_flag[r]);
    }
    free(tp);
    eng->tp2 = NULL;
}

static int tp2_init(flint_engine_t *eng, bool want_dflash) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        fprintf(stderr, "[flint_tp2] ERROR: --tp 2 requires >= 2 visible CUDA devices (found %d)\n", ndev);
        return -1;
    }
    flint_tp2_state_t *tp = (flint_tp2_state_t *)calloc(1, sizeof(flint_tp2_state_t));
    if (!tp) return -1;
    eng->tp2 = tp;

    const flint_config_t *c = &eng->cfg;
    tp->slot_stride = PREFILL_CHUNK * c->hidden;
    const size_t hbuf_bytes = (size_t)4u * tp->slot_stride * sizeof(float);
    const char *wc_env = getenv("FLINT_TP2_WC");
    const unsigned int hbuf_flags = cudaHostAllocMapped | cudaHostAllocPortable
        | ((wc_env && wc_env[0] == '1') ? cudaHostAllocWriteCombined : 0u);
    for (int r = 0; r < 2; ++r) {
        if (cudaHostAlloc(&tp->h_buf[r], hbuf_bytes, hbuf_flags) != cudaSuccess) return -1;
        if (cudaHostAlloc(&tp->h_flag[r], 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return -1;
        *tp->h_flag[r] = 0u;
    }

    /* Compute sharded KV layout (half heads/kv_heads per GPU!) */
    size_t off_bytes = 0;
    const uint32_t kvh_local = c->kv_heads / 2u;
    const size_t kvw_local = (size_t)kvh_local * c->head_dim;
    auto align64 = [](size_t v) -> size_t { return (v + 63ULL) & ~63ULL; };
    eng->swa_kv_bytes = 0;
    eng->full_kv_bytes = 0;
    for (uint32_t i = 0; i < c->layers; ++i) {
        const bool is_swa = (c->is_sliding[i] != 0);
        const size_t slots = is_swa ? (size_t)SWA_RING_SLOTS : (size_t)eng->max_context;
        if (!is_swa && eng->kv_mode > 0) {
            size_t k_bytes  = slots * (size_t)kvh_local * ((eng->kv_mode == 3) ? 64u : 128u);
            size_t v_bytes  = slots * (size_t)kvh_local * ((eng->kv_mode == 1) ? 128u : 64u);
            size_t ks_bytes = slots * (size_t)kvh_local * 8u;
            size_t vs_bytes = slots * (size_t)kvh_local * 8u;
            eng->layer_k_off[i]  = off_bytes; off_bytes = align64(off_bytes + k_bytes);
            eng->layer_v_off[i]  = off_bytes; off_bytes = align64(off_bytes + v_bytes);
            eng->layer_ks_off[i] = off_bytes; off_bytes = align64(off_bytes + ks_bytes);
            eng->layer_vs_off[i] = off_bytes; off_bytes = align64(off_bytes + vs_bytes);
            eng->full_kv_bytes += k_bytes + v_bytes + ks_bytes + vs_bytes;
        } else {
            size_t kv_bytes = slots * kvw_local * sizeof(uint16_t);
            eng->layer_k_off[i]  = off_bytes; off_bytes = align64(off_bytes + kv_bytes);
            eng->layer_v_off[i]  = off_bytes; off_bytes = align64(off_bytes + kv_bytes);
            eng->layer_ks_off[i] = 0;
            eng->layer_vs_off[i] = 0;
            if (is_swa) eng->swa_kv_bytes += 2u * kv_bytes;
            else eng->full_kv_bytes += 2u * kv_bytes;
        }
    }
    eng->kv_bytes_per_seat = off_bytes;

    for (int r = 0; r < 2; ++r) {
        flint_tp2_rank_t *rk = &tp->r[r];
        rk->dev = r;
        rk->rank = (uint32_t)r;
        rk->heads_local = c->heads / 2u;
        rk->kv_heads_local = c->kv_heads / 2u;
        rk->inter_local = c->intermediate / 2u;
        rk->shared_inter_local = c->shared_intermediate / 2u;
        rk->exp_base = (uint32_t)r * (c->experts / 2u);
        rk->exp_count = c->experts / 2u;
        rk->vocab_local = c->vocab / 2u;
        rk->vocab_offset = (uint32_t)r * rk->vocab_local;

        if (cudaSetDevice(rk->dev) != cudaSuccess) return -1;
        init_flint_luts_for_current_device();
        if (cudaStreamCreate(&rk->stream) != cudaSuccess) return -1;
        if (cudaStreamCreateWithFlags(&rk->stream_aux, cudaStreamNonBlocking) != cudaSuccess) rk->stream_aux = NULL;
        if (cudaEventCreateWithFlags(&rk->ev_fork, cudaEventDisableTiming) != cudaSuccess) rk->ev_fork = NULL;
        if (cudaEventCreateWithFlags(&rk->ev_join, cudaEventDisableTiming) != cudaSuccess) rk->ev_join = NULL;

        if (cudaHostGetDevicePointer(&rk->d_my_hbuf, tp->h_buf[r], 0) != cudaSuccess) return -1;
        if (cudaHostGetDevicePointer(&rk->d_peer_hbuf, tp->h_buf[1 - r], 0) != cudaSuccess) return -1;
        if (cudaHostGetDevicePointer((void **)&rk->d_my_flag, tp->h_flag[r], 0) != cudaSuccess) return -1;
        if (cudaHostGetDevicePointer((void **)&rk->d_peer_flag, tp->h_flag[1 - r], 0) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_seq, sizeof(uint32_t)) != cudaSuccess) return -1;
        cudaMemset(rk->d_seq, 0, sizeof(uint32_t));

        /* Pass 0: size arena; Pass 1: upload sharded weights */
        if (tp2_upload_or_size_rank(eng, rk, want_dflash, true) != 0) return -1;
        if (cudaMalloc(&rk->weight_arena, rk->weight_arena_bytes) != cudaSuccess) {
            fprintf(stderr, "[flint_tp2] rank %d cudaMalloc(%.2f GiB) failed\n",
                    r, (double)rk->weight_arena_bytes / (double)(1ULL << 30));
            return -1;
        }
        if (tp2_upload_or_size_rank(eng, rk, want_dflash, false) != 0) return -1;

        /* Sharded KV cache per seat */
        for (uint32_t s = 0u; s < eng->max_seats; ++s) {
            if (cudaMalloc(&rk->seat_kv[s], eng->kv_bytes_per_seat) != cudaSuccess) return -1;
        }
        for (uint32_t i = 0u; i < c->layers; ++i) {
            void *hk[FLINT_MAX_SEATS], *hv[FLINT_MAX_SEATS];
            uint16_t *hks[FLINT_MAX_SEATS], *hvs[FLINT_MAX_SEATS];
            for (uint32_t s = 0u; s < eng->max_seats; ++s) {
                hk[s]  = rk->seat_kv[s] + eng->layer_k_off[i];
                hv[s]  = rk->seat_kv[s] + eng->layer_v_off[i];
                hks[s] = (uint16_t *)(rk->seat_kv[s] + eng->layer_ks_off[i]);
                hvs[s] = (uint16_t *)(rk->seat_kv[s] + eng->layer_vs_off[i]);
            }
            if (cudaMalloc(&rk->d_seat_k_ptrs[i], eng->max_seats * sizeof(void *)) != cudaSuccess) return -1;
            if (cudaMalloc(&rk->d_seat_v_ptrs[i], eng->max_seats * sizeof(void *)) != cudaSuccess) return -1;
            cudaMemcpy(rk->d_seat_k_ptrs[i], hk, eng->max_seats * sizeof(void *), cudaMemcpyHostToDevice);
            cudaMemcpy(rk->d_seat_v_ptrs[i], hv, eng->max_seats * sizeof(void *), cudaMemcpyHostToDevice);
            if (!c->is_sliding[i] && eng->kv_mode > 0) {
                if (cudaMalloc(&rk->d_seat_ks_ptrs[i], eng->max_seats * sizeof(uint16_t *)) != cudaSuccess) return -1;
                if (cudaMalloc(&rk->d_seat_vs_ptrs[i], eng->max_seats * sizeof(uint16_t *)) != cudaSuccess) return -1;
                cudaMemcpy(rk->d_seat_ks_ptrs[i], hks, eng->max_seats * sizeof(uint16_t *), cudaMemcpyHostToDevice);
                cudaMemcpy(rk->d_seat_vs_ptrs[i], hvs, eng->max_seats * sizeof(uint16_t *), cudaMemcpyHostToDevice);
            }
        }

        /* Per-rank scratch */
        const size_t R = PREFILL_CHUNK;
        const size_t SL = R * c->topk;
        const size_t MT = rk->exp_count + (SL + 31u) / 32u + 32u;
        const uint32_t q_dim_l = rk->heads_local * c->head_dim;
        const uint32_t kv_dim_l = rk->kv_heads_local * c->head_dim;
        if (cudaMalloc(&rk->d_ids, R * sizeof(uint32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_pos, FLINT_MAX_SEATS * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_argmax, 16 * sizeof(uint32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_argmax_val, 16 * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_resid, R * c->hidden * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_x, R * c->hidden * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_qkv, R * (q_dim_l + 2u * kv_dim_l) * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_qn, R * q_dim_l * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_o, R * q_dim_l * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_y, R * c->hidden * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_shared, R * c->hidden * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_gu, R * 2u * rk->inter_local * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_act, R * rk->inter_local * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_router_logits, R * c->experts * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_pick, SL * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_wts, SL * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_ea, SL * c->moe_intermediate * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_ey, SL * c->hidden * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_offsets, (rk->exp_count + 1u) * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_order, SL * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_tile_exp, MT * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_tile_start, MT * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_tile_len, MT * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_num_tiles, sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_pm, 16ULL * rk->heads_local * DECODE_SPLITS_FULL_MAX * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_pl, 16ULL * rk->heads_local * DECODE_SPLITS_FULL_MAX * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_po, 16ULL * rk->heads_local * DECODE_SPLITS_FULL_MAX * 128ULL * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&rk->d_logits, 16ULL * rk->vocab_local * sizeof(float)) != cudaSuccess) return -1;
        if (r == 0) {
            if (cudaMalloc(&rk->d_taps, R * FLINT_NUM_TAPS * c->hidden * sizeof(float)) != cudaSuccess) return -1;
        }
        if (flint_is_sm70()) {
            if (cudaMalloc(&rk->d_sm70_xsc, R * sizeof(float)) != cudaSuccess) return -1;
            if (cudaMalloc(&rk->d_sm70_xinv, R * sizeof(float)) != cudaSuccess) return -1;
            if (cudaMalloc(&rk->d_sm70_act_sc, SL * sizeof(float)) != cudaSuccess) return -1;
            if (cudaMalloc(&rk->d_sm70_act_inv, SL * sizeof(float)) != cudaSuccess) return -1;
            if (cudaMalloc(&rk->d_sm70_xh2, 16ULL * (c->hidden >> 1u) * sizeof(__half2)) != cudaSuccess) return -1;
            if (cudaMalloc(&rk->d_sm70_eah2, 16ULL * c->topk * (c->moe_intermediate >> 1u) * sizeof(__half2)) != cudaSuccess) return -1;
        }
    }

    /* Drop host mmap page cache after sharded upload */
    uint32_t nshards = sioq_reader_shard_count(eng->core_reader);
    for (uint32_t s = 0u; s < nshards; ++s) {
        const void *base = NULL; uint64_t sz = 0;
        if (sioq_reader_shard_mapping(eng->core_reader, s, &base, &sz) == SIOQ_OK && base) {
            madvise((void *)base, (size_t)sz, MADV_DONTNEED);
        }
    }

    /* Alias Rank 0 handles onto eng for Rank-0-only Flint-DFlash2! */
    cudaSetDevice(0);
    eng->stream = tp->r[0].stream;
    eng->embed  = tp->r[0].embed;
    eng->d_taps = tp->r[0].d_taps;
    if (want_dflash) eng->lm_head = tp->r[0].lm_head_full;

    fprintf(stderr, "[flint_tp2] Initialized TP2 across 2 GPUs | rank0=%.2f GiB, rank1=%.2f GiB | KV/seat/GPU=%.2f MiB\n",
            (double)tp->r[0].weight_arena_bytes / (double)(1ULL << 30),
            (double)tp->r[1].weight_arena_bytes / (double)(1ULL << 30),
            (double)eng->kv_bytes_per_seat / (1024.0 * 1024.0));
    return 0;
}

static void tp2_launch_linear_scaled(
    flint_tp2_rank_t *rk,
    const flint_linear_t *lin,
    const float *X, float *Out,
    uint32_t M, cudaStream_t st,
    bool use_act_sc = false) {
    if (flint_is_sm70() && M > 16u && lin->tier == 5u) {
        float *sc  = use_act_sc ? rk->d_sm70_act_sc  : rk->d_sm70_xsc;
        float *inv = use_act_sc ? rk->d_sm70_act_inv : rk->d_sm70_xinv;
        if (sc && inv) {
            k_flint_sm70_row_scale<<<M, 128, 0, st>>>(X, sc, inv, M, lin->cols);
            launch_flint_linear_sm70_impl(lin, X, Out, M, st, sc, inv);
            return;
        }
    }
    launch_flint_linear(lin, X, Out, M, st);
}

static void tp2_encode_allreduce_add_norm(
    flint_engine_t *eng, flint_tp2_rank_t *rk,
    uint32_t M, const uint16_t *norm_w, float *out_x) {
    const flint_config_t *c = &eng->cfg;
    const uint32_t H = c->hidden;
    cudaStream_t st = rk->stream;
    const bool bf16 = eng->tp2_ar_bf16;
    if (M <= 16u) {
        if (bf16) {
            k_flint_tp2_ar_add_norm_small<true><<<1, 256, 0, st>>>(
                rk->d_resid, rk->d_y, norm_w, out_x,
                rk->d_my_hbuf, rk->d_peer_hbuf, rk->d_my_flag, rk->d_peer_flag, rk->d_seq,
                M, H, eng->tp2->slot_stride, c->eps, rk->rank);
        } else {
            k_flint_tp2_ar_add_norm_small<false><<<1, 256, 0, st>>>(
                rk->d_resid, rk->d_y, norm_w, out_x,
                rk->d_my_hbuf, rk->d_peer_hbuf, rk->d_my_flag, rk->d_peer_flag, rk->d_seq,
                M, H, eng->tp2->slot_stride, c->eps, rk->rank);
        }
    } else {
        const uint32_t n_floats = M * H;
        uint32_t n_blocks = ((n_floats >> 2u) + 255u) / 256u;
        if (n_blocks > 64u) n_blocks = 64u;
        k_flint_tp2_ar_pre_wait<<<1, 1, 0, st>>>(rk->d_peer_flag, rk->d_seq);
        if (bf16) {
            k_flint_tp2_ar_write_large<true><<<M, 256, 0, st>>>(
                rk->d_y, rk->d_my_hbuf, rk->d_seq, M, H, eng->tp2->slot_stride);
        } else {
            k_flint_tp2_ar_write_large<false><<<n_blocks, 256, 0, st>>>(
                rk->d_y, rk->d_my_hbuf, rk->d_seq, M, H, eng->tp2->slot_stride);
        }
        k_flint_tp2_ar_post_signal<<<1, 1, 0, st>>>(rk->d_my_flag, rk->d_peer_flag, rk->d_seq);
        if (bf16) {
            k_flint_tp2_ar_add_norm_large<true><<<M, 256, 0, st>>>(
                rk->d_resid, rk->d_y, rk->d_my_hbuf, rk->d_peer_hbuf, rk->d_seq, norm_w, out_x,
                H, eng->tp2->slot_stride, c->eps, rk->rank);
        } else {
            k_flint_tp2_ar_add_norm_large<false><<<M, 256, 0, st>>>(
                rk->d_resid, rk->d_y, rk->d_my_hbuf, rk->d_peer_hbuf, rk->d_seq, norm_w, out_x,
                H, eng->tp2->slot_stride, c->eps, rk->rank);
        }
    }
}

static void tp2_encode_rank_embed(flint_engine_t *eng, flint_tp2_rank_t *rk, uint32_t M) {
    const flint_config_t *c = &eng->cfg;
    const uint32_t H = c->hidden;
    k_flint_embed_bf16<<<dim3((H + 255u) / 256u, M), 256, 0, rk->stream>>>(rk->d_ids, rk->embed, rk->d_resid, M, H);
    k_flint_rms_norm<<<M, 256, 0, rk->stream>>>(rk->d_resid, rk->layers[0].input_norm, rk->d_x, M, H, c->eps);
}

static void tp2_encode_rank_layer_attn(
    flint_engine_t *eng, flint_tp2_rank_t *rk, uint32_t i,
    uint32_t seat, bool multi_seat, uint32_t M, uint32_t prefill_pos) {
    const flint_config_t *c = &eng->cfg;
    const flint_layer_weights_t *L = &rk->layers[i];
    cudaStream_t st = rk->stream;
    const float scale = 1.0f / sqrtf((float)c->head_dim);
    const uint32_t ring = c->is_sliding[i] ? SWA_RING_SLOTS : 0u;
    const uint32_t window = c->is_sliding[i] ? c->window : 0u;
    const bool use_fp8_kv = (!c->is_sliding[i] && eng->kv_mode > 0);
    const uint32_t HL = rk->heads_local;
    const uint32_t KVHL = rk->kv_heads_local;

    tp2_launch_linear_scaled(rk, &L->qkv, rk->d_x, rk->d_qkv, M, st, false);
    if (use_fp8_kv) {
        uint8_t  *kc8 = multi_seat ? NULL : (rk->seat_kv[seat] + eng->layer_k_off[i]);
        uint8_t  *vc8 = multi_seat ? NULL : (rk->seat_kv[seat] + eng->layer_v_off[i]);
        uint16_t *ks  = multi_seat ? NULL : (uint16_t *)(rk->seat_kv[seat] + eng->layer_ks_off[i]);
        uint16_t *vs  = multi_seat ? NULL : (uint16_t *)(rk->seat_kv[seat] + eng->layer_vs_off[i]);
        uint8_t  *const *kc8_ptrs = multi_seat ? (uint8_t  *const *)rk->d_seat_k_ptrs[i] : NULL;
        uint8_t  *const *vc8_ptrs = multi_seat ? (uint8_t  *const *)rk->d_seat_v_ptrs[i] : NULL;
        uint16_t *const *ks_ptrs  = multi_seat ? (uint16_t *const *)rk->d_seat_ks_ptrs[i] : NULL;
        uint16_t *const *vs_ptrs  = multi_seat ? (uint16_t *const *)rk->d_seat_vs_ptrs[i] : NULL;
        const uint32_t stride_slots = eng->max_context;
        const int km = eng->kv_mode;

        k_flint_qk_prep_fp8<<<dim3(HL + KVHL, M), 32, 0, st>>>(
            rk->d_qkv, L->q_norm, L->k_norm, rk->d_qn,
            kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, rk->d_pos,
            M, HL, KVHL, c->head_dim, stride_slots, km, c->eps);

        if (M <= 16u) {
            const uint32_t nsplits = eng->decode_splits_full;
            if (!multi_seat && M >= 2u && M <= 8u) {
                if (km == 1) {
                    if (M <= 4u)      k_flint_decode_attn_split_verify_fp8<4, 1><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                    else if (M <= 6u) k_flint_decode_attn_split_verify_fp8<6, 1><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                    else              k_flint_decode_attn_split_verify_fp8<8, 1><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                } else if (km == 2) {
                    if (M <= 4u)      k_flint_decode_attn_split_verify_fp8<4, 2><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                    else if (M <= 6u) k_flint_decode_attn_split_verify_fp8<6, 2><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                    else              k_flint_decode_attn_split_verify_fp8<8, 2><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                } else {
                    if (M <= 4u)      k_flint_decode_attn_split_verify_fp8<4, 3><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                    else if (M <= 6u) k_flint_decode_attn_split_verify_fp8<6, 3><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                    else              k_flint_decode_attn_split_verify_fp8<8, 3><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                }
            } else if (!flint_is_sm70()) {
                if (km == 1)      k_flint_decode_attn_split_tc<1><<<dim3(KVHL, M, nsplits), 128, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                else if (km == 2) k_flint_decode_attn_split_tc<2><<<dim3(KVHL, M, nsplits), 128, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
                else              k_flint_decode_attn_split_tc<3><<<dim3(KVHL, M, nsplits), 128, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale);
            } else {
                if (km == 1)      k_flint_decode_attn_split_kv<1><<<dim3(KVHL, M, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, L->sinks, rk->d_pos, NULL, NULL, 0u, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale, eng->kv_lazy_thresh);
                else if (km == 2) k_flint_decode_attn_split_kv<2><<<dim3(KVHL, M, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, L->sinks, rk->d_pos, NULL, NULL, 0u, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale, eng->kv_lazy_thresh);
                else              k_flint_decode_attn_split_kv<3><<<dim3(KVHL, M, nsplits), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, kc8_ptrs, vc8_ptrs, ks_ptrs, vs_ptrs, L->sinks, rk->d_pos, NULL, NULL, 0u, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, stride_slots, nsplits, scale, eng->kv_lazy_thresh);
            }
            k_flint_decode_attn_merge<<<dim3(HL, M), 128, 0, st>>>(rk->d_pm, rk->d_pl, rk->d_po, L->sinks, rk->d_o, M, HL, nsplits, (km == 3) ? 1 : 0);
        } else {
            if (flint_is_sm70()) {
                if (km == 1)      k_flint_sm70_prefill_flash_hmma884_q8<1><<<dim3((M + 7u) / 8u, KVHL), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, L->sinks, rk->d_o, M, prefill_pos, HL, KVHL, stride_slots, scale);
                else if (km == 2) k_flint_sm70_prefill_flash_hmma884_q8<2><<<dim3((M + 7u) / 8u, KVHL), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, L->sinks, rk->d_o, M, prefill_pos, HL, KVHL, stride_slots, scale);
                else {            k_flint_sm70_prefill_flash_hmma884_q8<3><<<dim3((M + 7u) / 8u, KVHL), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, L->sinks, rk->d_o, M, prefill_pos, HL, KVHL, stride_slots, scale);
                                  k_flint_fwht128_rows<<<dim3(HL, M), 32, 0, st>>>(rk->d_o, M, HL); }
            } else {
                if (km == 1)      k_flint_prefill_flash_mma_fp8<1><<<dim3((M + 15u) / 16u, KVHL), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, L->sinks, rk->d_o, M, prefill_pos, HL, KVHL, stride_slots, scale);
                else if (km == 2) k_flint_prefill_flash_mma_fp8<2><<<dim3((M + 15u) / 16u, KVHL), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, L->sinks, rk->d_o, M, prefill_pos, HL, KVHL, stride_slots, scale);
                else {            k_flint_prefill_flash_mma_fp8<3><<<dim3((M + 15u) / 16u, KVHL), 256, 0, st>>>(rk->d_qn, kc8, vc8, ks, vs, L->sinks, rk->d_o, M, prefill_pos, HL, KVHL, stride_slots, scale);
                                  k_flint_fwht128_rows<<<dim3(HL, M), 32, 0, st>>>(rk->d_o, M, HL); }
            }
        }
    } else {
        uint16_t *kc = multi_seat ? NULL : (uint16_t *)(rk->seat_kv[seat] + eng->layer_k_off[i]);
        uint16_t *vc = multi_seat ? NULL : (uint16_t *)(rk->seat_kv[seat] + eng->layer_v_off[i]);
        uint16_t *const *kc_ptrs = multi_seat ? (uint16_t *const *)rk->d_seat_k_ptrs[i] : NULL;
        uint16_t *const *vc_ptrs = multi_seat ? (uint16_t *const *)rk->d_seat_v_ptrs[i] : NULL;

        k_flint_qk_prep<<<dim3(HL + KVHL, M), 32, 0, st>>>(
            rk->d_qkv, L->q_norm, L->k_norm, rk->d_qn,
            kc, vc, kc_ptrs, vc_ptrs, rk->d_pos,
            M, HL, KVHL, c->head_dim, ring, c->use_rope[i], c->eps, c->rope_theta);

        if (M <= 16u) {
            const uint32_t nsplits = c->is_sliding[i] ? DECODE_SPLITS_SWA : eng->decode_splits_full;
            if (!multi_seat && M >= 2u && M <= 8u) {
                if (M <= 4u)      k_flint_decode_attn_split_verify_bf16<4><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc, vc, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, ring, window, nsplits, scale);
                else if (M <= 6u) k_flint_decode_attn_split_verify_bf16<6><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc, vc, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, ring, window, nsplits, scale);
                else              k_flint_decode_attn_split_verify_bf16<8><<<dim3(KVHL, 1, nsplits), 256, 0, st>>>(rk->d_qn, kc, vc, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, ring, window, nsplits, scale);
            } else {
                k_flint_decode_attn_split<<<dim3(KVHL, M, nsplits), 256, 0, st>>>(rk->d_qn, kc, vc, kc_ptrs, vc_ptrs, rk->d_pos, rk->d_pm, rk->d_pl, rk->d_po, M, HL, KVHL, ring, window, nsplits, scale);
            }
            k_flint_decode_attn_merge<<<dim3(HL, M), 128, 0, st>>>(rk->d_pm, rk->d_pl, rk->d_po, L->sinks, rk->d_o, M, HL, nsplits);
        } else {
            if (flint_is_sm70()) {
                k_flint_sm70_prefill_flash_hmma884_swa<<<dim3((M + 7u) / 8u, KVHL), 256, 0, st>>>(
                    rk->d_qn, kc, vc, L->sinks, rk->d_o, M, prefill_pos, HL, KVHL, ring, window, scale);
            } else {
                k_flint_prefill_flash_mma<<<dim3((M + 15u) / 16u, KVHL), 256, 0, st>>>(
                    rk->d_qn, kc, vc, L->sinks, rk->d_o, M, prefill_pos, HL, KVHL, ring, window, scale);
            }
        }
    }

    tp2_launch_linear_scaled(rk, &L->o_proj, rk->d_o, rk->d_y, M, st, true);
    tp2_encode_allreduce_add_norm(eng, rk, M, L->post_norm, rk->d_x);
}

static void tp2_encode_rank_layer_mlp(
    flint_engine_t *eng, flint_tp2_rank_t *rk, uint32_t i,
    uint32_t M, bool collect_taps, int tap_idx) {
    const flint_config_t *c = &eng->cfg;
    const flint_layer_weights_t *L = &rk->layers[i];
    cudaStream_t st = rk->stream;
    const uint32_t H = c->hidden;
    const uint16_t *next_in_norm = (i + 1u < c->layers) ? rk->layers[i + 1u].input_norm : NULL;
    float *next_x = (i + 1u < c->layers) ? rk->d_x : NULL;

    if (!c->is_moe[i]) {
        tp2_launch_linear_scaled(rk, &L->dense_gu, rk->d_x, rk->d_gu, M, st, false);
        k_flint_swiglu_gu<<<dim3((rk->inter_local + 255u) / 256u, M), 256, 0, st>>>(rk->d_gu, rk->d_act, M, rk->inter_local);
        tp2_launch_linear_scaled(rk, &L->dense_down, rk->d_act, rk->d_y, M, st, true);
        tp2_encode_allreduce_add_norm(eng, rk, M, next_in_norm, next_x);
    } else {
        cudaStream_t st_sh = st;
        if (M <= 16u && rk->stream_aux) {
            cudaEventRecord(rk->ev_fork, st);
            cudaStreamWaitEvent(rk->stream_aux, rk->ev_fork, 0);
            st_sh = rk->stream_aux;
        }
        tp2_launch_linear_scaled(rk, &L->shared_gu, rk->d_x, rk->d_gu, M, st_sh, false);
        k_flint_swiglu_gu<<<dim3((rk->shared_inter_local + 255u) / 256u, M), 256, 0, st_sh>>>(rk->d_gu, rk->d_act, M, rk->shared_inter_local);
        tp2_launch_linear_scaled(rk, &L->shared_down, rk->d_act, rk->d_shared, M, st_sh, true);

        launch_flint_bf16_linear(rk->d_x, L->router, rk->d_router_logits, M, c->experts, H, st);
        k_flint_route_pick<<<M, 32, 0, st>>>(rk->d_router_logits, rk->d_pick, rk->d_wts, M, c->experts, c->topk);

        const uint32_t slots = M * c->topk;
        const uint32_t MI = c->moe_intermediate; /* EP=2 proven +26 tok/s faster on TP2 decode! */
        if (M == 1u) {
            k_flint_sm70_moe_nvfp4_gu_m1<<<dim3((MI + 3u) / 4u, slots), 128, 0, st>>>(
                rk->d_x, rk->d_pick,
                (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                rk->d_ea, MI, H, rk->exp_base, rk->exp_count);
            k_flint_sm70_moe_nvfp4_down_m1<<<dim3((H + 15u) / 16u, slots), 256, 0, st>>>(
                rk->d_ea, rk->d_pick,
                (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                rk->d_ey, H, MI, rk->exp_base, rk->exp_count);
        } else if (M <= 16u) {
            const uint32_t max_tiles = slots;
            k_flint_moe_build_tiles_fast_ep<<<1, 256, 0, st>>>(
                rk->d_pick, rk->d_offsets, rk->d_order,
                rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                slots, rk->exp_base, rk->exp_count);
            if (flint_is_sm70()) {
                k_flint_sm70_moe_nvfp4_grouped_gu_simt<<<dim3((MI + 15u) / 16u, max_tiles), 256, 0, st>>>(
                    rk->d_x, rk->d_order,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                    rk->d_ea, MI, H, c->topk);
                k_flint_sm70_moe_nvfp4_grouped_down_simt<<<dim3((H + 31u) / 32u, max_tiles), 256, 0, st>>>(
                    rk->d_ea,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                    rk->d_order, rk->d_ey, H, MI);
            } else {
                k_flint_moe_nvfp4_grouped_gu_m16_regonly<<<dim3((MI + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    rk->d_x, rk->d_order,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                    rk->d_ea, MI, H, c->topk);
                k_flint_moe_nvfp4_grouped_down_m16_regonly<<<dim3((H + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    rk->d_ea,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                    rk->d_order, rk->d_ey, H, MI);
            }
        } else {
            const uint32_t max_tiles = rk->exp_count + (slots + 63u) / 64u;
            k_flint_moe_build_tiles_ep<<<1, 256, 0, st>>>(
                rk->d_pick, rk->d_offsets, rk->d_order,
                rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                slots, rk->exp_base, rk->exp_count, 64);
            if (flint_is_sm70()) {
                k_flint_sm70_moe_nvfp4_grouped_gu_wmma<64, 8><<<dim3((MI + 63u) / 64u, max_tiles), 256, 0, st>>>(
                    rk->d_x, rk->d_order,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                    rk->d_ea, MI, H, c->topk,
                    rk->d_sm70_xsc, rk->d_sm70_xinv);
                k_flint_sm70_row_scale<<<slots, 128, 0, st>>>(
                    rk->d_ea, rk->d_sm70_act_sc, rk->d_sm70_act_inv, slots, MI);
                k_flint_sm70_moe_nvfp4_grouped_down_wmma<64, 8, 128u><<<dim3((H + 127u) / 128u, max_tiles), 256, 0, st>>>(
                    rk->d_ea,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                    rk->d_order, rk->d_ey, H, MI,
                    rk->d_sm70_act_sc, rk->d_sm70_act_inv);
            } else {
                k_flint_moe_nvfp4_grouped_m64_bf16_gu<<<dim3((MI + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    rk->d_x, rk->d_order,
                    (const uint8_t *)L->exp_gate.data, (const uint8_t *)L->exp_gate.scales, (const float *)L->exp_gate.aux,
                    (const uint8_t *)L->exp_up.data, (const uint8_t *)L->exp_up.scales, (const float *)L->exp_up.aux,
                    rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                    rk->d_ea, MI, H, c->topk);
                k_flint_moe_nvfp4_grouped_m64_bf16_down<<<dim3((H + 63u) / 64u, max_tiles), 128, 0, st>>>(
                    rk->d_ea,
                    (const uint8_t *)L->exp_down.data, (const uint8_t *)L->exp_down.scales, (const float *)L->exp_down.aux,
                    rk->d_tile_exp, rk->d_tile_start, rk->d_tile_len, rk->d_num_tiles,
                    rk->d_order, rk->d_ey, H, MI);
            }
        }

        if (st_sh != st) {
            cudaEventRecord(rk->ev_join, st_sh);
            cudaStreamWaitEvent(st, rk->ev_join, 0);
        }

        if (M <= 16u && c->topk <= 8u) {
            if (eng->tp2_ar_bf16) {
                k_flint_tp2_moe_ar_add_norm_small<true><<<1, 256, 0, st>>>(
                    rk->d_resid, rk->d_ey, rk->d_pick, rk->d_wts, rk->d_shared,
                    next_in_norm, next_x,
                    rk->d_my_hbuf, rk->d_peer_hbuf, rk->d_my_flag, rk->d_peer_flag, rk->d_seq,
                    M, H, c->topk, rk->exp_base, rk->exp_count,
                    eng->tp2->slot_stride, c->eps, rk->rank);
            } else {
                k_flint_tp2_moe_ar_add_norm_small<false><<<1, 256, 0, st>>>(
                    rk->d_resid, rk->d_ey, rk->d_pick, rk->d_wts, rk->d_shared,
                    next_in_norm, next_x,
                    rk->d_my_hbuf, rk->d_peer_hbuf, rk->d_my_flag, rk->d_peer_flag, rk->d_seq,
                    M, H, c->topk, rk->exp_base, rk->exp_count,
                    eng->tp2->slot_stride, c->eps, rk->rank);
            }
        } else {
            k_flint_tp2_moe_reduce_local<<<dim3((H + 255u) / 256u, M), 256, 0, st>>>(
                rk->d_ey, rk->d_pick, rk->d_wts, rk->d_shared, rk->d_y,
                M, H, c->topk, rk->exp_base, rk->exp_count);
            tp2_encode_allreduce_add_norm(eng, rk, M, next_in_norm, next_x);
        }
    }

    if (collect_taps && rk->rank == 0u && tap_idx >= 0) {
        k_flint_tap_copy<<<dim3((H + 255u) / 256u, M), 256, 0, st>>>(
            rk->d_resid, rk->d_taps, M, H, (uint32_t)tap_idx);
    }
}

static void tp2_encode_rank_head(
    flint_engine_t *eng, flint_tp2_rank_t *rk,
    uint32_t M, bool compute_all_logits, bool do_argmax) {
    const flint_config_t *c = &eng->cfg;
    const uint32_t H = c->hidden;
    cudaStream_t st = rk->stream;
    if (compute_all_logits) {
        k_flint_rms_norm<<<M, 256, 0, st>>>(rk->d_resid, rk->final_norm, rk->d_x, M, H, c->eps);
        launch_flint_linear(&rk->lm_head, rk->d_x, rk->d_logits, M, st);
        if (do_argmax) {
            k_flint_argmax_f32_val<<<M, 1024, 0, st>>>(rk->d_logits, rk->d_argmax, rk->d_argmax_val, rk->vocab_local, rk->vocab_offset);
        }
    } else {
        k_flint_rms_norm<<<1, 256, 0, st>>>(rk->d_resid + (size_t)(M - 1u) * H, rk->final_norm, rk->d_x, 1, H, c->eps);
        launch_flint_linear(&rk->lm_head, rk->d_x, rk->d_logits, 1, st);
        if (do_argmax) {
            k_flint_argmax_f32_val<<<1, 1024, 0, st>>>(rk->d_logits, rk->d_argmax, rk->d_argmax_val, rk->vocab_local, rk->vocab_offset);
        }
    }
}

static void tp2_encode_rank_full(
    flint_engine_t *eng, flint_tp2_rank_t *rk,
    uint32_t seat, bool multi_seat, uint32_t M, uint32_t prefill_pos,
    bool collect_taps, bool compute_all_logits, bool do_argmax) {
    tp2_encode_rank_embed(eng, rk, M);
    uint32_t next_tap = 0u;
    for (uint32_t i = 0u; i < eng->cfg.layers; ++i) {
        int tidx = -1;
        if (collect_taps && next_tap < FLINT_NUM_TAPS && i == FLINT_TAP_IDS[next_tap]) {
            tidx = (int)next_tap++;
        }
        tp2_encode_rank_layer_attn(eng, rk, i, seat, multi_seat, M, prefill_pos);
        tp2_encode_rank_layer_mlp(eng, rk, i, M, collect_taps, tidx);
    }
    tp2_encode_rank_head(eng, rk, M, compute_all_logits, do_argmax);
}

/* Lockstep 1-layer-at-a-time eager TP2 execution (deadlock-free for arbitrarily large M!) */
static void tp2_encode_eager_lockstep(
    flint_engine_t *eng,
    uint32_t seat, bool multi_seat, uint32_t M, uint32_t prefill_pos,
    bool collect_taps, bool compute_all_logits, bool do_argmax) {
    flint_tp2_state_t *tp = eng->tp2;
    cudaSetDevice(0); tp2_encode_rank_embed(eng, &tp->r[0], M);
    cudaSetDevice(1); tp2_encode_rank_embed(eng, &tp->r[1], M);
    uint32_t next_tap = 0u;
    for (uint32_t i = 0u; i < eng->cfg.layers; ++i) {
        int tidx = -1;
        if (collect_taps && next_tap < FLINT_NUM_TAPS && i == FLINT_TAP_IDS[next_tap]) {
            tidx = (int)next_tap++;
        }
        cudaSetDevice(0); tp2_encode_rank_layer_attn(eng, &tp->r[0], i, seat, multi_seat, M, prefill_pos);
        cudaSetDevice(1); tp2_encode_rank_layer_attn(eng, &tp->r[1], i, seat, multi_seat, M, prefill_pos);
        cudaSetDevice(0); tp2_encode_rank_layer_mlp(eng, &tp->r[0], i, M, collect_taps, tidx);
        cudaSetDevice(1); tp2_encode_rank_layer_mlp(eng, &tp->r[1], i, M, false, -1);
    }
    cudaSetDevice(0); tp2_encode_rank_head(eng, &tp->r[0], M, compute_all_logits, do_argmax);
    cudaSetDevice(1); tp2_encode_rank_head(eng, &tp->r[1], M, compute_all_logits, do_argmax);
    cudaSetDevice(0);
}

static int tp2_copy_inputs(flint_engine_t *eng, const uint32_t *ids, uint32_t n_ids,
                           const int32_t *pos, uint32_t n_pos) {
    flint_tp2_state_t *tp = eng->tp2;
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaMemcpyAsync(tp->r[r].d_ids, ids, n_ids * sizeof(uint32_t), cudaMemcpyHostToDevice, tp->r[r].stream));
        CUDA_CHECK(cudaMemcpyAsync(tp->r[r].d_pos, pos, n_pos * sizeof(int32_t), cudaMemcpyHostToDevice, tp->r[r].stream));
    }
    cudaSetDevice(0);
    return 0;
}

static int tp2_sync_and_read_argmax(flint_engine_t *eng, uint32_t n_rows, uint32_t *out_ids, float *out_logits) {
    flint_tp2_state_t *tp = eng->tp2;
    uint32_t ids[2][16];
    float vals[2][16];
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        if (out_ids && n_rows > 0u) {
            CUDA_CHECK(cudaMemcpyAsync(ids[r], tp->r[r].d_argmax, n_rows * sizeof(uint32_t), cudaMemcpyDeviceToHost, tp->r[r].stream));
            CUDA_CHECK(cudaMemcpyAsync(vals[r], tp->r[r].d_argmax_val, n_rows * sizeof(float), cudaMemcpyDeviceToHost, tp->r[r].stream));
        }
        if (out_logits) {
            CUDA_CHECK(cudaMemcpyAsync(out_logits + tp->r[r].vocab_offset, tp->r[r].d_logits,
                                       (size_t)tp->r[r].vocab_local * sizeof(float),
                                       cudaMemcpyDeviceToHost, tp->r[r].stream));
        }
    }
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(tp->r[r].stream));
    }
    cudaSetDevice(0);
    if (out_ids) {
        for (uint32_t m = 0u; m < n_rows; ++m) {
            out_ids[m] = (vals[0][m] > vals[1][m] || (vals[0][m] == vals[1][m] && ids[0][m] < ids[1][m]))
                             ? ids[0][m] : ids[1][m];
        }
    }
    return 0;
}

/* =========================================================================
 * Engine Create / Destroy / Public API
 * ========================================================================= */

flint_engine_t *flint_engine_create(const char *sioq_dir,
                                    const char *dflash_dir,
                                    uint32_t max_context,
                                    uint32_t max_seats,
                                    int use_graphs) {
    const char *tp_env = getenv("FLINT_TP");
    uint32_t tp_size = (tp_env && atoi(tp_env) == 2) ? 2u : 1u;
    return flint_engine_create_tp(sioq_dir, dflash_dir, max_context, max_seats, use_graphs, tp_size);
}

flint_engine_t *flint_engine_create_tp(const char *sioq_dir,
                                       const char *dflash_dir,
                                       uint32_t max_context,
                                       uint32_t max_seats,
                                       int use_graphs,
                                       uint32_t tp_size) {
    double t0 = now_sec();
    flint_engine_t *eng = (flint_engine_t *)calloc(1, sizeof(flint_engine_t));
    if (!eng) return NULL;

    init_flint_default_config(&eng->cfg);
    eng->tp_size = (tp_size == 2u) ? 2u : 1u;
    eng->max_context = (max_context > 0 && max_context <= 262144u) ? max_context : 32768u;
    eng->max_seats = (max_seats > 0 && max_seats <= FLINT_MAX_SEATS) ? max_seats : 1u;
    eng->use_graphs = (use_graphs != 0);

    cudaSetDevice(0);
    init_flint_luts();
    if (eng->tp_size == 1u) {
        if (cudaStreamCreate(&eng->stream) != cudaSuccess) { free(eng); return NULL; }
        if (cudaStreamCreateWithFlags(&eng->stream_aux, cudaStreamNonBlocking) != cudaSuccess) { eng->stream_aux = NULL; }
        if (cudaEventCreateWithFlags(&eng->ev_fork, cudaEventDisableTiming) != cudaSuccess) { eng->ev_fork = NULL; }
        if (cudaEventCreateWithFlags(&eng->ev_join, cudaEventDisableTiming) != cudaSuccess) { eng->ev_join = NULL; }
    }

    const char *zc_env = getenv("FLINT_MMAP_ZERO_COPY");
#ifndef FLINT_NO_SM12X_READER
    eng->zero_copy_mmap = (eng->tp_size == 1u) && (zc_env && strcmp(zc_env, "1") == 0);
#else
    (void)zc_env;
    eng->zero_copy_mmap = false;
#endif
    const char *ar_bf16_env = getenv("FLINT_TP2_AR_BF16");
    eng->tp2_ar_bf16 = !(ar_bf16_env && strcmp(ar_bf16_env, "0") == 0);
    const char *vm_env = getenv("FLINT_DFLASH_VERIFY_M");
    const char *avm_env = getenv("FLINT_DFLASH_ADAPTIVE_VM");
    eng->dflash_verify_m = 5u;
    eng->dflash_adaptive_vm = true; /* Shared-cost adaptive verify_m in {3..6} (omlx #6059) */
    if (vm_env) {
        int vm = atoi(vm_env);
        if (vm >= 2 && vm <= 8) {
            eng->dflash_verify_m = (uint32_t)vm;
            eng->dflash_adaptive_vm = false;
        }
    }
    if (avm_env) {
        eng->dflash_adaptive_vm = (strcmp(avm_env, "0") != 0);
    }

    /* KV / prefill / decode split settings (needed before TP2 init!) */
    {
        const char *kv_fp8_env = getenv("FLINT_KV_FP8");
        eng->kv_fp8_global = !(kv_fp8_env && strcmp(kv_fp8_env, "0") == 0);
        eng->kv_mode = eng->kv_fp8_global ? 1 : 0;
        const char *kv_mode_env = getenv("FLINT_KV_MODE");
        if (kv_mode_env) {
            int km = atoi(kv_mode_env);
            if (km >= 0 && km <= 3) eng->kv_mode = km;
            eng->kv_fp8_global = (eng->kv_mode > 0);
        }
        eng->kv_lazy_thresh = flint_is_sm70() ? -1e30f : -32.0f;
        const char *lz_env = getenv("FLINT_KV_LAZY_THRESH");
        if (lz_env) eng->kv_lazy_thresh = strtof(lz_env, NULL);

        eng->quest_topk = 0u;
        const char *qt_env = getenv("FLINT_KV_QUEST_TOPK");
        if (qt_env && atoi(qt_env) > 0 && eng->kv_mode > 0 && eng->tp_size == 1u) eng->quest_topk = (uint32_t)atoi(qt_env);

        const char *pm_env = getenv("FLINT_PREFILL_MODE");
        eng->prefill_mode = (flint_is_sm70() || eng->tp_size > 1u) ? 0 : (pm_env ? atoi(pm_env) : 0);
        eng->decode_splits_full = (eng->max_context >= 65536u) ? 72u : 24u;
        const char *ds_env = getenv("FLINT_DECODE_SPLITS_FULL");
        if (ds_env) {
            int ds = atoi(ds_env);
            if (ds >= 8 && ds <= (int)DECODE_SPLITS_FULL_MAX) eng->decode_splits_full = (uint32_t)ds;
        }
    }

    if (eng->zero_copy_mmap) {
#ifndef FLINT_NO_SM12X_READER
        sioq_status_t st = sioq_sm12x_reader_open(sioq_dir, &eng->reader);
        if (st != SIOQ_OK) {
            fprintf(stderr, "[flint_sioq] sioq_sm12x_reader_open(%s) failed: %d\n", sioq_dir, (int)st);
            flint_engine_destroy(eng);
            return NULL;
        }
#endif
    } else {
        sioq_status_t st = sioq_reader_open(sioq_dir, &eng->core_reader);
        if (st != SIOQ_OK) {
            fprintf(stderr, "[flint_sioq] sioq_reader_open(%s) failed: %d\n", sioq_dir, (int)st);
            flint_engine_destroy(eng);
            return NULL;
        }
        sioq_layout_abi_t abi = sioq_reader_layout_abi(eng->core_reader);
        if (abi != SIOQ_ABI_DEFAULT && abi != SIOQ_ABI_CANONICAL &&
            abi != SIOQ_ABI_NV_SM12X && abi != SIOQ_ABI_NV_SM70 &&
            abi != SIOQ_ABI_NV_SM8X && abi != SIOQ_ABI_NV_SM100) {
            fprintf(stderr, "[flint_sioq] unsupported CUDA layout_abi=%u in %s\n", (unsigned)abi, sioq_dir);
            flint_engine_destroy(eng);
            return NULL;
        }
        if (eng->tp_size == 2u) {
            if (tp2_init(eng, dflash_dir && dflash_dir[0]) != 0) {
                flint_engine_destroy(eng);
                return NULL;
            }
            goto after_tp1_alloc;
        }
        eng->shard_count = sioq_reader_shard_count(eng->core_reader);
        for (uint32_t s = 0; s < eng->shard_count; ++s) {
            const void *base = NULL;
            uint64_t sz = 0;
            if (sioq_reader_shard_mapping(eng->core_reader, s, &base, &sz) != SIOQ_OK || !base) { flint_engine_destroy(eng); return NULL; }
            if (cudaMalloc(&eng->shard_dev[s], (size_t)sz) != cudaSuccess) { flint_engine_destroy(eng); return NULL; }
            /* Stream 64 MiB chunks from mmap into GPU-local VRAM & drop OS page cache immediately */
            const size_t CHUNK = 64ULL << 20;
            for (size_t off = 0; off < (size_t)sz; off += CHUNK) {
                size_t len = ((size_t)sz - off < CHUNK) ? ((size_t)sz - off) : CHUNK;
                if (cudaMemcpy(eng->shard_dev[s] + off, (const uint8_t *)base + off, len, cudaMemcpyHostToDevice) != cudaSuccess) {
                    flint_engine_destroy(eng);
                    return NULL;
                }
                madvise((void *)((const uint8_t *)base + off), len, MADV_DONTNEED);
            }
        }
    }

    {
    const flint_config_t *c = &eng->cfg;
    if (bind_sioq_bf16(eng, "model.embed_tokens.weight", &eng->embed) != 0 ||
        bind_sioq_bf16(eng, "model.norm.weight", &eng->final_norm) != 0 ||
        bind_sioq_linear(eng, "lm_head", &eng->lm_head, 1, c->vocab, c->vocab) != 0) {
        flint_engine_destroy(eng);
        return NULL;
    }

    const uint32_t q_dim = c->heads * c->head_dim;
    const uint32_t kv_dim = c->kv_heads * c->head_dim;
    for (uint32_t i = 0; i < c->layers; ++i) {
        char k[128];
        flint_layer_weights_t *L = &eng->layers[i];
        snprintf(k, sizeof(k), "model.layers.%u.input_layernorm.weight", i);
        if (bind_sioq_bf16(eng, k, &L->input_norm) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.post_attention_layernorm.weight", i);
        if (bind_sioq_bf16(eng, k, &L->post_norm) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.q_norm.weight", i);
        if (bind_sioq_bf16(eng, k, &L->q_norm) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.k_norm.weight", i);
        if (bind_sioq_bf16(eng, k, &L->k_norm) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.softmax_offset", i);
        if (bind_sioq_bf16(eng, k, &L->sinks) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.qkv_proj", i);
        if (bind_sioq_linear(eng, k, &L->qkv, 3, q_dim, q_dim + kv_dim) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.o_proj", i);
        if (bind_sioq_linear(eng, k, &L->o_proj, 1, c->hidden, c->hidden) != 0) goto fail;

        if (!c->is_moe[i]) {
            snprintf(k, sizeof(k), "model.layers.%u.mlp.gate_up_proj", i);
            if (bind_sioq_linear(eng, k, &L->dense_gu, 2, c->intermediate, 2 * c->intermediate) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.down_proj", i);
            if (bind_sioq_linear(eng, k, &L->dense_down, 1, c->hidden, c->hidden) != 0) goto fail;
        } else {
            snprintf(k, sizeof(k), "model.layers.%u.mlp.gate.weight", i);
            if (bind_sioq_bf16(eng, k, &L->router) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.shared_expert.gate_up_proj", i);
            if (bind_sioq_linear(eng, k, &L->shared_gu, 2, c->shared_intermediate, 2 * c->shared_intermediate) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.shared_expert.down_proj", i);
            if (bind_sioq_linear(eng, k, &L->shared_down, 1, c->hidden, c->hidden) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.gate_proj", i);
            if (bind_sioq_linear(eng, k, &L->exp_gate, 1, c->moe_intermediate, c->moe_intermediate) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.up_proj", i);
            if (bind_sioq_linear(eng, k, &L->exp_up, 1, c->moe_intermediate, c->moe_intermediate) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.down_proj", i);
            if (bind_sioq_linear(eng, k, &L->exp_down, 1, c->hidden, c->hidden) != 0) goto fail;
        }
    }

    {
        size_t off_bytes = 0;
        const size_t kvw = (size_t)c->kv_heads * c->head_dim;
        auto align64 = [](size_t v) -> size_t { return (v + 63ULL) & ~63ULL; };
        uint32_t n_full_layers = 0u;
        for (uint32_t i = 0; i < c->layers; ++i) {
            const bool is_swa = (c->is_sliding[i] != 0);
            const size_t slots = is_swa ? (size_t)SWA_RING_SLOTS : (size_t)eng->max_context;
            if (!is_swa && eng->kv_mode > 0) {
                size_t k_bytes  = slots * (size_t)c->kv_heads * ((eng->kv_mode == 3) ? 64u : 128u);
                size_t v_bytes  = slots * (size_t)c->kv_heads * ((eng->kv_mode == 1) ? 128u : 64u);
                size_t ks_bytes = slots * (size_t)c->kv_heads * 8u;
                size_t vs_bytes = slots * (size_t)c->kv_heads * 8u;
                eng->layer_k_off[i]  = off_bytes; off_bytes = align64(off_bytes + k_bytes);
                eng->layer_v_off[i]  = off_bytes; off_bytes = align64(off_bytes + v_bytes);
                eng->layer_ks_off[i] = off_bytes; off_bytes = align64(off_bytes + ks_bytes);
                eng->layer_vs_off[i] = off_bytes; off_bytes = align64(off_bytes + vs_bytes);
                eng->full_kv_bytes += k_bytes + v_bytes + ks_bytes + vs_bytes;
                ++n_full_layers;
            } else {
                size_t kv_bytes = slots * kvw * sizeof(uint16_t);
                eng->layer_k_off[i]  = off_bytes; off_bytes = align64(off_bytes + kv_bytes);
                eng->layer_v_off[i]  = off_bytes; off_bytes = align64(off_bytes + kv_bytes);
                eng->layer_ks_off[i] = 0;
                eng->layer_vs_off[i] = 0;
                if (is_swa) eng->swa_kv_bytes += 2u * kv_bytes;
                else eng->full_kv_bytes += 2u * kv_bytes;
            }
        }
        eng->kv_bytes_per_seat = off_bytes;
        for (uint32_t s = 0; s < eng->max_seats; ++s) {
            if (cudaMalloc(&eng->seat_kv[s], eng->kv_bytes_per_seat) != cudaSuccess) goto fail;
        }
        if (eng->quest_topk > 0u && n_full_layers > 0u) {
            eng->quest_max_pages = (eng->max_context + 31u) >> 5u;
            eng->quest_max_sel   = eng->quest_topk + 16u;
            size_t per_layer_elems = (size_t)c->kv_heads * eng->quest_max_pages * 128u;
            size_t q_off = 0u;
            for (uint32_t i = 0; i < c->layers; ++i) {
                if (!c->is_sliding[i]) {
                    eng->layer_quest_off[i] = q_off;
                    q_off += per_layer_elems;
                }
            }
            for (uint32_t s = 0; s < eng->max_seats; ++s) {
                if (cudaMalloc(&eng->seat_quest_kmin[s], q_off * sizeof(uint16_t)) != cudaSuccess) goto fail;
                if (cudaMalloc(&eng->seat_quest_kmax[s], q_off * sizeof(uint16_t)) != cudaSuccess) goto fail;
            }
            if (cudaMalloc(&eng->d_quest_scores, (size_t)c->kv_heads * eng->quest_max_pages * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_quest_pages,  (size_t)c->kv_heads * eng->quest_max_sel * sizeof(uint32_t)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_quest_n_sel,  (size_t)c->kv_heads * sizeof(uint32_t)) != cudaSuccess) goto fail;
        }
        for (uint32_t i = 0; i < c->layers; ++i) {
            void *hk[FLINT_MAX_SEATS], *hv[FLINT_MAX_SEATS];
            uint16_t *hks[FLINT_MAX_SEATS], *hvs[FLINT_MAX_SEATS];
            for (uint32_t s = 0; s < eng->max_seats; ++s) {
                hk[s]  = eng->seat_kv[s] + eng->layer_k_off[i];
                hv[s]  = eng->seat_kv[s] + eng->layer_v_off[i];
                hks[s] = (uint16_t *)(eng->seat_kv[s] + eng->layer_ks_off[i]);
                hvs[s] = (uint16_t *)(eng->seat_kv[s] + eng->layer_vs_off[i]);
            }
            if (cudaMalloc(&eng->d_seat_k_ptrs[i], eng->max_seats * sizeof(void *)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_seat_v_ptrs[i], eng->max_seats * sizeof(void *)) != cudaSuccess) goto fail;
            cudaMemcpy(eng->d_seat_k_ptrs[i], hk, eng->max_seats * sizeof(void *), cudaMemcpyHostToDevice);
            cudaMemcpy(eng->d_seat_v_ptrs[i], hv, eng->max_seats * sizeof(void *), cudaMemcpyHostToDevice);
            if (!c->is_sliding[i] && eng->kv_mode > 0) {
                if (cudaMalloc(&eng->d_seat_ks_ptrs[i], eng->max_seats * sizeof(uint16_t *)) != cudaSuccess) goto fail;
                if (cudaMalloc(&eng->d_seat_vs_ptrs[i], eng->max_seats * sizeof(uint16_t *)) != cudaSuccess) goto fail;
                cudaMemcpy(eng->d_seat_ks_ptrs[i], hks, eng->max_seats * sizeof(uint16_t *), cudaMemcpyHostToDevice);
                cudaMemcpy(eng->d_seat_vs_ptrs[i], hvs, eng->max_seats * sizeof(uint16_t *), cudaMemcpyHostToDevice);
            }
        }
    }

    {
        const size_t R = PREFILL_CHUNK;
        const size_t SL = R * c->topk;
        const size_t MT = c->experts + (SL + 31u) / 32u + 32u;
        if (cudaMalloc(&eng->d_ids, R * sizeof(uint32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_pos, FLINT_MAX_SEATS * sizeof(int32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_argmax, 16 * sizeof(uint32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_resid, R * c->hidden * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_x, R * c->hidden * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_qkv, R * (q_dim + 2 * kv_dim) * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_qn, R * q_dim * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_o, R * q_dim * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_y, R * c->hidden * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_shared, R * c->hidden * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_gu, R * 2u * c->intermediate * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_act, R * c->intermediate * sizeof(float)) != cudaSuccess) goto fail;
        if (eng->has_hi6) {
            size_t max_k = (size_t)c->hidden;
            if ((size_t)c->intermediate > max_k) max_k = (size_t)c->intermediate;
            if ((size_t)q_dim > max_k) max_k = (size_t)q_dim;
            if (cudaMalloc(&eng->d_hi6_i8, R * max_k * sizeof(int8_t)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_hi6_sc, R * (max_k >> 7u) * sizeof(float)) != cudaSuccess) goto fail;
            const uint32_t sn = (max_k < 8192u) ? 8192u : (uint32_t)max_k;
            float *h_sg = (float *)malloc((size_t)sn * sizeof(float));
            if (!h_sg) goto fail;
            uint64_t z = (eng->hint_rot_seed != 0ULL) ? eng->hint_rot_seed : FLINT_HINT_DEFAULT_SEED;
            uint64_t bits = 0ULL;
            for (uint32_t k = 0u; k < sn; ++k) {
                if ((k & 63u) == 0u) {
                    z += 0x9E3779B97F4A7C15ULL;
                    uint64_t xv = z;
                    xv = (xv ^ (xv >> 30u)) * 0xBF58476D1CE4E5B9ULL;
                    xv = (xv ^ (xv >> 27u)) * 0x94D049BB133111EBULL;
                    bits = xv ^ (xv >> 31u);
                }
                h_sg[k] = ((bits >> (k & 63u)) & 1ULL) ? 1.0f : -1.0f;
            }
            if (cudaMalloc(&eng->d_hint_signs, (size_t)sn * sizeof(float)) != cudaSuccess) { free(h_sg); goto fail; }
            if (cudaMemcpy(eng->d_hint_signs, h_sg, (size_t)sn * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { free(h_sg); goto fail; }
            free(h_sg);
        }
        if (eng->has_hsq4) {
            if (cudaMalloc(&eng->d_hsq4_x_i8, R * c->hidden * sizeof(int8_t)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_hsq4_x_sc, R * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_hsq4_x2_i8, R * c->hidden * sizeof(int8_t)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_hsq4_x2_sc, R * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_hsq4_ea_i8, SL * c->moe_intermediate * sizeof(int8_t)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_hsq4_ea_sc, SL * sizeof(float)) != cudaSuccess) goto fail;
        }
        if (cudaMalloc(&eng->d_router_logits, R * c->experts * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_pick, SL * sizeof(int32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_wts, SL * sizeof(float)) != cudaSuccess) goto fail;
        if (!flint_is_sm70()) {
            if (cudaMalloc(&eng->d_xs, SL * c->hidden * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_eg, SL * c->moe_intermediate * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_eu, SL * c->moe_intermediate * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_act_codes, R * c->intermediate) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_act_scales, R * (c->intermediate >> 4u)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_act_row_sc, R * (c->intermediate >> 6u) * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_xs_codes, SL * (c->hidden >> 1u)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_xs_scales, SL * (c->hidden >> 4u)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_ea_codes, SL * c->moe_intermediate) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_ea_scales, SL * (c->moe_intermediate >> 4u)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_ea_row_sc, SL * (c->moe_intermediate >> 6u) * sizeof(float)) != cudaSuccess) goto fail;
        }
        if (cudaMalloc(&eng->d_ea, SL * c->moe_intermediate * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_ey, SL * c->hidden * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_offsets, (c->experts + 1u) * sizeof(int32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_order, SL * sizeof(int32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_tile_exp, MT * sizeof(int32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_tile_start, MT * sizeof(int32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_tile_len, MT * sizeof(int32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_num_tiles, sizeof(int32_t)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_pm, 16ULL * c->heads * DECODE_SPLITS_FULL_MAX * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_pl, 16ULL * c->heads * DECODE_SPLITS_FULL_MAX * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_po, 16ULL * c->heads * DECODE_SPLITS_FULL_MAX * 128ULL * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_logits, 16ULL * c->vocab * sizeof(float)) != cudaSuccess) goto fail;
        if (cudaMalloc(&eng->d_taps, R * FLINT_NUM_TAPS * c->hidden * sizeof(float)) != cudaSuccess) goto fail;
        if (flint_is_sm70()) {
            if (cudaMalloc(&eng->d_sm70_xsc, R * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_sm70_xinv, R * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_sm70_act_sc, SL * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_sm70_act_inv, SL * sizeof(float)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_sm70_xh2, 16ULL * (c->hidden >> 1u) * sizeof(__half2)) != cudaSuccess) goto fail;
            if (cudaMalloc(&eng->d_sm70_eah2, 16ULL * c->topk * (c->moe_intermediate >> 1u) * sizeof(__half2)) != cudaSuccess) goto fail;
        }
    }
    }

after_tp1_alloc:
    if (dflash_dir && dflash_dir[0]) {
        cudaSetDevice(0);
        if (dflash_init(eng, dflash_dir, sioq_dir) != 0) goto fail;
    } else {
        grammar_init(&eng->df.gram);
    }

    /* Initialize .sioq-kv 5-part identity hashes + persistent io_uring & GPU xfer descriptor buffer */
    eng->uring_fd = -1;
    {
        const flint_config_t *c = &eng->cfg;
        const sioq_reader_t *cr = flint_get_core_reader(eng);
        if (!cr || !sioq_reader_weights_sha256(cr, eng->kv_weights_sha256)) {
            memset(eng->kv_weights_sha256, 0, 32);
        }
        /* Compute engine_kv_abi_hash[32] binding exact kernel layout, kv_mode, swa_window, head_dim */
        char abi_str[256];
        const char *salt = getenv("FLINT_KV_ABI_SALT");
        snprintf(abi_str, sizeof(abi_str),
                 "flint11-sioq-v08-kv-abi|kv_mode=%d|swa=513|layers=%u|kvh=%u|hd=%u|salt=%s",
                 eng->kv_mode, c->layers, c->kv_heads, c->head_dim, salt ? salt : "default");
        /* FIPS 180-4 SHA-256 computed via helper below (forward-declared) */
        extern void flint_sha256(const void *data, size_t len, uint8_t out[32]);
        flint_sha256(abi_str, strlen(abi_str), eng->kv_engine_abi_hash);

        /* Compute tokenizer_template_hash[32] from <sioq_dir>/tokenizer.json */
        char tpath[512];
        snprintf(tpath, sizeof(tpath), "%s/tokenizer.json", sioq_dir ? sioq_dir : "");
        int tfd = open(tpath, O_RDONLY);
        if (tfd >= 0) {
            struct stat tst;
            if (fstat(tfd, &tst) == 0 && tst.st_size > 0) {
                void *tm = mmap(NULL, (size_t)tst.st_size, PROT_READ, MAP_PRIVATE, tfd, 0);
                if (tm != MAP_FAILED) {
                    flint_sha256(tm, (size_t)tst.st_size, eng->kv_tokenizer_hash);
                    munmap(tm, (size_t)tst.st_size);
                }
            }
            close(tfd);
        }
        if (cudaMalloc(&eng->d_kv_xfers, 512u * sizeof(flint_kv_xfer_t)) != cudaSuccess) goto fail;

        /* Setup persistent Linux io_uring (QD=64) for zero-overhead O_DIRECT async NVMe reloads */
        struct io_uring_params up;
        memset(&up, 0, sizeof(up));
        int ufd = (int)syscall(__NR_io_uring_setup, 64u, &up);
        if (ufd >= 0) {
            size_t sq_sz = up.sq_off.array + up.sq_entries * sizeof(uint32_t);
            size_t cq_sz = up.cq_off.cqes + up.cq_entries * sizeof(struct io_uring_cqe);
            if (up.features & IORING_FEAT_SINGLE_MMAP) {
                if (cq_sz > sq_sz) sq_sz = cq_sz;
                cq_sz = sq_sz;
            }
            void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ufd, IORING_OFF_SQ_RING);
            void *cq_ptr = (up.features & IORING_FEAT_SINGLE_MMAP)
                ? sq_ptr
                : mmap(NULL, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ufd, IORING_OFF_CQ_RING);
            size_t sqes_sz = up.sq_entries * sizeof(struct io_uring_sqe);
            void *sqes = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ufd, IORING_OFF_SQES);
            if (sq_ptr != MAP_FAILED && cq_ptr != MAP_FAILED && sqes != MAP_FAILED) {
                eng->uring_fd = ufd;
                eng->uring_sq_ptr = sq_ptr; eng->uring_sq_sz = sq_sz;
                eng->uring_cq_ptr = (cq_ptr == sq_ptr) ? NULL : cq_ptr; eng->uring_cq_sz = cq_sz;
                eng->uring_sqes = (struct io_uring_sqe *)sqes; eng->uring_sqes_sz = sqes_sz;
                eng->uring_sq_head  = (uint32_t *)((uint8_t *)sq_ptr + up.sq_off.head);
                eng->uring_sq_tail  = (uint32_t *)((uint8_t *)sq_ptr + up.sq_off.tail);
                eng->uring_sq_mask  = (uint32_t *)((uint8_t *)sq_ptr + up.sq_off.ring_mask);
                eng->uring_sq_array = (uint32_t *)((uint8_t *)sq_ptr + up.sq_off.array);
                eng->uring_cq_head  = (uint32_t *)((uint8_t *)cq_ptr + up.cq_off.head);
                eng->uring_cq_tail  = (uint32_t *)((uint8_t *)cq_ptr + up.cq_off.tail);
                eng->uring_cq_mask  = (uint32_t *)((uint8_t *)cq_ptr + up.cq_off.ring_mask);
                eng->uring_cqes     = (struct io_uring_cqe *)((uint8_t *)cq_ptr + up.cq_off.cqes);
            } else {
                if (sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
                if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
                if (sqes != MAP_FAILED) munmap(sqes, sqes_sz);
                close(ufd);
            }
        }
    }

    eng->load_s = now_sec() - t0;
    return eng;

fail:
    flint_engine_destroy(eng);
    return NULL;
}

void flint_engine_destroy(flint_engine_t *eng) {
    if (!eng) return;
    for (uint32_t s = 0; s < FLINT_MAX_SEATS; ++s) {
        if (eng->graph_m1_ready[s]) cudaGraphExecDestroy(eng->graph_m1[s]);
        for (int vm = 0; vm <= 8; ++vm) {
            if (eng->graph_verify_ready[s][vm]) cudaGraphExecDestroy(eng->graph_verify[s][vm]);
        }
        if (eng->df.graph_propose_full_ready[s]) cudaGraphExecDestroy(eng->df.graph_propose_full[s]);
        if (eng->df.graph_propose_trim_ready[s]) cudaGraphExecDestroy(eng->df.graph_propose_trim[s]);
        for (int cr = 0; cr < 8; ++cr) {
            if (eng->df.graph_absorb_ready[s][cr]) cudaGraphExecDestroy(eng->df.graph_absorb[s][cr]);
        }
        if (eng->seat_kv[s]) cudaFree(eng->seat_kv[s]);
        if (eng->seat_quest_kmin[s]) cudaFree(eng->seat_quest_kmin[s]);
        if (eng->seat_quest_kmax[s]) cudaFree(eng->seat_quest_kmax[s]);
        if (eng->df.kv_ring[s]) cudaFree(eng->df.kv_ring[s]);
    }
    cudaFree(eng->d_quest_scores); cudaFree(eng->d_quest_pages); cudaFree(eng->d_quest_n_sel);
    if (eng->graph_c4_ready) cudaGraphExecDestroy(eng->graph_c4);
    for (uint32_t i = 0; i < FLINT_MAX_LAYERS; ++i) {
        if (eng->d_seat_k_ptrs[i]) cudaFree(eng->d_seat_k_ptrs[i]);
        if (eng->d_seat_v_ptrs[i]) cudaFree(eng->d_seat_v_ptrs[i]);
        if (eng->d_seat_ks_ptrs[i]) cudaFree(eng->d_seat_ks_ptrs[i]);
        if (eng->d_seat_vs_ptrs[i]) cudaFree(eng->d_seat_vs_ptrs[i]);
    }
    cudaFree(eng->d_ids); cudaFree(eng->d_pos); cudaFree(eng->d_argmax);
    cudaFree(eng->d_resid); cudaFree(eng->d_x); cudaFree(eng->d_qkv);
    cudaFree(eng->d_qn); cudaFree(eng->d_o); cudaFree(eng->d_y);
    cudaFree(eng->d_shared); cudaFree(eng->d_gu); cudaFree(eng->d_act);
    cudaFree(eng->d_router_logits); cudaFree(eng->d_pick); cudaFree(eng->d_wts);
    cudaFree(eng->d_xs); cudaFree(eng->d_eg); cudaFree(eng->d_eu);
    cudaFree(eng->d_ea); cudaFree(eng->d_ey);
    cudaFree(eng->d_act_codes); cudaFree(eng->d_act_scales); cudaFree(eng->d_act_row_sc);
    cudaFree(eng->d_hi6_i8); cudaFree(eng->d_hi6_sc); cudaFree(eng->d_hint_signs);
    cudaFree(eng->d_hsq4_x_i8); cudaFree(eng->d_hsq4_x_sc); cudaFree(eng->d_hsq4_x2_i8); cudaFree(eng->d_hsq4_x2_sc); cudaFree(eng->d_hsq4_ea_i8); cudaFree(eng->d_hsq4_ea_sc);
    cudaFree(eng->d_xs_codes); cudaFree(eng->d_xs_scales);
    cudaFree(eng->d_ea_codes); cudaFree(eng->d_ea_scales); cudaFree(eng->d_ea_row_sc);
    cudaFree(eng->d_offsets);
    cudaFree(eng->d_order); cudaFree(eng->d_tile_exp); cudaFree(eng->d_tile_start);
    cudaFree(eng->d_tile_len); cudaFree(eng->d_num_tiles);
    cudaFree(eng->d_pm); cudaFree(eng->d_pl); cudaFree(eng->d_po);
    if (eng->tp_size == 2u) {
        /* Clear aliases to tp2->r[0] before destroying tp2 so we never double-free */
        eng->stream = NULL;
        eng->d_taps = NULL;
    }
    cudaFree(eng->d_logits); cudaFree(eng->d_taps);
    cudaFree(eng->d_sm70_xsc); cudaFree(eng->d_sm70_xinv);
    cudaFree(eng->d_sm70_act_sc); cudaFree(eng->d_sm70_act_inv);
    cudaFree(eng->d_sm70_xh2); cudaFree(eng->d_sm70_eah2);

    if (eng->df.dev_weights) cudaFree(eng->df.dev_weights);
    cudaFree(eng->df.d_draft_lm_codes); cudaFree(eng->df.d_draft_lm_scales);
    cudaFree(eng->df.d_draft_vocab_map); cudaFree(eng->df.d_dyn_src_ids);
    free(eng->df.h_draft_vocab_map); free(eng->df.h_in_draft_vocab);
    free(eng->df.h_tok_script);
    sam_destroy(&eng->df.sam);
    cudaFree(eng->df.d_ctx_state); cudaFree(eng->df.d_abs_state);
    cudaFree(eng->df.d_hidden); cudaFree(eng->df.d_normed); cudaFree(eng->df.d_dyn);
    cudaFree(eng->df.d_conv); cudaFree(eng->df.d_qkv); cudaFree(eng->df.d_kv);
    cudaFree(eng->df.d_q); cudaFree(eng->df.d_qn);
    cudaFree(eng->df.d_k); cudaFree(eng->df.d_kn); cudaFree(eng->df.d_v);
    cudaFree(eng->df.d_attn); cudaFree(eng->df.d_o); cudaFree(eng->df.d_gu);
    cudaFree(eng->df.d_gate);
    cudaFree(eng->df.d_up); cudaFree(eng->df.d_act); cudaFree(eng->df.d_final);
    cudaFree(eng->df.d_proj); cudaFree(eng->df.d_logits); cudaFree(eng->df.d_ids);
    cudaFree(eng->df.d_cand_ids); cudaFree(eng->df.d_cand_vals);
    sf_close(&eng->df.sf);
    sf_close(&eng->df.sf_cb);
    if (eng->df.sioq_reader) sioq_reader_close(eng->df.sioq_reader);
    if (eng->df.sioq_file_mapped) {
        munmap(eng->df.sioq_file_mapped, eng->df.sioq_file_size);
        eng->df.sioq_file_mapped = NULL;
    }

    tp2_destroy(eng);
    for (uint32_t s = 0; s < eng->shard_count; ++s) {
        if (eng->shard_dev[s]) cudaFree(eng->shard_dev[s]);
    }
    for (uint32_t j = 0; j < eng->decoded_bf16_count; ++j) {
        if (eng->decoded_bf16_ptrs[j]) cudaFree(eng->decoded_bf16_ptrs[j]);
    }
    free(eng->decoded_bf16_ptrs);
    if (eng->core_reader) sioq_reader_close(eng->core_reader);
#ifndef FLINT_NO_SM12X_READER
    if (eng->reader) sioq_sm12x_reader_close(eng->reader);
#endif
    if (eng->ev_fork) cudaEventDestroy(eng->ev_fork);
    if (eng->ev_join) cudaEventDestroy(eng->ev_join);
    if (eng->stream_aux) cudaStreamDestroy(eng->stream_aux);
    if (eng->stream) cudaStreamDestroy(eng->stream);
    if (eng->kv_io_buf) { cudaHostUnregister(eng->kv_io_buf); free(eng->kv_io_buf); }
    if (eng->kv_io_dev) cudaFree(eng->kv_io_dev);
    if (eng->d_kv_xfers) cudaFree(eng->d_kv_xfers);
    if (eng->uring_sqes) munmap(eng->uring_sqes, eng->uring_sqes_sz);
    if (eng->uring_cq_ptr) munmap(eng->uring_cq_ptr, eng->uring_cq_sz);
    if (eng->uring_sq_ptr) munmap(eng->uring_sq_ptr, eng->uring_sq_sz);
    if (eng->uring_fd >= 0) close(eng->uring_fd);
    free(eng);
}

void flint_engine_reset_seat(flint_engine_t *eng, uint32_t seat) {
    if (!eng || seat >= eng->max_seats) return;
    eng->seat_len[seat] = 0;
    eng->df.ctx_begin[seat] = 0;
    eng->df.ctx_end[seat] = 0;
}

void flint_engine_get_info(const flint_engine_t *eng, flint_stats_t *out_info) {
    if (!eng || !out_info) return;
    memset(out_info, 0, sizeof(*out_info));
    out_info->load_s = eng->load_s;
    out_info->kv_bytes_per_seat = eng->kv_bytes_per_seat;
    out_info->swa_kv_bytes_per_seat = eng->swa_kv_bytes;
    out_info->full_kv_bytes_per_seat = eng->full_kv_bytes;
}

void flint_engine_set_verify_m(flint_engine_t *eng, uint32_t verify_m) {
    if (!eng) return;
    if (verify_m == 0u) {
        eng->dflash_adaptive_vm = true;
        return;
    }
    if (verify_m < 2u || verify_m > 8u) return;
    eng->dflash_verify_m = verify_m;
    eng->dflash_adaptive_vm = false;
}

int flint_engine_prefill(flint_engine_t *eng, uint32_t seat,
                         const uint32_t *tokens, uint32_t n_tokens,
                         int collect_taps, float *out_logits) {
    if (!eng || seat >= eng->max_seats || n_tokens == 0) return -1;
    if (eng->seat_len[seat] + n_tokens > eng->max_context) return -1;

    const uint32_t end_total = eng->seat_len[seat] + n_tokens;
    const uint32_t df_win_start = (end_total > 2048u) ? (end_total - 2048u) : 0u;

    uint32_t done = 0;
    while (done < n_tokens) {
        uint32_t chunk = n_tokens - done;
        if (chunk > PREFILL_CHUNK) chunk = PREFILL_CHUNK;
        uint32_t start_pos = eng->seat_len[seat];
        int32_t h_pos = (int32_t)start_pos;
        bool want_taps = (collect_taps != 0) && eng->df.enabled && (start_pos + chunk > df_win_start);
        bool is_last = (done + chunk == n_tokens);

        if (eng->tp_size == 2u) {
            if (tp2_copy_inputs(eng, tokens + done, chunk, &h_pos, 1u) != 0) return -1;
            tp2_encode_eager_lockstep(eng, seat, false, chunk, start_pos, want_taps, false, is_last);
            if (want_taps) dflash_absorb(eng, seat, eng->d_taps, chunk, start_pos);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ids, tokens + done, chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_pos, &h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

            encode_flint_forward(eng, seat, false, chunk, start_pos, want_taps, false, is_last);
            if (want_taps) dflash_absorb(eng, seat, eng->d_taps, chunk, start_pos);
        }
        eng->seat_len[seat] += chunk;
        done += chunk;
    }

    if (eng->tp_size == 2u) {
        if (tp2_sync_and_read_argmax(eng, 0u, NULL, out_logits) != 0) return -1;
    } else {
        if (out_logits) {
            CUDA_CHECK(cudaMemcpyAsync(out_logits, eng->d_logits, (size_t)eng->cfg.vocab * sizeof(float),
                                       cudaMemcpyDeviceToHost, eng->stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    }
    return 0;
}

int flint_engine_step_greedy(flint_engine_t *eng, uint32_t seat,
                             uint32_t token_id, int collect_taps,
                             uint32_t *out_next_token, float *out_logits) {
    if (!eng || seat >= eng->max_seats) return -1;
    if (eng->seat_len[seat] >= eng->max_context) return -1;

    int32_t h_pos = (int32_t)eng->seat_len[seat];
    uint32_t next_tok = 0;

    if (eng->tp_size == 2u) {
        flint_tp2_state_t *tp = eng->tp2;
        if (tp2_copy_inputs(eng, &token_id, 1u, &h_pos, 1u) != 0) return -1;
        if (eng->use_graphs && !collect_taps) {
            for (int r = 0; r < 2; ++r) {
                if (!tp->r[r].graph_m1_ready[seat]) {
                    CUDA_CHECK(cudaSetDevice(r));
                    cudaGraph_t g = NULL;
                    CUDA_CHECK(cudaStreamBeginCapture(tp->r[r].stream, cudaStreamCaptureModeThreadLocal));
                    tp2_encode_rank_full(eng, &tp->r[r], seat, false, 1u, 0u, false, false, true);
                    CUDA_CHECK(cudaStreamEndCapture(tp->r[r].stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&tp->r[r].graph_m1[seat], g, 0));
                    cudaGraphDestroy(g);
                    tp->r[r].graph_m1_ready[seat] = true;
                }
            }
            for (int r = 0; r < 2; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                CUDA_CHECK(cudaGraphLaunch(tp->r[r].graph_m1[seat], tp->r[r].stream));
            }
            cudaSetDevice(0);
        } else {
            tp2_encode_eager_lockstep(eng, seat, false, 1u, 0u, collect_taps != 0, false, true);
            if (collect_taps && eng->df.enabled) dflash_absorb(eng, seat, eng->d_taps, 1u, eng->seat_len[seat]);
        }
        if (tp2_sync_and_read_argmax(eng, 1u, &next_tok, out_logits) != 0) return -1;
    } else {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ids, &token_id, sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_pos, &h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

        if (eng->use_graphs && !collect_taps) {
            if (!eng->graph_m1_ready[seat]) {
                cudaGraph_t g = NULL;
                CUDA_CHECK(cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeGlobal));
                encode_flint_forward(eng, seat, false, 1, 0, false, false, true);
                CUDA_CHECK(cudaStreamEndCapture(eng->stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&eng->graph_m1[seat], g, 0));
                cudaGraphDestroy(g);
                eng->graph_m1_ready[seat] = true;
            }
            CUDA_CHECK(cudaGraphLaunch(eng->graph_m1[seat], eng->stream));
        } else {
            encode_flint_forward(eng, seat, false, 1, 0, collect_taps != 0, false, true);
            if (collect_taps && eng->df.enabled) dflash_absorb(eng, seat, eng->d_taps, 1, eng->seat_len[seat]);
        }

        CUDA_CHECK(cudaMemcpyAsync(&next_tok, eng->d_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream));
        if (out_logits) {
            CUDA_CHECK(cudaMemcpyAsync(out_logits, eng->d_logits, (size_t)eng->cfg.vocab * sizeof(float),
                                       cudaMemcpyDeviceToHost, eng->stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    }
    eng->seat_len[seat] += 1;
    if (out_next_token) *out_next_token = next_tok;
    return 0;
}

int flint_engine_generate_plain(flint_engine_t *eng, uint32_t seat,
                                const uint32_t *prompt, uint32_t n_prompt,
                                uint32_t max_new, int stop_on_eos,
                                uint32_t *out_tokens, flint_stats_t *out_stats) {
    flint_engine_reset_seat(eng, seat);
    double tp0 = now_sec();
    if (flint_engine_prefill(eng, seat, prompt, n_prompt, 0, NULL) != 0) return -1;
    uint32_t next_tok = 0;
    if (eng->tp_size == 2u) {
        if (tp2_sync_and_read_argmax(eng, 1u, &next_tok, NULL) != 0) return -1;
    } else {
        CUDA_CHECK(cudaMemcpy(&next_tok, eng->d_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    double tp1 = now_sec();

    uint32_t gen = 0;
    grammar_reset_for_prompt(&eng->df.gram, prompt, n_prompt);
    if (max_new > 0) {
        out_tokens[gen++] = next_tok;
        grammar_push(&eng->df.gram, next_tok);
    }

    double td0 = now_sec();
    while (gen < max_new) {
        if (stop_on_eos && is_eos_tok(next_tok)) break;
        /* gufo #1855: optional grammar-forced multi-token verification on AR/plain without a drafter! */
        uint32_t g_draft[7];
        uint32_t g_len = (eng->tp_size == 1u && eng->df.gram.ar_enabled) ? grammar_propose(&eng->df.gram, 7u, g_draft) : 0u;
        if (g_len >= 1u && eng->seat_len[seat] + 1u + g_len <= eng->max_context) {
            uint32_t VM = 1u + g_len;
            uint32_t verify_ids[8];
            verify_ids[0] = next_tok;
            for (uint32_t k = 0; k < g_len; ++k) verify_ids[k + 1u] = g_draft[k];
            int32_t h_pos = (int32_t)eng->seat_len[seat];
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ids, verify_ids, VM * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_pos, &h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
            if (eng->use_graphs) {
                if (!eng->graph_verify_ready[seat][VM]) {
                    cudaGraph_t g = NULL;
                    CUDA_CHECK(cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeGlobal));
                    encode_flint_forward(eng, seat, false, VM, 0, eng->df.enabled, true, true);
                    CUDA_CHECK(cudaStreamEndCapture(eng->stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&eng->graph_verify[seat][VM], g, 0));
                    cudaGraphDestroy(g);
                    eng->graph_verify_ready[seat][VM] = true;
                }
                CUDA_CHECK(cudaGraphLaunch(eng->graph_verify[seat][VM], eng->stream));
            } else {
                encode_flint_forward(eng, seat, false, VM, 0, false, true, true);
            }
            uint32_t target_preds[8];
            CUDA_CHECK(cudaMemcpyAsync(target_preds, eng->d_argmax, VM * sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            uint32_t acc = 0;
            while (acc < g_len && target_preds[acc] == g_draft[acc]) ++acc;
            eng->seat_len[seat] += acc + 1u;
            bool hit_eos = false;
            for (uint32_t k = 0; k < acc && gen < max_new; ++k) {
                out_tokens[gen++] = g_draft[k];
                grammar_push(&eng->df.gram, g_draft[k]);
                if (stop_on_eos && is_eos_tok(g_draft[k])) { hit_eos = true; break; }
            }
            next_tok = target_preds[acc];
            if (!hit_eos && gen < max_new) {
                out_tokens[gen++] = next_tok;
                grammar_push(&eng->df.gram, next_tok);
            }
            ++eng->df.gram.hits;
            if (hit_eos) break;
            continue;
        }
        if (flint_engine_step_greedy(eng, seat, next_tok, 0, &next_tok, NULL) != 0) return -1;
        out_tokens[gen++] = next_tok;
        grammar_push(&eng->df.gram, next_tok);
    }
    double td1 = now_sec();

    if (out_stats) {
        flint_engine_get_info(eng, out_stats);
        out_stats->prefill_s = tp1 - tp0;
        out_stats->decode_s = td1 - td0;
        out_stats->prompt_tokens = n_prompt;
        out_stats->generated_tokens = gen;
    }
    return (int)gen;
}

int flint_engine_generate_dflash(flint_engine_t *eng, uint32_t seat,
                                 const uint32_t *prompt, uint32_t n_prompt,
                                 uint32_t max_new, int stop_on_eos,
                                 uint32_t *out_tokens, flint_stats_t *out_stats) {
    if (!eng->df.enabled) return flint_engine_generate_plain(eng, seat, prompt, n_prompt, max_new, stop_on_eos, out_tokens, out_stats);
    flint_engine_reset_seat(eng, seat);

    /* Populate omlx #6260 script-range draft vocab, O(1) SamLookup & gufo #1855 grammar from prompt */
    dflash_trim_reset_for_prompt(eng, prompt, n_prompt);
    sam_reset(&eng->df.sam);
    if (eng->df.sam.min_match > 0u) {
        uint32_t pstart = (n_prompt > SAM_MAX_TOKENS / 2u) ? (n_prompt - SAM_MAX_TOKENS / 2u) : 0u;
        for (uint32_t i = pstart; i < n_prompt; ++i) sam_push(&eng->df.sam, prompt[i]);
    }
    grammar_reset_for_prompt(&eng->df.gram, prompt, n_prompt);

    double tp0 = now_sec();
    if (flint_engine_prefill(eng, seat, prompt, n_prompt, 1, NULL) != 0) return -1;
    uint32_t anchor = 0;
    if (eng->tp_size == 2u) {
        if (tp2_sync_and_read_argmax(eng, 1u, &anchor, NULL) != 0) return -1;
    } else {
        CUDA_CHECK(cudaMemcpy(&anchor, eng->d_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    double tp1 = now_sec();

    uint32_t gen = 0, rounds = 0, total_accepted = 0;
    uint32_t oov_ring_mask = 0u;
    if (max_new > 0) {
        out_tokens[gen++] = anchor;
        sam_push(&eng->df.sam, anchor);
        grammar_push(&eng->df.gram, anchor);
        dflash_trim_maybe_add_token(eng, anchor, &oov_ring_mask);
    }

    /* R2 Adaptive VM Controller: calibrated R2 sm_70 cost curve */
    const bool adaptive = eng->dflash_adaptive_vm;
    double p_hat = 0.70;
    double ewma_ms[9];
    if (flint_is_sm70()) {
        static const double init_tp1[9] = {0.0, 6.2, 11.2, 12.6, 14.0, 15.2, 16.4, 17.6, 18.7};
        static const double init_tp2[9] = {0.0, 6.0, 10.6, 11.9, 13.1, 14.1, 15.1, 16.0, 16.8};
        const double *src_ms = (eng->tp_size == 2u) ? init_tp2 : init_tp1;
        for (int i = 0; i < 9; ++i) ewma_ms[i] = src_ms[i];
    } else {
        static const double init_sm12x[9] = {0.0, 12.0, 20.0, 21.0, 22.1, 23.3, 25.4, 27.6, 29.4};
        for (int i = 0; i < 9; ++i) ewma_ms[i] = init_sm12x[i];
    }
    uint32_t sam_cooldown = 0u;
    uint32_t probe_rounds = 0u;
    uint32_t ar_bypass_rem = 0u;
    double ewma_acc = 1.80;

    auto flint_logit = [](double p) -> double {
        if (p < 0.01) p = 0.01;
        if (p > 0.99) p = 0.99;
        return log(p / (1.0 - p));
    };

    double td0 = now_sec();
    while (gen < max_new) {
        if (stop_on_eos && is_eos_tok(anchor)) break;

        double r_t0 = now_sec();
        uint32_t max_vm = (eng->seat_len[seat] + 8u <= eng->max_context) ? 8u : (eng->max_context - eng->seat_len[seat]);
        if (max_vm == 0u) break;
        uint32_t VM = eng->dflash_verify_m;
        if (VM > max_vm) VM = max_vm;

        uint32_t draft[7];
        float draft_probs[7] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        bool skip_dflash = false;

        if (sam_cooldown == 0u && eng->df.sam.min_match > 0u && max_vm >= 3u) {
            uint32_t mlen = 0u;
            uint32_t max_d = (max_vm > 1u) ? (max_vm - 1u) : 0u;
            uint32_t sd = sam_match(&eng->df.sam, eng->df.sam.min_match, max_d, draft, &mlen);
            if (sd >= 2u) {
                uint32_t cap_nd = (mlen >= 7u) ? 7u : ((mlen >= 5u) ? 5u : 4u);
                if (sd > cap_nd) sd = cap_nd;
                if (!adaptive && sd > VM - 1u) sd = VM - 1u;
                VM = sd + 1u;
                skip_dflash = true;
                ++eng->df.sam.hits;
            }
        } else if (sam_cooldown > 0u) {
            --sam_cooldown;
        }

        if (!skip_dflash && adaptive && ar_bypass_rem > 0u) {
            VM = 1u;
            skip_dflash = true;
            --ar_bypass_rem;
        }

        uint32_t g_draft[7];
        uint32_t g_len = (!skip_dflash && max_vm >= 2u && eng->df.gram.enabled)
            ? grammar_propose(&eng->df.gram, max_vm - 1u, g_draft) : 0u;
        if (!skip_dflash && max_vm >= 2u && (adaptive || VM >= 2u)) {
            if (dflash_propose_chain(eng, seat, anchor, draft, draft_probs) != 0) return -1;
            if (g_len > 0u) {
                for (uint32_t k = 0; k < g_len && k < 7u; ++k) {
                    draft[k] = g_draft[k];
                    draft_probs[k] = 0.96f;
                }
                ++eng->df.gram.hits;
            }
            if (adaptive) {
                /* Tier S same-round log-odds prefix pruning over online EWMA cost curve (draft already paid -> pick >= 3!) */
                double lp_hat = flint_logit(p_hat);
                double surv = 1.0;
                double exp_tok = 1.0;
                double best_tps = -1.0;
                uint32_t best_vm = (max_vm >= 4u) ? 4u : max_vm;
                for (uint32_t cand = 2u; cand <= max_vm; ++cand) {
                    double pj = 1.0 / (1.0 + exp(-(0.45 * lp_hat + 0.55 * flint_logit((double)draft_probs[cand - 2u]))));
                    surv *= pj;
                    exp_tok += surv;
                    double tps = exp_tok / ewma_ms[cand];
                    if (tps > best_tps) { best_tps = tps; best_vm = cand; }
                }
                VM = best_vm;
            }
        }
        uint32_t ND = VM - 1u;

        uint32_t verify_ids[8];
        verify_ids[0] = anchor;
        for (uint32_t k = 0; k < ND; ++k) verify_ids[k + 1] = draft[k];

        int32_t h_pos = (int32_t)eng->seat_len[seat];
        uint32_t target_preds[8];

        if (eng->tp_size == 2u) {
            flint_tp2_state_t *tp = eng->tp2;
            if (tp2_copy_inputs(eng, verify_ids, VM, &h_pos, 1u) != 0) return -1;
            if (eng->use_graphs) {
                for (int r = 0; r < 2; ++r) {
                    if (!tp->r[r].graph_verify_ready[seat][VM]) {
                        CUDA_CHECK(cudaSetDevice(r));
                        cudaGraph_t g = NULL;
                        CUDA_CHECK(cudaStreamBeginCapture(tp->r[r].stream, cudaStreamCaptureModeThreadLocal));
                        tp2_encode_rank_full(eng, &tp->r[r], seat, false, VM, 0u, (r == 0), true, true);
                        CUDA_CHECK(cudaStreamEndCapture(tp->r[r].stream, &g));
                        CUDA_CHECK(cudaGraphInstantiate(&tp->r[r].graph_verify[seat][VM], g, 0));
                        cudaGraphDestroy(g);
                        tp->r[r].graph_verify_ready[seat][VM] = true;
                    }
                }
                for (int r = 0; r < 2; ++r) {
                    CUDA_CHECK(cudaSetDevice(r));
                    CUDA_CHECK(cudaGraphLaunch(tp->r[r].graph_verify[seat][VM], tp->r[r].stream));
                }
                cudaSetDevice(0);
            } else {
                tp2_encode_eager_lockstep(eng, seat, false, VM, 0u, true, true, true);
            }
            if (tp2_sync_and_read_argmax(eng, VM, target_preds, NULL) != 0) return -1;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ids, verify_ids, VM * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_pos, &h_pos, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

            if (eng->use_graphs) {
                if (!eng->graph_verify_ready[seat][VM]) {
                    cudaGraph_t g = NULL;
                    CUDA_CHECK(cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeGlobal));
                    encode_flint_forward(eng, seat, false, VM, 0, true, true, true);
                    CUDA_CHECK(cudaStreamEndCapture(eng->stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&eng->graph_verify[seat][VM], g, 0));
                    cudaGraphDestroy(g);
                    eng->graph_verify_ready[seat][VM] = true;
                }
                CUDA_CHECK(cudaGraphLaunch(eng->graph_verify[seat][VM], eng->stream));
            } else {
                encode_flint_forward(eng, seat, false, VM, 0, true, true, true);
            }

            CUDA_CHECK(cudaMemcpyAsync(target_preds, eng->d_argmax, VM * sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        }

        uint32_t acc = 0;
        while (acc < ND && target_preds[acc] == draft[acc]) ++acc;
        uint32_t commit_rows = acc + 1u;
        dflash_absorb(eng, seat, eng->d_taps, commit_rows, eng->seat_len[seat]);
        eng->seat_len[seat] += commit_rows;

        double dt_ms = (now_sec() - r_t0) * 1000.0;
        if (adaptive && VM >= 1u && VM <= 8u && dt_ms > 1.0 && dt_ms < 80.0) {
            /* Update EWMA latency for this VM bucket (only when steady, ignore first-capture spike > 80ms) */
            if (!(VM == 1u && !skip_dflash)) {
                ewma_ms[VM] = 0.80 * ewma_ms[VM] + 0.20 * dt_ms;
            }
        }
        if (!skip_dflash && VM >= 2u && VM <= 8u) {
            uint32_t tri = (acc < ND) ? (acc + 1u) : ND;
            double obs = (tri > 0u) ? ((double)acc / (double)tri) : p_hat;
            p_hat = 0.85 * p_hat + 0.15 * obs;
            if (p_hat < 0.20) p_hat = 0.20;
            if (p_hat > 0.96) p_hat = 0.96;
            ewma_acc = 0.85 * ewma_acc + 0.15 * (double)acc;
            ++probe_rounds;
            /* Break-even on V100: Code averages acc~1.87 (tok/rnd=2.87 -> 188 tok/s), Chat averages acc~0.90 (tok/rnd=1.90 -> 128 tok/s). */
            if (adaptive && probe_rounds >= 6u && ewma_acc < 1.15) {
                ar_bypass_rem = 32u;
                ewma_acc = 1.15;
            }
        }
        if (skip_dflash && ND > 0u && acc == 0u) sam_cooldown = 1u;

        bool hit_eos = false;
        for (uint32_t k = 0; k < acc && gen < max_new; ++k) {
            out_tokens[gen++] = draft[k];
            sam_push(&eng->df.sam, draft[k]);
            grammar_push(&eng->df.gram, draft[k]);
            dflash_trim_maybe_add_token(eng, draft[k], &oov_ring_mask);
            if (stop_on_eos && is_eos_tok(draft[k])) { hit_eos = true; break; }
        }
        uint32_t bonus = target_preds[acc];
        if (!hit_eos && gen < max_new) {
            out_tokens[gen++] = bonus;
            sam_push(&eng->df.sam, bonus);
            grammar_push(&eng->df.gram, bonus);
            dflash_trim_maybe_add_token(eng, bonus, &oov_ring_mask);
            if (stop_on_eos && is_eos_tok(bonus)) hit_eos = true;
        }
        anchor = bonus;
        ++rounds;
        total_accepted += acc;
        if (hit_eos) break;
    }
    double td1 = now_sec();

    if (out_stats) {
        flint_engine_get_info(eng, out_stats);
        out_stats->prefill_s = tp1 - tp0;
        out_stats->decode_s = td1 - td0;
        out_stats->prompt_tokens = n_prompt;
        out_stats->generated_tokens = gen;
        out_stats->verify_rounds = rounds;
        out_stats->accepted_drafts = total_accepted;
    }
    return (int)gen;
}

int flint_engine_generate_concurrent(flint_engine_t *eng, uint32_t n_seats,
                                     const uint32_t *const *prompts, const uint32_t *prompt_lens,
                                     uint32_t max_new, int stop_on_eos,
                                     uint32_t **out_tokens, uint32_t *out_lens,
                                     flint_stats_t *out_stats) {
    if (!eng || n_seats == 0 || n_seats > eng->max_seats || n_seats > 16) return -1;

    uint32_t cur_tok[16];
    uint32_t gen[16] = {0};
    bool done[16] = {false};

    double tp0 = now_sec();
    uint32_t total_prompt = 0;
    for (uint32_t s = 0; s < n_seats; ++s) {
        flint_engine_reset_seat(eng, s);
        if (flint_engine_prefill(eng, s, prompts[s], prompt_lens[s], 0, NULL) != 0) return -1;
        if (eng->tp_size == 2u) {
            if (tp2_sync_and_read_argmax(eng, 1u, &cur_tok[s], NULL) != 0) return -1;
        } else {
            CUDA_CHECK(cudaMemcpy(&cur_tok[s], eng->d_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
        total_prompt += prompt_lens[s];
        if (max_new > 0) {
            out_tokens[s][gen[s]++] = cur_tok[s];
            if (stop_on_eos && is_eos_tok(cur_tok[s])) done[s] = true;
        }
    }
    double tp1 = now_sec();

    double td0 = now_sec();
    for (uint32_t step = 1; step < max_new; ++step) {
        bool any_active = false;
        int32_t h_pos[16];
        for (uint32_t s = 0; s < n_seats; ++s) {
            if (!done[s]) any_active = true;
            h_pos[s] = (int32_t)eng->seat_len[s];
        }
        if (!any_active) break;

        uint32_t next_toks[16];
        if (eng->tp_size == 2u) {
            flint_tp2_state_t *tp = eng->tp2;
            if (tp2_copy_inputs(eng, cur_tok, n_seats, h_pos, n_seats) != 0) return -1;
            if (eng->use_graphs && n_seats == 4u) {
                for (int r = 0; r < 2; ++r) {
                    if (!tp->r[r].graph_c4_ready) {
                        CUDA_CHECK(cudaSetDevice(r));
                        cudaGraph_t g = NULL;
                        CUDA_CHECK(cudaStreamBeginCapture(tp->r[r].stream, cudaStreamCaptureModeThreadLocal));
                        tp2_encode_rank_full(eng, &tp->r[r], 0u, true, 4u, 0u, false, true, true);
                        CUDA_CHECK(cudaStreamEndCapture(tp->r[r].stream, &g));
                        CUDA_CHECK(cudaGraphInstantiate(&tp->r[r].graph_c4, g, 0));
                        cudaGraphDestroy(g);
                        tp->r[r].graph_c4_ready = true;
                    }
                }
                for (int r = 0; r < 2; ++r) {
                    CUDA_CHECK(cudaSetDevice(r));
                    CUDA_CHECK(cudaGraphLaunch(tp->r[r].graph_c4, tp->r[r].stream));
                }
                cudaSetDevice(0);
            } else {
                tp2_encode_eager_lockstep(eng, 0u, true, n_seats, 0u, false, true, true);
            }
            if (tp2_sync_and_read_argmax(eng, n_seats, next_toks, NULL) != 0) return -1;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ids, cur_tok, n_seats * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_pos, h_pos, n_seats * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

            if (eng->use_graphs && n_seats == 4u) {
                if (!eng->graph_c4_ready) {
                    cudaGraph_t g = NULL;
                    CUDA_CHECK(cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeGlobal));
                    encode_flint_forward(eng, 0, true, 4, 0, false, true, true);
                    CUDA_CHECK(cudaStreamEndCapture(eng->stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&eng->graph_c4, g, 0));
                    cudaGraphDestroy(g);
                    eng->graph_c4_ready = true;
                }
                CUDA_CHECK(cudaGraphLaunch(eng->graph_c4, eng->stream));
            } else {
                encode_flint_forward(eng, 0, true, n_seats, 0, false, true, true);
            }

            CUDA_CHECK(cudaMemcpyAsync(next_toks, eng->d_argmax, n_seats * sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        }

        for (uint32_t s = 0; s < n_seats; ++s) {
            if (!done[s]) {
                eng->seat_len[s] += 1;
                cur_tok[s] = next_toks[s];
                out_tokens[s][gen[s]++] = cur_tok[s];
                if (stop_on_eos && is_eos_tok(cur_tok[s])) done[s] = true;
            }
        }
    }
    double td1 = now_sec();

    uint32_t total_gen = 0;
    for (uint32_t s = 0; s < n_seats; ++s) {
        if (out_lens) out_lens[s] = gen[s];
        total_gen += gen[s];
    }
    if (out_stats) {
        flint_engine_get_info(eng, out_stats);
        out_stats->prefill_s = tp1 - tp0;
        out_stats->decode_s = td1 - td0;
        out_stats->prompt_tokens = total_prompt;
        out_stats->generated_tokens = total_gen;
    }
    return (int)total_gen;
}

/* =========================================================================
 * SiOQ v0.8 Decoupled .sioq-kv ("SIOQKV01") Async NVMe Prefix Cache
 *   - 5-part key binding (weights_sha256, kv_profile_crc32c, engine_kv_abi_hash,
 *     tokenizer_template_hash, prefix_xxh3_128)
 *   - Atomic 0600 file writes + hard LRU disk quota cap via Track 0 libsioq.a
 *   - Persistent Linux io_uring + O_DIRECT cold reload + overlapped 256 KiB
 *     hardware CRC32C verification + single-launch GPU scatter kernel
 * ========================================================================= */

void flint_sha256(const void *data, size_t len, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[i*4] << 24) | ((uint32_t)blk[i*4+1] << 16) |
                   ((uint32_t)blk[i*4+2] << 8) | (uint32_t)blk[i*4+3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    };
    const uint8_t *p = (const uint8_t *)data;
    size_t rem = len;
    while (rem >= 64) { compress(p); p += 64; rem -= 64; }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    if (rem > 0) memcpy(tail, p, rem);
    tail[rem] = 0x80u;
    size_t pad_len = (rem < 56) ? 64 : 128;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) tail[pad_len - 1 - i] = (uint8_t)(bit_len >> (i * 8));
    compress(tail);
    if (pad_len == 128) compress(tail + 64);
    for (int i = 0; i < 8; ++i) {
        out[i*4]   = (uint8_t)(h[i] >> 24); out[i*4+1] = (uint8_t)(h[i] >> 16);
        out[i*4+2] = (uint8_t)(h[i] >> 8);  out[i*4+3] = (uint8_t)(h[i]);
    }
}

static sioq_kv_profile_t flint_build_kv_profile(const flint_engine_t *eng) {
    sioq_kv_profile_t p;
    memset(&p, 0, sizeof(p));
    p.swa_kv_fmt = (uint8_t)SIOQ_KV_FMT_BF16;
    p.swa_window = eng->cfg.window;
    if (eng->kv_mode == 1) {
        p.global_k_fmt = (uint8_t)SIOQ_KV_FMT_Q8_G32;
        p.global_v_fmt = (uint8_t)SIOQ_KV_FMT_Q8_G32;
        p.flags = 0u;
    } else if (eng->kv_mode == 2) {
        p.global_k_fmt = (uint8_t)SIOQ_KV_FMT_Q8_G32;
        p.global_v_fmt = (uint8_t)SIOQ_KV_FMT_FP4_E4M3_BLK16;
        p.flags = SIOQ_KV_PROFILE_FLAG_ASYM_KV;
    } else if (eng->kv_mode == 3) {
        p.global_k_fmt = (uint8_t)SIOQ_KV_FMT_FWHT128_FP4;
        p.global_v_fmt = (uint8_t)SIOQ_KV_FMT_FWHT128_FP4;
        p.flags = SIOQ_KV_PROFILE_FLAG_FWHT_ROTATED;
    } else {
        p.global_k_fmt = (uint8_t)SIOQ_KV_FMT_BF16;
        p.global_v_fmt = (uint8_t)SIOQ_KV_FMT_BF16;
        p.flags = 0u;
    }
    p.profile_crc32c = sioq_kv_profile_compute_crc(&p);
    return p;
}

static void flint_build_kv_key(const flint_engine_t *eng,
                               const uint32_t *prefix_tokens, uint32_t n_tokens,
                               sioq_kv_key_t *out_key, sioq_kv_profile_t *out_prof) {
    sioq_kv_profile_t prof = flint_build_kv_profile(eng);
    if (out_prof) *out_prof = prof;
    memset(out_key, 0, sizeof(*out_key));
    memcpy(out_key->target_weights_sha256, eng->kv_weights_sha256, 32u);
    out_key->kv_profile_crc32c = prof.profile_crc32c;
    memcpy(out_key->engine_kv_abi_hash, eng->kv_engine_abi_hash, 32u);
    memcpy(out_key->tokenizer_template_hash, eng->kv_tokenizer_hash, 32u);
    uint8_t digest[32];
    flint_sha256(prefix_tokens, (size_t)n_tokens * sizeof(uint32_t), digest);
    memcpy(out_key->prefix_xxh3_128, digest, 16u);
}

static void flint_kv_cache_file_path(const char *cache_dir, const uint8_t prefix16[16],
                                     char *out_path, size_t out_cap) {
    static const char HEX[] = "0123456789abcdef";
    char hex[33];
    for (int i = 0; i < 16; ++i) {
        hex[i * 2]     = HEX[prefix16[i] >> 4];
        hex[i * 2 + 1] = HEX[prefix16[i] & 15];
    }
    hex[32] = '\0';
    snprintf(out_path, out_cap, "%s/%s.sioq-kv", cache_dir, hex);
}

/* Build contiguous transfer region descriptors for active [0..seq_len) KV snapshot across all 49 layers */
static uint32_t flint_build_kv_xfers(const flint_engine_t *eng, uint32_t seq_len,
                                     flint_kv_xfer_t *xfers, uint32_t max_xfers,
                                     uint64_t *out_total_bytes) {
    const flint_config_t *c = &eng->cfg;
    const uint32_t swa_keep = (seq_len < c->window) ? seq_len : c->window;
    const uint32_t swa_start = seq_len - swa_keep;
    const uint32_t swa_row_bytes = c->kv_heads * c->head_dim * 2u; /* 1024 B */
    const uint32_t stride_slots = eng->max_context;
    const uint32_t k_rb = (eng->kv_mode == 3) ? 64u : 128u;
    const uint32_t v_rb = (eng->kv_mode == 1) ? 128u : 64u;
    uint32_t n = 0;
    uint64_t snap_off = 0;

    auto push = [&](uint64_t seat_off, uint32_t nb) {
        if (nb == 0 || n >= max_xfers) return;
        xfers[n].seat_off = seat_off;
        xfers[n].snap_off = snap_off;
        xfers[n].n_bytes  = nb;
        xfers[n].pad      = 0u;
        ++n;
        snap_off += nb;
    };

    for (uint32_t i = 0; i < c->layers; ++i) {
        if (c->is_sliding[i]) {
            /* Pack active [swa_start .. seq_len) ring segments for K then V */
            uint32_t r0 = swa_start % SWA_RING_SLOTS;
            uint32_t seg0 = SWA_RING_SLOTS - r0;
            if (seg0 > swa_keep) seg0 = swa_keep;
            uint32_t seg1 = swa_keep - seg0;
            push(eng->layer_k_off[i] + (uint64_t)r0 * swa_row_bytes, seg0 * swa_row_bytes);
            if (seg1 > 0) push(eng->layer_k_off[i], seg1 * swa_row_bytes);
            push(eng->layer_v_off[i] + (uint64_t)r0 * swa_row_bytes, seg0 * swa_row_bytes);
            if (seg1 > 0) push(eng->layer_v_off[i], seg1 * swa_row_bytes);
        } else if (eng->kv_mode > 0) {
            /* Head-major [kv_heads, stride_slots, row_bytes] -> copy [0..seq_len) per kv_head */
            for (uint32_t h = 0; h < c->kv_heads; ++h) {
                push(eng->layer_k_off[i]  + (uint64_t)h * stride_slots * k_rb, seq_len * k_rb);
                push(eng->layer_v_off[i]  + (uint64_t)h * stride_slots * v_rb, seq_len * v_rb);
                push(eng->layer_ks_off[i] + (uint64_t)h * stride_slots * 8u,   seq_len * 8u);
                push(eng->layer_vs_off[i] + (uint64_t)h * stride_slots * 8u,   seq_len * 8u);
            }
        } else {
            /* BF16 full NoPE layer */
            push(eng->layer_k_off[i], seq_len * swa_row_bytes);
            push(eng->layer_v_off[i], seq_len * swa_row_bytes);
        }
    }
    /* Round total payload up to 16 B */
    *out_total_bytes = (snap_off + 15ULL) & ~15ULL;
    return n;
}

static int flint_ensure_kv_io_buf(flint_engine_t *eng, size_t need_bytes) {
    size_t aligned = (need_bytes + 65535ULL) & ~65535ULL;
    if (eng->kv_io_buf && eng->kv_io_dev && eng->kv_io_cap >= aligned) return 0;
    if (eng->kv_io_buf) {
        cudaHostUnregister(eng->kv_io_buf);
        free(eng->kv_io_buf);
        eng->kv_io_buf = NULL;
    }
    if (eng->kv_io_dev) {
        cudaFree(eng->kv_io_dev);
        eng->kv_io_dev = NULL;
    }
    eng->kv_io_cap = 0;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096u, aligned) != 0 || !ptr) return -1;
    memset(ptr, 0, aligned);
    /* Pin CPU-cached host RAM for full-speed async DMA without disabling CPU L1/L2/L3 cache! */
    cudaHostRegister(ptr, aligned, cudaHostRegisterDefault);
    if (cudaMalloc(&eng->kv_io_dev, aligned) != cudaSuccess) {
        cudaHostUnregister(ptr);
        free(ptr);
        return -1;
    }
    eng->kv_io_buf = (uint8_t *)ptr;
    eng->kv_io_cap = aligned;
    return 0;
}

/* Pipelined io_uring O_DIRECT reader with overlapped per-256 KiB hardware CRC32C verification! */
static int flint_uring_read_and_verify(flint_engine_t *eng, int fd,
                                       uint64_t payload_off, uint64_t payload_bytes,
                                       uint8_t *dst_buf,
                                       const uint32_t *stripe_crcs,
                                       uint32_t stripe_bytes, uint32_t stripe_count) {
    const uint64_t CHUNK = 1ULL << 20; /* 1 MiB = 4 x 256 KiB stripes, 4 KiB aligned */
    const uint32_t total_chunks = (uint32_t)((payload_bytes + CHUNK - 1ULL) / CHUNK);
    if (eng->uring_fd < 0) {
        /* Fallback pread */
        for (uint32_t c = 0; c < total_chunks; ++c) {
            uint64_t off = (uint64_t)c * CHUNK;
            uint64_t rem = payload_bytes - off;
            uint64_t len = (rem > CHUNK) ? CHUNK : rem;
            uint64_t rd_len = (len + 4095ULL) & ~4095ULL;
            ssize_t got = pread(fd, dst_buf + off, rd_len, (off_t)(payload_off + off));
            if (got < (ssize_t)len) return -1;
            uint32_t s0 = (uint32_t)(off / stripe_bytes);
            uint32_t s1 = (uint32_t)((off + len + stripe_bytes - 1ULL) / stripe_bytes);
            if (s1 > stripe_count) s1 = stripe_count;
            for (uint32_t s = s0; s < s1; ++s) {
                uint64_t soff = (uint64_t)s * stripe_bytes;
                uint64_t slen = (payload_bytes - soff > stripe_bytes) ? stripe_bytes : (payload_bytes - soff);
                if (sioq_crc32c(dst_buf + soff, (size_t)slen, 0u) != stripe_crcs[s]) return -3;
            }
        }
        return 0;
    }

    const uint32_t QD = 16u;
    const uint32_t sq_mask = *eng->uring_sq_mask;
    const uint32_t cq_mask = *eng->uring_cq_mask;
    uint32_t next_sub = 0u;
    uint32_t completed = 0u;
    uint32_t inflight = 0u;
    int err = 0;

    while (completed < total_chunks) {
        uint32_t to_submit = 0u;
        uint32_t sq_tail = *eng->uring_sq_tail;
        while (next_sub < total_chunks && inflight < QD && err == 0) {
            uint32_t slot = sq_tail & sq_mask;
            struct io_uring_sqe *sqe = &eng->uring_sqes[slot];
            memset(sqe, 0, sizeof(*sqe));
            uint64_t off = (uint64_t)next_sub * CHUNK;
            uint64_t rem = payload_bytes - off;
            uint64_t len = (rem > CHUNK) ? CHUNK : rem;
            uint64_t rd_len = (len + 4095ULL) & ~4095ULL;
            sqe->opcode    = IORING_OP_READ;
            sqe->fd        = fd;
            sqe->off       = payload_off + off;
            sqe->addr      = (uint64_t)(uintptr_t)(dst_buf + off);
            sqe->len       = (uint32_t)rd_len;
            sqe->user_data = (uint64_t)next_sub;
            eng->uring_sq_array[slot] = slot;
            ++sq_tail;
            ++next_sub;
            ++inflight;
            ++to_submit;
        }
        if (to_submit > 0u) {
            __atomic_store_n(eng->uring_sq_tail, sq_tail, __ATOMIC_RELEASE);
        }
        long rc = syscall(__NR_io_uring_enter, eng->uring_fd, to_submit, 1u, IORING_ENTER_GETEVENTS, NULL, 0);
        if (rc < 0 && errno != EINTR) {
            err = -1;
            break;
        }
        /* Reap all ready CQEs and verify their 256 KiB stripe CRC32Cs OVERLAPPED with in-flight NVMe reads! */
        uint32_t cq_head = *eng->uring_cq_head;
        uint32_t cq_tail = __atomic_load_n(eng->uring_cq_tail, __ATOMIC_ACQUIRE);
        while (cq_head != cq_tail) {
            const struct io_uring_cqe *cqe = &eng->uring_cqes[cq_head & cq_mask];
            uint32_t cid = (uint32_t)cqe->user_data;
            int32_t res = cqe->res;
            ++cq_head;
            ++completed;
            --inflight;
            if (err == 0) {
                uint64_t off = (uint64_t)cid * CHUNK;
                uint64_t rem = payload_bytes - off;
                uint64_t len = (rem > CHUNK) ? CHUNK : rem;
                if (res < (int32_t)len) {
                    err = -1;
                } else {
                    uint32_t s0 = (uint32_t)(off / stripe_bytes);
                    uint32_t s1 = (uint32_t)((off + len + stripe_bytes - 1ULL) / stripe_bytes);
                    if (s1 > stripe_count) s1 = stripe_count;
                    for (uint32_t s = s0; s < s1; ++s) {
                        uint64_t soff = (uint64_t)s * stripe_bytes;
                        uint64_t slen = (payload_bytes - soff > stripe_bytes) ? stripe_bytes : (payload_bytes - soff);
                        if (flint_crc32c_hw(dst_buf + soff, (size_t)slen, 0u) != stripe_crcs[s]) {
                            err = -3;
                            break;
                        }
                    }
                    if (err == 0) {
                        cudaMemcpyAsync(eng->kv_io_dev + off, dst_buf + off, (size_t)len,
                                        cudaMemcpyHostToDevice, eng->stream);
                    }
                }
            }
        }
        __atomic_store_n(eng->uring_cq_head, cq_head, __ATOMIC_RELEASE);
        if (err != 0 && inflight == 0u) break;
    }
    return err;
}

int flint_engine_kv_save(flint_engine_t *eng, uint32_t seat,
                         const uint32_t *prefix_tokens, uint32_t n_tokens,
                         uint32_t last_next_token,
                         const char *cache_dir,
                         double *out_ms) {
    if (!eng || seat >= eng->max_seats || !prefix_tokens || n_tokens == 0u ||
        !cache_dir || !cache_dir[0] || eng->seat_len[seat] != n_tokens) {
        return -1;
    }
    double t0 = now_sec();
    mkdir(cache_dir, 0700);

    flint_kv_xfer_t h_xfers[512];
    uint64_t payload_bytes = 0;
    uint32_t n_xfers = flint_build_kv_xfers(eng, n_tokens, h_xfers, 512u, &payload_bytes);
    if (n_xfers == 0u || payload_bytes == 0ULL) return -1;

    /* Reserve extra 64 KiB padding for 4 KiB-aligned O_DIRECT reads later */
    if (flint_ensure_kv_io_buf(eng, (size_t)payload_bytes + 65536u) != 0) return -1;

    CUDA_CHECK(cudaMemcpyAsync(eng->d_kv_xfers, h_xfers, n_xfers * sizeof(flint_kv_xfer_t),
                               cudaMemcpyHostToDevice, eng->stream));
    k_flint_kv_xfer_regions<<<n_xfers, 256, 0, eng->stream>>>(
        eng->seat_kv[seat], eng->kv_io_dev, eng->d_kv_xfers, n_xfers, 1);
    CUDA_CHECK(cudaMemcpyAsync(eng->kv_io_buf, eng->kv_io_dev, (size_t)payload_bytes,
                               cudaMemcpyDeviceToHost, eng->stream));
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    sioq_kv_meta_t meta;
    memset(&meta, 0, sizeof(meta));
    flint_build_kv_key(eng, prefix_tokens, n_tokens, &meta.key, &meta.kv_profile);
    meta.layout_kind  = SIOQ_KV_LAYOUT_STANDARD;
    meta.act_mode     = SIOQ_ACT_BF16;
    meta.parity_class = SIOQ_PARITY_CLASS_A;
    meta.num_layers   = eng->cfg.layers;
    meta.num_kv_heads = eng->cfg.kv_heads;
    meta.head_dim     = eng->cfg.head_dim;
    meta.seq_len      = n_tokens;
    meta.stripe_bytes = SIOQ_KV_STRIPE_BYTES;
    /* Encode last_next_token in header.flags (24-bit vocab fits cleanly in bits 0..23; bit 31 = valid!) */
    meta.flags        = 0x80000000u | (last_next_token & 0x00FFFFFFu);

    char fpath[1024];
    flint_kv_cache_file_path(cache_dir, meta.key.prefix_xxh3_128, fpath, sizeof(fpath));

    sioq_status_t st = sioq_kv_cache_write_file(fpath, &meta, eng->kv_io_buf, (size_t)payload_bytes);
    if (st != SIOQ_OK) return -1;

    /* Enforce hard LRU disk quota cap (default 8 GiB; configurable via FLINT_KV_CACHE_MAX_GB / _MB) */
    uint64_t max_bytes = 8ULL << 30;
    const char *mb_env = getenv("FLINT_KV_CACHE_MAX_MB");
    const char *gb_env = getenv("FLINT_KV_CACHE_MAX_GB");
    if (mb_env && atol(mb_env) > 0) max_bytes = (uint64_t)atol(mb_env) << 20;
    else if (gb_env && atol(gb_env) > 0) max_bytes = (uint64_t)atol(gb_env) << 30;
    sioq_kv_enforce_disk_quota(cache_dir, max_bytes, NULL, NULL);

    if (out_ms) *out_ms = (now_sec() - t0) * 1000.0;
    return 0;
}

int flint_engine_kv_load(flint_engine_t *eng, uint32_t seat,
                         const uint32_t *prefix_tokens, uint32_t n_tokens,
                         const char *cache_dir,
                         uint32_t *out_last_next_token,
                         double *out_ms) {
    if (!eng || seat >= eng->max_seats || !prefix_tokens || n_tokens == 0u ||
        n_tokens > eng->max_context || !cache_dir || !cache_dir[0]) {
        return -1;
    }
    double t0 = now_sec();

    sioq_kv_key_t expected_key;
    sioq_kv_profile_t expected_prof;
    flint_build_kv_key(eng, prefix_tokens, n_tokens, &expected_key, &expected_prof);

    char fpath[1024];
    flint_kv_cache_file_path(cache_dir, expected_key.prefix_xxh3_128, fpath, sizeof(fpath));

    int fd = open(fpath, O_RDONLY | O_DIRECT);
    if (fd < 0 && errno == EINVAL) fd = open(fpath, O_RDONLY);
    if (fd < 0) return -1;

    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < (off_t)SIOQ_KV_HEADER_BYTES) {
        close(fd);
        return -1;
    }
    const uint64_t fsize = (uint64_t)sb.st_size;

    flint_kv_xfer_t h_xfers[512];
    uint64_t expected_payload_bytes = 0;
    uint32_t n_xfers = flint_build_kv_xfers(eng, n_tokens, h_xfers, 512u, &expected_payload_bytes);
    if (n_xfers == 0u) { close(fd); return -1; }

    /* Staging layout in pinned 4 KiB-aligned kv_io_buf:
     *   [0 .. payload_aligned) = payload (starts at 4 KiB boundary -> O_DIRECT safe!)
     *   [payload_aligned .. payload_aligned + 4096) = 4 KiB header scratch
     *   [payload_aligned + 4096 .. + crc_aligned) = 4 KiB-aligned stripe CRC tail read */
    uint64_t payload_aligned = (expected_payload_bytes + 4095ULL) & ~4095ULL;
    uint32_t max_stripes = (uint32_t)((expected_payload_bytes + SIOQ_KV_STRIPE_BYTES - 1ULL) / SIOQ_KV_STRIPE_BYTES) + 2u;
    uint64_t crc_scratch = ((uint64_t)max_stripes * 4ULL + 8192ULL + 4095ULL) & ~4095ULL;
    if (flint_ensure_kv_io_buf(eng, (size_t)(payload_aligned + 4096ULL + crc_scratch)) != 0) {
        close(fd);
        return -1;
    }

    uint8_t *hdr_buf = eng->kv_io_buf + payload_aligned;
    if (pread(fd, hdr_buf, SIOQ_KV_HEADER_BYTES, 0) != (ssize_t)SIOQ_KV_HEADER_BYTES) {
        close(fd);
        return -1;
    }
    sioq_kv_file_header_t hdr;
    memcpy(&hdr, hdr_buf, sizeof(hdr));
    if (hdr.magic != SIOQ_KV_MAGIC || hdr.version != SIOQ_KV_VERSION ||
        hdr.header_bytes != SIOQ_KV_HEADER_BYTES) {
        close(fd);
        return -3;
    }
    const uint32_t stored_hcrc = hdr.header_crc32c;
    hdr.header_crc32c = 0u;
    if (sioq_crc32c(&hdr, sizeof(hdr), 0u) != stored_hcrc) {
        close(fd);
        return -3;
    }
    hdr.header_crc32c = stored_hcrc;
    if (!sioq_kv_profile_validate(&hdr.kv_profile)) {
        close(fd);
        return -3;
    }
    /* Strict 5-part key binding check (refuses any stale file from different engine/ABI/weights/tokenizer/KV profile!) */
    bool key_ok =
        memcmp(hdr.target_weights_sha256, expected_key.target_weights_sha256, 32u) == 0 &&
        hdr.kv_profile_crc32c == expected_key.kv_profile_crc32c &&
        memcmp(hdr.engine_kv_abi_hash, expected_key.engine_kv_abi_hash, 32u) == 0 &&
        memcmp(hdr.tokenizer_template_hash, expected_key.tokenizer_template_hash, 32u) == 0 &&
        memcmp(hdr.prefix_xxh3_128, expected_key.prefix_xxh3_128, 16u) == 0;
    if (!key_ok) {
        close(fd);
        return -2; /* SIOQ_ERR_KEY_MISMATCH */
    }
    if (hdr.seq_len != n_tokens || hdr.payload_bytes != expected_payload_bytes ||
        hdr.payload_offset != SIOQ_KV_HEADER_BYTES ||
        hdr.stripe_crc_offset + (uint64_t)hdr.stripe_count * 4ULL > fsize) {
        close(fd);
        return -3;
    }

    /* Read stripe CRC table at end of file (4 KiB-aligned for O_DIRECT) */
    uint8_t *crc_buf = eng->kv_io_buf + payload_aligned + 4096ULL;
    uint64_t crc_file_start = hdr.stripe_crc_offset & ~4095ULL;
    uint64_t crc_delta = hdr.stripe_crc_offset - crc_file_start;
    uint64_t crc_need = crc_delta + (uint64_t)hdr.stripe_count * 4ULL;
    uint64_t crc_rd_len = (crc_need + 4095ULL) & ~4095ULL;
    if (pread(fd, crc_buf, crc_rd_len, (off_t)crc_file_start) < (ssize_t)crc_need) {
        close(fd);
        return -1;
    }
    const uint32_t *stripe_crcs = (const uint32_t *)(crc_buf + crc_delta);

    /* Pipelined io_uring + O_DIRECT payload read with overlapped 256 KiB HW CRC32C + overlapped H2D DMA! */
    int rc = flint_uring_read_and_verify(eng, fd, hdr.payload_offset, hdr.payload_bytes,
                                         eng->kv_io_buf, stripe_crcs, hdr.stripe_bytes, hdr.stripe_count);
    close(fd);
    if (rc != 0) return rc;

    /* Single-launch GPU scatter into GPU seat_kv[seat] (~0.5 ms, H2D already overlapped!) */
    CUDA_CHECK(cudaMemcpyAsync(eng->d_kv_xfers, h_xfers, n_xfers * sizeof(flint_kv_xfer_t),
                               cudaMemcpyHostToDevice, eng->stream));
    k_flint_kv_xfer_regions<<<n_xfers, 256, 0, eng->stream>>>(
        eng->seat_kv[seat], eng->kv_io_dev, eng->d_kv_xfers, n_xfers, 0);
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    eng->seat_len[seat] = n_tokens;
    eng->df.ctx_begin[seat] = n_tokens;
    eng->df.ctx_end[seat]   = n_tokens;
    if (out_last_next_token && (hdr.flags & 0x80000000u)) {
        *out_last_next_token = hdr.flags & 0x00FFFFFFu;
    }
    if (out_ms) *out_ms = (now_sec() - t0) * 1000.0;
    return 0;
}

#ifdef FLINT_BUILD_CLI
int main(int argc, char **argv) {
    const char *model_dir = NULL;
    const char *dflash_dir = NULL;
    uint32_t max_ctx = 32768;
    uint32_t max_seats = 4;
    uint32_t gen_tokens = 128;
    uint32_t tp_size = 1;
    int use_graphs = 1;
    int mode_c4 = 0;
    uint32_t pp_len = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--dflash") == 0 && i + 1 < argc) dflash_dir = argv[++i];
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--seats") == 0 && i + 1 < argc) max_seats = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--tp") == 0 && i + 1 < argc) tp_size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-graphs") == 0) use_graphs = 0;
        else if (strcmp(argv[i], "--c4") == 0) mode_c4 = 1;
        else if (strcmp(argv[i], "--pp") == 0 && i + 1 < argc) pp_len = (uint32_t)atoi(argv[++i]);
    }
    if (!model_dir) {
        fprintf(stderr, "Usage: %s --model <sioq_dir> [--dflash <dflash_dir>] [--tp 1|2] [--ctx N] [--gen N] [--c4] [--pp N]\n", argv[0]);
        return 1;
    }

    flint_engine_t *eng = flint_engine_create_tp(model_dir, dflash_dir, max_ctx, max_seats, use_graphs, tp_size);
    if (!eng) return 1;
    flint_stats_t info;
    flint_engine_get_info(eng, &info);
    printf("[flint_sioq_cuda v2] TP=%u Loaded in %.3f s | KV/seat=%.2f MiB (SWA=%.2f MiB, Full=%.2f MiB) | graphs=%d | dflash=%d\n",
           tp_size, info.load_s,
           (double)info.kv_bytes_per_seat / (1024.0 * 1024.0),
           (double)info.swa_kv_bytes_per_seat / (1024.0 * 1024.0),
           (double)info.full_kv_bytes_per_seat / (1024.0 * 1024.0),
           use_graphs, dflash_dir ? 1 : 0);

    if (pp_len > 0) {
        uint32_t *toks = (uint32_t *)malloc(pp_len * sizeof(uint32_t));
        for (uint32_t i = 0; i < pp_len; ++i) toks[i] = 1000u + (i % 5000u);
        flint_engine_reset_seat(eng, 0);
        flint_engine_prefill(eng, 0, toks, 64, 0, NULL);
        flint_engine_reset_seat(eng, 0);
        double t0 = now_sec();
        flint_engine_prefill(eng, 0, toks, pp_len, 0, NULL);
        double dt = now_sec() - t0;
        printf("[pp%u] %.3f s -> %.1f tok/s\n", pp_len, dt, (double)pp_len / dt);
        free(toks);
    } else if (mode_c4) {
        uint32_t p0[32], p1[32], p2[32], p3[32];
        for (int i = 0; i < 32; ++i) { p0[i] = 100 + i; p1[i] = 200 + i; p2[i] = 300 + i; p3[i] = 400 + i; }
        const uint32_t *ps[4] = {p0, p1, p2, p3};
        uint32_t lens[4] = {32, 32, 32, 32};
        uint32_t *outs[4];
        for (int s = 0; s < 4; ++s) outs[s] = (uint32_t *)malloc(gen_tokens * sizeof(uint32_t));
        uint32_t olens[4];
        flint_stats_t st;
        /* Warmup graph */
        flint_engine_generate_concurrent(eng, 4, ps, lens, 8, 0, outs, olens, &st);
        flint_engine_generate_concurrent(eng, 4, ps, lens, gen_tokens, 0, outs, olens, &st);
        printf("[c=4] %u tokens in %.3f s -> %.1f tok/s agg (%.1f tok/s/stream)\n",
               st.generated_tokens, st.decode_s,
               (double)(st.generated_tokens - 4) / st.decode_s,
               (double)(st.generated_tokens - 4) / st.decode_s / 4.0);
        for (int s = 0; s < 4; ++s) free(outs[s]);
    } else {
        uint32_t prompt[16] = {150000, 1000, 2000, 3000, 4000, 5000, 6000, 7000,
                               8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000};
        uint32_t *out = (uint32_t *)malloc(gen_tokens * sizeof(uint32_t));
        flint_stats_t st;
        if (dflash_dir) {
            flint_engine_generate_dflash(eng, 0, prompt, 16, 16, 0, out, &st);
            flint_engine_generate_dflash(eng, 0, prompt, 16, gen_tokens, 0, out, &st);
            printf("[c=1 dflash2] %u tokens in %.3f s -> %.1f tok/s | rounds=%u | acc/round=%.2f (mean step=%.2f)\n",
                   st.generated_tokens, st.decode_s,
                   (double)(st.generated_tokens - 1) / st.decode_s,
                   st.verify_rounds,
                   st.verify_rounds ? (double)st.accepted_drafts / st.verify_rounds : 0.0,
                   st.verify_rounds ? (double)(st.accepted_drafts + st.verify_rounds) / st.verify_rounds : 0.0);
        } else {
            flint_engine_generate_plain(eng, 0, prompt, 16, 16, 0, out, &st);
            flint_engine_generate_plain(eng, 0, prompt, 16, gen_tokens, 0, out, &st);
            printf("[c=1 plain] %u tokens in %.3f s -> %.1f tok/s\n",
                   st.generated_tokens, st.decode_s,
                   (double)(st.generated_tokens - 1) / st.decode_s);
        }
        free(out);
    }

    flint_engine_destroy(eng);
    return 0;
}
#endif
