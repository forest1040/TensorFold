// DeepSeek-V4.1-Flash-1214 Reusable RDNA 3.5 (AMD Strix Halo gfx1151) Wave32 Kernel Library.
//
// Targets:
//   - AMD Radeon 8060S (gfx1151, 40 CUs, Wave32, 32 MiB MALL, 256-bit LPDDR5X-8000)
//   - Compiled with: -O3 --offload-arch=gfx1151 -mno-wavefrontsize64 -fno-gpu-rdc -ffp-contract=off
//   - Verified: 0 VGPR spills across every kernel (scratch_segment_fixed_size == 0)

#include "dsv41_gfx1151.h"

#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>

namespace dsv41_hip {

typedef __bf16   bf16x16 __attribute__((ext_vector_type(16)));
typedef float    f32x8   __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4   __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2   __attribute__((ext_vector_type(2)));
typedef uint32_t u32x8   __attribute__((ext_vector_type(8)));

// =========================================================================
// Scalar & Vector Conversion / Cache-Hint Helpers
// =========================================================================

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

__device__ __forceinline__ __bf16 bf16_from_bits(uint16_t h) {
    return __builtin_bit_cast(__bf16, h);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    __half hv = __builtin_bit_cast(__half, h);
    return __half2float(hv);
}

template <bool NT>
__device__ __forceinline__ u32x4 ld_u32x4(const u32x4* __restrict__ p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ u32x2 ld_u32x2(const u32x2* __restrict__ p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ uint32_t ld_u32(const uint32_t* __restrict__ p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ uint16_t ld_u16(const uint16_t* __restrict__ p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ uint8_t ld_u8(const uint8_t* __restrict__ p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

__device__ __forceinline__ bf16x16 frag16_from_lds(const __bf16* p) {
    const u32x4 lo = *reinterpret_cast<const u32x4*>(p);
    const u32x4 hi = *reinterpret_cast<const u32x4*>(p + 8);
    return __builtin_bit_cast(bf16x16, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

// =========================================================================
// 1. Channel-Safe BF16 Dense GEMV (M in {1, 2, 4, 6, 8})
//    4 Wave32s / WG = 128 threads, 1 output row per Wave32.
//    Each lane reads 128-bit (8 BF16) per step -> 512 B coalesced per wave.
// =========================================================================

template <int MAX_M, bool NT, bool STAGGER>
__global__ void __launch_bounds__(128, 4) k_dsv41_bf16_gemv_w32(
    const uint16_t* __restrict__ X_bf16,
    const uint16_t* __restrict__ W_bf16,
    float* __restrict__ Out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride_elems)
{
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + wave_id;
    if (row >= N) return;

    const u32x4* __restrict__ w_row =
        reinterpret_cast<const u32x4*>(W_bf16 + static_cast<size_t>(row) * W_stride_elems);
    const uint32_t k_vec8 = K >> 3u;       // number of 8-BF16 (16 B) vectors along K
    const uint32_t n_chunks = (k_vec8 + 31u) >> 5u; // chunks of 256 BF16 (512 B)
    const uint32_t shift = STAGGER ? (row & 3u) : 0u;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t ch = STAGGER ? ((ci + shift < n_chunks) ? (ci + shift) : (ci + shift - n_chunks)) : ci;
        const uint32_t v_idx = (ch << 5u) + lane;
        if (v_idx < k_vec8) {
            const u32x4 wv = ld_u32x4<NT>(w_row + v_idx);
            const float w0 = __uint_as_float(wv[0] << 16u);
            const float w1 = __uint_as_float(wv[0] & 0xFFFF0000u);
            const float w2 = __uint_as_float(wv[1] << 16u);
            const float w3 = __uint_as_float(wv[1] & 0xFFFF0000u);
            const float w4 = __uint_as_float(wv[2] << 16u);
            const float w5 = __uint_as_float(wv[2] & 0xFFFF0000u);
            const float w6 = __uint_as_float(wv[3] << 16u);
            const float w7 = __uint_as_float(wv[3] & 0xFFFF0000u);

#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (static_cast<uint32_t>(m) < M) {
                    const u32x4 xv = reinterpret_cast<const u32x4*>(
                        X_bf16 + static_cast<size_t>(m) * K)[v_idx];
                    float s = acc[m];
                    s = fmaf(w0, __uint_as_float(xv[0] << 16u), s);
                    s = fmaf(w1, __uint_as_float(xv[0] & 0xFFFF0000u), s);
                    s = fmaf(w2, __uint_as_float(xv[1] << 16u), s);
                    s = fmaf(w3, __uint_as_float(xv[1] & 0xFFFF0000u), s);
                    s = fmaf(w4, __uint_as_float(xv[2] << 16u), s);
                    s = fmaf(w5, __uint_as_float(xv[2] & 0xFFFF0000u), s);
                    s = fmaf(w6, __uint_as_float(xv[3] << 16u), s);
                    s = fmaf(w7, __uint_as_float(xv[3] & 0xFFFF0000u), s);
                    acc[m] = s;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (static_cast<uint32_t>(m) < M) {
            const float total = wave32_sum(acc[m]);
            if (lane == 0u) {
                Out_f32[static_cast<size_t>(m) * N + row] = total;
            }
        }
    }
}

// =========================================================================
// 2. Wave32 2-WG/CU BF16 WMMA Prefill GEMM
//    BM=64, BN=128, BK=32, 256 threads (8 Wave32s = 2 M-waves x 4 N-waves)
//    LDS: smA[64][40] (5 KiB) + smW[128][40] (10 KiB) = 15 KiB -> >= 2 WGs/CU
// =========================================================================

__global__ void __launch_bounds__(256, 2) k_dsv41_bf16_wmma_gemm(
    const uint16_t* __restrict__ X_bf16,
    const uint16_t* __restrict__ W_bf16,
    float* __restrict__ Out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride_elems)
{
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BK = 32u;
    constexpr uint32_t LD = 40u; // 32 + 8 BF16 pad (16 B aligned, bank-conflict-free)

    // 8-tile N-strip MALL swizzle: keeps W strips hot in 32 MiB MALL across M blocks!
    constexpr uint32_t GROUP_N = 8u;
    const uint32_t tiles_n = (N + BN - 1u) / BN;
    const uint32_t tiles_m = (M + BM - 1u) / BM;
    const uint32_t linear_id = blockIdx.y * tiles_n + blockIdx.x;
    const uint32_t group_tiles = GROUP_N * tiles_m;
    const uint32_t grp_id = linear_id / group_tiles;
    const uint32_t in_grp = linear_id % group_tiles;
    const uint32_t first_n = grp_id * GROUP_N;
    const uint32_t cur_gn = (first_n + GROUP_N <= tiles_n) ? GROUP_N : (tiles_n - first_n);
    const uint32_t tile_m = in_grp / cur_gn;
    const uint32_t tile_n = first_n + (in_grp % cur_gn);
    const uint32_t bm      = tile_m * BM;
    const uint32_t bn      = tile_n * BN;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 2u) * 32u; // 0 or 32
    const uint32_t wave_n  = (wave_id & 3u) * 32u;  // 0, 32, 64, 96

    __shared__ alignas(16) __bf16 smA[BM][LD];
    __shared__ alignas(16) __bf16 smW[BN][LD];

    f32x8 acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t a_row = tid >> 2u;       // 0..63
    const uint32_t a_col = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint32_t w_row0 = tid >> 2u;      // 0..63
    const uint32_t w_col  = (tid & 3u) * 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        // Load smA [64][32]: 1 u32x4 per thread
        {
            const uint32_t gm = bm + a_row;
            u32x4 v = {0u, 0u, 0u, 0u};
            if (gm < M && k0 + a_col < K) {
                v = *reinterpret_cast<const u32x4*>(
                    X_bf16 + static_cast<size_t>(gm) * K + k0 + a_col);
            }
            *reinterpret_cast<u32x4*>(&smA[a_row][a_col]) = v;
        }

        // Load smW [128][32]: 2 u32x4 per thread
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t r = w_row0 + pass * 64u;
            const uint32_t gn = bn + r;
            u32x4 v = {0u, 0u, 0u, 0u};
            if (gn < N && k0 + w_col < K) {
                v = *reinterpret_cast<const u32x4*>(
                    W_bf16 + static_cast<size_t>(gn) * W_stride_elems + k0 + w_col);
            }
            *reinterpret_cast<u32x4*>(&smW[r][w_col]) = v;
        }
        __syncthreads();

        // 2 K=16 stages x (2x2 WMMA tiles per wave)
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t ksub = ks * 16u;
            const bf16x16 a0 = frag16_from_lds(&smA[wave_m + 0u + lane16][ksub]);
            const bf16x16 a1 = frag16_from_lds(&smA[wave_m + 16u + lane16][ksub]);
            const bf16x16 b0 = frag16_from_lds(&smW[wave_n + 0u + lane16][ksub]);
            const bf16x16 b1 = frag16_from_lds(&smW[wave_n + 16u + lane16][ksub]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t gn = bn + wave_n + static_cast<uint32_t>(ni) * 16u + lane16;
        if (gn < N) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t gm_base = bm + wave_m + static_cast<uint32_t>(mi) * 16u + half_w;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t gm = gm_base + static_cast<uint32_t>(i) * 2u;
                    if (gm < M) {
                        Out_f32[static_cast<size_t>(gm) * N + gn] = acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

// =========================================================================
// 3. Sparse-Gated 32 MiB MALL Cooperative Prefetch Kernel
//    Pulls 128-byte cachelines into L3/MALL via normal read-only loads.
// =========================================================================

__global__ void __launch_bounds__(256, 4) k_dsv41_mall_prefetch(
    const uint32_t* __restrict__ ptr,
    size_t n_lines128,
    uint32_t* __restrict__ sink_u32)
{
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t line = tid; line < n_lines128; line += stride) {
        // Touch one 32-bit word per 128-byte MALL cacheline (pulling full line into 32 MiB MALL)
        acc ^= ptr[line * 32u];
    }
    // Never write unless impossible condition (keeps loads live with zero global write traffic)
    if (acc == 0xDEADBEEFu && sink_u32 != nullptr) {
        sink_u32[0] = acc;
    }
}

// =========================================================================
// 4. Hot-Tier OCP MXFP4 (E2M1 + UE8M0, G=32) Decode GEMV & WMMA Prefill
//    Pure ALU E2M1 decode (0 LUTs, 0 spills) + exact UE8M0 power-of-2 scale.
// =========================================================================

__device__ __forceinline__ float d_e2m1_to_f32(uint32_t nib) {
    const uint32_t sign = (nib & 8u) << 28u;
    const uint32_t mag  = nib & 7u;
    if (mag == 0u) return 0.0f;
    if (mag == 1u) return __uint_as_float(sign | (126u << 23u));
    const uint32_t exp = (mag >> 1u) + 126u;
    const uint32_t man = (mag & 1u) << 22u;
    return __uint_as_float(sign | (exp << 23u) | man);
}

__device__ __forceinline__ float d_ue8m0_to_f32(uint8_t e) {
    if (e == 0u || e == 255u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

template <int MAX_M, bool NT>
__global__ void __launch_bounds__(128, 4) k_dsv41_mxfp4_gemv_w32(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    float* __restrict__ Out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_code_stride_bytes,
    uint32_t W_scale_stride_bytes)
{
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + wave_id;
    if (row >= N) return;

    const uint32_t n_groups = K >> 5u; // K / 32
    const u32x4* __restrict__ w_row =
        reinterpret_cast<const u32x4*>(W_codes + static_cast<size_t>(row) * W_code_stride_bytes);
    const uint8_t* __restrict__ s_row =
        W_scales + static_cast<size_t>(row) * W_scale_stride_bytes;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t g0 = 0u; g0 < n_groups; g0 += 32u) {
        const uint32_t grp = g0 + lane;
        if (grp < n_groups) {
            // 16 bytes = 32 E2M1 nibbles = 4 uint32_t words
            const u32x4 cw = ld_u32x4<NT>(w_row + grp);
            const float sc = d_ue8m0_to_f32(ld_u8<NT>(s_row + grp));

            // Decode each E2M1 word ONCE and reuse across all M rows (6x fewer decodes for M=6 verify!)
            float gsum[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) gsum[m] = 0.0f;

#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t word = cw[wi];
                const float w0 = d_e2m1_to_f32(word & 0xFu);
                const float w1 = d_e2m1_to_f32((word >> 4u) & 0xFu);
                const float w2 = d_e2m1_to_f32((word >> 8u) & 0xFu);
                const float w3 = d_e2m1_to_f32((word >> 12u) & 0xFu);
                const float w4 = d_e2m1_to_f32((word >> 16u) & 0xFu);
                const float w5 = d_e2m1_to_f32((word >> 20u) & 0xFu);
                const float w6 = d_e2m1_to_f32((word >> 24u) & 0xFu);
                const float w7 = d_e2m1_to_f32((word >> 28u) & 0xFu);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (static_cast<uint32_t>(m) < M) {
                        const u32x4 xv = reinterpret_cast<const u32x4*>(
                            X_bf16 + static_cast<size_t>(m) * K + (static_cast<size_t>(grp) << 5u))[wi];
                        float s = gsum[m];
                        s = fmaf(w0, __uint_as_float(xv[0] << 16u), s);
                        s = fmaf(w1, __uint_as_float(xv[0] & 0xFFFF0000u), s);
                        s = fmaf(w2, __uint_as_float(xv[1] << 16u), s);
                        s = fmaf(w3, __uint_as_float(xv[1] & 0xFFFF0000u), s);
                        s = fmaf(w4, __uint_as_float(xv[2] << 16u), s);
                        s = fmaf(w5, __uint_as_float(xv[2] & 0xFFFF0000u), s);
                        s = fmaf(w6, __uint_as_float(xv[3] << 16u), s);
                        s = fmaf(w7, __uint_as_float(xv[3] & 0xFFFF0000u), s);
                        gsum[m] = s;
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (static_cast<uint32_t>(m) < M) {
                    acc[m] = fmaf(gsum[m], sc, acc[m]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (static_cast<uint32_t>(m) < M) {
            const float total = wave32_sum(acc[m]);
            if (lane == 0u) {
                Out_f32[static_cast<size_t>(m) * N + row] = total;
            }
        }
    }
}

// MXFP4 Wave32 WMMA Prefill GEMM: BM=64, BN=64, BK=64 (2 G=32 groups/stage), 128 threads (4 waves)
// LDS: smA[64][72] (9 KiB) + smW[64][72] (9 KiB) = 18 KiB -> >= 2 WGs/CU, 0 VGPR spills.
__global__ void __launch_bounds__(128, 2) k_dsv41_mxfp4_wmma_gemm(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    float* __restrict__ Out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_code_stride_bytes,
    uint32_t W_scale_stride_bytes)
{
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BK = 64u;
    constexpr uint32_t LD = 72u; // 64 + 8 BF16 pad (16 B aligned, bank-conflict-free)

    // 8-tile N-strip MALL swizzle: keeps W strips hot in 32 MiB MALL across M blocks!
    constexpr uint32_t GROUP_N = 8u;
    const uint32_t tiles_n = (N + BN - 1u) / BN;
    const uint32_t tiles_m = (M + BM - 1u) / BM;
    const uint32_t linear_id = blockIdx.y * tiles_n + blockIdx.x;
    const uint32_t group_tiles = GROUP_N * tiles_m;
    const uint32_t grp_id = linear_id / group_tiles;
    const uint32_t in_grp = linear_id % group_tiles;
    const uint32_t first_n = grp_id * GROUP_N;
    const uint32_t cur_gn = (first_n + GROUP_N <= tiles_n) ? GROUP_N : (tiles_n - first_n);
    const uint32_t tile_m = in_grp / cur_gn;
    const uint32_t tile_n = first_n + (in_grp % cur_gn);
    const uint32_t bm      = tile_m * BM;
    const uint32_t bn      = tile_n * BN;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 32u;

    __shared__ alignas(16) __bf16 smA[BM][LD];
    __shared__ alignas(16) __bf16 smW[BN][LD];

    f32x8 acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t wr = tid >> 1u;          // 0..63
    const uint32_t wg_half = tid & 1u;      // 0 or 1 (each thread unpacks 1 G=32 group -> 32 BF16)

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        // 1. Load smA[64][64]: 128 threads x 4 u32x4 = 512 u32x4 (64 * 64 BF16)
        {
            const uint32_t ar = tid >> 1u;
            const uint32_t ac0 = (tid & 1u) * 32u;
            const uint32_t gm = bm + ar;
#pragma unroll
            for (uint32_t v = 0u; v < 4u; ++v) {
                u32x4 val = {0u, 0u, 0u, 0u};
                if (gm < M && k0 + ac0 + v * 8u < K) {
                    val = *reinterpret_cast<const u32x4*>(
                        X_bf16 + static_cast<size_t>(gm) * K + k0 + ac0 + v * 8u);
                }
                *reinterpret_cast<u32x4*>(&smA[ar][ac0 + v * 8u]) = val;
            }
        }

        // 2. Unpack MXFP4 [64][64] -> smW[64][64] BF16 (exact: E2M1 * 2^e has <= 2 mantissa bits!)
        {
            const uint32_t gn = bn + wr;
            const uint32_t grp = (k0 >> 5u) + wg_half;
            const uint32_t col0 = wg_half * 32u;
            if (gn < N && (grp << 5u) < K) {
                const u32x4 cw = *reinterpret_cast<const u32x4*>(
                    W_codes + static_cast<size_t>(gn) * W_code_stride_bytes + static_cast<size_t>(grp) * 16u);
                const float sc = d_ue8m0_to_f32(
                    W_scales[static_cast<size_t>(gn) * W_scale_stride_bytes + grp]);
#pragma unroll
                for (uint32_t wi = 0u; wi < 4u; ++wi) {
                    const uint32_t word = cw[wi];
                    u32x4 out_v;
#pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const float f0 = d_e2m1_to_f32((word >> (p * 8u)) & 0xFu) * sc;
                        const float f1 = d_e2m1_to_f32((word >> (p * 8u + 4u)) & 0xFu) * sc;
                        const uint32_t b0 = f32_to_bf16_bits_rne(f0);
                        const uint32_t b1 = f32_to_bf16_bits_rne(f1);
                        out_v[p] = b0 | (b1 << 16u);
                    }
                    *reinterpret_cast<u32x4*>(&smW[wr][col0 + wi * 8u]) = out_v;
                }
            } else {
                const u32x4 zero = {0u, 0u, 0u, 0u};
#pragma unroll
                for (uint32_t wi = 0u; wi < 4u; ++wi) {
                    *reinterpret_cast<u32x4*>(&smW[wr][col0 + wi * 8u]) = zero;
                }
            }
        }
        __syncthreads();

        // 3. 4 K=16 stages of Wave32 BF16 WMMA
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t ksub = ks * 16u;
            const bf16x16 a0 = frag16_from_lds(&smA[wave_m + 0u + lane16][ksub]);
            const bf16x16 a1 = frag16_from_lds(&smA[wave_m + 16u + lane16][ksub]);
            const bf16x16 b0 = frag16_from_lds(&smW[wave_n + 0u + lane16][ksub]);
            const bf16x16 b1 = frag16_from_lds(&smW[wave_n + 16u + lane16][ksub]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t gn = bn + wave_n + static_cast<uint32_t>(ni) * 16u + lane16;
        if (gn < N) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t gm_base = bm + wave_m + static_cast<uint32_t>(mi) * 16u + half_w;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t gm = gm_base + static_cast<uint32_t>(i) * 2u;
                    if (gm < M) {
                        Out_f32[static_cast<size_t>(gm) * N + gn] = acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

// =========================================================================
// 5. Cold-Tier SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8=2, stripe32, rate_q4 in {6,8,12})
//    Exact match to dsv41_sioq_cpt.cu LUT, hash, bit-packing, and scale modes!
// =========================================================================

__device__ __constant__ uint8_t CPT_LUT_FP8[64] = {
    0xDDu, 0xDCu, 0xDAu, 0xDAu, 0xD9u, 0xD8u, 0xD8u, 0xD7u,
    0xD6u, 0xD5u, 0xD5u, 0xD4u, 0xD3u, 0xD2u, 0xD2u, 0xD1u,
    0xD1u, 0xD0u, 0xCFu, 0xCEu, 0xCDu, 0xCBu, 0xCAu, 0xC9u,
    0xC8u, 0xC6u, 0xC4u, 0xC2u, 0xBEu, 0xBAu, 0xB2u, 0x00u,
    0x32u, 0x3Au, 0x3Eu, 0x42u, 0x44u, 0x46u, 0x48u, 0x49u,
    0x4Au, 0x4Bu, 0x4Du, 0x4Eu, 0x4Fu, 0x50u, 0x51u, 0x51u,
    0x52u, 0x52u, 0x53u, 0x54u, 0x55u, 0x55u, 0x56u, 0x57u,
    0x58u, 0x58u, 0x59u, 0x5Au, 0x5Au, 0x5Cu, 0x5Du, 0x00u
};

__device__ __forceinline__ uint8_t eval_cpt_fp8_smem(uint16_t state16, const uint8_t* __restrict__ sh_cpt64) {
    const uint32_t u1 = (static_cast<uint32_t>(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = (static_cast<uint32_t>(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return sh_cpt64[u1 + u2];
}

__device__ __forceinline__ float cpt_fp8_to_f32(uint8_t b) {
    if (b == 0u) return 0.0f;
    const uint32_t s  = static_cast<uint32_t>(b & 0x80u) << 24u;
    const uint32_t em = static_cast<uint32_t>(b & 0x7Fu) + (120u << 3u);
    return __uint_as_float(s | (em << 20u));
}

__device__ __forceinline__ uint16_t cpt_fp8_to_bf16_bits(uint8_t b) {
    return static_cast<uint16_t>(__float_as_uint(cpt_fp8_to_f32(b)) >> 16u);
}

template <uint32_t NTHREADS>
__device__ __forceinline__ void init_lut12_fp8(uint8_t* sh_lut12_fp8, uint8_t* sh_cpt64, uint32_t tid) {
    if (tid < 16u) {
        reinterpret_cast<uint32_t*>(sh_cpt64)[tid] = reinterpret_cast<const uint32_t*>(CPT_LUT_FP8)[tid];
    }
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sh_lut12_fp8);
#pragma unroll
    for (uint32_t i = tid; i < 1024u; i += NTHREADS) {
        const uint32_t s = i << 2u;
        const uint32_t b0 = eval_cpt_fp8_smem(static_cast<uint16_t>((s + 0u) << 4u), sh_cpt64);
        const uint32_t b1 = eval_cpt_fp8_smem(static_cast<uint16_t>((s + 1u) << 4u), sh_cpt64);
        const uint32_t b2 = eval_cpt_fp8_smem(static_cast<uint16_t>((s + 2u) << 4u), sh_cpt64);
        const uint32_t b3 = eval_cpt_fp8_smem(static_cast<uint16_t>((s + 3u) << 4u), sh_cpt64);
        dst[i] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
    __syncthreads();
}

template <uint32_t NTHREADS>
__device__ __forceinline__ void init_lut12_bf16_fp8(uint16_t* sh_lut12_bf16, uint8_t* sh_cpt64, uint32_t tid) {
    if (tid < 16u) {
        reinterpret_cast<uint32_t*>(sh_cpt64)[tid] = reinterpret_cast<const uint32_t*>(CPT_LUT_FP8)[tid];
    }
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sh_lut12_bf16);
#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += NTHREADS) {
        const uint32_t s = i << 1u;
        const uint32_t h0 = cpt_fp8_to_bf16_bits(eval_cpt_fp8_smem(static_cast<uint16_t>((s + 0u) << 4u), sh_cpt64));
        const uint32_t h1 = cpt_fp8_to_bf16_bits(eval_cpt_fp8_smem(static_cast<uint16_t>((s + 1u) << 4u), sh_cpt64));
        dst[i] = h0 | (h1 << 16u);
    }
    __syncthreads();
}

template <uint32_t NW, bool NT>
__device__ __forceinline__ void load_sg_words_reg(
    const uint32_t* __restrict__ sg_ptr,
    uint32_t lane,
    uint32_t (&w)[NW])
{
    uint32_t off = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < NW / 4u; ++s) {
        const u32x4 v = ld_u32x4<NT>(reinterpret_cast<const u32x4*>(sg_ptr + off + lane * 4u));
        w[s * 4u + 0u] = v[0];
        w[s * 4u + 1u] = v[1];
        w[s * 4u + 2u] = v[2];
        w[s * 4u + 3u] = v[3];
        off += 128u;
    }
    if constexpr ((NW & 2u) != 0u) {
        const u32x2 v = ld_u32x2<NT>(reinterpret_cast<const u32x2*>(sg_ptr + off + lane * 2u));
        w[(NW & ~3u) + 0u] = v[0];
        w[(NW & ~3u) + 1u] = v[1];
        off += 64u;
    }
    if constexpr ((NW & 1u) != 0u) {
        w[NW - 1u] = ld_u32<NT>(sg_ptr + off + lane);
    }
}

template <bool NT>
__device__ __forceinline__ float sioq_trellis_scale_hip(
    const uint16_t* __restrict__ s_base,
    uint32_t out_r,
    uint32_t rows,
    uint32_t tr,
    uint32_t tc,
    uint32_t tc_cnt,
    uint32_t scale_mode)
{
    if (scale_mode == DSV41_SIOQ_SCALE_ROW_U4_G128) {
        const float sup = f16_bits_to_f32(ld_u16<NT>(s_base + out_r));
        const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
        const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
        const uint8_t b = ld_u8<NT>(u4_base + static_cast<size_t>(out_r) * u4_bytes + (tc >> 1u));
        const uint32_t q = ((tc & 1u) != 0u) ? (static_cast<uint32_t>(b >> 4u) & 0xFu)
                                             : (static_cast<uint32_t>(b) & 0xFu);
        return sup * (static_cast<float>(q + 1u) * (1.0f / 16.0f));
    }
    if (scale_mode == DSV41_SIOQ_SCALE_G128_FP16) {
        return f16_bits_to_f32(ld_u16<NT>(s_base + static_cast<size_t>(out_r) * tc_cnt + tc));
    }
    return f16_bits_to_f32(ld_u16<NT>(s_base + static_cast<size_t>(tr) * tc_cnt + tc));
}

template <bool NT>
__device__ __forceinline__ uint32_t load_sg_word_one(
    const uint32_t* __restrict__ sg_ptr,
    uint32_t nw,
    uint32_t lane,
    uint32_t wi)
{
    const uint32_t q4 = nw & ~3u;
    if (wi < q4) {
        const uint32_t blk = wi >> 2u;
        return ld_u32<NT>(sg_ptr + (blk << 7u) + lane * 4u + (wi & 3u));
    }
    const uint32_t q2 = nw & ~1u;
    if (wi < q2) {
        return ld_u32<NT>(sg_ptr + (q4 << 5u) + lane * 2u + (wi & 1u));
    }
    return ld_u32<NT>(sg_ptr + (q2 << 5u) + lane);
}

// Cold CPT-FP8 Decode GEMV: 128 threads = 1 super-group (32 output rows/WG) x 4-way K-split!
// Launches N/32 WGs (48 WGs for N=1536, 72 WGs for N=2304, 160 WGs for N=5120 -> saturates all 40 CUs!).
// Each of the 4 Wave32s processes K/128/4 trellis rings independently (zero barriers inside K loop!),
// then reduces 4 wave partials in LDS once at epilogue. 0 stack frame, 0 VGPR spills, Occ=16!
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, int MAX_M, bool NT>
__global__ void __launch_bounds__(128, 4) k_dsv41_cpt_fp8_gemv_w32(
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ W_striped,
    const uint16_t* __restrict__ W_scales,
    float* __restrict__ Out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t scale_mode)
{
    __shared__ uint8_t sh_cpt64[64];
    __shared__ uint8_t sh_lut12[4096];
    __shared__ float   sh_x[4][MAX_M][128];
    __shared__ float   sh_part[4][MAX_M][32];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u; // 0..3 (4-way K-split across the 32 rows of blockIdx.x)
    const uint32_t lane    = tid & 31u; // 0..31 (row within super-group)

    init_lut12_fp8<128u>(sh_lut12, sh_cpt64, tid);

    const uint32_t sg_idx   = blockIdx.x;
    const uint32_t out_r    = sg_idx * 32u + lane;
    const uint32_t tc_cnt   = K >> 7u;
    const uint32_t sg_words = 32u * NW;
    const uint32_t tr       = out_r >> 7u;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };

    // Wave wave_id owns tc = wave_id, wave_id + 4, ... (zero cross-wave barriers in K loop!)
    for (uint32_t tc = wave_id; tc < tc_cnt; tc += 4u) {
        const uint32_t k0 = tc << 7u;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (static_cast<uint32_t>(m) < M) {
                const uint16_t* xp = X_bf16 + static_cast<size_t>(m) * K + k0;
                sh_x[wave_id][m][lane + 0u]  = bf16_bits_to_f32(xp[lane + 0u]);
                sh_x[wave_id][m][lane + 32u] = bf16_bits_to_f32(xp[lane + 32u]);
                sh_x[wave_id][m][lane + 64u] = bf16_bits_to_f32(xp[lane + 64u]);
                sh_x[wave_id][m][lane + 96u] = bf16_bits_to_f32(xp[lane + 96u]);
            } else {
                sh_x[wave_id][m][lane + 0u]  = 0.0f;
                sh_x[wave_id][m][lane + 32u] = 0.0f;
                sh_x[wave_id][m][lane + 64u] = 0.0f;
                sh_x[wave_id][m][lane + 96u] = 0.0f;
            }
        }
        // Wave32 executes in lockstep (no __syncthreads needed across independent K-split waves!)
        __builtin_amdgcn_wave_barrier();

        if (out_r < N) {
            const uint32_t* sg_ptr = W_striped + (static_cast<size_t>(sg_idx) * tc_cnt + tc) * sg_words;
            float dot[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) dot[m] = 0.0f;

            // Streaming 2-word register window: keeps VGPRs ~30-60 with 0 spills for all MAX_M!
            uint32_t cur_wi = NW - 1u;
            uint32_t w_hi = load_sg_word_one<NT>(sg_ptr, NW, lane, 0u);
            uint32_t w_lo = load_sg_word_one<NT>(sg_ptr, NW, lane, cur_wi);
            uint32_t end_bit = 0u;
#pragma nounroll
            for (uint32_t g = 0u; g < 32u; ++g) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    end_bit += P[j];
                    const uint32_t bp = TOTAL_BITS - end_bit;
                    const uint32_t wi = bp >> 5u;
                    const uint32_t bo = bp & 31u;
                    if (wi != cur_wi) {
                        w_hi = w_lo;
                        cur_wi = wi;
                        w_lo = load_sg_word_one<NT>(sg_ptr, NW, lane, wi);
                    }
                    const uint32_t val = (bo > 20u)
                        ? __builtin_amdgcn_alignbit(w_hi, w_lo, bo)
                        : (w_lo >> bo);
                    const float wv = cpt_fp8_to_f32(sh_lut12[val & 0x0FFFu]);
                    const uint32_t idx = g * 4u + j;
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        dot[m] = fmaf(wv, sh_x[wave_id][m][idx], dot[m]);
                    }
                }
            }

            const float sc = sioq_trellis_scale_hip<NT>(W_scales, out_r, N, tr, tc, tc_cnt, scale_mode);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                acc[m] = fmaf(dot[m], sc, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        sh_part[wave_id][m][lane] = acc[m];
    }
    __syncthreads();

    if (wave_id == 0u && out_r < N) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (static_cast<uint32_t>(m) < M) {
                const float total = (sh_part[0][m][lane] + sh_part[1][m][lane])
                                  + (sh_part[2][m][lane] + sh_part[3][m][lane]);
                Out_f32[static_cast<size_t>(m) * N + out_r] = total;
            }
        }
    }
}

// Cold CPT-FP8 Wave32 WMMA Prefill GEMM: BM=64, BN=64 (2 super-groups), BK=128 (2 x 64 halves)
// 128 threads (4 waves = 2 M-waves x 2 N-waves).
// LDS: sh_lut12_bf16 (8 KiB) + smA[64][72] (9 KiB) + smW[64][72] (9 KiB) + smSc[64] (256 B) = 26.3 KiB -> 2 WGs/CU!
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_cpt_fp8_half32(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    __bf16* __restrict__ dst_row,
    uint32_t lane)
{
    uint32_t w[NW];
    load_sg_words_reg<NW, false>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };

#pragma unroll
    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        u32x4 out_v;
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            uint32_t base_eb = (G0 + ch * 2u + g2) * STEP4;
            uint32_t h0, h1, h2, h3;
            {
                base_eb += P[0];
                const uint32_t bp = TOTAL_BITS - base_eb;
                const uint32_t wi = bp >> 5u, bo = bp & 31u, wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
                const uint32_t val = (bo > 20u) ? __builtin_amdgcn_alignbit(w[wi1], w[wi], bo) : (w[wi] >> bo);
                h0 = sh_lut12_bf16[val & 0x0FFFu];
            }
            {
                base_eb += P[1];
                const uint32_t bp = TOTAL_BITS - base_eb;
                const uint32_t wi = bp >> 5u, bo = bp & 31u, wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
                const uint32_t val = (bo > 20u) ? __builtin_amdgcn_alignbit(w[wi1], w[wi], bo) : (w[wi] >> bo);
                h1 = sh_lut12_bf16[val & 0x0FFFu];
            }
            {
                base_eb += P[2];
                const uint32_t bp = TOTAL_BITS - base_eb;
                const uint32_t wi = bp >> 5u, bo = bp & 31u, wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
                const uint32_t val = (bo > 20u) ? __builtin_amdgcn_alignbit(w[wi1], w[wi], bo) : (w[wi] >> bo);
                h2 = sh_lut12_bf16[val & 0x0FFFu];
            }
            {
                base_eb += P[3];
                const uint32_t bp = TOTAL_BITS - base_eb;
                const uint32_t wi = bp >> 5u, bo = bp & 31u, wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
                const uint32_t val = (bo > 20u) ? __builtin_amdgcn_alignbit(w[wi1], w[wi], bo) : (w[wi] >> bo);
                h3 = sh_lut12_bf16[val & 0x0FFFu];
            }
            out_v[g2 * 2u + 0u] = h0 | (h1 << 16u);
            out_v[g2 * 2u + 1u] = h2 | (h3 << 16u);
        }
        *reinterpret_cast<u32x4*>(dst_row + ch * 8u) = out_v;
        asm volatile("" ::: "memory");
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__global__ void __launch_bounds__(128, 2) k_dsv41_cpt_fp8_wmma_gemm(
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ W_striped,
    const uint16_t* __restrict__ W_scales,
    float* __restrict__ Out_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t scale_mode)
{
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t LD = 72u;

    __shared__ uint8_t  sh_cpt64[64];
    __shared__ uint16_t sh_lut12_bf16[4096];
    __shared__ alignas(16) __bf16 smA[BM][LD];
    __shared__ alignas(16) __bf16 smW[BN][LD];
    __shared__ float smSc[BN];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t lane16  = lane & 15u;
    const uint32_t half_w  = lane >> 4u;
    const uint32_t wave_m  = (wave_id >> 1u) * 32u;
    const uint32_t wave_n  = (wave_id & 1u) * 32u;

    init_lut12_bf16_fp8<128u>(sh_lut12_bf16, sh_cpt64, tid);

    const uint32_t bm       = blockIdx.y * BM;
    const uint32_t bn       = blockIdx.x * BN;
    const uint32_t sg_base  = blockIdx.x * 2u;
    const uint32_t tc_cnt   = K >> 7u;
    const uint32_t sg_words = 32u * NW;

    f32x8 acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
        if (tid < BN) {
            const uint32_t gn = bn + tid;
            smSc[tid] = (gn < N)
                ? sioq_trellis_scale_hip<false>(W_scales, gn, N, gn >> 7u, tc, tc_cnt, scale_mode)
                : 0.0f;
        }

        f32x8 tile_acc[2][2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                tile_acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        // Process K=128 ring in two K=64 halves to stay inside 26.3 KiB LDS (2 WGs/CU)
#pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t k0 = (tc << 7u) + kh * 64u;
            // Load smA[64][64]
            {
                const uint32_t ar = tid >> 1u;
                const uint32_t ac0 = (tid & 1u) * 32u;
                const uint32_t gm = bm + ar;
#pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    u32x4 val = {0u, 0u, 0u, 0u};
                    if (gm < M) {
                        val = *reinterpret_cast<const u32x4*>(
                            X_bf16 + static_cast<size_t>(gm) * K + k0 + ac0 + v * 8u);
                    }
                    *reinterpret_cast<u32x4*>(&smA[ar][ac0 + v * 8u]) = val;
                }
            }

            // Dequantize 64 rows x 64 cols (4 waves: 2 super-groups x 2 k-quarters of 32)
            {
                const uint32_t r_sg = wave_id & 1u;   // super-group 0 or 1
                const uint32_t kq   = wave_id >> 1u;  // 0 or 1 (32 weights each)
                const uint32_t gn   = bn + r_sg * 32u + lane;
                __bf16* dst = &smW[r_sg * 32u + lane][kq * 32u];
                if (gn < N) {
                    const uint32_t* sg_ptr = W_striped +
                        (static_cast<size_t>(sg_base + r_sg) * tc_cnt + tc) * sg_words;
                    if (kh == 0u) {
                        if (kq == 0u) dequant_cpt_fp8_half32<NW, P0, P1, P2, P3,  0u>(sg_ptr, sh_lut12_bf16, dst, lane);
                        else          dequant_cpt_fp8_half32<NW, P0, P1, P2, P3,  8u>(sg_ptr, sh_lut12_bf16, dst, lane);
                    } else {
                        if (kq == 0u) dequant_cpt_fp8_half32<NW, P0, P1, P2, P3, 16u>(sg_ptr, sh_lut12_bf16, dst, lane);
                        else          dequant_cpt_fp8_half32<NW, P0, P1, P2, P3, 24u>(sg_ptr, sh_lut12_bf16, dst, lane);
                    }
                } else {
                    const u32x4 zero = {0u, 0u, 0u, 0u};
#pragma unroll
                    for (uint32_t c = 0u; c < 4u; ++c) *reinterpret_cast<u32x4*>(dst + c * 8u) = zero;
                }
            }
            __syncthreads();

#pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t ksub = ks * 16u;
                const bf16x16 a0 = frag16_from_lds(&smA[wave_m + 0u + lane16][ksub]);
                const bf16x16 a1 = frag16_from_lds(&smA[wave_m + 16u + lane16][ksub]);
                const bf16x16 b0 = frag16_from_lds(&smW[wave_n + 0u + lane16][ksub]);
                const bf16x16 b1 = frag16_from_lds(&smW[wave_n + 16u + lane16][ksub]);
                tile_acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, tile_acc[0][0]);
                tile_acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, tile_acc[0][1]);
                tile_acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, tile_acc[1][0]);
                tile_acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, tile_acc[1][1]);
            }
            __syncthreads();
        }

        // Fold per-128-K FP32 scale ONCE per ring
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const float sc = smSc[wave_n + static_cast<uint32_t>(ni) * 16u + lane16];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[mi][ni][i] = fmaf(tile_acc[mi][ni][i], sc, acc[mi][ni][i]);
                }
            }
        }
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t gn = bn + wave_n + static_cast<uint32_t>(ni) * 16u + lane16;
        if (gn < N) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t gm_base = bm + wave_m + static_cast<uint32_t>(mi) * 16u + half_w;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t gm = gm_base + static_cast<uint32_t>(i) * 2u;
                    if (gm < M) {
                        Out_f32[static_cast<size_t>(gm) * N + gn] = acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

// =========================================================================
// 6. DeepSeek-V4.1 Core Primitives: RMSNorm, Clamped SwiGLU, Sinkhorn mHC
// =========================================================================

__global__ void __launch_bounds__(256, 4) k_dsv41_rmsnorm_w32(
    const uint16_t* __restrict__ X_bf16,
    const uint16_t* __restrict__ Weight_bf16,
    uint16_t* __restrict__ Out_bf16,
    uint32_t rows,
    uint32_t hidden,
    float eps)
{
    __shared__ float wave_sums[8];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint16_t* x_row = X_bf16 + static_cast<size_t>(r) * hidden;
    uint16_t* out_row     = Out_bf16 + static_cast<size_t>(r) * hidden;

    float ss = 0.0f;
    for (uint32_t c = tid; c < hidden; c += 256u) {
        const float v = bf16_bits_to_f32(x_row[c]);
        ss = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) wave_sums[wave_id] = ss;
    __syncthreads();

    float total = 0.0f;
    if (wave_id == 0u) {
        total = (lane < 8u) ? wave_sums[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0u) wave_sums[0] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    const float inv_rms = wave_sums[0];
    for (uint32_t c = tid; c < hidden; c += 256u) {
        const float v = bf16_bits_to_f32(x_row[c]);
        const float w = bf16_bits_to_f32(Weight_bf16[c]);
        out_row[c] = f32_to_bf16_bits_rne(v * inv_rms * w);
    }
}

__global__ void __launch_bounds__(256, 4) k_dsv41_swiglu_clamped_w32(
    const float* __restrict__ Gate_f32,
    const float* __restrict__ Up_f32,
    const float* __restrict__ Row_weights,
    uint16_t* __restrict__ Out_bf16,
    uint32_t rows,
    uint32_t width,
    float limit)
{
    const size_t total = static_cast<size_t>(rows) * width;
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t r = static_cast<uint32_t>(idx / width);
    const float wt   = (Row_weights != nullptr) ? Row_weights[r] : 1.0f;

    float g = bf16_bits_to_f32(f32_to_bf16_bits_rne(Gate_f32[idx]));
    float u = bf16_bits_to_f32(f32_to_bf16_bits_rne(Up_f32[idx]));
    if (!isnan(g) && g > limit) g = limit;
    if (!isnan(u)) {
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    const float v = (g / (1.0f + expf(-g))) * u * wt;
    Out_bf16[idx] = f32_to_bf16_bits_rne(v);
}

// 4-Stream 20-Iter Sinkhorn-Knopp mHC with [-30, +30] tanh clamp (P14 guardrail!)
__global__ void __launch_bounds__(128, 4) k_dsv41_mhc_sinkhorn_w32(
    const float* __restrict__ Raw_logits,
    const float* __restrict__ Base_bias,
    const float* __restrict__ Scale3,
    float* __restrict__ Out_pre,
    float* __restrict__ Out_post,
    float* __restrict__ Out_comb,
    uint32_t rows,
    uint32_t sinkhorn_iters,
    float hc_eps,
    float post_alpha)
{
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    const float* lg = Raw_logits + static_cast<size_t>(r) * 24u;
    const float a_pre  = Scale3[0];
    const float a_post = Scale3[1];
    const float a_comb = Scale3[2];

    auto safe_tanh = [](float x) -> float {
        const float xc = fminf(fmaxf(x, -30.0f), 30.0f);
        return tanhf(xc);
    };

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float z_pre  = a_pre  * safe_tanh(lg[i])      + Base_bias[i];
        const float z_post = a_post * safe_tanh(lg[4 + i])  + Base_bias[4 + i];
        Out_pre[static_cast<size_t>(r) * 4u + i]  = 1.0f / (1.0f + expf(-z_pre));
        Out_post[static_cast<size_t>(r) * 4u + i] = post_alpha / (1.0f + expf(-z_post));
    }

    // 4x4 doubly-stochastic Sinkhorn-Knopp in registers (16 floats -> 0 spills!)
    float m00, m01, m02, m03;
    float m10, m11, m12, m13;
    float m20, m21, m22, m23;
    float m30, m31, m32, m33;

    auto init_c = [&](int idx) -> float {
        const float z = a_comb * safe_tanh(lg[8 + idx]) + Base_bias[8 + idx];
        return expf(fminf(fmaxf(z, -30.0f), 30.0f));
    };
    m00 = init_c(0);  m01 = init_c(1);  m02 = init_c(2);  m03 = init_c(3);
    m10 = init_c(4);  m11 = init_c(5);  m12 = init_c(6);  m13 = init_c(7);
    m20 = init_c(8);  m21 = init_c(9);  m22 = init_c(10); m23 = init_c(11);
    m30 = init_c(12); m31 = init_c(13); m32 = init_c(14); m33 = init_c(15);

    for (uint32_t it = 0u; it < sinkhorn_iters; ++it) {
        // Row normalize
        const float r0 = 1.0f / (m00 + m01 + m02 + m03 + hc_eps);
        m00 *= r0; m01 *= r0; m02 *= r0; m03 *= r0;
        const float r1 = 1.0f / (m10 + m11 + m12 + m13 + hc_eps);
        m10 *= r1; m11 *= r1; m12 *= r1; m13 *= r1;
        const float r2 = 1.0f / (m20 + m21 + m22 + m23 + hc_eps);
        m20 *= r2; m21 *= r2; m22 *= r2; m23 *= r2;
        const float r3 = 1.0f / (m30 + m31 + m32 + m33 + hc_eps);
        m30 *= r3; m31 *= r3; m32 *= r3; m33 *= r3;

        // Column normalize
        const float c0 = 1.0f / (m00 + m10 + m20 + m30 + hc_eps);
        m00 *= c0; m10 *= c0; m20 *= c0; m30 *= c0;
        const float c1 = 1.0f / (m01 + m11 + m21 + m31 + hc_eps);
        m01 *= c1; m11 *= c1; m21 *= c1; m31 *= c1;
        const float c2 = 1.0f / (m02 + m12 + m22 + m32 + hc_eps);
        m02 *= c2; m12 *= c2; m22 *= c2; m32 *= c2;
        const float c3 = 1.0f / (m03 + m13 + m23 + m33 + hc_eps);
        m03 *= c3; m13 *= c3; m23 *= c3; m33 *= c3;
    }

    float* oc = Out_comb + static_cast<size_t>(r) * 16u;
    oc[0]  = m00; oc[1]  = m01; oc[2]  = m02; oc[3]  = m03;
    oc[4]  = m10; oc[5]  = m11; oc[6]  = m12; oc[7]  = m13;
    oc[8]  = m20; oc[9]  = m21; oc[10] = m22; oc[11] = m23;
    oc[12] = m30; oc[13] = m31; oc[14] = m32; oc[15] = m33;
}

} // namespace dsv41_hip

// =========================================================================
// Extern "C" Public Host Dispatch Wrappers
// =========================================================================

extern "C" {

hipError_t dsv41_gfx1151_bf16_gemv(
    const uint16_t *X_bf16,
    const uint16_t *W_bf16,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        W_stride_elems,
    bool            nontemporal,
    bool            k_stagger,
    hipStream_t     stream)
{
    if (!X_bf16 || !W_bf16 || !Out_f32 || M == 0u || M > 8u || N == 0u || K == 0u ||
        (K & 7u) != 0u || W_stride_elems < K || (W_stride_elems & 7u) != 0u) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((N + 3u) / 4u, 1u, 1u);
    const dim3 block(128u, 1u, 1u);

#define LAUNCH_BF16_GEMV(MM, NT_B, ST_B) \
    hipLaunchKernelGGL((dsv41_hip::k_dsv41_bf16_gemv_w32<MM, NT_B, ST_B>), grid, block, 0, stream, \
                       X_bf16, W_bf16, Out_f32, M, N, K, W_stride_elems)

    if (M == 1u) {
        if (!nontemporal && !k_stagger)      LAUNCH_BF16_GEMV(1, false, false);
        else if (!nontemporal && k_stagger)  LAUNCH_BF16_GEMV(1, false, true);
        else if (nontemporal && !k_stagger)  LAUNCH_BF16_GEMV(1, true,  false);
        else                                 LAUNCH_BF16_GEMV(1, true,  true);
    } else if (M <= 6u) {
        if (!nontemporal && !k_stagger)      LAUNCH_BF16_GEMV(6, false, false);
        else if (!nontemporal && k_stagger)  LAUNCH_BF16_GEMV(6, false, true);
        else if (nontemporal && !k_stagger)  LAUNCH_BF16_GEMV(6, true,  false);
        else                                 LAUNCH_BF16_GEMV(6, true,  true);
    } else {
        if (!nontemporal && !k_stagger)      LAUNCH_BF16_GEMV(8, false, false);
        else if (!nontemporal && k_stagger)  LAUNCH_BF16_GEMV(8, false, true);
        else if (nontemporal && !k_stagger)  LAUNCH_BF16_GEMV(8, true,  false);
        else                                 LAUNCH_BF16_GEMV(8, true,  true);
    }
#undef LAUNCH_BF16_GEMV
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_bf16_wmma_gemm(
    const uint16_t *X_bf16,
    const uint16_t *W_bf16,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        W_stride_elems,
    hipStream_t     stream)
{
    if (!X_bf16 || !W_bf16 || !Out_f32 || M == 0u || N == 0u || K == 0u ||
        (K & 31u) != 0u || W_stride_elems < K || (W_stride_elems & 7u) != 0u) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((N + 127u) / 128u, (M + 63u) / 64u, 1u);
    const dim3 block(256u, 1u, 1u);
    hipLaunchKernelGGL(dsv41_hip::k_dsv41_bf16_wmma_gemm, grid, block, 0, stream,
                       X_bf16, W_bf16, Out_f32, M, N, K, W_stride_elems);
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_mall_prefetch(
    const void            *buf,
    size_t                 bytes,
    const Dsv41MallPolicy *policy,
    uint32_t              *sink_u32,
    hipStream_t            stream)
{
    if (!buf || bytes == 0u) return hipErrorInvalidValue;
    if (policy != nullptr && !policy->enable_dense_prefetch) {
        return hipSuccess; // Sparse-gated OFF when ctx >= 8192 or active_streams > 1
    }
    const size_t cap_bytes = (bytes > DSV41_GFX1151_MALL_BYTES) ? DSV41_GFX1151_MALL_BYTES : bytes;
    const size_t n_lines128 = (cap_bytes + 127u) / 128u;
    const dim3 block(256u, 1u, 1u);
    const uint32_t blocks = static_cast<uint32_t>((n_lines128 + 255u) / 256u);
    const dim3 grid((blocks > 160u) ? 160u : blocks, 1u, 1u);
    hipLaunchKernelGGL(dsv41_hip::k_dsv41_mall_prefetch, grid, block, 0, stream,
                       reinterpret_cast<const uint32_t*>(buf), n_lines128, sink_u32);
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_mxfp4_gemv(
    const uint16_t *X_bf16,
    const uint8_t  *W_codes,
    const uint8_t  *W_scales_ue8m0,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        W_code_stride_bytes,
    uint32_t        W_scale_stride_bytes,
    bool            nontemporal,
    hipStream_t     stream)
{
    if (!X_bf16 || !W_codes || !W_scales_ue8m0 || !Out_f32 ||
        M == 0u || M > 6u || N == 0u || K == 0u || (K & 31u) != 0u ||
        W_code_stride_bytes < (K >> 1u) || (W_code_stride_bytes & 15u) != 0u ||
        W_scale_stride_bytes < (K >> 5u)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((N + 3u) / 4u, 1u, 1u);
    const dim3 block(128u, 1u, 1u);
    if (M == 1u) {
        if (!nontemporal)
            hipLaunchKernelGGL((dsv41_hip::k_dsv41_mxfp4_gemv_w32<1, false>), grid, block, 0, stream,
                               X_bf16, W_codes, W_scales_ue8m0, Out_f32, M, N, K, W_code_stride_bytes, W_scale_stride_bytes);
        else
            hipLaunchKernelGGL((dsv41_hip::k_dsv41_mxfp4_gemv_w32<1, true>), grid, block, 0, stream,
                               X_bf16, W_codes, W_scales_ue8m0, Out_f32, M, N, K, W_code_stride_bytes, W_scale_stride_bytes);
    } else {
        if (!nontemporal)
            hipLaunchKernelGGL((dsv41_hip::k_dsv41_mxfp4_gemv_w32<6, false>), grid, block, 0, stream,
                               X_bf16, W_codes, W_scales_ue8m0, Out_f32, M, N, K, W_code_stride_bytes, W_scale_stride_bytes);
        else
            hipLaunchKernelGGL((dsv41_hip::k_dsv41_mxfp4_gemv_w32<6, true>), grid, block, 0, stream,
                               X_bf16, W_codes, W_scales_ue8m0, Out_f32, M, N, K, W_code_stride_bytes, W_scale_stride_bytes);
    }
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_mxfp4_wmma_gemm(
    const uint16_t *X_bf16,
    const uint8_t  *W_codes,
    const uint8_t  *W_scales_ue8m0,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        W_code_stride_bytes,
    uint32_t        W_scale_stride_bytes,
    hipStream_t     stream)
{
    if (!X_bf16 || !W_codes || !W_scales_ue8m0 || !Out_f32 ||
        M == 0u || N == 0u || K == 0u || (K & 63u) != 0u ||
        W_code_stride_bytes < (K >> 1u) || (W_code_stride_bytes & 15u) != 0u ||
        W_scale_stride_bytes < (K >> 5u)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((N + 63u) / 64u, (M + 63u) / 64u, 1u);
    const dim3 block(128u, 1u, 1u);
    hipLaunchKernelGGL(dsv41_hip::k_dsv41_mxfp4_wmma_gemm, grid, block, 0, stream,
                       X_bf16, W_codes, W_scales_ue8m0, Out_f32, M, N, K, W_code_stride_bytes, W_scale_stride_bytes);
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_cpt_fp8_gemv(
    const uint16_t *X_bf16,
    const uint32_t *W_striped,
    const uint16_t *W_scales_raw,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        rate_q4,
    uint32_t        scale_mode,
    bool            nontemporal,
    hipStream_t     stream)
{
    if (!X_bf16 || !W_striped || !W_scales_raw || !Out_f32 ||
        M == 0u || M > 6u || N == 0u || (N & 31u) != 0u || K == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(N / 32u, 1u, 1u);
    const dim3 block(128u, 1u, 1u);

#define LAUNCH_CPT_GEMV(NW, P0, P1, P2, P3, MM, NT_B) \
    hipLaunchKernelGGL((dsv41_hip::k_dsv41_cpt_fp8_gemv_w32<NW, P0, P1, P2, P3, MM, NT_B>), \
                       grid, block, 0, stream, X_bf16, W_striped, W_scales_raw, Out_f32, M, N, K, scale_mode)

    if (M == 1u) {
        if (!nontemporal) {
            if (rate_q4 == 6u)       LAUNCH_CPT_GEMV( 6u, 1u, 2u, 1u, 2u, 1, false);
            else if (rate_q4 == 8u)  LAUNCH_CPT_GEMV( 8u, 2u, 2u, 2u, 2u, 1, false);
            else if (rate_q4 == 12u) LAUNCH_CPT_GEMV(12u, 3u, 3u, 3u, 3u, 1, false);
            else return hipErrorInvalidValue;
        } else {
            if (rate_q4 == 6u)       LAUNCH_CPT_GEMV( 6u, 1u, 2u, 1u, 2u, 1, true);
            else if (rate_q4 == 8u)  LAUNCH_CPT_GEMV( 8u, 2u, 2u, 2u, 2u, 1, true);
            else if (rate_q4 == 12u) LAUNCH_CPT_GEMV(12u, 3u, 3u, 3u, 3u, 1, true);
            else return hipErrorInvalidValue;
        }
    } else {
        if (!nontemporal) {
            if (rate_q4 == 6u)       LAUNCH_CPT_GEMV( 6u, 1u, 2u, 1u, 2u, 6, false);
            else if (rate_q4 == 8u)  LAUNCH_CPT_GEMV( 8u, 2u, 2u, 2u, 2u, 6, false);
            else if (rate_q4 == 12u) LAUNCH_CPT_GEMV(12u, 3u, 3u, 3u, 3u, 6, false);
            else return hipErrorInvalidValue;
        } else {
            if (rate_q4 == 6u)       LAUNCH_CPT_GEMV( 6u, 1u, 2u, 1u, 2u, 6, true);
            else if (rate_q4 == 8u)  LAUNCH_CPT_GEMV( 8u, 2u, 2u, 2u, 2u, 6, true);
            else if (rate_q4 == 12u) LAUNCH_CPT_GEMV(12u, 3u, 3u, 3u, 3u, 6, true);
            else return hipErrorInvalidValue;
        }
    }
#undef LAUNCH_CPT_GEMV
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_cpt_fp8_wmma_gemm(
    const uint16_t *X_bf16,
    const uint32_t *W_striped,
    const uint16_t *W_scales_raw,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        rate_q4,
    uint32_t        scale_mode,
    hipStream_t     stream)
{
    if (!X_bf16 || !W_striped || !W_scales_raw || !Out_f32 ||
        M == 0u || N == 0u || (N & 31u) != 0u || K == 0u || (K & 127u) != 0u) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((N + 63u) / 64u, (M + 63u) / 64u, 1u);
    const dim3 block(128u, 1u, 1u);
    if (rate_q4 == 6u) {
        hipLaunchKernelGGL((dsv41_hip::k_dsv41_cpt_fp8_wmma_gemm< 6u, 1u, 2u, 1u, 2u>),
                           grid, block, 0, stream, X_bf16, W_striped, W_scales_raw, Out_f32, M, N, K, scale_mode);
    } else if (rate_q4 == 8u) {
        hipLaunchKernelGGL((dsv41_hip::k_dsv41_cpt_fp8_wmma_gemm< 8u, 2u, 2u, 2u, 2u>),
                           grid, block, 0, stream, X_bf16, W_striped, W_scales_raw, Out_f32, M, N, K, scale_mode);
    } else if (rate_q4 == 12u) {
        hipLaunchKernelGGL((dsv41_hip::k_dsv41_cpt_fp8_wmma_gemm<12u, 3u, 3u, 3u, 3u>),
                           grid, block, 0, stream, X_bf16, W_striped, W_scales_raw, Out_f32, M, N, K, scale_mode);
    } else {
        return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_rmsnorm(
    const uint16_t *X_bf16,
    const uint16_t *Weight_bf16,
    uint16_t       *Out_bf16,
    uint32_t        rows,
    uint32_t        hidden,
    float           eps,
    hipStream_t     stream)
{
    if (!X_bf16 || !Weight_bf16 || !Out_bf16 || rows == 0u || hidden == 0u) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(dsv41_hip::k_dsv41_rmsnorm_w32, dim3(rows, 1u, 1u), dim3(256u, 1u, 1u), 0, stream,
                       X_bf16, Weight_bf16, Out_bf16, rows, hidden, eps);
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_swiglu_clamped(
    const float    *Gate_f32,
    const float    *Up_f32,
    const float    *Row_weights,
    uint16_t       *Out_bf16,
    uint32_t        rows,
    uint32_t        width,
    float           limit,
    hipStream_t     stream)
{
    if (!Gate_f32 || !Up_f32 || !Out_bf16 || rows == 0u || width == 0u) {
        return hipErrorInvalidValue;
    }
    const size_t total = static_cast<size_t>(rows) * width;
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    hipLaunchKernelGGL(dsv41_hip::k_dsv41_swiglu_clamped_w32, dim3(blocks, 1u, 1u), dim3(256u, 1u, 1u), 0, stream,
                       Gate_f32, Up_f32, Row_weights, Out_bf16, rows, width, limit);
    return hipGetLastError();
}

hipError_t dsv41_gfx1151_mhc_sinkhorn(
    const float *Raw_logits,
    const float *Base_bias,
    const float *Scale3,
    float       *Out_pre,
    float       *Out_post,
    float       *Out_comb,
    uint32_t     rows,
    uint32_t     sinkhorn_iters,
    float        hc_eps,
    float        post_alpha,
    hipStream_t  stream)
{
    if (!Raw_logits || !Base_bias || !Scale3 || !Out_pre || !Out_post || !Out_comb || rows == 0u) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = (rows + 127u) / 128u;
    hipLaunchKernelGGL(dsv41_hip::k_dsv41_mhc_sinkhorn_w32, dim3(blocks, 1u, 1u), dim3(128u, 1u, 1u), 0, stream,
                       Raw_logits, Base_bias, Scale3, Out_pre, Out_post, Out_comb, rows, sinkhorn_iters, hc_eps, post_alpha);
    return hipGetLastError();
}

} // extern "C"
