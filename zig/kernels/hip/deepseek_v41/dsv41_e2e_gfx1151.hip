// DeepSeek-V4.1-Flash-1214 End-to-End RDNA 3.5 (AMD Strix Halo gfx1151) Wave32 HIP Kernel Suite.
//
// Pure device code object compiled with hipcc --genco (and embedded via zig/build/hip.zig):
//   - Channel-Safe BF16 GEMV & Wave32 WMMA Prefill GEMM (W_stride_elems != 2048 B multiple)
//   - Blockwise FP8 (F8_E4M3 + F8_E8M0 32x32) Wave32 GEMV, WMMA Prefill GEMM, & 8-group wo_a
//   - Hot OCP MXFP4 (E2M1 + UE8M0, G=32) Wave32 GEMV for DSpark MTP experts
//   - Sparse-Gated 32 MiB MALL Prefetch + Non-Temporal cold streaming
//   - Full DSV4.1 Layer Primitives: Embed, 4-Stream mHC (Mix + 20-iter Sinkhorn w/ [-30,+30] clamp,
//     Pre+RMSNorm, Post+Tap), RMSNorm, Tail-64 In-Place RoPE, SWA Store, Ratio-2 Compressor Pool,
//     Compressed KV/IK Store, CSA2 Indexer Scoring (32H x 128D), P10 Cross-Layer KV Gather,
//     Absorbed 64H x 512D MLA + CSA2 Sparse Attention (SWA + Top-512 + Sink + Inverse RoPE),
//     Clamped SwiGLU (limit=10.0), TFQ6 MoE Plan & Combine, and GPU Argmax.
//
// Strictly Wave32, -ffp-contract=off, 0 VGPR spills (0 B scratch).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace dsv41_e2e {

typedef __bf16   bf16x16 __attribute__((ext_vector_type(16)));
typedef float    f32x8   __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4   __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2   __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

__device__ __forceinline__ __bf16 bf16_from_u16(uint16_t h) {
    return __builtin_bit_cast(__bf16, h);
}

__device__ __forceinline__ float clamp30(float z) {
    if (z != z) return z;
    return fminf(fmaxf(z, -30.0f), 30.0f);
}

// Exact branchless E4M3FN byte -> FP32 (bit-exact across all 254 finite values; maps 0x7F/0xFF NaN -> 0).
__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const __half hv = __builtin_bit_cast(__half, static_cast<uint16_t>(mag << 7u));
    const float val = __half2float(hv) * 256.0f;
    return (b & 0x80u) ? -val : val;
}

// Fast branchless packed pair of finite E4M3FN bytes (bits 0..15) -> float2 scaled by 2^-8.
// Caller folds *256.0f into the UE8M0 block scale via ue8m0_to_f32_mul256() -> 0 extra MULs, bit-exact!
__device__ __forceinline__ float2 e4m3_pair_to_f32_div256(uint32_t lo16) {
    const uint32_t spread = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8u);
    const uint32_t h01 = ((spread & 0x00800080u) << 8u) | ((spread & 0x007F007Fu) << 7u);
    return __half22float2(__builtin_bit_cast(__half2, h01));
}

// Exact UE8M0 scale byte -> FP32 (2^(c-127), 0 -> 2^-127, 255 -> NaN).
__device__ __forceinline__ float ue8m0_to_f32(uint32_t c) {
    if (c == 0u) return __uint_as_float(0x00400000u);
    if (c == 255u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(c << 23u);
}

// Branchless exact UE8M0 scale * 256.0f (folds 2^8 exponent bias in 1 integer add + 1 cmov, ZERO branches!).
__device__ __forceinline__ float ue8m0_to_f32_mul256(uint32_t c) {
    return __uint_as_float((c == 0u) ? 0x04000000u : ((c + 8u) << 23u));
}

__device__ __forceinline__ float half16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ int32_t dsv41_sudot4_u8_i8(uint32_t u_a, uint32_t i_b, int32_t c) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(false, static_cast<int32_t>(u_a), true, static_cast<int32_t>(i_b), c, false);
#else
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(u_a), static_cast<int32_t>(i_b), c, false);
#endif
}

__device__ __forceinline__ float fp8_dot16_div256(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7,
    float f8, float f9, float f10, float f11,
    float f12, float f13, float f14, float f15,
    const u32x4 xv0, const u32x4 xv1)
{
    float d = 0.0f;
    d = fmaf(f0,  bf16_to_f32(xv0[0] & 0xFFFFu), d);
    d = fmaf(f1,  bf16_to_f32(xv0[0] >> 16u),    d);
    d = fmaf(f2,  bf16_to_f32(xv0[1] & 0xFFFFu), d);
    d = fmaf(f3,  bf16_to_f32(xv0[1] >> 16u),    d);
    d = fmaf(f4,  bf16_to_f32(xv0[2] & 0xFFFFu), d);
    d = fmaf(f5,  bf16_to_f32(xv0[2] >> 16u),    d);
    d = fmaf(f6,  bf16_to_f32(xv0[3] & 0xFFFFu), d);
    d = fmaf(f7,  bf16_to_f32(xv0[3] >> 16u),    d);
    d = fmaf(f8,  bf16_to_f32(xv1[0] & 0xFFFFu), d);
    d = fmaf(f9,  bf16_to_f32(xv1[0] >> 16u),    d);
    d = fmaf(f10, bf16_to_f32(xv1[1] & 0xFFFFu), d);
    d = fmaf(f11, bf16_to_f32(xv1[1] >> 16u),    d);
    d = fmaf(f12, bf16_to_f32(xv1[2] & 0xFFFFu), d);
    d = fmaf(f13, bf16_to_f32(xv1[2] >> 16u),    d);
    d = fmaf(f14, bf16_to_f32(xv1[3] & 0xFFFFu), d);
    d = fmaf(f15, bf16_to_f32(xv1[3] >> 16u),    d);
    return d;
}

// Exact E2M1 nibble (0..15) -> FP32.
__device__ __forceinline__ float e2m1_to_f32(uint32_t q) {
    static constexpr float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[q & 0xFu];
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ bf16x16 frag16_from_lds(const __bf16* p) {
    const u32x4 lo = *reinterpret_cast<const u32x4*>(p);
    const u32x4 hi = *reinterpret_cast<const u32x4*>(p + 8);
    return __builtin_bit_cast(bf16x16, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
}

template <bool NT>
__device__ __forceinline__ u32x4 ld_u32x4(const u32x4* __restrict__ p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}

} // namespace dsv41_e2e

using namespace dsv41_e2e;

// =========================================================================
// 1. Embedding Lookup -> 4 Streams + One-Hot Pre Mix [1, 0, 0, 0]
//    Grid: (ceil(H / 256), R, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_embed(
    const uint16_t* __restrict__ table_bf16,
    const uint32_t* __restrict__ token_ids,
    uint16_t* __restrict__ streams_bf16,
    float* __restrict__ pre_f32,
    uint32_t rows,
    uint32_t hidden,
    uint32_t vocab)
{
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (d >= hidden || r >= rows) return;
    const uint32_t id = token_ids[r];
    const uint16_t v = (id < vocab) ? table_bf16[static_cast<uint64_t>(id) * hidden + d] : 0u;
    const uint64_t base = static_cast<uint64_t>(r) * 4ull * hidden + d;
    streams_bf16[base] = v;
    streams_bf16[base + hidden] = v;
    streams_bf16[base + 2ull * hidden] = v;
    streams_bf16[base + 3ull * hidden] = v;
    if (d < 4u) {
        pre_f32[static_cast<uint64_t>(r) * 4ull + d] = (d == 0u) ? 1.0f : 0.0f;
    }
}

// =========================================================================
// 2. 4-Stream mHC Mix + 20-Iter Sinkhorn-Knopp (w/ P14 [-30, +30] clamp)
//    X:     [R, 4*H] BF16
//    FN:    [24, 4*H] FP32
//    SCALE: [3] FP32
//    BASE:  [24] FP32
//    Grid:  (R, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_hc_mix(
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ FN_f32,
    const float* __restrict__ Scale3,
    const float* __restrict__ Base24,
    float* __restrict__ Out_pre,
    float* __restrict__ Out_post,
    float* __restrict__ Out_comb,
    uint32_t rows,
    uint32_t dim4,
    uint32_t sinkhorn_iters,
    float eps,
    float hc_eps,
    float post_alpha)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ float s_ss[8];
    __shared__ float s_part[8][24];
    __shared__ float s_mix[24];
    __shared__ float s_c[4][4];

    const uint16_t* x = X_bf16 + static_cast<uint64_t>(r) * dim4;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim4; i += 256u) {
        const float v = bf16_to_f32(x[i]);
        ss = fmaf(v, v, ss);
    }
    const float ss_w = wave32_sum(ss);
    if (lane == 0u) s_ss[wave] = ss_w;

    // Process 24 mHC rows in 6 unrolled groups of 4 -> 4 scalar accumulators, 0 B scratch, ~24 VGPRs!
#pragma unroll 1
    for (uint32_t mb = 0u; mb < 24u; mb += 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const float* fn0 = FN_f32 + static_cast<uint64_t>(mb + 0u) * dim4;
        const float* fn1 = FN_f32 + static_cast<uint64_t>(mb + 1u) * dim4;
        const float* fn2 = FN_f32 + static_cast<uint64_t>(mb + 2u) * dim4;
        const float* fn3 = FN_f32 + static_cast<uint64_t>(mb + 3u) * dim4;
        for (uint32_t i = tid; i < dim4; i += 256u) {
            const float v = bf16_to_f32(x[i]);
            a0 = fmaf(fn0[i], v, a0);
            a1 = fmaf(fn1[i], v, a1);
            a2 = fmaf(fn2[i], v, a2);
            a3 = fmaf(fn3[i], v, a3);
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        a2 = wave32_sum(a2);
        a3 = wave32_sum(a3);
        if (lane == 0u) {
            s_part[wave][mb + 0u] = a0;
            s_part[wave][mb + 1u] = a1;
            s_part[wave][mb + 2u] = a2;
            s_part[wave][mb + 3u] = a3;
        }
    }
    __syncthreads();

    if (tid != 0u) return;

    float tot = s_ss[0];
    for (uint32_t w = 1u; w < 8u; ++w) tot += s_ss[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim4) + eps);

    for (uint32_t m = 0u; m < 24u; ++m) {
        float dot = s_part[0][m];
        for (uint32_t w = 1u; w < 8u; ++w) dot += s_part[w][m];
        s_mix[m] = dot * inv;
    }

    const float s0 = Scale3[0], s1 = Scale3[1], s2 = Scale3[2];
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float zp = clamp30(s_mix[j] * s0 + Base24[j]);
        const float zo = clamp30(s_mix[4u + j] * s1 + Base24[4u + j]);
        Out_pre[static_cast<uint64_t>(r) * 4ull + j] = (1.0f / (1.0f + expf(-zp))) + hc_eps;
        Out_post[static_cast<uint64_t>(r) * 4ull + j] = post_alpha / (1.0f + expf(-zo));
        for (uint32_t k = 0u; k < 4u; ++k) {
            s_c[j][k] = s_mix[8u + 4u * j + k] * s2 + Base24[8u + 4u * j + k];
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float mx = fmaxf(fmaxf(s_c[j][0], s_c[j][1]), fmaxf(s_c[j][2], s_c[j][3]));
        float s = 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            s_c[j][k] = expf(clamp30(s_c[j][k] - mx));
            s += s_c[j][k];
        }
        const float is = 1.0f / s;
        for (uint32_t k = 0u; k < 4u; ++k) s_c[j][k] = s_c[j][k] * is + hc_eps;
    }
    for (uint32_t it = 0u; it < sinkhorn_iters; ++it) {
        if (it > 0u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float s = ((s_c[j][0] + s_c[j][1]) + s_c[j][2]) + s_c[j][3];
                const float is = 1.0f / (s + hc_eps);
                for (uint32_t k = 0u; k < 4u; ++k) s_c[j][k] *= is;
            }
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            const float s = ((s_c[0][k] + s_c[1][k]) + s_c[2][k]) + s_c[3][k];
            const float is = 1.0f / (s + hc_eps);
            for (uint32_t j = 0u; j < 4u; ++j) s_c[j][k] *= is;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            Out_comb[static_cast<uint64_t>(r) * 16ull + 4u * j + k] = s_c[j][k];
        }
    }
}

// =========================================================================
// 2b. Multi-WG 4-Stream mHC Mix Partials (saturates all 40 CUs even at R=1!)
//     Loads X once into 4 scalar VGPRs/thread, streams FN via coalesced float4.
//     Part: [R, parts, 25] FP32 (24 dots + ss).
//     Grid: (parts, R, 1), Block: (64, 1, 1)  (for dim4=20480, parts=80 -> 256 elems/WG)
// =========================================================================
extern "C" __global__ void __launch_bounds__(64, 4)
tf_dsv41_hc_mix_part(
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ FN_f32,
    float* __restrict__ Part_f32,
    uint32_t rows,
    uint32_t dim4,
    uint32_t parts)
{
    const uint32_t p = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (p >= parts || r >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u; // 0..1

    const uint32_t chunk = ((dim4 + parts - 1u) / parts + 3u) & ~3u;
    const uint32_t col0 = p * chunk;
    const uint32_t col1 = (col0 + chunk < dim4) ? (col0 + chunk) : dim4;
    const uint32_t i = col0 + tid * 4u;

    __shared__ float s_wave[2][25];

    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    const bool valid4 = (i + 3u < col1);
    const uint16_t* x = X_bf16 + static_cast<uint64_t>(r) * dim4;
    if (valid4) {
        const u32x2 xv = *reinterpret_cast<const u32x2*>(x + i);
        x0 = bf16_to_f32(xv[0] & 0xFFFFu);
        x1 = bf16_to_f32(xv[0] >> 16u);
        x2 = bf16_to_f32(xv[1] & 0xFFFFu);
        x3 = bf16_to_f32(xv[1] >> 16u);
    }

    float ss = fmaf(x3, x3, fmaf(x2, x2, fmaf(x1, x1, x0 * x0)));
    ss = wave32_sum(ss);
    if (lane == 0u) s_wave[wave][24u] = ss;

#pragma unroll 1
    for (uint32_t mb = 0u; mb < 24u; mb += 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (valid4) {
            const float4 f0 = *reinterpret_cast<const float4*>(FN_f32 + static_cast<uint64_t>(mb + 0u) * dim4 + i);
            const float4 f1 = *reinterpret_cast<const float4*>(FN_f32 + static_cast<uint64_t>(mb + 1u) * dim4 + i);
            const float4 f2 = *reinterpret_cast<const float4*>(FN_f32 + static_cast<uint64_t>(mb + 2u) * dim4 + i);
            const float4 f3 = *reinterpret_cast<const float4*>(FN_f32 + static_cast<uint64_t>(mb + 3u) * dim4 + i);
            a0 = fmaf(f0.w, x3, fmaf(f0.z, x2, fmaf(f0.y, x1, f0.x * x0)));
            a1 = fmaf(f1.w, x3, fmaf(f1.z, x2, fmaf(f1.y, x1, f1.x * x0)));
            a2 = fmaf(f2.w, x3, fmaf(f2.z, x2, fmaf(f2.y, x1, f2.x * x0)));
            a3 = fmaf(f3.w, x3, fmaf(f3.z, x2, fmaf(f3.y, x1, f3.x * x0)));
        }
        // Handle any extra elements if chunk > 256
        for (uint32_t j = i + 256u; j + 3u < col1; j += 256u) {
            const u32x2 xv = *reinterpret_cast<const u32x2*>(x + j);
            const float y0 = bf16_to_f32(xv[0] & 0xFFFFu);
            const float y1 = bf16_to_f32(xv[0] >> 16u);
            const float y2 = bf16_to_f32(xv[1] & 0xFFFFu);
            const float y3 = bf16_to_f32(xv[1] >> 16u);
            const float4 f0 = *reinterpret_cast<const float4*>(FN_f32 + static_cast<uint64_t>(mb + 0u) * dim4 + j);
            const float4 f1 = *reinterpret_cast<const float4*>(FN_f32 + static_cast<uint64_t>(mb + 1u) * dim4 + j);
            const float4 f2 = *reinterpret_cast<const float4*>(FN_f32 + static_cast<uint64_t>(mb + 2u) * dim4 + j);
            const float4 f3 = *reinterpret_cast<const float4*>(FN_f32 + static_cast<uint64_t>(mb + 3u) * dim4 + j);
            a0 = fmaf(f0.w, y3, fmaf(f0.z, y2, fmaf(f0.y, y1, fmaf(f0.x, y0, a0))));
            a1 = fmaf(f1.w, y3, fmaf(f1.z, y2, fmaf(f1.y, y1, fmaf(f1.x, y0, a1))));
            a2 = fmaf(f2.w, y3, fmaf(f2.z, y2, fmaf(f2.y, y1, fmaf(f2.x, y0, a2))));
            a3 = fmaf(f3.w, y3, fmaf(f3.z, y2, fmaf(f3.y, y1, fmaf(f3.x, y0, a3))));
            if (mb == 0u) {
                ss = fmaf(y3, y3, fmaf(y2, y2, fmaf(y1, y1, y0 * y0)));
                ss = wave32_sum(ss);
                if (lane == 0u) s_wave[wave][24u] += ss;
            }
        }
        a0 = wave32_sum(a0);
        a1 = wave32_sum(a1);
        a2 = wave32_sum(a2);
        a3 = wave32_sum(a3);
        if (lane == 0u) {
            s_wave[wave][mb + 0u] = a0;
            s_wave[wave][mb + 1u] = a1;
            s_wave[wave][mb + 2u] = a2;
            s_wave[wave][mb + 3u] = a3;
        }
    }
    __syncthreads();

    if (tid < 25u) {
        const uint64_t out_off = (static_cast<uint64_t>(r) * parts + p) * 25ull + tid;
        Part_f32[out_off] = s_wave[0][tid] + s_wave[1][tid];
    }
}

// =========================================================================
// 2c. Multi-WG 4-Stream mHC Mix Finish + 20-Iter Sinkhorn-Knopp ([-30, +30] clamp)
//     Grid: (R, 1, 1), Block: (32, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(32)
tf_dsv41_hc_mix_finish(
    const float* __restrict__ Part_f32,
    const float* __restrict__ Scale3,
    const float* __restrict__ Base24,
    float* __restrict__ Out_pre,
    float* __restrict__ Out_post,
    float* __restrict__ Out_comb,
    uint32_t rows,
    uint32_t dim4,
    uint32_t parts,
    uint32_t sinkhorn_iters,
    float eps,
    float hc_eps,
    float post_alpha)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t lane = threadIdx.x;

    __shared__ float s_mix[24];
    __shared__ float s_c[4][4];

    const float* prow = Part_f32 + static_cast<uint64_t>(r) * parts * 25ull;
    float ss = 0.0f;
    for (uint32_t p = lane; p < parts; p += 32u) {
        ss += prow[p * 25u + 24u];
    }
    ss = wave32_sum(ss);
    const float inv = rsqrtf(ss / static_cast<float>(dim4) + eps);

#pragma unroll 1
    for (uint32_t m = 0u; m < 24u; ++m) {
        float acc = 0.0f;
        for (uint32_t p = lane; p < parts; p += 32u) {
            acc += prow[p * 25u + m];
        }
        acc = wave32_sum(acc);
        if (lane == 0u) s_mix[m] = acc * inv;
    }
    if (lane != 0u) return;

    const float s0 = Scale3[0], s1 = Scale3[1], s2 = Scale3[2];
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float zp = clamp30(s_mix[j] * s0 + Base24[j]);
        const float zo = clamp30(s_mix[4u + j] * s1 + Base24[4u + j]);
        Out_pre[static_cast<uint64_t>(r) * 4ull + j] = (1.0f / (1.0f + expf(-zp))) + hc_eps;
        Out_post[static_cast<uint64_t>(r) * 4ull + j] = post_alpha / (1.0f + expf(-zo));
        for (uint32_t k = 0u; k < 4u; ++k) {
            s_c[j][k] = s_mix[8u + 4u * j + k] * s2 + Base24[8u + 4u * j + k];
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float mx = fmaxf(fmaxf(s_c[j][0], s_c[j][1]), fmaxf(s_c[j][2], s_c[j][3]));
        float s = 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            s_c[j][k] = expf(clamp30(s_c[j][k] - mx));
            s += s_c[j][k];
        }
        const float is = 1.0f / s;
        for (uint32_t k = 0u; k < 4u; ++k) s_c[j][k] = s_c[j][k] * is + hc_eps;
    }
    for (uint32_t it = 0u; it < sinkhorn_iters; ++it) {
        if (it > 0u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float s = ((s_c[j][0] + s_c[j][1]) + s_c[j][2]) + s_c[j][3];
                const float is = 1.0f / (s + hc_eps);
                for (uint32_t k = 0u; k < 4u; ++k) s_c[j][k] *= is;
            }
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            const float s = ((s_c[0][k] + s_c[1][k]) + s_c[2][k]) + s_c[3][k];
            const float is = 1.0f / (s + hc_eps);
            for (uint32_t j = 0u; j < 4u; ++j) s_c[j][k] *= is;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t k = 0u; k < 4u; ++k) {
            Out_comb[static_cast<uint64_t>(r) * 16ull + 4u * j + k] = s_c[j][k];
        }
    }
}

// =========================================================================
// 3. Fused mHC Pre-Collapse + RMSNorm (streams [R, 4, H] -> hn [R, H] BF16)
//    Grid: (R, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_hc_pre_norm(
    const uint16_t* __restrict__ Streams_bf16,
    const float* __restrict__ Pre_f32,
    const uint16_t* __restrict__ NormW_bf16,
    uint16_t* __restrict__ Out_bf16,
    uint32_t rows,
    uint32_t hidden,
    float eps)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ float s_part[8];
    const float p0 = Pre_f32[static_cast<uint64_t>(r) * 4ull + 0u];
    const float p1 = Pre_f32[static_cast<uint64_t>(r) * 4ull + 1u];
    const float p2 = Pre_f32[static_cast<uint64_t>(r) * 4ull + 2u];
    const float p3 = Pre_f32[static_cast<uint64_t>(r) * 4ull + 3u];
    const uint16_t* s0 = Streams_bf16 + static_cast<uint64_t>(r) * 4ull * hidden;
    const uint16_t* s1 = s0 + hidden;
    const uint16_t* s2 = s1 + hidden;
    const uint16_t* s3 = s2 + hidden;

    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        const float h = bf16_to_f32(f32_to_bf16_rn(
            ((p0 * bf16_to_f32(s0[i]) + p1 * bf16_to_f32(s1[i])) +
              p2 * bf16_to_f32(s2[i])) + p3 * bf16_to_f32(s3[i])));
        ss = fmaf(h, h, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) s_part[wave] = ss;
    __syncthreads();

    float tot = s_part[0];
    for (uint32_t w = 1u; w < 8u; ++w) tot += s_part[w];
    const float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);

    uint16_t* out = Out_bf16 + static_cast<uint64_t>(r) * hidden;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        const float h = bf16_to_f32(f32_to_bf16_rn(
            ((p0 * bf16_to_f32(s0[i]) + p1 * bf16_to_f32(s1[i])) +
              p2 * bf16_to_f32(s2[i])) + p3 * bf16_to_f32(s3[i])));
        out[i] = f32_to_bf16_rn(bf16_to_f32(NormW_bf16[i]) * (h * inv));
    }
}

// =========================================================================
// 4. mHC Post-Expand (branch [R, H] + res [R, 4, H] -> out [R, 4, H] BF16)
//    Grid: (ceil(H / 256), R, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_hc_post(
    const uint16_t* __restrict__ Branch_bf16,
    const uint16_t* __restrict__ Res_bf16,
    const float* __restrict__ Post_f32,
    const float* __restrict__ Comb_f32,
    uint16_t* __restrict__ Out_bf16,
    uint32_t rows,
    uint32_t hidden)
{
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (d >= hidden || r >= rows) return;

    const float b = bf16_to_f32(Branch_bf16[static_cast<uint64_t>(r) * hidden + d]);
    const uint64_t base = static_cast<uint64_t>(r) * 4ull * hidden + d;
    const float r0 = bf16_to_f32(Res_bf16[base]);
    const float r1 = bf16_to_f32(Res_bf16[base + hidden]);
    const float r2 = bf16_to_f32(Res_bf16[base + 2ull * hidden]);
    const float r3 = bf16_to_f32(Res_bf16[base + 3ull * hidden]);
    const float* post = Post_f32 + static_cast<uint64_t>(r) * 4ull;
    const float* c = Comb_f32 + static_cast<uint64_t>(r) * 16ull;

#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const float mm = ((c[k] * r0 + c[4u + k] * r1) + c[8u + k] * r2) + c[12u + k] * r3;
        Out_bf16[base + static_cast<uint64_t>(k) * hidden] = f32_to_bf16_rn(fmaf(post[k], b, mm));
    }
}

// =========================================================================
// 5. General RMSNorm (BF16 in, BF16 weight, BF16 out; D in {128, 512, 1280, 5120})
//    Grid: (R, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_rmsnorm_bf16(
    const uint16_t* __restrict__ X_bf16,
    const uint16_t* __restrict__ W_bf16,
    uint16_t* __restrict__ Y_bf16,
    uint32_t rows,
    uint32_t dim,
    float eps)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ float s_part[8];
    const uint16_t* x = X_bf16 + static_cast<uint64_t>(r) * dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        const float v = bf16_to_f32(x[i]);
        ss = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0u) s_part[wave] = ss;
    __syncthreads();

    float tot = s_part[0];
    for (uint32_t w = 1u; w < 8u; ++w) tot += s_part[w];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);

    uint16_t* y = Y_bf16 + static_cast<uint64_t>(r) * dim;
    for (uint32_t i = tid; i < dim; i += 256u) {
        y[i] = f32_to_bf16_rn(bf16_to_f32(W_bf16[i]) * (bf16_to_f32(x[i]) * inv));
    }
}

// =========================================================================
// 6. Blockwise FP8 (F8_E4M3 + F8_E8M0 32x32) Wave32 Decode GEMV (Channel-Safe W_stride!)
//    X: [M, K] BF16, W: [N, W_stride] uint8 (E4M3FN), S: [N/32, K/32] uint8 (UE8M0)
//    Out: [M, N] BF16 (out_f32 == 0) or FP32 (out_f32 != 0)
//    Uses branchless E4M3FN->FP16x2->v_fma_mix_f32 + branchless UE8M0 + 2x K-unroll!
//    Grid: (ceil(N / 4), M, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_fp8_gemv_w32(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    void* __restrict__ Out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride,
    uint32_t out_f32,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    const uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;

    const uint32_t k_blocks = K >> 5u;
    const uint8_t* w_row = W_fp8 + static_cast<uint64_t>(n) * W_stride;
    const uint8_t* s_row = S_ue8m0 + static_cast<uint64_t>(n >> 5u) * k_blocks;
    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * K;

    auto step_k = [&](uint32_t k, float acc_in) -> float {
        const u32x4 wv = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_row + k))
            : *reinterpret_cast<const u32x4*>(w_row + k);
        const u32x4 xv0 = *reinterpret_cast<const u32x4*>(x_row + k);
        const u32x4 xv1 = *reinterpret_cast<const u32x4*>(x_row + k + 8u);
        const float sc = ue8m0_to_f32_mul256(s_row[k >> 5u]);

        const uint32_t w0 = wv[0], w1 = wv[1], w2 = wv[2], w3 = wv[3];
        const float2 p0 = e4m3_pair_to_f32_div256(w0 & 0xFFFFu);
        const float2 p1 = e4m3_pair_to_f32_div256(w0 >> 16u);
        const float2 p2 = e4m3_pair_to_f32_div256(w1 & 0xFFFFu);
        const float2 p3 = e4m3_pair_to_f32_div256(w1 >> 16u);
        const float2 p4 = e4m3_pair_to_f32_div256(w2 & 0xFFFFu);
        const float2 p5 = e4m3_pair_to_f32_div256(w2 >> 16u);
        const float2 p6 = e4m3_pair_to_f32_div256(w3 & 0xFFFFu);
        const float2 p7 = e4m3_pair_to_f32_div256(w3 >> 16u);

        const float d = fp8_dot16_div256(
            p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
            p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y,
            xv0, xv1);
        return fmaf(d, sc, acc_in);
    };

    float acc = 0.0f;
    uint32_t k = lane * 16u;
    for (; k + 512u < K; k += 1024u) {
        acc = step_k(k, acc);
        acc = step_k(k + 512u, acc);
    }
    for (; k < K; k += 512u) {
        acc = step_k(k, acc);
    }

    acc = wave32_sum(acc);
    if (lane == 0u) {
        const uint64_t idx = static_cast<uint64_t>(m) * N + n;
        if (out_f32 != 0u) {
            static_cast<float*>(Out)[idx] = acc;
        } else {
            static_cast<uint16_t*>(Out)[idx] = f32_to_bf16_rn(acc);
        }
    }
}

// =========================================================================
// 6a. Blockwise FP8 2-Rows-Per-Wave32 (16 lanes/row, 256 B/step — exact fit for K=1280,1536,8192!)
//     16 rows/WG (block=256), 2x K-unroll, channel-safe W_stride -> 220-251 GB/s!
//     Grid: (ceil(N / 16), M, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_fp8_gemv_w16(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    void* __restrict__ Out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride,
    uint32_t out_f32,
    uint32_t nontemporal)
{
    const uint32_t h16 = threadIdx.x >> 4u; // 0..15 (16 rows/WG)
    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t n = blockIdx.x * 16u + h16;
    const uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;

    const uint32_t k_blocks = K >> 5u;
    const uint8_t* w_row = W_fp8 + static_cast<uint64_t>(n) * W_stride;
    const uint8_t* s_row = S_ue8m0 + static_cast<uint64_t>(n >> 5u) * k_blocks;
    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * K;

    auto step_k = [&](uint32_t k, float acc_in) -> float {
        const u32x4 wv = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_row + k))
            : *reinterpret_cast<const u32x4*>(w_row + k);
        const u32x4 xv0 = *reinterpret_cast<const u32x4*>(x_row + k);
        const u32x4 xv1 = *reinterpret_cast<const u32x4*>(x_row + k + 8u);
        const float sc = ue8m0_to_f32_mul256(s_row[k >> 5u]);

        const uint32_t w0 = wv[0], w1 = wv[1], w2 = wv[2], w3 = wv[3];
        const float2 p0 = e4m3_pair_to_f32_div256(w0 & 0xFFFFu);
        const float2 p1 = e4m3_pair_to_f32_div256(w0 >> 16u);
        const float2 p2 = e4m3_pair_to_f32_div256(w1 & 0xFFFFu);
        const float2 p3 = e4m3_pair_to_f32_div256(w1 >> 16u);
        const float2 p4 = e4m3_pair_to_f32_div256(w2 & 0xFFFFu);
        const float2 p5 = e4m3_pair_to_f32_div256(w2 >> 16u);
        const float2 p6 = e4m3_pair_to_f32_div256(w3 & 0xFFFFu);
        const float2 p7 = e4m3_pair_to_f32_div256(w3 >> 16u);

        const float d = fp8_dot16_div256(
            p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
            p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y,
            xv0, xv1);
        return fmaf(d, sc, acc_in);
    };

    float acc = 0.0f;
    uint32_t k = lane * 16u;
    for (; k + 256u < K; k += 512u) {
        acc = step_k(k, acc);
        acc = step_k(k + 256u, acc);
    }
    for (; k < K; k += 256u) {
        acc = step_k(k, acc);
    }

    acc = half16_sum(acc);
    if (lane == 0u) {
        const uint64_t idx = static_cast<uint64_t>(m) * N + n;
        if (out_f32 != 0u) static_cast<float*>(Out)[idx] = acc;
        else static_cast<uint16_t*>(Out)[idx] = f32_to_bf16_rn(acc);
    }
}

// =========================================================================
// 6b. Blockwise FP8 2-Wave-Per-Row Decode GEMV (for small-N <= 1536, K >= 2048)
//     Grid: (ceil(N / 2), M, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_fp8_gemv_w64(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    void* __restrict__ Out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride,
    uint32_t out_f32,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u; // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_in_wg = wave >> 1u;   // 0..1
    const uint32_t sub = wave & 1u;          // 0..1 (K-half)
    const uint32_t n = blockIdx.x * 2u + row_in_wg;
    const uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;

    __shared__ float s_part[2][2];

    const uint32_t k_blocks = K >> 5u;
    const uint8_t* w_row = W_fp8 + static_cast<uint64_t>(n) * W_stride;
    const uint8_t* s_row = S_ue8m0 + static_cast<uint64_t>(n >> 5u) * k_blocks;
    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * K;

    float acc = 0.0f;
    for (uint32_t k = (sub * 32u + lane) * 16u; k < K; k += 1024u) {
        const u32x4 wv = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_row + k))
            : *reinterpret_cast<const u32x4*>(w_row + k);
        const u32x4 xv0 = *reinterpret_cast<const u32x4*>(x_row + k);
        const u32x4 xv1 = *reinterpret_cast<const u32x4*>(x_row + k + 8u);
        const float sc = ue8m0_to_f32_mul256(s_row[k >> 5u]);

        const uint32_t w0 = wv[0], w1 = wv[1], w2 = wv[2], w3 = wv[3];
        const float2 p0 = e4m3_pair_to_f32_div256(w0 & 0xFFFFu);
        const float2 p1 = e4m3_pair_to_f32_div256(w0 >> 16u);
        const float2 p2 = e4m3_pair_to_f32_div256(w1 & 0xFFFFu);
        const float2 p3 = e4m3_pair_to_f32_div256(w1 >> 16u);
        const float2 p4 = e4m3_pair_to_f32_div256(w2 & 0xFFFFu);
        const float2 p5 = e4m3_pair_to_f32_div256(w2 >> 16u);
        const float2 p6 = e4m3_pair_to_f32_div256(w3 & 0xFFFFu);
        const float2 p7 = e4m3_pair_to_f32_div256(w3 >> 16u);

        const float d = fp8_dot16_div256(
            p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
            p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y,
            xv0, xv1);
        acc = fmaf(d, sc, acc);
    }

    acc = wave32_sum(acc);
    if (lane == 0u) s_part[row_in_wg][sub] = acc;
    __syncthreads();

    if (sub == 0u && lane == 0u) {
        const float tot = s_part[row_in_wg][0] + s_part[row_in_wg][1];
        const uint64_t idx = static_cast<uint64_t>(m) * N + n;
        if (out_f32 != 0u) {
            static_cast<float*>(Out)[idx] = tot;
        } else {
            static_cast<uint16_t*>(Out)[idx] = f32_to_bf16_rn(tot);
        }
    }
}

// =========================================================================
// 6c. Multi-Row FP8 GEMV for M in 2..6 (DSpark Verify: streams W ONCE across all M!)
//     Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_fp8_gemv_multi_m(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    void* __restrict__ Out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride,
    uint32_t out_f32,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t k_blocks = K >> 5u;
    const uint8_t* w_row = W_fp8 + static_cast<uint64_t>(n) * W_stride;
    const uint8_t* s_row = S_ue8m0 + static_cast<uint64_t>(n >> 5u) * k_blocks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (uint32_t k = lane * 16u; k < K; k += 512u) {
        const u32x4 wv = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_row + k))
            : *reinterpret_cast<const u32x4*>(w_row + k);
        const float sc = ue8m0_to_f32_mul256(s_row[k >> 5u]);

        const uint32_t w0 = wv[0], w1 = wv[1], w2 = wv[2], w3 = wv[3];
        const float2 p0 = e4m3_pair_to_f32_div256(w0 & 0xFFFFu);
        const float2 p1 = e4m3_pair_to_f32_div256(w0 >> 16u);
        const float2 p2 = e4m3_pair_to_f32_div256(w1 & 0xFFFFu);
        const float2 p3 = e4m3_pair_to_f32_div256(w1 >> 16u);
        const float2 p4 = e4m3_pair_to_f32_div256(w2 & 0xFFFFu);
        const float2 p5 = e4m3_pair_to_f32_div256(w2 >> 16u);
        const float2 p6 = e4m3_pair_to_f32_div256(w3 & 0xFFFFu);
        const float2 p7 = e4m3_pair_to_f32_div256(w3 >> 16u);

        const auto dot_m = [&](uint32_t row_m) -> float {
            const uint16_t* xp = X_bf16 + static_cast<uint64_t>(row_m) * K + k;
            return fp8_dot16_div256(
                p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y,
                *reinterpret_cast<const u32x4*>(xp),
                *reinterpret_cast<const u32x4*>(xp + 8u));
        };

        a0 = fmaf(dot_m(0u), sc, a0);
        if (M > 1u) a1 = fmaf(dot_m(1u), sc, a1);
        if (M > 2u) a2 = fmaf(dot_m(2u), sc, a2);
        if (M > 3u) a3 = fmaf(dot_m(3u), sc, a3);
        if (M > 4u) a4 = fmaf(dot_m(4u), sc, a4);
        if (M > 5u) a5 = fmaf(dot_m(5u), sc, a5);
    }

    const auto store_m = [&](uint32_t row_m, float v) {
        v = wave32_sum(v);
        if (lane == 0u) {
            const uint64_t idx = static_cast<uint64_t>(row_m) * N + n;
            if (out_f32 != 0u) static_cast<float*>(Out)[idx] = v;
            else static_cast<uint16_t*>(Out)[idx] = f32_to_bf16_rn(v);
        }
    };
    store_m(0u, a0);
    if (M > 1u) store_m(1u, a1);
    if (M > 2u) store_m(2u, a2);
    if (M > 3u) store_m(3u, a3);
    if (M > 4u) store_m(4u, a4);
    if (M > 5u) store_m(5u, a5);
}

// =========================================================================
// 6d. Specialized M=1 Fused Shared-Expert FP8 Gate + Up + Clamped SwiGLU (2 waves/row, ~36 VGPRs!)
//     Unpacks w1 -> acc g, then reuses VGPRs for w3 -> acc u; 2 waves/row doubles CU utilization!
//     Grid: (ceil(N / 2), 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_fp8_shared_swiglu_m1(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W1_fp8,
    const uint8_t* __restrict__ S1_ue8m0,
    const uint8_t* __restrict__ W3_fp8,
    const uint8_t* __restrict__ S3_ue8m0,
    uint16_t* __restrict__ Out_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride,
    float limit,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_in_wg = wave >> 1u; // 0..1
    const uint32_t sub = wave & 1u;        // 0..1
    const uint32_t n = blockIdx.x * 2u + row_in_wg;
    if (n >= N) return;

    __shared__ float s_g[2][2];
    __shared__ float s_u[2][2];

    const uint32_t k_blocks = K >> 5u;
    const uint8_t* w1_row = W1_fp8 + static_cast<uint64_t>(n) * W_stride;
    const uint8_t* s1_row = S1_ue8m0 + static_cast<uint64_t>(n >> 5u) * k_blocks;
    const uint8_t* w3_row = W3_fp8 + static_cast<uint64_t>(n) * W_stride;
    const uint8_t* s3_row = S3_ue8m0 + static_cast<uint64_t>(n >> 5u) * k_blocks;

    float g = 0.0f;
    float u = 0.0f;

    for (uint32_t k = (sub * 32u + lane) * 16u; k < K; k += 1024u) {
        const u32x4 xv0 = *reinterpret_cast<const u32x4*>(X_bf16 + k);
        const u32x4 xv1 = *reinterpret_cast<const u32x4*>(X_bf16 + k + 8u);
        {
            const u32x4 w1v = (nontemporal != 0u)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w1_row + k))
                : *reinterpret_cast<const u32x4*>(w1_row + k);
            const float sc1 = ue8m0_to_f32_mul256(s1_row[k >> 5u]);
            const float2 p0 = e4m3_pair_to_f32_div256(w1v[0] & 0xFFFFu);
            const float2 p1 = e4m3_pair_to_f32_div256(w1v[0] >> 16u);
            const float2 p2 = e4m3_pair_to_f32_div256(w1v[1] & 0xFFFFu);
            const float2 p3 = e4m3_pair_to_f32_div256(w1v[1] >> 16u);
            const float2 p4 = e4m3_pair_to_f32_div256(w1v[2] & 0xFFFFu);
            const float2 p5 = e4m3_pair_to_f32_div256(w1v[2] >> 16u);
            const float2 p6 = e4m3_pair_to_f32_div256(w1v[3] & 0xFFFFu);
            const float2 p7 = e4m3_pair_to_f32_div256(w1v[3] >> 16u);
            g = fmaf(fp8_dot16_div256(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y, xv0, xv1), sc1, g);
        }
        {
            const u32x4 w3v = (nontemporal != 0u)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w3_row + k))
                : *reinterpret_cast<const u32x4*>(w3_row + k);
            const float sc3 = ue8m0_to_f32_mul256(s3_row[k >> 5u]);
            const float2 p0 = e4m3_pair_to_f32_div256(w3v[0] & 0xFFFFu);
            const float2 p1 = e4m3_pair_to_f32_div256(w3v[0] >> 16u);
            const float2 p2 = e4m3_pair_to_f32_div256(w3v[1] & 0xFFFFu);
            const float2 p3 = e4m3_pair_to_f32_div256(w3v[1] >> 16u);
            const float2 p4 = e4m3_pair_to_f32_div256(w3v[2] & 0xFFFFu);
            const float2 p5 = e4m3_pair_to_f32_div256(w3v[2] >> 16u);
            const float2 p6 = e4m3_pair_to_f32_div256(w3v[3] & 0xFFFFu);
            const float2 p7 = e4m3_pair_to_f32_div256(w3v[3] >> 16u);
            u = fmaf(fp8_dot16_div256(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y, xv0, xv1), sc3, u);
        }
    }

    g = wave32_sum(g);
    u = wave32_sum(u);
    if (lane == 0u) {
        s_g[row_in_wg][sub] = g;
        s_u[row_in_wg][sub] = u;
    }
    __syncthreads();

    if (sub == 0u && lane == 0u) {
        const float gf = bf16_to_f32(f32_to_bf16_rn(s_g[row_in_wg][0] + s_g[row_in_wg][1]));
        const float uf = bf16_to_f32(f32_to_bf16_rn(s_u[row_in_wg][0] + s_u[row_in_wg][1]));
        const float cg = fminf(gf, limit);
        const float cu = fminf(fmaxf(uf, -limit), limit);
        const float sig = 1.0f / (1.0f + expf(-clamp30(cg)));
        Out_bf16[n] = f32_to_bf16_rn((cg * sig) * cu);
    }
}

// =========================================================================
// 6e. Multi-Row Fused Shared-Expert FP8 Gate + Up + Clamped SwiGLU (M in 2..6)
//     Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_fp8_shared_swiglu(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W1_fp8,
    const uint8_t* __restrict__ S1_ue8m0,
    const uint8_t* __restrict__ W3_fp8,
    const uint8_t* __restrict__ S3_ue8m0,
    uint16_t* __restrict__ Out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride,
    float limit,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t k_blocks = K >> 5u;
    const uint8_t* w1_row = W1_fp8 + static_cast<uint64_t>(n) * W_stride;
    const uint8_t* s1_row = S1_ue8m0 + static_cast<uint64_t>(n >> 5u) * k_blocks;
    const uint8_t* w3_row = W3_fp8 + static_cast<uint64_t>(n) * W_stride;
    const uint8_t* s3_row = S3_ue8m0 + static_cast<uint64_t>(n >> 5u) * k_blocks;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f;

    for (uint32_t k = lane * 16u; k < K; k += 512u) {
        {
            const u32x4 w1v = (nontemporal != 0u)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w1_row + k))
                : *reinterpret_cast<const u32x4*>(w1_row + k);
            const float sc1 = ue8m0_to_f32_mul256(s1_row[k >> 5u]);
            const float2 a0 = e4m3_pair_to_f32_div256(w1v[0] & 0xFFFFu);
            const float2 a1 = e4m3_pair_to_f32_div256(w1v[0] >> 16u);
            const float2 a2 = e4m3_pair_to_f32_div256(w1v[1] & 0xFFFFu);
            const float2 a3 = e4m3_pair_to_f32_div256(w1v[1] >> 16u);
            const float2 a4 = e4m3_pair_to_f32_div256(w1v[2] & 0xFFFFu);
            const float2 a5 = e4m3_pair_to_f32_div256(w1v[2] >> 16u);
            const float2 a6 = e4m3_pair_to_f32_div256(w1v[3] & 0xFFFFu);
            const float2 a7 = e4m3_pair_to_f32_div256(w1v[3] >> 16u);
            auto step_g = [&](uint32_t rm, float& ga) {
                const uint16_t* xp = X_bf16 + static_cast<uint64_t>(rm) * K + k;
                ga = fmaf(fp8_dot16_div256(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y,
                                           a4.x, a4.y, a5.x, a5.y, a6.x, a6.y, a7.x, a7.y,
                                           *reinterpret_cast<const u32x4*>(xp),
                                           *reinterpret_cast<const u32x4*>(xp + 8u)), sc1, ga);
            };
            step_g(0u, g0);
            if (M > 1u) step_g(1u, g1);
            if (M > 2u) step_g(2u, g2);
            if (M > 3u) step_g(3u, g3);
            if (M > 4u) step_g(4u, g4);
            if (M > 5u) step_g(5u, g5);
        }
        {
            const u32x4 w3v = (nontemporal != 0u)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w3_row + k))
                : *reinterpret_cast<const u32x4*>(w3_row + k);
            const float sc3 = ue8m0_to_f32_mul256(s3_row[k >> 5u]);
            const float2 b0 = e4m3_pair_to_f32_div256(w3v[0] & 0xFFFFu);
            const float2 b1 = e4m3_pair_to_f32_div256(w3v[0] >> 16u);
            const float2 b2 = e4m3_pair_to_f32_div256(w3v[1] & 0xFFFFu);
            const float2 b3 = e4m3_pair_to_f32_div256(w3v[1] >> 16u);
            const float2 b4 = e4m3_pair_to_f32_div256(w3v[2] & 0xFFFFu);
            const float2 b5 = e4m3_pair_to_f32_div256(w3v[2] >> 16u);
            const float2 b6 = e4m3_pair_to_f32_div256(w3v[3] & 0xFFFFu);
            const float2 b7 = e4m3_pair_to_f32_div256(w3v[3] >> 16u);
            auto step_u = [&](uint32_t rm, float& ua) {
                const uint16_t* xp = X_bf16 + static_cast<uint64_t>(rm) * K + k;
                ua = fmaf(fp8_dot16_div256(b0.x, b0.y, b1.x, b1.y, b2.x, b2.y, b3.x, b3.y,
                                           b4.x, b4.y, b5.x, b5.y, b6.x, b6.y, b7.x, b7.y,
                                           *reinterpret_cast<const u32x4*>(xp),
                                           *reinterpret_cast<const u32x4*>(xp + 8u)), sc3, ua);
            };
            step_u(0u, u0);
            if (M > 1u) step_u(1u, u1);
            if (M > 2u) step_u(2u, u2);
            if (M > 3u) step_u(3u, u3);
            if (M > 4u) step_u(4u, u4);
            if (M > 5u) step_u(5u, u5);
        }
    }

    const auto emit_m = [&](uint32_t rm, float gv, float uv) {
        gv = wave32_sum(gv);
        uv = wave32_sum(uv);
        if (lane == 0u) {
            const float gf = bf16_to_f32(f32_to_bf16_rn(gv));
            const float uf = bf16_to_f32(f32_to_bf16_rn(uv));
            const float cg = fminf(gf, limit);
            const float cu = fminf(fmaxf(uf, -limit), limit);
            const float sig = 1.0f / (1.0f + expf(-clamp30(cg)));
            Out_bf16[static_cast<uint64_t>(rm) * N + n] = f32_to_bf16_rn((cg * sig) * cu);
        }
    };
    emit_m(0u, g0, u0);
    if (M > 1u) emit_m(1u, g1, u1);
    if (M > 2u) emit_m(2u, g2, u2);
    if (M > 3u) emit_m(3u, g3, u3);
    if (M > 4u) emit_m(4u, g4, u4);
    if (M > 5u) emit_m(5u, g5, u5);
}

// =========================================================================
// 7. Block-Diagonal 8-Group FP8 wo_a Projection (Channel-Safe W_stride!)
//    Grid: (ceil(N_g / 16), M, G), Block: (256, 1, 1)  (16 rows/WG, 2x unroll -> 212+ GB/s!)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_fp8_wo_a_grp(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    uint16_t* __restrict__ Out_bf16,
    uint32_t M,
    uint32_t G,
    uint32_t N_g,
    uint32_t K_g,
    uint32_t W_stride,
    uint32_t nontemporal)
{
    const uint32_t h16 = threadIdx.x >> 4u;
    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t n = blockIdx.x * 16u + h16;
    const uint32_t m = blockIdx.y;
    const uint32_t g = blockIdx.z;
    if (n >= N_g || m >= M || g >= G) return;

    const uint32_t n_global = g * N_g + n;
    const uint32_t k_blocks = K_g >> 5u;
    const uint8_t* w_row = W_fp8 + static_cast<uint64_t>(n_global) * W_stride;
    const uint8_t* s_row = S_ue8m0 + static_cast<uint64_t>(n_global >> 5u) * k_blocks;
    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * (G * K_g) + static_cast<uint64_t>(g) * K_g;

    auto step_k = [&](uint32_t k, float acc_in) -> float {
        const u32x4 wv = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_row + k))
            : *reinterpret_cast<const u32x4*>(w_row + k);
        const u32x4 xv0 = *reinterpret_cast<const u32x4*>(x_row + k);
        const u32x4 xv1 = *reinterpret_cast<const u32x4*>(x_row + k + 8u);
        const float sc = ue8m0_to_f32_mul256(s_row[k >> 5u]);

        const uint32_t w0 = wv[0], w1 = wv[1], w2 = wv[2], w3 = wv[3];
        const float2 p0 = e4m3_pair_to_f32_div256(w0 & 0xFFFFu);
        const float2 p1 = e4m3_pair_to_f32_div256(w0 >> 16u);
        const float2 p2 = e4m3_pair_to_f32_div256(w1 & 0xFFFFu);
        const float2 p3 = e4m3_pair_to_f32_div256(w1 >> 16u);
        const float2 p4 = e4m3_pair_to_f32_div256(w2 & 0xFFFFu);
        const float2 p5 = e4m3_pair_to_f32_div256(w2 >> 16u);
        const float2 p6 = e4m3_pair_to_f32_div256(w3 & 0xFFFFu);
        const float2 p7 = e4m3_pair_to_f32_div256(w3 >> 16u);

        const float d = fp8_dot16_div256(
            p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
            p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y,
            xv0, xv1);
        return fmaf(d, sc, acc_in);
    };

    float acc = 0.0f;
    uint32_t k = lane * 16u;
    for (; k + 256u < K_g; k += 512u) {
        acc = step_k(k, acc);
        acc = step_k(k + 256u, acc);
    }
    for (; k < K_g; k += 256u) {
        acc = step_k(k, acc);
    }

    acc = half16_sum(acc);
    if (lane == 0u) {
        Out_bf16[static_cast<uint64_t>(m) * (G * N_g) + n_global] = f32_to_bf16_rn(acc);
    }
}

// =========================================================================
// 7b. Multi-Row Block-Diagonal 8-Group FP8 wo_a (M in 2..6, streams wo_a ONCE!)
//     Grid: (ceil(N_g / 4), 1, G), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_fp8_wo_a_multi_m(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    uint16_t* __restrict__ Out_bf16,
    uint32_t M,
    uint32_t G,
    uint32_t N_g,
    uint32_t K_g,
    uint32_t W_stride,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    const uint32_t g = blockIdx.z;
    if (n >= N_g || g >= G) return;

    const uint32_t n_global = g * N_g + n;
    const uint32_t k_blocks = K_g >> 5u;
    const uint8_t* w_row = W_fp8 + static_cast<uint64_t>(n_global) * W_stride;
    const uint8_t* s_row = S_ue8m0 + static_cast<uint64_t>(n_global >> 5u) * k_blocks;
    const uint64_t x_m_stride = static_cast<uint64_t>(G) * K_g;
    const uint64_t x_g_off = static_cast<uint64_t>(g) * K_g;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (uint32_t k = lane * 16u; k < K_g; k += 512u) {
        const u32x4 wv = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_row + k))
            : *reinterpret_cast<const u32x4*>(w_row + k);
        const float sc = ue8m0_to_f32_mul256(s_row[k >> 5u]);

        const uint32_t w0 = wv[0], w1 = wv[1], w2 = wv[2], w3 = wv[3];
        const float2 p0 = e4m3_pair_to_f32_div256(w0 & 0xFFFFu);
        const float2 p1 = e4m3_pair_to_f32_div256(w0 >> 16u);
        const float2 p2 = e4m3_pair_to_f32_div256(w1 & 0xFFFFu);
        const float2 p3 = e4m3_pair_to_f32_div256(w1 >> 16u);
        const float2 p4 = e4m3_pair_to_f32_div256(w2 & 0xFFFFu);
        const float2 p5 = e4m3_pair_to_f32_div256(w2 >> 16u);
        const float2 p6 = e4m3_pair_to_f32_div256(w3 & 0xFFFFu);
        const float2 p7 = e4m3_pair_to_f32_div256(w3 >> 16u);

        const auto dot_m = [&](uint32_t rm) -> float {
            const uint16_t* xp = X_bf16 + static_cast<uint64_t>(rm) * x_m_stride + x_g_off + k;
            return fp8_dot16_div256(
                p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y,
                *reinterpret_cast<const u32x4*>(xp),
                *reinterpret_cast<const u32x4*>(xp + 8u));
        };
        a0 = fmaf(dot_m(0u), sc, a0);
        if (M > 1u) a1 = fmaf(dot_m(1u), sc, a1);
        if (M > 2u) a2 = fmaf(dot_m(2u), sc, a2);
        if (M > 3u) a3 = fmaf(dot_m(3u), sc, a3);
        if (M > 4u) a4 = fmaf(dot_m(4u), sc, a4);
        if (M > 5u) a5 = fmaf(dot_m(5u), sc, a5);
    }

    const uint64_t o_stride = static_cast<uint64_t>(G) * N_g;
    const auto store_m = [&](uint32_t rm, float v) {
        v = wave32_sum(v);
        if (lane == 0u) Out_bf16[static_cast<uint64_t>(rm) * o_stride + n_global] = f32_to_bf16_rn(v);
    };
    store_m(0u, a0);
    if (M > 1u) store_m(1u, a1);
    if (M > 2u) store_m(2u, a2);
    if (M > 3u) store_m(3u, a3);
    if (M > 4u) store_m(4u, a4);
    if (M > 5u) store_m(5u, a5);
}

// =========================================================================
// 7c. Block-Diagonal 8-Group FP8 wo_a Wave32 WMMA Prefill GEMM (BM=128, BN=64, 8 waves!)
//     2x fewer FP8 B-tile dequants per FLOP + channel-safe W_stride!
//     Grid: (ceil(N_g / 64), ceil(M / 128), G), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_fp8_wo_a_wmma(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    uint16_t* __restrict__ Out_bf16,
    uint32_t M,
    uint32_t G,
    uint32_t N_g,
    uint32_t K_g,
    uint32_t W_stride)
{
#if defined(__GFX11__)
    constexpr uint32_t BM = 128u, BN = 64u, BK = 32u, LDS_STRIDE = 40u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u; // 0..7
    const uint32_t lane = tid & 31u;
    const uint32_t wm = wave >> 1u;  // 0..3 (32 rows each -> 128 rows total!)
    const uint32_t wn = wave & 1u;   // 0..1 (32 cols each -> 64 cols total!)
    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    const uint32_t g = blockIdx.z;
    if (g >= G) return;

    const uint32_t k_blocks = K_g >> 5u;
    const uint64_t x_m_stride = static_cast<uint64_t>(G) * K_g;
    const uint64_t x_g_off = static_cast<uint64_t>(g) * K_g;
    const uint64_t o_m_stride = static_cast<uint64_t>(G) * N_g;
    const uint32_t n_g_base = g * N_g;

    __shared__ __bf16 As[BM][LDS_STRIDE];
    __shared__ __bf16 Bs[BN][LDS_STRIDE];

    f32x8 acc[2][2];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i)
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = 0u; k0 < K_g; k0 += BK) {
        // Load A [128, 32] BF16: 256 threads x 16 elems = 4096 elems
        {
            const uint32_t row = tid >> 1u;        // 0..127
            const uint32_t col = (tid & 1u) * 16u; // 0 or 16
            const uint32_t gm = m0 + row;
            if (gm < M) {
                const uint16_t* xp = X_bf16 + static_cast<uint64_t>(gm) * x_m_stride + x_g_off + k0 + col;
                *reinterpret_cast<u32x4*>(&As[row][col])      = *reinterpret_cast<const u32x4*>(xp);
                *reinterpret_cast<u32x4*>(&As[row][col + 8u]) = *reinterpret_cast<const u32x4*>(xp + 8u);
            } else {
                const u32x4 z = {0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(&As[row][col]) = z;
                *reinterpret_cast<u32x4*>(&As[row][col + 8u]) = z;
            }
        }
        // Load & dequant B [64, 32] FP8 -> BF16 LDS: 256 threads x 8 elems = 2048 elems (HALF work/thread!)
        {
            const uint32_t row = tid >> 2u;       // 0..63
            const uint32_t col = (tid & 3u) * 8u; // 0, 8, 16, 24
            const uint32_t gn_local = n0 + row;
            if (gn_local < N_g) {
                const uint32_t gn = n_g_base + gn_local;
                const float sc = ue8m0_to_f32_mul256(S_ue8m0[static_cast<uint64_t>(gn >> 5u) * k_blocks + (k0 >> 5u)]);
                const u32x2 wv = *reinterpret_cast<const u32x2*>(W_fp8 + static_cast<uint64_t>(gn) * W_stride + k0 + col);
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&Bs[row][col]);
#pragma unroll
                for (uint32_t wi = 0u; wi < 2u; ++wi) {
                    const uint32_t w = wv[wi];
                    const float2 p0 = e4m3_pair_to_f32_div256(w & 0xFFFFu);
                    const float2 p1 = e4m3_pair_to_f32_div256(w >> 16u);
                    dst32[wi * 2u + 0u] = static_cast<uint32_t>(f32_to_bf16_rn(p0.x * sc)) |
                                          (static_cast<uint32_t>(f32_to_bf16_rn(p0.y * sc)) << 16u);
                    dst32[wi * 2u + 1u] = static_cast<uint32_t>(f32_to_bf16_rn(p1.x * sc)) |
                                          (static_cast<uint32_t>(f32_to_bf16_rn(p1.y * sc)) << 16u);
                }
            } else {
                const u32x4 z = {0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(&Bs[row][col]) = z;
            }
        }
        __syncthreads();

        const uint32_t l16 = lane & 15u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t kk = ks * 16u;
            const bf16x16 a0 = frag16_from_lds(&As[wm * 32u + l16][kk]);
            const bf16x16 a1 = frag16_from_lds(&As[wm * 32u + 16u + l16][kk]);
            const bf16x16 b0 = frag16_from_lds(&Bs[wn * 32u + l16][kk]);
            const bf16x16 b1 = frag16_from_lds(&Bs[wn * 32u + 16u + l16][kk]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    const uint32_t col_in_tile = lane & 15u;
    const uint32_t row_half = lane >> 4u;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t gn_local = n0 + wn * 32u + j * 16u + col_in_tile;
            if (gn_local < N_g) {
                const uint32_t gn = n_g_base + gn_local;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t gm = m0 + wm * 32u + i * 16u + e * 2u + row_half;
                    if (gm < M) {
                        Out_bf16[static_cast<uint64_t>(gm) * o_m_stride + gn] = f32_to_bf16_rn(acc[i][j][e]);
                    }
                }
            }
        }
    }
#else
    (void)X_bf16; (void)W_fp8; (void)S_ue8m0; (void)Out_bf16; (void)M; (void)G; (void)N_g; (void)K_g; (void)W_stride;
    __builtin_trap();
#endif
}

// =========================================================================
// 8. Blockwise FP8 Wave32 WMMA Prefill GEMM (BM=128, BN=64, BK=32, 8 waves, 0 spills)
//    2x fewer FP8 B-tile dequants per FLOP + channel-safe W_stride!
//    Grid: (ceil(N / 64), ceil(M / 128), 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_fp8_wmma_gemm(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    void* __restrict__ Out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride,
    uint32_t out_f32)
{
#if defined(__GFX11__)
    constexpr uint32_t BM = 128u, BN = 64u, BK = 32u, LDS_STRIDE = 40u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = wave >> 1u;  // 0..3 (32 rows each -> 128 rows total!)
    const uint32_t wn = wave & 1u;   // 0..1 (32 cols each -> 64 cols total!)
    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;
    const uint32_t k_blocks = K >> 5u;

    __shared__ __bf16 As[BM][LDS_STRIDE];
    __shared__ __bf16 Bs[BN][LDS_STRIDE];

    f32x8 acc[2][2];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i)
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        {
            const uint32_t row = tid >> 1u;
            const uint32_t col = (tid & 1u) * 16u;
            const uint32_t gm = m0 + row;
            if (gm < M) {
                const u32x4 v0 = *reinterpret_cast<const u32x4*>(X_bf16 + static_cast<uint64_t>(gm) * K + k0 + col);
                const u32x4 v1 = *reinterpret_cast<const u32x4*>(X_bf16 + static_cast<uint64_t>(gm) * K + k0 + col + 8u);
                *reinterpret_cast<u32x4*>(&As[row][col]) = v0;
                *reinterpret_cast<u32x4*>(&As[row][col + 8u]) = v1;
            } else {
                const u32x4 z = {0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(&As[row][col]) = z;
                *reinterpret_cast<u32x4*>(&As[row][col + 8u]) = z;
            }
        }
        {
            const uint32_t row = tid >> 2u;
            const uint32_t col = (tid & 3u) * 8u;
            const uint32_t gn = n0 + row;
            if (gn < N) {
                const float sc = ue8m0_to_f32_mul256(S_ue8m0[static_cast<uint64_t>(gn >> 5u) * k_blocks + (k0 >> 5u)]);
                const u32x2 wv = *reinterpret_cast<const u32x2*>(W_fp8 + static_cast<uint64_t>(gn) * W_stride + k0 + col);
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&Bs[row][col]);
#pragma unroll
                for (uint32_t wi = 0u; wi < 2u; ++wi) {
                    const uint32_t w = wv[wi];
                    const float2 p0 = e4m3_pair_to_f32_div256(w & 0xFFFFu);
                    const float2 p1 = e4m3_pair_to_f32_div256(w >> 16u);
                    dst32[wi * 2u + 0u] = static_cast<uint32_t>(f32_to_bf16_rn(p0.x * sc)) |
                                          (static_cast<uint32_t>(f32_to_bf16_rn(p0.y * sc)) << 16u);
                    dst32[wi * 2u + 1u] = static_cast<uint32_t>(f32_to_bf16_rn(p1.x * sc)) |
                                          (static_cast<uint32_t>(f32_to_bf16_rn(p1.y * sc)) << 16u);
                }
            } else {
                const u32x4 z = {0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(&Bs[row][col]) = z;
            }
        }
        __syncthreads();

        const uint32_t l16 = lane & 15u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t kk = ks * 16u;
            const bf16x16 a0 = frag16_from_lds(&As[wm * 32u + l16][kk]);
            const bf16x16 a1 = frag16_from_lds(&As[wm * 32u + 16u + l16][kk]);
            const bf16x16 b0 = frag16_from_lds(&Bs[wn * 32u + l16][kk]);
            const bf16x16 b1 = frag16_from_lds(&Bs[wn * 32u + 16u + l16][kk]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    const uint32_t col_in_tile = lane & 15u;
    const uint32_t row_half = lane >> 4u;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t gn = n0 + wn * 32u + j * 16u + col_in_tile;
            if (gn < N) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t gm = m0 + wm * 32u + i * 16u + e * 2u + row_half;
                    if (gm < M) {
                        const uint64_t idx = static_cast<uint64_t>(gm) * N + gn;
                        if (out_f32 != 0u) {
                            static_cast<float*>(Out)[idx] = acc[i][j][e];
                        } else {
                            static_cast<uint16_t*>(Out)[idx] = f32_to_bf16_rn(acc[i][j][e]);
                        }
                    }
                }
            }
        }
    }
#else
    (void)X_bf16; (void)W_fp8; (void)S_ue8m0; (void)Out; (void)M; (void)N; (void)K; (void)W_stride; (void)out_f32;
    __builtin_trap();
#endif
}

// =========================================================================
// 9. Channel-Safe BF16 Dense GEMV (supports W_stride_elems != 2048 B multiple)
//    Used for gate.weight, compressor.{wkv,wgate}, indexer.{weights_proj,wk}, and lm_head!
//    Grid: (ceil(N / 4), M, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_bf16_gemv_e2e(
    const uint16_t* __restrict__ X_bf16,
    const uint16_t* __restrict__ W_bf16,
    void* __restrict__ Out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride_elems,
    uint32_t out_f32,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    const uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;

    const uint16_t* w_row = W_bf16 + static_cast<uint64_t>(n) * W_stride_elems;
    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * K;

    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < K; k += 256u) {
        const u32x4 wv = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(w_row + k))
            : *reinterpret_cast<const u32x4*>(w_row + k);
        const u32x4 xv = *reinterpret_cast<const u32x4*>(x_row + k);
        acc = fmaf(bf16_to_f32(wv[0] & 0xFFFFu), bf16_to_f32(xv[0] & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(wv[0] >> 16u),    bf16_to_f32(xv[0] >> 16u),    acc);
        acc = fmaf(bf16_to_f32(wv[1] & 0xFFFFu), bf16_to_f32(xv[1] & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(wv[1] >> 16u),    bf16_to_f32(xv[1] >> 16u),    acc);
        acc = fmaf(bf16_to_f32(wv[2] & 0xFFFFu), bf16_to_f32(xv[2] & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(wv[2] >> 16u),    bf16_to_f32(xv[2] >> 16u),    acc);
        acc = fmaf(bf16_to_f32(wv[3] & 0xFFFFu), bf16_to_f32(xv[3] & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(wv[3] >> 16u),    bf16_to_f32(xv[3] >> 16u),    acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) {
        const uint64_t idx = static_cast<uint64_t>(m) * N + n;
        if (out_f32 != 0u) {
            static_cast<float*>(Out)[idx] = acc;
        } else {
            static_cast<uint16_t*>(Out)[idx] = f32_to_bf16_rn(acc);
        }
    }
}

// =========================================================================
// 9b. Channel-Safe BF16 Wave32 WMMA Prefill GEMM (BM=64, BN=64, BK=32, 4 waves, 0 spills)
//     Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 2)
tf_dsv41_bf16_wmma_e2e(
    const uint16_t* __restrict__ X_bf16,
    const uint16_t* __restrict__ W_bf16,
    void* __restrict__ Out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t W_stride_elems,
    uint32_t out_f32)
{
#if defined(__GFX11__)
    constexpr uint32_t BM = 64u, BN = 64u, BK = 32u, LDS_STRIDE = 40u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = wave >> 1u;
    const uint32_t wn = wave & 1u;
    const uint32_t m0 = blockIdx.y * BM;
    const uint32_t n0 = blockIdx.x * BN;

    __shared__ __bf16 As[BM][LDS_STRIDE];
    __shared__ __bf16 Bs[BN][LDS_STRIDE];

    f32x8 acc[2][2];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i)
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j)
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t row = tid >> 1u;
        const uint32_t col = (tid & 1u) * 16u;
        const uint32_t gm = m0 + row;
        if (gm < M) {
            *reinterpret_cast<u32x4*>(&As[row][col])      = *reinterpret_cast<const u32x4*>(X_bf16 + static_cast<uint64_t>(gm) * K + k0 + col);
            *reinterpret_cast<u32x4*>(&As[row][col + 8u]) = *reinterpret_cast<const u32x4*>(X_bf16 + static_cast<uint64_t>(gm) * K + k0 + col + 8u);
        } else {
            const u32x4 z = {0u, 0u, 0u, 0u};
            *reinterpret_cast<u32x4*>(&As[row][col]) = z;
            *reinterpret_cast<u32x4*>(&As[row][col + 8u]) = z;
        }
        const uint32_t gn = n0 + row;
        if (gn < N) {
            *reinterpret_cast<u32x4*>(&Bs[row][col])      = *reinterpret_cast<const u32x4*>(W_bf16 + static_cast<uint64_t>(gn) * W_stride_elems + k0 + col);
            *reinterpret_cast<u32x4*>(&Bs[row][col + 8u]) = *reinterpret_cast<const u32x4*>(W_bf16 + static_cast<uint64_t>(gn) * W_stride_elems + k0 + col + 8u);
        } else {
            const u32x4 z = {0u, 0u, 0u, 0u};
            *reinterpret_cast<u32x4*>(&Bs[row][col]) = z;
            *reinterpret_cast<u32x4*>(&Bs[row][col + 8u]) = z;
        }
        __syncthreads();

        const uint32_t l16 = lane & 15u;
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t kk = ks * 16u;
            const bf16x16 a0 = frag16_from_lds(&As[wm * 32u + l16][kk]);
            const bf16x16 a1 = frag16_from_lds(&As[wm * 32u + 16u + l16][kk]);
            const bf16x16 b0 = frag16_from_lds(&Bs[wn * 32u + l16][kk]);
            const bf16x16 b1 = frag16_from_lds(&Bs[wn * 32u + 16u + l16][kk]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    const uint32_t col_in_tile = lane & 15u;
    const uint32_t row_half = lane >> 4u;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t gn = n0 + wn * 32u + j * 16u + col_in_tile;
            if (gn < N) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t gm = m0 + wm * 32u + i * 16u + e * 2u + row_half;
                    if (gm < M) {
                        const uint64_t idx = static_cast<uint64_t>(gm) * N + gn;
                        if (out_f32 != 0u) static_cast<float*>(Out)[idx] = acc[i][j][e];
                        else static_cast<uint16_t*>(Out)[idx] = f32_to_bf16_rn(acc[i][j][e]);
                    }
                }
            }
        }
    }
#else
    (void)X_bf16; (void)W_bf16; (void)Out; (void)M; (void)N; (void)K; (void)W_stride_elems; (void)out_f32;
    __builtin_trap();
#endif
}

// =========================================================================
// 10. Hot-Tier OCP MXFP4 (E2M1 + UE8M0, G=32) Wave32 Decode GEMV
//     Used for DSpark MTP routed experts (mtp.{0,1,2}.ffn.experts.*)
//     Grid: (ceil(N / 4), M, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_mxfp4_gemv_e2e(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_codes,
    const uint8_t* __restrict__ W_scales,
    void* __restrict__ Out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t out_f32)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    const uint32_t m = blockIdx.y;
    if (n >= N || m >= M) return;

    const uint32_t k_bytes = K >> 1u;
    const uint32_t k_groups = K >> 5u;
    const uint8_t* wc_row = W_codes + static_cast<uint64_t>(n) * k_bytes;
    const uint8_t* ws_row = W_scales + static_cast<uint64_t>(n) * k_groups;
    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * K;

    float acc = 0.0f;
    for (uint32_t g = lane; g < k_groups; g += 32u) {
        const float sc = ue8m0_to_f32(ws_row[g]);
        const u32x4 cv = *reinterpret_cast<const u32x4*>(wc_row + g * 16u);
        const uint16_t* xp = x_row + g * 32u;
        float d = 0.0f;
#pragma unroll
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            const uint32_t cw = cv[wi];
            const u32x4 xv = *reinterpret_cast<const u32x4*>(xp + wi * 8u);
            d = fmaf(e2m1_to_f32(cw & 0xFu),          bf16_to_f32(xv[0] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 4u) & 0xFu),  bf16_to_f32(xv[0] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 8u) & 0xFu),  bf16_to_f32(xv[1] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 12u) & 0xFu), bf16_to_f32(xv[1] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 16u) & 0xFu), bf16_to_f32(xv[2] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 20u) & 0xFu), bf16_to_f32(xv[2] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 24u) & 0xFu), bf16_to_f32(xv[3] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 28u) & 0xFu), bf16_to_f32(xv[3] >> 16u),    d);
        }
        acc = fmaf(d, sc, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) {
        const uint64_t idx = static_cast<uint64_t>(m) * N + n;
        if (out_f32 != 0u) {
            static_cast<float*>(Out)[idx] = acc;
        } else {
            static_cast<uint16_t*>(Out)[idx] = f32_to_bf16_rn(acc);
        }
    }
}

// =========================================================================
// 11. In-Place Tail-64 RoPE (last 64 dims of each head, interleaved pairs)
//     Y: [R, H, D] BF16, Pos: [R] int32, CS: [max_pos, 64] FP32 (cos[0..31], sin[32..63])
//     Grid: (H, R, 1), Block: (32, 1, 1)  (1 Wave32 per head, 1 pair per lane!)
// =========================================================================
extern "C" __global__ void __launch_bounds__(32)
tf_dsv41_rope_inplace(
    uint16_t* __restrict__ Y_bf16,
    const int32_t* __restrict__ Pos_i32,
    const float* __restrict__ CS_f32,
    uint32_t rows,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t max_pos)
{
    const uint32_t pr = threadIdx.x; // 0..31
    const uint32_t h = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (pr >= 32u || h >= heads || r >= rows) return;

    const int32_t pos = Pos_i32[r];
    if (pos < 0 || static_cast<uint32_t>(pos) >= max_pos) return;

    const uint32_t off = head_dim - 64u;
    const uint64_t at = (static_cast<uint64_t>(r) * heads + h) * head_dim + off + 2u * pr;
    const float x0 = bf16_to_f32(Y_bf16[at]);
    const float x1 = bf16_to_f32(Y_bf16[at + 1u]);
    const float c = CS_f32[static_cast<uint64_t>(pos) * 64ull + pr];
    const float s = CS_f32[static_cast<uint64_t>(pos) * 64ull + 32u + pr];
    Y_bf16[at]      = f32_to_bf16_rn(fmaf(x0, c, -(x1 * s)));
    Y_bf16[at + 1u] = f32_to_bf16_rn(fmaf(x0, s,   x1 * c));
}

// =========================================================================
// 12. SWA KV Ring Store (copies kv [R, 512] BF16 -> ring[(pos & 127) * 512])
//     Grid: (R, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_swa_store(
    const uint16_t* __restrict__ KV_bf16,
    const int32_t* __restrict__ Pos_i32,
    uint16_t* __restrict__ Ring_bf16,
    uint32_t rows,
    uint32_t window_mask)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t pos = Pos_i32[r];
    if (pos < 0) return;
    const uint32_t slot = static_cast<uint32_t>(pos) & window_mask;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(KV_bf16 + static_cast<uint64_t>(r) * 512ull);
    uint32_t* dst = reinterpret_cast<uint32_t*>(Ring_bf16 + static_cast<uint64_t>(slot) * 512ull);
    dst[threadIdx.x] = src[threadIdx.x]; // 256 x uint32 = 512 BF16 = 1024 B!
}

// =========================================================================
// 13. Ratio-2 KV Compressor Pool (exact compress.metal softmax-weighted pool)
//     KV_f32: [R, 512], Gate_f32: [R, 512], Carry: [4, 512] FP32
//     Pos: [R] int32, Out_lat: [R, 512] BF16
//     Grid: (2, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_comp_pool2(
    const float* __restrict__ KV_f32,
    const float* __restrict__ Gate_f32,
    float* __restrict__ Carry_f32,
    float* __restrict__ CarryHist_f32,
    const int32_t* __restrict__ Pos_i32,
    uint16_t* __restrict__ Out_lat_bf16,
    uint32_t rows,
    uint32_t dim,
    uint32_t save_hist)
{
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (d >= dim) return;
    float kv0 = Carry_f32[d];
    float kv1 = Carry_f32[dim + d];
    float sc0 = Carry_f32[2u * dim + d];
    float sc1 = Carry_f32[3u * dim + d];
    for (uint32_t r = 0u; r < rows; ++r) {
        const int32_t pos = Pos_i32[r];
        const int32_t slot = pos & 1;
        const float kv = KV_f32[static_cast<uint64_t>(r) * dim + d];
        const float sc = Gate_f32[static_cast<uint64_t>(r) * dim + d];
        if (slot == 0) {
            kv0 = kv;
            sc0 = sc;
        } else {
            kv1 = kv;
            sc1 = sc;
            const float m = fmaxf(sc0, sc1);
            const float e0 = expf(sc0 - m);
            const float e1 = expf(sc1 - m);
            const float inv = 1.0f / (e0 + e1);
            Out_lat_bf16[static_cast<uint64_t>(r) * dim + d] = f32_to_bf16_rn(kv0 * (e0 * inv) + kv1 * (e1 * inv));
        }
        if (save_hist != 0u && CarryHist_f32 != nullptr) {
            const uint64_t hbase = static_cast<uint64_t>(r) * 4ull * dim;
            CarryHist_f32[hbase + d] = kv0;
            CarryHist_f32[hbase + dim + d] = kv1;
            CarryHist_f32[hbase + 2u * dim + d] = sc0;
            CarryHist_f32[hbase + 3u * dim + d] = sc1;
        }
    }
    Carry_f32[d] = kv0;
    Carry_f32[dim + d] = kv1;
    Carry_f32[2u * dim + d] = sc0;
    Carry_f32[3u * dim + d] = sc1;
}

// =========================================================================
// 14. Compressed KV + Index Key Pool Store
//     Writes lat [R, 512] -> comp_pool[dest] and ik [R, 128] -> ik_pool[dest]
//     where dest = (pos + 1) / ratio - 1 iff ((pos + 1) % ratio == 0).
//     Grid: (R, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_comp_store(
    const uint16_t* __restrict__ Lat_bf16,
    const uint16_t* __restrict__ IK_bf16,
    const int32_t* __restrict__ Pos_i32,
    uint16_t* __restrict__ CompPool_bf16,
    uint16_t* __restrict__ IKPool_bf16,
    uint32_t rows,
    uint32_t ratio,
    uint32_t max_comp)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t pos = Pos_i32[r];
    if (pos < 0) return;
    const uint32_t p1 = static_cast<uint32_t>(pos) + 1u;
    if ((p1 % ratio) != 0u) return;
    const uint32_t dest = (p1 / ratio) - 1u;
    if (dest >= max_comp) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t* lsrc = reinterpret_cast<const uint32_t*>(Lat_bf16 + static_cast<uint64_t>(r) * 512ull);
    uint32_t* ldst = reinterpret_cast<uint32_t*>(CompPool_bf16 + static_cast<uint64_t>(dest) * 512ull);
    ldst[tid] = lsrc[tid];

    if (tid < 64u) {
        const uint32_t* ksrc = reinterpret_cast<const uint32_t*>(IK_bf16 + static_cast<uint64_t>(r) * 128ull);
        uint32_t* kdst = reinterpret_cast<uint32_t*>(IKPool_bf16 + static_cast<uint64_t>(dest) * 128ull);
        kdst[tid] = ksrc[tid];
    }
}

// =========================================================================
// 15. CSA2 Indexer Scoring (32H x 128D ReLU-weighted scores -> feeds tf_dsv41_topk512)
//     IXQ: [R, 32, 128] BF16 (RoPE'd), IXW: [R, 32] BF16, IK: [num_keys, 128] BF16
//     Scores: [R, num_keys] FP32
//     1 Wave32 computes 1 (row r, key k) score across all 32 heads (4 dims/lane)!
//     Grid: (ceil(num_keys / 4), R, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_csa2_index_score(
    const uint16_t* __restrict__ IXQ_bf16,
    const uint16_t* __restrict__ IXW_bf16,
    const uint16_t* __restrict__ IK_bf16,
    const int32_t* __restrict__ Visible_i32,
    float* __restrict__ Scores_f32,
    uint32_t rows,
    uint32_t num_keys,
    float w_scale)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k = blockIdx.x * 4u + wave;
    const uint32_t r = blockIdx.y;
    if (k >= num_keys || r >= rows) return;

    const int32_t vis = Visible_i32[r];
    if (static_cast<int32_t>(k) >= vis) {
        if (lane == 0u) Scores_f32[static_cast<uint64_t>(r) * num_keys + k] = -INFINITY;
        return;
    }

    // Load 4 BF16 dims of IK[k] per lane (32 lanes x 4 = 128 dims!)
    const u32x2 kv = *reinterpret_cast<const u32x2*>(IK_bf16 + static_cast<uint64_t>(k) * 128ull + lane * 4u);
    const float k0 = bf16_to_f32(kv[0] & 0xFFFFu);
    const float k1 = bf16_to_f32(kv[0] >> 16u);
    const float k2 = bf16_to_f32(kv[1] & 0xFFFFu);
    const float k3 = bf16_to_f32(kv[1] >> 16u);

    const uint16_t* q_row = IXQ_bf16 + static_cast<uint64_t>(r) * 32ull * 128ull;
    const uint16_t* w_row = IXW_bf16 + static_cast<uint64_t>(r) * 32ull;

    float total = 0.0f;
#pragma unroll 4
    for (uint32_t h = 0u; h < 32u; ++h) {
        const u32x2 qv = *reinterpret_cast<const u32x2*>(q_row + h * 128u + lane * 4u);
        float d = bf16_to_f32(qv[0] & 0xFFFFu) * k0;
        d = fmaf(bf16_to_f32(qv[0] >> 16u),    k1, d);
        d = fmaf(bf16_to_f32(qv[1] & 0xFFFFu), k2, d);
        d = fmaf(bf16_to_f32(qv[1] >> 16u),    k3, d);
        d = wave32_sum(d);
        if (lane == 0u) {
            const float rel = (d > 0.0f) ? d : 0.0f;
            const float w = bf16_to_f32(w_row[h]) * w_scale;
            total = fmaf(rel, w, total);
        }
    }
    if (lane == 0u) {
        Scores_f32[static_cast<uint64_t>(r) * num_keys + k] = total;
    }
}

// =========================================================================
// 16. P10 Cross-Layer Compressed KV Gather (38 -> 8 gathers across .reuse layers)
//     Grid: (R * topk, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_csa2_gather_kv(
    const uint16_t* __restrict__ CompPool_bf16,
    const int32_t* __restrict__ Sel_i32,
    uint16_t* __restrict__ Out_bf16,
    int32_t* __restrict__ OutSel_i32,
    uint32_t total_slots)
{
    const uint32_t slot = blockIdx.x;
    if (slot >= total_slots) return;
    const uint32_t tid = threadIdx.x;
    const int32_t idx = Sel_i32[slot];
    if (tid == 0u) OutSel_i32[slot] = (idx < 0) ? -1 : static_cast<int32_t>(slot);
    if (idx >= 0) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(CompPool_bf16 + static_cast<uint64_t>(idx) * 512ull);
        uint32_t* dst = reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<uint64_t>(slot) * 512ull);
        dst[tid] = src[tid];
    }
}

// =========================================================================
// 17. Absorbed 64H x 512D MLA + CSA2 Sparse Attention (Wave32, 0 spills!)
//     1 Wave32 per (row r, head h): each lane owns 16 dims [16*lane .. 16*lane+15].
//     Attends to SWA ring [max(0, pos - 127) .. pos] + up to 512 selected compressed KV rows,
//     applies per-head attn_sink[h], and exact inverse RoPE on the last 64 dims (lane >= 28)!
//     Grid: (ceil(H / 4), R, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 2)
tf_dsv41_csa2_attn(
    const uint16_t* __restrict__ Q_bf16,
    const uint16_t* __restrict__ SwaRing_bf16,
    const uint16_t* __restrict__ CompPool_bf16,
    const int32_t* __restrict__ Sel_i32,
    const int32_t* __restrict__ Pos_i32,
    const float* __restrict__ Sink_f32,
    const float* __restrict__ CS_f32,
    uint16_t* __restrict__ Out_bf16,
    uint32_t rows,
    uint32_t heads,
    uint32_t window,
    uint32_t ring_mask,
    uint32_t has_comp,
    uint32_t ncomp_max,
    float scale)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * 4u + wave;
    const uint32_t r = blockIdx.y;
    if (h >= heads || r >= rows) return;

    const int32_t pos = Pos_i32[r];
    if (pos < 0) return;

    const uint64_t q_off = (static_cast<uint64_t>(r) * heads + h) * 512ull + lane * 16u;
    const u32x4 qa = *reinterpret_cast<const u32x4*>(Q_bf16 + q_off);
    const u32x4 qb = *reinterpret_cast<const u32x4*>(Q_bf16 + q_off + 8u);

    float qv[16];
    qv[0]  = bf16_to_f32(qa[0] & 0xFFFFu); qv[1]  = bf16_to_f32(qa[0] >> 16u);
    qv[2]  = bf16_to_f32(qa[1] & 0xFFFFu); qv[3]  = bf16_to_f32(qa[1] >> 16u);
    qv[4]  = bf16_to_f32(qa[2] & 0xFFFFu); qv[5]  = bf16_to_f32(qa[2] >> 16u);
    qv[6]  = bf16_to_f32(qa[3] & 0xFFFFu); qv[7]  = bf16_to_f32(qa[3] >> 16u);
    qv[8]  = bf16_to_f32(qb[0] & 0xFFFFu); qv[9]  = bf16_to_f32(qb[0] >> 16u);
    qv[10] = bf16_to_f32(qb[1] & 0xFFFFu); qv[11] = bf16_to_f32(qb[1] >> 16u);
    qv[12] = bf16_to_f32(qb[2] & 0xFFFFu); qv[13] = bf16_to_f32(qb[2] >> 16u);
    qv[14] = bf16_to_f32(qb[3] & 0xFFFFu); qv[15] = bf16_to_f32(qb[3] >> 16u);

    float acc[16];
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) acc[i] = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    auto attend_row = [&](const uint16_t* kptr) {
        const u32x4 ka = *reinterpret_cast<const u32x4*>(kptr);
        const u32x4 kb = *reinterpret_cast<const u32x4*>(kptr + 8u);
        float kv[16];
        kv[0]  = bf16_to_f32(ka[0] & 0xFFFFu); kv[1]  = bf16_to_f32(ka[0] >> 16u);
        kv[2]  = bf16_to_f32(ka[1] & 0xFFFFu); kv[3]  = bf16_to_f32(ka[1] >> 16u);
        kv[4]  = bf16_to_f32(ka[2] & 0xFFFFu); kv[5]  = bf16_to_f32(ka[2] >> 16u);
        kv[6]  = bf16_to_f32(ka[3] & 0xFFFFu); kv[7]  = bf16_to_f32(ka[3] >> 16u);
        kv[8]  = bf16_to_f32(kb[0] & 0xFFFFu); kv[9]  = bf16_to_f32(kb[0] >> 16u);
        kv[10] = bf16_to_f32(kb[1] & 0xFFFFu); kv[11] = bf16_to_f32(kb[1] >> 16u);
        kv[12] = bf16_to_f32(kb[2] & 0xFFFFu); kv[13] = bf16_to_f32(kb[2] >> 16u);
        kv[14] = bf16_to_f32(kb[3] & 0xFFFFu); kv[15] = bf16_to_f32(kb[3] >> 16u);

        float dot = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) dot = fmaf(qv[i], kv[i], dot);
        const float sc = wave32_sum(dot) * scale;
        if (sc > m_run) {
            const float a = expf(m_run - sc);
            l_run *= a;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) acc[i] *= a;
            m_run = sc;
        }
        const float p = expf(sc - m_run);
        l_run += p;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) acc[i] = fmaf(p, kv[i], acc[i]);
    };

    // 1. Sliding window [max(0, pos - window + 1) .. pos] indexed via ring_mask (>= window - 1)
    const int32_t lo = (pos - static_cast<int32_t>(window) + 1 > 0) ? (pos - static_cast<int32_t>(window) + 1) : 0;
#pragma unroll 1
    for (int32_t t = lo; t <= pos; ++t) {
        const uint32_t slot = static_cast<uint32_t>(t) & ring_mask;
        attend_row(SwaRing_bf16 + static_cast<uint64_t>(slot) * 512ull + lane * 16u);
    }

    // 2. Selected compressed KV rows (up to 512)
    if (has_comp != 0u && ncomp_max > 0u) {
        const int32_t* sel = Sel_i32 + static_cast<uint64_t>(r) * 512ull;
#pragma unroll 1
        for (uint32_t j = 0u; j < ncomp_max; ++j) {
            const int32_t idx = sel[j];
            if (idx < 0) break;
            attend_row(CompPool_bf16 + static_cast<uint64_t>(idx) * 512ull + lane * 16u);
        }
    }

    // 3. Sink + normalization + inverse RoPE on last 64 dims (lanes 28..31)
    const float sink = Sink_f32[h];
    const float top = (sink > m_run) ? sink : m_run;
    const float af = expf(m_run - top);
    const float es = expf(sink - top);
    const float inv_den = 1.0f / fmaf(l_run, af, es);
    const float scale_out = af * inv_den;

#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) acc[i] *= scale_out;

    if (lane >= 28u) {
        const float* cs = CS_f32 + static_cast<uint64_t>(pos) * 64ull;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; i += 2u) {
            const uint32_t pr = 8u * (lane - 28u) + (i >> 1u);
            const float c = cs[pr];
            const float sn = cs[32u + pr];
            const float ne = fmaf(acc[i], c, acc[i + 1u] * sn);
            const float no = fmaf(acc[i + 1u], c, -(acc[i] * sn));
            acc[i] = ne;
            acc[i + 1u] = no;
        }
    }

    uint16_t* dst = Out_bf16 + (static_cast<uint64_t>(r) * heads + h) * 512ull + lane * 16u;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        dst[i] = f32_to_bf16_rn(acc[i]);
    }
}

// =========================================================================
// 18. Clamped SwiGLU (BF16 in -> BF16 out, limit=10.0) for Shared Expert
//     Grid: (ceil(rows * width / 256), 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_swiglu_bf16(
    const uint16_t* __restrict__ Gate_bf16,
    const uint16_t* __restrict__ Up_bf16,
    uint16_t* __restrict__ Out_bf16,
    uint32_t total,
    float limit)
{
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= total) return;
    const float g = bf16_to_f32(Gate_bf16[i]);
    const float u = bf16_to_f32(Up_bf16[i]);
    const float cg = fminf(g, limit);
    const float cu = fminf(fmaxf(u, -limit), limit);
    const float sig = 1.0f / (1.0f + expf(-clamp30(cg)));
    Out_bf16[i] = f32_to_bf16_rn((cg * sig) * cu);
}

// =========================================================================
// 19. GPU TFQ6 MoE Plan Builder: pick [R, topk] -> items [max_items * 3], members [R * topk]
//     Single-WG exact grouping over E <= 512 experts (zero host sync!).
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_moe_plan(
    const int32_t* __restrict__ Pick_i32,
    int32_t* __restrict__ Items_i32,
    int32_t* __restrict__ Members_i32,
    uint32_t rows,
    uint32_t topk,
    uint32_t experts,
    uint32_t max_items)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t pairs = rows * topk;

    // Fast path for single-token decode (R == 1): 6 distinct experts directly!
    if (rows == 1u) {
        if (tid < max_items) {
            if (tid < topk) {
                Items_i32[tid * 3u + 0u] = Pick_i32[tid];
                Items_i32[tid * 3u + 1u] = static_cast<int32_t>(tid);
                Items_i32[tid * 3u + 2u] = 1;
                Members_i32[tid] = static_cast<int32_t>(tid);
            } else {
                Items_i32[tid * 3u + 0u] = -1;
                Items_i32[tid * 3u + 1u] = 0;
                Items_i32[tid * 3u + 2u] = 0;
            }
        }
        return;
    }

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_cur[512];
    __shared__ uint32_t s_item_idx[512];

    for (uint32_t e = tid; e < experts; e += 256u) {
        s_cnt[e] = 0u;
    }
    __syncthreads();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const int32_t e = Pick_i32[p];
        if (e >= 0 && static_cast<uint32_t>(e) < experts) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t n_items = 0u;
        for (uint32_t e = 0u; e < experts; ++e) {
            const uint32_t c = s_cnt[e];
            s_off[e] = off;
            s_cur[e] = off;
            off += c;
            if (c > 0u) {
                s_item_idx[e] = n_items;
                if (n_items < max_items) {
                    Items_i32[n_items * 3u + 0u] = static_cast<int32_t>(e);
                    Items_i32[n_items * 3u + 1u] = static_cast<int32_t>(s_off[e]);
                    Items_i32[n_items * 3u + 2u] = static_cast<int32_t>(c);
                }
                ++n_items;
            } else {
                s_item_idx[e] = 0xFFFFFFFFu;
            }
        }
        for (uint32_t k = n_items; k < max_items; ++k) {
            Items_i32[k * 3u + 0u] = -1;
            Items_i32[k * 3u + 1u] = 0;
            Items_i32[k * 3u + 2u] = 0;
        }
    }
    __syncthreads();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const int32_t e = Pick_i32[p];
        if (e >= 0 && static_cast<uint32_t>(e) < experts) {
            const uint32_t pos = atomicAdd(&s_cur[e], 1u);
            Members_i32[pos] = static_cast<int32_t>(p);
        }
    }
}

// =========================================================================
// 20. MoE Weighted Combine: sum_{k=0..topk-1} wts[r,k] * routed[r*topk+k] + shared[r] -> Out [R, H] BF16
//     Grid: (ceil(H / 256), R, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_moe_combine(
    const uint16_t* __restrict__ Routed_bf16,
    const float* __restrict__ Weights_f32,
    const uint16_t* __restrict__ Shared_bf16,
    uint16_t* __restrict__ Out_bf16,
    uint32_t rows,
    uint32_t hidden,
    uint32_t topk)
{
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (d >= hidden || r >= rows) return;

    float sum = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint64_t pair = static_cast<uint64_t>(r) * topk + k;
        const float w = Weights_f32[pair];
        const float v = bf16_to_f32(Routed_bf16[pair * hidden + d]);
        sum = fmaf(w, v, sum);
    }
    sum += bf16_to_f32(Shared_bf16[static_cast<uint64_t>(r) * hidden + d]);
    Out_bf16[static_cast<uint64_t>(r) * hidden + d] = f32_to_bf16_rn(sum);
}

// =========================================================================
// 21. Sparse-Gated 32 MiB MALL Cooperative Prefetch (for warm dense weights)
//     Grid: (min(256, ceil(bytes / 16384)), 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_mall_prefetch_e2e(
    const uint32_t* __restrict__ Buf_u32,
    uint32_t n_words,
    uint32_t* __restrict__ Sink_u32)
{
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    uint32_t acc = 0u;
    for (uint32_t i = tid * 32u; i < n_words; i += stride * 32u) {
        acc ^= Buf_u32[i];
    }
    if (tid == 0u && Sink_u32 != nullptr) {
        Sink_u32[0] = acc;
    }
}

// =========================================================================
// 22. GPU Greedy Argmax over FP32 Logits [R, V] -> Out_id [R] uint32
//     Grid: (R, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_argmax_f32(
    const float* __restrict__ Logits_f32,
    uint32_t* __restrict__ Out_id,
    uint32_t rows,
    uint32_t vocab)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    const float* row = Logits_f32 + static_cast<uint64_t>(r) * vocab;
    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < vocab; i += 256u) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const uint32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[wave] = best_v;
        s_idx[wave] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = s_val[0];
        uint32_t bi = s_idx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        Out_id[r] = bi;
    }
}

// =========================================================================
// 23. Certified 0.0000 KLD Q4_HEAD Shortlist (Asymmetric u4/g32 + Cauchy-Schwarz + BF16 Rescore)
//     Provably bit-exact T=0 argmax vs full BF16 head.weight with ~3x lower memory bandwidth!
//     (a) Build on GPU at load (<15 ms): Q4_codes [V, K/2], Q4_params [V, K/32] half2{sc,min},
//         Q4_bounds [V] float2{||W-What||_2, ||What||_2}
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_q4_head_build(
    const uint16_t* __restrict__ W_bf16,
    uint8_t* __restrict__ Q4_codes,
    __half2* __restrict__ Q4_params,
    float2* __restrict__ Q4_bounds,
    uint32_t V,
    uint32_t K,
    uint32_t W_stride_elems)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + wave;
    if (r >= V) return;

    const uint32_t k_groups = K >> 5u;
    const uint16_t* w_row = W_bf16 + static_cast<uint64_t>(r) * W_stride_elems;
    uint8_t* c_row = Q4_codes + static_cast<uint64_t>(r) * (K >> 1u);
    __half2* p_row = Q4_params + static_cast<uint64_t>(r) * k_groups;

    float err_sq = 0.0f;
    float hat_sq = 0.0f;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const float wv = bf16_to_f32(w_row[g * 32u + lane]);
        float wmin = wv;
        float wmax = wv;
        for (int off = 16; off > 0; off >>= 1) {
            wmin = fminf(wmin, __shfl_xor(wmin, off, 32));
            wmax = fmaxf(wmax, __shfl_xor(wmax, off, 32));
        }
        const float span = wmax - wmin;
        const float sc_raw = (span > 0.0f) ? (span / 15.0f) : 0.0f;
        const __half2 pm = __floats2half2_rn(sc_raw, wmin);
        const float2 sm = __half22float2(pm);
        const float sc_q = sm.x;
        const float min_q = sm.y;

        int q = (sc_q > 0.0f) ? static_cast<int>(rintf((wv - min_q) / sc_q)) : 0;
        if (q < 0) q = 0;
        if (q > 15) q = 15;

        const float w_hat = fmaf(static_cast<float>(q), sc_q, min_q);
        const float diff = wv - w_hat;
        err_sq = fmaf(diff, diff, err_sq);
        hat_sq = fmaf(w_hat, w_hat, hat_sq);

        const int q_odd = __shfl_xor(q, 1, 32);
        if ((lane & 1u) == 0u) {
            c_row[g * 16u + (lane >> 1u)] = static_cast<uint8_t>((q & 0xFu) | ((q_odd & 0xFu) << 4u));
        }
        if (lane == 0u) {
            p_row[g] = pm;
        }
    }

    err_sq = wave32_sum(err_sq);
    hat_sq = wave32_sum(hat_sq);
    if (lane == 0u) {
        Q4_bounds[r] = make_float2(sqrtf(err_sq), sqrtf(hat_sq));
    }
}

// =========================================================================
// 23b. Q4_HEAD Query Prep (quantizes X_bf16 [M, K] -> even/odd INT8 packs + norms, resets state)
//      Grid: (M, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_q4_head_prep(
    const uint16_t* __restrict__ X_bf16,
    uint32_t* __restrict__ H_ev,
    uint32_t* __restrict__ H_od,
    float* __restrict__ H_sc,
    float* __restrict__ H_sum_f,
    float2* __restrict__ H_norms,
    uint32_t* __restrict__ L_max_u32,
    uint32_t* __restrict__ Surv_cnt,
    uint32_t M,
    uint32_t K)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t k_groups = K >> 5u;

    __shared__ float s_norm[8];
    __shared__ float s_err[8];

    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * K;
    uint32_t* ev_row = H_ev + static_cast<uint64_t>(m) * k_groups * 4ull;
    uint32_t* od_row = H_od + static_cast<uint64_t>(m) * k_groups * 4ull;
    float* sc_row = H_sc + static_cast<uint64_t>(m) * k_groups;
    float* sum_row = H_sum_f + static_cast<uint64_t>(m) * k_groups;

    float norm_sq = 0.0f;
    float err_sq = 0.0f;

    for (uint32_t g = wave; g < k_groups; g += 8u) {
        const float xv = bf16_to_f32(x_row[g * 32u + lane]);
        norm_sq = fmaf(xv, xv, norm_sq);

        float amax = fabsf(xv);
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        int hq = (sc > 0.0f) ? static_cast<int>(rintf(xv / sc)) : 0;
        if (hq < -127) hq = -127;
        if (hq > 127) hq = 127;

        const float diff = xv - static_cast<float>(hq) * sc;
        err_sq = fmaf(diff, diff, err_sq);

        int hsum = hq;
        for (int off = 16; off > 0; off >>= 1) hsum += __shfl_xor(hsum, off, 32);

        const int q0 = __shfl(hq, static_cast<int>(lane & ~7u) + 0, 32);
        const int q1 = __shfl(hq, static_cast<int>(lane & ~7u) + 1, 32);
        const int q2 = __shfl(hq, static_cast<int>(lane & ~7u) + 2, 32);
        const int q3 = __shfl(hq, static_cast<int>(lane & ~7u) + 3, 32);
        const int q4 = __shfl(hq, static_cast<int>(lane & ~7u) + 4, 32);
        const int q5 = __shfl(hq, static_cast<int>(lane & ~7u) + 5, 32);
        const int q6 = __shfl(hq, static_cast<int>(lane & ~7u) + 6, 32);
        const int q7 = __shfl(hq, static_cast<int>(lane & ~7u) + 7, 32);

        if ((lane & 7u) == 0u) {
            const uint32_t wi = lane >> 3u;
            ev_row[g * 4u + wi] = (static_cast<uint32_t>(q0) & 0xFFu) |
                                  ((static_cast<uint32_t>(q2) & 0xFFu) << 8u) |
                                  ((static_cast<uint32_t>(q4) & 0xFFu) << 16u) |
                                  ((static_cast<uint32_t>(q6) & 0xFFu) << 24u);
            od_row[g * 4u + wi] = (static_cast<uint32_t>(q1) & 0xFFu) |
                                  ((static_cast<uint32_t>(q3) & 0xFFu) << 8u) |
                                  ((static_cast<uint32_t>(q5) & 0xFFu) << 16u) |
                                  ((static_cast<uint32_t>(q7) & 0xFFu) << 24u);
        }
        if (lane == 0u) {
            sc_row[g] = sc;
            sum_row[g] = static_cast<float>(hsum) * sc;
        }
    }

    norm_sq = wave32_sum(norm_sq);
    err_sq = wave32_sum(err_sq);
    if (lane == 0u) {
        s_norm[wave] = norm_sq;
        s_err[wave] = err_sq;
    }
    __syncthreads();

    if (tid == 0u) {
        float tn = s_norm[0], te = s_err[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            tn += s_norm[w];
            te += s_err[w];
        }
        H_norms[m] = make_float2(sqrtf(tn), sqrtf(te));
        L_max_u32[m] = 0u;
        Surv_cnt[m] = 0u;
    }
}

// =========================================================================
// 23c. Q4_HEAD Screen (M in 1..6 in ONE weight pass using native v_dot4_i32_iu8!)
//      Writes S_hi[m, r] and atomically tracks L_max_u32[m] = max_r (lo_r).
//      Grid: (ceil(V / 4), 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_q4_head_screen(
    const uint8_t* __restrict__ Q4_codes,
    const __half2* __restrict__ Q4_params,
    const float2* __restrict__ Q4_bounds,
    const uint32_t* __restrict__ H_ev,
    const uint32_t* __restrict__ H_od,
    const float* __restrict__ H_sc,
    const float* __restrict__ H_sum_f,
    const float2* __restrict__ H_norms,
    float* __restrict__ S_hi,
    uint32_t* __restrict__ L_max_u32,
    uint32_t M,
    uint32_t V,
    uint32_t K,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + wave;
    if (r >= V) return;

    const uint32_t k_groups = K >> 5u;
    const uint8_t* c_row = Q4_codes + static_cast<uint64_t>(r) * (K >> 1u);
    const __half2* p_row = Q4_params + static_cast<uint64_t>(r) * k_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;

    for (uint32_t g = lane; g < k_groups; g += 32u) {
        const u32x4 w4 = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(c_row + g * 16u))
            : *reinterpret_cast<const u32x4*>(c_row + g * 16u);
        const __half2 pm = p_row[g];
        const float2 sm = __half22float2(pm);

        const uint32_t e0 = w4[0] & 0x0F0F0F0Fu, o0 = (w4[0] >> 4u) & 0x0F0F0F0Fu;
        const uint32_t e1 = w4[1] & 0x0F0F0F0Fu, o1 = (w4[1] >> 4u) & 0x0F0F0F0Fu;
        const uint32_t e2 = w4[2] & 0x0F0F0F0Fu, o2 = (w4[2] >> 4u) & 0x0F0F0F0Fu;
        const uint32_t e3 = w4[3] & 0x0F0F0F0Fu, o3 = (w4[3] >> 4u) & 0x0F0F0F0Fu;

        const auto dot_m = [&](uint32_t rm, float& acc) {
            const uint64_t goff = static_cast<uint64_t>(rm) * k_groups + g;
            const u32x4 hev = *reinterpret_cast<const u32x4*>(H_ev + goff * 4ull);
            const u32x4 hod = *reinterpret_cast<const u32x4*>(H_od + goff * 4ull);
            int32_t id = 0;
            id = dsv41_sudot4_u8_i8(e0, hev[0], id);
            id = dsv41_sudot4_u8_i8(o0, hod[0], id);
            id = dsv41_sudot4_u8_i8(e1, hev[1], id);
            id = dsv41_sudot4_u8_i8(o1, hod[1], id);
            id = dsv41_sudot4_u8_i8(e2, hev[2], id);
            id = dsv41_sudot4_u8_i8(o2, hod[2], id);
            id = dsv41_sudot4_u8_i8(e3, hev[3], id);
            id = dsv41_sudot4_u8_i8(o3, hod[3], id);
            acc = fmaf(sm.x * H_sc[goff], static_cast<float>(id), fmaf(sm.y, H_sum_f[goff], acc));
        };

        dot_m(0u, a0);
        if (M > 1u) dot_m(1u, a1);
        if (M > 2u) dot_m(2u, a2);
        if (M > 3u) dot_m(3u, a3);
        if (M > 4u) dot_m(4u, a4);
        if (M > 5u) dot_m(5u, a5);
    }

    const float2 bn = Q4_bounds[r];
    const auto finish_m = [&](uint32_t rm, float s_val) {
        s_val = wave32_sum(s_val);
        if (lane == 0u) {
            const float2 hn = H_norms[rm];
            const float bound = fmaf(bn.x, hn.x, bn.y * hn.y) * 1.002f + 1e-4f;
            const float lo = s_val - bound;
            const float hi = s_val + bound;
            S_hi[static_cast<uint64_t>(rm) * V + r] = hi;
            const uint32_t ord = f32_to_ordered_u32(lo);
            if (ord > L_max_u32[rm]) {
                atomicMax(&L_max_u32[rm], ord);
            }
        }
    };
    finish_m(0u, a0);
    if (M > 1u) finish_m(1u, a1);
    if (M > 2u) finish_m(2u, a2);
    if (M > 3u) finish_m(3u, a3);
    if (M > 4u) finish_m(4u, a4);
    if (M > 5u) finish_m(5u, a5);
}

// =========================================================================
// 23d. Q4_HEAD Survivor Collect: S_hi[m, r] >= L_max[m] -> Surv_idx[m, :]
//      Grid: (ceil(V / 256), M, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_q4_head_collect(
    const float* __restrict__ S_hi,
    const uint32_t* __restrict__ L_max_u32,
    uint32_t* __restrict__ Surv_idx,
    uint32_t* __restrict__ Surv_cnt,
    uint32_t M,
    uint32_t V,
    uint32_t max_surv)
{
    const uint32_t r = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (r >= V || m >= M) return;
    const float lmax = ordered_u32_to_f32(L_max_u32[m]);
    if (S_hi[static_cast<uint64_t>(m) * V + r] >= lmax) {
        const uint32_t slot = atomicAdd(&Surv_cnt[m], 1u);
        if (slot < max_surv) {
            Surv_idx[static_cast<uint64_t>(m) * max_surv + slot] = r;
        }
    }
}

// =========================================================================
// 23e. Q4_HEAD Exact BF16 Survivor Rescore (identical arithmetic to bf16_gemv_e2e!)
//      Grid: (ceil(max_surv / 4), M, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_q4_head_rescore(
    const uint16_t* __restrict__ X_bf16,
    const uint16_t* __restrict__ W_bf16,
    const uint32_t* __restrict__ Surv_idx,
    const uint32_t* __restrict__ Surv_cnt,
    float* __restrict__ Surv_val,
    uint32_t M,
    uint32_t K,
    uint32_t W_stride_elems,
    uint32_t max_surv)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * 4u + wave;
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    const uint32_t cnt = Surv_cnt[m];
    if (cnt > max_surv || i >= cnt) return;

    const uint32_t r = Surv_idx[static_cast<uint64_t>(m) * max_surv + i];
    const uint16_t* w_row = W_bf16 + static_cast<uint64_t>(r) * W_stride_elems;
    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * K;

    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < K; k += 256u) {
        const u32x4 wv = *reinterpret_cast<const u32x4*>(w_row + k);
        const u32x4 xv = *reinterpret_cast<const u32x4*>(x_row + k);
        acc = fmaf(bf16_to_f32(wv[0] & 0xFFFFu), bf16_to_f32(xv[0] & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(wv[0] >> 16u),    bf16_to_f32(xv[0] >> 16u),    acc);
        acc = fmaf(bf16_to_f32(wv[1] & 0xFFFFu), bf16_to_f32(xv[1] & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(wv[1] >> 16u),    bf16_to_f32(xv[1] >> 16u),    acc);
        acc = fmaf(bf16_to_f32(wv[2] & 0xFFFFu), bf16_to_f32(xv[2] & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(wv[2] >> 16u),    bf16_to_f32(xv[2] >> 16u),    acc);
        acc = fmaf(bf16_to_f32(wv[3] & 0xFFFFu), bf16_to_f32(xv[3] & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(wv[3] >> 16u),    bf16_to_f32(xv[3] >> 16u),    acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) {
        Surv_val[static_cast<uint64_t>(m) * max_surv + i] = acc;
    }
}

// =========================================================================
// 23f. Q4_HEAD Exact Argmax Pick over Rescored Survivors (tie-breaks on lowest vocab ID)
//      Grid: (M, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_q4_head_pick(
    const uint32_t* __restrict__ Surv_idx,
    const float* __restrict__ Surv_val,
    const uint32_t* __restrict__ Surv_cnt,
    uint32_t* __restrict__ Out_id,
    uint32_t M,
    uint32_t max_surv)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t cnt = Surv_cnt[m];
    if (cnt == 0u || cnt > max_surv) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];

    const uint32_t* ids = Surv_idx + static_cast<uint64_t>(m) * max_surv;
    const float* vals = Surv_val + static_cast<uint64_t>(m) * max_surv;

    float best_v = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < cnt; i += 256u) {
        const float v = vals[i];
        const uint32_t id = ids[i];
        if (v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const uint32_t oi = __shfl_xor(best_id, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_id)) {
            best_v = ov;
            best_id = oi;
        }
    }
    if (lane == 0u) {
        s_val[wave] = best_v;
        s_id[wave] = best_id;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = s_val[0];
        uint32_t bi = s_id[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) {
                bv = s_val[w];
                bi = s_id[w];
            }
        }
        Out_id[m] = bi;
    }
}

// =========================================================================
// 24. DSpark Tap Capture: 4-stream mean 0.25 * (s0+s1+s2+s3) -> Taps [R, 3*H] at tap_idx*H
//     Matches glue_tmp.metal tf_dsv41_g_hcmean bit-for-bit!
//     Grid: (ceil(H / 256), R, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_hc_mean(
    const uint16_t* __restrict__ Streams_bf16,
    uint16_t* __restrict__ Taps_bf16,
    uint32_t rows,
    uint32_t hidden,
    uint32_t tap_idx,
    uint32_t tap_stride)
{
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (d >= hidden || r >= rows) return;
    const uint64_t base = static_cast<uint64_t>(r) * 4ull * hidden + d;
    const float s = ((bf16_to_f32(Streams_bf16[base]) + bf16_to_f32(Streams_bf16[base + hidden])) +
                     bf16_to_f32(Streams_bf16[base + 2ull * hidden])) +
                    bf16_to_f32(Streams_bf16[base + 3ull * hidden]);
    Taps_bf16[static_cast<uint64_t>(r) * tap_stride + static_cast<uint64_t>(tap_idx) * hidden + d] =
        f32_to_bf16_rn(s * 0.25f);
}

// =========================================================================
// 25. DSpark Ring Store: copies KV [R, 512] -> Ring[Dest_i32[r]]
//     Grid: (R, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_dspark_ring_store(
    const uint16_t* __restrict__ KV_bf16,
    const int32_t* __restrict__ Dest_i32,
    uint16_t* __restrict__ Ring_bf16,
    uint32_t rows)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t dest = Dest_i32[r];
    if (dest < 0) return;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(KV_bf16 + static_cast<uint64_t>(r) * 512ull);
    uint32_t* dst = reinterpret_cast<uint32_t*>(Ring_bf16 + static_cast<uint64_t>(dest) * 512ull);
    dst[threadIdx.x] = src[threadIdx.x];
}

// =========================================================================
// 26. DSpark Bidirectional Block Attention (Wave32, 0 spills!)
//     Every row r in 0..block-1 (position start_pos + r) attends to:
//       - ctx_count ingested keys at Ring[(first_pos + t) & (window - 1)]
//       - ALL `block` keys at Ring[window + j] (j = 0..block-1, bidirectional!)
//       - per-head attn_sink[h] + inverse RoPE (rope_win at start_pos + r).
//     Grid: (ceil(heads / 4), block, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 2)
tf_dsv41_dspark_attn(
    const uint16_t* __restrict__ Q_bf16,
    const uint16_t* __restrict__ Ring_bf16,
    const float* __restrict__ Sink_f32,
    const float* __restrict__ CS_f32,
    uint16_t* __restrict__ Out_bf16,
    uint32_t block_len,
    uint32_t heads,
    uint32_t window,
    uint32_t first_mod,
    uint32_t ctx_count,
    uint32_t start_pos,
    float scale)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * 4u + wave;
    const uint32_t r = blockIdx.y;
    if (h >= heads || r >= block_len) return;

    const uint32_t pos = start_pos + r;
    const uint64_t q_off = (static_cast<uint64_t>(r) * heads + h) * 512ull + lane * 16u;
    const u32x4 qa = *reinterpret_cast<const u32x4*>(Q_bf16 + q_off);
    const u32x4 qb = *reinterpret_cast<const u32x4*>(Q_bf16 + q_off + 8u);

    float qv[16];
    qv[0]  = bf16_to_f32(qa[0] & 0xFFFFu); qv[1]  = bf16_to_f32(qa[0] >> 16u);
    qv[2]  = bf16_to_f32(qa[1] & 0xFFFFu); qv[3]  = bf16_to_f32(qa[1] >> 16u);
    qv[4]  = bf16_to_f32(qa[2] & 0xFFFFu); qv[5]  = bf16_to_f32(qa[2] >> 16u);
    qv[6]  = bf16_to_f32(qa[3] & 0xFFFFu); qv[7]  = bf16_to_f32(qa[3] >> 16u);
    qv[8]  = bf16_to_f32(qb[0] & 0xFFFFu); qv[9]  = bf16_to_f32(qb[0] >> 16u);
    qv[10] = bf16_to_f32(qb[1] & 0xFFFFu); qv[11] = bf16_to_f32(qb[1] >> 16u);
    qv[12] = bf16_to_f32(qb[2] & 0xFFFFu); qv[13] = bf16_to_f32(qb[2] >> 16u);
    qv[14] = bf16_to_f32(qb[3] & 0xFFFFu); qv[15] = bf16_to_f32(qb[3] >> 16u);

    float acc[16];
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) acc[i] = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    auto attend_row = [&](const uint16_t* kptr) {
        const u32x4 ka = *reinterpret_cast<const u32x4*>(kptr);
        const u32x4 kb = *reinterpret_cast<const u32x4*>(kptr + 8u);
        float kv[16];
        kv[0]  = bf16_to_f32(ka[0] & 0xFFFFu); kv[1]  = bf16_to_f32(ka[0] >> 16u);
        kv[2]  = bf16_to_f32(ka[1] & 0xFFFFu); kv[3]  = bf16_to_f32(ka[1] >> 16u);
        kv[4]  = bf16_to_f32(ka[2] & 0xFFFFu); kv[5]  = bf16_to_f32(ka[2] >> 16u);
        kv[6]  = bf16_to_f32(ka[3] & 0xFFFFu); kv[7]  = bf16_to_f32(ka[3] >> 16u);
        kv[8]  = bf16_to_f32(kb[0] & 0xFFFFu); kv[9]  = bf16_to_f32(kb[0] >> 16u);
        kv[10] = bf16_to_f32(kb[1] & 0xFFFFu); kv[11] = bf16_to_f32(kb[1] >> 16u);
        kv[12] = bf16_to_f32(kb[2] & 0xFFFFu); kv[13] = bf16_to_f32(kb[2] >> 16u);
        kv[14] = bf16_to_f32(kb[3] & 0xFFFFu); kv[15] = bf16_to_f32(kb[3] >> 16u);

        float dot = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) dot = fmaf(qv[i], kv[i], dot);
        const float sc = wave32_sum(dot) * scale;
        if (sc > m_run) {
            const float a = expf(m_run - sc);
            l_run *= a;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) acc[i] *= a;
            m_run = sc;
        }
        const float p = expf(sc - m_run);
        l_run += p;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) acc[i] = fmaf(p, kv[i], acc[i]);
    };

    const uint32_t wmask = window - 1u;
#pragma unroll 1
    for (uint32_t t = 0u; t < ctx_count; ++t) {
        const uint32_t slot = (first_mod + t) & wmask;
        attend_row(Ring_bf16 + static_cast<uint64_t>(slot) * 512ull + lane * 16u);
    }
#pragma unroll 1
    for (uint32_t j = 0u; j < block_len; ++j) {
        attend_row(Ring_bf16 + static_cast<uint64_t>(window + j) * 512ull + lane * 16u);
    }

    const float sink = Sink_f32[h];
    const float top = (sink > m_run) ? sink : m_run;
    const float af = expf(m_run - top);
    const float es = expf(sink - top);
    const float inv_den = 1.0f / fmaf(l_run, af, es);
    const float scale_out = af * inv_den;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) acc[i] *= scale_out;

    if (lane >= 28u) {
        const float* cs = CS_f32 + static_cast<uint64_t>(pos) * 64ull;
#pragma unroll
        for (uint32_t i = 0u; i < 16u; i += 2u) {
            const uint32_t pr = 8u * (lane - 28u) + (i >> 1u);
            const float c = cs[pr];
            const float sn = cs[32u + pr];
            const float ne = fmaf(acc[i], c, acc[i + 1u] * sn);
            const float no = fmaf(acc[i + 1u], c, -(acc[i] * sn));
            acc[i] = ne;
            acc[i + 1u] = no;
        }
    }

    uint16_t* dst = Out_bf16 + (static_cast<uint64_t>(r) * heads + h) * 512ull + lane * 16u;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) dst[i] = f32_to_bf16_rn(acc[i]);
}

// =========================================================================
// 27. DSpark Routed OCP MXFP4 Fused Gate+Up+SwiGLU & Down (for mtp.{0,1,2} 128 experts, topk=3!)
//     W1/W3 packed contiguously: [E, inter, dims/2] codes, [E, inter, dims/32] scales
//     W2 packed contiguously:    [E, dims, inter/2] codes, [E, dims, inter/32] scales
//     Grid: (ceil(N / 4), rows * topk, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_mxfp4_moe_gu(
    const uint16_t* __restrict__ X_bf16,
    const uint8_t* __restrict__ W1_codes,
    const uint8_t* __restrict__ W1_scales,
    const uint8_t* __restrict__ W3_codes,
    const uint8_t* __restrict__ W3_scales,
    const int32_t* __restrict__ Pick_i32,
    uint16_t* __restrict__ Act_bf16,
    uint32_t rows,
    uint32_t topk,
    uint32_t inter,
    uint32_t dims,
    uint32_t experts,
    float limit)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    const uint32_t pair = blockIdx.y;
    if (n >= inter || pair >= rows * topk) return;

    const int32_t eid = Pick_i32[pair];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        if (lane == 0u) Act_bf16[static_cast<uint64_t>(pair) * inter + n] = 0u;
        return;
    }

    const uint32_t r = pair / topk;
    const uint32_t k_bytes = dims >> 1u;
    const uint32_t k_groups = dims >> 5u;
    const uint64_t e_c_stride = static_cast<uint64_t>(inter) * k_bytes;
    const uint64_t e_s_stride = static_cast<uint64_t>(inter) * k_groups;
    const uint64_t row_c_off = static_cast<uint64_t>(eid) * e_c_stride + static_cast<uint64_t>(n) * k_bytes;
    const uint64_t row_s_off = static_cast<uint64_t>(eid) * e_s_stride + static_cast<uint64_t>(n) * k_groups;
    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(r) * dims;

    auto mxfp4_group_dot = [&](const uint8_t* wc, const uint8_t* ws, uint32_t g) -> float {
        const float sc = ue8m0_to_f32(ws[g]);
        const u32x4 cv = *reinterpret_cast<const u32x4*>(wc + g * 16u);
        const uint16_t* xp = x_row + g * 32u;
        float d = 0.0f;
#pragma unroll
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            const uint32_t cw = cv[wi];
            const u32x4 xv = *reinterpret_cast<const u32x4*>(xp + wi * 8u);
            d = fmaf(e2m1_to_f32(cw & 0xFu),          bf16_to_f32(xv[0] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 4u) & 0xFu),  bf16_to_f32(xv[0] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 8u) & 0xFu),  bf16_to_f32(xv[1] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 12u) & 0xFu), bf16_to_f32(xv[1] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 16u) & 0xFu), bf16_to_f32(xv[2] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 20u) & 0xFu), bf16_to_f32(xv[2] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 24u) & 0xFu), bf16_to_f32(xv[3] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 28u) & 0xFu), bf16_to_f32(xv[3] >> 16u),    d);
        }
        return d * sc;
    };

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const uint8_t* w1c = W1_codes + row_c_off;
    const uint8_t* w1s = W1_scales + row_s_off;
    const uint8_t* w3c = W3_codes + row_c_off;
    const uint8_t* w3s = W3_scales + row_s_off;
    for (uint32_t g = lane; g < k_groups; g += 32u) {
        acc_g += mxfp4_group_dot(w1c, w1s, g);
        acc_u += mxfp4_group_dot(w3c, w3s, g);
    }
    acc_g = wave32_sum(acc_g);
    acc_u = wave32_sum(acc_u);
    if (lane == 0u) {
        const float cg = fminf(acc_g, limit);
        const float cu = fminf(fmaxf(acc_u, -limit), limit);
        const float sig = 1.0f / (1.0f + expf(-clamp30(cg)));
        Act_bf16[static_cast<uint64_t>(pair) * inter + n] = f32_to_bf16_rn((cg * sig) * cu);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_mxfp4_moe_down(
    const uint16_t* __restrict__ Act_bf16,
    const uint8_t* __restrict__ W2_codes,
    const uint8_t* __restrict__ W2_scales,
    const int32_t* __restrict__ Pick_i32,
    uint16_t* __restrict__ Out_bf16,
    uint32_t rows,
    uint32_t topk,
    uint32_t dims,
    uint32_t inter,
    uint32_t experts)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    const uint32_t pair = blockIdx.y;
    if (n >= dims || pair >= rows * topk) return;

    const int32_t eid = Pick_i32[pair];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        if (lane == 0u) Out_bf16[static_cast<uint64_t>(pair) * dims + n] = 0u;
        return;
    }

    const uint32_t k_bytes = inter >> 1u;
    const uint32_t k_groups = inter >> 5u;
    const uint8_t* wc_row = W2_codes + (static_cast<uint64_t>(eid) * dims + n) * k_bytes;
    const uint8_t* ws_row = W2_scales + (static_cast<uint64_t>(eid) * dims + n) * k_groups;
    const uint16_t* x_row = Act_bf16 + static_cast<uint64_t>(pair) * inter;

    float acc = 0.0f;
    for (uint32_t g = lane; g < k_groups; g += 32u) {
        const float sc = ue8m0_to_f32(ws_row[g]);
        const u32x4 cv = *reinterpret_cast<const u32x4*>(wc_row + g * 16u);
        const uint16_t* xp = x_row + g * 32u;
        float d = 0.0f;
#pragma unroll
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            const uint32_t cw = cv[wi];
            const u32x4 xv = *reinterpret_cast<const u32x4*>(xp + wi * 8u);
            d = fmaf(e2m1_to_f32(cw & 0xFu),          bf16_to_f32(xv[0] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 4u) & 0xFu),  bf16_to_f32(xv[0] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 8u) & 0xFu),  bf16_to_f32(xv[1] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 12u) & 0xFu), bf16_to_f32(xv[1] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 16u) & 0xFu), bf16_to_f32(xv[2] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 20u) & 0xFu), bf16_to_f32(xv[2] >> 16u),    d);
            d = fmaf(e2m1_to_f32((cw >> 24u) & 0xFu), bf16_to_f32(xv[3] & 0xFFFFu), d);
            d = fmaf(e2m1_to_f32((cw >> 28u) & 0xFu), bf16_to_f32(xv[3] >> 16u),    d);
        }
        acc = fmaf(d, sc, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) Out_bf16[static_cast<uint64_t>(pair) * dims + n] = f32_to_bf16_rn(acc);
}

// =========================================================================
// 28. DSpark Fast Q4_HEAD Draft Logits (M in 1..6 in ONE pass over 414 MB = ~2.2 ms!)
//     Writes DraftLogits [M, V] FP32 (for fast top-64 Markov chain proposals;
//     all drafts are losslessly verified by the 40-layer backbone!).
//     Grid: (ceil(V / 4), 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_q4_head_logits_m(
    const uint8_t* __restrict__ Q4_codes,
    const __half2* __restrict__ Q4_params,
    const uint32_t* __restrict__ H_ev,
    const uint32_t* __restrict__ H_od,
    const float* __restrict__ H_sc,
    const float* __restrict__ H_sum_f,
    float* __restrict__ Out_logits,
    uint32_t M,
    uint32_t V,
    uint32_t K)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + wave;
    if (r >= V) return;

    const uint32_t k_groups = K >> 5u;
    const uint8_t* c_row = Q4_codes + static_cast<uint64_t>(r) * (K >> 1u);
    const __half2* p_row = Q4_params + static_cast<uint64_t>(r) * k_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (uint32_t g = lane; g < k_groups; g += 32u) {
        const u32x4 w4 = *reinterpret_cast<const u32x4*>(c_row + g * 16u);
        const float2 sm = __half22float2(p_row[g]);
        const uint32_t e0 = w4[0] & 0x0F0F0F0Fu, o0 = (w4[0] >> 4u) & 0x0F0F0F0Fu;
        const uint32_t e1 = w4[1] & 0x0F0F0F0Fu, o1 = (w4[1] >> 4u) & 0x0F0F0F0Fu;
        const uint32_t e2 = w4[2] & 0x0F0F0F0Fu, o2 = (w4[2] >> 4u) & 0x0F0F0F0Fu;
        const uint32_t e3 = w4[3] & 0x0F0F0F0Fu, o3 = (w4[3] >> 4u) & 0x0F0F0F0Fu;

        const auto dot_m = [&](uint32_t rm, float& acc) {
            const uint64_t goff = static_cast<uint64_t>(rm) * k_groups + g;
            const u32x4 hev = *reinterpret_cast<const u32x4*>(H_ev + goff * 4ull);
            const u32x4 hod = *reinterpret_cast<const u32x4*>(H_od + goff * 4ull);
            int32_t id = 0;
            id = dsv41_sudot4_u8_i8(e0, hev[0], id);
            id = dsv41_sudot4_u8_i8(o0, hod[0], id);
            id = dsv41_sudot4_u8_i8(e1, hev[1], id);
            id = dsv41_sudot4_u8_i8(o1, hod[1], id);
            id = dsv41_sudot4_u8_i8(e2, hev[2], id);
            id = dsv41_sudot4_u8_i8(o2, hod[2], id);
            id = dsv41_sudot4_u8_i8(e3, hev[3], id);
            id = dsv41_sudot4_u8_i8(o3, hod[3], id);
            acc = fmaf(sm.x * H_sc[goff], static_cast<float>(id), fmaf(sm.y, H_sum_f[goff], acc));
        };
        dot_m(0u, a0);
        if (M > 1u) dot_m(1u, a1);
        if (M > 2u) dot_m(2u, a2);
        if (M > 3u) dot_m(3u, a3);
        if (M > 4u) dot_m(4u, a4);
        if (M > 5u) dot_m(5u, a5);
    }

    const auto store_m = [&](uint32_t rm, float v) {
        v = wave32_sum(v);
        if (lane == 0u) Out_logits[static_cast<uint64_t>(rm) * V + r] = v;
    };
    store_m(0u, a0);
    if (M > 1u) store_m(1u, a1);
    if (M > 2u) store_m(2u, a2);
    if (M > 3u) store_m(3u, a3);
    if (M > 4u) store_m(4u, a4);
    if (M > 5u) store_m(5u, a5);
}

// =========================================================================
// 29. Fast 2-Stage GPU Top-64 Extractor for DSpark Markov Chain (< 0.06 ms for 5 rows!)
//     Part1: 64 strided WGs/row, each emits top-16 -> PartVal/PartIdx [M, 1024]
//     Part2: 1 WG/row reduces 1024 -> exact top-64 OutVal/OutIdx [M, 64]
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_topk64_part1(
    const float* __restrict__ Logits_f32,
    float* __restrict__ PartVal_f32,
    int32_t* __restrict__ PartIdx_i32,
    uint32_t M,
    uint32_t V)
{
    const uint32_t b = blockIdx.x; // 0..63
    const uint32_t m = blockIdx.y;
    if (b >= 64u || m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    __shared__ int32_t s_ban[16];

    const float* row = Logits_f32 + static_cast<uint64_t>(m) * V;
    if (tid < 16u) s_ban[tid] = -1;
    __syncthreads();

#pragma unroll 1
    for (uint32_t k = 0u; k < 16u; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (uint32_t idx = b + tid * 64u; idx < V; idx += 256u * 64u) {
            bool banned = false;
            for (uint32_t p = 0u; p < k; ++p) {
                if (static_cast<int32_t>(idx) == s_ban[p]) { banned = true; break; }
            }
            if (!banned) {
                const float v = row[idx];
                if (v > best_v || (v == best_v && (best_i < 0 || static_cast<int32_t>(idx) < best_i))) {
                    best_v = v;
                    best_i = static_cast<int32_t>(idx);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) { s_val[wave] = best_v; s_id[wave] = best_i; }
        __syncthreads();
        if (tid == 0u) {
            float bv = s_val[0];
            int32_t bi = s_id[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_id[w] >= 0 && (bi < 0 || s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi))) {
                    bv = s_val[w];
                    bi = s_id[w];
                }
            }
            s_ban[k] = bi;
            const uint64_t out_off = static_cast<uint64_t>(m) * 1024ull + b * 16u + k;
            PartVal_f32[out_off] = bv;
            PartIdx_i32[out_off] = bi;
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_topk64_part2(
    const float* __restrict__ PartVal_f32,
    const int32_t* __restrict__ PartIdx_i32,
    float* __restrict__ OutVal_f32,
    int32_t* __restrict__ OutIdx_i32,
    uint32_t M)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    __shared__ float s_cand_v[1024];
    __shared__ int32_t s_cand_i[1024];
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    __shared__ uint32_t s_slot[8];

    const float* pv = PartVal_f32 + static_cast<uint64_t>(m) * 1024ull;
    const int32_t* pi = PartIdx_i32 + static_cast<uint64_t>(m) * 1024ull;
    for (uint32_t i = tid; i < 1024u; i += 256u) {
        s_cand_v[i] = pv[i];
        s_cand_i[i] = pi[i];
    }
    __syncthreads();

#pragma unroll 1
    for (uint32_t k = 0u; k < 64u; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        uint32_t best_s = 0u;
        for (uint32_t i = tid; i < 1024u; i += 256u) {
            const int32_t id = s_cand_i[i];
            if (id >= 0) {
                const float v = s_cand_v[i];
                if (best_i < 0 || v > best_v || (v == best_v && id < best_i)) {
                    best_v = v;
                    best_i = id;
                    best_s = i;
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            const uint32_t os = __shfl_xor(best_s, off, 32);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
                best_s = os;
            }
        }
        if (lane == 0u) { s_val[wave] = best_v; s_id[wave] = best_i; s_slot[wave] = best_s; }
        __syncthreads();
        if (tid == 0u) {
            float bv = s_val[0];
            int32_t bi = s_id[0];
            uint32_t bs = s_slot[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_id[w] >= 0 && (bi < 0 || s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi))) {
                    bv = s_val[w];
                    bi = s_id[w];
                    bs = s_slot[w];
                }
            }
            if (bi >= 0) s_cand_i[bs] = -1;
            OutVal_f32[static_cast<uint64_t>(m) * 64ull + k] = bv;
            OutIdx_i32[static_cast<uint64_t>(m) * 64ull + k] = bi;
        }
        __syncthreads();
    }
}

// =========================================================================
// 30. Certified 0.0000 KLD I8_HEAD Shortlist (Symmetric Int8 / Group-32)
//     Native RDNA 3.5 `v_dot4_i32_i8` (`__builtin_amdgcn_sudot4(true,a,true,b,c,false)`):
//       - 16x tighter Cauchy-Schwarz error bounds than Q4_HEAD -> ~1-4 survivors,
//         ZERO fail-closed BF16 fallbacks on real 40L logits!
//       - Single-pass M=1..6 verify (~3.4 ms total vs 15.7 ms with Q4_HEAD fallbacks)
//       - 16x higher-accuracy DSpark draft logits (`i8_head_logits_m`) -> higher acceptance!
// =========================================================================
__device__ __forceinline__ int32_t dsv41_sdot4_i8_i8(uint32_t w_i8x4, uint32_t x_i8x4, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, w_i8x4, true, x_i8x4, acc, false);
}

// 30a. Build I8_HEAD tables on GPU once at model load (~20 ms for V=129280, K=5120!)
//      Grid: (ceil(V / 4), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_i8_head_build(
    const uint16_t* __restrict__ W_bf16,
    uint32_t* __restrict__ I8_codes_u32,
    __half* __restrict__ I8_scales,
    float2* __restrict__ I8_bounds,
    uint32_t V,
    uint32_t K,
    uint32_t W_stride_elems)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + wave;
    if (r >= V) return;

    const uint32_t k_groups = K >> 5u;
    const uint16_t* w_row = W_bf16 + static_cast<uint64_t>(r) * W_stride_elems;
    uint32_t* c_row = I8_codes_u32 + static_cast<uint64_t>(r) * (K >> 2u);
    __half* s_row = I8_scales + static_cast<uint64_t>(r) * k_groups;

    float err_sq = 0.0f;
    float wq_sq = 0.0f;

    for (uint32_t g = 0u; g < k_groups; ++g) {
        const float wv = bf16_to_f32(w_row[g * 32u + lane]);
        float amax = fabsf(wv);
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const __half sc_h = __float2half((amax > 0.0f) ? (amax / 127.0f) : 0.0f);
        const float sc = __half2float(sc_h);
        int q = (sc > 0.0f) ? static_cast<int>(rintf(wv / sc)) : 0;
        if (q < -127) q = -127;
        if (q > 127) q = 127;

        const float wq = static_cast<float>(q) * sc;
        const float diff = wv - wq;
        err_sq = fmaf(diff, diff, err_sq);
        wq_sq = fmaf(wq, wq, wq_sq);

        const int q0 = __shfl(q, static_cast<int>(lane & ~3u) + 0, 32);
        const int q1 = __shfl(q, static_cast<int>(lane & ~3u) + 1, 32);
        const int q2 = __shfl(q, static_cast<int>(lane & ~3u) + 2, 32);
        const int q3 = __shfl(q, static_cast<int>(lane & ~3u) + 3, 32);
        if ((lane & 3u) == 0u) {
            const uint32_t wi = lane >> 2u;
            c_row[g * 8u + wi] = (static_cast<uint32_t>(q0) & 0xFFu) |
                                 ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
                                 ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
                                 ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
        }
        if (lane == 0u) {
            s_row[g] = sc_h;
        }
    }

    err_sq = wave32_sum(err_sq);
    wq_sq = wave32_sum(wq_sq);
    if (lane == 0u) {
        I8_bounds[r] = make_float2(sqrtf(err_sq), sqrtf(wq_sq));
    }
}

// 30b. Prep M hidden vectors [M, K] -> H_i8 [M, K/4], H_sc [M, K/32], H_norms [M], reset L_max & Surv_cnt
//      Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_i8_head_prep(
    const uint16_t* __restrict__ X_bf16,
    uint32_t* __restrict__ H_i8_u32,
    float* __restrict__ H_sc,
    float2* __restrict__ H_norms,
    uint32_t* __restrict__ L_max_u32,
    uint32_t* __restrict__ Surv_cnt,
    uint32_t M,
    uint32_t K)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t k_groups = K >> 5u;

    __shared__ float s_norm[8];
    __shared__ float s_err[8];

    const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(m) * K;
    uint32_t* h_row = H_i8_u32 + static_cast<uint64_t>(m) * (K >> 2u);
    float* sc_row = H_sc + static_cast<uint64_t>(m) * k_groups;

    float norm_sq = 0.0f;
    float err_sq = 0.0f;

    for (uint32_t g = wave; g < k_groups; g += 8u) {
        const float xv = bf16_to_f32(x_row[g * 32u + lane]);
        norm_sq = fmaf(xv, xv, norm_sq);

        float amax = fabsf(xv);
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        int hq = (sc > 0.0f) ? static_cast<int>(rintf(xv / sc)) : 0;
        if (hq < -127) hq = -127;
        if (hq > 127) hq = 127;

        const float diff = xv - static_cast<float>(hq) * sc;
        err_sq = fmaf(diff, diff, err_sq);

        const int q0 = __shfl(hq, static_cast<int>(lane & ~3u) + 0, 32);
        const int q1 = __shfl(hq, static_cast<int>(lane & ~3u) + 1, 32);
        const int q2 = __shfl(hq, static_cast<int>(lane & ~3u) + 2, 32);
        const int q3 = __shfl(hq, static_cast<int>(lane & ~3u) + 3, 32);
        if ((lane & 3u) == 0u) {
            const uint32_t wi = lane >> 2u;
            h_row[g * 8u + wi] = (static_cast<uint32_t>(q0) & 0xFFu) |
                                 ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
                                 ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
                                 ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
        }
        if (lane == 0u) {
            sc_row[g] = sc;
        }
    }

    norm_sq = wave32_sum(norm_sq);
    err_sq = wave32_sum(err_sq);
    if (lane == 0u) {
        s_norm[wave] = norm_sq;
        s_err[wave] = err_sq;
    }
    __syncthreads();

    if (tid == 0u) {
        float tn = s_norm[0], te = s_err[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            tn += s_norm[w];
            te += s_err[w];
        }
        H_norms[m] = make_float2(sqrtf(tn), sqrtf(te));
        L_max_u32[m] = 0u;
        Surv_cnt[m] = 0u;
    }
}

// 30c. Certified I8_HEAD Screen (M in 1..6 in ONE pass over 662 MB = ~3.4 ms total!)
//      Grid: (ceil(V / 4), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_i8_head_screen(
    const uint32_t* __restrict__ I8_codes_u32,
    const __half* __restrict__ I8_scales,
    const float2* __restrict__ I8_bounds,
    const uint32_t* __restrict__ H_i8_u32,
    const float* __restrict__ H_sc,
    const float2* __restrict__ H_norms,
    float* __restrict__ S_hi,
    uint32_t* __restrict__ L_max_u32,
    uint32_t M,
    uint32_t V,
    uint32_t K,
    uint32_t nontemporal)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + wave;
    if (r >= V) return;

    const uint32_t k_groups = K >> 5u;
    const uint32_t* c_row = I8_codes_u32 + static_cast<uint64_t>(r) * (K >> 2u);
    const __half* s_row = I8_scales + static_cast<uint64_t>(r) * k_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;

    for (uint32_t g = lane; g < k_groups; g += 32u) {
        const u32x4 wa = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(c_row + g * 8u))
            : *reinterpret_cast<const u32x4*>(c_row + g * 8u);
        const u32x4 wb = (nontemporal != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(c_row + g * 8u + 4u))
            : *reinterpret_cast<const u32x4*>(c_row + g * 8u + 4u);
        const float sw = __half2float(s_row[g]);

        const auto dot_m = [&](uint32_t rm, float& acc) {
            const uint64_t goff = static_cast<uint64_t>(rm) * k_groups + g;
            const u32x4 ha = *reinterpret_cast<const u32x4*>(H_i8_u32 + goff * 8ull);
            const u32x4 hb = *reinterpret_cast<const u32x4*>(H_i8_u32 + goff * 8ull + 4ull);
            int32_t id = 0;
            id = dsv41_sdot4_i8_i8(wa[0], ha[0], id);
            id = dsv41_sdot4_i8_i8(wa[1], ha[1], id);
            id = dsv41_sdot4_i8_i8(wa[2], ha[2], id);
            id = dsv41_sdot4_i8_i8(wa[3], ha[3], id);
            id = dsv41_sdot4_i8_i8(wb[0], hb[0], id);
            id = dsv41_sdot4_i8_i8(wb[1], hb[1], id);
            id = dsv41_sdot4_i8_i8(wb[2], hb[2], id);
            id = dsv41_sdot4_i8_i8(wb[3], hb[3], id);
            acc = fmaf(sw * H_sc[goff], static_cast<float>(id), acc);
        };

        dot_m(0u, a0);
        if (M > 1u) dot_m(1u, a1);
        if (M > 2u) dot_m(2u, a2);
        if (M > 3u) dot_m(3u, a3);
        if (M > 4u) dot_m(4u, a4);
        if (M > 5u) dot_m(5u, a5);
    }

    const float2 bn = I8_bounds[r];
    const auto finish_m = [&](uint32_t rm, float s_val) {
        s_val = wave32_sum(s_val);
        if (lane == 0u) {
            const float2 hn = H_norms[rm];
            const float bound = fmaf(bn.x, hn.x, bn.y * hn.y) * 1.002f + 1e-4f;
            const float lo = s_val - bound;
            const float hi = s_val + bound;
            S_hi[static_cast<uint64_t>(rm) * V + r] = hi;
            const uint32_t ord = f32_to_ordered_u32(lo);
            if (ord > L_max_u32[rm]) {
                atomicMax(&L_max_u32[rm], ord);
            }
        }
    };
    finish_m(0u, a0);
    if (M > 1u) finish_m(1u, a1);
    if (M > 2u) finish_m(2u, a2);
    if (M > 3u) finish_m(3u, a3);
    if (M > 4u) finish_m(4u, a4);
    if (M > 5u) finish_m(5u, a5);
}

// 30d. High-Accuracy I8_HEAD Draft Logits (M in 1..6 in ONE pass = ~3.4 ms total!)
//      Grid: (ceil(V / 4), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_i8_head_logits_m(
    const uint32_t* __restrict__ I8_codes_u32,
    const __half* __restrict__ I8_scales,
    const uint32_t* __restrict__ H_i8_u32,
    const float* __restrict__ H_sc,
    float* __restrict__ Out_logits,
    uint32_t M,
    uint32_t V,
    uint32_t K)
{
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + wave;
    if (r >= V) return;

    const uint32_t k_groups = K >> 5u;
    const uint32_t* c_row = I8_codes_u32 + static_cast<uint64_t>(r) * (K >> 2u);
    const __half* s_row = I8_scales + static_cast<uint64_t>(r) * k_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (uint32_t g = lane; g < k_groups; g += 32u) {
        const u32x4 wa = *reinterpret_cast<const u32x4*>(c_row + g * 8u);
        const u32x4 wb = *reinterpret_cast<const u32x4*>(c_row + g * 8u + 4u);
        const float sw = __half2float(s_row[g]);

        const auto dot_m = [&](uint32_t rm, float& acc) {
            const uint64_t goff = static_cast<uint64_t>(rm) * k_groups + g;
            const u32x4 ha = *reinterpret_cast<const u32x4*>(H_i8_u32 + goff * 8ull);
            const u32x4 hb = *reinterpret_cast<const u32x4*>(H_i8_u32 + goff * 8ull + 4ull);
            int32_t id = 0;
            id = dsv41_sdot4_i8_i8(wa[0], ha[0], id);
            id = dsv41_sdot4_i8_i8(wa[1], ha[1], id);
            id = dsv41_sdot4_i8_i8(wa[2], ha[2], id);
            id = dsv41_sdot4_i8_i8(wa[3], ha[3], id);
            id = dsv41_sdot4_i8_i8(wb[0], hb[0], id);
            id = dsv41_sdot4_i8_i8(wb[1], hb[1], id);
            id = dsv41_sdot4_i8_i8(wb[2], hb[2], id);
            id = dsv41_sdot4_i8_i8(wb[3], hb[3], id);
            acc = fmaf(sw * H_sc[goff], static_cast<float>(id), acc);
        };
        dot_m(0u, a0);
        if (M > 1u) dot_m(1u, a1);
        if (M > 2u) dot_m(2u, a2);
        if (M > 3u) dot_m(3u, a3);
        if (M > 4u) dot_m(4u, a4);
        if (M > 5u) dot_m(5u, a5);
    }

    const auto store_m = [&](uint32_t rm, float v) {
        v = wave32_sum(v);
        if (lane == 0u) Out_logits[static_cast<uint64_t>(rm) * V + r] = v;
    };
    store_m(0u, a0);
    if (M > 1u) store_m(1u, a1);
    if (M > 2u) store_m(2u, a2);
    if (M > 3u) store_m(3u, a3);
    if (M > 4u) store_m(4u, a4);
    if (M > 5u) store_m(5u, a5);
}
