// DeepSeek-V4.1 SiOQ v0.9.3 CPT-I8 CurveTQ (ROT_NONE) + DynaMoE Hot MXFP4 CUDA kernels for sm_121a (GB10).
//
// Cold tier:
//   - Decode (`tf_dsv41_sioq_cpt_gateup_dec` / `tf_dsv41_sioq_cpt_down_dec`, n_rows <= 4):
//       64 threads/CTA (2-way K split x 1 super-group = 32 output rows/CTA -> zero wave tail on 48 SMs),
//       4 KiB shared int8_t CPT_LUT12 (fast smem-backed init) + 4 KiB sh_x = 8 KiB smem,
//       fully compile-time-unrolled funnel-shift bit extraction (0 bytes stack frame, 0 spills),
//       shared W1/W3 loop body (fits in L1 I-cache), zero cross-warp barriers inside the K loop.
//   - Prefill & Batched (`tf_dsv41_sioq_cpt_gateup` / `tf_dsv41_sioq_cpt_down`, n_rows > 4 or general):
//       256 threads/CTA (4-way M split x 2 super-groups: BM=64 x BN=64 per pass -> weights read ONCE per 64 tokens),
//       8 KiB exact BF16 CPT_LUT12 + 16 KiB swizzled BF16 sh_x + 16 KiB swizzled BF16 sh_w = 40 KiB smem (2 CTAs/SM),
//       2-phase non-overlapping register lifetimes:
//         Phase 1: 4x parallel K-quarter dequant of full 64x128 tile into sh_w (w[NW] dies before MMA!),
//         Phase 2: 32 back-to-back sm_121a BF16 mma.m16n8k16 instructions via ldmatrix.x4 (only 2 barriers/matrix!),
//       0 bytes stack frame, 0 spills, exact per-128x128-tile FP32 scale folding (`fmaf(tile_acc, sc, acc)`),
//       direct register-to-global epilogue, exact DeepSeek clamped SwiGLU (limit=10.0) in FP32.
// Hot tier:
//   - Lossless MXFP4 (E2M1 + UE8M0) via sm_121a hardware block-scaled Tensor Core MMA (release_moe.cuh),
//     writing BF16 partials into the exact same pair-indexed output buffer as the cold tier.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "release_moe_tile.cuh"
#include "../common/l2_policy.cuh"
#include "../common/tfq5_mma.cuh"

// Per-local-slot hot MXFP4 pointer table entry (48 bytes). Null w1p/w2p indicates a cold CPT-I8 expert.
struct SioqHotExpertPtrs {
    const uint8_t* w1p;
    const uint8_t* w1s;
    const uint8_t* w3p;
    const uint8_t* w3s;
    const uint8_t* w2p;
    const uint8_t* w2s;
};

// Per-local-slot cold MixedK / elided-w2 metadata entry (16 bytes, L1-resident; 6 KiB/layer/proj at E=384).
// data_off == ~0ull is a fail-closed elided sentinel (slot must be permanently hot-pinned; never dispatched cold).
struct CptExpertMeta {
    uint64_t data_off;
    uint32_t scale_off;
    uint16_t rate_q4;
    uint16_t flags;
};
static_assert(sizeof(CptExpertMeta) == 16u, "CptExpertMeta must be 16 bytes");
static constexpr uint64_t CPT_EXPERT_ELIDED_OFF = ~0ull;

struct SioqCptUp {
    const uint32_t*          w1;
    const __half*            s1;
    const uint32_t*          w3;
    const __half*            s3;
    const __nv_bfloat16*     x;
    const float*             wts;
    const int*               pair_tok;
    const int*               offs;
    const int*               active;
    const int*               nactive;
    const SioqHotExpertPtrs* hot_table;
    __nv_bfloat16*           act_out;
    uint64_t                 per_expert_data_w1;
    uint64_t                 per_expert_data_w3;
    uint32_t                 per_expert_scale_w1;
    uint32_t                 per_expert_scale_w3;
    uint32_t                 hidden;
    uint32_t                 inter;
    uint32_t                 nslots;
    uint32_t                 topk;
    uint32_t                 rate_q4_w1;
    uint32_t                 rate_q4_w3;
    uint32_t                 state_bits_w1;
    uint32_t                 state_bits_w3;
    uint32_t                 cb_w1;
    uint32_t                 cb_w3;
    float                    limit;
    uint32_t                 scale_modes_packed; // lo16=scale_mode_w1, hi16=scale_mode_w3 (0 or 1=tile128_fp16, 17=row_u4_g128)
    uint8_t*                 hq_codes;           // [pairs, inter] E4M3 codes for cold-up -> hot-down bridge (null if unused)
    uint8_t*                 hq_scales;          // [pairs, inter/32] UE8M0 scales for cold-up -> hot-down bridge
    const CptExpertMeta*     meta_w1;            // optional MixedK metadata[nslots] (null on uniform tier-6 packs)
    const CptExpertMeta*     meta_w3;            // optional MixedK metadata[nslots] (null on uniform tier-6 packs)
    float                    scale_mult_w1;      // forward-only de-shrink scalar (1.0 = zero overhead)
    float                    scale_mult_w3;      // forward-only de-shrink scalar (1.0 = zero overhead)
    const uint8_t*           xq_codes;           // optional [n_rows, hidden] E4M3 codes (pre-quantized by release_moe)
    const uint8_t*           xq_scales;          // optional [n_rows, hidden/32] UE8M0 scales
};
static_assert(sizeof(SioqCptUp) == 224u, "SioqCptUp must be 224 bytes");

struct SioqCptDown {
    const uint32_t*          w2;
    const __half*            s2;
    const __nv_bfloat16*     act;
    const int*               offs;
    const int*               active;
    const int*               nactive;
    const SioqHotExpertPtrs* hot_table;
    __nv_bfloat16*           part;
    uint64_t                 per_expert_data;
    uint32_t                 per_expert_scale;
    uint32_t                 hidden;
    uint32_t                 inter;
    uint32_t                 nslots;
    uint32_t                 rate_q4;
    uint32_t                 state_bits;
    uint32_t                 cb;
    uint32_t                 scale_mode;         // 0 or 1=tile128_fp16, 17=row_u4_g128
    const CptExpertMeta*     meta_w2;            // optional MixedK / elided-w2 metadata[nslots] (null on uniform non-elided packs)
    float                    scale_mult_w2;      // forward-only de-shrink scalar (1.0 = zero overhead)
    uint32_t                 pad0;
    const uint8_t*           act_q_codes;        // optional [pairs, inter] E4M3 codes (from cpt_gateup_fp8_cta)
    const uint8_t*           act_q_scales;       // optional [pairs, inter/32] UE8M0 scales
};
static_assert(sizeof(SioqCptDown) == 136u, "SioqCptDown must be 136 bytes");

struct SioqHotGateUp {
    const uint8_t*           x;
    long long                x_ld;
    const uint8_t*           xs;
    long long                xs_ld;
    const SioqHotExpertPtrs* hot_table;
    const float*             wts;
    const int*               pair_tok;
    const int*               offs;
    const int*               active;
    const int*               nactive;
    uint8_t*                 codes;
    uint8_t*                 scales;
    int                      n;
    int                      k;
    int                      topk;
    int                      nslots;
};

struct SioqHotDown {
    const uint8_t*           x;
    const uint8_t*           xs;
    const SioqHotExpertPtrs* hot_table;
    const int*               offs;
    const int*               active;
    const int*               nactive;
    __nv_bfloat16*           part;
    int                      n;
    int                      k;
    int                      nslots;
    int                      pad0;
};

struct SioqTally {
    const int* offs;
    const int* active;
    const int* nactive;
    uint32_t*  tally;
    uint32_t   layer;
    uint32_t   nslots;
};

namespace sioq_cpt {

__device__ __constant__ int8_t CPT_LUT_I8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

// Exact v0.9.3/v0.9.6 SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8 = 2) 64-byte E4M3 Gaussian LUT
// Matching sioq_math.c:SIOQ_CPT_LUT_FP8 bit-for-bit!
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

__device__ __forceinline__ int8_t eval_cpt_i8_smem(uint16_t state16, const int8_t* __restrict__ sh_cpt64) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return sh_cpt64[u1 + u2];
}

__device__ __forceinline__ uint8_t eval_cpt_fp8_smem(uint16_t state16, const uint8_t* __restrict__ sh_cpt64) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return sh_cpt64[u1 + u2];
}

__device__ __forceinline__ int8_t eval_cpt_i8(uint16_t state16) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return CPT_LUT_I8[u1 + u2];
}

__device__ __forceinline__ uint8_t eval_cpt_fp8(uint16_t state16) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return CPT_LUT_FP8[u1 + u2];
}

// Exact 3-op E4M3 -> FP32 for all entries of CPT_LUT_FP8 (0x00 or normal E4M3 with exp in 6..11).
__device__ __forceinline__ float cpt_fp8_to_f32(uint8_t b) {
    if (b == 0u) return 0.0f;
    const uint32_t s = ((uint32_t)(b & 0x80u)) << 24u;
    const uint32_t em = (uint32_t)(b & 0x7Fu) + (120u << 3u);
    return __uint_as_float(s | (em << 20u));
}

// Exact BF16 bit pattern of any CPT_LUT_FP8 value (all lower 16 FP32 mantissa bits are 0).
__device__ __forceinline__ uint16_t cpt_fp8_to_bf16_bits(uint8_t b) {
    return (uint16_t)(__float_as_uint(cpt_fp8_to_f32(b)) >> 16u);
}

__device__ __forceinline__ int8_t eval_pop25_i8(uint16_t state16) {
    const uint32_t m = ((uint32_t)state16 * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    return (int8_t)((int)__popc(m) - 12);
}

// Exact BF16 bit pattern of any integer in [-128, 128] (all lower 16 FP32 mantissa bits are 0).
__device__ __forceinline__ uint16_t i8_to_bf16_bits(int8_t v) {
    return (uint16_t)(__float_as_uint((float)v) >> 16u);
}

__device__ __forceinline__ void rate_pat(uint32_t rq4, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
    // Bit-exact match with sioq/src/encoder/sioq_trellis.c:sioq_rate_pattern()
    switch (rq4) {
        case  4u: p0=1; p1=1; p2=1; p3=1; break;
        case  5u: p0=1; p1=1; p2=1; p3=2; break;
        case  6u: p0=1; p1=2; p2=1; p3=2; break;
        case  7u: p0=1; p1=2; p2=2; p3=2; break;
        case  8u: p0=2; p1=2; p2=2; p3=2; break;
        case  9u: p0=2; p1=2; p2=2; p3=3; break;
        case 10u: p0=2; p1=3; p2=2; p3=3; break;
        case 11u: p0=2; p1=3; p2=3; p3=3; break;
        case 12u: p0=3; p1=3; p2=3; p3=3; break;
        case 13u: p0=3; p1=3; p2=3; p3=4; break;
        case 14u: p0=3; p1=4; p2=3; p3=4; break;
        case 16u: p0=4; p1=4; p2=4; p3=4; break;
        default:  __trap();
    }
}

__device__ __forceinline__ float ds_swiglu_weighted(float g_raw, float u_raw, float limit, float wt) {
    float g = __bfloat162float(__float2bfloat16_rn(g_raw));
    float u = __bfloat162float(__float2bfloat16_rn(u_raw));
    if (!isnan(g) && g > limit) g = limit;
    if (!isnan(u)) {
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    const float v = (g / (1.0f + expf(-g))) * u * wt;
    return __bfloat162float(__float2bfloat16_rn(v));
}

// Fast 4 KiB shared int8_t LUT init using a 64-byte shared staging copy (zero constant-cache serialization).
template <uint32_t NTHREADS>
__device__ __forceinline__ void init_lut12_i8(int8_t* sh_lut12, int8_t* sh_cpt64, uint32_t tid) {
    if (tid < 16u) {
        reinterpret_cast<uint32_t*>(sh_cpt64)[tid] = reinterpret_cast<const uint32_t*>(CPT_LUT_I8)[tid];
    }
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sh_lut12);
#pragma unroll
    for (uint32_t i = tid; i < 1024u; i += NTHREADS) {
        const uint32_t s = i << 2u;
        const uint32_t b0 = (uint8_t)eval_cpt_i8_smem((uint16_t)((s + 0u) << 4u), sh_cpt64);
        const uint32_t b1 = (uint8_t)eval_cpt_i8_smem((uint16_t)((s + 1u) << 4u), sh_cpt64);
        const uint32_t b2 = (uint8_t)eval_cpt_i8_smem((uint16_t)((s + 2u) << 4u), sh_cpt64);
        const uint32_t b3 = (uint8_t)eval_cpt_i8_smem((uint16_t)((s + 3u) << 4u), sh_cpt64);
        dst[i] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
}

// Fast 4 KiB shared uint8_t E4M3 LUT init for CPT-FP8 (cb == 2).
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
        const uint32_t b0 = eval_cpt_fp8_smem((uint16_t)((s + 0u) << 4u), sh_cpt64);
        const uint32_t b1 = eval_cpt_fp8_smem((uint16_t)((s + 1u) << 4u), sh_cpt64);
        const uint32_t b2 = eval_cpt_fp8_smem((uint16_t)((s + 2u) << 4u), sh_cpt64);
        const uint32_t b3 = eval_cpt_fp8_smem((uint16_t)((s + 3u) << 4u), sh_cpt64);
        dst[i] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
}

// Fast 8 KiB shared uint16_t exact BF16 LUT init using a 64-byte shared staging copy.
template <uint32_t NTHREADS>
__device__ __forceinline__ void init_lut12_bf16(uint16_t* sh_lut12_bf16, int8_t* sh_cpt64, uint32_t tid) {
    if (tid < 16u) {
        reinterpret_cast<uint32_t*>(sh_cpt64)[tid] = reinterpret_cast<const uint32_t*>(CPT_LUT_I8)[tid];
    }
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sh_lut12_bf16);
#pragma unroll
    for (uint32_t i = tid; i < 2048u; i += NTHREADS) {
        const uint32_t s = i << 1u;
        const uint32_t h0 = (uint32_t)i8_to_bf16_bits(eval_cpt_i8_smem((uint16_t)((s + 0u) << 4u), sh_cpt64));
        const uint32_t h1 = (uint32_t)i8_to_bf16_bits(eval_cpt_i8_smem((uint16_t)((s + 1u) << 4u), sh_cpt64));
        dst[i] = h0 | (h1 << 16u);
    }
}

// Fast 8 KiB shared uint16_t exact BF16 LUT init for CPT-FP8 (cb == 2) using a 64-byte shared staging copy.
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
        const uint32_t h0 = (uint32_t)cpt_fp8_to_bf16_bits(eval_cpt_fp8_smem((uint16_t)((s + 0u) << 4u), sh_cpt64));
        const uint32_t h1 = (uint32_t)cpt_fp8_to_bf16_bits(eval_cpt_fp8_smem((uint16_t)((s + 1u) << 4u), sh_cpt64));
        dst[i] = h0 | (h1 << 16u);
    }
}

// Zero-stack-frame single word loader from packed super-group layout (used only by rare generic fallback).
__device__ __forceinline__ uint32_t load_sg_word(const uint32_t* __restrict__ sg_ptr, uint32_t nw, uint32_t lane, uint32_t wi) {
    const uint32_t q4 = nw & ~3u;
    if (wi < q4) {
        const uint32_t blk = wi >> 2u;
        return __ldg(sg_ptr + (blk << 7u) + lane * 4u + (wi & 3u));
    }
    const uint32_t q2 = nw & ~1u;
    if (wi < q2) {
        return __ldg(sg_ptr + (q4 << 5u) + lane * 2u + (wi & 1u));
    }
    return __ldg(sg_ptr + (q2 << 5u) + lane);
}

// Load NW packed uint32 words for one lane into register array w[NW] using L2::evict_first streaming hints.
template <uint32_t NW>
__device__ __forceinline__ void load_sg_words_reg(const uint32_t* __restrict__ sg_ptr, uint32_t lane, uint32_t (&w)[NW]) {
    const uint64_t l2_evict = tf_common::l2_evict_first_policy();
    uint32_t off = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < NW / 4u; ++s) {
        const uint4 v = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(sg_ptr + off + lane * 4u), l2_evict);
        w[s * 4u + 0u] = v.x;
        w[s * 4u + 1u] = v.y;
        w[s * 4u + 2u] = v.z;
        w[s * 4u + 3u] = v.w;
        off += 128u;
    }
    if constexpr ((NW & 2u) != 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint2 v;
        asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(sg_ptr + off + lane * 2u), "l"(l2_evict));
#else
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(sg_ptr + off + lane * 2u));
#endif
        w[(NW & ~3u) + 0u] = v.x;
        w[(NW & ~3u) + 1u] = v.y;
        off += 64u;
    }
    if constexpr ((NW & 1u) != 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t v;
        asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;\n"
                     : "=r"(v)
                     : "l"(sg_ptr + off + lane), "l"(l2_evict));
        w[NW - 1u] = v;
#else
        w[NW - 1u] = __ldg(sg_ptr + off + lane);
#endif
    }
}

// =========================================================================
// DECODE FAST PATH (RN in {1, 2, 4}): 0 stack frame, 0 spills, 4 KiB int8 LUT
// =========================================================================

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t RN>
__device__ __forceinline__ float4 cpt12_ring128_dot_fast_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (* __restrict__ sh_x)[128],
    const int8_t* __restrict__ sh_lut12,
    uint32_t lane)
{
    uint32_t w[NW];
    load_sg_words_reg<NW>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

#pragma unroll
    for (uint32_t g = 0u; g < 32u; ++g) {
        uint32_t base_eb = g * STEP4;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u;
            const uint32_t bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            const float wv = (float)sh_lut12[val & 0x0FFFu];
            const uint32_t idx = g * 4u + j;
            o0 = fmaf(wv, sh_x[0][idx], o0);
            if constexpr (RN >= 2u) o1 = fmaf(wv, sh_x[1][idx], o1);
            if constexpr (RN >= 4u) {
                o2 = fmaf(wv, sh_x[2][idx], o2);
                o3 = fmaf(wv, sh_x[3][idx], o3);
            }
        }
    }
    return make_float4(o0, o1, o2, o3);
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t RN>
__device__ __forceinline__ float4 cpt12_fp8_ring128_dot_fast_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (* __restrict__ sh_x)[128],
    const uint8_t* __restrict__ sh_lut12_fp8,
    uint32_t lane)
{
    uint32_t w[NW];
    load_sg_words_reg<NW>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

#pragma unroll
    for (uint32_t g = 0u; g < 32u; ++g) {
        uint32_t base_eb = g * STEP4;
        uint8_t eb[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u;
            const uint32_t bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            eb[j] = sh_lut12_fp8[val & 0x0FFFu];
        }
        float wv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const __nv_fp8x2_storage_t p01 = (uint16_t)eb[0] | ((uint16_t)eb[1] << 8u);
        const __nv_fp8x2_storage_t p23 = (uint16_t)eb[2] | ((uint16_t)eb[3] << 8u);
        const __half2 h01 = __half2(__nv_cvt_fp8x2_to_halfraw2(p01, __NV_E4M3));
        const __half2 h23 = __half2(__nv_cvt_fp8x2_to_halfraw2(p23, __NV_E4M3));
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        wv[0] = f01.x; wv[1] = f01.y; wv[2] = f23.x; wv[3] = f23.y;
#else
        wv[0] = cpt_fp8_to_f32(eb[0]);
        wv[1] = cpt_fp8_to_f32(eb[1]);
        wv[2] = cpt_fp8_to_f32(eb[2]);
        wv[3] = cpt_fp8_to_f32(eb[3]);
#endif
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t idx = g * 4u + j;
            o0 = fmaf(wv[j], sh_x[0][idx], o0);
            if constexpr (RN >= 2u) o1 = fmaf(wv[j], sh_x[1][idx], o1);
            if constexpr (RN >= 4u) {
                o2 = fmaf(wv[j], sh_x[2][idx], o2);
                o3 = fmaf(wv[j], sh_x[3][idx], o3);
            }
        }
    }
    return make_float4(o0, o1, o2, o3);
}

template <uint32_t RN>
__device__ __noinline__ float4 trellis_ring128_dot_generic_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (* __restrict__ sh_x)[128],
    const int8_t* __restrict__ sh_lut12,
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t lane)
{
    uint32_t p0, p1, p2, p3;
    rate_pat(nw, p0, p1, p2, p3);
    const uint32_t total_bits = nw * 32u;
    const uint32_t s_mask = (1u << s_bits) - 1u;
    const uint32_t shift_up = 16u - s_bits;
    const bool use_lut12_i8 = (cb == 1u && s_bits == 12u);
    const bool use_lut12_fp8 = (cb == 2u && s_bits == 12u);

    uint32_t cur_wi = nw - 1u;
    uint32_t w_hi = load_sg_word(sg_ptr, nw, lane, 0u);
    uint32_t w_lo = load_sg_word(sg_ptr, nw, lane, cur_wi);
    uint32_t end_bit = 0u;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const uint32_t ps[4] = { p0, p1, p2, p3 };
    for (uint32_t t = 0u; t < 128u; t += 4u) {
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            end_bit += ps[j];
            const uint32_t bp = total_bits - end_bit;
            const uint32_t wi = bp >> 5u;
            const uint32_t bo = bp & 31u;
            if (wi != cur_wi) {
                w_hi = w_lo;
                cur_wi = wi;
                w_lo = load_sg_word(sg_ptr, nw, lane, wi);
            }
            const uint32_t val = (bo + s_bits > 32u) ? __funnelshift_r(w_lo, w_hi, bo) : (w_lo >> bo);
            float wv;
            if (use_lut12_i8) {
                wv = (float)sh_lut12[val & 0x0FFFu];
            } else if (use_lut12_fp8) {
                wv = cpt_fp8_to_f32(reinterpret_cast<const uint8_t*>(sh_lut12)[val & 0x0FFFu]);
            } else {
                const uint16_t st16 = (uint16_t)((val & s_mask) << shift_up);
                wv = (cb == 2u) ? cpt_fp8_to_f32(eval_cpt_fp8(st16))
                                : (float)((cb == 1u) ? eval_cpt_i8(st16) : eval_pop25_i8(st16));
            }
            o0 = fmaf(wv, sh_x[0][t + j], o0);
            if constexpr (RN >= 2u) o1 = fmaf(wv, sh_x[1][t + j], o1);
            if constexpr (RN >= 4u) {
                o2 = fmaf(wv, sh_x[2][t + j], o2);
                o3 = fmaf(wv, sh_x[3][t + j], o3);
            }
        }
    }
    return make_float4(o0, o1, o2, o3);
}

template <uint32_t RN, uint32_t XROWS>
__device__ __forceinline__ float4 trellis_ring128_dot_tile_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (&sh_x)[XROWS][128],
    const int8_t* __restrict__ sh_lut12,
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t lane)
{
    static_assert(XROWS >= RN, "sh_x rows must cover RN");
    const float (* __restrict__ sh_x_ptr)[128] = &sh_x[0];
    if (cb == 1u && s_bits == 12u) {
        switch (nw) {
            case  4u: return cpt12_ring128_dot_fast_rn< 4u, 1u, 1u, 1u, 1u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  5u: return cpt12_ring128_dot_fast_rn< 5u, 1u, 1u, 1u, 2u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  6u: return cpt12_ring128_dot_fast_rn< 6u, 1u, 2u, 1u, 2u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  7u: return cpt12_ring128_dot_fast_rn< 7u, 1u, 2u, 2u, 2u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  8u: return cpt12_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case  9u: return cpt12_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 10u: return cpt12_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 11u: return cpt12_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 12u: return cpt12_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 13u: return cpt12_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 14u: return cpt12_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            case 16u: return cpt12_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, RN>(sg_ptr, sh_x_ptr, sh_lut12, lane);
            default: break;
        }
    } else if (cb == 2u && s_bits == 12u) {
        const uint8_t* lut_fp8 = reinterpret_cast<const uint8_t*>(sh_lut12);
        switch (nw) {
            case  4u: return cpt12_fp8_ring128_dot_fast_rn< 4u, 1u, 1u, 1u, 1u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  5u: return cpt12_fp8_ring128_dot_fast_rn< 5u, 1u, 1u, 1u, 2u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  6u: return cpt12_fp8_ring128_dot_fast_rn< 6u, 1u, 2u, 1u, 2u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  7u: return cpt12_fp8_ring128_dot_fast_rn< 7u, 1u, 2u, 2u, 2u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  8u: return cpt12_fp8_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case  9u: return cpt12_fp8_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 10u: return cpt12_fp8_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 11u: return cpt12_fp8_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 12u: return cpt12_fp8_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 13u: return cpt12_fp8_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 14u: return cpt12_fp8_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            case 16u: return cpt12_fp8_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, RN>(sg_ptr, sh_x_ptr, lut_fp8, lane);
            default: break;
        }
    }
    return trellis_ring128_dot_generic_rn<RN>(sg_ptr, sh_x_ptr, sh_lut12, nw, s_bits, cb, lane);
}

// =========================================================================
// PREFILL / BATCHED TENSOR CORE MMA (sm_121a BF16 mma.m16n8k16 -> FP32)
// 8 warps = 4-way M split (16 rows/warp -> BM=64) x 2 super-groups (32 cols/warp -> BN=64).
// 2-phase design:
//   Phase 1: dequantize full 64x128 weight tile into sh_w[4][2][32][4] (w[NW] dies immediately!)
//   Phase 2: 32 back-to-back mma.m16n8k16 over full K=128 (shared single MMA body -> 0 spills!)
// =========================================================================

// Dequantize 32 consecutive weights (8 groups starting at G0 = warp_m * 8) into 4 swizzled uint4s in sh_w.
// Bank-conflict-free swizzle for 4 uint4s/row: swz = chunk ^ ((lane >> 1) & 3).
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_k32_quarter_fast(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    uint4 (&dst_row)[4],
    uint32_t lane)
{
    // Load only the words actually referenced by groups [G0 .. G0+7]; nvcc dead-code-eliminates all unused words!
    uint32_t w[NW];
    load_sg_words_reg<NW>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const uint32_t swz_row = (lane >> 1u) & 3u;

#pragma unroll
    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        uint32_t p[4];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            uint32_t base_eb = (G0 + ch * 2u + g2) * STEP4;
            uint16_t h[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                base_eb += P[j];
                const uint32_t bp = TOTAL_BITS - base_eb;
                const uint32_t wi = bp >> 5u;
                const uint32_t bo = bp & 31u;
                const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
                const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
                h[j] = sh_lut12_bf16[val & 0x0FFFu];
            }
            p[g2 * 2u + 0u] = (uint32_t)h[0] | ((uint32_t)h[1] << 16u);
            p[g2 * 2u + 1u] = (uint32_t)h[2] | ((uint32_t)h[3] << 16u);
        }
        dst_row[ch ^ swz_row] = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ void dequant_k32_dispatch_q(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    uint4 (&sh_w)[4][2][32][4],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane)
{
    if (warp_m == 0u) {
        dequant_k32_quarter_fast<NW, P0, P1, P2, P3,  0u>(sg_ptr, sh_lut12_bf16, sh_w[0][r_sg][lane], lane);
    } else if (warp_m == 1u) {
        dequant_k32_quarter_fast<NW, P0, P1, P2, P3,  8u>(sg_ptr, sh_lut12_bf16, sh_w[1][r_sg][lane], lane);
    } else if (warp_m == 2u) {
        dequant_k32_quarter_fast<NW, P0, P1, P2, P3, 16u>(sg_ptr, sh_lut12_bf16, sh_w[2][r_sg][lane], lane);
    } else {
        dequant_k32_quarter_fast<NW, P0, P1, P2, P3, 24u>(sg_ptr, sh_lut12_bf16, sh_w[3][r_sg][lane], lane);
    }
}

// Generic zero-stack-frame quarter dequant (state_bits=16, POP25, or non-standard rate_q4).
// Marked __noinline__ with ONLY pointer/scalar args (no acc array!) -> zero stack frame in caller!
__device__ __noinline__ void dequant_k32_generic(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    uint4* __restrict__ dst_row,
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t warp_m,
    uint32_t lane)
{
    uint32_t p0, p1, p2, p3;
    rate_pat(nw, p0, p1, p2, p3);
    const uint32_t step4 = p0 + p1 + p2 + p3;
    const uint32_t total_bits = nw * 32u;
    const uint32_t s_mask = (1u << s_bits) - 1u;
    const uint32_t shift_up = 16u - s_bits;
    const bool use_lut12 = ((cb == 1u || cb == 2u) && s_bits == 12u);
    const uint32_t ps[4] = { p0, p1, p2, p3 };

    uint32_t end_bit = warp_m * 8u * step4;
    uint32_t cur_wi = (total_bits - (end_bit + p0)) >> 5u;
    uint32_t w_lo = load_sg_word(sg_ptr, nw, lane, cur_wi);
    uint32_t w_hi = load_sg_word(sg_ptr, nw, lane, (cur_wi + 1u < nw) ? (cur_wi + 1u) : 0u);
    const uint32_t swz_row = (lane >> 1u) & 3u;

    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        uint32_t p[4];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            uint16_t h[4];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                end_bit += ps[j];
                const uint32_t bp = total_bits - end_bit;
                const uint32_t wi = bp >> 5u;
                const uint32_t bo = bp & 31u;
                if (wi != cur_wi) {
                    w_hi = w_lo;
                    cur_wi = wi;
                    w_lo = load_sg_word(sg_ptr, nw, lane, wi);
                }
                const uint32_t val = (bo + s_bits > 32u) ? __funnelshift_r(w_lo, w_hi, bo) : (w_lo >> bo);
                if (use_lut12) {
                    h[j] = sh_lut12_bf16[val & 0x0FFFu];
                } else {
                    const uint16_t st16 = (uint16_t)((val & s_mask) << shift_up);
                    h[j] = (cb == 2u) ? cpt_fp8_to_bf16_bits(eval_cpt_fp8(st16))
                                      : i8_to_bf16_bits((cb == 1u) ? eval_cpt_i8(st16) : eval_pop25_i8(st16));
                }
            }
            p[g2 * 2u + 0u] = (uint32_t)h[0] | ((uint32_t)h[1] << 16u);
            p[g2 * 2u + 1u] = (uint32_t)h[2] | ((uint32_t)h[3] << 16u);
        }
        dst_row[ch ^ swz_row] = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

// Phase 1: dequant full 64x128 weight tile into sh_w[4][2][32][4] (4 warps per super-group in parallel).
__device__ __forceinline__ void dequant_tile_to_shw(
    const uint32_t* __restrict__ sg_ptr,
    const uint16_t* __restrict__ sh_lut12_bf16,
    uint4 (&sh_w)[4][2][32][4],
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane)
{
    if ((cb == 1u || cb == 2u) && s_bits == 12u) {
        switch (nw) {
            case  4u: dequant_k32_dispatch_q< 4u, 1u, 1u, 1u, 1u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  5u: dequant_k32_dispatch_q< 5u, 1u, 1u, 1u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  6u: dequant_k32_dispatch_q< 6u, 1u, 2u, 1u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  7u: dequant_k32_dispatch_q< 7u, 1u, 2u, 2u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  8u: dequant_k32_dispatch_q< 8u, 2u, 2u, 2u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  9u: dequant_k32_dispatch_q< 9u, 2u, 2u, 2u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 10u: dequant_k32_dispatch_q<10u, 2u, 3u, 2u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 11u: dequant_k32_dispatch_q<11u, 2u, 3u, 3u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 12u: dequant_k32_dispatch_q<12u, 3u, 3u, 3u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 13u: dequant_k32_dispatch_q<13u, 3u, 3u, 3u, 4u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 14u: dequant_k32_dispatch_q<14u, 3u, 4u, 3u, 4u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 16u: dequant_k32_dispatch_q<16u, 4u, 4u, 4u, 4u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            default: break;
        }
    }
    dequant_k32_generic(sg_ptr, sh_lut12_bf16, sh_w[warp_m][r_sg][lane], nw, s_bits, cb, warp_m, lane);
}

// Phase 2: 32 back-to-back BF16 mma.m16n8k16 over full K=128 (8 k16 steps x 4 n8 tiles), then fold * sc!
__device__ __forceinline__ void mma_full_k128_and_scale(
    const uint4 (&sh_x)[64][16],
    const uint4 (&sh_w)[4][2][32][4],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane,
    uint32_t rn,
    float sc,
    float (&acc)[4][4])
{
    const uint32_t m0 = warp_m * 16u;
    if (m0 >= rn) return;

    float tile_acc[4][4];
    const uint32_t w_swz_row = (lane >> 1u) & 3u;
    const uint32_t x_row = m0 + (lane & 15u);
    const uint32_t x_lane_hi = lane >> 4u;
    const uint32_t x_row_mask = lane & 7u;

#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t ch0 = (s * 2u + 0u) ^ w_swz_row;
            const uint32_t ch1 = (s * 2u + 1u) ^ w_swz_row;
            uint32_t b_lo[4], b_hi[4], a0[4];
            qmm_frag::ldmatrix4(b_lo, &sh_w[q][r_sg][lane][ch0]);
            qmm_frag::ldmatrix4(b_hi, &sh_w[q][r_sg][lane][ch1]);
            const uint32_t k_chunk = q * 4u + s * 2u + x_lane_hi;
            qmm_frag::ldmatrix4(a0, &sh_x[x_row][k_chunk ^ x_row_mask]);

#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                if (q == 0u && s == 0u) {
                    qmm_frag::mma0(tile_acc[ni], a0, b_lo[ni], b_hi[ni]);
                } else {
                    qmm_frag::mma(tile_acc[ni], a0, b_lo[ni], b_hi[ni]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            acc[ni][c] = fmaf(tile_acc[ni][c], sc, acc[ni][c]);
        }
    }
}

__device__ __forceinline__ uint16_t ld_u16_evict_first(const uint16_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint64_t pol = tf_common::l2_evict_first_policy();
    uint16_t v;
    asm volatile("ld.global.L2::cache_hint.u16 %0, [%1], %2;\n" : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint8_t ld_u8_evict_first(const uint8_t* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint64_t pol = tf_common::l2_evict_first_policy();
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;\n" : "=r"(v) : "l"(ptr), "l"(pol));
    return (uint8_t)v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_u64_evict_last(const uint2* __restrict__ ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint64_t pol = tf_common::l2_evict_last_policy();
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float sioq_trellis_scale(
    const __half* __restrict__ s_base,
    uint32_t out_r,
    uint32_t rows,
    uint32_t tr,
    uint32_t tc,
    uint32_t tc_cnt,
    uint32_t scale_mode)
{
    if (scale_mode == 17u) {
        const float sup = __half2float(__ldg(s_base + out_r));
        const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
        const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
        const uint8_t b = __ldg(u4_base + (uint64_t)out_r * u4_bytes + (tc >> 1u));
        const uint32_t q = ((tc & 1u) != 0u) ? ((uint32_t)(b >> 4u) & 0xFu) : ((uint32_t)b & 0xFu);
        return sup * ((float)(q + 1u) * (1.0f / 16.0f));
    }
    if (scale_mode == 16u) {
        return __half2float(__ldg(s_base + (uint64_t)out_r * tc_cnt + tc));
    }
    return __half2float(__ldg(s_base + (uint64_t)tr * tc_cnt + tc));
}

__device__ __forceinline__ float sioq_trellis_scale_dec(
    const __half* __restrict__ s_base,
    uint32_t out_r,
    uint32_t rows,
    uint32_t tr,
    uint32_t tc,
    uint32_t tc_cnt,
    uint32_t scale_mode)
{
    if (scale_mode == 17u) {
        const uint16_t sup_bits = ld_u16_evict_first(reinterpret_cast<const uint16_t*>(s_base + out_r));
        const float sup = __half2float(*reinterpret_cast<const __half*>(&sup_bits));
        const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
        const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
        const uint8_t b = ld_u8_evict_first(u4_base + (uint64_t)out_r * u4_bytes + (tc >> 1u));
        const uint32_t q = ((tc & 1u) != 0u) ? ((uint32_t)(b >> 4u) & 0xFu) : ((uint32_t)b & 0xFu);
        return sup * ((float)(q + 1u) * (1.0f / 16.0f));
    }
    if (scale_mode == 16u) {
        const uint16_t s_bits = ld_u16_evict_first(reinterpret_cast<const uint16_t*>(s_base + (uint64_t)out_r * tc_cnt + tc));
        return __half2float(*reinterpret_cast<const __half*>(&s_bits));
    }
    const uint16_t s_bits = ld_u16_evict_first(reinterpret_cast<const uint16_t*>(s_base + (uint64_t)tr * tc_cnt + tc));
    return __half2float(*reinterpret_cast<const __half*>(&s_bits));
}

__device__ __forceinline__ void resolve_expert_ptrs(
    const uint32_t* w_base,
    const __half* s_base,
    uint64_t per_expert_data,
    uint32_t per_expert_scale,
    uint32_t default_rate_q4,
    const CptExpertMeta* meta,
    uint32_t slot,
    const uint32_t*& w_e,
    const __half*& s_e,
    uint32_t& nw)
{
    if (meta != nullptr) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(meta + slot));
        const uint64_t data_off = (uint64_t)raw.x | ((uint64_t)raw.y << 32u);
        if (data_off == CPT_EXPERT_ELIDED_OFF) __trap();
        const uint32_t scale_off = raw.z;
        w_e = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(w_base) + data_off);
        s_e = reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(s_base) + (uint64_t)scale_off);
        nw = raw.w & 0xFFFFu;
    } else {
        w_e = w_base + ((uint64_t)slot * per_expert_data) / 4ull;
        s_e = s_base + ((uint64_t)slot * (uint64_t)per_expert_scale) / 2ull;
        nw = default_rate_q4;
    }
}

__device__ __forceinline__ void mma_full_k128_and_scale_row(
    const uint4 (&sh_x)[64][16],
    const uint4 (&sh_w)[4][2][32][4],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane,
    uint32_t rn,
    const __half* __restrict__ s_base,
    uint32_t rows,
    uint32_t sg_row,
    uint32_t tr,
    uint32_t tc,
    uint32_t tc_cnt,
    uint32_t scale_mode,
    float scale_mult,
    float (&acc)[4][4])
{
    if (scale_mode != 16u && scale_mode != 17u && scale_mode != 18u) {
        float sc = __half2float(__ldg(s_base + (uint64_t)tr * tc_cnt + tc));
        if (scale_mult != 1.0f) sc *= scale_mult;
        mma_full_k128_and_scale(sh_x, sh_w, warp_m, r_sg, lane, rn, sc, acc);
        return;
    }
    const uint32_t m0 = warp_m * 16u;
    if (m0 >= rn) return;

    float tile_acc[4][4];
    const uint32_t w_swz_row = (lane >> 1u) & 3u;
    const uint32_t x_row = m0 + (lane & 15u);
    const uint32_t x_lane_hi = lane >> 4u;
    const uint32_t x_row_mask = lane & 7u;

#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t ch0 = (s * 2u + 0u) ^ w_swz_row;
            const uint32_t ch1 = (s * 2u + 1u) ^ w_swz_row;
            uint32_t b_lo[4], b_hi[4], a0[4];
            qmm_frag::ldmatrix4(b_lo, &sh_w[q][r_sg][lane][ch0]);
            qmm_frag::ldmatrix4(b_hi, &sh_w[q][r_sg][lane][ch1]);
            const uint32_t k_chunk = q * 4u + s * 2u + x_lane_hi;
            qmm_frag::ldmatrix4(a0, &sh_x[x_row][k_chunk ^ x_row_mask]);

#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                if (q == 0u && s == 0u) {
                    qmm_frag::mma0(tile_acc[ni], a0, b_lo[ni], b_hi[ni]);
                } else {
                    qmm_frag::mma(tile_acc[ni], a0, b_lo[ni], b_hi[ni]);
                }
            }
        }
    }

    const uint32_t col_base = sg_row * 32u + (lane & 3u) * 2u;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        float sc0 = sioq_trellis_scale(s_base, col_base + ni * 8u + 0u, rows, tr, tc, tc_cnt, scale_mode);
        float sc1 = sioq_trellis_scale(s_base, col_base + ni * 8u + 1u, rows, tr, tc, tc_cnt, scale_mode);
        if (scale_mult != 1.0f) {
            sc0 *= scale_mult;
            sc1 *= scale_mult;
        }
        acc[ni][0] = fmaf(tile_acc[ni][0], sc0, acc[ni][0]);
        acc[ni][1] = fmaf(tile_acc[ni][1], sc1, acc[ni][1]);
        acc[ni][2] = fmaf(tile_acc[ni][2], sc0, acc[ni][2]);
        acc[ni][3] = fmaf(tile_acc[ni][3], sc1, acc[ni][3]);
    }
}

// =========================================================================
// BLACKWELL SM_121A FULL-RATE FP8 TENSOR CORE PATH FOR CPT-FP8 (cb == 2)
//   Uses mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
//   (2x BF16 Tensor Core peak, 4 KiB E4M3 LUT, 9 KiB sh_x / sh_w!)
// =========================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_k32_quarter_fp8_fast(
    const uint32_t* __restrict__ sg_ptr,
    const uint8_t* __restrict__ sh_lut12_fp8,
    uint8_t* __restrict__ dst_k32,
    uint32_t lane)
{
    uint32_t w[NW];
    load_sg_words_reg<NW>(sg_ptr, lane, w);

    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_k32);

#pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        uint32_t base_eb = (G0 + g) * STEP4;
        uint32_t pack4 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u;
            const uint32_t bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            pack4 |= (uint32_t)sh_lut12_fp8[val & 0x0FFFu] << (j * 8u);
        }
        dst_u32[g] = pack4;
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ void dequant_k32_fp8_dispatch_q(
    const uint32_t* __restrict__ sg_ptr,
    const uint8_t* __restrict__ sh_lut12_fp8,
    uint8_t (&sh_w_fp8)[2][32][144],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane)
{
    uint8_t* dst = &sh_w_fp8[r_sg][lane][warp_m * 32u];
    if (warp_m == 0u)      dequant_k32_quarter_fp8_fast<NW, P0, P1, P2, P3,  0u>(sg_ptr, sh_lut12_fp8, dst, lane);
    else if (warp_m == 1u) dequant_k32_quarter_fp8_fast<NW, P0, P1, P2, P3,  8u>(sg_ptr, sh_lut12_fp8, dst, lane);
    else if (warp_m == 2u) dequant_k32_quarter_fp8_fast<NW, P0, P1, P2, P3, 16u>(sg_ptr, sh_lut12_fp8, dst, lane);
    else                   dequant_k32_quarter_fp8_fast<NW, P0, P1, P2, P3, 24u>(sg_ptr, sh_lut12_fp8, dst, lane);
}

__device__ __forceinline__ void dequant_tile_to_shw_fp8(
    const uint32_t* __restrict__ sg_ptr,
    const uint8_t* __restrict__ sh_lut12_fp8,
    uint8_t (&sh_w_fp8)[2][32][144],
    uint32_t nw,
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane)
{
    switch (nw) {
        case  4u: dequant_k32_fp8_dispatch_q< 4u, 1u, 1u, 1u, 1u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  5u: dequant_k32_fp8_dispatch_q< 5u, 1u, 1u, 1u, 2u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  6u: dequant_k32_fp8_dispatch_q< 6u, 1u, 2u, 1u, 2u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  7u: dequant_k32_fp8_dispatch_q< 7u, 1u, 2u, 2u, 2u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  8u: dequant_k32_fp8_dispatch_q< 8u, 2u, 2u, 2u, 2u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case  9u: dequant_k32_fp8_dispatch_q< 9u, 2u, 2u, 2u, 3u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 10u: dequant_k32_fp8_dispatch_q<10u, 2u, 3u, 2u, 3u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 11u: dequant_k32_fp8_dispatch_q<11u, 2u, 3u, 3u, 3u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 12u: dequant_k32_fp8_dispatch_q<12u, 3u, 3u, 3u, 3u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 13u: dequant_k32_fp8_dispatch_q<13u, 3u, 3u, 3u, 4u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 14u: dequant_k32_fp8_dispatch_q<14u, 3u, 4u, 3u, 4u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        case 16u: dequant_k32_fp8_dispatch_q<16u, 4u, 4u, 4u, 4u>(sg_ptr, sh_lut12_fp8, sh_w_fp8, warp_m, r_sg, lane); return;
        default: __trap();
    }
}

__device__ __forceinline__ void warp_quant_bf16_128_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_row144,
    float* __restrict__ dst_xsc,
    uint32_t lane)
{
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + lane * 4u));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (uint32_t d = 16u; d >= 1u; d >>= 1u) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float xsc = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    if (lane == 0u) *dst_xsc = xsc;
    const float inv = 1.0f / xsc;
    const uint16_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(dst_row144 + lane * 4u) = (uint32_t)p0 | ((uint32_t)p1 << 16u);
}

__device__ __forceinline__ void mma_full_k128_fp8_and_scale_row(
    const uint8_t (&sh_x_fp8)[64][144],
    const float (&sh_xsc)[64],
    const uint8_t (&sh_w_fp8)[2][32][144],
    uint32_t warp_m,
    uint32_t r_sg,
    uint32_t lane,
    uint32_t rn,
    const __half* __restrict__ s_base,
    uint32_t rows,
    uint32_t sg_row,
    uint32_t tr,
    uint32_t tc,
    uint32_t tc_cnt,
    uint32_t scale_mode,
    float scale_mult,
    float (&acc)[4][4])
{
    const uint32_t m0 = warp_m * 16u;
    if (m0 >= rn) return;

    float tile_acc[4][4];
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) tile_acc[ni][c] = 0.0f;

    const uint32_t g = lane >> 2u;   // 0..7
    const uint32_t t = lane & 3u;    // 0..3

#pragma unroll
    for (uint32_t tk = 0u; tk < 4u; ++tk) {
        const uint8_t* a0p = &sh_x_fp8[m0 + g][tk * 32u + t * 4u];
        const uint8_t* a1p = &sh_x_fp8[m0 + g + 8u][tk * 32u + t * 4u];
        const uint32_t a[4] = {
            *reinterpret_cast<const uint32_t*>(a0p),
            *reinterpret_cast<const uint32_t*>(a1p),
            *reinterpret_cast<const uint32_t*>(a0p + 16u),
            *reinterpret_cast<const uint32_t*>(a1p + 16u),
        };
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint8_t* bp = &sh_w_fp8[r_sg][ni * 8u + g][tk * 32u + t * 4u];
            const uint32_t b[2] = {
                *reinterpret_cast<const uint32_t*>(bp),
                *reinterpret_cast<const uint32_t*>(bp + 16u),
            };
            tf_tfq5_mma::mma_e4m3_v(tile_acc[ni], a, b);
        }
    }

    const float xsc_lo = sh_xsc[m0 + g];
    const float xsc_hi = sh_xsc[m0 + g + 8u];
    if (scale_mode == 17u || scale_mode == 16u) {
        const uint32_t col_base = sg_row * 32u + t * 2u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            float sc0 = sioq_trellis_scale(s_base, col_base + ni * 8u + 0u, rows, tr, tc, tc_cnt, scale_mode);
            float sc1 = sioq_trellis_scale(s_base, col_base + ni * 8u + 1u, rows, tr, tc, tc_cnt, scale_mode);
            if (scale_mult != 1.0f) {
                sc0 *= scale_mult;
                sc1 *= scale_mult;
            }
            acc[ni][0] = fmaf(tile_acc[ni][0], sc0 * xsc_lo, acc[ni][0]);
            acc[ni][1] = fmaf(tile_acc[ni][1], sc1 * xsc_lo, acc[ni][1]);
            acc[ni][2] = fmaf(tile_acc[ni][2], sc0 * xsc_hi, acc[ni][2]);
            acc[ni][3] = fmaf(tile_acc[ni][3], sc1 * xsc_hi, acc[ni][3]);
        }
    } else {
        float sc = __half2float(__ldg(s_base + (uint64_t)tr * tc_cnt + tc));
        if (scale_mult != 1.0f) sc *= scale_mult;
        const float slo = sc * xsc_lo;
        const float shi = sc * xsc_hi;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            acc[ni][0] = fmaf(tile_acc[ni][0], slo, acc[ni][0]);
            acc[ni][1] = fmaf(tile_acc[ni][1], slo, acc[ni][1]);
            acc[ni][2] = fmaf(tile_acc[ni][2], shi, acc[ni][2]);
            acc[ni][3] = fmaf(tile_acc[ni][3], shi, acc[ni][3]);
        }
    }
}
#endif

// Helper: load 128 BF16 elements (4 BF16s per lane as uint2) into float[128] within a single warp.
__device__ __forceinline__ void warp_load_bf16_128(
    const __nv_bfloat16* __restrict__ src,
    float (&dst)[128],
    uint32_t lane)
{
    const uint2 v = ld_u64_evict_last(reinterpret_cast<const uint2*>(src + lane * 4u));
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const float2 flo = __bfloat1622float2(lo);
    const float2 fhi = __bfloat1622float2(hi);
    dst[lane * 4u + 0u] = flo.x;
    dst[lane * 4u + 1u] = flo.y;
    dst[lane * 4u + 2u] = fhi.x;
    dst[lane * 4u + 3u] = fhi.y;
}

// Bit-exact 0-ULP warp-wide actq32 for 32 lanes holding 1 SwiGLU float each (sg_row*32 .. sg_row*32+31).
// Matches rel::actq_quad (release_moe.cuh:66) identically using the same fp8_exponent / e4m3_code / pow2 primitives.
__device__ __forceinline__ void warp_actq32_store(
    float v,
    uint8_t* __restrict__ codes_row,
    uint8_t* __restrict__ scales_row,
    uint32_t sg_row,
    uint32_t lane)
{
    int bad = isfinite(v) ? 0 : 1;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        bad |= __shfl_xor_sync(0xffffffffu, bad, o);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    if (bad) {
        codes_row[sg_row * 32u + lane] = 0x7fu;
        if (lane == 0u) scales_row[sg_row] = 0xffu;
        return;
    }
    const int e = rel::fp8_exponent(amax);
    const uint32_t c = rel::e4m3_code(fminf(fabsf(v) * rel::pow2(-e), 448.0f));
    codes_row[sg_row * 32u + lane] = (uint8_t)(c | (signbit(v) ? 0x80u : 0u));
    if (lane == 0u) scales_row[sg_row] = (uint8_t)(e + 127);
}

// Bit-exact 0-ULP quad actq32 epilogue for MMA warps (4 lanes per row holding 8 floats = exact 32-channel group).
__device__ __forceinline__ void mma_quad_actq32_store(
    const float (&acc_g)[4][4],
    const float (&acc_u)[4][4],
    int h,
    bool valid,
    uint32_t pair_idx,
    float wt,
    float limit,
    uint8_t* __restrict__ hq_codes,
    uint8_t* __restrict__ hq_scales,
    uint32_t inter,
    uint32_t sg_row,
    uint32_t t_lane)
{
    float v[8];
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        v[2u * ni + 0u] = valid ? ds_swiglu_weighted(acc_g[ni][2 * h + 0], acc_u[ni][2 * h + 0], limit, wt) : 0.0f;
        v[2u * ni + 1u] = valid ? ds_swiglu_weighted(acc_g[ni][2 * h + 1], acc_u[ni][2 * h + 1], limit, wt) : 0.0f;
    }
    uint8_t code[8];
    uint32_t scale;
    rel::actq_quad(v, code, scale);
    if (!valid) return;
    uint8_t* cdst = hq_codes + (uint64_t)pair_idx * inter + sg_row * 32u;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        cdst[ni * 8u + t_lane * 2u + 0u] = code[2u * ni + 0u];
        cdst[ni * 8u + t_lane * 2u + 1u] = code[2u * ni + 1u];
    }
    if (t_lane == 0u) {
        hq_scales[(uint64_t)pair_idx * (inter >> 5u) + sg_row] = (uint8_t)scale;
    }
}

}  // namespace sioq_cpt

// =========================================================================
// SINGLE-TOKEN DECODE GATEUP (n_rows == 1): 128 threads/CTA (4-way K split x 1 super-group)
// 4 KiB sh_lut12 + 2 KiB sh_x = 6 KiB smem -> all 432 CTAs (9/SM x 4 warps = 36 warps/SM) run in 1 wave!
// Grid: (inter / 32, min(nslots, max_pairs)), Block: 128.
// =========================================================================

extern "C" __global__ void __launch_bounds__(128, 7) tf_dsv41_sioq_cpt_gateup_dec1(SioqCptUp p) {
    const int nact = *p.nactive;
    const bool expert_minor = (p.meta_w1 != nullptr || p.meta_w3 != nullptr);
    const uint32_t ai = expert_minor ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = expert_minor ? blockIdx.y : blockIdx.x;
    if ((int)ai >= nact) return;
    const int slot = p.active[ai];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ int8_t sh_lut12[4096];
    union Dec1Smem {
        int8_t cpt64[64];
        float  x[4][1][128];
        struct {
            float g[4][32];
            float u[4][32];
        } epi;
    };
    alignas(16) __shared__ Dec1Smem sm;

    const uint32_t tid = threadIdx.x;
    const uint32_t k_part = tid >> 5u;  // 0..3
    const uint32_t lane = tid & 31u;
    if (p.cb_w1 == 2u) {
        sioq_cpt::init_lut12_fp8<128u>(reinterpret_cast<uint8_t*>(sh_lut12), reinterpret_cast<uint8_t*>(sm.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_i8<128u>(sh_lut12, sm.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t* w1_e;
    const __half* s1_e;
    uint32_t nw1;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_e, nw1);
    const uint32_t* w3_e;
    const __half* s3_e;
    uint32_t nw3;
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_e, nw3);
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t out_r = sg_row * 32u + lane;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu;
    const uint32_t sm_w3 = (p.scale_modes_packed >> 16u) & 0xFFFFu;

    for (int r0 = 0; r0 < count; ++r0) {
        const uint32_t pair_idx = (uint32_t)(first + r0);
        const uint32_t tok_idx = (uint32_t)(p.pair_tok[pair_idx] / (int)p.topk);
        float ag = 0.0f;
        float au = 0.0f;

        // Outer mat loop streams contiguously through W1 then W3 (DRAM row-buffer locality; x is 10 KiB in L2!)
#pragma unroll 1
        for (uint32_t mat = 0u; mat < 2u; ++mat) {
            const uint32_t* w_base = (mat == 0u) ? w1_e : w3_e;
            const __half* s_base = (mat == 0u) ? s1_e : s3_e;
            const uint32_t sm_cur = (mat == 0u) ? sm_w1 : sm_w3;
            const float smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
            const uint64_t sg_words = (mat == 0u) ? sg_words_1 : sg_words_3;
            const uint32_t nw = (mat == 0u) ? nw1 : nw3;
            const uint32_t sb = (mat == 0u) ? p.state_bits_w1 : p.state_bits_w3;
            const uint32_t cb = (mat == 0u) ? p.cb_w1 : p.cb_w3;
            float acc_m = 0.0f;

            for (uint32_t tc = k_part; tc < tc_cnt; tc += 4u) {
                sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)tok_idx * p.hidden + tc * 128u, sm.x[k_part][0], lane);
                __syncwarp();
                const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
                float sc = sioq_cpt::sioq_trellis_scale_dec(s_base, out_r, p.inter, tr, tc, tc_cnt, sm_cur);
                if (smult != 1.0f) sc *= smult;
                const float4 d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(
                    w_base + sg_idx * sg_words, sm.x[k_part], sh_lut12, nw, sb, cb, lane);
                acc_m = fmaf(d.x, sc, acc_m);
            }
            if (mat == 0u) ag = acc_m;
            else au = acc_m;
        }

        __syncthreads();
        sm.epi.g[k_part][lane] = ag;
        sm.epi.u[k_part][lane] = au;
        __syncthreads();

        if (k_part == 0u) {
            const uint32_t col = sg_row * 32u + lane;
            const float wt = p.wts[p.pair_tok[pair_idx]];
            const float gv = (sm.epi.g[0][lane] + sm.epi.g[1][lane]) + (sm.epi.g[2][lane] + sm.epi.g[3][lane]);
            const float uv = (sm.epi.u[0][lane] + sm.epi.u[1][lane]) + (sm.epi.u[2][lane] + sm.epi.u[3][lane]);
            const float val = sioq_cpt::ds_swiglu_weighted(gv, uv, p.limit, wt);
            if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr) {
                sioq_cpt::warp_actq32_store(
                    val,
                    p.hq_codes + (uint64_t)pair_idx * p.inter,
                    p.hq_scales + (uint64_t)pair_idx * (p.inter >> 5u),
                    sg_row,
                    lane);
            } else {
                p.act_out[(uint64_t)pair_idx * p.inter + col] = __float2bfloat16_rn(val);
            }
        }
        if (r0 + 1 < count) __syncthreads();
    }
}

// =========================================================================
// SINGLE-TOKEN DECODE DOWN (n_rows == 1): 128 threads/CTA (4-way K split x 1 super-group)
// 4 KiB sh_lut12 + 2 KiB sh_x = 6 KiB smem -> doubles K-reduction warp parallelism on single-stream decode.
// Grid: (hidden / 32, min(nslots, max_pairs)), Block: 128.
// =========================================================================

extern "C" __global__ void __launch_bounds__(128, 7) tf_dsv41_sioq_cpt_down_dec1(SioqCptDown p) {
    const int nact = *p.nactive;
    const bool expert_minor = (p.meta_w2 != nullptr);
    const uint32_t ai = expert_minor ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = expert_minor ? blockIdx.y : blockIdx.x;
    if ((int)ai >= nact) return;
    const int slot = p.active[ai];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ int8_t sh_lut12[4096];
    union Dec1DownSmem {
        int8_t cpt64[64];
        float  x[4][1][128];
        float  y[4][32];
    };
    alignas(16) __shared__ Dec1DownSmem sm;

    const uint32_t tid = threadIdx.x;
    const uint32_t k_part = tid >> 5u;  // 0..3
    const uint32_t lane = tid & 31u;
    if (p.cb == 2u) {
        sioq_cpt::init_lut12_fp8<128u>(reinterpret_cast<uint8_t*>(sh_lut12), reinterpret_cast<uint8_t*>(sm.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_i8<128u>(sh_lut12, sm.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t* w2_e;
    const __half* s2_e;
    uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_e, nw);
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    const uint32_t out_r = sg_row * 32u + lane;

    for (int r0 = 0; r0 < count; ++r0) {
        const uint32_t pair_idx = (uint32_t)(first + r0);
        float acc = 0.0f;

        for (uint32_t tc = k_part; tc < tc_cnt; tc += 4u) {
            sioq_cpt::warp_load_bf16_128(p.act + (uint64_t)pair_idx * p.inter + tc * 128u, sm.x[k_part][0], lane);
            __syncwarp();
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
            float sc2 = sioq_cpt::sioq_trellis_scale_dec(s2_e, out_r, p.hidden, tr, tc, tc_cnt, p.scale_mode);
            if (p.scale_mult_w2 != 1.0f) sc2 *= p.scale_mult_w2;
            const float4 d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(
                w2_e + sg_idx * sg_words, sm.x[k_part], sh_lut12, nw, p.state_bits, p.cb, lane);
            acc = fmaf(d.x, sc2, acc);
        }

        __syncthreads();
        sm.y[k_part][lane] = acc;
        __syncthreads();

        if (k_part == 0u) {
            const uint32_t col = sg_row * 32u + lane;
            const float val = (sm.y[0][lane] + sm.y[1][lane]) + (sm.y[2][lane] + sm.y[3][lane]);
            p.part[(uint64_t)pair_idx * p.hidden + col] = __float2bfloat16_rn(val);
        }
        if (r0 + 1 < count) __syncthreads();
    }
}

// =========================================================================
// DECODE KERNELS (64 threads/CTA: 2-way K split x 1 super-group = 32 output rows)
// Grid: (out_dim / 32, min(nslots, max_pairs)), Block: 64.
// =========================================================================

extern "C" __global__ void __launch_bounds__(64, 10) tf_dsv41_sioq_cpt_gateup_dec(SioqCptUp p) {
    const int nact = *p.nactive;
    const bool expert_minor = (p.meta_w1 != nullptr || p.meta_w3 != nullptr);
    const uint32_t ai = expert_minor ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = expert_minor ? blockIdx.y : blockIdx.x;
    if ((int)ai >= nact) return;
    const int slot = p.active[ai];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ int8_t sh_lut12[4096];
    union DecSmem {
        int8_t cpt64[64];
        float x[2][4][128];
        struct {
            float g[2][4][32];
            float u[2][4][32];
        } epi;
    };
    alignas(16) __shared__ DecSmem sm;

    const uint32_t tid = threadIdx.x;
    const uint32_t k_half = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (p.cb_w1 == 2u) {
        sioq_cpt::init_lut12_fp8<64u>(reinterpret_cast<uint8_t*>(sh_lut12), reinterpret_cast<uint8_t*>(sm.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_i8<64u>(sh_lut12, sm.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t* w1_e;
    const __half* s1_e;
    uint32_t nw1;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_e, nw1);
    const uint32_t* w3_e;
    const __half* s3_e;
    uint32_t nw3;
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_e, nw3);
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t out_r = sg_row * 32u + lane;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu;
    const uint32_t sm_w3 = (p.scale_modes_packed >> 16u) & 0xFFFFu;

    for (int r0 = 0; r0 < count; r0 += 4) {
        const uint32_t rn = (uint32_t)min(4, count - r0);
        const uint32_t r0_idx = (uint32_t)(p.pair_tok[first + r0 + 0] / (int)p.topk);
        const uint32_t r1_idx = (rn >= 2u) ? (uint32_t)(p.pair_tok[first + r0 + 1] / (int)p.topk) : r0_idx;
        const uint32_t r2_idx = (rn >= 3u) ? (uint32_t)(p.pair_tok[first + r0 + 2] / (int)p.topk) : r0_idx;
        const uint32_t r3_idx = (rn >= 4u) ? (uint32_t)(p.pair_tok[first + r0 + 3] / (int)p.topk) : r0_idx;

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

#pragma unroll 1
        for (uint32_t mat = 0u; mat < 2u; ++mat) {
            const uint32_t* w_base = (mat == 0u) ? w1_e : w3_e;
            const __half* s_base = (mat == 0u) ? s1_e : s3_e;
            const uint32_t sm_cur = (mat == 0u) ? sm_w1 : sm_w3;
            const float smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
            const uint64_t sg_words = (mat == 0u) ? sg_words_1 : sg_words_3;
            const uint32_t nw = (mat == 0u) ? nw1 : nw3;
            const uint32_t sb = (mat == 0u) ? p.state_bits_w1 : p.state_bits_w3;
            const uint32_t cb = (mat == 0u) ? p.cb_w1 : p.cb_w3;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            for (uint32_t tc = k_half; tc < tc_cnt; tc += 2u) {
                const uint32_t k_off = tc * 128u;
                sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)r0_idx * p.hidden + k_off, sm.x[k_half][0], lane);
                if (rn >= 2u) sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)r1_idx * p.hidden + k_off, sm.x[k_half][1], lane);
                if (rn >= 3u) sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)r2_idx * p.hidden + k_off, sm.x[k_half][2], lane);
                if (rn >= 4u) sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)r3_idx * p.hidden + k_off, sm.x[k_half][3], lane);
                __syncwarp();

                const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
                float sc = sioq_cpt::sioq_trellis_scale_dec(s_base, out_r, p.inter, tr, tc, tc_cnt, sm_cur);
                if (smult != 1.0f) sc *= smult;
                float4 d;
                if (rn == 1u) {
                    d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(w_base + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, sb, cb, lane);
                } else if (rn == 2u) {
                    d = sioq_cpt::trellis_ring128_dot_tile_rn<2u>(w_base + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, sb, cb, lane);
                } else {
                    d = sioq_cpt::trellis_ring128_dot_tile_rn<4u>(w_base + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, sb, cb, lane);
                }
                a0 = fmaf(d.x, sc, a0);
                if (rn >= 2u) a1 = fmaf(d.y, sc, a1);
                if (rn >= 3u) { a2 = fmaf(d.z, sc, a2); a3 = fmaf(d.w, sc, a3); }
            }
            if (mat == 0u) { ag0 = a0; ag1 = a1; ag2 = a2; ag3 = a3; }
            else           { au0 = a0; au1 = a1; au2 = a2; au3 = a3; }
        }

        __syncthreads();
        sm.epi.g[k_half][0][lane] = ag0; sm.epi.u[k_half][0][lane] = au0;
        if (rn >= 2u) { sm.epi.g[k_half][1][lane] = ag1; sm.epi.u[k_half][1][lane] = au1; }
        if (rn >= 3u) { sm.epi.g[k_half][2][lane] = ag2; sm.epi.u[k_half][2][lane] = au2; }
        if (rn >= 4u) { sm.epi.g[k_half][3][lane] = ag3; sm.epi.u[k_half][3][lane] = au3; }
        __syncthreads();

        if (k_half == 0u) {
            const uint32_t col = sg_row * 32u + lane;
            const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);
            for (uint32_t r = 0u; r < rn; ++r) {
                const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                const float wt = p.wts[p.pair_tok[pair_idx]];
                const float gv = sm.epi.g[0][r][lane] + sm.epi.g[1][r][lane];
                const float uv = sm.epi.u[0][r][lane] + sm.epi.u[1][r][lane];
                const float val = sioq_cpt::ds_swiglu_weighted(gv, uv, p.limit, wt);
                if (hot_w2) {
                    sioq_cpt::warp_actq32_store(
                        val,
                        p.hq_codes + (uint64_t)pair_idx * p.inter,
                        p.hq_scales + (uint64_t)pair_idx * (p.inter >> 5u),
                        sg_row,
                        lane);
                } else {
                    p.act_out[(uint64_t)pair_idx * p.inter + col] = __float2bfloat16_rn(val);
                }
            }
        }
        if (r0 + 4 < count) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(64, 12) tf_dsv41_sioq_cpt_down_dec(SioqCptDown p) {
    const int nact = *p.nactive;
    const bool expert_minor = (p.meta_w2 != nullptr);
    const uint32_t ai = expert_minor ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = expert_minor ? blockIdx.y : blockIdx.x;
    if ((int)ai >= nact) return;
    const int slot = p.active[ai];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ int8_t sh_lut12[4096];
    union DecSmem {
        int8_t cpt64[64];
        float x[2][4][128];
        float y[2][4][32];
    };
    alignas(16) __shared__ DecSmem sm;

    const uint32_t tid = threadIdx.x;
    const uint32_t k_half = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (p.cb == 2u) {
        sioq_cpt::init_lut12_fp8<64u>(reinterpret_cast<uint8_t*>(sh_lut12), reinterpret_cast<uint8_t*>(sm.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_i8<64u>(sh_lut12, sm.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t* w2_e;
    const __half* s2_e;
    uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_e, nw);
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    const uint32_t out_r = sg_row * 32u + lane;

    for (int r0 = 0; r0 < count; r0 += 4) {
        const uint32_t rn = (uint32_t)min(4, count - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (uint32_t tc = k_half; tc < tc_cnt; tc += 2u) {
            for (uint32_t r = 0u; r < rn; ++r) {
                const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                sioq_cpt::warp_load_bf16_128(p.act + (uint64_t)pair_idx * p.inter + tc * 128u, sm.x[k_half][r], lane);
            }
            __syncwarp();

            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
            float sc2 = sioq_cpt::sioq_trellis_scale_dec(s2_e, out_r, p.hidden, tr, tc, tc_cnt, p.scale_mode);
            if (p.scale_mult_w2 != 1.0f) sc2 *= p.scale_mult_w2;
            float4 d;
            if (rn == 1u) {
                d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(w2_e + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, p.state_bits, p.cb, lane);
            } else if (rn == 2u) {
                d = sioq_cpt::trellis_ring128_dot_tile_rn<2u>(w2_e + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, p.state_bits, p.cb, lane);
            } else {
                d = sioq_cpt::trellis_ring128_dot_tile_rn<4u>(w2_e + sg_idx * sg_words, sm.x[k_half], sh_lut12, nw, p.state_bits, p.cb, lane);
            }
            a0 = fmaf(d.x, sc2, a0);
            if (rn >= 2u) a1 = fmaf(d.y, sc2, a1);
            if (rn >= 3u) { a2 = fmaf(d.z, sc2, a2); a3 = fmaf(d.w, sc2, a3); }
        }

        __syncthreads();
        sm.y[k_half][0][lane] = a0;
        if (rn >= 2u) sm.y[k_half][1][lane] = a1;
        if (rn >= 3u) sm.y[k_half][2][lane] = a2;
        if (rn >= 4u) sm.y[k_half][3][lane] = a3;
        __syncthreads();

        if (k_half == 0u) {
            const uint32_t col = sg_row * 32u + lane;
            for (uint32_t r = 0u; r < rn; ++r) {
                const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                p.part[(uint64_t)pair_idx * p.hidden + col] =
                    __float2bfloat16_rn(sm.y[0][r][lane] + sm.y[1][r][lane]);
            }
        }
        if (r0 + 4 < count) __syncthreads();
    }
}

// =========================================================================
// PREFILL / BATCHED TENSOR CORE MMA KERNELS (sm_121a BF16 m16n8k16 -> FP32)
// Grid: (out_dim / 64, min(nslots, max_pairs)), Block: 256 (BM=64 x BN=64).
// 40 KiB smem -> 2 CTAs/SM, 0 bytes stack frame, 0 spills, 2 barriers/matrix!
// =========================================================================

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_gateup(SioqCptUp p) {
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint16_t sh_lut12_bf16[4096];  //  8 KiB
    union MmaX {
        int8_t cpt64[64];
        uint4  x[64][16];                                 // 16 KiB (swizzled c ^ (r & 7))
    };
    alignas(16) __shared__ MmaX sm_x;
    alignas(16) __shared__ uint4 sh_w[4][2][32][4];       // 16 KiB (swizzled chunk ^ ((row >> 1) & 3))

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;   // 0..3 (each covers 16 token rows -> BM=64)
    const uint32_t r_sg = warp & 1u;      // 0..1 (each covers 32 output rows -> BN=64)

    if (p.cb_w1 == 2u) {
        sioq_cpt::init_lut12_bf16_fp8<256u>(sh_lut12_bf16, reinterpret_cast<uint8_t*>(sm_x.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_bf16<256u>(sh_lut12_bf16, sm_x.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = blockIdx.x >> 1u;
    const uint32_t sg_row = blockIdx.x * 2u + r_sg;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t* w1_e;
    const __half* s1_base;
    uint32_t nw1;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_base, nw1);
    const uint32_t* w3_e;
    const __half* s3_base;
    uint32_t nw3;
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_base, nw3);
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu;
    const uint32_t sm_w3 = (p.scale_modes_packed >> 16u) & 0xFFFFu;

    const uint32_t ld_r0 = tid >> 4u;  // 0..15
    const uint32_t ld_c  = tid & 15u;  // 0..15 (16 uint4s = 128 BF16s)

    for (int r0 = 0; r0 < count; r0 += 64) {
        const uint32_t rn = (uint32_t)min(64, count - r0);

        uint32_t tok_idx[4];
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t r = ld_r0 + it * 16u;
            tok_idx[it] = (r < rn) ? (uint32_t)(p.pair_tok[first + r0 + (int)r] / (int)p.topk) : 0xFFFFFFFFu;
        }

        float acc_g[4][4];
        float acc_u[4][4];
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                acc_g[ni][c] = 0.0f;
                acc_u[ni][c] = 0.0f;
            }

        for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t r = ld_r0 + it * 16u;
                const uint32_t swz_c = ld_c ^ (r & 7u);
                if (tok_idx[it] != 0xFFFFFFFFu) {
                    sm_x.x[r][swz_c] = __ldg(reinterpret_cast<const uint4*>(
                        p.x + (uint64_t)tok_idx[it] * p.hidden + tc * 128u + ld_c * 8u));
                } else {
                    sm_x.x[r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            // W1: Phase 1 dequant (syncs BOTH sm_x and sh_w!), Phase 2 pure MMA
            sioq_cpt::dequant_tile_to_shw(
                w1_e + sg_idx * sg_words_1, sh_lut12_bf16, sh_w,
                nw1, p.state_bits_w1, p.cb_w1, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s1_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w1, p.scale_mult_w1, acc_g);
            __syncthreads();

            // W3: Phase 1 dequant, Phase 2 pure MMA
            sioq_cpt::dequant_tile_to_shw(
                w3_e + sg_idx * sg_words_3, sh_lut12_bf16, sh_w,
                nw3, p.state_bits_w3, p.cb_w3, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s3_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w3, p.scale_mult_w3, acc_u);
            __syncthreads();
        }

        // Direct register-to-global SwiGLU * route_weight epilogue (zero epilogue smem!).
        const uint32_t g_lane = lane >> 2u;
        const uint32_t t_lane = lane & 3u;
        const uint32_t row_lo = warp_m * 16u + g_lane;
        const uint32_t row_hi = row_lo + 8u;
        const uint32_t col_base = sg_row * 32u + t_lane * 2u;
        const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

        if (hot_w2) {
            const bool v_lo = row_lo < rn;
            const uint32_t pair_lo = v_lo ? (uint32_t)(first + r0 + (int)row_lo) : 0u;
            const float wt_lo = v_lo ? p.wts[p.pair_tok[pair_lo]] : 0.0f;
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 0, v_lo, pair_lo, wt_lo, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, t_lane);

            const bool v_hi = row_hi < rn;
            const uint32_t pair_hi = v_hi ? (uint32_t)(first + r0 + (int)row_hi) : 0u;
            const float wt_hi = v_hi ? p.wts[p.pair_tok[pair_hi]] : 0.0f;
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 1, v_hi, pair_hi, wt_hi, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, t_lane);
        } else {
            if (row_lo < rn) {
                const uint32_t pair_lo = (uint32_t)(first + r0 + (int)row_lo);
                const float wt_lo = p.wts[p.pair_tok[pair_lo]];
                __nv_bfloat16* dst_lo = p.act_out + (uint64_t)pair_lo * p.inter + col_base;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const float v0 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][0], acc_u[ni][0], p.limit, wt_lo);
                    const float v1 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][1], acc_u[ni][1], p.limit, wt_lo);
                    *reinterpret_cast<__nv_bfloat162*>(dst_lo + ni * 8u) = __floats2bfloat162_rn(v0, v1);
                }
            }
            if (row_hi < rn) {
                const uint32_t pair_hi = (uint32_t)(first + r0 + (int)row_hi);
                const float wt_hi = p.wts[p.pair_tok[pair_hi]];
                __nv_bfloat16* dst_hi = p.act_out + (uint64_t)pair_hi * p.inter + col_base;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const float v2 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][2], acc_u[ni][2], p.limit, wt_hi);
                    const float v3 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][3], acc_u[ni][3], p.limit, wt_hi);
                    *reinterpret_cast<__nv_bfloat162*>(dst_hi + ni * 8u) = __floats2bfloat162_rn(v2, v3);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_down(SioqCptDown p) {
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint16_t sh_lut12_bf16[4096];  //  8 KiB
    union MmaX {
        int8_t cpt64[64];
        uint4  x[64][16];                                 // 16 KiB
    };
    alignas(16) __shared__ MmaX sm_x;
    alignas(16) __shared__ uint4 sh_w[4][2][32][4];       // 16 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;   // 0..3
    const uint32_t r_sg = warp & 1u;      // 0..1

    if (p.cb == 2u) {
        sioq_cpt::init_lut12_bf16_fp8<256u>(sh_lut12_bf16, reinterpret_cast<uint8_t*>(sm_x.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_bf16<256u>(sh_lut12_bf16, sm_x.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tr = blockIdx.x >> 1u;
    const uint32_t sg_row = blockIdx.x * 2u + r_sg;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t* w2_e;
    const __half* s2_base;
    uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_base, nw);
    const uint64_t sg_words = (uint64_t)nw * 32ull;

    const uint32_t ld_r0 = tid >> 4u;
    const uint32_t ld_c  = tid & 15u;

    for (int r0 = 0; r0 < count; r0 += 64) {
        const uint32_t rn = (uint32_t)min(64, count - r0);

        float acc[4][4];
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) acc[ni][c] = 0.0f;

        for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t r = ld_r0 + it * 16u;
                const uint32_t swz_c = ld_c ^ (r & 7u);
                if (r < rn) {
                    const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                    sm_x.x[r][swz_c] = __ldg(reinterpret_cast<const uint4*>(
                        p.act + (uint64_t)pair_idx * p.inter + tc * 128u + ld_c * 8u));
                } else {
                    sm_x.x[r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            sioq_cpt::dequant_tile_to_shw(
                w2_e + sg_idx * sg_words, sh_lut12_bf16, sh_w,
                nw, p.state_bits, p.cb, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s2_base, p.hidden, sg_row, tr, tc, tc_cnt, p.scale_mode, p.scale_mult_w2, acc);
            __syncthreads();
        }

        const uint32_t g_lane = lane >> 2u;
        const uint32_t t_lane = lane & 3u;
        const uint32_t row_lo = warp_m * 16u + g_lane;
        const uint32_t row_hi = row_lo + 8u;
        const uint32_t col_base = sg_row * 32u + t_lane * 2u;

        if (row_lo < rn) {
            const uint32_t pair_lo = (uint32_t)(first + r0 + (int)row_lo);
            __nv_bfloat16* dst_lo = p.part + (uint64_t)pair_lo * p.hidden + col_base;
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                *reinterpret_cast<__nv_bfloat162*>(dst_lo + ni * 8u) =
                    __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
            }
        }
        if (row_hi < rn) {
            const uint32_t pair_hi = (uint32_t)(first + r0 + (int)row_hi);
            __nv_bfloat16* dst_hi = p.part + (uint64_t)pair_hi * p.hidden + col_base;
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                *reinterpret_cast<__nv_bfloat162*>(dst_hi + ni * 8u) =
                    __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
            }
        }
    }
}

// =========================================================================
// S-R3-1 (TF_DS_CPT_PF_CTA=1): PERSISTENT 1-D (cold_slot, rtile_BM64, bx_BN64)
// CTA-TILED PREFILL / BATCHED TENSOR CORE MMA KERNELS
// Grid: min(total_tiles_upper, 96) (2 CTAs/SM x 48 SMs on GB10), Block: 256 (BM=64 x BN=64), 40 KiB smem.
// Builds sh_lut12_bf16[4096] once per persistent CTA (<= 96x/layer) and strides tile_idx += gridDim.x
// across all active cold (slot, rtile_BM64, bx_BN64) tiles instead of serializing r0 per expert.
// Exact same Phase 1 + Phase 2 + epilogue -> 0-byte bit-identical to cpt_gateup/down!
// =========================================================================

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_gateup_cta(SioqCptUp p) {
    const int nact = *p.nactive;
    if (nact <= 0) return;
    const uint32_t grid_x_cols = p.inter >> 6u;  // inter / 64 (BN=64)
    if (grid_x_cols == 0u) return;

    // Uniform pre-scan: excess CTAs with blockIdx.x >= total_cold_tiles exit before LUT init.
    uint32_t base = 0u;
    int ai_start = 0;
    uint32_t tile_idx = blockIdx.x;
    for (; ai_start < nact; ++ai_start) {
        const int slot = p.active[ai_start];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) continue;
        const int count = p.offs[slot + 1] - p.offs[slot];
        if (count <= 0) continue;
        const uint32_t r_tiles = (uint32_t)((count + 63) >> 6);
        const uint32_t end = base + r_tiles * grid_x_cols;
        if (tile_idx < end) break;
        base = end;
    }
    if (ai_start >= nact) return;

    alignas(16) __shared__ uint16_t sh_lut12_bf16[4096];  //  8 KiB
    union MmaX {
        int8_t cpt64[64];
        uint4  x[64][16];                                 // 16 KiB (swizzled c ^ (r & 7))
    };
    alignas(16) __shared__ MmaX sm_x;
    alignas(16) __shared__ uint4 sh_w[4][2][32][4];       // 16 KiB (swizzled chunk ^ ((row >> 1) & 3))

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;   // 0..3 (each covers 16 token rows -> BM=64)
    const uint32_t r_sg = warp & 1u;      // 0..1 (each covers 32 output rows -> BN=64)

    if (p.cb_w1 == 2u) {
        sioq_cpt::init_lut12_bf16_fp8<256u>(sh_lut12_bf16, reinterpret_cast<uint8_t*>(sm_x.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_bf16<256u>(sh_lut12_bf16, sm_x.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu;
    const uint32_t sm_w3 = (p.scale_modes_packed >> 16u) & 0xFFFFu;

    const uint32_t ld_r0 = tid >> 4u;  // 0..15
    const uint32_t ld_c  = tid & 15u;  // 0..15 (16 uint4s = 128 BF16s)

    for (int ai = ai_start; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) continue;

        const int first = p.offs[slot];
        const int count = p.offs[slot + 1] - first;
        if (count <= 0) continue;

        const uint32_t r_tiles = (uint32_t)((count + 63) >> 6);
        const uint32_t slot_tiles = r_tiles * grid_x_cols;
        const uint32_t end = base + slot_tiles;
        if (tile_idx >= end) {
            base = end;
            continue;
        }

        const uint32_t* w1_e;
        const __half* s1_base;
        uint32_t nw1;
        sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_base, nw1);
        const uint32_t* w3_e;
        const __half* s3_base;
        uint32_t nw3;
        sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_base, nw3);
        const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
        const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
        const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

        while (tile_idx < end) {
            const uint32_t loc = tile_idx - base;
            const uint32_t rtile = loc / grid_x_cols;
            const uint32_t bx = loc % grid_x_cols;
            const int r0 = (int)(rtile << 6u);
            const uint32_t rn = (uint32_t)min(64, count - r0);
            const uint32_t tr = bx >> 1u;
            const uint32_t sg_row = bx * 2u + r_sg;

            uint32_t tok_idx[4];
#pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t r = ld_r0 + it * 16u;
                tok_idx[it] = (r < rn) ? (uint32_t)(p.pair_tok[first + r0 + (int)r] / (int)p.topk) : 0xFFFFFFFFu;
            }

            float acc_g[4][4];
            float acc_u[4][4];
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    acc_g[ni][c] = 0.0f;
                    acc_u[ni][c] = 0.0f;
                }

            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    const uint32_t r = ld_r0 + it * 16u;
                    const uint32_t swz_c = ld_c ^ (r & 7u);
                    if (tok_idx[it] != 0xFFFFFFFFu) {
                        sm_x.x[r][swz_c] = __ldg(reinterpret_cast<const uint4*>(
                            p.x + (uint64_t)tok_idx[it] * p.hidden + tc * 128u + ld_c * 8u));
                    } else {
                        sm_x.x[r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }

                // W1: Phase 1 dequant (syncs BOTH sm_x and sh_w!), Phase 2 pure MMA
                sioq_cpt::dequant_tile_to_shw(
                    w1_e + sg_idx * sg_words_1, sh_lut12_bf16, sh_w,
                    nw1, p.state_bits_w1, p.cb_w1, warp_m, r_sg, lane);
                __syncthreads();
                sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s1_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w1, p.scale_mult_w1, acc_g);
                __syncthreads();

                // W3: Phase 1 dequant, Phase 2 pure MMA
                sioq_cpt::dequant_tile_to_shw(
                    w3_e + sg_idx * sg_words_3, sh_lut12_bf16, sh_w,
                    nw3, p.state_bits_w3, p.cb_w3, warp_m, r_sg, lane);
                __syncthreads();
                sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s3_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w3, p.scale_mult_w3, acc_u);
                __syncthreads();
            }

            // Direct register-to-global SwiGLU * route_weight epilogue (zero epilogue smem!).
            const uint32_t g_lane = lane >> 2u;
            const uint32_t t_lane = lane & 3u;
            const uint32_t row_lo = warp_m * 16u + g_lane;
            const uint32_t row_hi = row_lo + 8u;
            const uint32_t col_base = sg_row * 32u + t_lane * 2u;

            if (hot_w2) {
                const bool v_lo = row_lo < rn;
                const uint32_t pair_lo = v_lo ? (uint32_t)(first + r0 + (int)row_lo) : 0u;
                const float wt_lo = v_lo ? p.wts[p.pair_tok[pair_lo]] : 0.0f;
                sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 0, v_lo, pair_lo, wt_lo, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, t_lane);

                const bool v_hi = row_hi < rn;
                const uint32_t pair_hi = v_hi ? (uint32_t)(first + r0 + (int)row_hi) : 0u;
                const float wt_hi = v_hi ? p.wts[p.pair_tok[pair_hi]] : 0.0f;
                sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 1, v_hi, pair_hi, wt_hi, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, t_lane);
            } else {
                if (row_lo < rn) {
                    const uint32_t pair_lo = (uint32_t)(first + r0 + (int)row_lo);
                    const float wt_lo = p.wts[p.pair_tok[pair_lo]];
                    __nv_bfloat16* dst_lo = p.act_out + (uint64_t)pair_lo * p.inter + col_base;
#pragma unroll
                    for (uint32_t ni = 0u; ni < 4u; ++ni) {
                        const float v0 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][0], acc_u[ni][0], p.limit, wt_lo);
                        const float v1 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][1], acc_u[ni][1], p.limit, wt_lo);
                        *reinterpret_cast<__nv_bfloat162*>(dst_lo + ni * 8u) = __floats2bfloat162_rn(v0, v1);
                    }
                }
                if (row_hi < rn) {
                    const uint32_t pair_hi = (uint32_t)(first + r0 + (int)row_hi);
                    const float wt_hi = p.wts[p.pair_tok[pair_hi]];
                    __nv_bfloat16* dst_hi = p.act_out + (uint64_t)pair_hi * p.inter + col_base;
#pragma unroll
                    for (uint32_t ni = 0u; ni < 4u; ++ni) {
                        const float v2 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][2], acc_u[ni][2], p.limit, wt_hi);
                        const float v3 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][3], acc_u[ni][3], p.limit, wt_hi);
                        *reinterpret_cast<__nv_bfloat162*>(dst_hi + ni * 8u) = __floats2bfloat162_rn(v2, v3);
                    }
                }
            }
            tile_idx += gridDim.x;
        }
        base = end;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_down_cta(SioqCptDown p) {
    const int nact = *p.nactive;
    if (nact <= 0) return;
    const uint32_t grid_x_cols = p.hidden >> 6u;  // hidden / 64 (BN=64)
    if (grid_x_cols == 0u) return;

    // Uniform pre-scan: excess CTAs with blockIdx.x >= total_cold_tiles exit before LUT init.
    uint32_t base = 0u;
    int ai_start = 0;
    uint32_t tile_idx = blockIdx.x;
    for (; ai_start < nact; ++ai_start) {
        const int slot = p.active[ai_start];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) continue;
        const int count = p.offs[slot + 1] - p.offs[slot];
        if (count <= 0) continue;
        const uint32_t r_tiles = (uint32_t)((count + 63) >> 6);
        const uint32_t end = base + r_tiles * grid_x_cols;
        if (tile_idx < end) break;
        base = end;
    }
    if (ai_start >= nact) return;

    alignas(16) __shared__ uint16_t sh_lut12_bf16[4096];  //  8 KiB
    union MmaX {
        int8_t cpt64[64];
        uint4  x[64][16];                                 // 16 KiB
    };
    alignas(16) __shared__ MmaX sm_x;
    alignas(16) __shared__ uint4 sh_w[4][2][32][4];       // 16 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;   // 0..3
    const uint32_t r_sg = warp & 1u;      // 0..1

    if (p.cb == 2u) {
        sioq_cpt::init_lut12_bf16_fp8<256u>(sh_lut12_bf16, reinterpret_cast<uint8_t*>(sm_x.cpt64), tid);
    } else {
        sioq_cpt::init_lut12_bf16<256u>(sh_lut12_bf16, sm_x.cpt64, tid);
    }
    __syncthreads();

    const uint32_t tc_cnt = p.inter >> 7u;

    const uint32_t ld_r0 = tid >> 4u;
    const uint32_t ld_c  = tid & 15u;

    for (int ai = ai_start; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) continue;

        const int first = p.offs[slot];
        const int count = p.offs[slot + 1] - first;
        if (count <= 0) continue;

        const uint32_t r_tiles = (uint32_t)((count + 63) >> 6);
        const uint32_t slot_tiles = r_tiles * grid_x_cols;
        const uint32_t end = base + slot_tiles;
        if (tile_idx >= end) {
            base = end;
            continue;
        }

        const uint32_t* w2_e;
        const __half* s2_base;
        uint32_t nw;
        sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_base, nw);
        const uint64_t sg_words = (uint64_t)nw * 32ull;

        while (tile_idx < end) {
            const uint32_t loc = tile_idx - base;
            const uint32_t rtile = loc / grid_x_cols;
            const uint32_t bx = loc % grid_x_cols;
            const int r0 = (int)(rtile << 6u);
            const uint32_t rn = (uint32_t)min(64, count - r0);
            const uint32_t tr = bx >> 1u;
            const uint32_t sg_row = bx * 2u + r_sg;

            float acc[4][4];
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) acc[ni][c] = 0.0f;

            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    const uint32_t r = ld_r0 + it * 16u;
                    const uint32_t swz_c = ld_c ^ (r & 7u);
                    if (r < rn) {
                        const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                        sm_x.x[r][swz_c] = __ldg(reinterpret_cast<const uint4*>(
                            p.act + (uint64_t)pair_idx * p.inter + tc * 128u + ld_c * 8u));
                    } else {
                        sm_x.x[r][swz_c] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }

                sioq_cpt::dequant_tile_to_shw(
                    w2_e + sg_idx * sg_words, sh_lut12_bf16, sh_w,
                    nw, p.state_bits, p.cb, warp_m, r_sg, lane);
                __syncthreads();
                sioq_cpt::mma_full_k128_and_scale_row(sm_x.x, sh_w, warp_m, r_sg, lane, rn, s2_base, p.hidden, sg_row, tr, tc, tc_cnt, p.scale_mode, p.scale_mult_w2, acc);
                __syncthreads();
            }

            const uint32_t g_lane = lane >> 2u;
            const uint32_t t_lane = lane & 3u;
            const uint32_t row_lo = warp_m * 16u + g_lane;
            const uint32_t row_hi = row_lo + 8u;
            const uint32_t col_base = sg_row * 32u + t_lane * 2u;

            if (row_lo < rn) {
                const uint32_t pair_lo = (uint32_t)(first + r0 + (int)row_lo);
                __nv_bfloat16* dst_lo = p.part + (uint64_t)pair_lo * p.hidden + col_base;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    *reinterpret_cast<__nv_bfloat162*>(dst_lo + ni * 8u) =
                        __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
                }
            }
            if (row_hi < rn) {
                const uint32_t pair_hi = (uint32_t)(first + r0 + (int)row_hi);
                __nv_bfloat16* dst_hi = p.part + (uint64_t)pair_hi * p.hidden + col_base;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    *reinterpret_cast<__nv_bfloat162*>(dst_hi + ni * 8u) =
                        __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
                }
            }
            tile_idx += gridDim.x;
        }
        base = end;
    }
}

// =========================================================================
// DEDICATED CPT-FP8 (cb == 2, state_bits == 12) PREFILL FP8 TENSOR CORE KERNELS
// 22.25 KiB static smem (4 KiB LUT + 9.25 KiB X + 9.0 KiB W) -> 3-4 CTAs/SM on sm_121a!
// =========================================================================

extern "C" __global__ void __launch_bounds__(256, 3) tf_dsv41_sioq_cpt_gateup_fp8(SioqCptUp p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint8_t sh_lut12_fp8[4096];    // 4,096 B
    union Fp8X {
        uint8_t cpt64[64];
        struct {
            uint8_t x[64][144];                           // 9,216 B
            float   xsc[64];                              //   256 B
        } fp8;
    };
    alignas(16) __shared__ Fp8X sm_x;
    alignas(16) __shared__ uint8_t sh_w_fp8[2][32][144];  // 9,216 B (total 22,784 B = 22.25 KiB!)

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;
    const uint32_t r_sg = warp & 1u;

    sioq_cpt::init_lut12_fp8<256u>(sh_lut12_fp8, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tr = blockIdx.x >> 1u;
    const uint32_t sg_row = blockIdx.x * 2u + r_sg;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t* w1_e;
    const __half* s1_base;
    uint32_t nw1;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_base, nw1);
    const uint32_t* w3_e;
    const __half* s3_base;
    uint32_t nw3;
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_base, nw3);
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu;
    const uint32_t sm_w3 = (p.scale_modes_packed >> 16u) & 0xFFFFu;

    for (int r0 = 0; r0 < count; r0 += 64) {
        const uint32_t rn = (uint32_t)min(64, count - r0);

        float acc_g[4][4];
        float acc_u[4][4];
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                acc_g[ni][c] = 0.0f;
                acc_u[ni][c] = 0.0f;
            }

        for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t r = warp * 8u + it;
                if (r < rn) {
                    const uint32_t ti = (uint32_t)(p.pair_tok[first + r0 + (int)r] / (int)p.topk);
                    sioq_cpt::warp_quant_bf16_128_to_fp8(
                        p.x + (uint64_t)ti * p.hidden + tc * 128u, sm_x.fp8.x[r], &sm_x.fp8.xsc[r], lane);
                } else {
                    *reinterpret_cast<uint32_t*>(&sm_x.fp8.x[r][lane * 4u]) = 0u;
                    if (lane == 0u) sm_x.fp8.xsc[r] = 0.0f;
                }
            }
            sioq_cpt::dequant_tile_to_shw_fp8(w1_e + sg_idx * sg_words_1, sh_lut12_fp8, sh_w_fp8, nw1, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_fp8_and_scale_row(sm_x.fp8.x, sm_x.fp8.xsc, sh_w_fp8, warp_m, r_sg, lane, rn, s1_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w1, p.scale_mult_w1, acc_g);
            __syncthreads();

            sioq_cpt::dequant_tile_to_shw_fp8(w3_e + sg_idx * sg_words_3, sh_lut12_fp8, sh_w_fp8, nw3, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_fp8_and_scale_row(sm_x.fp8.x, sm_x.fp8.xsc, sh_w_fp8, warp_m, r_sg, lane, rn, s3_base, p.inter, sg_row, tr, tc, tc_cnt, sm_w3, p.scale_mult_w3, acc_u);
            __syncthreads();
        }

        const uint32_t g_lane = lane >> 2u;
        const uint32_t t_lane = lane & 3u;
        const uint32_t row_lo = warp_m * 16u + g_lane;
        const uint32_t row_hi = row_lo + 8u;
        const uint32_t col_base = sg_row * 32u + t_lane * 2u;
        const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

        if (hot_w2) {
            const bool v_lo = row_lo < rn;
            const uint32_t pair_lo = v_lo ? (uint32_t)(first + r0 + (int)row_lo) : 0u;
            const float wt_lo = v_lo ? p.wts[p.pair_tok[pair_lo]] : 0.0f;
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 0, v_lo, pair_lo, wt_lo, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, t_lane);

            const bool v_hi = row_hi < rn;
            const uint32_t pair_hi = v_hi ? (uint32_t)(first + r0 + (int)row_hi) : 0u;
            const float wt_hi = v_hi ? p.wts[p.pair_tok[pair_hi]] : 0.0f;
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 1, v_hi, pair_hi, wt_hi, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, t_lane);
        } else {
            if (row_lo < rn) {
                const uint32_t pair_lo = (uint32_t)(first + r0 + (int)row_lo);
                const float wt_lo = p.wts[p.pair_tok[pair_lo]];
                __nv_bfloat16* dst_lo = p.act_out + (uint64_t)pair_lo * p.inter + col_base;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const float v0 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][0], acc_u[ni][0], p.limit, wt_lo);
                    const float v1 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][1], acc_u[ni][1], p.limit, wt_lo);
                    *reinterpret_cast<__nv_bfloat162*>(dst_lo + ni * 8u) = __floats2bfloat162_rn(v0, v1);
                }
            }
            if (row_hi < rn) {
                const uint32_t pair_hi = (uint32_t)(first + r0 + (int)row_hi);
                const float wt_hi = p.wts[p.pair_tok[pair_hi]];
                __nv_bfloat16* dst_hi = p.act_out + (uint64_t)pair_hi * p.inter + col_base;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    const float v2 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][2], acc_u[ni][2], p.limit, wt_hi);
                    const float v3 = sioq_cpt::ds_swiglu_weighted(acc_g[ni][3], acc_u[ni][3], p.limit, wt_hi);
                    *reinterpret_cast<__nv_bfloat162*>(dst_hi + ni * 8u) = __floats2bfloat162_rn(v2, v3);
                }
            }
        }
    }
#else
    (void)p;
#endif
}

extern "C" __global__ void __launch_bounds__(256, 4) tf_dsv41_sioq_cpt_down_fp8(SioqCptDown p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) return;

    const int first = p.offs[slot];
    const int count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint8_t sh_lut12_fp8[4096];    // 4,096 B
    union Fp8X {
        uint8_t cpt64[64];
        struct {
            uint8_t x[64][144];                           // 9,216 B
            float   xsc[64];                              //   256 B
        } fp8;
    };
    alignas(16) __shared__ Fp8X sm_x;
    alignas(16) __shared__ uint8_t sh_w_fp8[2][32][144];  // 9,216 B (total 22,784 B = 22.25 KiB!)

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;
    const uint32_t r_sg = warp & 1u;

    sioq_cpt::init_lut12_fp8<256u>(sh_lut12_fp8, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tr = blockIdx.x >> 1u;
    const uint32_t sg_row = blockIdx.x * 2u + r_sg;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t* w2_e;
    const __half* s2_base;
    uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_base, nw);
    const uint64_t sg_words = (uint64_t)nw * 32ull;

    for (int r0 = 0; r0 < count; r0 += 64) {
        const uint32_t rn = (uint32_t)min(64, count - r0);

        float acc[4][4];
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni)
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) acc[ni][c] = 0.0f;

        for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
#pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t r = warp * 8u + it;
                if (r < rn) {
                    const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                    sioq_cpt::warp_quant_bf16_128_to_fp8(
                        p.act + (uint64_t)pair_idx * p.inter + tc * 128u, sm_x.fp8.x[r], &sm_x.fp8.xsc[r], lane);
                } else {
                    *reinterpret_cast<uint32_t*>(&sm_x.fp8.x[r][lane * 4u]) = 0u;
                    if (lane == 0u) sm_x.fp8.xsc[r] = 0.0f;
                }
            }
            sioq_cpt::dequant_tile_to_shw_fp8(w2_e + sg_idx * sg_words, sh_lut12_fp8, sh_w_fp8, nw, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_fp8_and_scale_row(sm_x.fp8.x, sm_x.fp8.xsc, sh_w_fp8, warp_m, r_sg, lane, rn, s2_base, p.hidden, sg_row, tr, tc, tc_cnt, p.scale_mode, p.scale_mult_w2, acc);
            __syncthreads();
        }

        const uint32_t g_lane = lane >> 2u;
        const uint32_t t_lane = lane & 3u;
        const uint32_t row_lo = warp_m * 16u + g_lane;
        const uint32_t row_hi = row_lo + 8u;
        const uint32_t col_base = sg_row * 32u + t_lane * 2u;

        if (row_lo < rn) {
            const uint32_t pair_lo = (uint32_t)(first + r0 + (int)row_lo);
            __nv_bfloat16* dst_lo = p.part + (uint64_t)pair_lo * p.hidden + col_base;
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                *reinterpret_cast<__nv_bfloat162*>(dst_lo + ni * 8u) =
                    __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
            }
        }
        if (row_hi < rn) {
            const uint32_t pair_hi = (uint32_t)(first + r0 + (int)row_hi);
            __nv_bfloat16* dst_hi = p.part + (uint64_t)pair_hi * p.hidden + col_base;
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                *reinterpret_cast<__nv_bfloat162*>(dst_hi + ni * 8u) =
                    __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
            }
        }
    }
#else
    (void)p;
#endif
}

// =========================================================================
// sm_121a High-Throughput CPT-FP8 (cb=2, state_bits=12) Prefill & Decode Kernels
// All kernels verified 0 bytes stack frame / 0 B spills via ptxas -v on sm_121a:
//   - tf_dsv41_sioq_cpt_gateup_fp8_cta: BM=64 x BN=64, 256 thr, 3 CTAs/SM (29,232 B SMEM, 80 regs)
//   - tf_dsv41_sioq_cpt_down_fp8_cta:   BM=64 x BN=128, 256 thr, 2 CTAs/SM (45,344 B SMEM, 126 regs)
//   - tf_dsv41_sioq_cpt_gateup_dec1_fp8: M=1, 128 thr, 4-way K-split, 6 CTAs/SM (10,240 B SMEM, 78 regs)
//   - tf_dsv41_sioq_cpt_gateup_dec_fp8:  M=2..win, 64 thr, 2-way K-split, 12 CTAs/SM (6,144 B SMEM, 79 regs)
//   - tf_dsv41_sioq_cpt_down_dec_fp8:    M=1..win, 64 thr, 2-way K-split, 12 CTAs/SM (6,144 B SMEM, 78 regs)
// =========================================================================
namespace sioq_cpt_fp8_tc {

__device__ __forceinline__ void cp16_evict(void* dst, const void* src, bool pred, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n = pred ? 16 : 0;
    uint64_t d64;
    asm volatile("cvta.to.shared.u64 %0, %1;\n" : "=l"(d64) : "l"(dst));
    const uint32_t d = static_cast<uint32_t>(d64);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(d), "l"(src), "r"(n), "l"(pol));
#else
    (void)pol;
    *reinterpret_cast<uint4*>(dst) = pred ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <uint32_t NW>
__device__ __forceinline__ uint32_t read_sg_word_smem_ct(const uint32_t* __restrict__ sh_sg, uint32_t lane, uint32_t wi) {
    constexpr uint32_t Q4 = NW & ~3u;
    if (wi < Q4) return sh_sg[((wi >> 2u) << 7u) + lane * 4u + (wi & 3u)];
    constexpr uint32_t Q2 = NW & ~1u;
    if (wi < Q2) return sh_sg[(Q4 << 5u) + lane * 2u + (wi & 1u)];
    return sh_sg[(Q2 << 5u) + lane];
}

// 4-way K-quarter dequant (8 groups/warp) for GateUp 64x64 (4 warp_m x 2 r_sg).
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_k32_q4_fp8(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ sh_lut, uint32_t* __restrict__ dst_row32, uint32_t lane)
{
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const uint32_t swz = ((lane & 7u) << 2u) ^ (lane >> 3u);
    constexpr uint32_t FIRST_WI = (TOTAL_BITS - (G0 * STEP4 + P0)) >> 5u;
    uint32_t cur_wi = FIRST_WI;
    uint32_t w_lo = read_sg_word_smem_ct<NW>(sh_sg, lane, FIRST_WI);
    uint32_t w_hi = read_sg_word_smem_ct<NW>(sh_sg, lane, (FIRST_WI + 1u < NW) ? (FIRST_WI + 1u) : 0u);
#pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        uint32_t base_eb = (G0 + g) * STEP4;
        uint32_t pack4 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u, bo = bp & 31u;
            if (wi != cur_wi) { w_hi = w_lo; cur_wi = wi; w_lo = read_sg_word_smem_ct<NW>(sh_sg, lane, wi); }
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w_lo, w_hi, bo) : (w_lo >> bo);
            pack4 |= (uint32_t)sh_lut[val & 0x0FFFu] << (j * 8u);
        }
        dst_row32[(G0 + g) ^ swz] = pack4;
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ void dequant_sg_fp8_q4_nw(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ lut, uint32_t* __restrict__ dst, uint32_t q, uint32_t lane)
{
    if      (q == 0u) dequant_k32_q4_fp8<NW, P0, P1, P2, P3,  0u>(sh_sg, lut, dst, lane);
    else if (q == 1u) dequant_k32_q4_fp8<NW, P0, P1, P2, P3,  8u>(sh_sg, lut, dst, lane);
    else if (q == 2u) dequant_k32_q4_fp8<NW, P0, P1, P2, P3, 16u>(sh_sg, lut, dst, lane);
    else              dequant_k32_q4_fp8<NW, P0, P1, P2, P3, 24u>(sh_sg, lut, dst, lane);
}

__device__ __noinline__ void dequant_sg_fp8_q4_ni(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ lut, uint32_t* __restrict__ dst, uint32_t nw, uint32_t q, uint32_t lane)
{
    switch (nw) {
        case  4u: dequant_sg_fp8_q4_nw< 4u, 1u, 1u, 1u, 1u>(sh_sg, lut, dst, q, lane); return;
        case  5u: dequant_sg_fp8_q4_nw< 5u, 1u, 1u, 1u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  6u: dequant_sg_fp8_q4_nw< 6u, 1u, 2u, 1u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  7u: dequant_sg_fp8_q4_nw< 7u, 1u, 2u, 2u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  8u: dequant_sg_fp8_q4_nw< 8u, 2u, 2u, 2u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  9u: dequant_sg_fp8_q4_nw< 9u, 2u, 2u, 2u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 10u: dequant_sg_fp8_q4_nw<10u, 2u, 3u, 2u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 11u: dequant_sg_fp8_q4_nw<11u, 2u, 3u, 3u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 12u: dequant_sg_fp8_q4_nw<12u, 3u, 3u, 3u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 13u: dequant_sg_fp8_q4_nw<13u, 3u, 3u, 3u, 4u>(sh_sg, lut, dst, q, lane); return;
        case 14u: dequant_sg_fp8_q4_nw<14u, 3u, 4u, 3u, 4u>(sh_sg, lut, dst, q, lane); return;
        case 16u: dequant_sg_fp8_q4_nw<16u, 4u, 4u, 4u, 4u>(sh_sg, lut, dst, q, lane); return;
        default: __trap();
    }
}

// 2-way K-half dequant (16 groups/warp, fenced every 4 groups -> 0 B spills) for Down 64x128 (2 warp_m x 4 r_sg).
template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t G0>
__device__ __forceinline__ void dequant_k64_q2_fp8(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ sh_lut, uint32_t* __restrict__ dst_row32, uint32_t lane)
{
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const uint32_t swz = ((lane & 7u) << 2u) ^ (lane >> 3u);
    constexpr uint32_t FIRST_WI = (TOTAL_BITS - (G0 * STEP4 + P0)) >> 5u;
    uint32_t cur_wi = FIRST_WI;
    uint32_t w_lo = read_sg_word_smem_ct<NW>(sh_sg, lane, FIRST_WI);
    uint32_t w_hi = read_sg_word_smem_ct<NW>(sh_sg, lane, (FIRST_WI + 1u < NW) ? (FIRST_WI + 1u) : 0u);
#pragma unroll
    for (uint32_t g = 0u; g < 16u; ++g) {
        uint32_t base_eb = (G0 + g) * STEP4;
        uint32_t pack4 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u, bo = bp & 31u;
            if (wi != cur_wi) { w_hi = w_lo; cur_wi = wi; w_lo = read_sg_word_smem_ct<NW>(sh_sg, lane, wi); }
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w_lo, w_hi, bo) : (w_lo >> bo);
            pack4 |= (uint32_t)sh_lut[val & 0x0FFFu] << (j * 8u);
        }
        dst_row32[(G0 + g) ^ swz] = pack4;
        if ((g & 3u) == 3u) asm volatile("" ::: "memory");
    }
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ void dequant_sg_fp8_q2_nw(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ lut, uint32_t* __restrict__ dst, uint32_t q, uint32_t lane)
{
    if (q == 0u) dequant_k64_q2_fp8<NW, P0, P1, P2, P3,  0u>(sh_sg, lut, dst, lane);
    else         dequant_k64_q2_fp8<NW, P0, P1, P2, P3, 16u>(sh_sg, lut, dst, lane);
}

__device__ __noinline__ void dequant_sg_fp8_q2_ni(
    const uint32_t* __restrict__ sh_sg, const uint8_t* __restrict__ lut, uint32_t* __restrict__ dst, uint32_t nw, uint32_t q, uint32_t lane)
{
    switch (nw) {
        case  4u: dequant_sg_fp8_q2_nw< 4u, 1u, 1u, 1u, 1u>(sh_sg, lut, dst, q, lane); return;
        case  5u: dequant_sg_fp8_q2_nw< 5u, 1u, 1u, 1u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  6u: dequant_sg_fp8_q2_nw< 6u, 1u, 2u, 1u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  7u: dequant_sg_fp8_q2_nw< 7u, 1u, 2u, 2u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  8u: dequant_sg_fp8_q2_nw< 8u, 2u, 2u, 2u, 2u>(sh_sg, lut, dst, q, lane); return;
        case  9u: dequant_sg_fp8_q2_nw< 9u, 2u, 2u, 2u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 10u: dequant_sg_fp8_q2_nw<10u, 2u, 3u, 2u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 11u: dequant_sg_fp8_q2_nw<11u, 2u, 3u, 3u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 12u: dequant_sg_fp8_q2_nw<12u, 3u, 3u, 3u, 3u>(sh_sg, lut, dst, q, lane); return;
        case 13u: dequant_sg_fp8_q2_nw<13u, 3u, 3u, 3u, 4u>(sh_sg, lut, dst, q, lane); return;
        case 14u: dequant_sg_fp8_q2_nw<14u, 3u, 4u, 3u, 4u>(sh_sg, lut, dst, q, lane); return;
        case 16u: dequant_sg_fp8_q2_nw<16u, 4u, 4u, 4u, 4u>(sh_sg, lut, dst, q, lane); return;
        default: __trap();
    }
}

__device__ __forceinline__ void cp_async_sgs2(
    uint32_t* sh_raw_base, const uint32_t* __restrict__ w_e,
    uint32_t sg0, uint32_t tc, uint32_t tc_cnt, uint32_t nw, uint32_t tid)
{
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t chunks_per_sg = nw * 8u;
    const uint32_t total = chunks_per_sg * 2u;
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    if (tid < total) {
        const uint32_t s = (tid >= chunks_per_sg) ? 1u : 0u;
        const uint32_t ch = tid - s * chunks_per_sg;
        const uint64_t sg_idx = (uint64_t)(sg0 + s) * tc_cnt + tc;
        cp16_evict(sh_raw_base + s * 512u + ch * 4u, w_e + sg_idx * sg_words + ch * 4u, true, pol_wt);
    }
}

__device__ __forceinline__ void cp_async_sgs4(
    uint32_t* sh_raw_base, const uint32_t* __restrict__ w_e,
    uint32_t sg0, uint32_t tc, uint32_t tc_cnt, uint32_t nw, uint32_t tid)
{
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t chunks_per_sg = nw * 8u;
    const uint32_t total = chunks_per_sg * 4u;
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    for (uint32_t i = tid; i < total; i += 256u) {
        const uint32_t s = i / chunks_per_sg;
        const uint32_t ch = i - s * chunks_per_sg;
        const uint64_t sg_idx = (uint64_t)(sg0 + s) * tc_cnt + tc;
        cp16_evict(sh_raw_base + s * 512u + ch * 4u, w_e + sg_idx * sg_words + ch * 4u, true, pol_wt);
    }
}

// Block-scaled FP8 Tensor Core MMA (m16n8k32 E4M3 x E4M3 with UE8M0 act scales) + post-MMA scale fold.
template <bool TWO_PASS_NI>
__device__ __forceinline__ void mma_k128_and_fold_1rm(
    const uint4 (* __restrict__ sh_x)[8], const uint8_t (* __restrict__ sh_xs)[4],
    const uint32_t (&sh_w)[32][32], uint32_t m0, uint32_t lane,
    const __half* __restrict__ s_base, uint32_t rows, uint32_t sg_row, uint32_t tr, uint32_t tc, uint32_t tc_cnt,
    uint32_t scale_mode, float scale_mult, float (&acc)[4][4])
{
    const uint32_t g = lane >> 2u, t = lane & 3u, w_g_swz = g << 2u;
    const uint32_t r_lo = m0 + g, r_hi = r_lo + 8u, sa_row = r_lo + ((t & 1u) << 3u);
    const uint32_t x_swz_lo = r_lo & 7u, x_swz_hi = r_hi & 7u;
    constexpr uint32_t NP = TWO_PASS_NI ? 2u : 1u;
    constexpr uint32_t NK = TWO_PASS_NI ? 2u : 4u;

#pragma unroll
    for (uint32_t np = 0u; np < NP; ++np) {
        float tacc[NK][4] = {};
#pragma unroll
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            const uint32_t sa = (uint32_t)sh_xs[sa_row][tk];
            const uint32_t ch0 = tk * 2u, ch1 = ch0 + 1u;
            const uint32_t* x0_lo = reinterpret_cast<const uint32_t*>(&sh_x[r_lo][ch0 ^ x_swz_lo]);
            const uint32_t* x0_hi = reinterpret_cast<const uint32_t*>(&sh_x[r_hi][ch0 ^ x_swz_hi]);
            const uint32_t* x1_lo = reinterpret_cast<const uint32_t*>(&sh_x[r_lo][ch1 ^ x_swz_lo]);
            const uint32_t* x1_hi = reinterpret_cast<const uint32_t*>(&sh_x[r_hi][ch1 ^ x_swz_hi]);
            const uint32_t a[4] = { x0_lo[t], x0_hi[t], x1_lo[t], x1_hi[t] };
            const uint32_t c0 = tk * 8u + t, c1 = c0 + 4u;
#pragma unroll
            for (uint32_t k = 0u; k < NK; ++k) {
                const uint32_t ni = np * NK + k;
                const uint32_t w_swz = w_g_swz ^ ni;
                const uint32_t* wrow = sh_w[ni * 8u + g];
                const uint32_t b[2] = { wrow[c0 ^ w_swz], wrow[c1 ^ w_swz] };
                rel::mma_e4m3(tacc[k], a, b, sa, 127u);
            }
        }
        if (scale_mode == 17u) {
            const uint32_t col_base = sg_row * 32u + t * 2u;
            const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
            const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
            const uint32_t byte_off = tc >> 1u, shift = (tc & 1u) << 2u;
#pragma unroll
            for (uint32_t k = 0u; k < NK; ++k) {
                const uint32_t ni = np * NK + k;
                const uint32_t c0 = col_base + ni * 8u;
                const float q0 = (float)(((__ldg(u4_base + (uint64_t)(c0 + 0u) * u4_bytes + byte_off) >> shift) & 0xFu) + 1u);
                const float q1 = (float)(((__ldg(u4_base + (uint64_t)(c0 + 1u) * u4_bytes + byte_off) >> shift) & 0xFu) + 1u);
                acc[ni][0] = fmaf(tacc[k][0], q0, acc[ni][0]);
                acc[ni][1] = fmaf(tacc[k][1], q1, acc[ni][1]);
                acc[ni][2] = fmaf(tacc[k][2], q0, acc[ni][2]);
                acc[ni][3] = fmaf(tacc[k][3], q1, acc[ni][3]);
            }
        } else if (scale_mode == 16u) {
            const uint32_t col_base = sg_row * 32u + t * 2u;
#pragma unroll
            for (uint32_t k = 0u; k < NK; ++k) {
                const uint32_t ni = np * NK + k;
                const float sc0 = __half2float(__ldg(s_base + (uint64_t)(col_base + ni * 8u + 0u) * tc_cnt + tc)) * scale_mult;
                const float sc1 = __half2float(__ldg(s_base + (uint64_t)(col_base + ni * 8u + 1u) * tc_cnt + tc)) * scale_mult;
                acc[ni][0] = fmaf(tacc[k][0], sc0, acc[ni][0]);
                acc[ni][1] = fmaf(tacc[k][1], sc1, acc[ni][1]);
                acc[ni][2] = fmaf(tacc[k][2], sc0, acc[ni][2]);
                acc[ni][3] = fmaf(tacc[k][3], sc1, acc[ni][3]);
            }
        } else {
            const float sc = __half2float(__ldg(s_base + (uint64_t)tr * tc_cnt + tc)) * scale_mult;
#pragma unroll
            for (uint32_t k = 0u; k < NK; ++k) {
                const uint32_t ni = np * NK + k;
                acc[ni][0] = fmaf(tacc[k][0], sc, acc[ni][0]);
                acc[ni][1] = fmaf(tacc[k][1], sc, acc[ni][1]);
                acc[ni][2] = fmaf(tacc[k][2], sc, acc[ni][2]);
                acc[ni][3] = fmaf(tacc[k][3], sc, acc[ni][3]);
            }
        }
    }
}

__device__ __forceinline__ void apply_sup_1rm(float (&acc)[4][4], const __half* __restrict__ s_base, uint32_t sg_row, uint32_t t, uint32_t sm, float mult) {
    if (sm != 17u) return;
    const uint32_t cb = sg_row * 32u + t * 2u;
    const float k = (1.0f / 16.0f) * mult;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        const float s0 = __half2float(__ldg(s_base + cb + ni * 8u + 0u)) * k;
        const float s1 = __half2float(__ldg(s_base + cb + ni * 8u + 1u)) * k;
        acc[ni][0] *= s0; acc[ni][1] *= s1; acc[ni][2] *= s0; acc[ni][3] *= s1;
    }
}

__device__ __forceinline__ void apply_sup_2rm(float (&acc)[2][4][4], const __half* __restrict__ s_base, uint32_t sg_row, uint32_t t, uint32_t sm, float mult) {
    if (sm != 17u) return;
    const uint32_t cb = sg_row * 32u + t * 2u;
    const float k = (1.0f / 16.0f) * mult;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        const float s0 = __half2float(__ldg(s_base + cb + ni * 8u + 0u)) * k;
        const float s1 = __half2float(__ldg(s_base + cb + ni * 8u + 1u)) * k;
#pragma unroll
        for (uint32_t rm = 0u; rm < 2u; ++rm) {
            acc[rm][ni][0] *= s0; acc[rm][ni][1] *= s1; acc[rm][ni][2] *= s0; acc[rm][ni][3] *= s1;
        }
    }
}

// --- Decode helpers (0 B spills, 0-byte bit-exact parity) ---
__device__ __forceinline__ void warp_load_bf16_128_raw(const __nv_bfloat16* __restrict__ src, uint2* __restrict__ dst_u2, uint32_t lane) {
    dst_u2[lane] = sioq_cpt::ld_u64_evict_last(reinterpret_cast<const uint2*>(src + lane * 4u));
}

template <uint32_t NW>
__device__ __forceinline__ void load_sg_words_evict(const uint32_t* __restrict__ sg_ptr, uint32_t lane, uint32_t (&w)[NW], uint64_t pol) {
    uint32_t off = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < NW / 4u; ++s) {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(sg_ptr + off + lane * 4u), "l"(pol));
#else
        v = *reinterpret_cast<const uint4*>(sg_ptr + off + lane * 4u);
#endif
        w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y; w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
        off += 128u;
    }
    if constexpr ((NW & 2u) != 0u) {
        uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                     : "=r"(v.x), "=r"(v.y) : "l"(sg_ptr + off + lane * 2u), "l"(pol));
#else
        v = *reinterpret_cast<const uint2*>(sg_ptr + off + lane * 2u);
#endif
        w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
        off += 64u;
    }
    if constexpr ((NW & 1u) != 0u) {
        uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;\n" : "=r"(v) : "l"(sg_ptr + off + lane), "l"(pol));
#else
        v = sg_ptr[off + lane];
#endif
        w[NW - 1u] = v;
    }
}

__device__ __forceinline__ float dec_scale_inner(
    const __half* __restrict__ s_base, uint32_t out_r, uint32_t rows, uint32_t tr, uint32_t tc, uint32_t tc_cnt,
    uint32_t scale_mode, float sup_div16, float smult)
{
    if (scale_mode == 17u) {
        const uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
        const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
        const uint8_t b = sioq_cpt::ld_u8_evict_first(u4_base + (uint64_t)out_r * u4_bytes + (tc >> 1u));
        const uint32_t q = ((tc & 1u) != 0u) ? ((uint32_t)(b >> 4u) & 0xFu) : ((uint32_t)b & 0xFu);
        return sup_div16 * (float)(q + 1u);
    }
    return sioq_cpt::sioq_trellis_scale_dec(s_base, out_r, rows, tr, tc, tc_cnt, scale_mode) * smult;
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3>
__device__ __forceinline__ float cpt12_fp8_dot1_bf16lut(
    const uint32_t* __restrict__ sg_ptr, const float* __restrict__ sh_x, const uint16_t* __restrict__ sh_lut_bf16,
    uint32_t lane, uint64_t pol)
{
    uint32_t w[NW];
    load_sg_words_evict<NW>(sg_ptr, lane, w, pol);
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(sh_x);
    float acc = 0.0f;
#pragma unroll
    for (uint32_t g = 0u; g < 32u; ++g) {
        const float4 xv = x4[g];
        uint32_t base_eb = g * STEP4;
        float wv[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u, bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            wv[j] = __uint_as_float(((uint32_t)sh_lut_bf16[val & 0x0FFFu]) << 16u);
        }
        acc = fmaf(wv[0], xv.x, acc); acc = fmaf(wv[1], xv.y, acc);
        acc = fmaf(wv[2], xv.z, acc); acc = fmaf(wv[3], xv.w, acc);
    }
    return acc;
}

__device__ __forceinline__ float cpt12_fp8_dot1_dispatch(
    const uint32_t* __restrict__ sg_ptr, const float* __restrict__ sh_x, const uint16_t* __restrict__ sh_lut_bf16,
    uint32_t nw, uint32_t lane, uint64_t pol)
{
    switch (nw) {
        case  4u: return cpt12_fp8_dot1_bf16lut< 4u, 1u, 1u, 1u, 1u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  5u: return cpt12_fp8_dot1_bf16lut< 5u, 1u, 1u, 1u, 2u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  6u: return cpt12_fp8_dot1_bf16lut< 6u, 1u, 2u, 1u, 2u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  7u: return cpt12_fp8_dot1_bf16lut< 7u, 1u, 2u, 2u, 2u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  8u: return cpt12_fp8_dot1_bf16lut< 8u, 2u, 2u, 2u, 2u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case  9u: return cpt12_fp8_dot1_bf16lut< 9u, 2u, 2u, 2u, 3u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 10u: return cpt12_fp8_dot1_bf16lut<10u, 2u, 3u, 2u, 3u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 11u: return cpt12_fp8_dot1_bf16lut<11u, 2u, 3u, 3u, 3u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 12u: return cpt12_fp8_dot1_bf16lut<12u, 3u, 3u, 3u, 3u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 13u: return cpt12_fp8_dot1_bf16lut<13u, 3u, 3u, 3u, 4u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 14u: return cpt12_fp8_dot1_bf16lut<14u, 3u, 4u, 3u, 4u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        case 16u: return cpt12_fp8_dot1_bf16lut<16u, 4u, 4u, 4u, 4u>(sg_ptr, sh_x, sh_lut_bf16, lane, pol);
        default: __trap();
    }
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint8_t b0, uint8_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t packed = (uint16_t)b0 | ((uint16_t)b1 << 8u);
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
#else
    return make_float2(sioq_cpt::cpt_fp8_to_f32(b0), sioq_cpt::cpt_fp8_to_f32(b1));
#endif
}

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t RN>
__device__ __forceinline__ float4 cpt12_fp8_dot_64_rn(
    const uint32_t* __restrict__ sg_ptr, const uint2 (* __restrict__ sh_x)[32], const uint8_t* __restrict__ sh_lut_fp8,
    uint32_t lane, uint64_t pol)
{
    uint32_t w[NW];
    load_sg_words_evict<NW>(sg_ptr, lane, w, pol);
    constexpr uint32_t TOTAL_BITS = NW * 32u;
    constexpr uint32_t STEP4 = P0 + P1 + P2 + P3;
    constexpr uint32_t P[4] = { P0, P1, P2, P3 };
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

#pragma unroll
    for (uint32_t g = 0u; g < 32u; ++g) {
        uint32_t base_eb = g * STEP4;
        uint8_t wb[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            base_eb += P[j];
            const uint32_t bp = TOTAL_BITS - base_eb;
            const uint32_t wi = bp >> 5u, bo = bp & 31u;
            const uint32_t wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
            const uint32_t val = (bo > 20u) ? __funnelshift_r(w[wi], w[wi1], bo) : (w[wi] >> bo);
            wb[j] = sh_lut_fp8[val & 0x0FFFu];
        }
        const float2 w01 = fp8x2_to_f32x2(wb[0], wb[1]);
        const float2 w23 = fp8x2_to_f32x2(wb[2], wb[3]);
        {
            const uint2 x0 = sh_x[0][g];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.y));
            o0 = fmaf(w01.x, f0.x, o0); o0 = fmaf(w01.y, f0.y, o0); o0 = fmaf(w23.x, f1.x, o0); o0 = fmaf(w23.y, f1.y, o0);
        }
        if constexpr (RN >= 2u) {
            const uint2 x1 = sh_x[1][g];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.y));
            o1 = fmaf(w01.x, f0.x, o1); o1 = fmaf(w01.y, f0.y, o1); o1 = fmaf(w23.x, f1.x, o1); o1 = fmaf(w23.y, f1.y, o1);
        }
        if constexpr (RN >= 4u) {
            const uint2 x2 = sh_x[2][g];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.y));
            o2 = fmaf(w01.x, f0.x, o2); o2 = fmaf(w01.y, f0.y, o2); o2 = fmaf(w23.x, f1.x, o2); o2 = fmaf(w23.y, f1.y, o2);
            const uint2 x3 = sh_x[3][g];
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x3.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x3.y));
            o3 = fmaf(w01.x, g0.x, o3); o3 = fmaf(w01.y, g0.y, o3); o3 = fmaf(w23.x, g1.x, o3); o3 = fmaf(w23.y, g1.y, o3);
        }
    }
    return make_float4(o0, o1, o2, o3);
}

template <uint32_t RN>
__device__ __forceinline__ float4 cpt12_fp8_dot_64_dispatch(
    const uint32_t* __restrict__ sg_ptr, const uint2 (&sh_x)[4][32], const uint8_t* __restrict__ sh_lut_fp8,
    uint32_t nw, uint32_t lane, uint64_t pol)
{
    const uint2 (* __restrict__ xp)[32] = &sh_x[0];
    switch (nw) {
        case  4u: return cpt12_fp8_dot_64_rn< 4u, 1u, 1u, 1u, 1u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  5u: return cpt12_fp8_dot_64_rn< 5u, 1u, 1u, 1u, 2u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  6u: return cpt12_fp8_dot_64_rn< 6u, 1u, 2u, 1u, 2u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  7u: return cpt12_fp8_dot_64_rn< 7u, 1u, 2u, 2u, 2u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  8u: return cpt12_fp8_dot_64_rn< 8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case  9u: return cpt12_fp8_dot_64_rn< 9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 10u: return cpt12_fp8_dot_64_rn<10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 11u: return cpt12_fp8_dot_64_rn<11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 12u: return cpt12_fp8_dot_64_rn<12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 13u: return cpt12_fp8_dot_64_rn<13u, 3u, 3u, 3u, 4u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 14u: return cpt12_fp8_dot_64_rn<14u, 3u, 4u, 3u, 4u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        case 16u: return cpt12_fp8_dot_64_rn<16u, 4u, 4u, 4u, 4u, RN>(sg_ptr, xp, sh_lut_fp8, lane, pol);
        default: __trap();
    }
}

}  // namespace sioq_cpt_fp8_tc

// Persistent 1-D CPT-FP8 GateUp Prefill (BM=64 x BN=64, 256 thr, 3 CTAs/SM, 29,232 B SMEM, 0 B spills).
extern "C" __global__ void __launch_bounds__(256, 3) tf_dsv41_sioq_cpt_gateup_fp8_cta(SioqCptUp p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int nact = *p.nactive;
    if (nact <= 0) return;
    const uint32_t gx = p.inter >> 6u;
    if (!gx) return;

    uint32_t base = 0u, tile_idx = blockIdx.x;
    int ai_start = 0;
    for (; ai_start < nact; ++ai_start) {
        const int s = p.active[ai_start];
        if (s < 0 || (uint32_t)s >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[s].w1p != nullptr) continue;
        const int c = p.offs[s + 1] - p.offs[s];
        if (c <= 0) continue;
        const uint32_t end = base + (uint32_t)((c + 63) >> 6) * gx;
        if (tile_idx < end) break;
        base = end;
    }
    if (ai_start >= nact) return;

    alignas(16) __shared__ uint8_t  sh_lut[4096];
    union XS { uint8_t cpt64[64]; uint4 x[64][8]; };
    alignas(16) __shared__ XS       sm_x;
    alignas(16) __shared__ uint8_t  sh_xs[64][4];
    alignas(16) __shared__ uint32_t sh_w_raw[2][2][512];
    alignas(16) __shared__ uint32_t sh_w[2][32][32];
    alignas(16) __shared__ uint32_t sh_tok[64];
    struct GuEp { const uint32_t* w[2]; const __half* s[2]; uint32_t nw[2]; };
    alignas(16) __shared__ GuEp     sh_ep;

    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u, r_sg = warp & 1u;
    sioq_cpt::init_lut12_fp8<256u>(sh_lut, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tc_cnt = p.hidden >> 7u, xs_ld = p.hidden >> 5u;
    const uint32_t xr0 = tid >> 3u, xch = tid & 7u, xsr = tid >> 2u, xsk = tid & 3u;

    for (int ai = ai_start; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) continue;
        const int first = p.offs[slot], count = p.offs[slot + 1] - first;
        if (count <= 0) continue;
        const uint32_t end = base + (uint32_t)((count + 63) >> 6) * gx;
        if (tile_idx >= end) { base = end; continue; }

        if (tid == 0u) {
            sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, sh_ep.w[0], sh_ep.s[0], sh_ep.nw[0]);
            sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, sh_ep.w[1], sh_ep.s[1], sh_ep.nw[1]);
        }
        __syncthreads();

        while (tile_idx < end) {
            const uint32_t loc = tile_idx - base, rt = loc / gx, bx = loc % gx;
            const int r0 = (int)(rt << 6u);
            const uint32_t rn = (uint32_t)min(64, count - r0);
            const uint32_t sg_row = bx * 2u + r_sg, tr = sg_row >> 2u, m0 = warp_m * 16u;
            if (tid < 64u) sh_tok[tid] = (tid < rn) ? (uint32_t)(p.pair_tok[first + r0 + (int)tid] / (int)p.topk) : 0xFFFFFFFFu;
            __syncthreads();

            float acc_g[4][4] = {}, acc_u[4][4] = {};

            sioq_cpt_fp8_tc::cp_async_sgs2(&sh_w_raw[0][0][0], sh_ep.w[0], bx * 2u, 0u, tc_cnt, sh_ep.nw[0], tid);
            rel::cp_commit();
            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
#pragma unroll 1
                for (uint32_t mat = 0u; mat < 2u; ++mat) {
                    rel::cp_wait<0>();
                    __syncthreads();
                    bool wait1 = false;
                    if (mat == 0u) {
                        const uint64_t pa = tf_common::l2_evict_last_policy();
                        const uint32_t ko = tc * 128u + xch * 16u;
                        const uint32_t ti0 = sh_tok[xr0], ti1 = sh_tok[xr0 + 32u], tixs = sh_tok[xsr];
                        sioq_cpt_fp8_tc::cp16_evict(&sm_x.x[xr0][xch ^ (xr0 & 7u)], ti0 != 0xFFFFFFFFu ? (p.xq_codes + (uint64_t)ti0 * p.hidden + ko) : p.xq_codes, ti0 != 0xFFFFFFFFu, pa);
                        sioq_cpt_fp8_tc::cp16_evict(&sm_x.x[xr0 + 32u][xch ^ ((xr0 + 32u) & 7u)], ti1 != 0xFFFFFFFFu ? (p.xq_codes + (uint64_t)ti1 * p.hidden + ko) : p.xq_codes, ti1 != 0xFFFFFFFFu, pa);
                        sh_xs[xsr][xsk] = (tixs != 0xFFFFFFFFu) ? __ldg(p.xq_scales + (uint64_t)tixs * xs_ld + tc * 4u + xsk) : 127u;
                        rel::cp_commit();
                        sioq_cpt_fp8_tc::cp_async_sgs2(&sh_w_raw[1][0][0], sh_ep.w[1], bx * 2u, tc, tc_cnt, sh_ep.nw[1], tid);
                        rel::cp_commit();
                        wait1 = true;
                    } else if (tc + 1u < tc_cnt) {
                        sioq_cpt_fp8_tc::cp_async_sgs2(&sh_w_raw[0][0][0], sh_ep.w[0], bx * 2u, tc + 1u, tc_cnt, sh_ep.nw[0], tid);
                        rel::cp_commit();
                    }
                    sioq_cpt_fp8_tc::dequant_sg_fp8_q4_ni(sh_w_raw[mat][r_sg], sh_lut, sh_w[r_sg][lane], sh_ep.nw[mat], warp_m, lane);
                    if (wait1) rel::cp_wait<1>();
                    __syncthreads();
                    if (m0 < rn) {
                        const __half* sb = sh_ep.s[mat];
                        const uint32_t smc = (mat == 0u) ? (p.scale_modes_packed & 0xFFFFu) : (p.scale_modes_packed >> 16u);
                        const float smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
                        if (mat == 0u) sioq_cpt_fp8_tc::mma_k128_and_fold_1rm<false>(sm_x.x, sh_xs, sh_w[r_sg], m0, lane, sb, p.inter, sg_row, tr, tc, tc_cnt, smc, smult, acc_g);
                        else           sioq_cpt_fp8_tc::mma_k128_and_fold_1rm<false>(sm_x.x, sh_xs, sh_w[r_sg], m0, lane, sb, p.inter, sg_row, tr, tc, tc_cnt, smc, smult, acc_u);
                    }
                }
            }
            const uint32_t gl = lane >> 2u, tl = lane & 3u;
            sioq_cpt_fp8_tc::apply_sup_1rm(acc_g, sh_ep.s[0], sg_row, tl, p.scale_modes_packed & 0xFFFFu, p.scale_mult_w1);
            sioq_cpt_fp8_tc::apply_sup_1rm(acc_u, sh_ep.s[1], sg_row, tl, p.scale_modes_packed >> 16u, p.scale_mult_w3);
            const uint32_t rl = m0 + gl, rh = rl + 8u;
            const bool vl = rl < rn, vh = rh < rn;
            const uint32_t pl = vl ? (uint32_t)(first + r0 + (int)rl) : 0u;
            const uint32_t ph = vh ? (uint32_t)(first + r0 + (int)rh) : 0u;
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 0, vl, pl, vl ? p.wts[p.pair_tok[pl]] : 0.0f, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, tl);
            sioq_cpt::mma_quad_actq32_store(acc_g, acc_u, 1, vh, ph, vh ? p.wts[p.pair_tok[ph]] : 0.0f, p.limit, p.hq_codes, p.hq_scales, p.inter, sg_row, tl);
            __syncthreads();
            tile_idx += gridDim.x;
        }
        base = end;
    }
#else
    (void)p;
#endif
}

// Persistent 1-D CPT-FP8 Down Prefill (BM=64 x BN=128, 256 thr, 2 CTAs/SM, 45,344 B SMEM, 0 B spills).
extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_cpt_down_fp8_cta(SioqCptDown p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int nact = *p.nactive;
    if (nact <= 0) return;
    const uint32_t gx = p.hidden >> 7u;
    if (!gx) return;

    uint32_t base = 0u, tile_idx = blockIdx.x;
    int ai_start = 0;
    for (; ai_start < nact; ++ai_start) {
        const int s = p.active[ai_start];
        if (s < 0 || (uint32_t)s >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[s].w2p != nullptr) continue;
        const int c = p.offs[s + 1] - p.offs[s];
        if (c <= 0) continue;
        const uint32_t end = base + (uint32_t)((c + 63) >> 6) * gx;
        if (tile_idx < end) break;
        base = end;
    }
    if (ai_start >= nact) return;

    alignas(16) __shared__ uint8_t  sh_lut[4096];
    union XS { uint8_t cpt64[64]; uint4 x[64][8]; };
    alignas(16) __shared__ XS       sm_x;
    alignas(16) __shared__ uint8_t  sh_xs[64][4];
    alignas(16) __shared__ uint32_t sh_w_raw[2][4][512];
    alignas(16) __shared__ uint32_t sh_w[4][32][32];
    struct DnEp { const uint32_t* w2; const __half* s2; uint32_t nw; };
    alignas(16) __shared__ DnEp     sh_ep;

    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t warp_m = warp >> 2u, r_sg = warp & 3u;
    sioq_cpt::init_lut12_fp8<256u>(sh_lut, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tc_cnt = p.inter >> 7u, xs_ld = p.inter >> 5u;
    const uint32_t xr0 = tid >> 3u, xch = tid & 7u, xsr = tid >> 2u, xsk = tid & 3u;

    for (int ai = ai_start; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || (uint32_t)slot >= p.nslots) continue;
        if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) continue;
        const int first = p.offs[slot], count = p.offs[slot + 1] - first;
        if (count <= 0) continue;
        const uint32_t end = base + (uint32_t)((count + 63) >> 6) * gx;
        if (tile_idx >= end) { base = end; continue; }

        if (tid == 0u) {
            sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, sh_ep.w2, sh_ep.s2, sh_ep.nw);
        }
        __syncthreads();

        while (tile_idx < end) {
            const uint32_t loc = tile_idx - base, rt = loc / gx, bx = loc % gx;
            const int r0 = (int)(rt << 6u);
            const uint32_t rn = (uint32_t)min(64, count - r0);
            const uint32_t tr = bx, sg_row = bx * 4u + r_sg;
            float acc[2][4][4] = {};

            sioq_cpt_fp8_tc::cp_async_sgs4(&sh_w_raw[0][0][0], sh_ep.w2, bx * 4u, 0u, tc_cnt, sh_ep.nw, tid);
            rel::cp_commit();
            for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
                const uint32_t cur = tc & 1u, nxt = cur ^ 1u;
                rel::cp_wait<0>();
                __syncthreads();
                const uint64_t pa = tf_common::l2_evict_last_policy();
                const uint32_t ko = tc * 128u + xch * 16u;
                const bool v0 = xr0 < rn, v1 = (xr0 + 32u) < rn;
                sioq_cpt_fp8_tc::cp16_evict(&sm_x.x[xr0][xch ^ (xr0 & 7u)], v0 ? (p.act_q_codes + (uint64_t)(first + r0 + (int)xr0) * p.inter + ko) : p.act_q_codes, v0, pa);
                sioq_cpt_fp8_tc::cp16_evict(&sm_x.x[xr0 + 32u][xch ^ ((xr0 + 32u) & 7u)], v1 ? (p.act_q_codes + (uint64_t)(first + r0 + (int)(xr0 + 32u)) * p.inter + ko) : p.act_q_codes, v1, pa);
                sh_xs[xsr][xsk] = (xsr < rn) ? __ldg(p.act_q_scales + (uint64_t)(first + r0 + (int)xsr) * xs_ld + tc * 4u + xsk) : 127u;
                rel::cp_commit();
                const bool has_next = (tc + 1u < tc_cnt);
                if (has_next) {
                    sioq_cpt_fp8_tc::cp_async_sgs4(&sh_w_raw[nxt][0][0], sh_ep.w2, bx * 4u, tc + 1u, tc_cnt, sh_ep.nw, tid);
                    rel::cp_commit();
                }
                sioq_cpt_fp8_tc::dequant_sg_fp8_q2_ni(sh_w_raw[cur][r_sg], sh_lut, sh_w[r_sg][lane], sh_ep.nw, warp_m, lane);
                if (has_next) rel::cp_wait<1>(); else rel::cp_wait<0>();
                __syncthreads();
#pragma unroll
                for (uint32_t rm = 0u; rm < 2u; ++rm) {
                    const uint32_t m0 = (warp_m * 2u + rm) * 16u;
                    if (m0 < rn)
                        sioq_cpt_fp8_tc::mma_k128_and_fold_1rm<true>(sm_x.x, sh_xs, sh_w[r_sg], m0, lane, sh_ep.s2, p.hidden, sg_row, tr, tc, tc_cnt, p.scale_mode, p.scale_mult_w2, acc[rm]);
                }
            }
            const uint32_t gl = lane >> 2u, tl = lane & 3u, cb = sg_row * 32u + tl * 2u;
            sioq_cpt_fp8_tc::apply_sup_2rm(acc, sh_ep.s2, sg_row, tl, p.scale_mode, p.scale_mult_w2);
#pragma unroll
            for (uint32_t rm = 0u; rm < 2u; ++rm) {
                const uint32_t rl = (warp_m * 2u + rm) * 16u + gl, rh = rl + 8u;
                if (rl < rn) {
                    __nv_bfloat16* d = p.part + (uint64_t)(first + r0 + (int)rl) * p.hidden + cb;
#pragma unroll
                    for (uint32_t ni = 0u; ni < 4u; ++ni)
                        *reinterpret_cast<__nv_bfloat162*>(d + ni * 8u) = __floats2bfloat162_rn(acc[rm][ni][0], acc[rm][ni][1]);
                }
                if (rh < rn) {
                    __nv_bfloat16* d = p.part + (uint64_t)(first + r0 + (int)rh) * p.hidden + cb;
#pragma unroll
                    for (uint32_t ni = 0u; ni < 4u; ++ni)
                        *reinterpret_cast<__nv_bfloat162*>(d + ni * 8u) = __floats2bfloat162_rn(acc[rm][ni][2], acc[rm][ni][3]);
                }
            }
            __syncthreads();
            tile_idx += gridDim.x;
        }
        base = end;
    }
#else
    (void)p;
#endif
}

// Dedicated CPT-FP8 (cb=2, state_bits=12) M=1 GateUp Decode (128 thr, 4-way K-split, 10,240 B SMEM, 0 B spills, 0-byte exact).
extern "C" __global__ void __launch_bounds__(128, 6) tf_dsv41_sioq_cpt_gateup_dec1_fp8(SioqCptUp p) {
    const bool em = (p.meta_w1 != nullptr || p.meta_w3 != nullptr);
    const uint32_t ai_u = em ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = em ? blockIdx.y : blockIdx.x;
    if ((int)ai_u >= *p.nactive) return;
    const int slot = p.active[ai_u];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;
    const int first = p.offs[slot], count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint16_t sh_lut[4096];
    union S1 { uint8_t cpt64[64]; float x[4][128]; struct { float g[4][32]; float u[4][32]; } epi; };
    alignas(16) __shared__ S1 sm;

    const uint32_t tid = threadIdx.x, kp = tid >> 5u, lane = tid & 31u;
    sioq_cpt::init_lut12_bf16_fp8<128u>(sh_lut, sm.cpt64, tid);
    __syncthreads();

    const uint32_t *w1_e, *w3_e; const __half *s1_e, *s3_e; uint32_t nw1, nw3;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_e, nw1);
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_e, nw3);
    const uint64_t sg_w1 = (uint64_t)nw1 * 32ull, sg_w3 = (uint64_t)nw3 * 32ull;
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t tc_cnt = p.hidden >> 7u, tr = sg_row >> 2u, out_r = sg_row * 32u + lane;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu, sm_w3 = p.scale_modes_packed >> 16u;
    const float sup1 = (sm_w1 == 17u) ? (__half2float(__ldg(s1_e + out_r)) * (1.0f / 16.0f) * p.scale_mult_w1) : 1.0f;
    const float sup3 = (sm_w3 == 17u) ? (__half2float(__ldg(s3_e + out_r)) * (1.0f / 16.0f) * p.scale_mult_w3) : 1.0f;
    const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

    for (int r0 = 0; r0 < count; ++r0) {
        const uint32_t pair = (uint32_t)(first + r0);
        const uint32_t tok = (uint32_t)(p.pair_tok[pair] / (int)p.topk);
        const float wt = p.wts[p.pair_tok[pair]];
        float ag = 0.0f, au = 0.0f;
#pragma unroll 1
        for (uint32_t mat = 0u; mat < 2u; ++mat) {
            const uint32_t* wb = (mat == 0u) ? w1_e : w3_e;
            const __half* sb = (mat == 0u) ? s1_e : s3_e;
            const uint32_t smc = (mat == 0u) ? sm_w1 : sm_w3;
            const float supc = (mat == 0u) ? sup1 : sup3, smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
            const uint64_t sgw = (mat == 0u) ? sg_w1 : sg_w3;
            const uint32_t nw = (mat == 0u) ? nw1 : nw3;
            float a = 0.0f;
            for (uint32_t tc = kp; tc < tc_cnt; tc += 4u) {
                sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)tok * p.hidden + tc * 128u, sm.x[kp], lane);
                __syncwarp();
                const float sc = sioq_cpt_fp8_tc::dec_scale_inner(sb, out_r, p.inter, tr, tc, tc_cnt, smc, supc, smult);
                const float d = sioq_cpt_fp8_tc::cpt12_fp8_dot1_dispatch(wb + ((uint64_t)sg_row * tc_cnt + tc) * sgw, sm.x[kp], sh_lut, nw, lane, pol_wt);
                a = fmaf(d, sc, a);
            }
            if (mat == 0u) ag = a; else au = a;
        }
        __syncthreads();
        sm.epi.g[kp][lane] = ag; sm.epi.u[kp][lane] = au;
        __syncthreads();
        if (kp == 0u) {
            const float g = (sm.epi.g[0][lane] + sm.epi.g[1][lane]) + (sm.epi.g[2][lane] + sm.epi.g[3][lane]);
            const float u = (sm.epi.u[0][lane] + sm.epi.u[1][lane]) + (sm.epi.u[2][lane] + sm.epi.u[3][lane]);
            const float y = sioq_cpt::ds_swiglu_weighted(g, u, p.limit, wt);
            p.act_out[(uint64_t)pair * p.inter + out_r] = __float2bfloat16_rn(y);
            if (hot_w2) sioq_cpt::warp_actq32_store(y, p.hq_codes + (uint64_t)pair * p.inter, p.hq_scales + (uint64_t)pair * (p.inter >> 5u), sg_row, lane);
        }
        __syncthreads();
    }
}

// Dedicated CPT-FP8 (cb=2, state_bits=12) Multi-Row GateUp Decode (64 thr, 2-way K-split, 6,144 B SMEM, 12 CTAs/SM, 0 B spills, 0-byte exact).
extern "C" __global__ void __launch_bounds__(64, 12) tf_dsv41_sioq_cpt_gateup_dec_fp8(SioqCptUp p) {
    const bool em = (p.meta_w1 != nullptr || p.meta_w3 != nullptr);
    const uint32_t ai_u = em ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = em ? blockIdx.y : blockIdx.x;
    if ((int)ai_u >= *p.nactive) return;
    const int slot = p.active[ai_u];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w1p != nullptr) return;
    const int first = p.offs[slot], count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint8_t sh_lut[4096];
    union S64 {
        uint8_t cpt64[64];
        uint2   x[2][4][32];
        struct { float g[4][32]; float u[4][32]; } epi;
    };
    alignas(16) __shared__ S64 sm;

    const uint32_t tid = threadIdx.x, kp = tid >> 5u, lane = tid & 31u;
    sioq_cpt::init_lut12_fp8<64u>(sh_lut, sm.cpt64, tid);
    __syncthreads();

    const uint32_t *w1_e, *w3_e; const __half *s1_e, *s3_e; uint32_t nw1, nw3;
    sioq_cpt::resolve_expert_ptrs(p.w1, p.s1, p.per_expert_data_w1, p.per_expert_scale_w1, p.rate_q4_w1, p.meta_w1, (uint32_t)slot, w1_e, s1_e, nw1);
    sioq_cpt::resolve_expert_ptrs(p.w3, p.s3, p.per_expert_data_w3, p.per_expert_scale_w3, p.rate_q4_w3, p.meta_w3, (uint32_t)slot, w3_e, s3_e, nw3);
    const uint64_t sg_w1 = (uint64_t)nw1 * 32ull, sg_w3 = (uint64_t)nw3 * 32ull;
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t tc_cnt = p.hidden >> 7u, tr = sg_row >> 2u, out_r = sg_row * 32u + lane;
    const uint32_t sm_w1 = p.scale_modes_packed & 0xFFFFu, sm_w3 = p.scale_modes_packed >> 16u;
    const float sup1 = (sm_w1 == 17u) ? (__half2float(__ldg(s1_e + out_r)) * (1.0f / 16.0f) * p.scale_mult_w1) : 1.0f;
    const float sup3 = (sm_w3 == 17u) ? (__half2float(__ldg(s3_e + out_r)) * (1.0f / 16.0f) * p.scale_mult_w3) : 1.0f;
    const bool hot_w2 = (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr && p.hq_codes != nullptr && p.hq_scales != nullptr);

    for (int r0 = 0; r0 < count; r0 += 4) {
        const uint32_t rn = (uint32_t)min(4, count - r0);
        const uint32_t r0i = (uint32_t)(p.pair_tok[first + r0 + 0] / (int)p.topk);
        const uint32_t r1i = (rn >= 2u) ? (uint32_t)(p.pair_tok[first + r0 + 1] / (int)p.topk) : r0i;
        const uint32_t r2i = (rn >= 3u) ? (uint32_t)(p.pair_tok[first + r0 + 2] / (int)p.topk) : r0i;
        const uint32_t r3i = (rn >= 4u) ? (uint32_t)(p.pair_tok[first + r0 + 3] / (int)p.topk) : r0i;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

#pragma unroll 1
        for (uint32_t mat = 0u; mat < 2u; ++mat) {
            const uint32_t* wb = (mat == 0u) ? w1_e : w3_e;
            const __half* sb = (mat == 0u) ? s1_e : s3_e;
            const uint32_t smc = (mat == 0u) ? sm_w1 : sm_w3;
            const float supc = (mat == 0u) ? sup1 : sup3, smult = (mat == 0u) ? p.scale_mult_w1 : p.scale_mult_w3;
            const uint64_t sgw = (mat == 0u) ? sg_w1 : sg_w3;
            const uint32_t nw = (mat == 0u) ? nw1 : nw3;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t tc = kp; tc < tc_cnt; tc += 2u) {
                const uint32_t ko = tc * 128u;
                sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.x + (uint64_t)r0i * p.hidden + ko, sm.x[kp][0], lane);
                if (rn >= 2u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.x + (uint64_t)r1i * p.hidden + ko, sm.x[kp][1], lane);
                if (rn >= 3u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.x + (uint64_t)r2i * p.hidden + ko, sm.x[kp][2], lane);
                if (rn >= 4u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.x + (uint64_t)r3i * p.hidden + ko, sm.x[kp][3], lane);
                __syncwarp();
                const float sc = sioq_cpt_fp8_tc::dec_scale_inner(sb, out_r, p.inter, tr, tc, tc_cnt, smc, supc, smult);
                const uint32_t* sgp = wb + ((uint64_t)sg_row * tc_cnt + tc) * sgw;
                float4 d;
                if (rn == 1u)      d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<1u>(sgp, sm.x[kp], sh_lut, nw, lane, pol_wt);
                else if (rn == 2u) d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<2u>(sgp, sm.x[kp], sh_lut, nw, lane, pol_wt);
                else               d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<4u>(sgp, sm.x[kp], sh_lut, nw, lane, pol_wt);
                a0 = fmaf(d.x, sc, a0);
                if (rn >= 2u) a1 = fmaf(d.y, sc, a1);
                if (rn >= 3u) a2 = fmaf(d.z, sc, a2);
                if (rn >= 4u) a3 = fmaf(d.w, sc, a3);
            }
            if (mat == 0u) { ag0 = a0; ag1 = a1; ag2 = a2; ag3 = a3; }
            else           { au0 = a0; au1 = a1; au2 = a2; au3 = a3; }
        }
        __syncthreads();
        if (kp == 1u) {
            sm.epi.g[0][lane] = ag0; sm.epi.u[0][lane] = au0;
            if (rn >= 2u) { sm.epi.g[1][lane] = ag1; sm.epi.u[1][lane] = au1; }
            if (rn >= 3u) { sm.epi.g[2][lane] = ag2; sm.epi.u[2][lane] = au2; }
            if (rn >= 4u) { sm.epi.g[3][lane] = ag3; sm.epi.u[3][lane] = au3; }
        }
        __syncthreads();
        if (kp == 0u) {
            const float g_arr[4] = { ag0 + sm.epi.g[0][lane], ag1 + sm.epi.g[1][lane], ag2 + sm.epi.g[2][lane], ag3 + sm.epi.g[3][lane] };
            const float u_arr[4] = { au0 + sm.epi.u[0][lane], au1 + sm.epi.u[1][lane], au2 + sm.epi.u[2][lane], au3 + sm.epi.u[3][lane] };
            for (uint32_t j = 0u; j < rn; ++j) {
                const uint32_t pair = (uint32_t)(first + r0 + (int)j);
                const float y = sioq_cpt::ds_swiglu_weighted(g_arr[j], u_arr[j], p.limit, p.wts[p.pair_tok[pair]]);
                p.act_out[(uint64_t)pair * p.inter + out_r] = __float2bfloat16_rn(y);
                if (hot_w2) sioq_cpt::warp_actq32_store(y, p.hq_codes + (uint64_t)pair * p.inter, p.hq_scales + (uint64_t)pair * (p.inter >> 5u), sg_row, lane);
            }
        }
        __syncthreads();
    }
}

// Dedicated CPT-FP8 (cb=2, state_bits=12) Down Decode (64 thr, 2-way K-split, 6,144 B SMEM, 12 CTAs/SM, 0 B spills, 0-byte exact).
extern "C" __global__ void __launch_bounds__(64, 12) tf_dsv41_sioq_cpt_down_dec_fp8(SioqCptDown p) {
    const bool em = (p.meta_w2 != nullptr);
    const uint32_t ai_u = em ? blockIdx.x : blockIdx.y;
    const uint32_t sg_row = em ? blockIdx.y : blockIdx.x;
    if ((int)ai_u >= *p.nactive) return;
    const int slot = p.active[ai_u];
    if (slot < 0 || (uint32_t)slot >= p.nslots) return;
    if (p.hot_table != nullptr && p.hot_table[slot].w2p != nullptr) return;
    const int first = p.offs[slot], count = p.offs[slot + 1] - first;
    if (count <= 0) return;

    alignas(16) __shared__ uint8_t sh_lut[4096];
    union S64 { uint8_t cpt64[64]; uint2 x[2][4][32]; float epi[4][32]; };
    alignas(16) __shared__ S64 sm;

    const uint32_t tid = threadIdx.x, kp = tid >> 5u, lane = tid & 31u;
    sioq_cpt::init_lut12_fp8<64u>(sh_lut, sm.cpt64, tid);
    __syncthreads();

    const uint32_t *w2_e; const __half *s2_e; uint32_t nw;
    sioq_cpt::resolve_expert_ptrs(p.w2, p.s2, p.per_expert_data, p.per_expert_scale, p.rate_q4, p.meta_w2, (uint32_t)slot, w2_e, s2_e, nw);
    const uint64_t sgw = (uint64_t)nw * 32ull;
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint32_t tc_cnt = p.inter >> 7u, tr = sg_row >> 2u, out_r = sg_row * 32u + lane;
    const float sup = (p.scale_mode == 17u) ? (__half2float(__ldg(s2_e + out_r)) * (1.0f / 16.0f) * p.scale_mult_w2) : 1.0f;

    for (int r0 = 0; r0 < count; r0 += 4) {
        const uint32_t rn = (uint32_t)min(4, count - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t tc = kp; tc < tc_cnt; tc += 2u) {
            const uint32_t ko = tc * 128u;
            sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.act + (uint64_t)(first + r0 + 0) * p.inter + ko, sm.x[kp][0], lane);
            if (rn >= 2u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.act + (uint64_t)(first + r0 + 1) * p.inter + ko, sm.x[kp][1], lane);
            if (rn >= 3u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.act + (uint64_t)(first + r0 + 2) * p.inter + ko, sm.x[kp][2], lane);
            if (rn >= 4u) sioq_cpt_fp8_tc::warp_load_bf16_128_raw(p.act + (uint64_t)(first + r0 + 3) * p.inter + ko, sm.x[kp][3], lane);
            __syncwarp();
            const float sc = sioq_cpt_fp8_tc::dec_scale_inner(s2_e, out_r, p.hidden, tr, tc, tc_cnt, p.scale_mode, sup, p.scale_mult_w2);
            const uint32_t* sgp = w2_e + ((uint64_t)sg_row * tc_cnt + tc) * sgw;
            float4 d;
            if (rn == 1u)      d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<1u>(sgp, sm.x[kp], sh_lut, nw, lane, pol_wt);
            else if (rn == 2u) d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<2u>(sgp, sm.x[kp], sh_lut, nw, lane, pol_wt);
            else               d = sioq_cpt_fp8_tc::cpt12_fp8_dot_64_dispatch<4u>(sgp, sm.x[kp], sh_lut, nw, lane, pol_wt);
            a0 = fmaf(d.x, sc, a0);
            if (rn >= 2u) a1 = fmaf(d.y, sc, a1);
            if (rn >= 3u) a2 = fmaf(d.z, sc, a2);
            if (rn >= 4u) a3 = fmaf(d.w, sc, a3);
        }
        __syncthreads();
        if (kp == 1u) {
            sm.epi[0][lane] = a0;
            if (rn >= 2u) sm.epi[1][lane] = a1;
            if (rn >= 3u) sm.epi[2][lane] = a2;
            if (rn >= 4u) sm.epi[3][lane] = a3;
        }
        __syncthreads();
        if (kp == 0u) {
            const float o[4] = { a0 + sm.epi[0][lane], a1 + sm.epi[1][lane], a2 + sm.epi[2][lane], a3 + sm.epi[3][lane] };
            for (uint32_t j = 0u; j < rn; ++j)
                p.part[(uint64_t)(first + r0 + (int)j) * p.hidden + out_r] = __float2bfloat16_rn(o[j]);
        }
        __syncthreads();
    }
}

namespace sioq_hot_l2 {

__device__ __forceinline__ uint2 ld64_act(const uint8_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ uint32_t ld32_wt(const uint8_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;\n" : "=r"(v) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}

__device__ __forceinline__ uint32_t ld8_pol(const uint8_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;\n" : "=r"(v) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return (uint32_t)(*p);
#endif
}

// Single-matrix streaming MXFP4 K-loop: L2::evict_first on weights/scales, L2::evict_last on activations.
// Exact same kg = 0..groups-1 FP32 MMA accumulation order as rel::ex_kloop (0-byte bit-identical!).
__device__ __forceinline__ void ex_kloop_1mat_l2(
    float (&acc)[4][4],
    const rel::ExRows& r,
    const rel::ExW& w,
    int kb,
    int groups,
    rel::Lane l)
{
    const uint64_t pol_act = tf_common::l2_evict_last_policy();
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const uint2 z = make_uint2(0u, 0u);
    for (int kg = 0; kg < groups; ++kg) {
        const uint2 lo = r.lo ? ld64_act(r.lo + kg * 32 + 8 * l.t, pol_act) : z;
        const uint2 hi = r.hi ? ld64_act(r.hi + kg * 32 + 8 * l.t, pol_act) : z;
        const uint32_t a[4] = { lo.x, hi.x, lo.y, hi.y };
        const uint8_t* sp = (l.t & 1) ? r.shi : r.slo;
        const uint32_t sa = sp ? ld8_pol(sp + kg, pol_act) : 127u;
        uint32_t bb[4][2], sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long long col = l.g + 8 * j;
            rel::expand_e2m1(ld32_wt(w.w + col * kb + kg * 16 + 4 * l.t, pol_wt), bb[j]);
            sb[j] = ld8_pol(w.s + col * groups + kg, pol_wt);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) rel::mma_e2m1(acc[j], a, bb[j], sa, sb[j]);
    }
}

}  // namespace sioq_hot_l2

// Hot DynaMoE lossless MXFP4 gate+up via sm_121a hardware block-scaled MMA (skips cold slots where w1p == nullptr).
// Grid: grid-stride warps (128 threads = 4 warps/CTA).
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_sioq_hot_gateup(SioqHotGateUp p) {
    const rel::Lane l = rel::lane_of(threadIdx.x & 31);
    const int groups = p.k >> 5, kb = p.k >> 1;
    RelGateUp rg{};
    rg.x = p.x;
    rg.x_off = 0;
    rg.x_ld = p.x_ld;
    rg.xs = p.xs;
    rg.xs_off = 0;
    rg.xs_ld = p.xs_ld;
    rg.wts = p.wts;
    rg.pair_tok = p.pair_tok;
    rg.offs = p.offs;
    rg.active = p.active;
    rg.nactive = p.nactive;
    rg.codes = p.codes;
    rg.scales = p.scales;
    rg.n = p.n;
    rg.k = p.k;
    rg.topk = p.topk;

    rel::slot_tiles(p.offs, p.active, p.nactive, p.n, blockIdx.x * 4 + (threadIdx.x >> 5), gridDim.x * 4,
                    [&](int slot, int first, int npairs, int col0) {
                        const SioqHotExpertPtrs hp = p.hot_table[slot];
                        if (hp.w1p == nullptr) return;
                        rel::ExRows r[1];
                        rel::ex_rows<1>(r, npairs, l,
                                        [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::gateup_row(rg, first, i, c, s); });
                        const rel::ExW w[2] = {
                            {hp.w1p + (long long)col0 * kb, hp.w1s + (long long)col0 * groups},
                            {hp.w3p + (long long)col0 * kb, hp.w3s + (long long)col0 * groups},
                        };
                        float acc[2][1][4][4] = {};
                        if ((p.offs[slot + 1] - p.offs[slot]) <= 16) {
                            sioq_hot_l2::ex_kloop_1mat_l2(acc[0][0], r[0], w[0], kb, groups, l);
                            sioq_hot_l2::ex_kloop_1mat_l2(acc[1][0], r[0], w[1], kb, groups, l);
                        } else {
                            rel::ex_kloop<1, 2>(acc, r, w, kb, groups, 0, groups, l);
                        }
                        rel::gateup_store<1>(rg, acc, first, npairs, 0, col0, l);
                    });
}

// Hot DynaMoE lossless MXFP4 down via sm_121a hardware block-scaled MMA (writes into shared `part` BF16).
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_sioq_hot_down(SioqHotDown p) {
    const rel::Lane l = rel::lane_of(threadIdx.x & 31);
    const int groups = p.k >> 5, kb = p.k >> 1;
    RelDown rd{};
    rd.x = p.x;
    rd.xs = p.xs;
    rd.offs = p.offs;
    rd.active = p.active;
    rd.nactive = p.nactive;
    rd.part = p.part;
    rd.n = p.n;
    rd.k = p.k;

    rel::slot_tiles(p.offs, p.active, p.nactive, p.n, blockIdx.x * 4 + (threadIdx.x >> 5), gridDim.x * 4,
                    [&](int slot, int first, int npairs, int col0) {
                        const SioqHotExpertPtrs hp = p.hot_table[slot];
                        if (hp.w2p == nullptr) return;
                        rel::ExRows r[1];
                        rel::ex_rows<1>(r, npairs, l,
                                        [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::down_row(rd, first, i, c, s); });
                        const rel::ExW w[1] = {{hp.w2p + (long long)col0 * kb, hp.w2s + (long long)col0 * groups}};
                        float acc[1][1][4][4] = {};
                        if ((p.offs[slot + 1] - p.offs[slot]) <= 16) {
                            sioq_hot_l2::ex_kloop_1mat_l2(acc[0][0], r[0], w[0], kb, groups, l);
                        } else {
                            rel::ex_kloop<1, 1>(acc, r, w, kb, groups, 0, groups, l);
                        }
                        rel::down_store<1>(rd, acc, first, npairs, 0, col0, l);
                    });
}

namespace sioq_hot_cta {

// 4-stage cp.async CTA-tiled hot gate/up parallelized over (hot_slot, pair_tile_BM, col0_BN).
// Cold slots (w1p == nullptr || w3p == nullptr) are skipped immediately before any cp.async or SMEM work.
// Exact kg = 0..groups-1 FP32 MMA accumulation order (0-byte bit-identical to tf_dsv41_sioq_hot_gateup).
template <int BM, int BN, int KG>
__device__ __forceinline__ void hot_gateup_ctas(const SioqHotGateUp& p, uint8_t* smem, int tid, int first, int stride) {
    if (p.hot_table == nullptr) return;
    using C = rel::ExCfg<BM, BN, 2, KG>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const rel::Lane l = rel::lane_of(tid & 31);
    RelGateUp rg{};
    rg.x = p.x;
    rg.x_off = 0;
    rg.x_ld = p.x_ld;
    rg.xs = p.xs;
    rg.xs_off = 0;
    rg.xs_ld = p.xs_ld;
    rg.wts = p.wts;
    rg.pair_tok = p.pair_tok;
    rg.offs = p.offs;
    rg.active = p.active;
    rg.nactive = p.nactive;
    rg.codes = p.codes;
    rg.scales = p.scales;
    rg.n = p.n;
    rg.k = p.k;
    rg.topk = p.topk;

    const int nact = *p.nactive;
    const int blocks = (p.n + C::BN - 1) / C::BN;
    int base = 0;
    int next_t = first;
    for (int ai = 0; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || slot >= p.nslots) continue;
        const SioqHotExpertPtrs hp = p.hot_table[slot];
        if (hp.w1p == nullptr || hp.w3p == nullptr) continue;
        const int lo = p.offs[slot];
        const int hi = p.offs[slot + 1];
        const int count = hi - lo;
        if (count <= 0) continue;
        const int rtiles = (count + C::BM - 1) / C::BM;
        const int stiles = rtiles * blocks;
        const int end = base + stiles;
        while (next_t < end) {
            const int loc = next_t - base;
            const int rt = loc / blocks;
            const int cb = loc % blocks;
            const int at = lo + rt * C::BM;
            const int np = min(C::BM, hi - at);
            const int col0 = cb * C::BN;
            const uint8_t* const W[2] = {hp.w1p + (long long)col0 * kb, hp.w3p + (long long)col0 * kb};
            const uint8_t* const WS[2] = {hp.w1s + (long long)col0 * groups, hp.w3s + (long long)col0 * groups};
            float acc[2][C::RM][4][4] = {};
            rel::ex_cta<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::gateup_row(rg, at, i, c, s); },
                           np, W, WS, kb, groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
            if (col0 + wcol < p.n) rel::gateup_store<C::RM>(rg, acc, at, np, wrow, col0 + wcol, l);
            next_t += stride;
        }
        base = end;
    }
}

// 4-stage cp.async CTA-tiled hot down parallelized over (hot_slot, pair_tile_BM, col0_BN).
// Cold slots (w2p == nullptr) are skipped immediately before any cp.async or SMEM work.
// Exact kg = 0..groups-1 FP32 MMA accumulation order (0-byte bit-identical to tf_dsv41_sioq_hot_down).
template <int BM, int BN, int KG>
__device__ __forceinline__ void hot_down_ctas(const SioqHotDown& p, uint8_t* smem, int tid, int first, int stride) {
    if (p.hot_table == nullptr) return;
    using C = rel::ExCfg<BM, BN, 1, KG>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const rel::Lane l = rel::lane_of(tid & 31);
    RelDown rd{};
    rd.x = p.x;
    rd.xs = p.xs;
    rd.offs = p.offs;
    rd.active = p.active;
    rd.nactive = p.nactive;
    rd.part = p.part;
    rd.n = p.n;
    rd.k = p.k;

    const int nact = *p.nactive;
    const int blocks = (p.n + C::BN - 1) / C::BN;
    int base = 0;
    int next_t = first;
    for (int ai = 0; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || slot >= p.nslots) continue;
        const SioqHotExpertPtrs hp = p.hot_table[slot];
        if (hp.w2p == nullptr) continue;
        const int lo = p.offs[slot];
        const int hi = p.offs[slot + 1];
        const int count = hi - lo;
        if (count <= 0) continue;
        const int rtiles = (count + C::BM - 1) / C::BM;
        const int stiles = rtiles * blocks;
        const int end = base + stiles;
        while (next_t < end) {
            const int loc = next_t - base;
            const int rt = loc / blocks;
            const int cb = loc % blocks;
            const int at = lo + rt * C::BM;
            const int np = min(C::BM, hi - at);
            const int col0 = cb * C::BN;
            const uint8_t* const W[1] = {hp.w2p + (long long)col0 * kb};
            const uint8_t* const WS[1] = {hp.w2s + (long long)col0 * groups};
            float acc[1][C::RM][4][4] = {};
            rel::ex_cta<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::down_row(rd, at, i, c, s); },
                           np, W, WS, kb, groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
            if (col0 + wcol < p.n) rel::down_store<C::RM>(rd, acc, at, np, wrow, col0 + wcol, l);
            next_t += stride;
        }
        base = end;
    }
}

// S-R4-2 (TF_DS_HOT_PF_CPASYNC=1): High-occupancy L2-hinted cp.async prefill MXFP4 kernels.
// Solves 1-CTA/SM (69.6 KiB / 52.2 KiB) occupancy collapse, A-eviction by streaming weights,
// and dead-warp/zero-row work on sparse prefill experts:
// - gateup_pf_r4: BM=64, BN=64, NB=2, KG=2, ST=3 (128 threads, 26,752 B -> 2-3 CTAs/SM = 8-12 warps/SM)
// - down_pf_r4:   BM=64, BN=128, NB=1, KG=2, ST=4 (256 threads, 35,328 B -> 2 CTAs/SM = 16 warps/SM, 2x less A traffic!)
// - Exact kg = 0..groups-1 rel::mma_e2m1 accumulation order -> 0-byte bit-identical, 0 B spills!
template <int BM_, int BN_, int NB_, int KG_, int ST_>
struct HotExCfgR4 {
    static constexpr int BM = BM_, BN = BN_, NB = NB_, KG = KG_, ST = ST_;
    static constexpr int WM = BM == 16 ? 1 : 2, WN = BN / 32, NT = 32 * WM * WN, RM = BM / 16 / WM;
    static constexpr int AR = 32 * KG, WR = 16 * KG;
    static constexpr int A = BM * AR, W = BN * WR, SA = BM * KG, SW = BN * KG;
    static constexpr int NS = SA + NB * SW;
    static constexpr int STAGE = (A + NB * W + NS + 127) & ~127;
    static constexpr int ROWS = BM * 16;
    static constexpr int SMEM = ST * STAGE + ROWS;
    static constexpr int SPT = (NS + NT - 1) / NT;
    static_assert(KG == 2 && ST >= 3, "KG=2, ST>=3");
};

// Bank-conflict-free swizzles for KG=2 (64 B/row A = 4 chunks; 32 B/col W = 2 chunks).
__device__ __forceinline__ uint32_t a_chunk_kg2(int r, int c) {
    return (uint32_t)(r * 64 + ((c ^ (r & 2)) << 4));
}

__device__ __forceinline__ uint32_t w_chunk_kg2(int col, int c) {
    return (uint32_t)(col * 32 + ((c ^ ((col >> 2) & 1)) << 4));
}

template <class C, class RowOf>
__device__ __forceinline__ void ex_cta_r4(float (&acc)[C::NB][C::RM][4][4], RowOf row_of, int npairs,
                                          const uint8_t* const (&W)[C::NB], const uint8_t* const (&WS)[C::NB], int kb,
                                          int groups, int cvalid, uint8_t* smem, int tid, int wrow, int wcol) {
    constexpr int KG = C::KG;
    const uint8_t** rp = reinterpret_cast<const uint8_t**>(smem + C::ST * C::STAGE);
    const uint8_t** rs = rp + C::BM;
    if (tid < C::BM) {
        const uint8_t *c = nullptr, *s = nullptr;
        if (tid < npairs) row_of(tid, c, s);
        rp[tid] = c;
        rs[tid] = s;
    }
    __syncthreads();

    const uint64_t pol_act = tf_common::l2_evict_last_policy();
    const uint64_t pol_wt = tf_common::l2_evict_first_policy();
    const int np16 = (npairs + 15) & ~15;
    const int a_chunks = np16 * (2 * KG);
    const int stages = (groups + KG - 1) / KG;
    const rel::Lane l = rel::lane_of(tid & 31);

    uint32_t sv[C::SPT];
    auto load = [&](int st) {
        const int slot = st % C::ST, g = KG * st, ng = min(KG, groups - g);
        uint8_t* sA = smem + slot * C::STAGE;
        for (int i = tid; i < a_chunks; i += C::NT) {
            const int r = i / (2 * KG), c = i % (2 * KG);
            if (c < 2 * ng) {
                const uint8_t* row = rp[r];
                tf_common::cp16_l2(sA + a_chunk_kg2(r, c), row ? (row + g * 32 + c * 16) : W[0], row != nullptr, pol_act);
            }
        }
#pragma unroll
        for (int b = 0; b < C::NB; ++b) {
            for (int i = tid; i < C::BN * KG; i += C::NT) {
                const int col = i / KG, c = i % KG;
                const bool ok = (col < cvalid);
                if (c < ng) {
                    tf_common::cp16_l2(sA + C::A + b * C::W + w_chunk_kg2(col, c),
                                       ok ? (W[b] + (long long)col * kb + (g + c) * 16) : W[0],
                                       ok, pol_wt);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < C::SPT; ++j) {
            const int i = tid + j * C::NT, s = i % KG;
            if (i < C::SA) {
                const int r = i / KG;
                const uint8_t* row = (r < np16) ? rs[r] : nullptr;
                sv[j] = (s < ng && row) ? sioq_hot_l2::ld8_pol(row + g + s, pol_act) : 127u;
            } else if (i < C::NS) {
                const int b = (i - C::SA) / C::SW, col = ((i - C::SA) % C::SW) / KG;
                sv[j] = (s < ng && col < cvalid) ? sioq_hot_l2::ld8_pol(WS[b] + (long long)col * groups + g + s, pol_wt) : 127u;
            }
        }
    };
    auto store = [&](int st) {
        uint8_t* S = smem + (st % C::ST) * C::STAGE + C::A + C::NB * C::W;
#pragma unroll
        for (int j = 0; j < C::SPT; ++j) {
            const int i = tid + j * C::NT;
            if (i < C::NS) S[i] = (uint8_t)sv[j];
        }
    };

    for (int st = 0; st < C::ST - 1; ++st) {
        if (st < stages) {
            load(st);
            store(st);
        }
        rel::cp_commit();
    }
    for (int st = 0; st < stages; ++st) {
        rel::cp_wait<C::ST - 2>();
        __syncthreads();
        const int next = st + C::ST - 1;
        if (next < stages) load(next);
        rel::cp_commit();
        if (wrow < npairs) {
            const uint8_t* sA = smem + (st % C::ST) * C::STAGE;
            const uint8_t* S = sA + C::A + C::NB * C::W;
            const int steps = min(KG, groups - KG * st);
#pragma unroll
            for (int k = 0; k < KG; ++k) {
                if (k >= steps) break;
                uint32_t a[C::RM][4], sa[C::RM];
#pragma unroll
                for (int i = 0; i < C::RM; ++i) {
                    if (wrow + 16 * i < npairs) {
                        const int r = wrow + 16 * i + l.g, off = (l.t & 1) * 8, c = 2 * k + (l.t >> 1);
                        const uint2 lo = *reinterpret_cast<const uint2*>(sA + a_chunk_kg2(r, c) + off);
                        const uint2 hi = *reinterpret_cast<const uint2*>(sA + a_chunk_kg2(r + 8, c) + off);
                        a[i][0] = lo.x;
                        a[i][1] = hi.x;
                        a[i][2] = lo.y;
                        a[i][3] = hi.y;
                        sa[i] = S[(r + ((l.t & 1) << 3)) * KG + k];
                    }
                }
#pragma unroll
                for (int b = 0; b < C::NB; ++b) {
                    uint32_t bb[4][2], sb[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = wcol + 8 * j + l.g;
                        rel::expand_e2m1(*reinterpret_cast<const uint32_t*>(sA + C::A + b * C::W + w_chunk_kg2(col, k) + 4 * l.t), bb[j]);
                        sb[j] = S[C::SA + b * C::SW + col * KG + k];
                    }
#pragma unroll
                    for (int i = 0; i < C::RM; ++i) {
                        if (wrow + 16 * i < npairs) {
#pragma unroll
                            for (int j = 0; j < 4; ++j) rel::mma_e2m1(acc[b][i][j], a[i], bb[j], sa[i], sb[j]);
                        }
                    }
                }
            }
        }
        if (next < stages) store(next);
    }
    rel::cp_wait<0>();
    __syncthreads();
}

template <int BM, int BN, int KG, int ST>
__device__ __forceinline__ void hot_gateup_ctas_r4(const SioqHotGateUp& p, uint8_t* smem, int tid, int first, int stride) {
    if (p.hot_table == nullptr) return;
    using C = HotExCfgR4<BM, BN, 2, KG, ST>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const rel::Lane l = rel::lane_of(tid & 31);
    RelGateUp rg{};
    rg.x = p.x;
    rg.x_off = 0;
    rg.x_ld = p.x_ld;
    rg.xs = p.xs;
    rg.xs_off = 0;
    rg.xs_ld = p.xs_ld;
    rg.wts = p.wts;
    rg.pair_tok = p.pair_tok;
    rg.offs = p.offs;
    rg.active = p.active;
    rg.nactive = p.nactive;
    rg.codes = p.codes;
    rg.scales = p.scales;
    rg.n = p.n;
    rg.k = p.k;
    rg.topk = p.topk;

    const int nact = *p.nactive;
    const int blocks = (p.n + C::BN - 1) / C::BN;
    int base = 0;
    int next_t = first;
    for (int ai = 0; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || slot >= p.nslots) continue;
        const SioqHotExpertPtrs hp = p.hot_table[slot];
        if (hp.w1p == nullptr || hp.w3p == nullptr) continue;
        const int lo = p.offs[slot];
        const int hi = p.offs[slot + 1];
        const int count = hi - lo;
        if (count <= 0) continue;
        const int rtiles = (count + C::BM - 1) / C::BM;
        const int stiles = rtiles * blocks;
        const int end = base + stiles;
        while (next_t < end) {
            const int loc = next_t - base;
            const int rt = loc / blocks;
            const int cb = loc % blocks;
            const int at = lo + rt * C::BM;
            const int np = min(C::BM, hi - at);
            const int col0 = cb * C::BN;
            const uint8_t* const W[2] = {hp.w1p + (long long)col0 * kb, hp.w3p + (long long)col0 * kb};
            const uint8_t* const WS[2] = {hp.w1s + (long long)col0 * groups, hp.w3s + (long long)col0 * groups};
            float acc[2][C::RM][4][4] = {};
            ex_cta_r4<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::gateup_row(rg, at, i, c, s); },
                         np, W, WS, kb, groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
            if (wrow < np && col0 + wcol < p.n) rel::gateup_store<C::RM>(rg, acc, at, np, wrow, col0 + wcol, l);
            next_t += stride;
        }
        base = end;
    }
}

template <int BM, int BN, int KG, int ST>
__device__ __forceinline__ void hot_down_ctas_r4(const SioqHotDown& p, uint8_t* smem, int tid, int first, int stride) {
    if (p.hot_table == nullptr) return;
    using C = HotExCfgR4<BM, BN, 1, KG, ST>;
    const int groups = p.k >> 5, kb = p.k >> 1, warp = tid >> 5;
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * 32;
    const rel::Lane l = rel::lane_of(tid & 31);
    RelDown rd{};
    rd.x = p.x;
    rd.xs = p.xs;
    rd.offs = p.offs;
    rd.active = p.active;
    rd.nactive = p.nactive;
    rd.part = p.part;
    rd.n = p.n;
    rd.k = p.k;

    const int nact = *p.nactive;
    const int blocks = (p.n + C::BN - 1) / C::BN;
    int base = 0;
    int next_t = first;
    for (int ai = 0; ai < nact; ++ai) {
        const int slot = p.active[ai];
        if (slot < 0 || slot >= p.nslots) continue;
        const SioqHotExpertPtrs hp = p.hot_table[slot];
        if (hp.w2p == nullptr) continue;
        const int lo = p.offs[slot];
        const int hi = p.offs[slot + 1];
        const int count = hi - lo;
        if (count <= 0) continue;
        const int rtiles = (count + C::BM - 1) / C::BM;
        const int stiles = rtiles * blocks;
        const int end = base + stiles;
        while (next_t < end) {
            const int loc = next_t - base;
            const int rt = loc / blocks;
            const int cb = loc % blocks;
            const int at = lo + rt * C::BM;
            const int np = min(C::BM, hi - at);
            const int col0 = cb * C::BN;
            const uint8_t* const W[1] = {hp.w2p + (long long)col0 * kb};
            const uint8_t* const WS[1] = {hp.w2s + (long long)col0 * groups};
            float acc[1][C::RM][4][4] = {};
            ex_cta_r4<C>(acc, [&](int i, const uint8_t*& c, const uint8_t*& s) { rel::down_row(rd, at, i, c, s); },
                         np, W, WS, kb, groups, min(BN, p.n - col0), smem, tid, wrow, wcol);
            if (wrow < np && col0 + wcol < p.n) rel::down_store<C::RM>(rd, acc, at, np, wrow, col0 + wcol, l);
            next_t += stride;
        }
        base = end;
    }
}

}  // namespace sioq_hot_cta

// S-R2-1 (TF_DS_HOT_CPASYNC=1): 4-stage cp.async CTA-tiled hot expert kernels.
// Decode (n_rows <= 16): ExCfg<16, 32, 2/1, 4>, 32 threads, 26,368 / 17,664 B dynamic SMEM.
extern "C" __global__ void __launch_bounds__(32) tf_dsv41_sioq_hot_gateup_cta(SioqHotGateUp p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_gateup_ctas<16, 32, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(32) tf_dsv41_sioq_hot_down_cta(SioqHotDown p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_down_ctas<16, 32, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// Prefill (n_rows > 16): ExCfg<64, 64, 2/1, 4>, 128 threads, 69,632 / 52,224 B dynamic SMEM (allowDynamicShared).
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_sioq_hot_gateup_pf(SioqHotGateUp p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_gateup_ctas<64, 64, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_sioq_hot_down_pf(SioqHotDown p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_down_ctas<64, 64, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// S-R4-2 (TF_DS_HOT_PF_CPASYNC=1): High-occupancy L2-hinted cp.async prefill hot expert kernels.
// GateUp: HotExCfgR4<64, 64, 2, 2, 3>, 128 threads, 26,752 B dynamic SMEM (2-3 CTAs/SM = 8-12 warps/SM).
// Down:   HotExCfgR4<64, 128, 1, 2, 4>, 256 threads, 35,328 B dynamic SMEM (2 CTAs/SM = 16 warps/SM, 2x less A traffic).
extern "C" __global__ void __launch_bounds__(128, 2) tf_dsv41_sioq_hot_gateup_pf_r4(SioqHotGateUp p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_gateup_ctas_r4<64, 64, 2, 3>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_sioq_hot_down_pf_r4(SioqHotDown p) {
    extern __shared__ __align__(16) uint8_t smem[];
    sioq_hot_cta::hot_down_ctas_r4<64, 128, 2, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// Per-layer routing tally for DynaMoE adaptive controller (1 CTA of 256 threads).
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_sioq_tally(SioqTally p) {
    const int nact = *p.nactive;
    for (int i = (int)threadIdx.x; i < nact; i += 256) {
        const int slot = p.active[i];
        if (slot >= 0 && (uint32_t)slot < p.nslots) {
            const int cnt = p.offs[slot + 1] - p.offs[slot];
            if (cnt > 0) {
                atomicAdd(&p.tally[(uint64_t)p.layer * p.nslots + (uint32_t)slot], (uint32_t)cnt);
            }
        }
    }
}
