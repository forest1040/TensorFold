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
#include <stdint.h>

#include "release_moe.cuh"

// Per-local-slot hot MXFP4 pointer table entry (48 bytes). Null w1p/w2p indicates a cold CPT-I8 expert.
struct SioqHotExpertPtrs {
    const uint8_t* w1p;
    const uint8_t* w1s;
    const uint8_t* w3p;
    const uint8_t* w3s;
    const uint8_t* w2p;
    const uint8_t* w2s;
};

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
    uint32_t                 pad0;
};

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
    uint32_t                 pad0;
};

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

__device__ __forceinline__ int8_t eval_cpt_i8_smem(uint16_t state16, const int8_t* __restrict__ sh_cpt64) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return sh_cpt64[u1 + u2];
}

__device__ __forceinline__ int8_t eval_cpt_i8(uint16_t state16) {
    const uint32_t u1 = ((uint32_t)state16 * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    const uint32_t u2 = ((uint32_t)state16 * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return CPT_LUT_I8[u1 + u2];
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
    switch (rq4) {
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
        default:  p0=2; p1=3; p2=2; p3=3; break;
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

// Load NW packed uint32 words for one lane into register array w[NW].
template <uint32_t NW>
__device__ __forceinline__ void load_sg_words_reg(const uint32_t* __restrict__ sg_ptr, uint32_t lane, uint32_t (&w)[NW]) {
    uint32_t off = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < NW / 4u; ++s) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(sg_ptr + off + lane * 4u));
        w[s * 4u + 0u] = v.x;
        w[s * 4u + 1u] = v.y;
        w[s * 4u + 2u] = v.z;
        w[s * 4u + 3u] = v.w;
        off += 128u;
    }
    if constexpr ((NW & 2u) != 0u) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(sg_ptr + off + lane * 2u));
        w[(NW & ~3u) + 0u] = v.x;
        w[(NW & ~3u) + 1u] = v.y;
        off += 64u;
    }
    if constexpr ((NW & 1u) != 0u) {
        w[NW - 1u] = __ldg(sg_ptr + off + lane);
    }
}

// =========================================================================
// DECODE FAST PATH (RN in {1, 2, 4}): 0 stack frame, 0 spills, 4 KiB int8 LUT
// =========================================================================

template <uint32_t NW, uint32_t P0, uint32_t P1, uint32_t P2, uint32_t P3, uint32_t RN>
__device__ __forceinline__ float4 cpt12_ring128_dot_fast_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (&sh_x)[4][128],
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

template <uint32_t RN>
__device__ __noinline__ float4 trellis_ring128_dot_generic_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (&sh_x)[4][128],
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
    const bool use_lut12 = (cb == 1u && s_bits == 12u);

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
            if (use_lut12) {
                wv = (float)sh_lut12[val & 0x0FFFu];
            } else {
                const uint16_t st16 = (uint16_t)((val & s_mask) << shift_up);
                wv = (float)((cb == 1u) ? eval_cpt_i8(st16) : eval_pop25_i8(st16));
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

template <uint32_t RN>
__device__ __forceinline__ float4 trellis_ring128_dot_tile_rn(
    const uint32_t* __restrict__ sg_ptr,
    const float (&sh_x)[4][128],
    const int8_t* __restrict__ sh_lut12,
    uint32_t nw,
    uint32_t s_bits,
    uint32_t cb,
    uint32_t lane)
{
    if (cb == 1u && s_bits == 12u) {
        switch (nw) {
            case  8u: return cpt12_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, RN>(sg_ptr, sh_x, sh_lut12, lane);
            case  9u: return cpt12_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, RN>(sg_ptr, sh_x, sh_lut12, lane);
            case 10u: return cpt12_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, RN>(sg_ptr, sh_x, sh_lut12, lane);
            case 11u: return cpt12_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, RN>(sg_ptr, sh_x, sh_lut12, lane);
            case 12u: return cpt12_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, RN>(sg_ptr, sh_x, sh_lut12, lane);
            default: break;
        }
    }
    return trellis_ring128_dot_generic_rn<RN>(sg_ptr, sh_x, sh_lut12, nw, s_bits, cb, lane);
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
    const bool use_lut12 = (cb == 1u && s_bits == 12u);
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
                    const int8_t q = (cb == 1u) ? eval_cpt_i8(st16) : eval_pop25_i8(st16);
                    h[j] = i8_to_bf16_bits(q);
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
    if (cb == 1u && s_bits == 12u) {
        switch (nw) {
            case  8u: dequant_k32_dispatch_q< 8u, 2u, 2u, 2u, 2u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case  9u: dequant_k32_dispatch_q< 9u, 2u, 2u, 2u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 10u: dequant_k32_dispatch_q<10u, 2u, 3u, 2u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 11u: dequant_k32_dispatch_q<11u, 2u, 3u, 3u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
            case 12u: dequant_k32_dispatch_q<12u, 3u, 3u, 3u, 3u>(sg_ptr, sh_lut12_bf16, sh_w, warp_m, r_sg, lane); return;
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

// Helper: load 128 BF16 elements (4 BF16s per lane as uint2) into float[128] within a single warp.
__device__ __forceinline__ void warp_load_bf16_128(
    const __nv_bfloat16* __restrict__ src,
    float (&dst)[128],
    uint32_t lane)
{
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(src + lane * 4u));
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const float2 flo = __bfloat1622float2(lo);
    const float2 fhi = __bfloat1622float2(hi);
    dst[lane * 4u + 0u] = flo.x;
    dst[lane * 4u + 1u] = flo.y;
    dst[lane * 4u + 2u] = fhi.x;
    dst[lane * 4u + 3u] = fhi.y;
}

}  // namespace sioq_cpt

// =========================================================================
// SINGLE-TOKEN DECODE GATEUP (n_rows == 1): 128 threads/CTA (4-way K split x 1 super-group)
// 4 KiB sh_lut12 + 2 KiB sh_x = 6 KiB smem -> all 432 CTAs (9/SM x 4 warps = 36 warps/SM) run in 1 wave!
// Grid: (inter / 32, min(nslots, max_pairs)), Block: 128.
// =========================================================================

extern "C" __global__ void __launch_bounds__(128, 9) tf_dsv41_sioq_cpt_gateup_dec1(SioqCptUp p) {
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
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
    sioq_cpt::init_lut12_i8<128u>(sh_lut12, sm.cpt64, tid);
    __syncthreads();

    const uint32_t sg_row = blockIdx.x;
    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t nw1 = p.rate_q4_w1;
    const uint32_t nw3 = p.rate_q4_w3;
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t* w1_e = p.w1 + ((uint64_t)slot * p.per_expert_data_w1) / 4ull;
    const uint32_t* w3_e = p.w3 + ((uint64_t)slot * p.per_expert_data_w3) / 4ull;
    const __half* s1_e = p.s1 + ((uint64_t)slot * (uint64_t)p.per_expert_scale_w1) / 2ull + (uint64_t)tr * tc_cnt;
    const __half* s3_e = p.s3 + ((uint64_t)slot * (uint64_t)p.per_expert_scale_w3) / 2ull + (uint64_t)tr * tc_cnt;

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
            const uint64_t sg_words = (mat == 0u) ? sg_words_1 : sg_words_3;
            const uint32_t nw = (mat == 0u) ? nw1 : nw3;
            const uint32_t sb = (mat == 0u) ? p.state_bits_w1 : p.state_bits_w3;
            const uint32_t cb = (mat == 0u) ? p.cb_w1 : p.cb_w3;
            float acc_m = 0.0f;

            for (uint32_t tc = k_part; tc < tc_cnt; tc += 4u) {
                sioq_cpt::warp_load_bf16_128(p.x + (uint64_t)tok_idx * p.hidden + tc * 128u, sm.x[k_part][0], lane);
                __syncwarp();
                const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
                const float sc = __half2float(__ldg(s_base + tc));
                const auto& sh_x_ref = *reinterpret_cast<const float (*)[4][128]>(&sm.x[k_part][0][0]);
                const float4 d = sioq_cpt::trellis_ring128_dot_tile_rn<1u>(
                    w_base + sg_idx * sg_words, sh_x_ref, sh_lut12, nw, sb, cb, lane);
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
            p.act_out[(uint64_t)pair_idx * p.inter + col] =
                __float2bfloat16_rn(sioq_cpt::ds_swiglu_weighted(gv, uv, p.limit, wt));
        }
        if (r0 + 1 < count) __syncthreads();
    }
}

// =========================================================================
// DECODE KERNELS (64 threads/CTA: 2-way K split x 1 super-group = 32 output rows)
// Grid: (out_dim / 32, min(nslots, max_pairs)), Block: 64.
// =========================================================================

extern "C" __global__ void __launch_bounds__(64, 12) tf_dsv41_sioq_cpt_gateup_dec(SioqCptUp p) {
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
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
    sioq_cpt::init_lut12_i8<64u>(sh_lut12, sm.cpt64, tid);
    __syncthreads();

    const uint32_t sg_row = blockIdx.x;
    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t nw1 = p.rate_q4_w1;
    const uint32_t nw3 = p.rate_q4_w3;
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t* w1_e = p.w1 + ((uint64_t)slot * p.per_expert_data_w1) / 4ull;
    const uint32_t* w3_e = p.w3 + ((uint64_t)slot * p.per_expert_data_w3) / 4ull;
    const __half* s1_e = p.s1 + ((uint64_t)slot * (uint64_t)p.per_expert_scale_w1) / 2ull + (uint64_t)tr * tc_cnt;
    const __half* s3_e = p.s3 + ((uint64_t)slot * (uint64_t)p.per_expert_scale_w3) / 2ull + (uint64_t)tr * tc_cnt;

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
                const float sc = __half2float(__ldg(s_base + tc));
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
            for (uint32_t r = 0u; r < rn; ++r) {
                const uint32_t pair_idx = (uint32_t)(first + r0 + (int)r);
                const float wt = p.wts[p.pair_tok[pair_idx]];
                const float gv = sm.epi.g[0][r][lane] + sm.epi.g[1][r][lane];
                const float uv = sm.epi.u[0][r][lane] + sm.epi.u[1][r][lane];
                p.act_out[(uint64_t)pair_idx * p.inter + col] =
                    __float2bfloat16_rn(sioq_cpt::ds_swiglu_weighted(gv, uv, p.limit, wt));
            }
        }
        if (r0 + 4 < count) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(64, 12) tf_dsv41_sioq_cpt_down_dec(SioqCptDown p) {
    const int nact = *p.nactive;
    if ((int)blockIdx.y >= nact) return;
    const int slot = p.active[blockIdx.y];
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
    sioq_cpt::init_lut12_i8<64u>(sh_lut12, sm.cpt64, tid);
    __syncthreads();

    const uint32_t sg_row = blockIdx.x;
    const uint32_t tr = sg_row >> 2u;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t nw = p.rate_q4;
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    const uint32_t* w2_e = p.w2 + ((uint64_t)slot * p.per_expert_data) / 4ull;
    const __half* s2_e = p.s2 + ((uint64_t)slot * (uint64_t)p.per_expert_scale) / 2ull + (uint64_t)tr * tc_cnt;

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
            const float sc2 = __half2float(__ldg(s2_e + tc));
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
    alignas(16) __shared__ MmaX     sm_x;
    alignas(16) __shared__ uint4    sh_w[4][2][32][4];    // 16 KiB (swizzled chunk ^ ((row >> 1) & 3))

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;   // 0..3 (each covers 16 token rows -> BM=64)
    const uint32_t r_sg = warp & 1u;      // 0..1 (each covers 32 output rows -> BN=64)

    sioq_cpt::init_lut12_bf16<256u>(sh_lut12_bf16, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tr = blockIdx.x >> 1u;
    const uint32_t sg_row = blockIdx.x * 2u + r_sg;
    const uint32_t tc_cnt = p.hidden >> 7u;
    const uint32_t nw1 = p.rate_q4_w1;
    const uint32_t nw3 = p.rate_q4_w3;
    const uint64_t sg_words_1 = (uint64_t)nw1 * 32ull;
    const uint64_t sg_words_3 = (uint64_t)nw3 * 32ull;
    const uint32_t* w1_e = p.w1 + ((uint64_t)slot * p.per_expert_data_w1) / 4ull;
    const uint32_t* w3_e = p.w3 + ((uint64_t)slot * p.per_expert_data_w3) / 4ull;
    const __half* s1_e = p.s1 + ((uint64_t)slot * (uint64_t)p.per_expert_scale_w1) / 2ull + (uint64_t)tr * tc_cnt;
    const __half* s3_e = p.s3 + ((uint64_t)slot * (uint64_t)p.per_expert_scale_w3) / 2ull + (uint64_t)tr * tc_cnt;

    const uint32_t ld_r0 = tid >> 4u;  // 0..15
    const uint32_t ld_c  = tid & 15u;  // 0..15 (16 uint4s = 128 BF16s)

    for (int r0 = 0; r0 < count; r0 += 64) {
        const uint32_t rn = (uint32_t)min(64, count - r0);

        // Cache 4 32-bit token indices (4 regs instead of 8 regs for 64-bit pointers)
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

            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
            const float sc1 = __half2float(__ldg(s1_e + tc));
            const float sc3 = __half2float(__ldg(s3_e + tc));

            // W1: Phase 1 dequant (syncs BOTH sm_x and sh_w!), Phase 2 pure MMA
            sioq_cpt::dequant_tile_to_shw(
                w1_e + sg_idx * sg_words_1, sh_lut12_bf16, sh_w,
                nw1, p.state_bits_w1, p.cb_w1, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_and_scale(sm_x.x, sh_w, warp_m, r_sg, lane, rn, sc1, acc_g);
            __syncthreads();

            // W3: Phase 1 dequant, Phase 2 pure MMA
            sioq_cpt::dequant_tile_to_shw(
                w3_e + sg_idx * sg_words_3, sh_lut12_bf16, sh_w,
                nw3, p.state_bits_w3, p.cb_w3, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_and_scale(sm_x.x, sh_w, warp_m, r_sg, lane, rn, sc3, acc_u);
            __syncthreads();
        }

        // Direct register-to-global SwiGLU * route_weight epilogue (zero epilogue smem!).
        const uint32_t g_lane = lane >> 2u;
        const uint32_t t_lane = lane & 3u;
        const uint32_t row_lo = warp_m * 16u + g_lane;
        const uint32_t row_hi = row_lo + 8u;
        const uint32_t col_base = sg_row * 32u + t_lane * 2u;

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
    alignas(16) __shared__ MmaX     sm_x;
    alignas(16) __shared__ uint4    sh_w[4][2][32][4];    // 16 KiB

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp >> 1u;   // 0..3
    const uint32_t r_sg = warp & 1u;      // 0..1

    sioq_cpt::init_lut12_bf16<256u>(sh_lut12_bf16, sm_x.cpt64, tid);
    __syncthreads();

    const uint32_t tr = blockIdx.x >> 1u;
    const uint32_t sg_row = blockIdx.x * 2u + r_sg;
    const uint32_t tc_cnt = p.inter >> 7u;
    const uint32_t nw = p.rate_q4;
    const uint64_t sg_words = (uint64_t)nw * 32ull;
    const uint32_t* w2_e = p.w2 + ((uint64_t)slot * p.per_expert_data) / 4ull;
    const __half* s2_e = p.s2 + ((uint64_t)slot * (uint64_t)p.per_expert_scale) / 2ull + (uint64_t)tr * tc_cnt;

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

            const uint64_t sg_idx = (uint64_t)sg_row * tc_cnt + tc;
            const float sc2 = __half2float(__ldg(s2_e + tc));

            sioq_cpt::dequant_tile_to_shw(
                w2_e + sg_idx * sg_words, sh_lut12_bf16, sh_w,
                nw, p.state_bits, p.cb, warp_m, r_sg, lane);
            __syncthreads();
            sioq_cpt::mma_full_k128_and_scale(sm_x.x, sh_w, warp_m, r_sg, lane, rn, sc2, acc);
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
                        rel::ex_kloop<1, 2>(acc, r, w, kb, groups, 0, groups, l);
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
                        rel::ex_kloop<1, 1>(acc, r, w, kb, groups, 0, groups, l);
                        rel::down_store<1>(rd, acc, first, npairs, 0, col0, l);
                    });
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
