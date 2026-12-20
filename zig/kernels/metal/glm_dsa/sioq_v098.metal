// SiOQ v0.9.8 Metal kernels for GLM-5.3 (glm_moe_dsa) on Apple Silicon (NAX & SIMD).
// Ports canonical v0.9.8 decode/helper kernels with strict 0-ULP bit-exact parity vs C11
// (-ffp-contract=off) references:
//   - k_sioq_hsq4_g16_decode      (tier=18, scale=8 HSQ4_ROW_U4_G16, M=1..8, odd-N safe, stacked 3D MoE)
//   - k_sioq_hi6_lut64_decode     (tier=23, scale=22 HI6_LUT64_G128, M=1..8, hoisted L1 LUT, odd-N safe)
//   - k_sioq_hi6_g128_decode      (tier=23, scale=12 HI_G128_F16, M=1..8, odd-N safe)
//   - k_sioq_bf16_matvec          (tier=0  BF16 dense matvec/matmul, M>=1, odd-N/odd-K safe, FP32/BF16 in)
//   - k_sioq_hsq4_g16_prefill     (tier=18, scale=8 M>=1, NAX 4.1 64x64 matmul2d + SIMD fallback, 0-ULP)
//   - k_sioq_hi6_lut64_prefill    (tier=23, scale=22 M>=1, NAX 4.1 32x64 matmul2d + SIMD fallback, 0-ULP)
//   - k_sioq_hi6_g128_prefill     (tier=23, scale=12 M>=1, NAX 4.1 32x64 matmul2d + SIMD fallback, 0-ULP)
//   - k_sioq_moe_hsq4_g16_indexed (tier=18, scale=8 stacked 3D routed MoE, odd-N safe, M>=1)
//   - glm_dsa_sioq_moe_combine    (FP32 weighted routed combine + shared expert residual)
//   - glm_dsa_sioq_fwht_quant_blk128 (optional H_128 + per-128 symmetric INT8 quant, FP32/BF16 in)
//   - glm_dsa_sioq_fwht128_f32       (optional H_128 rotation -> FP32, FP32/BF16 in)
//   - glm_dsa_sioq_quant_row_i8      (per-row symmetric INT8 quant for HSQ4-G16)
//   - glm_dsa_sioq_embed_bf16        (lossless BF16 embedding gather -> FP32 hidden state)
//   - glm_dsa_sioq_kvb_hi6_absorb    (HI6 G128 MLA kv_b absorb + q_rope rotation)
//   - glm_dsa_sioq_hi6_g128_uv_proj  (HI6 G128 MLA W_uv per-head output projection)
//
// Compile with MTLMathModeSafe (never contract (a * b) + c across blocks into fma).
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define GLM_DSA_SIOQ_HAS_NAX 1
#endif

#pragma clang fp contract(off)

#define GLM_DSA_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr float GLM_DSA_INV_SQRT128 = 0.088388347648318443f;
constant constexpr uint GLM_DSA_LAT = 512u;
constant constexpr uint GLM_DSA_ROPE = 64u;
constant constexpr uint GLM_DSA_NOPE = 192u;
constant constexpr uint GLM_DSA_QK = GLM_DSA_NOPE + GLM_DSA_ROPE;
constant constexpr uint GLM_DSA_VDIM = 256u;
constant constexpr uint GLM_DSA_KVB_STRIDE = 448u; // NOPE(192) + VDIM(256)

struct SioqV098GemmArgs {
    uint M;
    uint N;
    uint K;
    uint expert_id;    // 0 for dense 2D; [0..num_experts-1] for stacked 3D MoE
    uint num_experts;  // 1 for dense 2D; E for stacked 3D MoE
    uint y_stride;     // 0 => N
    uint col_off;      // output column offset
    uint pad2;
};

struct SioqV098Bf16Args {
    uint M;
    uint N;
    uint K;
    uint x_stride;     // 0 => K
    uint y_stride;     // 0 => N
    uint col_off;
    uint x_is_bf16;    // 0 = FP32, 1 = BF16
    uint pad0;
};

struct SioqV098MoeArgs {
    uint rows;
    uint N;
    uint K;
    uint topk;
    uint slots;        // topk + 1 (last slot reserved for shared expert)
    uint num_experts;
    uint y_stride;     // 0 => N
    uint col_off;      // output column offset (e.g. moe_inter for up_proj)
    uint is_down;      // 0 => gate/up (input row = r), 1 => down (input row = r * slots + k)
    uint pad0;
    uint pad1;
    uint pad2;
};

struct SioqV098MoeCombineArgs {
    uint rows;
    uint width;
    uint topk;
    uint slots;        // topk + 1
    uint y_stride;     // 0 => width
    uint pad0;
    uint pad1;
    uint pad2;
};

struct SioqV098QuantArgs {
    uint rows;
    uint K;
    uint rot_mode;     // 0 = ROT_NONE, 1 = ROT_H128
    uint x_is_bf16;    // 0 = FP32, 1 = BF16
    uint x_stride;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct SioqV098EmbedArgs {
    uint rows;
    uint width;
    uint y_stride;
    uint pad0;
};

struct SioqV098MlaRow {
    uint slot;
    uint pos;
    uint list;
    uint nkeys;
};

struct SioqV098KvbArgs {
    uint rows;
    uint heads;
    uint head0;
    uint q_stride;
    uint rot_mode;     // 0 = ROT_NONE, 1 = ROT_H128 (on latent K=512 input axis)
    uint pad0;
    uint pad1;
    uint pad2;
};

// Precomputed 16x16 = 256-byte exact table for HSQ4-Gauss-G16:
// TAB[(mg-1)*16 + q] == sioq_hsq4_gauss_g16_to_i8(q, mg)
// Zero multiplies, zero branches, zero threadgroup memory, 0-ULP bit-exact.
constant int8_t GLM_DSA_HSQ4_G16_TAB[256] = {
    /* mg= 1 */   -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
    /* mg= 2 */  -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
    /* mg= 3 */  -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
    /* mg= 4 */  -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
    /* mg= 5 */  -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
    /* mg= 6 */  -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
    /* mg= 7 */  -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
    /* mg= 8 */  -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
    /* mg= 9 */  -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
    /* mg=10 */  -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
    /* mg=11 */  -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
    /* mg=12 */  -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
    /* mg=13 */ -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
    /* mg=14 */ -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
    /* mg=15 */ -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
    /* mg=16 */ -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

// ============================================================================
// 1. Half-SIMD & FWHT-128 Helpers
// ============================================================================

inline int32_t glm_dsa_half_simd_sum_i32(int32_t v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float glm_dsa_half_simd_sum_f(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float2 glm_dsa_half_simd_sum2_f(float2 v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float4 glm_dsa_half_simd_sum4_f(float4 v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Orthonormal 128-element Sylvester FWHT across 32 lanes (4 floats/lane). Zero TG memory.
inline void glm_dsa_fwht128_simd(thread float (&v)[4], uint lane) {
    {
        const float a0 = v[0] + v[1], b0 = v[0] - v[1];
        const float a1 = v[2] + v[3], b1 = v[2] - v[3];
        v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
    }
    {
        const float a0 = v[0] + v[2], b0 = v[0] - v[2];
        const float a1 = v[1] + v[3], b1 = v[1] - v[3];
        v[0] = a0; v[2] = b0; v[1] = a1; v[3] = b1;
    }
    #pragma clang loop unroll(full)
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        const bool hi = (lane & mask) != 0u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const float other = simd_shuffle_xor(v[i], mask);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) v[i] *= GLM_DSA_INV_SQRT128;
}

inline float2 glm_dsa_sioq_rope(float x0, float x1, uint pos, const device float* inv, uint i) {
    const float ang = float(pos) * inv[i];
    const float c = precise::cos(ang), s = precise::sin(ang);
    return float2(fma(x0, c, -(x1 * s)), fma(x1, c, x0 * s));
}

// ============================================================================
// 2. Activation Rotation & Symmetric INT8 Quantization Helpers
// ============================================================================

// Optional SplitMix64 sign flip + FWHT-128 -> FP32 (for HSQ4-G16 row-quant input).
// Grid: (K / 128, rows, 1), TG: (32, 1, 1). Zero TG memory.
[[kernel]] void glm_dsa_sioq_fwht128_f32(
    const device uchar*  x_raw  [[buffer(0)]],
    const device int8_t* signs  [[buffer(1)]],
    device float*        x_rot  [[buffer(2)]],
    constant SioqV098QuantArgs& a [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
    const uint blk = tgid.x;
    const uint row = tgid.y;
    if (row >= a.rows || (blk * 128u) >= a.K) return;
    const uint k0 = blk * 128u + lane * 4u;
    const size_t src_off = size_t(row) * a.x_stride + k0;
    float v[4];
    if (a.x_is_bf16 != 0u) {
        const device bfloat* xp = (const device bfloat*)x_raw + src_off;
        v[0] = float(xp[0]); v[1] = float(xp[1]); v[2] = float(xp[2]); v[3] = float(xp[3]);
    } else {
        const float4 xf = *(const device float4*)((const device float*)x_raw + src_off);
        v[0] = xf.x; v[1] = xf.y; v[2] = xf.z; v[3] = xf.w;
    }
    if (a.rot_mode == 1u) {
        const char4 s4 = *(const device char4*)(signs + k0);
        v[0] *= float(s4.x); v[1] *= float(s4.y); v[2] *= float(s4.z); v[3] *= float(s4.w);
        glm_dsa_fwht128_simd(v, lane);
    }
    *(device float4*)(x_rot + size_t(row) * a.K + k0) = float4(v[0], v[1], v[2], v[3]);
}

// Per-row symmetric INT8 quantization for HSQ4-G16 (matches C11 sioq_quant_i8_row).
// Grid: (rows, 1, 1), TG: (256, 1, 1).
[[kernel]] void glm_dsa_sioq_quant_row_i8(
    const device float*  x_in      [[buffer(0)]],
    device int8_t*       act_i8    [[buffer(1)]],
    device float*        act_scale [[buffer(2)]],
    constant SioqV098QuantArgs& a  [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
    const uint row = tgid.x;
    if (row >= a.rows) return;
    threadgroup float s_max[8];
    const device float* xr = x_in + size_t(row) * a.K;
    device int8_t* qr = act_i8 + size_t(row) * a.K;
    float amax = 0.0f;
    for (uint k = tid * 4u; k < a.K; k += 1024u) {
        const float4 v = *(const device float4*)(xr + k);
        amax = metal::max(amax, metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)),
                                           metal::max(metal::fabs(v.z), metal::fabs(v.w))));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = 0.0f;
    if (sg == 0u) {
        const float vm = (lane < 8u) ? s_max[lane] : 0.0f;
        row_max = simd_max(vm);
        if (lane == 0u) {
            s_max[0] = row_max;
            act_scale[row] = (row_max > 0.0f) ? (row_max / 127.0f) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = (s_max[0] > 0.0f) ? (s_max[0] / 127.0f) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (uint k = tid * 4u; k < a.K; k += 1024u) {
        const float4 v = *(const device float4*)(xr + k);
        const char4 q4 = char4(
            int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
        *(device char4*)(qr + k) = q4;
    }
}

// Fused optional H_128 + per-128-block symmetric INT8 quantization (for HI6_LUT64 & HI6).
// Grid: (K / 128, rows, 1), TG: (32, 1, 1). Zero TG memory, zero TG barriers.
[[kernel]] void glm_dsa_sioq_fwht_quant_blk128(
    const device uchar*  x_raw       [[buffer(0)]],
    const device int8_t* signs       [[buffer(1)]],
    device int8_t*       act_i8      [[buffer(2)]],
    device float*        act_scales  [[buffer(3)]],
    constant SioqV098QuantArgs& a    [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]]) {
    const uint blk = tgid.x;
    const uint row = tgid.y;
    const uint nb = a.K >> 7u;
    if (row >= a.rows || blk >= nb) return;
    const uint k0 = blk * 128u + lane * 4u;
    const size_t src_off = size_t(row) * a.x_stride + k0;
    float v[4];
    if (a.x_is_bf16 != 0u) {
        const device bfloat* xp = (const device bfloat*)x_raw + src_off;
        v[0] = float(xp[0]); v[1] = float(xp[1]); v[2] = float(xp[2]); v[3] = float(xp[3]);
    } else {
        const float4 xf = *(const device float4*)((const device float*)x_raw + src_off);
        v[0] = xf.x; v[1] = xf.y; v[2] = xf.z; v[3] = xf.w;
    }
    if (a.rot_mode == 1u) {
        const char4 s4 = *(const device char4*)(signs + k0);
        v[0] *= float(s4.x); v[1] *= float(s4.y); v[2] *= float(s4.z); v[3] *= float(s4.w);
        glm_dsa_fwht128_simd(v, lane);
    }
    float amax = metal::max(metal::max(metal::fabs(v[0]), metal::fabs(v[1])),
                            metal::max(metal::fabs(v[2]), metal::fabs(v[3])));
    amax = simd_max(amax);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) act_scales[size_t(row) * nb + blk] = sc;
    const char4 q4 = char4(
        int8_t(metal::clamp(int(metal::rint(v[0] * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v[1] * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v[2] * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v[3] * inv_sc)), -127, 127)));
    *(device char4*)(act_i8 + size_t(row) * a.K + k0) = q4;
}

// ============================================================================
// 3. v0.9.8 HSQ4-Gauss-G16-U4 Decode (M=1..8, scale_mode=8, 0-ULP vs C11)
//    Ported from sioq/metal/sioq_hi_kernels.metal (bcb8855):
//      8 rows/TG, 2 rows/SG, odd-N active-lane safe, zero TG memory/barriers.
//    Supports stacked 3D MoE banks cleanly via separate super_f16 & sub_u4 buffers.
//    Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1)
// ============================================================================

inline void glm_dsa_hsq4_g16_unpack16_f4(
    const constant int8_t* rl,
    uint32_t c0,
    uint32_t c1,
    thread float4& w0,
    thread float4& w1,
    thread float4& w2,
    thread float4& w3) {
    w0 = float4(float(rl[(c0 >>  0u) & 0x0Fu]), float(rl[(c0 >>  4u) & 0x0Fu]),
                float(rl[(c0 >>  8u) & 0x0Fu]), float(rl[(c0 >> 12u) & 0x0Fu]));
    w1 = float4(float(rl[(c0 >> 16u) & 0x0Fu]), float(rl[(c0 >> 20u) & 0x0Fu]),
                float(rl[(c0 >> 24u) & 0x0Fu]), float(rl[(c0 >> 28u) & 0x0Fu]));
    w2 = float4(float(rl[(c1 >>  0u) & 0x0Fu]), float(rl[(c1 >>  4u) & 0x0Fu]),
                float(rl[(c1 >>  8u) & 0x0Fu]), float(rl[(c1 >> 12u) & 0x0Fu]));
    w3 = float4(float(rl[(c1 >> 16u) & 0x0Fu]), float(rl[(c1 >> 20u) & 0x0Fu]),
                float(rl[(c1 >> 24u) & 0x0Fu]), float(rl[(c1 >> 28u) & 0x0Fu]));
}

template <uint TM>
inline void glm_dsa_hsq4_g16_decode_impl(
    const device int8_t*  act_i8,
    const device float*   act_scale,
    const device uint4*   wc_row4,
    const device uint8_t* ws_row,
    float                 sup,
    device float*         out_C,
    uint N, uint K, uint y_stride, uint col_off, uint n_b32, uint n, bool valid_n, uint l16) {
    const uint ld = (y_stride != 0u) ? y_stride : N;
    int32_t acc[TM];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < TM; ++m) acc[m] = 0;

    for (uint b32 = l16; b32 < n_b32; b32 += 16u) {
        const uint4 cp = valid_n ? wc_row4[b32] : uint4(0u);
        const uint8_t sp = valid_n ? ws_row[b32] : 0u;
        const uint ko = b32 * 32u;

        // Group 0: first 16 weights (32 * 127 * 124 = 503,936 < 2^19 << 2^24 => exact FP32 int)
        {
            const constant int8_t* rl0 = GLM_DSA_HSQ4_G16_TAB + (uint32_t(sp & 0x0Fu) << 4u);
            float4 w0, w1, w2, w3;
            glm_dsa_hsq4_g16_unpack16_f4(rl0, cp.x, cp.y, w0, w1, w2, w3);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < TM; ++m) {
                const uint4 a0 = *(const device uint4*)(act_i8 + size_t(m) * K + ko);
                const float d0 =
                    (metal::dot(float4(as_type<char4>(a0.x)), w0) +
                     metal::dot(float4(as_type<char4>(a0.y)), w1)) +
                    (metal::dot(float4(as_type<char4>(a0.z)), w2) +
                     metal::dot(float4(as_type<char4>(a0.w)), w3));
                acc[m] += int32_t(d0);
            }
        }
        // Group 1: second 16 weights
        {
            const constant int8_t* rl1 = GLM_DSA_HSQ4_G16_TAB + (uint32_t(sp >> 4u) << 4u);
            float4 w0, w1, w2, w3;
            glm_dsa_hsq4_g16_unpack16_f4(rl1, cp.z, cp.w, w0, w1, w2, w3);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < TM; ++m) {
                const uint4 a1 = *(const device uint4*)(act_i8 + size_t(m) * K + ko + 16u);
                const float d1 =
                    (metal::dot(float4(as_type<char4>(a1.x)), w0) +
                     metal::dot(float4(as_type<char4>(a1.y)), w1)) +
                    (metal::dot(float4(as_type<char4>(a1.z)), w2) +
                     metal::dot(float4(as_type<char4>(a1.w)), w3));
                acc[m] += int32_t(d1);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < TM; ++m) {
        const int32_t sum = glm_dsa_half_simd_sum_i32(acc[m]);
        if (valid_n && l16 == 0u) {
            out_C[size_t(m) * ld + col_off + n] = (float(sum) * act_scale[m]) * sup;
        }
    }
}

[[kernel]] void k_sioq_hsq4_g16_decode(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device half*    super_f16   [[buffer(3)]],
    const device uint8_t* sub_u4      [[buffer(4)]],
    device float*         out_C       [[buffer(5)]],
    constant SioqV098GemmArgs& a      [[buffer(6)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
    if (a.M == 0u || a.M > 8u || a.K == 0u || (a.K & 127u) != 0u) return;

    const uint half_sg   = lane >> 4u;
    const uint l16       = lane & 15u;
    const uint n_sg_base = tgid.x * 8u + sg * 2u;
    if (n_sg_base >= a.N) return;
    const uint n         = n_sg_base + half_sg;
    const bool valid_n   = (n < a.N);
    const uint n_safe    = valid_n ? n : 0u;

    const uint K = a.K;
    const uint n_b32 = K >> 5u;
    const size_t row_base = size_t(a.expert_id) * size_t(a.N) + size_t(n_safe);
    const device uint4*   wc_row4 = (const device uint4*)(hsq_codes + row_base * size_t(K >> 1u));
    const device uint8_t* ws_row  = sub_u4 + row_base * size_t(n_b32);
    const float sup = valid_n ? float(super_f16[row_base]) : 0.0f;

    switch (a.M) {
        case 1u: glm_dsa_hsq4_g16_decode_impl<1u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, a.y_stride, a.col_off, n_b32, n, valid_n, l16); break;
        case 2u: glm_dsa_hsq4_g16_decode_impl<2u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, a.y_stride, a.col_off, n_b32, n, valid_n, l16); break;
        case 3u: glm_dsa_hsq4_g16_decode_impl<3u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, a.y_stride, a.col_off, n_b32, n, valid_n, l16); break;
        case 4u: glm_dsa_hsq4_g16_decode_impl<4u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, a.y_stride, a.col_off, n_b32, n, valid_n, l16); break;
        case 5u: glm_dsa_hsq4_g16_decode_impl<5u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, a.y_stride, a.col_off, n_b32, n, valid_n, l16); break;
        case 6u: glm_dsa_hsq4_g16_decode_impl<6u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, a.y_stride, a.col_off, n_b32, n, valid_n, l16); break;
        case 7u: glm_dsa_hsq4_g16_decode_impl<7u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, a.y_stride, a.col_off, n_b32, n, valid_n, l16); break;
        default: glm_dsa_hsq4_g16_decode_impl<8u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, a.y_stride, a.col_off, n_b32, n, valid_n, l16); break;
    }
}

// ============================================================================
// 4. Hoisted HI6_LUT64 (scale=22) & Uniform HI6 G128 (scale=12) Decode (M=1..8)
//    Ported from glm_hint.metal (c1f1eabec5) / sioq_hi_kernels.metal (d987ec2):
//      8 rows/TG, 2 rows/SG, odd-N active-lane safe, L1 LUT, zero TG mem/barriers,
//      kb unroll-2 for M<=4, exact FP32 dot/fma (<=2^21 << 2^24 => 0-ULP).
//    Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1)
// ============================================================================

template <bool IS_LUT64>
inline void glm_dsa_hi6_unpack_f4(
    const device int8_t* lut,
    uint32_t l32,
    uint32_t h16,
    thread float4& w0,
    thread float4& w1) {
    const uint32_t u0 = ((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u);
    const uint32_t u1 = ((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u);
    const uint32_t u2 = ((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u);
    const uint32_t u3 = ((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u);
    const uint32_t u4 = ((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u);
    const uint32_t u5 = ((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u);
    const uint32_t u6 = ((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u);
    const uint32_t u7 = ((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u);
    if constexpr (IS_LUT64) {
        w0 = float4(float(lut[u0]), float(lut[u1]), float(lut[u2]), float(lut[u3]));
        w1 = float4(float(lut[u4]), float(lut[u5]), float(lut[u6]), float(lut[u7]));
    } else {
        w0 = float4(
            float(int8_t(((u0 & 0x3Fu) << 2u) ^ 0x80u)),
            float(int8_t(((u1 & 0x3Fu) << 2u) ^ 0x80u)),
            float(int8_t(((u2 & 0x3Fu) << 2u) ^ 0x80u)),
            float(int8_t(((u3 & 0x3Fu) << 2u) ^ 0x80u)));
        w1 = float4(
            float(int8_t(((u4 & 0x3Fu) << 2u) ^ 0x80u)),
            float(int8_t(((u5 & 0x3Fu) << 2u) ^ 0x80u)),
            float(int8_t(((u6 & 0x3Fu) << 2u) ^ 0x80u)),
            float(int8_t(((u7 & 0x3Fu) << 2u) ^ 0x80u)));
    }
}

template <uint TM, bool UNROLL2, bool IS_LUT64>
inline void glm_dsa_hi6_decode_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales_b,
    const device uint32_t* lo4_32,
    const device uint16_t* hi2_16,
    const device half*     s_row,
    const device int8_t*   lut,
    device float*          out_C,
    uint N, uint K, uint y_stride, uint col_off, uint nb, uint n, bool valid_n, uint l16) {
    const uint ld = (y_stride != 0u) ? y_stride : N;
    float facc[TM];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < TM; ++m) facc[m] = 0.0f;

    uint kb = 0u;
    if constexpr (UNROLL2) {
        for (; kb + 1u < nb; kb += 2u) {
            const uint ko0 = kb * 128u + l16 * 8u;
            const uint ko1 = ko0 + 128u;
            const uint32_t l0 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
            const uint32_t h0 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
            const uint32_t l1 = valid_n ? lo4_32[(kb + 1u) * 16u + l16] : 0u;
            const uint32_t h1 = valid_n ? uint(hi2_16[(kb + 1u) * 16u + l16]) : 0u;
            float4 w00, w01, w10, w11;
            glm_dsa_hi6_unpack_f4<IS_LUT64>(lut, l0, h0, w00, w01);
            glm_dsa_hi6_unpack_f4<IS_LUT64>(lut, l1, h1, w10, w11);
            const float ws0 = valid_n ? float(s_row[kb]) : 0.0f;
            const float ws1 = valid_n ? float(s_row[kb + 1u]) : 0.0f;

            float d0[TM], d1[TM];
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < TM; ++m) {
                const uint2 au0 = *(const device uint2*)(act_i8 + size_t(m) * K + ko0);
                d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
                        metal::dot(float4(as_type<char4>(au0.y)), w01);
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < TM; ++m) {
                const uint2 au1 = *(const device uint2*)(act_i8 + size_t(m) * K + ko1);
                d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
                        metal::dot(float4(as_type<char4>(au1.y)), w11);
            }

            uint mi = 0u;
            #pragma clang loop unroll(full)
            for (; mi + 4u <= TM; mi += 4u) {
                const float4 s0 = glm_dsa_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
                const float4 s1 = glm_dsa_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
                d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
                d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
            }
            #pragma clang loop unroll(full)
            for (; mi + 2u <= TM; mi += 2u) {
                const float2 s0 = glm_dsa_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
                const float2 s1 = glm_dsa_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
                d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
                d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
            }
            if (mi < TM) {
                d0[mi] = glm_dsa_half_simd_sum_f(d0[mi]);
                d1[mi] = glm_dsa_half_simd_sum_f(d1[mi]);
            }

            #pragma clang loop unroll(full)
            for (uint m = 0u; m < TM; ++m) {
                facc[m] += (d0[m] * act_scales_b[size_t(m) * nb + kb]) * ws0;
                facc[m] += (d1[m] * act_scales_b[size_t(m) * nb + kb + 1u]) * ws1;
            }
        }
    }

    for (; kb < nb; ++kb) {
        const uint ko = kb * 128u + l16 * 8u;
        const uint32_t l32 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
        const uint32_t h16 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
        float4 w0, w1;
        glm_dsa_hi6_unpack_f4<IS_LUT64>(lut, l32, h16, w0, w1);
        const float ws = valid_n ? float(s_row[kb]) : 0.0f;

        float ds[TM];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < TM; ++m) {
            const uint2 au = *(const device uint2*)(act_i8 + size_t(m) * K + ko);
            ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
                    metal::dot(float4(as_type<char4>(au.y)), w1);
        }

        uint mi = 0u;
        #pragma clang loop unroll(full)
        for (; mi + 4u <= TM; mi += 4u) {
            const float4 s4 = glm_dsa_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
            ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
        }
        #pragma clang loop unroll(full)
        for (; mi + 2u <= TM; mi += 2u) {
            const float2 s2 = glm_dsa_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
            ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
        }
        if (mi < TM) {
            ds[mi] = glm_dsa_half_simd_sum_f(ds[mi]);
        }

        #pragma clang loop unroll(full)
        for (uint m = 0u; m < TM; ++m) {
            facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
        }
    }

    if (valid_n && l16 == 0u) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < TM; ++m) out_C[size_t(m) * ld + col_off + n] = facc[m];
    }
}

template <bool IS_LUT64>
inline void glm_dsa_hi6_dispatch(
    const device int8_t*  act_i8,
    const device float*   act_scales_b,
    const device uint8_t* codes,
    const device uint8_t* scales_packed,
    device float*         out_C,
    constant SioqV098GemmArgs& a,
    uint3 tgid, uint sg, uint lane) {
    if (a.M == 0u || a.M > 8u || a.K == 0u || (a.K & 127u) != 0u) return;
    const device int8_t* lut = (const device int8_t*)scales_packed;

    const uint half_sg   = lane >> 4u;
    const uint l16       = lane & 15u;
    const uint n_sg_base = tgid.x * 8u + sg * 2u;
    if (n_sg_base >= a.N) return;
    const uint n         = n_sg_base + half_sg;
    const bool valid_n   = (n < a.N);
    const uint n_safe    = valid_n ? n : 0u;

    const uint K = a.K;
    const uint nb = K >> 7u;
    const uint lo_bytes = K >> 1u;
    const uint row_bytes = lo_bytes + (K >> 2u);
    const device uint32_t* lo4_32 = (const device uint32_t*)(codes + size_t(n_safe) * row_bytes);
    const device uint16_t* hi2_16 = (const device uint16_t*)(codes + size_t(n_safe) * row_bytes + lo_bytes);
    const device half*     s_row  = (const device half*)(IS_LUT64 ? (scales_packed + 64u) : scales_packed) + size_t(n_safe) * nb;

    switch (a.M) {
        case 1u: glm_dsa_hi6_decode_impl<1u, true,  IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, a.y_stride, a.col_off, nb, n, valid_n, l16); break;
        case 2u: glm_dsa_hi6_decode_impl<2u, true,  IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, a.y_stride, a.col_off, nb, n, valid_n, l16); break;
        case 3u: glm_dsa_hi6_decode_impl<3u, true,  IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, a.y_stride, a.col_off, nb, n, valid_n, l16); break;
        case 4u: glm_dsa_hi6_decode_impl<4u, true,  IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, a.y_stride, a.col_off, nb, n, valid_n, l16); break;
        case 5u: glm_dsa_hi6_decode_impl<5u, false, IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, a.y_stride, a.col_off, nb, n, valid_n, l16); break;
        case 6u: glm_dsa_hi6_decode_impl<6u, false, IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, a.y_stride, a.col_off, nb, n, valid_n, l16); break;
        case 7u: glm_dsa_hi6_decode_impl<7u, false, IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, a.y_stride, a.col_off, nb, n, valid_n, l16); break;
        default: glm_dsa_hi6_decode_impl<8u, false, IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, a.y_stride, a.col_off, nb, n, valid_n, l16); break;
    }
}

[[kernel]] void k_sioq_hi6_lut64_decode(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant SioqV098GemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
    glm_dsa_hi6_dispatch<true>(act_i8, act_scales_b, codes, scales_packed, out_C, a, tgid, sg, lane);
}

[[kernel]] void k_sioq_hi6_g128_decode(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant SioqV098GemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
    glm_dsa_hi6_dispatch<false>(act_i8, act_scales_b, codes, scales_packed, out_C, a, tgid, sg, lane);
}

// ============================================================================
// 5. Lossless BF16 Embedding & HI6 G128 MLA kv_b Helpers
// ============================================================================

[[kernel]] void glm_dsa_sioq_embed_bf16(
    const device uint*   ids   [[buffer(0)]],
    const device bfloat* table [[buffer(1)]],
    constant SioqV098EmbedArgs& a [[buffer(2)]],
    device float*        out_h [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]) {
    const uint r = tgid.x;
    if (r >= a.rows) return;
    const uint id = ids[r];
    const device bfloat* src = table + size_t(id) * a.width;
    device float* dst = out_h + size_t(r) * a.y_stride;
    for (uint i = tid; i < a.width; i += 256u) {
        dst[i] = float(src[i]);
    }
}

// Decode a single uniform HI6 G128 weight element at (row, col) for K multiple of 128.
inline float glm_dsa_hi6_g128_elem(
    const device uint8_t* codes,
    const device half*    scales,
    uint row, uint col, uint K) {
    const uint nb = K >> 7u;
    const uint lo_bytes = K >> 1u;
    const uint row_bytes = lo_bytes + (K >> 2u);
    const device uint8_t* lo4 = codes + size_t(row) * row_bytes;
    const device uint8_t* hi2 = lo4 + lo_bytes;
    const uint lo_b = lo4[col >> 1u];
    const uint lo_n = ((col & 1u) != 0u) ? (lo_b >> 4u) : (lo_b & 0x0Fu);
    const uint hi_b = hi2[col >> 2u];
    const uint hi_2 = (hi_b >> ((col & 3u) * 2u)) & 3u;
    const uint u = lo_n | (hi_2 << 4u);
    const float w_i8 = float(int8_t(((u & 0x3Fu) << 2u) ^ 0x80u));
    return w_i8 * float(scales[size_t(row) * nb + (col >> 7u)]);
}

// Absorb W_uk (HI6 G128, optional H_128 on latent K=512 axis) into qlat[r, h, c] and rope q_rope.
// When rot_mode == 1, applies inverse (H_128 * diag(D_R)) to each 128-element latent block.
// Grid: (4, heads, rows), TG: (128, 1, 1) -> 1 thread per latent col c in [0..511].
[[kernel]] void glm_dsa_sioq_kvb_hi6_absorb(
    const device float*   q        [[buffer(0)]],
    const device uint8_t* kvb_c    [[buffer(1)]],
    const device half*    kvb_s    [[buffer(2)]],
    const device int8_t*  signs    [[buffer(3)]],
    const device SioqV098MlaRow* rows [[buffer(4)]],
    const device float*   inv      [[buffer(5)]],
    constant SioqV098KvbArgs& a    [[buffer(6)]],
    device float*         qlat     [[buffer(7)]],
    device float*         qrope    [[buffer(8)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
    const uint cb = tgid.x;
    const uint h  = tgid.y;
    const uint r  = tgid.z;
    if (r >= a.rows || h >= a.heads) return;
    const uint hg = a.head0 + h;
    const uint c = cb * 128u + tid;

    threadgroup float qs[GLM_DSA_NOPE];
    threadgroup float y_blk[128];
    for (uint i = tid; i < GLM_DSA_NOPE; i += 128u) {
        qs[i] = q[size_t(r) * a.q_stride + size_t(h) * GLM_DSA_QK + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint d = 0u; d < GLM_DSA_NOPE; ++d) {
        const float w = glm_dsa_hi6_g128_elem(kvb_c, kvb_s, GLM_DSA_KVB_STRIDE * hg + d, c, GLM_DSA_LAT);
        acc = fma(w, qs[d], acc);
    }

    if (a.rot_mode == 1u) {
        y_blk[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v[4];
            const uint off = lane * 4u;
            v[0] = y_blk[off + 0u];
            v[1] = y_blk[off + 1u];
            v[2] = y_blk[off + 2u];
            v[3] = y_blk[off + 3u];
            glm_dsa_fwht128_simd(v, lane);
            const char4 s4 = *(const device char4*)(signs + cb * 128u + off);
            y_blk[off + 0u] = v[0] * float(s4.x);
            y_blk[off + 1u] = v[1] * float(s4.y);
            y_blk[off + 2u] = v[2] * float(s4.z);
            y_blk[off + 3u] = v[3] * float(s4.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc = y_blk[tid];
    }

    qlat[(size_t(r) * a.heads + h) * GLM_DSA_LAT + c] = acc;

    if (cb == 0u && tid < (GLM_DSA_ROPE / 2u)) {
        const device float* xp = q + size_t(r) * a.q_stride + size_t(h) * GLM_DSA_QK + GLM_DSA_NOPE;
        const float2 o = glm_dsa_sioq_rope(xp[2u * tid], xp[2u * tid + 1u], rows[r].pos, inv, tid);
        qrope[(size_t(r) * a.heads + h) * GLM_DSA_ROPE + tid] = o.x;
        qrope[(size_t(r) * a.heads + h) * GLM_DSA_ROPE + (GLM_DSA_ROPE / 2u) + tid] = o.y;
    }
}

// Unabsorb / W_uv projection (HI6 G128, optional H_128 on latent K=512 input axis):
// o[r, h, v] = sum_c W_uv[h, v, c] * olat[r, h, c].
// Grid: (2, heads, rows), TG: (128, 1, 1) -> 1 thread per output dim v in [0..255].
[[kernel]] void glm_dsa_sioq_hi6_g128_uv_proj(
    const device float*   olat   [[buffer(0)]],
    const device uint8_t* kvb_c  [[buffer(1)]],
    const device half*    kvb_s  [[buffer(2)]],
    const device int8_t*  signs  [[buffer(3)]],
    constant SioqV098KvbArgs& a  [[buffer(4)]],
    device float*         out_o  [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
    const uint vb = tgid.x;
    const uint h  = tgid.y;
    const uint r  = tgid.z;
    if (r >= a.rows || h >= a.heads) return;
    const uint hg = a.head0 + h;
    const uint v = vb * 128u + tid;
    if (v >= GLM_DSA_VDIM) return;
    const device float* xr = olat + (size_t(r) * a.heads + h) * GLM_DSA_LAT;
    threadgroup float x_rot[GLM_DSA_LAT];
    for (uint i = tid; i < GLM_DSA_LAT; i += 128u) x_rot[i] = xr[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.rot_mode == 1u) {
        if (sg < 4u) {
            const uint b0 = sg * 128u;
            const uint off = lane * 4u;
            const char4 s4 = *(const device char4*)(signs + b0 + off);
            float vec[4] = {
                x_rot[b0 + off + 0u] * float(s4.x),
                x_rot[b0 + off + 1u] * float(s4.y),
                x_rot[b0 + off + 2u] * float(s4.z),
                x_rot[b0 + off + 3u] * float(s4.w),
            };
            glm_dsa_fwht128_simd(vec, lane);
            x_rot[b0 + off + 0u] = vec[0];
            x_rot[b0 + off + 1u] = vec[1];
            x_rot[b0 + off + 2u] = vec[2];
            x_rot[b0 + off + 3u] = vec[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint w_row = GLM_DSA_KVB_STRIDE * hg + GLM_DSA_NOPE + v;
    float acc = 0.0f;
    for (uint c = 0u; c < GLM_DSA_LAT; ++c) {
        const float w = glm_dsa_hi6_g128_elem(kvb_c, kvb_s, w_row, c, GLM_DSA_LAT);
        acc = fma(w, x_rot[c], acc);
    }
    out_o[(size_t(r) * a.heads + h) * GLM_DSA_VDIM + v] = acc;
}

// ============================================================================
// 6. Lossless BF16 Dense Matvec / Matmul (router, indexer.weights_proj, MTP eh_proj)
//    Supports any M >= 1, odd N, odd K, FP32 or BF16 input -> FP32 output.
//    Strict #pragma clang fp contract(off) + deterministic half-SIMD XOR tree.
//    Grid: (ceil(N/8), M, 1), TG: (128, 1, 1).
// ============================================================================

[[kernel]] void k_sioq_bf16_matvec(
    const device uchar*  x_raw [[buffer(0)]],
    const device bfloat* w_bf16 [[buffer(1)]],
    device float*        out_C [[buffer(2)]],
    constant SioqV098Bf16Args& a [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
    const uint row = tgid.y;
    if (row >= a.M || a.K == 0u || a.N == 0u) return;

    const uint half_sg   = lane >> 4u;
    const uint l16       = lane & 15u;
    const uint n_sg_base = tgid.x * 8u + sg * 2u;
    if (n_sg_base >= a.N) return;
    const uint n         = n_sg_base + half_sg;
    const bool valid_n   = (n < a.N);
    const uint n_safe    = valid_n ? n : 0u;

    const uint x_stride = (a.x_stride != 0u) ? a.x_stride : a.K;
    const uint y_stride = (a.y_stride != 0u) ? a.y_stride : a.N;
    const size_t x_off  = size_t(row) * size_t(x_stride);
    const device bfloat* wr = w_bf16 + size_t(n_safe) * size_t(a.K);

    float acc = 0.0f;
    if (a.x_is_bf16 != 0u) {
        const device bfloat* xr = (const device bfloat*)x_raw + x_off;
        for (uint k = l16; k < a.K; k += 16u) {
            const float xv = float(xr[k]);
            const float wv = valid_n ? float(wr[k]) : 0.0f;
            acc = acc + xv * wv;
        }
    } else {
        const device float* xr = (const device float*)x_raw + x_off;
        for (uint k = l16; k < a.K; k += 16u) {
            const float xv = xr[k];
            const float wv = valid_n ? float(wr[k]) : 0.0f;
            acc = acc + xv * wv;
        }
    }

    const float sum = glm_dsa_half_simd_sum_f(acc);
    if (valid_n && l16 == 0u) {
        out_C[size_t(row) * size_t(y_stride) + size_t(a.col_off) + size_t(n)] = sum;
    }
}

// ============================================================================
// 7. Stacked 3D Routed MoE HSQ4-G16 Kernel (M >= 1, odd-N safe, 0-ULP int32_t dot)
//    Runs active routed slots [0..rows*topk), leaving slot `topk` for shared expert.
//    Grid: (ceil(N/8), rows * topk, 1), TG: (128, 1, 1).
// ============================================================================

[[kernel]] void k_sioq_moe_hsq4_g16_indexed(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device half*    super_f16   [[buffer(3)]],
    const device uint8_t* sub_u4      [[buffer(4)]],
    const device int*     pick        [[buffer(5)]],
    device float*         out_C       [[buffer(6)]],
    constant SioqV098MoeArgs& a       [[buffer(7)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
    const uint active_idx = tgid.y;
    const uint total_active = a.rows * a.topk;
    if (active_idx >= total_active || a.K == 0u || (a.K & 127u) != 0u) return;

    const uint half_sg   = lane >> 4u;
    const uint l16       = lane & 15u;
    const uint n_sg_base = tgid.x * 8u + sg * 2u;
    if (n_sg_base >= a.N) return;
    const uint n         = n_sg_base + half_sg;
    const bool valid_n   = (n < a.N);
    const uint n_safe    = valid_n ? n : 0u;

    const uint exp_id = uint(pick[active_idx]);
    if (exp_id >= a.num_experts) return;

    const uint r = active_idx / a.topk;
    const uint k = active_idx % a.topk;
    const uint dst_slot = r * a.slots + k;
    const uint in_row = (a.is_down != 0u) ? dst_slot : r;
    const uint K = a.K;
    const uint n_b32 = K >> 5u;
    const uint y_stride = (a.y_stride != 0u) ? a.y_stride : a.N;
    const size_t row_base = size_t(exp_id) * size_t(a.N) + size_t(n_safe);
    const device uint4*   wc_row4 = (const device uint4*)(hsq_codes + row_base * size_t(K >> 1u));
    const device uint8_t* ws_row  = sub_u4 + row_base * size_t(n_b32);
    const float sup = valid_n ? float(super_f16[row_base]) : 0.0f;
    const device int8_t* a_row = act_i8 + size_t(in_row) * size_t(K);

    int32_t acc = 0;
    for (uint b32 = l16; b32 < n_b32; b32 += 16u) {
        const uint4 cp = valid_n ? wc_row4[b32] : uint4(0u);
        const uint8_t sp = valid_n ? ws_row[b32] : 0u;
        const uint ko = b32 * 32u;
        {
            const constant int8_t* rl0 = GLM_DSA_HSQ4_G16_TAB + (uint32_t(sp & 0x0Fu) << 4u);
            float4 w0, w1, w2, w3;
            glm_dsa_hsq4_g16_unpack16_f4(rl0, cp.x, cp.y, w0, w1, w2, w3);
            const uint4 a0 = *(const device uint4*)(a_row + ko);
            const float d0 =
                (metal::dot(float4(as_type<char4>(a0.x)), w0) +
                 metal::dot(float4(as_type<char4>(a0.y)), w1)) +
                (metal::dot(float4(as_type<char4>(a0.z)), w2) +
                 metal::dot(float4(as_type<char4>(a0.w)), w3));
            acc += int32_t(d0);
        }
        {
            const constant int8_t* rl1 = GLM_DSA_HSQ4_G16_TAB + (uint32_t(sp >> 4u) << 4u);
            float4 w0, w1, w2, w3;
            glm_dsa_hsq4_g16_unpack16_f4(rl1, cp.z, cp.w, w0, w1, w2, w3);
            const uint4 a1 = *(const device uint4*)(a_row + ko + 16u);
            const float d1 =
                (metal::dot(float4(as_type<char4>(a1.x)), w0) +
                 metal::dot(float4(as_type<char4>(a1.y)), w1)) +
                (metal::dot(float4(as_type<char4>(a1.z)), w2) +
                 metal::dot(float4(as_type<char4>(a1.w)), w3));
            acc += int32_t(d1);
        }
    }

    const int32_t sum = glm_dsa_half_simd_sum_i32(acc);
    if (valid_n && l16 == 0u) {
        out_C[size_t(dst_slot) * size_t(y_stride) + size_t(a.col_off) + size_t(n)] =
            (float(sum) * act_scale[in_row]) * sup;
    }
}

// Combine routed expert outputs (weighted by wts[r, k]) + shared expert output into out_y[r, c].
// Grid: (ceil(width/256), rows, 1), TG: (256, 1, 1).
[[kernel]] void glm_dsa_sioq_moe_combine(
    const device float* z_routed   [[buffer(0)]],
    const device float* wts        [[buffer(1)]],
    const device float* shared_out [[buffer(2)]],
    device float*       out_y      [[buffer(3)]],
    constant SioqV098MoeCombineArgs& a [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]]) {
    const uint r = tgid.y;
    const uint c = tgid.x * 256u + tid;
    if (r >= a.rows || c >= a.width) return;
    const uint y_stride = (a.y_stride != 0u) ? a.y_stride : a.width;
    float acc = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
        const float w = wts[size_t(r) * size_t(a.topk) + size_t(k)];
        const float v = z_routed[size_t(r * a.slots + k) * size_t(a.width) + size_t(c)];
        acc = acc + w * v;
    }
    acc = acc + shared_out[size_t(r) * size_t(a.width) + size_t(c)];
    out_y[size_t(r) * size_t(y_stride) + size_t(c)] = acc;
}

// ============================================================================
// 8. M > 8 Prefill Kernels (Metal 4.1 NAX matmul2d + Exact SIMD Fallback)
//    Strict #pragma clang fp contract(off), odd-M / odd-N safe, FP32 output.
//      - k_sioq_hsq4_g16_prefill  (64x64 NAX / SIMD exact int32_t acc -> 0-ULP)
//      - k_sioq_hi6_lut64_prefill (32x64 NAX / SIMD per-block FP32 acc -> 0-ULP)
//      - k_sioq_hi6_g128_prefill  (32x64 NAX / SIMD per-block FP32 acc -> 0-ULP)
// ============================================================================

#if defined(GLM_DSA_SIOQ_HAS_NAX)
inline void glm_dsa_nax_unpack_hsq4_g16_half(
    threadgroup char4* tgw4,
    const device uint32_t* cp32,
    const device uint8_t* sp,
    bool valid) {
    if (!valid) {
        GLM_DSA_UNROLL
        for (int g = 0; g < 16; ++g) tgw4[g] = char4(0);
        return;
    }
    const uint8_t sp0 = sp[0];
    const uint8_t sp1 = sp[1];
    const uint32_t m_off[4] = {
        uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
        uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
    };
    GLM_DSA_UNROLL
    for (int g = 0; g < 4; ++g) {
        const constant int8_t* rl = GLM_DSA_HSQ4_G16_TAB + m_off[g];
        const uint32_t w0 = cp32[g * 2 + 0];
        const uint32_t w1 = cp32[g * 2 + 1];
        tgw4[g * 4 + 0] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
        tgw4[g * 4 + 2] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
    }
}
#endif

// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void k_sioq_hsq4_g16_prefill(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device half*    super_f16   [[buffer(3)]],
    const device uint8_t* sub_u4      [[buffer(4)]],
    device float*         out_C       [[buffer(5)]],
    constant SioqV098GemmArgs& a      [[buffer(6)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
    const uint col0 = tgid.x * 64u;
    const uint row0 = tgid.y * 64u;
    if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;
    const uint live_rows = metal::min(64u, a.M - row0);
    const uint live_cols = metal::min(64u, a.N - col0);
    const uint nb = a.K >> 7u;
    const uint ld = (a.y_stride != 0u) ? a.y_stride : a.N;
    const size_t exp_base = size_t(a.expert_id) * size_t(a.N);

#if defined(GLM_DSA_SIOQ_HAS_NAX)
    const uint t = sg * 32u + lane;
    const uint r_loc = t >> 1u;
    const uint half_k = t & 1u;
    const uint tm = 32u * (sg >> 1u);
    const uint tn = 32u * (sg & 1u);

    threadgroup int8_t tg_a[64 * 128];
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_acc, execution_simdgroup> op_acc;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    auto a0 = a_ten.template slice<128, 32>(0, int32_t(tm));
    auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
    auto acc = op_acc.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>,
        metal::remove_addrspace_t<decltype(b0)>,
        int32_t>();
    const uint cap = acc.get_capacity();
    GLM_DSA_UNROLL
    for (uint e = 0u; e < cap; ++e) acc[e] = 0;

    const uint ar_src = row0 + (r_loc < live_rows ? r_loc : 0u);
    const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
    const size_t w_row_base = exp_base + size_t(wr_src);
    const device int8_t*  a_base  = act_i8 + size_t(ar_src) * size_t(a.K) + half_k * 64u;
    const device uint8_t* wc_base = hsq_codes + w_row_base * size_t(a.K >> 1u) + half_k * 32u;
    const device uint8_t* ws_base = sub_u4 + w_row_base * size_t(a.K >> 5u) + half_k * 2u;

    for (uint kb = 0u; kb < nb; ++kb) {
        threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 128u + half_k * 64u);
        if (r_loc < live_rows) {
            const device uint4* sa4 = (const device uint4*)(a_base + size_t(kb) * 128u);
            tga4[0] = sa4[0]; tga4[1] = sa4[1]; tga4[2] = sa4[2]; tga4[3] = sa4[3];
        } else {
            tga4[0] = uint4(0u); tga4[1] = uint4(0u); tga4[2] = uint4(0u); tga4[3] = uint4(0u);
        }
        threadgroup char4* tgw4 = (threadgroup char4*)(tg_w + r_loc * 128u + half_k * 64u);
        glm_dsa_nax_unpack_hsq4_g16_half(
            tgw4,
            (const device uint32_t*)(wc_base + size_t(kb) * 64u),
            ws_base + size_t(kb) * 4u,
            r_loc < live_cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
        auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
        op_acc.run(a_sl, b_sl, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    GLM_DSA_UNROLL
    for (uint e = 0u; e < cap; ++e) {
        const auto idx = acc.get_multidimensional_index(e);
        const uint cc = tn + uint(idx[0]);
        const uint rr = tm + uint(idx[1]);
        if (cc < live_cols && rr < live_rows) {
            out_C[size_t(row0 + rr) * size_t(ld) + size_t(a.col_off) + (col0 + cc)] =
                (float(acc[e]) * act_scale[row0 + rr]) * float(super_f16[exp_base + col0 + cc]);
        }
    }
#else
    const uint t = sg * 32u + lane;
    const uint n_b32 = a.K >> 5u;
    for (uint cc = t; cc < live_cols; cc += 128u) {
        const uint n = col0 + cc;
        const size_t row_base = exp_base + size_t(n);
        const device uint4*   wc_row4 = (const device uint4*)(hsq_codes + row_base * size_t(a.K >> 1u));
        const device uint8_t* ws_row  = sub_u4 + row_base * size_t(n_b32);
        const float sup = float(super_f16[row_base]);
        for (uint rr = 0u; rr < live_rows; ++rr) {
            const uint m = row0 + rr;
            int32_t acc = 0;
            const device int8_t* a_row = act_i8 + size_t(m) * size_t(a.K);
            for (uint b32 = 0u; b32 < n_b32; ++b32) {
                const uint4 cp = wc_row4[b32];
                const uint8_t sp = ws_row[b32];
                const uint ko = b32 * 32u;
                {
                    const constant int8_t* rl0 = GLM_DSA_HSQ4_G16_TAB + (uint32_t(sp & 0x0Fu) << 4u);
                    float4 w0, w1, w2, w3;
                    glm_dsa_hsq4_g16_unpack16_f4(rl0, cp.x, cp.y, w0, w1, w2, w3);
                    const uint4 a0 = *(const device uint4*)(a_row + ko);
                    acc += int32_t(
                        (metal::dot(float4(as_type<char4>(a0.x)), w0) + metal::dot(float4(as_type<char4>(a0.y)), w1)) +
                        (metal::dot(float4(as_type<char4>(a0.z)), w2) + metal::dot(float4(as_type<char4>(a0.w)), w3)));
                }
                {
                    const constant int8_t* rl1 = GLM_DSA_HSQ4_G16_TAB + (uint32_t(sp >> 4u) << 4u);
                    float4 w0, w1, w2, w3;
                    glm_dsa_hsq4_g16_unpack16_f4(rl1, cp.z, cp.w, w0, w1, w2, w3);
                    const uint4 a1 = *(const device uint4*)(a_row + ko + 16u);
                    acc += int32_t(
                        (metal::dot(float4(as_type<char4>(a1.x)), w0) + metal::dot(float4(as_type<char4>(a1.y)), w1)) +
                        (metal::dot(float4(as_type<char4>(a1.z)), w2) + metal::dot(float4(as_type<char4>(a1.w)), w3)));
                }
            }
            out_C[size_t(m) * size_t(ld) + size_t(a.col_off) + size_t(n)] = (float(acc) * act_scale[m]) * sup;
        }
    }
#endif
}

template <bool IS_LUT64>
inline void glm_dsa_hi6_prefill_impl(
    const device int8_t*  act_i8,
    const device float*   act_scales_b,
    const device uint8_t* codes,
    const device uint8_t* scales_packed,
    device float*         out_C,
    constant SioqV098GemmArgs& a,
#if defined(GLM_DSA_SIOQ_HAS_NAX)
    threadgroup int8_t*   tg_a,
    threadgroup int8_t*   tg_w,
#endif
    uint3 tgid, uint sg, uint lane) {
    const uint col0 = tgid.x * 64u;
    const uint row0 = tgid.y * 32u;
    if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;
    const uint live_rows = metal::min(32u, a.M - row0);
    const uint live_cols = metal::min(64u, a.N - col0);
    const uint nb = a.K >> 7u;
    const uint ld = (a.y_stride != 0u) ? a.y_stride : a.N;
    const size_t lo_bytes = size_t(a.K >> 1u);
    const size_t row_stride = lo_bytes + size_t(a.K >> 2u);
    const device int8_t* lut64 = (const device int8_t*)scales_packed;
    const device half* W_sc = IS_LUT64 ? (const device half*)(scales_packed + 64u) : (const device half*)scales_packed;

#if defined(GLM_DSA_SIOQ_HAS_NAX)
    const uint t = sg * 32u + lane;
    const uint r_loc = t >> 1u;
    const uint half_k = t & 1u;
    const uint a_r = t >> 2u;       // 0..31
    const uint a_q = t & 3u;        // 0..3 (32 bytes each)
    const uint tm = 16u * (sg >> 1u);
    const uint tn = 32u * (sg & 1u);

    constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape_mul, execution_simdgroup> op_mul;

    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    auto a0 = a_ten.template slice<128, 16>(0, int32_t(tm));
    auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
    auto blk_acc = op_mul.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>,
        metal::remove_addrspace_t<decltype(b0)>,
        int32_t>();
    const uint cap = blk_acc.get_capacity();
    float f_acc[16];
    ushort rr_loc[16];
    ushort cc_loc[16];
    GLM_DSA_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
        f_acc[e] = 0.0f;
        if (e < cap) {
            blk_acc[e] = 0;
            const auto idx = blk_acc.get_multidimensional_index(e);
            cc_loc[e] = ushort(idx[0]);
            rr_loc[e] = ushort(idx[1]);
        } else {
            cc_loc[e] = 0u;
            rr_loc[e] = 0u;
        }
    }

    const uint ar_src = row0 + (a_r < live_rows ? a_r : 0u);
    const device int8_t* a_row_p = act_i8 + size_t(ar_src) * size_t(a.K);
    const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
    const device uint8_t* w_row_p = codes + size_t(wr_src) * row_stride;
    const bool ws_valid = (tn + lane < live_cols);
    const bool as_valid = (lane < 16u) && (tm + lane < live_rows);
    const device half* ws_lane_ptr = ws_valid ? (W_sc + size_t(col0 + tn + lane) * nb) : nullptr;
    const device float* as_lane_ptr = as_valid ? (act_scales_b + size_t(row0 + tm + lane) * nb) : nullptr;

    for (uint kb = 0u; kb < nb; ++kb) {
        {
            threadgroup uint4* da16 = (threadgroup uint4*)(tg_a + a_r * 128u + a_q * 32u);
            if (a_r < live_rows) {
                const device uint4* sa16 = (const device uint4*)(a_row_p + size_t(kb) * 128u + a_q * 32u);
                da16[0] = sa16[0];
                da16[1] = sa16[1];
            } else {
                da16[0] = uint4(0u);
                da16[1] = uint4(0u);
            }
        }
        for (uint q2 = 0u; q2 < 2u; ++q2) {
            const uint q_k = half_k * 2u + q2;
            threadgroup uint32_t* dst32 = (threadgroup uint32_t*)(tg_w + r_loc * 128u + q_k * 32u);
            if (r_loc < live_cols) {
                const uint kk = (kb << 7u) + q_k * 32u;
                const uint4 lo_v = *(const device uint4*)(w_row_p + (kk >> 1u));
                const uint2 hi_v = *(const device uint2*)(w_row_p + lo_bytes + (kk >> 2u));
                const uint32_t lo_arr[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
                const uint32_t hi_arr[2] = { hi_v.x, hi_v.y };
                GLM_DSA_UNROLL
                for (uint g = 0u; g < 4u; ++g) {
                    const uint32_t lv = lo_arr[g];
                    const uint32_t hv = (hi_arr[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
                    const uint32_t b0b = lv & 0xFFu, b1b = (lv >> 8u) & 0xFFu;
                    const uint32_t b2b = (lv >> 16u) & 0xFFu, b3b = lv >> 24u;
                    const uint32_t h0 = hv & 0xFFu, h1 = hv >> 8u;
                    if constexpr (IS_LUT64) {
                        threadgroup char4* dst4 = (threadgroup char4*)dst32;
                        dst4[g * 2u + 0u] = char4(
                            lut64[(b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)],
                            lut64[(b0b >> 4u)  | (((h0 >> 2u) & 3u) << 4u)],
                            lut64[(b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)],
                            lut64[(b1b >> 4u)  | (((h0 >> 6u) & 3u) << 4u)]);
                        dst4[g * 2u + 1u] = char4(
                            lut64[(b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)],
                            lut64[(b2b >> 4u)  | (((h1 >> 2u) & 3u) << 4u)],
                            lut64[(b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)],
                            lut64[(b3b >> 4u)  | (((h1 >> 6u) & 3u) << 4u)]);
                    } else {
                        const uint32_t p0 = (b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
                                          | (((b0b >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                                          | (((b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
                                          | (((b1b >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
                        const uint32_t p1 = (b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
                                          | (((b2b >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                                          | (((b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
                                          | (((b3b >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
                        dst32[g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
                        dst32[g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
                    }
                }
            } else {
                GLM_DSA_UNROLL
                for (uint g = 0u; g < 8u; ++g) dst32[g] = 0u;
            }
        }
        const float ws_lane = ws_valid ? float(ws_lane_ptr[kb]) : 0.0f;
        const float as_lane = as_valid ? as_lane_ptr[kb] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a_sl = a_ten.template slice<128, 16>(0, int32_t(tm));
        auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
        op_mul.run(a_sl, b_sl, blk_acc);
        GLM_DSA_UNROLL
        for (uint e = 0u; e < 16u; ++e) {
            if (e < cap) {
                const float ws_e = simd_shuffle(ws_lane, cc_loc[e]);
                const float as_e = simd_shuffle(as_lane, rr_loc[e]);
                f_acc[e] = f_acc[e] + (float(blk_acc[e]) * as_e) * ws_e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    GLM_DSA_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
            const uint cc = tn + uint(cc_loc[e]);
            const uint rr = tm + uint(rr_loc[e]);
            if (cc < live_cols && rr < live_rows) {
                out_C[size_t(row0 + rr) * size_t(ld) + size_t(a.col_off) + (col0 + cc)] = f_acc[e];
            }
        }
    }
#else
    const uint t = sg * 32u + lane;
    for (uint cc = t; cc < live_cols; cc += 128u) {
        const uint n = col0 + cc;
        const device uint32_t* lo4_32 = (const device uint32_t*)(codes + size_t(n) * row_stride);
        const device uint16_t* hi2_16 = (const device uint16_t*)(codes + size_t(n) * row_stride + lo_bytes);
        for (uint rr = 0u; rr < live_rows; ++rr) {
            const uint m = row0 + rr;
            float facc = 0.0f;
            for (uint kb = 0u; kb < nb; ++kb) {
                float d_blk = 0.0f;
                const device int8_t* ab = act_i8 + size_t(m) * size_t(a.K) + size_t(kb) * 128u;
                for (uint g = 0u; g < 16u; ++g) {
                    float4 w0, w1;
                    glm_dsa_hi6_unpack_f4<IS_LUT64>(lut64, lo4_32[kb * 16u + g], uint(hi2_16[kb * 16u + g]), w0, w1);
                    const uint2 au = *(const device uint2*)(ab + g * 8u);
                    d_blk = d_blk + (metal::dot(float4(as_type<char4>(au.x)), w0) +
                                     metal::dot(float4(as_type<char4>(au.y)), w1));
                }
                facc = facc + (d_blk * act_scales_b[size_t(m) * nb + kb]) * float(W_sc[size_t(n) * nb + kb]);
            }
            out_C[size_t(m) * size_t(ld) + size_t(a.col_off) + size_t(n)] = facc;
        }
    }
#endif
}

// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void k_sioq_hi6_lut64_prefill(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant SioqV098GemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
#if defined(GLM_DSA_SIOQ_HAS_NAX)
    threadgroup int8_t tg_a[32 * 128];
    threadgroup int8_t tg_w[64 * 128];
    glm_dsa_hi6_prefill_impl<true>(act_i8, act_scales_b, codes, scales_packed, out_C, a, tg_a, tg_w, tgid, sg, lane);
#else
    glm_dsa_hi6_prefill_impl<true>(act_i8, act_scales_b, codes, scales_packed, out_C, a, tgid, sg, lane);
#endif
}

// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void k_sioq_hi6_g128_prefill(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant SioqV098GemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
#if defined(GLM_DSA_SIOQ_HAS_NAX)
    threadgroup int8_t tg_a[32 * 128];
    threadgroup int8_t tg_w[64 * 128];
    glm_dsa_hi6_prefill_impl<false>(act_i8, act_scales_b, codes, scales_packed, out_C, a, tg_a, tg_w, tgid, sg, lane);
#else
    glm_dsa_hi6_prefill_impl<false>(act_i8, act_scales_b, codes, scales_packed, out_C, a, tgid, sg, lane);
#endif
}
