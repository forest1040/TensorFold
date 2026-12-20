// SiOQ v0.9.8 Metal kernels for Flint-1.1 (HSQ4-G16 + HI6_LUT64 + uniform HI6 + BF16).
// Ports proven 0-ULP decode/helper kernels from glm_dsa/sioq_v098.metal &
// qwen4/metal_sioq_hi.zig (d987ec2, bcb8855) with strict #pragma clang fp contract(off)
// (compile with MTLMathModeSafe + precise math functions).
//
// Per-tensor rotation support:
//   - rot_mode == 0 (ROT_NONE): identity pass-through (no sign flip, no FWHT)
//   - rot_mode == 1 (ROT_H128): SplitMix64 sign flip + orthonormal in-SIMD FWHT-128
// Handles Flint's 4 mixed-rotation MoE layers (L18, L25, L30, L32) cleanly because
// every matrix dispatch carries its own rotation/seed activation buffer.
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr float FL_INV_SQRT128 = 0.088388347648318443f;

struct FlSioqGemmArgs {
    uint M;
    uint N;
    uint K;
    uint expert_id;    // 0 for dense 2D; [0..num_experts-1] for stacked 3D MoE
    uint num_experts;  // 1 for dense 2D; E for stacked 3D MoE
    uint pad0;
    uint pad1;
    uint pad2;
};

struct FlSioqMoeArgs {
    uint slots;
    uint N;
    uint K;
    uint tok_div;      // topk for gate/up, 1 for down
    uint num_experts;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct FlSioqQuantArgs {
    uint rows;
    uint K;
    uint rot_mode;     // 0 = ROT_NONE, 1 = ROT_H128
    uint x_is_bf16;    // 0 = FP32, 1 = BF16
    uint x_stride;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct FlSioqEmbedArgs {
    uint rows;
    uint width;
    uint y_stride;
    uint pad0;
};

struct FlSioqCastArgs {
    uint M;
    uint N;
    uint ldy;
    uint col_off;
    uint row_off;
    uint pad0;
};

// Precomputed 16x16 = 256-byte exact table for HSQ4-Gauss-G16:
// TAB[(mg-1)*16 + q] == sioq_hsq4_gauss_g16_to_i8(q, mg)
// Zero multiplies, zero branches, zero threadgroup memory, 0-ULP bit-exact.
constant int8_t FL_HSQ4_G16_TAB[256] = {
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
// 1. Half-SIMD & Orthonormal FWHT-128 Helpers
// ============================================================================

inline int32_t fl_half_simd_sum_i32(int32_t v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float fl_half_simd_sum_f(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float2 fl_half_simd_sum2_f(float2 v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float4 fl_half_simd_sum4_f(float4 v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline void fl_fwht128_simd(thread float (&v)[4], uint lane) {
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
    for (int i = 0; i < 4; ++i) v[i] *= FL_INV_SQRT128;
}

// ============================================================================
// 2. Activation Rotation & Symmetric INT8 Quantization Helpers
// ============================================================================

// Optional SplitMix64 sign flip + FWHT-128 -> FP32 (for HSQ4-G16 row-quant input).
// Grid: (K / 128, rows, 1), TG: (32, 1, 1). Zero TG memory.
[[kernel]] void fl_sioq_fwht128_f32(
    const device uchar*  x_raw     [[buffer(0)]],
    const device int8_t* signs     [[buffer(1)]],
    device float*        x_rot     [[buffer(2)]],
    constant FlSioqQuantArgs& a    [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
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
        fl_fwht128_simd(v, lane);
    }
    *(device float4*)(x_rot + size_t(row) * a.K + k0) = float4(v[0], v[1], v[2], v[3]);
}

// Per-row symmetric INT8 quantization for HSQ4-G16 (matches C11 sioq_quant_i8_row).
// Grid: (rows, 1, 1), TG: (256, 1, 1).
[[kernel]] void fl_sioq_quant_row_i8(
    const device float*  x_in      [[buffer(0)]],
    device int8_t*       act_i8    [[buffer(1)]],
    device float*        act_scale [[buffer(2)]],
    constant FlSioqQuantArgs& a    [[buffer(3)]],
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
    if (sg == 0u) {
        const float vm = (lane < 8u) ? s_max[lane] : 0.0f;
        const float row_max = simd_max(vm);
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
[[kernel]] void fl_sioq_fwht_quant_blk128(
    const device uchar*  x_raw       [[buffer(0)]],
    const device int8_t* signs       [[buffer(1)]],
    device int8_t*       act_i8      [[buffer(2)]],
    device float*        act_scales  [[buffer(3)]],
    constant FlSioqQuantArgs& a      [[buffer(4)]],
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
        fl_fwht128_simd(v, lane);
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
//    Ported from glm_dsa/sioq_v098.metal / sioq_hi_kernels.metal (bcb8855).
// ============================================================================

inline void fl_hsq4_g16_unpack16_f4(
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
inline void fl_hsq4_g16_decode_impl(
    const device int8_t*  act_i8,
    const device float*   act_scale,
    const device uint4*   wc_row4,
    const device uint8_t* ws_row,
    float                 sup,
    device float*         out_C,
    uint N, uint K, uint n_b32, uint n, bool valid_n, uint l16) {
    int32_t acc[TM];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < TM; ++m) acc[m] = 0;

    for (uint b32 = l16; b32 < n_b32; b32 += 16u) {
        const uint4 cp = valid_n ? wc_row4[b32] : uint4(0u);
        const uint8_t sp = valid_n ? ws_row[b32] : 0u;
        const uint ko = b32 * 32u;

        {
            const constant int8_t* rl0 = FL_HSQ4_G16_TAB + (uint32_t(sp & 0x0Fu) << 4u);
            float4 w0, w1, w2, w3;
            fl_hsq4_g16_unpack16_f4(rl0, cp.x, cp.y, w0, w1, w2, w3);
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
        {
            const constant int8_t* rl1 = FL_HSQ4_G16_TAB + (uint32_t(sp >> 4u) << 4u);
            float4 w0, w1, w2, w3;
            fl_hsq4_g16_unpack16_f4(rl1, cp.z, cp.w, w0, w1, w2, w3);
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
        const int32_t sum = fl_half_simd_sum_i32(acc[m]);
        if (valid_n && l16 == 0u) {
            out_C[size_t(m) * N + n] = (float(sum) * act_scale[m]) * sup;
        }
    }
}

[[kernel]] void fl_sioq_hsq4_g16_decode(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device half*    super_f16   [[buffer(3)]],
    const device uint8_t* sub_u4      [[buffer(4)]],
    device float*         out_C       [[buffer(5)]],
    constant FlSioqGemmArgs& a        [[buffer(6)]],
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
        case 1u: fl_hsq4_g16_decode_impl<1u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
        case 2u: fl_hsq4_g16_decode_impl<2u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
        case 3u: fl_hsq4_g16_decode_impl<3u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
        case 4u: fl_hsq4_g16_decode_impl<4u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
        case 5u: fl_hsq4_g16_decode_impl<5u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
        case 6u: fl_hsq4_g16_decode_impl<6u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
        case 7u: fl_hsq4_g16_decode_impl<7u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
        default: fl_hsq4_g16_decode_impl<8u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    }
}

// Indexed stacked 3D MoE HSQ4-G16 decode (0-ULP exact int32_t dot, odd-N safe).
// Supports Flint's mixed-rotation layers (L18, L25, L30, L32) because gate/up/down
// each dispatch with their own rotated/unrotated act_i8/act_scale buffer.
// Grid: (ceil(N/8), slots, 1), TG: (128, 1, 1).
[[kernel]] void fl_sioq_moe_hsq4_g16_decode(
    const device int8_t*  act_i8      [[buffer(0)]],
    const device float*   act_scale   [[buffer(1)]],
    const device uint8_t* hsq_codes   [[buffer(2)]],
    const device half*    super_f16   [[buffer(3)]],
    const device uint8_t* sub_u4      [[buffer(4)]],
    const device int*     pick        [[buffer(5)]],
    device bfloat*        out_bf16    [[buffer(6)]],
    constant FlSioqMoeArgs& a         [[buffer(7)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
    const uint slot = tgid.y;
    if (slot >= a.slots || a.K == 0u || (a.K & 127u) != 0u) return;

    const uint half_sg   = lane >> 4u;
    const uint l16       = lane & 15u;
    const uint n_sg_base = tgid.x * 8u + sg * 2u;
    if (n_sg_base >= a.N) return;
    const uint n         = n_sg_base + half_sg;
    const bool valid_n   = (n < a.N);
    const uint n_safe    = valid_n ? n : 0u;

    const uint exp_id = uint(pick[slot]);
    if (exp_id >= a.num_experts) return;
    const uint tok = slot / a.tok_div;
    const uint K = a.K;
    const uint n_b32 = K >> 5u;
    const size_t row_base = size_t(exp_id) * size_t(a.N) + size_t(n_safe);
    const device uint4*   wc_row4 = (const device uint4*)(hsq_codes + row_base * size_t(K >> 1u));
    const device uint8_t* ws_row  = sub_u4 + row_base * size_t(n_b32);
    const float sup = valid_n ? float(super_f16[row_base]) : 0.0f;
    const device int8_t* a_row = act_i8 + size_t(tok) * size_t(K);

    int32_t acc = 0;
    for (uint b32 = l16; b32 < n_b32; b32 += 16u) {
        const uint4 cp = valid_n ? wc_row4[b32] : uint4(0u);
        const uint8_t sp = valid_n ? ws_row[b32] : 0u;
        const uint ko = b32 * 32u;
        {
            const constant int8_t* rl0 = FL_HSQ4_G16_TAB + (uint32_t(sp & 0x0Fu) << 4u);
            float4 w0, w1, w2, w3;
            fl_hsq4_g16_unpack16_f4(rl0, cp.x, cp.y, w0, w1, w2, w3);
            const uint4 a0 = *(const device uint4*)(a_row + ko);
            const float d0 =
                (metal::dot(float4(as_type<char4>(a0.x)), w0) +
                 metal::dot(float4(as_type<char4>(a0.y)), w1)) +
                (metal::dot(float4(as_type<char4>(a0.z)), w2) +
                 metal::dot(float4(as_type<char4>(a0.w)), w3));
            acc += int32_t(d0);
        }
        {
            const constant int8_t* rl1 = FL_HSQ4_G16_TAB + (uint32_t(sp >> 4u) << 4u);
            float4 w0, w1, w2, w3;
            fl_hsq4_g16_unpack16_f4(rl1, cp.z, cp.w, w0, w1, w2, w3);
            const uint4 a1 = *(const device uint4*)(a_row + ko + 16u);
            const float d1 =
                (metal::dot(float4(as_type<char4>(a1.x)), w0) +
                 metal::dot(float4(as_type<char4>(a1.y)), w1)) +
                (metal::dot(float4(as_type<char4>(a1.z)), w2) +
                 metal::dot(float4(as_type<char4>(a1.w)), w3));
            acc += int32_t(d1);
        }
    }
    const int32_t sum = fl_half_simd_sum_i32(acc);
    if (valid_n && l16 == 0u) {
        out_bf16[size_t(slot) * size_t(a.N) + n] = bfloat((float(sum) * act_scale[tok]) * sup);
    }
}

// ============================================================================
// 4. Hoisted HI6_LUT64 (scale=22) & Uniform HI6 G128 (scale=12) Decode (M=1..8)
//    Ported from glm_dsa/sioq_v098.metal / sioq_hi_kernels.metal (d987ec2).
// ============================================================================

template <bool IS_LUT64>
inline void fl_hi6_unpack_f4(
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
inline void fl_hi6_decode_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales_b,
    const device uint32_t* lo4_32,
    const device uint16_t* hi2_16,
    const device half*     s_row,
    const device int8_t*   lut,
    device float*          out_C,
    uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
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
            fl_hi6_unpack_f4<IS_LUT64>(lut, l0, h0, w00, w01);
            fl_hi6_unpack_f4<IS_LUT64>(lut, l1, h1, w10, w11);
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
                const float4 s0 = fl_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
                const float4 s1 = fl_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
                d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
                d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
            }
            #pragma clang loop unroll(full)
            for (; mi + 2u <= TM; mi += 2u) {
                const float2 s0 = fl_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
                const float2 s1 = fl_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
                d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
                d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
            }
            if (mi < TM) {
                d0[mi] = fl_half_simd_sum_f(d0[mi]);
                d1[mi] = fl_half_simd_sum_f(d1[mi]);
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
        fl_hi6_unpack_f4<IS_LUT64>(lut, l32, h16, w0, w1);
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
            const float4 s4 = fl_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
            ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
        }
        #pragma clang loop unroll(full)
        for (; mi + 2u <= TM; mi += 2u) {
            const float2 s2 = fl_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
            ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
        }
        if (mi < TM) {
            ds[mi] = fl_half_simd_sum_f(ds[mi]);
        }

        #pragma clang loop unroll(full)
        for (uint m = 0u; m < TM; ++m) {
            facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
        }
    }

    if (valid_n && l16 == 0u) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < TM; ++m) out_C[size_t(m) * N + n] = facc[m];
    }
}

template <bool IS_LUT64>
inline void fl_hi6_dispatch(
    const device int8_t*  act_i8,
    const device float*   act_scales_b,
    const device uint8_t* codes,
    const device uint8_t* scales_packed,
    device float*         out_C,
    constant FlSioqGemmArgs& a,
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
        case 1u: fl_hi6_decode_impl<1u, true,  IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
        case 2u: fl_hi6_decode_impl<2u, true,  IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
        case 3u: fl_hi6_decode_impl<3u, true,  IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
        case 4u: fl_hi6_decode_impl<4u, true,  IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
        case 5u: fl_hi6_decode_impl<5u, false, IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
        case 6u: fl_hi6_decode_impl<6u, false, IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
        case 7u: fl_hi6_decode_impl<7u, false, IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
        default: fl_hi6_decode_impl<8u, false, IS_LUT64>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    }
}

[[kernel]] void fl_sioq_hi6_lut64_decode(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant FlSioqGemmArgs& a          [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
    fl_hi6_dispatch<true>(act_i8, act_scales_b, codes, scales_packed, out_C, a, tgid, sg, lane);
}

[[kernel]] void fl_sioq_hi6_g128_decode(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant FlSioqGemmArgs& a          [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
    fl_hi6_dispatch<false>(act_i8, act_scales_b, codes, scales_packed, out_C, a, tgid, sg, lane);
}

// ============================================================================
// 5. Lossless BF16 Embedding & FP32->BF16 Output Adapter
// ============================================================================

[[kernel]] void fl_sioq_embed_bf16(
    const device uint*   ids   [[buffer(0)]],
    const device bfloat* table [[buffer(1)]],
    constant FlSioqEmbedArgs& a [[buffer(2)]],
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

[[kernel]] void fl_sioq_f32_to_bf16(
    const device float*  src   [[buffer(0)]],
    device bfloat*       dst   [[buffer(1)]],
    constant FlSioqCastArgs& a [[buffer(2)]],
    uint2 p                    [[thread_position_in_grid]]) {
    if (p.x >= a.N || p.y >= a.M) return;
    dst[size_t(a.row_off + p.y) * size_t(a.ldy) + size_t(a.col_off) + p.x] =
        bfloat(src[size_t(p.y) * size_t(a.N) + p.x]);
}
