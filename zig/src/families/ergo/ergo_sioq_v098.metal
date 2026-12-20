// Native Ergo (ErgoForCausalLM) SiOQ v0.9.8 Metal 4.1 NAX + Metal 3.2 SIMD Kernels.
// Compiled with MTLMathModeSafe (and Precise); strict 0-ULP parity with SiOQ v0.9.8 refs.
#pragma clang fp contract(off)
#include <metal_stdlib>
using namespace metal;
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#define ERGO_HAS_NAX 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#else
#define ERGO_HAS_NAX 0
#endif

#define ERGO_UNROLL _Pragma("clang loop unroll(full)")

struct ErgoSioqGemmArgs {
  uint M;
  uint N;
  uint K;
  uint scale_sel; // CPT-I8: 0=TILE128_FP16, 1=ROW_U4_G128, 2=G128_F16, 3=HI_ROW_F16; HI6: 0=ROW, 1=G128
};

struct ErgoSioqRotArgs {
  uint rows;
  uint cols;
  uint has_signs;
  uint pad;
};

struct ErgoRelu2NormArgs {
  uint rows;
  uint cols;
  float eps;
  uint apply_norm;
};

struct ErgoSphericalResArgs {
  uint rows;
  uint hidden;
  float scale_param;
  float eps;
};

struct ErgoEmbedArgs {
  uint rows;
  uint hidden;
  uint vocab;
  uint is_bf16;
};

struct ErgoNormArgs {
  uint rows;
  uint cols;
  float eps;
  uint flags; // bit 0: w_is_bf16, bit 1: round_out_bf16
};

struct ErgoResNormArgs {
  uint rows;
  uint hidden;
  float eps;
  uint flags; // bit 0: has_shared, bit 1: has_next, bit 2: post_bf16, bit 3: next_bf16, bit 4: shared_bf16, bit 5: res_scale_per_dim
};

struct ErgoQkRopeArgs {
  uint rows;
  uint n_q_heads;
  uint n_kv_heads;
  uint head_dim;
  uint ring_slots;
  uint is_local;
  uint kv_is_q8;
  uint flags; // bit 0: q_norm_bf16, bit 1: k_norm_bf16
  float eps;
  float rope_theta;
  float qk_scale;
  uint pad0;
};

struct ErgoAttnArgs {
  uint rows;
  uint n_q_heads;
  uint n_kv_heads;
  uint head_dim;
  uint ring_slots;
  uint window;
  uint kv_is_q8;
  float scale_bits;
};

struct ErgoBf16Args {
  uint M;
  uint N;
  uint K;
  uint flags; // bit 0: w_is_k_major ([K, N]), bit 1: x_is_bf16
};

struct ErgoRouterArgs {
  uint rows;
  uint num_experts;
  uint top_k;
  uint flags; // bit 0: has_bias, bit 1: bias_is_bf16, bit 2: round_w_bf16
  float routed_scaling_factor;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct ErgoMoeCptArgs {
  uint rows;
  uint N;
  uint K;
  uint topk;
  uint num_experts;
  uint scale_sel;
  uint is_down;
  uint pad0;
};

struct ErgoExpertSumArgs {
  uint rows;
  uint dims;
  uint num_experts;
  uint top_k;
  float eps;
  uint flags; // bit 0: norm_per_expert, bit 1: norm_bf16, bit 2: round_norm_bf16
  uint pad0;
  uint pad1;
};

struct ErgoArgmaxArgs {
  uint rows;
  uint vocab;
  uint pad0;
  uint pad1;
};

inline float ergo_bf16_to_f32(uint16_t b) {
  return as_type<float>(uint32_t(b) << 16u);
}

inline uint16_t ergo_f32_to_bf16_u16(float f) {
  const uint32_t bits = as_type<uint32_t>(f);
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
    return uint16_t((bits >> 16u) | 0x0040u); // quiet NaN
  }
  const uint32_t lsb = (bits >> 16u) & 1u;
  return uint16_t((bits + 0x7FFFu + lsb) >> 16u);
}

inline float ergo_round_bf16(float f) {
  return ergo_bf16_to_f32(ergo_f32_to_bf16_u16(f));
}

inline float ergo_load_w_f32(const device uint8_t* ptr, size_t idx, bool is_bf16) {
  if (is_bf16) return ergo_bf16_to_f32(((const device uint16_t*)ptr)[idx]);
  return ((const device float*)ptr)[idx];
}

constant int8_t ERGO_CPT_LUT_I8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

inline uint32_t ergo_cpt_idx(uint16_t state16) {
  const uint32_t s = uint32_t(state16);
  return ((s * 0x9E3779B1u + 0x243F6A88u) >> 27u) + ((s * 0x85EBCA77u + 0xB7E15162u) >> 27u);
}

inline float ergo_trellis_scale_raw(
    const device uint8_t* w_scales_raw,
    uint n_col, uint N, uint kb, uint nb, uint scale_sel) {
  const device half* h_base = (const device half*)w_scales_raw;
  if (scale_sel == 2u) {
    return float(h_base[size_t(n_col) * nb + kb]);
  }
  if (scale_sel == 1u) {
    const float sup = float(h_base[n_col]);
    const uint sub_row_bytes = (nb + 1u) >> 1u;
    const device uint8_t* sub_u4 = w_scales_raw + size_t(N) * 2u;
    const uint8_t by = sub_u4[size_t(n_col) * sub_row_bytes + (kb >> 1u)];
    const uint nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
    return sup * (float(nib + 1u) * 0.0625f);
  }
  return float(h_base[size_t(n_col >> 7u) * nb + kb]);
}

inline float ergo_half_simd_sum_f(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float2 ergo_half_simd_sum2_f(float2 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float4 ergo_half_simd_sum4_f(float4 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

static inline void ergo_unpack_cpt_r13_q32(uint q_k, const device uint32_t* sg_ptr, uint w_lane, threadgroup char4* tgw4) {
  if (q_k == 0u) {
    const uint4 _v2 = *(const device uint4*)(sg_ptr + 256u + w_lane * 4u);
    const uint32_t w9 = _v2.y, w10 = _v2.z, w11 = _v2.w;
    const uint32_t w12 = sg_ptr[384u + w_lane];
    const uint32_t w0  = sg_ptr[w_lane * 4u];
    tgw4[0u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w12 >> 29u) | (w0 << 3u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w12 >> 26u) | (w0 << 6u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w12 >> 23u) | (w0 << 9u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w12 >> 19u) | (w0 << 13u)))]);
    tgw4[1u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w12 >> 16u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w12 >> 13u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w12 >> 10u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w12 >> 6u))]);
    tgw4[2u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w12 >> 3u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w12 >> 0u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w11 >> 29u) | (w12 << 3u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w11 >> 25u) | (w12 << 7u)))]);
    tgw4[3u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w11 >> 22u) | (w12 << 10u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w11 >> 19u) | (w12 << 13u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w11 >> 16u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w11 >> 12u))]);
    tgw4[4u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w11 >> 9u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w11 >> 6u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w11 >> 3u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w10 >> 31u) | (w11 << 1u)))]);
    tgw4[5u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w10 >> 28u) | (w11 << 4u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w10 >> 25u) | (w11 << 7u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w10 >> 22u) | (w11 << 10u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w10 >> 18u) | (w11 << 14u)))]);
    tgw4[6u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w10 >> 15u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w10 >> 12u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w10 >> 9u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w10 >> 5u))]);
    tgw4[7u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w10 >> 2u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w9 >> 31u) | (w10 << 1u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w9 >> 28u) | (w10 << 4u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w9 >> 24u) | (w10 << 8u)))]);
  }
  else if (q_k == 1u) {
    const uint4 _v1 = *(const device uint4*)(sg_ptr + 128u + w_lane * 4u);
    const uint4 _v2 = *(const device uint4*)(sg_ptr + 256u + w_lane * 4u);
    const uint32_t w6 = _v1.z, w7 = _v1.w, w8 = _v2.x, w9 = _v2.y, w10 = _v2.z;
    tgw4[0u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w9 >> 21u) | (w10 << 11u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w9 >> 18u) | (w10 << 14u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w9 >> 15u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w9 >> 11u))]);
    tgw4[1u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w9 >> 8u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w9 >> 5u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w9 >> 2u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w8 >> 30u) | (w9 << 2u)))]);
    tgw4[2u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w8 >> 27u) | (w9 << 5u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w8 >> 24u) | (w9 << 8u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w8 >> 21u) | (w9 << 11u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w8 >> 17u) | (w9 << 15u)))]);
    tgw4[3u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w8 >> 14u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w8 >> 11u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w8 >> 8u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w8 >> 4u))]);
    tgw4[4u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w8 >> 1u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w7 >> 30u) | (w8 << 2u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w7 >> 27u) | (w8 << 5u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w7 >> 23u) | (w8 << 9u)))]);
    tgw4[5u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w7 >> 20u) | (w8 << 12u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w7 >> 17u) | (w8 << 15u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w7 >> 14u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w7 >> 10u))]);
    tgw4[6u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w7 >> 7u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w7 >> 4u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w7 >> 1u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w6 >> 29u) | (w7 << 3u)))]);
    tgw4[7u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w6 >> 26u) | (w7 << 6u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w6 >> 23u) | (w7 << 9u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w6 >> 20u) | (w7 << 12u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w6 >> 16u))]);
  }
  else if (q_k == 2u) {
    const uint4 _v0 = *(const device uint4*)(sg_ptr + w_lane * 4u);
    const uint4 _v1 = *(const device uint4*)(sg_ptr + 128u + w_lane * 4u);
    const uint32_t w3 = _v0.w, w4 = _v1.x, w5 = _v1.y, w6 = _v1.z, w7 = _v1.w;
    tgw4[0u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w6 >> 13u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w6 >> 10u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w6 >> 7u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w6 >> 3u))]);
    tgw4[1u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w6 >> 0u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w5 >> 29u) | (w6 << 3u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w5 >> 26u) | (w6 << 6u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w5 >> 22u) | (w6 << 10u)))]);
    tgw4[2u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w5 >> 19u) | (w6 << 13u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w5 >> 16u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w5 >> 13u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w5 >> 9u))]);
    tgw4[3u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w5 >> 6u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w5 >> 3u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w5 >> 0u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w4 >> 28u) | (w5 << 4u)))]);
    tgw4[4u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w4 >> 25u) | (w5 << 7u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w4 >> 22u) | (w5 << 10u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w4 >> 19u) | (w5 << 13u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w4 >> 15u))]);
    tgw4[5u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w4 >> 12u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w4 >> 9u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w4 >> 6u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w4 >> 2u))]);
    tgw4[6u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w3 >> 31u) | (w4 << 1u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w3 >> 28u) | (w4 << 4u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w3 >> 25u) | (w4 << 7u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w3 >> 21u) | (w4 << 11u)))]);
    tgw4[7u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w3 >> 18u) | (w4 << 14u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w3 >> 15u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w3 >> 12u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w3 >> 8u))]);
  }
  else {
    const uint4 _v0 = *(const device uint4*)(sg_ptr + w_lane * 4u);
    const uint32_t w0 = _v0.x, w1 = _v0.y, w2 = _v0.z, w3 = _v0.w;
    tgw4[0u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w3 >> 5u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w3 >> 2u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w2 >> 31u) | (w3 << 1u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w2 >> 27u) | (w3 << 5u)))]);
    tgw4[1u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w2 >> 24u) | (w3 << 8u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w2 >> 21u) | (w3 << 11u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w2 >> 18u) | (w3 << 14u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w2 >> 14u))]);
    tgw4[2u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w2 >> 11u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w2 >> 8u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w2 >> 5u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w2 >> 1u))]);
    tgw4[3u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w1 >> 30u) | (w2 << 2u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w1 >> 27u) | (w2 << 5u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w1 >> 24u) | (w2 << 8u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w1 >> 20u) | (w2 << 12u)))]);
    tgw4[4u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w1 >> 17u) | (w2 << 15u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w1 >> 14u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w1 >> 11u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w1 >> 7u))]);
    tgw4[5u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w1 >> 4u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w1 >> 1u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w0 >> 30u) | (w1 << 2u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w0 >> 26u) | (w1 << 6u)))]);
    tgw4[6u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w0 >> 23u) | (w1 << 9u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w0 >> 20u) | (w1 << 12u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t((w0 >> 17u) | (w1 << 15u)))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w0 >> 13u))]);
    tgw4[7u] = char4(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w0 >> 10u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w0 >> 7u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w0 >> 4u))], ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(w0 >> 0u))]);
  }
}

// 1. Exact normalized Sylvester FWHT-128 + per-block INT8 activation quantizer.
//    Grid: (cols / 128, rows, 1), TG: (128, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]] void k_ergo_act_rot_h128_i8_blk128(
    const device float*  x_in     [[buffer(0)]],
    const device float*  signs_r  [[buffer(1)]],
    device int8_t*       act_i8   [[buffer(2)]],
    device float*        act_sc_b [[buffer(3)]],
    constant ErgoSioqRotArgs& a   [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]]) {
  const uint blk = tgid.x;
  const uint row = tgid.y;
  const uint nb = a.cols >> 7u;
  if (row >= a.rows || blk >= nb) return;
  const uint c0 = blk << 7u;
  threadgroup float tg[128];
  float v = x_in[size_t(row) * a.cols + c0 + tid];
  if (a.has_signs != 0u) v *= signs_r[c0 + tid];
  tg[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint len = 1u; len < 128u; len <<= 1u) {
    const uint mask = len - 1u;
    if (tid < 64u) {
      const uint g = tid / len;
      const uint o = tid & mask;
      const uint i0 = g * (len << 1u) + o;
      const uint i1 = i0 + len;
      const float x0 = tg[i0];
      const float x1 = tg[i1];
      tg[i0] = x0 + x1;
      tg[i1] = x0 - x1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float vr = tg[tid] * 0.08838834764831845f; // 1 / sqrt(128)
  tg[tid] = fabs(vr);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 64u; st > 0u; st >>= 1u) {
    if (tid < st) tg[tid] = metal::max(tg[tid], tg[tid + st]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float amax = tg[0];
  const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  int q = int(metal::rint(vr * inv));
  q = metal::clamp(q, -127, 127);
  act_i8[size_t(row) * a.cols + c0 + tid] = int8_t(q);
  if (tid == 0u) act_sc_b[size_t(row) * nb + blk] = scale;
}

// 2a. Optimized CPT-I8 r13 (3.25b) Metal 4.1 NAX Prefill — BM=256 BN=64 8-SG (40.00 TOPS M5 Max / ~80 TOPS M5 Ultra).
//     Single 8KB tg_w, constant LUT (0 bank conflicts), compile-time static 4t/row unpack,
//     hoisted super_f16 & as/sub ptrs, inline get_multidimensional_index (0 register spill),
//     simd_shuffle scale epilogue, exact 0-ULP parity across scale_sel in {0, 1, 2}.
//     Grid: (ceil(N/64), ceil(M/256), 1), TG: (256, 1, 1)
[[kernel]] void k_ergo_cpt_i8_prefill_r13_bm256(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale_b  [[buffer(1)]],
    const device uint32_t* w_striped    [[buffer(2)]],
    const device uint8_t*  w_scales_raw [[buffer(3)]],
    device float*          out_C        [[buffer(4)]],
    constant ErgoSioqGemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  constexpr uint NW = 13u, SG_WORDS = NW * 32u;
  const uint col0 = tgid.x * 64u, row0 = tgid.y * 256u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(256u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 2u, q_k = t & 3u;
  const uint tm = 64u * (sg >> 1u), tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u, scale_sel = a.scale_sel;
  const uint sub_row_bytes = (nb + 1u) >> 1u;

  threadgroup int8_t tg_w[64 * 128];
  const device half* super_f16 = (const device half*)w_scales_raw;
  const bool as0_v = (tm + lane < live_rows);
  const bool as1_v = (tm + 32u + lane < live_rows);
  const bool ws_v  = (tn + lane < live_cols);
  const float sup_l = (scale_sel == 1u && ws_v) ? float(super_f16[col0 + tn + lane]) : 0.0f;
  const device float* as0_p = as0_v ? (act_scale_b + size_t(row0 + tm + lane) * nb) : nullptr;
  const device float* as1_p = as1_v ? (act_scale_b + size_t(row0 + tm + 32u + lane) * nb) : nullptr;
  const device uint8_t* sub_p = (scale_sel == 1u && ws_v)
      ? (w_scales_raw + size_t(a.N) * 2u + size_t(col0 + tn + lane) * sub_row_bytes) : nullptr;

#if ERGO_HAS_NAX
  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a0 = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc0[32], f_acc1[32];
  ERGO_UNROLL for (uint e = 0u; e < 32u; ++e) { f_acc0[e] = 0.0f; f_acc1[e] = 0.0f; }

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint sg_row = wr_src >> 5u, w_lane = wr_src & 31u;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * SG_WORDS;
  for (uint kb = 0u; kb < nb; ++kb) {
    ergo_unpack_cpt_r13_q32(q_k, sg_base + size_t(kb) * SG_WORDS, w_lane,
                            (threadgroup char4*)(tg_w + r_loc * 128u + q_k * 32u));
    const float as0_l = as0_v ? as0_p[kb] : 0.0f;
    const float as1_l = as1_v ? as1_p[kb] : 0.0f;
    float ws_l = 0.0f;
    if (ws_v) {
      if (scale_sel == 1u) {
        const uint8_t by = sub_p[kb >> 1u];
        ws_l = sup_l * (float(((kb & 1u) ? (by >> 4u) : (by & 0x0Fu)) + 1u) * 0.0625f);
      } else if (scale_sel == 2u) {
        ws_l = float(super_f16[size_t(col0 + tn + lane) * nb + kb]);
      } else {
        ws_l = float(super_f16[size_t((col0 + tn + lane) >> 7u) * nb + kb]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a_sl0 = a_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(row0 + tm));
    auto a_sl1 = a_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(row0 + tm + 32u));
    auto b_sl  = b_ten.template slice<128, 32>(0, int32_t(tn));
    op_mul.run(a_sl0, b_sl, blk_acc);
    ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc0[e] += (float(blk_acc[e]) * simd_shuffle(as0_l, uint(idx[1]))) * simd_shuffle(ws_l, uint(idx[0]));
    }
    op_mul.run(a_sl1, b_sl, blk_acc);
    ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc1[e] += (float(blk_acc[e]) * simd_shuffle(as1_l, uint(idx[1]))) * simd_shuffle(ws_l, uint(idx[0]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]), rr = uint(idx[1]);
    if (cc < live_cols) {
      if (tm + rr < live_rows)       out_C[size_t(row0 + tm + rr) * a.N + (col0 + cc)] = f_acc0[e];
      if (tm + 32u + rr < live_rows) out_C[size_t(row0 + tm + 32u + rr) * a.N + (col0 + cc)] = f_acc1[e];
    }
  }
#else
  (void)super_f16; (void)as0_v; (void)as1_v; (void)ws_v; (void)sup_l;
  (void)as0_p; (void)as1_p; (void)sub_p; (void)tm; (void)tn; (void)sub_row_bytes;
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint sg_row = wr_src >> 5u, w_lane = wr_src & 31u;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * SG_WORDS;
  for (uint r = sg; r < live_rows; r += 8u) {
    for (uint c = lane; c < live_cols; c += 32u) {
      out_C[size_t(row0 + r) * a.N + (col0 + c)] = 0.0f;
    }
  }
  for (uint kb = 0u; kb < nb; ++kb) {
    ergo_unpack_cpt_r13_q32(q_k, sg_base + size_t(kb) * SG_WORDS, w_lane,
                            (threadgroup char4*)(tg_w + r_loc * 128u + q_k * 32u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < live_rows; r += 8u) {
      const float as_l = act_scale_b[size_t(row0 + r) * nb + kb];
      const device int8_t* a_row = act_i8 + size_t(row0 + r) * a.K + size_t(kb) * 128u;
      for (uint c = lane; c < live_cols; c += 32u) {
        const threadgroup int8_t* w_row = tg_w + c * 128u;
        int32_t dot = 0;
        for (uint kk = 0u; kk < 128u; ++kk) dot += int32_t(a_row[kk]) * int32_t(w_row[kk]);
        const float ws = ergo_trellis_scale_raw(w_scales_raw, col0 + c, a.N, kb, nb, scale_sel);
        out_C[size_t(row0 + r) * a.N + (col0 + c)] += (float(dot) * as_l) * ws;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
}

// 2b. Optimized CPT-I8 r13 (3.25b) Metal 4.1 NAX Prefill — BM=128 BN=64 8-SG (for M <= 128 batches).
//     Grid: (ceil(N/64), ceil(M/128), 1), TG: (256, 1, 1)
[[kernel]] void k_ergo_cpt_i8_prefill_r13_bm128(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale_b  [[buffer(1)]],
    const device uint32_t* w_striped    [[buffer(2)]],
    const device uint8_t*  w_scales_raw [[buffer(3)]],
    device float*          out_C        [[buffer(4)]],
    constant ErgoSioqGemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  constexpr uint NW = 13u, SG_WORDS = NW * 32u;
  const uint col0 = tgid.x * 64u, row0 = tgid.y * 128u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(128u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 2u, q_k = t & 3u;
  const uint tm = 32u * (sg >> 1u), tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u, scale_sel = a.scale_sel;
  const uint sub_row_bytes = (nb + 1u) >> 1u;

  threadgroup int8_t tg_w[64 * 128];
  const device half* super_f16 = (const device half*)w_scales_raw;
  const bool as_v = (tm + lane < live_rows);
  const bool ws_v = (tn + lane < live_cols);
  const float sup_l = (scale_sel == 1u && ws_v) ? float(super_f16[col0 + tn + lane]) : 0.0f;
  const device float* as_p = as_v ? (act_scale_b + size_t(row0 + tm + lane) * nb) : nullptr;
  const device uint8_t* sub_p = (scale_sel == 1u && ws_v)
      ? (w_scales_raw + size_t(a.N) * 2u + size_t(col0 + tn + lane) * sub_row_bytes) : nullptr;

#if ERGO_HAS_NAX
  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev(
      (device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a0 = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>,
      metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  ERGO_UNROLL for (uint e = 0u; e < 32u; ++e) f_acc[e] = 0.0f;

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint sg_row = wr_src >> 5u, w_lane = wr_src & 31u;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * SG_WORDS;
  for (uint kb = 0u; kb < nb; ++kb) {
    ergo_unpack_cpt_r13_q32(q_k, sg_base + size_t(kb) * SG_WORDS, w_lane,
                            (threadgroup char4*)(tg_w + r_loc * 128u + q_k * 32u));
    const float as_l = as_v ? as_p[kb] : 0.0f;
    float ws_l = 0.0f;
    if (ws_v) {
      if (scale_sel == 1u) {
        const uint8_t by = sub_p[kb >> 1u];
        ws_l = sup_l * (float(((kb & 1u) ? (by >> 4u) : (by & 0x0Fu)) + 1u) * 0.0625f);
      } else if (scale_sel == 2u) {
        ws_l = float(super_f16[size_t(col0 + tn + lane) * nb + kb]);
      } else {
        ws_l = float(super_f16[size_t((col0 + tn + lane) >> 7u) * nb + kb]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a_sl = a_dev.template slice<128, 32>(int32_t(kb * 128u), int32_t(row0 + tm));
    auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
    op_mul.run(a_sl, b_sl, blk_acc);
    ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc[e] += (float(blk_acc[e]) * simd_shuffle(as_l, uint(idx[1]))) * simd_shuffle(ws_l, uint(idx[0]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]), rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e];
  }
#else
  (void)super_f16; (void)as_v; (void)ws_v; (void)sup_l; (void)as_p; (void)sub_p; (void)tm; (void)tn; (void)sub_row_bytes;
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint sg_row = wr_src >> 5u, w_lane = wr_src & 31u;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * SG_WORDS;
  for (uint r = sg; r < live_rows; r += 8u) {
    for (uint c = lane; c < live_cols; c += 32u) {
      out_C[size_t(row0 + r) * a.N + (col0 + c)] = 0.0f;
    }
  }
  for (uint kb = 0u; kb < nb; ++kb) {
    ergo_unpack_cpt_r13_q32(q_k, sg_base + size_t(kb) * SG_WORDS, w_lane,
                            (threadgroup char4*)(tg_w + r_loc * 128u + q_k * 32u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < live_rows; r += 8u) {
      const float as_l = act_scale_b[size_t(row0 + r) * nb + kb];
      const device int8_t* a_row = act_i8 + size_t(row0 + r) * a.K + size_t(kb) * 128u;
      for (uint c = lane; c < live_cols; c += 32u) {
        const threadgroup int8_t* w_row = tg_w + c * 128u;
        int32_t dot = 0;
        for (uint kk = 0u; kk < 128u; ++kk) dot += int32_t(a_row[kk]) * int32_t(w_row[kk]);
        const float ws = ergo_trellis_scale_raw(w_scales_raw, col0 + c, a.N, kb, nb, scale_sel);
        out_C[size_t(row0 + r) * a.N + (col0 + c)] += (float(dot) * as_l) * ws;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
}

// 3. CPT-I8 r13 (3.25b) Stripe32 Decode Matvec (M=1).
//    Grid: (ceil(N/32), 1, 1), TG: (256, 1, 1)
[[kernel]] void k_ergo_cpt_i8_decode_stripe32_r13(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_striped    [[buffer(2)]],
    const device uint8_t*  w_scales_raw [[buffer(3)]],
    device float*          out_y        [[buffer(4)]],
    constant ErgoSioqGemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  constexpr uint NW = 13u, SG_WORDS = NW * 32u, TOTAL_BITS = 416u, STEP4 = 13u;
  constexpr uint P[4] = { 3u, 3u, 3u, 4u };
  const uint sg_row = tgid.x;
  const uint n = sg_row * 32u + lane;
  const uint nb = a.K >> 7u;
  const uint scale_sel = a.scale_sel;
  const device uint32_t* sg_base = w_striped + size_t(sg_row) * nb * SG_WORDS;
  float f_acc = 0.0f;
  int32_t i_acc = 0;

  for (uint b = sg; b < nb; b += 8u) {
    const device uint32_t* p = sg_base + size_t(b) * SG_WORDS;
    uint32_t w[NW];
    ERGO_UNROLL for (uint s = 0u; s < 3u; ++s) {
      const uint4 v = *(const device uint4*)(p + s * 128u + lane * 4u);
      w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y; w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    }
    w[12] = p[384u + lane];
    const device char4* ab4 = (const device char4*)(act_i8 + size_t(b) * 128u);
    int32_t blk_acc = 0;
    ERGO_UNROLL for (uint g = 0u; g < 32u; ++g) {
      const char4 av = ab4[g];
      uint base_eb = g * STEP4;
      int wv[4];
      ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
        base_eb += P[j];
        const uint bp = TOTAL_BITS - base_eb;
        const uint wi = bp >> 5u, bo = bp & 31u;
        uint val = w[wi] >> bo;
        if (bo > 16u) {
          const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
          val |= w[wi1] << (32u - bo);
        }
        wv[j] = int(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(val))]);
      }
      blk_acc += int32_t(av.x) * wv[0] + int32_t(av.y) * wv[1] + int32_t(av.z) * wv[2] + int32_t(av.w) * wv[3];
    }
    if (scale_sel == 3u) {
      i_acc += blk_acc;
    } else if (n < a.N) {
      const float ws = ergo_trellis_scale_raw(w_scales_raw, n, a.N, b, nb, scale_sel);
      f_acc += (float(blk_acc) * act_scale[b]) * ws;
    }
  }
  if (scale_sel == 3u) {
    threadgroup int32_t tg_p32[8][32];
    tg_p32[sg][lane] = i_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && n < a.N) {
      const int32_t sum = tg_p32[0][lane] + tg_p32[1][lane] + tg_p32[2][lane] + tg_p32[3][lane]
                        + tg_p32[4][lane] + tg_p32[5][lane] + tg_p32[6][lane] + tg_p32[7][lane];
      out_y[n] = (float(sum) * act_scale[0]) * float(((const device half*)w_scales_raw)[n]);
    }
  } else {
    threadgroup float tg_pf[8][32];
    tg_pf[sg][lane] = f_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && n < a.N) {
      const float sum = ((tg_pf[0][lane] + tg_pf[1][lane]) + (tg_pf[2][lane] + tg_pf[3][lane]))
                      + ((tg_pf[4][lane] + tg_pf[5][lane]) + (tg_pf[6][lane] + tg_pf[7][lane]));
      out_y[n] = sum;
    }
  }
}

// 4a. HI6 + 64B int8 LUT Decode (M=1..8, exact 0-ULP FP32 dot/fma).
inline void ergo_hi6_lut64_unpack_f4(
    const device int8_t* lut, uint32_t l32, uint32_t h16, thread float4& w0, thread float4& w1) {
  w0 = float4(
      float(lut[((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u)]),
      float(lut[((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u)]),
      float(lut[((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u)]),
      float(lut[((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u)]));
  w1 = float4(
      float(lut[((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u)]),
      float(lut[((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u)]),
      float(lut[((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u)]),
      float(lut[((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u)]));
}

template <uint TM>
inline void ergo_hi6_lut64_decode_impl(
    const device int8_t* act_i8, const device float* act_scales_b,
    const device uint32_t* lo4_32, const device uint16_t* hi2_16,
    const device half* s_row, const device int8_t* lut,
    device float* out_C, uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float facc[TM];
  ERGO_UNROLL for (uint m = 0u; m < TM; ++m) facc[m] = 0.0f;
  for (uint kb = 0u; kb < nb; ++kb) {
    const uint ko = kb * 128u + l16 * 8u;
    const uint32_t l32 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
    const uint32_t h16 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
    float4 w0, w1;
    ergo_hi6_lut64_unpack_f4(lut, l32, h16, w0, w1);
    const float ws = valid_n ? float(s_row[kb]) : 0.0f;
    float ds[TM];
    ERGO_UNROLL for (uint m = 0u; m < TM; ++m) {
      const uint2 au = *(const device uint2*)(act_i8 + size_t(m) * K + ko);
      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) + metal::dot(float4(as_type<char4>(au.y)), w1);
    }
    uint mi = 0u;
    ERGO_UNROLL for (; mi + 4u <= TM; mi += 4u) {
      const float4 s4 = ergo_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    }
    ERGO_UNROLL for (; mi + 2u <= TM; mi += 2u) {
      const float2 s2 = ergo_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    }
    if (mi < TM) ds[mi] = ergo_half_simd_sum_f(ds[mi]);
    ERGO_UNROLL for (uint m = 0u; m < TM; ++m) {
      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    }
  }
  if (valid_n && l16 == 0u) {
    ERGO_UNROLL for (uint m = 0u; m < TM; ++m) out_C[size_t(m) * N + n] = facc[m];
  }
}

[[kernel]] void k_ergo_hi6_lut64_decode(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant ErgoSioqGemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
  const device int8_t* lut = (const device int8_t*)scales_packed;
  const uint half_sg = lane >> 4u, l16 = lane & 15u;
  const uint n_sg_base = tgid.x * 8u + sg * 2u;
  if (n_sg_base >= a.N) return;
  const uint n = n_sg_base + half_sg;
  const bool valid_n = (n < a.N);
  const uint n_safe = valid_n ? n : 0u;
  const uint K = a.K, nb = K >> 7u, lo_bytes = K >> 1u, row_bytes = lo_bytes + (K >> 2u);
  const device uint32_t* lo4_32 = (const device uint32_t*)(codes + size_t(n_safe) * row_bytes);
  const device uint16_t* hi2_16 = (const device uint16_t*)(codes + size_t(n_safe) * row_bytes + lo_bytes);
  const device half* s_row = (const device half*)(scales_packed + 64u) + size_t(n_safe) * nb;
  switch (a.M) {
    case 1u: ergo_hi6_lut64_decode_impl<1u>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 2u: ergo_hi6_lut64_decode_impl<2u>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 3u: ergo_hi6_lut64_decode_impl<3u>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 4u: ergo_hi6_lut64_decode_impl<4u>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 5u: ergo_hi6_lut64_decode_impl<5u>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 6u: ergo_hi6_lut64_decode_impl<6u>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    case 7u: ergo_hi6_lut64_decode_impl<7u>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    default: ergo_hi6_lut64_decode_impl<8u>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
  }
}

// 4b. HI6 + 64B int8 LUT Prefill (Metal 4.1 NAX 64x64, Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1))
[[kernel]] void k_ergo_hi6_lut64_prefill(
    const device int8_t*  act_i8        [[buffer(0)]],
    const device float*   act_scales_b  [[buffer(1)]],
    const device uint8_t* codes         [[buffer(2)]],
    const device uint8_t* scales_packed [[buffer(3)]],
    device float*         out_C         [[buffer(4)]],
    constant ErgoSioqGemmArgs& a        [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u, row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint nb = a.K >> 7u;
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];
  const uint t = sg * 32u + lane;
  const device int8_t* lut_dev = (const device int8_t*)scales_packed;
  const uint r_loc = t >> 1u, half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u), tn = 32u * (sg & 1u);
#if ERGO_HAS_NAX
  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>, metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  ERGO_UNROLL for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;
#else
  (void)tm; (void)tn;
  for (uint r = sg; r < live_rows; r += 4u) {
    for (uint c = lane; c < live_cols; c += 32u) {
      out_C[size_t(row0 + r) * a.N + (col0 + c)] = 0.0f;
    }
  }
#endif
  const uint r_src_a = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src  = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint lo_bytes = a.K >> 1u, row_bytes = lo_bytes + (a.K >> 2u);
  const device uint8_t* lo4_row = codes + size_t(wr_src) * row_bytes;
  const device uint8_t* hi2_row = lo4_row + lo_bytes;
  const device half* scales_f16 = (const device half*)(scales_packed + 64u);
  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = (const device uint4*)(act_i8 + size_t(r_src_a) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = (threadgroup uint4*)(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if (t < 64u) {
      tg_as[t] = (t < live_rows) ? act_scales_b[size_t(row0 + t) * nb + kb] : 0.0f;
      tg_ws[t] = (t < live_cols) ? float(scales_f16[size_t(col0 + t) * nb + kb]) : 0.0f;
    }
    threadgroup char4* dst4 = (threadgroup char4*)(tg_w + r_loc * 128u + half_k * 64u);
    const device uint4* lo4_v = (const device uint4*)(lo4_row + size_t(kb) * 64u + half_k * 32u);
    const device uint2* hi2_v = (const device uint2*)(hi2_row + size_t(kb) * 32u + half_k * 16u);
    ERGO_UNROLL for (uint b = 0u; b < 2u; ++b) {
      const uint4 lq = lo4_v[b]; const uint2 hq = hi2_v[b];
      const uint32_t lv[4] = { lq.x, lq.y, lq.z, lq.w };
      const uint32_t hv[4] = { hq.x & 0xFFFFu, hq.x >> 16u, hq.y & 0xFFFFu, hq.y >> 16u };
      ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
        const uint32_t l32 = lv[j], h16 = hv[j];
        const uint base = (b * 4u + j) * 2u;
        dst4[base + 0u] = char4(
            lut_dev[((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u)],
            lut_dev[((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u)],
            lut_dev[((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u)],
            lut_dev[((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u)]);
        dst4[base + 1u] = char4(
            lut_dev[((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u)],
            lut_dev[((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u)],
            lut_dev[((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u)],
            lut_dev[((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u)]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if ERGO_HAS_NAX
    op_mul.run(a_sl, b_sl, blk_acc);
    ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc[e] += (float(blk_acc[e]) * tg_as[tm + uint(idx[1])]) * tg_ws[tn + uint(idx[0])];
    }
#else
    for (uint r = sg; r < live_rows; r += 4u) {
      const threadgroup int8_t* a_row = tg_a + r * 128u;
      const float as_l = tg_as[r];
      for (uint c = lane; c < live_cols; c += 32u) {
        const threadgroup int8_t* w_row = tg_w + c * 128u;
        int32_t dot = 0;
        for (uint kk = 0u; kk < 128u; ++kk) dot += int32_t(a_row[kk]) * int32_t(w_row[kk]);
        out_C[size_t(row0 + r) * a.N + (col0 + c)] += (float(dot) * as_l) * tg_ws[c];
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#if ERGO_HAS_NAX
  ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]), rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e];
  }
#endif
}

// 5a. Uniform HI6 Decode (L0 dense + shared experts, HI_G128_F16 / HI_ROW_F16).
//     Grid: (ceil(N/4), 1, 1), TG: (128, 1, 1)
[[kernel]] void k_ergo_hi6_decode(
    const device int8_t*  act_i8    [[buffer(0)]],
    const device float*   act_scale [[buffer(1)]],
    const device uint8_t* hi6_codes [[buffer(2)]],
    const device half*    w_scales  [[buffer(3)]],
    device float*         out_y     [[buffer(4)]],
    constant ErgoSioqGemmArgs& a    [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x * 4u + sg;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const size_t lo_bytes = size_t(a.K >> 1u);
  const size_t row_stride = lo_bytes + size_t(a.K >> 2u);
  const device uint8_t* row_p = hi6_codes + size_t(n) * row_stride;
  float acc_f = 0.0f;
  for (uint kb = 0u; kb < nb; ++kb) {
    const uint kk = (kb << 7u) + lane * 4u;
    const uint16_t lo16 = *(const device uint16_t*)(row_p + (kk >> 1u));
    const uint8_t  h8   = row_p[lo_bytes + (kk >> 2u)];
    const uint32_t b0 = lo16 & 0xFFu, b1 = lo16 >> 8u;
    const uint32_t p = (b0 & 0xFu) | (((h8 >> 0u) & 3u) << 4u)
                     | (((b0 >> 4u) | (((h8 >> 2u) & 3u) << 4u)) << 8u)
                     | (((b1 & 0xFu) | (((h8 >> 4u) & 3u) << 4u)) << 16u)
                     | (((b1 >> 4u) | (((h8 >> 6u) & 3u) << 4u)) << 24u);
    const char4 w4 = as_type<char4>(((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u);
    const char4 a4 = *(const device char4*)(act_i8 + kk);
    const int32_t d = int32_t(a4.x) * int32_t(w4.x) + int32_t(a4.y) * int32_t(w4.y)
                    + int32_t(a4.z) * int32_t(w4.z) + int32_t(a4.w) * int32_t(w4.w);
    const int32_t blk_sum = simd_sum(d);
    if (lane == 0u) {
      const float ws = (a.scale_sel != 0u) ? float(w_scales[size_t(n) * nb + kb]) : float(w_scales[n]);
      acc_f += (float(blk_sum) * ((a.scale_sel != 0u) ? act_scale[kb] : act_scale[0])) * ws;
    }
  }
  if (lane == 0u) out_y[n] = acc_f;
}

// 5b. Uniform HI6 Prefill (Metal 4.1 NAX 64x64, 8-SG 16x32, HI_G128_F16 / HI_ROW_F16).
//     Grid: (ceil(N/64), ceil(M/64), 1), TG: (256, 1, 1)
[[kernel]] void k_ergo_hi6_prefill(
    const device int8_t*  act_i8    [[buffer(0)]],
    const device float*   act_scale [[buffer(1)]],
    const device uint8_t* hi6_codes [[buffer(2)]],
    const device half*    w_scales  [[buffer(3)]],
    device float*         out_C     [[buffer(4)]],
    constant ErgoSioqGemmArgs& a    [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u, row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 2u, q_k = t & 3u;
  const uint tm = 16u * (sg >> 1u), tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;
  const size_t lo_bytes = size_t(a.K >> 1u), row_stride = lo_bytes + size_t(a.K >> 2u);
  const bool w_per_blk = (a.scale_sel != 0u);
  threadgroup int8_t tg_w[64 * 128];
#if ERGO_HAS_NAX
  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev((device int8_t*)act_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
  auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ERGO_UNROLL for (uint e = 0u; e < 16u; ++e) f_acc[e] = 0.0f;
#else
  (void)tm; (void)tn;
  for (uint r = sg; r < live_rows; r += 8u) {
    for (uint c = lane; c < live_cols; c += 32u) {
      out_C[size_t(row0 + r) * a.N + (col0 + c)] = 0.0f;
    }
  }
#endif
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* row_p = hi6_codes + size_t(wr_src) * row_stride;
  const bool as_v = (lane < 16u && tm + lane < live_rows);
  const bool ws_v = (tn + lane < live_cols);
  for (uint kb = 0u; kb < nb; ++kb) {
    threadgroup uint32_t* dst32 = (threadgroup uint32_t*)(tg_w + r_loc * 128u + q_k * 32u);
    const uint kk = (kb << 7u) + q_k * 32u;
    const uint4 lo_v = *(const device uint4*)(row_p + (kk >> 1u));
    const uint2 hi_v = *(const device uint2*)(row_p + lo_bytes + (kk >> 2u));
    const uint32_t lo_arr[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
    const uint32_t hi_arr[2] = { hi_v.x, hi_v.y };
    ERGO_UNROLL for (uint g = 0u; g < 4u; ++g) {
      const uint32_t lv = lo_arr[g];
      const uint32_t hv = (hi_arr[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
      const uint32_t b0 = lv & 0xFFu, b1 = (lv >> 8u) & 0xFFu, b2 = (lv >> 16u) & 0xFFu, b3 = lv >> 24u;
      const uint32_t h0 = hv & 0xFFu, h1 = hv >> 8u;
      const uint32_t p0 = (b0 & 0xFu) | (((h0 >> 0u) & 3u) << 4u) | (((b0 >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                        | (((b1 & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u) | (((b1 >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
      const uint32_t p1 = (b2 & 0xFu) | (((h1 >> 0u) & 3u) << 4u) | (((b2 >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                        | (((b3 & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u) | (((b3 >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
      dst32[g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
      dst32[g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    }
    const float as_l = (w_per_blk && as_v) ? act_scale[size_t(row0 + tm + lane) * nb + kb] : 0.0f;
    const float ws_l = (w_per_blk && ws_v) ? float(w_scales[size_t(col0 + tn + lane) * nb + kb]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if ERGO_HAS_NAX
    auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
    auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
    op_mul.run(a_sl, b_sl, blk_acc);
    if (w_per_blk) {
      ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
        const auto idx = blk_acc.get_multidimensional_index(e);
        f_acc[e] += (float(blk_acc[e]) * simd_shuffle(as_l, uint(idx[1]))) * simd_shuffle(ws_l, uint(idx[0]));
      }
    } else {
      ERGO_UNROLL for (uint e = 0u; e < cap; ++e) f_acc[e] += float(blk_acc[e]);
    }
#else
    (void)as_l; (void)ws_l;
    for (uint r = sg; r < live_rows; r += 8u) {
      const device int8_t* a_row = act_i8 + size_t(row0 + r) * a.K + size_t(kb) * 128u;
      const float as_r = w_per_blk ? act_scale[size_t(row0 + r) * nb + kb] : 1.0f;
      for (uint c = lane; c < live_cols; c += 32u) {
        const threadgroup int8_t* w_row = tg_w + c * 128u;
        int32_t dot = 0;
        for (uint k2 = 0u; k2 < 128u; ++k2) dot += int32_t(a_row[k2]) * int32_t(w_row[k2]);
        if (w_per_blk) {
          out_C[size_t(row0 + r) * a.N + (col0 + c)] += (float(dot) * as_r) * float(w_scales[size_t(col0 + c) * nb + kb]);
        } else {
          out_C[size_t(row0 + r) * a.N + (col0 + c)] += float(dot);
        }
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#if ERGO_HAS_NAX
  ERGO_UNROLL for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]), rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = w_per_blk
          ? f_acc[e]
          : ((f_acc[e] * act_scale[row0 + rr]) * float(w_scales[col0 + cc]));
    }
  }
#else
  if (!w_per_blk) {
    for (uint r = sg; r < live_rows; r += 8u) {
      for (uint c = lane; c < live_cols; c += 32u) {
        const float v = out_C[size_t(row0 + r) * a.N + (col0 + c)];
        out_C[size_t(row0 + r) * a.N + (col0 + c)] = (v * act_scale[row0 + r]) * float(w_scales[col0 + c]);
      }
    }
  }
#endif
}

// 6. Ergo ReLU^2 + optional per-expert output RMSNorm (eps=1e-12).
[[kernel, max_total_threads_per_threadgroup(256)]] void k_ergo_relu2_expert_norm(
    const device float* x_in   [[buffer(0)]],
    const device float* norm_w [[buffer(1)]],
    device float*       y_out  [[buffer(2)]],
    constant ErgoRelu2NormArgs& a [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint row = tgid.y;
  if (row >= a.rows) return;
  const device float* src = x_in + size_t(row) * a.cols;
  device float* dst = y_out + size_t(row) * a.cols;
  if (a.apply_norm == 0u) {
    for (uint c = tid; c < a.cols; c += 256u) {
      const float r = metal::max(src[c], 0.0f);
      dst[c] = r * r;
    }
    return;
  }
  float sq = 0.0f;
  for (uint c = tid; c < a.cols; c += 256u) {
    const float v = src[c];
    sq = metal::fma(v, v, sq);
  }
  threadgroup float tg_sum[8];
  const float ss = simd_sum(sq);
  if (lane == 0u) tg_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = simd_sum((lane < 8u) ? tg_sum[lane] : 0.0f);
  const float inv_rms = metal::rsqrt(tot / float(a.cols) + a.eps);
  for (uint c = tid; c < a.cols; c += 256u) {
    dst[c] = (src[c] * inv_rms) * norm_w[c];
  }
}

// 7. Ergo numerically stable gated spherical residual mix (s < 1 vs s >= 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void k_ergo_spherical_res_mix(
    const device float* residual [[buffer(0)]],
    const device float* branch   [[buffer(1)]],
    device float*       out_res  [[buffer(2)]],
    constant ErgoSphericalResArgs& a [[buffer(3)]],
    uint tid                     [[thread_position_in_grid]]) {
  const size_t total = size_t(a.rows) * a.hidden;
  if (size_t(tid) >= total) return;
  const float s = a.scale_param;
  const float sig = (s >= 0.0f) ? (1.0f / (1.0f + metal::exp(-s)))
                                : (metal::exp(s) / (1.0f + metal::exp(s)));
  const float res_coef = (s < 1.0f)
      ? metal::sqrt(metal::max(1.0f - sig * sig, 0.0f))
      : sig * metal::sqrt(metal::fma(2.0f, metal::exp(-s), metal::exp(-2.0f * s)));
  out_res[tid] = metal::fma(res_coef, residual[tid], sig * branch[tid]);
}

// ============================================================================
// 8. Indexed Stacked-3D CPT-I8 r13 MoE Kernel (M >= 1, active routed slots).
//    Exact flat scale layout (sioq_format.c):
//      [all_sup_f16 (E*N*2 B) | all_u4 (E*N*ceil(nb/2) B)]
//    Grid: (ceil(N/32), rows * topk, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void k_ergo_cpt_i8_moe_indexed_r13(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scale    [[buffer(1)]],
    const device uint32_t* w_striped    [[buffer(2)]],
    const device uint8_t*  w_scales_raw [[buffer(3)]],
    const device int32_t*  pick         [[buffer(4)]],
    device float*          out_y        [[buffer(5)]],
    constant ErgoMoeCptArgs& a          [[buffer(6)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  constexpr uint NW = 13u, SG_WORDS = NW * 32u, TOTAL_BITS = 416u, STEP4 = 13u;
  constexpr uint P[4] = { 3u, 3u, 3u, 4u };
  const uint slot_idx = tgid.y;
  const uint total_slots = a.rows * a.topk;
  if (slot_idx >= total_slots) return;
  const int32_t eid_i = pick[slot_idx];
  const uint sg_row = tgid.x;
  const uint n = sg_row * 32u + lane;
  if (eid_i < 0 || uint(eid_i) >= a.num_experts) {
    if (sg == 0u && n < a.N) out_y[size_t(slot_idx) * a.N + n] = 0.0f;
    return;
  }
  const uint eid = uint(eid_i);
  const uint nb = a.K >> 7u;
  const uint total_rows = a.num_experts * a.N;
  const uint n_global = eid * a.N + n;
  const uint sg_per_expert = (a.N + 31u) >> 5u;
  const uint act_row = (a.is_down != 0u) ? slot_idx : (slot_idx / a.topk);
  const device int8_t* a_ptr = act_i8 + size_t(act_row) * a.K;
  const device float*  as_ptr = act_scale + size_t(act_row) * nb;
  const device uint32_t* sg_base = w_striped + (size_t(eid) * sg_per_expert + size_t(sg_row)) * nb * SG_WORDS;
  float f_acc = 0.0f;
  int32_t i_acc = 0;

  for (uint b = sg; b < nb; b += 8u) {
    const device uint32_t* p = sg_base + size_t(b) * SG_WORDS;
    uint32_t w[NW];
    ERGO_UNROLL for (uint s = 0u; s < 3u; ++s) {
      const uint4 v = *(const device uint4*)(p + s * 128u + lane * 4u);
      w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y; w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    }
    w[12] = p[384u + lane];
    const device char4* ab4 = (const device char4*)(a_ptr + size_t(b) * 128u);
    int32_t blk_acc = 0;
    ERGO_UNROLL for (uint g = 0u; g < 32u; ++g) {
      const char4 av = ab4[g];
      uint base_eb = g * STEP4;
      int wv[4];
      ERGO_UNROLL for (uint j = 0u; j < 4u; ++j) {
        base_eb += P[j];
        const uint bp = TOTAL_BITS - base_eb;
        const uint wi = bp >> 5u, bo = bp & 31u;
        uint val = w[wi] >> bo;
        if (bo > 16u) {
          const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
          val |= w[wi1] << (32u - bo);
        }
        wv[j] = int(ERGO_CPT_LUT_I8[ergo_cpt_idx(uint16_t(val))]);
      }
      blk_acc += int32_t(av.x) * wv[0] + int32_t(av.y) * wv[1] + int32_t(av.z) * wv[2] + int32_t(av.w) * wv[3];
    }
    if (a.scale_sel == 3u) {
      i_acc += blk_acc;
    } else if (n < a.N) {
      const float ws = ergo_trellis_scale_raw(w_scales_raw, n_global, total_rows, b, nb, a.scale_sel);
      f_acc += (float(blk_acc) * as_ptr[b]) * ws;
    }
  }
  if (a.scale_sel == 3u) {
    threadgroup int32_t tg_p32[8][32];
    tg_p32[sg][lane] = i_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && n < a.N) {
      const int32_t sum = tg_p32[0][lane] + tg_p32[1][lane] + tg_p32[2][lane] + tg_p32[3][lane]
                        + tg_p32[4][lane] + tg_p32[5][lane] + tg_p32[6][lane] + tg_p32[7][lane];
      out_y[size_t(slot_idx) * a.N + n] = (float(sum) * as_ptr[0]) * float(((const device half*)w_scales_raw)[n_global]);
    }
  } else {
    threadgroup float tg_pf[8][32];
    tg_pf[sg][lane] = f_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && n < a.N) {
      const float sum = ((tg_pf[0][lane] + tg_pf[1][lane]) + (tg_pf[2][lane] + tg_pf[3][lane]))
                      + ((tg_pf[4][lane] + tg_pf[5][lane]) + (tg_pf[6][lane] + tg_pf[7][lane]));
      out_y[size_t(slot_idx) * a.N + n] = sum;
    }
  }
}

// ============================================================================
// 9. Token Embedding Lookup (F32 or BF16 table -> FP32 [rows, hidden]).
//    Grid: (ceil(hidden/256), rows, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void k_ergo_embed_lookup(
    const device uint8_t* table [[buffer(0)]],
    const device uint*    ids   [[buffer(1)]],
    device float*         out_y [[buffer(2)]],
    constant ErgoEmbedArgs& a   [[buffer(3)]],
    uint3 tid                   [[thread_position_in_grid]]) {
  const uint col = tid.x;
  const uint row = tid.y;
  if (row >= a.rows || col >= a.hidden) return;
  const uint tok = ids[row];
  if (tok >= a.vocab) {
    out_y[size_t(row) * a.hidden + col] = 0.0f;
    return;
  }
  const size_t idx = size_t(tok) * a.hidden + col;
  out_y[size_t(row) * a.hidden + col] = ergo_load_w_f32(table, idx, a.is_bf16 != 0u);
}

// ============================================================================
// 10. RMSNorm (FP32 in -> FP32 out, F32 or BF16 weight, optional BF16 round).
//     Grid: (1, rows, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void k_ergo_rmsnorm_f32(
    const device float*   x_in   [[buffer(0)]],
    const device uint8_t* norm_w [[buffer(1)]],
    device float*         y_out  [[buffer(2)]],
    constant ErgoNormArgs& a     [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const uint row = tgid.y;
  if (row >= a.rows || a.cols == 0u) return;
  const device float* src = x_in + size_t(row) * a.cols;
  device float* dst = y_out + size_t(row) * a.cols;
  float sq = 0.0f;
  for (uint c = tid; c < a.cols; c += 256u) {
    const float v = src[c];
    sq += v * v;
  }
  threadgroup float tg_sum[8];
  const float ss = simd_sum(sq);
  if (lane == 0u) tg_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = simd_sum((lane < 8u) ? tg_sum[lane] : 0.0f);
  const float inv_rms = 1.0f / precise::sqrt(tot / float(a.cols) + a.eps);
  const bool w_bf16 = (a.flags & 1u) != 0u;
  const bool round_bf16 = (a.flags & 2u) != 0u;
  for (uint c = tid; c < a.cols; c += 256u) {
    float v = (src[c] * inv_rms) * ergo_load_w_f32(norm_w, c, w_bf16);
    if (round_bf16) v = ergo_round_bf16(v);
    dst[c] = v;
  }
}

// ============================================================================
// 11. Fused Ergo Sublayer Boundary:
//     optional shared RMSNorm + add -> post_norm -> gated spherical residual
//     -> optional next_norm (matches ergo.cu:ergo_residual_norm_f32_bf16_k).
//     Grid: (1, rows, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void k_ergo_residual_norm_f32(
    const device float*   branch_in   [[buffer(0)]],
    const device float*   res_in      [[buffer(1)]],
    const device uint8_t* post_w      [[buffer(2)]],
    const device float*   res_scale   [[buffer(3)]],
    const device uint8_t* next_w      [[buffer(4)]],
    const device float*   shared_in   [[buffer(5)]],
    const device uint8_t* shared_w    [[buffer(6)]],
    device float*         res_out     [[buffer(7)]],
    device float*         next_out    [[buffer(8)]],
    constant ErgoResNormArgs& a       [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint row = tgid.y;
  if (row >= a.rows || a.hidden == 0u) return;
  const bool has_shared = (a.flags & 1u) != 0u;
  const bool has_next = (a.flags & 2u) != 0u;
  const bool post_bf16 = (a.flags & 4u) != 0u;
  const bool next_bf16 = (a.flags & 8u) != 0u;
  const bool shared_bf16 = (a.flags & 16u) != 0u;
  const bool per_dim_scale = (a.flags & 32u) != 0u;

  const device float* b_row = branch_in + size_t(row) * a.hidden;
  const device float* r_in_row = res_in + size_t(row) * a.hidden;
  const device float* s_row = has_shared ? (shared_in + size_t(row) * a.hidden) : nullptr;
  device float* r_out_row = res_out + size_t(row) * a.hidden;
  device float* nxt_row = has_next ? (next_out + size_t(row) * a.hidden) : nullptr;

  threadgroup float tg_sum[8];
  const float inv_h = 1.0f / float(a.hidden);

  float inv_rms_s = 0.0f;
  if (has_shared) {
    float sq_s = 0.0f;
    for (uint c = tid; c < a.hidden; c += 256u) {
      const float sv = s_row[c];
      sq_s += sv * sv;
    }
    const float ss = simd_sum(sq_s);
    if (lane == 0u) tg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_s = simd_sum((lane < 8u) ? tg_sum[lane] : 0.0f);
    inv_rms_s = 1.0f / precise::sqrt(tot_s * inv_h + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float sq_b = 0.0f;
  for (uint c = tid; c < a.hidden; c += 256u) {
    float bv = b_row[c];
    if (has_shared) {
      const float sn = (s_row[c] * inv_rms_s) * ergo_load_w_f32(shared_w, c, shared_bf16);
      bv = bv + sn;
    }
    sq_b += bv * bv;
  }
  {
    const float ss = simd_sum(sq_b);
    if (lane == 0u) tg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float tot_b = simd_sum((lane < 8u) ? tg_sum[lane] : 0.0f);
  const float inv_rms_b = 1.0f / precise::sqrt(tot_b * inv_h + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float sq_r = 0.0f;
  for (uint c = tid; c < a.hidden; c += 256u) {
    float bv = b_row[c];
    if (has_shared) {
      const float sn = (s_row[c] * inv_rms_s) * ergo_load_w_f32(shared_w, c, shared_bf16);
      bv = bv + sn;
    }
    const float b_norm = (bv * inv_rms_b) * ergo_load_w_f32(post_w, c, post_bf16);
    const float s = res_scale[per_dim_scale ? c : 0u];
    const float ems = precise::exp(-s);
    const float alpha = (s >= 0.0f) ? (1.0f / (1.0f + ems))
                                    : (precise::exp(s) / (1.0f + precise::exp(s)));
    const float beta = (s < 1.0f)
        ? precise::sqrt(metal::max(1.0f - alpha * alpha, 0.0f))
        : (alpha * precise::sqrt(2.0f * ems + ems * ems));
    const float rv = alpha * b_norm + beta * r_in_row[c];
    r_out_row[c] = rv;
    sq_r += rv * rv;
  }

  if (has_next) {
    const float ss = simd_sum(sq_r);
    if (lane == 0u) tg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_r = simd_sum((lane < 8u) ? tg_sum[lane] : 0.0f);
    const float inv_rms_r = 1.0f / precise::sqrt(tot_r * inv_h + a.eps);
    for (uint c = tid; c < a.hidden; c += 256u) {
      nxt_row[c] = (r_out_row[c] * inv_rms_r) * ergo_load_w_f32(next_w, c, next_bf16);
    }
  }
}

// ============================================================================
// 12. Per-Head QK RMSNorm + Interleaved RoPE (local) / NoPE + qk_scale (global)
//     + direct KV cache store (BF16 or symmetric per-head Q8).
//     Grid: (n_q_heads + 2 * n_kv_heads, rows, 1), TG: (32, 1, 1)
//     (No double on Metal: 3-term Cody-Waite 2*pi reduction for 1M-context RoPE.)
// ============================================================================
inline float ergo_reduce_2pi_f32(float pos_f, float inv_freq) {
  // Exact 2*pi split into three IEEE FP32 constants covering > 48 mantissa bits.
  const float TWO_PI_1 = 6.28125f;
  const float TWO_PI_2 = 0.001934051513671875f;
  const float TWO_PI_3 = 1.9301969731648787e-6f;
  const float angle = pos_f * inv_freq;
  const float k = metal::rint(angle * 0.15915494309189535f);
  return ((angle - k * TWO_PI_1) - k * TWO_PI_2) - k * TWO_PI_3;
}

[[kernel, max_total_threads_per_threadgroup(32)]] void k_ergo_qk_norm_rope_store(
    const device float*    qkv_in    [[buffer(0)]],
    const device uint8_t*  q_norm_w  [[buffer(1)]],
    const device uint8_t*  k_norm_w  [[buffer(2)]],
    const device uint*     positions [[buffer(3)]],
    device float*          q_out     [[buffer(4)]],
    device uint8_t*        k_cache   [[buffer(5)]],
    device uint8_t*        v_cache   [[buffer(6)]],
    device float*          k_scales  [[buffer(7)]],
    device float*          v_scales  [[buffer(8)]],
    constant ErgoQkRopeArgs& a       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]]) {
  const uint h_idx = tgid.x;
  const uint row = tgid.y;
  if (row >= a.rows || h_idx >= a.n_q_heads + 2u * a.n_kv_heads || a.head_dim > 256u) return;
  const uint D = a.head_dim;
  const uint qkv_stride = (a.n_q_heads + 2u * a.n_kv_heads) * D;
  const uint pos = positions[row];
  const uint slot = (a.ring_slots > 0u) ? (pos % a.ring_slots) : pos;

  if (h_idx >= a.n_q_heads + a.n_kv_heads) {
    // V copy directly to KV cache (BF16 or per-head symmetric Q8).
    const uint vh = h_idx - a.n_q_heads - a.n_kv_heads;
    const device float* src = qkv_in + size_t(row) * qkv_stride + size_t(a.n_q_heads + a.n_kv_heads + vh) * D;
    const size_t kv_base = (size_t(slot) * a.n_kv_heads + vh) * D;
    if (a.kv_is_q8 == 0u) {
      device uint16_t* dst = (device uint16_t*)v_cache + kv_base;
      for (uint i = lane; i < D; i += 32u) dst[i] = ergo_f32_to_bf16_u16(src[i]);
    } else {
      float mx = 0.0f;
      for (uint i = lane; i < D; i += 32u) mx = metal::max(mx, fabs(src[i]));
      mx = simd_max(mx);
      const float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      device int8_t* dst = (device int8_t*)v_cache + kv_base;
      for (uint i = lane; i < D; i += 32u) {
        dst[i] = int8_t(metal::clamp(int(metal::rint(src[i] * inv)), -127, 127));
      }
      if (lane == 0u) v_scales[size_t(slot) * a.n_kv_heads + vh] = sc;
    }
    return;
  }

  const bool is_q = (h_idx < a.n_q_heads);
  const uint local_h = is_q ? h_idx : (h_idx - a.n_q_heads);
  const device float* src = qkv_in + size_t(row) * qkv_stride + size_t(h_idx) * D;
  const device uint8_t* nw = is_q ? q_norm_w : k_norm_w;
  const bool w_bf16 = is_q ? ((a.flags & 1u) != 0u) : ((a.flags & 2u) != 0u);

  float sq = 0.0f;
  for (uint i = lane; i < D; i += 32u) {
    const float v = src[i];
    sq += v * v;
  }
  const float inv_rms = 1.0f / precise::sqrt(simd_sum(sq) / float(D) + a.eps);

  const uint half_d = D >> 1u;
  const bool do_rope = (a.is_local != 0u);
  const bool do_qk_scale = (!do_rope && a.qk_scale != 0.0f && a.qk_scale != 1.0f);
  const float pos_f = float(pos);

  if (is_q) {
    device float* dst = q_out + size_t(row) * (a.n_q_heads * D) + size_t(local_h) * D;
    for (uint p = lane; p < half_d; p += 32u) {
      const uint i0 = 2u * p, i1 = i0 + 1u;
      float x0 = ergo_round_bf16((src[i0] * inv_rms) * ergo_load_w_f32(nw, i0, w_bf16));
      float x1 = ergo_round_bf16((src[i1] * inv_rms) * ergo_load_w_f32(nw, i1, w_bf16));
      if (do_rope) {
        const float inv_freq = 1.0f / precise::pow(a.rope_theta, float(i0) / float(D));
        const float rem = ergo_reduce_2pi_f32(pos_f, inv_freq);
        const float c = precise::cos(rem);
        const float s = precise::sin(rem);
        dst[i0] = ergo_round_bf16(x0 * c - x1 * s);
        dst[i1] = ergo_round_bf16(x0 * s + x1 * c);
      } else {
        if (do_qk_scale) {
          x0 = ergo_round_bf16(x0 * a.qk_scale);
          x1 = ergo_round_bf16(x1 * a.qk_scale);
        }
        dst[i0] = x0;
        dst[i1] = x1;
      }
    }
  } else {
    const size_t kv_base = (size_t(slot) * a.n_kv_heads + local_h) * D;
    if (a.kv_is_q8 == 0u) {
      device uint16_t* dst = (device uint16_t*)k_cache + kv_base;
      for (uint p = lane; p < half_d; p += 32u) {
        const uint i0 = 2u * p, i1 = i0 + 1u;
        float x0 = ergo_round_bf16((src[i0] * inv_rms) * ergo_load_w_f32(nw, i0, w_bf16));
        float x1 = ergo_round_bf16((src[i1] * inv_rms) * ergo_load_w_f32(nw, i1, w_bf16));
        if (do_rope) {
          const float inv_freq = 1.0f / precise::pow(a.rope_theta, float(i0) / float(D));
          const float rem = ergo_reduce_2pi_f32(pos_f, inv_freq);
          const float c = precise::cos(rem);
          const float s = precise::sin(rem);
          const float r0 = x0 * c - x1 * s;
          const float r1 = x0 * s + x1 * c;
          x0 = r0;
          x1 = r1;
        } else if (do_qk_scale) {
          x0 = x0 * a.qk_scale;
          x1 = x1 * a.qk_scale;
        }
        dst[i0] = ergo_f32_to_bf16_u16(x0);
        dst[i1] = ergo_f32_to_bf16_u16(x1);
      }
    } else {
      // Q8 K store: compute rotated values into a small per-head register/tg array.
      threadgroup float tg_k[256];
      for (uint p = lane; p < half_d; p += 32u) {
        const uint i0 = 2u * p, i1 = i0 + 1u;
        float x0 = ergo_round_bf16((src[i0] * inv_rms) * ergo_load_w_f32(nw, i0, w_bf16));
        float x1 = ergo_round_bf16((src[i1] * inv_rms) * ergo_load_w_f32(nw, i1, w_bf16));
        if (do_rope) {
          const float inv_freq = 1.0f / precise::pow(a.rope_theta, float(i0) / float(D));
          const float rem = ergo_reduce_2pi_f32(pos_f, inv_freq);
          const float c = precise::cos(rem);
          const float s = precise::sin(rem);
          tg_k[i0] = ergo_round_bf16(x0 * c - x1 * s);
          tg_k[i1] = ergo_round_bf16(x0 * s + x1 * c);
        } else {
          if (do_qk_scale) {
            x0 = ergo_round_bf16(x0 * a.qk_scale);
            x1 = ergo_round_bf16(x1 * a.qk_scale);
          }
          tg_k[i0] = x0;
          tg_k[i1] = x1;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      float mx = 0.0f;
      for (uint i = lane; i < D; i += 32u) mx = metal::max(mx, fabs(tg_k[i]));
      mx = simd_max(mx);
      const float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      device int8_t* dst = (device int8_t*)k_cache + kv_base;
      for (uint i = lane; i < D; i += 32u) {
        dst[i] = int8_t(metal::clamp(int(metal::rint(tg_k[i] * inv)), -127, 127));
      }
      if (lane == 0u) k_scales[size_t(slot) * a.n_kv_heads + local_h] = sc;
    }
  }
}

// ============================================================================
// 13. Hybrid GQA Causal / Sliding-Window Attention (BF16 or Q8 KV cache).
//     Grid: (n_q_heads, rows, 1), TG: (128, 1, 1) — 4 SGs online softmax merge.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void k_ergo_gqa_attn_f32(
    const device float*   q_in      [[buffer(0)]],
    const device uint8_t* k_cache   [[buffer(1)]],
    const device uint8_t* v_cache   [[buffer(2)]],
    const device float*   k_scales  [[buffer(3)]],
    const device float*   v_scales  [[buffer(4)]],
    const device uint*    positions [[buffer(5)]],
    device float*         attn_out  [[buffer(6)]],
    constant ErgoAttnArgs& a        [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
  const uint qh = tgid.x;
  const uint row = tgid.y;
  if (row >= a.rows || qh >= a.n_q_heads || a.head_dim > 256u) return;
  const uint D = a.head_dim;
  const uint group = a.n_q_heads / a.n_kv_heads;
  const uint kvh = qh / group;
  const uint pos = positions[row];
  const uint start = (a.window > 0u && pos + 1u > a.window) ? (pos + 1u - a.window) : 0u;
  const device float* q_row = q_in + size_t(row) * (a.n_q_heads * D) + size_t(qh) * D;

  float q_reg[8];
  float acc[8];
  const uint per_lane = (D + 31u) >> 5u;
  for (uint j = 0u; j < per_lane; ++j) {
    const uint d = lane + j * 32u;
    q_reg[j] = (d < D) ? q_row[d] : 0.0f;
    acc[j] = 0.0f;
  }

  float m_loc = -3.402823466e+38f;
  float l_loc = 0.0f;

  for (uint kp = start + sg; kp <= pos; kp += 4u) {
    const uint slot = (a.ring_slots > 0u) ? (kp % a.ring_slots) : kp;
    const size_t kv_idx = size_t(slot) * a.n_kv_heads + kvh;
    const size_t kv_base = kv_idx * D;
    float dot = 0.0f;
    if (a.kv_is_q8 == 0u) {
      const device uint16_t* k_row = (const device uint16_t*)k_cache + kv_base;
      for (uint j = 0u; j < per_lane; ++j) {
        const uint d = lane + j * 32u;
        if (d < D) dot += q_reg[j] * ergo_bf16_to_f32(k_row[d]);
      }
    } else {
      const device int8_t* k_row = (const device int8_t*)k_cache + kv_base;
      const float ksc = k_scales[kv_idx];
      for (uint j = 0u; j < per_lane; ++j) {
        const uint d = lane + j * 32u;
        if (d < D) dot += q_reg[j] * (float(k_row[d]) * ksc);
      }
    }
    const float score = simd_sum(dot) * a.scale_bits;
    const float m_new = metal::max(m_loc, score);
    const float alpha = (l_loc > 0.0f) ? precise::exp(m_loc - m_new) : 0.0f;
    const float p = precise::exp(score - m_new);
    l_loc = l_loc * alpha + p;
    m_loc = m_new;
    if (a.kv_is_q8 == 0u) {
      const device uint16_t* v_row = (const device uint16_t*)v_cache + kv_base;
      for (uint j = 0u; j < per_lane; ++j) {
        const uint d = lane + j * 32u;
        if (d < D) acc[j] = acc[j] * alpha + p * ergo_bf16_to_f32(v_row[d]);
      }
    } else {
      const device int8_t* v_row = (const device int8_t*)v_cache + kv_base;
      const float vsc = v_scales[kv_idx];
      for (uint j = 0u; j < per_lane; ++j) {
        const uint d = lane + j * 32u;
        if (d < D) acc[j] = acc[j] * alpha + p * (float(v_row[d]) * vsc);
      }
    }
  }

  threadgroup float tg_m[4];
  threadgroup float tg_l[4];
  threadgroup float tg_o[4][256];
  if (lane == 0u) {
    tg_m[sg] = m_loc;
    tg_l[sg] = l_loc;
  }
  for (uint j = 0u; j < per_lane; ++j) {
    const uint d = lane + j * 32u;
    if (d < D) tg_o[sg][d] = acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float m_g = -3.402823466e+38f;
    for (uint s = 0u; s < 4u; ++s) {
      if (tg_l[s] > 0.0f) m_g = metal::max(m_g, tg_m[s]);
    }
    float w_s[4];
    float l_g = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
      if (tg_l[s] > 0.0f) {
        w_s[s] = precise::exp(tg_m[s] - m_g);
        l_g += tg_l[s] * w_s[s];
      } else {
        w_s[s] = 0.0f;
      }
    }
    const float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
    device float* out_row = attn_out + size_t(row) * (a.n_q_heads * D) + size_t(qh) * D;
    for (uint d = lane; d < D; d += 32u) {
      float o = 0.0f;
      for (uint s = 0u; s < 4u; ++s) {
        if (w_s[s] > 0.0f) o += w_s[s] * tg_o[s][d];
      }
      out_row[d] = o * inv_l;
    }
  }
}

// ============================================================================
// 14. Lossless BF16 Dense Matvec (for router `gate_kernel` [K, N] or [N, K]).
//     Grid: (ceil(N/8), M, 1), TG: (128, 1, 1) — 4 SGs, 2 rows/SG, 16 lanes/row.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void k_ergo_bf16_matvec(
    const device uint8_t*  x_raw [[buffer(0)]],
    const device uint16_t* w_b16 [[buffer(1)]],
    device float*          out_C [[buffer(2)]],
    constant ErgoBf16Args& a     [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const uint row = tgid.y;
  const uint half_sg = lane >> 4u;
  const uint l16 = lane & 15u;
  const uint n = tgid.x * 8u + sg * 2u + half_sg;
  if (row >= a.M || n >= a.N) return;
  const bool w_k_major = (a.flags & 1u) != 0u;
  const bool x_bf16 = (a.flags & 2u) != 0u;
  float acc = 0.0f;
  for (uint k = l16; k < a.K; k += 16u) {
    const float xv = ergo_load_w_f32(x_raw, size_t(row) * a.K + k, x_bf16);
    const uint16_t wb = w_k_major ? w_b16[size_t(k) * a.N + n] : w_b16[size_t(n) * a.K + k];
    acc += xv * ergo_bf16_to_f32(wb);
  }
  const float sum = ergo_half_simd_sum_f(acc);
  if (l16 == 0u) out_C[size_t(row) * a.N + n] = sum;
}

// ============================================================================
// 15. Ergo Sigmoid + Router-Bias Top-K Router (deterministic lowest-id tie-break).
//     Grid: (rows, 1, 1), TG: (32, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(32)]] void k_ergo_sigmoid_topk_router(
    const device float*   logits      [[buffer(0)]],
    const device uint8_t* router_bias [[buffer(1)]],
    device int32_t*       top_ids     [[buffer(2)]],
    device float*         top_weights [[buffer(3)]],
    constant ErgoRouterArgs& a        [[buffer(4)]],
    uint  row                         [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.num_experts == 0u || a.top_k == 0u) return;
  const uint k = metal::min(metal::min(a.top_k, a.num_experts), 32u);
  const bool has_bias = (a.flags & 1u) != 0u;
  const bool bias_bf16 = (a.flags & 2u) != 0u;
  const bool round_w_bf16 = (a.flags & 4u) != 0u;
  const device float* l_row = logits + size_t(row) * a.num_experts;

  threadgroup int32_t s_ids[32];
  threadgroup float   s_probs[32];

  for (uint r = 0u; r < k; ++r) {
    float best_sc = -3.402823466e+38f;
    float best_p = 0.0f;
    int32_t best_id = -1;
    for (uint e = lane; e < a.num_experts; e += 32u) {
      bool taken = false;
      for (uint prev = 0u; prev < r; ++prev) {
        if (s_ids[prev] == int32_t(e)) { taken = true; break; }
      }
      if (taken) continue;
      const float z = l_row[e];
      const float p = (z >= 0.0f) ? (1.0f / (1.0f + precise::exp(-z)))
                                  : (precise::exp(z) / (1.0f + precise::exp(z)));
      const float b = has_bias ? ergo_load_w_f32(router_bias, e, bias_bf16) : 0.0f;
      const float sc = p + b;
      if (best_id < 0 || sc > best_sc || (sc == best_sc && int32_t(e) < best_id)) {
        best_sc = sc;
        best_p = p;
        best_id = int32_t(e);
      }
    }
    for (uint off = 16u; off >= 1u; off >>= 1u) {
      const float o_sc = simd_shuffle_xor(best_sc, off);
      const float o_p  = simd_shuffle_xor(best_p, off);
      const int32_t o_id = simd_shuffle_xor(best_id, off);
      if (o_id >= 0 && (best_id < 0 || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
        best_sc = o_sc;
        best_p = o_p;
        best_id = o_id;
      }
    }
    if (lane == 0u) {
      s_ids[r] = best_id;
      s_probs[r] = best_p;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float p_lane = (lane < k) ? s_probs[lane] : 0.0f;
  const float denom = simd_sum(p_lane) + 1e-20f;
  if (lane < k) {
    float w = (p_lane / denom) * a.routed_scaling_factor;
    if (round_w_bf16) w = ergo_round_bf16(w);
    top_ids[size_t(row) * a.top_k + lane] = s_ids[lane];
    top_weights[size_t(row) * a.top_k + lane] = w;
  }
}

// ============================================================================
// 16. Per-Expert Output RMSNorm + Weighted Top-K Sum (FP32).
//     Grid: (rows, 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void k_ergo_expert_rmsnorm_sum_f32(
    const device float*    ey            [[buffer(0)]],
    const device uint8_t*  expert_norm_w [[buffer(1)]],
    const device int32_t*  picks         [[buffer(2)]],
    const device float*    weights       [[buffer(3)]],
    device float*          out_y         [[buffer(4)]],
    constant ErgoExpertSumArgs& a        [[buffer(5)]],
    uint  row                            [[threadgroup_position_in_grid]],
    uint  tid                            [[thread_index_in_threadgroup]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.dims == 0u || a.top_k == 0u) return;
  const uint k = metal::min(a.top_k, 32u);
  const bool per_exp_norm = (a.flags & 1u) != 0u;
  const bool norm_bf16 = (a.flags & 2u) != 0u;
  const bool round_bf16 = (a.flags & 4u) != 0u;
  const float inv_d = 1.0f / float(a.dims);

  threadgroup int32_t s_eid[32];
  threadgroup float   s_w[32];
  threadgroup float   s_inv_rms[32];

  for (uint s = sg; s < k; s += 8u) {
    const int32_t eid = picks[size_t(row) * a.top_k + s];
    if (eid < 0 || uint(eid) >= a.num_experts) {
      if (lane == 0u) { s_eid[s] = -1; s_w[s] = 0.0f; s_inv_rms[s] = 0.0f; }
      continue;
    }
    const device float* src = ey + (size_t(row) * a.top_k + s) * a.dims;
    float sq = 0.0f;
    for (uint j = lane; j < a.dims; j += 32u) {
      const float v = src[j];
      sq += v * v;
    }
    const float tot = simd_sum(sq);
    if (lane == 0u) {
      s_eid[s] = eid;
      s_w[s] = weights[size_t(row) * a.top_k + s];
      s_inv_rms[s] = 1.0f / precise::sqrt(tot * inv_d + a.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* dst = out_y + size_t(row) * a.dims;
  for (uint j = tid; j < a.dims; j += 256u) {
    float acc = 0.0f;
    for (uint s = 0u; s < k; ++s) {
      const int32_t eid = s_eid[s];
      if (eid < 0) continue;
      const float y = ey[(size_t(row) * a.top_k + s) * a.dims + j];
      const size_t nw_idx = per_exp_norm ? (size_t(eid) * a.dims + j) : j;
      float yn = (y * s_inv_rms[s]) * ergo_load_w_f32(expert_norm_w, nw_idx, norm_bf16);
      if (round_bf16) yn = ergo_round_bf16(yn);
      acc += s_w[s] * yn;
    }
    dst[j] = acc;
  }
}

// ============================================================================
// 17. Deterministic Argmax over FP32 Vocab Logits (lowest id wins ties).
//     Grid: (rows, 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void k_ergo_argmax_f32(
    const device float* logits  [[buffer(0)]],
    device uint*        out_ids [[buffer(1)]],
    constant ErgoArgmaxArgs& a  [[buffer(2)]],
    uint  row                   [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.vocab == 0u) return;
  const device float* l_row = logits + size_t(row) * a.vocab;
  float best_v = -3.402823466e+38f;
  uint best_i = 0u;
  for (uint i = tid; i < a.vocab; i += 256u) {
    const float v = l_row[i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  for (uint off = 16u; off >= 1u; off >>= 1u) {
    const float ov = simd_shuffle_xor(best_v, off);
    const uint  oi = simd_shuffle_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  threadgroup float tg_v[8];
  threadgroup uint  tg_i[8];
  if (lane == 0u) { tg_v[sg] = best_v; tg_i[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? tg_v[lane] : -3.402823466e+38f;
    uint  i = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
    for (uint off = 4u; off >= 1u; off >>= 1u) {
      const float ov = simd_shuffle_xor(v, off);
      const uint  oi = simd_shuffle_xor(i, off);
      if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    if (lane == 0u) out_ids[row] = i;
  }
}
