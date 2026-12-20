// ============================================================================
// SiOQ v0.9.8 Canonical Kimi-K3 / Kimi-K3.1-Pro Metal 4.1 NAX Kernels
//   1. SplitMix64 + exact 7-stage FWHT-128 + per-K=128 symmetric INT8 quant
//      (exact butterfly order matching sioq/src/core/sioq_math.c:sioq_fwht128_1d)
//   2. POP25 k=1 (rate_q4=4, 4 uint32 words/block, state_bits=12, closed ring128,
//      32-lane uint4 stripe-major, TILE128_FP16 / G128_F16 / ROW_U4_G128):
//        - k3_v098_pop25_k1_decode   (M=1..8, exact FP32 dot -> 0-ULP, odd-N safe)
//        - k3_v098_pop25_k1_prefill  (Metal 4.1 NAX 64x64 + SIMD fallback -> 0-ULP)
//        - k3_v098_pop25_k1_xp_up    (routed MoE gate|up + in-TG H128*D_L + SiTU)
//        - k3_v098_pop25_k1_xp_down  (routed MoE down + in-TG H128*D_L)
//   3. HI6 (scale_mode=12) & HI6_LUT64 (scale_mode=22, 64B int8 LUT + G128 fp16):
//        - k3_v098_hi6_decode        (M=1..8, hoisted exact FP32 dot -> 0-ULP)
//        - k3_v098_hi6_prefill       (Metal 4.1 NAX 64x64 + SIMD fallback -> 0-ULP)
//
// All kernels compile cleanly under MTLMathModeSafe + Precise math functions.
// Exact 0-ULP note: inside any K=128 block, int8xint8 partial sums satisfy
//   - POP25:     |sum| <= 128 * 127 * 12  =   195,072 < 2^18 << 2^24
//   - HI6/LUT64: |sum| <= 128 * 128 * 128 = 2,097,152 = 2^21 << 2^24
// so FP32 dot/fma + XOR-tree sum inside kb is 100% bit-exact (0-ULP).
// ============================================================================
#include "kimi_common.h"
#pragma clang fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define K3_V098_HAS_NAX 1
#endif

constant constexpr float K3_V098_INV_SQRT128 = 0.088388347648318443f;
constant constexpr uint  K3_V098_SCALE_TILE128_FP16     = 1u;
constant constexpr uint  K3_V098_SCALE_TRELLIS_G128_F16 = 16u;
constant constexpr uint  K3_V098_SCALE_HI6_LUT64_G128   = 22u;

struct K3V098GemmArgs {
  uint M;
  uint N;
  uint K;
  uint scale_mode;
  uint out_bf16;   // 0 = float32 out_C, 1 = bfloat16 out_C
  uint x_stride;   // 0 => K (used by act_quant)
  uint y_stride;   // 0 => N (used by out_C / inv_fwht)
  uint use_rot;    // 1 => apply ROT_H128 sign flip + FWHT-128
  ulong rot_seed;  // rot_seed_right (for input) or rot_seed_left (for output)
};

struct K3V098ExpertSlot {
  ulong w1p, w1s, w3p, w3s, w2p, w2s;
  uint tier;
  uint pad;
};

struct K3V098XpArgs {
  uint K;
  uint N;
  uint topk;
  uint rows_max;
  uint scale_mode;
  uint use_rot;
  float beta;
  float lin;
  ulong rot_seed_l;
  ulong rot_seed_r;
};

struct K3V098SituArgs {
  uint count;
  float beta;
  float lin;
};

[[kernel]] void k3_v098_situ(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up   [[buffer(1)]],
    device bfloat*       out  [[buffer(2)]],
    constant K3V098SituArgs& a [[buffer(3)]],
    uint tid                  [[thread_position_in_grid]]) {
  if (tid >= a.count) return;
  out[tid] = bfloat(k3_situ(float(gate[tid]), float(up[tid]), a.beta, a.lin));
}

// ============================================================================
// Exact SiOQ helpers: SplitMix64, POP25 (12-bit closed ring128), FWHT-128
// ============================================================================

inline ulong k3_v098_splitmix64_next(thread ulong& st) {
  st += 0x9E3779B97F4A7C15ULL;
  ulong z = st;
  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31u);
}

// Compute the 64-bit sign mask for word index `word_idx = elem_idx >> 6`.
// Exact match to sioq/src/core/sioq_math.c:sioq_gen_signs(seed, len, out_signs).
inline ulong k3_v098_sign_bits64(ulong seed, uint word_idx) {
  ulong st = seed + ulong(word_idx + 1u) * 0x9E3779B97F4A7C15ULL;
  ulong z = st;
  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31u);
}

inline float k3_v098_sign_val(ulong bits64, uint bit_idx) {
  return ((bits64 >> (bit_idx & 63u)) & 1ULL) ? 1.0f : -1.0f;
}

// Exact POP25 evaluator: include/sioq_math.h:sioq_pop25_eval_i8
inline int8_t k3_v098_pop25_i8(uint16_t state16) {
  const uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
  return int8_t(int(popcount(m)) - 12);
}

inline float k3_v098_half_simd_sum_f(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float2 k3_v098_half_simd_sum2_f(float2 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float4 k3_v098_half_simd_sum4_f(float4 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

// Exact 7-stage FWHT-128 butterfly in one 32-lane simdgroup (4 elements/lane).
// Butterfly order h = 1, 2, 4, 8, 16, 32, 64 matches sioq_fwht128_1d bit-for-bit!
inline float4 k3_v098_simd_fwht128(float4 v, uint lane) {
  // h = 1
  {
    const float u0 = v.x, w0 = v.y;
    const float u1 = v.z, w1 = v.w;
    v = float4(u0 + w0, u0 - w0, u1 + w1, u1 - w1);
  }
  // h = 2
  {
    const float u0 = v.x, w0 = v.z;
    const float u1 = v.y, w1 = v.w;
    v = float4(u0 + w0, u1 + w1, u0 - w0, u1 - w1);
  }
  // h = 4, 8, 16, 32, 64 -> simd shuffle masks 1, 2, 4, 8, 16
  #pragma unroll
  for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
    const bool hi = (lane & mask) != 0u;
    const float4 other = float4(
        simd_shuffle_xor(v.x, mask),
        simd_shuffle_xor(v.y, mask),
        simd_shuffle_xor(v.z, mask),
        simd_shuffle_xor(v.w, mask));
    v = hi ? (other - v) : (v + other);
  }
  return v * K3_V098_INV_SQRT128;
}

// Decode 8 consecutive POP25 k=1 (rate_q4=4, state_bits=12, closed ring128) weights
// at group index `g = 0..15` (weights t = g*8 .. g*8+7) from one row's uint4 word block.
// Exact match to sioq_trellis_decode_128:
//   rev_pos(t) = 127 - t, widx = rev_pos >> 5, boff = rev_pos & 31, s12 = ring_win(wd, 4, rev_pos, 12),
//   q = pop25_eval_i8(s12 << 4).
inline void k3_v098_pop25_k1_unpack8_f4(
    uint4 wd,
    uint g,
    thread float4& w0,
    thread float4& w1) {
  const uint wi = g >> 2u;          // 0..3 (32 weights per word)
  const uint sub = g & 3u;          // 0..3 (8 weights per group)
  const uint32_t cur = (wi == 0u) ? wd.w : (wi == 1u) ? wd.z : (wi == 2u) ? wd.y : wd.x;
  const uint32_t nxt = (wi == 0u) ? wd.x : (wi == 1u) ? wd.w : (wi == 2u) ? wd.z : wd.y;
  const uint64_t pair64 = (uint64_t(nxt) << 32u) | uint64_t(cur);
  const uint bo0 = 31u - sub * 8u;
  w0 = float4(
      float(k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 0u)) & 0xFFFu) << 4u))),
      float(k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 1u)) & 0xFFFu) << 4u))),
      float(k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 2u)) & 0xFFFu) << 4u))),
      float(k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 3u)) & 0xFFFu) << 4u))));
  w1 = float4(
      float(k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 4u)) & 0xFFFu) << 4u))),
      float(k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 5u)) & 0xFFFu) << 4u))),
      float(k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 6u)) & 0xFFFu) << 4u))),
      float(k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 7u)) & 0xFFFu) << 4u))));
}

inline void k3_v098_pop25_k1_unpack8_c4(
    uint4 wd,
    uint g,
    thread char4& w0,
    thread char4& w1) {
  const uint wi = g >> 2u;
  const uint sub = g & 3u;
  const uint32_t cur = (wi == 0u) ? wd.w : (wi == 1u) ? wd.z : (wi == 2u) ? wd.y : wd.x;
  const uint32_t nxt = (wi == 0u) ? wd.x : (wi == 1u) ? wd.w : (wi == 2u) ? wd.z : wd.y;
  const uint64_t pair64 = (uint64_t(nxt) << 32u) | uint64_t(cur);
  const uint bo0 = 31u - sub * 8u;
  w0 = char4(
      k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 0u)) & 0xFFFu) << 4u)),
      k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 1u)) & 0xFFFu) << 4u)),
      k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 2u)) & 0xFFFu) << 4u)),
      k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 3u)) & 0xFFFu) << 4u)));
  w1 = char4(
      k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 4u)) & 0xFFFu) << 4u)),
      k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 5u)) & 0xFFFu) << 4u)),
      k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 6u)) & 0xFFFu) << 4u)),
      k3_v098_pop25_i8(uint16_t(((pair64 >> (bo0 - 7u)) & 0xFFFu) << 4u)));
}

inline float k3_v098_trellis_scale_n(
    const device uint8_t* scales,
    uint N,
    uint row,
    uint kb,
    uint nb,
    uint scale_mode) {
  if (scale_mode == K3_V098_SCALE_TILE128_FP16) {
    const device half* ts = (const device half*)scales;
    return float(ts[size_t(row >> 7u) * nb + kb]);
  }
  if (scale_mode == K3_V098_SCALE_TRELLIS_G128_F16) {
    const device half* gs = (const device half*)scales;
    return float(gs[size_t(row) * nb + kb]);
  }
  const device half* sup = (const device half*)scales;
  const uint sub_row_bytes = (nb + 1u) >> 1u;
  const device uint8_t* u4 = scales + size_t(N) * 2u;
  const uint8_t by = u4[size_t(row) * sub_row_bytes + (kb >> 1u)];
  const uint nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
  return float(sup[row]) * (float(nib + 1u) * 0.0625f);
}

// ============================================================================
// 1. Activation Signed FWHT-128 + Per-K=128 Symmetric INT8 Quantizer
//    Grid: (K/128, M, 1), TG: (32, 1, 1)
// ============================================================================

[[kernel]] void k3_v098_act_quant_fwht128_i8_blk128(
    const device bfloat*   x_bf16       [[buffer(0)]],
    device int8_t*         act_i8       [[buffer(1)]],
    device float*          act_scales_b [[buffer(2)]],
    constant K3V098GemmArgs& a          [[buffer(3)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint kb = tgid.x;
  const uint m  = tgid.y;
  const uint nb = a.K >> 7u;
  if (m >= a.M || kb >= nb) return;
  const uint x_stride = (a.x_stride != 0u) ? a.x_stride : a.K;
  const uint k0 = kb * 128u + lane * 4u;
  const uint2 raw = *(const device uint2*)(x_bf16 + size_t(m) * x_stride + k0);
  float4 v = k3_bf16x4(raw);
  if (a.use_rot != 0u) {
    const ulong sbits = k3_v098_sign_bits64(a.rot_seed, k0 >> 6u);
    const uint b0 = k0 & 63u;
    v.x *= k3_v098_sign_val(sbits, b0 + 0u);
    v.y *= k3_v098_sign_val(sbits, b0 + 1u);
    v.z *= k3_v098_sign_val(sbits, b0 + 2u);
    v.w *= k3_v098_sign_val(sbits, b0 + 3u);
    v = k3_v098_simd_fwht128(v, lane);
  }
  float amax = metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)),
                          metal::max(metal::fabs(v.z), metal::fabs(v.w)));
  amax = simd_max(amax);
  const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float inv = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
  const int4 q = clamp(int4(rint(v * inv)), int4(-127), int4(127));
  *(device char4*)(act_i8 + size_t(m) * a.K + k0) = char4(q.x, q.y, q.z, q.w);
  if (lane == 0u) {
    act_scales_b[size_t(m) * nb + kb] = scale;
  }
}

// ============================================================================
// 2. Output Inverse FWHT-128 + D_L Sign Flip (for 2D-rotated POP25 k=1)
//    Grid: (N/128, M, 1), TG: (32, 1, 1)
// ============================================================================

[[kernel]] void k3_v098_out_inv_fwht128_f32(
    device float*          y_f32        [[buffer(0)]],
    constant K3V098GemmArgs& a          [[buffer(1)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint nb_idx = tgid.x;
  const uint m = tgid.y;
  if (m >= a.M || nb_idx >= (a.N >> 7u)) return;
  const uint y_stride = (a.y_stride != 0u) ? a.y_stride : a.N;
  const uint n0 = nb_idx * 128u + lane * 4u;
  device float4* ptr = (device float4*)(y_f32 + size_t(m) * y_stride + n0);
  float4 v = *ptr;
  if (a.use_rot != 0u) {
    v = k3_v098_simd_fwht128(v, lane);
    const ulong sbits = k3_v098_sign_bits64(a.rot_seed, n0 >> 6u);
    const uint b0 = n0 & 63u;
    v.x *= k3_v098_sign_val(sbits, b0 + 0u);
    v.y *= k3_v098_sign_val(sbits, b0 + 1u);
    v.z *= k3_v098_sign_val(sbits, b0 + 2u);
    v.w *= k3_v098_sign_val(sbits, b0 + 3u);
  }
  *ptr = v;
}

[[kernel]] void k3_v098_out_inv_fwht128_bf16(
    const device float*    y_in         [[buffer(0)]],
    device bfloat*         y_out        [[buffer(1)]],
    constant K3V098GemmArgs& a          [[buffer(2)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint nb_idx = tgid.x;
  const uint m = tgid.y;
  if (m >= a.M || nb_idx >= (a.N >> 7u)) return;
  const uint y_stride = (a.y_stride != 0u) ? a.y_stride : a.N;
  const uint n0 = nb_idx * 128u + lane * 4u;
  float4 v = *(const device float4*)(y_in + size_t(m) * a.N + n0);
  if (a.use_rot != 0u) {
    v = k3_v098_simd_fwht128(v, lane);
    const ulong sbits = k3_v098_sign_bits64(a.rot_seed, n0 >> 6u);
    const uint b0 = n0 & 63u;
    v.x *= k3_v098_sign_val(sbits, b0 + 0u);
    v.y *= k3_v098_sign_val(sbits, b0 + 1u);
    v.z *= k3_v098_sign_val(sbits, b0 + 2u);
    v.w *= k3_v098_sign_val(sbits, b0 + 3u);
  }
  device bfloat* dst = y_out + size_t(m) * y_stride + n0;
  dst[0] = bfloat(v.x); dst[1] = bfloat(v.y); dst[2] = bfloat(v.z); dst[3] = bfloat(v.w);
}

// ============================================================================
// 3. POP25 k=1 (rate_q4=4, 4 uint32 words/block, state_bits=12, stripe32)
//    Decode M=1..8 (8 rows/TG, 2 rows/SG, exact FP32 dot -> 0-ULP, odd-N safe)
//    Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1)
// ============================================================================

template <uint TM, bool UNROLL2>
inline void k3_v098_pop25_k1_decode_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales_b,
    const device uint4*    w_striped,
    const device uint8_t*  scales,
    device void*           out_C,
    constant K3V098GemmArgs& a,
    uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float facc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) facc[m] = 0.0f;

  const uint n_safe = valid_n ? n : 0u;
  const uint sg_row = n_safe >> 5u;
  const uint r_lane = n_safe & 31u;
  const device uint4* sg_base = w_striped + size_t(sg_row) * nb * 32u + r_lane;

  uint kb = 0u;
  if constexpr (UNROLL2) {
    for (; kb + 1u < nb; kb += 2u) {
      const uint ko0 = kb * 128u + l16 * 8u;
      const uint ko1 = ko0 + 128u;
      const uint4 wd0 = valid_n ? sg_base[size_t(kb) * 32u] : uint4(0u);
      const uint4 wd1 = valid_n ? sg_base[size_t(kb + 1u) * 32u] : uint4(0u);
      float4 w00, w01, w10, w11;
      k3_v098_pop25_k1_unpack8_f4(wd0, l16, w00, w01);
      k3_v098_pop25_k1_unpack8_f4(wd1, l16, w10, w11);
      const float ws0 = valid_n ? k3_v098_trellis_scale_n(scales, N, n_safe, kb, nb, a.scale_mode) : 0.0f;
      const float ws1 = valid_n ? k3_v098_trellis_scale_n(scales, N, n_safe, kb + 1u, nb, a.scale_mode) : 0.0f;

      float d0[TM], d1[TM];
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au0 = *(const device uint2*)(act_i8 + size_t(m) * K + ko0);
        d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
                metal::dot(float4(as_type<char4>(au0.y)), w01);
      }
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au1 = *(const device uint2*)(act_i8 + size_t(m) * K + ko1);
        d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
                metal::dot(float4(as_type<char4>(au1.y)), w11);
      }

      uint mi = 0u;
      #pragma unroll
      for (; mi + 4u <= TM; mi += 4u) {
        const float4 s0 = k3_v098_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
        const float4 s1 = k3_v098_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
      }
      #pragma unroll
      for (; mi + 2u <= TM; mi += 2u) {
        const float2 s0 = k3_v098_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
        const float2 s1 = k3_v098_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
      }
      if (mi < TM) {
        d0[mi] = k3_v098_half_simd_sum_f(d0[mi]);
        d1[mi] = k3_v098_half_simd_sum_f(d1[mi]);
      }

      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        facc[m] += (d0[m] * act_scales_b[size_t(m) * nb + kb]) * ws0;
        facc[m] += (d1[m] * act_scales_b[size_t(m) * nb + kb + 1u]) * ws1;
      }
    }
  }

  for (; kb < nb; ++kb) {
    const uint ko = kb * 128u + l16 * 8u;
    const uint4 wd = valid_n ? sg_base[size_t(kb) * 32u] : uint4(0u);
    float4 w0, w1;
    k3_v098_pop25_k1_unpack8_f4(wd, l16, w0, w1);
    const float ws = valid_n ? k3_v098_trellis_scale_n(scales, N, n_safe, kb, nb, a.scale_mode) : 0.0f;

    float ds[TM];
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const uint2 au = *(const device uint2*)(act_i8 + size_t(m) * K + ko);
      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
              metal::dot(float4(as_type<char4>(au.y)), w1);
    }

    uint mi = 0u;
    #pragma unroll
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 s4 = k3_v098_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    }
    #pragma unroll
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 s2 = k3_v098_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    }
    if (mi < TM) {
      ds[mi] = k3_v098_half_simd_sum_f(ds[mi]);
    }

    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    }
  }

  if (valid_n && l16 == 0u) {
    const uint y_stride = (a.y_stride != 0u) ? a.y_stride : N;
    if (a.out_bf16 != 0u) {
      device bfloat* out_b = (device bfloat*)out_C;
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) out_b[size_t(m) * y_stride + n] = bfloat(facc[m]);
    } else {
      device float* out_f = (device float*)out_C;
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) out_f[size_t(m) * y_stride + n] = facc[m];
    }
  }
}

[[kernel]] void k3_v098_pop25_k1_decode(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scales_b [[buffer(1)]],
    const device uint4*    w_striped    [[buffer(2)]],
    const device uint8_t*  scales       [[buffer(3)]],
    device void*           out_C        [[buffer(4)]],
    constant K3V098GemmArgs& a          [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
  const uint half_sg   = lane >> 4u;
  const uint l16       = lane & 15u;
  const uint n_sg_base = tgid.x * 8u + sg * 2u;
  if (n_sg_base >= a.N) return;
  const uint n         = n_sg_base + half_sg;
  const bool valid_n   = (n < a.N);
  const uint K = a.K;
  const uint nb = K >> 7u;

  switch (a.M) {
    case 1u: k3_v098_pop25_k1_decode_impl<1u, true >(act_i8, act_scales_b, w_striped, scales, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 2u: k3_v098_pop25_k1_decode_impl<2u, true >(act_i8, act_scales_b, w_striped, scales, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 3u: k3_v098_pop25_k1_decode_impl<3u, true >(act_i8, act_scales_b, w_striped, scales, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 4u: k3_v098_pop25_k1_decode_impl<4u, true >(act_i8, act_scales_b, w_striped, scales, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 5u: k3_v098_pop25_k1_decode_impl<5u, false>(act_i8, act_scales_b, w_striped, scales, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 6u: k3_v098_pop25_k1_decode_impl<6u, false>(act_i8, act_scales_b, w_striped, scales, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 7u: k3_v098_pop25_k1_decode_impl<7u, false>(act_i8, act_scales_b, w_striped, scales, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    default: k3_v098_pop25_k1_decode_impl<8u, false>(act_i8, act_scales_b, w_striped, scales, out_C, a, a.N, K, nb, n, valid_n, l16); break;
  }
}

// ============================================================================
// 4. POP25 k=1 Metal 4.1 NAX 64x64 Prefill GEMM (exact 0-ULP, odd-N safe)
//    Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1)
// ============================================================================

[[kernel]] void k3_v098_pop25_k1_prefill(
    const device int8_t*   act_i8       [[buffer(0)]],
    const device float*    act_scales_b [[buffer(1)]],
    const device uint4*    w_striped    [[buffer(2)]],
    const device uint8_t*  scales       [[buffer(3)]],
    device void*           out_C        [[buffer(4)]],
    constant K3V098GemmArgs& a          [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint nb = a.K >> 7u;
  const uint y_stride = (a.y_stride != 0u) ? a.y_stride : a.N;

#if defined(K3_V098_HAS_NAX)
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];

  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));

  auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint r_src_a = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src  = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint sg_row  = wr_src >> 5u;
  const uint r_lane  = wr_src & 31u;
  const device uint4* sg_base = w_striped + size_t(sg_row) * nb * 32u + r_lane;

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = (const device uint4*)(act_i8 + size_t(r_src_a) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = (threadgroup uint4*)(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];

    if (t < 64u) {
      tg_as[t] = (t < live_rows) ? act_scales_b[size_t(row0 + t) * nb + kb] : 0.0f;
      tg_ws[t] = (t < live_cols) ? k3_v098_trellis_scale_n(scales, a.N, col0 + t, kb, nb, a.scale_mode) : 0.0f;
    }

    const uint4 wd = sg_base[size_t(kb) * 32u];
    threadgroup char4* dst4 = (threadgroup char4*)(tg_w + r_loc * 128u + half_k * 64u);
    const uint g0 = half_k * 8u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      char4 c0, c1;
      k3_v098_pop25_k1_unpack8_c4(wd, g0 + j, c0, c1);
      dst4[j * 2u + 0u] = c0;
      dst4[j * 2u + 1u] = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_mul.run(a_sl, b_sl, blk_acc);

    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc[e] += (float(blk_acc[e]) * tg_as[tm + uint(idx[1])]) * tg_ws[tn + uint(idx[0])];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      if (a.out_bf16 != 0u) {
        ((device bfloat*)out_C)[size_t(row0 + rr) * y_stride + (col0 + cc)] = bfloat(f_acc[e]);
      } else {
        ((device float*)out_C)[size_t(row0 + rr) * y_stride + (col0 + cc)] = f_acc[e];
      }
    }
  }
#else
  // Portable SIMD fallback for compilers < Metal 4.0 (exact 0-ULP vs C reference).
  const uint t = sg * 32u + lane;
  for (uint cc = t; cc < live_cols; cc += 128u) {
    const uint n = col0 + cc;
    const uint sg_row = n >> 5u;
    const uint r_lane = n & 31u;
    const device uint4* sg_base = w_striped + size_t(sg_row) * nb * 32u + r_lane;
    for (uint rr = 0u; rr < live_rows; ++rr) {
      const uint m = row0 + rr;
      float acc = 0.0f;
      for (uint kb = 0u; kb < nb; ++kb) {
        const uint4 wd = sg_base[size_t(kb) * 32u];
        int32_t dot_b = 0;
        const device int8_t* ab = act_i8 + size_t(m) * a.K + size_t(kb) * 128u;
        for (uint g = 0u; g < 16u; ++g) {
          char4 w0, w1;
          k3_v098_pop25_k1_unpack8_c4(wd, g, w0, w1);
          const uint o = g * 8u;
          dot_b += int(ab[o + 0u]) * int(w0.x) + int(ab[o + 1u]) * int(w0.y) +
                   int(ab[o + 2u]) * int(w0.z) + int(ab[o + 3u]) * int(w0.w) +
                   int(ab[o + 4u]) * int(w1.x) + int(ab[o + 5u]) * int(w1.y) +
                   int(ab[o + 6u]) * int(w1.z) + int(ab[o + 7u]) * int(w1.w);
        }
        const float ws = k3_v098_trellis_scale_n(scales, a.N, n, kb, nb, a.scale_mode);
        acc += (float(dot_b) * act_scales_b[size_t(m) * nb + kb]) * ws;
      }
      if (a.out_bf16 != 0u) {
        ((device bfloat*)out_C)[size_t(m) * y_stride + n] = bfloat(acc);
      } else {
        ((device float*)out_C)[size_t(m) * y_stride + n] = acc;
      }
    }
  }
#endif
}

// ============================================================================
// 5. Routed MoE POP25 k=1 Expert Kernels (128-row tiles, in-TG H128 * D_L!)
//    Grid: (N/128, max_slots, 1), TG: (128, 1, 1) — 4 simdgroups x 32 rows
//    Pairs with rotated act_i8/act_sc from k3_v098_act_quant_fwht128_i8_blk128.
// ============================================================================

inline void k3_v098_tg_inv_fwht128_row(
    threadgroup float* row128,
    uint tid,
    ulong rot_seed_l,
    uint tile_n0) {
  // Exact 7-stage h=1,2,4,8,16,32,64 butterfly over 128 floats using 128 threads
  for (uint h = 1u; h < 128u; h <<= 1u) {
    const uint step = h << 1u;
    const uint grp = tid / step;
    const uint off = tid % step;
    if (off < h) {
      const uint i0 = grp * step + off;
      const uint i1 = i0 + h;
      const float u = row128[i0];
      const float v = row128[i1];
      row128[i0] = u + v;
      row128[i1] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint n = tile_n0 + tid;
  const ulong sbits = k3_v098_sign_bits64(rot_seed_l, n >> 6u);
  row128[tid] = row128[tid] * K3_V098_INV_SQRT128 * k3_v098_sign_val(sbits, n & 63u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

[[kernel]] void k3_v098_pop25_k1_xp_up(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_sc     [[buffer(1)]],
    const device K3V098ExpertSlot* table    [[buffer(2)]],
    const device uint*           slots      [[buffer(3)]],
    const device uint*           nslots     [[buffer(4)]],
    const device uint*           pairs      [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant K3V098XpArgs&       a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  tid                               [[thread_index_in_threadgroup]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  if (tgid.y >= nslots[0]) return;
  const uint e = slots[tgid.y * 3u + 0u];
  const uint start = slots[tgid.y * 3u + 1u];
  const uint count = slots[tgid.y * 3u + 2u];
  const K3V098ExpertSlot w = table[e];
  const device uint4* w1p = (const device uint4*)w.w1p;
  const device uint8_t* w1s = (const device uint8_t*)w.w1s;
  const device uint4* w3p = (const device uint4*)w.w3p;
  const device uint8_t* w3s = (const device uint8_t*)w.w3s;

  const uint tile_n0 = tgid.x * 128u;
  const uint n = tile_n0 + tid;
  const uint nb = a.K >> 7u;
  const uint sg_row = n >> 5u;
  const uint r_lane = n & 31u;
  const device uint4* sg1 = w1p + size_t(sg_row) * nb * 32u + r_lane;
  const device uint4* sg3 = w3p + size_t(sg_row) * nb * 32u + r_lane;
  (void)sg; (void)lane;

  threadgroup float tg_g[128];
  threadgroup float tg_u[128];

  for (uint pi = 0u; pi < count; ++pi) {
    const uint pair_id = pairs[start + pi];
    const uint row = pair_id / a.topk;
    const device int8_t* ar = act_i8 + size_t(row) * a.K;
    const device float*  as = act_sc + size_t(row) * nb;

    float ag = 0.0f;
    float au = 0.0f;
    for (uint kb = 0u; kb < nb; ++kb) {
      const uint4 wd1 = sg1[size_t(kb) * 32u];
      const uint4 wd3 = sg3[size_t(kb) * 32u];
      int32_t dg = 0;
      int32_t du = 0;
      const device int8_t* ab = ar + size_t(kb) * 128u;
      for (uint g = 0u; g < 16u; ++g) {
        char4 g0, g1, u0, u1;
        k3_v098_pop25_k1_unpack8_c4(wd1, g, g0, g1);
        k3_v098_pop25_k1_unpack8_c4(wd3, g, u0, u1);
        const uint o = g * 8u;
        const int4 a0 = int4(ab[o + 0u], ab[o + 1u], ab[o + 2u], ab[o + 3u]);
        const int4 a1 = int4(ab[o + 4u], ab[o + 5u], ab[o + 6u], ab[o + 7u]);
        dg += a0.x * int(g0.x) + a0.y * int(g0.y) + a0.z * int(g0.z) + a0.w * int(g0.w) +
              a1.x * int(g1.x) + a1.y * int(g1.y) + a1.z * int(g1.z) + a1.w * int(g1.w);
        du += a0.x * int(u0.x) + a0.y * int(u0.y) + a0.z * int(u0.z) + a0.w * int(u0.w) +
              a1.x * int(u1.x) + a1.y * int(u1.y) + a1.z * int(u1.z) + a1.w * int(u1.w);
      }
      const float asc = as[kb];
      const float ws1 = k3_v098_trellis_scale_n(w1s, a.N, n, kb, nb, a.scale_mode);
      const float ws3 = k3_v098_trellis_scale_n(w3s, a.N, n, kb, nb, a.scale_mode);
      ag += (float(dg) * asc) * ws1;
      au += (float(du) * asc) * ws3;
    }
    tg_g[tid] = ag;
    tg_u[tid] = au;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.use_rot != 0u) {
      k3_v098_tg_inv_fwht128_row(tg_g, tid, a.rot_seed_l, tile_n0);
      k3_v098_tg_inv_fwht128_row(tg_u, tid, a.rot_seed_l, tile_n0);
    }
    const float gv = float(bfloat(tg_g[tid]));
    const float uv = float(bfloat(tg_u[tid]));
    out_act[size_t(pair_id) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel]] void k3_v098_pop25_k1_xp_down(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_sc     [[buffer(1)]],
    const device K3V098ExpertSlot* table    [[buffer(2)]],
    const device uint*           slots      [[buffer(3)]],
    const device uint*           nslots     [[buffer(4)]],
    const device uint*           pairs      [[buffer(5)]],
    device bfloat*               out_x      [[buffer(6)]],
    constant K3V098XpArgs&       a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  tid                               [[thread_index_in_threadgroup]]) {
  if (tgid.y >= nslots[0]) return;
  const uint e = slots[tgid.y * 3u + 0u];
  const uint start = slots[tgid.y * 3u + 1u];
  const uint count = slots[tgid.y * 3u + 2u];
  const K3V098ExpertSlot w = table[e];
  const device uint4* w2p = (const device uint4*)w.w2p;
  const device uint8_t* w2s = (const device uint8_t*)w.w2s;

  const uint tile_n0 = tgid.x * 128u;
  const uint n = tile_n0 + tid;
  const uint nb = a.K >> 7u;
  const uint sg_row = n >> 5u;
  const uint r_lane = n & 31u;
  const device uint4* sg2 = w2p + size_t(sg_row) * nb * 32u + r_lane;

  threadgroup float tg_y[128];

  for (uint pi = 0u; pi < count; ++pi) {
    const uint pair_id = pairs[start + pi];
    const device int8_t* ar = act_i8 + size_t(pair_id) * a.K;
    const device float*  as = act_sc + size_t(pair_id) * nb;

    float ay = 0.0f;
    for (uint kb = 0u; kb < nb; ++kb) {
      const uint4 wd2 = sg2[size_t(kb) * 32u];
      int32_t dy = 0;
      const device int8_t* ab = ar + size_t(kb) * 128u;
      for (uint g = 0u; g < 16u; ++g) {
        char4 w0, w1;
        k3_v098_pop25_k1_unpack8_c4(wd2, g, w0, w1);
        const uint o = g * 8u;
        dy += int(ab[o + 0u]) * int(w0.x) + int(ab[o + 1u]) * int(w0.y) +
              int(ab[o + 2u]) * int(w0.z) + int(ab[o + 3u]) * int(w0.w) +
              int(ab[o + 4u]) * int(w1.x) + int(ab[o + 5u]) * int(w1.y) +
              int(ab[o + 6u]) * int(w1.z) + int(ab[o + 7u]) * int(w1.w);
      }
      const float ws = k3_v098_trellis_scale_n(w2s, a.N, n, kb, nb, a.scale_mode);
      ay += (float(dy) * as[kb]) * ws;
    }
    tg_y[tid] = ay;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.use_rot != 0u) {
      k3_v098_tg_inv_fwht128_row(tg_y, tid, a.rot_seed_l, tile_n0);
    }
    out_x[size_t(pair_id) * a.N + n] = bfloat(tg_y[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 6. HI6 (scale_mode=12) & HI6_LUT64 (scale_mode=22) Decode & NAX Prefill
//    Mirrors sioq/metal/sioq_hi_kernels.metal d987ec2 exact FP32 dot -> 0-ULP!
// ============================================================================

inline void k3_v098_hi6_unpack_f4(
    const device int8_t* lut,
    bool is_lut64,
    uint32_t l32,
    uint32_t h16,
    thread float4& w0,
    thread float4& w1) {
  const uint i0 = ((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u);
  const uint i1 = ((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u);
  const uint i2 = ((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u);
  const uint i3 = ((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u);
  const uint i4 = ((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u);
  const uint i5 = ((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u);
  const uint i6 = ((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u);
  const uint i7 = ((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u);
  if (is_lut64) {
    w0 = float4(float(lut[i0]), float(lut[i1]), float(lut[i2]), float(lut[i3]));
    w1 = float4(float(lut[i4]), float(lut[i5]), float(lut[i6]), float(lut[i7]));
  } else {
    w0 = float4(float(int8_t(i0 << 2u) >> 2), float(int8_t(i1 << 2u) >> 2),
                float(int8_t(i2 << 2u) >> 2), float(int8_t(i3 << 2u) >> 2));
    w1 = float4(float(int8_t(i4 << 2u) >> 2), float(int8_t(i5 << 2u) >> 2),
                float(int8_t(i6 << 2u) >> 2), float(int8_t(i7 << 2u) >> 2));
  }
}

template <uint TM, bool UNROLL2>
inline void k3_v098_hi6_decode_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales_b,
    const device uint32_t* lo4_32,
    const device uint16_t* hi2_16,
    const device half*     s_row,
    const device int8_t*   lut,
    bool is_lut64,
    device void*           out_C,
    constant K3V098GemmArgs& a,
    uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float facc[TM];
  #pragma unroll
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
      k3_v098_hi6_unpack_f4(lut, is_lut64, l0, h0, w00, w01);
      k3_v098_hi6_unpack_f4(lut, is_lut64, l1, h1, w10, w11);
      const float ws0 = valid_n ? float(s_row[kb]) : 0.0f;
      const float ws1 = valid_n ? float(s_row[kb + 1u]) : 0.0f;

      float d0[TM], d1[TM];
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au0 = *(const device uint2*)(act_i8 + size_t(m) * K + ko0);
        d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
                metal::dot(float4(as_type<char4>(au0.y)), w01);
      }
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au1 = *(const device uint2*)(act_i8 + size_t(m) * K + ko1);
        d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
                metal::dot(float4(as_type<char4>(au1.y)), w11);
      }

      uint mi = 0u;
      #pragma unroll
      for (; mi + 4u <= TM; mi += 4u) {
        const float4 s0 = k3_v098_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
        const float4 s1 = k3_v098_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
      }
      #pragma unroll
      for (; mi + 2u <= TM; mi += 2u) {
        const float2 s0 = k3_v098_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
        const float2 s1 = k3_v098_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
      }
      if (mi < TM) {
        d0[mi] = k3_v098_half_simd_sum_f(d0[mi]);
        d1[mi] = k3_v098_half_simd_sum_f(d1[mi]);
      }

      #pragma unroll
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
    k3_v098_hi6_unpack_f4(lut, is_lut64, l32, h16, w0, w1);
    const float ws = valid_n ? float(s_row[kb]) : 0.0f;

    float ds[TM];
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const uint2 au = *(const device uint2*)(act_i8 + size_t(m) * K + ko);
      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
              metal::dot(float4(as_type<char4>(au.y)), w1);
    }

    uint mi = 0u;
    #pragma unroll
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 s4 = k3_v098_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    }
    #pragma unroll
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 s2 = k3_v098_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    }
    if (mi < TM) {
      ds[mi] = k3_v098_half_simd_sum_f(ds[mi]);
    }

    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    }
  }

  if (valid_n && l16 == 0u) {
    const uint y_stride = (a.y_stride != 0u) ? a.y_stride : N;
    if (a.out_bf16 != 0u) {
      device bfloat* out_b = (device bfloat*)out_C;
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) out_b[size_t(m) * y_stride + n] = bfloat(facc[m]);
    } else {
      device float* out_f = (device float*)out_C;
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) out_f[size_t(m) * y_stride + n] = facc[m];
    }
  }
}

[[kernel]] void k3_v098_hi6_decode(
    const device int8_t*   act_i8        [[buffer(0)]],
    const device float*    act_scales_b  [[buffer(1)]],
    const device uint8_t*  codes         [[buffer(2)]],
    const device uint8_t*  scales_packed [[buffer(3)]],
    device void*           out_C         [[buffer(4)]],
    constant K3V098GemmArgs& a           [[buffer(5)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
  const bool is_lut64 = (a.scale_mode == K3_V098_SCALE_HI6_LUT64_G128);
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
  const device half* s_base = (const device half*)(is_lut64 ? (scales_packed + 64u) : scales_packed);
  const device half* s_row  = s_base + size_t(n_safe) * nb;

  switch (a.M) {
    case 1u: k3_v098_hi6_decode_impl<1u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, is_lut64, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 2u: k3_v098_hi6_decode_impl<2u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, is_lut64, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 3u: k3_v098_hi6_decode_impl<3u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, is_lut64, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 4u: k3_v098_hi6_decode_impl<4u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, is_lut64, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 5u: k3_v098_hi6_decode_impl<5u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, is_lut64, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 6u: k3_v098_hi6_decode_impl<6u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, is_lut64, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    case 7u: k3_v098_hi6_decode_impl<7u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, is_lut64, out_C, a, a.N, K, nb, n, valid_n, l16); break;
    default: k3_v098_hi6_decode_impl<8u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, is_lut64, out_C, a, a.N, K, nb, n, valid_n, l16); break;
  }
}

[[kernel]] void k3_v098_hi6_prefill(
    const device int8_t*   act_i8        [[buffer(0)]],
    const device float*    act_scales_b  [[buffer(1)]],
    const device uint8_t*  codes         [[buffer(2)]],
    const device uint8_t*  scales_packed [[buffer(3)]],
    device void*           out_C         [[buffer(4)]],
    constant K3V098GemmArgs& a           [[buffer(5)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint nb = a.K >> 7u;
  const uint y_stride = (a.y_stride != 0u) ? a.y_stride : a.N;
  const bool is_lut64 = (a.scale_mode == K3_V098_SCALE_HI6_LUT64_G128);
  const device int8_t* lut_dev = (const device int8_t*)scales_packed;
  const device half* scales_f16 = (const device half*)(is_lut64 ? (scales_packed + 64u) : scales_packed);
  const uint lo_bytes = a.K >> 1u;
  const uint row_bytes = lo_bytes + (a.K >> 2u);

#if defined(K3_V098_HAS_NAX)
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];

  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));

  auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint r_src_a = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src  = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* lo4_row = codes + size_t(wr_src) * row_bytes;
  const device uint8_t* hi2_row = lo4_row + lo_bytes;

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
    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
      const uint4 lq = lo4_v[b];
      const uint2 hq = hi2_v[b];
      const uint32_t lv[4] = { lq.x, lq.y, lq.z, lq.w };
      const uint32_t hv[4] = { hq.x & 0xFFFFu, hq.x >> 16u, hq.y & 0xFFFFu, hq.y >> 16u };
      #pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint32_t l32 = lv[j];
        const uint32_t h16 = hv[j];
        const uint base = (b * 4u + j) * 2u;
        const uint i0 = ((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u);
        const uint i1 = ((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u);
        const uint i2 = ((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u);
        const uint i3 = ((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u);
        const uint i4 = ((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u);
        const uint i5 = ((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u);
        const uint i6 = ((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u);
        const uint i7 = ((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u);
        if (is_lut64) {
          dst4[base + 0u] = char4(lut_dev[i0], lut_dev[i1], lut_dev[i2], lut_dev[i3]);
          dst4[base + 1u] = char4(lut_dev[i4], lut_dev[i5], lut_dev[i6], lut_dev[i7]);
        } else {
          dst4[base + 0u] = char4(int8_t(i0 << 2u) >> 2, int8_t(i1 << 2u) >> 2,
                                  int8_t(i2 << 2u) >> 2, int8_t(i3 << 2u) >> 2);
          dst4[base + 1u] = char4(int8_t(i4 << 2u) >> 2, int8_t(i5 << 2u) >> 2,
                                  int8_t(i6 << 2u) >> 2, int8_t(i7 << 2u) >> 2);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_mul.run(a_sl, b_sl, blk_acc);

    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc[e] += (float(blk_acc[e]) * tg_as[tm + uint(idx[1])]) * tg_ws[tn + uint(idx[0])];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      if (a.out_bf16 != 0u) {
        ((device bfloat*)out_C)[size_t(row0 + rr) * y_stride + (col0 + cc)] = bfloat(f_acc[e]);
      } else {
        ((device float*)out_C)[size_t(row0 + rr) * y_stride + (col0 + cc)] = f_acc[e];
      }
    }
  }
#else
  const uint t = sg * 32u + lane;
  for (uint cc = t; cc < live_cols; cc += 128u) {
    const uint n = col0 + cc;
    const device uint32_t* lo4_32 = (const device uint32_t*)(codes + size_t(n) * row_bytes);
    const device uint16_t* hi2_16 = (const device uint16_t*)(codes + size_t(n) * row_bytes + lo_bytes);
    for (uint rr = 0u; rr < live_rows; ++rr) {
      const uint m = row0 + rr;
      float acc = 0.0f;
      for (uint kb = 0u; kb < nb; ++kb) {
        int32_t dot_b = 0;
        const device int8_t* ab = act_i8 + size_t(m) * a.K + size_t(kb) * 128u;
        for (uint g = 0u; g < 16u; ++g) {
          float4 w0, w1;
          k3_v098_hi6_unpack_f4(lut_dev, is_lut64, lo4_32[kb * 16u + g], uint(hi2_16[kb * 16u + g]), w0, w1);
          const uint o = g * 8u;
          dot_b += int(ab[o + 0u]) * int(w0.x) + int(ab[o + 1u]) * int(w0.y) +
                   int(ab[o + 2u]) * int(w0.z) + int(ab[o + 3u]) * int(w0.w) +
                   int(ab[o + 4u]) * int(w1.x) + int(ab[o + 5u]) * int(w1.y) +
                   int(ab[o + 6u]) * int(w1.z) + int(ab[o + 7u]) * int(w1.w);
        }
        acc += (float(dot_b) * act_scales_b[size_t(m) * nb + kb]) * float(scales_f16[size_t(n) * nb + kb]);
      }
      if (a.out_bf16 != 0u) {
        ((device bfloat*)out_C)[size_t(m) * y_stride + n] = bfloat(acc);
      } else {
        ((device float*)out_C)[size_t(m) * y_stride + n] = acc;
      }
    }
  }
#endif
}
