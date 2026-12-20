// Muse Glimmer 1.5 SiOQ v0.9.8 Metal Kernels:
//   - Reuses zig/kernels/metal/core/sioq_hi6_lut64.metal directly for HI6_LUT64 decode/prefill
//     and fused RMSNorm+FWHT-128+INT8.
//   - Adds HSQ4_GAUSS_G16 (tier=18, scale_mode=8) decode (M=1..8) and Metal 4.1 NAX prefill
//     supporting both I8_ROT (per-row scale) and I8_BLK128 (per-128 block scale) with 0-ULP exactness.
//   - Adds BF16 activation FWHT-128 + INT8 quantization and FP32 -> BF16 row-strided store.
#include "sioq_hi6_lut64.metal"
#include <metal_simdgroup_matrix>

struct MgSioqQuantArgs {
  uint M;
  uint K;
  uint x_stride;
  uint flags; // bit 0: use_rot (signs + FWHT-128), bit 1: blk128 (1=I8_BLK128, 0=I8_ROT)
};

struct MgSioqCastArgs {
  uint M;
  uint N;
  uint y_stride;
  uint pad;
};

struct MgSioqHsq4Args {
  uint M;
  uint N;
  uint K;
  uint blk128; // 0 = I8_ROT (per-row scale), 1 = I8_BLK128 (per-128 block scale)
};

struct MgSioqDequantArgs {
  uint row0;
  uint want_rows;
  uint total_N;
  uint K;
  uint use_rot; // 0 = ROT_NONE, 1 = inverse FWHT-128 + rot_signs
};

// Exact 16x16 = 256-byte lookup table for HSQ4_GAUSS_G16 matching sioq_hsq4_gauss_g16_to_i8 bit-for-bit:
// MG_SIOQ_HSQ4_G16_TAB[(mg4 << 4) | q4] where mg4 in 0..15 corresponds to multiplier mg = mg4 + 1.
constant int8_t MG_SIOQ_HSQ4_G16_TAB[256] = {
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

// BF16 activation optional SplitMix64 sign + orthonormal FWHT-128 + symmetric INT8 quantization.
// Grid: (M, 1, 1), TG: (128, 1, 1).
// flags bit 0: apply rot_signs + FWHT-128; bit 1: 1=I8_BLK128 (per-128 scale), 0=I8_ROT (per-row scale).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_bf16_fwht_quant_i8(
    const device bfloat*      x_bf16    [[buffer(0)]],
    const device float*       rot_signs [[buffer(1)]],
    device int8_t*            act_i8    [[buffer(2)]],
    device float*             act_scale [[buffer(3)]],
    constant MgSioqQuantArgs& a         [[buffer(4)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  if (row >= a.M || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const bool use_rot = (a.flags & 1u) != 0u;
  const bool blk128  = (a.flags & 2u) != 0u;

  const device bfloat* x_row = x_bf16 + size_t(row) * a.x_stride;
  device int8_t*       q_row = act_i8 + size_t(row) * K;

  if (blk128) {
    device float* s_row = act_scale + size_t(row) * nb;
    for (uint kb = sg; kb < nb; kb += 4u) {
      const uint off = (kb << 7u) + (lane << 2u);
      const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
      float4 v = float4(
          float(as_type<bfloat>(raw.x)),
          float(as_type<bfloat>(raw.y)),
          float(as_type<bfloat>(raw.z)),
          float(as_type<bfloat>(raw.w)));
      if (use_rot) {
        v *= *reinterpret_cast<const device float4*>(rot_signs + off);
        sioq_fwht128_exact_simd4(v, lane);
      }
      float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                              metal::max(metal::abs(v.z), metal::abs(v.w)));
      amax = simd_max(amax);
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      const float inv_sc = 1.0f / sc;
      if (lane == 0u) s_row[kb] = sc;
      *reinterpret_cast<device char4*>(q_row + off) = char4(
          int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    }
    return;
  }

  // I8_ROT: per-row symmetric absmax reduction across all K, then exact second-pass quantize.
  float row_amax = 0.0f;
  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
    float4 v = float4(
        float(as_type<bfloat>(raw.x)),
        float(as_type<bfloat>(raw.y)),
        float(as_type<bfloat>(raw.z)),
        float(as_type<bfloat>(raw.w)));
    if (use_rot) {
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
      sioq_fwht128_exact_simd4(v, lane);
    }
    const float bmax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                                  metal::max(metal::abs(v.z), metal::abs(v.w)));
    row_amax = metal::max(row_amax, bmax);
  }
  row_amax = simd_max(row_amax);
  threadgroup float tg_amax[4];
  if (lane == 0u) tg_amax[sg] = row_amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float amax = metal::max(metal::max(tg_amax[0], tg_amax[1]),
                                metal::max(tg_amax[2], tg_amax[3]));
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
  const float inv_sc = 1.0f / sc;
  if (sg == 0u && lane == 0u) act_scale[row] = sc;

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const packed_ushort4 raw = *reinterpret_cast<const device packed_ushort4*>(x_row + off);
    float4 v = float4(
        float(as_type<bfloat>(raw.x)),
        float(as_type<bfloat>(raw.y)),
        float(as_type<bfloat>(raw.z)),
        float(as_type<bfloat>(raw.w)));
    if (use_rot) {
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
      sioq_fwht128_exact_simd4(v, lane);
    }
    *reinterpret_cast<device char4*>(q_row + off) = char4(
        int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
        int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
  }
}

// Convert FP32 GEMM output [M, N] -> BF16 [M, y_stride].
// Grid: (ceil(N/256), M, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_sioq_f32_to_bf16(
    const device float*     src [[buffer(0)]],
    device bfloat*          dst [[buffer(1)]],
    constant MgSioqCastArgs& a  [[buffer(2)]],
    uint3 gid                   [[thread_position_in_grid]]) {
  if (gid.x >= a.N || gid.y >= a.M) return;
  dst[size_t(gid.y) * a.y_stride + gid.x] = bfloat(src[size_t(gid.y) * a.N + gid.x]);
}

inline void mg_sioq_hsq4_g16_unpack8_f4(
    uint32_t w32,
    const constant int8_t* rl,
    thread float4& w0,
    thread float4& w1) {
  w0 = float4(
      float(rl[(w32 >>  0u) & 0x0Fu]),
      float(rl[(w32 >>  4u) & 0x0Fu]),
      float(rl[(w32 >>  8u) & 0x0Fu]),
      float(rl[(w32 >> 12u) & 0x0Fu]));
  w1 = float4(
      float(rl[(w32 >> 16u) & 0x0Fu]),
      float(rl[(w32 >> 20u) & 0x0Fu]),
      float(rl[(w32 >> 24u) & 0x0Fu]),
      float(rl[(w32 >> 28u) & 0x0Fu]));
}

// Exact HSQ4_GAUSS_G16 Decode (M=1..8, 8 rows/TG, 2 rows/SG, odd-N active-lane safe).
// Supports I8_BLK128 (exact FP32 per-kb sum <= 2^21 << 2^24) and I8_ROT (exact int32_t sum across all K <= INT8_K_MAX).
template <uint TM, bool BLK128>
inline void mg_sioq_hsq4_g16_decode_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales,
    const device uint32_t* codes32_row,
    const device uint8_t*  sub_u4_row,
    float                  super_w,
    device float*          out_C,
    uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float   facc[TM];
  int32_t iacc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) {
    facc[m] = 0.0f;
    iacc[m] = 0;
  }

  for (uint kb = 0u; kb < nb; ++kb) {
    // Lane l16 handles 8 consecutive weights inside the 128-element block: offset = l16 * 8.
    // Sub-scale group of 16 weights = l16 >> 1 (8 groups per 128 elements, 4 bytes in sub_u4).
    const uint g16 = l16 >> 1u;
    const uint sub_byte = valid_n ? uint(sub_u4_row[kb * 4u + (g16 >> 1u)]) : 0u;
    const uint mg4 = (g16 & 1u) ? (sub_byte >> 4u) : (sub_byte & 0x0Fu);
    const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + (mg4 << 4u);
    const uint32_t w32 = valid_n ? codes32_row[kb * 16u + l16] : 0u;
    float4 w0, w1;
    mg_sioq_hsq4_g16_unpack8_f4(w32, rl, w0, w1);

    const uint ko = kb * 128u + l16 * 8u;
    float ds[TM];
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const uint2 au = *reinterpret_cast<const device uint2*>(act_i8 + size_t(m) * K + ko);
      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
              metal::dot(float4(as_type<char4>(au.y)), w1);
    }

    uint mi = 0u;
    #pragma unroll
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 s4 = sioq_hi6_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    }
    #pragma unroll
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 s2 = sioq_hi6_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    }
    if (mi < TM) ds[mi] = sioq_hi6_half_simd_sum_f(ds[mi]);

    if constexpr (BLK128) {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) facc[m] += ds[m] * act_scales[size_t(m) * nb + kb];
    } else {
      // Exact integer since |ds[m]| <= 2^21 << 2^24; avoids FP32 rounding over large K.
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) iacc[m] += int32_t(ds[m]);
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      if constexpr (BLK128) {
        out_C[size_t(m) * N + n] = facc[m] * super_w;
      } else {
        out_C[size_t(m) * N + n] = (float(iacc[m]) * act_scales[m]) * super_w;
      }
    }
  }
}

// Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_decode(
    const device int8_t*    act_i8     [[buffer(0)]],
    const device float*     act_scales [[buffer(1)]],
    const device uint8_t*   codes      [[buffer(2)]],
    const device uint8_t*   scales     [[buffer(3)]],
    device float*           out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a         [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
  const uint half_sg = lane >> 4u;
  const uint l16 = lane & 15u;
  const uint n_sg_base = tgid.x * 8u + sg * 2u;
  if (n_sg_base >= a.N) return;
  const uint n = n_sg_base + half_sg;
  const bool valid_n = (n < a.N);
  const uint n_safe = valid_n ? n : 0u;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const device half*     super_f16 = reinterpret_cast<const device half*>(scales);
  const device uint8_t*  sub_u4    = scales + size_t(a.N) * 2u;
  const device uint32_t* codes32   = reinterpret_cast<const device uint32_t*>(codes + size_t(n_safe) * (K >> 1u));
  const device uint8_t*  sub_row   = sub_u4 + size_t(n_safe) * (K >> 5u);
  const float super_w = valid_n ? float(super_f16[n_safe]) : 0.0f;

  if (a.blk128 != 0u) {
    switch (a.M) {
      case 1u: mg_sioq_hsq4_g16_decode_impl<1u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hsq4_g16_decode_impl<2u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hsq4_g16_decode_impl<3u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hsq4_g16_decode_impl<4u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hsq4_g16_decode_impl<5u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hsq4_g16_decode_impl<6u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hsq4_g16_decode_impl<7u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hsq4_g16_decode_impl<8u, true>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
    }
  } else {
    switch (a.M) {
      case 1u: mg_sioq_hsq4_g16_decode_impl<1u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hsq4_g16_decode_impl<2u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hsq4_g16_decode_impl<3u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hsq4_g16_decode_impl<4u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hsq4_g16_decode_impl<5u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hsq4_g16_decode_impl<6u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hsq4_g16_decode_impl<7u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hsq4_g16_decode_impl<8u, false>(act_i8, act_scales, codes32, sub_row, super_w, out_C, a.N, K, nb, n, valid_n, l16); break;
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Direct-NAX HSQ4_GAUSS_G16 64x64 Prefill (4 SGs = 128 threads, 0-ULP exact).
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1).
template <bool BLK128>
inline void mg_sioq_hsq4_g16_prefill_impl(
    const device int8_t*    act_i8,
    const device float*     act_scales,
    const device uint8_t*   hsq_codes,
    const device uint8_t*   hsq_scales,
    device float*           out_C,
    constant MgSioqHsq4Args& a,
    threadgroup int8_t*     tg_a,
    threadgroup int8_t*     tg_w,
    threadgroup float*      tg_as,
    uint3 tgid,
    uint  sg,
    uint  lane) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);

  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.K >> 7u;

  constexpr auto mode = BLK128 ? matmul2d_descriptor::mode::multiply
                               : matmul2d_descriptor::mode::multiply_accumulate;
  constexpr auto shape = matmul2d_descriptor(32, 32, 128, false, true, false, mode);
  matmul2d<shape, execution_simdgroup> op;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = acc.get_capacity();

  float f_acc[32];
  HINT_UNROLL for (uint e = 0u; e < cap; ++e) {
    acc[e] = 0;
    f_acc[e] = 0.0f;
  }

  const device half*    super_f16 = reinterpret_cast<const device half*>(hsq_scales);
  const device uint8_t* sub_u4    = hsq_scales + size_t(a.N) * 2u;
  const uint ar_src = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* wc_base = hsq_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
  const device uint8_t* ws_base = sub_u4    + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8 + size_t(ar_src) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if constexpr (BLK128) {
      if (t < 64u) tg_as[t] = (t < live_rows) ? act_scales[size_t(row0 + t) * nb + kb] : 0.0f;
    }

    threadgroup char4* tgw4 = reinterpret_cast<threadgroup char4*>(tg_w + r_loc * 128u + half_k * 64u);
    const device uint32_t* cp32 = reinterpret_cast<const device uint32_t*>(wc_base + size_t(kb) * 64u);
    const device uint8_t*  sp   = ws_base + size_t(kb) * 4u;
    const uint8_t sp0 = sp[0];
    const uint8_t sp1 = sp[1];
    const uint32_t m_off[4] = {
      uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
      uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
    };
    HINT_UNROLL
    for (int g = 0; g < 4; ++g) {
      const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + m_off[g];
      const uint32_t w0 = cp32[g * 2 + 0];
      const uint32_t w1 = cp32[g * 2 + 1];
      tgw4[g * 4 + 0] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
      tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
      tgw4[g * 4 + 2] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
      tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(a_sl, b_sl, acc);

    if constexpr (BLK128) {
      HINT_UNROLL
      for (uint e = 0u; e < cap; ++e) {
        const auto idx = acc.get_multidimensional_index(e);
        f_acc[e] += float(acc[e]) * tg_as[tm + uint(idx[1])];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      const float ws = float(super_f16[col0 + cc]);
      if constexpr (BLK128) {
        out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = f_acc[e] * ws;
      } else {
        out_C[size_t(row0 + rr) * a.N + (col0 + cc)] = (float(acc[e]) * act_scales[row0 + rr]) * ws;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_prefill_rot(
    const device int8_t*    act_i8     [[buffer(0)]],
    const device float*     act_scales [[buffer(1)]],
    const device uint8_t*   hsq_codes  [[buffer(2)]],
    const device uint8_t*   hsq_scales [[buffer(3)]],
    device float*           out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a         [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[1];
  mg_sioq_hsq4_g16_prefill_impl<false>(act_i8, act_scales, hsq_codes, hsq_scales, out_C, a, tg_a, tg_w, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_prefill_blk128(
    const device int8_t*    act_i8     [[buffer(0)]],
    const device float*     act_scales [[buffer(1)]],
    const device uint8_t*   hsq_codes  [[buffer(2)]],
    const device uint8_t*   hsq_scales [[buffer(3)]],
    device float*           out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a         [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  mg_sioq_hsq4_g16_prefill_impl<true>(act_i8, act_scales, hsq_codes, hsq_scales, out_C, a, tg_a, tg_w, tg_as, tgid, sg, lane);
}
#endif // __METAL_VERSION__ >= 400

// Chunk-dequantize rows [row0 .. row0 + want_rows, K] of HI6_LUT64 into BF16 [want_rows, K].
// Grid: (want_rows, 1, 1), TG: (128, 1, 1).
// Supports use_rot == 0 (ROT_NONE) and use_rot != 0 (inverse orthonormal FWHT-128 + rot_signs).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hi6_lut64_dequant_bf16(
    const device uint8_t*      codes         [[buffer(0)]],
    const device uint8_t*      scales_packed [[buffer(1)]],
    const device float*        rot_signs     [[buffer(2)]],
    device bfloat*             dst_bf16      [[buffer(3)]],
    constant MgSioqDequantArgs& a            [[buffer(4)]],
    uint3 tgid                               [[threadgroup_position_in_grid]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]]) {
  const uint local_r = tgid.x;
  if (local_r >= a.want_rows || a.K == 0u || (a.K & 127u) != 0u) return;
  const uint r = a.row0 + local_r;
  if (r >= a.total_N) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint lo_bytes = K >> 1u;
  const uint row_bytes = lo_bytes + (K >> 2u);
  const device int8_t*  lut        = reinterpret_cast<const device int8_t*>(scales_packed);
  const device half*    scales_f16 = reinterpret_cast<const device half*>(scales_packed + 64u) + size_t(r) * nb;
  const device uint8_t* lo4_row    = codes + size_t(r) * row_bytes;
  const device uint8_t* hi2_row    = lo4_row + lo_bytes;
  device bfloat*        dst_row    = dst_bf16 + size_t(local_r) * K;
  const bool use_rot = (a.use_rot != 0u);

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const uint16_t lo16 = *reinterpret_cast<const device uint16_t*>(lo4_row + size_t(kb) * 64u + (lane << 1u));
    const uint8_t  hi8  = hi2_row[size_t(kb) * 32u + lane];
    const float ws = float(scales_f16[kb]);
    float4 v = float4(
        float(lut[((lo16 >>  0u) & 15u) | (((uint(hi8) >> 0u) & 3u) << 4u)]),
        float(lut[((lo16 >>  4u) & 15u) | (((uint(hi8) >> 2u) & 3u) << 4u)]),
        float(lut[((lo16 >>  8u) & 15u) | (((uint(hi8) >> 4u) & 3u) << 4u)]),
        float(lut[((lo16 >> 12u) & 15u) | (((uint(hi8) >> 6u) & 3u) << 4u)])) * ws;
    if (use_rot) {
      sioq_fwht128_exact_simd4(v, lane);
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
    }
    dst_row[off + 0u] = bfloat(v.x);
    dst_row[off + 1u] = bfloat(v.y);
    dst_row[off + 2u] = bfloat(v.z);
    dst_row[off + 3u] = bfloat(v.w);
  }
}

// Chunk-dequantize rows [row0 .. row0 + want_rows, K] of HSQ4_GAUSS_G16 into BF16 [want_rows, K].
// Grid: (want_rows, 1, 1), TG: (128, 1, 1).
// Supports use_rot == 0 (ROT_NONE) and use_rot != 0 (inverse orthonormal FWHT-128 + rot_signs).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_dequant_bf16(
    const device uint8_t*      codes     [[buffer(0)]],
    const device uint8_t*      scales    [[buffer(1)]],
    const device float*        rot_signs [[buffer(2)]],
    device bfloat*             dst_bf16  [[buffer(3)]],
    constant MgSioqDequantArgs& a        [[buffer(4)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]) {
  const uint local_r = tgid.x;
  if (local_r >= a.want_rows || a.K == 0u || (a.K & 127u) != 0u) return;
  const uint r = a.row0 + local_r;
  if (r >= a.total_N) return;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const device half*    super_f16 = reinterpret_cast<const device half*>(scales);
  const device uint8_t* sub_u4    = scales + size_t(a.total_N) * 2u;
  const float           super_w   = float(super_f16[r]);
  const device uint8_t* crow      = codes + size_t(r) * (K >> 1u);
  const device uint8_t* srow      = sub_u4 + size_t(r) * (K >> 5u);
  device bfloat*        dst_row   = dst_bf16 + size_t(local_r) * K;
  const bool use_rot = (a.use_rot != 0u);
  const uint g16 = lane >> 2u; // 0..7 group of 16 elements inside 128-element block

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint off = (kb << 7u) + (lane << 2u);
    const uint sub_byte = uint(srow[kb * 4u + (g16 >> 1u)]);
    const uint mg4 = (g16 & 1u) ? (sub_byte >> 4u) : (sub_byte & 0x0Fu);
    const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + (mg4 << 4u);
    const uint16_t pk16 = *reinterpret_cast<const device uint16_t*>(crow + size_t(kb) * 64u + (lane << 1u));
    float4 v = float4(
        float(rl[(pk16 >>  0u) & 0x0Fu]),
        float(rl[(pk16 >>  4u) & 0x0Fu]),
        float(rl[(pk16 >>  8u) & 0x0Fu]),
        float(rl[(pk16 >> 12u) & 0x0Fu])) * super_w;
    if (use_rot) {
      sioq_fwht128_exact_simd4(v, lane);
      v *= *reinterpret_cast<const device float4*>(rot_signs + off);
    }
    dst_row[off + 0u] = bfloat(v.x);
    dst_row[off + 1u] = bfloat(v.y);
    dst_row[off + 2u] = bfloat(v.z);
    dst_row[off + 3u] = bfloat(v.w);
  }
}
// -----------------------------------------------------------------------------
// Metal 3.2 simdgroup_matrix Tiled Prefill Kernels (BM=32, BN=64, BK=32, 4 SGs)
// Compiles cleanly under both -std=metal3.2 and -std=metal4.0 with 0 warnings.
// Exactness: int8 values in [-127, 127] convert losslessly to IEEE FP16 (exact
// integers up to +-2048). Each kb=128 block dot product is bounded by
// 128*127*127 = 2,064,512 < 2^21 << 2^24, so FP32 accumulation is bit-exact.
// -----------------------------------------------------------------------------

inline void mg_sioq_load_a_tile32x32(
    const device int8_t* act_i8,
    threadgroup half*    dst_a,
    uint                 row0,
    uint                 M,
    uint                 K,
    uint                 k_off,
    uint                 tid) {
  const uint ar_loc = tid >> 2u;         // 0..31
  const uint ac_loc = (tid & 3u) << 3u;  // 0, 8, 16, 24
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst_a + ar_loc * 32u + ac_loc);
  if (row0 + ar_loc < M) {
    const uint2 u = *reinterpret_cast<const device uint2*>(
        act_i8 + size_t(row0 + ar_loc) * K + k_off + ac_loc);
    d4[0] = half4(as_type<char4>(u.x));
    d4[1] = half4(as_type<char4>(u.y));
  } else {
    d4[0] = half4(0.0h);
    d4[1] = half4(0.0h);
  }
}

inline void mg_sioq_load_hi6_w_tile64x32(
    const device uint8_t*  codes,
    const threadgroup half* tg_lut,
    threadgroup half*      dst_w,
    uint                   col0,
    uint                   N,
    uint                   K,
    uint                   kb,
    uint                   sub,
    uint                   tid) {
  const uint wr_loc = tid >> 1u;  // 0..63
  const uint w_half = tid & 1u;   // 0 (cols 0..15), 1 (cols 16..31)
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst_w + wr_loc * 32u + w_half * 16u);
  if (col0 + wr_loc < N) {
    const uint lo_bytes = K >> 1u;
    const uint row_bytes = lo_bytes + (K >> 2u);
    const device uint8_t* lo_row = codes + size_t(col0 + wr_loc) * row_bytes;
    const device uint8_t* hi_row = lo_row + lo_bytes;
    const uint2 lq = *reinterpret_cast<const device uint2*>(
        lo_row + size_t(kb) * 64u + sub * 16u + w_half * 8u);
    const uint32_t hq = *reinterpret_cast<const device uint32_t*>(
        hi_row + size_t(kb) * 32u + sub * 8u + w_half * 4u);
    const uint32_t l0 = lq.x;
    const uint32_t h0 = hq & 0xFFFFu;
    const uint32_t l1 = lq.y;
    const uint32_t h1 = hq >> 16u;
    d4[0] = half4(
        tg_lut[((l0 >>  0u) & 15u) | (((h0 >>  0u) & 3u) << 4u)],
        tg_lut[((l0 >>  4u) & 15u) | (((h0 >>  2u) & 3u) << 4u)],
        tg_lut[((l0 >>  8u) & 15u) | (((h0 >>  4u) & 3u) << 4u)],
        tg_lut[((l0 >> 12u) & 15u) | (((h0 >>  6u) & 3u) << 4u)]);
    d4[1] = half4(
        tg_lut[((l0 >> 16u) & 15u) | (((h0 >>  8u) & 3u) << 4u)],
        tg_lut[((l0 >> 20u) & 15u) | (((h0 >> 10u) & 3u) << 4u)],
        tg_lut[((l0 >> 24u) & 15u) | (((h0 >> 12u) & 3u) << 4u)],
        tg_lut[((l0 >> 28u) & 15u) | (((h0 >> 14u) & 3u) << 4u)]);
    d4[2] = half4(
        tg_lut[((l1 >>  0u) & 15u) | (((h1 >>  0u) & 3u) << 4u)],
        tg_lut[((l1 >>  4u) & 15u) | (((h1 >>  2u) & 3u) << 4u)],
        tg_lut[((l1 >>  8u) & 15u) | (((h1 >>  4u) & 3u) << 4u)],
        tg_lut[((l1 >> 12u) & 15u) | (((h1 >>  6u) & 3u) << 4u)]);
    d4[3] = half4(
        tg_lut[((l1 >> 16u) & 15u) | (((h1 >>  8u) & 3u) << 4u)],
        tg_lut[((l1 >> 20u) & 15u) | (((h1 >> 10u) & 3u) << 4u)],
        tg_lut[((l1 >> 24u) & 15u) | (((h1 >> 12u) & 3u) << 4u)],
        tg_lut[((l1 >> 28u) & 15u) | (((h1 >> 14u) & 3u) << 4u)]);
  } else {
    d4[0] = half4(0.0h);
    d4[1] = half4(0.0h);
    d4[2] = half4(0.0h);
    d4[3] = half4(0.0h);
  }
}

inline void mg_sioq_load_hsq4_w_tile64x32(
    const device uint8_t*   codes,
    const device uint8_t*   sub_u4,
    const threadgroup half* tg_tab,
    threadgroup half*       dst_w,
    uint                    col0,
    uint                    N,
    uint                    K,
    uint                    kb,
    uint                    sub,
    uint                    tid) {
  const uint wr_loc = tid >> 1u;  // 0..63
  const uint w_half = tid & 1u;   // 0 (cols 0..15), 1 (cols 16..31)
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst_w + wr_loc * 32u + w_half * 16u);
  if (col0 + wr_loc < N) {
    const uint wr = col0 + wr_loc;
    const uint2 w64 = *reinterpret_cast<const device uint2*>(
        codes + size_t(wr) * (K >> 1u) + size_t(kb) * 64u + sub * 16u + w_half * 8u);
    const uint sb = uint(sub_u4[size_t(wr) * (K >> 5u) + size_t(kb) * 4u + sub]);
    const uint mg4 = (w_half != 0u) ? (sb >> 4u) : (sb & 0x0Fu);
    const threadgroup half* rl = tg_tab + (mg4 << 4u);
    const uint32_t w0 = w64.x;
    const uint32_t w1 = w64.y;
    d4[0] = half4(rl[(w0 >>  0u) & 15u], rl[(w0 >>  4u) & 15u], rl[(w0 >>  8u) & 15u], rl[(w0 >> 12u) & 15u]);
    d4[1] = half4(rl[(w0 >> 16u) & 15u], rl[(w0 >> 20u) & 15u], rl[(w0 >> 24u) & 15u], rl[(w0 >> 28u) & 15u]);
    d4[2] = half4(rl[(w1 >>  0u) & 15u], rl[(w1 >>  4u) & 15u], rl[(w1 >>  8u) & 15u], rl[(w1 >> 12u) & 15u]);
    d4[3] = half4(rl[(w1 >> 16u) & 15u], rl[(w1 >> 20u) & 15u], rl[(w1 >> 24u) & 15u], rl[(w1 >> 28u) & 15u]);
  } else {
    d4[0] = half4(0.0h);
    d4[1] = half4(0.0h);
    d4[2] = half4(0.0h);
    d4[3] = half4(0.0h);
  }
}

// HI6 + 64B int8 LUT Metal 3.2 simdgroup_matrix Prefill (BM=32, BN=64, BK=32, 4 SGs).
// Double-buffered staging (15,232 B < 16 KiB TG SRAM).
// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hi6_lut64_prefill_simd(
    const device int8_t*     act_i8        [[buffer(0)]],
    const device float*      act_scales_b  [[buffer(1)]],
    const device uint8_t*    codes         [[buffer(2)]],
    const device uint8_t*    scales_packed [[buffer(3)]],
    device float*            out_C         [[buffer(4)]],
    constant SioqV09GemmArgs& a            [[buffer(5)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  sg                               [[simdgroup_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint nb = a.K >> 7u;
  const uint kt_total = nb * 4u;
  const uint tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u;  // 0 or 16
  const uint tn = (sg & 1u) * 32u;   // 0 or 32

  threadgroup half  tg_a[2][32 * 32];
  threadgroup half  tg_w[2][64 * 32];
  threadgroup float tg_as[2][32];
  threadgroup float tg_ws[2][64];
  threadgroup half  tg_lut[64];
  threadgroup float tg_s[4 * 128];

  const device int8_t* lut_dev = reinterpret_cast<const device int8_t*>(scales_packed);
  const device half*   scales_f16 = reinterpret_cast<const device half*>(scales_packed + 64u);
  if (tid < 64u) tg_lut[tid] = half(lut_dev[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Prologue: load tile kt = 0 (kb=0, sub=0) and scales for kb=0.
  mg_sioq_load_a_tile32x32(act_i8, tg_a[0], row0, a.M, a.K, 0u, tid);
  mg_sioq_load_hi6_w_tile64x32(codes, tg_lut, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
  if (tid < 32u) tg_as[0][tid] = (row0 + tid < a.M) ? act_scales_b[size_t(row0 + tid) * nb] : 0.0f;
  if (tid < 64u) tg_ws[0][tid] = (col0 + tid < a.N) ? float(scales_f16[size_t(col0 + tid) * nb]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 blk_acc[2][4];
  float f_acc[2][2][4];
  HINT_UNROLL
  for (uint r = 0u; r < 2u; ++r) {
    HINT_UNROLL
    for (uint ch = 0u; ch < 2u; ++ch) {
      HINT_UNROLL
      for (uint i = 0u; i < 4u; ++i) f_acc[r][ch][i] = 0.0f;
    }
  }

  threadgroup float* st = tg_s + sg * 128u;
  for (uint kt = 0u; kt < kt_total; ++kt) {
    const uint buf = kt & 1u;
    const uint kb  = kt >> 2u;
    const uint sub = kt & 3u;
    const uint ab  = kb & 1u;

    // Prefetch next BK=32 tile into disjoint double-buffer slot.
    if (kt + 1u < kt_total) {
      const uint kt_n  = kt + 1u;
      const uint buf_n = kt_n & 1u;
      const uint kb_n  = kt_n >> 2u;
      const uint sub_n = kt_n & 3u;
      mg_sioq_load_a_tile32x32(act_i8, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
      mg_sioq_load_hi6_w_tile64x32(codes, tg_lut, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
      if (sub_n == 0u) {
        const uint ab_n = kb_n & 1u;
        if (tid < 32u) tg_as[ab_n][tid] = (row0 + tid < a.M) ? act_scales_b[size_t(row0 + tid) * nb + kb_n] : 0.0f;
        if (tid < 64u) tg_ws[ab_n][tid] = (col0 + tid < a.N) ? float(scales_f16[size_t(col0 + tid) * nb + kb_n]) : 0.0f;
      }
    }

    if (sub == 0u) {
      HINT_UNROLL
      for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL
        for (uint c = 0u; c < 4u; ++c) blk_acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    HINT_UNROLL
    for (uint ks8 = 0u; ks8 < 32u; ks8 += 8u) {
      simdgroup_half8x8 ma0, ma1;
      simdgroup_load(ma0, tg_a[buf] + (tm + 0u) * 32u + ks8, 32u);
      simdgroup_load(ma1, tg_a[buf] + (tm + 8u) * 32u + ks8, 32u);
      HINT_UNROLL
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 mb;
        simdgroup_load(mb, tg_w[buf] + (tn + c * 8u) * 32u + ks8, 32u, ulong2(0u), true);
        simdgroup_multiply_accumulate(blk_acc[0][c], ma0, mb, blk_acc[0][c]);
        simdgroup_multiply_accumulate(blk_acc[1][c], ma1, mb, blk_acc[1][c]);
      }
    }

    if (sub == 3u) {
      HINT_UNROLL
      for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL
        for (uint ch = 0u; ch < 2u; ++ch) {
          simdgroup_store(blk_acc[r][ch * 2u + 0u], st, 16u);
          simdgroup_store(blk_acc[r][ch * 2u + 1u], st + 8u, 16u);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          HINT_UNROLL
          for (uint i = 0u; i < 4u; ++i) {
            const uint idx = lane + i * 32u;
            const uint lr = idx >> 4u;
            const uint lc = idx & 15u;
            f_acc[r][ch][i] += (st[idx] * tg_as[ab][tm + r * 8u + lr]) * tg_ws[ab][tn + ch * 16u + lc];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint r = 0u; r < 2u; ++r) {
    HINT_UNROLL
    for (uint ch = 0u; ch < 2u; ++ch) {
      HINT_UNROLL
      for (uint i = 0u; i < 4u; ++i) {
        const uint idx = lane + i * 32u;
        const uint rr = row0 + tm + r * 8u + (idx >> 4u);
        const uint cc = col0 + tn + ch * 16u + (idx & 15u);
        if (rr < a.M && cc < a.N) {
          out_C[size_t(rr) * a.N + cc] = f_acc[r][ch][i];
        }
      }
    }
  }
}

// HSQ4_GAUSS_G16 Metal 3.2 simdgroup_matrix Prefill (BM=32, BN=64, BK=32, 4 SGs).
// Supports both I8_BLK128 (per-128 block scale) and I8_ROT (per-row scale).
// Double-buffered staging (<= 15,104 B < 16 KiB TG SRAM).
template <bool BLK128>
inline void mg_sioq_hsq4_g16_prefill_simd_impl(
    const device int8_t*     act_i8,
    const device float*      act_scales,
    const device uint8_t*    hsq_codes,
    const device uint8_t*    hsq_scales,
    device float*            out_C,
    constant MgSioqHsq4Args& a,
    threadgroup half*        tg_a0,
    threadgroup half*        tg_a1,
    threadgroup half*        tg_w0,
    threadgroup half*        tg_w1,
    threadgroup half*        tg_tab,
    threadgroup float*       tg_s,
    threadgroup float*       tg_as_buf,
    uint3 tgid,
    uint  sg,
    uint  lane) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint nb = a.K >> 7u;
  const uint kt_total = nb * 4u;
  const uint tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u;  // 0 or 16
  const uint tn = (sg & 1u) * 32u;   // 0 or 32

  threadgroup half* tg_a[2] = { tg_a0, tg_a1 };
  threadgroup half* tg_w[2] = { tg_w0, tg_w1 };

  tg_tab[tid]        = half(MG_SIOQ_HSQ4_G16_TAB[tid]);
  tg_tab[tid + 128u] = half(MG_SIOQ_HSQ4_G16_TAB[tid + 128u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device half*    super_f16 = reinterpret_cast<const device half*>(hsq_scales);
  const device uint8_t* sub_u4    = hsq_scales + size_t(a.N) * 2u;

  // Prologue: load tile kt = 0 (kb=0, sub=0) and (if BLK128) act scales for kb=0.
  mg_sioq_load_a_tile32x32(act_i8, tg_a[0], row0, a.M, a.K, 0u, tid);
  mg_sioq_load_hsq4_w_tile64x32(hsq_codes, sub_u4, tg_tab, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
  if (BLK128) {
    if (tid < 32u) tg_as_buf[tid] = (row0 + tid < a.M) ? act_scales[size_t(row0 + tid) * nb] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 acc[2][4];
  if (!BLK128) {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      HINT_UNROLL
      for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  float f_acc[2][2][4];
  if (BLK128) {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      HINT_UNROLL
      for (uint ch = 0u; ch < 2u; ++ch) {
        HINT_UNROLL
        for (uint i = 0u; i < 4u; ++i) f_acc[r][ch][i] = 0.0f;
      }
    }
  }

  threadgroup float* st = tg_s + sg * 128u;
  for (uint kt = 0u; kt < kt_total; ++kt) {
    const uint buf = kt & 1u;
    const uint kb  = kt >> 2u;
    const uint sub = kt & 3u;

    if (kt + 1u < kt_total) {
      const uint kt_n  = kt + 1u;
      const uint buf_n = kt_n & 1u;
      const uint kb_n  = kt_n >> 2u;
      const uint sub_n = kt_n & 3u;
      mg_sioq_load_a_tile32x32(act_i8, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
      mg_sioq_load_hsq4_w_tile64x32(hsq_codes, sub_u4, tg_tab, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
      if (BLK128) {
        if (sub_n == 0u && tid < 32u) {
          tg_as_buf[(kb_n & 1u) * 32u + tid] = (row0 + tid < a.M) ? act_scales[size_t(row0 + tid) * nb + kb_n] : 0.0f;
        }
      }
    }

    if (BLK128) {
      if (sub == 0u) {
        HINT_UNROLL
        for (uint r = 0u; r < 2u; ++r) {
          HINT_UNROLL
          for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
      }
    }

    HINT_UNROLL
    for (uint ks8 = 0u; ks8 < 32u; ks8 += 8u) {
      simdgroup_half8x8 ma0, ma1;
      simdgroup_load(ma0, tg_a[buf] + (tm + 0u) * 32u + ks8, 32u);
      simdgroup_load(ma1, tg_a[buf] + (tm + 8u) * 32u + ks8, 32u);
      HINT_UNROLL
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 mb;
        simdgroup_load(mb, tg_w[buf] + (tn + c * 8u) * 32u + ks8, 32u, ulong2(0u), true);
        simdgroup_multiply_accumulate(acc[0][c], ma0, mb, acc[0][c]);
        simdgroup_multiply_accumulate(acc[1][c], ma1, mb, acc[1][c]);
      }
    }

    if (BLK128) {
      if (sub == 3u) {
        const uint ab_off = (kb & 1u) * 32u;
        HINT_UNROLL
        for (uint r = 0u; r < 2u; ++r) {
          HINT_UNROLL
          for (uint ch = 0u; ch < 2u; ++ch) {
            simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
            simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            HINT_UNROLL
            for (uint i = 0u; i < 4u; ++i) {
              const uint idx = lane + i * 32u;
              const uint lr = idx >> 4u;
              f_acc[r][ch][i] += st[idx] * tg_as_buf[ab_off + tm + r * 8u + lr];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (BLK128) {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      HINT_UNROLL
      for (uint ch = 0u; ch < 2u; ++ch) {
        HINT_UNROLL
        for (uint i = 0u; i < 4u; ++i) {
          const uint idx = lane + i * 32u;
          const uint rr = row0 + tm + r * 8u + (idx >> 4u);
          const uint cc = col0 + tn + ch * 16u + (idx & 15u);
          if (rr < a.M && cc < a.N) {
            out_C[size_t(rr) * a.N + cc] = f_acc[r][ch][i] * float(super_f16[cc]);
          }
        }
      }
    }
  } else {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      HINT_UNROLL
      for (uint ch = 0u; ch < 2u; ++ch) {
        simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
        simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        HINT_UNROLL
        for (uint i = 0u; i < 4u; ++i) {
          const uint idx = lane + i * 32u;
          const uint rr = row0 + tm + r * 8u + (idx >> 4u);
          const uint cc = col0 + tn + ch * 16u + (idx & 15u);
          if (rr < a.M && cc < a.N) {
            out_C[size_t(rr) * a.N + cc] = (st[idx] * act_scales[rr]) * float(super_f16[cc]);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_prefill_rot_simd(
    const device int8_t*     act_i8     [[buffer(0)]],
    const device float*      act_scales [[buffer(1)]],
    const device uint8_t*    hsq_codes  [[buffer(2)]],
    const device uint8_t*    hsq_scales [[buffer(3)]],
    device float*            out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a          [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32];
  threadgroup half  tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32];
  threadgroup half  tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[1];
  mg_sioq_hsq4_g16_prefill_simd_impl<false>(
      act_i8, act_scales, hsq_codes, hsq_scales, out_C, a,
      tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}

// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_prefill_blk128_simd(
    const device int8_t*     act_i8     [[buffer(0)]],
    const device float*      act_scales [[buffer(1)]],
    const device uint8_t*    hsq_codes  [[buffer(2)]],
    const device uint8_t*    hsq_scales [[buffer(3)]],
    device float*            out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a          [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32];
  threadgroup half  tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32];
  threadgroup half  tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[2 * 32];
  mg_sioq_hsq4_g16_prefill_simd_impl<true>(
      act_i8, act_scales, hsq_codes, hsq_scales, out_C, a,
      tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}
