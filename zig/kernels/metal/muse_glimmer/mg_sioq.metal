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

// =============================================================================
// Fused Metal SiOQ v0.9.8 Kernels (Lane 2: QKVG + gate_up SwiGLU + Batched Quant)
// 100% 0-ULP bit-exact with unfused encodeSioq + cast_bf16 + mg_swiglu across
// BOTH Metal 4.1 NAX and Metal 3.2 simdgroup_matrix paths.
// =============================================================================

struct MgSioqQuantBatchArgs {
  uint M;
  uint K;
  uint x_stride;
  uint n_targets;     // 1..4
  uint flags[4];      // bit 0: use_rot, bit 1: blk128, bit 2: skip (reuse earlier slot)
  uint act_i8_off[4]; // byte offset into act_i8
  uint act_sc_off[4]; // byte offset into act_scales (4-byte aligned)
};

struct MgSioqGemmBf16Args {
  uint M;
  uint N;
  uint K;
  uint y_stride;
};

struct MgSioqQkvgArgs {
  uint M;
  uint K;
  uint kind[4];       // 1 = HI6_LUT64, 2 = HSQ4_GAUSS_G16
  uint blk128[4];     // 0 = I8_ROT, 1 = I8_BLK128
  uint N[4];
  uint y_stride[4];
  uint act_i8_off[4]; // byte offset into act_i8
  uint act_sc_off[4]; // byte offset into act_scales
  uint tg_end[4];     // cumulative threadgroup end index per slot
};

struct MgSioqKvgPrefillArgs {
  uint M;
  uint K;
  uint N[3];
  uint y_stride[3];
  uint act_i8_off[3];
  uint act_sc_off[3];
  uint tg_end[3];     // cumulative BN=64 threadgroup end index per slot (k, v, g)
};

struct MgSioqGuSwigluArgs {
  uint M;
  uint N;
  uint K;
  uint y_stride;
  uint g_act_i8_off;
  uint g_act_sc_off;
  uint u_act_i8_off;
  uint u_act_sc_off;
};

// Batched single-pass BF16 -> (FWHT-128) -> INT8 quant for up to 4 targets sharing x_bf16.
// Grid: (M, n_targets, 1), TG: (128, 1, 1).
// Eliminates redundant sc.x reads & redundant 2nd FWHT-128 pass for I8_ROT (nb <= 64, K <= 8192).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_quant_batch(
    const device bfloat*           x_bf16     [[buffer(0)]],
    const device float*            rot0       [[buffer(1)]],
    const device float*            rot1       [[buffer(2)]],
    const device float*            rot2       [[buffer(3)]],
    const device float*            rot3       [[buffer(4)]],
    device int8_t*                 act_i8     [[buffer(5)]],
    device float*                  act_scales [[buffer(6)]],
    constant MgSioqQuantBatchArgs& a          [[buffer(7)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  const uint ti  = tgid.y;
  if (row >= a.M || ti >= a.n_targets || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint fl = a.flags[ti];
  if ((fl & 4u) != 0u) return; // reuses an earlier target's slot

  const uint K = a.K;
  const uint nb = K >> 7u;
  const bool use_rot = (fl & 1u) != 0u;
  const bool blk128  = (fl & 2u) != 0u;

  const device float* rot_signs = (ti == 0u) ? rot0 : (ti == 1u) ? rot1 : (ti == 2u) ? rot2 : rot3;
  const device bfloat* x_row = x_bf16 + size_t(row) * a.x_stride;
  device int8_t* q_row = act_i8 + a.act_i8_off[ti] + size_t(row) * K;
  device float*  s_base = reinterpret_cast<device float*>(reinterpret_cast<device uint8_t*>(act_scales) + a.act_sc_off[ti]);

  if (blk128) {
    device float* s_row = s_base + size_t(row) * nb;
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

  // I8_ROT single-pass register-cached path for nb <= 64 (K <= 8192; covers H=6656 nb=52).
  if (nb <= 64u) {
    float4 v_cache[16];
    float row_amax = 0.0f;
    uint it = 0u;
    for (uint kb = sg; kb < nb; kb += 4u, ++it) {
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
      v_cache[it] = v;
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
    if (sg == 0u && lane == 0u) s_base[row] = sc;

    it = 0u;
    for (uint kb = sg; kb < nb; kb += 4u, ++it) {
      const uint off = (kb << 7u) + (lane << 2u);
      const float4 v = v_cache[it];
      *reinterpret_cast<device char4*>(q_row + off) = char4(
          int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
          int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    }
    return;
  }

  // Fallback 2-pass I8_ROT for K > 8192.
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
  if (sg == 0u && lane == 0u) s_base[row] = sc;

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

// -----------------------------------------------------------------------------
// Fused Direct-BF16 QKVG Decode (M = 1..8, 1 kernel launch, 0 barriers, 0 cast_bf16)
// -----------------------------------------------------------------------------

template <uint TM, bool UNROLL2>
inline void mg_sioq_hi6_lut64_decode_bf16_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales_b,
    const device uint32_t* lo4_32,
    const device uint16_t* hi2_16,
    const device half*     s_row,
    const device int8_t*   lut,
    device bfloat*         out_y,
    uint y_stride, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float facc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) facc[m] = 0.0f;

  uint kb = 0u;
  if (UNROLL2) {
    for (; kb + 1u < nb; kb += 2u) {
      const uint ko0 = kb * 128u + l16 * 8u;
      const uint ko1 = ko0 + 128u;
      const uint32_t l0 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
      const uint32_t h0 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
      const uint32_t l1 = valid_n ? lo4_32[(kb + 1u) * 16u + l16] : 0u;
      const uint32_t h1 = valid_n ? uint(hi2_16[(kb + 1u) * 16u + l16]) : 0u;
      float4 w00, w01, w10, w11;
      sioq_hi6_lut64_unpack_f4(lut, l0, h0, w00, w01);
      sioq_hi6_lut64_unpack_f4(lut, l1, h1, w10, w11);
      const float ws0 = valid_n ? float(s_row[kb]) : 0.0f;
      const float ws1 = valid_n ? float(s_row[kb + 1u]) : 0.0f;

      float d0[TM], d1[TM];
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au0 = *reinterpret_cast<const device uint2*>(act_i8 + size_t(m) * K + ko0);
        d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
                metal::dot(float4(as_type<char4>(au0.y)), w01);
      }
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au1 = *reinterpret_cast<const device uint2*>(act_i8 + size_t(m) * K + ko1);
        d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
                metal::dot(float4(as_type<char4>(au1.y)), w11);
      }

      uint mi = 0u;
      #pragma unroll
      for (; mi + 4u <= TM; mi += 4u) {
        const float4 s0 = sioq_hi6_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
        const float4 s1 = sioq_hi6_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
      }
      #pragma unroll
      for (; mi + 2u <= TM; mi += 2u) {
        const float2 s0 = sioq_hi6_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
        const float2 s1 = sioq_hi6_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
      }
      if (mi < TM) {
        d0[mi] = sioq_hi6_half_simd_sum_f(d0[mi]);
        d1[mi] = sioq_hi6_half_simd_sum_f(d1[mi]);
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
    sioq_hi6_lut64_unpack_f4(lut, l32, h16, w0, w1);
    const float ws = valid_n ? float(s_row[kb]) : 0.0f;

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

    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) out_y[size_t(m) * y_stride + n] = bfloat(facc[m]);
  }
}

template <uint TM, bool BLK128>
inline void mg_sioq_hsq4_g16_decode_bf16_impl(
    const device int8_t*   act_i8,
    const device float*    act_scales,
    const device uint32_t* codes32_row,
    const device uint8_t*  sub_u4_row,
    float                  super_w,
    device bfloat*         out_y,
    uint y_stride, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float   facc[TM];
  int32_t iacc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) {
    facc[m] = 0.0f;
    iacc[m] = 0;
  }

  for (uint kb = 0u; kb < nb; ++kb) {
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

    if (BLK128) {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) facc[m] += ds[m] * act_scales[size_t(m) * nb + kb];
    } else {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) iacc[m] += int32_t(ds[m]);
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      if (BLK128) {
        out_y[size_t(m) * y_stride + n] = bfloat(facc[m] * super_w);
      } else {
        out_y[size_t(m) * y_stride + n] = bfloat((float(iacc[m]) * act_scales[m]) * super_w);
      }
    }
  }
}

// Grid: (sum(ceilDiv(N_i, 8)), 1, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_qkvg_decode_bf16(
    const device int8_t*      act_i8     [[buffer(0)]],
    const device float*       act_scales [[buffer(1)]],
    const device uint8_t*     q_codes    [[buffer(2)]],
    const device uint8_t*     q_scales   [[buffer(3)]],
    const device uint8_t*     k_codes    [[buffer(4)]],
    const device uint8_t*     k_scales   [[buffer(5)]],
    const device uint8_t*     v_codes    [[buffer(6)]],
    const device uint8_t*     v_scales   [[buffer(7)]],
    const device uint8_t*     g_codes    [[buffer(8)]],
    const device uint8_t*     g_scales   [[buffer(9)]],
    device bfloat*            y_q        [[buffer(10)]],
    device bfloat*            y_k        [[buffer(11)]],
    device bfloat*            y_v        [[buffer(12)]],
    device bfloat*            y_g        [[buffer(13)]],
    constant MgSioqQkvgArgs&  a          [[buffer(14)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]]) {
  if (a.M == 0u || a.M > 8u) return;
  const uint tg = tgid.x;
  uint slot = 0u;
  uint tg_loc = tg;
  if (tg < a.tg_end[0]) {
    slot = 0u;
    tg_loc = tg;
  } else if (tg < a.tg_end[1]) {
    slot = 1u;
    tg_loc = tg - a.tg_end[0];
  } else if (tg < a.tg_end[2]) {
    slot = 2u;
    tg_loc = tg - a.tg_end[1];
  } else if (tg < a.tg_end[3]) {
    slot = 3u;
    tg_loc = tg - a.tg_end[2];
  } else {
    return;
  }

  const uint N = a.N[slot];
  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint y_stride = a.y_stride[slot];
  const uint half_sg = lane >> 4u;
  const uint l16 = lane & 15u;
  const uint n_sg_base = tg_loc * 8u + sg * 2u;
  if (n_sg_base >= N) return;
  const uint n = n_sg_base + half_sg;
  const bool valid_n = (n < N);
  const uint n_safe = valid_n ? n : 0u;

  const device uint8_t* codes  = (slot == 0u) ? q_codes  : (slot == 1u) ? k_codes  : (slot == 2u) ? v_codes  : g_codes;
  const device uint8_t* scales = (slot == 0u) ? q_scales : (slot == 1u) ? k_scales : (slot == 2u) ? v_scales : g_scales;
  device bfloat*        out_y  = (slot == 0u) ? y_q      : (slot == 1u) ? y_k      : (slot == 2u) ? y_v      : y_g;
  const device int8_t*  s_act  = act_i8 + a.act_i8_off[slot];
  const device float*   s_asc  = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.act_sc_off[slot]);

  if (a.kind[slot] == 1u) {
    const device int8_t* lut = reinterpret_cast<const device int8_t*>(scales);
    const uint lo_bytes = K >> 1u;
    const uint row_bytes = lo_bytes + (K >> 2u);
    const device uint32_t* lo4_32 = reinterpret_cast<const device uint32_t*>(codes + size_t(n_safe) * row_bytes);
    const device uint16_t* hi2_16 = reinterpret_cast<const device uint16_t*>(codes + size_t(n_safe) * row_bytes + lo_bytes);
    const device half*     s_row  = reinterpret_cast<const device half*>(scales + 64u) + size_t(n_safe) * nb;
    switch (a.M) {
      case 1u: mg_sioq_hi6_lut64_decode_bf16_impl<1u, true >(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hi6_lut64_decode_bf16_impl<2u, true >(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hi6_lut64_decode_bf16_impl<3u, true >(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hi6_lut64_decode_bf16_impl<4u, true >(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hi6_lut64_decode_bf16_impl<5u, false>(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hi6_lut64_decode_bf16_impl<6u, false>(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hi6_lut64_decode_bf16_impl<7u, false>(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hi6_lut64_decode_bf16_impl<8u, false>(s_act, s_asc, lo4_32, hi2_16, s_row, lut, out_y, y_stride, K, nb, n, valid_n, l16); break;
    }
  } else {
    const device half*     super_f16 = reinterpret_cast<const device half*>(scales);
    const device uint8_t*  sub_u4    = scales + size_t(N) * 2u;
    const device uint32_t* codes32   = reinterpret_cast<const device uint32_t*>(codes + size_t(n_safe) * (K >> 1u));
    const device uint8_t*  sub_row   = sub_u4 + size_t(n_safe) * (K >> 5u);
    const float super_w = valid_n ? float(super_f16[n_safe]) : 0.0f;
    if (a.blk128[slot] != 0u) {
      switch (a.M) {
        case 1u: mg_sioq_hsq4_g16_decode_bf16_impl<1u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 2u: mg_sioq_hsq4_g16_decode_bf16_impl<2u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 3u: mg_sioq_hsq4_g16_decode_bf16_impl<3u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 4u: mg_sioq_hsq4_g16_decode_bf16_impl<4u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 5u: mg_sioq_hsq4_g16_decode_bf16_impl<5u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 6u: mg_sioq_hsq4_g16_decode_bf16_impl<6u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 7u: mg_sioq_hsq4_g16_decode_bf16_impl<7u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        default: mg_sioq_hsq4_g16_decode_bf16_impl<8u, true>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
      }
    } else {
      switch (a.M) {
        case 1u: mg_sioq_hsq4_g16_decode_bf16_impl<1u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 2u: mg_sioq_hsq4_g16_decode_bf16_impl<2u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 3u: mg_sioq_hsq4_g16_decode_bf16_impl<3u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 4u: mg_sioq_hsq4_g16_decode_bf16_impl<4u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 5u: mg_sioq_hsq4_g16_decode_bf16_impl<5u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 6u: mg_sioq_hsq4_g16_decode_bf16_impl<6u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        case 7u: mg_sioq_hsq4_g16_decode_bf16_impl<7u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
        default: mg_sioq_hsq4_g16_decode_bf16_impl<8u, false>(s_act, s_asc, codes32, sub_row, super_w, out_y, y_stride, K, nb, n, valid_n, l16); break;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Fused HSQ4_GAUSS_G16 Gate+Up+SwiGLU Decode (M = 1..8, 1 launch, 0 barriers)
// -----------------------------------------------------------------------------

template <uint TM, bool BLK128>
inline void mg_sioq_hsq4_g16_gu_swiglu_decode_impl(
    const device int8_t*   act_i8_g,
    const device float*    act_sc_g,
    const device int8_t*   act_i8_u,
    const device float*    act_sc_u,
    const device uint32_t* wg_codes32,
    const device uint8_t*  wg_sub_u4,
    float                  wg_super,
    const device uint32_t* wu_codes32,
    const device uint8_t*  wu_sub_u4,
    float                  wu_super,
    device bfloat*         out_act,
    uint y_stride, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float   facc_g[TM], facc_u[TM];
  int32_t iacc_g[TM], iacc_u[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) {
    facc_g[m] = 0.0f; facc_u[m] = 0.0f;
    iacc_g[m] = 0;    iacc_u[m] = 0;
  }

  for (uint kb = 0u; kb < nb; ++kb) {
    const uint g16 = l16 >> 1u;
    const uint g_sb = valid_n ? uint(wg_sub_u4[kb * 4u + (g16 >> 1u)]) : 0u;
    const uint u_sb = valid_n ? uint(wu_sub_u4[kb * 4u + (g16 >> 1u)]) : 0u;
    const uint g_mg4 = (g16 & 1u) ? (g_sb >> 4u) : (g_sb & 0x0Fu);
    const uint u_mg4 = (g16 & 1u) ? (u_sb >> 4u) : (u_sb & 0x0Fu);
    const uint32_t gw32 = valid_n ? wg_codes32[kb * 16u + l16] : 0u;
    const uint32_t uw32 = valid_n ? wu_codes32[kb * 16u + l16] : 0u;
    float4 gw0, gw1, uw0, uw1;
    mg_sioq_hsq4_g16_unpack8_f4(gw32, MG_SIOQ_HSQ4_G16_TAB + (g_mg4 << 4u), gw0, gw1);
    mg_sioq_hsq4_g16_unpack8_f4(uw32, MG_SIOQ_HSQ4_G16_TAB + (u_mg4 << 4u), uw0, uw1);

    const uint ko = kb * 128u + l16 * 8u;
    float dg[TM], du[TM];
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const uint2 aug = *reinterpret_cast<const device uint2*>(act_i8_g + size_t(m) * K + ko);
      const uint2 auu = *reinterpret_cast<const device uint2*>(act_i8_u + size_t(m) * K + ko);
      dg[m] = metal::dot(float4(as_type<char4>(aug.x)), gw0) + metal::dot(float4(as_type<char4>(aug.y)), gw1);
      du[m] = metal::dot(float4(as_type<char4>(auu.x)), uw0) + metal::dot(float4(as_type<char4>(auu.y)), uw1);
    }

    uint mi = 0u;
    #pragma unroll
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 sg4 = sioq_hi6_half_simd_sum4_f(float4(dg[mi], dg[mi + 1u], dg[mi + 2u], dg[mi + 3u]));
      const float4 su4 = sioq_hi6_half_simd_sum4_f(float4(du[mi], du[mi + 1u], du[mi + 2u], du[mi + 3u]));
      dg[mi + 0u] = sg4.x; dg[mi + 1u] = sg4.y; dg[mi + 2u] = sg4.z; dg[mi + 3u] = sg4.w;
      du[mi + 0u] = su4.x; du[mi + 1u] = su4.y; du[mi + 2u] = su4.z; du[mi + 3u] = su4.w;
    }
    #pragma unroll
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 sg2 = sioq_hi6_half_simd_sum2_f(float2(dg[mi], dg[mi + 1u]));
      const float2 su2 = sioq_hi6_half_simd_sum2_f(float2(du[mi], du[mi + 1u]));
      dg[mi + 0u] = sg2.x; dg[mi + 1u] = sg2.y;
      du[mi + 0u] = su2.x; du[mi + 1u] = su2.y;
    }
    if (mi < TM) {
      dg[mi] = sioq_hi6_half_simd_sum_f(dg[mi]);
      du[mi] = sioq_hi6_half_simd_sum_f(du[mi]);
    }

    if (BLK128) {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        facc_g[m] += dg[m] * act_sc_g[size_t(m) * nb + kb];
        facc_u[m] += du[m] * act_sc_u[size_t(m) * nb + kb];
      }
    } else {
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        iacc_g[m] += int32_t(dg[m]);
        iacc_u[m] += int32_t(du[m]);
      }
    }
  }

  if (valid_n && l16 == 0u) {
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const float g_f32 = BLK128 ? (facc_g[m] * wg_super) : ((float(iacc_g[m]) * act_sc_g[m]) * wg_super);
      const float u_f32 = BLK128 ? (facc_u[m] * wu_super) : ((float(iacc_u[m]) * act_sc_u[m]) * wu_super);
      const float gv = float(bfloat(g_f32));
      const float uv = float(bfloat(u_f32));
      out_act[size_t(m) * y_stride + n] = bfloat((gv * (1.0f / (1.0f + precise::exp(-gv)))) * uv);
    }
  }
}

// Grid: (ceil(N/8), 1, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_decode(
    const device int8_t*        act_i8     [[buffer(0)]],
    const device float*         act_scales [[buffer(1)]],
    const device uint8_t*       wg_codes   [[buffer(2)]],
    const device uint8_t*       wg_scales  [[buffer(3)]],
    const device uint8_t*       wu_codes   [[buffer(4)]],
    const device uint8_t*       wu_scales  [[buffer(5)]],
    device bfloat*              out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a         [[buffer(7)]],
    constant uint&              blk128     [[buffer(8)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  sg                               [[simdgroup_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]]) {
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
  const device int8_t*  act_i8_g = act_i8 + a.g_act_i8_off;
  const device int8_t*  act_i8_u = act_i8 + a.u_act_i8_off;
  const device float*   act_sc_g = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.g_act_sc_off);
  const device float*   act_sc_u = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.u_act_sc_off);

  const device half*     wg_super_p = reinterpret_cast<const device half*>(wg_scales);
  const device uint8_t*  wg_sub_p   = wg_scales + size_t(a.N) * 2u;
  const device uint32_t* wg_c32     = reinterpret_cast<const device uint32_t*>(wg_codes + size_t(n_safe) * (K >> 1u));
  const device uint8_t*  wg_sub_row = wg_sub_p + size_t(n_safe) * (K >> 5u);
  const float wg_super = valid_n ? float(wg_super_p[n_safe]) : 0.0f;

  const device half*     wu_super_p = reinterpret_cast<const device half*>(wu_scales);
  const device uint8_t*  wu_sub_p   = wu_scales + size_t(a.N) * 2u;
  const device uint32_t* wu_c32     = reinterpret_cast<const device uint32_t*>(wu_codes + size_t(n_safe) * (K >> 1u));
  const device uint8_t*  wu_sub_row = wu_sub_p + size_t(n_safe) * (K >> 5u);
  const float wu_super = valid_n ? float(wu_super_p[n_safe]) : 0.0f;

  if (blk128 != 0u) {
    switch (a.M) {
      case 1u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<1u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<2u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<3u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<4u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<5u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<6u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<7u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<8u, true>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
    }
  } else {
    switch (a.M) {
      case 1u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<1u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 2u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<2u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 3u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<3u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 4u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<4u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 5u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<5u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 6u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<6u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      case 7u: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<7u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
      default: mg_sioq_hsq4_g16_gu_swiglu_decode_impl<8u, false>(act_i8_g, act_sc_g, act_i8_u, act_sc_u, wg_c32, wg_sub_row, wg_super, wu_c32, wu_sub_row, wu_super, out_act, a.y_stride, K, nb, n, valid_n, l16); break;
    }
  }
}

// -----------------------------------------------------------------------------
// Metal 4.1 NAX Direct-BF16 Prefill (HI6, HSQ4, KVG Batched, and Gate+Up+SwiGLU)
// -----------------------------------------------------------------------------
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hi6_lut64_prefill_bf16(
    const device int8_t*          act_i8        [[buffer(0)]],
    const device float*           act_scales_b  [[buffer(1)]],
    const device uint8_t*         codes         [[buffer(2)]],
    const device uint8_t*         scales_packed [[buffer(3)]],
    device bfloat*                out_y         [[buffer(4)]],
    constant MgSioqGemmBf16Args&  a             [[buffer(5)]],
    uint3 tgid                                  [[threadgroup_position_in_grid]],
    uint  sg                                    [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint nb = a.K >> 7u;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];

  const uint t = sg * 32u + lane;
  const device int8_t* lut_dev = reinterpret_cast<const device int8_t*>(scales_packed);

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
  HINT_UNROLL for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint r_src_a = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src  = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint lo_bytes = a.K >> 1u;
  const uint row_bytes = lo_bytes + (a.K >> 2u);
  const device uint8_t* lo4_row = codes + size_t(wr_src) * row_bytes;
  const device uint8_t* hi2_row = lo4_row + lo_bytes;
  const device half*    scales_f16 = reinterpret_cast<const device half*>(scales_packed + 64u);

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8 + size_t(r_src_a) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if (t < 64u) {
      tg_as[t] = (t < live_rows) ? act_scales_b[size_t(row0 + t) * nb + kb] : 0.0f;
      tg_ws[t] = (t < live_cols) ? float(scales_f16[size_t(col0 + t) * nb + kb]) : 0.0f;
    }

    threadgroup char4* dst4 = reinterpret_cast<threadgroup char4*>(tg_w + r_loc * 128u + half_k * 64u);
    const device uint4* lo4_v = reinterpret_cast<const device uint4*>(lo4_row + size_t(kb) * 64u + half_k * 32u);
    const device uint2* hi2_v = reinterpret_cast<const device uint2*>(hi2_row + size_t(kb) * 32u + half_k * 16u);
    HINT_UNROLL
    for (uint b = 0u; b < 2u; ++b) {
      const uint4 lq = lo4_v[b];
      const uint2 hq = hi2_v[b];
      const uint32_t lv[4] = { lq.x, lq.y, lq.z, lq.w };
      const uint32_t hv[4] = { hq.x & 0xFFFFu, hq.x >> 16u, hq.y & 0xFFFFu, hq.y >> 16u };
      HINT_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint32_t l32 = lv[j];
        const uint32_t h16 = hv[j];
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

    op_mul.run(a_sl, b_sl, blk_acc);

    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc[e] += (float(blk_acc[e]) * tg_as[tm + uint(idx[1])]) * tg_ws[tn + uint(idx[0])];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      out_y[size_t(row0 + rr) * a.y_stride + (col0 + cc)] = bfloat(f_acc[e]);
    }
  }
}

template <bool BLK128>
inline void mg_sioq_hsq4_g16_prefill_bf16_impl(
    const device int8_t*  act_i8,
    const device float*   act_scales,
    const device uint8_t* hsq_codes,
    const device uint8_t* hsq_scales,
    device bfloat*        out_y,
    uint M, uint N, uint K, uint y_stride,
    uint col0, uint row0,
    threadgroup int8_t*   tg_a,
    threadgroup int8_t*   tg_w,
    threadgroup float*    tg_as,
    uint sg, uint lane) {
  if (row0 >= M || col0 >= N) return;
  const uint live_rows = metal::min(64u, M - row0);
  const uint live_cols = metal::min(64u, N - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = K >> 7u;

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
  const device uint8_t* sub_u4    = hsq_scales + size_t(N) * 2u;
  const uint ar_src = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* wc_base = hsq_codes + size_t(wr_src) * (K >> 1u) + half_k * 32u;
  const device uint8_t* ws_base = sub_u4    + size_t(wr_src) * (K >> 5u) + half_k * 2u;

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8 + size_t(ar_src) * K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if (BLK128) {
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

    if (BLK128) {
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
      if (BLK128) {
        out_y[size_t(row0 + rr) * y_stride + (col0 + cc)] = bfloat(f_acc[e] * ws);
      } else {
        out_y[size_t(row0 + rr) * y_stride + (col0 + cc)] = bfloat((float(acc[e]) * act_scales[row0 + rr]) * ws);
      }
    }
  }
}

template <bool BLK128>
inline void mg_sioq_hsq4_g16_kvg_prefill_nax_impl(
    const device int8_t*           act_i8,
    const device float*            act_scales,
    const device uint8_t*          k_codes,
    const device uint8_t*          k_scales,
    const device uint8_t*          v_codes,
    const device uint8_t*          v_scales,
    const device uint8_t*          g_codes,
    const device uint8_t*          g_scales,
    device bfloat*                 y_k,
    device bfloat*                 y_v,
    device bfloat*                 y_g,
    constant MgSioqKvgPrefillArgs& a,
    threadgroup int8_t*            tg_a,
    threadgroup int8_t*            tg_w,
    threadgroup float*             tg_as,
    uint3 tgid, uint sg, uint lane) {
  const uint tg = tgid.x;
  uint slot = 0u;
  uint tg_loc = tg;
  if (tg < a.tg_end[0]) {
    slot = 0u;
    tg_loc = tg;
  } else if (tg < a.tg_end[1]) {
    slot = 1u;
    tg_loc = tg - a.tg_end[0];
  } else if (tg < a.tg_end[2]) {
    slot = 2u;
    tg_loc = tg - a.tg_end[1];
  } else {
    return;
  }
  const device uint8_t* codes  = (slot == 0u) ? k_codes  : (slot == 1u) ? v_codes  : g_codes;
  const device uint8_t* scales = (slot == 0u) ? k_scales : (slot == 1u) ? v_scales : g_scales;
  device bfloat*        out_y  = (slot == 0u) ? y_k      : (slot == 1u) ? y_v      : y_g;
  const device int8_t*  s_act  = act_i8 + a.act_i8_off[slot];
  const device float*   s_asc  = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.act_sc_off[slot]);
  mg_sioq_hsq4_g16_prefill_bf16_impl<BLK128>(
      s_act, s_asc, codes, scales, out_y,
      a.M, a.N[slot], a.K, a.y_stride[slot],
      tg_loc * 64u, tgid.y * 64u, tg_a, tg_w, tg_as, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_kvg_prefill_rot_nax(
    const device int8_t*           act_i8     [[buffer(0)]],
    const device float*            act_scales [[buffer(1)]],
    const device uint8_t*          k_codes    [[buffer(2)]],
    const device uint8_t*          k_scales   [[buffer(3)]],
    const device uint8_t*          v_codes    [[buffer(4)]],
    const device uint8_t*          v_scales   [[buffer(5)]],
    const device uint8_t*          g_codes    [[buffer(6)]],
    const device uint8_t*          g_scales   [[buffer(7)]],
    device bfloat*                 y_k        [[buffer(8)]],
    device bfloat*                 y_v        [[buffer(9)]],
    device bfloat*                 y_g        [[buffer(10)]],
    constant MgSioqKvgPrefillArgs& a          [[buffer(11)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[1];
  mg_sioq_hsq4_g16_kvg_prefill_nax_impl<false>(
      act_i8, act_scales, k_codes, k_scales, v_codes, v_scales, g_codes, g_scales,
      y_k, y_v, y_g, a, tg_a, tg_w, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_kvg_prefill_blk128_nax(
    const device int8_t*           act_i8     [[buffer(0)]],
    const device float*            act_scales [[buffer(1)]],
    const device uint8_t*          k_codes    [[buffer(2)]],
    const device uint8_t*          k_scales   [[buffer(3)]],
    const device uint8_t*          v_codes    [[buffer(4)]],
    const device uint8_t*          v_scales   [[buffer(5)]],
    const device uint8_t*          g_codes    [[buffer(6)]],
    const device uint8_t*          g_scales   [[buffer(7)]],
    device bfloat*                 y_k        [[buffer(8)]],
    device bfloat*                 y_v        [[buffer(9)]],
    device bfloat*                 y_g        [[buffer(10)]],
    constant MgSioqKvgPrefillArgs& a          [[buffer(11)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  mg_sioq_hsq4_g16_kvg_prefill_nax_impl<true>(
      act_i8, act_scales, k_codes, k_scales, v_codes, v_scales, g_codes, g_scales,
      y_k, y_v, y_g, a, tg_a, tg_w, tg_as, tgid, sg, lane);
}

// Direct-NAX HSQ4_GAUSS_G16 64x64 Fused Gate+Up+SwiGLU Prefill (reuses 16 KiB tg_a+tg_w).
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1).
template <bool BLK128>
inline void mg_sioq_hsq4_g16_gu_swiglu_prefill_nax_impl(
    const device int8_t*         act_i8,
    const device float*          act_scales,
    const device uint8_t*        wg_codes,
    const device uint8_t*        wg_scales,
    const device uint8_t*        wu_codes,
    const device uint8_t*        wu_scales,
    device bfloat*               out_act,
    constant MgSioqGuSwigluArgs& a,
    threadgroup int8_t*          tg_a,
    threadgroup int8_t*          tg_w,
    threadgroup float*           tg_as,
    uint3 tgid, uint sg, uint lane) {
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
  auto acc_g = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  auto acc_u = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = acc_g.get_capacity();

  float f_g[32], f_u[32];
  HINT_UNROLL for (uint e = 0u; e < cap; ++e) {
    acc_g[e] = 0; acc_u[e] = 0;
    f_g[e] = 0.0f; f_u[e] = 0.0f;
  }

  const device int8_t*  act_i8_g = act_i8 + a.g_act_i8_off;
  const device int8_t*  act_i8_u = act_i8 + a.u_act_i8_off;
  const device float*   act_sc_g = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.g_act_sc_off);
  const device float*   act_sc_u = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.u_act_sc_off);
  const device half*    wg_super = reinterpret_cast<const device half*>(wg_scales);
  const device uint8_t* wg_sub   = wg_scales + size_t(a.N) * 2u;
  const device half*    wu_super = reinterpret_cast<const device half*>(wu_scales);
  const device uint8_t* wu_sub   = wu_scales + size_t(a.N) * 2u;

  const uint ar_src = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);

  // Pass 1: gate_proj
  {
    const device uint8_t* wc_base = wg_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
    const device uint8_t* ws_base = wg_sub   + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;
    for (uint kb = 0u; kb < nb; ++kb) {
      const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8_g + size_t(ar_src) * a.K + size_t(kb) * 128u + half_k * 64u);
      threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
      dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
      if (BLK128) {
        if (t < 64u) tg_as[t] = (t < live_rows) ? act_sc_g[size_t(row0 + t) * nb + kb] : 0.0f;
      }
      threadgroup char4* tgw4 = reinterpret_cast<threadgroup char4*>(tg_w + r_loc * 128u + half_k * 64u);
      const device uint32_t* cp32 = reinterpret_cast<const device uint32_t*>(wc_base + size_t(kb) * 64u);
      const device uint8_t*  sp   = ws_base + size_t(kb) * 4u;
      const uint8_t sp0 = sp[0], sp1 = sp[1];
      const uint32_t m_off[4] = {
        uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
        uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
      };
      HINT_UNROLL
      for (int g = 0; g < 4; ++g) {
        const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + m_off[g];
        const uint32_t w0 = cp32[g * 2 + 0], w1 = cp32[g * 2 + 1];
        tgw4[g * 4 + 0] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
        tgw4[g * 4 + 2] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(a_sl, b_sl, acc_g);
      if (BLK128) {
        HINT_UNROLL
        for (uint e = 0u; e < cap; ++e) {
          const auto idx = acc_g.get_multidimensional_index(e);
          f_g[e] += float(acc_g[e]) * tg_as[tm + uint(idx[1])];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Pass 2: up_proj (reuses tg_a & tg_w cleanly after barrier at end of Pass 1)
  {
    const device uint8_t* wc_base = wu_codes + size_t(wr_src) * (a.K >> 1u) + half_k * 32u;
    const device uint8_t* ws_base = wu_sub   + size_t(wr_src) * (a.K >> 5u) + half_k * 2u;
    for (uint kb = 0u; kb < nb; ++kb) {
      const device uint4* src_a4 = reinterpret_cast<const device uint4*>(act_i8_u + size_t(ar_src) * a.K + size_t(kb) * 128u + half_k * 64u);
      threadgroup uint4*  dst_a4 = reinterpret_cast<threadgroup uint4*>(tg_a + r_loc * 128u + half_k * 64u);
      dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
      if (BLK128) {
        if (t < 64u) tg_as[t] = (t < live_rows) ? act_sc_u[size_t(row0 + t) * nb + kb] : 0.0f;
      }
      threadgroup char4* tgw4 = reinterpret_cast<threadgroup char4*>(tg_w + r_loc * 128u + half_k * 64u);
      const device uint32_t* cp32 = reinterpret_cast<const device uint32_t*>(wc_base + size_t(kb) * 64u);
      const device uint8_t*  sp   = ws_base + size_t(kb) * 4u;
      const uint8_t sp0 = sp[0], sp1 = sp[1];
      const uint32_t m_off[4] = {
        uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
        uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
      };
      HINT_UNROLL
      for (int g = 0; g < 4; ++g) {
        const constant int8_t* rl = MG_SIOQ_HSQ4_G16_TAB + m_off[g];
        const uint32_t w0 = cp32[g * 2 + 0], w1 = cp32[g * 2 + 1];
        tgw4[g * 4 + 0] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
        tgw4[g * 4 + 2] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(a_sl, b_sl, acc_u);
      if (BLK128) {
        HINT_UNROLL
        for (uint e = 0u; e < cap; ++e) {
          const auto idx = acc_u.get_multidimensional_index(e);
          f_u[e] += float(acc_u[e]) * tg_as[tm + uint(idx[1])];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc_g.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      const uint gcol = col0 + cc;
      const uint grow = row0 + rr;
      const float g_f32 = BLK128 ? (f_g[e] * float(wg_super[gcol])) : ((float(acc_g[e]) * act_sc_g[grow]) * float(wg_super[gcol]));
      const float u_f32 = BLK128 ? (f_u[e] * float(wu_super[gcol])) : ((float(acc_u[e]) * act_sc_u[grow]) * float(wu_super[gcol]));
      const float gv = float(bfloat(g_f32));
      const float uv = float(bfloat(u_f32));
      out_act[size_t(grow) * a.y_stride + gcol] = bfloat((gv * (1.0f / (1.0f + precise::exp(-gv)))) * uv);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_prefill_rot_nax(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_scales [[buffer(1)]],
    const device uint8_t*        wg_codes   [[buffer(2)]],
    const device uint8_t*        wg_scales  [[buffer(3)]],
    const device uint8_t*        wu_codes   [[buffer(4)]],
    const device uint8_t*        wu_scales  [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[1];
  mg_sioq_hsq4_g16_gu_swiglu_prefill_nax_impl<false>(
      act_i8, act_scales, wg_codes, wg_scales, wu_codes, wu_scales, out_act, a,
      tg_a, tg_w, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_prefill_blk128_nax(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_scales [[buffer(1)]],
    const device uint8_t*        wg_codes   [[buffer(2)]],
    const device uint8_t*        wg_scales  [[buffer(3)]],
    const device uint8_t*        wu_codes   [[buffer(4)]],
    const device uint8_t*        wu_scales  [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  mg_sioq_hsq4_g16_gu_swiglu_prefill_nax_impl<true>(
      act_i8, act_scales, wg_codes, wg_scales, wu_codes, wu_scales, out_act, a,
      tg_a, tg_w, tg_as, tgid, sg, lane);
}
#endif // __METAL_VERSION__ >= 400

// -----------------------------------------------------------------------------
// Metal 3.2 simdgroup_matrix Direct-BF16 Prefill (HI6, KVG Batched, Gate+Up+SwiGLU)
// -----------------------------------------------------------------------------

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hi6_lut64_prefill_simd_bf16(
    const device int8_t*          act_i8        [[buffer(0)]],
    const device float*           act_scales_b  [[buffer(1)]],
    const device uint8_t*         codes         [[buffer(2)]],
    const device uint8_t*         scales_packed [[buffer(3)]],
    device bfloat*                out_y         [[buffer(4)]],
    constant MgSioqGemmBf16Args&  a             [[buffer(5)]],
    uint3 tgid                                  [[threadgroup_position_in_grid]],
    uint  sg                                    [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint nb = a.K >> 7u;
  const uint kt_total = nb * 4u;
  const uint tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u;
  const uint tn = (sg & 1u) * 32u;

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

  mg_sioq_load_a_tile32x32(act_i8, tg_a[0], row0, a.M, a.K, 0u, tid);
  mg_sioq_load_hi6_w_tile64x32(codes, tg_lut, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
  if (tid < 32u) tg_as[0][tid] = (row0 + tid < a.M) ? act_scales_b[size_t(row0 + tid) * nb] : 0.0f;
  if (tid < 64u) tg_ws[0][tid] = (col0 + tid < a.N) ? float(scales_f16[size_t(col0 + tid) * nb]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 blk_acc[2][4];
  float f_acc[2][2][4];
  HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
    HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch)
      HINT_UNROLL for (uint i = 0u; i < 4u; ++i) f_acc[r][ch][i] = 0.0f;

  threadgroup float* st = tg_s + sg * 128u;
  for (uint kt = 0u; kt < kt_total; ++kt) {
    const uint buf = kt & 1u, kb = kt >> 2u, sub = kt & 3u, ab = kb & 1u;
    if (kt + 1u < kt_total) {
      const uint kt_n = kt + 1u, buf_n = kt_n & 1u, kb_n = kt_n >> 2u, sub_n = kt_n & 3u;
      mg_sioq_load_a_tile32x32(act_i8, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
      mg_sioq_load_hi6_w_tile64x32(codes, tg_lut, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
      if (sub_n == 0u) {
        const uint ab_n = kb_n & 1u;
        if (tid < 32u) tg_as[ab_n][tid] = (row0 + tid < a.M) ? act_scales_b[size_t(row0 + tid) * nb + kb_n] : 0.0f;
        if (tid < 64u) tg_ws[ab_n][tid] = (col0 + tid < a.N) ? float(scales_f16[size_t(col0 + tid) * nb + kb_n]) : 0.0f;
      }
    }
    if (sub == 0u) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
        HINT_UNROLL for (uint c = 0u; c < 4u; ++c) blk_acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
            const uint lr = idx >> 4u, lc = idx & 15u;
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
          out_y[size_t(rr) * a.y_stride + cc] = bfloat(f_acc[r][ch][i]);
        }
      }
    }
  }
}

template <bool BLK128>
inline void mg_sioq_hsq4_g16_kvg_prefill_simd_impl(
    const device int8_t*           act_i8,
    const device float*            act_scales,
    const device uint8_t*          k_codes,
    const device uint8_t*          k_scales,
    const device uint8_t*          v_codes,
    const device uint8_t*          v_scales,
    const device uint8_t*          g_codes,
    const device uint8_t*          g_scales,
    device bfloat*                 y_k,
    device bfloat*                 y_v,
    device bfloat*                 y_g,
    constant MgSioqKvgPrefillArgs& a,
    threadgroup half*              tg_a0,
    threadgroup half*              tg_a1,
    threadgroup half*              tg_w0,
    threadgroup half*              tg_w1,
    threadgroup half*              tg_tab,
    threadgroup float*             tg_s,
    threadgroup float*             tg_as_buf,
    uint3 tgid, uint sg, uint lane) {
  const uint tg = tgid.x;
  uint slot = 0u, tg_loc = tg;
  if (tg < a.tg_end[0])      { slot = 0u; tg_loc = tg; }
  else if (tg < a.tg_end[1]) { slot = 1u; tg_loc = tg - a.tg_end[0]; }
  else if (tg < a.tg_end[2]) { slot = 2u; tg_loc = tg - a.tg_end[1]; }
  else return;

  const uint M = a.M, N = a.N[slot], K = a.K, y_stride = a.y_stride[slot];
  const uint col0 = tg_loc * 64u, row0 = tgid.y * 32u;
  if (row0 >= M || col0 >= N || K == 0u || (K & 127u) != 0u) return;

  const device uint8_t* hsq_codes  = (slot == 0u) ? k_codes  : (slot == 1u) ? v_codes  : g_codes;
  const device uint8_t* hsq_scales = (slot == 0u) ? k_scales : (slot == 1u) ? v_scales : g_scales;
  device bfloat*        out_y      = (slot == 0u) ? y_k      : (slot == 1u) ? y_v      : y_g;
  const device int8_t*  s_act      = act_i8 + a.act_i8_off[slot];
  const device float*   s_asc      = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.act_sc_off[slot]);

  const uint nb = K >> 7u, kt_total = nb * 4u, tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u, tn = (sg & 1u) * 32u;
  threadgroup half* tg_a[2] = { tg_a0, tg_a1 };
  threadgroup half* tg_w[2] = { tg_w0, tg_w1 };

  tg_tab[tid]        = half(MG_SIOQ_HSQ4_G16_TAB[tid]);
  tg_tab[tid + 128u] = half(MG_SIOQ_HSQ4_G16_TAB[tid + 128u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device half*    super_f16 = reinterpret_cast<const device half*>(hsq_scales);
  const device uint8_t* sub_u4    = hsq_scales + size_t(N) * 2u;

  mg_sioq_load_a_tile32x32(s_act, tg_a[0], row0, M, K, 0u, tid);
  mg_sioq_load_hsq4_w_tile64x32(hsq_codes, sub_u4, tg_tab, tg_w[0], col0, N, K, 0u, 0u, tid);
  if (BLK128 && tid < 32u) tg_as_buf[tid] = (row0 + tid < M) ? s_asc[size_t(row0 + tid) * nb] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 acc[2][4];
  float f_acc[2][2][4];
  if (!BLK128) {
    HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
      HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  } else {
    HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
      HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch)
        HINT_UNROLL for (uint i = 0u; i < 4u; ++i) f_acc[r][ch][i] = 0.0f;
  }

  threadgroup float* st = tg_s + sg * 128u;
  for (uint kt = 0u; kt < kt_total; ++kt) {
    const uint buf = kt & 1u, kb = kt >> 2u, sub = kt & 3u;
    if (kt + 1u < kt_total) {
      const uint kt_n = kt + 1u, buf_n = kt_n & 1u, kb_n = kt_n >> 2u, sub_n = kt_n & 3u;
      mg_sioq_load_a_tile32x32(s_act, tg_a[buf_n], row0, M, K, kt_n * 32u, tid);
      mg_sioq_load_hsq4_w_tile64x32(hsq_codes, sub_u4, tg_tab, tg_w[buf_n], col0, N, K, kb_n, sub_n, tid);
      if (BLK128 && sub_n == 0u && tid < 32u) {
        tg_as_buf[(kb_n & 1u) * 32u + tid] = (row0 + tid < M) ? s_asc[size_t(row0 + tid) * nb + kb_n] : 0.0f;
      }
    }
    if (BLK128 && sub == 0u) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
        HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
    if (BLK128 && sub == 3u) {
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
            f_acc[r][ch][i] += st[idx] * tg_as_buf[ab_off + tm + r * 8u + (idx >> 4u)];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (BLK128) {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r)
      HINT_UNROLL
      for (uint ch = 0u; ch < 2u; ++ch)
        HINT_UNROLL
        for (uint i = 0u; i < 4u; ++i) {
          const uint idx = lane + i * 32u;
          const uint rr = row0 + tm + r * 8u + (idx >> 4u);
          const uint cc = col0 + tn + ch * 16u + (idx & 15u);
          if (rr < M && cc < N) out_y[size_t(rr) * y_stride + cc] = bfloat(f_acc[r][ch][i] * float(super_f16[cc]));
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
          if (rr < M && cc < N) out_y[size_t(rr) * y_stride + cc] = bfloat((st[idx] * s_asc[rr]) * float(super_f16[cc]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_kvg_prefill_rot_simd(
    const device int8_t*           act_i8     [[buffer(0)]],
    const device float*            act_scales [[buffer(1)]],
    const device uint8_t*          k_codes    [[buffer(2)]],
    const device uint8_t*          k_scales   [[buffer(3)]],
    const device uint8_t*          v_codes    [[buffer(4)]],
    const device uint8_t*          v_scales   [[buffer(5)]],
    const device uint8_t*          g_codes    [[buffer(6)]],
    const device uint8_t*          g_scales   [[buffer(7)]],
    device bfloat*                 y_k        [[buffer(8)]],
    device bfloat*                 y_v        [[buffer(9)]],
    device bfloat*                 y_g        [[buffer(10)]],
    constant MgSioqKvgPrefillArgs& a          [[buffer(11)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32], tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32], tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[1];
  mg_sioq_hsq4_g16_kvg_prefill_simd_impl<false>(
      act_i8, act_scales, k_codes, k_scales, v_codes, v_scales, g_codes, g_scales,
      y_k, y_v, y_g, a, tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_kvg_prefill_blk128_simd(
    const device int8_t*           act_i8     [[buffer(0)]],
    const device float*            act_scales [[buffer(1)]],
    const device uint8_t*          k_codes    [[buffer(2)]],
    const device uint8_t*          k_scales   [[buffer(3)]],
    const device uint8_t*          v_codes    [[buffer(4)]],
    const device uint8_t*          v_scales   [[buffer(5)]],
    const device uint8_t*          g_codes    [[buffer(6)]],
    const device uint8_t*          g_scales   [[buffer(7)]],
    device bfloat*                 y_k        [[buffer(8)]],
    device bfloat*                 y_v        [[buffer(9)]],
    device bfloat*                 y_g        [[buffer(10)]],
    constant MgSioqKvgPrefillArgs& a          [[buffer(11)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32], tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32], tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[2 * 32];
  mg_sioq_hsq4_g16_kvg_prefill_simd_impl<true>(
      act_i8, act_scales, k_codes, k_scales, v_codes, v_scales, g_codes, g_scales,
      y_k, y_v, y_g, a, tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}

// Metal 3.2 simdgroup_matrix HSQ4_GAUSS_G16 Fused Gate+Up+SwiGLU Prefill (< 16 KiB TG SRAM).
template <bool BLK128>
inline void mg_sioq_hsq4_g16_gu_swiglu_prefill_simd_impl(
    const device int8_t*         act_i8,
    const device float*          act_scales,
    const device uint8_t*        wg_codes,
    const device uint8_t*        wg_scales,
    const device uint8_t*        wu_codes,
    const device uint8_t*        wu_scales,
    device bfloat*               out_act,
    constant MgSioqGuSwigluArgs& a,
    threadgroup half*            tg_a0,
    threadgroup half*            tg_a1,
    threadgroup half*            tg_w0,
    threadgroup half*            tg_w1,
    threadgroup half*            tg_tab,
    threadgroup float*           tg_s,
    threadgroup float*           tg_as_buf,
    uint3 tgid, uint sg, uint lane) {
  const uint col0 = tgid.x * 64u, row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint nb = a.K >> 7u, kt_total = nb * 4u, tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u, tn = (sg & 1u) * 32u;
  threadgroup half* tg_a[2] = { tg_a0, tg_a1 };
  threadgroup half* tg_w[2] = { tg_w0, tg_w1 };

  tg_tab[tid]        = half(MG_SIOQ_HSQ4_G16_TAB[tid]);
  tg_tab[tid + 128u] = half(MG_SIOQ_HSQ4_G16_TAB[tid + 128u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device int8_t*  act_i8_g = act_i8 + a.g_act_i8_off;
  const device int8_t*  act_i8_u = act_i8 + a.u_act_i8_off;
  const device float*   act_sc_g = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.g_act_sc_off);
  const device float*   act_sc_u = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.u_act_sc_off);
  const device half*    wg_super = reinterpret_cast<const device half*>(wg_scales);
  const device uint8_t* wg_sub   = wg_scales + size_t(a.N) * 2u;
  const device half*    wu_super = reinterpret_cast<const device half*>(wu_scales);
  const device uint8_t* wu_sub   = wu_scales + size_t(a.N) * 2u;

  simdgroup_float8x8 acc[2][4];
  float g_val[2][2][4];
  float u_val[2][2][4];
  HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
    HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch)
      HINT_UNROLL for (uint i = 0u; i < 4u; ++i) { g_val[r][ch][i] = 0.0f; u_val[r][ch][i] = 0.0f; }

  threadgroup float* st = tg_s + sg * 128u;

  // Pass 1: gate_proj
  {
    mg_sioq_load_a_tile32x32(act_i8_g, tg_a[0], row0, a.M, a.K, 0u, tid);
    mg_sioq_load_hsq4_w_tile64x32(wg_codes, wg_sub, tg_tab, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
    if (BLK128 && tid < 32u) tg_as_buf[tid] = (row0 + tid < a.M) ? act_sc_g[size_t(row0 + tid) * nb] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!BLK128) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
        HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint kt = 0u; kt < kt_total; ++kt) {
      const uint buf = kt & 1u, kb = kt >> 2u, sub = kt & 3u;
      if (kt + 1u < kt_total) {
        const uint kt_n = kt + 1u, buf_n = kt_n & 1u, kb_n = kt_n >> 2u, sub_n = kt_n & 3u;
        mg_sioq_load_a_tile32x32(act_i8_g, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
        mg_sioq_load_hsq4_w_tile64x32(wg_codes, wg_sub, tg_tab, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
        if (BLK128 && sub_n == 0u && tid < 32u) tg_as_buf[(kb_n & 1u) * 32u + tid] = (row0 + tid < a.M) ? act_sc_g[size_t(row0 + tid) * nb + kb_n] : 0.0f;
      }
      if (BLK128 && sub == 0u) {
        HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
          HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
      if (BLK128 && sub == 3u) {
        const uint ab_off = (kb & 1u) * 32u;
        HINT_UNROLL for (uint r = 0u; r < 2u; ++r) {
          HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch) {
            simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
            simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            HINT_UNROLL for (uint i = 0u; i < 4u; ++i) {
              const uint idx = lane + i * 32u;
              g_val[r][ch][i] += st[idx] * tg_as_buf[ab_off + tm + r * 8u + (idx >> 4u)];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!BLK128) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch) {
          simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
          simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          HINT_UNROLL for (uint i = 0u; i < 4u; ++i) {
            const uint idx = lane + i * 32u;
            const uint rr = row0 + tm + r * 8u + (idx >> 4u);
            if (rr < a.M) g_val[r][ch][i] = st[idx] * act_sc_g[rr];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: up_proj
  {
    mg_sioq_load_a_tile32x32(act_i8_u, tg_a[0], row0, a.M, a.K, 0u, tid);
    mg_sioq_load_hsq4_w_tile64x32(wu_codes, wu_sub, tg_tab, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
    if (BLK128 && tid < 32u) tg_as_buf[tid] = (row0 + tid < a.M) ? act_sc_u[size_t(row0 + tid) * nb] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!BLK128) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
        HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint kt = 0u; kt < kt_total; ++kt) {
      const uint buf = kt & 1u, kb = kt >> 2u, sub = kt & 3u;
      if (kt + 1u < kt_total) {
        const uint kt_n = kt + 1u, buf_n = kt_n & 1u, kb_n = kt_n >> 2u, sub_n = kt_n & 3u;
        mg_sioq_load_a_tile32x32(act_i8_u, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
        mg_sioq_load_hsq4_w_tile64x32(wu_codes, wu_sub, tg_tab, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
        if (BLK128 && sub_n == 0u && tid < 32u) tg_as_buf[(kb_n & 1u) * 32u + tid] = (row0 + tid < a.M) ? act_sc_u[size_t(row0 + tid) * nb + kb_n] : 0.0f;
      }
      if (BLK128 && sub == 0u) {
        HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
          HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
      if (BLK128 && sub == 3u) {
        const uint ab_off = (kb & 1u) * 32u;
        HINT_UNROLL for (uint r = 0u; r < 2u; ++r) {
          HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch) {
            simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
            simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            HINT_UNROLL for (uint i = 0u; i < 4u; ++i) {
              const uint idx = lane + i * 32u;
              u_val[r][ch][i] += st[idx] * tg_as_buf[ab_off + tm + r * 8u + (idx >> 4u)];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!BLK128) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch) {
          simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
          simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          HINT_UNROLL for (uint i = 0u; i < 4u; ++i) {
            const uint idx = lane + i * 32u;
            const uint rr = row0 + tm + r * 8u + (idx >> 4u);
            if (rr < a.M) u_val[r][ch][i] = st[idx] * act_sc_u[rr];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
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
          const float gv = float(bfloat(g_val[r][ch][i] * float(wg_super[cc])));
          const float uv = float(bfloat(u_val[r][ch][i] * float(wu_super[cc])));
          out_act[size_t(rr) * a.y_stride + cc] = bfloat((gv * (1.0f / (1.0f + precise::exp(-gv)))) * uv);
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_prefill_rot_simd(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_scales [[buffer(1)]],
    const device uint8_t*        wg_codes   [[buffer(2)]],
    const device uint8_t*        wg_scales  [[buffer(3)]],
    const device uint8_t*        wu_codes   [[buffer(4)]],
    const device uint8_t*        wu_scales  [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32], tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32], tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[1];
  mg_sioq_hsq4_g16_gu_swiglu_prefill_simd_impl<false>(
      act_i8, act_scales, wg_codes, wg_scales, wu_codes, wu_scales, out_act, a,
      tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_prefill_blk128_simd(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_scales [[buffer(1)]],
    const device uint8_t*        wg_codes   [[buffer(2)]],
    const device uint8_t*        wg_scales  [[buffer(3)]],
    const device uint8_t*        wu_codes   [[buffer(4)]],
    const device uint8_t*        wu_scales  [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32], tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32], tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[2 * 32];
  mg_sioq_hsq4_g16_gu_swiglu_prefill_simd_impl<true>(
      act_i8, act_scales, wg_codes, wg_scales, wu_codes, wu_scales, out_act, a,
      tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}
