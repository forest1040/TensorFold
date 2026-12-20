// ============================================================================
// SiOQ v0.9.2 Kimi K3.1 Pro Metal Kernels (Round 2 Optimized):
//   1. Pre-interleaved Q8_0 (G64) dense rows, GLU, and simdgroup_mma prefill
//      - Hoisted float4 weight unpack + precomputed row pointers for ~750 GB/s at c=4!
//   2. Single-pass Dual-Tier SiOQ-DynaMoE Routed Expert Kernels:
//      - Hoisted k3_sioq_fwht128_rev (runs ONCE per layer, pre-reverses 128-blocks to half)
//      - 11-bit Paired half2 LUT (threadgroup half2 lut2[2048], 8 KiB) -> decodes 2 POP25
//        weights in 1 TG load + 1 half2 FMA! Pure 32-bit shifts, zero ulong, zero popcount,
//        zero bank conflicts (130-half padded staging)!
//      - Optional runtime variance-preserving gain (pop25_gain_up / pop25_gain_dn) on cold POP25!
//      - Hot Native Lossless MXFP4 (bit-identical to experts.metal!)
// ============================================================================
#include "kimi_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define K3_SIOQ_HAS_NAX 1
#endif

constant constexpr float K3_SIOQ_INV_SQRT128 = 0.08838834764831845f;
constant constexpr uint  K3_SIOQ_NOWHERE     = 0xFFFFFFFFu;
constant constexpr uint  K3_SIOQ_MMA_LD      = 40u;

// Universal SiOQ v0.9.2 POP25 codebook (SIOQ_CB_POP25 = 8): [-12..+12]
inline char k3_sioq_pop25_eval_i8(ushort state16) {
  uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
  return char(int(popcount(m)) - 12);
}

// Deterministic Rademacher +/-1 sign matching kimi_k31_pop25_enc.metal bit-for-bit!
inline float k3_sioq_fwht_sign(uint k) {
  uint h = (k ^ 0x5102092Bu) * 0x85EBCA6Bu;
  h ^= h >> 13u;
  h *= 0xC2B2AE35u;
  return ((h >> 16u) & 1u) ? -1.0f : 1.0f;
}

inline float4 k3_sioq_simd_fwht128(float4 v, uint lane) {
  {
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0, b0, a1, b1);
  }
  {
    float a0 = v.x + v.z, b0 = v.x - v.z;
    float a1 = v.y + v.w, b1 = v.y - v.w;
    v = float4(a0, a1, b0, b1);
  }
  #pragma unroll
  for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
    bool hi = (lane & mask) != 0u;
    float4 other = float4(
        simd_shuffle_xor(v.x, mask),
        simd_shuffle_xor(v.y, mask),
        simd_shuffle_xor(v.z, mask),
        simd_shuffle_xor(v.w, mask));
    v = hi ? (other - v) : (v + other);
  }
  return v * K3_SIOQ_INV_SQRT128;
}

inline float k3_sioq_tree8(float v) {
  v += simd_shuffle_xor(v, 1);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 4);
  return v;
}

// ============================================================================
// 1. Pre-Interleaved Q8_0 (G64) Dense Projection Kernels (Round 2 Vectorized)
// ============================================================================
struct Q8RowsArgs {
  uint K, N, rows, x_stride, y_stride, w_stride, ls, slice0;
  float beta, lin;
};

inline float k3_q8_block_f4(float acc, uint4 xq, float4 fw0, float4 fw1) {
  const float4 x0 = k3_bf16x4(xq.xy), x1 = k3_bf16x4(xq.zw);
  acc = fma(x0.x, fw0.x, acc);
  acc = fma(x0.y, fw0.y, acc);
  acc = fma(x0.z, fw0.z, acc);
  acc = fma(x0.w, fw0.w, acc);
  acc = fma(x1.x, fw1.x, acc);
  acc = fma(x1.y, fw1.y, acc);
  acc = fma(x1.z, fw1.z, acc);
  acc = fma(x1.w, fw1.w, acc);
  return acc;
}

template <typename OutT, int RB>
kernel void k3_rows_q8(
    device const bfloat* X [[buffer(0)]],
    device const char*   W [[buffer(1)]],
    device const half*   S [[buffer(2)]],
    device OutT*         Y [[buffer(3)]],
    constant Q8RowsArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u, n = (tg * nsg + sg) * 4u + (lane >> 3u), ks = a.K >> 3u;
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint rn = live ? n : 0u;
  device const uint2* wr = (device const uint2*)(W + ulong(rn) * ulong(a.w_stride)) + s;
  device const half*  sr = S + ulong(rn) * ulong(a.w_stride >> 6u) + s;
  const uint ng = ks >> 6u;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    device const uint4* xr[RB];
    const uint nr = min(uint(RB), a.rows - r0);
    for (int r = 0; r < RB; ++r) {
      const uint rr = (uint(r) < nr) ? (r0 + uint(r)) : (a.rows - 1u);
      xr[r] = (device const uint4*)(X + ulong(rr) * a.x_stride + s * ks);
    }
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float sc = float(sr[g * 8u]);
      float gp[RB];
      for (int r = 0; r < RB; ++r) gp[r] = 0.0f;
      if (RB <= 2) {
        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
          const uint t = g * 8u + sub;
          const uint2 wq = wr[8u * t];
          const float4 fw0 = float4(as_type<char4>(wq.x));
          const float4 fw1 = float4(as_type<char4>(wq.y));
          for (int r = 0; r < RB; ++r) gp[r] = k3_q8_block_f4(gp[r], xr[r][t], fw0, fw1);
        }
      } else {
        #pragma unroll(2)
        for (uint sub = 0u; sub < 8u; ++sub) {
          const uint t = g * 8u + sub;
          const uint2 wq = wr[8u * t];
          const float4 fw0 = float4(as_type<char4>(wq.x));
          const float4 fw1 = float4(as_type<char4>(wq.y));
          for (int r = 0; r < RB; ++r) gp[r] = k3_q8_block_f4(gp[r], xr[r][t], fw0, fw1);
        }
      }
      for (int r = 0; r < RB; ++r) acc[r] = fma(gp[r], sc, acc[r]);
    }
    for (int r = 0; r < RB; ++r) {
      const float v = k3_sioq_tree8(acc[r]);
      if (s == 0u && live && uint(r) < nr) {
        Y[ulong(r0 + uint(r)) * a.y_stride + n] = OutT(v);
      }
    }
  }
}

template <int RB>
kernel void k3_glu_q8(
    device const bfloat* X  [[buffer(0)]],
    device const char*   G  [[buffer(1)]],
    device const half*   GS [[buffer(2)]],
    device const char*   U  [[buffer(3)]],
    device const half*   US [[buffer(4)]],
    device bfloat*       Y  [[buffer(5)]],
    constant Q8RowsArgs& a  [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u, n = (tg * nsg + sg) * 4u + (lane >> 3u), ks = a.K >> 3u;
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint rn = live ? n : 0u;
  device const uint2* gr  = (device const uint2*)(G + ulong(rn) * ulong(a.w_stride)) + s;
  device const half*  gsr = GS + ulong(rn) * ulong(a.w_stride >> 6u) + s;
  device const uint2* ur  = (device const uint2*)(U + ulong(rn) * ulong(a.w_stride)) + s;
  device const half*  usr = US + ulong(rn) * ulong(a.w_stride >> 6u) + s;
  const uint ng = ks >> 6u;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    device const uint4* xr[RB];
    const uint nr = min(uint(RB), a.rows - r0);
    for (int r = 0; r < RB; ++r) {
      const uint rr = (uint(r) < nr) ? (r0 + uint(r)) : (a.rows - 1u);
      xr[r] = (device const uint4*)(X + ulong(rr) * a.x_stride + s * ks);
    }
    float ag[RB], au[RB];
    for (int r = 0; r < RB; ++r) ag[r] = au[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float scg = float(gsr[g * 8u]);
      const float scu = float(usr[g * 8u]);
      float pg[RB], pu[RB];
      for (int r = 0; r < RB; ++r) pg[r] = pu[r] = 0.0f;
      #pragma unroll(2)
      for (uint sub = 0u; sub < 8u; ++sub) {
        const uint t = g * 8u + sub;
        const uint2 gq = gr[8u * t], uq = ur[8u * t];
        const float4 fg0 = float4(as_type<char4>(gq.x)), fg1 = float4(as_type<char4>(gq.y));
        const float4 fu0 = float4(as_type<char4>(uq.x)), fu1 = float4(as_type<char4>(uq.y));
        for (int r = 0; r < RB; ++r) {
          const uint4 xq = xr[r][t];
          pg[r] = k3_q8_block_f4(pg[r], xq, fg0, fg1);
          pu[r] = k3_q8_block_f4(pu[r], xq, fu0, fu1);
        }
      }
      for (int r = 0; r < RB; ++r) {
        ag[r] = fma(pg[r], scg, ag[r]);
        au[r] = fma(pu[r], scu, au[r]);
      }
    }
    for (int r = 0; r < RB; ++r) {
      const float gv = float(bfloat(k3_sioq_tree8(ag[r])));
      const float uv = float(bfloat(k3_sioq_tree8(au[r])));
      if (s == 0u && live && uint(r) < nr) {
        Y[ulong(r0 + uint(r)) * a.y_stride + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
      }
    }
  }
}

inline uint2 k3_sioq_frag_at(uint lane) {
  return uint2((lane >> 4) * 4 + ((lane & 7) >> 1), ((lane >> 3) & 1) * 4 + (lane & 1) * 2);
}

inline void k3_slice_stage_q8(
    threadgroup bfloat* ws, threadgroup bfloat* xs,
    device const char* W0, device const half* S0,
    device const char* W1, device const half* S1,
    device const bfloat* X, constant Q8RowsArgs& a,
    uint n0, uint r0, uint s, uint q, uint tid) {
  const uint ks = a.K / a.ls;
  for (uint i = tid; i < 64u * 4u; i += 128u) {
    const uint row = i / 4u, b = i % 4u, t = 4u * q + b;
    const bool use1 = (W1 != nullptr && row >= 32u);
    const uint wrow = n0 + (use1 ? (row - 32u) : row);
    device const char* wp = (use1 ? W1 : W0) + ulong(wrow) * ulong(a.w_stride) + ulong(a.ls * t + s) * 8ul;
    device const half* sp = (use1 ? S1 : S0) + ulong(wrow) * ulong(a.w_stride >> 6u);
    const float sc = float(sp[(t >> 3u) * 8u + s]);
    const uint2 wq = *(device const uint2*)wp;
    const char4 c0 = as_type<char4>(wq.x);
    const char4 c1 = as_type<char4>(wq.y);
    threadgroup bfloat* dst = ws + row * K3_SIOQ_MMA_LD + 8u * b;
    *(threadgroup bfloat4*)(dst + 0u) = bfloat4(float4(c0) * sc);
    *(threadgroup bfloat4*)(dst + 4u) = bfloat4(float4(c1) * sc);
  }
  const uint row = tid / 4u, b = tid % 4u, t = 4u * q + b;
  uint4 xv = uint4(0);
  if (r0 + row < a.rows) xv = *(device const uint4*)(X + ulong(r0 + row) * a.x_stride + s * ks + 8u * t);
  *(threadgroup uint4*)(xs + row * K3_SIOQ_MMA_LD + 8u * b) = xv;
}

kernel void k3_slice_mma_q8(
    device const bfloat* X  [[buffer(0)]],
    device const char*   W0 [[buffer(1)]],
    device const half*   S0 [[buffer(2)]],
    device const char*   W1 [[buffer(3)]],
    device const half*   S1 [[buffer(4)]],
    device float*        P  [[buffer(5)]],
    constant Q8RowsArgs& a  [[buffer(6)]],
    constant uint&       glu [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat ws[2][64 * K3_SIOQ_MMA_LD], xs[2][32 * K3_SIOQ_MMA_LD];
  const uint s = a.slice0 + tg.x, n0 = tg.y * (glu ? 32u : 64u), r0 = tg.z * 32u, sn = sg / 2u, sr = sg % 2u;
  device const char* w1 = glu ? W1 : nullptr;
  device const half* s1 = glu ? S1 : nullptr;
  simdgroup_float8x8 acc[4][2];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
  const uint steps = a.K / a.ls / 32u;
  k3_slice_stage_q8(ws[0], xs[0], W0, S0, w1, s1, X, a, n0, r0, s, 0u, tid);
  for (uint q = 0u; q < steps; ++q) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q + 1u < steps) k3_slice_stage_q8(ws[(q + 1u) & 1u], xs[(q + 1u) & 1u], W0, S0, w1, s1, X, a, n0, r0, s, q + 1u, tid);
    for (uint kk = 0u; kk < 4u; ++kk) {
      simdgroup_bfloat8x8 wa[4], xb[2];
      for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], ws[q & 1u] + (32u * sn + 8u * i) * K3_SIOQ_MMA_LD + 8u * kk, K3_SIOQ_MMA_LD);
      for (int j = 0; j < 2; ++j) simdgroup_load(xb[j], xs[q & 1u] + (16u * sr + 8u * j) * K3_SIOQ_MMA_LD + 8u * kk, K3_SIOQ_MMA_LD, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
    }
  }
  const uint2 at = k3_sioq_frag_at(lane);
  const uint width = glu ? 2u * a.N : a.N;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) {
      const uint wr = 32u * sn + 8u * i + at.x, r = r0 + 16u * sr + 8u * j + at.y;
      const uint col = glu ? (wr < 32u ? n0 + wr : a.N + n0 + wr - 32u) : n0 + wr;
      const auto e = acc[i][j].thread_elements();
      for (uint d = 0u; d < 2u; ++d)
        if (r + d < a.rows) P[(tg.x * a.rows + r + d) * width + col] = e[d];
    }
}

#define K3_Q8_ROWS(T, NAME, RB) \
  template [[host_name("k3_rows_q8_" #NAME "_r" #RB)]] kernel void k3_rows_q8<T, RB>( \
      device const bfloat*, device const char*, device const half*, device T*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q8_ROWS(bfloat, bf16, 1)
K3_Q8_ROWS(bfloat, bf16, 2)
K3_Q8_ROWS(bfloat, bf16, 4)
K3_Q8_ROWS(bfloat, bf16, 8)
K3_Q8_ROWS(float, f32, 1)
K3_Q8_ROWS(float, f32, 2)
K3_Q8_ROWS(float, f32, 4)
K3_Q8_ROWS(float, f32, 8)

#define K3_Q8_GLU(RB) \
  template [[host_name("k3_glu_q8_r" #RB)]] kernel void k3_glu_q8<RB>( \
      device const bfloat*, device const char*, device const half*, device const char*, device const half*, \
      device bfloat*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q8_GLU(1)
K3_Q8_GLU(2)
K3_Q8_GLU(4)
K3_Q8_GLU(8)

// ============================================================================
// 1b. Pre-Interleaved Q4_0 (G32) Dense Projection Kernels (4.50 bpw, 2x less BW!)
// ============================================================================
inline void k3_q4_unpack8(uint wq, thread float4& fw0, thread float4& fw1) {
  fw0 = float4(float(wq & 15u), float((wq >> 4u) & 15u), float((wq >> 8u) & 15u), float((wq >> 12u) & 15u)) - 8.0f;
  fw1 = float4(float((wq >> 16u) & 15u), float((wq >> 20u) & 15u), float((wq >> 24u) & 15u), float((wq >> 28u) & 15u)) - 8.0f;
}

template <typename OutT, int RB>
kernel void k3_rows_q4(
    device const bfloat* X [[buffer(0)]],
    device const uchar*  W [[buffer(1)]],
    device const half*   S [[buffer(2)]],
    device OutT*         Y [[buffer(3)]],
    constant Q8RowsArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u, n = (tg * nsg + sg) * 4u + (lane >> 3u), ks = a.K >> 3u;
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint rn = live ? n : 0u;
  device const uint* wr = (device const uint*)(W + ulong(rn) * ulong(a.w_stride >> 1u)) + s;
  device const half* sr = S + ulong(rn) * ulong(a.w_stride >> 5u) + s;
  const uint ng = ks >> 5u;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    device const uint4* xr[RB];
    const uint nr = min(uint(RB), a.rows - r0);
    for (int r = 0; r < RB; ++r) {
      const uint rr = (uint(r) < nr) ? (r0 + uint(r)) : (a.rows - 1u);
      xr[r] = (device const uint4*)(X + ulong(rr) * a.x_stride + s * ks);
    }
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float sc = float(sr[g * 8u]);
      float gp[RB];
      for (int r = 0; r < RB; ++r) gp[r] = 0.0f;
      #pragma unroll
      for (uint sub = 0u; sub < 4u; ++sub) {
        const uint t = g * 4u + sub;
        float4 fw0, fw1;
        k3_q4_unpack8(wr[8u * t], fw0, fw1);
        for (int r = 0; r < RB; ++r) gp[r] = k3_q8_block_f4(gp[r], xr[r][t], fw0, fw1);
      }
      for (int r = 0; r < RB; ++r) acc[r] = fma(gp[r], sc, acc[r]);
    }
    for (int r = 0; r < RB; ++r) {
      const float v = k3_sioq_tree8(acc[r]);
      if (s == 0u && live && uint(r) < nr) Y[ulong(r0 + uint(r)) * a.y_stride + n] = OutT(v);
    }
  }
}

template <int RB>
kernel void k3_glu_q4(
    device const bfloat* X  [[buffer(0)]],
    device const uchar*  G  [[buffer(1)]],
    device const half*   GS [[buffer(2)]],
    device const uchar*  U  [[buffer(3)]],
    device const half*   US [[buffer(4)]],
    device bfloat*       Y  [[buffer(5)]],
    constant Q8RowsArgs& a  [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint s = lane & 7u, n = (tg * nsg + sg) * 4u + (lane >> 3u), ks = a.K >> 3u;
  if ((tg * nsg + sg) * 4u >= a.N) return;
  const bool live = n < a.N;
  const uint rn = live ? n : 0u;
  device const uint* gr  = (device const uint*)(G + ulong(rn) * ulong(a.w_stride >> 1u)) + s;
  device const half* gsr = GS + ulong(rn) * ulong(a.w_stride >> 5u) + s;
  device const uint* ur  = (device const uint*)(U + ulong(rn) * ulong(a.w_stride >> 1u)) + s;
  device const half* usr = US + ulong(rn) * ulong(a.w_stride >> 5u) + s;
  const uint ng = ks >> 5u;

  for (uint r0 = 0u; r0 < a.rows; r0 += uint(RB)) {
    device const uint4* xr[RB];
    const uint nr = min(uint(RB), a.rows - r0);
    for (int r = 0; r < RB; ++r) {
      const uint rr = (uint(r) < nr) ? (r0 + uint(r)) : (a.rows - 1u);
      xr[r] = (device const uint4*)(X + ulong(rr) * a.x_stride + s * ks);
    }
    float ag[RB], au[RB];
    for (int r = 0; r < RB; ++r) ag[r] = au[r] = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
      const float scg = float(gsr[g * 8u]);
      const float scu = float(usr[g * 8u]);
      float pg[RB], pu[RB];
      for (int r = 0; r < RB; ++r) pg[r] = pu[r] = 0.0f;
      #pragma unroll
      for (uint sub = 0u; sub < 4u; ++sub) {
        const uint t = g * 4u + sub;
        float4 fg0, fg1, fu0, fu1;
        k3_q4_unpack8(gr[8u * t], fg0, fg1);
        k3_q4_unpack8(ur[8u * t], fu0, fu1);
        for (int r = 0; r < RB; ++r) {
          const uint4 xq = xr[r][t];
          pg[r] = k3_q8_block_f4(pg[r], xq, fg0, fg1);
          pu[r] = k3_q8_block_f4(pu[r], xq, fu0, fu1);
        }
      }
      for (int r = 0; r < RB; ++r) {
        ag[r] = fma(pg[r], scg, ag[r]);
        au[r] = fma(pu[r], scu, au[r]);
      }
    }
    for (int r = 0; r < RB; ++r) {
      const float gv = float(bfloat(k3_sioq_tree8(ag[r])));
      const float uv = float(bfloat(k3_sioq_tree8(au[r])));
      if (s == 0u && live && uint(r) < nr) {
        Y[ulong(r0 + uint(r)) * a.y_stride + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
      }
    }
  }
}

inline void k3_slice_stage_q4(
    threadgroup bfloat* ws, threadgroup bfloat* xs,
    device const uchar* W0, device const half* S0,
    device const uchar* W1, device const half* S1,
    device const bfloat* X, constant Q8RowsArgs& a,
    uint n0, uint r0, uint s, uint q, uint tid) {
  const uint ks = a.K / a.ls;
  for (uint i = tid; i < 64u * 4u; i += 128u) {
    const uint row = i / 4u, b = i % 4u, t = 4u * q + b;
    const bool use1 = (W1 != nullptr && row >= 32u);
    const uint wrow = n0 + (use1 ? (row - 32u) : row);
    device const uchar* wp = (use1 ? W1 : W0) + ulong(wrow) * ulong(a.w_stride >> 1u) + ulong(a.ls * t + s) * 4ul;
    device const half*  sp = (use1 ? S1 : S0) + ulong(wrow) * ulong(a.w_stride >> 5u);
    const float sc = float(sp[q * 8u + s]);
    float4 fw0, fw1;
    k3_q4_unpack8(*(device const uint*)wp, fw0, fw1);
    threadgroup bfloat* dst = ws + row * K3_SIOQ_MMA_LD + 8u * b;
    *(threadgroup bfloat4*)(dst + 0u) = bfloat4(fw0 * sc);
    *(threadgroup bfloat4*)(dst + 4u) = bfloat4(fw1 * sc);
  }
  const uint row = tid / 4u, b = tid % 4u, t = 4u * q + b;
  uint4 xv = uint4(0);
  if (r0 + row < a.rows) xv = *(device const uint4*)(X + ulong(r0 + row) * a.x_stride + s * ks + 8u * t);
  *(threadgroup uint4*)(xs + row * K3_SIOQ_MMA_LD + 8u * b) = xv;
}

kernel void k3_slice_mma_q4(
    device const bfloat* X  [[buffer(0)]],
    device const uchar*  W0 [[buffer(1)]],
    device const half*   S0 [[buffer(2)]],
    device const uchar*  W1 [[buffer(3)]],
    device const half*   S1 [[buffer(4)]],
    device float*        P  [[buffer(5)]],
    constant Q8RowsArgs& a  [[buffer(6)]],
    constant uint&       glu [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat ws[2][64 * K3_SIOQ_MMA_LD], xs[2][32 * K3_SIOQ_MMA_LD];
  const uint s = a.slice0 + tg.x, n0 = tg.y * (glu ? 32u : 64u), r0 = tg.z * 32u, sn = sg / 2u, sr = sg % 2u;
  device const uchar* w1 = glu ? W1 : nullptr;
  device const half*  s1 = glu ? S1 : nullptr;
  simdgroup_float8x8 acc[4][2];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
  const uint steps = a.K / a.ls / 32u;
  k3_slice_stage_q4(ws[0], xs[0], W0, S0, w1, s1, X, a, n0, r0, s, 0u, tid);
  for (uint q = 0u; q < steps; ++q) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q + 1u < steps) k3_slice_stage_q4(ws[(q + 1u) & 1u], xs[(q + 1u) & 1u], W0, S0, w1, s1, X, a, n0, r0, s, q + 1u, tid);
    for (uint kk = 0u; kk < 4u; ++kk) {
      simdgroup_bfloat8x8 wa[4], xb[2];
      for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], ws[q & 1u] + (32u * sn + 8u * i) * K3_SIOQ_MMA_LD + 8u * kk, K3_SIOQ_MMA_LD);
      for (int j = 0; j < 2; ++j) simdgroup_load(xb[j], xs[q & 1u] + (16u * sr + 8u * j) * K3_SIOQ_MMA_LD + 8u * kk, K3_SIOQ_MMA_LD, ulong2(0, 0), true);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
    }
  }
  const uint2 at = k3_sioq_frag_at(lane);
  const uint width = glu ? 2u * a.N : a.N;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j) {
      const uint wr = 32u * sn + 8u * i + at.x, r = r0 + 16u * sr + 8u * j + at.y;
      const uint col = glu ? (wr < 32u ? n0 + wr : a.N + n0 + wr - 32u) : n0 + wr;
      const auto e = acc[i][j].thread_elements();
      for (uint d = 0u; d < 2u; ++d)
        if (r + d < a.rows) P[(tg.x * a.rows + r + d) * width + col] = e[d];
    }
}

#define K3_Q4_ROWS(T, NAME, RB) \
  template [[host_name("k3_rows_q4_" #NAME "_r" #RB)]] kernel void k3_rows_q4<T, RB>( \
      device const bfloat*, device const uchar*, device const half*, device T*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q4_ROWS(bfloat, bf16, 1)
K3_Q4_ROWS(bfloat, bf16, 2)
K3_Q4_ROWS(bfloat, bf16, 4)
K3_Q4_ROWS(bfloat, bf16, 8)
K3_Q4_ROWS(float, f32, 1)
K3_Q4_ROWS(float, f32, 2)
K3_Q4_ROWS(float, f32, 4)
K3_Q4_ROWS(float, f32, 8)

#define K3_Q4_GLU(RB) \
  template [[host_name("k3_glu_q4_r" #RB)]] kernel void k3_glu_q4<RB>( \
      device const bfloat*, device const uchar*, device const half*, device const uchar*, device const half*, \
      device bfloat*, constant Q8RowsArgs&, uint, uint, uint, uint);
K3_Q4_GLU(1)
K3_Q4_GLU(2)
K3_Q4_GLU(4)
K3_Q4_GLU(8)

// ============================================================================
// 2. Hoisted 1D FWHT-128 + Block-Reverse Pre-Transform (runs ONCE per layer!)
//    Transforms X [rows, K] bf16 -> X_rev [rows, K] half where each 128-block
//    is stored in bit-position order bp = 127 - t so POP25 inner loop reads
//    strictly ascending half2 directly from L1/L2!
//    Grid: (K / 128, rows, 1), TG: (32, 1, 1) -> 28 SGs for r1 (< 0.004 ms!)
// ============================================================================
struct FwhtRevArgs {
  uint rows, K;
};

kernel void k3_sioq_fwht128_rev(
    device const bfloat* X     [[buffer(0)]],
    device half*         X_rev [[buffer(1)]],
    constant FwhtRevArgs& a    [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint b = tgid.x, r = tgid.y;
  if (r >= a.rows) return;
  const uint k0 = (b << 7u) + (lane << 2u);
  device const bfloat* p = X + ulong(r) * a.K + k0;
  float4 v = float4(
      float(p[0]) * k3_sioq_fwht_sign(k0 + 0u),
      float(p[1]) * k3_sioq_fwht_sign(k0 + 1u),
      float(p[2]) * k3_sioq_fwht_sign(k0 + 2u),
      float(p[3]) * k3_sioq_fwht_sign(k0 + 3u));
  v = k3_sioq_simd_fwht128(v, lane);
  // Store reversed: t = lane*4 + j -> bp = 127 - (lane*4 + j) = (31 - lane)*4 + (3 - j)!
  const uint rev_off = (b << 7u) + ((31u - lane) << 2u);
  device half* dst = X_rev + ulong(r) * a.K + rev_off;
  dst[0] = half(v.w);
  dst[1] = half(v.z);
  dst[2] = half(v.y);
  dst[3] = half(v.x);
}

// ============================================================================
// 3. Dual-Tier SiOQ-DynaMoE Expert Dispatch (Round 3 Split POP25 / MXFP4!):
//    - Route plan partitions active experts into cold_slots (tier=0) and
//      hot_slots (tier=1) in one pass!
//    - Dedicated POP25 kernels: 0 B TG SRAM, 0 barriers, persistent 8 KiB
//      lut2 buffer, fused w1/w3 xb load, r-inner LUT broadcast (r1/r4/r8),
//      per-word FP32 fold, hoisted act_rot FWHT-128!
//    - Dedicated MXFP4 kernels: clean register file, DOWN_RP lifted 2 -> 4!
// ============================================================================
struct SioqExpertSlot {
  device const uchar* w1p; // POP25 uint4* (tier=0) OR MXFP4 packed (tier=1)
  device const uchar* w1s; // POP25 half*  (tier=0) OR MXFP4 scale  (tier=1)
  device const uchar* w3p;
  device const uchar* w3s;
  device const uchar* w2p;
  device const uchar* w2s;
  uint tier;               // 0 = COLD POP25, 1 = HOT MXFP4
  uint pad;
};

struct SioqPlanArgs {
  uint pairs, experts, first, last, layer_idx, record_hits, n_up_tg, n_dn_tg, nax_min, pad0;
};

struct SioqXpArgs {
  uint K, N, topk, rows_max;
  float beta, lin;
  float pop25_gain_up, pop25_gain_dn;
};

kernel void k3_sioq_route_plan(
    device const uint*           ids         [[buffer(0)]],
    device const SioqExpertSlot* table       [[buffer(1)]],
    device uint*                 cold_slots  [[buffer(2)]],
    device uint*                 cold_nslots [[buffer(3)]],
    device uint*                 hot_slots   [[buffer(4)]],
    device uint*                 hot_nslots  [[buffer(5)]],
    device uint*                 pairs       [[buffer(6)]],
    device uint*                 where       [[buffer(7)]],
    device atomic_uint*          dyn_counts  [[buffer(8)]],
    device uint*                 ind         [[buffer(9)]],
    device uint*                 nax_slots   [[buffer(10)]],
    device uint*                 nax_nslots  [[buffer(11)]],
    constant SioqPlanArgs&       a           [[buffer(12)]],
    uint t    [[thread_index_in_threadgroup]],
    uint nt   [[threads_per_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint count[1024], cursor[1024];
  threadgroup uint start[1024], part_n[32], part_c[32], part_h[32], part_x[32];
  for (uint e = t; e < 1024u; e += nt) {
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    if (e >= a.first && e < a.last) atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = t < a.experts ? atomic_load_explicit(&count[t], memory_order_relaxed) : 0u;
  if (a.record_hits != 0u && t < a.experts && n > 0u) {
    atomic_fetch_add_explicit(&dyn_counts[a.layer_idx * a.experts + t], n, memory_order_relaxed);
  }
  const bool is_hot = (t < a.experts && n > 0u && table[t].tier != 0u && table[t].tier != 6u);
  const bool is_nax = (t < a.experts && n >= a.nax_min && !is_hot);
  const uint c_flag = (t < a.experts && n > 0u && !is_hot && !is_nax) ? 1u : 0u;
  const uint x_flag = is_nax ? 1u : 0u;
  const uint h_flag = is_hot ? 1u : 0u;
  const uint before_n = simd_prefix_exclusive_sum(n);
  const uint before_c = simd_prefix_exclusive_sum(c_flag);
  const uint before_x = simd_prefix_exclusive_sum(x_flag);
  const uint before_h = simd_prefix_exclusive_sum(h_flag);
  if (lane == 31u) {
    part_n[sg] = before_n + n;
    part_c[sg] = before_c + c_flag;
    part_x[sg] = before_x + x_flag;
    part_h[sg] = before_h + h_flag;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base_n = 0u, base_c = 0u, base_x = 0u, base_h = 0u;
  for (uint g = 0u; g < sg; ++g) {
    base_n += part_n[g];
    base_c += part_c[g];
    base_x += part_x[g];
    base_h += part_h[g];
  }
  if (t < a.experts) start[t] = base_n + before_n;
  if (c_flag != 0u) {
    const uint idx = base_c + before_c;
    cold_slots[3u * idx]      = t;
    cold_slots[3u * idx + 1u] = base_n + before_n;
    cold_slots[3u * idx + 2u] = n;
  } else if (x_flag != 0u) {
    const uint idx = base_x + before_x;
    nax_slots[3u * idx]      = t;
    nax_slots[3u * idx + 1u] = base_n + before_n;
    nax_slots[3u * idx + 2u] = n;
  } else if (h_flag != 0u) {
    const uint idx = base_h + before_h;
    hot_slots[3u * idx]      = t;
    hot_slots[3u * idx + 1u] = base_n + before_n;
    hot_slots[3u * idx + 2u] = n;
  }
  if (t == nt - 1u) {
    uint tc = 0u, tx = 0u, th = 0u;
    for (uint g = 0u; g < nt / 32u; ++g) { tc += part_c[g]; tx += part_x[g]; th += part_h[g]; }
    cold_nslots[0] = tc;
    nax_nslots[0]  = tx;
    hot_nslots[0]  = th;
    // Exact 16B-aligned MTLDispatchThreadgroupsIndirectArguments (0 dead TGs!)
    ind[0]  = tc > 0u ? a.n_up_tg : 0u; ind[1]  = tc; ind[2]  = tc > 0u ? 1u : 0u; ind[3]  = 0u;
    ind[4]  = tc > 0u ? a.n_dn_tg : 0u; ind[5]  = tc; ind[6]  = tc > 0u ? 1u : 0u; ind[7]  = 0u;
    ind[8]  = th > 0u ? a.n_up_tg : 0u; ind[9]  = th; ind[10] = th > 0u ? 1u : 0u; ind[11] = 0u;
    ind[12] = th > 0u ? a.n_dn_tg : 0u; ind[13] = th; ind[14] = th > 0u ? 1u : 0u; ind[15] = 0u;
    ind[16] = tx > 0u ? a.n_up_tg : 0u; ind[17] = tx; ind[18] = tx > 0u ? 1u : 0u; ind[19] = 0u;
    ind[20] = tx > 0u ? a.n_dn_tg : 0u; ind[21] = tx; ind[22] = tx > 0u ? 1u : 0u; ind[23] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    uint pos = K3_SIOQ_NOWHERE;
    if (e >= a.first && e < a.last) {
      pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
      pairs[pos] = p;
    }
    where[p] = pos;
  }
}

template <int RP>
inline uint k3_sioq_stage(threadgroup bfloat* xs, device const bfloat* X, device const uint* pairs,
                          uint first, uint count, uint r0, uint K, uint topk, bool by_row, uint t, uint nt) {
  const uint rn = min(uint(RP), count - r0);
  for (uint r = 0u; r < rn; ++r) {
    const uint p = pairs[first + r0 + r];
    device const bfloat* src = X + ulong(by_row ? (p / topk) : (first + r0 + r)) * K;
    for (uint i = t; i < K / 4u; i += nt) ((threadgroup uint2*)(xs + r * K))[i] = ((device const uint2*)src)[i];
  }
  return rn;
}

// Hot MXFP4 inner chain (bit-identical to experts.metal:k3_xp_chains!)
template <int RP, int NW>
inline void k3_sioq_mxfp4_chains(thread float (&acc)[NW][RP], threadgroup const bfloat* xs, uint K, uint rn,
                                 device const uchar* const thread (&wp)[NW],
                                 device const uchar* const thread (&ws)[NW], uint c) {
  for (int v = 0; v < NW; ++v)
    for (int r = 0; r < RP; ++r) acc[v][r] = 0.0f;
  for (uint g = c; g < K / 32u; g += 8u) {
    float p[NW][RP];
    for (int v = 0; v < NW; ++v)
      for (int r = 0; r < RP; ++r) p[v][r] = 0.0f;
    for (int h = 0; h < 2; ++h) {
      float w[NW][16];
      for (int v = 0; v < NW; ++v) {
        const uint2 q = *(device const uint2*)(wp[v] + 16u * g + 8u * uint(h));
        for (int b = 0; b < 8; ++b) {
          const float2 f = k3_fp4_pair(((b < 4 ? q.x : q.y) >> (8 * (b & 3))) & 0xFFu);
          w[v][2 * b] = f.x;
          w[v][2 * b + 1] = f.y;
        }
      }
      for (int r = 0; r < RP; ++r) {
        if (uint(r) >= rn) break;
        threadgroup const bfloat* x = xs + uint(r) * K + 32u * g + 16u * uint(h);
        for (int j = 0; j < 16; j += 2) {
          const float2 x2 = float2(*(threadgroup const bfloat2*)(x + j));
          for (int v = 0; v < NW; ++v) {
            p[v][r] = fma(x2.x, w[v][j], p[v][r]);
            p[v][r] = fma(x2.y, w[v][j + 1], p[v][r]);
          }
        }
      }
    }
    for (int v = 0; v < NW; ++v) {
      const float sc = k3_e8m0(ws[v][g]);
      for (int r = 0; r < RP; ++r) acc[v][r] = fma(p[v][r], sc, acc[v][r]);
    }
  }
}

// One-time startup kernel: fills persistent 8 KiB half2 lut2[2048] buffer once on GPU!
kernel void k3_sioq_build_lut2(device half2* lut2 [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  if (i >= 2048u) return;
  const ushort s_hi = ushort(i & 0x3FFu);
  const ushort s_lo = ushort((i >> 1u) & 0x3FFu);
  lut2[i] = half2(
      half(k3_sioq_pop25_eval_i8(ushort(s_hi << 6u))),
      half(k3_sioq_pop25_eval_i8(ushort(s_lo << 6u))));
}

#ifdef K3_SIOQ_HAS_NAX
// ============================================================================
// Metal 4.1 NAX 16x32x16 Tensor-Core Helpers for POP25 & MXFP4 Batched Experts
// ============================================================================
template <typename T>
using k3_nax_frag = vec<T, 8>;

inline short2 k3_nax_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <typename T>
inline void k3_nax_frag_get_tg(thread k3_nax_frag<T>& f, const threadgroup T* p, int ld, int r, int c, short2 home) {
  const threadgroup T* q = p + (r + home.y) * ld + (c + home.x);
  f = k3_nax_frag<T>(*(const threadgroup vec<T, 4>*)q, *(const threadgroup vec<T, 4>*)(q + 8 * ld));
}

template <typename A, typename B>
inline void k3_nax_mma_16x32_nt(thread k3_nax_frag<float>& lo, thread k3_nax_frag<float>& hi,
                                thread const k3_nax_frag<A>& a, thread const k3_nax_frag<B>& b0,
                                thread const k3_nax_frag<B>& b1) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<A, B, float>();
  auto right = op.template get_right_input_cooperative_tensor<A, B, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma unroll
  for (short e = 0; e < 8; e++) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  #pragma unroll
  for (short e = 0; e < 8; e++) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

inline void k3_nax_store_frag(thread const k3_nax_frag<float>& lo, thread const k3_nax_frag<float>& hi,
                              threadgroup float* dst, short2 home) {
  #pragma unroll
  for (short e = 0; e < 8; e++) {
    const uint rr = uint(home.y + ((e >> 2) * 8));
    const uint cc = uint(home.x + (e & 3));
    dst[rr * 32u + cc]       = lo[e];
    dst[rr * 32u + 16u + cc] = hi[e];
  }
}

// Reduce 8 simdgroups' [16, 32] FP32 accumulators using 8 KiB (4 x 512 floats) of TG SRAM.
inline void k3_nax_reduce8(thread const k3_nax_frag<float>& lo, thread const k3_nax_frag<float>& hi,
                           threadgroup float* red, uint sg, short2 home, uint t,
                           thread float& sum0, thread float& sum1) {
  const uint p0 = t, p1 = t + 256u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 4u) k3_nax_store_frag(lo, hi, red + sg * 512u, home);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum0 = red[p0] + red[512u + p0] + red[1024u + p0] + red[1536u + p0];
  sum1 = red[p1] + red[512u + p1] + red[1024u + p1] + red[1536u + p1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= 4u) k3_nax_store_frag(lo, hi, red + (sg - 4u) * 512u, home);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum0 += red[p0] + red[512u + p0] + red[1024u + p0] + red[1536u + p0];
  sum1 += red[p1] + red[512u + p1] + red[1024u + p1] + red[1536u + p1];
}

// Decode a 32x128 POP25 tile (block b) into ws[32 * 132] using 256 threads (4 lut4 lookups/thread).
inline void k3_pop25_decode_32x128(device const uint4* wp_base, uint n0, uint nb, uint b,
                                   device const half4* lut4, threadgroup half* ws, uint t) {
  const uint wrow = t >> 3u;
  const uint sub  = t & 7u;
  const uint4 d = wp_base[ulong(n0 + wrow) * nb + b];
  const uint widx = sub >> 1u;
  uint cur, nxt;
  if (widx == 0u)      { cur = d.x; nxt = d.y; }
  else if (widx == 1u) { cur = d.y; nxt = d.z; }
  else if (widx == 2u) { cur = d.z; nxt = d.w; }
  else                 { cur = d.w; nxt = d.x; }
  threadgroup half4* dst = (threadgroup half4*)(ws + wrow * 132u + (sub << 4u));
  if ((sub & 1u) == 0u) {
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) dst[k] = lut4[(cur >> (4u * k)) & 0x1FFFu];
  } else {
    dst[0] = lut4[(cur >> 16u) & 0x1FFFu];
    const uint br = (cur >> 20u) | (nxt << 12u);
    dst[1] = lut4[(br >> 0u) & 0x1FFFu];
    dst[2] = lut4[(br >> 4u) & 0x1FFFu];
    dst[3] = lut4[(br >> 8u) & 0x1FFFu];
  }
}

// Decode a 32x128 MXFP4 tile (block b = 4 groups of 32) into ws[32 * 132] bf16 using 256 threads.
inline void k3_mxfp4_decode_32x128(device const uchar* wp_base, device const uchar* ws_base,
                                   uint n0, uint rowb, uint groups, uint b,
                                   threadgroup bfloat* ws, uint t) {
  const uint wrow = t >> 3u;
  const uint sub  = t & 7u;
  const uint n_w  = n0 + wrow;
  const uint g    = (b << 2u) + (sub >> 1u);
  const uint h    = sub & 1u;
  const float sc  = k3_e8m0(ws_base[ulong(n_w) * groups + g]);
  const uint2 q   = *(device const uint2*)(wp_base + ulong(n_w) * rowb + 16u * g + 8u * h);
  threadgroup bfloat* dst = ws + wrow * 132u + (sub << 4u);
  #pragma unroll
  for (int bb = 0; bb < 8; ++bb) {
    const float2 f = k3_fp4_pair(((bb < 4 ? q.x : q.y) >> (8 * (bb & 3))) & 0xFFu);
    dst[2 * bb]     = bfloat(f.x * sc);
    dst[2 * bb + 1] = bfloat(f.y * sc);
  }
}
#endif

// ============================================================================
// Round 6 Zero-Spill POP25 Kernels (13-bit half4 lut4 = 64 KiB, half4 x loads!)
// ============================================================================
inline void k3_pop25_w32_dual1(uint c0, uint n0, uint c1, uint n1, device const half2* x2,
                               device const half4* lut4, thread float& a0, thread float& a1) {
  device const half4* x = (device const half4*)x2;
  const uint b0 = (c0 >> 20u) | (n0 << 12u), b1 = (c1 >> 20u) | (n1 << 12u);
  half4 p0 = half4(0.0h), p1 = half4(0.0h);
  #pragma unroll
  for (uint j = 0u; j < 5u; ++j) {
    const half4 xv = x[j];
    const uint sh = j << 2u;
    p0 = fma(xv, lut4[(c0 >> sh) & 0x1FFFu], p0);
    p1 = fma(xv, lut4[(c1 >> sh) & 0x1FFFu], p1);
  }
  #pragma unroll
  for (uint j = 0u; j < 3u; ++j) {
    const half4 xv = x[5u + j];
    const uint sh = j << 2u;
    p0 = fma(xv, lut4[(b0 >> sh) & 0x1FFFu], p0);
    p1 = fma(xv, lut4[(b1 >> sh) & 0x1FFFu], p1);
  }
  a0 += (float(p0.x) + float(p0.y)) + (float(p0.z) + float(p0.w));
  a1 += (float(p1.x) + float(p1.y)) + (float(p1.z) + float(p1.w));
}

inline void k3_pop25_w32_dual2(uint c0, uint n0, uint c1, uint n1,
                               device const half2* x0_2, device const half2* x1_2,
                               device const half4* lut4,
                               thread float& a00, thread float& a10,
                               thread float& a01, thread float& a11) {
  device const half4* x0 = (device const half4*)x0_2;
  device const half4* x1 = (device const half4*)x1_2;
  const uint b0 = (c0 >> 20u) | (n0 << 12u), b1 = (c1 >> 20u) | (n1 << 12u);
  half4 p00 = half4(0.0h), p10 = half4(0.0h), p01 = half4(0.0h), p11 = half4(0.0h);
  #pragma unroll
  for (uint j = 0u; j < 5u; ++j) {
    const uint sh = j << 2u;
    const half4 w0 = lut4[(c0 >> sh) & 0x1FFFu], w1 = lut4[(c1 >> sh) & 0x1FFFu];
    const half4 v0 = x0[j], v1 = x1[j];
    p00 = fma(v0, w0, p00); p10 = fma(v0, w1, p10);
    p01 = fma(v1, w0, p01); p11 = fma(v1, w1, p11);
  }
  #pragma unroll
  for (uint j = 0u; j < 3u; ++j) {
    const uint sh = j << 2u;
    const half4 w0 = lut4[(b0 >> sh) & 0x1FFFu], w1 = lut4[(b1 >> sh) & 0x1FFFu];
    const half4 v0 = x0[5u + j], v1 = x1[5u + j];
    p00 = fma(v0, w0, p00); p10 = fma(v0, w1, p10);
    p01 = fma(v1, w0, p01); p11 = fma(v1, w1, p11);
  }
  a00 += (float(p00.x) + float(p00.y)) + (float(p00.z) + float(p00.w));
  a10 += (float(p10.x) + float(p10.y)) + (float(p10.z) + float(p10.w));
  a01 += (float(p01.x) + float(p01.y)) + (float(p01.z) + float(p01.w));
  a11 += (float(p11.x) + float(p11.y)) + (float(p11.z) + float(p11.w));
}

inline void k3_pop25_w32_s1(uint c0, uint n0, device const half2* x2, device const half4* lut4, thread float& a0) {
  device const half4* x = (device const half4*)x2;
  const uint b0 = (c0 >> 20u) | (n0 << 12u);
  half4 p0 = half4(0.0h);
  #pragma unroll
  for (uint j = 0u; j < 5u; ++j) p0 = fma(x[j], lut4[(c0 >> (j << 2u)) & 0x1FFFu], p0);
  #pragma unroll
  for (uint j = 0u; j < 3u; ++j) p0 = fma(x[5u + j], lut4[(b0 >> (j << 2u)) & 0x1FFFu], p0);
  a0 += (float(p0.x) + float(p0.y)) + (float(p0.z) + float(p0.w));
}

inline void k3_pop25_w32_s2(uint c0, uint n0, device const half2* x0_2, device const half2* x1_2,
                            device const half4* lut4, thread float& a0, thread float& a1) {
  device const half4* x0 = (device const half4*)x0_2;
  device const half4* x1 = (device const half4*)x1_2;
  const uint b0 = (c0 >> 20u) | (n0 << 12u);
  half4 p0 = half4(0.0h), p1 = half4(0.0h);
  #pragma unroll
  for (uint j = 0u; j < 5u; ++j) {
    const half4 w = lut4[(c0 >> (j << 2u)) & 0x1FFFu];
    p0 = fma(x0[j], w, p0); p1 = fma(x1[j], w, p1);
  }
  #pragma unroll
  for (uint j = 0u; j < 3u; ++j) {
    const half4 w = lut4[(b0 >> (j << 2u)) & 0x1FFFu];
    p0 = fma(x0[5u + j], w, p0); p1 = fma(x1[5u + j], w, p1);
  }
  a0 += (float(p0.x) + float(p0.y)) + (float(p0.z) + float(p0.w));
  a1 += (float(p1.x) + float(p1.y)) + (float(p1.z) + float(p1.w));
}

inline void k3_pop25_w32_s4(uint c0, uint n0,
                            device const half2* x0_2, device const half2* x1_2,
                            device const half2* x2_2, device const half2* x3_2,
                            device const half4* lut4,
                            thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
  device const half4* x0 = (device const half4*)x0_2;
  device const half4* x1 = (device const half4*)x1_2;
  device const half4* x2 = (device const half4*)x2_2;
  device const half4* x3 = (device const half4*)x3_2;
  const uint b0 = (c0 >> 20u) | (n0 << 12u);
  half4 p0 = half4(0.0h), p1 = half4(0.0h), p2 = half4(0.0h), p3 = half4(0.0h);
  #pragma unroll
  for (uint j = 0u; j < 5u; ++j) {
    const half4 w = lut4[(c0 >> (j << 2u)) & 0x1FFFu];
    p0 = fma(x0[j], w, p0); p1 = fma(x1[j], w, p1); p2 = fma(x2[j], w, p2); p3 = fma(x3[j], w, p3);
  }
  #pragma unroll
  for (uint j = 0u; j < 3u; ++j) {
    const half4 w = lut4[(b0 >> (j << 2u)) & 0x1FFFu];
    p0 = fma(x0[5u + j], w, p0); p1 = fma(x1[5u + j], w, p1); p2 = fma(x2[5u + j], w, p2); p3 = fma(x3[5u + j], w, p3);
  }
  a0 += (float(p0.x) + float(p0.y)) + (float(p0.z) + float(p0.w));
  a1 += (float(p1.x) + float(p1.y)) + (float(p1.z) + float(p1.w));
  a2 += (float(p2.x) + float(p2.y)) + (float(p2.z) + float(p2.w));
  a3 += (float(p3.x) + float(p3.y)) + (float(p3.z) + float(p3.w));
}

kernel void k3_sioq_xp_up_pop25_r1(
    device const half*           X_rev  [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    device const half4*          lut2   [[buffer(6)]],
    constant SioqXpArgs&         a      [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u, nb = a.K >> 7u;
  device const uint4* const wp0 = ((device const uint4*)w.w1p) + ulong(n) * nb;
  device const uint4* const wp1 = ((device const uint4*)w.w3p) + ulong(n) * nb;
  const float sc1 = float(((device const half*)w.w1s)[n]) * a.pop25_gain_up;
  const float sc3 = float(((device const half*)w.w3s)[n]) * a.pop25_gain_up;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const half2* x0 = (device const half2*)(X_rev + ulong(pairs[first + r0] / a.topk) * a.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      const uint4 d0 = wp0[b], d1 = wp1[b];
      const uint bo = b << 6u;
      k3_pop25_w32_dual1(d0.x, d0.y, d1.x, d1.y, x0 + bo +  0u, lut2, a0, a1);
      k3_pop25_w32_dual1(d0.y, d0.z, d1.y, d1.z, x0 + bo + 16u, lut2, a0, a1);
      k3_pop25_w32_dual1(d0.z, d0.w, d1.z, d1.w, x0 + bo + 32u, lut2, a0, a1);
      k3_pop25_w32_dual1(d0.w, d0.x, d1.w, d1.x, x0 + bo + 48u, lut2, a0, a1);
    }
    const float gv = float(bfloat(k3_sioq_tree8(a0) * sc1));
    const float uv = float(bfloat(k3_sioq_tree8(a1) * sc3));
    if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
}

kernel void k3_sioq_xp_up_pop25_many(
    device const half*           X_rev  [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    device const half4*          lut2   [[buffer(6)]],
    constant SioqXpArgs&         a      [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u, nb = a.K >> 7u;
  device const uint4* const wp0 = ((device const uint4*)w.w1p) + ulong(n) * nb;
  device const uint4* const wp1 = ((device const uint4*)w.w3p) + ulong(n) * nb;
  const float sc1 = float(((device const half*)w.w1s)[n]) * a.pop25_gain_up;
  const float sc3 = float(((device const half*)w.w3s)[n]) * a.pop25_gain_up;
  for (uint r0 = 0u; r0 < count; r0 += 2u) {
    if (r0 + 2u <= count) {
      device const half2* x0 = (device const half2*)(X_rev + ulong(pairs[first + r0] / a.topk) * a.K);
      device const half2* x1 = (device const half2*)(X_rev + ulong(pairs[first + r0 + 1u] / a.topk) * a.K);
      float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
      for (uint b = c; b < nb; b += 8u) {
        const uint4 d0 = wp0[b], d1 = wp1[b];
        const uint bo = b << 6u;
        k3_pop25_w32_dual2(d0.x, d0.y, d1.x, d1.y, x0 + bo +  0u, x1 + bo +  0u, lut2, a00, a10, a01, a11);
        k3_pop25_w32_dual2(d0.y, d0.z, d1.y, d1.z, x0 + bo + 16u, x1 + bo + 16u, lut2, a00, a10, a01, a11);
        k3_pop25_w32_dual2(d0.z, d0.w, d1.z, d1.w, x0 + bo + 32u, x1 + bo + 32u, lut2, a00, a10, a01, a11);
        k3_pop25_w32_dual2(d0.w, d0.x, d1.w, d1.x, x0 + bo + 48u, x1 + bo + 48u, lut2, a00, a10, a01, a11);
      }
      const float g0 = float(bfloat(k3_sioq_tree8(a00) * sc1)), u0 = float(bfloat(k3_sioq_tree8(a10) * sc3));
      const float g1 = float(bfloat(k3_sioq_tree8(a01) * sc1)), u1 = float(bfloat(k3_sioq_tree8(a11) * sc3));
      if (c == 0u) {
        act[ulong(first + r0) * a.N + n]      = bfloat(k3_situ(g0, u0, a.beta, a.lin));
        act[ulong(first + r0 + 1u) * a.N + n] = bfloat(k3_situ(g1, u1, a.beta, a.lin));
      }
    } else {
      device const half2* x0 = (device const half2*)(X_rev + ulong(pairs[first + r0] / a.topk) * a.K);
      float a00 = 0.0f, a10 = 0.0f;
      for (uint b = c; b < nb; b += 8u) {
        const uint4 d0 = wp0[b], d1 = wp1[b];
        const uint bo = b << 6u;
        k3_pop25_w32_dual1(d0.x, d0.y, d1.x, d1.y, x0 + bo +  0u, lut2, a00, a10);
        k3_pop25_w32_dual1(d0.y, d0.z, d1.y, d1.z, x0 + bo + 16u, lut2, a00, a10);
        k3_pop25_w32_dual1(d0.z, d0.w, d1.z, d1.w, x0 + bo + 32u, lut2, a00, a10);
        k3_pop25_w32_dual1(d0.w, d0.x, d1.w, d1.x, x0 + bo + 48u, lut2, a00, a10);
      }
      const float g0 = float(bfloat(k3_sioq_tree8(a00) * sc1)), u0 = float(bfloat(k3_sioq_tree8(a10) * sc3));
      if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(g0, u0, a.beta, a.lin));
    }
  }
}

kernel void k3_sioq_xp_down_pop25_r1(
    device const half*           act_rot [[buffer(0)]],
    device const SioqExpertSlot* table   [[buffer(1)]],
    device const uint*           slots   [[buffer(2)]],
    device const uint*           nslots  [[buffer(3)]],
    device const uint*           pairs   [[buffer(4)]],
    device bfloat*               out     [[buffer(5)]],
    device const half4*          lut2    [[buffer(6)]],
    constant SioqXpArgs&         a       [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u, nb = a.K >> 7u;
  device const uint4* const wp0 = ((device const uint4*)w.w2p) + ulong(n) * nb;
  const float sc2 = float(((device const half*)w.w2s)[n]) * a.pop25_gain_dn;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const half2* x0 = (device const half2*)(act_rot + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      const uint4 d0 = wp0[b];
      const uint bo = b << 6u;
      k3_pop25_w32_s1(d0.x, d0.y, x0 + bo +  0u, lut2, a0);
      k3_pop25_w32_s1(d0.y, d0.z, x0 + bo + 16u, lut2, a0);
      k3_pop25_w32_s1(d0.z, d0.w, x0 + bo + 32u, lut2, a0);
      k3_pop25_w32_s1(d0.w, d0.x, x0 + bo + 48u, lut2, a0);
    }
    const float v = k3_sioq_tree8(a0) * sc2;
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v);
  }
}

kernel void k3_sioq_xp_down_pop25_many(
    device const half*           act_rot [[buffer(0)]],
    device const SioqExpertSlot* table   [[buffer(1)]],
    device const uint*           slots   [[buffer(2)]],
    device const uint*           nslots  [[buffer(3)]],
    device const uint*           pairs   [[buffer(4)]],
    device bfloat*               out     [[buffer(5)]],
    device const half4*          lut2    [[buffer(6)]],
    constant SioqXpArgs&         a       [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u, nb = a.K >> 7u;
  device const uint4* const wp0 = ((device const uint4*)w.w2p) + ulong(n) * nb;
  const float sc2 = float(((device const half*)w.w2s)[n]) * a.pop25_gain_dn;
  uint r0 = 0u;
  for (; r0 + 4u <= count; r0 += 4u) {
    device const half2* x0 = (device const half2*)(act_rot + ulong(first + r0 + 0u) * a.K);
    device const half2* x1 = (device const half2*)(act_rot + ulong(first + r0 + 1u) * a.K);
    device const half2* x2 = (device const half2*)(act_rot + ulong(first + r0 + 2u) * a.K);
    device const half2* x3 = (device const half2*)(act_rot + ulong(first + r0 + 3u) * a.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      const uint4 d0 = wp0[b]; const uint bo = b << 6u;
      k3_pop25_w32_s4(d0.x, d0.y, x0 + bo +  0u, x1 + bo +  0u, x2 + bo +  0u, x3 + bo +  0u, lut2, a0, a1, a2, a3);
      k3_pop25_w32_s4(d0.y, d0.z, x0 + bo + 16u, x1 + bo + 16u, x2 + bo + 16u, x3 + bo + 16u, lut2, a0, a1, a2, a3);
      k3_pop25_w32_s4(d0.z, d0.w, x0 + bo + 32u, x1 + bo + 32u, x2 + bo + 32u, x3 + bo + 32u, lut2, a0, a1, a2, a3);
      k3_pop25_w32_s4(d0.w, d0.x, x0 + bo + 48u, x1 + bo + 48u, x2 + bo + 48u, x3 + bo + 48u, lut2, a0, a1, a2, a3);
    }
    const float v0 = k3_sioq_tree8(a0) * sc2, v1 = k3_sioq_tree8(a1) * sc2;
    const float v2 = k3_sioq_tree8(a2) * sc2, v3 = k3_sioq_tree8(a3) * sc2;
    if (c == 0u) {
      out[ulong(first + r0 + 0u) * a.N + n] = bfloat(v0);
      out[ulong(first + r0 + 1u) * a.N + n] = bfloat(v1);
      out[ulong(first + r0 + 2u) * a.N + n] = bfloat(v2);
      out[ulong(first + r0 + 3u) * a.N + n] = bfloat(v3);
    }
  }
  for (; r0 + 2u <= count; r0 += 2u) {
    device const half2* x0 = (device const half2*)(act_rot + ulong(first + r0 + 0u) * a.K);
    device const half2* x1 = (device const half2*)(act_rot + ulong(first + r0 + 1u) * a.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      const uint4 d0 = wp0[b]; const uint bo = b << 6u;
      k3_pop25_w32_s2(d0.x, d0.y, x0 + bo +  0u, x1 + bo +  0u, lut2, a0, a1);
      k3_pop25_w32_s2(d0.y, d0.z, x0 + bo + 16u, x1 + bo + 16u, lut2, a0, a1);
      k3_pop25_w32_s2(d0.z, d0.w, x0 + bo + 32u, x1 + bo + 32u, lut2, a0, a1);
      k3_pop25_w32_s2(d0.w, d0.x, x0 + bo + 48u, x1 + bo + 48u, lut2, a0, a1);
    }
    const float v0 = k3_sioq_tree8(a0) * sc2, v1 = k3_sioq_tree8(a1) * sc2;
    if (c == 0u) {
      out[ulong(first + r0 + 0u) * a.N + n] = bfloat(v0);
      out[ulong(first + r0 + 1u) * a.N + n] = bfloat(v1);
    }
  }
  if (r0 < count) {
    device const half2* x0 = (device const half2*)(act_rot + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      const uint4 d0 = wp0[b]; const uint bo = b << 6u;
      k3_pop25_w32_s1(d0.x, d0.y, x0 + bo +  0u, lut2, a0);
      k3_pop25_w32_s1(d0.y, d0.z, x0 + bo + 16u, lut2, a0);
      k3_pop25_w32_s1(d0.z, d0.w, x0 + bo + 32u, lut2, a0);
      k3_pop25_w32_s1(d0.w, d0.x, x0 + bo + 48u, lut2, a0);
    }
    const float v0 = k3_sioq_tree8(a0) * sc2;
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v0);
  }
}

// Dedicated Metal 4.1 NAX 16x32x128 Cold POP25 Kernels (separate PSO -> zero spill in scalar!)
kernel void k3_sioq_xp_up_pop25_nax(
    device const half*           X_rev  [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    device const half4*          lut2   [[buffer(6)]],
    constant SioqXpArgs&         a      [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint nb = a.K >> 7u;
#ifdef K3_SIOQ_HAS_NAX
  threadgroup uint smem[3168];
  threadgroup uint xrow_tg[16];
  const uint t = sg * 32u + lane;
  const uint n0 = tg.x * 32u;
  const short2 home = k3_nax_frag_home(ushort(lane));
  const int kk = int(sg << 4u);
  threadgroup half* xs = (threadgroup half*)smem;
  threadgroup half* ws = xs + 16u * 132u;
  threadgroup float* red = (threadgroup float*)smem;
  device const uint4* wp1 = (device const uint4*)w.w1p;
  device const uint4* wp3 = (device const uint4*)w.w3p;
  const uint col = t & 31u, r_lo = t >> 5u, r_hi = r_lo + 8u;
  const float sc1_t = float(((device const half*)w.w1s)[n0 + col]) * a.pop25_gain_up;
  const float sc3_t = float(((device const half*)w.w3s)[n0 + col]) * a.pop25_gain_up;
  for (uint r0 = 0u; r0 < count; r0 += 16u) {
    const uint rn = min(16u, count - r0);
    if (t < rn) xrow_tg[t] = pairs[first + r0 + t] / a.topk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k3_nax_frag<float> acc1_lo = k3_nax_frag<float>(0.0f), acc1_hi = k3_nax_frag<float>(0.0f);
    k3_nax_frag<float> acc3_lo = k3_nax_frag<float>(0.0f), acc3_hi = k3_nax_frag<float>(0.0f);
    for (uint b = 0u; b < nb; ++b) {
      const ulong bo = ulong(b) << 7u;
      #pragma unroll
      for (uint p = 0u; p < 2u; ++p) {
        const uint idx = t + p * 256u;
        const uint rr = idx >> 5u, c4 = idx & 31u;
        half4 xv = half4(0.0h);
        if (rr < rn) xv = *(device const half4*)(X_rev + ulong(xrow_tg[rr]) * a.K + bo + (c4 << 2u));
        *(threadgroup half4*)(xs + rr * 132u + (c4 << 2u)) = xv;
      }
      k3_pop25_decode_32x128(wp1, n0, nb, b, lut2, ws, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      k3_nax_frag<half> fa, fb0, fb1;
      k3_nax_frag_get_tg(fa, xs, 132, 0, kk, home);
      k3_nax_frag_get_tg(fb0, ws, 132, 0, kk, home);
      k3_nax_frag_get_tg(fb1, ws, 132, 16, kk, home);
      k3_nax_mma_16x32_nt(acc1_lo, acc1_hi, fa, fb0, fb1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      k3_pop25_decode_32x128(wp3, n0, nb, b, lut2, ws, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      k3_nax_frag_get_tg(fb0, ws, 132, 0, kk, home);
      k3_nax_frag_get_tg(fb1, ws, 132, 16, kk, home);
      k3_nax_mma_16x32_nt(acc3_lo, acc3_hi, fa, fb0, fb1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float g0, g1, u0, u1;
    k3_nax_reduce8(acc1_lo, acc1_hi, red, sg, home, t, g0, g1);
    k3_nax_reduce8(acc3_lo, acc3_hi, red, sg, home, t, u0, u1);
    if (r_lo < rn) {
      const float gv = float(bfloat(g0 * sc1_t)), uv = float(bfloat(u0 * sc3_t));
      act[ulong(first + r0 + r_lo) * a.N + n0 + col] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
    }
    if (r_hi < rn) {
      const float gv = float(bfloat(g1 * sc1_t)), uv = float(bfloat(u1 * sc3_t));
      act[ulong(first + r0 + r_hi) * a.N + n0 + col] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  device const uint4* const wp0 = ((device const uint4*)w.w1p) + ulong(n) * nb;
  device const uint4* const wp1 = ((device const uint4*)w.w3p) + ulong(n) * nb;
  const float sc1 = float(((device const half*)w.w1s)[n]) * a.pop25_gain_up;
  const float sc3 = float(((device const half*)w.w3s)[n]) * a.pop25_gain_up;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const half2* x0 = (device const half2*)(X_rev + ulong(pairs[first + r0] / a.topk) * a.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      const uint4 d0 = wp0[b], d1 = wp1[b];
      const uint bo = b << 6u;
      k3_pop25_w32_dual1(d0.x, d0.y, d1.x, d1.y, x0 + bo +  0u, lut2, a0, a1);
      k3_pop25_w32_dual1(d0.y, d0.z, d1.y, d1.z, x0 + bo + 16u, lut2, a0, a1);
      k3_pop25_w32_dual1(d0.z, d0.w, d1.z, d1.w, x0 + bo + 32u, lut2, a0, a1);
      k3_pop25_w32_dual1(d0.w, d0.x, d1.w, d1.x, x0 + bo + 48u, lut2, a0, a1);
    }
    const float gv = float(bfloat(k3_sioq_tree8(a0) * sc1)), uv = float(bfloat(k3_sioq_tree8(a1) * sc3));
    if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
#endif
}

kernel void k3_sioq_xp_down_pop25_nax(
    device const half*           act_rot [[buffer(0)]],
    device const SioqExpertSlot* table   [[buffer(1)]],
    device const uint*           slots   [[buffer(2)]],
    device const uint*           nslots  [[buffer(3)]],
    device const uint*           pairs   [[buffer(4)]],
    device bfloat*               out     [[buffer(5)]],
    device const half4*          lut2    [[buffer(6)]],
    constant SioqXpArgs&         a       [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint nb = a.K >> 7u;
#ifdef K3_SIOQ_HAS_NAX
  threadgroup uint smem[3168];
  const uint t = sg * 32u + lane;
  const uint n0 = tg.x * 32u;
  const short2 home = k3_nax_frag_home(ushort(lane));
  const int kk = int(sg << 4u);
  threadgroup half* xs = (threadgroup half*)smem;
  threadgroup half* ws = xs + 16u * 132u;
  threadgroup float* red = (threadgroup float*)smem;
  device const uint4* wp2 = (device const uint4*)w.w2p;
  const uint col = t & 31u, r_lo = t >> 5u, r_hi = r_lo + 8u;
  const float sc2_t = float(((device const half*)w.w2s)[n0 + col]) * a.pop25_gain_dn;
  for (uint r0 = 0u; r0 < count; r0 += 16u) {
    const uint rn = min(16u, count - r0);
    k3_nax_frag<float> acc_lo = k3_nax_frag<float>(0.0f), acc_hi = k3_nax_frag<float>(0.0f);
    for (uint b = 0u; b < nb; ++b) {
      const ulong bo = ulong(b) << 7u;
      #pragma unroll
      for (uint p = 0u; p < 2u; ++p) {
        const uint idx = t + p * 256u;
        const uint rr = idx >> 5u, c4 = idx & 31u;
        half4 xv = half4(0.0h);
        if (rr < rn) xv = *(device const half4*)(act_rot + ulong(first + r0 + rr) * a.K + bo + (c4 << 2u));
        *(threadgroup half4*)(xs + rr * 132u + (c4 << 2u)) = xv;
      }
      k3_pop25_decode_32x128(wp2, n0, nb, b, lut2, ws, t);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      k3_nax_frag<half> fa, fb0, fb1;
      k3_nax_frag_get_tg(fa, xs, 132, 0, kk, home);
      k3_nax_frag_get_tg(fb0, ws, 132, 0, kk, home);
      k3_nax_frag_get_tg(fb1, ws, 132, 16, kk, home);
      k3_nax_mma_16x32_nt(acc_lo, acc_hi, fa, fb0, fb1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float v0, v1;
    k3_nax_reduce8(acc_lo, acc_hi, red, sg, home, t, v0, v1);
    if (r_lo < rn) out[ulong(first + r0 + r_lo) * a.N + n0 + col] = bfloat(v0 * sc2_t);
    if (r_hi < rn) out[ulong(first + r0 + r_hi) * a.N + n0 + col] = bfloat(v1 * sc2_t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  device const uint4* const wp0 = ((device const uint4*)w.w2p) + ulong(n) * nb;
  const float sc2 = float(((device const half*)w.w2s)[n]) * a.pop25_gain_dn;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const half2* x0 = (device const half2*)(act_rot + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      const uint4 d0 = wp0[b]; const uint bo = b << 6u;
      k3_pop25_w32_s1(d0.x, d0.y, x0 + bo +  0u, lut2, a0);
      k3_pop25_w32_s1(d0.y, d0.z, x0 + bo + 16u, lut2, a0);
      k3_pop25_w32_s1(d0.z, d0.w, x0 + bo + 32u, lut2, a0);
      k3_pop25_w32_s1(d0.w, d0.x, x0 + bo + 48u, lut2, a0);
    }
    const float v0 = k3_sioq_tree8(a0) * sc2;
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v0);
  }
#endif
}

// ============================================================================
// Zero-TG-SRAM, Zero-Barrier, Zero-Spill Hot Native MXFP4 Kernels
// (100% bit-exact with experts.metal, 4x occupancy via direct L1 uint4 X reads!)
// ============================================================================
inline float k3_mxfp4_u32_f8(float acc, uint4 xq, float4 fw0, float4 fw1) {
  const float4 x0 = k3_bf16x4(xq.xy), x1 = k3_bf16x4(xq.zw);
  acc = fma(x0.x, fw0.x, acc); acc = fma(x0.y, fw0.y, acc);
  acc = fma(x0.z, fw0.z, acc); acc = fma(x0.w, fw0.w, acc);
  acc = fma(x1.x, fw1.x, acc); acc = fma(x1.y, fw1.y, acc);
  acc = fma(x1.z, fw1.z, acc); acc = fma(x1.w, fw1.w, acc);
  return acc;
}

inline void k3_mxfp4_unpack8(uint w, thread float4& f0, thread float4& f1) {
  const float2 a = k3_fp4_pair(w & 0xFFu);
  const float2 b = k3_fp4_pair((w >> 8u) & 0xFFu);
  const float2 c = k3_fp4_pair((w >> 16u) & 0xFFu);
  const float2 d = k3_fp4_pair(w >> 24u);
  f0 = float4(a.x, a.y, b.x, b.y);
  f1 = float4(c.x, c.y, d.x, d.y);
}

inline void k3_mxfp4_g32_dual1(uint4 q1, uint4 q3, float sc1, float sc3,
                               device const uint4* x0, thread float& a1, thread float& a3) {
  float p1 = 0.0f, p3 = 0.0f;
  float4 w1a, w1b, w3a, w3b;
  uint4 xv;
  xv = x0[0]; k3_mxfp4_unpack8(q1.x, w1a, w1b); k3_mxfp4_unpack8(q3.x, w3a, w3b);
  p1 = k3_mxfp4_u32_f8(p1, xv, w1a, w1b); p3 = k3_mxfp4_u32_f8(p3, xv, w3a, w3b);
  xv = x0[1]; k3_mxfp4_unpack8(q1.y, w1a, w1b); k3_mxfp4_unpack8(q3.y, w3a, w3b);
  p1 = k3_mxfp4_u32_f8(p1, xv, w1a, w1b); p3 = k3_mxfp4_u32_f8(p3, xv, w3a, w3b);
  xv = x0[2]; k3_mxfp4_unpack8(q1.z, w1a, w1b); k3_mxfp4_unpack8(q3.z, w3a, w3b);
  p1 = k3_mxfp4_u32_f8(p1, xv, w1a, w1b); p3 = k3_mxfp4_u32_f8(p3, xv, w3a, w3b);
  xv = x0[3]; k3_mxfp4_unpack8(q1.w, w1a, w1b); k3_mxfp4_unpack8(q3.w, w3a, w3b);
  p1 = k3_mxfp4_u32_f8(p1, xv, w1a, w1b); p3 = k3_mxfp4_u32_f8(p3, xv, w3a, w3b);
  a1 = fma(p1, sc1, a1);
  a3 = fma(p3, sc3, a3);
}

inline void k3_mxfp4_g32_dual2(uint4 q1, uint4 q3, float sc1, float sc3,
                               device const uint4* x0, device const uint4* x1,
                               thread float& a10, thread float& a30,
                               thread float& a11, thread float& a31) {
  float p10 = 0.0f, p30 = 0.0f, p11 = 0.0f, p31 = 0.0f;
  float4 w1a, w1b, w3a, w3b;
  uint4 v0, v1;
  v0 = x0[0]; v1 = x1[0]; k3_mxfp4_unpack8(q1.x, w1a, w1b); k3_mxfp4_unpack8(q3.x, w3a, w3b);
  p10 = k3_mxfp4_u32_f8(p10, v0, w1a, w1b); p30 = k3_mxfp4_u32_f8(p30, v0, w3a, w3b);
  p11 = k3_mxfp4_u32_f8(p11, v1, w1a, w1b); p31 = k3_mxfp4_u32_f8(p31, v1, w3a, w3b);
  v0 = x0[1]; v1 = x1[1]; k3_mxfp4_unpack8(q1.y, w1a, w1b); k3_mxfp4_unpack8(q3.y, w3a, w3b);
  p10 = k3_mxfp4_u32_f8(p10, v0, w1a, w1b); p30 = k3_mxfp4_u32_f8(p30, v0, w3a, w3b);
  p11 = k3_mxfp4_u32_f8(p11, v1, w1a, w1b); p31 = k3_mxfp4_u32_f8(p31, v1, w3a, w3b);
  v0 = x0[2]; v1 = x1[2]; k3_mxfp4_unpack8(q1.z, w1a, w1b); k3_mxfp4_unpack8(q3.z, w3a, w3b);
  p10 = k3_mxfp4_u32_f8(p10, v0, w1a, w1b); p30 = k3_mxfp4_u32_f8(p30, v0, w3a, w3b);
  p11 = k3_mxfp4_u32_f8(p11, v1, w1a, w1b); p31 = k3_mxfp4_u32_f8(p31, v1, w3a, w3b);
  v0 = x0[3]; v1 = x1[3]; k3_mxfp4_unpack8(q1.w, w1a, w1b); k3_mxfp4_unpack8(q3.w, w3a, w3b);
  p10 = k3_mxfp4_u32_f8(p10, v0, w1a, w1b); p30 = k3_mxfp4_u32_f8(p30, v0, w3a, w3b);
  p11 = k3_mxfp4_u32_f8(p11, v1, w1a, w1b); p31 = k3_mxfp4_u32_f8(p31, v1, w3a, w3b);
  a10 = fma(p10, sc1, a10); a30 = fma(p30, sc3, a30);
  a11 = fma(p11, sc1, a11); a31 = fma(p31, sc3, a31);
}

inline void k3_mxfp4_g32_s1(uint4 q, float sc, device const uint4* x0, thread float& a0) {
  float p0 = 0.0f; float4 wa, wb;
  k3_mxfp4_unpack8(q.x, wa, wb); p0 = k3_mxfp4_u32_f8(p0, x0[0], wa, wb);
  k3_mxfp4_unpack8(q.y, wa, wb); p0 = k3_mxfp4_u32_f8(p0, x0[1], wa, wb);
  k3_mxfp4_unpack8(q.z, wa, wb); p0 = k3_mxfp4_u32_f8(p0, x0[2], wa, wb);
  k3_mxfp4_unpack8(q.w, wa, wb); p0 = k3_mxfp4_u32_f8(p0, x0[3], wa, wb);
  a0 = fma(p0, sc, a0);
}

inline void k3_mxfp4_g32_s2(uint4 q, float sc, device const uint4* x0, device const uint4* x1,
                            thread float& a0, thread float& a1) {
  float p0 = 0.0f, p1 = 0.0f; float4 wa, wb;
  k3_mxfp4_unpack8(q.x, wa, wb); p0 = k3_mxfp4_u32_f8(p0, x0[0], wa, wb); p1 = k3_mxfp4_u32_f8(p1, x1[0], wa, wb);
  k3_mxfp4_unpack8(q.y, wa, wb); p0 = k3_mxfp4_u32_f8(p0, x0[1], wa, wb); p1 = k3_mxfp4_u32_f8(p1, x1[1], wa, wb);
  k3_mxfp4_unpack8(q.z, wa, wb); p0 = k3_mxfp4_u32_f8(p0, x0[2], wa, wb); p1 = k3_mxfp4_u32_f8(p1, x1[2], wa, wb);
  k3_mxfp4_unpack8(q.w, wa, wb); p0 = k3_mxfp4_u32_f8(p0, x0[3], wa, wb); p1 = k3_mxfp4_u32_f8(p1, x1[3], wa, wb);
  a0 = fma(p0, sc, a0); a1 = fma(p1, sc, a1);
}

inline void k3_mxfp4_g32_s4(uint4 q, float sc,
                            device const uint4* x0, device const uint4* x1,
                            device const uint4* x2, device const uint4* x3,
                            thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f; float4 wa, wb;
  k3_mxfp4_unpack8(q.x, wa, wb);
  p0 = k3_mxfp4_u32_f8(p0, x0[0], wa, wb); p1 = k3_mxfp4_u32_f8(p1, x1[0], wa, wb);
  p2 = k3_mxfp4_u32_f8(p2, x2[0], wa, wb); p3 = k3_mxfp4_u32_f8(p3, x3[0], wa, wb);
  k3_mxfp4_unpack8(q.y, wa, wb);
  p0 = k3_mxfp4_u32_f8(p0, x0[1], wa, wb); p1 = k3_mxfp4_u32_f8(p1, x1[1], wa, wb);
  p2 = k3_mxfp4_u32_f8(p2, x2[1], wa, wb); p3 = k3_mxfp4_u32_f8(p3, x3[1], wa, wb);
  k3_mxfp4_unpack8(q.z, wa, wb);
  p0 = k3_mxfp4_u32_f8(p0, x0[2], wa, wb); p1 = k3_mxfp4_u32_f8(p1, x1[2], wa, wb);
  p2 = k3_mxfp4_u32_f8(p2, x2[2], wa, wb); p3 = k3_mxfp4_u32_f8(p3, x3[2], wa, wb);
  k3_mxfp4_unpack8(q.w, wa, wb);
  p0 = k3_mxfp4_u32_f8(p0, x0[3], wa, wb); p1 = k3_mxfp4_u32_f8(p1, x1[3], wa, wb);
  p2 = k3_mxfp4_u32_f8(p2, x2[3], wa, wb); p3 = k3_mxfp4_u32_f8(p3, x3[3], wa, wb);
  a0 = fma(p0, sc, a0); a1 = fma(p1, sc, a1); a2 = fma(p2, sc, a2); a3 = fma(p3, sc, a3);
}

kernel void k3_sioq_xp_up_mxfp4_r1(
    device const bfloat*         X      [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  const uint groups = a.K >> 5u;
  device const uint4* const wp1 = (device const uint4*)(w.w1p + ulong(n) * (a.K >> 1u));
  device const uint4* const wp3 = (device const uint4*)(w.w3p + ulong(n) * (a.K >> 1u));
  device const uchar* const ws1 = w.w1s + ulong(n) * groups;
  device const uchar* const ws3 = w.w3s + ulong(n) * groups;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    float a1 = 0.0f, a3 = 0.0f;
    for (uint g = c; g < groups; g += 8u) {
      k3_mxfp4_g32_dual1(wp1[g], wp3[g], k3_e8m0(ws1[g]), k3_e8m0(ws3[g]), x0 + (g << 2u), a1, a3);
    }
    const float gv = float(bfloat(k3_sioq_tree8(a1)));
    const float uv = float(bfloat(k3_sioq_tree8(a3)));
    if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
}

kernel void k3_sioq_xp_up_mxfp4_r4(
    device const bfloat*         X      [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  const uint groups = a.K >> 5u;
  device const uint4* const wp1 = (device const uint4*)(w.w1p + ulong(n) * (a.K >> 1u));
  device const uint4* const wp3 = (device const uint4*)(w.w3p + ulong(n) * (a.K >> 1u));
  device const uchar* const ws1 = w.w1s + ulong(n) * groups;
  device const uchar* const ws3 = w.w3s + ulong(n) * groups;
  uint r0 = 0u;
  for (; r0 + 2u <= count; r0 += 2u) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    device const uint4* x1 = (device const uint4*)(X + ulong(pairs[first + r0 + 1u] / a.topk) * a.K);
    float a10 = 0.0f, a30 = 0.0f, a11 = 0.0f, a31 = 0.0f;
    for (uint g = c; g < groups; g += 8u) {
      k3_mxfp4_g32_dual2(wp1[g], wp3[g], k3_e8m0(ws1[g]), k3_e8m0(ws3[g]), x0 + (g << 2u), x1 + (g << 2u), a10, a30, a11, a31);
    }
    const float g0 = float(bfloat(k3_sioq_tree8(a10))), u0 = float(bfloat(k3_sioq_tree8(a30)));
    const float g1 = float(bfloat(k3_sioq_tree8(a11))), u1 = float(bfloat(k3_sioq_tree8(a31)));
    if (c == 0u) {
      act[ulong(first + r0) * a.N + n]      = bfloat(k3_situ(g0, u0, a.beta, a.lin));
      act[ulong(first + r0 + 1u) * a.N + n] = bfloat(k3_situ(g1, u1, a.beta, a.lin));
    }
  }
  if (r0 < count) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    float a1 = 0.0f, a3 = 0.0f;
    for (uint g = c; g < groups; g += 8u) {
      k3_mxfp4_g32_dual1(wp1[g], wp3[g], k3_e8m0(ws1[g]), k3_e8m0(ws3[g]), x0 + (g << 2u), a1, a3);
    }
    const float gv = float(bfloat(k3_sioq_tree8(a1))), uv = float(bfloat(k3_sioq_tree8(a3)));
    if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
}

kernel void k3_sioq_xp_down_mxfp4_r1(
    device const bfloat*         act    [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               out    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  const uint groups = a.K >> 5u;
  device const uint4* const wp2 = (device const uint4*)(w.w2p + ulong(n) * (a.K >> 1u));
  device const uchar* const ws2 = w.w2s + ulong(n) * groups;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint g = c; g < groups; g += 8u) {
      k3_mxfp4_g32_s1(wp2[g], k3_e8m0(ws2[g]), x0 + (g << 2u), a0);
    }
    const float v = k3_sioq_tree8(a0);
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v);
  }
}

kernel void k3_sioq_xp_down_mxfp4_r4(
    device const bfloat*         act    [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               out    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  const uint groups = a.K >> 5u;
  device const uint4* const wp2 = (device const uint4*)(w.w2p + ulong(n) * (a.K >> 1u));
  device const uchar* const ws2 = w.w2s + ulong(n) * groups;
  uint r0 = 0u;
  for (; r0 + 4u <= count; r0 += 4u) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0 + 0u) * a.K);
    device const uint4* x1 = (device const uint4*)(act + ulong(first + r0 + 1u) * a.K);
    device const uint4* x2 = (device const uint4*)(act + ulong(first + r0 + 2u) * a.K);
    device const uint4* x3 = (device const uint4*)(act + ulong(first + r0 + 3u) * a.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = c; g < groups; g += 8u) {
      k3_mxfp4_g32_s4(wp2[g], k3_e8m0(ws2[g]), x0 + (g << 2u), x1 + (g << 2u), x2 + (g << 2u), x3 + (g << 2u), a0, a1, a2, a3);
    }
    const float v0 = k3_sioq_tree8(a0), v1 = k3_sioq_tree8(a1), v2 = k3_sioq_tree8(a2), v3 = k3_sioq_tree8(a3);
    if (c == 0u) {
      out[ulong(first + r0 + 0u) * a.N + n] = bfloat(v0);
      out[ulong(first + r0 + 1u) * a.N + n] = bfloat(v1);
      out[ulong(first + r0 + 2u) * a.N + n] = bfloat(v2);
      out[ulong(first + r0 + 3u) * a.N + n] = bfloat(v3);
    }
  }
  for (; r0 + 2u <= count; r0 += 2u) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0 + 0u) * a.K);
    device const uint4* x1 = (device const uint4*)(act + ulong(first + r0 + 1u) * a.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = c; g < groups; g += 8u) {
      k3_mxfp4_g32_s2(wp2[g], k3_e8m0(ws2[g]), x0 + (g << 2u), x1 + (g << 2u), a0, a1);
    }
    const float v0 = k3_sioq_tree8(a0), v1 = k3_sioq_tree8(a1);
    if (c == 0u) {
      out[ulong(first + r0 + 0u) * a.N + n] = bfloat(v0);
      out[ulong(first + r0 + 1u) * a.N + n] = bfloat(v1);
    }
  }
  if (r0 < count) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint g = c; g < groups; g += 8u) {
      k3_mxfp4_g32_s1(wp2[g], k3_e8m0(ws2[g]), x0 + (g << 2u), a0);
    }
    const float v0 = k3_sioq_tree8(a0);
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v0);
  }
}

// ============================================================================
// 4. SiOQ v0.9.3 Hot-Hybrid-2.25b Codec Helpers & Routed MoE Decode Kernels
//    - CPT-I8 (SIOQ_CB_CPT_I8 = 1, CurveTQ ROT_NONE 2.00/2.125/2.25 bpw closed ring128)
//    - PRQ-I8 (SIOQ_TIER_PRQ_I8 = 7, 2.00 bpw stateless 16-bit seed -> 8 INT8)
//    - RM(1,3) [8,4] +0.50 bpw companion plane helper (HiCompanionKind.rm13_halfbit = 3)
//    - Operates directly on unrotated bfloat activations (zero runtime FWHT!)
//    - SioqExpertSlot.pad bits[1:0] scale mode:
//        0 = per-row FP16 scale (2.00 bpw)
//        1 = per-128 block FP16 scale (2.125 bpw, exact 2-per-MXFP4-slot packing!)
//        2 = per-64 block FP16 scale (2.25 bpw)
// ============================================================================
constant char SIOQ_V093_CPT_LUT_I8[64] = {
    -120, -105, -95, -88, -82, -77, -72, -68,
     -64,  -60, -57, -54, -51, -48, -45, -42,
     -39,  -36, -34, -31, -29, -26, -24, -21,
     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
       3,    6,   8,  11,  13,  16,  19,  21,
      24,   26,  29,  31,  34,  36,  39,  42,
      45,   48,  51,  54,  57,  60,  64,  68,
      72,   77,  82,  88,  95, 105, 120,   0
};

inline uint sioq_v093_cpt_idx(ushort state16) {
  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
  return u1 + u2;
}

inline char sioq_v093_cpt_eval_i8(ushort state16) {
  return SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(state16)];
}

inline void sioq_v093_prq_decode8(ushort seed, thread char out8[8]) {
  const uint base = uint(seed & 0x7FFFu);
  const int sign = (seed & 0x8000u) ? -1 : 1;
  uint h0 = base * 0x9E3779B1u + 0x85EBCA77u;
  h0 ^= h0 >> 16u;
  h0 *= 0x7FEB352Du;
  h0 ^= h0 >> 15u;
  uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
  h1 ^= h1 >> 15u;
  h1 *= 0x165667B1u;
  h1 ^= h1 >> 16u;
  out8[0] = char(sign * int(SIOQ_V093_CPT_LUT_I8[(h0 >>  0u) & 63u]));
  out8[1] = char(sign * int(SIOQ_V093_CPT_LUT_I8[(h0 >>  6u) & 63u]));
  out8[2] = char(sign * int(SIOQ_V093_CPT_LUT_I8[(h0 >> 12u) & 63u]));
  out8[3] = char(sign * int(SIOQ_V093_CPT_LUT_I8[(h0 >> 18u) & 63u]));
  out8[4] = char(sign * int(SIOQ_V093_CPT_LUT_I8[(h1 >>  0u) & 63u]));
  out8[5] = char(sign * int(SIOQ_V093_CPT_LUT_I8[(h1 >>  6u) & 63u]));
  out8[6] = char(sign * int(SIOQ_V093_CPT_LUT_I8[(h1 >> 12u) & 63u]));
  out8[7] = char(sign * int(SIOQ_V093_CPT_LUT_I8[(h1 >> 18u) & 63u]));
}

inline void sioq_v093_prq_decode8_f4(ushort seed, threadgroup const char* tg_lut,
                                     thread float4& fw0, thread float4& fw1) {
  const uint base = uint(seed & 0x7FFFu);
  const float sign = (seed & 0x8000u) ? -1.0f : 1.0f;
  uint h0 = base * 0x9E3779B1u + 0x85EBCA77u;
  h0 ^= h0 >> 16u;
  h0 *= 0x7FEB352Du;
  h0 ^= h0 >> 15u;
  uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
  h1 ^= h1 >> 15u;
  h1 *= 0x165667B1u;
  h1 ^= h1 >> 16u;
  fw0 = float4(
      float(tg_lut[(h0 >>  0u) & 63u]),
      float(tg_lut[(h0 >>  6u) & 63u]),
      float(tg_lut[(h0 >> 12u) & 63u]),
      float(tg_lut[(h0 >> 18u) & 63u])) * sign;
  fw1 = float4(
      float(tg_lut[(h1 >>  0u) & 63u]),
      float(tg_lut[(h1 >>  6u) & 63u]),
      float(tg_lut[(h1 >> 12u) & 63u]),
      float(tg_lut[(h1 >> 18u) & 63u])) * sign;
}

inline void sioq_v093_rm13_apply8_i8(uchar code4, char delta_i8, thread char out8[8]) {
  const uint k3 = uint(code4 & 7u);
  const int delta = int(delta_i8);
  const int sgn = (code4 & 8u) ? -delta : delta;
  #pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    const int par = int(popcount(j & k3) & 1u);
    const int adj = par ? -sgn : sgn;
    out8[j] = char(clamp(int(out8[j]) + adj, -127, 127));
  }
}

inline void k3_cpt_pair64_f16(ulong pair64, threadgroup const char* tg_lut,
                              thread float4& w0, thread float4& w1,
                              thread float4& w2, thread float4& w3) {
  w0 = float4(
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 30u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 28u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 26u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 24u) & 0xFFFFu))]));
  w1 = float4(
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 22u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 20u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 18u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 16u) & 0xFFFFu))]));
  w2 = float4(
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 14u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 12u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >> 10u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >>  8u) & 0xFFFFu))]));
  w3 = float4(
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >>  6u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >>  4u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >>  2u) & 0xFFFFu))]),
      float(tg_lut[sioq_v093_cpt_idx(ushort((pair64 >>  0u) & 0xFFFFu))]));
}

inline void k3_cpt_load_blk_scales(device const half* ws, uint n, uint nb, uint b, uint sc_mode,
                                   thread float& sc_lo, thread float& sc_hi) {
  if (sc_mode == 2u) {
    const ulong off = (ulong(n) * nb + b) * 2ul;
    sc_lo = float(ws[off]);
    sc_hi = float(ws[off + 1ul]);
  } else if (sc_mode == 1u) {
    const float sc = float(ws[ulong(n) * nb + b]);
    sc_lo = sc;
    sc_hi = sc;
  } else {
    sc_lo = 1.0f;
    sc_hi = 1.0f;
  }
}

inline void k3_cpt_blk128_s1(device const uint* wd, float sc_lo, float sc_hi,
                             device const uint4* xb, threadgroup const char* tg_lut,
                             thread float& acc) {
  const uint w0 = wd[0], w1 = wd[1], w2 = wd[2], w3 = wd[3];
  const uint w4 = wd[4], w5 = wd[5], w6 = wd[6], w7 = wd[7];
  const ulong pairs_lo[4] = {
      (ulong(w0) << 32u) | ulong(w7),
      (ulong(w7) << 32u) | ulong(w6),
      (ulong(w6) << 32u) | ulong(w5),
      (ulong(w5) << 32u) | ulong(w4),
  };
  const ulong pairs_hi[4] = {
      (ulong(w4) << 32u) | ulong(w3),
      (ulong(w3) << 32u) | ulong(w2),
      (ulong(w2) << 32u) | ulong(w1),
      (ulong(w1) << 32u) | ulong(w0),
  };
  float p_lo = 0.0f, p_hi = 0.0f;
  #pragma unroll
  for (uint wi = 0u; wi < 4u; ++wi) {
    float4 f0, f1, f2, f3;
    k3_cpt_pair64_f16(pairs_lo[wi], tg_lut, f0, f1, f2, f3);
    p_lo = k3_mxfp4_u32_f8(p_lo, xb[wi * 2u + 0u], f0, f1);
    p_lo = k3_mxfp4_u32_f8(p_lo, xb[wi * 2u + 1u], f2, f3);
  }
  #pragma unroll
  for (uint wi = 0u; wi < 4u; ++wi) {
    float4 f0, f1, f2, f3;
    k3_cpt_pair64_f16(pairs_hi[wi], tg_lut, f0, f1, f2, f3);
    p_hi = k3_mxfp4_u32_f8(p_hi, xb[8u + wi * 2u + 0u], f0, f1);
    p_hi = k3_mxfp4_u32_f8(p_hi, xb[8u + wi * 2u + 1u], f2, f3);
  }
  acc = fma(p_lo, sc_lo, acc);
  acc = fma(p_hi, sc_hi, acc);
}

inline void k3_cpt_blk128_s2(device const uint* wd, float sc_lo, float sc_hi,
                             device const uint4* xb0, device const uint4* xb1,
                             threadgroup const char* tg_lut,
                             thread float& acc0, thread float& acc1) {
  const uint w0 = wd[0], w1 = wd[1], w2 = wd[2], w3 = wd[3];
  const uint w4 = wd[4], w5 = wd[5], w6 = wd[6], w7 = wd[7];
  const ulong pairs_lo[4] = {
      (ulong(w0) << 32u) | ulong(w7),
      (ulong(w7) << 32u) | ulong(w6),
      (ulong(w6) << 32u) | ulong(w5),
      (ulong(w5) << 32u) | ulong(w4),
  };
  const ulong pairs_hi[4] = {
      (ulong(w4) << 32u) | ulong(w3),
      (ulong(w3) << 32u) | ulong(w2),
      (ulong(w2) << 32u) | ulong(w1),
      (ulong(w1) << 32u) | ulong(w0),
  };
  float p0_lo = 0.0f, p0_hi = 0.0f, p1_lo = 0.0f, p1_hi = 0.0f;
  #pragma unroll
  for (uint wi = 0u; wi < 4u; ++wi) {
    float4 f0, f1, f2, f3;
    k3_cpt_pair64_f16(pairs_lo[wi], tg_lut, f0, f1, f2, f3);
    p0_lo = k3_mxfp4_u32_f8(p0_lo, xb0[wi * 2u + 0u], f0, f1);
    p0_lo = k3_mxfp4_u32_f8(p0_lo, xb0[wi * 2u + 1u], f2, f3);
    p1_lo = k3_mxfp4_u32_f8(p1_lo, xb1[wi * 2u + 0u], f0, f1);
    p1_lo = k3_mxfp4_u32_f8(p1_lo, xb1[wi * 2u + 1u], f2, f3);
  }
  #pragma unroll
  for (uint wi = 0u; wi < 4u; ++wi) {
    float4 f0, f1, f2, f3;
    k3_cpt_pair64_f16(pairs_hi[wi], tg_lut, f0, f1, f2, f3);
    p0_hi = k3_mxfp4_u32_f8(p0_hi, xb0[8u + wi * 2u + 0u], f0, f1);
    p0_hi = k3_mxfp4_u32_f8(p0_hi, xb0[8u + wi * 2u + 1u], f2, f3);
    p1_hi = k3_mxfp4_u32_f8(p1_hi, xb1[8u + wi * 2u + 0u], f0, f1);
    p1_hi = k3_mxfp4_u32_f8(p1_hi, xb1[8u + wi * 2u + 1u], f2, f3);
  }
  acc0 = fma(p0_lo, sc_lo, acc0); acc0 = fma(p0_hi, sc_hi, acc0);
  acc1 = fma(p1_lo, sc_lo, acc1); acc1 = fma(p1_hi, sc_hi, acc1);
}

inline void k3_cpt_blk128_s4(device const uint* wd, float sc_lo, float sc_hi,
                             device const uint4* xb0, device const uint4* xb1,
                             device const uint4* xb2, device const uint4* xb3,
                             threadgroup const char* tg_lut,
                             thread float& acc0, thread float& acc1,
                             thread float& acc2, thread float& acc3) {
  const uint w0 = wd[0], w1 = wd[1], w2 = wd[2], w3 = wd[3];
  const uint w4 = wd[4], w5 = wd[5], w6 = wd[6], w7 = wd[7];
  const ulong pairs_lo[4] = {
      (ulong(w0) << 32u) | ulong(w7),
      (ulong(w7) << 32u) | ulong(w6),
      (ulong(w6) << 32u) | ulong(w5),
      (ulong(w5) << 32u) | ulong(w4),
  };
  const ulong pairs_hi[4] = {
      (ulong(w4) << 32u) | ulong(w3),
      (ulong(w3) << 32u) | ulong(w2),
      (ulong(w2) << 32u) | ulong(w1),
      (ulong(w1) << 32u) | ulong(w0),
  };
  float p0_lo = 0.0f, p0_hi = 0.0f, p1_lo = 0.0f, p1_hi = 0.0f;
  float p2_lo = 0.0f, p2_hi = 0.0f, p3_lo = 0.0f, p3_hi = 0.0f;
  #pragma unroll
  for (uint wi = 0u; wi < 4u; ++wi) {
    float4 f0, f1, f2, f3;
    k3_cpt_pair64_f16(pairs_lo[wi], tg_lut, f0, f1, f2, f3);
    p0_lo = k3_mxfp4_u32_f8(p0_lo, xb0[wi * 2u + 0u], f0, f1);
    p0_lo = k3_mxfp4_u32_f8(p0_lo, xb0[wi * 2u + 1u], f2, f3);
    p1_lo = k3_mxfp4_u32_f8(p1_lo, xb1[wi * 2u + 0u], f0, f1);
    p1_lo = k3_mxfp4_u32_f8(p1_lo, xb1[wi * 2u + 1u], f2, f3);
    p2_lo = k3_mxfp4_u32_f8(p2_lo, xb2[wi * 2u + 0u], f0, f1);
    p2_lo = k3_mxfp4_u32_f8(p2_lo, xb2[wi * 2u + 1u], f2, f3);
    p3_lo = k3_mxfp4_u32_f8(p3_lo, xb3[wi * 2u + 0u], f0, f1);
    p3_lo = k3_mxfp4_u32_f8(p3_lo, xb3[wi * 2u + 1u], f2, f3);
  }
  #pragma unroll
  for (uint wi = 0u; wi < 4u; ++wi) {
    float4 f0, f1, f2, f3;
    k3_cpt_pair64_f16(pairs_hi[wi], tg_lut, f0, f1, f2, f3);
    p0_hi = k3_mxfp4_u32_f8(p0_hi, xb0[8u + wi * 2u + 0u], f0, f1);
    p0_hi = k3_mxfp4_u32_f8(p0_hi, xb0[8u + wi * 2u + 1u], f2, f3);
    p1_hi = k3_mxfp4_u32_f8(p1_hi, xb1[8u + wi * 2u + 0u], f0, f1);
    p1_hi = k3_mxfp4_u32_f8(p1_hi, xb1[8u + wi * 2u + 1u], f2, f3);
    p2_hi = k3_mxfp4_u32_f8(p2_hi, xb2[8u + wi * 2u + 0u], f0, f1);
    p2_hi = k3_mxfp4_u32_f8(p2_hi, xb2[8u + wi * 2u + 1u], f2, f3);
    p3_hi = k3_mxfp4_u32_f8(p3_hi, xb3[8u + wi * 2u + 0u], f0, f1);
    p3_hi = k3_mxfp4_u32_f8(p3_hi, xb3[8u + wi * 2u + 1u], f2, f3);
  }
  acc0 = fma(p0_lo, sc_lo, acc0); acc0 = fma(p0_hi, sc_hi, acc0);
  acc1 = fma(p1_lo, sc_lo, acc1); acc1 = fma(p1_hi, sc_hi, acc1);
  acc2 = fma(p2_lo, sc_lo, acc2); acc2 = fma(p2_hi, sc_hi, acc2);
  acc3 = fma(p3_lo, sc_lo, acc3); acc3 = fma(p3_hi, sc_hi, acc3);
}

// CPT-I8 (CurveTQ ROT_NONE 2.00/2.125/2.25 bpw) Routed MoE Gate+Up+SiTU (r1)
kernel void k3_sioq_xp_up_cpt_i8_r1(
    device const bfloat*         X      [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  threadgroup char tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint sc_mode = w.pad & 3u;
  device const uint* const wp1 = ((device const uint*)w.w1p) + ulong(n) * nb * 8ul;
  device const uint* const wp3 = ((device const uint*)w.w3p) + ulong(n) * nb * 8ul;
  device const half* const ws1 = (device const half*)w.w1s;
  device const half* const ws3 = (device const half*)w.w3s;
  const float row_sc1 = (sc_mode == 0u) ? float(ws1[n]) : 1.0f;
  const float row_sc3 = (sc_mode == 0u) ? float(ws3[n]) : 1.0f;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    float a1 = 0.0f, a3 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s1_lo, s1_hi, s3_lo, s3_hi;
      k3_cpt_load_blk_scales(ws1, n, nb, b, sc_mode, s1_lo, s1_hi);
      k3_cpt_load_blk_scales(ws3, n, nb, b, sc_mode, s3_lo, s3_hi);
      k3_cpt_blk128_s1(wp1 + ulong(b) * 8ul, s1_lo, s1_hi, x0 + (b << 4u), tg_lut, a1);
      k3_cpt_blk128_s1(wp3 + ulong(b) * 8ul, s3_lo, s3_hi, x0 + (b << 4u), tg_lut, a3);
    }
    const float gv = float(bfloat(k3_sioq_tree8(a1) * row_sc1));
    const float uv = float(bfloat(k3_sioq_tree8(a3) * row_sc3));
    if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
}

// CPT-I8 (CurveTQ ROT_NONE 2.00/2.125/2.25 bpw) Routed MoE Gate+Up+SiTU (r4/batched)
kernel void k3_sioq_xp_up_cpt_i8_r4(
    device const bfloat*         X      [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  threadgroup char tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint sc_mode = w.pad & 3u;
  device const uint* const wp1 = ((device const uint*)w.w1p) + ulong(n) * nb * 8ul;
  device const uint* const wp3 = ((device const uint*)w.w3p) + ulong(n) * nb * 8ul;
  device const half* const ws1 = (device const half*)w.w1s;
  device const half* const ws3 = (device const half*)w.w3s;
  const float row_sc1 = (sc_mode == 0u) ? float(ws1[n]) : 1.0f;
  const float row_sc3 = (sc_mode == 0u) ? float(ws3[n]) : 1.0f;
  uint r0 = 0u;
  for (; r0 + 2u <= count; r0 += 2u) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    device const uint4* x1 = (device const uint4*)(X + ulong(pairs[first + r0 + 1u] / a.topk) * a.K);
    float a10 = 0.0f, a30 = 0.0f, a11 = 0.0f, a31 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s1_lo, s1_hi, s3_lo, s3_hi;
      k3_cpt_load_blk_scales(ws1, n, nb, b, sc_mode, s1_lo, s1_hi);
      k3_cpt_load_blk_scales(ws3, n, nb, b, sc_mode, s3_lo, s3_hi);
      k3_cpt_blk128_s2(wp1 + ulong(b) * 8ul, s1_lo, s1_hi, x0 + (b << 4u), x1 + (b << 4u), tg_lut, a10, a11);
      k3_cpt_blk128_s2(wp3 + ulong(b) * 8ul, s3_lo, s3_hi, x0 + (b << 4u), x1 + (b << 4u), tg_lut, a30, a31);
    }
    const float g0 = float(bfloat(k3_sioq_tree8(a10) * row_sc1)), u0 = float(bfloat(k3_sioq_tree8(a30) * row_sc3));
    const float g1 = float(bfloat(k3_sioq_tree8(a11) * row_sc1)), u1 = float(bfloat(k3_sioq_tree8(a31) * row_sc3));
    if (c == 0u) {
      act[ulong(first + r0) * a.N + n]      = bfloat(k3_situ(g0, u0, a.beta, a.lin));
      act[ulong(first + r0 + 1u) * a.N + n] = bfloat(k3_situ(g1, u1, a.beta, a.lin));
    }
  }
  if (r0 < count) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    float a1 = 0.0f, a3 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s1_lo, s1_hi, s3_lo, s3_hi;
      k3_cpt_load_blk_scales(ws1, n, nb, b, sc_mode, s1_lo, s1_hi);
      k3_cpt_load_blk_scales(ws3, n, nb, b, sc_mode, s3_lo, s3_hi);
      k3_cpt_blk128_s1(wp1 + ulong(b) * 8ul, s1_lo, s1_hi, x0 + (b << 4u), tg_lut, a1);
      k3_cpt_blk128_s1(wp3 + ulong(b) * 8ul, s3_lo, s3_hi, x0 + (b << 4u), tg_lut, a3);
    }
    const float gv = float(bfloat(k3_sioq_tree8(a1) * row_sc1)), uv = float(bfloat(k3_sioq_tree8(a3) * row_sc3));
    if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
}

// CPT-I8 (CurveTQ ROT_NONE 2.00/2.125/2.25 bpw) Routed MoE Down (r1)
kernel void k3_sioq_xp_down_cpt_i8_r1(
    device const bfloat*         act    [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               out    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  threadgroup char tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint sc_mode = w.pad & 3u;
  device const uint* const wp2 = ((device const uint*)w.w2p) + ulong(n) * nb * 8ul;
  device const half* const ws2 = (device const half*)w.w2s;
  const float row_sc2 = (sc_mode == 0u) ? float(ws2[n]) : 1.0f;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s2_lo, s2_hi;
      k3_cpt_load_blk_scales(ws2, n, nb, b, sc_mode, s2_lo, s2_hi);
      k3_cpt_blk128_s1(wp2 + ulong(b) * 8ul, s2_lo, s2_hi, x0 + (b << 4u), tg_lut, a0);
    }
    const float v = k3_sioq_tree8(a0) * row_sc2;
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v);
  }
}

// CPT-I8 (CurveTQ ROT_NONE 2.00/2.125/2.25 bpw) Routed MoE Down (r4/batched)
kernel void k3_sioq_xp_down_cpt_i8_r4(
    device const bfloat*         act    [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               out    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  threadgroup char tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint sc_mode = w.pad & 3u;
  device const uint* const wp2 = ((device const uint*)w.w2p) + ulong(n) * nb * 8ul;
  device const half* const ws2 = (device const half*)w.w2s;
  const float row_sc2 = (sc_mode == 0u) ? float(ws2[n]) : 1.0f;
  uint r0 = 0u;
  for (; r0 + 4u <= count; r0 += 4u) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0 + 0u) * a.K);
    device const uint4* x1 = (device const uint4*)(act + ulong(first + r0 + 1u) * a.K);
    device const uint4* x2 = (device const uint4*)(act + ulong(first + r0 + 2u) * a.K);
    device const uint4* x3 = (device const uint4*)(act + ulong(first + r0 + 3u) * a.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s2_lo, s2_hi;
      k3_cpt_load_blk_scales(ws2, n, nb, b, sc_mode, s2_lo, s2_hi);
      k3_cpt_blk128_s4(wp2 + ulong(b) * 8ul, s2_lo, s2_hi,
                       x0 + (b << 4u), x1 + (b << 4u), x2 + (b << 4u), x3 + (b << 4u),
                       tg_lut, a0, a1, a2, a3);
    }
    const float v0 = k3_sioq_tree8(a0) * row_sc2, v1 = k3_sioq_tree8(a1) * row_sc2;
    const float v2 = k3_sioq_tree8(a2) * row_sc2, v3 = k3_sioq_tree8(a3) * row_sc2;
    if (c == 0u) {
      out[ulong(first + r0 + 0u) * a.N + n] = bfloat(v0);
      out[ulong(first + r0 + 1u) * a.N + n] = bfloat(v1);
      out[ulong(first + r0 + 2u) * a.N + n] = bfloat(v2);
      out[ulong(first + r0 + 3u) * a.N + n] = bfloat(v3);
    }
  }
  for (; r0 + 2u <= count; r0 += 2u) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0 + 0u) * a.K);
    device const uint4* x1 = (device const uint4*)(act + ulong(first + r0 + 1u) * a.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s2_lo, s2_hi;
      k3_cpt_load_blk_scales(ws2, n, nb, b, sc_mode, s2_lo, s2_hi);
      k3_cpt_blk128_s2(wp2 + ulong(b) * 8ul, s2_lo, s2_hi,
                       x0 + (b << 4u), x1 + (b << 4u), tg_lut, a0, a1);
    }
    const float v0 = k3_sioq_tree8(a0) * row_sc2, v1 = k3_sioq_tree8(a1) * row_sc2;
    if (c == 0u) {
      out[ulong(first + r0 + 0u) * a.N + n] = bfloat(v0);
      out[ulong(first + r0 + 1u) * a.N + n] = bfloat(v1);
    }
  }
  if (r0 < count) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s2_lo, s2_hi;
      k3_cpt_load_blk_scales(ws2, n, nb, b, sc_mode, s2_lo, s2_hi);
      k3_cpt_blk128_s1(wp2 + ulong(b) * 8ul, s2_lo, s2_hi, x0 + (b << 4u), tg_lut, a0);
    }
    const float v0 = k3_sioq_tree8(a0) * row_sc2;
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v0);
  }
}

// PRQ-I8 (SIOQ_TIER_PRQ_I8 = 7, 2.00 bpw stateless 16-bit seed -> 8 INT8) Routed MoE Gate+Up+SiTU (r1)
kernel void k3_sioq_xp_up_prq_i8_r1(
    device const bfloat*         X      [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  threadgroup char tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint sc_mode = w.pad & 3u;
  device const ushort* const wp1 = ((device const ushort*)w.w1p) + ulong(n) * (a.K >> 3u);
  device const ushort* const wp3 = ((device const ushort*)w.w3p) + ulong(n) * (a.K >> 3u);
  device const half* const ws1 = (device const half*)w.w1s;
  device const half* const ws3 = (device const half*)w.w3s;
  const float row_sc1 = (sc_mode == 0u) ? float(ws1[n]) : 1.0f;
  const float row_sc3 = (sc_mode == 0u) ? float(ws3[n]) : 1.0f;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    float a1 = 0.0f, a3 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s1_lo, s1_hi, s3_lo, s3_hi;
      k3_cpt_load_blk_scales(ws1, n, nb, b, sc_mode, s1_lo, s1_hi);
      k3_cpt_load_blk_scales(ws3, n, nb, b, sc_mode, s3_lo, s3_hi);
      const uint bo = b << 4u;
      float p1_lo = 0.0f, p1_hi = 0.0f, p3_lo = 0.0f, p3_hi = 0.0f;
      #pragma unroll
      for (uint g = 0u; g < 8u; ++g) {
        const uint4 xv = x0[bo + g];
        float4 f1a, f1b, f3a, f3b;
        sioq_v093_prq_decode8_f4(wp1[bo + g], tg_lut, f1a, f1b);
        sioq_v093_prq_decode8_f4(wp3[bo + g], tg_lut, f3a, f3b);
        p1_lo = k3_mxfp4_u32_f8(p1_lo, xv, f1a, f1b);
        p3_lo = k3_mxfp4_u32_f8(p3_lo, xv, f3a, f3b);
      }
      #pragma unroll
      for (uint g = 8u; g < 16u; ++g) {
        const uint4 xv = x0[bo + g];
        float4 f1a, f1b, f3a, f3b;
        sioq_v093_prq_decode8_f4(wp1[bo + g], tg_lut, f1a, f1b);
        sioq_v093_prq_decode8_f4(wp3[bo + g], tg_lut, f3a, f3b);
        p1_hi = k3_mxfp4_u32_f8(p1_hi, xv, f1a, f1b);
        p3_hi = k3_mxfp4_u32_f8(p3_hi, xv, f3a, f3b);
      }
      a1 = fma(p1_lo, s1_lo, a1); a1 = fma(p1_hi, s1_hi, a1);
      a3 = fma(p3_lo, s3_lo, a3); a3 = fma(p3_hi, s3_hi, a3);
    }
    const float gv = float(bfloat(k3_sioq_tree8(a1) * row_sc1));
    const float uv = float(bfloat(k3_sioq_tree8(a3) * row_sc3));
    if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
}

// PRQ-I8 (SIOQ_TIER_PRQ_I8 = 7, 2.00 bpw stateless 16-bit seed -> 8 INT8) Routed MoE Gate+Up+SiTU (r4/batched)
kernel void k3_sioq_xp_up_prq_i8_r4(
    device const bfloat*         X      [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               act    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  threadgroup char tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint sc_mode = w.pad & 3u;
  device const ushort* const wp1 = ((device const ushort*)w.w1p) + ulong(n) * (a.K >> 3u);
  device const ushort* const wp3 = ((device const ushort*)w.w3p) + ulong(n) * (a.K >> 3u);
  device const half* const ws1 = (device const half*)w.w1s;
  device const half* const ws3 = (device const half*)w.w3s;
  const float row_sc1 = (sc_mode == 0u) ? float(ws1[n]) : 1.0f;
  const float row_sc3 = (sc_mode == 0u) ? float(ws3[n]) : 1.0f;
  uint r0 = 0u;
  for (; r0 + 2u <= count; r0 += 2u) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    device const uint4* x1 = (device const uint4*)(X + ulong(pairs[first + r0 + 1u] / a.topk) * a.K);
    float a10 = 0.0f, a30 = 0.0f, a11 = 0.0f, a31 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s1_lo, s1_hi, s3_lo, s3_hi;
      k3_cpt_load_blk_scales(ws1, n, nb, b, sc_mode, s1_lo, s1_hi);
      k3_cpt_load_blk_scales(ws3, n, nb, b, sc_mode, s3_lo, s3_hi);
      const uint bo = b << 4u;
      float p10_lo = 0.0f, p10_hi = 0.0f, p30_lo = 0.0f, p30_hi = 0.0f;
      float p11_lo = 0.0f, p11_hi = 0.0f, p31_lo = 0.0f, p31_hi = 0.0f;
      #pragma unroll
      for (uint g = 0u; g < 8u; ++g) {
        const uint4 v0 = x0[bo + g], v1 = x1[bo + g];
        float4 f1a, f1b, f3a, f3b;
        sioq_v093_prq_decode8_f4(wp1[bo + g], tg_lut, f1a, f1b);
        sioq_v093_prq_decode8_f4(wp3[bo + g], tg_lut, f3a, f3b);
        p10_lo = k3_mxfp4_u32_f8(p10_lo, v0, f1a, f1b); p30_lo = k3_mxfp4_u32_f8(p30_lo, v0, f3a, f3b);
        p11_lo = k3_mxfp4_u32_f8(p11_lo, v1, f1a, f1b); p31_lo = k3_mxfp4_u32_f8(p31_lo, v1, f3a, f3b);
      }
      #pragma unroll
      for (uint g = 8u; g < 16u; ++g) {
        const uint4 v0 = x0[bo + g], v1 = x1[bo + g];
        float4 f1a, f1b, f3a, f3b;
        sioq_v093_prq_decode8_f4(wp1[bo + g], tg_lut, f1a, f1b);
        sioq_v093_prq_decode8_f4(wp3[bo + g], tg_lut, f3a, f3b);
        p10_hi = k3_mxfp4_u32_f8(p10_hi, v0, f1a, f1b); p30_hi = k3_mxfp4_u32_f8(p30_hi, v0, f3a, f3b);
        p11_hi = k3_mxfp4_u32_f8(p11_hi, v1, f1a, f1b); p31_hi = k3_mxfp4_u32_f8(p31_hi, v1, f3a, f3b);
      }
      a10 = fma(p10_lo, s1_lo, a10); a10 = fma(p10_hi, s1_hi, a10);
      a30 = fma(p30_lo, s3_lo, a30); a30 = fma(p30_hi, s3_hi, a30);
      a11 = fma(p11_lo, s1_lo, a11); a11 = fma(p11_hi, s1_hi, a11);
      a31 = fma(p31_lo, s3_lo, a31); a31 = fma(p31_hi, s3_hi, a31);
    }
    const float g0 = float(bfloat(k3_sioq_tree8(a10) * row_sc1)), u0 = float(bfloat(k3_sioq_tree8(a30) * row_sc3));
    const float g1 = float(bfloat(k3_sioq_tree8(a11) * row_sc1)), u1 = float(bfloat(k3_sioq_tree8(a31) * row_sc3));
    if (c == 0u) {
      act[ulong(first + r0) * a.N + n]      = bfloat(k3_situ(g0, u0, a.beta, a.lin));
      act[ulong(first + r0 + 1u) * a.N + n] = bfloat(k3_situ(g1, u1, a.beta, a.lin));
    }
  }
  if (r0 < count) {
    device const uint4* x0 = (device const uint4*)(X + ulong(pairs[first + r0] / a.topk) * a.K);
    float a1 = 0.0f, a3 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s1_lo, s1_hi, s3_lo, s3_hi;
      k3_cpt_load_blk_scales(ws1, n, nb, b, sc_mode, s1_lo, s1_hi);
      k3_cpt_load_blk_scales(ws3, n, nb, b, sc_mode, s3_lo, s3_hi);
      const uint bo = b << 4u;
      float p1_lo = 0.0f, p1_hi = 0.0f, p3_lo = 0.0f, p3_hi = 0.0f;
      #pragma unroll
      for (uint g = 0u; g < 8u; ++g) {
        const uint4 xv = x0[bo + g];
        float4 f1a, f1b, f3a, f3b;
        sioq_v093_prq_decode8_f4(wp1[bo + g], tg_lut, f1a, f1b);
        sioq_v093_prq_decode8_f4(wp3[bo + g], tg_lut, f3a, f3b);
        p1_lo = k3_mxfp4_u32_f8(p1_lo, xv, f1a, f1b);
        p3_lo = k3_mxfp4_u32_f8(p3_lo, xv, f3a, f3b);
      }
      #pragma unroll
      for (uint g = 8u; g < 16u; ++g) {
        const uint4 xv = x0[bo + g];
        float4 f1a, f1b, f3a, f3b;
        sioq_v093_prq_decode8_f4(wp1[bo + g], tg_lut, f1a, f1b);
        sioq_v093_prq_decode8_f4(wp3[bo + g], tg_lut, f3a, f3b);
        p1_hi = k3_mxfp4_u32_f8(p1_hi, xv, f1a, f1b);
        p3_hi = k3_mxfp4_u32_f8(p3_hi, xv, f3a, f3b);
      }
      a1 = fma(p1_lo, s1_lo, a1); a1 = fma(p1_hi, s1_hi, a1);
      a3 = fma(p3_lo, s3_lo, a3); a3 = fma(p3_hi, s3_hi, a3);
    }
    const float gv = float(bfloat(k3_sioq_tree8(a1) * row_sc1)), uv = float(bfloat(k3_sioq_tree8(a3) * row_sc3));
    if (c == 0u) act[ulong(first + r0) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
  }
}

// PRQ-I8 (SIOQ_TIER_PRQ_I8 = 7, 2.00 bpw stateless 16-bit seed -> 8 INT8) Routed MoE Down (r1)
kernel void k3_sioq_xp_down_prq_i8_r1(
    device const bfloat*         act    [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               out    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  threadgroup char tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint sc_mode = w.pad & 3u;
  device const ushort* const wp2 = ((device const ushort*)w.w2p) + ulong(n) * (a.K >> 3u);
  device const half* const ws2 = (device const half*)w.w2s;
  const float row_sc2 = (sc_mode == 0u) ? float(ws2[n]) : 1.0f;
  for (uint r0 = 0u; r0 < count; ++r0) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s2_lo, s2_hi;
      k3_cpt_load_blk_scales(ws2, n, nb, b, sc_mode, s2_lo, s2_hi);
      const uint bo = b << 4u;
      float p_lo = 0.0f, p_hi = 0.0f;
      #pragma unroll
      for (uint g = 0u; g < 8u; ++g) {
        float4 fa, fb;
        sioq_v093_prq_decode8_f4(wp2[bo + g], tg_lut, fa, fb);
        p_lo = k3_mxfp4_u32_f8(p_lo, x0[bo + g], fa, fb);
      }
      #pragma unroll
      for (uint g = 8u; g < 16u; ++g) {
        float4 fa, fb;
        sioq_v093_prq_decode8_f4(wp2[bo + g], tg_lut, fa, fb);
        p_hi = k3_mxfp4_u32_f8(p_hi, x0[bo + g], fa, fb);
      }
      a0 = fma(p_lo, s2_lo, a0);
      a0 = fma(p_hi, s2_hi, a0);
    }
    const float v = k3_sioq_tree8(a0) * row_sc2;
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v);
  }
}

// PRQ-I8 (SIOQ_TIER_PRQ_I8 = 7, 2.00 bpw stateless 16-bit seed -> 8 INT8) Routed MoE Down (r4/batched)
kernel void k3_sioq_xp_down_prq_i8_r4(
    device const bfloat*         act    [[buffer(0)]],
    device const SioqExpertSlot* table  [[buffer(1)]],
    device const uint*           slots  [[buffer(2)]],
    device const uint*           nslots [[buffer(3)]],
    device const uint*           pairs  [[buffer(4)]],
    device bfloat*               out    [[buffer(5)]],
    constant SioqXpArgs&         a      [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  threadgroup char tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = SIOQ_V093_CPT_LUT_I8[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e = slots[3u * tg.y], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const SioqExpertSlot w = table[e];
  const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3u), c = lane & 7u;
  if (n >= a.N) return;
  const uint nb = a.K >> 7u;
  const uint sc_mode = w.pad & 3u;
  device const ushort* const wp2 = ((device const ushort*)w.w2p) + ulong(n) * (a.K >> 3u);
  device const half* const ws2 = (device const half*)w.w2s;
  const float row_sc2 = (sc_mode == 0u) ? float(ws2[n]) : 1.0f;
  uint r0 = 0u;
  for (; r0 + 4u <= count; r0 += 4u) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0 + 0u) * a.K);
    device const uint4* x1 = (device const uint4*)(act + ulong(first + r0 + 1u) * a.K);
    device const uint4* x2 = (device const uint4*)(act + ulong(first + r0 + 2u) * a.K);
    device const uint4* x3 = (device const uint4*)(act + ulong(first + r0 + 3u) * a.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s2_lo, s2_hi;
      k3_cpt_load_blk_scales(ws2, n, nb, b, sc_mode, s2_lo, s2_hi);
      const uint bo = b << 4u;
      float p0_lo = 0.0f, p0_hi = 0.0f, p1_lo = 0.0f, p1_hi = 0.0f;
      float p2_lo = 0.0f, p2_hi = 0.0f, p3_lo = 0.0f, p3_hi = 0.0f;
      #pragma unroll
      for (uint g = 0u; g < 8u; ++g) {
        float4 fa, fb;
        sioq_v093_prq_decode8_f4(wp2[bo + g], tg_lut, fa, fb);
        p0_lo = k3_mxfp4_u32_f8(p0_lo, x0[bo + g], fa, fb);
        p1_lo = k3_mxfp4_u32_f8(p1_lo, x1[bo + g], fa, fb);
        p2_lo = k3_mxfp4_u32_f8(p2_lo, x2[bo + g], fa, fb);
        p3_lo = k3_mxfp4_u32_f8(p3_lo, x3[bo + g], fa, fb);
      }
      #pragma unroll
      for (uint g = 8u; g < 16u; ++g) {
        float4 fa, fb;
        sioq_v093_prq_decode8_f4(wp2[bo + g], tg_lut, fa, fb);
        p0_hi = k3_mxfp4_u32_f8(p0_hi, x0[bo + g], fa, fb);
        p1_hi = k3_mxfp4_u32_f8(p1_hi, x1[bo + g], fa, fb);
        p2_hi = k3_mxfp4_u32_f8(p2_hi, x2[bo + g], fa, fb);
        p3_hi = k3_mxfp4_u32_f8(p3_hi, x3[bo + g], fa, fb);
      }
      a0 = fma(p0_lo, s2_lo, a0); a0 = fma(p0_hi, s2_hi, a0);
      a1 = fma(p1_lo, s2_lo, a1); a1 = fma(p1_hi, s2_hi, a1);
      a2 = fma(p2_lo, s2_lo, a2); a2 = fma(p2_hi, s2_hi, a2);
      a3 = fma(p3_lo, s2_lo, a3); a3 = fma(p3_hi, s2_hi, a3);
    }
    const float v0 = k3_sioq_tree8(a0) * row_sc2, v1 = k3_sioq_tree8(a1) * row_sc2;
    const float v2 = k3_sioq_tree8(a2) * row_sc2, v3 = k3_sioq_tree8(a3) * row_sc2;
    if (c == 0u) {
      out[ulong(first + r0 + 0u) * a.N + n] = bfloat(v0);
      out[ulong(first + r0 + 1u) * a.N + n] = bfloat(v1);
      out[ulong(first + r0 + 2u) * a.N + n] = bfloat(v2);
      out[ulong(first + r0 + 3u) * a.N + n] = bfloat(v3);
    }
  }
  for (; r0 + 2u <= count; r0 += 2u) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0 + 0u) * a.K);
    device const uint4* x1 = (device const uint4*)(act + ulong(first + r0 + 1u) * a.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s2_lo, s2_hi;
      k3_cpt_load_blk_scales(ws2, n, nb, b, sc_mode, s2_lo, s2_hi);
      const uint bo = b << 4u;
      float p0_lo = 0.0f, p0_hi = 0.0f, p1_lo = 0.0f, p1_hi = 0.0f;
      #pragma unroll
      for (uint g = 0u; g < 8u; ++g) {
        float4 fa, fb;
        sioq_v093_prq_decode8_f4(wp2[bo + g], tg_lut, fa, fb);
        p0_lo = k3_mxfp4_u32_f8(p0_lo, x0[bo + g], fa, fb);
        p1_lo = k3_mxfp4_u32_f8(p1_lo, x1[bo + g], fa, fb);
      }
      #pragma unroll
      for (uint g = 8u; g < 16u; ++g) {
        float4 fa, fb;
        sioq_v093_prq_decode8_f4(wp2[bo + g], tg_lut, fa, fb);
        p0_hi = k3_mxfp4_u32_f8(p0_hi, x0[bo + g], fa, fb);
        p1_hi = k3_mxfp4_u32_f8(p1_hi, x1[bo + g], fa, fb);
      }
      a0 = fma(p0_lo, s2_lo, a0); a0 = fma(p0_hi, s2_hi, a0);
      a1 = fma(p1_lo, s2_lo, a1); a1 = fma(p1_hi, s2_hi, a1);
    }
    const float v0 = k3_sioq_tree8(a0) * row_sc2, v1 = k3_sioq_tree8(a1) * row_sc2;
    if (c == 0u) {
      out[ulong(first + r0 + 0u) * a.N + n] = bfloat(v0);
      out[ulong(first + r0 + 1u) * a.N + n] = bfloat(v1);
    }
  }
  if (r0 < count) {
    device const uint4* x0 = (device const uint4*)(act + ulong(first + r0) * a.K);
    float a0 = 0.0f;
    for (uint b = c; b < nb; b += 8u) {
      float s2_lo, s2_hi;
      k3_cpt_load_blk_scales(ws2, n, nb, b, sc_mode, s2_lo, s2_hi);
      const uint bo = b << 4u;
      float p_lo = 0.0f, p_hi = 0.0f;
      #pragma unroll
      for (uint g = 0u; g < 8u; ++g) {
        float4 fa, fb;
        sioq_v093_prq_decode8_f4(wp2[bo + g], tg_lut, fa, fb);
        p_lo = k3_mxfp4_u32_f8(p_lo, x0[bo + g], fa, fb);
      }
      #pragma unroll
      for (uint g = 8u; g < 16u; ++g) {
        float4 fa, fb;
        sioq_v093_prq_decode8_f4(wp2[bo + g], tg_lut, fa, fb);
        p_hi = k3_mxfp4_u32_f8(p_hi, x0[bo + g], fa, fb);
      }
      a0 = fma(p_lo, s2_lo, a0);
      a0 = fma(p_hi, s2_hi, a0);
    }
    const float v0 = k3_sioq_tree8(a0) * row_sc2;
    if (c == 0u) out[ulong(first + r0) * a.N + n] = bfloat(v0);
  }
}
