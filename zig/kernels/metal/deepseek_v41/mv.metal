// DeepSeek V4.1 small matvecs: an output is 32 lane chains of FMAs over K in steps of 32, then one butterfly.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

struct TfDsv41MvArgs {
  uint k, n, rows;
};

inline float tf_dsv41_mv_x(bfloat v) {
  const float f = float(v);
  return (TF_CTL == 1 && !isfinite(f)) ? 0.0f : f;
}

inline float tf_dsv41_mv_step(float acc, float x, float w) {
  const float r = fma(x, w, acc);
  return TF_CTL == 3 ? float(half(r)) : r;
}

inline float tf_dsv41_mv_tree(float v) {
  for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
  return v;
}

#define TF_MV_STEP4_ROW(R, A0, A1, A2, A3) do { \
  const device bfloat* xp = X + ulong(r0 + (R)) * a.k + i; \
  const float x0 = tf_dsv41_mv_x(xp[0]); \
  const float x1 = tf_dsv41_mv_x(xp[32u]); \
  const float x2 = tf_dsv41_mv_x(xp[64u]); \
  const float x3 = tf_dsv41_mv_x(xp[96u]); \
  A0 = tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(A0, x0, w0.x), x1, w0.y), x2, w0.z), x3, w0.w); \
  if (NB > 1u) A1 = tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(A1, x0, w1.x), x1, w1.y), x2, w1.z), x3, w1.w); \
  if (NB > 2u) A2 = tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(A2, x0, w2.x), x1, w2.y), x2, w2.z), x3, w2.w); \
  if (NB > 3u) A3 = tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(A3, x0, w3.x), x1, w3.y), x2, w3.z), x3, w3.w); \
} while (0)

template <typename W, typename T, uint RT, uint NB, uint U, bool SMALL>
struct TfMvBody {
  __attribute__((always_inline)) static inline void run(
      const device bfloat* X, const device W* Wt, device T* Y,
      constant TfDsv41MvArgs& a, uint2 tg, uint lane) {
    const uint n0 = tg.x * NB, r0 = tg.y * RT;
    const uint cols = min(NB, a.n - n0), live = min(RT, a.rows - r0);
    float acc[NB][RT];
    for (uint nb = 0; nb < NB; ++nb)
      for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;
    uint i = lane;
    if (TF_CTL != 2) {
      for (; i + 32u * (U - 1) < a.k; i += 32u * U) {
        float w[U][NB];
        for (uint u = 0; u < U; ++u)
          for (uint nb = 0; nb < NB; ++nb) w[u][nb] = nb < cols ? float(Wt[ulong(n0 + nb) * a.k + i + 32u * u]) : 0.0f;
        for (uint r = 0; r < RT; ++r) {
          if (r >= live) break;
          float x[U];
          for (uint u = 0; u < U; ++u) x[u] = tf_dsv41_mv_x(X[ulong(r0 + r) * a.k + i + 32u * u]);
          for (uint u = 0; u < U; ++u)
            for (uint nb = 0; nb < NB; ++nb) acc[nb][r] = tf_dsv41_mv_step(acc[nb][r], x[u], w[u][nb]);
        }
      }
    }
    for (; i < a.k; i += 32u) {
      if (TF_CTL == 2 && i - lane + 32u > a.k) break;
      float w[NB];
      for (uint nb = 0; nb < NB; ++nb) w[nb] = nb < cols ? float(Wt[ulong(n0 + nb) * a.k + i]) : 0.0f;
      for (uint r = 0; r < RT; ++r) {
        if (r >= live) break;
        const float x = tf_dsv41_mv_x(X[ulong(r0 + r) * a.k + i]);
        for (uint nb = 0; nb < NB; ++nb) acc[nb][r] = tf_dsv41_mv_step(acc[nb][r], x, w[nb]);
      }
    }
    for (uint r = 0; r < RT; ++r) {
      if (r >= live) break;
      for (uint nb = 0; nb < NB; ++nb) {
        const float v = tf_dsv41_mv_tree(acc[nb][r]);
        if (lane == 0 && nb < cols) Y[ulong(r0 + r) * a.n + n0 + nb] = T(v);
      }
    }
  }
};

template <typename W, typename T, uint RT, uint NB, uint U>
struct TfMvBody<W, T, RT, NB, U, true> {
  __attribute__((always_inline)) static inline void run(
      const device bfloat* X, const device W* Wt, device T* Y,
      constant TfDsv41MvArgs& a, uint2 tg, uint lane) {
    const uint n0 = tg.x * NB, r0 = tg.y * RT;
    const uint cols = min(NB, a.n - n0), live = min(RT, a.rows - r0);
    const device W* wp0 = Wt + ulong(n0) * a.k;
    const device W* wp1 = (NB > 1u && 1u < cols) ? (Wt + ulong(n0 + 1u) * a.k) : wp0;
    const device W* wp2 = (NB > 2u && 2u < cols) ? (Wt + ulong(n0 + 2u) * a.k) : wp0;
    const device W* wp3 = (NB > 3u && 3u < cols) ? (Wt + ulong(n0 + 3u) * a.k) : wp0;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    uint i = lane;
    if (TF_CTL != 2) {
      for (; i + 96u < a.k; i += 128u) {
        const float4 w0 = (0u < cols) ? float4(float(wp0[i]), float(wp0[i + 32u]), float(wp0[i + 64u]), float(wp0[i + 96u])) : float4(0.0f);
        const float4 w1 = (NB > 1u && 1u < cols) ? float4(float(wp1[i]), float(wp1[i + 32u]), float(wp1[i + 64u]), float(wp1[i + 96u])) : float4(0.0f);
        const float4 w2 = (NB > 2u && 2u < cols) ? float4(float(wp2[i]), float(wp2[i + 32u]), float(wp2[i + 64u]), float(wp2[i + 96u])) : float4(0.0f);
        const float4 w3 = (NB > 3u && 3u < cols) ? float4(float(wp3[i]), float(wp3[i + 32u]), float(wp3[i + 64u]), float(wp3[i + 96u])) : float4(0.0f);
        if (0u < live) TF_MV_STEP4_ROW(0u, a0.x, a1.x, a2.x, a3.x);
        if (RT > 1u && 1u < live) TF_MV_STEP4_ROW(1u, a0.y, a1.y, a2.y, a3.y);
        if (RT > 2u && 2u < live) TF_MV_STEP4_ROW(2u, a0.z, a1.z, a2.z, a3.z);
        if (RT > 3u && 3u < live) TF_MV_STEP4_ROW(3u, a0.w, a1.w, a2.w, a3.w);
      }
    }
    for (; i < a.k; i += 32u) {
      if (TF_CTL == 2 && i - lane + 32u > a.k) break;
      const float w0 = (0u < cols) ? float(wp0[i]) : 0.0f;
      const float w1 = (NB > 1u && 1u < cols) ? float(wp1[i]) : 0.0f;
      const float w2 = (NB > 2u && 2u < cols) ? float(wp2[i]) : 0.0f;
      const float w3 = (NB > 3u && 3u < cols) ? float(wp3[i]) : 0.0f;
      if (0u < live) {
        const float x = tf_dsv41_mv_x(X[ulong(r0) * a.k + i]);
        a0.x = tf_dsv41_mv_step(a0.x, x, w0);
        if (NB > 1u) a1.x = tf_dsv41_mv_step(a1.x, x, w1);
        if (NB > 2u) a2.x = tf_dsv41_mv_step(a2.x, x, w2);
        if (NB > 3u) a3.x = tf_dsv41_mv_step(a3.x, x, w3);
      }
      if (RT > 1u && 1u < live) {
        const float x = tf_dsv41_mv_x(X[ulong(r0 + 1u) * a.k + i]);
        a0.y = tf_dsv41_mv_step(a0.y, x, w0);
        if (NB > 1u) a1.y = tf_dsv41_mv_step(a1.y, x, w1);
        if (NB > 2u) a2.y = tf_dsv41_mv_step(a2.y, x, w2);
        if (NB > 3u) a3.y = tf_dsv41_mv_step(a3.y, x, w3);
      }
      if (RT > 2u && 2u < live) {
        const float x = tf_dsv41_mv_x(X[ulong(r0 + 2u) * a.k + i]);
        a0.z = tf_dsv41_mv_step(a0.z, x, w0);
        if (NB > 1u) a1.z = tf_dsv41_mv_step(a1.z, x, w1);
        if (NB > 2u) a2.z = tf_dsv41_mv_step(a2.z, x, w2);
        if (NB > 3u) a3.z = tf_dsv41_mv_step(a3.z, x, w3);
      }
      if (RT > 3u && 3u < live) {
        const float x = tf_dsv41_mv_x(X[ulong(r0 + 3u) * a.k + i]);
        a0.w = tf_dsv41_mv_step(a0.w, x, w0);
        if (NB > 1u) a1.w = tf_dsv41_mv_step(a1.w, x, w1);
        if (NB > 2u) a2.w = tf_dsv41_mv_step(a2.w, x, w2);
        if (NB > 3u) a3.w = tf_dsv41_mv_step(a3.w, x, w3);
      }
    }
    #define TF_MV_OUT_R(R, V0, V1, V2, V3) do { \
      const float r0v = tf_dsv41_mv_tree(V0); \
      if (lane == 0u && 0u < cols) Y[ulong(r0 + (R)) * a.n + n0] = T(r0v); \
      if (NB > 1u) { const float rv = tf_dsv41_mv_tree(V1); if (lane == 0u && 1u < cols) Y[ulong(r0 + (R)) * a.n + n0 + 1u] = T(rv); } \
      if (NB > 2u) { const float rv = tf_dsv41_mv_tree(V2); if (lane == 0u && 2u < cols) Y[ulong(r0 + (R)) * a.n + n0 + 2u] = T(rv); } \
      if (NB > 3u) { const float rv = tf_dsv41_mv_tree(V3); if (lane == 0u && 3u < cols) Y[ulong(r0 + (R)) * a.n + n0 + 3u] = T(rv); } \
    } while (0)
    if (0u < live) TF_MV_OUT_R(0u, a0.x, a1.x, a2.x, a3.x);
    if (RT > 1u && 1u < live) TF_MV_OUT_R(1u, a0.y, a1.y, a2.y, a3.y);
    if (RT > 2u && 2u < live) TF_MV_OUT_R(2u, a0.z, a1.z, a2.z, a3.z);
    if (RT > 3u && 3u < live) TF_MV_OUT_R(3u, a0.w, a1.w, a2.w, a3.w);
    #undef TF_MV_OUT_R
  }
};

// Zero-alloca SSA specialization for RT == 8 or RT == 16, NB == 2 (c=8 / c=16 decode, 0-ULP bit-exact).
template <typename W, typename T, uint RT, uint U>
struct TfMvBody<W, T, RT, 2u, U, false> {
  __attribute__((always_inline)) static inline void run(
      const device bfloat* X, const device W* Wt, device T* Y,
      constant TfDsv41MvArgs& a, uint2 tg, uint lane) {
    const uint n0 = tg.x * 2u, r0 = tg.y * RT;
    const uint cols = min(2u, a.n - n0), live = min(RT, a.rows - r0);
    const device W* wp0 = Wt + ulong(n0) * a.k;
    const device W* wp1 = (1u < cols) ? (Wt + ulong(n0 + 1u) * a.k) : wp0;
    float4 c0_0 = float4(0.0f), c0_1 = float4(0.0f), c0_2 = float4(0.0f), c0_3 = float4(0.0f);
    float4 c1_0 = float4(0.0f), c1_1 = float4(0.0f), c1_2 = float4(0.0f), c1_3 = float4(0.0f);
    #define TF_MV2_STEP4(R, A0, A1) do { \
      const device bfloat* xp = X + ulong(r0 + (R)) * a.k + i; \
      const float x0 = tf_dsv41_mv_x(xp[0]); \
      const float x1 = tf_dsv41_mv_x(xp[32u]); \
      const float x2 = tf_dsv41_mv_x(xp[64u]); \
      const float x3 = tf_dsv41_mv_x(xp[96u]); \
      A0 = tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(A0, x0, w0.x), x1, w0.y), x2, w0.z), x3, w0.w); \
      A1 = tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(tf_dsv41_mv_step(A1, x0, w1.x), x1, w1.y), x2, w1.z), x3, w1.w); \
    } while (0)
    #define TF_MV2_STEP1(R, A0, A1) do { \
      const float x = tf_dsv41_mv_x(X[ulong(r0 + (R)) * a.k + i]); \
      A0 = tf_dsv41_mv_step(A0, x, w0); \
      A1 = tf_dsv41_mv_step(A1, x, w1); \
    } while (0)
    uint i = lane;
    if (TF_CTL != 2) {
      for (; i + 96u < a.k; i += 128u) {
        const float4 w0 = (0u < cols) ? float4(float(wp0[i]), float(wp0[i + 32u]), float(wp0[i + 64u]), float(wp0[i + 96u])) : float4(0.0f);
        const float4 w1 = (1u < cols) ? float4(float(wp1[i]), float(wp1[i + 32u]), float(wp1[i + 64u]), float(wp1[i + 96u])) : float4(0.0f);
        if (0u < live) TF_MV2_STEP4(0u, c0_0.x, c1_0.x);
        if (1u < live) TF_MV2_STEP4(1u, c0_0.y, c1_0.y);
        if (2u < live) TF_MV2_STEP4(2u, c0_0.z, c1_0.z);
        if (3u < live) TF_MV2_STEP4(3u, c0_0.w, c1_0.w);
        if (4u < live) TF_MV2_STEP4(4u, c0_1.x, c1_1.x);
        if (5u < live) TF_MV2_STEP4(5u, c0_1.y, c1_1.y);
        if (6u < live) TF_MV2_STEP4(6u, c0_1.z, c1_1.z);
        if (7u < live) TF_MV2_STEP4(7u, c0_1.w, c1_1.w);
        if (RT > 8u && 8u < live) TF_MV2_STEP4(8u, c0_2.x, c1_2.x);
        if (RT > 8u && 9u < live) TF_MV2_STEP4(9u, c0_2.y, c1_2.y);
        if (RT > 8u && 10u < live) TF_MV2_STEP4(10u, c0_2.z, c1_2.z);
        if (RT > 8u && 11u < live) TF_MV2_STEP4(11u, c0_2.w, c1_2.w);
        if (RT > 8u && 12u < live) TF_MV2_STEP4(12u, c0_3.x, c1_3.x);
        if (RT > 8u && 13u < live) TF_MV2_STEP4(13u, c0_3.y, c1_3.y);
        if (RT > 8u && 14u < live) TF_MV2_STEP4(14u, c0_3.z, c1_3.z);
        if (RT > 8u && 15u < live) TF_MV2_STEP4(15u, c0_3.w, c1_3.w);
      }
    }
    for (; i < a.k; i += 32u) {
      if (TF_CTL == 2 && i - lane + 32u > a.k) break;
      const float w0 = (0u < cols) ? float(wp0[i]) : 0.0f;
      const float w1 = (1u < cols) ? float(wp1[i]) : 0.0f;
      if (0u < live) TF_MV2_STEP1(0u, c0_0.x, c1_0.x);
      if (1u < live) TF_MV2_STEP1(1u, c0_0.y, c1_0.y);
      if (2u < live) TF_MV2_STEP1(2u, c0_0.z, c1_0.z);
      if (3u < live) TF_MV2_STEP1(3u, c0_0.w, c1_0.w);
      if (4u < live) TF_MV2_STEP1(4u, c0_1.x, c1_1.x);
      if (5u < live) TF_MV2_STEP1(5u, c0_1.y, c1_1.y);
      if (6u < live) TF_MV2_STEP1(6u, c0_1.z, c1_1.z);
      if (7u < live) TF_MV2_STEP1(7u, c0_1.w, c1_1.w);
      if (RT > 8u && 8u < live) TF_MV2_STEP1(8u, c0_2.x, c1_2.x);
      if (RT > 8u && 9u < live) TF_MV2_STEP1(9u, c0_2.y, c1_2.y);
      if (RT > 8u && 10u < live) TF_MV2_STEP1(10u, c0_2.z, c1_2.z);
      if (RT > 8u && 11u < live) TF_MV2_STEP1(11u, c0_2.w, c1_2.w);
      if (RT > 8u && 12u < live) TF_MV2_STEP1(12u, c0_3.x, c1_3.x);
      if (RT > 8u && 13u < live) TF_MV2_STEP1(13u, c0_3.y, c1_3.y);
      if (RT > 8u && 14u < live) TF_MV2_STEP1(14u, c0_3.z, c1_3.z);
      if (RT > 8u && 15u < live) TF_MV2_STEP1(15u, c0_3.w, c1_3.w);
    }
    #undef TF_MV2_STEP4
    #undef TF_MV2_STEP1
    #define TF_MV2_OUT(R, V0, V1) do { \
      const float r0v = tf_dsv41_mv_tree(V0); \
      if (lane == 0u && 0u < cols) Y[ulong(r0 + (R)) * a.n + n0] = T(r0v); \
      const float r1v = tf_dsv41_mv_tree(V1); \
      if (lane == 0u && 1u < cols) Y[ulong(r0 + (R)) * a.n + n0 + 1u] = T(r1v); \
    } while (0)
    if (0u < live) TF_MV2_OUT(0u, c0_0.x, c1_0.x);
    if (1u < live) TF_MV2_OUT(1u, c0_0.y, c1_0.y);
    if (2u < live) TF_MV2_OUT(2u, c0_0.z, c1_0.z);
    if (3u < live) TF_MV2_OUT(3u, c0_0.w, c1_0.w);
    if (4u < live) TF_MV2_OUT(4u, c0_1.x, c1_1.x);
    if (5u < live) TF_MV2_OUT(5u, c0_1.y, c1_1.y);
    if (6u < live) TF_MV2_OUT(6u, c0_1.z, c1_1.z);
    if (7u < live) TF_MV2_OUT(7u, c0_1.w, c1_1.w);
    if (RT > 8u && 8u < live) TF_MV2_OUT(8u, c0_2.x, c1_2.x);
    if (RT > 8u && 9u < live) TF_MV2_OUT(9u, c0_2.y, c1_2.y);
    if (RT > 8u && 10u < live) TF_MV2_OUT(10u, c0_2.z, c1_2.z);
    if (RT > 8u && 11u < live) TF_MV2_OUT(11u, c0_2.w, c1_2.w);
    if (RT > 8u && 12u < live) TF_MV2_OUT(12u, c0_3.x, c1_3.x);
    if (RT > 8u && 13u < live) TF_MV2_OUT(13u, c0_3.y, c1_3.y);
    if (RT > 8u && 14u < live) TF_MV2_OUT(14u, c0_3.z, c1_3.z);
    if (RT > 8u && 15u < live) TF_MV2_OUT(15u, c0_3.w, c1_3.w);
    #undef TF_MV2_OUT
  }
};

// A simdgroup: NB columns by RT rows, one weight load shared by the rows; zero-alloca SSA path for RT<=4, NB<=4 and RT<=16, NB==2.
template <typename W, typename T, uint RT, uint NB, uint U>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_mv(
    const device bfloat* X [[buffer(0)]], const device W* Wt [[buffer(1)]], device T* Y [[buffer(2)]],
    constant TfDsv41MvArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  TfMvBody<W, T, RT, NB, U, (RT <= 4u && NB <= 4u)>::run(X, Wt, Y, a, tg, lane);
  if (TF_CTL == 4 && lane == 0 && tg.x == 0 && tg.y == 0) Y[ulong(a.rows) * a.n] = T(1.0f);
}

#define TF_MV(W, WN, T, TN, RT, NB, U) \
  template [[host_name("tf_dsv41_mv_" WN "_" TN "_r" #RT "c" #NB)]] [[kernel]] decltype(tf_dsv41_mv<W, T, RT, NB, U>) \
      tf_dsv41_mv<W, T, RT, NB, U>;
// The launch geometries (rows by columns a simdgroup); each output's lane chains and butterfly are the same in all.
// ds4 #1394 Metal 3.2 SIMD multi-column (NB=4) tiers share X across 4 columns per simdgroup (0-ULP bit-exact).
#define TF_MV_TIERS(W, WN, T, TN) \
  TF_MV(W, WN, T, TN, 1, 1, 32)   \
  TF_MV(W, WN, T, TN, 2, 1, 16)   \
  TF_MV(W, WN, T, TN, 4, 1, 16)   \
  TF_MV(W, WN, T, TN, 4, 2, 16)   \
  TF_MV(W, WN, T, TN, 8, 2, 16)   \
  TF_MV(W, WN, T, TN, 16, 2, 16)  \
  TF_MV(W, WN, T, TN, 1, 4, 16)   \
  TF_MV(W, WN, T, TN, 2, 4, 16)   \
  TF_MV(W, WN, T, TN, 4, 4, 8)
TF_MV_TIERS(bfloat, "bf16w", float, "f32o")
TF_MV_TIERS(bfloat, "bf16w", bfloat, "bf16o")
TF_MV_TIERS(float, "f32w", float, "f32o")
TF_MV_TIERS(float, "f32w", bfloat, "bf16o")
