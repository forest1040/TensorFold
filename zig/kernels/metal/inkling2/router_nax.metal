// Metal 4.1 NAX router scores (fixed SK=4 across all M=1..1024) + per-lane register top-8.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#pragma METAL fp contract(off)

#define INK2_R_UNROLL _Pragma("clang loop unroll(full)")

struct Ink2RouteNaxArgs { uint rows; };

inline float ink2_r_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline short2 ink2_r_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline void ink2_r_mma_16x32(thread vec<float, 8>& lo, thread vec<float, 8>& hi,
                             thread const vec<bfloat, 8>& a, thread const vec<bfloat, 8>& b0,
                             thread const vec<bfloat, 8>& b1) {
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  INK2_R_UNROLL for (short e = 0; e < 8; ++e) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  INK2_R_UNROLL for (short e = 0; e < 8; ++e) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

// Grid: (4, ceil(rows/16), 1), 128 threads = 4 simdgroups (fixed SK=4 over K=2304 -> 576 cols/sg).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_inkling2_router_nax_scores(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device float* scores [[buffer(2)]], constant Ink2RouteNaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int K = 2304, N = 128, SK = 4, K_SLICE = K / SK; // 576 = 36 * 16
  const int row0 = int(tg.y) * 16;
  const int col0 = int(tg.x) * 32;
  if (row0 >= int(a.rows) || col0 >= N) return;
  const int M = int(a.rows);
  const short2 home = ink2_r_home(ushort(lane));
  const device bfloat* r0 = X + size_t(min(row0 + int(home.y), M - 1)) * K;
  const device bfloat* r1 = X + size_t(min(row0 + int(home.y) + 8, M - 1)) * K;
  const device bfloat* Wp = W + size_t(col0) * K;
  const int k_begin = int(sg) * K_SLICE;
  const int k_end = k_begin + K_SLICE;

  vec<float, 8> acc0(0.0f), acc1(0.0f);
  for (int kk = k_begin; kk < k_end; kk += 32) {
    const device bfloat* p0 = Wp + (int(home.y)) * K + kk + int(home.x);
    const device bfloat* p1 = Wp + (16 + int(home.y)) * K + kk + int(home.x);
    vec<bfloat, 8> fa0(*(const device bfloat4*)(r0 + kk + int(home.x)),
                       *(const device bfloat4*)(r1 + kk + int(home.x)));
    vec<bfloat, 8> fa1(*(const device bfloat4*)(r0 + kk + 16 + int(home.x)),
                       *(const device bfloat4*)(r1 + kk + 16 + int(home.x)));
    vec<bfloat, 8> fb00(*(const device bfloat4*)(p0), *(const device bfloat4*)(p0 + 8 * K));
    vec<bfloat, 8> fb01(*(const device bfloat4*)(p1), *(const device bfloat4*)(p1 + 8 * K));
    vec<bfloat, 8> fb10(*(const device bfloat4*)(p0 + 16), *(const device bfloat4*)(p0 + 8 * K + 16));
    vec<bfloat, 8> fb11(*(const device bfloat4*)(p1 + 16), *(const device bfloat4*)(p1 + 8 * K + 16));
    ink2_r_mma_16x32(acc0, acc1, fa0, fb00, fb01);
    ink2_r_mma_16x32(acc0, acc1, fa1, fb10, fb11);
  }

  threadgroup float part[3][16][32];
  if (sg > 0u) {
    INK2_R_UNROLL for (short e = 0; e < 8; ++e) {
      part[sg - 1u][e][lane] = acc0[e];
      part[sg - 1u][8 + e][lane] = acc1[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint s = 0u; s < 3u; ++s) {
      INK2_R_UNROLL for (short e = 0; e < 8; ++e) {
        acc0[e] += part[s][e][lane];
        acc1[e] += part[s][8 + e][lane];
      }
    }
    INK2_R_UNROLL for (short e = 0; e < 8; ++e) {
      const int rr = row0 + int(home.y) + (e >> 2) * 8;
      if (rr < M) {
        const int c0 = col0 + int(home.x) + (e & 3);
        scores[size_t(rr) * N + c0] = ink2_r_sigmoid(acc0[e]);
        scores[size_t(rr) * N + c0 + 16] = ink2_r_sigmoid(acc1[e]);
      }
    }
  }
}

// Per-lane 4-register top-8 selection (DankAttn #10): 1 simdgroup (32 threads) per row, zero TGEM barriers.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_inkling2_router_topk8_fast(
    const device float* scores [[buffer(0)]], const device float* bias [[buffer(1)]],
    device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
    constant Ink2RouteNaxArgs& a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device float* s_row = scores + size_t(row) * 128u;
  float sc[4], ky[4];
  uint id[4];
  bool any_nan = false;
  INK2_R_UNROLL for (uint j = 0u; j < 4u; ++j) {
    const uint e = j * 32u + lane;
    sc[j] = s_row[e];
    ky[j] = sc[j] + bias[e];
    id[j] = e;
    any_nan = any_nan || isnan(ky[j]);
  }
  any_nan = simd_any(any_nan);

  uint picked[8];
  float chosen[8];
  if (any_nan) {
    // Exact NaN fallback matching tf_inkling2_route_select (lane 0 only).
    if (lane == 0u) {
      bool used[128] = {};
      for (uint j = 0u; j < 8u; ++j) {
        uint best = 128u;
        for (uint e = 0u; e < 128u; ++e) if (!used[e]) {
          if (best == 128u || s_row[e] + bias[e] > s_row[best] + bias[best]) best = e;
        }
        used[best] = true; picked[j] = best; chosen[j] = s_row[best];
      }
    }
  } else {
    for (uint k = 0u; k < 8u; ++k) {
      float bk = -INFINITY;
      float bs = 0.0f;
      uint bi = 128u;
      INK2_R_UNROLL for (uint j = 0u; j < 4u; ++j) {
        if (ky[j] > bk || (ky[j] == bk && id[j] < bi)) {
          bk = ky[j]; bs = sc[j]; bi = id[j];
        }
      }
      INK2_R_UNROLL for (ushort off = 16; off > 0; off >>= 1) {
        const float ok = simd_shuffle_xor(bk, off);
        const float os = simd_shuffle_xor(bs, off);
        const uint oi = simd_shuffle_xor(bi, off);
        if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bs = os; bi = oi; }
      }
      picked[k] = bi;
      chosen[k] = bs;
      INK2_R_UNROLL for (uint j = 0u; j < 4u; ++j) {
        if (id[j] == bi) ky[j] = -INFINITY;
      }
    }
  }

  if (lane == 0u) {
    // Sort in ascending expert index for deterministic combine.
    for (uint j = 1u; j < 8u; ++j) {
      const uint tid_e = picked[j];
      const float tsc = chosen[j];
      uint k = j;
      while (k > 0u && picked[k - 1u] > tid_e) {
        picked[k] = picked[k - 1u];
        chosen[k] = chosen[k - 1u];
        --k;
      }
      picked[k] = tid_e;
      chosen[k] = tsc;
    }
    float den = 1e-20f;
    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    for (uint j = 0u; j < 8u; ++j) {
      ids[size_t(row) * 8u + j] = picked[j];
      weights[size_t(row) * 8u + j] = precise::divide(chosen[j], den) * 8.0f;
    }
  }
}
