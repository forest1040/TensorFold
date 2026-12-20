// Metal 4.1 NAX rank-64 loop controller gates (down + forget/gain/blend), fixed SK=4 across all M=1..1024.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#pragma METAL fp contract(off)

#define INK2_L_UNROLL _Pragma("clang loop unroll(full)")
constant uint INK2_L_H = 2304u;
constant uint INK2_L_RANK = 64u;
constant uint INK2_L_SCRATCH_STRIDE = 1024u * (2u * INK2_L_H + INK2_L_RANK);

struct Ink2LoopNaxArgs { uint rows, stride, roles; };

inline short2 ink2_l_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline void ink2_l_mma_16x32(thread vec<float, 8>& lo, thread vec<float, 8>& hi,
                             thread const vec<bfloat, 8>& a, thread const vec<bfloat, 8>& b0,
                             thread const vec<bfloat, 8>& b1) {
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  INK2_L_UNROLL for (short e = 0; e < 8; ++e) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  INK2_L_UNROLL for (short e = 0; e < 8; ++e) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

// Step 1: Norm h and m for 1..3 roles into scratch (supports up to 1024 rows).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_inkling2_loop_nax_norm(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    device bfloat* normalized [[buffer(6)]], constant Ink2LoopNaxArgs& a [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x, role = tg.z;
  if (row >= a.rows || role >= a.roles) return;
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device float* inputs[2] = { h + size_t(row) * INK2_L_H, m + size_t(row) * a.stride };
  threadgroup float sums[16], inverse[2];
  for (uint s = 0u; s < 2u; ++s) {
    float ss = 0.0f;
    for (uint d = t; d < INK2_L_H; d += 256u) {
      const float x = inputs[s][d];
      ss += x * x;
    }
    const float red = simd_sum(ss);
    if (lane == 0u) sums[s * 8u + (t >> 5u)] = red;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < 2u; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += sums[s * 8u + j];
      inverse[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + 1e-6f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* y = normalized + size_t(role) * INK2_L_SCRATCH_STRIDE + size_t(row) * (2u * INK2_L_H);
  for (uint d = t; d < INK2_L_H; d += 256u) {
    y[d] = bfloat(inputs[0][d] * inverse[0]);
    y[INK2_L_H + d] = bfloat(inputs[1][d] * inverse[1]);
  }
}

// Step 2: zeta[rows, 64] = bf16(normalized[rows, 4608] x down[64, 4608]^T).
// Grid: (2, ceil(rows/16), roles), 128 threads = 4 simdgroups (fixed SK=4 -> 1152 cols/sg).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_inkling2_loop_nax_down(
    const device bfloat* normalized [[buffer(0)]], const device bfloat* down0 [[buffer(1)]],
    const device bfloat* down1 [[buffer(2)]], const device bfloat* down2 [[buffer(3)]],
    device bfloat* zeta [[buffer(4)]], constant Ink2LoopNaxArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int K = 4608, SK = 4, K_SLICE = K / SK; // 1152 = 72 * 16
  const uint role = tg.z;
  const int row0 = int(tg.y) * 16;
  const int col0 = int(tg.x) * 32;
  if (role >= a.roles || row0 >= int(a.rows) || col0 >= int(INK2_L_RANK)) return;
  const int M = int(a.rows);
  const device bfloat* X = normalized + size_t(role) * INK2_L_SCRATCH_STRIDE;
  const device bfloat* W = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  const short2 home = ink2_l_home(ushort(lane));
  const device bfloat* r0 = X + size_t(min(row0 + int(home.y), M - 1)) * K;
  const device bfloat* r1 = X + size_t(min(row0 + int(home.y) + 8, M - 1)) * K;
  const device bfloat* Wp = W + size_t(col0) * K;
  const int k_begin = int(sg) * K_SLICE;
  const int k_end = k_begin + K_SLICE;

  vec<float, 8> acc0(0.0f), acc1(0.0f);
  for (int kk = k_begin; kk < k_end; kk += 32) {
    const device bfloat* p0 = Wp + int(home.y) * K + kk + int(home.x);
    const device bfloat* p1 = Wp + (16 + int(home.y)) * K + kk + int(home.x);
    vec<bfloat, 8> fa0(*(const device bfloat4*)(r0 + kk + int(home.x)),
                       *(const device bfloat4*)(r1 + kk + int(home.x)));
    vec<bfloat, 8> fa1(*(const device bfloat4*)(r0 + kk + 16 + int(home.x)),
                       *(const device bfloat4*)(r1 + kk + 16 + int(home.x)));
    vec<bfloat, 8> fb00(*(const device bfloat4*)(p0), *(const device bfloat4*)(p0 + 8 * K));
    vec<bfloat, 8> fb01(*(const device bfloat4*)(p1), *(const device bfloat4*)(p1 + 8 * K));
    vec<bfloat, 8> fb10(*(const device bfloat4*)(p0 + 16), *(const device bfloat4*)(p0 + 8 * K + 16));
    vec<bfloat, 8> fb11(*(const device bfloat4*)(p1 + 16), *(const device bfloat4*)(p1 + 8 * K + 16));
    ink2_l_mma_16x32(acc0, acc1, fa0, fb00, fb01);
    ink2_l_mma_16x32(acc0, acc1, fa1, fb10, fb11);
  }

  threadgroup float part[3][16][32];
  if (sg > 0u) {
    INK2_L_UNROLL for (short e = 0; e < 8; ++e) {
      part[sg - 1u][e][lane] = acc0[e];
      part[sg - 1u][8 + e][lane] = acc1[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    for (uint s = 0u; s < 3u; ++s) {
      INK2_L_UNROLL for (short e = 0; e < 8; ++e) {
        acc0[e] += part[s][e][lane];
        acc1[e] += part[s][8 + e][lane];
      }
    }
    device bfloat* Z = zeta + size_t(role) * INK2_L_SCRATCH_STRIDE;
    INK2_L_UNROLL for (short e = 0; e < 8; ++e) {
      const int rr = row0 + int(home.y) + (e >> 2) * 8;
      if (rr < M) {
        const int c0 = col0 + int(home.x) + (e & 3);
        Z[size_t(rr) * INK2_L_RANK + c0] = bfloat(acc0[e]);
        Z[size_t(rr) * INK2_L_RANK + c0 + 16] = bfloat(acc1[e]);
      }
    }
  }
}

// Step 3: fdot/gdot = zeta[rows, 64] x {forget, gain}[2304, 64]^T + 4-step blend.
// Grid: (72, ceil(rows/16), roles), 32 threads = 1 simdgroup (32 output cols x 16 rows).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_inkling2_loop_nax_blend(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* zeta [[buffer(6)]], const device bfloat* forget0 [[buffer(7)]],
    const device bfloat* forget1 [[buffer(8)]], const device bfloat* forget2 [[buffer(9)]],
    const device bfloat* gain0 [[buffer(10)]], const device bfloat* gain1 [[buffer(11)]],
    const device bfloat* gain2 [[buffer(12)]], device float* out0 [[buffer(13)]],
    device float* out1 [[buffer(14)]], device float* out2 [[buffer(15)]],
    constant Ink2LoopNaxArgs& a [[buffer(16)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint role = tg.z;
  const int row0 = int(tg.y) * 16;
  const int col0 = int(tg.x) * 32;
  if (role >= a.roles || row0 >= int(a.rows) || col0 >= int(INK2_L_H)) return;
  const int M = int(a.rows);
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* forget = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
  const device bfloat* gain = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
  device float* out = (role == 0u) ? out0 : ((role == 1u) ? out1 : out2);
  const device bfloat* Z = zeta + size_t(role) * INK2_L_SCRATCH_STRIDE;

  const short2 home = ink2_l_home(ushort(lane));
  const device bfloat* z0 = Z + size_t(min(row0 + int(home.y), M - 1)) * INK2_L_RANK;
  const device bfloat* z1 = Z + size_t(min(row0 + int(home.y) + 8, M - 1)) * INK2_L_RANK;
  const device bfloat* fp = forget + size_t(col0) * INK2_L_RANK;
  const device bfloat* gp = gain + size_t(col0) * INK2_L_RANK;

  vec<float, 8> f0(0.0f), f1(0.0f), g0(0.0f), g1(0.0f);
  INK2_L_UNROLL for (int kk = 0; kk < 64; kk += 16) {
    vec<bfloat, 8> za(*(const device bfloat4*)(z0 + kk + int(home.x)),
                      *(const device bfloat4*)(z1 + kk + int(home.x)));
    const device bfloat* fp0 = fp + int(home.y) * 64 + kk + int(home.x);
    const device bfloat* fp1 = fp + (16 + int(home.y)) * 64 + kk + int(home.x);
    const device bfloat* gp0 = gp + int(home.y) * 64 + kk + int(home.x);
    const device bfloat* gp1 = gp + (16 + int(home.y)) * 64 + kk + int(home.x);
    vec<bfloat, 8> wf0(*(const device bfloat4*)(fp0), *(const device bfloat4*)(fp0 + 8 * 64));
    vec<bfloat, 8> wf1(*(const device bfloat4*)(fp1), *(const device bfloat4*)(fp1 + 8 * 64));
    vec<bfloat, 8> wg0(*(const device bfloat4*)(gp0), *(const device bfloat4*)(gp0 + 8 * 64));
    vec<bfloat, 8> wg1(*(const device bfloat4*)(gp1), *(const device bfloat4*)(gp1 + 8 * 64));
    ink2_l_mma_16x32(f0, f1, za, wf0, wf1);
    ink2_l_mma_16x32(g0, g1, za, wg0, wg1);
  }

  INK2_L_UNROLL for (short e = 0; e < 8; ++e) {
    const int rr = row0 + int(home.y) + (e >> 2) * 8;
    if (rr < M) {
      const int d0 = col0 + int(home.x) + (e & 3);
      const int d1 = d0 + 16;
      const size_t h_off = size_t(rr) * INK2_L_H;
      const size_t m_off = size_t(rr) * a.stride;
      {
        const float fv = precise::tanh(f0[e]), gv = precise::tanh(g0[e]);
        const float keep = 1.0f - fv;
        const float left = keep * h[h_off + d0];
        const float right = gv * m[m_off + d0];
        out[h_off + d0] = left + right;
      }
      {
        const float fv = precise::tanh(f1[e]), gv = precise::tanh(g1[e]);
        const float keep = 1.0f - fv;
        const float left = keep * h[h_off + d1];
        const float right = gv * m[m_off + d1];
        out[h_off + d1] = left + right;
      }
    }
  }
}

struct Ink2LoopMsgArgs { uint rows; };

// Fast single-read cross-pass message attention: 1 TG per row stages normalized bank0 & bank1
// ONCE in 18 KiB TGEM (eliminating 144x redundant DRAM re-reads) and writes coalesced float4s.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_inkling2_loop_messages_fast(
    const device bfloat* bank0 [[buffer(0)]], const device bfloat* bank1 [[buffer(1)]],
    const device float* q_mlp [[buffer(2)]], const device float* kv [[buffer(3)]],
    device float* out [[buffer(4)]], constant Ink2LoopMsgArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  constexpr uint H = 2304u;
  constexpr uint H4 = H / 4u; // 576 float4s
  constexpr float EPS = 1e-6f;
  constexpr float SCALE = 0x1.555556p-6f; // binary32(1 / 48)
  threadgroup float b0[H], b1[H];
  threadgroup float sums[16], inv[2];
  threadgroup float w0[48], w1[48];

  const device bfloat4* src0 = (const device bfloat4*)(bank0 + size_t(row) * H);
  const device bfloat4* src1 = (const device bfloat4*)(bank1 + size_t(row) * H);
  float ss0 = 0.0f, ss1 = 0.0f;
  for (uint i = t; i < H4; i += 256u) {
    const float4 v0 = float4(src0[i]);
    const float4 v1 = float4(src1[i]);
    ss0 += dot(v0, v0);
    ss1 += dot(v1, v1);
    *(threadgroup float4*)(b0 + i * 4u) = v0;
    *(threadgroup float4*)(b1 + i * 4u) = v1;
  }
  const float r0 = simd_sum(ss0), r1 = simd_sum(ss1);
  if (lane == 0u) {
    sums[sg] = r0;
    sums[8u + sg] = r1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float t0 = 0.0f, t1 = 0.0f;
    for (uint j = 0u; j < 8u; ++j) { t0 += sums[j]; t1 += sums[8u + j]; }
    inv[0] = precise::rsqrt(precise::divide(t0, 2304.0f) + EPS);
    inv[1] = precise::rsqrt(precise::divide(t1, 2304.0f) + EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv0 = inv[0], inv1 = inv[1];
  for (uint i = t; i < H4; i += 256u) {
    *(threadgroup float4*)(b0 + i * 4u) *= inv0;
    *(threadgroup float4*)(b1 + i * 4u) *= inv1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 8 simdgroups x 6 entries = 48 entries; each simdgroup computes both bank dots for its 6 entries.
  for (uint k = 0u; k < 6u; ++k) {
    const uint entry = sg * 6u + k;
    const uint layer = entry >> 2u;
    const uint role = entry & 3u;
    const device float* queries = (role == 0u || role == 3u) ? q_mlp : kv;
    const device float4* qv = (const device float4*)(queries + size_t(2u * layer + (role >= 2u ? 1u : 0u)) * H);
    float d0 = 0.0f, d1 = 0.0f;
    for (uint i = lane; i < H4; i += 32u) {
      const float4 q = qv[i];
      d0 += dot(q, *(threadgroup const float4*)(b0 + i * 4u));
      d1 += dot(q, *(threadgroup const float4*)(b1 + i * 4u));
    }
    const float s0 = simd_sum(d0) * SCALE;
    const float s1 = simd_sum(d1) * SCALE;
    if (lane == 0u) {
      const float peak = max(s0, s1);
      const float e0 = precise::exp(s0 - peak);
      const float e1 = precise::exp(s1 - peak);
      const float den = e0 + e1;
      w0[entry] = precise::divide(e0, den);
      w1[entry] = precise::divide(e1, den);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float4* dst_base = (device float4*)(out + size_t(row) * 48u * H);
  for (uint entry = 0u; entry < 48u; ++entry) {
    const float a0 = w0[entry], a1 = w1[entry];
    device float4* dst = dst_base + size_t(entry) * H4;
    for (uint i = t; i < H4; i += 256u) {
      dst[i] = a0 * (*(threadgroup const float4*)(b0 + i * 4u)) + a1 * (*(threadgroup const float4*)(b1 + i * 4u));
    }
  }
}
