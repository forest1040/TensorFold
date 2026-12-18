// SiOQ v0.9 Round-1 Tuned Metal kernels for Full GLM-5.3 (glm_ax) on Apple Silicon Metal 4.1 NAX.
//
// Round-1 zero-quality-loss decode optimizations:
//  - Parallel multi-TG H128 & HWIDE activation rotation outputting half4 Xrot (2x smaller L1/L2 footprint;
//    11-bit fp16 mantissa > 8-bit bf16 input; all dots/accumulators stay FP32)
//  - 4 rows/simdgroup (16 rows/TG) HI8 decode for R=1..2 on large N (>=6144), 2 rows/sg for R=3..8 / small N
//  - 4.4x faster byte-swizzled uchar4 nibble unpack (as_type<uchar4>(w & 0x0F0F0F0Fu))
//  - Sequential 1-matrix-at-a-time unpack in MoE GLU/Down (4x lower register pressure -> higher occupancy)
//  - Full single-pass M=1..8 owner/member expert deduplication (0 DRAM re-reads for rows=1..8, 0-ULP MTP==PLAIN)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GxSioqArgs {
  uint rows;
  uint n;
  uint k;
  uint topk;
  uint heads;
  uint in_stride;
  uint out_stride;
  uint pad0;
};

struct GxRotArgs {
  uint rows;
  uint k;
  uint ldx;
  uint rot_width;
};

constant float GX_INV_SQRT128 = 0.08838834764831845f;

inline void gx_fwht128_simd(thread float (&v)[4], uint lane) {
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
  #pragma unroll
  for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
    const bool hi = (lane & mask) != 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = simd_shuffle_xor(v[i], mask);
      v[i] = hi ? (other - v[i]) : (v[i] + other);
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= GX_INV_SQRT128;
}

// 0a. Fast parallel H128 decode activation rotation -> half4 XROT (ZERO TGEM, ZERO barrier!)
// Grid: (k / 128, rows, 1), TG: (32, 1, 1)
[[kernel]] void gx_sioq_act_rot_h128_f16(
    const device bfloat* X         [[buffer(0)]],
    const device int8_t* rot_signs [[buffer(1)]],
    device half*         XROT      [[buffer(2)]],
    constant GxRotArgs&  a         [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint row = tgid.y;
  const uint off = (blk << 7u) + (lane << 2u);
  if (row >= a.rows || off >= a.k) return;
  const bfloat4 xv = *(const device bfloat4*)(X + size_t(row) * a.ldx + off);
  const char4 sv   = *(const device char4*)(rot_signs + off);
  float v[4] = {
    float(xv.x) * float(sv.x),
    float(xv.y) * float(sv.y),
    float(xv.z) * float(sv.z),
    float(xv.w) * float(sv.w),
  };
  gx_fwht128_simd(v, lane);
  *(device half4*)(XROT + size_t(row) * a.k + off) = half4(v[0], v[1], v[2], v[3]);
}

// 0b. Parallel-block Wide-FWHT (rot_width in {256, 512, 1024, 2048, 4096}) -> half4 XROT
// Grid: (k / rot_width, rows, 1), TG: (256, 1, 1) or (512, 1, 1) for rw=4096
[[kernel]] void gx_sioq_act_rot_hwide_f16(
    const device bfloat* X         [[buffer(0)]],
    const device int8_t* rot_signs [[buffer(1)]],
    device half*         XROT      [[buffer(2)]],
    constant GxRotArgs&  a         [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint3 tpg                      [[threads_per_threadgroup]],
    uint  nsg                      [[simdgroups_per_threadgroup]]) {
  const uint rw = a.rot_width;
  const uint base = tgid.x * rw;
  const uint row = tgid.y;
  if (row >= a.rows || base >= a.k) return;

  const uint n_sub128 = rw >> 7u;
  const uint w4       = rw >> 2u;
  const uint half_n4  = rw >> 3u;
  const float inv_extra = rsqrt(float(rw >> 7u));
  const device bfloat* xp = X + size_t(row) * a.ldx + base;
  const device int8_t* sp = rot_signs + base;
  device half* dst = XROT + size_t(row) * a.k + base;

  threadgroup float4 sm4[1024];
  for (uint sb = sg; sb < n_sub128; sb += nsg) {
    const uint k_loc = (sb << 7u) + (lane << 2u);
    const bfloat4 xv = *(const device bfloat4*)(xp + k_loc);
    const char4 sv   = *(const device char4*)(sp + k_loc);
    float v[4] = {
      float(xv.x) * float(sv.x),
      float(xv.y) * float(sv.y),
      float(xv.z) * float(sv.z),
      float(xv.w) * float(sv.w),
    };
    gx_fwht128_simd(v, lane);
    sm4[k_loc >> 2u] = float4(v[0], v[1], v[2], v[3]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h4 = 32u; h4 < w4; h4 <<= 1u) {
    const uint mask = h4 - 1u;
    for (uint idx = tid; idx < half_n4; idx += tpg.x) {
      const uint j4   = idx & mask;
      const uint i0_4 = ((idx & ~mask) << 1u) | j4;
      const float4 u = sm4[i0_4];
      const float4 v = sm4[i0_4 + h4];
      sm4[i0_4]      = u + v;
      sm4[i0_4 + h4] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i4 = tid; i4 < w4; i4 += tpg.x) {
    *(device half4*)(dst + (i4 << 2u)) = half4(sm4[i4] * inv_extra);
  }
}

// 0c. Fused SwiGLU(gate|up) + Wide-FWHT -> half4 XROT (eliminates s.act DRAM round-trip + 75 launches + 75 barriers!)
// Grid: (k / rot_width, rows, 1), TG: (256, 1, 1)
[[kernel]] void gx_sioq_swiglu_rot_hwide_f16(
    const device bfloat* GU        [[buffer(0)]],
    const device int8_t* rot_signs [[buffer(1)]],
    device half*         XROT      [[buffer(2)]],
    constant GxRotArgs&  a         [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint rw = a.rot_width;
  const uint base = tgid.x * rw;
  const uint row = tgid.y;
  if (row >= a.rows || base >= a.k) return;

  const uint n_sub128 = rw >> 7u;
  const uint w4       = rw >> 2u;
  const uint half_n4  = rw >> 3u;
  const float inv_extra = rsqrt(float(rw >> 7u));
  const device bfloat* gp = GU + size_t(row) * (2u * a.k) + base;
  const device bfloat* up = gp + a.k;
  const device int8_t* sp = rot_signs + base;
  device half* dst = XROT + size_t(row) * a.k + base;

  threadgroup float4 sm4[1024];
  for (uint sb = sg; sb < n_sub128; sb += 8u) {
    const uint k_loc = (sb << 7u) + (lane << 2u);
    const bfloat4 gv = *(const device bfloat4*)(gp + k_loc);
    const bfloat4 uv = *(const device bfloat4*)(up + k_loc);
    const char4 sv   = *(const device char4*)(sp + k_loc);
    const float g0 = float(gv.x), g1 = float(gv.y), g2 = float(gv.z), g3 = float(gv.w);
    const bfloat a0 = bfloat(precise::divide(g0, 1.0f + precise::exp(-g0)) * float(uv.x));
    const bfloat a1 = bfloat(precise::divide(g1, 1.0f + precise::exp(-g1)) * float(uv.y));
    const bfloat a2 = bfloat(precise::divide(g2, 1.0f + precise::exp(-g2)) * float(uv.z));
    const bfloat a3 = bfloat(precise::divide(g3, 1.0f + precise::exp(-g3)) * float(uv.w));
    float v[4] = {
      float(a0) * float(sv.x),
      float(a1) * float(sv.y),
      float(a2) * float(sv.z),
      float(a3) * float(sv.w),
    };
    gx_fwht128_simd(v, lane);
    sm4[k_loc >> 2u] = float4(v[0], v[1], v[2], v[3]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h4 = 32u; h4 < w4; h4 <<= 1u) {
    const uint mask = h4 - 1u;
    for (uint idx = tid; idx < half_n4; idx += 256u) {
      const uint j4   = idx & mask;
      const uint i0_4 = ((idx & ~mask) << 1u) | j4;
      const float4 u = sm4[i0_4];
      const float4 v = sm4[i0_4 + h4];
      sm4[i0_4]      = u + v;
      sm4[i0_4 + h4] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i4 = tid; i4 < w4; i4 += 256u) {
    *(device half4*)(dst + (i4 << 2u)) = half4(sm4[i4] * inv_extra);
  }
}

// 1. Unrotated per-row INT8 embedding lookup -> FP32 residual [rows, H]
// Grid: (H, rows, 1) threads, TG: (256, 1, 1)
[[kernel]] void gx_sioq_embed_i8(
    const device int32_t* ids   [[buffer(0)]],
    const device int8_t*  W     [[buffer(1)]],
    const device half*    S     [[buffer(2)]],
    device float*         out   [[buffer(3)]],
    constant GxSioqArgs&  a     [[buffer(4)]],
    uint3 gid                   [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint r = gid.y;
  if (r >= a.rows || c >= a.k) return;
  const uint id = uint(ids[r]);
  const float sc = float(S[id]);
  out[size_t(r) * a.k + c] = float(W[size_t(id) * a.k + c]) * sc;
}

inline void unpack_i8x16(const device uint4* wp, uint i,
                         thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3) {
  const uint4 raw = wp[i];
  w0 = float4(as_type<char4>(raw.x));
  w1 = float4(as_type<char4>(raw.y));
  w2 = float4(as_type<char4>(raw.z));
  w3 = float4(as_type<char4>(raw.w));
}

// 2a. Specialized HI8_ROW decode (2 rows/simdgroup, 8 rows/TG, single 16B uint4 load, half4 Xrot, FP32 acc)
// Grid: (ceil(N / 8), 1, 1), TG: (128, 1, 1)
template<uint R>
inline void gx_sioq_hi8_decode_impl(
    const device half*   Xrot,
    const device int8_t* W,
    const device half*   S,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint k16 = a.k >> 4u;
  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * a.k);
  const device uint4* wp1 = (const device uint4*)(W + size_t(has1 ? n1 : n0) * a.k);
  const float ws0 = float(S[n0]);
  const float ws1 = has1 ? float(S[n1]) : 0.0f;

  float acc0[R];
  float acc1[R];
  #pragma unroll
  for (uint r = 0u; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

  for (uint i = lane; i < k16; i += 32u) {
    const uint base4 = i << 2u;
    float4 a0, a1, a2, a3;
    float4 b0, b1, b2, b3;
    unpack_i8x16(wp0, i, a0, a1, a2, a3);
    if (has1) unpack_i8x16(wp1, i, b0, b1, b2, b3);
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
      const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base4;
      const float4 x0 = float4(xp[0]);
      const float4 x1 = float4(xp[1]);
      const float4 x2 = float4(xp[2]);
      const float4 x3 = float4(xp[3]);
      acc0[r] += dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
      if (has1) acc1[r] += dot(b0, x0) + dot(b1, x1) + dot(b2, x2) + dot(b3, x3);
    }
  }
  #pragma unroll
  for (uint r = 0u; r < R; ++r) {
    const float s0 = simd_sum(acc0[r]);
    const float s1 = has1 ? simd_sum(acc1[r]) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(r) * a.out_stride;
      Y[yoff + n0] = bfloat(s0 * ws0);
      if (has1) Y[yoff + n1] = bfloat(s1 * ws1);
    }
  }
}

// 2b. Wide HI8_ROW decode (4 rows/simdgroup, 16 rows/TG) for R=1..2 on large N (>=6144): 4x Xrot reuse!
// Exact same dot(w, x) summation order as 2a -> 0-ULP identical!
// Grid: (ceil(N / 16), 1, 1), TG: (128, 1, 1)
template<uint R>
inline void gx_sioq_hi8_decode4_impl(
    const device half*   Xrot,
    const device int8_t* W,
    const device half*   S,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 16u + sg * 4u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u, n2 = n0 + 2u, n3 = n0 + 3u;
  const bool h1 = (n1 < a.n), h2 = (n2 < a.n), h3 = (n3 < a.n);
  const uint k16 = a.k >> 4u;
  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * a.k);
  const device uint4* wp1 = (const device uint4*)(W + size_t(h1 ? n1 : n0) * a.k);
  const device uint4* wp2 = (const device uint4*)(W + size_t(h2 ? n2 : n0) * a.k);
  const device uint4* wp3 = (const device uint4*)(W + size_t(h3 ? n3 : n0) * a.k);
  const float ws0 = float(S[n0]);
  const float ws1 = h1 ? float(S[n1]) : 0.0f;
  const float ws2 = h2 ? float(S[n2]) : 0.0f;
  const float ws3 = h3 ? float(S[n3]) : 0.0f;

  float acc0[R], acc1[R], acc2[R], acc3[R];
  #pragma unroll
  for (uint r = 0u; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; acc2[r] = 0.0f; acc3[r] = 0.0f; }

  for (uint i = lane; i < k16; i += 32u) {
    const uint base4 = i << 2u;
    // Hoist Xrot loads ONCE across all 4 weight rows (R = 1 or 2 -> 4-8 float4s in regs!)
    float4 x0[R], x1[R], x2[R], x3[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
      const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base4;
      x0[r] = float4(xp[0]); x1[r] = float4(xp[1]); x2[r] = float4(xp[2]); x3[r] = float4(xp[3]);
    }
    {
      float4 w0, w1, w2, w3;
      unpack_i8x16(wp0, i, w0, w1, w2, w3);
      #pragma unroll
      for (uint r = 0u; r < R; ++r)
        acc0[r] += dot(w0, x0[r]) + dot(w1, x1[r]) + dot(w2, x2[r]) + dot(w3, x3[r]);
    }
    if (h1) {
      float4 w0, w1, w2, w3;
      unpack_i8x16(wp1, i, w0, w1, w2, w3);
      #pragma unroll
      for (uint r = 0u; r < R; ++r)
        acc1[r] += dot(w0, x0[r]) + dot(w1, x1[r]) + dot(w2, x2[r]) + dot(w3, x3[r]);
    }
    if (h2) {
      float4 w0, w1, w2, w3;
      unpack_i8x16(wp2, i, w0, w1, w2, w3);
      #pragma unroll
      for (uint r = 0u; r < R; ++r)
        acc2[r] += dot(w0, x0[r]) + dot(w1, x1[r]) + dot(w2, x2[r]) + dot(w3, x3[r]);
    }
    if (h3) {
      float4 w0, w1, w2, w3;
      unpack_i8x16(wp3, i, w0, w1, w2, w3);
      #pragma unroll
      for (uint r = 0u; r < R; ++r)
        acc3[r] += dot(w0, x0[r]) + dot(w1, x1[r]) + dot(w2, x2[r]) + dot(w3, x3[r]);
    }
  }
  #pragma unroll
  for (uint r = 0u; r < R; ++r) {
    const float s0 = simd_sum(acc0[r]);
    const float s1 = h1 ? simd_sum(acc1[r]) : 0.0f;
    const float s2 = h2 ? simd_sum(acc2[r]) : 0.0f;
    const float s3 = h3 ? simd_sum(acc3[r]) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(r) * a.out_stride;
      Y[yoff + n0] = bfloat(s0 * ws0);
      if (h1) Y[yoff + n1] = bfloat(s1 * ws1);
      if (h2) Y[yoff + n2] = bfloat(s2 * ws2);
      if (h3) Y[yoff + n3] = bfloat(s3 * ws3);
    }
  }
}

#define DEFINE_HI8_DECODE(R) \
[[kernel]] void gx_sioq_hi8_decode_r##R( \
    const device half*   Xrot  [[buffer(0)]], \
    const device int8_t* W     [[buffer(1)]], \
    const device half*   S     [[buffer(2)]], \
    device bfloat*       Y     [[buffer(3)]], \
    constant GxSioqArgs& a     [[buffer(4)]], \
    uint3 tgid                 [[threadgroup_position_in_grid]], \
    uint  sg                   [[simdgroup_index_in_threadgroup]], \
    uint  lane                 [[thread_index_in_simdgroup]]) { \
  gx_sioq_hi8_decode_impl<R>(Xrot, W, S, Y, a, tgid, sg, lane); \
}

DEFINE_HI8_DECODE(1)
DEFINE_HI8_DECODE(2)
DEFINE_HI8_DECODE(3)
DEFINE_HI8_DECODE(4)
DEFINE_HI8_DECODE(5)
DEFINE_HI8_DECODE(6)
DEFINE_HI8_DECODE(7)
DEFINE_HI8_DECODE(8)

[[kernel]] void gx_sioq_hi8_decode4_r1(
    const device half*   Xrot  [[buffer(0)]],
    const device int8_t* W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    device bfloat*       Y     [[buffer(3)]],
    constant GxSioqArgs& a     [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  gx_sioq_hi8_decode4_impl<1>(Xrot, W, S, Y, a, tgid, sg, lane);
}

[[kernel]] void gx_sioq_hi8_decode4_r2(
    const device half*   Xrot  [[buffer(0)]],
    const device int8_t* W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    device bfloat*       Y     [[buffer(3)]],
    constant GxSioqArgs& a     [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  gx_sioq_hi8_decode4_impl<2>(Xrot, W, S, Y, a, tgid, sg, lane);
}

[[kernel]] void gx_sioq_hi8_decode_gen(
    const device half*   Xrot  [[buffer(0)]],
    const device int8_t* W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    device bfloat*       Y     [[buffer(3)]],
    constant GxSioqArgs& a     [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint k16 = a.k >> 4u;
  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * a.k);
  const device uint4* wp1 = (const device uint4*)(W + size_t(has1 ? n1 : n0) * a.k);
  const float ws0 = float(S[n0]);
  const float ws1 = has1 ? float(S[n1]) : 0.0f;

  // Single-pass over W for up to 16 rows (eliminates 3-4x DRAM re-reads on R = 9..16!)
  for (uint r0 = 0u; r0 < a.rows; r0 += 16u) {
    const uint rcnt = min(16u, a.rows - r0);
    float acc0[16];
    float acc1[16];
    for (uint rr = 0u; rr < rcnt; ++rr) { acc0[rr] = 0.0f; acc1[rr] = 0.0f; }
    for (uint i = lane; i < k16; i += 32u) {
      const uint base4 = i << 2u;
      float4 a0, a1, a2, a3, b0, b1, b2, b3;
      unpack_i8x16(wp0, i, a0, a1, a2, a3);
      if (has1) unpack_i8x16(wp1, i, b0, b1, b2, b3);
      for (uint rr = 0u; rr < rcnt; ++rr) {
        const device half4* xp = (const device half4*)(Xrot + size_t(r0 + rr) * a.k) + base4;
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        acc0[rr] += dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
        if (has1) acc1[rr] += dot(b0, x0) + dot(b1, x1) + dot(b2, x2) + dot(b3, x3);
      }
    }
    for (uint rr = 0u; rr < rcnt; ++rr) {
      const float s0 = simd_sum(acc0[rr]);
      const float s1 = has1 ? simd_sum(acc1[rr]) : 0.0f;
      if (lane == 0u) {
        const size_t yoff = size_t(r0 + rr) * a.out_stride;
        Y[yoff + n0] = bfloat(s0 * ws0);
        if (has1) Y[yoff + n1] = bfloat(s1 * ws1);
      }
    }
  }
}

// 3a. Specialized Unrotated per-row INT8 batched head projection (R = 1..8)
// Grid: (ceil(N / 8), heads, 1), TG: (128, 1, 1)
template<uint R>
inline void gx_sioq_heads_i8_impl(
    const device bfloat* X,
    const device int8_t* W,
    const device half*   S,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint h  = tgid.y;
  if (h >= a.heads) return;

  if (a.k == 192u) {
    // Specialized embed_q (K=192): 8 lanes/col (4 cols/sg, 16 cols/TG, 0% idle lanes, 8B-aligned uint2x3 loads!)
    const uint n_out = tgid.x * 16u + sg * 4u + (lane >> 3u);
    if (n_out >= a.n) return;
    const uint sub = lane & 7u;
    const size_t w_row = size_t(h) * a.n + n_out;
    const float ws = float(S[w_row]);
    const device uint2* uwp = (const device uint2*)(W + w_row * 192u + sub * 24u);
    const uint2 u0 = uwp[0], u1 = uwp[1], u2 = uwp[2];
    const float4 w0 = float4(as_type<char4>(u0.x));
    const float4 w1 = float4(as_type<char4>(u0.y));
    const float4 w2 = float4(as_type<char4>(u1.x));
    const float4 w3 = float4(as_type<char4>(u1.y));
    const float4 w4 = float4(as_type<char4>(u2.x));
    const float4 w5 = float4(as_type<char4>(u2.y));
    const uint base4 = sub * 6u;
    float acc[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
      const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r) * a.heads + h) * a.in_stride) + base4;
      acc[r] = (dot(w0, float4(xp[0])) + dot(w1, float4(xp[1])))
             + (dot(w2, float4(xp[2])) + dot(w3, float4(xp[3])))
             + (dot(w4, float4(xp[4])) + dot(w5, float4(xp[5])));
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
      float s = acc[r];
      s += simd_shuffle_xor(s, 4u);
      s += simd_shuffle_xor(s, 2u);
      s += simd_shuffle_xor(s, 1u);
      if (sub == 0u) {
        const size_t yoff = (size_t(r) * a.heads + h) * a.out_stride;
        Y[yoff + n_out] = bfloat(s * ws);
      }
    }
    return;
  }

  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const size_t w_row0 = size_t(h) * a.n + n0;
  const size_t w_row1 = size_t(h) * a.n + (has1 ? n1 : n0);
  const device char4* wp0 = (const device char4*)(W + w_row0 * a.k);
  const device char4* wp1 = (const device char4*)(W + w_row1 * a.k);
  const float ws0 = float(S[w_row0]);
  const float ws1 = has1 ? float(S[w_row1]) : 0.0f;

  float acc0[R];
  float acc1[R];
  #pragma unroll
  for (uint r = 0u; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

  if ((a.k & 15u) == 0u && a.k <= 256u) {
    // Small-K (e.g. embed_q K=192, k16=12): 16-lane sub-warp computes n0 (lanes 0..15) and n1 (lanes 16..31) in parallel!
    const uint k16 = a.k >> 4u;
    const uint half_sg = lane >> 4u;
    const uint sub = lane & 15u;
    const bool valid_row = (half_sg == 0u) || has1;
    const device uint4* uwp = (const device uint4*)(half_sg == 0u ? wp0 : wp1);
    const float ws = (half_sg == 0u) ? ws0 : ws1;
    const uint n_out = (half_sg == 0u) ? n0 : n1;
    float acc[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
    if (valid_row && sub < k16) {
      const uint base4 = sub << 2u;
      float4 w0, w1, w2, w3;
      unpack_i8x16(uwp, sub, w0, w1, w2, w3);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r) * a.heads + h) * a.in_stride) + base4;
        acc[r] = dot(w0, float4(xp[0])) + dot(w1, float4(xp[1])) + dot(w2, float4(xp[2])) + dot(w3, float4(xp[3]));
      }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
      float s = acc[r];
      s += simd_shuffle_xor(s, 8u);
      s += simd_shuffle_xor(s, 4u);
      s += simd_shuffle_xor(s, 2u);
      s += simd_shuffle_xor(s, 1u);
      if (sub == 0u && valid_row) {
        const size_t yoff = (size_t(r) * a.heads + h) * a.out_stride;
        Y[yoff + n_out] = bfloat(s * ws);
      }
    }
    return;
  } else if ((a.k & 15u) == 0u) {
    const uint k16 = a.k >> 4u;
    const device uint4* uwp0 = (const device uint4*)wp0;
    const device uint4* uwp1 = (const device uint4*)wp1;
    for (uint i = lane; i < k16; i += 32u) {
      const uint base4 = i << 2u;
      float4 a0, a1, a2, a3, b0, b1, b2, b3;
      unpack_i8x16(uwp0, i, a0, a1, a2, a3);
      if (has1) unpack_i8x16(uwp1, i, b0, b1, b2, b3);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r) * a.heads + h) * a.in_stride) + base4;
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        acc0[r] += dot(a0, x0) + dot(a1, x1) + dot(a2, x2) + dot(a3, x3);
        if (has1) acc1[r] += dot(b0, x0) + dot(b1, x1) + dot(b2, x2) + dot(b3, x3);
      }
    }
  } else {
    const uint k4 = a.k >> 2u;
    for (uint i = lane; i < k4; i += 32u) {
      const float4 wf0 = float4(wp0[i]);
      const float4 wf1 = has1 ? float4(wp1[i]) : float4(0.0f);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const size_t xoff = (size_t(r) * a.heads + h) * a.in_stride + (i << 2u);
        const float4 xf = float4(*(const device bfloat4*)(X + xoff));
        acc0[r] += dot(wf0, xf);
        if (has1) acc1[r] += dot(wf1, xf);
      }
    }
  }

  #pragma unroll
  for (uint r = 0u; r < R; ++r) {
    const float s0 = simd_sum(acc0[r]);
    const float s1 = has1 ? simd_sum(acc1[r]) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = (size_t(r) * a.heads + h) * a.out_stride;
      Y[yoff + n0] = bfloat(s0 * ws0);
      if (has1) Y[yoff + n1] = bfloat(s1 * ws1);
    }
  }
}

#define DEFINE_HEADS_I8(R) \
[[kernel]] void gx_sioq_heads_i8_r##R( \
    const device bfloat* X     [[buffer(0)]], \
    const device int8_t* W     [[buffer(1)]], \
    const device half*   S     [[buffer(2)]], \
    device bfloat*       Y     [[buffer(3)]], \
    constant GxSioqArgs& a     [[buffer(4)]], \
    uint3 tgid                 [[threadgroup_position_in_grid]], \
    uint  sg                   [[simdgroup_index_in_threadgroup]], \
    uint  lane                 [[thread_index_in_simdgroup]]) { \
  gx_sioq_heads_i8_impl<R>(X, W, S, Y, a, tgid, sg, lane); \
}

DEFINE_HEADS_I8(1)
DEFINE_HEADS_I8(2)
DEFINE_HEADS_I8(3)
DEFINE_HEADS_I8(4)
DEFINE_HEADS_I8(5)
DEFINE_HEADS_I8(6)
DEFINE_HEADS_I8(7)
DEFINE_HEADS_I8(8)

[[kernel]] void gx_sioq_heads_i8_gen(
    const device bfloat* X     [[buffer(0)]],
    const device int8_t* W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    device bfloat*       Y     [[buffer(3)]],
    constant GxSioqArgs& a     [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x * 4u + sg;
  const uint h = tgid.y;
  const uint r0 = tgid.z * 8u;
  if (n >= a.n || h >= a.heads || r0 >= a.rows) return;
  const uint rcnt = min(8u, a.rows - r0);
  const uint k4 = a.k >> 2u;
  const size_t w_row = size_t(h) * a.n + n;
  const device char4* wp = (const device char4*)(W + w_row * a.k);
  const float ws = float(S[w_row]);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = lane; i < k4; i += 32u) {
    const float4 wf = float4(wp[i]);
    for (uint rr = 0u; rr < rcnt; ++rr) {
      const size_t xoff = (size_t(r0 + rr) * a.heads + h) * a.in_stride + (i << 2u);
      acc[rr] += dot(wf, float4(*(const device bfloat4*)(X + xoff)));
    }
  }
  for (uint rr = 0u; rr < rcnt; ++rr) {
    const float s = simd_sum(acc[rr]);
    if (lane == 0u) {
      const size_t yoff = (size_t(r0 + rr) * a.heads + h) * a.out_stride + n;
      Y[yoff] = bfloat(s * ws);
    }
  }
}

// 3b. Per-(row, head) symmetric INT8 activation quantizer for batched NAX head prefill
[[kernel]] void gx_sioq_heads_act_i8(
    const device bfloat* X       [[buffer(0)]],
    device int8_t*       act_i8  [[buffer(1)]],
    device float*        act_sc  [[buffer(2)]],
    constant GxSioqArgs& a       [[buffer(3)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const uint r = tgid.x;
  const uint h = tgid.y;
  if (r >= a.rows || h >= a.heads) return;
  const device bfloat* xp = X + (size_t(r) * a.heads + h) * a.in_stride;
  device int8_t* dst = act_i8 + (size_t(h) * a.rows + r) * a.k;

  float lmax = 0.0f;
  for (uint c = tid * 4u; c < a.k; c += 256u) {
    const bfloat4 v = *(const device bfloat4*)(xp + c);
    lmax = max(lmax, max(max(fabs(float(v.x)), fabs(float(v.y))), max(fabs(float(v.z)), fabs(float(v.w)))));
  }
  lmax = simd_max(lmax);
  threadgroup float sm[2];
  if (lane == 0u) sm[sg] = lmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float amax = max(sm[0], sm[1]);
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  if (tid == 0u) act_sc[size_t(h) * a.rows + r] = sc;
  for (uint c = tid * 4u; c < a.k; c += 256u) {
    const bfloat4 v = *(const device bfloat4*)(xp + c);
    char4 q;
    q.x = int8_t(clamp(rint(float(v.x) * inv), -127.0f, 127.0f));
    q.y = int8_t(clamp(rint(float(v.y) * inv), -127.0f, 127.0f));
    q.z = int8_t(clamp(rint(float(v.z) * inv), -127.0f, 127.0f));
    q.w = int8_t(clamp(rint(float(v.w) * inv), -127.0f, 127.0f));
    *(device char4*)(dst + c) = q;
  }
}

// 3c. Metal 4.1 NAX Zero-Drain Batched Head Prefill
[[kernel]] void gx_sioq_heads_i8_prefill(
    const device int8_t* act_i8  [[buffer(0)]],
    const device float*  act_sc  [[buffer(1)]],
    const device int8_t* W       [[buffer(2)]],
    const device half*   S       [[buffer(3)]],
    device bfloat*       Y       [[buffer(4)]],
    constant GxSioqArgs& a       [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 64;
  const int row0 = int(tgid.y) * 64;
  const int h    = int(tgid.z);
  const int live_rows = min(64, int(a.rows) - row0);
  const int live_cols = min(64, int(a.n) - col0);
  if (live_rows <= 0 || live_cols <= 0 || h >= int(a.heads)) return;

  threadgroup int8_t tg_a[64 * 64];
  threadgroup int8_t tg_w[64 * 64];

  const int t = int(sg) * 32 + int(lane);
  const int r_loc = t >> 1;
  const int half_k = t & 1;
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const int n_tiles = int(a.k) >> 6;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(64, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc0 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto acc1 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc0.get_capacity();
  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) { acc0[e] = 0; acc1[e] = 0; }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const int wr_src = col0 + (r_loc < live_cols ? r_loc : 0);
  const device int8_t* ap_base = act_i8 + (size_t(h) * a.rows + ar_src) * a.k + half_k * 32;
  const device int8_t* wp_base = W + (size_t(h) * a.n + wr_src) * a.k + half_k * 32;
  threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 64 + half_k * 32);
  threadgroup uint4* tgw4 = (threadgroup uint4*)(tg_w + r_loc * 64 + half_k * 32);

  for (int kt = 0; kt < n_tiles; ++kt) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_a = (const device uint4*)(ap_base + size_t(kt) * 64);
    const device uint4* src_w = (const device uint4*)(wp_base + size_t(kt) * 64);
    tga4[0] = src_a[0]; tga4[1] = src_a[1];
    tgw4[0] = src_w[0]; tgw4[1] = src_w[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a0 = a_ten.slice(0, tm);
    auto a1 = a_ten.slice(0, tm + 16);
    auto b0 = b_ten.slice(0, tn);
    op_acc.run(a0, b0, acc0);
    if (tm + 16 < live_rows) op_acc.run(a1, b0, acc1);
  }

  const device float* h_asc = act_sc + size_t(h) * a.rows;
  const device half*  h_wsc = S + size_t(h) * a.n + col0;
  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc0.get_multidimensional_index(e);
      const int cc = tn + int(idx[0]);
      const int r0 = tm + int(idx[1]);
      const int r1 = r0 + 16;
      if (cc < live_cols) {
        const float ws = float(h_wsc[cc]);
        if (r0 < live_rows) {
          const size_t yoff = (size_t(row0 + r0) * a.heads + h) * a.out_stride + (col0 + cc);
          Y[yoff] = bfloat((float(acc0[e]) * h_asc[row0 + r0]) * ws);
        }
        if (r1 < live_rows) {
          const size_t yoff = (size_t(row0 + r1) * a.heads + h) * a.out_stride + (col0 + cc);
          Y[yoff] = bfloat((float(acc1[e]) * h_asc[row0 + r1]) * ws);
        }
      }
    }
  }
}

// Fast 4.4x fewer-ALU byte-swizzled HI4 nibble unpack (little-endian ARM64):
// ev0 = elems {0,2,4,6}, od0 = elems {1,3,5,7}, ev1 = elems {8,10,12,14}, od1 = elems {9,11,13,15}
inline void unpack_hi4_16_eo(uint w0, uint w1,
                             thread float4& ev0, thread float4& od0, thread float4& ev1, thread float4& od1) {
  ev0 = float4(as_type<uchar4>(w0 & 0x0F0F0F0Fu)) - 8.0f;
  od0 = float4(as_type<uchar4>((w0 >> 4u) & 0x0F0F0F0Fu)) - 8.0f;
  ev1 = float4(as_type<uchar4>(w1 & 0x0F0F0F0Fu)) - 8.0f;
  od1 = float4(as_type<uchar4>((w1 >> 4u) & 0x0F0F0F0Fu)) - 8.0f;
}

inline float dot16_eo(float4 ev0, float4 od0, float4 ev1, float4 od1,
                      float4 xe0, float4 xo0, float4 xe1, float4 xo1) {
  return (dot(ev0, xe0) + dot(od0, xo0)) + (dot(ev1, xe1) + dot(od1, xo1));
}

// 4a. HI4_ROW_U4 MoE Decode Gate+Up+SwiGLU (M=1..8 single-pass owner-dedup, low register pressure!)
// Grid: (ceil(N / 8), slots, 1), TG: (128, 1, 1)
template<uint M>
inline void moe_hi4_glu_multi(
    const device half* Xrot,
    const thread uint8_t* mslots,
    const thread uint8_t* mtoks,
    const device uint4* wg0, const device uint4* wg1,
    const device uchar* subg0, const device uchar* subg1,
    const device uint4* wu0, const device uint4* wu1,
    const device uchar* subu0, const device uchar* subu1,
    float s_g0, float s_g1, float s_u0, float s_u1,
    device bfloat* Y, uint n0, uint n1, bool has1, uint N, uint K, uint lane) {
  const uint n_sb2 = K >> 5u;
  float ag0[M], ag1[M], au0[M], au1[M];
  #pragma unroll
  for (uint m = 0u; m < M; ++m) { ag0[m] = 0.0f; ag1[m] = 0.0f; au0[m] = 0.0f; au1[m] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint base8 = sb2 << 3u;
    if (M == 1u) {
      const uint4 g0 = wg0[sb2];
      const uint4 u0 = wu0[sb2];
      const uchar sg0b = subg0[sb2];
      const uchar su0b = subu0[sb2];
      const float mg0a = float((sg0b & 0xFu) + 1u), mg0b = float((sg0b >> 4u) + 1u);
      const float mu0a = float((su0b & 0xFu) + 1u), mu0b = float((su0b >> 4u) + 1u);
      // Load Xrot ONCE per sub-block and share across all 4 matrices (g0, u0, g1, u1) -> 0-ULP identical!
      const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[0]) * K) + base8;
      uint4 g1 = uint4(0u), u1 = uint4(0u);
      float mg1a = 0.0f, mg1b = 0.0f, mu1a = 0.0f, mu1b = 0.0f;
      if (has1) {
        g1 = wg1[sb2];
        u1 = wu1[sb2];
        const uchar sg1b = subg1[sb2];
        const uchar su1b = subu1[sb2];
        mg1a = float((sg1b & 0xFu) + 1u); mg1b = float((sg1b >> 4u) + 1u);
        mu1a = float((su1b & 0xFu) + 1u); mu1b = float((su1b >> 4u) + 1u);
      }
      {
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(g0.x, g0.y, e0, o0, e1, o1);
        ag0[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mg0a, ag0[0]);
        unpack_hi4_16_eo(u0.x, u0.y, e0, o0, e1, o1);
        au0[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mu0a, au0[0]);
        if (has1) {
          unpack_hi4_16_eo(g1.x, g1.y, e0, o0, e1, o1);
          ag1[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mg1a, ag1[0]);
          unpack_hi4_16_eo(u1.x, u1.y, e0, o0, e1, o1);
          au1[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mu1a, au1[0]);
        }
      }
      {
        const half4 h0 = xp[4], h1 = xp[5], h2 = xp[6], h3 = xp[7];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(g0.z, g0.w, e0, o0, e1, o1);
        ag0[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mg0b, ag0[0]);
        unpack_hi4_16_eo(u0.z, u0.w, e0, o0, e1, o1);
        au0[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mu0b, au0[0]);
        if (has1) {
          unpack_hi4_16_eo(g1.z, g1.w, e0, o0, e1, o1);
          ag1[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mg1b, ag1[0]);
          unpack_hi4_16_eo(u1.z, u1.w, e0, o0, e1, o1);
          au1[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mu1b, au1[0]);
        }
      }
    } else if (M == 2u) {
      // M=2 ONLY: exact uint2 (8B) per sub-block -> ZERO duplicate wg1/wu1 loads, 4 fewer live weight regs, 16B uint4 Xrot!
      const device uint2* wg0_2 = (const device uint2*)wg0;
      const device uint2* wu0_2 = (const device uint2*)wu0;
      const device uint2* wg1_2 = (const device uint2*)wg1;
      const device uint2* wu1_2 = (const device uint2*)wu1;
      const uchar sg0b = subg0[sb2];
      const uchar su0b = subu0[sb2];
      const float mg0a = float((sg0b & 0xFu) + 1u), mg0b = float((sg0b >> 4u) + 1u);
      const float mu0a = float((su0b & 0xFu) + 1u), mu0b = float((su0b >> 4u) + 1u);
      const uchar sg1b = has1 ? subg1[sb2] : 0u;
      const uchar su1b = has1 ? subu1[sb2] : 0u;
      const uint sb2a = sb2 << 1u;
      {
        half4 q0[M], q1[M], q2[M], q3[M];
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device uint4* xp4 = (const device uint4*)((const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8);
          const uint4 u0 = xp4[0], u1 = xp4[1];
          q0[m] = as_type<half4>(u0.xy); q1[m] = as_type<half4>(u0.zw);
          q2[m] = as_type<half4>(u1.xy); q3[m] = as_type<half4>(u1.zw);
        }
        float4 e0, o0, e1, o1;
        const uint2 g0a = wg0_2[sb2a];
        unpack_hi4_16_eo(g0a.x, g0a.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          ag0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), mg0a, ag0[m]);
        }
        const uint2 u0a = wu0_2[sb2a];
        unpack_hi4_16_eo(u0a.x, u0a.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          au0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), mu0a, au0[m]);
        }
        if (has1) {
          const uint2 g1a = wg1_2[sb2a];
          const float mg1a = float((sg1b & 0xFu) + 1u);
          unpack_hi4_16_eo(g1a.x, g1a.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            ag1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                  float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), mg1a, ag1[m]);
          }
          const uint2 u1a = wu1_2[sb2a];
          const float mu1a = float((su1b & 0xFu) + 1u);
          unpack_hi4_16_eo(u1a.x, u1a.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            au1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                  float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), mu1a, au1[m]);
          }
        }
      }
      {
        half4 q0[M], q1[M], q2[M], q3[M];
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device uint4* xp4 = (const device uint4*)((const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u);
          const uint4 u0 = xp4[0], u1 = xp4[1];
          q0[m] = as_type<half4>(u0.xy); q1[m] = as_type<half4>(u0.zw);
          q2[m] = as_type<half4>(u1.xy); q3[m] = as_type<half4>(u1.zw);
        }
        float4 e0, o0, e1, o1;
        const uint2 g0b = wg0_2[sb2a + 1u];
        unpack_hi4_16_eo(g0b.x, g0b.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          ag0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), mg0b, ag0[m]);
        }
        const uint2 u0b = wu0_2[sb2a + 1u];
        unpack_hi4_16_eo(u0b.x, u0b.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          au0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), mu0b, au0[m]);
        }
        if (has1) {
          const uint2 g1b = wg1_2[sb2a + 1u];
          const float mg1b = float((sg1b >> 4u) + 1u);
          unpack_hi4_16_eo(g1b.x, g1b.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            ag1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                  float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), mg1b, ag1[m]);
          }
          const uint2 u1b = wu1_2[sb2a + 1u];
          const float mu1b = float((su1b >> 4u) + 1u);
          unpack_hi4_16_eo(u1b.x, u1b.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            au1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                  float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), mu1b, au1[m]);
          }
        }
      }
    } else {
      // M >= 3: strictly sequential 1-col-at-a-time (col0 then col1) -> saves 8 uint4 + 4 scale regs, ZERO spills!
      {
        const uint4 g0 = wg0[sb2];
        const uchar sg0b = subg0[sb2];
        const float mg0a = float((sg0b & 0xFu) + 1u), mg0b = float((sg0b >> 4u) + 1u);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(g0.x, g0.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ag0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mg0a, ag0[m]);
        }
        unpack_hi4_16_eo(g0.z, g0.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ag0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mg0b, ag0[m]);
        }
      }
      {
        const uint4 u0 = wu0[sb2];
        const uchar su0b = subu0[sb2];
        const float mu0a = float((su0b & 0xFu) + 1u), mu0b = float((su0b >> 4u) + 1u);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(u0.x, u0.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          au0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mu0a, au0[m]);
        }
        unpack_hi4_16_eo(u0.z, u0.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          au0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mu0b, au0[m]);
        }
      }
      if (has1) {
        {
          const uint4 g1 = wg1[sb2];
          const uchar sg1b = subg1[sb2];
          const float mg1a = float((sg1b & 0xFu) + 1u), mg1b = float((sg1b >> 4u) + 1u);
          float4 e0, o0, e1, o1;
          unpack_hi4_16_eo(g1.x, g1.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
            const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
            ag1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                  float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mg1a, ag1[m]);
          }
          unpack_hi4_16_eo(g1.z, g1.w, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
            const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
            ag1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                  float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mg1b, ag1[m]);
          }
        }
        {
          const uint4 u1 = wu1[sb2];
          const uchar su1b = subu1[sb2];
          const float mu1a = float((su1b & 0xFu) + 1u), mu1b = float((su1b >> 4u) + 1u);
          float4 e0, o0, e1, o1;
          unpack_hi4_16_eo(u1.x, u1.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
            const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
            au1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                  float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mu1a, au1[m]);
          }
          unpack_hi4_16_eo(u1.z, u1.w, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
            const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
            au1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                  float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mu1b, au1[m]);
          }
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    const float g0s = simd_sum(ag0[m]) * s_g0;
    const float u0s = simd_sum(au0[m]) * s_u0;
    const float g1s = has1 ? (simd_sum(ag1[m]) * s_g1) : 0.0f;
    const float u1s = has1 ? (simd_sum(au1[m]) * s_u1) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(mslots[m]) * N;
      Y[yoff + n0] = bfloat((g0s / (1.0f + metal::exp(-g0s))) * u0s);
      if (has1) Y[yoff + n1] = bfloat((g1s / (1.0f + metal::exp(-g1s))) * u1s);
    }
  }
}

// 4a-r1. Dedicated ZERO-SPILL M=1 HI4_ROW_U4 MoE Decode GLU (only ~60 regs/thread, no M=2..8 spill frame!)
// Grid: (ceil(N / 8), slots, 1), TG: (128, 1, 1)
[[kernel]] void gx_sioq_moe_hi4_glu_r1(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WG    [[buffer(2)]],
    const device half*    SG    [[buffer(3)]],
    const device uchar*   SUBG  [[buffer(4)]],
    const device uchar*   WU    [[buffer(5)]],
    const device half*    SU    [[buffer(6)]],
    const device uchar*   SUBU  [[buffer(7)]],
    device bfloat*        Y     [[buffer(8)]],
    constant GxSioqArgs&  a     [[buffer(9)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  if (n0 >= a.n || slot >= a.topk) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(pick[slot]);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;
  uint8_t ms[1] = { uint8_t(slot) };
  uint8_t mt[1] = { 0u };
  moe_hi4_glu_multi<1>(Xrot, ms, mt, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
}

// 4a-1col. ZERO-SPILL 1-col/sg (64T TG, 2 cols/TG) HI4_ROW_U4 MoE GLU for R = 2..8!
// Halves acc & weight registers vs 2-col/sg (~52 regs @ M=4, ~62 regs @ M=8) & uses half4 Xrot reuse!
template<uint M>
inline void moe_hi4_glu_1col(
    const device half* Xrot,
    const thread uint8_t* mslots,
    const thread uint8_t* mtoks,
    const device uint4* wg0, const device uchar* subg0,
    const device uint4* wu0, const device uchar* subu0,
    float s_g0, float s_u0,
    device bfloat* Y, uint n0, uint N, uint K, uint lane) {
  const uint n_sb2 = K >> 5u;
  float ag[M], au[M];
  #pragma unroll
  for (uint m = 0u; m < M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 g0 = wg0[sb2];
    const uint4 u0 = wu0[sb2];
    const uchar sg0b = subg0[sb2];
    const uchar su0b = subu0[sb2];
    const float mg0a = float((sg0b & 0xFu) + 1u), mg0b = float((sg0b >> 4u) + 1u);
    const float mu0a = float((su0b & 0xFu) + 1u), mu0b = float((su0b >> 4u) + 1u);
    const uint base8 = sb2 << 3u;

    if (M == 1u) {
      const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[0]) * K) + base8;
      {
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(g0.x, g0.y, e0, o0, e1, o1);
        ag[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mg0a, ag[0]);
        unpack_hi4_16_eo(u0.x, u0.y, e0, o0, e1, o1);
        au[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mu0a, au[0]);
      }
      {
        const half4 h0 = xp[4], h1 = xp[5], h2 = xp[6], h3 = xp[7];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(g0.z, g0.w, e0, o0, e1, o1);
        ag[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mg0b, ag[0]);
        unpack_hi4_16_eo(u0.z, u0.w, e0, o0, e1, o1);
        au[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), mu0b, au[0]);
      }
    } else {
      // Sequential 1-matrix unpack: only 16 unpacked floats live, zero spills!
      {
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(g0.x, g0.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ag[m] = fma(dot16_eo(e0, o0, e1, o1,
                               float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                               float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mg0a, ag[m]);
        }
        unpack_hi4_16_eo(u0.x, u0.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          au[m] = fma(dot16_eo(e0, o0, e1, o1,
                               float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                               float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mu0a, au[m]);
        }
      }
      {
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(g0.z, g0.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ag[m] = fma(dot16_eo(e0, o0, e1, o1,
                               float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                               float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mg0b, ag[m]);
        }
        unpack_hi4_16_eo(u0.z, u0.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          au[m] = fma(dot16_eo(e0, o0, e1, o1,
                               float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                               float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), mu0b, au[m]);
        }
      }
    }
  }
  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    const float gs = simd_sum(ag[m]) * s_g0;
    const float us = simd_sum(au[m]) * s_u0;
    if (lane == 0u) Y[size_t(mslots[m]) * N + n0] = bfloat((gs / (1.0f + metal::exp(-gs))) * us);
  }
}

// Dedicated R=2 ZERO-SPILL MoE GLU (M=1..2 ONLY -> same small register frame & occupancy as glu_r1!)
[[kernel]] void gx_sioq_moe_hi4_glu_r2(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WG    [[buffer(2)]],
    const device half*    SG    [[buffer(3)]],
    const device uchar*   SUBG  [[buffer(4)]],
    const device uchar*   WU    [[buffer(5)]],
    const device half*    SU    [[buffer(6)]],
    const device uchar*   SUBU  [[buffer(7)]],
    device bfloat*        Y     [[buffer(8)]],
    constant GxSioqArgs&  a     [[buffer(9)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;
  const int32_t ex_i = pick[slot];
  for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
  uint8_t mslots[2];
  uint8_t mtoks[2];
  uint m = 0u;
  for (uint j = slot; j < slots && m < 2u; ++j) {
    if (pick[j] == ex_i) { mslots[m] = uint8_t(j); mtoks[m] = uint8_t(j / a.topk); ++m; }
  }
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;
  if (m == 1u) moe_hi4_glu_multi<1>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
  else         moe_hi4_glu_multi<2>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
}

// Dedicated R=3 ZERO-SPILL MoE GLU (M=1..3 ONLY -> no M=4 register frame bloat!)
[[kernel]] void gx_sioq_moe_hi4_glu_r3(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WG    [[buffer(2)]],
    const device half*    SG    [[buffer(3)]],
    const device uchar*   SUBG  [[buffer(4)]],
    const device uchar*   WU    [[buffer(5)]],
    const device half*    SU    [[buffer(6)]],
    const device uchar*   SUBU  [[buffer(7)]],
    device bfloat*        Y     [[buffer(8)]],
    constant GxSioqArgs&  a     [[buffer(9)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;
  const int32_t ex_i = pick[slot];
  for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
  uint8_t mslots[3];
  uint8_t mtoks[3];
  uint m = 0u;
  for (uint j = slot; j < slots && m < 3u; ++j) {
    if (pick[j] == ex_i) { mslots[m] = uint8_t(j); mtoks[m] = uint8_t(j / a.topk); ++m; }
  }
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;
  if (m == 1u)      moe_hi4_glu_multi<1>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
  else if (m == 2u) moe_hi4_glu_multi<2>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
  else              moe_hi4_glu_multi<3>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
}

// Grid: (ceil(N / 8), slots, 1), TG: (128, 1, 1) — R = 4 (2-col/sg, max M=4 -> zero spill + 4x fewer TGs!)
[[kernel]] void gx_sioq_moe_hi4_glu_r24(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WG    [[buffer(2)]],
    const device half*    SG    [[buffer(3)]],
    const device uchar*   SUBG  [[buffer(4)]],
    const device uchar*   WU    [[buffer(5)]],
    const device half*    SU    [[buffer(6)]],
    const device uchar*   SUBU  [[buffer(7)]],
    device bfloat*        Y     [[buffer(8)]],
    constant GxSioqArgs&  a     [[buffer(9)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;
  const int32_t ex_i = pick[slot];
  for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
  uint8_t mslots[4];
  uint8_t mtoks[4];
  uint m = 0u;
  for (uint j = slot; j < slots && m < 4u; ++j) {
    if (pick[j] == ex_i) { mslots[m] = uint8_t(j); mtoks[m] = uint8_t(j / a.topk); ++m; }
  }
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;
  if (m == 1u)      moe_hi4_glu_multi<1>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
  else if (m == 2u) moe_hi4_glu_multi<2>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
  else if (m == 3u) moe_hi4_glu_multi<3>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
  else              moe_hi4_glu_multi<4>(Xrot, mslots, mtoks, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
}

// Grid: (ceil(N / 8), slots, 1), TG: (128, 1, 1) — R = 5..16 (2-col/sg, MAX_M=4 chunked -> zero spill!)
[[kernel]] void gx_sioq_moe_hi4_glu_r58(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WG    [[buffer(2)]],
    const device half*    SG    [[buffer(3)]],
    const device uchar*   SUBG  [[buffer(4)]],
    const device uchar*   WU    [[buffer(5)]],
    const device half*    SU    [[buffer(6)]],
    const device uchar*   SUBU  [[buffer(7)]],
    device bfloat*        Y     [[buffer(8)]],
    constant GxSioqArgs&  a     [[buffer(9)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;
  const int32_t ex_i = pick[slot];
  for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
  uint8_t mslots[8];
  uint8_t mtoks[8];
  uint m = 0u;
  for (uint j = slot; j < slots && m < 8u; ++j) {
    if (pick[j] == ex_i) { mslots[m] = uint8_t(j); mtoks[m] = uint8_t(j / a.topk); ++m; }
  }
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;
  uint off = 0u;
  while (off < m) {
    const uint rem = m - off;
    if (rem >= 4u)      { moe_hi4_glu_multi<4>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
    else if (rem == 3u) { moe_hi4_glu_multi<3>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
    else if (rem == 2u) { moe_hi4_glu_multi<2>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
    else                { moe_hi4_glu_multi<1>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
  }
}

[[kernel]] void gx_sioq_moe_hi4_glu_decode(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WG    [[buffer(2)]],
    const device half*    SG    [[buffer(3)]],
    const device uchar*   SUBG  [[buffer(4)]],
    const device uchar*   WU    [[buffer(5)]],
    const device half*    SU    [[buffer(6)]],
    const device uchar*   SUBU  [[buffer(7)]],
    device bfloat*        Y     [[buffer(8)]],
    constant GxSioqArgs&  a     [[buffer(9)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;

  const int32_t ex_i = pick[slot];
  uint8_t mslots[16];
  uint8_t mtoks[16];
  uint m = 0u;
  if (a.rows == 1u) {
    mslots[0] = uint8_t(slot);
    mtoks[0] = 0u;
    m = 1u;
  } else {
    for (uint j = 0u; j < slot; ++j) {
      if (pick[j] == ex_i) return;
    }
    for (uint j = slot; j < slots && m < 16u; ++j) {
      if (pick[j] == ex_i) {
        mslots[m] = uint8_t(j);
        mtoks[m] = uint8_t(j / a.topk);
        ++m;
      }
    }
  }

  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;

  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;

  uint off = 0u;
  while (off < m) {
    const uint rem = m - off;
    if (rem >= 8u)      { moe_hi4_glu_multi<8>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 8u; }
    else if (rem == 7u) { moe_hi4_glu_multi<7>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 7u; }
    else if (rem == 6u) { moe_hi4_glu_multi<6>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 6u; }
    else if (rem == 5u) { moe_hi4_glu_multi<5>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 5u; }
    else if (rem == 4u) { moe_hi4_glu_multi<4>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
    else if (rem == 3u) { moe_hi4_glu_multi<3>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
    else if (rem == 2u) { moe_hi4_glu_multi<2>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
    else                { moe_hi4_glu_multi<1>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
  }
}

// 4b. HI4_ROW_U4 MoE Decode Down (M=1..8 single-pass owner-dedup, sequential unpack!)
// Grid: (ceil(N / 8), slots, 1), TG: (128, 1, 1)
template<uint M>
inline void moe_hi4_down_multi(
    const device half* Xrot,
    const thread uint8_t* mslots,
    const device uint4* wd0, const device uint4* wd1,
    const device uchar* subd0, const device uchar* subd1,
    float s_d0, float s_d1,
    device bfloat* Y, uint n0, uint n1, bool has1, uint N, uint K, uint lane) {
  const uint n_sb2 = K >> 5u;
  float ad0[M], ad1[M];
  #pragma unroll
  for (uint m = 0u; m < M; ++m) { ad0[m] = 0.0f; ad1[m] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 d0 = wd0[sb2];
    const uchar sd0b = subd0[sb2];
    const float md0a = float((sd0b & 0xFu) + 1u), md0b = float((sd0b >> 4u) + 1u);
    uint4 d1 = uint4(0u);
    float md1a = 0.0f, md1b = 0.0f;
    if (has1) {
      d1 = wd1[sb2];
      const uchar sd1b = subd1[sb2];
      md1a = float((sd1b & 0xFu) + 1u); md1b = float((sd1b >> 4u) + 1u);
    }

    const uint base8 = sb2 << 3u;
    if (M == 1u) {
      // Load Xrot ONCE per sub-block and share across d0 & d1 (2x fewer Xrot reads, 0-ULP identical!)
      const device half4* xp = (const device half4*)(Xrot + size_t(mslots[0]) * K) + base8;
      {
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(d0.x, d0.y, e0, o0, e1, o1);
        ad0[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), md0a, ad0[0]);
        if (has1) {
          unpack_hi4_16_eo(d1.x, d1.y, e0, o0, e1, o1);
          ad1[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), md1a, ad1[0]);
        }
      }
      {
        const half4 h0 = xp[4], h1 = xp[5], h2 = xp[6], h3 = xp[7];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(d0.z, d0.w, e0, o0, e1, o1);
        ad0[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), md0b, ad0[0]);
        if (has1) {
          unpack_hi4_16_eo(d1.z, d1.w, e0, o0, e1, o1);
          ad1[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), md1b, ad1[0]);
        }
      }
    } else if (M == 2u) {
      // M=2 ONLY: hoist packed half4 Xrot ONCE across d0 & d1 (zero spill!)
      {
        half4 q0[M], q1[M], q2[M], q3[M];
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8;
          q0[m] = xp[0]; q1[m] = xp[1]; q2[m] = xp[2]; q3[m] = xp[3];
        }
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(d0.x, d0.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          ad0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), md0a, ad0[m]);
        }
        if (has1) {
          unpack_hi4_16_eo(d1.x, d1.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            ad1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                  float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), md1a, ad1[m]);
          }
        }
      }
      {
        half4 q0[M], q1[M], q2[M], q3[M];
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8 + 4u;
          q0[m] = xp[0]; q1[m] = xp[1]; q2[m] = xp[2]; q3[m] = xp[3];
        }
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(d0.z, d0.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          ad0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), md0b, ad0[m]);
        }
        if (has1) {
          unpack_hi4_16_eo(d1.z, d1.w, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            ad1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(q0[m].x, q0[m].z, q1[m].x, q1[m].z), float4(q0[m].y, q0[m].w, q1[m].y, q1[m].w),
                                  float4(q2[m].x, q2[m].z, q3[m].x, q3[m].z), float4(q2[m].y, q2[m].w, q3[m].y, q3[m].w)), md1b, ad1[m]);
          }
        }
      }
    } else {
      {
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(d0.x, d0.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ad0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), md0a, ad0[m]);
        }
        if (has1) {
          unpack_hi4_16_eo(d1.x, d1.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8;
            const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
            ad1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                  float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), md1a, ad1[m]);
          }
        }
      }
      {
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(d0.z, d0.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ad0[m] = fma(dot16_eo(e0, o0, e1, o1,
                                float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), md0b, ad0[m]);
        }
        if (has1) {
          unpack_hi4_16_eo(d1.z, d1.w, e0, o0, e1, o1);
          #pragma unroll
          for (uint m = 0u; m < M; ++m) {
            const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8 + 4u;
            const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
            ad1[m] = fma(dot16_eo(e0, o0, e1, o1,
                                  float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                  float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), md1b, ad1[m]);
          }
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    const float v0 = simd_sum(ad0[m]) * s_d0;
    const float v1 = has1 ? (simd_sum(ad1[m]) * s_d1) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(mslots[m]) * N;
      Y[yoff + n0] = bfloat(v0);
      if (has1) Y[yoff + n1] = bfloat(v1);
    }
  }
}

// 4b-r1. Dedicated ZERO-SPILL M=1 HI4_ROW_U4 MoE Decode Down (fast uint4 16B loads + M=1 Xrot hoist!)
[[kernel]] void gx_sioq_moe_hi4_down_r1(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WD    [[buffer(2)]],
    const device half*    SD    [[buffer(3)]],
    const device uchar*   SUBD  [[buffer(4)]],
    device bfloat*        Y     [[buffer(5)]],
    constant GxSioqArgs&  a     [[buffer(6)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  if (n0 >= a.n || slot >= a.topk) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(pick[slot]);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;
  uint8_t ms[1] = { uint8_t(slot) };
  moe_hi4_down_multi<1>(Xrot, ms, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
}

// 4b-1col. ZERO-SPILL 1-col/sg (64T TG, 2 cols/TG) HI4_ROW_U4 MoE Down for R = 2..8!
template<uint M>
inline void moe_hi4_down_1col(
    const device half* Xrot,
    const thread uint8_t* mslots,
    const device uint4* wd0, const device uchar* subd0,
    float s_d0,
    device bfloat* Y, uint n0, uint N, uint K, uint lane) {
  const uint n_sb2 = K >> 5u;
  float ad[M];
  #pragma unroll
  for (uint m = 0u; m < M; ++m) ad[m] = 0.0f;
  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 d0 = wd0[sb2];
    const uchar sd0b = subd0[sb2];
    const float md0a = float((sd0b & 0xFu) + 1u), md0b = float((sd0b >> 4u) + 1u);
    const uint base8 = sb2 << 3u;
    {
      float4 e0, o0, e1, o1;
      unpack_hi4_16_eo(d0.x, d0.y, e0, o0, e1, o1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        ad[m] = fma(dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), md0a, ad[m]);
      }
    }
    {
      float4 e0, o0, e1, o1;
      unpack_hi4_16_eo(d0.z, d0.w, e0, o0, e1, o1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8 + 4u;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        ad[m] = fma(dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), md0b, ad[m]);
      }
    }
  }
  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    const float v = simd_sum(ad[m]) * s_d0;
    if (lane == 0u) Y[size_t(mslots[m]) * N + n0] = bfloat(v);
  }
}

// Dedicated R=2 ZERO-SPILL MoE Down (M=1..2 ONLY -> same small register frame & occupancy as down_r1!)
[[kernel]] void gx_sioq_moe_hi4_down_r2(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WD    [[buffer(2)]],
    const device half*    SD    [[buffer(3)]],
    const device uchar*   SUBD  [[buffer(4)]],
    device bfloat*        Y     [[buffer(5)]],
    constant GxSioqArgs&  a     [[buffer(6)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;
  const int32_t ex_i = pick[slot];
  for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
  uint8_t mslots[2];
  uint m = 0u;
  for (uint j = slot; j < slots && m < 2u; ++j) if (pick[j] == ex_i) mslots[m++] = uint8_t(j);
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;
  if (m == 1u) moe_hi4_down_multi<1>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
  else         moe_hi4_down_multi<2>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
}

// Dedicated R=3 ZERO-SPILL MoE Down (M=1..3 ONLY -> no M=4 register frame bloat!)
[[kernel]] void gx_sioq_moe_hi4_down_r3(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WD    [[buffer(2)]],
    const device half*    SD    [[buffer(3)]],
    const device uchar*   SUBD  [[buffer(4)]],
    device bfloat*        Y     [[buffer(5)]],
    constant GxSioqArgs&  a     [[buffer(6)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;
  const int32_t ex_i = pick[slot];
  for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
  uint8_t mslots[3];
  uint m = 0u;
  for (uint j = slot; j < slots && m < 3u; ++j) if (pick[j] == ex_i) mslots[m++] = uint8_t(j);
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;
  if (m == 1u)      moe_hi4_down_multi<1>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
  else if (m == 2u) moe_hi4_down_multi<2>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
  else              moe_hi4_down_multi<3>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
}

[[kernel]] void gx_sioq_moe_hi4_down_r24(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WD    [[buffer(2)]],
    const device half*    SD    [[buffer(3)]],
    const device uchar*   SUBD  [[buffer(4)]],
    device bfloat*        Y     [[buffer(5)]],
    constant GxSioqArgs&  a     [[buffer(6)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;
  const int32_t ex_i = pick[slot];
  for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
  uint8_t mslots[4];
  uint m = 0u;
  for (uint j = slot; j < slots && m < 4u; ++j) if (pick[j] == ex_i) mslots[m++] = uint8_t(j);
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;
  if (m == 1u)      moe_hi4_down_multi<1>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
  else if (m == 2u) moe_hi4_down_multi<2>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
  else if (m == 3u) moe_hi4_down_multi<3>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
  else              moe_hi4_down_multi<4>(Xrot, mslots, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
}

[[kernel]] void gx_sioq_moe_hi4_down_r58(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WD    [[buffer(2)]],
    const device half*    SD    [[buffer(3)]],
    const device uchar*   SUBD  [[buffer(4)]],
    device bfloat*        Y     [[buffer(5)]],
    constant GxSioqArgs&  a     [[buffer(6)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;
  const int32_t ex_i = pick[slot];
  for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
  uint8_t mslots[8];
  uint m = 0u;
  for (uint j = slot; j < slots && m < 8u; ++j) if (pick[j] == ex_i) mslots[m++] = uint8_t(j);
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;
  uint off = 0u;
  while (off < m) {
    const uint rem = m - off;
    if (rem >= 4u)      { moe_hi4_down_multi<4>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
    else if (rem == 3u) { moe_hi4_down_multi<3>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
    else if (rem == 2u) { moe_hi4_down_multi<2>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
    else                { moe_hi4_down_multi<1>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
  }
}

[[kernel]] void gx_sioq_moe_hi4_down_decode(
    const device half*    Xrot  [[buffer(0)]],
    const device int32_t* pick  [[buffer(1)]],
    const device uchar*   WD    [[buffer(2)]],
    const device half*    SD    [[buffer(3)]],
    const device uchar*   SUBD  [[buffer(4)]],
    device bfloat*        Y     [[buffer(5)]],
    constant GxSioqArgs&  a     [[buffer(6)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;

  const int32_t ex_i = pick[slot];
  uint8_t mslots[16];
  uint m = 0u;
  if (a.rows == 1u) {
    mslots[0] = uint8_t(slot);
    m = 1u;
  } else {
    for (uint j = 0u; j < slot; ++j) {
      if (pick[j] == ex_i) return;
    }
    for (uint j = slot; j < slots && m < 16u; ++j) {
      if (pick[j] == ex_i) {
        mslots[m] = uint8_t(j);
        ++m;
      }
    }
  }

  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;

  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;

  uint off = 0u;
  while (off < m) {
    const uint rem = m - off;
    if (rem >= 8u)      { moe_hi4_down_multi<8>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 8u; }
    else if (rem == 7u) { moe_hi4_down_multi<7>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 7u; }
    else if (rem == 6u) { moe_hi4_down_multi<6>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 6u; }
    else if (rem == 5u) { moe_hi4_down_multi<5>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 5u; }
    else if (rem == 4u) { moe_hi4_down_multi<4>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
    else if (rem == 3u) { moe_hi4_down_multi<3>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
    else if (rem == 2u) { moe_hi4_down_multi<2>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
    else                { moe_hi4_down_multi<1>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
  }
}

// 4b-ind. Compacted MoE owner table + indirect dispatch (kills dead TGs & O(slots^2) pick scans for R=2..16!)
struct SioqOwnerRec {
  uint32_t ex;
  uint32_t cnt;
  uint8_t  slots[16];
  uint8_t  toks[16];
};

struct SioqOwnerArgs {
  uint32_t rows;
  uint32_t topk;
  uint32_t glu_gx;
  uint32_t down_gx;
};

[[kernel]] void gx_sioq_build_owners(
    const device int32_t* pick   [[buffer(0)]],
    device uint32_t*      ind    [[buffer(1)]],
    device SioqOwnerRec*  recs   [[buffer(2)]],
    constant SioqOwnerArgs& a    [[buffer(3)]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  if (lane != 0u) return;
  const uint slots = min(a.rows * a.topk, 128u);
  int32_t p_local[128];
  for (uint j = 0u; j < slots; ++j) p_local[j] = pick[j];
  uint n_own = 0u;
  for (uint j = 0u; j < slots; ++j) {
    const int32_t ex = p_local[j];
    bool seen = false;
    for (uint k = 0u; k < j; ++k) {
      if (p_local[k] == ex) { seen = true; break; }
    }
    if (seen) continue;
    SioqOwnerRec rec;
    rec.ex = uint32_t(ex);
    uint c = 0u;
    for (uint k = j; k < slots && c < 16u; ++k) {
      if (p_local[k] == ex) {
        rec.slots[c] = uint8_t(k);
        rec.toks[c] = uint8_t(k / a.topk);
        ++c;
      }
    }
    rec.cnt = c;
    recs[n_own] = rec;
    ++n_own;
  }
  // MTLDispatchThreadgroupsIndirectArguments at offset 0 (GLU) and offset 16 (DOWN)
  ind[0] = a.glu_gx;  ind[1] = n_own; ind[2] = 1u; ind[3] = 0u;
  ind[4] = a.down_gx; ind[5] = n_own; ind[6] = 1u; ind[7] = 0u;
}

[[kernel]] void gx_sioq_moe_hi4_glu_indirect(
    const device half*          Xrot  [[buffer(0)]],
    const device SioqOwnerRec*  recs  [[buffer(1)]],
    const device uchar*         WG    [[buffer(2)]],
    const device half*          SG    [[buffer(3)]],
    const device uchar*         SUBG  [[buffer(4)]],
    const device uchar*         WU    [[buffer(5)]],
    const device half*          SU    [[buffer(6)]],
    const device uchar*         SUBU  [[buffer(7)]],
    device bfloat*              Y     [[buffer(8)]],
    constant GxSioqArgs&        a     [[buffer(9)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const device SioqOwnerRec& rec = recs[tgid.y];
  const uint m = rec.cnt;
  uint8_t mslots[16];
  uint8_t mtoks[16];
  for (uint j = 0u; j < m; ++j) { mslots[j] = rec.slots[j]; mtoks[j] = rec.toks[j]; }
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = rec.ex;
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;
  uint off = 0u;
  while (off < m) {
    const uint rem = m - off;
    if (rem >= 8u)      { moe_hi4_glu_multi<8>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 8u; }
    else if (rem == 7u) { moe_hi4_glu_multi<7>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 7u; }
    else if (rem == 6u) { moe_hi4_glu_multi<6>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 6u; }
    else if (rem == 5u) { moe_hi4_glu_multi<5>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 5u; }
    else if (rem == 4u) { moe_hi4_glu_multi<4>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
    else if (rem == 3u) { moe_hi4_glu_multi<3>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
    else if (rem == 2u) { moe_hi4_glu_multi<2>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
    else                { moe_hi4_glu_multi<1>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
  }
}

[[kernel]] void gx_sioq_moe_hi4_down_indirect(
    const device half*          Xrot  [[buffer(0)]],
    const device SioqOwnerRec*  recs  [[buffer(1)]],
    const device uchar*         WD    [[buffer(2)]],
    const device half*          SD    [[buffer(3)]],
    const device uchar*         SUBD  [[buffer(4)]],
    device bfloat*              Y     [[buffer(5)]],
    constant GxSioqArgs&        a     [[buffer(6)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const device SioqOwnerRec& rec = recs[tgid.y];
  const uint m = rec.cnt;
  uint8_t mslots[16];
  for (uint j = 0u; j < m; ++j) mslots[j] = rec.slots[j];
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = rec.ex;
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;
  uint off = 0u;
  while (off < m) {
    const uint rem = m - off;
    if (rem >= 8u)      { moe_hi4_down_multi<8>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 8u; }
    else if (rem == 7u) { moe_hi4_down_multi<7>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 7u; }
    else if (rem == 6u) { moe_hi4_down_multi<6>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 6u; }
    else if (rem == 5u) { moe_hi4_down_multi<5>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 5u; }
    else if (rem == 4u) { moe_hi4_down_multi<4>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
    else if (rem == 3u) { moe_hi4_down_multi<3>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
    else if (rem == 2u) { moe_hi4_down_multi<2>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
    else                { moe_hi4_down_multi<1>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
  }
}

// 4c. Dense HI4_ROW_U4 decode (R = 1..8 zero-spill, 2 rows/sg, uint4 16B loads, half4 Xrot, 0-ULP MTP==PLAIN)
// W: u8 [N, K/2], S: f16 [N], SUB: u8 [N, K/32] -> Y: BF16 [R, N]
// Grid: (ceil(N / 8), 1, 1), TG: (128, 1, 1)
template<uint R>
inline void gx_sioq_hi4_decode_impl(
    const device half*   Xrot,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const uint n_sb2  = a.k >> 5u;

  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * k_half);
  const device uint4* wp1 = (const device uint4*)(W + size_t(has1 ? n1 : n0) * k_half);
  const device uchar* sub0 = SUB + size_t(n0) * k_sub;
  const device uchar* sub1 = SUB + size_t(has1 ? n1 : n0) * k_sub;
  const float ws0 = float(S[n0]);
  const float ws1 = has1 ? float(S[n1]) : 0.0f;

  float acc0[R];
  float acc1[R];
  #pragma unroll
  for (uint r = 0u; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 w0 = wp0[sb2];
    const uchar s0b = sub0[sb2];
    const float m0a = float((s0b & 0xFu) + 1u), m0b = float((s0b >> 4u) + 1u);
    uint4 w1 = uint4(0u);
    float m1a = 0.0f, m1b = 0.0f;
    if (has1) {
      w1 = wp1[sb2];
      const uchar s1b = sub1[sb2];
      m1a = float((s1b & 0xFu) + 1u); m1b = float((s1b >> 4u) + 1u);
    }

    const uint base8 = sb2 << 3u;
    if (R == 1u) {
      const device uint4* xp4 = (const device uint4*)((const device half4*)Xrot + base8);
      {
        const uint4 u0 = xp4[0], u1 = xp4[1];
        const half4 h0 = as_type<half4>(u0.xy), h1 = as_type<half4>(u0.zw);
        const half4 h2 = as_type<half4>(u1.xy), h3 = as_type<half4>(u1.zw);
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(w0.x, w0.y, e0, o0, e1, o1);
        acc0[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), m0a, acc0[0]);
        if (has1) {
          unpack_hi4_16_eo(w1.x, w1.y, e0, o0, e1, o1);
          acc1[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), m1a, acc1[0]);
        }
      }
      {
        const uint4 u0 = xp4[2], u1 = xp4[3];
        const half4 h0 = as_type<half4>(u0.xy), h1 = as_type<half4>(u0.zw);
        const half4 h2 = as_type<half4>(u1.xy), h3 = as_type<half4>(u1.zw);
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(w0.z, w0.w, e0, o0, e1, o1);
        acc0[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), m0b, acc0[0]);
        if (has1) {
          unpack_hi4_16_eo(w1.z, w1.w, e0, o0, e1, o1);
          acc1[0] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), m1b, acc1[0]);
        }
      }
    } else if (R <= 3u) {
      // Zero-spill packed half4 hoist (16..24 32b regs, 16B uint4 loads) sharing Xrot across w0 & w1!
      {
        half4 q0[R], q1[R], q2[R], q3[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
          const device uint4* xp4 = (const device uint4*)((const device half4*)(Xrot + size_t(r) * a.k) + base8);
          const uint4 u0 = xp4[0], u1 = xp4[1];
          q0[r] = as_type<half4>(u0.xy); q1[r] = as_type<half4>(u0.zw);
          q2[r] = as_type<half4>(u1.xy); q3[r] = as_type<half4>(u1.zw);
        }
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(w0.x, w0.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
          acc0[r] = fma(dot16_eo(e0, o0, e1, o1,
                                 float4(q0[r].x, q0[r].z, q1[r].x, q1[r].z), float4(q0[r].y, q0[r].w, q1[r].y, q1[r].w),
                                 float4(q2[r].x, q2[r].z, q3[r].x, q3[r].z), float4(q2[r].y, q2[r].w, q3[r].y, q3[r].w)), m0a, acc0[r]);
        }
        if (has1) {
          unpack_hi4_16_eo(w1.x, w1.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint r = 0u; r < R; ++r) {
            acc1[r] = fma(dot16_eo(e0, o0, e1, o1,
                                   float4(q0[r].x, q0[r].z, q1[r].x, q1[r].z), float4(q0[r].y, q0[r].w, q1[r].y, q1[r].w),
                                   float4(q2[r].x, q2[r].z, q3[r].x, q3[r].z), float4(q2[r].y, q2[r].w, q3[r].y, q3[r].w)), m1a, acc1[r]);
          }
        }
      }
      {
        half4 q0[R], q1[R], q2[R], q3[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
          const device uint4* xp4 = (const device uint4*)((const device half4*)(Xrot + size_t(r) * a.k) + base8 + 4u);
          const uint4 u0 = xp4[0], u1 = xp4[1];
          q0[r] = as_type<half4>(u0.xy); q1[r] = as_type<half4>(u0.zw);
          q2[r] = as_type<half4>(u1.xy); q3[r] = as_type<half4>(u1.zw);
        }
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(w0.z, w0.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
          acc0[r] = fma(dot16_eo(e0, o0, e1, o1,
                                 float4(q0[r].x, q0[r].z, q1[r].x, q1[r].z), float4(q0[r].y, q0[r].w, q1[r].y, q1[r].w),
                                 float4(q2[r].x, q2[r].z, q3[r].x, q3[r].z), float4(q2[r].y, q2[r].w, q3[r].y, q3[r].w)), m0b, acc0[r]);
        }
        if (has1) {
          unpack_hi4_16_eo(w1.z, w1.w, e0, o0, e1, o1);
          #pragma unroll
          for (uint r = 0u; r < R; ++r) {
            acc1[r] = fma(dot16_eo(e0, o0, e1, o1,
                                   float4(q0[r].x, q0[r].z, q1[r].x, q1[r].z), float4(q0[r].y, q0[r].w, q1[r].y, q1[r].w),
                                   float4(q2[r].x, q2[r].z, q3[r].x, q3[r].z), float4(q2[r].y, q2[r].w, q3[r].y, q3[r].w)), m1b, acc1[r]);
          }
        }
      }
    } else {
      // Zero-spill streaming for R=4..8: unpacks w0/w1 once (only 16 weight floats live), Xrot hits L1!
      {
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(w0.x, w0.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
          const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          acc0[r] = fma(dot16_eo(e0, o0, e1, o1,
                                 float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                 float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), m0a, acc0[r]);
        }
        if (has1) {
          unpack_hi4_16_eo(w1.x, w1.y, e0, o0, e1, o1);
          #pragma unroll
          for (uint r = 0u; r < R; ++r) {
            const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8;
            const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
            acc1[r] = fma(dot16_eo(e0, o0, e1, o1,
                                   float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                   float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), m1a, acc1[r]);
          }
        }
      }
      {
        float4 e0, o0, e1, o1;
        unpack_hi4_16_eo(w0.z, w0.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
          const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          acc0[r] = fma(dot16_eo(e0, o0, e1, o1,
                                 float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                 float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), m0b, acc0[r]);
        }
        if (has1) {
          unpack_hi4_16_eo(w1.z, w1.w, e0, o0, e1, o1);
          #pragma unroll
          for (uint r = 0u; r < R; ++r) {
            const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8 + 4u;
            const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
            acc1[r] = fma(dot16_eo(e0, o0, e1, o1,
                                   float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                                   float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), m1b, acc1[r]);
          }
        }
      }
    }
  }
  #pragma unroll
  for (uint r = 0u; r < R; ++r) {
    const float s0 = simd_sum(acc0[r]) * ws0;
    const float s1 = has1 ? (simd_sum(acc1[r]) * ws1) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(r) * a.out_stride;
      Y[yoff + n0] = bfloat(s0);
      if (has1) Y[yoff + n1] = bfloat(s1);
    }
  }
}

// 7a-1c. 1-col/sg (4 cols/TG, 128T) HI4_ROW_U4 decode for narrower projections (N <= 6144: o_proj, shared, dense) at R=1..3.
// Doubles grid parallelism (1024-1536 TGs on 80 M5 cores), halves weight registers, exact 0-ULP dot16_eo order!
template<uint R>
inline void gx_sioq_hi4_decode1c_impl(
    const device half*   Xrot,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 4u + sg;
  if (n0 >= a.n) return;
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const uint n_sb2  = a.k >> 5u;

  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * k_half);
  const device uchar* sub0 = SUB + size_t(n0) * k_sub;
  const float ws0 = float(S[n0]);

  float acc0[R];
  #pragma unroll
  for (uint r = 0u; r < R; ++r) acc0[r] = 0.0f;

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 w0 = wp0[sb2];
    const uchar s0b = sub0[sb2];
    const float m0a = float((s0b & 0xFu) + 1u), m0b = float((s0b >> 4u) + 1u);
    const uint base8 = sb2 << 3u;
    float4 e0, o0, e1, o1;
    unpack_hi4_16_eo(w0.x, w0.y, e0, o0, e1, o1);
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
      const device uint4* xp4 = (const device uint4*)((const device half4*)(Xrot + size_t(r) * a.k) + base8);
      const uint4 u0 = xp4[0], u1 = xp4[1];
      const half4 h0 = as_type<half4>(u0.xy), h1 = as_type<half4>(u0.zw);
      const half4 h2 = as_type<half4>(u1.xy), h3 = as_type<half4>(u1.zw);
      acc0[r] = fma(dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), m0a, acc0[r]);
    }
    unpack_hi4_16_eo(w0.z, w0.w, e0, o0, e1, o1);
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
      const device uint4* xp4 = (const device uint4*)((const device half4*)(Xrot + size_t(r) * a.k) + base8 + 4u);
      const uint4 u0 = xp4[0], u1 = xp4[1];
      const half4 h0 = as_type<half4>(u0.xy), h1 = as_type<half4>(u0.zw);
      const half4 h2 = as_type<half4>(u1.xy), h3 = as_type<half4>(u1.zw);
      acc0[r] = fma(dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w)), m0b, acc0[r]);
    }
  }
  #pragma unroll
  for (uint r = 0u; r < R; ++r) {
    const float s0 = simd_sum(acc0[r]) * ws0;
    if (lane == 0u) Y[size_t(r) * a.out_stride + n0] = bfloat(s0);
  }
}

#define DEFINE_HI4_DECODE1C(R) \
[[kernel]] void gx_sioq_hi4_decode1c_r##R( \
    const device half*   Xrot  [[buffer(0)]], \
    const device uchar*  W     [[buffer(1)]], \
    const device half*   S     [[buffer(2)]], \
    const device uchar*  SUB   [[buffer(3)]], \
    device bfloat*       Y     [[buffer(4)]], \
    constant GxSioqArgs& a     [[buffer(5)]], \
    uint3 tgid                 [[threadgroup_position_in_grid]], \
    uint  sg                   [[simdgroup_index_in_threadgroup]], \
    uint  lane                 [[thread_index_in_simdgroup]]) { \
  gx_sioq_hi4_decode1c_impl<R>(Xrot, W, S, SUB, Y, a, tgid, sg, lane); \
}

DEFINE_HI4_DECODE1C(1)
DEFINE_HI4_DECODE1C(2)
DEFINE_HI4_DECODE1C(3)

#define DEFINE_HI4_DECODE(R) \
[[kernel]] void gx_sioq_hi4_decode_r##R( \
    const device half*   Xrot  [[buffer(0)]], \
    const device uchar*  W     [[buffer(1)]], \
    const device half*   S     [[buffer(2)]], \
    const device uchar*  SUB   [[buffer(3)]], \
    device bfloat*       Y     [[buffer(4)]], \
    constant GxSioqArgs& a     [[buffer(5)]], \
    uint3 tgid                 [[threadgroup_position_in_grid]], \
    uint  sg                   [[simdgroup_index_in_threadgroup]], \
    uint  lane                 [[thread_index_in_simdgroup]]) { \
  gx_sioq_hi4_decode_impl<R>(Xrot, W, S, SUB, Y, a, tgid, sg, lane); \
}

DEFINE_HI4_DECODE(1)
DEFINE_HI4_DECODE(2)
DEFINE_HI4_DECODE(3)
DEFINE_HI4_DECODE(4)
DEFINE_HI4_DECODE(5)
DEFINE_HI4_DECODE(6)
DEFINE_HI4_DECODE(7)
DEFINE_HI4_DECODE(8)

// 4c-4. Dense HI4_ROW_U4 decode4 (4 cols/sg, 16 cols/TG, hoisting Xrot ONCE across 4 weight rows for R = 1, 2!)
template<uint R>
inline void gx_sioq_hi4_decode4_impl(
    const device half*   Xrot,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 16u + sg * 4u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u, n2 = n0 + 2u, n3 = n0 + 3u;
  const bool h1 = (n1 < a.n), h2 = (n2 < a.n), h3 = (n3 < a.n);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const uint n_sb2  = a.k >> 5u;

  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * k_half);
  const device uint4* wp1 = (const device uint4*)(W + size_t(h1 ? n1 : n0) * k_half);
  const device uint4* wp2 = (const device uint4*)(W + size_t(h2 ? n2 : n0) * k_half);
  const device uint4* wp3 = (const device uint4*)(W + size_t(h3 ? n3 : n0) * k_half);
  const device uchar* sub0 = SUB + size_t(n0) * k_sub;
  const device uchar* sub1 = SUB + size_t(h1 ? n1 : n0) * k_sub;
  const device uchar* sub2 = SUB + size_t(h2 ? n2 : n0) * k_sub;
  const device uchar* sub3 = SUB + size_t(h3 ? n3 : n0) * k_sub;
  const float ws0 = float(S[n0]);
  const float ws1 = h1 ? float(S[n1]) : 0.0f;
  const float ws2 = h2 ? float(S[n2]) : 0.0f;
  const float ws3 = h3 ? float(S[n3]) : 0.0f;

  float acc0[R], acc1[R], acc2[R], acc3[R];
  #pragma unroll
  for (uint r = 0u; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; acc2[r] = 0.0f; acc3[r] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 w0 = wp0[sb2];
    const uchar s0b = sub0[sb2];
    const float m0a = float((s0b & 0xFu) + 1u), m0b = float((s0b >> 4u) + 1u);
    uint4 w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
    float m1a = 0.0f, m1b = 0.0f, m2a = 0.0f, m2b = 0.0f, m3a = 0.0f, m3b = 0.0f;
    if (h1) { w1 = wp1[sb2]; const uchar b = sub1[sb2]; m1a = float((b & 0xFu) + 1u); m1b = float((b >> 4u) + 1u); }
    if (h2) { w2 = wp2[sb2]; const uchar b = sub2[sb2]; m2a = float((b & 0xFu) + 1u); m2b = float((b >> 4u) + 1u); }
    if (h3) { w3 = wp3[sb2]; const uchar b = sub3[sb2]; m3a = float((b & 0xFu) + 1u); m3b = float((b >> 4u) + 1u); }

    const uint base8 = sb2 << 3u;
    // Sub-block A (elems 0..15): hoist Xrot[0..R-1] ONCE across all 4 weight rows!
    {
      float4 xe0[R], xo0[R], xe1[R], xo1[R];
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8;
        const half4 q0 = xp[0], q1 = xp[1], q2 = xp[2], q3 = xp[3];
        xe0[r] = float4(q0.x, q0.z, q1.x, q1.z); xo0[r] = float4(q0.y, q0.w, q1.y, q1.w);
        xe1[r] = float4(q2.x, q2.z, q3.x, q3.z); xo1[r] = float4(q2.y, q2.w, q3.y, q3.w);
      }
      float4 e0, o0, e1, o1;
      unpack_hi4_16_eo(w0.x, w0.y, e0, o0, e1, o1);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) acc0[r] = fma(dot16_eo(e0, o0, e1, o1, xe0[r], xo0[r], xe1[r], xo1[r]), m0a, acc0[r]);
      if (h1) {
        unpack_hi4_16_eo(w1.x, w1.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc1[r] = fma(dot16_eo(e0, o0, e1, o1, xe0[r], xo0[r], xe1[r], xo1[r]), m1a, acc1[r]);
      }
      if (h2) {
        unpack_hi4_16_eo(w2.x, w2.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc2[r] = fma(dot16_eo(e0, o0, e1, o1, xe0[r], xo0[r], xe1[r], xo1[r]), m2a, acc2[r]);
      }
      if (h3) {
        unpack_hi4_16_eo(w3.x, w3.y, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc3[r] = fma(dot16_eo(e0, o0, e1, o1, xe0[r], xo0[r], xe1[r], xo1[r]), m3a, acc3[r]);
      }
    }
    // Sub-block B (elems 16..31)
    {
      float4 xe0[R], xo0[R], xe1[R], xo1[R];
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8 + 4u;
        const half4 q0 = xp[0], q1 = xp[1], q2 = xp[2], q3 = xp[3];
        xe0[r] = float4(q0.x, q0.z, q1.x, q1.z); xo0[r] = float4(q0.y, q0.w, q1.y, q1.w);
        xe1[r] = float4(q2.x, q2.z, q3.x, q3.z); xo1[r] = float4(q2.y, q2.w, q3.y, q3.w);
      }
      float4 e0, o0, e1, o1;
      unpack_hi4_16_eo(w0.z, w0.w, e0, o0, e1, o1);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) acc0[r] = fma(dot16_eo(e0, o0, e1, o1, xe0[r], xo0[r], xe1[r], xo1[r]), m0b, acc0[r]);
      if (h1) {
        unpack_hi4_16_eo(w1.z, w1.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc1[r] = fma(dot16_eo(e0, o0, e1, o1, xe0[r], xo0[r], xe1[r], xo1[r]), m1b, acc1[r]);
      }
      if (h2) {
        unpack_hi4_16_eo(w2.z, w2.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc2[r] = fma(dot16_eo(e0, o0, e1, o1, xe0[r], xo0[r], xe1[r], xo1[r]), m2b, acc2[r]);
      }
      if (h3) {
        unpack_hi4_16_eo(w3.z, w3.w, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) acc3[r] = fma(dot16_eo(e0, o0, e1, o1, xe0[r], xo0[r], xe1[r], xo1[r]), m3b, acc3[r]);
      }
    }
  }
  #pragma unroll
  for (uint r = 0u; r < R; ++r) {
    const float s0 = simd_sum(acc0[r]) * ws0;
    const float s1 = h1 ? (simd_sum(acc1[r]) * ws1) : 0.0f;
    const float s2 = h2 ? (simd_sum(acc2[r]) * ws2) : 0.0f;
    const float s3 = h3 ? (simd_sum(acc3[r]) * ws3) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(r) * a.out_stride;
      Y[yoff + n0] = bfloat(s0);
      if (h1) Y[yoff + n1] = bfloat(s1);
      if (h2) Y[yoff + n2] = bfloat(s2);
      if (h3) Y[yoff + n3] = bfloat(s3);
    }
  }
}

[[kernel]] void gx_sioq_hi4_decode4_r1(
    const device half*   Xrot  [[buffer(0)]],
    const device uchar*  W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    const device uchar*  SUB   [[buffer(3)]],
    device bfloat*       Y     [[buffer(4)]],
    constant GxSioqArgs& a     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  gx_sioq_hi4_decode4_impl<1>(Xrot, W, S, SUB, Y, a, tgid, sg, lane);
}

[[kernel]] void gx_sioq_hi4_decode4_r2(
    const device half*   Xrot  [[buffer(0)]],
    const device uchar*  W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    const device uchar*  SUB   [[buffer(3)]],
    device bfloat*       Y     [[buffer(4)]],
    constant GxSioqArgs& a     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  gx_sioq_hi4_decode4_impl<2>(Xrot, W, S, SUB, Y, a, tgid, sg, lane);
}

[[kernel]] void gx_sioq_hi4_decode_gen(
    const device half*   Xrot  [[buffer(0)]],
    const device uchar*  W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    const device uchar*  SUB   [[buffer(3)]],
    device bfloat*       Y     [[buffer(4)]],
    constant GxSioqArgs& a     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const uint n_sb2  = a.k >> 5u;
  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * k_half);
  const device uint4* wp1 = (const device uint4*)(W + size_t(has1 ? n1 : n0) * k_half);
  const device uchar* sub0 = SUB + size_t(n0) * k_sub;
  const device uchar* sub1 = SUB + size_t(has1 ? n1 : n0) * k_sub;
  const float ws0 = float(S[n0]);
  const float ws1 = has1 ? float(S[n1]) : 0.0f;

  // Single-pass over W for up to 16 rows (kills 3-4x DRAM re-reads on R=9..16!)
  for (uint r0 = 0u; r0 < a.rows; r0 += 16u) {
    const uint rcnt = min(16u, a.rows - r0);
    float acc0[16];
    float acc1[16];
    for (uint rr = 0u; rr < rcnt; ++rr) { acc0[rr] = 0.0f; acc1[rr] = 0.0f; }
    for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
      const uint4 w0 = wp0[sb2];
      const uchar s0b = sub0[sb2];
      const float m0a = float((s0b & 0xFu) + 1u), m0b = float((s0b >> 4u) + 1u);
      uint4 w1 = uint4(0u);
      float m1a = 0.0f, m1b = 0.0f;
      if (has1) {
        w1 = wp1[sb2];
        const uchar s1b = sub1[sb2];
        m1a = float((s1b & 0xFu) + 1u); m1b = float((s1b >> 4u) + 1u);
      }
      const uint base8 = sb2 << 3u;
      {
        float4 e0, o0, e1, o1, f0, p0, f1, p1;
        unpack_hi4_16_eo(w0.x, w0.y, e0, o0, e1, o1);
        if (has1) unpack_hi4_16_eo(w1.x, w1.y, f0, p0, f1, p1);
        for (uint rr = 0u; rr < rcnt; ++rr) {
          const device half4* xp = (const device half4*)(Xrot + size_t(r0 + rr) * a.k) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          acc0[rr] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), m0a, acc0[rr]);
          if (has1) acc1[rr] = fma(dot16_eo(f0, p0, f1, p1, xe0, xo0, xe1, xo1), m1a, acc1[rr]);
        }
      }
      {
        float4 e0, o0, e1, o1, f0, p0, f1, p1;
        unpack_hi4_16_eo(w0.z, w0.w, e0, o0, e1, o1);
        if (has1) unpack_hi4_16_eo(w1.z, w1.w, f0, p0, f1, p1);
        for (uint rr = 0u; rr < rcnt; ++rr) {
          const device half4* xp = (const device half4*)(Xrot + size_t(r0 + rr) * a.k) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          acc0[rr] = fma(dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1), m0b, acc0[rr]);
          if (has1) acc1[rr] = fma(dot16_eo(f0, p0, f1, p1, xe0, xo0, xe1, xo1), m1b, acc1[rr]);
        }
      }
    }
    for (uint rr = 0u; rr < rcnt; ++rr) {
      const float s0 = simd_sum(acc0[rr]) * ws0;
      const float s1 = has1 ? (simd_sum(acc1[rr]) * ws1) : 0.0f;
      if (lane == 0u) {
        const size_t yoff = size_t(r0 + rr) * a.out_stride;
        Y[yoff + n0] = bfloat(s0);
        if (has1) Y[yoff + n1] = bfloat(s1);
      }
    }
  }
}

// 4d. Zero-Drain Metal 4.1 NAX Dense HI4_ROW_U4 Prefill (64x64 tile, K multiple of 128)
// Grid: (ceil(N/64) * ceil(rows/64), 1, 1), TG: (128, 1, 1)
inline void gx_hi4_unpack64_to_i8(const device uchar* codes32, const device uchar* subs2, threadgroup int8_t* dst64) {
  const uchar sb0 = subs2[0];
  const uchar sb1 = subs2[1];
  const int8_t m[4] = {
      int8_t((sb0 & 0x0Fu) + 1u),
      int8_t((sb0 >> 4u) + 1u),
      int8_t((sb1 & 0x0Fu) + 1u),
      int8_t((sb1 >> 4u) + 1u),
  };
  const device uint4* cp4 = (const device uint4*)codes32;
  const uint4 v0 = cp4[0];
  const uint4 v1 = cp4[1];
  const uint words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  threadgroup char4* dst4 = (threadgroup char4*)dst64;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    const uint wd = words[w];
    const int8_t mv = m[w >> 1];
    // Byte-swizzled 4-nibble SIMD unpack: even=(b0..b3 low nibs), odd=(b0..b3 high nibs)
    const char4 ev = (as_type<char4>(wd & 0x0F0F0F0Fu) - char4(8)) * mv;
    const char4 od = (as_type<char4>((wd >> 4u) & 0x0F0F0F0Fu) - char4(8)) * mv;
    dst4[2 * w + 0] = char4(ev.x, od.x, ev.y, od.y);
    dst4[2 * w + 1] = char4(ev.z, od.z, ev.w, od.w);
  }
}

// 4d-heads. Batched 4-bit INT4_UNROT_U4 heads decode (embed_q K=192: 8-lane sub-warp 4 rows/sg;
//           unembed_out K=512: 16-lane sub-warp 2 rows/sg, 100% lane util, 1 iteration!)
template<uint R>
inline void gx_sioq_heads_hi4_impl(
    const device bfloat* X,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint h = tgid.y;
  if (h >= a.heads) return;
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;

  if (a.k == 192u) {
    // 8-lane sub-warp: 4 output rows/sg (16 rows/TG); lanes 0..5 load all 6 uint4s in 1 pass!
    const uint qtr = lane >> 3u;
    const uint sub = lane & 7u;
    const uint n_out = tgid.x * 16u + sg * 4u + qtr;
    const bool valid = (n_out < a.n);
    const size_t w_row = size_t(h) * a.n + (valid ? n_out : 0u);
    const float ws = valid ? float(S[w_row]) : 0.0f;
    float acc[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
    if (valid && sub < 6u) {
      const uint4 wq = ((const device uint4*)(W + w_row * k_half))[sub];
      const uchar sb = (SUB + w_row * k_sub)[sub];
      const float ma = float((sb & 0xFu) + 1u), mb = float((sb >> 4u) + 1u);
      float4 e0, o0, e1, o1;
      const uint base4 = sub << 3u;
      unpack_hi4_16_eo(wq.x, wq.y, e0, o0, e1, o1);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r) * a.heads + h) * a.in_stride) + base4;
        const bfloat4 q0 = xp[0], q1 = xp[1], q2 = xp[2], q3 = xp[3];
        const float d0 = dot16_eo(e0, o0, e1, o1,
                                  float4(q0.x, q0.z, q1.x, q1.z), float4(q0.y, q0.w, q1.y, q1.w),
                                  float4(q2.x, q2.z, q3.x, q3.z), float4(q2.y, q2.w, q3.y, q3.w));
        acc[r] = d0 * ma;
      }
      unpack_hi4_16_eo(wq.z, wq.w, e0, o0, e1, o1);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r) * a.heads + h) * a.in_stride) + base4 + 4u;
        const bfloat4 r0 = xp[0], r1 = xp[1], r2 = xp[2], r3 = xp[3];
        const float d1 = dot16_eo(e0, o0, e1, o1,
                                  float4(r0.x, r0.z, r1.x, r1.z), float4(r0.y, r0.w, r1.y, r1.w),
                                  float4(r2.x, r2.z, r3.x, r3.z), float4(r2.y, r2.w, r3.y, r3.w));
        acc[r] = fma(d1, mb, acc[r]);
      }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
      float s = acc[r];
      s += simd_shuffle_xor(s, 4u);
      s += simd_shuffle_xor(s, 2u);
      s += simd_shuffle_xor(s, 1u);
      if (sub == 0u && valid) {
        const size_t yoff = (size_t(r) * a.heads + h) * a.out_stride;
        Y[yoff + n_out] = bfloat(s * ws);
      }
    }
    return;
  }

  // K == 512 (unembed_out): 8-lane sub-warp, 4 output rows/sg (16 rows/TG), 2 uint4 iters/lane, 0% idle!
  const uint qtr = lane >> 3u;
  const uint sub = lane & 7u;
  const uint n_out = tgid.x * 16u + sg * 4u + qtr;
  const bool valid = (n_out < a.n);
  const size_t w_row = size_t(h) * a.n + (valid ? n_out : 0u);
  const float ws = valid ? float(S[w_row]) : 0.0f;
  const device uint4* uwp = (const device uint4*)(W + w_row * k_half);
  const device uchar* subp = SUB + w_row * k_sub;
  float acc[R];
  #pragma unroll
  for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
  if (valid) {
    for (uint sb2 = sub; sb2 < k_sub; sb2 += 8u) {
      const uint4 wq = uwp[sb2];
      const uchar sb = subp[sb2];
      const float ma = float((sb & 0xFu) + 1u), mb = float((sb >> 4u) + 1u);
      float4 e0, o0, e1, o1;
      const uint base4 = sb2 << 3u;
      unpack_hi4_16_eo(wq.x, wq.y, e0, o0, e1, o1);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r) * a.heads + h) * a.in_stride) + base4;
        const bfloat4 q0 = xp[0], q1 = xp[1], q2 = xp[2], q3 = xp[3];
        const float d0 = dot16_eo(e0, o0, e1, o1,
                                  float4(q0.x, q0.z, q1.x, q1.z), float4(q0.y, q0.w, q1.y, q1.w),
                                  float4(q2.x, q2.z, q3.x, q3.z), float4(q2.y, q2.w, q3.y, q3.w));
        acc[r] = fma(d0, ma, acc[r]);
      }
      unpack_hi4_16_eo(wq.z, wq.w, e0, o0, e1, o1);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r) * a.heads + h) * a.in_stride) + base4 + 4u;
        const bfloat4 r0 = xp[0], r1 = xp[1], r2 = xp[2], r3 = xp[3];
        const float d1 = dot16_eo(e0, o0, e1, o1,
                                  float4(r0.x, r0.z, r1.x, r1.z), float4(r0.y, r0.w, r1.y, r1.w),
                                  float4(r2.x, r2.z, r3.x, r3.z), float4(r2.y, r2.w, r3.y, r3.w));
        acc[r] = fma(d1, mb, acc[r]);
      }
    }
  }
  #pragma unroll
  for (uint r = 0u; r < R; ++r) {
    float s = acc[r];
    s += simd_shuffle_xor(s, 4u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 1u);
    if (sub == 0u && valid) {
      const size_t yoff = (size_t(r) * a.heads + h) * a.out_stride;
      Y[yoff + n_out] = bfloat(s * ws);
    }
  }
}

#define DEFINE_HEADS_HI4(R) \
[[kernel]] void gx_sioq_heads_hi4_r##R( \
    const device bfloat* X     [[buffer(0)]], \
    const device uchar*  W     [[buffer(1)]], \
    const device half*   S     [[buffer(2)]], \
    const device uchar*  SUB   [[buffer(3)]], \
    device bfloat*       Y     [[buffer(4)]], \
    constant GxSioqArgs& a     [[buffer(5)]], \
    uint3 tgid                 [[threadgroup_position_in_grid]], \
    uint  sg                   [[simdgroup_index_in_threadgroup]], \
    uint  lane                 [[thread_index_in_simdgroup]]) { \
  gx_sioq_heads_hi4_impl<R>(X, W, S, SUB, Y, a, tgid, sg, lane); \
}

DEFINE_HEADS_HI4(1)
DEFINE_HEADS_HI4(2)
DEFINE_HEADS_HI4(3)
DEFINE_HEADS_HI4(4)
DEFINE_HEADS_HI4(5)
DEFINE_HEADS_HI4(6)
DEFINE_HEADS_HI4(7)
DEFINE_HEADS_HI4(8)

[[kernel]] void gx_sioq_heads_hi4_gen(
    const device bfloat* X     [[buffer(0)]],
    const device uchar*  W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    const device uchar*  SUB   [[buffer(3)]],
    device bfloat*       Y     [[buffer(4)]],
    constant GxSioqArgs& a     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x * 4u + sg;
  const uint h = tgid.y;
  const uint r0 = tgid.z * 8u;
  if (n >= a.n || h >= a.heads || r0 >= a.rows) return;
  const uint rcnt = min(8u, a.rows - r0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const size_t w_row = size_t(h) * a.n + n;
  const device uint4* uwp = (const device uint4*)(W + w_row * k_half);
  const device uchar* subp = SUB + w_row * k_sub;
  const float ws = float(S[w_row]);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint sb2 = lane; sb2 < k_sub; sb2 += 32u) {
    const uint4 wq = uwp[sb2];
    const uchar sb = subp[sb2];
    const float ma = float((sb & 0xFu) + 1u), mb = float((sb >> 4u) + 1u);
    float4 e0, o0, e1, o1, f0, p0, f1, p1;
    unpack_hi4_16_eo(wq.x, wq.y, e0, o0, e1, o1);
    unpack_hi4_16_eo(wq.z, wq.w, f0, p0, f1, p1);
    const uint base4 = sb2 << 3u;
    for (uint rr = 0u; rr < rcnt; ++rr) {
      const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r0 + rr) * a.heads + h) * a.in_stride) + base4;
      const bfloat4 q0 = xp[0], q1 = xp[1], q2 = xp[2], q3 = xp[3];
      const float d0 = dot16_eo(e0, o0, e1, o1,
                                float4(q0.x, q0.z, q1.x, q1.z), float4(q0.y, q0.w, q1.y, q1.w),
                                float4(q2.x, q2.z, q3.x, q3.z), float4(q2.y, q2.w, q3.y, q3.w));
      const bfloat4 r_0 = xp[4], r_1 = xp[5], r_2 = xp[6], r_3 = xp[7];
      const float d1 = dot16_eo(f0, p0, f1, p1,
                                float4(r_0.x, r_0.z, r_1.x, r_1.z), float4(r_0.y, r_0.w, r_1.y, r_1.w),
                                float4(r_2.x, r_2.z, r_3.x, r_3.z), float4(r_2.y, r_2.w, r_3.y, r_3.w));
      acc[rr] = fma(d1, mb, fma(d0, ma, acc[rr]));
    }
  }
  for (uint rr = 0u; rr < rcnt; ++rr) {
    const float s = simd_sum(acc[rr]);
    if (lane == 0u) Y[(size_t(r0 + rr) * a.heads + h) * a.out_stride + n] = bfloat(s * ws);
  }
}

// Metal 4.1 NAX Zero-Drain Batched HI4 Head Prefill (64x64 tile, K multiple of 64)
[[kernel]] void gx_sioq_heads_hi4_prefill(
    const device int8_t* act_i8  [[buffer(0)]],
    const device float*  act_sc  [[buffer(1)]],
    const device uchar*  W       [[buffer(2)]],
    const device half*   S       [[buffer(3)]],
    const device uchar*  SUB     [[buffer(4)]],
    device bfloat*       Y       [[buffer(5)]],
    constant GxSioqArgs& a       [[buffer(6)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 64;
  const int row0 = int(tgid.y) * 64;
  const int h    = int(tgid.z);
  const int live_rows = min(64, int(a.rows) - row0);
  const int live_cols = min(64, int(a.n) - col0);
  if (live_rows <= 0 || live_cols <= 0 || h >= int(a.heads)) return;

  threadgroup int8_t tg_a[64 * 64];
  threadgroup int8_t tg_w[64 * 64];

  const int t = int(sg) * 32 + int(lane);
  const int r_loc = t >> 1;
  const int half_k = t & 1;
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const int n_tiles = int(a.k) >> 6;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(64, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc0 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto acc1 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc0.get_capacity();
  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) { acc0[e] = 0; acc1[e] = 0; }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const int wr_src = col0 + (t < live_cols ? t : 0);
  const device int8_t* ap_base = act_i8 + (size_t(h) * a.rows + ar_src) * a.k + half_k * 32;
  const device uchar*  wp_base = W + (size_t(h) * a.n + wr_src) * (a.k >> 1u);
  const device uchar*  sub_base = SUB + (size_t(h) * a.n + wr_src) * (a.k >> 5u);
  threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 64 + half_k * 32);

  for (int kt = 0; kt < n_tiles; ++kt) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_a = (const device uint4*)(ap_base + size_t(kt) * 64);
    tga4[0] = src_a[0]; tga4[1] = src_a[1];
    if (t < 64) {
      gx_hi4_unpack64_to_i8(wp_base + size_t(kt) * 32u, sub_base + size_t(kt) * 2u, tg_w + t * 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a0 = a_ten.slice(0, tm);
    auto a1 = a_ten.slice(0, tm + 16);
    auto b0 = b_ten.slice(0, tn);
    op_acc.run(a0, b0, acc0);
    if (tm + 16 < live_rows) op_acc.run(a1, b0, acc1);
  }

  const device float* h_asc = act_sc + size_t(h) * a.rows;
  const device half*  h_wsc = S + size_t(h) * a.n + col0;
  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc0.get_multidimensional_index(e);
      const int cc = tn + int(idx[0]);
      const int r0 = tm + int(idx[1]);
      const int r1 = r0 + 16;
      if (cc < live_cols) {
        const float ws = float(h_wsc[cc]);
        if (r0 < live_rows) {
          const size_t yoff = (size_t(row0 + r0) * a.heads + h) * a.out_stride + (col0 + cc);
          Y[yoff] = bfloat((float(acc0[e]) * h_asc[row0 + r0]) * ws);
        }
        if (r1 < live_rows) {
          const size_t yoff = (size_t(row0 + r1) * a.heads + h) * a.out_stride + (col0 + cc);
          Y[yoff] = bfloat((float(acc1[e]) * h_asc[row0 + r1]) * ws);
        }
      }
    }
  }
}

[[kernel]] void gx_sioq_hi4_prefill_row(
    const device int8_t* act_i8  [[buffer(0)]],
    const device float*  act_sc  [[buffer(1)]],
    const device uchar*  W       [[buffer(2)]],
    const device half*   S       [[buffer(3)]],
    const device uchar*  SUB     [[buffer(4)]],
    device bfloat*       Y       [[buffer(5)]],
    constant GxSioqArgs& a       [[buffer(6)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  constexpr int GT_GROUP = 32;
  const int T = (int(a.rows) + 63) / 64;
  const int NC = (int(a.n) + 63) / 64;
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int gl = min(GT_GROUP, NC - g * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int row0 = (rem / gl) * 64;
  const int col0 = (g * GT_GROUP + rem % gl) * 64;
  const int live_rows = min(64, int(a.rows) - row0);
  const int live_cols = min(64, int(a.n) - col0);
  if (live_rows <= 0 || live_cols <= 0) return;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];

  const int t = int(sg) * 32 + int(lane);
  const int r_loc = t >> 1;
  const int half_k = t & 1;
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const int nb = int(a.k) >> 7;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc0 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto acc1 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc0.get_capacity();
  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) { acc0[e] = 0; acc1[e] = 0; }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const int wr_src = col0 + (r_loc < live_cols ? r_loc : 0);
  const device int8_t* ap_base = act_i8 + size_t(ar_src) * a.k + half_k * 64;
  const device uchar* wc_base = W + size_t(wr_src) * (a.k >> 1u) + half_k * 32;
  const device uchar* wa_base = SUB + size_t(wr_src) * (a.k >> 5u) + half_k * 2;
  threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 128 + half_k * 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
    tga4[0] = src_a[0]; tga4[1] = src_a[1]; tga4[2] = src_a[2]; tga4[3] = src_a[3];
    gx_hi4_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + r_loc * 128 + half_k * 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a00 = a_ten.slice(0, tm);
    auto a01 = a_ten.slice(64, tm);
    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    op_acc.run(a00, b0, acc0);
    op_acc.run(a01, b1, acc0);
    if (tm + 16 < live_rows) {
      auto a10 = a_ten.slice(0, tm + 16);
      auto a11 = a_ten.slice(64, tm + 16);
      op_acc.run(a10, b0, acc1);
      op_acc.run(a11, b1, acc1);
    }
  }

  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc0.get_multidimensional_index(e);
      const int cc = tn + int(idx[0]);
      const int r0 = tm + int(idx[1]);
      const int r1 = r0 + 16;
      if (cc < live_cols) {
        const float ws = float(S[col0 + cc]);
        if (r0 < live_rows) Y[size_t(row0 + r0) * a.out_stride + (col0 + cc)] = bfloat((float(acc0[e]) * act_sc[row0 + r0]) * ws);
        if (r1 < live_rows) Y[size_t(row0 + r1) * a.out_stride + (col0 + cc)] = bfloat((float(acc1[e]) * act_sc[row0 + r1]) * ws);
      }
    }
  }
}

// =================================================================================================
// 7. Apple M5 Metal 4.1 FP16-NAX Small-M (R = 3..8) Dense Linears: HI8 & HI4 (half x half -> float)
//    8-SG K-split (256 threads, 32 cols/TG), coalesced uint4/ushort4 + 4-lane shuffle transpose!
//    Zero INT8 activation quantization error; exact integer weight representation in half!
// =================================================================================================
inline short2 gx_frag_home(ushort l) {
  return short2(short((l & 8u) + ((l & 1u) << 2u)), short(((l & 16u) >> 2u) | ((l >> 1u) & 3u)));
}

inline uint4 gx_xpose4_u32(uint4 q, bool p0, bool p1) {
  const uint2 s1 = simd_shuffle_xor(p0 ? uint2(q.x, q.z) : uint2(q.y, q.w), 1u);
  const uint a0 = p0 ? s1.x : q.x;
  const uint a1 = p0 ? q.y  : s1.x;
  const uint a2 = p0 ? s1.y : q.z;
  const uint a3 = p0 ? q.w  : s1.y;
  const uint2 s2 = simd_shuffle_xor(p1 ? uint2(a0, a1) : uint2(a2, a3), 8u);
  return uint4(p1 ? s2.x : a0, p1 ? s2.y : a1, p1 ? a2 : s2.x, p1 ? a3 : s2.y);
}

inline half4 gx_hi4_unpack4_half(ushort b2, half m) {
  const ushort4 v = (ushort4(b2) >> ushort4(0u, 4u, 8u, 12u)) & ushort4(0xFu);
  return fma(half4(v), half4(m), half4(-8.0h * m));
}

// Grid: (ceil(N / 32), 1, 1), TG: (256, 1, 1) — 8-SG K-split HI8 dense decode R=6..8 (smashes opt-v8b 8-row!)
[[kernel, max_total_threads_per_threadgroup(256)]] void gx_sioq_hi8_nax_r8(
    const device half*   Xrot  [[buffer(0)]],
    const device int8_t* W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    device bfloat*       Y     [[buffer(3)]],
    constant GxSioqArgs& a     [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint o_sg = tgid.x * 32u;
  if (o_sg >= a.n) return;
  const short2 home = gx_frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool p0 = (lane & 1u) != 0u, p1 = (lane & 8u) != 0u;
  const bool full_n = (o_sg + 32u <= a.n);
  const bool v0 = full_n || (o_sg + hy < a.n);
  const bool v1 = full_n || (o_sg + hy + 8u < a.n);
  const bool v2 = full_n || (o_sg + hy + 16u < a.n);
  const bool v3 = full_n || (o_sg + hy + 24u < a.n);
  const device uchar* w0 = v0 ? (reinterpret_cast<const device uchar*>(W) + size_t(o_sg + hy) * a.k + hx * 4u) : nullptr;
  const device uchar* w1 = v1 ? (reinterpret_cast<const device uchar*>(W) + size_t(o_sg + hy + 8u) * a.k + hx * 4u) : nullptr;
  const device uchar* w2 = v2 ? (reinterpret_cast<const device uchar*>(W) + size_t(o_sg + hy + 16u) * a.k + hx * 4u) : nullptr;
  const device uchar* w3 = v3 ? (reinterpret_cast<const device uchar*>(W) + size_t(o_sg + hy + 24u) * a.k + hx * 4u) : nullptr;

  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>,
      metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma unroll
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  left[4] = 0.0h; left[5] = 0.0h; left[6] = 0.0h; left[7] = 0.0h;

  const bool live_row = (hy < a.rows);
  const device half* x_row = live_row ? (Xrot + size_t(hy) * a.k + hx) : nullptr;
  const uint n_k64 = a.k >> 6u;

  for (uint kb = sg; kb < n_k64; kb += 8u) {
    const uint boff = kb << 6u;
    const uint4 q0 = v0 ? *reinterpret_cast<const device uint4*>(w0 + boff) : uint4(0u);
    const uint4 q1 = v1 ? *reinterpret_cast<const device uint4*>(w1 + boff) : uint4(0u);
    const uint4 q2 = v2 ? *reinterpret_cast<const device uint4*>(w2 + boff) : uint4(0u);
    const uint4 q3 = v3 ? *reinterpret_cast<const device uint4*>(w3 + boff) : uint4(0u);
    const uint4 t0 = gx_xpose4_u32(q0, p0, p1);
    const uint4 t1 = gx_xpose4_u32(q1, p0, p1);
    const uint4 t2 = gx_xpose4_u32(q2, p0, p1);
    const uint4 t3 = gx_xpose4_u32(q3, p0, p1);
    #pragma unroll
    for (uint kk = 0u; kk < 4u; ++kk) {
      const half4 lx = live_row ? *reinterpret_cast<const device half4*>(x_row + boff + (kk << 4u)) : half4(0.0h);
      const half4 r0 = half4(as_type<char4>(t0[kk]));
      const half4 r1 = half4(as_type<char4>(t1[kk]));
      const half4 r2 = half4(as_type<char4>(t2[kk]));
      const half4 r3 = half4(as_type<char4>(t3[kk]));
      left[0] = lx.x; left[1] = lx.y; left[2] = lx.z; left[3] = lx.w;
      right[0] = r0.x; right[1] = r0.y; right[2] = r0.z; right[3] = r0.w;
      right[4] = r1.x; right[5] = r1.y; right[6] = r1.z; right[7] = r1.w;
      right[8] = r2.x; right[9] = r2.y; right[10] = r2.z; right[11] = r2.w;
      right[12] = r3.x; right[13] = r3.y; right[14] = r3.z; right[15] = r3.w;
      op.run(left, right, acc);
    }
  }

  threadgroup float part[8 * 8 * 32];
  if (live_row) {
    const uint base = (sg * 8u + hy) * 32u + hx;
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < a.rows) {
    const uint col = o_sg + lane;
    if (col < a.n) {
      float v = part[sg * 32u + lane];
      #pragma unroll
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      Y[size_t(sg) * a.out_stride + col] = bfloat(v * float(S[col]));
    }
  }
}

// Grid: (ceil(N / 32), 1, 1), TG: (256, 1, 1) — 8-SG K-split HI4 dense decode R=6..8
[[kernel, max_total_threads_per_threadgroup(256)]] void gx_sioq_hi4_nax_r8(
    const device half*   Xrot  [[buffer(0)]],
    const device uchar*  W     [[buffer(1)]],
    const device half*   S     [[buffer(2)]],
    const device uchar*  SUB   [[buffer(3)]],
    device bfloat*       Y     [[buffer(4)]],
    constant GxSioqArgs& a     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint o_sg = tgid.x * 32u;
  if (o_sg >= a.n) return;
  const short2 home = gx_frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool p0 = (lane & 1u) != 0u, p1 = (lane & 8u) != 0u;
  const bool full_n = (o_sg + 32u <= a.n);
  const bool v0 = full_n || (o_sg + hy < a.n);
  const bool v1 = full_n || (o_sg + hy + 8u < a.n);
  const bool v2 = full_n || (o_sg + hy + 16u < a.n);
  const bool v3 = full_n || (o_sg + hy + 24u < a.n);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uchar* w0 = v0 ? (W + size_t(o_sg + hy) * k_half + hx * 2u) : nullptr;
  const device uchar* w1 = v1 ? (W + size_t(o_sg + hy + 8u) * k_half + hx * 2u) : nullptr;
  const device uchar* w2 = v2 ? (W + size_t(o_sg + hy + 16u) * k_half + hx * 2u) : nullptr;
  const device uchar* w3 = v3 ? (W + size_t(o_sg + hy + 24u) * k_half + hx * 2u) : nullptr;
  const device uchar* s0 = v0 ? (SUB + size_t(o_sg + hy) * k_sub) : nullptr;
  const device uchar* s1 = v1 ? (SUB + size_t(o_sg + hy + 8u) * k_sub) : nullptr;
  const device uchar* s2 = v2 ? (SUB + size_t(o_sg + hy + 16u) * k_sub) : nullptr;
  const device uchar* s3 = v3 ? (SUB + size_t(o_sg + hy + 24u) * k_sub) : nullptr;

  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>,
      metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma unroll
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  left[4] = 0.0h; left[5] = 0.0h; left[6] = 0.0h; left[7] = 0.0h;

  const bool live_row = (hy < a.rows);
  const device half* x_row = live_row ? (Xrot + size_t(hy) * a.k + hx) : nullptr;
  const uint n_k64 = a.k >> 6u;

  for (uint kb = sg; kb < n_k64; kb += 8u) {
    const uint boff = kb << 6u;
    const uint woff = kb << 5u;
    const uint soff = kb << 1u;
    const ushort4 q0 = v0 ? *reinterpret_cast<const device ushort4*>(w0 + woff) : ushort4(0u);
    const ushort4 q1 = v1 ? *reinterpret_cast<const device ushort4*>(w1 + woff) : ushort4(0u);
    const ushort4 q2 = v2 ? *reinterpret_cast<const device ushort4*>(w2 + woff) : ushort4(0u);
    const ushort4 q3 = v3 ? *reinterpret_cast<const device ushort4*>(w3 + woff) : ushort4(0u);
    const uint4 t0 = gx_xpose4_u32(uint4(q0), p0, p1);
    const uint4 t1 = gx_xpose4_u32(uint4(q1), p0, p1);
    const uint4 t2 = gx_xpose4_u32(uint4(q2), p0, p1);
    const uint4 t3 = gx_xpose4_u32(uint4(q3), p0, p1);
    const ushort sb0 = v0 ? *reinterpret_cast<const device ushort*>(s0 + soff) : 0u;
    const ushort sb1 = v1 ? *reinterpret_cast<const device ushort*>(s1 + soff) : 0u;
    const ushort sb2 = v2 ? *reinterpret_cast<const device ushort*>(s2 + soff) : 0u;
    const ushort sb3 = v3 ? *reinterpret_cast<const device ushort*>(s3 + soff) : 0u;
    const half m0[4] = { half((sb0 & 0xFu) + 1u), half(((sb0 >> 4u) & 0xFu) + 1u), half(((sb0 >> 8u) & 0xFu) + 1u), half(((sb0 >> 12u) & 0xFu) + 1u) };
    const half m1[4] = { half((sb1 & 0xFu) + 1u), half(((sb1 >> 4u) & 0xFu) + 1u), half(((sb1 >> 8u) & 0xFu) + 1u), half(((sb1 >> 12u) & 0xFu) + 1u) };
    const half m2[4] = { half((sb2 & 0xFu) + 1u), half(((sb2 >> 4u) & 0xFu) + 1u), half(((sb2 >> 8u) & 0xFu) + 1u), half(((sb2 >> 12u) & 0xFu) + 1u) };
    const half m3[4] = { half((sb3 & 0xFu) + 1u), half(((sb3 >> 4u) & 0xFu) + 1u), half(((sb3 >> 8u) & 0xFu) + 1u), half(((sb3 >> 12u) & 0xFu) + 1u) };
    #pragma unroll
    for (uint kk = 0u; kk < 4u; ++kk) {
      const half4 lx = live_row ? *reinterpret_cast<const device half4*>(x_row + boff + (kk << 4u)) : half4(0.0h);
      const half4 r0 = v0 ? gx_hi4_unpack4_half(ushort(t0[kk]), m0[kk]) : half4(0.0h);
      const half4 r1 = v1 ? gx_hi4_unpack4_half(ushort(t1[kk]), m1[kk]) : half4(0.0h);
      const half4 r2 = v2 ? gx_hi4_unpack4_half(ushort(t2[kk]), m2[kk]) : half4(0.0h);
      const half4 r3 = v3 ? gx_hi4_unpack4_half(ushort(t3[kk]), m3[kk]) : half4(0.0h);
      left[0] = lx.x; left[1] = lx.y; left[2] = lx.z; left[3] = lx.w;
      right[0] = r0.x; right[1] = r0.y; right[2] = r0.z; right[3] = r0.w;
      right[4] = r1.x; right[5] = r1.y; right[6] = r1.z; right[7] = r1.w;
      right[8] = r2.x; right[9] = r2.y; right[10] = r2.z; right[11] = r2.w;
      right[12] = r3.x; right[13] = r3.y; right[14] = r3.z; right[15] = r3.w;
      op.run(left, right, acc);
    }
  }

  threadgroup float part[8 * 8 * 32];
  if (live_row) {
    const uint base = (sg * 8u + hy) * 32u + hx;
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < a.rows) {
    const uint col = o_sg + lane;
    if (col < a.n) {
      float v = part[sg * 32u + lane];
      #pragma unroll
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      Y[size_t(sg) * a.out_stride + col] = bfloat(v * float(S[col]));
    }
  }
}

// =================================================================================================
// 8. Round 7B Zero-Round-Trip Fused Norm + HWIDE-2048 Rotation Kernels
//    Eliminates 230+ act_rot_hwide_f16 launches & 230+ barriers per decode forward!
// =================================================================================================
struct GxSioqRow {
  uint slot, pos, list, nkeys;
};

struct GxSioqNormRotArgs {
  uint  rows;
  uint  width;
  uint  in_stride;
  uint  heads;
  float eps;
  uint  pad0;
};

inline void gx_hwide2048_in_tg(threadgroup float4* sm4, device half* dst, uint tid) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint h4 = 32u; h4 < 512u; h4 <<= 1u) {
    const uint mask = h4 - 1u;
    const uint j4   = tid & mask;
    const uint i0_4 = ((tid & ~mask) << 1u) | j4;
    const float4 u = sm4[i0_4];
    const float4 v = sm4[i0_4 + h4];
    sm4[i0_4]      = u + v;
    sm4[i0_4 + h4] = u - v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // inv_extra = 1/sqrt(2048/128) = 1/4 = 0.25f
  *(device half4*)(dst + (tid << 2u)) = half4(sm4[tid] * 0.25f);
  *(device half4*)(dst + ((tid + 256u) << 2u)) = half4(sm4[tid + 256u] * 0.25f);
}

// 8a. Fused gx_prep + HWIDE-2048(s.qr -> XROT) — kills 78 act_rot_hwide_f16 launches & 78 barriers!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void gx_sioq_prep_rot(
    const device bfloat*     qa        [[buffer(0)]],
    const device bfloat*     kva       [[buffer(1)]],
    const device bfloat*     w_qa      [[buffer(2)]],
    const device bfloat*     w_kva     [[buffer(3)]],
    const device float*      inv       [[buffer(4)]],
    const device GxSioqRow*  rows      [[buffer(5)]],
    const device int8_t*     rot_signs [[buffer(6)]],
    device bfloat*           qr        [[buffer(7)]],
    device bfloat*           cache     [[buffer(8)]],
    device half*             XROT      [[buffer(9)]],
    constant GxSioqNormRotArgs& a      [[buffer(10)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]) {
  constexpr uint QA = 2048u, LAT = 512u, ROPE = 64u, KEY = 576u;
  threadgroup float part[2][8];
  threadgroup float4 sm4[512]; // 8 KiB
  const device bfloat* x = qa + size_t(row) * (a.in_stride ? a.in_stride : QA);
  const device bfloat* k = kva + size_t(row) * (a.in_stride ? a.in_stride : KEY);
  float sq = 0.0f, sk = 0.0f;
  for (uint i = tid; i < QA; i += 256u) { const float v = float(x[i]); sq = fma(v, v, sq); }
  for (uint i = tid; i < LAT; i += 256u) { const float v = float(k[i]); sk = fma(v, v, sk); }
  sq = simd_sum(sq);
  sk = simd_sum(sk);
  if (lane == 0u) { part[0][sg] = sq; part[1][sg] = sk; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vq = 0.0f, vk = 0.0f;
  for (uint g = 0u; g < 8u; ++g) { vq += part[0][g]; vk += part[1][g]; }
  const float rq = precise::rsqrt(vq / float(QA) + a.eps);
  const float rk = precise::rsqrt(vk / float(LAT) + a.eps);

  // Cache latent KV + RoPE key
  const GxSioqRow r = rows[row];
  device bfloat* key = cache + size_t(r.pos) * KEY;
  for (uint i = tid; i < LAT; i += 256u) key[i] = bfloat(float(w_kva[i]) * (float(k[i]) * rk));
  if (tid < ROPE / 2u) {
    const float ang = float(r.pos) * inv[tid];
    const float cc = precise::cos(ang), ss = precise::sin(ang);
    const float k0 = float(k[LAT + 2u * tid]), k1 = float(k[LAT + 2u * tid + 1u]);
    key[LAT + tid] = bfloat(fma(k0, cc, -(k1 * ss)));
    key[LAT + ROPE / 2u + tid] = bfloat(fma(k1, cc, k0 * ss));
  }

  // Norm q_a -> qr + fused H128 -> HWIDE-2048 -> XROT[row, 0..2047]
  device bfloat* qr_row = qr + size_t(row) * QA;
  #pragma unroll
  for (uint sb = sg; sb < 16u; sb += 8u) {
    const uint k_loc = (sb << 7u) + (lane << 2u);
    const bfloat4 xv = *(const device bfloat4*)(x + k_loc);
    const bfloat4 wv = *(const device bfloat4*)(w_qa + k_loc);
    const bfloat4 qv = bfloat4(float4(wv) * (float4(xv) * rq));
    *(device bfloat4*)(qr_row + k_loc) = qv;
    const char4 sv = *(const device char4*)(rot_signs + k_loc);
    float v[4] = {
      float(qv.x) * float(sv.x),
      float(qv.y) * float(sv.y),
      float(qv.z) * float(sv.z),
      float(qv.w) * float(sv.w),
    };
    gx_fwht128_simd(v, lane);
    sm4[k_loc >> 2u] = float4(v[0], v[1], v[2], v[3]);
  }
  gx_hwide2048_in_tg(sm4, XROT + size_t(row) * QA, tid);
}

// 8b. Fused gx_add_norm + HWIDE-2048(out -> XROT) for H=6144 (3 x 2048 chunks) — kills 78+ launches & barriers!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void gx_sioq_add_norm_rot(
    device float*        R         [[buffer(0)]],
    const device bfloat* X         [[buffer(1)]],
    const device bfloat* w         [[buffer(2)]],
    const device int8_t* rot_signs [[buffer(3)]],
    device bfloat*       out       [[buffer(4)]],
    device half*         XROT      [[buffer(5)]],
    constant GxSioqNormRotArgs& a  [[buffer(6)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  threadgroup float4 sm4[512]; // 8 KiB reused across 3 chunks of 2048
  const uint vecs = a.width >> 2u;
  device float4* xv = (device float4*)(R + size_t(row) * a.width);
  const device bfloat4* yv = (const device bfloat4*)(X + size_t(row) * a.width);
  float s = 0.0f;
  for (uint i = tid; i < vecs; i += 256u) {
    const float4 v = xv[i] + float4(yv[i]);
    xv[i] = v;
    s = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, s))));
  }
  s = simd_sum(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0u; g < 8u; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);

  const device bfloat4* wv = (const device bfloat4*)w;
  device bfloat4* ov = (device bfloat4*)(out + size_t(row) * a.width);
  device half* xrot_row = XROT + size_t(row) * a.width;
  const uint n_chunks = a.width >> 11u; // 6144 / 2048 = 3
  for (uint c = 0u; c < n_chunks; ++c) {
    const uint base = c << 11u;
    const uint base4 = base >> 2u;
    if (c > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint sb = sg; sb < 16u; sb += 8u) {
      const uint k_loc = (sb << 7u) + (lane << 2u);
      const uint idx4 = base4 + (k_loc >> 2u);
      const bfloat4 nv = bfloat4(float4(wv[idx4]) * (xv[idx4] * rs));
      ov[idx4] = nv;
      const char4 sv = *(const device char4*)(rot_signs + base + k_loc);
      float v[4] = {
        float(nv.x) * float(sv.x),
        float(nv.y) * float(sv.y),
        float(nv.z) * float(sv.z),
        float(nv.w) * float(sv.w),
      };
      gx_fwht128_simd(v, lane);
      sm4[k_loc >> 2u] = float4(v[0], v[1], v[2], v[3]);
    }
    gx_hwide2048_in_tg(sm4, xrot_row + base, tid);
  }
}

// 8c. Fused gx_moe_add_norm + HWIDE-2048(out -> XROT) for H=6144 (replaces moe_partials + moe_normalize + act_rot!)
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void gx_sioq_moe_add_norm_rot(
    device float*        R         [[buffer(0)]],
    const device bfloat* Y         [[buffer(1)]],
    const device float*  wts       [[buffer(2)]],
    const device bfloat* shared    [[buffer(3)]],
    const device bfloat* w         [[buffer(4)]],
    const device int8_t* rot_signs [[buffer(5)]],
    device bfloat*       out       [[buffer(6)]],
    device half*         XROT      [[buffer(7)]],
    constant GxSioqNormRotArgs& a  [[buffer(8)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  threadgroup float4 sm4[512]; // 8 KiB
  const uint vecs = a.width >> 2u;
  const uint k = a.heads;
  float wk[8];
  for (uint j = 0u; j < k; ++j) wk[j] = wts[row * k + j];
  device float4* xv = (device float4*)(R + size_t(row) * a.width);
  const device bfloat4* sv_in = (const device bfloat4*)(shared + size_t(row) * a.width);
  const device bfloat4* yv = (const device bfloat4*)(Y + size_t(row) * k * a.width);
  float s = 0.0f;
  for (uint i = tid; i < vecs; i += 256u) {
    float4 sum = float4(0.0f);
    for (uint j = 0u; j < k; ++j) sum += wk[j] * float4(yv[size_t(j) * vecs + i]);
    const float4 v = xv[i] + float4(bfloat4(sum)) + float4(sv_in[i]);
    xv[i] = v;
    s = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, s))));
  }
  s = simd_sum(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint g = 0u; g < 8u; ++g) var += part[g];
  const float rs = precise::rsqrt(var / float(a.width) + a.eps);

  const device bfloat4* wv = (const device bfloat4*)w;
  device bfloat4* ov = (device bfloat4*)(out + size_t(row) * a.width);
  device half* xrot_row = XROT + size_t(row) * a.width;
  const uint n_chunks = a.width >> 11u;
  for (uint c = 0u; c < n_chunks; ++c) {
    const uint base = c << 11u;
    const uint base4 = base >> 2u;
    if (c > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint sb = sg; sb < 16u; sb += 8u) {
      const uint k_loc = (sb << 7u) + (lane << 2u);
      const uint idx4 = base4 + (k_loc >> 2u);
      const bfloat4 nv = bfloat4(float4(wv[idx4]) * (xv[idx4] * rs));
      ov[idx4] = nv;
      const char4 sv = *(const device char4*)(rot_signs + base + k_loc);
      float v[4] = {
        float(nv.x) * float(sv.x),
        float(nv.y) * float(sv.y),
        float(nv.z) * float(sv.z),
        float(nv.w) * float(sv.w),
      };
      gx_fwht128_simd(v, lane);
      sm4[k_loc >> 2u] = float4(v[0], v[1], v[2], v[3]);
    }
    gx_hwide2048_in_tg(sm4, xrot_row + base, tid);
  }
}

// 8d. Multi-TG add_partials: 32 TGs/row (1024 threads/row, replaces 1-core add_norm!)
// Grid: (32, rows, 1), TG: (32, 1, 1)
[[kernel, max_total_threads_per_threadgroup(32)]] void gx_sioq_add_partials(
    device float*        R         [[buffer(0)]],
    const device bfloat* Y         [[buffer(1)]],
    device float*        partials  [[buffer(2)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint sg = tgid.x;
  const uint row = tgid.y;
  const uint t = (sg << 5u) + lane;
  float sq = 0.0f;
  const size_t base = size_t(row) * 6144u;
  for (uint i = t; i < 6144u; i += 1024u) {
    const float v = R[base + i] + float(Y[base + i]);
    R[base + i] = v;
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  if (lane == 0u) partials[size_t(row) * 32u + sg] = sq;
}

// 8e. Parallel 48-TG/row add_norm + H128 rotation -> s.x AND XROT (ZERO TGEM, ZERO barriers!)
// Grid: (48, rows, 1), TG: (32, 1, 1)
[[kernel, max_total_threads_per_threadgroup(32)]] void gx_sioq_add_norm_h128(
    const device float*  R         [[buffer(0)]],
    const device float*  partials  [[buffer(1)]],
    const device bfloat* w         [[buffer(2)]],
    const device int8_t* rot_signs [[buffer(3)]],
    device bfloat*       out       [[buffer(4)]],
    device half*         XROT      [[buffer(5)]],
    constant GxSioqNormRotArgs& a  [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint row = tgid.y;
  const float var = simd_sum(partials[size_t(row) * 32u + lane]);
  const float rs = precise::rsqrt(var / 6144.0f + a.eps);
  const uint off = (blk << 7u) + (lane << 2u);
  const size_t row_off = size_t(row) * 6144u + off;
  const float4 rv = *(const device float4*)(R + row_off);
  const bfloat4 wv = *(const device bfloat4*)(w + off);
  const bfloat4 nv = bfloat4(float4(wv) * (rv * rs));
  *(device bfloat4*)(out + row_off) = nv;
  const char4 sv = *(const device char4*)(rot_signs + off);
  float v[4] = {
    float(nv.x) * float(sv.x),
    float(nv.y) * float(sv.y),
    float(nv.z) * float(sv.z),
    float(nv.w) * float(sv.w),
  };
  gx_fwht128_simd(v, lane);
  *(device half4*)(XROT + row_off) = half4(v[0], v[1], v[2], v[3]);
}

// 8f. Parallel 3-TG/row moe_normalize + HWIDE-2048 rotation -> s.x AND XROT (read-only R, ZERO coherence hazard!)
// Grid: (3, rows, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void gx_sioq_moe_normalize_rot(
    const device float*  R         [[buffer(0)]],
    const device float*  partials  [[buffer(1)]],
    const device bfloat* w         [[buffer(2)]],
    const device int8_t* rot_signs [[buffer(3)]],
    device bfloat*       out       [[buffer(4)]],
    device half*         XROT      [[buffer(5)]],
    constant GxSioqNormRotArgs& a  [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint chunk = tgid.x;
  const uint row = tgid.y;
  const float var = simd_sum(partials[size_t(row) * 32u + lane]);
  const float rs = precise::rsqrt(var / 6144.0f + a.eps);
  const uint base = chunk << 11u; // 0, 2048, 4096
  const uint base4 = base >> 2u;
  const device float4* xv = (const device float4*)(R + size_t(row) * 6144u);
  const device bfloat4* wv = (const device bfloat4*)w;
  device bfloat4* ov = (device bfloat4*)(out + size_t(row) * 6144u);
  threadgroup float4 sm4[512]; // 8 KiB
  #pragma unroll
  for (uint sb = sg; sb < 16u; sb += 8u) {
    const uint k_loc = (sb << 7u) + (lane << 2u);
    const uint idx4 = base4 + (k_loc >> 2u);
    const bfloat4 nv = bfloat4(float4(wv[idx4]) * (xv[idx4] * rs));
    ov[idx4] = nv;
    const char4 sv = *(const device char4*)(rot_signs + base + k_loc);
    float v[4] = {
      float(nv.x) * float(sv.x),
      float(nv.y) * float(sv.y),
      float(nv.z) * float(sv.z),
      float(nv.w) * float(sv.w),
    };
    gx_fwht128_simd(v, lane);
    sm4[k_loc >> 2u] = float4(v[0], v[1], v[2], v[3]);
  }
  gx_hwide2048_in_tg(sm4, XROT + size_t(row) * 6144u + base, tid);
}

// 8g. Single-launch 768T (24-SG) add_resid + RMSNorm + H128 rotation -> R, out, AND XROT (96 B TGEM, 1 barrier!)
// Kills 75 addPartials launches + 75 global barriers + 75 s.resid DRAM re-reads per token across R=1..8!
// Grid: (1, rows, 1), TG: (768, 1, 1) — each SG owns 2 contiguous H128 blocks (24 * 256 = 6144 exact!)
[[kernel, max_total_threads_per_threadgroup(768)]] void gx_sioq_add_norm_h128_1pass(
    device float*        R         [[buffer(0)]],
    const device bfloat* Y         [[buffer(1)]],
    const device bfloat* w         [[buffer(2)]],
    const device int8_t* rot_signs [[buffer(3)]],
    device bfloat*       out       [[buffer(4)]],
    device half*         XROT      [[buffer(5)]],
    constant GxSioqNormRotArgs& a  [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint row = tgid.y;
  const size_t row_base = size_t(row) * 6144u;
  const uint off0 = ((sg * 2u) << 7u) + (lane << 2u);
  const uint off1 = ((sg * 2u + 1u) << 7u) + (lane << 2u);
  const float4 r0 = *(const device float4*)(R + row_base + off0) + float4(*(const device bfloat4*)(Y + row_base + off0));
  const float4 r1 = *(const device float4*)(R + row_base + off1) + float4(*(const device bfloat4*)(Y + row_base + off1));
  *(device float4*)(R + row_base + off0) = r0;
  *(device float4*)(R + row_base + off1) = r1;
  float sq = dot(r0, r0) + dot(r1, r1);
  sq = simd_sum(sq);
  threadgroup float part[24];
  if (lane == 0u) part[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float var = simd_sum(lane < 24u ? part[lane] : 0.0f);
  const float rs = precise::rsqrt(var / 6144.0f + a.eps);
  {
    const bfloat4 wv = *(const device bfloat4*)(w + off0);
    const bfloat4 nv = bfloat4(float4(wv) * (r0 * rs));
    *(device bfloat4*)(out + row_base + off0) = nv;
    const char4 sv = *(const device char4*)(rot_signs + off0);
    float v[4] = {
      float(nv.x) * float(sv.x),
      float(nv.y) * float(sv.y),
      float(nv.z) * float(sv.z),
      float(nv.w) * float(sv.w),
    };
    gx_fwht128_simd(v, lane);
    *(device half4*)(XROT + row_base + off0) = half4(v[0], v[1], v[2], v[3]);
  }
  {
    const bfloat4 wv = *(const device bfloat4*)(w + off1);
    const bfloat4 nv = bfloat4(float4(wv) * (r1 * rs));
    *(device bfloat4*)(out + row_base + off1) = nv;
    const char4 sv = *(const device char4*)(rot_signs + off1);
    float v[4] = {
      float(nv.x) * float(sv.x),
      float(nv.y) * float(sv.y),
      float(nv.z) * float(sv.z),
      float(nv.w) * float(sv.w),
    };
    gx_fwht128_simd(v, lane);
    *(device half4*)(XROT + row_base + off1) = half4(v[0], v[1], v[2], v[3]);
  }
}

// =================================================================================================
// 9. SiOQ v0.9.3 HSQ4-Unif-G8 (MODE=1) & HSQ4-Gauss-G16 (MODE=2) Decode, Prefill & MoE Kernels
//    Bit-exact 0-ULP match to sioq_v093_codecs.c & sioq_hi_kernels.metal
// =================================================================================================

constant int8_t GX_SIOQ_HSQ4_LUT_GAUSS[16] = {
    -124, -100, -80, -63, -48, -34, -20, -7,
       7,   20,  34,  48,  63,  80, 100, 124
};

inline int8_t gx_hsq4_g16_i8(int8_t lut_val, int mg) {
  const int p = int(lut_val) * mg;
  return int8_t((p >= 0) ? ((p + 8) >> 4) : -((-p + 8) >> 4));
}

template<uint MODE>
inline void unpack_hsq4_16_eo(uint w_lo, uint w_hi, uchar sub4,
                              thread float4& ev0, thread float4& od0, thread float4& ev1, thread float4& od1) {
  if (MODE == 1u) {
    const float m0 = float(2 * (4 - int(sub4 & 3u)));
    const float m1 = float(2 * (4 - int((sub4 >> 2u) & 3u)));
    ev0 = (float4(as_type<uchar4>(w_lo & 0x0F0F0F0Fu)) * 2.0f - 15.0f) * m0;
    od0 = (float4(as_type<uchar4>((w_lo >> 4u) & 0x0F0F0F0Fu)) * 2.0f - 15.0f) * m0;
    ev1 = (float4(as_type<uchar4>(w_hi & 0x0F0F0F0Fu)) * 2.0f - 15.0f) * m1;
    od1 = (float4(as_type<uchar4>((w_hi >> 4u) & 0x0F0F0F0Fu)) * 2.0f - 15.0f) * m1;
  } else {
    const int mg = int(sub4 & 0x0Fu) + 1;
    const uchar4 b0 = as_type<uchar4>(w_lo);
    const uchar4 b1 = as_type<uchar4>(w_hi);
    ev0 = float4(float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0.x & 0x0Fu], mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0.y & 0x0Fu], mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0.z & 0x0Fu], mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0.w & 0x0Fu], mg)));
    od0 = float4(float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0.x >> 4u],   mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0.y >> 4u],   mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0.z >> 4u],   mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0.w >> 4u],   mg)));
    ev1 = float4(float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1.x & 0x0Fu], mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1.y & 0x0Fu], mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1.z & 0x0Fu], mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1.w & 0x0Fu], mg)));
    od1 = float4(float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1.x >> 4u],   mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1.y >> 4u],   mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1.z >> 4u],   mg)),
                 float(gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1.w >> 4u],   mg)));
  }
}

template<uint MODE>
inline void gx_hsq4_unpack64_to_i8(const device uchar* codes32, const device uchar* subs2, threadgroup int8_t* dst64) {
  threadgroup char4* dst4 = (threadgroup char4*)dst64;
  if (MODE == 1u) {
    const uchar sp0 = subs2[0];
    const uchar sp1 = subs2[1];
    const int m2[8] = {
        2 * (4 - int((sp0 >> 0u) & 3u)), 2 * (4 - int((sp0 >> 2u) & 3u)),
        2 * (4 - int((sp0 >> 4u) & 3u)), 2 * (4 - int((sp0 >> 6u) & 3u)),
        2 * (4 - int((sp1 >> 0u) & 3u)), 2 * (4 - int((sp1 >> 2u) & 3u)),
        2 * (4 - int((sp1 >> 4u) & 3u)), 2 * (4 - int((sp1 >> 6u) & 3u)),
    };
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int mg2 = m2[g];
      const uchar b0 = codes32[g * 4 + 0];
      const uchar b1 = codes32[g * 4 + 1];
      const uchar b2 = codes32[g * 4 + 2];
      const uchar b3 = codes32[g * 4 + 3];
      dst4[g * 2 + 0] = char4(
          int8_t((2 * int(b0 & 0x0Fu) - 15) * mg2),
          int8_t((2 * int(b0 >> 4u)   - 15) * mg2),
          int8_t((2 * int(b1 & 0x0Fu) - 15) * mg2),
          int8_t((2 * int(b1 >> 4u)   - 15) * mg2));
      dst4[g * 2 + 1] = char4(
          int8_t((2 * int(b2 & 0x0Fu) - 15) * mg2),
          int8_t((2 * int(b2 >> 4u)   - 15) * mg2),
          int8_t((2 * int(b3 & 0x0Fu) - 15) * mg2),
          int8_t((2 * int(b3 >> 4u)   - 15) * mg2));
    }
  } else {
    const uchar sb0 = subs2[0];
    const uchar sb1 = subs2[1];
    const int m[4] = {
        int(sb0 & 0x0Fu) + 1, int(sb0 >> 4u) + 1,
        int(sb1 & 0x0Fu) + 1, int(sb1 >> 4u) + 1,
    };
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int mg = m[g];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uchar b0 = codes32[g * 8 + i * 2 + 0];
        const uchar b1 = codes32[g * 8 + i * 2 + 1];
        dst4[g * 4 + i] = char4(
            gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0 & 0x0Fu], mg),
            gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b0 >> 4u],   mg),
            gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1 & 0x0Fu], mg),
            gx_hsq4_g16_i8(GX_SIOQ_HSQ4_LUT_GAUSS[b1 >> 4u],   mg));
      }
    }
  }
}

// 9a. Dense HSQ4 decode (R = 1..8 specialized, 2 rows/sg, 8 rows/TG)
template<uint MODE, uint R>
inline void gx_sioq_hsq4_decode_impl(
    const device half*   Xrot,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const uint n_sb2  = a.k >> 5u;

  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * k_half);
  const device uint4* wp1 = (const device uint4*)(W + size_t(has1 ? n1 : n0) * k_half);
  const device uchar* sub0 = SUB + size_t(n0) * k_sub;
  const device uchar* sub1 = SUB + size_t(has1 ? n1 : n0) * k_sub;
  const float ws0 = float(S[n0]);
  const float ws1 = has1 ? float(S[n1]) : 0.0f;

  float acc0[R];
  float acc1[R];
  #pragma unroll
  for (uint r = 0u; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 w0 = wp0[sb2];
    const uchar s0b = sub0[sb2];
    uint4 w1 = uint4(0u);
    uchar s1b = 0u;
    if (has1) {
      w1 = wp1[sb2];
      s1b = sub1[sb2];
    }
    const uint base8 = sb2 << 3u;
    {
      float4 e0, o0, e1, o1;
      unpack_hsq4_16_eo<MODE>(w0.x, w0.y, s0b & 0x0Fu, e0, o0, e1, o1);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        acc0[r] += dot16_eo(e0, o0, e1, o1,
                            float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                            float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
      }
      if (has1) {
        unpack_hsq4_16_eo<MODE>(w1.x, w1.y, s1b & 0x0Fu, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
          const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          acc1[r] += dot16_eo(e0, o0, e1, o1,
                              float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                              float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
        }
      }
    }
    {
      float4 e0, o0, e1, o1;
      unpack_hsq4_16_eo<MODE>(w0.z, w0.w, s0b >> 4u, e0, o0, e1, o1);
      #pragma unroll
      for (uint r = 0u; r < R; ++r) {
        const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8 + 4u;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        acc0[r] += dot16_eo(e0, o0, e1, o1,
                            float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                            float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
      }
      if (has1) {
        unpack_hsq4_16_eo<MODE>(w1.z, w1.w, s1b >> 4u, e0, o0, e1, o1);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
          const device half4* xp = (const device half4*)(Xrot + size_t(r) * a.k) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          acc1[r] += dot16_eo(e0, o0, e1, o1,
                              float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                              float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
        }
      }
    }
  }
  #pragma unroll
  for (uint r = 0u; r < R; ++r) {
    const float s0 = simd_sum(acc0[r]) * ws0;
    const float s1 = has1 ? (simd_sum(acc1[r]) * ws1) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(r) * a.out_stride;
      Y[yoff + n0] = bfloat(s0);
      if (has1) Y[yoff + n1] = bfloat(s1);
    }
  }
}

#define DEFINE_HSQ4_DECODE(TAG, MODE, R) \
[[kernel]] void gx_sioq_hsq4_##TAG##_decode_r##R( \
    const device half*   Xrot  [[buffer(0)]], \
    const device uchar*  W     [[buffer(1)]], \
    const device half*   S     [[buffer(2)]], \
    const device uchar*  SUB   [[buffer(3)]], \
    device bfloat*       Y     [[buffer(4)]], \
    constant GxSioqArgs& a     [[buffer(5)]], \
    uint3 tgid                 [[threadgroup_position_in_grid]], \
    uint  sg                   [[simdgroup_index_in_threadgroup]], \
    uint  lane                 [[thread_index_in_simdgroup]]) { \
  gx_sioq_hsq4_decode_impl<MODE, R>(Xrot, W, S, SUB, Y, a, tgid, sg, lane); \
}

DEFINE_HSQ4_DECODE(g8, 1u, 1)
DEFINE_HSQ4_DECODE(g8, 1u, 2)
DEFINE_HSQ4_DECODE(g8, 1u, 3)
DEFINE_HSQ4_DECODE(g8, 1u, 4)
DEFINE_HSQ4_DECODE(g8, 1u, 5)
DEFINE_HSQ4_DECODE(g8, 1u, 6)
DEFINE_HSQ4_DECODE(g8, 1u, 7)
DEFINE_HSQ4_DECODE(g8, 1u, 8)

DEFINE_HSQ4_DECODE(g16, 2u, 1)
DEFINE_HSQ4_DECODE(g16, 2u, 2)
DEFINE_HSQ4_DECODE(g16, 2u, 3)
DEFINE_HSQ4_DECODE(g16, 2u, 4)
DEFINE_HSQ4_DECODE(g16, 2u, 5)
DEFINE_HSQ4_DECODE(g16, 2u, 6)
DEFINE_HSQ4_DECODE(g16, 2u, 7)
DEFINE_HSQ4_DECODE(g16, 2u, 8)

template<uint MODE>
inline void gx_sioq_hsq4_decode_gen_impl(
    const device half*   Xrot,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  if (n0 >= a.n) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const uint n_sb2  = a.k >> 5u;
  const device uint4* wp0 = (const device uint4*)(W + size_t(n0) * k_half);
  const device uint4* wp1 = (const device uint4*)(W + size_t(has1 ? n1 : n0) * k_half);
  const device uchar* sub0 = SUB + size_t(n0) * k_sub;
  const device uchar* sub1 = SUB + size_t(has1 ? n1 : n0) * k_sub;
  const float ws0 = float(S[n0]);
  const float ws1 = has1 ? float(S[n1]) : 0.0f;

  for (uint r0 = 0u; r0 < a.rows; r0 += 16u) {
    const uint rcnt = metal::min(16u, a.rows - r0);
    float acc0[16];
    float acc1[16];
    for (uint rr = 0u; rr < rcnt; ++rr) { acc0[rr] = 0.0f; acc1[rr] = 0.0f; }
    for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
      const uint4 w0 = wp0[sb2];
      const uchar s0b = sub0[sb2];
      uint4 w1 = uint4(0u);
      uchar s1b = 0u;
      if (has1) { w1 = wp1[sb2]; s1b = sub1[sb2]; }
      const uint base8 = sb2 << 3u;
      {
        float4 e0, o0, e1, o1, f0, p0, f1, p1;
        unpack_hsq4_16_eo<MODE>(w0.x, w0.y, s0b & 0x0Fu, e0, o0, e1, o1);
        if (has1) unpack_hsq4_16_eo<MODE>(w1.x, w1.y, s1b & 0x0Fu, f0, p0, f1, p1);
        for (uint rr = 0u; rr < rcnt; ++rr) {
          const device half4* xp = (const device half4*)(Xrot + size_t(r0 + rr) * a.k) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          acc0[rr] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
          if (has1) acc1[rr] += dot16_eo(f0, p0, f1, p1, xe0, xo0, xe1, xo1);
        }
      }
      {
        float4 e0, o0, e1, o1, f0, p0, f1, p1;
        unpack_hsq4_16_eo<MODE>(w0.z, w0.w, s0b >> 4u, e0, o0, e1, o1);
        if (has1) unpack_hsq4_16_eo<MODE>(w1.z, w1.w, s1b >> 4u, f0, p0, f1, p1);
        for (uint rr = 0u; rr < rcnt; ++rr) {
          const device half4* xp = (const device half4*)(Xrot + size_t(r0 + rr) * a.k) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          acc0[rr] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
          if (has1) acc1[rr] += dot16_eo(f0, p0, f1, p1, xe0, xo0, xe1, xo1);
        }
      }
    }
    for (uint rr = 0u; rr < rcnt; ++rr) {
      const float s0 = simd_sum(acc0[rr]) * ws0;
      const float s1 = has1 ? (simd_sum(acc1[rr]) * ws1) : 0.0f;
      if (lane == 0u) {
        const size_t yoff = size_t(r0 + rr) * a.out_stride;
        Y[yoff + n0] = bfloat(s0);
        if (has1) Y[yoff + n1] = bfloat(s1);
      }
    }
  }
}

[[kernel]] void gx_sioq_hsq4_g8_decode_gen(
    const device half* Xrot [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device half* S [[buffer(2)]], const device uchar* SUB [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant GxSioqArgs& a [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  gx_sioq_hsq4_decode_gen_impl<1u>(Xrot, W, S, SUB, Y, a, tgid, sg, lane);
}

[[kernel]] void gx_sioq_hsq4_g16_decode_gen(
    const device half* Xrot [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device half* S [[buffer(2)]], const device uchar* SUB [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant GxSioqArgs& a [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  gx_sioq_hsq4_decode_gen_impl<2u>(Xrot, W, S, SUB, Y, a, tgid, sg, lane);
}

// 9b. Zero-Drain Metal 4.1 NAX Dense HSQ4 Prefill (64x64 tile, K multiple of 128)
template<uint MODE>
inline void gx_sioq_hsq4_prefill_row_impl(
    const device int8_t* act_i8,
    const device float*  act_sc,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    threadgroup int8_t*  tg_a,
    threadgroup int8_t*  tg_w,
    uint3 tgid, uint sg, uint lane) {
  constexpr int GT_GROUP = 32;
  const int T = (int(a.rows) + 63) / 64;
  const int NC = (int(a.n) + 63) / 64;
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int gl = metal::min(GT_GROUP, NC - g * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int row0 = (rem / gl) * 64;
  const int col0 = (g * GT_GROUP + rem % gl) * 64;
  const int live_rows = metal::min(64, int(a.rows) - row0);
  const int live_cols = metal::min(64, int(a.n) - col0);
  if (live_rows <= 0 || live_cols <= 0) return;

  const int t = int(sg) * 32 + int(lane);
  const int r_loc = t >> 1;
  const int half_k = t & 1;
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const int nb = int(a.k) >> 7;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc0 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto acc1 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc0.get_capacity();
  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) { acc0[e] = 0; acc1[e] = 0; }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const int wr_src = col0 + (r_loc < live_cols ? r_loc : 0);
  const device int8_t* ap_base = act_i8 + size_t(ar_src) * a.k + half_k * 64;
  const device uchar* wc_base = W + size_t(wr_src) * (a.k >> 1u) + half_k * 32;
  const device uchar* wa_base = SUB + size_t(wr_src) * (a.k >> 5u) + half_k * 2;
  threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 128 + half_k * 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
    tga4[0] = src_a[0]; tga4[1] = src_a[1]; tga4[2] = src_a[2]; tga4[3] = src_a[3];
    gx_hsq4_unpack64_to_i8<MODE>(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + r_loc * 128 + half_k * 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a00 = a_ten.slice(0, tm);
    auto a01 = a_ten.slice(64, tm);
    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    op_acc.run(a00, b0, acc0);
    op_acc.run(a01, b1, acc0);
    if (tm + 16 < live_rows) {
      auto a10 = a_ten.slice(0, tm + 16);
      auto a11 = a_ten.slice(64, tm + 16);
      op_acc.run(a10, b0, acc1);
      op_acc.run(a11, b1, acc1);
    }
  }

  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc0.get_multidimensional_index(e);
      const int cc = tn + int(idx[0]);
      const int r0 = tm + int(idx[1]);
      const int r1 = r0 + 16;
      if (cc < live_cols) {
        const float ws = float(S[col0 + cc]);
        if (r0 < live_rows) Y[size_t(row0 + r0) * a.out_stride + (col0 + cc)] = bfloat((float(acc0[e]) * act_sc[row0 + r0]) * ws);
        if (r1 < live_rows) Y[size_t(row0 + r1) * a.out_stride + (col0 + cc)] = bfloat((float(acc1[e]) * act_sc[row0 + r1]) * ws);
      }
    }
  }
}

[[kernel]] void gx_sioq_hsq4_g8_prefill_row(
    const device int8_t* act_i8 [[buffer(0)]], const device float* act_sc [[buffer(1)]],
    const device uchar* W [[buffer(2)]], const device half* S [[buffer(3)]],
    const device uchar* SUB [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant GxSioqArgs& a [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  gx_sioq_hsq4_prefill_row_impl<1u>(act_i8, act_sc, W, S, SUB, Y, a, tg_a, tg_w, tgid, sg, lane);
}

[[kernel]] void gx_sioq_hsq4_g16_prefill_row(
    const device int8_t* act_i8 [[buffer(0)]], const device float* act_sc [[buffer(1)]],
    const device uchar* W [[buffer(2)]], const device half* S [[buffer(3)]],
    const device uchar* SUB [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant GxSioqArgs& a [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  gx_sioq_hsq4_prefill_row_impl<2u>(act_i8, act_sc, W, S, SUB, Y, a, tg_a, tg_w, tgid, sg, lane);
}

// 9c. Batched HSQ4 Head Decode & Zero-Drain NAX Head Prefill
template<uint MODE>
inline void gx_sioq_heads_hsq4_gen_impl(
    const device bfloat* X,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    uint3 tgid, uint sg, uint lane) {
  const uint n = tgid.x * 4u + sg;
  const uint h = tgid.y;
  const uint r0 = tgid.z * 8u;
  if (n >= a.n || h >= a.heads || r0 >= a.rows) return;
  const uint rcnt = metal::min(8u, a.rows - r0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const size_t w_row = size_t(h) * a.n + n;
  const device uint4* uwp = (const device uint4*)(W + w_row * k_half);
  const device uchar* subp = SUB + w_row * k_sub;
  const float ws = float(S[w_row]);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint sb2 = lane; sb2 < k_sub; sb2 += 32u) {
    const uint4 wq = uwp[sb2];
    const uchar sb = subp[sb2];
    float4 e0, o0, e1, o1, f0, p0, f1, p1;
    unpack_hsq4_16_eo<MODE>(wq.x, wq.y, sb & 0x0Fu, e0, o0, e1, o1);
    unpack_hsq4_16_eo<MODE>(wq.z, wq.w, sb >> 4u, f0, p0, f1, p1);
    const uint base4 = sb2 << 3u;
    for (uint rr = 0u; rr < rcnt; ++rr) {
      const device bfloat4* xp = (const device bfloat4*)(X + (size_t(r0 + rr) * a.heads + h) * a.in_stride) + base4;
      const bfloat4 q0 = xp[0], q1 = xp[1], q2 = xp[2], q3 = xp[3];
      const float d0 = dot16_eo(e0, o0, e1, o1,
                                float4(q0.x, q0.z, q1.x, q1.z), float4(q0.y, q0.w, q1.y, q1.w),
                                float4(q2.x, q2.z, q3.x, q3.z), float4(q2.y, q2.w, q3.y, q3.w));
      const bfloat4 r_0 = xp[4], r_1 = xp[5], r_2 = xp[6], r_3 = xp[7];
      const float d1 = dot16_eo(f0, p0, f1, p1,
                                float4(r_0.x, r_0.z, r_1.x, r_1.z), float4(r_0.y, r_0.w, r_1.y, r_1.w),
                                float4(r_2.x, r_2.z, r_3.x, r_3.z), float4(r_2.y, r_2.w, r_3.y, r_3.w));
      acc[rr] += d0 + d1;
    }
  }
  for (uint rr = 0u; rr < rcnt; ++rr) {
    const float s = simd_sum(acc[rr]);
    if (lane == 0u) Y[(size_t(r0 + rr) * a.heads + h) * a.out_stride + n] = bfloat(s * ws);
  }
}

[[kernel]] void gx_sioq_heads_hsq4_g8_gen(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device half* S [[buffer(2)]], const device uchar* SUB [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant GxSioqArgs& a [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  gx_sioq_heads_hsq4_gen_impl<1u>(X, W, S, SUB, Y, a, tgid, sg, lane);
}

[[kernel]] void gx_sioq_heads_hsq4_g16_gen(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device half* S [[buffer(2)]], const device uchar* SUB [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant GxSioqArgs& a [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  gx_sioq_heads_hsq4_gen_impl<2u>(X, W, S, SUB, Y, a, tgid, sg, lane);
}

template<uint MODE>
inline void gx_sioq_heads_hsq4_prefill_impl(
    const device int8_t* act_i8,
    const device float*  act_sc,
    const device uchar*  W,
    const device half*   S,
    const device uchar*  SUB,
    device bfloat*       Y,
    constant GxSioqArgs& a,
    threadgroup int8_t*  tg_a,
    threadgroup int8_t*  tg_w,
    uint3 tgid, uint sg, uint lane) {
  const int col0 = int(tgid.x) * 64;
  const int row0 = int(tgid.y) * 64;
  const int h    = int(tgid.z);
  const int live_rows = metal::min(64, int(a.rows) - row0);
  const int live_cols = metal::min(64, int(a.n) - col0);
  if (live_rows <= 0 || live_cols <= 0 || h >= int(a.heads)) return;

  const int t = int(sg) * 32 + int(lane);
  const int r_loc = t >> 1;
  const int half_k = t & 1;
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const int n_tiles = int(a.k) >> 6;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(64, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc0 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto acc1 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc0.get_capacity();
  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) { acc0[e] = 0; acc1[e] = 0; }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const int wr_src = col0 + (t < live_cols ? t : 0);
  const device int8_t* ap_base = act_i8 + (size_t(h) * a.rows + ar_src) * a.k + half_k * 32;
  const device uchar*  wp_base = W + (size_t(h) * a.n + wr_src) * (a.k >> 1u);
  const device uchar*  sub_base = SUB + (size_t(h) * a.n + wr_src) * (a.k >> 5u);
  threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 64 + half_k * 32);

  for (int kt = 0; kt < n_tiles; ++kt) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_a = (const device uint4*)(ap_base + size_t(kt) * 64);
    tga4[0] = src_a[0]; tga4[1] = src_a[1];
    if (t < 64) {
      gx_hsq4_unpack64_to_i8<MODE>(wp_base + size_t(kt) * 32u, sub_base + size_t(kt) * 2u, tg_w + t * 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a0 = a_ten.slice(0, tm);
    auto a1 = a_ten.slice(0, tm + 16);
    auto b0 = b_ten.slice(0, tn);
    op_acc.run(a0, b0, acc0);
    if (tm + 16 < live_rows) op_acc.run(a1, b0, acc1);
  }

  const device float* h_asc = act_sc + size_t(h) * a.rows;
  const device half*  h_wsc = S + size_t(h) * a.n + col0;
  #pragma unroll
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc0.get_multidimensional_index(e);
      const int cc = tn + int(idx[0]);
      const int r0 = tm + int(idx[1]);
      const int r1 = r0 + 16;
      if (cc < live_cols) {
        const float ws = float(h_wsc[cc]);
        if (r0 < live_rows) {
          const size_t yoff = (size_t(row0 + r0) * a.heads + h) * a.out_stride + (col0 + cc);
          Y[yoff] = bfloat((float(acc0[e]) * h_asc[row0 + r0]) * ws);
        }
        if (r1 < live_rows) {
          const size_t yoff = (size_t(row0 + r1) * a.heads + h) * a.out_stride + (col0 + cc);
          Y[yoff] = bfloat((float(acc1[e]) * h_asc[row0 + r1]) * ws);
        }
      }
    }
  }
}

[[kernel]] void gx_sioq_heads_hsq4_g8_prefill(
    const device int8_t* act_i8 [[buffer(0)]], const device float* act_sc [[buffer(1)]],
    const device uchar* W [[buffer(2)]], const device half* S [[buffer(3)]],
    const device uchar* SUB [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant GxSioqArgs& a [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 64];
  threadgroup int8_t tg_w[64 * 64];
  gx_sioq_heads_hsq4_prefill_impl<1u>(act_i8, act_sc, W, S, SUB, Y, a, tg_a, tg_w, tgid, sg, lane);
}

[[kernel]] void gx_sioq_heads_hsq4_g16_prefill(
    const device int8_t* act_i8 [[buffer(0)]], const device float* act_sc [[buffer(1)]],
    const device uchar* W [[buffer(2)]], const device half* S [[buffer(3)]],
    const device uchar* SUB [[buffer(4)]], device bfloat* Y [[buffer(5)]],
    constant GxSioqArgs& a [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[64 * 64];
  threadgroup int8_t tg_w[64 * 64];
  gx_sioq_heads_hsq4_prefill_impl<2u>(act_i8, act_sc, W, S, SUB, Y, a, tg_a, tg_w, tgid, sg, lane);
}

// 9d. HSQ4 MoE Decode Gate+Up+SwiGLU & Down (owner-dedup M=1..16)
template<uint MODE, uint M>
inline void moe_hsq4_glu_multi(
    const device half* Xrot,
    const thread uint8_t* mslots,
    const thread uint8_t* mtoks,
    const device uint4* wg0, const device uint4* wg1,
    const device uchar* subg0, const device uchar* subg1,
    const device uint4* wu0, const device uint4* wu1,
    const device uchar* subu0, const device uchar* subu1,
    float s_g0, float s_g1, float s_u0, float s_u1,
    device bfloat* Y, uint n0, uint n1, bool has1, uint N, uint K, uint lane) {
  const uint n_sb2 = K >> 5u;
  float ag0[M], ag1[M], au0[M], au1[M];
  #pragma unroll
  for (uint m = 0u; m < M; ++m) { ag0[m] = 0.0f; ag1[m] = 0.0f; au0[m] = 0.0f; au1[m] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint base8 = sb2 << 3u;
    {
      const uint4 g0 = wg0[sb2];
      const uchar sg0b = subg0[sb2];
      float4 e0, o0, e1, o1;
      unpack_hsq4_16_eo<MODE>(g0.x, g0.y, sg0b & 0x0Fu, e0, o0, e1, o1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        ag0[m] += dot16_eo(e0, o0, e1, o1,
                           float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                           float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
      }
      unpack_hsq4_16_eo<MODE>(g0.z, g0.w, sg0b >> 4u, e0, o0, e1, o1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        ag0[m] += dot16_eo(e0, o0, e1, o1,
                           float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                           float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
      }
    }
    {
      const uint4 u0 = wu0[sb2];
      const uchar su0b = subu0[sb2];
      float4 e0, o0, e1, o1;
      unpack_hsq4_16_eo<MODE>(u0.x, u0.y, su0b & 0x0Fu, e0, o0, e1, o1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        au0[m] += dot16_eo(e0, o0, e1, o1,
                           float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                           float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
      }
      unpack_hsq4_16_eo<MODE>(u0.z, u0.w, su0b >> 4u, e0, o0, e1, o1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        au0[m] += dot16_eo(e0, o0, e1, o1,
                           float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                           float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
      }
    }
    if (has1) {
      {
        const uint4 g1 = wg1[sb2];
        const uchar sg1b = subg1[sb2];
        float4 e0, o0, e1, o1;
        unpack_hsq4_16_eo<MODE>(g1.x, g1.y, sg1b & 0x0Fu, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ag1[m] += dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
        }
        unpack_hsq4_16_eo<MODE>(g1.z, g1.w, sg1b >> 4u, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ag1[m] += dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
        }
      }
      {
        const uint4 u1 = wu1[sb2];
        const uchar su1b = subu1[sb2];
        float4 e0, o0, e1, o1;
        unpack_hsq4_16_eo<MODE>(u1.x, u1.y, su1b & 0x0Fu, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          au1[m] += dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
        }
        unpack_hsq4_16_eo<MODE>(u1.z, u1.w, su1b >> 4u, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          au1[m] += dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    const float g0s = simd_sum(ag0[m]) * s_g0;
    const float u0s = simd_sum(au0[m]) * s_u0;
    const float g1s = has1 ? (simd_sum(ag1[m]) * s_g1) : 0.0f;
    const float u1s = has1 ? (simd_sum(au1[m]) * s_u1) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(mslots[m]) * N;
      Y[yoff + n0] = bfloat((g0s / (1.0f + metal::exp(-g0s))) * u0s);
      if (has1) Y[yoff + n1] = bfloat((g1s / (1.0f + metal::exp(-g1s))) * u1s);
    }
  }
}

template<uint MODE>
inline void gx_sioq_moe_hsq4_glu_r1_impl(
    const device half* Xrot, const device int32_t* pick,
    const device uchar* WG, const device half* SG, const device uchar* SUBG,
    const device uchar* WU, const device half* SU, const device uchar* SUBU,
    device bfloat* Y, constant GxSioqArgs& a, uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  if (n0 >= a.n || slot >= a.topk) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(pick[slot]);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;
  uint8_t ms[1] = { uint8_t(slot) };
  uint8_t mt[1] = { 0u };
  moe_hsq4_glu_multi<MODE, 1>(Xrot, ms, mt, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane);
}

template<uint MODE>
inline void gx_sioq_moe_hsq4_glu_decode_impl(
    const device half* Xrot, const device int32_t* pick,
    const device uchar* WG, const device half* SG, const device uchar* SUBG,
    const device uchar* WU, const device half* SU, const device uchar* SUBU,
    device bfloat* Y, constant GxSioqArgs& a, uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;

  const int32_t ex_i = pick[slot];
  uint8_t mslots[16];
  uint8_t mtoks[16];
  uint m = 0u;
  if (a.rows == 1u) {
    mslots[0] = uint8_t(slot);
    mtoks[0] = 0u;
    m = 1u;
  } else {
    for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
    for (uint j = slot; j < slots && m < 16u; ++j) {
      if (pick[j] == ex_i) {
        mslots[m] = uint8_t(j);
        mtoks[m] = uint8_t(j / a.topk);
        ++m;
      }
    }
  }

  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;

  uint off = 0u;
  while (off < m) {
    const uint rem = m - off;
    if (rem >= 4u)      { moe_hsq4_glu_multi<MODE, 4>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
    else if (rem == 3u) { moe_hsq4_glu_multi<MODE, 3>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
    else if (rem == 2u) { moe_hsq4_glu_multi<MODE, 2>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
    else                { moe_hsq4_glu_multi<MODE, 1>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
  }
}

template<uint MODE, uint M>
inline void moe_hsq4_down_multi(
    const device half* Xrot,
    const thread uint8_t* mslots,
    const device uint4* wd0, const device uint4* wd1,
    const device uchar* subd0, const device uchar* subd1,
    float s_d0, float s_d1,
    device bfloat* Y, uint n0, uint n1, bool has1, uint N, uint K, uint lane) {
  const uint n_sb2 = K >> 5u;
  float ad0[M], ad1[M];
  #pragma unroll
  for (uint m = 0u; m < M; ++m) { ad0[m] = 0.0f; ad1[m] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 d0 = wd0[sb2];
    const uchar sd0b = subd0[sb2];
    uint4 d1 = uint4(0u);
    uchar sd1b = 0u;
    if (has1) { d1 = wd1[sb2]; sd1b = subd1[sb2]; }
    const uint base8 = sb2 << 3u;
    {
      float4 e0, o0, e1, o1;
      unpack_hsq4_16_eo<MODE>(d0.x, d0.y, sd0b & 0x0Fu, e0, o0, e1, o1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        ad0[m] += dot16_eo(e0, o0, e1, o1,
                           float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                           float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
      }
      if (has1) {
        unpack_hsq4_16_eo<MODE>(d1.x, d1.y, sd1b & 0x0Fu, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ad1[m] += dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
        }
      }
    }
    {
      float4 e0, o0, e1, o1;
      unpack_hsq4_16_eo<MODE>(d0.z, d0.w, sd0b >> 4u, e0, o0, e1, o1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8 + 4u;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        ad0[m] += dot16_eo(e0, o0, e1, o1,
                           float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                           float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
      }
      if (has1) {
        unpack_hsq4_16_eo<MODE>(d1.z, d1.w, sd1b >> 4u, e0, o0, e1, o1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          ad1[m] += dot16_eo(e0, o0, e1, o1,
                             float4(h0.x, h0.z, h1.x, h1.z), float4(h0.y, h0.w, h1.y, h1.w),
                             float4(h2.x, h2.z, h3.x, h3.z), float4(h2.y, h2.w, h3.y, h3.w));
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    const float v0 = simd_sum(ad0[m]) * s_d0;
    const float v1 = has1 ? (simd_sum(ad1[m]) * s_d1) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(mslots[m]) * N;
      Y[yoff + n0] = bfloat(v0);
      if (has1) Y[yoff + n1] = bfloat(v1);
    }
  }
}

template<uint MODE>
inline void gx_sioq_moe_hsq4_down_r1_impl(
    const device half* Xrot, const device int32_t* pick,
    const device uchar* WD, const device half* SD, const device uchar* SUBD,
    device bfloat* Y, constant GxSioqArgs& a, uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  if (n0 >= a.n || slot >= a.topk) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(pick[slot]);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;
  uint8_t ms[1] = { uint8_t(slot) };
  moe_hsq4_down_multi<MODE, 1>(Xrot, ms, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane);
}

template<uint MODE>
inline void gx_sioq_moe_hsq4_down_decode_impl(
    const device half* Xrot, const device int32_t* pick,
    const device uchar* WD, const device half* SD, const device uchar* SUBD,
    device bfloat* Y, constant GxSioqArgs& a, uint3 tgid, uint sg, uint lane) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;

  const int32_t ex_i = pick[slot];
  uint8_t mslots[16];
  uint m = 0u;
  if (a.rows == 1u) {
    mslots[0] = uint8_t(slot);
    m = 1u;
  } else {
    for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
    for (uint j = slot; j < slots && m < 16u; ++j) if (pick[j] == ex_i) mslots[m++] = uint8_t(j);
  }

  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const uint ex = uint(ex_i);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;

  uint off = 0u;
  while (off < m) {
    const uint rem = m - off;
    if (rem >= 4u)      { moe_hsq4_down_multi<MODE, 4>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
    else if (rem == 3u) { moe_hsq4_down_multi<MODE, 3>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
    else if (rem == 2u) { moe_hsq4_down_multi<MODE, 2>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
    else                { moe_hsq4_down_multi<MODE, 1>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
  }
}

#define DEFINE_MOE_HSQ4_KERNELS(TAG, MODE) \
[[kernel]] void gx_sioq_moe_hsq4_##TAG##_glu_r1( \
    const device half* Xrot [[buffer(0)]], const device int32_t* pick [[buffer(1)]], \
    const device uchar* WG [[buffer(2)]], const device half* SG [[buffer(3)]], const device uchar* SUBG [[buffer(4)]], \
    const device uchar* WU [[buffer(5)]], const device half* SU [[buffer(6)]], const device uchar* SUBU [[buffer(7)]], \
    device bfloat* Y [[buffer(8)]], constant GxSioqArgs& a [[buffer(9)]], \
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  gx_sioq_moe_hsq4_glu_r1_impl<MODE>(Xrot, pick, WG, SG, SUBG, WU, SU, SUBU, Y, a, tgid, sg, lane); \
} \
[[kernel]] void gx_sioq_moe_hsq4_##TAG##_glu_decode( \
    const device half* Xrot [[buffer(0)]], const device int32_t* pick [[buffer(1)]], \
    const device uchar* WG [[buffer(2)]], const device half* SG [[buffer(3)]], const device uchar* SUBG [[buffer(4)]], \
    const device uchar* WU [[buffer(5)]], const device half* SU [[buffer(6)]], const device uchar* SUBU [[buffer(7)]], \
    device bfloat* Y [[buffer(8)]], constant GxSioqArgs& a [[buffer(9)]], \
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  gx_sioq_moe_hsq4_glu_decode_impl<MODE>(Xrot, pick, WG, SG, SUBG, WU, SU, SUBU, Y, a, tgid, sg, lane); \
} \
[[kernel]] void gx_sioq_moe_hsq4_##TAG##_down_r1( \
    const device half* Xrot [[buffer(0)]], const device int32_t* pick [[buffer(1)]], \
    const device uchar* WD [[buffer(2)]], const device half* SD [[buffer(3)]], const device uchar* SUBD [[buffer(4)]], \
    device bfloat* Y [[buffer(5)]], constant GxSioqArgs& a [[buffer(6)]], \
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  gx_sioq_moe_hsq4_down_r1_impl<MODE>(Xrot, pick, WD, SD, SUBD, Y, a, tgid, sg, lane); \
} \
[[kernel]] void gx_sioq_moe_hsq4_##TAG##_down_decode( \
    const device half* Xrot [[buffer(0)]], const device int32_t* pick [[buffer(1)]], \
    const device uchar* WD [[buffer(2)]], const device half* SD [[buffer(3)]], const device uchar* SUBD [[buffer(4)]], \
    device bfloat* Y [[buffer(5)]], constant GxSioqArgs& a [[buffer(6)]], \
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  gx_sioq_moe_hsq4_down_decode_impl<MODE>(Xrot, pick, WD, SD, SUBD, Y, a, tgid, sg, lane); \
}

DEFINE_MOE_HSQ4_KERNELS(g8, 1u)
DEFINE_MOE_HSQ4_KERNELS(g16, 2u)

// ============================================================================
// 10. SiOQ v0.9.6 DynaMoE HSQ4-Gauss-G16 + 2-bit Lloyd-Max Residual (6.25 bpw)
//     Single-pass owner-deduplicated decode for GLM-5.3 (R = 1..16, MTP-safe!)
// ============================================================================
constant float GX_LM2_LUT[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };

static inline void gx_lm2_unpack16_eo(uint r32, thread float4& e0, thread float4& o0, thread float4& e1, thread float4& o1) {
  e0 = float4(GX_LM2_LUT[r32 & 3u], GX_LM2_LUT[(r32 >> 4u) & 3u],
              GX_LM2_LUT[(r32 >> 8u) & 3u], GX_LM2_LUT[(r32 >> 12u) & 3u]);
  o0 = float4(GX_LM2_LUT[(r32 >> 2u) & 3u], GX_LM2_LUT[(r32 >> 6u) & 3u],
              GX_LM2_LUT[(r32 >> 10u) & 3u], GX_LM2_LUT[(r32 >> 14u) & 3u]);
  e1 = float4(GX_LM2_LUT[(r32 >> 16u) & 3u], GX_LM2_LUT[(r32 >> 20u) & 3u],
              GX_LM2_LUT[(r32 >> 24u) & 3u], GX_LM2_LUT[(r32 >> 28u) & 3u]);
  o1 = float4(GX_LM2_LUT[(r32 >> 18u) & 3u], GX_LM2_LUT[(r32 >> 22u) & 3u],
              GX_LM2_LUT[(r32 >> 26u) & 3u], GX_LM2_LUT[(r32 >> 30u) & 3u]);
}

template<uint M>
inline void moe_hsq4_g16_p2b_glu_multi(
    const device half* Xrot,
    const thread uint8_t* mslots,
    const thread uint8_t* mtoks,
    const device uint4* wg0, const device uint4* wg1,
    const device uchar* subg0, const device uchar* subg1,
    const device uint4* wu0, const device uint4* wu1,
    const device uchar* subu0, const device uchar* subu1,
    float s_g0, float s_g1, float s_u0, float s_u1,
    const device uint2* rg0, const device uint2* rg1,
    const device uint2* ru0, const device uint2* ru1,
    float rs_g0, float rs_g1, float rs_u0, float rs_u1,
    device bfloat* Y, uint n0, uint n1, bool has1, uint N, uint K, uint lane) {
  const uint n_sb2 = K >> 5u;
  float ag0[M], ag1[M], au0[M], au1[M];
  float rag0[M], rag1[M], rau0[M], rau1[M];
  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    ag0[m] = 0.0f; ag1[m] = 0.0f; au0[m] = 0.0f; au1[m] = 0.0f;
    rag0[m] = 0.0f; rag1[m] = 0.0f; rau0[m] = 0.0f; rau1[m] = 0.0f;
  }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint base8 = sb2 << 3u;
    {
      const uint4 g0 = wg0[sb2];
      const uchar sg0b = subg0[sb2];
      const uint2 r0 = rg0[sb2];
      float4 e0, o0, e1, o1, re0, ro0, re1, ro1;
      unpack_hsq4_16_eo<2u>(g0.x, g0.y, sg0b & 0x0Fu, e0, o0, e1, o1);
      gx_lm2_unpack16_eo(r0.x, re0, ro0, re1, ro1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        ag0[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
        rag0[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
      }
      unpack_hsq4_16_eo<2u>(g0.z, g0.w, sg0b >> 4u, e0, o0, e1, o1);
      gx_lm2_unpack16_eo(r0.y, re0, ro0, re1, ro1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        ag0[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
        rag0[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
      }
    }
    {
      const uint4 u0 = wu0[sb2];
      const uchar su0b = subu0[sb2];
      const uint2 r0 = ru0[sb2];
      float4 e0, o0, e1, o1, re0, ro0, re1, ro1;
      unpack_hsq4_16_eo<2u>(u0.x, u0.y, su0b & 0x0Fu, e0, o0, e1, o1);
      gx_lm2_unpack16_eo(r0.x, re0, ro0, re1, ro1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        au0[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
        rau0[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
      }
      unpack_hsq4_16_eo<2u>(u0.z, u0.w, su0b >> 4u, e0, o0, e1, o1);
      gx_lm2_unpack16_eo(r0.y, re0, ro0, re1, ro1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        au0[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
        rau0[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
      }
    }
    if (has1) {
      {
        const uint4 g1 = wg1[sb2];
        const uchar sg1b = subg1[sb2];
        const uint2 r1 = rg1[sb2];
        float4 e0, o0, e1, o1, re0, ro0, re1, ro1;
        unpack_hsq4_16_eo<2u>(g1.x, g1.y, sg1b & 0x0Fu, e0, o0, e1, o1);
        gx_lm2_unpack16_eo(r1.x, re0, ro0, re1, ro1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          ag1[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
          rag1[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
        }
        unpack_hsq4_16_eo<2u>(g1.z, g1.w, sg1b >> 4u, e0, o0, e1, o1);
        gx_lm2_unpack16_eo(r1.y, re0, ro0, re1, ro1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          ag1[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
          rag1[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
        }
      }
      {
        const uint4 u1 = wu1[sb2];
        const uchar su1b = subu1[sb2];
        const uint2 r1 = ru1[sb2];
        float4 e0, o0, e1, o1, re0, ro0, re1, ro1;
        unpack_hsq4_16_eo<2u>(u1.x, u1.y, su1b & 0x0Fu, e0, o0, e1, o1);
        gx_lm2_unpack16_eo(r1.x, re0, ro0, re1, ro1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          au1[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
          rau1[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
        }
        unpack_hsq4_16_eo<2u>(u1.z, u1.w, su1b >> 4u, e0, o0, e1, o1);
        gx_lm2_unpack16_eo(r1.y, re0, ro0, re1, ro1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mtoks[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          au1[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
          rau1[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    const float g0s = fma(simd_sum(rag0[m]), rs_g0, simd_sum(ag0[m]) * s_g0);
    const float u0s = fma(simd_sum(rau0[m]), rs_u0, simd_sum(au0[m]) * s_u0);
    const float g1s = has1 ? fma(simd_sum(rag1[m]), rs_g1, simd_sum(ag1[m]) * s_g1) : 0.0f;
    const float u1s = has1 ? fma(simd_sum(rau1[m]), rs_u1, simd_sum(au1[m]) * s_u1) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(mslots[m]) * N;
      Y[yoff + n0] = bfloat((g0s / (1.0f + metal::exp(-g0s))) * u0s);
      if (has1) Y[yoff + n1] = bfloat((g1s / (1.0f + metal::exp(-g1s))) * u1s);
    }
  }
}

template<uint M>
inline void moe_hsq4_g16_p2b_down_multi(
    const device half* Xrot,
    const thread uint8_t* mslots,
    const device uint4* wd0, const device uint4* wd1,
    const device uchar* subd0, const device uchar* subd1,
    float s_d0, float s_d1,
    const device uint2* rd0, const device uint2* rd1,
    float rs_d0, float rs_d1,
    device bfloat* Y, uint n0, uint n1, bool has1, uint N, uint K, uint lane) {
  const uint n_sb2 = K >> 5u;
  float ad0[M], ad1[M], rad0[M], rad1[M];
  #pragma unroll
  for (uint m = 0u; m < M; ++m) { ad0[m] = 0.0f; ad1[m] = 0.0f; rad0[m] = 0.0f; rad1[m] = 0.0f; }

  for (uint sb2 = lane; sb2 < n_sb2; sb2 += 32u) {
    const uint4 d0 = wd0[sb2];
    const uchar sd0b = subd0[sb2];
    const uint2 r0 = rd0[sb2];
    uint4 d1 = uint4(0u);
    uchar sd1b = 0u;
    uint2 r1 = uint2(0u);
    if (has1) { d1 = wd1[sb2]; sd1b = subd1[sb2]; r1 = rd1[sb2]; }
    const uint base8 = sb2 << 3u;
    {
      float4 e0, o0, e1, o1, re0, ro0, re1, ro1;
      unpack_hsq4_16_eo<2u>(d0.x, d0.y, sd0b & 0x0Fu, e0, o0, e1, o1);
      gx_lm2_unpack16_eo(r0.x, re0, ro0, re1, ro1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        ad0[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
        rad0[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
      }
      if (has1) {
        unpack_hsq4_16_eo<2u>(d1.x, d1.y, sd1b & 0x0Fu, e0, o0, e1, o1);
        gx_lm2_unpack16_eo(r1.x, re0, ro0, re1, ro1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          ad1[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
          rad1[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
        }
      }
    }
    {
      float4 e0, o0, e1, o1, re0, ro0, re1, ro1;
      unpack_hsq4_16_eo<2u>(d0.z, d0.w, sd0b >> 4u, e0, o0, e1, o1);
      gx_lm2_unpack16_eo(r0.y, re0, ro0, re1, ro1);
      #pragma unroll
      for (uint m = 0u; m < M; ++m) {
        const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8 + 4u;
        const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
        const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
        const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
        ad0[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
        rad0[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
      }
      if (has1) {
        unpack_hsq4_16_eo<2u>(d1.z, d1.w, sd1b >> 4u, e0, o0, e1, o1);
        gx_lm2_unpack16_eo(r1.y, re0, ro0, re1, ro1);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
          const device half4* xp = (const device half4*)(Xrot + size_t(mslots[m]) * K) + base8 + 4u;
          const half4 h0 = xp[0], h1 = xp[1], h2 = xp[2], h3 = xp[3];
          const float4 xe0 = float4(h0.x, h0.z, h1.x, h1.z), xo0 = float4(h0.y, h0.w, h1.y, h1.w);
          const float4 xe1 = float4(h2.x, h2.z, h3.x, h3.z), xo1 = float4(h2.y, h2.w, h3.y, h3.w);
          ad1[m] += dot16_eo(e0, o0, e1, o1, xe0, xo0, xe1, xo1);
          rad1[m] += dot16_eo(re0, ro0, re1, ro1, xe0, xo0, xe1, xo1);
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0u; m < M; ++m) {
    const float v0 = fma(simd_sum(rad0[m]), rs_d0, simd_sum(ad0[m]) * s_d0);
    const float v1 = has1 ? fma(simd_sum(rad1[m]), rs_d1, simd_sum(ad1[m]) * s_d1) : 0.0f;
    if (lane == 0u) {
      const size_t yoff = size_t(mslots[m]) * N;
      Y[yoff + n0] = bfloat(v0);
      if (has1) Y[yoff + n1] = bfloat(v1);
    }
  }
}

[[kernel]] void gx_sioq_moe_hsq4_g16_dynamoe_glu_decode(
    const device half* Xrot [[buffer(0)]], const device int32_t* pick [[buffer(1)]],
    const device uchar* WG [[buffer(2)]], const device half* SG [[buffer(3)]], const device uchar* SUBG [[buffer(4)]],
    const device uchar* WU [[buffer(5)]], const device half* SU [[buffer(6)]], const device uchar* SUBU [[buffer(7)]],
    device bfloat* Y [[buffer(8)]], constant GxSioqArgs& a [[buffer(9)]],
    const device int32_t* HOT_MAP [[buffer(10)]],
    const device uchar* HWG [[buffer(11)]], const device half* HSG [[buffer(12)]],
    const device uchar* HWU [[buffer(13)]], const device half* HSU [[buffer(14)]],
    device atomic_uint* HIST [[buffer(15)]], device atomic_uint* HIT_TOT [[buffer(16)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;

  const int32_t ex_i = pick[slot];
  uint8_t mslots[16];
  uint8_t mtoks[16];
  uint m = 0u;
  if (a.rows == 1u) {
    mslots[0] = uint8_t(slot);
    mtoks[0] = 0u;
    m = 1u;
  } else {
    for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
    for (uint j = slot; j < slots && m < 16u; ++j) {
      if (pick[j] == ex_i) {
        mslots[m] = uint8_t(j);
        mtoks[m] = uint8_t(j / a.topk);
        ++m;
      }
    }
  }

  const uint ex = uint(ex_i);
  const int32_t hslot = HOT_MAP[ex];
  if (tgid.x == 0u && sg == 0u && lane == 0u) {
    atomic_fetch_add_explicit(&HIST[ex], m, memory_order_relaxed);
    if (hslot >= 0) atomic_fetch_add_explicit(&HIT_TOT[0], m, memory_order_relaxed);
    atomic_fetch_add_explicit(&HIT_TOT[1], m, memory_order_relaxed);
  }

  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_qtr  = a.k >> 2u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wg0 = (const device uint4*)(WG + wrow0 * k_half);
  const device uint4* wg1 = (const device uint4*)(WG + wrow1 * k_half);
  const device uchar* subg0 = SUBG + wrow0 * k_sub;
  const device uchar* subg1 = SUBG + wrow1 * k_sub;
  const device uint4* wu0 = (const device uint4*)(WU + wrow0 * k_half);
  const device uint4* wu1 = (const device uint4*)(WU + wrow1 * k_half);
  const device uchar* subu0 = SUBU + wrow0 * k_sub;
  const device uchar* subu1 = SUBU + wrow1 * k_sub;
  const float s_g0 = float(SG[wrow0]), s_g1 = has1 ? float(SG[wrow1]) : 0.0f;
  const float s_u0 = float(SU[wrow0]), s_u1 = has1 ? float(SU[wrow1]) : 0.0f;

  if (hslot >= 0) {
    const size_t hrow0 = size_t(hslot) * a.n + n0;
    const size_t hrow1 = size_t(hslot) * a.n + (has1 ? n1 : n0);
    const device uint2* rg0 = (const device uint2*)(HWG + hrow0 * k_qtr);
    const device uint2* rg1 = (const device uint2*)(HWG + hrow1 * k_qtr);
    const device uint2* ru0 = (const device uint2*)(HWU + hrow0 * k_qtr);
    const device uint2* ru1 = (const device uint2*)(HWU + hrow1 * k_qtr);
    const float rs_g0 = float(HSG[hrow0]), rs_g1 = has1 ? float(HSG[hrow1]) : 0.0f;
    const float rs_u0 = float(HSU[hrow0]), rs_u1 = has1 ? float(HSU[hrow1]) : 0.0f;
    uint off = 0u;
    while (off < m) {
      const uint rem = m - off;
      if (rem >= 4u)      { moe_hsq4_g16_p2b_glu_multi<4>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, rg0, rg1, ru0, ru1, rs_g0, rs_g1, rs_u0, rs_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
      else if (rem == 3u) { moe_hsq4_g16_p2b_glu_multi<3>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, rg0, rg1, ru0, ru1, rs_g0, rs_g1, rs_u0, rs_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
      else if (rem == 2u) { moe_hsq4_g16_p2b_glu_multi<2>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, rg0, rg1, ru0, ru1, rs_g0, rs_g1, rs_u0, rs_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
      else                { moe_hsq4_g16_p2b_glu_multi<1>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, rg0, rg1, ru0, ru1, rs_g0, rs_g1, rs_u0, rs_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
    }
  } else {
    uint off = 0u;
    while (off < m) {
      const uint rem = m - off;
      if (rem >= 4u)      { moe_hsq4_glu_multi<2u, 4>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
      else if (rem == 3u) { moe_hsq4_glu_multi<2u, 3>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
      else if (rem == 2u) { moe_hsq4_glu_multi<2u, 2>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
      else                { moe_hsq4_glu_multi<2u, 1>(Xrot, mslots + off, mtoks + off, wg0, wg1, subg0, subg1, wu0, wu1, subu0, subu1, s_g0, s_g1, s_u0, s_u1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
    }
  }
}

[[kernel]] void gx_sioq_moe_hsq4_g16_dynamoe_down_decode(
    const device half* Xrot [[buffer(0)]], const device int32_t* pick [[buffer(1)]],
    const device uchar* WD [[buffer(2)]], const device half* SD [[buffer(3)]], const device uchar* SUBD [[buffer(4)]],
    device bfloat* Y [[buffer(5)]], constant GxSioqArgs& a [[buffer(6)]],
    const device int32_t* HOT_MAP [[buffer(7)]],
    const device uchar* HWD [[buffer(8)]], const device half* HSD [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = tgid.x * 8u + sg * 2u;
  const uint slot = tgid.y;
  const uint slots = a.rows * a.topk;
  if (n0 >= a.n || slot >= slots) return;

  const int32_t ex_i = pick[slot];
  uint8_t mslots[16];
  uint m = 0u;
  if (a.rows == 1u) {
    mslots[0] = uint8_t(slot);
    m = 1u;
  } else {
    for (uint j = 0u; j < slot; ++j) if (pick[j] == ex_i) return;
    for (uint j = slot; j < slots && m < 16u; ++j) if (pick[j] == ex_i) mslots[m++] = uint8_t(j);
  }

  const uint ex = uint(ex_i);
  const int32_t hslot = HOT_MAP[ex];
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.n);
  const size_t wrow0 = size_t(ex) * a.n + n0;
  const size_t wrow1 = size_t(ex) * a.n + (has1 ? n1 : n0);
  const uint k_half = a.k >> 1u;
  const uint k_qtr  = a.k >> 2u;
  const uint k_sub  = a.k >> 5u;
  const device uint4* wd0 = (const device uint4*)(WD + wrow0 * k_half);
  const device uint4* wd1 = (const device uint4*)(WD + wrow1 * k_half);
  const device uchar* subd0 = SUBD + wrow0 * k_sub;
  const device uchar* subd1 = SUBD + wrow1 * k_sub;
  const float s_d0 = float(SD[wrow0]), s_d1 = has1 ? float(SD[wrow1]) : 0.0f;

  if (hslot >= 0) {
    const size_t hrow0 = size_t(hslot) * a.n + n0;
    const size_t hrow1 = size_t(hslot) * a.n + (has1 ? n1 : n0);
    const device uint2* rd0 = (const device uint2*)(HWD + hrow0 * k_qtr);
    const device uint2* rd1 = (const device uint2*)(HWD + hrow1 * k_qtr);
    const float rs_d0 = float(HSD[hrow0]), rs_d1 = has1 ? float(HSD[hrow1]) : 0.0f;
    uint off = 0u;
    while (off < m) {
      const uint rem = m - off;
      if (rem >= 4u)      { moe_hsq4_g16_p2b_down_multi<4>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, rd0, rd1, rs_d0, rs_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
      else if (rem == 3u) { moe_hsq4_g16_p2b_down_multi<3>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, rd0, rd1, rs_d0, rs_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
      else if (rem == 2u) { moe_hsq4_g16_p2b_down_multi<2>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, rd0, rd1, rs_d0, rs_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
      else                { moe_hsq4_g16_p2b_down_multi<1>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, rd0, rd1, rs_d0, rs_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
    }
  } else {
    uint off = 0u;
    while (off < m) {
      const uint rem = m - off;
      if (rem >= 4u)      { moe_hsq4_down_multi<2u, 4>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 4u; }
      else if (rem == 3u) { moe_hsq4_down_multi<2u, 3>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 3u; }
      else if (rem == 2u) { moe_hsq4_down_multi<2u, 2>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 2u; }
      else                { moe_hsq4_down_multi<2u, 1>(Xrot, mslots + off, wd0, wd1, subd0, subd1, s_d0, s_d1, Y, n0, n1, has1, a.n, a.k, lane); off += 1u; }
    }
  }
}

