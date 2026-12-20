// NemoChonk Pixtral 30-layer ViT Vision Encoder CUDA kernels (sm_80+ / sm_121a) + wide residual vision scatter.
#include "nc_common.cuh"

struct NcScatterVisArgs {
  uint32_t count;
  uint32_t D;
  uint32_t dst_off;
  uint32_t src_off;
};

extern "C" __global__ void __launch_bounds__(256) nc_scatter_vis_wide(
    const uint4* __restrict__ vis,
    uint4* __restrict__ streams,
    NcScatterVisArgs a) {
  const uint32_t d8 = a.D >> 3u;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (c >= d8 || r >= a.count) return;
  const uint4 v = vis[static_cast<uint64_t>(a.src_off + r) * d8 + c];
  const uint64_t base = static_cast<uint64_t>(a.dst_off + r) * 3u * d8;
  streams[base + c] = v;
  streams[base + d8 + c] = v;
  streams[base + 2u * d8 + c] = v;
}

struct NcVisNormArgs {
  uint32_t rows;
  uint32_t D;
  float eps;
};

extern "C" __global__ void __launch_bounds__(256) nc_vis_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    NcVisNormArgs a) {
  const uint32_t r = blockIdx.x;
  if (r >= a.rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t d4 = a.D >> 2u;
  const uint2* xr = reinterpret_cast<const uint2*>(x) + static_cast<uint64_t>(r) * d4;
  const uint2* w4 = reinterpret_cast<const uint2*>(w);
  uint2* yr = reinterpret_cast<uint2*>(y) + static_cast<uint64_t>(r) * d4;

  __shared__ float tgs[8];
  float sum2 = 0.0f;
  if (d4 == 512u) {
    // Fast path for Pixtral VD=2048: 2 float4s per thread directly in registers (0 B stack, 0 B spills).
    const float4 v0 = nc_bf16x4(xr[tid]);
    const float4 v1 = nc_bf16x4(xr[tid + 256u]);
    sum2 = nc_dot4(v0, v0) + nc_dot4(v1, v1);
    const float ss = nc_warp_sum(sum2);
    if (lane == 0u) tgs[sg] = ss;
    __syncthreads();
    const float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
    const float inv = rsqrtf(total / static_cast<float>(a.D) + a.eps);
    const float4 wt0 = nc_bf16x4(w4[tid]);
    const float4 wt1 = nc_bf16x4(w4[tid + 256u]);
    yr[tid] = nc_pack_bf4(make_float4(v0.x * inv * wt0.x, v0.y * inv * wt0.y, v0.z * inv * wt0.z, v0.w * inv * wt0.w));
    yr[tid + 256u] = nc_pack_bf4(make_float4(v1.x * inv * wt1.x, v1.y * inv * wt1.y, v1.z * inv * wt1.z, v1.w * inv * wt1.w));
  } else {
    for (uint32_t d = tid; d < d4; d += 256u) {
      const float4 v = nc_bf16x4(xr[d]);
      sum2 += nc_dot4(v, v);
    }
    const float ss = nc_warp_sum(sum2);
    if (lane == 0u) tgs[sg] = ss;
    __syncthreads();
    const float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
    const float inv = rsqrtf(total / static_cast<float>(a.D) + a.eps);
    for (uint32_t d = tid; d < d4; d += 256u) {
      const float4 v = nc_bf16x4(xr[d]);
      const float4 wt = nc_bf16x4(w4[d]);
      yr[d] = nc_pack_bf4(make_float4(v.x * inv * wt.x, v.y * inv * wt.y, v.z * inv * wt.z, v.w * inv * wt.w));
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) nc_vis_add_rmsnorm(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ upd,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    NcVisNormArgs a) {
  const uint32_t r = blockIdx.x;
  if (r >= a.rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t d4 = a.D >> 2u;
  const uint64_t base = static_cast<uint64_t>(r) * d4;
  uint2* xr = reinterpret_cast<uint2*>(x) + base;
  const uint2* ur = reinterpret_cast<const uint2*>(upd) + base;
  const uint2* w4 = reinterpret_cast<const uint2*>(w);
  uint2* yr = reinterpret_cast<uint2*>(y) + base;

  __shared__ float tgs[8];
  float sum2 = 0.0f;
  if (d4 == 512u) {
    // Fast path for Pixtral VD=2048: 2 float4s per thread directly in registers (0 B stack, 0 B spills).
    const float4 xv0 = nc_bf16x4(xr[tid]);
    const float4 uv0 = nc_bf16x4(ur[tid]);
    const uint2 vb0 = nc_pack_bf4(make_float4(xv0.x + uv0.x, xv0.y + uv0.y, xv0.z + uv0.z, xv0.w + uv0.w));
    xr[tid] = vb0;
    const float4 vf0 = nc_bf16x4(vb0);
    const float4 xv1 = nc_bf16x4(xr[tid + 256u]);
    const float4 uv1 = nc_bf16x4(ur[tid + 256u]);
    const uint2 vb1 = nc_pack_bf4(make_float4(xv1.x + uv1.x, xv1.y + uv1.y, xv1.z + uv1.z, xv1.w + uv1.w));
    xr[tid + 256u] = vb1;
    const float4 vf1 = nc_bf16x4(vb1);
    sum2 = nc_dot4(vf0, vf0) + nc_dot4(vf1, vf1);
    const float ss = nc_warp_sum(sum2);
    if (lane == 0u) tgs[sg] = ss;
    __syncthreads();
    const float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
    const float inv = rsqrtf(total / static_cast<float>(a.D) + a.eps);
    const float4 wt0 = nc_bf16x4(w4[tid]);
    const float4 wt1 = nc_bf16x4(w4[tid + 256u]);
    yr[tid] = nc_pack_bf4(make_float4(vf0.x * inv * wt0.x, vf0.y * inv * wt0.y, vf0.z * inv * wt0.z, vf0.w * inv * wt0.w));
    yr[tid + 256u] = nc_pack_bf4(make_float4(vf1.x * inv * wt1.x, vf1.y * inv * wt1.y, vf1.z * inv * wt1.z, vf1.w * inv * wt1.w));
  } else {
    for (uint32_t d = tid; d < d4; d += 256u) {
      const float4 xv = nc_bf16x4(xr[d]);
      const float4 uv = nc_bf16x4(ur[d]);
      const uint2 vb = nc_pack_bf4(make_float4(xv.x + uv.x, xv.y + uv.y, xv.z + uv.z, xv.w + uv.w));
      xr[d] = vb;
      const float4 vf = nc_bf16x4(vb);
      sum2 += nc_dot4(vf, vf);
    }
    const float ss = nc_warp_sum(sum2);
    if (lane == 0u) tgs[sg] = ss;
    __syncthreads();
    const float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
    const float inv = rsqrtf(total / static_cast<float>(a.D) + a.eps);
    for (uint32_t d = tid; d < d4; d += 256u) {
      const float4 v = nc_bf16x4(xr[d]);
      const float4 wt = nc_bf16x4(w4[d]);
      yr[d] = nc_pack_bf4(make_float4(v.x * inv * wt.x, v.y * inv * wt.y, v.z * inv * wt.z, v.w * inv * wt.w));
    }
  }
}

struct NcVisAddArgs {
  uint32_t rows;
  uint32_t D;
};

extern "C" __global__ void __launch_bounds__(256) nc_vis_add_inplace(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ upd,
    NcVisAddArgs a) {
  const uint32_t d4 = a.D >> 2u;
  const uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t gy = blockIdx.y;
  if (gx >= d4 || gy >= a.rows) return;
  const uint64_t idx = static_cast<uint64_t>(gy) * d4 + gx;
  uint2* x4 = reinterpret_cast<uint2*>(x);
  const uint2* u4 = reinterpret_cast<const uint2*>(upd);
  const float4 xv = nc_bf16x4(x4[idx]);
  const float4 uv = nc_bf16x4(u4[idx]);
  x4[idx] = nc_pack_bf4(make_float4(xv.x + uv.x, xv.y + uv.y, xv.z + uv.z, xv.w + uv.w));
}

struct NcVisRopeArgs {
  uint32_t N;
  uint32_t H;
  uint32_t gw;
  uint32_t half_mode;
  float theta;
};

// Pixtral 2D RoPE + pack Q/K/V from [N, 3*H*128] into head-major [H, N, 128]. Grid: (N, H, 1), block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64) nc_vis_rope2d_pack(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ qh,
    __nv_bfloat16* __restrict__ kh,
    __nv_bfloat16* __restrict__ vh,
    NcVisRopeArgs a) {
  const uint32_t r = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t j = threadIdx.x;
  if (r >= a.N || h >= a.H || j >= 64u) return;
  const uint32_t y = r / a.gw;
  const uint32_t x = r % a.gw;
  const bool is_h = (j < 32u);
  const float exp_v = is_h ? (-static_cast<float>(4u * j) / 128.0f) : (-static_cast<float>(4u * (j - 32u) + 2u) / 128.0f);
  const float angle = static_cast<float>(is_h ? y : x) * powf(a.theta, exp_v);
  float sn, cs;
  sincosf(angle, &sn, &cs);
  const uint32_t hd = a.H * 128u;
  const uint64_t row_base = static_cast<uint64_t>(r) * (3u * hd) + static_cast<uint64_t>(h) * 128u;
  const uint64_t dst = (static_cast<uint64_t>(h) * a.N + r) * 128u;
  const uint32_t i0 = (a.half_mode == 0u) ? (2u * j) : j;
  const uint32_t i1 = (a.half_mode == 0u) ? (2u * j + 1u) : (j + 64u);
  const float q0 = __bfloat162float(qkv[row_base + i0]);
  const float q1 = __bfloat162float(qkv[row_base + i1]);
  qh[dst + i0] = __float2bfloat16(q0 * cs - q1 * sn);
  qh[dst + i1] = __float2bfloat16(q0 * sn + q1 * cs);
  const float k0 = __bfloat162float(qkv[row_base + hd + i0]);
  const float k1 = __bfloat162float(qkv[row_base + hd + i1]);
  kh[dst + i0] = __float2bfloat16(k0 * cs - k1 * sn);
  kh[dst + i1] = __float2bfloat16(k0 * sn + k1 * cs);
  vh[dst + i0] = qkv[row_base + 2u * hd + i0];
  vh[dst + i1] = qkv[row_base + 2u * hd + i1];
}

struct NcVisAttnArgs {
  uint32_t N;
  uint32_t H;
  float scale;
};

// Exact online-softmax bidirectional attention (D=128). Grid: ((H+3)/4, N, 1), block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) nc_vis_attn(
    const __nv_bfloat16* __restrict__ qh,
    const __nv_bfloat16* __restrict__ kh,
    const __nv_bfloat16* __restrict__ vh,
    __nv_bfloat16* __restrict__ out,
    NcVisAttnArgs a) {
  const uint32_t sg = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t h = blockIdx.x * 4u + sg;
  const uint32_t r = blockIdx.y;
  if (h >= a.H || r >= a.N) return;
  const uint64_t hbase = static_cast<uint64_t>(h) * a.N * 32u;
  const uint2* qh4 = reinterpret_cast<const uint2*>(qh);
  const uint2* kh4 = reinterpret_cast<const uint2*>(kh);
  const uint2* vh4 = reinterpret_cast<const uint2*>(vh);
  uint2* out4 = reinterpret_cast<uint2*>(out);

  const float4 q0 = nc_bf16x4(qh4[hbase + static_cast<uint64_t>(r) * 32u + lane]);
  const float4 q = make_float4(q0.x * a.scale, q0.y * a.scale, q0.z * a.scale, q0.w * a.scale);
  float m = -INFINITY;
  float l = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint32_t j = 0u; j < a.N; ++j) {
    const uint64_t off = hbase + static_cast<uint64_t>(j) * 32u + lane;
    const float sc = nc_warp_sum(nc_dot4(q, nc_bf16x4(kh4[off])));
    const float nm = fmaxf(m, sc);
    const float al = (m == -INFINITY) ? 0.0f : expf(m - nm);
    const float pv = expf(sc - nm);
    l = fmaf(l, al, pv);
    const float4 vv = nc_bf16x4(vh4[off]);
    acc.x = fmaf(pv, vv.x, acc.x * al);
    acc.y = fmaf(pv, vv.y, acc.y * al);
    acc.z = fmaf(pv, vv.z, acc.z * al);
    acc.w = fmaf(pv, vv.w, acc.w * al);
    m = nm;
  }
  const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
  out4[(static_cast<uint64_t>(r) * a.H + h) * 32u + lane] = nc_pack_bf4(
      make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv));
}

// BF16 Tensor Core FlashAttention (m16n8k16, D=128, BK=32, register-direct S->P, 0B spills).
// Grid: ((N + 63) / 64, H, 1), block: (128, 1, 1) (4 warps/CTA, 16 Q rows/warp).
extern "C" __global__ void __launch_bounds__(128) nc_vis_attn_mma(
    const __nv_bfloat16* __restrict__ qh,
    const __nv_bfloat16* __restrict__ kh,
    const __nv_bfloat16* __restrict__ vh,
    __nv_bfloat16* __restrict__ out,
    NcVisAttnArgs a) {
  constexpr uint32_t D = 128u;
  constexpr uint32_t BK = 32u;
  constexpr uint32_t LD = 136u;
  constexpr uint32_t LD4 = LD >> 3u;
  const uint32_t h = blockIdx.y;
  const uint32_t q_block = blockIdx.x * 64u;
  if (q_block >= a.N || h >= a.H) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2u;
  const uint32_t tl = lane & 3u;

  const uint32_t q0 = q_block + sg * 16u;
  const bool q_active = (q0 < a.N);
  const uint64_t hbase = static_cast<uint64_t>(h) * a.N * D;

  __shared__ __nv_bfloat16 sm_q[4][16 * LD];
  __shared__ __nv_bfloat16 sm_kv[BK * LD];

  // Cooperative warp load of Q[q0..q0+16, 0..128] into sm_q[sg] (16 rows x 16 uint4/row = 256 uint4/warp).
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  if (q_active) {
    const uint4* q_h4 = reinterpret_cast<const uint4*>(qh + hbase);
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      const uint32_t idx = i * 32u + lane;
      const uint32_t r = idx >> 4u;
      const uint32_t c8 = idx & 15u;
      const uint32_t gr = q0 + r;
      uint4* dst = reinterpret_cast<uint4*>(sm_q[sg] + r * LD + (c8 << 3u));
      *dst = (gr < a.N) ? __ldg(q_h4 + static_cast<uint64_t>(gr) * 16u + c8) : zero4;
    }
  }

  float o_acc[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }
  float m_r[2] = { -INFINITY, -INFINITY };
  float l_r[2] = { 0.0f, 0.0f };

  const uint32_t ar = lane & 15u;
  const uint32_t ac = (lane >> 4u) << 3u;
  const uint32_t br = ((lane >> 4u) << 3u) + (lane & 7u);
  const uint32_t bc = ((lane >> 3u) & 1u) << 3u;
  const uint4* k_h4 = reinterpret_cast<const uint4*>(kh + hbase);
  const uint4* v_h4 = reinterpret_cast<const uint4*>(vh + hbase);

  const uint32_t kv_r0 = tid >> 4u;
  const uint32_t kv_c8 = tid & 15u;
  const uint32_t kv_c = kv_c8 << 3u;

  for (uint32_t k0 = 0u; k0 < a.N; k0 += BK) {
    // Load K[k0..k0+32, 0..128] into sm_kv.
#pragma unroll
    for (uint32_t s = 0u; s < 32u; s += 8u) {
      const uint32_t r = kv_r0 + s;
      const uint32_t gr = k0 + r;
      *reinterpret_cast<uint4*>(sm_kv + r * LD + kv_c) =
          (gr < a.N) ? __ldg(k_h4 + static_cast<uint64_t>(gr) * 16u + kv_c8) : zero4;
    }
    __syncthreads();

    uint32_t p0[4] = { 0u, 0u, 0u, 0u };
    uint32_t p1[4] = { 0u, 0u, 0u, 0u };
    float al0 = 0.0f, al1 = 0.0f;

    if (q_active) {
      float s_acc[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s_acc[nt][0] = 0.0f;
        s_acc[nt][1] = 0.0f;
        s_acc[nt][2] = 0.0f;
        s_acc[nt][3] = 0.0f;
      }
#pragma unroll
      for (uint32_t dk = 0u; dk < D; dk += 16u) {
        uint32_t a0, a1, a2, a3;
        nc_ldmatrix_x4(a0, a1, a2, a3, &sm_q[sg][ar * LD + dk + ac]);
        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
        nc_ldmatrix_x4(b0, b1, b2, b3, &sm_kv[br * LD + dk + bc]);
        nc_ldmatrix_x4(b4, b5, b6, b7, &sm_kv[(16u + br) * LD + dk + bc]);
        nc_mma_m16n8k16_bf16(s_acc[0], a0, a1, a2, a3, b0, b1);
        nc_mma_m16n8k16_bf16(s_acc[1], a0, a1, a2, a3, b2, b3);
        nc_mma_m16n8k16_bf16(s_acc[2], a0, a1, a2, a3, b4, b5);
        nc_mma_m16n8k16_bf16(s_acc[3], a0, a1, a2, a3, b6, b7);
      }

      // Register-direct online softmax across the 4-lane quad (each lane holds 8 keys/row).
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col0 = k0 + nt * 8u + 2u * tl;
        const bool ok0 = (col0 < a.N);
        const bool ok1 = (col0 + 1u < a.N);
        s_acc[nt][0] = ok0 ? (s_acc[nt][0] * a.scale) : -INFINITY;
        s_acc[nt][1] = ok1 ? (s_acc[nt][1] * a.scale) : -INFINITY;
        s_acc[nt][2] = ok0 ? (s_acc[nt][2] * a.scale) : -INFINITY;
        s_acc[nt][3] = ok1 ? (s_acc[nt][3] * a.scale) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        mx1 = fmaxf(mx1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));

      const float mn0 = fmaxf(m_r[0], mx0);
      const float mn1 = fmaxf(m_r[1], mx1);
      al0 = (m_r[0] == -INFINITY) ? 0.0f : expf(m_r[0] - mn0);
      al1 = (m_r[1] == -INFINITY) ? 0.0f : expf(m_r[1] - mn1);
      m_r[0] = mn0;
      m_r[1] = mn1;

      float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t col0 = k0 + nt * 8u + 2u * tl;
        const bool ok0 = (col0 < a.N);
        const bool ok1 = (col0 + 1u < a.N);
        s_acc[nt][0] = ok0 ? expf(s_acc[nt][0] - mn0) : 0.0f;
        s_acc[nt][1] = ok1 ? expf(s_acc[nt][1] - mn0) : 0.0f;
        s_acc[nt][2] = ok0 ? expf(s_acc[nt][2] - mn1) : 0.0f;
        s_acc[nt][3] = ok1 ? expf(s_acc[nt][3] - mn1) : 0.0f;
        sum0 += s_acc[nt][0] + s_acc[nt][1];
        sum1 += s_acc[nt][2] + s_acc[nt][3];
      }
      sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
      sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
      sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
      sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
      l_r[0] = fmaf(l_r[0], al0, sum0);
      l_r[1] = fmaf(l_r[1], al1, sum1);

      p0[0] = nc_pack_bf2_u32(s_acc[0][0], s_acc[0][1]);
      p0[1] = nc_pack_bf2_u32(s_acc[0][2], s_acc[0][3]);
      p0[2] = nc_pack_bf2_u32(s_acc[1][0], s_acc[1][1]);
      p0[3] = nc_pack_bf2_u32(s_acc[1][2], s_acc[1][3]);
      p1[0] = nc_pack_bf2_u32(s_acc[2][0], s_acc[2][1]);
      p1[1] = nc_pack_bf2_u32(s_acc[2][2], s_acc[2][3]);
      p1[2] = nc_pack_bf2_u32(s_acc[3][0], s_acc[3][1]);
      p1[3] = nc_pack_bf2_u32(s_acc[3][2], s_acc[3][3]);
    }
    __syncthreads();

    // Load V[k0..k0+32, 0..128] into sm_kv.
#pragma unroll
    for (uint32_t s = 0u; s < 32u; s += 8u) {
      const uint32_t r = kv_r0 + s;
      const uint32_t gr = k0 + r;
      *reinterpret_cast<uint4*>(sm_kv + r * LD + kv_c) =
          (gr < a.N) ? __ldg(v_h4 + static_cast<uint64_t>(gr) * 16u + kv_c8) : zero4;
    }
    __syncthreads();

    if (q_active) {
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] *= al0;
        o_acc[dt][1] *= al0;
        o_acc[dt][2] *= al1;
        o_acc[dt][3] *= al1;
      }
#pragma unroll
      for (uint32_t dt = 0u; dt < 8u; ++dt) {
        uint32_t v0, v1, v2, v3;
        nc_ldmatrix_x4_trans(v0, v1, v2, v3, &sm_kv[ar * LD + dt * 16u + ac]);
        nc_mma_m16n8k16_bf16(o_acc[dt * 2 + 0], p0[0], p0[1], p0[2], p0[3], v0, v1);
        nc_mma_m16n8k16_bf16(o_acc[dt * 2 + 1], p0[0], p0[1], p0[2], p0[3], v2, v3);
        nc_ldmatrix_x4_trans(v0, v1, v2, v3, &sm_kv[(16u + ar) * LD + dt * 16u + ac]);
        nc_mma_m16n8k16_bf16(o_acc[dt * 2 + 0], p1[0], p1[1], p1[2], p1[3], v0, v1);
        nc_mma_m16n8k16_bf16(o_acc[dt * 2 + 1], p1[0], p1[1], p1[2], p1[3], v2, v3);
      }
    }
    __syncthreads();
  }
  (void)LD4;

  if (!q_active) return;
  const float il0 = (l_r[0] > 0.0f) ? (1.0f / l_r[0]) : 0.0f;
  const float il1 = (l_r[1] > 0.0f) ? (1.0f / l_r[1]) : 0.0f;
  const uint32_t qr0 = q0 + gq;
  const uint32_t qr1 = qr0 + 8u;
  if (qr0 < a.N) {
    uint32_t* y0 = reinterpret_cast<uint32_t*>(out + (static_cast<uint64_t>(qr0) * a.H + h) * D);
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
      y0[dt * 4u + tl] = nc_pack_bf2_u32(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
    }
  }
  if (qr1 < a.N) {
    uint32_t* y1 = reinterpret_cast<uint32_t*>(out + (static_cast<uint64_t>(qr1) * a.H + h) * D);
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
      y1[dt * 4u + tl] = nc_pack_bf2_u32(o_acc[dt][2] * il1, o_acc[dt][3] * il1);
    }
  }
}

struct NcVisSwigluArgs {
  uint32_t N;
  uint32_t I;
};

extern "C" __global__ void __launch_bounds__(256) nc_vis_swiglu(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    NcVisSwigluArgs a) {
  const uint32_t i4 = a.I >> 2u;
  const uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t gy = blockIdx.y;
  if (gx >= i4 || gy >= a.N) return;
  const uint2* gu4 = reinterpret_cast<const uint2*>(gate_up);
  uint2* out4 = reinterpret_cast<uint2*>(out);
  const uint64_t sb = static_cast<uint64_t>(gy) * (2u * i4);
  const float4 g = nc_bf16x4(gu4[sb + gx]);
  const float4 u = nc_bf16x4(gu4[sb + i4 + gx]);
  out4[static_cast<uint64_t>(gy) * i4 + gx] = nc_pack_bf4(
      make_float4(nc_silu(g.x) * u.x, nc_silu(g.y) * u.y, nc_silu(g.z) * u.z, nc_silu(g.w) * u.w));
}

struct NcVisMergeArgs {
  uint32_t gh;
  uint32_t gw;
  uint32_t D;
};

extern "C" __global__ void __launch_bounds__(256) nc_vis_patch_merge(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    NcVisMergeArgs a) {
  const uint32_t mh = a.gh >> 1u;
  const uint32_t mw = a.gw >> 1u;
  const uint32_t tokens = mh * mw;
  const uint32_t per = a.D * 4u;
  const uint32_t within = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t tok = blockIdx.y;
  if (within >= per || tok >= tokens) return;
  const uint32_t ch = within >> 2u;
  const uint32_t lane = within & 3u;
  const uint32_t row = (tok / mw) * 2u + (lane >> 1u);
  const uint32_t col = (tok % mw) * 2u + (lane & 1u);
  out[static_cast<uint64_t>(tok) * per + within] = x[(static_cast<uint64_t>(row) * a.gw + col) * a.D + ch];
}

struct NcVisGeluArgs {
  uint32_t total4;
};

extern "C" __global__ void __launch_bounds__(256) nc_vis_gelu_tanh(
    __nv_bfloat16* __restrict__ x,
    NcVisGeluArgs a) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.total4) return;
  uint2* x4 = reinterpret_cast<uint2*>(x);
  const float4 v = nc_bf16x4(x4[i]);
  auto g = [](float val) -> float {
    const float inner = 0.7978845608028654f * (val + 0.044715f * val * val * val);
    return 0.5f * val * (1.0f + tanhf(inner));
  };
  x4[i] = nc_pack_bf4(make_float4(g(v.x), g(v.y), g(v.z), g(v.w)));
}
