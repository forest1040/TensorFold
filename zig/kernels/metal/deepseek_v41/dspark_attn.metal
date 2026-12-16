// DeepSeek V4.1 DSpark bidirectional block attention: block rows share 1x ring+block KV load in TG memory.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_DA_D 512u
#define TF_DA_NEG (-1e30f)

struct TfDsparkAttnArgs {
  uint asks, n, heads, window;
  float scale;
  uint pad;
};

struct TfDsparkAttnAsk {
  uint base;
  uint first_mod;
  uint ctx_count;
  uint start_pos;
};

struct TfDaKey {
  uint4 a, b;
};

struct TfDa4 {
  float4 v0, v1, v2, v3;
};

struct TfDaAcc {
  float m;
  float l;
  TfDa4 acc;
};

__attribute__((always_inline)) inline float tf_da_lo(uint w) { return float(as_type<bfloat2>(w).x); }
__attribute__((always_inline)) inline float tf_da_hi(uint w) { return float(as_type<bfloat2>(w).y); }

__attribute__((always_inline)) inline TfDa4 tf_da_x16(TfDaKey k) {
  return TfDa4{
      float4(tf_da_lo(k.a.x), tf_da_hi(k.a.x), tf_da_lo(k.a.y), tf_da_hi(k.a.y)),
      float4(tf_da_lo(k.a.z), tf_da_hi(k.a.z), tf_da_lo(k.a.w), tf_da_hi(k.a.w)),
      float4(tf_da_lo(k.b.x), tf_da_hi(k.b.x), tf_da_lo(k.b.y), tf_da_hi(k.b.y)),
      float4(tf_da_lo(k.b.z), tf_da_hi(k.b.z), tf_da_lo(k.b.w), tf_da_hi(k.b.w)),
  };
}

__attribute__((always_inline)) inline float tf_da_step(float acc, float q, float k) {
  const float r = fma(q, k, acc);
  return TF_CTL == 3 ? float(half(r)) : r;
}

__attribute__((always_inline)) inline float tf_da_dot4(float v, float4 q, float4 x) {
  v = tf_da_step(v, q.x, x.x);
  v = tf_da_step(v, q.y, x.y);
  v = tf_da_step(v, q.z, x.z);
  v = tf_da_step(v, q.w, x.w);
  return v;
}

__attribute__((always_inline)) inline float tf_da_dot(TfDa4 q, TfDaKey k) {
  const TfDa4 x = tf_da_x16(k);
  float v = 0.0f;
  v = tf_da_dot4(v, q.v0, x.v0);
  v = tf_da_dot4(v, q.v1, x.v1);
  v = tf_da_dot4(v, q.v2, x.v2);
  v = tf_da_dot4(v, q.v3, x.v3);
  return v;
}

__attribute__((always_inline)) inline float tf_da_reduce2(float v0, float v1, uint lane) {
  const bool b0 = (lane & 1u) != 0u;
  float w = (b0 ? v1 : v0) + simd_shuffle_xor(b0 ? v0 : v1, 1);
  w += simd_shuffle_xor(w, 2);
  w += simd_shuffle_xor(w, 4);
  w += simd_shuffle_xor(w, 8);
  w += simd_shuffle_xor(w, 16);
  return w;
}

__attribute__((always_inline)) inline void tf_da_update(thread TfDaAcc& s, float sc, TfDa4 x) {
  if (TF_CTL == 1 && sc != sc) return;
  float m = s.m;
  if (sc > m) {
    const float a = precise::exp(m - sc);
    s.l = s.l * a;
    s.acc.v0 = s.acc.v0 * a;
    s.acc.v1 = s.acc.v1 * a;
    s.acc.v2 = s.acc.v2 * a;
    s.acc.v3 = s.acc.v3 * a;
    s.m = sc;
    m = sc;
  }
  const float p = precise::exp(sc - m);
  s.l = s.l + p;
  s.acc.v0 = fma(p, x.v0, s.acc.v0);
  s.acc.v1 = fma(p, x.v1, s.acc.v1);
  s.acc.v2 = fma(p, x.v2, s.acc.v2);
  s.acc.v3 = fma(p, x.v3, s.acc.v3);
}

__attribute__((always_inline)) inline void tf_da_batch(thread TfDaAcc& s, TfDa4 q, TfDaKey k0, TfDaKey k1,
                                                       bool has1, float scale, uint lane) {
  const float w = tf_da_reduce2(tf_da_dot(q, k0), tf_da_dot(q, k1), lane) * scale;
  const bool mine = ((lane & 1u) == 0u) || has1;
  if (!simd_any(mine && (w > s.m || (TF_CTL == 1 && w != w)))) {
    const float p = precise::exp(w - s.m);
    const TfDa4 x0 = tf_da_x16(k0);
    const float p0 = simd_broadcast(p, 0u);
    s.l = s.l + p0;
    s.acc.v0 = fma(p0, x0.v0, s.acc.v0);
    s.acc.v1 = fma(p0, x0.v1, s.acc.v1);
    s.acc.v2 = fma(p0, x0.v2, s.acc.v2);
    s.acc.v3 = fma(p0, x0.v3, s.acc.v3);
    if (has1) {
      const TfDa4 x1 = tf_da_x16(k1);
      const float p1 = simd_broadcast(p, 1u);
      s.l = s.l + p1;
      s.acc.v0 = fma(p1, x1.v0, s.acc.v0);
      s.acc.v1 = fma(p1, x1.v1, s.acc.v1);
      s.acc.v2 = fma(p1, x1.v2, s.acc.v2);
      s.acc.v3 = fma(p1, x1.v3, s.acc.v3);
    }
    return;
  }
  tf_da_update(s, simd_broadcast(w, 0u), tf_da_x16(k0));
  if (has1) tf_da_update(s, simd_broadcast(w, 1u), tf_da_x16(k1));
}

__attribute__((always_inline)) inline float4 tf_da_rot4(float4 v, const device float* cs, uint pr0) {
  const float c0 = cs[pr0], s0 = cs[32u + pr0];
  const float c1 = cs[pr0 + 1u], s1 = cs[32u + pr0 + 1u];
  return float4(fma(v.x, c0, v.y * s0), fma(v.y, c0, -(v.x * s0)),
                fma(v.z, c1, v.w * s1), fma(v.w, c1, -(v.z * s1)));
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_attn_dspark_bf16(
    const device uint4* Q [[buffer(0)]],
    const device uint4* RING [[buffer(1)]],
    const device TfDsparkAttnAsk* ASKS [[buffer(2)]],
    const device float* SK [[buffer(3)]],
    const device float* CS [[buffer(4)]],
    device bfloat* O [[buffer(5)]],
    constant TfDsparkAttnArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 kbuf[4][64];
  const uint h = tg.x, j = tg.y;
  if (h >= a.heads || j >= a.asks || sg >= a.n) return;
  const TfDsparkAttnAsk ask = ASKS[j];
  const uint row = j * a.n + sg;
  const uint nthreads = 32u * a.n;
  const uint total_keys = ask.ctx_count + a.n;
  const uint eff_keys = (TF_CTL == 2 && total_keys > 1u) ? (total_keys - 1u) : total_keys;

  const ulong qat = (ulong(row) * a.heads + h) * (TF_DA_D / 8u) + 2u * lane;
  const TfDa4 q = tf_da_x16(TfDaKey{Q[qat], Q[qat + 1u]});

  TfDaAcc s;
  s.m = TF_DA_NEG;
  s.l = 0.0f;
  s.acc = TfDa4{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

  for (uint k0 = 0; k0 < eff_keys; k0 += 4u) {
    const uint kn = min(4u, eff_keys - k0);
    for (uint idx = tid; idx < kn * 64u; idx += nthreads) {
      const uint u = idx >> 6, w = idx & 63u;
      const uint kt = k0 + u;
      const uint krow = (kt < ask.ctx_count)
          ? (ask.base + ((ask.first_mod + kt) % a.window))
          : (ask.base + a.window + (kt - ask.ctx_count));
      kbuf[u][w] = RING[ulong(krow) * 64u + w];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < kn; u += 2u) {
      const TfDaKey kk0 = TfDaKey{kbuf[u][2u * lane], kbuf[u][2u * lane + 1u]};
      const bool has1 = (u + 1u) < kn;
      const TfDaKey kk1 = has1 ? TfDaKey{kbuf[u + 1u][2u * lane], kbuf[u + 1u][2u * lane + 1u]} : kk0;
      tf_da_batch(s, q, kk0, kk1, has1, a.scale, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float sink = SK[h];
  const float top = sink > s.m ? sink : s.m;
  const float af = precise::exp(s.m - top);
  const float e = precise::exp(sink - top);
  const float den = fma(s.l, af, e);
  float4 x0 = (s.acc.v0 * af) / den;
  float4 x1 = (s.acc.v1 * af) / den;
  float4 x2 = (s.acc.v2 * af) / den;
  float4 x3 = (s.acc.v3 * af) / den;
  if (lane >= 28u) {
    const device float* cs = CS + ulong(ask.start_pos + sg) * 64u;
    const uint base_pr = 8u * (lane - 28u);
    x0 = tf_da_rot4(x0, cs, base_pr);
    x1 = tf_da_rot4(x1, cs, base_pr + 2u);
    x2 = tf_da_rot4(x2, cs, base_pr + 4u);
    x3 = tf_da_rot4(x3, cs, base_pr + 6u);
  }
  device bfloat* out = O + (ulong(row) * a.heads + h) * TF_DA_D + 16u * lane;
  *(device bfloat4*)(out + 0u) = bfloat4(x0);
  *(device bfloat4*)(out + 4u) = bfloat4(x1);
  *(device bfloat4*)(out + 8u) = bfloat4(x2);
  *(device bfloat4*)(out + 12u) = bfloat4(x3);
  if (TF_CTL == 4 && row == 0u && h == 0u && lane == 0u) O[ulong(a.asks) * a.n * a.heads * TF_DA_D] = bfloat(1.0f);
}
