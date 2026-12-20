// ============================================================================
// Kimi-K3.1-Pro DSpark Drafter Metal Kernels (Inferact / Speculators DSparkDraftModel)
//   - 5-layer Qwen3 dense sliding-window (2048) GQA (96 Q / 16 KV, head_dim 64)
//   - Row-major 5-tap capture directly from target (prefix + delta)
//   - Rank-512 vanilla Markov logit-bias walk over top-32 base logits + confidence head
// ============================================================================
#include "kimi_common.h"

struct DsparkTapArgs { uint rows, hidden, num_taps, tap_idx; };

// Row-major tap capture: T[(row * num_taps + tap_idx) * hidden + i] = bf16(prefix + delta).
kernel void k3_dspark_tap(
    device const bfloat* P [[buffer(0)]],
    device const bfloat* D [[buffer(1)]],
    device bfloat*       T [[buffer(2)]],
    constant DsparkTapArgs& a [[buffer(3)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.hidden || p.y >= a.rows) return;
  const ulong src = ulong(p.y) * a.hidden + p.x;
  const ulong dst = (ulong(p.y) * a.num_taps + a.tap_idx) * a.hidden + p.x;
  T[dst] = bfloat(float(P[src]) + float(D[src]));
}

struct DsparkEmbedArgs { uint rows, hidden; };

// Embed target BF16 rows into FP32 residual buffer R[rows, hidden].
kernel void k3_dspark_embed(
    device const uint*   ids [[buffer(0)]],
    device const bfloat* E   [[buffer(1)]],
    device float*        R   [[buffer(2)]],
    constant DsparkEmbedArgs& a [[buffer(3)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.hidden || p.y >= a.rows) return;
  R[ulong(p.y) * a.hidden + p.x] = float(E[ulong(ids[p.y]) * a.hidden + p.x]);
}

struct DsparkNormArgs { uint rows, width; float eps; uint add; };

// Qwen3 RMSNorm: optional BF16 residual add into FP32 R, then bf16(w * bf16(x * rsqrt(mean(x^2) + eps))).
kernel void k3_dspark_norm(
    device float*        R   [[buffer(0)]],
    device const bfloat* X   [[buffer(1)]],
    device const bfloat* W   [[buffer(2)]],
    device bfloat*       out [[buffer(3)]],
    constant DsparkNormArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint t   [[thread_position_in_threadgroup]],
    uint n   [[threads_per_threadgroup]]) {
  threadgroup float part[32];
  device float* x = R + ulong(row) * a.width;
  if (a.add) {
    device const bfloat* dx = X + ulong(row) * a.width;
    for (uint i = t; i < a.width; i += n) x[i] = float(bfloat(x[i] + float(dx[i])));
    threadgroup_barrier(mem_flags::mem_device);
  }
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) sum = fma(x[i], x[i], sum);
  sum = simd_sum(sum);
  if ((t & 31u) == 0u) part[t >> 5u] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < (n >> 5u); ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device bfloat* y = out + ulong(row) * a.width;
  for (uint i = t; i < a.width; i += n) y[i] = bfloat(float(W[i]) * float(bfloat(x[i] * inv)));
}

// Qwen3 RMSNorm directly on BF16 rows (fc output -> hidden_norm).
kernel void k3_dspark_norm16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant DsparkNormArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint t   [[thread_position_in_threadgroup]],
    uint n   [[threads_per_threadgroup]]) {
  threadgroup float part[32];
  device const bfloat* x = X + ulong(row) * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) sum = fma(float(x[i]), float(x[i]), sum);
  sum = simd_sum(sum);
  if ((t & 31u) == 0u) part[t >> 5u] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < (n >> 5u); ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device bfloat* y = out + ulong(row) * a.width;
  for (uint i = t; i < a.width; i += n) y[i] = bfloat(float(W[i]) * float(bfloat(float(x[i]) * inv)));
}

struct DsparkGemvArgs { uint rows, n, k, ld; };

// Fast zero-copy BF16 GEMV for 1..8 rows: Y[m, ld] = X[m, k] * W[n, k]^T.
// Grid: ((n + 15) / 16, 1, 1), TG: (128, 1, 1) -> 4 simdgroups x 4 cols = 16 cols/TG.
kernel void k3_dspark_gemv(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat*       Y [[buffer(2)]],
    constant DsparkGemvArgs& a [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint c0 = (tg * 4u + sg) * 4u;
  if (c0 >= a.n) return;
  const uint rows = min(a.rows, 8u);
  float acc[8][4];
  for (uint m = 0u; m < 8u; ++m)
    for (uint j = 0u; j < 4u; ++j) acc[m][j] = 0.0f;
  for (uint k0 = lane * 8u; k0 < a.k; k0 += 256u) {
    float4 wl[4], wh[4];
    for (uint j = 0u; j < 4u; ++j) {
      const uint c = min(c0 + j, a.n - 1u);
      device const bfloat* wp = W + ulong(c) * a.k + k0;
      wl[j] = float4(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3]));
      wh[j] = float4(float(wp[4]), float(wp[5]), float(wp[6]), float(wp[7]));
    }
    for (uint m = 0u; m < 8u; ++m) {
      if (m >= rows) break;
      device const bfloat4* q = (device const bfloat4*)(X + ulong(m) * a.k + k0);
      const float4 xl = float4(q[0]), xh = float4(q[1]);
      for (uint j = 0u; j < 4u; ++j)
        acc[m][j] += dot(xl, wl[j]) + dot(xh, wh[j]);
    }
  }
  for (uint m = 0u; m < rows; ++m) {
    for (uint j = 0u; j < 4u; ++j) {
      const float s = simd_sum(acc[m][j]);
      if (lane == 0u && c0 + j < a.n) Y[ulong(m) * a.ld + c0 + j] = bfloat(s);
    }
  }
}

// Fast simdgroup_matrix BF16 GEMM for m > 8 (prompt absorb up to 256 rows, 32x32 output tiles).
// Grid: ((n + 31) / 32, (rows + 31) / 32, 1), TG: (128, 1, 1) -> 4 simdgroups (2x2 of 16x16).
kernel void k3_dspark_gemm_mma(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat*       Y [[buffer(2)]],
    constant DsparkGemvArgs& a [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[32 * 40];
  threadgroup bfloat ws[32 * 40];
  const uint n0 = tg.x * 32u, m0 = tg.y * 32u;
  if (n0 >= a.n || m0 >= a.rows) return;
  const uint sm = (sg >> 1u) * 16u, sn = (sg & 1u) * 16u;
  simdgroup_matrix<float, 8, 8> acc[2][2];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 2u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k0 = 0u; k0 < a.k; k0 += 32u) {
    // Load 32x32 tile of X and W (row-major [m, k] and [n, k], 8 bf16 per thread per iteration).
    // Note: safetensors weight offsets may be only 2-byte aligned (e.g. after a 1-element BF16 bias),
    // so load W as scalar bfloat instead of 16-byte-aligned uint4!
    for (uint idx = tid; idx < 128u; idx += 128u) {
      const uint r = idx >> 2u, c = (idx & 3u) << 3u;
      if (m0 + r < a.rows && k0 + c < a.k) {
        device const bfloat* xp = X + ulong(m0 + r) * a.k + k0 + c;
        for (uint j = 0u; j < 8u; ++j) xs[r * 40u + c + j] = xp[j];
      } else {
        for (uint j = 0u; j < 8u; ++j) xs[r * 40u + c + j] = bfloat(0.0f);
      }
      if (n0 + r < a.n && k0 + c < a.k) {
        device const bfloat* wp = W + ulong(n0 + r) * a.k + k0 + c;
        for (uint j = 0u; j < 8u; ++j) ws[r * 40u + c + j] = wp[j];
      } else {
        for (uint j = 0u; j < 8u; ++j) ws[r * 40u + c + j] = bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_matrix<bfloat, 8, 8> fa[2], fb[2];
      simdgroup_load(fa[0], xs + (sm + 0u) * 40u + kk, 40u);
      simdgroup_load(fa[1], xs + (sm + 8u) * 40u + kk, 40u);
      simdgroup_load(fb[0], ws + (sn + 0u) * 40u + kk, 40u, 0, true);
      simdgroup_load(fb[1], ws + (sn + 8u) * 40u + kk, 40u, 0, true);
      simdgroup_multiply_accumulate(acc[0][0], fa[0], fb[0], acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], fa[0], fb[1], acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], fa[1], fb[0], acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], fa[1], fb[1], acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float out_s[32 * 32];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 2u; ++j)
      simdgroup_store(acc[i][j], out_s + (sm + i * 8u) * 32u + (sn + j * 8u), 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
    const uint r = idx >> 5u, c = idx & 31u;
    if (m0 + r < a.rows && n0 + c < a.n) Y[ulong(m0 + r) * a.ld + n0 + c] = bfloat(out_s[idx]);
  }
}

struct DsparkPrepArgs { uint rows, heads, kv_heads, pos0, stride, q_off, k_off, v_off, ring; float eps, theta; };

// Qwen3 head_dim=64 RMSNorm + NeoX RoPE: Q -> Q[row, head, 64]; K, V -> ring[(pos0+row)%ring, kv_head, 64].
kernel void k3_dspark_prep64(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* qw [[buffer(1)]],
    device const bfloat* kw [[buffer(2)]],
    device bfloat*       Q  [[buffer(3)]],
    device bfloat*       K  [[buffer(4)]],
    device bfloat*       V  [[buffer(5)]],
    constant DsparkPrepArgs& a [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  device const bfloat* src = X + ulong(row) * a.stride + (is_q ? a.q_off : a.k_off) + ulong(head) * 64u;
  device const bfloat* w = is_q ? qw : kw;
  const uint p = a.pos0 + row;
  const ulong slot = p % a.ring;
  device bfloat* y = is_q ? (Q + (ulong(row) * a.heads + head) * 64u) : (K + (slot * a.kv_heads + head) * 64u);
  float v[2];
  float sum = 0.0f;
  for (uint j = 0u; j < 2u; ++j) {
    v[j] = float(src[lane + 32u * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 64.0f + a.eps);
  threadgroup float nrm[64];
  for (uint j = 0u; j < 2u; ++j) nrm[lane + 32u * j] = float(bfloat(float(w[lane + 32u * j]) * float(bfloat(v[j] * inv))));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0u; j < 2u; ++j) {
    const uint d = lane + 32u * j;
    const uint i = d & 31u;
    const float angle = float(p) * (1.0f / precise::pow(a.theta, float(2u * i) / 64.0f));
    const float c = float(bfloat(precise::cos(angle))), s = float(bfloat(precise::sin(angle)));
    const float rot = d < 32u ? -nrm[d + 32u] : nrm[d - 32u];
    y[d] = bfloat(float(bfloat(nrm[d] * c)) + float(bfloat(rot * s)));
  }
  if (is_q) return;
  device const bfloat* vs = X + ulong(row) * a.stride + a.v_off + ulong(head) * 64u;
  device bfloat* vd = V + (slot * a.kv_heads + head) * 64u;
  for (uint j = 0u; j < 2u; ++j) vd[lane + 32u * j] = vs[lane + 32u * j];
}

struct DsparkVecArgs { uint rows, pos0, heads, kv_heads, blocks, first, hi, window, ring; float scale; uint causal; };

// GQA sliding-window split-K attention (head_dim=64): Grid (kv_heads, rows, blocks), TG (32, heads/kv_heads, 1).
kernel void k3_dspark_vec64(
    device const bfloat* Q  [[buffer(0)]],
    device const bfloat* K  [[buffer(1)]],
    device const bfloat* V  [[buffer(2)]],
    device float*        PM [[buffer(3)]],
    device float*        PL [[buffer(4)]],
    device float*        PO [[buffer(5)]],
    constant DsparkVecArgs& a [[buffer(6)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  g    [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, row = tg.y, z = tg.z;
  const uint G = a.heads / a.kv_heads;
  const uint head = kv * G + g;
  const ulong slot = (ulong(head) * a.rows + row) * a.blocks + z;
  const uint p = a.pos0 + row;
  const uint lo = p + 1u > a.window ? p + 1u - a.window : 0u;
  const uint blk = a.first + z;
  const uint hi = a.causal ? min(a.hi, p + 1u) : a.hi;
  const uint from = max(lo, blk * 128u), to = min(hi, blk * 128u + 128u);
  if (from >= to) {
    if (lane == 0u) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    *(device float2*)(PO + slot * 64u + 2u * lane) = float2(0.0f);
    return;
  }
  const ulong ld = ulong(a.kv_heads) * 64u;
  const float2 qv = a.scale * float2(*(device const bfloat2*)(Q + (ulong(row) * a.heads + head) * 64u + 2u * lane));
  float2 acc = float2(0.0f);
  float top = -INFINITY, mass = 0.0f;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    float2 vr[4];
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = (i0 + u) < to;
      const ulong at = ulong((live ? (i0 + u) : from) % a.ring) * ld + kv * 64u + 2u * lane;
      vr[u] = float2(*(device const bfloat2*)(V + at));
      const float sc = simd_sum(dot(qv, float2(*(device const bfloat2*)(K + at))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = fast::exp(top - peak);
    mass *= rescale;
    acc *= rescale;
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
      const float w = fast::exp(score[u] - peak);
      mass += w;
      acc += w * vr[u];
    }
    top = peak;
  }
  if (lane == 0u) { PM[slot] = top; PL[slot] = mass; }
  *(device float2*)(PO + slot * 64u + 2u * lane) = acc;
}

struct DsparkMergeArgs { uint rows, heads, blocks; };

kernel void k3_dspark_merge64(
    device const float* PM [[buffer(0)]],
    device const float* PL [[buffer(1)]],
    device const float* PO [[buffer(2)]],
    device bfloat*      O  [[buffer(3)]],
    constant DsparkMergeArgs& a [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  const ulong at = ulong(head) * a.rows + row;
  device const float* ms = PM + at * a.blocks;
  device const float* ls = PL + at * a.blocks;
  float top = -INFINITY;
  for (uint b = lane; b < a.blocks; b += 32u) top = max(top, ms[b]);
  top = simd_max(top);
  float total = 0.0f;
  float2 acc = float2(0.0f);
  for (uint b = 0u; b < a.blocks; ++b) {
    if (ls[b] <= 0.0f) continue;
    const float f = fast::exp(ms[b] - top);
    total += ls[b] * f;
    acc += f * *(device const float2*)(PO + (at * a.blocks + b) * 64u + 2u * lane);
  }
  acc /= total;
  *(device bfloat2*)(O + (ulong(row) * a.heads + head) * 64u + 2u * lane) = bfloat2(acc);
}

struct DsparkSiluArgs { uint rows, width; };

kernel void k3_dspark_silu(
    device const bfloat* GU [[buffer(0)]],
    device bfloat*       A  [[buffer(1)]],
    constant DsparkSiluArgs& a [[buffer(2)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const ulong at = ulong(p.y) * 2u * a.width + p.x;
  const float g = float(GU[at]);
  const float e = precise::exp(-fabs(g)), y = 1.0f / (1.0f + e);
  const float s = g < 0.0f ? e * y : y;
  A[ulong(p.y) * a.width + p.x] = bfloat(float(bfloat(g * s)) * float(GU[at + a.width]));
}

struct DsparkTopkArgs { uint n, stride, chunks, from_ids; };

inline bool k3_dspark_before(float a, uint ia, float b, uint ib) { return a > b || (a == b && ia < ib); }

kernel void k3_dspark_topk(
    device const bfloat* L    [[buffer(0)]],
    device const float*  VIN  [[buffer(1)]],
    device const uint*   IIN  [[buffer(2)]],
    device float*        VOUT [[buffer(3)]],
    device uint*         IOUT [[buffer(4)]],
    constant DsparkTopkArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]]) {
  threadgroup float v[2048];
  threadgroup uint id[2048];
  const uint row = tg.y, chunk = tg.x;
  for (uint i = t; i < 2048u; i += 1024u) {
    const uint at = chunk * 2048u + i;
    if (at < a.n) {
      const ulong src = ulong(row) * a.stride + at;
      v[i] = a.from_ids ? VIN[src] : float(L[src]);
      id[i] = a.from_ids ? IIN[src] : at;
    } else {
      v[i] = -INFINITY;
      id[i] = 0xFFFFFFFFu;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2u; k <= 2048u; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      for (uint i = t; i < 2048u; i += 1024u) {
        const uint l = i ^ j;
        if (l > i) {
          const bool down = (i & k) == 0u;
          const bool swp = down ? k3_dspark_before(v[l], id[l], v[i], id[i])
                                : k3_dspark_before(v[i], id[i], v[l], id[l]);
          if (swp) {
            const float tv = v[i]; v[i] = v[l]; v[l] = tv;
            const uint ti = id[i]; id[i] = id[l]; id[l] = ti;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (t < 32u) {
    VOUT[(ulong(row) * a.chunks + chunk) * 32u + t] = v[t];
    IOUT[(ulong(row) * a.chunks + chunk) * 32u + t] = id[t];
  }
}

struct DsparkWalkArgs { uint slots, rank, top, vocab, stride, hidden; };

// Vanilla Markov head walk (arbitrary rank multiple of 256, e.g. rank=512!) + confidence head.
// One threadgroup of 256 threads (8 simdgroups).
kernel void k3_dspark_mwalk(
    device const float*  UV   [[buffer(0)]],
    device const uint*   UI   [[buffer(1)]],
    device const bfloat* H    [[buffer(2)]],
    device const bfloat* W1   [[buffer(3)]],
    device const bfloat* W2   [[buffer(4)]],
    device const bfloat* CW   [[buffer(5)]],
    device const bfloat* CB   [[buffer(6)]],
    device uint*         seq  [[buffer(7)]],
    device float*        conf [[buffer(8)]],
    constant DsparkWalkArgs& a [[buffer(9)]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8][32];
  threadgroup float cpart[8];
  threadgroup uint prev;
  if (t == 0u) prev = seq[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0u; e < a.slots; ++e) {
    // Confidence head: [h_e (hidden), w1[prev] (rank)] . cw + cb
    float cs = 0.0f;
    for (uint i = t; i < a.hidden; i += 256u)
      cs = fma(float(H[ulong(e) * a.hidden + i]), float(CW[i]), cs);
    for (uint r = t; r < a.rank; r += 256u)
      cs = fma(float(W1[ulong(prev) * a.rank + r]), float(CW[a.hidden + r]), cs);
    cs = simd_sum(cs);
    if (lane == 0u) cpart[sg] = cs;

    // Markov bias over top-32 candidates: sum_r W1[prev, r] * W2[cand, r]
    for (uint c = 0u; c < a.top; ++c) {
      const uint cand = min(UI[e * a.stride + c], a.vocab - 1u);
      float s = 0.0f;
      for (uint r = t; r < a.rank; r += 256u)
        s = fma(float(W1[ulong(prev) * a.rank + r]), float(W2[ulong(cand) * a.rank + r]), s);
      s = simd_sum(s);
      if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float best = -INFINITY;
      uint bi = 0u;
      for (uint c = 0u; c < a.top; ++c) {
        float s = 0.0f;
        for (uint k = 0u; k < 8u; ++k) s += part[k][c];
        s = float(bfloat(UV[e * a.stride + c] + float(bfloat(s))));
        if (UI[e * a.stride + c] < a.vocab && s > best) { best = s; bi = c; }
      }
      float z = float(CB[0]);
      for (uint k = 0u; k < 8u; ++k) z += cpart[k];
      conf[e] = 1.0f / (1.0f + exp(-z));
      prev = UI[e * a.stride + bi];
      seq[1u + e] = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
