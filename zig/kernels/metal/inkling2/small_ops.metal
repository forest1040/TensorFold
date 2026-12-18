#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

// Inkling 2 Small (H=4608, E=384, 8 blocks/taps) Metal glue and runtime ops; FP32 serial reductions.
constant float INK2_SMALL_EPS = 1e-6f;
constant float INK2_SMALL_AR_SCALE = 0x1.e2b7dep-7f; // binary32(1 / sqrt(4608))
constant uint INK2_SMALL_H = 4608u;
constant uint INK2_SMALL_EXPERTS = 384u;
constant uint INK2_SMALL_BLOCKS = 8u;
constant uint INK2_SMALL_TAPS = 8u;

inline float ink2s_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline float ink2s_cap(float x, float c) {
  return c * precise::tanh(precise::divide(x, c));
}

inline float ink2s_value(const device bfloat* blocks, const device float* partial,
                         uint source, uint sources, uint d) {
  return source + 1u == sources ? partial[d] : float(blocks[size_t(source) * INK2_SMALL_H + d]);
}

// Two BF16 pairs of w and x multiplied and added to sum in column order.
inline float ink2s_pair(float sum, uint w, uint x) {
  sum += as_type<float>(w << 16u) * as_type<float>(x << 16u);
  return sum + as_type<float>(w & 0xffff0000u) * as_type<float>(x & 0xffff0000u);
}

// Serial FP32 dot over k columns (multiple of 32, 16-byte aligned) using batched 16-byte loads.
inline float ink2s_chain(const device bfloat* w, const device bfloat* x, uint k) {
  float sum = 0.0f;
  for (uint d = 0u; d < k; d += 32u) {
    uint4 a[4], b[4];
    for (uint i = 0u; i < 4u; ++i) {
      a[i] = *(const device uint4*)(w + d + 8u * i);
      b[i] = *(const device uint4*)(x + d + 8u * i);
    }
    for (uint i = 0u; i < 4u; ++i) {
      sum = ink2s_pair(sum, a[i].x, b[i].x);
      sum = ink2s_pair(sum, a[i].y, b[i].y);
      sum = ink2s_pair(sum, a[i].z, b[i].z);
      sum = ink2s_pair(sum, a[i].w, b[i].w);
    }
  }
  return sum;
}

struct InkSmallEmbedArgs { uint rows; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_embed_norm(
    const device uint* ids [[buffer(0)]], const device bfloat* table [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant InkSmallEmbedArgs& a [[buffer(4)]], uint t [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device bfloat* x = table + size_t(ids[row]) * INK2_SMALL_H;
  float part = 0.0f;
  for (uint d = t; d < INK2_SMALL_H; d += 256u) { const float v = float(x[d]); part += v * v; }
  threadgroup float red[8], inverse;
  const float reduced = simd_sum(part);
  if (lane == 0u) red[t / 32u] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float total = 0.0f;
    for (uint j = 0u; j < 8u; ++j) total += red[j];
    inverse = precise::rsqrt(precise::divide(total, float(INK2_SMALL_H)) + INK2_SMALL_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = t; d < INK2_SMALL_H; d += 256u)
    out[size_t(row) * INK2_SMALL_H + d] = bfloat(float(weight[d]) * (float(x[d]) * inverse));
}

struct InkSmallARArgs { uint sources, queries, rows, blocks_stride, partial_stride, out_stride; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_ar(
    const device bfloat* blocks_base [[buffer(0)]], const device float* partial_base [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float* out_base [[buffer(3)]],
    constant InkSmallARArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint q = at.x, row = at.y;
  if (q >= a.queries || row >= a.rows || a.sources == 0u || a.sources > 9u) return;
  const device bfloat* blocks = blocks_base + size_t(row) * a.blocks_stride;
  const device float* partial = partial_base + size_t(row) * a.partial_stride;
  device float* out = out_base + size_t(row) * a.out_stride;
  threadgroup float red[2 * 9 * 8], means[9], weights[9];
  for (uint s = 0u; s < a.sources; ++s) {
    float ss = 0.0f;
    for (uint d = t; d < INK2_SMALL_H; d += 256u) {
      const float x = ink2s_value(blocks, partial, s, a.sources, d);
      ss += x * x;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) for (uint s = 0u; s < a.sources; ++s) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
    means[s] = precise::rsqrt(precise::divide(ss, float(INK2_SMALL_H)) + INK2_SMALL_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* dots = red + 72;
  for (uint s = 0u; s < a.sources; ++s) {
    float dot = 0.0f;
    for (uint d = t; d < INK2_SMALL_H; d += 256u) {
      const float z = ink2s_value(blocks, partial, s, a.sources, d) * means[s];
      dot += queries[size_t(q) * INK2_SMALL_H + d] * z;
    }
    const float reduced = simd_sum(dot);
    if (lane == 0u) dots[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      float dot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot += dots[s * 8u + j];
      weights[s] = dot * INK2_SMALL_AR_SCALE;
      peak = max(peak, weights[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) { weights[s] = precise::exp(weights[s] - peak); den += weights[s]; }
    for (uint s = 0u; s < a.sources; ++s) weights[s] = precise::divide(weights[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = t; d < INK2_SMALL_H; d += 256u) {
    float acc = 0.0f;
    for (uint s = 0u; s < a.sources; ++s)
      acc += weights[s] * (ink2s_value(blocks, partial, s, a.sources, d) * means[s]);
    out[size_t(q) * INK2_SMALL_H + d] = acc;
  }
}

struct InkSmallConvArgs { uint rows, channels; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_conv_dynamic(
    const device bfloat* taps [[buffer(0)]], const device bfloat* input [[buffer(1)]],
    const device bfloat* static_w [[buffer(2)]], const device bfloat* projection [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkSmallConvArgs& a [[buffer(5)]],
    uint t [[thread_position_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
  if (r >= a.rows) return;
  threadgroup float projected[32];
  if (t < 32u) {
    projected[t] = float(bfloat(ink2s_chain(projection + size_t(t) * INK2_SMALL_H,
                                            input + size_t(r) * INK2_SMALL_H, INK2_SMALL_H)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = t; c < a.channels; c += 256u) {
    float sum = float(taps[size_t(r + 3u) * a.channels + c]);
    for (uint lag = 0u; lag < 4u; ++lag) {
      const float w = float(static_w[lag * a.channels + c]) + projected[4u * (c / 128u) + lag];
      sum += w * float(taps[size_t(r + 3u - lag) * a.channels + c]);
    }
    out[size_t(r) * a.channels + c] = bfloat(precise::divide(sum, 3.0f));
  }
}

struct InkSmallRouteArgs { uint rows; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_router(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]], device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]], constant InkSmallRouteArgs& a [[buffer(5)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
  if (row >= a.rows) return;
  threadgroup float scores[INK2_SMALL_EXPERTS], key[INK2_SMALL_EXPERTS], chosen[8];
  threadgroup uint picked[8], selected[INK2_SMALL_EXPERTS], any_nan;
  for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) {
    scores[e] = ink2s_sigmoid(ink2s_chain(weight + size_t(e) * INK2_SMALL_H,
                                          x + size_t(row) * INK2_SMALL_H, INK2_SMALL_H));
    key[e] = scores[e] + bias[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Ranks 0 to 7 by (key descending, index ascending) match the serial scan; any NaN key runs the scan.
  bool saw_nan = false;
  for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) {
    uint rank = 0u;
    for (uint f = 0u; f < INK2_SMALL_EXPERTS; ++f) {
      saw_nan = saw_nan || isnan(key[f]);
      rank += (key[f] > key[e] || (key[f] == key[e] && f < e)) ? 1u : 0u;
    }
    selected[e] = rank < 8u ? 1u : 0u;
  }
  if (t == 0u) any_nan = saw_nan ? 1u : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (any_nan != 0u) {
    if (t == 0u) {
      bool used[INK2_SMALL_EXPERTS] = {};
      for (uint j = 0u; j < 8u; ++j) {
        uint best = INK2_SMALL_EXPERTS;
        for (uint e = 0u; e < INK2_SMALL_EXPERTS; ++e) if (!used[e]) {
          if (best == INK2_SMALL_EXPERTS || key[e] > key[best]) best = e;
        }
        used[best] = true; picked[j] = best; chosen[j] = scores[best];
      }
      for (uint j = 1u; j < 8u; ++j) {
        uint id = picked[j]; float score = chosen[j]; uint k = j;
        while (k > 0u && picked[k - 1u] > id) { picked[k] = picked[k - 1u]; chosen[k] = chosen[k - 1u]; --k; }
        picked[k] = id; chosen[k] = score;
      }
    }
  } else {
    for (uint e = t; e < INK2_SMALL_EXPERTS; e += 256u) if (selected[e] != 0u) {
      uint at = 0u;
      for (uint f = 0u; f < e; ++f) at += selected[f];
      picked[at] = e; chosen[at] = scores[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8u) {
    float den = 1e-20f;
    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    ids[row * 8u + t] = picked[t];
    weights[row * 8u + t] = precise::divide(chosen[t], den) * 8.0f;
  }
}

struct InkSmallLogitArgs { uint rows, vocab; };
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_small_logits(
    const device bfloat* h [[buffer(0)]], const device bfloat* unembed [[buffer(1)]],
    device float* out [[buffer(2)]], constant InkSmallLogitArgs& a [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint v = at.x, r = at.y;
  if (v >= a.vocab || r >= a.rows) return;
  const float dot = ink2s_chain(unembed + size_t(v) * INK2_SMALL_H,
                                h + size_t(r) * INK2_SMALL_H, INK2_SMALL_H);
  out[size_t(r) * a.vocab + v] = ink2s_cap(float(bfloat(dot)), 30.0f);
}

struct InkSmallRuntimeArgs { uint count, boundary; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_attention_partial(
    const device bfloat* p [[buffer(0)]], const device bfloat* x [[buffer(1)]],
    device bfloat* blocks [[buffer(2)]], device float* t [[buffer(3)]],
    constant InkSmallRuntimeArgs& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.count) return;
  const uint row = i / INK2_SMALL_H, d = i % INK2_SMALL_H;
  t[i] = a.boundary ? float(x[i]) : float(p[i]) + float(x[i]);
  if (a.boundary) blocks[size_t(row) * INK2_SMALL_BLOCKS * INK2_SMALL_H + (a.boundary - 1u) * INK2_SMALL_H + d] = p[i];
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_capture_tap(
    const device bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]],
    constant InkSmallRuntimeArgs& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= a.count) return;
  const uint row = i / INK2_SMALL_H, d = i % INK2_SMALL_H;
  y[size_t(row) * INK2_SMALL_TAPS * INK2_SMALL_H + a.boundary * INK2_SMALL_H + d] = x[i];
}

// ============================================================================
// SiOQ v0.8 Fast Small Kernels (parallel router, fused AR+norm, fused conv/commit)
// ============================================================================

// 1a. Coalesced 96-TG x rows parallel router score projection (4 simdgroups/TG, 1 simdgroup/expert).
//     Each lane reads 18 uint4 (144 bf16) coalesced across H=4608, simd_sum -> sigmoid.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_small_route_scores(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkSmallRouteArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint e = tg.x * 4u + sg;
  const uint row = tg.y;
  if (e >= INK2_SMALL_EXPERTS || row >= a.rows) return;
  const device uint4* wx = (const device uint4*)(weight + size_t(e) * INK2_SMALL_H);
  const device uint4* xx = (const device uint4*)(x + size_t(row) * INK2_SMALL_H);
  // 4608 bf16 = 576 uint4; 576 / 32 = 18 uint4 per lane.
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint i = lane; i < 576u; i += 32u) {
    const uint4 wv = wx[i];
    const uint4 xv = xx[i];
    acc0 = fma(as_type<float>(wv.x << 16u), as_type<float>(xv.x << 16u), acc0);
    acc1 = fma(as_type<float>(wv.x & 0xffff0000u), as_type<float>(xv.x & 0xffff0000u), acc1);
    acc0 = fma(as_type<float>(wv.y << 16u), as_type<float>(xv.y << 16u), acc0);
    acc1 = fma(as_type<float>(wv.y & 0xffff0000u), as_type<float>(xv.y & 0xffff0000u), acc1);
    acc0 = fma(as_type<float>(wv.z << 16u), as_type<float>(xv.z << 16u), acc0);
    acc1 = fma(as_type<float>(wv.z & 0xffff0000u), as_type<float>(xv.z & 0xffff0000u), acc1);
    acc0 = fma(as_type<float>(wv.w << 16u), as_type<float>(xv.w << 16u), acc0);
    acc1 = fma(as_type<float>(wv.w & 0xffff0000u), as_type<float>(xv.w & 0xffff0000u), acc1);
  }
  const float dot = simd_sum(acc0 + acc1);
  if (lane == 0u) scores[size_t(row) * INK2_SMALL_EXPERTS + e] = ink2s_sigmoid(dot);
}

// 1b. Per-lane register top-8 selection (DankAttn #10 pattern): 1 simdgroup (32 lanes) per row,
//     12 experts per lane (32 * 12 = 384). Exact (key descending, index ascending), ascending id output.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_small_route_select(
    const device float* scores [[buffer(0)]], const device float* bias [[buffer(1)]],
    device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
    constant InkSmallRouteArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device float* srow = scores + size_t(row) * INK2_SMALL_EXPERTS;
  float lk[12], ls[12];
  bool used[12];
  bool any_nan = false;
  for (uint j = 0u; j < 12u; ++j) {
    const uint e = j * 32u + lane;
    const float sc = srow[e];
    const float kv = sc + bias[e];
    ls[j] = sc;
    lk[j] = kv;
    used[j] = false;
    any_nan = any_nan || isnan(kv);
  }
  uint picked[8];
  float chosen[8];
  if (simd_any(any_nan)) {
    // Fallback on NaN matches serial scan exactly.
    if (lane == 0u) {
      bool uall[INK2_SMALL_EXPERTS] = {};
      for (uint k = 0u; k < 8u; ++k) {
        uint best = INK2_SMALL_EXPERTS;
        for (uint e = 0u; e < INK2_SMALL_EXPERTS; ++e) if (!uall[e]) {
          if (best == INK2_SMALL_EXPERTS || (srow[e] + bias[e]) > (srow[best] + bias[best])) best = e;
        }
        uall[best] = true; picked[k] = best; chosen[k] = srow[best];
      }
    }
  } else {
    for (uint k = 0u; k < 8u; ++k) {
      float best_k = -INFINITY;
      uint best_j = 12u;
      for (uint j = 0u; j < 12u; ++j) {
        if (!used[j] && (best_j == 12u || lk[j] > best_k)) {
          best_k = lk[j];
          best_j = j;
        }
      }
      const float gmax = simd_max(best_k);
      const uint cand_e = (best_j < 12u && best_k == gmax) ? (best_j * 32u + lane) : INK2_SMALL_EXPERTS;
      const uint win_e = simd_min(cand_e);
      const uint win_lane = win_e & 31u;
      const uint win_j = win_e >> 5u;
      const float win_s = simd_shuffle((best_j == win_j) ? ls[win_j] : 0.0f, win_lane);
      if (lane == win_lane) used[win_j] = true;
      picked[k] = win_e;
      chosen[k] = win_s;
    }
  }
  if (lane == 0u) {
    for (uint j = 1u; j < 8u; ++j) {
      const uint id = picked[j];
      const float sc = chosen[j];
      uint kk = j;
      while (kk > 0u && picked[kk - 1u] > id) {
        picked[kk] = picked[kk - 1u];
        chosen[kk] = chosen[kk - 1u];
        --kk;
      }
      picked[kk] = id;
      chosen[kk] = sc;
    }
    float den = 1e-20f;
    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    for (uint j = 0u; j < 8u; ++j) {
      ids[size_t(row) * 8u + j] = picked[j];
      weights[size_t(row) * 8u + j] = precise::divide(chosen[j], den) * 8.0f;
    }
  }
}

// 2. Fused AR + RMSNorm with cached block_inv_rms (H=4608 = 18 * 256, max 9 sources = 8 blocks + partial).
inline float ink2s_inv_rms(float ss, uint t, uint lane, threadgroup float* red) {
  const float reduced = simd_sum(ss);
  if (lane == 0u) red[t >> 5u] = reduced;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint j = 0u; j < 8u; ++j) total += red[j];
  return precise::rsqrt(precise::divide(total, float(INK2_SMALL_H)) + INK2_SMALL_EPS);
}

inline void ink2s_ar_softmax(uint sources, uint t, threadgroup float* dots, threadgroup float* weights) {
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < sources; ++s) {
      float dot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot += dots[s * 8u + j];
      weights[s] = INK2_SMALL_AR_SCALE * dot;
      peak = max(peak, weights[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < sources; ++s) { weights[s] = precise::exp(weights[s] - peak); den += weights[s]; }
    for (uint s = 0u; s < sources; ++s) weights[s] = precise::divide(weights[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float ink2s_reg_val(
    const device bfloat* blocks, const thread float* partial_regs,
    const thread bfloat* override_bf, uint override_slot,
    uint s, uint sources, uint k, uint d) {
  if (s + 1u == sources) return partial_regs[k];
  if (s == override_slot) return float(override_bf[k]);
  return float(blocks[size_t(s) * INK2_SMALL_H + d]);
}

inline void ink2s_ar_norm_regs(
    const device bfloat* blocks, const thread float* partial_regs,
    const thread bfloat* override_bf, uint override_slot,
    const device float* query, const device bfloat* norm_w, device bfloat* out,
    uint sources, uint t, uint lane,
    threadgroup float* dots, threadgroup float* means, threadgroup float* weights, threadgroup float* norm_red) {
  for (uint s = 0u; s < sources; ++s) {
    float dot = 0.0f;
    for (uint k = 0u; k < 18u; ++k) {
      const uint d = t + k * 256u;
      const float z = ink2s_reg_val(blocks, partial_regs, override_bf, override_slot, s, sources, k, d) * means[s];
      dot += query[d] * z;
    }
    const float reduced = simd_sum(dot);
    if (lane == 0u) dots[s * 8u + (t >> 5u)] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ink2s_ar_softmax(sources, t, dots, weights);
  float vals[18];
  float ss = 0.0f;
  for (uint k = 0u; k < 18u; ++k) {
    const uint d = t + k * 256u;
    float acc = 0.0f;
    for (uint s = 0u; s < sources; ++s)
      acc += weights[s] * (ink2s_reg_val(blocks, partial_regs, override_bf, override_slot, s, sources, k, d) * means[s]);
    vals[k] = acc;
    ss = fma(acc, acc, ss);
  }
  const float inv = ink2s_inv_rms(ss, t, lane, norm_red);
  for (uint k = 0u; k < 18u; ++k) {
    const uint d = t + k * 256u;
    out[d] = bfloat(float(norm_w[d]) * (vals[k] * inv));
  }
}

struct InkSmallAttnPartialArNormArgs { uint rows, sources, boundary; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_attn_partial_ar_norm(
    const device bfloat* p [[buffer(0)]], const device bfloat* attn_conv [[buffer(1)]],
    device bfloat* blocks [[buffer(2)]], device float* block_inv_rms [[buffer(3)]],
    device float* partial [[buffer(4)]], const device float* query [[buffer(5)]],
    const device bfloat* norm_w [[buffer(6)]], device bfloat* out [[buffer(7)]],
    constant InkSmallAttnPartialArNormArgs& a [[buffer(8)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 9u || a.boundary > 8u) return;
  const device bfloat* p_row = p + size_t(row) * INK2_SMALL_H;
  const device bfloat* x_row = attn_conv + size_t(row) * INK2_SMALL_H;
  device bfloat* blocks_row = blocks + size_t(row) * INK2_SMALL_BLOCKS * INK2_SMALL_H;
  device float* inv_row = block_inv_rms + size_t(row) * INK2_SMALL_BLOCKS;
  device float* partial_row = partial + size_t(row) * INK2_SMALL_H;
  device bfloat* out_row = out + size_t(row) * INK2_SMALL_H;
  float partial_regs[18];
  bfloat p_bf[18];
  float part_ss = 0.0f, block_ss = 0.0f;
  for (uint k = 0u; k < 18u; ++k) {
    const uint d = t + k * 256u;
    const float x = float(x_row[d]);
    float val;
    if (a.boundary != 0u) {
      const bfloat pb = p_row[d];
      p_bf[k] = pb;
      blocks_row[size_t(a.boundary - 1u) * INK2_SMALL_H + d] = pb;
      const float pv = float(pb);
      block_ss += pv * pv;
      val = x;
    } else {
      val = float(p_row[d]) + x;
    }
    partial_row[d] = val;
    partial_regs[k] = val;
    part_ss += val * val;
  }
  threadgroup float red[8], block_red[8], dots[9 * 8], means[9], weights[9];
  if (t + 1u < a.sources && !(a.boundary != 0u && t == a.boundary - 1u)) means[t] = inv_row[t];
  const float part_inv = ink2s_inv_rms(part_ss, t, lane, red);
  float block_inv = 0.0f;
  if (a.boundary != 0u) block_inv = ink2s_inv_rms(block_ss, t, lane, block_red);
  if (t == 0u) {
    if (a.boundary != 0u) {
      inv_row[a.boundary - 1u] = block_inv;
      if (a.boundary < a.sources) means[a.boundary - 1u] = block_inv;
    }
    means[a.sources - 1u] = part_inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint override_slot = a.boundary != 0u ? (a.boundary - 1u) : 9u;
  ink2s_ar_norm_regs(blocks_row, partial_regs, p_bf, override_slot, query, norm_w, out_row, a.sources, t, lane, dots, means, weights, red);
}

struct InkSmallMlpPartialArNormArgs { uint rows, sources; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_mlp_partial_ar_norm(
    const device float* partial_in [[buffer(0)]], const device bfloat* mlp_conv [[buffer(1)]],
    const device bfloat* blocks [[buffer(2)]], const device float* block_inv_rms [[buffer(3)]],
    const device float* query [[buffer(4)]], const device bfloat* norm_w [[buffer(5)]],
    device bfloat* p_out [[buffer(6)]], device float* partial_out [[buffer(7)]],
    device bfloat* norm_out [[buffer(8)]], constant InkSmallMlpPartialArNormArgs& a [[buffer(9)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 9u) return;
  const device float* pin = partial_in + size_t(row) * INK2_SMALL_H;
  const device bfloat* conv = mlp_conv + size_t(row) * INK2_SMALL_H;
  const device bfloat* blocks_row = blocks + size_t(row) * INK2_SMALL_BLOCKS * INK2_SMALL_H;
  const device float* inv_row = block_inv_rms + size_t(row) * INK2_SMALL_BLOCKS;
  device bfloat* p_row = p_out + size_t(row) * INK2_SMALL_H;
  device float* pout_row = partial_out + size_t(row) * INK2_SMALL_H;
  device bfloat* out_row = norm_out + size_t(row) * INK2_SMALL_H;
  float partial_regs[18];
  bfloat dummy[18];
  float part_ss = 0.0f;
  for (uint k = 0u; k < 18u; ++k) {
    const uint d = t + k * 256u;
    const bfloat next_p = bfloat(pin[d] + float(conv[d]));
    const float widened = float(next_p);
    p_row[d] = next_p;
    pout_row[d] = widened;
    partial_regs[k] = widened;
    part_ss += widened * widened;
  }
  threadgroup float red[8], dots[9 * 8], means[9], weights[9];
  if (t + 1u < a.sources) means[t] = inv_row[t];
  const float inv = ink2s_inv_rms(part_ss, t, lane, red);
  if (t == 0u) means[a.sources - 1u] = inv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ink2s_ar_norm_regs(blocks_row, partial_regs, dummy, 9u, query, norm_w, out_row, a.sources, t, lane, dots, means, weights, red);
}

// Same for global layers: fuses mlp_partial + next_widen + 3x AR (q/k/v) + 3x RMSNorm into 1 kernel!
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_mlp_partial_ar3_norm(
    const device float* partial_in [[buffer(0)]], const device bfloat* mlp_conv [[buffer(1)]],
    const device bfloat* blocks [[buffer(2)]], const device float* block_inv_rms [[buffer(3)]],
    const device float* queries [[buffer(4)]],
    const device bfloat* q_norm_w [[buffer(5)]], const device bfloat* k_norm_w [[buffer(6)]], const device bfloat* v_norm_w [[buffer(7)]],
    device bfloat* p_out [[buffer(8)]], device float* partial_out [[buffer(9)]],
    device bfloat* q_out [[buffer(10)]], device bfloat* k_out [[buffer(11)]], device bfloat* v_out [[buffer(12)]],
    constant InkSmallMlpPartialArNormArgs& a [[buffer(13)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.sources == 0u || a.sources > 9u) return;
  const device float* pin = partial_in + size_t(row) * INK2_SMALL_H;
  const device bfloat* conv = mlp_conv + size_t(row) * INK2_SMALL_H;
  const device bfloat* blocks_row = blocks + size_t(row) * INK2_SMALL_BLOCKS * INK2_SMALL_H;
  const device float* inv_row = block_inv_rms + size_t(row) * INK2_SMALL_BLOCKS;
  device bfloat* p_row = p_out + size_t(row) * INK2_SMALL_H;
  device float* pout_row = partial_out + size_t(row) * INK2_SMALL_H;
  float partial_regs[18];
  bfloat dummy[18];
  float part_ss = 0.0f;
  for (uint k = 0u; k < 18u; ++k) {
    const uint d = t + k * 256u;
    const bfloat next_p = bfloat(pin[d] + float(conv[d]));
    const float widened = float(next_p);
    p_row[d] = next_p;
    pout_row[d] = widened;
    partial_regs[k] = widened;
    part_ss += widened * widened;
  }
  threadgroup float red[8], dots[9 * 8], means[9], weights[9];
  if (t + 1u < a.sources) means[t] = inv_row[t];
  const float inv = ink2s_inv_rms(part_ss, t, lane, red);
  if (t == 0u) means[a.sources - 1u] = inv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ink2s_ar_norm_regs(blocks_row, partial_regs, dummy, 9u, queries, q_norm_w, q_out + size_t(row) * INK2_SMALL_H, a.sources, t, lane, dots, means, weights, red);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ink2s_ar_norm_regs(blocks_row, partial_regs, dummy, 9u, queries + INK2_SMALL_H, k_norm_w, k_out + size_t(row) * INK2_SMALL_H, a.sources, t, lane, dots, means, weights, red);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ink2s_ar_norm_regs(blocks_row, partial_regs, dummy, 9u, queries + 2u * INK2_SMALL_H, v_norm_w, v_out + size_t(row) * INK2_SMALL_H, a.sources, t, lane, dots, means, weights, red);
}

// 3a. Fused stage + static conv for a single segment (eliminates 2 copyBf16 + barrier + convStatic!).
struct InkSmallStageConvArgs { uint rows, channels; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_stage_conv_static(
    const device bfloat* hist [[buffer(0)]], const device bfloat* raw [[buffer(1)]],
    device bfloat* staged [[buffer(2)]], const device bfloat* weight [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant InkSmallStageConvArgs& a [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= a.channels) return;
  const size_t w = a.channels;
  bfloat t0 = hist[c];
  bfloat t1 = hist[w + c];
  bfloat t2 = hist[2u * w + c];
  staged[c] = t0;
  staged[w + c] = t1;
  staged[2u * w + c] = t2;
  const float w0 = float(weight[c * 4u + 0u]);
  const float w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]);
  const float w3 = float(weight[c * 4u + 3u]);
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < a.rows; ++r) {
    const bfloat t3 = raw[size_t(r) * w + c];
    staged[size_t(3u + r) * w + c] = t3;
    float sum = float(t3);
    sum += w0 * float(t0);
    sum += w1 * float(t1);
    sum += w2 * float(t2);
    sum += w3 * float(t3);
    out[size_t(r) * w + c] = bfloat(precise::divide(sum, norm));
    t0 = t1;
    t1 = t2;
    t2 = t3;
  }
}

// 3b. Fused K+V conv history+raw staging (eliminates 4 copyBf16 dispatches -> 1!).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_stage_conv_kv(
    const device bfloat* k_hist [[buffer(0)]], const device bfloat* k_raw [[buffer(1)]], device bfloat* k_staged [[buffer(2)]],
    const device bfloat* v_hist [[buffer(3)]], const device bfloat* v_raw [[buffer(4)]], device bfloat* v_staged [[buffer(5)]],
    constant InkSmallStageConvArgs& a [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
  const uint total = 2u * a.channels;
  if (tid >= total) return;
  const bool is_v = tid >= a.channels;
  const uint c = is_v ? (tid - a.channels) : tid;
  const size_t w = a.channels;
  const device bfloat* hist = is_v ? v_hist : k_hist;
  const device bfloat* raw = is_v ? v_raw : k_raw;
  device bfloat* staged = is_v ? v_staged : k_staged;
  staged[c] = hist[c];
  staged[w + c] = hist[w + c];
  staged[2u * w + c] = hist[2u * w + c];
  for (uint r = 0u; r < a.rows; ++r) {
    staged[size_t(3u + r) * w + c] = raw[size_t(r) * w + c];
  }
}

// 3c. Single-kernel commitFullHistories for Small (48 slots x 3 x 11264 bf16 -> 1 kernel instead of 192!).
struct InkSmallCommitHistArgs { uint offset, slots, tap_rows; };
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_small_commit_histories(
    const device bfloat* taps [[buffer(0)]], device bfloat* conv [[buffer(1)]],
    constant InkSmallCommitHistArgs& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  // conv_widths = {1024, 1024, 4608, 4608}, sum = 11264, 3 * 11264 = 33792.
  const uint slot_elems = 3u * 11264u;
  if (i >= a.slots * slot_elems) return;
  const uint slot = i / slot_elems;
  const uint rem = i % slot_elems;
  uint w, prefix, local;
  if (rem < 3072u) {
    w = 1024u; prefix = 0u; local = rem;
  } else if (rem < 6144u) {
    w = 1024u; prefix = 1024u; local = rem - 3072u;
  } else if (rem < 19968u) {
    w = 4608u; prefix = 2048u; local = rem - 6144u;
  } else {
    w = 4608u; prefix = 6656u; local = rem - 19968u;
  }
  const uint row = local / w;
  const uint c = local % w;
  const size_t src = size_t(slot) * a.tap_rows * 11264u + size_t(a.tap_rows) * prefix + size_t(a.offset + row) * w + c;
  conv[i] = taps[src];
}
