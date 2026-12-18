//! Q8_g32 (symmetric int8 + fp16 scale per 32 elements = 136 B/row) Global-8 KV attention kernels for Inkling 2 Mini.
//! Keeps all 40 SWA layers untouched BF16; cuts 256K x 4 global KV from 32.0 GiB -> 17.0 GiB (< 42 GiB total wired RAM).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint D = 128, REL = 16, EXTENT = 1024, Q8_ROW = 136;
constant constexpr float LOG2E = 1.4426950408889634f;

struct InkSeg {
  int row0, n, p0, pad;
  long off;
};
struct InkBatchedSegQ8 {
  device uchar* k_cache;
  device uchar* v_cache;
  int row0, n, p0;
  uint ring;
};
struct InkPrepArgs {
  uint heads, kv_heads, ring, global;
  float qk_clip, rel_clip, floor_pos, alpha, eps;
};
struct InkAttnArgs {
  uint heads, kv_heads, ring, window, chunk, c0, chunks;
  float scale;
};

inline float ink_q8_warp_sum(float v) {
  for (uint o = 16; o; o >>= 1) v += simd_shuffle_xor(v, ushort(o));
  return v;
}
inline float ink_q8_clip_factor(float ss, float threshold) {
  return fmin(threshold / (precise::sqrt(ss) + 1e-6f), 1.0f);
}

inline void ink_q8_store_row(device uchar* row_p, float4 v, uint lane) {
  float am = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  am = max(am, simd_shuffle_xor(am, ushort(1)));
  am = max(am, simd_shuffle_xor(am, ushort(2)));
  am = max(am, simd_shuffle_xor(am, ushort(4)));
  const half sc = half(am * (1.0f / 127.0f));
  const float fsc = float(sc);
  const float inv = (fsc > 0.0f) ? (1.0f / fsc) : 0.0f;
  const char4 q = char4(
      char(int(clamp(rint(v.x * inv), -127.0f, 127.0f))),
      char(int(clamp(rint(v.y * inv), -127.0f, 127.0f))),
      char(int(clamp(rint(v.z * inv), -127.0f, 127.0f))),
      char(int(clamp(rint(v.w * inv), -127.0f, 127.0f))));
  *(device char4*)(row_p + lane * 4u) = q;
  if ((lane & 7u) == 0u) ((device half*)(row_p + 128u))[lane >> 3u] = sc;
}

inline float4 ink_q8_load4(const device uchar* row_p, uint lane) {
  const float sc = float(((const device half*)(row_p + 128u))[lane >> 3u]);
  return float4(*(const device char4*)(row_p + lane * 4u)) * sc;
}

inline void ink_prep_q8_impl(const device bfloat* q_raw, const device bfloat* k_raw, const device bfloat* v_raw,
    const device bfloat* rel_raw, const device bfloat* q_scale, const device bfloat* rel_scale,
    const device int* rpos, const device int* rseg, const device InkSeg* segs,
    device bfloat* q_out, device bfloat* rel_out, device uchar* kc, device uchar* vc,
    constant InkPrepArgs& a, uint2 tg, uint lane, bool tree) {
  const uint row = tg.x, unit = tg.y, pos = uint(rpos[row]);
  const float tau = a.global ? 1.0f + a.alpha * precise::log(max(float(pos + 1) / a.floor_pos, 1.0f)) : 1.0f;
  float x[4];
  if (unit < a.heads) {
    const size_t rh = size_t(row) * a.heads + unit;
    for (uint i = 0; i < 4; ++i) x[i] = float(q_raw[rh * D + lane * 4 + i]) * float(q_scale[unit * D + lane * 4 + i]);
    float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
    const float f = ink_q8_clip_factor(ink_q8_warp_sum(ss), a.qk_clip);
    for (uint i = 0; i < 4; ++i) {
      x[i] *= f;
      const bfloat once = bfloat(x[i]);
      q_out[rh * D + lane * 4 + i] = a.global ? bfloat(float(once) * tau) : once;
    }
    const float r = lane < REL ? float(rel_raw[rh * REL + lane]) * float(rel_scale[unit * REL + lane]) : 0.0f;
    const float rf = ink_q8_clip_factor(ink_q8_warp_sum(r * r), a.rel_clip);
    if (lane < REL) {
      const bfloat once = bfloat(r * rf);
      rel_out[rh * REL + lane] = a.global ? bfloat(float(once) * tau) : once;
    }
    return;
  }
  const bool key = unit < a.heads + a.kv_heads;
  const uint h = key ? unit - a.heads : unit - a.heads - a.kv_heads;
  const device bfloat* src = (key ? k_raw : v_raw) + (size_t(row) * a.kv_heads + h) * D;
  for (uint i = 0; i < 4; ++i) x[i] = float(src[lane * 4 + i]);
  const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
  const float scale = key ? ink_q8_clip_factor(ink_q8_warp_sum(ss), a.qk_clip)
                          : precise::rsqrt(ink_q8_warp_sum(ss) / float(D) + a.eps);
  const InkSeg s = segs[rseg[row]];
  const uint kv_pos = tree ? uint(s.p0) + row - uint(s.row0) : pos;
  device uchar* dst = (key ? kc : vc) + (size_t(h) * a.ring + kv_pos % a.ring) * Q8_ROW;
  const float4 v = float4(float(bfloat(x[0] * scale)), float(bfloat(x[1] * scale)),
                          float(bfloat(x[2] * scale)), float(bfloat(x[3] * scale)));
  ink_q8_store_row(dst, v, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_prep_q8(const device bfloat* q_raw [[buffer(0)]], const device bfloat* k_raw [[buffer(1)]],
    const device bfloat* v_raw [[buffer(2)]], const device bfloat* rel_raw [[buffer(3)]],
    const device bfloat* q_scale [[buffer(4)]], const device bfloat* rel_scale [[buffer(5)]],
    const device int* rpos [[buffer(6)]], const device int* rseg [[buffer(7)]],
    const device InkSeg* segs [[buffer(8)]], device bfloat* q_out [[buffer(9)]],
    device bfloat* rel_out [[buffer(10)]], device uchar* kc [[buffer(11)]], device uchar* vc [[buffer(12)]],
    constant InkPrepArgs& a [[buffer(13)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  ink_prep_q8_impl(q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, kc, vc, a, tg, lane, false);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_prep_tree_q8(const device bfloat* q_raw [[buffer(0)]], const device bfloat* k_raw [[buffer(1)]],
    const device bfloat* v_raw [[buffer(2)]], const device bfloat* rel_raw [[buffer(3)]],
    const device bfloat* q_scale [[buffer(4)]], const device bfloat* rel_scale [[buffer(5)]],
    const device int* rpos [[buffer(6)]], const device int* rseg [[buffer(7)]],
    const device InkSeg* segs [[buffer(8)]], device bfloat* q_out [[buffer(9)]],
    device bfloat* rel_out [[buffer(10)]], device uchar* kc [[buffer(11)]], device uchar* vc [[buffer(12)]],
    constant InkPrepArgs& a [[buffer(13)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  ink_prep_q8_impl(q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, kc, vc, a, tg, lane, true);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_prep_batched_q8(const device bfloat* q_raw [[buffer(0)]], const device bfloat* k_raw [[buffer(1)]],
    const device bfloat* v_raw [[buffer(2)]], const device bfloat* rel_raw [[buffer(3)]],
    const device bfloat* q_scale [[buffer(4)]], const device bfloat* rel_scale [[buffer(5)]],
    const device int* rpos [[buffer(6)]], const device int* rseg [[buffer(7)]],
    constant InkBatchedSegQ8* segs [[buffer(8)]], device bfloat* q_out [[buffer(9)]],
    device bfloat* rel_out [[buffer(10)]], constant InkPrepArgs& a [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, unit = tg.y, pos = uint(rpos[row]);
  const float t_scale = a.global ? 1.0f + a.alpha * precise::log(max(float(pos + 1) / a.floor_pos, 1.0f)) : 1.0f;
  float x[4];
  if (unit < a.heads) {
    const size_t rh = size_t(row) * a.heads + unit;
    for (uint i = 0; i < 4; ++i) x[i] = float(q_raw[rh * D + lane * 4 + i]) * float(q_scale[unit * D + lane * 4 + i]);
    const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
    const float f = ink_q8_clip_factor(ink_q8_warp_sum(ss), a.qk_clip);
    for (uint i = 0; i < 4; ++i) {
      x[i] *= f;
      const bfloat once = bfloat(x[i]);
      q_out[rh * D + lane * 4 + i] = a.global ? bfloat(float(once) * t_scale) : once;
    }
    const float r = lane < REL ? float(rel_raw[rh * REL + lane]) * float(rel_scale[unit * REL + lane]) : 0.0f;
    const float rf = ink_q8_clip_factor(ink_q8_warp_sum(r * r), a.rel_clip);
    if (lane < REL) {
      const bfloat once = bfloat(r * rf);
      rel_out[rh * REL + lane] = a.global ? bfloat(float(once) * t_scale) : once;
    }
    return;
  }
  const bool is_k = unit < a.heads + a.kv_heads;
  const uint h = is_k ? unit - a.heads : unit - a.heads - a.kv_heads;
  const device bfloat* kv_src = (is_k ? k_raw : v_raw) + (size_t(row) * a.kv_heads + h) * D;
  for (uint i = 0; i < 4; ++i) x[i] = float(kv_src[lane * 4 + i]);
  const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
  const float scale = is_k ? ink_q8_clip_factor(ink_q8_warp_sum(ss), a.qk_clip)
                           : precise::rsqrt(ink_q8_warp_sum(ss) / float(D) + a.eps);
  const InkBatchedSegQ8 bs = segs[rseg[row]];
  device uchar* dst = (is_k ? bs.k_cache : bs.v_cache) + (size_t(h) * bs.ring + pos % bs.ring) * Q8_ROW;
  const float4 v = float4(float(bfloat(x[0] * scale)), float(bfloat(x[1] * scale)),
                          float(bfloat(x[2] * scale)), float(bfloat(x[3] * scale)));
  ink_q8_store_row(dst, v, lane);
}

inline void ink_attn_gqa3_q8_core(const device bfloat* q, const device uchar* kc, const device uchar* vc,
    const device bfloat* rel, const device bfloat* proj, const device bfloat* cached, device float* part_o, device float2* part_ml,
    uint pos, uint ring, uint row, uint kvh, uint chunk_idx, constant InkAttnArgs& a, uint lane, bool use_cached) {
  const uint lo = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
  const uint first = a.window ? lo / a.chunk : a.c0;
  const uint c = first + chunk_idx;
  if (c > pos / a.chunk || (a.window && c < lo / a.chunk)) return;
  const uint from = max(lo, c * a.chunk), to = min(pos + 1, (c + 1) * a.chunk);
  const size_t head = size_t(kvh) * ring;
  const size_t prow0 = size_t(row) * a.heads + size_t(kvh) * 3;
  float4 qv[3];
  float r_lane[3];
  const bool has_rel = from < to && (pos - (to - 1)) < EXTENT;
  for (uint g = 0; g < 3; ++g) {
    qv[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * D + lane * 4));
    r_lane[g] = (has_rel && lane < REL) ? float(rel[(prow0 + g) * REL + lane]) : 0.0f;
  }
  float acc[3][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
  float top[3] = {-INFINITY, -INFINITY, -INFINITY};
  float total[3] = {0.0f, 0.0f, 0.0f};
  for (uint k0 = from; k0 < to; k0 += 32) {
    const uint tile_to = min(k0 + 32, to);
    const bool tile_bias = has_rel && (pos - (tile_to - 1)) < EXTENT;
    float bias_lane[3] = {0.0f, 0.0f, 0.0f};
    if (tile_bias) {
      const uint kp_lane = k0 + lane;
      const bool need_bias = kp_lane < tile_to && (pos - kp_lane) < EXTENT;
      const uint dist_safe = need_bias ? (pos - kp_lane) : 0;
      if (use_cached) {
        for (uint g = 0; g < 3; ++g) bias_lane[g] = need_bias ? float(cached[(prow0 + g) * EXTENT + dist_safe]) : 0.0f;
      } else {
        float acc_b[3] = {0.0f, 0.0f, 0.0f};
        for (uint j = 0; j < REL; ++j) {
          const float pj = need_bias ? float(proj[j * EXTENT + dist_safe]) : 0.0f;
          for (uint g = 0; g < 3; ++g) acc_b[g] += simd_shuffle(r_lane[g], ushort(j)) * pj;
        }
        for (uint g = 0; g < 3; ++g) bias_lane[g] = need_bias ? float(bfloat(acc_b[g])) : 0.0f;
      }
    }
    for (uint kp = k0; kp < tile_to; ++kp) {
      const size_t at = (head + size_t(kp % ring)) * Q8_ROW;
      const float4 kv = ink_q8_load4(kc + at, lane);
      const float4 vv = ink_q8_load4(vc + at, lane);
      for (uint g = 0; g < 3; ++g) {
        const float dot_score = ink_q8_warp_sum(dot(qv[g], kv));
        const float bias = tile_bias ? simd_shuffle(bias_lane[g], ushort(kp - k0)) : 0.0f;
        const float score_g = (dot_score * a.scale + bias) * LOG2E;
        const float next = max(top[g], score_g), a0 = precise::exp2(top[g] - next), b0 = precise::exp2(score_g - next);
        const bfloat p = bfloat(b0);
        total[g] = total[g] * a0 + float(p);
        for (uint i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * a0 + float(p) * vv[i];
        top[g] = next;
      }
    }
  }
  for (uint g = 0; g < 3; ++g) {
    const size_t slot = (prow0 + g) * a.chunks + chunk_idx;
    if (lane == 0) part_ml[slot] = float2(top[g], total[g]);
    for (uint i = 0; i < 4; ++i) part_o[slot * D + lane * 4 + i] = acc[g][i];
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_scalar_gqa_q8(const device bfloat* q [[buffer(0)]], const device uchar* kc [[buffer(1)]],
    const device uchar* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]],
    const device bfloat* proj [[buffer(4)]], const device InkSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    const device int* rpos [[buffer(8)]], const device int* rseg [[buffer(9)]],
    constant InkAttnArgs& a [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)segs;
  const uint rkvh = tg.x, row = rkvh / a.kv_heads, kvh = rkvh % a.kv_heads;
  ink_attn_gqa3_q8_core(q, kc, vc, rel, proj, nullptr, part_o, part_ml, uint(rpos[row]), a.ring, row, kvh, tg.y, a, lane, false);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_scalar_gqa_cached_q8(const device bfloat* q [[buffer(0)]], const device uchar* kc [[buffer(1)]],
    const device uchar* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]],
    const device bfloat* proj [[buffer(4)]], const device InkSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    const device int* rpos [[buffer(8)]], const device int* rseg [[buffer(9)]],
    const device bfloat* cached [[buffer(10)]], constant InkAttnArgs& a [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)segs;
  const uint rkvh = tg.x, row = rkvh / a.kv_heads, kvh = rkvh % a.kv_heads;
  ink_attn_gqa3_q8_core(q, kc, vc, rel, proj, cached, part_o, part_ml, uint(rpos[row]), a.ring, row, kvh, tg.y, a, lane, true);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_scalar_gqa_batched_q8(const device bfloat* q [[buffer(0)]], const device bfloat* rel [[buffer(1)]],
    const device bfloat* proj [[buffer(2)]], constant InkBatchedSegQ8* segs [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float2* part_ml [[buffer(5)]],
    const device int* rpos [[buffer(6)]], const device int* rseg [[buffer(7)]],
    constant InkAttnArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint rkvh = tg.x, row = rkvh / a.kv_heads, kvh = rkvh % a.kv_heads;
  const InkBatchedSegQ8 bseg = segs[rseg[row]];
  ink_attn_gqa3_q8_core(q, bseg.k_cache, bseg.v_cache, rel, proj, nullptr, part_o, part_ml, uint(rpos[row]), bseg.ring, row, kvh, tg.y, a, lane, false);
}

inline void ink_attn_decode_fast_q8_impl(const device bfloat* q, const device uchar* kc, const device uchar* vc,
    const device bfloat* rel, const device bfloat* proj, const device bfloat* cached, const device InkSeg* segs,
    device float* part_o, device float2* part_ml, const device int* rpos, const device int* rseg,
    constant InkAttnArgs& a, threadgroup float* tg_dot, threadgroup float* tg_bias, threadgroup size_t* tg_at,
    uint2 tg, uint tid, uint sg, uint lane, bool use_cached) {
  (void)segs; (void)rseg;
  const uint rh = tg.x, row = rh / a.heads, h = rh % a.heads, kvh = h / (a.heads / a.kv_heads);
  const uint pos = uint(rpos[row]), lo = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
  const uint c = (a.window ? lo / a.chunk : a.c0) + tg.y;
  if (c > pos / a.chunk || (a.window && c < lo / a.chunk)) return;
  const uint from = max(lo, c * a.chunk), to = min(pos + 1, (c + 1) * a.chunk);
  const size_t head = size_t(kvh) * a.ring, prow = rh;
  const float4 qv = float4(*(const device bfloat4*)(q + prow * D + lane * 4));
  const bool has_rel = from < to && (pos - (to - 1)) < EXTENT;
  const float r_lane = (has_rel && lane < REL) ? float(rel[prow * REL + lane]) : 0.0f;
  float acc = 0.0f, top = -INFINITY, total = 0.0f;
  for (uint k0 = from; k0 < to; k0 += 32) {
    const uint tile_to = min(k0 + 32, to), tlen = tile_to - k0;
    const bool tile_bias = has_rel && (pos - (tile_to - 1)) < EXTENT;
    if (sg == 0) {
      float df_bias = 0.0f;
      if (tile_bias) {
        const uint kp_lane = k0 + lane;
        const bool need_b = kp_lane < tile_to && (pos - kp_lane) < EXTENT;
        const uint d_safe = need_b ? (pos - kp_lane) : 0;
        if (use_cached) df_bias = need_b ? float(cached[prow * EXTENT + d_safe]) : 0.0f;
        else {
          float df_b = 0.0f;
          for (uint j = 0; j < REL; ++j)
            df_b += simd_shuffle(r_lane, ushort(j)) * (need_b ? float(proj[j * EXTENT + d_safe]) : 0.0f);
          df_bias = need_b ? float(bfloat(df_b)) : 0.0f;
        }
      }
      tg_bias[lane] = df_bias;
    }
    for (uint t = sg; t < tlen; t += 4) {
      const size_t at = (head + size_t((k0 + t) % a.ring)) * Q8_ROW;
      const float ds = ink_q8_warp_sum(dot(qv, ink_q8_load4(kc + at, lane)));
      if (lane == 0) { tg_dot[t] = ds; tg_at[t] = at; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < tlen; ++t) {
      const float df_sc = (tg_dot[t] * a.scale + tg_bias[t]) * LOG2E;
      const float next = max(top, df_sc), a0 = precise::exp2(top - next), b0 = precise::exp2(df_sc - next);
      const bfloat dp = bfloat(b0);
      total = total * a0 + float(dp);
      const device uchar* vp = vc + tg_at[t];
      const float vs = float(((const device half*)(vp + 128u))[tid >> 5u]);
      const float vv = float(((const device char*)vp)[tid]) * vs;
      acc = acc * a0 + float(dp) * vv;
      top = next;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const size_t slot = size_t(prow) * a.chunks + tg.y;
  if (tid == 0) part_ml[slot] = float2(top, total);
  part_o[slot * D + tid] = acc;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_decode_fast_q8(const device bfloat* q [[buffer(0)]], const device uchar* kc [[buffer(1)]],
    const device uchar* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]], const device bfloat* proj [[buffer(4)]],
    const device InkSeg* segs [[buffer(5)]], device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    const device int* rpos [[buffer(8)]], const device int* rseg [[buffer(9)]], constant InkAttnArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_dot[32], tg_bias[32];
  threadgroup size_t tg_at[32];
  ink_attn_decode_fast_q8_impl(q, kc, vc, rel, proj, nullptr, segs, part_o, part_ml, rpos, rseg, a, tg_dot, tg_bias, tg_at, tg, tid, sg, lane, false);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_decode_fast_cached_q8(const device bfloat* q [[buffer(0)]], const device uchar* kc [[buffer(1)]],
    const device uchar* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]], const device bfloat* proj [[buffer(4)]],
    const device InkSeg* segs [[buffer(5)]], device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    const device int* rpos [[buffer(8)]], const device int* rseg [[buffer(9)]], const device bfloat* cached [[buffer(10)]],
    constant InkAttnArgs& a [[buffer(11)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_dot[32], tg_bias[32];
  threadgroup size_t tg_at[32];
  ink_attn_decode_fast_q8_impl(q, kc, vc, rel, proj, cached, segs, part_o, part_ml, rpos, rseg, a, tg_dot, tg_bias, tg_at, tg, tid, sg, lane, true);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_scalar_tree_q8(const device bfloat* q [[buffer(0)]], const device uchar* kc [[buffer(1)]],
    const device uchar* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]],
    const device bfloat* proj [[buffer(4)]], const device InkSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    const device int* rpos [[buffer(8)]], const device int* rseg [[buffer(9)]],
    const device uint* tree_paths [[buffer(10)]], constant InkAttnArgs& a [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint rh = tg.x, row = rh / a.heads, h = rh % a.heads, group = a.heads / a.kv_heads, kvh = h / group;
  const uint pos = uint(rpos[row]);
  const uint lo = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
  const uint first = a.window ? lo / a.chunk : a.c0;
  const uint c = first + tg.y;
  if (c > pos / a.chunk || (a.window && c < lo / a.chunk)) return;
  const uint from = max(lo, c * a.chunk), to = min(pos + 1, (c + 1) * a.chunk);
  const InkSeg s = segs[rseg[row]];
  const size_t head = size_t(kvh) * a.ring;
  const size_t prow = rh;
  const float4 qv = float4(*(const device bfloat4*)(q + prow * D + lane * 4));
  const bool has_rel = from < to && (pos - (to - 1)) < EXTENT;
  const float r_lane = (has_rel && lane < REL) ? float(rel[prow * REL + lane]) : 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float top = -INFINITY, total = 0.0f;
  for (uint k0 = from; k0 < to; k0 += 32) {
    const uint tile_to = min(k0 + 32, to);
    const bool tile_bias = has_rel && (pos - (tile_to - 1)) < EXTENT;
    float bias_lane = 0.0f;
    if (tile_bias) {
      const uint kp_lane = k0 + lane;
      const bool need_bias = kp_lane < tile_to && (pos - kp_lane) < EXTENT;
      const uint dist_safe = need_bias ? (pos - kp_lane) : 0;
      float acc_b = 0.0f;
      for (uint j = 0; j < REL; ++j)
        acc_b += simd_shuffle(r_lane, ushort(j)) * (need_bias ? float(proj[j * EXTENT + dist_safe]) : 0.0f);
      bias_lane = need_bias ? float(bfloat(acc_b)) : 0.0f;
    }
    for (uint kp = k0; kp < tile_to; ++kp) {
      const uint phys = (kp >= uint(s.p0)) ? uint(s.p0) + tree_paths[row * 16 + (kp - uint(s.p0))] : kp;
      const size_t at = (head + size_t(phys % a.ring)) * Q8_ROW;
      const float4 kv = ink_q8_load4(kc + at, lane);
      const float4 vv = ink_q8_load4(vc + at, lane);
      const float dot_score = ink_q8_warp_sum(dot(qv, kv));
      const float bias = tile_bias ? simd_shuffle(bias_lane, ushort(kp - k0)) : 0.0f;
      const float score = (dot_score * a.scale + bias) * LOG2E;
      const float next = max(top, score), a0 = precise::exp2(top - next), b0 = precise::exp2(score - next);
      const bfloat p = bfloat(b0);
      total = total * a0 + float(p);
      for (uint i = 0; i < 4; ++i) acc[i] = acc[i] * a0 + float(p) * vv[i];
      top = next;
    }
  }
  const size_t slot = size_t(prow) * a.chunks + tg.y;
  if (lane == 0) part_ml[slot] = float2(top, total);
  for (uint i = 0; i < 4; ++i) part_o[slot * D + lane * 4 + i] = acc[i];
}
