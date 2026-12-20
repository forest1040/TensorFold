// Flash Next DFlash2: BF16 residuals, grouped dynamic convolutions, sliding/block GQA, and selector walk.
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

#include "common/reduce.cuh"

namespace {
constexpr int QH = 16;
constexpr int KVH = 2;
constexpr int G = 8;
constexpr int G_SUB = 4;
constexpr int G_SPLITS = G / G_SUB;
constexpr int HD = 128;
constexpr int CHUNK = 128;
constexpr int PART = 132;
constexpr int TOPK = 16;
constexpr int TOPK_MAX = 24;

__device__ __forceinline__ float bf(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }
__device__ __forceinline__ uint16_t rb(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
using tf_common::warp_sum;
struct V4 { float x, y, z, w; };
__device__ __forceinline__ V4 load4(const uint16_t* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  return {bf((uint16_t)raw.x), bf((uint16_t)(raw.x >> 16)), bf((uint16_t)raw.y), bf((uint16_t)(raw.y >> 16))};
}
__device__ __forceinline__ void store4(uint16_t* p, V4 v) {
  uint2 raw = {(uint32_t)rb(v.x) | ((uint32_t)rb(v.y) << 16), (uint32_t)rb(v.z) | ((uint32_t)rb(v.w) << 16)};
  *reinterpret_cast<uint2*>(p) = raw;
}
__device__ __forceinline__ V4 fma4(V4 a, float b, V4 c) {
  return {__fmaf_rn(a.x, b, c.x), __fmaf_rn(a.y, b, c.y), __fmaf_rn(a.z, b, c.z), __fmaf_rn(a.w, b, c.w)};
}
__device__ __forceinline__ bool beats(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

struct EmbedArgs { uint32_t rows, width; };
struct NormArgs { uint32_t rows, width; float eps; uint32_t add; };
struct ConvArgs { uint32_t rows, width, block, groups, side; };
struct DraftMeta { uint32_t anchor, from, lo, retained, keys; };
struct CtxArgs { uint32_t rows, pos0, ring; float eps, theta; };
struct BlockQkvArgs { uint32_t rows, block; float eps, theta; };
struct AttendArgs { uint32_t rows, window, ring, chunks; float scale; uint32_t causal; };
struct ActArgs { uint32_t count; };
struct TopkArgs { uint32_t rows, vocab, k, stride; };
struct WalkArgs { uint32_t slots, rank, top, vocab; float softcap; };
struct DraftSampleParam { uint64_t seed, pos; double temp; uint32_t active, pad; };
struct AbsorbRow { uint64_t tap_src; uint32_t lane, pos; };
struct AbsorbRings { uint64_t k[5], v[5]; };
struct CtxBatchArgs { uint32_t rows, layer, ring; float eps, theta; };

__device__ __forceinline__ uint64_t dflash_sm64_mix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float dflash_uniform24(uint64_t seed, uint32_t position, uint32_t id) {
  const uint64_t base = dflash_sm64_mix(
      dflash_sm64_mix(seed + 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)position * 0xD1B54A32D192ED03ULL));
  const uint64_t bits = dflash_sm64_mix(base ^ (uint64_t)id);
  const uint32_t top = (uint32_t)(bits >> 40);
  const float u = ((float)top + 0.5f) * (1.0f / 16777216.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}

__device__ void head_norm_rope(const uint16_t* src, const uint16_t* weight, uint32_t pos, float eps, float theta,
                               uint16_t* dst, float* nrm) {
  const int lane = threadIdx.x;
  float v[4], sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = bf(src[lane + 32 * j]);
    sum = __fmaf_rn(v[j], v[j], sum);
  }
  const float inv = rsqrtf(warp_sum(sum) / 128.f + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    nrm[d] = bf(rb(bf(weight[d]) * bf(rb(v[j] * inv))));
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j, i = d % 64;
    const float inv_freq = exp2f(-log2f(theta) * (float)(2 * i) * (1.0f / 128.0f));
    float s_raw, c_raw;
    sincosf((float)pos * inv_freq, &s_raw, &c_raw);
    const float c = bf(rb(c_raw)), s = bf(rb(s_raw));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    dst[d] = rb(bf(rb(nrm[d] * c)) + bf(rb(rot * s)));
  }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_embed(
    const uint32_t* __restrict__ ids, const uint16_t* __restrict__ table, EmbedArgs a, float* __restrict__ out) {
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const uint16_t* src = table + (size_t)ids[row] * a.width;
  float* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = bf(src[i]);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_norm16(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight, NormArgs a, uint16_t* __restrict__ out) {
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) {
    const float v = bf(xr[i]);
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)a.width + a.eps);
  uint16_t* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(bf(xr[i]) * inv)));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_norm(
    float* __restrict__ residual, const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight,
    NormArgs a, uint16_t* __restrict__ out) {
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  float* r = residual + (size_t)row * a.width;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) {
    float v = r[i];
    if (a.add) {
      v = bf(rb(v + bf(xr[i])));
      r[i] = v;
    }
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)a.width + a.eps);
  uint16_t* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(r[i] * inv)));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_conv(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn, const uint16_t* __restrict__ base,
    ConvArgs a, uint16_t* __restrict__ out) {
  const int r = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= (int)a.rows || ch >= (int)a.width) return;
  const uint32_t group = ch / (a.width / a.groups);
  const uint16_t* d = dyn + (size_t)r * 4 * a.groups + a.side * 2 * a.groups;
  const float c0 = bf(rb(bf(base[a.side * 2 * a.width + ch]) + bf(d[group])));
  const float c1 = bf(rb(bf(base[(a.side * 2 + 1) * a.width + ch]) + bf(d[a.groups + group])));
  float y = bf(rb(c0 * bf(x[(size_t)r * a.width + ch])));
  if (r % (int)a.block >= 1) y = bf(rb(y + bf(rb(c1 * bf(x[(size_t)(r - 1) * a.width + ch])))));
  out[(size_t)r * a.width + ch] = rb(y);
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_ctx_kv(
    const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr, const uint16_t* __restrict__ kw,
    CtxArgs a, uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring) {
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= (int)a.rows) return;
  const uint32_t pos = a.pos0 + row, slot = pos % a.ring;
  head_norm_rope(kr + ((size_t)row * KVH + head) * HD, kw, pos, a.eps, a.theta,
                 k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  const uint16_t* vs = vr + ((size_t)row * KVH + head) * HD;
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vs[threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_block_qkv(
    const uint16_t* __restrict__ qr, const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr,
    const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw, const DraftMeta* __restrict__ meta,
    BlockQkvArgs a, uint16_t* __restrict__ q, uint16_t* __restrict__ kb, uint16_t* __restrict__ vb) {
  __shared__ float nrm[128];
  const int unit = blockIdx.x, row = blockIdx.y;
  if (unit >= QH + KVH || row >= (int)a.rows) return;
  const uint32_t pos = meta->anchor + row % a.block;
  if (unit < QH) {
    const size_t off = ((size_t)row * QH + unit) * HD;
    head_norm_rope(qr + off, qw, pos, a.eps, a.theta, q + off, nrm);
    return;
  }
  const int head = unit - QH;
  const size_t off = ((size_t)row * KVH + head) * HD;
  head_norm_rope(kr + off, kw, pos, a.eps, a.theta, kb + off, nrm);
#pragma unroll
  for (int j = 0; j < 4; ++j) vb[off + threadIdx.x + 32 * j] = vr[off + threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_attend(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kb, const uint16_t* __restrict__ vb,
    const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring, const DraftMeta* __restrict__ meta,
    AttendArgs a, float* __restrict__ part) {
  const int blk = blockIdx.x, kh = blk / G_SPLITS, g0 = (blk % G_SPLITS) * G_SUB;
  const int row = blockIdx.y, chunk = blockIdx.z, lane = threadIdx.x;
  const uint32_t anchor = meta->anchor, from = meta->from, lo = meta->lo, retained = meta->retained, keys = meta->keys;
  if (blk >= KVH * G_SPLITS || row >= (int)a.rows) return;
  if ((uint32_t)chunk * CHUNK >= keys) {
#pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
      float* o = part + ((((size_t)row * KVH + kh) * a.chunks + chunk) * G + g0 + g) * PART;
      if (lane == 0) { o[HD] = -CUDART_INF_F; o[HD + 1] = 0.f; }
    }
    return;
  }
  const uint32_t reach = anchor + row + 1;
  const uint32_t row_lo = max(from, reach > a.window ? reach - a.window : 0u);
  const uint16_t* qr = q + ((size_t)row * QH + kh * G + g0) * HD;
  V4 out[G_SUB];
  float maximum[G_SUB], total[G_SUB];
#pragma unroll
  for (int g = 0; g < G_SUB; ++g) {
    maximum[g] = -CUDART_INF_F;
    total[g] = 0.f;
    out[g] = {0.f, 0.f, 0.f, 0.f};
  }
  const uint32_t first = chunk * CHUNK, last = min(keys, first + CHUNK);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  // Volta sm_70: preload Q*scale into 16 regs, walk keys 1-by-1 with 100% coalesced 256B K/V loads & 0 V-shuffles!
  V4 qv[G_SUB];
#pragma unroll
  for (int g = 0; g < G_SUB; ++g) {
    const V4 t = load4(qr + (size_t)g * HD + lane * 4);
    qv[g] = {t.x * a.scale, t.y * a.scale, t.z * a.scale, t.w * a.scale};
  }
  for (uint32_t key = first; key < last; ++key) {
    const bool is_ctx = key < retained;
    const bool live = is_ctx ? (lo + key >= row_lo) : (!a.causal || (key - retained) <= (uint32_t)row);
    if (!live) continue;
    const uint32_t krow = is_ctx ? (lo + key) % a.ring : key - retained;
    const uint32_t off = (krow * KVH + kh) * HD + lane * 4;
    const V4 kv = load4((is_ctx ? k_ring : kb) + off);
    const V4 vv = load4((is_ctx ? v_ring : vb) + off);
#pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
      float s = __fmaf_rn(qv[g].w, kv.w, __fmaf_rn(qv[g].z, kv.z, __fmaf_rn(qv[g].y, kv.y, qv[g].x * kv.x)));
      s = warp_sum(s);
      const float next = (isnan(maximum[g]) || isnan(s)) ? CUDART_NAN_F : fmaxf(maximum[g], s);
      const float old_w = (maximum[g] == -CUDART_INF_F) ? 0.f : __expf(maximum[g] - next);
      const float p = __expf(s - next);
      total[g] = __fmaf_rn(total[g], old_w, p);
      out[g] = {__fmaf_rn(p, vv.x, out[g].x * old_w), __fmaf_rn(p, vv.y, out[g].y * old_w),
                __fmaf_rn(p, vv.z, out[g].z * old_w), __fmaf_rn(p, vv.w, out[g].w * old_w)};
      maximum[g] = next;
    }
  }
#else
  for (uint32_t base = first; base < last; base += 32) {
    const uint32_t key = base + lane;
    const bool in_range = key < last, is_ctx = key < retained;
    const bool live = in_range && (is_ctx ? (lo + key >= row_lo) : (!a.causal || (key - retained) <= (uint32_t)row));
    float dot[G_SUB];
#pragma unroll
    for (int g = 0; g < G_SUB; ++g) dot[g] = 0.f;
    uint32_t row_off = 0;
    if (in_range) {
      const uint32_t krow = is_ctx ? (lo + key) % a.ring : key - retained;
      row_off = (krow * KVH + kh) * HD;
      const uint16_t* kp = (is_ctx ? k_ring : kb) + row_off;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const V4 kv = load4(kp + d * 4);
#pragma unroll
        for (int g = 0; g < G_SUB; ++g) {
          const V4 qv = load4(qr + (g * 32 + d) * 4);
          dot[g] = __fmaf_rn(qv.w, kv.w, __fmaf_rn(qv.z, kv.z, __fmaf_rn(qv.y, kv.y, __fmaf_rn(qv.x, kv.x, dot[g]))));
        }
      }
    }
    float p[G_SUB];
#pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
      float score = live ? dot[g] * a.scale : -CUDART_INF_F;
      bool nan = isnan(maximum[g]) || __any_sync(0xffffffffu, isnan(score));
      float mx = score;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, mx, o);
        mx = fmaxf(mx, other);
      }
      const float next = nan ? CUDART_NAN_F : fmaxf(maximum[g], mx);
      const float old_w = maximum[g] == -CUDART_INF_F ? 0.f : expf(maximum[g] - next);
      p[g] = live ? expf(score - next) : 0.f;
      total[g] = __fmaf_rn(total[g], old_w, warp_sum(p[g]));
      out[g].x *= old_w;
      out[g].y *= old_w;
      out[g].z *= old_w;
      out[g].w *= old_w;
      maximum[g] = next;
    }
    const uint32_t count = min(32u, last - base);
    for (uint32_t j = 0; j < count; ++j) {
      const bool seen = __shfl_sync(0xffffffffu, (int)live, j) != 0;
      const uint32_t off = __shfl_sync(0xffffffffu, row_off, j);
      const uint16_t* vp = (base + j < retained ? v_ring : vb) + off;
      const V4 x = seen ? load4(vp + lane * 4) : V4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = 0; g < G_SUB; ++g) {
        const float weight = __shfl_sync(0xffffffffu, p[g], j);
        out[g] = {__fmaf_rn(weight, x.x, out[g].x), __fmaf_rn(weight, x.y, out[g].y),
                  __fmaf_rn(weight, x.z, out[g].z), __fmaf_rn(weight, x.w, out[g].w)};
      }
    }
  }
#endif
#pragma unroll
  for (int g = 0; g < G_SUB; ++g) {
    float* o = part + ((((size_t)row * KVH + kh) * a.chunks + chunk) * G + g0 + g) * PART;
    *reinterpret_cast<float4*>(o + lane * 4) = make_float4(out[g].x, out[g].y, out[g].z, out[g].w);
    if (lane == 0) {
      o[HD] = maximum[g];
      o[HD + 1] = total[g];
    }
  }
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_attend_merge(
    const float* __restrict__ part, AttendArgs a, uint16_t* __restrict__ out) {
  const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  if (head >= QH || row >= (int)a.rows) return;
  const int kh = head / G, g = head % G;
  const float* first = part + (((size_t)row * KVH + kh) * a.chunks * G + g) * PART;
  const size_t step = G * PART;
  float maximum = -CUDART_INF_F;
  for (uint32_t c = 0; c < a.chunks; ++c) {
    const float v = first[c * step + HD];
    maximum = (isnan(v) || isnan(maximum)) ? CUDART_NAN_F : fmaxf(maximum, v);
  }
  V4 acc = {0.f, 0.f, 0.f, 0.f};
  float total = 0.f;
  for (uint32_t c = 0; c < a.chunks; ++c) {
    const float* p = first + c * step;
    if (p[HD] == -CUDART_INF_F) continue;
    const float w = expf(p[HD] - maximum);
    total = __fmaf_rn(p[HD + 1], w, total);
    const float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
    acc = fma4({v.x, v.y, v.z, v.w}, w, acc);
  }
  const size_t qi = ((size_t)row * QH + head) * HD + lane * 4;
  if (total == 0.f) store4(out + qi, {0.f, 0.f, 0.f, 0.f});
  else store4(out + qi, {acc.x / total, acc.y / total, acc.z / total, acc.w / total});
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_silu_mul(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up, ActArgs a, uint16_t* __restrict__ out) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.count) return;
  const float g = bf(gate[i]), e = expf(-fabsf(g)), y = 1.f / (1.f + e);
  const float s = g < 0.f ? e * y : y;
  out[i] = rb(bf(rb(g * s)) * bf(up[i]));
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_topk16(
    const uint16_t* __restrict__ logits, TopkArgs a, float* __restrict__ vals, uint32_t* __restrict__ ids) {
  __shared__ float hv[256];
  __shared__ int hi[256], ht[256], nonfinite;
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const uint16_t* x = logits + (size_t)row * a.stride;
  if (t == 0) nonfinite = 0;
  __syncthreads();
  float v[TOPK];
  int id[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    v[k] = -CUDART_INF_F;
    id[k] = 0x7fffffff;
  }
  for (uint32_t tok = t; tok < a.vocab; tok += 256) {
    const uint16_t raw = x[tok];
    if ((raw & 0x7f80u) == 0x7f80u) {
      nonfinite = 1;
      continue;
    }
    const float score = bf(raw);
    if (!beats(score, tok, v[TOPK - 1], id[TOPK - 1])) continue;
    int k = TOPK - 1;
    while (k > 0 && beats(score, tok, v[k - 1], id[k - 1])) {
      v[k] = v[k - 1];
      id[k] = id[k - 1];
      --k;
    }
    v[k] = score;
    id[k] = tok;
  }
  __syncthreads();
  if (nonfinite) {
    if (t < (int)a.k) {
      vals[(size_t)row * a.k + t] = -CUDART_INF_F;
      ids[(size_t)row * a.k + t] = 0xffffffffu;
    }
    return;
  }
  int ptr = 0;
  for (int pick = 0; pick < TOPK; ++pick) {
    hv[t] = ptr < TOPK ? v[ptr] : -CUDART_INF_F;
    hi[t] = ptr < TOPK ? id[ptr] : 0x7fffffff;
    ht[t] = t;
    __syncthreads();
#pragma unroll
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) {
        hv[t] = hv[t + o];
        hi[t] = hi[t + o];
        ht[t] = ht[t + o];
      }
      __syncthreads();
    }
    if (t == 0 && pick < (int)a.k) {
      vals[(size_t)row * a.k + pick] = hv[0];
      ids[(size_t)row * a.k + pick] = (uint32_t)hi[0];
    }
    const int won = ht[0];
    __syncthreads();
    if (t == won) ++ptr;
  }
}

template <bool SAMPLED>
__device__ __forceinline__ void df2_walk_body(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const DraftSampleParam* __restrict__ sample_param, WalkArgs a, uint32_t* __restrict__ seq) {
  __shared__ float part[8][TOPK];
  __shared__ uint32_t prev;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t == 0) prev = seq[0];
  __syncthreads();
  const DraftSampleParam sp =
      (SAMPLED && sample_param != nullptr) ? *sample_param : DraftSampleParam{0ULL, 0ULL, 1.0, 0u, 0u};
  const bool sampled = SAMPLED && (sp.active != 0u);
  for (uint32_t e = 0; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0) seq[1 + e] = 0xffffffffu;
      continue;
    }
    const float ah = bf(rb(bf(A[(size_t)prev * a.rank + t]) * bf(h[(size_t)e * a.rank + t])));
    for (uint32_t c = 0; c < a.top; ++c) {
      const uint32_t cand = ui[e * a.top + c];
      const float bv = cand < a.vocab ? bf(B[(size_t)cand * a.rank + t]) : 0.f;
      const float s = warp_sum(ah * bv);
      if (lane == 0) part[warp][c] = s;
    }
    __syncthreads();
    if (t == 0) {
      float best = -CUDART_INF_F;
      uint32_t best_id = 0xffffffffu;
      for (uint32_t c = 0; c < a.top; ++c) {
        const uint32_t cand = ui[e * a.top + c];
        if (cand >= a.vocab) continue;
        float s = uv[e * a.top + c];
        for (uint32_t k = 0; k < a.rank / 32; ++k) s += part[k][c];
        if (a.softcap > 0.f) s = a.softcap * tanhf(s / a.softcap);
        if (!isfinite(s)) continue;
        if (sampled) {
          const float u = dflash_uniform24(sp.seed, (uint32_t)(sp.pos + (uint64_t)e), cand);
          const double gumbel = 0.7 * (-log(-log((double)u)));
          s = (float)((double)s / sp.temp + gumbel);
        }
        if (isfinite(s) && s > best) {
          best = s;
          best_id = cand;
        }
      }
      prev = best_id;
      seq[1 + e] = prev;
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_walk(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, WalkArgs a, uint32_t* __restrict__ seq) {
  df2_walk_body<false>(uv, ui, h, A, B, nullptr, a, seq);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_walk_sampled(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const DraftSampleParam* __restrict__ sample_param, WalkArgs a, uint32_t* __restrict__ seq) {
  df2_walk_body<true>(uv, ui, h, A, B, sample_param, a, seq);
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_gather_taps(
    const AbsorbRow* __restrict__ rows, uint32_t n_rows, uint32_t tap_elems, uint16_t* __restrict__ out) {
  const uint32_t r = blockIdx.x;
  if (r >= n_rows) return;
  const uint4* src = reinterpret_cast<const uint4*>(rows[r].tap_src);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * tap_elems);
  const uint32_t vecs = tap_elems >> 3;
  for (uint32_t i = threadIdx.x; i < vecs; i += 256) dst[i] = src[i];
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_ctx_kv_batch(
    const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr, const uint16_t* __restrict__ kw,
    const AbsorbRow* __restrict__ rows, const AbsorbRings* __restrict__ rings, CtxBatchArgs a) {
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= (int)a.rows) return;
  const AbsorbRow ar = rows[row];
  const uint32_t pos = ar.pos, slot = pos % a.ring;
  uint16_t* k_ring = reinterpret_cast<uint16_t*>(rings[ar.lane].k[a.layer]);
  uint16_t* v_ring = reinterpret_cast<uint16_t*>(rings[ar.lane].v[a.layer]);
  head_norm_rope(kr + ((size_t)row * KVH + head) * HD, kw, pos, a.eps, a.theta,
                 k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  const uint16_t* vs = vr + ((size_t)row * KVH + head) * HD;
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vs[threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_pack_draft_x(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ out, uint32_t lanes, uint32_t block, uint32_t width) {
  const uint32_t draft_rows = block - 1;
  const uint32_t out_row = blockIdx.x;
  if (out_row >= lanes * draft_rows) return;
  const uint32_t lane = out_row / draft_rows;
  const uint32_t slot = out_row % draft_rows;
  const uint32_t in_row = lane * block + 1 + slot;
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)in_row * width);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)out_row * width);
  const uint32_t vecs = width / 8;
  for (uint32_t i = threadIdx.x; i < vecs; i += 256) dst[i] = src[i];
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_block_qkv_batch(
    const uint16_t* __restrict__ qr, const uint16_t* __restrict__ kr, const uint16_t* __restrict__ vr,
    const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw, const DraftMeta* __restrict__ meta_arr,
    BlockQkvArgs a, uint16_t* __restrict__ q, uint16_t* __restrict__ kb, uint16_t* __restrict__ vb) {
  __shared__ float nrm[128];
  const int unit = blockIdx.x, row = blockIdx.y;
  if (unit >= QH + KVH || row >= (int)a.rows) return;
  const uint32_t lane_idx = (uint32_t)row / a.block;
  const uint32_t pos = meta_arr[lane_idx].anchor + ((uint32_t)row % a.block);
  if (unit < QH) {
    const size_t off = ((size_t)row * QH + unit) * HD;
    head_norm_rope(qr + off, qw, pos, a.eps, a.theta, q + off, nrm);
    return;
  }
  const int head = unit - QH;
  const size_t off = ((size_t)row * KVH + head) * HD;
  head_norm_rope(kr + off, kw, pos, a.eps, a.theta, kb + off, nrm);
#pragma unroll
  for (int j = 0; j < 4; ++j) vb[off + threadIdx.x + 32 * j] = vr[off + threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(32) tf_fn_df2_attend_batch(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kb, const uint16_t* __restrict__ vb,
    const uint64_t* __restrict__ k_rings, const uint64_t* __restrict__ v_rings, const DraftMeta* __restrict__ meta_arr,
    AttendArgs a, float* __restrict__ part) {
  const int blk = blockIdx.x, kh = blk / G_SPLITS, g0 = (blk % G_SPLITS) * G_SUB;
  const int row = blockIdx.y, chunk = blockIdx.z, lane = threadIdx.x;
  if (blk >= KVH * G_SPLITS || row >= (int)a.rows) return;
  const uint32_t lane_idx = (uint32_t)row >> 3;
  const uint32_t slot = (uint32_t)row & 7u;
  const DraftMeta m = meta_arr[lane_idx];
  const uint32_t anchor = m.anchor, from = m.from, lo = m.lo, retained = m.retained, keys = m.keys;
  if ((uint32_t)chunk * CHUNK >= keys) {
    // Write -inf sentinel for unused chunks so merge skips them safely when lanes have different context lengths.
#pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
      float* o = part + ((((size_t)row * KVH + kh) * a.chunks + chunk) * G + g0 + g) * PART;
      if (lane == 0) {
        o[HD] = -CUDART_INF_F;
        o[HD + 1] = 0.f;
      }
    }
    return;
  }
  const uint16_t* k_ring = reinterpret_cast<const uint16_t*>(k_rings[lane_idx]);
  const uint16_t* v_ring = reinterpret_cast<const uint16_t*>(v_rings[lane_idx]);
  const uint16_t* kb_lane = kb + ((size_t)lane_idx * 8 * KVH) * HD;
  const uint16_t* vb_lane = vb + ((size_t)lane_idx * 8 * KVH) * HD;
  const uint32_t reach = anchor + slot + 1;
  const uint32_t row_lo = max(from, reach > a.window ? reach - a.window : 0u);
  const uint16_t* qr = q + ((size_t)row * QH + kh * G + g0) * HD;
  V4 out[G_SUB];
  float maximum[G_SUB], total[G_SUB];
#pragma unroll
  for (int g = 0; g < G_SUB; ++g) {
    maximum[g] = -CUDART_INF_F;
    total[g] = 0.f;
    out[g] = {0.f, 0.f, 0.f, 0.f};
  }
  const uint32_t first = chunk * CHUNK, last = min(keys, first + CHUNK);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  V4 qv[G_SUB];
#pragma unroll
  for (int g = 0; g < G_SUB; ++g) {
    const V4 t = load4(qr + (size_t)g * HD + lane * 4);
    qv[g] = {t.x * a.scale, t.y * a.scale, t.z * a.scale, t.w * a.scale};
  }
  for (uint32_t key = first; key < last; ++key) {
    const bool is_ctx = key < retained;
    const bool live = is_ctx ? (lo + key >= row_lo) : (!a.causal || (key - retained) <= slot);
    if (!live) continue;
    const uint32_t krow = is_ctx ? (lo + key) % a.ring : key - retained;
    const uint32_t off = (krow * KVH + kh) * HD + lane * 4;
    const V4 kv = load4((is_ctx ? k_ring : kb_lane) + off);
    const V4 vv = load4((is_ctx ? v_ring : vb_lane) + off);
#pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
      float s = __fmaf_rn(qv[g].w, kv.w, __fmaf_rn(qv[g].z, kv.z, __fmaf_rn(qv[g].y, kv.y, qv[g].x * kv.x)));
      s = warp_sum(s);
      const float next = (isnan(maximum[g]) || isnan(s)) ? CUDART_NAN_F : fmaxf(maximum[g], s);
      const float old_w = (maximum[g] == -CUDART_INF_F) ? 0.f : __expf(maximum[g] - next);
      const float p = __expf(s - next);
      total[g] = __fmaf_rn(total[g], old_w, p);
      out[g] = {__fmaf_rn(p, vv.x, out[g].x * old_w), __fmaf_rn(p, vv.y, out[g].y * old_w),
                __fmaf_rn(p, vv.z, out[g].z * old_w), __fmaf_rn(p, vv.w, out[g].w * old_w)};
      maximum[g] = next;
    }
  }
#else
  for (uint32_t base = first; base < last; base += 32) {
    const uint32_t key = base + lane;
    const bool in_range = key < last, is_ctx = key < retained;
    const bool live = in_range && (is_ctx ? (lo + key >= row_lo) : (!a.causal || (key - retained) <= slot));
    float dot[G_SUB];
#pragma unroll
    for (int g = 0; g < G_SUB; ++g) dot[g] = 0.f;
    uint32_t row_off = 0;
    if (in_range) {
      const uint32_t krow = is_ctx ? (lo + key) % a.ring : key - retained;
      row_off = (krow * KVH + kh) * HD;
      const uint16_t* kp = (is_ctx ? k_ring : kb_lane) + row_off;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const V4 kv = load4(kp + d * 4);
#pragma unroll
        for (int g = 0; g < G_SUB; ++g) {
          const V4 qv = load4(qr + (g * 32 + d) * 4);
          dot[g] = __fmaf_rn(qv.w, kv.w, __fmaf_rn(qv.z, kv.z, __fmaf_rn(qv.y, kv.y, __fmaf_rn(qv.x, kv.x, dot[g]))));
        }
      }
    }
    float p[G_SUB];
#pragma unroll
    for (int g = 0; g < G_SUB; ++g) {
      float score = live ? dot[g] * a.scale : -CUDART_INF_F;
      bool nan = isnan(maximum[g]) || __any_sync(0xffffffffu, isnan(score));
      float mx = score;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, mx, o);
        mx = fmaxf(mx, other);
      }
      const float next = nan ? CUDART_NAN_F : fmaxf(maximum[g], mx);
      const float old_w = maximum[g] == -CUDART_INF_F ? 0.f : expf(maximum[g] - next);
      p[g] = live ? expf(score - next) : 0.f;
      total[g] = __fmaf_rn(total[g], old_w, warp_sum(p[g]));
      out[g].x *= old_w;
      out[g].y *= old_w;
      out[g].z *= old_w;
      out[g].w *= old_w;
      maximum[g] = next;
    }
    const uint32_t count = min(32u, last - base);
    for (uint32_t j = 0; j < count; ++j) {
      const bool seen = __shfl_sync(0xffffffffu, (int)live, j) != 0;
      const uint32_t off = __shfl_sync(0xffffffffu, row_off, j);
      const uint16_t* vp = (base + j < retained ? v_ring : vb_lane) + off;
      const V4 x = seen ? load4(vp + lane * 4) : V4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = 0; g < G_SUB; ++g) {
        const float weight = __shfl_sync(0xffffffffu, p[g], j);
        out[g] = {__fmaf_rn(weight, x.x, out[g].x), __fmaf_rn(weight, x.y, out[g].y),
                  __fmaf_rn(weight, x.z, out[g].z), __fmaf_rn(weight, x.w, out[g].w)};
      }
    }
  }
#endif
#pragma unroll
  for (int g = 0; g < G_SUB; ++g) {
    float* o = part + ((((size_t)row * KVH + kh) * a.chunks + chunk) * G + g0 + g) * PART;
    *reinterpret_cast<float4*>(o + lane * 4) = make_float4(out[g].x, out[g].y, out[g].z, out[g].w);
    if (lane == 0) {
      o[HD] = maximum[g];
      o[HD + 1] = total[g];
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_topk16_map(
    const uint16_t* __restrict__ logits, const uint32_t* __restrict__ vocab_map, TopkArgs a,
    float* __restrict__ vals, uint32_t* __restrict__ ids) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  // Volta sm_70 zero-spill exact top-K (K <= 24): register top-4 + exact K-th thread-max threshold prune + single-warp merge.
  __shared__ float sh_v[256];
  __shared__ int sh_i[256];
  __shared__ float cv[512];
  __shared__ int ci[512];
  __shared__ float sh_tv;
  __shared__ int sh_ti, cand_cnt, overflow, nonfinite;
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const int K = min((int)a.k, TOPK_MAX);
  const uint16_t* x = logits + (size_t)row * a.stride;
  if (t == 0) { nonfinite = 0; cand_cnt = 0; overflow = 0; }
  __syncthreads();

  float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F, v2 = -CUDART_INF_F, v3 = -CUDART_INF_F;
  int i0 = 0x7fffffff, i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff;
  int nf = 0;
  auto ins4 = [&](float score, int tok) {
    if (beats(score, tok, v3, i3)) {
      if (beats(score, tok, v2, i2)) {
        v3 = v2; i3 = i2;
        if (beats(score, tok, v1, i1)) {
          v2 = v1; i2 = i1;
          if (beats(score, tok, v0, i0)) {
            v1 = v0; i1 = i0;
            v0 = score; i0 = tok;
          } else { v1 = score; i1 = tok; }
        } else { v2 = score; i2 = tok; }
      } else { v3 = score; i3 = tok; }
    }
  };

  const uint32_t v8 = (((uintptr_t)x & 15u) == 0u) ? (a.vocab & ~7u) : 0u;
  for (uint32_t base = (uint32_t)t * 8u; base < v8; base += 256u * 8u) {
    const uint4 raw4 = __ldg(reinterpret_cast<const uint4*>(x + base));
    const uint32_t w[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint16_t r0 = (uint16_t)(w[p] & 0xffffu);
      const uint16_t r1 = (uint16_t)(w[p] >> 16);
      if ((r0 & 0x7f80u) == 0x7f80u) nf = 1; else ins4(bf(r0), (int)(base + 2 * p));
      if ((r1 & 0x7f80u) == 0x7f80u) nf = 1; else ins4(bf(r1), (int)(base + 2 * p + 1));
    }
  }
  for (uint32_t tok = v8 + t; tok < a.vocab; tok += 256u) {
    const uint16_t raw = __ldg(x + tok);
    if ((raw & 0x7f80u) == 0x7f80u) nf = 1; else ins4(bf(raw), (int)tok);
  }
  if (nf) nonfinite = 1;
  sh_v[t] = v0;
  sh_i[t] = i0;
  __syncthreads();
  if (nonfinite) {
    if (t < (int)a.k) {
      vals[(size_t)row * a.k + t] = -CUDART_INF_F;
      ids[(size_t)row * a.k + t] = 0xffffffffu;
    }
    return;
  }

  // Warp 0 finds exact K-th largest of 256 disjoint thread maxima -> guaranteed <= global K-th largest.
  if (t < 32) {
    float rv[8];
    int ri[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { rv[j] = sh_v[t + 32 * j]; ri[j] = sh_i[t + 32 * j]; }
    float kv = -CUDART_INF_F;
    int ki = 0x7fffffff;
    for (int step = 0; step < K; ++step) {
      float bv = -CUDART_INF_F;
      int bi = 0x7fffffff, bj = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (beats(rv[j], ri[j], bv, bi)) { bv = rv[j]; bi = ri[j]; bj = j; }
      }
      float mv = bv;
      int mi = bi;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (beats(ov, oi, mv, mi)) { mv = ov; mi = oi; }
      }
      if (bi == mi && bv == mv) { rv[bj] = -CUDART_INF_F; ri[bj] = 0x7fffffff; }
      kv = mv; ki = mi;
    }
    if (t == 0) { sh_tv = kv; sh_ti = ki; }
  }
  __syncthreads();

  const float tv = sh_tv;
  const int ti = sh_ti;
  auto ge_th = [&](float s, int idx) { return (idx != 0x7fffffff) && (beats(s, idx, tv, ti) || (s == tv && idx == ti)); };
  auto emit = [&](float s, int idx) {
    const int pos = atomicAdd(&cand_cnt, 1);
    if (pos < 512) { cv[pos] = s; ci[pos] = idx; } else overflow = 1;
  };
  if (ge_th(v3, i3)) {
    // Rare: this thread has >= 4 elements >= threshold; rescan only this thread's slice for 100% exactness.
    for (uint32_t base = (uint32_t)t * 8u; base < v8; base += 256u * 8u) {
      const uint4 raw4 = __ldg(reinterpret_cast<const uint4*>(x + base));
      const uint32_t w[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float s0 = bf((uint16_t)(w[p] & 0xffffu));
        const float s1 = bf((uint16_t)(w[p] >> 16));
        if (ge_th(s0, (int)(base + 2 * p))) emit(s0, (int)(base + 2 * p));
        if (ge_th(s1, (int)(base + 2 * p + 1))) emit(s1, (int)(base + 2 * p + 1));
      }
    }
    for (uint32_t tok = v8 + t; tok < a.vocab; tok += 256u) {
      const float s = bf(__ldg(x + tok));
      if (ge_th(s, (int)tok)) emit(s, (int)tok);
    }
  } else {
    if (ge_th(v0, i0)) emit(v0, i0);
    if (ge_th(v1, i1)) emit(v1, i1);
    if (ge_th(v2, i2)) emit(v2, i2);
  }
  __syncthreads();

  if (!overflow && t < 32) {
    const int n = cand_cnt;
    for (int pick = 0; pick < K; ++pick) {
      float bv = -CUDART_INF_F;
      int bi = 0x7fffffff, bp = -1;
      for (int p = t; p < n; p += 32) {
        if (beats(cv[p], ci[p], bv, bi)) { bv = cv[p]; bi = ci[p]; bp = p; }
      }
      float mv = bv;
      int mi = bi;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (beats(ov, oi, mv, mi)) { mv = ov; mi = oi; }
      }
      if (bp >= 0 && bi == mi && bv == mv) { cv[bp] = -CUDART_INF_F; ci[bp] = 0x7fffffff; }
      if (t == 0 && pick < (int)a.k) {
        vals[(size_t)row * a.k + pick] = mv;
        const uint32_t local_id = (uint32_t)mi;
        ids[(size_t)row * a.k + pick] = (vocab_map != nullptr && local_id < a.vocab) ? vocab_map[local_id] : local_id;
      }
    }
    return;
  }
  if (!overflow) return;
  // Pathological tie overflow (>=512 exact ties at threshold): exact K-pass block scan over x.
  float prev_v = CUDART_INF_F;
  int prev_i = -1;
  for (int pick = 0; pick < K; ++pick) {
    float bv = -CUDART_INF_F;
    int bi = 0x7fffffff;
    for (uint32_t tok = t; tok < a.vocab; tok += 256u) {
      const float s = bf(__ldg(x + tok));
      if (pick > 0 && (beats(s, (int)tok, prev_v, prev_i) || (s == prev_v && (int)tok == prev_i))) continue;
      if (beats(s, (int)tok, bv, bi)) { bv = s; bi = (int)tok; }
    }
    sh_v[t] = bv; sh_i[t] = bi;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && beats(sh_v[t + o], sh_i[t + o], sh_v[t], sh_i[t])) { sh_v[t] = sh_v[t + o]; sh_i[t] = sh_i[t + o]; }
      __syncthreads();
    }
    prev_v = sh_v[0]; prev_i = sh_i[0];
    if (t == 0 && pick < (int)a.k) {
      vals[(size_t)row * a.k + pick] = prev_v;
      const uint32_t local_id = (uint32_t)prev_i;
      ids[(size_t)row * a.k + pick] = (vocab_map != nullptr && local_id < a.vocab) ? vocab_map[local_id] : local_id;
    }
    __syncthreads();
  }
#else
  __shared__ float hv[256];
  __shared__ int hi[256], ht[256], nonfinite;
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= (int)a.rows) return;
  const int K = min((int)a.k, TOPK_MAX);
  const uint16_t* x = logits + (size_t)row * a.stride;
  if (t == 0) nonfinite = 0;
  __syncthreads();
  float v[TOPK_MAX];
  int id[TOPK_MAX];
#pragma unroll
  for (int k = 0; k < TOPK_MAX; ++k) {
    v[k] = -CUDART_INF_F;
    id[k] = 0x7fffffff;
  }
  float vmin = -CUDART_INF_F;
  int idmin = 0x7fffffff;
  const uint32_t v8 = (((uintptr_t)x & 15u) == 0u) ? (a.vocab & ~7u) : 0u;
  for (uint32_t base = (uint32_t)t * 8u; base < v8; base += 256u * 8u) {
    const uint4 raw4 = __ldg(reinterpret_cast<const uint4*>(x + base));
    const uint16_t raw[8] = {
      (uint16_t)(raw4.x & 0xffffu), (uint16_t)(raw4.x >> 16),
      (uint16_t)(raw4.y & 0xffffu), (uint16_t)(raw4.y >> 16),
      (uint16_t)(raw4.z & 0xffffu), (uint16_t)(raw4.z >> 16),
      (uint16_t)(raw4.w & 0xffffu), (uint16_t)(raw4.w >> 16),
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if ((raw[j] & 0x7f80u) == 0x7f80u) {
        nonfinite = 1;
        continue;
      }
      const float score = bf(raw[j]);
      const int tok = (int)(base + j);
      if (!beats(score, tok, vmin, idmin)) continue;
      int k = K - 1;
      while (k > 0 && beats(score, tok, v[k - 1], id[k - 1])) {
        v[k] = v[k - 1];
        id[k] = id[k - 1];
        --k;
      }
      v[k] = score;
      id[k] = tok;
      vmin = v[K - 1];
      idmin = id[K - 1];
    }
  }
  for (uint32_t tok = v8 + t; tok < a.vocab; tok += 256u) {
    const uint16_t raw = __ldg(x + tok);
    if ((raw & 0x7f80u) == 0x7f80u) {
      nonfinite = 1;
      continue;
    }
    const float score = bf(raw);
    if (!beats(score, (int)tok, vmin, idmin)) continue;
    int k = K - 1;
    while (k > 0 && beats(score, (int)tok, v[k - 1], id[k - 1])) {
      v[k] = v[k - 1];
      id[k] = id[k - 1];
      --k;
    }
    v[k] = score;
    id[k] = (int)tok;
    vmin = v[K - 1];
    idmin = id[K - 1];
  }
  __syncthreads();
  if (nonfinite) {
    if (t < K) {
      vals[(size_t)row * a.k + t] = -CUDART_INF_F;
      ids[(size_t)row * a.k + t] = 0xffffffffu;
    }
    return;
  }
  int ptr = 0;
  for (int pick = 0; pick < K; ++pick) {
    hv[t] = ptr < K ? v[ptr] : -CUDART_INF_F;
    hi[t] = ptr < K ? id[ptr] : 0x7fffffff;
    ht[t] = t;
    __syncthreads();
#pragma unroll
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) {
        hv[t] = hv[t + o];
        hi[t] = hi[t + o];
        ht[t] = ht[t + o];
      }
      __syncthreads();
    }
    if (t == 0 && pick < (int)a.k) {
      vals[(size_t)row * a.k + pick] = hv[0];
      const uint32_t local_id = (uint32_t)hi[0];
      ids[(size_t)row * a.k + pick] = (vocab_map != nullptr && local_id < a.vocab) ? vocab_map[local_id] : local_id;
    }
    const int won = ht[0];
    __syncthreads();
    if (t == won) ++ptr;
  }
#endif
}

struct SampleMeta {
  uint64_t seed;
  uint64_t pos0;
  float inv_temp;
  float top_p;
  float min_log;
  uint32_t top_k;
};

__device__ __forceinline__ uint64_t df2_mix(uint64_t x) {
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ double df2_uniform(uint64_t seed, uint64_t pos, uint64_t id) {
  const uint64_t base = df2_mix(df2_mix(seed + 0x9E3779B97F4A7C15ULL) ^ (pos * 0xD1B54A32D192ED03ULL));
  const uint64_t bits = df2_mix(base ^ id);
  return (double)(bits >> 11) * 0x1p-53 + 0x1p-54;
}

extern "C" __global__ void __launch_bounds__(256) tf_fn_df2_walk_batch(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, const SampleMeta* __restrict__ smeta,
    WalkArgs a, uint32_t* __restrict__ seq, float* __restrict__ probs) {
  __shared__ float part[8][TOPK_MAX];
  __shared__ uint32_t prev;
  const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const float* uv_b = uv + (size_t)b * a.slots * a.top;
  const uint32_t* ui_b = ui + (size_t)b * a.slots * a.top;
  const uint16_t* h_b = h + (size_t)b * a.slots * a.rank;
  uint32_t* seq_b = seq + (size_t)b * (a.slots + 1);
  float* probs_b = probs ? (probs + (size_t)b * a.slots) : nullptr;
  const bool use_gumbel = (smeta != nullptr) && (smeta[b].inv_temp > 0.f);
  const SampleMeta sm = use_gumbel ? smeta[b] : SampleMeta{0, 0, 0.f, 0.f, -CUDART_INF_F, 0};
  if (t == 0) prev = seq_b[0];
  __syncthreads();
  for (uint32_t e = 0; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0) {
        seq_b[1 + e] = 0xffffffffu;
        if (probs_b) probs_b[e] = 0.f;
      }
      continue;
    }
    const float ah = bf(rb(bf(A[(size_t)prev * a.rank + t]) * bf(h_b[(size_t)e * a.rank + t])));
    for (uint32_t c = 0; c < a.top; ++c) {
      const uint32_t cand = ui_b[e * a.top + c];
      const float bv = cand < a.vocab ? bf(B[(size_t)cand * a.rank + t]) : 0.f;
      const float s = warp_sum(ah * bv);
      if (lane == 0) part[warp][c] = s;
    }
    __syncthreads();
    if (t == 0) {
      if (!use_gumbel) {
        float scores[TOPK_MAX];
        float best = -CUDART_INF_F;
        uint32_t best_id = 0xffffffffu;
        for (uint32_t c = 0; c < a.top; ++c) {
          const uint32_t cand = ui_b[e * a.top + c];
          if (cand >= a.vocab) {
            scores[c] = -CUDART_INF_F;
            continue;
          }
          float s = uv_b[e * a.top + c];
          for (uint32_t k = 0; k < a.rank / 32; ++k) s += part[k][c];
          if (a.softcap > 0.f) s = a.softcap * tanhf(s / a.softcap);
          scores[c] = isfinite(s) ? s : -CUDART_INF_F;
          if (scores[c] > best) {
            best = scores[c];
            best_id = cand;
          }
        }
        float denom = 0.f;
        if (best_id < a.vocab) {
          for (uint32_t c = 0; c < a.top; ++c) {
            if (scores[c] > -CUDART_INF_F) denom += expf(scores[c] - best);
          }
        }
        prev = best_id;
        seq_b[1 + e] = prev;
        if (probs_b) probs_b[e] = (denom > 0.f) ? (1.f / denom) : 0.f;
      } else {
        float s_val[TOPK_MAX];
        uint32_t s_id[TOPK_MAX];
        int n = 0;
        for (uint32_t c = 0; c < a.top; ++c) {
          const uint32_t cand = ui_b[e * a.top + c];
          if (cand >= a.vocab) continue;
          float s = uv_b[e * a.top + c];
          for (uint32_t k = 0; k < a.rank / 32; ++k) s += part[k][c];
          if (a.softcap > 0.f) s = a.softcap * tanhf(s / a.softcap);
          if (!isfinite(s)) continue;
          int p = n++;
          while (p > 0 && (s > s_val[p - 1] || (s == s_val[p - 1] && cand < s_id[p - 1]))) {
            s_val[p] = s_val[p - 1];
            s_id[p] = s_id[p - 1];
            --p;
          }
          s_val[p] = s;
          s_id[p] = cand;
        }
        if (n == 0) {
          prev = 0xffffffffu;
          seq_b[1 + e] = prev;
          if (probs_b) probs_b[e] = 0.f;
        } else {
          const float best_raw = s_val[0];
          float denom = 0.f;
          for (int j = 0; j < n; ++j) denom += expf(s_val[j] - best_raw);
          const bool use_margin = (sm.top_k & 0x80000000u) != 0u;
          const uint32_t tk_clean = sm.top_k & 0x7fffffffu;
          int k = (tk_clean > 0u && tk_clean < (uint32_t)n) ? (int)tk_clean : n;
          double scaled[TOPK_MAX];
          const double inv_t = (double)sm.inv_temp;
          for (int j = 0; j < k; ++j) scaled[j] = (double)s_val[j] * inv_t;
          int keep = k;
          if (sm.top_p > 0.f && sm.top_p < 1.f) {
            double ps[TOPK_MAX], ptot = 0.0;
            for (int j = 0; j < k; ++j) {
              ps[j] = exp(scaled[j] - scaled[0]);
              ptot += ps[j];
            }
            double cum = 0.0;
            int below = 0;
            for (int j = 0; j < k; ++j) {
              cum += ps[j] / ptot;
              if (cum < (double)sm.top_p) ++below;
            }
            if (below + 1 < keep) keep = below + 1;
          }
          if (isfinite(sm.min_log)) {
            const double floor_v = scaled[0] + (double)sm.min_log;
            int m = 0;
            for (int j = 0; j < keep; ++j) {
              if (scaled[j] >= floor_v) ++m;
            }
            keep = m > 0 ? m : 1;
          }
          int pick = 0;
          double best_g = -1e308;
          double second_g = -1e308;
          const uint64_t pos = sm.pos0 + (uint64_t)e;
          for (int j = 0; j < keep; ++j) {
            const double u = df2_uniform(sm.seed, pos, (uint64_t)s_id[j]);
            const double g = -log(-log(u));
            const double sc = scaled[j] + g;
            if (j == 0 || sc > best_g) {
              if (j > 0) second_g = best_g;
              best_g = sc;
              pick = j;
            } else if (sc > second_g) {
              second_g = sc;
            }
          }
          prev = s_id[pick];
          seq_b[1 + e] = prev;
          if (probs_b) {
            if (use_margin && keep > 1) {
              const float margin = (float)(best_g - second_g);
              probs_b[e] = 1.f / (1.f + expf(-margin));
            } else {
              probs_b[e] = (denom > 0.f) ? (expf(s_val[pick] - best_raw) / denom) : 0.f;
            }
          }
        }
      }
    }
    __syncthreads();
  }
}
