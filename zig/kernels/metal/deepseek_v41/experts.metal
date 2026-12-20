// DeepSeek V4.1 routed experts: the plan, down and combine of experts_kimi, a gate/up with the reference's rounding.
#include "../core/mxfp4_experts.h"

#ifndef TF_CTL
#define TF_CTL 0
#endif
#ifndef TF_DSV41_M3_OPT
#define TF_DSV41_M3_OPT 0
#endif

struct DsArgs {
  uint K, N, topk, rows_max;
  float limit;
};

constant constexpr uint DS_KMAX = 5120;

// The reference's act_quant scale exponent for a block's amax: ceil(log2(max(amax, 1e-4) / 448)) from the float's bits.
inline int ds_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline float ds_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }

// A magnitude of at most 448 as its nearest E4M3 code, ties to even (codes 0..8: subnormals and the first normal).
inline uint ds_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
  return neg ? (c | 0x80u) : c;
}

// An E4M3 code exactly: its magnitude bits placed as a half's exponent and mantissa, then scaled by 2^8.
inline float ds_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0f;
}

inline float ds_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }

// A 32-block of a bf16 row as act_quant leaves it: E4M3 codes into `code`, the power-of-two scale (NaN if not finite).
inline float ds_block(device const uint4* src, thread uchar (&code)[32]) {
  float v[32], amax = 0.0f;
  bool bad = false;
  for (uint q = 0; q < 4; ++q)
    for (uint m = 0; m < 4; ++m) {
      const float2 f = float2(as_type<bfloat2>(src[q][m]));
      v[8 * q + 2 * m] = f.x, v[8 * q + 2 * m + 1] = f.y;
    }
  for (uint j = 0; j < 32; ++j) {
    if (TF_CTL == 1 && !isfinite(v[j])) v[j] = 0.0f;
    bad |= !isfinite(v[j]);
    amax = max(amax, fabs(v[j]));
  }
  const int e = ds_exp(amax);
  for (uint j = 0; j < 32; ++j) code[j] = uchar(ds_code(min(fabs(v[j]) * ds_pow2(-e), 448.0f), signbit(v[j])));
  return bad ? NAN : ds_pow2(e);
}

// The slot's rows as act_quant leaves them (a power-of-two scale a 32-block, E4M3 codes); a non-finite block is NaN.
template <int RP>
inline uint ds_stage(threadgroup uchar* xc, threadgroup float* xs, device const bfloat* X, device const uint* pairs,
                     uint first, uint count, uint r0, uint K, uint topk, uint t) {
  const uint rn = min(uint(RP), count - r0), nb = K / 32;
  for (uint i = t; i < rn * nb; i += 256) {
    const uint r = i / nb, b = i % nb;
    uchar code[32];
    xs[i] = ds_block((device const uint4*)(X + (pairs[first + r0 + r] / topk) * K + 32 * b), code);
    for (uint j = 0; j < 32; ++j) xc[r * K + 32 * b + j] = code[j];
  }
  return rn;
}

// A staged activation as its exact float: an E4M3 code, or the same value already held as a half.
inline float ds_x(uchar c) { return ds_val(c); }
inline float ds_x(half h) { return float(h); }

// Kimi's chains (lane 8o + c: groups c, c+8, ... of output o; 32 codes in order from zero, then scales) over fp8 rows.
template <int RP, typename T>
inline void ds_chains(thread float (&acc)[2][RP], threadgroup const T* xc, threadgroup const float* xs, uint K, uint rn,
                      device const uchar* const thread (&wp)[2], const thread K3ScaleView (&ws)[2], uint c) {
  for (int v = 0; v < 2; ++v)
    for (int r = 0; r < RP; ++r) acc[v][r] = 0.0f;
  for (uint g = c; g < K / 32; g += 8) {
    float p[2][RP];
    for (int v = 0; v < 2; ++v)
      for (int r = 0; r < RP; ++r) p[v][r] = 0.0f;
    for (int h = 0; h < 2; ++h) {
      float w[2][16];
      for (int v = 0; v < 2; ++v) {
        const uint2 q = *(device const uint2*)(wp[v] + 16 * g + 8 * h);
        for (int b = 0; b < 8; ++b) {
          const float2 f = k3_fp4_pair(((b < 4 ? q.x : q.y) >> (8 * (b & 3))) & 0xFFu);
          w[v][2 * b] = f.x, w[v][2 * b + 1] = f.y;
        }
      }
      for (int r = 0; r < RP; ++r) {
        if (uint(r) >= rn) break;
        for (int j = 0; j < 16; ++j) {
          const float x = ds_x(xc[r * K + 32 * g + 16 * h + j]);
          for (int v = 0; v < 2; ++v) {
            const float s = fma(x, w[v][j], p[v][r]);
            p[v][r] = TF_CTL == 3 ? float(half(s)) : s;
          }
        }
      }
    }
    for (int v = 0; v < 2; ++v) {
      const uchar sw = k3_scale_at(ws[v], g);
      for (int r = 0; r < RP; ++r) {
        acc[v][r] = k3_scaled_fma(p[v][r] * xs[r * (K / 32) + g], sw, acc[v][r]);
      }
    }
  }
}

// Gate/up's epilogue for rows r0.. of a slot: clamps, silu(gate) * up * route weight, bf16, the block's act_quant.
template <int RP>
inline void ds_up_out(thread float (&acc)[2][RP], threadgroup float (&vals)[RP][32], device bfloat* act,
                      device const float* wts, device const uint* pairs, constant DsArgs& a, uint first, uint r0,
                      uint rn, uint nl, uint n, uint c) {
  for (int r = 0; r < RP; ++r) {
    const float g = ds_clip(float(bfloat(k3_xtree8(acc[0][r]))), -INFINITY, a.limit);
    const float u = ds_clip(float(bfloat(k3_xtree8(acc[1][r]))), -a.limit, a.limit);
    const float v = g / (1.0f + precise::exp(-g)) * u * (uint(r) < rn ? wts[pairs[first + r0 + r]] : 0.0f);
    if (c == 0) vals[r][nl] = TF_CTL == 2 ? v : float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = 0; r < RP; ++r) {
    if (c != 0 || uint(r) >= rn) continue;
    float amax = 0.0f;
    bool bad = false;
    for (uint j = 0; j < 32; ++j) bad |= !isfinite(vals[r][j]), amax = max(amax, fabs(vals[r][j]));
    const int s = ds_exp(amax);
    const float v = vals[r][nl];
    const float q = ds_val(ds_code(min(fabs(v) * ds_pow2(-s), 448.0f), signbit(v))) * ds_pow2(s);
    act[(first + r0 + r) * a.N + n] = bfloat(bad ? NAN : q);
    if (TF_CTL == 4 && n == 0 && first + r0 + r == 0) act[a.rows_max * a.topk * a.N] = bfloat(1.0f);
  }
}

// Gate and up of the slot's pairs: bf16 projections, clamps, silu(gate) * up * route weight, bf16, then act_quant.
template <int RP>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_up(
    device const bfloat* X [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]], constant DsArgs& a [[buffer(6)]],
    device const float* wts [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uchar xc[RP * DS_KMAX];
  threadgroup float xs[RP * (DS_KMAX / 32)], vals[RP][32];
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  if (w.w1p == nullptr) return;
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[2] = {w.w1p + n * rowb, w.w3p + n * rowb};
  const K3ScaleView ws[2] = {k3_scale_view(w.w1s, n, groups), k3_scale_view(w.w3s, n, groups)};
  for (uint r0 = 0; r0 < count; r0 += RP) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = ds_stage<RP>(xc, xs, X, pairs, first, count, r0, a.K, a.topk, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[2][RP];
    ds_chains<RP, uchar>(acc, xc, xs, a.K, rn, wp, ws, c);
    ds_up_out<RP>(acc, vals, act, wts, pairs, a, first, r0, rn, nl, n, c);
  }
}

// act_quant of the launch's rows once (ds_block a thread): E4M3 values as exact halves [rows][K], scales [rows][K/32].
kernel void tf_dsv41_xp_quant(device const bfloat* X [[buffer(0)]], device half* XH [[buffer(1)]],
                              device float* XS [[buffer(2)]], constant DsArgs& a [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint nb = a.K / 32;
  if (gid.x >= nb) return;
  uchar code[32];
  XS[gid.y * nb + gid.x] = ds_block((device const uint4*)(X + gid.y * a.K + 32 * gid.x), code);
  device half4* out = (device half4*)(XH + gid.y * a.K + 32 * gid.x);
  for (uint q = 0; q < 8; ++q)
    out[q] = half4(ds_val(code[4 * q]), ds_val(code[4 * q + 1]), ds_val(code[4 * q + 2]), ds_val(code[4 * q + 3]));
}


// A word's eight E2M1 codes as k3_fp4_pair's floats by shifts alone: (e0,e4) (e1,e5) (e2,e6) (e3,e7) a half2 each.
struct DsFp4W8 { float4 lo, hi; };
inline DsFp4W8 ds_fp4_word_v(uint u) {
  const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
  const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
  const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
  const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
  return { float4(float(a.x), float(b.x), float(c.x), float(d.x)),
           float4(float(a.y), float(b.y), float(c.y), float(d.y)) };
}
inline float ds_fp4_fma4(float p, float4 x4, float4 w4) {
  float s = fma(x4.x, w4.x, p); p = TF_CTL == 3 ? float(half(s)) : s;
  s = fma(x4.y, w4.y, p);       p = TF_CTL == 3 ? float(half(s)) : s;
  s = fma(x4.z, w4.z, p);       p = TF_CTL == 3 ? float(half(s)) : s;
  s = fma(x4.w, w4.w, p);       p = TF_CTL == 3 ? float(half(s)) : s;
  return p;
}
inline void ds_fp4_word(uint u, thread float (&w)[8]) {
  const DsFp4W8 v = ds_fp4_word_v(u);
  w[0] = v.lo.x, w[1] = v.lo.y, w[2] = v.lo.z, w[3] = v.lo.w;
  w[4] = v.hi.x, w[5] = v.hi.y, w[6] = v.hi.z, w[7] = v.hi.w;
}

// A row staged a 32-value group on a stride of 40 (16-bit values), so the eight chains of an output read apart.
constant constexpr uint DS_GS = 40;

// Zero-alloca register epilogue for RP in {1, 2, 4}: parallel simd_max per row + coalesced stores (0-ULP exact!).
template <uint RP>
inline void ds_up_out_reg(float4 acc0, float4 acc1, threadgroup float (&vals)[4][32], device bfloat* act,
                          device const float* wts, device const uint* pairs, constant DsArgs& a, uint first, uint r0,
                          uint rn, uint nl, uint n, uint c, uint sg, uint lane) {
  #pragma clang loop unroll(full)
  for (uint r = 0; r < RP; ++r) {
    const float g = ds_clip(float(bfloat(k3_xtree8(acc0[r]))), -INFINITY, a.limit);
    const float u = ds_clip(float(bfloat(k3_xtree8(acc1[r]))), -a.limit, a.limit);
    const float v = g / (1.0f + precise::exp(-g)) * u * (r < rn ? wts[pairs[first + r0 + r]] : 0.0f);
    if (c == 0) vals[r][nl] = TF_CTL == 2 ? v : float(bfloat(v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rn) {
    const float v = vals[sg][lane];
    const float amax = simd_max(fabs(v));
    const bool bad = simd_any(!isfinite(v));
    const int s = ds_exp(amax);
    const float q = ds_val(ds_code(min(fabs(v) * ds_pow2(-s), 448.0f), signbit(v))) * ds_pow2(s);
    const uint n0 = n - nl;
    act[(first + r0 + sg) * a.N + n0 + lane] = bfloat(bad ? NAN : q);
    if (TF_CTL == 4 && n0 == 0u && lane == 0u && first + r0 + sg == 0u) act[a.rows_max * a.topk * a.N] = bfloat(1.0f);
  }
}

// tf_dsv41_xp_up over tf_dsv41_xp_quant's values for the slots of one row: the same chains and epilogue (0-alloca!).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_upc_one(
    device const half* XH [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]], constant DsArgs& a [[buffer(6)]],
    device const float* wts [[buffer(7)]], device const float* XS [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 xh[DS_KMAX / 32 * DS_GS / 4];
  threadgroup float xs[DS_KMAX / 32], vals[32];
  if (tg.y >= nslots[0] || slots[3 * tg.y + 2] != 1) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1];
  const ExpertPtrs w = table[e];
  if (w.w1p == nullptr) return;
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp0 = w.w1p + n * rowb;
  device const uchar* const wp1 = w.w3p + n * rowb;
  const K3ScaleView ws0 = k3_scale_view(w.w1s, n, groups);
  const K3ScaleView ws1 = k3_scale_view(w.w3s, n, groups);
  const uint row = pairs[first] / a.topk;
  const device uint4* xsrc4 = (const device uint4*)(XH + row * a.K);
  for (uint i = t; i < a.K / 8; i += 256) {
    const uint4 u = xsrc4[i];
    const uint dst = (i >> 2) * (DS_GS / 4) + ((i & 3u) << 1);
    xh[dst] = as_type<half4>(u.xy);
    xh[dst + 1] = as_type<half4>(u.zw);
  }
  for (uint i = t; i < groups; i += 256) xs[i] = XS[row * groups + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint g = c; g < groups; g += 8) {
    const uint4 q0 = *(device const uint4*)(wp0 + 16 * g);
    const uint4 q1 = *(device const uint4*)(wp1 + 16 * g);
    threadgroup const half4* x = xh + g * (DS_GS / 4);
    float p0 = 0.0f, p1 = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      const DsFp4W8 w0_lo = ds_fp4_word_v(h == 0 ? q0.x : q0.z);
      const DsFp4W8 w0_hi = ds_fp4_word_v(h == 0 ? q0.y : q0.w);
      const DsFp4W8 w1_lo = ds_fp4_word_v(h == 0 ? q1.x : q1.z);
      const DsFp4W8 w1_hi = ds_fp4_word_v(h == 0 ? q1.y : q1.w);
      const float4 x0 = float4(x[4 * h + 0]);
      p0 = ds_fp4_fma4(p0, x0, w0_lo.lo); p1 = ds_fp4_fma4(p1, x0, w1_lo.lo);
      const float4 x1 = float4(x[4 * h + 1]);
      p0 = ds_fp4_fma4(p0, x1, w0_lo.hi); p1 = ds_fp4_fma4(p1, x1, w1_lo.hi);
      const float4 x2 = float4(x[4 * h + 2]);
      p0 = ds_fp4_fma4(p0, x2, w0_hi.lo); p1 = ds_fp4_fma4(p1, x2, w1_hi.lo);
      const float4 x3 = float4(x[4 * h + 3]);
      p0 = ds_fp4_fma4(p0, x3, w0_hi.hi); p1 = ds_fp4_fma4(p1, x3, w1_hi.hi);
    }
    const float xsg = xs[g];
    acc0 = k3_scaled_fma(p0 * xsg, k3_scale_at(ws0, g), acc0);
    acc1 = k3_scaled_fma(p1 * xsg, k3_scale_at(ws1, g), acc1);
  }
  const float g_val = ds_clip(float(bfloat(k3_xtree8(acc0))), -INFINITY, a.limit);
  const float u_val = ds_clip(float(bfloat(k3_xtree8(acc1))), -a.limit, a.limit);
  const float v = g_val / (1.0f + precise::exp(-g_val)) * u_val * wts[pairs[first]];
  if (c == 0u) vals[nl] = TF_CTL == 2 ? v : float(bfloat(v));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float vv = vals[lane];
    const float amax = simd_max(fabs(vv));
    const bool bad = simd_any(!isfinite(vv));
    const int s = ds_exp(amax);
    const float q = ds_val(ds_code(min(fabs(vv) * ds_pow2(-s), 448.0f), signbit(vv))) * ds_pow2(s);
    const uint n0 = tg.x * 32u;
    act[first * a.N + n0 + lane] = bfloat(bad ? NAN : q);
    if (TF_CTL == 4 && n0 == 0u && lane == 0u && first == 0u) act[a.rows_max * a.topk * a.N] = bfloat(1.0f);
  }
}

// NW matrices' chains over RP rows of a slot, each group decoded once for all rows; a row's chain is the one-row one's.
template <uint RP, uint NW, typename T, bool DOWN>
inline void ds_rows_chains(thread float (&acc)[NW][RP], device const T* X, device const float* XS,
                           const thread uint (&src)[RP], uint K, device const uchar* const thread (&wp)[NW],
                           const thread K3ScaleView (&ws)[NW], uint c) {
  const uint G = K / 32;
  #pragma clang loop unroll(full)
  for (uint v = 0; v < NW; ++v)
    #pragma clang loop unroll(full)
    for (uint r = 0; r < RP; ++r) acc[v][r] = 0.0f;
  const uint Ge = (DOWN && TF_CTL == 2 ? G - 1 : G);
#if TF_DSV41_M3_OPT
  for (uint g = c; g < Ge; g += 8) {
    uint4 q4_cur[NW];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NW; ++v) q4_cur[v] = *(device const uint4*)(wp[v] + 16 * g);
    float p[NW][RP];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NW; ++v)
      #pragma clang loop unroll(full)
      for (uint r = 0; r < RP; ++r) p[v][r] = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      DsFp4W8 wlo[NW], whi[NW];
      #pragma clang loop unroll(full)
      for (uint v = 0; v < NW; ++v) {
        wlo[v] = ds_fp4_word_v(h == 0 ? q4_cur[v].x : q4_cur[v].z);
        whi[v] = ds_fp4_word_v(h == 0 ? q4_cur[v].y : q4_cur[v].w);
      }
      #pragma clang loop unroll(full)
      for (uint r = 0; r < RP; ++r) {
        const uint sr = TF_CTL == 6 ? src[0] : src[r];
        device const uint4* xq = (device const uint4*)(X + sr * K + 32 * g + 16 * h);
        const uint4 u0 = xq[0], u1 = xq[1];
        float4 x0 = float4(as_type<vec<T, 4>>(u0.xy));
        float4 x1 = float4(as_type<vec<T, 4>>(u0.zw));
        float4 x2 = float4(as_type<vec<T, 4>>(u1.xy));
        float4 x3 = float4(as_type<vec<T, 4>>(u1.zw));
        if (DOWN && TF_CTL == 1) {
          x0 = select(x0, float4(0.0f), !isfinite(x0));
          x1 = select(x1, float4(0.0f), !isfinite(x1));
          x2 = select(x2, float4(0.0f), !isfinite(x2));
          x3 = select(x3, float4(0.0f), !isfinite(x3));
        }
        #pragma clang loop unroll(full)
        for (uint v = 0; v < NW; ++v) {
          p[v][r] = ds_fp4_fma4(p[v][r], x0, wlo[v].lo);
          p[v][r] = ds_fp4_fma4(p[v][r], x1, wlo[v].hi);
          p[v][r] = ds_fp4_fma4(p[v][r], x2, whi[v].lo);
          p[v][r] = ds_fp4_fma4(p[v][r], x3, whi[v].hi);
        }
      }
    }
    float xsr[RP];
    if (!DOWN) {
      #pragma clang loop unroll(full)
      for (uint r = 0; r < RP; ++r) xsr[r] = XS[src[r] * G + g];
    }
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NW; ++v) {
      const uchar sw = k3_scale_at(ws[v], g);
      #pragma clang loop unroll(full)
      for (uint r = 0; r < RP; ++r)
        acc[v][r] = k3_scaled_fma(DOWN ? p[v][r] : p[v][r] * xsr[r], sw, acc[v][r]);
    }
  }
#else
  for (uint g = c; g < Ge; g += 8) {
    float p[NW][RP];
    for (uint v = 0; v < NW; ++v)
      for (uint r = 0; r < RP; ++r) p[v][r] = 0.0f;
    for (int h = 0; h < 2; ++h) {
      float w[NW][16];
      for (uint v = 0; v < NW; ++v) {
        const uint2 q = *(device const uint2*)(wp[v] + 16 * g + 8 * h);
        for (int b = 0; b < 8; ++b) {
          const float2 f = k3_fp4_pair(((b < 4 ? q.x : q.y) >> (8 * (b & 3))) & 0xFFu);
          w[v][2 * b] = f.x, w[v][2 * b + 1] = f.y;
        }
      }
      for (uint r = 0; r < RP; ++r) {
        const uint sr = TF_CTL == 6 ? src[0] : src[r];
        device const vec<T, 4>* x = (device const vec<T, 4>*)(X + sr * K + 32 * g + 16 * h);
        for (int i = 0; i < 4; ++i) {
          float4 x4 = float4(x[i]);
          if (DOWN && TF_CTL == 1) x4 = select(x4, float4(0.0f), !isfinite(x4));
          for (int j = 0; j < 4; ++j)
            for (uint v = 0; v < NW; ++v) {
              const float s = fma(x4[j], w[v][4 * i + j], p[v][r]);
              p[v][r] = TF_CTL == 3 ? float(half(s)) : s;
            }
        }
      }
    }
    for (uint v = 0; v < NW; ++v) {
      const uchar sw = k3_scale_at(ws[v], g);
      for (uint r = 0; r < RP; ++r)
        acc[v][r] = k3_scaled_fma(DOWN ? p[v][r] : p[v][r] * XS[src[r] * G + g], sw, acc[v][r]);
    }
  }
#endif
}

// Rows a pass takes for m rows left: 2, 4, 6 or 8 (gate/up) and 2 or 4 (down, avoiding register spills).
inline uint ds_tier(uint m, bool down) { return m <= 2 ? 2u : m <= 4 || down ? 4u : m <= 6 ? 6u : 8u; }

// Gate/up of rows r0..r0+rn of a slot over tf_dsv41_xp_quant's values, one weight decode for all, then the epilogue.
template <uint RP>
inline void ds_upc_pass(threadgroup float* vals, device const half* XH, device const float* XS,
                        device const uint* pairs, device bfloat* act, constant DsArgs& a, device const float* wts,
                        device const uchar* const thread (&wp)[2], const thread K3ScaleView (&ws)[2],
                        uint first, uint r0, uint rn, uint nl, uint n, uint c) {
  uint src[RP];
  for (uint r = 0; r < RP; ++r) src[r] = pairs[first + r0 + min(r, rn - 1)] / a.topk;
  float acc[2][RP];
  ds_rows_chains<RP, 2, half, false>(acc, XH, XS, src, a.K, wp, ws, c);
  ds_up_out<RP>(acc, *(threadgroup float(*)[RP][32])vals, act, wts, pairs, a, first, r0, rn, nl, n, c);
}

// Zero-alloca register gate/up of RP in {2, 4} rows: exact same 0-ULP FP32 chains as ds_upc_pass!
template <uint RP>
inline void ds_upc_pass_reg(threadgroup float (&vals)[4][32], device const half* XH, device const float* XS,
                            device const uint* pairs, device bfloat* act, constant DsArgs& a, device const float* wts,
                            device const uchar* wp0, device const uchar* wp1, const thread K3ScaleView& ws0, const thread K3ScaleView& ws1,
                            uint first, uint r0, uint rn, uint nl, uint n, uint c, uint sg, uint lane) {
  const uint G = a.K / 32;
  uint4 src = uint4(0u);
  #pragma clang loop unroll(full)
  for (uint r = 0; r < RP; ++r) src[r] = pairs[first + r0 + min(r, rn - 1)] / a.topk;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  for (uint g = c; g < G; g += 8) {
    const uint4 q0 = *(device const uint4*)(wp0 + 16 * g);
    const uint4 q1 = *(device const uint4*)(wp1 + 16 * g);
    float4 p0 = float4(0.0f), p1 = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      const DsFp4W8 w0_lo = ds_fp4_word_v(h == 0 ? q0.x : q0.z);
      const DsFp4W8 w0_hi = ds_fp4_word_v(h == 0 ? q0.y : q0.w);
      const DsFp4W8 w1_lo = ds_fp4_word_v(h == 0 ? q1.x : q1.z);
      const DsFp4W8 w1_hi = ds_fp4_word_v(h == 0 ? q1.y : q1.w);
      #pragma clang loop unroll(full)
      for (uint r = 0; r < RP; ++r) {
        const uint sr = TF_CTL == 6 ? src.x : src[r];
        device const uint4* xq = (device const uint4*)(XH + sr * a.K + 32 * g + 16 * h);
        const uint4 u0 = xq[0], u1 = xq[1];
        const float4 x0 = float4(as_type<half4>(u0.xy));
        const float4 x1 = float4(as_type<half4>(u0.zw));
        const float4 x2 = float4(as_type<half4>(u1.xy));
        const float4 x3 = float4(as_type<half4>(u1.zw));
        p0[r] = ds_fp4_fma4(p0[r], x0, w0_lo.lo); p1[r] = ds_fp4_fma4(p1[r], x0, w1_lo.lo);
        p0[r] = ds_fp4_fma4(p0[r], x1, w0_lo.hi); p1[r] = ds_fp4_fma4(p1[r], x1, w1_lo.hi);
        p0[r] = ds_fp4_fma4(p0[r], x2, w0_hi.lo); p1[r] = ds_fp4_fma4(p1[r], x2, w1_hi.lo);
        p0[r] = ds_fp4_fma4(p0[r], x3, w0_hi.hi); p1[r] = ds_fp4_fma4(p1[r], x3, w1_hi.hi);
      }
    }
    const uchar sw0 = k3_scale_at(ws0, g), sw1 = k3_scale_at(ws1, g);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < RP; ++r) {
      const float xsr = XS[src[r] * G + g];
      acc0[r] = k3_scaled_fma(p0[r] * xsr, sw0, acc0[r]);
      acc1[r] = k3_scaled_fma(p1[r] * xsr, sw1, acc1[r]);
    }
  }
  ds_up_out_reg<RP>(acc0, acc1, vals, act, wts, pairs, a, first, r0, rn, nl, n, c, sg, lane);
}

// tf_dsv41_xp_upc_one for the slots of 2 to 16 rows: each row's bits as alone, whatever rows share its pass (0-alloca!).
template <bool COMPACT>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_upc_rows_t(
    device const half* XH [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]], constant DsArgs& a [[buffer(6)]],
    device const float* wts [[buffer(7)]], device const float* XS [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float vals[4][32];
  const uint sy = COMPACT ? (tg.y + nslots[1]) : tg.y;
  if (sy >= nslots[0] || slots[3 * sy + 2] < 2) return;
  const uint e = slots[3 * sy], first = slots[3 * sy + 1], count = slots[3 * sy + 2];
  const ExpertPtrs w = table[e];
  if (w.w1p == nullptr) return;
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp0 = w.w1p + n * rowb;
  device const uchar* const wp1 = w.w3p + n * rowb;
  const K3ScaleView ws0 = k3_scale_view(w.w1s, n, groups);
  const K3ScaleView ws1 = k3_scale_view(w.w3s, n, groups);
  for (uint r0 = 0, rp; r0 < count; r0 += rp) {
    rp = (count - r0 <= 2u) ? 2u : 4u;
    const uint rn = min(rp, count - r0);
    if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rp == 2u) ds_upc_pass_reg<2u>(vals, XH, XS, pairs, act, a, wts, wp0, wp1, ws0, ws1, first, r0, rn, nl, n, c, sg, lane);
    else          ds_upc_pass_reg<4u>(vals, XH, XS, pairs, act, a, wts, wp0, wp1, ws0, ws1, first, r0, rn, nl, n, c, sg, lane);
  }
}
template [[host_name("tf_dsv41_xp_upc_rows")]] [[kernel]] decltype(tf_dsv41_xp_upc_rows_t<false>) tf_dsv41_xp_upc_rows_t<false>;
template [[host_name("tf_dsv41_xp_upc_rows_c")]] [[kernel]] decltype(tf_dsv41_xp_upc_rows_t<true>) tf_dsv41_xp_upc_rows_t<true>;

// DeepSeek's copy of Kimi K3's down (k3_stage, k3_xp_chains) for one row (ONE) or more, RP rows a pass.
template <int RP, bool ONE>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* out [[buffer(5)]], constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[RP * 3072];
  if (tg.y >= nslots[0] || (slots[3 * tg.y + 2] == 1) != ONE) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  const ExpertPtrs w = table[e];
  if (w.w2p == nullptr) return;
  const uint n = tg.x * 32 + sg * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp[1] = {w.w2p + n * rowb};
  const K3ScaleView ws[1] = {k3_scale_view(w.w2s, n, groups)};
  for (uint r0 = 0; r0 < count; r0 += RP) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = k3_stage<RP>(xs, act, pairs, first, count, r0, a.K, a.topk, false, t, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[1][RP];
    k3_xp_chains<RP, 1>(acc, xs, a.K, rn, wp, ws, c);
    for (int r = 0; r < RP; ++r) {
      const float v = k3_xtree8(acc[0][r]);
      if (c == 0 && uint(r) < rn) out[(first + r0 + r) * a.N + n] = bfloat(v);
      if (TF_CTL == 4 && c == 0 && n == 0 && first + r0 + r == 0) out[a.rows_max * a.topk * a.N] = bfloat(1.0f);
    }
  }
}

// Kimi's down of rows r0..r0+rn of a slot (act by pair position), one weight decode for all rows.
template <uint RP>
inline void ds_down_pass(device const bfloat* act, device bfloat* out, constant XpArgs& a,
                         device const uchar* const thread (&wp)[1], const thread K3ScaleView (&ws)[1],
                         uint first, uint r0, uint rn, uint n, uint c) {
  uint src[RP];
  for (uint r = 0; r < RP; ++r) src[r] = first + r0 + min(r, rn - 1);
  float acc[1][RP];
  ds_rows_chains<RP, 1, bfloat, true>(acc, act, nullptr, src, a.K, wp, ws, c);
  for (uint r = 0; r < RP; ++r) {
    const float v = k3_xtree8(acc[0][r]);
    if (c == 0 && r < rn) out[(first + r0 + r) * a.N + n] = bfloat(v);
    if (TF_CTL == 4 && c == 0 && n == 0 && first + r0 + r == 0) out[a.rows_max * a.topk * a.N] = bfloat(1.0f);
  }
}

// Zero-alloca register down of RP in {2, 4} rows: exact same 0-ULP FP32 chains as ds_down_pass!
template <uint RP>
inline void ds_down_pass_reg(device const bfloat* act, device bfloat* out, constant XpArgs& a,
                             device const uchar* wp, const thread K3ScaleView& ws,
                             uint first, uint r0, uint rn, uint n, uint c) {
  const uint G = a.K / 32;
  const uint Ge = (TF_CTL == 2 ? G - 1 : G);
  uint4 src = uint4(0u);
  #pragma clang loop unroll(full)
  for (uint r = 0; r < RP; ++r) src[r] = first + r0 + min(r, rn - 1);
  float4 acc = float4(0.0f);
  for (uint g = c; g < Ge; g += 8) {
    const uint4 q = *(device const uint4*)(wp + 16 * g);
    float4 p = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      const DsFp4W8 wlo = ds_fp4_word_v(h == 0 ? q.x : q.z);
      const DsFp4W8 whi = ds_fp4_word_v(h == 0 ? q.y : q.w);
      #pragma clang loop unroll(full)
      for (uint r = 0; r < RP; ++r) {
        const uint sr = TF_CTL == 6 ? src.x : src[r];
        device const uint4* xq = (device const uint4*)(act + sr * a.K + 32 * g + 16 * h);
        const uint4 u0 = xq[0], u1 = xq[1];
        float4 x0 = float4(as_type<bfloat4>(u0.xy));
        float4 x1 = float4(as_type<bfloat4>(u0.zw));
        float4 x2 = float4(as_type<bfloat4>(u1.xy));
        float4 x3 = float4(as_type<bfloat4>(u1.zw));
        if (TF_CTL == 1) {
          x0 = select(x0, float4(0.0f), !isfinite(x0));
          x1 = select(x1, float4(0.0f), !isfinite(x1));
          x2 = select(x2, float4(0.0f), !isfinite(x2));
          x3 = select(x3, float4(0.0f), !isfinite(x3));
        }
        p[r] = ds_fp4_fma4(p[r], x0, wlo.lo);
        p[r] = ds_fp4_fma4(p[r], x1, wlo.hi);
        p[r] = ds_fp4_fma4(p[r], x2, whi.lo);
        p[r] = ds_fp4_fma4(p[r], x3, whi.hi);
      }
    }
    const uchar sw = k3_scale_at(ws, g);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < RP; ++r) acc[r] = k3_scaled_fma(p[r], sw, acc[r]);
  }
  #pragma clang loop unroll(full)
  for (uint r = 0; r < RP; ++r) {
    const float v = k3_xtree8(acc[r]);
    if (c == 0 && r < rn) out[(first + r0 + r) * a.N + n] = bfloat(v);
    if (TF_CTL == 4 && c == 0 && n == 0 && first + r0 + r == 0) out[a.rows_max * a.topk * a.N] = bfloat(1.0f);
  }
}

// tf_dsv41_xp_down_one for the slots of 2 to 16 rows: each row's bits as alone, whatever rows share its pass (0-alloca!).
template <bool COMPACT>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down_rows_t(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* out [[buffer(5)]], constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint sy = COMPACT ? (tg.y + nslots[1]) : tg.y;
  if (sy >= nslots[0] || slots[3 * sy + 2] < 2) return;
  const uint e = slots[3 * sy], first = slots[3 * sy + 1], count = slots[3 * sy + 2];
  const ExpertPtrs w = table[e];
  if (w.w2p == nullptr) return;
  const uint n = tg.x * 32 + sg * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp = w.w2p + n * rowb;
  const K3ScaleView ws = k3_scale_view(w.w2s, n, groups);
  for (uint r0 = 0, rp; r0 < count; r0 += rp) {
    rp = (count - r0 <= 2u) ? 2u : 4u;
    const uint rn = min(rp, count - r0);
    if (rp == 2u) ds_down_pass_reg<2u>(act, out, a, wp, ws, first, r0, rn, n, c);
    else          ds_down_pass_reg<4u>(act, out, a, wp, ws, first, r0, rn, n, c);
  }
}
template [[host_name("tf_dsv41_xp_down_rows")]] [[kernel]] decltype(tf_dsv41_xp_down_rows_t<false>) tf_dsv41_xp_down_rows_t<false>;
template [[host_name("tf_dsv41_xp_down_rows_c")]] [[kernel]] decltype(tf_dsv41_xp_down_rows_t<true>) tf_dsv41_xp_down_rows_t<true>;

#define DS_UP(RP) \
  template [[host_name("tf_dsv41_xp_up_r" #RP)]] [[kernel]] decltype(tf_dsv41_xp_up<RP>) tf_dsv41_xp_up<RP>;
DS_UP(1)
DS_UP(2)
DS_UP(4)

// One group of a down chain over bf16 x: 32 codes from zero in k3_xp_chains' order, then its scaled fma.
inline float ds_dgroup(float acc, device const uchar* q, threadgroup const ushort4* x, uchar s) {
  const uint2 q0 = *(device const uint2*)q, q1 = *(device const uint2*)(q + 8);
  float p = 0.0f;
  for (int h = 0; h < 2; ++h) {
    float lo[8], hi[8];
    ds_fp4_word(h == 0 ? q0.x : q1.x, lo);
    ds_fp4_word(h == 0 ? q0.y : q1.y, hi);
    for (int i = 0; i < 4; ++i) {
      float4 x4 = float4(as_type<bfloat4>(x[4 * h + i]));
      if (TF_CTL == 1) x4 = select(x4, float4(0.0f), !isfinite(x4));
      for (int j = 0; j < 4; ++j) {
        const float s2 = fma(x4[j], 4 * i + j < 8 ? lo[4 * i + j] : hi[4 * i + j - 8], p);
        p = TF_CTL == 3 ? float(half(s2)) : s2;
      }
    }
  }
  return k3_scaled_fma(p, s, acc);
}

// One group of a down chain over device bf16 x (direct L1 read, 0 TGEM!): exact same FP32 chain as ds_dgroup.
inline float ds_dgroup_dev(float acc, device const uchar* q, device const ushort4* x, uchar s) {
  const uint4 qv = *(device const uint4*)q;
  float p = 0.0f;
  for (int h = 0; h < 2; ++h) {
    float lo[8], hi[8];
    ds_fp4_word(h == 0 ? qv.x : qv.z, lo);
    ds_fp4_word(h == 0 ? qv.y : qv.w, hi);
    for (int i = 0; i < 4; ++i) {
      float4 x4 = float4(as_type<bfloat4>(x[4 * h + i]));
      if (TF_CTL == 1) x4 = select(x4, float4(0.0f), !isfinite(x4));
      for (int j = 0; j < 4; ++j) {
        const float s2 = fma(x4[j], 4 * i + j < 8 ? lo[4 * i + j] : hi[4 * i + j - 8], p);
        p = TF_CTL == 3 ? float(half(s2)) : s2;
      }
    }
  }
  return k3_scaled_fma(p, s, acc);
}

// Zero-alloca register down group over TG bf16 x (exact 0-ULP FP32 chain as ds_dgroup).
inline float ds_dgroup_reg(float acc, device const uchar* q, threadgroup const ushort4* x, uchar s) {
  const uint4 qv = *(device const uint4*)q;
  float p = 0.0f;
  #pragma clang loop unroll(full)
  for (int h = 0; h < 2; ++h) {
    const DsFp4W8 w_lo = ds_fp4_word_v(h == 0 ? qv.x : qv.z);
    const DsFp4W8 w_hi = ds_fp4_word_v(h == 0 ? qv.y : qv.w);
    float4 x0 = float4(as_type<bfloat4>(x[4 * h + 0]));
    float4 x1 = float4(as_type<bfloat4>(x[4 * h + 1]));
    float4 x2 = float4(as_type<bfloat4>(x[4 * h + 2]));
    float4 x3 = float4(as_type<bfloat4>(x[4 * h + 3]));
    if (TF_CTL == 1) {
      x0 = select(x0, float4(0.0f), !isfinite(x0));
      x1 = select(x1, float4(0.0f), !isfinite(x1));
      x2 = select(x2, float4(0.0f), !isfinite(x2));
      x3 = select(x3, float4(0.0f), !isfinite(x3));
    }
    p = ds_fp4_fma4(p, x0, w_lo.lo);
    p = ds_fp4_fma4(p, x1, w_lo.hi);
    p = ds_fp4_fma4(p, x2, w_hi.lo);
    p = ds_fp4_fma4(p, x3, w_hi.hi);
  }
  return k3_scaled_fma(p, s, acc);
}

// Kimi's down for the slots of one row (lane 8o + c runs chain c of output o), zero-alloca register decode.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down_one(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* out [[buffer(5)]], constant XpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort4 xb[3072 / 32 * DS_GS / 4];
  if (tg.y >= nslots[0] || slots[3 * tg.y + 2] != 1) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1];
  const ExpertPtrs w = table[e];
  if (w.w2p == nullptr) return;
  const uint n = tg.x * 32 + sg * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
#if TF_DSV41_M3_OPT
  const device uint4* asrc4 = (const device uint4*)(act + first * a.K);
  for (uint i = t; i < a.K / 8; i += 256) {
    const uint4 u = asrc4[i];
    const uint dst = (i >> 2) * (DS_GS / 4) + ((i & 3u) << 1);
    xb[dst] = as_type<ushort4>(u.xy);
    xb[dst + 1] = as_type<ushort4>(u.zw);
  }
#else
  for (uint i = t; i < a.K / 4; i += 256) xb[(i / 8) * (DS_GS / 4) + i % 8] = ((device const ushort4*)(act + first * a.K))[i];
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uchar* wp = w.w2p + n * rowb;
  const K3ScaleView ws = k3_scale_view(w.w2s, n, groups);
  float acc = 0.0f;
  for (uint g = c; g < (TF_CTL == 2 ? groups - 1 : groups); g += 8) acc = ds_dgroup_reg(acc, wp + 16 * g, xb + g * (DS_GS / 4), k3_scale_at(ws, g));
  const float v = k3_xtree8(acc);
  if (c == 0) out[first * a.N + n] = bfloat(v);
  if (TF_CTL == 4 && c == 0 && n == 0 && first == 0) out[a.rows_max * a.topk * a.N] = bfloat(1.0f);
}

// ---------------------------------------------------------------------------
// Unsorted small-batch (P = rows * topk <= 16) & Dynamic Split-K MoE kernels.
// Indexed directly by pair_idx in 0..P-1 (tok = pair_idx / topk): skips
// route_plan completely and writes identity/NOWHERE into `where[pair_idx]`.
// ---------------------------------------------------------------------------

struct DsUnsortedArgs {
  uint K, N, topk, pairs, experts, split_k;
  float limit;
};

// Unsorted small-batch gate/up (P <= 16): reads pick[pair_idx] directly, 0-ULP identical to tf_dsv41_xp_upc_one.
// TG memory: 160 * 10 * 8 (12800) + 160 * 4 (640) + 32 * 4 (128) = 13568 bytes.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_up_unsorted_p16(
    device const half* XH [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* pick [[buffer(2)]], device const float* wts [[buffer(3)]],
    device bfloat* act [[buffer(4)]], device uint* where [[buffer(5)]],
    constant DsUnsortedArgs& a [[buffer(6)]], device const float* XS [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 xh[DS_KMAX / 32 * DS_GS / 4];
  threadgroup float xs[DS_KMAX / 32], vals[32];
  const uint pair_idx = tg.y;
  if (pair_idx >= a.pairs) return;
  const uint e = pick[pair_idx];
  if (tg.x == 0u && t == 0u) where[pair_idx] = (e < a.experts) ? pair_idx : NOWHERE;
  if (e >= a.experts) return;
  const ExpertPtrs w = table[e];
  if (w.w1p == nullptr) return;
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  device const uchar* const wp0 = w.w1p + ulong(n) * rowb;
  device const uchar* const wp1 = w.w3p + ulong(n) * rowb;
  const K3ScaleView ws0 = k3_scale_view(w.w1s, n, groups);
  const K3ScaleView ws1 = k3_scale_view(w.w3s, n, groups);
  const uint row = pair_idx / a.topk;
  const device uint4* xsrc4 = (const device uint4*)(XH + ulong(row) * a.K);
  for (uint i = t; i < a.K / 8; i += 256) {
    const uint4 u = xsrc4[i];
    const uint dst = (i >> 2) * (DS_GS / 4) + ((i & 3u) << 1);
    xh[dst] = as_type<half4>(u.xy);
    xh[dst + 1] = as_type<half4>(u.zw);
  }
  for (uint i = t; i < groups; i += 256) xs[i] = XS[ulong(row) * groups + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint g = c; g < groups; g += 8) {
    const uint4 q0 = *(device const uint4*)(wp0 + 16 * g);
    const uint4 q1 = *(device const uint4*)(wp1 + 16 * g);
    threadgroup const half4* x = xh + g * (DS_GS / 4);
    float p0 = 0.0f, p1 = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      const DsFp4W8 w0_lo = ds_fp4_word_v(h == 0 ? q0.x : q0.z);
      const DsFp4W8 w0_hi = ds_fp4_word_v(h == 0 ? q0.y : q0.w);
      const DsFp4W8 w1_lo = ds_fp4_word_v(h == 0 ? q1.x : q1.z);
      const DsFp4W8 w1_hi = ds_fp4_word_v(h == 0 ? q1.y : q1.w);
      const float4 x0 = float4(x[4 * h + 0]);
      p0 = ds_fp4_fma4(p0, x0, w0_lo.lo); p1 = ds_fp4_fma4(p1, x0, w1_lo.lo);
      const float4 x1 = float4(x[4 * h + 1]);
      p0 = ds_fp4_fma4(p0, x1, w0_lo.hi); p1 = ds_fp4_fma4(p1, x1, w1_lo.hi);
      const float4 x2 = float4(x[4 * h + 2]);
      p0 = ds_fp4_fma4(p0, x2, w0_hi.lo); p1 = ds_fp4_fma4(p1, x2, w1_hi.lo);
      const float4 x3 = float4(x[4 * h + 3]);
      p0 = ds_fp4_fma4(p0, x3, w0_hi.hi); p1 = ds_fp4_fma4(p1, x3, w1_hi.hi);
    }
    const float xsg = xs[g];
    acc0 = k3_scaled_fma(p0 * xsg, k3_scale_at(ws0, g), acc0);
    acc1 = k3_scaled_fma(p1 * xsg, k3_scale_at(ws1, g), acc1);
  }
  const float g_val = ds_clip(float(bfloat(k3_xtree8(acc0))), -INFINITY, a.limit);
  const float u_val = ds_clip(float(bfloat(k3_xtree8(acc1))), -a.limit, a.limit);
  const float v = g_val / (1.0f + precise::exp(-g_val)) * u_val * wts[pair_idx];
  if (c == 0u) vals[nl] = TF_CTL == 2 ? v : float(bfloat(v));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float vv = vals[lane];
    const float amax = simd_max(fabs(vv));
    const bool bad = simd_any(!isfinite(vv));
    const int sc = ds_exp(amax);
    const float q = ds_val(ds_code(min(fabs(vv) * ds_pow2(-sc), 448.0f), signbit(vv))) * ds_pow2(sc);
    act[ulong(pair_idx) * a.N + tg.x * 32 + lane] = bfloat(bad ? NAN : q);
  }
}

// Unsorted small-batch down (P <= 16): reads pick[pair_idx] and act[pair_idx, :] directly, 0-ULP identical to down_one.
// TG memory: 96 * 10 * 8 = 7680 bytes.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down_unsorted_p16(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* pick [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant DsUnsortedArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort4 xb[3072 / 32 * DS_GS / 4];
  const uint pair_idx = tg.y;
  if (pair_idx >= a.pairs) return;
  const uint e = pick[pair_idx];
  if (e >= a.experts) return;
  const ExpertPtrs w = table[e];
  if (w.w2p == nullptr) return;
  const uint n = tg.x * 32 + sg * 4 + (lane >> 3), c = lane & 7, rowb = a.K / 2, groups = a.K / 32;
  const device uint4* asrc4 = (const device uint4*)(act + ulong(pair_idx) * a.K);
  for (uint i = t; i < a.K / 8; i += 256) {
    const uint4 u = asrc4[i];
    const uint dst = (i >> 2) * (DS_GS / 4) + ((i & 3u) << 1);
    xb[dst] = as_type<ushort4>(u.xy);
    xb[dst + 1] = as_type<ushort4>(u.zw);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uchar* const wp = w.w2p + ulong(n) * rowb;
  const K3ScaleView ws = k3_scale_view(w.w2s, n, groups);
  float acc = 0.0f;
  const uint Ge = (TF_CTL == 2 ? groups - 1 : groups);
  for (uint g = c; g < Ge; g += 8) acc = ds_dgroup_reg(acc, wp + 16 * g, xb + g * (DS_GS / 4), k3_scale_at(ws, g));
  const float v = k3_xtree8(acc);
  if (c == 0u) out[ulong(pair_idx) * a.N + n] = bfloat(v);
}

// Split-K unsorted gate/up stage 1: computes FP32 gate/up partial sums per K-slice s_idx in 0..split_k-1.
// Requires split_k in {2, 4} and K % (128 * split_k) == 0.
// TG memory: 80 * 10 * 8 (6400) + 80 * 4 (320) = 6720 bytes.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_up_unsorted_splitk(
    device const half* XH [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* pick [[buffer(2)]], device float2* partials [[buffer(3)]],
    device uint* where [[buffer(4)]], constant DsUnsortedArgs& a [[buffer(5)]],
    device const float* XS [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 xh[(DS_KMAX / 32 / 2) * (DS_GS / 4)];
  threadgroup float xs[DS_KMAX / 32 / 2];
  const uint pair_idx = tg.y, s_idx = tg.z;
  if (pair_idx >= a.pairs || s_idx >= a.split_k) return;
  const uint e = pick[pair_idx];
  if (tg.x == 0u && s_idx == 0u && t == 0u) where[pair_idx] = (e < a.experts) ? pair_idx : NOWHERE;
  if (e >= a.experts) return;
  const ExpertPtrs w = table[e];
  if (w.w1p == nullptr) return;
  const uint nl = sg * 4 + (lane >> 3), n = tg.x * 32 + nl, c = lane & 7;
  const uint rowb = a.K / 2, groups = a.K / 32;
  const uint k_per = a.K / a.split_k, g_per = groups / a.split_k;
  const uint k_start = s_idx * k_per, g_start = s_idx * g_per;
  const uint row = pair_idx / a.topk;
  const device uint4* xsrc4 = (const device uint4*)(XH + ulong(row) * a.K + k_start);
  for (uint i = t; i < k_per / 8; i += 256) {
    const uint4 u = xsrc4[i];
    const uint dst = (i >> 2) * (DS_GS / 4) + ((i & 3u) << 1);
    xh[dst] = as_type<half4>(u.xy);
    xh[dst + 1] = as_type<half4>(u.zw);
  }
  for (uint i = t; i < g_per; i += 256) xs[i] = XS[ulong(row) * groups + g_start + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uchar* const wp0 = w.w1p + ulong(n) * rowb;
  device const uchar* const wp1 = w.w3p + ulong(n) * rowb;
  const K3ScaleView ws0 = k3_scale_view(w.w1s, n, groups);
  const K3ScaleView ws1 = k3_scale_view(w.w3s, n, groups);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint lg = c; lg < g_per; lg += 8) {
    const uint g = g_start + lg;
    const uint4 q0 = *(device const uint4*)(wp0 + 16 * g);
    const uint4 q1 = *(device const uint4*)(wp1 + 16 * g);
    threadgroup const half4* x = xh + lg * (DS_GS / 4);
    float p0 = 0.0f, p1 = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
      const DsFp4W8 w0_lo = ds_fp4_word_v(h == 0 ? q0.x : q0.z);
      const DsFp4W8 w0_hi = ds_fp4_word_v(h == 0 ? q0.y : q0.w);
      const DsFp4W8 w1_lo = ds_fp4_word_v(h == 0 ? q1.x : q1.z);
      const DsFp4W8 w1_hi = ds_fp4_word_v(h == 0 ? q1.y : q1.w);
      const float4 x0 = float4(x[4 * h + 0]);
      p0 = ds_fp4_fma4(p0, x0, w0_lo.lo); p1 = ds_fp4_fma4(p1, x0, w1_lo.lo);
      const float4 x1 = float4(x[4 * h + 1]);
      p0 = ds_fp4_fma4(p0, x1, w0_lo.hi); p1 = ds_fp4_fma4(p1, x1, w1_lo.hi);
      const float4 x2 = float4(x[4 * h + 2]);
      p0 = ds_fp4_fma4(p0, x2, w0_hi.lo); p1 = ds_fp4_fma4(p1, x2, w1_hi.lo);
      const float4 x3 = float4(x[4 * h + 3]);
      p0 = ds_fp4_fma4(p0, x3, w0_hi.hi); p1 = ds_fp4_fma4(p1, x3, w1_hi.hi);
    }
    const float xsg = xs[lg];
    acc0 = k3_scaled_fma(p0 * xsg, k3_scale_at(ws0, g), acc0);
    acc1 = k3_scaled_fma(p1 * xsg, k3_scale_at(ws1, g), acc1);
  }
  const float part0 = k3_xtree8(acc0);
  const float part1 = k3_xtree8(acc1);
  if (c == 0u) partials[(ulong(pair_idx) * a.split_k + s_idx) * a.N + n] = float2(part0, part1);
}

// Split-K unsorted gate/up stage 2: deterministic fixed-order reduction (0..split_k-1) + clamped SwiGLU + act_quant.
// TG memory: 0 bytes (128 threads = 4 simdgroups, 1 simdgroup per 32-element act_quant block).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xp_up_unsorted_reduce(
    device const float2* partials [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* pick [[buffer(2)]], device const float* wts [[buffer(3)]],
    device bfloat* act [[buffer(4)]], constant DsUnsortedArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pair_idx = tg.y;
  const uint blk = tg.x * 4u + sg;
  if (pair_idx >= a.pairs || blk >= a.N / 32u) return;
  const uint e = pick[pair_idx];
  if (e >= a.experts || table[e].w1p == nullptr) return;
  const uint n = blk * 32u + lane;
  float sum0 = 0.0f, sum1 = 0.0f;
  for (uint s = 0u; s < a.split_k; ++s) {
    const float2 pv = partials[(ulong(pair_idx) * a.split_k + s) * a.N + n];
    sum0 += pv.x;
    sum1 += pv.y;
  }
  const float g_val = ds_clip(float(bfloat(sum0)), -INFINITY, a.limit);
  const float u_val = ds_clip(float(bfloat(sum1)), -a.limit, a.limit);
  const float v = g_val / (1.0f + precise::exp(-g_val)) * u_val * wts[pair_idx];
  const float vv = TF_CTL == 2 ? v : float(bfloat(v));
  const float amax = simd_max(fabs(vv));
  const bool bad = simd_any(!isfinite(vv));
  const int sc = ds_exp(amax);
  const float q = ds_val(ds_code(min(fabs(vv) * ds_pow2(-sc), 448.0f), signbit(vv))) * ds_pow2(sc);
  act[ulong(pair_idx) * a.N + n] = bfloat(bad ? NAN : q);
}

// Split-K unsorted down stage 1: computes FP32 partial sums per K-slice s_idx in 0..split_k-1.
// Requires split_k in {2, 4} and K % (128 * split_k) == 0.
// TG memory: 48 * 10 * 8 = 3840 bytes.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down_unsorted_splitk(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* pick [[buffer(2)]], device float* partials [[buffer(3)]],
    constant DsUnsortedArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort4 xb[(3072 / 32 / 2) * (DS_GS / 4)];
  const uint pair_idx = tg.y, s_idx = tg.z;
  if (pair_idx >= a.pairs || s_idx >= a.split_k) return;
  const uint e = pick[pair_idx];
  if (e >= a.experts) return;
  const ExpertPtrs w = table[e];
  if (w.w2p == nullptr) return;
  const uint n = tg.x * 32 + sg * 4 + (lane >> 3), c = lane & 7;
  const uint rowb = a.K / 2, groups = a.K / 32;
  const uint k_per = a.K / a.split_k, g_per = groups / a.split_k;
  const uint k_start = s_idx * k_per, g_start = s_idx * g_per;
  const device uint4* asrc4 = (const device uint4*)(act + ulong(pair_idx) * a.K + k_start);
  for (uint i = t; i < k_per / 8; i += 256) {
    const uint4 u = asrc4[i];
    const uint dst = (i >> 2) * (DS_GS / 4) + ((i & 3u) << 1);
    xb[dst] = as_type<ushort4>(u.xy);
    xb[dst + 1] = as_type<ushort4>(u.zw);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const uchar* const wp = w.w2p + ulong(n) * rowb;
  const K3ScaleView ws = k3_scale_view(w.w2s, n, groups);
  float acc = 0.0f;
  for (uint lg = c; lg < g_per; lg += 8) {
    const uint g = g_start + lg;
    acc = ds_dgroup_reg(acc, wp + 16 * g, xb + lg * (DS_GS / 4), k3_scale_at(ws, g));
  }
  const float part = k3_xtree8(acc);
  if (c == 0u) partials[(ulong(pair_idx) * a.split_k + s_idx) * a.N + n] = part;
}

// Split-K unsorted down stage 2: deterministic fixed-order reduction (0..split_k-1) -> bf16 out[pair_idx, n].
// TG memory: 0 bytes.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_xp_down_unsorted_reduce(
    device const float* partials [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* pick [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant DsUnsortedArgs& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint n = gid.x, pair_idx = gid.y;
  if (n >= a.N || pair_idx >= a.pairs) return;
  const uint e = pick[pair_idx];
  if (e >= a.experts || table[e].w2p == nullptr) return;
  float sum = 0.0f;
  for (uint s = 0u; s < a.split_k; ++s) {
    sum += partials[(ulong(pair_idx) * a.split_k + s) * a.N + n];
  }
  out[ulong(pair_idx) * a.N + n] = bfloat(sum);
}
