// DeepSeek V4.1 dense FP8, 2-16 BF16 rows on simdgroup MMA: 8 columns a group, K split over simdgroups, one tree.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define TF_FP8_TILE_HAS_NAX 1
#else
#define TF_FP8_TILE_HAS_NAX 0
#endif
using namespace metal;

#ifndef TF_CTL
#define TF_CTL 0
#endif
#ifndef TF_DSV41_M3_OPT
#define TF_DSV41_M3_OPT 0
#endif
#ifndef TF_DSV41_M3_BF16_STAGE
#define TF_DSV41_M3_BF16_STAGE 0
#endif

struct TfDsv41Fp8TileArgs {
  uint K, N, R, groups, per, sgs;
  long xs, ws, ss, ys; // byte strides between the launches of a batch (grid y)
};

#define TF_TLD 36  // staged row stride of one column's 32 decoded K values (floats)
#if TF_DSV41_M3_OPT
#define TF_TLV 7   // pair-tree levels (max_per = 64 for K=15360 -> needs log2(64)+1 = 7 levels!)
#else
#define TF_TLV 10  // pair-tree levels a simdgroup's slice holds (up to 512 groups)
#endif

inline float tf_dsv41_tile_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float tf_dsv41_tile_e8m0(uint code) {
  if (code == 255u) return NAN;
  return as_type<float>(code == 0u ? 0x00400000u : code << 23);
}

inline float tf_dsv41_tile_x(uint bits) {
  const float v = as_type<float>(bits << 16);
  return (TF_CTL == 1 && !isfinite(v)) ? 0.0f : v;
}

// Two codes of a word (bytes b, b + 2) as a half2 holding value / 256, sign included (the row kernel's fast path).
inline half2 tf_dsv41_tile_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8));
}

// Eight weights of one column; a NaN code (0x7F, 0xFF) or a scale past 2^120 takes the per-code path, the same values.
inline void tf_dsv41_tile_w8(uint2 q, uint code, thread float (&v)[8]) {
  const uint2 mag = q & 0x7F7F7F7Fu;
  if (code > 247u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc = tf_dsv41_tile_e8m0(code);
    for (uint b = 0; b < 8; ++b) v[b] = tf_dsv41_tile_e4m3(((b < 4 ? q.x : q.y) >> (8 * (b % 4))) & 0xFFu) * sc;
    return;
  }
  const float x256 = tf_dsv41_tile_e8m0(code) * 256.0f;
  for (uint j = 0; j < 2; ++j) {
    const half2 a = tf_dsv41_tile_h2(q[j]), b = tf_dsv41_tile_h2(q[j] >> 8);
    v[4 * j] = float(a.x) * x256;
    v[4 * j + 1] = float(b.x) * x256;
    v[4 * j + 2] = float(a.y) * x256;
    v[4 * j + 3] = float(b.y) * x256;
  }
}

inline bfloat tf_dsv41_tile_x_bf16(uint bits16) {
  const bfloat v = as_type<bfloat>(ushort(bits16));
  return (TF_CTL == 1 && !isfinite(float(v))) ? bfloat(0.0f) : v;
}

inline void tf_dsv41_tile_w8_bf16(uint2 q, uint code, thread bfloat4 (&v)[2]) {
  const uint2 mag = q & 0x7F7F7F7Fu;
  if (code == 0u || code > 246u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc = tf_dsv41_tile_e8m0(code);
    bfloat tmp[8];
    for (uint b = 0; b < 8; ++b) tmp[b] = bfloat(tf_dsv41_tile_e4m3(((b < 4 ? q.x : q.y) >> (8 * (b % 4))) & 0xFFu) * sc);
    v[0] = bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
    v[1] = bfloat4(tmp[4], tmp[5], tmp[6], tmp[7]);
    return;
  }
  const float x256 = tf_dsv41_tile_e8m0(code) * 256.0f;
  const half2 a0 = tf_dsv41_tile_h2(q.x), b0 = tf_dsv41_tile_h2(q.x >> 8);
  const half2 a1 = tf_dsv41_tile_h2(q.y), b1 = tf_dsv41_tile_h2(q.y >> 8);
  v[0] = bfloat4(float4(a0.x, b0.x, a0.y, b0.y) * x256);
  v[1] = bfloat4(float4(a1.x, b1.x, a1.y, b1.y) * x256);
}

inline bool tf_dsv41_tile_bf16_half_exact(uint bits) {
  const uint mag = bits & 0x7FFFu;
  return mag == 0u || (mag >= 0x3880u && mag <= 0x477Fu);
}

inline void tf_dsv41_tile_w8_h(uint2 q, thread half4 (&v)[2]) {
  const uint2 mag = q & 0x7F7F7F7Fu;
  if (any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    half tmp[8];
    for (uint b = 0; b < 8; ++b) {
      const uint c = ((b < 4 ? q.x : q.y) >> (8 * (b % 4))) & 0xFFu;
      tmp[b] = (c & 0x7Fu) == 0x7Fu ? half(NAN) : as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)));
    }
    v[0] = half4(tmp[0], tmp[1], tmp[2], tmp[3]);
    v[1] = half4(tmp[4], tmp[5], tmp[6], tmp[7]);
    return;
  }
  const half2 a0 = tf_dsv41_tile_h2(q.x), b0 = tf_dsv41_tile_h2(q.x >> 8);
  const half2 a1 = tf_dsv41_tile_h2(q.y), b1 = tf_dsv41_tile_h2(q.y >> 8);
  v[0] = half4(a0.x, b0.x, a0.y, b0.y);
  v[1] = half4(a1.x, b1.x, a1.y, b1.y);
}

// Simdgroup sg: groups [sg * per, +per) of 8 * NJ columns, each from zero in 4 MMA steps, roots in one pair tree.
template <uint RT, uint NJ, typename T>
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_fp8_tile(
    const device uchar* X0 [[buffer(0)]], const device uchar* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]], device uchar* Y0 [[buffer(3)]],
    constant TfDsv41Fp8TileArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint CB = 8 * NJ;
  constexpr uint LQ = 32 / CB;  // lanes a column's 32 bytes are read by
#if TF_DSV41_M3_BF16_STAGE
  constexpr uint TGM_BF16S = 128u * TF_TLD; // 4608 bfloats (9.2 KiB -> 3 TGs/core!) fits both BF16 weights & roots[2048 floats]!
  threadgroup bfloat tgm_bf[TGM_BF16S];
#elif TF_DSV41_M3_OPT
  constexpr uint TGM_HALVES = 128u * TF_TLD; // 4608 halves (9.2 KiB) fits both weight staging & roots[2048 floats]!
  threadgroup half tgm_h[TGM_HALVES];
#else
  threadgroup float tgm[128 * TF_TLD];
#endif
  const device ushort* X = (const device ushort*)(X0 + long(tg.y) * a.xs);
  const device uchar* W = W0 + long(tg.y) * a.ws;
  const device uchar* S = S0 + long(tg.y) * a.ss;
  device T* Y = (device T*)(Y0 + long(tg.y) * a.ys);
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4);
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
  const uint n0 = tg.x * CB;
#if TF_DSV41_M3_BF16_STAGE
  threadgroup bfloat* wt = tgm_bf + sg * CB * TF_TLD;
  threadgroup bfloat4* dst_bf = (threadgroup bfloat4*)(wt + (lane / LQ) * TF_TLD + (lane % LQ) * (32 / LQ));
#elif TF_DSV41_M3_OPT
  threadgroup half* wt = tgm_h + sg * CB * TF_TLD;
  threadgroup half4* dst_h = (threadgroup half4*)(wt + (lane / LQ) * TF_TLD + (lane % LQ) * (32 / LQ));
#else
  threadgroup float* wt = tgm + sg * CB * TF_TLD;
  threadgroup float4* dst = (threadgroup float4*)(wt + (lane / LQ) * TF_TLD + (lane % LQ) * (32 / LQ));
#endif
  const device uchar* Wl = W + ulong(n0 + lane / LQ) * a.K + (lane % LQ) * (32 / LQ);
  const device uchar* Sn = S + ulong(n0 / 32) * a.groups;
  const device ushort* xr[RT];
  bool live[RT];
  for (uint t = 0; t < RT; ++t) {
    const uint r = t * 8 + fm;
    live[t] = r < a.R;
    xr[t] = X + ulong(min(r, a.R - 1)) * a.K + fn;
  }
  uint levels = 0;
  while ((1u << levels) < a.per) ++levels;
  const uint g0 = sg * a.per;
  const uint end = min(g0 + a.per, a.groups);
  float stack[TF_TLV][RT][NJ][2];
  float chain[RT][NJ][2];
  for (uint t = 0; t < RT; ++t)
    for (uint j = 0; j < NJ; ++j) chain[t][j][0] = chain[t][j][1] = 0.0f;
  uint2 q[NJ];
  uint code = 0;
  if (g0 < end) {
    if (NJ == 2) {
      const uint4 q4 = *(const device uint4*)(Wl + g0 * 32);
      q[0] = q4.xy; q[1] = q4.zw;
    } else {
      q[0] = *(const device uint2*)(Wl + g0 * 32);
    }
    code = Sn[g0];
  }
  for (uint i = 0; i < a.per; ++i) {
    const uint g = g0 + i;
    float cur[RT][NJ][2];
    for (uint t = 0; t < RT; ++t)
      for (uint j = 0; j < NJ; ++j) cur[t][j][0] = cur[t][j][1] = 0.0f;
    if (g < end) {
#if TF_DSV41_M3_BF16_STAGE
      for (uint h = 0; h < NJ; ++h) {
        bfloat4 vb[2];
        tf_dsv41_tile_w8_bf16(q[h], code, vb);
        dst_bf[2 * h] = vb[0];
        dst_bf[2 * h + 1] = vb[1];
      }
      if (g + 1 < end) {
        if (NJ == 2) {
          const uint4 q4 = *(const device uint4*)(Wl + (g + 1) * 32);
          q[0] = q4.xy; q[1] = q4.zw;
        } else {
          q[0] = *(const device uint2*)(Wl + (g + 1) * 32);
        }
        code = Sn[g + 1];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_float8x8 acc[RT][NJ];
      _Pragma("clang loop unroll(full)") for (uint t = 0; t < RT; ++t)
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < NJ; ++j)
          acc[t][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; ++s) {
        simdgroup_bfloat8x8 wb[NJ];
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < NJ; ++j)
          simdgroup_load(wb[j], wt + 8 * j * TF_TLD + 8 * s, TF_TLD, ulong2(0, 0), true);
        _Pragma("clang loop unroll(full)") for (uint t = 0; t < RT; ++t) {
          const uint xb = live[t] ? *(const device uint*)(xr[t] + g * 32 + 8 * s) : 0u;
          simdgroup_bfloat8x8 xa;
          xa.thread_elements()[0] = tf_dsv41_tile_x_bf16(xb & 0xFFFFu);
          xa.thread_elements()[1] = tf_dsv41_tile_x_bf16(xb >> 16);
          _Pragma("clang loop unroll(full)") for (uint j = 0; j < NJ; ++j)
            simdgroup_multiply_accumulate(acc[t][j], xa, wb[j], acc[t][j]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      _Pragma("clang loop unroll(full)") for (uint t = 0; t < RT; ++t)
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < NJ; ++j)
          _Pragma("clang loop unroll(full)") for (uint e = 0; e < 2; ++e) {
            const float r = acc[t][j].thread_elements()[e];
            cur[t][j][e] = TF_CTL == 3 ? float(half(r)) : r;
          }
#elif TF_DSV41_M3_OPT
      const uint cur_code = code;
      for (uint h = 0; h < NJ; ++h) {
        half4 vh[2];
        tf_dsv41_tile_w8_h(q[h], vh);
        dst_h[2 * h] = vh[0];
        dst_h[2 * h + 1] = vh[1];
      }
      if (g + 1 < end) {
        if (NJ == 2) {
          const uint4 q4 = *(const device uint4*)(Wl + (g + 1) * 32);
          q[0] = q4.xy; q[1] = q4.zw;
        } else {
          q[0] = *(const device uint2*)(Wl + (g + 1) * 32);
        }
        code = Sn[g + 1];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      uint xbuf[RT][4];
      bool x_ok = (cur_code >= 24u && cur_code <= 230u);
      for (uint s = 0; s < 4; ++s) {
        for (uint t = 0; t < RT; ++t) {
          const uint xb = live[t] ? *(const device uint*)(xr[t] + g * 32 + 8 * s) : 0u;
          xbuf[t][s] = xb;
          x_ok = x_ok && tf_dsv41_tile_bf16_half_exact(xb & 0xFFFFu) && tf_dsv41_tile_bf16_half_exact(xb >> 16);
        }
      }
      simdgroup_matrix<float, 8, 8> acc[RT][NJ];
      for (uint t = 0; t < RT; ++t)
        for (uint j = 0; j < NJ; ++j) acc[t][j] = simdgroup_matrix<float, 8, 8>(0.0f);
      const bool use_half = simd_all(x_ok);
      if (use_half) {
        for (uint s = 0; s < 4; ++s) {
          simdgroup_matrix<half, 8, 8> wb[NJ];
          for (uint j = 0; j < NJ; ++j) simdgroup_load(wb[j], wt + 8 * j * TF_TLD + 8 * s, TF_TLD, ulong2(0, 0), true);
          for (uint t = 0; t < RT; ++t) {
            const uint xb = xbuf[t][s];
            simdgroup_matrix<half, 8, 8> xa;
            xa.thread_elements()[0] = half(tf_dsv41_tile_x(xb & 0xFFFFu));
            xa.thread_elements()[1] = half(tf_dsv41_tile_x(xb >> 16));
            for (uint j = 0; j < NJ; ++j) simdgroup_multiply_accumulate(acc[t][j], xa, wb[j], acc[t][j]);
          }
        }
        const float x256 = tf_dsv41_tile_e8m0(cur_code) * 256.0f;
        for (uint t = 0; t < RT; ++t)
          for (uint j = 0; j < NJ; ++j)
            for (uint e = 0; e < 2; ++e) {
              const float r = acc[t][j].thread_elements()[e] * x256;
              cur[t][j][e] = TF_CTL == 3 ? float(half(r)) : r;
            }
      } else {
        const float sc_e = tf_dsv41_tile_e8m0(cur_code);
        const float x256 = cur_code <= 247u ? (sc_e * 256.0f) : 1.0f;
        for (uint s = 0; s < 4; ++s) {
          simdgroup_matrix<float, 8, 8> wb[NJ];
          for (uint j = 0; j < NJ; ++j) {
            simdgroup_matrix<half, 8, 8> wbh;
            simdgroup_load(wbh, wt + 8 * j * TF_TLD + 8 * s, TF_TLD, ulong2(0, 0), true);
            const float w0 = float(wbh.thread_elements()[0]);
            const float w1 = float(wbh.thread_elements()[1]);
            wb[j].thread_elements()[0] = cur_code <= 247u ? (w0 * x256) : ((w0 * 256.0f) * sc_e);
            wb[j].thread_elements()[1] = cur_code <= 247u ? (w1 * x256) : ((w1 * 256.0f) * sc_e);
          }
          for (uint t = 0; t < RT; ++t) {
            const uint xb = xbuf[t][s];
            simdgroup_matrix<float, 8, 8> xa;
            xa.thread_elements()[0] = tf_dsv41_tile_x(xb & 0xFFFFu);
            xa.thread_elements()[1] = tf_dsv41_tile_x(xb >> 16);
            for (uint j = 0; j < NJ; ++j) simdgroup_multiply_accumulate(acc[t][j], xa, wb[j], acc[t][j]);
          }
        }
        for (uint t = 0; t < RT; ++t)
          for (uint j = 0; j < NJ; ++j)
            for (uint e = 0; e < 2; ++e) {
              const float r = acc[t][j].thread_elements()[e];
              cur[t][j][e] = TF_CTL == 3 ? float(half(r)) : r;
            }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
#else
      for (uint h = 0; h < NJ; ++h) {
        float v[8];
        tf_dsv41_tile_w8(q[h], code, v);
        dst[2 * h] = float4(v[0], v[1], v[2], v[3]);
        dst[2 * h + 1] = float4(v[4], v[5], v[6], v[7]);
      }
      if (g + 1 < end) {
        if (NJ == 2) {
          const uint4 q4 = *(const device uint4*)(Wl + (g + 1) * 32);
          q[0] = q4.xy; q[1] = q4.zw;
        } else {
          q[0] = *(const device uint2*)(Wl + (g + 1) * 32);
        }
        code = Sn[g + 1];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_matrix<float, 8, 8> acc[RT][NJ];
      for (uint t = 0; t < RT; ++t)
        for (uint j = 0; j < NJ; ++j) acc[t][j] = simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint s = 0; s < 4; ++s) {
        simdgroup_matrix<float, 8, 8> wb[NJ];
        for (uint j = 0; j < NJ; ++j) simdgroup_load(wb[j], wt + 8 * j * TF_TLD + 8 * s, TF_TLD, ulong2(0, 0), true);
        for (uint t = 0; t < RT; ++t) {
          const uint xb = live[t] ? *(const device uint*)(xr[t] + g * 32 + 8 * s) : 0u;
          simdgroup_matrix<float, 8, 8> xa;
          xa.thread_elements()[0] = tf_dsv41_tile_x(xb & 0xFFFFu);
          xa.thread_elements()[1] = tf_dsv41_tile_x(xb >> 16);
          for (uint j = 0; j < NJ; ++j) simdgroup_multiply_accumulate(acc[t][j], xa, wb[j], acc[t][j]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint t = 0; t < RT; ++t)
        for (uint j = 0; j < NJ; ++j)
          for (uint e = 0; e < 2; ++e) {
            const float r = acc[t][j].thread_elements()[e];
            cur[t][j][e] = TF_CTL == 3 ? float(half(r)) : r;
          }
#endif
    }
    if (TF_CTL == 2) {
      for (uint t = 0; t < RT; ++t)
        for (uint j = 0; j < NJ; ++j) chain[t][j][0] += cur[t][j][0], chain[t][j][1] += cur[t][j][1];
      continue;
    }
    uint lv = 0;
    while (lv < levels && ((i >> lv) & 1u)) {
      for (uint t = 0; t < RT; ++t)
        for (uint j = 0; j < NJ; ++j)
          for (uint e = 0; e < 2; ++e) cur[t][j][e] = stack[lv][t][j][e] + cur[t][j][e];
      ++lv;
    }
    for (uint t = 0; t < RT; ++t)
      for (uint j = 0; j < NJ; ++j) stack[lv][t][j][0] = cur[t][j][0], stack[lv][t][j][1] = cur[t][j][1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // roots [sg][column][row]: the staging blocks are free once every simdgroup has passed the barrier
#if TF_DSV41_M3_BF16_STAGE
  threadgroup float* roots = (threadgroup float*)tgm_bf;
#elif TF_DSV41_M3_OPT
  threadgroup float* roots = (threadgroup float*)tgm_h;
#else
  threadgroup float* roots = tgm;
#endif
  for (uint t = 0; t < RT; ++t)
    for (uint j = 0; j < NJ; ++j)
      for (uint e = 0; e < 2; ++e)
        roots[(sg * CB + 8 * j + fn + e) * (RT * 8) + t * 8 + fm] = TF_CTL == 2 ? chain[t][j][e] : stack[levels][t][j][e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = tid; o < CB * RT * 8; o += 32 * a.sgs) {
    const uint col = o / (RT * 8), r = o % (RT * 8);
    if (r >= a.R) continue;
    float v[16];
    for (uint k = 0; k < 16; ++k) v[k] = k < a.sgs ? roots[(k * CB + col) * (RT * 8) + r] : 0.0f;
    if (TF_CTL == 2) {
      for (uint k = 1; k < a.sgs; ++k) v[0] += v[k];
    } else {
      for (uint s = 1; s < 16; s *= 2)
        for (uint i = 0; i < 16; i += 2 * s) v[i] += v[i + s];
    }
    Y[ulong(r) * a.N + n0 + col] = T(v[0]);
  }
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && tid == 0) Y[ulong(a.R) * a.N] = T(1.0f);
}

#define TF_TILE(RT, NJ, T, NAME) \
  template [[host_name(NAME)]] [[kernel]] decltype(tf_dsv41_fp8_tile<RT, NJ, T>) tf_dsv41_fp8_tile<RT, NJ, T>;
TF_TILE(1, 1, float, "tf_dsv41_fp8_tile_r8_c8_f32")
TF_TILE(1, 1, bfloat, "tf_dsv41_fp8_tile_r8_c8_bf16")
TF_TILE(2, 1, float, "tf_dsv41_fp8_tile_r16_c8_f32")
TF_TILE(2, 1, bfloat, "tf_dsv41_fp8_tile_r16_c8_bf16")
TF_TILE(1, 2, float, "tf_dsv41_fp8_tile_r8_c16_f32")
TF_TILE(1, 2, bfloat, "tf_dsv41_fp8_tile_r8_c16_bf16")
TF_TILE(2, 2, float, "tf_dsv41_fp8_tile_r16_c16_f32")
TF_TILE(2, 2, bfloat, "tf_dsv41_fp8_tile_r16_c16_bf16")

#if TF_FP8_TILE_HAS_NAX
// Metal 4.1 NAX MXFP8 decode (R = 1..64, K % 64 == 0, N % 32 == 0): 4 SGs split K by 4 with 1-chunk software prefetch!
// Grid: (N / 32, batch_n, ceil(R / 16)), TG: (128, 1, 1), 8 KiB TG SRAM (4 TGs/core!), shared 32x32 block E8M0 scale!
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_nax_dec(
    const device uchar* X0 [[buffer(0)]], const device uchar* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]], device uchar* Y0 [[buffer(3)]],
    constant TfDsv41Fp8TileArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup float tg_y[4][16][32]; // 8,192 B (4 TGs/core)

  const device uint4* X4 = (const device uint4*)(X0 + long(tg.y) * a.xs);
  const device uint4* W4 = (const device uint4*)(W0 + long(tg.y) * a.ws);
  const device uchar* S  = S0 + long(tg.y) * a.ss;
  device T* Y = (device T*)(Y0 + long(tg.y) * a.ys);

  const uint n0 = tg.x * 32u;
  const uint r0 = tg.z * 16u;
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) | ((lane >> 1u) & 3u); // 0..7
  const uint f4 = (qid & 2u) | (lane & 1u);         // 0..3
  const uint row0 = r0 + fm;
  const uint row1 = r0 + fm + 8u;
  const bool live0 = (row0 < a.R);
  const bool live1 = (row1 < a.R);

  const uint nch = a.K >> 6u;     // K / 64 chunks
  const uint kw4 = a.K >> 4u;     // K / 16 uint4s per weight row
  const uint xw4 = a.K >> 3u;     // K / 8  uint4s per bf16 activation row
  const uint grps = a.K >> 5u;    // K / 32 groups per scale row

  const device uint4* wr0 = W4 + ulong(n0 + fm +  0u) * ulong(kw4) + f4;
  const device uint4* wr1 = W4 + ulong(n0 + fm +  8u) * ulong(kw4) + f4;
  const device uint4* wr2 = W4 + ulong(n0 + fm + 16u) * ulong(kw4) + f4;
  const device uint4* wr3 = W4 + ulong(n0 + fm + 24u) * ulong(kw4) + f4;
  const device uchar* sr = S + ulong(tg.x) * ulong(grps) + (f4 >> 1u);
  const device uint4* xr0 = X4 + ulong(live0 ? row0 : 0u) * ulong(xw4) + f4 * 2u;
  const device uint4* xr1 = X4 + ulong(live1 ? row1 : 0u) * ulong(xw4) + f4 * 2u;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 16; ++i) ct_c[i] = 0.0f;
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) ct_a[i] = bfloat(0.0f);

  if (sg < nch) {
    uint c = sg;
    uint4 q0 = wr0[ulong(c) * 4ul];
    uint4 q1 = wr1[ulong(c) * 4ul];
    uint4 q2 = wr2[ulong(c) * 4ul];
    uint4 q3 = wr3[ulong(c) * 4ul];
    uint e = uint(sr[ulong(c) * 2ul]);
    uint4 x0a = live0 ? xr0[ulong(c) * 8ul]      : uint4(0u);
    uint4 x0b = live0 ? xr0[ulong(c) * 8ul + 1u] : uint4(0u);
    uint4 x1a = live1 ? xr1[ulong(c) * 8ul]      : uint4(0u);
    uint4 x1b = live1 ? xr1[ulong(c) * 8ul + 1u] : uint4(0u);

    for (; c < nch; c += 4u) {
      const uint cn = c + 4u;
      uint4 qn0 = uint4(0u), qn1 = uint4(0u), qn2 = uint4(0u), qn3 = uint4(0u);
      uint en = 127u;
      uint4 x0an = uint4(0u), x0bn = uint4(0u), x1an = uint4(0u), x1bn = uint4(0u);
      if (cn < nch) {
        qn0 = wr0[ulong(cn) * 4ul];
        qn1 = wr1[ulong(cn) * 4ul];
        qn2 = wr2[ulong(cn) * 4ul];
        qn3 = wr3[ulong(cn) * 4ul];
        en = uint(sr[ulong(cn) * 2ul]);
        if (live0) { x0an = xr0[ulong(cn) * 8ul]; x0bn = xr0[ulong(cn) * 8ul + 1u]; }
        if (live1) { x1an = xr1[ulong(cn) * 8ul]; x1bn = xr1[ulong(cn) * 8ul + 1u]; }
      }
      const float sc = as_type<float>(e == 0u ? 0x400000u : (e << 23u)) * 256.0f;
      #define NAX_UNPACK_B(J, WVAL) do { \
        const float2 lo = float2(as_type<half2>((((WVAL) << 7) & 0x3F803F80u) | (((WVAL) << 8) & 0x80008000u))) * sc; \
        const float2 hi = float2(as_type<half2>((((WVAL) >> 1) & 0x3F803F80u) | ((WVAL) & 0x80008000u))) * sc; \
        const uint p01 = (as_type<uint>(lo.x) >> 16) | (as_type<uint>(hi.x) & 0xFFFF0000u); \
        const uint p23 = (as_type<uint>(lo.y) >> 16) | (as_type<uint>(hi.y) & 0xFFFF0000u); \
        ct_b[4 * (J) + 0] = as_type<bfloat>(ushort(p01 & 0xFFFFu)); \
        ct_b[4 * (J) + 1] = as_type<bfloat>(ushort(p01 >> 16)); \
        ct_b[4 * (J) + 2] = as_type<bfloat>(ushort(p23 & 0xFFFFu)); \
        ct_b[4 * (J) + 3] = as_type<bfloat>(ushort(p23 >> 16)); \
      } while (0)
      #pragma clang loop unroll(full)
      for (int t = 0; t < 4; ++t) {
        if (live0) {
          const uint4 xx = (t < 2) ? x0a : x0b;
          const uint2 xw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
          ct_a[0] = as_type<bfloat>(ushort(xw.x & 0xFFFFu));
          ct_a[1] = as_type<bfloat>(ushort(xw.x >> 16));
          ct_a[2] = as_type<bfloat>(ushort(xw.y & 0xFFFFu));
          ct_a[3] = as_type<bfloat>(ushort(xw.y >> 16));
        }
        if (live1) {
          const uint4 xx = (t < 2) ? x1a : x1b;
          const uint2 xw = (t & 1) ? uint2(xx.z, xx.w) : uint2(xx.x, xx.y);
          ct_a[4] = as_type<bfloat>(ushort(xw.x & 0xFFFFu));
          ct_a[5] = as_type<bfloat>(ushort(xw.x >> 16));
          ct_a[6] = as_type<bfloat>(ushort(xw.y & 0xFFFFu));
          ct_a[7] = as_type<bfloat>(ushort(xw.y >> 16));
        }
        NAX_UNPACK_B(0, (t == 0) ? q0.x : (t == 1) ? q0.y : (t == 2) ? q0.z : q0.w);
        NAX_UNPACK_B(1, (t == 0) ? q1.x : (t == 1) ? q1.y : (t == 2) ? q1.z : q1.w);
        NAX_UNPACK_B(2, (t == 0) ? q2.x : (t == 1) ? q2.y : (t == 2) ? q2.z : q2.w);
        NAX_UNPACK_B(3, (t == 0) ? q3.x : (t == 1) ? q3.y : (t == 2) ? q3.z : q3.w);
        op.run(ct_a, ct_b, ct_c);
      }
      #undef NAX_UNPACK_B
      if (cn < nch) {
        q0 = qn0; q1 = qn1; q2 = qn2; q3 = qn3;
        e = en; x0a = x0an; x0b = x0bn; x1a = x1an; x1b = x1bn;
      }
    }
  }

  const uint col0 = f4 * 4u;
  if (live0) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      tg_y[sg][fm][col0 + i]       = ct_c[i];
      tg_y[sg][fm][col0 + 16u + i] = ct_c[8u + i];
    }
  }
  if (live1) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      tg_y[sg][fm + 8u][col0 + i]       = ct_c[4u + i];
      tg_y[sg][fm + 8u][col0 + 16u + i] = ct_c[12u + i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint rem = (r0 < a.R) ? min(16u, a.R - r0) : 0u;
  for (uint r = sg; r < rem; r += 4u) {
    const float v = (tg_y[0][r][lane] + tg_y[1][r][lane]) + (tg_y[2][r][lane] + tg_y[3][r][lane]);
    Y[ulong(r0 + r) * a.N + n0 + lane] = T(v);
  }
}

template [[host_name("tf_dsv41_fp8_nax_dec_f32")]] [[kernel]] decltype(tf_dsv41_fp8_nax_dec<float>) tf_dsv41_fp8_nax_dec<float>;
template [[host_name("tf_dsv41_fp8_nax_dec_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_nax_dec<bfloat>) tf_dsv41_fp8_nax_dec<bfloat>;
#endif
