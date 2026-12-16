// DeepSeek V4.1 dense FP8, 1-16 BF16 rows: a 32-wide K group is one FMA chain, the groups meet in one fixed tree.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_CTL
#define TF_CTL 0
#endif
#ifndef TF_DSV41_M3_OPT
#define TF_DSV41_M3_OPT 0
#endif

// Literal K x N shapes of names.blockGroups at hidden 5120, world 1.
#define TF_DSV41_WQ_A_K 5120
#define TF_DSV41_WQ_A_N 1280
#define TF_DSV41_WKV_K 5120
#define TF_DSV41_WKV_N 512
#define TF_DSV41_WQ_B_K 1280
#define TF_DSV41_WQ_B_N 32768
#define TF_DSV41_WO_A_K 4096
#define TF_DSV41_WO_A_N 1024
#define TF_DSV41_WO_B_K 8192
#define TF_DSV41_WO_B_N 5120
#define TF_DSV41_COMP_WKV_K 5120
#define TF_DSV41_COMP_WKV_N 512
#define TF_DSV41_COMP_WGATE_K 5120
#define TF_DSV41_COMP_WGATE_N 512
#define TF_DSV41_IX_WK_K 512
#define TF_DSV41_IX_WK_N 128
#define TF_DSV41_IX_WQ_B_K 1280
#define TF_DSV41_IX_WQ_B_N 4096
#define TF_DSV41_SHARED_W1_K 5120
#define TF_DSV41_SHARED_W1_N 2304
#define TF_DSV41_SHARED_W2_K 2304
#define TF_DSV41_SHARED_W2_N 5120
#define TF_DSV41_SHARED_W3_K 5120
#define TF_DSV41_SHARED_W3_N 2304
#define TF_DSV41_ENGRAM_WKV_K 6144
#define TF_DSV41_ENGRAM_WKV_N 25600

struct TfDsv41Fp8Args {
  uint K, N, R, groups, tiles, blocks;
};

// Exact: the seven magnitude bits of E4M3 placed as a half's exponent and mantissa, then scaled by 2^8.
inline float tf_dsv41_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float tf_dsv41_e8m0(uint code) {
  if (code == 255u) return NAN;
  return as_type<float>(code == 0u ? 0x00400000u : code << 23);
}

inline float tf_dsv41_bf16(uint bits) {
  const float v = as_type<float>(bits << 16);
  return (TF_CTL == 1 && !isfinite(v)) ? 0.0f : v;
}

inline float tf_dsv41_step(float acc, float x, float w) {
  const float r = fma(x, w, acc);
  return TF_CTL == 3 ? float(half(r)) : r;
}

// A group's scale as its E8M0 code and the product 256 * scale, exact for codes up to 247.
struct TfDsv41Scale {
  uint code;
  float x256;
};

inline TfDsv41Scale tf_dsv41_scale(uint code) {
  return TfDsv41Scale{code, tf_dsv41_e8m0(code) * 256.0f};
}

// Two codes of a word (bytes b, b + 2) as a half2 holding value / 256, sign included.
inline half2 tf_dsv41_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8));
}

// Sixteen weights; a code 0x7F or 0xFF (NaN) or a scale past 2^120 takes the per-code path, the same values.
inline void tf_dsv41_w16(uint4 raw, TfDsv41Scale s, thread float* w) {
  const uint4 mag = raw & 0x7F7F7F7Fu;
  if (s.code > 247u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float scale = tf_dsv41_e8m0(s.code);
    for (uint j = 0; j < 4; ++j)
      for (uint b = 0; b < 4; ++b) w[4 * j + b] = tf_dsv41_e4m3((raw[j] >> (8 * b)) & 0xFFu) * scale;
    return;
  }
  for (uint j = 0; j < 4; ++j) {
    const half2 a = tf_dsv41_h2(raw[j]), b = tf_dsv41_h2(raw[j] >> 8);
    w[4 * j] = float(a.x) * s.x256;
    w[4 * j + 1] = float(b.x) * s.x256;
    w[4 * j + 2] = float(a.y) * s.x256;
    w[4 * j + 3] = float(b.y) * s.x256;
  }
}

inline void tf_dsv41_x16(uint4 lo, uint4 hi, thread float* x) {
  for (uint j = 0; j < 4; ++j) {
    x[2 * j] = tf_dsv41_bf16(lo[j] & 0xFFFFu);
    x[2 * j + 1] = tf_dsv41_bf16(lo[j] >> 16);
    x[8 + 2 * j] = tf_dsv41_bf16(hi[j] & 0xFFFFu);
    x[8 + 2 * j + 1] = tf_dsv41_bf16(hi[j] >> 16);
  }
}

// One simdgroup: four columns (NB in registers, CL across lanes), 32/CL K groups a column; roots to P[tile][col][row].
template <uint RT, uint NB, uint CL>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_fp8_part(
    const device uint4* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* P [[buffer(3)]],
    constant TfDsv41Fp8Args& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint GL = 32 / CL;
  const uint blk = tg % a.blocks, tile = tg / a.blocks;
  const uint c = lane / GL, gl = lane % GL;
  const uint g = tile * GL + gl;
  float acc[NB][RT];
  for (uint nb = 0; nb < NB; ++nb)
    for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;
  if (g < a.groups) {
    TfDsv41Scale sc[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = blk * 4 + c * NB + nb;
      sc[nb] = tf_dsv41_scale(S[ulong(n / 32) * a.groups + g]);
    }
    for (uint h = 0; h < 2; ++h) {
      float w[NB][16];
      for (uint nb = 0; nb < NB; ++nb) {
        const uint n = blk * 4 + c * NB + nb;
        tf_dsv41_w16(W[ulong(n) * (a.K / 16) + 2 * g + h], sc[nb], w[nb]);
      }
      for (uint r = 0; r < RT; ++r) {
        if (r >= a.R) break;
        const ulong at = ulong(r) * (a.K / 8) + 4 * g + 2 * h;
        float x[16];
        tf_dsv41_x16(X[at], X[at + 1], x);
        for (uint i = 0; i < 16; ++i)
          for (uint nb = 0; nb < NB; ++nb) acc[nb][r] = tf_dsv41_step(acc[nb][r], x[i], w[nb][i]);
      }
    }
  }
  for (uint nb = 0; nb < NB; ++nb) {
    for (uint r = 0; r < RT; ++r) {
      float v = acc[nb][r];
      for (uint m = 1; m < GL; m *= 2) v += simd_shuffle_xor(v, m);
      if (gl == 0 && r < a.R) P[(ulong(tile) * a.N + blk * 4 + c * NB + nb) * a.R + r] = v;
    }
  }
}

#define TF_PART(RT, NB, CL, NAME) \
  template [[host_name(NAME)]] [[kernel]] decltype(tf_dsv41_fp8_part<RT, NB, CL>) tf_dsv41_fp8_part<RT, NB, CL>;
TF_PART(1, 4, 1, "tf_dsv41_fp8_a_r1")
TF_PART(2, 4, 1, "tf_dsv41_fp8_a_r2")
TF_PART(4, 4, 1, "tf_dsv41_fp8_a_r4")
TF_PART(8, 4, 1, "tf_dsv41_fp8_a_r8")
TF_PART(16, 4, 1, "tf_dsv41_fp8_a_r16")
TF_PART(1, 1, 4, "tf_dsv41_fp8_b_r1")
TF_PART(2, 1, 4, "tf_dsv41_fp8_b_r2")
TF_PART(4, 1, 4, "tf_dsv41_fp8_b_r4")
TF_PART(8, 1, 4, "tf_dsv41_fp8_b_r8")
TF_PART(16, 1, 4, "tf_dsv41_fp8_b_r16")

// The tile roots, zero-padded to 32, through the adjacent-pair tree; one thread an output.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_fp8_finish(
    const device float* P [[buffer(0)]], device T* Y [[buffer(1)]], constant TfDsv41Fp8Args& a [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]) {
  if (at.x >= a.N || at.y >= a.R) return;
  float v[32];
  for (uint t = 0; t < 32; ++t) v[t] = t < a.tiles ? P[(ulong(t) * a.N + at.x) * a.R + at.y] : 0.0f;
  float total = v[0];
  if (TF_CTL == 2) {
    for (uint t = 1; t < a.tiles; ++t) total += v[t];
  } else {
    for (uint s = 1; s < 32; s *= 2)
      for (uint i = 0; i < 32; i += 2 * s) v[i] += v[i + s];
    total = v[0];
  }
  Y[ulong(at.y) * a.N + at.x] = T(total);
  if (TF_CTL == 4 && at.x == 0 && at.y == 0) Y[ulong(a.R) * a.N] = T(1.0f);
}

template [[host_name("tf_dsv41_fp8_finish_f32")]] [[kernel]] decltype(tf_dsv41_fp8_finish<float>) tf_dsv41_fp8_finish<float>;
template [[host_name("tf_dsv41_fp8_finish_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_finish<bfloat>) tf_dsv41_fp8_finish<bfloat>;

struct TfDsv41Fp8WArgs {
  uint K, N, R, groups, tiles, blocks;
  long xs, ws, ss, ys; // byte strides between the launches of a batch (grid y)
};

// Four weights of a word on the fast path: tf_dsv41_w16's values for its bytes 0..3.
inline float4 tf_dsv41_w4_fast(uint word, float x256) {
  const half2 a = tf_dsv41_h2(word), b = tf_dsv41_h2(word >> 8);
  return float4(float(a.x) * x256, float(b.x) * x256, float(a.y) * x256, float(b.y) * x256);
}

inline float4 tf_dsv41_w4_slow(uint word, float scale) {
  return float4(
      tf_dsv41_e4m3(word & 0xFFu) * scale,
      tf_dsv41_e4m3((word >> 8) & 0xFFu) * scale,
      tf_dsv41_e4m3((word >> 16) & 0xFFu) * scale,
      tf_dsv41_e4m3((word >> 24) & 0xFFu) * scale);
}

inline float4 tf_dsv41_x4(uint2 xq) {
  return float4(
      tf_dsv41_bf16(xq.x & 0xFFFFu),
      tf_dsv41_bf16(xq.x >> 16),
      tf_dsv41_bf16(xq.y & 0xFFFFu),
      tf_dsv41_bf16(xq.y >> 16));
}

inline float tf_dsv41_dot4(float acc, float4 x, float4 w) {
  acc = tf_dsv41_step(acc, x.x, w.x);
  acc = tf_dsv41_step(acc, x.y, w.y);
  acc = tf_dsv41_step(acc, x.z, w.z);
  acc = tf_dsv41_step(acc, x.w, w.w);
  return acc;
}

// Part and finish in one group: simdgroup t is tile t of CL * NB columns; the roots meet in the same zero-padded tree.
template <uint RT, uint NB, uint CL, typename T>
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_fp8_whole(
    const device uchar* X0 [[buffer(0)]], const device uchar* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]], device uchar* Y0 [[buffer(3)]],
    constant TfDsv41Fp8WArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint tile [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint BW = CL * NB;
#if TF_DSV41_M3_OPT
  constexpr uint MAX_T = (CL == 1u) ? 16u : 32u;
  threadgroup float roots[MAX_T * BW * RT];
#else
  threadgroup float roots[32 * BW * RT];
#endif
  const device uint4* X = (const device uint4*)(X0 + long(tg.y) * a.xs);
  const device uint4* W = (const device uint4*)(W0 + long(tg.y) * a.ws);
  const device uchar* S = S0 + long(tg.y) * a.ss;
  device T* Y = (device T*)(Y0 + long(tg.y) * a.ys);
  const uint GL = 32 / CL;
  const uint c = lane / GL, gl = lane % GL;
  const uint g = tile * GL + gl;
  const uint blk = tg.x;
  float acc[NB][RT];
#pragma clang loop unroll(full)
  for (uint nb = 0; nb < NB; ++nb)
#pragma clang loop unroll(full)
    for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;
  // every weight and scale load of the lane issued before any chain (a lane past the groups reads a valid group)
  const uint gs = min(g, a.groups - 1);
  uint4 raw0[NB], raw1[NB];
  uint code[NB];
#pragma clang loop unroll(full)
  for (uint nb = 0; nb < NB; ++nb) {
    const uint n = blk * BW + c * NB + nb;
    const ulong wbase = ulong(n) * (a.K / 16) + 2 * gs;
    raw0[nb] = W[wbase];
    raw1[nb] = W[wbase + 1];
    code[nb] = S[ulong(n / 32) * a.groups + gs];
  }
  bool fast = true;
  float x256[NB];
#pragma clang loop unroll(full)
  for (uint nb = 0; nb < NB; ++nb) {
    const uint4 m0 = (raw0[nb] & 0x7F7F7F7Fu) + 0x01010101u;
    const uint4 m1 = (raw1[nb] & 0x7F7F7F7Fu) + 0x01010101u;
    fast = fast && code[nb] <= 247u && !any(((m0 | m1) & 0x80808080u) != 0u);
    x256[nb] = tf_dsv41_scale(code[nb]).x256;
  }
  if (g < a.groups && fast) {
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; ++h) {
#pragma clang loop unroll(full)
      for (uint p = 0; p < 2; ++p) {
        float4 w0[NB], w1[NB];
#pragma clang loop unroll(full)
        for (uint nb = 0; nb < NB; ++nb) {
          const uint4 rw = (h == 0) ? raw0[nb] : raw1[nb];
          const uint u0 = (p == 0) ? rw.x : rw.z;
          const uint u1 = (p == 0) ? rw.y : rw.w;
          w0[nb] = tf_dsv41_w4_fast(u0, x256[nb]);
          w1[nb] = tf_dsv41_w4_fast(u1, x256[nb]);
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < RT; ++r) {
          if (r >= a.R) break;
          const uint4 x8 = X[ulong(r) * (a.K / 8) + 4 * g + 2 * h + p];
          const float4 xlo = tf_dsv41_x4(x8.xy);
          const float4 xhi = tf_dsv41_x4(x8.zw);
#pragma clang loop unroll(full)
          for (uint nb = 0; nb < NB; ++nb) {
            acc[nb][r] = tf_dsv41_dot4(acc[nb][r], xlo, w0[nb]);
            acc[nb][r] = tf_dsv41_dot4(acc[nb][r], xhi, w1[nb]);
          }
        }
      }
    }
  } else if (g < a.groups) {
    float scale[NB];
#pragma clang loop unroll(full)
    for (uint nb = 0; nb < NB; ++nb) scale[nb] = tf_dsv41_e8m0(code[nb]);
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; ++h) {
#pragma clang loop unroll(full)
      for (uint p = 0; p < 2; ++p) {
        float4 w0[NB], w1[NB];
#pragma clang loop unroll(full)
        for (uint nb = 0; nb < NB; ++nb) {
          const uint4 rw = (h == 0) ? raw0[nb] : raw1[nb];
          const uint u0 = (p == 0) ? rw.x : rw.z;
          const uint u1 = (p == 0) ? rw.y : rw.w;
          w0[nb] = tf_dsv41_w4_slow(u0, scale[nb]);
          w1[nb] = tf_dsv41_w4_slow(u1, scale[nb]);
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < RT; ++r) {
          if (r >= a.R) break;
          const uint4 x8 = X[ulong(r) * (a.K / 8) + 4 * g + 2 * h + p];
          const float4 xlo = tf_dsv41_x4(x8.xy);
          const float4 xhi = tf_dsv41_x4(x8.zw);
#pragma clang loop unroll(full)
          for (uint nb = 0; nb < NB; ++nb) {
            acc[nb][r] = tf_dsv41_dot4(acc[nb][r], xlo, w0[nb]);
            acc[nb][r] = tf_dsv41_dot4(acc[nb][r], xhi, w1[nb]);
          }
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint nb = 0; nb < NB; ++nb) {
#pragma clang loop unroll(full)
    for (uint r = 0; r < RT; ++r) {
      float v = acc[nb][r];
      for (uint m = 1; m < GL; m *= 2) v += simd_shuffle_xor(v, m);
      if (gl == 0) roots[(tile * BW + c * NB + nb) * RT + r] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // an output a simdgroup: lane k holds tile k's root (zero past the tiles); lane 0's butterfly is the pair tree
  for (uint o = tile; o < BW * RT; o += nsg) {
    const uint col = o / RT, r = o % RT;
    if (r >= a.R) continue;
    float v = lane < a.tiles ? roots[(lane * BW + col) * RT + r] : 0.0f;
    for (uint m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
    if (lane == 0) Y[ulong(r) * a.N + blk * BW + col] = T(v);
  }
}

template <uint RT, uint NB>
__attribute__((always_inline)) inline void tf_dsv41_lean_accum8_fast(
    const device uint4* X, ulong k8, uint g, uint off8, uint R,
    uint u0_0, uint u1_0, float s0, uint u0_1, uint u1_1, float s1,
    thread float4& a0, thread float4& a1) {
  const float4 w0a = tf_dsv41_w4_fast(u0_0, s0);
  const float4 w0b = tf_dsv41_w4_fast(u1_0, s0);
  const float4 w1a = (NB == 2u) ? tf_dsv41_w4_fast(u0_1, s1) : float4(0.0f);
  const float4 w1b = (NB == 2u) ? tf_dsv41_w4_fast(u1_1, s1) : float4(0.0f);
  const ulong base = 4 * ulong(g) + off8;
  {
    const uint4 x8 = X[base];
    const float4 xlo = tf_dsv41_x4(x8.xy), xhi = tf_dsv41_x4(x8.zw);
    a0.x = tf_dsv41_dot4(tf_dsv41_dot4(a0.x, xlo, w0a), xhi, w0b);
    if (NB == 2u) a1.x = tf_dsv41_dot4(tf_dsv41_dot4(a1.x, xlo, w1a), xhi, w1b);
  }
  if (RT > 1u) {
    const uint4 x8 = X[ulong(min(1u, R - 1u)) * k8 + base];
    const float4 xlo = tf_dsv41_x4(x8.xy), xhi = tf_dsv41_x4(x8.zw);
    a0.y = tf_dsv41_dot4(tf_dsv41_dot4(a0.y, xlo, w0a), xhi, w0b);
    if (NB == 2u) a1.y = tf_dsv41_dot4(tf_dsv41_dot4(a1.y, xlo, w1a), xhi, w1b);
  }
  if (RT > 2u) {
    const uint4 x8 = X[ulong(min(2u, R - 1u)) * k8 + base];
    const float4 xlo = tf_dsv41_x4(x8.xy), xhi = tf_dsv41_x4(x8.zw);
    a0.z = tf_dsv41_dot4(tf_dsv41_dot4(a0.z, xlo, w0a), xhi, w0b);
    if (NB == 2u) a1.z = tf_dsv41_dot4(tf_dsv41_dot4(a1.z, xlo, w1a), xhi, w1b);
  }
  if (RT > 3u) {
    const uint4 x8 = X[ulong(min(3u, R - 1u)) * k8 + base];
    const float4 xlo = tf_dsv41_x4(x8.xy), xhi = tf_dsv41_x4(x8.zw);
    a0.w = tf_dsv41_dot4(tf_dsv41_dot4(a0.w, xlo, w0a), xhi, w0b);
    if (NB == 2u) a1.w = tf_dsv41_dot4(tf_dsv41_dot4(a1.w, xlo, w1a), xhi, w1b);
  }
}

template <uint RT, uint NB>
__attribute__((always_inline)) inline void tf_dsv41_lean_accum8_slow(
    const device uint4* X, ulong k8, uint g, uint off8, uint R,
    uint u0_0, uint u1_0, float s0, uint u0_1, uint u1_1, float s1,
    thread float4& a0, thread float4& a1) {
  const float4 w0a = tf_dsv41_w4_slow(u0_0, s0);
  const float4 w0b = tf_dsv41_w4_slow(u1_0, s0);
  const float4 w1a = (NB == 2u) ? tf_dsv41_w4_slow(u0_1, s1) : float4(0.0f);
  const float4 w1b = (NB == 2u) ? tf_dsv41_w4_slow(u1_1, s1) : float4(0.0f);
  const ulong base = 4 * ulong(g) + off8;
  {
    const uint4 x8 = X[base];
    const float4 xlo = tf_dsv41_x4(x8.xy), xhi = tf_dsv41_x4(x8.zw);
    a0.x = tf_dsv41_dot4(tf_dsv41_dot4(a0.x, xlo, w0a), xhi, w0b);
    if (NB == 2u) a1.x = tf_dsv41_dot4(tf_dsv41_dot4(a1.x, xlo, w1a), xhi, w1b);
  }
  if (RT > 1u && 1u < R) {
    const uint4 x8 = X[k8 + base];
    const float4 xlo = tf_dsv41_x4(x8.xy), xhi = tf_dsv41_x4(x8.zw);
    a0.y = tf_dsv41_dot4(tf_dsv41_dot4(a0.y, xlo, w0a), xhi, w0b);
    if (NB == 2u) a1.y = tf_dsv41_dot4(tf_dsv41_dot4(a1.y, xlo, w1a), xhi, w1b);
  }
  if (RT > 2u && 2u < R) {
    const uint4 x8 = X[2u * k8 + base];
    const float4 xlo = tf_dsv41_x4(x8.xy), xhi = tf_dsv41_x4(x8.zw);
    a0.z = tf_dsv41_dot4(tf_dsv41_dot4(a0.z, xlo, w0a), xhi, w0b);
    if (NB == 2u) a1.z = tf_dsv41_dot4(tf_dsv41_dot4(a1.z, xlo, w1a), xhi, w1b);
  }
  if (RT > 3u && 3u < R) {
    const uint4 x8 = X[3u * k8 + base];
    const float4 xlo = tf_dsv41_x4(x8.xy), xhi = tf_dsv41_x4(x8.zw);
    a0.w = tf_dsv41_dot4(tf_dsv41_dot4(a0.w, xlo, w0a), xhi, w0b);
    if (NB == 2u) a1.w = tf_dsv41_dot4(tf_dsv41_dot4(a1.w, xlo, w1a), xhi, w1b);
  }
}

template <uint GL>
inline float tf_dsv41_reduce_gl(float v) {
  if (GL > 1u) v += simd_shuffle_xor(v, 1u);
  if (GL > 2u) v += simd_shuffle_xor(v, 2u);
  if (GL > 4u) v += simd_shuffle_xor(v, 4u);
  if (GL > 8u) v += simd_shuffle_xor(v, 8u);
  if (GL > 16u) v += simd_shuffle_xor(v, 16u);
  return v;
}

template <uint RT, uint NB, uint CL, typename T, bool SMALL>
struct TfLeanBody {
  static inline void run(
      const device uint4* X, const device uint4* W, const device uchar* S, device T* Y,
      constant TfDsv41Fp8WArgs& a, threadgroup float* roots,
      uint blk, uint lane, uint tile, uint nsg) {
    constexpr uint BW = CL * NB;
    constexpr uint GL = 32 / CL;
    const uint c = lane / GL, gl = lane % GL;
    const uint g = tile * GL + gl;
    float acc[NB][RT];
    for (uint nb = 0; nb < NB; ++nb)
      for (uint r = 0; r < RT; ++r) acc[nb][r] = 0.0f;
    const uint gs = min(g, a.groups - 1);
    uint4 raw0[NB], raw1[NB];
    uint code[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint n = blk * BW + c * NB + nb;
      const ulong wbase = ulong(n) * (a.K / 16) + 2 * gs;
      raw0[nb] = W[wbase];
      raw1[nb] = W[wbase + 1];
      code[nb] = S[ulong(n / 32) * a.groups + gs];
    }
    bool fast = true;
    float x256[NB];
    for (uint nb = 0; nb < NB; ++nb) {
      const uint4 m0 = (raw0[nb] & 0x7F7F7F7Fu) + 0x01010101u;
      const uint4 m1 = (raw1[nb] & 0x7F7F7F7Fu) + 0x01010101u;
      fast = fast && code[nb] <= 247u && !any(((m0 | m1) & 0x80808080u) != 0u);
      x256[nb] = tf_dsv41_scale(code[nb]).x256;
    }
    if (g < a.groups && fast) {
      for (uint h = 0; h < 2; ++h) {
        for (uint p = 0; p < 2; ++p) {
          float4 w0[NB], w1[NB];
          for (uint nb = 0; nb < NB; ++nb) {
            const uint4 rw = (h == 0) ? raw0[nb] : raw1[nb];
            const uint u0 = (p == 0) ? rw.x : rw.z;
            const uint u1 = (p == 0) ? rw.y : rw.w;
            w0[nb] = tf_dsv41_w4_fast(u0, x256[nb]);
            w1[nb] = tf_dsv41_w4_fast(u1, x256[nb]);
          }
          for (uint r = 0; r < RT; ++r) {
            const uint4 x8 = X[ulong(min(r, a.R - 1)) * (a.K / 8) + 4 * g + 2 * h + p];
            const float4 xlo = tf_dsv41_x4(x8.xy);
            const float4 xhi = tf_dsv41_x4(x8.zw);
            for (uint nb = 0; nb < NB; ++nb) {
              acc[nb][r] = tf_dsv41_dot4(acc[nb][r], xlo, w0[nb]);
              acc[nb][r] = tf_dsv41_dot4(acc[nb][r], xhi, w1[nb]);
            }
          }
        }
      }
    } else if (g < a.groups) {
      float scale[NB];
      for (uint nb = 0; nb < NB; ++nb) scale[nb] = tf_dsv41_e8m0(code[nb]);
      for (uint h = 0; h < 2; ++h) {
        for (uint p = 0; p < 2; ++p) {
          float4 w0[NB], w1[NB];
          for (uint nb = 0; nb < NB; ++nb) {
            const uint4 rw = (h == 0) ? raw0[nb] : raw1[nb];
            const uint u0 = (p == 0) ? rw.x : rw.z;
            const uint u1 = (p == 0) ? rw.y : rw.w;
            w0[nb] = tf_dsv41_w4_slow(u0, scale[nb]);
            w1[nb] = tf_dsv41_w4_slow(u1, scale[nb]);
          }
          for (uint r = 0; r < RT; ++r) {
            if (r >= a.R) break;
            const uint4 x8 = X[ulong(r) * (a.K / 8) + 4 * g + 2 * h + p];
            const float4 xlo = tf_dsv41_x4(x8.xy);
            const float4 xhi = tf_dsv41_x4(x8.zw);
            for (uint nb = 0; nb < NB; ++nb) {
              acc[nb][r] = tf_dsv41_dot4(acc[nb][r], xlo, w0[nb]);
              acc[nb][r] = tf_dsv41_dot4(acc[nb][r], xhi, w1[nb]);
            }
          }
        }
      }
    }
    for (uint nb = 0; nb < NB; ++nb) {
      for (uint r = 0; r < RT; ++r) {
        const float v = tf_dsv41_reduce_gl<GL>(acc[nb][r]);
        if (gl == 0) roots[(tile * BW + c * NB + nb) * RT + r] = v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = tile; o < BW * RT; o += nsg) {
      const uint col = o / RT, r = o % RT;
      if (r >= a.R) continue;
      float v = lane < a.tiles ? roots[(lane * BW + col) * RT + r] : 0.0f;
      for (uint m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
      if (lane == 0) Y[ulong(r) * a.N + blk * BW + col] = T(v);
    }
  }
};

// Zero-array specialization for RT <= 4, NB <= 2: all weights, scales and accumulators stay in SSA registers (0 allocas).
template <uint RT, uint NB, uint CL, typename T>
struct TfLeanBody<RT, NB, CL, T, true> {
  __attribute__((always_inline)) static inline void run(
      const device uint4* X, const device uint4* W, const device uchar* S, device T* Y,
      constant TfDsv41Fp8WArgs& a, threadgroup float* roots,
      uint blk, uint lane, uint tile, uint nsg) {
    constexpr uint BW = CL * NB;
    constexpr uint GL = 32 / CL;
    const uint c = lane / GL, gl = lane % GL;
    const uint g = tile * GL + gl;
    const uint gs = min(g, a.groups - 1);
    const ulong k16 = ulong(a.K / 16);
    const ulong k8 = ulong(a.K / 8);

    const uint n0 = blk * BW + c * NB;
    const ulong wbase0 = ulong(n0) * k16 + 2 * gs;
    const uint4 r00 = W[wbase0];
    const uint4 r01 = W[wbase0 + 1];
    const uint c0 = S[ulong(n0 / 32) * a.groups + gs];

    uint4 r10 = uint4(0u), r11 = uint4(0u);
    uint c1 = 0u;
    if (NB == 2u) {
      const uint n1 = n0 + 1u;
      const ulong wbase1 = ulong(n1) * k16 + 2 * gs;
      r10 = W[wbase1];
      r11 = W[wbase1 + 1];
      c1 = S[ulong(n1 / 32) * a.groups + gs];
    }

    const uint4 m00 = (r00 & 0x7F7F7F7Fu) + 0x01010101u;
    const uint4 m01 = (r01 & 0x7F7F7F7Fu) + 0x01010101u;
    bool fast = (c0 <= 247u) && !any(((m00 | m01) & 0x80808080u) != 0u);
    const float s0 = tf_dsv41_scale(c0).x256;
    float s1 = 0.0f;
    if (NB == 2u) {
      const uint4 m10 = (r10 & 0x7F7F7F7Fu) + 0x01010101u;
      const uint4 m11 = (r11 & 0x7F7F7F7Fu) + 0x01010101u;
      fast = fast && (c1 <= 247u) && !any(((m10 | m11) & 0x80808080u) != 0u);
      s1 = tf_dsv41_scale(c1).x256;
    }

    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    if (g < a.groups && fast) {
      tf_dsv41_lean_accum8_fast<RT, NB>(X, k8, g, 0u, a.R, r00.x, r00.y, s0, r10.x, r10.y, s1, a0, a1);
      tf_dsv41_lean_accum8_fast<RT, NB>(X, k8, g, 1u, a.R, r00.z, r00.w, s0, r10.z, r10.w, s1, a0, a1);
      tf_dsv41_lean_accum8_fast<RT, NB>(X, k8, g, 2u, a.R, r01.x, r01.y, s0, r11.x, r11.y, s1, a0, a1);
      tf_dsv41_lean_accum8_fast<RT, NB>(X, k8, g, 3u, a.R, r01.z, r01.w, s0, r11.z, r11.w, s1, a0, a1);
    } else if (g < a.groups) {
      const float sc0 = tf_dsv41_e8m0(c0);
      const float sc1 = (NB == 2u) ? tf_dsv41_e8m0(c1) : 0.0f;
      tf_dsv41_lean_accum8_slow<RT, NB>(X, k8, g, 0u, a.R, r00.x, r00.y, sc0, r10.x, r10.y, sc1, a0, a1);
      tf_dsv41_lean_accum8_slow<RT, NB>(X, k8, g, 1u, a.R, r00.z, r00.w, sc0, r10.z, r10.w, sc1, a0, a1);
      tf_dsv41_lean_accum8_slow<RT, NB>(X, k8, g, 2u, a.R, r01.x, r01.y, sc0, r11.x, r11.y, sc1, a0, a1);
      tf_dsv41_lean_accum8_slow<RT, NB>(X, k8, g, 3u, a.R, r01.z, r01.w, sc0, r11.z, r11.w, sc1, a0, a1);
    }

    const uint rb0 = (tile * BW + c * NB) * RT;
    {
      const float v = tf_dsv41_reduce_gl<GL>(a0.x);
      if (gl == 0) roots[rb0] = v;
    }
    if (RT > 1u) {
      const float v = tf_dsv41_reduce_gl<GL>(a0.y);
      if (gl == 0) roots[rb0 + 1u] = v;
    }
    if (RT > 2u) {
      const float v = tf_dsv41_reduce_gl<GL>(a0.z);
      if (gl == 0) roots[rb0 + 2u] = v;
    }
    if (RT > 3u) {
      const float v = tf_dsv41_reduce_gl<GL>(a0.w);
      if (gl == 0) roots[rb0 + 3u] = v;
    }
    if (NB == 2u) {
      const uint rb1 = (tile * BW + c * NB + 1u) * RT;
      {
        const float v = tf_dsv41_reduce_gl<GL>(a1.x);
        if (gl == 0) roots[rb1] = v;
      }
      if (RT > 1u) {
        const float v = tf_dsv41_reduce_gl<GL>(a1.y);
        if (gl == 0) roots[rb1 + 1u] = v;
      }
      if (RT > 2u) {
        const float v = tf_dsv41_reduce_gl<GL>(a1.z);
        if (gl == 0) roots[rb1 + 2u] = v;
      }
      if (RT > 3u) {
        const float v = tf_dsv41_reduce_gl<GL>(a1.w);
        if (gl == 0) roots[rb1 + 3u] = v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = tile; o < BW * RT; o += nsg) {
      const uint col = o / RT, r = o % RT;
      if (r >= a.R) continue;
      float v = lane < a.tiles ? roots[(lane * BW + col) * RT + r] : 0.0f;
      for (uint m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
      if (lane == 0) Y[ulong(r) * a.N + blk * BW + col] = T(v);
    }
  }
};

// tf_dsv41_fp8_whole decoding each word at its use, X 16 bytes a time: same chains and tree; rows past R repeat R - 1.
template <uint RT, uint NB, uint CL, typename T>
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_fp8_lean(
    const device uchar* X0 [[buffer(0)]], const device uchar* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]], device uchar* Y0 [[buffer(3)]],
    constant TfDsv41Fp8WArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint tile [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint BW = CL * NB;
#if TF_DSV41_M3_OPT
  constexpr uint MAX_T = (CL == 1u) ? 16u : 32u;
  threadgroup float roots[MAX_T * BW * RT];
#else
  threadgroup float roots[32 * BW * RT];
#endif
  const device uint4* X = (const device uint4*)(X0 + long(tg.y) * a.xs);
  const device uint4* W = (const device uint4*)(W0 + long(tg.y) * a.ws);
  const device uchar* S = S0 + long(tg.y) * a.ss;
  device T* Y = (device T*)(Y0 + long(tg.y) * a.ys);
  TfLeanBody<RT, NB, CL, T, (RT <= 4u && NB <= 2u)>::run(X, W, S, Y, a, roots, tg.x, lane, tile, nsg);
}

#define TF_WHOLE(RT, NB, CL, T, NAME) \
  template [[host_name(NAME)]] [[kernel]] decltype(tf_dsv41_fp8_whole<RT, NB, CL, T>) tf_dsv41_fp8_whole<RT, NB, CL, T>;
#define TF_LEAN(RT, NB, CL, T, NAME) \
  template [[host_name(NAME)]] [[kernel]] decltype(tf_dsv41_fp8_lean<RT, NB, CL, T>) tf_dsv41_fp8_lean<RT, NB, CL, T>;
#define TF_WHOLE_TIER(RT) \
  TF_WHOLE(RT, 4, 1, float, "tf_dsv41_fp8_wa_r" #RT "_f32") \
  TF_WHOLE(RT, 4, 1, bfloat, "tf_dsv41_fp8_wa_r" #RT "_bf16") \
  TF_WHOLE(RT, 1, 4, float, "tf_dsv41_fp8_wb_r" #RT "_f32") \
  TF_WHOLE(RT, 1, 4, bfloat, "tf_dsv41_fp8_wb_r" #RT "_bf16") \
  TF_WHOLE(RT, 2, 4, float, "tf_dsv41_fp8_wc_r" #RT "_f32") \
  TF_WHOLE(RT, 2, 4, bfloat, "tf_dsv41_fp8_wc_r" #RT "_bf16") \
  TF_WHOLE(RT, 1, 1, float, "tf_dsv41_fp8_wd_r" #RT "_f32") \
  TF_WHOLE(RT, 1, 1, bfloat, "tf_dsv41_fp8_wd_r" #RT "_bf16") \
  TF_LEAN(RT, 2, 1, float, "tf_dsv41_fp8_we_r" #RT "_f32") \
  TF_LEAN(RT, 2, 1, bfloat, "tf_dsv41_fp8_we_r" #RT "_bf16") \
  TF_LEAN(RT, 1, 4, float, "tf_dsv41_fp8_wf_r" #RT "_f32") \
  TF_LEAN(RT, 1, 4, bfloat, "tf_dsv41_fp8_wf_r" #RT "_bf16")
TF_WHOLE_TIER(1)
TF_WHOLE_TIER(2)
TF_WHOLE_TIER(3)
TF_WHOLE_TIER(4)
TF_WHOLE_TIER(5)
TF_WHOLE_TIER(6)
TF_WHOLE_TIER(8)
TF_WHOLE_TIER(16)
