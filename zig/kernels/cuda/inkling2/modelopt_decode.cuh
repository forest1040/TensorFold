// Mini NVFP4/MXFP8 weight decode shared by modelopt.cu and its exhaustive check: codes and scales to BF16 pairs.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace ink2o {

struct Weight {
  const uint8_t* codes;
  const uint8_t* scales;
  const float* amax;
  const float* den;
  long long E, N, K;
  int G, format, row0, row_step;
};

__device__ __forceinline__ float e2m1(uint32_t n) {
  const uint32_t s = (n & 8) ? 0x80000000u : 0;
  const uint32_t e = (n >> 1) & 3, m = n & 1;
  if (!e) return __uint_as_float(s | (m ? 0x3f000000u : 0));
  return __uint_as_float(s | ((e + 126) << 23) | (m << 22));
}

__device__ __forceinline__ float e4m3(uint32_t n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  const uint32_t u = ((n & 0x80u) << 24) | ((n & 0x7Fu) << 20);
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(__uint_as_float(u)), "f"(0x1p120f));
  return r;
#else
  const uint32_t s = (n & 128) ? 0x80000000u : 0;
  const uint32_t e = (n >> 3) & 15, m = n & 7;
  if (e == 15 && m == 7) return __uint_as_float(s | 0x7fc00000u);
  if (!e) return (s ? -1.f : 1.f) * (float)m * 0.001953125f;
  return __uint_as_float(s | ((e + 120) << 23) | (m << 20));
#endif
}

__device__ __forceinline__ float e8m0(uint32_t n) {
  if (n == 0) return 0x1p-127f;
  return __uint_as_float(n << 23);
}

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// Two floats as BF16, lo in the low half, each rounded to nearest even: one cvt.rn.bf16x2.f32.
__device__ __forceinline__ uint32_t pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  const uint32_t u0 = __float_as_uint(lo);
  const uint32_t u1 = __float_as_uint(hi);
  const uint32_t b0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
  const uint32_t b1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) & 0xFFFF0000u;
  return (b0 & 0xFFFFu) | b1;
#else
  const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b);
#endif
}

// e2m1() of nibble i by bit placement times an exact 2^126; mul.rn.f32 without .ftz keeps the 0.5 subnormal under -ftz.
__device__ __forceinline__ float e2m1_at(uint32_t r, int i) {
  const uint32_t x = r << (22 - 4 * i);
  const float placed = __uint_as_float((x & 0x01C00000u) | ((x << 6) & 0x80000000u));
  float v;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(placed), "f"(0x1p126f));
  return v;
}

// An NVFP4 expert's outer factor: the same quotient every element of expert e used to recompute.
__device__ __forceinline__ float outer_of(const Weight& w, long long e) {
  return w.format ? 0.f : __fdiv_rn(bf(__ldg(w.amax + e)), bf(__ldg(w.den)));
}

// A half-fragment's stored bytes: columns col..col+3 and col+16..col+19 of one row, their two scale bytes.
struct Raw {
  uint32_t lo, hi, sc;
};

// Eight BF16 weights in experts_bf16.cu's fragment layout: each the checkpoint's per-element product, rounded alike.
__device__ __forceinline__ uint4 decode(const Weight& w, const Raw& r, float outer) {
  float v[8];
  if (w.format) {
    const float s0 = e8m0(r.sc & 255), s1 = e8m0(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(e4m3((r.lo >> (8 * i)) & 255), s0);
      v[4 + i] = __fmul_rn(e4m3((r.hi >> (8 * i)) & 255), s1);
    }
  } else {
    const float s0 = e4m3(r.sc & 255), s1 = e4m3(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(__fmul_rn(e2m1_at(r.lo, i), s0), outer);
      v[4 + i] = __fmul_rn(__fmul_rn(e2m1_at(r.hi, i), s1), outer);
    }
  }
  uint4 o;
  o.x = pair(v[0], v[1]);
  o.y = pair(v[2], v[3]);
  o.z = pair(v[4], v[5]);
  o.w = pair(v[6], v[7]);
  return o;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t pair_h2_sm70(float lo, float hi) {
  const __half2 h = __floats2half2_rn(
      fminf(fmaxf(lo, -65504.0f), 65504.0f),
      fminf(fmaxf(hi, -65504.0f), 65504.0f));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void decode_f32_sm70(const Weight& w, const Raw& r, float outer, float (&v)[8]) {
  if (w.format) {
    const float s0 = e8m0(r.sc & 255), s1 = e8m0(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(e4m3((r.lo >> (8 * i)) & 255), s0);
      v[4 + i] = __fmul_rn(e4m3((r.hi >> (8 * i)) & 255), s1);
    }
  } else {
    const float s0 = __fmul_rn(e4m3(r.sc & 255), outer);
    const float s1 = __fmul_rn(e4m3(r.sc >> 8), outer);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(e2m1_at(r.lo, i), s0);
      v[4 + i] = __fmul_rn(e2m1_at(r.hi, i), s1);
    }
  }
}

__device__ __forceinline__ uint4 decode_h2_sm70(const Weight& w, const Raw& r, float outer) {
  float v[8];
  decode_f32_sm70(w, r, outer, v);
  uint4 o;
  o.x = pair_h2_sm70(v[0], v[1]);
  o.y = pair_h2_sm70(v[2], v[3]);
  o.z = pair_h2_sm70(v[4], v[5]);
  o.w = pair_h2_sm70(v[6], v[7]);
  return o;
}
#endif

}  // namespace ink2o
