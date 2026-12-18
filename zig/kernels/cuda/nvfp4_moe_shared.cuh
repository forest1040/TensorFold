// The shared expert (E2M3, MXFP8, or BF16) inside the NVFP4 MoE decode/verify launches:
// extra blocks [0, sh.extra) run gate+up+SwiGLU (or down into y's shared slot) alongside routed blocks [sh.extra, gridDim.x).
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

namespace tf_nvfp4_experts {

struct Nvfp4Shared {
  uint64_t gate_codes;
  uint64_t gate_scales;
  uint64_t up_codes;
  uint64_t up_scales;
  uint64_t down_codes;
  uint64_t down_scales;
  uint64_t x;     // const __nv_bfloat16* mixed [rows][x_stride]
  uint64_t act;   // __nv_bfloat16* shared_act [rows][width]
  uint64_t y;     // float* shared slot of row 0, rows ldy floats apart
  float gate_scale;
  float up_scale;
  float down_scale;
  uint32_t mode;      // 5 = E2M3, 2 = MXFP8, 4 = BF16 (qmmf.zig Mode)
  uint32_t rows;
  uint32_t dims;
  uint32_t width;
  uint32_t x_stride;
  uint32_t ldy;
  uint32_t slices;    // K slices for gate/up (1, 2, or 4); down uses 1
  uint32_t extra;     // shared CTAs in blockIdx.x [0, extra) ahead of routed CTAs
  uint32_t _pad;
};

static_assert(sizeof(Nvfp4Shared) == 120, "Nvfp4Shared ABI size");

__device__ __forceinline__ float nv4s_add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float nv4s_sub(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float nv4s_mul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float nv4s_fma(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float nv4s_div(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float nv4s_rbf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Exact glue_math.cuh tf_exp & fn_shared_swiglu (matches tfq5_moe_shared.cuh op for op).
__device__ __forceinline__ float nv4s_exp(float x) {
  if (x != x) return x;
  if (x > 104.0f) return __int_as_float(0x7f800000);
  if (x < -104.0f) return 0.0f;
  const float j = nv4s_sub(nv4s_fma(x, 0x1.715476p+0f, 0x1.8p+23f), 0x1.8p+23f);
  float f = nv4s_fma(j, -0x1.62e4p-1f, x);
  f = nv4s_fma(j, -0x1.7f7d1cp-20f, f);
  float p = 0x1.a01a02p-13f;
  p = nv4s_fma(p, f, 0x1.6c16c2p-10f);
  p = nv4s_fma(p, f, 0x1.111112p-7f);
  p = nv4s_fma(p, f, 0x1.555556p-5f);
  p = nv4s_fma(p, f, 0x1.555556p-3f);
  p = nv4s_fma(p, f, 0.5f);
  p = nv4s_fma(p, f, 1.0f);
  p = nv4s_fma(p, f, 1.0f);
  const int i = static_cast<int>(j);
  const float a = __int_as_float(i > 0 ? 0x7f000000 : 0x02000000);
  const float b = __int_as_float(i > 0 ? i << 23 : (i + 250) << 23);
  return nv4s_mul(nv4s_mul(p, a), b);
}

__device__ __forceinline__ __nv_bfloat16 nv4s_swiglu(__nv_bfloat16 g, __nv_bfloat16 u) {
  const float x = __bfloat162float(g);
  const float silu = nv4s_rbf(nv4s_div(x, nv4s_add(1.0f, nv4s_exp(-x))));
  return __float2bfloat16_rn(nv4s_mul(silu, __bfloat162float(u)));
}

// Exact qmmf.cu Mode::E2M3 and Mode::MXFP8 decoders.
__device__ __forceinline__ uint32_t nv4s_e2m3pair(uint32_t w) {
  const uint32_t x = (w & 0x3Fu) | ((w & 0xFC0u) << 10);
  const uint32_t t = ((x & 0x001F001Fu) << 4) | ((x & 0x00200020u) << 10);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return tf_common::bf16x2_rebias_sm70(t, 0x1p126f);
#else
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
  return r;
#endif
}

__device__ __forceinline__ uint32_t nv4s_fp8pair(uint32_t w) {
  const uint32_t x = (w & 0xFFu) | ((w & 0xFF00u) << 8);
  const uint32_t t = ((x & 0x007F007Fu) << 4) | ((x & 0x00800080u) << 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return tf_common::bf16x2_rebias_sm70(t, 0x1p120f);
#else
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
  return r;
#endif
}

__device__ __forceinline__ float nv4s_e8m0f(uint8_t b) {
  return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7FC00000u : uint32_t(b) << 23);
}

__device__ __forceinline__ void nv4s_rows(uint32_t (&a)[4], const __nv_bfloat16* x, uint32_t stride, uint32_t rows,
                                          uint32_t m0, uint32_t k, uint32_t lane) {
  const uint32_t r0 = m0 + (lane >> 2), r1 = r0 + 8u, c = k + 2u * (lane & 3u);
  a[0] = r0 < rows ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r0) * stride + c)) : 0u;
  a[1] = r1 < rows ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r1) * stride + c)) : 0u;
  a[2] = r0 < rows ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r0) * stride + c + 8u)) : 0u;
  a[3] = r1 < rows ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r1) * stride + c + 8u)) : 0u;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <int N, bool DO_HI>
__device__ __forceinline__ void nv4s_chain_sm70(
    float (&acc)[N][4], const uint64_t (&codes)[N], const uint64_t (&scales)[N],
    uint32_t mode, const uint32_t (&c)[N], uint32_t kg, uint32_t g0, uint32_t ng,
    const __nv_bfloat16* x, uint32_t stride, uint32_t rows, uint32_t m0, uint32_t lane) {
  if (mode == 5u) {
#pragma unroll 2
    for (uint32_t g = g0; g < g0 + ng; ++g) {
      uint3 wq[N];
      uint32_t sv[N];
#pragma unroll
      for (int i = 0; i < N; ++i) {
        const uint32_t nt = c[i] >> 3, jj = c[i] & 7u;
        const size_t tile = static_cast<size_t>(nt) * kg + g;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(codes[i]) + tile * 768u + jj * 96u;
        wq[i] = make_uint3(__ldg(p32 + lane), __ldg(p32 + 32u + lane), __ldg(p32 + 64u + lane));
        const uint32_t col = jj * 8u + 2u * (lane & 3u);
        sv[i] = __ldg(reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(scales[i]) + tile * 128u + col * 2u));
      }
#pragma unroll
      for (uint32_t kp = 0u; kp < 2u; ++kp) {
        uint32_t a0[4], a1[4];
        nv4s_rows(a0, x, stride, rows, m0, g * 64u + (kp * 2u) * 16u, lane);
        nv4s_rows(a1, x, stride, rows, m0, g * 64u + (kp * 2u + 1u) * 16u, lane);
        const qmm_frag::Sm70A pa0 = qmm_frag::sm70_prep_a<true, DO_HI>(a0[0], a0[1], a0[2], a0[3]);
        const qmm_frag::Sm70A pa1 = qmm_frag::sm70_prep_a<true, DO_HI>(a1[0], a1[1], a1[2], a1[3]);
        const uint32_t sh = kp * 8u;
#pragma unroll
        for (int i = 0; i < N; ++i) {
          const uint32_t u0 = (kp == 0u) ? wq[i].x : ((wq[i].y >> 16) | (wq[i].z << 16));
          const uint32_t u1 = (kp == 0u) ? ((wq[i].x >> 24) | (wq[i].y << 8)) : (wq[i].z >> 8);
          const qmm_frag::Sm70B pb0 = qmm_frag::sm70_prep_b<false>(
              tf_common::e2m3pair_h2_sm70(u0 & 0xFFFu), tf_common::e2m3pair_h2_sm70((u0 >> 12) & 0xFFFu));
          const qmm_frag::Sm70B pb1 = qmm_frag::sm70_prep_b<false>(
              tf_common::e2m3pair_h2_sm70(u1 & 0xFFFu), tf_common::e2m3pair_h2_sm70((u1 >> 12) & 0xFFFu));
          float d[4];
          qmm_frag::sm70_mma_pair_prepped<false, DO_HI>(d, pa0, pb0, pa1, pb1);
          const float s0 = nv4s_e8m0f(static_cast<uint8_t>((sv[i] >> sh) & 0xFFu));
          const float s1 = nv4s_e8m0f(static_cast<uint8_t>((sv[i] >> (16u + sh)) & 0xFFu));
          acc[i][0] = __fmaf_rn(d[0], s0, acc[i][0]);
          acc[i][1] = __fmaf_rn(d[1], s1, acc[i][1]);
          if constexpr (DO_HI) {
            acc[i][2] = __fmaf_rn(d[2], s0, acc[i][2]);
            acc[i][3] = __fmaf_rn(d[3], s1, acc[i][3]);
          }
        }
      }
    }
  } else if (mode == 2u) {
#pragma unroll 2
    for (uint32_t g = g0; g < g0 + ng; ++g) {
      uint4 wq[N];
      uint32_t sv[N];
#pragma unroll
      for (int i = 0; i < N; ++i) {
        const uint32_t nt = c[i] >> 3, jj = c[i] & 7u;
        const size_t tile = static_cast<size_t>(nt) * kg + g;
        wq[i] = __ldg(reinterpret_cast<const uint4*>(codes[i]) + tile * 256u + jj * 32u + lane);
        const uint32_t col = jj * 8u + 2u * (lane & 3u);
        sv[i] = __ldg(reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(scales[i]) + tile * 128u + col * 2u));
      }
#pragma unroll
      for (uint32_t kp = 0u; kp < 2u; ++kp) {
        uint32_t a0[4], a1[4];
        nv4s_rows(a0, x, stride, rows, m0, g * 64u + (kp * 2u) * 16u, lane);
        nv4s_rows(a1, x, stride, rows, m0, g * 64u + (kp * 2u + 1u) * 16u, lane);
        const qmm_frag::Sm70A pa0 = qmm_frag::sm70_prep_a<true, DO_HI>(a0[0], a0[1], a0[2], a0[3]);
        const qmm_frag::Sm70A pa1 = qmm_frag::sm70_prep_a<true, DO_HI>(a1[0], a1[1], a1[2], a1[3]);
        const uint32_t sh = kp * 8u;
#pragma unroll
        for (int i = 0; i < N; ++i) {
          const uint32_t w0 = comp(wq[i], kp * 2u);
          const uint32_t w1 = comp(wq[i], kp * 2u + 1u);
          const qmm_frag::Sm70B pb0 = qmm_frag::sm70_prep_b<false>(
              tf_common::fp8pair_h2_sm70(w0 & 0xFFFFu), tf_common::fp8pair_h2_sm70(w0 >> 16));
          const qmm_frag::Sm70B pb1 = qmm_frag::sm70_prep_b<false>(
              tf_common::fp8pair_h2_sm70(w1 & 0xFFFFu), tf_common::fp8pair_h2_sm70(w1 >> 16));
          float d[4];
          qmm_frag::sm70_mma_pair_prepped<false, DO_HI>(d, pa0, pb0, pa1, pb1);
          const float s0 = nv4s_e8m0f(static_cast<uint8_t>((sv[i] >> sh) & 0xFFu));
          const float s1 = nv4s_e8m0f(static_cast<uint8_t>((sv[i] >> (16u + sh)) & 0xFFu));
          acc[i][0] = __fmaf_rn(d[0], s0, acc[i][0]);
          acc[i][1] = __fmaf_rn(d[1], s1, acc[i][1]);
          if constexpr (DO_HI) {
            acc[i][2] = __fmaf_rn(d[2], s0, acc[i][2]);
            acc[i][3] = __fmaf_rn(d[3], s1, acc[i][3]);
          }
        }
      }
    }
  } else {
#pragma unroll 2
    for (uint32_t g = g0; g < g0 + ng; ++g) {
      uint2 b[N][4];
#pragma unroll
      for (int i = 0; i < N; ++i) {
        const uint2* t = reinterpret_cast<const uint2*>(codes[i]) +
                         (static_cast<size_t>(c[i] >> 3) * kg + g) * 1024u + (c[i] & 7u) * 128u + lane;
#pragma unroll
        for (uint32_t kt = 0u; kt < 4u; ++kt) b[i][kt] = __ldg(t + kt * 32u);
      }
#pragma unroll
      for (uint32_t kp = 0u; kp < 2u; ++kp) {
        uint32_t a0[4], a1[4];
        nv4s_rows(a0, x, stride, rows, m0, g * 64u + (kp * 2u) * 16u, lane);
        nv4s_rows(a1, x, stride, rows, m0, g * 64u + (kp * 2u + 1u) * 16u, lane);
        const qmm_frag::Sm70A pa0 = qmm_frag::sm70_prep_a<true, DO_HI>(a0[0], a0[1], a0[2], a0[3]);
        const qmm_frag::Sm70A pa1 = qmm_frag::sm70_prep_a<true, DO_HI>(a1[0], a1[1], a1[2], a1[3]);
#pragma unroll
        for (int i = 0; i < N; ++i) {
          const qmm_frag::Sm70B pb0 = qmm_frag::sm70_prep_b<true>(b[i][kp * 2u].x, b[i][kp * 2u].y);
          const qmm_frag::Sm70B pb1 = qmm_frag::sm70_prep_b<true>(b[i][kp * 2u + 1u].x, b[i][kp * 2u + 1u].y);
          qmm_frag::sm70_mma_pair_prepped<true, DO_HI>(acc[i], pa0, pb0, pa1, pb1);
        }
      }
    }
  }
}
#endif

// One K slice, k64 groups [g0, g0 + ng), of N (codes, scales, n8 tile) pairs: op-for-op identical to qmmf_body.cuh.
template <int N>
__device__ __forceinline__ void nv4s_chain(float (&acc)[N][4], const uint64_t (&codes)[N], const uint64_t (&scales)[N],
                                           uint32_t mode, const uint32_t (&c)[N], uint32_t kg, uint32_t g0, uint32_t ng,
                                           const __nv_bfloat16* x, uint32_t stride, uint32_t rows, uint32_t m0,
                                           uint32_t lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  if (m0 + 8u < rows)
    nv4s_chain_sm70<N, true>(acc, codes, scales, mode, c, kg, g0, ng, x, stride, rows, m0, lane);
  else
    nv4s_chain_sm70<N, false>(acc, codes, scales, mode, c, kg, g0, ng, x, stride, rows, m0, lane);
  return;
#endif
  if (mode == 5u) {
    // OCP FP6 E2M3: codes [N/64][KG][8][3][32] u32, scales [N/64][KG][64][2] u8 UE8M0
#pragma unroll 2
    for (uint32_t g = g0; g < g0 + ng; ++g) {
      uint3 wq[N];
      uint32_t sv[N];
#pragma unroll
      for (int i = 0; i < N; ++i) {
        const uint32_t nt = c[i] >> 3, jj = c[i] & 7u;
        const size_t tile = static_cast<size_t>(nt) * kg + g;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(codes[i]) + tile * 768u + jj * 96u;
        wq[i] = make_uint3(__ldg(p32 + lane), __ldg(p32 + 32u + lane), __ldg(p32 + 64u + lane));
        const uint32_t col = jj * 8u + 2u * (lane & 3u);
        sv[i] = __ldg(reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(scales[i]) + tile * 128u + col * 2u));
      }
      float d[N][4];
#pragma unroll
      for (uint32_t kt = 0u; kt < 4u; ++kt) {
        uint32_t a[4];
        nv4s_rows(a, x, stride, rows, m0, g * 64u + kt * 16u, lane);
#pragma unroll
        for (int i = 0; i < N; ++i) {
          const uint32_t u24 = (kt == 0u) ? wq[i].x
                             : (kt == 1u) ? ((wq[i].x >> 24) | (wq[i].y << 8))
                             : (kt == 2u) ? ((wq[i].y >> 16) | (wq[i].z << 16))
                             : (wq[i].z >> 8);
          const uint32_t b0 = nv4s_e2m3pair(u24 & 0xFFFu);
          const uint32_t b1 = nv4s_e2m3pair((u24 >> 12) & 0xFFFu);
          if ((kt & 1u) == 0u) qmm_frag::mma0(d[i], a, b0, b1);
          else qmm_frag::mma(d[i], a, b0, b1);
        }
        if (kt & 1u) {
          const uint32_t sh = (kt >> 1) * 8u;
#pragma unroll
          for (int i = 0; i < N; ++i) {
            const float s0 = nv4s_e8m0f(static_cast<uint8_t>((sv[i] >> sh) & 0xFFu));
            const float s1 = nv4s_e8m0f(static_cast<uint8_t>((sv[i] >> (16u + sh)) & 0xFFu));
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][e] = __fmaf_rn(d[i][e], (e & 1) ? s1 : s0, acc[i][e]);
          }
        }
      }
    }
  } else if (mode == 2u) {
    // MXFP8: codes [N/64][KG][8][32] uint4, scales [N/64][KG][64][2] u8 UE8M0
#pragma unroll 2
    for (uint32_t g = g0; g < g0 + ng; ++g) {
      uint4 wq[N];
      uint32_t sv[N];
#pragma unroll
      for (int i = 0; i < N; ++i) {
        const uint32_t nt = c[i] >> 3, jj = c[i] & 7u;
        const size_t tile = static_cast<size_t>(nt) * kg + g;
        wq[i] = __ldg(reinterpret_cast<const uint4*>(codes[i]) + tile * 256u + jj * 32u + lane);
        const uint32_t col = jj * 8u + 2u * (lane & 3u);
        sv[i] = __ldg(reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(scales[i]) + tile * 128u + col * 2u));
      }
      float d[N][4];
#pragma unroll
      for (uint32_t kt = 0u; kt < 4u; ++kt) {
        uint32_t a[4];
        nv4s_rows(a, x, stride, rows, m0, g * 64u + kt * 16u, lane);
#pragma unroll
        for (int i = 0; i < N; ++i) {
          const uint32_t word = comp(wq[i], kt);
          const uint32_t b0 = nv4s_fp8pair(word & 0xFFFFu);
          const uint32_t b1 = nv4s_fp8pair(word >> 16);
          if ((kt & 1u) == 0u) qmm_frag::mma0(d[i], a, b0, b1);
          else qmm_frag::mma(d[i], a, b0, b1);
        }
        if (kt & 1u) {
          const uint32_t sh = (kt >> 1) * 8u;
#pragma unroll
          for (int i = 0; i < N; ++i) {
            const float s0 = nv4s_e8m0f(static_cast<uint8_t>((sv[i] >> sh) & 0xFFu));
            const float s1 = nv4s_e8m0f(static_cast<uint8_t>((sv[i] >> (16u + sh)) & 0xFFu));
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][e] = __fmaf_rn(d[i][e], (e & 1) ? s1 : s0, acc[i][e]);
          }
        }
      }
    }
  } else {
    // BF16: codes [N/64][KG][8][4][32] uint2
#pragma unroll 2
    for (uint32_t g = g0; g < g0 + ng; ++g) {
      uint2 b[N][4];
#pragma unroll
      for (int i = 0; i < N; ++i) {
        const uint2* t = reinterpret_cast<const uint2*>(codes[i]) +
                         (static_cast<size_t>(c[i] >> 3) * kg + g) * 1024u + (c[i] & 7u) * 128u + lane;
#pragma unroll
        for (uint32_t kt = 0u; kt < 4u; ++kt) b[i][kt] = __ldg(t + kt * 32u);
      }
#pragma unroll
      for (uint32_t kt = 0u; kt < 4u; ++kt) {
        uint32_t a[4];
        nv4s_rows(a, x, stride, rows, m0, g * 64u + kt * 16u, lane);
#pragma unroll
        for (int i = 0; i < N; ++i) qmm_frag::mma(acc[i], a, b[i][kt].x, b[i][kt].y);
      }
    }
  }
}

// Gate + Up + exact SwiGLU for 4-warp CTAs (sk in {1, 2, 4}).
__device__ __forceinline__ void nv4s_gu(const Nvfp4Shared& p, uint32_t block) {
  __shared__ float s_part[3u * 256u];  // up to 3 non-zero slices x 8 floats x 32 lanes (3 KiB)
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t sk = p.slices, tiles = 4u / sk, cl = warp / sk, s = warp % sk;
  const uint32_t c = block * tiles + cl, kg = p.dims >> 6, per = kg / sk;
  const bool live = c < (p.width >> 3);
  const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(p.x);
  __nv_bfloat16* act = reinterpret_cast<__nv_bfloat16*>(p.act);
  const uint64_t codes[2] = {p.gate_codes, p.up_codes};
  const uint64_t scales[2] = {p.gate_scales, p.up_scales};
  const uint32_t cc[2] = {c, c};
  for (uint32_t m0 = 0u; m0 < p.rows; m0 += 16u) {
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    if (live) nv4s_chain<2>(acc, codes, scales, p.mode, cc, kg, s * per, per, x, p.x_stride, p.rows, m0, lane);
    if (sk > 1u) {
      __syncthreads();
      float* mine = s_part + (cl * (sk - 1u) + (s == 0u ? 0u : s - 1u)) * 256u;
      if (s != 0u) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
          mine[e * 32u + lane] = acc[0][e];
          mine[(4u + e) * 32u + lane] = acc[1][e];
        }
      }
      __syncthreads();
      if (s == 0u) {
        for (uint32_t q = 0u; q + 1u < sk; ++q) {
#pragma unroll
          for (uint32_t e = 0u; e < 4u; ++e) {
            acc[0][e] = nv4s_add(acc[0][e], mine[q * 256u + e * 32u + lane]);
            acc[1][e] = nv4s_add(acc[1][e], mine[q * 256u + (4u + e) * 32u + lane]);
          }
        }
      }
    }
    if (s != 0u || !live) continue;
    const uint32_t col = c * 8u + 2u * (lane & 3u);
#pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
      const uint32_t row = m0 + (lane >> 2) + 8u * h;
      if (row >= p.rows) continue;
#pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const __nv_bfloat16 gv = __float2bfloat16_rn(nv4s_mul(acc[0][2u * h + e], p.gate_scale));
        const __nv_bfloat16 uv = __float2bfloat16_rn(nv4s_mul(acc[1][2u * h + e], p.up_scale));
        act[static_cast<size_t>(row) * p.width + col + e] = nv4s_swiglu(gv, uv);
      }
    }
  }
}

// Down projection (sk = 1, 2 n8 column tiles per warp = 64 cols/CTA) directly into y's shared slot (fp32).
__device__ __forceinline__ void nv4s_down(const Nvfp4Shared& p, uint32_t block) {
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, kg = p.width >> 6;
  const uint32_t c0 = (block * 4u + warp) * 2u;
  if (c0 >= (p.dims >> 3)) return;
  const __nv_bfloat16* act = reinterpret_cast<const __nv_bfloat16*>(p.act);
  float* y = reinterpret_cast<float*>(p.y);
  const uint64_t codes[2] = {p.down_codes, p.down_codes};
  const uint64_t scales[2] = {p.down_scales, p.down_scales};
  const uint32_t cc[2] = {c0, c0 + 1u};
  for (uint32_t m0 = 0u; m0 < p.rows; m0 += 16u) {
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    nv4s_chain<2>(acc, codes, scales, p.mode, cc, kg, 0u, kg, act, p.width, p.rows, m0, lane);
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
      for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t row = m0 + (lane >> 2) + 8u * h;
        if (row >= p.rows) continue;
        float* dst = y + static_cast<size_t>(row) * p.ldy + (c0 + j) * 8u + 2u * (lane & 3u);
        dst[0] = nv4s_mul(acc[j][2u * h], p.down_scale);
        dst[1] = nv4s_mul(acc[j][2u * h + 1u], p.down_scale);
      }
    }
  }
}

// Companion 4-warp entries: blockIdx.x < sh.extra runs the shared expert; blockIdx.x >= sh.extra runs routed unchanged.
extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_up_half_sx(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                        const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                        const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                        float limit, int skip, Nvfp4Shared sh) {
  if (blockIdx.x < sh.extra) {
    nv4s_gu(sh, blockIdx.x);
    return;
  }
  TF_RING_STORAGE Ring<2, 4, uint2> ring;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, wi = threadIdx.x >> 5;
  const int units = __ldg(counts) * NB * 2;
  const int rb = static_cast<int>(blockIdx.x - sh.extra);
  const int rgrid = static_cast<int>(gridDim.x - sh.extra);
  for (int unit = rb * 4 + wi; unit < units; unit += rgrid * 4) {
    const int it = unit / (NB * 2), rest = unit - it * NB * 2, cb = rest >> 1, jh = rest & 1;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (2 * BLOCK4);
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[2][2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
      const int rem = cnt - r0;
      if (rem == 1) {
        float racc[1][2][2] = {};
        ring.run(KG, wi, lane, t, jh, blk, x0, x1, v0, false,
                 [&](const Half<2>& st) { compute_half_sm70_small<2, 1>(racc, st, gq, t, jh); });
        scatter_half_sm70_small<2, 1>(acc, racc, gq, t);
      } else if (rem == 2) {
        float racc[2][2][2] = {};
        ring.run(KG, wi, lane, t, jh, blk, x0, x1, v0, false,
                 [&](const Half<2>& st) { compute_half_sm70_small<2, 2>(racc, st, gq, t, jh); });
        scatter_half_sm70_small<2, 2>(acc, racc, gq, t);
      } else if (rem <= 8) {
        ring.run(KG, wi, lane, t, jh, blk, x0, x1, v0, false,
                 [&](const Half<2>& st) { compute_half<2, false>(acc, st, false, jh); });
      } else {
        ring.run(KG, wi, lane, t, jh, blk, x0, x1, v0, v1, [&](const Half<2>& st) { compute_half<2, true>(acc, st, v1, jh); });
      }
#else
      ring.run(KG, wi, lane, t, jh, blk, x0, x1, v0, v1, [&](const Half<2>& st) { compute_half<2>(acc, st, v1, jh); });
#endif
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const float g = __ldg(scale + e * 2 + m);
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) acc[m][j][q] *= g;
      }
      epilogue_half<2, 2>(acc, out, N, cb * COLS + 16 * jh + 2 * t, pr0, pr1, v0, v1, limit);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_up_waves_sx(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                         const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                         const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                         float limit, int skip, Nvfp4Shared sh) {
  if (blockIdx.x < sh.extra) {
    nv4s_gu(sh, blockIdx.x);
    return;
  }
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, wi = threadIdx.x >> 5;
  const int units = __ldg(counts) * NB;
  if (units == 0) return;
  const int rb = static_cast<int>(blockIdx.x - sh.extra);
  const int rgrid = static_cast<int>(gridDim.x - sh.extra);
  const int warps = rgrid * 4, waves = (units + warps - 1) / warps;
  const int run = (units + waves - 1) / waves, w = rb * 4 + wi;
  if (w >= run) return;
  for (int unit = w; unit < units; unit += run)
    unit_full<2, 2, 4>(unit, lane, gq, t, wi, X, x_stride, slots, W, scale, KG, NB, items, members, out, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_down_waves_sx(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                           const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                           int N, float limit, int skip, Nvfp4Shared sh) {
  if (blockIdx.x < sh.extra) {
    nv4s_down(sh, blockIdx.x);
    return;
  }
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, wi = threadIdx.x >> 5;
  const int units = __ldg(counts) * NB;
  if (units == 0) return;
  const int rb = static_cast<int>(blockIdx.x - sh.extra);
  const int rgrid = static_cast<int>(gridDim.x - sh.extra);
  const int warps = rgrid * 4, waves = (units + warps - 1) / warps;
  const int run = (units + waves - 1) / waves, w = rb * 4 + wi;
  if (w >= run) return;
  for (int unit = w; unit < units; unit += run)
    unit_full<1, 0, 4>(unit, lane, gq, t, wi, X, x_stride, slots, W, scale, KG, NB, items, members, out, N, limit, skip);
}

// SiOQ v0.9.2 Option B (+2b nested E2M1->E2M3) single-pass decode kernels (plain & fused shared-expert) + count-only telemetry!
extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_plus2b_up_waves(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                             const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                             const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                             int N, float limit, int skip, const uint2* __restrict__ ref_pool,
                             const int* __restrict__ slot_map) {
  __shared__ uint16_t s_p2b_lut[64];
  if (threadIdx.x < 64) s_p2b_lut[threadIdx.x] = tf_common::fp4_plus2b_lut_entry(threadIdx.x);
  __syncthreads();
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, wi = threadIdx.x >> 5;
  const int units = __ldg(counts) * NB;
  if (units == 0) return;
  const int warps = gridDim.x * 4, waves = (units + warps - 1) / warps;
  const int run = (units + waves - 1) / waves, w = blockIdx.x * 4 + wi;
  if (w >= run) return;
  for (int unit = w; unit < units; unit += run)
    unit_full_plus2b<2, 2, 4>(unit, lane, gq, t, wi, X, x_stride, slots, W, scale, ref_pool, slot_map, KG, NB, items,
                              members, out, N, limit, skip, s_p2b_lut);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_plus2b_down_waves(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                               const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                               const int* __restrict__ items, const int* __restrict__ counts,
                               const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip,
                               const uint2* __restrict__ ref_pool, const int* __restrict__ slot_map) {
  __shared__ uint16_t s_p2b_lut[64];
  if (threadIdx.x < 64) s_p2b_lut[threadIdx.x] = tf_common::fp4_plus2b_lut_entry(threadIdx.x);
  __syncthreads();
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, wi = threadIdx.x >> 5;
  const int units = __ldg(counts) * NB;
  if (units == 0) return;
  const int warps = gridDim.x * 4, waves = (units + warps - 1) / warps;
  const int run = (units + waves - 1) / waves, w = blockIdx.x * 4 + wi;
  if (w >= run) return;
  for (int unit = w; unit < units; unit += run)
    unit_full_plus2b<1, 0, 4>(unit, lane, gq, t, wi, X, x_stride, slots, W, scale, ref_pool, slot_map, KG, NB, items,
                              members, out, N, limit, skip, s_p2b_lut);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_plus2b_up_waves_sx(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                                const int* __restrict__ items, const int* __restrict__ counts,
                                const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip,
                                Nvfp4Shared sh, const uint2* __restrict__ ref_pool, const int* __restrict__ slot_map) {
  if (blockIdx.x < sh.extra) {
    nv4s_gu(sh, blockIdx.x);
    return;
  }
  __shared__ uint16_t s_p2b_lut[64];
  if (threadIdx.x < 64) s_p2b_lut[threadIdx.x] = tf_common::fp4_plus2b_lut_entry(threadIdx.x);
  __syncthreads();
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, wi = threadIdx.x >> 5;
  const int units = __ldg(counts) * NB;
  if (units == 0) return;
  const int rb = static_cast<int>(blockIdx.x - sh.extra);
  const int rgrid = static_cast<int>(gridDim.x - sh.extra);
  const int warps = rgrid * 4, waves = (units + warps - 1) / warps;
  const int run = (units + waves - 1) / waves, w = rb * 4 + wi;
  if (w >= run) return;
  for (int unit = w; unit < units; unit += run)
    unit_full_plus2b<2, 2, 4>(unit, lane, gq, t, wi, X, x_stride, slots, W, scale, ref_pool, slot_map, KG, NB, items,
                              members, out, N, limit, skip, s_p2b_lut);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_nvfp4_plus2b_down_waves_sx(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                  const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                                  const int* __restrict__ items, const int* __restrict__ counts,
                                  const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip,
                                  Nvfp4Shared sh, const uint2* __restrict__ ref_pool, const int* __restrict__ slot_map) {
  if (blockIdx.x < sh.extra) {
    nv4s_down(sh, blockIdx.x);
    return;
  }
  __shared__ uint16_t s_p2b_lut[64];
  if (threadIdx.x < 64) s_p2b_lut[threadIdx.x] = tf_common::fp4_plus2b_lut_entry(threadIdx.x);
  __syncthreads();
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, wi = threadIdx.x >> 5;
  const int units = __ldg(counts) * NB;
  if (units == 0) return;
  const int rb = static_cast<int>(blockIdx.x - sh.extra);
  const int rgrid = static_cast<int>(gridDim.x - sh.extra);
  const int warps = rgrid * 4, waves = (units + warps - 1) / warps;
  const int run = (units + waves - 1) / waves, w = rb * 4 + wi;
  if (w >= run) return;
  for (int unit = w; unit < units; unit += run)
    unit_full_plus2b<1, 0, 4>(unit, lane, gq, t, wi, X, x_stride, slots, W, scale, ref_pool, slot_map, KG, NB, items,
                              members, out, N, limit, skip, s_p2b_lut);
}

// Single-pass Option B telemetry counter (<1 us): accumulates w^2 mass histogram & hot hits without splitting buckets!
extern "C" __global__ void tf_sioq_dynamoe_count_only(
    const int* __restrict__ picks,
    const float* __restrict__ wts,
    const int* __restrict__ slot_map,
    unsigned int* __restrict__ hist,
    unsigned int* __restrict__ hit_tot,
    int pairs,
    int num_experts) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pairs) return;
  int e = picks[idx];
  if (e < 0 || e >= num_experts) return;
  unsigned int q_mass = 1u;
  if (wts != nullptr) {
    const float w = wts[idx];
    const unsigned int q = __float2uint_rn(w * w * 4096.0f);
    q_mass = q > 0u ? q : 1u;
  }
  atomicAdd(&hist[e], q_mass);
  if (slot_map[e] >= 0) atomicAdd(&hit_tot[0], 1u);
  atomicAdd(&hit_tot[1], 1u);
}

}  // namespace tf_nvfp4_experts
