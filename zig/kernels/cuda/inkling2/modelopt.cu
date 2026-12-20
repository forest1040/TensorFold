// Mini routed experts: checkpoint NVFP4/MXFP8 codes decode to BF16 mma fragments; no activation quantization.
#include <cuda_bf16.h>
#include <stdint.h>
#include "experts.cuh"
#include "modelopt_decode.cuh"

namespace ink2o {

constexpr int kDecodeTiles = 1;  // n8 tiles a decode warp (modelopt.zig decode_columns = 8 x this); prompt: NTW
constexpr int kRowBytes = 144;  // a staged row: 128 code bytes + 16, so the 8 rows a load touches use distinct banks

// A warp's tile in registers: up to 128 code bytes of its 8 NT rows (8 lanes a row), the lane's row's scales
template <int NT>
struct Tile {  // K % 32 == 0
  uint4 codes[2 * NT];
  uint32_t scales[4];
};

// Up to four scale bytes as one little-endian word, none read past `n`: a tail or an unaligned row's scales.
__device__ __forceinline__ uint32_t scale_word(const uint8_t* p, int n) {
  uint32_t v = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b)
    if (b < n) v |= (uint32_t)__ldg(p + b) << (8 * b);
  return v;
}

template <int NT>
__device__ __forceinline__ void fetch(const Weight& w, long long e, int cb, int g0, int steps, int lane, Tile<NT>& t) {
  const int bytes = steps * (w.format ? 32 : 16);
#pragma unroll
  for (int i = 0; i < 2 * NT; ++i) {
    const int q = lane + 32 * i, lr = q >> 3, chunk = q & 7;
    if (chunk * 16 >= bytes) continue;
    const long long row = w.row0 + w.row_step * (cb * 8 * NT + lr);
    const long long z = (e * w.N + row) * w.K + 32LL * g0;  // first element of the tile
    t.codes[i] = __ldg(reinterpret_cast<const uint4*>(w.codes + (w.format ? z : z / 2) + chunk * 16));
  }
  if (lane >= 8 * NT) return;
  const long long row = w.row0 + w.row_step * (cb * 8 * NT + lane);
  const long long z = (e * w.N + row) * w.K + 32LL * g0;
  const int n = w.format ? steps : 2 * steps;  // the row's scale bytes in this tile; unpadded, the last ends the data
  const uint8_t* src = w.scales + z / w.G;
  if (((reinterpret_cast<uintptr_t>(src) | n) & 3) == 0) {  // aligned, no partial word (Mini's shapes): whole words
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (4 * i < n) t.scales[i] = __ldg(reinterpret_cast<const uint32_t*>(src) + i);
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (4 * i < n) t.scales[i] = scale_word(src + 4 * i, n - 4 * i);
}

template <int NT>
__device__ __forceinline__ void put(const Weight& w, int steps, int lane, const Tile<NT>& t,
                                    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
  const int bytes = steps * (w.format ? 32 : 16);
#pragma unroll
  for (int i = 0; i < 2 * NT; ++i) {
    const int q = lane + 32 * i, lr = q >> 3, chunk = q & 7;
    if (chunk * 16 < bytes) *reinterpret_cast<uint4*>(codes + lr * kRowBytes + chunk * 16) = t.codes[i];
  }
  if (lane < 8 * NT)
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<uint32_t*>(scales + lane * 16)[i] = t.scales[i];
}

// Step gg of a staged tile, fragment rows 8j + lane / 4: the bytes ld_w used to read from global memory.
__device__ __forceinline__ Raw staged(const Weight& w, const uint8_t* codes, const uint8_t* scales, int gg, int lane,
                                      int j) {
  const int lr = 8 * j + (lane >> 2), t = lane & 3;
  const uint8_t* c = codes + lr * kRowBytes;
  Raw r;
  if (w.format) {
    r.lo = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t);
    r.hi = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t + 16);
    r.sc = scales[lr * 16 + gg] * 0x101u;  // one MXFP8 scale covers both halves
  } else {
    r.lo = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t);
    r.hi = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t + 8);
    r.sc = scales[lr * 16 + 2 * gg] | (uint32_t)scales[lr * 16 + 2 * gg + 1] << 8;
  }
  return r;
}

// experts.cuh's bf16 epilogue for NT n8 tiles; with `up`, w13 rows: even to gate[col / 2], odd to up[col / 2].
template <int RT, int NT>
__device__ __forceinline__ void store(const float (&acc)[1][RT][NT][4], int r, void* out, void* up, int N, int col0,
                                      int pr0, int pr1, bool v0, bool v1) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!(h ? v1 : v0)) continue;
    const size_t row = (size_t)(h ? pr1 : pr0) * N;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const __nv_bfloat162 o = __floats2bfloat162_rn(acc[0][r][j][2 * h], acc[0][r][j][2 * h + 1]);
      if (up) {
        reinterpret_cast<__nv_bfloat16*>(out)[row + (col0 + 8 * j) / 2] = o.x;
        reinterpret_cast<__nv_bfloat16*>(up)[row + (col0 + 8 * j) / 2] = o.y;
      } else {
        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + row + col0 + 8 * j) = o;
      }
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <int NT, typename StepFn>
__device__ __forceinline__ void run_k_decode_sm70(
    const Weight& w, long long e, int cb, int KG, int ts, int lane,
    const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1,
    Tile<NT>& next, uint2 (&xn)[2][2], uint8_t* codes, uint8_t* scales, StepFn step_fn) {
  const uint2 zero = make_uint2(0u, 0u);
  for (int g0 = 0; g0 < KG; g0 += ts) {
    const int steps = KG - g0 < ts ? KG - g0 : ts;
    __syncwarp();
    put(w, steps, lane, next, codes, scales);
    __syncwarp();
    if (g0 + ts < KG) fetch(w, e, cb, g0 + ts, KG - g0 - ts < ts ? KG - g0 - ts : ts, lane, next);
    for (int gg = 0; gg < steps; ++gg) {
      const int g = g0 + gg;
      uint2 cur[2][2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        cur[0][q] = xn[0][q];
        cur[1][q] = xn[1][q];
        const uint2* pa = reinterpret_cast<const uint2*>(x0 + 32 * (g + 1) + 16 * q);
        const uint2* pb = reinterpret_cast<const uint2*>(x1 + 32 * (g + 1) + 16 * q);
        xn[0][q] = g + 1 < KG && v0 ? __ldg(pa) : zero;
        xn[1][q] = g + 1 < KG && v1 ? __ldg(pb) : zero;
      }
      step_fn(gg, cur);
    }
  }
}
#endif

template <int RT, int WARPS, int NT>
__device__ __forceinline__ void body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, Weight w,
                                     int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,
                                     const int* __restrict__ members, void* __restrict__ out, int N, int skip,
                                     void* __restrict__ up = nullptr) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(item_count) * NB;
  __shared__ __align__(16) uint8_t tiles[WARPS][8 * NT * kRowBytes];
  __shared__ __align__(16) uint8_t tile_scales[WARPS][8 * NT * 16];
  uint8_t* codes = tiles[threadIdx.x >> 5];
  uint8_t* scales = tile_scales[threadIdx.x >> 5];
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const float outer = outer_of(w, e);
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      bool v[RT][2];
      int pr[RT][2];
      const __nv_bfloat16* x[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
          x[r][h] = X + (size_t)(slots ? pr[r][h] / slots : pr[r][h]) * x_stride + 4 * t;
        }
      float acc[1][RT][NT][4];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[0][r][j][0] = acc[0][r][j][1] = acc[0][r][j][2] = acc[0][r][j][3] = 0.f;
      const uint2 zero = make_uint2(0u, 0u);
      const int ts = w.format ? 4 : 8;  // steps a staged tile
      uint2 xn[2][2] = {{zero, zero}, {zero, zero}};  // decode: the next step's inputs
      if constexpr (RT == 1)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          xn[0][q] = v[0][0] ? __ldg(reinterpret_cast<const uint2*>(x[0][0] + 16 * q)) : zero;
          xn[1][q] = v[0][1] ? __ldg(reinterpret_cast<const uint2*>(x[0][1] + 16 * q)) : zero;
        }
      Tile<NT> next;  // decode (RT 1) fetches the next tile while this one sums; prompt tiles load in place
      if (RT == 1) fetch(w, e, cb, 0, KG < ts ? KG : ts, lane, next);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
      if constexpr (RT == 1) {
        const int rem = cnt - r0;
        if (rem == 1) {
          float racc[1][NT] = {};
          run_k_decode_sm70<NT>(w, e, cb, KG, ts, lane, x[0][0], x[0][1], v[0][0], v[0][1], next, xn, codes, scales,
            [&](int gg, const uint2 (&cur)[2][2]) {
              const uint32_t x01 = __shfl_sync(0xffffffffu, cur[0][0].x, t);
              const uint32_t x23 = __shfl_sync(0xffffffffu, cur[0][0].y, t);
              const uint32_t x45 = __shfl_sync(0xffffffffu, cur[0][1].x, t);
              const uint32_t x67 = __shfl_sync(0xffffffffu, cur[0][1].y, t);
              const float fx0 = __uint_as_float((x01 & 0xFFFFu) << 16);
              const float fx1 = __uint_as_float(x01 & 0xFFFF0000u);
              const float fx2 = __uint_as_float((x23 & 0xFFFFu) << 16);
              const float fx3 = __uint_as_float(x23 & 0xFFFF0000u);
              const float fx4 = __uint_as_float((x45 & 0xFFFFu) << 16);
              const float fx5 = __uint_as_float(x45 & 0xFFFF0000u);
              const float fx6 = __uint_as_float((x67 & 0xFFFFu) << 16);
              const float fx7 = __uint_as_float(x67 & 0xFFFF0000u);
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                float wv[8];
                decode_f32_sm70(w, staged(w, codes, scales, gg, lane, j), outer, wv);
                float s = racc[0][j];
                s = fmaf(fx0, wv[0], s); s = fmaf(fx1, wv[1], s);
                s = fmaf(fx2, wv[2], s); s = fmaf(fx3, wv[3], s);
                s = fmaf(fx4, wv[4], s); s = fmaf(fx5, wv[5], s);
                s = fmaf(fx6, wv[6], s); s = fmaf(fx7, wv[7], s);
                racc[0][j] = s;
              }
            });
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            float s = racc[0][j];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            const float c0 = __shfl_sync(0xffffffffu, s, t << 3);
            const float c1 = __shfl_sync(0xffffffffu, s, (t << 3) + 4);
            if (gq == 0) {
              acc[0][0][j][0] = c0;
              acc[0][0][j][1] = c1;
            }
          }
        } else if (rem == 2) {
          float racc[2][NT] = {};
          run_k_decode_sm70<NT>(w, e, cb, KG, ts, lane, x[0][0], x[0][1], v[0][0], v[0][1], next, xn, codes, scales,
            [&](int gg, const uint2 (&cur)[2][2]) {
              float fx[2][8];
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const uint32_t x01 = __shfl_sync(0xffffffffu, cur[0][0].x, 4 * r + t);
                const uint32_t x23 = __shfl_sync(0xffffffffu, cur[0][0].y, 4 * r + t);
                const uint32_t x45 = __shfl_sync(0xffffffffu, cur[0][1].x, 4 * r + t);
                const uint32_t x67 = __shfl_sync(0xffffffffu, cur[0][1].y, 4 * r + t);
                fx[r][0] = __uint_as_float((x01 & 0xFFFFu) << 16);
                fx[r][1] = __uint_as_float(x01 & 0xFFFF0000u);
                fx[r][2] = __uint_as_float((x23 & 0xFFFFu) << 16);
                fx[r][3] = __uint_as_float(x23 & 0xFFFF0000u);
                fx[r][4] = __uint_as_float((x45 & 0xFFFFu) << 16);
                fx[r][5] = __uint_as_float(x45 & 0xFFFF0000u);
                fx[r][6] = __uint_as_float((x67 & 0xFFFFu) << 16);
                fx[r][7] = __uint_as_float(x67 & 0xFFFF0000u);
              }
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                float wv[8];
                decode_f32_sm70(w, staged(w, codes, scales, gg, lane, j), outer, wv);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                  float s = racc[r][j];
                  s = fmaf(fx[r][0], wv[0], s); s = fmaf(fx[r][1], wv[1], s);
                  s = fmaf(fx[r][2], wv[2], s); s = fmaf(fx[r][3], wv[3], s);
                  s = fmaf(fx[r][4], wv[4], s); s = fmaf(fx[r][5], wv[5], s);
                  s = fmaf(fx[r][6], wv[6], s); s = fmaf(fx[r][7], wv[7], s);
                  racc[r][j] = s;
                }
              }
            });
#pragma unroll
          for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              float s = racc[r][j];
              s += __shfl_xor_sync(0xffffffffu, s, 1);
              s += __shfl_xor_sync(0xffffffffu, s, 2);
              const float c0 = __shfl_sync(0xffffffffu, s, t << 3);
              const float c1 = __shfl_sync(0xffffffffu, s, (t << 3) + 4);
              if (gq == r) {
                acc[0][0][j][0] = c0;
                acc[0][0][j][1] = c1;
              }
            }
          }
        } else if (rem <= 8) {
          float d_lo[NT][8] = {};
          float d_hi_dummy[8] = {};
          run_k_decode_sm70<NT>(w, e, cb, KG, ts, lane, x[0][0], x[0][1], v[0][0], v[0][1], next, xn, codes, scales,
            [&](int gg, const uint2 (&cur)[2][2]) {
              const qmm_frag::Sm70A pa0 = qmm_frag::sm70_prep_a<true, false>(cur[0][0].x, 0u, cur[0][0].y, 0u);
              const qmm_frag::Sm70A pa1 = qmm_frag::sm70_prep_a<true, false>(cur[0][1].x, 0u, cur[0][1].y, 0u);
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                const uint4 ww = decode_h2_sm70(w, staged(w, codes, scales, gg, lane, j), outer);
                const qmm_frag::Sm70B pb0 = qmm_frag::sm70_prep_b<false>(ww.x, ww.y);
                const qmm_frag::Sm70B pb1 = qmm_frag::sm70_prep_b<false>(ww.z, ww.w);
                qmm_frag::mma884_sm70(d_lo[j], pa0.lo0, pa0.lo1, pb0.b0, pb0.b1);
                qmm_frag::mma884_sm70(d_lo[j], pa1.lo0, pa1.lo1, pb1.b0, pb1.b1);
              }
            });
#pragma unroll
          for (int j = 0; j < NT; ++j)
            qmm_frag::sm70_reduce_scatter_to_d<false, false>(acc[0][0][j], d_lo[j], d_hi_dummy);
        } else {
          float d_lo[NT][8] = {};
          float d_hi[NT][8] = {};
          run_k_decode_sm70<NT>(w, e, cb, KG, ts, lane, x[0][0], x[0][1], v[0][0], v[0][1], next, xn, codes, scales,
            [&](int gg, const uint2 (&cur)[2][2]) {
              const qmm_frag::Sm70A pa0 = qmm_frag::sm70_prep_a<true, true>(cur[0][0].x, cur[1][0].x, cur[0][0].y, cur[1][0].y);
              const qmm_frag::Sm70A pa1 = qmm_frag::sm70_prep_a<true, true>(cur[0][1].x, cur[1][1].x, cur[0][1].y, cur[1][1].y);
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                const uint4 ww = decode_h2_sm70(w, staged(w, codes, scales, gg, lane, j), outer);
                const qmm_frag::Sm70B pb0 = qmm_frag::sm70_prep_b<false>(ww.x, ww.y);
                const qmm_frag::Sm70B pb1 = qmm_frag::sm70_prep_b<false>(ww.z, ww.w);
                qmm_frag::mma884_sm70(d_lo[j], pa0.lo0, pa0.lo1, pb0.b0, pb0.b1);
                qmm_frag::mma884_sm70(d_lo[j], pa1.lo0, pa1.lo1, pb1.b0, pb1.b1);
                qmm_frag::mma884_sm70(d_hi[j], pa0.hi0, pa0.hi1, pb0.b0, pb0.b1);
                qmm_frag::mma884_sm70(d_hi[j], pa1.hi0, pa1.hi1, pb1.b0, pb1.b1);
              }
            });
#pragma unroll
          for (int j = 0; j < NT; ++j)
            qmm_frag::sm70_reduce_scatter_to_d<false, true>(acc[0][0][j], d_lo[j], d_hi[j]);
        }
      } else {
#endif
      for (int g0 = 0; g0 < KG; g0 += ts) {
        const int steps = KG - g0 < ts ? KG - g0 : ts;
        __syncwarp();
        if (RT != 1) fetch(w, e, cb, g0, steps, lane, next);
        put(w, steps, lane, next, codes, scales);
        __syncwarp();
        if (RT == 1 && g0 + ts < KG) fetch(w, e, cb, g0 + ts, KG - g0 - ts < ts ? KG - g0 - ts : ts, lane, next);
        for (int gg = 0; gg < steps; ++gg) {
          const int g = g0 + gg;
          uint2 cur[2][2];  // decode: this step's inputs, fetched a step early
          if constexpr (RT == 1) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              cur[0][q] = xn[0][q];
              cur[1][q] = xn[1][q];
              const uint2* pa = reinterpret_cast<const uint2*>(x[0][0] + 32 * (g + 1) + 16 * q);
              const uint2* pb = reinterpret_cast<const uint2*>(x[0][1] + 32 * (g + 1) + 16 * q);
              xn[0][q] = g + 1 < KG && v[0][0] ? __ldg(pa) : zero;
              xn[1][q] = g + 1 < KG && v[0][1] ? __ldg(pb) : zero;
            }
          }
          uint4 ww[NT];
#pragma unroll
          for (int j = 0; j < NT; ++j) ww[j] = decode(w, staged(w, codes, scales, gg, lane, j), outer);
#pragma unroll
          for (int r = 0; r < RT; ++r) {
            uint2 xa[2], xb[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              if constexpr (RT == 1) {
                xa[q] = cur[0][q];
                xb[q] = cur[1][q];
              } else {
                xa[q] = v[r][0] ? __ldg(reinterpret_cast<const uint2*>(x[r][0] + 32 * g + 16 * q)) : zero;
                xb[q] = v[r][1] ? __ldg(reinterpret_cast<const uint2*>(x[r][1] + 32 * g + 16 * q)) : zero;
              }
            }
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
              for (int j = 0; j < NT; ++j)
                mma(acc[0][r][j], xa[q].x, xb[q].x, xa[q].y, xb[q].y, q ? ww[j].z : ww[j].x, q ? ww[j].w : ww[j].y);
          }
        }
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
      }
#endif
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if constexpr (NT == NTW)
          epilogue<3, 1, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
        else
          store<RT, NT>(acc, r, out, up, N, cb * 8 * NT + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1]);
      }
    }
  }
}

__device__ __forceinline__ void act(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                    __nv_bfloat16* __restrict__ out, int n, float gate_cap, float up_cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float raw = __bfloat162float(gate[i]);
  const float g = gate_cap * tanhf(raw / gate_cap);
  const float u = up_cap * tanhf(__bfloat162float(up[i]) / up_cap);
  // σ(raw) is its own FP32 rounding before the two left-to-right products (§6.4).
  const float sigmoid = 1.f / (1.f + expf(-raw));
  const float a = g * sigmoid * u;
  out[i] = __float2bfloat16_rn(a);
}

__device__ __forceinline__ void combine(const int32_t* __restrict__ pick, const float* __restrict__ wts,
                                        const __nv_bfloat16* __restrict__ ey, __nv_bfloat16* __restrict__ out,
                                        int rows, int hidden, int slots, int experts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * hidden) return;
  const int r = i / hidden, h = i - r * hidden;
  float total = 0.f;
  uint32_t seen = 0;
  for (int n = 0; n < slots; ++n) {
    int best = -1;
    int32_t id = 0;
    for (int s = 0; s < slots; ++s) {
      if (seen & (1u << s)) continue;
      const int32_t expert = pick[r * slots + s];
      if (expert < 0 || expert >= experts) continue;
      if (best < 0 || expert < id) {
        best = s;
        id = expert;
      }
    }
    if (best < 0) break;
    seen |= 1u << best;
    const int pair = r * slots + best;
    const float term = __fmul_rn(__ldg(wts + pair), __bfloat162float(ey[pair * hidden + h]));
    total = __fadd_rn(total, term);
  }
  out[i] = __float2bfloat16_rn(total);
}

// 1 warp (32 threads) x 2 cols = 64 cols/CTA, sorting active slots once/CTA with identical ascending-expert rounding.
__device__ __forceinline__ void combine_v2(const int32_t* __restrict__ pick, const float* __restrict__ wts,
                                           const __nv_bfloat16* __restrict__ ey, __nv_bfloat16* __restrict__ out,
                                           int rows, int hidden, int slots, int experts) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  __shared__ int order[32];
  __shared__ float wt[32];
  __shared__ int count;
  if (threadIdx.x == 0) {
    uint32_t seen = 0;
    int n_out = 0;
    for (int n = 0; n < slots; ++n) {
      int best = -1;
      int32_t id = 0;
      for (int s = 0; s < slots; ++s) {
        if (seen & (1u << s)) continue;
        const int32_t expert = pick[r * slots + s];
        if (expert < 0 || expert >= experts) continue;
        if (best < 0 || expert < id) {
          best = s;
          id = expert;
        }
      }
      if (best < 0) break;
      seen |= 1u << best;
      const int pair = r * slots + best;
      order[n_out] = pair;
      wt[n_out] = __ldg(wts + pair);
      ++n_out;
    }
    count = n_out;
  }
  __syncwarp();
  const int h0 = (blockIdx.y * 32 + threadIdx.x) * 2;
  if (h0 + 1 >= hidden) return;
  float total0 = 0.f, total1 = 0.f;
  const int n_active = count;
  for (int k = 0; k < n_active; ++k) {
    const size_t base = static_cast<size_t>(order[k]) * hidden + h0;
    const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ey + base));
    const float wk = wt[k];
    total0 = __fadd_rn(total0, __fmul_rn(wk, fv.x));
    total1 = __fadd_rn(total1, __fmul_rn(wk, fv.y));
  }
  *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r) * hidden + h0) =
      __floats2bfloat162_rn(total0, total1);
}

} // namespace ink2o

#include "modelopt_prompt.cuh"

// Pair indices are row * slots + slot. Items hold a physical expert ID, a global member offset and a count.
namespace ink2o {
constexpr int kPlanExperts = 512; // modelopt.zig's max_experts; run() refuses more
constexpr int kPlanBatch = 8;     // picks a lane loads before the warp walks them in pair order

// Each lane's expert in this pair (-1: none), the lanes sharing it, and the warp's count of earlier same-expert lanes.
struct Peer {
  int e;
  unsigned peers;
  int rank;
};

__device__ __forceinline__ Peer peer(int e, int experts) {
  const int lane = threadIdx.x;
  const int id = (e >= 0 && e < experts) ? e : -1;
  const unsigned peers = __match_any_sync(0xffffffffu, id);
  return {id, peers, __popc(peers & ((1u << lane) - 1u))};
}

// Walk pairs in ascending order 32 at a time; `scatter` writes members at at[e] + rank, else at[e] counts.
__device__ __forceinline__ void walk(const int32_t* pick, int pairs, int experts, int* at, int* members, bool scatter) {
  const int lane = threadIdx.x;
  for (int base = 0; base < pairs; base += 32 * kPlanBatch) {
    int e[kPlanBatch];
#pragma unroll
    for (int b = 0; b < kPlanBatch; ++b) {
      const int pair = base + 32 * b + lane;
      e[b] = pair < pairs ? __ldg(pick + pair) : -1;
    }
#pragma unroll
    for (int b = 0; b < kPlanBatch; ++b) {
      const Peer p = peer(e[b], experts);
      const int first = p.e >= 0 ? at[p.e] : 0;
      if (scatter && p.e >= 0) members[first + p.rank] = base + 32 * b + lane;
      __syncwarp();
      if (p.e >= 0 && p.rank == 0) at[p.e] = first + __popc(p.peers);
      __syncwarp();
    }
  }
}
} // namespace ink2o

// One warp: per-expert counts, an exclusive scan for member and item offsets, then each pair scattered in pair order.
extern "C" __global__ void __launch_bounds__(32) tf_ink2moe_plan(const int32_t* __restrict__ pick,
    int* __restrict__ items, int* __restrict__ members, int* __restrict__ item_count,
    int rows, int slots, int experts, int tile) {
  __shared__ int at[ink2o::kPlanExperts];
  if (blockIdx.x) return;
  const int lane = threadIdx.x;
  const int pairs = rows * slots;
  for (int e = lane; e < experts; e += 32) at[e] = 0;
  __syncwarp();
  ink2o::walk(pick, pairs, experts, at, members, false);
  int used = 0, made = 0;
  for (int e0 = 0; e0 < experts; e0 += 32) {
    const int e = e0 + lane;
    const int count = e < experts ? at[e] : 0;
    const int chunks = (count + tile - 1) / tile;
    int m = count, c = chunks;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int pm = __shfl_up_sync(0xffffffffu, m, d), pc = __shfl_up_sync(0xffffffffu, c, d);
      if (lane >= d) m += pm, c += pc;
    }
    const int first = used + m - count, item = made + c - chunks;
    for (int j = 0; j < chunks; ++j) {
      items[3 * (item + j)] = e;
      items[3 * (item + j) + 1] = first + j * tile;
      items[3 * (item + j) + 2] = min(count - j * tile, tile);
    }
    if (e < experts) at[e] = first;
    used += __shfl_sync(0xffffffffu, m, 31);
    made += __shfl_sync(0xffffffffu, c, 31);
  }
  __syncwarp();
  ink2o::walk(pick, pairs, experts, at, members, true);
  if (lane == 0) *item_count = made;
}

// Decode: `up` set means the gate and up projections at once over w13's rows in order (row_step 1).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
namespace ink2o_sm70 {

__device__ __forceinline__ __half2 e4m3_to_h2_2p7(uint8_t b) {
  const uint32_t hb = (((uint32_t)b & 0x80u) << 8) | (((uint32_t)b & 0x7Fu) << 7);
  const uint32_t pk = hb | (hb << 16);
  const uint32_t k2p15 = 0x78007800u;
  return __hmul2(*reinterpret_cast<const __half2*>(&pk), *reinterpret_cast<const __half2*>(&k2p15));
}

__device__ __forceinline__ __half2 e4m3_to_h2_2p0(uint8_t b) {
  const uint32_t hb = (((uint32_t)b & 0x80u) << 8) | (((uint32_t)b & 0x7Fu) << 7);
  const uint32_t pk = hb | (hb << 16);
  const uint32_t k2p8 = 0x5C005C00u;
  return __hmul2(*reinterpret_cast<const __half2*>(&pk), *reinterpret_cast<const __half2*>(&k2p8));
}

__device__ __forceinline__ void dequant8_fp4_contig(uint32_t q, __half2 sc2, __half2 (&out)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t b = (i == 0) ? q : (q >> (i * 8));
    const uint32_t t = (b & 0x0Fu) | ((b << 12) & 0x000F0000u);
    const uint32_t pk = ((t << 9) & 0x0E000E00u) | ((t << 12) & 0x80008000u);
    out[i] = __hmul2(*reinterpret_cast<const __half2*>(&pk), sc2);
  }
}

__device__ __forceinline__ float pow2_scale(float amax) {
  if (!(amax > 1e-12f)) return 1.0f;
  const uint32_t u = __float_as_uint(amax);
  uint32_t exp_u = ((u + 0x007FFFFFu) & 0x7F800000u);
  if (exp_u < 0x38800000u) exp_u = 0x38800000u;
  return __uint_as_float(exp_u);
}

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void write_out(__nv_bfloat16* out_bf, __nv_bfloat16* up_bf, int N, int pr, int out_col, float val) {
  const __nv_bfloat16 b = __float2bfloat16_rn(val);
  if (up_bf != nullptr) {
    if (out_col & 1) up_bf[(size_t)pr * (size_t)N + (out_col >> 1)] = b;
    else out_bf[(size_t)pr * (size_t)N + (out_col >> 1)] = b;
  } else {
    out_bf[(size_t)pr * (size_t)N + out_col] = b;
  }
}

} // namespace ink2o_sm70

extern "C" __global__ void __launch_bounds__(128, 8) tf_ink2moe_up(const __nv_bfloat16* __restrict__ X, int x_stride,
    int slots, ink2o::Weight w, int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, void* __restrict__ out, int N, int skip, void* __restrict__ up) {
  using namespace ink2o_sm70;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int units = __ldg(item_count) * NB;
  const int K = (int)w.K;
  const int K2 = K >> 1;
  const int K16 = K >> 4;
  __nv_bfloat16* out_bf = static_cast<__nv_bfloat16*>(out);
  __nv_bfloat16* up_bf = static_cast<__nv_bfloat16*>(up);

  // R6c: flatten union (sX and sC never overlap across __syncthreads!) -> 10,448 B SMEM -> 8 CTAs/SM (640 resident CTAs)!
  // Note: for K=2304 (K16=144), max sX2 index is (143>>5)*256 + (143&31) + 7*32 = 1263 -> needs 1280 half2/row!
  __shared__ union {
    __half2 sX2[2][1280]; // 10.0 KiB: bank-conflict-free scaled FP16x2 X for cnt <= 2 (K <= 2304)
    __half sX[16][256];   // 8.0 KiB: BK=256 FP16 X tile for cnt >= 3
    float sC[4][256];     // 4.0 KiB: 4-warp reduction buffer
  } sm;
  __shared__ float s_xsc[16];
  __shared__ float s_xinv[16];
  __shared__ int s_pr[16];
  __shared__ float s_max[4];

  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it);
    if (e == skip) continue;
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const float outer = ink2o::outer_of(w, e);

    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const int rem = min(16, cnt - r0);
      if (tid < rem) s_pr[tid] = __ldg(members + first + r0 + tid);
      __syncthreads();

      if (rem <= 2 && K <= 2304) {
        // Fast zero-SMEM-weight path for cnt <= 2 (~95% of decode items): single-read X + 4-op SIMD E4M3!
        for (int r = 0; r < rem; ++r) {
          const int pr = s_pr[r];
          const uint16_t* xrow = reinterpret_cast<const uint16_t*>(X + (size_t)(slots ? pr / slots : pr) * (size_t)x_stride);
          uint4 xbuf[3];
          float lmax = 0.0f;
          int bi = 0;
          for (int k = tid * 8; k < K; k += 1024, ++bi) {
            const uint4 ux = __ldg(reinterpret_cast<const uint4*>(xrow + k));
            xbuf[bi] = ux;
            const uint32_t uw[4] = {ux.x, ux.y, ux.z, ux.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              lmax = fmaxf(lmax, fabsf(__uint_as_float((uw[p] & 0xFFFFu) << 16)));
              lmax = fmaxf(lmax, fabsf(__uint_as_float(uw[p] & 0xFFFF0000u)));
            }
          }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
          if (lane == 0) s_max[warp] = lmax;
          __syncthreads();
          if (tid == 0) {
            const float am = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            const float sc = pow2_scale(am);
            s_xsc[r] = sc;
            s_xinv[r] = 1.0f / sc;
          }
          __syncthreads();
          const float xinv = s_xinv[r];
          bi = 0;
          for (int k = tid * 8; k < K; k += 1024, ++bi) {
            const uint4 ux = xbuf[bi];
            const uint32_t uw[4] = {ux.x, ux.y, ux.z, ux.w};
            const int s = k >> 4;
            const int base_idx = (s >> 5) * 256 + (s & 31);
            const int p0 = (k >> 1) & 7;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float f0 = __uint_as_float((uw[p] & 0xFFFFu) << 16) * xinv;
              const float f1 = __uint_as_float(uw[p] & 0xFFFF0000u) * xinv;
              sm.sX2[r][base_idx + (p0 + p) * 32] = __floats2half2_rn(f0, f1);
            }
          }
        }
        __syncthreads();

        const int n_base = cb * 32 + warp * 8;
        const float sc_out0 = (w.format == 0 ? outer * 128.0f : 1.0f) * s_xsc[0];
        const float sc_out1 = (rem > 1) ? ((w.format == 0 ? outer * 128.0f : 1.0f) * s_xsc[1]) : 0.0f;
        const int pr0 = s_pr[0];
        const int pr1 = (rem > 1) ? s_pr[1] : 0;

        if (w.format == 0) {
          // Volta sm_70 R6c: 2-row unrolled NVFP4 dot (2x HBM2 MLP, 2x fewer sX2 LDS, <=64 regs, 0 stack spills -> 8 CTAs/SM!)
          for (int rr = 0; rr < 8; rr += 2) {
            const int out_col0 = n_base + rr;
            const int out_col1 = n_base + rr + 1;
            const long long row0 = w.row0 + w.row_step * (long long)out_col0;
            const long long row1 = w.row0 + w.row_step * (long long)out_col1;
            const long long elem0 = ((long long)e * w.N + row0) * w.K;
            const long long elem1 = ((long long)e * w.N + row1) * w.K;
            const uint2* wptr0 = reinterpret_cast<const uint2*>(w.codes + (elem0 >> 1));
            const uint2* wptr1 = reinterpret_cast<const uint2*>(w.codes + (elem1 >> 1));
            const uint8_t* sptr0 = w.scales + (elem0 >> 4);
            const uint8_t* sptr1 = w.scales + (elem1 >> 4);
            float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
            for (int s = lane; s < K16; s += 32) {
              const uint2 qa = __ldcs(wptr0 + s);
              const uint2 qb = __ldcs(wptr1 + s);
              const __half2 sca = e4m3_to_h2_2p7(__ldg(sptr0 + s));
              const __half2 scb = e4m3_to_h2_2p7(__ldg(sptr1 + s));
              const int idx0 = (s >> 5) * 256 + lane;
              __half2 wa[4], wb[4];
              dequant8_fp4_contig(qa.x, sca, wa);
              dequant8_fp4_contig(qb.x, scb, wb);
              __half2 x0 = sm.sX2[0][idx0 + 0 * 32];
              __half2 h00 = __hmul2(wa[0], x0);
              __half2 h01 = __hmul2(wb[0], x0);
              __half2 h10 = __float2half2_rn(0.0f), h11 = __float2half2_rn(0.0f);
              if (rem > 1) {
                __half2 x1 = sm.sX2[1][idx0 + 0 * 32];
                h10 = __hmul2(wa[0], x1);
                h11 = __hmul2(wb[0], x1);
              }
#pragma unroll
              for (int p = 1; p < 4; ++p) {
                x0 = sm.sX2[0][idx0 + p * 32];
                h00 = __hfma2(wa[p], x0, h00);
                h01 = __hfma2(wb[p], x0, h01);
                if (rem > 1) {
                  __half2 x1 = sm.sX2[1][idx0 + p * 32];
                  h10 = __hfma2(wa[p], x1, h10);
                  h11 = __hfma2(wb[p], x1, h11);
                }
              }
              dequant8_fp4_contig(qa.y, sca, wa);
              dequant8_fp4_contig(qb.y, scb, wb);
#pragma unroll
              for (int p = 0; p < 4; ++p) {
                x0 = sm.sX2[0][idx0 + (p + 4) * 32];
                h00 = __hfma2(wa[p], x0, h00);
                h01 = __hfma2(wb[p], x0, h01);
                if (rem > 1) {
                  __half2 x1 = sm.sX2[1][idx0 + (p + 4) * 32];
                  h10 = __hfma2(wa[p], x1, h10);
                  h11 = __hfma2(wb[p], x1, h11);
                }
              }
              acc00 += __low2float(h00) + __high2float(h00);
              acc01 += __low2float(h01) + __high2float(h01);
              if (rem > 1) {
                acc10 += __low2float(h10) + __high2float(h10);
                acc11 += __low2float(h11) + __high2float(h11);
              }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
              acc00 += __shfl_xor_sync(0xffffffffu, acc00, o);
              acc01 += __shfl_xor_sync(0xffffffffu, acc01, o);
              if (rem > 1) {
                acc10 += __shfl_xor_sync(0xffffffffu, acc10, o);
                acc11 += __shfl_xor_sync(0xffffffffu, acc11, o);
              }
            }
            if (lane == 0) {
              write_out(out_bf, up_bf, N, pr0, out_col0, acc00 * sc_out0);
              write_out(out_bf, up_bf, N, pr0, out_col1, acc01 * sc_out0);
              if (rem > 1) {
                write_out(out_bf, up_bf, N, pr1, out_col0, acc10 * sc_out1);
                write_out(out_bf, up_bf, N, pr1, out_col1, acc11 * sc_out1);
              }
            }
          }
        } else {
          for (int rr = 0; rr < 8; ++rr) {
            const int out_col = n_base + rr;
            const long long row = w.row0 + w.row_step * (long long)out_col;
            const long long elem0 = ((long long)e * w.N + row) * w.K;
            float acc0 = 0.0f, acc1 = 0.0f;
            auto e4m3x2_2p0 = [](uint32_t b16) -> __half2 {
              const uint32_t t = (b16 & 0x00FFu) | ((b16 & 0xFF00u) << 8);
              const uint32_t pk = ((t & 0x00800080u) << 8) | ((t & 0x007F007Fu) << 7);
              const uint32_t k2p8 = 0x5C005C00u;
              return __hmul2(*reinterpret_cast<const __half2*>(&pk), *reinterpret_cast<const __half2*>(&k2p8));
            };
            const uint4* wptr = reinterpret_cast<const uint4*>(w.codes + elem0);
            const uint8_t* sptr = w.scales + (elem0 >> 5);
            for (int s = lane; s < K16; s += 32) {
              const uint4 q = __ldcs(wptr + s);
              const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
              const float esc = ink2o::e8m0(__ldg(sptr + (s >> 1)));
              const int idx0 = (s >> 5) * 256 + lane;
              __half2 h0 = __float2half2_rn(0.0f);
              __half2 h1 = __float2half2_rn(0.0f);
#pragma unroll
              for (int p = 0; p < 4; ++p) {
                const uint32_t w4 = qw[p];
                const __half2 a = e4m3x2_2p0(w4 & 0xFFFFu);
                const __half2 b = e4m3x2_2p0(w4 >> 16);
                h0 = __hfma2(a, sm.sX2[0][idx0 + (2 * p) * 32], h0);
                h0 = __hfma2(b, sm.sX2[0][idx0 + (2 * p + 1) * 32], h0);
                if (rem > 1) {
                  h1 = __hfma2(a, sm.sX2[1][idx0 + (2 * p) * 32], h1);
                  h1 = __hfma2(b, sm.sX2[1][idx0 + (2 * p + 1) * 32], h1);
                }
              }
              acc0 = __fmaf_rn(__low2float(h0) + __high2float(h0), esc, acc0);
              if (rem > 1) acc1 = __fmaf_rn(__low2float(h1) + __high2float(h1), esc, acc1);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
              acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
              if (rem > 1) acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
            }
            if (lane == 0) {
              write_out(out_bf, up_bf, N, pr0, out_col, acc0 * sc_out0);
              if (rem > 1) write_out(out_bf, up_bf, N, pr1, out_col, acc1 * sc_out1);
            }
          }
        }
        __syncthreads();
        continue;
      }

      // cnt >= 3 (3..16): WPT_K=4 native zero-shuffle HMMA.884 with BK=256 and 32B coalesced weight loads!
      for (int r = 0; r < rem; ++r) {
        const int pr = s_pr[r];
        const uint16_t* xrow = reinterpret_cast<const uint16_t*>(X + (size_t)(slots ? pr / slots : pr) * (size_t)x_stride);
        float lmax = 0.0f;
        for (int k = tid * 8; k < K; k += 1024) {
          const uint4 ux = __ldg(reinterpret_cast<const uint4*>(xrow + k));
          const uint32_t uw[4] = {ux.x, ux.y, ux.z, ux.w};
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            lmax = fmaxf(lmax, fabsf(__uint_as_float((uw[p] & 0xFFFFu) << 16)));
            lmax = fmaxf(lmax, fabsf(__uint_as_float(uw[p] & 0xFFFF0000u)));
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
        if (lane == 0) s_max[warp] = lmax;
        __syncthreads();
        if (tid == 0) {
          const float am = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
          const float sc = pow2_scale(am);
          s_xsc[r] = sc;
          s_xinv[r] = 1.0f / sc;
        }
        __syncthreads();
      }

      const int qp = (lane >> 2) & 3;
      const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
      const int col32 = qp * 8 + r8;
      const long long wrow_id = w.row0 + w.row_step * (long long)(cb * 32 + col32);
      const long long elem0 = ((long long)e * w.N + wrow_id) * w.K;
      const uint8_t* wcodes = w.codes + (w.format ? elem0 : (elem0 >> 1));
      const uint8_t* wscales = w.scales + (w.format ? (elem0 >> 5) : (elem0 >> 4));
      const int rgrp_n = (rem <= 8) ? 1 : 2;

      float acc[2][8];
#pragma unroll
      for (int rg = 0; rg < 2; ++rg)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[rg][i] = 0.0f;

      for (int k0 = 0; k0 < K; k0 += 256) {
        const int kn = min(256, K - k0);
        // Stage X[0..rem-1][k0..k0+kn-1] as scaled FP16 into sm.hm.sX
        for (int e_idx = tid; e_idx < rem * (kn >> 3); e_idx += 128) {
          const int rr = e_idx / (kn >> 3);
          const int kk = (e_idx % (kn >> 3)) * 8;
          const int pr = s_pr[rr];
          const uint16_t* xrow = reinterpret_cast<const uint16_t*>(X + (size_t)(slots ? pr / slots : pr) * (size_t)x_stride + k0 + kk);
          const uint4 ux = __ldg(reinterpret_cast<const uint4*>(xrow));
          const uint32_t uw[4] = {ux.x, ux.y, ux.z, ux.w};
          const float xinv = s_xinv[rr];
          __half2 ho[4];
#pragma unroll
          for (int p = 0; p < 4; ++p)
            ho[p] = __floats2half2_rn(__uint_as_float((uw[p] & 0xFFFFu) << 16) * xinv, __uint_as_float(uw[p] & 0xFFFF0000u) * xinv);
          *reinterpret_cast<uint4*>(&sm.sX[rr][kk]) = *reinterpret_cast<const uint4*>(ho);
        }
        __syncthreads();

        const int k_warp = warp * 64;
        if (k0 + k_warp < K) {
          const int sub_n = min(4, (K - (k0 + k_warp)) >> 4);
          if (w.format == 0) {
            const int g_base = (k0 + k_warp) >> 4;
            for (int sub = 0; sub < sub_n; ++sub) {
              const uint2 q = __ldcs(reinterpret_cast<const uint2*>(wcodes + (size_t)(g_base + sub) * 8u));
              const __half2 sc2 = e4m3_to_h2_2p7(__ldg(wscales + g_base + sub));
              __half2 bf[4];
              dequant8_fp4_contig(q.x, sc2, bf);
              const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
#pragma unroll
              for (int rg = 0; rg < 2; ++rg) {
                if (rg >= rgrp_n) break;
                const int rr = rg * 8 + r8;
                const uint4 a01 = (rr < rem) ? *reinterpret_cast<const uint4*>(&sm.sX[rr][k_warp + sub * 16]) : make_uint4(0u, 0u, 0u, 0u);
                mma884(acc[rg], a01.x, a01.y, B[0], B[1]);
                mma884(acc[rg], a01.z, a01.w, B[2], B[3]);
              }
              dequant8_fp4_contig(q.y, sc2, bf);
#pragma unroll
              for (int rg = 0; rg < 2; ++rg) {
                if (rg >= rgrp_n) break;
                const int rr = rg * 8 + r8;
                const uint4 a23 = (rr < rem) ? *reinterpret_cast<const uint4*>(&sm.sX[rr][k_warp + sub * 16 + 8]) : make_uint4(0u, 0u, 0u, 0u);
                mma884(acc[rg], a23.x, a23.y, B[0], B[1]);
                mma884(acc[rg], a23.z, a23.w, B[2], B[3]);
              }
            }
          } else {
            auto e4m3x2_h2 = [](uint32_t b16, uint32_t k_h2) -> __half2 {
              const uint32_t t = (b16 & 0x00FFu) | ((b16 & 0xFF00u) << 8);
              const uint32_t pk = ((t & 0x00800080u) << 8) | ((t & 0x007F007Fu) << 7);
              return __hmul2(*reinterpret_cast<const __half2*>(&pk), *reinterpret_cast<const __half2*>(&k_h2));
            };
            for (int sub = 0; sub < sub_n; ++sub) {
              const int gk = k0 + k_warp + sub * 16;
              const uint4 q = __ldg(reinterpret_cast<const uint4*>(wcodes + gk));
              const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
              const uint8_t eb = __ldg(wscales + (gk >> 5));
              __half2 bf[8];
              if (eb >= 112u && eb <= 134u) {
                const uint32_t k_h2 = ((uint32_t)(eb - 104u) << 10) * 0x00010001u;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                  const uint32_t w4 = qw[p];
                  bf[2 * p + 0] = e4m3x2_h2(w4 & 0xFFFFu, k_h2);
                  bf[2 * p + 1] = e4m3x2_h2(w4 >> 16, k_h2);
                }
              } else {
                const float esc = ink2o::e8m0(eb);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                  const uint32_t w4 = qw[p];
                  bf[2 * p + 0] = __floats2half2_rn(ink2o::e4m3(w4 & 0xFFu) * esc, ink2o::e4m3((w4 >> 8) & 0xFFu) * esc);
                  bf[2 * p + 1] = __floats2half2_rn(ink2o::e4m3((w4 >> 16) & 0xFFu) * esc, ink2o::e4m3(w4 >> 24) * esc);
                }
              }
              const uint32_t* B = reinterpret_cast<const uint32_t*>(bf);
#pragma unroll
              for (int rg = 0; rg < 2; ++rg) {
                if (rg >= rgrp_n) break;
                const int rr = rg * 8 + r8;
                const uint4* xp = reinterpret_cast<const uint4*>(&sm.sX[rr][k_warp + sub * 16]);
                const uint4 a01 = (rr < rem) ? xp[0] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 a23 = (rr < rem) ? xp[1] : make_uint4(0u, 0u, 0u, 0u);
                mma884(acc[rg], a01.x, a01.y, B[0], B[1]);
                mma884(acc[rg], a01.z, a01.w, B[2], B[3]);
                mma884(acc[rg], a23.x, a23.y, B[4], B[5]);
                mma884(acc[rg], a23.z, a23.w, B[6], B[7]);
              }
            }
          }
        }
        __syncthreads();
      }

      const float w_scale = (w.format == 0) ? (outer * 128.0f) : 1.0f;
      for (int rg = 0; rg < rgrp_n; ++rg) {
        const int r_cnt = min(8, rem - rg * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rloc = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          if (rloc < r_cnt) {
            const int c32 = qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            sm.sC[warp][rloc * 32 + c32] = acc[rg][i];
          }
        }
        __syncthreads();
        const int tot = r_cnt * 32;
        for (int idx = tid; idx < tot; idx += 128) {
          const int rloc = idx >> 5, c32 = idx & 31;
          const float sum = sm.sC[0][idx] + sm.sC[1][idx] + sm.sC[2][idx] + sm.sC[3][idx];
          const int rr = rg * 8 + rloc;
          write_out(out_bf, up_bf, N, s_pr[rr], cb * 32 + c32, sum * w_scale * s_xsc[rr]);
        }
        __syncthreads();
      }
    }
  }
}
#else
extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_up(const __nv_bfloat16* __restrict__ X, int x_stride,
    int slots, ink2o::Weight w, int KG, int NB, const int* __restrict__ items, const int* __restrict__ item_count,
    const int* __restrict__ members, void* __restrict__ out, int N, int skip, void* __restrict__ up) {
  ink2o::body<1, 4, ink2o::kDecodeTiles>(X, x_stride, slots, w, KG, NB, items, item_count, members, out, N, skip, up);
}
#endif
extern "C" __global__ void __launch_bounds__(128) tf_ink2moe_prompt_up(const __nv_bfloat16* __restrict__ X,
    int x_stride, int slots, ink2o::Weight w, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ item_count, const int* __restrict__ members, void* __restrict__ out, int N, int skip) {
  ink2o::body_prompt<8>(X, x_stride, slots, w, KG, NB, items, item_count, members, out, N, skip);
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_act(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* o, int n, float gc, float uc) {
  ink2o::act(g, u, o, n, gc, uc);
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2moe_combine(const int32_t* p, const float* w, const __nv_bfloat16* e,
    __nv_bfloat16* o, int rows, int hidden, int slots, int experts) {
  ink2o::combine(p, w, e, o, rows, hidden, slots, experts);
}
extern "C" __global__ void __launch_bounds__(32) tf_ink2moe_combine_v2(const int32_t* p, const float* w, const __nv_bfloat16* e,
    __nv_bfloat16* o, int rows, int hidden, int slots, int experts) {
  ink2o::combine_v2(p, w, e, o, rows, hidden, slots, experts);
}
