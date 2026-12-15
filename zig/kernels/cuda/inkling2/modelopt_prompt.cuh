// Mini routed experts on prompt chunks (included by modelopt.cu after body): staged inputs, branch-free decode.
#pragma once

namespace ink2o {

// A block's 4 warps share one item: its rows' inputs staged once a step; fragments, mma order, epilogue are body's.
constexpr int kXStages = 3;   // input steps in flight; kXStages - 1 <= a weight tile's steps
constexpr int kWRow = 80;     // a staged code row: 64 bytes + 16, distinct banks for the 8 rows a read touches

// Byte offset of input chunk c (16 bytes) of staged row lr: rows 2 and 3 of every 4 swap chunk pairs.
__device__ __forceinline__ int xslot(int lr, int c) { return lr * 64 + ((c ^ (((lr >> 1) & 1) << 1)) << 4); }

__device__ __forceinline__ void tile_codes(const Weight& w, long long e, int cb, int g0, int steps, int lane,
                                           uint8_t* dst) {
  const int bytes = steps * (w.format ? 32 : 16);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = lane + 32 * i, lr = q >> 2, chunk = q & 3;
    if (chunk * 16 >= bytes) continue;
    const long long row = w.row0 + w.row_step * (cb * COLS + lr);
    const long long z = (e * w.N + row) * w.K + 32LL * g0;
    tf_common::cp16(dst + lr * kWRow + chunk * 16, w.codes + (w.format ? z : z / 2) + chunk * 16);
  }
}

__device__ __forceinline__ uint2 tile_scales(const Weight& w, long long e, int cb, int g0, int steps, int lane) {
  const long long row = w.row0 + w.row_step * (cb * COLS + lane);
  const long long z = (e * w.N + row) * w.K + 32LL * g0;
  const int n = w.format ? steps : 2 * steps;
  const uint8_t* src = w.scales + z / w.G;
  if (((reinterpret_cast<uintptr_t>(src) | n) & 3) == 0)
  {
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
    return make_uint2(__ldg(s4), n > 4 ? __ldg(s4 + 1) : 0u);
  }
  return make_uint2(scale_word(src, n), n > 4 ? scale_word(src + 4, n - 4) : 0u);
}

__device__ __forceinline__ Raw staged_prompt(const Weight& w, const uint8_t* codes, const uint8_t* scales, int gg,
                                             int lane, int j) {
  const int lr = 8 * j + (lane >> 2), t = lane & 3;
  const uint8_t* c = codes + lr * kWRow;
  Raw r;
  if (w.format) {
    r.lo = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t);
    r.hi = *reinterpret_cast<const uint32_t*>(c + gg * 32 + 4 * t + 16);
    r.sc = scales[lr * 8 + gg] * 0x101u;
  } else {
    r.lo = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t);
    r.hi = *reinterpret_cast<const uint16_t*>(c + gg * 16 + 2 * t + 8);
    r.sc = scales[lr * 8 + 2 * gg] | (uint32_t)scales[lr * 8 + 2 * gg + 1] << 8;
  }
  return r;
}

// e2m1, e4m3 and decode without branches: the same values, for the prompt loop where branches cost most issue slots.
__device__ __forceinline__ float e2m1_p(uint32_t n) {
  const uint32_t e = (n >> 1) & 3, m = n & 1;
  const uint32_t v = e ? ((e + 126) << 23 | m << 22) : (m ? 0x3f000000u : 0u);
  return __uint_as_float((n & 8) << 28 | v);
}

__device__ __forceinline__ float e4m3_p(uint32_t n) {
  const uint32_t mag = n & 127;
  const uint32_t sub = __float_as_uint(__fmul_rn((float)(n & 7), 0.001953125f));
  uint32_t v = (mag >> 3) ? (mag << 20) + 0x3c000000u : sub;
  v = mag == 127 ? 0x7fc00000u : v;
  return __uint_as_float((n & 128) << 24 | v);
}

__device__ __forceinline__ uint4 decode_p(const Weight& w, const Raw& r, float outer) {
  float v[8];
  if (w.format) {
    const float s0 = e8m0(r.sc & 255), s1 = e8m0(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(e4m3_p((r.lo >> (8 * i)) & 255), s0);
      v[4 + i] = __fmul_rn(e4m3_p((r.hi >> (8 * i)) & 255), s1);
    }
  } else {
    const float s0 = e4m3_p(r.sc & 255), s1 = e4m3_p(r.sc >> 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __fmul_rn(__fmul_rn(e2m1_p((r.lo >> (4 * i)) & 15), s0), outer);
      v[4 + i] = __fmul_rn(__fmul_rn(e2m1_p((r.hi >> (4 * i)) & 15), s1), outer);
    }
  }
  uint4 o;
  o.x = pair(v[0], v[1]);
  o.y = pair(v[2], v[3]);
  o.z = pair(v[4], v[5]);
  o.w = pair(v[6], v[7]);
  return o;
}

// RT row tiles of 16 a pass: every row's mma chain and epilogue are the same at any RT; dead row tiles skip their mma.
template <int RT>
__device__ __forceinline__ void body_prompt(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, Weight w,
                                            int KG, int NB, const int* __restrict__ items,
                                            const int* __restrict__ item_count, const int* __restrict__ members,
                                            void* __restrict__ out, int N, int skip) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  // Volta sm_70 high-occupancy persistent-acc HMMA.884 prompt MoE:
  // block=128 (4 warps = 2x2 over 32x128 sub-tiles, 4 passes of 32 rows = 128 rows/item), 12.5 KiB SMEM -> 4+ CTAs/SM!
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int wr = warp >> 1, wc = warp & 1; // wr in {0,1} (16 rows/warp), wc in {0,1} (64 cols/warp)
  const int nb4 = (NB + 3) / 4, units = __ldg(item_count) * nb4;
  const int K = (int)w.K;
  __nv_bfloat16* out_bf = static_cast<__nv_bfloat16*>(out);
  __shared__ __align__(16) __half sX[32][40];   //  2.50 KiB (32 rows x 32 K + 8 pad = 80 B/row, 16B aligned!)
  __shared__ __align__(16) __half sW[128][40];  // 10.00 KiB (128 cols x 32 K + 8 pad = 80 B/row, 16B aligned!)
  __shared__ int s_pr[32];
  auto e4m3_2p7 = [](uint8_t b) -> __half2 {
    const uint32_t hb = (((uint32_t)b & 0x80u) << 8) | (((uint32_t)b & 0x7Fu) << 7);
    const uint32_t pk = hb | (hb << 16);
    const uint32_t k2p15 = 0x78007800u;
    return __hmul2(*reinterpret_cast<const __half2*>(&pk), *reinterpret_cast<const __half2*>(&k2p15));
  };
  auto deq8 = [](uint32_t q, __half2 sc2, __half2 (&o)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t b = (i == 0) ? q : (q >> (i * 8));
      const uint32_t t = (b & 0x0Fu) | ((b << 12) & 0x000F0000u);
      const uint32_t pk = ((t << 9) & 0x0E000E00u) | ((t << 12) & 0x80008000u);
      o[i] = __hmul2(*reinterpret_cast<const __half2*>(&pk), sc2);
    }
  };
  auto mma884 = [](float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  };

  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / nb4, cb4 = (unit - it * nb4) * 4;
    const int e = __ldg(items + 3 * it);
    if (e == skip) continue;
    const int first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    const float outer = outer_of(w, e);
    const int col_base = cb4 * 32;
    const int col_lim = min(128, N - col_base);
    const float w_scale = (w.format == 0) ? (outer * 128.0f) : 1.0f;

    for (int r0 = 0; r0 < cnt; r0 += 32) {
      const int r_cnt = min(32, cnt - r0);
      if (tid < r_cnt) s_pr[tid] = __ldg(members + first + r0 + tid);
      __syncthreads();

      float acc[2][2][8]; // 2 M-tiles (16 rows) x 2 N-tiles (64 cols) = 32 regs/thread!
#pragma unroll
      for (int rm = 0; rm < 2; ++rm)
#pragma unroll
        for (int cn = 0; cn < 2; ++cn)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[rm][cn][i] = 0.0f;

      for (int g = 0; g < KG; ++g) {
        // Stage sX[32][32] BF16 -> FP16 (128 threads = 32 rows x 4 uint4s = 1 load/thread!)
        {
          const int rr = tid >> 2, kk = (tid & 3) * 8;
          if (rr < r_cnt) {
            const int pr = s_pr[rr];
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(X + (size_t)(slots ? pr / slots : pr) * (size_t)x_stride + (size_t)g * 32u + kk);
            const uint4 ux = __ldg(reinterpret_cast<const uint4*>(xp));
            const uint32_t uw[4] = {ux.x, ux.y, ux.z, ux.w};
            __half2 ho[4];
#pragma unroll
            for (int p = 0; p < 4; ++p)
              ho[p] = __floats2half2_rn(__uint_as_float((uw[p] & 0xFFFFu) << 16), __uint_as_float(uw[p] & 0xFFFF0000u));
            *reinterpret_cast<uint4*>(&sX[rr][kk]) = *reinterpret_cast<const uint4*>(ho);
          } else {
            *reinterpret_cast<uint4*>(&sX[rr][kk]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        // Stage sW[128][32] dequantized FP16 (1 thread per output row: 16B NVFP4 or 32B MXFP8 -> 32 FP16s!)
        {
          const int c_loc = tid;
          if (c_loc < col_lim) {
            const long long wrow = w.row0 + w.row_step * (long long)(col_base + c_loc);
            const long long elem0 = ((long long)e * w.N + wrow) * w.K + 32LL * g;
            if (w.format == 0) {
              const uint4 q = __ldcs(reinterpret_cast<const uint4*>(w.codes + (elem0 >> 1)));
              const uint8_t s0 = __ldg(w.scales + (elem0 >> 4));
              const uint8_t s1 = __ldg(w.scales + (elem0 >> 4) + 1);
              const __half2 sc0 = e4m3_2p7(s0), sc1 = e4m3_2p7(s1);
              __half2 h0[4], h1[4], h2[4], h3[4];
              deq8(q.x, sc0, h0); deq8(q.y, sc0, h1);
              deq8(q.z, sc1, h2); deq8(q.w, sc1, h3);
              *reinterpret_cast<uint4*>(&sW[c_loc][0])  = *reinterpret_cast<const uint4*>(h0);
              *reinterpret_cast<uint4*>(&sW[c_loc][8])  = *reinterpret_cast<const uint4*>(h1);
              *reinterpret_cast<uint4*>(&sW[c_loc][16]) = *reinterpret_cast<const uint4*>(h2);
              *reinterpret_cast<uint4*>(&sW[c_loc][24]) = *reinterpret_cast<const uint4*>(h3);
            } else {
              const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(w.codes + elem0));
              const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(w.codes + elem0 + 16));
              const uint8_t eb = __ldg(w.scales + (elem0 >> 5));
              const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
              __half2 ho[16];
              if (eb >= 112u && eb <= 134u) {
                const uint32_t k_h2 = ((uint32_t)(eb - 104u) << 10) * 0x00010001u;
                const __half2 hk = *reinterpret_cast<const __half2*>(&k_h2);
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                  const uint32_t w4 = qw[p];
                  const uint32_t t0 = (w4 & 0x00FFu) | ((w4 & 0xFF00u) << 8);
                  const uint32_t pk0 = ((t0 & 0x00800080u) << 8) | ((t0 & 0x007F007Fu) << 7);
                  const uint32_t t1 = ((w4 >> 16) & 0x00FFu) | ((w4 & 0xFF000000u) >> 8);
                  const uint32_t pk1 = ((t1 & 0x00800080u) << 8) | ((t1 & 0x007F007Fu) << 7);
                  ho[2 * p + 0] = __hmul2(*reinterpret_cast<const __half2*>(&pk0), hk);
                  ho[2 * p + 1] = __hmul2(*reinterpret_cast<const __half2*>(&pk1), hk);
                }
              } else {
                const float esc = e8m0(eb);
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                  const uint32_t w4 = qw[p];
                  ho[2 * p + 0] = __floats2half2_rn(e4m3(w4 & 0xFFu) * esc, e4m3((w4 >> 8) & 0xFFu) * esc);
                  ho[2 * p + 1] = __floats2half2_rn(e4m3((w4 >> 16) & 0xFFu) * esc, e4m3(w4 >> 24) * esc);
                }
              }
              *reinterpret_cast<uint4*>(&sW[c_loc][0])  = *reinterpret_cast<const uint4*>(ho + 0);
              *reinterpret_cast<uint4*>(&sW[c_loc][8])  = *reinterpret_cast<const uint4*>(ho + 4);
              *reinterpret_cast<uint4*>(&sW[c_loc][16]) = *reinterpret_cast<const uint4*>(ho + 8);
              *reinterpret_cast<uint4*>(&sW[c_loc][24]) = *reinterpret_cast<const uint4*>(ho + 12);
            }
          } else {
            *reinterpret_cast<uint4*>(&sW[c_loc][0])  = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[c_loc][8])  = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[c_loc][16]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sW[c_loc][24]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncthreads();

        // Compute 16x64 per warp over K=32 via 8x4 = 32 HMMA.884 ops (ZERO shuffles!)
#pragma unroll
        for (int k4 = 0; k4 < 32; k4 += 4) {
          uint2 a0 = *reinterpret_cast<const uint2*>(&sX[wr * 16 + 0 + r8][k4]);
          uint2 a1 = *reinterpret_cast<const uint2*>(&sX[wr * 16 + 8 + r8][k4]);
          uint2 b0 = *reinterpret_cast<const uint2*>(&sW[wc * 64 + 0  + qp * 8 + r8][k4]);
          uint2 b1 = *reinterpret_cast<const uint2*>(&sW[wc * 64 + 32 + qp * 8 + r8][k4]);
          mma884(acc[0][0], a0.x, a0.y, b0.x, b0.y);
          mma884(acc[0][1], a0.x, a0.y, b1.x, b1.y);
          mma884(acc[1][0], a1.x, a1.y, b0.x, b0.y);
          mma884(acc[1][1], a1.x, a1.y, b1.x, b1.y);
        }
        __syncthreads();
      }

      // Epilogue: write directly to out_bf[s_pr[rr] * N + col]
#pragma unroll
      for (int rm = 0; rm < 2; ++rm) {
#pragma unroll
        for (int cn = 0; cn < 2; ++cn) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int rloc = wr * 16 + rm * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int cloc = wc * 64 + cn * 32 + qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            if (rloc < r_cnt && cloc < col_lim) {
              out_bf[(size_t)s_pr[rloc] * (size_t)N + (size_t)(col_base + cloc)] = __float2bfloat16_rn(acc[rm][cn][i] * w_scale);
            }
          }
        }
      }
      __syncthreads();
    }
  }
  return;
#else
  constexpr int SI = RT / 2;  // 16-byte input chunks a thread stages a step
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, t = lane & 3;
  const int nb4 = (NB + 3) / 4, units = __ldg(item_count) * nb4;
  const int tw = w.format ? 2 : 4;  // steps a weight tile
  const bool a16 = ((reinterpret_cast<uintptr_t>(X) | (uintptr_t)x_stride * 2) & 15) == 0;
  __shared__ __align__(16) uint8_t xs[kXStages][16 * RT * 64];
  __shared__ __align__(16) uint8_t wc[4][2][32 * kWRow];
  __shared__ __align__(16) uint8_t wsc[4][2][32 * 8];
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / nb4, cb = 4 * (unit - it * nb4) + warp;
    const bool live = cb < NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const float outer = outer_of(w, e);
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      const __nv_bfloat16* src[SI];
      bool rd[SI];
#pragma unroll
      for (int i = 0; i < SI; ++i) {
        const int idx = r0 + ((tid + 128 * i) >> 2);
        rd[i] = idx < cnt;
        const int pr = rd[i] ? __ldg(members + first + idx) : 0;
        src[i] = rd[i] ? X + (size_t)(slots ? pr / slots : pr) * x_stride + 8 * (tid & 3) : X;
      }
      auto stage = [&](int g) {
#pragma unroll
        for (int i = 0; i < SI; ++i) {
          const int lr = (tid + 128 * i) >> 2;
          uint8_t* d = &xs[g % kXStages][xslot(lr, tid & 3)];
          const __nv_bfloat16* p = src[i] + (rd[i] ? 32 * g : 0);
          if (a16) {
            tf_common::cp16z(d, p, rd[i]);
          } else {
            tf_common::cp8z(d, p, rd[i]);  // rows not 16-byte aligned stage in two halves
            tf_common::cp8z(d + 8, p + (rd[i] ? 4 : 0), rd[i]);
          }
        }
      };
      bool v[RT][2];
      int pr[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
        }
      float acc[1][RT][NTW][4];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[0][r][j][0] = acc[0][r][j][1] = acc[0][r][j][2] = acc[0][r][j][3] = 0.f;
      uint2 sc = live ? tile_scales(w, e, cb, 0, KG < tw ? KG : tw, lane) : make_uint2(0u, 0u);
      if (live) tile_codes(w, e, cb, 0, KG < tw ? KG : tw, lane, wc[warp][0]);
#pragma unroll
      for (int s = 0; s < kXStages - 1; ++s) {
        if (s < KG) stage(s);
        tf_common::cp_commit();
      }
      for (int g = 0; g < KG; ++g) {
        const int tile = g / tw, gg = g - tile * tw;
        tf_common::cp_wait<kXStages - 2>();
        __syncthreads();
        if (g + kXStages - 1 < KG) stage(g + kXStages - 1);
        if (live && gg == 0) {
          const int g1 = g + tw;
          if (g1 < KG) tile_codes(w, e, cb, g1, KG - g1 < tw ? KG - g1 : tw, lane, wc[warp][(tile + 1) & 1]);
          reinterpret_cast<uint2*>(wsc[warp][tile & 1])[lane] = sc;
          if (g1 < KG) sc = tile_scales(w, e, cb, g1, KG - g1 < tw ? KG - g1 : tw, lane);
          __syncwarp();
        }
        tf_common::cp_commit();
        if (!live) continue;
        const uint8_t* xb0 = xs[g % kXStages];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        qmm_frag::Sm70B wb0[NTW], wb1[NTW];
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const uint4 ww = decode_h2_sm70(w, staged_prompt(w, wc[warp][tile & 1], wsc[warp][tile & 1], gg, lane, j), outer);
          wb0[j] = qmm_frag::sm70_prep_b<false>(ww.x, ww.y);
          wb1[j] = qmm_frag::sm70_prep_b<false>(ww.z, ww.w);
        }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          if (RT > 4 && r0 + 16 * r >= cnt) continue;
          uint2 xa[2], xb[2];
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int c = (t >> 1) + 2 * q, o = 8 * (t & 1);
            xa[q] = *reinterpret_cast<const uint2*>(xb0 + xslot(16 * r + gq, c) + o);
            xb[q] = *reinterpret_cast<const uint2*>(xb0 + xslot(16 * r + gq + 8, c) + o);
          }
          if (r0 + 16 * r + 8 < cnt) {
            const qmm_frag::Sm70A pa0 = qmm_frag::sm70_prep_a<true, true>(xa[0].x, xb[0].x, xa[0].y, xb[0].y);
            const qmm_frag::Sm70A pa1 = qmm_frag::sm70_prep_a<true, true>(xa[1].x, xb[1].x, xa[1].y, xb[1].y);
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              qmm_frag::sm70_mma_pair_prepped<true, true>(acc[0][r][j], pa0, wb0[j], pa1, wb1[j]);
          } else {
            const qmm_frag::Sm70A pa0 = qmm_frag::sm70_prep_a<true, false>(xa[0].x, 0u, xa[0].y, 0u);
            const qmm_frag::Sm70A pa1 = qmm_frag::sm70_prep_a<true, false>(xa[1].x, 0u, xa[1].y, 0u);
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              qmm_frag::sm70_mma_pair_prepped<true, false>(acc[0][r][j], pa0, wb0[j], pa1, wb1[j]);
          }
        }
#else
        uint4 ww[NTW];
#pragma unroll
        for (int j = 0; j < NTW; ++j)
          ww[j] = decode_p(w, staged_prompt(w, wc[warp][tile & 1], wsc[warp][tile & 1], gg, lane, j), outer);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          if (RT > 4 && r0 + 16 * r >= cnt) continue;
          uint2 xa[2], xb[2];
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int c = (t >> 1) + 2 * q, o = 8 * (t & 1);
            xa[q] = *reinterpret_cast<const uint2*>(xb0 + xslot(16 * r + gq, c) + o);
            xb[q] = *reinterpret_cast<const uint2*>(xb0 + xslot(16 * r + gq + 8, c) + o);
          }
#pragma unroll
          for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              mma(acc[0][r][j], xa[q].x, xb[q].x, xa[q].y, xb[q].y, q ? ww[j].z : ww[j].x, q ? ww[j].w : ww[j].y);
        }
#endif
      }
      tf_common::cp_wait<0>();
      __syncthreads();
      if (live)
#pragma unroll
        for (int r = 0; r < RT; ++r)
          epilogue<3, 1, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
    }
  }
#endif
}

} // namespace ink2o
