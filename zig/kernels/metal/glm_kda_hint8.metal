// Fused KDA split-head (`glm_kda_parts_hint8`) & window (`glm_kda_window_hint8`) for HINT8_G128 f_b/g_b.
// Computes in-threadgroup FWHT128 on K=128 FA/GA inputs (using SplitMix64 signs passed in FBB),
// eliminating 144 separate dispatches/step and restoring 128-TG 80-core split-head occupancy.

inline void hint_kda_fwht128_sg(const device bfloat16_t* src, const device int8_t* signs,
                                threadgroup float* dst, uint lane) {
  const uint base = lane * 4u;
  float v0 = float(src[base + 0u]) * float(signs[base + 0u]);
  float v1 = float(src[base + 1u]) * float(signs[base + 1u]);
  float v2 = float(src[base + 2u]) * float(signs[base + 2u]);
  float v3 = float(src[base + 3u]) * float(signs[base + 3u]);

  float a0 = v0 + v1, a1 = v0 - v1;
  float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2; v1 = a1 + a3;
  v2 = a0 - a2; v3 = a1 - a3;

  #pragma clang loop unroll(full)
  for (uint off = 1u; off < 32u; off <<= 1u) {
    const float o0 = simd_shuffle_xor(v0, off);
    const float o1 = simd_shuffle_xor(v1, off);
    const float o2 = simd_shuffle_xor(v2, off);
    const float o3 = simd_shuffle_xor(v3, off);
    const bool hi = (lane & off) != 0u;
    v0 = hi ? (o0 - v0) : (v0 + o0);
    v1 = hi ? (o1 - v1) : (v1 + o1);
    v2 = hi ? (o2 - v2) : (v2 + o2);
    v3 = hi ? (o3 - v3) : (v3 + o3);
  }

  constexpr float inv_sqrt128 = 0.08838834764831845f;
  dst[base + 0u] = v0 * inv_sqrt128;
  dst[base + 1u] = v1 * inv_sqrt128;
  dst[base + 2u] = v2 * inv_sqrt128;
  dst[base + 3u] = v3 * inv_sqrt128;
}

template <int H, int D, int TAPS, int TY, int RB, int G>
[[max_total_threads_per_threadgroup(32 * TY)]]
[[kernel]] void glm_kda_parts_hint8_t(
    const device bfloat16_t* P [[buffer(0)]], const constant int* P_shape [[buffer(1)]],
    const device bfloat16_t* CS [[buffer(2)]], const device float* CW [[buffer(3)]],
    const device int8_t* FBW [[buffer(4)]], const device half* FBS [[buffer(5)]],
    const device int8_t* SIGNS [[buffer(6)]], const device int8_t* GBW [[buffer(7)]],
    const device half* GBS [[buffer(8)]], const device int8_t* GBB_UNUSED [[buffer(9)]],
    const device float* A [[buffer(10)]], const device float* DTB [[buffer(11)]],
    const device float* ST [[buffer(12)]], device bfloat16_t* GATE [[buffer(13)]],
    const constant float* LB [[buffer(14)]], device bfloat16_t* Y [[buffer(16)]],
    device float* ST_OUT [[buffer(17)]], device bfloat16_t* CS_OUT [[buffer(18)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],
    uint3 tpos [[thread_position_in_threadgroup]], uint3 tgpos [[threadgroup_position_in_grid]]) {
  (void)GBB_UNUSED;
  const uint h = tgpos.z;
  const uint part = tgpos.y;
  const uint lane = tpos.x;
  const uint ty = tpos.y;
  constexpr int NT = 32 * TY;
  constexpr int DV = D / G;
  constexpr int NDK = D / 32;
  constexpr int NDV = DV / TY;
  constexpr int RBLK = D / 128;
  constexpr int REXTRA = D - RBLK * 128;
  constexpr uint W = (uint)(H * D);
  constexpr uint C3 = 3u * W;
  constexpr uint FA = C3;
  constexpr uint GA = C3 + (uint)D;
  constexpr uint BO = C3 + 2u * (uint)D;
  const uint dv0 = part * (uint)DV;
  const int R = int(P_shape[0]);
  const uint PS = (uint)P_shape[1];

  threadgroup bfloat wq[RB][D];
  threadgroup bfloat wk[RB][D];
  threadgroup bfloat wv[RB][DV];
  threadgroup float wg[RB][D];
  threadgroup float xfa[RB][D];
  threadgroup float xga[RB][D];
  threadgroup float wbeta[RB], wrq[RB], wrk[RB];

  device const float* si = ST + (size_t)h * D * D;
  float st[NDV][NDK];
  for (int j = 0; j < NDV; ++j) {
    const uint dv = dv0 + ty + (uint)TY * (uint)j;
    for (int i = 0; i < NDK; ++i) st[j][i] = si[(size_t)dv * D + NDK * lane + i];
  }
  constexpr uint CSN = 3u * (uint)D * (uint)(TAPS - 1);
  for (uint idx = part * CSN / G + tid; idx < (part + 1u) * CSN / G; idx += NT) {
    const uint m = idx / (3u * (uint)D);
    const uint rem = idx - m * 3u * (uint)D;
    const uint pp = rem / (uint)D;
    const uint d = rem - pp * (uint)D;
    const uint c = pp * W + h * (uint)D + d;
    const int e = R + int(m);
    CS_OUT[(size_t)m * C3 + c] = e < TAPS - 1 ? CS[(size_t)e * C3 + c] : P[(size_t)(e - (TAPS - 1)) * PS + c];
  }
  const float a_h = A[h];
  const float lb = LB[0];

  for (int r0 = 0; r0 < R; r0 += RB) {
    const int n = min(RB, R - r0);
    if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel in-register FWHT128 on all n rows of FA (sgi < n) and GA (n <= sgi < 2*n)
    if (sgi < (uint)n) {
      hint_kda_fwht128_sg(P + (size_t)(r0 + (int)sgi) * PS + FA, SIGNS, xfa[sgi], lane);
    } else if (sgi < 2u * (uint)n) {
      const uint rl = sgi - (uint)n;
      hint_kda_fwht128_sg(P + (size_t)(r0 + (int)rl) * PS + GA, SIGNS, xga[rl], lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    { // HINT8_G128 f_b (all D) and g_b (this part's DV): 1 quad per output (32 weights/lane)
      constexpr uint PO = (uint)(D + DV);
      const uint q_id = tid / 4u, qlid = tid % 4u;
      for (uint t = q_id; t < PO * (uint)n; t += (uint)(NT / 4)) {
        const uint rl = t / PO;
        const uint tt = t - rl * PO;
        const uint proj = tt < (uint)D ? 0u : 1u;
        const uint d = proj == 0u ? tt : dv0 + tt - (uint)D;
        const uint row = h * (uint)D + d;
        const device int8_t* wp = ((proj == 0u) ? FBW : GBW) + (size_t)row * (uint)D + qlid * 32u;
        const float sc = float((proj == 0u) ? FBS[row] : GBS[row]);
        const threadgroup float* xp = (proj == 0u ? xfa[rl] : xga[rl]) + qlid * 32u;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 32; i += 4) {
          acc += dot(*(const threadgroup float4*)(xp + i), float4(*(const device char4*)(wp + i)));
        }
        const float v = quad_sum(acc * sc);
        if (qlid == 0u) {
          if (proj == 0u) {
            const float sa = float(bfloat(v));
            const float av = float(bfloat(sa)) + DTB[h * (uint)D + d];
            wg[rl][d] = metal::precise::exp(lb * mlx_sigmoid_precise<float>(a_h * av));
          } else {
            GATE[(size_t)(r0 + (int)rl) * W + h * (uint)D + d] = bfloat(v);
          }
        }
      }
    }

    constexpr uint CO = 2u * (uint)D + (uint)DV;
    for (uint idx = tid; idx < CO * (uint)n; idx += NT) {
      const uint rl = idx / CO;
      const uint rem = idx - rl * CO;
      const uint pp = rem < 2u * (uint)D ? rem / (uint)D : 2u;
      const uint d = pp < 2u ? rem - pp * (uint)D : dv0 + rem - 2u * (uint)D;
      const uint c = pp * W + h * (uint)D + d;
      const int r = r0 + (int)rl;
      float acc = 0.0f;
      for (int j = 0; j < TAPS; ++j) {
        const int e = r + j;
        const bfloat xv = e < TAPS - 1 ? CS[(size_t)e * C3 + c] : P[(size_t)(e - (TAPS - 1)) * PS + c];
        const float term = float(xv) * CW[(size_t)j * C3 + c];
        acc = j == 0 ? term : acc + term;
      }
      const bfloat xb = bfloat(acc);
      const bfloat sl = xb * mlx_sigmoid_precise<bfloat>(xb);
      if (pp == 0u) wq[rl][d] = sl;
      else if (pp == 1u) wk[rl][d] = sl;
      else wv[rl][d - dv0] = sl;
    }
    if (tid < (uint)n) wbeta[tid] = float(mlx_sigmoid_precise<bfloat>(P[(size_t)(r0 + (int)tid) * PS + BO + h]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rl = sgi; rl < (uint)n; rl += (uint)TY) {
      float pq = 0.0f, pk = 0.0f;
      for (int blk = 0; blk < RBLK; ++blk) {
        const uint base = (uint)(blk * 128) + 4u * lane;
        for (int i = 0; i < 4; ++i) { pq = sq_acc(pq, float(wq[rl][base + i])); pk = sq_acc(pk, float(wk[rl][base + i])); }
      }
      for (int i = 0; 4u * lane + (uint)i < (uint)REXTRA && i < 4; ++i) {
        const uint at = (uint)(RBLK * 128) + 4u * lane + (uint)i;
        pq = sq_acc(pq, float(wq[rl][at])); pk = sq_acc(pk, float(wk[rl][at]));
      }
      pq = simd_sum(pq);
      pk = simd_sum(pk);
      if (lane == 0u) {
        wrq[rl] = metal::precise::rsqrt(pq + 1.0e-6f);
        wrk[rl] = metal::precise::rsqrt(pk + 1.0e-6f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const float qscale = metal::precise::rsqrt(float(D));
      for (uint idx = tid; idx < (uint)D * (uint)n; idx += NT) {
        const uint rl = idx / (uint)D, d = idx - rl * (uint)D;
        wq[rl][d] = bfloat((float(wq[rl][d]) * wrq[rl]) * qscale);
        wk[rl][d] = bfloat(float(wk[rl][d]) * wrk[rl]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int rl = 0; rl < n; ++rl) {
      const float beta = wbeta[rl];
      for (int j = 0; j < NDV; ++j) {
        const uint dl = ty + (uint)TY * (uint)j;
        float kv = 0.0f;
        for (int i = 0; i < NDK; ++i) {
          const uint s = NDK * lane + i;
          st[j][i] = st[j][i] * wg[rl][s];
          kv += st[j][i] * float(wk[rl][s]);
        }
        kv = simd_sum(kv);
        const float delta = (float(wv[rl][dl]) - kv) * beta;
        float o = 0.0f;
        for (int i = 0; i < NDK; ++i) {
          const uint s = NDK * lane + i;
          st[j][i] = st[j][i] + float(wk[rl][s]) * delta;
          o += st[j][i] * float(wq[rl][s]);
        }
        o = simd_sum(o);
        if (lane == 0u) Y[(size_t)(r0 + rl) * W + h * (uint)D + dv0 + dl] = bfloat(o);
      }
    }
  }
  device float* so = ST_OUT + (size_t)h * D * D;
  for (int j = 0; j < NDV; ++j) {
    const uint dv = dv0 + ty + (uint)TY * (uint)j;
    for (int i = 0; i < NDK; ++i) so[(size_t)dv * D + NDK * lane + i] = st[j][i];
  }
}

template <int H, int D, int TAPS, int TY, int RB>
[[max_total_threads_per_threadgroup(1024)]]
[[kernel]] void glm_kda_window_hint8_t(
    const device bfloat16_t* P [[buffer(0)]], const constant int* P_shape [[buffer(1)]],
    const device bfloat16_t* CS [[buffer(2)]], const device float* CW [[buffer(3)]],
    const device int8_t* FBW [[buffer(4)]], const device half* FBS [[buffer(5)]],
    const device int8_t* SIGNS [[buffer(6)]], const device int8_t* GBW [[buffer(7)]],
    const device half* GBS [[buffer(8)]], const device int8_t* GBB_UNUSED [[buffer(9)]],
    const device float* A [[buffer(10)]], const device float* DTB [[buffer(11)]],
    const device float* ST [[buffer(12)]], const device float* ONW [[buffer(13)]],
    const constant float* LB [[buffer(14)]], const constant float* EPS [[buffer(15)]],
    device bfloat16_t* Y [[buffer(16)]], device float* ST_OUT [[buffer(17)]],
    device bfloat16_t* CS_OUT [[buffer(18)]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]], uint3 tpos [[thread_position_in_threadgroup]],
    uint3 tgpos [[threadgroup_position_in_grid]]) {
  (void)GBB_UNUSED;
  const uint h = tgpos.z;
  const uint lane = tpos.x;
  const uint ty = tpos.y;
  constexpr int NT = 32 * TY;
  constexpr int NDK = D / 32;
  constexpr int NDV = D / TY;
  constexpr int RBLK = D / 128;
  constexpr int REXTRA = D - RBLK * 128;
  constexpr uint W = (uint)(H * D);
  constexpr uint C3 = 3u * W;
  constexpr uint FA = C3;
  constexpr uint GA = C3 + (uint)D;
  constexpr uint BO = C3 + 2u * (uint)D;
  const int R = int(P_shape[0]);
  const uint PS = (uint)P_shape[1];

  threadgroup bfloat wq[RB][D];
  threadgroup bfloat wk[RB][D];
  threadgroup bfloat wv[RB][D];
  threadgroup bfloat wgate[RB][D];
  threadgroup bfloat wy[RB][D];
  threadgroup float wg[RB][D];
  threadgroup float xfa[RB][D];
  threadgroup float xga[RB][D];
  threadgroup float wbeta[RB], wrq[RB], wrk[RB], wrn[RB];

  device const float* si = ST + (size_t)h * D * D;
  float st[NDV][NDK];
  for (int j = 0; j < NDV; ++j) {
    uint dv = ty + (uint)TY * (uint)j;
    for (int i = 0; i < NDK; ++i) st[j][i] = si[(size_t)dv * D + NDK * lane + i];
  }
  const float a_h = A[h];
  const float lb = LB[0];
  const float eps = EPS[0];

  for (int r0 = 0; r0 < R; r0 += RB) {
    const int n = min(RB, R - r0);
    if (sgi < (uint)n) {
      hint_kda_fwht128_sg(P + (size_t)(r0 + (int)sgi) * PS + FA, SIGNS, xfa[sgi], lane);
    } else if (sgi < 2u * (uint)n) {
      const uint rl = sgi - (uint)n;
      hint_kda_fwht128_sg(P + (size_t)(r0 + (int)rl) * PS + GA, SIGNS, xga[rl], lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      const uint q_id = tid / 4u, qlid = tid % 4u;
      for (uint t = q_id; t < 2u * (uint)D * (uint)n; t += (uint)(NT / 4)) {
        const uint rl = t / (2u * (uint)D);
        const uint tt = t - rl * 2u * (uint)D;
        const uint proj = tt / (uint)D;
        const uint d = tt - proj * (uint)D;
        const uint row = h * (uint)D + d;
        const device int8_t* wp = ((proj == 0u) ? FBW : GBW) + (size_t)row * (uint)D + qlid * 32u;
        const float sc = float((proj == 0u) ? FBS[row] : GBS[row]);
        const threadgroup float* xp = (proj == 0u ? xfa[rl] : xga[rl]) + qlid * 32u;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 32; i += 4) {
          acc += dot(*(const threadgroup float4*)(xp + i), float4(*(const device char4*)(wp + i)));
        }
        const float v = quad_sum(acc * sc);
        if (qlid == 0u) {
          if (proj == 0u) {
            const float sa = float(bfloat(v));
            const float av = float(bfloat(sa)) + DTB[h * (uint)D + d];
            wg[rl][d] = metal::precise::exp(lb * mlx_sigmoid_precise<float>(a_h * av));
          } else {
            wgate[rl][d] = bfloat(v);
          }
        }
      }
    }
    for (uint idx = tid; idx < 3u * (uint)D * (uint)n; idx += NT) {
      const uint rl = idx / (3u * (uint)D);
      const uint rem = idx - rl * 3u * (uint)D;
      const uint part = rem / (uint)D;
      const uint d = rem - part * (uint)D;
      const uint c = part * W + h * (uint)D + d;
      const int r = r0 + (int)rl;
      float acc = 0.0f;
      for (int j = 0; j < TAPS; ++j) {
        const int e = r + j;
        const bfloat xv = e < TAPS - 1 ? CS[(size_t)e * C3 + c] : P[(size_t)(e - (TAPS - 1)) * PS + c];
        const float term = float(xv) * CW[(size_t)j * C3 + c];
        acc = j == 0 ? term : acc + term;
      }
      const bfloat xb = bfloat(acc);
      const bfloat sl = xb * mlx_sigmoid_precise<bfloat>(xb);
      if (part == 0u) wq[rl][d] = sl;
      else if (part == 1u) wk[rl][d] = sl;
      else wv[rl][d] = sl;
    }
    if (tid < (uint)n) wbeta[tid] = float(mlx_sigmoid_precise<bfloat>(P[(size_t)(r0 + (int)tid) * PS + BO + h]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi < (uint)n) {
      float pq = 0.0f, pk = 0.0f;
      for (int blk = 0; blk < RBLK; ++blk) {
        const uint base = (uint)(blk * 128) + 4u * lane;
        for (int i = 0; i < 4; ++i) { pq = sq_acc(pq, float(wq[sgi][base + i])); pk = sq_acc(pk, float(wk[sgi][base + i])); }
      }
      for (int i = 0; 4u * lane + (uint)i < (uint)REXTRA && i < 4; ++i) {
        const uint at = (uint)(RBLK * 128) + 4u * lane + (uint)i;
        pq = sq_acc(pq, float(wq[sgi][at])); pk = sq_acc(pk, float(wk[sgi][at]));
      }
      pq = simd_sum(pq);
      pk = simd_sum(pk);
      if (lane == 0u) {
        wrq[sgi] = metal::precise::rsqrt(pq + 1.0e-6f);
        wrk[sgi] = metal::precise::rsqrt(pk + 1.0e-6f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const float qscale = metal::precise::rsqrt(float(D));
      for (uint idx = tid; idx < (uint)D * (uint)n; idx += NT) {
        const uint rl = idx / (uint)D, d = idx - rl * (uint)D;
        wq[rl][d] = bfloat((float(wq[rl][d]) * wrq[rl]) * qscale);
        wk[rl][d] = bfloat(float(wk[rl][d]) * wrk[rl]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int rl = 0; rl < n; ++rl) {
      const float beta = wbeta[rl];
      for (int j = 0; j < NDV; ++j) {
        const uint dv = ty + (uint)TY * (uint)j;
        float kv = 0.0f;
        for (int i = 0; i < NDK; ++i) {
          const uint s = NDK * lane + i;
          st[j][i] = st[j][i] * wg[rl][s];
          kv += st[j][i] * float(wk[rl][s]);
        }
        kv = simd_sum(kv);
        const float delta = (float(wv[rl][dv]) - kv) * beta;
        float o = 0.0f;
        for (int i = 0; i < NDK; ++i) {
          const uint s = NDK * lane + i;
          st[j][i] = st[j][i] + float(wk[rl][s]) * delta;
          o += st[j][i] * float(wq[rl][s]);
        }
        o = simd_sum(o);
        if (lane == 0u) wy[rl][dv] = bfloat(o);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi < (uint)n) {
      float po = 0.0f;
      for (int blk = 0; blk < RBLK; ++blk) {
        const uint base = (uint)(blk * 128) + 4u * lane;
        for (int i = 0; i < 4; ++i) po = sq_acc(po, float(wy[sgi][base + i]));
      }
      for (int i = 0; 4u * lane + (uint)i < (uint)REXTRA && i < 4; ++i)
        po = sq_acc(po, float(wy[sgi][(uint)(RBLK * 128) + 4u * lane + (uint)i]));
      po = simd_sum(po);
      if (lane == 0u) wrn[sgi] = metal::precise::rsqrt(po / (float)D + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < (uint)D * (uint)n; idx += NT) {
      const uint rl = idx / (uint)D, d = idx - rl * (uint)D;
      float x = float(wy[rl][d]) * wrn[rl];
      x = ONW[d] * x;
      x = x * mlx_sigmoid_precise<float>(float(bfloat(float(wgate[rl][d]))));
      Y[(size_t)(r0 + (int)rl) * W + h * (uint)D + d] = bfloat(x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  device float* so = ST_OUT + (size_t)h * D * D;
  for (int j = 0; j < NDV; ++j) {
    const uint dv = ty + (uint)TY * (uint)j;
    for (int i = 0; i < NDK; ++i) so[(size_t)dv * D + NDK * lane + i] = st[j][i];
  }
  for (uint idx = tid; idx < 3u * (uint)D * (uint)(TAPS - 1); idx += NT) {
    const uint m = idx / (3u * (uint)D);
    const uint rem = idx - m * 3u * (uint)D;
    const uint part = rem / (uint)D;
    const uint d = rem - part * (uint)D;
    const uint c = part * W + h * (uint)D + d;
    const int e = R + int(m);
    CS_OUT[(size_t)m * C3 + c] = e < TAPS - 1 ? CS[(size_t)e * C3 + c] : P[(size_t)(e - (TAPS - 1)) * PS + c];
  }
}

template [[host_name("glm_kda_parts_hint8")]]  [[kernel]] decltype(glm_kda_parts_hint8_t<64, 128, 4, 16, 8, 2>) glm_kda_parts_hint8_t<64, 128, 4, 16, 8, 2>;
template [[host_name("glm_kda_window_hint8")]] [[kernel]] decltype(glm_kda_window_hint8_t<64, 128, 4, 32, 8>)  glm_kda_window_hint8_t<64, 128, 4, 32, 8>;
