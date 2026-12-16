// Single-dispatch batched QSA attention + output gate (exact 16-part merge order in TG/regs, 0-ULP exact).
struct Q4AttnBatchStream {
  const device bfloat* q;
  const device bfloat* kc;
  const device bfloat* vc;
  const device int32_t* ids;
  device bfloat* out;
  const device bfloat* gp;
  int rows, row0, ids_stride, pad;
  uint nk_sparse[8];
};

inline bfloat q4_batch_output_gate(float x, float g, int round_mid) {
  const float e = metal::precise::exp(round_mid != 0 ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
  const float res = (round_mid != 0) ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
      : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
  return bfloat(res);
}

#define Q4_ATTN_DOT8_STEP(QA, QB, OA, OB, M, L, K0, K1, V0, V1) do { \
  float sc = fma((QA).x, (K0).x, 0.0f); \
  sc = fma((QA).y, (K0).y, sc); \
  sc = fma((QA).z, (K0).z, sc); \
  sc = fma((QA).w, (K0).w, sc); \
  sc = fma((QB).x, (K1).x, sc); \
  sc = fma((QB).y, (K1).y, sc); \
  sc = fma((QB).z, (K1).z, sc); \
  sc = fma((QB).w, (K1).w, sc); \
  sc = simd_sum(sc); \
  const float mn = metal::max((M), sc); \
  const float f = metal::exp((M) - mn); \
  const float e = metal::exp(sc - mn); \
  (L) = fma((L), f, e); \
  (OA) = fma(float4(e), (V0), (OA) * f); \
  (OB) = fma(float4(e), (V1), (OB) * f); \
  (M) = mn; \
} while (0)

template <int HG_T>
__attribute__((always_inline)) inline void q4_attn_batch_body(
    const constant Q4AttnBatchStream* STREAMS, uint N_STREAMS, const constant float* SCALE, constant int4& GATE,
    uint g, uint lane, uint t, uint2 tg, threadgroup float (*ms)[8], threadgroup float (*ls)[8],
    threadgroup float (*tile)[8][256], threadgroup float (*pm_m)[16], threadgroup float (*pm_l)[16]) {
  constexpr int H = Q4_BATCH_H, KVH = Q4_BATCH_KVH, D = 256, P = 16, PER = D / 32, GROUPS = H / KVH / HG_T;
  const int kvh = int(tg.x) / GROUPS, h0 = kvh * (H / KVH) + (int(tg.x) % GROUPS) * HG_T, gr = int(tg.y);
  uint s = 0u;
  while (s + 1u < N_STREAMS && gr >= STREAMS[s].row0 + STREAMS[s].rows) ++s;
  const constant Q4AttnBatchStream& st = STREAMS[s];
  const int r = gr - st.row0;
  const uint packed = st.nk_sparse[r];
  const int n = int(packed & 0x7fffffffu);
  const bool sparse = (packed >> 31u) != 0u;
  const device bfloat* kb = st.kc + size_t(kvh) * D + lane * PER;
  const device bfloat* vb = st.vc + size_t(kvh) * D + lane * PER;
  const device int32_t* ids = st.ids + size_t(r) * st.ids_stride;
  const float scale = SCALE[0];
  float q[HG_T][PER], po[HG_T][P];
  for (int hh = 0; hh < HG_T; hh++) {
    const device bfloat* qp = st.q + (size_t(r) * H + h0 + hh) * D + lane * PER;
    const float4 q0 = float4(*(const device bfloat4*)(qp));
    const float4 q1 = float4(*(const device bfloat4*)(qp + 4));
    q[hh][0] = scale * q0.x; q[hh][1] = scale * q0.y; q[hh][2] = scale * q0.z; q[hh][3] = scale * q0.w;
    q[hh][4] = scale * q1.x; q[hh][5] = scale * q1.y; q[hh][6] = scale * q1.z; q[hh][7] = scale * q1.w;
  }
  const int d = int(t);
  for (int part = 0; part < P; part++) {
    const int lo = int((long(part) * n) / P), hi = int((long(part + 1) * n) / P);
    if (lo >= hi) {
      for (int hh = 0; hh < HG_T; hh++) {
        po[hh][part] = 0.0f;
        if (t == 0) { pm_m[hh][part] = -INFINITY; pm_l[hh][part] = 0.0f; }
      }
      continue;
    }
    float o[HG_T][PER], m[HG_T], l[HG_T];
    for (int hh = 0; hh < HG_T; hh++) {
      for (int i = 0; i < PER; i++) o[hh][i] = 0.0f;
      m[hh] = -INFINITY;
      l[hh] = 0.0f;
    }
    if (sparse) {
      for (int j = lo + int(g); j < hi; j += 8) {
        const size_t key = size_t(ids[j]) * KVH * D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4));
        const float k[PER] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        const float v[PER] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        for (int hh = 0; hh < HG_T; hh++) {
          float sc = 0.0f;
          for (int i = 0; i < PER; i++) sc = fma(q[hh][i], k[i], sc);
          sc = simd_sum(sc);
          const float mn = metal::max(m[hh], sc), f = metal::exp(m[hh] - mn), e = metal::exp(sc - mn);
          l[hh] = fma(l[hh], f, e);
          for (int i = 0; i < PER; i++) o[hh][i] = fma(e, v[i], o[hh][i] * f);
          m[hh] = mn;
        }
      }
    } else {
      for (int j = lo + int(g); j < hi; j += 8) {
        const size_t key = size_t(j) * KVH * D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4));
        const float k[PER] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        const float v[PER] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        for (int hh = 0; hh < HG_T; hh++) {
          float sc = 0.0f;
          for (int i = 0; i < PER; i++) sc = fma(q[hh][i], k[i], sc);
          sc = simd_sum(sc);
          const float mn = metal::max(m[hh], sc), f = metal::exp(m[hh] - mn), e = metal::exp(sc - mn);
          l[hh] = fma(l[hh], f, e);
          for (int i = 0; i < PER; i++) o[hh][i] = fma(e, v[i], o[hh][i] * f);
          m[hh] = mn;
        }
      }
    }
    if (lane == 0) for (int hh = 0; hh < HG_T; hh++) { ms[hh][g] = m[hh]; ls[hh][g] = l[hh]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hh = 0; hh < HG_T; hh++) {
      const int tb = (HG_T > 1) ? (hh & 1) : 0;
      float top = -INFINITY;
      for (int k = 0; k < 8; k++) top = metal::max(top, ms[hh][k]);
      const float mine = m[hh] == -INFINITY ? 0.0f : metal::exp(m[hh] - top);
      for (int i = 0; i < PER; i++) tile[tb][g][lane * PER + i] = o[hh][i] * mine;
      if (t == 0) {
        float total = 0.0f;
        for (int k = 0; k < 8; k++) total += ms[hh][k] == -INFINITY ? 0.0f : ls[hh][k] * metal::exp(ms[hh][k] - top);
        pm_m[hh][part] = top;
        pm_l[hh][part] = total;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float acc = 0.0f;
      for (int k = 0; k < 8; k++) acc += tile[tb][k][d];
      po[hh][part] = acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int hh = 0; hh < HG_T; hh++) {
    float top = -INFINITY;
    for (int k = 0; k < P; k++) top = metal::max(top, pm_m[hh][k]);
    float total = 0.0f, acc = 0.0f;
    for (int k = 0; k < P; k++) {
      const float mk = pm_m[hh][k];
      const float w = mk == -INFINITY ? 0.0f : metal::exp(mk - top);
      total = fma(pm_l[hh][k], w, total);
      acc = fma(po[hh][k], w, acc);
    }
    const int h = h0 + hh;
    const size_t q4_at = (size_t(r) * H + h) * D + d;
    if (GATE.y != 0) {
      const float xv = float(bfloat(acc / total));
      const float gv = float(st.gp[size_t(r) * GATE.x + h * 2 * D + D + d]);
      st.out[q4_at] = q4_batch_output_gate(xv, gv, GATE.z);
    } else {
      st.out[q4_at] = bfloat(acc / total);
    }
  }
}

// Pure SSA float4 specialization for HG_T == 4: 0 inner-loop stack allocas, 0-ULP exact.
template <>
__attribute__((always_inline)) inline void q4_attn_batch_body<4>(
    const constant Q4AttnBatchStream* STREAMS, uint N_STREAMS, const constant float* SCALE, constant int4& GATE,
    uint g, uint lane, uint t, uint2 tg, threadgroup float (*ms)[8], threadgroup float (*ls)[8],
    threadgroup float (*tile)[8][256], threadgroup float (*pm_m)[16], threadgroup float (*pm_l)[16]) {
  constexpr int H = Q4_BATCH_H, KVH = Q4_BATCH_KVH, D = 256, P = 16, PER = D / 32, GROUPS = H / KVH / 4;
  const int kvh = int(tg.x) / GROUPS, h0 = kvh * (H / KVH) + (int(tg.x) % GROUPS) * 4, gr = int(tg.y);
  uint s = 0u;
  while (s + 1u < N_STREAMS && gr >= STREAMS[s].row0 + STREAMS[s].rows) ++s;
  const constant Q4AttnBatchStream& st = STREAMS[s];
  const int r = gr - st.row0;
  const uint packed = st.nk_sparse[r];
  const int n = int(packed & 0x7fffffffu);
  const bool sparse = (packed >> 31u) != 0u;
  const device bfloat* kb = st.kc + size_t(kvh) * D + lane * PER;
  const device bfloat* vb = st.vc + size_t(kvh) * D + lane * PER;
  const device int32_t* ids = st.ids + size_t(r) * st.ids_stride;
  const float scale = SCALE[0];

  const device bfloat* qp0 = st.q + (size_t(r) * H + h0 + 0) * D + lane * PER;
  const device bfloat* qp1 = st.q + (size_t(r) * H + h0 + 1) * D + lane * PER;
  const device bfloat* qp2 = st.q + (size_t(r) * H + h0 + 2) * D + lane * PER;
  const device bfloat* qp3 = st.q + (size_t(r) * H + h0 + 3) * D + lane * PER;
  const float4 q0a = float4(*(const device bfloat4*)(qp0)) * scale;
  const float4 q0b = float4(*(const device bfloat4*)(qp0 + 4)) * scale;
  const float4 q1a = float4(*(const device bfloat4*)(qp1)) * scale;
  const float4 q1b = float4(*(const device bfloat4*)(qp1 + 4)) * scale;
  const float4 q2a = float4(*(const device bfloat4*)(qp2)) * scale;
  const float4 q2b = float4(*(const device bfloat4*)(qp2 + 4)) * scale;
  const float4 q3a = float4(*(const device bfloat4*)(qp3)) * scale;
  const float4 q3b = float4(*(const device bfloat4*)(qp3 + 4)) * scale;

  float po[4][P];
  const int d = int(t);
  for (int part = 0; part < P; part++) {
    const int lo = int((long(part) * n) / P), hi = int((long(part + 1) * n) / P);
    if (lo >= hi) {
      po[0][part] = 0.0f; po[1][part] = 0.0f; po[2][part] = 0.0f; po[3][part] = 0.0f;
      if (t == 0) {
        pm_m[0][part] = -INFINITY; pm_l[0][part] = 0.0f;
        pm_m[1][part] = -INFINITY; pm_l[1][part] = 0.0f;
        pm_m[2][part] = -INFINITY; pm_l[2][part] = 0.0f;
        pm_m[3][part] = -INFINITY; pm_l[3][part] = 0.0f;
      }
      continue;
    }
    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f);
    float4 o2a = float4(0.0f), o2b = float4(0.0f);
    float4 o3a = float4(0.0f), o3b = float4(0.0f);
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    if (sparse) {
      for (int j = lo + int(g); j < hi; j += 8) {
        const size_t key = size_t(ids[j]) * KVH * D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4));
        Q4_ATTN_DOT8_STEP(q0a, q0b, o0a, o0b, m0, l0, k0, k1, v0, v1);
        Q4_ATTN_DOT8_STEP(q1a, q1b, o1a, o1b, m1, l1, k0, k1, v0, v1);
        Q4_ATTN_DOT8_STEP(q2a, q2b, o2a, o2b, m2, l2, k0, k1, v0, v1);
        Q4_ATTN_DOT8_STEP(q3a, q3b, o3a, o3b, m3, l3, k0, k1, v0, v1);
      }
    } else {
      for (int j = lo + int(g); j < hi; j += 8) {
        const size_t key = size_t(j) * KVH * D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4));
        Q4_ATTN_DOT8_STEP(q0a, q0b, o0a, o0b, m0, l0, k0, k1, v0, v1);
        Q4_ATTN_DOT8_STEP(q1a, q1b, o1a, o1b, m1, l1, k0, k1, v0, v1);
        Q4_ATTN_DOT8_STEP(q2a, q2b, o2a, o2b, m2, l2, k0, k1, v0, v1);
        Q4_ATTN_DOT8_STEP(q3a, q3b, o3a, o3b, m3, l3, k0, k1, v0, v1);
      }
    }
    if (lane == 0) {
      ms[0][g] = m0; ls[0][g] = l0;
      ms[1][g] = m1; ls[1][g] = l1;
      ms[2][g] = m2; ls[2][g] = l2;
      ms[3][g] = m3; ls[3][g] = l3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #define Q4_ATTN_MERGE_H(HH, TB, OA, OB, M) do { \
      float top = -INFINITY; \
      for (int k = 0; k < 8; k++) top = metal::max(top, ms[(HH)][k]); \
      const float mine = (M) == -INFINITY ? 0.0f : metal::exp((M) - top); \
      const float4 s0 = (OA) * mine, s1 = (OB) * mine; \
      tile[(TB)][g][lane * 8 + 0] = s0.x; tile[(TB)][g][lane * 8 + 1] = s0.y; \
      tile[(TB)][g][lane * 8 + 2] = s0.z; tile[(TB)][g][lane * 8 + 3] = s0.w; \
      tile[(TB)][g][lane * 8 + 4] = s1.x; tile[(TB)][g][lane * 8 + 5] = s1.y; \
      tile[(TB)][g][lane * 8 + 6] = s1.z; tile[(TB)][g][lane * 8 + 7] = s1.w; \
      if (t == 0) { \
        float total = 0.0f; \
        for (int k = 0; k < 8; k++) total += ms[(HH)][k] == -INFINITY ? 0.0f : ls[(HH)][k] * metal::exp(ms[(HH)][k] - top); \
        pm_m[(HH)][part] = top; \
        pm_l[(HH)][part] = total; \
      } \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
      float acc = 0.0f; \
      for (int k = 0; k < 8; k++) acc += tile[(TB)][k][d]; \
      po[(HH)][part] = acc; \
    } while (0)
    Q4_ATTN_MERGE_H(0, 0, o0a, o0b, m0);
    Q4_ATTN_MERGE_H(1, 1, o1a, o1b, m1);
    Q4_ATTN_MERGE_H(2, 0, o2a, o2b, m2);
    Q4_ATTN_MERGE_H(3, 1, o3a, o3b, m3);
    #undef Q4_ATTN_MERGE_H
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int hh = 0; hh < 4; hh++) {
    float top = -INFINITY;
    for (int k = 0; k < P; k++) top = metal::max(top, pm_m[hh][k]);
    float total = 0.0f, acc = 0.0f;
    for (int k = 0; k < P; k++) {
      const float mk = pm_m[hh][k];
      const float w = mk == -INFINITY ? 0.0f : metal::exp(mk - top);
      total = fma(pm_l[hh][k], w, total);
      acc = fma(po[hh][k], w, acc);
    }
    const int h = h0 + hh;
    const size_t q4_at = (size_t(r) * H + h) * D + d;
    if (GATE.y != 0) {
      const float xv = float(bfloat(acc / total));
      const float gv = float(st.gp[size_t(r) * GATE.x + h * 2 * D + D + d]);
      st.out[q4_at] = q4_batch_output_gate(xv, gv, GATE.z);
    } else {
      st.out[q4_at] = bfloat(acc / total);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_attn_batch_p16(
    const constant Q4AttnBatchStream* STREAMS [[buffer(0)]], constant uint& N_STREAMS [[buffer(1)]],
    const constant float* SCALE [[buffer(2)]], constant int4& GATE [[buffer(3)]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int HG = Q4_BATCH_HG;
  constexpr int TB = HG > 1 ? 2 : 1;
  threadgroup float ms[HG][8], ls[HG][8], tile[TB][8][256], pm_m[HG][16], pm_l[HG][16];
  q4_attn_batch_body<HG>(STREAMS, N_STREAMS, SCALE, GATE, g, lane, t, tg, ms, ls, tile, pm_m, pm_l);
}

// Pure SSA float4 + TG-backed po_tg[16][256] for HG=1: 0 stack allocas total, 0-ULP exact!
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_attn_batch_h1(
    const constant Q4AttnBatchStream* STREAMS [[buffer(0)]], constant uint& N_STREAMS [[buffer(1)]],
    const constant float* SCALE [[buffer(2)]], constant int4& GATE [[buffer(3)]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int H = Q4_BATCH_H, KVH = Q4_BATCH_KVH, D = 256, P = 16, PER = D / 32, GROUPS = H / KVH;
  threadgroup float ms[8], ls[8], tile[8][256], pm_m[16], pm_l[16], po_tg[16][256];
  const int kvh = int(tg.x) / GROUPS, h0 = kvh * (H / KVH) + (int(tg.x) % GROUPS), gr = int(tg.y);
  uint s = 0u;
  while (s + 1u < N_STREAMS && gr >= STREAMS[s].row0 + STREAMS[s].rows) ++s;
  const constant Q4AttnBatchStream& st = STREAMS[s];
  const int r = gr - st.row0;
  const uint packed = st.nk_sparse[r];
  const int n = int(packed & 0x7fffffffu);
  const bool sparse = (packed >> 31u) != 0u;
  const device bfloat* kb = st.kc + size_t(kvh) * D + lane * PER;
  const device bfloat* vb = st.vc + size_t(kvh) * D + lane * PER;
  const device int32_t* ids = st.ids + size_t(r) * st.ids_stride;
  const float scale = SCALE[0];
  const device bfloat* qp = st.q + (size_t(r) * H + h0) * D + lane * PER;
  const float4 q0 = float4(*(const device bfloat4*)(qp)) * scale;
  const float4 q1 = float4(*(const device bfloat4*)(qp + 4)) * scale;
  const int d = int(t);
  for (int part = 0; part < P; part++) {
    const int lo = int((long(part) * n) / P), hi = int((long(part + 1) * n) / P);
    if (lo >= hi) {
      po_tg[part][d] = 0.0f;
      if (t == 0) { pm_m[part] = -INFINITY; pm_l[part] = 0.0f; }
      continue;
    }
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;
    if (sparse) {
      for (int j = lo + int(g); j < hi; j += 8) {
        const size_t key = size_t(ids[j]) * KVH * D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4));
        Q4_ATTN_DOT8_STEP(q0, q1, o0, o1, m, l, k0, k1, v0, v1);
      }
    } else {
      for (int j = lo + int(g); j < hi; j += 8) {
        const size_t key = size_t(j) * KVH * D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4));
        Q4_ATTN_DOT8_STEP(q0, q1, o0, o1, m, l, k0, k1, v0, v1);
      }
    }
    if (lane == 0) { ms[g] = m; ls[g] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = -INFINITY;
    for (int k = 0; k < 8; k++) top = metal::max(top, ms[k]);
    const float mine = m == -INFINITY ? 0.0f : metal::exp(m - top);
    const float4 s0 = o0 * mine, s1 = o1 * mine;
    tile[g][lane * 8 + 0] = s0.x; tile[g][lane * 8 + 1] = s0.y;
    tile[g][lane * 8 + 2] = s0.z; tile[g][lane * 8 + 3] = s0.w;
    tile[g][lane * 8 + 4] = s1.x; tile[g][lane * 8 + 5] = s1.y;
    tile[g][lane * 8 + 6] = s1.z; tile[g][lane * 8 + 7] = s1.w;
    if (t == 0) {
      float total = 0.0f;
      for (int k = 0; k < 8; k++) total += ms[k] == -INFINITY ? 0.0f : ls[k] * metal::exp(ms[k] - top);
      pm_m[part] = top;
      pm_l[part] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) acc += tile[k][d];
    po_tg[part][d] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float top = -INFINITY;
  for (int k = 0; k < P; k++) top = metal::max(top, pm_m[k]);
  float total = 0.0f, acc = 0.0f;
  for (int k = 0; k < P; k++) {
    const float mk = pm_m[k];
    const float w = mk == -INFINITY ? 0.0f : metal::exp(mk - top);
    total = fma(pm_l[k], w, total);
    acc = fma(po_tg[k][d], w, acc);
  }
  const size_t q4_at = (size_t(r) * H + h0) * D + d;
  if (GATE.y != 0) {
    const float xv = float(bfloat(acc / total));
    const float gv = float(st.gp[size_t(r) * GATE.x + h0 * 2 * D + D + d]);
    st.out[q4_at] = q4_batch_output_gate(xv, gv, GATE.z);
  } else {
    st.out[q4_at] = bfloat(acc / total);
  }
}

#undef Q4_ATTN_DOT8_STEP
