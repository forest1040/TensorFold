// DeepSeek V4.1 CSA2 sparse attention on pure Metal 3.2 simdgroup_matrix (M1-M5, single-pass and Split-K, ~10 KiB TG).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define TF_SGMM_HAS_NAX 1
#else
#define TF_SGMM_HAS_NAX 0
#endif
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_SGMM_D 512u
#define TF_SGMM_WIN 128u
#define TF_SGMM_SEL 512u
#define TF_SGMM_GRP 8u
#define TF_SGMM_BLK 8u
#define TF_SGMM_SLICE 128u
#define TF_SGMM_STRIDE 136u
#define TF_SGMM_KV_PER_SG (TF_SGMM_BLK * TF_SGMM_STRIDE)
#define TF_SGMM_PART_STRIDE 514u
#define TF_SGMM_NEG (-1e30f)

struct TfAttnSgmmArgs {
  uint rows, heads;
  float scale;
  uint splits;
};

struct TfAttnSgmmMeta {
  int pos, wofs, wbase, cofs, ncomp, rope, wlo, p2;
};

// Non-bfloat threadgroup scratch (kept separate from flat threadgroup bfloat kv[] for M1/M2 metal-tt compatibility).
struct TfAttnSgmmScratch {
  float sc[4][TF_SGMM_GRP * TF_SGMM_BLK];
  float p_f[TF_SGMM_GRP * TF_SGMM_BLK];
  ulong koff[TF_SGMM_BLK];
  int ksrc[TF_SGMM_BLK];
  float m[TF_SGMM_GRP];
  float l[TF_SGMM_GRP];
  float corr[TF_SGMM_GRP];
  uint any_valid;
};

static_assert(sizeof(TfAttnSgmmArgs) == 16u, "TfAttnSgmmArgs ABI mismatch");
static_assert(sizeof(TfAttnSgmmMeta) == 32u, "TfAttnSgmmMeta ABI mismatch");
static_assert(sizeof(TfAttnSgmmScratch) == 1480u, "TfAttnSgmmScratch size mismatch");

inline float tf_sgmm_max(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : max(a, b);
}

inline float tf_sgmm_bfloat_lo(uint pair) { return float(as_type<bfloat2>(pair).x); }
inline float tf_sgmm_bfloat_hi(uint pair) { return float(as_type<bfloat2>(pair).y); }

template <typename T, bool SPLIT>
inline void tf_attn_sgmm_row(const device uint4* Q, const device uint4* W, const device uint4* C,
                             const device int* I, const device TfAttnSgmmMeta* M, const device float* SK,
                             const device float* CS, device T* O, device float* PARTS, constant TfAttnSgmmArgs& a,
                             uint3 tg, uint sg, uint lane, threadgroup bfloat* kv_all,
                             threadgroup TfAttnSgmmScratch& sh) {
  const uint r = tg.x;
  const uint h0 = tg.y * TF_SGMM_GRP;
  if (r >= a.rows || h0 >= a.heads) return;
  const uint nh = min(TF_SGMM_GRP, a.heads - h0);
  const uint d0 = sg * TF_SGMM_SLICE;
  threadgroup bfloat* kv_sg = kv_all + sg * TF_SGMM_KV_PER_SG;

  const TfAttnSgmmMeta m = M[r];
  const int win_lo = max(max(m.pos - int(TF_SGMM_WIN) + 1, 0), m.wlo);
  const uint win_cnt = m.pos >= win_lo ? uint(m.pos - win_lo + 1) : 0u;
  const uint ncomp = m.ncomp > 0 ? uint(m.ncomp) : 0u;
  const uint total = win_cnt + ncomp;
  const uint splits = SPLIT ? max(a.splits, 1u) : 1u;
  const uint split = SPLIT ? tg.z : 0u;
  const uint per = (total + splits - 1u) / splits;
  const uint j_begin = split * per;
  const uint j_end = min(total, j_begin + per);

  // Lane coordinates inside an Apple simdgroup_matrix<float, 8, 8> tile: row fm (head), even column fn.
  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

  if (sg == 0u && lane < TF_SGMM_GRP) {
    sh.m[lane] = TF_SGMM_NEG;
    sh.l[lane] = 0.0f;
    sh.corr[lane] = 1.0f;
  }

  // Load 8x128 BF16 Q slice once into 16 simdgroup_bfloat8x8 registers; tail head groups stage via kv_sg.
  simdgroup_bfloat8x8 qm[16];
  if (nh == TF_SGMM_GRP) {
    const device bfloat* qb = reinterpret_cast<const device bfloat*>(Q) + (ulong(r) * a.heads + h0) * TF_SGMM_D + d0;
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_load(qm[c], qb + c * 8u, TF_SGMM_D);
    }
  } else {
    const uint hh_base = lane >> 4u;
    const uint d_u4_local = lane & 15u;
    const uint d_u4 = (d0 >> 3u) + d_u4_local;
    threadgroup uint4* qdst = reinterpret_cast<threadgroup uint4*>(kv_sg);
    for (uint step = 0u; step < 4u; ++step) {
      const uint hh = step * 2u + hh_base;
      const uint4 v = (hh < nh) ? Q[(ulong(r) * a.heads + h0 + hh) * (TF_SGMM_D / 8u) + d_u4] : uint4(0u);
      qdst[hh * (TF_SGMM_STRIDE / 8u) + d_u4_local] = v;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_load(qm[c], kv_sg + c * 8u, TF_SGMM_STRIDE);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_float8x8 acc[16];
  _Pragma("clang loop unroll(full)")
  for (uint c = 0u; c < 16u; ++c) {
    acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint split_valid = 0u;
  const uint k_lane = lane >> 4u;
  const uint d_u4_local = lane & 15u;
  const uint d_u4 = (d0 >> 3u) + d_u4_local;
  threadgroup uint4* kv_dst = reinterpret_cast<threadgroup uint4*>(kv_sg);

  for (uint j0 = j_begin; j0 < j_end; j0 += TF_SGMM_BLK) {
    // 1. Warp 0 resolves up to 8 key addresses (window ring/linear or compressed pool).
    if (sg == 0u) {
      int src = -1;
      ulong off = 0ul;
      if (lane < TF_SGMM_BLK) {
        const uint slot = j0 + lane;
        if (slot < j_end) {
          if (slot < win_cnt) {
            if (!(TF_CTL == 2 && ncomp == 0u && slot == win_cnt - 1u)) {
              const int t = win_lo + int(slot);
              const uint wrow = uint(m.wofs + (m.wbase < 0 ? (t & int(TF_SGMM_WIN - 1u)) : (t - m.wbase)));
              src = 0;
              off = ulong(wrow) * (TF_SGMM_D / 8u);
            }
          } else {
            const uint j = slot - win_cnt;
            const int idx = I[ulong(r) * TF_SGMM_SEL + j];
            if (idx >= 0 && !(TF_CTL == 2 && j == ncomp - 1u)) {
              src = 1;
              off = ulong(uint(m.cofs + idx)) * (TF_SGMM_D / 8u);
            }
          }
        }
        sh.ksrc[lane] = src;
        sh.koff[lane] = off;
      }
      const bool any = simd_any(src >= 0);
      if (lane == 0u) sh.any_valid = any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh.any_valid == 0u) continue;
    split_valid = 1u;

    // 2. Each warp cooperatively loads 8 keys x 128 bfloat into its own bank-conflict-free kv_sg.
    _Pragma("clang loop unroll(full)")
    for (uint step = 0u; step < 4u; ++step) {
      const uint k = step * 2u + k_lane;
      const int s = sh.ksrc[k];
      const uint4 v = (s == 0) ? W[sh.koff[k] + d_u4] : (s == 1 ? C[sh.koff[k] + d_u4] : uint4(0u));
      kv_dst[k * (TF_SGMM_STRIDE / 8u) + d_u4_local] = v;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Hardware simdgroup_matrix S = Q (8x128) * K^T (128x8) -> 8x8 fp32 partial scores.
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_bfloat8x8 mk0;
      simdgroup_load(mk0, kv_sg + c * 8u, TF_SGMM_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, qm[c], mk0, s0);
#if TF_CTL == 3
      s0.thread_elements()[0] = float(half(s0.thread_elements()[0]));
      s0.thread_elements()[1] = float(half(s0.thread_elements()[1]));
#endif
    }
    simdgroup_store(s0, sh.sc[sg], TF_SGMM_BLK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Online fp32 softmax across warps 0..1 (4 heads x 8 keys per warp), NaN-preserving.
    if (sg < 2u) {
      const uint h_local = sg * 4u + (lane >> 3u);
      const uint k_idx = lane & 7u;
      const uint idx = h_local * TF_SGMM_BLK + k_idx;
      const float v = (sh.sc[0][idx] + sh.sc[1][idx]) + (sh.sc[2][idx] + sh.sc[3][idx]);
      bool ok = (sh.ksrc[k_idx] >= 0);
      float sc = ok ? (v * a.scale) : -INFINITY;
#if TF_CTL == 1
      if (ok && isnan(sc)) {
        ok = false;
        sc = -INFINITY;
      }
#endif
      float bmax = sc;
      bmax = tf_sgmm_max(bmax, simd_shuffle_xor(bmax, ushort(1)));
      bmax = tf_sgmm_max(bmax, simd_shuffle_xor(bmax, ushort(2)));
      bmax = tf_sgmm_max(bmax, simd_shuffle_xor(bmax, ushort(4)));
      const float old_m = sh.m[h_local];
      const float new_m = tf_sgmm_max(old_m, bmax);
      const float corr = isnan(new_m) ? NAN : (new_m > old_m ? precise::exp(old_m - new_m) : 1.0f);
      const float pp = ok ? precise::exp(sc - new_m) : 0.0f;
      float bsum = pp;
      bsum += simd_shuffle_xor(bsum, ushort(1));
      bsum += simd_shuffle_xor(bsum, ushort(2));
      bsum += simd_shuffle_xor(bsum, ushort(4));
      sh.p_f[idx] = pp;
      if (k_idx == 0u) {
        sh.m[h_local] = new_m;
        sh.l[h_local] = sh.l[h_local] * corr + bsum;
        sh.corr[h_local] = corr;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Per-head in-register rescaling (strictly isolated per head fm: zero cross-head NaN/Inf bleed).
    {
      const float ch = sh.corr[fm];
      if (simd_any(ch != 1.0f)) {
        _Pragma("clang loop unroll(full)")
        for (uint c = 0u; c < 16u; ++c) {
          acc[c].thread_elements()[0] *= ch;
          acc[c].thread_elements()[1] *= ch;
        }
      }
    }

    // 6. Hardware simdgroup_matrix fp32 O += P (8x8) * V (8x128) reusing kv_sg with 0 bank conflicts.
    simdgroup_float8x8 pm0;
    simdgroup_load(pm0, sh.p_f, TF_SGMM_BLK);
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_float8x8 mv0;
      const uint p0 = *(const threadgroup uint*)(kv_sg + fm * TF_SGMM_STRIDE + c * 8u + fn);
      mv0.thread_elements()[0] = tf_sgmm_bfloat_lo(p0);
      mv0.thread_elements()[1] = tf_sgmm_bfloat_hi(p0);
      simdgroup_multiply_accumulate(acc[c], pm0, mv0, acc[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (SPLIT) {
    const ulong base_head = (ulong(r) * splits + split) * a.heads + h0;
    if (sg == 0u && lane < nh) {
      device float* hp = PARTS + (base_head + lane) * TF_SGMM_PART_STRIDE;
      hp[0] = split_valid != 0u ? sh.m[lane] : -INFINITY;
      hp[1] = split_valid != 0u ? sh.l[lane] : 0.0f;
    }
    if (split_valid != 0u && fm < nh) {
      device float* dst = PARTS + (base_head + fm) * TF_SGMM_PART_STRIDE + 2ul + d0;
      _Pragma("clang loop unroll(full)")
      for (uint c = 0u; c < 16u; ++c) {
        dst[c * 8u + fn] = acc[c].thread_elements()[0];
        dst[c * 8u + fn + 1u] = acc[c].thread_elements()[1];
      }
    }
    return;
  }

  // Single-split direct store: sink normalization and inverse RoPE on dims 448..511 (sg == 3, c >= 8).
  if (fm < nh) {
    const uint h = h0 + fm;
    const float mh = sh.m[fm];
    const float sink = SK[h];
    const float top = sink > mh ? sink : mh;
    const float af = precise::exp(mh - top);
    const float e = precise::exp(sink - top);
    const float den = fma(sh.l[fm], af, e);
    const device float* cs_row = CS + ulong(m.pos + m.rope) * 64ul;
    device T* obase = O + (ulong(r) * a.heads + h) * TF_SGMM_D + d0;
    _Pragma("clang loop unroll(full)")
    for (uint c = 0u; c < 16u; ++c) {
      float x0 = (acc[c].thread_elements()[0] * af) / den;
      float x1 = (acc[c].thread_elements()[1] * af) / den;
      if (sg == 3u && c >= 8u) {
        const uint pr = ((d0 + c * 8u + fn) - 448u) >> 1u;
        const float cc = cs_row[pr], sn = cs_row[32u + pr];
        const float ne = fma(x0, cc, x1 * sn);
        const float no = fma(x1, cc, -(x0 * sn));
        x0 = ne;
        x1 = no;
      }
      obase[c * 8u + fn] = T(x0);
      obase[c * 8u + fn + 1u] = T(x1);
    }
  }
  if (TF_CTL == 4 && r == 0u && h0 == 0u && sg == 0u && lane == 0u)
    O[ulong(a.rows) * a.heads * TF_SGMM_D] = T(1.0f);
}

#define TF_SGMM_ARGS                                                                                              \
  const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]],  \
      const device int* I [[buffer(3)]], const device TfAttnSgmmMeta* M [[buffer(4)]],                            \
      const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],      \
      constant TfAttnSgmmArgs& a [[buffer(8)]]

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_sgmm(
    TF_SGMM_ARGS, uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat kv[4u * TF_SGMM_KV_PER_SG];
  threadgroup TfAttnSgmmScratch sh;
  tf_attn_sgmm_row<T, false>(Q, W, C, I, M, SK, CS, O, nullptr, a, tg, sg, lane, kv, sh);
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_sgmm_segs(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnSgmmMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device T* O [[buffer(7)]], constant TfAttnSgmmArgs& a [[buffer(8)]],
    const device TfDsv41Seg* SG [[buffer(9)]], const device int* RS [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat kv[4u * TF_SGMM_KV_PER_SG];
  threadgroup TfAttnSgmmScratch sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_sgmm_row<T, false>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O,
                             nullptr, a, tg, sg, lane, kv, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_sgmm_part(
    const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]],
    const device int* I [[buffer(3)]], const device TfAttnSgmmMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device float* PARTS [[buffer(7)]],
    constant TfAttnSgmmArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat kv[4u * TF_SGMM_KV_PER_SG];
  threadgroup TfAttnSgmmScratch sh;
  tf_attn_sgmm_row<float, true>(Q, W, C, I, M, SK, CS, nullptr, PARTS, a, tg, sg, lane, kv, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_sgmm_part_segs(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnSgmmMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device float* PARTS [[buffer(7)]], constant TfAttnSgmmArgs& a [[buffer(8)]],
    const device TfDsv41Seg* SG [[buffer(9)]], const device int* RS [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat kv[4u * TF_SGMM_KV_PER_SG];
  threadgroup TfAttnSgmmScratch sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_sgmm_row<float, true>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS,
                                nullptr, PARTS, a, tg, sg, lane, kv, sh);
}

// Coalesced Split-K merge: Grid (rows, heads, 4), 32 threads; chunk 3 pair 1 maps dims 448..511 to RoPE pair lane.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_sgmm_merge(
    const device float* PARTS [[buffer(0)]], const device TfAttnSgmmMeta* M [[buffer(1)]],
    const device float* SK [[buffer(2)]], const device float* CS [[buffer(3)]], device T* O [[buffer(4)]],
    constant TfAttnSgmmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x;
  const uint h = tg.y;
  const uint chunk = tg.z;
  if (r >= a.rows || h >= a.heads || chunk >= 4u) return;
  const uint splits = max(a.splits, 1u);
  const uint d0 = chunk * 128u;
  const ulong row_base = ulong(r) * splits * a.heads;

  float m_max = TF_SGMM_NEG;
  bool any = false;
  for (uint sp = 0u; sp < splits; ++sp) {
    const device float* hp = PARTS + (row_base + ulong(sp) * a.heads + h) * TF_SGMM_PART_STRIDE;
    const float ms = hp[0];
    const float ls = hp[1];
    if (ms == -INFINITY && ls == 0.0f) continue;
    m_max = any ? tf_sgmm_max(m_max, ms) : ms;
    any = true;
  }

  float l_tot = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  const uint off0 = 2u + d0 + 2u * lane;
  const uint off1 = off0 + 64u;
  for (uint sp = 0u; sp < splits; ++sp) {
    const device float* hp = PARTS + (row_base + ulong(sp) * a.heads + h) * TF_SGMM_PART_STRIDE;
    const float ms = hp[0];
    const float ls = hp[1];
    if (ms == -INFINITY && ls == 0.0f) continue;
    const float f = precise::exp(ms - m_max);
    l_tot = fma(ls, f, l_tot);
    a0 = fma(hp[off0], f, a0);
    a1 = fma(hp[off0 + 1u], f, a1);
    b0 = fma(hp[off1], f, b0);
    b1 = fma(hp[off1 + 1u], f, b1);
  }

  const float sink = SK[h];
  const float top = sink > m_max ? sink : m_max;
  const float af = precise::exp(m_max - top);
  const float e = precise::exp(sink - top);
  const float den = fma(l_tot, af, e);

  const float x0 = (a0 * af) / den;
  const float x1 = (a1 * af) / den;
  float y0 = (b0 * af) / den;
  float y1 = (b1 * af) / den;
  if (chunk == 3u) {
    const TfAttnSgmmMeta m = M[r];
    const device float* cs_row = CS + ulong(m.pos + m.rope) * 64ul;
    const float cc = cs_row[lane], sn = cs_row[32u + lane];
    const float ne = fma(y0, cc, y1 * sn);
    const float no = fma(y1, cc, -(y0 * sn));
    y0 = ne;
    y1 = no;
  }
  device T* obase = O + (ulong(r) * a.heads + h) * TF_SGMM_D + d0;
  obase[2u * lane] = T(x0);
  obase[2u * lane + 1u] = T(x1);
  obase[64u + 2u * lane] = T(y0);
  obase[64u + 2u * lane + 1u] = T(y1);
  if (TF_CTL == 4 && r == 0u && h == 0u && chunk == 0u && lane == 0u)
    O[ulong(a.rows) * a.heads * TF_SGMM_D] = T(1.0f);
}

template [[host_name("tf_dsv41_attn_sgmm_f32")]] [[kernel]] decltype(tf_dsv41_attn_sgmm<float>) tf_dsv41_attn_sgmm<float>;
template [[host_name("tf_dsv41_attn_sgmm_bf16")]] [[kernel]] decltype(tf_dsv41_attn_sgmm<bfloat>) tf_dsv41_attn_sgmm<bfloat>;
template [[host_name("tf_dsv41_attn_sgmm_segs_bf16")]] [[kernel]] decltype(tf_dsv41_attn_sgmm_segs<bfloat>) tf_dsv41_attn_sgmm_segs<bfloat>;
template [[host_name("tf_dsv41_attn_sgmm_merge_f32")]] [[kernel]] decltype(tf_dsv41_attn_sgmm_merge<float>) tf_dsv41_attn_sgmm_merge<float>;
template [[host_name("tf_dsv41_attn_sgmm_merge_bf16")]] [[kernel]] decltype(tf_dsv41_attn_sgmm_merge<bfloat>) tf_dsv41_attn_sgmm_merge<bfloat>;

// ============================================================================
// P8 (mlx #5155): D=512 4-Head Shared-KV Absorbed-MLA Vector SDPA (Metal 3.2 msimd)
// 128 threads = 4 simdgroups (1 head/SG), 4.06 KiB TG SRAM -> 6-8 TGs/core, 4x less KV BW.
// Single-pass (splits==1) or Split-K (splits>=2, reusing tf_dsv41_attn_sgmm_merge_bf16).
// ============================================================================

struct TfMla4Vec {
  float4 v0, v1, v2, v3;
};

struct TfMla4Acc {
  float m, l;
  TfMla4Vec acc;
};

struct TfMla4Shared {
  uint4 kbuf[4][64];
  ulong koff[4];
  int ksrc[4];
  uint valid_mask;
};

__attribute__((always_inline)) inline TfMla4Vec tf_mla4_unpack(uint4 a, uint4 b) {
  return TfMla4Vec{
      float4(tf_sgmm_bfloat_lo(a.x), tf_sgmm_bfloat_hi(a.x), tf_sgmm_bfloat_lo(a.y), tf_sgmm_bfloat_hi(a.y)),
      float4(tf_sgmm_bfloat_lo(a.z), tf_sgmm_bfloat_hi(a.z), tf_sgmm_bfloat_lo(a.w), tf_sgmm_bfloat_hi(a.w)),
      float4(tf_sgmm_bfloat_lo(b.x), tf_sgmm_bfloat_hi(b.x), tf_sgmm_bfloat_lo(b.y), tf_sgmm_bfloat_hi(b.y)),
      float4(tf_sgmm_bfloat_lo(b.z), tf_sgmm_bfloat_hi(b.z), tf_sgmm_bfloat_lo(b.w), tf_sgmm_bfloat_hi(b.w)),
  };
}

__attribute__((always_inline)) inline float tf_mla4_dot4(float v, float4 q, float4 x) {
  v = fma(q.x, x.x, v);
  v = fma(q.y, x.y, v);
  v = fma(q.z, x.z, v);
  v = fma(q.w, x.w, v);
  return v;
}

__attribute__((always_inline)) inline float tf_mla4_dot(TfMla4Vec q, TfMla4Vec x) {
  float v = 0.0f;
  v = tf_mla4_dot4(v, q.v0, x.v0);
  v = tf_mla4_dot4(v, q.v1, x.v1);
  v = tf_mla4_dot4(v, q.v2, x.v2);
  v = tf_mla4_dot4(v, q.v3, x.v3);
  return v;
}

__attribute__((always_inline)) inline float tf_mla4_reduce2(float v0, float v1, uint lane) {
  const bool b0 = (lane & 1u) != 0u;
  float w = (b0 ? v1 : v0) + simd_shuffle_xor(b0 ? v0 : v1, ushort(1));
  w += simd_shuffle_xor(w, ushort(2));
  w += simd_shuffle_xor(w, ushort(4));
  w += simd_shuffle_xor(w, ushort(8));
  w += simd_shuffle_xor(w, ushort(16));
  return w;
}

__attribute__((always_inline)) inline void tf_mla4_update(thread TfMla4Acc& s, float sc, TfMla4Vec x) {
  float m = s.m;
  if (sc > m) {
    const float a = precise::exp(m - sc);
    s.l = s.l * a;
    s.acc.v0 *= a;
    s.acc.v1 *= a;
    s.acc.v2 *= a;
    s.acc.v3 *= a;
    s.m = sc;
    m = sc;
  }
  const float p = precise::exp(sc - m);
  s.l = s.l + p;
  s.acc.v0 = fma(p, x.v0, s.acc.v0);
  s.acc.v1 = fma(p, x.v1, s.acc.v1);
  s.acc.v2 = fma(p, x.v2, s.acc.v2);
  s.acc.v3 = fma(p, x.v3, s.acc.v3);
}

__attribute__((always_inline)) inline void tf_mla4_pair(thread TfMla4Acc& s, TfMla4Vec q,
                                                        threadgroup const uint4* k0p, bool ok0,
                                                        threadgroup const uint4* k1p, bool ok1,
                                                        float scale, uint lane) {
  const TfMla4Vec x0 = ok0 ? tf_mla4_unpack(k0p[2u * lane], k0p[2u * lane + 1u]) : TfMla4Vec{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  const TfMla4Vec x1 = ok1 ? tf_mla4_unpack(k1p[2u * lane], k1p[2u * lane + 1u]) : TfMla4Vec{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  const float w = tf_mla4_reduce2(ok0 ? tf_mla4_dot(q, x0) : 0.0f, ok1 ? tf_mla4_dot(q, x1) : 0.0f, lane) * scale;
  const bool mine = ((lane & 1u) == 0u) ? ok0 : ok1;
  if (!simd_any(mine && (w > s.m || isnan(w)))) {
    const float p = precise::exp(w - s.m);
    if (ok0) {
      const float p0 = simd_broadcast(p, 0u);
      s.l = s.l + p0;
      s.acc.v0 = fma(p0, x0.v0, s.acc.v0);
      s.acc.v1 = fma(p0, x0.v1, s.acc.v1);
      s.acc.v2 = fma(p0, x0.v2, s.acc.v2);
      s.acc.v3 = fma(p0, x0.v3, s.acc.v3);
    }
    if (ok1) {
      const float p1 = simd_broadcast(p, 1u);
      s.l = s.l + p1;
      s.acc.v0 = fma(p1, x1.v0, s.acc.v0);
      s.acc.v1 = fma(p1, x1.v1, s.acc.v1);
      s.acc.v2 = fma(p1, x1.v2, s.acc.v2);
      s.acc.v3 = fma(p1, x1.v3, s.acc.v3);
    }
    return;
  }
  if (ok0) tf_mla4_update(s, simd_broadcast(w, 0u), x0);
  if (ok1) tf_mla4_update(s, simd_broadcast(w, 1u), x1);
}

__attribute__((always_inline)) inline float4 tf_mla4_rot4(float4 v, const device float* cs, uint pr0) {
  const float c0 = cs[pr0], s0 = cs[32u + pr0];
  const float c1 = cs[pr0 + 1u], s1 = cs[32u + pr0 + 1u];
  return float4(fma(v.x, c0, v.y * s0), fma(v.y, c0, -(v.x * s0)),
                fma(v.z, c1, v.w * s1), fma(v.w, c1, -(v.z * s1)));
}

template <typename T, bool SPLIT>
inline void tf_attn_mla4_row(const device uint4* Q, const device uint4* W, const device uint4* C,
                             const device int* I, const device TfAttnSgmmMeta* M, const device float* SK,
                             const device float* CS, device T* O, device float* PARTS, constant TfAttnSgmmArgs& a,
                             uint3 tg, uint tid, uint sg, uint lane, threadgroup TfMla4Shared& sh) {
  const uint r = tg.x;
  const uint h = tg.y * 4u + sg;
  if (r >= a.rows || tg.y * 4u >= a.heads) return;
  const bool live_h = (h < a.heads);

  const TfAttnSgmmMeta m = M[r];
  const int win_lo = max(max(m.pos - int(TF_SGMM_WIN) + 1, 0), m.wlo);
  const uint win_cnt = m.pos >= win_lo ? uint(m.pos - win_lo + 1) : 0u;
  const uint ncomp = m.ncomp > 0 ? uint(m.ncomp) : 0u;
  const uint total = win_cnt + ncomp;
  const uint splits = SPLIT ? max(a.splits, 1u) : 1u;
  const uint split = SPLIT ? tg.z : 0u;
  const uint per = (total + splits - 1u) / splits;
  const uint j_begin = split * per;
  const uint j_end = min(total, j_begin + per);

  TfMla4Vec q = TfMla4Vec{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  if (live_h) {
    const ulong qat = (ulong(r) * a.heads + h) * (TF_SGMM_D / 8u) + 2u * lane;
    q = tf_mla4_unpack(Q[qat], Q[qat + 1u]);
  }
  TfMla4Acc s;
  s.m = TF_SGMM_NEG;
  s.l = 0.0f;
  s.acc = TfMla4Vec{float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

  uint split_valid = 0u;
  const uint w_idx = tid & 63u;
  const uint u0 = tid >> 6u;
  const uint u1 = u0 + 2u;

  for (uint j0 = j_begin; j0 < j_end; j0 += 4u) {
    if (sg == 0u) {
      int src = -1;
      ulong off = 0ul;
      if (lane < 4u) {
        const uint slot = j0 + lane;
        if (slot < j_end) {
          if (slot < win_cnt) {
            const int t = win_lo + int(slot);
            const uint wrow = uint(m.wofs + (m.wbase < 0 ? (t & int(TF_SGMM_WIN - 1u)) : (t - m.wbase)));
            src = 0;
            off = ulong(wrow) * 64ul;
          } else {
            const uint j = slot - win_cnt;
            const int idx = I[ulong(r) * TF_SGMM_SEL + j];
            if (idx >= 0) {
              src = 1;
              off = ulong(uint(m.cofs + idx)) * 64ul;
            }
          }
        }
        sh.ksrc[lane] = src;
        sh.koff[lane] = off;
      }
      const uint vm = uint(simd_vote::vote_t(simd_ballot(src >= 0))) & 0xFu;
      if (lane == 0u) sh.valid_mask = vm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint vm = sh.valid_mask;
    if (vm == 0u) continue;
    split_valid = 1u;

    if ((vm >> u0) & 1u) {
      const int s0 = sh.ksrc[u0];
      sh.kbuf[u0][w_idx] = (s0 == 0) ? W[sh.koff[u0] + w_idx] : C[sh.koff[u0] + w_idx];
    }
    if ((vm >> u1) & 1u) {
      const int s1 = sh.ksrc[u1];
      sh.kbuf[u1][w_idx] = (s1 == 0) ? W[sh.koff[u1] + w_idx] : C[sh.koff[u1] + w_idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (live_h) {
      if (vm & 3u) tf_mla4_pair(s, q, sh.kbuf[0], (vm & 1u) != 0u, sh.kbuf[1], (vm & 2u) != 0u, a.scale, lane);
      if (vm & 12u) tf_mla4_pair(s, q, sh.kbuf[2], (vm & 4u) != 0u, sh.kbuf[3], (vm & 8u) != 0u, a.scale, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!live_h) return;

  if (SPLIT) {
    const ulong base_head = (ulong(r) * splits + split) * a.heads + h;
    device float* hp = PARTS + base_head * TF_SGMM_PART_STRIDE;
    if (lane == 0u) {
      hp[0] = split_valid != 0u ? s.m : -INFINITY;
      hp[1] = split_valid != 0u ? s.l : 0.0f;
    }
    if (split_valid != 0u) {
      device float* dst = hp + 2u + 16u * lane;
      *(device float4*)(dst + 0u) = s.acc.v0;
      *(device float4*)(dst + 4u) = s.acc.v1;
      *(device float4*)(dst + 8u) = s.acc.v2;
      *(device float4*)(dst + 12u) = s.acc.v3;
    }
    return;
  }

  const float sink = SK[h];
  const float top = sink > s.m ? sink : s.m;
  const float af = precise::exp(s.m - top);
  const float e = precise::exp(sink - top);
  const float den = fma(s.l, af, e);
  float4 x0 = (s.acc.v0 * af) / den;
  float4 x1 = (s.acc.v1 * af) / den;
  float4 x2 = (s.acc.v2 * af) / den;
  float4 x3 = (s.acc.v3 * af) / den;
  if (lane >= 28u) {
    const device float* cs = CS + ulong(m.pos + m.rope) * 64ul;
    const uint pr0 = 8u * (lane - 28u);
    x0 = tf_mla4_rot4(x0, cs, pr0);
    x1 = tf_mla4_rot4(x1, cs, pr0 + 2u);
    x2 = tf_mla4_rot4(x2, cs, pr0 + 4u);
    x3 = tf_mla4_rot4(x3, cs, pr0 + 6u);
  }
  device T* out = O + (ulong(r) * a.heads + h) * TF_SGMM_D + 16u * lane;
  if constexpr (is_same_v<T, bfloat>) {
    *(device bfloat4*)(out + 0u) = bfloat4(x0);
    *(device bfloat4*)(out + 4u) = bfloat4(x1);
    *(device bfloat4*)(out + 8u) = bfloat4(x2);
    *(device bfloat4*)(out + 12u) = bfloat4(x3);
  } else {
    *(device float4*)(out + 0u) = x0;
    *(device float4*)(out + 4u) = x1;
    *(device float4*)(out + 8u) = x2;
    *(device float4*)(out + 12u) = x3;
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_mla4_bf16(
    const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]],
    const device int* I [[buffer(3)]], const device TfAttnSgmmMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device bfloat* O [[buffer(7)]],
    constant TfAttnSgmmArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfMla4Shared sh;
  tf_attn_mla4_row<bfloat, false>(Q, W, C, I, M, SK, CS, O, nullptr, a, tg, tid, sg, lane, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_mla4_segs_bf16(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnSgmmMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device bfloat* O [[buffer(7)]], constant TfAttnSgmmArgs& a [[buffer(8)]],
    const device TfDsv41Seg* SG [[buffer(9)]], const device int* RS [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfMla4Shared sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_mla4_row<bfloat, false>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O,
                                  nullptr, a, tg, tid, sg, lane, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_mla4_part(
    const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]],
    const device int* I [[buffer(3)]], const device TfAttnSgmmMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device float* PARTS [[buffer(7)]],
    constant TfAttnSgmmArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfMla4Shared sh;
  tf_attn_mla4_row<float, true>(Q, W, C, I, M, SK, CS, nullptr, PARTS, a, tg, tid, sg, lane, sh);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_mla4_part_segs(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]],
    const device TfAttnSgmmMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],
    const device float* CS [[buffer(6)]], device float* PARTS [[buffer(7)]], constant TfAttnSgmmArgs& a [[buffer(8)]],
    const device TfDsv41Seg* SG [[buffer(9)]], const device int* RS [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfMla4Shared sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_mla4_row<float, true>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS,
                                nullptr, PARTS, a, tg, tid, sg, lane, sh);
}

#if TF_SGMM_HAS_NAX
// Metal 4.1 NAX Flash CSA2 Attention (prompt prefill: 16 heads/TG, 128-key blocks, 5.6 KiB TG SRAM -> 4+ TGs/core!).
// Grid: (rows, heads / 16, 1), TG: (128, 1, 1) (4 simdgroups).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_nax_bf16(
    const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]],
    const device int* I [[buffer(3)]], const device TfAttnSgmmMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device bfloat* O [[buffer(7)]],
    constant TfAttnSgmmArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr int D = 512;
  constexpr int BK = 128;
  constexpr int RING = 1 << 30;

  const uint r = tg.x;
  const uint hg = tg.y;
  const uint h_base = hg * 16u;
  if (r >= a.rows || h_base + 16u > a.heads) return;

  const uint qq = sg;
  const uint tid = sg * 32u + lane;
  const short qid = short(lane >> 2u);
  const short fm = short((qid & 4) | ((lane >> 1u) & 3u));
  const short fn = short(((qid & 2) | (lane & 1u)) * 4);
  const bool row_writer = (lane & 9u) == 0u;

  threadgroup int   sel[2][BK];
  threadgroup float red_max[4][16];
  threadgroup float red_sum[4][16];
  threadgroup half  p_tg[BK / 16][32 * 8];

  const device bfloat* Q_bf = reinterpret_cast<const device bfloat*>(Q);
  const device bfloat* W_bf = reinterpret_cast<const device bfloat*>(W);
  const device bfloat* C_bf = reinterpret_cast<const device bfloat*>(C);
  auto krow = [&](int s) -> const device bfloat* {
    return (s & RING) != 0 ? (W_bf + ulong(s & ~RING) * ulong(D)) : (C_bf + ulong(max(s, 0)) * ulong(D));
  };

  const TfAttnSgmmMeta m = M[r];
  const int win_lo = max(max(m.pos - int(TF_SGMM_WIN) + 1, 0), m.wlo);
  const uint win_cnt = m.pos >= win_lo ? uint(m.pos - win_lo + 1) : 0u;
  const uint ncomp = m.ncomp > 0 ? uint(m.ncomp) : 0u;
  const uint total = win_cnt + ncomp;

  constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroup> qk_op;
  constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroup> pv_op;

  auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto sc = qk_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
  auto pa = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto pb = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
  auto o0 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
  auto o1 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
  auto o2 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
  auto o3 = pv_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

  const uint h0 = h_base + uint(fm);
  float m_run[2] = { SK[h0], SK[h0 + 8u] };
  float l_run[2] = { 1.0f, 1.0f };
  const device bfloat* qr0 = Q_bf + (ulong(r) * a.heads + h0) * ulong(D) + uint(fn);
  const device bfloat* qr1 = qr0 + 8u * D;

  const uint nb = (total + uint(BK) - 1u) / uint(BK);
  for (uint b = 0u; b < nb; ++b) {
    const uint sb = b & 1u;
    const uint slot = b * uint(BK) + tid;
    int s = -1;
    if (slot < total) {
      if (slot < win_cnt) {
        const int t = win_lo + int(slot);
        const uint wrow = uint(m.wofs + (m.wbase < 0 ? (t & int(TF_SGMM_WIN - 1u)) : (t - m.wbase)));
        s = int(wrow) | RING;
      } else {
        const int idx = I[ulong(r) * TF_SGMM_SEL + (slot - win_cnt)];
        if (idx >= 0) s = int(uint(m.cofs + idx));
      }
    }
    sel[sb][tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. S = Q K^T (16 heads x 32 keys per simdgroup)
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) sc[e] = 0.0f;
    if (simd_any(sel[sb][qq * 32u + lane] >= 0)) {
      const device bfloat* kr[2][2];
      #pragma clang loop unroll(full)
      for (short tn = 0; tn < 2; ++tn)
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i)
          kr[tn][i] = krow(sel[sb][qq * 32u + uint(tn) * 16u + uint(fm) + uint(i) * 8u]) + uint(fn);
      _Pragma("clang loop unroll_count(4)")
      for (short kk = 0; kk < D; kk += 16) {
        const bfloat4 a0 = *(const device bfloat4*)(qr0 + kk);
        const bfloat4 a1 = *(const device bfloat4*)(qr1 + kk);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) { qa[j] = a0[j]; qa[4 + j] = a1[j]; }
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
          #pragma clang loop unroll(full)
          for (short i = 0; i < 2; ++i) {
            const bfloat4 kv = *(const device bfloat4*)(kr[tn][i] + kk);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv[j];
          }
        qk_op.run(qa, kb, sc);
      }
    }

    // 2. Online softmax max across the 4 simdgroups
    bool ok[2][4];
    #pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn)
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j)
        ok[tn][j] = sel[sb][qq * 32u + uint(tn) * 16u + uint(fn) + uint(j)] >= 0;
    float bmx[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      float mx = -INFINITY;
      #pragma clang loop unroll(full)
      for (short tn = 0; tn < 2; ++tn)
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j)
          if (ok[tn][j]) mx = max(mx, a.scale * float(sc[tn * 8 + i * 4 + j]));
      mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
      mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
      bmx[i] = mx;
    }
    if (row_writer) {
      red_max[sg][fm] = bmx[0];
      red_max[sg][fm + 8] = bmx[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mnew[2], alpha[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const int rr = fm + i * 8;
      const float bm = max(max(red_max[0][rr], red_max[1][rr]), max(red_max[2][rr], red_max[3][rr]));
      mnew[i] = max(m_run[i], bm);
      alpha[i] = precise::exp(m_run[i] - mnew[i]);
      m_run[i] = mnew[i];
    }

    // 3. P = exp(scale * s - mnew) as f16 into p_tg + row sums
    float rs[2] = { 0.0f, 0.0f };
    #pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn) {
      vec<half, 8> hv;
      #pragma clang loop unroll(full)
      for (short i = 0; i < 2; ++i)
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const float e = ok[tn][j] ? precise::exp(a.scale * float(sc[tn * 8 + i * 4 + j]) - mnew[i]) : 0.0f;
          hv[i * 4 + j] = half(e);
          rs[i] += e;
        }
      *(threadgroup vec<half, 8>*)(&p_tg[qq * 2u + uint(tn)][lane * 8u]) = hv;
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      rs[i] += simd_shuffle_xor(rs[i], ushort(1));
      rs[i] += simd_shuffle_xor(rs[i], ushort(8));
    }
    if (row_writer) {
      red_sum[sg][fm] = rs[0];
      red_sum[sg][fm + 8] = rs[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const int rr = fm + i * 8;
      l_run[i] = l_run[i] * alpha[i] + (((red_sum[0][rr] + red_sum[1][rr]) + red_sum[2][rr]) + red_sum[3][rr]);
    }

    // 4. O = O * alpha + P V (128 output dims per simdgroup)
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) {
      const float al = alpha[(e >> 2) & 1];
      o0[e] *= al; o1[e] *= al; o2[e] *= al; o3[e] *= al;
    }
    for (short ks = 0; ks < BK / 16; ++ks) {
      if (!simd_any(sel[sb][uint(ks) * 16u + (lane & 15u)] >= 0)) continue;
      const vec<half, 8> hv = *(const threadgroup vec<half, 8>*)(&p_tg[ks][lane * 8u]);
      #pragma clang loop unroll(full)
      for (short e = 0; e < 8; ++e) pa[e] = hv[e];
      const device bfloat* v0 = krow(sel[sb][uint(ks) * 16u + uint(fm)]) + qq * 128u + uint(fn);
      const device bfloat* v1 = krow(sel[sb][uint(ks) * 16u + uint(fm) + 8u]) + qq * 128u + uint(fn);
      #define TF_NAX_PV_STEP(OO, NP) do { \
        for (short tn = 0; tn < 2; ++tn) { \
          const bfloat4 x0 = *(const device bfloat4*)(v0 + (NP) * 32 + tn * 16); \
          const bfloat4 x1 = *(const device bfloat4*)(v1 + (NP) * 32 + tn * 16); \
          for (short j = 0; j < 4; ++j) { pb[tn * 8 + j] = x0[j]; pb[tn * 8 + 4 + j] = x1[j]; } \
        } \
        pv_op.run(pa, pb, OO); \
      } while (0)
      TF_NAX_PV_STEP(o0, 0);
      TF_NAX_PV_STEP(o1, 1);
      TF_NAX_PV_STEP(o2, 2);
      TF_NAX_PV_STEP(o3, 3);
      #undef TF_NAX_PV_STEP
    }
  }

  // 5. Epilogue: O / l + exact CS inverse RoPE on dims 448..511
  const float inv[2] = { 1.0f / l_run[0], 1.0f / l_run[1] };
  const device float* cs_row = CS + ulong(m.pos + m.rope) * 64ul;
  #define TF_NAX_STORE(OO, NP) do { \
    for (short e = 0; e < 16; e += 2) { \
      const short i = (e >> 2) & 1, tn = e >> 3, j = e & 3; \
      const uint d = qq * 128u + uint(NP) * 32u + uint(tn) * 16u + uint(fn) + uint(j); \
      const uint h = h0 + uint(i) * 8u; \
      float x0 = OO[e] * inv[i], x1 = OO[e + 1] * inv[i]; \
      if (d >= 448u) { \
        const uint pr = (d - 448u) >> 1u; \
        const float cc = cs_row[pr], sn = cs_row[32u + pr]; \
        const float ne = fma(x0, cc, x1 * sn); \
        const float no = fma(x1, cc, -(x0 * sn)); \
        x0 = ne; x1 = no; \
      } \
      device bfloat* dst = O + (ulong(r) * a.heads + h) * ulong(D) + d; \
      dst[0] = bfloat(x0); \
      dst[1] = bfloat(x1); \
    } \
  } while (0)
  TF_NAX_STORE(o0, 0);
  TF_NAX_STORE(o1, 1);
  TF_NAX_STORE(o2, 2);
  TF_NAX_STORE(o3, 3);
  #undef TF_NAX_STORE
}
#endif
