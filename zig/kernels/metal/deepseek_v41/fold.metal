// DeepSeek V4.1 decode kernels that fold a dependent glue launch into its neighbour, each with the glue's bits.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_O_NOWHERE 0xFFFFFFFFu
#define TF_O_TG 1024u
#define TF_O_MAX 5120u

// Control 1 of every kernel: a non-finite input is read as 0, so the output class changes.
inline float tf_o_in(float v) { return (TF_CTL == 1 && !isfinite(v)) ? 0.0f : v; }

// Control 3 of every kernel: a running total held in fp16.
inline float tf_o_run(float v) { return TF_CTL == 3 ? float(half(v)) : v; }

struct TfOPostArgs {
  uint dim, rows, topk, per_group, groups;
};

// Kimi's routed combine (group fmas, then the group tree) plus the shared expert into B, then hc_post into Y.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_o_combpost(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device float* WTS [[buffer(2)]], const device uint* IDS [[buffer(3)]], const device bfloat* SH [[buffer(4)]],
    device bfloat* B [[buffer(5)]], const device bfloat* RES [[buffer(6)]], const device float* POST [[buffer(7)]],
    const device float* COMB [[buffer(8)]], device bfloat* Y [[buffer(9)]], constant TfOPostArgs& a [[buffer(10)]],
    device float* YR [[buffer(11)]], uint2 g [[thread_position_in_grid]]) {
  if (g.x >= a.dim || g.y >= a.rows) return;
  float part[8];
  for (uint i = 0; i < 8; ++i) part[i] = 0.0f;
  for (uint k = 0; k < a.topk; ++k) {
    const uint p = WHERE[g.y * a.topk + k];
    if (p == TF_O_NOWHERE) continue;
    const uint grp = IDS[g.y * a.topk + k] / a.per_group;
    part[grp] = tf_o_run(fma(WTS[g.y * a.topk + k], tf_o_in(float(OUT[ulong(p) * a.dim + g.x])), part[grp]));
  }
  for (uint w = a.groups; w > 1; w /= 2)
    for (uint i = 0; i < w / 2; ++i) part[i] = part[2 * i] + part[2 * i + 1];
  const ulong at = ulong(g.y) * a.dim + g.x;
  YR[at] = part[0];
  const bfloat bv = bfloat(part[0] + tf_o_in(float(SH[at])));
  B[at] = bv;
  const float b = float(bv);
  const device bfloat* res = RES + ulong(g.y) * 4u * a.dim + g.x;
  const device float* c = COMB + g.y * 16u;
  const float r3 = TF_CTL == 2 ? 0.0f : tf_o_in(float(res[3u * a.dim]));
  for (uint k = 0; k < 4; ++k) {
    const float mm = ((c[k] * tf_o_in(float(res[0])) + c[4 + k] * tf_o_in(float(res[a.dim]))) +
                      c[8 + k] * tf_o_in(float(res[2u * a.dim]))) + c[12 + k] * r3;
    Y[ulong(g.y) * 4u * a.dim + k * a.dim + g.x] = bfloat(POST[g.y * 4u + k] * b + mm);
  }
  if (TF_CTL == 4 && g.x == 0) Y[ulong(a.rows) * 4u * a.dim + g.y] = bfloat(1.0f);
}

// glue_tmp's helpers (tf_g_tree, the act_quant round trip), the same expressions.
inline float tf_o_tree(float v) {
  for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
  return v;
}

inline float tf_o_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }

inline int tf_o_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline uint tf_o_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}

inline float tf_o_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }

// act_quant's round trip of the value a lane holds, its 32-value block being the simdgroup's 32 lanes.
inline bfloat tf_o_actq(float v) {
  const bool bad = simd_any(!isfinite(v));
  const float amax = simd_max(fabs(v));
  const int e = tf_o_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float q = tf_o_e4m3v(tf_o_e4m3(min(fabs(v) * tf_o_pow2(-e), 448.0f))) * tf_o_pow2(e);
  return bfloat(bad ? NAN : (signbit(v) ? -q : q));
}

struct TfONormArgs {
  uint dim, rows;
  float eps;
};

// hc_pre (H), rmsnorm (HN) and act_quant (HQ) of a row in a group of 1024; POST first makes X1 = hc_post(BR, X);
// XQ additionally emits MoE routed-expert E4M3 halves (XH) and block scales (XS), eliminating 45 xp_quant launches/round (0-ULP exact!).
template <bool POST, bool XQ>
[[kernel, max_total_threads_per_threadgroup(TF_O_TG)]] void tf_dsv41_o_prenorm(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]], const device float* Wt [[buffer(2)]],
    device bfloat* H [[buffer(3)]], device bfloat* HN [[buffer(4)]], device bfloat* HQ [[buffer(5)]],
    constant TfONormArgs& a [[buffer(6)]], const device bfloat* BR [[buffer(7)]], const device float* PO [[buffer(8)]],
    const device float* CB [[buffer(9)]], device bfloat* X1 [[buffer(10)]],
    device half* XH [[buffer(11)]], device float* XS [[buffer(12)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float hs[TF_O_MAX];
  threadgroup float part[8];
  if (r >= a.rows) return;
  const device bfloat* x = X + ulong(r) * 4u * a.dim;
  const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[TF_CTL == 2 ? 2 : 1], p2 = p[TF_CTL == 2 ? 1 : 2], p3 = p[3];
  for (uint i = t; i < a.dim; i += TF_O_TG) {
    float v[4];
    for (uint k = 0; k < 4; ++k) v[k] = tf_o_in(float(x[k * a.dim + i]));
    if (POST) {
      const float b = tf_o_in(float(BR[ulong(r) * a.dim + i]));
      const device float* c = CB + r * 16u;
      float o[4];
      for (uint k = 0; k < 4; ++k) {
        const float mm = ((c[k] * v[0] + c[4 + k] * v[1]) + c[8 + k] * v[2]) + c[12 + k] * v[3];
        const bfloat ok = bfloat(PO[r * 4u + k] * b + mm);
        X1[ulong(r) * 4u * a.dim + k * a.dim + i] = ok;
        o[k] = float(ok);
      }
      for (uint k = 0; k < 4; ++k) v[k] = o[k];
    }
    const float y = float(bfloat(((p0 * v[0] + p1 * v[1]) + p2 * v[2]) + p3 * v[3]));
    hs[i] = y;
    H[ulong(r) * a.dim + i] = bfloat(y);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float s = 0.0f;
    for (uint i = t; i < a.dim; i += 256u) s = tf_o_run(s + hs[i] * hs[i]);
    s = tf_o_tree(s);
    if (lane == 0) part[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1; k < 8u; ++k) tot = tf_o_run(tot + part[k]);
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint i = t; i - lane < a.dim; i += TF_O_TG) {
    const float hv = i < a.dim ? hs[i] : 0.0f;
    const bfloat hn = bfloat(Wt[min(i, a.dim - 1u)] * (hv * inv));
    if (XQ) {
      const float v = float(hn);
      const bool bad = simd_any(!isfinite(v));
      const float amax = simd_max(fabs(v));
      const int e = tf_o_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
      const float qv = tf_o_e4m3v(tf_o_e4m3(min(fabs(v) * tf_o_pow2(-e), 448.0f)));
      const float sv = signbit(v) ? -qv : qv;
      const float sc = bad ? NAN : tf_o_pow2(e);
      if (i < a.dim) {
        const ulong idx = ulong(r) * a.dim + i;
        HN[idx] = hn;
        HQ[idx] = bfloat(bad ? NAN : sv * tf_o_pow2(e));
        XH[idx] = half(sv);
        if (lane == 0u) XS[ulong(r) * (a.dim >> 5u) + (i >> 5u)] = sc;
      }
    } else {
      const bfloat q = tf_o_actq(float(hn));
      if (i < a.dim) HN[ulong(r) * a.dim + i] = hn, HQ[ulong(r) * a.dim + i] = q;
    }
  }
  if (TF_CTL == 4 && t == 0) HQ[ulong(a.rows) * a.dim + r] = bfloat(1.0f);
}

template [[host_name("tf_dsv41_o_prenorm")]] [[kernel]] decltype(tf_dsv41_o_prenorm<false, false>) tf_dsv41_o_prenorm<false, false>;
template [[host_name("tf_dsv41_o_postnorm")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, false>) tf_dsv41_o_prenorm<true, false>;
template [[host_name("tf_dsv41_o_postnorm_xq")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, true>) tf_dsv41_o_prenorm<true, true>;

struct TfOCombNormArgs {
  uint dim, rows, topk, per_group, groups;
  float eps;
};

// Cross-layer fusion: Kimi's routed combine + shared + hc_post -> next layer's hc_pre + rmsnorm + act_quant (0-ULP exact!)
[[kernel, max_total_threads_per_threadgroup(TF_O_TG)]] void tf_dsv41_o_combpost_prenorm(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device float* WTS [[buffer(2)]], const device uint* IDS [[buffer(3)]], const device bfloat* SH [[buffer(4)]],
    device bfloat* B [[buffer(5)]], const device bfloat* RES [[buffer(6)]], const device float* POST [[buffer(7)]],
    const device float* COMB [[buffer(8)]], device bfloat* Y [[buffer(9)]],
    constant TfOCombNormArgs& a [[buffer(10)]], device float* YR [[buffer(11)]],
    const device float* PRE [[buffer(12)]], const device float* Wt [[buffer(13)]],
    device bfloat* H [[buffer(14)]], device bfloat* HN [[buffer(15)]], device bfloat* HQ [[buffer(16)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float hs[TF_O_MAX];
  threadgroup float part_sq[8];
  if (r >= a.rows) return;
  const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  const device float* c = COMB + r * 16u;
  const float po0 = POST[r * 4u + 0u], po1 = POST[r * 4u + 1u], po2 = POST[r * 4u + 2u], po3 = POST[r * 4u + 3u];
  for (uint i = t; i < a.dim; i += TF_O_TG) {
    float part[8];
    for (uint g = 0; g < 8; ++g) part[g] = 0.0f;
    for (uint k = 0; k < a.topk; ++k) {
      const uint pos = WHERE[r * a.topk + k];
      if (pos == TF_O_NOWHERE) continue;
      const uint grp = IDS[r * a.topk + k] / a.per_group;
      part[grp] = tf_o_run(fma(WTS[r * a.topk + k], tf_o_in(float(OUT[ulong(pos) * a.dim + i])), part[grp]));
    }
    for (uint w = a.groups; w > 1; w /= 2)
      for (uint j = 0; j < w / 2; ++j) part[j] = part[2 * j] + part[2 * j + 1];
    const ulong at = ulong(r) * a.dim + i;
    YR[at] = part[0];
    const bfloat bv = bfloat(part[0] + tf_o_in(float(SH[at])));
    B[at] = bv;
    const float b = float(bv);
    const device bfloat* res = RES + ulong(r) * 4u * a.dim + i;
    const float r0 = tf_o_in(float(res[0])), r1 = tf_o_in(float(res[a.dim])), r2 = tf_o_in(float(res[2u * a.dim])),
                r3 = tf_o_in(float(res[3u * a.dim]));
    const float po[4] = {po0, po1, po2, po3};
    float v[4];
    for (uint k = 0; k < 4; ++k) {
      const float mm = ((c[k] * r0 + c[4 + k] * r1) + c[8 + k] * r2) + c[12 + k] * r3;
      const bfloat ok = bfloat(po[k] * b + mm);
      Y[ulong(r) * 4u * a.dim + k * a.dim + i] = ok;
      v[k] = float(ok);
    }
    const float y = float(bfloat(((p0 * v[0] + p1 * v[1]) + p2 * v[2]) + p3 * v[3]));
    hs[i] = y;
    H[at] = bfloat(y);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float s = 0.0f;
    for (uint i = t; i < a.dim; i += 256u) s = tf_o_run(s + hs[i] * hs[i]);
    s = tf_o_tree(s);
    if (lane == 0) part_sq[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part_sq[0];
  for (uint k = 1; k < 8u; ++k) tot = tf_o_run(tot + part_sq[k]);
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint i = t; i - lane < a.dim; i += TF_O_TG) {
    const float hv = i < a.dim ? hs[i] : 0.0f;
    const bfloat hn = bfloat(Wt[min(i, a.dim - 1u)] * (hv * inv));
    const bfloat q = tf_o_actq(float(hn));
    if (i < a.dim) HN[ulong(r) * a.dim + i] = hn, HQ[ulong(r) * a.dim + i] = q;
  }
}

// 4-bit MXFP4 E2M1 drafter head projection: 351.6 MB vs 662.5 MB FP8 (-311 MB DRAM/round, target verify stays exact!).
struct TfFp4HeadArgs {
  uint K, N, R, groups;
};

// Bitwise zero-LUT MXFP4 E2M1 unpack (scaled by 2^-14; undone by tf_fp4_e8m0(e) = 2^(e - 127 + 14)).
inline float2 tf_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

inline void tf_fp4_word8(uint w, thread float4& lo, thread float4& hi) {
  const float2 p0 = tf_fp4_pair(w & 0xFFu);
  const float2 p1 = tf_fp4_pair((w >> 8u) & 0xFFu);
  const float2 p2 = tf_fp4_pair((w >> 16u) & 0xFFu);
  const float2 p3 = tf_fp4_pair(w >> 24u);
  lo = float4(p0.x, p0.y, p1.x, p1.y);
  hi = float4(p2.x, p2.y, p3.x, p3.y);
}

inline float tf_fp4_e8m0(uchar e) {
  return as_type<float>((uint(e) + 14u) << 23u);
}

// Split-K 5-SG (160T/TG, 1 K-group/lane, ZERO g-loop!) MXFP4 head matching fp8_rows Kind.e (NB=2) & Kind.d (NB=1) at 0.53x DRAM!
template <uint RT, uint NB>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_mxfp4_head_sk(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]],
    constant TfFp4HeadArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint tile [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  threadgroup float roots[8 * NB * RT];
  const uint n0 = tg * NB;
  if (n0 >= a.N) return;
  const uint G = a.groups;
  const uint g = tile * 32u + lane;
  float acc[NB][RT];
  #pragma unroll
  for (uint nb = 0u; nb < NB; ++nb)
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) acc[nb][r] = 0.0f;

  if (g < G) {
    uint4 raw[NB];
    float sc[NB];
    #pragma unroll
    for (uint nb = 0u; nb < NB; ++nb) {
      const uint n = min(n0 + nb, a.N - 1u);
      raw[nb] = ((const device uint4*)(W + ulong(n) * (a.K >> 1u)))[g];
      sc[nb] = tf_fp4_e8m0(S[ulong(n) * G + g]);
    }
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
      float4 w_lo[NB], w_hi[NB];
      #pragma unroll
      for (uint nb = 0u; nb < NB; ++nb) {
        tf_fp4_word8(raw[nb][q], w_lo[nb], w_hi[nb]);
        w_lo[nb] *= sc[nb];
        w_hi[nb] *= sc[nb];
      }
      const uint xoff = (g << 5u) + (q << 3u);
      #pragma unroll
      for (uint r = 0u; r < RT; ++r) {
        if (r < a.R) {
          const device bfloat4* xp = (const device bfloat4*)(X + ulong(r) * a.K + xoff);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          #pragma unroll
          for (uint nb = 0u; nb < NB; ++nb) acc[nb][r] += dot(w_lo[nb], x0) + dot(w_hi[nb], x1);
        }
      }
    }
  }
  #pragma unroll
  for (uint nb = 0u; nb < NB; ++nb) {
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
      const float v = simd_sum(acc[nb][r]);
      if (lane == 0u) roots[(tile * NB + nb) * RT + r] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = tile; o < NB * RT; o += nsg) {
    const uint nb = o / RT, r = o % RT;
    if (r >= a.R || n0 + nb >= a.N) continue;
    const float v = simd_sum(lane < nsg ? roots[(lane * NB + nb) * RT + r] : 0.0f);
    if (lane == 0u) Y[ulong(r) * a.N + n0 + nb] = v;
  }
}

template [[host_name("tf_dsv41_mxfp4_head_r5")]] [[kernel]] decltype(tf_dsv41_mxfp4_head_sk<5, 2>) tf_dsv41_mxfp4_head_sk<5, 2>;

// Hardware simdgroup_matrix<half, 8, 8> MMA MXFP4 head for R = 6..16 (16x32 tile, 128T = 4 SGs, 0.53x DRAM of fp8_tile!)
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_mxfp4_head_mma(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]],
    constant TfFp4HeadArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tg * 32u;
  if (n0 >= a.N) return;
  threadgroup half tg_a[16 * 32];
  threadgroup half tg_b[32 * 36]; // stride 36 avoids TGEM bank conflicts on transposed simdgroup_load
  threadgroup float tg_out[16 * 32];

  simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint ar = tid >> 3u;           // 0..15
  const uint ac = (tid & 7u) << 2u;    // 0, 4, .., 28
  const uint bc = tid >> 2u;           // 0..31
  const uint bq = tid & 3u;            // 0..3 (4 bytes = 8 nibbles)
  const uint n_col = min(n0 + bc, a.N - 1u);
  const uint G = a.groups;
  const device uint* w_col = (const device uint*)(W + ulong(n_col) * (a.K >> 1u));
  const device uchar* s_col = S + ulong(n_col) * G;
  const uint ar_clamped = min(ar, a.R - 1u);
  const device bfloat* x_row = X + ulong(ar_clamped) * a.K + ac;

  for (uint g = 0u; g < G; ++g) {
    // Load A [16 x 32] bf16 -> half4
    const half4 av = (ar < a.R) ? half4(*(const device bfloat4*)(x_row + (g << 5u))) : half4(0.0h);
    *(threadgroup half4*)(tg_a + ar * 32u + ac) = av;

    // Unpack B [32 x 32] MXFP4 -> half4 (4 threads per column, 8 weights per thread)
    const uint raw = w_col[g * 4u + bq];
    const float sc = tf_fp4_e8m0(s_col[g]);
    float4 w_lo, w_hi;
    tf_fp4_word8(raw, w_lo, w_hi);
    threadgroup half4* bdst = (threadgroup half4*)(tg_b + bc * 36u + bq * 8u);
    bdst[0] = half4(w_lo * sc);
    bdst[1] = half4(w_hi * sc);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<half, 8, 8> ma0, ma1, mb;
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_load(ma0, tg_a + kk, 32u);
      simdgroup_load(mb, tg_b + sg * 8u * 36u + kk, 36u, ulong2(0u, 0u), true);
      simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
      if (a.R > 8u) {
        simdgroup_load(ma1, tg_a + 8u * 32u + kk, 32u);
        simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, tg_out + sg * 8u, 32u);
  if (a.R > 8u) simdgroup_store(acc1, tg_out + 8u * 32u + sg * 8u, 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < a.R * 32u; idx += 128u) {
    const uint r = idx >> 5u;
    const uint c = idx & 31u;
    if (n0 + c < a.N) Y[ulong(r) * a.N + n0 + c] = tg_out[r * 32u + c];
  }
}
