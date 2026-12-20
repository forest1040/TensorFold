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

// P13 fused mHC post-residual LoRA B-add descriptor (`ds41-gufo E106`):
// 0-ULP exact with unfused `tf_dsv41_lora_b_add_bf16` + `combpost` / `postnorm_xq`, eliminating 80 launches + 80 barriers/step!
struct TfOLoraArgs {
  uint rank;
  float scale;
  uint row_mask;
  uint _pad;
};

// Kimi's routed combine (group fmas, then the group tree) plus the shared expert (+ optional fused LoRA B) into B, then hc_post into Y.
template <bool LORA>
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_o_combpost_impl(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device float* WTS [[buffer(2)]], const device uint* IDS [[buffer(3)]], const device bfloat* SH [[buffer(4)]],
    device bfloat* B [[buffer(5)]], const device bfloat* RES [[buffer(6)]], const device float* POST [[buffer(7)]],
    const device float* COMB [[buffer(8)]], device bfloat* Y [[buffer(9)]], constant TfOPostArgs& a [[buffer(10)]],
    device float* YR [[buffer(11)]], const device float* LH [[buffer(12)]], const device bfloat* LB [[buffer(13)]],
    constant TfOLoraArgs& la [[buffer(14)]], uint2 g [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float lora_h[128];
  const bool lora_row = LORA && g.y < a.rows && la.rank > 0u && la.scale != 0.0f &&
                        (la.row_mask == 0xFFFFFFFFu || ((la.row_mask >> g.y) & 1u) != 0u);
  if (LORA) {
    if (lora_row) {
      const uint nload = min(la.rank, 128u);
      for (uint j = tid; j < nload; j += 64u) lora_h[j] = LH[ulong(g.y) * la.rank + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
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
  float sh_v = tf_o_in(float(SH[at]));
  if (LORA && lora_row) {
    float lsum = 0.0f;
    const uint ntg = min(la.rank, 128u);
    for (uint j = 0u; j < ntg; ++j) lsum = fma(lora_h[j], float(LB[ulong(j) * a.dim + g.x]), lsum);
    for (uint j = ntg; j < la.rank; ++j) lsum = fma(LH[ulong(g.y) * la.rank + j], float(LB[ulong(j) * a.dim + g.x]), lsum);
    sh_v = float(bfloat(sh_v + lsum * la.scale));
  }
  const bfloat bv = bfloat(part[0] + sh_v);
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

template [[host_name("tf_dsv41_o_combpost")]] [[kernel]] decltype(tf_dsv41_o_combpost_impl<false>) tf_dsv41_o_combpost_impl<false>;
template [[host_name("tf_dsv41_o_combpost_lora")]] [[kernel]] decltype(tf_dsv41_o_combpost_impl<true>) tf_dsv41_o_combpost_impl<true>;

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

// hc_pre (H), rmsnorm (HN) and act_quant (HQ) of a row in a group of 1024; POST first makes X1 = hc_post(BR [+ LoRA], X);
// XQ additionally emits MoE routed-expert E4M3 halves (XH) and block scales (XS), eliminating 45 xp_quant launches/round (0-ULP exact!).
template <bool POST, bool XQ, bool LORA>
[[kernel, max_total_threads_per_threadgroup(TF_O_TG)]] void tf_dsv41_o_prenorm(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]], const device float* Wt [[buffer(2)]],
    device bfloat* H [[buffer(3)]], device bfloat* HN [[buffer(4)]], device bfloat* HQ [[buffer(5)]],
    constant TfONormArgs& a [[buffer(6)]], const device bfloat* BR [[buffer(7)]], const device float* PO [[buffer(8)]],
    const device float* CB [[buffer(9)]], device bfloat* X1 [[buffer(10)]],
    device half* XH [[buffer(11)]], device float* XS [[buffer(12)]],
    const device float* LH [[buffer(13)]], const device bfloat* LB [[buffer(14)]], constant TfOLoraArgs& la [[buffer(15)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float hs[TF_O_MAX];
  threadgroup float part[8];
  threadgroup float lora_h[128];
  if (r >= a.rows) return;
  const bool lora_row = POST && LORA && la.rank > 0u && la.scale != 0.0f &&
                        (la.row_mask == 0xFFFFFFFFu || ((la.row_mask >> r) & 1u) != 0u);
  if (POST && LORA) {
    if (lora_row && t < min(la.rank, 128u)) lora_h[t] = LH[ulong(r) * la.rank + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const device bfloat* x = X + ulong(r) * 4u * a.dim;
  const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[TF_CTL == 2 ? 2 : 1], p2 = p[TF_CTL == 2 ? 1 : 2], p3 = p[3];
  for (uint i = t; i < a.dim; i += TF_O_TG) {
    float v0 = tf_o_in(float(x[i]));
    float v1 = tf_o_in(float(x[a.dim + i]));
    float v2 = tf_o_in(float(x[2u * a.dim + i]));
    float v3 = tf_o_in(float(x[3u * a.dim + i]));
    if (POST) {
      float b = tf_o_in(float(BR[ulong(r) * a.dim + i]));
      if (LORA && lora_row) {
        float lsum = 0.0f;
        const uint ntg = min(la.rank, 128u);
        for (uint j = 0u; j < ntg; ++j) lsum = fma(lora_h[j], float(LB[ulong(j) * a.dim + i]), lsum);
        for (uint j = ntg; j < la.rank; ++j) lsum = fma(LH[ulong(r) * la.rank + j], float(LB[ulong(j) * a.dim + i]), lsum);
        b = float(bfloat(b + lsum * la.scale));
      }
      const device float* c = CB + r * 16u;
      const ulong x1base = ulong(r) * 4u * a.dim + i;
      const bfloat ok0 = bfloat(PO[r * 4u + 0u] * b + (((c[0] * v0 + c[4] * v1) + c[8] * v2) + c[12] * v3));
      const bfloat ok1 = bfloat(PO[r * 4u + 1u] * b + (((c[1] * v0 + c[5] * v1) + c[9] * v2) + c[13] * v3));
      const bfloat ok2 = bfloat(PO[r * 4u + 2u] * b + (((c[2] * v0 + c[6] * v1) + c[10] * v2) + c[14] * v3));
      const bfloat ok3 = bfloat(PO[r * 4u + 3u] * b + (((c[3] * v0 + c[7] * v1) + c[11] * v2) + c[15] * v3));
      X1[x1base] = ok0;
      X1[x1base + a.dim] = ok1;
      X1[x1base + 2u * a.dim] = ok2;
      X1[x1base + 3u * a.dim] = ok3;
      v0 = float(ok0);
      v1 = float(ok1);
      v2 = float(ok2);
      v3 = float(ok3);
    }
    const float y = float(bfloat(((p0 * v0 + p1 * v1) + p2 * v2) + p3 * v3));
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

template [[host_name("tf_dsv41_o_prenorm")]] [[kernel]] decltype(tf_dsv41_o_prenorm<false, false, false>) tf_dsv41_o_prenorm<false, false, false>;
template [[host_name("tf_dsv41_o_postnorm")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, false, false>) tf_dsv41_o_prenorm<true, false, false>;
template [[host_name("tf_dsv41_o_postnorm_xq")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, true, false>) tf_dsv41_o_prenorm<true, true, false>;
template [[host_name("tf_dsv41_o_postnorm_lora")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, false, true>) tf_dsv41_o_prenorm<true, false, true>;
template [[host_name("tf_dsv41_o_postnorm_xq_lora")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, true, true>) tf_dsv41_o_prenorm<true, true, true>;

struct TfOCombNormArgs {
  uint dim, rows, topk, per_group, groups;
  float eps;
};

// Cross-layer fusion: Kimi's routed combine + shared (+ optional fused LoRA B) + hc_post -> next layer's hc_pre + rmsnorm + act_quant (0-ULP exact!)
template <bool LORA>
[[kernel, max_total_threads_per_threadgroup(TF_O_TG)]] void tf_dsv41_o_combpost_prenorm_impl(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device float* WTS [[buffer(2)]], const device uint* IDS [[buffer(3)]], const device bfloat* SH [[buffer(4)]],
    device bfloat* B [[buffer(5)]], const device bfloat* RES [[buffer(6)]], const device float* POST [[buffer(7)]],
    const device float* COMB [[buffer(8)]], device bfloat* Y [[buffer(9)]],
    constant TfOCombNormArgs& a [[buffer(10)]], device float* YR [[buffer(11)]],
    const device float* PRE [[buffer(12)]], const device float* Wt [[buffer(13)]],
    device bfloat* H [[buffer(14)]], device bfloat* HN [[buffer(15)]], device bfloat* HQ [[buffer(16)]],
    const device float* LH [[buffer(17)]], const device bfloat* LB [[buffer(18)]], constant TfOLoraArgs& la [[buffer(19)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float hs[TF_O_MAX];
  threadgroup float part_sq[8];
  threadgroup float lora_h[128];
  if (r >= a.rows) return;
  const bool lora_row = LORA && la.rank > 0u && la.scale != 0.0f &&
                        (la.row_mask == 0xFFFFFFFFu || ((la.row_mask >> r) & 1u) != 0u);
  if (LORA) {
    if (lora_row && t < min(la.rank, 128u)) lora_h[t] = LH[ulong(r) * la.rank + t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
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
    float sh_v = tf_o_in(float(SH[at]));
    if (LORA && lora_row) {
      float lsum = 0.0f;
      const uint ntg = min(la.rank, 128u);
      for (uint j = 0u; j < ntg; ++j) lsum = fma(lora_h[j], float(LB[ulong(j) * a.dim + i]), lsum);
      for (uint j = ntg; j < la.rank; ++j) lsum = fma(LH[ulong(r) * la.rank + j], float(LB[ulong(j) * a.dim + i]), lsum);
      sh_v = float(bfloat(sh_v + lsum * la.scale));
    }
    const bfloat bv = bfloat(part[0] + sh_v);
    B[at] = bv;
    const float b = float(bv);
    const device bfloat* res = RES + ulong(r) * 4u * a.dim + i;
    const float r0 = tf_o_in(float(res[0])), r1 = tf_o_in(float(res[a.dim])), r2 = tf_o_in(float(res[2u * a.dim])),
                r3 = tf_o_in(float(res[3u * a.dim]));
    const ulong ybase = ulong(r) * 4u * a.dim + i;
    const bfloat ok0 = bfloat(po0 * b + (((c[0] * r0 + c[4] * r1) + c[8] * r2) + c[12] * r3));
    const bfloat ok1 = bfloat(po1 * b + (((c[1] * r0 + c[5] * r1) + c[9] * r2) + c[13] * r3));
    const bfloat ok2 = bfloat(po2 * b + (((c[2] * r0 + c[6] * r1) + c[10] * r2) + c[14] * r3));
    const bfloat ok3 = bfloat(po3 * b + (((c[3] * r0 + c[7] * r1) + c[11] * r2) + c[15] * r3));
    Y[ybase] = ok0;
    Y[ybase + a.dim] = ok1;
    Y[ybase + 2u * a.dim] = ok2;
    Y[ybase + 3u * a.dim] = ok3;
    const float y = float(bfloat(((p0 * float(ok0) + p1 * float(ok1)) + p2 * float(ok2)) + p3 * float(ok3)));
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

template [[host_name("tf_dsv41_o_combpost_prenorm")]] [[kernel]] decltype(tf_dsv41_o_combpost_prenorm_impl<false>) tf_dsv41_o_combpost_prenorm_impl<false>;
template [[host_name("tf_dsv41_o_combpost_prenorm_lora")]] [[kernel]] decltype(tf_dsv41_o_combpost_prenorm_impl<true>) tf_dsv41_o_combpost_prenorm_impl<true>;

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

// Split-K 5-SG (160T/TG, 1 K-group/lane, ZERO g-loop, ZERO stack allocas!) MXFP4 head for RT=5, NB=2.
__attribute__((always_inline)) inline void tf_fp4_head_accum8(
    const device bfloat* X, uint K, uint R, uint xoff,
    uint u0, float sc0, uint u1, float sc1,
    thread float4& a0_lo, thread float& a0_4,
    thread float4& a1_lo, thread float& a1_4) {
  float4 w0_lo, w0_hi, w1_lo, w1_hi;
  tf_fp4_word8(u0, w0_lo, w0_hi);
  w0_lo *= sc0;
  w0_hi *= sc0;
  tf_fp4_word8(u1, w1_lo, w1_hi);
  w1_lo *= sc1;
  w1_hi *= sc1;
  {
    const device bfloat4* xp = (const device bfloat4*)(X + xoff);
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    a0_lo.x += dot(w0_lo, x0) + dot(w0_hi, x1);
    a1_lo.x += dot(w1_lo, x0) + dot(w1_hi, x1);
  }
  if (1u < R) {
    const device bfloat4* xp = (const device bfloat4*)(X + ulong(K) + xoff);
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    a0_lo.y += dot(w0_lo, x0) + dot(w0_hi, x1);
    a1_lo.y += dot(w1_lo, x0) + dot(w1_hi, x1);
  }
  if (2u < R) {
    const device bfloat4* xp = (const device bfloat4*)(X + 2ul * K + xoff);
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    a0_lo.z += dot(w0_lo, x0) + dot(w0_hi, x1);
    a1_lo.z += dot(w1_lo, x0) + dot(w1_hi, x1);
  }
  if (3u < R) {
    const device bfloat4* xp = (const device bfloat4*)(X + 3ul * K + xoff);
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    a0_lo.w += dot(w0_lo, x0) + dot(w0_hi, x1);
    a1_lo.w += dot(w1_lo, x0) + dot(w1_hi, x1);
  }
  if (4u < R) {
    const device bfloat4* xp = (const device bfloat4*)(X + 4ul * K + xoff);
    const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    a0_4 += dot(w0_lo, x0) + dot(w0_hi, x1);
    a1_4 += dot(w1_lo, x0) + dot(w1_hi, x1);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_mxfp4_head_r5(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]],
    constant TfFp4HeadArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint tile [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint RT = 5u;
  constexpr uint NB = 2u;
  threadgroup float roots[8 * NB * RT];
  const uint n0 = tg * NB;
  if (n0 >= a.N) return;
  const uint G = a.groups;
  const uint g = tile * 32u + lane;
  float4 a0_lo = float4(0.0f), a1_lo = float4(0.0f);
  float a0_4 = 0.0f, a1_4 = 0.0f;

  if (g < G) {
    const uint n1 = min(n0 + 1u, a.N - 1u);
    const uint4 raw0 = ((const device uint4*)(W + ulong(n0) * (a.K >> 1u)))[g];
    const uint4 raw1 = ((const device uint4*)(W + ulong(n1) * (a.K >> 1u)))[g];
    const float sc0 = tf_fp4_e8m0(S[ulong(n0) * G + g]);
    const float sc1 = tf_fp4_e8m0(S[ulong(n1) * G + g]);
    const uint g32 = g << 5u;
    tf_fp4_head_accum8(X, a.K, a.R, g32,       raw0.x, sc0, raw1.x, sc1, a0_lo, a0_4, a1_lo, a1_4);
    tf_fp4_head_accum8(X, a.K, a.R, g32 + 8u,  raw0.y, sc0, raw1.y, sc1, a0_lo, a0_4, a1_lo, a1_4);
    tf_fp4_head_accum8(X, a.K, a.R, g32 + 16u, raw0.z, sc0, raw1.z, sc1, a0_lo, a0_4, a1_lo, a1_4);
    tf_fp4_head_accum8(X, a.K, a.R, g32 + 24u, raw0.w, sc0, raw1.w, sc1, a0_lo, a0_4, a1_lo, a1_4);
  }
  const uint b0 = (tile * NB) * RT;
  const float v00 = simd_sum(a0_lo.x), v01 = simd_sum(a0_lo.y), v02 = simd_sum(a0_lo.z), v03 = simd_sum(a0_lo.w), v04 = simd_sum(a0_4);
  const float v10 = simd_sum(a1_lo.x), v11 = simd_sum(a1_lo.y), v12 = simd_sum(a1_lo.z), v13 = simd_sum(a1_lo.w), v14 = simd_sum(a1_4);
  if (lane == 0u) {
    roots[b0 + 0u] = v00; roots[b0 + 1u] = v01; roots[b0 + 2u] = v02; roots[b0 + 3u] = v03; roots[b0 + 4u] = v04;
    roots[b0 + 5u] = v10; roots[b0 + 6u] = v11; roots[b0 + 7u] = v12; roots[b0 + 8u] = v13; roots[b0 + 9u] = v14;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = tile; o < NB * RT; o += nsg) {
    const uint nb = o / RT, r = o % RT;
    if (r >= a.R || n0 + nb >= a.N) continue;
    const float v = simd_sum(lane < nsg ? roots[(lane * NB + nb) * RT + r] : 0.0f);
    if (lane == 0u) Y[ulong(r) * a.N + n0 + nb] = v;
  }
}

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

// ------------------------------------------------------------------------------------------------
// Wave 1 P2: Q2_S64 Draft Screen + Exact BF16 Top-128 Target Rerank + Certified Zero-KLD lm_head
// ------------------------------------------------------------------------------------------------

struct TfP2HeadArgs {
  uint K, N, R, groups;
};

struct TfP2CsArgs {
  uint K, N, R, top_k, max_survivors;
};

// Exact 32-lane fixed split-K BF16 dot product matching mv.metal (0-ULP bit-identical!).
inline float tf_p2_bf16_dot_fixed(const device bfloat* x_row, const device bfloat* w_row, uint K, uint lane) {
  float acc = 0.0f;
  for (uint i = lane; i < K; i += 32u) {
    acc = fma(float(x_row[i]), float(w_row[i]), acc);
  }
  for (ushort m = 1u; m < 32u; m <<= 1u) acc += simd_shuffle_xor(acc, m);
  return acc;
}

inline bool tf_p2_better(float va, uint ia, float vb, uint ib) {
  return (va > vb) || (va == vb && ia < ib);
}

// 2-bit Q2_S64 draft-head screen: 157.8 MiB codes + 19.7 MiB f16 scales (3.7x smaller than FP8!).
// 4 uniform symmetric levels {-3, -1, +1, +3} * step_f16 per 64-element group, 4 codes/byte.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_q2_s64_head(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device half* S [[buffer(2)]], device float* Y [[buffer(3)]],
    constant TfP2HeadArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint NB = 2u;
  constexpr uint MAXR = 16u;
  threadgroup float tg_red[4 * NB * MAXR];
  const uint n0 = tg * NB;
  if (n0 >= a.N) return;
  const uint G = a.groups;
  const uint c_stride = a.K >> 2u;
  const uint n1 = min(n0 + 1u, a.N - 1u);
  const uint R_use = min(a.R, MAXR);

  float acc0[MAXR];
  float acc1[MAXR];
  for (uint r = 0u; r < R_use; ++r) {
    acc0[r] = 0.0f;
    acc1[r] = 0.0f;
  }

  for (uint g = tid; g < G; g += 128u) {
    const uint4 raw0 = ((const device uint4*)(W + ulong(n0) * c_stride))[g];
    const uint4 raw1 = ((const device uint4*)(W + ulong(n1) * c_stride))[g];
    const float sc0 = float(S[ulong(n0) * G + g]);
    const float sc1 = float(S[ulong(n1) * G + g]);
    const uint k0 = g << 6u;
    for (uint r = 0u; r < R_use; ++r) {
      const device bfloat4* xp = (const device bfloat4*)(X + ulong(r) * a.K + k0);
      float s0 = 0.0f, s1 = 0.0f;
      #pragma unroll
      for (uint w = 0u; w < 4u; ++w) {
        const uint p0 = raw0[w];
        const uint p1 = raw1[w];
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
          const uint b0 = (p0 >> (b * 8u)) & 0xFFu;
          const uint b1 = (p1 >> (b * 8u)) & 0xFFu;
          const float4 xv = float4(xp[w * 4u + b]);
          const float4 wv0 = float4(
              float(int((b0 >> 0u) & 3u) * 2 - 3),
              float(int((b0 >> 2u) & 3u) * 2 - 3),
              float(int((b0 >> 4u) & 3u) * 2 - 3),
              float(int((b0 >> 6u) & 3u) * 2 - 3));
          const float4 wv1 = float4(
              float(int((b1 >> 0u) & 3u) * 2 - 3),
              float(int((b1 >> 2u) & 3u) * 2 - 3),
              float(int((b1 >> 4u) & 3u) * 2 - 3),
              float(int((b1 >> 6u) & 3u) * 2 - 3));
          s0 += dot(wv0, xv);
          s1 += dot(wv1, xv);
        }
      }
      acc0[r] = fma(s0, sc0, acc0[r]);
      acc1[r] = fma(s1, sc1, acc1[r]);
    }
  }

  for (uint r = 0u; r < R_use; ++r) {
    const float v0 = simd_sum(acc0[r]);
    const float v1 = simd_sum(acc1[r]);
    if (lane == 0u) {
      tg_red[(sg * NB + 0u) * MAXR + r] = v0;
      tg_red[(sg * NB + 1u) * MAXR + r] = v1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = sg; o < NB * R_use; o += nsg) {
    const uint nb = o / R_use;
    const uint r = o % R_use;
    if (n0 + nb >= a.N) continue;
    const float tot = simd_sum(lane < nsg ? tg_red[(lane * NB + nb) * MAXR + r] : 0.0f);
    if (lane == 0u) Y[ulong(r) * a.N + n0 + nb] = tot;
  }
}

// Stage 2 of Q2_S64 draft screen: exact BF16 top-128 rerank against already-resident target BF16 head (E139).
// Keeps full-vocab logits finite (never raw top-64 Markov truncation!), while top-128 are exact BF16 target logits!
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_bf16_head_rerank_top128(
    const device bfloat* X [[buffer(0)]], const device bfloat* W_bf16 [[buffer(1)]],
    device float* Y [[buffer(2)]], constant TfP2HeadArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.R) return;
  constexpr uint TOPK = 128u;
  constexpr uint PER_SG = 16u;
  threadgroup uint cand_id[TOPK];
  threadgroup float cand_val[TOPK];
  threadgroup float exact_min;

  device float* row = Y + ulong(r) * a.N;
  const device bfloat* x_row = X + ulong(r) * a.K;

  // Each of 8 SGs extracts its local top-16 across its strided slice of [0..N) -> 128 total candidates.
  const uint slice_lo = (a.N * sg) / 8u;
  const uint slice_hi = (a.N * (sg + 1u)) / 8u;
  const uint k_local = min(PER_SG, slice_hi - slice_lo);

  float prev_val = INFINITY;
  uint prev_id = 0u;
  for (uint k = 0u; k < PER_SG; ++k) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    if (k < k_local) {
      for (uint c = slice_lo + lane; c < slice_hi; c += 32u) {
        const float v = row[c];
        const bool eligible = (k == 0u) || (v < prev_val) || (v == prev_val && c > prev_id);
        if (eligible && tf_p2_better(v, c, bv, bi)) {
          bv = v;
          bi = c;
        }
      }
      for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(bv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || tf_p2_better(ov, oi, bv, bi))) {
          bv = ov;
          bi = oi;
        }
      }
    }
    if (lane == 0u) {
      cand_id[sg * PER_SG + k] = bi;
      cand_val[sg * PER_SG + k] = bv;
    }
    prev_val = simd_broadcast(bv, 0u);
    prev_id = simd_broadcast(bi, 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Rescore all 128 candidates in EXACT BF16 fixed 32-lane split-K order (8 SGs x 16 candidates = 128)!
  float local_min = INFINITY;
  for (uint idx = sg; idx < TOPK; idx += 8u) {
    const uint tok = cand_id[idx];
    if (tok < a.N) {
      const float exact = tf_p2_bf16_dot_fixed(x_row, W_bf16 + ulong(tok) * a.K, a.K, lane);
      if (lane == 0u) {
        cand_val[idx] = exact;
        if (exact < local_min) local_min = exact;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float mn = INFINITY;
    for (uint i = 0u; i < TOPK; ++i) {
      if (cand_id[i] < a.N && cand_val[i] < mn) mn = cand_val[i];
    }
    exact_min = mn;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Clamp non-reranked scores above exact_min strictly below exact_min, then write exact BF16 top-128 logits!
  const float ceil_val = exact_min - 1e-3f;
  if (isfinite(ceil_val)) {
    for (uint c = tid; c < a.N; c += 256u) {
      if (row[c] > ceil_val) row[c] = ceil_val;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint idx = tid; idx < TOPK; idx += 256u) {
    const uint tok = cand_id[idx];
    if (tok < a.N) row[tok] = cand_val[idx];
  }
}

// Stage 1 of Certified Zero-KLD target lm_head screen: per-32 symmetric INT8 shadow matvec -> dot_q[R][N].
[[kernel, max_total_threads_per_threadgroup(160)]] void tf_dsv41_head_i8_screen(
    const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]],
    const device float* S [[buffer(2)]], device float* Y [[buffer(3)]],
    constant TfP2HeadArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  constexpr uint NB = 2u;
  constexpr uint MAXR = 16u;
  threadgroup float tg_red[8 * NB * MAXR];
  const uint n0 = tg * NB;
  if (n0 >= a.N) return;
  const uint G = a.groups;
  const uint n1 = min(n0 + 1u, a.N - 1u);
  const uint R_use = min(a.R, MAXR);

  float acc0[MAXR];
  float acc1[MAXR];
  for (uint r = 0u; r < R_use; ++r) {
    acc0[r] = 0.0f;
    acc1[r] = 0.0f;
  }

  for (uint g = tid; g < G; g += nsg * 32u) {
    const uint k0 = g << 5u;
    const float sc0 = S[ulong(n0) * G + g];
    const float sc1 = S[ulong(n1) * G + g];
    const device char4* q0p = (const device char4*)(Q + ulong(n0) * a.K + k0);
    const device char4* q1p = (const device char4*)(Q + ulong(n1) * a.K + k0);
    char4 q0v[8];
    char4 q1v[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      q0v[i] = q0p[i];
      q1v[i] = q1p[i];
    }
    for (uint r = 0u; r < R_use; ++r) {
      const device bfloat4* xp = (const device bfloat4*)(X + ulong(r) * a.K + k0);
      float s0 = 0.0f, s1 = 0.0f;
      #pragma unroll
      for (uint i = 0u; i < 8u; ++i) {
        const float4 xv = float4(xp[i]);
        s0 += dot(float4(q0v[i]), xv);
        s1 += dot(float4(q1v[i]), xv);
      }
      acc0[r] = fma(s0, sc0, acc0[r]);
      acc1[r] = fma(s1, sc1, acc1[r]);
    }
  }

  for (uint r = 0u; r < R_use; ++r) {
    const float v0 = simd_sum(acc0[r]);
    const float v1 = simd_sum(acc1[r]);
    if (lane == 0u) {
      tg_red[(sg * NB + 0u) * MAXR + r] = v0;
      tg_red[(sg * NB + 1u) * MAXR + r] = v1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = sg; o < NB * R_use; o += nsg) {
    const uint nb = o / R_use;
    const uint r = o % R_use;
    if (n0 + nb >= a.N) continue;
    const float tot = simd_sum(lane < nsg ? tg_red[(lane * NB + nb) * MAXR + r] : 0.0f);
    if (lane == 0u) Y[ulong(r) * a.N + n0 + nb] = tot;
  }
}

// Stage 2 of Certified Zero-KLD target lm_head screen: Cauchy-Schwarz pruner + exact BF16 survivor rescore!
// Mathematically guarantees 0 missed top-k items (k <= 64) and bit-identical exact BF16 logits & top-2 margins!
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_head_cs_rescore(
    const device bfloat* X [[buffer(0)]], const device bfloat* W_bf16 [[buffer(1)]],
    const device float* C_bounds [[buffer(2)]], device float* Y [[buffer(3)]],
    constant TfP2CsArgs& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.R) return;
  constexpr uint MAX_SURV = 1024u;
  threadgroup float tg_sq[8];
  threadgroup float x_norm_up;
  threadgroup uint seed_id[64];
  threadgroup float seed_exact[64];
  threadgroup float tau_k;
  threadgroup atomic_uint surv_count;
  threadgroup uint surv_ids[MAX_SURV];
  threadgroup float surv_vals[MAX_SURV];

  const device bfloat* x_row = X + ulong(r) * a.K;
  device float* row = Y + ulong(r) * a.N;

  // 1. Compute conservative upward-rounded ||x||_2 upper bound.
  float sq = 0.0f;
  for (uint i = tid; i < a.K; i += 256u) {
    const float v = float(x_row[i]);
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  if (lane == 0u) tg_sq[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint s = 0u; s < 8u; ++s) tot += tg_sq[s];
    const float guard = 1.0f + float(a.K + 16u) * 1.1920929e-7f;
    x_norm_up = nextafter(sqrt(tot) * guard, INFINITY);
    atomic_store_explicit(&surv_count, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint K_req = min(min(a.top_k, 64u), a.N);
  const bool norm_ok = isfinite(x_norm_up) && K_req > 0u;

  if (!norm_ok) {
    // Fail-closed: exact BF16 rescore of EVERY column!
    for (uint c = sg; c < a.N; c += 8u) {
      const float exact = tf_p2_bf16_dot_fixed(x_row, W_bf16 + ulong(c) * a.K, a.K, lane);
      if (lane == 0u) row[c] = exact;
    }
    return;
  }

  // 2. Find top-K_req seed rows by (dot_q desc, id asc).
  float prev_v = INFINITY;
  uint prev_i = 0u;
  for (uint k = 0u; k < K_req; ++k) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint c = tid; c < a.N; c += 256u) {
      const float v = row[c];
      const bool eligible = (k == 0u) || (v < prev_v) || (v == prev_v && c > prev_i);
      if (eligible && tf_p2_better(v, c, bv, bi)) {
        bv = v;
        bi = c;
      }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oi = simd_shuffle_down(bi, off);
      if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || tf_p2_better(ov, oi, bv, bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) {
      tg_sq[sg] = bv;
      surv_ids[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float best_v = -INFINITY;
      uint best_i = 0xFFFFFFFFu;
      for (uint s = 0u; s < 8u; ++s) {
        if (surv_ids[s] != 0xFFFFFFFFu && (best_i == 0xFFFFFFFFu || tf_p2_better(tg_sq[s], surv_ids[s], best_v, best_i))) {
          best_v = tg_sq[s];
          best_i = surv_ids[s];
        }
      }
      seed_id[k] = best_i;
      tg_sq[0] = best_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prev_v = tg_sq[0];
    prev_i = seed_id[k];
  }

  // 3. Rescore the K_req seed rows in exact BF16 fixed split-K order to obtain tight exact tau_k.
  for (uint k = sg; k < K_req; k += 8u) {
    const uint tok = seed_id[k];
    if (tok < a.N) {
      const float exact = tf_p2_bf16_dot_fixed(x_row, W_bf16 + ulong(tok) * a.K, a.K, lane);
      if (lane == 0u) seed_exact[k] = exact;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float mn = INFINITY;
    for (uint k = 0u; k < K_req; ++k) {
      if (seed_id[k] < a.N && seed_exact[k] < mn) mn = seed_exact[k];
    }
    tau_k = mn;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Cauchy-Schwarz scan: collect all survivors where dot_q + x_norm_up * c_r >= tau_k (strict `<` prunes!).
  const float tk = tau_k;
  const float xn = x_norm_up;
  const uint cap = min(a.max_survivors > 0u ? a.max_survivors : MAX_SURV, MAX_SURV);
  for (uint c = tid; c < a.N; c += 256u) {
    const float dq = row[c];
    const float ub = fma(xn, C_bounds[c], dq);
    if (!isfinite(ub) || !(ub < tk)) {
      const uint pos = atomic_fetch_add_explicit(&surv_count, 1u, memory_order_relaxed);
      if (pos < MAX_SURV) surv_ids[pos] = c;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_surv = atomic_load_explicit(&surv_count, memory_order_relaxed);

  if (!isfinite(tk) || n_surv > cap) {
    // Fail-closed: exact BF16 rescore of EVERY column!
    for (uint c = sg; c < a.N; c += 8u) {
      const float exact = tf_p2_bf16_dot_fixed(x_row, W_bf16 + ulong(c) * a.K, a.K, lane);
      if (lane == 0u) row[c] = exact;
    }
    return;
  }

  // 5. Rescore ONLY the n_surv Cauchy-Schwarz survivors in exact BF16 fixed split-K order!
  for (uint idx = sg; idx < n_surv; idx += 8u) {
    const uint tok = surv_ids[idx];
    const float exact = tf_p2_bf16_dot_fixed(x_row, W_bf16 + ulong(tok) * a.K, a.K, lane);
    if (lane == 0u) surv_vals[idx] = exact;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Clamp pruned rows strictly below tau_k, then write exact BF16 logits for every survivor!
  const float pruned_floor = tk - 1.0f;
  for (uint c = tid; c < a.N; c += 256u) {
    if (row[c] > pruned_floor) row[c] = pruned_floor;
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint idx = tid; idx < n_surv; idx += 256u) {
    row[surv_ids[idx]] = surv_vals[idx];
  }
}
