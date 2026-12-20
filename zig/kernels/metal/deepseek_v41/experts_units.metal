// DeepSeek V4.1 prompt experts on M5 tensor units, bit-equal to decode: exact groups there, the rest by decode fmas.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// An E4M3 code's value as a half, and as an integer (value * 512).
inline half xu_h(uint c) { return as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8))) * 256.0h; }
inline uint xu_int(uint c) {
  const uint e = (c >> 3) & 15u, m = c & 7u;
  return e == 0 ? m : (8u + m) << (e - 1);
}

// Every partial sum of 32 such values times fp4 weights is an fp32 integer multiple of `low` below 2^24 * low.
inline bool xu_exact(ulong sum, ulong low) { return low == 0 || 12 * sum < (ulong(1) << 24) * low; }

// Where k of a 32-group is stored: a lane's eight k (hx..hx+3, 16+hx..16+hx+3) side by side.
inline uint xu_pos(uint k) { return 2 * (k & 12u) + (k & 3u) + ((k & 16u) >> 2); }

// act_quant of every source row as halves of the codes (xu_pos order); xs is the block scale, negative when unsafe.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xu_quant(
    device const bfloat* X [[buffer(0)]], device half* xc [[buffer(1)]], device float* xs [[buffer(2)]],
    constant uint2& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const uint K = a.x, rows = a.y;
  if (gid.x >= K / 32 || gid.y >= rows) return;
  device const uint4* src = (device const uint4*)(X + gid.y * K + 32 * gid.x);
  float v[32], amax = 0.0f;
  bool bad = false;
  for (uint q = 0; q < 4; ++q)
    for (uint m = 0; m < 4; ++m) {
      const float2 f = float2(as_type<bfloat2>(src[q][m]));
      v[8 * q + 2 * m] = f.x, v[8 * q + 2 * m + 1] = f.y;
    }
  for (uint j = 0; j < 32; ++j) {
    if (TF_CTL == 1 && !isfinite(v[j])) v[j] = 0.0f;
    bad |= !isfinite(v[j]);
    amax = max(amax, fabs(v[j]));
  }
  const int e = ds_exp(amax);
  uint sum = 0, bits = 0;
  half h[32];
  for (uint j = 0; j < 32; ++j) {
    const uint c = ds_code(min(fabs(v[j]) * ds_pow2(-e), 448.0f), signbit(v[j]));
    sum += xu_int(c), bits |= xu_int(c);
    h[xu_pos(j)] = xu_h(c);
  }
  device half4* dst = (device half4*)(xc + gid.y * K + 32 * gid.x);
  for (uint q = 0; q < 8; ++q) dst[q] = half4(h[4 * q], h[4 * q + 1], h[4 * q + 2], h[4 * q + 3]);
  const bool safe = !bad && xu_exact(sum, bits & (~bits + 1u));
  xs[gid.y * (K / 32) + gid.x] = bad ? -NAN : (safe ? 1.0f : -1.0f) * ds_pow2(e);
}

// The reductions of dprep over a block's eight lanes (4 values a lane).
inline float xu_max8(float x) {
  for (ushort d = 1; d < 8; d <<= 1) x = max(x, simd_shuffle_xor(x, d));
  return x;
}
inline int xu_min8(int x) {
  for (ushort d = 1; d < 8; d <<= 1) x = min(x, simd_shuffle_xor(x, d));
  return x;
}
inline uint xu_sum8(uint x) {
  for (ushort d = 1; d < 8; d <<= 1) x += simd_shuffle_xor(x, d);
  return x;
}

// Down's input as halves of act * 2^(9 - e) (xu_pos order), 4 values a lane; ds = 2^(e - 9), negative if unsafe.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xu_dprep(
    device const bfloat* act [[buffer(0)]], device half* dh [[buffer(1)]], device float* ds [[buffer(2)]],
    constant uint2& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const uint K = a.x, rows = a.y, k = 4 * gid.x;
  if (k >= K || gid.y >= rows) return;
  const uint2 raw = *(device const uint2*)(act + gid.y * K + k);
  float v[4];
  float top = 0.0f, bad = 0.0f;
  for (int i = 0; i < 4; ++i) {
    v[i] = as_type<float>(((raw[i / 2] >> (16 * (i % 2))) & 0xFFFFu) << 16);
    top = max(top, fabs(v[i]));
    bad = isfinite(v[i]) ? bad : 1.0f;
  }
  const float amax = xu_max8(top);
  const int e = amax > 0.0f ? ilogb(amax) : 0;
  // each value over the block's lowest set bit, held at 2^21 (past 2^24 / 12 the block is unsafe anyway)
  int lb[4], low = 1 << 20;
  for (int i = 0; i < 4; ++i) {
    const uint b = as_type<uint>(v[i]) & 0x7FFFFFFFu;
    lb[i] = b != 0 ? int(b >> 23) - 150 + int(ctz(b | 0x800000u)) : 1 << 20;
    low = min(low, lb[i]);
  }
  low = xu_min8(low);
  uint sum = 0;
  for (int i = 0; i < 4; ++i) {
    const uint b = as_type<uint>(v[i]) & 0x7FFFFFFFu, odd = ((b & 0x7FFFFFu) | 0x800000u) >> ctz(b | 0x800000u);
    const int sh = lb[i] - low;
    sum += b == 0 ? 0u : (sh >= 21 || odd >= (1u << (21 - sh)) ? 1u << 21 : odd << sh);
  }
  const bool exact = amax == 0.0f || (amax >= 0x1p-60f && 12u * xu_sum8(sum) < (1u << 24));
  const bool safe = xu_max8(bad) == 0.0f && exact;
  const float f = ds_pow2(9 - e);
  const half4 h = half4(half(v[0] * f), half(v[1] * f), half(v[2] * f), half(v[3] * f));
  *(device half4*)(dh + gid.y * K + (k & ~31u) + xu_pos(k & 31u)) = h;
  if ((gid.x & 7) == 0) ds[gid.y * (K / 32) + k / 32] = (safe ? 1.0f : -1.0f) * ds_pow2(e - 9);
}

using namespace mpp::tensor_ops;
constexpr constant auto xu_shape = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
using xu_wt = tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline>;

// One element's group sum as the decode kernels make it: 32 fmas in k order from zero.
template <bool FP8>
inline float xu_exact_sum(device const uchar* wcol, device const half* xh, device const bfloat* xb) {
  const uint4 wq = *(device const uint4*)wcol;
  uint4 xq[4];
  _Pragma("unroll") for (int i = 0; i < 4; ++i)
    xq[i] = FP8 ? ((device const uint4*)xh)[i] : ((device const uint4*)xb)[i];
  float p = 0.0f;
  _Pragma("unroll") for (uint k = 0; k < 32; ++k) {
    const float2 f = k3_fp4_pair((wq[k / 8] >> (8 * ((k / 2) % 4))) & 0xFFu);
    float x;
    if (FP8) {
      const uint at = xu_pos(k);
      x = float(as_type<half2>(xq[at / 8][(at / 2) % 4])[at % 2]);
    } else {
      x = float(as_type<bfloat2>(xq[k / 8][(k / 2) % 4])[k % 2]);
      if (TF_CTL == 1 && !isfinite(x)) x = 0.0f;
    }
    p = fma(x, (k & 1) ? f.y : f.x, p);
  }
  return p;
}

// A group sum before the scale fma: up's times the row scale, down's as is (TF_CTL 3 rounds it to fp16 first).
template <bool FP8>
inline float xu_term(float p, float s) {
  if (TF_CTL == 3) p = float(half(p));
  return FP8 ? p * fabs(s) : p;
}

// Chain c (groups c, c + 8, ...) as decode runs it, safe groups on the tensor unit (raw fp4: sums times 2^14).
template <bool FP8>
inline void xu_chain(thread float (&cur)[16], device const uchar* wp, const thread K3ScaleView& ws, device const half* xb,
                     device const float* sb, device const bfloat* bb, const thread uint (&rb)[2], uint hx, uint hy,
                     uint K, uint c, uint lane) {
  const uint G = K / 32;
  matmul2d<xu_shape, execution_simdgroup> op;
  xu_wt wt((device uchar*)wp, dextents<int32_t, 2>(K, 32));
  const uint Ge = TF_CTL == 5 ? G - 1 : G;
  _Pragma("unroll") for (int i = 0; i < 16; ++i) cur[i] = 0.0f;
  for (uint g = c; g < Ge; g += 8) {
    const uint4 x0 = *(device const uint4*)(xb + rb[0] + 32 * g + 2 * hx);
    const uint4 x1 = *(device const uint4*)(xb + rb[1] + 32 * g + 2 * hx);
    auto wg = wt.slice<32, 32>(32 * g, 0);
    auto left = op.get_left_input_cooperative_tensor<half, metal_fp4_e2m1_format, float>();
    auto acc = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                     metal::remove_addrspace_t<decltype(wg)>, float>();
    _Pragma("unroll") for (int i = 0; i < 16; ++i) {
      const uint j = (i & 3) + 4 * (i >> 3);
      left[i] = as_type<half2>(((i >> 2) & 1 ? x1 : x0)[j >> 1])[j & 1];
    }
    op.run(left, wg, acc);
    const float s0 = sb[rb[0] / 32 + g], s1 = sb[rb[1] / 32 + g];
    float q[16];
    _Pragma("unroll") for (int i = 0; i < 16; ++i) {
      const float s = (i >> 2) & 1 ? s1 : s0;
      const float p = acc[i] * (FP8 ? 0x1p-14f : fabs(s) * 0x1p-14f);
      q[i] = TF_CTL == 3 ? xu_term<FP8>(p, s) : acc[i] * (fabs(s) * 0x1p-14f);
    }
    const uint unsafe = TF_CTL == 6 ? 0u : simd_or((signbit(s0) ? 1u << hy : 0u) | (signbit(s1) ? 256u << hy : 0u));
    for (uint m = unsafe; m; m &= m - 1) {
      const uint r = ctz(m), src = ((r & 4) << 2) | ((r & 3) << 1);
      const uint at = simd_shuffle(r < 8 ? rb[0] : rb[1], ushort(src)) + 32 * g;
      const float s = simd_shuffle(r < 8 ? s0 : s1, ushort(src));
      const float e = xu_term<FP8>(xu_exact_sum<FP8>(wp + lane * (K / 2) + 16 * g, xb + at, bb + at), s);
      _Pragma("unroll") for (int i = 0; i < 16; ++i) {
        const float v = simd_shuffle(e, ushort(hx + (i & 3) + 16 * (i >> 3)));
        if (hy + 8 * ((i >> 2) & 1) == r) q[i] = v;
      }
    }
    bool normal = true;
    uchar sc[8];
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
      sc[j] = k3_scale_at(ws, (hx + (j & 3) + 16 * (j >> 2)) * G + g);
      normal = normal && (sc[j] - 1u < 240u);
    }
    if (simd_all(normal))
      _Pragma("unroll") for (int i = 0; i < 16; ++i) cur[i] = fma(q[i], k3_e8m0(sc[(i & 3) + 4 * (i >> 3)]), cur[i]);
    else
      _Pragma("unroll") for (int i = 0; i < 16; ++i)
        cur[i] = k3_scaled_fma(q[i], sc[(i & 3) + 4 * (i >> 3)], cur[i]);
  }
}

// The decode tree over eight chains (simdgroup c holds chain c) into chain 0; part: 4 x 16 x 32 floats, all must call.
inline void xu_tree(thread float (&cur)[16], uint c, threadgroup float* part, uint lane) {
  for (uint lv = 0; lv < 3; ++lv) {
    const uint step = 1u << lv, live = (c & (step - 1)) == 0, at = (c >> (lv + 1)) * 16;
    if (live && (c & step)) for (int i = 0; i < 16; ++i) part[(at + i) * 32 + lane] = cur[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live && !(c & step)) for (int i = 0; i < 16; ++i) cur[i] = part[(at + i) * 32 + lane] + cur[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// A lane's tile cells: element i is column hx + (i & 3) + 16 (i >> 3), row hy + 8 ((i >> 2) & 1).
inline short2 xu_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Gate (simdgroups 0-7, a chain each) and up (8-15) of 16 pair positions, their trees, the V4.1 epilogue, act_quant.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_xu_up(
    device const half* xc [[buffer(0)]], device const float* xs [[buffer(1)]], device const ExpertPtrs* table [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]], device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant XmArgs& a [[buffer(6)]], device const float* wts [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[2][4 * 16 * 32];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  if (w.w1p == nullptr) return;
  const short2 home = xu_home(lane);
  const uint hx = home.x, hy = home.y, m = sg >> 3, c = sg & 7;
  const uint K = a.K, G = K / 32, n0 = tg.x * 32, first = tile.y, nr = tile.z;
  uint rb[2];
  for (int h = 0; h < 2; ++h) rb[h] = (pairs[first + min(hy + 8 * h, nr - 1)] / a.topk) * K;
  device const uchar* wp = (m == 0 ? w.w1p : w.w3p) + n0 * (K / 2);
  const K3ScaleView ws = k3_scale_view(m == 0 ? w.w1s : w.w3s, n0, G);
  float cur[16];
  xu_chain<true>(cur, wp, ws, xc, xs, nullptr, rb, hx, hy, K, c, lane);
  xu_tree(cur, c, part[m], lane);
  threadgroup float (*gv)[32] = (threadgroup float (*)[32])part[0];
  threadgroup float (*vals)[32] = (threadgroup float (*)[32])(part[0] + 16 * 32);
  if (sg == 0)
    for (int i = 0; i < 16; ++i) gv[hy + 8 * ((i >> 2) & 1)][hx + (i & 3) + 16 * (i >> 3)] = float(bfloat(cur[i]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 8)
    for (int i = 0; i < 16; ++i) {
      const uint lr = hy + 8 * ((i >> 2) & 1), col = hx + (i & 3) + 16 * (i >> 3);
      const float g = ds_clip(gv[lr][col], -INFINITY, a.limit);
      const float u = ds_clip(float(bfloat(cur[i])), -a.limit, a.limit);
      const float v = g / (1.0f + precise::exp(-g)) * u * (lr < nr ? wts[pairs[first + lr]] : 0.0f);
      vals[lr][col] = TF_CTL == 2 ? v : float(bfloat(v));
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < nr) {
    const float v = vals[sg][lane];
    const float amax = simd_max(fabs(v));
    const bool bad = simd_any(!isfinite(v));
    const int s = ds_exp(amax);
    const float q = ds_val(ds_code(min(fabs(v) * ds_pow2(-s), 448.0f), signbit(v))) * ds_pow2(s);
    act[(first + sg) * a.N + n0 + lane] = bfloat(bad ? NAN : q);
  }
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && sg == 0 && lane == 0) act[a.pairs * a.N] = bfloat(1.0f);
}

// Down of 16 pair positions over dprep's halves: simdgroup 8 b + c runs chain c of 32-column block b; bf16 outputs.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_xu_down(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device bfloat* out [[buffer(3)]], constant XmArgs& a [[buffer(4)]],
    device const half* dh [[buffer(5)]], device const float* ds [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[2][4 * 16 * 32];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  if (w.w2p == nullptr) return;
  const short2 home = xu_home(lane);
  const uint hx = home.x, hy = home.y, c = sg & 7;
  const uint K = a.K, G = K / 32, n0 = tg.x * 64 + 32 * (sg >> 3), first = tile.y, nr = tile.z;
  uint rb[2];
  for (int h = 0; h < 2; ++h) rb[h] = (first + min(hy + 8 * h, nr - 1)) * K;
  float cur[16] = {};
  if (n0 < a.N) {
    const K3ScaleView ws = k3_scale_view(w.w2s, n0, G);
    xu_chain<false>(cur, w.w2p + n0 * (K / 2), ws, dh, ds, act, rb, hx, hy, K, c, lane);
  }
  xu_tree(cur, c, part[sg >> 3], lane);
  if (c == 0 && n0 < a.N)
    for (int i = 0; i < 16; ++i) {
      const uint lr = hy + 8 * ((i >> 2) & 1);
      if (lr < nr) out[(first + lr) * a.N + n0 + hx + (i & 3) + 16 * (i >> 3)] = bfloat(cur[i]);
    }
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && sg == 0 && lane == 0) out[a.pairs * a.N] = bfloat(1.0f);
}

// ============================================================================
// Fast Prefill Routed MXFP4 Experts (BM=64, 4 simdgroups = 128 threads):
//   1. Optimized BF16/FP16 NAX (`tf_dsv41_xbf_up`, `tf_dsv41_xbf_down`, BK=64)
//   2. Opt-in INT8xINT8->INT32 NAX (`tf_dsv41_xi8_quant`, `tf_dsv41_xi8_up`, `tf_dsv41_xi8_down`, BK=128)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xm_tiles_64(
    device const uint* slots [[buffer(0)]], device const uint* nslots [[buffer(1)]], device uint4* tiles [[buffer(2)]],
    uint t [[thread_index_in_threadgroup]]) {
  if (t != 0) return;
  uint n = 0;
  for (uint s = 0; s < nslots[0]; ++s)
    for (uint r = 0; r < slots[3 * s + 2]; r += 64u)
      tiles[1 + n++] = uint4(slots[3 * s], slots[3 * s + 1] + r, min(64u, slots[3 * s + 2] - r), 0u);
  tiles[0] = uint4(n, 0u, 0u, 0u);
}

inline float xbf_e8m0_raw(uchar e) {
  return e == 255u ? NAN : (e == 0u ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23));
}

constant constexpr float xbf_e2m1_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Unpack 16 FP4 codes (uint2 = 8 bytes) scaled by E8M0 byte `e` into 16 bfloats (4 x bfloat4).
inline void xbf_unpack16(threadgroup bfloat* dst, uint2 q, uchar e) {
  if (e - 1u < 240u) {
    const float sf = k3_e8m0(e);
    _Pragma("clang loop unroll(full)") for (int w = 0; w < 2; ++w) {
      const uint word = (w == 0) ? q.x : q.y;
      const float2 p0 = k3_fp4_pair(word & 0xFFu) * sf;
      const float2 p1 = k3_fp4_pair((word >> 8) & 0xFFu) * sf;
      const float2 p2 = k3_fp4_pair((word >> 16) & 0xFFu) * sf;
      const float2 p3 = k3_fp4_pair(word >> 24) * sf;
      *(threadgroup bfloat4*)(dst + w * 8 + 0) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
      *(threadgroup bfloat4*)(dst + w * 8 + 4) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
    }
  } else {
    const float sf = xbf_e8m0_raw(e);
    _Pragma("clang loop unroll(full)") for (int w = 0; w < 2; ++w) {
      const uint word = (w == 0) ? q.x : q.y;
      _Pragma("clang loop unroll(full)") for (int b = 0; b < 2; ++b) {
        const uint p0 = (word >> (16 * b)) & 0xFFu;
        const uint p1 = (word >> (16 * b + 8)) & 0xFFu;
        *(threadgroup bfloat4*)(dst + w * 8 + b * 4) = bfloat4(float4(
            xbf_e2m1_lut[p0 & 0xFu] * sf, xbf_e2m1_lut[p0 >> 4] * sf,
            xbf_e2m1_lut[p1 & 0xFu] * sf, xbf_e2m1_lut[p1 >> 4] * sf));
      }
    }
  }
}

// Unpack 32 FP4 codes (uint4 = 16 bytes) scaled by E8M0 byte `sc` into 32 bfloats, or zero if !wlive.
inline void xbf_stage_w32(threadgroup bfloat* dst, uint4 wq, uchar sc, bool wlive) {
  if (wlive) {
    xbf_unpack16(dst, uint2(wq.x, wq.y), sc);
    xbf_unpack16(dst + 16u, uint2(wq.z, wq.w), sc);
  } else {
    _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j)
      *(threadgroup bfloat4*)(dst + j * 4) = bfloat4(bfloat(0.0f));
  }
}

// Gather hq2[pairs[p]/topk] (bfloat) -> contiguous xgath[p, K] (bfloat, zero float conversion!).
// Grid: (K/256, pairs, 1), TG: (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xbf_gather(
    device const bfloat* hq2 [[buffer(0)]], device const uint* pairs [[buffer(1)]],
    device bfloat* xgath [[buffer(2)]], constant uint4& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint K = a.x, pairs_n = a.y, topk = a.z;
  const uint p = tgid.y;
  const uint k0 = tgid.x * 256u + lane * 8u;
  if (p >= pairs_n || k0 >= K) return;
  const uint row = pairs[p] / topk;
  *(device uint4*)(xgath + ulong(p) * K + k0) = *(const device uint4*)(hq2 + ulong(row) * K + k0);
}

// Fast BF16xBF16->FP32 NAX gate+up (BM=64, BN=32, BK=64, 128 threads, 16 KiB double-buffered TG SRAM, zero tg_x copy!).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xbf_up(
    device const bfloat* xgath [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device const uint* pairs [[buffer(3)]],
    device bfloat* act [[buffer(4)]], constant XmArgs& a [[buffer(5)]],
    device const float* wts [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat tg_w1[2][32 * 64];
  alignas(16) threadgroup bfloat tg_w3[2][32 * 64];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  if (w.w1p == nullptr) return;
  const uint K = a.K, G = K >> 5u, nb = K >> 6u, n0 = tg.x * 32u, first = tile.y, nr = tile.z;
  if (n0 >= a.N) return;

  const uint wrow = tid >> 2u;
  const uint g_sub = (tid >> 1u) & 1u;
  const uint half_g = tid & 1u;
  const uint w_dst = wrow * 64u + g_sub * 32u + half_g * 16u;
  const device uchar* w1p_base = w.w1p + ulong(n0 + wrow) * (K >> 1u) + g_sub * 16u + half_g * 8u;
  const K3ScaleView w1s_v = k3_scale_view(w.w1s, n0 + wrow, G);
  const device uchar* w3p_base = w.w3p + ulong(n0 + wrow) * (K >> 1u) + g_sub * 16u + half_g * 8u;
  const K3ScaleView w3s_v = k3_scale_view(w.w3s, n0 + wrow, G);

  constexpr auto d64 = matmul2d_descriptor(64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d64, execution_simdgroups<4>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)(xgath + ulong(first) * K),
                                                                dextents<int32_t, 2>(int(K), 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(tg_w1[0], dextents<int32_t, 2>(64, 32));
  auto xs0 = xt.slice<64, 64>(0, 0);
  auto acc_g = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(xs0)>,
                                                     metal::remove_addrspace_t<decltype(tw0)>, float>();
  auto acc_u = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(xs0)>,
                                                     metal::remove_addrspace_t<decltype(tw0)>, float>();
  const int cap = acc_g.get_capacity();
  _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

  uint2 q1 = *(const device uint2*)(w1p_base);
  uchar s1 = k3_scale_at(w1s_v, g_sub);
  uint2 q3 = *(const device uint2*)(w3p_base);
  uchar s3 = k3_scale_at(w3s_v, g_sub);
  xbf_unpack16(tg_w1[0] + w_dst, q1, s1);
  xbf_unpack16(tg_w3[0] + w_dst, q3, s3);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint b = 0u; b < nb; ++b) {
    const uint cur = b & 1u, nxt = cur ^ 1u;
    const bool more = (b + 1u) < nb;
    if (more) {
      q1 = *(const device uint2*)(w1p_base + (b + 1u) * 32u);
      s1 = k3_scale_at(w1s_v, g_sub + (b + 1u) * 2u);
      q3 = *(const device uint2*)(w3p_base + (b + 1u) * 32u);
      s3 = k3_scale_at(w3s_v, g_sub + (b + 1u) * 2u);
    }
    auto xs = xt.slice<64, 64>(int(b * 64u), 0);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(tg_w1[cur], dextents<int32_t, 2>(64, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw3(tg_w3[cur], dextents<int32_t, 2>(64, 32));
    op.run(xs, tw1, acc_g);
    op.run(xs, tw3, acc_u);
    if (more) {
      xbf_unpack16(tg_w1[nxt] + w_dst, q1, s1);
      xbf_unpack16(tg_w3[nxt] + w_dst, q3, s3);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float (*vals)[32] = (threadgroup float (*)[32])(&tg_w1[0][0]);
  _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) {
    if (acc_g.is_valid_element(i)) {
      const auto idx = acc_g.get_multidimensional_index(i);
      const uint lr = uint(idx[1]), col = uint(idx[0]);
      if (lr < nr) {
        const float g = ds_clip(float(bfloat(acc_g[i])), -INFINITY, a.limit);
        const float u = ds_clip(float(bfloat(acc_u[i])), -a.limit, a.limit);
        const float v = g / (1.0f + precise::exp(-g)) * u * wts[pairs[first + lr]];
        vals[lr][col] = float(bfloat(v));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < nr; r += 4u) {
    const float v = vals[r][lane];
    const float amax = simd_max(fabs(v));
    const bool bad = simd_any(!isfinite(v));
    const int s = ds_exp(amax);
    const float q = ds_val(ds_code(min(fabs(v) * ds_pow2(-s), 448.0f), signbit(v))) * ds_pow2(s);
    act[(first + r) * a.N + n0 + lane] = bfloat(bad ? NAN : q);
  }
}

// Fast BF16xBF16->FP32 NAX down (BM=64, BN=64, BK=64, 128 threads, 16 KiB double-buffered TG SRAM).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xbf_down(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant XmArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat tg_buf[2][64 * 64];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  if (w.w2p == nullptr) return;
  const uint K = a.K, G = K >> 5u, nb = K >> 6u, n0 = tg.x * 64u, first = tile.y, nr = tile.z;
  if (n0 >= a.N) return;

  const uint wrow = tid >> 1u;
  const uint g_sub = tid & 1u;
  const bool wlive = (n0 + wrow) < a.N;
  const uint wrow_clamped = min(n0 + wrow, a.N - 1u);
  const device uchar* wp_base = w.w2p + ulong(wrow_clamped) * (K >> 1u) + g_sub * 16u;
  const K3ScaleView ws_v = k3_scale_view(w.w2s, wrow_clamped, G);
  const uint w_dst = wrow * 64u + g_sub * 32u;

  if (nr == 64u) {
    constexpr auto d64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d64, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)(act + ulong(first) * K),
                                                                  dextents<int32_t, 2>(int(K), 64));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(tg_buf[0], dextents<int32_t, 2>(64, 64));
    auto xs0 = xt.slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(xs0)>,
                                                     metal::remove_addrspace_t<decltype(tw0)>, float>();
    const int cap = acc.get_capacity();
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) acc[i] = 0.0f;

    uint4 wnx = wlive ? *(const device uint4*)(wp_base) : uint4(0);
    uchar snx = wlive ? k3_scale_at(ws_v, g_sub) : 127u;
    xbf_stage_w32(tg_buf[0] + w_dst, wnx, snx, wlive);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < nb; ++b) {
      const bool more = (b + 1u) < nb;
      if (more && wlive) {
        wnx = *(const device uint4*)(wp_base + (b + 1u) * 32u);
        snx = k3_scale_at(ws_v, g_sub + (b + 1u) * 2u);
      }
      auto xs = xt.slice<64, 64>(int(b * 64u), 0);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_buf[b & 1u], dextents<int32_t, 2>(64, 64));
      op.run(xs, tw, acc);
      if (more) {
        xbf_stage_w32(tg_buf[(b + 1u) & 1u] + w_dst, wnx, snx, wlive);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (n0 + 64u <= a.N) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> yt(out + ulong(first) * a.N + n0,
                                                                    dextents<int32_t, 2>(int(a.N), 64));
      auto out_bf = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(xs0)>,
                                                          metal::remove_addrspace_t<decltype(tw0)>, bfloat>();
      _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) out_bf[i] = bfloat(acc[i]);
      out_bf.store(yt);
    } else {
      _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint rr = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (cc < a.N) out[ulong(first + rr) * a.N + cc] = bfloat(acc[i]);
      }
    }
  } else {
    constexpr auto d64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d64, execution_simdgroups<4>> op;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(tg_buf[1], dextents<int32_t, 2>(64, 64));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_buf[0], dextents<int32_t, 2>(64, 64));
    auto acc = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tx)>,
                                                     metal::remove_addrspace_t<decltype(tw)>, float>();
    const int cap = acc.get_capacity();
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) acc[i] = 0.0f;

    const uint xr = tid >> 1u;
    const uint xcol = (tid & 1u) * 32u;
    const bool xlive = xr < nr;
    const device bfloat* xsrc = act + ulong(first + min(xr, nr - 1u)) * K + xcol;
    threadgroup uint4* xdst4 = (threadgroup uint4*)(tg_buf[1] + xr * 64u + xcol);

    for (uint b = 0u; b < nb; ++b) {
      if (xlive) {
        const device uint4* xs4 = (const device uint4*)(xsrc + b * 64u);
        xdst4[0] = xs4[0]; xdst4[1] = xs4[1]; xdst4[2] = xs4[2]; xdst4[3] = xs4[3];
      } else {
        xdst4[0] = uint4(0); xdst4[1] = uint4(0); xdst4[2] = uint4(0); xdst4[3] = uint4(0);
      }
      const uint4 wq = wlive ? *(const device uint4*)(wp_base + b * 32u) : uint4(0);
      const uchar sc = wlive ? k3_scale_at(ws_v, g_sub + b * 2u) : 127u;
      xbf_stage_w32(tg_buf[0] + w_dst, wq, sc, wlive);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tx, tw, acc);
      if (b + 1u < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint rr = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (rr < nr && cc < a.N) out[ulong(first + rr) * a.N + cc] = bfloat(acc[i]);
      }
    }
  }
}

// Inactive-SG skip (`mlx #4352`) BF16 NAX gate+up: all 4 SGs unpack shared W, each SG owns 16 rows and skips NAX when sg*16 >= nr.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xbf_up_sgskip(
    device const bfloat* xgath [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device const uint* pairs [[buffer(3)]],
    device bfloat* act [[buffer(4)]], constant XmArgs& a [[buffer(5)]],
    device const float* wts [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat tg_w1[2][32 * 64];
  alignas(16) threadgroup bfloat tg_w3[2][32 * 64];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  if (w.w1p == nullptr) return;
  const uint K = a.K, G = K >> 5u, nb = K >> 6u, n0 = tg.x * 32u, first = tile.y, nr = tile.z;
  if (n0 >= a.N) return;

  const uint wrow = tid >> 2u;
  const uint g_sub = (tid >> 1u) & 1u;
  const uint half_g = tid & 1u;
  const uint w_dst = wrow * 64u + g_sub * 32u + half_g * 16u;
  const device uchar* w1p_base = w.w1p + ulong(n0 + wrow) * (K >> 1u) + g_sub * 16u + half_g * 8u;
  const K3ScaleView w1s_v = k3_scale_view(w.w1s, n0 + wrow, G);
  const device uchar* w3p_base = w.w3p + ulong(n0 + wrow) * (K >> 1u) + g_sub * 16u + half_g * 8u;
  const K3ScaleView w3s_v = k3_scale_view(w.w3s, n0 + wrow, G);

  const uint sg_r0 = sg * 16u;
  const bool sg_active = sg_r0 < nr;
  constexpr auto d16 = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d16, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)(xgath + ulong(first + min(sg_r0, nr - 1u)) * K),
                                                                dextents<int32_t, 2>(int(K), 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(tg_w1[0], dextents<int32_t, 2>(64, 32));
  auto xs0 = xt.slice<64, 16>(0, 0);
  auto acc_g = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(xs0)>,
                                                     metal::remove_addrspace_t<decltype(tw0)>, float>();
  auto acc_u = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(xs0)>,
                                                     metal::remove_addrspace_t<decltype(tw0)>, float>();
  const int cap = acc_g.get_capacity();
  if (sg_active) {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
  }

  uint2 q1 = *(const device uint2*)(w1p_base);
  uchar s1 = k3_scale_at(w1s_v, g_sub);
  uint2 q3 = *(const device uint2*)(w3p_base);
  uchar s3 = k3_scale_at(w3s_v, g_sub);
  xbf_unpack16(tg_w1[0] + w_dst, q1, s1);
  xbf_unpack16(tg_w3[0] + w_dst, q3, s3);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint b = 0u; b < nb; ++b) {
    const uint cur = b & 1u, nxt = cur ^ 1u;
    const bool more = (b + 1u) < nb;
    if (more) {
      q1 = *(const device uint2*)(w1p_base + (b + 1u) * 32u);
      s1 = k3_scale_at(w1s_v, g_sub + (b + 1u) * 2u);
      q3 = *(const device uint2*)(w3p_base + (b + 1u) * 32u);
      s3 = k3_scale_at(w3s_v, g_sub + (b + 1u) * 2u);
    }
    if (sg_active) {
      auto xs = xt.slice<64, 16>(int(b * 64u), 0);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(tg_w1[cur], dextents<int32_t, 2>(64, 32));
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw3(tg_w3[cur], dextents<int32_t, 2>(64, 32));
      op.run(xs, tw1, acc_g);
      op.run(xs, tw3, acc_u);
    }
    if (more) {
      xbf_unpack16(tg_w1[nxt] + w_dst, q1, s1);
      xbf_unpack16(tg_w3[nxt] + w_dst, q3, s3);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float (*vals)[32] = (threadgroup float (*)[32])(&tg_w1[0][0]);
  if (sg_active) {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) {
      if (acc_g.is_valid_element(i)) {
        const auto idx = acc_g.get_multidimensional_index(i);
        const uint lr = sg_r0 + uint(idx[1]), col = uint(idx[0]);
        if (lr < nr) {
          const float g = ds_clip(float(bfloat(acc_g[i])), -INFINITY, a.limit);
          const float u = ds_clip(float(bfloat(acc_u[i])), -a.limit, a.limit);
          const float v = g / (1.0f + precise::exp(-g)) * u * wts[pairs[first + lr]];
          vals[lr][col] = float(bfloat(v));
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < nr; r += 4u) {
    const float v = vals[r][lane];
    const float amax = simd_max(fabs(v));
    const bool bad = simd_any(!isfinite(v));
    const int s = ds_exp(amax);
    const float q = ds_val(ds_code(min(fabs(v) * ds_pow2(-s), 448.0f), signbit(v))) * ds_pow2(s);
    act[(first + r) * a.N + n0 + lane] = bfloat(bad ? NAN : q);
  }
}

// Inactive-SG skip (`mlx #4352`) BF16 NAX down: full nr==64 keeps 64x64x64 fast path; partial nr<64 skips inactive SGs!
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xbf_down_sgskip(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant XmArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat tg_buf[2][64 * 64];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  if (w.w2p == nullptr) return;
  const uint K = a.K, G = K >> 5u, nb = K >> 6u, n0 = tg.x * 64u, first = tile.y, nr = tile.z;
  if (n0 >= a.N) return;

  const uint wrow = tid >> 1u;
  const uint g_sub = tid & 1u;
  const bool wlive = (n0 + wrow) < a.N;
  const uint wrow_clamped = min(n0 + wrow, a.N - 1u);
  const device uchar* wp_base = w.w2p + ulong(wrow_clamped) * (K >> 1u) + g_sub * 16u;
  const K3ScaleView ws_v = k3_scale_view(w.w2s, wrow_clamped, G);
  const uint w_dst = wrow * 64u + g_sub * 32u;

  if (nr == 64u) {
    constexpr auto d64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d64, execution_simdgroups<4>> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)(act + ulong(first) * K),
                                                                  dextents<int32_t, 2>(int(K), 64));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(tg_buf[0], dextents<int32_t, 2>(64, 64));
    auto xs0 = xt.slice<64, 64>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(xs0)>,
                                                     metal::remove_addrspace_t<decltype(tw0)>, float>();
    const int cap = acc.get_capacity();
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) acc[i] = 0.0f;

    uint4 wnx = wlive ? *(const device uint4*)(wp_base) : uint4(0);
    uchar snx = wlive ? k3_scale_at(ws_v, g_sub) : 127u;
    xbf_stage_w32(tg_buf[0] + w_dst, wnx, snx, wlive);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < nb; ++b) {
      const bool more = (b + 1u) < nb;
      if (more && wlive) {
        wnx = *(const device uint4*)(wp_base + (b + 1u) * 32u);
        snx = k3_scale_at(ws_v, g_sub + (b + 1u) * 2u);
      }
      auto xs = xt.slice<64, 64>(int(b * 64u), 0);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_buf[b & 1u], dextents<int32_t, 2>(64, 64));
      op.run(xs, tw, acc);
      if (more) {
        xbf_stage_w32(tg_buf[(b + 1u) & 1u] + w_dst, wnx, snx, wlive);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (n0 + 64u <= a.N) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> yt(out + ulong(first) * a.N + n0,
                                                                    dextents<int32_t, 2>(int(a.N), 64));
      auto out_bf = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(xs0)>,
                                                          metal::remove_addrspace_t<decltype(tw0)>, bfloat>();
      _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) out_bf[i] = bfloat(acc[i]);
      out_bf.store(yt);
    } else {
      _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint rr = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (cc < a.N) out[ulong(first + rr) * a.N + cc] = bfloat(acc[i]);
      }
    }
    return;
  }

  const uint sg_r0 = sg * 16u;
  const bool sg_active = sg_r0 < nr;
  constexpr auto d16 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d16, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx_sg(tg_buf[1] + sg_r0 * 64u, dextents<int32_t, 2>(64, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(tg_buf[0], dextents<int32_t, 2>(64, 64));
  auto acc = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tx_sg)>,
                                                   metal::remove_addrspace_t<decltype(tw)>, float>();
  const int cap = acc.get_capacity();
  if (sg_active) {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) acc[i] = 0.0f;
  }

  const uint xr = tid >> 1u;
  const uint xcol = (tid & 1u) * 32u;
  const bool xlive = xr < nr;
  const device bfloat* xsrc = act + ulong(first + min(xr, nr - 1u)) * K + xcol;
  threadgroup uint4* xdst4 = (threadgroup uint4*)(tg_buf[1] + xr * 64u + xcol);

  for (uint b = 0u; b < nb; ++b) {
    if (xlive) {
      const device uint4* xs4 = (const device uint4*)(xsrc + b * 64u);
      xdst4[0] = xs4[0]; xdst4[1] = xs4[1]; xdst4[2] = xs4[2]; xdst4[3] = xs4[3];
    } else if (xr < ((nr + 15u) & ~15u)) {
      xdst4[0] = uint4(0); xdst4[1] = uint4(0); xdst4[2] = uint4(0); xdst4[3] = uint4(0);
    }
    const uint4 wq = wlive ? *(const device uint4*)(wp_base + b * 32u) : uint4(0);
    const uchar sc = wlive ? k3_scale_at(ws_v, g_sub + b * 2u) : 127u;
    xbf_stage_w32(tg_buf[0] + w_dst, wq, sc, wlive);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      op.run(tx_sg, tw, acc);
    }
    if (b + 1u < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg_active) {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint rr = sg_r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
        if (rr < nr && cc < a.N) out[ulong(first + rr) * a.N + cc] = bfloat(acc[i]);
      }
    }
  }
}

// ============================================================================
// Opt-in INT8xINT8->INT32 NAX Routed MXFP4 Experts (BM=64, BK=128 double-buffered, low reg pressure!)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xi8_quant(
    device const bfloat* X [[buffer(0)]], device int8_t* XI8 [[buffer(1)]], device float* XSC [[buffer(2)]],
    constant uint2& a [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint K = a.x, rows = a.y, blk = tgid.x, row = tgid.y;
  if (row >= rows || blk >= (K >> 7u)) return;
  const uint k0 = blk * 128u + lane * 4u;
  const bfloat4 v = *(const device bfloat4*)(X + ulong(row) * K + k0);
  const float4 f = float4(v);
  const float lmax = max(max(fabs(f.x), fabs(f.y)), max(fabs(f.z), fabs(f.w)));
  const float amax = simd_max(lmax);
  const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) XSC[ulong(row) * (K >> 7u) + blk] = sc;
  char4 q;
  q.x = int8_t(clamp(rint(f.x * inv), -127.0f, 127.0f));
  q.y = int8_t(clamp(rint(f.y * inv), -127.0f, 127.0f));
  q.z = int8_t(clamp(rint(f.z * inv), -127.0f, 127.0f));
  q.w = int8_t(clamp(rint(f.w * inv), -127.0f, 127.0f));
  *(device char4*)(XI8 + ulong(row) * K + k0) = q;
}

constant constexpr int8_t xi8_e2m1_x16[16] = {
    0, 8, 16, 24, 32, 48, 64, 96,
    0, -8, -16, -24, -32, -48, -64, -96};

inline int8_t xi8_shift_e2m1(int8_t v, uint d) {
  if (d == 0u) return v;
  if (d <= 3u) return int8_t(int(v) >> d);
  if (d >= 8u) return int8_t(0);
  const int av = abs(int(v));
  const int q = (av + (1 << (d - 1u))) >> d;
  return int8_t(v < 0 ? -q : q);
}

inline void xi8_stage_w32(threadgroup int8_t* tg_w, threadgroup float* tg_ws,
                          device const uchar* wp, device const uchar* ws,
                          uint n0, uint N, uint K, uint g0, uint tid) {
  const uint wrow = tid >> 2u;
  const uint gs = tid & 3u;
  const uint G = K >> 5u;
  const bool live = (n0 + wrow) < N;
  const uint row_c = min(n0 + wrow, N - 1u);
  const K3ScaleView ws_v = k3_scale_view(ws, row_c, G);
  const uchar e = live ? k3_scale_at(ws_v, g0 + gs) : 0u;
  const bool e_valid = live && (e < 255u);
  const uint e_eff = e_valid ? uint(e) : 0u;
  uint emax = max(e_eff, simd_shuffle_xor(e_eff, ushort(1)));
  emax = max(emax, simd_shuffle_xor(emax, ushort(2)));
  uint any_valid = e_valid ? 1u : 0u;
  any_valid |= simd_shuffle_xor(any_valid, ushort(1));
  any_valid |= simd_shuffle_xor(any_valid, ushort(2));
  if (gs == 0u) tg_ws[wrow] = (live && any_valid != 0u && emax < 255u) ? (xbf_e8m0_raw(uchar(emax)) * (1.0f / 16.0f)) : 0.0f;
  const uint d = emax - e_eff;
  threadgroup char4* dst4 = (threadgroup char4*)(tg_w + wrow * 128u + gs * 32u);
  if (!e_valid || any_valid == 0u || emax >= 255u || d >= 8u) {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; ++i) dst4[i] = char4(0);
    return;
  }
  const uint4 wq = *(const device uint4*)(wp + ulong(row_c) * (K >> 1u) + (g0 + gs) * 16u);
  if (d <= 3u) {
    const int sh = int(d);
    _Pragma("clang loop unroll(full)") for (int w = 0; w < 4; ++w) {
      const uint word = wq[w];
      const uint b0 = word & 0xFFu, b1 = (word >> 8) & 0xFFu;
      const uint b2 = (word >> 16) & 0xFFu, b3 = word >> 24;
      dst4[w * 2 + 0] = char4(
          int8_t(int(xi8_e2m1_x16[b0 & 0xFu]) >> sh), int8_t(int(xi8_e2m1_x16[b0 >> 4]) >> sh),
          int8_t(int(xi8_e2m1_x16[b1 & 0xFu]) >> sh), int8_t(int(xi8_e2m1_x16[b1 >> 4]) >> sh));
      dst4[w * 2 + 1] = char4(
          int8_t(int(xi8_e2m1_x16[b2 & 0xFu]) >> sh), int8_t(int(xi8_e2m1_x16[b2 >> 4]) >> sh),
          int8_t(int(xi8_e2m1_x16[b3 & 0xFu]) >> sh), int8_t(int(xi8_e2m1_x16[b3 >> 4]) >> sh));
    }
  } else {
    _Pragma("clang loop unroll(full)") for (int w = 0; w < 4; ++w) {
      const uint word = wq[w];
      const uint b0 = word & 0xFFu, b1 = (word >> 8) & 0xFFu;
      const uint b2 = (word >> 16) & 0xFFu, b3 = word >> 24;
      dst4[w * 2 + 0] = char4(
          xi8_shift_e2m1(xi8_e2m1_x16[b0 & 0xFu], d), xi8_shift_e2m1(xi8_e2m1_x16[b0 >> 4], d),
          xi8_shift_e2m1(xi8_e2m1_x16[b1 & 0xFu], d), xi8_shift_e2m1(xi8_e2m1_x16[b1 >> 4], d));
      dst4[w * 2 + 1] = char4(
          xi8_shift_e2m1(xi8_e2m1_x16[b2 & 0xFu], d), xi8_shift_e2m1(xi8_e2m1_x16[b2 >> 4], d),
          xi8_shift_e2m1(xi8_e2m1_x16[b3 & 0xFu], d), xi8_shift_e2m1(xi8_e2m1_x16[b3 >> 4], d));
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xi8_quant_gather(
    device const bfloat* hq2 [[buffer(0)]], device const uint* pairs [[buffer(1)]],
    device int8_t* XI8 [[buffer(2)]], device float* XSC [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint K = a.x, pairs_n = a.y, topk = a.z;
  const uint blk = tgid.x, p = tgid.y;
  if (p >= pairs_n || blk >= (K >> 7u)) return;
  const uint row = pairs[p] / topk;
  const uint k0 = blk * 128u + lane * 4u;
  const float4 f = float4(*(const device bfloat4*)(hq2 + ulong(row) * K + k0));
  const float lmax = max(max(fabs(f.x), fabs(f.y)), max(fabs(f.z), fabs(f.w)));
  const float amax = simd_max(lmax);
  const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) XSC[ulong(p) * (K >> 7u) + blk] = sc;
  char4 q;
  q.x = int8_t(clamp(rint(f.x * inv), -127.0f, 127.0f));
  q.y = int8_t(clamp(rint(f.y * inv), -127.0f, 127.0f));
  q.z = int8_t(clamp(rint(f.z * inv), -127.0f, 127.0f));
  q.w = int8_t(clamp(rint(f.w * inv), -127.0f, 127.0f));
  *(device char4*)(XI8 + ulong(p) * K + k0) = q;
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xi8_up(
    device const int8_t* xi8_gath [[buffer(0)]], device const float* xsc_gath [[buffer(1)]],
    device const ExpertPtrs* table [[buffer(2)]], device const uint4* tiles [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant XmArgs& a [[buffer(6)]], device const float* wts [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup int8_t tg_w1[2][32 * 128];
  alignas(16) threadgroup int8_t tg_w3[2][32 * 128];
  threadgroup float tg_w1s[2][32];
  threadgroup float tg_w3s[2][32];
  threadgroup float tg_xs[2][64];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  if (w.w1p == nullptr) return;
  const uint K = a.K, nb = K >> 7u, n0 = tg.x * 32u, first = tile.y, nr = tile.z;
  if (n0 >= a.N) return;

  constexpr auto shape_mul = matmul2d_descriptor(64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto shape_mac = matmul2d_descriptor(64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroups<4>> op_mul;
  matmul2d<shape_mac, execution_simdgroups<4>> op_mac;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> xa((device int8_t*)(xi8_gath + ulong(first) * K),
                                                                dextents<int32_t, 2>(int(K), 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw0(tg_w1[0], dextents<int32_t, 2>(128, 32));
  auto a_init = xa.slice<64, 64>(0, 0);
  auto b_init = tw0.slice<64, 32>(0, 0);
  auto acc_i32 = op_mac.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_init)>,
                                                           metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();
  float acc_g[16], acc_u[16];
  _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 16u; ++e) { acc_g[e] = 0.0f; acc_u[e] = 0.0f; }

  xi8_stage_w32(tg_w1[0], tg_w1s[0], w.w1p, w.w1s, n0, a.N, K, 0u, tid);
  xi8_stage_w32(tg_w3[0], tg_w3s[0], w.w3p, w.w3s, n0, a.N, K, 0u, tid);
  if (tid < 64u) tg_xs[0][tid] = (tid < nr) ? xsc_gath[ulong(first + tid) * nb] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint b = 0u; b < nb; ++b) {
    const uint cur = b & 1u, nxt = cur ^ 1u;
    const bool more = (b + 1u) < nb;
    auto a0 = xa.slice<64, 64>(int(b * 128u), 0);
    auto a1 = xa.slice<64, 64>(int(b * 128u + 64u), 0);
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw1(tg_w1[cur], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw3(tg_w3[cur], dextents<int32_t, 2>(128, 32));
    auto w1_0 = tw1.slice<64, 32>(0, 0);
    auto w1_1 = tw1.slice<64, 32>(64, 0);
    op_mul.run(a0, w1_0, acc_i32);
    op_mac.run(a1, w1_1, acc_i32);
    _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const auto idx = acc_i32.get_multidimensional_index(e);
        acc_g[e] += (tg_xs[cur][uint(idx[1])] * tg_w1s[cur][uint(idx[0])]) * float(acc_i32[e]);
      }
    }
    auto w3_0 = tw3.slice<64, 32>(0, 0);
    auto w3_1 = tw3.slice<64, 32>(64, 0);
    op_mul.run(a0, w3_0, acc_i32);
    op_mac.run(a1, w3_1, acc_i32);
    _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const auto idx = acc_i32.get_multidimensional_index(e);
        acc_u[e] += (tg_xs[cur][uint(idx[1])] * tg_w3s[cur][uint(idx[0])]) * float(acc_i32[e]);
      }
    }
    if (more) {
      xi8_stage_w32(tg_w1[nxt], tg_w1s[nxt], w.w1p, w.w1s, n0, a.N, K, (b + 1u) * 4u, tid);
      xi8_stage_w32(tg_w3[nxt], tg_w3s[nxt], w.w3p, w.w3s, n0, a.N, K, (b + 1u) * 4u, tid);
      if (tid < 64u) tg_xs[nxt][tid] = (tid < nr) ? xsc_gath[ulong(first + tid) * nb + (b + 1u)] : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float (*vals)[32] = (threadgroup float (*)[32])(&tg_w1[0][0]);
  _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), col = uint(idx[0]);
      if (lr < nr) {
        const float g = ds_clip(float(bfloat(acc_g[e])), -INFINITY, a.limit);
        const float u = ds_clip(float(bfloat(acc_u[e])), -a.limit, a.limit);
        const float v = g / (1.0f + precise::exp(-g)) * u * wts[pairs[first + lr]];
        vals[lr][col] = float(bfloat(v));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < nr; r += 4u) {
    const float v = vals[r][lane];
    const float amax = simd_max(fabs(v));
    const bool bad = simd_any(!isfinite(v));
    const int s = ds_exp(amax);
    const float q = ds_val(ds_code(min(fabs(v) * ds_pow2(-s), 448.0f), signbit(v))) * ds_pow2(s);
    act[(first + r) * a.N + n0 + lane] = bfloat(bad ? NAN : q);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_xi8_down(
    device const int8_t* act_i8 [[buffer(0)]], device const float* act_sc [[buffer(1)]],
    device const ExpertPtrs* table [[buffer(2)]], device const uint4* tiles [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant XmArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup int8_t tg_buf[2][64 * 128];
  threadgroup float tg_ws[2][64];
  threadgroup float tg_xs[2][64];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  if (w.w2p == nullptr) return;
  const uint K = a.K, nb = K >> 7u, n0 = tg.x * 64u, first = tile.y, nr = tile.z;
  if (n0 >= a.N) return;

  constexpr auto shape_mul = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto shape_mac = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroups<4>> op_mul;
  matmul2d<shape_mac, execution_simdgroups<4>> op_mac;

  if (nr == 64u) {
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> xa((device int8_t*)(act_i8 + ulong(first) * K),
                                                                  dextents<int32_t, 2>(int(K), 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw0(tg_buf[0], dextents<int32_t, 2>(128, 64));
    auto a_init = xa.slice<64, 64>(0, 0);
    auto b_init = tw0.slice<64, 64>(0, 0);
    auto acc_i32 = op_mac.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_init)>,
                                                             metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
    const uint cap = acc_i32.get_capacity();
    float acc_f[32];
    _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 32u; ++e) acc_f[e] = 0.0f;

    xi8_stage_w32(tg_buf[0], tg_ws[0], w.w2p, w.w2s, n0, a.N, K, 0u, tid);
    xi8_stage_w32(tg_buf[0] + 32 * 128, tg_ws[0] + 32, w.w2p, w.w2s, n0 + 32u, a.N, K, 0u, tid);
    if (tid < 64u) tg_xs[0][tid] = act_sc[ulong(first + tid) * nb];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < nb; ++b) {
      const uint cur = b & 1u, nxt = cur ^ 1u;
      const bool more = (b + 1u) < nb;
      auto a0 = xa.slice<64, 64>(int(b * 128u), 0);
      auto a1 = xa.slice<64, 64>(int(b * 128u + 64u), 0);
      tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw(tg_buf[cur], dextents<int32_t, 2>(128, 64));
      auto b0 = tw.slice<64, 64>(0, 0);
      auto b1 = tw.slice<64, 64>(64, 0);
      op_mul.run(a0, b0, acc_i32);
      op_mac.run(a1, b1, acc_i32);
      _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 32u; ++e) {
        if (e < cap) {
          const auto idx = acc_i32.get_multidimensional_index(e);
          acc_f[e] += (tg_xs[cur][uint(idx[1])] * tg_ws[cur][uint(idx[0])]) * float(acc_i32[e]);
        }
      }
      if (more) {
        xi8_stage_w32(tg_buf[nxt], tg_ws[nxt], w.w2p, w.w2s, n0, a.N, K, (b + 1u) * 4u, tid);
        xi8_stage_w32(tg_buf[nxt] + 32 * 128, tg_ws[nxt] + 32, w.w2p, w.w2s, n0 + 32u, a.N, K, (b + 1u) * 4u, tid);
        if (tid < 64u) tg_xs[nxt][tid] = act_sc[ulong(first + tid) * nb + (b + 1u)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (n0 + 64u <= a.N) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> yt(out + ulong(first) * a.N + n0,
                                                                    dextents<int32_t, 2>(int(a.N), 64));
      auto out_bf = op_mac.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_init)>,
                                                              metal::remove_addrspace_t<decltype(b_init)>, bfloat>();
      _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 32u; ++e) {
        if (e < cap) out_bf[e] = bfloat(acc_f[e]);
      }
      out_bf.store(yt);
    } else {
      _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 32u; ++e) {
        if (e < cap) {
          const auto idx = acc_i32.get_multidimensional_index(e);
          const uint rr = uint(idx[1]), cc = n0 + uint(idx[0]);
          if (cc < a.N) out[ulong(first + rr) * a.N + cc] = bfloat(acc_f[e]);
        }
      }
    }
  } else {
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx(tg_buf[1], dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw(tg_buf[0], dextents<int32_t, 2>(128, 64));
    auto a0 = tx.slice<64, 64>(0, 0);
    auto a1 = tx.slice<64, 64>(64, 0);
    auto b0 = tw.slice<64, 64>(0, 0);
    auto b1 = tw.slice<64, 64>(64, 0);
    auto acc_i32 = op_mac.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>,
                                                             metal::remove_addrspace_t<decltype(b0)>, int32_t>();
    const uint cap = acc_i32.get_capacity();
    float acc_f[32];
    _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 32u; ++e) acc_f[e] = 0.0f;
    const uint xr = tid >> 1u;
    const uint xh = (tid & 1u) * 64u;
    const device int8_t* xsrc = act_i8 + ulong(first + min(xr, nr - 1u)) * K + xh;
    const device float*  xssrc = act_sc + ulong(first + min(xr, nr - 1u)) * nb;
    threadgroup uint4*   xdst4 = (threadgroup uint4*)(tg_buf[1] + xr * 128u + xh);

    for (uint b = 0u; b < nb; ++b) {
      if (xr < nr) {
        const device uint4* xs4 = (const device uint4*)(xsrc + b * 128u);
        xdst4[0] = xs4[0]; xdst4[1] = xs4[1]; xdst4[2] = xs4[2]; xdst4[3] = xs4[3];
        if (xh == 0u) tg_xs[0][xr] = xssrc[b];
      } else if (xh == 0u) {
        tg_xs[0][xr] = 0.0f;
      }
      xi8_stage_w32(tg_buf[0], tg_ws[0], w.w2p, w.w2s, n0, a.N, K, b * 4u, tid);
      xi8_stage_w32(tg_buf[0] + 32 * 128, tg_ws[0] + 32, w.w2p, w.w2s, n0 + 32u, a.N, K, b * 4u, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_mul.run(a0, b0, acc_i32);
      op_mac.run(a1, b1, acc_i32);
      _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 32u; ++e) {
        if (e < cap) {
          const auto idx = acc_i32.get_multidimensional_index(e);
          acc_f[e] += (tg_xs[0][uint(idx[1])] * tg_ws[0][uint(idx[0])]) * float(acc_i32[e]);
        }
      }
      if (b + 1u < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (uint e = 0u; e < 32u; ++e) {
      if (e < cap) {
        const auto idx = acc_i32.get_multidimensional_index(e);
        const uint rr = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (rr < nr && cc < a.N) out[ulong(first + rr) * a.N + cc] = bfloat(acc_f[e]);
      }
    }
  }
}
