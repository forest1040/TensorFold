// DeepSeek V4.1 dense FP8 prompt rows: M5+ NAX BF16xBF16->FP32 matmul2d, with TF_SIMD_FRAGS exact fallback.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_DSV41_NAX_QUALIFIED
#define TF_DSV41_NAX_QUALIFIED 1
#endif

#if defined(TF_DSV41_NAX_QUALIFIED) && !defined(TF_SIMD_FRAGS) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define TF_DSV41_NAX 1
#else
#define TF_DSV41_NAX 0
#endif

#ifndef TF_CTL
#define TF_CTL 0
#endif

#ifndef TF_DSV41_M3_OPT
#define TF_DSV41_M3_OPT 0
#endif
#ifndef TF_DSV41_M3_BF16_STAGE
#define TF_DSV41_M3_BF16_STAGE 0
#endif

// Release blockGroups at hidden 5120: K x N, world 1.
#define TF_DSV41_WQ_A_K 5120
#define TF_DSV41_WQ_A_N 1280
#define TF_DSV41_WKV_K 5120
#define TF_DSV41_WKV_N 512
#define TF_DSV41_WQ_B_K 1280
#define TF_DSV41_WQ_B_N 32768
#define TF_DSV41_WO_A_K 4096
#define TF_DSV41_WO_A_N 1024
#define TF_DSV41_WO_B_K 8192
#define TF_DSV41_WO_B_N 5120
#define TF_DSV41_COMP_WKV_K 5120
#define TF_DSV41_COMP_WKV_N 512
#define TF_DSV41_COMP_WGATE_K 5120
#define TF_DSV41_COMP_WGATE_N 512
#define TF_DSV41_IX_WK_K 512
#define TF_DSV41_IX_WK_N 128
#define TF_DSV41_IX_WQ_B_K 1280
#define TF_DSV41_IX_WQ_B_N 4096
#define TF_DSV41_SHARED_W1_K 5120
#define TF_DSV41_SHARED_W1_N 2304
#define TF_DSV41_SHARED_W2_K 2304
#define TF_DSV41_SHARED_W2_N 5120
#define TF_DSV41_SHARED_W3_K 5120
#define TF_DSV41_SHARED_W3_N 2304
#define TF_DSV41_ENGRAM_WKV_K 6144
#define TF_DSV41_ENGRAM_WKV_N 25600

struct TfDsv41Fp8MmaArgs {
  uint K, N, R;
};

#ifndef TF_RS
#define TF_RS 4
#endif
#define TF_T (TF_RS * 32)

inline float tf_dsv41_mma_e4m3(uint code) {
  const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7))) * 256.0f;
  const float s = (code & 0x80u) ? -v : v;
  return (code & 0x7Fu) == 0x7Fu ? NAN : s;
}

inline float tf_dsv41_mma_e8m0(uint code) {
  if (code == 255u) return NAN;
  return as_type<float>(code == 0u ? 0x00400000u : code << 23);
}

// Two codes of a word (bytes b, b + 2) as a half2 holding value / 256, sign included.
inline half2 tf_dsv41_mma_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8));
}

#if TF_DSV41_NAX

// E4M3 (3 mantissa bits) x power-of-two UE8M0 fits bit-exactly in bfloat (7 mantissa bits, 8 exponent bits).
inline void tf_dsv41_nax_stage16(threadgroup bfloat* dst, uint4 w, uint scode) {
  const uint4 mag = w & 0x7F7F7F7Fu;
  if (scode > 246u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc = tf_dsv41_mma_e8m0(scode);
    for (uint j = 0; j < 4; ++j) {
      bfloat4 v;
      for (uint b = 0; b < 4; ++b) v[b] = bfloat(tf_dsv41_mma_e4m3((w[j] >> (8 * b)) & 0xFFu) * sc);
      *(threadgroup bfloat4*)(dst + 4 * j) = v;
    }
    return;
  }
  const float x256 = tf_dsv41_mma_e8m0(scode) * 256.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
    const half2 p = tf_dsv41_mma_h2(w[j]), q = tf_dsv41_mma_h2(w[j] >> 8);
    *(threadgroup bfloat4*)(dst + 4 * j) = bfloat4(float4(p.x, q.x, p.y, q.y) * x256);
  }
}

inline void tf_dsv41_nax_zero16(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 16; j += 4) *(threadgroup bfloat4*)(dst + j) = bfloat4(0);
}

// Group 8-row strips across N so active X strips and W tiles stay SLC-resident.
inline uint2 tf_dsv41_nax_swizzle(uint2 tg, uint2 grid) {
  const uint sw = 8u;
  const uint id = tg.y * grid.x + tg.x;
  const uint band = id / (grid.x * sw);
  const uint rem = id % (grid.x * sw);
  const uint rows_in_band = min(sw, grid.y - band * sw);
  return uint2(rem / rows_in_band, band * sw + rem % rows_in_band);
}

// Stage 16 BF16 activations per thread into a 64x32 threadgroup block for partial row tiles or TF_CTL == 1.
inline void tf_dsv41_nax_stage_x(threadgroup bfloat* dst, const device ushort* X, uint r0, uint g, uint K, uint R,
                                 uint tid) {
  const uint xr = tid >> 1, xc = (tid & 1u) * 16u;
  threadgroup bfloat* out = dst + xr * 32u + xc;
  if (r0 + xr >= R) {
    tf_dsv41_nax_zero16(out);
    return;
  }
  const uint4 raw = *(const device uint4*)(X + ulong(r0 + xr) * K + g * 32u + xc);
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
    bfloat2 p = as_type<bfloat2>(raw[j]);
    if (TF_CTL == 1) {
      if (!isfinite(float(p.x))) p.x = bfloat(0.0f);
      if (!isfinite(float(p.y))) p.y = bfloat(0.0f);
    }
    *(threadgroup bfloat2*)(out + 2 * j) = p;
  }
  const uint4 raw2 = *(const device uint4*)(X + ulong(r0 + xr) * K + g * 32u + xc + 8u);
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
    bfloat2 p = as_type<bfloat2>(raw2[j]);
    if (TF_CTL == 1) {
      if (!isfinite(float(p.x))) p.x = bfloat(0.0f);
      if (!isfinite(float(p.y))) p.y = bfloat(0.0f);
    }
    *(threadgroup bfloat2*)(out + 8u + 2 * j) = p;
  }
}

// M5+ NAX 64x64x32 tile on 4 simdgroups (128 threads, 8192 B TG memory): 8-group blocked FP32 sums.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(TF_T)]] void tf_dsv41_fp8_mma(
    const device ushort* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device T* Y [[buffer(3)]],
    constant TfDsv41Fp8MmaArgs& a [[buffer(4)]],
    uint2 tg_raw [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  (void)lane;
  (void)sg;
  threadgroup bfloat wt[2][64 * 32];
  const uint2 tg = tf_dsv41_nax_swizzle(tg_raw, grid);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, groups = a.K / 32u;
  const uint e0 = tid * 16u, wrow = e0 / 32u, wcol = e0 % 32u;
  const bool wlive = n0 + wrow < a.N;
  const device uchar* Wt = W + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol;
  const device uchar* Sn = S + ulong(min(tg.x * 2u + (wrow >> 5), a.N / 32u - 1u)) * groups;
  constexpr auto d_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac =
      matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb0(wt[0], dextents<int32_t, 2>(32, 64));
  auto tot = op_mac.template get_destination_cooperative_tensor<
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
      metal::remove_addrspace_t<decltype(tb0)>, float>();
  auto blk = op_mac.template get_destination_cooperative_tensor<
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
      metal::remove_addrspace_t<decltype(tb0)>, float>();
  _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] = 0.0f;

  if (r0 + 64u <= a.R && TF_CTL != 1) {
    uint4 wnx = wlive ? *(const device uint4*)(Wt) : uint4(0);
    uint snx = wlive ? Sn[0] : 127u;
    if (wlive) tf_dsv41_nax_stage16(wt[0] + e0, wnx, snx);
    else tf_dsv41_nax_zero16(wt[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt((device bfloat*)(X + ulong(r0) * a.K),
                                                                  dextents<int32_t, 2>(int(a.K), 64));
    for (uint g = 0; g < groups; ++g) {
      const bool more = g + 1u < groups;
      if (more && wlive) {
        wnx = *(const device uint4*)(Wt + (g + 1u) * 32u);
        snx = Sn[g + 1u];
      }
      auto xg = xt.slice<32, 64>(int(g * 32u), 0);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb(wt[g & 1u], dextents<int32_t, 2>(32, 64));
      if (TF_CTL == 3) {
        op_mul.run(xg, tb, blk);
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += float(half(blk[i]));
      } else {
        if ((g & 7u) == 0u) op_mul.run(xg, tb, blk);
        else op_mac.run(xg, tb, blk);
        if (TF_CTL == 2 && g == 0u) {
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += blk[i];
        }
        if ((g & 7u) == 7u || !more) {
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += blk[i];
        }
      }
      if (more) {
        if (wlive) tf_dsv41_nax_stage16(wt[(g + 1u) & 1u] + e0, wnx, snx);
        else tf_dsv41_nax_zero16(wt[(g + 1u) & 1u] + e0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    // Partial row tile or TF_CTL == 1: reuse wt[1] for staged X to stay at 8192 B TG memory with zero OOB reads.
    for (uint g = 0; g < groups; ++g) {
      if (wlive) tf_dsv41_nax_stage16(wt[0] + e0, *(const device uint4*)(Wt + g * 32u), Sn[g]);
      else tf_dsv41_nax_zero16(wt[0] + e0);
      tf_dsv41_nax_stage_x(wt[1], X, r0, g, a.K, a.R, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> xs(wt[1], dextents<int32_t, 2>(32, 64));
      if (TF_CTL == 3) {
        op_mul.run(xs, tb0, blk);
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += float(half(blk[i]));
      } else {
        if ((g & 7u) == 0u) op_mul.run(xs, tb0, blk);
        else op_mac.run(xs, tb0, blk);
        if (TF_CTL == 2 && g == 0u) {
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += blk[i];
        }
        if ((g & 7u) == 7u || g + 1u == groups) {
          _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) tot[i] += blk[i];
        }
      }
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (r0 + 64u <= a.R && n0 + 64u <= a.N) {
    tensor<device T, dextents<int32_t, 2>, tensor_inline> yt(Y + ulong(r0) * a.N + n0,
                                                             dextents<int32_t, 2>(int(a.N), 64));
    if constexpr (is_same_v<T, float>) {
      tot.store(yt);
    } else {
      auto out_bf = op_mac.template get_destination_cooperative_tensor<
          tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
          metal::remove_addrspace_t<decltype(tb0)>, bfloat>();
      _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) out_bf[i] = bfloat(tot[i]);
      out_bf.store(yt);
    }
  } else {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < 32; ++i) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.R && cc < a.N) Y[ulong(rr) * a.N + cc] = T(tot[i]);
    }
  }
  if (TF_CTL == 4 && tg_raw.x == 0u && tg_raw.y == 0u && tid == 0u) Y[ulong(a.R) * a.N] = T(1.0f);
}

// ============================================================================
// Direct Zero-TG-SRAM FP16 NAX (`half x half -> float`, 112 TFLOPs on M5 Ultra)
// & Opt-in Zero-TG-SRAM INT8 per-block-128 FP32-scaled NAX (`int8 x int8 -> int32`)
// ============================================================================

// Convert X [R, K] bfloat -> XH [R, K] half (clamped to finite half range). Grid: (K/256, R, 1), TG: (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_fp8_x_to_fp16(
    const device bfloat* X [[buffer(0)]], device half* XH [[buffer(1)]],
    constant uint2& a [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint K = a.x, rows = a.y, row = tgid.y, k0 = tgid.x * 256u + lane * 8u;
  if (row >= rows || k0 >= K) return;
  const bfloat4 v0 = *(const device bfloat4*)(X + ulong(row) * K + k0);
  const bfloat4 v1 = *(const device bfloat4*)(X + ulong(row) * K + k0 + 4u);
  *(device half4*)(XH + ulong(row) * K + k0)      = half4(clamp(float4(v0), -65504.0f, 65504.0f));
  *(device half4*)(XH + ulong(row) * K + k0 + 4u) = half4(clamp(float4(v1), -65504.0f, 65504.0f));
}

// Convert FP8 weights W [N, K] E4M3 + S [N/32, K/32] E8M0 -> WH [N, K] half ONCE per projection (100% coalesced!).
// Grid: (K/256, N, 1), TG: (32, 1, 1) -> each lane converts 8 contiguous FP8 weights (uint2 -> 2 x half4).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_fp8_w_to_fp16(
    const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]],
    device half* WH [[buffer(2)]], constant uint2& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint K = a.x, N = a.y, groups = K >> 5u;
  const uint row = tgid.y, blk = tgid.x;
  const uint k0 = blk * 256u + lane * 8u;
  if (row >= N || k0 >= K) return;
  const uint g = k0 >> 5u;
  const uint scode = S[ulong(row >> 5u) * groups + g];
  const float x256 = tf_dsv41_mma_e8m0(scode) * 256.0f;
  const uint2 raw = *(const device uint2*)(W + ulong(row) * K + k0);
  const half2 p0 = tf_dsv41_mma_h2(raw.x), q0 = tf_dsv41_mma_h2(raw.x >> 8);
  const half2 p1 = tf_dsv41_mma_h2(raw.y), q1 = tf_dsv41_mma_h2(raw.y >> 8);
  *(device half4*)(WH + ulong(row) * K + k0)      = half4(clamp(float4(p0.x, q0.x, p0.y, q0.y) * x256, -65504.0f, 65504.0f));
  *(device half4*)(WH + ulong(row) * K + k0 + 4u) = half4(clamp(float4(p1.x, q1.x, p1.y, q1.y) * x256, -65504.0f, 65504.0f));
}

// Pure 0-byte TG-SRAM, Zero-Barrier FP16xFP16->FP32 NAX GEMM (64x64x64, swizzled, cooperative store, requires R%64==0 && N%64==0).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_fp16_direct(
    const device half* XH [[buffer(0)]], const device half* WH [[buffer(1)]],
    device T* Y [[buffer(2)]], constant TfDsv41Fp8MmaArgs& a [[buffer(3)]],
    uint2 tg_raw [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  (void)tid;
  const uint2 tg = tf_dsv41_nax_swizzle(tg_raw, grid);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u;
  if (r0 + 64u > a.R || n0 + 64u > a.N) return;
  constexpr auto d_mac =
      matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mac, execution_simdgroups<4>> op;

  tensor<device half, dextents<int32_t, 2>, tensor_inline> xt((device half*)(XH + ulong(r0) * a.K),
                                                              dextents<int32_t, 2>(int(a.K), 64));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> wt((device half*)(WH + ulong(n0) * a.K),
                                                              dextents<int32_t, 2>(int(a.K), 64));
  auto xs0 = xt.slice<64, 64>(0, 0);
  auto ws0 = wt.slice<64, 64>(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(xs0)>, metal::remove_addrspace_t<decltype(ws0)>, float>();
  const int cap = tot.get_capacity();
  _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) tot[i] = 0.0f;
  for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
    auto xg = xt.slice<64, 64>(int(k0), 0);
    auto wg = wt.slice<64, 64>(int(k0), 0);
    op.run(xg, wg, tot);
  }
  tensor<device T, dextents<int32_t, 2>, tensor_inline> yt(Y + ulong(r0) * a.N + n0,
                                                           dextents<int32_t, 2>(int(a.N), 64));
  if constexpr (is_same_v<T, float>) {
    tot.store(yt);
  } else {
    auto out_bf = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(xs0)>, metal::remove_addrspace_t<decltype(ws0)>, bfloat>();
    _Pragma("clang loop unroll(full)") for (int i = 0; i < cap; ++i) out_bf[i] = bfloat(tot[i]);
    out_bf.store(yt);
  }
}

// Per-128 symmetric INT8 quant of X [R, K] bfloat -> XI8 [R, K] int8 + XSC [R, K/128] float.
// Grid: (K/128, R, 1), TG: (32, 1, 1) -> 4 elements/lane!
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_fp8_quant_i8(
    const device bfloat* X [[buffer(0)]], device int8_t* XI8 [[buffer(1)]], device float* XSC [[buffer(2)]],
    constant uint2& a [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint K = a.x, rows = a.y, nb = K >> 7u, blk = tgid.x, row = tgid.y;
  if (row >= rows || blk >= nb) return;
  const uint k0 = blk * 128u + lane * 4u;
  const float4 f0 = float4(*(const device bfloat4*)(X + ulong(row) * K + k0));
  const float lmax = max(max(fabs(f0.x), fabs(f0.y)), max(fabs(f0.z), fabs(f0.w)));
  const float amax = simd_max(lmax);
  const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) XSC[ulong(row) * nb + blk] = sc;
  *(device char4*)(XI8 + ulong(row) * K + k0) = char4(
      int8_t(clamp(rint(f0.x * inv), -127.0f, 127.0f)), int8_t(clamp(rint(f0.y * inv), -127.0f, 127.0f)),
      int8_t(clamp(rint(f0.z * inv), -127.0f, 127.0f)), int8_t(clamp(rint(f0.w * inv), -127.0f, 127.0f)));
}

inline uint tf_fp8_max_mag_u4(uint4 v) {
  uint m = 0u;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint w = v[j] & 0x7F7F7F7Fu;
    m = max(m, max(max(w & 0xFFu, (w >> 8u) & 0xFFu), max((w >> 16u) & 0xFFu, w >> 24u)));
  }
  return m;
}

// Convert FP8 weights W [N, K] E4M3 + S [N/32, K/32] E8M0 -> WI8 [N, K] int8 + WSC [N, K/128] float.
// Grid: (K/128, N, 1), TG: (32, 1, 1) -> 32 lanes cover 4 x 32-element E8M0 blocks (8 lanes/group, 4 weights/lane).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_fp8_w_to_i8(
    const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]],
    device int8_t* WI8 [[buffer(2)]], device float* WSC [[buffer(3)]],
    constant uint2& a [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint K = a.x, N = a.y, groups = K >> 5u, nb = K >> 7u;
  const uint blk = tgid.x, row = tgid.y;
  if (row >= N || blk >= nb) return;
  const uint g = blk * 4u + (lane >> 3u);
  const uint k0 = blk * 128u + lane * 4u;
  const uint raw = *(const device uint*)(W + ulong(row) * K + k0);
  const uint scode = S[ulong(row >> 5u) * groups + g];
  const uint mag = raw & 0x7F7F7F7Fu;
  float4 f0;
  if (scode > 246u || (((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc_e = tf_dsv41_mma_e8m0(scode);
    f0 = float4(
        tf_dsv41_mma_e4m3(raw & 0xFFu) * sc_e,
        tf_dsv41_mma_e4m3((raw >> 8u) & 0xFFu) * sc_e,
        tf_dsv41_mma_e4m3((raw >> 16u) & 0xFFu) * sc_e,
        tf_dsv41_mma_e4m3((raw >> 24u) & 0xFFu) * sc_e);
    if (!isfinite(f0.x)) f0.x = 0.0f;
    if (!isfinite(f0.y)) f0.y = 0.0f;
    if (!isfinite(f0.z)) f0.z = 0.0f;
    if (!isfinite(f0.w)) f0.w = 0.0f;
  } else {
    const float x256 = tf_dsv41_mma_e8m0(scode) * 256.0f;
    const half2 p0 = tf_dsv41_mma_h2(raw), q0 = tf_dsv41_mma_h2(raw >> 8u);
    f0 = float4(p0.x, q0.x, p0.y, q0.y) * x256;
  }
  const float lmax = max(max(fabs(f0.x), fabs(f0.y)), max(fabs(f0.z), fabs(f0.w)));
  const float amax = simd_max(lmax);
  const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) WSC[ulong(row) * nb + blk] = sc;
  *(device char4*)(WI8 + ulong(row) * K + k0) = char4(
      int8_t(clamp(rint(f0.x * inv), -127.0f, 127.0f)), int8_t(clamp(rint(f0.y * inv), -127.0f, 127.0f)),
      int8_t(clamp(rint(f0.z * inv), -127.0f, 127.0f)), int8_t(clamp(rint(f0.w * inv), -127.0f, 127.0f)));
}

// Per-block-128 FP32-scaled INT8xINT8->INT32 NAX GEMM (64x64x64 x 2 steps per 128-blk, double-buffered 1 KiB scale SRAM, swizzled, coop store, requires R%64==0 && N%64==0 && K%128==0).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_fp8_nax_i8(
    const device int8_t* XI8 [[buffer(0)]], const device float* XSC [[buffer(1)]],
    const device int8_t* WI8 [[buffer(2)]], const device float* WSC [[buffer(3)]],
    device T* Y [[buffer(4)]], constant TfDsv41Fp8MmaArgs& a [[buffer(5)]],
    uint2 tg_raw [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint2 tg = tf_dsv41_nax_swizzle(tg_raw, grid);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, nb = a.K >> 7u;
  if (r0 + 64u > a.R || n0 + 64u > a.N || nb == 0u) return;

  constexpr auto shape_mul =
      matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto shape_mac =
      matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroups<4>> op_mul;
  matmul2d<shape_mac, execution_simdgroups<4>> op_mac;

  threadgroup float tg_as[2][64];
  threadgroup float tg_ws[2][64];
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> xa((device int8_t*)(XI8 + ulong(r0) * a.K),
                                                                dextents<int32_t, 2>(int(a.K), 64));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> xw((device int8_t*)(WI8 + ulong(n0) * a.K),
                                                                dextents<int32_t, 2>(int(a.K), 64));
  auto a_init = xa.slice<64, 64>(0, 0);
  auto b_init = xw.slice<64, 64>(0, 0);
  auto acc_i32 = op_mac.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>, metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto tot = op_mac.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>, metal::remove_addrspace_t<decltype(b_init)>, float>();
  const uint cap = acc_i32.get_capacity();
  _Pragma("clang loop unroll(full)") for (uint e = 0u; e < cap; ++e) tot[e] = 0.0f;

  if (tid < 64u) tg_as[0][tid] = XSC[ulong(r0 + tid) * nb];
  else           tg_ws[0][tid - 64u] = WSC[ulong(n0 + tid - 64u) * nb];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint b = 0u; b < nb; ++b) {
    const uint cur = b & 1u, nxt = cur ^ 1u;
    const bool more = (b + 1u) < nb;
    if (more) {
      if (tid < 64u) tg_as[nxt][tid] = XSC[ulong(r0 + tid) * nb + (b + 1u)];
      else           tg_ws[nxt][tid - 64u] = WSC[ulong(n0 + tid - 64u) * nb + (b + 1u)];
    }
    const int k0 = int(b * 128u);
    auto a0 = xa.slice<64, 64>(k0 +  0, 0); auto w0 = xw.slice<64, 64>(k0 +  0, 0);
    auto a1 = xa.slice<64, 64>(k0 + 64, 0); auto w1 = xw.slice<64, 64>(k0 + 64, 0);
    op_mul.run(a0, w0, acc_i32);
    op_mac.run(a1, w1, acc_i32);
    _Pragma("clang loop unroll(full)") for (uint e = 0u; e < cap; ++e) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      tot[e] += (tg_as[cur][uint(idx[1])] * tg_ws[cur][uint(idx[0])]) * float(acc_i32[e]);
    }
    if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  tensor<device T, dextents<int32_t, 2>, tensor_inline> yt(Y + ulong(r0) * a.N + n0,
                                                           dextents<int32_t, 2>(int(a.N), 64));
  if constexpr (is_same_v<T, float>) {
    tot.store(yt);
  } else {
    auto out_bf = op_mac.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a_init)>, metal::remove_addrspace_t<decltype(b_init)>, bfloat>();
    _Pragma("clang loop unroll(full)") for (uint e = 0u; e < cap; ++e) out_bf[e] = bfloat(tot[e]);
    out_bf.store(yt);
  }
}

template [[host_name("tf_dsv41_fp8_fp16_direct_f32")]]  [[kernel]] decltype(tf_dsv41_fp8_fp16_direct<float>)  tf_dsv41_fp8_fp16_direct<float>;
template [[host_name("tf_dsv41_fp8_fp16_direct_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_fp16_direct<bfloat>) tf_dsv41_fp8_fp16_direct<bfloat>;
template [[host_name("tf_dsv41_fp8_nax_i8_f32")]]       [[kernel]] decltype(tf_dsv41_fp8_nax_i8<float>)       tf_dsv41_fp8_nax_i8<float>;
template [[host_name("tf_dsv41_fp8_nax_i8_bf16")]]      [[kernel]] decltype(tf_dsv41_fp8_nax_i8<bfloat>)      tf_dsv41_fp8_nax_i8<bfloat>;

#else

#define TF_CPT (1024 / TF_T)
#define TF_LV 12
#define TF_LD 36
#define TF_BLK (2 * 32 * TF_LD)

// A bf16 already in a float's high half.
inline float tf_dsv41_mma_x(uint bits) {
  const float v = as_type<float>(bits);
  return (TF_CTL == 1 && !isfinite(v)) ? 0.0f : v;
}

// What a thread reads for two K groups before they are needed: weight codes, block scales, two X values a step.
struct TfDsv41MmaLoad {
  uint2 w[2];
  uint sc[2];
  uint x[2][4];
};

// The thread's fixed places: its weight codes (Wt), the column scales (Sn), its X row (Xt) and its staging slot.
struct TfDsv41MmaAt {
  const device uchar* Wt;
  const device uchar* Sn;
  const device ushort* Xt;
  bool live;
  uint groups, slot;
};

// Groups g0, g0 + 1 (those that exist): weight codes of the 32x32 blocks and the X row at k 8s + fn, 8s + fn + 1.
inline void tf_dsv41_mma_fetch(thread TfDsv41MmaLoad& l, thread const TfDsv41MmaAt& p, uint g0) {
  for (uint i = 0; i < 2; ++i) {
    const uint g = g0 + i;
    if (g >= p.groups) break;
#if TF_CPT == 8
    l.w[i] = *(const device uint2*)(p.Wt + g * 32);
#else
    l.w[i] = uint2(*(const device uint*)(p.Wt + g * 32), 0u);
#endif
    l.sc[i] = p.Sn[g];
    for (uint s = 0; s < 4; ++s) l.x[i][s] = p.live ? *(const device uint*)(p.Xt + g * 32 + 8 * s) : 0u;
  }
}

#if TF_DSV41_M3_BF16_STAGE
// P8 (splash #1037): BF16 threadgroup staging (9.2 KiB -> 3 TGs/core on M3 Ultra!) + native simdgroup_bfloat8x8 MMA.
// E4M3 (3 mantissa bits) x power-of-two UE8M0 fits bit-exactly in bfloat (7 mantissa bits, 8 exponent bits).
inline void tf_dsv41_mma_stage1_bf16(threadgroup bfloat* blk, uint2 w, uint scode) {
  const uint2 mag = w & 0x7F7F7F7Fu;
  threadgroup bfloat4* dst = (threadgroup bfloat4*)blk;
  if (scode == 0u || scode > 246u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc = tf_dsv41_mma_e8m0(scode);
    bfloat tmp[8];
    for (uint b = 0; b < TF_CPT; ++b) {
      tmp[b] = bfloat(tf_dsv41_mma_e4m3(((b < 4 ? w.x : w.y) >> (8 * (b % 4))) & 0xFFu) * sc);
    }
    for (uint i = 0; i < TF_CPT / 4; ++i) dst[i] = bfloat4(tmp[4 * i], tmp[4 * i + 1], tmp[4 * i + 2], tmp[4 * i + 3]);
    return;
  }
  const float x256 = tf_dsv41_mma_e8m0(scode) * 256.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < TF_CPT / 4; ++j) {
    const uint word = j == 0 ? w.x : w.y;
    const half2 p = tf_dsv41_mma_h2(word), q = tf_dsv41_mma_h2(word >> 8);
    dst[j] = bfloat4(float4(p.x, q.x, p.y, q.y) * x256);
  }
}

inline bfloat tf_dsv41_mma_x_bf16(uint bits16) {
  const bfloat v = as_type<bfloat>(ushort(bits16));
  return (TF_CTL == 1 && !isfinite(float(v))) ? bfloat(0.0f) : v;
}

inline void tf_dsv41_mma_root_bf16(thread float4 (&cur)[2], const threadgroup bfloat* wt, thread const uint (&x)[4]) {
  simdgroup_float8x8 acc[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  _Pragma("clang loop unroll(full)") for (uint s = 0; s < 4; ++s) {
    simdgroup_bfloat8x8 xa;
    xa.thread_elements()[0] = tf_dsv41_mma_x_bf16(x[s] & 0xFFFFu);
    xa.thread_elements()[1] = tf_dsv41_mma_x_bf16(x[s] >> 16);
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
      simdgroup_bfloat8x8 wb;
      simdgroup_load(wb, wt + 8 * j * TF_LD + 8 * s, TF_LD, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc[j], xa, wb, acc[j]);
    }
  }
  _Pragma("clang loop unroll(full)") for (uint h = 0; h < 2; ++h) {
    const float4 v = float4(acc[2 * h].thread_elements()[0], acc[2 * h].thread_elements()[1],
                            acc[2 * h + 1].thread_elements()[0], acc[2 * h + 1].thread_elements()[1]);
    cur[h] = TF_CTL == 3 ? float4(half4(v)) : v;
  }
}

inline void tf_dsv41_mma_pair_bf16(thread float4 (&r0)[2], thread float4 (&r1)[2], thread const TfDsv41MmaLoad& ld,
                                   thread TfDsv41MmaLoad& nx, threadgroup bfloat (&wt)[2][TF_BLK],
                                   thread const TfDsv41MmaAt& p, uint g0, uint b) {
  const bool more = g0 + 2 < p.groups;
  if (more) tf_dsv41_mma_fetch(nx, p, g0 + 2);
  tf_dsv41_mma_root_bf16(r0, wt[b & 1], ld.x[0]);
  if (g0 + 1 < p.groups) tf_dsv41_mma_root_bf16(r1, wt[b & 1] + 32 * TF_LD, ld.x[1]);
  if (more) {
    for (uint i = 0; i < 2; ++i)
      if (g0 + 2 + i < p.groups) tf_dsv41_mma_stage1_bf16(wt[(b + 1) & 1] + i * 32 * TF_LD + p.slot, nx.w[i], nx.sc[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif

#if TF_DSV41_M3_OPT
inline bool tf_dsv41_mma_bf16_half_exact(uint bits) {
  const uint mag = bits & 0x7FFFu;
  return mag == 0u || (mag >= 0x3880u && mag <= 0x477Fu);
}

inline void tf_dsv41_mma_stage1_h(threadgroup half* blk, uint2 w) {
  const uint2 mag = w & 0x7F7F7F7Fu;
  threadgroup half4* dst = (threadgroup half4*)blk;
  if (any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    half tmp[8];
    for (uint b = 0; b < TF_CPT; ++b) {
      const uint c = ((b < 4 ? w.x : w.y) >> (8 * (b % 4))) & 0xFFu;
      tmp[b] = (c & 0x7Fu) == 0x7Fu ? half(NAN) : as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)));
    }
    for (uint i = 0; i < TF_CPT / 4; ++i) dst[i] = half4(tmp[4 * i], tmp[4 * i + 1], tmp[4 * i + 2], tmp[4 * i + 3]);
    return;
  }
  for (uint j = 0; j < TF_CPT / 4; ++j) {
    const uint word = j == 0 ? w.x : w.y;
    const half2 p = tf_dsv41_mma_h2(word), q = tf_dsv41_mma_h2(word >> 8);
    dst[j] = half4(p.x, q.x, p.y, q.y);
  }
}

inline void tf_dsv41_mma_root_h(thread float4 (&cur)[2], const threadgroup half* wt, thread const uint (&x)[4], uint scode) {
  bool x_ok = (scode >= 24u && scode <= 230u);
  for (uint s = 0; s < 4; ++s) {
    x_ok = x_ok && tf_dsv41_mma_bf16_half_exact(x[s] & 0xFFFFu) && tf_dsv41_mma_bf16_half_exact(x[s] >> 16);
  }
  simdgroup_matrix<float, 8, 8> acc[4];
  for (uint j = 0; j < 4; ++j) acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
  if (simd_all(x_ok)) {
    for (uint s = 0; s < 4; ++s) {
      simdgroup_matrix<half, 8, 8> xa;
      xa.thread_elements()[0] = half(tf_dsv41_mma_x(x[s] << 16));
      xa.thread_elements()[1] = half(tf_dsv41_mma_x(x[s] & 0xFFFF0000u));
      for (uint j = 0; j < 4; ++j) {
        simdgroup_matrix<half, 8, 8> wb;
        simdgroup_load(wb, wt + 8 * j * TF_LD + 8 * s, TF_LD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[j], xa, wb, acc[j]);
      }
    }
    const float x256 = tf_dsv41_mma_e8m0(scode) * 256.0f;
    for (uint h = 0; h < 2; ++h) {
      const float4 v = float4(acc[2 * h].thread_elements()[0], acc[2 * h].thread_elements()[1],
                              acc[2 * h + 1].thread_elements()[0], acc[2 * h + 1].thread_elements()[1]) * x256;
      cur[h] = TF_CTL == 3 ? float4(half4(v)) : v;
    }
  } else {
    const float sc_e = tf_dsv41_mma_e8m0(scode);
    const float x256 = scode <= 247u ? (sc_e * 256.0f) : 1.0f;
    for (uint s = 0; s < 4; ++s) {
      simdgroup_matrix<float, 8, 8> xa;
      xa.thread_elements()[0] = tf_dsv41_mma_x(x[s] << 16);
      xa.thread_elements()[1] = tf_dsv41_mma_x(x[s] & 0xFFFF0000u);
      for (uint j = 0; j < 4; ++j) {
        simdgroup_matrix<half, 8, 8> wbh;
        simdgroup_load(wbh, wt + 8 * j * TF_LD + 8 * s, TF_LD, ulong2(0, 0), true);
        simdgroup_matrix<float, 8, 8> wb;
        const float w0 = float(wbh.thread_elements()[0]);
        const float w1 = float(wbh.thread_elements()[1]);
        wb.thread_elements()[0] = scode <= 247u ? (w0 * x256) : ((w0 * 256.0f) * sc_e);
        wb.thread_elements()[1] = scode <= 247u ? (w1 * x256) : ((w1 * 256.0f) * sc_e);
        simdgroup_multiply_accumulate(acc[j], xa, wb, acc[j]);
      }
    }
    for (uint h = 0; h < 2; ++h) {
      const float4 v = float4(acc[2 * h].thread_elements()[0], acc[2 * h].thread_elements()[1],
                              acc[2 * h + 1].thread_elements()[0], acc[2 * h + 1].thread_elements()[1]);
      cur[h] = TF_CTL == 3 ? float4(half4(v)) : v;
    }
  }
}

inline void tf_dsv41_mma_pair_h(thread float4 (&r0)[2], thread float4 (&r1)[2], thread const TfDsv41MmaLoad& ld,
                                thread TfDsv41MmaLoad& nx, threadgroup half (&wt)[2][TF_BLK],
                                thread const TfDsv41MmaAt& p, uint g0, uint b) {
  const bool more = g0 + 2 < p.groups;
  if (more) tf_dsv41_mma_fetch(nx, p, g0 + 2);
  tf_dsv41_mma_root_h(r0, wt[b & 1], ld.x[0], ld.sc[0]);
  if (g0 + 1 < p.groups) tf_dsv41_mma_root_h(r1, wt[b & 1] + 32 * TF_LD, ld.x[1], ld.sc[1]);
  if (more) {
    for (uint i = 0; i < 2; ++i)
      if (g0 + 2 + i < p.groups) tf_dsv41_mma_stage1_h(wt[(b + 1) & 1] + i * 32 * TF_LD + p.slot, nx.w[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif

// One group's weight codes, decoded and scaled, into its block wt[column][k] at this thread's slot.
inline void tf_dsv41_mma_stage1(threadgroup float* blk, uint2 w, uint scode) {
  float v[8];
  const uint2 mag = w & 0x7F7F7F7Fu;
  if (scode > 246u || any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    const float sc = tf_dsv41_mma_e8m0(scode);
    for (uint b = 0; b < TF_CPT; ++b) v[b] = tf_dsv41_mma_e4m3(((b < 4 ? w.x : w.y) >> (8 * (b % 4))) & 0xFFu) * sc;
  } else {
    const float x256 = tf_dsv41_mma_e8m0(scode) * 256.0f;
    for (uint j = 0; j < TF_CPT / 4; ++j) {
      const uint word = j == 0 ? w.x : w.y;
      const half2 p = tf_dsv41_mma_h2(word), q = tf_dsv41_mma_h2(word >> 8);
      v[4 * j] = float(p.x) * x256;
      v[4 * j + 1] = float(q.x) * x256;
      v[4 * j + 2] = float(p.y) * x256;
      v[4 * j + 3] = float(q.y) * x256;
    }
  }
  threadgroup float4* dst = (threadgroup float4*)blk;
  for (uint i = 0; i < TF_CPT / 4; ++i) dst[i] = float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

// One group root a cell: four 8-wide MMA steps in k order from zero, X rows (left) times the staged weights (right).
inline void tf_dsv41_mma_root(thread float4 (&cur)[2], const threadgroup float* wt, thread const uint (&x)[4]) {
  simdgroup_matrix<float, 8, 8> acc[4];
  for (uint j = 0; j < 4; ++j) acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint s = 0; s < 4; ++s) {
    simdgroup_matrix<float, 8, 8> xa;
    xa.thread_elements()[0] = tf_dsv41_mma_x(x[s] << 16);
    xa.thread_elements()[1] = tf_dsv41_mma_x(x[s] & 0xFFFF0000u);
    for (uint j = 0; j < 4; ++j) {
      simdgroup_matrix<float, 8, 8> wb;
      simdgroup_load(wb, wt + 8 * j * TF_LD + 8 * s, TF_LD, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc[j], xa, wb, acc[j]);
    }
  }
  for (uint h = 0; h < 2; ++h) {
    const float4 v = float4(acc[2 * h].thread_elements()[0], acc[2 * h].thread_elements()[1],
                            acc[2 * h + 1].thread_elements()[0], acc[2 * h + 1].thread_elements()[1]);
    cur[h] = TF_CTL == 3 ? float4(half4(v)) : v;
  }
}

// Groups g0, g0 + 1 from buffer b & 1 into r0, r1, while the next two are read and then staged in the other buffer.
inline void tf_dsv41_mma_pair(thread float4 (&r0)[2], thread float4 (&r1)[2], thread const TfDsv41MmaLoad& ld,
                              thread TfDsv41MmaLoad& nx, threadgroup float (&wt)[2][TF_BLK],
                              thread const TfDsv41MmaAt& p, uint g0, uint b) {
  const bool more = g0 + 2 < p.groups;
  if (more) tf_dsv41_mma_fetch(nx, p, g0 + 2);
  tf_dsv41_mma_root(r0, wt[b & 1], ld.x[0]);
  if (g0 + 1 < p.groups) tf_dsv41_mma_root(r1, wt[b & 1] + 32 * TF_LD, ld.x[1]);
  if (more) {
    for (uint i = 0; i < 2; ++i)
      if (g0 + 2 + i < p.groups) tf_dsv41_mma_stage1(wt[(b + 1) & 1] + i * 32 * TF_LD + p.slot, nx.w[i], nx.sc[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Pending left nodes of levels 0-2; higher levels sit in a separate indexed array, so these three stay in registers.
struct TfDsv41MmaTree {
  float4 s0[2], s1[2], s2[2];
};

// A level-2 node with index q (groups 4q to 4q + 3) joins the tree.
inline void tf_dsv41_mma_push2(thread TfDsv41MmaTree& t, thread float4 (&up)[TF_LV][2], thread float4 (&cur)[2],
                               uint q) {
  if (!(q & 1u)) {
    t.s2[0] = cur[0], t.s2[1] = cur[1];
    return;
  }
  cur[0] = t.s2[0] + cur[0], cur[1] = t.s2[1] + cur[1];
  uint lv = 3;
  for (; (q >> (lv - 2)) & 1u; ++lv) cur[0] = up[lv][0] + cur[0], cur[1] = up[lv][1] + cur[1];
  up[lv][0] = cur[0], up[lv][1] = cur[1];
}

inline float4 tf_dsv41_mma_at(thread const TfDsv41MmaTree& t, thread const float4 (&up)[TF_LV][2], uint lv, uint h) {
  return lv == 0 ? t.s0[h] : lv == 1 ? t.s1[h] : lv == 2 ? t.s2[h] : up[lv][h];
}

// The root once the real groups are in: the zero roots up to 2^levels add +0 wherever the full tree adds them.
inline float4 tf_dsv41_mma_close(thread const TfDsv41MmaTree& t, thread const float4 (&up)[TF_LV][2], uint groups,
                                 uint levels, uint h) {
  if (groups == (1u << levels)) return tf_dsv41_mma_at(t, up, levels, h);
  float4 z = float4(0.0f);
  bool open = false;
  for (uint lv = 0; lv < levels; ++lv) {
    if ((groups >> lv) & 1u) {
      z = tf_dsv41_mma_at(t, up, lv, h) + z;
      open = true;
    } else if (open) {
      z = z + float4(0.0f);
    }
  }
  return z;
}

// TF_RS simdgroups of 8 rows x 32 columns; two groups are read and staged while the previous two multiply.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(TF_T)]] void tf_dsv41_fp8_mma(
    const device ushort* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device T* Y [[buffer(3)]],
    constant TfDsv41Fp8MmaArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
#if TF_DSV41_M3_BF16_STAGE
  threadgroup bfloat wt[2][TF_BLK];
#elif TF_DSV41_M3_OPT
  threadgroup half wt[2][TF_BLK];
#else
  threadgroup float wt[2][TF_BLK];
#endif
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4);
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
  const uint n0 = tg.x * 32, r = (tg.y * TF_RS + sg) * 8 + fm;
  const uint groups = a.K / 32, e0 = tid * TF_CPT;
  uint levels = 0;
  while ((1u << levels) < groups) ++levels;
  const TfDsv41MmaAt p = {W + ulong(n0 + e0 / 32) * a.K + e0 % 32, S + ulong(tg.x) * groups,
                          X + ulong(min(r, a.R - 1)) * a.K + fn, r < a.R, groups, (e0 / 32) * TF_LD + e0 % 32};
  TfDsv41MmaLoad ld, nx;
  tf_dsv41_mma_fetch(ld, p, 0);
#if TF_DSV41_M3_BF16_STAGE
  for (uint i = 0; i < 2 && i < groups; ++i) tf_dsv41_mma_stage1_bf16(wt[0] + i * 32 * TF_LD + p.slot, ld.w[i], ld.sc[i]);
#elif TF_DSV41_M3_OPT
  for (uint i = 0; i < 2 && i < groups; ++i) tf_dsv41_mma_stage1_h(wt[0] + i * 32 * TF_LD + p.slot, ld.w[i]);
#else
  for (uint i = 0; i < 2 && i < groups; ++i) tf_dsv41_mma_stage1(wt[0] + i * 32 * TF_LD + p.slot, ld.w[i], ld.sc[i]);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  TfDsv41MmaTree t;
  float4 up[TF_LV][2];
  float4 chain[2] = {float4(0.0f), float4(0.0f)};
  for (uint g0 = 0, q = 0; g0 < groups; g0 += 4, ++q) {
    float4 cur[2];
#if TF_DSV41_M3_BF16_STAGE
    tf_dsv41_mma_pair_bf16(t.s0, cur, ld, nx, wt, p, g0, 2 * q);
#elif TF_DSV41_M3_OPT
    tf_dsv41_mma_pair_h(t.s0, cur, ld, nx, wt, p, g0, 2 * q);
#else
    tf_dsv41_mma_pair(t.s0, cur, ld, nx, wt, p, g0, 2 * q);
#endif
    if (TF_CTL == 2) {
      chain[0] += t.s0[0], chain[1] += t.s0[1];
      if (g0 + 1 < groups) chain[0] += cur[0], chain[1] += cur[1];
    } else if (g0 + 1 < groups) {
      t.s1[0] = t.s0[0] + cur[0], t.s1[1] = t.s0[1] + cur[1];
    }
    if (g0 + 2 >= groups) break;
#if TF_DSV41_M3_BF16_STAGE
    tf_dsv41_mma_pair_bf16(t.s0, cur, nx, ld, wt, p, g0 + 2, 2 * q + 1);
#elif TF_DSV41_M3_OPT
    tf_dsv41_mma_pair_h(t.s0, cur, nx, ld, wt, p, g0 + 2, 2 * q + 1);
#else
    tf_dsv41_mma_pair(t.s0, cur, nx, ld, wt, p, g0 + 2, 2 * q + 1);
#endif
    if (TF_CTL == 2) {
      chain[0] += t.s0[0], chain[1] += t.s0[1];
      if (g0 + 3 < groups) chain[0] += cur[0], chain[1] += cur[1];
    } else if (g0 + 3 < groups) {
      cur[0] = t.s0[0] + cur[0], cur[1] = t.s0[1] + cur[1];
      cur[0] = t.s1[0] + cur[0], cur[1] = t.s1[1] + cur[1];
      tf_dsv41_mma_push2(t, up, cur, q);
    }
  }
  float4 out[2];
  for (uint h = 0; h < 2; ++h) out[h] = TF_CTL == 2 ? chain[h] : tf_dsv41_mma_close(t, up, groups, levels, h);
  if (p.live)
    for (uint j = 0; j < 4; ++j)
      for (uint d = 0; d < 2; ++d) Y[ulong(r) * a.N + n0 + 8 * j + fn + d] = T(out[j / 2][(j % 2) * 2 + d]);
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && tid == 0) Y[ulong(a.R) * a.N] = T(1.0f);
}

#endif

template [[host_name("tf_dsv41_fp8_mma_f32")]] [[kernel]] decltype(tf_dsv41_fp8_mma<float>) tf_dsv41_fp8_mma<float>;
template [[host_name("tf_dsv41_fp8_mma_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_mma<bfloat>) tf_dsv41_fp8_mma<bfloat>;
