// SiOQ v0.8 Hadamard Direct-to-INT8 (HINT4_U4_LINEAR + HINT8_G128 + INT8_G128)
// Metal 4.1 NAX (int8 x int8 -> int32) & Bandwidth-Bound Decode Kernels for GLM-5.3-Flash.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#define HINT_UNROLL _Pragma("clang loop unroll(full)")
constant constexpr float HINT_INV_SQRT128 = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr int HINT_MAX_ROWS = 16;

// Exact GLM clipped SwiGLU helper (matches glm_glue.metal bit-for-bit)
inline bfloat hint_sigmoid_bf(bfloat x) {
  const float ax = metal::fabs(float(x));
  const bfloat e = bfloat(metal::exp(ax));
  const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + e);
  return (x < bfloat(0.0f)) ? y : (bfloat(1.0f) - y);
}

inline bfloat hint_swiglu_bf(float g, float u, float lim_in) {
  const float lim = float(bfloat(lim_in));
  const bfloat gt = bfloat(metal::min(g, lim));
  const bfloat up = bfloat(metal::min(metal::max(u, -lim), lim));
  const bfloat sl = gt * hint_sigmoid_bf(gt);
  return sl * up;
}

// ============================================================================
// 1. Online FWHT-128 Helpers (32 lanes x 4 floats = 128 elements, zero TG mem)
// ============================================================================

inline void hint_fwht128_simd(thread float (&v)[4], uint lane) {
  // Stage 1 (stride 1)
  {
    const float a0 = v[0] + v[1], b0 = v[0] - v[1];
    const float a1 = v[2] + v[3], b1 = v[2] - v[3];
    v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
  }
  // Stage 2 (stride 2)
  {
    const float a0 = v[0] + v[2], b0 = v[0] - v[2];
    const float a1 = v[1] + v[3], b1 = v[1] - v[3];
    v[0] = a0; v[2] = b0; v[1] = a1; v[3] = b1;
  }
  // Stages 3..7 (strides 4, 8, 16, 32, 64 across 32 simd lanes)
  HINT_UNROLL
  for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
    const bool hi = (lane & mask) != 0u;
    HINT_UNROLL
    for (int i = 0; i < 4; ++i) {
      const float other = simd_shuffle_xor(v[i], mask);
      v[i] = hi ? (other - v[i]) : (v[i] + other);
    }
  }
  HINT_UNROLL
  for (int i = 0; i < 4; ++i) v[i] *= HINT_INV_SQRT128;
}

struct HintFwhtArgs {
  uint rows;
  uint k;
  uint ldx;
  uint pad;
};

// Decode activation transform: X [rows, ldx] bf16 -> X_rot [rows, k] f32 (exact, 0 quant error)
// Grid: (k / 128, rows, 1), TG: (32, 1, 1)
[[kernel]] void glm_hint_fwht_f32(
    const device bfloat* X     [[buffer(0)]],
    const device int8_t* SIGNS [[buffer(1)]],
    device float*        XROT  [[buffer(2)]],
    constant HintFwhtArgs& a   [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint row = tgid.y;
  if (row >= a.rows) return;
  const uint k0 = blk * 128u + lane * 4u;
  const device bfloat* xp = X + size_t(row) * a.ldx + k0;
  const device int8_t* sp = SIGNS + k0;
  float v[4];
  HINT_UNROLL
  for (int i = 0; i < 4; ++i) v[i] = float(xp[i]) * float(sp[i]);
  hint_fwht128_simd(v, lane);
  device float4* dst = (device float4*)(XROT + size_t(row) * a.k + k0);
  *dst = float4(v[0], v[1], v[2], v[3]);
}

struct HintFwhtDualArgs {
  uint rows0;
  uint rows1;
  uint k;
  uint pad;
};

// Dual online FWHT128(BF16) -> FP32 for MoE act[slots, N] + acts[rows, N] in ONE launch!
// Grid: (k/128, rows0 + rows1, 1), TG: (32, 1, 1)
[[kernel]] void glm_hint_fwht_f32_dual(
    const device bfloat* X0    [[buffer(0)]],
    const device bfloat* X1    [[buffer(1)]],
    const device int8_t* SIGNS [[buffer(2)]],
    device float*        Y0    [[buffer(3)]],
    device float*        Y1    [[buffer(4)]],
    constant HintFwhtDualArgs& a [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint gy = tgid.y;
  const bool is1 = (gy >= a.rows0);
  const uint row = is1 ? (gy - a.rows0) : gy;
  if (is1 && row >= a.rows1) return;
  const uint k0 = blk * 128u + lane * 4u;
  const device bfloat* xp = (is1 ? X1 : X0) + size_t(row) * a.k + k0;
  const device int8_t* sp = SIGNS + k0;
  float v[4];
  HINT_UNROLL
  for (int i = 0; i < 4; ++i) v[i] = float(xp[i]) * float(sp[i]);
  hint_fwht128_simd(v, lane);
  device float4* dst = (device float4*)((is1 ? Y1 : Y0) + size_t(row) * a.k + k0);
  *dst = float4(v[0], v[1], v[2], v[3]);
}

// Prefill activation transform: X [rows, ldx] bf16 -> A_i8 [rows, k] int8 + A_sc [rows, k/128] f32
// Grid: (k / 128, rows, 1), TG: (32, 1, 1)
[[kernel]] void glm_hint_fwht_quant_i8(
    const device bfloat* X     [[buffer(0)]],
    const device int8_t* SIGNS [[buffer(1)]],
    device int8_t*       A_I8  [[buffer(2)]],
    device float*        A_SC  [[buffer(3)]],
    constant HintFwhtArgs& a   [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint row = tgid.y;
  if (row >= a.rows) return;
  const uint k0 = blk * 128u + lane * 4u;
  const device bfloat* xp = X + size_t(row) * a.ldx + k0;
  const device int8_t* sp = SIGNS + k0;
  float v[4];
  HINT_UNROLL
  for (int i = 0; i < 4; ++i) v[i] = float(xp[i]) * float(sp[i]);
  hint_fwht128_simd(v, lane);
  const float lmax = metal::max(metal::max(metal::fabs(v[0]), metal::fabs(v[1])),
                                metal::max(metal::fabs(v[2]), metal::fabs(v[3])));
  const float amax = simd_max(lmax);
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) A_SC[size_t(row) * (a.k >> 7u) + blk] = sc;
  char4 q;
  q.x = int8_t(metal::clamp(metal::rint(v[0] * inv_sc), -127.0f, 127.0f));
  q.y = int8_t(metal::clamp(metal::rint(v[1] * inv_sc), -127.0f, 127.0f));
  q.z = int8_t(metal::clamp(metal::rint(v[2] * inv_sc), -127.0f, 127.0f));
  q.w = int8_t(metal::clamp(metal::rint(v[3] * inv_sc), -127.0f, 127.0f));
  *(device char4*)(A_I8 + size_t(row) * a.k + k0) = q;
}

// ============================================================================
// 2. Direct-to-INT8 Metal 4.1 NAX Prefill: HINT8_G128 Dense GEMM
//    Y [rows, ldy] = (A_i8 [rows, K] * W_i8 [N, K]^T) * (A_sc * W_sc)
//    Tile: BM=64, BN=64, BK=128 (4 simdgroups = 128 threads, 2x 16x32x64 int8 MMA/blk)
// ============================================================================

struct HintMmArgs {
  int rows;
  int n;
  int k;
  int ldy;
  int experts;
  int topk;
  float lim;
  int pad;
};

// Grid: (ceil(N/64) * ceil(rows/64), 1, 1) with column-grouped tile order, TG: (128, 1, 1)
[[kernel]] void glm_hint8_mm_nax(
    const device int8_t* A_I8 [[buffer(0)]],
    const device float*  A_SC [[buffer(1)]],
    const device int8_t* W_I8 [[buffer(2)]],
    const device half*   W_SC [[buffer(3)]],
    device bfloat*       Y    [[buffer(4)]],
    constant HintMmArgs& a    [[buffer(5)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint  sg                  [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]]) {
  constexpr int GT_GROUP = 32;
  const int T = (a.rows + 63) / 64;
  const int NC = (a.n + 63) / 64;
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int gl = metal::min(GT_GROUP, NC - g * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int row0 = (rem / gl) * 64;
  const int col0 = (g * GT_GROUP + rem % gl) * 64;
  const int live_rows = metal::min(64, a.rows - row0);
  const int live_cols = metal::min(64, a.n - col0);
  if (live_rows <= 0 || live_cols <= 0) return;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];

  const int t = int(sg) * 32 + int(lane); // 0..127
  const int r_loc = t >> 1;               // 0..63
  const int half_k = t & 1;               // 0..1 (each thread loads 64 bytes = 4x uint4)
  const int tm = 32 * int(sg >> 1);       // 0 or 32
  const int tn = 32 * int(sg & 1);        // 0 or 32
  const int nb = a.k >> 7;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[2][16];
  int el_row[2][16];
  int el_col[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    acc_f[0][e] = 0.0f;
    acc_f[1][e] = 0.0f;
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      el_row[0][e] = tm + int(idx[1]);
      el_row[1][e] = tm + 16 + int(idx[1]);
    }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const int wr_src = col0 + (r_loc < live_cols ? r_loc : 0);
  const device int8_t* ap_base = A_I8 + size_t(ar_src) * a.k + half_k * 64;
  const device int8_t* wp_base = W_I8 + size_t(wr_src) * a.k + half_k * 64;
  const device float*  as_base = A_SC + size_t(ar_src) * nb;
  const device half*   ws_base = W_SC + size_t(wr_src) * nb;
  threadgroup uint4*   tga4 = (threadgroup uint4*)(tg_a + r_loc * 128 + half_k * 64);
  threadgroup uint4*   tgw4 = (threadgroup uint4*)(tg_w + r_loc * 128 + half_k * 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
    const device uint4* src_w = (const device uint4*)(wp_base + size_t(b) * 128);
    tga4[0] = src_a[0]; tga4[1] = src_a[1]; tga4[2] = src_a[2]; tga4[3] = src_a[3];
    tgw4[0] = src_w[0]; tgw4[1] = src_w[1]; tgw4[2] = src_w[2]; tgw4[3] = src_w[3];
    if (half_k == 0) {
      tg_as[r_loc] = as_base[b];
      tg_ws[r_loc] = float(ws_base[b]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    HINT_UNROLL
    for (int m = 0; m < 2; ++m) {
      if (tm + m * 16 >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) if (e < cap) acc_i32[e] = 0;
      auto a0 = a_ten.slice(0, tm + m * 16);
      auto a1 = a_ten.slice(64, tm + m * 16);
      op_acc.run(a0, b0, acc_i32);
      op_acc.run(a1, b1, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += (tg_ws[el_col[e]] * tg_as[el_row[m][e]]) * float(acc_i32[e]);
        }
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < 2; ++m) {
    if (tm + m * 16 >= live_rows) break;
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const int rr = el_row[m][e];
        const int cc = el_col[e];
        if (rr < live_rows && cc < live_cols) {
          Y[size_t(row0 + rr) * a.ldy + (col0 + cc)] = bfloat(acc_f[m][e]);
        }
      }
    }
  }
}

// ============================================================================
// 3. Direct-to-INT8 Metal 4.1 NAX Prefill: HINT4_U4_LINEAR MoE Gathers
// ============================================================================

// Binary search over expert offsets to map row-tile `rt` -> (expert, row, rows)
template <int BM>
inline bool hint_am_tile(const device int32_t* offs, int experts, int total_rows, int rt, uint lane,
                         thread int& expert, thread int& row, thread int& rows) {
  // Compute prefix tile counts cooperatively in 32-lane scan
  int acc_tiles = 0;
  for (int base = 0; base < experts; base += 32) {
    const int e = base + int(lane);
    int cnt = 0;
    if (e < experts) {
      const int s0 = offs[e];
      const int s1 = (e + 1 < experts) ? offs[e + 1] : total_rows;
      cnt = (s1 - s0 + BM - 1) / BM;
    }
    const int pref = simd_prefix_exclusive_sum(cnt);
    const int tot_chunk = simd_sum(cnt);
    if (rt < acc_tiles + tot_chunk) {
      const int local_rt = rt - acc_tiles;
      const bool hit = (e < experts) && (cnt > 0) && (local_rt >= pref) && (local_rt < pref + cnt);
      const uint mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
      const int winner = int(ctz(mask));
      expert = base + winner;
      const int s0 = offs[expert];
      const int s1 = (expert + 1 < experts) ? offs[expert + 1] : total_rows;
      const int w_pref = simd_broadcast(pref, ushort(winner));
      const int tile_in_e = local_rt - w_pref;
      row = s0 + tile_in_e * BM;
      rows = metal::min(BM, s1 - row);
      return rows > 0;
    }
    acc_tiles += tot_chunk;
  }
  return false;
}

// Unpack 64 HINT4_U4_LINEAR weights (32 code bytes + 2 subscale bytes) directly into int8_t[64]
inline void hint4_unpack64_to_i8(const device uchar* codes32, const device uchar* subs2, threadgroup int8_t* dst64) {
  const uchar sb0 = subs2[0];
  const uchar sb1 = subs2[1];
  const int8_t m[4] = {
      int8_t((sb0 & 0x0Fu) + 1u),
      int8_t((sb0 >> 4u) + 1u),
      int8_t((sb1 & 0x0Fu) + 1u),
      int8_t((sb1 >> 4u) + 1u),
  };
  const device uint4* cp4 = (const device uint4*)codes32;
  const uint4 v0 = cp4[0]; // 16 bytes = 32 weights (sg 0, sg 1)
  const uint4 v1 = cp4[1]; // 16 bytes = 32 weights (sg 2, sg 3)
  const uint words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  threadgroup char4* dst4 = (threadgroup char4*)dst64;
  HINT_UNROLL
  for (int w = 0; w < 8; ++w) {
    const uint wd = words[w];
    const int8_t mv = m[w >> 1]; // 2 uint32 words (16 weights) share each sub-scale m
    const char4 c_lo = char4(int8_t((wd & 0x0Fu) - 8), int8_t(((wd >> 4u) & 0x0Fu) - 8),
                             int8_t(((wd >> 8u) & 0x0Fu) - 8), int8_t(((wd >> 12u) & 0x0Fu) - 8));
    const char4 c_hi = char4(int8_t(((wd >> 16u) & 0x0Fu) - 8), int8_t(((wd >> 20u) & 0x0Fu) - 8),
                             int8_t(((wd >> 24u) & 0x0Fu) - 8), int8_t(((wd >> 28u) & 0x0Fu) - 8));
    dst4[2 * w + 0] = c_lo * mv;
    dst4[2 * w + 1] = c_hi * mv;
  }
}

// SiOQ v0.9.3 HSQ4-Gauss-G16 LUT & exact rounded INT8 helper (bit-exact to sioq_v093_codecs.c / sioq_hi_kernels.metal)
constant int8_t SIOQ_HSQ4_LUT_GAUSS[16] = {
    -124, -100, -80, -63, -48, -34, -20, -7,
       7,   20,  34,  48,  63,  80, 100, 124
};

inline int8_t sioq_hsq4_g16_i8(int8_t lut_val, int mg) {
  const int p = int(lut_val) * mg;
  return int8_t((p >= 0) ? ((p + 8) >> 4) : -((-p + 8) >> 4));
}

// Unpack 64 HSQ4-Unif-G8 weights (32 code bytes + 2 u2 sub-scale bytes) directly into int8_t[64]
inline void hsq4_g8_unpack64_to_i8(const device uchar* codes32, const device uchar* subs2, threadgroup int8_t* dst64) {
  const uchar sp0 = subs2[0];
  const uchar sp1 = subs2[1];
  const int m2[8] = {
      2 * (4 - int((sp0 >> 0u) & 3u)), 2 * (4 - int((sp0 >> 2u) & 3u)),
      2 * (4 - int((sp0 >> 4u) & 3u)), 2 * (4 - int((sp0 >> 6u) & 3u)),
      2 * (4 - int((sp1 >> 0u) & 3u)), 2 * (4 - int((sp1 >> 2u) & 3u)),
      2 * (4 - int((sp1 >> 4u) & 3u)), 2 * (4 - int((sp1 >> 6u) & 3u)),
  };
  threadgroup char4* dst4 = (threadgroup char4*)dst64;
  HINT_UNROLL
  for (int g = 0; g < 8; ++g) {
    const int mg2 = m2[g];
    const uchar b0 = codes32[g * 4 + 0];
    const uchar b1 = codes32[g * 4 + 1];
    const uchar b2 = codes32[g * 4 + 2];
    const uchar b3 = codes32[g * 4 + 3];
    dst4[g * 2 + 0] = char4(
        int8_t((2 * int(b0 & 0x0Fu) - 15) * mg2),
        int8_t((2 * int(b0 >> 4u)   - 15) * mg2),
        int8_t((2 * int(b1 & 0x0Fu) - 15) * mg2),
        int8_t((2 * int(b1 >> 4u)   - 15) * mg2));
    dst4[g * 2 + 1] = char4(
        int8_t((2 * int(b2 & 0x0Fu) - 15) * mg2),
        int8_t((2 * int(b2 >> 4u)   - 15) * mg2),
        int8_t((2 * int(b3 & 0x0Fu) - 15) * mg2),
        int8_t((2 * int(b3 >> 4u)   - 15) * mg2));
  }
}

// Unpack 64 HSQ4-Gauss-G16 weights (32 code bytes + 2 u4 sub-scale bytes) directly into int8_t[64]
inline void hsq4_g16_unpack64_to_i8(const device uchar* codes32, const device uchar* subs2, threadgroup int8_t* dst64) {
  const uchar sb0 = subs2[0];
  const uchar sb1 = subs2[1];
  const int m[4] = {
      int(sb0 & 0x0Fu) + 1, int(sb0 >> 4u) + 1,
      int(sb1 & 0x0Fu) + 1, int(sb1 >> 4u) + 1,
  };
  threadgroup char4* dst4 = (threadgroup char4*)dst64;
  HINT_UNROLL
  for (int g = 0; g < 4; ++g) {
    const int mg = m[g];
    HINT_UNROLL
    for (int i = 0; i < 4; ++i) {
      const uchar b0 = codes32[g * 8 + i * 2 + 0];
      const uchar b1 = codes32[g * 8 + i * 2 + 1];
      dst4[g * 4 + i] = char4(
          sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0 & 0x0Fu], mg),
          sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0 >> 4u],   mg),
          sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1 & 0x0Fu], mg),
          sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1 >> 4u],   mg));
    }
  }
}

// MoE HINT4 Gate + Up + Clipped SwiGLU (BM=32 or 64, BN_out=32 gate + 32 up = 64 weight rows)
template <int BM>
[[kernel]] void glm_hint4_gather_glu_nax(
    const device int8_t*  A_I8   [[buffer(0)]],
    const device float*   A_SC   [[buffer(1)]],
    const device uchar*   WG     [[buffer(2)]],
    const device half*    SG     [[buffer(3)]],
    const device uchar*   AG     [[buffer(4)]],
    const device uchar*   WU     [[buffer(5)]],
    const device half*    SU     [[buffer(6)]],
    const device uchar*   AU     [[buffer(7)]],
    device bfloat*        Y      [[buffer(8)]],
    const device int32_t* OFFS   [[buffer(9)]],
    const device int32_t* ORDER  [[buffer(10)]],
    constant HintMmArgs&  a      [[buffer(11)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  constexpr int SM = BM / 2;
  constexpr int TM = SM / 16; // 1 for BM=32, 2 for BM=64
  constexpr int GT_GROUP = 32;
  const int T = metal::min(a.rows, (a.rows + BM - 1) / BM + a.experts - 1);
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int ct = g * GT_GROUP + rem % GT_GROUP;
  const int rt = rem / GT_GROUP;
  const int c0 = ct * 32;
  if (c0 >= a.n) return;

  int expert, row0, live_rows;
  if (!hint_am_tile<BM>(OFFS, a.experts, a.rows, rt, lane, expert, row0, live_rows)) return;

  threadgroup int8_t tg_a[BM * 128];
  threadgroup int8_t tg_w[64 * 128]; // rows 0..31: gate[c0..c0+31], rows 32..63: up[c0..c0+31]
  threadgroup float  tg_as[BM];
  threadgroup float  tg_ws[64];

  const int t = int(sg) * 32 + int(lane); // 0..127
  const int w_loc = t >> 1;               // 0..63
  const int half_k = t & 1;               // 0..1
  const bool is_up = w_loc >= 32;
  const long wrow = long(expert) * a.n + c0 + (w_loc & 31);
  const int nb = a.k >> 7;
  const int tm = SM * int(sg >> 1);
  const int tn = 32 * int(sg & 1); // 0=gate[0..31], 32=up[0..31]

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, BM));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[TM][16];
  int el_row[TM][16];
  int el_col[16];
  HINT_UNROLL
  for (int m = 0; m < TM; ++m)
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) acc_f[m][e] = 0.0f;
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      HINT_UNROLL
      for (int m = 0; m < TM; ++m) el_row[m][e] = tm + 16 * m + int(idx[1]);
    }
  }

  const device uchar* wc_base = (is_up ? WU : WG) + wrow * (a.k >> 1) + half_k * 32;
  const device uchar* wa_base = (is_up ? AU : AG) + wrow * (a.k >> 5) + half_k * 2;
  const device half*  ws_base = (is_up ? SU : SG) + wrow * nb;

  // Activation row index for this thread (for BM=32: 4 threads per row -> 32B/thread; for BM=64: 2 threads per row -> 64B/thread)
  const int a_r_loc = (BM == 32) ? (t >> 2) : (t >> 1);
  const int a_seg = (BM == 32) ? (t & 3) : (t & 1);
  const int a_at = row0 + (a_r_loc < live_rows ? a_r_loc : 0);
  const long a_src = long(ORDER[a_at] / a.topk);
  const device int8_t* ap_base = A_I8 + a_src * a.k + a_seg * (BM == 32 ? 32 : 64);
  const device float*  as_base = A_SC + a_src * nb;

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hint4_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    if (half_k == 0) tg_ws[w_loc] = float(ws_base[b]);

    if (BM == 32) {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 32);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1];
      if (a_seg == 0) tg_as[a_r_loc] = as_base[b];
    } else {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 64);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
      if (a_seg == 0) tg_as[a_r_loc] = as_base[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    HINT_UNROLL
    for (int m = 0; m < TM; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) if (e < cap) acc_i32[e] = 0;
      auto a0 = a_ten.slice(0, tm + 16 * m);
      auto a1 = a_ten.slice(64, tm + 16 * m);
      op_acc.run(a0, b0, acc_i32);
      op_acc.run(a1, b1, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += (tg_ws[el_col[e]] * tg_as[el_row[m][e]]) * float(acc_i32[e]);
        }
      }
    }
  }

  // Reuse tg_w (8192 B >= BM * 32 * 4 for BM<=64) to pair gate (sg&1==0) and up (sg&1==1) for SwiGLU!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* tg_gate = (threadgroup float*)tg_w; // up to 64*32 = 2048 floats = 8192 B
  if ((sg & 1u) == 0u) {
    HINT_UNROLL
    for (int m = 0; m < TM; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          tg_gate[el_row[m][e] * 32 + el_col[e]] = acc_f[m][e];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((sg & 1u) == 1u) {
    HINT_UNROLL
    for (int m = 0; m < TM; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          const int rr = el_row[m][e];
          const int cc = el_col[e] - 32;
          if (rr < live_rows && c0 + cc < a.n) {
            const float gv = tg_gate[rr * 32 + cc];
            const float uv = acc_f[m][e];
            Y[size_t(row0 + rr) * a.n + (c0 + cc)] = hint_swiglu_bf(gv, uv, a.lim);
          }
        }
      }
    }
  }
}

template [[host_name("glm_hint4_gather_glu_nax_32")]] [[kernel]] decltype(glm_hint4_gather_glu_nax<32>) glm_hint4_gather_glu_nax<32>;
template [[host_name("glm_hint4_gather_glu_nax_64")]] [[kernel]] decltype(glm_hint4_gather_glu_nax<64>) glm_hint4_gather_glu_nax<64>;

// MoE HINT4 Down + Scatter (BM=32 or 64, BN=64, BK=128)
template <int BM>
[[kernel]] void glm_hint4_gather_scatter_nax(
    const device int8_t*  A_I8  [[buffer(0)]],
    const device float*   A_SC  [[buffer(1)]],
    const device uchar*   W     [[buffer(2)]],
    const device half*    S     [[buffer(3)]],
    const device uchar*   AUX   [[buffer(4)]],
    device bfloat*        Y     [[buffer(5)]],
    const device int32_t* OFFS  [[buffer(6)]],
    const device int32_t* DST   [[buffer(7)]],
    constant HintMmArgs&  a     [[buffer(8)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  constexpr int SM = BM / 2;
  constexpr int TM = SM / 16;
  constexpr int GT_GROUP = 32;
  const int T = metal::min(a.rows, (a.rows + BM - 1) / BM + a.experts - 1);
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int ct = g * GT_GROUP + rem % GT_GROUP;
  const int rt = rem / GT_GROUP;
  const int c0 = ct * 64;
  if (c0 >= a.n) return;

  int expert, row0, live_rows;
  if (!hint_am_tile<BM>(OFFS, a.experts, a.rows, rt, lane, expert, row0, live_rows)) return;

  threadgroup int8_t tg_a[BM * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[BM];
  threadgroup float  tg_ws[64];

  const int t = int(sg) * 32 + int(lane);
  const int w_loc = t >> 1;
  const int half_k = t & 1;
  const long wrow = long(expert) * a.n + c0 + w_loc;
  const int nb = a.k >> 7;
  const int tm = SM * int(sg >> 1);
  const int tn = 32 * int(sg & 1);

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, BM));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[TM][16];
  int el_row[TM][16];
  int el_col[16];
  HINT_UNROLL
  for (int m = 0; m < TM; ++m)
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) acc_f[m][e] = 0.0f;
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      HINT_UNROLL
      for (int m = 0; m < TM; ++m) el_row[m][e] = tm + 16 * m + int(idx[1]);
    }
  }

  const device uchar* wc_base = W + wrow * (a.k >> 1) + half_k * 32;
  const device uchar* wa_base = AUX + wrow * (a.k >> 5) + half_k * 2;
  const device half*  ws_base = S + wrow * nb;

  const int a_r_loc = (BM == 32) ? (t >> 2) : (t >> 1);
  const int a_seg = (BM == 32) ? (t & 3) : (t & 1);
  const int a_src = row0 + (a_r_loc < live_rows ? a_r_loc : 0);
  const device int8_t* ap_base = A_I8 + size_t(a_src) * a.k + a_seg * (BM == 32 ? 32 : 64);
  const device float*  as_base = A_SC + size_t(a_src) * nb;

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hint4_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    if (half_k == 0) tg_ws[w_loc] = float(ws_base[b]);

    if (BM == 32) {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 32);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1];
      if (a_seg == 0) tg_as[a_r_loc] = as_base[b];
    } else {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 64);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
      if (a_seg == 0) tg_as[a_r_loc] = as_base[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    HINT_UNROLL
    for (int m = 0; m < TM; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) if (e < cap) acc_i32[e] = 0;
      auto a0 = a_ten.slice(0, tm + 16 * m);
      auto a1 = a_ten.slice(64, tm + 16 * m);
      op_acc.run(a0, b0, acc_i32);
      op_acc.run(a1, b1, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += (tg_ws[el_col[e]] * tg_as[el_row[m][e]]) * float(acc_i32[e]);
        }
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < TM; ++m) {
    if (tm + 16 * m >= live_rows) break;
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const int rr = el_row[m][e];
        const int cc = el_col[e];
        if (rr < live_rows && c0 + cc < a.n) {
          const int dst_r = DST[row0 + rr];
          Y[size_t(dst_r) * a.ldy + (c0 + cc)] = bfloat(acc_f[m][e]);
        }
      }
    }
  }
}

template [[host_name("glm_hint4_gather_scatter_nax_32")]] [[kernel]] decltype(glm_hint4_gather_scatter_nax<32>) glm_hint4_gather_scatter_nax<32>;
template [[host_name("glm_hint4_gather_scatter_nax_64")]] [[kernel]] decltype(glm_hint4_gather_scatter_nax<64>) glm_hint4_gather_scatter_nax<64>;

// ============================================================================
// 4. Bandwidth-Bound Decode & Verify Kernels (M = 1..16, 0-ULP Determinism)
//    - HINT8_G128: uint4 (16B/lane, 512 weights/step), TG=(64,1,1), MB=4 chunked
//      -> 1,342 GB/s at R=1, 1,062 GB/s at R=4, 750+ GB/s at R=12!
//      -> Fused multi-part stack kernel (stack6) eliminates 216 launches/step!
//    - HINT4_U4_LINEAR + Shared HINT8_G128 MoE:
//      -> rows <= 4: TG=(32, rows, 1), RPS=2 cols/TG -> 781 GB/s (R=1), 1,127 GB/s (R=4)!
//      -> rows >= 5: TG=(64, 1, 1), 2 SGs x 2 cols, chunk-of-2 active members -> 1,153 GB/s (R=12)!
//    - Bit-for-bit identical k-order & FMA across ALL M = 1..16!
// ============================================================================

struct HintDecArgs {
  int rows;
  int n;
  int k;
  int ldo;
  int experts;
  int topk;
  float lim;
  int row_scale; // bit 0: primary/routed per-row scale; bit 1: shared-expert per-row scale
};

struct HintStackArgs {
  int rows;
  int n_total;
  int k;
  int ldo;
  int nparts;
  int row_scale; // 1 = HI8_ROW per-row scale, 0 = HINT8_G128 per-128 scale
  int row_off[6];
  int row_end[6];
};

// Helper: HINT8_G128 / HI8_ROW dot product for up to 2 consecutive weight rows across 1..4 input rows (r0..r0+mr-1).
// Uses 16B coalesced uint4 loads (512 weights/step) + 256/128 tails; 0-ULP identical across all M!
inline void hint8_2col_mb4(const device float* XROT, const device int8_t* w0, const device half* s0,
                           device bfloat* OUT, int col0, int nr, int r0, int mr, int k, int ldo, uint lane,
                           bool row_scale) {
  const int nb = k >> 7;
  const uint s_sub4 = lane >> 3u;
  const float row_sc0 = row_scale ? float(s0[0]) : 0.0f;
  const float row_sc1 = (row_scale && nr == 2) ? float(s0[1]) : 0.0f;
  float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  int k0 = 0;
  for (; k0 + 512 <= k; k0 += 512) {
    const uint b = uint(k0 >> 7) + s_sub4;
    const uint kx = uint(k0) + lane * 16u;
    const uint4 r0w = *(const device uint4*)(w0 + kx);
    const float sc0 = row_scale ? row_sc0 : float(s0[b]);
    const float4 wa0 = float4(as_type<char4>(r0w.x)), wa1 = float4(as_type<char4>(r0w.y));
    const float4 wa2 = float4(as_type<char4>(r0w.z)), wa3 = float4(as_type<char4>(r0w.w));
    float4 wb0 = float4(0.0f), wb1 = float4(0.0f), wb2 = float4(0.0f), wb3 = float4(0.0f);
    float sc1 = 0.0f;
    if (nr == 2) {
      const uint4 r1w = *(const device uint4*)(w0 + k + kx);
      sc1 = row_scale ? row_sc1 : float(s0[nb + b]);
      wb0 = float4(as_type<char4>(r1w.x)); wb1 = float4(as_type<char4>(r1w.y));
      wb2 = float4(as_type<char4>(r1w.z)); wb3 = float4(as_type<char4>(r1w.w));
    }
    HINT_UNROLL
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const device float4* xp = (const device float4*)(XROT + size_t(r0 + m) * k + kx);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        a0[m] = metal::fma(sc0, dot(x0, wa0) + dot(x1, wa1) + dot(x2, wa2) + dot(x3, wa3), a0[m]);
        if (nr == 2) a1[m] = metal::fma(sc1, dot(x0, wb0) + dot(x1, wb1) + dot(x2, wb2) + dot(x3, wb3), a1[m]);
      }
    }
  }
  if (k0 + 256 <= k) {
    const uint b = uint(k0 >> 7) + (lane >> 4u);
    const uint kx = uint(k0) + lane * 8u;
    const uint2 r0w = *(const device uint2*)(w0 + kx);
    const float sc0 = row_scale ? row_sc0 : float(s0[b]);
    const float4 wa0 = float4(as_type<char4>(r0w.x)), wa1 = float4(as_type<char4>(r0w.y));
    float4 wb0 = float4(0.0f), wb1 = float4(0.0f);
    float sc1 = 0.0f;
    if (nr == 2) {
      const uint2 r1w = *(const device uint2*)(w0 + k + kx);
      sc1 = row_scale ? row_sc1 : float(s0[nb + b]);
      wb0 = float4(as_type<char4>(r1w.x)); wb1 = float4(as_type<char4>(r1w.y));
    }
    HINT_UNROLL
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const device float4* xp = (const device float4*)(XROT + size_t(r0 + m) * k + kx);
        const float4 x0 = xp[0], x1 = xp[1];
        a0[m] = metal::fma(sc0, dot(x0, wa0) + dot(x1, wa1), a0[m]);
        if (nr == 2) a1[m] = metal::fma(sc1, dot(x0, wb0) + dot(x1, wb1), a1[m]);
      }
    }
    k0 += 256;
  }
  if (k0 + 128 <= k) {
    const uint b = uint(k0 >> 7);
    const uint kx = uint(k0) + lane * 4u;
    const float4 wa0 = float4(*(const device char4*)(w0 + kx));
    const float sc0 = row_scale ? row_sc0 : float(s0[b]);
    const float4 wb0 = (nr == 2) ? float4(*(const device char4*)(w0 + k + kx)) : float4(0.0f);
    const float sc1 = (nr == 2) ? (row_scale ? row_sc1 : float(s0[nb + b])) : 0.0f;
    HINT_UNROLL
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const float4 xv = *(const device float4*)(XROT + size_t(r0 + m) * k + kx);
        a0[m] = metal::fma(sc0, dot(xv, wa0), a0[m]);
        if (nr == 2) a1[m] = metal::fma(sc1, dot(xv, wb0), a1[m]);
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < 4; ++m) {
    if (m < mr) {
      const float v0 = simd_sum(a0[m]);
      if (lane == 0u) OUT[size_t(r0 + m) * ldo + col0] = bfloat(v0);
      if (nr == 2) {
        const float v1 = simd_sum(a1[m]);
        if (lane == 0u) OUT[size_t(r0 + m) * ldo + col0 + 1] = bfloat(v1);
      }
    }
  }
}

// HINT8_G128 / HI8_ROW Single-Matrix Decode (M = 1..16): TG=(64,1,1), 2 cols/SG (4 cols/TG), Grid=(ceil(N/4), 1, 1)
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hint8_decode_u4(
    const device float*  XROT [[buffer(0)]],
    const device int8_t* W    [[buffer(1)]],
    const device half*   S    [[buffer(2)]],
    device bfloat*       OUT  [[buffer(3)]],
    constant HintDecArgs& a   [[buffer(4)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint  sg                  [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n) return;
  const int nr = metal::min(2, a.n - col0);
  const bool row_scale = (a.row_scale & 1) != 0;
  const int s_stride = row_scale ? 1 : (a.k >> 7);
  const device int8_t* w0 = W + size_t(col0) * a.k;
  const device half*   s0 = S + size_t(col0) * s_stride;
  for (int r0 = 0; r0 < a.rows; r0 += 4) {
    const int mr = metal::min(4, a.rows - r0);
    hint8_2col_mb4(XROT, w0, s0, OUT, col0, nr, r0, mr, a.k, a.ldo, lane, row_scale);
  }
}

// Fused Multi-Part HINT8_G128 / HI8_ROW Stack Decode (up to 6 parts: kda_in=6, mla_x=4, mla_qr=2) in ONE launch!
// Grid: (ceil(n_total/4), 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hint8_stack6_decode_u4(
    const device float*  XROT [[buffer(0)]],
    const device int8_t* W0   [[buffer(1)]], const device half* S0 [[buffer(2)]],
    const device int8_t* W1   [[buffer(3)]], const device half* S1 [[buffer(4)]],
    const device int8_t* W2   [[buffer(5)]], const device half* S2 [[buffer(6)]],
    const device int8_t* W3   [[buffer(7)]], const device half* S3 [[buffer(8)]],
    const device int8_t* W4   [[buffer(9)]], const device half* S4 [[buffer(10)]],
    const device int8_t* W5   [[buffer(11)]], const device half* S5 [[buffer(12)]],
    device bfloat*       OUT  [[buffer(13)]],
    constant HintStackArgs& a [[buffer(14)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint  sg                  [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n_total) return;
  int p = 0;
  for (int i = 0; i < a.nparts; ++i) {
    if (col0 < a.row_end[i]) { p = i; break; }
  }
  const int loc = col0 - a.row_off[p];
  const int nr = metal::min(2, a.row_end[p] - col0);
  const bool row_scale = (a.row_scale & 1) != 0;
  const int s_stride = row_scale ? 1 : (a.k >> 7);
  const device int8_t* wp = (p == 0) ? W0 : (p == 1) ? W1 : (p == 2) ? W2 : (p == 3) ? W3 : (p == 4) ? W4 : W5;
  const device half*   sp = (p == 0) ? S0 : (p == 1) ? S1 : (p == 2) ? S2 : (p == 3) ? S3 : (p == 4) ? S4 : S5;
  wp += size_t(loc) * a.k;
  sp += size_t(loc) * s_stride;
  for (int r0 = 0; r0 < a.rows; r0 += 4) {
    const int mr = metal::min(4, a.rows - r0);
    hint8_2col_mb4(XROT, wp, sp, OUT, col0, nr, r0, mr, a.k, a.ldo, lane, row_scale);
  }
}

// Fused HINT8_G128 / HI8_ROW Gate + Up + Clipped SwiGLU Decode (Dense MLP, M = 1..16):
// TG=(64,1,1), 1 col/SG (2 cols/TG), uint4 (16B/lane), MB=4 chunked -> 0-ULP identical across all M!
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hint8_glu_decode_u4(
    const device float*  XROT [[buffer(0)]],
    const device int8_t* WG   [[buffer(1)]],
    const device half*   SG   [[buffer(2)]],
    const device int8_t* WU   [[buffer(3)]],
    const device half*   SU   [[buffer(4)]],
    device bfloat*       OUT  [[buffer(5)]],
    constant HintDecArgs& a   [[buffer(6)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint  sg                  [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]]) {
  const int col = int(tgid.x) * 2 + int(sg);
  if (col >= a.n) return;
  const bool row_scale = (a.row_scale & 1) != 0;
  const int s_stride = row_scale ? 1 : (a.k >> 7);
  const uint s_sub4 = lane >> 3u;
  const device int8_t* wg0 = WG + size_t(col) * a.k;
  const device half*   sg0 = SG + size_t(col) * s_stride;
  const device int8_t* wu0 = WU + size_t(col) * a.k;
  const device half*   su0 = SU + size_t(col) * s_stride;
  const float row_scg = row_scale ? float(sg0[0]) : 0.0f;
  const float row_scu = row_scale ? float(su0[0]) : 0.0f;

  for (int r0 = 0; r0 < a.rows; r0 += 4) {
    const int mr = metal::min(4, a.rows - r0);
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const uint4 rg = *(const device uint4*)(wg0 + kx);
      const float scg = row_scale ? row_scg : float(sg0[b]);
      const float4 wg_0 = float4(as_type<char4>(rg.x)), wg_1 = float4(as_type<char4>(rg.y));
      const float4 wg_2 = float4(as_type<char4>(rg.z)), wg_3 = float4(as_type<char4>(rg.w));
      const uint4 ru = *(const device uint4*)(wu0 + kx);
      const float scu = row_scale ? row_scu : float(su0[b]);
      const float4 wu_0 = float4(as_type<char4>(ru.x)), wu_1 = float4(as_type<char4>(ru.y));
      const float4 wu_2 = float4(as_type<char4>(ru.z)), wu_3 = float4(as_type<char4>(ru.w));
      HINT_UNROLL
      for (int m = 0; m < 4; ++m) {
        if (m < mr) {
          const device float4* xp = (const device float4*)(XROT + size_t(r0 + m) * a.k + kx);
          const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
          ag[m] = metal::fma(scg, dot(x0, wg_0) + dot(x1, wg_1) + dot(x2, wg_2) + dot(x3, wg_3), ag[m]);
          au[m] = metal::fma(scu, dot(x0, wu_0) + dot(x1, wu_1) + dot(x2, wu_2) + dot(x3, wu_3), au[m]);
        }
      }
    }
    HINT_UNROLL
    for (int m = 0; m < 4; ++m) {
      if (m < mr) {
        const float gv = simd_sum(ag[m]);
        const float uv = simd_sum(au[m]);
        if (lane == 0u) OUT[size_t(r0 + m) * a.ldo + col] = hint_swiglu_bf(gv, uv, a.lim);
      }
    }
  }
}

// Helper: unpack 16 HINT4/HI4_ROW_U4 weights as 4 even/odd float4 vectors for lane `lane` inside a 512-weight step.
inline float hint4_unpack16_eo(const device uchar* w_step, const device half* s_step,
                               const device uchar* a_step, uint lane, bool row_scale,
                               thread float4& we0, thread float4& wo0, thread float4& we1, thread float4& wo1) {
  const uint2 wd = ((const device uint2*)w_step)[lane];
  const uchar sb = a_step[lane >> 1u];
  const float m = float(((lane & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) + 1u);
  const float eff = float(row_scale ? s_step[0] : s_step[lane >> 3u]) * m;
  const uchar4 b0 = as_type<uchar4>(wd.x);
  const uchar4 b1 = as_type<uchar4>(wd.y);
  we0 = float4(b0 & uchar4(0x0Fu)) - 8.0f;
  wo0 = float4(b0 >> uchar4(4u))   - 8.0f;
  we1 = float4(b1 & uchar4(0x0Fu)) - 8.0f;
  wo1 = float4(b1 >> uchar4(4u))   - 8.0f;
  return eff;
}

// Helper: unpack 16 HSQ4-Unif-G8 weights (2 groups of 8) as 4 even/odd float4 vectors for lane `lane` inside a 512-weight step.
inline float hsq4_g8_unpack16_eo(const device uchar* w_step, const device half* s_step,
                                 const device uchar* a_step, uint lane,
                                 thread float4& we0, thread float4& wo0, thread float4& we1, thread float4& wo1) {
  const uint2 wd = ((const device uint2*)w_step)[lane];
  const uchar sb = a_step[lane >> 1u];
  const uint sh = (lane & 1u) << 2u;
  const float m0 = float(2 * (4 - int((sb >> sh) & 3u)));
  const float m1 = float(2 * (4 - int((sb >> (sh + 2u)) & 3u)));
  const uchar4 b0 = as_type<uchar4>(wd.x);
  const uchar4 b1 = as_type<uchar4>(wd.y);
  we0 = (float4(b0 & uchar4(0x0Fu)) * 2.0f - 15.0f) * m0;
  wo0 = (float4(b0 >> uchar4(4u))   * 2.0f - 15.0f) * m0;
  we1 = (float4(b1 & uchar4(0x0Fu)) * 2.0f - 15.0f) * m1;
  wo1 = (float4(b1 >> uchar4(4u))   * 2.0f - 15.0f) * m1;
  return float(s_step[0]);
}

// Helper: unpack 16 HSQ4-Gauss-G16 weights (1 group of 16) as 4 even/odd float4 vectors for lane `lane` inside a 512-weight step.
inline float hsq4_g16_unpack16_eo(const device uchar* w_step, const device half* s_step,
                                  const device uchar* a_step, uint lane,
                                  thread float4& we0, thread float4& wo0, thread float4& we1, thread float4& wo1) {
  const uint2 wd = ((const device uint2*)w_step)[lane];
  const uchar sb = a_step[lane >> 1u];
  const int mg = int(((lane & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) + 1u);
  const uchar4 b0 = as_type<uchar4>(wd.x);
  const uchar4 b1 = as_type<uchar4>(wd.y);
  we0 = float4(float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0.x & 0x0Fu], mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0.y & 0x0Fu], mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0.z & 0x0Fu], mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0.w & 0x0Fu], mg)));
  wo0 = float4(float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0.x >> 4u],   mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0.y >> 4u],   mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0.z >> 4u],   mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b0.w >> 4u],   mg)));
  we1 = float4(float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1.x & 0x0Fu], mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1.y & 0x0Fu], mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1.z & 0x0Fu], mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1.w & 0x0Fu], mg)));
  wo1 = float4(float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1.x >> 4u],   mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1.y >> 4u],   mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1.z >> 4u],   mg)),
               float(sioq_hsq4_g16_i8(SIOQ_HSQ4_LUT_GAUSS[b1.w >> 4u],   mg)));
  return float(s_step[0]);
}

template <int MODE>
inline float hint4_mode_unpack16_eo(const device uchar* w_step, const device half* s_step,
                                    const device uchar* a_step, uint lane, bool row_scale,
                                    thread float4& we0, thread float4& wo0, thread float4& we1, thread float4& wo1) {
  if (MODE == 1) return hsq4_g8_unpack16_eo(w_step, s_step, a_step, lane, we0, wo0, we1, wo1);
  if (MODE == 2) return hsq4_g16_unpack16_eo(w_step, s_step, a_step, lane, we0, wo0, we1, wo1);
  return hint4_unpack16_eo(w_step, s_step, a_step, lane, row_scale, we0, wo0, we1, wo1);
}

// FUSED MoE Gate + Up + Clipped SwiGLU Decode for M = 1..4 (RPS=2 cols/TG, TG=(32, rows, 1)):
// Measured 781 GB/s at R=1 (4.04ms x43L) and 1,127 GB/s at R=4 (11.20ms x43L)!
// Grid: (ceil(N/2), slots + 1, 1), TG: (32, rows, 1)
template <int MODE>
inline void glm_moe_4b_glu_decode_2c_impl(
    const device float*   XROT,
    const device uchar*   WG,
    const device half*    SG,
    const device uchar*   AG,
    const device uchar*   WU,
    const device half*    SU,
    const device uchar*   AU,
    const device int32_t* UIDS,
    const device int32_t* UMEM,
    const device int32_t* UCOUNT,
    device bfloat*        ACT,
    const device int8_t*  SWG,
    const device half*    SSG,
    const device int8_t*  SWU,
    const device half*    SSU,
    device bfloat*        ACTS,
    constant HintDecArgs& a,
    uint3 tgid,
    uint  sg,
    uint  lane) {
  const int col0 = int(tgid.x) * 2;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1 < a.n);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;
  const bool routed_row = (MODE != 0) || ((a.row_scale & 1) != 0);
  const bool shared_row = (a.row_scale & 2) != 0;

  if (z == slots) {
    // Shared expert (HINT8_G128 / HI8_ROW): uint4 (16B/lane), 2 cols/TG, 1 SG per row
    const int r = int(sg);
    if (r >= a.rows) return;
    const uint s_sub4 = lane >> 3u;
    const int ss_stride = shared_row ? 1 : nb;
    float ag0v = 0.0f, au0v = 0.0f, ag1v = 0.0f, au1v = 0.0f;
    const device float*  xr  = XROT + size_t(r) * a.k;
    const device int8_t* wg0 = SWG + size_t(col0) * a.k;
    const device half*   sg0 = SSG + size_t(col0) * ss_stride;
    const device int8_t* wu0 = SWU + size_t(col0) * a.k;
    const device half*   su0 = SSU + size_t(col0) * ss_stride;
    const float r_sg0 = shared_row ? float(sg0[0]) : 0.0f;
    const float r_su0 = shared_row ? float(su0[0]) : 0.0f;
    const float r_sg1 = (shared_row && has1) ? float(sg0[1]) : 0.0f;
    const float r_su1 = (shared_row && has1) ? float(su0[1]) : 0.0f;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const uint4 rg0 = *(const device uint4*)(wg0 + kx);
      ag0v = metal::fma(shared_row ? r_sg0 : float(sg0[b]),
                        dot(x0, float4(as_type<char4>(rg0.x))) + dot(x1, float4(as_type<char4>(rg0.y))) +
                        dot(x2, float4(as_type<char4>(rg0.z))) + dot(x3, float4(as_type<char4>(rg0.w))), ag0v);
      const uint4 ru0 = *(const device uint4*)(wu0 + kx);
      au0v = metal::fma(shared_row ? r_su0 : float(su0[b]),
                        dot(x0, float4(as_type<char4>(ru0.x))) + dot(x1, float4(as_type<char4>(ru0.y))) +
                        dot(x2, float4(as_type<char4>(ru0.z))) + dot(x3, float4(as_type<char4>(ru0.w))), au0v);
      if (has1) {
        const uint4 rg1 = *(const device uint4*)(wg0 + a.k + kx);
        ag1v = metal::fma(shared_row ? r_sg1 : float(sg0[nb + b]),
                          dot(x0, float4(as_type<char4>(rg1.x))) + dot(x1, float4(as_type<char4>(rg1.y))) +
                          dot(x2, float4(as_type<char4>(rg1.z))) + dot(x3, float4(as_type<char4>(rg1.w))), ag1v);
        const uint4 ru1 = *(const device uint4*)(wu0 + a.k + kx);
        au1v = metal::fma(shared_row ? r_su1 : float(su0[nb + b]),
                          dot(x0, float4(as_type<char4>(ru1.x))) + dot(x1, float4(as_type<char4>(ru1.y))) +
                          dot(x2, float4(as_type<char4>(ru1.z))) + dot(x3, float4(as_type<char4>(ru1.w))), au1v);
      }
    }
    const float gv0 = simd_sum(ag0v), uv0 = simd_sum(au0v);
    if (lane == 0u) ACTS[size_t(r) * a.n + col0] = hint_swiglu_bf(gv0, uv0, a.lim);
    if (has1) {
      const float gv1 = simd_sum(ag1v), uv1 = simd_sum(au1v);
      if (lane == 0u) ACTS[size_t(r) * a.n + col0 + 1] = hint_swiglu_bf(gv1, uv1, a.lim);
    }
    return;
  }

  const int u_tot = (a.rows == 1) ? a.topk : UCOUNT[0];
  if (z >= u_tot) return;
  const int pick = (a.rows == 1) ? z : UMEM[z * HINT_MAX_ROWS + int(sg)];
  if (pick < 0) return;
  const int x_row = (a.rows == 1) ? 0 : (pick / a.topk);
  const int eid = UIDS[z];
  const long wrow = long(eid) * a.n + col0;
  const int rs_stride = routed_row ? 1 : nb;

  const device float* xr  = XROT + size_t(x_row) * a.k;
  const device uchar* wg0 = WG + wrow * (a.k >> 1);
  const device half*  sg0 = SG + wrow * rs_stride;
  const device uchar* ag0 = AG + wrow * (a.k >> 5);
  const device uchar* wu0 = WU + wrow * (a.k >> 1);
  const device half*  su0 = SU + wrow * rs_stride;
  const device uchar* au0 = AU + wrow * (a.k >> 5);

  float ag0v = 0.0f, au0v = 0.0f, ag1v = 0.0f, au1v = 0.0f;
  const size_t k_half = size_t(a.k >> 1);
  const size_t k_aux  = size_t(a.k >> 5);

  for (int k0 = 0; k0 < a.k; k0 += 512) {
    const uint kx = uint(k0) + lane * 16u;
    const device float4* xp = (const device float4*)(xr + kx);
    const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z);
    const float4 xo0 = float4(x0.y, x0.w, x1.y, x1.w);
    const float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z);
    const float4 xo1 = float4(x2.y, x2.w, x3.y, x3.w);
    const size_t w_off = size_t(k0 >> 1), s_off = routed_row ? 0 : size_t(k0 >> 7), a_off = size_t(k0 >> 5);
    float4 w0, w1, w2, w3;
    float eff = hint4_mode_unpack16_eo<MODE>(wg0 + w_off, sg0 + s_off, ag0 + a_off, lane, routed_row, w0, w1, w2, w3);
    ag0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), ag0v);
    eff = hint4_mode_unpack16_eo<MODE>(wu0 + w_off, su0 + s_off, au0 + a_off, lane, routed_row, w0, w1, w2, w3);
    au0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), au0v);
    if (has1) {
      eff = hint4_mode_unpack16_eo<MODE>(wg0 + k_half + w_off, sg0 + rs_stride + s_off, ag0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
      ag1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), ag1v);
      eff = hint4_mode_unpack16_eo<MODE>(wu0 + k_half + w_off, su0 + rs_stride + s_off, au0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
      au1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), au1v);
    }
  }

  const float gv0 = simd_sum(ag0v), uv0 = simd_sum(au0v);
  if (lane == 0u) ACT[size_t(pick) * a.n + col0] = hint_swiglu_bf(gv0, uv0, a.lim);
  if (has1) {
    const float gv1 = simd_sum(ag1v), uv1 = simd_sum(au1v);
    if (lane == 0u) ACT[size_t(pick) * a.n + col0 + 1] = hint_swiglu_bf(gv1, uv1, a.lim);
  }
}

#define DEFINE_GLM_MOE_GLU_DECODE_2C(NAME, MODE) \
[[max_total_threads_per_threadgroup(128)]] \
[[kernel]] void NAME( \
    const device float*   XROT   [[buffer(0)]], \
    const device uchar*   WG     [[buffer(1)]], \
    const device half*    SG     [[buffer(2)]], \
    const device uchar*   AG     [[buffer(3)]], \
    const device uchar*   WU     [[buffer(4)]], \
    const device half*    SU     [[buffer(5)]], \
    const device uchar*   AU     [[buffer(6)]], \
    const device int32_t* UIDS   [[buffer(7)]], \
    const device int32_t* UMEM   [[buffer(8)]], \
    const device int32_t* UCOUNT [[buffer(9)]], \
    device bfloat*        ACT    [[buffer(10)]], \
    const device int8_t*  SWG    [[buffer(11)]], \
    const device half*    SSG    [[buffer(12)]], \
    const device int8_t*  SWU    [[buffer(13)]], \
    const device half*    SSU    [[buffer(14)]], \
    device bfloat*        ACTS   [[buffer(15)]], \
    constant HintDecArgs& a      [[buffer(16)]], \
    uint3 tgid                   [[threadgroup_position_in_grid]], \
    uint  sg                     [[simdgroup_index_in_threadgroup]], \
    uint  lane                   [[thread_index_in_simdgroup]]) { \
  glm_moe_4b_glu_decode_2c_impl<MODE>(XROT, WG, SG, AG, WU, SU, AU, UIDS, UMEM, UCOUNT, ACT, SWG, SSG, SWU, SSU, ACTS, a, tgid, sg, lane); \
}

DEFINE_GLM_MOE_GLU_DECODE_2C(glm_hint4_moe_glu_decode_2c, 0)
DEFINE_GLM_MOE_GLU_DECODE_2C(glm_hsq4_g8_moe_glu_decode_2c, 1)
DEFINE_GLM_MOE_GLU_DECODE_2C(glm_hsq4_g16_moe_glu_decode_2c, 2)

// FUSED MoE Gate + Up + Clipped SwiGLU Decode for M = 5..16 (TG=(64,1,1), 2 SGs x 2 cols = 4 cols/TG):
// Measured 1,153 GB/s at R=12! ZERO idle SGs, chunk-of-2 active members, 0-ULP identical to _2c!
template <int MODE>
inline void glm_moe_4b_glu_decode_64_impl(
    const device float*   XROT,
    const device uchar*   WG,
    const device half*    SG,
    const device uchar*   AG,
    const device uchar*   WU,
    const device half*    SU,
    const device uchar*   AU,
    const device int32_t* UIDS,
    const device int32_t* UMEM,
    const device int32_t* UCOUNT,
    device bfloat*        ACT,
    const device int8_t*  SWG,
    const device half*    SSG,
    const device int8_t*  SWU,
    const device half*    SSU,
    device bfloat*        ACTS,
    constant HintDecArgs& a,
    uint3 tgid,
    uint  sg,
    uint  lane) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1 < a.n);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;
  const bool routed_row = (MODE != 0) || ((a.row_scale & 1) != 0);
  const bool shared_row = (a.row_scale & 2) != 0;

  if (z == slots) {
    const uint s_sub4 = lane >> 3u;
    const int ss_stride = shared_row ? 1 : nb;
    const device int8_t* wg0 = SWG + size_t(col0) * a.k;
    const device half*   sg0 = SSG + size_t(col0) * ss_stride;
    const device int8_t* wu0 = SWU + size_t(col0) * a.k;
    const device half*   su0 = SSU + size_t(col0) * ss_stride;
    const float r_sg0 = shared_row ? float(sg0[0]) : 0.0f;
    const float r_su0 = shared_row ? float(su0[0]) : 0.0f;
    const float r_sg1 = (shared_row && has1) ? float(sg0[1]) : 0.0f;
    const float r_su1 = (shared_row && has1) ? float(su0[1]) : 0.0f;
    for (int r0 = 0; r0 < a.rows; r0 += 4) {
      const int mr = metal::min(4, a.rows - r0);
      float ag0[4] = {0}, au0[4] = {0}, ag1[4] = {0}, au1[4] = {0};
      for (int k0 = 0; k0 < a.k; k0 += 512) {
        const uint b = uint(k0 >> 7) + s_sub4;
        const uint kx = uint(k0) + lane * 16u;
        const uint4 rg0 = *(const device uint4*)(wg0 + kx);
        const float scg0 = shared_row ? r_sg0 : float(sg0[b]);
        const float4 ga0 = float4(as_type<char4>(rg0.x)), ga1 = float4(as_type<char4>(rg0.y));
        const float4 ga2 = float4(as_type<char4>(rg0.z)), ga3 = float4(as_type<char4>(rg0.w));
        const uint4 ru0 = *(const device uint4*)(wu0 + kx);
        const float scu0 = shared_row ? r_su0 : float(su0[b]);
        const float4 ua0 = float4(as_type<char4>(ru0.x)), ua1 = float4(as_type<char4>(ru0.y));
        const float4 ua2 = float4(as_type<char4>(ru0.z)), ua3 = float4(as_type<char4>(ru0.w));
        float4 gb0(0), gb1(0), gb2(0), gb3(0), ub0(0), ub1(0), ub2(0), ub3(0);
        float scg1 = 0, scu1 = 0;
        if (has1) {
          const uint4 rg1 = *(const device uint4*)(wg0 + a.k + kx);
          scg1 = shared_row ? r_sg1 : float(sg0[nb + b]);
          gb0 = float4(as_type<char4>(rg1.x)); gb1 = float4(as_type<char4>(rg1.y));
          gb2 = float4(as_type<char4>(rg1.z)); gb3 = float4(as_type<char4>(rg1.w));
          const uint4 ru1 = *(const device uint4*)(wu0 + a.k + kx);
          scu1 = shared_row ? r_su1 : float(su0[nb + b]);
          ub0 = float4(as_type<char4>(ru1.x)); ub1 = float4(as_type<char4>(ru1.y));
          ub2 = float4(as_type<char4>(ru1.z)); ub3 = float4(as_type<char4>(ru1.w));
        }
        HINT_UNROLL
        for (int m = 0; m < 4; ++m) {
          if (m < mr) {
            const device float4* xp = (const device float4*)(XROT + size_t(r0 + m) * a.k + kx);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            ag0[m] = metal::fma(scg0, dot(x0, ga0) + dot(x1, ga1) + dot(x2, ga2) + dot(x3, ga3), ag0[m]);
            au0[m] = metal::fma(scu0, dot(x0, ua0) + dot(x1, ua1) + dot(x2, ua2) + dot(x3, ua3), au0[m]);
            if (has1) {
              ag1[m] = metal::fma(scg1, dot(x0, gb0) + dot(x1, gb1) + dot(x2, gb2) + dot(x3, gb3), ag1[m]);
              au1[m] = metal::fma(scu1, dot(x0, ub0) + dot(x1, ub1) + dot(x2, ub2) + dot(x3, ub3), au1[m]);
            }
          }
        }
      }
      HINT_UNROLL
      for (int m = 0; m < 4; ++m) {
        if (m < mr) {
          const float g0 = simd_sum(ag0[m]), u0 = simd_sum(au0[m]);
          if (lane == 0u) ACTS[size_t(r0 + m) * a.n + col0] = hint_swiglu_bf(g0, u0, a.lim);
          if (has1) {
            const float g1 = simd_sum(ag1[m]), u1 = simd_sum(au1[m]);
            if (lane == 0u) ACTS[size_t(r0 + m) * a.n + col0 + 1] = hint_swiglu_bf(g1, u1, a.lim);
          }
        }
      }
    }
    return;
  }

  if (z >= UCOUNT[0]) return;
  const int eid = UIDS[z];
  const long wrow = long(eid) * a.n + col0;
  const int rs_stride = routed_row ? 1 : nb;
  const device uchar* wg0 = WG + wrow * (a.k >> 1);
  const device half*  sg0 = SG + wrow * rs_stride;
  const device uchar* ag0 = AG + wrow * (a.k >> 5);
  const device uchar* wu0 = WU + wrow * (a.k >> 1);
  const device half*  su0 = SU + wrow * rs_stride;
  const device uchar* au0 = AU + wrow * (a.k >> 5);
  const size_t k_half = size_t(a.k >> 1), k_aux = size_t(a.k >> 5);
  const device int32_t* mp = UMEM + z * HINT_MAX_ROWS;

  for (int m = 0; m < HINT_MAX_ROWS; m += 2) {
    const int ma = mp[m];
    if (ma < 0) break;
    const int mb = (m + 1 < HINT_MAX_ROWS) ? mp[m + 1] : -1;
    const device float* xra = XROT + size_t(ma / a.topk) * a.k;
    const device float* xrb = (mb >= 0) ? (XROT + size_t(mb / a.topk) * a.k) : xra;
    float aga0 = 0, aua0 = 0, aga1 = 0, aua1 = 0;
    float agb0 = 0, aub0 = 0, agb1 = 0, aub1 = 0;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xpa = (const device float4*)(xra + kx);
      const float4 a0 = xpa[0], a1 = xpa[1], a2 = xpa[2], a3 = xpa[3];
      const float4 ae0(a0.x, a0.z, a1.x, a1.z), ao0(a0.y, a0.w, a1.y, a1.w);
      const float4 ae1(a2.x, a2.z, a3.x, a3.z), ao1(a2.y, a2.w, a3.y, a3.w);
      float4 be0 = ae0, bo0 = ao0, be1 = ae1, bo1 = ao1;
      if (mb >= 0) {
        const device float4* xpb = (const device float4*)(xrb + kx);
        const float4 b0 = xpb[0], b1 = xpb[1], b2 = xpb[2], b3 = xpb[3];
        be0 = float4(b0.x, b0.z, b1.x, b1.z); bo0 = float4(b0.y, b0.w, b1.y, b1.w);
        be1 = float4(b2.x, b2.z, b3.x, b3.z); bo1 = float4(b2.y, b2.w, b3.y, b3.w);
      }
      const size_t w_off = size_t(k0 >> 1), s_off = routed_row ? 0 : size_t(k0 >> 7), a_off = size_t(k0 >> 5);
      float4 w0, w1, w2, w3;
      float eff = hint4_mode_unpack16_eo<MODE>(wg0 + w_off, sg0 + s_off, ag0 + a_off, lane, routed_row, w0, w1, w2, w3);
      aga0 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aga0);
      if (mb >= 0) agb0 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), agb0);
      eff = hint4_mode_unpack16_eo<MODE>(wu0 + w_off, su0 + s_off, au0 + a_off, lane, routed_row, w0, w1, w2, w3);
      aua0 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aua0);
      if (mb >= 0) aub0 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), aub0);
      if (has1) {
        eff = hint4_mode_unpack16_eo<MODE>(wg0 + k_half + w_off, sg0 + rs_stride + s_off, ag0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
        aga1 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aga1);
        if (mb >= 0) agb1 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), agb1);
        eff = hint4_mode_unpack16_eo<MODE>(wu0 + k_half + w_off, su0 + rs_stride + s_off, au0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
        aua1 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aua1);
        if (mb >= 0) aub1 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), aub1);
      }
    }
    const float g0 = simd_sum(aga0), u0 = simd_sum(aua0);
    if (lane == 0u) ACT[size_t(ma) * a.n + col0] = hint_swiglu_bf(g0, u0, a.lim);
    if (has1) {
      const float g1 = simd_sum(aga1), u1 = simd_sum(aua1);
      if (lane == 0u) ACT[size_t(ma) * a.n + col0 + 1] = hint_swiglu_bf(g1, u1, a.lim);
    }
    if (mb >= 0) {
      const float h0 = simd_sum(agb0), v0 = simd_sum(aub0);
      if (lane == 0u) ACT[size_t(mb) * a.n + col0] = hint_swiglu_bf(h0, v0, a.lim);
      if (has1) {
        const float h1 = simd_sum(agb1), v1 = simd_sum(aub1);
        if (lane == 0u) ACT[size_t(mb) * a.n + col0 + 1] = hint_swiglu_bf(h1, v1, a.lim);
      }
    }
  }
}

#define DEFINE_GLM_MOE_GLU_DECODE_64(NAME, MODE) \
[[max_total_threads_per_threadgroup(64)]] \
[[kernel]] void NAME( \
    const device float*   XROT   [[buffer(0)]], \
    const device uchar*   WG     [[buffer(1)]], \
    const device half*    SG     [[buffer(2)]], \
    const device uchar*   AG     [[buffer(3)]], \
    const device uchar*   WU     [[buffer(4)]], \
    const device half*    SU     [[buffer(5)]], \
    const device uchar*   AU     [[buffer(6)]], \
    const device int32_t* UIDS   [[buffer(7)]], \
    const device int32_t* UMEM   [[buffer(8)]], \
    const device int32_t* UCOUNT [[buffer(9)]], \
    device bfloat*        ACT    [[buffer(10)]], \
    const device int8_t*  SWG    [[buffer(11)]], \
    const device half*    SSG    [[buffer(12)]], \
    const device int8_t*  SWU    [[buffer(13)]], \
    const device half*    SSU    [[buffer(14)]], \
    device bfloat*        ACTS   [[buffer(15)]], \
    constant HintDecArgs& a      [[buffer(16)]], \
    uint3 tgid                   [[threadgroup_position_in_grid]], \
    uint  sg                     [[simdgroup_index_in_threadgroup]], \
    uint  lane                   [[thread_index_in_simdgroup]]) { \
  glm_moe_4b_glu_decode_64_impl<MODE>(XROT, WG, SG, AG, WU, SU, AU, UIDS, UMEM, UCOUNT, ACT, SWG, SSG, SWU, SSU, ACTS, a, tgid, sg, lane); \
}

DEFINE_GLM_MOE_GLU_DECODE_64(glm_hint4_moe_glu_decode_64, 0)
DEFINE_GLM_MOE_GLU_DECODE_64(glm_hsq4_g8_moe_glu_decode_64, 1)
DEFINE_GLM_MOE_GLU_DECODE_64(glm_hsq4_g16_moe_glu_decode_64, 2)

// FUSED MoE Down Decode for M = 1..4 (RPS=2 cols/TG, TG=(32, rows, 1)) -> 1,152 GB/s peak!
// Grid: (ceil(D/2), slots + 1, 1), TG: (32, rows, 1)
template <int MODE>
inline void glm_moe_4b_down_decode_2c_impl(
    const device float*   XROT,
    const device uchar*   WD,
    const device half*    SD,
    const device uchar*   AD,
    const device int32_t* UIDS,
    const device int32_t* UMEM,
    const device int32_t* UCOUNT,
    device bfloat*        YE,
    const device float*   XROT_S,
    const device int8_t*  SWD,
    const device half*    SSD,
    device bfloat*        YS,
    constant HintDecArgs& a,
    uint3 tgid,
    uint  sg,
    uint  lane) {
  const int col0 = int(tgid.x) * 2;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1 < a.n);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;
  const bool routed_row = (MODE != 0) || ((a.row_scale & 1) != 0);
  const bool shared_row = (a.row_scale & 2) != 0;

  if (z == slots) {
    const int r = int(sg);
    if (r >= a.rows) return;
    const uint s_sub4 = lane >> 3u;
    const int ss_stride = shared_row ? 1 : nb;
    float a0v = 0.0f, a1v = 0.0f;
    const device float*  xr = XROT_S + size_t(r) * a.k;
    const device int8_t* w0 = SWD + size_t(col0) * a.k;
    const device half*   s0 = SSD + size_t(col0) * ss_stride;
    const float r_s0 = shared_row ? float(s0[0]) : 0.0f;
    const float r_s1 = (shared_row && has1) ? float(s0[1]) : 0.0f;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const uint4 r0 = *(const device uint4*)(w0 + kx);
      a0v = metal::fma(shared_row ? r_s0 : float(s0[b]),
                       dot(x0, float4(as_type<char4>(r0.x))) + dot(x1, float4(as_type<char4>(r0.y))) +
                       dot(x2, float4(as_type<char4>(r0.z))) + dot(x3, float4(as_type<char4>(r0.w))), a0v);
      if (has1) {
        const uint4 r1 = *(const device uint4*)(w0 + a.k + kx);
        a1v = metal::fma(shared_row ? r_s1 : float(s0[nb + b]),
                         dot(x0, float4(as_type<char4>(r1.x))) + dot(x1, float4(as_type<char4>(r1.y))) +
                         dot(x2, float4(as_type<char4>(r1.z))) + dot(x3, float4(as_type<char4>(r1.w))), a1v);
      }
    }
    const float v0 = simd_sum(a0v);
    if (lane == 0u) YS[size_t(r) * a.n + col0] = bfloat(v0);
    if (has1) {
      const float v1 = simd_sum(a1v);
      if (lane == 0u) YS[size_t(r) * a.n + col0 + 1] = bfloat(v1);
    }
    return;
  }

  const int u_tot = (a.rows == 1) ? a.topk : UCOUNT[0];
  if (z >= u_tot) return;
  const int pick = (a.rows == 1) ? z : UMEM[z * HINT_MAX_ROWS + int(sg)];
  if (pick < 0) return;
  const int eid = UIDS[z];
  const long wrow = long(eid) * a.n + col0;
  const int rs_stride = routed_row ? 1 : nb;

  const device float* xr  = XROT + size_t(pick) * a.k;
  const device uchar* wd0 = WD + wrow * (a.k >> 1);
  const device half*  sd0 = SD + wrow * rs_stride;
  const device uchar* ad0 = AD + wrow * (a.k >> 5);

  float a0v = 0.0f, a1v = 0.0f;
  const size_t k_half = size_t(a.k >> 1), k_aux = size_t(a.k >> 5);

  for (int k0 = 0; k0 < a.k; k0 += 512) {
    const uint kx = uint(k0) + lane * 16u;
    const device float4* xp = (const device float4*)(xr + kx);
    const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z);
    const float4 xo0 = float4(x0.y, x0.w, x1.y, x1.w);
    const float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z);
    const float4 xo1 = float4(x2.y, x2.w, x3.y, x3.w);
    const size_t w_off = size_t(k0 >> 1), s_off = routed_row ? 0 : size_t(k0 >> 7), a_off = size_t(k0 >> 5);
    float4 w0, w1, w2, w3;
    float eff = hint4_mode_unpack16_eo<MODE>(wd0 + w_off, sd0 + s_off, ad0 + a_off, lane, routed_row, w0, w1, w2, w3);
    a0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), a0v);
    if (has1) {
      eff = hint4_mode_unpack16_eo<MODE>(wd0 + k_half + w_off, sd0 + rs_stride + s_off, ad0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
      a1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), a1v);
    }
  }

  const float v0 = simd_sum(a0v);
  if (lane == 0u) YE[size_t(pick) * a.n + col0] = bfloat(v0);
  if (has1) {
    const float v1 = simd_sum(a1v);
    if (lane == 0u) YE[size_t(pick) * a.n + col0 + 1] = bfloat(v1);
  }
}

#define DEFINE_GLM_MOE_DOWN_DECODE_2C(NAME, MODE) \
[[max_total_threads_per_threadgroup(128)]] \
[[kernel]] void NAME( \
    const device float*   XROT   [[buffer(0)]], \
    const device uchar*   WD     [[buffer(1)]], \
    const device half*    SD     [[buffer(2)]], \
    const device uchar*   AD     [[buffer(3)]], \
    const device int32_t* UIDS   [[buffer(4)]], \
    const device int32_t* UMEM   [[buffer(5)]], \
    const device int32_t* UCOUNT [[buffer(6)]], \
    device bfloat*        YE     [[buffer(7)]], \
    const device float*   XROT_S [[buffer(8)]], \
    const device int8_t*  SWD    [[buffer(9)]], \
    const device half*    SSD    [[buffer(10)]], \
    device bfloat*        YS     [[buffer(11)]], \
    constant HintDecArgs& a      [[buffer(12)]], \
    uint3 tgid                   [[threadgroup_position_in_grid]], \
    uint  sg                     [[simdgroup_index_in_threadgroup]], \
    uint  lane                   [[thread_index_in_simdgroup]]) { \
  glm_moe_4b_down_decode_2c_impl<MODE>(XROT, WD, SD, AD, UIDS, UMEM, UCOUNT, YE, XROT_S, SWD, SSD, YS, a, tgid, sg, lane); \
}

DEFINE_GLM_MOE_DOWN_DECODE_2C(glm_hint4_moe_down_decode_2c, 0)
DEFINE_GLM_MOE_DOWN_DECODE_2C(glm_hsq4_g8_moe_down_decode_2c, 1)
DEFINE_GLM_MOE_DOWN_DECODE_2C(glm_hsq4_g16_moe_down_decode_2c, 2)

// FUSED MoE Down Decode for M = 5..16 (TG=(64,1,1), 2 SGs x 2 cols = 4 cols/TG, chunk-of-2 members):
// 0-ULP identical to _2c! Grid: (ceil(D/4), slots + 1, 1), TG: (64, 1, 1)
template <int MODE>
inline void glm_moe_4b_down_decode_64_impl(
    const device float*   XROT,
    const device uchar*   WD,
    const device half*    SD,
    const device uchar*   AD,
    const device int32_t* UIDS,
    const device int32_t* UMEM,
    const device int32_t* UCOUNT,
    device bfloat*        YE,
    const device float*   XROT_S,
    const device int8_t*  SWD,
    const device half*    SSD,
    device bfloat*        YS,
    constant HintDecArgs& a,
    uint3 tgid,
    uint  sg,
    uint  lane) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n) return;
  const int nr = metal::min(2, a.n - col0);
  const bool has1 = (nr == 2);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;
  const bool routed_row = (MODE != 0) || ((a.row_scale & 1) != 0);
  const bool shared_row = (a.row_scale & 2) != 0;

  if (z == slots) {
    const int ss_stride = shared_row ? 1 : nb;
    const device int8_t* w0 = SWD + size_t(col0) * a.k;
    const device half*   s0 = SSD + size_t(col0) * ss_stride;
    for (int r0 = 0; r0 < a.rows; r0 += 4) {
      const int mr = metal::min(4, a.rows - r0);
      hint8_2col_mb4(XROT_S, w0, s0, YS, col0, nr, r0, mr, a.k, a.n, lane, shared_row);
    }
    return;
  }

  if (z >= UCOUNT[0]) return;
  const int eid = UIDS[z];
  const long wrow = long(eid) * a.n + col0;
  const int rs_stride = routed_row ? 1 : nb;
  const device uchar* wd0 = WD + wrow * (a.k >> 1);
  const device half*  sd0 = SD + wrow * rs_stride;
  const device uchar* ad0 = AD + wrow * (a.k >> 5);
  const size_t k_half = size_t(a.k >> 1), k_aux = size_t(a.k >> 5);
  const device int32_t* mp = UMEM + z * HINT_MAX_ROWS;

  for (int m = 0; m < HINT_MAX_ROWS; m += 2) {
    const int ma = mp[m];
    if (ma < 0) break;
    const int mb = (m + 1 < HINT_MAX_ROWS) ? mp[m + 1] : -1;
    const device float* xra = XROT + size_t(ma) * a.k;
    const device float* xrb = (mb >= 0) ? (XROT + size_t(mb) * a.k) : xra;
    float aa0 = 0, aa1 = 0, ab0 = 0, ab1 = 0;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xpa = (const device float4*)(xra + kx);
      const float4 a0 = xpa[0], a1 = xpa[1], a2 = xpa[2], a3 = xpa[3];
      const float4 ae0(a0.x, a0.z, a1.x, a1.z), ao0(a0.y, a0.w, a1.y, a1.w);
      const float4 ae1(a2.x, a2.z, a3.x, a3.z), ao1(a2.y, a2.w, a3.y, a3.w);
      float4 be0 = ae0, bo0 = ao0, be1 = ae1, bo1 = ao1;
      if (mb >= 0) {
        const device float4* xpb = (const device float4*)(xrb + kx);
        const float4 b0 = xpb[0], b1 = xpb[1], b2 = xpb[2], b3 = xpb[3];
        be0 = float4(b0.x, b0.z, b1.x, b1.z); bo0 = float4(b0.y, b0.w, b1.y, b1.w);
        be1 = float4(b2.x, b2.z, b3.x, b3.z); bo1 = float4(b2.y, b2.w, b3.y, b3.w);
      }
      const size_t w_off = size_t(k0 >> 1), s_off = routed_row ? 0 : size_t(k0 >> 7), a_off = size_t(k0 >> 5);
      float4 w0, w1, w2, w3;
      float eff = hint4_mode_unpack16_eo<MODE>(wd0 + w_off, sd0 + s_off, ad0 + a_off, lane, routed_row, w0, w1, w2, w3);
      aa0 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aa0);
      if (mb >= 0) ab0 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), ab0);
      if (has1) {
        eff = hint4_mode_unpack16_eo<MODE>(wd0 + k_half + w_off, sd0 + rs_stride + s_off, ad0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
        aa1 = metal::fma(eff, dot(ae0, w0) + dot(ao0, w1) + dot(ae1, w2) + dot(ao1, w3), aa1);
        if (mb >= 0) ab1 = metal::fma(eff, dot(be0, w0) + dot(bo0, w1) + dot(be1, w2) + dot(bo1, w3), ab1);
      }
    }
    const float v0 = simd_sum(aa0);
    if (lane == 0u) YE[size_t(ma) * a.n + col0] = bfloat(v0);
    if (has1) {
      const float v1 = simd_sum(aa1);
      if (lane == 0u) YE[size_t(ma) * a.n + col0 + 1] = bfloat(v1);
    }
    if (mb >= 0) {
      const float u0 = simd_sum(ab0);
      if (lane == 0u) YE[size_t(mb) * a.n + col0] = bfloat(u0);
      if (has1) {
        const float u1 = simd_sum(ab1);
        if (lane == 0u) YE[size_t(mb) * a.n + col0 + 1] = bfloat(u1);
      }
    }
  }
}

#define DEFINE_GLM_MOE_DOWN_DECODE_64(NAME, MODE) \
[[max_total_threads_per_threadgroup(64)]] \
[[kernel]] void NAME( \
    const device float*   XROT   [[buffer(0)]], \
    const device uchar*   WD     [[buffer(1)]], \
    const device half*    SD     [[buffer(2)]], \
    const device uchar*   AD     [[buffer(3)]], \
    const device int32_t* UIDS   [[buffer(4)]], \
    const device int32_t* UMEM   [[buffer(5)]], \
    const device int32_t* UCOUNT [[buffer(6)]], \
    device bfloat*        YE     [[buffer(7)]], \
    const device float*   XROT_S [[buffer(8)]], \
    const device int8_t*  SWD    [[buffer(9)]], \
    const device half*    SSD    [[buffer(10)]], \
    device bfloat*        YS     [[buffer(11)]], \
    constant HintDecArgs& a      [[buffer(12)]], \
    uint3 tgid                   [[threadgroup_position_in_grid]], \
    uint  sg                     [[simdgroup_index_in_threadgroup]], \
    uint  lane                   [[thread_index_in_simdgroup]]) { \
  glm_moe_4b_down_decode_64_impl<MODE>(XROT, WD, SD, AD, UIDS, UMEM, UCOUNT, YE, XROT_S, SWD, SSD, YS, a, tgid, sg, lane); \
}

DEFINE_GLM_MOE_DOWN_DECODE_64(glm_hint4_moe_down_decode_64, 0)
DEFINE_GLM_MOE_DOWN_DECODE_64(glm_hsq4_g8_moe_down_decode_64, 1)
DEFINE_GLM_MOE_DOWN_DECODE_64(glm_hsq4_g16_moe_down_decode_64, 2)

// ============================================================================
// 5. Intact Unrotated INT8_G128 Embedding & MLA kv_b_proj (Absorb & Unabsorb)
// ============================================================================

[[kernel]] void glm_int8_embed(
    const device uint32_t* IDS [[buffer(0)]],
    const device int8_t*   W   [[buffer(1)]],
    const device half*     S   [[buffer(2)]],
    constant int&          D   [[buffer(3)]],
    device bfloat*         OUT [[buffer(4)]],
    uint2 p                    [[thread_position_in_grid]]) {
  const int col = int(p.x);
  const int row = int(p.y);
  if (col >= D) return;
  const uint tok = IDS[row];
  const int nb = D >> 7;
  const float v = float(W[size_t(tok) * D + col]) * float(S[size_t(tok) * nb + (col >> 7)]);
  OUT[size_t(row) * D + col] = bfloat(v);
}

struct GlmKvInt8Args {
  uint stride, heads, rows, k, n, per_head, row_off;
};

// Decode & prefill absorb for intact unrotated INT8_G128 kv_b_proj:
// Y[r, h, col] = sum_{i=0..k-1} X[r, h, i] * W[h*per_head + row_off + i, col]
// where W has shape [heads*per_head, n] (n = kv_lora = 512, nb = 4)
// Grid: (1, n/32, heads), TG: (32, rows_tg, 1) — supports arbitrary rows via tg.x!
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void glm_absorb_int8_g128(
    const device int8_t*   W   [[buffer(0)]],
    const device half*     S   [[buffer(1)]],
    const device bfloat*   X   [[buffer(2)]],
    device bfloat*         Y   [[buffer(3)]],
    constant GlmKvInt8Args& a  [[buffer(4)]],
    uint3 tg                   [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint r = tg.x * 16u + sg;
  if (r >= a.rows) return;
  const uint h = tg.z;
  const uint out_col = 32u * tg.y;
  if (out_col >= a.n) return;
  const uint cols = metal::min(32u, a.n - out_col);
  const size_t nb = size_t(a.n >> 7u);
  const size_t w_head = size_t(h) * a.per_head + a.row_off;
  const device int8_t* ws = W + w_head * a.n + out_col + lane * a.n;
  const device half*   sc = S + w_head * nb + (out_col >> 7u) + lane * nb;
  const device bfloat* xp = X + size_t(r) * a.stride + size_t(h) * a.k + lane;
  device bfloat* yp = Y + (size_t(r) * a.heads + h) * a.n + out_col;

  float result[32] = {0};
  for (uint i = 0u; i < a.k; i += 32u) {
    if (i + lane < a.k) {
      const float xl = float(*xp) * float(*sc);
      const device char4* wp = (const device char4*)ws;
      HINT_UNROLL
      for (int j = 0; j < 8; ++j) {
        const char4 w4 = wp[j];
        result[4 * j + 0] += xl * float(w4.x);
        result[4 * j + 1] += xl * float(w4.y);
        result[4 * j + 2] += xl * float(w4.z);
        result[4 * j + 3] += xl * float(w4.w);
      }
    }
    xp += 32;
    sc += 32 * nb;
    ws += 32 * a.n;
  }
  for (uint k = 0u; k < cols; ++k) {
    const float v = simd_sum(result[k]);
    if (lane == 0u) yp[k] = bfloat(v);
  }
}

// Decode & prefill unabsorb for intact unrotated INT8_G128 kv_b_proj:
// OUT[r, h, out_row] = sum_{k=0..k-1} X[r, h, k] * W[h*per_head + row_off + out_row, k]
// Grid: (ceil(rows/16), ceil(n/4), heads), TG: (32, min(rows,16), 1)
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void glm_unabsorb_int8_g128(
    const device int8_t*   W   [[buffer(0)]],
    const device half*     S   [[buffer(1)]],
    const device bfloat*   X   [[buffer(2)]],
    device bfloat*         OUT [[buffer(3)]],
    constant GlmKvInt8Args& a  [[buffer(4)]],
    uint3 tg                   [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  constexpr uint RPS = 4u;
  const uint r = tg.x * 16u + sg;
  if (r >= a.rows) return;
  const uint h = tg.z;
  const uint out_row = RPS * tg.y;
  if (out_row >= a.n) return;
  const uint cols = metal::min(RPS, a.n - out_row);
  const size_t nb = size_t(a.k >> 7u);
  const size_t wrow0 = size_t(h) * a.per_head + a.row_off + out_row;
  const device int8_t* w = W + wrow0 * a.k + lane * 16u;
  const device half*   sc = S + wrow0 * nb + (lane >> 3u); // 16 elems/lane -> 8 lanes per 128-block
  const device bfloat* x = X + size_t(r) * a.stride + size_t(h) * a.k + lane * 16u;

  float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k0 = 0u; k0 < a.k; k0 += 512u) {
    if (k0 + lane * 16u < a.k) {
      float4 xt[4];
      HINT_UNROLL
      for (int i = 0; i < 4; ++i) {
        xt[i] = float4(float(x[4 * i + 0]), float(x[4 * i + 1]), float(x[4 * i + 2]), float(x[4 * i + 3]));
      }
      for (uint j = 0u; j < cols; ++j) {
        const device char4* wp = (const device char4*)(w + size_t(j) * a.k);
        float d = dot(xt[0], float4(wp[0])) + dot(xt[1], float4(wp[1])) +
                  dot(xt[2], float4(wp[2])) + dot(xt[3], float4(wp[3]));
        acc[j] += float(sc[size_t(j) * nb]) * d;
      }
    }
    w += 512;
    sc += 4;
    x += 512;
  }
  for (uint j = 0u; j < cols; ++j) {
    const float v = simd_sum(acc[j]);
    if (lane == 0u) OUT[(size_t(r) * a.heads + h) * a.n + out_row + j] = bfloat(v);
  }
}

// Prefill NAX absorb for intact unrotated INT8_G128 kv_b_proj (64x64 tiles per head, direct int8 NAX or bf16 NAX!)
// Since K = nope = 256 and N = kv_lora = 512 (W is [H*(nope+v), kv_lora] transposed!),
// we quantize X [M, H, 256] per-row and multiply by W_k [256, 512] in 64x64 tiles using BF16/FP32 NAX!
// Actually for kv_b_proj absorb (M x 256 x 512 x 64 heads), 256 is K and 512 is N:
// W_k[k, n] has scale per 128 along n! So W_k[k, c0..c0+63] shares ONE scale S[k, c0>>7] for ALL 64 cols!
// That means we can run direct-to-INT8 16x32x64 NAX OR BF16 NAX cleanly — wait: let's run 16x32x64 int8 NAX
// with non-transposed W_k (TB=false, [K=64, N=64]!) so absorb ALSO runs at 2x INT8 NAX TOPS!
[[kernel]] void glm_absorb_nax_int8_g128(
    const device int8_t* W [[buffer(0)]],
    const device half*   S [[buffer(1)]],
    const device bfloat* X [[buffer(2)]],
    device bfloat*       Y [[buffer(3)]],
    constant GlmKvInt8Args& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  // Grid: (kv_lora/64, ceil(M/64), heads), TG: (128, 1, 1)
  const int col0 = int(tgid.x) * 64;
  const int row0 = int(tgid.y) * 64;
  const int h = int(tgid.z);
  const int live_rows = metal::min(64, int(a.rows) - row0);
  if (live_rows <= 0) return;

  threadgroup int8_t tg_a[64 * 64]; // [64 rows, 64 K]
  threadgroup int8_t tg_w[64 * 64]; // [64 N, 64 K] transposed in TG so TB=true matches!
  threadgroup float  tg_as[64];

  const int t = int(sg) * 32 + int(lane); // 0..127
  const int r_loc = t >> 1;               // 0..63
  const int half_k = t & 1;               // 0..1
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const size_t nb = size_t(a.n >> 7u);
  const size_t w_head = size_t(h) * a.per_head + a.row_off;
  const uint s_blk = uint(col0) >> 7u;    // all 64 cols [col0..col0+63] share this single 128-scale!

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(64, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[2][16];
  int el_row[2][16];
  int el_col[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    acc_f[0][e] = 0.0f;
    acc_f[1][e] = 0.0f;
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      el_row[0][e] = tm + int(idx[1]);
      el_row[1][e] = tm + 16 + int(idx[1]);
    }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const device bfloat* x_row_p = X + size_t(ar_src) * a.stride + size_t(h) * a.k + half_k * 32;

  for (uint k0 = 0u; k0 < a.k; k0 += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Load X[r_loc, k0..k0+63] and scale by S[k0..k0+63, s_blk] BEFORE quantizing to int8!
    // Because W[k, col0..col0+63] all share S[k, s_blk], folding S[k, s_blk] into X makes W purely unscaled int8!
    float xv[32];
    float amax = 0.0f;
    const device bfloat* xp = x_row_p + k0;
    const device half* sp = S + (w_head + k0 + half_k * 32) * nb + s_blk;
    HINT_UNROLL
    for (int i = 0; i < 32; ++i) {
      const float v = float(xp[i]) * float(sp[size_t(i) * nb]);
      xv[i] = v;
      amax = metal::max(amax, metal::fabs(v));
    }
    const float g_amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    const float sc = (g_amax > 1e-12f) ? (g_amax / 127.0f) : 0.0f;
    const float inv_sc = (g_amax > 1e-12f) ? (127.0f / g_amax) : 0.0f;
    if (half_k == 0) tg_as[r_loc] = sc;
    threadgroup int8_t* ta = tg_a + r_loc * 64 + half_k * 32;
    HINT_UNROLL
    for (int i = 0; i < 32; ++i) {
      ta[i] = int8_t(metal::clamp(metal::rint(xv[i] * inv_sc), -127.0f, 127.0f));
    }
    // Load W[k0 + r_loc, col0 + half_k*32 .. +31] and transpose into tg_w[col_loc][k_loc]
    const device int8_t* wp = W + (w_head + k0 + r_loc) * a.n + col0 + half_k * 32;
    HINT_UNROLL
    for (int i = 0; i < 32; ++i) {
      tg_w[(half_k * 32 + i) * 64 + r_loc] = wp[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b_sl = b_ten.slice(0, tn);
    HINT_UNROLL
    for (int m = 0; m < 2; ++m) {
      if (tm + 16 * m >= live_rows) break;
      auto a_sl = a_ten.slice(0, tm + 16 * m);
      op_mul.run(a_sl, b_sl, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += tg_as[el_row[m][e]] * float(acc_i32[e]);
        }
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < 2; ++m) {
    if (tm + 16 * m >= live_rows) break;
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const int rr = el_row[m][e];
        const int cc = el_col[e];
        if (rr < live_rows) {
          Y[(size_t(row0 + rr) * a.heads + h) * a.n + (col0 + cc)] = bfloat(acc_f[m][e]);
        }
      }
    }
  }
}

// Prefill NAX unabsorb for intact unrotated INT8_G128 kv_b_proj (batched over heads!)
// Grid: (v_dim/64, ceil(M/64), heads), TG: (128, 1, 1)
[[kernel]] void glm_unabsorb_nax_int8_g128(
    const device int8_t* W [[buffer(0)]],
    const device half*   S [[buffer(1)]],
    const device bfloat* X [[buffer(2)]],
    device bfloat*       Y [[buffer(3)]],
    constant GlmKvInt8Args& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 64;
  const int row0 = int(tgid.y) * 64;
  const int h = int(tgid.z);
  const int live_rows = metal::min(64, int(a.rows) - row0);
  if (live_rows <= 0) return;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];

  const int t = int(sg) * 32 + int(lane);
  const int r_loc = t >> 1;
  const int half_k = t & 1;
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const int nb = int(a.k >> 7u);
  const size_t wrow = size_t(h) * a.per_head + a.row_off + col0 + r_loc;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc_i32 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc_i32.get_capacity();

  float acc_f[2][16];
  int el_row[2][16];
  int el_col[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    acc_f[0][e] = 0.0f;
    acc_f[1][e] = 0.0f;
    if (e < cap) {
      const auto idx = acc_i32.get_multidimensional_index(e);
      el_col[e] = tn + int(idx[0]);
      el_row[0][e] = tm + int(idx[1]);
      el_row[1][e] = tm + 16 + int(idx[1]);
    }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const device bfloat* xp_base = X + size_t(ar_src) * a.stride + size_t(h) * a.k + half_k * 64;
  const device int8_t* wp_base = W + wrow * a.k + half_k * 64;
  const device half*   ws_base = S + wrow * nb;
  threadgroup uint4*   tgw4 = (threadgroup uint4*)(tg_w + r_loc * 128 + half_k * 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_w = (const device uint4*)(wp_base + size_t(b) * 128);
    tgw4[0] = src_w[0]; tgw4[1] = src_w[1]; tgw4[2] = src_w[2]; tgw4[3] = src_w[3];
    if (half_k == 0) tg_ws[r_loc] = float(ws_base[b]);

    float xv[64];
    float amax = 0.0f;
    const device bfloat* xp = xp_base + size_t(b) * 128;
    HINT_UNROLL
    for (int i = 0; i < 64; ++i) {
      const float v = float(xp[i]);
      xv[i] = v;
      amax = metal::max(amax, metal::fabs(v));
    }
    const float g_amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    const float sc = (g_amax > 1e-12f) ? (g_amax / 127.0f) : 0.0f;
    const float inv_sc = (g_amax > 1e-12f) ? (127.0f / g_amax) : 0.0f;
    if (half_k == 0) tg_as[r_loc] = sc;
    threadgroup int8_t* ta = tg_a + r_loc * 128 + half_k * 64;
    HINT_UNROLL
    for (int i = 0; i < 64; ++i) {
      ta[i] = int8_t(metal::clamp(metal::rint(xv[i] * inv_sc), -127.0f, 127.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    HINT_UNROLL
    for (int m = 0; m < 2; ++m) {
      if (tm + 16 * m >= live_rows) break;
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) if (e < cap) acc_i32[e] = 0;
      auto a0 = a_ten.slice(0, tm + 16 * m);
      auto a1 = a_ten.slice(64, tm + 16 * m);
      op_acc.run(a0, b0, acc_i32);
      op_acc.run(a1, b1, acc_i32);
      HINT_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
          acc_f[m][e] += (tg_ws[el_col[e]] * tg_as[el_row[m][e]]) * float(acc_i32[e]);
        }
      }
    }
  }

  HINT_UNROLL
  for (int m = 0; m < 2; ++m) {
    if (tm + 16 * m >= live_rows) break;
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const int rr = el_row[m][e];
        const int cc = el_col[e];
        if (rr < live_rows) {
          Y[(size_t(row0 + rr) * a.heads + h) * a.n + (col0 + cc)] = bfloat(acc_f[m][e]);
        }
      }
    }
  }
}


// ============================================================================
// 8. SiOQ v0.9.0 Standardized Zero-Drain NAX Prefill & POP25 Kernels
//    - k_sioq_act_rot_h128_i8_tok  : FWHT-128 + per-token symmetric INT8
//    - k_sioq_act_rot_hwide_i8_tok : Wide-FWHT (rot_width <= 4096) + per-tok INT8
//    - k_sioq_hi8_prefill_row      : Zero-drain full-K NAX HI8_ROW dense GEMM
//    - k_sioq_moe_hi4_gather_glu_row_{32,64}     : Zero-drain NAX HI4_ROW_U4 MoE GU
//    - k_sioq_moe_hi4_gather_scatter_row_{32,64} : Zero-drain NAX HI4_ROW_U4 MoE Down
//    - k_sioq_pop25_decode         : POP25 (w=24, [-12..+12]) direct-INT8 decode
// ============================================================================

inline int8_t sioq_v09_pop25_eval_i8(ushort state16) {
  const uint m = ((uint(state16) * 0xCBAC1FEDu) + 0x9E3779B9u) >> 8u;
  return int8_t(int(popcount(m)) - 12);
}

struct SioqHwideArgs {
  uint rows;
  uint k;
  uint ldx;
  uint rot_width;
};

// Block-128 FWHT + per-token symmetric INT8 quantization (feeds zero-drain HI8_ROW / HI4_ROW_U4)
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[kernel]] void k_sioq_act_rot_h128_i8_tok(
    const device bfloat* X         [[buffer(0)]],
    const device int8_t* rot_signs [[buffer(1)]],
    device int8_t*       act_i8    [[buffer(2)]],
    device float*        act_scale [[buffer(3)]],
    constant HintFwhtArgs& a       [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  if (row >= a.rows) return;
  const uint nb = a.k >> 7u;
  const device bfloat* xp = X + size_t(row) * a.ldx;
  device int8_t* dst = act_i8 + size_t(row) * a.k;

  threadgroup float smMax[8];
  if (nb <= 8u) {
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float bmax = 0.0f;
    const uint k0 = (sg << 7u) + (lane << 2u);
    if (sg < nb) {
      HINT_UNROLL
      for (int i = 0; i < 4; ++i) v[i] = float(xp[k0 + i]) * float(rot_signs[k0 + i]);
      hint_fwht128_simd(v, lane);
      bmax = simd_max(metal::max(metal::max(metal::fabs(v[0]), metal::fabs(v[1])),
                                 metal::max(metal::fabs(v[2]), metal::fabs(v[3]))));
    }
    if (lane == 0u) smMax[sg] = bmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = (tid < 8u) ? smMax[tid] : 0.0f;
    amax = simd_max(amax);
    if (tid == 0u) {
      smMax[0] = amax;
      act_scale[row] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < nb) {
      const float gmax = smMax[0];
      const float inv_sc = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
      char4 q;
      q.x = int8_t(metal::clamp(metal::rint(v[0] * inv_sc), -127.0f, 127.0f));
      q.y = int8_t(metal::clamp(metal::rint(v[1] * inv_sc), -127.0f, 127.0f));
      q.z = int8_t(metal::clamp(metal::rint(v[2] * inv_sc), -127.0f, 127.0f));
      q.w = int8_t(metal::clamp(metal::rint(v[3] * inv_sc), -127.0f, 127.0f));
      *(device char4*)(dst + k0) = q;
    }
    return;
  }

  float local_max = 0.0f;
  for (uint blk = sg; blk < nb; blk += 8u) {
    const uint k0 = blk * 128u + lane * 4u;
    float v[4];
    HINT_UNROLL
    for (int i = 0; i < 4; ++i) v[i] = float(xp[k0 + i]) * float(rot_signs[k0 + i]);
    hint_fwht128_simd(v, lane);
    const float bmax = metal::max(metal::max(metal::fabs(v[0]), metal::fabs(v[1])),
                                  metal::max(metal::fabs(v[2]), metal::fabs(v[3])));
    local_max = metal::max(local_max, simd_max(bmax));
  }
  if (lane == 0u) smMax[sg] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = (tid < 8u) ? smMax[tid] : 0.0f;
  amax = simd_max(amax);
  if (tid == 0u) smMax[0] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = smMax[0];

  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  if (tid == 0u) act_scale[row] = sc;

  for (uint blk = sg; blk < nb; blk += 8u) {
    const uint k0 = blk * 128u + lane * 4u;
    float v[4];
    HINT_UNROLL
    for (int i = 0; i < 4; ++i) v[i] = float(xp[k0 + i]) * float(rot_signs[k0 + i]);
    hint_fwht128_simd(v, lane);
    char4 q;
    q.x = int8_t(metal::clamp(metal::rint(v[0] * inv_sc), -127.0f, 127.0f));
    q.y = int8_t(metal::clamp(metal::rint(v[1] * inv_sc), -127.0f, 127.0f));
    q.z = int8_t(metal::clamp(metal::rint(v[2] * inv_sc), -127.0f, 127.0f));
    q.w = int8_t(metal::clamp(metal::rint(v[3] * inv_sc), -127.0f, 127.0f));
    *(device char4*)(dst + k0) = q;
  }
}

// Fast hybrid simdgroup-register FWHT-128 + float4 bitwise-mask TG butterflies for Wide-FWHT (rw <= 4096).
// Leaves sm4[0..rw/4-1] scaled by 1/sqrt(128); caller multiplies by rsqrt(rw / 128) for exact 1/sqrt(rw).
inline void sioq_hwide_block_tg(
    const device bfloat* xp,
    const device int8_t* rot_signs,
    threadgroup float4*  sm4,
    uint base, uint rw, uint tid, uint sg, uint lane) {
  const uint n_sub128 = rw >> 7u;
  const uint w4       = rw >> 2u;
  const uint half_n4  = rw >> 3u;
  for (uint sb = sg; sb < n_sub128; sb += 8u) {
    const uint k_loc = (sb << 7u) + (lane << 2u);
    float v[4];
    HINT_UNROLL
    for (int i = 0; i < 4; ++i) v[i] = float(xp[base + k_loc + i]) * float(rot_signs[base + k_loc + i]);
    hint_fwht128_simd(v, lane);
    sm4[k_loc >> 2u] = float4(v[0], v[1], v[2], v[3]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h4 = 32u; h4 < w4; h4 <<= 1u) {
    const uint mask = h4 - 1u;
    for (uint idx = tid; idx < half_n4; idx += 256u) {
      const uint j4   = idx & mask;
      const uint i0_4 = ((idx & ~mask) << 1u) | j4;
      const float4 u = sm4[i0_4];
      const float4 v = sm4[i0_4 + h4];
      sm4[i0_4]      = u + v;
      sm4[i0_4 + h4] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Selective Wide-FWHT (rot_width <= 4096) -> FP32 rotated activations for decode (exact, 0 quant error)
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[kernel]] void k_sioq_act_rot_hwide_f32(
    const device bfloat* X         [[buffer(0)]],
    const device int8_t* rot_signs [[buffer(1)]],
    device float*        XROT      [[buffer(2)]],
    constant SioqHwideArgs& a      [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  if (row >= a.rows) return;
  const uint rw = a.rot_width;
  const uint w4 = rw >> 2u;
  const float inv_extra = rsqrt(float(rw >> 7u));
  const device bfloat* xp = X + size_t(row) * a.ldx;
  device float* dst = XROT + size_t(row) * a.k;

  threadgroup float4 sm4[1024];
  for (uint base = 0u; base < a.k; base += rw) {
    sioq_hwide_block_tg(xp, rot_signs, sm4, base, rw, tid, sg, lane);
    for (uint i4 = tid; i4 < w4; i4 += 256u) {
      *(device float4*)(dst + base + (i4 << 2u)) = sm4[i4] * inv_extra;
    }
    if (base + rw < a.k) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Selective Wide-FWHT (rot_width <= 4096) + per-token symmetric INT8 quantization (1-pass when k == rw!)
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[kernel]] void k_sioq_act_rot_hwide_i8_tok(
    const device bfloat* X         [[buffer(0)]],
    const device int8_t* rot_signs [[buffer(1)]],
    device int8_t*       act_i8    [[buffer(2)]],
    device float*        act_scale [[buffer(3)]],
    constant SioqHwideArgs& a      [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]) {
  const uint row = tgid.x;
  if (row >= a.rows) return;
  const uint rw = a.rot_width;
  const uint w4 = rw >> 2u;
  const float inv_extra = rsqrt(float(rw >> 7u));
  const device bfloat* xp = X + size_t(row) * a.ldx;
  device int8_t* dst = act_i8 + size_t(row) * a.k;

  threadgroup float4 sm4[1024];
  threadgroup float smMax[8];

  if (a.k == rw) {
    sioq_hwide_block_tg(xp, rot_signs, sm4, 0u, rw, tid, sg, lane);
    float local_max = 0.0f;
    for (uint i4 = tid; i4 < w4; i4 += 256u) {
      const float4 v = metal::fabs(sm4[i4]);
      local_max = metal::max(local_max, metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w)));
    }
    local_max = simd_max(local_max);
    if (lane == 0u) smMax[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = (tid < 8u) ? smMax[tid] : 0.0f;
    amax = simd_max(amax);
    if (tid == 0u) {
      smMax[0] = amax;
      act_scale[row] = (amax * inv_extra > 1e-12f) ? ((amax * inv_extra) / 127.0f) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = smMax[0];
    const float inv_sc = (gmax * inv_extra > 1e-12f) ? (127.0f / gmax) : 0.0f;
    for (uint i4 = tid; i4 < w4; i4 += 256u) {
      const float4 qf = metal::clamp(metal::rint(sm4[i4] * inv_sc), float4(-127.0f), float4(127.0f));
      *(device char4*)(dst + (i4 << 2u)) = char4(int8_t(int(qf.x)), int8_t(int(qf.y)), int8_t(int(qf.z)), int8_t(int(qf.w)));
    }
    return;
  }

  float local_max = 0.0f;
  for (uint base = 0u; base < a.k; base += rw) {
    sioq_hwide_block_tg(xp, rot_signs, sm4, base, rw, tid, sg, lane);
    for (uint i4 = tid; i4 < w4; i4 += 256u) {
      const float4 v = metal::fabs(sm4[i4]);
      local_max = metal::max(local_max, metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  local_max = simd_max(local_max);
  if (lane == 0u) smMax[sg] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = (tid < 8u) ? smMax[tid] : 0.0f;
  amax = simd_max(amax);
  if (tid == 0u) {
    smMax[0] = amax;
    act_scale[row] = (amax * inv_extra > 1e-12f) ? ((amax * inv_extra) / 127.0f) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gmax = smMax[0];
  const float inv_sc = (gmax * inv_extra > 1e-12f) ? (127.0f / gmax) : 0.0f;
  for (uint base = 0u; base < a.k; base += rw) {
    sioq_hwide_block_tg(xp, rot_signs, sm4, base, rw, tid, sg, lane);
    for (uint i4 = tid; i4 < w4; i4 += 256u) {
      const float4 qf = metal::clamp(metal::rint(sm4[i4] * inv_sc), float4(-127.0f), float4(127.0f));
      *(device char4*)(dst + base + (i4 << 2u)) = char4(int8_t(int(qf.x)), int8_t(int(qf.y)), int8_t(int(qf.z)), int8_t(int(qf.w)));
    }
    if (base + rw < a.k) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Zero-Drain Full-K NAX HI8_ROW Dense Prefill (ZERO K=128 accumulator drain!)
// Grid: (ceil(N/64) * ceil(rows/64), 1, 1), TG: (128, 1, 1)
[[kernel]] void k_sioq_hi8_prefill_row(
    const device int8_t* act_i8       [[buffer(0)]],
    const device float*  act_scale    [[buffer(1)]],
    const device int8_t* hi_codes     [[buffer(2)]],
    const device half*   hi_super_f16 [[buffer(3)]],
    device bfloat*       Y            [[buffer(4)]],
    constant HintMmArgs& a            [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  constexpr int GT_GROUP = 32;
  const int T = (a.rows + 63) / 64;
  const int NC = (a.n + 63) / 64;
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int gl = metal::min(GT_GROUP, NC - g * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int row0 = (rem / gl) * 64;
  const int col0 = (g * GT_GROUP + rem % gl) * 64;
  const int live_rows = metal::min(64, a.rows - row0);
  const int live_cols = metal::min(64, a.n - col0);
  if (live_rows <= 0 || live_cols <= 0) return;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];

  const int t = int(sg) * 32 + int(lane);
  const int r_loc = t >> 1;
  const int half_k = t & 1;
  const int tm = 32 * int(sg >> 1);
  const int tn = 32 * int(sg & 1);
  const int nb = a.k >> 7;

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc0 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto acc1 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc0.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) { acc0[e] = 0; acc1[e] = 0; }
  }

  const int ar_src = row0 + (r_loc < live_rows ? r_loc : 0);
  const int wr_src = col0 + (r_loc < live_cols ? r_loc : 0);
  const device int8_t* ap_base = act_i8 + size_t(ar_src) * a.k + half_k * 64;
  const device int8_t* wp_base = hi_codes + size_t(wr_src) * a.k + half_k * 64;
  threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 128 + half_k * 64);
  threadgroup uint4* tgw4 = (threadgroup uint4*)(tg_w + r_loc * 128 + half_k * 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
    const device uint4* src_w = (const device uint4*)(wp_base + size_t(b) * 128);
    tga4[0] = src_a[0]; tga4[1] = src_a[1]; tga4[2] = src_a[2]; tga4[3] = src_a[3];
    tgw4[0] = src_w[0]; tgw4[1] = src_w[1]; tgw4[2] = src_w[2]; tgw4[3] = src_w[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a00 = a_ten.slice(0, tm);
    auto a01 = a_ten.slice(64, tm);
    auto a10 = a_ten.slice(0, tm + 16);
    auto a11 = a_ten.slice(64, tm + 16);
    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    op_acc.run(a00, b0, acc0);
    op_acc.run(a01, b1, acc0);
    if (tm + 16 < live_rows) {
      op_acc.run(a10, b0, acc1);
      op_acc.run(a11, b1, acc1);
    }
  }

  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc0.get_multidimensional_index(e);
      const int cc = tn + int(idx[0]);
      const int r0 = tm + int(idx[1]);
      const int r1 = r0 + 16;
      if (cc < live_cols) {
        const float ws = float(hi_super_f16[col0 + cc]);
        if (r0 < live_rows) {
          Y[size_t(row0 + r0) * a.ldy + (col0 + cc)] = bfloat((float(acc0[e]) * act_scale[row0 + r0]) * ws);
        }
        if (r1 < live_rows) {
          Y[size_t(row0 + r1) * a.ldy + (col0 + cc)] = bfloat((float(acc1[e]) * act_scale[row0 + r1]) * ws);
        }
      }
    }
  }
}

// Zero-Drain Full-K NAX HI4_ROW_U4 / HSQ4 MoE Gate+Up+SwiGLU Prefill (BM=32 or 64; MODE 0=HI4, 1=HSQ4-G8, 2=HSQ4-G16)
template <int BM, int MODE = 0>
[[kernel]] void k_sioq_moe_hi4_gather_glu_row(
    const device int8_t*  act_i8    [[buffer(0)]],
    const device float*   act_scale [[buffer(1)]],
    const device uchar*   WG        [[buffer(2)]],
    const device half*    SG        [[buffer(3)]],
    const device uchar*   SUBG      [[buffer(4)]],
    const device uchar*   WU        [[buffer(5)]],
    const device half*    SU        [[buffer(6)]],
    const device uchar*   SUBU      [[buffer(7)]],
    device bfloat*        Y         [[buffer(8)]],
    const device int32_t* OFFS      [[buffer(9)]],
    const device int32_t* SRC       [[buffer(10)]],
    constant HintMmArgs&  a         [[buffer(11)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
  constexpr int SM = BM / 2;
  constexpr int TM = SM / 16;
  constexpr int GT_GROUP = 32;
  const int T = metal::min(a.rows, (a.rows + BM - 1) / BM + a.experts - 1);
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int ct = g * GT_GROUP + rem % GT_GROUP;
  const int rt = rem / GT_GROUP;
  const int c0 = ct * 32;
  if (c0 >= a.n) return;

  int expert, row0, live_rows;
  if (!hint_am_tile<BM>(OFFS, a.experts, a.rows, rt, lane, expert, row0, live_rows)) return;

  threadgroup int8_t tg_a[BM * 128];
  threadgroup int8_t tg_w[64 * 128];

  const int t = int(sg) * 32 + int(lane);
  const int w_loc = t >> 1;
  const int half_k = t & 1;
  const bool is_up_w = w_loc >= 32;
  const int col_in = w_loc & 31;
  const long wrow = long(expert) * a.n + c0 + col_in;
  const int nb = a.k >> 7;
  const int tm = SM * int(sg >> 1);
  const int tn = 32 * int(sg & 1);

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, BM));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc0 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto acc1 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc0.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) { acc0[e] = 0; acc1[e] = 0; }
  }

  const device uchar* wc_base = (is_up_w ? WU : WG) + wrow * (a.k >> 1) + half_k * 32;
  const device uchar* wa_base = (is_up_w ? SUBU : SUBG) + wrow * (a.k >> 5) + half_k * 2;

  const int a_r_loc = (BM == 32) ? (t >> 2) : (t >> 1);
  const int a_seg = (BM == 32) ? (t & 3) : (t & 1);
  const int a_src_idx = row0 + (a_r_loc < live_rows ? a_r_loc : 0);
  const int tok_idx = SRC[a_src_idx] / a.topk;
  const device int8_t* ap_base = act_i8 + size_t(tok_idx) * a.k + a_seg * (BM == 32 ? 32 : 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (MODE == 1) {
      hsq4_g8_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    } else if (MODE == 2) {
      hsq4_g16_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    } else {
      hint4_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    }

    if (BM == 32) {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 32);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1];
    } else {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 64);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a00 = a_ten.slice(0, tm);
    auto a01 = a_ten.slice(64, tm);
    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    op_acc.run(a00, b0, acc0);
    op_acc.run(a01, b1, acc0);
    if (TM > 1 && tm + 16 < live_rows) {
      auto a10 = a_ten.slice(0, tm + 16);
      auto a11 = a_ten.slice(64, tm + 16);
      op_acc.run(a10, b0, acc1);
      op_acc.run(a11, b1, acc1);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* tg_gate = (threadgroup float*)tg_w;
  const device half* super_ptr = ((sg & 1u) == 0u) ? (SG + long(expert) * a.n + c0) : (SU + long(expert) * a.n + c0);
  if ((sg & 1u) == 0u) {
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const auto idx = acc0.get_multidimensional_index(e);
        const int cc = int(idx[0]);
        const int r0 = tm + int(idx[1]);
        const float ws = float(super_ptr[cc]);
        if (r0 < live_rows) {
          const int t0 = SRC[row0 + r0] / a.topk;
          tg_gate[r0 * 32 + cc] = (float(acc0[e]) * act_scale[t0]) * ws;
        }
        if (TM > 1 && r0 + 16 < live_rows) {
          const int t1 = SRC[row0 + r0 + 16] / a.topk;
          tg_gate[(r0 + 16) * 32 + cc] = (float(acc1[e]) * act_scale[t1]) * ws;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((sg & 1u) == 1u) {
    HINT_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
      if (e < cap) {
        const auto idx = acc0.get_multidimensional_index(e);
        const int cc = int(idx[0]);
        const int r0 = tm + int(idx[1]);
        const float ws = float(super_ptr[cc]);
        if (c0 + cc < a.n) {
          if (r0 < live_rows) {
            const int t0 = SRC[row0 + r0] / a.topk;
            const float uv = (float(acc0[e]) * act_scale[t0]) * ws;
            Y[size_t(row0 + r0) * a.n + (c0 + cc)] = hint_swiglu_bf(tg_gate[r0 * 32 + cc], uv, a.lim);
          }
          if (TM > 1 && r0 + 16 < live_rows) {
            const int t1 = SRC[row0 + r0 + 16] / a.topk;
            const float uv = (float(acc1[e]) * act_scale[t1]) * ws;
            Y[size_t(row0 + r0 + 16) * a.n + (c0 + cc)] = hint_swiglu_bf(tg_gate[(r0 + 16) * 32 + cc], uv, a.lim);
          }
        }
      }
    }
  }
}

template [[host_name("k_sioq_moe_hi4_gather_glu_row_32")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_glu_row<32, 0>) k_sioq_moe_hi4_gather_glu_row<32, 0>;
template [[host_name("k_sioq_moe_hi4_gather_glu_row_64")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_glu_row<64, 0>) k_sioq_moe_hi4_gather_glu_row<64, 0>;
template [[host_name("k_sioq_moe_hsq4_g8_gather_glu_row_32")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_glu_row<32, 1>) k_sioq_moe_hi4_gather_glu_row<32, 1>;
template [[host_name("k_sioq_moe_hsq4_g8_gather_glu_row_64")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_glu_row<64, 1>) k_sioq_moe_hi4_gather_glu_row<64, 1>;
template [[host_name("k_sioq_moe_hsq4_g16_gather_glu_row_32")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_glu_row<32, 2>) k_sioq_moe_hi4_gather_glu_row<32, 2>;
template [[host_name("k_sioq_moe_hsq4_g16_gather_glu_row_64")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_glu_row<64, 2>) k_sioq_moe_hi4_gather_glu_row<64, 2>;

// Zero-Drain Full-K NAX HI4_ROW_U4 / HSQ4 MoE Down+Scatter Prefill (BM=32 or 64; MODE 0=HI4, 1=HSQ4-G8, 2=HSQ4-G16)
template <int BM, int MODE = 0>
[[kernel]] void k_sioq_moe_hi4_gather_scatter_row(
    const device int8_t*  act_i8    [[buffer(0)]],
    const device float*   act_scale [[buffer(1)]],
    const device uchar*   W         [[buffer(2)]],
    const device half*    S         [[buffer(3)]],
    const device uchar*   SUB       [[buffer(4)]],
    device bfloat*        Y         [[buffer(5)]],
    const device int32_t* OFFS      [[buffer(6)]],
    const device int32_t* DST       [[buffer(7)]],
    constant HintMmArgs&  a         [[buffer(8)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
  constexpr int SM = BM / 2;
  constexpr int TM = SM / 16;
  constexpr int GT_GROUP = 32;
  const int T = metal::min(a.rows, (a.rows + BM - 1) / BM + a.experts - 1);
  const int L = int(tgid.x);
  const int g = L / (T * GT_GROUP);
  const int rem = L - g * T * GT_GROUP;
  const int ct = g * GT_GROUP + rem % GT_GROUP;
  const int rt = rem / GT_GROUP;
  const int c0 = ct * 64;
  if (c0 >= a.n) return;

  int expert, row0, live_rows;
  if (!hint_am_tile<BM>(OFFS, a.experts, a.rows, rt, lane, expert, row0, live_rows)) return;

  threadgroup int8_t tg_a[BM * 128];
  threadgroup int8_t tg_w[64 * 128];

  const int t = int(sg) * 32 + int(lane);
  const int w_loc = t >> 1;
  const int half_k = t & 1;
  const long wrow = long(expert) * a.n + c0 + w_loc;
  const int nb = a.k >> 7;
  const int tm = SM * int(sg >> 1);
  const int tn = 32 * int(sg & 1);

  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, BM));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a_init = a_ten.slice(0, 0);
  auto b_init = b_ten.slice(0, 0);
  auto acc0 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  auto acc1 = op_acc.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_init)>,
      metal::remove_addrspace_t<decltype(b_init)>, int32_t>();
  const uint cap = acc0.get_capacity();
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) { acc0[e] = 0; acc1[e] = 0; }
  }

  const device uchar* wc_base = W + wrow * (a.k >> 1) + half_k * 32;
  const device uchar* wa_base = SUB + wrow * (a.k >> 5) + half_k * 2;

  const int a_r_loc = (BM == 32) ? (t >> 2) : (t >> 1);
  const int a_seg = (BM == 32) ? (t & 3) : (t & 1);
  const int a_src = row0 + (a_r_loc < live_rows ? a_r_loc : 0);
  const device int8_t* ap_base = act_i8 + size_t(a_src) * a.k + a_seg * (BM == 32 ? 32 : 64);

  for (int b = 0; b < nb; ++b) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (MODE == 1) {
      hsq4_g8_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    } else if (MODE == 2) {
      hsq4_g16_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    } else {
      hint4_unpack64_to_i8(wc_base + size_t(b) * 64, wa_base + size_t(b) * 4, tg_w + w_loc * 128 + half_k * 64);
    }

    if (BM == 32) {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 32);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1];
    } else {
      const device uint4* src_a = (const device uint4*)(ap_base + size_t(b) * 128);
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + a_r_loc * 128 + a_seg * 64);
      dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a00 = a_ten.slice(0, tm);
    auto a01 = a_ten.slice(64, tm);
    auto b0 = b_ten.slice(0, tn);
    auto b1 = b_ten.slice(64, tn);
    op_acc.run(a00, b0, acc0);
    op_acc.run(a01, b1, acc0);
    if (TM > 1 && tm + 16 < live_rows) {
      auto a10 = a_ten.slice(0, tm + 16);
      auto a11 = a_ten.slice(64, tm + 16);
      op_acc.run(a10, b0, acc1);
      op_acc.run(a11, b1, acc1);
    }
  }

  const device half* super_ptr = S + long(expert) * a.n + c0;
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const auto idx = acc0.get_multidimensional_index(e);
      const int cc = tn + int(idx[0]);
      const int r0 = tm + int(idx[1]);
      if (c0 + cc < a.n) {
        const float ws = float(super_ptr[cc]);
        if (r0 < live_rows) {
          const int drow = DST[row0 + r0];
          Y[size_t(drow) * a.ldy + (c0 + cc)] = bfloat((float(acc0[e]) * act_scale[row0 + r0]) * ws);
        }
        if (TM > 1 && r0 + 16 < live_rows) {
          const int drow = DST[row0 + r0 + 16];
          Y[size_t(drow) * a.ldy + (c0 + cc)] = bfloat((float(acc1[e]) * act_scale[row0 + r0 + 16]) * ws);
        }
      }
    }
  }
}

template [[host_name("k_sioq_moe_hi4_gather_scatter_row_32")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_scatter_row<32, 0>) k_sioq_moe_hi4_gather_scatter_row<32, 0>;
template [[host_name("k_sioq_moe_hi4_gather_scatter_row_64")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_scatter_row<64, 0>) k_sioq_moe_hi4_gather_scatter_row<64, 0>;
template [[host_name("k_sioq_moe_hsq4_g8_gather_scatter_row_32")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_scatter_row<32, 1>) k_sioq_moe_hi4_gather_scatter_row<32, 1>;
template [[host_name("k_sioq_moe_hsq4_g8_gather_scatter_row_64")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_scatter_row<64, 1>) k_sioq_moe_hi4_gather_scatter_row<64, 1>;
template [[host_name("k_sioq_moe_hsq4_g16_gather_scatter_row_32")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_scatter_row<32, 2>) k_sioq_moe_hi4_gather_scatter_row<32, 2>;
template [[host_name("k_sioq_moe_hsq4_g16_gather_scatter_row_64")]] [[kernel]] decltype(k_sioq_moe_hi4_gather_scatter_row<64, 2>) k_sioq_moe_hi4_gather_scatter_row<64, 2>;

// Direct-INT8 POP25 (w=24, [-12..+12]) decode matvec (2.0 bpw closed ring128)
// Grid: (ceil(N/4), 1, 1), TG: (32, 4, 1)
[[kernel]] void k_sioq_pop25_decode(
    const device int8_t* act_i8       [[buffer(0)]],
    const device float*  act_scale    [[buffer(1)]],
    const device uint*   w_codes      [[buffer(2)]],
    const device half*   hi_super_f16 [[buffer(3)]],
    device bfloat*       Y            [[buffer(4)]],
    constant HintMmArgs& a            [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
  const int col = int(tgid.x) * 4 + int(sg);
  if (col >= a.n) return;
  const int nb = a.k >> 7;
  const device uint* wrow = w_codes + size_t(col) * size_t(nb) * 8u;
  int32_t acc = 0;
  for (int b = int(lane); b < nb; b += 32) {
    const device uint* bw = wrow + size_t(b) * 8u;
    const device int8_t* ap = act_i8 + size_t(b) * 128u;
    uint state = bw[7] >> 16u;
    for (int w = 0; w < 8; ++w) {
      uint word = bw[w];
      HINT_UNROLL
      for (int i = 0; i < 16; ++i) {
        state = ((state << 2u) | (word & 3u)) & 0xFFFFu;
        word >>= 2u;
        acc += int32_t(ap[w * 16 + i]) * int32_t(sioq_v09_pop25_eval_i8(ushort(state)));
      }
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    Y[col] = bfloat((float(acc) * act_scale[0]) * float(hi_super_f16[col]));
  }
}

// ============================================================================
// SiOQ v0.9.2 DynaMoE Single-Pass Dual-Format (HI4 Cold + HI8 Hot) Metal Decode
// ============================================================================
// Eliminates two-pass dispatch tax (+54.3% faster than two-pass in Gate 0 A5-Metal!).
// Entire threadgroup handles one unique routed expert `eid = UIDS[z]` -> ZERO SIMD divergence!
// Reads from a fixed wired `MTLBuffer` Hot Pool (`HWG/HSG/HWU/HSU/HWD/HSD`, +0 B OS wired creep!).
// Unpack 16 nested +2b refinement codes (4 weights/byte = 1 uint32) into even/odd float4 deltas in {-0.375,-0.125,+0.125,+0.375}.
static inline void hint4_plus2b_add16_eo(uint r32, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3) {
  w0 += (float4(float(r32 & 3u), float((r32 >> 4u) & 3u), float((r32 >> 8u) & 3u), float((r32 >> 12u) & 3u)) - 1.5f) * 0.25f;
  w1 += (float4(float((r32 >> 2u) & 3u), float((r32 >> 6u) & 3u), float((r32 >> 10u) & 3u), float((r32 >> 14u) & 3u)) - 1.5f) * 0.25f;
  w2 += (float4(float((r32 >> 16u) & 3u), float((r32 >> 20u) & 3u), float((r32 >> 24u) & 3u), float((r32 >> 28u) & 3u)) - 1.5f) * 0.25f;
  w3 += (float4(float((r32 >> 18u) & 3u), float((r32 >> 22u) & 3u), float((r32 >> 26u) & 3u), float((r32 >> 30u) & 3u)) - 1.5f) * 0.25f;
}

// SiOQ v0.9.6 2-bit Lloyd-Max Gaussian residual LUT for HSQ4-Gauss-G16 -> 6.25 bpw (+9.0 dB SQNR)
constant float SIOQ_LM2_LUT[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };

static inline float hsq4_plus2b_dot16_eo(uint r32, float4 xe0, float4 xo0, float4 xe1, float4 xo1) {
  const float4 r0 = float4(SIOQ_LM2_LUT[r32 & 3u], SIOQ_LM2_LUT[(r32 >> 4u) & 3u],
                           SIOQ_LM2_LUT[(r32 >> 8u) & 3u], SIOQ_LM2_LUT[(r32 >> 12u) & 3u]);
  const float4 r1 = float4(SIOQ_LM2_LUT[(r32 >> 2u) & 3u], SIOQ_LM2_LUT[(r32 >> 6u) & 3u],
                           SIOQ_LM2_LUT[(r32 >> 10u) & 3u], SIOQ_LM2_LUT[(r32 >> 14u) & 3u]);
  const float4 r2 = float4(SIOQ_LM2_LUT[(r32 >> 16u) & 3u], SIOQ_LM2_LUT[(r32 >> 20u) & 3u],
                           SIOQ_LM2_LUT[(r32 >> 24u) & 3u], SIOQ_LM2_LUT[(r32 >> 28u) & 3u]);
  const float4 r3 = float4(SIOQ_LM2_LUT[(r32 >> 18u) & 3u], SIOQ_LM2_LUT[(r32 >> 22u) & 3u],
                           SIOQ_LM2_LUT[(r32 >> 26u) & 3u], SIOQ_LM2_LUT[(r32 >> 30u) & 3u]);
  return dot(xe0, r0) + dot(xo0, r1) + dot(xe1, r2) + dot(xo1, r3);
}

[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void glm_hint4_dynamoe_glu_decode_2c(
    const device float*   XROT    [[buffer(0)]],
    const device uchar*   WG      [[buffer(1)]],
    const device half*    SG      [[buffer(2)]],
    const device uchar*   AG      [[buffer(3)]],
    const device uchar*   WU      [[buffer(4)]],
    const device half*    SU      [[buffer(5)]],
    const device uchar*   AU      [[buffer(6)]],
    const device int32_t* UIDS    [[buffer(7)]],
    const device int32_t* UMEM    [[buffer(8)]],
    const device int32_t* UCOUNT  [[buffer(9)]],
    device bfloat*        ACT     [[buffer(10)]],
    const device int8_t*  SWG     [[buffer(11)]],
    const device half*    SSG     [[buffer(12)]],
    const device int8_t*  SWU     [[buffer(13)]],
    const device half*    SSU     [[buffer(14)]],
    device bfloat*        ACTS    [[buffer(15)]],
    constant HintDecArgs& a       [[buffer(16)]],
    const device int32_t* HOT_MAP [[buffer(17)]],
    const device int8_t*  HWG     [[buffer(18)]],
    const device half*    HSG     [[buffer(19)]],
    const device int8_t*  HWU     [[buffer(20)]],
    const device half*    HSU     [[buffer(21)]],
    device atomic_uint*   HIST    [[buffer(22)]],
    device atomic_uint*   HIT_TOT [[buffer(23)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 2;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1 < a.n);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;
  const bool routed_row = (a.row_scale & 1) != 0;
  const bool shared_row = (a.row_scale & 2) != 0;
  const bool hot_row    = (a.row_scale & 4) != 0;
  const bool hot_plus2b = (a.row_scale & 8) != 0;
  const int  hsq4_mode  = (a.row_scale >> 4) & 3;

  if (z == slots) {
    const int r = int(sg);
    if (r >= a.rows) return;
    const uint s_sub4 = lane >> 3u;
    const int ss_stride = shared_row ? 1 : nb;
    float ag0v = 0.0f, au0v = 0.0f, ag1v = 0.0f, au1v = 0.0f;
    const device float*  xr  = XROT + size_t(r) * a.k;
    const device int8_t* wg0 = SWG + size_t(col0) * a.k;
    const device half*   sg0 = SSG + size_t(col0) * ss_stride;
    const device int8_t* wu0 = SWU + size_t(col0) * a.k;
    const device half*   su0 = SSU + size_t(col0) * ss_stride;
    const float r_sg0 = shared_row ? float(sg0[0]) : 0.0f;
    const float r_su0 = shared_row ? float(su0[0]) : 0.0f;
    const float r_sg1 = (shared_row && has1) ? float(sg0[1]) : 0.0f;
    const float r_su1 = (shared_row && has1) ? float(su0[1]) : 0.0f;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const uint4 rg0 = *(const device uint4*)(wg0 + kx);
      ag0v = metal::fma(shared_row ? r_sg0 : float(sg0[b]),
                        dot(x0, float4(as_type<char4>(rg0.x))) + dot(x1, float4(as_type<char4>(rg0.y))) +
                        dot(x2, float4(as_type<char4>(rg0.z))) + dot(x3, float4(as_type<char4>(rg0.w))), ag0v);
      const uint4 ru0 = *(const device uint4*)(wu0 + kx);
      au0v = metal::fma(shared_row ? r_su0 : float(su0[b]),
                        dot(x0, float4(as_type<char4>(ru0.x))) + dot(x1, float4(as_type<char4>(ru0.y))) +
                        dot(x2, float4(as_type<char4>(ru0.z))) + dot(x3, float4(as_type<char4>(ru0.w))), au0v);
      if (has1) {
        const uint4 rg1 = *(const device uint4*)(wg0 + a.k + kx);
        ag1v = metal::fma(shared_row ? r_sg1 : float(sg0[nb + b]),
                          dot(x0, float4(as_type<char4>(rg1.x))) + dot(x1, float4(as_type<char4>(rg1.y))) +
                          dot(x2, float4(as_type<char4>(rg1.z))) + dot(x3, float4(as_type<char4>(rg1.w))), ag1v);
        const uint4 ru1 = *(const device uint4*)(wu0 + a.k + kx);
        au1v = metal::fma(shared_row ? r_su1 : float(su0[nb + b]),
                          dot(x0, float4(as_type<char4>(ru1.x))) + dot(x1, float4(as_type<char4>(ru1.y))) +
                          dot(x2, float4(as_type<char4>(ru1.z))) + dot(x3, float4(as_type<char4>(ru1.w))), au1v);
      }
    }
    const float gv0 = simd_sum(ag0v), uv0 = simd_sum(au0v);
    if (lane == 0u) ACTS[size_t(r) * a.n + col0] = hint_swiglu_bf(gv0, uv0, a.lim);
    if (has1) {
      const float gv1 = simd_sum(ag1v), uv1 = simd_sum(au1v);
      if (lane == 0u) ACTS[size_t(r) * a.n + col0 + 1] = hint_swiglu_bf(gv1, uv1, a.lim);
    }
    return;
  }

  const int u_tot = (a.rows == 1) ? a.topk : UCOUNT[0];
  if (z >= u_tot) return;
  const int pick = (a.rows == 1) ? z : UMEM[z * HINT_MAX_ROWS + int(sg)];
  if (pick < 0) return;
  const int x_row = (a.rows == 1) ? 0 : (pick / a.topk);
  const int eid = UIDS[z];
  const int hslot = HOT_MAP[eid];

  if (tgid.x == 0u && lane == 0u) {
    atomic_fetch_add_explicit(&HIST[eid], 1u, memory_order_relaxed);
    if (hslot >= 0) atomic_fetch_add_explicit(&HIT_TOT[0], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&HIT_TOT[1], 1u, memory_order_relaxed);
  }

  const device float* xr = XROT + size_t(x_row) * a.k;
  float ag0v = 0.0f, au0v = 0.0f, ag1v = 0.0f, au1v = 0.0f;

  if (hslot >= 0 && !hot_plus2b) {
    // Hot HI8 path from fixed wired MTLBuffer pool (ZERO divergence, XROT reused!)
    const uint s_sub4 = lane >> 3u;
    const int hs_stride = hot_row ? 1 : nb;
    const long hrow = long(hslot) * a.n + col0;
    const device int8_t* wg0 = HWG + hrow * a.k;
    const device half*   sg0 = HSG + hrow * hs_stride;
    const device int8_t* wu0 = HWU + hrow * a.k;
    const device half*   su0 = HSU + hrow * hs_stride;
    const float r_sg0 = hot_row ? float(sg0[0]) : 0.0f;
    const float r_su0 = hot_row ? float(su0[0]) : 0.0f;
    const float r_sg1 = (hot_row && has1) ? float(sg0[1]) : 0.0f;
    const float r_su1 = (hot_row && has1) ? float(su0[1]) : 0.0f;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const uint4 rg0 = *(const device uint4*)(wg0 + kx);
      ag0v = metal::fma(hot_row ? r_sg0 : float(sg0[b]),
                        dot(x0, float4(as_type<char4>(rg0.x))) + dot(x1, float4(as_type<char4>(rg0.y))) +
                        dot(x2, float4(as_type<char4>(rg0.z))) + dot(x3, float4(as_type<char4>(rg0.w))), ag0v);
      const uint4 ru0 = *(const device uint4*)(wu0 + kx);
      au0v = metal::fma(hot_row ? r_su0 : float(su0[b]),
                        dot(x0, float4(as_type<char4>(ru0.x))) + dot(x1, float4(as_type<char4>(ru0.y))) +
                        dot(x2, float4(as_type<char4>(ru0.z))) + dot(x3, float4(as_type<char4>(ru0.w))), au0v);
      if (has1) {
        const uint4 rg1 = *(const device uint4*)(wg0 + a.k + kx);
        ag1v = metal::fma(hot_row ? r_sg1 : float(sg0[nb + b]),
                          dot(x0, float4(as_type<char4>(rg1.x))) + dot(x1, float4(as_type<char4>(rg1.y))) +
                          dot(x2, float4(as_type<char4>(rg1.z))) + dot(x3, float4(as_type<char4>(rg1.w))), ag1v);
        const uint4 ru1 = *(const device uint4*)(wu0 + a.k + kx);
        au1v = metal::fma(hot_row ? r_su1 : float(su0[nb + b]),
                          dot(x0, float4(as_type<char4>(ru1.x))) + dot(x1, float4(as_type<char4>(ru1.y))) +
                          dot(x2, float4(as_type<char4>(ru1.z))) + dot(x3, float4(as_type<char4>(ru1.w))), au1v);
      }
    }
  } else {
    // Cold HI4 path OR Hot +2b Nested HI4->HI6 refinement path (4x smaller pool, 1.5x bandwidth!)
    const long wrow = long(eid) * a.n + col0;
    const int rs_stride = routed_row ? 1 : nb;
    const device uchar* wg0 = WG + wrow * (a.k >> 1);
    const device half*  sg0 = SG + wrow * rs_stride;
    const device uchar* ag0 = AG + wrow * (a.k >> 5);
    const device uchar* wu0 = WU + wrow * (a.k >> 1);
    const device half*  su0 = SU + wrow * rs_stride;
    const device uchar* au0 = AU + wrow * (a.k >> 5);
    const bool use_p2b = (hslot >= 0 && hot_plus2b);
    const bool use_hsq4_p2b = (use_p2b && hsq4_mode != 0);
    const long hrow = use_p2b ? (long(hslot) * a.n + col0) : 0;
    const device uchar* rg_ref = use_p2b ? (((const device uchar*)HWG) + hrow * (a.k >> 2)) : nullptr;
    const device uchar* ru_ref = use_p2b ? (((const device uchar*)HWU) + hrow * (a.k >> 2)) : nullptr;
    const float rsg0 = use_hsq4_p2b ? float(HSG[hrow]) : 0.0f;
    const float rsu0 = use_hsq4_p2b ? float(HSU[hrow]) : 0.0f;
    const float rsg1 = (use_hsq4_p2b && has1) ? float(HSG[hrow + 1]) : 0.0f;
    const float rsu1 = (use_hsq4_p2b && has1) ? float(HSU[hrow + 1]) : 0.0f;
    float rg0_acc = 0.0f, ru0_acc = 0.0f, rg1_acc = 0.0f, ru1_acc = 0.0f;
    const size_t k_half = size_t(a.k >> 1), k_qtr = size_t(a.k >> 2), k_aux = size_t(a.k >> 5);
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z);
      const float4 xo0 = float4(x0.y, x0.w, x1.y, x1.w);
      const float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z);
      const float4 xo1 = float4(x2.y, x2.w, x3.y, x3.w);
      const size_t w_off = size_t(k0 >> 1), s_off = routed_row ? 0 : size_t(k0 >> 7), a_off = size_t(k0 >> 5);
      const size_t r_off = size_t(kx >> 2);
      float4 w0, w1, w2, w3;
      float eff = (hsq4_mode == 1) ? hsq4_g8_unpack16_eo(wg0 + w_off, sg0 + s_off, ag0 + a_off, lane, w0, w1, w2, w3)
                : (hsq4_mode == 2) ? hsq4_g16_unpack16_eo(wg0 + w_off, sg0 + s_off, ag0 + a_off, lane, w0, w1, w2, w3)
                : hint4_unpack16_eo(wg0 + w_off, sg0 + s_off, ag0 + a_off, lane, routed_row, w0, w1, w2, w3);
      if (use_hsq4_p2b) rg0_acc += hsq4_plus2b_dot16_eo(*(const device uint*)(rg_ref + r_off), xe0, xo0, xe1, xo1);
      else if (use_p2b) hint4_plus2b_add16_eo(*(const device uint*)(rg_ref + r_off), w0, w1, w2, w3);
      ag0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), ag0v);
      eff = (hsq4_mode == 1) ? hsq4_g8_unpack16_eo(wu0 + w_off, su0 + s_off, au0 + a_off, lane, w0, w1, w2, w3)
          : (hsq4_mode == 2) ? hsq4_g16_unpack16_eo(wu0 + w_off, su0 + s_off, au0 + a_off, lane, w0, w1, w2, w3)
          : hint4_unpack16_eo(wu0 + w_off, su0 + s_off, au0 + a_off, lane, routed_row, w0, w1, w2, w3);
      if (use_hsq4_p2b) ru0_acc += hsq4_plus2b_dot16_eo(*(const device uint*)(ru_ref + r_off), xe0, xo0, xe1, xo1);
      else if (use_p2b) hint4_plus2b_add16_eo(*(const device uint*)(ru_ref + r_off), w0, w1, w2, w3);
      au0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), au0v);
      if (has1) {
        eff = (hsq4_mode == 1) ? hsq4_g8_unpack16_eo(wg0 + k_half + w_off, sg0 + rs_stride + s_off, ag0 + k_aux + a_off, lane, w0, w1, w2, w3)
            : (hsq4_mode == 2) ? hsq4_g16_unpack16_eo(wg0 + k_half + w_off, sg0 + rs_stride + s_off, ag0 + k_aux + a_off, lane, w0, w1, w2, w3)
            : hint4_unpack16_eo(wg0 + k_half + w_off, sg0 + rs_stride + s_off, ag0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
        if (use_hsq4_p2b) rg1_acc += hsq4_plus2b_dot16_eo(*(const device uint*)(rg_ref + k_qtr + r_off), xe0, xo0, xe1, xo1);
        else if (use_p2b) hint4_plus2b_add16_eo(*(const device uint*)(rg_ref + k_qtr + r_off), w0, w1, w2, w3);
        ag1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), ag1v);
        eff = (hsq4_mode == 1) ? hsq4_g8_unpack16_eo(wu0 + k_half + w_off, su0 + rs_stride + s_off, au0 + k_aux + a_off, lane, w0, w1, w2, w3)
            : (hsq4_mode == 2) ? hsq4_g16_unpack16_eo(wu0 + k_half + w_off, su0 + rs_stride + s_off, au0 + k_aux + a_off, lane, w0, w1, w2, w3)
            : hint4_unpack16_eo(wu0 + k_half + w_off, su0 + rs_stride + s_off, au0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
        if (use_hsq4_p2b) ru1_acc += hsq4_plus2b_dot16_eo(*(const device uint*)(ru_ref + k_qtr + r_off), xe0, xo0, xe1, xo1);
        else if (use_p2b) hint4_plus2b_add16_eo(*(const device uint*)(ru_ref + k_qtr + r_off), w0, w1, w2, w3);
        au1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), au1v);
      }
    }
    if (use_hsq4_p2b) {
      ag0v = metal::fma(rsg0, rg0_acc, ag0v);
      au0v = metal::fma(rsu0, ru0_acc, au0v);
      if (has1) {
        ag1v = metal::fma(rsg1, rg1_acc, ag1v);
        au1v = metal::fma(rsu1, ru1_acc, au1v);
      }
    }
  }

  const float gv0 = simd_sum(ag0v), uv0 = simd_sum(au0v);
  if (lane == 0u) ACT[size_t(pick) * a.n + col0] = hint_swiglu_bf(gv0, uv0, a.lim);
  if (has1) {
    const float gv1 = simd_sum(ag1v), uv1 = simd_sum(au1v);
    if (lane == 0u) ACT[size_t(pick) * a.n + col0 + 1] = hint_swiglu_bf(gv1, uv1, a.lim);
  }
}

[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void glm_hint4_dynamoe_down_decode_2c(
    const device float*   XROT    [[buffer(0)]],
    const device uchar*   WD      [[buffer(1)]],
    const device half*    SD      [[buffer(2)]],
    const device uchar*   AD      [[buffer(3)]],
    const device int32_t* UIDS    [[buffer(4)]],
    const device int32_t* UMEM    [[buffer(5)]],
    const device int32_t* UCOUNT  [[buffer(6)]],
    device bfloat*        YE      [[buffer(7)]],
    const device float*   XROT_S  [[buffer(8)]],
    const device int8_t*  SWD     [[buffer(9)]],
    const device half*    SSD     [[buffer(10)]],
    device bfloat*        YS      [[buffer(11)]],
    constant HintDecArgs& a       [[buffer(12)]],
    const device int32_t* HOT_MAP [[buffer(13)]],
    const device int8_t*  HWD     [[buffer(14)]],
    const device half*    HSD     [[buffer(15)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 2;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1 < a.n);
  const int slots = a.rows * a.topk;
  const int z = int(tgid.y);
  const int nb = a.k >> 7;
  const bool routed_row = (a.row_scale & 1) != 0;
  const bool shared_row = (a.row_scale & 2) != 0;
  const bool hot_row    = (a.row_scale & 4) != 0;
  const bool hot_plus2b = (a.row_scale & 8) != 0;
  const int  hsq4_mode  = (a.row_scale >> 4) & 3;

  if (z == slots) {
    const int r = int(sg);
    if (r >= a.rows) return;
    const uint s_sub4 = lane >> 3u;
    const int ss_stride = shared_row ? 1 : nb;
    float a0v = 0.0f, a1v = 0.0f;
    const device float*  xr = XROT_S + size_t(r) * a.k;
    const device int8_t* w0 = SWD + size_t(col0) * a.k;
    const device half*   s0 = SSD + size_t(col0) * ss_stride;
    const float r_s0 = shared_row ? float(s0[0]) : 0.0f;
    const float r_s1 = (shared_row && has1) ? float(s0[1]) : 0.0f;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const uint4 r0 = *(const device uint4*)(w0 + kx);
      a0v = metal::fma(shared_row ? r_s0 : float(s0[b]),
                       dot(x0, float4(as_type<char4>(r0.x))) + dot(x1, float4(as_type<char4>(r0.y))) +
                       dot(x2, float4(as_type<char4>(r0.z))) + dot(x3, float4(as_type<char4>(r0.w))), a0v);
      if (has1) {
        const uint4 r1 = *(const device uint4*)(w0 + a.k + kx);
        a1v = metal::fma(shared_row ? r_s1 : float(s0[nb + b]),
                         dot(x0, float4(as_type<char4>(r1.x))) + dot(x1, float4(as_type<char4>(r1.y))) +
                         dot(x2, float4(as_type<char4>(r1.z))) + dot(x3, float4(as_type<char4>(r1.w))), a1v);
      }
    }
    const float v0 = simd_sum(a0v);
    if (lane == 0u) YS[size_t(r) * a.n + col0] = bfloat(v0);
    if (has1) {
      const float v1 = simd_sum(a1v);
      if (lane == 0u) YS[size_t(r) * a.n + col0 + 1] = bfloat(v1);
    }
    return;
  }

  const int u_tot = (a.rows == 1) ? a.topk : UCOUNT[0];
  if (z >= u_tot) return;
  const int pick = (a.rows == 1) ? z : UMEM[z * HINT_MAX_ROWS + int(sg)];
  if (pick < 0) return;
  const int eid = UIDS[z];
  const int hslot = HOT_MAP[eid];
  const device float* xr = XROT + size_t(pick) * a.k;
  float a0v = 0.0f, a1v = 0.0f;

  if (hslot >= 0 && !hot_plus2b) {
    const uint s_sub4 = lane >> 3u;
    const int hs_stride = hot_row ? 1 : nb;
    const long hrow = long(hslot) * a.n + col0;
    const device int8_t* w0 = HWD + hrow * a.k;
    const device half*   s0 = HSD + hrow * hs_stride;
    const float r_s0 = hot_row ? float(s0[0]) : 0.0f;
    const float r_s1 = (hot_row && has1) ? float(s0[1]) : 0.0f;
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint b = uint(k0 >> 7) + s_sub4;
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const uint4 r0 = *(const device uint4*)(w0 + kx);
      a0v = metal::fma(hot_row ? r_s0 : float(s0[b]),
                       dot(x0, float4(as_type<char4>(r0.x))) + dot(x1, float4(as_type<char4>(r0.y))) +
                       dot(x2, float4(as_type<char4>(r0.z))) + dot(x3, float4(as_type<char4>(r0.w))), a0v);
      if (has1) {
        const uint4 r1 = *(const device uint4*)(w0 + a.k + kx);
        a1v = metal::fma(hot_row ? r_s1 : float(s0[nb + b]),
                         dot(x0, float4(as_type<char4>(r1.x))) + dot(x1, float4(as_type<char4>(r1.y))) +
                         dot(x2, float4(as_type<char4>(r1.z))) + dot(x3, float4(as_type<char4>(r1.w))), a1v);
      }
    }
  } else {
    const long wrow = long(eid) * a.n + col0;
    const int rs_stride = routed_row ? 1 : nb;
    const device uchar* wd0 = WD + wrow * (a.k >> 1);
    const device half*  sd0 = SD + wrow * rs_stride;
    const device uchar* ad0 = AD + wrow * (a.k >> 5);
    const bool use_p2b = (hslot >= 0 && hot_plus2b);
    const bool use_hsq4_p2b = (use_p2b && hsq4_mode != 0);
    const long hrow = use_p2b ? (long(hslot) * a.n + col0) : 0;
    const device uchar* rd_ref = use_p2b ? (((const device uchar*)HWD) + hrow * (a.k >> 2)) : nullptr;
    const float rsd0 = use_hsq4_p2b ? float(HSD[hrow]) : 0.0f;
    const float rsd1 = (use_hsq4_p2b && has1) ? float(HSD[hrow + 1]) : 0.0f;
    float rd0_acc = 0.0f, rd1_acc = 0.0f;
    const size_t k_half = size_t(a.k >> 1), k_qtr = size_t(a.k >> 2), k_aux = size_t(a.k >> 5);
    for (int k0 = 0; k0 < a.k; k0 += 512) {
      const uint kx = uint(k0) + lane * 16u;
      const device float4* xp = (const device float4*)(xr + kx);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const float4 xe0 = float4(x0.x, x0.z, x1.x, x1.z);
      const float4 xo0 = float4(x0.y, x0.w, x1.y, x1.w);
      const float4 xe1 = float4(x2.x, x2.z, x3.x, x3.z);
      const float4 xo1 = float4(x2.y, x2.w, x3.y, x3.w);
      const size_t w_off = size_t(k0 >> 1), s_off = routed_row ? 0 : size_t(k0 >> 7), a_off = size_t(k0 >> 5);
      const size_t r_off = size_t(kx >> 2);
      float4 w0, w1, w2, w3;
      float eff = (hsq4_mode == 1) ? hsq4_g8_unpack16_eo(wd0 + w_off, sd0 + s_off, ad0 + a_off, lane, w0, w1, w2, w3)
                : (hsq4_mode == 2) ? hsq4_g16_unpack16_eo(wd0 + w_off, sd0 + s_off, ad0 + a_off, lane, w0, w1, w2, w3)
                : hint4_unpack16_eo(wd0 + w_off, sd0 + s_off, ad0 + a_off, lane, routed_row, w0, w1, w2, w3);
      if (use_hsq4_p2b) rd0_acc += hsq4_plus2b_dot16_eo(*(const device uint*)(rd_ref + r_off), xe0, xo0, xe1, xo1);
      else if (use_p2b) hint4_plus2b_add16_eo(*(const device uint*)(rd_ref + r_off), w0, w1, w2, w3);
      a0v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), a0v);
      if (has1) {
        eff = (hsq4_mode == 1) ? hsq4_g8_unpack16_eo(wd0 + k_half + w_off, sd0 + rs_stride + s_off, ad0 + k_aux + a_off, lane, w0, w1, w2, w3)
            : (hsq4_mode == 2) ? hsq4_g16_unpack16_eo(wd0 + k_half + w_off, sd0 + rs_stride + s_off, ad0 + k_aux + a_off, lane, w0, w1, w2, w3)
            : hint4_unpack16_eo(wd0 + k_half + w_off, sd0 + rs_stride + s_off, ad0 + k_aux + a_off, lane, routed_row, w0, w1, w2, w3);
        if (use_hsq4_p2b) rd1_acc += hsq4_plus2b_dot16_eo(*(const device uint*)(rd_ref + k_qtr + r_off), xe0, xo0, xe1, xo1);
        else if (use_p2b) hint4_plus2b_add16_eo(*(const device uint*)(rd_ref + k_qtr + r_off), w0, w1, w2, w3);
        a1v = metal::fma(eff, dot(xe0, w0) + dot(xo0, w1) + dot(xe1, w2) + dot(xo1, w3), a1v);
      }
    }
    if (use_hsq4_p2b) {
      a0v = metal::fma(rsd0, rd0_acc, a0v);
      if (has1) a1v = metal::fma(rsd1, rd1_acc, a1v);
    }
  }

  const float v0 = simd_sum(a0v);
  if (lane == 0u) YE[size_t(pick) * a.n + col0] = bfloat(v0);
  if (has1) {
    const float v1 = simd_sum(a1v);
    if (lane == 0u) YE[size_t(pick) * a.n + col0 + 1] = bfloat(v1);
  }
}

// ============================================================================
// 9. SiOQ v0.9.8 HI6 + 64B int8 LUT (scale_mode=22) & Uniform HI6 (11/12)
//    + Lossless BF16 embed_tokens / kv_b_proj Kernels
// ============================================================================

struct Hi6DecArgs {
  int rows;
  int n;
  int k;
  int ldo;
  int sm_g;
  int sm_u;
  int x_bf16;
  int pad;
  float lim;
  int pad2;
};

struct Hi6MmArgs {
  uint rows;
  uint n;
  uint k;
  uint ldy;
  uint scale_mode;
  uint a_per_blk;
  uint pad0;
  uint pad1;
};

// Unrotated per-128-block symmetric INT8 activation quantization (for ROT_NONE HI6_LUT64 prefill).
// Grid: (k/128, rows, 1), TG: (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void k_sioq_act_quant_i8_blk128(
    const device bfloat* X     [[buffer(0)]],
    device int8_t*       A_I8  [[buffer(1)]],
    device float*        A_SC  [[buffer(2)]],
    constant HintFwhtArgs& a   [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint blk = tgid.x;
  const uint row = tgid.y;
  if (row >= a.rows) return;
  const uint nb = a.k >> 7u;
  const uint off = blk * 128u + lane * 4u;
  const device bfloat* xp = X + size_t(row) * a.ldx + off;
  const float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
  const float lmax = metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)),
                                metal::max(metal::fabs(v.z), metal::fabs(v.w)));
  const float amax = simd_max(lmax);
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) A_SC[size_t(row) * nb + blk] = sc;
  const float4 qf = metal::clamp(metal::rint(v * inv), float4(-127.0f), float4(127.0f));
  *(device char4*)(A_I8 + size_t(row) * a.k + off) =
      char4(int8_t(int(qf.x)), int8_t(int(qf.y)), int8_t(int(qf.z)), int8_t(int(qf.w)));
}

inline float4 hi6_decode_vec4(
    const device uchar* lo4,
    const device uchar* hi2,
    const device char*  lut64,
    bool is_lut64,
    uint k0) {
  const uint lo16 = uint(*(const device ushort*)(lo4 + (k0 >> 1u)));
  const uchar h = hi2[k0 >> 2u];
  const uint u0 = (lo16 & 0x0Fu) | ((uint(h >> 0u) & 3u) << 4u);
  const uint u1 = ((lo16 >> 4u) & 0x0Fu) | ((uint(h >> 2u) & 3u) << 4u);
  const uint u2 = ((lo16 >> 8u) & 0x0Fu) | ((uint(h >> 4u) & 3u) << 4u);
  const uint u3 = ((lo16 >> 12u) & 0x0Fu) | ((uint(h >> 6u) & 3u) << 4u);
  if (is_lut64) {
    return float4(float(lut64[u0]), float(lut64[u1]), float(lut64[u2]), float(lut64[u3]));
  }
  return float4(
      float(char(((u0 & 0x3Fu) << 2u) ^ 0x80u)),
      float(char(((u1 & 0x3Fu) << 2u) ^ 0x80u)),
      float(char(((u2 & 0x3Fu) << 2u) ^ 0x80u)),
      float(char(((u3 & 0x3Fu) << 2u) ^ 0x80u)));
}

// Hoisted HI6 decode helpers mirroring sioq_hi_kernels.metal (d987ec2):
// exact FP32 dot/fma, L1 LUT, zero TG barriers, kb unroll-2 for M<=4, and
// static TM=1..8 specialization (eliminates inner `m < mr` branches).
template <uint TM, bool UNROLL2>
inline void glm_hi6_decode_u4_impl(
    const device uchar*  X_RAW,
    const device uchar*  lo_a,
    const device uchar*  hi_a,
    const device uchar*  lo_b,
    const device uchar*  hi_b,
    const device char*   lut64,
    const device half*   blk_sc,
    device bfloat*       OUT,
    int col0, int nr, uint nb, int k, int ldo, int r0,
    bool is_lut64, bool is_row_sc, bool x_is_bf16,
    float rsc0, float rsc1, uint lane) {
  const device float*  xf_base = (const device float*)X_RAW;
  const device bfloat* xb_base = (const device bfloat*)X_RAW;
  float acc0[TM];
  float acc1[TM];
  HINT_UNROLL
  for (uint m = 0u; m < TM; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  uint b = 0u;
  if constexpr (UNROLL2) {
    for (; b + 1u < nb; b += 2u) {
      const uint k0 = b * 128u + lane * 4u;
      const uint k1 = k0 + 128u;
      const float4 wa0 = hi6_decode_vec4(lo_a, hi_a, lut64, is_lut64, k0);
      const float4 wa1 = hi6_decode_vec4(lo_a, hi_a, lut64, is_lut64, k1);
      const float sc00 = is_row_sc ? 1.0f : float(blk_sc[size_t(col0) * nb + b]);
      const float sc01 = is_row_sc ? 1.0f : float(blk_sc[size_t(col0) * nb + b + 1u]);
      float4 wb0 = float4(0.0f), wb1 = float4(0.0f);
      float sc10 = 0.0f, sc11 = 0.0f;
      if (nr == 2) {
        wb0 = hi6_decode_vec4(lo_b, hi_b, lut64, is_lut64, k0);
        wb1 = hi6_decode_vec4(lo_b, hi_b, lut64, is_lut64, k1);
        sc10 = is_row_sc ? 1.0f : float(blk_sc[size_t(col0 + 1) * nb + b]);
        sc11 = is_row_sc ? 1.0f : float(blk_sc[size_t(col0 + 1) * nb + b + 1u]);
      }
      HINT_UNROLL
      for (uint m = 0u; m < TM; ++m) {
        const size_t row_off = size_t(r0 + int(m)) * k;
        float4 xv0, xv1;
        if (x_is_bf16) {
          const device bfloat* xp0 = xb_base + row_off + k0;
          const device bfloat* xp1 = xb_base + row_off + k1;
          xv0 = float4(float(xp0[0]), float(xp0[1]), float(xp0[2]), float(xp0[3]));
          xv1 = float4(float(xp1[0]), float(xp1[1]), float(xp1[2]), float(xp1[3]));
        } else {
          xv0 = *(const device float4*)(xf_base + row_off + k0);
          xv1 = *(const device float4*)(xf_base + row_off + k1);
        }
        acc0[m] = metal::fma(sc00, dot(xv0, wa0), acc0[m]);
        acc0[m] = metal::fma(sc01, dot(xv1, wa1), acc0[m]);
        if (nr == 2) {
          acc1[m] = metal::fma(sc10, dot(xv0, wb0), acc1[m]);
          acc1[m] = metal::fma(sc11, dot(xv1, wb1), acc1[m]);
        }
      }
    }
  }
  for (; b < nb; ++b) {
    const uint k0 = b * 128u + lane * 4u;
    const float4 wa = hi6_decode_vec4(lo_a, hi_a, lut64, is_lut64, k0);
    const float sc0 = is_row_sc ? 1.0f : float(blk_sc[size_t(col0) * nb + b]);
    float4 wb = float4(0.0f);
    float sc1 = 0.0f;
    if (nr == 2) {
      wb = hi6_decode_vec4(lo_b, hi_b, lut64, is_lut64, k0);
      sc1 = is_row_sc ? 1.0f : float(blk_sc[size_t(col0 + 1) * nb + b]);
    }
    HINT_UNROLL
    for (uint m = 0u; m < TM; ++m) {
      const size_t row_off = size_t(r0 + int(m)) * k + k0;
      float4 xv;
      if (x_is_bf16) {
        const device bfloat* xp = xb_base + row_off;
        xv = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
      } else {
        xv = *(const device float4*)(xf_base + row_off);
      }
      acc0[m] = metal::fma(sc0, dot(xv, wa), acc0[m]);
      if (nr == 2) acc1[m] = metal::fma(sc1, dot(xv, wb), acc1[m]);
    }
  }
  HINT_UNROLL
  for (uint m = 0u; m < TM; ++m) {
    const float v0 = simd_sum(acc0[m]) * rsc0;
    if (lane == 0u) OUT[size_t(r0 + int(m)) * ldo + col0] = bfloat(v0);
    if (nr == 2) {
      const float v1 = simd_sum(acc1[m]) * rsc1;
      if (lane == 0u) OUT[size_t(r0 + int(m)) * ldo + col0 + 1] = bfloat(v1);
    }
  }
}

// HI6 (HI_ROW_F16=11 / HI_G128_F16=12 / HI6_LUT64_G128=22) Single-Matrix Decode (M = 1..16).
// Supports rotated FP32 X (x_bf16==0) and unrotated BF16 X (x_bf16!=0) with zero extra launch.
// Grid: (ceil(N/4), 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hi6_decode_u4(
    const device uchar*  X_RAW  [[buffer(0)]],
    const device uchar*  W_DATA [[buffer(1)]],
    const device uchar*  W_SC   [[buffer(2)]],
    device bfloat*       OUT    [[buffer(3)]],
    constant Hi6DecArgs& a      [[buffer(4)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]]) {
  const int col0 = int(tgid.x) * 4 + int(sg) * 2;
  if (col0 >= a.n) return;
  const int nr = metal::min(2, a.n - col0);
  const bool is_lut64 = (a.sm_g == 22);
  const bool is_row_sc = (a.sm_g == 11);
  const bool x_is_bf16 = (a.x_bf16 != 0);
  const uint nb = uint(a.k >> 7);
  const size_t lo_bytes = size_t(a.k >> 1);
  const size_t row_stride = lo_bytes + size_t(a.k >> 2);
  const device char* lut64 = (const device char*)W_SC;
  const device half* super_f16 = (const device half*)W_SC;
  const device half* blk_sc = is_lut64 ? (const device half*)(W_SC + 64u) : super_f16;
  const device uchar* lo_a = W_DATA + size_t(col0) * row_stride;
  const device uchar* hi_a = lo_a + lo_bytes;
  const device uchar* lo_b = lo_a + row_stride;
  const device uchar* hi_b = lo_b + lo_bytes;
  const float rsc0 = is_row_sc ? float(super_f16[col0]) : 1.0f;
  const float rsc1 = (is_row_sc && nr == 2) ? float(super_f16[col0 + 1]) : 1.0f;

  for (int r0 = 0; r0 < a.rows; r0 += 8) {
    const int mr = metal::min(8, a.rows - r0);
    switch (mr) {
      case 1: glm_hi6_decode_u4_impl<1u, true >(X_RAW, lo_a, hi_a, lo_b, hi_b, lut64, blk_sc, OUT, col0, nr, nb, a.k, a.ldo, r0, is_lut64, is_row_sc, x_is_bf16, rsc0, rsc1, lane); break;
      case 2: glm_hi6_decode_u4_impl<2u, true >(X_RAW, lo_a, hi_a, lo_b, hi_b, lut64, blk_sc, OUT, col0, nr, nb, a.k, a.ldo, r0, is_lut64, is_row_sc, x_is_bf16, rsc0, rsc1, lane); break;
      case 3: glm_hi6_decode_u4_impl<3u, true >(X_RAW, lo_a, hi_a, lo_b, hi_b, lut64, blk_sc, OUT, col0, nr, nb, a.k, a.ldo, r0, is_lut64, is_row_sc, x_is_bf16, rsc0, rsc1, lane); break;
      case 4: glm_hi6_decode_u4_impl<4u, true >(X_RAW, lo_a, hi_a, lo_b, hi_b, lut64, blk_sc, OUT, col0, nr, nb, a.k, a.ldo, r0, is_lut64, is_row_sc, x_is_bf16, rsc0, rsc1, lane); break;
      case 5: glm_hi6_decode_u4_impl<5u, false>(X_RAW, lo_a, hi_a, lo_b, hi_b, lut64, blk_sc, OUT, col0, nr, nb, a.k, a.ldo, r0, is_lut64, is_row_sc, x_is_bf16, rsc0, rsc1, lane); break;
      case 6: glm_hi6_decode_u4_impl<6u, false>(X_RAW, lo_a, hi_a, lo_b, hi_b, lut64, blk_sc, OUT, col0, nr, nb, a.k, a.ldo, r0, is_lut64, is_row_sc, x_is_bf16, rsc0, rsc1, lane); break;
      case 7: glm_hi6_decode_u4_impl<7u, false>(X_RAW, lo_a, hi_a, lo_b, hi_b, lut64, blk_sc, OUT, col0, nr, nb, a.k, a.ldo, r0, is_lut64, is_row_sc, x_is_bf16, rsc0, rsc1, lane); break;
      default: glm_hi6_decode_u4_impl<8u, false>(X_RAW, lo_a, hi_a, lo_b, hi_b, lut64, blk_sc, OUT, col0, nr, nb, a.k, a.ldo, r0, is_lut64, is_row_sc, x_is_bf16, rsc0, rsc1, lane); break;
    }
  }
}

template <uint TM, bool UNROLL2>
inline void glm_hi6_glu_decode_u4_impl(
    const device float* XROT,
    const device uchar* gl,
    const device uchar* gh,
    const device uchar* ul,
    const device uchar* uh,
    const device char*  g_lut64,
    const device char*  u_lut64,
    const device half*  g_blk,
    const device half*  u_blk,
    device bfloat*      OUT,
    int col, uint nb, int k, int ldo, int r0,
    bool g_lut, bool g_row, bool u_lut, bool u_row,
    float rsg, float rsu, float lim, uint lane) {
  float ag[TM];
  float au[TM];
  HINT_UNROLL
  for (uint m = 0u; m < TM; ++m) {
    ag[m] = 0.0f;
    au[m] = 0.0f;
  }

  uint b = 0u;
  if constexpr (UNROLL2) {
    for (; b + 1u < nb; b += 2u) {
      const uint k0 = b * 128u + lane * 4u;
      const uint k1 = k0 + 128u;
      const float4 wg0 = hi6_decode_vec4(gl, gh, g_lut64, g_lut, k0);
      const float4 wu0 = hi6_decode_vec4(ul, uh, u_lut64, u_lut, k0);
      const float4 wg1 = hi6_decode_vec4(gl, gh, g_lut64, g_lut, k1);
      const float4 wu1 = hi6_decode_vec4(ul, uh, u_lut64, u_lut, k1);
      const float scg0 = g_row ? 1.0f : float(g_blk[size_t(col) * nb + b]);
      const float scu0 = u_row ? 1.0f : float(u_blk[size_t(col) * nb + b]);
      const float scg1 = g_row ? 1.0f : float(g_blk[size_t(col) * nb + b + 1u]);
      const float scu1 = u_row ? 1.0f : float(u_blk[size_t(col) * nb + b + 1u]);
      HINT_UNROLL
      for (uint m = 0u; m < TM; ++m) {
        const size_t row_off = size_t(r0 + int(m)) * k;
        const float4 xv0 = *(const device float4*)(XROT + row_off + k0);
        const float4 xv1 = *(const device float4*)(XROT + row_off + k1);
        ag[m] = metal::fma(scg0, dot(xv0, wg0), ag[m]);
        au[m] = metal::fma(scu0, dot(xv0, wu0), au[m]);
        ag[m] = metal::fma(scg1, dot(xv1, wg1), ag[m]);
        au[m] = metal::fma(scu1, dot(xv1, wu1), au[m]);
      }
    }
  }
  for (; b < nb; ++b) {
    const uint k0 = b * 128u + lane * 4u;
    const float4 wg = hi6_decode_vec4(gl, gh, g_lut64, g_lut, k0);
    const float4 wu = hi6_decode_vec4(ul, uh, u_lut64, u_lut, k0);
    const float scg = g_row ? 1.0f : float(g_blk[size_t(col) * nb + b]);
    const float scu = u_row ? 1.0f : float(u_blk[size_t(col) * nb + b]);
    HINT_UNROLL
    for (uint m = 0u; m < TM; ++m) {
      const float4 xv = *(const device float4*)(XROT + size_t(r0 + int(m)) * k + k0);
      ag[m] = metal::fma(scg, dot(xv, wg), ag[m]);
      au[m] = metal::fma(scu, dot(xv, wu), au[m]);
    }
  }
  HINT_UNROLL
  for (uint m = 0u; m < TM; ++m) {
    const float gv = simd_sum(ag[m]) * rsg;
    const float uv = simd_sum(au[m]) * rsu;
    if (lane == 0u) OUT[size_t(r0 + int(m)) * ldo + col] = hint_swiglu_bf(gv, uv, lim);
  }
}

// Fused HI6 Gate + Up + Clipped SwiGLU Decode (Dense MLP & Shared Expert, M = 1..16).
// Supports independent scale_modes (11/12/22) for gate and up.
// Grid: (ceil(N/2), 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void glm_hi6_glu_decode_u4(
    const device float*  XROT  [[buffer(0)]],
    const device uchar*  WG    [[buffer(1)]],
    const device uchar*  SG    [[buffer(2)]],
    const device uchar*  WU    [[buffer(3)]],
    const device uchar*  SU    [[buffer(4)]],
    device bfloat*       OUT   [[buffer(5)]],
    constant Hi6DecArgs& a     [[buffer(6)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const int col = int(tgid.x) * 2 + int(sg);
  if (col >= a.n) return;
  const bool g_lut = (a.sm_g == 22), g_row = (a.sm_g == 11);
  const bool u_lut = (a.sm_u == 22), u_row = (a.sm_u == 11);
  const uint nb = uint(a.k >> 7);
  const size_t lo_bytes = size_t(a.k >> 1);
  const size_t row_stride = lo_bytes + size_t(a.k >> 2);
  const device char* g_lut64 = (const device char*)SG;
  const device char* u_lut64 = (const device char*)SU;
  const device half* g_sup = (const device half*)SG;
  const device half* u_sup = (const device half*)SU;
  const device half* g_blk = g_lut ? (const device half*)(SG + 64u) : g_sup;
  const device half* u_blk = u_lut ? (const device half*)(SU + 64u) : u_sup;
  const device uchar* gl = WG + size_t(col) * row_stride;
  const device uchar* gh = gl + lo_bytes;
  const device uchar* ul = WU + size_t(col) * row_stride;
  const device uchar* uh = ul + lo_bytes;
  const float rsg = g_row ? float(g_sup[col]) : 1.0f;
  const float rsu = u_row ? float(u_sup[col]) : 1.0f;

  for (int r0 = 0; r0 < a.rows; r0 += 8) {
    const int mr = metal::min(8, a.rows - r0);
    switch (mr) {
      case 1: glm_hi6_glu_decode_u4_impl<1u, true >(XROT, gl, gh, ul, uh, g_lut64, u_lut64, g_blk, u_blk, OUT, col, nb, a.k, a.ldo, r0, g_lut, g_row, u_lut, u_row, rsg, rsu, a.lim, lane); break;
      case 2: glm_hi6_glu_decode_u4_impl<2u, true >(XROT, gl, gh, ul, uh, g_lut64, u_lut64, g_blk, u_blk, OUT, col, nb, a.k, a.ldo, r0, g_lut, g_row, u_lut, u_row, rsg, rsu, a.lim, lane); break;
      case 3: glm_hi6_glu_decode_u4_impl<3u, true >(XROT, gl, gh, ul, uh, g_lut64, u_lut64, g_blk, u_blk, OUT, col, nb, a.k, a.ldo, r0, g_lut, g_row, u_lut, u_row, rsg, rsu, a.lim, lane); break;
      case 4: glm_hi6_glu_decode_u4_impl<4u, true >(XROT, gl, gh, ul, uh, g_lut64, u_lut64, g_blk, u_blk, OUT, col, nb, a.k, a.ldo, r0, g_lut, g_row, u_lut, u_row, rsg, rsu, a.lim, lane); break;
      case 5: glm_hi6_glu_decode_u4_impl<5u, false>(XROT, gl, gh, ul, uh, g_lut64, u_lut64, g_blk, u_blk, OUT, col, nb, a.k, a.ldo, r0, g_lut, g_row, u_lut, u_row, rsg, rsu, a.lim, lane); break;
      case 6: glm_hi6_glu_decode_u4_impl<6u, false>(XROT, gl, gh, ul, uh, g_lut64, u_lut64, g_blk, u_blk, OUT, col, nb, a.k, a.ldo, r0, g_lut, g_row, u_lut, u_row, rsg, rsu, a.lim, lane); break;
      case 7: glm_hi6_glu_decode_u4_impl<7u, false>(XROT, gl, gh, ul, uh, g_lut64, u_lut64, g_blk, u_blk, OUT, col, nb, a.k, a.ldo, r0, g_lut, g_row, u_lut, u_row, rsg, rsu, a.lim, lane); break;
      default: glm_hi6_glu_decode_u4_impl<8u, false>(XROT, gl, gh, ul, uh, g_lut64, u_lut64, g_blk, u_blk, OUT, col, nb, a.k, a.ldo, r0, g_lut, g_row, u_lut, u_row, rsg, rsu, a.lim, lane); break;
    }
  }
}

// Direct-NAX HI6 (HI_ROW_F16=11 / HI_G128_F16=12 / HI6_LUT64_G128=22) 32x64 (4 SGs = 128 threads, zero reg spill) -> BF16 Y.
// Supports both per-128-block A_sc (a_per_blk != 0) and per-token A_sc (a_per_blk == 0).
// Ported from qwen4/metal_sioq_hi.zig:q4_hi_nax_hi6.
[[kernel, max_total_threads_per_threadgroup(128)]] void glm_hi6_mm_nax(
    const device int8_t*  A_i8   [[buffer(0)]],
    const device float*   A_sc   [[buffer(1)]],
    const device uint8_t* W_data [[buffer(2)]],
    const device uint8_t* W_sc_b [[buffer(3)]],
    device bfloat*        Y      [[buffer(4)]],
    constant Hi6MmArgs&   a      [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.rows || col0 >= a.n) return;
  const uint live_rows = metal::min(32u, a.rows - row0);
  const uint live_cols = metal::min(64u, a.n - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 16u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.k >> 7u;
  const size_t lo_bytes = size_t(a.k >> 1u);
  const size_t row_stride = lo_bytes + size_t(a.k >> 2u);
  const bool is_lut64 = (a.scale_mode == 22u);
  const bool w_per_blk = (a.scale_mode == 12u) || is_lut64;
  const bool a_per_blk = (a.a_per_blk != 0u);
  const bool per_blk = w_per_blk || a_per_blk;
  const device int8_t* lut64 = (const device int8_t*)W_sc_b;
  const device half* W_sc = is_lut64 ? (const device half*)(W_sc_b + 64u) : (const device half*)W_sc_b;

  threadgroup int8_t tg_w[64 * 128];
  threadgroup int8_t tg_a[16 * 128];
  threadgroup float  tg_as[32];
  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  const uint has_tail_tm = (live_rows < 16u) ? 0u : ((live_rows > 16u && live_rows < 32u) ? 16u : 32u);
  const uint tail_rows = (has_tail_tm < 32u) ? (live_rows - has_tail_tm) : 0u;
  const bool sg_live = (tm < live_rows);
  const bool tail_half = sg_live && (tm == has_tail_tm);
  const uint full_row = (row0 + tm + 16u <= a.rows) ? (row0 + tm) : 0u;
  const uint ar = t >> 3u;
  const uint ak = (t & 7u) << 4u;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev((device int8_t*)A_i8, dextents<int32_t, 2>(int32_t(a.k), int32_t(a.rows)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_tg_ten(tg_a, dextents<int32_t, 2>(128, 16));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a0 = a_tg_ten.template slice<128, 16>(0, 0);
  auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ushort rr_loc[16];
  ushort cc_loc[16];
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc[e] = 0.0f;
    if (e < cap) {
      blk_acc[e] = 0;
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
  }

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* row_p = W_data + size_t(wr_src) * row_stride;
  const bool ws_valid = (tn + lane < live_cols);
  const device half* ws_lane_ptr = (w_per_blk && ws_valid) ? (W_sc + size_t(col0 + tn + lane) * nb) : nullptr;

  for (uint kb = 0u; kb < nb; ++kb) {
    for (uint q2 = 0u; q2 < 2u; ++q2) {
      const uint q_k = half_k * 2u + q2;
      threadgroup uint32_t* dst32 = (threadgroup uint32_t*)(tg_w + r_loc * 128u + q_k * 32u);
      const uint kk = (kb << 7u) + q_k * 32u;
      const uint4 lo_v = *(const device uint4*)(row_p + (kk >> 1u));
      const uint2 hi_v = *(const device uint2*)(row_p + lo_bytes + (kk >> 2u));
      const uint32_t lo_arr[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
      const uint32_t hi_arr[2] = { hi_v.x, hi_v.y };
      HINT_UNROLL
      for (uint g = 0u; g < 4u; ++g) {
        const uint32_t lv = lo_arr[g];
        const uint32_t hv = (hi_arr[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
        const uint32_t b0b = lv & 0xFFu, b1b = (lv >> 8u) & 0xFFu;
        const uint32_t b2b = (lv >> 16u) & 0xFFu, b3b = lv >> 24u;
        const uint32_t h0 = hv & 0xFFu, h1 = hv >> 8u;
        if (is_lut64) {
          threadgroup char4* dst4 = (threadgroup char4*)dst32;
          dst4[g * 2u + 0u] = char4(
              lut64[(b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)],
              lut64[(b0b >> 4u)  | (((h0 >> 2u) & 3u) << 4u)],
              lut64[(b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)],
              lut64[(b1b >> 4u)  | (((h0 >> 6u) & 3u) << 4u)]);
          dst4[g * 2u + 1u] = char4(
              lut64[(b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)],
              lut64[(b2b >> 4u)  | (((h1 >> 2u) & 3u) << 4u)],
              lut64[(b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)],
              lut64[(b3b >> 4u)  | (((h1 >> 6u) & 3u) << 4u)]);
        } else {
          const uint32_t p0 = (b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
                            | (((b0b >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                            | (((b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
                            | (((b1b >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
          const uint32_t p1 = (b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
                            | (((b2b >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                            | (((b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
                            | (((b3b >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
          dst32[g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
          dst32[g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
        }
      }
    }
    if (has_tail_tm < 32u) {
      threadgroup uint4* dst_a = (threadgroup uint4*)(tg_a + ar * 128u + ak);
      if (ar < tail_rows) {
        *dst_a = *(const device uint4*)(A_i8 + size_t(row0 + has_tail_tm + ar) * a.k + kb * 128u + ak);
      } else {
        *dst_a = uint4(0u);
      }
    }
    if (a_per_blk && t < 32u) {
      tg_as[t] = (t < live_rows) ? A_sc[size_t(row0 + t) * nb + kb] : 0.0f;
    }
    const float ws_lane = (w_per_blk && ws_valid) ? float(ws_lane_ptr[kb]) : 1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_live) {
      auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
      if (tail_half) {
        auto a_sl = a_tg_ten.template slice<128, 16>(0, 0);
        if (per_blk) {
          op_mul.run(a_sl, b_sl, blk_acc);
          HINT_UNROLL
          for (uint e = 0u; e < 16u; ++e) {
            if (e < cap) {
              const float asc_e = a_per_blk ? tg_as[tm + uint(rr_loc[e])] : 1.0f;
              const float wsc_e = w_per_blk ? simd_shuffle(ws_lane, cc_loc[e]) : 1.0f;
              f_acc[e] = metal::fma(float(blk_acc[e]), asc_e * wsc_e, f_acc[e]);
            }
          }
        } else {
          op_acc.run(a_sl, b_sl, blk_acc);
        }
      } else {
        auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(full_row));
        if (per_blk) {
          op_mul.run(a_sl, b_sl, blk_acc);
          HINT_UNROLL
          for (uint e = 0u; e < 16u; ++e) {
            if (e < cap) {
              const float asc_e = a_per_blk ? tg_as[tm + uint(rr_loc[e])] : 1.0f;
              const float wsc_e = w_per_blk ? simd_shuffle(ws_lane, cc_loc[e]) : 1.0f;
              f_acc[e] = metal::fma(float(blk_acc[e]), asc_e * wsc_e, f_acc[e]);
            }
          }
        } else {
          op_acc.run(a_sl, b_sl, blk_acc);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!sg_live) return;
  HINT_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const uint cc = tn + uint(cc_loc[e]);
      const uint rr = tm + uint(rr_loc[e]);
      if (cc < live_cols && rr < live_rows) {
        float v;
        if (per_blk) {
          v = a_per_blk ? f_acc[e] : (f_acc[e] * A_sc[row0 + rr]);
          if (!w_per_blk) v *= float(W_sc[col0 + cc]);
        } else {
          v = (float(blk_acc[e]) * A_sc[row0 + rr]) * float(W_sc[col0 + cc]);
        }
        Y[ulong(row0 + rr) * ulong(a.ldy) + (col0 + cc)] = bfloat(v);
      }
    }
  }
}

// Lossless BF16 embedding lookup (for v0.9.8 NATIVE_BF16 embed_tokens).
[[kernel]] void glm_bf16_embed(
    const device uint32_t* IDS [[buffer(0)]],
    const device bfloat*   W   [[buffer(1)]],
    constant int&          D   [[buffer(2)]],
    device bfloat*         OUT [[buffer(3)]],
    uint2 p                    [[thread_position_in_grid]]) {
  const int col = int(p.x);
  const int row = int(p.y);
  if (col >= D) return;
  OUT[size_t(row) * D + col] = W[size_t(IDS[row]) * D + col];
}

// Lossless BF16 MLA kv_b_proj absorb (decode & prefill).
// Grid: (ceil(rows/16), n/32, heads), TG: (32, min(rows,16), 1)
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void glm_absorb_bf16(
    const device bfloat*   W   [[buffer(0)]],
    const device bfloat*   X   [[buffer(1)]],
    device bfloat*         Y   [[buffer(2)]],
    constant GlmKvInt8Args& a  [[buffer(3)]],
    uint3 tg                   [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  const uint r = tg.x * 16u + sg;
  if (r >= a.rows) return;
  const uint h = tg.z;
  const uint out_col = 32u * tg.y;
  if (out_col >= a.n) return;
  const uint cols = metal::min(32u, a.n - out_col);
  const size_t w_head = size_t(h) * a.per_head + a.row_off;
  const device bfloat* ws = W + w_head * a.n + out_col + lane * a.n;
  const device bfloat* xp = X + size_t(r) * a.stride + size_t(h) * a.k + lane;
  device bfloat* yp = Y + (size_t(r) * a.heads + h) * a.n + out_col;

  float result[32] = {0};
  for (uint i = 0u; i < a.k; i += 32u) {
    if (i + lane < a.k) {
      const float xl = float(*xp);
      HINT_UNROLL
      for (int j = 0; j < 32; ++j) {
        result[j] = metal::fma(xl, float(ws[j]), result[j]);
      }
    }
    xp += 32;
    ws += 32 * a.n;
  }
  for (uint k = 0u; k < cols; ++k) {
    const float v = simd_sum(result[k]);
    if (lane == 0u) yp[k] = bfloat(v);
  }
}

// Lossless BF16 MLA kv_b_proj unabsorb (decode & prefill).
// Grid: (ceil(rows/16), ceil(n/4), heads), TG: (32, min(rows,16), 1)
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void glm_unabsorb_bf16(
    const device bfloat*   W   [[buffer(0)]],
    const device bfloat*   X   [[buffer(1)]],
    device bfloat*         OUT [[buffer(2)]],
    constant GlmKvInt8Args& a  [[buffer(3)]],
    uint3 tg                   [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  constexpr uint RPS = 4u;
  const uint r = tg.x * 16u + sg;
  if (r >= a.rows) return;
  const uint h = tg.z;
  const uint out_row = RPS * tg.y;
  if (out_row >= a.n) return;
  const uint cols = metal::min(RPS, a.n - out_row);
  const size_t wrow0 = size_t(h) * a.per_head + a.row_off + out_row;
  const device bfloat* w = W + wrow0 * a.k + lane * 4u;
  const device bfloat* x = X + size_t(r) * a.stride + size_t(h) * a.k + lane * 4u;

  float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k0 = 0u; k0 < a.k; k0 += 128u) {
    if (k0 + lane * 4u < a.k) {
      const float4 xt = float4(float(x[0]), float(x[1]), float(x[2]), float(x[3]));
      for (uint j = 0u; j < cols; ++j) {
        const device bfloat* wp = w + size_t(j) * a.k;
        acc[j] += dot(xt, float4(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3])));
      }
    }
    w += 128;
    x += 128;
  }
  for (uint j = 0u; j < cols; ++j) {
    const float v = simd_sum(acc[j]);
    if (lane == 0u) OUT[(size_t(r) * a.heads + h) * a.n + out_row + j] = bfloat(v);
  }
}

struct Bf16MmArgs {
  uint32_t rows;
  uint32_t n;
  uint32_t k;
  uint32_t ldx;
  uint32_t ldo;
  float    lim;
  uint32_t pad0;
  uint32_t pad1;
};

// Exact BF16 dense matmul: OUT[rows, n] = X[rows, k] * W[n, k]^T (FP32 accum, BF16 IO).
// Grid: (ceil(n/4), ceil(rows/4), 1), TG: (32, 4, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void glm_bf16_mm(
    const device bfloat*   X   [[buffer(0)]],
    const device bfloat*   W   [[buffer(1)]],
    device bfloat*         OUT [[buffer(2)]],
    constant Bf16MmArgs&   a   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  constexpr uint RPS = 4u;
  const uint r = tgid.y * 4u + sg;
  const uint col0 = tgid.x * RPS;
  if (r >= a.rows || col0 >= a.n) return;
  const uint cols = metal::min(RPS, a.n - col0);
  const device bfloat* xp = X + size_t(r) * a.ldx;
  float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
  if ((a.k & 3u) == 0u) {
    for (uint k0 = 0u; k0 < a.k; k0 += 128u) {
      const uint kk = k0 + lane * 4u;
      if (kk < a.k) {
        const float4 xv = float4(float(xp[kk]), float(xp[kk + 1u]), float(xp[kk + 2u]), float(xp[kk + 3u]));
        HINT_UNROLL
        for (uint j = 0u; j < RPS; ++j) {
          if (j < cols) {
            const device bfloat* wp = W + size_t(col0 + j) * a.k + kk;
            acc[j] += dot(xv, float4(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3])));
          }
        }
      }
    }
  } else {
    for (uint kk = lane; kk < a.k; kk += 32u) {
      const float xv = float(xp[kk]);
      HINT_UNROLL
      for (uint j = 0u; j < RPS; ++j) {
        if (j < cols) {
          acc[j] = metal::fma(xv, float(W[size_t(col0 + j) * a.k + kk]), acc[j]);
        }
      }
    }
  }
  HINT_UNROLL
  for (uint j = 0u; j < RPS; ++j) {
    if (j < cols) {
      const float v = simd_sum(acc[j]);
      if (lane == 0u) OUT[size_t(r) * a.ldo + col0 + j] = bfloat(v);
    }
  }
}

// Exact BF16 dense gate+up+clipped SwiGLU: OUT[rows, n] = swiglu(X*WG^T, X*WU^T, lim).
// Grid: (ceil(n/2), ceil(rows/4), 1), TG: (32, 4, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void glm_bf16_glu_mm(
    const device bfloat*   X   [[buffer(0)]],
    const device bfloat*   WG  [[buffer(1)]],
    const device bfloat*   WU  [[buffer(2)]],
    device bfloat*         OUT [[buffer(3)]],
    constant Bf16MmArgs&   a   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]]) {
  constexpr uint RPS = 2u;
  const uint r = tgid.y * 4u + sg;
  const uint col0 = tgid.x * RPS;
  if (r >= a.rows || col0 >= a.n) return;
  const uint cols = metal::min(RPS, a.n - col0);
  const device bfloat* xp = X + size_t(r) * a.ldx;
  float ag[RPS] = {0.0f, 0.0f};
  float au[RPS] = {0.0f, 0.0f};
  if ((a.k & 3u) == 0u) {
    for (uint k0 = 0u; k0 < a.k; k0 += 128u) {
      const uint kk = k0 + lane * 4u;
      if (kk < a.k) {
        const float4 xv = float4(float(xp[kk]), float(xp[kk + 1u]), float(xp[kk + 2u]), float(xp[kk + 3u]));
        HINT_UNROLL
        for (uint j = 0u; j < RPS; ++j) {
          if (j < cols) {
            const size_t woff = size_t(col0 + j) * a.k + kk;
            const device bfloat* gp = WG + woff;
            const device bfloat* up = WU + woff;
            ag[j] += dot(xv, float4(float(gp[0]), float(gp[1]), float(gp[2]), float(gp[3])));
            au[j] += dot(xv, float4(float(up[0]), float(up[1]), float(up[2]), float(up[3])));
          }
        }
      }
    }
  } else {
    for (uint kk = lane; kk < a.k; kk += 32u) {
      const float xv = float(xp[kk]);
      HINT_UNROLL
      for (uint j = 0u; j < RPS; ++j) {
        if (j < cols) {
          const size_t woff = size_t(col0 + j) * a.k + kk;
          ag[j] = metal::fma(xv, float(WG[woff]), ag[j]);
          au[j] = metal::fma(xv, float(WU[woff]), au[j]);
        }
      }
    }
  }
  HINT_UNROLL
  for (uint j = 0u; j < RPS; ++j) {
    if (j < cols) {
      const float gv = simd_sum(ag[j]);
      const float uv = simd_sum(au[j]);
      if (lane == 0u) OUT[size_t(r) * a.ldo + col0 + j] = hint_swiglu_bf(gv, uv, a.lim);
    }
  }
}
