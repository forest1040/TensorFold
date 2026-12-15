// Metal 4 hardware tensor-unit (NAX) symmetric 8-bit group-64 (qk8) & neuron-major sparse ReLU^2 kernels,
// plus Metal 4 NAX BF16 prefill GEMM.
//
// 1. Standard row-blocked symmetric Q8 (NT=32 output cols, GS=64 input cols, zero bias / zero SUMS):
//    Block layout (2112 bytes per 32x64 tile):
//      [0    .. 2048): 32 x 64 signed int8_t weights (row-major within tile)
//      [2048 .. 2112): 32 x bfloat scales (max_abs / 127.0)
//
// 2. Neuron-major sparse Q8 for ReLU^2 down projections (K input neurons x N output cols, group-64 scales along N):
//    weights: int8_t [K, N] contiguous per neuron k
//    scales : bfloat [K, N / 64]
//    At decode (rows <= 16), ergo_relu2_sparse_index compacts exact non-zero neurons (~7-15% active)
//    and sparse_q8_nm_gemv skips 85-93% of memory reads in coalesced 64-byte bursts.
//    At prefill (rows >= 17), q8_nm_nax_32 pre-scales X tiles per-k and runs hardware NAX matmul2d.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define Q8_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr int Q8_GS = 64;
constant constexpr int Q8_NT = 32;
constant constexpr int Q8_SK = 4;
constant constexpr int Q8_CODES = Q8_NT * Q8_GS;          // 2048 bytes
constant constexpr int Q8_BLOCK = Q8_CODES + Q8_NT * 2;   // 2112 bytes
constant constexpr int Q8_SETS = Q8_NT / 16;              // 2

struct Q8Params {
  int M;
  int K;
  int N;
  int G;          // K / 64
  int first_row;
  int add_res;
  uint tile_first;
  uint pad0;
};

struct SparseIndexParams {
  uint rows;
  uint width;     // K (e.g. 8192)
  uint pad0;
  uint pad1;
};

struct SparseNmParams {
  uint rows;
  uint K;
  uint N;
  uint add_res;
};

inline int q8_opPlace(int k, int s, int j) { return (s * 2 + k) * 4 + j; }
inline int q8_accIdx(int k, int s, int j) { return (k * Q8_SETS + s) * 4 + j; }

// ============================================================================
// 1. Metal 4 NAX Symmetric Q8 GEMM (ROWS = 16 for decode/verify, 32 for prefill)
//    Grid: ((M + ROWS - 1) / ROWS, N / 32, 1) of 128 threads (4 simdgroups).
// ============================================================================
template <int ROWS, int SK_V = Q8_SK>
kernel void q8_nax_kernel(const device bfloat* X [[buffer(0)]],
                          const device uchar* W [[buffer(1)]],
                          device bfloat* Y [[buffer(2)]],
                          constant Q8Params& p [[buffer(3)]],
                          uint2 grp [[threadgroup_position_in_grid]],
                          uint slice [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  constexpr int RUNS = ROWS / 8;
  constexpr int VALUES = RUNS * Q8_SETS * 4;

  const uint m_tile = grp.x;
  const uint tile = p.tile_first + grp.y;
  const int row0 = p.first_row + (int)m_tile * ROWS;
  const int end_row = min(row0 + ROWS, p.first_row + p.M);
  if (row0 >= end_row) return;

  const device uchar* blocks = W + (size_t)tile * (size_t)p.G * Q8_BLOCK;
  const int first = p.G * (int)slice / SK_V;
  const int last = p.G * (int)(slice + 1) / SK_V;

  constexpr auto desc = matmul2d_descriptor(16, Q8_NT, Q8_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b0((device int8_t*)W, dextents<int32_t, 2>(Q8_GS, Q8_NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b0), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];

  float C[VALUES];
  Q8_UNROLL for (int i = 0; i < VALUES; i++) C[i] = 0.0f;

  for (int g = first; g < last; g++) {
    const device uchar* blk = blocks + (size_t)g * Q8_BLOCK;
    const device bfloat* sc_ptr = (const device bfloat*)(blk + Q8_CODES);
    float scale[Q8_SETS][4];
    Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
      Q8_UNROLL for (int j = 0; j < 4; j++) {
        scale[s][j] = float(sc_ptr[c0 + 16 * s + j]);
      }
    }

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b(
        (device int8_t*)blk, dextents<int32_t, 2>(Q8_GS, Q8_NT));

    Q8_UNROLL for (int part = 0; part < RUNS / 2; part++) {
      if (row0 + part * 16 >= end_row) break;
      auto a = xs.slice(g * Q8_GS, row0 + part * 16);
      LX.load(a);
      op.run(LX, b, P);
      Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
        Q8_UNROLL for (int j = 0; j < 4; j++) {
          C[q8_accIdx(part * 2, s, j)] = fma(scale[s][j], P[q8_opPlace(0, s, j)], C[q8_accIdx(part * 2, s, j)]);
          C[q8_accIdx(part * 2 + 1, s, j)] = fma(scale[s][j], P[q8_opPlace(1, s, j)], C[q8_accIdx(part * 2 + 1, s, j)]);
        }
      }
    }
  }

  constexpr int CHUNK = (VALUES > 32) ? (VALUES / 2) : VALUES;
  threadgroup float partial[(SK_V - 1) * CHUNK * 32];
  Q8_UNROLL for (int base = 0; base < VALUES; base += CHUNK) {
    if (slice > 0) {
      Q8_UNROLL for (int i = 0; i < CHUNK; i++) {
        partial[((slice - 1) * CHUNK + i) * 32 + lane] = C[base + i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice == 0) {
      Q8_UNROLL for (int i = 0; i < CHUNK; i++) {
        float v = C[base + i];
        if (SK_V == 8) {
          float p1 = partial[(0 * CHUNK + i) * 32 + lane];
          float p2 = partial[(1 * CHUNK + i) * 32 + lane];
          float p3 = partial[(2 * CHUNK + i) * 32 + lane];
          float p4 = partial[(3 * CHUNK + i) * 32 + lane];
          float p5 = partial[(4 * CHUNK + i) * 32 + lane];
          float p6 = partial[(5 * CHUNK + i) * 32 + lane];
          float p7 = partial[(6 * CHUNK + i) * 32 + lane];
          v = ((v + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        } else {
          Q8_UNROLL for (int s = 1; s < SK_V; s++) {
            v += partial[((s - 1) * CHUNK + i) * 32 + lane];
          }
        }
        C[base + i] = v;
      }
    }
    if (base + CHUNK < VALUES) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (slice == 0) {
    const int n0 = (int)tile * Q8_NT + c0;
    Q8_UNROLL for (int k = 0; k < RUNS; k++) {
      const int row = row0 + (k / 2) * 16 + (k & 1) * 8 + r0;
      if (row < end_row) {
        Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
          const int col_base = n0 + 16 * s;
          Q8_UNROLL for (int j = 0; j < 4; j++) {
            const int col = col_base + j;
            if (col < p.N) {
              device bfloat* dst = Y + (size_t)row * p.N + col;
              const float val = C[q8_accIdx(k, s, j)];
              *dst = (p.add_res != 0) ? bfloat(float(*dst) + val) : bfloat(val);
            }
          }
        }
      }
    }
  }
}

template [[host_name("q8_nax_16")]] kernel void q8_nax_kernel<16, 4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);
template [[host_name("q8_nax_16_sk8")]] kernel void q8_nax_kernel<16, 8>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);
template [[host_name("q8_nax_32")]] kernel void q8_nax_kernel<32, 4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);
template [[host_name("q8_nax_64")]] kernel void q8_nax_kernel<64, 4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);

// ============================================================================
// 1b. Super-Fused Metal 4 NAX Q8 LM Head + Stage-1 Argmax (M <= 16!)
//     Computes exact BF16-rounded logits for 32 vocab cols per TG and emits ONLY
//     1 (val, idx) per tile into argmax_val/idx -> eliminates logits_buf write/read
//     and argmax_stage1 on BOTH M=1 plain decode AND M=2..16 greedy verify!
//     Grid: (1, N / 32, 1) of 128 threads (4 simdgroups).
// ============================================================================
template <int SK_V>
kernel void q8_nax_16_argmax_kernel(const device bfloat* X [[buffer(0)]],
                                    const device uchar* W [[buffer(1)]],
                                    device float* chunk_vals [[buffer(2)]],
                                    device uint* chunk_idxs [[buffer(3)]],
                                    constant Q8Params& p [[buffer(4)]],
                                    uint2 grp [[threadgroup_position_in_grid]],
                                    uint slice [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int ROWS = 16;
  constexpr int RUNS = ROWS / 8;
  constexpr int VALUES = RUNS * Q8_SETS * 4;

  const uint tile = p.tile_first + grp.y;
  const uint n_tiles = (uint(p.N) + Q8_NT - 1u) / Q8_NT;
  const int row0 = p.first_row;
  const int end_row = min(row0 + ROWS, p.first_row + p.M);
  if (row0 >= end_row) return;

  const device uchar* blocks = W + (size_t)tile * (size_t)p.G * Q8_BLOCK;
  const int first = p.G * (int)slice / SK_V;
  const int last = p.G * (int)(slice + 1) / SK_V;

  constexpr auto desc = matmul2d_descriptor(16, Q8_NT, Q8_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b0((device int8_t*)W, dextents<int32_t, 2>(Q8_GS, Q8_NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b0), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];

  float C[VALUES];
  Q8_UNROLL for (int i = 0; i < VALUES; i++) C[i] = 0.0f;

  for (int g = first; g < last; g++) {
    const device uchar* blk = blocks + (size_t)g * Q8_BLOCK;
    const device bfloat* sc_ptr = (const device bfloat*)(blk + Q8_CODES);
    float scale[Q8_SETS][4];
    Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
      Q8_UNROLL for (int j = 0; j < 4; j++) {
        scale[s][j] = float(sc_ptr[c0 + 16 * s + j]);
      }
    }

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b(
        (device int8_t*)blk, dextents<int32_t, 2>(Q8_GS, Q8_NT));

    auto a = xs.slice(g * Q8_GS, row0);
    LX.load(a);
    op.run(LX, b, P);
    Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
      Q8_UNROLL for (int j = 0; j < 4; j++) {
        C[q8_accIdx(0, s, j)] = fma(scale[s][j], P[q8_opPlace(0, s, j)], C[q8_accIdx(0, s, j)]);
        C[q8_accIdx(1, s, j)] = fma(scale[s][j], P[q8_opPlace(1, s, j)], C[q8_accIdx(1, s, j)]);
      }
    }
  }

  threadgroup float partial[(SK_V - 1) * VALUES * 32];
  if (slice > 0) {
    Q8_UNROLL for (int i = 0; i < VALUES; i++) {
      partial[((slice - 1) * VALUES + i) * 32 + lane] = C[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce 32 columns per row via threadgroup [16, 4] (1 entry per (row, c0/4))
  threadgroup float tg_rv[16][4];
  threadgroup uint  tg_ri[16][4];
  if (slice == 0) {
    const int n0 = (int)tile * Q8_NT + c0;
    const uint c_slot = uint(c0 >> 2);
    Q8_UNROLL for (int k = 0; k < RUNS; k++) {
      const int row = row0 + k * 8 + r0;
      float bv = -INFINITY;
      uint bi = 0xFFFFFFFFu;
      if (row < end_row) {
        Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
          const int col_base = n0 + 16 * s;
          Q8_UNROLL for (int j = 0; j < 4; j++) {
            const int col = col_base + j;
            if (col < p.N) {
              const int idx = q8_accIdx(k, s, j);
              float v = C[idx];
              if (SK_V == 8) {
                float p1 = partial[(0 * VALUES + idx) * 32 + lane];
                float p2 = partial[(1 * VALUES + idx) * 32 + lane];
                float p3 = partial[(2 * VALUES + idx) * 32 + lane];
                float p4 = partial[(3 * VALUES + idx) * 32 + lane];
                float p5 = partial[(4 * VALUES + idx) * 32 + lane];
                float p6 = partial[(5 * VALUES + idx) * 32 + lane];
                float p7 = partial[(6 * VALUES + idx) * 32 + lane];
                v = ((v + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
              } else {
                Q8_UNROLL for (int sl = 1; sl < SK_V; sl++) v += partial[((sl - 1) * VALUES + idx) * 32 + lane];
              }
              // Round to BF16 before compare so greedy argmax matches q8_nax_16 -> logits_buf -> argmax_stage1 bit-for-bit!
              float v_bf = float(bfloat(v));
              uint ucol = uint(col);
              if (isfinite(v_bf) && (v_bf > bv || (v_bf == bv && ucol < bi))) {
                bv = v_bf;
                bi = ucol;
              }
            }
          }
        }
      }
      tg_rv[k * 8 + r0][c_slot] = bv;
      tg_ri[k * 8 + r0][c_slot] = bi;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < uint(end_row - row0)) {
      float bv = tg_rv[lane][0];
      uint bi = tg_ri[lane][0];
      Q8_UNROLL for (uint cs = 1u; cs < 4u; ++cs) {
        float ov = tg_rv[lane][cs];
        uint oi = tg_ri[lane][cs];
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      const size_t out_off = (size_t)lane * n_tiles + tile;
      chunk_vals[out_off] = bv;
      chunk_idxs[out_off] = bi;
    }
  }
}

template [[host_name("q8_nax_16_argmax")]] kernel void q8_nax_16_argmax_kernel<4>(
    const device bfloat*, const device uchar*, device float*, device uint*, constant Q8Params&, uint2, uint, uint);
template [[host_name("q8_nax_16_argmax_sk8")]] kernel void q8_nax_16_argmax_kernel<8>(
    const device bfloat*, const device uchar*, device float*, device uint*, constant Q8Params&, uint2, uint, uint);

// ============================================================================
// 2. Coalesced 128-bit 1-Row Symmetric Q8 GEMV (M1-M5, zero barriers for SK=1)
//    Grid: (N / 32, 1, 1) of SK_V * 32 threads.
// ============================================================================
template <int SK_V>
kernel void qmv_q8_1_tmpl(const device bfloat* X [[buffer(0)]],
                          const device uchar* W [[buffer(1)]],
                          device bfloat* Y [[buffer(2)]],
                          constant Q8Params& p [[buffer(3)]],
                          uint tile [[threadgroup_position_in_grid]],
                          uint slice [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint base_col = (p.tile_first + tile) * Q8_NT;
  if ((int)base_col >= p.N) return;

  const uint col0 = lane >> 1;      // 0..15
  const uint col1 = col0 + 16u;     // 16..31
  const uint half_idx = lane & 1u;  // 0 -> k[0..31], 1 -> k[32..63]

  const device uchar* tile_w = W + (size_t)(p.tile_first + tile) * (size_t)p.G * Q8_BLOCK;
  const int g_first = (SK_V == 1) ? 0 : (p.G * (int)slice / SK_V);
  const int g_last  = (SK_V == 1) ? p.G : (p.G * (int)(slice + 1) / SK_V);

  const size_t off0 = (size_t)col0 * 64u + (size_t)half_idx * 32u;
  const size_t off1 = (size_t)col1 * 64u + (size_t)half_idx * 32u;

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (int g = g_first; g < g_last; g++) {
    const device uchar* blk = tile_w + (size_t)g * Q8_BLOCK;
    const device char4* w0 = (const device char4*)(blk + off0);
    const device char4* w1 = (const device char4*)(blk + off1);
    const device bfloat* sc = (const device bfloat*)(blk + Q8_CODES);
    const float s0 = float(sc[col0]);
    const float s1 = float(sc[col1]);

    const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(X + (size_t)g * Q8_GS + half_idx * 32u);
    float d0 = 0.0f;
    float d1 = 0.0f;
    Q8_UNROLL for (int i = 0; i < 8; i++) {
      const float4 xv = float4(xp[i]);
      const float4 f0 = float4(w0[i]);
      const float4 f1 = float4(w1[i]);
      d0 = fma(f0[0], xv[0], fma(f0[1], xv[1], fma(f0[2], xv[2], fma(f0[3], xv[3], d0))));
      d1 = fma(f1[0], xv[0], fma(f1[1], xv[1], fma(f1[2], xv[2], fma(f1[3], xv[3], d1))));
    }
    acc0 = fma(s0, d0, acc0);
    acc1 = fma(s1, d1, acc1);
  }

  acc0 += simd_shuffle_xor(acc0, 1);
  acc1 += simd_shuffle_xor(acc1, 1);

  if (SK_V == 1) {
    if (half_idx == 0u) {
      if ((int)(base_col + col0) < p.N) {
        Y[base_col + col0] = (p.add_res != 0) ? bfloat(float(Y[base_col + col0]) + acc0) : bfloat(acc0);
      }
      if ((int)(base_col + col1) < p.N) {
        Y[base_col + col1] = (p.add_res != 0) ? bfloat(float(Y[base_col + col1]) + acc1) : bfloat(acc1);
      }
    }
    return;
  }

  threadgroup float partial[SK_V][Q8_NT];
  if (half_idx == 0u) {
    partial[slice][col0] = acc0;
    partial[slice][col1] = acc1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice == 0u) {
    float total = partial[0][lane];
    Q8_UNROLL for (int s = 1; s < SK_V; s++) total += partial[s][lane];
    const uint out_idx = base_col + lane;
    if ((int)out_idx < p.N) {
      Y[out_idx] = (p.add_res != 0) ? bfloat(float(Y[out_idx]) + total) : bfloat(total);
    }
  }
}

template [[host_name("qmv_q8_1")]] kernel void qmv_q8_1_tmpl<1>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint, uint, uint);
template [[host_name("qmv_q8_1_sk4")]] kernel void qmv_q8_1_tmpl<4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint, uint, uint);

// ============================================================================
// 3. Single-Pass ReLU^2 + Non-Zero Neuron Compaction (for Ergo shared_down_proj)
//    1024 threads x 8 elems/thread (vec<bfloat,4>x2) = 8192 elems in ONE PASS!
//    Cuts 48 serial barriers -> 2 barriers per layer (24x fewer barriers, 0-ULP identical!).
//    Grid: (1, rows, 1) of 1024 threads (32 simdgroups).
// ============================================================================
kernel void ergo_relu2_sparse_index(const device bfloat* in_out [[buffer(0)]],
                                    device uint* active_idx [[buffer(1)]],
                                    device bfloat* active_val [[buffer(2)]],
                                    device uint* active_cnt [[buffer(3)]],
                                    constant SparseIndexParams& p [[buffer(4)]],
                                    uint2 grp [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = grp.y;
  if (row >= p.rows) return;

  threadgroup uint tg_sg_cnt[32];
  threadgroup uint tg_sg_off[32];
  threadgroup uint tg_total;
  if (tid < 32u) tg_sg_cnt[tid] = 0u;
  if (tid == 0u) tg_total = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device bfloat* src = in_out + (size_t)row * p.width;
  device uint* dst_idx = active_idx + (size_t)row * p.width;
  device bfloat* dst_val = active_val + (size_t)row * p.width;

  for (uint base = 0u; base < p.width; base += 8192u) {
    const uint k0 = base + uint(tid) * 8u;
    uint loc_idx[8];
    bfloat loc_val[8];
    uint cnt = 0u;
    if (k0 + 7u < p.width) {
      const device vec<bfloat, 4>* s4 = reinterpret_cast<const device vec<bfloat, 4>*>(src + k0);
      const float4 v0 = float4(s4[0]);
      const float4 v1 = float4(s4[1]);
      const float vals[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
      Q8_UNROLL for (uint i = 0u; i < 8u; ++i) {
        if (vals[i] > 0.0f) {
          const bfloat a = bfloat(vals[i] * vals[i]);
          if (float(a) > 0.0f) {
            loc_idx[cnt] = k0 + i;
            loc_val[cnt] = a;
            cnt += 1u;
          }
        }
      }
    } else if (k0 < p.width) {
      for (uint i = 0u; i < 8u && k0 + i < p.width; ++i) {
        const float v = float(src[k0 + i]);
        if (v > 0.0f) {
          const bfloat a = bfloat(v * v);
          if (float(a) > 0.0f) {
            loc_idx[cnt] = k0 + i;
            loc_val[cnt] = a;
            cnt += 1u;
          }
        }
      }
    }

    const uint my_off = simd_prefix_exclusive_sum(cnt);
    const uint sg_c = simd_sum(cnt);
    if (lane == 0u) tg_sg_cnt[sg] = sg_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint c32 = tg_sg_cnt[lane];
      const uint pre = simd_prefix_exclusive_sum(c32);
      const uint tot = simd_sum(c32);
      tg_sg_off[lane] = tg_total + pre;
      if (lane == 0u) tg_total += tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pos = tg_sg_off[sg] + my_off;
    for (uint i = 0u; i < cnt; ++i) {
      dst_idx[pos + i] = loc_idx[i];
      dst_val[pos + i] = loc_val[i];
    }
    if (base + 8192u < p.width) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    active_cnt[row] = tg_total;
  }
}

// ============================================================================
// 4. Neuron-Major Split-K Sparse Q8 GEMV for ReLU^2 Down Projection (rows = 1..16)
//    Reads ONLY active non-zero neurons (~7-18% of K!) in 64-byte coalesced bursts
//    with SK=4 simdgroup-pairs (256 threads/TG) for 4x memory-level parallelism!
//    Bit-identical across rows = 1 and rows = 9 because each row runs independently
//    over strictly sorted k indices with identical SK=4 partitioning.
//    Grid: (N / 64, rows, 1) of 256 threads (4 slices x 64 cols).
// ============================================================================
kernel void sparse_q8_nm_gemv(const device uint* active_idx [[buffer(0)]],
                              const device bfloat* active_val [[buffer(1)]],
                              const device uint* active_cnt [[buffer(2)]],
                              const device int8_t* W [[buffer(3)]],
                              const device bfloat* scales [[buffer(4)]],
                              device bfloat* Y [[buffer(5)]],
                              constant SparseNmParams& p [[buffer(6)]],
                              uint2 grp [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
  const uint g_out = grp.x;
  const uint row = grp.y;
  const uint slice = uint(tid) >> 6; // 0..3
  const uint c = uint(tid) & 63u;    // 0..63
  const uint col = g_out * 64u + c;
  if (row >= p.rows || col >= p.N) return;

  const uint nnz = active_cnt[row];
  const uint j_start = (nnz * slice) >> 2;
  const uint j_end   = (nnz * (slice + 1u)) >> 2;
  const device uint* idx_row = active_idx + (size_t)row * p.K;
  const device bfloat* val_row = active_val + (size_t)row * p.K;
  const uint n_groups = p.N >> 6;

  float acc = 0.0f;
  uint j = j_start;
  for (; j + 3u < j_end; j += 4u) {
    const uint k0 = idx_row[j];
    const uint k1 = idx_row[j + 1u];
    const uint k2 = idx_row[j + 2u];
    const uint k3 = idx_row[j + 3u];
    const float x0 = float(val_row[j]) * float(scales[(size_t)k0 * n_groups + g_out]);
    const float x1 = float(val_row[j + 1u]) * float(scales[(size_t)k1 * n_groups + g_out]);
    const float x2 = float(val_row[j + 2u]) * float(scales[(size_t)k2 * n_groups + g_out]);
    const float x3 = float(val_row[j + 3u]) * float(scales[(size_t)k3 * n_groups + g_out]);
    const float w0 = float(W[(size_t)k0 * p.N + col]);
    const float w1 = float(W[(size_t)k1 * p.N + col]);
    const float w2 = float(W[(size_t)k2 * p.N + col]);
    const float w3 = float(W[(size_t)k3 * p.N + col]);
    acc = fma(x0, w0, acc);
    acc = fma(x1, w1, acc);
    acc = fma(x2, w2, acc);
    acc = fma(x3, w3, acc);
  }
  for (; j < j_end; ++j) {
    const uint k = idx_row[j];
    const float xv = float(val_row[j]);
    const float sc = float(scales[(size_t)k * n_groups + g_out]);
    const float wv = float(W[(size_t)k * p.N + col]);
    acc = fma(xv * sc, wv, acc);
  }

  threadgroup float partial[4][64];
  partial[slice][c] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (slice == 0u) {
    const float total = (partial[0][c] + partial[1][c]) + (partial[2][c] + partial[3][c]);
    device bfloat* dst = Y + (size_t)row * p.N + col;
    *dst = (p.add_res != 0u) ? bfloat(float(*dst) + total) : bfloat(total);
  }
}

// ============================================================================
// 5. Neuron-Major Q8 NAX Prefill GEMM (rows >= 17, NT=64 = 2x32 NAX sharing X*scale)
//    Reads W[K, N] directly without transpose (transpose_b = false)!
//    Grid: ((M + 31) / 32, N / 64, 1) of 128 threads (4 simdgroups, SK=4).
// ============================================================================
kernel void q8_nm_nax_32(const device bfloat* X [[buffer(0)]],
                         const device int8_t* W [[buffer(1)]],
                         const device bfloat* scales [[buffer(2)]],
                         device bfloat* Y [[buffer(3)]],
                         constant SparseNmParams& p [[buffer(4)]],
                         uint2 grp [[threadgroup_position_in_grid]],
                         uint slice [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr int ROWS = 32;
  constexpr int RUNS = 4;   // 32 / 8
  constexpr int GS = 64;
  constexpr int SK = 4;

  const int row0 = (int)grp.x * ROWS;
  const int end_row = min(row0 + ROWS, (int)p.rows);
  const uint g_out = grp.y;
  const int n_base = (int)(g_out * 64u);
  if (row0 >= end_row || n_base >= (int)p.N) return;

  const int G = (int)(p.K >> 6);
  const int n_groups = (int)(p.N >> 6);
  const int first = G * (int)slice / SK;
  const int last  = G * (int)(slice + 1) / SK;

  // Stage pre-scaled X_tile [SK][32][64] in threadgroup memory (16 KiB total, 4 KiB/simdgroup)
  threadgroup bfloat x_sh[SK][ROWS * GS];
  threadgroup bfloat* xs_tg = x_sh[slice];

  constexpr auto desc = matmul2d_descriptor(16, 32, GS, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> ta0(xs_tg, dextents<int32_t, 2>(GS, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> ta1(xs_tg + 16 * GS, dextents<int32_t, 2>(GS, 16));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b_dummy((device int8_t*)W, dextents<int32_t, 2>(p.N, p.K));
  auto P0 = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(b_dummy), float>();

  const auto home = P0.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];

  // Two 32-col halves: lo = n_base + [0..31], hi = n_base + [32..63]
  // Each half has RUNS=4, SETS=2, 4 vals = 32 floats
  float C_lo[32];
  float C_hi[32];
  Q8_UNROLL for (int i = 0; i < 32; i++) { C_lo[i] = 0.0f; C_hi[i] = 0.0f; }

  const int m_cnt = end_row - row0;
  for (int g = first; g < last; g++) {
    const int k0 = g * GS;
    // Load 64 scales for k0..k0+63 (2 per lane)
    const float sc0 = float(scales[(size_t)(k0 + (int)lane) * n_groups + g_out]);
    const float sc1 = float(scales[(size_t)(k0 + (int)lane + 32) * n_groups + g_out]);
    for (int m = 0; m < ROWS; m++) {
      if (m < m_cnt) {
        const device bfloat* xr = X + (size_t)(row0 + m) * p.K + k0;
        const float v0 = float(xr[lane]);
        const float v1 = float(xr[lane + 32u]);
        const float a0 = (v0 > 0.0f) ? (v0 * v0 * sc0) : 0.0f;
        const float a1 = (v1 > 0.0f) ? (v1 * v1 * sc1) : 0.0f;
        xs_tg[m * GS + lane] = bfloat(a0);
        xs_tg[m * GS + lane + 32u] = bfloat(a1);
      } else {
        xs_tg[m * GS + lane] = bfloat(0.0f);
        xs_tg[m * GS + lane + 32u] = bfloat(0.0f);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Slice B [k0..k0+63, n_base..n_base+31] and [k0..k0+63, n_base+32..n_base+63]
    auto b_lo = b_dummy.slice(n_base, k0);
    auto b_hi = b_dummy.slice(n_base + 32, k0);

    // Part 0 (rows 0..15)
    op.run(ta0, b_lo, P0);
    Q8_UNROLL for (int s = 0; s < 2; s++) Q8_UNROLL for (int j = 0; j < 4; j++) {
      C_lo[q8_accIdx(0, s, j)] += P0[q8_opPlace(0, s, j)];
      C_lo[q8_accIdx(1, s, j)] += P0[q8_opPlace(1, s, j)];
    }
    op.run(ta0, b_hi, P0);
    Q8_UNROLL for (int s = 0; s < 2; s++) Q8_UNROLL for (int j = 0; j < 4; j++) {
      C_hi[q8_accIdx(0, s, j)] += P0[q8_opPlace(0, s, j)];
      C_hi[q8_accIdx(1, s, j)] += P0[q8_opPlace(1, s, j)];
    }
    // Part 1 (rows 16..31)
    if (m_cnt > 16) {
      op.run(ta1, b_lo, P0);
      Q8_UNROLL for (int s = 0; s < 2; s++) Q8_UNROLL for (int j = 0; j < 4; j++) {
        C_lo[q8_accIdx(2, s, j)] += P0[q8_opPlace(0, s, j)];
        C_lo[q8_accIdx(3, s, j)] += P0[q8_opPlace(1, s, j)];
      }
      op.run(ta1, b_hi, P0);
      Q8_UNROLL for (int s = 0; s < 2; s++) Q8_UNROLL for (int j = 0; j < 4; j++) {
        C_hi[q8_accIdx(2, s, j)] += P0[q8_opPlace(0, s, j)];
        C_hi[q8_accIdx(3, s, j)] += P0[q8_opPlace(1, s, j)];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Ensure all simdgroups finish reading x_sh[slice] before aliasing x_sh as float reduction scratch!
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce across SK=4 simdgroups reusing x_sh as float buffer (16 KiB = 4096 floats, need 3*32*32=3072!)
  threadgroup float* red = (threadgroup float*)x_sh;
  // Pass 1: C_lo
  if (slice > 0) {
    Q8_UNROLL for (int i = 0; i < 32; i++) red[((slice - 1) * 32 + i) * 32 + lane] = C_lo[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice == 0) {
    Q8_UNROLL for (int i = 0; i < 32; i++) {
      float v = C_lo[i];
      Q8_UNROLL for (int s = 1; s < SK; s++) v += red[((s - 1) * 32 + i) * 32 + lane];
      C_lo[i] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Pass 2: C_hi
  if (slice > 0) {
    Q8_UNROLL for (int i = 0; i < 32; i++) red[((slice - 1) * 32 + i) * 32 + lane] = C_hi[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice == 0) {
    Q8_UNROLL for (int i = 0; i < 32; i++) {
      float v = C_hi[i];
      Q8_UNROLL for (int s = 1; s < SK; s++) v += red[((s - 1) * 32 + i) * 32 + lane];
      C_hi[i] = v;
    }
    Q8_UNROLL for (int k = 0; k < RUNS; k++) {
      const int row = row0 + (k / 2) * 16 + (k & 1) * 8 + r0;
      if (row < end_row) {
        Q8_UNROLL for (int s = 0; s < 2; s++) Q8_UNROLL for (int j = 0; j < 4; j++) {
          const int col_lo = n_base + c0 + 16 * s + j;
          const int col_hi = col_lo + 32;
          if (col_lo < (int)p.N) {
            device bfloat* d = Y + (size_t)row * p.N + col_lo;
            const float val = C_lo[q8_accIdx(k, s, j)];
            *d = (p.add_res != 0u) ? bfloat(float(*d) + val) : bfloat(val);
          }
          if (col_hi < (int)p.N) {
            device bfloat* d = Y + (size_t)row * p.N + col_hi;
            const float val = C_hi[q8_accIdx(k, s, j)];
            *d = (p.add_res != 0u) ? bfloat(float(*d) + val) : bfloat(val);
          }
        }
      }
    }
  }
}

// ============================================================================
// 6. Metal 4 NAX BF16 Prefill GEMM (rows >= 16, 32-row x 32-col NAX tiles!)
//    Grid: ((M + 31) / 32, (N + 31) / 32, 1) of 128 threads (4 simdgroups).
// ============================================================================
kernel void bf16_nax_32(const device bfloat* X [[buffer(0)]],
                        const device bfloat* W [[buffer(1)]],
                        device bfloat* Y [[buffer(2)]],
                        constant Q8Params& p [[buffer(3)]],
                        uint2 grp [[threadgroup_position_in_grid]],
                        uint slice [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr int ROWS = 32;
  constexpr int RUNS = 4;
  constexpr int GS = 64;
  constexpr int NT = 32;
  constexpr int SK = 4;

  const int row0 = (int)grp.x * ROWS;
  const int end_row = min(row0 + ROWS, p.M);
  const int n0 = (int)grp.y * NT;
  if (row0 >= end_row || n0 >= p.N) return;

  const int G = p.K / GS;
  const int first = G * (int)slice / SK;
  const int last  = G * (int)(slice + 1) / SK;

  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ws((device bfloat*)W, dextents<int32_t, 2>(p.K, p.N));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto P  = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(ws), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];

  float C[32];
  Q8_UNROLL for (int i = 0; i < 32; i++) C[i] = 0.0f;

  for (int g = first; g < last; g++) {
    auto b = ws.slice(g * GS, n0);
    Q8_UNROLL for (int part = 0; part < 2; part++) {
      if (row0 + part * 16 >= end_row) break;
      auto a = xs.slice(g * GS, row0 + part * 16);
      LX.load(a);
      op.run(LX, b, P);
      Q8_UNROLL for (int s = 0; s < 2; s++) Q8_UNROLL for (int j = 0; j < 4; j++) {
        C[q8_accIdx(part * 2, s, j)] += P[q8_opPlace(0, s, j)];
        C[q8_accIdx(part * 2 + 1, s, j)] += P[q8_opPlace(1, s, j)];
      }
    }
  }

  threadgroup float partial[(SK - 1) * 32 * 32];
  if (slice > 0) {
    Q8_UNROLL for (int i = 0; i < 32; i++) partial[((slice - 1) * 32 + i) * 32 + lane] = C[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice == 0) {
    Q8_UNROLL for (int k = 0; k < RUNS; k++) {
      const int row = row0 + (k / 2) * 16 + (k & 1) * 8 + r0;
      if (row < end_row) {
        Q8_UNROLL for (int s = 0; s < 2; s++) Q8_UNROLL for (int j = 0; j < 4; j++) {
          const int col = n0 + c0 + 16 * s + j;
          if (col < p.N) {
            float v = C[q8_accIdx(k, s, j)];
            Q8_UNROLL for (int sl = 1; sl < SK; sl++) v += partial[((sl - 1) * 32 + q8_accIdx(k, s, j)) * 32 + lane];
            device bfloat* dst = Y + (size_t)row * p.N + col;
            *dst = (p.add_res != 0) ? bfloat(float(*dst) + v) : bfloat(v);
          }
        }
      }
    }
  }
}

// ============================================================================
// 5. Metal 4 NAX Symmetric Q6_g64 GEMM (NT=32, GS=64, zero bias / zero SUMS)
//    Block layout (1600 bytes per 32x64 tile = 100 x 16B, -24.24% vs Q8_g64):
//      [0    .. 1024): lo4 [32 rows x 32 B]: 4 chunk pairs (l0, l1) of 4-bit low nibbles
//                      for u = clamp(round(w / s), -31, 31) + 32 in [1..63].
//                      l0 byte k = lo[k] | (lo[k+4] << 4); l1 byte k = lo[k+8] | (lo[k+12] << 4)
//      [1024 .. 1536): hi2 [32 rows x 16 B]: 4 uints (h) per row:
//                      h byte k = hi[k] | (hi[k+4] << 2) | (hi[k+8] << 4) | (hi[k+12] << 6)
//      [1536 .. 1600): scales [32 x bfloat] (max_abs / 31.0)
//    SWAR unpack: (u + 0x60606060u) ^ 0x80808080u maps [0..63] -> exact signed int8 [-32..31]
//    with ZERO cross-lane borrow, 100% coalesced 128B device reads, and union TGEM <= 16 KiB!
// ============================================================================
constant constexpr int Q6_LO_BYTES = Q8_NT * (Q8_GS / 2);     // 1024 B
constant constexpr int Q6_HI_BYTES = Q8_NT * (Q8_GS / 4);     // 512 B
constant constexpr int Q6_CODES    = Q6_LO_BYTES + Q6_HI_BYTES; // 1536 B
constant constexpr int Q6_BLOCK    = Q6_CODES + Q8_NT * 2;    // 1600 B

template <int SK_V, int CHUNK>
union Q6NaxTg {
  int8_t sm_b[SK_V][Q8_NT * Q8_GS];
  float  partial[(SK_V - 1) * CHUNK * 32];
};

template <int ROWS, int SK_V = Q8_SK>
kernel void q6_nax_kernel(const device bfloat* X [[buffer(0)]],
                          const device uchar* W [[buffer(1)]],
                          device bfloat* Y [[buffer(2)]],
                          constant Q8Params& p [[buffer(3)]],
                          uint2 grp [[threadgroup_position_in_grid]],
                          uint slice [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  constexpr int RUNS = ROWS / 8;
  constexpr int VALUES = RUNS * Q8_SETS * 4;
  constexpr int CHUNK = (VALUES > 32) ? (VALUES / 2) : VALUES;

  const uint m_tile = grp.x;
  const uint tile = p.tile_first + grp.y;
  const int row0 = p.first_row + (int)m_tile * ROWS;
  const int end_row = min(row0 + ROWS, p.first_row + p.M);
  if (row0 >= end_row) return;

  const device uchar* blocks = W + (size_t)tile * (size_t)p.G * Q6_BLOCK;
  const int first = p.G * (int)slice / SK_V;
  const int last = p.G * (int)(slice + 1) / SK_V;

  threadgroup Q6NaxTg<SK_V, CHUNK> tg;

  constexpr auto desc = matmul2d_descriptor(16, Q8_NT, Q8_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(p.K, end_row));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_tg(tg.sm_b[slice], dextents<int32_t, 2>(Q8_GS, Q8_NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b_tg), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];
  const uint sub_r = lane >> 2;
  const uint pc = lane & 3u;

  float C[VALUES];
  Q8_UNROLL for (int i = 0; i < VALUES; i++) C[i] = 0.0f;

  for (int g = first; g < last; g++) {
    const device uchar* blk = blocks + (size_t)g * Q6_BLOCK;
    const device uint* lo_base = (const device uint*)blk;
    const device uint* hi_base = (const device uint*)(blk + Q6_LO_BYTES);
    const device bfloat* sc_ptr = (const device bfloat*)(blk + Q6_CODES);

    // Coalesced 128B device reads + 4-way SWAR unpack into simdgroup's private 2 KiB sm_b slice
    Q8_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
      uint r = rb * 8u + sub_r;
      uint l0 = lo_base[r * 8u + pc * 2u];
      uint l1 = lo_base[r * 8u + pc * 2u + 1u];
      uint h  = hi_base[r * 4u + pc];
      uint u0 = (l0 & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
      uint u1 = ((l0 >> 4) & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
      uint u2 = (l1 & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
      uint u3 = ((l1 >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
      threadgroup char4* dst4 = (threadgroup char4*)(tg.sm_b[slice] + r * 64u + pc * 16u);
      dst4[0] = as_type<char4>((u0 + 0x60606060u) ^ 0x80808080u);
      dst4[1] = as_type<char4>((u1 + 0x60606060u) ^ 0x80808080u);
      dst4[2] = as_type<char4>((u2 + 0x60606060u) ^ 0x80808080u);
      dst4[3] = as_type<char4>((u3 + 0x60606060u) ^ 0x80808080u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float scale[Q8_SETS][4];
    Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
      Q8_UNROLL for (int j = 0; j < 4; j++) {
        scale[s][j] = float(sc_ptr[c0 + 16 * s + j]);
      }
    }

    Q8_UNROLL for (int part = 0; part < RUNS / 2; part++) {
      if (row0 + part * 16 >= end_row) break;
      auto a = xs.slice(g * Q8_GS, row0 + part * 16);
      LX.load(a);
      op.run(LX, b_tg, P);
      Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
        Q8_UNROLL for (int j = 0; j < 4; j++) {
          C[q8_accIdx(part * 2, s, j)] = fma(scale[s][j], P[q8_opPlace(0, s, j)], C[q8_accIdx(part * 2, s, j)]);
          C[q8_accIdx(part * 2 + 1, s, j)] = fma(scale[s][j], P[q8_opPlace(1, s, j)], C[q8_accIdx(part * 2 + 1, s, j)]);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Ensure all simdgroups are finished with tg.sm_b before reusing union for tg.partial
  threadgroup_barrier(mem_flags::mem_threadgroup);

  Q8_UNROLL for (int base = 0; base < VALUES; base += CHUNK) {
    if (slice > 0) {
      Q8_UNROLL for (int i = 0; i < CHUNK; i++) {
        tg.partial[((slice - 1) * CHUNK + i) * 32 + lane] = C[base + i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice == 0) {
      Q8_UNROLL for (int i = 0; i < CHUNK; i++) {
        float v = C[base + i];
        if (SK_V == 8) {
          float p1 = tg.partial[(0 * CHUNK + i) * 32 + lane];
          float p2 = tg.partial[(1 * CHUNK + i) * 32 + lane];
          float p3 = tg.partial[(2 * CHUNK + i) * 32 + lane];
          float p4 = tg.partial[(3 * CHUNK + i) * 32 + lane];
          float p5 = tg.partial[(4 * CHUNK + i) * 32 + lane];
          float p6 = tg.partial[(5 * CHUNK + i) * 32 + lane];
          float p7 = tg.partial[(6 * CHUNK + i) * 32 + lane];
          v = ((v + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        } else {
          Q8_UNROLL for (int s = 1; s < SK_V; s++) {
            v += tg.partial[((s - 1) * CHUNK + i) * 32 + lane];
          }
        }
        C[base + i] = v;
      }
    }
    if (base + CHUNK < VALUES) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (slice == 0) {
    const int n0 = (int)tile * Q8_NT + c0;
    Q8_UNROLL for (int k = 0; k < RUNS; k++) {
      const int row = row0 + (k / 2) * 16 + (k & 1) * 8 + r0;
      if (row < end_row) {
        Q8_UNROLL for (int s = 0; s < Q8_SETS; s++) {
          const int col_base = n0 + 16 * s;
          Q8_UNROLL for (int j = 0; j < 4; j++) {
            const int col = col_base + j;
            if (col < p.N) {
              device bfloat* dst = Y + (size_t)row * p.N + col;
              const float val = C[q8_accIdx(k, s, j)];
              *dst = (p.add_res != 0) ? bfloat(float(*dst) + val) : bfloat(val);
            }
          }
        }
      }
    }
  }
}

template [[host_name("q6_nax_16")]] kernel void q6_nax_kernel<16, 4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);
template [[host_name("q6_nax_16_sk8")]] kernel void q6_nax_kernel<16, 8>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);
template [[host_name("q6_nax_32")]] kernel void q6_nax_kernel<32, 4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);
template [[host_name("q6_nax_64")]] kernel void q6_nax_kernel<64, 4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);

// ============================================================================
// 5b. SiOQ v0.8 A8 (INT8 x INT8 -> INT32) Metal 4.1 NAX Q6_g64 Prefill GEMM
//     (`ml-explore/mlx #4802` + `DankAttn #10`: 0 GiB extra RAM, zero repack!)
//     Dynamically quantizes X per-row per GS=64 group to int8_t inside TGEM and
//     runs hardware INT8 x INT8 -> INT32 NAX matmul2d(16, 32, 64).
//     Layout-agnostic cooperative tensor indexing + union TGEM (<= 16 KiB).
// ============================================================================
template <int SK_V>
struct Q6A8Work {
  int8_t sm_b[SK_V][Q8_NT * Q8_GS];   // 4 * 2 KiB = 8 KiB
  int8_t sm_a[SK_V][16 * Q8_GS];      // 4 * 1 KiB = 4 KiB
  float  sm_xsc[SK_V][16];            // 256 B
};

template <int ROWS, int SK_V>
union Q6A8Tg {
  Q6A8Work<SK_V> w;
  float out[ROWS * Q8_NT];            // 32*32*4 = 4 KiB or 64*32*4 = 8 KiB
  float red[SK_V][16 * Q8_NT];        // 4 * 512 * 4 = 8 KiB (reduces 16 rows at a time!)
};

template <int ROWS, int SK_V = Q8_SK>
kernel void q6_nax_a8_kernel(const device bfloat* X [[buffer(0)]],
                             const device uchar* W [[buffer(1)]],
                             device bfloat* Y [[buffer(2)]],
                             constant Q8Params& p [[buffer(3)]],
                             uint2 grp [[threadgroup_position_in_grid]],
                             uint slice [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  constexpr int PARTS = ROWS / 16;
  const uint m_tile = grp.x;
  const uint tile = p.tile_first + grp.y;
  const int row0 = p.first_row + (int)m_tile * ROWS;
  const int end_row = min(row0 + ROWS, p.first_row + p.M);
  if (row0 >= end_row) return;

  const device uchar* blocks = W + (size_t)tile * (size_t)p.G * Q6_BLOCK;
  const int first = p.G * (int)slice / SK_V;
  const int last = p.G * (int)(slice + 1) / SK_V;

  threadgroup Q6A8Tg<ROWS, SK_V> tg;

  constexpr auto desc = matmul2d_descriptor(16, Q8_NT, Q8_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_tg(tg.w.sm_a[slice], dextents<int32_t, 2>(Q8_GS, 16));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_tg(tg.w.sm_b[slice], dextents<int32_t, 2>(Q8_GS, Q8_NT));

  auto acc0 = op.template get_destination_cooperative_tensor<decltype(a_tg), decltype(b_tg), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(a_tg), decltype(b_tg), float>();
  auto acc2 = op.template get_destination_cooperative_tensor<decltype(a_tg), decltype(b_tg), float>();
  auto acc3 = op.template get_destination_cooperative_tensor<decltype(a_tg), decltype(b_tg), float>();
  Q8_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
    acc0[i] = 0.0f;
    if (PARTS >= 2) acc1[i] = 0.0f;
    if (PARTS >= 3) acc2[i] = 0.0f;
    if (PARTS >= 4) acc3[i] = 0.0f;
  }

  const uint sub_r = lane >> 2;
  const uint pc = lane & 3u;
  threadgroup int8_t* my_a = tg.w.sm_a[slice];
  threadgroup float* my_xsc = tg.w.sm_xsc[slice];

  for (int g = first; g < last; g++) {
    const device uchar* blk = blocks + (size_t)g * Q6_BLOCK;
    const device uint* lo_base = (const device uint*)blk;
    const device uint* hi_base = (const device uint*)(blk + Q6_LO_BYTES);
    const device bfloat* sc_ptr = (const device bfloat*)(blk + Q6_CODES);

    Q8_UNROLL for (uint rb = 0u; rb < 4u; ++rb) {
      uint r = rb * 8u + sub_r;
      uint l0 = lo_base[r * 8u + pc * 2u];
      uint l1 = lo_base[r * 8u + pc * 2u + 1u];
      uint h  = hi_base[r * 4u + pc];
      uint u0 = (l0 & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
      uint u1 = ((l0 >> 4) & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
      uint u2 = (l1 & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
      uint u3 = ((l1 >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
      threadgroup char4* dst4 = (threadgroup char4*)(tg.w.sm_b[slice] + r * 64u + pc * 16u);
      dst4[0] = as_type<char4>((u0 + 0x60606060u) ^ 0x80808080u);
      dst4[1] = as_type<char4>((u1 + 0x60606060u) ^ 0x80808080u);
      dst4[2] = as_type<char4>((u2 + 0x60606060u) ^ 0x80808080u);
      dst4[3] = as_type<char4>((u3 + 0x60606060u) ^ 0x80808080u);
    }

    Q8_UNROLL for (int part = 0; part < PARTS; part++) {
      const int pr0 = row0 + part * 16;
      if (pr0 >= end_row) break;
      const int m_cnt = min(16, end_row - pr0);
      for (int m = 0; m < 16; m++) {
        threadgroup int8_t* arow = my_a + m * Q8_GS;
        if (m < m_cnt) {
          const device bfloat* xr = X + (size_t)(pr0 + m) * p.K + g * Q8_GS;
          float v0 = float(xr[lane]);
          float v1 = float(xr[lane + 32u]);
          float amax = simd_max(max(fabs(v0), fabs(v1)));
          if (amax > 0.0f) {
            float sc = amax / 127.0f;
            float inv = 127.0f / amax;
            arow[lane]       = int8_t(clamp(rint(v0 * inv), -127.0f, 127.0f));
            arow[lane + 32u] = int8_t(clamp(rint(v1 * inv), -127.0f, 127.0f));
            if (lane == 0u) my_xsc[m] = sc;
          } else {
            arow[lane] = 0;
            arow[lane + 32u] = 0;
            if (lane == 0u) my_xsc[m] = 0.0f;
          }
        } else {
          arow[lane] = 0;
          arow[lane + 32u] = 0;
          if (lane == 0u) my_xsc[m] = 0.0f;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      auto c_coop = op.template get_destination_cooperative_tensor<decltype(a_tg), decltype(b_tg), int32_t>();
      op.run(a_tg, b_tg, c_coop);

      Q8_UNROLL for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
          auto idx = c_coop.get_multidimensional_index(i);
          float sc_eff = float(sc_ptr[idx[0]]) * my_xsc[idx[1]];
          if (part == 0) acc0[i] = fma(float(c_coop[i]), sc_eff, acc0[i]);
          else if (part == 1) acc1[i] = fma(float(c_coop[i]), sc_eff, acc1[i]);
          else if (part == 2) acc2[i] = fma(float(c_coop[i]), sc_eff, acc2[i]);
          else acc3[i] = fma(float(c_coop[i]), sc_eff, acc3[i]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Reduce across SK_V simdgroups one 16-row part at a time via tg.red[SK_V][16 * 32]
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tPart(tg.red[slice], dextents<int32_t, 2>(Q8_NT, 16));
  const int n0 = (int)tile * Q8_NT;
  Q8_UNROLL for (int part = 0; part < PARTS; part++) {
    const int pr0 = row0 + part * 16;
    if (pr0 >= end_row) break;
    if (part == 0) acc0.store(tPart);
    else if (part == 1) acc1.store(tPart);
    else if (part == 2) acc2.store(tPart);
    else acc3.store(tPart);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All SK_V simdgroups cooperatively reduce & write 16 rows x 32 cols!
    const int m_cnt = min(16, end_row - pr0);
    for (int m = (int)slice; m < m_cnt; m += SK_V) {
      const int col = n0 + (int)lane;
      if (col < p.N) {
        float v = tg.red[0][m * Q8_NT + lane];
        Q8_UNROLL for (int s = 1; s < SK_V; s++) v += tg.red[s][m * Q8_NT + lane];
        device bfloat* dst = Y + (size_t)(pr0 + m) * p.N + col;
        *dst = (p.add_res != 0) ? bfloat(float(*dst) + v) : bfloat(v);
      }
    }
    if (part + 1 < PARTS) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template [[host_name("q6_nax_a8_32")]] kernel void q6_nax_a8_kernel<32, 4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);
template [[host_name("q6_nax_a8_64")]] kernel void q6_nax_a8_kernel<64, 4>(
    const device bfloat*, const device uchar*, device bfloat*, constant Q8Params&, uint2, uint, uint);

// ============================================================================
// 5c. SiOQ v0.8 Zero-Skip INT8 x INT8 -> INT32 NAX Neuron-Major Q8 Shared Down
//     (sh_dn: attacks 567 ms = 9.1% of pp2048; 0 GiB extra RAM, zero repack!)
//     Uses 8 simdgroups (256 threads) cooperative 32x64x64 INT8 NAX + active-K skip!
//     Grid: ((M + 31) / 32, N / 64, 1) of 256 threads (8 simdgroups).
// ============================================================================
kernel void q8_nm_nax_i8_32(const device bfloat* X [[buffer(0)]],
                            const device int8_t* W [[buffer(1)]],
                            const device bfloat* scales [[buffer(2)]],
                            device bfloat* Y [[buffer(3)]],
                            constant SparseNmParams& p [[buffer(4)]],
                            uint2 grp [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint ROWS = 32u;
  constexpr uint GS = 64u;
  const uint row0 = grp.x * ROWS;
  const uint end_row = min(row0 + ROWS, p.rows);
  const uint g_out = grp.y;
  const uint n_base = g_out * 64u;
  if (row0 >= end_row || n_base >= p.N) return;

  const uint G = p.K >> 6;
  const uint n_groups = p.N >> 6;
  const uint m_cnt = end_row - row0;

  threadgroup int8_t sm_a[ROWS * GS];      // 2 KiB
  threadgroup int8_t sm_b[GS * 64u];       // 4 KiB
  threadgroup float  sm_asc[ROWS];         // 128 B
  threadgroup float  tg_out[ROWS * 64u];   // 8 KiB
  threadgroup atomic_uint tg_nz_lo[2];
  threadgroup atomic_uint tg_nz_hi[2];

  if (tid == 0u) {
    atomic_store_explicit(&tg_nz_lo[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_nz_hi[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_nz_lo[1], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_nz_hi[1], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(64, 32));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(sm_b, dextents<int32_t, 2>(64, 64));

  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  Q8_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  for (uint g = 0u; g < G; ++g) {
    const uint k0 = g * GS;
    const uint cur = g & 1u;
    const uint nxt = cur ^ 1u;
    if (tid == 0u) {
      atomic_store_explicit(&tg_nz_lo[nxt], 0u, memory_order_relaxed);
      atomic_store_explicit(&tg_nz_hi[nxt], 0u, memory_order_relaxed);
    }

    const float sc0 = float(scales[size_t(k0 + uint(lane)) * n_groups + g_out]);
    const float sc1 = float(scales[size_t(k0 + uint(lane) + 32u) * n_groups + g_out]);
    bool any_lo = false;
    bool any_hi = false;

    for (uint m = uint(sg); m < ROWS; m += 8u) {
      threadgroup int8_t* arow = sm_a + m * GS;
      if (m < m_cnt) {
        const device bfloat* xr = X + size_t(row0 + m) * p.K + k0;
        const float v0 = float(xr[lane]);
        const float v1 = float(xr[lane + 32u]);
        const float a0 = (v0 > 0.0f) ? (v0 * v0 * sc0) : 0.0f;
        const float a1 = (v1 > 0.0f) ? (v1 * v1 * sc1) : 0.0f;
        const float amax = simd_max(max(fabs(a0), fabs(a1)));
        if (amax > 0.0f) {
          const float asc = amax / 127.0f;
          const float inv = 127.0f / amax;
          const int8_t q0 = int8_t(clamp(rint(a0 * inv), -127.0f, 127.0f));
          const int8_t q1 = int8_t(clamp(rint(a1 * inv), -127.0f, 127.0f));
          arow[lane]       = q0;
          arow[lane + 32u] = q1;
          if (lane == 0u) sm_asc[m] = asc;
          if (q0 != 0) any_lo = true;
          if (q1 != 0) any_hi = true;
        } else {
          arow[lane] = 0;
          arow[lane + 32u] = 0;
          if (lane == 0u) sm_asc[m] = 0.0f;
        }
      } else {
        arow[lane] = 0;
        arow[lane + 32u] = 0;
        if (lane == 0u) sm_asc[m] = 0.0f;
      }
    }

    uint m_lo = simd_or(any_lo ? (1u << lane) : 0u);
    uint m_hi = simd_or(any_hi ? (1u << lane) : 0u);
    if (lane == 0u) {
      if (m_lo != 0u) atomic_fetch_or_explicit(&tg_nz_lo[cur], m_lo, memory_order_relaxed);
      if (m_hi != 0u) atomic_fetch_or_explicit(&tg_nz_hi[cur], m_hi, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nz_lo = atomic_load_explicit(&tg_nz_lo[cur], memory_order_relaxed);
    uint nz_hi = atomic_load_explicit(&tg_nz_hi[cur], memory_order_relaxed);
    if ((nz_lo | nz_hi) == 0u) continue;

    // Coalesced 64-byte load ONLY for active neurons kk!
    for (uint kk = uint(sg); kk < 64u; kk += 8u) {
      bool is_nz = ((kk < 32u) ? ((nz_lo >> kk) & 1u) : ((nz_hi >> (kk - 32u)) & 1u)) != 0u;
      if (!is_nz) continue;
      const device char2* wp = reinterpret_cast<const device char2*>(W + size_t(k0 + kk) * p.N + n_base);
      threadgroup char2* dst = reinterpret_cast<threadgroup char2*>(sm_b + kk * 64u);
      dst[lane] = wp[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, c_coop);
    Q8_UNROLL for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
      if (c_coop.is_valid_element(i)) {
        auto idx = c_coop.get_multidimensional_index(i);
        if (uint(idx[1]) < m_cnt) {
          acc[i] = fma(float(c_coop[i]), sm_asc[uint(idx[1])], acc[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg_out, dextents<int32_t, 2>(64, 32));
  acc.store(tOut);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint m = uint(sg); m < m_cnt; m += 8u) {
    const uint c0 = n_base + uint(lane);
    const uint c1 = c0 + 32u;
    if (c0 < p.N) {
      device bfloat* d = Y + size_t(row0 + m) * p.N + c0;
      const float val = tg_out[m * 64u + uint(lane)];
      *d = (p.add_res != 0u) ? bfloat(float(*d) + val) : bfloat(val);
    }
    if (c1 < p.N) {
      device bfloat* d = Y + size_t(row0 + m) * p.N + c1;
      const float val = tg_out[m * 64u + uint(lane) + 32u];
      *d = (p.add_res != 0u) ? bfloat(float(*d) + val) : bfloat(val);
    }
  }
}
