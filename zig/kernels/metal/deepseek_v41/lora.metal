// DeepSeek-V4.1 runtime PEFT LoRA overlay on Metal: y += scale * (x @ A^T) @ B^T in fp32 -> bf16/f32.
// Supports per-row activation via `row_mask` (bit r = 1 for decode rows with LoRA active; 0xFFFFFFFF for all rows).
#include <metal_stdlib>
using namespace metal;

struct TfDsv41LoraArgs {
  uint K;
  uint N;
  uint R;
  uint rank;
  float scale;
  uint row_mask;
};

// Stage 1: H[row, j] = sum_{k=0..K-1} float(X[row, k]) * float(A[j, k]).
// 4-rank tiled + BF16 A storage (halves LoRA weight DRAM & 4x fewer X reads, exact FP32 accumulation!).
// Grid: ((rank + 3) / 4, R) threadgroups of 128 threads (4 simdgroups).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_lora_a(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* A [[buffer(1)]],
    device float* H [[buffer(2)]],
    constant TfDsv41LoraArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint j0 = tg.x * 4u;
  const uint row = tg.y;
  if (j0 >= a.rank || row >= a.R) return;
  const uint nj = min(4u, a.rank - j0);
  if (a.row_mask != 0xFFFFFFFFu && ((a.row_mask >> row) & 1u) == 0u) {
    if (tid < nj) H[ulong(row) * a.rank + j0 + tid] = 0.0f;
    return;
  }
  const device bfloat* xrow = X + ulong(row) * a.K;
  const uint k4 = a.K / 4;
  const device bfloat4* x4 = (const device bfloat4*)xrow;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const device bfloat4* a4_0 = (const device bfloat4*)(A + ulong(j0 + 0u) * a.K);
  const device bfloat4* a4_1 = (const device bfloat4*)(A + ulong(j0 + (nj > 1u ? 1u : 0u)) * a.K);
  const device bfloat4* a4_2 = (const device bfloat4*)(A + ulong(j0 + (nj > 2u ? 2u : 0u)) * a.K);
  const device bfloat4* a4_3 = (const device bfloat4*)(A + ulong(j0 + (nj > 3u ? 3u : 0u)) * a.K);
  for (uint i = tid; i < k4; i += 128) {
    const float4 xv = float4(x4[i]);
    const float4 av0 = float4(a4_0[i]);
    acc[0] = fma(xv.w, av0.w, fma(xv.z, av0.z, fma(xv.y, av0.y, fma(xv.x, av0.x, acc[0]))));
    if (nj > 1u) {
      const float4 av1 = float4(a4_1[i]);
      acc[1] = fma(xv.w, av1.w, fma(xv.z, av1.z, fma(xv.y, av1.y, fma(xv.x, av1.x, acc[1]))));
    }
    if (nj > 2u) {
      const float4 av2 = float4(a4_2[i]);
      acc[2] = fma(xv.w, av2.w, fma(xv.z, av2.z, fma(xv.y, av2.y, fma(xv.x, av2.x, acc[2]))));
    }
    if (nj > 3u) {
      const float4 av3 = float4(a4_3[i]);
      acc[3] = fma(xv.w, av3.w, fma(xv.z, av3.z, fma(xv.y, av3.y, fma(xv.x, av3.x, acc[3]))));
    }
  }
  for (uint k = k4 * 4 + tid; k < a.K; k += 128) {
    const float xv = float(xrow[k]);
    for (uint r = 0u; r < nj; ++r) acc[r] = fma(xv, float(A[ulong(j0 + r) * a.K + k]), acc[r]);
  }
  threadgroup float partials[4][4];
  for (uint r = 0u; r < 4u; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0) partials[r][sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < nj) {
    H[ulong(row) * a.rank + j0 + tid] = (partials[tid][0] + partials[tid][1]) + (partials[tid][2] + partials[tid][3]);
  }
}

// Stage 2: Y[row, col] = T(float(Y[row, col]) + scale * sum_{j=0..rank-1} H[row, j] * float(B[j, col])).
// BF16 B storage (halves LoRA weight DRAM, fits in M3 Ultra SLC) + vectorized 4-col coalesced RMW!
// Grid: (((N / 4) + 255) / 256, R) threadgroups of 256 threads (N % 4 == 0).
template <typename T, typename T4>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_lora_b_add(
    const device float* H [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device T* Y [[buffer(2)]],
    constant TfDsv41LoraArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint col4 = gid.x;
  const uint row = gid.y;
  const uint n4 = a.N >> 2;
  if (col4 >= n4 || row >= a.R) return;
  if (a.row_mask != 0xFFFFFFFFu && ((a.row_mask >> row) & 1u) == 0u) return;
  const device float* hrow = H + ulong(row) * a.rank;
  const device bfloat4* B4 = (const device bfloat4*)B;
  float4 sum = float4(0.0f);
  for (uint j = 0; j < a.rank; ++j) {
    sum = fma(float4(hrow[j]), float4(B4[ulong(j) * n4 + col4]), sum);
  }
  const float4 delta = sum * a.scale;
  device T4* Y4 = (device T4*)Y;
  const ulong idx4 = ulong(row) * n4 + col4;
  Y4[idx4] = T4(float4(Y4[idx4]) + delta);
}

template [[host_name("tf_dsv41_lora_b_add_bf16")]] [[kernel]] decltype(tf_dsv41_lora_b_add<bfloat, bfloat4>) tf_dsv41_lora_b_add<bfloat, bfloat4>;
template [[host_name("tf_dsv41_lora_b_add_f32")]] [[kernel]] decltype(tf_dsv41_lora_b_add<float, float4>) tf_dsv41_lora_b_add<float, float4>;
