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

// P13 Fused Dual-Projection Stage A: computes H0 = X @ A0^T and H1 = X @ A1^T in ONE pass over X!
// Eliminates 120 LoRA A launches/step across (wq_a+wkv), (wq_b+ix_wq_b), and (shared_w1+shared_w3) — 0-ULP exact!
// Grid: ((max(rank0, rank1) + 3) / 4, R) threadgroups of 128 threads (4 simdgroups).
struct TfDsv41LoraPairArgs {
  uint K;
  uint R;
  uint rank0;
  uint rank1;
  uint row_mask;
};

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_lora_a_pair(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* A0 [[buffer(1)]],
    const device bfloat* A1 [[buffer(2)]],
    device float* H0 [[buffer(3)]],
    device float* H1 [[buffer(4)]],
    constant TfDsv41LoraPairArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint j0 = tg.x * 4u;
  const uint row = tg.y;
  const uint max_rank = max(a.rank0, a.rank1);
  if (j0 >= max_rank || row >= a.R) return;
  const uint nj0 = j0 < a.rank0 ? min(4u, a.rank0 - j0) : 0u;
  const uint nj1 = j0 < a.rank1 ? min(4u, a.rank1 - j0) : 0u;
  if (a.row_mask != 0xFFFFFFFFu && ((a.row_mask >> row) & 1u) == 0u) {
    if (tid < nj0) H0[ulong(row) * a.rank0 + j0 + tid] = 0.0f;
    if (tid < nj1) H1[ulong(row) * a.rank1 + j0 + tid] = 0.0f;
    return;
  }
  const device bfloat* xrow = X + ulong(row) * a.K;
  const uint k4 = a.K / 4u;
  const device bfloat4* x4 = (const device bfloat4*)xrow;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const device bfloat4* a0_0 = nj0 > 0u ? (const device bfloat4*)(A0 + ulong(j0 + 0u) * a.K) : nullptr;
  const device bfloat4* a0_1 = nj0 > 1u ? (const device bfloat4*)(A0 + ulong(j0 + 1u) * a.K) : a0_0;
  const device bfloat4* a0_2 = nj0 > 2u ? (const device bfloat4*)(A0 + ulong(j0 + 2u) * a.K) : a0_0;
  const device bfloat4* a0_3 = nj0 > 3u ? (const device bfloat4*)(A0 + ulong(j0 + 3u) * a.K) : a0_0;
  const device bfloat4* a1_0 = nj1 > 0u ? (const device bfloat4*)(A1 + ulong(j0 + 0u) * a.K) : nullptr;
  const device bfloat4* a1_1 = nj1 > 1u ? (const device bfloat4*)(A1 + ulong(j0 + 1u) * a.K) : a1_0;
  const device bfloat4* a1_2 = nj1 > 2u ? (const device bfloat4*)(A1 + ulong(j0 + 2u) * a.K) : a1_0;
  const device bfloat4* a1_3 = nj1 > 3u ? (const device bfloat4*)(A1 + ulong(j0 + 3u) * a.K) : a1_0;

  for (uint i = tid; i < k4; i += 128u) {
    const float4 xv = float4(x4[i]);
    if (nj0 > 0u) {
      const float4 v0 = float4(a0_0[i]);
      acc0[0] = fma(xv.w, v0.w, fma(xv.z, v0.z, fma(xv.y, v0.y, fma(xv.x, v0.x, acc0[0]))));
      if (nj0 > 1u) {
        const float4 v1 = float4(a0_1[i]);
        acc0[1] = fma(xv.w, v1.w, fma(xv.z, v1.z, fma(xv.y, v1.y, fma(xv.x, v1.x, acc0[1]))));
      }
      if (nj0 > 2u) {
        const float4 v2 = float4(a0_2[i]);
        acc0[2] = fma(xv.w, v2.w, fma(xv.z, v2.z, fma(xv.y, v2.y, fma(xv.x, v2.x, acc0[2]))));
      }
      if (nj0 > 3u) {
        const float4 v3 = float4(a0_3[i]);
        acc0[3] = fma(xv.w, v3.w, fma(xv.z, v3.z, fma(xv.y, v3.y, fma(xv.x, v3.x, acc0[3]))));
      }
    }
    if (nj1 > 0u) {
      const float4 v0 = float4(a1_0[i]);
      acc1[0] = fma(xv.w, v0.w, fma(xv.z, v0.z, fma(xv.y, v0.y, fma(xv.x, v0.x, acc1[0]))));
      if (nj1 > 1u) {
        const float4 v1 = float4(a1_1[i]);
        acc1[1] = fma(xv.w, v1.w, fma(xv.z, v1.z, fma(xv.y, v1.y, fma(xv.x, v1.x, acc1[1]))));
      }
      if (nj1 > 2u) {
        const float4 v2 = float4(a1_2[i]);
        acc1[2] = fma(xv.w, v2.w, fma(xv.z, v2.z, fma(xv.y, v2.y, fma(xv.x, v2.x, acc1[2]))));
      }
      if (nj1 > 3u) {
        const float4 v3 = float4(a1_3[i]);
        acc1[3] = fma(xv.w, v3.w, fma(xv.z, v3.z, fma(xv.y, v3.y, fma(xv.x, v3.x, acc1[3]))));
      }
    }
  }
  for (uint k = k4 * 4u + tid; k < a.K; k += 128u) {
    const float xv = float(xrow[k]);
    for (uint r = 0u; r < nj0; ++r) acc0[r] = fma(xv, float(A0[ulong(j0 + r) * a.K + k]), acc0[r]);
    for (uint r = 0u; r < nj1; ++r) acc1[r] = fma(xv, float(A1[ulong(j0 + r) * a.K + k]), acc1[r]);
  }

  threadgroup float p0[4][4];
  threadgroup float p1[4][4];
  for (uint r = 0u; r < 4u; ++r) {
    const float s0 = simd_sum(acc0[r]);
    const float s1 = simd_sum(acc1[r]);
    if (lane == 0u) {
      p0[r][sg] = s0;
      p1[r][sg] = s1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < nj0) {
    H0[ulong(row) * a.rank0 + j0 + tid] = (p0[tid][0] + p0[tid][1]) + (p0[tid][2] + p0[tid][3]);
  }
  if (tid < nj1) {
    H1[ulong(row) * a.rank1 + j0 + tid] = (p1[tid][0] + p1[tid][1]) + (p1[tid][2] + p1[tid][3]);
  }
}

// P13 Stacked `_ExpertLoRABank` grouped routed-expert LoRA (1 launch over all R * topk pairs!).
struct TfDsv41LoraExpertBankArgs {
  uint K;
  uint N;
  uint R;
  uint topk;
  uint rank;
  uint num_experts;
  float scale;
  uint row_mask;
};

// Stage A: H[pair, j] = X_act[where[pair], :] @ A_bank[exp_to_bank[ids[pair]], j, :]
// Grid: ((rank + 3) / 4, R * topk) threadgroups of 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_lora_expert_bank_a(
    const device bfloat* X_act [[buffer(0)]],
    const device uint* IDS [[buffer(1)]],
    const device uint* WHERE [[buffer(2)]],
    const device int* EXP_TO_BANK [[buffer(3)]],
    const device bfloat* A_BANK [[buffer(4)]],
    device float* H [[buffer(5)]],
    constant TfDsv41LoraExpertBankArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (a.row_mask == 0u) return;
  const uint j0 = tg.x * 4u;
  const uint pair = tg.y;
  const uint pairs = a.R * a.topk;
  if (j0 >= a.rank || pair >= pairs) return;
  const uint row = pair / a.topk;
  if (a.row_mask != 0xFFFFFFFFu && ((a.row_mask >> row) & 1u) == 0u) return;
  const uint pos = WHERE[pair];
  if (pos == 0xFFFFFFFFu) return;
  const uint exp = IDS[pair];
  if (exp >= a.num_experts) return;
  const int bidx = EXP_TO_BANK[exp];
  if (bidx < 0) return;

  const uint nj = min(4u, a.rank - j0);
  const device bfloat* xrow = X_act + ulong(pos) * a.K;
  const device bfloat* A = A_BANK + ulong(bidx) * a.rank * a.K;
  const uint k4 = a.K / 4u;
  const device bfloat4* x4 = (const device bfloat4*)xrow;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const device bfloat4* a4_0 = (const device bfloat4*)(A + ulong(j0 + 0u) * a.K);
  const device bfloat4* a4_1 = (const device bfloat4*)(A + ulong(j0 + (nj > 1u ? 1u : 0u)) * a.K);
  const device bfloat4* a4_2 = (const device bfloat4*)(A + ulong(j0 + (nj > 2u ? 2u : 0u)) * a.K);
  const device bfloat4* a4_3 = (const device bfloat4*)(A + ulong(j0 + (nj > 3u ? 3u : 0u)) * a.K);
  for (uint i = tid; i < k4; i += 128u) {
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
  for (uint k = k4 * 4u + tid; k < a.K; k += 128u) {
    const float xv = float(xrow[k]);
    for (uint r = 0u; r < nj; ++r) acc[r] = fma(xv, float(A[ulong(j0 + r) * a.K + k]), acc[r]);
  }
  threadgroup float partials[4][4];
  for (uint r = 0u; r < 4u; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0u) partials[r][sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < nj) {
    H[ulong(pair) * a.rank + j0 + tid] = (partials[tid][0] + partials[tid][1]) + (partials[tid][2] + partials[tid][3]);
  }
}

// Stage B: EOUT[where[pair], col4] += exp_scale[bidx] * H[pair] @ B_bank[bidx]
// Grid: (((N / 4) + 255) / 256, R * topk) threadgroups of 256 threads.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_lora_expert_bank_b_add_bf16(
    const device float* H [[buffer(0)]],
    const device uint* IDS [[buffer(1)]],
    const device uint* WHERE [[buffer(2)]],
    const device int* EXP_TO_BANK [[buffer(3)]],
    const device float* EXP_SCALES [[buffer(4)]],
    const device bfloat* B_BANK [[buffer(5)]],
    device bfloat* EOUT [[buffer(6)]],
    constant TfDsv41LoraExpertBankArgs& a [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (a.row_mask == 0u) return;
  const uint col4 = gid.x;
  const uint pair = gid.y;
  const uint n4 = a.N >> 2;
  const uint pairs = a.R * a.topk;
  if (col4 >= n4 || pair >= pairs) return;
  const uint row = pair / a.topk;
  if (a.row_mask != 0xFFFFFFFFu && ((a.row_mask >> row) & 1u) == 0u) return;
  const uint pos = WHERE[pair];
  if (pos == 0xFFFFFFFFu) return;
  const uint exp = IDS[pair];
  if (exp >= a.num_experts) return;
  const int bidx = EXP_TO_BANK[exp];
  if (bidx < 0) return;
  const float scale = EXP_SCALES[bidx] * a.scale;
  if (scale == 0.0f) return;

  const device float* hrow = H + ulong(pair) * a.rank;
  const device bfloat4* B4 = (const device bfloat4*)(B_BANK + ulong(bidx) * a.rank * a.N);
  float4 sum = float4(0.0f);
  for (uint j = 0u; j < a.rank; ++j) {
    sum = fma(float4(hrow[j]), float4(B4[ulong(j) * n4 + col4]), sum);
  }
  device bfloat4* Y4 = (device bfloat4*)EOUT;
  const ulong idx4 = ulong(pos) * n4 + col4;
  Y4[idx4] = bfloat4(float4(Y4[idx4]) + sum * scale);
}
