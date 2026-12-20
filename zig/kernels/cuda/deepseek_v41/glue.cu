// DeepSeek-V4.1 window glue: torch's CUDA arithmetic per element (fp32 opmath, bf16 / f16 rn casts, --fmad=false).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace dsv41_glue {

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t to_bf(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); }

// rows [n, D] = bf16_rn(f32 embed[ids - lo]) from the rank's slice [V, D], +0 off it (NaN -> 0x7FFF)
__global__ void __launch_bounds__(256) embed_send_kernel(const long long* __restrict__ ids, int n,
                                                         const uint16_t* __restrict__ embed, long long vocab_lo, int V,
                                                         int D, uint16_t* __restrict__ rows) {
    const long long total = (long long)n * D;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (long long)gridDim.x * blockDim.x) {
        const long long i = e / D, d = e - i * D;
        const long long local = ids[i] - vocab_lo;
        rows[e] = (local >= 0 && local < V) ? to_bf(bf(embed[local * D + d])) : (uint16_t)0;
    }
}

// recv [W, n, D] bf16 summed in rank order (fp32 adds) -> out [n, 4 D] bf16, the sum repeated x4
__global__ void __launch_bounds__(256) embed_sum_kernel(const uint16_t* __restrict__ recv, int W, int n, int D,
                                                        uint16_t* __restrict__ out) {
    const long long total = (long long)n * D, plane = total;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (long long)gridDim.x * blockDim.x) {
        float s = bf(recv[e]);
        for (int w = 1; w < W; ++w) s = __fadd_rn(s, bf(recv[w * plane + e]));
        const uint16_t b = to_bf(s);
        const long long i = e / D, d = e - i * D;
        uint16_t* o = out + i * 4 * D + d;
#pragma unroll
        for (int r = 0; r < 4; ++r) o[r * D] = b;
    }
}

// y = bf16_rn(x) (the MoE partial)
__global__ void __launch_bounds__(256) cast_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y,
                                                        long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        y[i] = to_bf(x[i]);
}

// y = f32(f16_rn(x))
__global__ void __launch_bounds__(256) kit_weights_kernel(const float* __restrict__ x, float* __restrict__ y,
                                                          long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half(x[i]));
}

// x = f32(bf16_rn(x)) in place
__global__ void __launch_bounds__(256) kit_logits_kernel(float* __restrict__ x, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        x[i] = bf(to_bf(x[i]));
}

// pos[0] = start; pos64[i] = start + i; lo[i] = 0
__global__ void __launch_bounds__(256) positions_kernel(int start, int n, int* __restrict__ pos,
                                                        long long* __restrict__ pos64, int* __restrict__ lo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) pos[0] = start;
    if (i < n) {
        pos64[i] = (long long)start + i;
        lo[i] = 0;
    }
}

// a graphed window's positions: `start` from the window's staged statics, so one captured graph serves every window
__global__ void __launch_bounds__(256) positions_dev_kernel(const int* __restrict__ start, int n, int* __restrict__ pos,
                                                            long long* __restrict__ pos64, int* __restrict__ lo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = *start;
    if (i == 0) pos[0] = s;
    if (i < n) {
        pos64[i] = (long long)s + i;
        lo[i] = 0;
    }
}

// recv [W, n, c] -> out [n, W c] (bf16 words, any 2-byte type)
__global__ void __launch_bounds__(256) gather_cols_kernel(const uint16_t* __restrict__ recv, int W, int n, int c,
                                                          uint16_t* __restrict__ out) {
    const long long total = (long long)W * n * c;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (long long)gridDim.x * blockDim.x) {
        const long long i = e / ((long long)W * c), r = e - i * W * c, w = r / c, j = r - w * c;
        out[e] = recv[(w * n + i) * c + j];
    }
}

// compressor carry [cols] fp32 <- bf16 row `row` of src (row stride ld); the row from the device when `accepted` is set
__global__ void __launch_bounds__(256) carry_kernel(const uint16_t* __restrict__ src, long long ld,
                                                    const int* __restrict__ accepted, int row, int cols,
                                                    float* __restrict__ carry) {
    const int r = accepted ? *accepted : row;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < cols; j += gridDim.x * blockDim.x)
        carry[j] = bf(src[(long long)r * ld + j]);
}

// bf16 -> fp32 (exact: the bits shifted into the high half), n elements
__global__ void __launch_bounds__(256) widen_f32_kernel(const uint16_t* __restrict__ x, float* __restrict__ y,
                                                        long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        y[i] = bf(x[i]);
}

// DSpark candidates: a CTA per fp32 logit row [rows, V] (stride ld); the best k by (value desc, column asc), exact.
constexpr int DS_NT = 1024, DS_KMAX = 128;

__device__ __forceinline__ unsigned long long ds_key(float x, int col) {   // unique in a row; -0.0 == +0.0
    const unsigned int b = __float_as_uint(x + 0.0f);                      // -0.0 + 0.0 = +0.0
    const unsigned int mono = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<unsigned long long>(mono) << 32) | (0xFFFFFFFFull - static_cast<unsigned int>(col));
}

__global__ void __launch_bounds__(DS_NT) ds_cands_kernel(const float* __restrict__ lg, long long ld, int V, int k,
                                                         int id0, float* __restrict__ out) {
    __shared__ int hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;
    __shared__ unsigned long long key_sh[DS_KMAX];
    const int tid = threadIdx.x;
    const float* row = lg + (long long)blockIdx.x * ld;
    float* o = out + (long long)blockIdx.x * 2 * k;   // k values, then id0 + col as int bits; padding -inf, -1
    const int c = V < k ? V : k;
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = c; s_done = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0 && c > 0; shift -= 8) {   // radix select of the k-th key, 8 bits a pass
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const unsigned long long prefix = s_prefix, mask = s_mask;
        for (int i = tid; i < V; i += DS_NT) {
            const unsigned long long u = ds_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = prefix | ((unsigned long long)d << shift);
            s_mask = mask | (255ull << shift);
            s_done = hist[d] == need;                                       // the digit's keys: all winners
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned long long prefix = s_prefix, mask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (int i = tid; i < V && c > 0; i += DS_NT) {
        const unsigned long long u = ds_key(row[i], i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&s_n, 1);
            if (at < DS_KMAX) key_sh[at] = u;
        }
    }
    __syncthreads();
    int m = 1;
    while (m < c) m <<= 1;
    for (int i = c + tid; i < m; i += DS_NT) key_sh[i] = 0;                // sorts last
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1) {   // bitonic sort, descending
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += DS_NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = key_sh[i], b = key_sh[j];
                    if (desc ? a < b : a > b) { key_sh[i] = b; key_sh[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < k; i += DS_NT) {
        if (i < c) {
            const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
            o[i] = row[col];
            o[k + i] = __int_as_float(id0 + col);
        } else {
            o[i] = -__int_as_float(0x7F800000);
            o[k + i] = __int_as_float(-1);
        }
    }
}

// Parallel 2-stage exact DSpark candidates (bit-identical to ds_cands_kernel):
// Stage 1: grid=(parts, rows, 1), block=256 -> emits k unsorted top keys per partition into part_keys.
// Stage 2: grid=(rows, 1, 1), block=512 -> bitonic-sorts parts*k keys in SMEM and emits exact top k.
constexpr int DS_PART_NT = 256;
constexpr int DS_MERGE_MAX = 2048;

extern "C" __global__ void __launch_bounds__(DS_PART_NT)
dsv41_ds_cands_part(const float* __restrict__ lg, long long ld, int V, int k, int parts,
                    unsigned long long* __restrict__ part_keys) {
    __shared__ int hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;
    const int tid = threadIdx.x;
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const float* row = lg + (long long)r * ld;
    const int chunk = (V + parts - 1) / parts;
    const int c0 = part * chunk;
    const int c1 = (c0 + chunk < V) ? (c0 + chunk) : V;
    const int n_part = c1 > c0 ? (c1 - c0) : 0;
    const int c = n_part < k ? n_part : k;
    unsigned long long* o = part_keys + ((long long)r * parts + part) * k;
    if (c == 0) {
        for (int i = tid; i < k; i += DS_PART_NT) o[i] = 0ull;
        return;
    }
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = c; s_done = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned long long prefix = s_prefix, mask = s_mask;
        for (int i = c0 + tid; i < c1; i += DS_PART_NT) {
            const unsigned long long u = ds_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = prefix | ((unsigned long long)d << shift);
            s_mask = mask | (255ull << shift);
            s_done = hist[d] == need;
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned long long prefix = s_prefix, mask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (int i = c0 + tid; i < c1; i += DS_PART_NT) {
        const unsigned long long u = ds_key(row[i], i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&s_n, 1);
            if (at < k) o[at] = u;
        }
    }
    for (int i = c + tid; i < k; i += DS_PART_NT) o[i] = 0ull;
}

extern "C" __global__ void __launch_bounds__(512)
dsv41_ds_cands_merge(const float* __restrict__ lg, long long ld, int V, int k, int id0, int parts,
                     const unsigned long long* __restrict__ part_keys, float* __restrict__ out) {
    __shared__ unsigned long long key_sh[DS_MERGE_MAX];
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const float* row = lg + (long long)r * ld;
    float* o = out + (long long)r * 2 * k;
    const int total = parts * k;
    int m = 1;
    while (m < total) m <<= 1;
    const unsigned long long* pk = part_keys + (long long)r * total;
    for (int i = tid; i < m; i += blockDim.x) key_sh[i] = (i < total) ? pk[i] : 0ull;
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = key_sh[i], b = key_sh[j];
                    if (desc ? a < b : a > b) { key_sh[i] = b; key_sh[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    const int c = V < k ? V : k;
    for (int i = tid; i < k; i += blockDim.x) {
        if (i < c) {
            const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
            o[i] = row[col];
            o[k + i] = __int_as_float(id0 + col);
        } else {
            o[i] = -__int_as_float(0x7F800000);
            o[k + i] = __int_as_float(-1);
        }
    }
}

// Full-vocabulary exact first-position Markov anchor scoring (0044):
// Batches all n_slots <= 16 anchor rows in ONE read of W2[id0..id0+V, R_mk] (~0.13-0.21 ms on GB10).
// grid = (ceil(V / 8), 1, 1), block = (256, 1, 1) -> 8 warps/CTA, 1 warp per vocab token.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_anchor_scores(const float* __restrict__ lg, long long ld, int V, int id0,
                              const long long* __restrict__ row_ids, int width, int n_slots, int vocab,
                              const unsigned short* __restrict__ w1, const unsigned short* __restrict__ w2,
                              int R_mk, float alpha, float beta, float* __restrict__ out_scores) {
    __shared__ float s_w1[16][256];
    __shared__ int s_valid[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slots_use = n_slots < 16 ? n_slots : 16;

    for (int s = 0; s < slots_use; ++s) {
        const long long anc = row_ids[(long long)s * width];
        const bool ok = (anc >= 0 && anc < (long long)vocab);
        if (tid == 0) s_valid[s] = ok ? 1 : 0;
        if (ok && R_mk <= 256) {
            const unsigned short* w1row = w1 + anc * R_mk;
            if (tid < R_mk) s_w1[s][tid] = __uint_as_float((unsigned int)w1row[tid] << 16);
        }
    }
    __syncthreads();

    const int col = blockIdx.x * 8 + warp;
    if (col >= V) return;
    const int cid = id0 + col;
    const bool cid_ok = (cid >= 0 && cid < vocab);
    const unsigned short* w2row = cid_ok ? (w2 + (long long)cid * R_mk) : nullptr;

    if (R_mk == 256 && cid_ok) {
        float w2r[8];
        const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
        const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
#pragma unroll
        for (int q = 0; q < 8; ++q) w2r[q] = __uint_as_float((unsigned int)h8[q] << 16);
        const int br = lane * 8;
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[(long long)s * width * ld + col];
            if (!s_valid[s]) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) acc += s_w1[s][br + q] * w2r[q];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    } else {
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[(long long)s * width * ld + col];
            if (!s_valid[s] || !cid_ok) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            const long long anc = row_ids[(long long)s * width];
            const unsigned short* w1row = w1 + anc * R_mk;
            float acc = 0.f;
            for (int j = lane; j < R_mk; j += 32) {
                acc += __uint_as_float((unsigned int)w1row[j] << 16) * __uint_as_float((unsigned int)w2row[j] << 16);
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    }
}

// Generalized full-vocab Markov scoring for ANY draft step step_i in [0, width) across S <= 4 slots (0048/0049 FULL3/FULL5).
// Reads W2[cid, 256] (33.1 MB) once per step across all active slots via coalesced uint4 loads, writing scores[s * V + col] into L2.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_scores_full(const float* __restrict__ lg, long long ld, int V, int id0,
                            int n_slots, int width, int step_i, int vocab,
                            const long long* __restrict__ row_ids,
                            const int* __restrict__ prev_toks,
                            const unsigned short* __restrict__ w1,
                            const unsigned short* __restrict__ w2,
                            int R_mk, float alpha, float beta,
                            float* __restrict__ out_scores) {
    __shared__ float s_w1[4][256];
    __shared__ int s_valid[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slots_use = n_slots < 4 ? n_slots : 4;

    for (int s = 0; s < slots_use; ++s) {
        const long long prev = (step_i == 0)
            ? row_ids[(long long)s * width]
            : (long long)prev_toks[(long long)s * width + (step_i - 1)];
        const bool ok = (prev >= 0 && prev < (long long)vocab);
        if (tid == 0) s_valid[s] = ok ? 1 : 0;
        if (ok && R_mk <= 256) {
            const unsigned short* w1row = w1 + prev * R_mk;
            if (tid < R_mk) s_w1[s][tid] = __uint_as_float((unsigned int)w1row[tid] << 16);
        }
    }
    __syncthreads();

    const int col = blockIdx.x * 8 + warp;
    if (col >= V) return;
    const int cid = id0 + col;
    const bool cid_ok = (cid >= 0 && cid < vocab);
    const unsigned short* w2row = cid_ok ? (w2 + (long long)cid * R_mk) : nullptr;

    if (R_mk == 256 && cid_ok) {
        float w2r[8];
        const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
        const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
#pragma unroll
        for (int q = 0; q < 8; ++q) w2r[q] = __uint_as_float((unsigned int)h8[q] << 16);
        const int br = lane * 8;
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * width + step_i) * ld + col];
            if (!s_valid[s]) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) acc += s_w1[s][br + q] * w2r[q];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    } else {
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * width + step_i) * ld + col];
            if (!s_valid[s] || !cid_ok) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            const long long prev = (step_i == 0)
                ? row_ids[(long long)s * width]
                : (long long)prev_toks[(long long)s * width + (step_i - 1)];
            const unsigned short* w1row = w1 + prev * R_mk;
            float acc = 0.f;
            for (int j = lane; j < R_mk; j += 32) {
                acc += __uint_as_float((unsigned int)w1row[j] << 16) * __uint_as_float((unsigned int)w2row[j] << 16);
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    }
}

// One-time rank-local packer: BF16 W2[id0..id0+V, R_mk] -> E4M3 q[V, R_mk] + UE8M0 scales[(V+31)/32, R_mk/32] (0070).
// Two streaming passes per 32x32 block (1 warp/block) for zero register spills on sm_121.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_pack_fp8(const unsigned short* __restrict__ w2,
                         int id0, int V, int vocab, int R_mk,
                         unsigned char* __restrict__ out_q,
                         unsigned char* __restrict__ out_s) {
    const int n_kblk = R_mk >> 5;
    const int n_vblk = (V + 31) >> 5;
    const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (n_kblk <= 0 || blk >= n_vblk * n_kblk) return;

    const int vblk = blk / n_kblk;
    const int kblk = blk - vblk * n_kblk;
    const int col0 = vblk * 32;
    const int k = kblk * 32 + lane;

    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const int col = col0 + i;
        if (col < V) {
            const int cid = id0 + col;
            if (cid >= 0 && cid < vocab) {
                const float val = __uint_as_float((unsigned int)w2[(long long)cid * R_mk + k] << 16);
                amax = fmaxf(amax, fabsf(val));
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    const unsigned int b = __float_as_uint(__fmul_rn(fmaxf(amax, 1e-4f), 1.0f / 448.0f));
    const int exp_val = (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0);
    const unsigned int sc_bits = (unsigned int)(exp_val + 127) << 23;
    const float inv = __uint_as_float((254u << 23) - sc_bits);
    if (lane == 0) out_s[(long long)vblk * n_kblk + kblk] = (unsigned char)(sc_bits >> 23);

    for (int i = 0; i < 32; ++i) {
        const int col = col0 + i;
        if (col < V) {
            const int cid = id0 + col;
            const float val = (cid >= 0 && cid < vocab)
                ? __uint_as_float((unsigned int)w2[(long long)cid * R_mk + k] << 16)
                : 0.0f;
            const float qf = fminf(fmaxf(__fmul_rn(val, inv), -448.0f), 448.0f);
            out_q[(long long)col * R_mk + k] = (unsigned char)__nv_cvt_float_to_fp8(qf, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

// FP8 E4M3+UE8M0 variant of dsv41_ds_markov_scores_full (0070): halves W2 read traffic (33.1 MB -> 16.56 MB/rank).
// w2_q is rank-local [V, 256] (indexed by col, NOT id0 + col); w2_s is [(V+31)/32, 8] UE8M0 scales.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_scores_full_fp8(const float* __restrict__ lg, long long ld, int V, int id0,
                                int n_slots, int width, int logit_width, int step_i, int vocab,
                                const long long* __restrict__ row_ids,
                                const int* __restrict__ prev_toks,
                                const unsigned short* __restrict__ w1,
                                const unsigned char* __restrict__ w2_q,
                                const unsigned char* __restrict__ w2_s,
                                int R_mk, float alpha, float beta,
                                float* __restrict__ out_scores) {
    __shared__ float s_w1[4][256];
    __shared__ int s_valid[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slots_use = n_slots < 4 ? n_slots : 4;

    for (int s = 0; s < slots_use; ++s) {
        const long long prev = (step_i == 0)
            ? row_ids[(long long)s * width]
            : (long long)prev_toks[(long long)s * width + (step_i - 1)];
        const bool ok = (prev >= 0 && prev < (long long)vocab);
        if (tid == 0) s_valid[s] = ok ? 1 : 0;
        if (ok && R_mk <= 256) {
            const unsigned short* w1row = w1 + prev * R_mk;
            if (tid < R_mk) s_w1[s][tid] = __uint_as_float((unsigned int)w1row[tid] << 16);
        }
    }
    __syncthreads();

    const int col = blockIdx.x * 8 + warp;
    if (col >= V) return;
    const int cid = id0 + col;
    const bool cid_ok = (cid >= 0 && cid < vocab);

    if (R_mk == 256 && cid_ok) {
        const uint2 v2 = *reinterpret_cast<const uint2*>(w2_q + (long long)col * 256 + lane * 8);
        const unsigned char sc_byte = w2_s[(long long)(col >> 5) * 8 + (lane >> 2)];
        const float sc = sc_byte ? __uint_as_float((unsigned int)sc_byte << 23) : __uint_as_float(0x00400000u);
        const unsigned short* p4 = reinterpret_cast<const unsigned short*>(&v2);
        float w2r[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)p4[q], __NV_E4M3);
            const float2 f2 = __half22float2(__half2(h2));
            w2r[2 * q] = f2.x * sc;
            w2r[2 * q + 1] = f2.y * sc;
        }
        const int br = lane * 8;
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * logit_width + step_i) * ld + col];
            if (!s_valid[s]) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) acc += s_w1[s][br + q] * w2r[q];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    } else {
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * logit_width + step_i) * ld + col];
            if (lane == 0) out_scores[(long long)s * V + col] = base;
        }
    }
}

// Parallel Stage-1 partition top-k reading pre-scored full-vocab anchor_scores on (r % width == 0), base logits on tail rows.
extern "C" __global__ void __launch_bounds__(DS_PART_NT)
dsv41_ds_cands_part_anchor(const float* __restrict__ lg, long long ld, int V, int k, int parts,
                           int width, const float* __restrict__ anchor_scores,
                           unsigned long long* __restrict__ part_keys) {
    __shared__ int hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;
    const int tid = threadIdx.x;
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const bool is_anchor = (anchor_scores != nullptr && width > 0 && (r % width) == 0);
    const float* row = is_anchor ? (anchor_scores + (long long)(r / width) * V) : (lg + (long long)r * ld);
    const int chunk = (V + parts - 1) / parts;
    const int c0 = part * chunk;
    const int c1 = (c0 + chunk < V) ? (c0 + chunk) : V;
    const int n_part = c1 > c0 ? (c1 - c0) : 0;
    const int c = n_part < k ? n_part : k;
    unsigned long long* o = part_keys + ((long long)r * parts + part) * k;
    if (c == 0) {
        for (int i = tid; i < k; i += DS_PART_NT) o[i] = 0ull;
        return;
    }
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = c; s_done = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned long long prefix = s_prefix, mask = s_mask;
        for (int i = c0 + tid; i < c1; i += DS_PART_NT) {
            const unsigned long long u = ds_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = prefix | ((unsigned long long)d << shift);
            s_mask = mask | (255ull << shift);
            s_done = hist[d] == need;
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned long long prefix = s_prefix, mask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (int i = c0 + tid; i < c1; i += DS_PART_NT) {
        const unsigned long long u = ds_key(row[i], i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&s_n, 1);
            if (at < k) o[at] = u;
        }
    }
    for (int i = c + tid; i < k; i += DS_PART_NT) o[i] = 0ull;
}

// First-position Markov rescue + tail-position wide candidate packing (0041 + 0044):
// Supports parts*k up to 2048, alpha/beta consistency, full-vocab skip_mk mode, and wide tail packing (tail_k <= 512).
// Always outputs original unmodified base logits row[col] (zero double-counting).
extern "C" __global__ void __launch_bounds__(512)
dsv41_ds_cands_merge_markov(const float* __restrict__ lg, long long ld, int V, int k, int id0, int parts,
                            const unsigned long long* __restrict__ part_keys, float* __restrict__ out,
                            const long long* __restrict__ row_ids, int width, int vocab,
                            const unsigned short* __restrict__ w1, const unsigned short* __restrict__ w2, int R_mk,
                            float alpha, float beta, int skip_mk, int tail_k, float* __restrict__ tail_out) {
    __shared__ unsigned long long key_sh[DS_MERGE_MAX];
    __shared__ float s_w1[512];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const float* row = lg + (long long)r * ld;
    float* o = out + (long long)r * 2 * k;
    const int total = parts * k;
    int m = 1;
    while (m < total) m <<= 1;
    const unsigned long long* pk = part_keys + (long long)r * total;
    for (int i = tid; i < m; i += blockDim.x) key_sh[i] = (i < total) ? pk[i] : 0ull;

    const bool is_anchor = (width > 0) && ((r % width) == 0);
    const long long anc64 = (is_anchor && row_ids) ? row_ids[r] : -1LL;
    const bool do_mk = (!skip_mk && is_anchor && anc64 >= 0 && anc64 < (long long)vocab &&
                        w1 != nullptr && w2 != nullptr && R_mk > 0 && R_mk <= 512);
    if (do_mk) {
        const unsigned short* w1row = w1 + anc64 * R_mk;
        for (int j = tid; j < R_mk; j += blockDim.x) {
            s_w1[j] = __uint_as_float((unsigned int)w1row[j] << 16);
        }
    }
    __syncthreads();

    // If tail_out wants ALL partition winners (tail_k >= total) on tail rows, pack directly before sorting!
    if (tail_out != nullptr && tail_k > 0 && !is_anchor && tail_k >= total) {
        float* to = tail_out + (long long)r * 2 * tail_k;
        for (int i = tid; i < tail_k; i += blockDim.x) {
            const unsigned long long kk = (i < total) ? key_sh[i] : 0ull;
            if (kk != 0ull) {
                const int col = (int)(0xFFFFFFFFull - (kk & 0xFFFFFFFFull));
                to[i] = row[col];
                to[tail_k + i] = __int_as_float(id0 + col);
            } else {
                to[i] = -__int_as_float(0x7F800000);
                to[tail_k + i] = __int_as_float(-1);
            }
        }
    }

    if (do_mk) {
        for (int i = warp; i < total; i += 16) {
            const unsigned long long kk = key_sh[i];
            if (kk == 0ull) continue;
            const int col = (int)(0xFFFFFFFFull - (kk & 0xFFFFFFFFull));
            const int cid = id0 + col;
            if (cid < 0 || cid >= vocab) continue;
            const unsigned short* w2row = w2 + (long long)cid * R_mk;
            float acc = 0.f;
            if (R_mk == 256) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
                const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
                const int br = lane * 8;
#pragma unroll
                for (int q = 0; q < 8; ++q) acc += s_w1[br + q] * __uint_as_float((unsigned int)h8[q] << 16);
            } else {
                for (int j = lane; j < R_mk; j += 32) acc += s_w1[j] * __uint_as_float((unsigned int)w2row[j] << 16);
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                const float sc = (alpha == 1.0f && beta == 1.0f) ? (row[col] + acc) : (alpha * row[col] + beta * acc);
                key_sh[i] = ds_key(sc, col);
            }
        }
        __syncthreads();
    }

    for (int size = 2; size <= m; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = key_sh[i], b = key_sh[j];
                    if (desc ? a < b : a > b) { key_sh[i] = b; key_sh[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    const int c = V < k ? V : k;
    for (int i = tid; i < k; i += blockDim.x) {
        if (i < c) {
            const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
            o[i] = row[col];
            o[k + i] = __int_as_float(id0 + col);
        } else {
            o[i] = -__int_as_float(0x7F800000);
            o[k + i] = __int_as_float(-1);
        }
    }
    if (tail_out != nullptr && tail_k > 0) {
        float* to = tail_out + (long long)r * 2 * tail_k;
        if (!is_anchor && tail_k < total) {
            const int ct = V < tail_k ? V : tail_k;
            for (int i = tid; i < tail_k; i += blockDim.x) {
                const unsigned long long kk = (i < ct) ? key_sh[i] : 0ull;
                if (kk != 0ull) {
                    const int col = (int)(0xFFFFFFFFull - (kk & 0xFFFFFFFFull));
                    to[i] = row[col];
                    to[tail_k + i] = __int_as_float(id0 + col);
                } else {
                    to[i] = -__int_as_float(0x7F800000);
                    to[tail_k + i] = __int_as_float(-1);
                }
            }
        } else if (is_anchor) {
            for (int i = tid; i < tail_k; i += blockDim.x) {
                if (i < c) {
                    const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
                    to[i] = row[col];
                    to[tail_k + i] = __int_as_float(id0 + col);
                } else {
                    to[i] = -__int_as_float(0x7F800000);
                    to[tail_k + i] = __int_as_float(-1);
                }
            }
        }
    }
}

// pairs[r] = (f64 vals[r], f64 (cols[r] + id0)), a rank's best; one thread a row
__global__ void __launch_bounds__(256) pick_pack_kernel(const float* __restrict__ vals, const long long* __restrict__ cols,
                                                        int n, long long id0, double* __restrict__ pairs) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    pairs[2 * r] = static_cast<double>(vals[r]);
    pairs[2 * r + 1] = static_cast<double>(cols[r] + id0);
}

// out[r]: best id over ranks (tie / NaN: lower rank), then accepted, bonus, next position; one block, n <= 1024
__global__ void __launch_bounds__(1024) pick_merge_kernel(const double* __restrict__ all, int W, int n,
                                                          const long long* __restrict__ ids, long long start,
                                                          long long* __restrict__ out) {
    const int r = threadIdx.x;
    if (r < n) {
        int bk = 0;
        for (int k = 1; k < W; k++)
            if (all[2 * (k * n + r)] > all[2 * (bk * n + r)]) bk = k;
        out[r] = static_cast<long long>(all[2 * (bk * n + r) + 1]);
    }
    __syncthreads();
    if (r == 0) {
        int acc = 0;
        if (ids != nullptr)
            while (acc + 1 < n && ids[acc + 1] == out[acc]) acc++;
        out[n] = acc;
        out[n + 1] = out[acc];
        out[n + 2] = start + acc + 1;
    }
}

// one block: DSpark's one-slot statics from the device pick, (anchor, start) = (bonus, next position); rest as staged
__global__ void __launch_bounds__(256) ds_stage_kernel(const long long* __restrict__ pick, int nw, long long* __restrict__ s64,
                                                      int* __restrict__ s32, int n, int W, int ring, long long valid,
                                                      int noise, int o_pos, int o_tok, int o_cnt, int o_lo, int o_hi,
                                                      int o_anchor) {
    const long long A = pick[nw + 1], P = pick[nw + 2];
    const long long lo_w = P > W ? P - W : 0;                       // p -| window
    const long long first = lo_w > valid ? lo_w : valid;
    const int count = P > first ? (int)(P - first) : 0;
    const int t = threadIdx.x;
    for (int i = t; i < n; i += blockDim.x) {
        s64[i] = i == 0 ? A : (long long)noise;                     // ids (offset 0)
        s64[o_pos + i] = P + i;
        s32[o_cnt + i] = count;
        s32[o_lo + i] = (int)P;
        s32[o_hi + i] = (int)(P + n - 1);
    }
    for (int e = t; e < n * W; e += blockDim.x) {
        const int j = e % W;
        s32[o_tok + e] = j < count ? (int)((first + j) % ring) : -1;
    }
    if (t == 0) {
        s32[0] = (int)P;                                            // start (offset 0)
        s32[o_anchor] = (int)A;
    }
}

// one thread a slot (segs [k][3]: first row, rows, start): pick_merge's chain walk -> acc [k][3]
__global__ void __launch_bounds__(32) ds_accept_rows_kernel(const long long* __restrict__ picks, const long long* __restrict__ ids,
                                                           const long long* __restrict__ segs, int k, long long* __restrict__ acc) {
    const int s = threadIdx.x;
    if (s >= k) return;
    const long long a = segs[3 * s], n = segs[3 * s + 1], start = segs[3 * s + 2];
    long long c = 0;
    while (c + 1 < n && ids[a + c + 1] == picks[a + c]) c++;
    acc[3 * s] = c;
    acc[3 * s + 1] = picks[a + c];
    acc[3 * s + 2] = start + c + 1;
}

// one block: a pass's members (mem [g][3]: acc index, slot, valid), each one's n rows from its (bonus, next position)
__global__ void __launch_bounds__(256) ds_stage_rows_kernel(const long long* __restrict__ acc, const long long* __restrict__ mem,
                                                           int g, long long* __restrict__ s64, int* __restrict__ s32, int n,
                                                           int W, int ring, int noise, int o_ids, int o_pos, int o_tok,
                                                           int o_cnt, int o_lo, int o_hi) {
    const int t = threadIdx.x;
    for (int m = 0; m < g; m++) {
        const long long j = mem[3 * m], slot = mem[3 * m + 1], valid = mem[3 * m + 2];
        const long long A = acc[3 * j + 1], P = acc[3 * j + 2];
        const long long lo_w = P > W ? P - W : 0;
        const long long first = lo_w > valid ? lo_w : valid;
        const int count = P > first ? (int)(P - first) : 0;
        const int a = m * n;
        for (int i = t; i < n; i += blockDim.x) {
            s64[o_ids + a + i] = i == 0 ? A : (long long)noise;
            s64[o_pos + a + i] = P + i;
            s32[o_cnt + a + i] = count;
            s32[o_lo + a + i] = (int)P;
            s32[o_hi + a + i] = (int)(P + n - 1);
        }
        for (int e = t; e < n * W; e += blockDim.x) {
            const int jj = e % W;
            s32[o_tok + a * W + e] = jj < count ? (int)(slot * ring + (first + jj) % ring) : -1;
        }
    }
}

__device__ __forceinline__ unsigned long long vs_mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double vs_uniform(unsigned long long seed, unsigned long long pos, unsigned long long id) {
    unsigned long long x = vs_mix(seed + 0x9E3779B97F4A7C15ull);
    x = vs_mix(x ^ (pos * 0xD1B54A32D192ED03ull));
    x = vs_mix(x ^ id);
    return (double)(x >> 11) * 0x1p-53 + 0x1p-54;
}

__device__ __forceinline__ float vs_value(unsigned long long k) {
    const unsigned int mono = (unsigned int)(k >> 32);
    return __uint_as_float((mono & 0x80000000u) ? (mono & 0x7FFFFFFFu) : ~mono);
}

// numpy's float64 pairwise sum (leaves of 8..128, halves cut to x8); depth a template, so no runtime recursion
__device__ __forceinline__ double vs_leaf(const double* a, int n) {
    if (n < 8) {
        double r = -0.0;
        for (int i = 0; i < n; i++) r += a[i];
        return r;
    }
    double r[8];
    for (int j = 0; j < 8; j++) r[j] = a[j];
    int i = 8;
    for (; i < n - (n % 8); i += 8)
        for (int j = 0; j < 8; j++) r[j] += a[i + j];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
}

template <int D> __device__ __forceinline__ double vs_pairwise(const double* a, int n) {
    if (n <= 128) return vs_leaf(a, n);
    int n2 = n / 2;
    n2 -= n2 % 8;
    return vs_pairwise<D - 1>(a, n2) + vs_pairwise<D - 1>(a + n2, n - n2);
}

template <> __device__ __forceinline__ double vs_pairwise<0>(const double* a, int n) { return vs_leaf(a, n); }

constexpr int VS_NT = 256, VS_MAX = 2048;

// one block a row: speculative keyed pick over g [W][n][2 k] (values, ids as int bits); the host's pick decides
__global__ void __launch_bounds__(VS_NT) vs_choose_kernel(const float* __restrict__ g, int W, int n, int k, int count,
                                                         unsigned long long seed, long long pos0, int top_k, double temp,
                                                         double top_p, double min_p, long long* __restrict__ out) {
    __shared__ unsigned long long keys[VS_MAX];
    __shared__ double work[1024];
    const int r = blockIdx.x, t = threadIdx.x, C = W * k;
    if (C > VS_MAX) { if (t == 0) out[r] = -1; return; }
    for (int i = t; i < C; i += VS_NT) {
        const int w = i / k, j = i - w * k;
        const float* row = g + ((long long)w * n + r) * 2 * k;
        const unsigned int bits = __float_as_uint(row[j] + 0.0f);
        const unsigned int mono = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        const unsigned int id = __float_as_uint(row[k + j]);
        keys[i] = ((unsigned long long)mono << 32) | (0xFFFFFFFFull - id);
    }
    int m = 1;
    while (m < C) m <<= 1;
    for (int i = C + t; i < m; i += VS_NT) keys[i] = 0;
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < m; i += VS_NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = keys[i], b = keys[j];
                    if (desc ? a < b : a > b) { keys[i] = b; keys[j] = a; }
                }
            }
            __syncthreads();
        }
    if (t != 0) return;
    const long long id0 = (long long)(0xFFFFFFFFull - (keys[0] & 0xFFFFFFFFull));
    if (!(temp > 0.0)) { out[r] = id0; return; }                            // greedy: the first merged candidate
    if (top_k == 0 && top_p > 0.0 && top_p < 1.0) { out[r] = -1; return; }  // a nucleus row: the host's statistics
    const int width = (count > 0 && count < C) ? count : C;   // count 0: all W k
    int kk = top_k != 0 ? (top_k < width ? top_k : width) : width;
    if (kk < 1) kk = 1;
    if (kk > 1024) kk = 1024;
    const double tt = temp > 1e-6 ? temp : 1e-6;
    const double s0 = (double)vs_value(keys[0]) / tt;
    int keep = kk;
    if (top_p > 0.0 && top_p < 1.0) {
        for (int j = 0; j < kk; j++) work[j] = exp((double)vs_value(keys[j]) / tt - s0);
        const double total = vs_pairwise<3>(work, kk);   // kk <= 1024
        double cum = 0.0;
        int below = 0;
        for (int j = 0; j < kk; j++) {
            cum += work[j] / total;
            if (cum < top_p) below++;
        }
        keep = below + 1;
    }
    const double floor_ = s0 + (min_p > 0.0 ? log(min_p) : -INFINITY);
    const int lim = keep < kk ? keep : kk;
    int best = 0;
    double best_score = -INFINITY;
    for (int j = 0; j < lim; j++) {
        const double x = (double)vs_value(keys[j]) / tt;
        if (min_p > 0.0 && x < floor_) continue;
        const unsigned long long id = 0xFFFFFFFFull - (keys[j] & 0xFFFFFFFFull);
        const double score = x - log(-log(vs_uniform(seed, (unsigned long long)(pos0 + r), id)));
        if (j == 0 || score > best_score) { best = j; best_score = score; }
    }
    out[r] = (long long)(0xFFFFFFFFull - (keys[best] & 0xFFFFFFFFull));
}

// Vision row fill on rank 0 (0074): overwrite dst_rows[i, :] with src_rows[ids[i] - vbase, :] for ids[i] >= vbase.
// grid = (n, 1, 1), block = (256, 1, 1), D multiple of 8 (5120).
extern "C" __global__ void __launch_bounds__(256)
dsv41_vision_fill(const long long* __restrict__ ids, int n, long long vbase,
                  const unsigned short* __restrict__ src_rows, int n_src, int D,
                  unsigned short* __restrict__ dst_rows) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const long long id = ids[i];
    if (id < vbase) return;
    const long long r = id - vbase;
    if (r < 0 || r >= (long long)n_src) return;
    const int n4 = D >> 3;
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src_rows + r * D);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst_rows + (long long)i * D);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) d4[j] = s4[j];
}

// Engram keep mask (0074): 1.0f on text positions (ids[i] < vbase), 0.0f on image positions.
extern "C" __global__ void __launch_bounds__(256)
dsv41_image_keep(const long long* __restrict__ ids, int n, long long vbase, float* __restrict__ keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) keep[i] = (ids[i] < vbase) ? 1.0f : 0.0f;
}

// MoE bias_vl row split (0074): map[i] >= 0 -> xi[map[i]], map[i] < 0 -> xt[-1 - map[i]].
extern "C" __global__ void __launch_bounds__(256)
dsv41_image_split(const unsigned short* __restrict__ x, const int* __restrict__ map, int n, int D,
                  unsigned short* __restrict__ xi, unsigned short* __restrict__ xt) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int m = map[i];
    const int n4 = D >> 3;
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(x + (long long)i * D);
    uint4* __restrict__ d4 = (m >= 0)
        ? reinterpret_cast<uint4*>(xi + (long long)m * D)
        : reinterpret_cast<uint4*>(xt + (long long)(-1 - m) * D);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) d4[j] = s4[j];
}

// MoE bias_vl row merge (0074): map[i] >= 0 -> out[i] = pi[map[i]], map[i] < 0 -> out[i] = pt[-1 - map[i]].
extern "C" __global__ void __launch_bounds__(256)
dsv41_image_merge(const unsigned short* __restrict__ pi, const unsigned short* __restrict__ pt,
                  const int* __restrict__ map, int n, int D, unsigned short* __restrict__ out) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int m = map[i];
    const int n4 = D >> 3;
    const uint4* __restrict__ s4 = (m >= 0)
        ? reinterpret_cast<const uint4*>(pi + (long long)m * D)
        : reinterpret_cast<const uint4*>(pt + (long long)(-1 - m) * D);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(out + (long long)i * D);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) d4[j] = s4[j];
}

// =========================================================================
// Runtime PEFT LoRA overlay on CUDA (Phase C, 1:1 port of metal/lora.metal)
// Stage 1: H[row, j] = sum_{k=0..K-1} float(X[row, k]) * float(A[j, k])
// Grid: ((rank + 3) / 4, R), Block: 128 (4 warps).
// =========================================================================
extern "C" __global__ void __launch_bounds__(128)
dsv41_lora_a(const unsigned short* __restrict__ X,
             const unsigned short* __restrict__ A,
             float* __restrict__ H,
             int K, int R, int rank, unsigned long long row_mask) {
    const int j0 = (int)blockIdx.x * 4;
    const int row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (j0 >= rank || row >= R) return;
    const int nj = (rank - j0) < 4 ? (rank - j0) : 4;
    if (row_mask != 0xFFFFFFFFFFFFFFFFull && (((row_mask >> (unsigned)(row & 63)) & 1ull) == 0ull)) {
        if (tid < nj) H[(long long)row * rank + j0 + tid] = 0.0f;
        return;
    }
    const unsigned short* xrow = X + (long long)row * K;
    const int k4 = K >> 2;
    const uint2* x4 = reinterpret_cast<const uint2*>(xrow);
    const uint2* a4_0 = reinterpret_cast<const uint2*>(A + (long long)(j0 + 0) * K);
    const uint2* a4_1 = reinterpret_cast<const uint2*>(A + (long long)(j0 + (nj > 1 ? 1 : 0)) * K);
    const uint2* a4_2 = reinterpret_cast<const uint2*>(A + (long long)(j0 + (nj > 2 ? 2 : 0)) * K);
    const uint2* a4_3 = reinterpret_cast<const uint2*>(A + (long long)(j0 + (nj > 3 ? 3 : 0)) * K);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    for (int i = tid; i < k4; i += 128) {
        const uint2 xv = x4[i];
        const float x0 = bf2f((unsigned short)(xv.x & 0xFFFFu));
        const float x1 = bf2f((unsigned short)(xv.x >> 16));
        const float x2 = bf2f((unsigned short)(xv.y & 0xFFFFu));
        const float x3 = bf2f((unsigned short)(xv.y >> 16));
        auto dot4 = [&](const uint2 av, float a_in) -> float {
            a_in = fmaf(x0, bf2f((unsigned short)(av.x & 0xFFFFu)), a_in);
            a_in = fmaf(x1, bf2f((unsigned short)(av.x >> 16)), a_in);
            a_in = fmaf(x2, bf2f((unsigned short)(av.y & 0xFFFFu)), a_in);
            a_in = fmaf(x3, bf2f((unsigned short)(av.y >> 16)), a_in);
            return a_in;
        };
        acc[0] = dot4(a4_0[i], acc[0]);
        if (nj > 1) acc[1] = dot4(a4_1[i], acc[1]);
        if (nj > 2) acc[2] = dot4(a4_2[i], acc[2]);
        if (nj > 3) acc[3] = dot4(a4_3[i], acc[3]);
    }
    for (int k = (k4 << 2) + tid; k < K; k += 128) {
        const float xv = bf2f(xrow[k]);
        for (int r = 0; r < nj; ++r) {
            acc[r] = fmaf(xv, bf2f(A[(long long)(j0 + r) * K + k]), acc[r]);
        }
    }
    __shared__ float partials[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = acc[r];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) partials[r][warp] = s;
    }
    __syncthreads();
    if (tid < nj) {
        H[(long long)row * rank + j0 + tid] =
            (partials[tid][0] + partials[tid][1]) + (partials[tid][2] + partials[tid][3]);
    }
}

// Stage 2 (BF16): Y[row, col] = bf16(float(Y[row, col]) + scale * sum_j H[row, j] * float(B[j, col])).
// B is transposed [rank, N] in BF16 at load time for 100% coalesced vectorized uint2 (4-col) reads!
// Grid: (((N / 4) + 255) / 256, R), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
dsv41_lora_b_add_bf16(const float* __restrict__ H,
                      const unsigned short* __restrict__ B,
                      unsigned short* __restrict__ Y,
                      int N, int R, int rank, float scale, unsigned long long row_mask) {
    const int col4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int row = (int)blockIdx.y;
    const int n4 = N >> 2;
    if (col4 >= n4 || row >= R) return;
    if (row_mask != 0xFFFFFFFFFFFFFFFFull && (((row_mask >> (unsigned)(row & 63)) & 1ull) == 0ull)) return;
    const float* hrow = H + (long long)row * rank;
    const uint2* B4 = reinterpret_cast<const uint2*>(B);
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < rank; ++j) {
        const float hj = hrow[j];
        const uint2 bv = B4[(long long)j * n4 + col4];
        s0 = fmaf(hj, bf2f((unsigned short)(bv.x & 0xFFFFu)), s0);
        s1 = fmaf(hj, bf2f((unsigned short)(bv.x >> 16)), s1);
        s2 = fmaf(hj, bf2f((unsigned short)(bv.y & 0xFFFFu)), s2);
        s3 = fmaf(hj, bf2f((unsigned short)(bv.y >> 16)), s3);
    }
    uint2* Y4 = reinterpret_cast<uint2*>(Y);
    const long long idx4 = (long long)row * n4 + col4;
    const uint2 yv = Y4[idx4];
    const __nv_bfloat162 lo = __floats2bfloat162_rn(
        bf2f((unsigned short)(yv.x & 0xFFFFu)) + s0 * scale,
        bf2f((unsigned short)(yv.x >> 16)) + s1 * scale);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(
        bf2f((unsigned short)(yv.y & 0xFFFFu)) + s2 * scale,
        bf2f((unsigned short)(yv.y >> 16)) + s3 * scale);
    uint2 out4;
    out4.x = *reinterpret_cast<const unsigned int*>(&lo);
    out4.y = *reinterpret_cast<const unsigned int*>(&hi);
    Y4[idx4] = out4;
}

// Stage 2 (F32): Y[row, col] += scale * sum_j H[row, j] * float(B[j, col]).
extern "C" __global__ void __launch_bounds__(256)
dsv41_lora_b_add_f32(const float* __restrict__ H,
                     const unsigned short* __restrict__ B,
                     float* __restrict__ Y,
                     int N, int R, int rank, float scale, unsigned long long row_mask) {
    const int col4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int row = (int)blockIdx.y;
    const int n4 = N >> 2;
    if (col4 >= n4 || row >= R) return;
    if (row_mask != 0xFFFFFFFFFFFFFFFFull && (((row_mask >> (unsigned)(row & 63)) & 1ull) == 0ull)) return;
    const float* hrow = H + (long long)row * rank;
    const uint2* B4 = reinterpret_cast<const uint2*>(B);
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < rank; ++j) {
        const float hj = hrow[j];
        const uint2 bv = B4[(long long)j * n4 + col4];
        s0 = fmaf(hj, bf2f((unsigned short)(bv.x & 0xFFFFu)), s0);
        s1 = fmaf(hj, bf2f((unsigned short)(bv.x >> 16)), s1);
        s2 = fmaf(hj, bf2f((unsigned short)(bv.y & 0xFFFFu)), s2);
        s3 = fmaf(hj, bf2f((unsigned short)(bv.y >> 16)), s3);
    }
    float4* Y4 = reinterpret_cast<float4*>(Y);
    const long long idx4 = (long long)row * n4 + col4;
    float4 yv = Y4[idx4];
    yv.x += s0 * scale;
    yv.y += s1 * scale;
    yv.z += s2 * scale;
    yv.w += s3 * scale;
    Y4[idx4] = yv;
}

// =========================================================================
// P13: Graph-Captured Runtime LoRA (max_loras = 4 fixed device slots, 0 graph breaks)
// + Stacked _ExpertLoRABank grouped routed-expert LoRA (1 launch across all topk pairs).
// =========================================================================
struct Dsv41LoraMeta {
    unsigned long long active_mask;  // bit r = 1 iff row r active; 0 => instant fast-exit (0-ULP base!)
    unsigned char row_slot[64];      // per-row 1-based adapter slot (0 = base, 1..4 = active slot)
    float slot_scale[4];             // per-slot runtime scale multiplier (0.0 => disabled)
    unsigned int max_rank;           // max rank across active slots
    unsigned int _pad[3];
};

struct Dsv41LoraEntry {
    unsigned long long a_ptr;        // BF16 [rank, K] (0 if absent in this slot)
    unsigned long long b_ptr;        // BF16 [rank, N] transposed (0 if absent in this slot)
    unsigned int rank;               // 0 if absent
    float scale;                     // adapter alpha/rank * load scale_mult
};

struct Dsv41LoraExpertBank {
    unsigned long long a_bank_ptr;   // contiguous BF16 [num_active_experts, rank, K]
    unsigned long long b_bank_ptr;   // contiguous BF16 [num_active_experts, rank, N]
    unsigned long long exp_to_bank;  // int32 [num_experts] (-1 = no LoRA, else bank index)
    unsigned long long exp_scales;   // float [num_active_experts] (0 => use uniform scale)
    unsigned int num_experts;
    unsigned int rank;
    float scale;
    unsigned int _pad;
};

__device__ __forceinline__ float dsv41_lora_e4m3_decode(unsigned char code, unsigned char exp_byte) {
    const unsigned int sign = code & 0x80u;
    const unsigned int mag = code & 0x7fu;
    const unsigned int e = mag >> 3;
    const unsigned int m = mag & 7u;
    const float v = (e == 0u) ? ((float)m * 0.001953125f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
    const float s = __uint_as_float((unsigned int)exp_byte << 23);
    const float out = v * s;
    return sign ? -out : out;
}

__device__ __forceinline__ unsigned int dsv41_lora_row_slot(const Dsv41LoraMeta* meta, int g_row) {
    const unsigned long long mask = meta->active_mask;
    if (mask == 0ull) return 0u;
    if (mask == 0xFFFFFFFFFFFFFFFFull) {
        return (g_row < 64) ? (unsigned int)meta->row_slot[g_row] : (unsigned int)meta->row_slot[0];
    }
    if (g_row < 0 || g_row >= 64) return 0u;
    if (((mask >> (unsigned)g_row) & 1ull) == 0ull) return 0u;
    return (unsigned int)meta->row_slot[g_row];
}

// Graph-captured Stage 1 (BF16 X): reads fixed meta_dev & 4-slot entry table; 0 graph breaks!
extern "C" __global__ void __launch_bounds__(128)
dsv41_lora_a_graph(const unsigned short* __restrict__ X,
                   const Dsv41LoraEntry* __restrict__ entries4,
                   float* __restrict__ H,
                   const Dsv41LoraMeta* __restrict__ meta,
                   int K, int R, int rank_stride, int row_offset) {
    if (meta->active_mask == 0ull) return;
    const int j0 = (int)blockIdx.x * 4;
    const int row = (int)blockIdx.y;
    if (row >= R || j0 >= rank_stride) return;
    const unsigned int s1 = dsv41_lora_row_slot(meta, row + row_offset);
    if (s1 == 0u || s1 > 4u) return;
    const Dsv41LoraEntry e = entries4[s1 - 1u];
    const int rank = (int)e.rank;
    if (rank <= 0 || j0 >= rank || e.a_ptr == 0ull || e.b_ptr == 0ull) return;
    if (e.scale * meta->slot_scale[s1 - 1u] == 0.0f) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nj = (rank - j0) < 4 ? (rank - j0) : 4;
    const unsigned short* A = reinterpret_cast<const unsigned short*>(e.a_ptr);
    const unsigned short* xrow = X + (long long)row * K;
    const int k4 = K >> 2;
    const uint2* x4 = reinterpret_cast<const uint2*>(xrow);
    const uint2* a4_0 = reinterpret_cast<const uint2*>(A + (long long)(j0 + 0) * K);
    const uint2* a4_1 = reinterpret_cast<const uint2*>(A + (long long)(j0 + (nj > 1 ? 1 : 0)) * K);
    const uint2* a4_2 = reinterpret_cast<const uint2*>(A + (long long)(j0 + (nj > 2 ? 2 : 0)) * K);
    const uint2* a4_3 = reinterpret_cast<const uint2*>(A + (long long)(j0 + (nj > 3 ? 3 : 0)) * K);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    for (int i = tid; i < k4; i += 128) {
        const uint2 xv = x4[i];
        const float x0 = bf2f((unsigned short)(xv.x & 0xFFFFu));
        const float x1 = bf2f((unsigned short)(xv.x >> 16));
        const float x2 = bf2f((unsigned short)(xv.y & 0xFFFFu));
        const float x3 = bf2f((unsigned short)(xv.y >> 16));
        auto dot4 = [&](const uint2 av, float a_in) -> float {
            a_in = fmaf(x0, bf2f((unsigned short)(av.x & 0xFFFFu)), a_in);
            a_in = fmaf(x1, bf2f((unsigned short)(av.x >> 16)), a_in);
            a_in = fmaf(x2, bf2f((unsigned short)(av.y & 0xFFFFu)), a_in);
            a_in = fmaf(x3, bf2f((unsigned short)(av.y >> 16)), a_in);
            return a_in;
        };
        acc[0] = dot4(a4_0[i], acc[0]);
        if (nj > 1) acc[1] = dot4(a4_1[i], acc[1]);
        if (nj > 2) acc[2] = dot4(a4_2[i], acc[2]);
        if (nj > 3) acc[3] = dot4(a4_3[i], acc[3]);
    }
    for (int k = (k4 << 2) + tid; k < K; k += 128) {
        const float xv = bf2f(xrow[k]);
        for (int r = 0; r < nj; ++r) acc[r] = fmaf(xv, bf2f(A[(long long)(j0 + r) * K + k]), acc[r]);
    }
    __shared__ float partials[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = acc[r];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) partials[r][warp] = s;
    }
    __syncthreads();
    if (tid < nj) {
        H[(long long)row * rank_stride + j0 + tid] =
            (partials[tid][0] + partials[tid][1]) + (partials[tid][2] + partials[tid][3]);
    }
}

// Graph-captured Stage 1 (FP8 E4M3 + UE8M0 X): used for shared_w2 without extra BF16 materialization.
extern "C" __global__ void __launch_bounds__(128)
dsv41_lora_a_fp8_graph(const unsigned char* __restrict__ X_codes,
                       const unsigned char* __restrict__ X_scales,
                       const Dsv41LoraEntry* __restrict__ entries4,
                       float* __restrict__ H,
                       const Dsv41LoraMeta* __restrict__ meta,
                       int K, int R, int rank_stride, int row_offset) {
    if (meta->active_mask == 0ull) return;
    const int j0 = (int)blockIdx.x * 4;
    const int row = (int)blockIdx.y;
    if (row >= R || j0 >= rank_stride) return;
    const unsigned int s1 = dsv41_lora_row_slot(meta, row + row_offset);
    if (s1 == 0u || s1 > 4u) return;
    const Dsv41LoraEntry e = entries4[s1 - 1u];
    const int rank = (int)e.rank;
    if (rank <= 0 || j0 >= rank || e.a_ptr == 0ull || e.b_ptr == 0ull) return;
    if (e.scale * meta->slot_scale[s1 - 1u] == 0.0f) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nj = (rank - j0) < 4 ? (rank - j0) : 4;
    const unsigned short* A = reinterpret_cast<const unsigned short*>(e.a_ptr);
    const unsigned char* xrow = X_codes + (long long)row * K;
    const unsigned char* srow = X_scales + (long long)row * (K >> 5);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    for (int k = tid; k < K; k += 128) {
        const float xv = dsv41_lora_e4m3_decode(xrow[k], srow[k >> 5]);
        acc[0] = fmaf(xv, bf2f(A[(long long)(j0 + 0) * K + k]), acc[0]);
        if (nj > 1) acc[1] = fmaf(xv, bf2f(A[(long long)(j0 + 1) * K + k]), acc[1]);
        if (nj > 2) acc[2] = fmaf(xv, bf2f(A[(long long)(j0 + 2) * K + k]), acc[2]);
        if (nj > 3) acc[3] = fmaf(xv, bf2f(A[(long long)(j0 + 3) * K + k]), acc[3]);
    }
    __shared__ float partials[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = acc[r];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) partials[r][warp] = s;
    }
    __syncthreads();
    if (tid < nj) {
        H[(long long)row * rank_stride + j0 + tid] =
            (partials[tid][0] + partials[tid][1]) + (partials[tid][2] + partials[tid][3]);
    }
}

// Graph-captured Stage 2 (BF16): Y += scale * H @ B, 0-ULP no-op when active_mask == 0!
extern "C" __global__ void __launch_bounds__(256)
dsv41_lora_b_add_bf16_graph(const float* __restrict__ H,
                            const Dsv41LoraEntry* __restrict__ entries4,
                            unsigned short* __restrict__ Y,
                            const Dsv41LoraMeta* __restrict__ meta,
                            int N, int R, int rank_stride, int row_offset) {
    if (meta->active_mask == 0ull) return;
    const int col4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int row = (int)blockIdx.y;
    const int n4 = N >> 2;
    if (col4 >= n4 || row >= R) return;
    const unsigned int s1 = dsv41_lora_row_slot(meta, row + row_offset);
    if (s1 == 0u || s1 > 4u) return;
    const Dsv41LoraEntry e = entries4[s1 - 1u];
    const int rank = (int)e.rank;
    const float scale = e.scale * meta->slot_scale[s1 - 1u];
    if (rank <= 0 || e.b_ptr == 0ull || scale == 0.0f) return;

    const float* hrow = H + (long long)row * rank_stride;
    const uint2* B4 = reinterpret_cast<const uint2*>(e.b_ptr);
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    float s0 = 0.0f, s1v = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < rank; ++j) {
        const float hj = hrow[j];
        const uint2 bv = B4[(long long)j * n4 + col4];
        s0 = fmaf(hj, bf2f((unsigned short)(bv.x & 0xFFFFu)), s0);
        s1v = fmaf(hj, bf2f((unsigned short)(bv.x >> 16)), s1v);
        s2 = fmaf(hj, bf2f((unsigned short)(bv.y & 0xFFFFu)), s2);
        s3 = fmaf(hj, bf2f((unsigned short)(bv.y >> 16)), s3);
    }
    uint2* Y4 = reinterpret_cast<uint2*>(Y);
    const long long idx4 = (long long)row * n4 + col4;
    const uint2 yv = Y4[idx4];
    const __nv_bfloat162 lo = __floats2bfloat162_rn(
        bf2f((unsigned short)(yv.x & 0xFFFFu)) + s0 * scale,
        bf2f((unsigned short)(yv.x >> 16)) + s1v * scale);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(
        bf2f((unsigned short)(yv.y & 0xFFFFu)) + s2 * scale,
        bf2f((unsigned short)(yv.y >> 16)) + s3 * scale);
    uint2 out4;
    out4.x = *reinterpret_cast<const unsigned int*>(&lo);
    out4.y = *reinterpret_cast<const unsigned int*>(&hi);
    Y4[idx4] = out4;
}

// Graph-captured Stage 2 (F32): Y += scale * H @ B, 0-ULP no-op when active_mask == 0!
extern "C" __global__ void __launch_bounds__(256)
dsv41_lora_b_add_f32_graph(const float* __restrict__ H,
                           const Dsv41LoraEntry* __restrict__ entries4,
                           float* __restrict__ Y,
                           const Dsv41LoraMeta* __restrict__ meta,
                           int N, int R, int rank_stride, int row_offset) {
    if (meta->active_mask == 0ull) return;
    const int col4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int row = (int)blockIdx.y;
    const int n4 = N >> 2;
    if (col4 >= n4 || row >= R) return;
    const unsigned int s1 = dsv41_lora_row_slot(meta, row + row_offset);
    if (s1 == 0u || s1 > 4u) return;
    const Dsv41LoraEntry e = entries4[s1 - 1u];
    const int rank = (int)e.rank;
    const float scale = e.scale * meta->slot_scale[s1 - 1u];
    if (rank <= 0 || e.b_ptr == 0ull || scale == 0.0f) return;

    const float* hrow = H + (long long)row * rank_stride;
    const uint2* B4 = reinterpret_cast<const uint2*>(e.b_ptr);
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    float s0 = 0.0f, s1v = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < rank; ++j) {
        const float hj = hrow[j];
        const uint2 bv = B4[(long long)j * n4 + col4];
        s0 = fmaf(hj, bf2f((unsigned short)(bv.x & 0xFFFFu)), s0);
        s1v = fmaf(hj, bf2f((unsigned short)(bv.x >> 16)), s1v);
        s2 = fmaf(hj, bf2f((unsigned short)(bv.y & 0xFFFFu)), s2);
        s3 = fmaf(hj, bf2f((unsigned short)(bv.y >> 16)), s3);
    }
    float4* Y4 = reinterpret_cast<float4*>(Y);
    const long long idx4 = (long long)row * n4 + col4;
    float4 yv = Y4[idx4];
    yv.x += s0 * scale;
    yv.y += s1v * scale;
    yv.z += s2 * scale;
    yv.w += s3 * scale;
    Y4[idx4] = yv;
}

// Grouped _ExpertLoRABank Stage 1 (FP8 pair activations): 1 launch over all R * topk pairs!
extern "C" __global__ void __launch_bounds__(128)
dsv41_lora_expert_bank_a_fp8_graph(const unsigned char* __restrict__ X_codes,
                                   const unsigned char* __restrict__ X_scales,
                                   const int* __restrict__ pair_tok,
                                   const int* __restrict__ picks,
                                   const Dsv41LoraExpertBank* __restrict__ banks4,
                                   float* __restrict__ H,
                                   const Dsv41LoraMeta* __restrict__ meta,
                                   int K, int pairs, int topk, int rank_stride) {
    if (meta->active_mask == 0ull) return;
    const int j0 = (int)blockIdx.x * 4;
    const int pair_idx = (int)blockIdx.y;
    if (pair_idx >= pairs || j0 >= rank_stride) return;
    const int tok_k = pair_tok[pair_idx];
    if (tok_k < 0) return;
    const int row = tok_k / topk;
    const unsigned int s1 = dsv41_lora_row_slot(meta, row);
    if (s1 == 0u || s1 > 4u) return;
    const Dsv41LoraExpertBank bank = banks4[s1 - 1u];
    const int rank = (int)bank.rank;
    if (rank <= 0 || j0 >= rank || bank.a_bank_ptr == 0ull || bank.b_bank_ptr == 0ull || bank.exp_to_bank == 0ull) return;
    const int exp = picks[tok_k];
    if (exp < 0 || (unsigned int)exp >= bank.num_experts) return;
    const int bidx = reinterpret_cast<const int*>(bank.exp_to_bank)[exp];
    if (bidx < 0) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nj = (rank - j0) < 4 ? (rank - j0) : 4;
    const unsigned short* A = reinterpret_cast<const unsigned short*>(bank.a_bank_ptr) + (long long)bidx * rank * K;
    const unsigned char* xrow = X_codes + (long long)pair_idx * K;
    const unsigned char* srow = X_scales + (long long)pair_idx * (K >> 5);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    for (int k = tid; k < K; k += 128) {
        const float xv = dsv41_lora_e4m3_decode(xrow[k], srow[k >> 5]);
        acc[0] = fmaf(xv, bf2f(A[(long long)(j0 + 0) * K + k]), acc[0]);
        if (nj > 1) acc[1] = fmaf(xv, bf2f(A[(long long)(j0 + 1) * K + k]), acc[1]);
        if (nj > 2) acc[2] = fmaf(xv, bf2f(A[(long long)(j0 + 2) * K + k]), acc[2]);
        if (nj > 3) acc[3] = fmaf(xv, bf2f(A[(long long)(j0 + 3) * K + k]), acc[3]);
    }
    __shared__ float partials[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = acc[r];
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) partials[r][warp] = s;
    }
    __syncthreads();
    if (tid < nj) {
        H[(long long)pair_idx * rank_stride + j0 + tid] =
            (partials[tid][0] + partials[tid][1]) + (partials[tid][2] + partials[tid][3]);
    }
}

// Grouped _ExpertLoRABank Stage 2 (BF16 pair partials): Y_part[pair_idx] += scale * H[pair_idx] @ B_bank[bidx]!
extern "C" __global__ void __launch_bounds__(256)
dsv41_lora_expert_bank_b_add_bf16_graph(const float* __restrict__ H,
                                        const int* __restrict__ pair_tok,
                                        const int* __restrict__ picks,
                                        const Dsv41LoraExpertBank* __restrict__ banks4,
                                        unsigned short* __restrict__ Y_part,
                                        const Dsv41LoraMeta* __restrict__ meta,
                                        int N, int pairs, int topk, int rank_stride) {
    if (meta->active_mask == 0ull) return;
    const int col4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int pair_idx = (int)blockIdx.y;
    const int n4 = N >> 2;
    if (col4 >= n4 || pair_idx >= pairs) return;
    const int tok_k = pair_tok[pair_idx];
    if (tok_k < 0) return;
    const int row = tok_k / topk;
    const unsigned int s1 = dsv41_lora_row_slot(meta, row);
    if (s1 == 0u || s1 > 4u) return;
    const Dsv41LoraExpertBank bank = banks4[s1 - 1u];
    const int rank = (int)bank.rank;
    if (rank <= 0 || bank.b_bank_ptr == 0ull || bank.exp_to_bank == 0ull) return;
    const int exp = picks[tok_k];
    if (exp < 0 || (unsigned int)exp >= bank.num_experts) return;
    const int bidx = reinterpret_cast<const int*>(bank.exp_to_bank)[exp];
    if (bidx < 0) return;
    const float base_scale = (bank.exp_scales != 0ull) ? reinterpret_cast<const float*>(bank.exp_scales)[bidx] : bank.scale;
    const float scale = base_scale * meta->slot_scale[s1 - 1u];
    if (scale == 0.0f) return;

    const float* hrow = H + (long long)pair_idx * rank_stride;
    const uint2* B4 = reinterpret_cast<const uint2*>(
        reinterpret_cast<const unsigned short*>(bank.b_bank_ptr) + (long long)bidx * rank * N);
    auto bf2f = [](unsigned short u) -> float { return __uint_as_float((unsigned int)u << 16); };
    float s0 = 0.0f, s1v = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < rank; ++j) {
        const float hj = hrow[j];
        const uint2 bv = B4[(long long)j * n4 + col4];
        s0 = fmaf(hj, bf2f((unsigned short)(bv.x & 0xFFFFu)), s0);
        s1v = fmaf(hj, bf2f((unsigned short)(bv.x >> 16)), s1v);
        s2 = fmaf(hj, bf2f((unsigned short)(bv.y & 0xFFFFu)), s2);
        s3 = fmaf(hj, bf2f((unsigned short)(bv.y >> 16)), s3);
    }
    uint2* Y4 = reinterpret_cast<uint2*>(Y_part);
    const long long idx4 = (long long)pair_idx * n4 + col4;
    const uint2 yv = Y4[idx4];
    const __nv_bfloat162 lo = __floats2bfloat162_rn(
        bf2f((unsigned short)(yv.x & 0xFFFFu)) + s0 * scale,
        bf2f((unsigned short)(yv.x >> 16)) + s1v * scale);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(
        bf2f((unsigned short)(yv.y & 0xFFFFu)) + s2 * scale,
        bf2f((unsigned short)(yv.y >> 16)) + s3 * scale);
    uint2 out4;
    out4.x = *reinterpret_cast<const unsigned int*>(&lo);
    out4.y = *reinterpret_cast<const unsigned int*>(&hi);
    Y4[idx4] = out4;
}

// Short-context exact visible-prefix selection (MiaAI 0050):
// For end <= ratio * K, every visible compressed key [0, nvis) fits in K without scoring or top-k.
// grid = (rows, 1, 1), block = (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
dsv41_iota_vis(int* __restrict__ sel, int* __restrict__ cnt,
               const long long* __restrict__ pos64, int rows, int K, int ratio) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const long long q = pos64[r];
    int nvis = (q >= 0 && ratio > 0) ? (int)((q + 1LL) / (long long)ratio) : 0;
    if (nvis > K) nvis = K;
    int* row = sel + (long long)r * K;
    for (int j = tid; j < K; j += blockDim.x) {
        row[j] = (j < nvis) ? j : -1;
    }
    if (tid == 0) cnt[r] = nvis;
}

// ------------------------------------------------------------------------------------------------
// Wave 1 P2: Certified Zero-KLD lm_head Screen, Q2_S64 Draft Screen + Top-128 Rerank,
//            L2-Resident Q4_M256 Folded Markov, and TP2 dspark_dist_topk (4096 packed u32).
// ------------------------------------------------------------------------------------------------

__device__ __forceinline__ float p2_bf16_to_f32(unsigned short u) {
    return __uint_as_float((unsigned int)u << 16);
}

__device__ __forceinline__ float p2_bf16_dot_fixed(const unsigned short* __restrict__ x_row,
                                                   const unsigned short* __restrict__ w_row,
                                                   int D, int lane) {
    float acc = 0.0f;
    for (int i = lane; i < D; i += 32) {
        acc = fmaf(p2_bf16_to_f32(x_row[i]), p2_bf16_to_f32(w_row[i]), acc);
    }
    for (int m = 1; m < 32; m <<= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    return acc;
}

__device__ __forceinline__ bool p2_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ unsigned short p2_f16_order_key(float v) {
    unsigned short bits;
    if (isnan(v)) {
        bits = 0xFC00u;  // -inf
    } else {
        const float clamped = fminf(fmaxf(v, -65504.0f), 65504.0f);
        const __half h = __float2half_rn(clamped);
        bits = *reinterpret_cast<const unsigned short*>(&h);
        if (bits == 0x8000u) bits = 0u;
    }
    return (bits & 0x8000u) ? (unsigned short)(~bits) : (unsigned short)(bits | 0x8000u);
}

__device__ __forceinline__ float p2_f16_from_order_key(unsigned short key) {
    const unsigned short bits = (key & 0x8000u) ? (unsigned short)(key & 0x7FFFu) : (unsigned short)(~key);
    const __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

// 1a. One-time BF16 -> per-32 INT8 shadow + upward-rounded Cauchy-Schwarz bound c_r packer.
// Grid: ((V + 7) / 8, 1, 1), Block: 256 (1 warp per vocab row).
extern "C" __global__ void __launch_bounds__(256)
dsv41_head_pack_i8_cs(const unsigned short* __restrict__ w_bf16, int V, int D,
                      signed char* __restrict__ out_q,
                      float* __restrict__ out_s,
                      float* __restrict__ out_c) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * 8 + warp;
    if (r >= V || (D & 31) != 0) return;

    const int ng = D >> 5;
    const unsigned short* w_row = w_bf16 + (long long)r * D;
    signed char* q_row = out_q + (long long)r * D;
    float* s_row = out_s + (long long)r * ng;

    double err_sq = 0.0;
    double w_sq = 0.0;
    for (int g = 0; g < ng; ++g) {
        const int j = (g << 5) + lane;
        const float wf = p2_bf16_to_f32(w_row[j]);
        float amax = fabsf(wf);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) s_row[g] = sc;
        const float qf = (sc > 0.0f) ? rintf(wf * inv) : 0.0f;
        const int qi = max(-127, min(127, (int)qf));
        q_row[j] = (signed char)qi;
        const double wq = (double)qi * (double)sc;
        const double wd = (double)wf;
        const double diff = wd - wq;
        err_sq += diff * diff;
        w_sq += wd * wd;
    }
    for (int o = 16; o > 0; o >>= 1) {
        err_sq += __shfl_xor_sync(0xFFFFFFFFu, err_sq, o);
        w_sq += __shfl_xor_sync(0xFFFFFFFFu, w_sq, o);
    }
    if (lane == 0) {
        const double eps_f32 = 1.1920928955078125e-7;
        const double fp_slack = fmax(1.0 / 1024.0, 2.0 * (double)(D + 16) * eps_f32);
        const double guard = 1.0 + (double)(D + 8) * eps_f32;
        const float c_f32 = (float)((sqrt(err_sq) + fp_slack * sqrt(w_sq)) * guard);
        out_c[r] = nextafterf(c_f32, __int_as_float(0x7F800000));
    }
}

// 1b. Certified Zero-KLD target lm_head Stage 1: INT8 shadow screen -> dot_q[R, V].
// Reads Q (315 MiB) and S (39.5 MiB) ONCE per 8-row tile (vs R times), using streaming __ldcs loads (0 spills).
// Grid: ((V + 7) / 8, 1, 1), Block: 256 (1 warp per vocab row).
extern "C" __global__ void __launch_bounds__(256)
dsv41_head_i8_screen(const unsigned short* __restrict__ X,
                     const signed char* __restrict__ Q,
                     const float* __restrict__ S,
                     float* __restrict__ Y,
                     int R, int V, int D) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int col = (int)blockIdx.x * 8 + warp;
    if (col >= V || (D & 31) != 0) return;

    const int ng = D >> 5;
    const signed char* q_row = Q + (long long)col * D;
    const float* s_row = S + (long long)col * ng;
    for (int r0 = 0; r0 < R; r0 += 8) {
        const int nr = min(8, R - r0);
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (int g = 0; g < ng; ++g) {
            const int j = (g << 5) + lane;
            const float qw = (float)__ldcs(q_row + j) * __ldcs(s_row + g);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < nr) acc[k] = fmaf(qw, p2_bf16_to_f32(X[(long long)(r0 + k) * D + j]), acc[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nr) {
                float a = acc[k];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
                if (lane == 0) Y[(long long)(r0 + k) * V + col] = a;
            }
        }
    }
}

// 1c. Certified Zero-KLD target lm_head Stage 2: Cauchy-Schwarz pruner + exact BF16 fixed split-K survivor rescore.
// Grid: (R, 1, 1), Block: 256 (8 warps per row).
extern "C" __global__ void __launch_bounds__(256)
dsv41_head_cs_rescore(const unsigned short* __restrict__ X,
                      const unsigned short* __restrict__ W_bf16,
                      const float* __restrict__ C_bounds,
                      float* __restrict__ Y,
                      int R, int V, int D, int top_k, int max_survivors) {
    const int r = (int)blockIdx.x;
    if (r >= R) return;
    constexpr int MAX_SURV = 1024;
    __shared__ float s_sq[8];
    __shared__ int s_bi[8];
    __shared__ float s_xnorm;
    __shared__ int s_seed_id[64];
    __shared__ float s_seed_val[64];
    __shared__ float s_tau;
    __shared__ int s_surv_cnt;
    __shared__ int s_surv_id[MAX_SURV];
    __shared__ float s_surv_val[MAX_SURV];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned short* x_row = X + (long long)r * D;
    float* row = Y + (long long)r * V;

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = p2_bf16_to_f32(x_row[i]);
        sq = fmaf(v, v, sq);
    }
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        const float guard = 1.0f + (float)(D + 16) * 1.1920929e-7f;
        s_xnorm = nextafterf(sqrtf(tot) * guard, __int_as_float(0x7F800000));
        s_surv_cnt = 0;
    }
    __syncthreads();

    const int K_req = min(min(top_k, 64), V);
    if (!isfinite(s_xnorm) || K_req <= 0) {
        for (int c = warp; c < V; c += 8) {
            const float exact = p2_bf16_dot_fixed(x_row, W_bf16 + (long long)c * D, D, lane);
            if (lane == 0) row[c] = exact;
        }
        return;
    }

    float prev_v = __int_as_float(0x7F800000);
    int prev_i = 0;
    for (int k = 0; k < K_req; ++k) {
        float bv = -__int_as_float(0x7F800000);
        int bi = -1;
        for (int c = tid; c < V; c += 256) {
            const float v = row[c];
            const bool elig = (k == 0) || (v < prev_v) || (v == prev_v && c > prev_i);
            if (elig && (bi < 0 || p2_better(v, c, bv, bi))) {
                bv = v;
                bi = c;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (oi >= 0 && (bi < 0 || p2_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_sq[warp] = bv;
            s_bi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float best_v = -__int_as_float(0x7F800000);
            int best_i = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_bi[w] >= 0 && (best_i < 0 || p2_better(s_sq[w], s_bi[w], best_v, best_i))) {
                    best_v = s_sq[w];
                    best_i = s_bi[w];
                }
            }
            s_seed_id[k] = best_i;
            s_sq[0] = best_v;
        }
        __syncthreads();
        prev_v = s_sq[0];
        prev_i = s_seed_id[k];
    }

    for (int k = warp; k < K_req; k += 8) {
        const int tok = s_seed_id[k];
        if (tok >= 0 && tok < V) {
            const float exact = p2_bf16_dot_fixed(x_row, W_bf16 + (long long)tok * D, D, lane);
            if (lane == 0) s_seed_val[k] = exact;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mn = __int_as_float(0x7F800000);
        for (int k = 0; k < K_req; ++k) {
            if (s_seed_id[k] >= 0 && s_seed_val[k] < mn) mn = s_seed_val[k];
        }
        s_tau = mn;
    }
    __syncthreads();

    const float tk = s_tau;
    const float xn = s_xnorm;
    const int cap = min(max_survivors > 0 ? max_survivors : MAX_SURV, MAX_SURV);
    for (int c = tid; c < V; c += 256) {
        const float dq = row[c];
        const float ub = fmaf(xn, C_bounds[c], dq);
        if (!isfinite(ub) || !(ub < tk)) {
            const int pos = atomicAdd(&s_surv_cnt, 1);
            if (pos < MAX_SURV) s_surv_id[pos] = c;
        }
    }
    __syncthreads();
    const int n_surv = s_surv_cnt;
    if (!isfinite(tk) || n_surv > cap) {
        for (int c = warp; c < V; c += 8) {
            const float exact = p2_bf16_dot_fixed(x_row, W_bf16 + (long long)c * D, D, lane);
            if (lane == 0) row[c] = exact;
        }
        return;
    }

    for (int idx = warp; idx < n_surv; idx += 8) {
        const int tok = s_surv_id[idx];
        const float exact = p2_bf16_dot_fixed(x_row, W_bf16 + (long long)tok * D, D, lane);
        if (lane == 0) s_surv_val[idx] = exact;
    }
    __syncthreads();
    const float pruned_floor = tk - 1.0f;
    for (int c = tid; c < V; c += 256) {
        if (row[c] > pruned_floor) row[c] = pruned_floor;
    }
    __syncthreads();
    for (int idx = tid; idx < n_surv; idx += 256) {
        row[s_surv_id[idx]] = s_surv_val[idx];
    }
}

// 2a. One-time Q2_S64 packer (4 levels {-3,-1,+1,+3} * step_f16 per 64 weights; ~165 MiB codes).
// Grid: ((V + 7) / 8, 1, 1), Block: 256 (1 warp per vocab row).
extern "C" __global__ void __launch_bounds__(256)
dsv41_q2_s64_pack(const unsigned short* __restrict__ w_bf16, int V, int D,
                  unsigned char* __restrict__ out_codes,
                  __half* __restrict__ out_scales) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int r = (int)blockIdx.x * 8 + warp;
    if (r >= V || (D & 63) != 0) return;

    const int ng = D >> 6;
    const unsigned short* w_row = w_bf16 + (long long)r * D;
    unsigned char* c_row = out_codes + (long long)r * (D >> 2);
    __half* s_row = out_scales + (long long)r * ng;

    for (int g = 0; g < ng; ++g) {
        const int j0 = (g << 6) + lane * 2;
        const float v0 = p2_bf16_to_f32(w_row[j0]);
        const float v1 = p2_bf16_to_f32(w_row[j0 + 1]);
        float amax = fmaxf(fabsf(v0), fabsf(v1));
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
        float step = (amax > 0.0f) ? (amax / 3.5f) : 0.0f;
        if (step > 0.0f) {
            for (int it = 0; it < 2; ++it) {
                const float thr = 2.0f * step;
                const float a0 = fabsf(v0), a1 = fabsf(v1);
                const float l0 = (a0 >= thr) ? 3.0f : 1.0f;
                const float l1 = (a1 >= thr) ? 3.0f : 1.0f;
                float num = a0 * l0 + a1 * l1;
                float den = l0 * l0 + l1 * l1;
                for (int o = 16; o > 0; o >>= 1) {
                    num += __shfl_xor_sync(0xFFFFFFFFu, num, o);
                    den += __shfl_xor_sync(0xFFFFFFFFu, den, o);
                }
                if (den > 0.0f) step = num / den;
            }
        }
        const __half sh = __float2half_rn(fminf(fmaxf(step, 0.0f), 65504.0f));
        const float sc = __half2float(sh);
        if (lane == 0) s_row[g] = sh;
        const float thr = 2.0f * sc;
        const unsigned int q0 = (v0 < -thr) ? 0u : ((v0 < 0.0f) ? 1u : ((v0 < thr) ? 2u : 3u));
        const unsigned int q1 = (v1 < -thr) ? 0u : ((v1 < 0.0f) ? 1u : ((v1 < thr) ? 2u : 3u));
        const unsigned int pair = q0 | (q1 << 2);
        const unsigned int hi_pair = __shfl_xor_sync(0xFFFFFFFFu, pair, 1);
        if ((lane & 1) == 0) {
            c_row[g * 16 + (lane >> 1)] = (unsigned char)(pair | (hi_pair << 4));
        }
    }
}

// 2b. Q2_S64 draft-head screen -> approximate logits[R, V].
// Grid: ((V + 7) / 8, 1, 1), Block: 256 (1 warp per vocab row).
extern "C" __global__ void __launch_bounds__(256)
dsv41_q2_s64_head_screen(const unsigned short* __restrict__ X,
                         const unsigned char* __restrict__ W_q2,
                         const __half* __restrict__ S_f16,
                         float* __restrict__ Y,
                         int R, int V, int D) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int col = (int)blockIdx.x * 8 + warp;
    if (col >= V || (D & 63) != 0) return;

    const int ng = D >> 6;
    const unsigned char* c_row = W_q2 + (long long)col * (D >> 2);
    const __half* s_row = S_f16 + (long long)col * ng;

    for (int r = 0; r < R; ++r) {
        const unsigned short* x_row = X + (long long)r * D;
        float acc = 0.0f;
        for (int g = 0; g < ng; ++g) {
            const float sc = __half2float(s_row[g]);
            const unsigned char byte = c_row[g * 16 + (lane >> 1)];
            const unsigned int shift = (lane & 1) ? 4u : 0u;
            const float w0 = (float)((int)((byte >> shift) & 3u) * 2 - 3);
            const float w1 = (float)((int)((byte >> (shift + 2u)) & 3u) * 2 - 3);
            const int j0 = (g << 6) + lane * 2;
            const float prod = w0 * p2_bf16_to_f32(x_row[j0]) + w1 * p2_bf16_to_f32(x_row[j0 + 1]);
            acc = fmaf(prod, sc, acc);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        if (lane == 0) Y[(long long)r * V + col] = acc;
    }
}

// 2c. Exact BF16 top-128 target rerank over screened logits[R, V] using already-resident target BF16 head.
// Grid: (R, 1, 1), Block: 256 (8 warps per row).
extern "C" __global__ void __launch_bounds__(256)
dsv41_bf16_head_rerank_top128(const unsigned short* __restrict__ X,
                              const unsigned short* __restrict__ W_bf16,
                              float* __restrict__ Y,
                              int R, int V, int D) {
    const int r = (int)blockIdx.x;
    if (r >= R) return;
    constexpr int TOPK = 128;
    constexpr int PER_W = 16;
    __shared__ int cand_id[TOPK];
    __shared__ float cand_val[TOPK];
    __shared__ float s_min;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned short* x_row = X + (long long)r * D;
    float* row = Y + (long long)r * V;

    const int slo = (V * warp) / 8;
    const int shi = (V * (warp + 1)) / 8;
    const int k_loc = min(PER_W, shi - slo);

    float prev_v = __int_as_float(0x7F800000);
    int prev_i = 0;
    for (int k = 0; k < PER_W; ++k) {
        float bv = -__int_as_float(0x7F800000);
        int bi = -1;
        if (k < k_loc) {
            for (int c = slo + lane; c < shi; c += 32) {
                const float v = row[c];
                const bool elig = (k == 0) || (v < prev_v) || (v == prev_v && c > prev_i);
                if (elig && (bi < 0 || p2_better(v, c, bv, bi))) {
                    bv = v;
                    bi = c;
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (oi >= 0 && (bi < 0 || p2_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
        }
        if (lane == 0) {
            cand_id[warp * PER_W + k] = bi;
            cand_val[warp * PER_W + k] = bv;
        }
        prev_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
        prev_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
    }
    __syncthreads();

    for (int idx = warp; idx < TOPK; idx += 8) {
        const int tok = cand_id[idx];
        if (tok >= 0 && tok < V) {
            const float exact = p2_bf16_dot_fixed(x_row, W_bf16 + (long long)tok * D, D, lane);
            if (lane == 0) cand_val[idx] = exact;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mn = __int_as_float(0x7F800000);
        for (int i = 0; i < TOPK; ++i) {
            if (cand_id[i] >= 0 && cand_val[i] < mn) mn = cand_val[i];
        }
        s_min = mn;
    }
    __syncthreads();
    const float ceil_val = s_min - 1e-3f;
    if (isfinite(ceil_val)) {
        for (int c = tid; c < V; c += 256) {
            if (row[c] > ceil_val) row[c] = ceil_val;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < TOPK; idx += 256) {
        const int tok = cand_id[idx];
        if (tok >= 0 && tok < V) row[tok] = cand_val[idx];
    }
}

// 3a. One-time L2-resident Q4_M256 Markov W2 packer: BF16 [id0..id0+V, R_mk] -> u8 [V, R_mk/2] + half2 (scale, min) [V].
// 66.2 MiB -> 16.27 MiB total (8.14 MiB/rank TP2 -> 100% L2-resident on GB10 24 MiB L2!).
// Grid: ((V + 7) / 8, 1, 1), Block: 256 (1 warp per vocab row).
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_pack_q4_m256(const unsigned short* __restrict__ w2,
                             int id0, int V, int vocab, int R_mk,
                             unsigned char* __restrict__ out_q,
                             __half2* __restrict__ out_sm) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int col = (int)blockIdx.x * 8 + warp;
    if (col >= V || R_mk != 256) return;

    const int cid = id0 + col;
    float vals[8];
    float vmin = __int_as_float(0x7F800000);
    float vmax = -__int_as_float(0x7F800000);
    if (cid >= 0 && cid < vocab) {
        const unsigned short* w2row = w2 + (long long)cid * 256;
        const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
        const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float f = p2_bf16_to_f32(h8[q]);
            vals[q] = isfinite(f) ? f : 0.0f;
            vmin = fminf(vmin, vals[q]);
            vmax = fmaxf(vmax, vals[q]);
        }
    } else {
#pragma unroll
        for (int q = 0; q < 8; ++q) vals[q] = 0.0f;
        vmin = 0.0f;
        vmax = 0.0f;
    }
    for (int o = 16; o > 0; o >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, o));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, o));
    }
    const __half mn_h = __float2half_rn(fminf(fmaxf(vmin, -65504.0f), 65504.0f));
    const float mn = __half2float(mn_h);
    const float span = fmaxf(vmax - mn, 0.0f);
    const __half sc_h = __float2half_rn(fminf(fmaxf(span / 15.0f, 0.0f), 65504.0f));
    const float sc = __half2float(sc_h);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0) out_sm[col] = __halves2half2(sc_h, mn_h);

    unsigned char packed[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int n0 = (sc > 0.0f) ? max(0, min(15, (int)rintf((vals[2 * q] - mn) * inv))) : 0;
        const int n1 = (sc > 0.0f) ? max(0, min(15, (int)rintf((vals[2 * q + 1] - mn) * inv))) : 0;
        packed[q] = (unsigned char)(n0 | (n1 << 4));
    }
    *reinterpret_cast<unsigned int*>(out_q + (long long)col * 128 + lane * 4) =
        *reinterpret_cast<const unsigned int*>(packed);
}

// 3b. L2-resident Q4_M256 full-vocab Markov scoring + single-launch folded confidence hop!
// Reads 128 B/row (uint32/lane) of L2-resident Q4_M256 W2 across S <= 4 slots; blockIdx.x == 0 folds confidence!
// Grid: ((V + 7) / 8, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_scores_full_q4_m256(const float* __restrict__ lg, long long ld, int V, int id0,
                                    int n_slots, int width, int logit_width, int step_i, int vocab,
                                    const long long* __restrict__ row_ids,
                                    const int* __restrict__ prev_toks,
                                    const unsigned short* __restrict__ w1,
                                    const unsigned char* __restrict__ w2_q4,
                                    const __half2* __restrict__ w2_sm,
                                    int R_mk, float alpha, float beta,
                                    const unsigned short* __restrict__ hid,
                                    const float* __restrict__ cw,
                                    int D,
                                    float* __restrict__ out_scores,
                                    float* __restrict__ out_conf) {
    __shared__ float s_w1[4][256];
    __shared__ float s_w1_sum[4];
    __shared__ int s_valid[4];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slots_use = n_slots < 4 ? n_slots : 4;

    for (int s = 0; s < slots_use; ++s) {
        const long long prev = (step_i == 0)
            ? row_ids[(long long)s * width]
            : (long long)prev_toks[(long long)s * width + (step_i - 1)];
        const bool ok = (prev >= 0 && prev < (long long)vocab);
        if (tid == 0) s_valid[s] = ok ? 1 : 0;
        if (ok && R_mk == 256) {
            s_w1[s][tid] = p2_bf16_to_f32(w1[prev * 256 + tid]);
        } else {
            s_w1[s][tid] = 0.0f;
        }
    }
    __syncthreads();

    // Compute S_w1 = sum(w1[prev]) for algebraic Q4_M256 dot fold + fold confidence directly in blockIdx.x == 0!
    if (warp < slots_use) {
        float sw = 0.0f;
        float cf = 0.0f;
        for (int j = lane; j < 256; j += 32) {
            const float e = s_w1[warp][j];
            sw += e;
            if (blockIdx.x == 0 && out_conf != nullptr && cw != nullptr) {
                cf = fmaf(e, cw[D + j], cf);
            }
        }
        if (blockIdx.x == 0 && out_conf != nullptr && cw != nullptr && hid != nullptr) {
            const int h_row = warp * width + step_i;
            const unsigned short* hp = hid + (long long)h_row * D;
            for (int t = lane; t < D; t += 32) {
                cf = fmaf(p2_bf16_to_f32(hp[t]), cw[t], cf);
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, o);
            cf += __shfl_xor_sync(0xFFFFFFFFu, cf, o);
        }
        if (lane == 0) {
            s_w1_sum[warp] = sw;
            if (blockIdx.x == 0 && out_conf != nullptr && cw != nullptr && hid != nullptr) {
                out_conf[warp * width + step_i] = (float)(1.0 / (1.0 + exp(-(double)cf)));
            }
        }
    }
    __syncthreads();

    const int col = (int)blockIdx.x * 8 + warp;
    if (col >= V) return;
    const int cid = id0 + col;
    const bool cid_ok = (cid >= 0 && cid < vocab);

    if (R_mk == 256 && cid_ok) {
        const unsigned int raw4 = *reinterpret_cast<const unsigned int*>(w2_q4 + (long long)col * 128 + lane * 4);
        const float2 sm = __half22float2(w2_sm[col]);
        const float sc = sm.x;
        const float mn = sm.y;
        const int br = lane * 8;
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * logit_width + step_i) * ld + col];
            if (!s_valid[s]) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            float acc = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const unsigned int byte = (raw4 >> (q * 8)) & 0xFFu;
                acc = fmaf(s_w1[s][br + 2 * q], (float)(byte & 0xFu), acc);
                acc = fmaf(s_w1[s][br + 2 * q + 1], (float)(byte >> 4), acc);
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
            if (lane == 0) {
                const float bias = fmaf(sc, acc, mn * s_w1_sum[s]);
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + bias) : (alpha * base + beta * bias);
            }
        }
    } else {
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * logit_width + step_i) * ld + col];
            if (lane == 0) out_scores[(long long)s * V + col] = base;
        }
    }
}

// 3c. L2-resident Q4_M256 Pos-0 anchor Markov scoring under TREE=2 + EMC=1 (`dsCandidatesFastMarkovQ4`).
// Exact Q4_M256 twin of dsv41_ds_markov_anchor_scores reading 8.14 MiB/rank (100% L2-resident on GB10) instead of 33.55 MiB BF16.
// Grid: ((V + 7) / 8, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_anchor_scores_q4_m256(const float* __restrict__ lg, long long ld, int V, int id0,
                                      const long long* __restrict__ row_ids, int width, int n_slots, int vocab,
                                      const unsigned short* __restrict__ w1,
                                      const unsigned char* __restrict__ w2_q4,
                                      const __half2* __restrict__ w2_sm,
                                      int R_mk, float alpha, float beta,
                                      float* __restrict__ out_scores) {
    __shared__ float s_w1[4][256];
    __shared__ float s_w1_sum[4];
    __shared__ int s_valid[4];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = (int)blockIdx.x * 8 + warp;
    const bool col_ok = (col < V);
    const int cid = id0 + col;
    const bool cid_ok = col_ok && (cid >= 0 && cid < vocab) && (R_mk == 256);

    unsigned int raw4 = 0u;
    float sc = 0.0f;
    float mn = 0.0f;
    if (cid_ok) {
        raw4 = *reinterpret_cast<const unsigned int*>(w2_q4 + (long long)col * 128 + lane * 4);
        const float2 sm = __half22float2(w2_sm[col]);
        sc = sm.x;
        mn = sm.y;
    }

    const int slots_cap = n_slots < 16 ? n_slots : 16;
    const int br = lane * 8;
    for (int s0 = 0; s0 < slots_cap; s0 += 4) {
        const int ns = (slots_cap - s0) < 4 ? (slots_cap - s0) : 4;
        for (int k = 0; k < ns; ++k) {
            const long long anc = row_ids[(long long)(s0 + k) * width];
            const bool ok = (anc >= 0 && anc < (long long)vocab && R_mk == 256);
            if (tid == 0) s_valid[k] = ok ? 1 : 0;
            s_w1[k][tid] = ok ? p2_bf16_to_f32(w1[anc * 256 + tid]) : 0.0f;
        }
        __syncthreads();
        if (warp < ns) {
            float sw = 0.0f;
            for (int j = lane; j < 256; j += 32) sw += s_w1[warp][j];
            for (int o = 16; o > 0; o >>= 1) sw += __shfl_xor_sync(0xFFFFFFFFu, sw, o);
            if (lane == 0) s_w1_sum[warp] = sw;
        }
        __syncthreads();

        if (col_ok) {
            for (int k = 0; k < ns; ++k) {
                const int s = s0 + k;
                const float base = lg[(long long)s * width * ld + col];
                if (!cid_ok || !s_valid[k]) {
                    if (lane == 0) out_scores[(long long)s * V + col] = base;
                    continue;
                }
                float acc = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const unsigned int byte = (raw4 >> (q * 8)) & 0xFFu;
                    acc = fmaf(s_w1[k][br + 2 * q], (float)(byte & 0xFu), acc);
                    acc = fmaf(s_w1[k][br + 2 * q + 1], (float)(byte >> 4), acc);
                }
                for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
                if (lane == 0) {
                    const float bias = fmaf(sc, acc, mn * s_w1_sum[k]);
                    out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + bias) : (alpha * base + beta * bias);
                }
            }
        }
        __syncthreads();
    }
}

// 4a. TP2 dspark_dist_topk Stage 1: local topk(k_dist <= 4096) packed as u32 (f16_order_key << 16) | (~local_id).
// Cuts AllGather payload 8x (16 KiB/row vs 129 KiB/row BF16) and frees ~0.82 GiB/rank of graph staging!
// Grid: (rows, 1, 1), Block: 256 (exact 2-pass 8-bit radix histogram on 16-bit f16 order key).
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_dist_topk_pack(const float* __restrict__ lg, long long ld, int V, int k_dist,
                        unsigned int* __restrict__ out_packed) {
    __shared__ int hist[256];
    __shared__ int s_hi, s_lo, s_need, s_out_n;
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* row = lg + (long long)r * ld;
    unsigned int* out = out_packed + (long long)r * k_dist;
    const int k = min(k_dist, V);

    // Pass 1: coarse histogram on top 8 bits of 16-bit f16_order_key
    hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < V; i += 256) {
        const unsigned short key = p2_f16_order_key(row[i]);
        atomicAdd(&hist[key >> 8], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int rem = k;
        int d = 255;
        for (; d > 0 && hist[d] < rem; --d) rem -= hist[d];
        s_hi = d;
        s_need = rem;
    }
    __syncthreads();

    // Pass 2: fine histogram on low 8 bits within winning hi-byte bucket
    const int hi_win = s_hi;
    hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < V; i += 256) {
        const unsigned short key = p2_f16_order_key(row[i]);
        if ((int)(key >> 8) == hi_win) atomicAdd(&hist[key & 255], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int rem = s_need;
        int d = 255;
        for (; d > 0 && hist[d] < rem; --d) rem -= hist[d];
        s_lo = d;
        s_need = rem;  // exact number of tie entries needed at thresh_key
        s_out_n = 0;
    }
    __syncthreads();

    const unsigned short thresh = (unsigned short)((hi_win << 8) | s_lo);
    // Pass 3a: emit strictly above threshold
    for (int i = tid; i < V; i += 256) {
        const unsigned short key = p2_f16_order_key(row[i]);
        if (key > thresh) {
            const int at = atomicAdd(&s_out_n, 1);
            if (at < k) out[at] = ((unsigned int)key << 16) | (unsigned int)(unsigned short)(~(unsigned short)i);
        }
    }
    __syncthreads();
    // Pass 3b: emit remaining ties at exact threshold
    for (int i = tid; i < V; i += 256) {
        const unsigned short key = p2_f16_order_key(row[i]);
        if (key == thresh) {
            const int at = atomicAdd(&s_out_n, 1);
            if (at < k) out[at] = ((unsigned int)key << 16) | (unsigned int)(unsigned short)(~(unsigned short)i);
        }
    }
    __syncthreads();
    for (int i = s_out_n + tid; i < k_dist; i += 256) out[i] = 0u;
}

// 4b. TP2 dspark_dist_topk Stage 2: merge W ranks' gathered packed u32 [W][rows][k_dist] -> [W][rows][2 * k_per_rank] f32.
// Writes exact `[W][rows][2 * k_per_rank]` layout expected by `ungather` & `Chain` (sorted global top-(W*k_per_rank)!).
// Grid: (rows, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_dist_topk_merge(const unsigned int* __restrict__ gathered, int W, int rows, int k_dist,
                         int vocab_lo_stride, int k_per_rank, float* __restrict__ out_cands) {
    __shared__ float s_bv[8];
    __shared__ int s_bi[8];
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = W * k_dist;
    const int out_k = W * k_per_rank;

    float prev_v = __int_as_float(0x7F800000);
    int prev_id = 0;
    for (int j = 0; j < out_k; ++j) {
        float bv = -__int_as_float(0x7F800000);
        int bi = -1;
        for (int idx = tid; idx < total; idx += 256) {
            const int w = idx / k_dist;
            const int pos = idx - w * k_dist;
            const unsigned int word = gathered[((long long)w * rows + r) * k_dist + pos];
            if (word == 0u) continue;
            const float val = p2_f16_from_order_key((unsigned short)(word >> 16));
            const int local_id = (int)(unsigned short)(~(unsigned short)(word & 0xFFFFu));
            const int gid = w * vocab_lo_stride + local_id;
            const bool elig = (j == 0) || (val < prev_v) || (val == prev_v && gid > prev_id);
            if (elig && (bi < 0 || p2_better(val, gid, bv, bi))) {
                bv = val;
                bi = gid;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (oi >= 0 && (bi < 0 || p2_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_bv[warp] = bv;
            s_bi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float best_v = -__int_as_float(0x7F800000);
            int best_i = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_bi[w] >= 0 && (best_i < 0 || p2_better(s_bv[w], s_bi[w], best_v, best_i))) {
                    best_v = s_bv[w];
                    best_i = s_bi[w];
                }
            }
            const int w_slot = j / k_per_rank;
            const int k_slot = j - w_slot * k_per_rank;
            float* o = out_cands + ((long long)w_slot * rows + r) * 2 * k_per_rank;
            o[k_slot] = (best_i >= 0) ? best_v : -__int_as_float(0x7F800000);
            o[k_per_rank + k_slot] = __int_as_float(best_i);
            s_bv[0] = best_v;
            s_bi[0] = best_i;
        }
        __syncthreads();
        prev_v = s_bv[0];
        prev_id = s_bi[0];
    }
}

}  // namespace dsv41_glue

#include "engram_fuse_dec.cuh"
