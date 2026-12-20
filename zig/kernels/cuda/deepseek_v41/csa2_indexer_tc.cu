// Wave 2 P1 CUDA:
//   1. 2D Tensor-Core "Throwaway-Logit" CSA2 Indexer (BM=64 x BN=64 over shared 132 B FP8 comp_ik in SMEM,
//      in-CTA 12-bit radix / warp-ballot topk=512 with deterministic (score_bits, ~pos) tie-breaking,
//      zero [Q, K] HBM materialization).
//   2. BlockUnion 8-Query Shared-KV Sparse MLA Prefill (<= 1,280 unique compressed-KV records in 67.1 KB SMEM
//      with automatic in-kernel overflow fallback to exact per-query path and exact online softmax rescaling).
//
// Built with -O3 --fmad=false, min_sm=90 (cvt.rn.f16x2.e4m3x2 + mma.sync.aligned.m16n8k16).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "common/qmm_frag.cuh"

namespace dsv41_csa2_tc {

constexpr int NT = 256;
constexpr int NW = NT / 32;  // 8 warps
constexpr unsigned FULL = 0xffffffffu;
constexpr int GB10_SMEM_CAP = 101376;

// Indexer geometry (DeepSeek-V4.1: 32 index heads x 128 dim, topk = 512, 132 B FP8+FP32-scale comp_ik).
constexpr int IH = 32;
constexpr int ID = 128;
constexpr int IK_BYTES = 132;
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int TOPK = 512;
constexpr int RING_CAP = 1024;
constexpr int RADIX12_BINS = 4096;
constexpr int QK_LD = 136;  // 128 + 8 bf16 padding to avoid SMEM bank conflicts

// BlockUnion geometry (8 adjacent queries, 4 heads/CTA, KT=32 keys/tile, <= 1,280 unique records).
constexpr int GROUP_Q = 8;
constexpr int BH = 4;
constexpr int QROWS = GROUP_Q * BH;  // 32 query-head rows
constexpr int KT = 32;
constexpr int D_HEAD = 512;
constexpr int NOPE = 448;
constexpr int VB = 576;
constexpr int SB = 8;
constexpr int MAX_UNION = 1280;
constexpr int HT_CAP = 2048;

// -------------------------------------------------------------------------------------------------------------
// ABI Structs (exact byte layouts asserted in kernels_shapes.zig)
// -------------------------------------------------------------------------------------------------------------

struct Csa2TcIndexArgs {
    const uint16_t* qi;   // [rows, 32, 128] bf16 (RoPE'd)
    const float* w;       // [rows, 32] fp32
    const uint8_t* ik;    // [phys_keys, 132] (128 e4m3 + 4 B fp32 scale)
    const int* pt;        // page table (null when psh == 0)
    const void* pos;      // int32 [1] (pos[0] + r) or int64 [rows]
    uint64_t* ring;       // [rows, nsplits, 1024] u64 compact candidate ring
    int* sel;             // [rows, 512] i32 (written directly when nsplits == 1)
    int* cnt;             // [rows] i32 visible counts (written directly when nsplits == 1)
    int rows;
    int nk;
    int ratio;
    int psh;
    int pos64;
    int nsplits;
    float w_scale;        // 1/sqrt(32) * 1/sqrt(128) = 1/64 = 0x1p-6f
    int _pad;
};

struct Csa2TcMergeArgs {
    const uint64_t* ring;  // [rows, nsplits, 1024] u64 (first 512 of each split valid)
    const void* pos;       // int32 [1] or int64 [rows]
    int* sel;              // [rows, 512] i32 ascending positions, -1 padded
    int* cnt;              // [rows] i32 visible counts
    int rows;
    int nsplits;
    int ratio;
    int pos64;
};

struct Csa2BlockUnionPlanArgs {
    const int* tok;       // [rows, t_stride] i32 selected compressed-KV logical indices (-1 pad)
    const int* cnt;       // [rows] i32 visible counts per query
    const int* pt;        // page table (null when psh == 0)
    int* u_phys;          // [cdiv(rows, 8), 1280] i32 deduplicated physical KV rows (ascending logical order)
    uint8_t* u_mask;      // [cdiv(rows, 8), 1280] u8 8-bit query membership bitmask
    int* u_cnt;           // [cdiv(rows, 8)] i32 unique count (0..1280) or -1 on overflow (> 1280)
    long long t_stride;
    int rows;
    int psh;
};

struct Csa2BlockUnionAttnArgs {
    const uint16_t* q;    // [rows, H, 512] bf16 (RoPE'd)
    const uint8_t* cv;    // compressed KV values [*, 576] u8 (row stride cvs)
    const uint8_t* csc;   // compressed KV scales [*, 8] u8 (row stride css)
    long long cvs;
    long long css;
    const int* tok;       // [rows, t_stride] i32 (used on overflow fallback u_cnt[g] < 0)
    long long t_stride;
    const int* cnt;       // [rows] i32
    const int* u_phys;    // [cdiv(rows, 8), 1280] i32
    const uint8_t* u_mask;// [cdiv(rows, 8), 1280] u8
    const int* u_cnt;     // [cdiv(rows, 8)] i32 (< 0 triggers exact per-query fallback)
    const uint8_t* sv;    // SWA ring values [ring, 576] u8
    const uint8_t* ssc;   // SWA ring scales [ring, 8] u8
    long long svs;
    long long sss;
    const int* lo;        // [rows] i32 SWA window start
    const int* pos;       // [1] i32 first row position (pos[0] + r)
    const int* pt;        // page table for compressed KV (used on overflow fallback when psh > 0)
    const float* sink;    // [H] fp32 attention sink logits
    const float* cs;      // [max_pos, 64] fp32 RoPE cos/sin table
    long long cs_stride;
    uint16_t* out;        // [groups, out_rows, hg * 512] bf16 group-major prefill output
    int rows;
    int H;
    int hg;
    int out_rows;
    int ring;
    int window;
    int psh;
    float scale;          // 1 / sqrt(512)
};

// -------------------------------------------------------------------------------------------------------------
// Shared Memory Layouts & GB10 <= 101,376 B Static Assertions
// -------------------------------------------------------------------------------------------------------------

struct IndexSmem {
    union {
        struct {
            uint16_t q[BM][QK_LD];     // 17,408 B
            uint16_t k[BN][QK_LD];     // 17,408 B
            float k_scale[BN];         //    256 B
        } tc;                          // 35,072 B
        struct {
            uint16_t hist[RADIX12_BINS]; // 8,192 B (12-bit radix histogram)
            uint64_t keys[RING_CAP];     // 8,192 B
            uint64_t out[RING_CAP];      // 8,192 B
            int pos_sh[TOPK];            // 2,048 B
            int warp_scan[32];           //   128 B
        } rx;                            // 26,752 B
    } stage;                             // 35,072 B
    float w[BM][IH];                     //  8,192 B
    uint32_t s_tile[BM][BN];             // 16,384 B
    uint32_t row_thresh[BM];             //    256 B
    int row_fill[BM];                    //    256 B
    int row_seen[BM];                    //    256 B
    int row_nvis[BM];                    //    256 B
    int meta[32];                        //    128 B
};

__device__ __forceinline__ int radix_shift(int pass) {
    switch (pass) {
        case 0: return 52;
        case 1: return 42;
        case 2: return 32;
        case 3: return 21;
        case 4: return 10;
        default: return 0;
    }
}

__device__ __forceinline__ int radix_bits(int pass) {
    switch (pass) {
        case 0: return 12;
        case 1: return 10;
        case 2: return 10;
        case 3: return 11;
        case 4: return 11;
        default: return 10;
    }
}

struct MergeSmem {
    int hist[RADIX12_BINS];  // 16,384 B
    int pos_sh[TOPK];        //  2,048 B
    int warp_scan[32];       //    128 B
    int meta[32];            //    128 B
};

struct PlanSmem {
    int ht_key[HT_CAP];          //  8,192 B
    uint32_t ht_mask[HT_CAP];    //  8,192 B
    uint64_t packed[HT_CAP];     // 16,384 B
    int meta[16];                //     64 B
};

struct UnionAttnSmem {
    uint16_t q[QROWS][D_HEAD];        // 32,768 B (8 queries x 4 heads x 512 bf16)
    uint8_t kv[KT * VB];              // 18,432 B (32 keys x 576 B swizzled FP8+BF16)
    uint8_t sc[KT * SB];              //    256 B (32 keys x 8 B UE8M0)
    int u_phys[MAX_UNION];            //  5,120 B (<= 1,280 unique physical KV IDs)
    uint8_t u_mask[MAX_UNION];        //  1,280 B (8-bit query membership mask)
    float s[QROWS][KT];               //  4,096 B (32 x 32 fp32 scaled/masked scores)
    uint16_t p[QROWS][KT];            //  2,048 B (32 x 32 bf16 softmax weights)
    float cs[GROUP_Q][64];            //  2,048 B (8 queries' RoPE cos/sin table)
    float m_row[QROWS];               //    128 B (exact online softmax max)
    float l_row[QROWS];               //    128 B (exact online softmax denom)
    float alpha_row[QROWS];           //    128 B (exact per-tile rescale factor)
    float tmp_row[QROWS];             //    128 B (epilogue af / den scratch)
    int q_pos[GROUP_Q];               //     32 B
    int q_lo[GROUP_Q];                //     32 B
    int q_cnt[GROUP_Q];               //     32 B
    float head_sink[BH];              //     16 B
    int tile_phys[KT];                //    128 B
    uint8_t tile_mask[KT];            //     32 B
    int pad[60];                      //    240 B (keeps 16 B alignment -> 67,072 B exact)
};

constexpr int INDEX_SMEM = sizeof(IndexSmem);
constexpr int MERGE_SMEM = sizeof(MergeSmem);
constexpr int PLAN_SMEM = sizeof(PlanSmem);
constexpr int ATTN_SMEM = sizeof(UnionAttnSmem);

static_assert(INDEX_SMEM == 60800 && INDEX_SMEM <= GB10_SMEM_CAP, "dsv41_csa2_tc_index SMEM exceeds GB10 cap");
static_assert(MERGE_SMEM == 18688 && MERGE_SMEM <= 49152 && MERGE_SMEM <= GB10_SMEM_CAP, "dsv41_csa2_tc_merge SMEM exceeds cap");
static_assert(PLAN_SMEM == 32832 && PLAN_SMEM <= 49152 && PLAN_SMEM <= GB10_SMEM_CAP, "dsv41_csa2_block_union_plan SMEM exceeds cap");
static_assert(ATTN_SMEM == 67072 && ATTN_SMEM <= GB10_SMEM_CAP, "dsv41_csa2_block_union_attn SMEM exceeds GB10 cap");

// -------------------------------------------------------------------------------------------------------------
// Device Primitives
// -------------------------------------------------------------------------------------------------------------

// Exact monotone float -> uint32 ordering matching topk_cuda.cu:36-42 (0 marks missing).
__device__ __forceinline__ uint32_t score_bits(float s) {
    int b = __float_as_int(s);
    if (s == 0.0f) b = 0;
    if (s != s) b = 0x7FC00000;
    if (b < 0) b ^= 0x7FFFFFFF;
    return static_cast<uint32_t>(b) ^ 0x80000000u;
}

__device__ __forceinline__ uint64_t pack_key(uint32_t ord, int pos) {
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(pos));
}

__device__ __forceinline__ int unpack_pos(uint64_t key) {
    return static_cast<int>(~static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// NaN-preserving ReLU (matching index.metal:52).
__device__ __forceinline__ float relu_keep_nan(float x) {
    return (x != x || x > 0.0f) ? x : 0.0f;
}

__device__ __forceinline__ int phys_row(int logical, const int* pt, int psh) {
    if (psh <= 0) return logical;
    return (pt[logical >> psh] << psh) + (logical & ((1 << psh) - 1));
}

__device__ __forceinline__ int query_pos(const void* pos, int pos64, int r) {
    return pos64 ? static_cast<int>(static_cast<const long long*>(pos)[r])
                 : static_cast<const int*>(pos)[0] + r;
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_unscaled(uint16_t two) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(two));
    const __half2 h = *reinterpret_cast<const __half2*>(&h2);
    const __nv_bfloat162 b = __floats2bfloat162_rn(__low2float(h), __high2float(h));
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float div_full(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ float texp(float x) {
    return ex2_approx(__fmul_rn(x, __int_as_float(0x3FB8AA3B)));
}

__device__ __forceinline__ float pow2b(uint32_t s) {
    return __int_as_float(static_cast<int>(s) << 23);
}

__device__ __forceinline__ uint32_t deq2_scaled(uint32_t two, float s0, float s1) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<unsigned short>(two)));
    const __half2 h = *reinterpret_cast<const __half2*>(&h2);
    const __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(__low2float(h), s0), __fmul_rn(__high2float(h), s1));
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ int swz(int key, int x) {
    const int ch = x >> 3;
    return key * VB + ((((ch & ~7) | ((ch & 7) ^ (key & 7)))) << 3) + (x & 7);
}

__device__ __forceinline__ uint32_t kv_pair_k(const uint8_t* kv, const uint8_t* sc, int key, int k) {
    if (k < NOPE) {
        const uint32_t two = *reinterpret_cast<const uint16_t*>(kv + swz(key, k));
        const float s = pow2b(sc[key * SB + (k >> 6)]);
        return deq2_scaled(two, s, s);
    }
    return *reinterpret_cast<const uint32_t*>(kv + swz(key, NOPE + 2 * (k - NOPE)));
}

__device__ __forceinline__ uint32_t kv_pair_n(const uint8_t* kv, const uint8_t* sc, int k0, int k1, int n) {
    if (n < NOPE) {
        const uint32_t two = kv[swz(k0, n)] | (static_cast<uint32_t>(kv[swz(k1, n)]) << 8);
        return deq2_scaled(two, pow2b(sc[k0 * SB + (n >> 6)]), pow2b(sc[k1 * SB + (n >> 6)]));
    }
    const int x = NOPE + 2 * (n - NOPE);
    return *reinterpret_cast<const uint16_t*>(kv + swz(k0, x)) |
           (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(kv + swz(k1, x))) << 16);
}

__device__ __forceinline__ void cp8_cond(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(dst), "l"(src), "r"(ok ? 8 : 0));
}

// Cooperative 256-thread bitonic sort of `n` (power-of-two) int32 elements ascending in SMEM.
__device__ void bitonic_sort_i32(int* arr, int n, int tid) {
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < n; i += NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool asc = (i & size) == 0;
                    const int a = arr[i], b = arr[j];
                    if (asc ? (a > b) : (a < b)) {
                        arr[i] = b;
                        arr[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Cooperative 256-thread bitonic sort of `n` (power-of-two) uint64 elements ascending in SMEM.
__device__ void bitonic_sort_u64_asc(uint64_t* arr, int n, int tid) {
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < n; i += NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool asc = (i & size) == 0;
                    const uint64_t a = arr[i], b = arr[j];
                    if (asc ? (a > b) : (a < b)) {
                        arr[i] = b;
                        arr[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Cooperative 256-thread exclusive prefix sum over `NW = 8` warps.
__device__ int block_scan_256(int v, int* ws, int* total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(FULL, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int z = lane < NW ? ws[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(FULL, z, o);
            if (lane >= o) z += y;
        }
        if (lane < NW) ws[NW + lane] = z;
    }
    __syncthreads();
    const int pre = (w ? ws[NW + w - 1] : 0) + x - v;
    *total = ws[2 * NW - 1];
    __syncthreads();
    return pre;
}

// In-CTA 12-bit radix / warp-ballot top-512 compaction over `m` (512 < m <= 1024) unique 64-bit keys
// (score_bits << 32 | ~pos) in `sm->stage.rx.keys[0..m)`.
// Writes the exact 512 largest keys into `sm->stage.rx.keys[0..512)` and returns the minimum kept score_bits.
__device__ uint32_t radix12_compact_512(IndexSmem* sm, int m, int tid) {
    const int lane = tid & 31;
    uint16_t* hist = sm->stage.rx.hist;
    uint64_t* keys = sm->stage.rx.keys;
    uint64_t* out = sm->stage.rx.out;
    int* ws = sm->stage.rx.warp_scan;

    // 6 radix passes cover all 64 bits: 12 + 10 + 10 (score_bits) + 11 + 11 + 10 (~pos).
    // Typically terminates on pass 0 (12-bit) or pass 1 once above + hist[b] == 512.
    uint64_t prefix = 0ull, pmask = 0ull;
    int above = 0;

    for (int pass = 0; pass < 6; ++pass) {
        const int shift = radix_shift(pass);
        const int nbins = 1 << radix_bits(pass);
        const uint32_t bmask = static_cast<uint32_t>(nbins - 1);

        for (int i = tid; i < nbins; i += NT) hist[i] = 0u;
        __syncthreads();

        for (int i0 = 0; i0 < m; i0 += NT) {
            const int idx = i0 + tid;
            const bool valid = idx < m;
            const uint64_t k = valid ? keys[idx] : 0ull;
            const bool match = valid && (k != 0ull) && ((k & pmask) == prefix);
            const unsigned act = __ballot_sync(FULL, match);
            if (match) {
                const uint32_t bin = static_cast<uint32_t>(k >> shift) & bmask;
                const unsigned peers = __match_any_sync(act, bin);
                if (lane == __ffs(peers) - 1) {
                    const uint16_t cnt = static_cast<uint16_t>(__popc(peers));
                    // Warp-coalesced 16-bit histogram update via 32-bit atomicAdd on aligned pair.
                    uint32_t* pair = reinterpret_cast<uint32_t*>(hist + (bin & ~1u));
                    atomicAdd(pair, static_cast<uint32_t>(cnt) << ((bin & 1u) * 16u));
                }
            }
        }
        __syncthreads();

        // Top-down scan over `nbins` bins (each thread owns `per = nbins / 256` consecutive descending bins).
        const int per = nbins >> 8;
        int local_sum = 0;
        for (int j = 0; j < per; ++j) {
            const int b = (nbins - 1) - (tid * per + j);
            local_sum += static_cast<int>(hist[b]);
        }
        int total_bins = 0;
        const int before = block_scan_256(local_sum, ws, &total_bins);
        const int need = TOPK - above;
        if (before < need && before + local_sum >= need) {
            int run = before;
            for (int j = 0; j < per; ++j) {
                const int b = (nbins - 1) - (tid * per + j);
                const int h = static_cast<int>(hist[b]);
                if (run + h >= need) {
                    sm->meta[0] = b;
                    sm->meta[1] = run;
                    sm->meta[2] = h;
                    break;
                }
                run += h;
            }
        }
        __syncthreads();

        const int chosen_bin = sm->meta[0];
        const int added_above = sm->meta[1];
        const int bin_cnt = sm->meta[2];
        above += added_above;
        prefix |= (static_cast<uint64_t>(chosen_bin) << shift);
        pmask |= (static_cast<uint64_t>(bmask) << shift);
        if (above + bin_cnt == TOPK) break;
    }

    // Collect the exact 512 keys >= prefix (under pmask) into `out[0..512)` and track min score_bits.
    if (tid == 0) {
        sm->meta[3] = 0;            // write cursor
        sm->meta[4] = 0x7FFFFFFF;   // min score_bits high half sentinel (computed unsigned below)
    }
    __syncthreads();

    uint32_t local_min_ord = 0xFFFFFFFFu;
    for (int i0 = 0; i0 < m; i0 += NT) {
        const int idx = i0 + tid;
        const bool valid = idx < m;
        const uint64_t k = valid ? keys[idx] : 0ull;
        const bool take = valid && (k != 0ull) && ((k & pmask) >= prefix);
        const unsigned mask = __ballot_sync(FULL, take);
        if (mask != 0u) {
            int base = 0;
            if (lane == __ffs(mask) - 1) base = atomicAdd(&sm->meta[3], __popc(mask));
            base = __shfl_sync(FULL, base, __ffs(mask) - 1);
            if (take) {
                const int off = __popc(mask & ((1u << lane) - 1u));
                const int dst = base + off;
                if (dst < TOPK) {
                    out[dst] = k;
                    const uint32_t ord = static_cast<uint32_t>(k >> 32);
                    if (ord < local_min_ord) local_min_ord = ord;
                }
            }
        }
    }
    __syncthreads();

    // Warp + block min reduction for exact threshold `row_thresh`.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t other = __shfl_xor_sync(FULL, local_min_ord, o);
        if (other < local_min_ord) local_min_ord = other;
    }
    if (lane == 0) ws[tid >> 5] = static_cast<int>(local_min_ord);
    __syncthreads();
    if (tid < NW) {
        uint32_t v = static_cast<uint32_t>(ws[tid]);
        for (int o = 4; o > 0; o >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xFFu, v, o);
            if (other < v) v = other;
        }
        if (tid == 0) sm->meta[5] = static_cast<int>(v);
    }
    for (int i = tid; i < TOPK; i += NT) keys[i] = out[i];
    __syncthreads();
    return static_cast<uint32_t>(sm->meta[5]);
}

// -------------------------------------------------------------------------------------------------------------
// Kernel 1: 2D Tensor-Core "Throwaway-Logit" CSA2 Indexer (BM=64 x BN=64, 12-bit radix topk=512)
// -------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(NT, 1) dsv41_csa2_tc_index(Csa2TcIndexArgs a) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    IndexSmem* sm = reinterpret_cast<IndexSmem*>(sm_raw);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp >> 1;  // 0..3 (16 rows each -> 64 rows)
    const int warp_n = warp & 1;   // 0..1 (32 keys each -> 64 keys)

    const int r0 = blockIdx.x * BM;
    const int split_id = blockIdx.y;
    if (r0 >= a.rows) return;
    const int rows_left = min(BM, a.rows - r0);

    // Pre-stage per-row visible bounds, thresholds, fill cursors, and scaled head weights.
    if (tid < BM) {
        const int r_glob = r0 + tid;
        const int qpos = (tid < rows_left) ? query_pos(a.pos, a.pos64, r_glob) : 0;
        const int nvis = (tid < rows_left) ? min(a.nk, (qpos + 1) / a.ratio) : 0;
        sm->row_nvis[tid] = nvis;
        sm->row_thresh[tid] = 0u;
        sm->row_fill[tid] = 0;
        sm->row_seen[tid] = 0;
    }
    for (int idx = tid; idx < BM * IH; idx += NT) {
        const int r = idx >> 5;
        const int h = idx & 31;
        sm->w[r][h] = (r < rows_left) ? __fmul_rn(a.w[static_cast<long long>(r0 + r) * IH + h], a.w_scale) : 0.0f;
    }
    __syncthreads();

    // Key range for this split, aligned to BN = 64 tiles.
    const int total_tiles = (a.nk + BN - 1) / BN;
    const int tiles_per_split = (total_tiles + a.nsplits - 1) / a.nsplits;
    const int tile_lo = split_id * tiles_per_split;
    const int tile_hi = min(total_tiles, tile_lo + tiles_per_split);
    const int k_lo = tile_lo * BN;
    const int k_hi = min(a.nk, tile_hi * BN);

    // Max visible key across the 64 rows in this tile (safe for both contiguous prefill and arbitrary pos64).
    int max_nvis = 0;
    for (int r = 0; r < rows_left; ++r) max_nvis = max(max_nvis, sm->row_nvis[r]);

    // Main loop over BN = 64 key tiles: each comp_ik tile is loaded ONCE from HBM and shared across all 64 queries!
    for (int k0 = k_lo; k0 < k_hi && k0 < max_nvis; k0 += BN) {
        const int keys_in_tile = min(BN, k_hi - k0);

        // Stage BN = 64 compressed index keys (132 B FP8 E4M3 + FP32 scale -> BF16 [64][136] + scale [64]).
        // 4 threads per key, 32 bytes = 16 pairs per thread.
        {
            const int k_loc = tid >> 2;
            const int part = tid & 3;
            const int k_glob = k0 + k_loc;
            if (k_loc < keys_in_tile) {
                const int prow = phys_row(k_glob, a.pt, a.psh);
                const uint8_t* rk = a.ik + static_cast<long long>(prow) * IK_BYTES;
                const uint16_t* pairs = reinterpret_cast<const uint16_t*>(rk + part * 32);
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sm->stage.tc.k[k_loc][part * 32]);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    dst[j] = e4m3x2_to_bf16x2_unscaled(pairs[j]);
                }
                if (part == 0) {
                    sm->stage.tc.k_scale[k_loc] = *reinterpret_cast<const float*>(rk + ID);
                }
            } else {
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sm->stage.tc.k[k_loc][part * 32]);
#pragma unroll
                for (int j = 0; j < 16; ++j) dst[j] = 0u;
                if (part == 0) sm->stage.tc.k_scale[k_loc] = 0.0f;
            }
        }
        __syncthreads();

        // Accumulate 64 x 64 throwaway logits in registers across all 32 index heads.
        float score_acc[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
        };

        for (int h = 0; h < IH; ++h) {
            // Stage Q_h [64, 128] bf16 (4 threads per row, 32 bf16 = 64 B = 4 x uint4 per thread).
            const int q_r = tid >> 2;
            const int q_part = tid & 3;
            uint4* q_dst = reinterpret_cast<uint4*>(&sm->stage.tc.q[q_r][q_part * 32]);
            if (q_r < rows_left) {
                const uint4* q_src = reinterpret_cast<const uint4*>(
                    a.qi + (static_cast<long long>(r0 + q_r) * IH + h) * ID + q_part * 32);
#pragma unroll
                for (int j = 0; j < 4; ++j) q_dst[j] = q_src[j];
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) q_dst[j] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            float head_acc[4][4] = {
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
            };

            const int m_base = warp_m * 16;
            const int n_base = warp_n * 32;

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k_off = ks * 16;
                uint32_t af[4];
                af[0] = *reinterpret_cast<const uint32_t*>(&sm->stage.tc.q[m_base + g][k_off + 2 * t]);
                af[1] = *reinterpret_cast<const uint32_t*>(&sm->stage.tc.q[m_base + g + 8][k_off + 2 * t]);
                af[2] = *reinterpret_cast<const uint32_t*>(&sm->stage.tc.q[m_base + g][k_off + 2 * t + 8]);
                af[3] = *reinterpret_cast<const uint32_t*>(&sm->stage.tc.q[m_base + g + 8][k_off + 2 * t + 8]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = n_base + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm->stage.tc.k[col][k_off + 2 * t]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm->stage.tc.k[col][k_off + 2 * t + 8]);
                    qmm_frag::mma(head_acc[nt], af, b0, b1);
                }
            }

            const float w0 = sm->w[m_base + g][h];
            const float w1 = sm->w[m_base + g + 8][h];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = n_base + nt * 8 + 2 * t;
                const float ks0 = sm->stage.tc.k_scale[c0];
                const float ks1 = sm->stage.tc.k_scale[c0 + 1];
                score_acc[nt][0] = __fadd_rn(score_acc[nt][0], __fmul_rn(relu_keep_nan(__fmul_rn(head_acc[nt][0], ks0)), w0));
                score_acc[nt][1] = __fadd_rn(score_acc[nt][1], __fmul_rn(relu_keep_nan(__fmul_rn(head_acc[nt][1], ks1)), w0));
                score_acc[nt][2] = __fadd_rn(score_acc[nt][2], __fmul_rn(relu_keep_nan(__fmul_rn(head_acc[nt][2], ks0)), w1));
                score_acc[nt][3] = __fadd_rn(score_acc[nt][3], __fmul_rn(relu_keep_nan(__fmul_rn(head_acc[nt][3], ks1)), w1));
            }
            __syncthreads();
        }

        // Write ordered score_bits into SMEM s_tile[64][64] (0 marks masked/unreachable keys; never writes HBM!).
        {
            const int m_base = warp_m * 16;
            const int n_base = warp_n * 32;
            const int nv0 = sm->row_nvis[m_base + g];
            const int nv1 = sm->row_nvis[m_base + g + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = n_base + nt * 8 + 2 * t;
                const int k_c0 = k0 + c0;
                const int k_c1 = k_c0 + 1;
                sm->s_tile[m_base + g][c0] = (k_c0 < nv0 && c0 < keys_in_tile) ? score_bits(score_acc[nt][0]) : 0u;
                sm->s_tile[m_base + g][c0 + 1] = (k_c1 < nv0 && (c0 + 1) < keys_in_tile) ? score_bits(score_acc[nt][1]) : 0u;
                sm->s_tile[m_base + g + 8][c0] = (k_c0 < nv1 && c0 < keys_in_tile) ? score_bits(score_acc[nt][2]) : 0u;
                sm->s_tile[m_base + g + 8][c0 + 1] = (k_c1 < nv1 && (c0 + 1) < keys_in_tile) ? score_bits(score_acc[nt][3]) : 0u;
            }
        }
        __syncthreads();

        // Warp-ballot throwaway filter: each warp scans 8 rows, discarding all keys <= row_thresh in registers!
        int local_need_compact = 0;
        for (int dr = 0; dr < 8; ++dr) {
            const int r = warp * 8 + dr;
            if (r >= rows_left) break;
            int fill = sm->row_fill[r];
            int seen = sm->row_seen[r];
            const uint32_t thresh = sm->row_thresh[r];
            uint64_t* r_ring = a.ring + (static_cast<long long>(r0 + r) * a.nsplits + split_id) * RING_CAP;

#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c = half * 32 + lane;
                const uint32_t ord = sm->s_tile[r][c];
                const bool valid = (ord != 0u);
                const unsigned vmask = __ballot_sync(FULL, valid);
                const int vcnt = __popc(vmask);
                const bool keep = valid && (seen < TOPK || ord > thresh);
                const unsigned kmask = __ballot_sync(FULL, keep);
                if (kmask != 0u) {
                    const int off = __popc(kmask & ((1u << lane) - 1u));
                    if (keep) r_ring[fill + off] = pack_key(ord, k0 + c);
                    fill += __popc(kmask);
                }
                seen += vcnt;
            }
            if (lane == 0) {
                sm->row_fill[r] = fill;
                sm->row_seen[r] = seen;
            }
            if (fill > RING_CAP - BN) local_need_compact = 1;
        }
        if (tid == 0) sm->meta[10] = 0;
        __syncthreads();
        if (local_need_compact && lane == 0) atomicOr(&sm->meta[10], 1);
        __syncthreads();

        // Compact any row whose candidate ring is within 1 tile of RING_CAP via in-CTA 12-bit radix topk=512.
        if (sm->meta[10] != 0) {
            for (int r = 0; r < rows_left; ++r) {
                const int fill = sm->row_fill[r];
                if (fill <= RING_CAP - BN) continue;
                uint64_t* r_ring = a.ring + (static_cast<long long>(r0 + r) * a.nsplits + split_id) * RING_CAP;
                for (int i = tid; i < fill; i += NT) sm->stage.rx.keys[i] = r_ring[i];
                __syncthreads();
                const uint32_t new_thresh = radix12_compact_512(sm, fill, tid);
                for (int i = tid; i < TOPK; i += NT) r_ring[i] = sm->stage.rx.keys[i];
                if (tid == 0) {
                    sm->row_fill[r] = TOPK;
                    sm->row_thresh[r] = new_thresh;
                }
                __syncthreads();
            }
        }
    }

    // Finalize every row in this 64-row tile.
    for (int r = 0; r < rows_left; ++r) {
        const int fill = sm->row_fill[r];
        uint64_t* r_ring = a.ring + (static_cast<long long>(r0 + r) * a.nsplits + split_id) * RING_CAP;
        if (fill > TOPK) {
            for (int i = tid; i < fill; i += NT) sm->stage.rx.keys[i] = r_ring[i];
            __syncthreads();
            (void)radix12_compact_512(sm, fill, tid);
        } else {
            for (int i = tid; i < TOPK; i += NT) sm->stage.rx.keys[i] = (i < fill) ? r_ring[i] : 0ull;
            __syncthreads();
        }

        if (a.nsplits == 1) {
            for (int i = tid; i < TOPK; i += NT) {
                const uint64_t k = sm->stage.rx.keys[i];
                sm->stage.rx.pos_sh[i] = (k == 0ull) ? 0x7FFFFFFF : unpack_pos(k);
            }
            __syncthreads();
            bitonic_sort_i32(sm->stage.rx.pos_sh, TOPK, tid);
            int* orow = a.sel + static_cast<long long>(r0 + r) * TOPK;
            for (int i = tid; i < TOPK; i += NT) {
                const int p = sm->stage.rx.pos_sh[i];
                orow[i] = (p == 0x7FFFFFFF) ? -1 : p;
            }
            if (tid == 0 && a.cnt) a.cnt[r0 + r] = min(sm->row_nvis[r], TOPK);
            __syncthreads();
        } else {
            for (int i = tid; i < TOPK; i += NT) r_ring[i] = sm->stage.rx.keys[i];
            __syncthreads();
        }
    }
}

// -------------------------------------------------------------------------------------------------------------
// Kernel 2: Multi-Split 12-Bit Radix Merge (nsplits * 512 -> final exact top-512 ascending positions + counts)
// -------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(NT, 1) dsv41_csa2_tc_merge(Csa2TcMergeArgs a) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    MergeSmem* sm = reinterpret_cast<MergeSmem*>(sm_raw);

    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    const int qpos = query_pos(a.pos, a.pos64, r);
    const int nvis = (qpos + 1) / a.ratio;
    const int total_cand = a.nsplits * TOPK;
    const uint64_t* base = a.ring + static_cast<long long>(r) * a.nsplits * RING_CAP;

    // Count valid non-zero keys across all splits.
    int local_valid = 0;
    for (int i = tid; i < total_cand; i += NT) {
        const int sp = i / TOPK;
        const int j = i - sp * TOPK;
        if (base[static_cast<long long>(sp) * RING_CAP + j] != 0ull) ++local_valid;
    }
    int total_valid = 0;
    (void)block_scan_256(local_valid, sm->warp_scan, &total_valid);
    const int keep = min(total_valid, TOPK);

    uint64_t prefix = 0ull, pmask = 0ull;
    if (total_valid > TOPK) {
        int above = 0;

        for (int pass = 0; pass < 6; ++pass) {
            const int shift = radix_shift(pass);
            const int nbins = 1 << radix_bits(pass);
            const uint32_t bmask = static_cast<uint32_t>(nbins - 1);

            for (int i = tid; i < nbins; i += NT) sm->hist[i] = 0;
            __syncthreads();

            for (int i0 = 0; i0 < total_cand; i0 += NT) {
                const int idx = i0 + tid;
                uint64_t k = 0ull;
                if (idx < total_cand) {
                    const int sp = idx / TOPK;
                    const int j = idx - sp * TOPK;
                    k = base[static_cast<long long>(sp) * RING_CAP + j];
                }
                const bool match = (k != 0ull) && ((k & pmask) == prefix);
                const unsigned act = __ballot_sync(FULL, match);
                if (match) {
                    const uint32_t bin = static_cast<uint32_t>(k >> shift) & bmask;
                    const unsigned peers = __match_any_sync(act, bin);
                    if (lane == __ffs(peers) - 1) atomicAdd(&sm->hist[bin], __popc(peers));
                }
            }
            __syncthreads();

            const int per = nbins >> 8;
            int local_sum = 0;
            for (int j = 0; j < per; ++j) {
                const int b = (nbins - 1) - (tid * per + j);
                local_sum += sm->hist[b];
            }
            int total_bins = 0;
            const int before = block_scan_256(local_sum, sm->warp_scan, &total_bins);
            const int need = TOPK - above;
            if (before < need && before + local_sum >= need) {
                int run = before;
                for (int j = 0; j < per; ++j) {
                    const int b = (nbins - 1) - (tid * per + j);
                    const int h = sm->hist[b];
                    if (run + h >= need) {
                        sm->meta[0] = b;
                        sm->meta[1] = run;
                        sm->meta[2] = h;
                        break;
                    }
                    run += h;
                }
            }
            __syncthreads();

            const int chosen_bin = sm->meta[0];
            const int added_above = sm->meta[1];
            const int bin_cnt = sm->meta[2];
            above += added_above;
            prefix |= (static_cast<uint64_t>(chosen_bin) << shift);
            pmask |= (static_cast<uint64_t>(bmask) << shift);
            if (above + bin_cnt == TOPK) break;
        }
    }

    if (tid == 0) sm->meta[3] = 0;
    for (int i = tid; i < TOPK; i += NT) sm->pos_sh[i] = 0x7FFFFFFF;
    __syncthreads();

    for (int i0 = 0; i0 < total_cand; i0 += NT) {
        const int idx = i0 + tid;
        uint64_t k = 0ull;
        if (idx < total_cand) {
            const int sp = idx / TOPK;
            const int j = idx - sp * TOPK;
            k = base[static_cast<long long>(sp) * RING_CAP + j];
        }
        const bool take = (k != 0ull) && (total_valid <= TOPK || ((k & pmask) >= prefix));
        const unsigned mask = __ballot_sync(FULL, take);
        if (mask != 0u) {
            int dst_base = 0;
            if (lane == __ffs(mask) - 1) dst_base = atomicAdd(&sm->meta[3], __popc(mask));
            dst_base = __shfl_sync(FULL, dst_base, __ffs(mask) - 1);
            if (take) {
                const int dst = dst_base + __popc(mask & ((1u << lane) - 1u));
                if (dst < TOPK) sm->pos_sh[dst] = unpack_pos(k);
            }
        }
    }
    __syncthreads();

    bitonic_sort_i32(sm->pos_sh, TOPK, tid);

    int* orow = a.sel + static_cast<long long>(r) * TOPK;
    for (int i = tid; i < TOPK; i += NT) {
        const int p = sm->pos_sh[i];
        orow[i] = (p == 0x7FFFFFFF) ? -1 : p;
    }
    if (tid == 0 && a.cnt) a.cnt[r] = min(nvis, keep);
}

// -------------------------------------------------------------------------------------------------------------
// Kernel 3: BlockUnion Plan (8 adjacent queries -> <= 1,280 unique physical KV rows + 8-bit mask, or -1 overflow)
// -------------------------------------------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(NT, 1) dsv41_csa2_block_union_plan(Csa2BlockUnionPlanArgs a) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    PlanSmem* sm = reinterpret_cast<PlanSmem*>(sm_raw);

    const int grp = blockIdx.x;
    const int q0 = grp * GROUP_Q;
    if (q0 >= a.rows) return;
    const int rows_left = min(GROUP_Q, a.rows - q0);
    const int tid = threadIdx.x;

    for (int i = tid; i < HT_CAP; i += NT) {
        sm->ht_key[i] = -1;
        sm->ht_mask[i] = 0u;
    }
    if (tid == 0) {
        sm->meta[0] = 0;  // unique count
        sm->meta[1] = 0;  // overflow flag
        sm->meta[2] = 0;  // compact cursor
    }
    __syncthreads();

    // Insert every valid selected logical compressed-KV block ID across the 8 queries into the 2048-slot SMEM table.
    volatile int* overflow_flag = &sm->meta[1];
    const int total_slots = rows_left * TOPK;
    for (int idx = tid; idx < total_slots; idx += NT) {
        if (*overflow_flag != 0) break;
        const int q = idx / TOPK;
        const int j = idx - q * TOPK;
        if (j >= a.cnt[q0 + q]) continue;
        const int tk = a.tok[static_cast<long long>(q0 + q) * a.t_stride + j];
        if (tk < 0) continue;

        uint32_t slot = (static_cast<uint32_t>(tk) * 2654435761u) & (HT_CAP - 1);
        for (int probe = 0; probe < HT_CAP; ++probe) {
            const int old = atomicCAS(&sm->ht_key[slot], -1, tk);
            if (old == -1) {
                const int uid = atomicAdd(&sm->meta[0], 1);
                atomicOr(&sm->ht_mask[slot], 1u << q);
                if (uid >= MAX_UNION) atomicExch(&sm->meta[1], 1);
                break;
            }
            if (old == tk) {
                atomicOr(&sm->ht_mask[slot], 1u << q);
                break;
            }
            slot = (slot + 1u) & (HT_CAP - 1);
            if (*overflow_flag != 0) break;
        }
    }
    __syncthreads();

    const int unique = sm->meta[0];
    if (sm->meta[1] != 0 || unique > MAX_UNION) {
        if (tid == 0) a.u_cnt[grp] = -1;  // overflow sentinel -> triggers exact per-query fallback
        return;
    }

    // Compact occupied hash entries into packed u64 = (logical_tk << 8 | mask) and sort ascending by logical_tk.
    for (int i = tid; i < HT_CAP; i += NT) sm->packed[i] = 0xFFFFFFFFFFFFFFFFull;
    __syncthreads();

    for (int i = tid; i < HT_CAP; i += NT) {
        const int tk = sm->ht_key[i];
        if (tk >= 0) {
            const int dst = atomicAdd(&sm->meta[2], 1);
            if (dst < HT_CAP) {
                sm->packed[dst] = (static_cast<uint64_t>(static_cast<uint32_t>(tk)) << 8) |
                                  static_cast<uint64_t>(sm->ht_mask[i] & 0xFFu);
            }
        }
    }
    __syncthreads();

    bitonic_sort_u64_asc(sm->packed, HT_CAP, tid);

    int* out_phys = a.u_phys + static_cast<long long>(grp) * MAX_UNION;
    uint8_t* out_mask = a.u_mask + static_cast<long long>(grp) * MAX_UNION;
    for (int i = tid; i < unique; i += NT) {
        const uint64_t p = sm->packed[i];
        const int tk = static_cast<int>(p >> 8);
        out_phys[i] = phys_row(tk, a.pt, a.psh);
        out_mask[i] = static_cast<uint8_t>(p & 0xFFu);
    }
    if (tid == 0) a.u_cnt[grp] = unique;
}

// -------------------------------------------------------------------------------------------------------------
// Kernel 4: BlockUnion 8-Query Shared-KV Sparse MLA Prefill Attention (67,072 B SMEM, exact online softmax)
// -------------------------------------------------------------------------------------------------------------

// Runs one KT = 32 key tile already staged in `sm->kv` / `sm->sc` with per-key 8-bit query mask in `sm->tile_mask`,
// updating exact online softmax (m_row, l_row) and immediately rescaling all 64 FP32 o_acc registers per thread.
__device__ void block_union_tile_step(UnionAttnSmem* sm, float (&o_acc)[16][4], int rows_left, float scale, int tid,
                                      int lane, int warp, int g, int t) {
    // 1. QK^T: [32, 512] x [32, 512]^T -> [32, 32] across 8 warps (2 M-tiles of 16 x 4 N-tiles of 8).
    const int qk_wm = warp >> 2;  // 0..1
    const int qk_wn = warp & 3;   // 0..3
    const int m0 = qk_wm * 16;
    const int n0 = qk_wn * 8;
    float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_row = n0 + g;

#pragma unroll 4
    for (int s = 0; s < 32; ++s) {
        const int k0 = s * 16 + 2 * t;
        const int k1 = k0 + 8;
        uint32_t af[4];
        af[0] = *reinterpret_cast<const uint32_t*>(&sm->q[m0 + g][k0]);
        af[1] = *reinterpret_cast<const uint32_t*>(&sm->q[m0 + g + 8][k0]);
        af[2] = *reinterpret_cast<const uint32_t*>(&sm->q[m0 + g][k1]);
        af[3] = *reinterpret_cast<const uint32_t*>(&sm->q[m0 + g + 8][k1]);
        const uint32_t b0 = kv_pair_k(sm->kv, sm->sc, k_row, k0);
        const uint32_t b1 = kv_pair_k(sm->kv, sm->sc, k_row, k1);
        qmm_frag::mma(sv, af, b0, b1);
    }

    // Apply per-query bitmask and scale to sm->s[32][32].
    const int c0 = n0 + 2 * t;
    const int c1 = c0 + 1;
    const uint8_t mk0 = sm->tile_mask[c0];
    const uint8_t mk1 = sm->tile_mask[c1];
    const int r0 = m0 + g;
    const int r1 = m0 + g + 8;
    const int q0 = r0 >> 2;
    const int q1 = r1 >> 2;
    const bool v00 = (q0 < rows_left) && ((mk0 >> q0) & 1u) != 0u;
    const bool v01 = (q0 < rows_left) && ((mk1 >> q0) & 1u) != 0u;
    const bool v10 = (q1 < rows_left) && ((mk0 >> q1) & 1u) != 0u;
    const bool v11 = (q1 < rows_left) && ((mk1 >> q1) & 1u) != 0u;

    sm->s[r0][c0] = v00 ? __fmul_rn(sv[0], scale) : -INFINITY;
    sm->s[r0][c1] = v01 ? __fmul_rn(sv[1], scale) : -INFINITY;
    sm->s[r1][c0] = v10 ? __fmul_rn(sv[2], scale) : -INFINITY;
    sm->s[r1][c1] = v11 ? __fmul_rn(sv[3], scale) : -INFINITY;
    __syncthreads();

    // 2. Exact Online Softmax Rescaling (NO lazy rescaling — TensorRT-LLM #23658 guardrail!).
    // 8 warps x 4 rows/warp = 32 rows; 32 lanes = 32 keys.
    for (int dr = 0; dr < 4; ++dr) {
        const int row = warp * 4 + dr;
        const float s_val = sm->s[row][lane];
        float tmax = s_val;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(FULL, tmax, o));

        const bool active = (tmax != -INFINITY);
        const float m_old = sm->m_row[row];
        const float m_new = active ? fmaxf(m_old, tmax) : m_old;
        const float alpha = active ? (m_old == -INFINITY ? 0.0f : texp(__fsub_rn(m_old, m_new))) : 1.0f;
        const float p_val = (active && s_val != -INFINITY) ? texp(__fsub_rn(s_val, m_new)) : 0.0f;

        const __nv_bfloat16 p_bf = __float2bfloat16_rn(p_val);
        sm->p[row][lane] = *reinterpret_cast<const uint16_t*>(&p_bf);

        float rsum = p_val;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) rsum = __fadd_rn(rsum, __shfl_xor_sync(FULL, rsum, o));

        if (lane == 0) {
            sm->m_row[row] = m_new;
            sm->l_row[row] = __fmaf_rn(sm->l_row[row], alpha, rsum);
            sm->alpha_row[row] = alpha;
        }
    }
    __syncthreads();

    // 3. Exact immediate O rescale + PV MMA: [32, 32] x [32, 512] -> [32, 512].
    // 8 warps = 2 M-tiles of 16 x 4 column strips of 128 (= 16 N-tiles of 8 per warp).
    const int pv_wm = warp >> 2;  // 0..1
    const int pv_wn = warp & 3;   // 0..3
    const int pm0 = pv_wm * 16;
    const float al0 = sm->alpha_row[pm0 + g];
    const float al1 = sm->alpha_row[pm0 + g + 8];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = __fmul_rn(o_acc[j][0], al0);
        o_acc[j][1] = __fmul_rn(o_acc[j][1], al0);
        o_acc[j][2] = __fmul_rn(o_acc[j][2], al1);
        o_acc[j][3] = __fmul_rn(o_acc[j][3], al1);
    }

#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int k0 = step * 16 + 2 * t;
        const int k1 = k0 + 8;
        uint32_t af[4];
        af[0] = *reinterpret_cast<const uint32_t*>(&sm->p[pm0 + g][k0]);
        af[1] = *reinterpret_cast<const uint32_t*>(&sm->p[pm0 + g + 8][k0]);
        af[2] = *reinterpret_cast<const uint32_t*>(&sm->p[pm0 + g][k1]);
        af[3] = *reinterpret_cast<const uint32_t*>(&sm->p[pm0 + g + 8][k1]);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int n = pv_wn * 128 + j * 8 + g;
            const uint32_t b0 = kv_pair_n(sm->kv, sm->sc, k0, k0 + 1, n);
            const uint32_t b1 = kv_pair_n(sm->kv, sm->sc, k1, k1 + 1, n);
            qmm_frag::mma(o_acc[j], af, b0, b1);
        }
    }
    __syncthreads();
}

__device__ void stage_kv_tile(UnionAttnSmem* sm, const uint8_t* V, const uint8_t* S, long long vs, long long ss,
                              int tid) {
    const uint32_t kv_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm->kv));
    const uint32_t sc_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm->sc));
    for (int i = tid; i < KT * 73; i += NT) {
        const int key = i / 73;
        const int pc = i - key * 73;
        const int row = sm->tile_phys[key];
        const bool ok = (row >= 0);
        const long long rr = ok ? row : 0;
        if (pc < 72) cp8_cond(kv_base + swz(key, pc * 8), V + rr * vs + pc * 8, ok);
        else cp8_cond(sc_base + key * SB, S + rr * ss, ok);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(NT, 1) dsv41_csa2_block_union_attn(Csa2BlockUnionAttnArgs a) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    UnionAttnSmem* sm = reinterpret_cast<UnionAttnSmem*>(sm_raw);

    const int grp = blockIdx.x;
    const int hb = blockIdx.y;  // head tile of BH = 4 heads
    const int q0 = grp * GROUP_Q;
    const int h0 = hb * BH;
    if (q0 >= a.rows || h0 >= a.H) return;
    const int rows_left = min(GROUP_Q, a.rows - q0);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Load per-query metadata, sinks, and RoPE cos/sin table into SMEM.
    if (tid < GROUP_Q) {
        const bool ok = tid < rows_left;
        sm->q_pos[tid] = ok ? (a.pos[0] + q0 + tid) : 0;
        sm->q_lo[tid] = ok ? a.lo[q0 + tid] : 0;
        sm->q_cnt[tid] = ok ? a.cnt[q0 + tid] : 0;
    }
    if (tid < BH) {
        sm->head_sink[tid] = (h0 + tid < a.H) ? a.sink[h0 + tid] : -INFINITY;
    }
    if (tid < QROWS) {
        sm->m_row[tid] = -INFINITY;
        sm->l_row[tid] = 0.0f;
        sm->alpha_row[tid] = 1.0f;
    }
    __syncthreads();

    // Pre-load 8 queries' RoPE cos/sin tables [8][64] fp32 (2,048 B).
    for (int i = tid; i < GROUP_Q * 64; i += NT) {
        const int q = i >> 6;
        const int c = i & 63;
        sm->cs[q][c] = (q < rows_left) ? a.cs[static_cast<long long>(sm->q_pos[q]) * a.cs_stride + c] : 0.0f;
    }

    // Load Q [8 queries, 4 heads, 512] bf16 -> sm->q[32][512] (128-bit vectorized loads).
    for (int i = tid; i < QROWS * (D_HEAD / 8); i += NT) {
        const int row = i >> 6;  // 0..31
        const int col8 = i & 63;
        const int q_loc = row >> 2;
        const int hl = row & 3;
        uint4* dst = reinterpret_cast<uint4*>(&sm->q[row][col8 * 8]);
        if (q_loc < rows_left && h0 + hl < a.H) {
            const uint4* src = reinterpret_cast<const uint4*>(
                a.q + (static_cast<long long>(q0 + q_loc) * a.H + (h0 + hl)) * D_HEAD + col8 * 8);
            *dst = *src;
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int u_len = a.u_cnt[grp];
    if (u_len > 0) {
        const int* g_phys = a.u_phys + static_cast<long long>(grp) * MAX_UNION;
        const uint8_t* g_mask = a.u_mask + static_cast<long long>(grp) * MAX_UNION;
        for (int i = tid; i < u_len; i += NT) {
            sm->u_phys[i] = g_phys[i];
            sm->u_mask[i] = g_mask[i];
        }
    }
    __syncthreads();

    float o_acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o_acc[j][0] = 0.0f;
        o_acc[j][1] = 0.0f;
        o_acc[j][2] = 0.0f;
        o_acc[j][3] = 0.0f;
    }

    // -------------------------------------------------------------------------
    // Phase A: Compressed-KV Attention
    // -------------------------------------------------------------------------
    if (u_len >= 0) {
        // Fast BlockUnion shared-KV path (<= 1,280 unique records; 8 queries share 1 KV load!).
        for (int u0 = 0; u0 < u_len; u0 += KT) {
            if (tid < KT) {
                const int u = u0 + tid;
                sm->tile_phys[tid] = (u < u_len) ? sm->u_phys[u] : -1;
                sm->tile_mask[tid] = (u < u_len) ? sm->u_mask[u] : 0u;
            }
            __syncthreads();
            stage_kv_tile(sm, a.cv, a.csc, a.cvs, a.css, tid);
            block_union_tile_step(sm, o_acc, rows_left, a.scale, tid, lane, warp, g, t);
        }
    } else {
        // Overflow fallback (u_cnt[grp] == -1 => union > 1,280): exact per-query path with zero host sync!
        for (int q_cur = 0; q_cur < rows_left; ++q_cur) {
            const int qcnt = sm->q_cnt[q_cur];
            const int* qtok = a.tok + static_cast<long long>(q0 + q_cur) * a.t_stride;
            const uint8_t qbit = static_cast<uint8_t>(1u << q_cur);
            for (int k0 = 0; k0 < qcnt; k0 += KT) {
                if (tid < KT) {
                    const int idx = k0 + tid;
                    int prow = -1;
                    uint8_t m = 0u;
                    if (idx < qcnt) {
                        const int tk = qtok[idx];
                        if (tk >= 0) {
                            prow = phys_row(tk, a.pt, a.psh);
                            m = qbit;
                        }
                    }
                    sm->tile_phys[tid] = prow;
                    sm->tile_mask[tid] = m;
                }
                __syncthreads();
                stage_kv_tile(sm, a.cv, a.csc, a.cvs, a.css, tid);
                block_union_tile_step(sm, o_acc, rows_left, a.scale, tid, lane, warp, g, t);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase B: Sliding-Window (SWA) Attention (shared across the 8 queries!)
    // -------------------------------------------------------------------------
    int min_lo = max(sm->q_lo[0], sm->q_pos[0] - (a.window - 1));
    int max_hi = sm->q_pos[0];
    for (int q = 1; q < rows_left; ++q) {
        min_lo = min(min_lo, max(sm->q_lo[q], sm->q_pos[q] - (a.window - 1)));
        max_hi = max(max_hi, sm->q_pos[q]);
    }
    if (min_lo < 0) min_lo = 0;

    for (int p0 = min_lo; p0 <= max_hi; p0 += KT) {
        if (tid < KT) {
            const int p = p0 + tid;
            uint8_t m = 0u;
            if (p <= max_hi) {
                for (int q = 0; q < rows_left; ++q) {
                    const int ql = max(sm->q_lo[q], sm->q_pos[q] - (a.window - 1));
                    if (p >= ql && p <= sm->q_pos[q]) m |= static_cast<uint8_t>(1u << q);
                }
            }
            sm->tile_phys[tid] = (m != 0u) ? (p % a.ring) : -1;
            sm->tile_mask[tid] = m;
        }
        __syncthreads();
        stage_kv_tile(sm, a.sv, a.ssc, a.svs, a.sss, tid);
        block_union_tile_step(sm, o_acc, rows_left, a.scale, tid, lane, warp, g, t);
    }

    // -------------------------------------------------------------------------
    // Phase C: Exact Sink + Normalization + Inverse GPT-J RoPE Epilogue (in registers!)
    // -------------------------------------------------------------------------
    if (tid < QROWS) {
        const float m = sm->m_row[tid];
        const float l = sm->l_row[tid];
        const float sk = sm->head_sink[tid & 3];
        const float top = fmaxf(m, sk);
        const float af = (m == -INFINITY) ? 0.0f : texp(__fsub_rn(m, top));
        const float e_sk = (sk == -INFINITY) ? 0.0f : texp(__fsub_rn(sk, top));
        sm->alpha_row[tid] = af;
        sm->tmp_row[tid] = __fmaf_rn(l, af, e_sk);
    }
    __syncthreads();

    const int pv_wm = warp >> 2;
    const int pv_wn = warp & 3;
    const int pm0 = pv_wm * 16;
    const int r_lo = pm0 + g;
    const int r_hi = pm0 + g + 8;
    const int q_lo_idx = r_lo >> 2;
    const int hl_lo = r_lo & 3;
    const int q_hi_idx = r_hi >> 2;
    const int hl_hi = r_hi & 3;

    const float af_lo = sm->alpha_row[r_lo], den_lo = sm->tmp_row[r_lo];
    const float af_hi = sm->alpha_row[r_hi], den_hi = sm->tmp_row[r_hi];

    const int h_glob_lo = h0 + hl_lo;
    const int h_glob_hi = h0 + hl_hi;
    const int grp_lo = h_glob_lo / a.hg, hig_lo = h_glob_lo - grp_lo * a.hg;
    const int grp_hi = h_glob_hi / a.hg, hig_hi = h_glob_hi - grp_hi * a.hg;

    const bool ok_lo = (q_lo_idx < rows_left) && (h_glob_lo < a.H);
    const bool ok_hi = (q_hi_idx < rows_left) && (h_glob_hi < a.H);

    const long long base_lo = ok_lo
        ? ((static_cast<long long>(grp_lo) * a.out_rows + (q0 + q_lo_idx)) * a.hg + hig_lo) * D_HEAD
        : 0;
    const long long base_hi = ok_hi
        ? ((static_cast<long long>(grp_hi) * a.out_rows + (q0 + q_hi_idx)) * a.hg + hig_hi) * D_HEAD
        : 0;

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int d = pv_wn * 128 + j * 8 + 2 * t;
        const int pair_idx = d >> 1;
        if (ok_lo) {
            const float x0 = div_full(__fmul_rn(o_acc[j][0], af_lo), den_lo);
            const float x1 = div_full(__fmul_rn(o_acc[j][1], af_lo), den_lo);
            const float c = pair_idx >= 224 ? sm->cs[q_lo_idx][pair_idx - 224] : 1.0f;
            const float s = pair_idx >= 224 ? sm->cs[q_lo_idx][32 + pair_idx - 224] : 0.0f;
            const float ne = __fmaf_rn(x0, c, __fmul_rn(x1, s));
            const float no = __fmaf_rn(x1, c, -__fmul_rn(x0, s));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(ne, no);
            *reinterpret_cast<uint32_t*>(a.out + base_lo + d) = *reinterpret_cast<const uint32_t*>(&b2);
        }
        if (ok_hi) {
            const float x0 = div_full(__fmul_rn(o_acc[j][2], af_hi), den_hi);
            const float x1 = div_full(__fmul_rn(o_acc[j][3], af_hi), den_hi);
            const float c = pair_idx >= 224 ? sm->cs[q_hi_idx][pair_idx - 224] : 1.0f;
            const float s = pair_idx >= 224 ? sm->cs[q_hi_idx][32 + pair_idx - 224] : 0.0f;
            const float ne = __fmaf_rn(x0, c, __fmul_rn(x1, s));
            const float no = __fmaf_rn(x1, c, -__fmul_rn(x0, s));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(ne, no);
            *reinterpret_cast<uint32_t*>(a.out + base_hi + d) = *reinterpret_cast<const uint32_t*>(&b2);
        }
    }
}

}  // namespace dsv41_csa2_tc
