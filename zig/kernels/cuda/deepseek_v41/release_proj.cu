// DeepSeek V4.1 release projections (ours): FP8 x FP8 block-scaled, BF16 x BF16, MXFP4, and INT8-g32, one arithmetic for any row count.
#include <cuda_fp16.h>
#include "release_tile.cuh"

// An output is one FP32 accumulator, one mma a K step of its slice in ascending order; padded rows are never stored.

// Tiles by rows: decode 16 x 64 (2 warps), mid 64 x 64 (4 warps), prompt 128 x 256 (16 warps); 4 stages each.
using Decode8 = rel::Cfg<16, 64, 1, 2, 4, 128, true>;
using Mid8 = rel::Cfg<64, 64, 2, 2, 4, 64, true>;
using Prompt8 = rel::Cfg<128, 256, 4, 4, 4, 64, true>;
using Decode16 = rel::Cfg<16, 64, 1, 2, 4, 128, false>;
using Mid16 = rel::Cfg<64, 64, 2, 2, 4, 64, false>;
using Prompt16 = rel::Cfg<128, 256, 4, 4, 4, 64, false>;

// The launch is a CTA a tile; a grid of fewer CTAs loops the same tiles in the same per-element steps.
extern "C" __global__ void __launch_bounds__(Decode8::NT) tf_dsv41_rel_fp8(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles<Decode8>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(Mid8::NT) tf_dsv41_rel_fp8_mid(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles<Mid8>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(Prompt8::NT) tf_dsv41_rel_fp8_prompt(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles<Prompt8>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(Decode16::NT) tf_dsv41_rel_bf16(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles<Decode16>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(Mid16::NT) tf_dsv41_rel_bf16_mid(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles<Mid16>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(Prompt16::NT) tf_dsv41_rel_bf16_prompt(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles<Prompt16>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// Warp tiles straight from global memory: the stage-free form a persistent kernel can take, the same bytes.
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_rel_fp8_warp(RelProj p) {
    rel::warp_tiles<true>(p, blockIdx.x * 4 + (threadIdx.x >> 5), gridDim.x * 4, threadIdx.x & 31);
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_rel_bf16_warp(RelProj p) {
    rel::warp_tiles<false>(p, blockIdx.x * 4 + (threadIdx.x >> 5), gridDim.x * 4, threadIdx.x & 31);
}

// part [s,m,n] FP32 to y [m, y_col + n): the fixed split tree (s is 2, 4 or 8).
struct RelSum {
    const float* part;
    void* y;
    long long y_ld;
    long long y_col;
    int m;
    int n;
    int s;
    int f32;
};

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_rel_sum(RelSum p) {
    const long long mn = (long long)p.m * p.n;
    for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < mn; i += (long long)gridDim.x * 256) {
        const float r = rel::combine(p.part, mn, i, p.s);
        const long long at = (i / p.n) * p.y_ld + p.y_col + i % p.n;
        if (p.f32) {
            static_cast<float*>(p.y)[at] = r;
        } else {
            static_cast<__nv_bfloat16*>(p.y)[at] = __float2bfloat16_rn(r);
        }
    }
}


// Grouped FP8 decode projections (m <= 16, up to 8 same-(n,k) matrices in 1 launch, s=1).
struct RelProjGrp {
    const uint8_t* a;
    long long a_ld;
    const uint8_t* sa;
    long long sa_ld;
    long long a_off[8];
    long long sa_off[8];
    const uint8_t* w[8];
    const uint8_t* ws[8];
    void* y[8];
    long long y_ld;
    long long y_col[8];
    int m;
    int n;
    int k;
    int g;
    int f32;
    int pad;
};

extern "C" __global__ void __launch_bounds__(Decode8::NT) tf_dsv41_rel_fp8_grp(RelProjGrp g) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int gi = blockIdx.y;
    if (gi >= g.g) return;
    RelProj p;
    p.a = g.a;
    p.a_off = g.a_off[gi];
    p.a_ld = g.a_ld;
    p.sa = g.sa;
    p.sa_off = g.sa_off[gi];
    p.sa_ld = g.sa_ld;
    p.w = g.w[gi];
    p.ws = g.ws[gi];
    p.y = g.y[gi];
    p.y_ld = g.y_ld;
    p.y_col = g.y_col[gi];
    p.part = nullptr;
    p.m = g.m;
    p.n = g.n;
    p.k = g.k;
    p.s = 1;
    p.f32 = g.f32;
    p.pad = 0;
    rel::proj_tiles<Decode8>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// Staged cp.async MXFP4 (1x32 UE8M0) dense projections: FP8 A x E2M1 W via block-scaled MMA.
namespace rel {

template <int KG>
struct ScaleWord4 { using T = uint32_t; static constexpr uint32_t ONE = 0x7f7f7f7fu; };
template <>
struct ScaleWord4<8> { using T = uint64_t; static constexpr uint64_t ONE = 0x7f7f7f7f7f7f7f7full; };

template <int KG>
__device__ __forceinline__ uint32_t a4_chunk(int r, int c) {
    return (uint32_t)(r * 32 * KG + ((c ^ ((r & 3) << 1)) << 4));
}

template <int KG>
__device__ __forceinline__ uint32_t w4_chunk(int col, int c) {
    const int x = KG == 4 ? ((col >> 1) & 3) : (col & 7);
    return (uint32_t)(col * 16 * KG + ((c ^ x) << 4));
}

template <int BM_, int BN_, int WM_, int WN_, int ST_, int KG_>
struct Cfg4 {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, ST = ST_, KG = KG_;
    static constexpr int NT = 32 * WM * WN, RM = BM / WM / 16, NW = BN / WN / 8;
    static constexpr int AR = 32 * KG, WR = 16 * KG;
    static constexpr int A = BM * AR, W = BN * WR, SA = BM * KG, SW = BN * KG;
    static constexpr int NS = SA + SW;
    static constexpr int STAGE = (A + W + NS + 127) & ~127;
    static constexpr int SMEM = ST * STAGE;
    static_assert((KG == 4 || KG == 8) && RM >= 1 && NW >= 1 && ST >= 2 && STAGE % 128 == 0, "Cfg4");
};

template <class C>
__device__ __forceinline__ void proj_tile_mxfp4(const RelProj& p, int row0, int col0, int slice, uint8_t* smem, int tid) {
    constexpr int KG = C::KG;
    using SWord = typename ScaleWord4<KG>::T;
    constexpr SWord S127 = ScaleWord4<KG>::ONE;
    constexpr int NROWS_S = C::BM + C::BN;
    constexpr int RPT = (NROWS_S + C::NT - 1) / C::NT;

    const int groups = p.k >> 5;
    const int2 gr = slice_groups(groups, slice, p.s);
    const int g0 = gr.x, ng_slice = gr.y - gr.x;
    const int stages = (ng_slice + KG - 1) / KG;
    const long long lda = p.a_ld, ldw = (long long)(p.k >> 1);
    const int valid = min(C::BM, p.m - row0), cvalid = min(C::BN, p.n - col0);
    const uint8_t* A = p.a + p.a_off + row0 * lda + (long long)g0 * 32;
    const uint8_t* W = p.w + (long long)col0 * ldw + (long long)g0 * 16;
    const uint8_t* SA = p.sa + p.sa_off + row0 * p.sa_ld + g0;
    const uint8_t* WS = p.ws + (long long)col0 * groups + g0;
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
    const int lane = tid & 31, warp = tid >> 5;
    const Lane l = lane_of(lane);
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * C::NW * 8;
    float acc[C::RM][C::NW][4] = {};
    SWord sv[RPT];

    auto load = [&](int st) {
        const int slot = st % C::ST, g = KG * st, ng = min(KG, ng_slice - g);
        const uint32_t sA = base + slot * C::STAGE;
        for (int i = tid; i < C::BM * 2 * KG; i += C::NT) {
            const int r = i / (2 * KG), c = i % (2 * KG);
            const bool ok = r < valid;
            if (c < 2 * ng) cp16(sA + a4_chunk<KG>(r, c), ok ? A + r * lda + g * 32 + c * 16 : W, ok);
        }
        for (int i = tid; i < C::BN * KG; i += C::NT) {
            const int col = i / KG, c = i % KG;
            const bool ok = col < cvalid;
            if (c < ng) cp16(sA + C::A + w4_chunk<KG>(col, c), ok ? W + col * ldw + (g + c) * 16 : W, ok);
        }
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
            const int r = tid + j * C::NT;
            SWord v = S127;
            if (r < C::BM) {
                if (r < valid) {
                    const uint8_t* ptr = SA + r * p.sa_ld + g;
                    if (ng == KG && (((uintptr_t)ptr & (sizeof(SWord) - 1)) == 0)) {
                        v = *reinterpret_cast<const SWord*>(ptr);
                    } else {
                        SWord acc_s = 0;
#pragma unroll
                        for (int s = 0; s < KG; ++s) {
                            const SWord b = (s < ng) ? (SWord)ptr[s] : (SWord)0x7fu;
                            acc_s |= (b << (s * 8));
                        }
                        v = acc_s;
                    }
                }
            } else if (r < NROWS_S) {
                const int col = r - C::BM;
                if (col < cvalid) {
                    const uint8_t* ptr = WS + (long long)col * groups + g;
                    if (ng == KG && (((uintptr_t)ptr & (sizeof(SWord) - 1)) == 0)) {
                        v = *reinterpret_cast<const SWord*>(ptr);
                    } else {
                        SWord acc_s = 0;
#pragma unroll
                        for (int s = 0; s < KG; ++s) {
                            const SWord b = (s < ng) ? (SWord)ptr[s] : (SWord)0x7fu;
                            acc_s |= (b << (s * 8));
                        }
                        v = acc_s;
                    }
                }
            }
            sv[j] = v;
        }
    };
    auto store = [&](int st) {
        SWord* S = reinterpret_cast<SWord*>(smem + (st % C::ST) * C::STAGE + C::A + C::W);
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
            const int r = tid + j * C::NT;
            if (r < NROWS_S) S[r] = sv[j];
        }
    };
    for (int st = 0; st < C::ST - 1; ++st) {
        if (st < stages) {
            load(st);
            store(st);
        }
        cp_commit();
    }
    for (int st = 0; st < stages; ++st) {
        cp_wait<C::ST - 2>();
        __syncthreads();
        const int next = st + C::ST - 1;
        if (next < stages) load(next);
        cp_commit();
        const uint8_t* sA = smem + (st % C::ST) * C::STAGE;
        const uint8_t* S = sA + C::A + C::W;
        const int steps = min(KG, ng_slice - KG * st);
#pragma unroll
        for (int k = 0; k < KG; ++k) {
            if (k >= steps) break;
            uint32_t a[C::RM][4], sa[C::RM];
#pragma unroll
            for (int i = 0; i < C::RM; ++i) {
                const int r = wrow + 16 * i + l.g, off = (l.t & 1) * 8, c = 2 * k + (l.t >> 1);
                const uint2 lo = *reinterpret_cast<const uint2*>(sA + a4_chunk<KG>(r, c) + off);
                const uint2 hi = *reinterpret_cast<const uint2*>(sA + a4_chunk<KG>(r + 8, c) + off);
                a[i][0] = lo.x;
                a[i][1] = hi.x;
                a[i][2] = lo.y;
                a[i][3] = hi.y;
                sa[i] = S[(r + ((l.t & 1) << 3)) * KG + k];
            }
            uint32_t b[C::NW][2], sb[C::NW];
#pragma unroll
            for (int j = 0; j < C::NW; ++j) {
                const int col = wcol + 8 * j + l.g;
                expand_e2m1(*reinterpret_cast<const uint32_t*>(sA + C::A + w4_chunk<KG>(col, k) + 4 * l.t), b[j]);
                sb[j] = S[C::SA + col * KG + k];
            }
#pragma unroll
            for (int i = 0; i < C::RM; ++i)
#pragma unroll
                for (int j = 0; j < C::NW; ++j) mma_e2m1(acc[i][j], a[i], b[j], sa[i], sb[j]);
        }
        if (next < stages) store(next);
    }
    cp_wait<0>();
    __syncthreads();
    store_acc<C::RM, C::NW>(acc, p.y, p.y_ld, p.y_col, p.part, p.m, p.n, p.s, slice, p.f32 != 0, row0 + wrow, col0 + wcol, l);
}

template <class C>
__device__ __forceinline__ void proj_tiles_mxfp4(const RelProj& p, uint8_t* smem, int tid, int first, int stride) {
    const int mb = (p.m + C::BM - 1) / C::BM, nb = (p.n + C::BN - 1) / C::BN;
    const int tiles = p.s * mb * nb;
    for (int t = first; t < tiles; t += stride) {
        const int slice = t / (mb * nb), rem = t % (mb * nb);
        proj_tile_mxfp4<C>(p, (rem / nb) * C::BM, (rem % nb) * C::BN, slice, smem, tid);
    }
}

}  // namespace rel

using Decode4 = rel::Cfg4<16, 64, 1, 4, 3, 8>;
using Mid4 = rel::Cfg4<64, 64, 2, 4, 3, 4>;
using Prompt4 = rel::Cfg4<128, 128, 4, 4, 3, 4>;

extern "C" __global__ void __launch_bounds__(Decode4::NT, 2) tf_dsv41_rel_mxfp4(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles_mxfp4<Decode4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}
extern "C" __global__ void __launch_bounds__(Mid4::NT) tf_dsv41_rel_mxfp4_mid(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles_mxfp4<Mid4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(Prompt4::NT) tf_dsv41_rel_mxfp4_prompt(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles_mxfp4<Prompt4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(Decode4::NT) tf_dsv41_rel_mxfp4_grp(RelProjGrp g) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int gi = blockIdx.y;
    if (gi >= g.g) return;
    RelProj p;
    p.a = g.a;
    p.a_off = g.a_off[gi];
    p.a_ld = g.a_ld;
    p.sa = g.sa;
    p.sa_off = g.sa_off[gi];
    p.sa_ld = g.sa_ld;
    p.w = g.w[gi];
    p.ws = g.ws[gi];
    p.y = g.y[gi];
    p.y_ld = g.y_ld;
    p.y_col = g.y_col[gi];
    p.part = nullptr;
    p.m = g.m;
    p.n = g.n;
    p.k = g.k;
    p.s = 1;
    p.f32 = g.f32;
    p.pad = 0;
    rel::proj_tiles_mxfp4<Decode4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// Staged cp.async INT8-g32 (SIOQ_TIER_HI8=17 + SIOQ_SCALE_G32_FP16_A8=7): BF16 A x int8 W (1x32 FP16 scale) via BF16 MMA.
namespace rel {

__device__ __forceinline__ uint32_t i8x2_to_bf16x2(const int8_t* p) {
    const uint32_t lo = (uint32_t)__bfloat16_as_ushort(__int2bfloat16_rn((int)p[0]));
    const uint32_t hi = (uint32_t)__bfloat16_as_ushort(__int2bfloat16_rn((int)p[1]));
    return lo | (hi << 16);
}

template <int BM_, int BN_, int WM_, int WN_, int ST_, int KG_>
struct CfgI8 {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, ST = ST_, KG = KG_;
    static constexpr int NT = 32 * WM * WN, RM = BM / WM / 16, NW = BN / WN / 8;
    static constexpr int AR = 64 * KG, WR = 32 * KG;
    static constexpr int A = BM * AR, W = BN * WR, WS = BN * KG * 2;
    static constexpr int STAGE = (A + W + WS + 127) & ~127;
    static constexpr int SMEM = ST * STAGE;
    static_assert(KG == 2 && RM >= 1 && NW >= 1 && ST >= 2 && STAGE % 128 == 0 && SMEM <= 101376, "CfgI8");
};

template <class C>
__device__ __forceinline__ void proj_tile_int8_g32(const RelProj& p, int row0, int col0, int slice, uint8_t* smem,
                                                   int tid) {
    constexpr int KG = C::KG;
    constexpr int RPT = (C::BN + C::NT - 1) / C::NT;

    const int groups = p.k >> 5;
    const int2 gr = slice_groups(groups, slice, p.s);
    const int g0 = gr.x, ng_slice = gr.y - gr.x;
    const int stages = (ng_slice + KG - 1) / KG;
    const long long lda = p.a_ld * 2, ldw = (long long)p.k;
    const int valid = min(C::BM, p.m - row0), cvalid = min(C::BN, p.n - col0);
    const uint8_t* A = p.a + p.a_off + row0 * lda + (long long)g0 * 64;
    const uint8_t* W = p.w + (long long)col0 * ldw + (long long)g0 * 32;
    const __half* WS = reinterpret_cast<const __half*>(p.ws) + (long long)col0 * groups + g0;
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);
    const int lane = tid & 31, warp = tid >> 5;
    const Lane l = lane_of(lane);
    const int wrow = (warp / C::WN) * C::RM * 16, wcol = (warp % C::WN) * C::NW * 8;
    float acc[C::RM][C::NW][4] = {};
    uint32_t sv[RPT];

    auto load = [&](int st) {
        const int slot = st % C::ST, g = KG * st, ng = min(KG, ng_slice - g);
        const uint32_t sA = base + slot * C::STAGE;
        stage_rows<128>(sA, A + (long long)g * 64, lda, C::BM, valid, ng * 64, tid, C::NT);
        stage_rows<64>(sA + C::A, W + (long long)g * 32, ldw, C::BN, cvalid, ng * 32, tid, C::NT);
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
            const int col = tid + j * C::NT;
            uint32_t v = 0u;
            if (col < cvalid) {
                const __half* ptr = WS + (long long)col * groups + g;
                if (ng == 2 && (((uintptr_t)ptr & 3u) == 0u)) {
                    v = *reinterpret_cast<const uint32_t*>(ptr);
                } else {
                    const uint32_t h0 = (uint32_t)__half_as_ushort(ptr[0]);
                    const uint32_t h1 = ng > 1 ? (uint32_t)__half_as_ushort(ptr[1]) : 0u;
                    v = h0 | (h1 << 16);
                }
            }
            sv[j] = v;
        }
    };
    auto store = [&](int st) {
        uint32_t* S = reinterpret_cast<uint32_t*>(smem + (st % C::ST) * C::STAGE + C::A + C::W);
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
            const int col = tid + j * C::NT;
            if (col < C::BN) S[col] = sv[j];
        }
    };

    for (int st = 0; st < C::ST - 1; ++st) {
        if (st < stages) {
            load(st);
            store(st);
        }
        cp_commit();
    }
    for (int st = 0; st < stages; ++st) {
        cp_wait<C::ST - 2>();
        __syncthreads();
        const int next = st + C::ST - 1;
        if (next < stages) load(next);
        cp_commit();
        const uint32_t sA = base + (st % C::ST) * C::STAGE;
        const uint8_t* sW = smem + (st % C::ST) * C::STAGE + C::A;
        const __half* S = reinterpret_cast<const __half*>(sW + C::W);
        const int steps = min(KG, ng_slice - KG * st);
#pragma unroll
        for (int k = 0; k < KG; ++k) {
            if (k >= steps) break;
            uint32_t a0[C::RM][4], a1[C::RM][4];
#pragma unroll
            for (int i = 0; i < C::RM; ++i) {
                frag_rows_shared<128>(sA, wrow + 16 * i, 2 * k, lane, a0[i]);
                frag_rows_shared<128>(sA, wrow + 16 * i, 2 * k + 1, lane, a1[i]);
            }
#pragma unroll
            for (int j = 0; j < C::NW; ++j) {
                const int col = wcol + 8 * j + l.g;
                const int8_t* w0 = reinterpret_cast<const int8_t*>(sW + chunk_at<64>(col, 2 * k));
                const int8_t* w1 = reinterpret_cast<const int8_t*>(sW + chunk_at<64>(col, 2 * k + 1));
                const uint32_t b0[2] = {i8x2_to_bf16x2(w0 + 2 * l.t), i8x2_to_bf16x2(w0 + 8 + 2 * l.t)};
                const uint32_t b1[2] = {i8x2_to_bf16x2(w1 + 2 * l.t), i8x2_to_bf16x2(w1 + 8 + 2 * l.t)};
                const float sc0 = __half2float(S[(wcol + 8 * j + 2 * l.t) * KG + k]);
                const float sc1 = __half2float(S[(wcol + 8 * j + 2 * l.t + 1) * KG + k]);
#pragma unroll
                for (int i = 0; i < C::RM; ++i) {
                    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_bf16(t, a0[i], b0);
                    mma_bf16(t, a1[i], b1);
                    acc[i][j][0] = fmaf(t[0], sc0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(t[1], sc1, acc[i][j][1]);
                    acc[i][j][2] = fmaf(t[2], sc0, acc[i][j][2]);
                    acc[i][j][3] = fmaf(t[3], sc1, acc[i][j][3]);
                }
            }
        }
        if (next < stages) store(next);
    }
    cp_wait<0>();
    __syncthreads();
    store_acc<C::RM, C::NW>(acc, p.y, p.y_ld, p.y_col, p.part, p.m, p.n, p.s, slice, p.f32 != 0, row0 + wrow,
                            col0 + wcol, l);
}

template <class C>
__device__ __forceinline__ void proj_tiles_int8_g32(const RelProj& p, uint8_t* smem, int tid, int first, int stride) {
    const int mb = (p.m + C::BM - 1) / C::BM, nb = (p.n + C::BN - 1) / C::BN;
    const int tiles = p.s * mb * nb;
    for (int t = first; t < tiles; t += stride) {
        const int slice = t / (mb * nb), rem = t % (mb * nb);
        proj_tile_int8_g32<C>(p, (rem / nb) * C::BM, (rem % nb) * C::BN, slice, smem, tid);
    }
}

}  // namespace rel

using DecodeI8 = rel::CfgI8<16, 64, 1, 4, 4, 2>;
using MidI8 = rel::CfgI8<64, 64, 2, 2, 4, 2>;
using PromptI8 = rel::CfgI8<128, 128, 4, 4, 3, 2>;

extern "C" __global__ void __launch_bounds__(DecodeI8::NT, 2) tf_dsv41_rel_int8_g32(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles_int8_g32<DecodeI8>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(MidI8::NT) tf_dsv41_rel_int8_g32_mid(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles_int8_g32<MidI8>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(PromptI8::NT) tf_dsv41_rel_int8_g32_prompt(RelProj p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::proj_tiles_int8_g32<PromptI8>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}
