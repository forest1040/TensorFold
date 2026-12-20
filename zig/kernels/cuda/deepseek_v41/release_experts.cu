// DeepSeek V4.1 release experts (ours): grouping, MXFP4 gate/up and down, the shared SwiGLU round trip, the combine.
#include "release_moe_tile.cuh"
#include "../common/l2_policy.cuh"

// One CTA: count each slot's pairs, scan, then place pairs in (slot, row, k) order a warp at a time (deterministic).
extern "C" __global__ void __launch_bounds__(1024) tf_dsv41_rel_group(RelGroup p) {
    extern __shared__ int cursor[];
    const int pairs = p.m * p.topk, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int s = threadIdx.x; s < p.nslots; s += 1024) cursor[s] = 0;
    tf_common::pdl_wait();
    auto slot = [&](int i) {
        const int id = p.ids[i];
        return (id >= 0 && id < p.nids) ? p.slot_of[id] : -1;
    };
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += 1024) {
        const int s = slot(i);
        if (s >= 0) atomicAdd(&cursor[s], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int at = 0, used = 0;
        for (int s = 0; s < p.nslots; ++s) {
            const int c = cursor[s];
            p.offs[s] = at;
            cursor[s] = at;
            if (c > 0) p.active[used++] = s;
            at += c;
        }
        p.offs[p.nslots] = at;
        *p.nactive = used;
    }
    __syncthreads();
    for (int base = 0; base < pairs; base += 1024) {
        const int i = base + threadIdx.x;
        const int s = i < pairs ? slot(i) : -2;
        for (int w = 0; w < 32; ++w) {
            if (warp == w) {
                const unsigned same = __match_any_sync(0xffffffffu, s);
                const int leader = __ffs(same) - 1;
                const int rank = __popc(same & ((1u << lane) - 1u));
                int start = 0;
                if (lane == leader && s >= 0) {
                    start = cursor[s];
                    cursor[s] = start + __popc(same);
                }
                start = __shfl_sync(0xffffffffu, start, leader);
                if (s >= 0) {
                    p.pair_tok[start + rank] = i;
                    p.pair_of[i] = start + rank;
                } else if (s == -1) {
                    p.pair_of[i] = -1;
                }
            }
            __syncthreads();
        }
    }
    tf_common::pdl_launch();
}

// Staged CTA tiles over (active slot, columns): 16 pairs by 32 columns (decode) or 64 by 64 (prompt); the same steps.
extern "C" __global__ void __launch_bounds__(32) tf_dsv41_rel_gateup(RelGateUp p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::gateup_ctas<16, 32, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_rel_gateup_prompt(RelGateUp p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::gateup_ctas<64, 64, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(32) tf_dsv41_rel_down(RelDown p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::down_ctas<16, 32, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_dsv41_rel_down_prompt(RelDown p) {
    extern __shared__ __align__(16) uint8_t smem[];
    rel::down_ctas<64, 64, 4>(p, smem, threadIdx.x, blockIdx.x, gridDim.x);
}

// Warp tiles over (active slot, 32 columns) straight from global memory: the stage-free form, bit-equal.
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_rel_gateup_warp(RelGateUp p) {
    const rel::Lane l = rel::lane_of(threadIdx.x & 31);
    rel::slot_tiles(p.offs, p.active, p.nactive, p.n, blockIdx.x * 4 + (threadIdx.x >> 5), gridDim.x * 4,
                    [&](int slot, int first, int npairs, int col0) { rel::gateup_tile(p, slot, first, npairs, col0, l); });
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_rel_down_warp(RelDown p) {
    const rel::Lane l = rel::lane_of(threadIdx.x & 31);
    rel::slot_tiles(p.offs, p.active, p.nactive, p.n, blockIdx.x * 4 + (threadIdx.x >> 5), gridDim.x * 4,
                    [&](int slot, int first, int npairs, int col0) { rel::down_tile(p, slot, first, npairs, col0, l); });
}

// part [pairs, n] bf16 grouped partials, plus the shared expert's [m, n] (optional), into y at a row stride.
struct RelCombine {
    const __nv_bfloat16* part;
    const int* pair_of;
    const __nv_bfloat16* shared;
    long long shared_ld;
    void* y;
    long long y_ld;
    long long y_col;
    int m;
    int n;
    int topk;
    int f32;
};

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_rel_combine(RelCombine p) {
    tf_common::pdl_wait();
    // P4 vectorized 8xBF16 combine fast path (0-ULP bit-exact, 8x fewer pair_of reads & memory ops).
    const bool vec8 = ((p.n & 7) == 0) && ((p.y_ld & 7) == 0) && ((p.y_col & 7) == 0) &&
                      (((uintptr_t)p.part & 15u) == 0u) && (((uintptr_t)p.y & 15u) == 0u) &&
                      (!p.shared || (((uintptr_t)p.shared & 15u) == 0u && (p.shared_ld & 7) == 0));
    if (vec8) {
        const int n8 = p.n >> 3;
        const long long total8 = (long long)p.m * n8;
        for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < total8; i += (long long)gridDim.x * 256) {
            const long long row = i / n8;
            const int col = (int)(i % n8) << 3;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < p.topk; ++k) {
                const int at = p.pair_of[row * p.topk + k];
                if (at >= 0) {
                    float v[8];
                    rel::unpack_bf16x8(*reinterpret_cast<const uint4*>(p.part + (long long)at * p.n + col), v);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = acc[j] + v[j];
                }
            }
            if (p.shared) {
                float sv[8];
                rel::unpack_bf16x8(*reinterpret_cast<const uint4*>(p.shared + row * p.shared_ld + col), sv);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = acc[j] + sv[j];
            }
            const long long at_y = row * p.y_ld + p.y_col + col;
            if (p.f32) {
                float4* dst = reinterpret_cast<float4*>(static_cast<float*>(p.y) + at_y);
                dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
                dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
            } else {
                *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(p.y) + at_y) = rel::pack_bf16x8(acc);
            }
        }
        tf_common::pdl_launch();
        return;
    }
    const long long mn = (long long)p.m * p.n;
    for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < mn; i += (long long)gridDim.x * 256) {
        const long long row = i / p.n;
        const int col = (int)(i % p.n);
        const float r = rel::combine_row(p.part, p.pair_of, p.shared, p.shared_ld, p.n, p.topk, row, col);
        const long long at = row * p.y_ld + p.y_col + col;
        if (p.f32) {
            static_cast<float*>(p.y)[at] = r;
        } else {
            static_cast<__nv_bfloat16*>(p.y)[at] = __float2bfloat16_rn(r);
        }
    }
    tf_common::pdl_launch();
}

// The shared expert's glue: bf16 gate and up rows (views) through the routed epilogue without a route weight.
struct RelSwiglu {
    const __nv_bfloat16* gate;
    long long gate_ld;
    const __nv_bfloat16* up;
    long long up_ld;
    uint8_t* codes;
    uint8_t* scales;
    __nv_bfloat16* v;  // optional bf16 v (the contract's)
    int m;
    int n;
};

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_rel_swiglu_actq(RelSwiglu p) {
    const int per = p.n >> 5;
    const long long total_blks = (long long)p.m * per;
    // P4 (tqllm #65): vectorized 8xBF16 swiglu_actq (4 lanes/block = 64 blocks/CTA, uint4 load + uint2 FP8 store).
    const bool vec8 = (((uintptr_t)p.gate & 15u) == 0u) && (((uintptr_t)p.up & 15u) == 0u) &&
                      ((p.gate_ld & 7) == 0) && ((p.up_ld & 7) == 0) &&
                      (((uintptr_t)p.codes & 7u) == 0u) && (!p.v || (((uintptr_t)p.v & 15u) == 0u));
    if (vec8) {
        const int q_lane = threadIdx.x & 3;
        const int quad = threadIdx.x >> 2;
        for (long long blk = (long long)blockIdx.x * 64 + quad; blk < total_blks; blk += (long long)gridDim.x * 64) {
            const long long row = blk / per;
            const int b = (int)(blk % per);
            const int col = b * 32 + q_lane * 8;
            float gv[8], uv[8], v[8];
            rel::unpack_bf16x8(*reinterpret_cast<const uint4*>(p.gate + row * p.gate_ld + col), gv);
            rel::unpack_bf16x8(*reinterpret_cast<const uint4*>(p.up + row * p.up_ld + col), uv);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = rel::swiglu(gv[i], uv[i], 1.0f, false);
            uint8_t code[8];
            uint32_t scale;
            rel::actq_quad(v, code, scale);
            const long long at = row * p.n + col;
            *reinterpret_cast<uint2*>(p.codes + at) = rel::pack_u8x8(code);
            if (p.v) *reinterpret_cast<uint4*>(p.v + at) = rel::pack_bf16x8(v);
            if (q_lane == 0) p.scales[row * per + b] = (uint8_t)scale;
        }
        return;
    }
    const int lane = threadIdx.x & 31;
    for (long long blk = (long long)blockIdx.x * 8 + (threadIdx.x >> 5); blk < total_blks;
         blk += (long long)gridDim.x * 8) {
        const long long row = blk / per;
        const int col = (int)(blk % per) * 32 + lane;
        const float v = rel::swiglu(__bfloat162float(p.gate[row * p.gate_ld + col]),
                                    __bfloat162float(p.up[row * p.up_ld + col]), 1.0f, false);
        const long long at = row * p.n + (col - lane);
        if (p.v) p.v[at + lane] = __float2bfloat16_rn(v);
        rel::actq32(v, lane, p.codes + at, p.scales + row * per + (col >> 5), nullptr);
    }
}

// Weighted combine of TFQ routed expert outputs ey [m, topk, n] bf16 with wts + optional shared [m, n].
struct RelTfq6Combine {
    const __nv_bfloat16* ey;
    const float* wts;
    long long wts_ld;
    const __nv_bfloat16* shared;
    long long shared_ld;
    void* y;
    long long y_ld;
    long long y_col;
    int m;
    int n;
    int topk;
    int f32;
};

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_rel_tfq6_combine(RelTfq6Combine p) {
    const long long mn = (long long)p.m * p.n;
    for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < mn; i += (long long)gridDim.x * 256) {
        const long long row = i / p.n;
        const int col = (int)(i % p.n);
        float r = 0.0f;
        const __nv_bfloat16* er = p.ey + row * (long long)p.topk * p.n + col;
        const float* wr = p.wts + row * p.wts_ld;
        for (int k = 0; k < p.topk; ++k) {
            r = fmaf(wr[k], __bfloat162float(er[(long long)k * p.n]), r);
        }
        if (p.shared) r += __bfloat162float(p.shared[row * p.shared_ld + col]);
        const long long at = row * p.y_ld + p.y_col + col;
        if (p.f32) {
            static_cast<float*>(p.y)[at] = r;
        } else {
            static_cast<__nv_bfloat16*>(p.y)[at] = __float2bfloat16_rn(r);
        }
    }
}
