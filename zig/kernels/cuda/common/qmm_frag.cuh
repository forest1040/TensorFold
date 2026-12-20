// Shared device primitives: cp.async, ldmatrix (x2, x4, x4 .trans), bf16 mma, int4 and e2m1 pair decoding, swizzle.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "fp_pairs.cuh"
#include "cp_async.cuh"

namespace qmm_frag {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t ld_smem_u32_sm70(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ uint32_t ld_smem_u16_sm70(uint32_t addr) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(addr));
    return static_cast<uint32_t>(v);
}

__device__ __forceinline__ void mma884_sm70(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bf2_to_h2_clamped_sm70(uint32_t pk) {
    const float f0 = fminf(fmaxf(__uint_as_float((pk & 0xFFFFu) << 16), -65504.0f), 65504.0f);
    const float f1 = fminf(fmaxf(__uint_as_float(pk & 0xFFFF0000u), -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// 6-shuffle butterfly reduce-scatter of mma.m8n8k4's 8 FP32 outputs across 4 quadpairs q=0..3
// (replaces 16-shuffle full reduction: each quadpair keeps only its 2 target lanes v0, v1).
__device__ __forceinline__ void mma884_reduce_scatter_sm70(const float (&dm)[8], int q, float& v0, float& v1) {
    const bool qhi = (q >= 2);
    const float s0 = (qhi ? dm[4] : dm[0]) + __shfl_xor_sync(0xffffffffu, qhi ? dm[0] : dm[4], 8);
    const float s1 = (qhi ? dm[5] : dm[1]) + __shfl_xor_sync(0xffffffffu, qhi ? dm[1] : dm[5], 8);
    const float s2 = (qhi ? dm[6] : dm[2]) + __shfl_xor_sync(0xffffffffu, qhi ? dm[2] : dm[6], 8);
    const float s3 = (qhi ? dm[7] : dm[3]) + __shfl_xor_sync(0xffffffffu, qhi ? dm[3] : dm[7], 8);
    const bool qodd = (q & 1) != 0;
    v0 = (qodd ? s2 : s0) + __shfl_xor_sync(0xffffffffu, qodd ? s0 : s2, 4);
    v1 = (qodd ? s3 : s1) + __shfl_xor_sync(0xffffffffu, qodd ? s1 : s3, 4);
}

struct Sm70A {
    uint32_t lo0, lo1, hi0, hi1;
};

struct Sm70B {
    uint32_t b0, b1;
};

template <bool V>
struct Sm70Bool {
    static constexpr bool value = V;
};

template <int V>
struct Sm70Int {
    static constexpr int value = V;
};

// Pre-convert (when IS_BF16) and permute Ampere A fragment (16x16) into Volta m8n8k4 register layout.
// All __shfl_sync calls are 100% unconditional across all 32 lanes (Volta ITS safety).
template <bool IS_BF16, bool DO_HI = true>
__device__ __forceinline__ Sm70A sm70_prep_a(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    const int lane = threadIdx.x & 31;
    const int q = (lane >> 2) & 3;
    const int idx = (lane & 3) + 4 * (lane >= 16);
    const int src0 = 4 * idx + 2 * (q & 1);
    const int src1 = src0 + 1;
    const bool qlo = (q < 2);
    if constexpr (IS_BF16) {
        a0 = bf2_to_h2_clamped_sm70(a0);
        a2 = bf2_to_h2_clamped_sm70(a2);
        if constexpr (DO_HI) {
            a1 = bf2_to_h2_clamped_sm70(a1);
            a3 = bf2_to_h2_clamped_sm70(a3);
        }
    }
    const uint32_t a0_0 = __shfl_sync(0xffffffffu, a0, src0);
    const uint32_t a0_1 = __shfl_sync(0xffffffffu, a0, src1);
    const uint32_t a2_0 = __shfl_sync(0xffffffffu, a2, src0);
    const uint32_t a2_1 = __shfl_sync(0xffffffffu, a2, src1);
    Sm70A out;
    out.lo0 = qlo ? a0_0 : a2_0;
    out.lo1 = qlo ? a0_1 : a2_1;
    if constexpr (DO_HI) {
        const uint32_t a1_0 = __shfl_sync(0xffffffffu, a1, src0);
        const uint32_t a1_1 = __shfl_sync(0xffffffffu, a1, src1);
        const uint32_t a3_0 = __shfl_sync(0xffffffffu, a3, src0);
        const uint32_t a3_1 = __shfl_sync(0xffffffffu, a3, src1);
        out.hi0 = qlo ? a1_0 : a3_0;
        out.hi1 = qlo ? a1_1 : a3_1;
    } else {
        out.hi0 = 0u;
        out.hi1 = 0u;
    }
    return out;
}

// Pre-convert (when IS_BF16) and permute Ampere B fragment (8x16) into Volta m8n8k4 register layout.
template <bool IS_BF16>
__device__ __forceinline__ Sm70B sm70_prep_b(uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31;
    const int q = (lane >> 2) & 3;
    const int idx = (lane & 3) + 4 * (lane >= 16);
    const int src0 = 4 * idx + 2 * (q & 1);
    const int src1 = src0 + 1;
    const bool qlo = (q < 2);
    if constexpr (IS_BF16) {
        b0 = bf2_to_h2_clamped_sm70(b0);
        b1 = bf2_to_h2_clamped_sm70(b1);
    }
    const uint32_t b0_0 = __shfl_sync(0xffffffffu, b0, src0);
    const uint32_t b0_1 = __shfl_sync(0xffffffffu, b0, src1);
    const uint32_t b1_0 = __shfl_sync(0xffffffffu, b1, src0);
    const uint32_t b1_1 = __shfl_sync(0xffffffffu, b1, src1);
    Sm70B out;
    out.b0 = qlo ? b0_0 : b1_0;
    out.b1 = qlo ? b0_1 : b1_1;
    return out;
}

// Reduce-scatter persistent Volta m8n8k4 accumulators (d_lo, d_hi) into Ampere m16n8 layout d[4].
template <bool ACCUM, bool DO_HI = true>
__device__ __forceinline__ void sm70_reduce_scatter_to_d(
        float (&d)[4], const float (&d_lo)[8], const float (&d_hi)[8]) {
    const int lane = threadIdx.x & 31;
    const int q = (lane >> 2) & 3;
    const int g = lane >> 2, t = lane & 3;
    const int want_q = ((g >> 1) & 1) | ((t >> 1) << 1);
    const int out_src = ((g >> 2) << 4) | (want_q << 2) | ((t & 1) << 1) | (g & 1);

    float v0, v1;
    mma884_reduce_scatter_sm70(d_lo, q, v0, v1);
    const float r0 = __shfl_sync(0xffffffffu, v0, out_src);
    const float r1 = __shfl_sync(0xffffffffu, v1, out_src);
    if constexpr (ACCUM) {
        d[0] += r0;
        d[1] += r1;
    } else {
        d[0] = r0;
        d[1] = r1;
    }
    if constexpr (DO_HI) {
        float v2, v3;
        mma884_reduce_scatter_sm70(d_hi, q, v2, v3);
        const float r2 = __shfl_sync(0xffffffffu, v2, out_src);
        const float r3 = __shfl_sync(0xffffffffu, v3, out_src);
        if constexpr (ACCUM) {
            d[2] += r2;
            d[3] += r3;
        } else {
            d[2] = r2;
            d[3] = r3;
        }
    } else if constexpr (!ACCUM) {
        d[2] = 0.f;
        d[3] = 0.f;
    }
}

// Single k16 step on pre-permuted Volta fragments (sequential d_lo / d_hi cuts peak temp regs 16 -> 8).
template <bool ACCUM, bool DO_HI = true>
__device__ __forceinline__ void sm70_mma_prepped(float (&d)[4], const Sm70A& a, const Sm70B& b) {
    const int lane = threadIdx.x & 31;
    const int q = (lane >> 2) & 3;
    const int g = lane >> 2, t = lane & 3;
    const int want_q = ((g >> 1) & 1) | ((t >> 1) << 1);
    const int out_src = ((g >> 2) << 4) | (want_q << 2) | ((t & 1) << 1) | (g & 1);
    {
        float dm[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        mma884_sm70(dm, a.lo0, a.lo1, b.b0, b.b1);
        float v0, v1;
        mma884_reduce_scatter_sm70(dm, q, v0, v1);
        const float r0 = __shfl_sync(0xffffffffu, v0, out_src);
        const float r1 = __shfl_sync(0xffffffffu, v1, out_src);
        if constexpr (ACCUM) { d[0] += r0; d[1] += r1; }
        else { d[0] = r0; d[1] = r1; }
    }
    if constexpr (DO_HI) {
        float dm[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        mma884_sm70(dm, a.hi0, a.hi1, b.b0, b.b1);
        float v2, v3;
        mma884_reduce_scatter_sm70(dm, q, v2, v3);
        const float r2 = __shfl_sync(0xffffffffu, v2, out_src);
        const float r3 = __shfl_sync(0xffffffffu, v3, out_src);
        if constexpr (ACCUM) { d[2] += r2; d[3] += r3; }
        else { d[2] = r2; d[3] = r3; }
    } else if constexpr (!ACCUM) {
        d[2] = 0.f; d[3] = 0.f;
    }
}

// Two consecutive k16 steps (one k32 group) fused into a single reduce-scatter (sequential d_lo / d_hi -> 8 temp regs).
template <bool ACCUM, bool DO_HI = true>
__device__ __forceinline__ void sm70_mma_pair_prepped(
        float (&d)[4], const Sm70A& a0, const Sm70B& b0, const Sm70A& a1, const Sm70B& b1) {
    const int lane = threadIdx.x & 31;
    const int q = (lane >> 2) & 3;
    const int g = lane >> 2, t = lane & 3;
    const int want_q = ((g >> 1) & 1) | ((t >> 1) << 1);
    const int out_src = ((g >> 2) << 4) | (want_q << 2) | ((t & 1) << 1) | (g & 1);
    {
        float dm[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        mma884_sm70(dm, a0.lo0, a0.lo1, b0.b0, b0.b1);
        mma884_sm70(dm, a1.lo0, a1.lo1, b1.b0, b1.b1);
        float v0, v1;
        mma884_reduce_scatter_sm70(dm, q, v0, v1);
        const float r0 = __shfl_sync(0xffffffffu, v0, out_src);
        const float r1 = __shfl_sync(0xffffffffu, v1, out_src);
        if constexpr (ACCUM) { d[0] += r0; d[1] += r1; }
        else { d[0] = r0; d[1] = r1; }
    }
    if constexpr (DO_HI) {
        float dm[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        mma884_sm70(dm, a0.hi0, a0.hi1, b0.b0, b0.b1);
        mma884_sm70(dm, a1.hi0, a1.hi1, b1.b0, b1.b1);
        float v2, v3;
        mma884_reduce_scatter_sm70(dm, q, v2, v3);
        const float r2 = __shfl_sync(0xffffffffu, v2, out_src);
        const float r3 = __shfl_sync(0xffffffffu, v3, out_src);
        if constexpr (ACCUM) { d[2] += r2; d[3] += r3; }
        else { d[2] = r2; d[3] = r3; }
    } else if constexpr (!ACCUM) {
        d[2] = 0.f; d[3] = 0.f;
    }
}

// Single-basic-block, zero-branch, zero-stack-spill Volta sm_70 mma.m8n8k4 tensor-core implementation
// of Ampere m16n8k16 (BF16 or FP16). Clamped BF16->FP16 + convergent shuffles (Volta ITS safe),
// with compile-time DO_HI=false skip for M <= 8 tiles (cuts MMA + shuffle cost in half).
template <bool IS_BF16, bool ACCUM, bool DO_HI = true>
__device__ __forceinline__ void mma_m16n8k16_sm70(
        float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const Sm70A pa = sm70_prep_a<IS_BF16, DO_HI>(a0, a1, a2, a3);
    const Sm70B pb = sm70_prep_b<IS_BF16>(b0, b1);
    sm70_mma_prepped<ACCUM, DO_HI>(d, pa, pb);
}
#endif

template <int GS, int BM, int BN, int WM, int WN, int STAGES>
struct LaneTile {
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;               // m16 tiles a warp
    static constexpr int NT = BN / WN / 8;                // n8 tiles a warp
    static constexpr int ROW = GS * 2;                    // bytes of one input row a group
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;                    // stage bytes: inputs,
    static constexpr int W = BN * GS / 2;                 // weights,
    static constexpr int S = BN * 2;                      // scales, biases (bf16),
    static constexpr int XS = BM * 4;                     // and input sums (fp32)
    static constexpr int STAGE = X + W + 2 * S + XS;
    static constexpr int PARTIALS = MT * NT * 4 * THREADS * 4;   // a K slice's partial, parked for the cluster sum
    static constexpr int SMEM = STAGES * STAGE > PARTIALS ? STAGES * STAGE : PARTIALS;
};

using tf_common::smem;

using tf_common::cp16;

using tf_common::cp16z;

using tf_common::cp8;

using tf_common::cp4;

using tf_common::ld_nc;

__device__ __forceinline__ void commit() { tf_common::cp_commit(); }

template <int N>
__device__ __forceinline__ void wait() { tf_common::cp_wait<N>(); }

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const uint32_t a = smem(p);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t row_addr = __shfl_sync(0xffffffffu, a, 8 * k + g);
        r[k] = ld_smem_u32_sm70(row_addr + 4 * t);
    }
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem(p)));
#endif
}

__device__ __forceinline__ void ldmatrix2(uint32_t (&r)[2], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const uint32_t a = smem(p);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t row_addr = __shfl_sync(0xffffffffu, a, 8 * k + g);
        r[k] = ld_smem_u32_sm70(row_addr + 4 * t);
    }
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(smem(p)));
#endif
}

__device__ __forceinline__ void ldmatrix4t(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const uint32_t a = smem(p);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t a0 = __shfl_sync(0xffffffffu, a, 8 * k + 2 * t);
        const uint32_t a1 = __shfl_sync(0xffffffffu, a, 8 * k + 2 * t + 1);
        const uint32_t lo = ld_smem_u16_sm70(a0 + 2 * g);
        const uint32_t hi = ld_smem_u16_sm70(a1 + 2 * g);
        r[k] = lo | (hi << 16);
    }
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem(p)));
#endif
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<true, true>(d, a[0], a[1], a[2], a[3], b0, b1);
#else
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<true, false>(d, a[0], a[1], a[2], a[3], b0, b1);
#else
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#endif
}

__device__ __forceinline__ uint32_t pair(uint32_t w, int s) {
    const uint32_t t = ((w >> s) & 0x000F000Fu) | 0x43004300u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const float f0 = __uint_as_float((t & 0xFFFFu) << 16) - 128.0f;
    const float f1 = __uint_as_float(t & 0xFFFF0000u) - 128.0f;
    return static_cast<uint32_t>(tf_common::f32_to_bf16_rn_sm70(f0)) |
           (static_cast<uint32_t>(tf_common::f32_to_bf16_rn_sm70(f1)) << 16);
#elif __CUDA_ARCH__ >= 900
    uint32_t r;
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x43004300u));
    return r;
#else
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x3F803F80u), "r"(0xC300C300u));
    return r;
#endif
}

using tf_common::fp4pair;

__device__ __forceinline__ void grid_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void grid_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ int2 tile_of(int b, int M, int N, int BM, int BN, int group) {
    const int rows_t = (M + BM - 1) / BM, cols_t = (N + BN - 1) / BN, band = group * cols_t;
    const int first = b / band * group, in_band = b % band, height = min(group, rows_t - first);
    return make_int2((first + in_band % height) * BM, in_band / height * BN);
}

template <int CHUNKS>
__device__ __forceinline__ int swz(int r, int c) { return c ^ (r % CHUNKS); }

__device__ __forceinline__ void ldmatrix4(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t row_addr = __shfl_sync(0xffffffffu, a, 8 * k + g);
        r[k] = ld_smem_u32_sm70(row_addr + 4 * t);
    }
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#endif
}

__device__ __forceinline__ void ldmatrix2(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t row_addr = __shfl_sync(0xffffffffu, a, 8 * k + g);
        r[k] = ld_smem_u32_sm70(row_addr + 4 * t);
    }
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#endif
}

__device__ __forceinline__ void ldmatrix4t(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t a0 = __shfl_sync(0xffffffffu, a, 8 * k + 2 * t);
        const uint32_t a1 = __shfl_sync(0xffffffffu, a, 8 * k + 2 * t + 1);
        const uint32_t lo = ld_smem_u16_sm70(a0 + 2 * g);
        const uint32_t hi = ld_smem_u16_sm70(a1 + 2 * g);
        r[k] = lo | (hi << 16);
    }
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#endif
}

__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<true, true>(d, a0, a1, a2, a3, b0, b1);
#else
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma0(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<true, false>(d, a0, a1, a2, a3, b0, b1);
#else
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
#endif
}

__device__ __forceinline__ void mma_v(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    float d[4] = {c[0], c[1], c[2], c[3]};
    mma_m16n8k16_sm70<true, true>(d, a[0], a[1], a[2], a[3], b[0], b[1]);
    c[0] = d[0]; c[1] = d[1]; c[2] = d[2]; c[3] = d[3];
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<false, true>(d, a[0], a[1], a[2], a[3], b0, b1);
#else
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16_v(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<false, true>(d, a[0], a[1], a[2], a[3], b[0], b[1]);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void mma_lo(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<true, true, false>(d, a[0], a[1], a[2], a[3], b0, b1);
#else
    mma(d, a, b0, b1);
#endif
}

__device__ __forceinline__ void mma0_lo(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<true, false, false>(d, a[0], a[1], a[2], a[3], b0, b1);
#else
    mma0(d, a, b0, b1);
#endif
}

__device__ __forceinline__ void mma_lo(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<true, true, false>(d, a0, a1, a2, a3, b0, b1);
#else
    mma(d, a0, a1, a2, a3, b0, b1);
#endif
}

__device__ __forceinline__ void mma0_lo(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<true, false, false>(d, a0, a1, a2, a3, b0, b1);
#else
    mma0(d, a0, a1, a2, a3, b0, b1);
#endif
}

__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<false, true, true>(d, a0, a1, a2, a3, b0, b1);
#else
    const uint32_t a[4] = {a0, a1, a2, a3};
    mma_f16(d, a, b0, b1);
#endif
}

__device__ __forceinline__ void mma_f16_lo(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_m16n8k16_sm70<false, true, false>(d, a0, a1, a2, a3, b0, b1);
#else
    const uint32_t a[4] = {a0, a1, a2, a3};
    mma_f16(d, a, b0, b1);
#endif
}

__device__ __forceinline__ uint32_t pairm(uint32_t w, int s, uint32_t mask) {
    const uint32_t t = ((w >> s) & mask) | 0x43004300u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const float f0 = __uint_as_float((t & 0xFFFFu) << 16) - 128.0f;
    const float f1 = __uint_as_float(t & 0xFFFF0000u) - 128.0f;
    return static_cast<uint32_t>(tf_common::f32_to_bf16_rn_sm70(f0)) |
           (static_cast<uint32_t>(tf_common::f32_to_bf16_rn_sm70(f1)) << 16);
#elif __CUDA_ARCH__ >= 900
    uint32_t r;
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x43004300u));
    return r;
#else
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x3F803F80u), "r"(0xC300C300u));
    return r;
#endif
}

} // namespace qmm_frag
