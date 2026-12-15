#pragma once

#include "../common/arch.hpp"
#include "../ops/common.hpp"

// sparse_parts with the same fp32 operations in the same order: 64-dim K LDS chunks, SMEM Q, direct batched V.

namespace {

constexpr int kLanesChunk = 64;
constexpr int kLanesChunkPad = kLanesChunk + 4;

template <int kVVec>
struct LanesVec;
template <>
struct LanesVec<4> {
    using Type = uint2;
};
template <>
struct LanesVec<8> {
    using Type = uint4;
};

template <int kKind>
__device__ __forceinline__ float lanes_widen_lo(uint32_t w) {
    if constexpr (kKind == 1) return __half2float(__ushort_as_half(static_cast<uint16_t>(w)));
    return __uint_as_float(w << 16);
}

template <int kKind>
__device__ __forceinline__ float lanes_widen_hi(uint32_t w) {
    if constexpr (kKind == 1) return __half2float(__ushort_as_half(static_cast<uint16_t>(w >> 16)));
    return __uint_as_float(w & 0xffff0000u);
}

template <int kKind, int kVHeads>
__device__ __forceinline__ void lanes_accum_v4(float (&o)[kVHeads][4], const float* ps_row, uint2 raw) {
    const float v0 = lanes_widen_lo<kKind>(raw.x), v1 = lanes_widen_hi<kKind>(raw.x);
    const float v2 = lanes_widen_lo<kKind>(raw.y), v3 = lanes_widen_hi<kKind>(raw.y);
    if constexpr (kVHeads == 8) {
        const float4 p0 = *reinterpret_cast<const float4*>(ps_row);
        const float4 p1 = *reinterpret_cast<const float4*>(ps_row + 4);
        o[0][0] += p0.x * v0; o[1][0] += p0.y * v0; o[2][0] += p0.z * v0; o[3][0] += p0.w * v0;
        o[4][0] += p1.x * v0; o[5][0] += p1.y * v0; o[6][0] += p1.z * v0; o[7][0] += p1.w * v0;
        o[0][1] += p0.x * v1; o[1][1] += p0.y * v1; o[2][1] += p0.z * v1; o[3][1] += p0.w * v1;
        o[4][1] += p1.x * v1; o[5][1] += p1.y * v1; o[6][1] += p1.z * v1; o[7][1] += p1.w * v1;
        o[0][2] += p0.x * v2; o[1][2] += p0.y * v2; o[2][2] += p0.z * v2; o[3][2] += p0.w * v2;
        o[4][2] += p1.x * v2; o[5][2] += p1.y * v2; o[6][2] += p1.z * v2; o[7][2] += p1.w * v2;
        o[0][3] += p0.x * v3; o[1][3] += p0.y * v3; o[2][3] += p0.z * v3; o[3][3] += p0.w * v3;
        o[4][3] += p1.x * v3; o[5][3] += p1.y * v3; o[6][3] += p1.z * v3; o[7][3] += p1.w * v3;
    } else if constexpr (kVHeads == 6) {
        const float4 p0 = *reinterpret_cast<const float4*>(ps_row);
        const float2 p1 = *reinterpret_cast<const float2*>(ps_row + 4);
        o[0][0] += p0.x * v0; o[1][0] += p0.y * v0; o[2][0] += p0.z * v0; o[3][0] += p0.w * v0;
        o[4][0] += p1.x * v0; o[5][0] += p1.y * v0;
        o[0][1] += p0.x * v1; o[1][1] += p0.y * v1; o[2][1] += p0.z * v1; o[3][1] += p0.w * v1;
        o[4][1] += p1.x * v1; o[5][1] += p1.y * v1;
        o[0][2] += p0.x * v2; o[1][2] += p0.y * v2; o[2][2] += p0.z * v2; o[3][2] += p0.w * v2;
        o[4][2] += p1.x * v2; o[5][2] += p1.y * v2;
        o[0][3] += p0.x * v3; o[1][3] += p0.y * v3; o[2][3] += p0.z * v3; o[3][3] += p0.w * v3;
        o[4][3] += p1.x * v3; o[5][3] += p1.y * v3;
    } else {
#pragma unroll
        for (int h = 0; h < kVHeads; ++h) {
            const float p = ps_row[h];
            o[h][0] += p * v0;
            o[h][1] += p * v1;
            o[h][2] += p * v2;
            o[h][3] += p * v3;
        }
    }
}

template <int kKind, int kVHeads>
__device__ __forceinline__ void lanes_accum_v8(float (&o)[kVHeads][8], const float* ps_row, uint4 raw) {
    const float v0 = lanes_widen_lo<kKind>(raw.x), v1 = lanes_widen_hi<kKind>(raw.x);
    const float v2 = lanes_widen_lo<kKind>(raw.y), v3 = lanes_widen_hi<kKind>(raw.y);
    const float v4 = lanes_widen_lo<kKind>(raw.z), v5 = lanes_widen_hi<kKind>(raw.z);
    const float v6 = lanes_widen_lo<kKind>(raw.w), v7 = lanes_widen_hi<kKind>(raw.w);
    if constexpr (kVHeads == 2) {
        const float2 p = *reinterpret_cast<const float2*>(ps_row);
        o[0][0] += p.x * v0; o[1][0] += p.y * v0; o[0][1] += p.x * v1; o[1][1] += p.y * v1;
        o[0][2] += p.x * v2; o[1][2] += p.y * v2; o[0][3] += p.x * v3; o[1][3] += p.y * v3;
        o[0][4] += p.x * v4; o[1][4] += p.y * v4; o[0][5] += p.x * v5; o[1][5] += p.y * v5;
        o[0][6] += p.x * v6; o[1][6] += p.y * v6; o[0][7] += p.x * v7; o[1][7] += p.y * v7;
    } else {
#pragma unroll
        for (int h = 0; h < kVHeads; ++h) {
            const float p = ps_row[h];
            o[h][0] += p * v0; o[h][1] += p * v1; o[h][2] += p * v2; o[h][3] += p * v3;
            o[h][4] += p * v4; o[h][5] += p * v5; o[h][6] += p * v6; o[h][7] += p * v7;
        }
    }
}

// Block (g, r, p) as sparse_parts over a kKind cache (1 fp16, 2 bf16): a lane a key, kQHeads heads per wave.
template <int kSparseGroup, int kKind, bool kTree = false>
__device__ void sparse_lanes(const float* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
                             const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                             const int* __restrict__ sparse, float* __restrict__ parts_o, float* __restrict__ parts_ms,
                             int heads, int kv_heads, int dims, long long cap, float scale, int parts,
                             const int* __restrict__ tree_tab = nullptr, const int* __restrict__ t_base_ptr = nullptr) {
    constexpr int kWaves = kSparseGroup <= 8 ? 2 : 4;
    constexpr int kVVec = kSparseGroup <= 8 ? 4 : 8;
    constexpr int kThreads = kWaves * 32;
    constexpr int kQHeads = (kSparseGroup + kWaves - 1) / kWaves;
    constexpr int kVDimThreads = kSparseMostDims / kVVec;
    constexpr int kVHeadSplits = kThreads / kVDimThreads;
    constexpr int kVHeads = (kSparseGroup + kVHeadSplits - 1) / kVHeadSplits;
    constexpr int kPsStride = ((kSparseGroup + 3) / 4) * 4;
    constexpr int kU4PerRow = kLanesChunk / 8;
    constexpr int kRowsPerStep = kThreads / kU4PerRow;
    constexpr int kSteps = kSparseTile / kRowsPerStep;

    __shared__ __attribute__((aligned(16))) uint16_t ks[kSparseTile][kLanesChunkPad];
    __shared__ __attribute__((aligned(16))) float ps[kSparseTile][kPsStride];
    __shared__ float fs[kPsStride], m_sh[kPsStride], l_sh[kPsStride];
    __shared__ long long koffs[kSparseTile];

    const int g = blockIdx.x, r = blockIdx.y, part = blockIdx.z;
    const int group = heads / kv_heads;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int n = count[r];
    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    const int lo = static_cast<int>(static_cast<long long>(part) * n / parts);
    const int hi = static_cast<int>(static_cast<long long>(part + 1) * n / parts);
    const long long head_base = static_cast<long long>(g) * cap * dims;
    const uint16_t* k16 = static_cast<const uint16_t*>(k) + head_base;
    const uint16_t* v16 = static_cast<const uint16_t*>(v) + head_base;
    const float* q_base = q + (static_cast<long long>(r) * heads + g * group) * dims;

    // Uniform wave-invariant Q pointers let RDNA issue scalar s_load_b128 directly without qs LDS staging.
    const int h0 = wave * kQHeads;
    const float* qp[kQHeads];
#pragma unroll
    for (int a = 0; a < kQHeads; ++a) qp[a] = q_base + (h0 + a < group ? h0 + a : 0) * dims;

    if (t < kPsStride) {
        m_sh[t] = -INFINITY;
        l_sh[t] = 0.f;
        fs[t] = 0.f;
    }
    float m_w[kQHeads], l_w[kQHeads];
#pragma unroll
    for (int a = 0; a < kQHeads; ++a) {
        m_w[a] = -INFINITY;
        l_w[a] = 0.f;
    }

    float o[kVHeads][kVVec];
#pragma unroll
    for (int h = 0; h < kVHeads; ++h) {
#pragma unroll
        for (int i = 0; i < kVVec; ++i) o[h][i] = 0.f;
    }

    const int dp = (t & (kVDimThreads - 1)) * kVVec;
    const int hv0 = (t / kVDimThreads) * kVHeads;
    const bool dp_ok = dp < dims;
    const uint16_t* vp = v16 + dp;
    const int sub_k = t / kU4PerRow;
    const int sub_c = (t % kU4PerRow) * 8;

    const bool use_koffs = listed || kTree;
    for (int t0 = lo; t0 < hi; t0 += kSparseTile) {
        const int tn = min(kSparseTile, hi - t0);
        const bool live = lane < tn;
        if (use_koffs) {
            if (t < kSparseTile && t < tn) {
                long long kj = listed ? static_cast<long long>(ids[r * id_stride + t0 + t])
                                      : static_cast<long long>(t0 + t);
                if constexpr (kTree) {
                    const int tb = t_base_ptr[0];
                    if (kj >= tb) kj = tb + tree_tab[r * 19 + 3 + (kj - tb)];
                }
                koffs[t] = kj * dims;
            }
            __syncthreads();
        }
        const uint16_t* kp[kSteps];
        bool kvalid[kSteps];
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int j = s * kRowsPerStep + sub_k;
            kvalid[s] = (j < tn);
            const long long off = kvalid[s] ? (use_koffs ? koffs[j] : static_cast<long long>(t0 + j) * dims) : 0;
            kp[s] = k16 + off + sub_c;
        }

        float sc[kQHeads];
#pragma unroll
        for (int a = 0; a < kQHeads; ++a) sc[a] = 0.f;

        for (int d0 = 0; d0 < dims; d0 += kLanesChunk) {
            if (d0 > 0) __syncthreads();
            const int dn = min(kLanesChunk, dims - d0);
            const bool c_ok = sub_c < dn;
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const int j = s * kRowsPerStep + sub_k;
                const uint4 kv =
                    (kvalid[s] && c_ok) ? *reinterpret_cast<const uint4*>(kp[s] + d0) : make_uint4(0, 0, 0, 0);
                // Row stride is 136 B (8-byte aligned on odd rows); split the 16-byte vector into two uint2 LDS stores.
                *reinterpret_cast<uint2*>(&ks[j][sub_c]) = make_uint2(kv.x, kv.y);
                *reinterpret_cast<uint2*>(&ks[j][sub_c + 4]) = make_uint2(kv.z, kv.w);
            }
            __syncthreads();
#pragma unroll 2
            for (int d = 0; d < dn; d += 4) {
                const uint2 w = *reinterpret_cast<const uint2*>(&ks[lane][d]);
                const float k0 = lanes_widen_lo<kKind>(w.x), k1 = lanes_widen_hi<kKind>(w.x);
                const float k2 = lanes_widen_lo<kKind>(w.y), k3 = lanes_widen_hi<kKind>(w.y);
                float4 xv[kQHeads];
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) xv[a] = *reinterpret_cast<const float4*>(qp[a] + d0 + d);
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) sc[a] += (xv[a].x * scale) * k0;
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) sc[a] += (xv[a].y * scale) * k1;
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) sc[a] += (xv[a].z * scale) * k2;
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) sc[a] += (xv[a].w * scale) * k3;
            }
        }

#pragma unroll
        for (int a = 0; a < kQHeads; ++a) {
            const int h = h0 + a;
            if (h >= group) {
                ps[lane][h] = 0.f;
                continue;
            }
            float top = live ? sc[a] : -INFINITY;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor(top, mask, 32));
            top = fmaxf(top, m_w[a]);
            const float e = live ? expf(sc[a] - top) : 0.f;
            float sum = e;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
            const float f = expf(m_w[a] - top);
            l_w[a] = l_w[a] * f + sum;
            m_w[a] = top;
            ps[lane][h] = e;
            if (lane == 0) {
                fs[h] = f;
                m_sh[h] = top;
                l_sh[h] = l_w[a];
            }
        }
        __syncthreads();

        if (dp_ok) {
#pragma unroll
            for (int h = 0; h < kVHeads; ++h) {
                const float f = (hv0 + h < group) ? fs[hv0 + h] : 0.f;
#pragma unroll
                for (int i = 0; i < kVVec; ++i) o[h][i] *= f;
            }
            using VecT = typename LanesVec<kVVec>::Type;
            int j = 0;
            for (; j + 2 <= tn; j += 2) {
                const long long off0 = use_koffs ? koffs[j] : static_cast<long long>(t0 + j) * dims;
                const long long off1 = use_koffs ? koffs[j + 1] : static_cast<long long>(t0 + j + 1) * dims;
                const VecT v0 = *reinterpret_cast<const VecT*>(vp + off0);
                const VecT v1 = *reinterpret_cast<const VecT*>(vp + off1);
                if constexpr (kVVec == 8) {
                    lanes_accum_v8<kKind, kVHeads>(o, &ps[j][hv0], v0);
                    lanes_accum_v8<kKind, kVHeads>(o, &ps[j + 1][hv0], v1);
                } else {
                    lanes_accum_v4<kKind, kVHeads>(o, &ps[j][hv0], v0);
                    lanes_accum_v4<kKind, kVHeads>(o, &ps[j + 1][hv0], v1);
                }
            }
            if (j < tn) {
                const long long off = use_koffs ? koffs[j] : static_cast<long long>(t0 + j) * dims;
                const VecT raw = *reinterpret_cast<const VecT*>(vp + off);
                if constexpr (kVVec == 8) lanes_accum_v8<kKind, kVHeads>(o, &ps[j][hv0], raw);
                else lanes_accum_v4<kKind, kVHeads>(o, &ps[j][hv0], raw);
            }
        }
        __syncthreads();
    }

    if (dp_ok) {
#pragma unroll
        for (int h = 0; h < kVHeads; ++h) {
            if (hv0 + h >= group) continue;
            const long long out = (static_cast<long long>(r) * heads + g * group + hv0 + h) * parts + part;
            *reinterpret_cast<float4*>(parts_o + out * dims + dp) =
                make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            if constexpr (kVVec == 8) {
                *reinterpret_cast<float4*>(parts_o + out * dims + dp + 4) =
                    make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
            }
        }
    }
    if (t < group) {
        const long long out = (static_cast<long long>(r) * heads + g * group + t) * parts + part;
        parts_ms[out * 2] = m_sh[t];
        parts_ms[out * 2 + 1] = l_sh[t];
    }
}

#if defined(__gfx942__)
#define TF_FN_LANES_BOUND64 __launch_bounds__(64)
#else
#define TF_FN_LANES_BOUND64 __launch_bounds__(64, 4)
#endif

extern "C" __global__ void TF_FN_LANES_BOUND64
tf_fn_sparse_lanes6_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                        const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                        int dims, long long cap, float scale, int parts) {
    sparse_lanes<6, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

extern "C" __global__ void TF_FN_LANES_BOUND64
tf_fn_sparse_lanes6_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                         const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                         int dims, long long cap, float scale, int parts) {
    sparse_lanes<6, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

extern "C" __global__ void TF_FN_LANES_BOUND64
tf_fn_sparse_lanes8_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                        const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                        int dims, long long cap, float scale, int parts) {
    sparse_lanes<8, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

extern "C" __global__ void TF_FN_LANES_BOUND64
tf_fn_sparse_lanes8_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                         const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                         int dims, long long cap, float scale, int parts) {
    sparse_lanes<8, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

#undef TF_FN_LANES_BOUND64

extern "C" __global__ void __launch_bounds__(128, 4)
tf_fn_sparse_lanes12_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                         const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                         int dims, long long cap, float scale, int parts) {
    sparse_lanes<12, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                        parts);
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_fn_sparse_lanes12_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                          const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads,
                          int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes<12, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                        parts);
}

// Q8_g32 variant of sparse_lanes: int8_t K/V + f16 scale per 32 dims (halves KV DRAM reads and GTT footprint).
template <int kSparseGroup>
__device__ void sparse_lanes_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v,
                                const uint16_t* vs, const int* ids, long long id_stride, const int* count,
                                const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads, int dims,
                                long long cap, float scale, int parts) {
    constexpr int kWavesTile = kSparseWaves;
    constexpr int kHeads = (kSparseGroup + kWavesTile - 1) / kWavesTile;
    constexpr int kHalf = (kSparseGroup + 1) / 2;
    constexpr int kRowQ8 = kSparseMostDims + 16;
    __shared__ __attribute__((aligned(16))) float qs[kSparseGroup][kSparseMostDims];
    __shared__ __attribute__((aligned(16))) int8_t kv[kSparseTile][kRowQ8];
    __shared__ float kvs[kSparseTile][8];
    __shared__ __attribute__((aligned(16))) float ps[kSparseGroup][kSparseTile];
    __shared__ float tree[kSparseGroup], tops[kSparseGroup], sums[kSparseGroup];
    __shared__ float fs[kSparseGroup], m[kSparseGroup], l[kSparseGroup];
    __shared__ long long keys[kSparseTile];
    const int g = blockIdx.x, r = blockIdx.y, part = blockIdx.z;
    const int group = heads / kv_heads;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int n = count[r];
    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    const int lo = static_cast<int>(static_cast<long long>(part) * n / parts);
    const int hi = static_cast<int>(static_cast<long long>(part + 1) * n / parts);
    const int groups = dims >> 5;
    const long long head_base = static_cast<long long>(g) * cap * dims;
    const long long s_head_base = static_cast<long long>(g) * cap * groups;
    for (int i = t; i < kSparseGroup * dims; i += kSparseWaves * 32) {
        const int h = i / dims, d = i % dims;
        qs[h][d] = h < group ? q[(static_cast<long long>(r) * heads + g * group + h) * dims + d] * scale : 0.f;
    }
    if (t < kSparseGroup) {
        m[t] = -INFINITY;
        l[t] = 0.f;
        fs[t] = 0.f;
    }
    for (int i = t; i < kSparseGroup * kSparseTile; i += kSparseWaves * 32) {
        ps[i / kSparseTile][i % kSparseTile] = 0.f;
    }
    const int h0 = wave * kHeads;
    const int dp = (t & 127) * 2, hv0 = (t >> 7) * kHalf;
    float o[kHalf][2];
#pragma unroll
    for (int h = 0; h < kHalf; ++h) o[h][0] = o[h][1] = 0.f;
    const int chunks = dims / 16;  // 16 int8s per uint4 load
    for (int t0 = lo; t0 < hi; t0 += kSparseTile) {
        const int tn = max(0, min(kSparseTile, hi - t0));
        __syncthreads();
        if (t < kSparseTile && t < tn) keys[t] = listed ? ids[r * id_stride + t0 + t] : (t0 + t);
        __syncthreads();
        for (int i = t; i < kSparseTile * chunks; i += kSparseWaves * 32) {
            const int j = i / chunks, c = i % chunks;
            *reinterpret_cast<uint4*>(&kv[j][c * 16]) =
                j < tn ? *reinterpret_cast<const uint4*>(k + head_base + keys[j] * dims + c * 16)
                       : make_uint4(0, 0, 0, 0);
        }
        if (t < kSparseTile * groups) {
            const int j = t / groups, grp = t % groups;
            kvs[j][grp] = j < tn ? __half2float(__ushort_as_half(ks[s_head_base + keys[j] * groups + grp])) : 0.f;
        }
        __syncthreads();
        float sc[kHeads];
#pragma unroll
        for (int a = 0; a < kHeads; ++a) sc[a] = 0.f;
        const bool live = lane < tn;
        if (tn > 0) {
#pragma unroll 4
            for (int d = 0; d < dims; d += 4) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(&kv[lane][d]);
                const float ksc = kvs[lane][d >> 5];
                const float k0 = static_cast<float>(static_cast<int8_t>(w & 0xff)) * ksc;
                const float k1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xff)) * ksc;
                const float k2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xff)) * ksc;
                const float k3 = static_cast<float>(static_cast<int8_t>(w >> 24)) * ksc;
#pragma unroll
                for (int a = 0; a < kHeads; ++a) {
                    const float4 x = *reinterpret_cast<const float4*>(&qs[min(h0 + a, kSparseGroup - 1)][d]);
                    sc[a] += x.x * k0;
                    sc[a] += x.y * k1;
                    sc[a] += x.z * k2;
                    sc[a] += x.w * k3;
                }
            }
#pragma unroll
            for (int a = 0; a < kHeads; ++a) {
                float top = live ? sc[a] : -INFINITY;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor(top, mask, 32));
                if (lane == 0 && h0 + a < group) tree[h0 + a] = top;
            }
        }
        __syncthreads();
        for (int i = t; i < kSparseTile * chunks; i += kSparseWaves * 32) {
            const int j = i / chunks, c = i % chunks;
            if (j < tn)
                *reinterpret_cast<uint4*>(&kv[j][c * 16]) =
                    *reinterpret_cast<const uint4*>(v + head_base + keys[j] * dims + c * 16);
        }
        if (t < kSparseTile * groups) {
            const int j = t / groups, grp = t % groups;
            if (j < tn) kvs[j][grp] = __half2float(__ushort_as_half(vs[s_head_base + keys[j] * groups + grp]));
        }
        if (tn > 0) {
#pragma unroll
            for (int a = 0; a < kHeads; ++a) {
                const int h = h0 + a;
                if (h >= group) continue;
                const float top = fmaxf(tree[h], m[h]);
                const float e = live ? expf(sc[a] - top) : 0.f;
                float sum = e;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
                ps[h][lane] = e;
                if (lane == 0) {
                    tops[h] = top;
                    sums[h] = sum;
                }
            }
        }
        __syncthreads();
        if (t < group && tn > 0) {
            const float top = tops[t];
            const float f = expf(m[t] - top);
            fs[t] = f;
            l[t] = l[t] * f + sums[t];
            m[t] = top;
        }
        __syncthreads();
        if (dp < dims && tn > 0) {
#pragma unroll
            for (int h = 0; h < kHalf; ++h) {
                const float f = fs[hv0 + h];
                o[h][0] *= f;
                o[h][1] *= f;
            }
            const int grp = dp >> 5;
            for (int j = 0; j < tn; ++j) {
                const float vsc = kvs[j][grp];
                const float v0 = static_cast<float>(kv[j][dp]) * vsc;
                const float v1 = static_cast<float>(kv[j][dp + 1]) * vsc;
#pragma unroll
                for (int h = 0; h < kHalf; ++h) {
                    const float p = ps[hv0 + h][j];
                    o[h][0] += p * v0;
                    o[h][1] += p * v1;
                }
            }
        }
    }
    __syncthreads();
    for (int h = 0; h < kHalf; ++h) {
        if (hv0 + h >= group || dp >= dims) continue;
        const long long out = (static_cast<long long>(r) * heads + g * group + hv0 + h) * parts + part;
        parts_o[out * dims + dp] = o[h][0];
        parts_o[out * dims + dp + 1] = o[h][1];
    }
    if (t < group) {
        const long long out = (static_cast<long long>(r) * heads + g * group + t) * parts + part;
        parts_ms[out * 2] = m[t];
        parts_ms[out * 2 + 1] = l[t];
    }
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes6_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v, const uint16_t* vs,
                       const int* ids, long long id_stride, const int* count, const int* sparse, float* parts_o,
                       float* parts_ms, int heads, int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes_q8<6>(q, k, ks, v, vs, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap,
                       scale, parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes8_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v, const uint16_t* vs,
                       const int* ids, long long id_stride, const int* count, const int* sparse, float* parts_o,
                       float* parts_ms, int heads, int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes_q8<8>(q, k, ks, v, vs, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap,
                       scale, parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes12_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v, const uint16_t* vs,
                        const int* ids, long long id_stride, const int* count, const int* sparse, float* parts_o,
                        float* parts_ms, int heads, int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes_q8<12>(q, k, ks, v, vs, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap,
                        scale, parts);
}

// SiOQ v0.8: 4-head x 2-dim-half Shared-KV Tiled Wave32 BF16 WMMA FlashAttention (dims=256, group=8).
// BQ=16, BKV=16, 256 threads (8 Wave32s), 48 KiB LDS (1 CTA/CU = 8 waves/CU), HALVES K/V DRAM reads vs 2-head!
template <bool IS_Q8>
__device__ void sparse_flash_wmma_body(const float* __restrict__ q, const void* __restrict__ k_raw,
                                       const uint16_t* __restrict__ ks, const void* __restrict__ v_raw,
                                       const uint16_t* __restrict__ vs, float* __restrict__ out, int rows,
                                       int start_pos, int heads, int kv_heads, long long cap, float scale) {
#if TF_DEVICE_WMMA_GFX11
    typedef __bf16 bf16x16_t __attribute__((ext_vector_type(16)));
    typedef float f32x8_t __attribute__((ext_vector_type(8)));
    const int q_base = static_cast<int>(blockIdx.x) * 16;
    if (q_base >= rows) return;
    const int group = heads / kv_heads;
    const int quads = (group + 3) >> 2;
    const int kv = static_cast<int>(blockIdx.y) / quads;
    const int quad = static_cast<int>(blockIdx.y) % quads;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int wave_h = wave >> 1;  // 0..3 (4 heads share each K/V tile!)
    const int wave_d = wave & 1;   // 0 (dims 0..127) or 1 (dims 128..255)
    const int h_loc = quad * 4 + wave_h;
    const int head = kv * group + h_loc;
    const int q_cnt = min(16, rows - q_base);
    const int hi_tile = start_pos + q_base + q_cnt;
    const long long head_base = static_cast<long long>(kv) * cap * 256;
    const long long s_head_base = static_cast<long long>(kv) * cap * 8;

    __shared__ __attribute__((aligned(16))) __bf16 smQ[4][16][256];
    __shared__ union {
        __attribute__((aligned(16))) __bf16 smK[16][256];
        __attribute__((aligned(16))) __bf16 smV_T[256][20];
    } smKV;
    __shared__ float smS[4][16][16];
    __shared__ __attribute__((aligned(16))) __bf16 smP[4][16][16];
    __shared__ float smRsc[4][16];
    __shared__ float smMass[4][16];

    auto f2b = [](float x) -> __bf16 {
        uint16_t u = float_to_bf16(x);
        return __builtin_bit_cast(__bf16, u);
    };

    for (int r = 0; r < 16; ++r) {
        if (r < q_cnt && h_loc < group) {
            const float4 qv = *reinterpret_cast<const float4*>(
                q + (static_cast<long long>(q_base + r) * heads + head) * 256 + wave_d * 128 + lane * 4);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 0] = f2b(qv.x * scale);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 1] = f2b(qv.y * scale);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 2] = f2b(qv.z * scale);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 3] = f2b(qv.w * scale);
        } else {
            const __bf16 z = f2b(0.f);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 0] = z;
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 1] = z;
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 2] = z;
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 3] = z;
        }
    }

    float top[8], mass[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        top[i] = -INFINITY;
        mass[i] = 0.f;
    }
    f32x8_t o_acc[8];
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) o_acc[dn] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    // 256 threads cooperatively load 16 rows x 256 elems = 16 elems/thread (2x faster than 128 threads!)
    const int kr = tid >> 4;         // 0..15
    const int kc = (tid & 15) << 4;  // 0, 16, .., 240
    const int grp = kc >> 5;         // 0..7 (exact 32-elem Q8_g32 group!)
    const uint16_t* k16 = static_cast<const uint16_t*>(k_raw);
    const uint16_t* v16 = static_cast<const uint16_t*>(v_raw);
    const int8_t* kq8 = static_cast<const int8_t*>(k_raw);
    const int8_t* vq8 = static_cast<const int8_t*>(v_raw);

    for (int k0 = 0; k0 < hi_tile; k0 += 16) {
        const int cnt = min(16, hi_tile - k0);
        if (kr < cnt) {
            const long long at = head_base + static_cast<long long>(k0 + kr) * 256 + kc;
            if constexpr (!IS_Q8) {
                const uint4* src = reinterpret_cast<const uint4*>(k16 + at);
                uint4* dst = reinterpret_cast<uint4*>(&smKV.smK[kr][kc]);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                const float ksc = __half2float(__ushort_as_half(ks[s_head_base + static_cast<long long>(k0 + kr) * 8 + grp]));
                const uint4 r4 = *reinterpret_cast<const uint4*>(kq8 + at);
                const uint32_t ws[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    const uint32_t kp = ws[wj];
                    const int c0 = kc + wj * 4;
                    smKV.smK[kr][c0 + 0] = f2b(static_cast<float>(static_cast<int8_t>(kp & 0xff)) * ksc);
                    smKV.smK[kr][c0 + 1] = f2b(static_cast<float>(static_cast<int8_t>((kp >> 8) & 0xff)) * ksc);
                    smKV.smK[kr][c0 + 2] = f2b(static_cast<float>(static_cast<int8_t>((kp >> 16) & 0xff)) * ksc);
                    smKV.smK[kr][c0 + 3] = f2b(static_cast<float>(static_cast<int8_t>(kp >> 24)) * ksc);
                }
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&smKV.smK[kr][kc]);
            dst[0] = make_uint4(0, 0, 0, 0);
            dst[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        f32x8_t s_frag = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kd = 0; kd < 128; kd += 16) {
            const bf16x16_t qf = *reinterpret_cast<const bf16x16_t*>(&smQ[wave_h][lane16][wave_d * 128 + kd]);
            const bf16x16_t kf = *reinterpret_cast<const bf16x16_t*>(&smKV.smK[lane16][wave_d * 128 + kd]);
            s_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf, kf, s_frag);
        }
        if (wave_d == 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) smS[wave_h][2 * i + half_w][lane16] = s_frag[i];
        }
        __syncthreads();

        if (wave_d == 0) {
            const int pos_k = k0 + lane16;
            const bool k_in = lane16 < cnt;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = 2 * i + half_w;
                const int pos_q = start_pos + q_base + r_loc;
                const bool valid = k_in && (r_loc < q_cnt) && (pos_k <= pos_q);
                const float sc = valid ? (s_frag[i] + smS[wave_h][r_loc][lane16]) : -INFINITY;
                float rmax = sc;
                rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
                float new_top = fmaxf(top[i], rmax);
                float rsc = (top[i] == -INFINITY || rmax == -INFINITY) ? (top[i] == -INFINITY ? 0.f : 1.f)
                                                                       : expf(top[i] - new_top);
                float w = (valid && new_top > -INFINITY) ? expf(sc - new_top) : 0.f;
                float wsum = w;
                wsum += __shfl_xor(wsum, 8, 32);
                wsum += __shfl_xor(wsum, 4, 32);
                wsum += __shfl_xor(wsum, 2, 32);
                wsum += __shfl_xor(wsum, 1, 32);
                mass[i] = mass[i] * rsc + wsum;
                top[i] = new_top;
                smP[wave_h][r_loc][lane16] = f2b(w);
                if (lane16 == 0) {
                    smRsc[wave_h][r_loc] = rsc;
                    smMass[wave_h][r_loc] = mass[i];
                }
            }
        }
        if (kr < cnt) {
            const long long at = head_base + static_cast<long long>(k0 + kr) * 256 + kc;
            if constexpr (!IS_Q8) {
                const uint4* vsrc = reinterpret_cast<const uint4*>(v16 + at);
#pragma unroll
                for (int q4 = 0; q4 < 2; ++q4) {
                    const uint4 u = vsrc[q4];
                    const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int wj = 0; wj < 4; ++wj) {
                        const int c0 = kc + q4 * 8 + wj * 2;
                        smKV.smV_T[c0 + 0][kr] = __builtin_bit_cast(__bf16, static_cast<uint16_t>(ws[wj] & 0xffffu));
                        smKV.smV_T[c0 + 1][kr] = __builtin_bit_cast(__bf16, static_cast<uint16_t>(ws[wj] >> 16));
                    }
                }
            } else {
                const float vsc = __half2float(__ushort_as_half(vs[s_head_base + static_cast<long long>(k0 + kr) * 8 + grp]));
                const uint4 r4 = *reinterpret_cast<const uint4*>(vq8 + at);
                const uint32_t ws[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    const uint32_t vp = ws[wj];
                    const int c0 = kc + wj * 4;
                    smKV.smV_T[c0 + 0][kr] = f2b(static_cast<float>(static_cast<int8_t>(vp & 0xff)) * vsc);
                    smKV.smV_T[c0 + 1][kr] = f2b(static_cast<float>(static_cast<int8_t>((vp >> 8) & 0xff)) * vsc);
                    smKV.smV_T[c0 + 2][kr] = f2b(static_cast<float>(static_cast<int8_t>((vp >> 16) & 0xff)) * vsc);
                    smKV.smV_T[c0 + 3][kr] = f2b(static_cast<float>(static_cast<int8_t>(vp >> 24)) * vsc);
                }
            }
        } else {
            const __bf16 z = f2b(0.f);
#pragma unroll
            for (int j = 0; j < 16; ++j) smKV.smV_T[kc + j][kr] = z;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rsc = smRsc[wave_h][2 * i + half_w];
#pragma unroll
            for (int dn = 0; dn < 8; ++dn) o_acc[dn][i] *= rsc;
        }
        const bf16x16_t pf = *reinterpret_cast<const bf16x16_t*>(&smP[wave_h][lane16][0]);
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            const bf16x16_t vf = *reinterpret_cast<const bf16x16_t*>(&smKV.smV_T[wave_d * 128 + dn * 16 + lane16][0]);
            o_acc[dn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, vf, o_acc[dn]);
        }
        __syncthreads();
    }

    if (h_loc >= group) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r_loc = 2 * i + half_w;
        if (r_loc >= q_cnt) continue;
        const float lv = smMass[wave_h][r_loc];
        const float inv_m = lv > 0.f ? (1.f / lv) : 0.f;
        float* dst = out + (static_cast<long long>(q_base + r_loc) * heads + head) * 256 + wave_d * 128;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) dst[dn * 16 + lane16] = o_acc[dn][i] * inv_m;
    }
#else
    (void)q; (void)k_raw; (void)ks; (void)v_raw; (void)vs; (void)out;
    (void)rows; (void)start_pos; (void)heads; (void)kv_heads; (void)cap; (void)scale;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_sparse_flash_wmma_bf16(const float* q, const void* k, const void* v, float* out, int rows, int start_pos,
                             int heads, int kv_heads, long long cap, float scale) {
    sparse_flash_wmma_body<false>(q, k, nullptr, v, nullptr, out, rows, start_pos, heads, kv_heads, cap, scale);
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_sparse_flash_wmma_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v, const uint16_t* vs,
                           float* out, int rows, int start_pos, int heads, int kv_heads, long long cap, float scale) {
    sparse_flash_wmma_body<true>(q, k, ks, v, vs, out, rows, start_pos, heads, kv_heads, cap, scale);
}

}  // namespace
