// SiOQ v0.9.8 HIP (AMD RDNA3.5 / gfx1151 Wave32) unmangled Driver/Module entry points.
// Reuses commit 0735894066's vectorized double-buffered LDS HI6_LUT64 prefill (36.5 TOPS,
// 0-ULP, 0 B scratch) plus HSQ4_GAUSS_G16 (tier=18, scale_mode=8) decode/prefill.
//
// NOTE: Local macOS build host has no `hipcc`; compile/verify live on gfx1151 with
// `TF_HIP_RESOURCE_REPORT=1` / `hipcc --genco --offload-arch=gfx1151 -O2 -ffp-contract=off`.

#include "sioq_hi6_lut64.hpp"

extern "C" __global__ void __launch_bounds__(64) tf_hip_sioq_hi6_lut64_decode_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_sioq_v098::d_tf_sioq_hi6_lut64_decode<1>(
        act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_hip_sioq_hi6_lut64_decode_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_sioq_v098::d_tf_sioq_hi6_lut64_decode_4l<4>(
        act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256) tf_hip_sioq_hi6_lut64_decode_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_sioq_v098::d_tf_sioq_hi6_lut64_decode_4l<8>(
        act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hi6_lut64_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_sioq_v098::d_tf_sioq_hi6_lut64_prefill(
        act_i8, act_scales_blk128, codes, hi_scales_packed, out_C, M, N, K);
}

namespace tf_hip_hsq4_g16 {

__device__ static constexpr int8_t k_hsq4_g16_tab[256] = {
    /* mg= 1 */   -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
    /* mg= 2 */  -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
    /* mg= 3 */  -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
    /* mg= 4 */  -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
    /* mg= 5 */  -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
    /* mg= 6 */  -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
    /* mg= 7 */  -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
    /* mg= 8 */  -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
    /* mg= 9 */  -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
    /* mg=10 */  -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
    /* mg=11 */  -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
    /* mg=12 */  -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
    /* mg=13 */ -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
    /* mg=14 */ -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
    /* mg=15 */ -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
    /* mg=16 */ -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

__device__ __forceinline__ uint32_t unpack4(const uint8_t* sm_tab, uint32_t base16, uint32_t u16) {
    return ((uint32_t)sm_tab[base16 | ((u16 >> 0u) & 0x0Fu)])
         | ((uint32_t)sm_tab[base16 | ((u16 >> 4u) & 0x0Fu)] << 8u)
         | ((uint32_t)sm_tab[base16 | ((u16 >> 8u) & 0x0Fu)] << 16u)
         | ((uint32_t)sm_tab[base16 | ((u16 >> 12u) & 0x0Fu)] << 24u);
}

template <int MAX_M>
__device__ __forceinline__ void decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    __shared__ uint8_t sm_tab[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 256u; i += 128u) {
        sm_tab[i] = static_cast<uint8_t>(k_hsq4_g16_tab[i]);
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    const bool valid_n = (n < N);
    const uint32_t n_safe = valid_n ? n : 0u;

    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_bytes = hsq_scales + static_cast<size_t>(N) * 2u;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);
    const uint8_t* row_codes = hsq_codes + static_cast<size_t>(n_safe) * code_stride;
    const uint8_t* row_subs = sub_bytes + static_cast<size_t>(n_safe) * sub_stride;

    int32_t iacc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) iacc[m] = 0;

    const uint32_t q_off = lane << 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
        const uint32_t k_idx = k0 + q_off;
        if (k_idx < K && valid_n) {
            const uint2 c8 = *reinterpret_cast<const uint2*>(row_codes + (k_idx >> 1u));
            const uint8_t sb = row_subs[k_idx >> 5u];
            const uint32_t base16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
            const uint32_t w0 = unpack4(sm_tab, base16, c8.x & 0xFFFFu);
            const uint32_t w1 = unpack4(sm_tab, base16, c8.x >> 16u);
            const uint32_t w2 = unpack4(sm_tab, base16, c8.y & 0xFFFFu);
            const uint32_t w3 = unpack4(sm_tab, base16, c8.y >> 16u);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint4 a16 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + k_idx);
                    int32_t d = iacc[m];
                    d = tf_hip_sioq_v098::d_sdot4(a16.x, w0, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.y, w1, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.z, w2, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.w, w3, d);
                    iacc[m] = d;
                }
            }
        }
    }

    const float ws = valid_n ? tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(super_f16[n_safe]) : 0.0f;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        int32_t s = iacc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0u && valid_n && (MAX_M == 1 || static_cast<uint32_t>(m) < M)) {
            out_C[static_cast<size_t>(m) * N + n] = (static_cast<float>(s) * act_scale[m]) * ws;
        }
    }
}

} // namespace tf_hip_hsq4_g16

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hsq4_g16::decode_impl<1>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hsq4_g16::decode_impl<4>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hsq4_g16::decode_impl<8>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

// Per-128-K activation scale variant (act_mode = I8_BLK128, e.g. Muse-Glimmer mlp.down_proj).
namespace tf_hip_hsq4_g16 {

template <int MAX_M>
__device__ __forceinline__ void decode_blk128_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    __shared__ uint8_t sm_tab[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 256u; i += 128u) {
        sm_tab[i] = static_cast<uint8_t>(k_hsq4_g16_tab[i]);
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 3u;   // 0..3 -> 4 blocks of 128 per 512 K
    const uint32_t l8 = lane & 7u;     // 8 lanes x 16 elem = 128 elem
    const uint32_t n = blockIdx.x * 4u + wave;
    const bool valid_n = (n < N);
    const uint32_t n_safe = valid_n ? n : 0u;

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_bytes = hsq_scales + static_cast<size_t>(N) * 2u;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);
    const uint8_t* row_codes = hsq_codes + static_cast<size_t>(n_safe) * code_stride;
    const uint8_t* row_subs = sub_bytes + static_cast<size_t>(n_safe) * sub_stride;
    const float ws = valid_n ? tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(super_f16[n_safe]) : 0.0f;

    float facc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) facc[m] = 0.0f;

    const uint32_t q_off = lane << 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += 512u) {
        const uint32_t k_idx = k0 + q_off;
        const uint32_t kb = k_idx >> 7u;
        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        if (k_idx < K && valid_n) {
            const uint2 c8 = *reinterpret_cast<const uint2*>(row_codes + (k_idx >> 1u));
            const uint8_t sb = row_subs[k_idx >> 5u];
            const uint32_t base16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
            w0 = unpack4(sm_tab, base16, c8.x & 0xFFFFu);
            w1 = unpack4(sm_tab, base16, c8.x >> 16u);
            w2 = unpack4(sm_tab, base16, c8.y & 0xFFFFu);
            w3 = unpack4(sm_tab, base16, c8.y >> 16u);
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                int32_t d = 0;
                if (k_idx < K && valid_n) {
                    const uint4 a16 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + k_idx);
                    d = tf_hip_sioq_v098::d_sdot4(a16.x, w0, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.y, w1, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.z, w2, d);
                    d = tf_hip_sioq_v098::d_sdot4(a16.w, w3, d);
                }
                d += __shfl_xor(d, 4, 32);
                d += __shfl_xor(d, 2, 32);
                d += __shfl_xor(d, 1, 32);
                if (l8 == 0u && k_idx < K && valid_n) {
                    const float as = act_scales_blk128[static_cast<size_t>(m) * nb + kb];
                    facc[m] += static_cast<float>(d) * as;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
            float v = (l8 == 0u) ? facc[m] : 0.0f;
            v += __shfl_xor(v, 16, 32);
            v += __shfl_xor(v, 8, 32);
            if (lane == 0u && valid_n) {
                out_C[static_cast<size_t>(m) * N + n] = v * ws;
            }
        }
    }
    (void)grp;
}

} // namespace tf_hip_hsq4_g16

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_blk128_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hsq4_g16::decode_blk128_impl<1>(act_i8, act_scales_blk128, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_blk128_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hsq4_g16::decode_blk128_impl<4>(act_i8, act_scales_blk128, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_decode_blk128_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hsq4_g16::decode_blk128_impl<8>(act_i8, act_scales_blk128, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hsq4_g16_prefill_blk128(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ hsq4_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;
    constexpr int BM = 128, BN = 128, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min(static_cast<uint32_t>(GM), grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 32u;
    const uint32_t wave_n = (wave_id & 1u) * 64u;

    __shared__ uint8_t sm_tab[256];
    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    __shared__ float smAs[BM];
    sm_tab[tid] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[tid]);

    i32x8 iacc[2][4];
    float facc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
        }

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq4_scales);
    const uint8_t* sub_u4 = hsq4_scales + static_cast<size_t>(N) * 2u;
    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_stages = K >> 6u;

    __syncthreads();
    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        if (bn + w_row < N) {
            const uint32_t b0 = static_cast<uint32_t>(gsb & 0x0Fu) << 4u;
            const uint32_t b1 = static_cast<uint32_t>(gsb >> 4u) << 4u;
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y >> 16u));
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w >> 16u));
        } else {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (bm + r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smA[0][r64 + 64u][c16]) = (bm + r64 + 64u < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 gpk0 = (bn + w_row < N) ? *reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(bn + w_row) * (K >> 1u) + w_half * 16u) : make_uint4(0, 0, 0, 0);
        uint8_t gsb0 = (bn + w_row < N) ? sub_u4[static_cast<size_t>(bn + w_row) * (K >> 5u) + w_half] : 0u;
        store_w(0u, gpk0, gsb0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
        uint8_t gsb = 0u;
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M) ga0 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                gpk = *reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(bn + w_row) * (K >> 1u) + (kn >> 1u) + w_half * 16u);
                gsb = sub_u4[static_cast<size_t>(bn + w_row) * (K >> 5u) + (kn >> 5u) + w_half];
            }
        }
        if ((s & 1u) == 0u) {
            const uint32_t kb = s >> 1u;
            if (tid < 128u) {
                const uint32_t r = bm + tid;
                smAs[tid] = (r < M) ? act_scales_blk128[static_cast<size_t>(r) * nb + kb] : 0.0f;
            }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + mi * 16u + lane16][k_sub]);
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        if ((s & 1u) == 1u) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float as = smAs[wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w];
                    facc[mi][0][i] += static_cast<float>(iacc[mi][0][i]) * as;
                    facc[mi][1][i] += static_cast<float>(iacc[mi][1][i]) * as;
                    facc[mi][2][i] += static_cast<float>(iacc[mi][2][i]) * as;
                    facc[mi][3][i] += static_cast<float>(iacc[mi][3][i]) * as;
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        if (s + 1u < n_stages) {
            *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga0;
            *reinterpret_cast<uint4*>(&smA[nxt][r64 + 64u][c16]) = ga1;
            store_w(nxt, gpk, gsb);
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_hi6_lut64_f16_to_f32(super_f16[col]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) {
                    out_C[static_cast<size_t>(row) * N + col] = facc[mi][ni][i] * w_sc;
                }
            }
    }
}

// =========================================================================
// Cast & Concat Helpers (BF16 <-> F32, PLE key+value col concat)
// =========================================================================

namespace tf_hip_sioq_util {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
        return static_cast<uint16_t>(u >> 16u);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

__device__ __forceinline__ void fwht128_wave32_4x(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }
#pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        const float p0 = __shfl_xor(v0, m, 32);
        const float p1 = __shfl_xor(v1, m, 32);
        const float p2 = __shfl_xor(v2, m, 32);
        const float p3 = __shfl_xor(v3, m, 32);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
}

__device__ __forceinline__ uint32_t hi6_unif_unpack4(uint32_t lo16, uint32_t h8) {
    const uint32_t b0 = lo16 & 0xFFu, b1 = (lo16 >> 8u) & 0xFFu;
    const uint32_t u0 = (b0 & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = (b0 >> 4u)   | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = (b1 & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = (b1 >> 4u)   | (((h8 >> 6u) & 3u) << 4u);
    const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
    return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

__device__ __forceinline__ void load_4f(const void* x_in, uint32_t in_kind, size_t off,
                                        float& v0, float& v1, float& v2, float& v3) {
    if (in_kind == 2u) {
        const uint2 bv = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x_in) + off);
        v0 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
        v1 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16u));
        v2 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
        v3 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16u));
    } else {
        const float4 fv = *reinterpret_cast<const float4*>(static_cast<const float*>(x_in) + off);
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    }
}

__device__ __forceinline__ float silu_f32(float g) {
    return g / (1.0f + expf(-g));
}

} // namespace tf_hip_sioq_util

extern "C" __global__ void __launch_bounds__(256) tf_hip_sioq_f32_to_bf16(
    const float* __restrict__ in_f32,
    uint16_t* __restrict__ out_bf16,
    uint64_t count) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out_bf16[idx] = tf_hip_sioq_util::f32_to_bf16_bits(in_f32[idx]);
}

extern "C" __global__ void __launch_bounds__(256) tf_hip_sioq_concat_cols_bf16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    uint32_t rows,
    uint32_t cols_a,
    uint32_t cols_b) {
    const uint32_t cols_out = cols_a + cols_b;
    const uint64_t total = static_cast<uint64_t>(rows) * cols_out;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t r = static_cast<uint32_t>(idx / cols_out);
    const uint32_t c = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * cols_out);
    out[idx] = (c < cols_a)
        ? a[static_cast<size_t>(r) * cols_a + c]
        : b[static_cast<size_t>(r) * cols_b + (c - cols_a)];
}

// =========================================================================
// Signed FWHT-128 + INT8 Quantization (per-blk128 for HI6, per-row for HSQ4)
// in_kind: 0 = f32, 2 = bf16. rot_signs may be null (identity / no rotation).
// =========================================================================

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_fwht128_quant_i8_blk128(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_blk128,
    uint32_t M,
    uint32_t K,
    uint32_t in_kind) {
    #pragma clang fp contract(off)
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nb = K >> 7u;
    const float inv_sqrt128 = 0.088388347648318443f;

    const size_t row_off = static_cast<size_t>(row) * K;
    int8_t* q_row = act_i8 + row_off;
    float* s_row = act_scales_blk128 + static_cast<size_t>(row) * nb;

    for (uint32_t kb = wave_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float v0, v1, v2, v3;
        tf_hip_sioq_util::load_4f(x_in, in_kind, row_off + off, v0, v1, v2, v3);
        if (rot_signs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v0 *= rs.x; v1 *= rs.y; v2 *= rs.z; v3 *= rs.w;
            tf_hip_sioq_util::fwht128_wave32_4x(v0, v1, v2, v3, lane);
            v0 *= inv_sqrt128; v1 *= inv_sqrt128; v2 *= inv_sqrt128; v3 *= inv_sqrt128;
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        if (lane == 0u) s_row[kb] = sc;
        const int32_t q0 = max(-127, min(127, static_cast<int32_t>(rintf(v0 * inv_sc))));
        const int32_t q1 = max(-127, min(127, static_cast<int32_t>(rintf(v1 * inv_sc))));
        const int32_t q2 = max(-127, min(127, static_cast<int32_t>(rintf(v2 * inv_sc))));
        const int32_t q3 = max(-127, min(127, static_cast<int32_t>(rintf(v3 * inv_sc))));
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            static_cast<int8_t>(q0), static_cast<int8_t>(q1),
            static_cast<int8_t>(q2), static_cast<int8_t>(q3));
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_fwht128_quant_i8_row(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale_row,
    uint32_t M,
    uint32_t K,
    uint32_t in_kind) {
    #pragma clang fp contract(off)
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nb = K >> 7u;
    const float inv_sqrt128 = 0.088388347648318443f;
    const size_t row_off = static_cast<size_t>(row) * K;
    int8_t* q_row = act_i8 + row_off;

    // Pass 1: find row max (for small K <= 2048 keep rotated values in LDS? K<=2048 -> 8KB!)
    __shared__ float sm_max[4];
    float lmax = 0.0f;
    // Fast LDS cache when K <= 4096 (16 KiB) to avoid running FWHT twice!
    __shared__ float sm_rot[4096];
    const bool use_cache = (K <= 4096u);

    for (uint32_t kb = wave_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float v0, v1, v2, v3;
        tf_hip_sioq_util::load_4f(x_in, in_kind, row_off + off, v0, v1, v2, v3);
        if (rot_signs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v0 *= rs.x; v1 *= rs.y; v2 *= rs.z; v3 *= rs.w;
            tf_hip_sioq_util::fwht128_wave32_4x(v0, v1, v2, v3, lane);
            v0 *= inv_sqrt128; v1 *= inv_sqrt128; v2 *= inv_sqrt128; v3 *= inv_sqrt128;
        }
        if (use_cache) {
            *reinterpret_cast<float4*>(sm_rot + off) = make_float4(v0, v1, v2, v3);
        }
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    lmax = fmaxf(lmax, __shfl_xor(lmax, 16, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
    if (lane == 0u) sm_max[wave_id] = lmax;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (tid == 0u) act_scale_row[row] = sc;

    for (uint32_t kb = wave_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float v0, v1, v2, v3;
        if (use_cache) {
            const float4 cv = *reinterpret_cast<const float4*>(sm_rot + off);
            v0 = cv.x; v1 = cv.y; v2 = cv.z; v3 = cv.w;
        } else {
            tf_hip_sioq_util::load_4f(x_in, in_kind, row_off + off, v0, v1, v2, v3);
            if (rot_signs) {
                const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
                v0 *= rs.x; v1 *= rs.y; v2 *= rs.z; v3 *= rs.w;
                tf_hip_sioq_util::fwht128_wave32_4x(v0, v1, v2, v3, lane);
                v0 *= inv_sqrt128; v1 *= inv_sqrt128; v2 *= inv_sqrt128; v3 *= inv_sqrt128;
            }
        }
        const int32_t q0 = max(-127, min(127, static_cast<int32_t>(rintf(v0 * inv_sc))));
        const int32_t q1 = max(-127, min(127, static_cast<int32_t>(rintf(v1 * inv_sc))));
        const int32_t q2 = max(-127, min(127, static_cast<int32_t>(rintf(v2 * inv_sc))));
        const int32_t q3 = max(-127, min(127, static_cast<int32_t>(rintf(v3 * inv_sc))));
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            static_cast<int8_t>(q0), static_cast<int8_t>(q1),
            static_cast<int8_t>(q2), static_cast<int8_t>(q3));
    }
}

// =========================================================================
// HI6 Uniform G128 (tier=23, scale_mode=12): Decode M=1/4/8 & Prefill WMMA
// Exact 0-ULP per-blk128 accumulation using act_scales_blk128.
// =========================================================================

namespace tf_hip_hi6_unif {

using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
using tf_hip_sioq_v098::d_hi6_lut64_half16_sum;
using tf_hip_sioq_v098::d_sdot4;
using tf_hip_sioq_v098::i32x4;
using tf_hip_sioq_v098::i32x8;
using tf_hip_sioq_util::hi6_unif_unpack4;

template <int MT>
__device__ __forceinline__ void decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave_id;
    if (n >= N) return;
    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = static_cast<size_t>(K >> 1u);
    const size_t row_stride = lo_bytes + static_cast<size_t>(K >> 2u);
    const uint8_t* rp = codes + static_cast<size_t>(n) * row_stride;
    const uint16_t* sr = scales_f16 + static_cast<size_t>(n) * nb;

    float facc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) facc[m] = 0.0f;

    for (uint32_t kb = 0u; kb < nb; ++kb) {
        const uint32_t kk = (kb << 7u) + (lane << 2u);
        const uint16_t lo16 = *reinterpret_cast<const uint16_t*>(rp + (kk >> 1u));
        const uint8_t h8 = rp[lo_bytes + (kk >> 2u)];
        const uint32_t w4 = hi6_unif_unpack4(lo16, h8);
        const float ws = d_hi6_lut64_f16_to_f32(sr[kb]);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (MT == 1 || static_cast<uint32_t>(m) < M) {
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(act_i8 + static_cast<size_t>(m) * K + kk);
                int32_t d = d_sdot4(a4, w4, 0);
                d += __shfl_xor(d, 16, 32);
                d += __shfl_xor(d, 8, 32);
                d += __shfl_xor(d, 4, 32);
                d += __shfl_xor(d, 2, 32);
                d += __shfl_xor(d, 1, 32);
                if (lane == 0u) {
                    const float as = act_scales_blk128[static_cast<size_t>(m) * nb + kb];
                    facc[m] = facc[m] + ((static_cast<float>(d) * as) * ws);
                }
            }
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (MT == 1 || static_cast<uint32_t>(m) < M) {
                out_C[static_cast<size_t>(m) * N + n] = facc[m];
            }
        }
    }
}

} // namespace tf_hip_hi6_unif

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hi6_unif_decode_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hi6_unif::decode_impl<1>(act_i8, act_scales_blk128, codes, scales_f16, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hi6_unif_decode_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hi6_unif::decode_impl<4>(act_i8, act_scales_blk128, codes, scales_f16, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hi6_unif_decode_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_hip_hi6_unif::decode_impl<8>(act_i8, act_scales_blk128, codes, scales_f16, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hi6_unif_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;
    using tf_hip_sioq_util::hi6_unif_unpack4;

    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min(static_cast<uint32_t>(GM), grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 32u;
    const uint32_t wave_n = (wave_id & 1u) * 64u;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;
    const size_t lo_bytes = static_cast<size_t>(K >> 1u);
    const size_t row_stride = lo_bytes + static_cast<size_t>(K >> 2u);

    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    __shared__ float smAs[BM];
    __shared__ float smWs[BN];

    i32x8 iacc[2][4];
    float facc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
        }

    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;

    auto store_w = [&](uint32_t st, uint4 lo16, uint2 hi8) {
        if (bn + w_row < N) {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(
                hi6_unif_unpack4(lo16.x & 0xFFFFu, (hi8.x >>  0u) & 0xFFu),
                hi6_unif_unpack4(lo16.x >> 16u,    (hi8.x >>  8u) & 0xFFu),
                hi6_unif_unpack4(lo16.y & 0xFFFFu, (hi8.x >> 16u) & 0xFFu),
                hi6_unif_unpack4(lo16.y >> 16u,    (hi8.x >> 24u) & 0xFFu));
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(
                hi6_unif_unpack4(lo16.z & 0xFFFFu, (hi8.y >>  0u) & 0xFFu),
                hi6_unif_unpack4(lo16.z >> 16u,    (hi8.y >>  8u) & 0xFFu),
                hi6_unif_unpack4(lo16.w & 0xFFFFu, (hi8.y >> 16u) & 0xFFu),
                hi6_unif_unpack4(lo16.w >> 16u,    (hi8.y >> 24u) & 0xFFu));
        } else {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (bm + r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smA[0][r64 + 64u][c16]) = (bm + r64 + 64u < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 lo0 = make_uint4(0, 0, 0, 0);
        uint2 hi0 = make_uint2(0, 0);
        if (bn + w_row < N) {
            const uint8_t* rp = codes + static_cast<size_t>(bn + w_row) * row_stride;
            lo0 = *reinterpret_cast<const uint4*>(rp + w_half * 16u);
            hi0 = *reinterpret_cast<const uint2*>(rp + lo_bytes + w_half * 8u);
        }
        store_w(0u, lo0, hi0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), glo = make_uint4(0, 0, 0, 0);
        uint2 ghi = make_uint2(0, 0);
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M) ga0 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                const uint8_t* rp = codes + static_cast<size_t>(bn + w_row) * row_stride;
                glo = *reinterpret_cast<const uint4*>(rp + (kn >> 1u) + w_half * 16u);
                ghi = *reinterpret_cast<const uint2*>(rp + lo_bytes + (kn >> 2u) + w_half * 8u);
            }
        }
        if ((s & 1u) == 0u) {
            const uint32_t kb = s >> 1u;
            if (tid < 128u) {
                const uint32_t r = bm + tid;
                smAs[tid] = (r < M) ? act_scales_blk128[static_cast<size_t>(r) * nb + kb] : 0.0f;
            } else {
                const uint32_t c = bn + (tid - 128u);
                smWs[tid - 128u] = (c < N) ? d_hi6_lut64_f16_to_f32(scales_f16[static_cast<size_t>(c) * nb + kb]) : 0.0f;
            }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_cur[2], b_cur[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + mi * 16u + lane16][k_sub]);
                a_cur[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                b_cur[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_cur[mi], true, b_cur[ni], iacc[mi][ni], false);
        }
        if ((s & 1u) == 1u) {
            const float ws0 = smWs[wave_n + 0u + lane16];
            const float ws1 = smWs[wave_n + 16u + lane16];
            const float ws2 = smWs[wave_n + 32u + lane16];
            const float ws3 = smWs[wave_n + 48u + lane16];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float as = smAs[wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w];
                    facc[mi][0][i] = facc[mi][0][i] + (((float)iacc[mi][0][i] * as) * ws0);
                    facc[mi][1][i] = facc[mi][1][i] + (((float)iacc[mi][1][i] * as) * ws1);
                    facc[mi][2][i] = facc[mi][2][i] + (((float)iacc[mi][2][i] * as) * ws2);
                    facc[mi][3][i] = facc[mi][3][i] + (((float)iacc[mi][3][i] * as) * ws3);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        if (s + 1u < n_stages) {
            *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga0;
            *reinterpret_cast<uint4*>(&smA[nxt][r64 + 64u][c16]) = ga1;
            store_w(nxt, glo, ghi);
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) out_C[static_cast<size_t>(row) * N + col] = facc[mi][ni][i];
            }
    }
}

// =========================================================================
// HSQ4_GAUSS_G16 Prefill (standalone) + Routed MoE (decode sdot4 + prefill WMMA)
// Global stacked scale layout:
//   super_f16: [num_experts * rpe] uint16_t at base_scales
//   sub_u4:    [num_experts * rpe * (K / 32)] uint8_t at base_scales + num_experts * rpe * 2
// =========================================================================

extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hsq4_g16_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ hsq4_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;
    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min(static_cast<uint32_t>(GM), grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 32u;
    const uint32_t wave_n = (wave_id & 1u) * 64u;

    __shared__ uint8_t sm_tab[256];
    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    sm_tab[tid] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[tid]);

    i32x8 iacc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq4_scales);
    const uint8_t* sub_u4 = hsq4_scales + static_cast<size_t>(N) * 2u;
    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_stages = K >> 6u;

    __syncthreads();
    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        if (bn + w_row < N) {
            const uint32_t b0 = static_cast<uint32_t>(gsb & 0x0Fu) << 4u;
            const uint32_t b1 = static_cast<uint32_t>(gsb >> 4u) << 4u;
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y >> 16u));
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w >> 16u));
        } else {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (bm + r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smA[0][r64 + 64u][c16]) = (bm + r64 + 64u < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 gpk0 = (bn + w_row < N) ? *reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(bn + w_row) * (K >> 1u) + w_half * 16u) : make_uint4(0, 0, 0, 0);
        uint8_t gsb0 = (bn + w_row < N) ? sub_u4[static_cast<size_t>(bn + w_row) * (K >> 5u) + w_half] : 0u;
        store_w(0u, gpk0, gsb0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
        uint8_t gsb = 0u;
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M) ga0 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                gpk = *reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(bn + w_row) * (K >> 1u) + (kn >> 1u) + w_half * 16u);
                gsb = sub_u4[static_cast<size_t>(bn + w_row) * (K >> 5u) + (kn >> 5u) + w_half];
            }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + mi * 16u + lane16][k_sub]);
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[mi], true, b_frag[ni], iacc[mi][ni], false);
        }
        if (s + 1u < n_stages) {
            *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga0;
            *reinterpret_cast<uint4*>(&smA[nxt][r64 + 64u][c16]) = ga1;
            store_w(nxt, gpk, gsb);
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_hi6_lut64_f16_to_f32(super_f16[col]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) {
                    out_C[static_cast<size_t>(row) * N + col] = (static_cast<float>(iacc[mi][ni][i]) * act_scale[row]) * w_sc;
                }
            }
    }
}

// Routed MoE Gate+Up+SwiGLU (decode: 4 pairs/block, up to 8 tokens/item, fused silu(g)*u)
// Grid: (ceil(W / 4), count, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_moe_gu_silu(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ gu_codes,
    const uint8_t* __restrict__ gu_scales,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ members,
    float* __restrict__ act_out,
    uint32_t num_experts,
    uint32_t slots,
    uint32_t width,
    uint32_t dims) {
    #pragma clang fp contract(off)
    const uint32_t it = blockIdx.y;
    const int32_t eid_i = items[static_cast<size_t>(it) * 3u];
    const int32_t first = items[static_cast<size_t>(it) * 3u + 1u];
    const int32_t nrows_i = items[static_cast<size_t>(it) * 3u + 2u];
    if (eid_i < 0 || static_cast<uint32_t>(eid_i) >= num_experts || nrows_i <= 0) return;

    __shared__ uint8_t sm_tab[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 256u; i += 128u) {
        sm_tab[i] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[i]);
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c = blockIdx.x * 4u + wave;
    if (c >= width) return;

    const uint32_t eid = static_cast<uint32_t>(eid_i);
    const uint32_t rpe = width * 2u;
    const size_t total_rows = static_cast<size_t>(num_experts) * rpe;
    const size_t code_stride = static_cast<size_t>(dims >> 1u);
    const size_t sub_stride = static_cast<size_t>(dims >> 5u);

    const uint8_t* exp_codes = gu_codes + static_cast<size_t>(eid) * rpe * code_stride;
    const uint16_t* exp_super = reinterpret_cast<const uint16_t*>(gu_scales) + static_cast<size_t>(eid) * rpe;
    const uint8_t* exp_sub = gu_scales + total_rows * 2u + static_cast<size_t>(eid) * rpe * sub_stride;

    const uint8_t* g_codes = exp_codes + static_cast<size_t>(c) * code_stride;
    const uint8_t* u_codes = exp_codes + static_cast<size_t>(width + c) * code_stride;
    const uint8_t* g_subs = exp_sub + static_cast<size_t>(c) * sub_stride;
    const uint8_t* u_subs = exp_sub + static_cast<size_t>(width + c) * sub_stride;
    const float g_ws = tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(exp_super[c]);
    const float u_ws = tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(exp_super[width + c]);

    for (int32_t r0 = 0; r0 < nrows_i; r0 += 8) {
        const int32_t batch = min(8, nrows_i - r0);
        int32_t gacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t uacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t toks[8];
        int32_t pairs[8];
        for (int m = 0; m < batch; ++m) {
            const int32_t p = members[first + r0 + m];
            pairs[m] = p;
            toks[m] = static_cast<uint32_t>(p) / slots;
        }
        const uint32_t q_off = lane << 4u;
        for (uint32_t k0 = 0u; k0 < dims; k0 += 512u) {
            const uint32_t k_idx = k0 + q_off;
            if (k_idx < dims) {
                const uint2 gc8 = *reinterpret_cast<const uint2*>(g_codes + (k_idx >> 1u));
                const uint8_t gsb = g_subs[k_idx >> 5u];
                const uint32_t gb16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (gsb >> 4u) : (gsb & 0x0Fu)) << 4u;
                const uint32_t gw0 = tf_hip_hsq4_g16::unpack4(sm_tab, gb16, gc8.x & 0xFFFFu);
                const uint32_t gw1 = tf_hip_hsq4_g16::unpack4(sm_tab, gb16, gc8.x >> 16u);
                const uint32_t gw2 = tf_hip_hsq4_g16::unpack4(sm_tab, gb16, gc8.y & 0xFFFFu);
                const uint32_t gw3 = tf_hip_hsq4_g16::unpack4(sm_tab, gb16, gc8.y >> 16u);

                const uint2 uc8 = *reinterpret_cast<const uint2*>(u_codes + (k_idx >> 1u));
                const uint8_t usb = u_subs[k_idx >> 5u];
                const uint32_t ub16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (usb >> 4u) : (usb & 0x0Fu)) << 4u;
                const uint32_t uw0 = tf_hip_hsq4_g16::unpack4(sm_tab, ub16, uc8.x & 0xFFFFu);
                const uint32_t uw1 = tf_hip_hsq4_g16::unpack4(sm_tab, ub16, uc8.x >> 16u);
                const uint32_t uw2 = tf_hip_hsq4_g16::unpack4(sm_tab, ub16, uc8.y & 0xFFFFu);
                const uint32_t uw3 = tf_hip_hsq4_g16::unpack4(sm_tab, ub16, uc8.y >> 16u);

                for (int m = 0; m < batch; ++m) {
                    const uint4 a16 = *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(toks[m]) * dims + k_idx);
                    gacc[m] = tf_hip_sioq_v098::d_sdot4(a16.x, gw0, gacc[m]);
                    gacc[m] = tf_hip_sioq_v098::d_sdot4(a16.y, gw1, gacc[m]);
                    gacc[m] = tf_hip_sioq_v098::d_sdot4(a16.z, gw2, gacc[m]);
                    gacc[m] = tf_hip_sioq_v098::d_sdot4(a16.w, gw3, gacc[m]);
                    uacc[m] = tf_hip_sioq_v098::d_sdot4(a16.x, uw0, uacc[m]);
                    uacc[m] = tf_hip_sioq_v098::d_sdot4(a16.y, uw1, uacc[m]);
                    uacc[m] = tf_hip_sioq_v098::d_sdot4(a16.z, uw2, uacc[m]);
                    uacc[m] = tf_hip_sioq_v098::d_sdot4(a16.w, uw3, uacc[m]);
                }
            }
        }
        for (int m = 0; m < batch; ++m) {
            int32_t sg = gacc[m], su = uacc[m];
            sg += __shfl_xor(sg, 16, 32); sg += __shfl_xor(sg, 8, 32);
            sg += __shfl_xor(sg, 4, 32);  sg += __shfl_xor(sg, 2, 32);
            sg += __shfl_xor(sg, 1, 32);
            su += __shfl_xor(su, 16, 32); su += __shfl_xor(su, 8, 32);
            su += __shfl_xor(su, 4, 32);  su += __shfl_xor(su, 2, 32);
            su += __shfl_xor(su, 1, 32);
            if (lane == 0u) {
                const float xs = x_scale[toks[m]];
                const float g = (static_cast<float>(sg) * xs) * g_ws;
                const float u = (static_cast<float>(su) * xs) * u_ws;
                act_out[static_cast<size_t>(pairs[m]) * width + c] = tf_hip_sioq_util::silu_f32(g) * u;
            }
        }
    }
}

// Routed MoE Down (decode: 4 out rows/block, up to 8 tokens/item batch)
// Grid: (ceil(D / 4), count, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_moe_down(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ dn_codes,
    const uint8_t* __restrict__ dn_scales,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ members,
    float* __restrict__ y_out,
    uint32_t num_experts,
    uint32_t dims,
    uint32_t width) {
    #pragma clang fp contract(off)
    const uint32_t it = blockIdx.y;
    const int32_t eid_i = items[static_cast<size_t>(it) * 3u];
    const int32_t first = items[static_cast<size_t>(it) * 3u + 1u];
    const int32_t nrows_i = items[static_cast<size_t>(it) * 3u + 2u];
    if (eid_i < 0 || static_cast<uint32_t>(eid_i) >= num_experts || nrows_i <= 0) return;

    __shared__ uint8_t sm_tab[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 256u; i += 128u) {
        sm_tab[i] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[i]);
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d = blockIdx.x * 4u + wave;
    if (d >= dims) return;

    const uint32_t eid = static_cast<uint32_t>(eid_i);
    const size_t total_rows = static_cast<size_t>(num_experts) * dims;
    const size_t code_stride = static_cast<size_t>(width >> 1u);
    const size_t sub_stride = static_cast<size_t>(width >> 5u);

    const uint8_t* row_codes = dn_codes + (static_cast<size_t>(eid) * dims + d) * code_stride;
    const uint16_t* exp_super = reinterpret_cast<const uint16_t*>(dn_scales) + static_cast<size_t>(eid) * dims;
    const uint8_t* row_subs = dn_scales + total_rows * 2u + (static_cast<size_t>(eid) * dims + d) * sub_stride;
    const float ws = tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(exp_super[d]);

    for (int32_t r0 = 0; r0 < nrows_i; r0 += 8) {
        const int32_t batch = min(8, nrows_i - r0);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t pairs[8];
        for (int m = 0; m < batch; ++m) pairs[m] = members[first + r0 + m];
        const uint32_t q_off = lane << 4u;
        for (uint32_t k0 = 0u; k0 < width; k0 += 512u) {
            const uint32_t k_idx = k0 + q_off;
            if (k_idx < width) {
                const uint2 c8 = *reinterpret_cast<const uint2*>(row_codes + (k_idx >> 1u));
                const uint8_t sb = row_subs[k_idx >> 5u];
                const uint32_t b16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
                const uint32_t w0 = tf_hip_hsq4_g16::unpack4(sm_tab, b16, c8.x & 0xFFFFu);
                const uint32_t w1 = tf_hip_hsq4_g16::unpack4(sm_tab, b16, c8.x >> 16u);
                const uint32_t w2 = tf_hip_hsq4_g16::unpack4(sm_tab, b16, c8.y & 0xFFFFu);
                const uint32_t w3 = tf_hip_hsq4_g16::unpack4(sm_tab, b16, c8.y >> 16u);
                for (int m = 0; m < batch; ++m) {
                    const uint4 a16 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(pairs[m]) * width + k_idx);
                    acc[m] = tf_hip_sioq_v098::d_sdot4(a16.x, w0, acc[m]);
                    acc[m] = tf_hip_sioq_v098::d_sdot4(a16.y, w1, acc[m]);
                    acc[m] = tf_hip_sioq_v098::d_sdot4(a16.z, w2, acc[m]);
                    acc[m] = tf_hip_sioq_v098::d_sdot4(a16.w, w3, acc[m]);
                }
            }
        }
        for (int m = 0; m < batch; ++m) {
            int32_t s = acc[m];
            s += __shfl_xor(s, 16, 32); s += __shfl_xor(s, 8, 32);
            s += __shfl_xor(s, 4, 32);  s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            if (lane == 0u) {
                y_out[static_cast<size_t>(pairs[m]) * dims + d] = (static_cast<float>(s) * act_scale[pairs[m]]) * ws;
            }
        }
    }
}

// Fast WMMA iu8 Routed MoE Gate+Up+SwiGLU for prefill (BM=64, BN=64 pairs -> 128 weight rows)
// Grid: (ceil(W / 64), count, 1), Block: (256, 1, 1) — 8 Wave32s (4x2 -> 1x2 gate + 1x2 up WMMA).
extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hsq4_g16_moe_gu_silu_wmma(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ gu_codes,
    const uint8_t* __restrict__ gu_scales,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ members,
    float* __restrict__ act_out,
    uint32_t num_experts,
    uint32_t slots,
    uint32_t width,
    uint32_t dims) {
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;

    const uint32_t it = blockIdx.y;
    const int32_t eid_i = items[static_cast<size_t>(it) * 3u];
    const int32_t first = items[static_cast<size_t>(it) * 3u + 1u];
    const int32_t nrows_i = items[static_cast<size_t>(it) * 3u + 2u];
    if (eid_i < 0 || static_cast<uint32_t>(eid_i) >= num_experts || nrows_i <= 0) return;

    constexpr int BM = 64, BN = 64, BK = 64, LDS_STRIDE = 80;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 16u;
    const uint32_t wave_n = (wave_id & 1u) * 32u;

    __shared__ uint8_t sm_tab[256];
    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smWg[2][BN][LDS_STRIDE];
    __shared__ int8_t smWu[2][BN][LDS_STRIDE];
    __shared__ int32_t sm_tok[BM];
    __shared__ int32_t sm_pair[BM];
    sm_tab[tid] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[tid]);

    const uint32_t eid = static_cast<uint32_t>(eid_i);
    const uint32_t rpe = width * 2u;
    const size_t total_rows = static_cast<size_t>(num_experts) * rpe;
    const size_t code_stride = static_cast<size_t>(dims >> 1u);
    const size_t sub_stride = static_cast<size_t>(dims >> 5u);
    const uint8_t* exp_codes = gu_codes + static_cast<size_t>(eid) * rpe * code_stride;
    const uint16_t* exp_super = reinterpret_cast<const uint16_t*>(gu_scales) + static_cast<size_t>(eid) * rpe;
    const uint8_t* exp_sub = gu_scales + total_rows * 2u + static_cast<size_t>(eid) * rpe * sub_stride;

    const uint32_t r64 = tid >> 2u;           // 0..63
    const uint32_t c16 = (tid & 3u) * 16u;    // 0,16,32,48
    const uint32_t w_is_up = tid >> 7u;       // 0 = gate, 1 = up
    const uint32_t w_row = (tid & 127u) >> 1u;// 0..63
    const uint32_t w_half = tid & 1u;         // 0..1 (32 weights each)
    const uint32_t n_stages = dims >> 6u;
    const bool valid_w = (bn + w_row < width);
    const uint32_t w_idx = (w_is_up ? width : 0u) + bn + w_row;

    auto store_w_slot = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        int8_t (*dst)[LDS_STRIDE] = w_is_up ? smWu[st] : smWg[st];
        if (valid_w) {
            const uint32_t b0 = static_cast<uint32_t>(gsb & 0x0Fu) << 4u;
            const uint32_t b1 = static_cast<uint32_t>(gsb >> 4u) << 4u;
            *reinterpret_cast<uint4*>(&dst[w_row][w_half * 32u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y >> 16u));
            *reinterpret_cast<uint4*>(&dst[w_row][w_half * 32u + 16u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w >> 16u));
        } else {
            *reinterpret_cast<uint4*>(&dst[w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&dst[w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    for (int32_t m0 = 0; m0 < nrows_i; m0 += BM) {
        const uint32_t M = static_cast<uint32_t>(min(BM, nrows_i - m0));
        if (tid < BM) {
            if (tid < M) {
                const int32_t p = members[first + m0 + static_cast<int32_t>(tid)];
                sm_pair[tid] = p;
                sm_tok[tid] = static_cast<int32_t>(static_cast<uint32_t>(p) / slots);
            } else {
                sm_pair[tid] = -1;
                sm_tok[tid] = 0;
            }
        }
        __syncthreads();

        i32x8 gacc[2], uacc[2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            gacc[ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            uacc[ni] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

        *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (r64 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(sm_tok[r64]) * dims + c16) : make_uint4(0, 0, 0, 0);
        {
            uint4 gpk0 = valid_w ? *reinterpret_cast<const uint4*>(exp_codes + static_cast<size_t>(w_idx) * code_stride + w_half * 16u) : make_uint4(0, 0, 0, 0);
            uint8_t gsb0 = valid_w ? exp_sub[static_cast<size_t>(w_idx) * sub_stride + w_half] : 0u;
            store_w_slot(0u, gpk0, gsb0);
        }
        __syncthreads();

        for (uint32_t s = 0u; s < n_stages; ++s) {
            const uint32_t cur = s & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint4 ga = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
            uint8_t gsb = 0u;
            if (s + 1u < n_stages) {
                const uint32_t kn = (s + 1u) << 6u;
                if (r64 < M) ga = *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(sm_tok[r64]) * dims + kn + c16);
                if (valid_w) {
                    gpk = *reinterpret_cast<const uint4*>(exp_codes + static_cast<size_t>(w_idx) * code_stride + (kn >> 1u) + w_half * 16u);
                    gsb = exp_sub[static_cast<size_t>(w_idx) * sub_stride + (kn >> 5u) + w_half];
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                const uint4 av = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + lane16][k_sub]);
                const i32x4 af = {(int)av.x, (int)av.y, (int)av.z, (int)av.w};
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const uint4 gv = *reinterpret_cast<const uint4*>(&smWg[cur][wave_n + ni * 16u + lane16][k_sub]);
                    const uint4 uv = *reinterpret_cast<const uint4*>(&smWu[cur][wave_n + ni * 16u + lane16][k_sub]);
                    const i32x4 gf = {(int)gv.x, (int)gv.y, (int)gv.z, (int)gv.w};
                    const i32x4 uf = {(int)uv.x, (int)uv.y, (int)uv.z, (int)uv.w};
                    gacc[ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, gf, gacc[ni], false);
                    uacc[ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, uf, uacc[ni], false);
                }
            }
            if (s + 1u < n_stages) {
                *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga;
                store_w_slot(nxt, gpk, gsb);
                __syncthreads();
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint32_t col = bn + wave_n + ni * 16u + lane16;
            if (col >= width) continue;
            const float g_ws = d_hi6_lut64_f16_to_f32(exp_super[col]);
            const float u_ws = d_hi6_lut64_f16_to_f32(exp_super[width + col]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = wave_m + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) {
                    const float xs = x_scale[sm_tok[row]];
                    const float g = (static_cast<float>(gacc[ni][i]) * xs) * g_ws;
                    const float u = (static_cast<float>(uacc[ni][i]) * xs) * u_ws;
                    act_out[static_cast<size_t>(sm_pair[row]) * width + col] = tf_hip_sioq_util::silu_f32(g) * u;
                }
            }
        }
        __syncthreads();
    }
}

// Fast WMMA iu8 Routed MoE Down for prefill (BM=64, BN=128)
// Grid: (ceil(D / 128), count, 1), Block: (256, 1, 1) — 8 Wave32s (4x2 -> 1x4 WMMA/wave).
extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hsq4_g16_moe_down_wmma(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ dn_codes,
    const uint8_t* __restrict__ dn_scales,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ members,
    float* __restrict__ y_out,
    uint32_t num_experts,
    uint32_t dims,
    uint32_t width) {
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;

    const uint32_t it = blockIdx.y;
    const int32_t eid_i = items[static_cast<size_t>(it) * 3u];
    const int32_t first = items[static_cast<size_t>(it) * 3u + 1u];
    const int32_t nrows_i = items[static_cast<size_t>(it) * 3u + 2u];
    if (eid_i < 0 || static_cast<uint32_t>(eid_i) >= num_experts || nrows_i <= 0) return;

    constexpr int BM = 64, BN = 128, BK = 64, LDS_STRIDE = 80;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 16u;
    const uint32_t wave_n = (wave_id & 1u) * 64u;

    __shared__ uint8_t sm_tab[256];
    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    __shared__ int32_t sm_pair[BM];
    sm_tab[tid] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[tid]);

    const uint32_t eid = static_cast<uint32_t>(eid_i);
    const size_t total_rows = static_cast<size_t>(num_experts) * dims;
    const size_t code_stride = static_cast<size_t>(width >> 1u);
    const size_t sub_stride = static_cast<size_t>(width >> 5u);
    const uint8_t* exp_codes = dn_codes + static_cast<size_t>(eid) * dims * code_stride;
    const uint16_t* exp_super = reinterpret_cast<const uint16_t*>(dn_scales) + static_cast<size_t>(eid) * dims;
    const uint8_t* exp_sub = dn_scales + total_rows * 2u + static_cast<size_t>(eid) * dims * sub_stride;

    const uint32_t r64 = tid >> 2u;          // 0..63
    const uint32_t c16 = (tid & 3u) * 16u;   // 0,16,32,48
    const uint32_t w_row = tid >> 1u;        // 0..127
    const uint32_t w_half = tid & 1u;        // 0..1
    const uint32_t n_stages = width >> 6u;
    const bool valid_w = (bn + w_row < dims);

    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        if (valid_w) {
            const uint32_t b0 = static_cast<uint32_t>(gsb & 0x0Fu) << 4u;
            const uint32_t b1 = static_cast<uint32_t>(gsb >> 4u) << 4u;
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y >> 16u));
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w >> 16u));
        } else {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    for (int32_t m0 = 0; m0 < nrows_i; m0 += BM) {
        const uint32_t M = static_cast<uint32_t>(min(BM, nrows_i - m0));
        if (tid < BM) sm_pair[tid] = (tid < M) ? members[first + m0 + static_cast<int32_t>(tid)] : 0;
        __syncthreads();

        i32x8 iacc[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) iacc[ni] = {0, 0, 0, 0, 0, 0, 0, 0};

        *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(sm_pair[r64]) * width + c16) : make_uint4(0, 0, 0, 0);
        {
            uint4 gpk0 = valid_w ? *reinterpret_cast<const uint4*>(exp_codes + static_cast<size_t>(bn + w_row) * code_stride + w_half * 16u) : make_uint4(0, 0, 0, 0);
            uint8_t gsb0 = valid_w ? exp_sub[static_cast<size_t>(bn + w_row) * sub_stride + w_half] : 0u;
            store_w(0u, gpk0, gsb0);
        }
        __syncthreads();

        for (uint32_t s = 0u; s < n_stages; ++s) {
            const uint32_t cur = s & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint4 ga = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
            uint8_t gsb = 0u;
            if (s + 1u < n_stages) {
                const uint32_t kn = (s + 1u) << 6u;
                if (r64 < M) ga = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(sm_pair[r64]) * width + kn + c16);
                if (valid_w) {
                    gpk = *reinterpret_cast<const uint4*>(exp_codes + static_cast<size_t>(bn + w_row) * code_stride + (kn >> 1u) + w_half * 16u);
                    gsb = exp_sub[static_cast<size_t>(bn + w_row) * sub_stride + (kn >> 5u) + w_half];
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                const uint4 av = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + lane16][k_sub]);
                const i32x4 af = {(int)av.x, (int)av.y, (int)av.z, (int)av.w};
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint4 bv = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                    const i32x4 bf = {(int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w};
                    iacc[ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, iacc[ni], false);
                }
            }
            if (s + 1u < n_stages) {
                *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga;
                store_w(nxt, gpk, gsb);
                __syncthreads();
            }
        }

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t col = bn + wave_n + ni * 16u + lane16;
            if (col >= dims) continue;
            const float ws = d_hi6_lut64_f16_to_f32(exp_super[col]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = wave_m + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) {
                    const int32_t p = sm_pair[row];
                    y_out[static_cast<size_t>(p) * dims + col] = (static_cast<float>(iacc[ni][i]) * act_scale[p]) * ws;
                }
            }
        }
        __syncthreads();
    }
}
