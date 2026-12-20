/*
 * SiOQ v0.9.8 Volta sm_70 HSQ4_GAUSS_G16 Routed MoE & Per-Row I8_ROT Quantization
 * Exact int32 accumulation, antisymmetric 128B sm_half[16] + PRMT (__byte_perm) + __dp4a,
 * SMEM-cached grouped prefill tiles (BM=16, N_TILE=64/128), strict 0 B stack / 0 B spills on sm_70.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "flint_sm70_hsq4_moe.h"

namespace flint_sm70_hsq4 {

__device__ __constant__ int8_t k_tab[256] = {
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

static __device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

static __device__ __forceinline__ uint32_t pack4_prmt(uint2 t, uint32_t u16) {
    const uint32_t neg = (~u16) & 0x8888u;
    const uint32_t sel = (u16 ^ (neg - (neg >> 3u))) & 0x7777u;
    const uint32_t mags = __byte_perm(t.x, t.y, sel);
    const uint32_t n0 = (neg & 0x0088u) | ((neg & 0x8800u) << 8u);
    const uint32_t b01 = ((n0 >> 3u) & 0x00010001u) | ((n0 << 1u) & 0x01000100u);
    const uint32_t m_sign = b01 << 7u;
    const uint32_t m_7f = m_sign - b01;
    return ((mags ^ m_7f) + b01) ^ m_sign;
}

static __device__ __forceinline__ void load_sm_half(uint2 *sm_half, uint32_t tid) {
    if (tid < 16u) {
        const int8_t *p = k_tab + (tid << 4u) + 8u;
        const uint32_t tx = (uint32_t)(uint8_t)p[0]
                          | ((uint32_t)(uint8_t)p[1] <<  8u)
                          | ((uint32_t)(uint8_t)p[2] << 16u)
                          | ((uint32_t)(uint8_t)p[3] << 24u);
        const uint32_t ty = (uint32_t)(uint8_t)p[4]
                          | ((uint32_t)(uint8_t)p[5] <<  8u)
                          | ((uint32_t)(uint8_t)p[6] << 16u)
                          | ((uint32_t)(uint8_t)p[7] << 24u);
        sm_half[tid] = make_uint2(tx, ty);
    }
}

static __device__ __forceinline__ float splitmix_sign(uint64_t seed, uint32_t k) {
    uint64_t z = seed + (uint64_t)((k >> 6u) + 1u) * 0x9E3779B97F4A7C15ULL;
    uint64_t xv = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    xv = (xv ^ (xv >> 27u)) * 0x94D049BB133111EBULL;
    uint64_t bits = xv ^ (xv >> 31u);
    return ((bits >> (k & 63u)) & 1ULL) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ uint32_t quant_f4_i8x4(float4 v, float inv_sc) {
    int q0 = (int)rintf(v.x * inv_sc); if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
    int q1 = (int)rintf(v.y * inv_sc); if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
    int q2 = (int)rintf(v.z * inv_sc); if (q2 > 127) q2 = 127; else if (q2 < -127) q2 = -127;
    int q3 = (int)rintf(v.w * inv_sc); if (q3 > 127) q3 = 127; else if (q3 < -127) q3 = -127;
    return (uint32_t)(uint8_t)(int8_t)q0
         | ((uint32_t)(uint8_t)(int8_t)q1 <<  8u)
         | ((uint32_t)(uint8_t)(int8_t)q2 << 16u)
         | ((uint32_t)(uint8_t)(int8_t)q3 << 24u);
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ int32_t warp_reduce_sum(int32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

template <bool ROTATE>
__global__ void __launch_bounds__(128) k_hsq4_quant_rows_i8(
    const float *__restrict__ x,
    uint64_t rot_seed,
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    uint32_t M, uint32_t K) {
    __shared__ float sm_v[2048];
    __shared__ float sm_am[4];

    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blk = K >> 7u;
    const float *xp = x + (size_t)row * K;

    float w_amax = 0.0f;
    for (uint32_t blk = wid; blk < n_blk; blk += 4u) {
        const uint32_t k0 = (blk << 7u) + (lane << 2u);
        float4 xv = *reinterpret_cast<const float4*>(xp + k0);
        if constexpr (ROTATE) {
            float v0 = xv.x * splitmix_sign(rot_seed, k0 + 0u);
            float v1 = xv.y * splitmix_sign(rot_seed, k0 + 1u);
            float v2 = xv.z * splitmix_sign(rot_seed, k0 + 2u);
            float v3 = xv.w * splitmix_sign(rot_seed, k0 + 3u);
            { float a0 = v0 + v1, b0 = v0 - v1, a1 = v2 + v3, b1 = v2 - v3; v0 = a0; v1 = b0; v2 = a1; v3 = b1; }
            { float a0 = v0 + v2, b0 = v0 - v2, a1 = v1 + v3, b1 = v1 - v3; v0 = a0; v2 = b0; v1 = a1; v3 = b1; }
#pragma unroll
            for (uint32_t mask = 1u; mask <= 16u; mask <<= 1u) {
                const bool hi = (lane & mask) != 0u;
                float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
                float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
                float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
                float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
                v0 = hi ? (o0 - v0) : (v0 + o0);
                v1 = hi ? (o1 - v1) : (v1 + o1);
                v2 = hi ? (o2 - v2) : (v2 + o2);
                v3 = hi ? (o3 - v3) : (v3 + o3);
            }
            xv = make_float4(v0, v1, v2, v3);
        }
        *reinterpret_cast<float4*>(sm_v + k0) = xv;
        float lm = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        w_amax = fmaxf(w_amax, lm);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_amax = fmaxf(w_amax, __shfl_xor_sync(0xFFFFFFFFu, w_amax, off));
    }
    if (lane == 0u) sm_am[wid] = w_amax;
    __syncthreads();

    float amax = fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3]));
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) {
        out_sc[row] = ROTATE ? (amax * (1.0f / (127.0f * 11.313708498984761f))) : (amax * (1.0f / 127.0f));
    }
    int8_t *op = out_i8 + (size_t)row * K;
    for (uint32_t k0 = tid << 2u; k0 < K; k0 += 512u) {
        const float4 v = *reinterpret_cast<const float4*>(sm_v + k0);
        *reinterpret_cast<uint32_t*>(op + k0) = quant_f4_i8x4(v, inv_sc);
    }
}

__device__ __forceinline__ int32_t dot32_prmt(
    uint2 t0, uint2 t1, uint4 c16, const uint32_t *a_ptr) {
    int32_t acc = 0;
    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_ptr + 4u));
    acc = __dp4a((int32_t)pack4_prmt(t0, c16.x & 0xFFFFu), (int32_t)a0.x, acc);
    acc = __dp4a((int32_t)pack4_prmt(t0, c16.x >> 16u),    (int32_t)a0.y, acc);
    acc = __dp4a((int32_t)pack4_prmt(t0, c16.y & 0xFFFFu), (int32_t)a0.z, acc);
    acc = __dp4a((int32_t)pack4_prmt(t0, c16.y >> 16u),    (int32_t)a0.w, acc);
    acc = __dp4a((int32_t)pack4_prmt(t1, c16.z & 0xFFFFu), (int32_t)a1.x, acc);
    acc = __dp4a((int32_t)pack4_prmt(t1, c16.z >> 16u),    (int32_t)a1.y, acc);
    acc = __dp4a((int32_t)pack4_prmt(t1, c16.w & 0xFFFFu), (int32_t)a1.z, acc);
    acc = __dp4a((int32_t)pack4_prmt(t1, c16.w >> 16u),    (int32_t)a1.w, acc);
    return acc;
}

__global__ void __launch_bounds__(128) k_hsq4_moe_gu_m1(
    const int8_t *__restrict__ g_act_i8, const float *__restrict__ g_act_sc,
    const int8_t *__restrict__ u_act_i8, const float *__restrict__ u_act_sc,
    const int32_t *__restrict__ pick,
    const uint8_t *__restrict__ g_codes, const uint8_t *__restrict__ g_scales,
    const uint8_t *__restrict__ u_codes, const uint8_t *__restrict__ u_scales,
    float *__restrict__ out_ea,
    uint32_t slots, uint32_t E, uint32_t MI, uint32_t H) {
    __shared__ uint2 sm_half[16];
    const uint32_t tid = threadIdx.x;
    load_sm_half(sm_half, tid);
    __syncthreads();

    const uint32_t slot = blockIdx.y;
    if (slot >= slots) return;
    const uint32_t n = blockIdx.x * 4u + (tid >> 5u);
    if (n >= MI) return;
    const uint32_t lane = tid & 31u;
    const int32_t e = pick[slot];
    if ((uint32_t)e >= E) return;

    const size_t erow = (size_t)e * MI + n;
    const size_t code_stride = (size_t)(H >> 1u);
    const size_t sub_stride = (size_t)(H >> 5u);
    const uint16_t *g_sup = reinterpret_cast<const uint16_t*>(g_scales);
    const uint8_t  *g_sub = g_scales + (size_t)E * MI * 2u;
    const uint16_t *u_sup = reinterpret_cast<const uint16_t*>(u_scales);
    const uint8_t  *u_sub = u_scales + (size_t)E * MI * 2u;

    int32_t acc_g = 0, acc_u = 0;
    for (uint32_t k0 = 0u; k0 < H; k0 += 1024u) {
        const uint32_t k = k0 + (lane << 5u);
        const uint4 gc = __ldcs(reinterpret_cast<const uint4*>(g_codes + erow * code_stride + (k >> 1u)));
        const uint8_t gs = __ldcs(g_sub + erow * sub_stride + (k >> 5u));
        acc_g += dot32_prmt(sm_half[gs & 0x0Fu], sm_half[gs >> 4u], gc,
                            reinterpret_cast<const uint32_t*>(g_act_i8 + k));

        const uint4 uc = __ldcs(reinterpret_cast<const uint4*>(u_codes + erow * code_stride + (k >> 1u)));
        const uint8_t us = __ldcs(u_sub + erow * sub_stride + (k >> 5u));
        acc_u += dot32_prmt(sm_half[us & 0x0Fu], sm_half[us >> 4u], uc,
                            reinterpret_cast<const uint32_t*>(u_act_i8 + k));
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        const float g = (float)acc_g * g_act_sc[0] * f16_to_f32(__ldg(g_sup + erow));
        const float u = (float)acc_u * u_act_sc[0] * f16_to_f32(__ldg(u_sup + erow));
        out_ea[(size_t)slot * MI + n] = silu_f32(g) * u;
    }
}

__global__ void __launch_bounds__(128) k_hsq4_moe_down_m1(
    const int8_t *__restrict__ ea_i8, const float *__restrict__ ea_sc,
    const int32_t *__restrict__ pick,
    const uint8_t *__restrict__ d_codes, const uint8_t *__restrict__ d_scales,
    float *__restrict__ out_ey,
    uint32_t slots, uint32_t E, uint32_t H, uint32_t MI) {
    __shared__ uint2 sm_half[16];
    const uint32_t tid = threadIdx.x;
    load_sm_half(sm_half, tid);
    __syncthreads();

    const uint32_t slot = blockIdx.y;
    if (slot >= slots) return;
    const uint32_t n = blockIdx.x * 4u + (tid >> 5u);
    if (n >= H) return;
    const uint32_t lane = tid & 31u;
    const int32_t e = pick[slot];
    if ((uint32_t)e >= E) return;

    const size_t erow = (size_t)e * H + n;
    const size_t code_stride = (size_t)(MI >> 1u);
    const size_t sub_stride = (size_t)(MI >> 5u);
    const uint16_t *d_sup = reinterpret_cast<const uint16_t*>(d_scales);
    const uint8_t  *d_sub = d_scales + (size_t)E * H * 2u;
    const int8_t *ap = ea_i8 + (size_t)slot * MI;

    int32_t acc = 0;
    for (uint32_t k0 = 0u; k0 < MI; k0 += 512u) {
        const uint32_t k = k0 + (lane << 4u);
        const uint2 c8 = __ldcs(reinterpret_cast<const uint2*>(d_codes + erow * code_stride + (k >> 1u)));
        const uint8_t sb = __ldcs(d_sub + erow * sub_stride + (k >> 5u));
        const uint2 t = sm_half[(lane & 1u) ? (sb >> 4u) : (sb & 0x0Fu)];
        const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(ap + k));
        acc = __dp4a((int32_t)pack4_prmt(t, c8.x & 0xFFFFu), (int32_t)a4.x, acc);
        acc = __dp4a((int32_t)pack4_prmt(t, c8.x >> 16u),    (int32_t)a4.y, acc);
        acc = __dp4a((int32_t)pack4_prmt(t, c8.y & 0xFFFFu), (int32_t)a4.z, acc);
        acc = __dp4a((int32_t)pack4_prmt(t, c8.y >> 16u),    (int32_t)a4.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        out_ey[(size_t)slot * H + n] = (float)acc * ea_sc[slot] * f16_to_f32(__ldg(d_sup + erow));
    }
}

__device__ __forceinline__ void dot32_batch8(
    uint32_t w[8], const int8_t *base, uint32_t K, uint32_t k,
    const int32_t *idx, int32_t cnt, int32_t acc[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < cnt) {
            const uint32_t *ap = reinterpret_cast<const uint32_t*>(base + (size_t)idx[j] * K + k);
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ap));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ap + 4u));
            int32_t s = acc[j];
            s = __dp4a((int32_t)w[0], (int32_t)a0.x, s);
            s = __dp4a((int32_t)w[1], (int32_t)a0.y, s);
            s = __dp4a((int32_t)w[2], (int32_t)a0.z, s);
            s = __dp4a((int32_t)w[3], (int32_t)a0.w, s);
            s = __dp4a((int32_t)w[4], (int32_t)a1.x, s);
            s = __dp4a((int32_t)w[5], (int32_t)a1.y, s);
            s = __dp4a((int32_t)w[6], (int32_t)a1.z, s);
            s = __dp4a((int32_t)w[7], (int32_t)a1.w, s);
            acc[j] = s;
        }
    }
}

__device__ __forceinline__ void unpack32_hsq4(
    const uint2 *sm_half, uint4 c16, uint8_t sb, uint32_t w[8]) {
    const uint2 t0 = sm_half[sb & 0x0Fu];
    const uint2 t1 = sm_half[sb >> 4u];
    w[0] = pack4_prmt(t0, c16.x & 0xFFFFu);
    w[1] = pack4_prmt(t0, c16.x >> 16u);
    w[2] = pack4_prmt(t0, c16.y & 0xFFFFu);
    w[3] = pack4_prmt(t0, c16.y >> 16u);
    w[4] = pack4_prmt(t1, c16.z & 0xFFFFu);
    w[5] = pack4_prmt(t1, c16.z >> 16u);
    w[6] = pack4_prmt(t1, c16.w & 0xFFFFu);
    w[7] = pack4_prmt(t1, c16.w >> 16u);
}

// Fast SMEM-cached grouped GU when gate and up share the same (rotation, rot_seed_right) and H==2048.
__global__ void __launch_bounds__(256) k_hsq4_moe_grouped_gu_same_smem(
    const int8_t *__restrict__ x_i8, const float *__restrict__ x_sc,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ gc, const uint8_t *__restrict__ gs,
    const uint8_t *__restrict__ uc, const uint8_t *__restrict__ us,
    const int32_t *__restrict__ te, const int32_t *__restrict__ ts,
    const int32_t *__restrict__ tl, const int32_t *__restrict__ nt,
    float *__restrict__ out_ea, uint32_t E, uint32_t MI, uint32_t H, uint32_t topk) {
    constexpr int BM = 16, N_TILE = 64;
    const int32_t by = (int32_t)blockIdx.y;
    if (by >= nt[0]) return;
    __shared__ uint2 sm_half[16];
    __shared__ uint32_t sm_a[BM][512];
    __shared__ int32_t sm_sl[BM];
    __shared__ int32_t sm_tok[BM];
    __shared__ float sm_sc[BM];
    const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    load_sm_half(sm_half, tid);
    const int32_t e = te[by], t_start = ts[by], t_len = tl[by];
    const uint32_t n0 = blockIdx.x * N_TILE;
    const uint32_t n1 = (n0 + N_TILE < MI) ? (n0 + N_TILE) : MI;
    const uint16_t *g_sup = (const uint16_t*)gs, *u_sup = (const uint16_t*)us;
    const uint8_t *g_sub = gs + (size_t)E * MI * 2u, *u_sub = us + (size_t)E * MI * 2u;
    const size_t cs = H >> 1u, ss = H >> 5u;

    for (int32_t off = 0; off < t_len; off += BM) {
        const int32_t cnt = (t_len - off < BM) ? (t_len - off) : BM;
        if (tid < (uint32_t)cnt) {
            int32_t sl = order[t_start + off + tid];
            int32_t tok = (int32_t)((uint32_t)sl / topk);
            sm_sl[tid] = sl; sm_tok[tid] = tok; sm_sc[tid] = x_sc[tok];
        }
        __syncthreads();
        for (int32_t j = 0; j < cnt; ++j) {
            const uint4 *src = reinterpret_cast<const uint4*>(x_i8 + (size_t)sm_tok[j] * H);
            uint4 *dst = reinterpret_cast<uint4*>(sm_a[j]);
            if (tid < 128u) dst[tid] = src[tid];
        }
        __syncthreads();

        for (uint32_t n = n0 + wid; n < n1; n += 8u) {
            const size_t er = (size_t)e * MI + n;
            const float gws = f16_to_f32(__ldg(g_sup + er));
            const float uws = f16_to_f32(__ldg(u_sup + er));
            int32_t ag[BM], au[BM];
#pragma unroll
            for (int j = 0; j < BM; ++j) { ag[j] = 0; au[j] = 0; }
            for (uint32_t k0 = 0u; k0 < H; k0 += 1024u) {
                const uint32_t k = k0 + (lane << 5u);
                const uint32_t ks = k >> 2u;
                {
                    const uint4 c = __ldcs(reinterpret_cast<const uint4*>(gc + er * cs + (k >> 1u)));
                    const uint8_t b = __ldcs(g_sub + er * ss + (k >> 5u));
                    const uint2 t0 = sm_half[b & 0x0Fu], t1 = sm_half[b >> 4u];
                    const uint32_t w0 = pack4_prmt(t0, c.x & 0xFFFFu), w1 = pack4_prmt(t0, c.x >> 16u);
                    const uint32_t w2 = pack4_prmt(t0, c.y & 0xFFFFu), w3 = pack4_prmt(t0, c.y >> 16u);
                    const uint32_t w4 = pack4_prmt(t1, c.z & 0xFFFFu), w5 = pack4_prmt(t1, c.z >> 16u);
                    const uint32_t w6 = pack4_prmt(t1, c.w & 0xFFFFu), w7 = pack4_prmt(t1, c.w >> 16u);
                    for (int32_t j = 0; j < cnt; ++j) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(&sm_a[j][ks]);
                        const uint4 a1 = *reinterpret_cast<const uint4*>(&sm_a[j][ks + 4u]);
                        int32_t s = ag[j];
                        s = __dp4a((int32_t)w0, (int32_t)a0.x, s); s = __dp4a((int32_t)w1, (int32_t)a0.y, s);
                        s = __dp4a((int32_t)w2, (int32_t)a0.z, s); s = __dp4a((int32_t)w3, (int32_t)a0.w, s);
                        s = __dp4a((int32_t)w4, (int32_t)a1.x, s); s = __dp4a((int32_t)w5, (int32_t)a1.y, s);
                        s = __dp4a((int32_t)w6, (int32_t)a1.z, s); s = __dp4a((int32_t)w7, (int32_t)a1.w, s);
                        ag[j] = s;
                    }
                }
                {
                    const uint4 c = __ldcs(reinterpret_cast<const uint4*>(uc + er * cs + (k >> 1u)));
                    const uint8_t b = __ldcs(u_sub + er * ss + (k >> 5u));
                    const uint2 t0 = sm_half[b & 0x0Fu], t1 = sm_half[b >> 4u];
                    const uint32_t w0 = pack4_prmt(t0, c.x & 0xFFFFu), w1 = pack4_prmt(t0, c.x >> 16u);
                    const uint32_t w2 = pack4_prmt(t0, c.y & 0xFFFFu), w3 = pack4_prmt(t0, c.y >> 16u);
                    const uint32_t w4 = pack4_prmt(t1, c.z & 0xFFFFu), w5 = pack4_prmt(t1, c.z >> 16u);
                    const uint32_t w6 = pack4_prmt(t1, c.w & 0xFFFFu), w7 = pack4_prmt(t1, c.w >> 16u);
                    for (int32_t j = 0; j < cnt; ++j) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(&sm_a[j][ks]);
                        const uint4 a1 = *reinterpret_cast<const uint4*>(&sm_a[j][ks + 4u]);
                        int32_t s = au[j];
                        s = __dp4a((int32_t)w0, (int32_t)a0.x, s); s = __dp4a((int32_t)w1, (int32_t)a0.y, s);
                        s = __dp4a((int32_t)w2, (int32_t)a0.z, s); s = __dp4a((int32_t)w3, (int32_t)a0.w, s);
                        s = __dp4a((int32_t)w4, (int32_t)a1.x, s); s = __dp4a((int32_t)w5, (int32_t)a1.y, s);
                        s = __dp4a((int32_t)w6, (int32_t)a1.z, s); s = __dp4a((int32_t)w7, (int32_t)a1.w, s);
                        au[j] = s;
                    }
                }
            }
            for (int32_t j = 0; j < cnt; ++j) {
                int32_t rg = warp_reduce_sum(ag[j]), ru = warp_reduce_sum(au[j]);
                if (lane == 0u) {
                    float g = (float)rg * sm_sc[j] * gws;
                    float u = (float)ru * sm_sc[j] * uws;
                    out_ea[(size_t)sm_sl[j] * MI + n] = silu_f32(g) * u;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_hsq4_moe_grouped_gu_diff(
    const int8_t *__restrict__ g_act_i8, const float *__restrict__ g_act_sc,
    const int8_t *__restrict__ u_act_i8, const float *__restrict__ u_act_sc,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ g_codes, const uint8_t *__restrict__ g_scales,
    const uint8_t *__restrict__ u_codes, const uint8_t *__restrict__ u_scales,
    const int32_t *__restrict__ tile_exp, const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len, const int32_t *__restrict__ num_tiles,
    float *__restrict__ out_ea,
    uint32_t E, uint32_t MI, uint32_t H, uint32_t topk) {
    const int32_t by = (int32_t)blockIdx.y;
    if (by >= num_tiles[0]) return;

    __shared__ uint2 sm_half[16];
    const uint32_t tid = threadIdx.x;
    load_sm_half(sm_half, tid);
    __syncthreads();

    const uint32_t n = blockIdx.x * 8u + (tid >> 5u);
    if (n >= MI) return;
    const uint32_t lane = tid & 31u;
    const int32_t e = tile_exp[by];
    if ((uint32_t)e >= E) return;
    const int32_t t_start = tile_start[by];
    const int32_t t_len = tile_len[by];

    const size_t erow = (size_t)e * MI + n;
    const size_t code_stride = (size_t)(H >> 1u);
    const size_t sub_stride = (size_t)(H >> 5u);
    const uint16_t *g_sup = reinterpret_cast<const uint16_t*>(g_scales);
    const uint8_t  *g_sub = g_scales + (size_t)E * MI * 2u;
    const uint16_t *u_sup = reinterpret_cast<const uint16_t*>(u_scales);
    const uint8_t  *u_sub = u_scales + (size_t)E * MI * 2u;
    const float g_ws = f16_to_f32(__ldg(g_sup + erow));
    const float u_ws = f16_to_f32(__ldg(u_sup + erow));

    for (int32_t off = 0; off < t_len; off += 8) {
        const int32_t cnt = (t_len - off < 8) ? (t_len - off) : 8;
        int32_t sl[8], tok[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sl[j] = (j < cnt) ? __ldg(order + t_start + off + j) : 0;
            tok[j] = (j < cnt) ? (int32_t)((uint32_t)sl[j] / topk) : 0;
        }
        int32_t ag[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t k0 = 0u; k0 < H; k0 += 1024u) {
            const uint32_t k = k0 + (lane << 5u);
            const uint4 gc = __ldg(reinterpret_cast<const uint4*>(g_codes + erow * code_stride + (k >> 1u)));
            const uint8_t gs = __ldg(g_sub + erow * sub_stride + (k >> 5u));
            uint32_t wg[8];
            unpack32_hsq4(sm_half, gc, gs, wg);
            dot32_batch8(wg, g_act_i8, H, k, tok, cnt, ag);
        }
        int32_t au[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t k0 = 0u; k0 < H; k0 += 1024u) {
            const uint32_t k = k0 + (lane << 5u);
            const uint4 uc = __ldg(reinterpret_cast<const uint4*>(u_codes + erow * code_stride + (k >> 1u)));
            const uint8_t us = __ldg(u_sub + erow * sub_stride + (k >> 5u));
            uint32_t wu[8];
            unpack32_hsq4(sm_half, uc, us, wu);
            dot32_batch8(wu, u_act_i8, H, k, tok, cnt, au);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < cnt) {
                const int32_t rg = warp_reduce_sum(ag[j]);
                const int32_t ru = warp_reduce_sum(au[j]);
                if (lane == 0u) {
                    const float g = (float)rg * g_act_sc[tok[j]] * g_ws;
                    const float u = (float)ru * u_act_sc[tok[j]] * u_ws;
                    out_ea[(size_t)sl[j] * MI + n] = silu_f32(g) * u;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_hsq4_moe_grouped_down_smem(
    const int8_t *__restrict__ ea_i8, const float *__restrict__ ea_sc,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ dc, const uint8_t *__restrict__ ds,
    const int32_t *__restrict__ te, const int32_t *__restrict__ ts,
    const int32_t *__restrict__ tl, const int32_t *__restrict__ nt,
    float *__restrict__ out_ey, uint32_t E, uint32_t H, uint32_t MI) {
    constexpr int BM = 16, N_TILE = 128;
    const int32_t by = (int32_t)blockIdx.y;
    if (by >= nt[0]) return;
    __shared__ uint2 sm_half[16];
    __shared__ uint32_t sm_a[BM][128];
    __shared__ int32_t sm_sl[BM];
    __shared__ float sm_sc[BM];
    const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    load_sm_half(sm_half, tid);
    const int32_t e = te[by], t_start = ts[by], t_len = tl[by];
    const uint32_t n0 = blockIdx.x * N_TILE;
    const uint32_t n1 = (n0 + N_TILE < H) ? (n0 + N_TILE) : H;
    const uint16_t *d_sup = (const uint16_t*)ds;
    const uint8_t *d_sub = ds + (size_t)E * H * 2u;
    const size_t cs = MI >> 1u, ss = MI >> 5u;
    const uint32_t kl = lane << 4u, ks = lane << 2u;

    for (int32_t off = 0; off < t_len; off += BM) {
        const int32_t cnt = (t_len - off < BM) ? (t_len - off) : BM;
        if (tid < (uint32_t)cnt) {
            int32_t sl = order[t_start + off + tid];
            sm_sl[tid] = sl; sm_sc[tid] = ea_sc[sl];
        }
        __syncthreads();
        for (int32_t j = 0; j < cnt; ++j) {
            const uint4 *src = reinterpret_cast<const uint4*>(ea_i8 + (size_t)sm_sl[j] * MI);
            uint4 *dst = reinterpret_cast<uint4*>(sm_a[j]);
            if (tid < 32u) dst[tid] = src[tid];
        }
        __syncthreads();

        for (uint32_t n = n0 + wid; n < n1; n += 8u) {
            const size_t er = (size_t)e * H + n;
            const uint2 c8 = __ldcs(reinterpret_cast<const uint2*>(dc + er * cs + (kl >> 1u)));
            const uint8_t sb = __ldcs(d_sub + er * ss + (kl >> 5u));
            const uint2 t = sm_half[(lane & 1u) ? (sb >> 4u) : (sb & 0x0Fu)];
            const uint32_t w0 = pack4_prmt(t, c8.x & 0xFFFFu);
            const uint32_t w1 = pack4_prmt(t, c8.x >> 16u);
            const uint32_t w2 = pack4_prmt(t, c8.y & 0xFFFFu);
            const uint32_t w3 = pack4_prmt(t, c8.y >> 16u);
            const float ws = f16_to_f32(__ldg(d_sup + er));
            for (int32_t j = 0; j < cnt; ++j) {
                const uint4 a4 = *reinterpret_cast<const uint4*>(&sm_a[j][ks]);
                int32_t s = __dp4a((int32_t)w0, (int32_t)a4.x, 0);
                s = __dp4a((int32_t)w1, (int32_t)a4.y, s);
                s = __dp4a((int32_t)w2, (int32_t)a4.z, s);
                s = __dp4a((int32_t)w3, (int32_t)a4.w, s);
                s = warp_reduce_sum(s);
                if (lane == 0u) out_ey[(size_t)sm_sl[j] * H + n] = (float)s * sm_sc[j] * ws;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_hsq4_moe_grouped_down_gen(
    const int8_t *__restrict__ ea_i8, const float *__restrict__ ea_sc,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ d_codes, const uint8_t *__restrict__ d_scales,
    const int32_t *__restrict__ tile_exp, const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len, const int32_t *__restrict__ num_tiles,
    float *__restrict__ out_ey, uint32_t E, uint32_t H, uint32_t MI) {
    const int32_t by = (int32_t)blockIdx.y;
    if (by >= num_tiles[0]) return;
    __shared__ uint2 sm_half[16];
    const uint32_t tid = threadIdx.x;
    load_sm_half(sm_half, tid);
    __syncthreads();
    const uint32_t n = blockIdx.x * 8u + (tid >> 5u);
    if (n >= H) return;
    const uint32_t lane = tid & 31u;
    const int32_t e = tile_exp[by], t_start = tile_start[by], t_len = tile_len[by];
    const size_t erow = (size_t)e * H + n, cs = (size_t)(MI >> 1u), ss = (size_t)(MI >> 5u);
    const uint16_t *d_sup = (const uint16_t*)d_scales;
    const uint8_t *d_sub = d_scales + (size_t)E * H * 2u;
    const float d_ws = f16_to_f32(__ldg(d_sup + erow));
    for (int32_t off = 0; off < t_len; off += 8) {
        const int32_t cnt = (t_len - off < 8) ? (t_len - off) : 8;
        int32_t sl[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) sl[j] = (j < cnt) ? __ldg(order + t_start + off + j) : 0;
        int32_t acc[8] = {};
        for (uint32_t k0 = 0u; k0 < MI; k0 += 512u) {
            const uint32_t k = k0 + (lane << 4u);
            const uint2 c8 = __ldg(reinterpret_cast<const uint2*>(d_codes + erow * cs + (k >> 1u)));
            const uint8_t sb = __ldg(d_sub + erow * ss + (k >> 5u));
            const uint2 t = sm_half[(lane & 1u) ? (sb >> 4u) : (sb & 0x0Fu)];
            const uint32_t w0 = pack4_prmt(t, c8.x & 0xFFFFu), w1 = pack4_prmt(t, c8.x >> 16u);
            const uint32_t w2 = pack4_prmt(t, c8.y & 0xFFFFu), w3 = pack4_prmt(t, c8.y >> 16u);
            for (int32_t j = 0; j < cnt; ++j) {
                const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(ea_i8 + (size_t)sl[j] * MI + k));
                acc[j] = __dp4a((int32_t)w0, (int32_t)a4.x, acc[j]);
                acc[j] = __dp4a((int32_t)w1, (int32_t)a4.y, acc[j]);
                acc[j] = __dp4a((int32_t)w2, (int32_t)a4.z, acc[j]);
                acc[j] = __dp4a((int32_t)w3, (int32_t)a4.w, acc[j]);
            }
        }
        for (int32_t j = 0; j < cnt; ++j) {
            int32_t r = warp_reduce_sum(acc[j]);
            if (lane == 0u) out_ey[(size_t)sl[j] * H + n] = (float)r * ea_sc[sl[j]] * d_ws;
        }
    }
}

static bool g_carveout_set = false;
static inline void ensure_carveout() {
    if (!g_carveout_set) {
        cudaFuncSetAttribute(k_hsq4_moe_grouped_gu_same_smem,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        g_carveout_set = true;
    }
}

} // namespace flint_sm70_hsq4

extern "C" void flint_sm70_hsq4_quant_rows_i8(
    const float *x, uint32_t rotation, uint64_t rot_seed,
    int8_t *out_i8, float *out_sc, uint32_t M, uint32_t K, cudaStream_t stream) {
    if (rotation == 1u) {
        flint_sm70_hsq4::k_hsq4_quant_rows_i8<true><<<M, 128, 0, stream>>>(x, rot_seed, out_i8, out_sc, M, K);
    } else {
        flint_sm70_hsq4::k_hsq4_quant_rows_i8<false><<<M, 128, 0, stream>>>(x, rot_seed, out_i8, out_sc, M, K);
    }
}

extern "C" void flint_sm70_hsq4_moe_gu_m1(
    const int8_t *g_act_i8, const float *g_act_sc,
    const int8_t *u_act_i8, const float *u_act_sc,
    const int32_t *pick,
    const uint8_t *g_codes, const uint8_t *g_scales,
    const uint8_t *u_codes, const uint8_t *u_scales,
    float *out_ea, uint32_t slots, uint32_t E, uint32_t MI, uint32_t H, cudaStream_t stream) {
    flint_sm70_hsq4::k_hsq4_moe_gu_m1<<<dim3((MI + 3u) / 4u, slots), 128, 0, stream>>>(
        g_act_i8, g_act_sc, u_act_i8, u_act_sc, pick,
        g_codes, g_scales, u_codes, u_scales, out_ea, slots, E, MI, H);
}

extern "C" void flint_sm70_hsq4_moe_down_m1(
    const int8_t *ea_i8, const float *ea_sc,
    const int32_t *pick,
    const uint8_t *d_codes, const uint8_t *d_scales,
    float *out_ey, uint32_t slots, uint32_t E, uint32_t H, uint32_t MI, cudaStream_t stream) {
    flint_sm70_hsq4::k_hsq4_moe_down_m1<<<dim3((H + 3u) / 4u, slots), 128, 0, stream>>>(
        ea_i8, ea_sc, pick, d_codes, d_scales, out_ey, slots, E, H, MI);
}

extern "C" void flint_sm70_hsq4_moe_grouped_gu(
    const int8_t *g_act_i8, const float *g_act_sc,
    const int8_t *u_act_i8, const float *u_act_sc,
    const int32_t *order,
    const uint8_t *g_codes, const uint8_t *g_scales,
    const uint8_t *u_codes, const uint8_t *u_scales,
    const int32_t *tile_exp, const int32_t *tile_start, const int32_t *tile_len,
    const int32_t *num_tiles, uint32_t max_tiles,
    float *out_ea, uint32_t E, uint32_t MI, uint32_t H, uint32_t topk, cudaStream_t stream) {
    if (g_act_i8 == u_act_i8 && g_act_sc == u_act_sc && H == 2048u) {
        flint_sm70_hsq4::ensure_carveout();
        flint_sm70_hsq4::k_hsq4_moe_grouped_gu_same_smem<<<dim3((MI + 63u) / 64u, max_tiles), 256, 0, stream>>>(
            g_act_i8, g_act_sc, order, g_codes, g_scales, u_codes, u_scales,
            tile_exp, tile_start, tile_len, num_tiles, out_ea, E, MI, H, topk);
    } else {
        flint_sm70_hsq4::k_hsq4_moe_grouped_gu_diff<<<dim3((MI + 7u) / 8u, max_tiles), 256, 0, stream>>>(
            g_act_i8, g_act_sc, u_act_i8, u_act_sc, order,
            g_codes, g_scales, u_codes, u_scales,
            tile_exp, tile_start, tile_len, num_tiles, out_ea, E, MI, H, topk);
    }
}

extern "C" void flint_sm70_hsq4_moe_grouped_down(
    const int8_t *ea_i8, const float *ea_sc,
    const int32_t *order,
    const uint8_t *d_codes, const uint8_t *d_scales,
    const int32_t *tile_exp, const int32_t *tile_start, const int32_t *tile_len,
    const int32_t *num_tiles, uint32_t max_tiles,
    float *out_ey, uint32_t E, uint32_t H, uint32_t MI, cudaStream_t stream) {
    if (MI == 512u) {
        flint_sm70_hsq4::k_hsq4_moe_grouped_down_smem<<<dim3((H + 127u) / 128u, max_tiles), 256, 0, stream>>>(
            ea_i8, ea_sc, order, d_codes, d_scales,
            tile_exp, tile_start, tile_len, num_tiles, out_ey, E, H, MI);
    } else {
        flint_sm70_hsq4::k_hsq4_moe_grouped_down_gen<<<dim3((H + 7u) / 8u, max_tiles), 256, 0, stream>>>(
            ea_i8, ea_sc, order, d_codes, d_scales,
            tile_exp, tile_start, tile_len, num_tiles, out_ey, E, H, MI);
    }
}
