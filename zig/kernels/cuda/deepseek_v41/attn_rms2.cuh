// Native CUDA dual-RMSNorm replacing Triton AOT _rms2 (inside namespace dsv41_attn; 0 B SMEM, 0 flags).
#pragma once

constexpr int RMS2_NT = 128;
constexpr int RMS2_WARPS = RMS2_NT / 32;
constexpr int RMS2_MIN_BLOCKS = 12;

struct Rms2Args {
    const uint16_t* xa;
    const float* wa;
    uint16_t* oa;
    long long xa_rs;
    long long oa_rs;
    const uint16_t* xb;
    const float* wb;
    uint16_t* ob;
    long long xb_rs;
    long long ob_rs;
    float inv_ka;
    float inv_kb;
    float eps;
    int n;
    int ka;
    int kb;
    int pdl;
    int _pad;
};
static_assert(sizeof(Rms2Args) == 112, "Rms2Args ABI size");

__device__ __forceinline__ float rms2_acc_pair(float ss, uint32_t p) {
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p));
    ss = __fadd_rn(ss, __fmul_rn(v.x, v.x));
    return __fadd_rn(ss, __fmul_rn(v.y, v.y));
}

__device__ __forceinline__ float rms2_acc_u4(float ss, uint4 u) {
    ss = rms2_acc_pair(ss, u.x);
    ss = rms2_acc_pair(ss, u.y);
    ss = rms2_acc_pair(ss, u.z);
    return rms2_acc_pair(ss, u.w);
}

__device__ __forceinline__ uint32_t rms2_scale_pair(uint32_t p, float w0, float w1, float rn) {
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p));
    const __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(v.x, rn), w0),
                                                   __fmul_rn(__fmul_rn(v.y, rn), w1));
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ float rms2_inv_rms(float ss, float inv_k, float eps) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(FULL, ss, off));
    return rsqrtf(__fadd_rn(__fmul_rn(ss, inv_k), eps));
}

template <int ITERS>
__device__ __forceinline__ void rms2_row_reg(const uint16_t* __restrict__ x, const float* __restrict__ w,
                                             uint16_t* __restrict__ o, float inv_k, float eps, int lane) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint4* o4 = reinterpret_cast<uint4*>(o);
    uint4 xv[ITERS];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        xv[i] = x4[i * 32 + lane];
        ss = rms2_acc_u4(ss, xv[i]);
    }
    const float rn = rms2_inv_rms(ss, inv_k, eps);
#pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const float4 w0 = __ldg(w4 + i * 64 + lane * 2);
        uint4 ov;
        ov.x = rms2_scale_pair(xv[i].x, w0.x, w0.y, rn);
        ov.y = rms2_scale_pair(xv[i].y, w0.z, w0.w, rn);
        const float4 w1 = __ldg(w4 + i * 64 + lane * 2 + 1);
        ov.z = rms2_scale_pair(xv[i].z, w1.x, w1.y, rn);
        ov.w = rms2_scale_pair(xv[i].w, w1.z, w1.w, rn);
        o4[i * 32 + lane] = ov;
    }
}

__device__ __forceinline__ void rms2_row_vec(const uint16_t* __restrict__ x, const float* __restrict__ w,
                                             uint16_t* __restrict__ o, int k, float inv_k, float eps, int lane) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint4* o4 = reinterpret_cast<uint4*>(o);
    const int k8 = k >> 3;
    float ss = 0.0f;
    for (int i = lane; i < k8; i += 32) ss = rms2_acc_u4(ss, x4[i]);
    const float rn = rms2_inv_rms(ss, inv_k, eps);
    for (int i = lane; i < k8; i += 32) {
        const uint4 u = x4[i];
        const float4 w0 = __ldg(w4 + i * 2);
        uint4 ov;
        ov.x = rms2_scale_pair(u.x, w0.x, w0.y, rn);
        ov.y = rms2_scale_pair(u.y, w0.z, w0.w, rn);
        const float4 w1 = __ldg(w4 + i * 2 + 1);
        ov.z = rms2_scale_pair(u.z, w1.x, w1.y, rn);
        ov.w = rms2_scale_pair(u.w, w1.z, w1.w, rn);
        o4[i] = ov;
    }
}

__device__ __forceinline__ void rms2_row_scalar(const uint16_t* __restrict__ x, const float* __restrict__ w,
                                                uint16_t* __restrict__ o, int k, float inv_k, float eps, int lane) {
    float ss = 0.0f;
    for (int i = lane; i < k; i += 32) {
        const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x + i));
        ss = __fadd_rn(ss, __fmul_rn(v, v));
    }
    const float rn = rms2_inv_rms(ss, inv_k, eps);
    for (int i = lane; i < k; i += 32) {
        const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x + i));
        const __nv_bfloat16 b = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v, rn), __ldg(w + i)));
        o[i] = *reinterpret_cast<const uint16_t*>(&b);
    }
}

__device__ __forceinline__ void rms2_body(Rms2Args a) {
    if (a.pdl) tf_common::pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * RMS2_WARPS + warp;
    if (row < a.n) {
        const bool is_b = blockIdx.y != 0;
        const long long r = static_cast<long long>(row);
        const uint16_t* x = is_b ? (a.xb + r * a.xb_rs) : (a.xa + r * a.xa_rs);
        uint16_t* o = is_b ? (a.ob + r * a.ob_rs) : (a.oa + r * a.oa_rs);
        const float* w = is_b ? a.wb : a.wa;
        const int k = is_b ? a.kb : a.ka;
        const float inv_k = is_b ? a.inv_kb : a.inv_ka;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(o) |
                                 reinterpret_cast<uintptr_t>(w)) & 15u) == 0u;
        if (aligned16 && k == 512) rms2_row_reg<2>(x, w, o, inv_k, a.eps, lane);
        else if (aligned16 && (k & 7) == 0) rms2_row_vec(x, w, o, k, inv_k, a.eps, lane);
        else rms2_row_scalar(x, w, o, k, inv_k, a.eps, lane);
    }
    if (a.pdl) tf_common::pdl_launch();
}
