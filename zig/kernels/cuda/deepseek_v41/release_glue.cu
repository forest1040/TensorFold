// DeepSeek V4.1 release glue (ours): the FP8 activation round trip, alone and after the reference RMSNorm.
#include "release_moe.cuh"

// x bf16 rows at byte offset x_off, row stride x_ld (elements); codes [m,k], scales [m,k/32], rt [m,k] optional.
struct RelActq {
    const char* x;
    long long x_off;
    long long x_ld;
    uint8_t* codes;
    uint8_t* scales;
    __nv_bfloat16* rt;
    int m;
    int k;
};

// Block b (of k / 32 a row) of row r: one warp, warps first, first + stride, ...
__device__ __forceinline__ void actq_blocks(const RelActq& a, long long first, long long stride, int lane) {
    const int per = a.k >> 5;
    for (long long blk = first; blk < (long long)a.m * per; blk += stride) {
        const long long row = blk / per;
        const int b = (int)(blk % per);
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(a.x + a.x_off) + row * a.x_ld + b * 32;
        const long long at = row * a.k + b * 32;
        rel::actq32(__bfloat162float(x[lane]), lane, a.codes + at, a.scales + row * per + b, a.rt ? a.rt + at : nullptr);
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_rel_actq(RelActq a) {
    const int per = a.k >> 5;
    const long long total_blks = (long long)a.m * per;
    const char* base_ptr = a.x + a.x_off;
    // P4: vectorized 8xBF16 actq (4 lanes/block = 64 blocks/CTA, uint4 load + uint2 FP8 store).
    const bool vec8 = (((uintptr_t)base_ptr & 15u) == 0u) && ((a.x_ld & 7) == 0) &&
                      (((uintptr_t)a.codes & 7u) == 0u) && (!a.rt || (((uintptr_t)a.rt & 15u) == 0u));
    if (vec8) {
        const int q_lane = threadIdx.x & 3;
        const int quad = threadIdx.x >> 2;
        for (long long blk = (long long)blockIdx.x * 64 + quad; blk < total_blks; blk += (long long)gridDim.x * 64) {
            const long long row = blk / per;
            const int b = (int)(blk % per);
            const int col = b * 32 + q_lane * 8;
            const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(base_ptr) + row * a.x_ld + col;
            float v[8];
            rel::unpack_bf16x8(*reinterpret_cast<const uint4*>(x), v);
            uint8_t code[8];
            uint32_t scale;
            uint4 rt_val;
            rel::actq_quad(v, code, scale, a.rt ? &rt_val : nullptr);
            const long long at = row * a.k + col;
            *reinterpret_cast<uint2*>(a.codes + at) = rel::pack_u8x8(code);
            if (a.rt) *reinterpret_cast<uint4*>(a.rt + at) = rt_val;
            if (q_lane == 0) a.scales[row * per + b] = (uint8_t)scale;
        }
        return;
    }
    actq_blocks(a, (long long)blockIdx.x * 8 + (threadIdx.x >> 5), (long long)gridDim.x * 8, threadIdx.x & 31);
}

// As RelActq after y = bf16(w * (x * (1 / sqrt(sum(x^2) / k + eps)))); normed (optional) keeps y.
struct RelRms {
    const char* x;
    long long x_off;
    long long x_ld;
    const float* w;
    uint8_t* codes;
    uint8_t* scales;
    __nv_bfloat16* rt;
    __nv_bfloat16* normed;
    float eps;
    int m;
    int k;
    int pad;
};

// One row by a 256-thread CTA: squares in order at stride 256, a warp xor butterfly, then the eight warp sums in order.
__device__ __forceinline__ void rms_row(const RelRms& a, long long row, float* part, int tid) {
    const int lane = tid & 31, warp = tid >> 5;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(a.x + a.x_off) + row * a.x_ld;
    // P4 (ninfer #150): hoist first block's RMSNorm weight load above __syncthreads() to overlap latency with reduction.
    const int per = a.k >> 5;
    const float w0 = (warp < per) ? __ldg(a.w + warp * 32 + lane) : 0.0f;
    float s = 0.0f;
    for (int i = tid; i < a.k; i += 256) {
        const float v = __bfloat162float(x[i]);
        s = s + v * v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s = s + __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    float total = part[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) total = total + part[i];
    __syncthreads();
    const float r = 1.0f / sqrtf(total / (float)a.k + a.eps);
    for (int b = warp; b < per; b += 8) {
        const int i = b * 32 + lane;
        const float wi = (b == warp) ? w0 : __ldg(a.w + i);
        const __nv_bfloat16 y = __float2bfloat16_rn(wi * (__bfloat162float(x[i]) * r));
        const long long at = row * a.k + b * 32;
        if (a.normed) a.normed[at + lane] = y;
        rel::actq32(__bfloat162float(y), lane, a.codes + at, a.scales + row * per + b, a.rt ? a.rt + at : nullptr);
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_rel_rms_actq(RelRms a) {
    __shared__ float part[8];
    for (long long row = blockIdx.x; row < a.m; row += gridDim.x) rms_row(a, row, part, threadIdx.x);
}

// SiOQ v0.9.8 HI6 + 64B int8 LUT activation producer: BF16 [m, k] -> optional ROT_H128 -> Class A I8_BLK128.
struct RelActqI8Blk128 {
    const char* x;
    long long x_off;
    long long x_ld;
    const float* signs;
    int8_t* codes;
    float* scales;
    int m;
    int k;
    int rot_h128;
    int pad;
};

__device__ __forceinline__ void actq_i8_blk128_fwht128(float (&v)[4], int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1];
    const float s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], mask);
            v[j] = (lane & mask) ? (o - v[j]) : (v[j] + o);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * kInvSqrt128;
}

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_rel_actq_i8_blk128(RelActqI8Blk128 a) {
    const int nb = a.k >> 7;
    const long long total_blks = (long long)a.m * (long long)nb;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long stride = (long long)gridDim.x * 8;
    const char* base_ptr = a.x + a.x_off;
    for (long long blk = (long long)blockIdx.x * 8 + warp; blk < total_blks; blk += stride) {
        const long long row = blk / nb;
        const int kb = (int)(blk % nb);
        const int k0 = (kb << 7) + (lane << 2);
        const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(base_ptr) + row * a.x_ld + k0;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]);
        if (a.rot_h128 != 0) {
            if (a.signs != nullptr) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * __ldg(a.signs + k0 + j);
            }
            actq_i8_blk128_fwht128(v, lane);
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        }
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) a.scales[row * nb + kb] = sc;
        int8_t* dst = a.codes + row * a.k + k0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q = (inv > 0.0f) ? rintf(v[j] * inv) : 0.0f;
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            dst[j] = (int8_t)(int)q;
        }
    }
}

// Scatter contiguous FP32 [m, n] GEMM output into strided BF16 or FP32 [m, y_ld] at column offset y_col.
struct RelScatterF32 {
    const float* src;
    void* dst;
    long long y_ld;
    long long y_col;
    int m;
    int n;
    int f32;
    int pad;
};

extern "C" __global__ void __launch_bounds__(256) tf_dsv41_rel_scatter_f32(RelScatterF32 a) {
    const long long total = (long long)a.m * (long long)a.n;
    const long long stride = (long long)gridDim.x * 256;
    for (long long idx = (long long)blockIdx.x * 256 + threadIdx.x; idx < total; idx += stride) {
        const long long r = idx / a.n;
        const long long c = idx % a.n;
        const float v = a.src[idx];
        if (a.f32 != 0) {
            reinterpret_cast<float*>(a.dst)[r * a.y_ld + a.y_col + c] = v;
        } else {
            reinterpret_cast<__nv_bfloat16*>(a.dst)[r * a.y_ld + a.y_col + c] = __float2bfloat16_rn(v);
        }
    }
}
