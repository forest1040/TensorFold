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
