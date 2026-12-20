// Volta sm_70 FP16-staging kernels for cuBLASLt HMMA.884 dense prefill (M >= 256).
// Unpacks qmmf tiled E2M3, NVFP4, and BF16 weights + BF16 activations directly to row-major FP16.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ __half2 sm70_bf16x2_to_f16x2(uint32_t u) {
    const float f0 = fminf(fmaxf(__uint_as_float((u & 0xFFFFu) << 16), -65504.0f), 65504.0f);
    const float f1 = fminf(fmaxf(__uint_as_float(u & 0xFFFF0000u), -65504.0f), 65504.0f);
    return __floats2half2_rn(f0, f1);
}
#else
__device__ __forceinline__ __half2 sm70_bf16x2_to_f16x2(uint32_t u) {
    const float f0 = fminf(fmaxf(__uint_as_float((u & 0xFFFFu) << 16), -65504.0f), 65504.0f);
    const float f1 = fminf(fmaxf(__uint_as_float(u & 0xFFFF0000u), -65504.0f), 65504.0f);
    return __floats2half2_rn(f0, f1);
}
#endif

// Cast X [M, K] BF16 (row stride ldx) -> contiguous row-major [M, K] FP16 (vectorized uint4 fast path!).
extern "C" __global__ void __launch_bounds__(256)
tf_qmmf_cast_bf16_f16(const __nv_bfloat16* __restrict__ x, __half* __restrict__ dst,
                      int M, int K, int ldx) {
    if (ldx == K && ((K & 7) == 0) && ((((uintptr_t)x | (uintptr_t)dst) & 15u) == 0u)) {
        const size_t n8 = ((size_t)M * (size_t)K) >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(x);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
             idx < n8;
             idx += (size_t)gridDim.x * blockDim.x) {
            const uint4 v = s4[idx];
            const __half2 h0 = sm70_bf16x2_to_f16x2(v.x);
            const __half2 h1 = sm70_bf16x2_to_f16x2(v.y);
            const __half2 h2 = sm70_bf16x2_to_f16x2(v.z);
            const __half2 h3 = sm70_bf16x2_to_f16x2(v.w);
            uint32_t u0, u1, u2, u3;
            __builtin_memcpy(&u0, &h0, 4);
            __builtin_memcpy(&u1, &h1, 4);
            __builtin_memcpy(&u2, &h2, 4);
            __builtin_memcpy(&u3, &h3, 4);
            d4[idx] = make_uint4(u0, u1, u2, u3);
        }
        return;
    }
    const int k2 = K >> 1;
    const size_t total = (size_t)M * (size_t)k2;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(idx / (size_t)k2);
        const int c2 = (int)(idx - (size_t)r * (size_t)k2);
        const uint32_t u = *reinterpret_cast<const uint32_t*>(x + (size_t)r * (size_t)ldx + (c2 << 1));
        reinterpret_cast<__half2*>(dst)[idx] = sm70_bf16x2_to_f16x2(u);
    }
}

// Dequant qmmf packed E2M3 [npad/64][K/64][8][3][32] u32 + UE8M0 scales [npad/64][K/64][64][2] u8 -> row-major [N, K] FP16.
// Grid: ((N + 63)/64 * (K/64)) blocks, 256 threads/block (8 warps = 8 n8 sub-tiles per 64x64 tile).
extern "C" __global__ void __launch_bounds__(256)
tf_qmmf_dequant_e2m3_f16(const uint32_t* __restrict__ w, const uint8_t* __restrict__ bs,
                         __half* __restrict__ dst, int N, int K) {
    const int kg = K >> 6;
    const int tile = blockIdx.x;
    const int t = tile / kg;
    const int g = tile - t * kg;
    const int a = threadIdx.x >> 5;     // 0..7 (n8 sub-tile)
    const int lane = threadIdx.x & 31;
    const int row = t * 64 + a * 8 + (lane >> 2);
    if (row >= N) return;
    const int t4 = lane & 3;
    const uint32_t* p32 = w + ((size_t)tile * 8u + (size_t)a) * 96u;
    const uint32_t w0 = __ldg(p32 + lane);
    const uint32_t w1 = __ldg(p32 + 32 + lane);
    const uint32_t w2 = __ldg(p32 + 64 + lane);
    const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(bs + ((size_t)tile * 64u + (size_t)(a * 8 + (lane >> 2))) * 2u));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const float sc0 = tf_common::ue8m0_times_2p14_f32_sm70(static_cast<uint32_t>(s2 & 0xFFu));
    const float sc1 = tf_common::ue8m0_times_2p14_f32_sm70(static_cast<uint32_t>(s2 >> 8));
#else
    auto e8m0_2p14 = [](uint32_t b) -> float {
        if (b == 0u) return __uint_as_float(0x07400000u);
        if (b >= 241u) return (b == 255u) ? __uint_as_float(0x7FC00000u) : ldexpf(__uint_as_float(b << 23), 14);
        return __uint_as_float((b + 14u) << 23);
    };
    const float sc0 = e8m0_2p14(static_cast<uint32_t>(s2 & 0xFFu));
    const float sc1 = e8m0_2p14(static_cast<uint32_t>(s2 >> 8));
#endif
    auto raw_e2m3_h2 = [](uint32_t p12) -> __half2 {
        const uint32_t x = (p12 & 0x3Fu) | ((p12 & 0xFC0u) << 10);
        const uint32_t r = ((x & 0x001F001Fu) << 7) | ((x & 0x00200020u) << 10);
        return *reinterpret_cast<const __half2*>(&r);
    };
    __half2* row_dst = reinterpret_cast<__half2*>(dst + (size_t)row * (size_t)K + (size_t)g * 64u);
    auto write_half = [&](uint32_t u0, uint32_t u1, float sc, int k_half_pairs) {
        const float2 f0 = __half22float2(raw_e2m3_h2(u0 & 0xFFFu));
        const float2 f1 = __half22float2(raw_e2m3_h2((u0 >> 12) & 0xFFFu));
        const float2 f2 = __half22float2(raw_e2m3_h2(u1 & 0xFFFu));
        const float2 f3 = __half22float2(raw_e2m3_h2((u1 >> 12) & 0xFFFu));
        row_dst[k_half_pairs + t4]      = __floats2half2_rn(f0.x * sc, f0.y * sc);
        row_dst[k_half_pairs + 4 + t4]  = __floats2half2_rn(f1.x * sc, f1.y * sc);
        row_dst[k_half_pairs + 8 + t4]  = __floats2half2_rn(f2.x * sc, f2.y * sc);
        row_dst[k_half_pairs + 12 + t4] = __floats2half2_rn(f3.x * sc, f3.y * sc);
    };
    write_half(w0, (w0 >> 24) | (w1 << 8), sc0, 0);
    write_half((w1 >> 16) | (w2 << 16), w2 >> 8, sc1, 16);
}

// Dequant qmmf packed NVFP4 [npad/64][K/64][8][32][2] u32 + E4M3 scales [npad/64][K/64][64][4] u8 -> row-major [N, K] FP16.
// Note: global_scale w.scale is applied by cuBLASLt alpha!
extern "C" __global__ void __launch_bounds__(256)
tf_qmmf_dequant_fp4_f16(const uint32_t* __restrict__ w, const uint8_t* __restrict__ bs,
                        __half* __restrict__ dst, int N, int K) {
    const int kg = K >> 6;
    const int tile = blockIdx.x;
    const int t = tile / kg;
    const int g = tile - t * kg;
    const int j = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = t * 64 + j * 8 + (lane >> 2);
    if (row >= N) return;
    const int t4 = lane & 3;
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(w) + ((size_t)tile * 8u + (size_t)j) * 32u + lane);
    const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(bs + ((size_t)tile * 64u + (size_t)(j * 8 + (lane >> 2))) * 4u));
    __half2* row_dst = reinterpret_cast<__half2*>(dst + (size_t)row * (size_t)K + (size_t)g * 64u);
    auto nib_f32 = [](uint32_t nib) -> float {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        return tf_common::e2m1_f32_sm70(nib);
#else
        const uint32_t u32 = ((nib & 8u) << 28) | ((nib & 7u) << 22);
        return __uint_as_float(u32) * 0x1p126f;
#endif
    };
    auto write_v = [&](uint32_t word, float s_lo, float s_hi, int k_half_pairs) {
        row_dst[k_half_pairs + t4]      = __floats2half2_rn(nib_f32(word & 0xFu) * s_lo, nib_f32((word >> 16) & 0xFu) * s_lo);
        row_dst[k_half_pairs + 4 + t4]  = __floats2half2_rn(nib_f32((word >> 4) & 0xFu) * s_lo, nib_f32((word >> 20) & 0xFu) * s_lo);
        row_dst[k_half_pairs + 8 + t4]  = __floats2half2_rn(nib_f32((word >> 8) & 0xFu) * s_hi, nib_f32((word >> 24) & 0xFu) * s_hi);
        row_dst[k_half_pairs + 12 + t4] = __floats2half2_rn(nib_f32((word >> 12) & 0xFu) * s_hi, nib_f32((word >> 28) & 0xFu) * s_hi);
    };
    write_v(u.x, tf_common::e4m3f(s4 & 0xFFu), tf_common::e4m3f((s4 >> 8) & 0xFFu), 0);
    write_v(u.y, tf_common::e4m3f((s4 >> 16) & 0xFFu), tf_common::e4m3f((s4 >> 24) & 0xFFu), 16);
}

// Dequant qmmf packed BF16 [npad/64][K/64][8][4][32][4] u16 -> row-major [N, K] FP16.
extern "C" __global__ void __launch_bounds__(256)
tf_qmmf_dequant_bf16_f16(const uint32_t* __restrict__ w, __half* __restrict__ dst, int N, int K) {
    const int kg = K >> 6;
    const int tile = blockIdx.x;
    const int t = tile / kg;
    const int g = tile - t * kg;
    const int jj = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = t * 64 + jj * 8 + (lane >> 2);
    if (row >= N) return;
    const int t4 = lane & 3;
    const uint2* p2 = reinterpret_cast<const uint2*>(w) + ((size_t)tile * 8u + (size_t)jj) * 128u;
    __half2* row_dst = reinterpret_cast<__half2*>(dst + (size_t)row * (size_t)K + (size_t)g * 64u);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint2 v = __ldg(p2 + kt * 32 + lane);
        row_dst[kt * 8 + t4]     = sm70_bf16x2_to_f16x2(v.x);
        row_dst[kt * 8 + 4 + t4] = sm70_bf16x2_to_f16x2(v.y);
    }
}

// Cast contiguous FP32 [total] -> BF16 [total] (round-to-nearest-even, zero overflow risk).
extern "C" __global__ void __launch_bounds__(256)
tf_qmmf_cast_f32_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, long long total) {
    const long long n2 = total >> 1;
    const float2* s2 = reinterpret_cast<const float2*>(src);
    uint32_t* d2 = reinterpret_cast<uint32_t*>(dst);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n2;
         i += (long long)gridDim.x * blockDim.x) {
        const float2 v = s2[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        const uint16_t b0 = tf_common::f32_to_bf16_rn_sm70(v.x);
        const uint16_t b1 = tf_common::f32_to_bf16_rn_sm70(v.y);
        d2[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
#else
        const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
        d2[i] = *reinterpret_cast<const uint32_t*>(&h);
#endif
    }
}

// Cast contiguous FP16 [total] -> BF16 [total] (vectorized uint4!).
extern "C" __global__ void __launch_bounds__(256)
tf_qmmf_cast_f16_bf16(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, long long total) {
    if ((total & 7LL) == 0LL && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const long long n8 = total >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             i < n8;
             i += (long long)gridDim.x * blockDim.x) {
            const uint4 raw = s4[i];
            const uint32_t rw[4] = { raw.x, raw.y, raw.z, raw.w };
            uint32_t out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2 hj;
                __builtin_memcpy(&hj, &rw[j], 4);
                const float2 v = __half22float2(hj);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
                out[j] = static_cast<uint32_t>(tf_common::f32_to_bf16_rn_sm70(v.x)) |
                         (static_cast<uint32_t>(tf_common::f32_to_bf16_rn_sm70(v.y)) << 16);
#else
                const __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
                out[j] = *reinterpret_cast<const uint32_t*>(&b);
#endif
            }
            d4[i] = make_uint4(out[0], out[1], out[2], out[3]);
        }
        return;
    }
    const long long n2 = total >> 1;
    const __half2* s2 = reinterpret_cast<const __half2*>(src);
    uint32_t* d2 = reinterpret_cast<uint32_t*>(dst);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n2;
         i += (long long)gridDim.x * blockDim.x) {
        const float2 v = __half22float2(s2[i]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        const uint16_t b0 = tf_common::f32_to_bf16_rn_sm70(v.x);
        const uint16_t b1 = tf_common::f32_to_bf16_rn_sm70(v.y);
        d2[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
#else
        const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
        d2[i] = *reinterpret_cast<const uint32_t*>(&h);
#endif
    }
}

// Two-rank mapped-host zero-copy deterministic Pow2-FP16 all-reduce over /dev/shm (Volta non-P2P PCIe).
// CUDA-Graph safe via GPU-resident *d_epoch (zero host-baked epoch constants).
// Header (first 20480 bytes of shm_base):
//   uint64_t flag[4][32][2][8] (64-byte cache-line padded per (slot, bid, rank) = 16384 bytes)
//   uint64_t abort_flag at uint64_t index 2048 (byte offset 16384)
extern "C" __global__ void __launch_bounds__(1) fn_shm_bump_epoch(unsigned long long* d_epoch) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_epoch = *d_epoch + 1ull;
}

extern "C" __global__ void __launch_bounds__(512) fn_shm_sum_f32_pow2(
        float* vals, unsigned char* shm_base,
        int count, int rank, unsigned long long* d_epoch, int slot_bytes) {
    const unsigned long long epoch = *d_epoch;
    const int slot = (int)(epoch & 3ull);
    const int peer = 1 - rank;
    const int bid = blockIdx.x;
    const int nblk = gridDim.x;
    const int tid = threadIdx.x;
    const size_t hdr_bytes = 20480ull;
    const size_t base_off = hdr_bytes + (size_t)slot * 2ull * (size_t)slot_bytes;
    unsigned char* my_raw   = shm_base + base_off + (size_t)rank * (size_t)slot_bytes;
    unsigned char* peer_raw = shm_base + base_off + (size_t)peer * (size_t)slot_bytes;
    volatile unsigned long long* hdr = reinterpret_cast<volatile unsigned long long*>(shm_base);
    const int fidx = ((slot * 32 + bid) * 2) * 8;

    const bool use_pow2_f16 = (count >= 256) && ((count & 255) == 0);
    if (use_pow2_f16) {
        const int ng = count >> 8; // 256-float groups
        const int g_per = (ng + nblk - 1) / nblk;
        const int g_lo = bid * g_per;
        const int g_hi = (g_lo + g_per < ng) ? (g_lo + g_per) : ng;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nwarps = blockDim.x >> 5;
        constexpr size_t GRP_BYTES = 528ull; // 16B header (int exp) + 512B (256 x __half)

        // Vectorized 128-bit PCIe store (4 full 128B TLPs per warp = 512B/group!)
        for (int g = g_lo + warp; g < g_hi; g += nwarps) {
            const float4* src4 = reinterpret_cast<const float4*>(vals + (size_t)g * 256ull);
            const float4 a0 = src4[lane * 2 + 0];
            const float4 a1 = src4[lane * 2 + 1];
            float amax = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
                               fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            int exp_shift = 0;
            float inv_s = 1.0f;
            if (amax > 0.0f && isfinite(amax)) {
                int e = ((int)((__float_as_uint(amax) >> 23) & 0xFFu)) - 127;
                exp_shift = e - 10;
                if (exp_shift < -120) exp_shift = -120;
                if (exp_shift > 120) exp_shift = 120;
                inv_s = __uint_as_float((uint32_t)(127 - exp_shift) << 23);
            }
            unsigned char* dst = my_raw + (size_t)g * GRP_BYTES;
            if (lane == 0) {
                asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(dst), "r"(exp_shift) : "memory");
            }
            const __half2 h0 = __floats2half2_rn(a0.x * inv_s, a0.y * inv_s);
            const __half2 h1 = __floats2half2_rn(a0.z * inv_s, a0.w * inv_s);
            const __half2 h2 = __floats2half2_rn(a1.x * inv_s, a1.y * inv_s);
            const __half2 h3 = __floats2half2_rn(a1.z * inv_s, a1.w * inv_s);
            uint32_t u0, u1, u2, u3;
            __builtin_memcpy(&u0, &h0, 4);
            __builtin_memcpy(&u1, &h1, 4);
            __builtin_memcpy(&u2, &h2, 4);
            __builtin_memcpy(&u3, &h3, 4);
            // Store 16 bytes (8 contiguous halves) per lane -> 512 bytes coalesced across the warp (write-through to PCIe)!
            asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(reinterpret_cast<uint4*>(dst + 16) + lane),
                            "r"(u0), "r"(u1), "r"(u2), "r"(u3) : "memory");
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            hdr[fidx + rank * 8] = epoch;
            while (hdr[fidx + peer * 8] < epoch) {
                if (hdr[2048] != 0ull) break;
                asm volatile("nanosleep.u32 40;" ::: "memory");
            }
        }
        __syncthreads();
        __threadfence_system();

        // Read peer with cache-volatile coalesced 128-bit PCIe loads (bypass stale L1/L2 across slot reuse!),
        // and read OUR OWN values from local HBM2 (NEVER re-read my_raw over PCIe!).
        for (int g = g_lo + warp; g < g_hi; g += nwarps) {
            const unsigned char* peer_g = peer_raw + (size_t)g * GRP_BYTES;
            int peer_e;
            asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(peer_e) : "l"(peer_g) : "memory");
            const float peer_s = __uint_as_float((uint32_t)(127 + peer_e) << 23);
            uint4 pr;
            asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(pr.x), "=r"(pr.y), "=r"(pr.z), "=r"(pr.w)
                         : "l"(reinterpret_cast<const uint4*>(peer_g + 16) + lane) : "memory");
            __half2 ph0, ph1, ph2, ph3;
            __builtin_memcpy(&ph0, &pr.x, 4);
            __builtin_memcpy(&ph1, &pr.y, 4);
            __builtin_memcpy(&ph2, &pr.z, 4);
            __builtin_memcpy(&ph3, &pr.w, 4);
            const float2 p0 = __half22float2(ph0);
            const float2 p1 = __half22float2(ph1);
            const float2 p2 = __half22float2(ph2);
            const float2 p3 = __half22float2(ph3);

            float4* out4 = reinterpret_cast<float4*>(vals + (size_t)g * 256ull);
            const float4 a0 = out4[lane * 2 + 0];
            const float4 a1 = out4[lane * 2 + 1];
            // Re-quantize local values through the exact same Pow2-FP16 scale in registers for 0-ULP cross-rank determinism!
            float amax = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
                               fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            int my_e = 0;
            float inv_s = 1.0f;
            if (amax > 0.0f && isfinite(amax)) {
                int e = ((int)((__float_as_uint(amax) >> 23) & 0xFFu)) - 127;
                my_e = e - 10;
                if (my_e < -120) my_e = -120;
                if (my_e > 120) my_e = 120;
                inv_s = __uint_as_float((uint32_t)(127 - my_e) << 23);
            }
            const float my_s = __uint_as_float((uint32_t)(127 + my_e) << 23);
            const float2 m0 = __half22float2(__floats2half2_rn(a0.x * inv_s, a0.y * inv_s));
            const float2 m1 = __half22float2(__floats2half2_rn(a0.z * inv_s, a0.w * inv_s));
            const float2 m2 = __half22float2(__floats2half2_rn(a1.x * inv_s, a1.y * inv_s));
            const float2 m3 = __half22float2(__floats2half2_rn(a1.z * inv_s, a1.w * inv_s));

            if (rank == 0) {
                out4[lane * 2 + 0] = make_float4(__fadd_rn(m0.x * my_s, p0.x * peer_s),
                                                 __fadd_rn(m0.y * my_s, p0.y * peer_s),
                                                 __fadd_rn(m1.x * my_s, p1.x * peer_s),
                                                 __fadd_rn(m1.y * my_s, p1.y * peer_s));
                out4[lane * 2 + 1] = make_float4(__fadd_rn(m2.x * my_s, p2.x * peer_s),
                                                 __fadd_rn(m2.y * my_s, p2.y * peer_s),
                                                 __fadd_rn(m3.x * my_s, p3.x * peer_s),
                                                 __fadd_rn(m3.y * my_s, p3.y * peer_s));
            } else {
                out4[lane * 2 + 0] = make_float4(__fadd_rn(p0.x * peer_s, m0.x * my_s),
                                                 __fadd_rn(p0.y * peer_s, m0.y * my_s),
                                                 __fadd_rn(p1.x * peer_s, m1.x * my_s),
                                                 __fadd_rn(p1.y * peer_s, m1.y * my_s));
                out4[lane * 2 + 1] = make_float4(__fadd_rn(p2.x * peer_s, m2.x * my_s),
                                                 __fadd_rn(p2.y * peer_s, m2.y * my_s),
                                                 __fadd_rn(p3.x * peer_s, m3.x * my_s),
                                                 __fadd_rn(p3.y * peer_s, m3.y * my_s));
            }
        }
        if (nblk == 1) {
            __syncthreads();
            if (tid == 0) *d_epoch = epoch + 1ull;
        }
        return;
    }

    const int n4 = count >> 2;
    const int per4 = (n4 + nblk - 1) / nblk;
    const int lo4 = bid * per4;
    const int hi4 = (lo4 + per4 < n4) ? (lo4 + per4) : n4;
    float* my_buf   = reinterpret_cast<float*>(my_raw);
    float* peer_buf = reinterpret_cast<float*>(peer_raw);
    const float4* src4 = reinterpret_cast<const float4*>(vals);
    float4* dst4 = reinterpret_cast<float4*>(my_buf);
    for (int i = lo4 + tid; i < hi4; i += blockDim.x) {
        const float4 s = src4[i];
        asm volatile("st.global.wt.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst4 + i), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w) : "memory");
    }
    if (bid == 0) {
        for (int i = (n4 << 2) + tid; i < count; i += blockDim.x) {
            const float s = vals[i];
            asm volatile("st.global.wt.f32 [%0], %1;" :: "l"(my_buf + i), "f"(s) : "memory");
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        hdr[fidx + rank * 8] = epoch;
        while (hdr[fidx + peer * 8] < epoch) {
            if (hdr[2048] != 0ull) break;
            asm volatile("nanosleep.u32 40;" ::: "memory");
        }
    }
    __syncthreads();
    __threadfence_system();
    const float4* p4 = reinterpret_cast<const float4*>(peer_buf);
    float4* out4 = reinterpret_cast<float4*>(vals);
    if (rank == 0) {
        for (int i = lo4 + tid; i < hi4; i += blockDim.x) {
            float4 a = out4[i], b;
            asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "l"(p4 + i) : "memory");
            out4[i] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
        if (bid == 0) {
            for (int i = (n4 << 2) + tid; i < count; i += blockDim.x) {
                float b;
                asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(b) : "l"(peer_buf + i) : "memory");
                vals[i] = __fadd_rn(vals[i], b);
            }
        }
    } else {
        for (int i = lo4 + tid; i < hi4; i += blockDim.x) {
            float4 b = out4[i], a;
            asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "l"(p4 + i) : "memory");
            out4[i] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
        if (bid == 0) {
            for (int i = (n4 << 2) + tid; i < count; i += blockDim.x) {
                float a;
                asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(a) : "l"(peer_buf + i) : "memory");
                vals[i] = __fadd_rn(a, vals[i]);
            }
        }
    }
    if (nblk == 1) {
        __syncthreads();
        if (tid == 0) *d_epoch = epoch + 1ull;
    }
}
