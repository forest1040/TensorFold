// SiOQ v0.9.8 HI6 + 64B int8 LUT (SIOQ_TIER_HI6 = 23, SIOQ_SCALE_HI6_LUT64_G128 = 22)
// and canonical ReSET small-M CUDA-core nvfp4r decode (M <= 8, 0 B SMEM, 0 B spills).
// Strict Class A I8_BLK128 0-ULP parity on sm_80+ / sm_121a.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace tf_sioq_v098 {

static __device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

static __device__ __forceinline__ uint32_t hi6_lut64_pack4_ldg(
    const int8_t* __restrict__ lut64, uint32_t lo16, uint32_t h8) {
    const uint32_t u0 = ((lo16 >> 0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = ((lo16 >> 4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = ((lo16 >> 8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
    return ((uint32_t)(uint8_t)__ldg(lut64 + u0))
         | ((uint32_t)(uint8_t)__ldg(lut64 + u1) << 8u)
         | ((uint32_t)(uint8_t)__ldg(lut64 + u2) << 16u)
         | ((uint32_t)(uint8_t)__ldg(lut64 + u3) << 24u);
}

static __device__ __forceinline__ uint32_t hi6_unif_pack4(uint32_t lo16, uint32_t h8) {
    const uint32_t u0 = ((lo16 >> 0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = ((lo16 >> 4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = ((lo16 >> 8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
    const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
    return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

template <bool USE_LUT64>
static __device__ __forceinline__ uint32_t hi6_pack4(
    const int8_t* __restrict__ lut64, uint32_t lo16, uint32_t h8) {
    if constexpr (USE_LUT64) {
        return hi6_lut64_pack4_ldg(lut64, lo16, h8);
    } else {
        (void)lut64;
        return hi6_unif_pack4(lo16, h8);
    }
}

static __device__ __forceinline__ void store_out_elem(void* out_C, size_t idx, float v, bool bf16_out) {
    if (bf16_out) {
        reinterpret_cast<__nv_bfloat16*>(out_C)[idx] = __float2bfloat16_rn(v);
    } else {
        reinterpret_cast<float*>(out_C)[idx] = v;
    }
}

static __device__ __forceinline__ void fwht128_exact_simd4(float4& v, uint32_t lane) {
    { float a = v.x, b = v.y; v.x = a + b; v.y = a - b; }
    { float a = v.z, b = v.w; v.z = a + b; v.w = a - b; }
    { float a = v.x, b = v.z; v.x = a + b; v.z = a - b; }
    { float a = v.y, b = v.w; v.y = a + b; v.w = a - b; }
#pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        const float px = __shfl_xor_sync(0xFFFFFFFFu, v.x, (int)m);
        const float py = __shfl_xor_sync(0xFFFFFFFFu, v.y, (int)m);
        const float pz = __shfl_xor_sync(0xFFFFFFFFu, v.z, (int)m);
        const float pw = __shfl_xor_sync(0xFFFFFFFFu, v.w, (int)m);
        v.x = hi ? (px - v.x) : (v.x + px);
        v.y = hi ? (py - v.y) : (v.y + py);
        v.z = hi ? (pz - v.z) : (v.z + pz);
        v.w = hi ? (pw - v.w) : (v.w + pw);
    }
    constexpr float inv_sqrt128 = 0.088388347648318443f;
    v.x *= inv_sqrt128;
    v.y *= inv_sqrt128;
    v.z *= inv_sqrt128;
    v.w *= inv_sqrt128;
}

static __device__ __forceinline__ float4 load_x_f4(const void* x_row, uint32_t off, bool x_is_f32) {
    if (x_is_f32) {
        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_row) + off);
    }
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x_row) + off;
    return make_float4(__bfloat162float(xp[0]), __bfloat162float(xp[1]),
                       __bfloat162float(xp[2]), __bfloat162float(xp[3]));
}

static __device__ __forceinline__ int8_t clamp_rint_i8(float x) {
    int q = __float2int_rn(x);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return (int8_t)q;
}

static __device__ __forceinline__ void ptx_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    uint4* dst = reinterpret_cast<uint4*>(smem_ptr);
    *dst = pred ? *reinterpret_cast<const uint4*>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void ptx_cp_async_8(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint2*>(smem_ptr) = *reinterpret_cast<const uint2*>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void ptx_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void ptx_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

static __device__ __forceinline__ void ptx_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// flags: bit 0 = per_row_act (act_mode=2 i8_rot), bit 1 = bf16_out
template <int MAX_M, bool USE_LUT64>
static __device__ __forceinline__ void hi6_decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hi6_codes,
    const uint8_t* __restrict__ hi_scales_packed,
    void* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);
    const int8_t* lut64 = USE_LUT64 ? reinterpret_cast<const int8_t*>(hi_scales_packed) : nullptr;
    const uint16_t* scales_base = USE_LUT64
        ? reinterpret_cast<const uint16_t*>(hi_scales_packed + 64u)
        : reinterpret_cast<const uint16_t*>(hi_scales_packed);
    const bool per_row_act = (flags & 1u) != 0u;
    const bool bf16_out = (flags & 2u) != 0u;

    if constexpr (MAX_M == 1) {
        const uint32_t n = blockIdx.x * 4u + warp_id;
        if (n >= N) return;
        const uint8_t* rp = hi6_codes + (size_t)n * row_stride;
        const uint16_t* sf = scales_base + (size_t)n * nb;
        float facc = 0.0f;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const uint32_t k_idx = (kb << 7u) + (lane << 2u);
            const uint32_t lo16 = (uint32_t)(*reinterpret_cast<const uint16_t*>(rp + (k_idx >> 1u)));
            const uint32_t h8 = (uint32_t)rp[lo_bytes + (k_idx >> 2u)];
            const uint32_t w4 = hi6_pack4<USE_LUT64>(lut64, lo16, h8);
            const uint32_t a4 = *reinterpret_cast<const uint32_t*>(act_i8 + k_idx);
            int32_t d = __dp4a((int)a4, (int)w4, 0);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 16);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (lane == 0u) {
                const float ws = f16_to_f32(__ldg(sf + kb));
                if (per_row_act) {
                    facc = __fadd_rn(facc, __fmul_rn((float)d, ws));
                } else {
                    const float as = __ldg(act_scales + kb);
                    facc = __fadd_rn(facc, __fmul_rn(__fmul_rn((float)d, as), ws));
                }
            }
        }
        if (lane == 0u) {
            if (per_row_act) facc = __fmul_rn(facc, __ldg(act_scales));
            store_out_elem(out_C, n, facc, bf16_out);
        }
        return;
    } else {
        const uint32_t half_id = lane >> 4u;
        const uint32_t l16 = lane & 15u;
        const uint32_t n = blockIdx.x * 8u + warp_id * 2u + half_id;
        const bool valid_n = (n < N);
        const uint32_t safe_n = valid_n ? n : 0u;
        const uint8_t* rp = hi6_codes + (size_t)safe_n * row_stride;
        const uint16_t* sf = scales_base + (size_t)safe_n * nb;

        float facc[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) facc[m] = 0.0f;

        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const uint32_t k_idx = (kb << 7u) + (l16 << 3u);
            const uint32_t lo32 = valid_n ? *reinterpret_cast<const uint32_t*>(rp + (k_idx >> 1u)) : 0u;
            const uint32_t hi16 = valid_n ? (uint32_t)(*reinterpret_cast<const uint16_t*>(rp + lo_bytes + (k_idx >> 2u))) : 0u;
            const uint32_t w0 = hi6_pack4<USE_LUT64>(lut64, lo32 & 0xFFFFu, hi16 & 0xFFu);
            const uint32_t w1 = hi6_pack4<USE_LUT64>(lut64, lo32 >> 16u, hi16 >> 8u);
            const float ws = valid_n ? f16_to_f32(__ldg(sf + kb)) : 0.0f;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    const uint2 a8 = *reinterpret_cast<const uint2*>(act_i8 + (size_t)m * K + k_idx);
                    int32_t d = __dp4a((int)a8.x, (int)w0, 0);
                    d = __dp4a((int)a8.y, (int)w1, d);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                    if (l16 == 0u && valid_n) {
                        if (per_row_act) {
                            facc[m] = __fadd_rn(facc[m], __fmul_rn((float)d, ws));
                        } else {
                            const float as = __ldg(act_scales + (size_t)m * nb + kb);
                            facc[m] = __fadd_rn(facc[m], __fmul_rn(__fmul_rn((float)d, as), ws));
                        }
                    }
                }
            }
        }
        if (l16 == 0u && valid_n) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < M) {
                    float v = facc[m];
                    if (per_row_act) v = __fmul_rn(v, __ldg(act_scales + m));
                    store_out_elem(out_C, (size_t)m * N + n, v, bf16_out);
                }
            }
        }
    }
}

template <bool USE_LUT64>
static __device__ __forceinline__ void hi6_prefill_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hi6_codes,
    const uint8_t* __restrict__ hi_scales_packed,
    void* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    constexpr uint32_t G = 8u;
    const uint32_t bid = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t num_in_group = G * gridDim.y;
    const uint32_t group_id = bid / num_in_group;
    const uint32_t first_n = group_id * G;
    const uint32_t group_size_n = min(gridDim.x - first_n, G);
    const uint32_t tile_m = (bid % num_in_group) / group_size_n;
    const uint32_t tile_n = first_n + (bid % group_size_n);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t nb = K >> 7u;
    const uint32_t n_stages = K >> 6u;
    const size_t lo_bytes = (size_t)(K >> 1u);
    const size_t row_stride = lo_bytes + (size_t)(K >> 2u);
    const int8_t* lut64 = USE_LUT64 ? reinterpret_cast<const int8_t*>(hi_scales_packed) : nullptr;
    const uint16_t* scales_f16 = USE_LUT64
        ? reinterpret_cast<const uint16_t*>(hi_scales_packed + 64u)
        : reinterpret_cast<const uint16_t*>(hi_scales_packed);
    const bool per_row_act = (flags & 1u) != 0u;
    const bool bf16_out = (flags & 2u) != 0u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];
    __shared__ int8_t sm_lut[64];
    if (USE_LUT64) {
        if (tid < 64u) sm_lut[tid] = lut64[tid];
        __syncthreads();
    }

    int32_t iacc[2][4][4];
    float facc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) { iacc[mi][ni][r] = 0; facc[mi][ni][r] = 0.0f; }

    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k = tid & 3u;
    const uint32_t a_c = q_k << 4u;
    const uint32_t gr = bn + r_loc;
    const bool valid_gr = (gr < N);
    const uint8_t* w_rp = valid_gr ? (hi6_codes + (size_t)gr * row_stride) : hi6_codes;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void*)(act_i8 + (size_t)(bm + r_loc) * K + k0 + a_c) : (const void*)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void*)(act_i8 + (size_t)(bm + r_loc + 64u) * K + k0 + a_c) : (const void*)act_i8, va1);
        ptx_cp_async_commit();
    };

    auto store_unpacked_w = [&](uint32_t st, uint2 lo8, uint32_t hi4) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&smW[st][r_loc][a_c]);
        if (valid_gr) {
            if (USE_LUT64) {
                auto pack4_sm = [&](uint32_t lo16, uint32_t h8) -> uint32_t {
                    const uint32_t u0 = ((lo16 >>  0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
                    const uint32_t u1 = ((lo16 >>  4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
                    const uint32_t u2 = ((lo16 >>  8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
                    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
                    return ((uint32_t)(uint8_t)sm_lut[u0])
                         | ((uint32_t)(uint8_t)sm_lut[u1] << 8u)
                         | ((uint32_t)(uint8_t)sm_lut[u2] << 16u)
                         | ((uint32_t)(uint8_t)sm_lut[u3] << 24u);
                };
                dst32[0] = pack4_sm(lo8.x & 0xFFFFu, (hi4 >>  0u) & 0xFFu);
                dst32[1] = pack4_sm(lo8.x >> 16u,    (hi4 >>  8u) & 0xFFu);
                dst32[2] = pack4_sm(lo8.y & 0xFFFFu, (hi4 >> 16u) & 0xFFu);
                dst32[3] = pack4_sm(lo8.y >> 16u,    (hi4 >> 24u) & 0xFFu);
            } else {
                dst32[0] = hi6_pack4<false>(lut64, lo8.x & 0xFFFFu, (hi4 >>  0u) & 0xFFu);
                dst32[1] = hi6_pack4<false>(lut64, lo8.x >> 16u,    (hi4 >>  8u) & 0xFFu);
                dst32[2] = hi6_pack4<false>(lut64, lo8.y & 0xFFFFu, (hi4 >> 16u) & 0xFFu);
                dst32[3] = hi6_pack4<false>(lut64, lo8.y >> 16u,    (hi4 >> 24u) & 0xFFu);
            }
        } else {
            *reinterpret_cast<uint4*>(dst32) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_load_a(0u, 0u);
    {
        uint2 lo8 = valid_gr ? *reinterpret_cast<const uint2*>(w_rp + (a_c >> 1u)) : make_uint2(0u, 0u);
        uint32_t hi4 = valid_gr ? *reinterpret_cast<const uint32_t*>(w_rp + lo_bytes + (a_c >> 2u)) : 0u;
        store_unpacked_w(0u, lo8, hi4);
    }
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        uint2 next_lo8 = make_uint2(0u, 0u);
        uint32_t next_hi4 = 0u;
        if (has_next) {
            const uint32_t next_k0 = (s + 1u) << 6u;
            issue_load_a(cur ^ 1u, next_k0);
            if (valid_gr) {
                const uint32_t kk = next_k0 + a_c;
                next_lo8 = *reinterpret_cast<const uint2*>(w_rp + (kk >> 1u));
                next_hi4 = *reinterpret_cast<const uint32_t*>(w_rp + lo_bytes + (kk >> 2u));
            }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 4u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + tid4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if ((s & 1u) == 1u) {
            const uint32_t kb = s >> 1u;
            const uint32_t r00 = bm + warp_m + gid;
            const uint32_t r01 = r00 + 8u;
            const uint32_t r10 = r00 + 16u;
            const uint32_t r11 = r10 + 8u;
            const float as00 = (!per_row_act && r00 < M) ? __ldg(act_scales + (size_t)r00 * nb + kb) : 1.0f;
            const float as01 = (!per_row_act && r01 < M) ? __ldg(act_scales + (size_t)r01 * nb + kb) : 1.0f;
            const float as10 = (!per_row_act && r10 < M) ? __ldg(act_scales + (size_t)r10 * nb + kb) : 1.0f;
            const float as11 = (!per_row_act && r11 < M) ? __ldg(act_scales + (size_t)r11 * nb + kb) : 1.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float ws0 = (c0 < N) ? f16_to_f32(__ldg(scales_f16 + (size_t)c0 * nb + kb)) : 0.0f;
                const float ws1 = (c1 < N) ? f16_to_f32(__ldg(scales_f16 + (size_t)c1 * nb + kb)) : 0.0f;
                if (per_row_act) {
                    facc[0][ni][0] = __fadd_rn(facc[0][ni][0], __fmul_rn((float)iacc[0][ni][0], ws0));
                    facc[0][ni][1] = __fadd_rn(facc[0][ni][1], __fmul_rn((float)iacc[0][ni][1], ws1));
                    facc[0][ni][2] = __fadd_rn(facc[0][ni][2], __fmul_rn((float)iacc[0][ni][2], ws0));
                    facc[0][ni][3] = __fadd_rn(facc[0][ni][3], __fmul_rn((float)iacc[0][ni][3], ws1));
                    facc[1][ni][0] = __fadd_rn(facc[1][ni][0], __fmul_rn((float)iacc[1][ni][0], ws0));
                    facc[1][ni][1] = __fadd_rn(facc[1][ni][1], __fmul_rn((float)iacc[1][ni][1], ws1));
                    facc[1][ni][2] = __fadd_rn(facc[1][ni][2], __fmul_rn((float)iacc[1][ni][2], ws0));
                    facc[1][ni][3] = __fadd_rn(facc[1][ni][3], __fmul_rn((float)iacc[1][ni][3], ws1));
                } else {
                    facc[0][ni][0] = __fadd_rn(facc[0][ni][0], __fmul_rn(__fmul_rn((float)iacc[0][ni][0], as00), ws0));
                    facc[0][ni][1] = __fadd_rn(facc[0][ni][1], __fmul_rn(__fmul_rn((float)iacc[0][ni][1], as00), ws1));
                    facc[0][ni][2] = __fadd_rn(facc[0][ni][2], __fmul_rn(__fmul_rn((float)iacc[0][ni][2], as01), ws0));
                    facc[0][ni][3] = __fadd_rn(facc[0][ni][3], __fmul_rn(__fmul_rn((float)iacc[0][ni][3], as01), ws1));
                    facc[1][ni][0] = __fadd_rn(facc[1][ni][0], __fmul_rn(__fmul_rn((float)iacc[1][ni][0], as10), ws0));
                    facc[1][ni][1] = __fadd_rn(facc[1][ni][1], __fmul_rn(__fmul_rn((float)iacc[1][ni][1], as10), ws1));
                    facc[1][ni][2] = __fadd_rn(facc[1][ni][2], __fmul_rn(__fmul_rn((float)iacc[1][ni][2], as11), ws0));
                    facc[1][ni][3] = __fadd_rn(facc[1][ni][3], __fmul_rn(__fmul_rn((float)iacc[1][ni][3], as11), ws1));
                }
                iacc[0][ni][0] = iacc[0][ni][1] = iacc[0][ni][2] = iacc[0][ni][3] = 0;
                iacc[1][ni][0] = iacc[1][ni][1] = iacc[1][ni][2] = iacc[1][ni][3] = 0;
            }
        }
        if (has_next) {
            store_unpacked_w(cur ^ 1u, next_lo8, next_hi4);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float rs0 = (per_row_act && r0 < M) ? __ldg(act_scales + r0) : 1.0f;
        const float rs1 = (per_row_act && r1 < M) ? __ldg(act_scales + r1) : 1.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) store_out_elem(out_C, (size_t)r0 * N + c0, per_row_act ? __fmul_rn(facc[mi][ni][0], rs0) : facc[mi][ni][0], bf16_out);
                if (c1 < N) store_out_elem(out_C, (size_t)r0 * N + c1, per_row_act ? __fmul_rn(facc[mi][ni][1], rs0) : facc[mi][ni][1], bf16_out);
            }
            if (r1 < M) {
                if (c0 < N) store_out_elem(out_C, (size_t)r1 * N + c0, per_row_act ? __fmul_rn(facc[mi][ni][2], rs1) : facc[mi][ni][2], bf16_out);
                if (c1 < N) store_out_elem(out_C, (size_t)r1 * N + c1, per_row_act ? __fmul_rn(facc[mi][ni][3], rs1) : facc[mi][ni][3], bf16_out);
            }
        }
    }
}

static __device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t)(b & 0x80u) << 24u;
    const uint32_t exp = (b >> 3u) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        const float v = (float)mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(0x7FC00000u);
    const uint32_t f_exp = (exp + 120u) << 23u;
    const uint32_t f_mant = mant << 20u;
    return __uint_as_float(sign | f_exp | f_mant);
}

static __device__ __forceinline__ float2 reset_e2m1x2_to_f32x2(uint32_t nib2_byte) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
    uint32_t h2_bits;
    uint16_t tmp = (uint16_t)nib2_byte;
    asm("{ .reg .b8 b0, b1;\n\t"
        "  mov.b16 {b0, b1}, %1;\n\t"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(h2_bits) : "h"(tmp));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
#else
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(LUT[nib2_byte & 0xFu], LUT[(nib2_byte >> 4u) & 0xFu]);
#endif
}

template <int MAX_M>
static __device__ __forceinline__ void reset_nvfp4r_decode_impl(
    const float* __restrict__ X_f32,
    const uint8_t* __restrict__ w_e2m1_packed,
    const uint8_t* __restrict__ w_e4m3,
    float global_scale,
    float* __restrict__ out_Y,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blk16 = K >> 4u;
    const uint8_t* wrow = w_e2m1_packed + (size_t)n * (K >> 1u);
    const uint8_t* srow = w_e4m3 + (size_t)n * n_blk16;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t blk = lane; blk < n_blk16; blk += 32u) {
        const float sc = e4m3fn_to_f32(srow[blk]);
        const uint2 pk = *reinterpret_cast<const uint2*>(wrow + (size_t)blk * 8u);
        const uint32_t k0 = blk << 4u;
        const float2 w01  = reset_e2m1x2_to_f32x2((pk.x >>  0u) & 0xFFu);
        const float2 w23  = reset_e2m1x2_to_f32x2((pk.x >>  8u) & 0xFFu);
        const float2 w45  = reset_e2m1x2_to_f32x2((pk.x >> 16u) & 0xFFu);
        const float2 w67  = reset_e2m1x2_to_f32x2((pk.x >> 24u) & 0xFFu);
        const float2 w89  = reset_e2m1x2_to_f32x2((pk.y >>  0u) & 0xFFu);
        const float2 w101 = reset_e2m1x2_to_f32x2((pk.y >>  8u) & 0xFFu);
        const float2 w123 = reset_e2m1x2_to_f32x2((pk.y >> 16u) & 0xFFu);
        const float2 w145 = reset_e2m1x2_to_f32x2((pk.y >> 24u) & 0xFFu);

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < M) {
                const float4* xp = reinterpret_cast<const float4*>(X_f32 + (size_t)m * K + k0);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                float dot = 0.0f;
                dot = fmaf(x0.x, w01.x,  dot); dot = fmaf(x0.y, w01.y,  dot);
                dot = fmaf(x0.z, w23.x,  dot); dot = fmaf(x0.w, w23.y,  dot);
                dot = fmaf(x1.x, w45.x,  dot); dot = fmaf(x1.y, w45.y,  dot);
                dot = fmaf(x1.z, w67.x,  dot); dot = fmaf(x1.w, w67.y,  dot);
                dot = fmaf(x2.x, w89.x,  dot); dot = fmaf(x2.y, w89.y,  dot);
                dot = fmaf(x2.z, w101.x, dot); dot = fmaf(x2.w, w101.y, dot);
                dot = fmaf(x3.x, w123.x, dot); dot = fmaf(x3.y, w123.y, dot);
                dot = fmaf(x3.z, w145.x, dot); dot = fmaf(x3.w, w145.y, dot);
                acc[m] = fmaf(dot, sc, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0u) out_Y[(size_t)m * N + n] = v * global_scale;
        }
    }
}

// ReSET small-M CUDA-core nvfp4r decode operating directly on qmmf's packed NVFP4 layout:
//   codes  [npad/64][K/64][8][32][2] u32 (uint2 per lane, +0 B wire/VRAM)
//   scales [npad/64][K/64][64][4]    u8  (E4M3FN per 16-elem K block)
// Zero SMEM, zero barriers, zero spills, native sm_121a cvt.rn.f16x2.e2m1x2.
template <int MAX_M, bool F32>
static __device__ __forceinline__ void qmmf_reset_nvfp4r_tile(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w,
    const uint8_t* __restrict__ bs,
    float scale,
    void* __restrict__ out,
    int M, int N, int K, int ldx, uint32_t tile16) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_in_j = lane >> 2u;
    const uint32_t sub = lane & 3u;
    const uint32_t t = tile16 >> 2u;
    const uint32_t j = ((tile16 & 3u) << 1u) + warp;
    const uint32_t row_in_t = (j << 3u) + row_in_j;
    const uint32_t row = (t << 6u) + row_in_t;
    const uint32_t KG = (uint32_t)K >> 6u;

    float acc[MAX_M];
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w);
    const uint32_t* bs_u32 = reinterpret_cast<const uint32_t*>(bs);

    for (uint32_t g = 0u; g < KG; ++g) {
        const size_t tg = (size_t)t * (size_t)KG + (size_t)g;
        const uint2 u = __ldg(w_u2 + (tg * 8u + (size_t)j) * 32u + (size_t)lane);
        const uint32_t sc4 = __ldg(bs_u32 + tg * 64u + (size_t)row_in_t);
        const uint32_t k0 = (g << 6u) + (sub << 1u);

        // kt = 0: u.x bytes 0, 2 -> offsets +0,+8 and +1,+9
        {
            const float sc = e4m3fn_to_f32((uint8_t)(sc4 & 0xFFu));
            const float2 w08 = reset_e2m1x2_to_f32x2(u.x & 0xFFu);
            const float2 w19 = reset_e2m1x2_to_f32x2((u.x >> 16u) & 0xFFu);
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < M) {
                    const __nv_bfloat16* xr = x + (size_t)r * (size_t)ldx + k0;
                    const uint32_t xv0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                    const uint32_t xv1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                    float dot = __uint_as_float((xv0 & 0xFFFFu) << 16u) * w08.x;
                    dot = fmaf(__uint_as_float(xv0 & 0xFFFF0000u), w19.x, dot);
                    dot = fmaf(__uint_as_float((xv1 & 0xFFFFu) << 16u), w08.y, dot);
                    dot = fmaf(__uint_as_float(xv1 & 0xFFFF0000u), w19.y, dot);
                    acc[r] = fmaf(dot, sc, acc[r]);
                }
            }
        }
        // kt = 1: u.x bytes 1, 3 -> offsets +16,+24 and +17,+25
        {
            const float sc = e4m3fn_to_f32((uint8_t)((sc4 >> 8u) & 0xFFu));
            const float2 w08 = reset_e2m1x2_to_f32x2((u.x >> 8u) & 0xFFu);
            const float2 w19 = reset_e2m1x2_to_f32x2((u.x >> 24u) & 0xFFu);
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < M) {
                    const __nv_bfloat16* xr = x + (size_t)r * (size_t)ldx + k0 + 16u;
                    const uint32_t xv0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                    const uint32_t xv1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                    float dot = __uint_as_float((xv0 & 0xFFFFu) << 16u) * w08.x;
                    dot = fmaf(__uint_as_float(xv0 & 0xFFFF0000u), w19.x, dot);
                    dot = fmaf(__uint_as_float((xv1 & 0xFFFFu) << 16u), w08.y, dot);
                    dot = fmaf(__uint_as_float(xv1 & 0xFFFF0000u), w19.y, dot);
                    acc[r] = fmaf(dot, sc, acc[r]);
                }
            }
        }
        // kt = 2: u.y bytes 0, 2 -> offsets +32,+40 and +33,+41
        {
            const float sc = e4m3fn_to_f32((uint8_t)((sc4 >> 16u) & 0xFFu));
            const float2 w08 = reset_e2m1x2_to_f32x2(u.y & 0xFFu);
            const float2 w19 = reset_e2m1x2_to_f32x2((u.y >> 16u) & 0xFFu);
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < M) {
                    const __nv_bfloat16* xr = x + (size_t)r * (size_t)ldx + k0 + 32u;
                    const uint32_t xv0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                    const uint32_t xv1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                    float dot = __uint_as_float((xv0 & 0xFFFFu) << 16u) * w08.x;
                    dot = fmaf(__uint_as_float(xv0 & 0xFFFF0000u), w19.x, dot);
                    dot = fmaf(__uint_as_float((xv1 & 0xFFFFu) << 16u), w08.y, dot);
                    dot = fmaf(__uint_as_float(xv1 & 0xFFFF0000u), w19.y, dot);
                    acc[r] = fmaf(dot, sc, acc[r]);
                }
            }
        }
        // kt = 3: u.y bytes 1, 3 -> offsets +48,+56 and +49,+57
        {
            const float sc = e4m3fn_to_f32((uint8_t)((sc4 >> 24u) & 0xFFu));
            const float2 w08 = reset_e2m1x2_to_f32x2((u.y >> 8u) & 0xFFu);
            const float2 w19 = reset_e2m1x2_to_f32x2((u.y >> 24u) & 0xFFu);
#pragma unroll
            for (int r = 0; r < MAX_M; ++r) {
                if (r < M) {
                    const __nv_bfloat16* xr = x + (size_t)r * (size_t)ldx + k0 + 48u;
                    const uint32_t xv0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                    const uint32_t xv1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                    float dot = __uint_as_float((xv0 & 0xFFFFu) << 16u) * w08.x;
                    dot = fmaf(__uint_as_float(xv0 & 0xFFFF0000u), w19.x, dot);
                    dot = fmaf(__uint_as_float((xv1 & 0xFFFFu) << 16u), w08.y, dot);
                    dot = fmaf(__uint_as_float(xv1 & 0xFFFF0000u), w19.y, dot);
                    acc[r] = fmaf(dot, sc, acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
        if (r < M) {
            float v = acc[r];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            if (sub == 0u && row < (uint32_t)N) {
                v *= scale;
                const size_t idx = (size_t)r * (size_t)N + (size_t)row;
                if constexpr (F32) {
                    reinterpret_cast<float*>(out)[idx] = v;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

struct ResetManyPart {
    const unsigned char* codes;
    const uint8_t* scales;
    void* out;
    float scale;
    int n, npad, tiles;
};
struct ResetManyParts {
    ResetManyPart p[4];
    int count;
};
static_assert(sizeof(ResetManyPart) == 40 && sizeof(ResetManyParts) == 168, "reset grouped launch ABI");

template <int MAX_M>
static __device__ __forceinline__ void qmmf_reset_nvfp4r_many_impl(
    const __nv_bfloat16* __restrict__ x,
    ResetManyParts parts,
    int M, int K, int ldx) {
    int local_tile = (int)blockIdx.x;
    const ResetManyPart* sel = nullptr;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < parts.count && sel == nullptr) {
            if (local_tile < parts.p[i].tiles) {
                sel = &parts.p[i];
            } else {
                local_tile -= parts.p[i].tiles;
            }
        }
    }
    if (sel == nullptr) return;
    qmmf_reset_nvfp4r_tile<MAX_M, false>(
        x, sel->codes, sel->scales, sel->scale, sel->out, M, sel->n, K, ldx, (uint32_t)local_tile);
}

} // namespace tf_sioq_v098

extern "C" {

__global__ void __launch_bounds__(128) tf_sioq_hi6_lut64_decode_m1(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<1, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_lut64_decode_m4(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<4, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_lut64_decode_m8(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<8, true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(256) tf_sioq_hi6_lut64_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_prefill_impl<true>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

// Uniform HI6 (tier=23, scale_mode=12) sm_121a/sm_80+ kernels (0-ULP, 0 B spills).
__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m1(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<1, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m4(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<4, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m8(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_decode_impl<8, false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

__global__ void __launch_bounds__(256) tf_sioq_hi6_unif_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes,
    const uint8_t* __restrict__ hi_scales_packed,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::hi6_prefill_impl<false>(act_i8, act_scales_blk128, hi6_codes, hi_scales_packed, out_C, M, N, K, 0u);
}

// Qwen4 flagged HI6 entries: flags bit 0 = per-row act_scale (act_mode=2 i8_rot), bit 1 = BF16 output.
#define TF_SIOQ_HI6_Q4_DEC(NAME, MAX_M, LUT) \
__global__ void __launch_bounds__(128) NAME( \
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales, \
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed, \
    void* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K, uint32_t flags) { \
    tf_sioq_v098::hi6_decode_impl<MAX_M, LUT>(act_i8, act_scales, hi6_codes, hi_scales_packed, out_C, M, N, K, flags); \
}

TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_lut64_q4_decode_m1, 1, true)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_lut64_q4_decode_m4, 4, true)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_lut64_q4_decode_m8, 8, true)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_unif_q4_decode_m1,  1, false)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_unif_q4_decode_m4,  4, false)
TF_SIOQ_HI6_Q4_DEC(tf_sioq_hi6_unif_q4_decode_m8,  8, false)
#undef TF_SIOQ_HI6_Q4_DEC

__global__ void __launch_bounds__(256) tf_sioq_hi6_lut64_q4_prefill(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    void* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
    tf_sioq_v098::hi6_prefill_impl<true>(act_i8, act_scales, hi6_codes, hi_scales_packed, out_C, M, N, K, flags);
}

__global__ void __launch_bounds__(256) tf_sioq_hi6_unif_q4_prefill(
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hi6_codes, const uint8_t* __restrict__ hi_scales_packed,
    void* __restrict__ out_C, uint32_t M, uint32_t N, uint32_t K, uint32_t flags) {
    tf_sioq_v098::hi6_prefill_impl<false>(act_i8, act_scales, hi6_codes, hi_scales_packed, out_C, M, N, K, flags);
}

// Fused RMSNorm + Signed FWHT-128 + Per-blk128 Symmetric INT8 Quant (Grid: M, Block: 128).
// flags: bit 0 = use norm_w, bit 1 = use rot_signs.
__global__ void __launch_bounds__(128) tf_sioq_rmsnorm_fwht128_quant_i8_blk128(
    const float* __restrict__ x_in,
    const float* __restrict__ norm_w,
    const float* __restrict__ rot_signs,
    float eps,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_blk128,
    uint32_t M, uint32_t K, uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_nw = (flags & 1u) != 0u;
    const bool use_rs = (flags & 2u) != 0u;
    const float* x_row = x_in + (size_t)row * K;
    int8_t* q_row = act_i8 + (size_t)row * K;
    float* s_row = act_scales_blk128 + (size_t)row * nb;

    float ss = 0.0f;
    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        const float4 xv = *reinterpret_cast<const float4*>(x_row + off);
        ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);

    __shared__ float sm_ss[4];
    if (lane == 0u) sm_ss[warp] = ss;
    __syncthreads();
    const float total_ss = (sm_ss[0] + sm_ss[1]) + (sm_ss[2] + sm_ss[3]);
    const float inv_rms = 1.0f / sqrtf(total_ss / (float)K + eps);

    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<const float4*>(x_row + off);
        if (use_nw) {
            const float4 nw = *reinterpret_cast<const float4*>(norm_w + off);
            v.x *= nw.x; v.y *= nw.y; v.z *= nw.z; v.w *= nw.w;
        }
        v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        fwht128_exact_simd4(v, lane);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        if (lane == 0u) s_row[kb] = sc;
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_rint_i8(v.x * inv_sc), clamp_rint_i8(v.y * inv_sc),
            clamp_rint_i8(v.z * inv_sc), clamp_rint_i8(v.w * inv_sc));
    }
}

// Signed FWHT-128 + Symmetric INT8 Quant (act_mode=3 blk128, Grid: M, Block: 128).
// flags: bit 0 = use rot_signs, bit 1 = x_is_f32 (else bf16), bit 2 = apply fwht128.
__global__ void __launch_bounds__(128) tf_sioq_fwht128_quant_i8_blk128(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_blk128,
    uint32_t M, uint32_t K, uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_rs = (flags & 1u) != 0u;
    const bool x_is_f32 = (flags & 2u) != 0u;
    const bool use_fwht = (flags & 4u) != 0u;
    const char* x_row = reinterpret_cast<const char*>(x_in) + (size_t)row * K * (x_is_f32 ? 4u : 2u);
    int8_t* q_row = act_i8 + (size_t)row * K;
    float* s_row = act_scales_blk128 + (size_t)row * nb;

    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x_f4(x_row, off, x_is_f32);
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        if (use_fwht) fwht128_exact_simd4(v, lane);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        if (lane == 0u) s_row[kb] = sc;
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_rint_i8(v.x * inv_sc), clamp_rint_i8(v.y * inv_sc),
            clamp_rint_i8(v.z * inv_sc), clamp_rint_i8(v.w * inv_sc));
    }
}

// Signed FWHT-128 + Per-Row Symmetric INT8 Quant (act_mode=2 i8_rot, Grid: M, Block: 128).
// flags: bit 0 = use rot_signs, bit 1 = x_is_f32 (else bf16), bit 2 = apply fwht128.
__global__ void __launch_bounds__(128) tf_sioq_fwht128_quant_i8_row(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_row,
    uint32_t M, uint32_t K, uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_rs = (flags & 1u) != 0u;
    const bool x_is_f32 = (flags & 2u) != 0u;
    const bool use_fwht = (flags & 4u) != 0u;
    const char* x_row = reinterpret_cast<const char*>(x_in) + (size_t)row * K * (x_is_f32 ? 4u : 2u);
    int8_t* q_row = act_i8 + (size_t)row * K;

    float lmax = 0.0f;
    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x_f4(x_row, off, x_is_f32);
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        if (use_fwht) fwht128_exact_simd4(v, lane);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 16));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 8));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 4));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 2));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));

    __shared__ float sm_max[4];
    if (lane == 0u) sm_max[warp] = lmax;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (threadIdx.x == 0u) act_scales_row[row] = sc;

    for (uint32_t kb = warp; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x_f4(x_row, off, x_is_f32);
        if (use_rs) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
        }
        if (use_fwht) fwht128_exact_simd4(v, lane);
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_rint_i8(v.x * inv_sc), clamp_rint_i8(v.y * inv_sc),
            clamp_rint_i8(v.z * inv_sc), clamp_rint_i8(v.w * inv_sc));
    }
}

// Generalized Signed FWHT-{128..4096} + Per-128-Block Symmetric INT8 Quant (act_mode=3 blk128).
// Supports arbitrary input stride `ldx`, ROT_NONE/ROT_H128/ROT_HWIDE, and exact TP linearity padding
// via `[blk_lo, blk_lo + out_k)` window with active input `[valid_lo, valid_hi)`.
// Matches `metal_sioq_hi.zig:q4_hi_rot_x` Sylvester butterfly order.
// Grid: (out_k / eff_rw, M, 1), Block: (128, 1, 1).
// flags: bit 0 = use rot_signs, bit 1 = x_is_f32 (else bf16), bit 2 = apply fwht.
__global__ void __launch_bounds__(128) tf_sioq_fwht_wide_quant_i8_blk128(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_blk128,
    uint32_t M, uint32_t ldx, uint32_t out_k,
    uint32_t rot_width, uint32_t blk_lo, uint32_t valid_lo, uint32_t valid_hi,
    uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t rw = (rot_width > 128u) ? rot_width : 128u;
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t c0 = blk * rw;
    if (row >= M || rw > 4096u || (rw & (rw - 1u)) != 0u || c0 + rw > out_k) return;

    const bool use_rs = (flags & 1u) != 0u;
    const bool x_is_f32 = (flags & 2u) != 0u;
    const bool use_fwht = (flags & 4u) != 0u;
    const char* x_row = reinterpret_cast<const char*>(x_in) + (size_t)row * (size_t)ldx * (x_is_f32 ? 4u : 2u);

    __shared__ float tg[4096];
    __shared__ float sm_max[4];

    for (uint32_t i = tid; i < rw; i += 128u) {
        const uint32_t gc = blk_lo + c0 + i;
        float v = 0.0f;
        if (gc >= valid_lo && gc < valid_hi) {
            const uint32_t loc = gc - valid_lo;
            v = x_is_f32
                ? reinterpret_cast<const float*>(x_row)[loc]
                : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_row)[loc]);
        }
        if (use_rs) v *= rot_signs[gc];
        tg[i] = v;
    }
    __syncthreads();

    if (use_fwht) {
        const uint32_t half_w = rw >> 1u;
        for (uint32_t len = 1u; len < rw; len <<= 1u) {
            const uint32_t mask = len - 1u;
            for (uint32_t p = tid; p < half_w; p += 128u) {
                const uint32_t g = p / len;
                const uint32_t o = p & mask;
                const uint32_t i0 = (g * (len << 1u)) + o;
                const uint32_t i1 = i0 + len;
                const float x0 = tg[i0];
                const float x1 = tg[i1];
                tg[i0] = x0 + x1;
                tg[i1] = x0 - x1;
            }
            __syncthreads();
        }
    }

    const float inv_sq = !use_fwht ? 1.0f : ((rw == 128u) ? 0.088388347648318443f : (1.0f / sqrtf((float)rw)));
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nb_out = out_k >> 7u;
    const uint32_t n_sb = rw >> 7u;
    int8_t* q_row = act_i8 + (size_t)row * (size_t)out_k + c0;
    float* s_row = act_scales_blk128 + (size_t)row * (size_t)nb_out + (c0 >> 7u);

    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        const float v = tg[(sb << 7u) + tid] * inv_sq;
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        if (lane == 0u) sm_max[warp] = amax;
        __syncthreads();
        const float bmax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float sc = (bmax > 1e-12f) ? (bmax / 127.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        if (tid == 0u) s_row[sb] = sc;
        q_row[(sb << 7u) + tid] = clamp_rint_i8(v * inv_sc);
        __syncthreads();
    }
}

// Generalized Signed FWHT-{128..4096} + Per-Row Symmetric INT8 Quant (act_mode=2 i8_rot).
// Grid: (M, 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) tf_sioq_fwht_wide_quant_i8_row(
    const void* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scales_row,
    uint32_t M, uint32_t ldx, uint32_t out_k,
    uint32_t rot_width, uint32_t blk_lo, uint32_t valid_lo, uint32_t valid_hi,
    uint32_t flags) {
    using namespace tf_sioq_v098;
    const uint32_t rw = (rot_width > 128u) ? rot_width : 128u;
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (row >= M || rw > 4096u || (rw & (rw - 1u)) != 0u || out_k == 0u || (out_k % rw) != 0u) return;

    const bool use_rs = (flags & 1u) != 0u;
    const bool x_is_f32 = (flags & 2u) != 0u;
    const bool use_fwht = (flags & 4u) != 0u;
    const float inv_sq = !use_fwht ? 1.0f : ((rw == 128u) ? 0.088388347648318443f : (1.0f / sqrtf((float)rw)));
    const char* x_row = reinterpret_cast<const char*>(x_in) + (size_t)row * (size_t)ldx * (x_is_f32 ? 4u : 2u);
    int8_t* q_row = act_i8 + (size_t)row * (size_t)out_k;
    const uint32_t half_w = rw >> 1u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ float tg[4096];
    __shared__ float sm_max[4];

    float rmax = 0.0f;
    for (uint32_t c0 = 0u; c0 < out_k; c0 += rw) {
        for (uint32_t i = tid; i < rw; i += 128u) {
            const uint32_t gc = blk_lo + c0 + i;
            float v = 0.0f;
            if (gc >= valid_lo && gc < valid_hi) {
                const uint32_t loc = gc - valid_lo;
                v = x_is_f32
                    ? reinterpret_cast<const float*>(x_row)[loc]
                    : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_row)[loc]);
            }
            if (use_rs) v *= rot_signs[gc];
            tg[i] = v;
        }
        __syncthreads();
        if (use_fwht) {
            for (uint32_t len = 1u; len < rw; len <<= 1u) {
                const uint32_t mask = len - 1u;
                for (uint32_t p = tid; p < half_w; p += 128u) {
                    const uint32_t g = p / len;
                    const uint32_t o = p & mask;
                    const uint32_t i0 = (g * (len << 1u)) + o;
                    const uint32_t i1 = i0 + len;
                    const float x0 = tg[i0];
                    const float x1 = tg[i1];
                    tg[i0] = x0 + x1;
                    tg[i1] = x0 - x1;
                }
                __syncthreads();
            }
        }
        for (uint32_t i = tid; i < rw; i += 128u) {
            rmax = fmaxf(rmax, fabsf(tg[i] * inv_sq));
        }
        __syncthreads();
    }

    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 16));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
    if (lane == 0u) sm_max[warp] = rmax;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) act_scales_row[row] = sc;

    for (uint32_t c0 = 0u; c0 < out_k; c0 += rw) {
        for (uint32_t i = tid; i < rw; i += 128u) {
            const uint32_t gc = blk_lo + c0 + i;
            float v = 0.0f;
            if (gc >= valid_lo && gc < valid_hi) {
                const uint32_t loc = gc - valid_lo;
                v = x_is_f32
                    ? reinterpret_cast<const float*>(x_row)[loc]
                    : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_row)[loc]);
            }
            if (use_rs) v *= rot_signs[gc];
            tg[i] = v;
        }
        __syncthreads();
        if (use_fwht) {
            for (uint32_t len = 1u; len < rw; len <<= 1u) {
                const uint32_t mask = len - 1u;
                for (uint32_t p = tid; p < half_w; p += 128u) {
                    const uint32_t g = p / len;
                    const uint32_t o = p & mask;
                    const uint32_t i0 = (g * (len << 1u)) + o;
                    const uint32_t i1 = i0 + len;
                    const float x0 = tg[i0];
                    const float x1 = tg[i1];
                    tg[i0] = x0 + x1;
                    tg[i1] = x0 - x1;
                }
                __syncthreads();
            }
        }
        for (uint32_t i = tid; i < rw; i += 128u) {
            q_row[c0 + i] = clamp_rint_i8((tg[i] * inv_sq) * inv_sc);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128) tf_sioq_reset_nvfp4r_decode_m1(
    const float* __restrict__ X_f32, const uint8_t* __restrict__ w_e2m1, const uint8_t* __restrict__ w_e4m3,
    float global_scale, float* __restrict__ out_Y, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::reset_nvfp4r_decode_impl<1>(X_f32, w_e2m1, w_e4m3, global_scale, out_Y, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_reset_nvfp4r_decode_m2(
    const float* __restrict__ X_f32, const uint8_t* __restrict__ w_e2m1, const uint8_t* __restrict__ w_e4m3,
    float global_scale, float* __restrict__ out_Y, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::reset_nvfp4r_decode_impl<2>(X_f32, w_e2m1, w_e4m3, global_scale, out_Y, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_reset_nvfp4r_decode_m4(
    const float* __restrict__ X_f32, const uint8_t* __restrict__ w_e2m1, const uint8_t* __restrict__ w_e4m3,
    float global_scale, float* __restrict__ out_Y, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::reset_nvfp4r_decode_impl<4>(X_f32, w_e2m1, w_e4m3, global_scale, out_Y, M, N, K);
}

__global__ void __launch_bounds__(128) tf_sioq_reset_nvfp4r_decode_m8(
    const float* __restrict__ X_f32, const uint8_t* __restrict__ w_e2m1, const uint8_t* __restrict__ w_e4m3,
    float global_scale, float* __restrict__ out_Y, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_v098::reset_nvfp4r_decode_impl<8>(X_f32, w_e2m1, w_e4m3, global_scale, out_Y, M, N, K);
}

#define TF_QMMF_RESET_NVFP4R(NAME, MAX_M, F32) \
__global__ void __launch_bounds__(64) NAME( \
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
    float scale, void* __restrict__ out, int M, int N, int K, int ldx) { \
    tf_sioq_v098::qmmf_reset_nvfp4r_tile<MAX_M, F32>(x, w, bs, scale, out, M, N, K, ldx, blockIdx.x); \
}

TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_bf16_m1, 1, false)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_bf16_m2, 2, false)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_bf16_m4, 4, false)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_bf16_m8, 8, false)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_f32_m1,  1, true)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_f32_m2,  2, true)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_f32_m4,  4, true)
TF_QMMF_RESET_NVFP4R(tf_qmmf_reset_nvfp4r_f32_m8,  8, true)
#undef TF_QMMF_RESET_NVFP4R

#define TF_QMMF_RESET_NVFP4R_MANY(NAME, MAX_M) \
__global__ void __launch_bounds__(64) NAME( \
    const __nv_bfloat16* __restrict__ x, tf_sioq_v098::ResetManyParts parts, int M, int K, int ldx) { \
    tf_sioq_v098::qmmf_reset_nvfp4r_many_impl<MAX_M>(x, parts, M, K, ldx); \
}

TF_QMMF_RESET_NVFP4R_MANY(tf_qmmf_reset_nvfp4r_many_m1, 1)
TF_QMMF_RESET_NVFP4R_MANY(tf_qmmf_reset_nvfp4r_many_m2, 2)
TF_QMMF_RESET_NVFP4R_MANY(tf_qmmf_reset_nvfp4r_many_m4, 4)
TF_QMMF_RESET_NVFP4R_MANY(tf_qmmf_reset_nvfp4r_many_m8, 8)
#undef TF_QMMF_RESET_NVFP4R_MANY

// SiOQ v0.9.8 STEPQuant + LeapQuant DAMP GDN recurrent-state quantization (TF_QWEN4_GDN_STEPQUANT=1).
// Grid: (NV, rows, 1), Block: 128 (4 warps of 32). Zero spills.
__global__ void __launch_bounds__(128) qwen4_gdn_stepquant_f32(
    float* __restrict__ states,
    int NV, int rows, int base_bits, unsigned long long state_stride_floats) {
    const int h = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    if (h >= NV || r >= rows) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* S = states + (size_t)r * (size_t)state_stride_floats + (size_t)h * (128u * 128u);

    __shared__ float sh_col_scale[128];
    __shared__ float sh_inv_col[128];
    __shared__ float sh_p1[4];
    __shared__ float sh_p2[4];
    __shared__ int   sh_nz[4];
    __shared__ float sh_meta[4];

    // Pass 1: Column j = tid RMS across 128 rows.
    float col_ss = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float v = S[i * 128 + tid];
        col_ss += v * v;
    }
    const float rms = sqrtf(col_ss * (1.0f / 128.0f));
    const int is_nz = (rms > 1e-12f) ? 1 : 0;
    const float lg = is_nz ? logf(rms) : 0.0f;

    float w_lg = lg;
    int w_nz = is_nz;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_lg += __shfl_xor_sync(0xFFFFFFFFu, w_lg, off);
        w_nz += __shfl_xor_sync(0xFFFFFFFFu, w_nz, off);
    }
    if (lane == 0) {
        sh_p1[warp] = w_lg;
        sh_nz[warp] = w_nz;
    }
    __syncthreads();

    if (tid == 0) {
        const int t_nz = sh_nz[0] + sh_nz[1] + sh_nz[2] + sh_nz[3];
        const float t_lg = sh_p1[0] + sh_p1[1] + sh_p1[2] + sh_p1[3];
        sh_meta[0] = (t_nz > 0) ? expf(t_lg / (float)t_nz) : 0.0f;
    }
    __syncthreads();

    const float geo = sh_meta[0];
    if (geo <= 0.0f) return;

    float c_j = is_nz ? sqrtf(rms / geo) : 1.0f;
    if (c_j < 0.125f) c_j = 0.125f;
    if (c_j > 8.0f) c_j = 8.0f;
    sh_col_scale[tid] = c_j;
    sh_inv_col[tid] = 1.0f / c_j;
    __syncthreads();

    // Pass 2: LeapQuant excess kurtosis on raw state.
    float* row = S + tid * 128;
    float r_s1 = 0.0f;
    for (int j = 0; j < 128; ++j) r_s1 += row[j];
    float w_s1 = r_s1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) w_s1 += __shfl_xor_sync(0xFFFFFFFFu, w_s1, off);
    if (lane == 0) sh_p1[warp] = w_s1;
    __syncthreads();
    if (tid == 0) sh_meta[1] = (sh_p1[0] + sh_p1[1] + sh_p1[2] + sh_p1[3]) * (1.0f / 16384.0f);
    __syncthreads();
    const float mean = sh_meta[1];

    float r_s2 = 0.0f, r_s4 = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const float d = row[j] - mean;
        const float d2 = d * d;
        r_s2 += d2;
        r_s4 += d2 * d2;
    }
    float w_s2 = r_s2, w_s4 = r_s4;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_s2 += __shfl_xor_sync(0xFFFFFFFFu, w_s2, off);
        w_s4 += __shfl_xor_sync(0xFFFFFFFFu, w_s4, off);
    }
    if (lane == 0) {
        sh_p1[warp] = w_s2;
        sh_p2[warp] = w_s4;
    }
    __syncthreads();

    if (tid == 0) {
        const float m2 = (sh_p1[0] + sh_p1[1] + sh_p1[2] + sh_p1[3]) * (1.0f / 16384.0f);
        const float m4 = (sh_p2[0] + sh_p2[1] + sh_p2[2] + sh_p2[3]) * (1.0f / 16384.0f);
        const float kappa = (m2 > 1e-24f) ? (m4 / (m2 * m2) - 3.0f) : 0.0f;
        const bool leap = (kappa > 12.0f);
        int eb = leap ? (base_bits + 2) : base_bits;
        if (eb < 4) eb = 4;
        if (eb > 8) eb = 8;
        sh_meta[2] = (float)((1 << (eb - 1)) - 1);
    }
    __syncthreads();

    const float qmax = sh_meta[2];

    // Pass 3: Per-row MSE-optimal clipping grid [0.80..1.00]*leap_cap + rmax.
    float rmax = 0.0f;
    float rss = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const float eq = row[j] * sh_inv_col[j];
        const float aeq = fabsf(eq);
        if (aeq > rmax) rmax = aeq;
        rss += eq * eq;
    }
    if (rmax <= 1e-20f) return;
    const float row_rms = sqrtf(rss * (1.0f / 128.0f));
    const float leap_cap = (row_rms > 1e-12f && rmax > 4.5f * row_rms) ? (4.5f * row_rms) : rmax;

    const float caps[6] = { 0.80f * leap_cap, 0.85f * leap_cap, 0.90f * leap_cap, 0.95f * leap_cap, leap_cap, rmax };
    float best_sc = rmax / qmax;
    float best_mse = 3.402823466e38f;
    for (int ai = 0; ai < 6; ++ai) {
        const float sc = caps[ai] / qmax;
        if (sc <= 1e-20f) continue;
        const float inv = 1.0f / sc;
        float mse = 0.0f;
        for (int j = 0; j < 128; ++j) {
            const float eq = row[j] * sh_inv_col[j];
            float q = rintf(eq * inv);
            if (q > qmax) q = qmax;
            if (q < -qmax) q = -qmax;
            const float diff = row[j] - (q * sc) * sh_col_scale[j];
            mse += diff * diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            best_sc = sc;
        }
    }

    const float inv_best = 1.0f / best_sc;
    for (int j = 0; j < 128; ++j) {
        const float eq = row[j] * sh_inv_col[j];
        float q = rintf(eq * inv_best);
        if (q > qmax) q = qmax;
        if (q < -qmax) q = -qmax;
        row[j] = (q * best_sc) * sh_col_scale[j];
    }
}

// High-throughput BF16 Tensor Core prefill GEMM: C[M, N] = A[M, K] * B[N, K]^T (FP32 accum, BF16 out).
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, cp.async double-buffered, G=8 L2 swizzle.
// Eliminates the scalar IEEE tf_qwen4_projection bottleneck (~75% of Qwen4 prefill on GB10).
// Requires K % 32 == 0 and 16-byte aligned A and B. Handles arbitrary M >= 1 and N >= 1.
__global__ void __launch_bounds__(256) tf_sioq_bf16_tc_prefill(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    uint32_t M, uint32_t N, uint32_t K) {
    using namespace tf_sioq_v098;
    constexpr int BM = 128, BN = 64, BK = 32, PAD = 8;
    constexpr uint32_t G = 8u;
    const uint32_t bid = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t num_in_group = G * gridDim.y;
    const uint32_t group_id = bid / num_in_group;
    const uint32_t first_n = group_id * G;
    const uint32_t group_size_n = min(gridDim.x - first_n, G);
    const uint32_t tile_m = (bid % num_in_group) / group_size_n;
    const uint32_t tile_n = first_n + (bid % group_size_n);
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t n_stages = K >> 5u; // K / 32

    __shared__ __nv_bfloat16 smA[2][BM][BK + PAD];
    __shared__ __nv_bfloat16 smB[2][BN][BK + PAD];

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;

    const uint32_t r_loc = tid >> 2u;       // 0..63
    const uint32_t c_loc = (tid & 3u) << 3; // 0, 8, 16, 24 (16B aligned)
    const bool va0 = (bm + r_loc < M);
    const bool va1 = (bm + r_loc + 64u < M);
    const bool vb  = (bn + r_loc < N);

    auto issue_load = [&](uint32_t st, uint32_t k0) {
        ptx_cp_async_16(&smA[st][r_loc][c_loc],       va0 ? (const void*)(A + (size_t)(bm + r_loc) * K + k0 + c_loc) : (const void*)A, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][c_loc], va1 ? (const void*)(A + (size_t)(bm + r_loc + 64u) * K + k0 + c_loc) : (const void*)A, va1);
        ptx_cp_async_16(&smB[st][r_loc][c_loc],       vb  ? (const void*)(B + (size_t)(bn + r_loc) * K + k0 + c_loc) : (const void*)B, vb);
        ptx_cp_async_commit();
    };

    issue_load(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        if (has_next) issue_load(cur ^ 1u, (s + 1u) << 5u);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 2u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 2u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 8u + tid4 * 2u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 8u + tid4 * 2u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][nb_off + gid][k_sub + tid4 * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][nb_off + gid][k_sub + 8u + tid4 * 2u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a_reg[mi][0]), "r"(a_reg[mi][1]), "r"(a_reg[mi][2]), "r"(a_reg[mi][3]),
                          "r"(b0), "r"(b1));
#endif
                }
            }
        }
        if (has_next) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) C[(size_t)r0 * N + c0] = __float2bfloat16_rn(acc[mi][ni][0]);
                if (c1 < N) C[(size_t)r0 * N + c1] = __float2bfloat16_rn(acc[mi][ni][1]);
            }
            if (r1 < M) {
                if (c0 < N) C[(size_t)r1 * N + c0] = __float2bfloat16_rn(acc[mi][ni][2]);
                if (c1 < N) C[(size_t)r1 * N + c1] = __float2bfloat16_rn(acc[mi][ni][3]);
            }
        }
    }
}

} // extern "C"

// ============================================================================
// Parallel-V 0-ULP bit-exact Qwen4 GDN prefill chain (last_only, rows >= 16).
// Preserves exact IEEE non-FMA rounding and warp_sum XOR butterfly (16..1) order
// matching qwen4_gdn.cu:qwen4_gdn_chain bit-for-bit across out, xs, and state_out.
// ============================================================================
namespace q4_gdn_fast {
constexpr int DK = 128, DV = 128, TAPS = 4;

static __device__ __forceinline__ float bf_rn(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
static __device__ __forceinline__ float warp_sum_rn(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
template <int N>
static __device__ __forceinline__ void warp_sum_rn_n(float (&v)[N]) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int j = 0; j < N; ++j) v[j] = __fadd_rn(v[j], __shfl_xor_sync(0xffffffffu, v[j], o));
    }
}
static __device__ __forceinline__ float sigmoidf_rn(float x) {
    const float e = expf(-fabsf(x));
    return __fdiv_rn(x < 0.0f ? e : 1.0f, __fadd_rn(1.0f, e));
}
static __device__ __forceinline__ float siluf_rn(float x) {
    const float e = expf(-fabsf(x));
    return __fdiv_rn(x < 0.0f ? __fmul_rn(x, e) : x, __fadd_rn(1.0f, e));
}
static __device__ __forceinline__ float softplusf_rn(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}
} // namespace q4_gdn_fast

extern "C" {

__global__ void __launch_bounds__(128) tf_qwen4_gdn_prep_f32(
        const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw,
        const float* __restrict__ a_log,
        const float* __restrict__ dt_bias,
        float* __restrict__ Q_out,
        float* __restrict__ K_out,
        __nv_bfloat16* __restrict__ V_out,
        float2* __restrict__ GB_out,
        int rows, int NK, int NV, int weight_flags) {
    using namespace q4_gdn_fast;
    constexpr int RB = 8;
    const int hv = blockIdx.x;
    const int ratio = NV / NK;
    const int hk = hv / ratio;
    const bool owns_qk = (hv % ratio) == 0;
    const int r_base = blockIdx.y * RB;
    if (r_base >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int cv = 2 * NK * DK + hv * DV + tid;
    const int cq = hk * DK + tid;
    const int ck = NK * DK + hk * DK + tid;
    auto lw = [&](int ch, int tap) -> float {
        return (weight_flags & 1) ? static_cast<const float*>(cw)[ch * TAPS + tap]
                                  : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[ch * TAPS + tap]);
    };
    auto lx = [&](int ch, int at) -> float {
        return at < 3 ? __bfloat162float(cs[(size_t)at * C + ch])
                      : __bfloat162float(P[(size_t)(at - 3) * PW + ch]);
    };
    const float wv0 = lw(cv, 0), wv1 = lw(cv, 1), wv2 = lw(cv, 2), wv3 = lw(cv, 3);
    float wq0 = 0, wq1 = 0, wq2 = 0, wq3 = 0, wk0 = 0, wk1 = 0, wk2 = 0, wk3 = 0;
    if (owns_qk) {
        wq0 = lw(cq, 0); wq1 = lw(cq, 1); wq2 = lw(cq, 2); wq3 = lw(cq, 3);
        wk0 = lw(ck, 0); wk1 = lw(ck, 1); wk2 = lw(ck, 2); wk3 = lw(ck, 3);
    }
    float v0 = lx(cv, r_base + 0), v1 = lx(cv, r_base + 1), v2 = lx(cv, r_base + 2);
    float q0 = 0, q1 = 0, q2 = 0, k0 = 0, k1 = 0, k2 = 0;
    if (owns_qk) {
        q0 = lx(cq, r_base + 0); q1 = lx(cq, r_base + 1); q2 = lx(cq, r_base + 2);
        k0 = lx(ck, r_base + 0); k1 = lx(ck, r_base + 1); k2 = lx(ck, r_base + 2);
    }
    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_h = dt_bias[hv];
    const float inv_sqrt_dk = __fdiv_rn(1.0f, __fsqrt_rn((float)DK));
    __shared__ float sq[DK], sk[DK];
    const int n_end = min(RB, rows - r_base);
    for (int ri = 0; ri < n_end; ++ri) {
        const int r = r_base + ri;
        const float v3 = __bfloat162float(P[(size_t)r * PW + cv]);
        float av = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(wv0, v0), __fmul_rn(wv1, v1)), __fmul_rn(wv2, v2)), __fmul_rn(wv3, v3));
        if (weight_flags & 8) av = bf_rn(av);
        V_out[((size_t)hv * rows + r) * DV + tid] = __float2bfloat16_rn(siluf_rn(av));
        v0 = v1; v1 = v2; v2 = v3;
        if (owns_qk) {
            const float q3 = __bfloat162float(P[(size_t)r * PW + cq]);
            const float k3 = __bfloat162float(P[(size_t)r * PW + ck]);
            float aq = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(wq0, q0), __fmul_rn(wq1, q1)), __fmul_rn(wq2, q2)), __fmul_rn(wq3, q3));
            float ak = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(wk0, k0), __fmul_rn(wk1, k1)), __fmul_rn(wk2, k2)), __fmul_rn(wk3, k3));
            if (weight_flags & 8) { aq = bf_rn(aq); ak = bf_rn(ak); }
            sq[tid] = bf_rn(siluf_rn(aq));
            sk[tid] = bf_rn(siluf_rn(ak));
            q0 = q1; q1 = q2; q2 = q3;
            k0 = k1; k1 = k2; k2 = k3;
        }
        if (tid == 0) {
            const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
            const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
            GB_out[(size_t)hv * rows + r] = make_float2(
                expf(__fmul_rn(neg_exp_a, softplusf_rn(__fadd_rn(a, dt_h)))),
                bf_rn(sigmoidf_rn(b)));
        }
        if (owns_qk) {
            __syncthreads();
            if (warp < 2) {
                float* x = (warp == 0) ? sq : sk;
                float* dst = (warp == 0) ? (Q_out + ((size_t)hk * rows + r) * DK) : (K_out + ((size_t)hk * rows + r) * DK);
                float v4[4], ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v4[i] = x[lane * 4 + i];
                    ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
                }
                ss = warp_sum_rn(ss);
                float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
                if (warp == 0) inv = __fmul_rn(inv, inv_sqrt_dk);
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __fmul_rn(v4[i], inv);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128) tf_qwen4_gdn_recur_vsplit4_rpw8(
        const float* __restrict__ Q,
        const float* __restrict__ K,
        const __nv_bfloat16* __restrict__ V,
        const float2* __restrict__ GB,
        const float* __restrict__ state_in,
        float* __restrict__ state_out,
        __nv_bfloat16* __restrict__ YS,
        int rows, int NK, int NV) {
    using namespace q4_gdn_fast;
    using namespace tf_sioq_v098;
    constexpr int R_PER_WARP = 8, WARPS = 4, STEPS = 8;
    constexpr int THREADS = WARPS * 32;
    constexpr int ROWS_PER_CTA = WARPS * R_PER_WARP;
    constexpr int K_OFF = 0, Q_OFF = 512, V_OFF = 1024;
    constexpr int GB_OFF = 1024 + ROWS_PER_CTA * 2;
    constexpr int ROW_BYTES = GB_OFF + 16;
    constexpr int STAGE_BYTES = STEPS * ROW_BYTES;
    __shared__ __align__(16) unsigned char smem[2 * STAGE_BYTES];

    const int hv = blockIdx.x, hk = hv / (NV / NK);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int dv_cta0 = blockIdx.y * ROWS_PER_CTA;
    const int dv_w0 = dv_cta0 + warp * R_PER_WARP;
    const size_t sbase = (size_t)hv * DV * DK;

    float s[R_PER_WARP][4];
#pragma unroll
    for (int j = 0; j < R_PER_WARP; ++j) {
        const float4 sv = *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(dv_w0 + j) * DK + lane * 4);
        s[j][0] = sv.x; s[j][1] = sv.y; s[j][2] = sv.z; s[j][3] = sv.w;
    }

    const float* Kp = K + (size_t)hk * rows * DK;
    const float* Qp = Q + (size_t)hk * rows * DK;
    const __nv_bfloat16* Vp = V + (size_t)hv * rows * DV + dv_cta0;
    const float2* GBp = GB + (size_t)hv * rows;

    auto issue_stage = [&](int st, int r0, int n) {
        unsigned char* base = smem + st * STAGE_BYTES;
        constexpr int V_VEC = (ROWS_PER_CTA * 2) / 16;
        for (int rr = 0; rr < n; ++rr) {
            unsigned char* d = base + rr * ROW_BYTES;
            if (tid < 32) {
                ptx_cp_async_16(d + K_OFF + tid * 16, Kp + (size_t)(r0 + rr) * DK + tid * 4, true);
            } else if (tid < 64) {
                const int c = tid - 32;
                ptx_cp_async_16(d + Q_OFF + c * 16, Qp + (size_t)(r0 + rr) * DK + c * 4, true);
            } else if (tid < 64 + V_VEC) {
                const int c = tid - 64;
                ptx_cp_async_16(d + V_OFF + c * 16, Vp + (size_t)(r0 + rr) * DV + c * 8, true);
            } else if (tid == 64 + V_VEC) {
                ptx_cp_async_8(d + GB_OFF, GBp + (r0 + rr));
            }
        }
        ptx_cp_async_commit();
    };

    const int n_stages = (rows + STEPS - 1) / STEPS;
    if (n_stages > 0) issue_stage(0, 0, min(STEPS, rows));
    for (int bi = 0; bi < n_stages; ++bi) {
        const int r0 = bi * STEPS, n = min(STEPS, rows - r0);
        if (bi + 1 < n_stages) {
            issue_stage((bi + 1) & 1, r0 + STEPS, min(STEPS, rows - (r0 + STEPS)));
            ptx_cp_async_wait<1>();
        } else {
            ptx_cp_async_wait<0>();
        }
        __syncthreads();
        const unsigned char* base = smem + (bi & 1) * STAGE_BYTES;
        for (int rr = 0; rr < n; ++rr) {
            const unsigned char* d = base + rr * ROW_BYTES;
            const float2 gbv = *reinterpret_cast<const float2*>(d + GB_OFF);
            const float g = gbv.x, beta = gbv.y;
            const float4 k4 = *reinterpret_cast<const float4*>(d + K_OFF + lane * 16);
            const float4 q4 = *reinterpret_cast<const float4*>(d + Q_OFF + lane * 16);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
            const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
            const __nv_bfloat16* vs_w = reinterpret_cast<const __nv_bfloat16*>(d + V_OFF) + warp * R_PER_WARP;
            float kv[R_PER_WARP];
#pragma unroll
            for (int j = 0; j < R_PER_WARP; ++j) {
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[j][i] = __fmul_rn(s[j][i], g);
                    acc = __fadd_rn(acc, __fmul_rn(s[j][i], kk[i]));
                }
                kv[j] = acc;
            }
            warp_sum_rn_n<R_PER_WARP>(kv);
            float o[R_PER_WARP];
#pragma unroll
            for (int j = 0; j < R_PER_WARP; ++j) {
                const float delta = __fmul_rn(__fadd_rn(__bfloat162float(vs_w[j]), -kv[j]), beta);
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[j][i] = __fadd_rn(s[j][i], __fmul_rn(kk[i], delta));
                    acc = __fadd_rn(acc, __fmul_rn(s[j][i], qq[i]));
                }
                o[j] = acc;
            }
            warp_sum_rn_n<R_PER_WARP>(o);
            if (lane == 0) {
                __nv_bfloat16* ydst = YS + ((size_t)hv * rows + r0 + rr) * DV + dv_w0;
#pragma unroll
                for (int j = 0; j < R_PER_WARP; ++j) ydst[j] = __float2bfloat16_rn(o[j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < R_PER_WARP; ++j) {
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)(dv_w0 + j) * DK + lane * 4) =
            make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
    }
}

__global__ void __launch_bounds__(128) tf_qwen4_gdn_post_f32(
        const __nv_bfloat16* __restrict__ YS,
        const __nv_bfloat16* __restrict__ P,
        const void* __restrict__ norm_w,
        float eps, int rows,
        __nv_bfloat16* __restrict__ out,
        float* __restrict__ xs,
        int NK, int NV, int gate, int weight_flags) {
    using namespace q4_gdn_fast;
    constexpr int RB = 8;
    const int hv = blockIdx.x, r_base = blockIdx.y * RB;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int C = 2 * NK * DK + NV * DV, PW = C + NV * DV + 2 * NV;
    const float nw = (weight_flags & 2) ? static_cast<const float*>(norm_w)[t]
                                        : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]);
    __shared__ float ys_sm[DV], rinv_s;
    const int n_end = min(RB, rows - r_base);
    for (int ri = 0; ri < n_end; ++ri) {
        const int r = r_base + ri;
        const float yv = __bfloat162float(YS[((size_t)hv * rows + r) * DV + t]);
        ys_sm[t] = yv;
        __syncthreads();
        if (warp == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y = ys_sm[lane * 4 + i];
                ss = __fadd_rn(ss, __fmul_rn(y, y));
            }
            ss = warp_sum_rn(ss);
            if (lane == 0) rinv_s = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float)DV), eps)));
        }
        __syncthreads();
        const float weighted = __fmul_rn(bf_rn(__fmul_rn(yv, rinv_s)), nw);
        const float yn = (weight_flags & 4) ? weighted : bf_rn(weighted);
        const float z = __bfloat162float(P[(size_t)r * PW + C + hv * DV + t]);
        const float o = bf_rn(__fmul_rn(yn, gate ? sigmoidf_rn(z) : siluf_rn(z)));
        out[((size_t)r * NV + hv) * DV + t] = __float2bfloat16_rn(o);
        const float gs = warp_sum_rn(o);
        if (lane == 0) xs[(size_t)r * (NV * 4) + hv * 4 + warp] = gs;
        __syncthreads();
    }
}

} // extern "C"
