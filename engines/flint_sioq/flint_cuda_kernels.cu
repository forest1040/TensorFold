/* =========================================================================
 * Native Flint 1.1 + Flint-DFlash2 CUDA Kernels for NVIDIA sm_121a (GB10)
 * v4 Peak Roofline:
 *   - 237.5 GB/s M=1 NVFP4 decode (4 warps/CTA, uint2 coalesced, const LUT)
 *   - Register-only smLut[256] + uint2 shuffle BM=16 Tensor Core MMA for M=2..16
 *     (ZERO smW, ZERO bank conflicts, 100% coalesced 32B loads!)
 *   - Deduplicated Grouped-Expert BM=16 Reg-Only MMA for MoE M=2..16 (c=4 & M=8!)
 *   - smLut[256] Bank-Conflict-Free Prefill MMA (dense BM=64, MoE BM=32)
 *   - Tensor Core MMA Prefill FlashAttention (SWA-513 ring + learned sinks)
 *   - Single-Pass Warp-Merge Top-16 for DFlash2 (0.068 ms) + CUDA Graphs
 * ========================================================================= */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

#include "flint_sioq_common.h"

/* ---- Constant-memory 1-cycle OCP LUTs ---- */
__constant__ uint32_t c_e2m1_pair_bf16[256];
__constant__ uint32_t c_e2m1_pair_f16[256];
__constant__ float    c_e4m3_f32[256];

static bool g_flint_luts_ready = false;
static int  g_flint_cc_major = 0;
static float    *g_sm70_sk_part[8] = {};
static uint32_t *g_sm70_sk_bar[8]  = {};
static int  g_flint_no_sk = 0;
static int  g_flint_no_hmma_attn = 0;

static void init_flint_luts_for_current_device(void) {
    const char *e_usesk = getenv("FLINT_USE_SK");
    g_flint_no_sk = (e_usesk && e_usesk[0] == '1') ? 0 : 1;
    const char *e_noha = getenv("FLINT_NO_HMMA_ATTN");
    g_flint_no_hmma_attn = (e_noha && e_noha[0] == '1') ? 1 : 0;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj > 0) {
            g_flint_cc_major = maj;
            if (maj < 8 && dev >= 0 && dev < 8) {
                if (!g_sm70_sk_part[dev]) {
                    cudaMalloc(&g_sm70_sk_part[dev], 8ULL * 8ULL * 2560ULL * sizeof(float));
                }
                if (!g_sm70_sk_bar[dev]) {
                    cudaMalloc(&g_sm70_sk_bar[dev], 256ULL * sizeof(uint32_t));
                    if (g_sm70_sk_bar[dev]) cudaMemset(g_sm70_sk_bar[dev], 0, 256ULL * sizeof(uint32_t));
                }
            }
        }
    }
    static const uint16_t bf16_e2m1[16] = {
        0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
        0x0000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0
    };
    static const uint16_t f16_e2m1[16] = {
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x0000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600
    };
    uint32_t h_pair[256];
    uint32_t h_pair_f16[256];
    for (int b = 0; b < 256; ++b) {
        h_pair[b] = (uint32_t)bf16_e2m1[b & 0xF] | ((uint32_t)bf16_e2m1[b >> 4] << 16u);
        h_pair_f16[b] = (uint32_t)f16_e2m1[b & 0xF] | ((uint32_t)f16_e2m1[b >> 4] << 16u);
    }
    cudaMemcpyToSymbol(c_e2m1_pair_bf16, h_pair, sizeof(h_pair));
    cudaMemcpyToSymbol(c_e2m1_pair_f16, h_pair_f16, sizeof(h_pair_f16));

    float h_e4[256];
    for (int b = 0; b < 256; ++b) {
        int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
        float v = (e == 0) ? ((float)m / 512.0f)
                           : ((e == 15 && m == 7) ? 0.0f : (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7));
        h_e4[b] = s ? -v : v;
    }
    cudaMemcpyToSymbol(c_e4m3_f32, h_e4, sizeof(h_e4));
}

static void init_flint_luts(void) {
    if (g_flint_luts_ready) return;
    init_flint_luts_for_current_device();
    g_flint_luts_ready = true;
}

static inline bool flint_is_sm70(void) {
    return g_flint_cc_major > 0 && g_flint_cc_major < 8;
}

/* ---- Device Helpers ---- */

__device__ __forceinline__ float fd_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16u);
}

__device__ __forceinline__ uint16_t fd_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat16_as_ushort(__float2bfloat16(x));
#else
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16u) | 0x0040u);
    uint32_t lsb = (u >> 16u) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16u);
#endif
}

__device__ __forceinline__ float fd_round_bf16(float x) {
    return fd_bf16_to_f32(fd_f32_to_bf16(x));
}

__device__ __forceinline__ float fd_e2m1_f32(uint32_t nib) {
    uint32_t mag = nib & 7u;
    int32_t v = (mag <= 4u) ? (int32_t)mag : ((mag == 5u) ? 6 : ((mag == 6u) ? 8 : 12));
    return (float)((nib & 8u) ? -v : v) * 0.5f;
}

/* Volta sm_70 fast FP8 E4M3FN -> half2 (3 ALU ops, zero LUT/constant-cache) */
__device__ __forceinline__ __half2 fd_sm70_e4m3_to_f16x2(uint8_t b) {
    const unsigned short hb =
        (unsigned short)((((unsigned int)b & 0x80u) << 8u) | (((unsigned int)b & 0x7Fu) << 7u));
    const __half hs = __hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00));
    return __halves2half2(hs, hs);
}

/* TurboMind shift+rebias NVFP4 8-code word -> 4 interleaved half2s: out[i] = (code i, code i+4).
 * Caller folds 2^14 = 16384.0f exponent rebias into sc2p. */
__device__ __forceinline__ void fd_sm70_dequant8_tm(uint32_t q, __half2 sc2p, __half2 out[4]) {
    constexpr uint32_t S = 0x80008000u, EM = 0x0E000E00u;
    uint32_t v0 = ((q << 12) & S) | ((q << 9) & EM);
    uint32_t v1 = ((q << 8)  & S) | ((q << 5) & EM);
    uint32_t v2 = ((q << 4)  & S) | ((q << 1) & EM);
    uint32_t v3 = (q & S)         | ((q >> 3) & EM);
    out[0] = __hmul2(*(const __half2 *)&v0, sc2p);
    out[1] = __hmul2(*(const __half2 *)&v1, sc2p);
    out[2] = __hmul2(*(const __half2 *)&v2, sc2p);
    out[3] = __hmul2(*(const __half2 *)&v3, sc2p);
}

/* Volta sm_70 Direct PTX HMMA.884 (m8n8k4.row.col.f32.f16.f16.f32) */
__device__ __forceinline__ void fd_sm70_mma884(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}

/* Pure-FP16 E4M3FN -> half2 * 2^7 (3 SASS ops, 0 FP32, 0 F2F, 0 LUT, 0-ULP exact) */
__device__ __forceinline__ __half2 fd_sm70_e4m3_to_h2_2p7(uint8_t b) {
    const uint32_t hb = (((uint32_t)b & 0x80u) << 8u) | (((uint32_t)b & 0x7Fu) << 7u);
    const uint32_t pk = hb | (hb << 16u);
    const uint32_t k2p15 = 0x78007800u; /* half2(32768.0, 32768.0) */
    return __hmul2(*reinterpret_cast<const __half2 *>(&pk), *reinterpret_cast<const __half2 *>(&k2p15));
}

/* Bit-parallel contiguous-pair NVFP4 (6 ALU + 1 HMUL2 per pair) */
__device__ __forceinline__ void fd_sm70_dequant8_linear(uint32_t q, __half2 sc2, __half2 (&out)[4]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (i == 0) ? q : (q >> (i * 8));
        const uint32_t t = (b & 0x0Fu) | ((b << 12u) & 0x000F0000u);
        const uint32_t pk = ((t << 9u) & 0x0E000E00u) | ((t << 12u) & 0x80008000u);
        out[i] = __hmul2(*reinterpret_cast<const __half2 *>(&pk), sc2);
    }
}

/* Hardware sm_121a 1-cycle E2M1x2 -> FP16x2 (software fallback on sm_70..sm_90) */
__device__ __forceinline__ __half2 fd_hw_e2m1x2_to_f16x2(uint32_t b8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    asm volatile("{\n.reg .b8 tmp;\ncvt.u8.u32 tmp, %1;\ncvt.rn.f16x2.e2m1x2 %0, tmp;\n}\n"
                 : "=r"(h2) : "r"(b8));
    return *(const __half2 *)&h2;
#else
    uint32_t h2 = c_e2m1_pair_f16[b8 & 0xFFu];
    return *(const __half2 *)&h2;
#endif
}

/* Hardware sm_121a 1-cycle UE4M3 -> float (fast bit-op fallback on sm_70..sm_90) */
__device__ __forceinline__ float fd_hw_e4m3_to_f32(uint32_t b8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    uint16_t pk = (uint16_t)(b8 & 0xFFu);
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pk));
    return __half2float(*(const __half *)&h2);
#else
    uint8_t b = (uint8_t)(b8 & 0xFFu);
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __half2float(__low2half(fd_sm70_e4m3_to_f16x2(b)));
#endif
}

/* Unpack 1 byte (2 E2M1 nibbles) -> float2 */
__device__ __forceinline__ float2 fd_e2m1x2_to_f32x2(uint32_t byte_val) {
    return __half22float2(fd_hw_e2m1x2_to_f16x2(byte_val));
}

__device__ __forceinline__ float fd_e2m3_to_f32(uint32_t c6) {
    uint32_t s = (c6 >> 5u) & 1u;
    uint32_t e = (c6 >> 3u) & 3u;
    uint32_t m = c6 & 7u;
    float v = (e == 0u) ? ((float)m * 0.125f) : ((float)(8u + m) * (0.125f * (float)(1u << (e - 1u))));
    return s ? -v : v;
}

__device__ __forceinline__ float fd_ue8m0_pow2(int32_t exp_val) {
    int32_t biased = exp_val + 127;
    if (biased >= 1 && biased <= 254) return __int_as_float(biased << 23);
    return ldexpf(1.0f, exp_val);
}

__device__ __forceinline__ uint32_t fd_f32x2_to_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t pk;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(pk) : "f"(b), "f"(a));
    return pk;
#else
    return (uint32_t)fd_f32_to_bf16(a) | ((uint32_t)fd_f32_to_bf16(b) << 16u);
#endif
}

__device__ __forceinline__ uint32_t fd_bf16x2_mul(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 ha = *(const __nv_bfloat162 *)&a;
    __nv_bfloat162 hb = *(const __nv_bfloat162 *)&b;
    __nv_bfloat162 hr = __hmul2(ha, hb);
    return *(const uint32_t *)&hr;
#else
    return fd_f32x2_to_bf16x2(
        fd_bf16_to_f32((uint16_t)(a & 0xFFFFu)) * fd_bf16_to_f32((uint16_t)(b & 0xFFFFu)),
        fd_bf16_to_f32((uint16_t)(a >> 16u))    * fd_bf16_to_f32((uint16_t)(b >> 16u)));
#endif
}

__device__ __forceinline__ uint32_t fd_f32x2_to_f16x2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t *)&h;
}

/* Software FP32 -> E4M3FN byte fallback for sm_70..sm_86 */
__device__ __forceinline__ uint8_t fd_sw_f32_to_e4m3(float x) {
    uint8_t sgn = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fminf(fabsf(x), 448.0f);
    if (ax < 0.0009765625f) return sgn;
    if (ax < 0.015625f) {
        int m = __float2int_rn(ax * 512.0f);
        if (m > 7) return sgn | 0x08u;
        return sgn | (uint8_t)m;
    }
    uint32_t u = __float_as_uint(ax);
    int exp = (int)((u >> 23u) & 0xFFu) - 127;
    float frac = __uint_as_float((u & 0x007FFFFFu) | 0x3F800000u) - 1.0f;
    int m = __float2int_rn(frac * 8.0f);
    if (m == 8) { m = 0; ++exp; }
    int be = exp + 7;
    if (be < 1) return sgn;
    if (be > 15 || (be == 15 && m >= 7)) return sgn | 0x7Eu;
    return sgn | (uint8_t)((be << 3) | m);
}

__device__ __forceinline__ uint8_t fd_sw_f32_to_e2m1(float x) {
    uint8_t sgn = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t c;
    if (ax < 0.25f) return 0u;
    else if (ax < 0.75f) c = 1u;
    else if (ax < 1.25f) c = 2u;
    else if (ax < 1.75f) c = 3u;
    else if (ax < 2.5f)  c = 4u;
    else if (ax < 3.5f)  c = 5u;
    else if (ax < 5.0f)  c = 6u;
    else c = 7u;
    return sgn | c;
}

/* Hardware sm_121a 1-cycle FP32x2 -> FP8 E4M3x2 (low byte = a, high byte = b) */
__device__ __forceinline__ uint16_t fd_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t pk;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pk) : "f"(b), "f"(a));
    return pk;
#else
    return (uint16_t)fd_sw_f32_to_e4m3(a) | ((uint16_t)fd_sw_f32_to_e4m3(b) << 8u);
#endif
}

/* Hardware sm_121a 1-cycle FP8 E4M3x2 -> FP16x2 (packed uint32_t) */
__device__ __forceinline__ uint32_t fd_e4m3x2_to_f16x2(uint16_t pk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pk));
    return h2;
#else
    return fd_f32x2_to_f16x2(fd_hw_e4m3_to_f32(pk & 0xFFu), fd_hw_e4m3_to_f32(pk >> 8u));
#endif
}

/* Exact symmetric int8x4 <-> float4 / f16x2 helpers (0-ULP exact in FP16 for [-127, +127]!) */
__device__ __forceinline__ uint32_t fd_f32x4_to_i8x4(float a, float b, float c, float d) {
    int32_t q0 = __float2int_rn(fminf(fmaxf(a, -127.0f), 127.0f));
    int32_t q1 = __float2int_rn(fminf(fmaxf(b, -127.0f), 127.0f));
    int32_t q2 = __float2int_rn(fminf(fmaxf(c, -127.0f), 127.0f));
    int32_t q3 = __float2int_rn(fminf(fmaxf(d, -127.0f), 127.0f));
    return ((uint32_t)(q0 & 0xFF)) | (((uint32_t)(q1 & 0xFF)) << 8u) |
           (((uint32_t)(q2 & 0xFF)) << 16u) | (((uint32_t)(q3 & 0xFF)) << 24u);
}

__device__ __forceinline__ float4 fd_i8x4_to_f32x4(uint32_t pk) {
    return make_float4(
        (float)(int8_t)(pk & 0xFFu),
        (float)(int8_t)((pk >> 8u) & 0xFFu),
        (float)(int8_t)((pk >> 16u) & 0xFFu),
        (float)(int8_t)(pk >> 24u));
}

__device__ __forceinline__ float2 fd_e4m3x2_to_f32x2(uint16_t pk) {
    uint32_t h2 = fd_e4m3x2_to_f16x2(pk);
    return __half22float2(*(const __half2 *)&h2);
}

__device__ __forceinline__ void fd_mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

/* Hardware sm_121a 1-cycle FP32x2 -> E2M1x2 (low nibble = a, high nibble = b) */
__device__ __forceinline__ uint8_t fd_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t pk;
    asm volatile("{\n.reg .b8 tmp;\ncvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\ncvt.u32.u8 %0, tmp;\n}\n"
                 : "=r"(pk) : "f"(b), "f"(a));
    return (uint8_t)pk;
#else
    return (uint8_t)(fd_sw_f32_to_e2m1(a) | (fd_sw_f32_to_e2m1(b) << 4u));
#endif
}

/* Hardware sm_121a 1-cycle non-negative FP32 -> UE4M3 scale byte (clamped <= 448.0, avoids NaN 0x7F) */
__device__ __forceinline__ uint8_t fd_f32_to_ue4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t pk;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pk) : "f"(0.0f), "f"(v));
    uint8_t b = (uint8_t)(pk & 0x7Fu);
    if (b == 0x7Fu) b = 0x7Eu;
    return b;
#else
    uint8_t b = fd_sw_f32_to_e4m3(fmaxf(v, 0.0f)) & 0x7Fu;
    if (b == 0x7Fu) b = 0x7Eu;
    return b;
#endif
}

/* Native Blackwell sm_121a block-scaled NVFP4 MMA: m16n8k64.kind::mxf4nvf4.scale_vec::4X (UE4M3 g16!) */
__device__ __forceinline__ void fd_mma_m16n8k64_nvfp4(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void fd_mma_m16n8k32_e4m3(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void fd_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void fd_mma_m16n8k32_s8(
    int &d0, int &d1, int &d2, int &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ float fd_warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float fd_warp_sum_bcast(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float fd_sigmoid(float x) {
    float y = 1.0f / (1.0f + expf(fabsf(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

__device__ __forceinline__ float fd_dot16_nvfp4_word_smem(const float4 *xp, uint32_t w_lo, uint32_t w_hi) {
    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float2 p0 = fd_e2m1x2_to_f32x2(w_lo),        p1 = fd_e2m1x2_to_f32x2(w_lo >> 8u);
    float2 p2 = fd_e2m1x2_to_f32x2(w_lo >> 16u), p3 = fd_e2m1x2_to_f32x2(w_lo >> 24u);
    float2 p4 = fd_e2m1x2_to_f32x2(w_hi),        p5 = fd_e2m1x2_to_f32x2(w_hi >> 8u);
    float2 p6 = fd_e2m1x2_to_f32x2(w_hi >> 16u), p7 = fd_e2m1x2_to_f32x2(w_hi >> 24u);
    float dot = 0.0f;
    dot = fmaf(x0.x, p0.x, dot); dot = fmaf(x0.y, p0.y, dot);
    dot = fmaf(x0.z, p1.x, dot); dot = fmaf(x0.w, p1.y, dot);
    dot = fmaf(x1.x, p2.x, dot); dot = fmaf(x1.y, p2.y, dot);
    dot = fmaf(x1.z, p3.x, dot); dot = fmaf(x1.w, p3.y, dot);
    dot = fmaf(x2.x, p4.x, dot); dot = fmaf(x2.y, p4.y, dot);
    dot = fmaf(x2.z, p5.x, dot); dot = fmaf(x2.w, p5.y, dot);
    dot = fmaf(x3.x, p6.x, dot); dot = fmaf(x3.y, p6.y, dot);
    dot = fmaf(x3.z, p7.x, dot); dot = fmaf(x3.w, p7.y, dot);
    return dot;
}

__device__ __forceinline__ float fd_dot16_nvfp4_word(const float4 *xp, uint32_t w_lo, uint32_t w_hi) {
    float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    float2 p0 = fd_e2m1x2_to_f32x2(w_lo),        p1 = fd_e2m1x2_to_f32x2(w_lo >> 8u);
    float2 p2 = fd_e2m1x2_to_f32x2(w_lo >> 16u), p3 = fd_e2m1x2_to_f32x2(w_lo >> 24u);
    float2 p4 = fd_e2m1x2_to_f32x2(w_hi),        p5 = fd_e2m1x2_to_f32x2(w_hi >> 8u);
    float2 p6 = fd_e2m1x2_to_f32x2(w_hi >> 16u), p7 = fd_e2m1x2_to_f32x2(w_hi >> 24u);
    float dot = 0.0f;
    dot = fmaf(x0.x, p0.x, dot); dot = fmaf(x0.y, p0.y, dot);
    dot = fmaf(x0.z, p1.x, dot); dot = fmaf(x0.w, p1.y, dot);
    dot = fmaf(x1.x, p2.x, dot); dot = fmaf(x1.y, p2.y, dot);
    dot = fmaf(x1.z, p3.x, dot); dot = fmaf(x1.w, p3.y, dot);
    dot = fmaf(x2.x, p4.x, dot); dot = fmaf(x2.y, p4.y, dot);
    dot = fmaf(x2.z, p5.x, dot); dot = fmaf(x2.w, p5.y, dot);
    dot = fmaf(x3.x, p6.x, dot); dot = fmaf(x3.y, p6.y, dot);
    dot = fmaf(x3.z, p7.x, dot); dot = fmaf(x3.w, p7.y, dot);
    return dot;
}

/* =========================================================================
 * 1. NVFP4 Kernels:
 *    - M=1: 237.5 GB/s peak (4 warps/CTA, uint2 coalesced, const E4M3 LUT)
 *    - M=2..16: Register-Only smLut[256] + coalesced uint2 shuffle BM=16 MMA
 *    - M>16: smLut[256] + padded BM=64 BN=64 BK=64 Tensor Core MMA
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_flint_nvfp4_decode_m1(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const float ts = (n < e0) ? s0 : ((n < e1) ? s1 : s2);
    const uint32_t n_blocks16 = K >> 4u;
    const uint2   *w_row = (const uint2 *)(W_codes + (size_t)n * (K >> 1u));
    const uint8_t *s_row = W_scales + (size_t)n * n_blocks16;

    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks16; blk += 32u) {
        const float sc = fd_hw_e4m3_to_f32(__ldg(&s_row[blk]));
        const uint2 pk = __ldg(&w_row[blk]);
        acc = fmaf(fd_dot16_nvfp4_word((const float4 *)(X + (blk << 4u)), pk.x, pk.y), sc, acc);
    }
    float v = fd_warp_sum(acc);
    if (lane == 0u) Out[n] = v * ts;
}

/* 128B Cache-Line Coalesced BM=16, BN=32, BK=256 Tensor Core MMA (128 threads = 4 warps x 8 N-cols -> 2x CTAs for N<=2048!) */
__global__ void __launch_bounds__(128) k_flint_nvfp4_m16_bn32_4w(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 32, BK = 256;
    const uint32_t bn   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + 8];
    __shared__ uint8_t  smC[BN][128 + 4];
    __shared__ uint8_t  smS[BN][16 + 4];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint32_t nb16  = K >> 4u;
    const uint32_t r0_s  = warp * 8u + gid;
    const uint32_t sc_r0 = warp * 8u + tid4 * 2u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 6u;
            const uint32_t c = (idx4 & 63u) << 2u;
            if (r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint32_t r   = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr  = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 32u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(W_scales + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t ra0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t ra1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t ra2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t ra3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            const uint32_t b0  = smLut[smC[r0_s][ks * 8u + tid4]];
            const uint32_t b1  = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
            float d0, d1, d2, d3;
            fd_mma_m16n8k16_bf16(d0, d1, d2, d3, ra0, ra1, ra2, ra3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
            const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
            const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
            a0 = fmaf(d0, sc0, a0); a1 = fmaf(d1, sc1, a1);
            a2 = fmaf(d2, sc0, a2); a3 = fmaf(d3, sc1, a3);
        }
        __syncthreads();
    }

    const uint32_t c0 = bn + warp * 8u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
    const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
    if (gid < M) {
        if (c0 < N) Out[(size_t)gid * N + c0] = a0 * ts0;
        if (c1 < N) Out[(size_t)gid * N + c1] = a1 * ts1;
    }
    if (gid + 8u < M) {
        if (c0 < N) Out[(size_t)(gid + 8u) * N + c0] = a2 * ts0;
        if (c1 < N) Out[(size_t)(gid + 8u) * N + c1] = a3 * ts1;
    }
}

/* Copy selected NVFP4 rows from full lm_head into compact trimmed draft lm_head */
__global__ void k_flint_copy_nvfp4_rows(
    const uint8_t  *__restrict__ src_codes,
    const uint8_t  *__restrict__ src_scales,
    uint8_t        *__restrict__ dst_codes,
    uint8_t        *__restrict__ dst_scales,
    const uint32_t *__restrict__ src_ids,
    uint32_t n_rows, uint32_t dst_row_offset, uint32_t K) {
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    const uint32_t sid = src_ids[r];
    const uint32_t did = dst_row_offset + r;
    const uint32_t t   = threadIdx.x;
    const uint32_t k_half_u4 = (K >> 1u) >> 4u; /* K/32 uint4s */
    const uint32_t k_s_u4    = (K >> 4u) >> 4u; /* K/256 uint4s */
    const uint4 *sc_in  = (const uint4 *)(src_codes + (size_t)sid * (K >> 1u));
    uint4       *sc_out = (uint4 *)(dst_codes + (size_t)did * (K >> 1u));
    for (uint32_t i = t; i < k_half_u4; i += blockDim.x) sc_out[i] = sc_in[i];
    const uint4 *ss_in  = (const uint4 *)(src_scales + (size_t)sid * (K >> 4u));
    uint4       *ss_out = (uint4 *)(dst_scales + (size_t)did * (K >> 4u));
    for (uint32_t i = t; i < k_s_u4; i += blockDim.x) ss_out[i] = ss_in[i];
}

/* 128B Cache-Line Coalesced BM=16, BN=64, BK=256 Tensor Core MMA for M=2..16 (220+ GB/s!) */
__global__ void __launch_bounds__(128) k_flint_nvfp4_m16_regonly(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 64, BK = 256;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + 8];
    __shared__ uint8_t  smC[BN][128 + 4];
    __shared__ uint8_t  smS[BN][16 + 4];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    const uint32_t nb16 = K >> 4u;
    const uint32_t r0_s = warp * 16u + gid;
    const uint32_t r1_s = r0_s + 8u;
    const uint32_t sc_r0 = warp * 16u + tid4 * 2u;
    const uint32_t sc_r1 = sc_r0 + 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 6u;
            const uint32_t c = (idx4 & 63u) << 2u;
            if (r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 64u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(W_scales + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = smLut[smC[r0_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
                a0_0 = fmaf(d0, sc0, a0_0); a0_1 = fmaf(d1, sc1, a0_1);
                a0_2 = fmaf(d2, sc0, a0_2); a0_3 = fmaf(d3, sc1, a0_3);
            }
            {
                const uint32_t b0 = smLut[smC[r1_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r1_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r1][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r1 + 1u][ks]);
                a1_0 = fmaf(d0, sc0, a1_0); a1_1 = fmaf(d1, sc1, a1_1);
                a1_2 = fmaf(d2, sc0, a1_2); a1_3 = fmaf(d3, sc1, a1_3);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = bn + warp * 16u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t c2 = c0 + 8u;
    const uint32_t c3 = c2 + 1u;
    const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
    const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
    const float ts2 = (c2 < e0) ? s0 : ((c2 < e1) ? s1 : s2);
    const float ts3 = (c3 < e0) ? s0 : ((c3 < e1) ? s1 : s2);
    if (gid < M) {
        if (c0 < N) Out[(size_t)gid * N + c0] = a0_0 * ts0;
        if (c1 < N) Out[(size_t)gid * N + c1] = a0_1 * ts1;
        if (c2 < N) Out[(size_t)gid * N + c2] = a1_0 * ts2;
        if (c3 < N) Out[(size_t)gid * N + c3] = a1_1 * ts3;
    }
    if (gid + 8u < M) {
        if (c0 < N) Out[(size_t)(gid + 8u) * N + c0] = a0_2 * ts0;
        if (c1 < N) Out[(size_t)(gid + 8u) * N + c1] = a0_3 * ts1;
        if (c2 < N) Out[(size_t)(gid + 8u) * N + c2] = a1_2 * ts2;
        if (c3 < N) Out[(size_t)(gid + 8u) * N + c3] = a1_3 * ts3;
    }
}

/* =========================================================================
 * 1b. R2-3c Native Blackwell sm_121a mxf4nvf4 Prefill GEMM & Grouped MoE
 *     - 81+ TFLOPS dense, 4-5x faster MoE prefill using hardware scale_vec::4X
 *     - Dynamic per-16-element NVFP4 activation quantization (~9 us!)
 * ========================================================================= */

__global__ void k_flint_quant_act_nvfp4(
    const float *__restrict__ X,
    uint8_t     *__restrict__ C,
    uint8_t     *__restrict__ S,
    uint32_t M, uint32_t K) {
    const uint32_t nb16 = K >> 4u;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= M || g >= nb16) return;
    const float4 *xp = (const float4 *)(X + (size_t)r * K + (g << 4u));
    float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    float am0 = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                      fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    float am1 = fmaxf(fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))),
                      fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
    uint8_t su = fd_f32_to_ue4m3(fmaxf(am0, am1) * (1.0f / 6.0f));
    float sc = fd_hw_e4m3_to_f32(su);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t lo = (uint32_t)fd_f32x2_to_e2m1x2(x0.x * inv, x0.y * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x0.z * inv, x0.w * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x1.x * inv, x1.y * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x1.z * inv, x1.w * inv) << 24u);
    uint32_t hi = (uint32_t)fd_f32x2_to_e2m1x2(x2.x * inv, x2.y * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x2.z * inv, x2.w * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x3.x * inv, x3.y * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x3.z * inv, x3.w * inv) << 24u);
    *(uint2 *)(C + (size_t)r * (K >> 1u) + (g << 3u)) = make_uint2(lo, hi);
    S[(size_t)r * nb16 + g] = su;
}

/* Fused Gather + NVFP4 Quant for MoE Prefill (4x less memory traffic than FP32 gather!) */
__global__ void k_flint_gather_quant_act_nvfp4(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    uint8_t       *__restrict__ C,
    uint8_t       *__restrict__ S,
    uint32_t slots, uint32_t K, uint32_t topk) {
    const uint32_t nb16 = K >> 4u;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (s >= slots || g >= nb16) return;
    const uint32_t m = (uint32_t)order[s] / topk;
    const float4 *xp = (const float4 *)(X + (size_t)m * K + (g << 4u));
    float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    float am0 = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                      fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    float am1 = fmaxf(fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))),
                      fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
    uint8_t su = fd_f32_to_ue4m3(fmaxf(am0, am1) * (1.0f / 6.0f));
    float sc = fd_hw_e4m3_to_f32(su);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t lo = (uint32_t)fd_f32x2_to_e2m1x2(x0.x * inv, x0.y * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x0.z * inv, x0.w * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x1.x * inv, x1.y * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x1.z * inv, x1.w * inv) << 24u);
    uint32_t hi = (uint32_t)fd_f32x2_to_e2m1x2(x2.x * inv, x2.y * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x2.z * inv, x2.w * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x3.x * inv, x3.y * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x3.z * inv, x3.w * inv) << 24u);
    *(uint2 *)(C + (size_t)s * (K >> 1u) + (g << 3u)) = make_uint2(lo, hi);
    S[(size_t)s * nb16 + g] = su;
}

/* Fused SwiGLU(G, U) + NVFP4 Quant directly into (EA_codes, EA_scales) for MoE Down! */
__global__ void k_flint_swiglu_pair_quant_nvfp4(
    const float *__restrict__ G,
    const float *__restrict__ U,
    uint8_t     *__restrict__ C,
    uint8_t     *__restrict__ S,
    uint32_t rows, uint32_t K) {
    const uint32_t nb16 = K >> 4u;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= rows || g >= nb16) return;
    const size_t base = (size_t)r * K + (g << 4u);
    float v[16];
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float gv = G[base + j], uv = U[base + j];
        float y = (gv * fd_sigmoid(gv)) * uv;
        v[j] = y;
        am = fmaxf(am, fabsf(y));
    }
    uint8_t su = fd_f32_to_ue4m3(am * (1.0f / 6.0f));
    float sc = fd_hw_e4m3_to_f32(su);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t lo = (uint32_t)fd_f32x2_to_e2m1x2(v[0] * inv, v[1] * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[2] * inv, v[3] * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[4] * inv, v[5] * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[6] * inv, v[7] * inv) << 24u);
    uint32_t hi = (uint32_t)fd_f32x2_to_e2m1x2(v[8] * inv, v[9] * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[10] * inv, v[11] * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[12] * inv, v[13] * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[14] * inv, v[15] * inv) << 24u);
    *(uint2 *)(C + (size_t)r * (K >> 1u) + (g << 3u)) = make_uint2(lo, hi);
    S[(size_t)r * nb16 + g] = su;
}

/* Native Blackwell Dense Prefill GEMM: BM=64, BN=64, BK=128 mxf4nvf4 (9 KB smem, 81+ TFLOPS!) */
__global__ void __launch_bounds__(128) k_flint_nvfp4_prefill_mxf4(
    const uint8_t *__restrict__ AC,
    const uint8_t *__restrict__ AS,
    const uint8_t *__restrict__ WC,
    const uint8_t *__restrict__ WS,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 128;
    const uint32_t bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t warp_m = (warp >> 1u) * 32u, warp_n = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    __shared__ uint8_t smA[BM][64 + 8];
    __shared__ uint8_t smB[BN][64 + 8];
    __shared__ uint8_t smSA[BM][8 + 4];
    __shared__ uint8_t smSB[BN][8 + 4];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t kh0 = k0 >> 1u, b0 = k0 >> 4u;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint32_t r = step * 32u + (tid >> 2u);
            const uint32_t c = (tid & 3u) << 4u;
            uint4 va = (bm + r < M) ? __ldg((const uint4 *)(AC + (size_t)(bm + r) * half_k + kh0 + c)) : make_uint4(0,0,0,0);
            uint4 vb = (bn + r < N) ? __ldg((const uint4 *)(WC + (size_t)(bn + r) * half_k + kh0 + c)) : make_uint4(0,0,0,0);
            *(uint32_t *)&smA[r][c + 0] = va.x; *(uint32_t *)&smA[r][c + 4] = va.y;
            *(uint32_t *)&smA[r][c + 8] = va.z; *(uint32_t *)&smA[r][c + 12] = va.w;
            *(uint32_t *)&smB[r][c + 0] = vb.x; *(uint32_t *)&smB[r][c + 4] = vb.y;
            *(uint32_t *)&smB[r][c + 8] = vb.z; *(uint32_t *)&smB[r][c + 12] = vb.w;
        }
        if (tid < 64u) {
            uint2 sa = (bm + tid < M) ? __ldg((const uint2 *)(AS + (size_t)(bm + tid) * nb16 + b0)) : make_uint2(0,0);
            uint2 sb = (bn + tid < N) ? __ldg((const uint2 *)(WS + (size_t)(bn + tid) * nb16 + b0)) : make_uint2(0,0);
            *(uint32_t *)&smSA[tid][0] = sa.x; *(uint32_t *)&smSA[tid][4] = sa.y;
            *(uint32_t *)&smSB[tid][0] = sb.x; *(uint32_t *)&smSB[tid][4] = sb.y;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t ko = ks * 32u, so = ks * 4u;
            uint32_t a_r[2][4], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = warp_m + mi * 16u;
                a_r[mi][0] = *(const uint32_t *)&smA[mr + gid][ko + tid4 * 4u];
                a_r[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][ko + tid4 * 4u];
                a_r[mi][2] = *(const uint32_t *)&smA[mr + gid][ko + 16u + tid4 * 4u];
                a_r[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][ko + 16u + tid4 * 4u];
                sfa[mi] = (tid4 == 0u) ? *(const uint32_t *)&smSA[mr + gid][so]
                        : ((tid4 == 1u) ? *(const uint32_t *)&smSA[mr + gid + 8u][so] : 0u);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nr = warp_n + ni * 8u;
                uint32_t b0_r = *(const uint32_t *)&smB[nr + gid][ko + tid4 * 4u];
                uint32_t b1_r = *(const uint32_t *)&smB[nr + gid][ko + 16u + tid4 * 4u];
                uint32_t sfb = (tid4 == 0u) ? *(const uint32_t *)&smSB[nr + gid][so] : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k64_nvfp4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                          a_r[mi][0], a_r[mi][1], a_r[mi][2], a_r[mi][3], b0_r, b1_r, sfa[mi], sfb);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid, r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
            const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
            if (r0 < M) { if (c0 < N) Out[(size_t)r0*N+c0] = acc[mi][ni][0]*ts0; if (c1 < N) Out[(size_t)r0*N+c1] = acc[mi][ni][1]*ts1; }
            if (r1 < M) { if (c0 < N) Out[(size_t)r1*N+c0] = acc[mi][ni][2]*ts0; if (c1 < N) Out[(size_t)r1*N+c1] = acc[mi][ni][3]*ts1; }
        }
    }
}

/* Native Blackwell Grouped-Expert MoE Prefill: BM=64, BN=64, BK=128 mxf4nvf4! */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m64_mxf4(
    const uint8_t *__restrict__ AC,
    const uint8_t *__restrict__ AS,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    const float   *__restrict__ W_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    ts     = __ldg(&W_aux[e]);

    constexpr int BM = 64, BN = 64, BK = 128;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t warp_m = (warp >> 1u) * 32u, warp_n = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    const uint8_t *We_codes  = W_codes + (size_t)e * N * half_k;
    const uint8_t *We_scales = W_scales + (size_t)e * N * nb16;

    __shared__ uint8_t smA[BM][64 + 8];
    __shared__ uint8_t smB[BN][64 + 8];
    __shared__ uint8_t smSA[BM][8 + 4];
    __shared__ uint8_t smSB[BN][8 + 4];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t kh0 = k0 >> 1u, b0 = k0 >> 4u;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint32_t r = step * 32u + (tid >> 2u);
            const uint32_t c = (tid & 3u) << 4u;
            uint4 va = (r < r_len) ? __ldg((const uint4 *)(AC + (size_t)(r_base + r) * half_k + kh0 + c)) : make_uint4(0,0,0,0);
            uint4 vb = (bn + r < N) ? __ldg((const uint4 *)(We_codes + (size_t)(bn + r) * half_k + kh0 + c)) : make_uint4(0,0,0,0);
            *(uint32_t *)&smA[r][c + 0] = va.x; *(uint32_t *)&smA[r][c + 4] = va.y;
            *(uint32_t *)&smA[r][c + 8] = va.z; *(uint32_t *)&smA[r][c + 12] = va.w;
            *(uint32_t *)&smB[r][c + 0] = vb.x; *(uint32_t *)&smB[r][c + 4] = vb.y;
            *(uint32_t *)&smB[r][c + 8] = vb.z; *(uint32_t *)&smB[r][c + 12] = vb.w;
        }
        if (tid < 64u) {
            uint2 sa = (tid < r_len) ? __ldg((const uint2 *)(AS + (size_t)(r_base + tid) * nb16 + b0)) : make_uint2(0,0);
            uint2 sb = (bn + tid < N) ? __ldg((const uint2 *)(We_scales + (size_t)(bn + tid) * nb16 + b0)) : make_uint2(0,0);
            *(uint32_t *)&smSA[tid][0] = sa.x; *(uint32_t *)&smSA[tid][4] = sa.y;
            *(uint32_t *)&smSB[tid][0] = sb.x; *(uint32_t *)&smSB[tid][4] = sb.y;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t ko = ks * 32u, so = ks * 4u;
            uint32_t a_r[2][4], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = warp_m + mi * 16u;
                a_r[mi][0] = *(const uint32_t *)&smA[mr + gid][ko + tid4 * 4u];
                a_r[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][ko + tid4 * 4u];
                a_r[mi][2] = *(const uint32_t *)&smA[mr + gid][ko + 16u + tid4 * 4u];
                a_r[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][ko + 16u + tid4 * 4u];
                sfa[mi] = (tid4 == 0u) ? *(const uint32_t *)&smSA[mr + gid][so]
                        : ((tid4 == 1u) ? *(const uint32_t *)&smSA[mr + gid + 8u][so] : 0u);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nr = warp_n + ni * 8u;
                uint32_t b0_r = *(const uint32_t *)&smB[nr + gid][ko + tid4 * 4u];
                uint32_t b1_r = *(const uint32_t *)&smB[nr + gid][ko + 16u + tid4 * 4u];
                uint32_t sfb = (tid4 == 0u) ? *(const uint32_t *)&smSB[nr + gid][so] : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k64_nvfp4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                          a_r[mi][0], a_r[mi][1], a_r[mi][2], a_r[mi][3], b0_r, b1_r, sfa[mi], sfb);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t lr0 = warp_m + mi * 16u + gid, lr1 = lr0 + 8u;
        const uint32_t dst0 = (lr0 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr0] : (r_base + lr0)) : 0u;
        const uint32_t dst1 = (lr1 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr1] : (r_base + lr1)) : 0u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            if (lr0 < r_len) {
                if (c0 < N) Out[(size_t)dst0 * N + c0] = acc[mi][ni][0] * ts;
                if (c1 < N) Out[(size_t)dst0 * N + c1] = acc[mi][ni][1] * ts;
            }
            if (lr1 < r_len) {
                if (c0 < N) Out[(size_t)dst1 * N + c0] = acc[mi][ni][2] * ts;
                if (c1 < N) Out[(size_t)dst1 * N + c1] = acc[mi][ni][3] * ts;
            }
        }
    }
}

/* =========================================================================
 * 1c. R2-3c W4A8 Blackwell FP8 E4M3 Prefill GEMM (128x64, 69.5 TFLOPS!)
 *     & Zero-Gather W4A8 FP8 Grouped-Expert MoE Prefill (m16n8k32.e4m3!)
 *     - Per-row dynamic FP8 E4M3 activation quantization (lossless ~0.005 KL!)
 *     - NVFP4 weights (e2m1 * e4m3_scale) fit natively in [-448, +448] E4M3!
 * ========================================================================= */

/* Single-pass per-64-element (BK=64) dynamic FP8 E4M3 activation quantization (zero smem, zero barriers!) */
__global__ void __launch_bounds__(32) k_flint_quant_act_fp8(
    const float *__restrict__ X,
    uint8_t     *__restrict__ A_fp8,
    float       *__restrict__ A_sc,
    uint32_t M, uint32_t K) {
    const uint32_t g = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb64 = K >> 6u;
    if (r >= M || g >= nb64) return;
    const uint32_t c = (g << 6u) + (lane << 1u);
    const float2 v = __ldg((const float2 *)(X + (size_t)r * K + c));
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    const float sc = fmaxf(am / 448.0f, 1e-12f);
    const float inv = 1.0f / sc;
    *(uint16_t *)(A_fp8 + (size_t)r * K + c) = fd_f32x2_to_e4m3x2(v.x * inv, v.y * inv);
    if (lane == 0u) A_sc[(size_t)r * nb64 + g] = sc;
}

/* Single-pass Fused SwiGLU(G, U) + per-64-element FP8 E4M3 quant for MoE Down (zero smem, zero barriers!) */
__global__ void __launch_bounds__(32) k_flint_swiglu_pair_quant_fp8(
    const float *__restrict__ G,
    const float *__restrict__ U,
    uint8_t     *__restrict__ EA_fp8,
    float       *__restrict__ EA_sc,
    uint32_t rows, uint32_t K) {
    const uint32_t g = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb64 = K >> 6u;
    if (r >= rows || g >= nb64) return;
    const uint32_t c = (g << 6u) + (lane << 1u);
    const size_t base = (size_t)r * K + c;
    const float2 gv = __ldg((const float2 *)(G + base));
    const float2 uv = __ldg((const float2 *)(U + base));
    const float y0 = (gv.x * fd_sigmoid(gv.x)) * uv.x;
    const float y1 = (gv.y * fd_sigmoid(gv.y)) * uv.y;
    float am = fmaxf(fabsf(y0), fabsf(y1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    const float sc = fmaxf(am / 448.0f, 1e-12f);
    const float inv = 1.0f / sc;
    *(uint16_t *)(EA_fp8 + base) = fd_f32x2_to_e4m3x2(y0 * inv, y1 * inv);
    if (lane == 0u) EA_sc[(size_t)r * nb64 + g] = sc;
}

/* Native Blackwell Block-Scaled (g64) W4A8 FP8 Dense Prefill GEMM: BM=128, BN=64, BK=64! */
__global__ void __launch_bounds__(256) k_flint_nvfp4_prefill_fp8_128x64(
    const uint8_t *__restrict__ A_fp8,
    const float   *__restrict__ A_sc,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t BM = 128u, BN = 64u, BK = 64u;
    const uint32_t bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    __shared__ __align__(16) uint8_t smA[BM][BK + 16];
    __shared__ __align__(16) uint8_t smB[BN][BK + 16];
    __shared__ float smAS[BM];
    __shared__ float smWS[BN];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u, nb64 = K >> 6u;
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t bk_idx = k0 >> 6u;
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t r = s * 64u + (tid >> 2u);
            const uint32_t c = (tid & 3u) << 4u;
            *(uint4 *)&smA[r][c] = (bm + r < M)
                ? __ldg((const uint4 *)(A_fp8 + (size_t)(bm + r) * K + k0 + c))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM) {
            smAS[tid] = (bm + tid < M) ? __ldg(&A_sc[(size_t)(bm + tid) * nb64 + bk_idx]) : 0.0f;
        }
        /* Exactly 1 block16 per thread: 4 consecutive lanes = 4 blocks of row r -> normalize to 64/w_smax! */
        {
            const uint32_t r = tid >> 2u;
            const uint32_t b = tid & 3u;
            const uint32_t gr = bn + r;
            const float sc_raw = (gr < N) ? fd_hw_e4m3_to_f32(__ldg(&W_scales[(size_t)gr * nb16 + (k0 >> 4u) + b])) : 0.0f;
            float w_smax = sc_raw;
            w_smax = fmaxf(w_smax, __shfl_xor_sync(0xFFFFFFFFu, w_smax, 1));
            w_smax = fmaxf(w_smax, __shfl_xor_sync(0xFFFFFFFFu, w_smax, 2));
            if (b == 0u) smWS[r] = w_smax * (1.0f / 64.0f);
            if (gr < N && w_smax > 0.0f) {
                const float sc = sc_raw * (64.0f / w_smax);
                const uint2 pk = __ldg((const uint2 *)(W_codes + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint16_t *dst = (uint16_t *)&smB[r][b << 4u];
                uint32_t w = pk.x;
                dst[0] = fd_f32x2_to_e4m3x2(fd_e2m1_f32(w & 15u) * sc, fd_e2m1_f32((w >> 4u) & 15u) * sc);
                dst[1] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 8u) & 15u) * sc, fd_e2m1_f32((w >> 12u) & 15u) * sc);
                dst[2] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 16u) & 15u) * sc, fd_e2m1_f32((w >> 20u) & 15u) * sc);
                dst[3] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 24u) & 15u) * sc, fd_e2m1_f32(w >> 28u) * sc);
                w = pk.y;
                dst[4] = fd_f32x2_to_e4m3x2(fd_e2m1_f32(w & 15u) * sc, fd_e2m1_f32((w >> 4u) & 15u) * sc);
                dst[5] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 8u) & 15u) * sc, fd_e2m1_f32((w >> 12u) & 15u) * sc);
                dst[6] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 16u) & 15u) * sc, fd_e2m1_f32((w >> 20u) & 15u) * sc);
                dst[7] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 24u) & 15u) * sc, fd_e2m1_f32(w >> 28u) * sc);
            } else {
                *(uint4 *)&smB[r][b << 4u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float d[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t ko = ks * 32u;
            uint32_t ar[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = wm + mi * 16u;
                ar[mi][0] = *(const uint32_t *)&smA[mr + gid][ko + tid4 * 4u];
                ar[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][ko + tid4 * 4u];
                ar[mi][2] = *(const uint32_t *)&smA[mr + gid][ko + 16u + tid4 * 4u];
                ar[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][ko + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nr = wn + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smB[nr + gid][ko + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smB[nr + gid][ko + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k32_e4m3(d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                                         ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], b0, b1);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float as0 = smAS[wm + mi * 16u + gid];
            const float as1 = smAS[wm + mi * 16u + gid + 8u];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float ws0 = smWS[wn + ni * 8u + tid4 * 2u];
                const float ws1 = smWS[wn + ni * 8u + tid4 * 2u + 1u];
                acc[mi][ni][0] = fmaf(d[mi][ni][0], as0 * ws0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(d[mi][ni][1], as0 * ws1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(d[mi][ni][2], as1 * ws0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(d[mi][ni][3], as1 * ws1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + wm + mi * 16u + gid, r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
            const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0] * ts0;
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1] * ts1;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2] * ts0;
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3] * ts1;
            }
        }
    }
}

/* Native Blackwell Zero-Gather Block-Scaled (g64) W4A8 FP8 Grouped-Expert MoE Prefill: BM=64, BN=64, BK=64! */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m64_fp8(
    const uint8_t *__restrict__ A_fp8,
    const float   *__restrict__ A_sc,
    const int32_t *__restrict__ gather_order,
    uint32_t topk,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    const float   *__restrict__ W_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    ts     = __ldg(&W_aux[e]);

    constexpr uint32_t BM = 64u, BN = 64u, BK = 64u;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u, nb64 = K >> 6u;
    const uint8_t *We_codes  = W_codes + (size_t)e * N * half_k;
    const uint8_t *We_scales = W_scales + (size_t)e * N * nb16;

    __shared__ __align__(16) uint8_t smA[BM][BK + 16];
    __shared__ __align__(16) uint8_t smB[BN][BK + 16];
    __shared__ float smAS[BM];
    __shared__ float smWS[BN];
    __shared__ uint32_t sm_src[BM];
    if (tid < BM) {
        if (tid < r_len) {
            sm_src[tid] = gather_order ? ((uint32_t)gather_order[r_base + tid] / topk) : (r_base + tid);
        } else {
            sm_src[tid] = 0u;
        }
    }
    __syncthreads();

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t bk_idx = k0 >> 6u;
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t r = s * 32u + (tid >> 2u);
            const uint32_t c = (tid & 3u) << 4u;
            *(uint4 *)&smA[r][c] = (r < r_len)
                ? __ldg((const uint4 *)(A_fp8 + (size_t)sm_src[r] * K + k0 + c))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM) {
            smAS[tid] = (tid < r_len) ? __ldg(&A_sc[(size_t)sm_src[tid] * nb64 + bk_idx]) : 0.0f;
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 128u + tid;
            const uint32_t r = idx >> 2u;
            const uint32_t b = idx & 3u;
            const uint32_t gr = bn + r;
            const float sc_raw = (gr < N) ? fd_hw_e4m3_to_f32(__ldg(&We_scales[(size_t)gr * nb16 + (k0 >> 4u) + b])) : 0.0f;
            float w_smax = sc_raw;
            w_smax = fmaxf(w_smax, __shfl_xor_sync(0xFFFFFFFFu, w_smax, 1));
            w_smax = fmaxf(w_smax, __shfl_xor_sync(0xFFFFFFFFu, w_smax, 2));
            if (b == 0u) smWS[r] = w_smax * (1.0f / 64.0f);
            if (gr < N && w_smax > 0.0f) {
                const float sc = sc_raw * (64.0f / w_smax);
                const uint2 pk = __ldg((const uint2 *)(We_codes + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint16_t *dst = (uint16_t *)&smB[r][b << 4u];
                uint32_t w = pk.x;
                dst[0] = fd_f32x2_to_e4m3x2(fd_e2m1_f32(w & 15u) * sc, fd_e2m1_f32((w >> 4u) & 15u) * sc);
                dst[1] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 8u) & 15u) * sc, fd_e2m1_f32((w >> 12u) & 15u) * sc);
                dst[2] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 16u) & 15u) * sc, fd_e2m1_f32((w >> 20u) & 15u) * sc);
                dst[3] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 24u) & 15u) * sc, fd_e2m1_f32(w >> 28u) * sc);
                w = pk.y;
                dst[4] = fd_f32x2_to_e4m3x2(fd_e2m1_f32(w & 15u) * sc, fd_e2m1_f32((w >> 4u) & 15u) * sc);
                dst[5] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 8u) & 15u) * sc, fd_e2m1_f32((w >> 12u) & 15u) * sc);
                dst[6] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 16u) & 15u) * sc, fd_e2m1_f32((w >> 20u) & 15u) * sc);
                dst[7] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 24u) & 15u) * sc, fd_e2m1_f32(w >> 28u) * sc);
            } else {
                *(uint4 *)&smB[r][b << 4u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float d[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t ko = ks * 32u;
            uint32_t ar[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = wm + mi * 16u;
                ar[mi][0] = *(const uint32_t *)&smA[mr + gid][ko + tid4 * 4u];
                ar[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][ko + tid4 * 4u];
                ar[mi][2] = *(const uint32_t *)&smA[mr + gid][ko + 16u + tid4 * 4u];
                ar[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][ko + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nr = wn + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smB[nr + gid][ko + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smB[nr + gid][ko + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k32_e4m3(d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                                         ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], b0, b1);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float as0 = smAS[wm + mi * 16u + gid];
            const float as1 = smAS[wm + mi * 16u + gid + 8u];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float ws0 = smWS[wn + ni * 8u + tid4 * 2u];
                const float ws1 = smWS[wn + ni * 8u + tid4 * 2u + 1u];
                acc[mi][ni][0] = fmaf(d[mi][ni][0], as0 * ws0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(d[mi][ni][1], as0 * ws1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(d[mi][ni][2], as1 * ws0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(d[mi][ni][3], as1 * ws1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t lr0 = wm + mi * 16u + gid, lr1 = lr0 + 8u;
        const uint32_t dst0 = (lr0 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr0] : (r_base + lr0)) : 0u;
        const uint32_t dst1 = (lr1 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr1] : (r_base + lr1)) : 0u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            if (lr0 < r_len) {
                if (c0 < N) Out[(size_t)dst0 * N + c0] = acc[mi][ni][0] * ts;
                if (c1 < N) Out[(size_t)dst0 * N + c1] = acc[mi][ni][1] * ts;
            }
            if (lr1 < r_len) {
                if (c0 < N) Out[(size_t)dst1 * N + c0] = acc[mi][ni][2] * ts;
                if (c1 < N) Out[(size_t)dst1 * N + c1] = acc[mi][ni][3] * ts;
            }
        }
    }
}

/* Lossless Pre-Scaled BF16 Dense Prefill MMA: BM=128, BN=128, BK=64, 256 threads (38.8 TFLOPS, 0.000000 rel_rmse!) */
__global__ void __launch_bounds__(256) k_flint_nvfp4_prefill_bf16_128x128(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t BM = 128u, BN = 128u, BK = 64u, PAD = 8u;
    const uint32_t bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 64u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    __syncthreads();

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t idx4 = tid + i * 256u;
            const uint32_t r = idx4 >> 4u, c = (idx4 & 15u) << 2u;
            if (bm + r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)(bm + r) * K + k0 + c));
                *(uint2 *)&smA[r][c] = make_uint2(fd_f32x2_to_bf16x2(v.x, v.y), fd_f32x2_to_bf16x2(v.z, v.w));
            } else {
                *(uint2 *)&smA[r][c] = make_uint2(0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 256u + tid;
            const uint32_t r = idx >> 2u, b = idx & 3u, gr = bn + r;
            uint4 *dst4 = (uint4 *)&smW[r][b << 4u];
            if (gr < N) {
                const float sc = fd_hw_e4m3_to_f32(__ldg(&W_scales[(size_t)gr * nb16 + (k0 >> 4u) + b]));
                const uint32_t sc2 = fd_f32x2_to_bf16x2(sc, sc);
                const uint2 pk = __ldg((const uint2 *)(W_codes + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint32_t w = pk.x;
                dst4[0] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
                w = pk.y;
                dst4[1] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = wm + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[mr + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[mr + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint32_t nr = wn + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[nr + gid][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smW[nr + gid][k_sub + 8u + tid4 * 2u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                                         acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + wm + mi * 16u + gid, r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
            const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0] * ts0;
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1] * ts1;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2] * ts0;
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3] * ts1;
            }
        }
    }
}

/* Zero-Gather Fused Gate+Up+SwiGLU Pre-Scaled BF16 Grouped-Expert MoE Prefill: BM=64, BN=64, BK=64! */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m64_bf16_gu(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    tsg    = __ldg(&Wg_aux[e]);
    const float    tsu    = __ldg(&Wu_aux[e]);

    constexpr uint32_t BM = 64u, BN = 64u, BK = 64u, PAD = 8u;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    const size_t exp_w_off = (size_t)e * N * half_k;
    const size_t exp_s_off = (size_t)e * N * nb16;
    const uint8_t *wg_base = Wg_codes + exp_w_off, *sg_base = Wg_scales + exp_s_off;
    const uint8_t *wu_base = Wu_codes + exp_w_off, *su_base = Wu_scales + exp_s_off;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ uint32_t sm_tok[BM];
    __shared__ uint32_t smLut[256];
    if (tid < BM) sm_tok[tid] = (tid < r_len) ? ((uint32_t)order[r_base + tid] / topk) : 0u;
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float ag[2][4][4], au[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ag[mi][ni][0] = ag[mi][ni][1] = ag[mi][ni][2] = ag[mi][ni][3] = 0.0f;
            au[mi][ni][0] = au[mi][ni][1] = au[mi][ni][2] = au[mi][ni][3] = 0.0f;
        }

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        /* Load A ONCE (reused by both Gate and Up!) */
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u, c = (idx4 & 15u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(X + (size_t)sm_tok[r] * K + k0 + c));
                *(uint2 *)&smA[r][c] = make_uint2(fd_f32x2_to_bf16x2(v.x, v.y), fd_f32x2_to_bf16x2(v.z, v.w));
            } else {
                *(uint2 *)&smA[r][c] = make_uint2(0u, 0u);
            }
        }
        /* Pass 1: Gate */
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 128u + tid;
            const uint32_t r = idx >> 2u, b = idx & 3u, gr = bn + r;
            uint4 *dst4 = (uint4 *)&smW[r][b << 4u];
            if (gr < N) {
                const float sc = fd_hw_e4m3_to_f32(__ldg(&sg_base[(size_t)gr * nb16 + (k0 >> 4u) + b]));
                const uint32_t sc2 = fd_f32x2_to_bf16x2(sc, sc);
                const uint2 pk = __ldg((const uint2 *)(wg_base + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint32_t w = pk.x;
                dst4[0] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
                w = pk.y;
                dst4[1] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (wm < r_len) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16u < r_len) {
                        const uint32_t mr = wm + mi * 16u;
                        a_reg[mi][0] = *(const uint32_t *)&smA[mr + gid][k_sub + tid4 * 2u];
                        a_reg[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + tid4 * 2u];
                        a_reg[mi][2] = *(const uint32_t *)&smA[mr + gid][k_sub + 8u + tid4 * 2u];
                        a_reg[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + 8u + tid4 * 2u];
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t nr = wn + ni * 8u;
                    const uint32_t b0 = *(const uint32_t *)&smW[nr + gid][k_sub + tid4 * 2u];
                    const uint32_t b1 = *(const uint32_t *)&smW[nr + gid][k_sub + 8u + tid4 * 2u];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        if (wm + mi * 16u < r_len) {
                            fd_mma_m16n8k16_bf16(ag[mi][ni][0], ag[mi][ni][1], ag[mi][ni][2], ag[mi][ni][3],
                                                 a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                                                 ag[mi][ni][0], ag[mi][ni][1], ag[mi][ni][2], ag[mi][ni][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();

        /* Pass 2: Up (reuses smA & smW!) */
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 128u + tid;
            const uint32_t r = idx >> 2u, b = idx & 3u, gr = bn + r;
            uint4 *dst4 = (uint4 *)&smW[r][b << 4u];
            if (gr < N) {
                const float sc = fd_hw_e4m3_to_f32(__ldg(&su_base[(size_t)gr * nb16 + (k0 >> 4u) + b]));
                const uint32_t sc2 = fd_f32x2_to_bf16x2(sc, sc);
                const uint2 pk = __ldg((const uint2 *)(wu_base + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint32_t w = pk.x;
                dst4[0] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
                w = pk.y;
                dst4[1] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (wm < r_len) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16u < r_len) {
                        const uint32_t mr = wm + mi * 16u;
                        a_reg[mi][0] = *(const uint32_t *)&smA[mr + gid][k_sub + tid4 * 2u];
                        a_reg[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + tid4 * 2u];
                        a_reg[mi][2] = *(const uint32_t *)&smA[mr + gid][k_sub + 8u + tid4 * 2u];
                        a_reg[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + 8u + tid4 * 2u];
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t nr = wn + ni * 8u;
                    const uint32_t b0 = *(const uint32_t *)&smW[nr + gid][k_sub + tid4 * 2u];
                    const uint32_t b1 = *(const uint32_t *)&smW[nr + gid][k_sub + 8u + tid4 * 2u];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        if (wm + mi * 16u < r_len) {
                            fd_mma_m16n8k16_bf16(au[mi][ni][0], au[mi][ni][1], au[mi][ni][2], au[mi][ni][3],
                                                 a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                                                 au[mi][ni][0], au[mi][ni][1], au[mi][ni][2], au[mi][ni][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t lr0 = wm + mi * 16u + gid, lr1 = lr0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            if (lr0 < r_len) {
                if (c0 < N) { float g = ag[mi][ni][0] * tsg; EA[(size_t)(r_base + lr0) * N + c0] = fd_round_bf16((g * fd_sigmoid(g)) * (au[mi][ni][0] * tsu)); }
                if (c1 < N) { float g = ag[mi][ni][1] * tsg; EA[(size_t)(r_base + lr0) * N + c1] = fd_round_bf16((g * fd_sigmoid(g)) * (au[mi][ni][1] * tsu)); }
            }
            if (lr1 < r_len) {
                if (c0 < N) { float g = ag[mi][ni][2] * tsg; EA[(size_t)(r_base + lr1) * N + c0] = fd_round_bf16((g * fd_sigmoid(g)) * (au[mi][ni][2] * tsu)); }
                if (c1 < N) { float g = ag[mi][ni][3] * tsg; EA[(size_t)(r_base + lr1) * N + c1] = fd_round_bf16((g * fd_sigmoid(g)) * (au[mi][ni][3] * tsu)); }
            }
        }
    }
}

/* Pre-Scaled BF16 Grouped-Expert MoE Down Prefill: BM=64, BN=64, BK=64! */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m64_bf16_down(
    const float   *__restrict__ EA,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    const float   *__restrict__ W_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    ts     = __ldg(&W_aux[e]);

    constexpr uint32_t BM = 64u, BN = 64u, BK = 64u, PAD = 8u;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    const uint8_t *We_codes  = W_codes + (size_t)e * N * half_k;
    const uint8_t *We_scales = W_scales + (size_t)e * N * nb16;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u, c = (idx4 & 15u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(EA + (size_t)(r_base + r) * K + k0 + c));
                *(uint2 *)&smA[r][c] = make_uint2(fd_f32x2_to_bf16x2(v.x, v.y), fd_f32x2_to_bf16x2(v.z, v.w));
            } else {
                *(uint2 *)&smA[r][c] = make_uint2(0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 128u + tid;
            const uint32_t r = idx >> 2u, b = idx & 3u, gr = bn + r;
            uint4 *dst4 = (uint4 *)&smW[r][b << 4u];
            if (gr < N) {
                const float sc = fd_hw_e4m3_to_f32(__ldg(&We_scales[(size_t)gr * nb16 + (k0 >> 4u) + b]));
                const uint32_t sc2 = fd_f32x2_to_bf16x2(sc, sc);
                const uint2 pk = __ldg((const uint2 *)(We_codes + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint32_t w = pk.x;
                dst4[0] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
                w = pk.y;
                dst4[1] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (wm < r_len) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16u < r_len) {
                        const uint32_t mr = wm + mi * 16u;
                        a_reg[mi][0] = *(const uint32_t *)&smA[mr + gid][k_sub + tid4 * 2u];
                        a_reg[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + tid4 * 2u];
                        a_reg[mi][2] = *(const uint32_t *)&smA[mr + gid][k_sub + 8u + tid4 * 2u];
                        a_reg[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + 8u + tid4 * 2u];
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t nr = wn + ni * 8u;
                    const uint32_t b0 = *(const uint32_t *)&smW[nr + gid][k_sub + tid4 * 2u];
                    const uint32_t b1 = *(const uint32_t *)&smW[nr + gid][k_sub + 8u + tid4 * 2u];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        if (wm + mi * 16u < r_len) {
                            fd_mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                                 a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                                                 acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t lr0 = wm + mi * 16u + gid, lr1 = lr0 + 8u;
        const uint32_t dst0 = (lr0 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr0] : (r_base + lr0)) : 0u;
        const uint32_t dst1 = (lr1 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr1] : (r_base + lr1)) : 0u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            if (lr0 < r_len) {
                if (c0 < N) Out[(size_t)dst0 * N + c0] = acc[mi][ni][0] * ts;
                if (c1 < N) Out[(size_t)dst0 * N + c1] = acc[mi][ni][1] * ts;
            }
            if (lr1 < r_len) {
                if (c0 < N) Out[(size_t)dst1 * N + c0] = acc[mi][ni][2] * ts;
                if (c1 < N) Out[(size_t)dst1 * N + c1] = acc[mi][ni][3] * ts;
            }
        }
    }
}

/* Prefill MMA (M > 16): smLut[256] + padded smA/smW + coalesced uint4 loads! */
__global__ void __launch_bounds__(128) k_flint_nvfp4_prefill_mma(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 64, PAD = 8;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ float    smS[BN][4];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const uint32_t n_blocks16 = K >> 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t b0 = k0 >> 4u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (bm + r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)(bm + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                uint32_t s4 = __ldg((const uint32_t *)(W_scales + (size_t)gr * n_blocks16 + b0));
                smS[tid][0] = fd_hw_e4m3_to_f32(s4 & 0xFFu);
                smS[tid][1] = fd_hw_e4m3_to_f32((s4 >> 8u) & 0xFFu);
                smS[tid][2] = fd_hw_e4m3_to_f32((s4 >> 16u) & 0xFFu);
                smS[tid][3] = fd_hw_e4m3_to_f32(s4 >> 24u);
            } else {
                smS[tid][0] = smS[tid][1] = smS[tid][2] = smS[tid][3] = 0.0f;
            }
        }
        {
            const uint32_t r  = tid >> 1u;
            const uint32_t h  = tid & 1u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                uint4 pk = __ldg((const uint4 *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + h * 16u));
                uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t b32 = words[w];
                    *(uint4 *)&smW[r][h * 32u + w * 8u] = make_uint4(
                        smLut[b32 & 0xFFu], smLut[(b32 >> 8u) & 0xFFu],
                        smLut[(b32 >> 16u) & 0xFFu], smLut[b32 >> 24u]);
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 4; ++w)
                    *(uint4 *)&smW[r][h * 32u + w * 8u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_base = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[m_base + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                const float sc0 = smS[n_base + tid4 * 2u + 0u][ks];
                const float sc1 = smS[n_base + tid4 * 2u + 1u][ks];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float d0, d1, d2, d3;
                    fd_mma_m16n8k16_bf16(d0, d1, d2, d3,
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                         b0_reg, b1_reg, 0.0f, 0.0f, 0.0f, 0.0f);
                    acc[mi][ni][0] = fmaf(d0, sc0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(d1, sc1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(d2, sc0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(d3, sc1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
            const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0] * ts0;
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1] * ts1;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2] * ts0;
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3] * ts1;
            }
        }
    }
}

/* ---- E2M3 (6.25 bpw) Decode + Prefill ---- */
template <int MAX_M>
__global__ void k_flint_e2m3_decode(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blocks32 = K >> 5u;
    const size_t row_bytes = (size_t)(K >> 2u) * 3u;
    const uint8_t *w_row = W_codes + (size_t)n * row_bytes;
    const uint8_t *s_row = W_scales + (size_t)n * n_blocks32;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t blk = lane; blk < n_blocks32; blk += 32u) {
        const float sc = fd_ue8m0_pow2((int32_t)__ldg(&s_row[blk]) - 127);
        const uint8_t *bp = w_row + (size_t)blk * 24u;
        float w32[32];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t b24 = (uint32_t)bp[3 * g] | ((uint32_t)bp[3 * g + 1] << 8u) | ((uint32_t)bp[3 * g + 2] << 16u);
            w32[4 * g + 0] = fd_e2m3_to_f32(b24 & 0x3Fu) * sc;
            w32[4 * g + 1] = fd_e2m3_to_f32((b24 >> 6u) & 0x3Fu) * sc;
            w32[4 * g + 2] = fd_e2m3_to_f32((b24 >> 12u) & 0x3Fu) * sc;
            w32[4 * g + 3] = fd_e2m3_to_f32((b24 >> 18u) & 0x3Fu) * sc;
        }
        const uint32_t k_off = blk << 5u;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < M) {
                const float4 *xp = (const float4 *)(X + (size_t)m * K + k_off);
                float dot = 0.0f;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    float4 xv = __ldg(&xp[g]);
                    dot = fmaf(xv.x, w32[4 * g + 0], dot);
                    dot = fmaf(xv.y, w32[4 * g + 1], dot);
                    dot = fmaf(xv.z, w32[4 * g + 2], dot);
                    dot = fmaf(xv.w, w32[4 * g + 3], dot);
                }
                acc[m] += dot;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = fd_warp_sum(acc[m]);
            if (lane == 0u) Out[(size_t)m * N + n] = v;
        }
    }
}

__global__ void __launch_bounds__(128) k_flint_e2m3_prefill_mma(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ float    smS[BN];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const uint32_t n_blocks32 = K >> 5u;
    const size_t row_bytes = (size_t)(K >> 2u) * 3u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t blk = k0 >> 5u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 3u;
            const uint32_t c = (idx4 & 7u) << 2u;
            if (bm + r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)(bm + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            smS[tid] = (gr < N) ? fd_ue8m0_pow2((int32_t)W_scales[(size_t)gr * n_blocks32 + blk] - 127) : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx = tid + i * 128u;
            const uint32_t r = idx >> 3u;
            const uint32_t g = idx & 7u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *bp = W_codes + (size_t)gr * row_bytes + (size_t)blk * 24u + g * 3u;
                uint32_t b24 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8u) | ((uint32_t)bp[2] << 16u);
                *(uint32_t *)&smW[r][g * 4u + 0u] = fd_f32x2_to_bf16x2(fd_e2m3_to_f32(b24 & 0x3Fu), fd_e2m3_to_f32((b24 >> 6u) & 0x3Fu));
                *(uint32_t *)&smW[r][g * 4u + 2u] = fd_f32x2_to_bf16x2(fd_e2m3_to_f32((b24 >> 12u) & 0x3Fu), fd_e2m3_to_f32((b24 >> 18u) & 0x3Fu));
            } else {
                *(uint32_t *)&smW[r][g * 4u + 0u] = 0u;
                *(uint32_t *)&smW[r][g * 4u + 2u] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_base = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[m_base + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                const float sc0 = smS[n_base + tid4 * 2u + 0u];
                const float sc1 = smS[n_base + tid4 * 2u + 1u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float d0, d1, d2, d3;
                    fd_mma_m16n8k16_bf16(d0, d1, d2, d3,
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                         b0_reg, b1_reg, 0.0f, 0.0f, 0.0f, 0.0f);
                    acc[mi][ni][0] = fmaf(d0, sc0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(d1, sc1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(d2, sc0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(d3, sc1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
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
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0];
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1];
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2];
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3];
            }
        }
    }
}

/* =========================================================================
 * 2. BF16 GEMV (M=1), Reg-Only BM=16 MMA (M=2..16), BM=64 MMA (M>16)
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_flint_bf16_gemv_m1(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint4 *w_row = (const uint4 *)(W_bf16 + (size_t)n * K);
    const uint32_t k8 = K >> 3u;
    float acc = 0.0f;
    for (uint32_t g = lane; g < k8; g += 32u) {
        uint4 wv = __ldg(&w_row[g]);
        const float4 *xp = (const float4 *)(X + (g << 3u));
        float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
        acc = fmaf(x0.x, fd_bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(x0.y, fd_bf16_to_f32(wv.x >> 16u), acc);
        acc = fmaf(x0.z, fd_bf16_to_f32(wv.y & 0xFFFFu), acc);
        acc = fmaf(x0.w, fd_bf16_to_f32(wv.y >> 16u), acc);
        acc = fmaf(x1.x, fd_bf16_to_f32(wv.z & 0xFFFFu), acc);
        acc = fmaf(x1.y, fd_bf16_to_f32(wv.z >> 16u), acc);
        acc = fmaf(x1.z, fd_bf16_to_f32(wv.w & 0xFFFFu), acc);
        acc = fmaf(x1.w, fd_bf16_to_f32(wv.w >> 16u), acc);
    }
    float v = fd_warp_sum(acc);
    if (lane == 0u) Out[n] = v;
}

/* High-occupancy BF16 Router/Small-N MMA (BN=8, 32 threads/CTA -> 32 CTAs for N=256, 8x more CTAs!) */
__global__ void __launch_bounds__(64) k_flint_bf16_m16_bn8_splitk(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    /* 1 CTA per 8 output rows x 2 warps (warp 0 = first half of K, warp 1 = second half of K) -> 32 CTAs, 64 threads!
     * Or even better: 4 rows/CTA (64 CTAs on 48 SMs!), 4 warps = 1 warp/row, exact FP32 warp-sum (0-ULP identical to M=1!) */
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t tid     = threadIdx.x;
    /* Clean 1 warp/row, 2 warps/CTA = 128 CTAs for N=256! Shared smX[16][256] BF16 (8 KB) */
    const uint32_t row_n = blockIdx.x * 2u + warp_id;
    if (row_n >= N) return;

    __shared__ uint16_t smX[16][256];
    const uint4 *w_row = (const uint4 *)(W_bf16 + (size_t)row_n * K);

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        /* 64 threads load M x 256 floats -> BF16 into smX */
        for (uint32_t i = tid; i < M * 64u; i += 64u) {
            const uint32_t r = i >> 6u;
            const uint32_t c = (i & 63u) << 2u;
            float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
            *(uint32_t *)&smX[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
            *(uint32_t *)&smX[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
        }
        __syncthreads();

        /* 32 lanes x 8 BF16 weights = 256 elements = 1 uint4 load per lane! */
        uint4 wv = __ldg(&w_row[(k0 >> 3u) + lane]);
        float w0 = fd_bf16_to_f32(wv.x & 0xFFFFu), w1 = fd_bf16_to_f32(wv.x >> 16u);
        float w2 = fd_bf16_to_f32(wv.y & 0xFFFFu), w3 = fd_bf16_to_f32(wv.y >> 16u);
        float w4 = fd_bf16_to_f32(wv.z & 0xFFFFu), w5 = fd_bf16_to_f32(wv.z >> 16u);
        float w6 = fd_bf16_to_f32(wv.w & 0xFFFFu), w7 = fd_bf16_to_f32(wv.w >> 16u);

        const uint32_t c8 = lane << 3u;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if ((uint32_t)m < M) {
                uint4 xv = *(const uint4 *)&smX[m][c8];
                float a = acc[m];
                a = fmaf(fd_bf16_to_f32(xv.x & 0xFFFFu), w0, a);
                a = fmaf(fd_bf16_to_f32(xv.x >> 16u),    w1, a);
                a = fmaf(fd_bf16_to_f32(xv.y & 0xFFFFu), w2, a);
                a = fmaf(fd_bf16_to_f32(xv.y >> 16u),    w3, a);
                a = fmaf(fd_bf16_to_f32(xv.z & 0xFFFFu), w4, a);
                a = fmaf(fd_bf16_to_f32(xv.z >> 16u),    w5, a);
                a = fmaf(fd_bf16_to_f32(xv.w & 0xFFFFu), w6, a);
                a = fmaf(fd_bf16_to_f32(xv.w >> 16u),    w7, a);
                acc[m] = a;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if ((uint32_t)m < M) {
            float v = fd_warp_sum(acc[m]);
            if (lane == 0u) Out[(size_t)m * N + row_n] = v;
        }
    }
}

/* 128B Cache-Line Coalesced BM=16, BN=64, BK=64 BF16 MMA (Router M=4/8 + ALL 5 DFlash2 layers!) */
__global__ void __launch_bounds__(128) k_flint_bf16_m16_regonly(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 64, BK = 64, PAD = 8;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    const uint32_t r0_s = warp * 16u + gid;
    const uint32_t r1_s = r0_s + 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        /* 8 lanes/row * 16B = 128B full cache-line coalesced BF16 loads! 16 rows/step * 4 = 64 rows */
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c8 = (tid & 7u) << 3u;
            const uint32_t gr = bn + r;
            *(uint4 *)&smW[r][c8] = (gr < N)
                ? __ldg((const uint4 *)(W_bf16 + (size_t)gr * K + k0 + c8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = *(const uint32_t *)&smW[r0_s][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smW[r0_s][k_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_bf16(a0_0, a0_1, a0_2, a0_3, a0, a1, a2, a3, b0, b1, a0_0, a0_1, a0_2, a0_3);
            }
            {
                const uint32_t b0 = *(const uint32_t *)&smW[r1_s][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smW[r1_s][k_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_bf16(a1_0, a1_1, a1_2, a1_3, a0, a1, a2, a3, b0, b1, a1_0, a1_1, a1_2, a1_3);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = bn + warp * 16u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u, c2 = c0 + 8u, c3 = c2 + 1u;
    if (gid < M) {
        if (c0 < N) Out[(size_t)gid * N + c0] = a0_0;
        if (c1 < N) Out[(size_t)gid * N + c1] = a0_1;
        if (c2 < N) Out[(size_t)gid * N + c2] = a1_0;
        if (c3 < N) Out[(size_t)gid * N + c3] = a1_1;
    }
    if (gid + 8u < M) {
        if (c0 < N) Out[(size_t)(gid + 8u) * N + c0] = a0_2;
        if (c1 < N) Out[(size_t)(gid + 8u) * N + c1] = a0_3;
        if (c2 < N) Out[(size_t)(gid + 8u) * N + c2] = a1_2;
        if (c3 < N) Out[(size_t)(gid + 8u) * N + c3] = a1_3;
    }
}

__global__ void __launch_bounds__(128) k_flint_bf16_gemm_mma(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 3u;
            const uint32_t c = (idx4 & 7u) << 2u;
            if (bm + r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)(bm + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx8 = tid + i * 128u;
            const uint32_t r = idx8 >> 2u;
            const uint32_t c = (idx8 & 3u) << 3u;
            if (bn + r < N) {
                *(uint4 *)&smW[r][c] = __ldg((const uint4 *)(W_bf16 + (size_t)(bn + r) * K + k0 + c));
            } else {
                *(uint4 *)&smW[r][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_base = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[m_base + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                         b0_reg, b1_reg,
                                         acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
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
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0];
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1];
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2];
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3];
            }
        }
    }
}

/* =========================================================================
 * 3. MoE Kernels:
 *    - M=1: 4 warps/CTA uint2 Fused Gate+Up+SwiGLU + Down (230+ GB/s!)
 *    - M=2..16 (c=4 & M=8 verify!): Deduplicated Grouped-Expert Reg-Only BM=16 MMA
 *      (Fused Gate+Up+SwiGLU + Down — ZERO smW, ZERO redundant expert reads!)
 *    - M>16: smLut[256] Grouped-Expert BM=32 MMA
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_gate_up_swiglu_m1(
    const float   *__restrict__ X,
    const int32_t *__restrict__ pick,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K) {
    const uint32_t slot    = blockIdx.y;
    const uint32_t e       = (uint32_t)pick[slot];
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blocks16 = K >> 4u;
    const size_t row_w_off = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_s_off = ((size_t)e * N + n) * n_blocks16;
    const uint2   *wg_row = (const uint2 *)(Wg_codes + row_w_off);
    const uint8_t *sg_row = Wg_scales + row_s_off;
    const uint2   *wu_row = (const uint2 *)(Wu_codes + row_w_off);
    const uint8_t *su_row = Wu_scales + row_s_off;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks16; blk += 32u) {
        const float4 *xp = (const float4 *)(X + (blk << 4u));
        const uint2 pkg = __ldg(&wg_row[blk]);
        acc_g = fmaf(fd_dot16_nvfp4_word(xp, pkg.x, pkg.y), fd_hw_e4m3_to_f32(__ldg(&sg_row[blk])), acc_g);
        const uint2 pku = __ldg(&wu_row[blk]);
        acc_u = fmaf(fd_dot16_nvfp4_word(xp, pku.x, pku.y), fd_hw_e4m3_to_f32(__ldg(&su_row[blk])), acc_u);
    }
    float g = fd_warp_sum(acc_g);
    float u = fd_warp_sum(acc_u);
    if (lane == 0u) {
        g *= __ldg(&Wg_aux[e]);
        u *= __ldg(&Wu_aux[e]);
        EA[(size_t)slot * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
    }
}

__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_down_m1(
    const float   *__restrict__ EA,
    const int32_t *__restrict__ pick,
    const uint8_t *__restrict__ Wd_codes,
    const uint8_t *__restrict__ Wd_scales,
    const float   *__restrict__ Wd_aux,
    float         *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t slot    = blockIdx.y;
    const uint32_t e       = (uint32_t)pick[slot];
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blocks16 = K >> 4u;
    const size_t row_w_off = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_s_off = ((size_t)e * N + n) * n_blocks16;
    const uint2   *w_row = (const uint2 *)(Wd_codes + row_w_off);
    const uint8_t *s_row = Wd_scales + row_s_off;
    const float *xs = EA + (size_t)slot * K;

    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks16; blk += 32u) {
        const uint2 pk = __ldg(&w_row[blk]);
        acc = fmaf(fd_dot16_nvfp4_word((const float4 *)(xs + (blk << 4u)), pk.x, pk.y), fd_hw_e4m3_to_f32(__ldg(&s_row[blk])), acc);
    }
    float v = fd_warp_sum(acc);
    if (lane == 0u) EY[(size_t)slot * N + n] = v * __ldg(&Wd_aux[e]);
}

/* Fast Parallel MoE Tile Builder for small M<=16 (slots <= 96): ~3 us vs 18 us! */
__global__ void __launch_bounds__(256) k_flint_moe_build_tiles_fast(
    const int32_t *__restrict__ pick,
    int32_t       *__restrict__ offsets,
    int32_t       *__restrict__ order,
    int32_t       *__restrict__ tile_exp,
    int32_t       *__restrict__ tile_start,
    int32_t       *__restrict__ tile_len,
    int32_t       *__restrict__ num_tiles,
    uint32_t slots, uint32_t experts) {
    __shared__ int32_t sm_pick[96];
    __shared__ int32_t sm_warp_cnt[8];
    __shared__ int32_t sm_warp_act[8];
    const uint32_t t    = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;

    if (t < slots) sm_pick[t] = pick[t];
    __syncthreads();

    int32_t cnt = 0;
    uint8_t my_pos[16];
    if (t < experts) {
        for (uint32_t i = 0u; i < slots; ++i) {
            if (sm_pick[i] == (int32_t)t) {
                if (cnt < 16) my_pos[cnt] = (uint8_t)i;
                ++cnt;
            }
        }
    }
    int32_t act = (cnt > 0) ? 1 : 0;

    /* Inclusive warp scan for cnt and act */
    int32_t c_scan = cnt, a_scan = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t nc = __shfl_up_sync(0xFFFFFFFFu, c_scan, off);
        int32_t na = __shfl_up_sync(0xFFFFFFFFu, a_scan, off);
        if ((int)lane >= off) { c_scan += nc; a_scan += na; }
    }
    if (lane == 31u) { sm_warp_cnt[warp] = c_scan; sm_warp_act[warp] = a_scan; }
    __syncthreads();

    /* Prefix sum over 8 warp totals (in lane 0..7 of warp 0) */
    if (warp == 0u && lane < 8u) {
        int32_t wc = sm_warp_cnt[lane], wa = sm_warp_act[lane];
        int32_t wc_in = wc, wa_in = wa;
        for (int off = 1; off < 8; off <<= 1) {
            int32_t pc = __shfl_up_sync(0xFFu, wc, off);
            int32_t pa = __shfl_up_sync(0xFFu, wa, off);
            if ((int)lane >= off) { wc += pc; wa += pa; }
        }
        sm_warp_cnt[lane] = wc - wc_in;
        sm_warp_act[lane] = wa - wa_in;
        if (lane == 7u) {
            offsets[experts] = wc;
            num_tiles[0] = wa;
        }
    }
    __syncthreads();

    if (t < experts) {
        int32_t start = sm_warp_cnt[warp] + (c_scan - cnt);
        int32_t tidx  = sm_warp_act[warp] + (a_scan - act);
        offsets[t] = start;
        if (cnt > 0) {
            tile_exp[tidx]   = (int32_t)t;
            tile_start[tidx] = start;
            tile_len[tidx]   = cnt;
            for (int j = 0; j < cnt; ++j) order[start + j] = (int32_t)my_pos[j];
        }
    }
}

__global__ void k_flint_moe_build_tiles(
    const int32_t *__restrict__ pick,
    int32_t       *__restrict__ offsets,
    int32_t       *__restrict__ order,
    int32_t       *__restrict__ tile_exp,
    int32_t       *__restrict__ tile_start,
    int32_t       *__restrict__ tile_len,
    int32_t       *__restrict__ num_tiles,
    uint32_t slots, uint32_t experts, int32_t tile_bm) {
    __shared__ int32_t counts[256];
    __shared__ int32_t starts[256];
    const uint32_t t = threadIdx.x;
    int32_t c = 0;
    if (t < experts) {
        for (uint32_t i = 0; i < slots; ++i) if (pick[i] == (int32_t)t) ++c;
        counts[t] = c;
    }
    __syncthreads();
    if (t == 0u) {
        int32_t sum = 0, nt = 0;
        for (uint32_t e = 0u; e < experts; ++e) {
            starts[e] = sum;
            offsets[e] = sum;
            int32_t cnt = counts[e];
            for (int32_t off = 0; off < cnt; off += tile_bm) {
                int32_t len = (cnt - off < tile_bm) ? (cnt - off) : tile_bm;
                tile_exp[nt] = (int32_t)e;
                tile_start[nt] = sum + off;
                tile_len[nt] = len;
                ++nt;
            }
            sum += cnt;
        }
        offsets[experts] = sum;
        num_tiles[0] = nt;
    }
    __syncthreads();
    if (t < experts) {
        int32_t at = starts[t];
        for (uint32_t i = 0; i < slots; ++i) if (pick[i] == (int32_t)t) order[at++] = (int32_t)i;
    }
}

__global__ void k_flint_gather_rows(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    float         *__restrict__ XS,
    uint32_t slots, uint32_t hidden, uint32_t topk) {
    const uint32_t s = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= slots || c >= hidden) return;
    const uint32_t m = (uint32_t)order[s] / topk;
    XS[(size_t)s * hidden + c] = X[(size_t)m * hidden + c];
}

/* 128B-Coalesced Zero-Gather Deduplicated Grouped-Expert Fused Gate+Up+SwiGLU BM=16 BN=64 BK=256 MMA (M=2..16!) */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_gu_m16_regonly(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 16, BN = 64, BK = 256;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + 8];
    __shared__ uint8_t  smC[BN][128 + 4];
    __shared__ uint8_t  smS[BN][16 + 4];
    __shared__ uint32_t smLut[256];

    const uint32_t nb16 = K >> 4u;
    const size_t exp_w_off = (size_t)e * N * (K >> 1u);
    const size_t exp_s_off = (size_t)e * N * nb16;
    const uint8_t *wg_base = Wg_codes + exp_w_off;
    const uint8_t *sg_base = Wg_scales + exp_s_off;
    const uint8_t *wu_base = Wu_codes + exp_w_off;
    const uint8_t *su_base = Wu_scales + exp_s_off;

    /* Fast 250+ GB/s contiguous warp-per-row path for r_len == 1 (77% of MoE tiles at M=4/5/8!) */
    if (r_len == 1u) {
        float *smX = (float *)&smA[0][0]; /* 8448B >= 2048*4B = 8192B! */
        const uint32_t tok_m = (uint32_t)order[r_base] / topk;
        const float *x_src = X + (size_t)tok_m * K;
        for (uint32_t c = tid * 4u; c < K; c += 512u) {
            *(float4 *)(smX + c) = __ldg((const float4 *)(x_src + c));
        }
        __syncthreads();
        const float tsg = __ldg(&Wg_aux[e]);
        const float tsu = __ldg(&Wu_aux[e]);
        for (uint32_t rr = 0u; rr < 16u; ++rr) {
            const uint32_t n = bn + rr * 4u + warp;
            if (n >= N) break;
            const uint2   *wg_row = (const uint2 *)(wg_base + (size_t)n * (K >> 1u));
            const uint8_t *sg_row = sg_base + (size_t)n * nb16;
            const uint2   *wu_row = (const uint2 *)(wu_base + (size_t)n * (K >> 1u));
            const uint8_t *su_row = su_base + (size_t)n * nb16;
            float acc_g = 0.0f, acc_u = 0.0f;
            for (uint32_t blk = lane; blk < nb16; blk += 32u) {
                const float4 *xp = (const float4 *)(smX + (blk << 4u));
                const uint2 pkg = __ldg(&wg_row[blk]);
                acc_g = fmaf(fd_dot16_nvfp4_word_smem(xp, pkg.x, pkg.y), fd_hw_e4m3_to_f32(__ldg(&sg_row[blk])), acc_g);
                const uint2 pku = __ldg(&wu_row[blk]);
                acc_u = fmaf(fd_dot16_nvfp4_word_smem(xp, pku.x, pku.y), fd_hw_e4m3_to_f32(__ldg(&su_row[blk])), acc_u);
            }
            float g = fd_warp_sum(acc_g);
            float u = fd_warp_sum(acc_u);
            if (lane == 0u) {
                g *= tsg; u *= tsu;
                EA[(size_t)r_base * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
            }
        }
        return;
    }

    __shared__ uint32_t sm_tok[BM];
    if (tid < r_len) sm_tok[tid] = (uint32_t)order[r_base + tid] / topk;
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float ag0_0 = 0.0f, ag0_1 = 0.0f, ag0_2 = 0.0f, ag0_3 = 0.0f;
    float ag1_0 = 0.0f, ag1_1 = 0.0f, ag1_2 = 0.0f, ag1_3 = 0.0f;
    float au0_0 = 0.0f, au0_1 = 0.0f, au0_2 = 0.0f, au0_3 = 0.0f;
    float au1_0 = 0.0f, au1_1 = 0.0f, au1_2 = 0.0f, au1_3 = 0.0f;
    const uint32_t r0_s = warp * 16u + gid;
    const uint32_t r1_s = r0_s + 8u;
    const uint32_t sc_r0 = warp * 16u + tid4 * 2u;
    const uint32_t sc_r1 = sc_r0 + 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 6u;
            const uint32_t c = (idx4 & 63u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(X + (size_t)sm_tok[r] * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        /* Pass 1: Gate */
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(wg_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 64u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(sg_base + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = smLut[smC[r0_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
                ag0_0 = fmaf(d0, sc0, ag0_0); ag0_1 = fmaf(d1, sc1, ag0_1);
                ag0_2 = fmaf(d2, sc0, ag0_2); ag0_3 = fmaf(d3, sc1, ag0_3);
            }
            {
                const uint32_t b0 = smLut[smC[r1_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r1_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r1][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r1 + 1u][ks]);
                ag1_0 = fmaf(d0, sc0, ag1_0); ag1_1 = fmaf(d1, sc1, ag1_1);
                ag1_2 = fmaf(d2, sc0, ag1_2); ag1_3 = fmaf(d3, sc1, ag1_3);
            }
        }
        __syncthreads();

        /* Pass 2: Up (reuses smA & smC/smS -> keeps smem at 19.2 KB for 5 CTAs/SM!) */
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(wu_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 64u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(su_base + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = smLut[smC[r0_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
                au0_0 = fmaf(d0, sc0, au0_0); au0_1 = fmaf(d1, sc1, au0_1);
                au0_2 = fmaf(d2, sc0, au0_2); au0_3 = fmaf(d3, sc1, au0_3);
            }
            {
                const uint32_t b0 = smLut[smC[r1_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r1_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r1][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r1 + 1u][ks]);
                au1_0 = fmaf(d0, sc0, au1_0); au1_1 = fmaf(d1, sc1, au1_1);
                au1_2 = fmaf(d2, sc0, au1_2); au1_3 = fmaf(d3, sc1, au1_3);
            }
        }
        __syncthreads();
    }

    const float tsg = __ldg(&Wg_aux[e]);
    const float tsu = __ldg(&Wu_aux[e]);
    const uint32_t c0 = bn + warp * 16u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u, c2 = c0 + 8u, c3 = c2 + 1u;
    if (gid < r_len) {
        if (c0 < N) { float g = ag0_0 * tsg; EA[(size_t)(r_base + gid) * N + c0] = fd_round_bf16((g * fd_sigmoid(g)) * (au0_0 * tsu)); }
        if (c1 < N) { float g = ag0_1 * tsg; EA[(size_t)(r_base + gid) * N + c1] = fd_round_bf16((g * fd_sigmoid(g)) * (au0_1 * tsu)); }
        if (c2 < N) { float g = ag1_0 * tsg; EA[(size_t)(r_base + gid) * N + c2] = fd_round_bf16((g * fd_sigmoid(g)) * (au1_0 * tsu)); }
        if (c3 < N) { float g = ag1_1 * tsg; EA[(size_t)(r_base + gid) * N + c3] = fd_round_bf16((g * fd_sigmoid(g)) * (au1_1 * tsu)); }
    }
    if (gid + 8u < r_len) {
        if (c0 < N) { float g = ag0_2 * tsg; EA[(size_t)(r_base + gid + 8u) * N + c0] = fd_round_bf16((g * fd_sigmoid(g)) * (au0_2 * tsu)); }
        if (c1 < N) { float g = ag0_3 * tsg; EA[(size_t)(r_base + gid + 8u) * N + c1] = fd_round_bf16((g * fd_sigmoid(g)) * (au0_3 * tsu)); }
        if (c2 < N) { float g = ag1_2 * tsg; EA[(size_t)(r_base + gid + 8u) * N + c2] = fd_round_bf16((g * fd_sigmoid(g)) * (au1_2 * tsu)); }
        if (c3 < N) { float g = ag1_3 * tsg; EA[(size_t)(r_base + gid + 8u) * N + c3] = fd_round_bf16((g * fd_sigmoid(g)) * (au1_3 * tsu)); }
    }
}

/* 128B-Coalesced Deduplicated Grouped-Expert Down BM=16 BN=64 BK=256 MMA (M=2..16!) */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_down_m16_regonly(
    const float   *__restrict__ EA,
    const uint8_t *__restrict__ Wd_codes,
    const uint8_t *__restrict__ Wd_scales,
    const float   *__restrict__ Wd_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 16, BN = 64, BK = 256;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + 8];
    __shared__ uint8_t  smC[BN][128 + 4];
    __shared__ uint8_t  smS[BN][16 + 4];
    __shared__ uint32_t smLut[256];

    const uint32_t nb16 = K >> 4u;
    const uint8_t *w_base = Wd_codes + (size_t)e * N * (K >> 1u);
    const uint8_t *s_base = Wd_scales + (size_t)e * N * nb16;

    /* Fast 250+ GB/s contiguous warp-per-row path for r_len == 1! */
    if (r_len == 1u) {
        float *smX = (float *)&smA[0][0]; /* 8448B >= 512*4B = 2048B! */
        const float *x_src = EA + (size_t)r_base * K;
        for (uint32_t c = tid * 4u; c < K; c += 512u) {
            *(float4 *)(smX + c) = __ldg((const float4 *)(x_src + c));
        }
        __syncthreads();
        const float ts = __ldg(&Wd_aux[e]);
        const uint32_t dst0 = (uint32_t)scatter_order[r_base];
        for (uint32_t rr = 0u; rr < 16u; ++rr) {
            const uint32_t n = bn + rr * 4u + warp;
            if (n >= N) break;
            const uint2   *w_row = (const uint2 *)(w_base + (size_t)n * (K >> 1u));
            const uint8_t *s_row = s_base + (size_t)n * nb16;
            float acc = 0.0f;
            for (uint32_t blk = lane; blk < nb16; blk += 32u) {
                const uint2 pk = __ldg(&w_row[blk]);
                acc = fmaf(fd_dot16_nvfp4_word_smem((const float4 *)(smX + (blk << 4u)), pk.x, pk.y),
                           fd_hw_e4m3_to_f32(__ldg(&s_row[blk])), acc);
            }
            float v = fd_warp_sum(acc);
            if (lane == 0u) EY[(size_t)dst0 * N + n] = v * ts;
        }
        return;
    }

    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    const uint32_t r0_s = warp * 16u + gid;
    const uint32_t r1_s = r0_s + 8u;
    const uint32_t sc_r0 = warp * 16u + tid4 * 2u;
    const uint32_t sc_r1 = sc_r0 + 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 6u;
            const uint32_t c = (idx4 & 63u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(EA + (size_t)(r_base + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(w_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 64u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(s_base + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = smLut[smC[r0_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
                a0_0 = fmaf(d0, sc0, a0_0); a0_1 = fmaf(d1, sc1, a0_1);
                a0_2 = fmaf(d2, sc0, a0_2); a0_3 = fmaf(d3, sc1, a0_3);
            }
            {
                const uint32_t b0 = smLut[smC[r1_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r1_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r1][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r1 + 1u][ks]);
                a1_0 = fmaf(d0, sc0, a1_0); a1_1 = fmaf(d1, sc1, a1_1);
                a1_2 = fmaf(d2, sc0, a1_2); a1_3 = fmaf(d3, sc1, a1_3);
            }
        }
        __syncthreads();
    }

    const float ts = __ldg(&Wd_aux[e]);
    const uint32_t c0 = bn + warp * 16u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u, c2 = c0 + 8u, c3 = c2 + 1u;
    if (gid < r_len) {
        const uint32_t dst0 = (uint32_t)scatter_order[r_base + gid];
        if (c0 < N) EY[(size_t)dst0 * N + c0] = a0_0 * ts;
        if (c1 < N) EY[(size_t)dst0 * N + c1] = a0_1 * ts;
        if (c2 < N) EY[(size_t)dst0 * N + c2] = a1_0 * ts;
        if (c3 < N) EY[(size_t)dst0 * N + c3] = a1_1 * ts;
    }
    if (gid + 8u < r_len) {
        const uint32_t dst1 = (uint32_t)scatter_order[r_base + gid + 8u];
        if (c0 < N) EY[(size_t)dst1 * N + c0] = a0_2 * ts;
        if (c1 < N) EY[(size_t)dst1 * N + c1] = a0_3 * ts;
        if (c2 < N) EY[(size_t)dst1 * N + c2] = a1_2 * ts;
        if (c3 < N) EY[(size_t)dst1 * N + c3] = a1_3 * ts;
    }
}

/* Prefill Grouped-Expert BM=32, BN=64, BK=64 Tensor Core MMA (smLut[256] + padded smem!) */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m32_mma(
    const float   *__restrict__ XS,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    const float   *__restrict__ W_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    ts     = __ldg(&W_aux[e]);

    constexpr int BM = 32, BN = 64, BK = 64, PAD = 8;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 16u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    const uint32_t n_blocks16 = K >> 4u;
    const uint8_t *We_codes  = W_codes + (size_t)e * N * (K >> 1u);
    const uint8_t *We_scales = W_scales + (size_t)e * N * n_blocks16;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ float    smS[BN][4];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[ni][r] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t b0 = k0 >> 4u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(XS + (size_t)(r_base + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                uint32_t s4 = __ldg((const uint32_t *)(We_scales + (size_t)gr * n_blocks16 + b0));
                smS[tid][0] = fd_hw_e4m3_to_f32(s4 & 0xFFu);
                smS[tid][1] = fd_hw_e4m3_to_f32((s4 >> 8u) & 0xFFu);
                smS[tid][2] = fd_hw_e4m3_to_f32((s4 >> 16u) & 0xFFu);
                smS[tid][3] = fd_hw_e4m3_to_f32(s4 >> 24u);
            } else {
                smS[tid][0] = smS[tid][1] = smS[tid][2] = smS[tid][3] = 0.0f;
            }
        }
        {
            const uint32_t r  = tid >> 1u;
            const uint32_t h  = tid & 1u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                uint4 pk = __ldg((const uint4 *)(We_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + h * 16u));
                uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t b32 = words[w];
                    *(uint4 *)&smW[r][h * 32u + w * 8u] = make_uint4(
                        smLut[b32 & 0xFFu], smLut[(b32 >> 8u) & 0xFFu],
                        smLut[(b32 >> 16u) & 0xFFu], smLut[b32 >> 24u]);
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 4; ++w)
                    *(uint4 *)&smW[r][h * 32u + w * 8u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[warp_m + gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[warp_m + gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[warp_m + gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[warp_m + gid + 8u][k_sub + 8u + tid4 * 2u];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                const float sc0 = smS[n_base + tid4 * 2u + 0u][ks];
                const float sc1 = smS[n_base + tid4 * 2u + 1u][ks];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_reg, b1_reg, 0.0f, 0.0f, 0.0f, 0.0f);
                acc[ni][0] = fmaf(d0, sc0, acc[ni][0]);
                acc[ni][1] = fmaf(d1, sc1, acc[ni][1]);
                acc[ni][2] = fmaf(d2, sc0, acc[ni][2]);
                acc[ni][3] = fmaf(d3, sc1, acc[ni][3]);
            }
        }
        __syncthreads();
    }

    const uint32_t lr0 = warp_m + gid, lr1 = warp_m + gid + 8u;
    const uint32_t dst0 = (lr0 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr0] : (r_base + lr0)) : 0u;
    const uint32_t dst1 = (lr1 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr1] : (r_base + lr1)) : 0u;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
        const uint32_t c1 = c0 + 1u;
        if (lr0 < r_len) {
            if (c0 < N) Out[(size_t)dst0 * N + c0] = acc[ni][0] * ts;
            if (c1 < N) Out[(size_t)dst0 * N + c1] = acc[ni][1] * ts;
        }
        if (lr1 < r_len) {
            if (c0 < N) Out[(size_t)dst1 * N + c0] = acc[ni][2] * ts;
            if (c1 < N) Out[(size_t)dst1 * N + c1] = acc[ni][3] * ts;
        }
    }
}

/* =========================================================================
 * 4. Flint Glue Kernels + Tensor Core MMA Prefill FlashAttention
 * ========================================================================= */

__global__ void k_flint_embed_bf16(
    const uint32_t *__restrict__ ids,
    const uint16_t *__restrict__ emb,
    float          *__restrict__ resid,
    uint32_t rows, uint32_t hidden) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= hidden) return;
    const uint32_t tok = ids[r];
    resid[(size_t)r * hidden + c] = fd_bf16_to_f32(__ldg(&emb[(size_t)tok * hidden + c]));
}

__global__ void k_flint_rms_norm(
    const float    *__restrict__ R,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, float eps) {
    __shared__ float part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    const float *x = R + (size_t)row * width;
    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float v = x[i];
        sum = fmaf(v, v, sum);
    }
    sum = fd_warp_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = fd_round_bf16(x[i] * inv * fd_bf16_to_f32(__ldg(&w[i])));
    }
}

__global__ void k_flint_add_norm(
    float          *__restrict__ R,
    const float    *__restrict__ X,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, float eps) {
    __shared__ float part[16];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    float *r_row = R + (size_t)row * width;
    const float *x_row = X + (size_t)row * width;
    if (width == 2048u && blockDim.x == 256u) {
        /* 256 threads x 2 float4s = 2048 floats, register-cached (0 second read of R!) */
        float4 v0 = *reinterpret_cast<const float4 *>(r_row + t * 4u);
        float4 x0 = __ldg(reinterpret_cast<const float4 *>(x_row + t * 4u));
        float4 v1 = *reinterpret_cast<const float4 *>(r_row + (t + 256u) * 4u);
        float4 x1 = __ldg(reinterpret_cast<const float4 *>(x_row + (t + 256u) * 4u));
        v0.x += x0.x; v0.y += x0.y; v0.z += x0.z; v0.w += x0.w;
        v1.x += x1.x; v1.y += x1.y; v1.z += x1.z; v1.w += x1.w;
        *reinterpret_cast<float4 *>(r_row + t * 4u) = v0;
        *reinterpret_cast<float4 *>(r_row + (t + 256u) * 4u) = v1;
        if (!w || !out) return;
        float sum = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        sum = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sum))));
        sum = fd_warp_sum(sum);
        if ((t & 31u) == 0u) part[t >> 5u] = sum;
        __syncthreads();
        float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
        const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
        float *y = out + (size_t)row * 2048u;
        uint2 w0 = __ldg(reinterpret_cast<const uint2 *>(w + t * 4u));
        uint2 w1 = __ldg(reinterpret_cast<const uint2 *>(w + (t + 256u) * 4u));
        *reinterpret_cast<float4 *>(y + t * 4u) = make_float4(
            fd_round_bf16(v0.x * inv * fd_bf16_to_f32(w0.x & 0xFFFFu)),
            fd_round_bf16(v0.y * inv * fd_bf16_to_f32(w0.x >> 16u)),
            fd_round_bf16(v0.z * inv * fd_bf16_to_f32(w0.y & 0xFFFFu)),
            fd_round_bf16(v0.w * inv * fd_bf16_to_f32(w0.y >> 16u)));
        *reinterpret_cast<float4 *>(y + (t + 256u) * 4u) = make_float4(
            fd_round_bf16(v1.x * inv * fd_bf16_to_f32(w1.x & 0xFFFFu)),
            fd_round_bf16(v1.y * inv * fd_bf16_to_f32(w1.x >> 16u)),
            fd_round_bf16(v1.z * inv * fd_bf16_to_f32(w1.y & 0xFFFFu)),
            fd_round_bf16(v1.w * inv * fd_bf16_to_f32(w1.y >> 16u)));
        return;
    }
    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float v = r_row[i] + x_row[i];
        r_row[i] = v;
        sum = fmaf(v, v, sum);
    }
    if (!w || !out) return;
    sum = fd_warp_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = fd_round_bf16(r_row[i] * inv * fd_bf16_to_f32(__ldg(&w[i])));
    }
}

__global__ void k_flint_moe_add_norm(
    float          *__restrict__ R,
    const float    *__restrict__ EY,
    const float    *__restrict__ wts,
    const float    *__restrict__ shared,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, uint32_t topk, float eps) {
    __shared__ float part[16];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    float *r_row = R + (size_t)row * width;
    const float *sh_row = shared + (size_t)row * width;

    float local_w[8];
    for (uint32_t j = 0; j < topk; ++j) local_w[j] = __ldg(&wts[row * topk + j]);

    if (width == 2048u && blockDim.x == 256u) {
        float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t j = 0; j < topk; ++j) {
            const float wt = local_w[j];
            const float *ej = EY + ((size_t)row * topk + j) * 2048u;
            float4 e0 = __ldg(reinterpret_cast<const float4 *>(ej + t * 4u));
            float4 e1 = __ldg(reinterpret_cast<const float4 *>(ej + (t + 256u) * 4u));
            r0.x = fmaf(wt, e0.x, r0.x); r0.y = fmaf(wt, e0.y, r0.y);
            r0.z = fmaf(wt, e0.z, r0.z); r0.w = fmaf(wt, e0.w, r0.w);
            r1.x = fmaf(wt, e1.x, r1.x); r1.y = fmaf(wt, e1.y, r1.y);
            r1.z = fmaf(wt, e1.z, r1.z); r1.w = fmaf(wt, e1.w, r1.w);
        }
        float4 s0 = __ldg(reinterpret_cast<const float4 *>(sh_row + t * 4u));
        float4 s1 = __ldg(reinterpret_cast<const float4 *>(sh_row + (t + 256u) * 4u));
        float4 v0 = *reinterpret_cast<const float4 *>(r_row + t * 4u);
        float4 v1 = *reinterpret_cast<const float4 *>(r_row + (t + 256u) * 4u);
        v0.x += r0.x + s0.x; v0.y += r0.y + s0.y; v0.z += r0.z + s0.z; v0.w += r0.w + s0.w;
        v1.x += r1.x + s1.x; v1.y += r1.y + s1.y; v1.z += r1.z + s1.z; v1.w += r1.w + s1.w;
        *reinterpret_cast<float4 *>(r_row + t * 4u) = v0;
        *reinterpret_cast<float4 *>(r_row + (t + 256u) * 4u) = v1;
        if (!w || !out) return;
        float sum = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        sum = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sum))));
        sum = fd_warp_sum(sum);
        if ((t & 31u) == 0u) part[t >> 5u] = sum;
        __syncthreads();
        float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
        const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
        float *y = out + (size_t)row * 2048u;
        uint2 w0 = __ldg(reinterpret_cast<const uint2 *>(w + t * 4u));
        uint2 w1 = __ldg(reinterpret_cast<const uint2 *>(w + (t + 256u) * 4u));
        *reinterpret_cast<float4 *>(y + t * 4u) = make_float4(
            fd_round_bf16(v0.x * inv * fd_bf16_to_f32(w0.x & 0xFFFFu)),
            fd_round_bf16(v0.y * inv * fd_bf16_to_f32(w0.x >> 16u)),
            fd_round_bf16(v0.z * inv * fd_bf16_to_f32(w0.y & 0xFFFFu)),
            fd_round_bf16(v0.w * inv * fd_bf16_to_f32(w0.y >> 16u)));
        *reinterpret_cast<float4 *>(y + (t + 256u) * 4u) = make_float4(
            fd_round_bf16(v1.x * inv * fd_bf16_to_f32(w1.x & 0xFFFFu)),
            fd_round_bf16(v1.y * inv * fd_bf16_to_f32(w1.x >> 16u)),
            fd_round_bf16(v1.z * inv * fd_bf16_to_f32(w1.y & 0xFFFFu)),
            fd_round_bf16(v1.w * inv * fd_bf16_to_f32(w1.y >> 16u)));
        return;
    }
    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float routed = 0.0f;
        for (uint32_t j = 0; j < topk; ++j) {
            routed = fmaf(local_w[j], EY[((size_t)row * topk + j) * width + i], routed);
        }
        float v = r_row[i] + routed + sh_row[i];
        r_row[i] = v;
        sum = fmaf(v, v, sum);
    }
    if (!w || !out) return;
    sum = fd_warp_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = fd_round_bf16(r_row[i] * inv * fd_bf16_to_f32(__ldg(&w[i])));
    }
}

__global__ void k_flint_swiglu_gu(
    const float *__restrict__ GU,
    float       *__restrict__ A,
    uint32_t rows, uint32_t inter) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= inter) return;
    const size_t base = (size_t)r * 2u * inter + c;
    const float g = GU[base];
    const float u = GU[base + inter];
    A[(size_t)r * inter + c] = fd_round_bf16((g * fd_sigmoid(g)) * u);
}

__global__ void k_flint_swiglu_pair(
    const float *__restrict__ G,
    const float *__restrict__ U,
    float       *__restrict__ A,
    uint32_t rows, uint32_t inter) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= inter) return;
    const size_t i = (size_t)r * inter + c;
    const float g = G[i];
    A[i] = fd_round_bf16((g * fd_sigmoid(g)) * U[i]);
}

__global__ void k_flint_route_pick(
    const float *__restrict__ L,
    int32_t     *__restrict__ PICK,
    float       *__restrict__ W,
    uint32_t rows, uint32_t experts, uint32_t topk) {
    const uint32_t row  = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    float sc[8];
    uint32_t taken = 0u;
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t id = j * 32u + lane;
        if (id < experts) { sc[j] = fd_sigmoid(L[(size_t)row * experts + id]); }
        else { sc[j] = -INFINITY; taken |= (1u << j); }
    }

    float best_w[16];
    for (uint32_t k = 0u; k < topk; ++k) {
        float best = -INFINITY;
        uint32_t bid = experts;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t id = j * 32u + lane;
            if (!(taken & (1u << j)) && (sc[j] > best || (sc[j] == best && id < bid))) {
                best = sc[j]; bid = id;
            }
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ob = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
        }
        best_w[k] = best;
        if ((bid & 31u) == lane) taken |= (1u << (bid >> 5u));
        if (lane == 0u) PICK[row * topk + k] = (int32_t)bid;
    }
    if (lane == 0u) {
        float total = 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) total += best_w[k];
        const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) W[row * topk + k] = best_w[k] * inv;
    }
}

__global__ void k_flint_qk_prep(
    const float     *__restrict__ QKV,
    const uint16_t  *__restrict__ qw,
    const uint16_t  *__restrict__ kw,
    float           *__restrict__ QN,
    uint16_t        *__restrict__ KC_single,
    uint16_t        *__restrict__ VC_single,
    uint16_t *const *__restrict__ KC_ptrs,
    uint16_t *const *__restrict__ VC_ptrs,
    const int32_t   *__restrict__ d_pos,
    uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t dim,
    uint32_t ring, uint32_t use_rope, float eps, float theta) {
    const uint32_t unit = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (unit >= heads + kv_heads || row >= rows) return;

    const bool is_q = (unit < heads);
    const uint32_t head = is_q ? unit : (unit - heads);
    const uint32_t stride = (heads + 2u * kv_heads) * dim;
    const float *src = QKV + (size_t)row * stride + (is_q ? 0u : heads * dim) + (size_t)head * dim;
    const uint16_t *w = is_q ? qw : kw;

    const uint32_t pos = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const size_t slot  = ring ? (size_t)(pos % ring) : (size_t)pos;
    const size_t kvw   = (size_t)kv_heads * dim;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = src[lane + 32u * j]; sum = fmaf(v[j], v[j], sum); }
    const float inv = rsqrtf(fd_warp_sum_bcast(sum) / (float)dim + eps);

    __shared__ float nrm[128];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        nrm[d] = v[j] * inv * fd_bf16_to_f32(__ldg(&w[d]));
    }
    __syncwarp();

    const uint32_t half_dim = dim >> 1u;
    const float fpos = (float)pos;
    const float log2_theta = log2f(theta);

    if (is_q) {
        float *dst = QN + ((size_t)row * heads + head) * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = lane + 32u * j;
            if (!use_rope) { dst[d] = nrm[d]; }
            else {
                uint32_t i = d % half_dim;
                float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
                float c = cosf(angle), s = sinf(angle);
                float re = nrm[i], im = nrm[i + half_dim];
                dst[d] = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
            }
        }
    } else {
        uint16_t *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
        uint16_t *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
        uint16_t *kd = KC + slot * kvw + (size_t)head * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = lane + 32u * j;
            float val;
            if (!use_rope) { val = nrm[d]; }
            else {
                uint32_t i = d % half_dim;
                float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
                float c = cosf(angle), s = sinf(angle);
                float re = nrm[i], im = nrm[i + half_dim];
                val = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
            }
            kd[d] = fd_f32_to_bf16(val);
        }
        const float *vs = QKV + (size_t)row * stride + (heads + kv_heads) * dim + (size_t)head * dim;
        uint16_t *vd = VC + slot * kvw + (size_t)head * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) vd[lane + 32u * j] = fd_f32_to_bf16(vs[lane + 32u * j]);
    }
}

/* Shared-KV Multi-Token Verify Attention (BF16 KV, M=2..8 single seat): reads KV cache ONCE for all M rows! */
template <int MAX_M>
__global__ void k_flint_decode_attn_split_verify_bf16(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ KC,
    const uint16_t *__restrict__ VC,
    const int32_t  *__restrict__ d_pos,
    float          *__restrict__ PM,
    float          *__restrict__ PL,
    float          *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, uint32_t num_splits, float scale) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t split = blockIdx.z;
    const uint32_t g     = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p_base = (uint32_t)d_pos[0];
    const uint32_t lo_all = (window > 0u && p_base + 1u > window) ? (p_base + 1u - window) : 0u;
    const uint32_t hi_all = p_base + rows;
    const uint32_t total_keys = hi_all - lo_all;

    const uint32_t per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint32_t from = lo_all + split * per_split;
    const uint32_t to   = (from + per_split < hi_all) ? (from + per_split) : hi_all;

    if (from >= to) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < rows) {
                const size_t slot_out = ((size_t)head * rows + m) * num_splits + split;
                if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
                *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const size_t ld = (size_t)kv_heads * 128u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    /* Volta sm_70 HMMA.884 Tensor Core Verify Attention (BC=32, 0 shuffles in QK/PV, 3 shuffles/32 keys!) */
    if (G <= 8u && rows <= 8u) {
        __shared__ __align__(16) __half sQ[8][8][136]; /* 17.0 KiB */
        __shared__ union {
            __align__(16) __half sK[32][136];          /*  8.5 KiB */
            __align__(16) __half sVT[128][36];         /*  9.0 KiB */
        } sm_kv;
        __shared__ __align__(16) __half sP[8][8][32];  /*  4.0 KiB */

        const uint32_t tid = threadIdx.x;
        /* Coalesced load QN * scale -> sQ[g][m][d] */
        for (uint32_t m = 0u; m < 8u; ++m) {
            const uint32_t d4 = lane * 4u;
            if (m < rows && g < G) {
                float4 qv = __ldg((const float4 *)(QN + ((size_t)m * heads + head) * 128u + d4));
                *reinterpret_cast<uint32_t *>(&sQ[g][m][d4 + 0u]) = fd_f32x2_to_f16x2(qv.x * scale, qv.y * scale);
                *reinterpret_cast<uint32_t *>(&sQ[g][m][d4 + 2u]) = fd_f32x2_to_f16x2(qv.z * scale, qv.w * scale);
            } else {
                *reinterpret_cast<uint2 *>(&sQ[g][m][d4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t qp = (lane >> 2u) & 3u;
        const uint32_t r8 = (lane & 3u) + ((lane & 16u) ? 4u : 0u);
        const uint32_t rr_lo = ((lane & 16u) ? 4u : 0u) | (lane & 1u);
        const uint32_t rr_hi = rr_lo | 2u;
        const uint32_t c_base = qp * 8u + (((lane >> 1u) & 1u) << 1u); /* col base: +0,+1,+4,+5 */

        float O[4][8];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt)
            #pragma unroll
            for (int i = 0; i < 8; ++i) O[dt][i] = 0.0f;
        float top_lo = -INFINITY, mass_lo = 0.0f;
        float top_hi = -INFINITY, mass_hi = 0.0f;

        for (uint32_t k0 = from; k0 < to; k0 += 32u) {
            const uint32_t cnt = (to - k0 < 32u) ? (to - k0) : 32u;
            /* 1. Coalesced load 32 keys of BF16 KC -> __half sK[32][136] */
            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t kr = step * 8u + g;
                const uint32_t d4 = lane * 4u;
                if (kr < cnt) {
                    const uint32_t pos_k = k0 + kr;
                    const size_t at = (size_t)(ring ? (pos_k % ring) : pos_k) * ld + (size_t)kv * 128u + d4;
                    const uint2 kv_pk = __ldg((const uint2 *)(KC + at));
                    *reinterpret_cast<uint32_t *>(&sm_kv.sK[kr][d4 + 0u]) = fd_f32x2_to_f16x2(
                        fd_bf16_to_f32((uint16_t)(kv_pk.x & 0xFFFFu)), fd_bf16_to_f32((uint16_t)(kv_pk.x >> 16u)));
                    *reinterpret_cast<uint32_t *>(&sm_kv.sK[kr][d4 + 2u]) = fd_f32x2_to_f16x2(
                        fd_bf16_to_f32((uint16_t)(kv_pk.y & 0xFFFFu)), fd_bf16_to_f32((uint16_t)(kv_pk.y >> 16u)));
                } else {
                    *reinterpret_cast<uint2 *>(&sm_kv.sK[kr][d4]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            /* 2. QK = sQ[g][8,128] * sK[32,128]^T -> qk[0..7] via 32 HMMA.884 ops */
            float qk[8] = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (uint32_t d = 0u; d < 128u; d += 4u) {
                const uint2 a = *reinterpret_cast<const uint2 *>(&sQ[g][r8][d]);
                const uint2 b = *reinterpret_cast<const uint2 *>(&sm_kv.sK[qp * 8u + r8][d]);
                fd_sm70_mma884(qk, a.x, a.y, b.x, b.y);
            }

            /* 3. Causal / SWA mask + online softmax across all 32 keys (only 3 shuffles!) */
            const uint32_t pm_lo = p_base + rr_lo;
            const uint32_t lo_lo = (window > 0u && pm_lo + 1u > window) ? (pm_lo + 1u - window) : 0u;
            const uint32_t pm_hi = p_base + rr_hi;
            const uint32_t lo_hi = (window > 0u && pm_hi + 1u > window) ? (pm_hi + 1u - window) : 0u;

            const uint32_t cols[4] = { c_base + 0u, c_base + 1u, c_base + 4u, c_base + 5u };
            float s_lo[4] = { qk[0], qk[1], qk[4], qk[5] };
            float s_hi[4] = { qk[2], qk[3], qk[6], qk[7] };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t ck = cols[j];
                const uint32_t pk = k0 + ck;
                if (rr_lo >= rows || ck >= cnt || pk < lo_lo || pk > pm_lo) s_lo[j] = -INFINITY;
                if (rr_hi >= rows || ck >= cnt || pk < lo_hi || pk > pm_hi) s_hi[j] = -INFINITY;
            }
            float m_lo = fmaxf(fmaxf(s_lo[0], s_lo[1]), fmaxf(s_lo[2], s_lo[3]));
            float m_hi = fmaxf(fmaxf(s_hi[0], s_hi[1]), fmaxf(s_hi[2], s_hi[3]));
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 2));
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 4));
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 8));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 2));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 4));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 8));

            const float new_top_lo = fmaxf(top_lo, m_lo);
            const float new_top_hi = fmaxf(top_hi, m_hi);
            const float rsc_lo = (top_lo == -INFINITY) ? 0.0f : ((new_top_lo == top_lo) ? 1.0f : expf(top_lo - new_top_lo));
            const float rsc_hi = (top_hi == -INFINITY) ? 0.0f : ((new_top_hi == top_hi) ? 1.0f : expf(top_hi - new_top_hi));

            float sum_lo = 0.0f, sum_hi = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float wl = (s_lo[j] == -INFINITY) ? 0.0f : expf(s_lo[j] - new_top_lo);
                const float wh = (s_hi[j] == -INFINITY) ? 0.0f : expf(s_hi[j] - new_top_hi);
                sum_lo += wl;
                sum_hi += wh;
                sP[g][rr_lo][cols[j]] = __float2half_rn(wl);
                sP[g][rr_hi][cols[j]] = __float2half_rn(wh);
            }
            sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 2);
            sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 4);
            sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 8);
            sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 2);
            sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 4);
            sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 8);

            mass_lo = mass_lo * rsc_lo + sum_lo;
            mass_hi = mass_hi * rsc_hi + sum_hi;
            top_lo = new_top_lo;
            top_hi = new_top_hi;

            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                O[dt][0] *= rsc_lo; O[dt][1] *= rsc_lo; O[dt][4] *= rsc_lo; O[dt][5] *= rsc_lo;
                O[dt][2] *= rsc_hi; O[dt][3] *= rsc_hi; O[dt][6] *= rsc_hi; O[dt][7] *= rsc_hi;
            }
            __syncthreads();

            /* 4. Coalesced load 32 keys of BF16 VC -> transposed __half sVT[128][36] */
            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t kr = step * 8u + g;
                const uint32_t d4 = lane * 4u;
                __half h0 = __float2half_rn(0.0f), h1 = h0, h2 = h0, h3 = h0;
                if (kr < cnt) {
                    const uint32_t pos_k = k0 + kr;
                    const size_t at = (size_t)(ring ? (pos_k % ring) : pos_k) * ld + (size_t)kv * 128u + d4;
                    const uint2 vv_pk = __ldg((const uint2 *)(VC + at));
                    h0 = __float2half_rn(fd_bf16_to_f32((uint16_t)(vv_pk.x & 0xFFFFu)));
                    h1 = __float2half_rn(fd_bf16_to_f32((uint16_t)(vv_pk.x >> 16u)));
                    h2 = __float2half_rn(fd_bf16_to_f32((uint16_t)(vv_pk.y & 0xFFFFu)));
                    h3 = __float2half_rn(fd_bf16_to_f32((uint16_t)(vv_pk.y >> 16u)));
                }
                sm_kv.sVT[d4 + 0u][kr] = h0;
                sm_kv.sVT[d4 + 1u][kr] = h1;
                sm_kv.sVT[d4 + 2u][kr] = h2;
                sm_kv.sVT[d4 + 3u][kr] = h3;
            }
            __syncthreads();

            /* 5. PV = sP[g][8,32] * sVT[128,32]^T -> O[0..3][0..7] via 32 HMMA.884 ops */
            #pragma unroll
            for (uint32_t k = 0u; k < 32u; k += 4u) {
                const uint2 a = *reinterpret_cast<const uint2 *>(&sP[g][r8][k]);
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const uint2 b = *reinterpret_cast<const uint2 *>(&sm_kv.sVT[dt * 32u + qp * 8u + r8][k]);
                    fd_sm70_mma884(O[dt], a.x, a.y, b.x, b.y);
                }
            }
            __syncthreads();
        }

        if (g < G) {
            if ((lane & 14u) == 0u) {
                if (rr_lo < rows) {
                    const size_t s_lo = ((size_t)head * rows + rr_lo) * num_splits + split;
                    PM[s_lo] = top_lo; PL[s_lo] = mass_lo;
                }
                if (rr_hi < rows) {
                    const size_t s_hi = ((size_t)head * rows + rr_hi) * num_splits + split;
                    PM[s_hi] = top_hi; PL[s_hi] = mass_hi;
                }
            }
            const size_t base_lo = (((size_t)head * rows + rr_lo) * num_splits + split) * 128u;
            const size_t base_hi = (((size_t)head * rows + rr_hi) * num_splits + split) * 128u;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const uint32_t d_base = (uint32_t)dt * 32u + c_base;
                if (rr_lo < rows) {
                    PO[base_lo + d_base + 0u] = O[dt][0]; PO[base_lo + d_base + 1u] = O[dt][1];
                    PO[base_lo + d_base + 4u] = O[dt][4]; PO[base_lo + d_base + 5u] = O[dt][5];
                }
                if (rr_hi < rows) {
                    PO[base_hi + d_base + 0u] = O[dt][2]; PO[base_hi + d_base + 1u] = O[dt][3];
                    PO[base_hi + d_base + 4u] = O[dt][6]; PO[base_hi + d_base + 5u] = O[dt][7];
                }
            }
        }
        return;
    }
#endif
    float q0[MAX_M], q1[MAX_M], q2[MAX_M], q3[MAX_M];
    float a0[MAX_M], a1[MAX_M], a2[MAX_M], a3[MAX_M];
    float top[MAX_M], mass[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < rows) {
            float4 qv4 = __ldg((const float4 *)(QN + ((size_t)m * heads + head) * 128u + lane * 4u));
            q0[m] = qv4.x * scale; q1[m] = qv4.y * scale; q2[m] = qv4.z * scale; q3[m] = qv4.w * scale;
        } else {
            q0[m] = q1[m] = q2[m] = q3[m] = 0.0f;
        }
        a0[m] = a1[m] = a2[m] = a3[m] = 0.0f;
        top[m] = -INFINITY; mass[m] = 0.0f;
    }

    __shared__ uint16_t smK[8][128];
    __shared__ uint16_t smV[8][128];
    const uint32_t tid = threadIdx.x;

    for (uint32_t k0 = from; k0 < to; k0 += 8u) {
        const uint32_t cnt = (to - k0 < 8u) ? (to - k0) : 8u;
        const uint32_t kr = tid >> 5u;
        const uint32_t kc = (tid & 31u) << 2u;
        if (kr < cnt) {
            const uint32_t pos_k = k0 + kr;
            const size_t at = (size_t)(ring ? (pos_k % ring) : pos_k) * ld + (size_t)kv * 128u + kc;
            *(uint2 *)&smK[kr][kc] = __ldg((const uint2 *)(KC + at));
            *(uint2 *)&smV[kr][kc] = __ldg((const uint2 *)(VC + at));
        }
        __syncthreads();

        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint32_t pos_k = k0 + u;
            const uint2 kv_pk = *(const uint2 *)&smK[u][lane * 4u];
            const float k0f = fd_bf16_to_f32(kv_pk.x & 0xFFFFu), k1f = fd_bf16_to_f32(kv_pk.x >> 16u);
            const float k2f = fd_bf16_to_f32(kv_pk.y & 0xFFFFu), k3f = fd_bf16_to_f32(kv_pk.y >> 16u);
            const uint2 vv_pk = *(const uint2 *)&smV[u][lane * 4u];
            const float v0f = fd_bf16_to_f32(vv_pk.x & 0xFFFFu), v1f = fd_bf16_to_f32(vv_pk.x >> 16u);
            const float v2f = fd_bf16_to_f32(vv_pk.y & 0xFFFFu), v3f = fd_bf16_to_f32(vv_pk.y >> 16u);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < rows) {
                    const uint32_t pm = p_base + (uint32_t)m;
                    const uint32_t lo_m = (window > 0u && pm + 1u > window) ? (pm + 1u - window) : 0u;
                    if (pos_k >= lo_m && pos_k <= pm) {
                        float dot = q0[m] * k0f + q1[m] * k1f + q2[m] * k2f + q3[m] * k3f;
                        float sc  = fd_warp_sum_bcast(dot);
                        float peak = fmaxf(top[m], sc);
                        float rsc = (top[m] == -INFINITY) ? 0.0f : expf(top[m] - peak);
                        float w   = expf(sc - peak);
                        mass[m] = mass[m] * rsc + w;
                        a0[m] = fmaf(w, v0f, a0[m] * rsc);
                        a1[m] = fmaf(w, v1f, a1[m] * rsc);
                        a2[m] = fmaf(w, v2f, a2[m] * rsc);
                        a3[m] = fmaf(w, v3f, a3[m] * rsc);
                        top[m] = peak;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < rows) {
            const size_t slot_out = ((size_t)head * rows + m) * num_splits + split;
            if (lane == 0u) { PM[slot_out] = top[m]; PL[slot_out] = mass[m]; }
            *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0[m], a1[m], a2[m], a3[m]);
        }
    }
}

__global__ void k_flint_decode_attn_split(
    const float     *__restrict__ QN,
    const uint16_t  *__restrict__ KC_single,
    const uint16_t  *__restrict__ VC_single,
    uint16_t *const *__restrict__ KC_ptrs,
    uint16_t *const *__restrict__ VC_ptrs,
    const int32_t   *__restrict__ d_pos,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, uint32_t num_splits, float scale) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t g     = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p  = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t lo = (window > 0u && p + 1u > window) ? (p + 1u - window) : 0u;
    const uint32_t hi = p + 1u;
    const uint32_t total_keys = hi - lo;

    const uint32_t per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint32_t from = lo + split * per_split;
    const uint32_t to   = (from + per_split < hi) ? (from + per_split) : hi;

    const size_t slot_out = ((size_t)head * rows + row) * num_splits + split;
    if (from >= to) {
        if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
        *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint16_t *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
    const uint16_t *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
    const size_t ld = (size_t)kv_heads * 128u;

    const float4 qv4 = __ldg((const float4 *)(QN + ((size_t)row * heads + head) * 128u + lane * 4u));
    const float q0 = qv4.x * scale, q1 = qv4.y * scale, q2 = qv4.z * scale, q3 = qv4.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    __shared__ uint16_t smK[8][128];
    __shared__ uint16_t smV[8][128];

    const uint32_t tid = threadIdx.x;
    for (uint32_t k0 = from; k0 < to; k0 += 8u) {
        const uint32_t cnt = (to - k0 < 8u) ? (to - k0) : 8u;
        const uint32_t kr = tid >> 5u;
        const uint32_t kc = (tid & 31u) << 2u;
        if (kr < cnt) {
            const uint32_t pos_k = k0 + kr;
            const size_t at = (size_t)(ring ? (pos_k % ring) : pos_k) * ld + (size_t)kv * 128u + kc;
            *(uint2 *)&smK[kr][kc] = __ldg((const uint2 *)(KC + at));
            *(uint2 *)&smV[kr][kc] = __ldg((const uint2 *)(VC + at));
        }
        __syncthreads();

        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint2 kv_pk = *(const uint2 *)&smK[u][lane * 4u];
            float dot = q0 * fd_bf16_to_f32(kv_pk.x & 0xFFFFu) + q1 * fd_bf16_to_f32(kv_pk.x >> 16u)
                      + q2 * fd_bf16_to_f32(kv_pk.y & 0xFFFFu) + q3 * fd_bf16_to_f32(kv_pk.y >> 16u);
            float sc = fd_warp_sum_bcast(dot);
            float peak = fmaxf(top, sc);
            float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
            float w = expf(sc - peak);
            mass = mass * rsc + w;
            a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
            const uint2 vv_pk = *(const uint2 *)&smV[u][lane * 4u];
            a0 = fmaf(w, fd_bf16_to_f32(vv_pk.x & 0xFFFFu), a0);
            a1 = fmaf(w, fd_bf16_to_f32(vv_pk.x >> 16u), a1);
            a2 = fmaf(w, fd_bf16_to_f32(vv_pk.y & 0xFFFFu), a2);
            a3 = fmaf(w, fd_bf16_to_f32(vv_pk.y >> 16u), a3);
            top = peak;
        }
        __syncthreads();
    }

    if (lane == 0u) { PM[slot_out] = top; PL[slot_out] = mass; }
    *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0, a1, a2, a3);
}

__device__ __forceinline__ void fd_fwht128_warp(float &x0, float &x1, float &x2, float &x3, uint32_t lane) {
    /* Exact self-inverse normalized 128-point Walsh-Hadamard Transform across 32 lanes (4 elems/lane) */
    float a = x0 + x1, b = x0 - x1;
    float c = x2 + x3, d = x2 - x3;
    x0 = a + c; x1 = b + d; x2 = a - c; x3 = b - d;
    #pragma unroll
    for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {
        float s = (lane & bit) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, x0, bit);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, x1, bit);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, x2, bit);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, x3, bit);
        x0 = o0 + s * x0;
        x1 = o1 + s * x1;
        x2 = o2 + s * x2;
        x3 = o3 + s * x3;
    }
    const float inv_s = 0.08838834764831845f; /* 1 / sqrt(128) */
    x0 *= inv_s; x1 *= inv_s; x2 *= inv_s; x3 *= inv_s;
}

__global__ void k_flint_decode_attn_merge(
    const float    *__restrict__ PM,
    const float    *__restrict__ PL,
    const float    *__restrict__ PO,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t rows, uint32_t heads, uint32_t num_splits,
    int inv_fwht = 0) {
    const uint32_t head = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t d    = threadIdx.x;
    if (head >= heads || row >= rows || d >= 128u) return;

    const size_t at = (size_t)head * rows + row;
    const float *ms = PM + at * num_splits;
    const float *ls = PL + at * num_splits;
    const float sink = fd_bf16_to_f32(__ldg(&sinks[head]));

    float top = sink;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (ls[s] > 0.0f) top = fmaxf(top, ms[s]);
    }
    float total = expf(sink - top);
    float acc = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float l = ls[s];
        if (l > 0.0f) {
            float f = expf(ms[s] - top);
            total += l * f;
            acc = fmaf(f, PO[(at * num_splits + s) * 128u + d], acc);
        }
    }
    float val = acc / total;
    if (!inv_fwht) {
        O[((size_t)row * heads + head) * 128u + d] = fd_round_bf16(val);
    } else {
        __shared__ float smO[128];
        smO[d] = val;
        __syncthreads();
        if (d < 32u) {
            float x0 = smO[d * 4u + 0u], x1 = smO[d * 4u + 1u];
            float x2 = smO[d * 4u + 2u], x3 = smO[d * 4u + 3u];
            fd_fwht128_warp(x0, x1, x2, x3, d);
            float *outp = O + ((size_t)row * heads + head) * 128u + d * 4u;
            outp[0] = fd_round_bf16(x0);
            outp[1] = fd_round_bf16(x1);
            outp[2] = fd_round_bf16(x2);
            outp[3] = fd_round_bf16(x3);
        }
    }
}

__global__ void __launch_bounds__(256) k_flint_prefill_flash_mma(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ KC,
    const uint16_t *__restrict__ VC,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t M, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, float scale) {
    constexpr uint32_t BR = 16u, BC = 32u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t kv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2u;
    const uint32_t tid4   = lane & 3u;
    const uint32_t G      = heads / kv_heads;
    const uint32_t head   = kv * G + warp;

    const uint32_t q_cnt   = (q_base + BR <= M) ? BR : (M - q_base);
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    const uint32_t k_lo    = (window > 0u && p_first + 1u > window) ? (p_first + 1u - window) : 0u;
    const uint32_t k_hi    = p_last + 1u;

    uint32_t q_reg[8][4];
    const uint32_t qr0 = gid, qr1 = gid + 8u;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint32_t d0 = ks * 16u + tid4 * 2u;
        const uint32_t d1 = d0 + 8u;
        if (qr0 < q_cnt) {
            const float *p0 = QN + ((size_t)(q_base + qr0) * heads + head) * 128u;
            q_reg[ks][0] = fd_f32x2_to_bf16x2(p0[d0] * scale, p0[d0 + 1u] * scale);
            q_reg[ks][2] = fd_f32x2_to_bf16x2(p0[d1] * scale, p0[d1 + 1u] * scale);
        } else { q_reg[ks][0] = q_reg[ks][2] = 0u; }
        if (qr1 < q_cnt) {
            const float *p1 = QN + ((size_t)(q_base + qr1) * heads + head) * 128u;
            q_reg[ks][1] = fd_f32x2_to_bf16x2(p1[d0] * scale, p1[d0 + 1u] * scale);
            q_reg[ks][3] = fd_f32x2_to_bf16x2(p1[d1] * scale, p1[d1 + 1u] * scale);
        } else { q_reg[ks][1] = q_reg[ks][3] = 0u; }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;

    const float sink = fd_bf16_to_f32(__ldg(&sinks[head]));
    float m0 = sink, l0 = 1.0f;
    float m1 = sink, l1 = 1.0f;

    __shared__ uint16_t smK[BC][128 + 8];
    __shared__ uint16_t smVT[128][BC + 8];
    const size_t ld = (size_t)kv_heads * 128u;

    for (uint32_t kb = k_lo; kb < k_hi; kb += BC) {
        const uint32_t bc = (k_hi - kb < BC) ? (k_hi - kb) : BC;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t kr = it * 8u + warp;
            const uint32_t kc = lane * 4u;
            if (kr < bc) {
                const uint32_t kp = kb + kr;
                const size_t at = (size_t)(ring ? (kp % ring) : kp) * ld + (size_t)kv * 128u + kc;
                *(uint2 *)&smK[kr][kc] = __ldg((const uint2 *)(KC + at));
                uint2 vv = __ldg((const uint2 *)(VC + at));
                smVT[kc + 0u][kr] = (uint16_t)(vv.x & 0xFFFFu);
                smVT[kc + 1u][kr] = (uint16_t)(vv.x >> 16u);
                smVT[kc + 2u][kr] = (uint16_t)(vv.y & 0xFFFFu);
                smVT[kc + 3u][kr] = (uint16_t)(vv.y >> 16u);
            } else {
                *(uint2 *)&smK[kr][kc] = make_uint2(0u, 0u);
                smVT[kc + 0u][kr] = 0u; smVT[kc + 1u][kr] = 0u;
                smVT[kc + 2u][kr] = 0u; smVT[kc + 3u][kr] = 0u;
            }
        }
        __syncthreads();

        float S[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) S[ni][0] = S[ni][1] = S[ni][2] = S[ni][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t d_sub = ks * 16u;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t k_row = ni * 8u + gid;
                const uint32_t b0 = *(const uint32_t *)&smK[k_row][d_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smK[k_row][d_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_bf16(S[ni][0], S[ni][1], S[ni][2], S[ni][3],
                                     q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                                     b0, b1, S[ni][0], S[ni][1], S[ni][2], S[ni][3]);
            }
        }

        const uint32_t qp0 = p_first + qr0, qp1 = p_first + qr1;
        float rmax0 = m0, rmax1 = m1;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const uint32_t kp0 = kb + c0, kp1 = kb + c1;
            const bool v00 = (c0 < bc) && (kp0 <= qp0) && (window == 0u || qp0 + 1u <= window || kp0 >= qp0 + 1u - window);
            const bool v01 = (c1 < bc) && (kp1 <= qp0) && (window == 0u || qp0 + 1u <= window || kp1 >= qp0 + 1u - window);
            const bool v10 = (c0 < bc) && (kp0 <= qp1) && (window == 0u || qp1 + 1u <= window || kp0 >= qp1 + 1u - window);
            const bool v11 = (c1 < bc) && (kp1 <= qp1) && (window == 0u || qp1 + 1u <= window || kp1 >= qp1 + 1u - window);
            if (!v00) S[ni][0] = -INFINITY;
            if (!v01) S[ni][1] = -INFINITY;
            if (!v10) S[ni][2] = -INFINITY;
            if (!v11) S[ni][3] = -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(S[ni][0], S[ni][1]));
            rmax1 = fmaxf(rmax1, fmaxf(S[ni][2], S[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float rsc0 = expf(m0 - rmax0), rsc1 = expf(m1 - rmax1);
        l0 *= rsc0; l1 *= rsc1;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            o_acc[ni][0] *= rsc0; o_acc[ni][1] *= rsc0;
            o_acc[ni][2] *= rsc1; o_acc[ni][3] *= rsc1;
        }
        m0 = rmax0; m1 = rmax1;

        uint32_t p_reg[2][4];
        float psum0 = 0.0f, psum1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            float p00 = expf(S[ks * 2 + 0][0] - m0), p01 = expf(S[ks * 2 + 0][1] - m0);
            float p10 = expf(S[ks * 2 + 0][2] - m1), p11 = expf(S[ks * 2 + 0][3] - m1);
            float p02 = expf(S[ks * 2 + 1][0] - m0), p03 = expf(S[ks * 2 + 1][1] - m0);
            float p12 = expf(S[ks * 2 + 1][2] - m1), p13 = expf(S[ks * 2 + 1][3] - m1);
            psum0 += (p00 + p01) + (p02 + p03);
            psum1 += (p10 + p11) + (p12 + p13);
            p_reg[ks][0] = fd_f32x2_to_bf16x2(p00, p01);
            p_reg[ks][1] = fd_f32x2_to_bf16x2(p10, p11);
            p_reg[ks][2] = fd_f32x2_to_bf16x2(p02, p03);
            p_reg[ks][3] = fd_f32x2_to_bf16x2(p12, p13);
        }
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
        l0 += psum0; l1 += psum1;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 16u;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                const uint32_t d_row = ni * 8u + gid;
                const uint32_t b0 = *(const uint32_t *)&smVT[d_row][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smVT[d_row][k_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_bf16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                     p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                                     b0, b1, o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3]);
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        const uint32_t d0 = ni * 8u + tid4 * 2u;
        if (qr0 < q_cnt) {
            float *out0 = O + ((size_t)(q_base + qr0) * heads + head) * 128u;
            out0[d0 + 0u] = fd_round_bf16(o_acc[ni][0] * inv0);
            out0[d0 + 1u] = fd_round_bf16(o_acc[ni][1] * inv0);
        }
        if (qr1 < q_cnt) {
            float *out1 = O + ((size_t)(q_base + qr1) * heads + head) * 128u;
            out1[d0 + 0u] = fd_round_bf16(o_acc[ni][2] * inv1);
            out1[d0 + 1u] = fd_round_bf16(o_acc[ni][3] * inv1);
        }
    }
}

/* =========================================================================
 * 4b. SiOQ v0.8 Head-Major Global NoPE KV Cache Kernels (14 Layers)
 *     - kv_mode = 1 (Default): Q8_g32 K + Q8_g32 V (head-major [kv, slots, 128])
 *       8-lane coalesced uint4 + exact sink-floor lazy-V (>= 205 GB/s!)
 *     - kv_mode = 2 (P-K2): Asymmetric K = Q8_g32 / V = fp4_e4m3_block16 (3.16 GiB @ 256K)
 *     - kv_mode = 3 (P-K2): FWHT-128 FP4 (fp4_e4m3_block16) K & V (2.24 GiB @ 256K)
 *     - Opt-in Quest Top-K block-max page selector (PAGE=32, default OFF!)
 * ========================================================================= */

__device__ __forceinline__ float fd_sub8_max_bcast(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float fd_sub4_max_bcast(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

/* (fd_hw_e2m1x2_to_f16x2, fd_hw_e4m3_to_f32, fd_e2m1x2_to_f32x2 hoisted to top) */

/* Pack 4 floats (part of a 16-elem block across 4 lanes) into fp4_e4m3_block16 (2 code bytes + 1 scale byte) */
__device__ __forceinline__ void fd_pack_fp4_b16_4(
    float v0, float v1, float v2, float v3, uint32_t lane,
    uint8_t *dst_codes_row, uint8_t *dst_scales_row) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fd_sub4_max_bcast(amax);
    uint8_t sc_u8 = fd_f32_to_ue4m3(fmaxf(amax / 6.0f, 1e-6f));
    float sc = fd_hw_e4m3_to_f32(sc_u8);
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    uint8_t b0 = fd_f32x2_to_e2m1x2(v0 * inv, v1 * inv);
    uint8_t b1 = fd_f32x2_to_e2m1x2(v2 * inv, v3 * inv);
    *(uint16_t *)(dst_codes_row + lane * 2u) = (uint16_t)b0 | ((uint16_t)b1 << 8u);
    if ((lane & 3u) == 0u) dst_scales_row[lane >> 2u] = sc_u8;
}

/* Standalone inverse FWHT-128 on [M, heads, 128] float output (used by kv_mode=3 prefill) */
__global__ void k_flint_fwht128_rows(float *__restrict__ O, uint32_t M, uint32_t heads) {
    const uint32_t head = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (head >= heads || row >= M) return;
    float *p = O + ((size_t)row * heads + head) * 128u + lane * 4u;
    float4 v = *(const float4 *)p;
    fd_fwht128_warp(v.x, v.y, v.z, v.w, lane);
    p[0] = fd_round_bf16(v.x); p[1] = fd_round_bf16(v.y);
    p[2] = fd_round_bf16(v.z); p[3] = fd_round_bf16(v.w);
}

/* Unified Head-Major QK Prep + KV Pack for Global NoPE Layers (kv_mode = 1: Q8/Q8, 2: Q8/FP4, 3: FWHT-FP4/FP4) */
__global__ void k_flint_qk_prep_fp8(
    const float     *__restrict__ QKV,
    const uint16_t  *__restrict__ qw,
    const uint16_t  *__restrict__ kw,
    float           *__restrict__ QN,
    uint8_t         *__restrict__ KC_single,
    uint8_t         *__restrict__ VC_single,
    uint16_t        *__restrict__ KS_single,
    uint16_t        *__restrict__ VS_single,
    uint8_t  *const *__restrict__ KC_ptrs,
    uint8_t  *const *__restrict__ VC_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const int32_t   *__restrict__ d_pos,
    uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t dim,
    uint32_t stride_slots, int kv_mode, float eps) {
    const uint32_t unit = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp  = lane >> 3u; /* 0..3 (32-elem group) */
    if (unit >= heads + kv_heads || row >= rows) return;

    const bool is_q = (unit < heads);
    const uint32_t head = is_q ? unit : (unit - heads);
    const uint32_t stride = (heads + 2u * kv_heads) * dim;
    const float *src = QKV + (size_t)row * stride + (is_q ? 0u : heads * dim) + (size_t)head * dim;
    const uint16_t *w = is_q ? qw : kw;

    const uint32_t pos = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const size_t slot  = (size_t)pos;
    const size_t hslot = (size_t)head * stride_slots + slot;

    const uint32_t d0 = lane * 4u;
    float4 xv = __ldg((const float4 *)(src + d0));
    float sum = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    const float inv = rsqrtf(fd_warp_sum_bcast(sum) / (float)dim + eps);

    uint2 wpk = __ldg((const uint2 *)(w + d0));
    float k0 = xv.x * inv * fd_bf16_to_f32(wpk.x & 0xFFFFu);
    float k1 = xv.y * inv * fd_bf16_to_f32(wpk.x >> 16u);
    float k2 = xv.z * inv * fd_bf16_to_f32(wpk.y & 0xFFFFu);
    float k3 = xv.w * inv * fd_bf16_to_f32(wpk.y >> 16u);

    if (kv_mode == 3) fd_fwht128_warp(k0, k1, k2, k3, lane);

    if (is_q) {
        *(float4 *)(QN + ((size_t)row * heads + head) * dim + d0) = make_float4(k0, k1, k2, k3);
    } else {
        uint8_t  *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
        uint8_t  *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
        uint16_t *KS = KS_ptrs ? KS_ptrs[row] : KS_single;
        uint16_t *VS = VS_ptrs ? VS_ptrs[row] : VS_single;

        /* Pack K (Head-Major [kv_heads, stride_slots, ...]) */
        if (kv_mode == 3) {
            fd_pack_fp4_b16_4(k0, k1, k2, k3, lane,
                              KC + hslot * 64u, ((uint8_t *)KS) + hslot * 8u);
        } else {
            float amax_k = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
            amax_k = fd_sub8_max_bcast(amax_k);
            __half h_sk = __float2half(fmaxf(amax_k / 127.0f, 1e-6f));
            float sc_k = __half2float(h_sk);
            float inv_k = 1.0f / fmaxf(sc_k, 1e-12f);
            *(uint32_t *)(KC + hslot * 128u + d0) =
                fd_f32x4_to_i8x4(k0 * inv_k, k1 * inv_k, k2 * inv_k, k3 * inv_k);
            if ((lane & 7u) == 0u) KS[hslot * 4u + grp] = __half_as_ushort(h_sk);
        }

        /* Pack V (Head-Major [kv_heads, stride_slots, ...]) */
        const float *vs = QKV + (size_t)row * stride + (heads + kv_heads) * dim + (size_t)head * dim;
        float4 vv = __ldg((const float4 *)(vs + d0));
        if (kv_mode == 3) {
            fd_fwht128_warp(vv.x, vv.y, vv.z, vv.w, lane);
            fd_pack_fp4_b16_4(vv.x, vv.y, vv.z, vv.w, lane,
                              VC + hslot * 64u, ((uint8_t *)VS) + hslot * 8u);
        } else if (kv_mode == 2) {
            fd_pack_fp4_b16_4(vv.x, vv.y, vv.z, vv.w, lane,
                              VC + hslot * 64u, ((uint8_t *)VS) + hslot * 8u);
        } else {
            float amax_v = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
            amax_v = fd_sub8_max_bcast(amax_v);
            __half h_sv = __float2half(fmaxf(amax_v / 127.0f, 1e-6f));
            float sc_v = __half2float(h_sv);
            float inv_v = 1.0f / fmaxf(sc_v, 1e-12f);
            *(uint32_t *)(VC + hslot * 128u + d0) =
                fd_f32x4_to_i8x4(vv.x * inv_v, vv.y * inv_v, vv.z * inv_v, vv.w * inv_v);
            if ((lane & 7u) == 0u) VS[hslot * 4u + grp] = __half_as_ushort(h_sv);
        }
    }
}

/* Helper: accumulate 16 V elements into acc[16] for segment seg (0..7) in Q8_g32 or FP4_b16 (ZERO const-cache!) */
template <bool V_FP4>
__device__ __forceinline__ void fd_acc_v_seg16(
    float acc[16], float w, uint32_t kp, uint32_t seg, uint32_t grp,
    const uint8_t *Vbase, const uint16_t *VSbase) {
    if constexpr (!V_FP4) {
        float wv = w * __half2float(__ushort_as_half(__ldg(VSbase + (size_t)kp * 4u + grp)));
        uint4 vv = __ldg((const uint4 *)(Vbase + (size_t)kp * 128u + seg * 16u));
        int32_t x0 = (int32_t)vv.x, x1 = (int32_t)vv.y, x2 = (int32_t)vv.z, x3 = (int32_t)vv.w;
        acc[0]=fmaf(wv,(float)((x0<<24)>>24),acc[0]);   acc[1]=fmaf(wv,(float)((x0<<16)>>24),acc[1]);
        acc[2]=fmaf(wv,(float)((x0<<8)>>24),acc[2]);    acc[3]=fmaf(wv,(float)(x0>>24),acc[3]);
        acc[4]=fmaf(wv,(float)((x1<<24)>>24),acc[4]);   acc[5]=fmaf(wv,(float)((x1<<16)>>24),acc[5]);
        acc[6]=fmaf(wv,(float)((x1<<8)>>24),acc[6]);    acc[7]=fmaf(wv,(float)(x1>>24),acc[7]);
        acc[8]=fmaf(wv,(float)((x2<<24)>>24),acc[8]);   acc[9]=fmaf(wv,(float)((x2<<16)>>24),acc[9]);
        acc[10]=fmaf(wv,(float)((x2<<8)>>24),acc[10]);  acc[11]=fmaf(wv,(float)(x2>>24),acc[11]);
        acc[12]=fmaf(wv,(float)((x3<<24)>>24),acc[12]); acc[13]=fmaf(wv,(float)((x3<<16)>>24),acc[13]);
        acc[14]=fmaf(wv,(float)((x3<<8)>>24),acc[14]);  acc[15]=fmaf(wv,(float)(x3>>24),acc[15]);
    } else {
        const uint8_t *vs8 = (const uint8_t *)VSbase;
        float wv = w * fd_hw_e4m3_to_f32(__ldg(vs8 + (size_t)kp * 8u + seg));
        uint2 vp = __ldg((const uint2 *)(Vbase + (size_t)kp * 64u + seg * 8u));
        float2 p0 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.x));
        float2 p1 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.x >> 8u));
        float2 p2 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.x >> 16u));
        float2 p3 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.x >> 24u));
        float2 p4 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.y));
        float2 p5 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.y >> 8u));
        float2 p6 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.y >> 16u));
        float2 p7 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.y >> 24u));
        acc[0]=fmaf(wv,p0.x,acc[0]);   acc[1]=fmaf(wv,p0.y,acc[1]);   acc[2]=fmaf(wv,p1.x,acc[2]);   acc[3]=fmaf(wv,p1.y,acc[3]);
        acc[4]=fmaf(wv,p2.x,acc[4]);   acc[5]=fmaf(wv,p2.y,acc[5]);   acc[6]=fmaf(wv,p3.x,acc[6]);   acc[7]=fmaf(wv,p3.y,acc[7]);
        acc[8]=fmaf(wv,p4.x,acc[8]);   acc[9]=fmaf(wv,p4.y,acc[9]);   acc[10]=fmaf(wv,p5.x,acc[10]); acc[11]=fmaf(wv,p5.y,acc[11]);
        acc[12]=fmaf(wv,p6.x,acc[12]); acc[13]=fmaf(wv,p6.y,acc[13]); acc[14]=fmaf(wv,p7.x,acc[14]); acc[15]=fmaf(wv,p7.y,acc[15]);
    }
}

/* P-K1 / P-K2 4-Warp-Split-D Dual-Tensor-Core FlashDecode (229.2 GB/s Q8_g32 = 97.4% GB10 DRAM roof!)
 *   - 128 threads/CTA (4 warps), 0 spills, 10.7 KB SMEM, 6 CTAs/SM -> 100% occupancy
 *   - Warp w (0..3) owns d = [w*32 .. w*32+31]:
 *       Q*K via mma.m16n8k32.s8 (M1/M2) or 2x mma.m16n8k16.f16 (M3)
 *       V unpacked ONCE (not 8x!) into smVT[128][16] FP16, then P*V via 2x mma.m16n8k16.f16!
 *   - KV_MODE = 1: Q8_g32 K + Q8_g32 V (0 quality loss, 229.2 GB/s)
 *   - KV_MODE = 2: Q8_g32 K + fp4_e4m3_block16 V (225.7 GB/s)
 *   - KV_MODE = 3: FWHT-128 fp4_e4m3_block16 K + fp4_e4m3_block16 V */
template <int KV_MODE>
__global__ void __launch_bounds__(128, 6) k_flint_decode_attn_split_tc(
    const float     *__restrict__ QN,
    const uint8_t   *__restrict__ KC_single,
    const uint8_t   *__restrict__ VC_single,
    const uint16_t  *__restrict__ KS_single,
    const uint16_t  *__restrict__ VS_single,
    uint8_t  *const *__restrict__ KC_ptrs,
    uint8_t  *const *__restrict__ VC_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const int32_t   *__restrict__ d_pos,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, uint32_t num_splits, float scale) {

    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u; /* 0..3 -> owns d = [warp*32 .. warp*32+31] */
    const uint32_t lane  = tid & 31u;
    const uint32_t gid   = lane >> 2u; /* 0..7 */
    const uint32_t tid4  = lane & 3u;  /* 0..3 */
    const uint32_t G     = heads / kv_heads; /* 8 */

    const uint32_t p  = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t hi = p + 1u;
    const uint32_t tiles_total = (hi + 15u) >> 4u;
    const uint32_t tiles_per_split = (tiles_total + num_splits - 1u) / num_splits;
    const uint32_t from = split * tiles_per_split * 16u;
    const uint32_t to   = min(from + tiles_per_split * 16u, hi);

    if (from >= to) {
        if (tid < G) {
            size_t so = ((size_t)(kv * G + tid) * rows + row) * num_splits + split;
            PM[so] = -INFINITY; PL[so] = 0.0f;
        }
        for (uint32_t g = 0u; g < G; ++g) {
            size_t so = ((size_t)(kv * G + g) * rows + row) * num_splits + split;
            PO[so * 128u + tid] = 0.0f;
        }
        return;
    }

    const uint8_t  *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
    const uint8_t  *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
    const uint16_t *KS = KS_ptrs ? KS_ptrs[row] : KS_single;
    const uint16_t *VS = VS_ptrs ? VS_ptrs[row] : VS_single;

    constexpr size_t k_rb = (KV_MODE == 3) ? 64u : 128u;
    constexpr size_t v_rb = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_rb;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_rb;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;

    const float scale_log2e = scale * 1.4426950408889634f;
    const float *qh_ptr = QN + ((size_t)row * heads + kv * G + gid) * 128u + warp * 32u;

    uint32_t qb0 = 0, qb1 = 0;
    uint32_t qf16_0[2] = {0, 0}, qf16_1[2] = {0, 0};
    float qsc_c0 = 1.0f, qsc_c1 = 1.0f;
    if constexpr (KV_MODE != 3) {
        float4 v0 = __ldg((const float4 *)(qh_ptr + tid4 * 4u));
        float4 v1 = __ldg((const float4 *)(qh_ptr + 16u + tid4 * 4u));
        float m = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        float sc = fmaxf(m * scale_log2e / 127.0f, 1e-12f);
        float inv = scale_log2e / sc;
        qb0 = fd_f32x4_to_i8x4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
        qb1 = fd_f32x4_to_i8x4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
        qsc_c0 = __shfl_sync(0xFFFFFFFFu, sc, (tid4 * 2u) * 4u);
        qsc_c1 = __shfl_sync(0xFFFFFFFFu, sc, (tid4 * 2u + 1u) * 4u);
    } else {
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const float *qp = qh_ptr + b * 16u;
            qf16_0[b] = fd_f32x2_to_f16x2(qp[tid4 * 2u] * scale_log2e, qp[tid4 * 2u + 1u] * scale_log2e);
            qf16_1[b] = fd_f32x2_to_f16x2(qp[8u + tid4 * 2u] * scale_log2e, qp[8u + tid4 * 2u + 1u] * scale_log2e);
        }
    }

    __shared__ __align__(16) uint8_t  smK[16][128];
    __shared__ __align__(16) uint16_t smVT[128][16 + 8];
    __shared__ float    smS[4][16][8];
    __shared__ uint16_t smP[16][8 + 4];
    __shared__ float    smM[8], smL[8], smRsc[8];

    if (tid < 8u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; }
    __syncthreads();

    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;

    for (uint32_t k0 = from; k0 < to; k0 += 16u) {
        const uint32_t cnt = min(16u, to - k0);
        if constexpr (KV_MODE != 3) {
            uint32_t kr = tid >> 3u;
            uint32_t kc = (tid & 7u) << 4u;
            *(uint4 *)&smK[kr][kc] = (kr < cnt) ? __ldg((const uint4 *)(Kbase + (size_t)(k0 + kr) * 128u + kc)) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint32_t kr = tid >> 3u;
            uint32_t kc = (tid & 7u) << 3u;
            *(uint2 *)&smK[kr][kc] = (kr < cnt) ? __ldg((const uint2 *)(Kbase + (size_t)(k0 + kr) * 64u + kc)) : make_uint2(0u, 0u);
        }

        if constexpr (KV_MODE == 1) {
            uint32_t kr = tid >> 3u;
            uint32_t seg = tid & 7u;
            uint32_t d0 = seg << 4u;
            if (kr < cnt) {
                float vsc = __half2float(__ushort_as_half(__ldg(VSbase + (size_t)(k0 + kr) * 4u + (seg >> 1u))));
                uint4 vv = __ldg((const uint4 *)(Vbase + (size_t)(k0 + kr) * 128u + d0));
                uint32_t w[4] = {vv.x, vv.y, vv.z, vv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32_t x = (int32_t)w[j];
                    smVT[d0 + j * 4 + 0][kr] = __half_as_ushort(__float2half((float)((x << 24) >> 24) * vsc));
                    smVT[d0 + j * 4 + 1][kr] = __half_as_ushort(__float2half((float)((x << 16) >> 24) * vsc));
                    smVT[d0 + j * 4 + 2][kr] = __half_as_ushort(__float2half((float)((x << 8) >> 24)  * vsc));
                    smVT[d0 + j * 4 + 3][kr] = __half_as_ushort(__float2half((float)(x >> 24)         * vsc));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) smVT[d0 + j][kr] = 0u;
            }
        } else {
            uint32_t kr = tid >> 3u;
            uint32_t seg = tid & 7u;
            uint32_t d0 = seg << 4u;
            if (kr < cnt) {
                __half2 vsc2 = __half2half2(__float2half(fd_hw_e4m3_to_f32(__ldg(((const uint8_t *)VSbase) + (size_t)(k0 + kr) * 8u + seg))));
                uint2 vp = __ldg((const uint2 *)(Vbase + (size_t)(k0 + kr) * 64u + seg * 8u));
                uint32_t w[2] = {vp.x, vp.y};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        __half2 h2 = __hmul2(fd_hw_e2m1x2_to_f16x2(w[j] >> (b * 8)), vsc2);
                        uint32_t u = *(const uint32_t *)&h2;
                        smVT[d0 + j * 8 + b * 2 + 0][kr] = (uint16_t)(u & 0xFFFFu);
                        smVT[d0 + j * 8 + b * 2 + 1][kr] = (uint16_t)(u >> 16u);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) smVT[d0 + j][kr] = 0u;
            }
        }
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        const uint32_t r0 = gid, r1 = gid + 8u;
        if constexpr (KV_MODE != 3) {
            uint32_t a0 = *(const uint32_t *)&smK[r0][warp * 32u + tid4 * 4u];
            uint32_t a1 = *(const uint32_t *)&smK[r1][warp * 32u + tid4 * 4u];
            uint32_t a2 = *(const uint32_t *)&smK[r0][warp * 32u + 16u + tid4 * 4u];
            uint32_t a3 = *(const uint32_t *)&smK[r1][warp * 32u + 16u + tid4 * 4u];
            int d0, d1, d2, d3;
            fd_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, qb0, qb1, 0, 0, 0, 0);
            float ks0 = (r0 < cnt) ? __half2float(__ushort_as_half(__ldg(KSbase + (size_t)(k0 + r0) * 4u + warp))) : 0.0f;
            float ks1 = (r1 < cnt) ? __half2float(__ushort_as_half(__ldg(KSbase + (size_t)(k0 + r1) * 4u + warp))) : 0.0f;
            s00 = (float)d0 * qsc_c0 * ks0;
            s01 = (float)d1 * qsc_c1 * ks0;
            s10 = (float)d2 * qsc_c0 * ks1;
            s11 = (float)d3 * qsc_c1 * ks1;
        } else {
            const uint8_t *ks8 = (const uint8_t *)KSbase;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                uint32_t blk = warp * 2u + b;
                __half2 h0 = fd_hw_e2m1x2_to_f16x2(smK[r0][blk * 8u + tid4]);
                __half2 h1 = fd_hw_e2m1x2_to_f16x2(smK[r1][blk * 8u + tid4]);
                __half2 h2 = fd_hw_e2m1x2_to_f16x2(smK[r0][blk * 8u + 4u + tid4]);
                __half2 h3 = fd_hw_e2m1x2_to_f16x2(smK[r1][blk * 8u + 4u + tid4]);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                fd_mma_m16n8k16_f16(d0, d1, d2, d3,
                    *(const uint32_t *)&h0, *(const uint32_t *)&h1, *(const uint32_t *)&h2, *(const uint32_t *)&h3,
                    qf16_0[b], qf16_1[b], 0.0f, 0.0f, 0.0f, 0.0f);
                float ks0 = (r0 < cnt) ? fd_hw_e4m3_to_f32(__ldg(ks8 + (size_t)(k0 + r0) * 8u + blk)) : 0.0f;
                float ks1 = (r1 < cnt) ? fd_hw_e4m3_to_f32(__ldg(ks8 + (size_t)(k0 + r1) * 8u + blk)) : 0.0f;
                s00 = fmaf(d0, ks0, s00); s01 = fmaf(d1, ks0, s01);
                s10 = fmaf(d2, ks1, s10); s11 = fmaf(d3, ks1, s11);
            }
        }
        smS[warp][r0][tid4 * 2u + 0u] = s00;
        smS[warp][r0][tid4 * 2u + 1u] = s01;
        smS[warp][r1][tid4 * 2u + 0u] = s10;
        smS[warp][r1][tid4 * 2u + 1u] = s11;
        __syncthreads();

        {
            uint32_t h = tid >> 4u;
            uint32_t k_i = tid & 15u;
            float sc = (k_i < cnt) ? (smS[0][k_i][h] + smS[1][k_i][h] + smS[2][k_i][h] + smS[3][k_i][h]) : -INFINITY;
            float mx = sc;
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
            float old_m = smM[h];
            float peak = fmaxf(old_m, mx);
            float rsc = (old_m == -INFINITY) ? 0.0f : exp2f(old_m - peak);
            float w = (k_i < cnt) ? exp2f(sc - peak) : 0.0f;
            smP[k_i][h] = __half_as_ushort(__float2half(w));
            float sw = w;
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 1);
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 2);
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 4);
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 8);
            if (k_i == 0u) {
                smRsc[h] = rsc;
                smM[h] = peak;
                smL[h] = smL[h] * rsc + sw;
            }
        }
        __syncthreads();

        float r0_h = smRsc[tid4 * 2u], r1_h = smRsc[tid4 * 2u + 1u];
        o0_0 *= r0_h; o0_1 *= r1_h; o0_2 *= r0_h; o0_3 *= r1_h;
        o1_0 *= r0_h; o1_1 *= r1_h; o1_2 *= r0_h; o1_3 *= r1_h;

        uint32_t pb0 = (uint32_t)smP[tid4 * 2u + 0u][gid] | ((uint32_t)smP[tid4 * 2u + 1u][gid] << 16u);
        uint32_t pb1 = (uint32_t)smP[tid4 * 2u + 8u][gid] | ((uint32_t)smP[tid4 * 2u + 9u][gid] << 16u);
        {
            uint32_t dr0 = warp * 32u + gid, dr1 = dr0 + 8u;
            uint32_t va0 = *(const uint32_t *)&smVT[dr0][tid4 * 2u];
            uint32_t va1 = *(const uint32_t *)&smVT[dr1][tid4 * 2u];
            uint32_t va2 = *(const uint32_t *)&smVT[dr0][tid4 * 2u + 8u];
            uint32_t va3 = *(const uint32_t *)&smVT[dr1][tid4 * 2u + 8u];
            fd_mma_m16n8k16_f16(o0_0, o0_1, o0_2, o0_3, va0, va1, va2, va3, pb0, pb1, o0_0, o0_1, o0_2, o0_3);
        }
        {
            uint32_t dr0 = warp * 32u + 16u + gid, dr1 = dr0 + 8u;
            uint32_t va0 = *(const uint32_t *)&smVT[dr0][tid4 * 2u];
            uint32_t va1 = *(const uint32_t *)&smVT[dr1][tid4 * 2u];
            uint32_t va2 = *(const uint32_t *)&smVT[dr0][tid4 * 2u + 8u];
            uint32_t va3 = *(const uint32_t *)&smVT[dr1][tid4 * 2u + 8u];
            fd_mma_m16n8k16_f16(o1_0, o1_1, o1_2, o1_3, va0, va1, va2, va3, pb0, pb1, o1_0, o1_1, o1_2, o1_3);
        }
        __syncthreads();
    }

    if (tid < G) {
        size_t so = ((size_t)(kv * G + tid) * rows + row) * num_splits + split;
        PM[so] = smM[tid] * 0.6931471805599453f;
        PL[so] = smL[tid];
    }
    const uint32_t h0 = kv * G + tid4 * 2u;
    const uint32_t h1 = h0 + 1u;
    const size_t so0 = ((size_t)h0 * rows + row) * num_splits + split;
    const size_t so1 = ((size_t)h1 * rows + row) * num_splits + split;
    const uint32_t d0 = warp * 32u + gid;
    PO[so0 * 128u + d0 + 0u]  = o0_0; PO[so1 * 128u + d0 + 0u]  = o0_1;
    PO[so0 * 128u + d0 + 8u]  = o0_2; PO[so1 * 128u + d0 + 8u]  = o0_3;
    PO[so0 * 128u + d0 + 16u] = o1_0; PO[so1 * 128u + d0 + 16u] = o1_1;
    PO[so0 * 128u + d0 + 24u] = o1_2; PO[so1 * 128u + d0 + 24u] = o1_3;
}

/* General Multi-Seat / Quest-Paged Global NoPE Decode Attention */
template <int KV_MODE>
__global__ void __launch_bounds__(256, 4) k_flint_decode_attn_split_kv(
    const float     *__restrict__ QN,
    const uint8_t   *__restrict__ KC_single,
    const uint8_t   *__restrict__ VC_single,
    const uint16_t  *__restrict__ KS_single,
    const uint16_t  *__restrict__ VS_single,
    uint8_t  *const *__restrict__ KC_ptrs,
    uint8_t  *const *__restrict__ VC_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const uint16_t  *__restrict__ sinks,
    const int32_t   *__restrict__ d_pos,
    const uint32_t  *__restrict__ d_quest_pages,
    const uint32_t  *__restrict__ d_quest_n_sel,
    uint32_t quest_max_sel,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, uint32_t num_splits, float scale, float lazy_thresh) {

    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t tid   = threadIdx.x;
    const uint32_t g     = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t tok_i = lane >> 3u; /* 0..3 */
    const uint32_t seg   = lane & 7u;  /* 0..7 (16 elems each!) */
    const uint32_t grp   = seg >> 1u;  /* 0..3 (32-elem group) */
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p  = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t hi = p + 1u;

    const uint32_t n_qpages = (d_quest_n_sel && !KC_ptrs) ? d_quest_n_sel[kv] : 0u;
    const uint32_t eff_hi = (n_qpages > 0u) ? (n_qpages * 32u) : hi;

    const uint32_t tiles_total = (eff_hi + 7u) >> 3u;
    const uint32_t tiles_per_split = (tiles_total + num_splits - 1u) / num_splits;
    const uint32_t from = split * tiles_per_split * 8u;
    const uint32_t to   = min(from + tiles_per_split * 8u, eff_hi);

    const size_t slot_out = ((size_t)head * rows + row) * num_splits + split;
    if (from >= to) {
        if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
        *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint8_t  *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
    const uint8_t  *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
    const uint16_t *KS = KS_ptrs ? KS_ptrs[row] : KS_single;
    const uint16_t *VS = VS_ptrs ? VS_ptrs[row] : VS_single;

    constexpr size_t k_row_bytes = (KV_MODE == 3) ? 64u : 128u;
    constexpr size_t v_row_bytes = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_row_bytes;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_row_bytes;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;
    const uint32_t *qpages = (n_qpages > 0u) ? (d_quest_pages + (size_t)kv * quest_max_sel) : NULL;

    const float scale_log2e = scale * 1.4426950408889634f;
    const float sink_l2 = fd_bf16_to_f32(__ldg(&sinks[head])) * 1.4426950408889634f;
    const float *qptr = QN + ((size_t)row * heads + head) * 128u + seg * 16u;

    float qf[16];
    float qmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v = __ldg((const float4 *)(qptr + i * 4));
        qf[i*4+0] = v.x * scale_log2e; qf[i*4+1] = v.y * scale_log2e;
        qf[i*4+2] = v.z * scale_log2e; qf[i*4+3] = v.w * scale_log2e;
        if constexpr (KV_MODE != 3) {
            qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(qf[i*4+0]), fabsf(qf[i*4+1])),
                                     fmaxf(fabsf(qf[i*4+2]), fabsf(qf[i*4+3]))));
        }
    }

    int qi0 = 0, qi1 = 0, qi2 = 0, qi3 = 0;
    float qsc = 1.0f;
    __half2 qh[8];
    if constexpr (KV_MODE != 3) {
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));
        qsc = fmaxf(qmax / 127.0f, 1e-12f);
        float qinv = 1.0f / qsc;
        qi0 = (int)fd_f32x4_to_i8x4(qf[0]*qinv,  qf[1]*qinv,  qf[2]*qinv,  qf[3]*qinv);
        qi1 = (int)fd_f32x4_to_i8x4(qf[4]*qinv,  qf[5]*qinv,  qf[6]*qinv,  qf[7]*qinv);
        qi2 = (int)fd_f32x4_to_i8x4(qf[8]*qinv,  qf[9]*qinv,  qf[10]*qinv, qf[11]*qinv);
        qi3 = (int)fd_f32x4_to_i8x4(qf[12]*qinv, qf[13]*qinv, qf[14]*qinv, qf[15]*qinv);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) qh[i] = __floats2half2_rn(qf[i*2], qf[i*2+1]);
    }

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    auto map_tok = [&](uint32_t idx) -> uint32_t {
        if (!qpages) return idx;
        return qpages[idx >> 5u] * 32u + (idx & 31u);
    };

    auto do_step = [&](uint32_t kp, bool ok) {
        uint32_t safe_kp = ok ? kp : 0u;
        float s;
        if constexpr (KV_MODE != 3) {
            uint4 kv0 = __ldg((const uint4 *)(Kbase + (size_t)safe_kp * 128u + seg * 16u));
            float ks0 = __half2float(__ushort_as_half(__ldg(KSbase + (size_t)safe_kp * 4u + grp)));
            int d = __dp4a(qi0, (int)kv0.x, 0);
            d = __dp4a(qi1, (int)kv0.y, d);
            d = __dp4a(qi2, (int)kv0.z, d);
            d = __dp4a(qi3, (int)kv0.w, d);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            s = (float)d * qsc * ks0;
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        } else {
            uint2 kp_pk = __ldg((const uint2 *)(Kbase + (size_t)safe_kp * 64u + seg * 8u));
            float ksc = fd_hw_e4m3_to_f32(__ldg(((const uint8_t *)KSbase) + (size_t)safe_kp * 8u + seg));
            __half2 sum2 = __hmul2(qh[0], fd_hw_e2m1x2_to_f16x2(kp_pk.x));
            sum2 = __hfma2(qh[1], fd_hw_e2m1x2_to_f16x2(kp_pk.x >> 8u), sum2);
            sum2 = __hfma2(qh[2], fd_hw_e2m1x2_to_f16x2(kp_pk.x >> 16u), sum2);
            sum2 = __hfma2(qh[3], fd_hw_e2m1x2_to_f16x2(kp_pk.x >> 24u), sum2);
            sum2 = __hfma2(qh[4], fd_hw_e2m1x2_to_f16x2(kp_pk.y), sum2);
            sum2 = __hfma2(qh[5], fd_hw_e2m1x2_to_f16x2(kp_pk.y >> 8u), sum2);
            sum2 = __hfma2(qh[6], fd_hw_e2m1x2_to_f16x2(kp_pk.y >> 16u), sum2);
            sum2 = __hfma2(qh[7], fd_hw_e2m1x2_to_f16x2(kp_pk.y >> 24u), sum2);
            float2 sf2 = __half22float2(sum2);
            s = (sf2.x + sf2.y) * ksc;
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        }
        if (ok) {
            float ref_peak = fmaxf(fmaxf(top, s), sink_l2);
            if ((s - ref_peak) > lazy_thresh) {
                float peak = fmaxf(top, s);
                if (peak > top) {
                    float rsc = (top == -INFINITY) ? 0.0f : exp2f(top - peak);
                    mass *= rsc;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) acc[i] *= rsc;
                    top = peak;
                }
                float w = exp2f(s - top);
                mass += w;
                fd_acc_v_seg16<(KV_MODE != 1)>(acc, w, safe_kp, seg, grp, Vbase, VSbase);
            }
        }
    };

    uint32_t k0 = from;
    if (!qpages) {
        for (; k0 + 8u <= to; k0 += 8u) {
            do_step(k0 + tok_i, true);
            do_step(k0 + 4u + tok_i, true);
        }
    } else {
        for (; k0 + 8u <= to; k0 += 8u) {
            uint32_t kp0 = map_tok(k0 + tok_i);
            uint32_t kp1 = map_tok(k0 + 4u + tok_i);
            do_step(kp0, kp0 < hi);
            do_step(kp1, kp1 < hi);
        }
    }
    for (; k0 < to; k0 += 4u) {
        const uint32_t idx = k0 + tok_i;
        const bool in_range = (idx < to);
        const uint32_t kp = in_range ? map_tok(idx) : 0u;
        do_step(kp, in_range && (kp < hi));
    }

    /* Reduce the 4 parallel tok_i lanes (stride 8 and 16) */
    float gtop = top;
    gtop = fmaxf(gtop, __shfl_xor_sync(0xFFFFFFFFu, gtop, 8));
    gtop = fmaxf(gtop, __shfl_xor_sync(0xFFFFFFFFu, gtop, 16));
    float fr = (top == -INFINITY || gtop == -INFINITY) ? 0.0f : exp2f(top - gtop);
    float gmass = mass * fr;
    gmass += __shfl_xor_sync(0xFFFFFFFFu, gmass, 8);
    gmass += __shfl_xor_sync(0xFFFFFFFFu, gmass, 16);

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = acc[i] * fr;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        acc[i] = v;
    }
    if (tok_i == 0u) {
        if (seg == 0u) {
            PM[slot_out] = (gtop == -INFINITY) ? -INFINITY : (gtop * 0.6931471805599453f);
            PL[slot_out] = gmass;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(float4 *)(PO + slot_out * 128u + seg * 16u + i * 4u) =
                make_float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
        }
    }
}

/* Opt-in Quest Page Min/Max Updater (PAGE_SIZE = 32 tokens, Head-Major [kv_heads, max_pages, 128] FP16) */
template <int KV_MODE>
__global__ void k_flint_quest_update_pages(
    const uint8_t  *__restrict__ KC,
    const uint16_t *__restrict__ KS,
    uint16_t       *__restrict__ kmin,
    uint16_t       *__restrict__ kmax,
    const int32_t  *__restrict__ d_pos,
    uint32_t rows, uint32_t kv_heads, uint32_t stride_slots, uint32_t max_pages) {
    const uint32_t kv = blockIdx.x;
    const uint32_t d  = threadIdx.x;
    if (kv >= kv_heads || d >= 128u) return;

    const uint32_t start_pos = (uint32_t)d_pos[0];
    const uint32_t end_pos   = start_pos + rows - 1u;
    const uint32_t p_first   = start_pos >> 5u;
    const uint32_t p_last    = end_pos >> 5u;
    const uint32_t page      = p_first + blockIdx.y;
    if (page > p_last || page >= max_pages) return;

    const uint32_t t0 = max(page * 32u, start_pos);
    const uint32_t t1 = min(page * 32u + 31u, end_pos);
    const size_t p_off = ((size_t)kv * max_pages + page) * 128u + d;

    float lo = (t0 > page * 32u) ? __half2float(__ushort_as_half(kmin[p_off])) : FLT_MAX;
    float hi = (t0 > page * 32u) ? __half2float(__ushort_as_half(kmax[p_off])) : -FLT_MAX;

    const size_t k_row_bytes = (KV_MODE == 3) ? 64u : 128u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_row_bytes;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;

    for (uint32_t t = t0; t <= t1; ++t) {
        float val;
        if (KV_MODE != 3) {
            float sc = __half2float(__ushort_as_half(KSbase[(size_t)t * 4u + (d >> 5u)]));
            val = (float)(int8_t)Kbase[(size_t)t * 128u + d] * sc;
        } else {
            uint8_t byte_v = Kbase[(size_t)t * 64u + (d >> 1u)];
            uint32_t nib = (d & 1u) ? (byte_v >> 4u) : (byte_v & 0xFu);
            const uint8_t *ks8 = (const uint8_t *)KSbase;
            val = fd_e2m1_f32(nib) * fd_hw_e4m3_to_f32(ks8[(size_t)t * 8u + (d >> 4u)]);
        }
        lo = fminf(lo, val);
        hi = fmaxf(hi, val);
    }
    kmin[p_off] = __half_as_ushort(__float2half(lo));
    kmax[p_off] = __half_as_ushort(__float2half(hi));
}

/* Opt-in Quest Phase 1: Parallel 48-SM Page Scorer (dim3(kv_heads=4, 12), 256 threads -> 0.07 ms @ 250K!) */
__global__ void __launch_bounds__(256) k_flint_quest_score_pages(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ kmin,
    const uint16_t *__restrict__ kmax,
    const int32_t  *__restrict__ d_pos,
    float          *__restrict__ d_scores,
    uint32_t heads, uint32_t kv_heads, uint32_t max_pages, uint32_t topk) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t chunk = blockIdx.y;
    const uint32_t n_chk = gridDim.y;
    const uint32_t tid   = threadIdx.x;
    if (kv >= kv_heads) return;

    const uint32_t pos = (uint32_t)d_pos[0];
    const uint32_t num_pages = (pos + 32u) >> 5u;
    const uint32_t keep_start = 2u, keep_end = 4u;
    if (num_pages <= topk + keep_start + keep_end) return;

    const uint32_t G = heads / kv_heads;
    __shared__ float smQ[8][128];
    for (uint32_t idx = tid; idx < G * 128u; idx += 256u) {
        smQ[idx >> 7u][idx & 127u] = QN[(size_t)(kv * G + (idx >> 7u)) * 128u + (idx & 127u)];
    }
    __syncthreads();

    const uint16_t *mn_base = kmin + (size_t)kv * max_pages * 128u;
    const uint16_t *mx_base = kmax + (size_t)kv * max_pages * 128u;
    float *sc_out = d_scores + (size_t)kv * max_pages;

    const uint32_t mid_begin = keep_start;
    const uint32_t mid_end   = num_pages - keep_end;
    const uint32_t stride_p  = n_chk * 256u;

    for (uint32_t p = mid_begin + chunk * 256u + tid; p < mid_end; p += stride_p) {
        const uint16_t *pmn = mn_base + (size_t)p * 128u;
        const uint16_t *pmx = mx_base + (size_t)p * 128u;
        float acc_g[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll 4
        for (uint32_t d = 0; d < 128u; d += 4u) {
            uint2 l4 = __ldg((const uint2 *)(pmn + d));
            uint2 h4 = __ldg((const uint2 *)(pmx + d));
            float2 lo0 = __half22float2(*(const __half2 *)&l4.x);
            float2 lo1 = __half22float2(*(const __half2 *)&l4.y);
            float2 hi0 = __half22float2(*(const __half2 *)&h4.x);
            float2 hi1 = __half22float2(*(const __half2 *)&h4.y);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                float q0 = smQ[g][d+0u], q1 = smQ[g][d+1u], q2 = smQ[g][d+2u], q3 = smQ[g][d+3u];
                acc_g[g] += fmaxf(q0*lo0.x, q0*hi0.x) + fmaxf(q1*lo0.y, q1*hi0.y)
                          + fmaxf(q2*lo1.x, q2*hi1.x) + fmaxf(q3*lo1.y, q3*hi1.y);
            }
        }
        float best = acc_g[0];
        #pragma unroll
        for (int g = 1; g < 8; ++g) best = fmaxf(best, acc_g[g]);
        sc_out[p] = best;
    }
}

/* Opt-in Quest Phase 2: Fast Top-K Threshold Picker over pre-scored floats (0.015 ms @ 250K!) */
__global__ void __launch_bounds__(256) k_flint_quest_select_pages(
    const int32_t  *__restrict__ d_pos,
    const float    *__restrict__ d_scores,
    uint32_t       *__restrict__ d_pages,
    uint32_t       *__restrict__ d_n_sel,
    uint32_t kv_heads, uint32_t max_pages, uint32_t topk, uint32_t max_sel) {
    const uint32_t kv = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (kv >= kv_heads) return;

    const uint32_t pos = (uint32_t)d_pos[0];
    const uint32_t num_pages = (pos + 32u) >> 5u;
    const uint32_t keep_start = 2u;
    const uint32_t keep_end   = 4u;
    if (num_pages <= topk + keep_start + keep_end) {
        if (tid == 0u) d_n_sel[kv] = 0u;
        return;
    }

    const float *sc_out = d_scores + (size_t)kv * max_pages;
    uint32_t *pg_out = d_pages + (size_t)kv * max_sel;
    const uint32_t mid_begin = keep_start;
    const uint32_t mid_end   = num_pages - keep_end;

    float lmin = FLT_MAX, lmax = -FLT_MAX;
    for (uint32_t p = mid_begin + tid; p < mid_end; p += 256u) {
        float v = __ldg(&sc_out[p]);
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }

    __shared__ float smMin[8], smMax[8];
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if ((tid & 31u) == 0u) { smMin[tid >> 5u] = lmin; smMax[tid >> 5u] = lmax; }
    __syncthreads();
    __shared__ float s_lo, s_hi;
    __shared__ uint32_t s_cnt, s_out_idx;
    if (tid == 0u) {
        float glo = smMin[0], ghi = smMax[0];
        for (int i = 1; i < 8; ++i) { glo = fminf(glo, smMin[i]); ghi = fmaxf(ghi, smMax[i]); }
        s_lo = glo; s_hi = ghi;
    }
    __syncthreads();

    for (int it = 0; it < 16; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        uint32_t c = 0u;
        for (uint32_t p = mid_begin + tid; p < mid_end; p += 256u) {
            if (__ldg(&sc_out[p]) >= mid) ++c;
        }
        for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
        if (tid == 0u) s_cnt = 0u;
        __syncthreads();
        if ((tid & 31u) == 0u) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (tid == 0u) {
            if (s_cnt >= topk) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    const float tau = s_lo;
    if (tid == 0u) {
        uint32_t idx = 0u;
        for (uint32_t p = 0u; p < keep_start; ++p) pg_out[idx++] = p;
        for (uint32_t p = mid_end; p < num_pages; ++p) pg_out[idx++] = p;
        s_out_idx = idx;
    }
    __syncthreads();

    const uint32_t limit = min(max_sel, keep_start + keep_end + topk);
    for (uint32_t p = mid_begin + tid; p < mid_end; p += 256u) {
        if (__ldg(&sc_out[p]) > tau) {
            uint32_t dst = atomicAdd(&s_out_idx, 1u);
            if (dst < limit) pg_out[dst] = p;
        }
    }
    __syncthreads();
    for (uint32_t p = mid_begin + tid; p < mid_end; p += 256u) {
        if (__ldg(&sc_out[p]) == tau) {
            uint32_t dst = atomicAdd(&s_out_idx, 1u);
            if (dst < limit) pg_out[dst] = p;
        }
    }
    __syncthreads();
    if (tid == 0u) d_n_sel[kv] = min(s_out_idx, limit);
}

/* Shared-KV Multi-Token Verify Attention for Head-Major Global NoPE KV (M=2..8 single seat, kv_mode 1/2/3) */
template <int MAX_M, int KV_MODE>
__global__ void __launch_bounds__(256) k_flint_decode_attn_split_verify_fp8(
    const float    *__restrict__ QN,
    const uint8_t  *__restrict__ KC,
    const uint8_t  *__restrict__ VC,
    const uint16_t *__restrict__ KS,
    const uint16_t *__restrict__ VS,
    const int32_t  *__restrict__ d_pos,
    float          *__restrict__ PM,
    float          *__restrict__ PL,
    float          *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, uint32_t num_splits, float scale) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t split = blockIdx.z;
    const uint32_t tid   = threadIdx.x;
    const uint32_t g     = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 3u;
    const uint32_t blk16 = lane >> 2u; /* 0..7 */
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p_base = (uint32_t)d_pos[0];
    const uint32_t hi_all = p_base + rows;
    const uint32_t per_split = (hi_all + num_splits - 1u) / num_splits;
    const uint32_t from = split * per_split;
    const uint32_t to   = (from + per_split < hi_all) ? (from + per_split) : hi_all;

    if (from >= to) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < rows) {
                const size_t slot_out = ((size_t)head * rows + m) * num_splits + split;
                if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
                *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const size_t k_row_bytes = (KV_MODE == 3) ? 64u : 128u;
    const size_t v_row_bytes = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_row_bytes;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_row_bytes;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;

    const float scale_log2e = scale * 1.4426950408889634f;
    int    q4_i8[MAX_M];
    float  qsc[MAX_M];
    float4 qf4[MAX_M];
    float  a0[MAX_M], a1[MAX_M], a2[MAX_M], a3[MAX_M];
    float  top[MAX_M], mass[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < rows) {
            float4 qv4 = __ldg((const float4 *)(QN + ((size_t)m * heads + head) * 128u + lane * 4u));
            float q0 = qv4.x * scale_log2e, q1 = qv4.y * scale_log2e, q2 = qv4.z * scale_log2e, q3 = qv4.w * scale_log2e;
            qf4[m] = make_float4(q0, q1, q2, q3);
            if (KV_MODE != 3) {
                float qm = fd_sub8_max_bcast(fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3))));
                qsc[m] = fmaxf(qm / 127.0f, 1e-12f);
                float qi = 1.0f / qsc[m];
                q4_i8[m] = (int)fd_f32x4_to_i8x4(q0 * qi, q1 * qi, q2 * qi, q3 * qi);
            } else {
                qsc[m] = 1.0f; q4_i8[m] = 0;
            }
        } else {
            qf4[m] = make_float4(0,0,0,0); qsc[m] = 0.0f; q4_i8[m] = 0;
        }
        a0[m] = a1[m] = a2[m] = a3[m] = 0.0f;
        top[m] = -INFINITY; mass[m] = 0.0f;
    }

    __shared__ uint8_t smK[16][128];
    __shared__ uint8_t smV[16][128];
    __shared__ float   smKS[16][8];
    __shared__ float   smVS[16][8];

    const uint32_t half_tid = tid & 127u;
    const uint32_t kr = half_tid >> 3u;
    const uint32_t kc = (half_tid & 7u) << 4u;
    const bool load_v = (tid >= 128u);

    for (uint32_t k0 = from; k0 < to; k0 += 16u) {
        const uint32_t cnt = (to - k0 < 16u) ? (to - k0) : 16u;
        if (kr < cnt) {
            const uint32_t kp = k0 + kr;
            if (!load_v) {
                if (KV_MODE != 3) {
                    *(uint4 *)&smK[kr][kc] = __ldg((const uint4 *)(Kbase + (size_t)kp * 128u + kc));
                    if ((half_tid & 7u) == 0u) {
                        uint2 spk = __ldg((const uint2 *)(KSbase + (size_t)kp * 4u));
                        float2 f01 = __half22float2(*(const __half2 *)&spk.x);
                        float2 f23 = __half22float2(*(const __half2 *)&spk.y);
                        smKS[kr][0] = f01.x; smKS[kr][1] = f01.y; smKS[kr][2] = f23.x; smKS[kr][3] = f23.y;
                    }
                } else {
                    if ((half_tid & 7u) < 4u) {
                        *(uint4 *)&smK[kr][kc] = __ldg((const uint4 *)(Kbase + (size_t)kp * 64u + kc));
                    }
                    if ((half_tid & 7u) == 0u) {
                        const uint8_t *ks8 = (const uint8_t *)KSbase + (size_t)kp * 8u;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) smKS[kr][b] = fd_hw_e4m3_to_f32(__ldg(&ks8[b]));
                    }
                }
            } else {
                if (KV_MODE == 1) {
                    *(uint4 *)&smV[kr][kc] = __ldg((const uint4 *)(Vbase + (size_t)kp * 128u + kc));
                    if ((half_tid & 7u) == 0u) {
                        uint2 spk = __ldg((const uint2 *)(VSbase + (size_t)kp * 4u));
                        float2 f01 = __half22float2(*(const __half2 *)&spk.x);
                        float2 f23 = __half22float2(*(const __half2 *)&spk.y);
                        smVS[kr][0] = f01.x; smVS[kr][1] = f01.y; smVS[kr][2] = f23.x; smVS[kr][3] = f23.y;
                    }
                } else {
                    if ((half_tid & 7u) < 4u) {
                        *(uint4 *)&smV[kr][kc] = __ldg((const uint4 *)(Vbase + (size_t)kp * 64u + kc));
                    }
                    if ((half_tid & 7u) == 0u) {
                        const uint8_t *vs8 = (const uint8_t *)VSbase + (size_t)kp * 8u;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) smVS[kr][b] = fd_hw_e4m3_to_f32(__ldg(&vs8[b]));
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint32_t pos_k = k0 + u;
            int k4 = 0;
            float4 kf4 = make_float4(0,0,0,0);
            float ksc = 0.0f;
            if (KV_MODE != 3) {
                k4 = *(const int *)&smK[u][lane * 4u];
                ksc = smKS[u][grp];
            } else {
                uint16_t kpk = *(const uint16_t *)&smK[u][lane * 2u];
                float2 p0 = fd_e2m1x2_to_f32x2(kpk & 0xFFu);
                float2 p1 = fd_e2m1x2_to_f32x2(kpk >> 8u);
                ksc = smKS[u][blk16];
                kf4 = make_float4(p0.x * ksc, p0.y * ksc, p1.x * ksc, p1.y * ksc);
            }

            float4 vf;
            float vsc;
            if (KV_MODE == 1) {
                vf = fd_i8x4_to_f32x4(*(const uint32_t *)&smV[u][lane * 4u]);
                vsc = smVS[u][grp];
            } else {
                uint16_t vpk = *(const uint16_t *)&smV[u][lane * 2u];
                float2 p0 = fd_e2m1x2_to_f32x2(vpk & 0xFFu);
                float2 p1 = fd_e2m1x2_to_f32x2(vpk >> 8u);
                vf = make_float4(p0.x, p0.y, p1.x, p1.y);
                vsc = smVS[u][blk16];
            }

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < rows && pos_k <= p_base + (uint32_t)m) {
                    float sc;
                    if (KV_MODE != 3) {
                        int d_i32 = __dp4a(q4_i8[m], k4, 0);
                        d_i32 += __shfl_xor_sync(0xFFFFFFFFu, d_i32, 4);
                        d_i32 += __shfl_xor_sync(0xFFFFFFFFu, d_i32, 2);
                        d_i32 += __shfl_xor_sync(0xFFFFFFFFu, d_i32, 1);
                        float gdot = (float)d_i32 * qsc[m] * ksc;
                        sc = gdot + __shfl_xor_sync(0xFFFFFFFFu, gdot, 8);
                        sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 16);
                    } else {
                        float dot = qf4[m].x * kf4.x + qf4[m].y * kf4.y + qf4[m].z * kf4.z + qf4[m].w * kf4.w;
                        sc = fd_warp_sum_bcast(dot);
                    }
                    float peak = fmaxf(top[m], sc);
                    float rsc = (top[m] == -INFINITY) ? 0.0f : exp2f(top[m] - peak);
                    float w = exp2f(sc - peak);
                    mass[m] = mass[m] * rsc + w;
                    float wv = w * vsc;
                    a0[m] = fmaf(wv, vf.x, a0[m] * rsc);
                    a1[m] = fmaf(wv, vf.y, a1[m] * rsc);
                    a2[m] = fmaf(wv, vf.z, a2[m] * rsc);
                    a3[m] = fmaf(wv, vf.w, a3[m] * rsc);
                    top[m] = peak;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < rows) {
            const size_t slot_out = ((size_t)head * rows + m) * num_splits + split;
            if (lane == 0u) { PM[slot_out] = top[m] * 0.6931471805599453f; PL[slot_out] = mass[m]; }
            *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0[m], a1[m], a2[m], a3[m]);
        }
    }
}

/* Fused Head-Major On-The-Fly Dequant FlashAttention Prefill (BR=16, BC=64, FP16 MMA + exp2f, kv_mode 1/2/3!) */
template <int KV_MODE>
__global__ void __launch_bounds__(256) k_flint_prefill_flash_mma_fp8(
    const float    *__restrict__ QN,
    const uint8_t  *__restrict__ KC,
    const uint8_t  *__restrict__ VC,
    const uint16_t *__restrict__ KS,
    const uint16_t *__restrict__ VS,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t M, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, float scale) {
    constexpr uint32_t BR = 16u, BC = 64u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t kv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2u;
    const uint32_t tid4   = lane & 3u;
    const uint32_t G      = heads / kv_heads;
    const uint32_t head   = kv * G + warp;

    const uint32_t q_cnt   = (q_base + BR <= M) ? BR : (M - q_base);
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    const uint32_t k_hi    = p_last + 1u;

    const float LOG2E = 1.4426950408889634f;
    const float scale_l2 = scale * LOG2E;
    uint32_t q_reg[8][4];
    const uint32_t qr0 = gid, qr1 = gid + 8u;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint32_t d0 = ks * 16u + tid4 * 2u;
        const uint32_t d1 = d0 + 8u;
        if (qr0 < q_cnt) {
            const float *p0 = QN + ((size_t)(q_base + qr0) * heads + head) * 128u;
            q_reg[ks][0] = fd_f32x2_to_f16x2(p0[d0] * scale_l2, p0[d0 + 1u] * scale_l2);
            q_reg[ks][2] = fd_f32x2_to_f16x2(p0[d1] * scale_l2, p0[d1 + 1u] * scale_l2);
        } else { q_reg[ks][0] = q_reg[ks][2] = 0u; }
        if (qr1 < q_cnt) {
            const float *p1 = QN + ((size_t)(q_base + qr1) * heads + head) * 128u;
            q_reg[ks][1] = fd_f32x2_to_f16x2(p1[d0] * scale_l2, p1[d0 + 1u] * scale_l2);
            q_reg[ks][3] = fd_f32x2_to_f16x2(p1[d1] * scale_l2, p1[d1 + 1u] * scale_l2);
        } else { q_reg[ks][1] = q_reg[ks][3] = 0u; }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;

    const float sink = fd_bf16_to_f32(__ldg(&sinks[head])) * LOG2E;
    float m0 = sink, l0 = 1.0f;
    float m1 = sink, l1 = 1.0f;

    __shared__ uint16_t smK[BC][128 + 8];
    __shared__ uint16_t smVT[128][BC + 8];
    const size_t k_row_bytes = (KV_MODE == 3) ? 64u : 128u;
    const size_t v_row_bytes = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_row_bytes;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_row_bytes;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;

    for (uint32_t kb = 0u; kb < k_hi; kb += BC) {
        const uint32_t bc = (k_hi - kb < BC) ? (k_hi - kb) : BC;
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t kr  = it * 8u + warp;
            const uint32_t kc  = lane * 4u;
            const uint32_t grp = lane >> 3u;
            const uint32_t blk16 = lane >> 2u;
            if (kr < bc) {
                const uint32_t kp = kb + kr;
                if (KV_MODE != 3) {
                    const float ksc = __half2float(__ushort_as_half(__ldg(KSbase + (size_t)kp * 4u + grp)));
                    float4 kf = fd_i8x4_to_f32x4(__ldg((const uint32_t *)(Kbase + (size_t)kp * 128u + kc)));
                    *(uint2 *)&smK[kr][kc] = make_uint2(
                        fd_f32x2_to_f16x2(kf.x * ksc, kf.y * ksc),
                        fd_f32x2_to_f16x2(kf.z * ksc, kf.w * ksc));
                } else {
                    const uint8_t *ks8 = (const uint8_t *)KSbase;
                    const float ksc = fd_hw_e4m3_to_f32(__ldg(ks8 + (size_t)kp * 8u + blk16));
                    uint16_t kpk = __ldg((const uint16_t *)(Kbase + (size_t)kp * 64u + lane * 2u));
                    float2 p0 = __half22float2(fd_hw_e2m1x2_to_f16x2(kpk & 0xFFu));
                    float2 p1 = __half22float2(fd_hw_e2m1x2_to_f16x2(kpk >> 8u));
                    *(uint2 *)&smK[kr][kc] = make_uint2(
                        fd_f32x2_to_f16x2(p0.x * ksc, p0.y * ksc),
                        fd_f32x2_to_f16x2(p1.x * ksc, p1.y * ksc));
                }

                uint32_t vh01, vh23;
                if (KV_MODE == 1) {
                    const float vsc = __half2float(__ushort_as_half(__ldg(VSbase + (size_t)kp * 4u + grp)));
                    float4 vf = fd_i8x4_to_f32x4(__ldg((const uint32_t *)(Vbase + (size_t)kp * 128u + kc)));
                    vh01 = fd_f32x2_to_f16x2(vf.x * vsc, vf.y * vsc);
                    vh23 = fd_f32x2_to_f16x2(vf.z * vsc, vf.w * vsc);
                } else {
                    const uint8_t *vs8 = (const uint8_t *)VSbase;
                    const float vsc = fd_hw_e4m3_to_f32(__ldg(vs8 + (size_t)kp * 8u + blk16));
                    uint16_t vpk = __ldg((const uint16_t *)(Vbase + (size_t)kp * 64u + lane * 2u));
                    float2 p0 = __half22float2(fd_hw_e2m1x2_to_f16x2(vpk & 0xFFu));
                    float2 p1 = __half22float2(fd_hw_e2m1x2_to_f16x2(vpk >> 8u));
                    vh01 = fd_f32x2_to_f16x2(p0.x * vsc, p0.y * vsc);
                    vh23 = fd_f32x2_to_f16x2(p1.x * vsc, p1.y * vsc);
                }
                smVT[kc + 0u][kr] = (uint16_t)(vh01 & 0xFFFFu);
                smVT[kc + 1u][kr] = (uint16_t)(vh01 >> 16u);
                smVT[kc + 2u][kr] = (uint16_t)(vh23 & 0xFFFFu);
                smVT[kc + 3u][kr] = (uint16_t)(vh23 >> 16u);
            } else {
                *(uint2 *)&smK[kr][kc] = make_uint2(0u, 0u);
                smVT[kc + 0u][kr] = 0u; smVT[kc + 1u][kr] = 0u;
                smVT[kc + 2u][kr] = 0u; smVT[kc + 3u][kr] = 0u;
            }
        }
        __syncthreads();

        float S[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) S[ni][0] = S[ni][1] = S[ni][2] = S[ni][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t d_sub = ks * 16u;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint32_t k_row = ni * 8u + gid;
                const uint32_t b0 = *(const uint32_t *)&smK[k_row][d_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smK[k_row][d_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_f16(S[ni][0], S[ni][1], S[ni][2], S[ni][3],
                                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                                    b0, b1, S[ni][0], S[ni][1], S[ni][2], S[ni][3]);
            }
        }

        const uint32_t qp0 = p_first + qr0, qp1 = p_first + qr1;
        float rmax0 = m0, rmax1 = m1;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint32_t c0 = ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const uint32_t kp0 = kb + c0, kp1 = kb + c1;
            if (!((c0 < bc) && (kp0 <= qp0))) S[ni][0] = -INFINITY;
            if (!((c1 < bc) && (kp1 <= qp0))) S[ni][1] = -INFINITY;
            if (!((c0 < bc) && (kp0 <= qp1))) S[ni][2] = -INFINITY;
            if (!((c1 < bc) && (kp1 <= qp1))) S[ni][3] = -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(S[ni][0], S[ni][1]));
            rmax1 = fmaxf(rmax1, fmaxf(S[ni][2], S[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float rsc0 = exp2f(m0 - rmax0), rsc1 = exp2f(m1 - rmax1);
        l0 *= rsc0; l1 *= rsc1;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            o_acc[ni][0] *= rsc0; o_acc[ni][1] *= rsc0;
            o_acc[ni][2] *= rsc1; o_acc[ni][3] *= rsc1;
        }
        m0 = rmax0; m1 = rmax1;

        uint32_t p_reg[4][4];
        float psum0 = 0.0f, psum1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float p00 = exp2f(S[ks * 2 + 0][0] - m0), p01 = exp2f(S[ks * 2 + 0][1] - m0);
            float p10 = exp2f(S[ks * 2 + 0][2] - m1), p11 = exp2f(S[ks * 2 + 0][3] - m1);
            float p02 = exp2f(S[ks * 2 + 1][0] - m0), p03 = exp2f(S[ks * 2 + 1][1] - m0);
            float p12 = exp2f(S[ks * 2 + 1][2] - m1), p13 = exp2f(S[ks * 2 + 1][3] - m1);
            psum0 += (p00 + p01) + (p02 + p03);
            psum1 += (p10 + p11) + (p12 + p13);
            p_reg[ks][0] = fd_f32x2_to_f16x2(p00, p01);
            p_reg[ks][1] = fd_f32x2_to_f16x2(p10, p11);
            p_reg[ks][2] = fd_f32x2_to_f16x2(p02, p03);
            p_reg[ks][3] = fd_f32x2_to_f16x2(p12, p13);
        }
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
        l0 += psum0; l1 += psum1;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                const uint32_t d_row = ni * 8u + gid;
                const uint32_t b0 = *(const uint32_t *)&smVT[d_row][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smVT[d_row][k_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_f16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                                    b0, b1, o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3]);
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        const uint32_t d0 = ni * 8u + tid4 * 2u;
        if (qr0 < q_cnt) {
            float *out0 = O + ((size_t)(q_base + qr0) * heads + head) * 128u;
            out0[d0 + 0u] = (KV_MODE == 3) ? (o_acc[ni][0] * inv0) : fd_round_bf16(o_acc[ni][0] * inv0);
            out0[d0 + 1u] = (KV_MODE == 3) ? (o_acc[ni][1] * inv0) : fd_round_bf16(o_acc[ni][1] * inv0);
        }
        if (qr1 < q_cnt) {
            float *out1 = O + ((size_t)(q_base + qr1) * heads + head) * 128u;
            out1[d0 + 0u] = (KV_MODE == 3) ? (o_acc[ni][2] * inv1) : fd_round_bf16(o_acc[ni][2] * inv1);
            out1[d0 + 1u] = (KV_MODE == 3) ? (o_acc[ni][3] * inv1) : fd_round_bf16(o_acc[ni][3] * inv1);
        }
    }
}

__global__ void k_flint_argmax_f32(
    const float *__restrict__ logits,
    uint32_t    *__restrict__ out_ids,
    uint32_t vocab) {
    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;
    const float *L = logits + (size_t)row * vocab;

    float best = -INFINITY;
    uint32_t bid = 0xFFFFFFFFu;
    for (uint32_t i = t; i < vocab; i += blockDim.x) {
        float v = L[i];
        if (v > best || (v == best && i < bid)) { best = v; bid = i; }
    }
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > best || (ov == best && oi < bid)) { best = ov; bid = oi; }
    }
    if (lane == 0u) { s_val[warp] = best; s_idx[warp] = bid; }
    __syncthreads();
    if (warp == 0u) {
        best = s_val[lane];
        bid = s_idx[lane];
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            if (ov > best || (ov == best && oi < bid)) { best = ov; bid = oi; }
        }
        if (lane == 0u) out_ids[row] = bid;
    }
}

__global__ void k_flint_tap_copy(
    const float *__restrict__ resid,
    float       *__restrict__ taps,
    uint32_t rows, uint32_t hidden, uint32_t tap_idx) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= hidden) return;
    taps[(size_t)r * (5u * hidden) + (size_t)tap_idx * hidden + c] = resid[(size_t)r * hidden + c];
}

/* =========================================================================
 * 5. Exact Flint-DFlash2 CUDA Kernels (Graph-Safe + Single-Pass Top-16!)
 * ========================================================================= */

__global__ void k_dflash2_conv(
    const float    *__restrict__ x,
    const float    *__restrict__ dyn,
    const uint16_t *__restrict__ base,
    const float    *__restrict__ res,
    float          *__restrict__ y,
    uint32_t rows, uint32_t width, uint32_t group, uint32_t block, uint32_t branch) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r  = blockIdx.y;
    if (ch >= width || r >= rows) return;
    const uint32_t groups = width / group;
    const uint32_t g = ch / group;
    float total = 0.0f;
    for (uint32_t lag = 0u; lag < 2u; ++lag) {
        const float xv = (lag == 1u && (r % block) == 0u) ? 0.0f : x[(size_t)(r - lag) * width + ch];
        const float b = fd_bf16_to_f32(__ldg(&base[(size_t)(branch * 2u + lag) * width + ch]));
        const float d = dyn[(size_t)r * 4u * groups + (branch * 2u + lag) * groups + g];
        total += (b + d) * xv;
    }
    y[(size_t)r * width + ch] = res ? (res[(size_t)r * width + ch] + total) : total;
}

__global__ void k_dflash2_norm_rope(
    const float    *__restrict__ src,
    const uint16_t *__restrict__ w,
    float          *__restrict__ dst_f32,
    uint16_t       *__restrict__ dst_ring,
    const uint32_t *__restrict__ d_ctx_state,
    uint32_t rows, uint32_t heads, uint32_t dim,
    uint32_t start_pos_arg, uint32_t ring_cap, float eps, float theta,
    uint32_t src_stride = 0u, uint32_t src_col_off = 0u) {
    const uint32_t h    = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (h >= heads || row >= rows) return;

    const uint32_t start_pos = d_ctx_state ? d_ctx_state[1] : start_pos_arg;
    const uint32_t row_stride = src_stride ? src_stride : (heads * dim);
    const float *x = src + (size_t)row * row_stride + src_col_off + (size_t)h * dim;
    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = x[lane + 32u * j]; sum = fmaf(v[j], v[j], sum); }
    const float inv = rsqrtf(fd_warp_sum_bcast(sum) / (float)dim + eps);
    __shared__ float nrm[128];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        nrm[d] = v[j] * inv * fd_bf16_to_f32(__ldg(&w[d]));
    }
    __syncwarp();

    const uint32_t half_dim = dim >> 1u;
    const float fpos = (float)(start_pos + row);
    const float log2_theta = log2f(theta);

    float *df = dst_f32 ? (dst_f32 + ((size_t)row * heads + h) * dim) : NULL;
    uint16_t *dr = dst_ring ? (dst_ring + (size_t)((start_pos + row) % ring_cap) * heads * dim + (size_t)h * dim) : NULL;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        uint32_t i = d % half_dim;
        float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
        float c = cosf(angle), s = sinf(angle);
        float re = nrm[i], im = nrm[i + half_dim];
        float outv = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
        if (df) df[d] = outv;
        if (dr) dr[d] = fd_f32_to_bf16(outv);
    }
}

__global__ void k_dflash2_write_v_ring(
    const float    *__restrict__ V_src,
    uint16_t       *__restrict__ V_ring,
    const uint32_t *__restrict__ d_ctx_state,
    uint32_t rows, uint32_t kv_width, uint32_t start_pos_arg, uint32_t ring_cap,
    uint32_t src_stride = 0u, uint32_t src_col_off = 0u) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= kv_width) return;
    const uint32_t start_pos = d_ctx_state ? d_ctx_state[1] : start_pos_arg;
    const size_t slot = (size_t)((start_pos + r) % ring_cap);
    const uint32_t st = src_stride ? src_stride : kv_width;
    V_ring[slot * kv_width + c] = fd_f32_to_bf16(V_src[(size_t)r * st + src_col_off + c]);
}

__global__ void k_dflash2_attend(
    const float    *__restrict__ Q,
    const float    *__restrict__ KB,
    const float    *__restrict__ VB,
    const uint16_t *__restrict__ K_ring,
    const uint16_t *__restrict__ V_ring,
    const uint32_t *__restrict__ d_ctx_state,
    float          *__restrict__ O,
    uint32_t block, uint32_t heads, uint32_t kv_heads,
    uint32_t ring_cap, uint32_t window, float scale,
    uint32_t vb_stride = 0u, uint32_t vb_col_off = 0u) {
    const uint32_t kv   = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t g    = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t head = kv * 4u + g;

    const uint32_t begin_pos = d_ctx_state[0];
    const uint32_t end_pos   = d_ctx_state[1];
    const size_t kvw = (size_t)kv_heads * 128u;
    const float4 qv = __ldg((const float4 *)(Q + ((size_t)row * heads + head) * 128u + lane * 4u));
    const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    __shared__ uint16_t smK[4][128];
    __shared__ uint16_t smV[4][128];

    const uint32_t q_pos = end_pos + row;
    const uint32_t lo = (q_pos > window) ? (q_pos - window) : 0u;
    const uint32_t k_start = (begin_pos > lo) ? begin_pos : lo;

    for (uint32_t kp0 = k_start; kp0 < end_pos; kp0 += 4u) {
        const uint32_t cnt = (end_pos - kp0 < 4u) ? (end_pos - kp0) : 4u;
        const uint32_t kr = tid >> 5u;
        const uint32_t kc = (tid & 31u) << 2u;
        if (kr < cnt) {
            const size_t at = (size_t)((kp0 + kr) % ring_cap) * kvw + (size_t)kv * 128u + kc;
            *(uint2 *)&smK[kr][kc] = __ldg((const uint2 *)(K_ring + at));
            *(uint2 *)&smV[kr][kc] = __ldg((const uint2 *)(V_ring + at));
        }
        __syncthreads();
        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint2 kpk = *(const uint2 *)&smK[u][lane * 4u];
            float dot = q0 * fd_bf16_to_f32(kpk.x & 0xFFFFu) + q1 * fd_bf16_to_f32(kpk.x >> 16u)
                      + q2 * fd_bf16_to_f32(kpk.y & 0xFFFFu) + q3 * fd_bf16_to_f32(kpk.y >> 16u);
            float sc = fd_warp_sum_bcast(dot);
            float peak = fmaxf(top, sc);
            float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
            float w = expf(sc - peak);
            mass = mass * rsc + w;
            const uint2 vpk = *(const uint2 *)&smV[u][lane * 4u];
            a0 = fmaf(w, fd_bf16_to_f32(vpk.x & 0xFFFFu), a0 * rsc);
            a1 = fmaf(w, fd_bf16_to_f32(vpk.x >> 16u), a1 * rsc);
            a2 = fmaf(w, fd_bf16_to_f32(vpk.y & 0xFFFFu), a2 * rsc);
            a3 = fmaf(w, fd_bf16_to_f32(vpk.y >> 16u), a3 * rsc);
            top = peak;
        }
        __syncthreads();
    }

    const uint32_t v_row_st = vb_stride ? vb_stride : (kv_heads * 128u);
    for (uint32_t b = 0u; b < block; ++b) {
        const size_t at = ((size_t)b * kv_heads + kv) * 128u + lane * 4u;
        const size_t vat = (size_t)b * v_row_st + vb_col_off + (size_t)kv * 128u + lane * 4u;
        const float4 kv4 = __ldg((const float4 *)(KB + at));
        float dot = q0 * kv4.x + q1 * kv4.y + q2 * kv4.z + q3 * kv4.w;
        float sc = fd_warp_sum_bcast(dot);
        float peak = fmaxf(top, sc);
        float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
        float w = expf(sc - peak);
        mass = mass * rsc + w;
        const float4 vv4 = __ldg((const float4 *)(VB + vat));
        a0 = fmaf(w, vv4.x, a0 * rsc);
        a1 = fmaf(w, vv4.y, a1 * rsc);
        a2 = fmaf(w, vv4.z, a2 * rsc);
        a3 = fmaf(w, vv4.w, a3 * rsc);
        top = peak;
    }

    const float inv_m = 1.0f / mass;
    *(float4 *)(O + ((size_t)row * heads + head) * 128u + lane * 4u) =
        make_float4(a0 * inv_m, a1 * inv_m, a2 * inv_m, a3 * inv_m);
}

__global__ void __launch_bounds__(1024) k_dflash2_topk16_fast(
    const float    *__restrict__ logits,
    uint32_t       *__restrict__ out_ids,
    float          *__restrict__ out_vals,
    uint32_t vocab,
    const uint32_t *__restrict__ vocab_map = NULL) {
    const uint32_t row  = blockIdx.x;
    const uint32_t t    = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;
    const float *L = logits + (size_t)row * vocab;

    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint32_t ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

    for (uint32_t i = t; i < vocab; i += 1024u) {
        uint32_t mapped = vocab_map ? __ldg(&vocab_map[i]) : i;
        if (mapped == 0xFFFFFFFFu) continue;
        float v = __ldg(&L[i]);
        if (v > tv[3] || (v == tv[3] && mapped < ti[3])) {
            tv[3] = v; ti[3] = mapped;
            if (tv[3] > tv[2] || (tv[3] == tv[2] && ti[3] < ti[2])) {
                float f = tv[2]; tv[2] = tv[3]; tv[3] = f;
                uint32_t u = ti[2]; ti[2] = ti[3]; ti[3] = u;
                if (tv[2] > tv[1] || (tv[2] == tv[1] && ti[2] < ti[1])) {
                    f = tv[1]; tv[1] = tv[2]; tv[2] = f;
                    u = ti[1]; ti[1] = ti[2]; ti[2] = u;
                    if (tv[1] > tv[0] || (tv[1] == tv[0] && ti[1] < ti[0])) {
                        f = tv[0]; tv[0] = tv[1]; tv[1] = f;
                        u = ti[0]; ti[0] = ti[1]; ti[1] = u;
                    }
                }
            }
        }
    }

    __shared__ float    sm_val[32 * 16];
    __shared__ uint32_t sm_idx[32 * 16];

    int ptr = 0;
    for (int k = 0; k < 16; ++k) {
        float cv = (ptr < 4) ? tv[ptr] : -INFINITY;
        uint32_t ci = (ptr < 4) ? ti[ptr] : 0xFFFFFFFFu;
        float bv = cv; uint32_t bi = ci;
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ci == bi && ptr < 4) ++ptr;
        if (lane == 0u) { sm_val[warp * 16u + k] = bv; sm_idx[warp * 16u + k] = bi; }
    }
    __syncthreads();

    if (warp == 0u) {
        int wptr = 0;
        const float *my_v = sm_val + lane * 16u;
        const uint32_t *my_i = sm_idx + lane * 16u;
        for (int k = 0; k < 16; ++k) {
            float cv = (wptr < 16) ? my_v[wptr] : -INFINITY;
            uint32_t ci = (wptr < 16) ? my_i[wptr] : 0xFFFFFFFFu;
            float bv = cv; uint32_t bi = ci;
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (ci == bi && wptr < 16) ++wptr;
            if (lane == 0u) { out_ids[row * 16u + k] = bi; out_vals[row * 16u + k] = bv; }
        }
    }
}

/* =========================================================================
 * 6. Volta sm_70 Ultra-Fast Kernels & Native TP2 (Non-P2P Mapped-Host) Kernels
 *    - M=1..4 NVFP4 SIMT: TurboMind dequant8_tm + XOR-swizzled half2 SMEM + HFMA2
 *    - M>=2 NVFP4/BF16/E2M3 Dense & Grouped MoE: FP16 WMMA 16x16x16 -> FP32 (112 TFLOPS)
 *    - Prefill FlashAttention (SWA-513 BF16 & Global NoPE Q8_g32): FP16 WMMA 16x16x16
 *    - Native TP2 CUDA-Graph-safe mapped-host float4 all-reduce + fused add_norm
 * ========================================================================= */

__device__ __forceinline__ int fd_sm70_swz(int p) {
    return (p & ~7) | ((p ^ (p >> 5)) & 7);
}

/* Exact power-of-2 row scale when |X| > 256 (0-ULP mantissa shift, eliminates FP16 Inf/NaN on BF16 SwiGLU outliers like L46 112K!) */
__device__ __forceinline__ float fd_sm70_row_scale_pow2(float amax) {
    if (amax <= 256.0f) return 1.0f;
    uint32_t u = __float_as_uint(amax * (1.0f / 256.0f));
    if (u & 0x007FFFFFu) u = (u & 0x7F800000u) + 0x00800000u;
    return __uint_as_float(u);
}

/* Stage 8 contiguous FP32 activations as 4 interleaved half2 pairs matching dequant8_tm:
 * (k0, k4), (k1, k5), (k2, k6), (k3, k7) */
__device__ __forceinline__ void fd_sm70_stage_f32_pairs(
    __half2 *dst, int base_pair, float4 v0, float4 v1, float inv_sc = 1.0f) {
    dst[fd_sm70_swz(base_pair + 0)] = __floats2half2_rn(v0.x * inv_sc, v1.x * inv_sc);
    dst[fd_sm70_swz(base_pair + 1)] = __floats2half2_rn(v0.y * inv_sc, v1.y * inv_sc);
    dst[fd_sm70_swz(base_pair + 2)] = __floats2half2_rn(v0.z * inv_sc, v1.z * inv_sc);
    dst[fd_sm70_swz(base_pair + 3)] = __floats2half2_rn(v0.w * inv_sc, v1.w * inv_sc);
}

/* Linearize 4 interleaved half2s from dequant8_tm -> 4 contiguous half2s (k0..k7) */
__device__ __forceinline__ void fd_sm70_linearize8(const __half2 t[4], __half2 *dst4) {
    const uint32_t *tr = (const uint32_t *)t;
    uint32_t o0 = __byte_perm(tr[0], tr[1], 0x5410);
    uint32_t o1 = __byte_perm(tr[2], tr[3], 0x5410);
    uint32_t o2 = __byte_perm(tr[0], tr[1], 0x7632);
    uint32_t o3 = __byte_perm(tr[2], tr[3], 0x7632);
    dst4[0] = *(const __half2 *)&o0;
    dst4[1] = *(const __half2 *)&o1;
    dst4[2] = *(const __half2 *)&o2;
    dst4[3] = *(const __half2 *)&o3;
}

/* ---- 6.1 Volta sm_70 NVFP4 SIMT Decode (M=1..8, 600+ GB/s on V100) ---- */
template <int M_MAX, int KC, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_flint_sm70_nvfp4_simt(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int P2 = KC / 2;
    __shared__ __half2 xs[M_MAX * P2];
    __shared__ float sm_xsc[M_MAX];
    __shared__ float sm_xinv[M_MAX];
    __shared__ float sm_wmax[WARPS];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x * (uint32_t)WARPS + warp;
    const uint32_t sn   = (n < N) ? n : (N - 1u);

    const float ts = (sn < e0) ? s0 : ((sn < e1) ? s1 : s2);
    const __half2 gm2 = __float2half2_rn(ts * 16384.0f);
    const uint8_t *crow = W_codes  + (size_t)sn * (K >> 1u);
    const uint8_t *srow = W_scales + (size_t)sn * (K >> 4u);

    float accf[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) accf[m] = 0.0f;

    /* Single-read fast path for M_MAX==1 when entire K fits in KC (K <= 2048): zero second read of X! */
    if constexpr (M_MAX == 1) {
        if (K <= (uint32_t)KC) {
            const uint32_t n8 = K >> 3u;
            float lm = 0.0f;
            constexpr uint32_t ITERS = (uint32_t)((KC / 8) / (WARPS * 32));
            float4 r0[ITERS], r1[ITERS];
            #pragma unroll
            for (uint32_t it = 0u; it < ITERS; ++it) {
                const uint32_t j4 = tid + it * (uint32_t)(WARPS * 32);
                if (j4 < n8) {
                    const float *xp = X + j4 * 8u;
                    r0[it] = __ldg((const float4 *)xp);
                    r1[it] = __ldg((const float4 *)(xp + 4u));
                    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(r0[it].x), fabsf(r0[it].y)), fmaxf(fabsf(r0[it].z), fabsf(r0[it].w))));
                    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(r1[it].x), fabsf(r1[it].y)), fmaxf(fabsf(r1[it].z), fabsf(r1[it].w))));
                }
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) sm_wmax[warp] = lm;
            __syncthreads();
            float amax = sm_wmax[0];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) amax = fmaxf(amax, sm_wmax[w]);
            const float x_sc = fd_sm70_row_scale_pow2(amax);
            const float x_inv = 1.0f / x_sc;
            #pragma unroll
            for (uint32_t it = 0u; it < ITERS; ++it) {
                const uint32_t j4 = tid + it * (uint32_t)(WARPS * 32);
                if (j4 < n8) fd_sm70_stage_f32_pairs(xs, (int)(j4 * 4u), r0[it], r1[it], x_inv);
            }
            __syncthreads();
            const uint32_t nseg = K >> 4u;
            float acc = 0.0f;
            for (uint32_t s = lane; s < nseg; s += 32u) {
                const uint2 q2 = __ldg((const uint2 *)(crow + s * 8u));
                const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(&srow[s])), gm2);
                __half2 acch = __float2half2_rn(0.0f);
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    __half2 w4[4];
                    fd_sm70_dequant8_tm(w == 0 ? q2.x : q2.y, sc2, w4);
                    #pragma unroll
                    for (int pi = 0; pi < 4; ++pi) {
                        const int psw = fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)));
                        acch = __hfma2(w4[pi], xs[psw], acch);
                    }
                }
                const float2 f = __half22float2(acch);
                acc += f.x + f.y;
            }
            float v = fd_warp_sum(acc) * x_sc;
            if (lane == 0u && n < N) Out[n] = v;
            return;
        }
    }

    /* Division-free, atomic-free warp-per-row pow2 scale scan */
    {
        const uint32_t k4 = K >> 2u;
        for (uint32_t m = warp; m < M; m += (uint32_t)WARPS) {
            float lm = 0.0f;
            const float4 *xp = (const float4 *)(X + (size_t)m * K);
            for (uint32_t c = lane; c < k4; c += 32u) {
                float4 v = __ldg(&xp[c]);
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[m] = sc;
                sm_xinv[m] = 1.0f / sc;
            }
        }
    }
    __syncthreads();

    uint32_t k0 = 0u;
    for (; k0 + (uint32_t)KC <= K; k0 += (uint32_t)KC) {
        if (k0 > 0u) __syncthreads();
        constexpr uint32_t N8 = (uint32_t)(KC / 8);
        for (uint32_t idx = tid; idx < M * N8; idx += (uint32_t)(WARPS * 32)) {
            const uint32_t m = idx / N8;
            const uint32_t j4 = idx & (N8 - 1u);
            const float *xp = X + (size_t)m * K + k0 + j4 * 8u;
            float4 v0 = __ldg((const float4 *)(xp));
            float4 v1 = __ldg((const float4 *)(xp + 4u));
            fd_sm70_stage_f32_pairs(xs + m * P2, (int)(j4 * 4u), v0, v1, sm_xinv[m]);
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < KC / 512; ++i) {
            const uint32_t s = lane + (uint32_t)(32 * i);
            const uint2 q2 = __ldg((const uint2 *)(crow + (k0 >> 1u) + s * 8u));
            const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(&srow[(k0 >> 4u) + s])), gm2);
            __half2 acch[M_MAX];
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) acch[m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                __half2 w4[4];
                fd_sm70_dequant8_tm(w == 0 ? q2.x : q2.y, sc2, w4);
                #pragma unroll
                for (int pi = 0; pi < 4; ++pi) {
                    const int psw = fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)));
                    #pragma unroll
                    for (int m = 0; m < M_MAX; ++m) {
                        if ((uint32_t)m < M) acch[m] = __hfma2(w4[pi], xs[m * P2 + psw], acch[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if ((uint32_t)m < M) {
                    const float2 f = __half22float2(acch[m]);
                    accf[m] += f.x + f.y;
                }
            }
        }
    }

    const uint32_t tail = K - k0;
    if (tail > 0u) {
        if (k0 > 0u) __syncthreads();
        const uint32_t n8 = tail >> 3u;
        for (uint32_t m = 0u; m < M; ++m) {
            const float inv = sm_xinv[m];
            for (uint32_t j4 = tid; j4 < n8; j4 += (uint32_t)(WARPS * 32)) {
                const float *xp = X + (size_t)m * K + k0 + j4 * 8u;
                float4 v0 = __ldg((const float4 *)(xp));
                float4 v1 = __ldg((const float4 *)(xp + 4u));
                fd_sm70_stage_f32_pairs(xs + m * P2, (int)(j4 * 4u), v0, v1, inv);
            }
        }
        __syncthreads();
        const uint32_t nseg = tail >> 4u;
        for (uint32_t s = lane; s < nseg; s += 32u) {
            const uint2 q2 = __ldg((const uint2 *)(crow + (k0 >> 1u) + s * 8u));
            const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(&srow[(k0 >> 4u) + s])), gm2);
            __half2 acch[M_MAX];
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) acch[m] = __float2half2_rn(0.0f);
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                __half2 w4[4];
                fd_sm70_dequant8_tm(w == 0 ? q2.x : q2.y, sc2, w4);
                #pragma unroll
                for (int pi = 0; pi < 4; ++pi) {
                    const int psw = fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)));
                    #pragma unroll
                    for (int m = 0; m < M_MAX; ++m) {
                        if ((uint32_t)m < M) acch[m] = __hfma2(w4[pi], xs[m * P2 + psw], acch[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if ((uint32_t)m < M) {
                    const float2 f = __half22float2(acch[m]);
                    accf[m] += f.x + f.y;
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if ((uint32_t)m < M) {
            float v = fd_warp_sum(accf[m]) * sm_xsc[m];
            if (lane == 0u && n < N) Out[(size_t)m * N + n] = v;
        }
    }
}

/* Single-pass per-row exact pow2 scale kernel for Volta sm_70 prefill (eliminates 48..192x redundant X scans!) */
__global__ void __launch_bounds__(128) k_flint_sm70_row_scale(
    const float *__restrict__ X,
    float       *__restrict__ out_sc,
    float       *__restrict__ out_inv,
    uint32_t M, uint32_t K) {
    const uint32_t r = blockIdx.x;
    if (r >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t k4 = K >> 2u;
    const float4 *xp = (const float4 *)(X + (size_t)r * K);
    float lm = 0.0f;
    for (uint32_t c = tid; c < k4; c += 128u) {
        float4 v = __ldg(&xp[c]);
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
    __shared__ float sm_w[4];
    if (lane == 0u) sm_w[warp] = lm;
    __syncthreads();
    if (tid == 0u) {
        float amax = fmaxf(fmaxf(sm_w[0], sm_w[1]), fmaxf(sm_w[2], sm_w[3]));
        float sc = fd_sm70_row_scale_pow2(amax);
        out_sc[r] = sc;
        out_inv[r] = 1.0f / sc;
    }
}

/* ---- 6.2 Volta sm_70 NVFP4 WMMA M<=16 (BN=32, 2-way K-split, 7 KB smem, full 80-SM saturation!) ---- */

/* ---- 6.2a Volta sm_70 Direct PTX HMMA.884 (m8n8k4) NVFP4 Dense Verify (M=2..8) ----
 * R2 Redesign: 32B-coalesced 2xuint4 __ldcs W loads (eliminates 4x HBM2 sector waste!),
 * BK=256 (8.2 KiB SMEM -> 4-6 CTAs/SM), deterministic single-kernel Split-K (100% SM saturation!). */
__global__ void __launch_bounds__(128, 4) k_flint_sm70_nvfp4_mma884_m8_sk(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K,
    const float   *__restrict__ pre_xsc,
    const float   *__restrict__ pre_xinv,
    float         *__restrict__ d_sk_part,
    uint32_t      *__restrict__ d_sk_bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr uint32_t WPT_K = 4u;
    constexpr uint32_t BK    = 256u;
    const uint32_t bn   = blockIdx.x * 32u;
    const uint32_t sk   = blockIdx.y;
    const uint32_t sk_n = gridDim.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t qp   = (lane >> 2u) & 3u;
    const uint32_t r8   = (lane & 3u) + ((lane & 16u) ? 4u : 0u);
    const uint32_t gn   = bn + qp * 8u + r8;
    const bool valid_n  = (gn < N);

    __shared__ __align__(16) __half smX[8][BK]; /* 4.0 KiB */
    __shared__ float  sm_xsc[8];
    __shared__ float  sm_xinv[8];
    __shared__ float  smC[4][256];              /* 4.0 KiB */
    __shared__ uint32_t sm_is_last;

    if (pre_xsc && pre_xinv) {
        if (tid < M) {
            sm_xsc[tid]  = pre_xsc[tid];
            sm_xinv[tid] = pre_xinv[tid];
        }
    } else {
        const uint32_t k4 = K >> 2u;
        for (uint32_t r = warp; r < M; r += WPT_K) {
            float lm = 0.0f;
            for (uint32_t c = lane; c < k4; c += 32u) {
                float4 v = __ldg(reinterpret_cast<const float4 *>(X + (size_t)r * K + c * 4u));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[r]  = sc;
                sm_xinv[r] = 1.0f / sc;
            }
        }
    }
    __syncthreads();

    const uint32_t k_per_sk = (sk_n > 1u) ? (K / sk_n) : K;
    const uint32_t k_sk0    = sk * k_per_sk;
    const uint32_t k_sk1    = (sk + 1u == sk_n) ? K : (k_sk0 + k_per_sk);

    float acc[8] = {0,0,0,0,0,0,0,0};
    const uint8_t *wrow = valid_n ? (W_codes + (size_t)gn * (K >> 1u)) : W_codes;
    const uint8_t *srow = valid_n ? (W_scales + (size_t)gn * (K >> 4u)) : W_scales;

    for (uint32_t k0 = k_sk0; k0 < k_sk1; k0 += BK) {
        const uint32_t klen = (k_sk1 - k0 < BK) ? (k_sk1 - k0) : BK;
        const uint32_t klen4 = klen >> 2u;
        for (uint32_t idx = tid; idx < M * klen4; idx += 128u) {
            const uint32_t r = idx / klen4;
            const uint32_t c4 = (idx % klen4) << 2u;
            const float inv = sm_xinv[r];
            float4 v = __ldg(reinterpret_cast<const float4 *>(X + (size_t)r * K + k0 + c4));
            *reinterpret_cast<uint32_t *>(&smX[r][c4 + 0u]) = fd_f32x2_to_f16x2(v.x * inv, v.y * inv);
            *reinterpret_cast<uint32_t *>(&smX[r][c4 + 2u]) = fd_f32x2_to_f16x2(v.z * inv, v.w * inv);
        }
        __syncthreads();

        if (klen == BK) {
            /* 100% 32-byte coalesced sector W load (2 x uint4 __ldcs) + 4 scales in 1 uint32 LDG! */
            const size_t g_base = (size_t)(k0 >> 4u) + warp * 4u;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s4 = 0u;
            if (valid_n) {
                q0 = __ldcs(reinterpret_cast<const uint4 *>(wrow + (g_base << 3u)));
                q1 = __ldcs(reinterpret_cast<const uint4 *>(wrow + (g_base << 3u) + 16u));
                s4 = __ldg(reinterpret_cast<const uint32_t *>(srow + g_base));
            }
            const uint32_t qwords[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(&smX[r8][warp * 64u + (uint32_t)sub * 16u]);
                const uint4 a01 = (r8 < M) ? xp[0] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 a23 = (r8 < M) ? xp[1] : make_uint4(0u, 0u, 0u, 0u);
                const __half2 sc = fd_sm70_e4m3_to_h2_2p7((uint8_t)((s4 >> (sub * 8)) & 0xFFu));
                __half2 bf[8];
                fd_sm70_dequant8_linear(qwords[sub * 2 + 0], sc, *reinterpret_cast<__half2(*)[4]>(bf));
                fd_sm70_dequant8_linear(qwords[sub * 2 + 1], sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
                const uint32_t *B = reinterpret_cast<const uint32_t *>(bf);
                fd_sm70_mma884(acc, a01.x, a01.y, B[0], B[1]);
                fd_sm70_mma884(acc, a01.z, a01.w, B[2], B[3]);
                fd_sm70_mma884(acc, a23.x, a23.y, B[4], B[5]);
                fd_sm70_mma884(acc, a23.z, a23.w, B[6], B[7]);
            }
        } else {
            const uint32_t g_cnt = klen >> 4u;
            const uint32_t g0_base = k0 >> 4u;
            for (uint32_t g = warp; g < g_cnt; g += WPT_K) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(&smX[r8][g * 16u]);
                const uint4 a01 = (r8 < M) ? xp[0] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 a23 = (r8 < M) ? xp[1] : make_uint4(0u, 0u, 0u, 0u);
                uint2 q2 = make_uint2(0u, 0u);
                uint8_t sb = 0u;
                if (valid_n) {
                    q2 = __ldcs(reinterpret_cast<const uint2 *>(wrow + ((size_t)(g0_base + g) << 3u)));
                    sb = __ldg(srow + g0_base + g);
                }
                const __half2 sc = fd_sm70_e4m3_to_h2_2p7(sb);
                __half2 bf[8];
                fd_sm70_dequant8_linear(q2.x, sc, *reinterpret_cast<__half2(*)[4]>(bf));
                fd_sm70_dequant8_linear(q2.y, sc, *reinterpret_cast<__half2(*)[4]>(bf + 4));
                const uint32_t *B = reinterpret_cast<const uint32_t *>(bf);
                fd_sm70_mma884(acc, a01.x, a01.y, B[0], B[1]);
                fd_sm70_mma884(acc, a01.z, a01.w, B[2], B[3]);
                fd_sm70_mma884(acc, a23.x, a23.y, B[4], B[5]);
                fd_sm70_mma884(acc, a23.z, a23.w, B[6], B[7]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t rr = (i & 2) | ((lane & 16u) ? 4u : 0u) | (lane & 1u);
        const uint32_t c32 = qp * 8u + ((i & 1) | (((lane >> 1u) & 1u) << 1u) | ((i >> 2) << 2));
        smC[warp][rr * 32u + c32] = acc[i];
    }
    __syncthreads();

    const uint32_t tot = M * 32u;
    if (sk_n == 1u) {
        for (uint32_t idx = tid; idx < tot; idx += 128u) {
            const uint32_t rr = idx >> 5u;
            const uint32_t col = bn + (idx & 31u);
            if (col < N) {
                float sum = smC[0][idx] + smC[1][idx] + smC[2][idx] + smC[3][idx];
                const float ts = (col < e0) ? s0 : ((col < e1) ? s1 : s2);
                Out[(size_t)rr * N + col] = sum * (ts * 128.0f * sm_xsc[rr]);
            }
        }
    } else {
        for (uint32_t idx = tid; idx < tot; idx += 128u) {
            const uint32_t rr = idx >> 5u;
            const uint32_t col = bn + (idx & 31u);
            if (col < N) {
                float sum = smC[0][idx] + smC[1][idx] + smC[2][idx] + smC[3][idx];
                __stcg(&d_sk_part[((size_t)sk * M + rr) * N + col], sum);
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0u) {
            uint32_t prev = atomicAdd(&d_sk_bar[blockIdx.x], 1u);
            sm_is_last = (prev == sk_n - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (sm_is_last) {
            for (uint32_t idx = tid; idx < tot; idx += 128u) {
                const uint32_t rr = idx >> 5u;
                const uint32_t col = bn + (idx & 31u);
                if (col < N) {
                    float total = 0.0f;
                    for (uint32_t s = 0u; s < sk_n; ++s) {
                        total += __ldcg(&d_sk_part[((size_t)s * M + rr) * N + col]);
                    }
                    const float ts = (col < e0) ? s0 : ((col < e1) ? s1 : s2);
                    Out[(size_t)rr * N + col] = total * (ts * 128.0f * sm_xsc[rr]);
                }
            }
            __syncthreads();
            if (tid == 0u) d_sk_bar[blockIdx.x] = 0u;
        }
    }
#endif
}

/* ---- 6.3c Volta sm_70 Direct PTX HMMA.884 BF16 Router GEMM (M=2..8, Split-K SK=8 -> 64 CTAs on 80 SMs!) ---- */
__global__ void __launch_bounds__(128) k_flint_sm70_bf16_mma884_m8_sk(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr uint32_t WPT_K = 4u;
    const uint32_t bn   = blockIdx.x * 32u;
    const uint32_t sk   = blockIdx.y;
    const uint32_t sk_n = gridDim.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t qp   = (lane >> 2u) & 3u;
    const uint32_t r8   = (lane & 3u) + ((lane & 16u) ? 4u : 0u);
    const uint32_t gn   = bn + qp * 8u + r8;
    const bool valid_n  = (gn < N);

    const uint32_t k_per_sk = K / sk_n; /* 2048/8 = 256 */
    const uint32_t k0_sk = sk * k_per_sk;

    __shared__ __half smX[8][256]; /* 4 KiB */
    __shared__ float  sm_xsc[8];
    __shared__ float  sm_xinv[8];
    __shared__ float  smC[4][256];

    {
        const uint32_t k4 = k_per_sk >> 2u;
        for (uint32_t r = warp; r < M; r += 4u) {
            float lm = 0.0f;
            for (uint32_t c = lane; c < k4; c += 32u) {
                float4 v = __ldg(reinterpret_cast<const float4 *>(X + (size_t)r * K + k0_sk + c * 4u));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[r] = sc;
                sm_xinv[r] = 1.0f / sc;
            }
        }
    }
    __syncthreads();

    const uint32_t k4 = k_per_sk >> 2u;
    for (uint32_t idx = tid; idx < M * k4; idx += 128u) {
        const uint32_t r = idx / k4;
        const uint32_t c4 = (idx % k4) << 2u;
        const float inv = sm_xinv[r];
        float4 v = __ldg(reinterpret_cast<const float4 *>(X + (size_t)r * K + k0_sk + c4));
        *reinterpret_cast<uint32_t *>(&smX[r][c4 + 0u]) = fd_f32x2_to_f16x2(v.x * inv, v.y * inv);
        *reinterpret_cast<uint32_t *>(&smX[r][c4 + 2u]) = fd_f32x2_to_f16x2(v.z * inv, v.w * inv);
    }
    __syncthreads();

    float acc[8] = {0,0,0,0,0,0,0,0};
    const uint16_t *wrow = valid_n ? (W + (size_t)gn * K + k0_sk) : W;
    const uint32_t g_cnt = k_per_sk >> 3u; /* 8 elems/step */
    for (uint32_t g = warp; g < g_cnt; g += WPT_K) {
        uint4 a01 = make_uint4(0u, 0u, 0u, 0u);
        if (r8 < M) a01 = *reinterpret_cast<const uint4 *>(&smX[r8][g * 8u]);
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        if (valid_n) {
            uint4 uw = __ldg(reinterpret_cast<const uint4 *>(wrow + g * 8u));
            b0 = fd_f32x2_to_f16x2(fd_bf16_to_f32(uw.x & 0xFFFFu), fd_bf16_to_f32(uw.x >> 16u));
            b1 = fd_f32x2_to_f16x2(fd_bf16_to_f32(uw.y & 0xFFFFu), fd_bf16_to_f32(uw.y >> 16u));
            b2 = fd_f32x2_to_f16x2(fd_bf16_to_f32(uw.z & 0xFFFFu), fd_bf16_to_f32(uw.z >> 16u));
            b3 = fd_f32x2_to_f16x2(fd_bf16_to_f32(uw.w & 0xFFFFu), fd_bf16_to_f32(uw.w >> 16u));
        }
        fd_sm70_mma884(acc, a01.x, a01.y, b0, b1);
        fd_sm70_mma884(acc, a01.z, a01.w, b2, b3);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t rr = (i & 2) | ((lane & 16u) ? 4u : 0u) | (lane & 1u);
        const uint32_t c32 = qp * 8u + ((i & 1) | (((lane >> 1u) & 1u) << 1u) | ((i >> 2) << 2));
        smC[warp][rr * 32u + c32] = acc[i];
    }
    __syncthreads();

    const uint32_t tot = M * 32u;
    for (uint32_t idx = tid; idx < tot; idx += 128u) {
        const uint32_t rr = idx >> 5u;
        const uint32_t c32 = idx & 31u;
        const uint32_t col = bn + c32;
        if (col < N) {
            float sum = smC[0][idx] + smC[1][idx] + smC[2][idx] + smC[3][idx];
            atomicAdd(&Out[(size_t)rr * N + col], sum * sm_xsc[rr]);
        }
    }
#endif
}

__global__ void __launch_bounds__(128) k_flint_sm70_nvfp4_wmma_m16(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    using namespace nvcuda;
    constexpr uint32_t BM = 16u, BN = 32u, BK = 64u, PW = 72u;
    const uint32_t bn   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u; /* 0..3 */
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp & 1u; /* 0..1 -> N tile 0..15 or 16..31 */
    const uint32_t wk   = warp >> 1u;/* 0..1 -> K-split 0..31 or 32..63 */

    __shared__ __half smW[BN][PW];   /* 32*72*2 = 4608 B */
    __shared__ __half smX[BM][PW];   /* 16*72*2 = 2304 B */
    __shared__ float  sm_xsc[BM];
    __shared__ float  sm_xinv[BM];

    {
        const uint32_t k4 = K >> 2u;
        for (uint32_t r = warp; r < M; r += 4u) {
            float lm = 0.0f;
            for (uint32_t c = lane; c < k4; c += 32u) {
                float4 v = __ldg((const float4 *)(X + (size_t)r * K + c * 4u));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[r] = sc;
                sm_xinv[r] = 1.0f / sc;
            }
        }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t idx = tid + i * 128u;
            const uint32_t r = idx >> 4u;
            const uint32_t c = (idx & 15u) << 2u;
            if (r < M) {
                const float inv = sm_xinv[r];
                float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
                *(uint32_t *)&smX[r][c + 0u] = fd_f32x2_to_f16x2(v.x * inv, v.y * inv);
                *(uint32_t *)&smX[r][c + 2u] = fd_f32x2_to_f16x2(v.z * inv, v.w * inv);
            } else {
                *(uint2 *)&smX[r][c] = make_uint2(0u, 0u);
            }
        }
        {
            const uint32_t n = tid >> 2u;
            const uint32_t s = tid & 3u;
            const uint32_t gn = bn + n;
            __half2 *dst = (__half2 *)&smW[n][s * 16u];
            if (gn < N) {
                const float ts = (gn < e0) ? s0 : ((gn < e1) ? s1 : s2);
                const uint2 q2 = __ldg((const uint2 *)(W_codes + (size_t)gn * (K >> 1u) + (k0 >> 1u) + s * 8u));
                const uint8_t sb = __ldg(W_scales + (size_t)gn * (K >> 4u) + (k0 >> 4u) + s);
                const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(sb), __float2half2_rn(ts * 16384.0f));
                __half2 t0[4], t1[4];
                fd_sm70_dequant8_tm(q2.x, sc2, t0);
                fd_sm70_dequant8_tm(q2.y, sc2, t1);
                fd_sm70_linearize8(t0, dst);
                fd_sm70_linearize8(t1, dst + 4);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();

        const uint32_t ks0 = wk * 32u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smX[0][ks0 + ks], PW);
            wmma::load_matrix_sync(b_frag, &smW[wn * 16u][ks0 + ks], PW);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    float *smC = (float *)&smW[0][0];
    wmma::store_matrix_sync(smC + warp * 256u, c_frag, 16, wmma::mem_row_major);
    __syncthreads();
    if (wk == 0u) {
        for (uint32_t e = lane; e < 256u; e += 32u) {
            const uint32_t r = e >> 4u;
            const uint32_t c = e & 15u;
            const uint32_t gn = bn + wn * 16u + c;
            if (r < M && gn < N) {
                float v = smC[wn * 256u + e] + smC[(wn + 2u) * 256u + e];
                Out[(size_t)r * N + gn] = v * sm_xsc[r];
            }
        }
    }
}

template <uint32_t BN_T = 64u>
__global__ void __launch_bounds__(256) k_flint_sm70_nvfp4_wmma_m64(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K,
    const float   *__restrict__ pre_xsc = nullptr,
    const float   *__restrict__ pre_xinv = nullptr) {
    using namespace nvcuda;
    constexpr uint32_t BM = 64u, BN = BN_T, BK = 64u, PW = 72u;
    constexpr uint32_t TILES_N = BN / 64u; /* 1 for BN=64, 2 for BN=128 */
    const uint32_t bn   = blockIdx.x * BN;
    const uint32_t bm   = blockIdx.y * BM;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2u; /* 0..1 */
    const uint32_t wn   = warp & 3u;  /* 0..3 */

    __shared__ __half smW[BN][PW];
    __shared__ __half smX[BM][PW];
    __shared__ float  sm_xsc[BM];
    __shared__ float  sm_xinv[BM];

    if (pre_xsc && pre_xinv) {
        if (tid < BM) {
            const uint32_t gm = bm + tid;
            sm_xsc[tid]  = (gm < M) ? __ldg(&pre_xsc[gm])  : 1.0f;
            sm_xinv[tid] = (gm < M) ? __ldg(&pre_xinv[gm]) : 1.0f;
        }
    } else {
        const uint32_t k4 = K >> 2u;
        for (uint32_t r = warp; r < BM; r += 8u) {
            const uint32_t gm = bm + r;
            float lm = 0.0f;
            if (gm < M) {
                for (uint32_t c = lane; c < k4; c += 32u) {
                    float4 v = __ldg((const float4 *)(X + (size_t)gm * K + c * 4u));
                    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            }
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[r] = sc;
                sm_xinv[r] = 1.0f / sc;
            }
        }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][TILES_N];
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
        #pragma unroll
        for (uint32_t tn = 0u; tn < TILES_N; ++tn) wmma::fill_fragment(c_frag[tm][tn], 0.0f);
    }

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t idx = tid + i * 256u;
            const uint32_t r = idx >> 4u;
            const uint32_t c = (idx & 15u) << 2u;
            const uint32_t gm = bm + r;
            if (gm < M) {
                const float inv = sm_xinv[r];
                float4 v = __ldg((const float4 *)(X + (size_t)gm * K + k0 + c));
                *(uint32_t *)&smX[r][c + 0u] = fd_f32x2_to_f16x2(v.x * inv, v.y * inv);
                *(uint32_t *)&smX[r][c + 2u] = fd_f32x2_to_f16x2(v.z * inv, v.w * inv);
            } else {
                *(uint2 *)&smX[r][c] = make_uint2(0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t it = 0u; it < TILES_N; ++it) {
            const uint32_t n = it * 64u + (tid >> 2u);
            const uint32_t s = tid & 3u;
            const uint32_t gn = bn + n;
            __half2 *dst = (__half2 *)&smW[n][s * 16u];
            if (gn < N) {
                const float ts = (gn < e0) ? s0 : ((gn < e1) ? s1 : s2);
                const uint2 q2 = __ldg((const uint2 *)(W_codes + (size_t)gn * (K >> 1u) + (k0 >> 1u) + s * 8u));
                const uint8_t sb = __ldg(W_scales + (size_t)gn * (K >> 4u) + (k0 >> 4u) + s);
                const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(sb), __float2half2_rn(ts * 16384.0f));
                __half2 t0[4], t1[4];
                fd_sm70_dequant8_tm(q2.x, sc2, t0);
                fd_sm70_dequant8_tm(q2.y, sc2, t1);
                fd_sm70_linearize8(t0, dst);
                fd_sm70_linearize8(t1, dst + 4);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < BK; ks += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, &smX[wm * 32u + 0u][ks], PW);
            wmma::load_matrix_sync(a1, &smX[wm * 32u + 16u][ks], PW);
            #pragma unroll
            for (uint32_t tn = 0u; tn < TILES_N; ++tn) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(b_frag, &smW[wn * (16u * TILES_N) + tn * 16u][ks], PW);
                wmma::mma_sync(c_frag[0][tn], a0, b_frag, c_frag[0][tn]);
                wmma::mma_sync(c_frag[1][tn], a1, b_frag, c_frag[1][tn]);
            }
        }
        __syncthreads();
    }

    float *smC = (float *)&smW[0][0]; /* >= 9216 B >= 8 * 256 * 4 = 8192 B! */
    #pragma unroll
    for (uint32_t tn = 0u; tn < TILES_N; ++tn) {
        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            wmma::store_matrix_sync(smC + warp * 256u, c_frag[tm][tn], 16, wmma::mem_row_major);
            __syncwarp();
            for (uint32_t e = lane; e < 256u; e += 32u) {
                const uint32_t r = wm * 32u + tm * 16u + (e >> 4u);
                const uint32_t c = wn * (16u * TILES_N) + tn * 16u + (e & 15u);
                const uint32_t gm = bm + r;
                const uint32_t gn = bn + c;
                if (gm < M && gn < N) Out[(size_t)gm * N + gn] = smC[warp * 256u + e] * sm_xsc[r];
            }
            __syncwarp();
        }
    }
}

/* ---- 6.3 Volta sm_70 BF16 WMMA Linear (Router & DFlash2 M>=2) ---- */
template <int BM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_flint_sm70_bf16_wmma(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    using namespace nvcuda;
    constexpr uint32_t BN = 64u, BK = 64u, PW = 72u;
    constexpr uint32_t TILES_M = (BM == 64) ? 2u : 1u;
    const uint32_t bn   = blockIdx.x * BN;
    const uint32_t bm   = blockIdx.y * (uint32_t)BM;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = (BM == 64) ? (warp >> 2u) : 0u;
    const uint32_t wn   = warp & 3u;

    __shared__ __half smW[BN][PW];
    __shared__ __half smX[BM][PW];
    __shared__ float  sm_xsc[BM];
    __shared__ float  sm_xinv[BM];

    {
        const uint32_t k4 = K >> 2u;
        for (uint32_t r = warp; r < (uint32_t)BM; r += (uint32_t)WARPS) {
            const uint32_t gm = bm + r;
            float lm = 0.0f;
            if (gm < M) {
                for (uint32_t c = lane; c < k4; c += 32u) {
                    float4 v = __ldg((const float4 *)(X + (size_t)gm * K + c * 4u));
                    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            }
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[r] = sc;
                sm_xinv[r] = 1.0f / sc;
            }
        }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[TILES_M];
    #pragma unroll
    for (uint32_t t = 0u; t < TILES_M; ++t) wmma::fill_fragment(c_frag[t], 0.0f);

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        for (uint32_t idx = tid; idx < (uint32_t)(BM * (BK / 4)); idx += (uint32_t)(WARPS * 32)) {
            const uint32_t r = idx >> 4u;
            const uint32_t c = (idx & 15u) << 2u;
            const uint32_t gm = bm + r;
            if (gm < M) {
                const float inv = sm_xinv[r];
                float4 v = __ldg((const float4 *)(X + (size_t)gm * K + k0 + c));
                *(uint32_t *)&smX[r][c + 0u] = fd_f32x2_to_f16x2(v.x * inv, v.y * inv);
                *(uint32_t *)&smX[r][c + 2u] = fd_f32x2_to_f16x2(v.z * inv, v.w * inv);
            } else {
                *(uint2 *)&smX[r][c] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < (uint32_t)(BN * (BK / 4)); idx += (uint32_t)(WARPS * 32)) {
            const uint32_t n = idx >> 4u;
            const uint32_t c = (idx & 15u) << 2u;
            const uint32_t gn = bn + n;
            if (gn < N) {
                uint2 pk = __ldg((const uint2 *)(W + (size_t)gn * K + k0 + c));
                *(uint32_t *)&smW[n][c + 0u] = fd_f32x2_to_f16x2(fd_bf16_to_f32(pk.x & 0xFFFFu), fd_bf16_to_f32(pk.x >> 16u));
                *(uint32_t *)&smW[n][c + 2u] = fd_f32x2_to_f16x2(fd_bf16_to_f32(pk.y & 0xFFFFu), fd_bf16_to_f32(pk.y >> 16u));
            } else {
                *(uint2 *)&smW[n][c] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < BK; ks += 16u) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, &smW[wn * 16u][ks], PW);
            #pragma unroll
            for (uint32_t t = 0u; t < TILES_M; ++t) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, &smX[wm * 32u + t * 16u][ks], PW);
                wmma::mma_sync(c_frag[t], a_frag, b_frag, c_frag[t]);
            }
        }
        __syncthreads();
    }

    float *smC = (float *)&smW[0][0];
    #pragma unroll
    for (uint32_t t = 0u; t < TILES_M; ++t) {
        wmma::store_matrix_sync(smC + warp * 256u, c_frag[t], 16, wmma::mem_row_major);
        __syncwarp();
        for (uint32_t e = lane; e < 256u; e += 32u) {
            const uint32_t r = wm * 32u + t * 16u + (e >> 4u);
            const uint32_t gm = bm + r;
            const uint32_t gn = bn + wn * 16u + (e & 15u);
            if (gm < M && gn < N) Out[(size_t)gm * N + gn] = smC[warp * 256u + e] * sm_xsc[r];
        }
        __syncwarp();
    }
}

/* ---- 6.3b Volta sm_70 Multi-M BF16 GEMV (M=2..16, full SM saturation on N=256 router!) ---- */
template <int M_MAX, int KC>
__global__ void __launch_bounds__(128) k_flint_sm70_bf16_gemv_m(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    __shared__ float smX[M_MAX][KC];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const uint32_t sn   = (n < N) ? n : (N - 1u);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    const uint16_t *wrow = W + (size_t)sn * K;
    for (uint32_t k0 = 0u; k0 < K; k0 += (uint32_t)KC) {
        const uint32_t klen = (K - k0 < (uint32_t)KC) ? (K - k0) : (uint32_t)KC;
        const uint32_t klen4 = klen >> 2u;
        for (uint32_t idx = tid; idx < M * klen4; idx += 128u) {
            const uint32_t m = idx / klen4;
            const uint32_t c4 = (idx % klen4) << 2u;
            *(float4 *)&smX[m][c4] = __ldg((const float4 *)(X + (size_t)m * K + k0 + c4));
        }
        __syncthreads();
        for (uint32_t c4 = lane * 4u; c4 < klen; c4 += 128u) {
            uint2 pk = __ldg((const uint2 *)(wrow + k0 + c4));
            const float w0 = fd_bf16_to_f32(pk.x & 0xFFFFu);
            const float w1 = fd_bf16_to_f32(pk.x >> 16u);
            const float w2 = fd_bf16_to_f32(pk.y & 0xFFFFu);
            const float w3 = fd_bf16_to_f32(pk.y >> 16u);
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if ((uint32_t)m < M) {
                    float4 xv = *(const float4 *)&smX[m][c4];
                    acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if ((uint32_t)m < M) {
            float v = fd_warp_sum(acc[m]);
            if (lane == 0u && n < N) Out[(size_t)m * N + n] = v;
        }
    }
}

/* ---- 6.4 Volta sm_70 E2M3 Prefill WMMA ---- */
__global__ void __launch_bounds__(256) k_flint_sm70_e2m3_wmma_m64(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    using namespace nvcuda;
    constexpr uint32_t BM = 64u, BN = 64u, BK = 64u, PW = 72u;
    const uint32_t bn   = blockIdx.x * BN;
    const uint32_t bm   = blockIdx.y * BM;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2u;
    const uint32_t wn   = warp & 3u;

    __shared__ __half smW[BN][PW];
    __shared__ __half smX[BM][PW];
    __shared__ float  sm_xsc[BM];
    __shared__ float  sm_xinv[BM];

    {
        const uint32_t k4 = K >> 2u;
        for (uint32_t r = warp; r < BM; r += 8u) {
            const uint32_t gm = bm + r;
            float lm = 0.0f;
            if (gm < M) {
                for (uint32_t c = lane; c < k4; c += 32u) {
                    float4 v = __ldg((const float4 *)(X + (size_t)gm * K + c * 4u));
                    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            }
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[r] = sc;
                sm_xinv[r] = 1.0f / sc;
            }
        }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
    wmma::fill_fragment(c_frag[0], 0.0f);
    wmma::fill_fragment(c_frag[1], 0.0f);

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t idx = tid + i * 256u;
            const uint32_t r = idx >> 4u;
            const uint32_t c = (idx & 15u) << 2u;
            const uint32_t gm = bm + r;
            if (gm < M) {
                const float inv = sm_xinv[r];
                float4 v = __ldg((const float4 *)(X + (size_t)gm * K + k0 + c));
                *(uint32_t *)&smX[r][c + 0u] = fd_f32x2_to_f16x2(v.x * inv, v.y * inv);
                *(uint32_t *)&smX[r][c + 2u] = fd_f32x2_to_f16x2(v.z * inv, v.w * inv);
            } else {
                *(uint2 *)&smX[r][c] = make_uint2(0u, 0u);
            }
        }
        /* 64 rows * 16 4-elem groups = 1024 -> 4 per thread */
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            const uint32_t n = idx >> 4u;
            const uint32_t g4 = idx & 15u;
            const uint32_t gn = bn + n;
            const uint32_t c = g4 * 4u;
            if (gn < N) {
                const float sc = fd_ue8m0_pow2((int32_t)__ldg(W_scales + (size_t)gn * (K >> 5u) + ((k0 + c) >> 5u)) - 127);
                const uint8_t *p = W_codes + (size_t)gn * ((K >> 2u) * 3u) + ((k0 + c) >> 2u) * 3u;
                uint32_t b24 = (uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u);
                *(uint32_t *)&smW[n][c + 0u] = fd_f32x2_to_f16x2(fd_e2m3_to_f32(b24 & 63u) * sc, fd_e2m3_to_f32((b24 >> 6u) & 63u) * sc);
                *(uint32_t *)&smW[n][c + 2u] = fd_f32x2_to_f16x2(fd_e2m3_to_f32((b24 >> 12u) & 63u) * sc, fd_e2m3_to_f32((b24 >> 18u) & 63u) * sc);
            } else {
                *(uint2 *)&smW[n][c] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < BK; ks += 16u) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, &smW[wn * 16u][ks], PW);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, &smX[wm * 32u + 0u][ks], PW);
            wmma::load_matrix_sync(a1, &smX[wm * 32u + 16u][ks], PW);
            wmma::mma_sync(c_frag[0], a0, b_frag, c_frag[0]);
            wmma::mma_sync(c_frag[1], a1, b_frag, c_frag[1]);
        }
        __syncthreads();
    }

    float *smC = (float *)&smW[0][0];
    #pragma unroll
    for (uint32_t t = 0u; t < 2u; ++t) {
        wmma::store_matrix_sync(smC + warp * 256u, c_frag[t], 16, wmma::mem_row_major);
        __syncwarp();
        for (uint32_t e = lane; e < 256u; e += 32u) {
            const uint32_t r = wm * 32u + t * 16u + (e >> 4u);
            const uint32_t gm = bm + r;
            const uint32_t gn = bn + wn * 16u + (e & 15u);
            if (gm < M && gn < N) Out[(size_t)gm * N + gn] = smC[warp * 256u + e] * sm_xsc[r];
        }
        __syncwarp();
    }
}

/* ---- 6.5 Volta sm_70 MoE NVFP4 M=1 SIMT (EP-in-TP2 Ready!) ---- */
__global__ void __launch_bounds__(128) k_flint_sm70_moe_nvfp4_gu_m1(
    const float   *__restrict__ X,
    const int32_t *__restrict__ pick,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K,
    uint32_t exp_base, uint32_t exp_count) {
    const uint32_t slot = blockIdx.y;
    const uint32_t e_glob = (uint32_t)pick[slot];
    if (e_glob < exp_base || e_glob >= exp_base + exp_count) return;
    const uint32_t e = e_glob - exp_base;

    __shared__ __half2 xs[1024]; /* K = 2048 -> 1024 half2s = 4 KB */
    __shared__ float sm_wmax[4];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x * 4u + warp;
    const uint32_t sn   = (n < N) ? n : (N - 1u);

    const uint32_t n8 = K >> 3u; /* 256 when K=2048 */
    float lm = 0.0f;
    float4 r0[2], r1[2];
    if (n8 <= 256u) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t j4 = tid + it * 128u;
            if (j4 < n8) {
                const float *xp = X + j4 * 8u;
                r0[it] = __ldg((const float4 *)xp);
                r1[it] = __ldg((const float4 *)(xp + 4u));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(r0[it].x), fabsf(r0[it].y)), fmaxf(fabsf(r0[it].z), fabsf(r0[it].w))));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(r1[it].x), fabsf(r1[it].y)), fmaxf(fabsf(r1[it].z), fabsf(r1[it].w))));
            }
        }
    } else {
        for (uint32_t j4 = tid; j4 < n8; j4 += 128u) {
            const float *xp = X + j4 * 8u;
            float4 v0 = __ldg((const float4 *)xp), v1 = __ldg((const float4 *)(xp + 4u));
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
    }
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
    if (lane == 0u) sm_wmax[warp] = lm;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3]));
    const float x_sc = fd_sm70_row_scale_pow2(amax);
    const float x_inv = 1.0f / x_sc;

    if (n8 <= 256u) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t j4 = tid + it * 128u;
            if (j4 < n8) fd_sm70_stage_f32_pairs(xs, (int)(j4 * 4u), r0[it], r1[it], x_inv);
        }
    } else {
        for (uint32_t j4 = tid; j4 < n8; j4 += 128u) {
            const float *xp = X + j4 * 8u;
            fd_sm70_stage_f32_pairs(xs, (int)(j4 * 4u), __ldg((const float4 *)xp), __ldg((const float4 *)(xp + 4u)), x_inv);
        }
    }
    __syncthreads();

    const uint32_t nb16 = K >> 4u;
    const size_t row_w_off = ((size_t)e * N + sn) * (K >> 1u);
    const size_t row_s_off = ((size_t)e * N + sn) * nb16;
    const uint2   *wg_row = (const uint2 *)(Wg_codes + row_w_off);
    const uint8_t *sg_row = Wg_scales + row_s_off;
    const uint2   *wu_row = (const uint2 *)(Wu_codes + row_w_off);
    const uint8_t *su_row = Wu_scales + row_s_off;

    const __half2 gmg = __float2half2_rn(__ldg(&Wg_aux[e]) * 16384.0f);
    const __half2 gmu = __float2half2_rn(__ldg(&Wu_aux[e]) * 16384.0f);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t s = lane; s < nb16; s += 32u) {
        const uint2 qg = __ldg(&wg_row[s]);
        const __half2 scg = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(&sg_row[s])), gmg);
        const uint2 qu = __ldg(&wu_row[s]);
        const __half2 scu = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(&su_row[s])), gmu);

        __half2 hg = __float2half2_rn(0.0f), hu = __float2half2_rn(0.0f);
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            __half2 wg4[4], wu4[4];
            fd_sm70_dequant8_tm(w == 0 ? qg.x : qg.y, scg, wg4);
            fd_sm70_dequant8_tm(w == 0 ? qu.x : qu.y, scu, wu4);
            #pragma unroll
            for (int pi = 0; pi < 4; ++pi) {
                const __half2 xv = xs[fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)))];
                hg = __hfma2(wg4[pi], xv, hg);
                hu = __hfma2(wu4[pi], xv, hu);
            }
        }
        float2 fg = __half22float2(hg), fu = __half22float2(hu);
        acc_g += fg.x + fg.y;
        acc_u += fu.x + fu.y;
    }

    float g = fd_warp_sum(acc_g) * x_sc;
    float u = fd_warp_sum(acc_u) * x_sc;
    if (lane == 0u && n < N) {
        EA[(size_t)slot * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
    }
}

__global__ void __launch_bounds__(256) k_flint_sm70_moe_nvfp4_down_m1(
    const float   *__restrict__ EA,
    const int32_t *__restrict__ pick,
    const uint8_t *__restrict__ Wd_codes,
    const uint8_t *__restrict__ Wd_scales,
    const float   *__restrict__ Wd_aux,
    float         *__restrict__ EY,
    uint32_t N, uint32_t K,
    uint32_t exp_base, uint32_t exp_count) {
    const uint32_t slot = blockIdx.y;
    const uint32_t e_glob = (uint32_t)pick[slot];
    if (e_glob < exp_base || e_glob >= exp_base + exp_count) return;
    const uint32_t e = e_glob - exp_base;

    __shared__ __half2 xs[256]; /* K = 512 -> 256 half2s = 1 KB */
    __shared__ float sm_wmax[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n0   = blockIdx.x * 16u + warp * 2u; /* 2 rows/warp = 16 rows/CTA -> halves staging! */

    const uint32_t n8 = K >> 3u; /* 64 */
    float lm = 0.0f;
    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < n8) {
        const float *xp = EA + (size_t)slot * K + tid * 8u;
        r0 = __ldg((const float4 *)xp);
        r1 = __ldg((const float4 *)(xp + 4u));
        lm = fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w)));
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w))));
    }
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
    if (lane == 0u) sm_wmax[warp] = lm;
    __syncthreads();
    const float amax = fmaxf(
        fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3])),
        fmaxf(fmaxf(sm_wmax[4], sm_wmax[5]), fmaxf(sm_wmax[6], sm_wmax[7])));
    const float x_sc = fd_sm70_row_scale_pow2(amax);
    const float x_inv = 1.0f / x_sc;
    if (tid < n8) {
        fd_sm70_stage_f32_pairs(xs, (int)(tid * 4u), r0, r1, x_inv);
    }
    __syncthreads();

    const uint32_t nb16 = K >> 4u; /* 32 */
    const __half2 gmd = __float2half2_rn(__ldg(&Wd_aux[e]) * 16384.0f);

    if (nb16 == 32u) {
        __half2 xv[8];
        #pragma unroll
        for (int pi = 0; pi < 8; ++pi) xv[pi] = xs[fd_sm70_swz((int)(lane * 8u + (uint32_t)pi))];
        #pragma unroll
        for (uint32_t rr = 0u; rr < 2u; ++rr) {
            const uint32_t n = n0 + rr;
            const uint32_t sn = (n < N) ? n : (N - 1u);
            const uint2   *w_row = (const uint2 *)(Wd_codes + ((size_t)e * N + sn) * (K >> 1u));
            const uint8_t *s_row = Wd_scales + ((size_t)e * N + sn) * 32u;
            const uint2 q2 = __ldg(&w_row[lane]);
            const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(&s_row[lane])), gmd);
            __half2 h = __float2half2_rn(0.0f);
            __half2 w4[4];
            fd_sm70_dequant8_tm(q2.x, sc2, w4);
            h = __hfma2(w4[0], xv[0], h); h = __hfma2(w4[1], xv[1], h);
            h = __hfma2(w4[2], xv[2], h); h = __hfma2(w4[3], xv[3], h);
            fd_sm70_dequant8_tm(q2.y, sc2, w4);
            h = __hfma2(w4[0], xv[4], h); h = __hfma2(w4[1], xv[5], h);
            h = __hfma2(w4[2], xv[6], h); h = __hfma2(w4[3], xv[7], h);
            float2 f = __half22float2(h);
            float v = fd_warp_sum(f.x + f.y) * x_sc;
            if (lane == 0u && n < N) EY[(size_t)slot * N + n] = v;
        }
    } else {
        #pragma unroll
        for (uint32_t rr = 0u; rr < 2u; ++rr) {
            const uint32_t n = n0 + rr;
            const uint32_t sn = (n < N) ? n : (N - 1u);
            const uint2   *w_row = (const uint2 *)(Wd_codes + ((size_t)e * N + sn) * (K >> 1u));
            const uint8_t *s_row = Wd_scales + ((size_t)e * N + sn) * nb16;
            float acc = 0.0f;
            for (uint32_t s = lane; s < nb16; s += 32u) {
                const uint2 q2 = __ldg(&w_row[s]);
                const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(&s_row[s])), gmd);
                __half2 h = __float2half2_rn(0.0f);
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    __half2 w4[4];
                    fd_sm70_dequant8_tm(w == 0 ? q2.x : q2.y, sc2, w4);
                    #pragma unroll
                    for (int pi = 0; pi < 4; ++pi) {
                        h = __hfma2(w4[pi], xs[fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)))], h);
                    }
                }
                float2 f = __half22float2(h);
                acc += f.x + f.y;
            }
            float v = fd_warp_sum(acc) * x_sc;
            if (lane == 0u && n < N) EY[(size_t)slot * N + n] = v;
        }
    }
}

/* ---- 6.6 EP-in-TP2 MoE Tile Builders ---- */
__global__ void __launch_bounds__(256) k_flint_moe_build_tiles_fast_ep(
    const int32_t *__restrict__ pick,
    int32_t       *__restrict__ offsets,
    int32_t       *__restrict__ order,
    int32_t       *__restrict__ tile_exp,
    int32_t       *__restrict__ tile_start,
    int32_t       *__restrict__ tile_len,
    int32_t       *__restrict__ num_tiles,
    uint32_t slots, uint32_t exp_base, uint32_t exp_count) {
    __shared__ int32_t sm_pick[96];
    __shared__ int32_t sm_warp_cnt[8];
    __shared__ int32_t sm_warp_act[8];
    const uint32_t t    = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;

    if (t < slots) sm_pick[t] = pick[t];
    __syncthreads();

    int32_t cnt = 0;
    uint8_t my_pos[16];
    if (t < exp_count) {
        const int32_t target = (int32_t)(exp_base + t);
        for (uint32_t i = 0u; i < slots; ++i) {
            if (sm_pick[i] == target) {
                if (cnt < 16) my_pos[cnt] = (uint8_t)i;
                ++cnt;
            }
        }
    }
    int32_t act = (cnt > 0) ? 1 : 0;

    int32_t c_scan = cnt, a_scan = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t nc = __shfl_up_sync(0xFFFFFFFFu, c_scan, off);
        int32_t na = __shfl_up_sync(0xFFFFFFFFu, a_scan, off);
        if ((int)lane >= off) { c_scan += nc; a_scan += na; }
    }
    if (lane == 31u) { sm_warp_cnt[warp] = c_scan; sm_warp_act[warp] = a_scan; }
    __syncthreads();

    if (warp == 0u && lane < 8u) {
        int32_t wc = sm_warp_cnt[lane], wa = sm_warp_act[lane];
        int32_t wc_in = wc, wa_in = wa;
        for (int off = 1; off < 8; off <<= 1) {
            int32_t pc = __shfl_up_sync(0xFFu, wc, off);
            int32_t pa = __shfl_up_sync(0xFFu, wa, off);
            if ((int)lane >= off) { wc += pc; wa += pa; }
        }
        sm_warp_cnt[lane] = wc - wc_in;
        sm_warp_act[lane] = wa - wa_in;
        if (lane == 7u) {
            offsets[exp_count] = wc;
            num_tiles[0] = wa;
        }
    }
    __syncthreads();

    if (t < exp_count) {
        int32_t start = sm_warp_cnt[warp] + (c_scan - cnt);
        int32_t tidx  = sm_warp_act[warp] + (a_scan - act);
        offsets[t] = start;
        if (cnt > 0) {
            tile_exp[tidx]   = (int32_t)t; /* local expert id [0..exp_count) */
            tile_start[tidx] = start;
            tile_len[tidx]   = cnt;
            for (int j = 0; j < cnt; ++j) order[start + j] = (int32_t)my_pos[j];
        }
    }
}

__global__ void k_flint_moe_build_tiles_ep(
    const int32_t *__restrict__ pick,
    int32_t       *__restrict__ offsets,
    int32_t       *__restrict__ order,
    int32_t       *__restrict__ tile_exp,
    int32_t       *__restrict__ tile_start,
    int32_t       *__restrict__ tile_len,
    int32_t       *__restrict__ num_tiles,
    uint32_t slots, uint32_t exp_base, uint32_t exp_count, int32_t tile_bm) {
    __shared__ int32_t counts[256];
    __shared__ int32_t starts[256];
    const uint32_t t = threadIdx.x;
    if (t < exp_count) counts[t] = 0;
    __syncthreads();
    for (uint32_t i = t; i < slots; i += blockDim.x) {
        int32_t e = pick[i] - (int32_t)exp_base;
        if ((uint32_t)e < exp_count) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (t == 0u) {
        int32_t sum = 0, nt = 0;
        for (uint32_t e = 0u; e < exp_count; ++e) {
            starts[e] = sum;
            offsets[e] = sum;
            int32_t cnt = counts[e];
            for (int32_t off = 0; off < cnt; off += tile_bm) {
                int32_t len = (cnt - off < tile_bm) ? (cnt - off) : tile_bm;
                tile_exp[nt] = (int32_t)e;
                tile_start[nt] = sum + off;
                tile_len[nt] = len;
                ++nt;
            }
            sum += cnt;
        }
        offsets[exp_count] = sum;
        num_tiles[0] = nt;
    }
    __syncthreads();
    for (uint32_t i = t; i < slots; i += blockDim.x) {
        int32_t e = pick[i] - (int32_t)exp_base;
        if ((uint32_t)e < exp_count) {
            int32_t pos = atomicAdd(&starts[e], 1);
            order[pos] = (int32_t)i;
        }
    }
}

/* ---- 6.6b-R2 Pre-Stage Helper + Zero-SMEM, Zero-Barrier Grouped MoE NVFP4 SIMT ---- */
__global__ void __launch_bounds__(256) k_flint_sm70_f32_to_h2_tm(
    const float *__restrict__ X,
    __half2     *__restrict__ out_h2,
    float       *__restrict__ out_sc,
    uint32_t rows, uint32_t K) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n8   = K >> 3u;
    __shared__ float sm_wmax[8];

    float4 v0 = make_float4(0,0,0,0), v1 = make_float4(0,0,0,0);
    float lm = 0.0f;
    if (n8 <= 256u) {
        if (tid < n8) {
            const float *xp = X + (size_t)r * K + tid * 8u;
            v0 = __ldg((const float4 *)xp);
            v1 = __ldg((const float4 *)(xp + 4u));
            lm = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
    } else {
        for (uint32_t j = tid; j < n8; j += 256u) {
            const float *xp = X + (size_t)r * K + j * 8u;
            float4 a0 = __ldg((const float4 *)xp), a1 = __ldg((const float4 *)(xp + 4u));
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
        }
    }
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
    if (lane == 0u) sm_wmax[warp] = lm;
    __syncthreads();
    const float amax = fmaxf(
        fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3])),
        fmaxf(fmaxf(sm_wmax[4], sm_wmax[5]), fmaxf(sm_wmax[6], sm_wmax[7])));
    const float sc = fd_sm70_row_scale_pow2(amax);
    const float inv = 1.0f / sc;
    if (tid == 0u) out_sc[r] = sc;

    uint4 *dst4 = reinterpret_cast<uint4 *>(out_h2 + (size_t)r * (K >> 1u));
    if (n8 <= 256u) {
        if (tid < n8) {
            __half2 p[4];
            p[0] = __floats2half2_rn(v0.x * inv, v1.x * inv);
            p[1] = __floats2half2_rn(v0.y * inv, v1.y * inv);
            p[2] = __floats2half2_rn(v0.z * inv, v1.z * inv);
            p[3] = __floats2half2_rn(v0.w * inv, v1.w * inv);
            dst4[tid] = *reinterpret_cast<const uint4 *>(p);
        }
    } else {
        for (uint32_t j = tid; j < n8; j += 256u) {
            const float *xp = X + (size_t)r * K + j * 8u;
            float4 a0 = __ldg((const float4 *)xp), a1 = __ldg((const float4 *)(xp + 4u));
            __half2 p[4];
            p[0] = __floats2half2_rn(a0.x * inv, a1.x * inv);
            p[1] = __floats2half2_rn(a0.y * inv, a1.y * inv);
            p[2] = __floats2half2_rn(a0.z * inv, a1.z * inv);
            p[3] = __floats2half2_rn(a0.w * inv, a1.w * inv);
            dst4[j] = *reinterpret_cast<const uint4 *>(p);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_flint_sm70_moe_nvfp4_grouped_gu_fast(
    const __half2 *__restrict__ X_h2,
    const float   *__restrict__ X_sc,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk) {
    const uint32_t tile_idx = blockIdx.y;
    if ((int32_t)tile_idx >= num_tiles[0]) return;

    const uint32_t e     = (uint32_t)tile_exp[tile_idx];
    const uint32_t start = (uint32_t)tile_start[tile_idx];
    const uint32_t len   = (uint32_t)tile_len[tile_idx];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = blockIdx.x * 32u + warp * 4u; /* 4 rows/warp = 32 rows/CTA, 0 SMEM, 0 barriers! */

    const uint32_t nb16 = K >> 4u;
    const uint32_t kh2  = K >> 1u;
    const size_t e_w_base = (size_t)e * N * (K >> 1u);
    const size_t e_s_base = (size_t)e * N * nb16;
    const float g_aux128  = __ldg(&Wg_aux[e]) * 128.0f;
    const float u_aux128  = __ldg(&Wu_aux[e]) * 128.0f;

    for (uint32_t r0 = 0u; r0 < len; r0 += 4u) {
        const uint32_t chunk = (len - r0 < 4u) ? (len - r0) : 4u;
        if (chunk == 1u) {
            const uint32_t tok = (uint32_t)(order[start + r0] / (int32_t)topk);
            const uint4 *xh = reinterpret_cast<const uint4 *>(X_h2 + (size_t)tok * kh2);
            const float xsc = __ldg(&X_sc[tok]);
            const float g_sc = g_aux128 * xsc;
            const float u_sc = u_aux128 * xsc;
            #pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t n = n0 + rr;
                if (n >= N) break;
                const size_t w_off = e_w_base + (size_t)n * (K >> 1u);
                const size_t s_off = e_s_base + (size_t)n * nb16;
                const uint2   *wg_row = (const uint2 *)(Wg_codes + w_off);
                const uint8_t *sg_row = Wg_scales + s_off;
                const uint2   *wu_row = (const uint2 *)(Wu_codes + w_off);
                const uint8_t *su_row = Wu_scales + s_off;
                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint32_t s = lane; s < nb16; s += 32u) {
                    const uint2 qg = __ldcs(&wg_row[s]);
                    const __half2 scg = fd_sm70_e4m3_to_h2_2p7(__ldcs(&sg_row[s]));
                    const uint2 qu = __ldcs(&wu_row[s]);
                    const __half2 scu = fd_sm70_e4m3_to_h2_2p7(__ldcs(&su_row[s]));
                    const uint4 xv0 = __ldg(&xh[s * 2u + 0u]);
                    const uint4 xv1 = __ldg(&xh[s * 2u + 1u]);
                    const __half2 *x0 = reinterpret_cast<const __half2 *>(&xv0);
                    const __half2 *x1 = reinterpret_cast<const __half2 *>(&xv1);
                    __half2 wg4[4], wu4[4];
                    __half2 hg = __float2half2_rn(0.0f), hu = __float2half2_rn(0.0f);
                    fd_sm70_dequant8_tm(qg.x, scg, wg4);
                    fd_sm70_dequant8_tm(qu.x, scu, wu4);
                    #pragma unroll
                    for (int pi = 0; pi < 4; ++pi) { hg = __hfma2(wg4[pi], x0[pi], hg); hu = __hfma2(wu4[pi], x0[pi], hu); }
                    fd_sm70_dequant8_tm(qg.y, scg, wg4);
                    fd_sm70_dequant8_tm(qu.y, scu, wu4);
                    #pragma unroll
                    for (int pi = 0; pi < 4; ++pi) { hg = __hfma2(wg4[pi], x1[pi], hg); hu = __hfma2(wu4[pi], x1[pi], hu); }
                    float2 fg = __half22float2(hg), fu = __half22float2(hu);
                    acc_g += fg.x + fg.y;
                    acc_u += fu.x + fu.y;
                }
                float g = fd_warp_sum(acc_g) * g_sc;
                float u = fd_warp_sum(acc_u) * u_sc;
                if (lane == 0u) EA[(size_t)(start + r0) * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
            }
        } else if (chunk == 2u) {
            const uint32_t tok0 = (uint32_t)(order[start + r0 + 0u] / (int32_t)topk);
            const uint32_t tok1 = (uint32_t)(order[start + r0 + 1u] / (int32_t)topk);
            const uint4 *xh0 = reinterpret_cast<const uint4 *>(X_h2 + (size_t)tok0 * kh2);
            const uint4 *xh1 = reinterpret_cast<const uint4 *>(X_h2 + (size_t)tok1 * kh2);
            const float xsc0 = __ldg(&X_sc[tok0]), xsc1 = __ldg(&X_sc[tok1]);
            #pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t n = n0 + rr;
                if (n >= N) break;
                const size_t w_off = e_w_base + (size_t)n * (K >> 1u);
                const size_t s_off = e_s_base + (size_t)n * nb16;
                const uint2   *wg_row = (const uint2 *)(Wg_codes + w_off);
                const uint8_t *sg_row = Wg_scales + s_off;
                const uint2   *wu_row = (const uint2 *)(Wu_codes + w_off);
                const uint8_t *su_row = Wu_scales + s_off;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                for (uint32_t s = lane; s < nb16; s += 32u) {
                    const uint2 qg = __ldcs(&wg_row[s]);
                    const __half2 scg = fd_sm70_e4m3_to_h2_2p7(__ldcs(&sg_row[s]));
                    const uint2 qu = __ldcs(&wu_row[s]);
                    const __half2 scu = fd_sm70_e4m3_to_h2_2p7(__ldcs(&su_row[s]));
                    __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
                    __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        __half2 wg4[4], wu4[4];
                        fd_sm70_dequant8_tm(w == 0 ? qg.x : qg.y, scg, wg4);
                        fd_sm70_dequant8_tm(w == 0 ? qu.x : qu.y, scu, wu4);
                        const uint4 xv0 = __ldg(&xh0[s * 2u + w]);
                        const uint4 xv1 = __ldg(&xh1[s * 2u + w]);
                        const __half2 *x0 = reinterpret_cast<const __half2 *>(&xv0);
                        const __half2 *x1 = reinterpret_cast<const __half2 *>(&xv1);
                        #pragma unroll
                        for (int pi = 0; pi < 4; ++pi) {
                            hg0 = __hfma2(wg4[pi], x0[pi], hg0); hu0 = __hfma2(wu4[pi], x0[pi], hu0);
                            hg1 = __hfma2(wg4[pi], x1[pi], hg1); hu1 = __hfma2(wu4[pi], x1[pi], hu1);
                        }
                    }
                    float2 fg0 = __half22float2(hg0), fu0 = __half22float2(hu0);
                    float2 fg1 = __half22float2(hg1), fu1 = __half22float2(hu1);
                    ag0 += fg0.x + fg0.y; au0 += fu0.x + fu0.y;
                    ag1 += fg1.x + fg1.y; au1 += fu1.x + fu1.y;
                }
                float g0 = fd_warp_sum(ag0) * (g_aux128 * xsc0), u0 = fd_warp_sum(au0) * (u_aux128 * xsc0);
                float g1 = fd_warp_sum(ag1) * (g_aux128 * xsc1), u1 = fd_warp_sum(au1) * (u_aux128 * xsc1);
                if (lane == 0u) {
                    EA[(size_t)(start + r0 + 0u) * N + n] = fd_round_bf16((g0 * fd_sigmoid(g0)) * u0);
                    EA[(size_t)(start + r0 + 1u) * N + n] = fd_round_bf16((g1 * fd_sigmoid(g1)) * u1);
                }
            }
        } else {
            uint32_t toks[4];
            float xscs[4];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                toks[r] = (r < chunk) ? (uint32_t)(order[start + r0 + r] / (int32_t)topk) : 0u;
                xscs[r] = (r < chunk) ? __ldg(&X_sc[toks[r]]) : 0.0f;
            }
            #pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t n = n0 + rr;
                if (n >= N) break;
                const size_t w_off = e_w_base + (size_t)n * (K >> 1u);
                const size_t s_off = e_s_base + (size_t)n * nb16;
                const uint2   *wg_row = (const uint2 *)(Wg_codes + w_off);
                const uint8_t *sg_row = Wg_scales + s_off;
                const uint2   *wu_row = (const uint2 *)(Wu_codes + w_off);
                const uint8_t *su_row = Wu_scales + s_off;
                float acc_g[4] = {0,0,0,0}, acc_u[4] = {0,0,0,0};
                for (uint32_t s = lane; s < nb16; s += 32u) {
                    const uint2 qg = __ldcs(&wg_row[s]);
                    const __half2 scg = fd_sm70_e4m3_to_h2_2p7(__ldcs(&sg_row[s]));
                    const uint2 qu = __ldcs(&wu_row[s]);
                    const __half2 scu = fd_sm70_e4m3_to_h2_2p7(__ldcs(&su_row[s]));
                    __half2 hg[4], hu[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) { hg[r] = __float2half2_rn(0.0f); hu[r] = __float2half2_rn(0.0f); }
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        __half2 wg4[4], wu4[4];
                        fd_sm70_dequant8_tm(w == 0 ? qg.x : qg.y, scg, wg4);
                        fd_sm70_dequant8_tm(w == 0 ? qu.x : qu.y, scu, wu4);
                        #pragma unroll
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            if (r < chunk) {
                                const uint4 xvr = __ldg(reinterpret_cast<const uint4 *>(X_h2 + (size_t)toks[r] * kh2) + s * 2u + w);
                                const __half2 *xr = reinterpret_cast<const __half2 *>(&xvr);
                                #pragma unroll
                                for (int pi = 0; pi < 4; ++pi) {
                                    hg[r] = __hfma2(wg4[pi], xr[pi], hg[r]);
                                    hu[r] = __hfma2(wu4[pi], xr[pi], hu[r]);
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if (r < chunk) {
                            float2 fg = __half22float2(hg[r]), fu = __half22float2(hu[r]);
                            acc_g[r] += fg.x + fg.y; acc_u[r] += fu.x + fu.y;
                        }
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < chunk) {
                        float g = fd_warp_sum(acc_g[r]) * (g_aux128 * xscs[r]);
                        float u = fd_warp_sum(acc_u[r]) * (u_aux128 * xscs[r]);
                        if (lane == 0u) EA[(size_t)(start + r0 + r) * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_flint_sm70_moe_nvfp4_grouped_down_fast(
    const __half2 *__restrict__ EA_h2,
    const float   *__restrict__ EA_sc,
    const uint8_t *__restrict__ Wd_codes,
    const uint8_t *__restrict__ Wd_scales,
    const float   *__restrict__ Wd_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ order,
    float         *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t tile_idx = blockIdx.y;
    if ((int32_t)tile_idx >= num_tiles[0]) return;

    const uint32_t e     = (uint32_t)tile_exp[tile_idx];
    const uint32_t start = (uint32_t)tile_start[tile_idx];
    const uint32_t len   = (uint32_t)tile_len[tile_idx];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = blockIdx.x * 64u + warp * 8u; /* 8 rows/warp = 64 rows/CTA, 0 SMEM, 0 barriers! */

    const uint32_t nb16 = K >> 4u; /* 32 */
    const uint32_t kh2  = K >> 1u; /* 256 */
    const float d_aux128 = __ldg(&Wd_aux[e]) * 128.0f;

    for (uint32_t r0 = 0u; r0 < len; r0 += 4u) {
        const uint32_t chunk = (len - r0 < 4u) ? (len - r0) : 4u;
        if (nb16 == 32u && chunk == 1u) {
            const uint32_t row_idx = start + r0;
            const uint4 *eh = reinterpret_cast<const uint4 *>(EA_h2 + (size_t)row_idx * kh2);
            const uint4 xv0 = __ldg(&eh[lane * 2u + 0u]);
            const uint4 xv1 = __ldg(&eh[lane * 2u + 1u]);
            const __half2 *x0 = reinterpret_cast<const __half2 *>(&xv0);
            const __half2 *x1 = reinterpret_cast<const __half2 *>(&xv1);
            const float sc_out = d_aux128 * __ldg(&EA_sc[row_idx]);
            const size_t ord0 = (size_t)order[row_idx] * N;
            #pragma unroll
            for (uint32_t rr = 0u; rr < 8u; ++rr) {
                const uint32_t n = n0 + rr;
                if (n >= N) break;
                const uint2   *w_row = (const uint2 *)(Wd_codes + ((size_t)e * N + n) * (K >> 1u));
                const uint8_t *s_row = Wd_scales + ((size_t)e * N + n) * 32u;
                const uint2 q2 = __ldcs(&w_row[lane]);
                const __half2 sc2 = fd_sm70_e4m3_to_h2_2p7(__ldcs(&s_row[lane]));
                __half2 h = __float2half2_rn(0.0f), w4[4];
                fd_sm70_dequant8_tm(q2.x, sc2, w4);
                h = __hfma2(w4[0], x0[0], h); h = __hfma2(w4[1], x0[1], h);
                h = __hfma2(w4[2], x0[2], h); h = __hfma2(w4[3], x0[3], h);
                fd_sm70_dequant8_tm(q2.y, sc2, w4);
                h = __hfma2(w4[0], x1[0], h); h = __hfma2(w4[1], x1[1], h);
                h = __hfma2(w4[2], x1[2], h); h = __hfma2(w4[3], x1[3], h);
                float2 f = __half22float2(h);
                float v = fd_warp_sum(f.x + f.y) * sc_out;
                if (lane == 0u) EY[ord0 + n] = v;
            }
        } else if (nb16 == 32u && chunk == 2u) {
            const uint32_t ri0 = start + r0 + 0u, ri1 = start + r0 + 1u;
            const uint4 *eh0 = reinterpret_cast<const uint4 *>(EA_h2 + (size_t)ri0 * kh2);
            const uint4 *eh1 = reinterpret_cast<const uint4 *>(EA_h2 + (size_t)ri1 * kh2);
            const uint4 a0 = __ldg(&eh0[lane * 2u + 0u]), a1 = __ldg(&eh0[lane * 2u + 1u]);
            const uint4 b0 = __ldg(&eh1[lane * 2u + 0u]), b1 = __ldg(&eh1[lane * 2u + 1u]);
            const __half2 *xa0 = reinterpret_cast<const __half2 *>(&a0), *xa1 = reinterpret_cast<const __half2 *>(&a1);
            const __half2 *xb0 = reinterpret_cast<const __half2 *>(&b0), *xb1 = reinterpret_cast<const __half2 *>(&b1);
            const float sc0 = d_aux128 * __ldg(&EA_sc[ri0]), sc1 = d_aux128 * __ldg(&EA_sc[ri1]);
            const size_t ord0 = (size_t)order[ri0] * N, ord1 = (size_t)order[ri1] * N;
            #pragma unroll
            for (uint32_t rr = 0u; rr < 8u; ++rr) {
                const uint32_t n = n0 + rr;
                if (n >= N) break;
                const uint2   *w_row = (const uint2 *)(Wd_codes + ((size_t)e * N + n) * (K >> 1u));
                const uint8_t *s_row = Wd_scales + ((size_t)e * N + n) * 32u;
                const uint2 q2 = __ldcs(&w_row[lane]);
                const __half2 sc2 = fd_sm70_e4m3_to_h2_2p7(__ldcs(&s_row[lane]));
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f), w4[4];
                fd_sm70_dequant8_tm(q2.x, sc2, w4);
                #pragma unroll
                for (int pi = 0; pi < 4; ++pi) { h0 = __hfma2(w4[pi], xa0[pi], h0); h1 = __hfma2(w4[pi], xb0[pi], h1); }
                fd_sm70_dequant8_tm(q2.y, sc2, w4);
                #pragma unroll
                for (int pi = 0; pi < 4; ++pi) { h0 = __hfma2(w4[pi], xa1[pi], h0); h1 = __hfma2(w4[pi], xb1[pi], h1); }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float v0 = fd_warp_sum(f0.x + f0.y) * sc0;
                float v1 = fd_warp_sum(f1.x + f1.y) * sc1;
                if (lane == 0u) { EY[ord0 + n] = v0; EY[ord1 + n] = v1; }
            }
        } else {
            size_t ords[4];
            float scs[4];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                ords[r] = (r < chunk) ? ((size_t)order[start + r0 + r] * N) : 0u;
                scs[r]  = (r < chunk) ? (d_aux128 * __ldg(&EA_sc[start + r0 + r])) : 0.0f;
            }
            #pragma unroll
            for (uint32_t rr = 0u; rr < 8u; ++rr) {
                const uint32_t n = n0 + rr;
                if (n >= N) break;
                const uint2   *w_row = (const uint2 *)(Wd_codes + ((size_t)e * N + n) * (K >> 1u));
                const uint8_t *s_row = Wd_scales + ((size_t)e * N + n) * nb16;
                float acc[4] = {0,0,0,0};
                for (uint32_t s = lane; s < nb16; s += 32u) {
                    const uint2 q2 = __ldcs(&w_row[s]);
                    const __half2 sc2 = fd_sm70_e4m3_to_h2_2p7(__ldcs(&s_row[s]));
                    __half2 h[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) h[r] = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        __half2 w4[4];
                        fd_sm70_dequant8_tm(w == 0 ? q2.x : q2.y, sc2, w4);
                        #pragma unroll
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            if (r < chunk) {
                                const uint4 ev = __ldg(reinterpret_cast<const uint4 *>(EA_h2 + (size_t)(start + r0 + r) * kh2) + s * 2u + w);
                                const __half2 *er = reinterpret_cast<const __half2 *>(&ev);
                                #pragma unroll
                                for (int pi = 0; pi < 4; ++pi) h[r] = __hfma2(w4[pi], er[pi], h[r]);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if (r < chunk) { float2 f = __half22float2(h[r]); acc[r] += f.x + f.y; }
                    }
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r < chunk) {
                        float v = fd_warp_sum(acc[r]) * scs[r];
                        if (lane == 0u) EY[ords[r] + n] = v;
                    }
                }
            }
        }
    }
}

/* ---- 6.6b Volta sm_70 Grouped MoE NVFP4 SIMT (legacy fallback) ---- */
__global__ void __launch_bounds__(256) k_flint_sm70_moe_nvfp4_grouped_gu_simt(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk) {
    const uint32_t tile_idx = blockIdx.y;
    if ((int32_t)tile_idx >= num_tiles[0]) return;

    const uint32_t e     = (uint32_t)tile_exp[tile_idx];
    const uint32_t start = (uint32_t)tile_start[tile_idx];
    const uint32_t len   = (uint32_t)tile_len[tile_idx];

    __shared__ __half2 xs[4 * 1024]; /* up to 4 rows * 2048 elems (1024 half2) = 16 KB */
    __shared__ float sm_xsc[4];
    __shared__ float sm_xinv[4];
    __shared__ int32_t sm_tok[4];
    __shared__ float sm_wmax[8];
    __shared__ float sm_wmax2[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n0   = blockIdx.x * 16u + warp * 2u; /* 2 rows/warp = 16 rows/CTA -> halves X reads! */

    const uint32_t nb16 = K >> 4u;
    const uint32_t n8   = K >> 3u; /* 256 for K=2048 */
    const size_t e_w_base = (size_t)e * N * (K >> 1u);
    const size_t e_s_base = (size_t)e * N * nb16;
    const __half2 gmg = __float2half2_rn(__ldg(&Wg_aux[e]) * 16384.0f);
    const __half2 gmu = __float2half2_rn(__ldg(&Wu_aux[e]) * 16384.0f);

    for (uint32_t r0 = 0u; r0 < len; r0 += 4u) {
        const uint32_t chunk = (len - r0 < 4u) ? (len - r0) : 4u;
        if (chunk == 1u) {
            /* Ultra-fast single-read 2-row/warp path (0 spills!): halves X reads! */
            const uint32_t tok = (uint32_t)(order[start + r0] / (int32_t)topk);
            float4 v0 = make_float4(0,0,0,0), v1 = make_float4(0,0,0,0);
            float lm = 0.0f;
            if (tid < n8) {
                const float *xp = X + (size_t)tok * K + tid * 8u;
                v0 = __ldg((const float4 *)xp);
                v1 = __ldg((const float4 *)(xp + 4u));
                lm = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) sm_wmax[warp] = lm;
            __syncthreads();
            const float amax = fmaxf(
                fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3])),
                fmaxf(fmaxf(sm_wmax[4], sm_wmax[5]), fmaxf(sm_wmax[6], sm_wmax[7])));
            const float x_sc = fd_sm70_row_scale_pow2(amax);
            const float x_inv = 1.0f / x_sc;
            if (tid < n8) fd_sm70_stage_f32_pairs(xs, (int)(tid * 4u), v0, v1, x_inv);
            __syncthreads();

            #pragma unroll
            for (uint32_t rr = 0u; rr < 2u; ++rr) {
                const uint32_t n  = n0 + rr;
                const uint32_t sn = (n < N) ? n : (N - 1u);
                const size_t w_off = e_w_base + (size_t)sn * (K >> 1u);
                const size_t s_off = e_s_base + (size_t)sn * nb16;
                const uint2   *wg_row = (const uint2 *)(Wg_codes + w_off);
                const uint8_t *sg_row = Wg_scales + s_off;
                const uint2   *wu_row = (const uint2 *)(Wu_codes + w_off);
                const uint8_t *su_row = Wu_scales + s_off;
                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint32_t s = lane; s < nb16; s += 32u) {
                    const uint2 qg = __ldcs(&wg_row[s]);
                    const __half2 scg = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&sg_row[s])), gmg);
                    const uint2 qu = __ldcs(&wu_row[s]);
                    const __half2 scu = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&su_row[s])), gmu);
                    __half2 hg = __float2half2_rn(0.0f), hu = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        __half2 wg4[4], wu4[4];
                        fd_sm70_dequant8_tm(w == 0 ? qg.x : qg.y, scg, wg4);
                        fd_sm70_dequant8_tm(w == 0 ? qu.x : qu.y, scu, wu4);
                        #pragma unroll
                        for (int pi = 0; pi < 4; ++pi) {
                            const __half2 xv = xs[fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)))];
                            hg = __hfma2(wg4[pi], xv, hg);
                            hu = __hfma2(wu4[pi], xv, hu);
                        }
                    }
                    float2 fg = __half22float2(hg), fu = __half22float2(hu);
                    acc_g += fg.x + fg.y;
                    acc_u += fu.x + fu.y;
                }
                float g = fd_warp_sum(acc_g) * x_sc;
                float u = fd_warp_sum(acc_u) * x_sc;
                if (lane == 0u && n < N) {
                    EA[(size_t)(start + r0) * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
                }
            }
            if (r0 + 4u < len) __syncthreads();
            continue;
        }
        if (chunk == 2u) {
            /* Single-read 2-row path (next ~12% of tiles): zero second read of X! */
            const uint32_t tok0 = (uint32_t)(order[start + r0 + 0u] / (int32_t)topk);
            const uint32_t tok1 = (uint32_t)(order[start + r0 + 1u] / (int32_t)topk);
            float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
            float4 b0 = make_float4(0,0,0,0), b1 = make_float4(0,0,0,0);
            float lm0 = 0.0f, lm1 = 0.0f;
            if (tid < n8) {
                const float *xp0 = X + (size_t)tok0 * K + tid * 8u;
                const float *xp1 = X + (size_t)tok1 * K + tid * 8u;
                a0 = __ldg((const float4 *)xp0); a1 = __ldg((const float4 *)(xp0 + 4u));
                b0 = __ldg((const float4 *)xp1); b1 = __ldg((const float4 *)(xp1 + 4u));
                lm0 = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w)));
                lm0 = fmaxf(lm0, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
                lm1 = fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w)));
                lm1 = fmaxf(lm1, fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w))));
            }
            lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 16));
            lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 8));
            lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 4));
            lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
            lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
            lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 16));
            lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 8));
            lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 4));
            lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));
            lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
            if (lane == 0u) { sm_wmax[warp] = lm0; sm_wmax2[warp] = lm1; }
            __syncthreads();
            const float sc0 = fd_sm70_row_scale_pow2(fmaxf(
                fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3])),
                fmaxf(fmaxf(sm_wmax[4], sm_wmax[5]), fmaxf(sm_wmax[6], sm_wmax[7]))));
            const float sc1 = fd_sm70_row_scale_pow2(fmaxf(
                fmaxf(fmaxf(sm_wmax2[0], sm_wmax2[1]), fmaxf(sm_wmax2[2], sm_wmax2[3])),
                fmaxf(fmaxf(sm_wmax2[4], sm_wmax2[5]), fmaxf(sm_wmax2[6], sm_wmax2[7]))));
            if (tid < n8) {
                fd_sm70_stage_f32_pairs(xs + 0u,    (int)(tid * 4u), a0, a1, 1.0f / sc0);
                fd_sm70_stage_f32_pairs(xs + 1024u, (int)(tid * 4u), b0, b1, 1.0f / sc1);
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t rr = 0u; rr < 2u; ++rr) {
                const uint32_t n = n0 + rr;
                const uint32_t sn = (n < N) ? n : (N - 1u);
                const size_t w_off = e_w_base + (size_t)sn * (K >> 1u);
                const size_t s_off = e_s_base + (size_t)sn * nb16;
                const uint2   *wg_r = (const uint2 *)(Wg_codes + w_off);
                const uint8_t *sg_r = Wg_scales + s_off;
                const uint2   *wu_r = (const uint2 *)(Wu_codes + w_off);
                const uint8_t *su_r = Wu_scales + s_off;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                for (uint32_t s = lane; s < nb16; s += 32u) {
                    const uint2 qg = __ldcs(&wg_r[s]);
                    const __half2 scg = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&sg_r[s])), gmg);
                    const uint2 qu = __ldcs(&wu_r[s]);
                    const __half2 scu = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&su_r[s])), gmu);
                    __half2 hg0 = __float2half2_rn(0.0f), hu0 = __float2half2_rn(0.0f);
                    __half2 hg1 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        __half2 wg4[4], wu4[4];
                        fd_sm70_dequant8_tm(w == 0 ? qg.x : qg.y, scg, wg4);
                        fd_sm70_dequant8_tm(w == 0 ? qu.x : qu.y, scu, wu4);
                        #pragma unroll
                        for (int pi = 0; pi < 4; ++pi) {
                            const int psw = fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)));
                            const __half2 xv0 = xs[psw];
                            const __half2 xv1 = xs[1024 + psw];
                            hg0 = __hfma2(wg4[pi], xv0, hg0); hu0 = __hfma2(wu4[pi], xv0, hu0);
                            hg1 = __hfma2(wg4[pi], xv1, hg1); hu1 = __hfma2(wu4[pi], xv1, hu1);
                        }
                    }
                    float2 fg0 = __half22float2(hg0), fu0 = __half22float2(hu0);
                    float2 fg1 = __half22float2(hg1), fu1 = __half22float2(hu1);
                    ag0 += fg0.x + fg0.y; au0 += fu0.x + fu0.y;
                    ag1 += fg1.x + fg1.y; au1 += fu1.x + fu1.y;
                }
                float g0 = fd_warp_sum(ag0) * sc0, u0 = fd_warp_sum(au0) * sc0;
                float g1 = fd_warp_sum(ag1) * sc1, u1 = fd_warp_sum(au1) * sc1;
                if (lane == 0u && n < N) {
                    EA[(size_t)(start + r0 + 0u) * N + n] = fd_round_bf16((g0 * fd_sigmoid(g0)) * u0);
                    EA[(size_t)(start + r0 + 1u) * N + n] = fd_round_bf16((g1 * fd_sigmoid(g1)) * u1);
                }
            }
            if (r0 + 4u < len) __syncthreads();
            continue;
        }
        if (tid < chunk) sm_tok[tid] = order[start + r0 + tid] / (int32_t)topk;
        __syncthreads();

        if (warp < chunk) {
            const uint32_t tok = (uint32_t)sm_tok[warp];
            const uint32_t k4 = K >> 2u;
            float lm = 0.0f;
            for (uint32_t c = lane; c < k4; c += 32u) {
                float4 v = __ldg((const float4 *)(X + (size_t)tok * K + c * 4u));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[warp] = sc;
                sm_xinv[warp] = 1.0f / sc;
            }
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < chunk * n8; idx += 256u) {
            const uint32_t r = idx / n8;
            const uint32_t j4 = idx % n8;
            const float *xp = X + (size_t)sm_tok[r] * K + j4 * 8u;
            fd_sm70_stage_f32_pairs(xs + r * 1024u, (int)(j4 * 4u),
                                    __ldg((const float4 *)xp), __ldg((const float4 *)(xp + 4u)),
                                    sm_xinv[r]);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t rr = 0u; rr < 2u; ++rr) {
            const uint32_t n = n0 + rr;
            const uint32_t sn = (n < N) ? n : (N - 1u);
            const size_t w_off = e_w_base + (size_t)sn * (K >> 1u);
            const size_t s_off = e_s_base + (size_t)sn * nb16;
            const uint2   *wg_row = (const uint2 *)(Wg_codes + w_off);
            const uint8_t *sg_row = Wg_scales + s_off;
            const uint2   *wu_row = (const uint2 *)(Wu_codes + w_off);
            const uint8_t *su_row = Wu_scales + s_off;
            float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t s = lane; s < nb16; s += 32u) {
                const uint2 qg = __ldcs(&wg_row[s]);
                const __half2 scg = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&sg_row[s])), gmg);
                const uint2 qu = __ldcs(&wu_row[s]);
                const __half2 scu = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&su_row[s])), gmu);
                __half2 hg[4], hu[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) { hg[r] = __float2half2_rn(0.0f); hu[r] = __float2half2_rn(0.0f); }
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    __half2 wg4[4], wu4[4];
                    fd_sm70_dequant8_tm(w == 0 ? qg.x : qg.y, scg, wg4);
                    fd_sm70_dequant8_tm(w == 0 ? qu.x : qu.y, scu, wu4);
                    #pragma unroll
                    for (int pi = 0; pi < 4; ++pi) {
                        const int psw = fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)));
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if ((uint32_t)r < chunk) {
                                const __half2 xv = xs[r * 1024 + psw];
                                hg[r] = __hfma2(wg4[pi], xv, hg[r]);
                                hu[r] = __hfma2(wu4[pi], xv, hu[r]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if ((uint32_t)r < chunk) {
                        float2 fg = __half22float2(hg[r]), fu = __half22float2(hu[r]);
                        acc_g[r] += fg.x + fg.y;
                        acc_u[r] += fu.x + fu.y;
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if ((uint32_t)r < chunk) {
                    float g = fd_warp_sum(acc_g[r]) * sm_xsc[r];
                    float u = fd_warp_sum(acc_u[r]) * sm_xsc[r];
                    if (lane == 0u && n < N) {
                        EA[(size_t)(start + r0 + (uint32_t)r) * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
                    }
                }
            }
        }
        if (r0 + 4u < len) __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_flint_sm70_moe_nvfp4_grouped_down_simt(
    const float   *__restrict__ EA,
    const uint8_t *__restrict__ Wd_codes,
    const uint8_t *__restrict__ Wd_scales,
    const float   *__restrict__ Wd_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ order,
    float         *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t tile_idx = blockIdx.y;
    if ((int32_t)tile_idx >= num_tiles[0]) return;

    const uint32_t e     = (uint32_t)tile_exp[tile_idx];
    const uint32_t start = (uint32_t)tile_start[tile_idx];
    const uint32_t len   = (uint32_t)tile_len[tile_idx];

    __shared__ __half2 xs[4 * 256]; /* up to 4 rows * 512 elems (256 half2) = 4 KB */
    __shared__ float sm_xsc[4];
    __shared__ float sm_xinv[4];
    __shared__ int32_t sm_ord[4];
    __shared__ float sm_wmax[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n0   = blockIdx.x * 32u + warp * 4u; /* 4 rows/warp = 32 rows/CTA -> halves EA staging! */

    const uint32_t nb16 = K >> 4u; /* 32 */
    const uint32_t n8   = K >> 3u; /* 64 */
    const __half2 gmd = __float2half2_rn(__ldg(&Wd_aux[e]) * 16384.0f);

    for (uint32_t r0 = 0u; r0 < len; r0 += 4u) {
        const uint32_t chunk = (len - r0 < 4u) ? (len - r0) : 4u;
        if (tid < chunk) sm_ord[tid] = order[start + r0 + tid];
        /* Single-read amax + register-hold stage for up to 4 rows * 64 = 256 threads! */
        const uint32_t my_r  = tid >> 6u; /* 0..3 */
        const uint32_t my_j4 = tid & 63u; /* 0..63 */
        float4 v0 = make_float4(0,0,0,0), v1 = make_float4(0,0,0,0);
        float lm = 0.0f;
        if (my_r < chunk && my_j4 < n8) {
            const float *xp = EA + (size_t)(start + r0 + my_r) * K + my_j4 * 8u;
            v0 = __ldg((const float4 *)xp);
            v1 = __ldg((const float4 *)(xp + 4u));
            lm = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
        if (lane == 0u) sm_wmax[warp] = lm;
        __syncthreads();
        if (tid < chunk) {
            float amax = fmaxf(sm_wmax[tid * 2u], sm_wmax[tid * 2u + 1u]);
            float sc = fd_sm70_row_scale_pow2(amax);
            sm_xsc[tid] = sc;
            sm_xinv[tid] = 1.0f / sc;
        }
        __syncthreads();
        if (my_r < chunk && my_j4 < n8) {
            fd_sm70_stage_f32_pairs(xs + my_r * 256u, (int)(my_j4 * 4u), v0, v1, sm_xinv[my_r]);
        }
        __syncthreads();

        if (nb16 == 32u && chunk == 1u) {
            /* Zero-smem-reload fast path for K=512: load 8 half2s into regs ONCE and reuse across all 4 rows! */
            __half2 xv[8];
            #pragma unroll
            for (int pi = 0; pi < 8; ++pi) xv[pi] = xs[fd_sm70_swz((int)(lane * 8u + (uint32_t)pi))];
            const float xsc0 = sm_xsc[0];
            const size_t ord0 = (size_t)sm_ord[0] * N;
            #pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t n  = n0 + rr;
                const uint32_t sn = (n < N) ? n : (N - 1u);
                const uint2   *w_row = (const uint2 *)(Wd_codes + ((size_t)e * N + sn) * (K >> 1u));
                const uint8_t *s_row = Wd_scales + ((size_t)e * N + sn) * 32u;
                const uint2 q2 = __ldcs(&w_row[lane]);
                const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&s_row[lane])), gmd);
                __half2 h = __float2half2_rn(0.0f);
                __half2 w4[4];
                fd_sm70_dequant8_tm(q2.x, sc2, w4);
                h = __hfma2(w4[0], xv[0], h); h = __hfma2(w4[1], xv[1], h);
                h = __hfma2(w4[2], xv[2], h); h = __hfma2(w4[3], xv[3], h);
                fd_sm70_dequant8_tm(q2.y, sc2, w4);
                h = __hfma2(w4[0], xv[4], h); h = __hfma2(w4[1], xv[5], h);
                h = __hfma2(w4[2], xv[6], h); h = __hfma2(w4[3], xv[7], h);
                float2 f = __half22float2(h);
                float v = fd_warp_sum(f.x + f.y) * xsc0;
                if (lane == 0u && n < N) EY[ord0 + n] = v;
            }
        } else if (nb16 == 32u && chunk == 2u) {
            __half2 xv0[8], xv1[8];
            #pragma unroll
            for (int pi = 0; pi < 8; ++pi) {
                const int psw = fd_sm70_swz((int)(lane * 8u + (uint32_t)pi));
                xv0[pi] = xs[psw];
                xv1[pi] = xs[256 + psw];
            }
            const float xsc0 = sm_xsc[0], xsc1 = sm_xsc[1];
            const size_t ord0 = (size_t)sm_ord[0] * N, ord1 = (size_t)sm_ord[1] * N;
            #pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t n  = n0 + rr;
                const uint32_t sn = (n < N) ? n : (N - 1u);
                const uint2   *w_row = (const uint2 *)(Wd_codes + ((size_t)e * N + sn) * (K >> 1u));
                const uint8_t *s_row = Wd_scales + ((size_t)e * N + sn) * 32u;
                const uint2 q2 = __ldcs(&w_row[lane]);
                const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&s_row[lane])), gmd);
                __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
                __half2 w4[4];
                fd_sm70_dequant8_tm(q2.x, sc2, w4);
                #pragma unroll
                for (int pi = 0; pi < 4; ++pi) {
                    h0 = __hfma2(w4[pi], xv0[pi], h0);
                    h1 = __hfma2(w4[pi], xv1[pi], h1);
                }
                fd_sm70_dequant8_tm(q2.y, sc2, w4);
                #pragma unroll
                for (int pi = 0; pi < 4; ++pi) {
                    h0 = __hfma2(w4[pi], xv0[4 + pi], h0);
                    h1 = __hfma2(w4[pi], xv1[4 + pi], h1);
                }
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float v0o = fd_warp_sum(f0.x + f0.y) * xsc0;
                float v1o = fd_warp_sum(f1.x + f1.y) * xsc1;
                if (lane == 0u && n < N) {
                    EY[ord0 + n] = v0o;
                    EY[ord1 + n] = v1o;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t n  = n0 + rr;
                const uint32_t sn = (n < N) ? n : (N - 1u);
                const uint2   *w_row = (const uint2 *)(Wd_codes + ((size_t)e * N + sn) * (K >> 1u));
                const uint8_t *s_row = Wd_scales + ((size_t)e * N + sn) * nb16;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t s = lane; s < nb16; s += 32u) {
                    const uint2 q2 = __ldcs(&w_row[s]);
                    const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldcs(&s_row[s])), gmd);
                    __half2 h[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) h[r] = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        __half2 w4[4];
                        fd_sm70_dequant8_tm(w == 0 ? q2.x : q2.y, sc2, w4);
                        #pragma unroll
                        for (int pi = 0; pi < 4; ++pi) {
                            const int psw = fd_sm70_swz((int)(s * 8u + (uint32_t)(w * 4 + pi)));
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                if ((uint32_t)r < chunk) h[r] = __hfma2(w4[pi], xs[r * 256 + psw], h[r]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if ((uint32_t)r < chunk) {
                            float2 f = __half22float2(h[r]);
                            acc[r] += f.x + f.y;
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if ((uint32_t)r < chunk) {
                        float v = fd_warp_sum(acc[r]) * sm_xsc[r];
                        if (lane == 0u && n < N) EY[(size_t)sm_ord[r] * N + n] = v;
                    }
                }
            }
        }
        if (r0 + 4u < len) __syncthreads();
    }
}

/* ---- 6.7 Volta sm_70 Grouped MoE NVFP4 WMMA (BM=16 Verify/c=4 & BM=64 Prefill) ---- */
template <int BM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_flint_sm70_moe_nvfp4_grouped_gu_wmma(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk,
    const float   *__restrict__ pre_xsc = nullptr,
    const float   *__restrict__ pre_xinv = nullptr) {
    using namespace nvcuda;
    const uint32_t tile_idx = blockIdx.y;
    if ((int32_t)tile_idx >= num_tiles[0]) return;

    constexpr uint32_t BN = 64u, BK = 64u, PW = 72u;
    constexpr uint32_t TILES_M = (BM == 64) ? 2u : 1u;
    const uint32_t bn    = blockIdx.x * BN;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wm    = (BM == 64) ? (warp >> 2u) : 0u;
    const uint32_t wn    = warp & 3u;
    const uint32_t e     = (uint32_t)tile_exp[tile_idx];
    const uint32_t start = (uint32_t)tile_start[tile_idx];
    const uint32_t len   = (uint32_t)tile_len[tile_idx];

    __shared__ __half smWg[BN][PW];
    __shared__ __half smWu[BN][PW];
    __shared__ __half smX[BM][PW];
    __shared__ int32_t smTok[BM];
    __shared__ float   sm_xsc[BM];
    __shared__ float   sm_xinv[BM];

    if (tid < (uint32_t)BM) {
        const int32_t tok = (tid < len) ? (order[start + tid] / (int32_t)topk) : -1;
        smTok[tid] = tok;
        if (pre_xsc && pre_xinv) {
            sm_xsc[tid]  = (tok >= 0) ? __ldg(&pre_xsc[tok])  : 1.0f;
            sm_xinv[tid] = (tok >= 0) ? __ldg(&pre_xinv[tok]) : 1.0f;
        }
    }
    __syncthreads();

    if (!pre_xsc || !pre_xinv) {
        const uint32_t k4 = K >> 2u;
        for (uint32_t r = warp; r < (uint32_t)BM; r += (uint32_t)WARPS) {
            const int32_t tok = smTok[r];
            float lm = 0.0f;
            if (tok >= 0) {
                for (uint32_t c = lane; c < k4; c += 32u) {
                    float4 v = __ldg((const float4 *)(X + (size_t)tok * K + c * 4u));
                    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            }
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[r] = sc;
                sm_xinv[r] = 1.0f / sc;
            }
        }
        __syncthreads();
    }

    const __half2 gmg = __float2half2_rn(__ldg(&Wg_aux[e]) * 16384.0f);
    const __half2 gmu = __float2half2_rn(__ldg(&Wu_aux[e]) * 16384.0f);
    const size_t e_w_base = (size_t)e * N * (K >> 1u);
    const size_t e_s_base = (size_t)e * N * (K >> 4u);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cg[TILES_M], cu[TILES_M];
    #pragma unroll
    for (uint32_t t = 0u; t < TILES_M; ++t) {
        wmma::fill_fragment(cg[t], 0.0f);
        wmma::fill_fragment(cu[t], 0.0f);
    }

    const bool active_wm = (wm == 0u) || (len > 32u);
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        for (uint32_t idx = tid; idx < (uint32_t)(BM * (BK / 4)); idx += (uint32_t)(WARPS * 32)) {
            const uint32_t r = idx >> 4u;
            const uint32_t c = (idx & 15u) << 2u;
            const int32_t tok = smTok[r];
            if (tok >= 0) {
                const float inv = sm_xinv[r];
                float4 v = __ldg((const float4 *)(X + (size_t)tok * K + k0 + c));
                *(uint32_t *)&smX[r][c + 0u] = fd_f32x2_to_f16x2(v.x * inv, v.y * inv);
                *(uint32_t *)&smX[r][c + 2u] = fd_f32x2_to_f16x2(v.z * inv, v.w * inv);
            } else {
                *(uint2 *)&smX[r][c] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < (uint32_t)(BN * 4u); idx += (uint32_t)(WARPS * 32)) {
            const uint32_t n = idx >> 2u;
            const uint32_t s = idx & 3u;
            const uint32_t gn = bn + n;
            __half2 *dst_g = (__half2 *)&smWg[n][s * 16u];
            __half2 *dst_u = (__half2 *)&smWu[n][s * 16u];
            if (gn < N) {
                const size_t woff = e_w_base + (size_t)gn * (K >> 1u) + (k0 >> 1u) + s * 8u;
                const size_t soff = e_s_base + (size_t)gn * (K >> 4u) + (k0 >> 4u) + s;
                const uint2 qg = __ldg((const uint2 *)(Wg_codes + woff));
                const uint2 qu = __ldg((const uint2 *)(Wu_codes + woff));
                const __half2 scg = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(Wg_scales + soff)), gmg);
                const __half2 scu = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(Wu_scales + soff)), gmu);
                __half2 t0[4], t1[4];
                fd_sm70_dequant8_tm(qg.x, scg, t0);
                fd_sm70_dequant8_tm(qg.y, scg, t1);
                fd_sm70_linearize8(t0, dst_g);
                fd_sm70_linearize8(t1, dst_g + 4);
                fd_sm70_dequant8_tm(qu.x, scu, t0);
                fd_sm70_dequant8_tm(qu.y, scu, t1);
                fd_sm70_linearize8(t0, dst_u);
                fd_sm70_linearize8(t1, dst_u + 4);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst_g[j] = __float2half2_rn(0.0f);
                    dst_u[j] = __float2half2_rn(0.0f);
                }
            }
        }
        __syncthreads();

        if (active_wm) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < BK; ks += 16u) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bg, bu;
                wmma::load_matrix_sync(bg, &smWg[wn * 16u][ks], PW);
                wmma::load_matrix_sync(bu, &smWu[wn * 16u][ks], PW);
                #pragma unroll
                for (uint32_t t = 0u; t < TILES_M; ++t) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                    wmma::load_matrix_sync(a_frag, &smX[wm * 32u + t * 16u][ks], PW);
                    wmma::mma_sync(cg[t], a_frag, bg, cg[t]);
                    wmma::mma_sync(cu[t], a_frag, bu, cu[t]);
                }
            }
        }
        __syncthreads();
    }

    if (active_wm) {
        float *smCg = (float *)&smWg[0][0];
        float *smCu = (float *)&smWu[0][0];
        #pragma unroll
        for (uint32_t t = 0u; t < TILES_M; ++t) {
            wmma::store_matrix_sync(smCg + warp * 256u, cg[t], 16, wmma::mem_row_major);
            wmma::store_matrix_sync(smCu + warp * 256u, cu[t], 16, wmma::mem_row_major);
            __syncwarp();
            for (uint32_t idx = lane; idx < 256u; idx += 32u) {
                const uint32_t r = wm * 32u + t * 16u + (idx >> 4u);
                const uint32_t gn = bn + wn * 16u + (idx & 15u);
                if (r < len && gn < N) {
                    const float sc = sm_xsc[r];
                    const float gv = smCg[warp * 256u + idx] * sc;
                    const float uv = smCu[warp * 256u + idx] * sc;
                    EA[(size_t)(start + r) * N + gn] = fd_round_bf16((gv * fd_sigmoid(gv)) * uv);
                }
            }
            __syncwarp();
        }
    }
}

template <int BM, int WARPS, uint32_t BN_T = 128u>
__global__ void __launch_bounds__(WARPS * 32) k_flint_sm70_moe_nvfp4_grouped_down_wmma(
    const float   *__restrict__ EA,
    const uint8_t *__restrict__ Wd_codes,
    const uint8_t *__restrict__ Wd_scales,
    const float   *__restrict__ Wd_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ order,
    float         *__restrict__ EY,
    uint32_t N, uint32_t K,
    const float   *__restrict__ pre_easc = nullptr,
    const float   *__restrict__ pre_eainv = nullptr) {
    using namespace nvcuda;
    const uint32_t tile_idx = blockIdx.y;
    if ((int32_t)tile_idx >= num_tiles[0]) return;

    constexpr uint32_t BN = BN_T, BK = 64u, PW = 72u;
    constexpr uint32_t TILES_M = (BM == 64) ? 2u : 1u;
    constexpr uint32_t TILES_N = BN / 64u; /* 1 for BN=64, 2 for BN=128 */
    const uint32_t bn    = blockIdx.x * BN;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t wm    = (BM == 64) ? (warp >> 2u) : 0u;
    const uint32_t wn    = warp & 3u;
    const uint32_t e     = (uint32_t)tile_exp[tile_idx];
    const uint32_t start = (uint32_t)tile_start[tile_idx];
    const uint32_t len   = (uint32_t)tile_len[tile_idx];

    __shared__ __half smW[BN][PW];
    __shared__ __half smX[BM][PW];
    __shared__ int32_t smOrd[BM];
    __shared__ float   sm_xsc[BM];
    __shared__ float   sm_xinv[BM];
    if (tid < (uint32_t)BM) {
        smOrd[tid] = (tid < len) ? order[start + tid] : -1;
        if (pre_easc && pre_eainv) {
            sm_xsc[tid]  = (tid < len) ? __ldg(&pre_easc[start + tid])  : 1.0f;
            sm_xinv[tid] = (tid < len) ? __ldg(&pre_eainv[start + tid]) : 1.0f;
        }
    }
    __syncthreads();

    if (!pre_easc || !pre_eainv) {
        const uint32_t k4 = K >> 2u;
        for (uint32_t r = warp; r < (uint32_t)BM; r += (uint32_t)WARPS) {
            float lm = 0.0f;
            if (r < len) {
                for (uint32_t c = lane; c < k4; c += 32u) {
                    float4 v = __ldg((const float4 *)(EA + (size_t)(start + r) * K + c * 4u));
                    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
                lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            }
            if (lane == 0u) {
                float sc = fd_sm70_row_scale_pow2(lm);
                sm_xsc[r] = sc;
                sm_xinv[r] = 1.0f / sc;
            }
        }
        __syncthreads();
    }

    const __half2 gmd = __float2half2_rn(__ldg(&Wd_aux[e]) * 16384.0f);
    const size_t e_w_base = (size_t)e * N * (K >> 1u);
    const size_t e_s_base = (size_t)e * N * (K >> 4u);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[TILES_M][TILES_N];
    #pragma unroll
    for (uint32_t tm = 0u; tm < TILES_M; ++tm) {
        #pragma unroll
        for (uint32_t tn = 0u; tn < TILES_N; ++tn) wmma::fill_fragment(c_frag[tm][tn], 0.0f);
    }

    const bool active_wm = (wm == 0u) || (len > 32u);
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        for (uint32_t idx = tid; idx < (uint32_t)(BM * (BK / 4)); idx += (uint32_t)(WARPS * 32)) {
            const uint32_t r = idx >> 4u;
            const uint32_t c = (idx & 15u) << 2u;
            if (r < len) {
                const float inv = sm_xinv[r];
                float4 v = __ldg((const float4 *)(EA + (size_t)(start + r) * K + k0 + c));
                *(uint32_t *)&smX[r][c + 0u] = fd_f32x2_to_f16x2(v.x * inv, v.y * inv);
                *(uint32_t *)&smX[r][c + 2u] = fd_f32x2_to_f16x2(v.z * inv, v.w * inv);
            } else {
                *(uint2 *)&smX[r][c] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < (uint32_t)(BN * 4u); idx += (uint32_t)(WARPS * 32)) {
            const uint32_t n = idx >> 2u;
            const uint32_t s = idx & 3u;
            const uint32_t gn = bn + n;
            __half2 *dst = (__half2 *)&smW[n][s * 16u];
            if (gn < N) {
                const uint2 q2 = __ldg((const uint2 *)(Wd_codes + e_w_base + (size_t)gn * (K >> 1u) + (k0 >> 1u) + s * 8u));
                const __half2 sc2 = __hmul2(fd_sm70_e4m3_to_f16x2(__ldg(Wd_scales + e_s_base + (size_t)gn * (K >> 4u) + (k0 >> 4u) + s)), gmd);
                __half2 t0[4], t1[4];
                fd_sm70_dequant8_tm(q2.x, sc2, t0);
                fd_sm70_dequant8_tm(q2.y, sc2, t1);
                fd_sm70_linearize8(t0, dst);
                fd_sm70_linearize8(t1, dst + 4);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();

        if (active_wm) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < BK; ks += 16u) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[TILES_M];
                #pragma unroll
                for (uint32_t tm = 0u; tm < TILES_M; ++tm) {
                    wmma::load_matrix_sync(a_frag[tm], &smX[wm * 32u + tm * 16u][ks], PW);
                }
                #pragma unroll
                for (uint32_t tn = 0u; tn < TILES_N; ++tn) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                    wmma::load_matrix_sync(b_frag, &smW[wn * (16u * TILES_N) + tn * 16u][ks], PW);
                    #pragma unroll
                    for (uint32_t tm = 0u; tm < TILES_M; ++tm) {
                        wmma::mma_sync(c_frag[tm][tn], a_frag[tm], b_frag, c_frag[tm][tn]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_wm) {
        float *smC = (float *)&smW[0][0];
        #pragma unroll
        for (uint32_t tn = 0u; tn < TILES_N; ++tn) {
            #pragma unroll
            for (uint32_t tm = 0u; tm < TILES_M; ++tm) {
                wmma::store_matrix_sync(smC + warp * 256u, c_frag[tm][tn], 16, wmma::mem_row_major);
                __syncwarp();
                for (uint32_t idx = lane; idx < 256u; idx += 32u) {
                    const uint32_t r = wm * 32u + tm * 16u + (idx >> 4u);
                    const uint32_t gn = bn + wn * (16u * TILES_N) + tn * 16u + (idx & 15u);
                    if (r < len && gn < N) {
                        EY[(size_t)smOrd[r] * N + gn] = smC[warp * 256u + idx] * sm_xsc[r];
                    }
                }
                __syncwarp();
            }
        }
    }
}

/* ---- 6.8 Volta sm_70 FP16 WMMA Prefill FlashAttention (SWA-513 BF16 & Global NoPE Q8_g32) ---- */
__global__ void __launch_bounds__(256) k_flint_sm70_prefill_flash_wmma(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ KC,
    const uint16_t *__restrict__ VC,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t M, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, float scale) {
    using namespace nvcuda;
    constexpr uint32_t BR = 16u, BC = 32u, PK = 136u, PP = 40u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t kv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t G      = heads / kv_heads;
    const uint32_t head   = kv * G + warp;

    const uint32_t q_cnt   = (q_base + BR <= M) ? BR : (M - q_base);
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    const uint32_t k_lo    = (window > 0u && p_first + 1u > window) ? (p_first + 1u - window) : 0u;
    const uint32_t k_hi    = p_last + 1u;

    __shared__ __half smK[BC][PK];
    __shared__ __half smV[BC][PK];
    __shared__ float  smS[8][16][32];
    __shared__ __half smP[8][16][PP];
    __shared__ float  smRsc[8][16];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[8];
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        if ((warp >> 1u) == pass) {
            const uint32_t slot = warp & 1u;
            for (uint32_t e = lane; e < 16u * 32u; e += 32u) {
                const uint32_t r  = e >> 5u;
                const uint32_t c4 = (e & 31u) << 2u;
                if (r < q_cnt && warp < G) {
                    float4 qv = __ldg((const float4 *)(QN + ((size_t)(q_base + r) * heads + head) * 128u + c4));
                    *(uint32_t *)&smK[slot * 16u + r][c4 + 0u] = fd_f32x2_to_f16x2(qv.x * scale, qv.y * scale);
                    *(uint32_t *)&smK[slot * 16u + r][c4 + 2u] = fd_f32x2_to_f16x2(qv.z * scale, qv.w * scale);
                } else {
                    *(uint2 *)&smK[slot * 16u + r][c4] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();
        if ((warp >> 1u) == pass) {
            const uint32_t slot = warp & 1u;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                wmma::load_matrix_sync(q_frag[ks], &smK[slot * 16u][ks * 16u], PK);
            }
        }
        __syncthreads();
    }

    float o_acc[16][4];
    #pragma unroll
    for (int r = 0; r < 16; ++r) o_acc[r][0] = o_acc[r][1] = o_acc[r][2] = o_acc[r][3] = 0.0f;

    const float sink = (warp < G) ? fd_bf16_to_f32(__ldg(&sinks[head])) : 0.0f;
    float my_m = sink;
    float my_l = 1.0f;
    const uint32_t sm_r   = lane >> 1u;         /* 0..15 */
    const uint32_t sm_c0  = (lane & 1u) * 16u;  /* 0 or 16 */
    const size_t ld = (size_t)kv_heads * 128u;

    for (uint32_t kb = k_lo; kb < k_hi; kb += BC) {
        const uint32_t bc = (k_hi - kb < BC) ? (k_hi - kb) : BC;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t kr = it * 8u + warp;
            const uint32_t kc = lane * 4u;
            if (kr < bc) {
                const uint32_t kp = kb + kr;
                const size_t at = (size_t)(ring ? (kp % ring) : kp) * ld + (size_t)kv * 128u + kc;
                uint2 kvp = __ldg((const uint2 *)(KC + at));
                uint2 vvp = __ldg((const uint2 *)(VC + at));
                *(uint32_t *)&smK[kr][kc + 0u] = fd_f32x2_to_f16x2(fd_bf16_to_f32(kvp.x & 0xFFFFu), fd_bf16_to_f32(kvp.x >> 16u));
                *(uint32_t *)&smK[kr][kc + 2u] = fd_f32x2_to_f16x2(fd_bf16_to_f32(kvp.y & 0xFFFFu), fd_bf16_to_f32(kvp.y >> 16u));
                *(uint32_t *)&smV[kr][kc + 0u] = fd_f32x2_to_f16x2(fd_bf16_to_f32(vvp.x & 0xFFFFu), fd_bf16_to_f32(vvp.x >> 16u));
                *(uint32_t *)&smV[kr][kc + 2u] = fd_f32x2_to_f16x2(fd_bf16_to_f32(vvp.y & 0xFFFFu), fd_bf16_to_f32(vvp.y >> 16u));
            } else {
                *(uint2 *)&smK[kr][kc] = make_uint2(0u, 0u);
                *(uint2 *)&smV[kr][kc] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s0, s1;
        wmma::fill_fragment(s0, 0.0f);
        wmma::fill_fragment(s1, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb0, kb1;
            wmma::load_matrix_sync(kb0, &smK[0][ks * 16u], PK);
            wmma::load_matrix_sync(kb1, &smK[16][ks * 16u], PK);
            wmma::mma_sync(s0, q_frag[ks], kb0, s0);
            wmma::mma_sync(s1, q_frag[ks], kb1, s1);
        }
        wmma::store_matrix_sync(&smS[warp][0][0],  s0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(&smS[warp][0][16], s1, 32, wmma::mem_row_major);
        __syncwarp();

        {
            const uint32_t qp = p_first + sm_r;
            float sv[16];
            float lmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t c  = sm_c0 + (uint32_t)j;
                const uint32_t kp = kb + c;
                const bool ok = (sm_r < q_cnt) && (c < bc) && (kp <= qp) &&
                                (window == 0u || qp + 1u <= window || kp >= qp + 1u - window);
                float v = ok ? smS[warp][sm_r][c] : -INFINITY;
                sv[j] = v;
                lmax = fmaxf(lmax, v);
            }
            float rmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));
            float new_m = fmaxf(my_m, rmax);
            float rsc = expf(my_m - new_m);
            float psum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float p = (sv[j] == -INFINITY) ? 0.0f : expf(sv[j] - new_m);
                psum += p;
                smP[warp][sm_r][sm_c0 + (uint32_t)j] = __float2half(p);
            }
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            my_l = my_l * rsc + psum;
            my_m = new_m;
            if ((lane & 1u) == 0u) smRsc[warp][sm_r] = rsc;
        }
        __syncwarp();

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float rsc = smRsc[warp][r];
            o_acc[r][0] *= rsc; o_acc[r][1] *= rsc; o_acc[r][2] *= rsc; o_acc[r][3] *= rsc;
        }

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p0, p1;
        wmma::load_matrix_sync(p0, &smP[warp][0][0],  PP);
        wmma::load_matrix_sync(p1, &smP[warp][0][16], PP);

        #pragma unroll
        for (uint32_t db = 0u; db < 4u; ++db) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv0, pv1;
            wmma::fill_fragment(pv0, 0.0f);
            wmma::fill_fragment(pv1, 0.0f);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb0, vb1, vb2, vb3;
            wmma::load_matrix_sync(vb0, &smV[0][db * 32u + 0u],  PK);
            wmma::load_matrix_sync(vb1, &smV[16][db * 32u + 0u], PK);
            wmma::load_matrix_sync(vb2, &smV[0][db * 32u + 16u], PK);
            wmma::load_matrix_sync(vb3, &smV[16][db * 32u + 16u], PK);
            wmma::mma_sync(pv0, p0, vb0, pv0);
            wmma::mma_sync(pv0, p1, vb1, pv0);
            wmma::mma_sync(pv1, p0, vb2, pv1);
            wmma::mma_sync(pv1, p1, vb3, pv1);
            wmma::store_matrix_sync(&smS[warp][0][0],  pv0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&smS[warp][0][16], pv1, 32, wmma::mem_row_major);
            __syncwarp();
            if ((lane >> 3u) == db) {
                const uint32_t c4 = (lane & 7u) * 4u;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float4 pv4 = *(const float4 *)&smS[warp][r][c4];
                    o_acc[r][0] += pv4.x; o_acc[r][1] += pv4.y;
                    o_acc[r][2] += pv4.z; o_acc[r][3] += pv4.w;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if ((lane & 1u) == 0u) smRsc[warp][sm_r] = 1.0f / my_l;
    __syncwarp();
    if (warp < G) {
        const uint32_t d0 = lane * 4u;
        for (uint32_t r = 0u; r < q_cnt; ++r) {
            const float inv = smRsc[warp][r];
            float *outp = O + ((size_t)(q_base + r) * heads + head) * 128u + d0;
            outp[0] = fd_round_bf16(o_acc[r][0] * inv);
            outp[1] = fd_round_bf16(o_acc[r][1] * inv);
            outp[2] = fd_round_bf16(o_acc[r][2] * inv);
            outp[3] = fd_round_bf16(o_acc[r][3] * inv);
        }
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(256) k_flint_sm70_prefill_flash_wmma_q8(
    const float    *__restrict__ QN,
    const uint8_t  *__restrict__ KC,
    const uint8_t  *__restrict__ VC,
    const uint16_t *__restrict__ KS,
    const uint16_t *__restrict__ VS,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t M, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, float scale) {
    using namespace nvcuda;
    constexpr uint32_t BR = 16u, BC = 32u, PK = 136u, PP = 40u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t kv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t G      = heads / kv_heads;
    const uint32_t head   = kv * G + warp;

    const uint32_t q_cnt   = (q_base + BR <= M) ? BR : (M - q_base);
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    const uint32_t k_hi    = p_last + 1u;

    __shared__ __half smK[BC][PK];
    __shared__ __half smV[BC][PK];
    __shared__ float  smS[8][16][32];
    __shared__ __half smP[8][16][PP];
    __shared__ float  smRsc[8][16];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[8];
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        if ((warp >> 1u) == pass) {
            const uint32_t slot = warp & 1u;
            for (uint32_t e = lane; e < 16u * 32u; e += 32u) {
                const uint32_t r  = e >> 5u;
                const uint32_t c4 = (e & 31u) << 2u;
                if (r < q_cnt && warp < G) {
                    float4 qv = __ldg((const float4 *)(QN + ((size_t)(q_base + r) * heads + head) * 128u + c4));
                    *(uint32_t *)&smK[slot * 16u + r][c4 + 0u] = fd_f32x2_to_f16x2(qv.x * scale, qv.y * scale);
                    *(uint32_t *)&smK[slot * 16u + r][c4 + 2u] = fd_f32x2_to_f16x2(qv.z * scale, qv.w * scale);
                } else {
                    *(uint2 *)&smK[slot * 16u + r][c4] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();
        if ((warp >> 1u) == pass) {
            const uint32_t slot = warp & 1u;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                wmma::load_matrix_sync(q_frag[ks], &smK[slot * 16u][ks * 16u], PK);
            }
        }
        __syncthreads();
    }

    float o_acc[16][4];
    #pragma unroll
    for (int r = 0; r < 16; ++r) o_acc[r][0] = o_acc[r][1] = o_acc[r][2] = o_acc[r][3] = 0.0f;

    const float sink = (warp < G) ? fd_bf16_to_f32(__ldg(&sinks[head])) : 0.0f;
    float my_m = sink;
    float my_l = 1.0f;
    const uint32_t sm_r   = lane >> 1u;
    const uint32_t sm_c0  = (lane & 1u) * 16u;

    const size_t k_rb = (KV_MODE == 3) ? 64u : 128u;
    const size_t v_rb = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_rb;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_rb;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;

    for (uint32_t kb = 0u; kb < k_hi; kb += BC) {
        const uint32_t bc = (k_hi - kb < BC) ? (k_hi - kb) : BC;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t kr  = it * 8u + warp;
            const uint32_t kc  = lane * 4u;
            const uint32_t grp = lane >> 3u;
            const uint32_t blk16 = lane >> 2u;
            if (kr < bc) {
                const uint32_t kp = kb + kr;
                if constexpr (KV_MODE != 3) {
                    const float ksc = __half2float(__ushort_as_half(__ldg(KSbase + (size_t)kp * 4u + grp)));
                    float4 kf = fd_i8x4_to_f32x4(__ldg((const uint32_t *)(Kbase + (size_t)kp * 128u + kc)));
                    *(uint32_t *)&smK[kr][kc + 0u] = fd_f32x2_to_f16x2(kf.x * ksc, kf.y * ksc);
                    *(uint32_t *)&smK[kr][kc + 2u] = fd_f32x2_to_f16x2(kf.z * ksc, kf.w * ksc);
                } else {
                    const float ksc = fd_hw_e4m3_to_f32(__ldg(((const uint8_t *)KSbase) + (size_t)kp * 8u + blk16));
                    uint16_t kpk = __ldg((const uint16_t *)(Kbase + (size_t)kp * 64u + lane * 2u));
                    float2 p0 = fd_e2m1x2_to_f32x2(kpk & 0xFFu);
                    float2 p1 = fd_e2m1x2_to_f32x2(kpk >> 8u);
                    *(uint32_t *)&smK[kr][kc + 0u] = fd_f32x2_to_f16x2(p0.x * ksc, p0.y * ksc);
                    *(uint32_t *)&smK[kr][kc + 2u] = fd_f32x2_to_f16x2(p1.x * ksc, p1.y * ksc);
                }
                if constexpr (KV_MODE == 1) {
                    const float vsc = __half2float(__ushort_as_half(__ldg(VSbase + (size_t)kp * 4u + grp)));
                    float4 vf = fd_i8x4_to_f32x4(__ldg((const uint32_t *)(Vbase + (size_t)kp * 128u + kc)));
                    *(uint32_t *)&smV[kr][kc + 0u] = fd_f32x2_to_f16x2(vf.x * vsc, vf.y * vsc);
                    *(uint32_t *)&smV[kr][kc + 2u] = fd_f32x2_to_f16x2(vf.z * vsc, vf.w * vsc);
                } else {
                    const float vsc = fd_hw_e4m3_to_f32(__ldg(((const uint8_t *)VSbase) + (size_t)kp * 8u + blk16));
                    uint16_t vpk = __ldg((const uint16_t *)(Vbase + (size_t)kp * 64u + lane * 2u));
                    float2 p0 = fd_e2m1x2_to_f32x2(vpk & 0xFFu);
                    float2 p1 = fd_e2m1x2_to_f32x2(vpk >> 8u);
                    *(uint32_t *)&smV[kr][kc + 0u] = fd_f32x2_to_f16x2(p0.x * vsc, p0.y * vsc);
                    *(uint32_t *)&smV[kr][kc + 2u] = fd_f32x2_to_f16x2(p1.x * vsc, p1.y * vsc);
                }
            } else {
                *(uint2 *)&smK[kr][kc] = make_uint2(0u, 0u);
                *(uint2 *)&smV[kr][kc] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s0, s1;
        wmma::fill_fragment(s0, 0.0f);
        wmma::fill_fragment(s1, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb0, kb1;
            wmma::load_matrix_sync(kb0, &smK[0][ks * 16u], PK);
            wmma::load_matrix_sync(kb1, &smK[16][ks * 16u], PK);
            wmma::mma_sync(s0, q_frag[ks], kb0, s0);
            wmma::mma_sync(s1, q_frag[ks], kb1, s1);
        }
        wmma::store_matrix_sync(&smS[warp][0][0],  s0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(&smS[warp][0][16], s1, 32, wmma::mem_row_major);
        __syncwarp();

        {
            const uint32_t qp = p_first + sm_r;
            float sv[16];
            float lmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t c  = sm_c0 + (uint32_t)j;
                const uint32_t kp = kb + c;
                const bool ok = (sm_r < q_cnt) && (c < bc) && (kp <= qp);
                float v = ok ? smS[warp][sm_r][c] : -INFINITY;
                sv[j] = v;
                lmax = fmaxf(lmax, v);
            }
            float rmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, 1));
            float new_m = fmaxf(my_m, rmax);
            float rsc = expf(my_m - new_m);
            float psum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float p = (sv[j] == -INFINITY) ? 0.0f : expf(sv[j] - new_m);
                psum += p;
                smP[warp][sm_r][sm_c0 + (uint32_t)j] = __float2half(p);
            }
            psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);
            my_l = my_l * rsc + psum;
            my_m = new_m;
            if ((lane & 1u) == 0u) smRsc[warp][sm_r] = rsc;
        }
        __syncwarp();

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float rsc = smRsc[warp][r];
            o_acc[r][0] *= rsc; o_acc[r][1] *= rsc; o_acc[r][2] *= rsc; o_acc[r][3] *= rsc;
        }

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p0, p1;
        wmma::load_matrix_sync(p0, &smP[warp][0][0],  PP);
        wmma::load_matrix_sync(p1, &smP[warp][0][16], PP);

        #pragma unroll
        for (uint32_t db = 0u; db < 4u; ++db) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv0, pv1;
            wmma::fill_fragment(pv0, 0.0f);
            wmma::fill_fragment(pv1, 0.0f);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb0, vb1, vb2, vb3;
            wmma::load_matrix_sync(vb0, &smV[0][db * 32u + 0u],  PK);
            wmma::load_matrix_sync(vb1, &smV[16][db * 32u + 0u], PK);
            wmma::load_matrix_sync(vb2, &smV[0][db * 32u + 16u], PK);
            wmma::load_matrix_sync(vb3, &smV[16][db * 32u + 16u], PK);
            wmma::mma_sync(pv0, p0, vb0, pv0);
            wmma::mma_sync(pv0, p1, vb1, pv0);
            wmma::mma_sync(pv1, p0, vb2, pv1);
            wmma::mma_sync(pv1, p1, vb3, pv1);
            wmma::store_matrix_sync(&smS[warp][0][0],  pv0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&smS[warp][0][16], pv1, 32, wmma::mem_row_major);
            __syncwarp();
            if ((lane >> 3u) == db) {
                const uint32_t c4 = (lane & 7u) * 4u;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float4 pv4 = *(const float4 *)&smS[warp][r][c4];
                    o_acc[r][0] += pv4.x; o_acc[r][1] += pv4.y;
                    o_acc[r][2] += pv4.z; o_acc[r][3] += pv4.w;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if ((lane & 1u) == 0u) smRsc[warp][sm_r] = 1.0f / my_l;
    __syncwarp();
    if (warp < G) {
        const uint32_t d0 = lane * 4u;
        for (uint32_t r = 0u; r < q_cnt; ++r) {
            const float inv = smRsc[warp][r];
            float *outp = O + ((size_t)(q_base + r) * heads + head) * 128u + d0;
            outp[0] = (KV_MODE == 3) ? (o_acc[r][0] * inv) : fd_round_bf16(o_acc[r][0] * inv);
            outp[1] = (KV_MODE == 3) ? (o_acc[r][1] * inv) : fd_round_bf16(o_acc[r][1] * inv);
            outp[2] = (KV_MODE == 3) ? (o_acc[r][2] * inv) : fd_round_bf16(o_acc[r][2] * inv);
            outp[3] = (KV_MODE == 3) ? (o_acc[r][3] * inv) : fd_round_bf16(o_acc[r][3] * inv);
        }
    }
}

/* Round 4b GQA-Shared Direct PTX HMMA.884 FlashAttention Prefill for Quantized KV (KV_MODE: 1=Q8, 2=Q8K/FP4V, 3=FWHT-FP4).
 * BR=8 rows x G=8 GQA heads/CTA (grid=((M+7)/8, kv_heads), blk=256 = 8 warps = 8 Q-heads sharing 1 KV-head!).
 * 40.5 KiB static SMEM -> 2 CTAs/SM (beats BR=16 1 CTA/SM!), exact expf() (exact=True!), 0 spills. */
template <int KV_MODE>
__global__ void __launch_bounds__(256, 2) k_flint_sm70_prefill_flash_hmma884_q8(
    const float    *__restrict__ QN,
    const uint8_t  *__restrict__ KC,
    const uint8_t  *__restrict__ VC,
    const uint16_t *__restrict__ KS,
    const uint16_t *__restrict__ VS,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t M, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr uint32_t BR = 8u, BC = 32u, PK = 136u, PT = 40u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t kv     = blockIdx.y;
    if (kv >= kv_heads || q_base >= M) return;
    const uint32_t G      = heads / kv_heads;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t head   = kv * G + warp;
    const uint32_t qp     = (lane >> 2u) & 3u;
    const uint32_t r8     = (lane & 3u) + ((lane & 16u) ? 4u : 0u);
    const uint32_t r_lo   = ((lane & 16u) ? 4u : 0u) | (lane & 1u);
    const uint32_t r_hi   = r_lo | 2u;
    const uint32_t c_base = qp * 8u + (((lane >> 1u) & 1u) << 1u);

    const uint32_t q_cnt   = (q_base + BR <= M) ? BR : (M - q_base);
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    const uint32_t k_hi    = p_last + 1u;

    __shared__ __align__(16) __half smQ[8][BR][PK];
    __shared__ __align__(16) __half smK[BC][PK];
    __shared__ __align__(16) __half smV_T[128][PT];
    __shared__ __align__(16) __half smP[8][BR][PT];

    #pragma unroll
    for (uint32_t qr = 0u; qr < BR; ++qr) {
        const uint32_t qc = lane * 4u;
        if (qr < q_cnt && warp < G) {
            float4 qv = __ldg((const float4 *)(QN + ((size_t)(q_base + qr) * heads + head) * 128u + qc));
            *(uint32_t *)&smQ[warp][qr][qc + 0u] = fd_f32x2_to_f16x2(qv.x * scale, qv.y * scale);
            *(uint32_t *)&smQ[warp][qr][qc + 2u] = fd_f32x2_to_f16x2(qv.z * scale, qv.w * scale);
        } else {
            *(uint2 *)&smQ[warp][qr][qc] = make_uint2(0u, 0u);
        }
    }
    __syncwarp();

    float O_reg[4][8];
    #pragma unroll
    for (int db = 0; db < 4; ++db)
        #pragma unroll
        for (int i = 0; i < 8; ++i) O_reg[db][i] = 0.0f;

    const float sink = (warp < G) ? fd_bf16_to_f32(__ldg(&sinks[head])) : 0.0f;
    float m_lo = sink, l_lo = 1.0f;
    float m_hi = sink, l_hi = 1.0f;
    const bool valid_lo = (r_lo < q_cnt) && (warp < G);
    const bool valid_hi = (r_hi < q_cnt) && (warp < G);
    const uint32_t qp_lo = p_first + r_lo;
    const uint32_t qp_hi = p_first + r_hi;

    const size_t k_rb = (KV_MODE == 3) ? 64u : 128u;
    const size_t v_rb = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_rb;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_rb;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;

    for (uint32_t kb = 0u; kb < k_hi; kb += BC) {
        const uint32_t bc = (k_hi - kb < BC) ? (k_hi - kb) : BC;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t kr  = it * 8u + warp;
            const uint32_t kc  = lane * 4u;
            const uint32_t grp = lane >> 3u;
            const uint32_t blk16 = lane >> 2u;
            if (kr < bc) {
                const uint32_t kp = kb + kr;
                if constexpr (KV_MODE != 3) {
                    const float ksc = __half2float(__ushort_as_half(__ldg(KSbase + (size_t)kp * 4u + grp)));
                    float4 kf = fd_i8x4_to_f32x4(__ldg((const uint32_t *)(Kbase + (size_t)kp * 128u + kc)));
                    *(uint32_t *)&smK[kr][kc + 0u] = fd_f32x2_to_f16x2(kf.x * ksc, kf.y * ksc);
                    *(uint32_t *)&smK[kr][kc + 2u] = fd_f32x2_to_f16x2(kf.z * ksc, kf.w * ksc);
                } else {
                    const float ksc = fd_hw_e4m3_to_f32(__ldg(((const uint8_t *)KSbase) + (size_t)kp * 8u + blk16));
                    uint16_t kpk = __ldg((const uint16_t *)(Kbase + (size_t)kp * 64u + lane * 2u));
                    float2 p0 = fd_e2m1x2_to_f32x2(kpk & 0xFFu);
                    float2 p1 = fd_e2m1x2_to_f32x2(kpk >> 8u);
                    *(uint32_t *)&smK[kr][kc + 0u] = fd_f32x2_to_f16x2(p0.x * ksc, p0.y * ksc);
                    *(uint32_t *)&smK[kr][kc + 2u] = fd_f32x2_to_f16x2(p1.x * ksc, p1.y * ksc);
                }
                if constexpr (KV_MODE == 1) {
                    const float vsc = __half2float(__ushort_as_half(__ldg(VSbase + (size_t)kp * 4u + grp)));
                    float4 vf = fd_i8x4_to_f32x4(__ldg((const uint32_t *)(Vbase + (size_t)kp * 128u + kc)));
                    smV_T[kc + 0u][kr] = __float2half_rn(vf.x * vsc);
                    smV_T[kc + 1u][kr] = __float2half_rn(vf.y * vsc);
                    smV_T[kc + 2u][kr] = __float2half_rn(vf.z * vsc);
                    smV_T[kc + 3u][kr] = __float2half_rn(vf.w * vsc);
                } else {
                    const float vsc = fd_hw_e4m3_to_f32(__ldg(((const uint8_t *)VSbase) + (size_t)kp * 8u + blk16));
                    uint16_t vpk = __ldg((const uint16_t *)(Vbase + (size_t)kp * 64u + lane * 2u));
                    float2 p0 = fd_e2m1x2_to_f32x2(vpk & 0xFFu);
                    float2 p1 = fd_e2m1x2_to_f32x2(vpk >> 8u);
                    smV_T[kc + 0u][kr] = __float2half_rn(p0.x * vsc);
                    smV_T[kc + 1u][kr] = __float2half_rn(p0.y * vsc);
                    smV_T[kc + 2u][kr] = __float2half_rn(p1.x * vsc);
                    smV_T[kc + 3u][kr] = __float2half_rn(p1.y * vsc);
                }
            } else {
                *(uint2 *)&smK[kr][kc] = make_uint2(0u, 0u);
                smV_T[kc + 0u][kr] = __float2half(0.0f);
                smV_T[kc + 1u][kr] = __float2half(0.0f);
                smV_T[kc + 2u][kr] = __float2half(0.0f);
                smV_T[kc + 3u][kr] = __float2half(0.0f);
            }
        }
        __syncthreads();

        float S[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const uint32_t k_row = qp * 8u + r8;
        #pragma unroll
        for (uint32_t k4 = 0u; k4 < 128u; k4 += 4u) {
            const uint2 a = *(const uint2 *)&smQ[warp][r8][k4];
            const uint2 b = *(const uint2 *)&smK[k_row][k4];
            fd_sm70_mma884(S, a.x, a.y, b.x, b.y);
        }

        const uint32_t c0 = c_base + 0u, c1 = c_base + 1u, c4 = c_base + 4u, c5 = c_base + 5u;
        float sl0 = (valid_lo && c0 < bc && (kb + c0) <= qp_lo) ? S[0] : -INFINITY;
        float sl1 = (valid_lo && c1 < bc && (kb + c1) <= qp_lo) ? S[1] : -INFINITY;
        float sl4 = (valid_lo && c4 < bc && (kb + c4) <= qp_lo) ? S[4] : -INFINITY;
        float sl5 = (valid_lo && c5 < bc && (kb + c5) <= qp_lo) ? S[5] : -INFINITY;
        float sh0 = (valid_hi && c0 < bc && (kb + c0) <= qp_hi) ? S[2] : -INFINITY;
        float sh1 = (valid_hi && c1 < bc && (kb + c1) <= qp_hi) ? S[3] : -INFINITY;
        float sh4 = (valid_hi && c4 < bc && (kb + c4) <= qp_hi) ? S[6] : -INFINITY;
        float sh5 = (valid_hi && c5 < bc && (kb + c5) <= qp_hi) ? S[7] : -INFINITY;

        float rmax_lo = fmaxf(fmaxf(sl0, sl1), fmaxf(sl4, sl5));
        float rmax_hi = fmaxf(fmaxf(sh0, sh1), fmaxf(sh4, sh5));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 4));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 8));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 4));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 8));

        const float nm_lo = fmaxf(m_lo, rmax_lo);
        const float nm_hi = fmaxf(m_hi, rmax_hi);
        const float a_lo  = expf(m_lo - nm_lo);
        const float a_hi  = expf(m_hi - nm_hi);

        const float pl0 = (sl0 == -INFINITY) ? 0.0f : expf(sl0 - nm_lo);
        const float pl1 = (sl1 == -INFINITY) ? 0.0f : expf(sl1 - nm_lo);
        const float pl4 = (sl4 == -INFINITY) ? 0.0f : expf(sl4 - nm_lo);
        const float pl5 = (sl5 == -INFINITY) ? 0.0f : expf(sl5 - nm_lo);
        const float ph0 = (sh0 == -INFINITY) ? 0.0f : expf(sh0 - nm_hi);
        const float ph1 = (sh1 == -INFINITY) ? 0.0f : expf(sh1 - nm_hi);
        const float ph4 = (sh4 == -INFINITY) ? 0.0f : expf(sh4 - nm_hi);
        const float ph5 = (sh5 == -INFINITY) ? 0.0f : expf(sh5 - nm_hi);

        float sum_lo = (pl0 + pl1) + (pl4 + pl5);
        float sum_hi = (ph0 + ph1) + (ph4 + ph5);
        sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 2);
        sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 4);
        sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 8);
        sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 2);
        sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 4);
        sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 8);

        l_lo = l_lo * a_lo + sum_lo;
        l_hi = l_hi * a_hi + sum_hi;
        m_lo = nm_lo;
        m_hi = nm_hi;

        *(uint32_t *)&smP[warp][r_lo][c0] = fd_f32x2_to_f16x2(pl0, pl1);
        *(uint32_t *)&smP[warp][r_lo][c4] = fd_f32x2_to_f16x2(pl4, pl5);
        *(uint32_t *)&smP[warp][r_hi][c0] = fd_f32x2_to_f16x2(ph0, ph1);
        *(uint32_t *)&smP[warp][r_hi][c4] = fd_f32x2_to_f16x2(ph4, ph5);
        __syncwarp();

        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            O_reg[db][0] *= a_lo; O_reg[db][1] *= a_lo; O_reg[db][4] *= a_lo; O_reg[db][5] *= a_lo;
            O_reg[db][2] *= a_hi; O_reg[db][3] *= a_hi; O_reg[db][6] *= a_hi; O_reg[db][7] *= a_hi;
        }

        #pragma unroll
        for (uint32_t k4 = 0u; k4 < 32u; k4 += 4u) {
            const uint2 p_vec = *(const uint2 *)&smP[warp][r8][k4];
            #pragma unroll
            for (int db = 0; db < 4; ++db) {
                const uint2 v_vec = *(const uint2 *)&smV_T[(uint32_t)db * 32u + k_row][k4];
                fd_sm70_mma884(O_reg[db], p_vec.x, p_vec.y, v_vec.x, v_vec.y);
            }
        }
        __syncthreads();
    }

    const float inv_lo = 1.0f / l_lo;
    const float inv_hi = 1.0f / l_hi;
    if (valid_lo) {
        float *out_lo = O + ((size_t)(q_base + r_lo) * heads + head) * 128u;
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            const uint32_t d = (uint32_t)db * 32u;
            out_lo[d + c_base + 0u] = (KV_MODE == 3) ? (O_reg[db][0] * inv_lo) : fd_round_bf16(O_reg[db][0] * inv_lo);
            out_lo[d + c_base + 1u] = (KV_MODE == 3) ? (O_reg[db][1] * inv_lo) : fd_round_bf16(O_reg[db][1] * inv_lo);
            out_lo[d + c_base + 4u] = (KV_MODE == 3) ? (O_reg[db][4] * inv_lo) : fd_round_bf16(O_reg[db][4] * inv_lo);
            out_lo[d + c_base + 5u] = (KV_MODE == 3) ? (O_reg[db][5] * inv_lo) : fd_round_bf16(O_reg[db][5] * inv_lo);
        }
    }
    if (valid_hi) {
        float *out_hi = O + ((size_t)(q_base + r_hi) * heads + head) * 128u;
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            const uint32_t d = (uint32_t)db * 32u;
            out_hi[d + c_base + 0u] = (KV_MODE == 3) ? (O_reg[db][2] * inv_hi) : fd_round_bf16(O_reg[db][2] * inv_hi);
            out_hi[d + c_base + 1u] = (KV_MODE == 3) ? (O_reg[db][3] * inv_hi) : fd_round_bf16(O_reg[db][3] * inv_hi);
            out_hi[d + c_base + 4u] = (KV_MODE == 3) ? (O_reg[db][6] * inv_hi) : fd_round_bf16(O_reg[db][6] * inv_hi);
            out_hi[d + c_base + 5u] = (KV_MODE == 3) ? (O_reg[db][7] * inv_hi) : fd_round_bf16(O_reg[db][7] * inv_hi);
        }
    }
#endif
}

/* Round 4 GQA-Shared Direct PTX HMMA.884 FlashAttention Prefill for BF16 Ring-Buffer SWA Layers (40.5 KiB static SMEM -> 2 CTAs/SM, exact expf()). */
__global__ void __launch_bounds__(256, 2) k_flint_sm70_prefill_flash_hmma884_swa(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ KC,
    const uint16_t *__restrict__ VC,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t M, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr uint32_t BR = 8u, BC = 32u, PK = 136u, PT = 40u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t kv     = blockIdx.y;
    if (kv >= kv_heads || q_base >= M) return;
    const uint32_t G      = heads / kv_heads;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t head   = kv * G + warp;
    const uint32_t qp     = (lane >> 2u) & 3u;
    const uint32_t r8     = (lane & 3u) + ((lane & 16u) ? 4u : 0u);
    const uint32_t r_lo   = ((lane & 16u) ? 4u : 0u) | (lane & 1u);
    const uint32_t r_hi   = r_lo | 2u;
    const uint32_t c_base = qp * 8u + (((lane >> 1u) & 1u) << 1u);

    const uint32_t q_cnt   = (q_base + BR <= M) ? BR : (M - q_base);
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    const uint32_t k_lo    = (window > 0u && p_first + 1u > window) ? (p_first + 1u - window) : 0u;
    const uint32_t k_hi    = p_last + 1u;

    __shared__ __align__(16) __half smQ[8][BR][PK];
    __shared__ __align__(16) __half smK[BC][PK];
    __shared__ __align__(16) __half smV_T[128][PT];
    __shared__ __align__(16) __half smP[8][BR][PT];

    #pragma unroll
    for (uint32_t qr = 0u; qr < BR; ++qr) {
        const uint32_t qc = lane * 4u;
        if (qr < q_cnt && warp < G) {
            float4 qv = __ldg((const float4 *)(QN + ((size_t)(q_base + qr) * heads + head) * 128u + qc));
            *(uint32_t *)&smQ[warp][qr][qc + 0u] = fd_f32x2_to_f16x2(qv.x * scale, qv.y * scale);
            *(uint32_t *)&smQ[warp][qr][qc + 2u] = fd_f32x2_to_f16x2(qv.z * scale, qv.w * scale);
        } else {
            *(uint2 *)&smQ[warp][qr][qc] = make_uint2(0u, 0u);
        }
    }
    __syncwarp();

    float O_reg[4][8];
    #pragma unroll
    for (int db = 0; db < 4; ++db)
        #pragma unroll
        for (int i = 0; i < 8; ++i) O_reg[db][i] = 0.0f;

    const float sink = (warp < G) ? fd_bf16_to_f32(__ldg(&sinks[head])) : 0.0f;
    float m_lo = sink, l_lo = 1.0f;
    float m_hi = sink, l_hi = 1.0f;
    const bool valid_lo = (r_lo < q_cnt) && (warp < G);
    const bool valid_hi = (r_hi < q_cnt) && (warp < G);
    const uint32_t qp_lo = p_first + r_lo;
    const uint32_t qp_hi = p_first + r_hi;
    const uint32_t k_row = qp * 8u + r8;
    const uint32_t c0 = c_base + 0u, c1 = c_base + 1u, c4 = c_base + 4u, c5 = c_base + 5u;

    const size_t ld = (size_t)kv_heads * 128u;

    for (uint32_t kb = k_lo; kb < k_hi; kb += BC) {
        const uint32_t bc = (k_hi - kb < BC) ? (k_hi - kb) : BC;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t kr = it * 8u + warp;
            const uint32_t kc = lane * 4u;
            if (kr < bc) {
                const uint32_t kp = kb + kr;
                const size_t at = (size_t)(ring ? (kp % ring) : kp) * ld + (size_t)kv * 128u + kc;
                const uint2 uk = __ldg((const uint2 *)(KC + at));
                const uint2 uv = __ldg((const uint2 *)(VC + at));
                *(uint32_t *)&smK[kr][kc + 0u] = fd_f32x2_to_f16x2(fd_bf16_to_f32(uk.x & 0xFFFFu), fd_bf16_to_f32(uk.x >> 16u));
                *(uint32_t *)&smK[kr][kc + 2u] = fd_f32x2_to_f16x2(fd_bf16_to_f32(uk.y & 0xFFFFu), fd_bf16_to_f32(uk.y >> 16u));
                smV_T[kc + 0u][kr] = __float2half_rn(fd_bf16_to_f32(uv.x & 0xFFFFu));
                smV_T[kc + 1u][kr] = __float2half_rn(fd_bf16_to_f32(uv.x >> 16u));
                smV_T[kc + 2u][kr] = __float2half_rn(fd_bf16_to_f32(uv.y & 0xFFFFu));
                smV_T[kc + 3u][kr] = __float2half_rn(fd_bf16_to_f32(uv.y >> 16u));
            } else {
                *(uint2 *)&smK[kr][kc] = make_uint2(0u, 0u);
                smV_T[kc + 0u][kr] = __float2half(0.0f);
                smV_T[kc + 1u][kr] = __float2half(0.0f);
                smV_T[kc + 2u][kr] = __float2half(0.0f);
                smV_T[kc + 3u][kr] = __float2half(0.0f);
            }
        }
        __syncthreads();

        float S[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (uint32_t k4 = 0u; k4 < 128u; k4 += 4u) {
            const uint2 a = *(const uint2 *)&smQ[warp][r8][k4];
            const uint2 b = *(const uint2 *)&smK[k_row][k4];
            fd_sm70_mma884(S, a.x, a.y, b.x, b.y);
        }

        auto swa_live = [&](bool val, uint32_t qp_row, uint32_t ci) -> bool {
            if (!val || ci >= bc) return false;
            const uint32_t kp = kb + ci;
            if (kp > qp_row) return false;
            if (window > 0u && qp_row + 1u > window && kp < qp_row + 1u - window) return false;
            return true;
        };
        float sl0 = swa_live(valid_lo, qp_lo, c0) ? S[0] : -INFINITY;
        float sl1 = swa_live(valid_lo, qp_lo, c1) ? S[1] : -INFINITY;
        float sl4 = swa_live(valid_lo, qp_lo, c4) ? S[4] : -INFINITY;
        float sl5 = swa_live(valid_lo, qp_lo, c5) ? S[5] : -INFINITY;
        float sh0 = swa_live(valid_hi, qp_hi, c0) ? S[2] : -INFINITY;
        float sh1 = swa_live(valid_hi, qp_hi, c1) ? S[3] : -INFINITY;
        float sh4 = swa_live(valid_hi, qp_hi, c4) ? S[6] : -INFINITY;
        float sh5 = swa_live(valid_hi, qp_hi, c5) ? S[7] : -INFINITY;

        float rmax_lo = fmaxf(fmaxf(sl0, sl1), fmaxf(sl4, sl5));
        float rmax_hi = fmaxf(fmaxf(sh0, sh1), fmaxf(sh4, sh5));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 4));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 8));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 4));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 8));

        const float nm_lo = fmaxf(m_lo, rmax_lo);
        const float nm_hi = fmaxf(m_hi, rmax_hi);
        const float a_lo  = expf(m_lo - nm_lo);
        const float a_hi  = expf(m_hi - nm_hi);

        const float pl0 = (sl0 == -INFINITY) ? 0.0f : expf(sl0 - nm_lo);
        const float pl1 = (sl1 == -INFINITY) ? 0.0f : expf(sl1 - nm_lo);
        const float pl4 = (sl4 == -INFINITY) ? 0.0f : expf(sl4 - nm_lo);
        const float pl5 = (sl5 == -INFINITY) ? 0.0f : expf(sl5 - nm_lo);
        const float ph0 = (sh0 == -INFINITY) ? 0.0f : expf(sh0 - nm_hi);
        const float ph1 = (sh1 == -INFINITY) ? 0.0f : expf(sh1 - nm_hi);
        const float ph4 = (sh4 == -INFINITY) ? 0.0f : expf(sh4 - nm_hi);
        const float ph5 = (sh5 == -INFINITY) ? 0.0f : expf(sh5 - nm_hi);

        float sum_lo = (pl0 + pl1) + (pl4 + pl5);
        float sum_hi = (ph0 + ph1) + (ph4 + ph5);
        sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 2);
        sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 4);
        sum_lo += __shfl_xor_sync(0xFFFFFFFFu, sum_lo, 8);
        sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 2);
        sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 4);
        sum_hi += __shfl_xor_sync(0xFFFFFFFFu, sum_hi, 8);

        l_lo = l_lo * a_lo + sum_lo;
        l_hi = l_hi * a_hi + sum_hi;
        m_lo = nm_lo;
        m_hi = nm_hi;

        *(uint32_t *)&smP[warp][r_lo][c0] = fd_f32x2_to_f16x2(pl0, pl1);
        *(uint32_t *)&smP[warp][r_lo][c4] = fd_f32x2_to_f16x2(pl4, pl5);
        *(uint32_t *)&smP[warp][r_hi][c0] = fd_f32x2_to_f16x2(ph0, ph1);
        *(uint32_t *)&smP[warp][r_hi][c4] = fd_f32x2_to_f16x2(ph4, ph5);
        __syncwarp();

        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            O_reg[db][0] *= a_lo; O_reg[db][1] *= a_lo; O_reg[db][4] *= a_lo; O_reg[db][5] *= a_lo;
            O_reg[db][2] *= a_hi; O_reg[db][3] *= a_hi; O_reg[db][6] *= a_hi; O_reg[db][7] *= a_hi;
        }

        #pragma unroll
        for (uint32_t k4 = 0u; k4 < 32u; k4 += 4u) {
            const uint2 p_vec = *(const uint2 *)&smP[warp][r8][k4];
            #pragma unroll
            for (int db = 0; db < 4; ++db) {
                const uint2 v_vec = *(const uint2 *)&smV_T[(uint32_t)db * 32u + k_row][k4];
                fd_sm70_mma884(O_reg[db], p_vec.x, p_vec.y, v_vec.x, v_vec.y);
            }
        }
        __syncthreads();
    }

    const float inv_lo = 1.0f / l_lo;
    const float inv_hi = 1.0f / l_hi;
    if (valid_lo) {
        float *out_lo = O + ((size_t)(q_base + r_lo) * heads + head) * 128u;
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            const uint32_t d = (uint32_t)db * 32u;
            out_lo[d + c_base + 0u] = fd_round_bf16(O_reg[db][0] * inv_lo);
            out_lo[d + c_base + 1u] = fd_round_bf16(O_reg[db][1] * inv_lo);
            out_lo[d + c_base + 4u] = fd_round_bf16(O_reg[db][4] * inv_lo);
            out_lo[d + c_base + 5u] = fd_round_bf16(O_reg[db][5] * inv_lo);
        }
    }
    if (valid_hi) {
        float *out_hi = O + ((size_t)(q_base + r_hi) * heads + head) * 128u;
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            const uint32_t d = (uint32_t)db * 32u;
            out_hi[d + c_base + 0u] = fd_round_bf16(O_reg[db][2] * inv_hi);
            out_hi[d + c_base + 1u] = fd_round_bf16(O_reg[db][3] * inv_hi);
            out_hi[d + c_base + 4u] = fd_round_bf16(O_reg[db][6] * inv_hi);
            out_hi[d + c_base + 5u] = fd_round_bf16(O_reg[db][7] * inv_hi);
        }
    }
#endif
}

/* ---- 6.9 Native TP2 (Non-P2P Mapped-Host) Kernels ---- */

/* Sum local shared_expert + local routed experts (experts in [exp_base, exp_base+exp_count)) -> d_y */
__global__ void k_flint_tp2_moe_reduce_local(
    const float   *__restrict__ EY,
    const int32_t *__restrict__ pick,
    const float   *__restrict__ wts,
    const float   *__restrict__ shared,
    float         *__restrict__ out_y,
    uint32_t M, uint32_t hidden, uint32_t topk,
    uint32_t exp_base, uint32_t exp_count) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M || c >= hidden) return;
    float sum = shared[(size_t)r * hidden + c];
    const uint32_t base_slot = r * topk;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t e = (uint32_t)pick[base_slot + k];
        if (e >= exp_base && e < exp_base + exp_count) {
            sum = fmaf(wts[base_slot + k], EY[(size_t)(base_slot + k) * hidden + c], sum);
        }
    }
    out_y[(size_t)r * hidden + c] = sum;
}

__device__ __forceinline__ uint4 fd_pack_fp16x8(float4 a, float4 b, float inv_sc) {
    return make_uint4(
        fd_f32x2_to_f16x2(a.x * inv_sc, a.y * inv_sc),
        fd_f32x2_to_f16x2(a.z * inv_sc, a.w * inv_sc),
        fd_f32x2_to_f16x2(b.x * inv_sc, b.y * inv_sc),
        fd_f32x2_to_f16x2(b.z * inv_sc, b.w * inv_sc));
}

__device__ __forceinline__ void fd_unpack_fp16x8(uint4 pk, float sc, float4 &a, float4 &b) {
    float2 f0 = __half22float2(*(const __half2 *)&pk.x);
    float2 f1 = __half22float2(*(const __half2 *)&pk.y);
    float2 f2 = __half22float2(*(const __half2 *)&pk.z);
    float2 f3 = __half22float2(*(const __half2 *)&pk.w);
    a = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
    b = make_float4(f2.x * sc, f2.y * sc, f3.x * sc, f3.y * sc);
}

__device__ __forceinline__ void fd_unpack_bf16x8(uint4 pk, float4 &a, float4 &b) {
    a = make_float4(
        fd_bf16_to_f32((uint16_t)(pk.x & 0xFFFFu)), fd_bf16_to_f32((uint16_t)(pk.x >> 16u)),
        fd_bf16_to_f32((uint16_t)(pk.y & 0xFFFFu)), fd_bf16_to_f32((uint16_t)(pk.y >> 16u)));
    b = make_float4(
        fd_bf16_to_f32((uint16_t)(pk.z & 0xFFFFu)), fd_bf16_to_f32((uint16_t)(pk.z >> 16u)),
        fd_bf16_to_f32((uint16_t)(pk.w & 0xFFFFu)), fd_bf16_to_f32((uint16_t)(pk.w >> 16u)));
}

__device__ __forceinline__ void fd_st_release_sys_u32(volatile uint32_t *ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *ptr = val;
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint32_t fd_ld_acquire_sys_u32(volatile uint32_t *ptr) {
    uint32_t val;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
    val = *ptr;
    __threadfence_system();
#endif
    return val;
}

/* Single-CTA CUDA-Graph-safe mapped-host all-reduce + fused resid add + RMSNorm (M <= 16).
 * Round R2: 100% BIT-EXACT symmetric FP16 AR (rank==0 ? my+peer : peer+my -> Rank 0 == Rank 1!),
 * warp-per-row Phase 1 (0 __syncthreads()!), 4-slot ping-pong ring (0 pre-wait!), PTX release/acquire.sys! */
template <bool USE_FP16>
__global__ void __launch_bounds__(256) k_flint_tp2_ar_add_norm_small(
    float             *__restrict__ resid,
    const float       *__restrict__ local_y,
    const uint16_t    *__restrict__ norm_w,
    float             *__restrict__ out_x,
    float             *__restrict__ my_hbuf,
    const float       *__restrict__ peer_hbuf,
    volatile uint32_t *__restrict__ my_flag,
    volatile uint32_t *__restrict__ peer_flag,
    uint32_t          *__restrict__ d_seq,
    uint32_t M, uint32_t hidden, uint32_t slot_stride, float eps, uint32_t rank) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t seq  = *d_seq + 1u;
    const uint32_t slot = seq & 3u; /* 4-slot ring: ZERO pre-wait needed! */

    __shared__ uint4 sm_my[8][256]; /* 32 KiB: local quantized copy for symmetric Phase 2 (M<=8) */
    __shared__ float sm_my_sc[16];
    __shared__ float sm_wmax[8];

    const uint32_t h8 = hidden >> 3u; /* 256 for H=2048 */
    const uint32_t h4 = hidden >> 2u; /* 512 for H=2048 */
    float *my_slot         = my_hbuf   + (size_t)slot * slot_stride;
    const float *peer_slot = peer_hbuf + (size_t)slot * slot_stride;
    float *my_sc           = my_slot   + (slot_stride >> 1u);
    const float *peer_sc   = peer_slot + (slot_stride >> 1u);

    /* Phase 1: stream local_y -> my_hbuf (+ sm_my), DO NOT touch resid yet! */
    if (M == 1u) {
        const float4 *ly4 = (const float4 *)local_y;
        if constexpr (USE_FP16) {
            float4 b0 = make_float4(0,0,0,0), b1 = make_float4(0,0,0,0);
            float lm = 0.0f;
            if (tid < h8) {
                b0 = ly4[tid * 2u + 0u]; b1 = ly4[tid * 2u + 1u];
                lm = fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w)));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w))));
            }
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) sm_wmax[warp] = lm;
            __syncthreads();
            float amax = fmaxf(fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3])),
                               fmaxf(fmaxf(sm_wmax[4], sm_wmax[5]), fmaxf(sm_wmax[6], sm_wmax[7])));
            float sc = fd_sm70_row_scale_pow2(amax);
            if (tid == 0u) { my_sc[0] = sc; sm_my_sc[0] = sc; }
            if (tid < h8) {
                uint4 pk = fd_pack_fp16x8(b0, b1, 1.0f / sc);
                ((uint4 *)my_slot)[tid] = pk;
                sm_my[0][tid] = pk;
            }
        } else {
            for (uint32_t c8 = tid; c8 < h8; c8 += 256u) {
                ((float4 *)my_slot)[c8 * 2u + 0u] = ly4[c8 * 2u + 0u];
                ((float4 *)my_slot)[c8 * 2u + 1u] = ly4[c8 * 2u + 1u];
            }
        }
    } else {
        /* 1 warp per row: ZERO __syncthreads() across all M rows, single-read register hold! */
        for (uint32_t r = warp; r < M; r += 8u) {
            const size_t roff4 = (size_t)r * h4;
            const size_t roff8 = (size_t)r * h8;
            const float4 *ly4 = (const float4 *)local_y + roff4;
            if constexpr (USE_FP16) {
                if (h8 == 256u) {
                    float4 b0[8], b1[8];
                    float lm = 0.0f;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 8u; ++it) {
                        const uint32_t c8 = lane + it * 32u;
                        b0[it] = ly4[c8 * 2u + 0u];
                        b1[it] = ly4[c8 * 2u + 1u];
                        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(b0[it].x), fabsf(b0[it].y)), fmaxf(fabsf(b0[it].z), fabsf(b0[it].w))));
                        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(b1[it].x), fabsf(b1[it].y)), fmaxf(fabsf(b1[it].z), fabsf(b1[it].w))));
                    }
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
                    const float sc = fd_sm70_row_scale_pow2(lm);
                    const float inv = 1.0f / sc;
                    if (lane == 0u) { my_sc[r] = sc; sm_my_sc[r] = sc; }
                    #pragma unroll
                    for (uint32_t it = 0u; it < 8u; ++it) {
                        const uint32_t c8 = lane + it * 32u;
                        uint4 pk = fd_pack_fp16x8(b0[it], b1[it], inv);
                        ((uint4 *)my_slot)[roff8 + c8] = pk;
                        if (r < 8u) sm_my[r][c8] = pk;
                    }
                } else {
                    float lm = 0.0f;
                    for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                        float4 b0 = ly4[c8 * 2u + 0u], b1 = ly4[c8 * 2u + 1u];
                        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w))));
                        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w))));
                    }
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
                    const float sc = fd_sm70_row_scale_pow2(lm);
                    const float inv = 1.0f / sc;
                    if (lane == 0u) { my_sc[r] = sc; sm_my_sc[r] = sc; }
                    for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                        uint4 pk = fd_pack_fp16x8(ly4[c8 * 2u + 0u], ly4[c8 * 2u + 1u], inv);
                        ((uint4 *)my_slot)[roff8 + c8] = pk;
                    }
                }
            } else {
                for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                    ((float4 *)my_slot)[roff4 + c8 * 2u + 0u] = ly4[c8 * 2u + 0u];
                    ((float4 *)my_slot)[roff4 + c8 * 2u + 1u] = ly4[c8 * 2u + 1u];
                }
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        fd_st_release_sys_u32(my_flag, seq);
        while (fd_ld_acquire_sys_u32(peer_flag) < seq) { }
        *d_seq = seq;
    }
    __syncthreads();

    /* Phase 2: Symmetric (rank==0 ? my+peer : peer+my) + single resid RMW + fused RMSNorm */
    if (M == 1u) {
        __shared__ float sm_sum[8];
        float4 *res4 = (float4 *)resid;
        const float4 *ly4 = (const float4 *)local_y;
        const float psc = USE_FP16 ? peer_sc[0] : 1.0f;
        const float msc = USE_FP16 ? sm_my_sc[0] : 1.0f;
        float psum = 0.0f;
        float4 v0 = make_float4(0,0,0,0), v1 = make_float4(0,0,0,0);
        if (tid < h8) {
            float4 m0, m1, p0, p1;
            if constexpr (USE_FP16) {
                fd_unpack_fp16x8(sm_my[0][tid], msc, m0, m1);
                fd_unpack_fp16x8(((const uint4 *)peer_slot)[tid], psc, p0, p1);
            } else {
                m0 = ly4[tid * 2u + 0u]; m1 = ly4[tid * 2u + 1u];
                p0 = ((const float4 *)peer_slot)[tid * 2u + 0u];
                p1 = ((const float4 *)peer_slot)[tid * 2u + 1u];
            }
            float4 y0 = (rank == 0u)
                ? make_float4(m0.x + p0.x, m0.y + p0.y, m0.z + p0.z, m0.w + p0.w)
                : make_float4(p0.x + m0.x, p0.y + m0.y, p0.z + m0.z, p0.w + m0.w);
            float4 y1 = (rank == 0u)
                ? make_float4(m1.x + p1.x, m1.y + p1.y, m1.z + p1.z, m1.w + p1.w)
                : make_float4(p1.x + m1.x, p1.y + m1.y, p1.z + m1.z, p1.w + m1.w);
            float4 a0 = res4[tid * 2u + 0u], a1 = res4[tid * 2u + 1u];
            v0 = make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w);
            v1 = make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w);
            res4[tid * 2u + 0u] = v0;
            res4[tid * 2u + 1u] = v1;
            psum = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
                 + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
        }
        if (norm_w && out_x) {
            psum = fd_warp_sum(psum);
            if (lane == 0u) sm_sum[warp] = psum;
            __syncthreads();
            if (warp == 0u) {
                float s = (lane < 8u) ? sm_sum[lane] : 0.0f;
                s = fd_warp_sum_bcast(s);
                if (lane == 0u) sm_sum[0] = rsqrtf(s / (float)hidden + eps);
            }
            __syncthreads();
            const float inv = sm_sum[0];
            float4 *ox4 = (float4 *)out_x;
            if (tid < h8) {
                uint4 wp = __ldg((const uint4 *)(norm_w + tid * 8u));
                float4 w0, w1;
                fd_unpack_bf16x8(wp, w0, w1);
                ox4[tid * 2u + 0u] = make_float4(
                    fd_round_bf16(v0.x * inv * w0.x), fd_round_bf16(v0.y * inv * w0.y),
                    fd_round_bf16(v0.z * inv * w0.z), fd_round_bf16(v0.w * inv * w0.w));
                ox4[tid * 2u + 1u] = make_float4(
                    fd_round_bf16(v1.x * inv * w1.x), fd_round_bf16(v1.y * inv * w1.y),
                    fd_round_bf16(v1.z * inv * w1.z), fd_round_bf16(v1.w * inv * w1.w));
            }
        }
    } else {
        for (uint32_t r = warp; r < M; r += 8u) {
            const size_t roff4 = (size_t)r * h4;
            const size_t roff8 = (size_t)r * h8;
            float4 *res4 = (float4 *)resid + roff4;
            const float4 *ly4 = (const float4 *)local_y + roff4;
            const float psc = USE_FP16 ? peer_sc[r] : 1.0f;
            const float msc = USE_FP16 ? sm_my_sc[r] : 1.0f;
            float psum = 0.0f;
            for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                float4 m0, m1, p0, p1;
                if constexpr (USE_FP16) {
                    uint4 my_pk = (r < 8u && h8 == 256u) ? sm_my[r][c8] : ((const uint4 *)my_slot)[roff8 + c8];
                    fd_unpack_fp16x8(my_pk, msc, m0, m1);
                    fd_unpack_fp16x8(((const uint4 *)peer_slot)[roff8 + c8], psc, p0, p1);
                } else {
                    m0 = ly4[c8 * 2u + 0u]; m1 = ly4[c8 * 2u + 1u];
                    p0 = ((const float4 *)peer_slot)[roff4 + c8 * 2u + 0u];
                    p1 = ((const float4 *)peer_slot)[roff4 + c8 * 2u + 1u];
                }
                float4 y0 = (rank == 0u)
                    ? make_float4(m0.x + p0.x, m0.y + p0.y, m0.z + p0.z, m0.w + p0.w)
                    : make_float4(p0.x + m0.x, p0.y + m0.y, p0.z + m0.z, p0.w + m0.w);
                float4 y1 = (rank == 0u)
                    ? make_float4(m1.x + p1.x, m1.y + p1.y, m1.z + p1.z, m1.w + p1.w)
                    : make_float4(p1.x + m1.x, p1.y + m1.y, p1.z + m1.z, p1.w + m1.w);
                float4 a0 = res4[c8 * 2u + 0u], a1 = res4[c8 * 2u + 1u];
                float4 v0 = make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w);
                float4 v1 = make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w);
                res4[c8 * 2u + 0u] = v0;
                res4[c8 * 2u + 1u] = v1;
                psum += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
                      + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
            }
            if (norm_w && out_x) {
                const float inv = rsqrtf(fd_warp_sum_bcast(psum) / (float)hidden + eps);
                float4 *ox4 = (float4 *)out_x + roff4;
                for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                    float4 v0 = res4[c8 * 2u + 0u], v1 = res4[c8 * 2u + 1u];
                    uint4 wp = __ldg((const uint4 *)(norm_w + c8 * 8u));
                    float4 w0, w1;
                    fd_unpack_bf16x8(wp, w0, w1);
                    ox4[c8 * 2u + 0u] = make_float4(
                        fd_round_bf16(v0.x * inv * w0.x), fd_round_bf16(v0.y * inv * w0.y),
                        fd_round_bf16(v0.z * inv * w0.z), fd_round_bf16(v0.w * inv * w0.w));
                    ox4[c8 * 2u + 1u] = make_float4(
                        fd_round_bf16(v1.x * inv * w1.x), fd_round_bf16(v1.y * inv * w1.y),
                        fd_round_bf16(v1.z * inv * w1.z), fd_round_bf16(v1.w * inv * w1.w));
                }
            }
        }
    }
}

/* Fused TP2 MoE local-reduce + symmetric FP16 mapped-host AR + resid add + RMSNorm (M <= 16). */
template <bool USE_FP16>
__global__ void __launch_bounds__(256) k_flint_tp2_moe_ar_add_norm_small(
    float             *__restrict__ resid,
    const float       *__restrict__ EY,
    const int32_t     *__restrict__ pick,
    const float       *__restrict__ wts,
    const float       *__restrict__ shared,
    const uint16_t    *__restrict__ norm_w,
    float             *__restrict__ out_x,
    float             *__restrict__ my_hbuf,
    const float       *__restrict__ peer_hbuf,
    volatile uint32_t *__restrict__ my_flag,
    volatile uint32_t *__restrict__ peer_flag,
    uint32_t          *__restrict__ d_seq,
    uint32_t M, uint32_t hidden, uint32_t topk,
    uint32_t exp_base, uint32_t exp_count,
    uint32_t slot_stride, float eps, uint32_t rank) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t seq  = *d_seq + 1u;
    const uint32_t slot = seq & 3u;

    __shared__ uint4    sm_my[8][256]; /* 32 KiB */
    __shared__ float    sm_my_sc[16];
    __shared__ uint32_t sm_cnt[16];
    __shared__ uint32_t sm_slot[16][8];
    __shared__ float    sm_wt[16][8];
    __shared__ float    sm_wmax[8];

    if (tid < M) {
        const uint32_t base = tid * topk;
        uint32_t cnt = 0u;
        for (uint32_t k = 0u; k < topk; ++k) {
            const uint32_t e = (uint32_t)pick[base + k];
            if (e >= exp_base && e < exp_base + exp_count) {
                sm_slot[tid][cnt] = base + k;
                sm_wt[tid][cnt]   = wts[base + k];
                ++cnt;
            }
        }
        sm_cnt[tid] = cnt;
    }
    __syncthreads();

    const uint32_t h8 = hidden >> 3u;
    const uint32_t h4 = hidden >> 2u;
    float *my_slot         = my_hbuf   + (size_t)slot * slot_stride;
    const float *peer_slot = peer_hbuf + (size_t)slot * slot_stride;
    float *my_sc           = my_slot   + (slot_stride >> 1u);
    const float *peer_sc   = peer_slot + (slot_stride >> 1u);

    /* Phase 1: fuse local MoE sum -> my_hbuf (+ sm_my), DO NOT touch resid! */
    if (M == 1u) {
        const uint32_t cnt = sm_cnt[0];
        const float4 *sh4 = (const float4 *)shared;
        float4 s0 = make_float4(0,0,0,0), s1 = make_float4(0,0,0,0);
        float lm = 0.0f;
        if (tid < h8) {
            s0 = sh4[tid * 2u + 0u]; s1 = sh4[tid * 2u + 1u];
            for (uint32_t j = 0u; j < cnt; ++j) {
                const float w = sm_wt[0][j];
                const float4 *ey4 = (const float4 *)EY + (size_t)sm_slot[0][j] * h4;
                float4 e0 = ey4[tid * 2u + 0u], e1 = ey4[tid * 2u + 1u];
                s0.x = fmaf(w, e0.x, s0.x); s0.y = fmaf(w, e0.y, s0.y);
                s0.z = fmaf(w, e0.z, s0.z); s0.w = fmaf(w, e0.w, s0.w);
                s1.x = fmaf(w, e1.x, s1.x); s1.y = fmaf(w, e1.y, s1.y);
                s1.z = fmaf(w, e1.z, s1.z); s1.w = fmaf(w, e1.w, s1.w);
            }
            lm = fmaxf(fmaxf(fabsf(s0.x), fabsf(s0.y)), fmaxf(fabsf(s0.z), fabsf(s0.w)));
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(s1.x), fabsf(s1.y)), fmaxf(fabsf(s1.z), fabsf(s1.w))));
        }
        if constexpr (USE_FP16) {
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
            lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
            if (lane == 0u) sm_wmax[warp] = lm;
            __syncthreads();
            float amax = fmaxf(fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3])),
                               fmaxf(fmaxf(sm_wmax[4], sm_wmax[5]), fmaxf(sm_wmax[6], sm_wmax[7])));
            float sc = fd_sm70_row_scale_pow2(amax);
            if (tid == 0u) { my_sc[0] = sc; sm_my_sc[0] = sc; }
            if (tid < h8) {
                uint4 pk = fd_pack_fp16x8(s0, s1, 1.0f / sc);
                ((uint4 *)my_slot)[tid] = pk;
                sm_my[0][tid] = pk;
            }
        } else {
            if (tid < h8) {
                ((float4 *)my_slot)[tid * 2u + 0u] = s0;
                ((float4 *)my_slot)[tid * 2u + 1u] = s1;
            }
        }
    } else {
        /* 1 warp per row: single-read register hold of MoE sum (0 __syncthreads(), 0 EY re-reads!) */
        for (uint32_t r = warp; r < M; r += 8u) {
            const size_t roff4 = (size_t)r * h4;
            const size_t roff8 = (size_t)r * h8;
            const uint32_t cnt = sm_cnt[r];
            const float4 *sh4  = (const float4 *)shared + roff4;
            if constexpr (USE_FP16) {
                if (h8 == 256u) {
                    float4 s0[8], s1[8];
                    float lm = 0.0f;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 8u; ++it) {
                        const uint32_t c8 = lane + it * 32u;
                        float4 a0 = sh4[c8 * 2u + 0u], a1 = sh4[c8 * 2u + 1u];
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            const float w = sm_wt[r][j];
                            const float4 *ey4 = (const float4 *)EY + (size_t)sm_slot[r][j] * h4;
                            float4 e0 = ey4[c8 * 2u + 0u], e1 = ey4[c8 * 2u + 1u];
                            a0.x = fmaf(w, e0.x, a0.x); a0.y = fmaf(w, e0.y, a0.y);
                            a0.z = fmaf(w, e0.z, a0.z); a0.w = fmaf(w, e0.w, a0.w);
                            a1.x = fmaf(w, e1.x, a1.x); a1.y = fmaf(w, e1.y, a1.y);
                            a1.z = fmaf(w, e1.z, a1.z); a1.w = fmaf(w, e1.w, a1.w);
                        }
                        s0[it] = a0; s1[it] = a1;
                        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
                        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
                    }
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
                    lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
                    const float sc = fd_sm70_row_scale_pow2(lm);
                    const float inv = 1.0f / sc;
                    if (lane == 0u) { my_sc[r] = sc; sm_my_sc[r] = sc; }
                    #pragma unroll
                    for (uint32_t it = 0u; it < 8u; ++it) {
                        const uint32_t c8 = lane + it * 32u;
                        uint4 pk = fd_pack_fp16x8(s0[it], s1[it], inv);
                        ((uint4 *)my_slot)[roff8 + c8] = pk;
                        if (r < 8u) sm_my[r][c8] = pk;
                    }
                } else {
                    if (lane == 0u) { my_sc[r] = 1.0f; sm_my_sc[r] = 1.0f; }
                    for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                        float4 a0 = sh4[c8 * 2u + 0u], a1 = sh4[c8 * 2u + 1u];
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            const float w = sm_wt[r][j];
                            const float4 *ey4 = (const float4 *)EY + (size_t)sm_slot[r][j] * h4;
                            float4 e0 = ey4[c8 * 2u + 0u], e1 = ey4[c8 * 2u + 1u];
                            a0.x = fmaf(w, e0.x, a0.x); a0.y = fmaf(w, e0.y, a0.y);
                            a0.z = fmaf(w, e0.z, a0.z); a0.w = fmaf(w, e0.w, a0.w);
                            a1.x = fmaf(w, e1.x, a1.x); a1.y = fmaf(w, e1.y, a1.y);
                            a1.z = fmaf(w, e1.z, a1.z); a1.w = fmaf(w, e1.w, a1.w);
                        }
                        ((uint4 *)my_slot)[roff8 + c8] = fd_pack_fp16x8(a0, a1, 1.0f);
                    }
                }
            } else {
                for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                    float4 a0 = sh4[c8 * 2u + 0u], a1 = sh4[c8 * 2u + 1u];
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const float w = sm_wt[r][j];
                        const float4 *ey4 = (const float4 *)EY + (size_t)sm_slot[r][j] * h4;
                        float4 e0 = ey4[c8 * 2u + 0u], e1 = ey4[c8 * 2u + 1u];
                        a0.x = fmaf(w, e0.x, a0.x); a0.y = fmaf(w, e0.y, a0.y);
                        a0.z = fmaf(w, e0.z, a0.z); a0.w = fmaf(w, e0.w, a0.w);
                        a1.x = fmaf(w, e1.x, a1.x); a1.y = fmaf(w, e1.y, a1.y);
                        a1.z = fmaf(w, e1.z, a1.z); a1.w = fmaf(w, e1.w, a1.w);
                    }
                    ((float4 *)my_slot)[roff4 + c8 * 2u + 0u] = a0;
                    ((float4 *)my_slot)[roff4 + c8 * 2u + 1u] = a1;
                }
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        fd_st_release_sys_u32(my_flag, seq);
        while (fd_ld_acquire_sys_u32(peer_flag) < seq) { }
        *d_seq = seq;
    }
    __syncthreads();

    /* Phase 2: Symmetric (rank==0 ? my+peer : peer+my) + single resid RMW + fused RMSNorm */
    if (M == 1u) {
        __shared__ float sm_sum[8];
        float4 *res4 = (float4 *)resid;
        const float psc = USE_FP16 ? peer_sc[0] : 1.0f;
        const float msc = USE_FP16 ? sm_my_sc[0] : 1.0f;
        float psum = 0.0f;
        float4 v0 = make_float4(0,0,0,0), v1 = make_float4(0,0,0,0);
        if (tid < h8) {
            float4 m0, m1, p0, p1;
            if constexpr (USE_FP16) {
                fd_unpack_fp16x8(sm_my[0][tid], msc, m0, m1);
                fd_unpack_fp16x8(((const uint4 *)peer_slot)[tid], psc, p0, p1);
            } else {
                m0 = ((const float4 *)my_slot)[tid * 2u + 0u];
                m1 = ((const float4 *)my_slot)[tid * 2u + 1u];
                p0 = ((const float4 *)peer_slot)[tid * 2u + 0u];
                p1 = ((const float4 *)peer_slot)[tid * 2u + 1u];
            }
            float4 y0 = (rank == 0u)
                ? make_float4(m0.x + p0.x, m0.y + p0.y, m0.z + p0.z, m0.w + p0.w)
                : make_float4(p0.x + m0.x, p0.y + m0.y, p0.z + m0.z, p0.w + m0.w);
            float4 y1 = (rank == 0u)
                ? make_float4(m1.x + p1.x, m1.y + p1.y, m1.z + p1.z, m1.w + p1.w)
                : make_float4(p1.x + m1.x, p1.y + m1.y, p1.z + m1.z, p1.w + m1.w);
            float4 a0 = res4[tid * 2u + 0u], a1 = res4[tid * 2u + 1u];
            v0 = make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w);
            v1 = make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w);
            res4[tid * 2u + 0u] = v0;
            res4[tid * 2u + 1u] = v1;
            psum = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
                 + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
        }
        if (norm_w && out_x) {
            psum = fd_warp_sum(psum);
            if (lane == 0u) sm_sum[warp] = psum;
            __syncthreads();
            if (warp == 0u) {
                float s = (lane < 8u) ? sm_sum[lane] : 0.0f;
                s = fd_warp_sum_bcast(s);
                if (lane == 0u) sm_sum[0] = rsqrtf(s / (float)hidden + eps);
            }
            __syncthreads();
            const float inv = sm_sum[0];
            float4 *ox4 = (float4 *)out_x;
            if (tid < h8) {
                uint4 wp = __ldg((const uint4 *)(norm_w + tid * 8u));
                float4 w0, w1;
                fd_unpack_bf16x8(wp, w0, w1);
                ox4[tid * 2u + 0u] = make_float4(
                    fd_round_bf16(v0.x * inv * w0.x), fd_round_bf16(v0.y * inv * w0.y),
                    fd_round_bf16(v0.z * inv * w0.z), fd_round_bf16(v0.w * inv * w0.w));
                ox4[tid * 2u + 1u] = make_float4(
                    fd_round_bf16(v1.x * inv * w1.x), fd_round_bf16(v1.y * inv * w1.y),
                    fd_round_bf16(v1.z * inv * w1.z), fd_round_bf16(v1.w * inv * w1.w));
            }
        }
    } else {
        for (uint32_t r = warp; r < M; r += 8u) {
            const size_t roff4 = (size_t)r * h4;
            const size_t roff8 = (size_t)r * h8;
            float4 *res4 = (float4 *)resid + roff4;
            const float psc = USE_FP16 ? peer_sc[r] : 1.0f;
            const float msc = USE_FP16 ? sm_my_sc[r] : 1.0f;
            float psum = 0.0f;
            for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                float4 m0, m1, p0, p1;
                if constexpr (USE_FP16) {
                    uint4 my_pk = (r < 8u && h8 == 256u) ? sm_my[r][c8] : ((const uint4 *)my_slot)[roff8 + c8];
                    fd_unpack_fp16x8(my_pk, msc, m0, m1);
                    fd_unpack_fp16x8(((const uint4 *)peer_slot)[roff8 + c8], psc, p0, p1);
                } else {
                    m0 = ((const float4 *)my_slot)[roff4 + c8 * 2u + 0u];
                    m1 = ((const float4 *)my_slot)[roff4 + c8 * 2u + 1u];
                    p0 = ((const float4 *)peer_slot)[roff4 + c8 * 2u + 0u];
                    p1 = ((const float4 *)peer_slot)[roff4 + c8 * 2u + 1u];
                }
                float4 y0 = (rank == 0u)
                    ? make_float4(m0.x + p0.x, m0.y + p0.y, m0.z + p0.z, m0.w + p0.w)
                    : make_float4(p0.x + m0.x, p0.y + m0.y, p0.z + m0.z, p0.w + m0.w);
                float4 y1 = (rank == 0u)
                    ? make_float4(m1.x + p1.x, m1.y + p1.y, m1.z + p1.z, m1.w + p1.w)
                    : make_float4(p1.x + m1.x, p1.y + m1.y, p1.z + m1.z, p1.w + m1.w);
                float4 a0 = res4[c8 * 2u + 0u], a1 = res4[c8 * 2u + 1u];
                float4 v0 = make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w);
                float4 v1 = make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w);
                res4[c8 * 2u + 0u] = v0;
                res4[c8 * 2u + 1u] = v1;
                psum += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
                      + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
            }
            if (norm_w && out_x) {
                const float inv = rsqrtf(fd_warp_sum_bcast(psum) / (float)hidden + eps);
                float4 *ox4 = (float4 *)out_x + roff4;
                for (uint32_t c8 = lane; c8 < h8; c8 += 32u) {
                    float4 v0 = res4[c8 * 2u + 0u], v1 = res4[c8 * 2u + 1u];
                    uint4 wp = __ldg((const uint4 *)(norm_w + c8 * 8u));
                    float4 w0, w1;
                    fd_unpack_bf16x8(wp, w0, w1);
                    ox4[c8 * 2u + 0u] = make_float4(
                        fd_round_bf16(v0.x * inv * w0.x), fd_round_bf16(v0.y * inv * w0.y),
                        fd_round_bf16(v0.z * inv * w0.z), fd_round_bf16(v0.w * inv * w0.w));
                    ox4[c8 * 2u + 1u] = make_float4(
                        fd_round_bf16(v1.x * inv * w1.x), fd_round_bf16(v1.y * inv * w1.y),
                        fd_round_bf16(v1.z * inv * w1.z), fd_round_bf16(v1.w * inv * w1.w));
                }
            }
        }
    }
}

/* Multi-CTA mapped-host all-reduce helpers for large prefill (M > 16, 4-slot ring!) */
__global__ void k_flint_tp2_ar_pre_wait(
    volatile uint32_t *__restrict__ peer_flag,
    uint32_t          *__restrict__ d_seq) {
    uint32_t seq = *d_seq + 1u;
    (void)peer_flag; /* 4-slot ring guarantees slot(seq) was freed >= 2 barriers ago! */
    *d_seq = seq;
}

template <bool USE_FP16>
__global__ void __launch_bounds__(256) k_flint_tp2_ar_write_large(
    const float *__restrict__ local_y,
    float       *__restrict__ my_hbuf,
    const uint32_t *__restrict__ d_seq,
    uint32_t M, uint32_t hidden, uint32_t slot_stride) {
    const uint32_t slot = (*d_seq) & 3u;
    float *my_slot = my_hbuf + (size_t)slot * slot_stride;
    if constexpr (USE_FP16) {
        const uint32_t r = blockIdx.x;
        if (r >= M) return;
        const uint32_t tid = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t h8 = hidden >> 3u;
        const uint32_t h4 = hidden >> 2u;
        const float4 *src4 = (const float4 *)local_y + (size_t)r * h4;
        uint4 *dst8 = (uint4 *)my_slot + (size_t)r * h8;
        float *my_sc = my_slot + (slot_stride >> 1u);
        __shared__ float sm_wmax[8];
        float4 b0 = make_float4(0,0,0,0), b1 = make_float4(0,0,0,0);
        float lm = 0.0f;
        if (tid < h8) {
            b0 = src4[tid * 2u + 0u];
            b1 = src4[tid * 2u + 1u];
            lm = fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w)));
            lm = fmaxf(lm, fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w))));
        }
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 16));
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 8));
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 4));
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 2));
        lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, 1));
        if (lane == 0u) sm_wmax[warp] = lm;
        __syncthreads();
        float amax = fmaxf(fmaxf(fmaxf(sm_wmax[0], sm_wmax[1]), fmaxf(sm_wmax[2], sm_wmax[3])),
                           fmaxf(fmaxf(sm_wmax[4], sm_wmax[5]), fmaxf(sm_wmax[6], sm_wmax[7])));
        float sc = fd_sm70_row_scale_pow2(amax);
        if (tid == 0u) my_sc[r] = sc;
        if (tid < h8) dst8[tid] = fd_pack_fp16x8(b0, b1, 1.0f / sc);
    } else {
        float4 *dst4 = (float4 *)my_slot;
        const float4 *src4 = (const float4 *)local_y;
        const uint32_t n4 = (M * hidden) >> 2u;
        const uint32_t stride = gridDim.x * blockDim.x;
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
            dst4[i] = src4[i];
        }
    }
    __threadfence_system();
}

__global__ void k_flint_tp2_ar_post_signal(
    volatile uint32_t *__restrict__ my_flag,
    volatile uint32_t *__restrict__ peer_flag,
    const uint32_t    *__restrict__ d_seq) {
    const uint32_t seq = *d_seq;
    fd_st_release_sys_u32(my_flag, seq);
    while (fd_ld_acquire_sys_u32(peer_flag) < seq) { }
}

template <bool USE_FP16>
__global__ void __launch_bounds__(256) k_flint_tp2_ar_add_norm_large(
    float          *__restrict__ resid,
    const float    *__restrict__ local_y,
    const float    *__restrict__ my_hbuf,
    const float    *__restrict__ peer_hbuf,
    const uint32_t *__restrict__ d_seq,
    const uint16_t *__restrict__ norm_w,
    float          *__restrict__ out_x,
    uint32_t hidden, uint32_t slot_stride, float eps, uint32_t rank) {
    const uint32_t r    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = (*d_seq) & 3u;

    const uint32_t h8 = hidden >> 3u;
    const uint32_t h4 = hidden >> 2u;
    const size_t roff4 = (size_t)r * h4;
    const size_t roff8 = (size_t)r * h8;
    float4 *res4 = (float4 *)resid + roff4;
    const float4 *ly4 = (const float4 *)local_y + roff4;
    const float *my_slot   = my_hbuf   + (size_t)slot * slot_stride;
    const float *peer_slot = peer_hbuf + (size_t)slot * slot_stride;
    const float msc = USE_FP16 ? (my_slot   + (slot_stride >> 1u))[r] : 1.0f;
    const float psc = USE_FP16 ? (peer_slot + (slot_stride >> 1u))[r] : 1.0f;

    float psum = 0.0f;
    float4 v0 = make_float4(0,0,0,0), v1 = make_float4(0,0,0,0);
    if (tid < h8) {
        float4 m0, m1, p0, p1;
        if constexpr (USE_FP16) {
            fd_unpack_fp16x8(fd_pack_fp16x8(ly4[tid * 2u + 0u], ly4[tid * 2u + 1u], 1.0f / msc), msc, m0, m1);
            fd_unpack_fp16x8(((const uint4 *)peer_slot)[roff8 + tid], psc, p0, p1);
        } else {
            m0 = ly4[tid * 2u + 0u]; m1 = ly4[tid * 2u + 1u];
            p0 = ((const float4 *)peer_slot)[roff4 + tid * 2u + 0u];
            p1 = ((const float4 *)peer_slot)[roff4 + tid * 2u + 1u];
        }
        float4 y0 = (rank == 0u)
            ? make_float4(m0.x + p0.x, m0.y + p0.y, m0.z + p0.z, m0.w + p0.w)
            : make_float4(p0.x + m0.x, p0.y + m0.y, p0.z + m0.z, p0.w + m0.w);
        float4 y1 = (rank == 0u)
            ? make_float4(m1.x + p1.x, m1.y + p1.y, m1.z + p1.z, m1.w + p1.w)
            : make_float4(p1.x + m1.x, p1.y + m1.y, p1.z + m1.z, p1.w + m1.w);
        float4 a0 = res4[tid * 2u + 0u], a1 = res4[tid * 2u + 1u];
        v0 = make_float4(a0.x + y0.x, a0.y + y0.y, a0.z + y0.z, a0.w + y0.w);
        v1 = make_float4(a1.x + y1.x, a1.y + y1.y, a1.z + y1.z, a1.w + y1.w);
        res4[tid * 2u + 0u] = v0;
        res4[tid * 2u + 1u] = v1;
        psum = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
             + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    }
    if (!norm_w || !out_x) return;

    __shared__ float sm_sum[8];
    psum = fd_warp_sum(psum);
    if (lane == 0u) sm_sum[warp] = psum;
    __syncthreads();
    if (warp == 0u) {
        float s = (lane < 8u) ? sm_sum[lane] : 0.0f;
        s = fd_warp_sum_bcast(s);
        if (lane == 0u) sm_sum[0] = rsqrtf(s / (float)hidden + eps);
    }
    __syncthreads();
    const float inv = sm_sum[0];
    float4 *ox4 = (float4 *)out_x + roff4;
    if (tid < h8) {
        uint4 wp = __ldg((const uint4 *)(norm_w + tid * 8u));
        float4 w0, w1;
        fd_unpack_bf16x8(wp, w0, w1);
        ox4[tid * 2u + 0u] = make_float4(
            fd_round_bf16(v0.x * inv * w0.x), fd_round_bf16(v0.y * inv * w0.y),
            fd_round_bf16(v0.z * inv * w0.z), fd_round_bf16(v0.w * inv * w0.w));
        ox4[tid * 2u + 1u] = make_float4(
            fd_round_bf16(v1.x * inv * w1.x), fd_round_bf16(v1.y * inv * w1.y),
            fd_round_bf16(v1.z * inv * w1.z), fd_round_bf16(v1.w * inv * w1.w));
    }
}

__global__ void k_flint_argmax_f32_val(
    const float *__restrict__ logits,
    uint32_t    *__restrict__ out_ids,
    float       *__restrict__ out_vals,
    uint32_t vocab_local, uint32_t vocab_offset) {
    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;
    const float *L = logits + (size_t)row * vocab_local;

    float best = -INFINITY;
    uint32_t bid = 0xFFFFFFFFu;
    for (uint32_t i = t; i < vocab_local; i += blockDim.x) {
        float v = L[i];
        uint32_t gid = vocab_offset + i;
        if (v > best || (v == best && gid < bid)) { best = v; bid = gid; }
    }
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > best || (ov == best && oi < bid)) { best = ov; bid = oi; }
    }
    if (lane == 0u) { s_val[warp] = best; s_idx[warp] = bid; }
    __syncthreads();
    if (warp == 0u) {
        best = s_val[lane];
        bid = s_idx[lane];
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            if (ov > best || (ov == best && oi < bid)) { best = ov; bid = oi; }
        }
        if (lane == 0u) {
            out_ids[row] = (bid == 0xFFFFFFFFu) ? vocab_offset : bid;
            if (out_vals) out_vals[row] = best;
        }
    }
}

/* =========================================================================
 * C++ Dispatch Wrappers
 * ========================================================================= */

extern "C" {

static void launch_flint_linear_sm70_impl(
    const flint_linear_t *lin,
    const float *X, float *Out,
    uint32_t M, cudaStream_t stream,
    const float *pre_xsc, const float *pre_xinv) {
    const uint32_t N = lin->rows;
    const uint32_t K = lin->cols;
    if (lin->tier == 5u /* NVFP4 */) {
        const float s0 = lin->scale2_host[0];
        const float s1 = (lin->num_slices >= 2u) ? lin->scale2_host[1] : s0;
        const float s2 = (lin->num_slices >= 3u) ? lin->scale2_host[2] : s1;
        const uint32_t e0 = (lin->num_slices >= 2u) ? lin->slice_ends[0] : N;
        const uint32_t e1 = (lin->num_slices >= 3u) ? lin->slice_ends[1] : N;
        if (M == 1u) {
            if (N > 1024u) {
                k_flint_sm70_nvfp4_simt<1, 2048, 8><<<(N + 7u) / 8u, 256, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, 1u, N, K);
            } else {
                k_flint_sm70_nvfp4_simt<1, 2048, 4><<<(N + 3u) / 4u, 128, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, 1u, N, K);
            }
        } else if (M <= 8u) {
            int dev = 0;
            cudaGetDevice(&dev);
            float    *sk_part = (dev >= 0 && dev < 8) ? g_sm70_sk_part[dev] : nullptr;
            uint32_t *sk_bar  = (dev >= 0 && dev < 8) ? g_sm70_sk_bar[dev]  : nullptr;
            const uint32_t tiles = (N + 31u) / 32u;
            uint32_t sk = 1u;
            if (!g_flint_no_sk && N <= 2560u && sk_part && sk_bar) {
                if (tiles <= 16u)      sk = 8u;
                else if (tiles <= 32u) sk = 4u;
                else if (tiles <= 80u) sk = 2u;
                while (sk > 1u && (K % (sk * 256u)) != 0u) sk >>= 1u;
            }
            k_flint_sm70_nvfp4_mma884_m8_sk<<<dim3(tiles, sk), 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K,
                pre_xsc, pre_xinv, sk_part, sk_bar);
        } else if (M <= 16u) {
            k_flint_sm70_nvfp4_wmma_m16<<<(N + 31u) / 32u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
        } else if (M >= 128u && N >= 1024u) {
            dim3 grid((N + 127u) / 128u, (M + 63u) / 64u);
            k_flint_sm70_nvfp4_wmma_m64<128u><<<grid, 256, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K,
                pre_xsc, pre_xinv);
        } else {
            dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
            k_flint_sm70_nvfp4_wmma_m64<64u><<<grid, 256, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K,
                pre_xsc, pre_xinv);
        }
    } else if (lin->tier == 20u /* E2M3 */) {
        if (M == 1u) {
            k_flint_e2m3_decode<1><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 4u) {
            k_flint_e2m3_decode<4><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 8u) {
            k_flint_e2m3_decode<8><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 16u) {
            k_flint_e2m3_decode<16><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else {
            dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
            k_flint_sm70_e2m3_wmma_m64<<<grid, 256, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        }
    }
}

void launch_flint_linear(
    const flint_linear_t *lin,
    const float *X, float *Out,
    uint32_t M, cudaStream_t stream) {
    const uint32_t N = lin->rows;
    const uint32_t K = lin->cols;
    if (flint_is_sm70()) {
        launch_flint_linear_sm70_impl(lin, X, Out, M, stream, nullptr, nullptr);
        return;
    }
    if (lin->tier == 5u /* NVFP4 */) {
        const float s0 = lin->scale2_host[0];
        const float s1 = (lin->num_slices >= 2u) ? lin->scale2_host[1] : s0;
        const float s2 = (lin->num_slices >= 3u) ? lin->scale2_host[2] : s1;
        const uint32_t e0 = (lin->num_slices >= 2u) ? lin->slice_ends[0] : N;
        const uint32_t e1 = (lin->num_slices >= 3u) ? lin->slice_ends[1] : N;
        if (M == 1u) {
            k_flint_nvfp4_decode_m1<<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, N, K);
        } else if (M <= 16u) {
            if (N <= 2048u) {
                k_flint_nvfp4_m16_bn32_4w<<<(N + 31u) / 32u, 128, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
            } else {
                k_flint_nvfp4_m16_regonly<<<(N + 63u) / 64u, 128, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
            }
        } else {
            if (M >= 64u && N >= 128u) {
                dim3 grid((N + 127u) / 128u, (M + 127u) / 128u);
                k_flint_nvfp4_prefill_bf16_128x128<<<grid, 256, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
            } else {
                dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
                k_flint_nvfp4_prefill_mma<<<grid, 128, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
            }
        }
    } else if (lin->tier == 20u /* E2M3 */) {
        if (M == 1u) {
            k_flint_e2m3_decode<1><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 4u) {
            k_flint_e2m3_decode<4><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 8u) {
            k_flint_e2m3_decode<8><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 16u) {
            k_flint_e2m3_decode<16><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else {
            dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
            k_flint_e2m3_prefill_mma<<<grid, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        }
    }
}

void launch_flint_bf16_linear(
    const float *X, const uint16_t *W, float *Out,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (flint_is_sm70()) {
        if (M == 1u) {
            k_flint_bf16_gemv_m1<<<(N + 3u) / 4u, 128, 0, stream>>>(X, W, Out, N, K);
        } else if (M <= 8u && K == 2048u) {
            cudaMemsetAsync(Out, 0, (size_t)M * N * sizeof(float), stream);
            dim3 g((N + 31u) / 32u, 8u);
            k_flint_sm70_bf16_mma884_m8_sk<<<g, 128, 0, stream>>>(X, W, Out, M, N, K);
        } else if (M <= 4u) {
            k_flint_sm70_bf16_gemv_m<4, 512><<<(N + 3u) / 4u, 128, 0, stream>>>(X, W, Out, M, N, K);
        } else if (M <= 8u) {
            k_flint_sm70_bf16_gemv_m<8, 512><<<(N + 3u) / 4u, 128, 0, stream>>>(X, W, Out, M, N, K);
        } else if (M <= 16u && N <= 1024u) {
            k_flint_sm70_bf16_gemv_m<16, 256><<<(N + 3u) / 4u, 128, 0, stream>>>(X, W, Out, M, N, K);
        } else if (M <= 16u) {
            dim3 grid((N + 63u) / 64u, 1u);
            k_flint_sm70_bf16_wmma<16, 4><<<grid, 128, 0, stream>>>(X, W, Out, M, N, K);
        } else {
            dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
            k_flint_sm70_bf16_wmma<64, 8><<<grid, 256, 0, stream>>>(X, W, Out, M, N, K);
        }
        return;
    }
    if (M == 1u) {
        k_flint_bf16_gemv_m1<<<(N + 3u) / 4u, 128, 0, stream>>>(X, W, Out, N, K);
    } else if (M <= 8u && N <= 512u && (K & 255u) == 0u) {
        k_flint_bf16_m16_bn8_splitk<<<(N + 1u) / 2u, 64, 0, stream>>>(X, W, Out, M, N, K);
    } else if (M <= 16u) {
        k_flint_bf16_m16_regonly<<<(N + 63u) / 64u, 128, 0, stream>>>(X, W, Out, M, N, K);
    } else {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        k_flint_bf16_gemm_mma<<<grid, 128, 0, stream>>>(X, W, Out, M, N, K);
    }
}

/* =========================================================================
 * SiOQ v0.8 .sioq-kv Snapshot Pack/Unpack Kernel (Single-Launch GPU Gather/Scatter)
 * Copies all 35 active SWA ring segments + 14 global NoPE head-major slices
 * between GPU seat_kv and contiguous mapped pinned staging buffer in < 0.6 ms!
 * ========================================================================= */
typedef struct {
    uint64_t seat_off;
    uint64_t snap_off;
    uint32_t n_bytes;
    uint32_t pad;
} flint_kv_xfer_t;

__global__ void k_flint_kv_xfer_regions(
    uint8_t *__restrict__ seat_base,
    uint8_t *__restrict__ snap_base,
    const flint_kv_xfer_t *__restrict__ xfers,
    uint32_t n_xfers,
    int to_snap /* 1 = pack seat->snap, 0 = unpack snap->seat */) {
    const uint32_t idx = blockIdx.x;
    if (idx >= n_xfers) return;
    const flint_kv_xfer_t x = xfers[idx];
    const uint8_t *src = to_snap ? (seat_base + x.seat_off) : (snap_base + x.snap_off);
    uint8_t       *dst = to_snap ? (snap_base + x.snap_off) : (seat_base + x.seat_off);
    const uint32_t n = x.n_bytes;
    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    /* Fast uint4 path when both pointers are 16B aligned */
    if ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u) {
        const uint32_t n16 = n >> 4u;
        const uint4 *s4 = (const uint4 *)src;
        uint4       *d4 = (uint4 *)dst;
        for (uint32_t i = tid; i < n16; i += bdim) d4[i] = s4[i];
        const uint32_t tail = n16 << 4u;
        for (uint32_t i = tail + tid; i < n; i += bdim) dst[i] = src[i];
    } else if ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u) {
        const uint32_t n8 = n >> 3u;
        const uint64_t *s8 = (const uint64_t *)src;
        uint64_t       *d8 = (uint64_t *)dst;
        for (uint32_t i = tid; i < n8; i += bdim) d8[i] = s8[i];
        const uint32_t tail = n8 << 3u;
        for (uint32_t i = tail + tid; i < n; i += bdim) dst[i] = src[i];
    } else {
        for (uint32_t i = tid; i < n; i += bdim) dst[i] = src[i];
    }
}

} /* extern "C" */
