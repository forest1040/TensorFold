// FP4 (E2M1) and FP8 (E4M3) codes widened to bf16 pairs on the bf16x2 FMA, and one E4M3 scale to float.
#pragma once

#include <cuda_fp8.h>
#include <stdint.h>

// -Dnative-fp-decode (TF_NATIVE_FP_DECODE): PTX ISA 9.2's one-instruction FP4/FP8 pair decode, sm_120 family targets.
#if defined(TF_NATIVE_FP_DECODE) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1302)
#error "-Dnative-fp-decode needs nvcc 13.2 or newer (PTX ISA 9.2's cvt.rn.bf16x2.e2m1x2 and .e4m3x2)"
#endif
#if defined(TF_NATIVE_FP_DECODE) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200
#define TF_FP_NATIVE 1
#else
#define TF_FP_NATIVE 0
#endif

namespace tf_common {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ uint16_t f32_to_bf16_rn_sm70(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}
// Fast exact branchless power-of-two rebias for E2M1/E4M3/E2M3 -> BF16x2 (all low 16 mantissa bits are 0).
__device__ __forceinline__ uint32_t bf16x2_rebias_sm70(uint32_t t, float pow2) {
    float f0, f1;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(f0) : "f"(__uint_as_float((t & 0xFFFFu) << 16)), "f"(pow2));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(f1) : "f"(__uint_as_float(t & 0xFFFF0000u)), "f"(pow2));
    return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
}
// Fast exact 3-op E2M1 nibble (bits [3:0]) -> FP32 on sm_70 (exact for normal, subnormal 0.5, and +-0).
__device__ __forceinline__ float e2m1_f32_sm70(uint32_t nib) {
    const uint32_t u = ((nib & 8u) << 28) | ((nib & 7u) << 22);
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(__uint_as_float(u)), "f"(0x1p126f));
    return r;
}
// Fast exact 3-op E4M3FN byte -> FP32 on sm_70 (exact 0-ULP on all 254 non-NaN values including subnormals).
__device__ __forceinline__ float e4m3_f32_sm70(uint32_t b) {
    const uint32_t u = ((b & 0x80u) << 24) | ((b & 0x7Fu) << 20);
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(__uint_as_float(u)), "f"(0x1p120f));
    return r;
}
__device__ __forceinline__ uint32_t bf16x2_mul_sm70(uint32_t a, uint32_t b) {
    float a0 = __uint_as_float((a & 0xFFFFu) << 16);
    float a1 = __uint_as_float(a & 0xFFFF0000u);
    float b0 = __uint_as_float((b & 0xFFFFu) << 16);
    float b1 = __uint_as_float(b & 0xFFFF0000u);
    return static_cast<uint32_t>(f32_to_bf16_rn_sm70(a0 * b0)) |
           (static_cast<uint32_t>(f32_to_bf16_rn_sm70(a1 * b1)) << 16);
}
// Exact single-instruction FP16x2 decoders on sm_70 (mul.rn.f16x2 without .ftz preserves subnormals).
// E2M1 pair (bits s..s+3 of each 16-bit half of w) -> exact fp16x2 (all 16 codes, 0 ULP).
__device__ __forceinline__ uint32_t fp4pair_h2_sm70(uint32_t w, int s) {
    const uint32_t v = w >> s;
    const uint32_t t = ((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12);
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x74007400u));
    return r;
}
// E2M1 pair + 2-bit refinement -> exact OCP FP6 E2M3 -> fp16x2 on sm_70 (0-ULP across all 64 codes, zero gaps in [-6.5, +6.5]).
__device__ __forceinline__ uint32_t fp4pair_plus2b_h2_sm70(uint32_t w, uint32_t ref16, int s) {
    const uint32_t v = w >> s;
    const uint32_t sh2 = s >> 1;
    const uint32_t rv = ((ref16 >> sh2) & 0x3u) | (((ref16 >> (8 + sh2)) & 0x3u) << 16);
    const uint32_t mag = v & 0x00070007u;
    const uint32_t nz = (mag | (mag >> 1) | (mag >> 2)) & 0x00010001u;
    const uint32_t z = nz ^ 0x00010001u;
    const uint32_t e2m3_mag = ((mag << 2) + rv) - ((nz << 1) | ((rv >> 1) & z));
    const uint32_t keep_s = nz | ((rv & (rv >> 1)) & z);
    const uint32_t s_bit = (((v >> 3) & 0x00010001u) & keep_s) | (((rv >> 1) & (~rv & 0x00010001u)) & z);
    const uint32_t t = (e2m3_mag << 7) | (s_bit << 15);
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x74007400u));
    return r;
}
// Build 1 entry of the 64-entry (v4<<2 | rv2) -> exact fp16 LUT for sm_70 (0-ULP identical to fp4pair_plus2b_h2_sm70).
__device__ __forceinline__ uint16_t fp4_plus2b_lut_entry_sm70(uint32_t idx6) {
    const uint32_t v = (idx6 >> 2) & 0xFu;
    const uint32_t rv = idx6 & 0x3u;
    const uint32_t mag = v & 0x7u;
    const uint32_t nz = (mag != 0u) ? 1u : 0u;
    const uint32_t z = nz ^ 1u;
    const uint32_t e2m3_mag = ((mag << 2) + rv) - ((nz << 1) | ((rv >> 1) & z));
    const uint32_t keep_s = nz | ((rv & (rv >> 1)) & z);
    const uint32_t s_bit = (((v >> 3) & 1u) & keep_s) | (((rv >> 1) & (~rv & 1u)) & z);
    const uint32_t t = (e2m3_mag << 7) | (s_bit << 15);
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x74007400u));
    return static_cast<uint16_t>(r & 0xFFFFu);
}
// OCP FP6 E2M3 pair (bits [5:0] and [11:6] of w) -> exact fp16x2 (all 64 codes, 0 ULP).
__device__ __forceinline__ uint32_t e2m3pair_h2_sm70(uint32_t w) {
    const uint32_t x = (w & 0x3Fu) | ((w & 0xFC0u) << 10);
    const uint32_t t = ((x & 0x001F001Fu) << 7) | ((x & 0x00200020u) << 10);
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x74007400u));
    return r;
}
// Zero-HMUL2 OCP FP6 E2M3 pair (bits [5:0] and [11:6] of w) -> exact fp16x2 * 2^-14 (0-ULP across all 64 codes including all 14 subnormals).
__device__ __forceinline__ uint32_t e2m3pair_raw_h2_sm70(uint32_t w) {
    const uint32_t x = (w & 0x3Fu) | ((w & 0xFC0u) << 10);
    return ((x & 0x001F001Fu) << 7) | ((x & 0x00200020u) << 10);
}
// Exact FP32 UE8M0 * 2^14 scale compensator for e2m3pair_raw_h2_sm70 (safe for b in [0..254], zero NaN/Inf trap on 1e35 rows).
__device__ __forceinline__ float ue8m0_times_2p14_f32_sm70(uint32_t b) {
    if (b == 0u) return __uint_as_float(0x07400000u); // 2^-127 * 2^14 = 2^-113
    if (b >= 241u) return (b == 255u) ? __uint_as_float(0x7FC00000u) : ldexpf(__uint_as_float(b << 23), 14);
    return __uint_as_float((b + 14u) << 23);
}
// E4M3FN pair (low two bytes of w) -> exact fp16x2 (all 254 non-NaN codes, 0 ULP).
__device__ __forceinline__ uint32_t fp8pair_h2_sm70(uint32_t w) {
    const uint32_t x = (w & 0xFFu) | ((w & 0xFF00u) << 8);
    const uint32_t t = ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x5C005C00u));
    return r;
}
// E4M3FN pair in bytes 0 and 2 of x -> exact fp16x2 (for nvfp4_experts prompt_tiles scale broadcast).
__device__ __forceinline__ uint32_t e4m3x2_h2_sm70(uint32_t x) {
    const uint32_t t = ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x5C005C00u));
    return r;
}
__device__ __forceinline__ uint32_t h2_mul_sm70(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
#endif

// Two E2M1 codes, bits s..s+3 of each 16-bit half of w, as a bf16x2 pair.
__device__ __forceinline__ uint32_t fp4pair(uint32_t w, int s) {
    const uint32_t v = w >> s;
    const uint32_t t = ((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return bf16x2_rebias_sm70(t, __uint_as_float(0x7E800000u));
#else
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
    return r;
#endif
}

// Exact branchless E2M1 + 2-bit refinement -> OCP FP6 E2M3 -> bf16x2 (0-ULP across all 64 codes, zero gaps in [-6.5, +6.5]).
// Works on unmodified base NVFP4 checkpoints with zero base repacking; matches `pack_sioq_plus2b_companion.py`.
__device__ __forceinline__ uint32_t fp4pair_plus2b(uint32_t w, uint32_t ref16, int s) {
    const uint32_t v = w >> s;
    const uint32_t sh2 = s >> 1;
    const uint32_t rv = ((ref16 >> sh2) & 0x3u) | (((ref16 >> (8 + sh2)) & 0x3u) << 16);
    const uint32_t mag = v & 0x00070007u;
    const uint32_t nz = (mag | (mag >> 1) | (mag >> 2)) & 0x00010001u;
    const uint32_t z = nz ^ 0x00010001u;
    const uint32_t e2m3_mag = ((mag << 2) + rv) - ((nz << 1) | ((rv >> 1) & z));
    const uint32_t keep_s = nz | ((rv & (rv >> 1)) & z);
    const uint32_t s_bit = (((v >> 3) & 0x00010001u) & keep_s) | (((rv >> 1) & (~rv & 0x00010001u)) & z);
    const uint32_t t = (e2m3_mag << 4) | (s_bit << 15);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return bf16x2_rebias_sm70(t, __uint_as_float(0x7E800000u));
#else
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
    return r;
#endif
}

// 64-entry per-CTA SMEM LUT entry (128 B total): maps (v4<<2 | rv2) -> final bf16 (sm_80+) or fp16 (sm_70, matching sm70_prep_b<false>) directly!
__device__ __forceinline__ uint16_t fp4_plus2b_lut_entry(uint32_t idx6) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return fp4_plus2b_lut_entry_sm70(idx6);
#else
    const uint32_t v = (idx6 >> 2) & 0xFu;
    const uint32_t rv = idx6 & 0x3u;
    const uint32_t mag = v & 0x7u;
    const uint32_t nz = (mag != 0u) ? 1u : 0u;
    const uint32_t z = nz ^ 1u;
    const uint32_t e2m3_mag = ((mag << 2) + rv) - ((nz << 1) | ((rv >> 1) & z));
    const uint32_t keep_s = nz | ((rv & (rv >> 1)) & z);
    const uint32_t s_bit = (((v >> 3) & 1u) & keep_s) | (((rv >> 1) & (~rv & 1u)) & z);
    const uint32_t t = (e2m3_mag << 4) | (s_bit << 15);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
    return static_cast<uint16_t>(r & 0xFFFFu);
#endif
}

// Fast 4-shift + 2-LDS.U16 LUT unpack (0-ULP identical to fp4pair_plus2b / fp4pair_plus2b_h2_sm70; zero fma rebias!).
__device__ __forceinline__ uint32_t fp4pair_plus2b_lut(uint32_t w, uint32_t ref16, int s, const uint16_t* __restrict__ lut) {
    const uint32_t v = w >> s;
    const uint32_t sh2 = s >> 1;
    const uint32_t i0 = ((v & 0xFu) << 2) | ((ref16 >> sh2) & 0x3u);
    const uint32_t i1 = (((v >> 16) & 0xFu) << 2) | ((ref16 >> (8 + sh2)) & 0x3u);
    return static_cast<uint32_t>(lut[i0]) | (static_cast<uint32_t>(lut[i1]) << 16);
}

// fp4pair with code 0b1000 read as +5 (NVFP4_NZ5): the one code fp4pair widens to 0x8000, -0, becomes 0x40A0.
__device__ __forceinline__ uint32_t fp4pair_nz5(uint32_t w, int s) {
    const uint32_t r = fp4pair(w, s);
    return r ^ (__vcmpeq2(r, 0x80008000u) & 0xC0A0C0A0u);
}

// Two E4M3 codes, the low two bytes of v, as a bf16x2 pair.
__device__ __forceinline__ uint32_t fp8pair(uint32_t v) {
    const uint32_t t = ((v & 0x7Fu) << 4) | ((v & 0x80u) << 8) | ((v & 0x7F00u) << 12) | ((v & 0x8000u) << 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return bf16x2_rebias_sm70(t, __uint_as_float(0x7B800000u));
#else
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
#endif
}

__device__ __forceinline__ float e4m3f(uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return e4m3_f32_sm70(b);
#else
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
#endif
}

__device__ __forceinline__ uint32_t mul2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return bf16x2_mul_sm70(a, b);
#else
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
    return r;
#endif
}

__device__ __forceinline__ uint32_t fp8pair_unit(uint32_t w, uint32_t unit) {
    const uint32_t x = (w & 0xFFu) | ((w & 0xFF00u) << 8);
    const uint32_t t = ((x & 0x007F007Fu) << 4) | ((x & 0x00800080u) << 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return bf16x2_mul_sm70(t, unit);
#else
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(unit), "r"(0x80008000u));
    return r;
#endif
}

#if TF_FP_NATIVE
// One byte's E2M1 codes (low nibble to the low half) as a bf16x2 pair; equals fp4pair on all 256 bytes, -0 kept.
__device__ __forceinline__ uint32_t e2m1x2(uint32_t b) {
    uint32_t r;
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }" : "=r"(r) : "r"(b));
    return r;
}

// The low two bytes' E4M3 codes as a bf16x2 pair; equals fp8pair on every pair without a NaN byte (0x7F, 0xFF).
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {
    uint32_t r;
    asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.bf16x2.e4m3x2 %0, a; }" : "=r"(r) : "r"(h));
    return r;
}

// fp4pair(w, 8q), fp4pair(w, 8q + 4) bit for bit: byte q of x holds nibbles (2q, 2q + 4), of y (2q + 1, 2q + 5)
__device__ __forceinline__ void e2m1_pairs(uint32_t w, int q, uint32_t& b0, uint32_t& b1) {
    const uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t x = lo | (lo >> 12), y = hi | (hi >> 12);
    b0 = e2m1x2(q ? x >> 8 : x);
    b1 = e2m1x2(q ? y >> 8 : y);
}
#endif

}  // namespace tf_common
