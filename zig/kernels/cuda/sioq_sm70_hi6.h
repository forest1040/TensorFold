/*
 * SiOQ v0.9.8 NVIDIA Volta (sm_70) HI6 + 64B int8 LUT & Uniform HI6 Kernels
 *
 * Targets Tesla V100 (sm_70) via native __dp4a INT8 dot product + L1 __ldg /
 * __shared__ 64B LUT staging, with strict Class A I8_BLK128 0-ULP parity vs
 * C11 sioq_hi6_lut64_gemm_i8_blk128_ref and sioq_hi6_gemm_i8_blk128_ref.
 */

#ifndef SIOQ_SM70_HI6_H
#define SIOQ_SM70_HI6_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* v0.9.8: HI6 + 64B int8 LUT (SIOQ_TIER_HI6 + SIOQ_SCALE_HI6_LUT64_G128, 0-ULP)
 *   M <= 8: k_sioq_sm70_hi6_lut64_decode<1,4,8> (__dp4a + L1 __ldg 64B LUT, 0 B spills)
 *   M >  8: k_sioq_sm70_hi6_lut64_prefill (BM=64xBN=64xBK=32 __dp4a + __shared__ LUT, 0 B spills) */
cudaError_t sioq_sm70_hi6_lut64_gemm(
    const int8_t   *act_i8,
    const float    *act_scales_blk128,
    const uint8_t  *hi6_codes,
    const uint8_t  *hi_scales_packed,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

/* Uniform HI6 (SIOQ_TIER_HI6 + SIOQ_SCALE_HI_G128_F16, Class A I8_BLK128, 0-ULP)
 * Paired baseline for Volta sm_70 Gate 5 A-B-B-A benchmarking. */
cudaError_t sioq_sm70_hi6_unif_gemm(
    const int8_t   *act_i8,
    const float    *act_scales_blk128,
    const uint8_t  *hi6_codes,
    const uint16_t *hi_scales_f16,
    float          *out_C,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    cudaStream_t    stream);

/* v0.9.8: Volta sm_70 Fused RMSNorm + Signed FWHT-128 + Per-blk128 Symmetric INT8 Quant (0-ULP, 0 B spills) */
cudaError_t sioq_sm70_rmsnorm_fwht128_quant_i8_blk128(
    const float    *x_in,
    const float    *norm_w,
    const float    *rot_signs,
    float           eps,
    int8_t         *act_i8,
    float          *act_scales_blk128,
    uint32_t        M,
    uint32_t        K,
    cudaStream_t    stream);

#ifdef __cplusplus
}
#endif

#endif /* SIOQ_SM70_HI6_H */
