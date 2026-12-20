#ifndef FLINT_SM70_HSQ4_MOE_H
#define FLINT_SM70_HSQ4_MOE_H

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void flint_sm70_hsq4_quant_rows_i8(
    const float *x,
    uint32_t rotation,
    uint64_t rot_seed,
    int8_t *out_i8,
    float *out_sc,
    uint32_t M,
    uint32_t K,
    cudaStream_t stream);

void flint_sm70_hsq4_moe_gu_m1(
    const int8_t *g_act_i8, const float *g_act_sc,
    const int8_t *u_act_i8, const float *u_act_sc,
    const int32_t *pick,
    const uint8_t *g_codes, const uint8_t *g_scales,
    const uint8_t *u_codes, const uint8_t *u_scales,
    float *out_ea,
    uint32_t slots, uint32_t E, uint32_t MI, uint32_t H,
    cudaStream_t stream);

void flint_sm70_hsq4_moe_down_m1(
    const int8_t *ea_i8, const float *ea_sc,
    const int32_t *pick,
    const uint8_t *d_codes, const uint8_t *d_scales,
    float *out_ey,
    uint32_t slots, uint32_t E, uint32_t H, uint32_t MI,
    cudaStream_t stream);

void flint_sm70_hsq4_moe_grouped_gu(
    const int8_t *g_act_i8, const float *g_act_sc,
    const int8_t *u_act_i8, const float *u_act_sc,
    const int32_t *order,
    const uint8_t *g_codes, const uint8_t *g_scales,
    const uint8_t *u_codes, const uint8_t *u_scales,
    const int32_t *tile_exp, const int32_t *tile_start, const int32_t *tile_len,
    const int32_t *num_tiles, uint32_t max_tiles,
    float *out_ea,
    uint32_t E, uint32_t MI, uint32_t H, uint32_t topk,
    cudaStream_t stream);

void flint_sm70_hsq4_moe_grouped_down(
    const int8_t *ea_i8, const float *ea_sc,
    const int32_t *order,
    const uint8_t *d_codes, const uint8_t *d_scales,
    const int32_t *tile_exp, const int32_t *tile_start, const int32_t *tile_len,
    const int32_t *num_tiles, uint32_t max_tiles,
    float *out_ey,
    uint32_t E, uint32_t H, uint32_t MI,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* FLINT_SM70_HSQ4_MOE_H */
