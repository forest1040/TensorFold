#ifndef TF_DSV41_GFX1151_H
#define TF_DSV41_GFX1151_H

#include <hip/hip_runtime.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * DeepSeek-V4.1-Flash-1214 Reusable RDNA 3.5 (AMD Strix Halo gfx1151)
 * Wave32 Kernel Foundation Library
 * -------------------------------------------------------------------------
 * Covers:
 *   1. Channel-Safe (!= 2048 B multiple) BF16 Dense GEMV & Wave32 WMMA GEMM
 *   2. Sparse-Gated 32 MiB MALL Prefetch + Non-Temporal Cold Streaming Policy
 *   3. Hot-Tier OCP MXFP4 (E2M1 + UE8M0, G=32) Wave32 Decode & WMMA Prefill
 *   4. Cold-Tier SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8=2, stripe32, rate_q4 in {6,8,12},
 *      TILE128_FP16 & ROW_U4_G128) Wave32 Decode & WMMA Prefill
 *   5. Core DSV4.1 Primitives: RMSNorm, Clamped SwiGLU (limit=10.0, BF16 round),
 *      4-Stream 20-Iter Sinkhorn mHC with [-30, +30] tanh clamp
 * ========================================================================= */

/* Strix Halo (gfx1151) hardware constants */
#define DSV41_GFX1151_WAVE_SIZE          32u
#define DSV41_GFX1151_CU_COUNT           40u
#define DSV41_GFX1151_MALL_BYTES         (32u * 1024u * 1024u)
#define DSV41_GFX1151_CHANNEL_CYCLE_B    2048u
#define DSV41_GFX1151_MALL_SPARSE_CTX    8192u

/* SiOQ CPT-FP8 scale modes (matching dsv41_sioq_cpt.cu / sioq_format.h) */
#define DSV41_SIOQ_SCALE_TILE128_FP16    1u
#define DSV41_SIOQ_SCALE_G128_FP16       16u
#define DSV41_SIOQ_SCALE_ROW_U4_G128     17u

/* Sparse-Gated 32 MiB MALL Policy (gufo #1431/#1433/#1452/#1453):
 *   - Short context (ctx_len < 8192) & single active stream: prefetch warm dense
 *     trunk / Markov weights into 32 MiB MALL and stream cold routed experts with
 *     non-temporal (slc/dlc) loads so cold sweeps do not evict MALL.
 *   - Deep context (ctx_len >= 8192) or multi-stream: gate MALL prefetch & cold NT
 *     policy OFF so sparse CSA2 KV gathers (topk=512 x 576 B) own the 32 MiB MALL. */
typedef struct Dsv41MallPolicy {
    uint32_t ctx_len;
    uint32_t active_streams;
    bool     enable_dense_prefetch;
    bool     use_nontemporal_cold;
} Dsv41MallPolicy;

static inline Dsv41MallPolicy dsv41_gfx1151_mall_policy(uint32_t ctx_len, uint32_t active_streams) {
    Dsv41MallPolicy p;
    p.ctx_len = ctx_len;
    p.active_streams = active_streams;
    const bool short_single = (ctx_len < DSV41_GFX1151_MALL_SPARSE_CTX) && (active_streams <= 1u);
    p.enable_dense_prefetch = short_single;
    p.use_nontemporal_cold = short_single;
    return p;
}

/* Channel-Safe Row Pitch Helpers (strix-halo-engine-lab #1010):
 *   On gfx1151's 256-bit LPDDR5X controller (8 x 256 B sub-channels = 2048 B cycle),
 *   a row pitch that is a multiple of 2048 B causes all 40 CUs to lock-step collide
 *   on the same DRAM channel (e.g. BF16 H=5120 -> 10,240 B = 5 * 2048 B).
 *   Adding pad_elems (64 BF16 = +128 B or 128 BF16 = +256 B) breaks channel aliasing. */
static inline bool dsv41_gfx1151_is_channel_conflict_bytes(uint32_t row_bytes) {
    return row_bytes >= DSV41_GFX1151_CHANNEL_CYCLE_B &&
           (row_bytes % DSV41_GFX1151_CHANNEL_CYCLE_B) == 0u;
}

static inline uint32_t dsv41_gfx1151_channel_safe_stride_bf16(uint32_t K, uint32_t pad_elems) {
    uint32_t stride = (K + 7u) & ~7u; /* 16-byte (8 BF16) aligned minimum */
    if (dsv41_gfx1151_is_channel_conflict_bytes(stride * 2u)) {
        uint32_t pad = (pad_elems >= 8u) ? ((pad_elems + 7u) & ~7u) : 64u;
        stride += pad;
    }
    return stride;
}

/* 1. Channel-Safe BF16 Dense GEMV (M in 1..8, e.g. M=1 decode & M=6 DSpark verify)
 *    X:   [M, K] BF16 (uint16_t bits)
 *    W:   [N, W_stride_elems] BF16 (uint16_t bits), W_stride_elems >= K (8-aligned)
 *    Out: [M, N] FP32
 *    nontemporal: true uses __builtin_nontemporal_load (cold sweep)
 *    k_stagger:   true shifts starting K offset per row-group to break channel lockstep at 0 B pad */
hipError_t dsv41_gfx1151_bf16_gemv(
    const uint16_t *X_bf16,
    const uint16_t *W_bf16,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        W_stride_elems,
    bool            nontemporal,
    bool            k_stagger,
    hipStream_t     stream);

/* 2. Wave32 2-WG/CU BF16 WMMA Prefill GEMM (BM=64, BN=128, BK=32, 8 waves, 0 spills)
 *    X:   [M, K] BF16 (uint16_t bits)
 *    W:   [N, W_stride_elems] BF16 (uint16_t bits)
 *    Out: [M, N] FP32 */
hipError_t dsv41_gfx1151_bf16_wmma_gemm(
    const uint16_t *X_bf16,
    const uint16_t *W_bf16,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        W_stride_elems,
    hipStream_t     stream);

/* 3. Sparse-Gated 32 MiB MALL Cooperative Prefetch (read-only L3/MALL warming) */
hipError_t dsv41_gfx1151_mall_prefetch(
    const void            *buf,
    size_t                 bytes,
    const Dsv41MallPolicy *policy,
    uint32_t              *sink_u32,
    hipStream_t            stream);

/* 4. Hot-Tier OCP MXFP4 (E2M1 + UE8M0, G=32) Wave32 Decode GEMV (M in 1..8)
 *    X:        [M, K] BF16 (uint16_t bits)
 *    W_codes:  [N, W_code_stride_bytes] uint8_t (lo=even k, hi=odd k; >= K/2)
 *    W_scales: [N, W_scale_stride_bytes] uint8_t UE8M0 (>= K/32)
 *    Out:      [M, N] FP32 */
hipError_t dsv41_gfx1151_mxfp4_gemv(
    const uint16_t *X_bf16,
    const uint8_t  *W_codes,
    const uint8_t  *W_scales_ue8m0,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        W_code_stride_bytes,
    uint32_t        W_scale_stride_bytes,
    bool            nontemporal,
    hipStream_t     stream);

/* 5. Hot-Tier OCP MXFP4 (E2M1 + UE8M0, G=32) Wave32 WMMA Prefill GEMM (BM=64, BN=64, BK=64) */
hipError_t dsv41_gfx1151_mxfp4_wmma_gemm(
    const uint16_t *X_bf16,
    const uint8_t  *W_codes,
    const uint8_t  *W_scales_ue8m0,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        W_code_stride_bytes,
    uint32_t        W_scale_stride_bytes,
    hipStream_t     stream);

/* 6. Cold-Tier SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8=2, stripe32, rate_q4 in {6, 8, 12})
 *    Wave32 Decode GEMV (M in 1..6) with non-temporal cold streaming and 0 VGPR spills.
 *    W_striped: [N/32, K/128, 32 * rate_q4] uint32_t (exact dsv41_sioq_cpt.cu stripe32 layout)
 *    W_scales:  FP16 scales (TILE128_FP16=1, G128_FP16=16, or ROW_U4_G128=17) */
hipError_t dsv41_gfx1151_cpt_fp8_gemv(
    const uint16_t *X_bf16,
    const uint32_t *W_striped,
    const uint16_t *W_scales_raw,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        rate_q4,
    uint32_t        scale_mode,
    bool            nontemporal,
    hipStream_t     stream);

/* 7. Cold-Tier SiOQ CPT-FP8 Wave32 WMMA Prefill GEMM (BM=64, BN=64, BK=128) */
hipError_t dsv41_gfx1151_cpt_fp8_wmma_gemm(
    const uint16_t *X_bf16,
    const uint32_t *W_striped,
    const uint16_t *W_scales_raw,
    float          *Out_f32,
    uint32_t        M,
    uint32_t        N,
    uint32_t        K,
    uint32_t        rate_q4,
    uint32_t        scale_mode,
    hipStream_t     stream);

/* 8. DeepSeek-V4.1 Core Primitives (Wave32, 0 spills):
 *    - RMSNorm (FP32 variance, eps=1e-20, BF16 output)
 *    - Clamped Weighted SwiGLU (BF16-rounded inputs/output, limit=10.0)
 *    - 4-Stream 20-Iter Sinkhorn-Knopp mHC with [-30, +30] tanh clamp (P14 guardrail) */
hipError_t dsv41_gfx1151_rmsnorm(
    const uint16_t *X_bf16,
    const uint16_t *Weight_bf16,
    uint16_t       *Out_bf16,
    uint32_t        rows,
    uint32_t        hidden,
    float           eps,
    hipStream_t     stream);

hipError_t dsv41_gfx1151_swiglu_clamped(
    const float    *Gate_f32,
    const float    *Up_f32,
    const float    *Row_weights, /* optional [rows], NULL -> 1.0f */
    uint16_t       *Out_bf16,
    uint32_t        rows,
    uint32_t        width,
    float           limit,
    hipStream_t     stream);

hipError_t dsv41_gfx1151_mhc_sinkhorn(
    const float *Raw_logits, /* [rows, 24]: pre[4], post[4], comb[16] */
    const float *Base_bias,  /* [24] */
    const float *Scale3,     /* [3]: alpha_pre, alpha_post, alpha_comb */
    float       *Out_pre,    /* [rows, 4] */
    float       *Out_post,   /* [rows, 4] */
    float       *Out_comb,   /* [rows, 16] doubly-stochastic 4x4 */
    uint32_t     rows,
    uint32_t     sinkhorn_iters,
    float        hc_eps,
    float        post_alpha,
    hipStream_t  stream);

#ifdef __cplusplus
}
#endif

#endif /* TF_DSV41_GFX1151_H */
