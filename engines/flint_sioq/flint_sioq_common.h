#ifndef FLINT_SIOQ_COMMON_H
#define FLINT_SIOQ_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLINT_MAX_LAYERS 64
#define FLINT_MAX_SEATS  16
#define FLINT_NUM_TAPS   5
#define FLINT_DFLASH_LAYERS 5
#define FLINT_DFLASH_BLOCK  8
#define FLINT_DFLASH_TOPK   16
#define FLINT_DFLASH_RANK   256

/* SiOQ v0.9.3 tier, scale-mode, and KV profile constants */
#define FLINT_SIOQ_TIER_PRQ_I8           7u
#define FLINT_SIOQ_TIER_PRQ_FP4          8u
#define FLINT_SIOQ_TIER_L0_BF16_TOP3     10u
#define FLINT_SIOQ_TIER_HSQ4             18u
#define FLINT_SIOQ_TIER_HI6              23u
#define FLINT_SIOQ_SCALE_L0_TOP3_EXP     4u
#define FLINT_SIOQ_SCALE_HSQ4_ROW_U4_G16 8u
#define FLINT_SIOQ_SCALE_HSQ4_ROW_U2_G8  14u
#define FLINT_SIOQ_SCALE_HI6_LUT64_G128  22u

#ifndef SIOQ_KV_PROFILE_FLAG_DAMP_STATE
#define SIOQ_KV_PROFILE_FLAG_DAMP_STATE  (1u << 4)
#endif

/* Fallback aliases when compiled against a pre-v0.9.3 sioq_format.h */
#if defined(SIOQ_FORMAT_H) && \
    (!defined(SIOQ_VERSION_MAJOR) || (SIOQ_VERSION_MAJOR < 9u) || \
     !defined(SIOQ_VERSION_MINOR) || (SIOQ_VERSION_MINOR < 3u))
#ifndef SIOQ_TIER_PRQ_I8
#define SIOQ_TIER_PRQ_I8           FLINT_SIOQ_TIER_PRQ_I8
#endif
#ifndef SIOQ_TIER_PRQ_FP4
#define SIOQ_TIER_PRQ_FP4          FLINT_SIOQ_TIER_PRQ_FP4
#endif
#ifndef SIOQ_TIER_L0_BF16_TOP3
#define SIOQ_TIER_L0_BF16_TOP3     FLINT_SIOQ_TIER_L0_BF16_TOP3
#endif
#ifndef SIOQ_TIER_HSQ4
#define SIOQ_TIER_HSQ4             FLINT_SIOQ_TIER_HSQ4
#endif
#ifndef SIOQ_SCALE_L0_TOP3_EXP
#define SIOQ_SCALE_L0_TOP3_EXP     FLINT_SIOQ_SCALE_L0_TOP3_EXP
#endif
#ifndef SIOQ_SCALE_HSQ4_ROW_U4_G16
#define SIOQ_SCALE_HSQ4_ROW_U4_G16 FLINT_SIOQ_SCALE_HSQ4_ROW_U4_G16
#endif
#ifndef SIOQ_SCALE_HSQ4_ROW_U2_G8
#define SIOQ_SCALE_HSQ4_ROW_U2_G8  FLINT_SIOQ_SCALE_HSQ4_ROW_U2_G8
#endif
#endif

/* SiOQ v0.9.3 Lossless L0 BF16 Top-3 Exponent Decoder (bit-exact to sioq_v093_codecs.c).
 * Wire layout:
 *   raw_sm     : n_elems bytes (sign bit7 | mantissa bits6..0 per BF16)
 *   exp_stream : [top3[3], pad=0] (4B) + [n_tiles_u32] (4B)
 *              + [tile_esc_off[n_tiles + 1] uint32_t]
 *              + [code2b[n_tiles * 32] uint8_t]
 *              + [esc_bytes[tile_esc_off[n_tiles]] uint8_t]
 * Returns 0 on success, -1 on invalid/corrupted input. */
static inline int flint_sioq_l0_bf16_top3_decode(const uint8_t *raw_sm,
                                                 const uint8_t *exp_stream,
                                                 size_t exp_bytes,
                                                 size_t n_elems,
                                                 uint16_t *out_bf16) {
    if (!raw_sm || !exp_stream || !out_bf16 || n_elems == 0u || exp_bytes < 8u) {
        return -1;
    }
    const uint8_t top3[3] = { exp_stream[0], exp_stream[1], exp_stream[2] };
    uint32_t n_tiles_u32 = 0u;
    memcpy(&n_tiles_u32, exp_stream + 4u, sizeof(uint32_t));
    const size_t n_tiles = (n_elems - 1u) / 128u + 1u;
    if ((size_t)n_tiles_u32 != n_tiles) return -1;

    const size_t hdr_and_codes = 8u + (n_tiles + 1u) * sizeof(uint32_t) + n_tiles * 32u;
    if (exp_bytes < hdr_and_codes) return -1;

    const uint8_t *off_ptr  = exp_stream + 8u;
    const uint8_t *code_ptr = off_ptr + (n_tiles + 1u) * sizeof(uint32_t);
    const uint8_t *esc_ptr  = code_ptr + n_tiles * 32u;
    const size_t esc_avail  = exp_bytes - hdr_and_codes;

    uint32_t total_esc = 0u;
    memcpy(&total_esc, off_ptr + n_tiles * sizeof(uint32_t), sizeof(uint32_t));
    if ((size_t)total_esc > esc_avail) return -1;

    for (size_t t = 0u; t < n_tiles; ++t) {
        uint32_t e0 = 0u, e1 = 0u;
        memcpy(&e0, off_ptr + t * sizeof(uint32_t), sizeof(uint32_t));
        memcpy(&e1, off_ptr + (t + 1u) * sizeof(uint32_t), sizeof(uint32_t));
        if (e0 > e1 || (size_t)e1 > esc_avail) return -1;

        const uint8_t *c2 = code_ptr + t * 32u;
        const uint8_t *eb = esc_ptr + e0;
        const size_t ep_lim = (size_t)(e1 - e0);
        size_t ep = 0u;

        const size_t base = t * 128u;
        const size_t lim = (base + 128u <= n_elems) ? 128u : (n_elems - base);
        for (size_t i = 0u; i < lim; ++i) {
            const uint8_t c = (uint8_t)((c2[i >> 2u] >> ((i & 3u) * 2u)) & 3u);
            uint8_t exp;
            if (c < 3u) {
                exp = top3[c];
            } else {
                if (ep >= ep_lim) return -1;
                exp = eb[ep++];
            }
            const uint8_t sm = raw_sm[base + i];
            out_bf16[base + i] = (uint16_t)((((uint16_t)(sm & 0x80u)) << 8u) |
                                            ((uint16_t)exp << 7u) |
                                            (uint16_t)(sm & 0x7Fu));
        }
    }
    return 0;
}

typedef struct {
    uint32_t hidden;
    uint32_t layers;
    uint32_t vocab;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t intermediate;
    uint32_t moe_intermediate;
    uint32_t shared_intermediate;
    uint32_t experts;
    uint32_t topk;
    uint32_t window;
    uint32_t max_context;
    float    eps;
    float    rope_theta;
    uint8_t  is_sliding[FLINT_MAX_LAYERS];
    uint8_t  use_rope[FLINT_MAX_LAYERS];
    uint8_t  is_moe[FLINT_MAX_LAYERS];
} flint_config_t;

typedef struct {
    uint32_t tier;       /* SIOQ_TIER_NVFP4 (5), L0_BF16_TOP3 (10), HI8 (17), HSQ4 (18), FP6_E2M3 (20), Q4_G64 (21), Q6_G64 (22), HI6 (23), HI4 (24), BF16 (0) */
    uint32_t scale_mode; /* SIOQ_SCALE_L0_TOP3_EXP (4), HSQ4_ROW_U4_G16 (8), HI_ROW_F16 (11), HI_G128_F16 (12), HI4_G128_U4 (13), HSQ4_ROW_U2_G8 (14), HI4_ROW_U4 (15), ... */
    uint32_t rotation;   /* SIOQ_ROT_NONE (0), SIOQ_ROT_H128 (1), SIOQ_ROT_HWIDE (2) */
    uint64_t rot_seed_right; /* per-tensor FWHT-128 SplitMix64 sign seed */
    const float *d_rot_signs; /* cached per-tensor SplitMix64 sign vector (HIP) */
    uint32_t rows;       /* N (or num_experts * N) */
    uint32_t cols;       /* K */
    uint32_t num_experts;
    uint8_t  tensor_flags; /* SIOQ_TFLAG_{CLASS_B_A16_DECODE,MSE_CLIPPED,SHARED_MOE_SEED} */
    const void *data;    /* device ptr */
    const void *scales;  /* device ptr */
    const void *aux;     /* device ptr (float[] tensor_scale(s) for NVFP4, or super_f16 for HI4/HSQ4) */
    float scale2_host[3];/* cached host copy of 1..3 slice scales for dense stacked NVFP4 */
    uint32_t slice_ends[3]; /* row end boundaries for multi-slice dense stacked NVFP4 */
    uint32_t num_slices;
} flint_linear_t;

typedef struct {
    const uint16_t *input_norm;
    const uint16_t *post_norm;
    const uint16_t *q_norm;
    const uint16_t *k_norm;
    const uint16_t *sinks;
    flint_linear_t  qkv;
    flint_linear_t  o_proj;
    /* Dense layers (L0, L1) */
    flint_linear_t  dense_gu;
    flint_linear_t  dense_down;
    /* MoE layers (L2..L48) */
    const uint16_t *router;     /* BF16 [256, 2048] */
    flint_linear_t  shared_gu;
    flint_linear_t  shared_down;
    flint_linear_t  exp_gate;   /* [256, 512, 2048], aux = float[256] */
    flint_linear_t  exp_up;     /* [256, 512, 2048], aux = float[256] */
    flint_linear_t  exp_down;   /* [256, 2048, 512], aux = float[256] */
} flint_layer_weights_t;

/* Opaque engine handle */
typedef struct flint_engine flint_engine_t;

typedef struct {
    double load_s;
    double prefill_s;
    double decode_s;
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    uint32_t verify_rounds;
    uint32_t accepted_drafts;
    size_t kv_bytes_per_seat;
    size_t swa_kv_bytes_per_seat;
    size_t full_kv_bytes_per_seat;
} flint_stats_t;

/* C API (exported from libflint_sioq.so) */
flint_engine_t *flint_engine_create(const char *sioq_dir,
                                    const char *dflash_dir, /* NULL to disable */
                                    uint32_t max_context,
                                    uint32_t max_seats,
                                    int use_graphs);
flint_engine_t *flint_engine_create_tp(const char *sioq_dir,
                                       const char *dflash_dir, /* NULL to disable */
                                       uint32_t max_context,
                                       uint32_t max_seats,
                                       int use_graphs,
                                       uint32_t tp_size);
void flint_engine_destroy(flint_engine_t *eng);
void flint_engine_reset_seat(flint_engine_t *eng, uint32_t seat);
int  flint_engine_prefill(flint_engine_t *eng, uint32_t seat,
                          const uint32_t *tokens, uint32_t n_tokens,
                          int collect_taps, float *out_logits /* optional [vocab] */);
int  flint_engine_step_greedy(flint_engine_t *eng, uint32_t seat,
                              uint32_t token_id, int collect_taps,
                              uint32_t *out_next_token, float *out_logits /* optional [vocab] */);
int  flint_engine_generate_plain(flint_engine_t *eng, uint32_t seat,
                                 const uint32_t *prompt, uint32_t n_prompt,
                                 uint32_t max_new, int stop_on_eos,
                                 uint32_t *out_tokens, flint_stats_t *out_stats);
int  flint_engine_generate_dflash(flint_engine_t *eng, uint32_t seat,
                                  const uint32_t *prompt, uint32_t n_prompt,
                                  uint32_t max_new, int stop_on_eos,
                                  uint32_t *out_tokens, flint_stats_t *out_stats);
int  flint_engine_generate_concurrent(flint_engine_t *eng, uint32_t n_seats,
                                      const uint32_t *const *prompts, const uint32_t *prompt_lens,
                                      uint32_t max_new, int stop_on_eos,
                                      uint32_t **out_tokens, uint32_t *out_lens,
                                      flint_stats_t *out_stats);
void flint_engine_get_info(const flint_engine_t *eng, flint_stats_t *out_info);
void flint_engine_set_verify_m(flint_engine_t *eng, uint32_t verify_m);

/* SiOQ v0.8 Decoupled .sioq-kv ("SIOQKV01") Async NVMe Prefix Cache API
 * Returns 0 on OK, -2 on key/ABI mismatch (stale file refused), -3 on CRC failure, -1 on miss/IO error. */
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
int  flint_engine_kv_save(flint_engine_t *eng, uint32_t seat, const char *path,
                          uint64_t prefix_hash_lo, uint64_t prefix_hash_hi,
                          uint64_t tokenizer_hash);
int  flint_engine_kv_load(flint_engine_t *eng, uint32_t seat, const char *path,
                          uint64_t prefix_hash_lo, uint64_t prefix_hash_hi,
                          uint64_t tokenizer_hash, uint32_t *out_seat_len);
uint64_t flint_engine_kv_abi_hash(const flint_engine_t *eng);
#else
int  flint_engine_kv_save(flint_engine_t *eng, uint32_t seat,
                          const uint32_t *prefix_tokens, uint32_t n_tokens,
                          uint32_t last_next_token,
                          const char *cache_dir,
                          double *out_ms);
int  flint_engine_kv_load(flint_engine_t *eng, uint32_t seat,
                          const uint32_t *prefix_tokens, uint32_t n_tokens,
                          const char *cache_dir,
                          uint32_t *out_last_next_token,
                          double *out_ms);
#endif

#ifdef __cplusplus
}
#endif

#endif /* FLINT_SIOQ_COMMON_H */
