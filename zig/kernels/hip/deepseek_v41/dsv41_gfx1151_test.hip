// DeepSeek-V4.1-Flash-1214 gfx1151 Kernel Library Self-Test & Hardware Benchmark
//
// Validates:
//   1. Bit-exact / FP32-reference parity for every kernel in dsv41_gfx1151.hip
//   2. Channel-Safe != 2048 B pitch fix on LPDDR5X (H=5120 -> 10,240 B conflict vs 10,368/10,496 B safe)
//   3. Sparse-Gated 32 MiB MALL policy (ctx < 8192 NT-cold preservation vs ctx >= 8192 gate-off)
//   4. Hot MXFP4 (E2M1 + UE8M0) & Cold SiOQ CPT-FP8 (rate_q4 in {6,8,12}) Decode & Wave32 WMMA Prefill
//   5. Core DSV4.1 primitives (RMSNorm, Clamped SwiGLU, 20-iter Sinkhorn mHC with [-30,+30] clamp)

#include "dsv41_gfx1151.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define HIP_CHECK(call)                                                                          \
    do {                                                                                         \
        hipError_t _e = (call);                                                                  \
        if (_e != hipSuccess) {                                                                  \
            fprintf(stderr, "HIP ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,                    \
                    hipGetErrorString(_e), (int)_e);                                             \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

// =========================================================================
// Host Reference Helpers (exact bit-level definitions)
// =========================================================================

static uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

static float host_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t host_f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

static float host_f16_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}

static float host_e2m1_to_f32(uint32_t nib) {
    static const float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

static float host_ue8m0_to_f32(uint8_t e) {
    if (e == 0u || e == 255u) return 0.0f;
    uint32_t u = static_cast<uint32_t>(e) << 23u;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static const uint8_t HOST_CPT_LUT_FP8[64] = {
    0xDDu, 0xDCu, 0xDAu, 0xDAu, 0xD9u, 0xD8u, 0xD8u, 0xD7u,
    0xD6u, 0xD5u, 0xD5u, 0xD4u, 0xD3u, 0xD2u, 0xD2u, 0xD1u,
    0xD1u, 0xD0u, 0xCFu, 0xCEu, 0xCDu, 0xCBu, 0xCAu, 0xC9u,
    0xC8u, 0xC6u, 0xC4u, 0xC2u, 0xBEu, 0xBAu, 0xB2u, 0x00u,
    0x32u, 0x3Au, 0x3Eu, 0x42u, 0x44u, 0x46u, 0x48u, 0x49u,
    0x4Au, 0x4Bu, 0x4Du, 0x4Eu, 0x4Fu, 0x50u, 0x51u, 0x51u,
    0x52u, 0x52u, 0x53u, 0x54u, 0x55u, 0x55u, 0x56u, 0x57u,
    0x58u, 0x58u, 0x59u, 0x5Au, 0x5Au, 0x5Cu, 0x5Du, 0x00u
};

static float host_cpt_fp8_to_f32(uint8_t b) {
    if (b == 0u) return 0.0f;
    uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24u;
    uint32_t em = static_cast<uint32_t>(b & 0x7Fu) + (120u << 3u);
    uint32_t u = s | (em << 20u);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint8_t host_eval_cpt_fp8(uint16_t state16) {
    uint32_t u1 = (static_cast<uint32_t>(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    uint32_t u2 = (static_cast<uint32_t>(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    return HOST_CPT_LUT_FP8[u1 + u2];
}

static uint32_t host_load_sg_word(const uint32_t* sg_ptr, uint32_t nw, uint32_t lane, uint32_t wi) {
    uint32_t q4 = nw & ~3u;
    if (wi < q4) {
        uint32_t blk = wi >> 2u;
        return sg_ptr[(blk << 7u) + lane * 4u + (wi & 3u)];
    }
    uint32_t q2 = nw & ~1u;
    if (wi < q2) {
        return sg_ptr[(q4 << 5u) + lane * 2u + (wi & 1u)];
    }
    return sg_ptr[(q2 << 5u) + lane];
}

static float host_trellis_scale(const uint16_t* s_base, uint32_t out_r, uint32_t rows,
                                uint32_t tc, uint32_t tc_cnt, uint32_t scale_mode) {
    if (scale_mode == DSV41_SIOQ_SCALE_ROW_U4_G128) {
        float sup = host_f16_to_f32(s_base[out_r]);
        uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
        const uint8_t* u4_base = reinterpret_cast<const uint8_t*>(s_base + rows);
        uint8_t b = u4_base[static_cast<size_t>(out_r) * u4_bytes + (tc >> 1u)];
        uint32_t q = ((tc & 1u) != 0u) ? ((b >> 4u) & 0xFu) : (b & 0xFu);
        return sup * (static_cast<float>(q + 1u) * (1.0f / 16.0f));
    }
    if (scale_mode == DSV41_SIOQ_SCALE_G128_FP16) {
        return host_f16_to_f32(s_base[static_cast<size_t>(out_r) * tc_cnt + tc]);
    }
    return host_f16_to_f32(s_base[static_cast<size_t>(out_r >> 7u) * tc_cnt + tc]);
}

static void host_cpt_fp8_ref(const std::vector<uint16_t>& X,
                             const std::vector<uint32_t>& W_striped,
                             const std::vector<uint16_t>& W_scales,
                             std::vector<float>& Out,
                             uint32_t M, uint32_t N, uint32_t K,
                             uint32_t rate_q4, uint32_t scale_mode) {
    uint32_t P[4];
    if (rate_q4 == 6u)       { P[0]=1; P[1]=2; P[2]=1; P[3]=2; }
    else if (rate_q4 == 8u)  { P[0]=2; P[1]=2; P[2]=2; P[3]=2; }
    else                     { P[0]=3; P[1]=3; P[2]=3; P[3]=3; }
    uint32_t nw = rate_q4;
    uint32_t total_bits = nw * 32u;
    uint32_t step4 = P[0] + P[1] + P[2] + P[3];
    uint32_t tc_cnt = K >> 7u;
    uint32_t sg_words = 32u * nw;

    Out.assign(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t n = 0u; n < N; ++n) {
        uint32_t sg = n >> 5u;
        uint32_t lane = n & 31u;
        for (uint32_t tc = 0u; tc < tc_cnt; ++tc) {
            const uint32_t* sg_ptr = W_striped.data() + (static_cast<size_t>(sg) * tc_cnt + tc) * sg_words;
            uint32_t w[16];
            for (uint32_t i = 0u; i < nw; ++i) w[i] = host_load_sg_word(sg_ptr, nw, lane, i);
            float wdec[128];
            for (uint32_t g = 0u; g < 32u; ++g) {
                uint32_t base_eb = g * step4;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    base_eb += P[j];
                    uint32_t bp = total_bits - base_eb;
                    uint32_t wi = bp >> 5u;
                    uint32_t bo = bp & 31u;
                    uint32_t wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
                    uint32_t val = (bo > 20u)
                        ? ((w[wi] >> bo) | (w[wi1] << (32u - bo)))
                        : (w[wi] >> bo);
                    uint8_t fp8 = host_eval_cpt_fp8(static_cast<uint16_t>((val & 0x0FFFu) << 4u));
                    wdec[g * 4u + j] = host_cpt_fp8_to_f32(fp8);
                }
            }
            float sc = host_trellis_scale(W_scales.data(), n, N, tc, tc_cnt, scale_mode);
            for (uint32_t m = 0u; m < M; ++m) {
                double dot = 0.0;
                for (uint32_t k = 0u; k < 128u; ++k) {
                    dot += static_cast<double>(host_bf16_to_f32(X[static_cast<size_t>(m) * K + tc * 128u + k]))
                         * static_cast<double>(wdec[k]);
                }
                Out[static_cast<size_t>(m) * N + n] += static_cast<float>(dot * static_cast<double>(sc));
            }
        }
    }
}

static uint32_t g_rng = 0x12345678u;
static uint32_t xorshift32() {
    uint32_t x = g_rng;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    g_rng = x;
    return x;
}
static float rand_sym(float scale = 0.5f) {
    return (static_cast<float>(xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

static void check_parity(const char* name, const std::vector<float>& got, const std::vector<float>& ref,
                         float tol_abs, float tol_rel) {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    size_t worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            fprintf(stderr, "FAIL [%s] non-finite at %zu: got=%f ref=%f\n", name, i, got[i], ref[i]);
            exit(1);
        }
        float a = fabsf(got[i] - ref[i]);
        float r = a / fmaxf(fabsf(ref[i]), 1e-3f);
        if (a > max_abs) { max_abs = a; worst = i; }
        if (r > max_rel) max_rel = r;
    }
    bool ok = (max_abs <= tol_abs) || (max_rel <= tol_rel);
    printf("  [PARITY] %-42s max_abs=%.3e max_rel=%.3e  %s\n",
           name, max_abs, max_rel, ok ? "PASS" : "FAIL");
    if (!ok) {
        fprintf(stderr, "FAIL [%s] worst idx=%zu got=%.6f ref=%.6f\n",
                name, worst, got[worst], ref[worst]);
        exit(1);
    }
}

// =========================================================================
// PART 1: Comprehensive Parity Self-Tests
// =========================================================================

static void run_parity_tests() {
    printf("=== PART 1: CPU FP32 REFERENCE PARITY SELF-TESTS ===\n");

    // 1. Policy & Channel-Safe Pitch Helpers
    {
        Dsv41MallPolicy p_short = dsv41_gfx1151_mall_policy(2048u, 1u);
        Dsv41MallPolicy p_deep  = dsv41_gfx1151_mall_policy(8192u, 1u);
        Dsv41MallPolicy p_multi = dsv41_gfx1151_mall_policy(2048u, 4u);
        if (!p_short.enable_dense_prefetch || !p_short.use_nontemporal_cold ||
             p_deep.enable_dense_prefetch  ||  p_deep.use_nontemporal_cold ||
             p_multi.enable_dense_prefetch ||  p_multi.use_nontemporal_cold) {
            fprintf(stderr, "FAIL [Dsv41MallPolicy]\n");
            exit(1);
        }
        if (!dsv41_gfx1151_is_channel_conflict_bytes(5120u * 2u) ||
             dsv41_gfx1151_is_channel_conflict_bytes(5184u * 2u) ||
             dsv41_gfx1151_channel_safe_stride_bf16(5120u, 64u) != 5184u ||
             dsv41_gfx1151_channel_safe_stride_bf16(5120u, 128u) != 5248u) {
            fprintf(stderr, "FAIL [ChannelSafePitchHelper]\n");
            exit(1);
        }
        printf("  [PARITY] %-42s PASS (5120*2B conflict -> 5184/5248 safe; MALL gate @ 8192)\n",
               "MallPolicy & ChannelSafePitch helpers");
    }

    // 2. BF16 GEMV (conflict vs padded bit-exactness + NT + stagger) & WMMA GEMM
    {
        const uint32_t M = 6u, N = 192u, K = 5120u;
        const uint32_t stride_pad = dsv41_gfx1151_channel_safe_stride_bf16(K, 64u);
        std::vector<uint16_t> hX(M * K), hW(N * K), hW_pad(N * stride_pad, 0u);
        for (auto& v : hX) v = host_f32_to_bf16(rand_sym(0.5f));
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k = 0; k < K; ++k) {
                uint16_t b = host_f32_to_bf16(rand_sym(0.25f));
                hW[n * K + k] = b;
                hW_pad[n * stride_pad + k] = b;
            }
        }
        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k)
                    s += static_cast<double>(host_bf16_to_f32(hX[m * K + k])) *
                         static_cast<double>(host_bf16_to_f32(hW[n * K + k]));
                ref[m * N + n] = static_cast<float>(s);
            }

        uint16_t *dX, *dW, *dWpad;
        float *dO1, *dO2, *dO3, *dO4;
        HIP_CHECK(hipMalloc(&dX, hX.size() * 2));
        HIP_CHECK(hipMalloc(&dW, hW.size() * 2));
        HIP_CHECK(hipMalloc(&dWpad, hW_pad.size() * 2));
        HIP_CHECK(hipMalloc(&dO1, M * N * 4));
        HIP_CHECK(hipMalloc(&dO2, M * N * 4));
        HIP_CHECK(hipMalloc(&dO3, M * N * 4));
        HIP_CHECK(hipMalloc(&dO4, M * N * 4));
        HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dW, hW.data(), hW.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dWpad, hW_pad.data(), hW_pad.size() * 2, hipMemcpyHostToDevice));

        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dW, dO1, M, N, K, K, false, false, 0));
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWpad, dO2, M, N, K, stride_pad, false, false, 0));
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWpad, dO3, M, N, K, stride_pad, true, false, 0));
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dW, dO4, M, N, K, K, false, true, 0));
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> o1(M * N), o2(M * N), o3(M * N), o4(M * N);
        HIP_CHECK(hipMemcpy(o1.data(), dO1, M * N * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o2.data(), dO2, M * N * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o3.data(), dO3, M * N * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o4.data(), dO4, M * N * 4, hipMemcpyDeviceToHost));

        check_parity("BF16 GEMV M=6 unpadded vs CPU FP32", o1, ref, 1e-4f, 1e-4f);
        check_parity("BF16 GEMV M=6 safe-pad vs CPU FP32", o2, ref, 1e-4f, 1e-4f);
        // Verify strict 0-ULP bit-exact identity between unpadded and safe-padded pitch!
        if (memcmp(o1.data(), o2.data(), M * N * 4) != 0) {
            fprintf(stderr, "FAIL [BF16 safe-pad != unpadded bit-exact!]\n");
            exit(1);
        }
        printf("  [PARITY] %-42s PASS (0-ULP bit-identical!)\n", "BF16 safe-pad vs unpadded bitwise");
        check_parity("BF16 GEMV M=6 safe-pad NT vs CPU FP32", o3, ref, 1e-4f, 1e-4f);
        check_parity("BF16 GEMV M=6 k-stagger vs CPU FP32", o4, ref, 1e-4f, 1e-4f);

        // Also test M=1 decode
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWpad, dO2, 1u, N, K, stride_pad, false, false, 0));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> o1m(N), ref1m(ref.begin(), ref.begin() + N);
        HIP_CHECK(hipMemcpy(o1m.data(), dO2, N * 4, hipMemcpyDeviceToHost));
        check_parity("BF16 GEMV M=1 safe-pad vs CPU FP32", o1m, ref1m, 1e-4f, 1e-4f);

        // BF16 WMMA Prefill GEMM with non-multiple M=73, N=192, K=5120
        const uint32_t Mp = 73u;
        std::vector<uint16_t> hXp(Mp * K);
        for (auto& v : hXp) v = host_f32_to_bf16(rand_sym(0.5f));
        std::vector<float> refp(Mp * N, 0.0f);
        for (uint32_t m = 0; m < Mp; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k)
                    s += static_cast<double>(host_bf16_to_f32(hXp[m * K + k])) *
                         static_cast<double>(host_bf16_to_f32(hW[n * K + k]));
                refp[m * N + n] = static_cast<float>(s);
            }
        uint16_t *dXp;
        float *dOp;
        HIP_CHECK(hipMalloc(&dXp, hXp.size() * 2));
        HIP_CHECK(hipMalloc(&dOp, Mp * N * 4));
        HIP_CHECK(hipMemcpy(dXp, hXp.data(), hXp.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(dsv41_gfx1151_bf16_wmma_gemm(dXp, dWpad, dOp, Mp, N, K, stride_pad, 0));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> op(Mp * N);
        HIP_CHECK(hipMemcpy(op.data(), dOp, Mp * N * 4, hipMemcpyDeviceToHost));
        check_parity("BF16 WMMA GEMM M=73 safe-pad vs CPU FP32", op, refp, 2e-4f, 1e-4f);

        HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dWpad));
        HIP_CHECK(hipFree(dO1)); HIP_CHECK(hipFree(dO2)); HIP_CHECK(hipFree(dO3)); HIP_CHECK(hipFree(dO4));
        HIP_CHECK(hipFree(dXp)); HIP_CHECK(hipFree(dOp));
    }

    // 3. Hot-Tier OCP MXFP4 (E2M1 + UE8M0, G=32) Decode GEMV & WMMA Prefill
    {
        const uint32_t M = 68u, N = 192u, K = 1536u;
        const uint32_t code_stride = K / 2u;
        const uint32_t scale_stride = K / 32u;
        std::vector<uint16_t> hX(M * K);
        std::vector<uint8_t> hC(N * code_stride), hS(N * scale_stride);
        for (auto& v : hX) v = host_f32_to_bf16(rand_sym(0.5f));
        for (auto& v : hC) v = static_cast<uint8_t>(xorshift32() & 0xFFu);
        for (auto& v : hS) v = static_cast<uint8_t>(122u + (xorshift32() % 8u)); // 2^-5 .. 2^2

        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t g = 0; g < K / 32u; ++g) {
                    double gs = 0.0;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        uint8_t b = hC[n * code_stride + g * 16u + j];
                        float w0 = host_e2m1_to_f32(b & 0xFu);
                        float w1 = host_e2m1_to_f32((b >> 4u) & 0xFu);
                        gs += static_cast<double>(w0) * host_bf16_to_f32(hX[m * K + g * 32u + j * 2u]);
                        gs += static_cast<double>(w1) * host_bf16_to_f32(hX[m * K + g * 32u + j * 2u + 1u]);
                    }
                    acc += gs * static_cast<double>(host_ue8m0_to_f32(hS[n * scale_stride + g]));
                }
                ref[m * N + n] = static_cast<float>(acc);
            }
        }

        uint16_t *dX;
        uint8_t *dC, *dS;
        float *dO;
        HIP_CHECK(hipMalloc(&dX, hX.size() * 2));
        HIP_CHECK(hipMalloc(&dC, hC.size()));
        HIP_CHECK(hipMalloc(&dS, hS.size()));
        HIP_CHECK(hipMalloc(&dO, M * N * 4));
        HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dC, hC.data(), hC.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dS, hS.data(), hS.size(), hipMemcpyHostToDevice));

        // M=1 decode
        HIP_CHECK(dsv41_gfx1151_mxfp4_gemv(dX, dC, dS, dO, 1u, N, K, code_stride, scale_stride, false, 0));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> o1(N), ref1(ref.begin(), ref.begin() + N);
        HIP_CHECK(hipMemcpy(o1.data(), dO, N * 4, hipMemcpyDeviceToHost));
        check_parity("MXFP4 GEMV M=1 vs CPU FP32", o1, ref1, 2e-4f, 1e-4f);

        // M=6 verify NT
        HIP_CHECK(dsv41_gfx1151_mxfp4_gemv(dX, dC, dS, dO, 6u, N, K, code_stride, scale_stride, true, 0));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> o6(6u * N), ref6(ref.begin(), ref.begin() + 6u * N);
        HIP_CHECK(hipMemcpy(o6.data(), dO, 6u * N * 4, hipMemcpyDeviceToHost));
        check_parity("MXFP4 GEMV M=6 NT vs CPU FP32", o6, ref6, 2e-4f, 1e-4f);

        // M=68 WMMA prefill
        HIP_CHECK(dsv41_gfx1151_mxfp4_wmma_gemm(dX, dC, dS, dO, M, N, K, code_stride, scale_stride, 0));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> ow(M * N);
        HIP_CHECK(hipMemcpy(ow.data(), dO, M * N * 4, hipMemcpyDeviceToHost));
        check_parity("MXFP4 WMMA GEMM M=68 vs CPU FP32", ow, ref, 2e-4f, 1e-4f);

        HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dC)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
    }

    // 4. Cold-Tier SiOQ CPT-FP8 (rate_q4 in {6, 8, 12}, TILE128_FP16 & ROW_U4_G128)
    for (uint32_t rate_q4 : {6u, 8u, 12u}) {
        for (uint32_t smode : {DSV41_SIOQ_SCALE_TILE128_FP16, DSV41_SIOQ_SCALE_ROW_U4_G128}) {
            const uint32_t M = 68u, N = 128u, K = 512u;
            const uint32_t tc_cnt = K / 128u;
            const uint32_t n_sg = N / 32u;
            std::vector<uint16_t> hX(M * K);
            for (auto& v : hX) v = host_f32_to_bf16(rand_sym(0.5f));
            std::vector<uint32_t> hW(static_cast<size_t>(n_sg) * tc_cnt * 32u * rate_q4);
            for (auto& v : hW) v = xorshift32();

            size_t scale_u16_cnt = (smode == DSV41_SIOQ_SCALE_ROW_U4_G128)
                ? (N + ((N * ((tc_cnt + 1u) / 2u) + 1u) / 2u))
                : (static_cast<size_t>(N / 128u) * tc_cnt);
            std::vector<uint16_t> hS(scale_u16_cnt, 0u);
            if (smode == DSV41_SIOQ_SCALE_ROW_U4_G128) {
                for (uint32_t r = 0; r < N; ++r) hS[r] = host_f32_to_f16(0.05f + 0.05f * (r & 7u));
                uint8_t* u4 = reinterpret_cast<uint8_t*>(hS.data() + N);
                uint32_t u4_bytes = (tc_cnt + 1u) >> 1u;
                for (size_t i = 0; i < static_cast<size_t>(N) * u4_bytes; ++i)
                    u4[i] = static_cast<uint8_t>(xorshift32() & 0xFFu);
            } else {
                for (auto& s : hS) s = host_f32_to_f16(0.05f + 0.02f * (xorshift32() & 7u));
            }

            std::vector<float> ref;
            host_cpt_fp8_ref(hX, hW, hS, ref, M, N, K, rate_q4, smode);

            uint16_t *dX, *dS;
            uint32_t *dW;
            float *dO;
            HIP_CHECK(hipMalloc(&dX, hX.size() * 2));
            HIP_CHECK(hipMalloc(&dW, hW.size() * 4));
            HIP_CHECK(hipMalloc(&dS, hS.size() * 2));
            HIP_CHECK(hipMalloc(&dO, M * N * 4));
            HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dW, hW.data(), hW.size() * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dS, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));

            char label[96];
            HIP_CHECK(dsv41_gfx1151_cpt_fp8_gemv(dX, dW, dS, dO, 6u, N, K, rate_q4, smode, true, 0));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> o6(6u * N), ref6(ref.begin(), ref.begin() + 6u * N);
            HIP_CHECK(hipMemcpy(o6.data(), dO, 6u * N * 4, hipMemcpyDeviceToHost));
            snprintf(label, sizeof(label), "CPT-FP8 rq4=%u sm=%u GEMV M=6 NT", rate_q4, smode);
            check_parity(label, o6, ref6, 5e-4f, 1e-4f);

            HIP_CHECK(dsv41_gfx1151_cpt_fp8_wmma_gemm(dX, dW, dS, dO, M, N, K, rate_q4, smode, 0));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> ow(M * N);
            HIP_CHECK(hipMemcpy(ow.data(), dO, M * N * 4, hipMemcpyDeviceToHost));
            snprintf(label, sizeof(label), "CPT-FP8 rq4=%u sm=%u WMMA M=68", rate_q4, smode);
            check_parity(label, ow, ref, 5e-4f, 1e-4f);

            HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
        }
    }

    // 5. Core Primitives: RMSNorm, Clamped SwiGLU, 20-Iter Sinkhorn mHC
    {
        const uint32_t rows = 16u, H = 5120u;
        std::vector<uint16_t> hX(rows * H), hW(H), hO(rows * H);
        for (auto& v : hX) v = host_f32_to_bf16(rand_sym(2.0f));
        for (auto& v : hW) v = host_f32_to_bf16(0.5f + rand_sym(0.5f));
        uint16_t *dX, *dW, *dO;
        HIP_CHECK(hipMalloc(&dX, hX.size() * 2));
        HIP_CHECK(hipMalloc(&dW, hW.size() * 2));
        HIP_CHECK(hipMalloc(&dO, hO.size() * 2));
        HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dW, hW.data(), hW.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(dsv41_gfx1151_rmsnorm(dX, dW, dO, rows, H, 1e-20f, 0));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hO.data(), dO, hO.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_f(rows * H), ref_f(rows * H);
        for (uint32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (uint32_t c = 0; c < H; ++c) {
                double v = host_bf16_to_f32(hX[r * H + c]);
                ss += v * v;
            }
            float inv = 1.0f / sqrtf(static_cast<float>(ss / H) + 1e-20f);
            for (uint32_t c = 0; c < H; ++c) {
                got_f[r * H + c] = host_bf16_to_f32(hO[r * H + c]);
                ref_f[r * H + c] = host_bf16_to_f32(host_f32_to_bf16(
                    host_bf16_to_f32(hX[r * H + c]) * inv * host_bf16_to_f32(hW[c])));
            }
        }
        check_parity("RMSNorm H=5120 eps=1e-20 vs CPU FP32", got_f, ref_f, 2e-2f, 8e-3f);
        HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dO));

        // Clamped SwiGLU (including extreme clamp triggers)
        const uint32_t Wsw = 2304u;
        std::vector<float> hG(rows * Wsw), hU(rows * Wsw), hWt(rows);
        for (size_t i = 0; i < hG.size(); ++i) {
            hG[i] = rand_sym(20.0f); // triggers >10.0 clamp
            hU[i] = rand_sym(20.0f); // triggers +/-10.0 clamp
        }
        for (auto& wt : hWt) wt = 0.25f + fabsf(rand_sym(0.5f));
        float *dG, *dU, *dWt;
        uint16_t *dOutSw;
        HIP_CHECK(hipMalloc(&dG, hG.size() * 4));
        HIP_CHECK(hipMalloc(&dU, hU.size() * 4));
        HIP_CHECK(hipMalloc(&dWt, hWt.size() * 4));
        HIP_CHECK(hipMalloc(&dOutSw, hG.size() * 2));
        HIP_CHECK(hipMemcpy(dG, hG.data(), hG.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dU, hU.data(), hU.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dWt, hWt.data(), hWt.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(dsv41_gfx1151_swiglu_clamped(dG, dU, dWt, dOutSw, rows, Wsw, 10.0f, 0));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint16_t> hOutSw(hG.size());
        HIP_CHECK(hipMemcpy(hOutSw.data(), dOutSw, hOutSw.size() * 2, hipMemcpyDeviceToHost));
        uint32_t sw_mismatches = 0;
        for (size_t i = 0; i < hG.size(); ++i) {
            float g = host_bf16_to_f32(host_f32_to_bf16(hG[i]));
            float u = host_bf16_to_f32(host_f32_to_bf16(hU[i]));
            if (g > 10.0f) g = 10.0f;
            if (u > 10.0f) u = 10.0f;
            if (u < -10.0f) u = -10.0f;
            float v = (g / (1.0f + expf(-g))) * u * hWt[i / Wsw];
            uint16_t ref_b = host_f32_to_bf16(v);
            if (abs((int)hOutSw[i] - (int)ref_b) > 1) sw_mismatches++;
        }
        printf("  [PARITY] %-42s mismatches(>1ULP)=%u  %s\n",
               "Clamped SwiGLU limit=10.0 vs CPU", sw_mismatches, sw_mismatches == 0 ? "PASS" : "FAIL");
        if (sw_mismatches != 0) exit(1);
        HIP_CHECK(hipFree(dG)); HIP_CHECK(hipFree(dU)); HIP_CHECK(hipFree(dWt)); HIP_CHECK(hipFree(dOutSw));

        // 4-Stream 20-Iter Sinkhorn mHC (including +/-1e6 logits testing [-30, +30] tanh clamp!)
        const uint32_t mhc_rows = 32u;
        std::vector<float> hLg(mhc_rows * 24u), hBias(24u, 0.05f), hSc3 = {0.5f, 0.5f, 0.5f};
        for (size_t i = 0; i < hLg.size(); ++i) hLg[i] = (i % 7 == 0) ? ((i & 1) ? 1e6f : -1e6f) : rand_sym(4.0f);
        float *dLg, *dBias, *dSc3, *dPre, *dPost, *dComb;
        HIP_CHECK(hipMalloc(&dLg, hLg.size() * 4));
        HIP_CHECK(hipMalloc(&dBias, 24u * 4));
        HIP_CHECK(hipMalloc(&dSc3, 3u * 4));
        HIP_CHECK(hipMalloc(&dPre, mhc_rows * 4u * 4));
        HIP_CHECK(hipMalloc(&dPost, mhc_rows * 4u * 4));
        HIP_CHECK(hipMalloc(&dComb, mhc_rows * 16u * 4));
        HIP_CHECK(hipMemcpy(dLg, hLg.data(), hLg.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dBias, hBias.data(), 24u * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSc3, hSc3.data(), 3u * 4, hipMemcpyHostToDevice));
        HIP_CHECK(dsv41_gfx1151_mhc_sinkhorn(dLg, dBias, dSc3, dPre, dPost, dComb, mhc_rows, 20u, 1e-6f, 2.0f, 0));
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> hComb(mhc_rows * 16u);
        HIP_CHECK(hipMemcpy(hComb.data(), dComb, hComb.size() * 4, hipMemcpyDeviceToHost));
        float max_ds_err = 0.0f;
        for (uint32_t r = 0; r < mhc_rows; ++r) {
            for (int i = 0; i < 4; ++i) {
                float rsum = 0.0f, csum = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    float rv = hComb[r * 16 + i * 4 + j];
                    float cv = hComb[r * 16 + j * 4 + i];
                    if (!isfinite(rv) || rv < 0.0f) { fprintf(stderr, "FAIL [mHC NaN/neg]\n"); exit(1); }
                    rsum += rv; csum += cv;
                }
                max_ds_err = fmaxf(max_ds_err, fmaxf(fabsf(rsum - 1.0f), fabsf(csum - 1.0f)));
            }
        }
        printf("  [PARITY] %-42s max_doubly_stoch_err=%.3e  %s\n",
               "mHC 20-iter Sinkhorn (+/-1e6 clamp)", max_ds_err, max_ds_err < 1e-4f ? "PASS" : "FAIL");
        if (max_ds_err >= 1e-4f) exit(1);
        HIP_CHECK(hipFree(dLg)); HIP_CHECK(hipFree(dBias)); HIP_CHECK(hipFree(dSc3));
        HIP_CHECK(hipFree(dPre)); HIP_CHECK(hipFree(dPost)); HIP_CHECK(hipFree(dComb));
    }
    printf("=== ALL PARITY SELF-TESTS PASSED ===\n\n");
}

// =========================================================================
// PART 2: Live gfx1151 Hardware Benchmarks
// =========================================================================

template <typename Fn>
static float time_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn(i);
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s));
    HIP_CHECK(hipEventCreate(&e));
    HIP_CHECK(hipEventRecord(s, 0));
    for (int i = 0; i < iters; ++i) fn(i);
    HIP_CHECK(hipEventRecord(e, 0));
    HIP_CHECK(hipEventSynchronize(e));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, s, e));
    HIP_CHECK(hipEventDestroy(s));
    HIP_CHECK(hipEventDestroy(e));
    return ms / static_cast<float>(iters);
}

static void bench_channel_safe_pitch() {
    printf("=== PART 2A: CHANNEL-SAFE != 2048 B PITCH PROOF (COLD LPDDR5X DRAM) ===\n");
    printf("  Shape (M x N x K)      | Mode                           | Stride(B) |  Time(us) | Eff BW (GB/s) | Speedup\n");
    printf("  -----------------------+--------------------------------+-----------+-----------+---------------+--------\n");

    struct Shape { uint32_t M, N, K; const char* tag; };
    const Shape shapes[] = {
        { 1u,   1536u, 5120u, "expert_1536 (M=1)" },
        { 6u,   1536u, 5120u, "expert_1536 (M=6)" },
        { 1u,   2304u, 5120u, "expert_2304 (M=1)" },
        { 6u,   2304u, 5120u, "expert_2304 (M=6)" },
        { 1u,   5120u, 5120u, "dense_5120  (M=1)" },
        { 1u, 129280u, 5120u, "lm_head     (M=1)" },
        { 6u, 129280u, 5120u, "lm_head     (M=6)" },
    };

    for (const auto& sh : shapes) {
        const size_t logical_bytes = static_cast<size_t>(sh.N) * sh.K * 2u;
        // Rotate across >= 160 MiB of distinct weight buffers so 32 MiB MALL never caches weights!
        const uint32_t n_slots = (logical_bytes >= (160ull << 20)) ? 1u
                               : static_cast<uint32_t>(((192ull << 20) + logical_bytes - 1u) / logical_bytes);
        const uint32_t s_conf = sh.K;                                              // 10,240 B = 5 * 2048 B
        const uint32_t s_p64  = dsv41_gfx1151_channel_safe_stride_bf16(sh.K, 64u); // 10,368 B (+128 B)
        const uint32_t s_p128 = dsv41_gfx1151_channel_safe_stride_bf16(sh.K, 128u);// 10,496 B (+256 B)

        uint16_t *dX = nullptr;
        float *dO = nullptr;
        HIP_CHECK(hipMalloc(&dX, static_cast<size_t>(sh.M) * sh.K * 2u));
        HIP_CHECK(hipMalloc(&dO, static_cast<size_t>(sh.M) * sh.N * 4u));
        HIP_CHECK(hipMemset(dX, 0x3C, static_cast<size_t>(sh.M) * sh.K * 2u));

        const int iters = (sh.N >= 100000u) ? 20 : 60;
        const int warmup = (sh.N >= 100000u) ? 5 : 16;

        double base_bw = 0.0;
        struct Mode { const char* name; uint32_t stride; bool nt; bool stagger; };
        const Mode modes[] = {
            { "CONFLICT (stride=5120, 5*2048B)", s_conf, false, false },
            { "SAFE +64 BF16 (10,368 B)",        s_p64,  false, false },
            { "SAFE +128 BF16 (10,496 B)",       s_p128, false, false },
            { "SAFE +128 BF16 + NT (dlc)",       s_p128, true,  false },
            { "ZERO-PAD k-stagger (10,240 B)",   s_conf, false, true  },
        };

        for (int mi = 0; mi < 5; ++mi) {
            const auto& md = modes[mi];
            const size_t slot_elems = static_cast<size_t>(sh.N) * md.stride;
            uint16_t* dW = nullptr;
            HIP_CHECK(hipMalloc(&dW, slot_elems * n_slots * 2u));
            HIP_CHECK(hipMemset(dW, 0x3C, slot_elems * n_slots * 2u));

            float ms = time_ms([&](int it) {
                const uint16_t* wp = dW + static_cast<size_t>(it % n_slots) * slot_elems;
                HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, wp, dO, sh.M, sh.N, sh.K, md.stride, md.nt, md.stagger, 0));
            }, warmup, iters);

            // Useful (logical) weight + activation traffic (counts logical bytes, penalizing pad honestly!)
            const double bytes = static_cast<double>(logical_bytes)
                               + static_cast<double>(sh.M) * (sh.K * 2.0 + sh.N * 4.0);
            const double bw = (bytes / 1e9) / (ms / 1e3);
            if (mi == 0) base_bw = bw;
            printf("  %-22s | %-30s | %9u | %9.1f | %13.2f | %5.2fx\n",
                   mi == 0 ? sh.tag : "", md.name, md.stride * 2u, ms * 1e3f, bw, bw / base_bw);
            HIP_CHECK(hipFree(dW));
        }
        printf("  -----------------------+--------------------------------+-----------+-----------+---------------+--------\n");
        HIP_CHECK(hipFree(dX));
        HIP_CHECK(hipFree(dO));
    }
    printf("\n");
}

static void bench_sparse_gated_mall() {
    printf("=== PART 2B: SPARSE-GATED 32 MiB MALL POLICY PROOF (ctx < 8192 vs ctx >= 8192) ===\n");
    // Regime A (Short ctx < 8192, active_streams=1):
    //   Hot dense/Markov working set = 16 MiB (N=1600, K=5120 BF16 -> 16.38 MiB, fits in 32 MiB MALL!)
    //   Interleaved with 48 MiB cold expert sweep (N=4608, K=5120 BF16 -> 47.19 MiB > 32 MiB MALL!)
    const uint32_t K = 5120u;
    const uint32_t stride_safe = dsv41_gfx1151_channel_safe_stride_bf16(K, 128u);
    const uint32_t N_hot = 1536u;   // ~16.1 MiB -> fits inside 32 MiB MALL!
    const uint32_t N_cold = 4608u;  // ~48.4 MiB -> > 32 MiB MALL!

    uint16_t *dX, *dWhot, *dWcold;
    float *dOh, *dOc;
    uint32_t *dSink;
    HIP_CHECK(hipMalloc(&dX, K * 2u));
    HIP_CHECK(hipMalloc(&dWhot, static_cast<size_t>(N_hot) * stride_safe * 2u));
    HIP_CHECK(hipMalloc(&dWcold, static_cast<size_t>(N_cold) * stride_safe * 2u));
    HIP_CHECK(hipMalloc(&dOh, N_hot * 4u));
    HIP_CHECK(hipMalloc(&dOc, N_cold * 4u));
    HIP_CHECK(hipMalloc(&dSink, 4u));
    HIP_CHECK(hipMemset(dX, 0x3C, K * 2u));
    HIP_CHECK(hipMemset(dWhot, 0x3C, static_cast<size_t>(N_hot) * stride_safe * 2u));
    HIP_CHECK(hipMemset(dWcold, 0x3C, static_cast<size_t>(N_cold) * stride_safe * 2u));

    const double hot_bytes  = static_cast<double>(N_hot) * K * 2.0;
    const double cold_bytes = static_cast<double>(N_cold) * K * 2.0;
    const size_t hot_alloc_bytes = static_cast<size_t>(N_hot) * stride_safe * 2u;

    // Baseline 1: Pure MALL-resident hot dense (no cold sweep) -> shows peak 32 MiB MALL BW
    float ms_mall_peak = time_ms([&](int) {
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWhot, dOh, 1u, N_hot, K, stride_safe, false, false, 0));
    }, 20, 100);

    // Baseline 2: Unpolicied (normal loads on 48 MiB cold sweep -> EVICTS 16 MiB hot dense from MALL!)
    float ms_unpolicied_hot_only = 0.0f;
    float ms_unpolicied_total = 0.0f;
    {
        hipEvent_t s0, s1, s2;
        HIP_CHECK(hipEventCreate(&s0)); HIP_CHECK(hipEventCreate(&s1)); HIP_CHECK(hipEventCreate(&s2));
        for (int i = 0; i < 10; ++i) {
            HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWcold, dOc, 1u, N_cold, K, stride_safe, false, false, 0));
            HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWhot, dOh, 1u, N_hot, K, stride_safe, false, false, 0));
        }
        HIP_CHECK(hipDeviceSynchronize());
        double tot_h = 0.0, tot_all = 0.0;
        for (int i = 0; i < 40; ++i) {
            HIP_CHECK(hipEventRecord(s0, 0));
            HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWcold, dOc, 1u, N_cold, K, stride_safe, false, false, 0));
            HIP_CHECK(hipEventRecord(s1, 0));
            HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWhot, dOh, 1u, N_hot, K, stride_safe, false, false, 0));
            HIP_CHECK(hipEventRecord(s2, 0));
            HIP_CHECK(hipEventSynchronize(s2));
            float a = 0.f, b = 0.f;
            HIP_CHECK(hipEventElapsedTime(&a, s1, s2));
            HIP_CHECK(hipEventElapsedTime(&b, s0, s2));
            tot_h += a; tot_all += b;
        }
        ms_unpolicied_hot_only = static_cast<float>(tot_h / 40.0);
        ms_unpolicied_total    = static_cast<float>(tot_all / 40.0);
        HIP_CHECK(hipEventDestroy(s0)); HIP_CHECK(hipEventDestroy(s1)); HIP_CHECK(hipEventDestroy(s2));
    }

    // Policy ON (ctx=2048 < 8192): NT cold sweep preserves 16 MiB hot dense in 32 MiB MALL!
    float ms_nt_hot_only = 0.0f;
    float ms_nt_total = 0.0f;
    {
        Dsv41MallPolicy pol = dsv41_gfx1151_mall_policy(2048u, 1u);
        hipEvent_t s0, s1, s2;
        HIP_CHECK(hipEventCreate(&s0)); HIP_CHECK(hipEventCreate(&s1)); HIP_CHECK(hipEventCreate(&s2));
        // Warm hot dense once via MALL prefetch
        HIP_CHECK(dsv41_gfx1151_mall_prefetch(dWhot, hot_alloc_bytes, &pol, dSink, 0));
        for (int i = 0; i < 10; ++i) {
            HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWcold, dOc, 1u, N_cold, K, stride_safe, pol.use_nontemporal_cold, false, 0));
            HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWhot, dOh, 1u, N_hot, K, stride_safe, false, false, 0));
        }
        HIP_CHECK(hipDeviceSynchronize());
        double tot_h = 0.0, tot_all = 0.0;
        for (int i = 0; i < 40; ++i) {
            HIP_CHECK(hipEventRecord(s0, 0));
            HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWcold, dOc, 1u, N_cold, K, stride_safe, pol.use_nontemporal_cold, false, 0));
            HIP_CHECK(hipEventRecord(s1, 0));
            HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWhot, dOh, 1u, N_hot, K, stride_safe, false, false, 0));
            HIP_CHECK(hipEventRecord(s2, 0));
            HIP_CHECK(hipEventSynchronize(s2));
            float a = 0.f, b = 0.f;
            HIP_CHECK(hipEventElapsedTime(&a, s1, s2));
            HIP_CHECK(hipEventElapsedTime(&b, s0, s2));
            tot_h += a; tot_all += b;
        }
        ms_nt_hot_only = static_cast<float>(tot_h / 40.0);
        ms_nt_total    = static_cast<float>(tot_all / 40.0);
        HIP_CHECK(hipEventDestroy(s0)); HIP_CHECK(hipEventDestroy(s1)); HIP_CHECK(hipEventDestroy(s2));
    }

    // Regime B (Deep ctx = 16384 >= 8192): compare unconditional prefetch overhead vs sparse-gated OFF
    const Dsv41MallPolicy pol_forced = dsv41_gfx1151_mall_policy(1024u, 1u);
    const Dsv41MallPolicy pol_gated  = dsv41_gfx1151_mall_policy(16384u, 1u);
    // Simulate 40 MiB sparse KV thrash + 16 MiB dense
    float ms_deep_forced = time_ms([&](int) {
        HIP_CHECK(dsv41_gfx1151_mall_prefetch(dWhot, hot_alloc_bytes, &pol_forced, dSink, 0));
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWcold, dOc, 1u, N_cold, K, stride_safe, false, false, 0));
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWhot, dOh, 1u, N_hot, K, stride_safe, false, false, 0));
    }, 10, 30);
    float ms_deep_gated = time_ms([&](int) {
        HIP_CHECK(dsv41_gfx1151_mall_prefetch(dWhot, hot_alloc_bytes, &pol_gated, dSink, 0));
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWcold, dOc, 1u, N_cold, K, stride_safe, false, false, 0));
        HIP_CHECK(dsv41_gfx1151_bf16_gemv(dX, dWhot, dOh, 1u, N_hot, K, stride_safe, false, false, 0));
    }, 10, 30);

    printf("  Peak 32 MiB MALL-resident 15.7 MiB hot dense:  %7.1f us  (%.2f GB/s)\n",
           ms_mall_peak * 1e3f, (hot_bytes / 1e9) / (ms_mall_peak / 1e3));
    printf("  Short-ctx (2K) Unpolicied (normal cold sweep): hot=%6.1f us (%.1f GB/s) | total=%6.1f us (%.1f GB/s)\n",
           ms_unpolicied_hot_only * 1e3f, (hot_bytes / 1e9) / (ms_unpolicied_hot_only / 1e3),
           ms_unpolicied_total * 1e3f, ((hot_bytes + cold_bytes) / 1e9) / (ms_unpolicied_total / 1e3));
    printf("  Short-ctx (2K) MALL-Gated ON (NT cold sweep):  hot=%6.1f us (%.1f GB/s) | total=%6.1f us (%.1f GB/s) [hot %.2fx, total %.2fx]\n",
           ms_nt_hot_only * 1e3f, (hot_bytes / 1e9) / (ms_nt_hot_only / 1e3),
           ms_nt_total * 1e3f, ((hot_bytes + cold_bytes) / 1e9) / (ms_nt_total / 1e3),
           ms_unpolicied_hot_only / ms_nt_hot_only, ms_unpolicied_total / ms_nt_total);
    printf("  Deep-ctx (16K) Unconditional prefetch:         total=%6.1f us\n", ms_deep_forced * 1e3f);
    printf("  Deep-ctx (16K) Sparse-Gated OFF (ctx>=8192):   total=%6.1f us  (saves %.1f us / +%.1f%%)\n\n",
           ms_deep_gated * 1e3f, (ms_deep_forced - ms_deep_gated) * 1e3f,
           100.0f * (ms_deep_forced - ms_deep_gated) / ms_deep_forced);

    HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dWhot)); HIP_CHECK(hipFree(dWcold));
    HIP_CHECK(hipFree(dOh)); HIP_CHECK(hipFree(dOc)); HIP_CHECK(hipFree(dSink));
}

static void bench_mxfp4_and_cpt_fp8() {
    printf("=== PART 2C: HOT MXFP4 & COLD CPT-FP8 DECODE GEMV (COLD LPDDR5X DRAM) ===\n");
    printf("  Kernel / Format                  | Shape (M x N x K) |  Time(us) | Raw BW (GB/s) | Equiv BF16 BW\n");
    printf("  ---------------------------------+-------------------+-----------+---------------+--------------\n");

    struct DShape { uint32_t M, N, K; };
    const DShape dshapes[] = {
        { 1u, 1536u, 5120u },
        { 6u, 1536u, 5120u },
        { 1u, 2304u, 5120u },
        { 6u, 2304u, 5120u },
        { 1u, 5120u, 1536u },
        { 1u, 5120u, 2304u },
    };

    // MXFP4 decode (rotating >= 160 MiB bank so cold DRAM!)
    for (const auto& s : dshapes) {
        const uint32_t c_stride = s.K / 2u;
        const uint32_t s_stride = s.K / 32u;
        const size_t slot_c = static_cast<size_t>(s.N) * c_stride;
        const size_t slot_s = static_cast<size_t>(s.N) * s_stride;
        const size_t slot_tot = slot_c + slot_s;
        const uint32_t n_slots = static_cast<uint32_t>(((160ull << 20) + slot_tot - 1u) / slot_tot);

        uint16_t *dX; uint8_t *dC, *dS; float *dO;
        HIP_CHECK(hipMalloc(&dX, static_cast<size_t>(s.M) * s.K * 2u));
        HIP_CHECK(hipMalloc(&dC, slot_c * n_slots));
        HIP_CHECK(hipMalloc(&dS, slot_s * n_slots));
        HIP_CHECK(hipMalloc(&dO, static_cast<size_t>(s.M) * s.N * 4u));
        HIP_CHECK(hipMemset(dX, 0x3C, static_cast<size_t>(s.M) * s.K * 2u));
        HIP_CHECK(hipMemset(dC, 0x22, slot_c * n_slots));
        HIP_CHECK(hipMemset(dS, 127, slot_s * n_slots));

        float ms = time_ms([&](int it) {
            size_t sl = static_cast<size_t>(it % n_slots);
            HIP_CHECK(dsv41_gfx1151_mxfp4_gemv(dX, dC + sl * slot_c, dS + sl * slot_s,
                                               dO, s.M, s.N, s.K, c_stride, s_stride, false, 0));
        }, 16, 80);
        const double raw_bw = (static_cast<double>(slot_tot) / 1e9) / (ms / 1e3);
        const double eq_bw  = (static_cast<double>(s.N) * s.K * 2.0 / 1e9) / (ms / 1e3);
        printf("  %-32s | %2ux%5ux%-5u   | %9.1f | %13.2f | %10.1f GB/s\n",
               "MXFP4 (E2M1+UE8M0, 4.25 bpw)", s.M, s.N, s.K, ms * 1e3f, raw_bw, eq_bw);
        HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dC)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
    }

    // CPT-FP8 decode (rate_q4 in {6 (1.5bpw), 8 (2.0bpw), 12 (3.0bpw)}, ROW_U4_G128)
    for (uint32_t rq4 : {6u, 8u, 12u}) {
        const DShape cshapes[] = {
            { 1u, 1536u, 5120u },
            { 6u, 1536u, 5120u },
            { 1u, 2304u, 5120u },
            { 6u, 2304u, 5120u },
            { 1u, 5120u, 2304u },
        };
        for (const auto& s : cshapes) {
            const uint32_t tc_cnt = s.K / 128u;
            const uint32_t n_sg = s.N / 32u;
            const size_t slot_w_u32 = static_cast<size_t>(n_sg) * tc_cnt * 32u * rq4;
            const size_t slot_w_b = slot_w_u32 * 4u;
            const size_t slot_s_u16 = s.N + ((s.N * ((tc_cnt + 1u) / 2u) + 1u) / 2u);
            const size_t slot_s_b = slot_s_u16 * 2u;
            const size_t slot_tot = slot_w_b + slot_s_b;
            const uint32_t n_slots = static_cast<uint32_t>(((160ull << 20) + slot_tot - 1u) / slot_tot);

            uint16_t *dX, *dS; uint32_t *dW; float *dO;
            HIP_CHECK(hipMalloc(&dX, static_cast<size_t>(s.M) * s.K * 2u));
            HIP_CHECK(hipMalloc(&dW, slot_w_b * n_slots));
            HIP_CHECK(hipMalloc(&dS, slot_s_b * n_slots));
            HIP_CHECK(hipMalloc(&dO, static_cast<size_t>(s.M) * s.N * 4u));
            HIP_CHECK(hipMemset(dX, 0x3C, static_cast<size_t>(s.M) * s.K * 2u));
            HIP_CHECK(hipMemset(dW, 0x5A, slot_w_b * n_slots));
            HIP_CHECK(hipMemset(dS, 0x3C, slot_s_b * n_slots));

            float ms = time_ms([&](int it) {
                size_t sl = static_cast<size_t>(it % n_slots);
                HIP_CHECK(dsv41_gfx1151_cpt_fp8_gemv(dX, dW + sl * slot_w_u32, dS + sl * slot_s_u16,
                                                     dO, s.M, s.N, s.K, rq4, DSV41_SIOQ_SCALE_ROW_U4_G128, true, 0));
            }, 16, 80);
            const double raw_bw = (static_cast<double>(slot_tot) / 1e9) / (ms / 1e3);
            const double eq_bw  = (static_cast<double>(s.N) * s.K * 2.0 / 1e9) / (ms / 1e3);
            char lbl[48];
            snprintf(lbl, sizeof(lbl), "CPT-FP8 rq4=%2u (%.2f bpw, NT)", rq4, rq4 * 0.25);
            printf("  %-32s | %2ux%5ux%-5u   | %9.1f | %13.2f | %10.1f GB/s\n",
                   lbl, s.M, s.N, s.K, ms * 1e3f, raw_bw, eq_bw);
            HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dO));
        }
    }
    printf("\n");

    printf("=== PART 2D: WAVE32 2-WG/CU WMMA PREFILL GEMM (BF16, MXFP4, CPT-FP8) ===\n");
    printf("  Kernel / Format                  | Shape (M x N x K)    |  Time(ms) |  TFLOPS\n");
    printf("  ---------------------------------+----------------------+-----------+--------\n");

    struct PShape { uint32_t M, N, K; };
    const PShape pshapes[] = {
        { 1024u, 1536u, 5120u },
        { 1024u, 2304u, 5120u },
        { 1024u, 5120u, 5120u },
        { 4096u, 2304u, 5120u },
    };
    for (const auto& s : pshapes) {
        const double flops = 2.0 * s.M * s.N * s.K;
        const uint32_t stride_safe = dsv41_gfx1151_channel_safe_stride_bf16(s.K, 128u);

        uint16_t *dX, *dWbf; float *dO;
        HIP_CHECK(hipMalloc(&dX, static_cast<size_t>(s.M) * s.K * 2u));
        HIP_CHECK(hipMalloc(&dWbf, static_cast<size_t>(s.N) * stride_safe * 2u));
        HIP_CHECK(hipMalloc(&dO, static_cast<size_t>(s.M) * s.N * 4u));
        HIP_CHECK(hipMemset(dX, 0x3C, static_cast<size_t>(s.M) * s.K * 2u));
        HIP_CHECK(hipMemset(dWbf, 0x3C, static_cast<size_t>(s.N) * stride_safe * 2u));

        float ms_bf = time_ms([&](int) {
            HIP_CHECK(dsv41_gfx1151_bf16_wmma_gemm(dX, dWbf, dO, s.M, s.N, s.K, stride_safe, 0));
        }, 5, 25);
        printf("  %-32s | %4ux%5ux%-5u    | %9.3f | %7.2f\n",
               "BF16 WMMA (BM64xBN128, safe)", s.M, s.N, s.K, ms_bf, (flops / 1e12) / (ms_bf / 1e3));
        HIP_CHECK(hipFree(dWbf));

        // MXFP4 WMMA
        uint8_t *dC, *dS;
        HIP_CHECK(hipMalloc(&dC, static_cast<size_t>(s.N) * (s.K / 2u)));
        HIP_CHECK(hipMalloc(&dS, static_cast<size_t>(s.N) * (s.K / 32u)));
        HIP_CHECK(hipMemset(dC, 0x22, static_cast<size_t>(s.N) * (s.K / 2u)));
        HIP_CHECK(hipMemset(dS, 127, static_cast<size_t>(s.N) * (s.K / 32u)));
        float ms_mx = time_ms([&](int) {
            HIP_CHECK(dsv41_gfx1151_mxfp4_wmma_gemm(dX, dC, dS, dO, s.M, s.N, s.K, s.K / 2u, s.K / 32u, 0));
        }, 5, 25);
        printf("  %-32s | %4ux%5ux%-5u    | %9.3f | %7.2f\n",
               "MXFP4 WMMA (BM64xBN64)", s.M, s.N, s.K, ms_mx, (flops / 1e12) / (ms_mx / 1e3));
        HIP_CHECK(hipFree(dC)); HIP_CHECK(hipFree(dS));

        // CPT-FP8 WMMA (rq4 = 6, 8)
        for (uint32_t rq4 : {6u, 8u}) {
            const uint32_t tc_cnt = s.K / 128u;
            const size_t w_b = static_cast<size_t>(s.N / 32u) * tc_cnt * 32u * rq4 * 4u;
            const size_t s_u16 = s.N + ((s.N * ((tc_cnt + 1u) / 2u) + 1u) / 2u);
            uint32_t *dWc; uint16_t *dSc;
            HIP_CHECK(hipMalloc(&dWc, w_b));
            HIP_CHECK(hipMalloc(&dSc, s_u16 * 2u));
            HIP_CHECK(hipMemset(dWc, 0x5A, w_b));
            HIP_CHECK(hipMemset(dSc, 0x3C, s_u16 * 2u));
            float ms_c = time_ms([&](int) {
                HIP_CHECK(dsv41_gfx1151_cpt_fp8_wmma_gemm(dX, dWc, dSc, dO, s.M, s.N, s.K, rq4, DSV41_SIOQ_SCALE_ROW_U4_G128, 0));
            }, 5, 25);
            char lbl[48];
            snprintf(lbl, sizeof(lbl), "CPT-FP8 rq4=%u WMMA (BM64xBN64)", rq4);
            printf("  %-32s | %4ux%5ux%-5u    | %9.3f | %7.2f\n",
                   lbl, s.M, s.N, s.K, ms_c, (flops / 1e12) / (ms_c / 1e3));
            HIP_CHECK(hipFree(dWc)); HIP_CHECK(hipFree(dSc));
        }

        HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dO));
    }
    printf("\n");
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("=========================================================================\n");
    printf("DeepSeek-V4.1-Flash-1214 gfx1151 Kernel Library Self-Test & Benchmark\n");
    printf("Device: %s (%s) | CUs=%d | Wave=%d | L2=%.1f MiB | SharedMem/CU=%zu B\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize,
           prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerBlock);
    printf("=========================================================================\n\n");

    run_parity_tests();
    bench_channel_safe_pitch();
    bench_sparse_gated_mall();
    bench_mxfp4_and_cpt_fp8();
    printf("ALL CHECKS AND BENCHMARKS COMPLETED SUCCESSFULLY.\n");
    return 0;
}
