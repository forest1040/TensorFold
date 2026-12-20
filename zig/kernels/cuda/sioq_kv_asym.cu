// SiOQ v0.9.8 IntactKV(16) + SWA(64) + ASYM_KV (K:Q8_G32 / V:Q4_G32) + ZenAttention 1-FMA
// CUDA kernels for Qwen4 QSA (head_dim = 256, 8 groups of 32). Portable across sm_70+ (V100..GB10).
//
// Per-layer K buffer layout (16-byte aligned, matches sioq_kv_asym.zig & qsa_kv_asym.metal):
//   [0 .. 80 * NKV * 256 * 2) : BF16 pin ring ([0..15] IntactKV sinks, [16..79] SWA(64) ring)
//   [pin_bytes ..)            : [cap][NKV] Q8_G32 blocks (272 B/head: half scales[8] + int8_t codes[256])
// Per-layer V buffer layout (16-byte aligned):
//   [0 .. 80 * NKV * 256 * 2) : BF16 pin ring ([0..15] IntactKV sinks, [16..79] SWA(64) ring)
//   [pin_bytes ..)            : [cap][NKV] ASYM Q4_G32 blocks (160 B/head: half2 scale_min[8] + uint8_t nibbles[128])

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"

using namespace tf_glue;

namespace sioq_kv_asym {

constexpr int HD = 256;
constexpr int PIN_TOKENS = 80;       // 16 IntactKV sinks + 64 SWA ring
constexpr int SINK_TOKENS = 16;
constexpr int SWA_WINDOW = 64;
constexpr int K_QUANT_BYTES = 272;   // 8 * (2B fp16 scale + 32B int8)
constexpr int V_QUANT_BYTES = 160;   // 8 * (4B half2 scale+min + 16B packed u4)
constexpr int PER = 8;               // dims per thread in attn_chunks (32 lanes * 8 = 256)

__device__ __forceinline__ int partner(int d, int half) {
    return d < half ? d + half : (d < 2 * half ? d - half : d);
}

__device__ __forceinline__ float rope(float xn, float xpn, int d, int half, int pos, const float* inv) {
    if (d >= 2 * half) return xn;
    const int i = d < half ? d : d - half;
    float s, c;
    sincosf(__fmul_rn(static_cast<float>(pos), inv[i]), &s, &c);
    return d < half ? __fsub_rn(__fmul_rn(xn, c), __fmul_rn(xpn, s)) : __fadd_rn(__fmul_rn(xpn, s), __fmul_rn(xn, c));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_min(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

}  // namespace sioq_kv_asym

// Drop-in replacement for fn_attn_prep writing BF16 pin rings + Q8_G32 K + ASYM Q4_G32 V.
// Grid: (rows, NQ + NKV + NI + 1, 1), Block: 256 threads (8 warps = 1 warp per 32-elem group).
extern "C" __global__ void __launch_bounds__(256) tf_sioq_qwen4_attn_prep_asym(
    const __nv_bfloat16* __restrict__ P,
    const int* __restrict__ POS0,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const float* __restrict__ IW,
    const float* __restrict__ INV,
    __nv_bfloat16* __restrict__ Q,
    uint8_t* __restrict__ KC,
    uint8_t* __restrict__ VC,
    __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC,
    float eps,
    int PW,
    int NQ,
    int NKV,
    int NI,
    int IHD,
    int HALF,
    int ROWS) {
    using namespace sioq_kv_asym;
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    const int pos0 = POS0[0];
    const int pos = pos0 + r;
    const long long row = static_cast<long long>(r) * PW;

    if (head >= NQ + NKV + NI) {
        const long long at = static_cast<long long>(pos) * IHD;
        if (d < IHD) IKC[at + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
        return;
    }

    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const bool live = d < width;
    const long long src = row + (head < NQ
                                     ? head * 2 * HD
                                     : (head < NQ + NKV
                                            ? NQ * 2 * HD + (head - NQ) * HD
                                            : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    const float x = live ? bf(P[src + d]) : 0.0f;
    const float rinv = tf_common::rms_scale(tf_common::block_sum_serial(__fmul_rn(x, x), scratch), width, eps);
    if (!live) return;

    const int p = partner(d, HALF);
    const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), w[d]));
    const float xpn = rbf(__fmul_rn(__fmul_rn(bf(P[src + p]), rinv), w[p]));
    const float roped = rope(xn, xpn, d, HALF, pos, INV);
    const __nv_bfloat16 out = __float2bfloat16_rn(roped);

    if (head < NQ) {
        Q[(static_cast<long long>(r) * NQ + head) * HD + d] = out;
        return;
    }
    if (index) {
        IQ[(static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d] = out;
        return;
    }

    // KV head: write lossless IntactKV(16) + SWA(64) BF16 pin ring (race-free single writer per slot)
    // and quantized Q8_G32 K / ASYM Q4_G32 V.
    const int kvh = head - NQ;
    const __nv_bfloat16 vb = P[row + NQ * 2 * HD + NKV * HD + kvh * HD + d];

    const size_t pin_bytes = static_cast<size_t>(PIN_TOKENS) * NKV * HD * 2u;
    __nv_bfloat16* k_pin = reinterpret_cast<__nv_bfloat16*>(KC);
    __nv_bfloat16* v_pin = reinterpret_cast<__nv_bfloat16*>(VC);

    if (pos < SINK_TOKENS) {
        const size_t s_off = (static_cast<size_t>(pos) * NKV + kvh) * HD + d;
        k_pin[s_off] = out;
        v_pin[s_off] = vb;
    }
    const int written_end = pos0 + ROWS;
    const int swa_start = (written_end > SWA_WINDOW) ? (written_end - SWA_WINDOW) : 0;
    if (pos >= swa_start) {
        const size_t w_off = (static_cast<size_t>(SINK_TOKENS + (pos & 63)) * NKV + kvh) * HD + d;
        k_pin[w_off] = out;
        v_pin[w_off] = vb;
    }

    const int sg = d >> 5;    // 0..7 (one warp per 32-element group)
    const int lane = d & 31;  // 0..31

    // Quantize K -> Q8_G32 (half scales[8] + int8_t codes[256]).
    const float kf = __bfloat162float(out);
    const float k_amax = warp_max(fabsf(kf));
    const __half k_sc_h = __float2half_rn(k_amax > 1e-12f ? (k_amax * (1.0f / 127.0f)) : 0.0f);
    const float k_sc = __half2float(k_sc_h);
    const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
    const int k_q = max(-127, min(127, __float2int_rn(kf * k_inv)));

    uint8_t* k_head = KC + pin_bytes + (static_cast<size_t>(pos) * NKV + kvh) * K_QUANT_BYTES;
    if (lane == 0) reinterpret_cast<__half*>(k_head)[sg] = k_sc_h;
    reinterpret_cast<int8_t*>(k_head + 16u)[d] = static_cast<int8_t>(k_q);

    // Quantize V -> ASYM Q4_G32 (half2 scale_min[8] + uint8_t nibbles[128]).
    const float vf = __bfloat162float(vb);
    const float v_min_f = warp_min(vf);
    const float v_max_f = warp_max(vf);
    const __half v_min_h = __float2half_rn(v_min_f);
    const float v_min_rt = __half2float(v_min_h);
    const float v_span = fmaxf(0.0f, v_max_f - v_min_rt);
    const __half v_sc_h = __float2half_rn(v_span > 1e-12f ? (v_span * (1.0f / 15.0f)) : 0.0f);
    const float v_sc = __half2float(v_sc_h);
    const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;
    const uint32_t v_q = static_cast<uint32_t>(max(0, min(15, __float2int_rn((vf - v_min_rt) * v_inv))));
    const uint32_t v_q_hi = __shfl_down_sync(0xffffffffu, v_q, 1);

    uint8_t* v_head = VC + pin_bytes + (static_cast<size_t>(pos) * NKV + kvh) * V_QUANT_BYTES;
    if (lane == 0) reinterpret_cast<__half2*>(v_head)[sg] = __halves2half2(v_sc_h, v_min_h);
    if ((lane & 1) == 0) v_head[32u + sg * 16 + (lane >> 1)] = static_cast<uint8_t>(v_q | (v_q_hi << 4u));
}

// Drop-in replacement for fn_attn_chunks_one reading IntactKV(16)+SWA(64) BF16 pins + Q8_G32 K + ASYM Q4_G32 V
// with ZenAttention 1-FMA logit stabilization & algebraic V unpack.
// Each CTA owns (row r, kv_head hk, chunk cc) and shares K/V loads across up to 4 query heads per pass.
// Grid: (rows, HK, NCH), Block: 256 threads (8 warps x 32 lanes; lane owns 8 dims starting at lane * 8).
extern "C" __global__ void __launch_bounds__(256) tf_sioq_qwen4_attn_chunks_asym(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ KC,
    const uint8_t* __restrict__ VC,
    const int* __restrict__ POS0,
    float* __restrict__ PO,
    float* __restrict__ PM,
    float* __restrict__ PL,
    const int* __restrict__ IDS,
    const int* __restrict__ NKR,
    const int* __restrict__ SPR,
    int H,
    int HK,
    int G,
    int CH,
    int NCH,
    float SCALE,
    int IDW,
    int QSA,
    int ROWS,
    float ZEN_BETA) {
    using namespace sioq_kv_asym;
    const int r = blockIdx.x;
    const int hk = blockIdx.y;
    const int cc = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_idx = lane >> 2;         // 0..7 (32-element group)
    const int d_off = lane * PER;        // 0..248 step 8
    const int v_byte_off = 32 + lane * 4;

    const int pos0 = POS0[0];
    const bool sparse = (QSA != 0 && SPR[r] != 0);
    const int n = sparse ? NKR[r] : (pos0 + r + 1);
    const int start = cc * CH;
    const int end = min(start + CH, n);

    if (start >= end) {
        for (int i = 0; i < G; ++i) {
            const long long base = (static_cast<long long>(r) * NCH + cc) * H + hk * G + i;
            PO[base * HD + tid] = 0.0f;
            if (tid == 0) {
                PM[base] = -INFINITY;
                PL[base] = 0.0f;
            }
        }
        return;
    }

    const int written_end = pos0 + ROWS;
    const int swa_start = (written_end > SWA_WINDOW) ? (written_end - SWA_WINDOW) : 0;
    const size_t pin_bytes = static_cast<size_t>(PIN_TOKENS) * HK * HD * 2u;
    const __nv_bfloat16* k_pin = reinterpret_cast<const __nv_bfloat16*>(KC);
    const __nv_bfloat16* v_pin = reinterpret_cast<const __nv_bfloat16*>(VC);
    const uint8_t* k_q8_base = KC + pin_bytes;
    const uint8_t* v_q4_base = VC + pin_bytes;
    const int* ids = sparse ? (IDS + static_cast<long long>(r) * IDW) : nullptr;

    __shared__ __nv_bfloat16 sm_q[4][HD];
    __shared__ float sm_m[8][4];
    __shared__ float sm_l[8][4];
    __shared__ float sm_o[8][HD];

    for (int h0 = 0; h0 < G; h0 += 4) {
        const int nh = min(4, G - h0);
        // Load up to 4 query heads into shared memory (BF16: 2 KiB total).
        for (int t = 0; t < nh; ++t) {
            sm_q[t][tid] = Q[(static_cast<long long>(r) * H + hk * G + h0 + t) * HD + tid];
        }
        __syncthreads();

        float m_val[4];
        float l_val[4];
        float acc[4][PER];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            m_val[t] = -INFINITY;
            l_val[t] = 0.0f;
#pragma unroll
            for (int i = 0; i < PER; ++i) acc[t][i] = 0.0f;
        }

        for (int j = start + warp; j < end; j += 8) {
            const int tok = sparse ? ids[j] : j;
            if (tok < 0) continue;
            const bool is_pin = (tok < SINK_TOKENS) || (tok >= swa_start);

            float k_vec[PER];
            if (is_pin) {
                const int pslot = (tok < SINK_TOKENS) ? tok : (SINK_TOKENS + (tok & 63));
                const uint4 kw = *reinterpret_cast<const uint4*>(
                    k_pin + (static_cast<size_t>(pslot) * HK + hk) * HD + d_off);
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
#pragma unroll
                for (int i = 0; i < PER; ++i) k_vec[i] = __bfloat162float(kb[i]);
            } else {
                const uint8_t* kh = k_q8_base + (static_cast<size_t>(tok) * HK + hk) * K_QUANT_BYTES;
                const float ks = __half2float(reinterpret_cast<const __half*>(kh)[g_idx]);
                const uint2 kw = *reinterpret_cast<const uint2*>(kh + 16 + d_off);
                const int8_t* kq = reinterpret_cast<const int8_t*>(&kw);
#pragma unroll
                for (int i = 0; i < PER; ++i) k_vec[i] = static_cast<float>(kq[i]) * ks;
            }

            float v_vec[PER];
            if (is_pin) {
                const int pslot = (tok < SINK_TOKENS) ? tok : (SINK_TOKENS + (tok & 63));
                const uint4 vw = *reinterpret_cast<const uint4*>(
                    v_pin + (static_cast<size_t>(pslot) * HK + hk) * HD + d_off);
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
#pragma unroll
                for (int i = 0; i < PER; ++i) v_vec[i] = __bfloat162float(vb[i]);
            } else {
                const uint8_t* vh = v_q4_base + (static_cast<size_t>(tok) * HK + hk) * V_QUANT_BYTES;
                const __half2 sm = reinterpret_cast<const __half2*>(vh)[g_idx];
                const float vs = __half2float(sm.x);
                const float vm = __half2float(sm.y);
                const uint32_t pk = *reinterpret_cast<const uint32_t*>(vh + v_byte_off);
#pragma unroll
                for (int i = 0; i < PER; ++i) {
                    v_vec[i] = fmaf(static_cast<float>((pk >> (i * 4)) & 0xFu), vs, vm);
                }
            }

            for (int t = 0; t < nh; ++t) {
                const uint4 qw = *reinterpret_cast<const uint4*>(&sm_q[t][d_off]);
                const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qw);
                float sc = 0.0f;
#pragma unroll
                for (int i = 0; i < PER; ++i) sc = fmaf(__bfloat162float(qb[i]), k_vec[i], sc);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, off);
                sc = fmaf(SCALE, sc, ZEN_BETA);

                const float mn = fmaxf(m_val[t], sc);
                const float ex = (m_val[t] == -INFINITY) ? 0.0f : expf(m_val[t] - mn);
                const float wt = expf(sc - mn);
                l_val[t] = fmaf(l_val[t], ex, wt);
                m_val[t] = mn;
#pragma unroll
                for (int i = 0; i < PER; ++i) acc[t][i] = fmaf(acc[t][i], ex, wt * v_vec[i]);
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                sm_m[warp][t] = m_val[t];
                sm_l[warp][t] = l_val[t];
            }
        }
        __syncthreads();

        for (int t = 0; t < nh; ++t) {
#pragma unroll
            for (int i = 0; i < PER; ++i) sm_o[warp][d_off + i] = acc[t][i];
            __syncthreads();

            float m_all = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, sm_m[w][t]);
            float l_all = 0.0f;
            float o_all = 0.0f;
            if (m_all != -INFINITY) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float wm = sm_m[w][t];
                    if (wm != -INFINITY) {
                        const float c = expf(wm - m_all);
                        l_all = fmaf(sm_l[w][t], c, l_all);
                        o_all = fmaf(sm_o[w][tid], c, o_all);
                    }
                }
            }
            const long long base = (static_cast<long long>(r) * NCH + cc) * H + hk * G + h0 + t;
            PO[base * HD + tid] = o_all;
            if (tid == 0) {
                PM[base] = m_all;
                PL[base] = l_all;
            }
            __syncthreads();
        }
    }
}
