// SiOQ v0.9.8 IntactKV(16) + SWA(64) + ASYM_KV (K:Q8_G32 / V:Q4_G32) + ZenAttention 1-FMA
// Qwen4 QSA Metal kernels (head_dim = 256, 8 groups of 32).
//
// K buffer layout per layer (16-byte aligned):
//   [0 .. 80 * KVH * 256 * 2)      : BF16 pin ring (slots 0..15 IntactKV sinks, 16..79 SWA(64) ring)
//   [pin_bytes ..)                 : [cap][KVH] packed Q8_G32 blocks:
//                                    each 272B head = half scales[8] (16B) + int8_t codes[256] (256B)
// V buffer layout per layer (16-byte aligned):
//   [0 .. 80 * KVH * 256 * 2)      : BF16 pin ring (slots 0..15 IntactKV sinks, 16..79 SWA(64) ring)
//   [pin_bytes ..)                 : [cap][KVH] packed ASYM Q4_G32 blocks:
//                                    each 160B head = half2 scale_min[8] (32B) + uint8_t nibbles[128] (128B)

#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;

struct QsaAsymWriteArgs {
    uint rows;
    uint start;
    uint kv;
    uint proj_w;
    uint index_dim;
    uint v_off;
    uint ik_off;
    uint pad0;
};

struct QsaAsymAttnArgs {
    uint rows;
    uint heads;
    uint kv;
    uint ids_stride;
    float zen_alpha; // scale = 1/sqrt(256) = 0.0625
    float zen_beta;  // ZenAttention 1-FMA bias stabilization (default 0.0f)
    uint written_end; // p.start + p.rows: exact end of SWA(64) ring validity
    uint pad1;
};

// Grid: (kv + 1, rows, 1), Threads: 256 (8 simdgroups of 32 = 1 simdgroup per 32-elem group).
// tg.x < kv: writes K (BF16 pin + Q8_G32) and V (BF16 pin + ASYM Q4_G32) for head kvh = tg.x, row r = tg.y.
// tg.x == kv: copies BF16 index_k for row r = tg.y (exact lossless QSA indexer).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_kv_asym_write(
    const device bfloat16_t* proj [[buffer(0)]],
    const device bfloat16_t* k_scratch [[buffer(1)]],
    device uint8_t* k_cache [[buffer(2)]],
    device uint8_t* v_cache [[buffer(3)]],
    device bfloat16_t* ik_cache [[buffer(4)]],
    constant QsaAsymWriteArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.y;
    if (r >= a.rows) return;
    const uint pos = a.start + r;

    if (tg.x == a.kv) {
        if (tid < a.index_dim) {
            ik_cache[(size_t)pos * a.index_dim + tid] =
                proj[(size_t)r * a.proj_w + a.ik_off + tid];
        }
        return;
    }

    const uint kvh = tg.x;
    const size_t pin_bytes = (size_t)80u * a.kv * 256u * 2u;
    device bfloat16_t* k_pin = reinterpret_cast<device bfloat16_t*>(k_cache);
    device bfloat16_t* v_pin = reinterpret_cast<device bfloat16_t*>(v_cache);

    const bfloat16_t kb = k_scratch[((size_t)r * a.kv + kvh) * 256u + tid];
    const bfloat16_t vb = proj[(size_t)r * a.proj_w + a.v_off + (size_t)kvh * 256u + tid];

    // Write lossless IntactKV(16) sink slot if pos < 16, and SWA(64) ring slot ONLY for the final 64
    // positions of this batch so every ring slot has at most one writer (100% race-free for any prefill batch!).
    if (pos < 16u) {
        const size_t s_off = ((size_t)pos * a.kv + kvh) * 256u + tid;
        k_pin[s_off] = kb;
        v_pin[s_off] = vb;
    }
    const uint written_end = a.start + a.rows;
    const uint swa_start = (written_end > 64u) ? (written_end - 64u) : 0u;
    if (pos >= swa_start) {
        const size_t w_off = ((size_t)(16u + (pos & 63u)) * a.kv + kvh) * 256u + tid;
        k_pin[w_off] = kb;
        v_pin[w_off] = vb;
    }

    // Quantize K -> Q8_G32 (each simdgroup sg=0..7 owns one 32-element group, lane=0..31).
    const float kf = float(kb);
    const float k_amax = simd_max(fabs(kf));
    const half k_sc_h = half(k_amax > 1e-12f ? (k_amax * (1.0f / 127.0f)) : 0.0f);
    const float k_sc = float(k_sc_h);
    const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
    const int k_q = clamp(int(rint(kf * k_inv)), -127, 127);

    device uint8_t* k_head = k_cache + pin_bytes + ((size_t)pos * a.kv + kvh) * 272u;
    if (lane == 0u) {
        reinterpret_cast<device half*>(k_head)[sg] = k_sc_h;
    }
    reinterpret_cast<device int8_t*>(k_head + 16u)[tid] = int8_t(k_q);

    // Quantize V -> ASYM Q4_G32 (scale + min per 32 elements, 2 nibbles packed per byte).
    const float vf = float(vb);
    const float v_min_f = simd_min(vf);
    const float v_max_f = simd_max(vf);
    const half v_min_h = half(v_min_f);
    const float v_min_rt = float(v_min_h);
    const float v_span = max(0.0f, v_max_f - v_min_rt);
    const half v_sc_h = half(v_span > 1e-12f ? (v_span * (1.0f / 15.0f)) : 0.0f);
    const float v_sc = float(v_sc_h);
    const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;
    const uint v_q = uint(clamp(int(rint((vf - v_min_rt) * v_inv)), 0, 15));
    const uint v_q_hi = simd_shuffle_down(v_q, 1u);

    device uint8_t* v_head = v_cache + pin_bytes + ((size_t)pos * a.kv + kvh) * 160u;
    if (lane == 0u) {
        reinterpret_cast<device half2*>(v_head)[sg] = half2(v_sc_h, v_min_h);
    }
    if ((lane & 1u) == 0u) {
        (v_head + 32u)[sg * 16u + (lane >> 1u)] = uint8_t(v_q | (v_q_hi << 4u));
    }
}

// Drop-in replacement for qwen4_attn_parts reading IntactKV(16)+SWA(64) BF16 pins + Q8_G32 K + ASYM Q4_G32 V
// with ZenAttention 1-FMA logit stabilization & algebraic V unpack.
// Grid: (heads, rows, parts=16), Threads: 256 (8 simdgroups x 32 lanes, each lane owns 8 dims in group lane>>2).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_attn_parts_asym(
    const device bfloat16_t* Q [[buffer(0)]],
    const device uint8_t* Kc [[buffer(1)]],
    const device uint8_t* Vc [[buffer(2)]],
    const device int32_t* IDS [[buffer(3)]],
    const device int32_t* KEYS [[buffer(4)]],
    const device int32_t* SPARSE [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device float* PM [[buffer(7)]],
    constant QsaAsymAttnArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint P = 16u;
    constexpr uint D = 256u;
    constexpr uint PER = 8u;

    const uint h = tg.x;
    const uint r = tg.y;
    const uint part = tg.z;
    const uint kvh = h / (a.heads / a.kv);
    const uint nkeys = uint(KEYS[r]);
    const bool sparse = (SPARSE[r] != 0);

    const uint chunk = (nkeys + P - 1u) / P;
    const uint lo = part * chunk;
    const uint hi = min(lo + chunk, nkeys);

    const size_t at0 = ((size_t)r * a.heads + h) * P + part;
    if (lo >= hi) {
        PO[at0 * D + tid] = 0.0f;
        if (tid == 0u) {
            PM[at0 * 2u] = -INFINITY;
            PM[at0 * 2u + 1u] = 0.0f;
        }
        return;
    }

    // SWA(64) ring holds exact lossless BF16 for [written_end - 64 .. written_end - 1] (never overwritten
    // by later rows in the same prefill batch); IntactKV(16) holds permanent lossless BF16 for [0 .. 15].
    const device int32_t* ids = IDS + (size_t)r * a.ids_stride;
    const uint swa_start = (a.written_end > 64u) ? (a.written_end - 64u) : 0u;

    const size_t pin_bytes = (size_t)80u * a.kv * D * 2u;
    const device bfloat16_t* k_pin = reinterpret_cast<const device bfloat16_t*>(Kc);
    const device bfloat16_t* v_pin = reinterpret_cast<const device bfloat16_t*>(Vc);
    const device uint8_t* k_q8_base = Kc + pin_bytes;
    const device uint8_t* v_q4_base = Vc + pin_bytes;

    // Load query vector (8 dims per lane, all within group g_idx = lane >> 2).
    const device bfloat16_t* qptr = Q + ((size_t)r * a.heads + h) * D + lane * PER;
    float q[PER];
    {
        const bfloat4 q0 = *reinterpret_cast<const device bfloat4*>(qptr);
        const bfloat4 q1 = *reinterpret_cast<const device bfloat4*>(qptr + 4u);
        q[0] = float(q0.x); q[1] = float(q0.y); q[2] = float(q0.z); q[3] = float(q0.w);
        q[4] = float(q1.x); q[5] = float(q1.y); q[6] = float(q1.z); q[7] = float(q1.w);
    }

    const uint g_idx = lane >> 2u;       // 0..7 (32-element group)
    const uint d_off = lane * PER;       // 0..248 step 8
    const uint v_byte_off = 32u + lane * 4u; // 4 packed bytes = 8 u4 nibbles

    float acc[PER] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint j = lo + sg; j < hi; j += 8u) {
        const uint tok = sparse ? uint(ids[j]) : j;
        const bool is_pin = (tok < 16u) || (tok >= swa_start);
        float sc = 0.0f;
        if (is_pin) {
            const uint pslot = (tok < 16u) ? tok : (16u + (tok & 63u));
            const device bfloat16_t* kp = k_pin + ((size_t)pslot * a.kv + kvh) * D + d_off;
            const bfloat4 k0 = *reinterpret_cast<const device bfloat4*>(kp);
            const bfloat4 k1 = *reinterpret_cast<const device bfloat4*>(kp + 4u);
            sc = fma(q[0], float(k0.x), sc); sc = fma(q[1], float(k0.y), sc);
            sc = fma(q[2], float(k0.z), sc); sc = fma(q[3], float(k0.w), sc);
            sc = fma(q[4], float(k1.x), sc); sc = fma(q[5], float(k1.y), sc);
            sc = fma(q[6], float(k1.z), sc); sc = fma(q[7], float(k1.w), sc);
        } else {
            const device uint8_t* kh = k_q8_base + ((size_t)tok * a.kv + kvh) * 272u;
            const float ks = float(reinterpret_cast<const device half*>(kh)[g_idx]);
            const device int8_t* kq = reinterpret_cast<const device int8_t*>(kh + 16u) + d_off;
            const char4 c0 = *reinterpret_cast<const device char4*>(kq);
            const char4 c1 = *reinterpret_cast<const device char4*>(kq + 4u);
            float dot = 0.0f;
            dot = fma(q[0], float(c0.x), dot); dot = fma(q[1], float(c0.y), dot);
            dot = fma(q[2], float(c0.z), dot); dot = fma(q[3], float(c0.w), dot);
            dot = fma(q[4], float(c1.x), dot); dot = fma(q[5], float(c1.y), dot);
            dot = fma(q[6], float(c1.z), dot); dot = fma(q[7], float(c1.w), dot);
            sc = dot * ks;
        }
        sc = simd_sum(sc);
        // ZenAttention 1-FMA logit stabilization
        sc = fma(a.zen_alpha, sc, a.zen_beta);

        const float mn = max(m_val, sc);
        const float ex = (m_val == -INFINITY) ? 0.0f : metal::exp(m_val - mn);
        const float w = metal::exp(sc - mn);
        l_val = fma(l_val, ex, w);
        m_val = mn;

        if (is_pin) {
            const uint pslot = (tok < 16u) ? tok : (16u + (tok & 63u));
            const device bfloat16_t* vp = v_pin + ((size_t)pslot * a.kv + kvh) * D + d_off;
            const bfloat4 v0 = *reinterpret_cast<const device bfloat4*>(vp);
            const bfloat4 v1 = *reinterpret_cast<const device bfloat4*>(vp + 4u);
            acc[0] = fma(acc[0], ex, w * float(v0.x));
            acc[1] = fma(acc[1], ex, w * float(v0.y));
            acc[2] = fma(acc[2], ex, w * float(v0.z));
            acc[3] = fma(acc[3], ex, w * float(v0.w));
            acc[4] = fma(acc[4], ex, w * float(v1.x));
            acc[5] = fma(acc[5], ex, w * float(v1.y));
            acc[6] = fma(acc[6], ex, w * float(v1.z));
            acc[7] = fma(acc[7], ex, w * float(v1.w));
        } else {
            const device uint8_t* vh = v_q4_base + ((size_t)tok * a.kv + kvh) * 160u;
            const half2 sm = reinterpret_cast<const device half2*>(vh)[g_idx];
            const float ws = w * float(sm.x);
            const float wm = w * float(sm.y);
            const uint32_t pk = *reinterpret_cast<const device uint32_t*>(vh + v_byte_off);
            acc[0] = fma(acc[0], ex, fma(ws, float((pk >>  0u) & 0xFu), wm));
            acc[1] = fma(acc[1], ex, fma(ws, float((pk >>  4u) & 0xFu), wm));
            acc[2] = fma(acc[2], ex, fma(ws, float((pk >>  8u) & 0xFu), wm));
            acc[3] = fma(acc[3], ex, fma(ws, float((pk >> 12u) & 0xFu), wm));
            acc[4] = fma(acc[4], ex, fma(ws, float((pk >> 16u) & 0xFu), wm));
            acc[5] = fma(acc[5], ex, fma(ws, float((pk >> 20u) & 0xFu), wm));
            acc[6] = fma(acc[6], ex, fma(ws, float((pk >> 24u) & 0xFu), wm));
            acc[7] = fma(acc[7], ex, fma(ws, float((pk >> 28u) & 0xFu), wm));
        }
    }

    // Reduce the 8 simdgroups within the threadgroup into PO[at0, 0..255] and PM[at0, 0..1].
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * D];
    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    for (uint i = 0u; i < PER; ++i) {
        tg_o[sg * D + d_off + i] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_all = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) m_all = max(m_all, tg_m[s]);
    float l_all = 0.0f;
    float o_all = 0.0f;
    if (m_all != -INFINITY) {
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] != -INFINITY) {
                const float c = metal::exp(tg_m[s] - m_all);
                l_all = fma(tg_l[s], c, l_all);
                o_all = fma(tg_o[s * D + tid], c, o_all);
            }
        }
    }
    PO[at0 * D + tid] = o_all;
    if (tid == 0u) {
        PM[at0 * 2u] = m_all;
        PM[at0 * 2u + 1u] = l_all;
    }
}
