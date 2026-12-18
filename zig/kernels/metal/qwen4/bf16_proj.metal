// Fast Metal BF16 projections, fused HC boundary kernels, GPU argmax, and GPU-resident MTP MoE for Qwen4.
#include <metal_stdlib>
using namespace metal;

struct Qwen4Bf16Args { uint rows, n, k, ldy, col_off, act_mode, streams, pad0; };
struct Qwen4HcDownInjectArgs { uint rows, n_down, n_inj, k, ldy_down, ldy_inj, streams, pad0; };
struct Qwen4HcNormArgs { uint rows, hidden, streams; float eps; };
struct Qwen4HcWbNormArgs { uint rows, hidden, streams, round_mid; float eps; uint pad0; };
struct Qwen4HcUpMixArgs { uint rows, hidden, k, streams; };
struct Qwen4MtpExpert { const device bfloat* gate; const device bfloat* up; const device bfloat* down; };
struct Qwen4MtpMoeArgs { uint hidden, inter, num_experts, top_k; };
struct Qwen4QsaCacheArgs { uint rows, start, kv, proj_w, index_dim, v_off, ik_off, write_k; };
struct Qwen4QsaMergeArgs { uint rows, heads, parts, proj_w, round_mid, pad0; };

inline bfloat q4_bf16_post(float x, uint act_mode, uint streams) {
    if (act_mode == 0u) return bfloat(x);
    const float divided = float(bfloat(float(bfloat(x)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (act_mode == 2u) {
        const float sig = float(bfloat((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
        return bfloat(2.0f * sig);
    }
    const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
    return bfloat(silu);
}

// Decode single-row GEMV: 4 simdgroups x 2 cols/sg = 8 cols/TG, 128-bit uint4 loads with 2x K-unroll.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const device bfloat* w0 = W + ulong(j0) * a.k, *w1 = has1 ? (W + ulong(j1) * a.k) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint i = 8u * lane;
    for (; i + 256u < a.k; i += 512u) {
        const uint4 xa = *(const device uint4*)(X + i), xb = *(const device uint4*)(X + i + 256u);
        const uint4 w0a = *(const device uint4*)(w0 + i), w0b = *(const device uint4*)(w0 + i + 256u);
        const uint4 w1a = has1 ? *(const device uint4*)(w1 + i) : uint4(0u);
        const uint4 w1b = has1 ? *(const device uint4*)(w1 + i + 256u) : uint4(0u);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
        acc0 += dot(float4(as_type<bfloat4>(w0a.xy)), xa0) + dot(float4(as_type<bfloat4>(w0a.zw)), xa1);
        acc0 += dot(float4(as_type<bfloat4>(w0b.xy)), xb0) + dot(float4(as_type<bfloat4>(w0b.zw)), xb1);
        if (has1) {
            acc1 += dot(float4(as_type<bfloat4>(w1a.xy)), xa0) + dot(float4(as_type<bfloat4>(w1a.zw)), xa1);
            acc1 += dot(float4(as_type<bfloat4>(w1b.xy)), xb0) + dot(float4(as_type<bfloat4>(w1b.zw)), xb1);
        }
    }
    for (; i < a.k; i += 256u) {
        const uint4 xv = *(const device uint4*)(X + i);
        const uint4 w0v = *(const device uint4*)(w0 + i);
        const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
        acc0 += dot(float4(as_type<bfloat4>(w0v.xy)), x0) + dot(float4(as_type<bfloat4>(w0v.zw)), x1);
        if (has1) {
            const uint4 w1v = *(const device uint4*)(w1 + i);
            acc1 += dot(float4(as_type<bfloat4>(w1v.xy)), x0) + dot(float4(as_type<bfloat4>(w1v.zw)), x1);
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) { Y[a.col_off + j0] = q4_bf16_post(s0, a.act_mode, a.streams); if (has1) Y[a.col_off + j1] = q4_bf16_post(s1, a.act_mode, a.streams); }
}

#define Q4_BF16_ACC_ROW(IDX, ACC, WA, WB, OFF) do { \
    const uint rr = FULL ? (IDX) : min(uint(IDX), active - 1u); \
    const uint4 xv = *(const device uint4*)(X + ulong(base + rr) * a.k + (OFF)); \
    ACC += dot(WA, float4(as_type<bfloat4>(xv.xy))) + dot(WB, float4(as_type<bfloat4>(xv.zw))); \
} while (0)

#define Q4_BF16_ACC_STEP(WA, WB, OFF) do { \
    Q4_BF16_ACC_ROW(0u, a0.x, WA, WB, OFF); \
    if constexpr (ROWS >= 4u) { \
        Q4_BF16_ACC_ROW(1u, a0.y, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(2u, a0.z, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(3u, a0.w, WA, WB, OFF); \
    } \
    if constexpr (ROWS >= 8u) { \
        Q4_BF16_ACC_ROW(4u, a1.x, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(5u, a1.y, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(6u, a1.z, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(7u, a1.w, WA, WB, OFF); \
    } \
    if constexpr (ROWS >= 16u) { \
        Q4_BF16_ACC_ROW(8u, a2.x, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(9u, a2.y, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(10u, a2.z, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(11u, a2.w, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(12u, a3.x, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(13u, a3.y, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(14u, a3.z, WA, WB, OFF); \
        Q4_BF16_ACC_ROW(15u, a3.w, WA, WB, OFF); \
    } \
} while (0)

template <uint ROWS, bool FULL>
__attribute__((always_inline)) inline void q4_bf16_gemv_chunk(
    const device bfloat* X, const device bfloat* w, constant Qwen4Bf16Args& a, device bfloat* Y,
    uint j, uint lane, uint base, uint active
) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    uint i = 8u * lane;
    if constexpr (ROWS <= 8u) {
        for (; i + 256u < a.k; i += 512u) {
            const uint4 wva = *(const device uint4*)(w + i), wvb = *(const device uint4*)(w + i + 256u);
            const float4 wa0 = float4(as_type<bfloat4>(wva.xy)), wb0 = float4(as_type<bfloat4>(wva.zw));
            const float4 wa1 = float4(as_type<bfloat4>(wvb.xy)), wb1 = float4(as_type<bfloat4>(wvb.zw));
            Q4_BF16_ACC_STEP(wa0, wb0, i);
            Q4_BF16_ACC_STEP(wa1, wb1, i + 256u);
        }
    }
    for (; i < a.k; i += 256u) {
        const uint4 wv = *(const device uint4*)(w + i);
        const float4 wa = float4(as_type<bfloat4>(wv.xy)), wb = float4(as_type<bfloat4>(wv.zw));
        Q4_BF16_ACC_STEP(wa, wb, i);
    }
    #define Q4_BF16_GEMV_ST(IDX, ACC) do { \
        const float s = simd_sum(ACC); \
        if (lane == 0u && (FULL || (IDX) < active)) Y[ulong(base + (IDX)) * a.ldy + a.col_off + j] = q4_bf16_post(s, a.act_mode, a.streams); \
    } while (0)
    Q4_BF16_GEMV_ST(0u, a0.x);
    if constexpr (ROWS >= 4u) { Q4_BF16_GEMV_ST(1u, a0.y); Q4_BF16_GEMV_ST(2u, a0.z); Q4_BF16_GEMV_ST(3u, a0.w); }
    if constexpr (ROWS >= 8u) { Q4_BF16_GEMV_ST(4u, a1.x); Q4_BF16_GEMV_ST(5u, a1.y); Q4_BF16_GEMV_ST(6u, a1.z); Q4_BF16_GEMV_ST(7u, a1.w); }
    if constexpr (ROWS >= 16u) {
        Q4_BF16_GEMV_ST(8u, a2.x); Q4_BF16_GEMV_ST(9u, a2.y); Q4_BF16_GEMV_ST(10u, a2.z); Q4_BF16_GEMV_ST(11u, a2.w);
        Q4_BF16_GEMV_ST(12u, a3.x); Q4_BF16_GEMV_ST(13u, a3.y); Q4_BF16_GEMV_ST(14u, a3.z); Q4_BF16_GEMV_ST(15u, a3.w);
    }
    #undef Q4_BF16_GEMV_ST
}

template <uint ROWS>
inline void q4_bf16_gemv_multi(
    const device bfloat* X, const device bfloat* W, device bfloat* Y, constant Qwen4Bf16Args& a,
    uint tg, uint sgs, uint sg, uint lane
) {
    const uint j = tg * sgs + sg;
    if (a.rows == 0u || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_gemv_chunk<ROWS, true>(X, w, a, Y, j, lane, base, ROWS);
        else q4_bf16_gemv_chunk<ROWS, false>(X, w, a, Y, j, lane, base, active);
    }
}

#define Q4_BF16_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]], \
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    q4_bf16_gemv_multi<ROWS>(X, W, Y, a, tg, sgs, sg, lane); \
}
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r4, 4u)
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r8, 8u)
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r16, 16u)

// K-split GEMV for small-N / large-K projections (HC down/inject, router, shared gate/up): 1 col/TG, 4 SGs split K (0-alloca!).
template <uint ROWS, bool FULL>
__attribute__((always_inline)) inline void q4_bf16_ksplit_chunk(
    const device bfloat* X, const device bfloat* w, Qwen4Bf16Args a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[4][ROWS]
) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    uint i = 8u * tid;
    if constexpr (ROWS == 1u) {
        for (; i + 1024u < a.k; i += 2048u) {
            const uint4 wa = *(const device uint4*)(w + i), wb = *(const device uint4*)(w + i + 1024u);
            const uint4 xa = *(const device uint4*)(X + ulong(base) * a.k + i);
            const uint4 xb = *(const device uint4*)(X + ulong(base) * a.k + i + 1024u);
            a0.x += dot(float4(as_type<bfloat4>(wa.xy)), float4(as_type<bfloat4>(xa.xy)))
                  + dot(float4(as_type<bfloat4>(wa.zw)), float4(as_type<bfloat4>(xa.zw)));
            a0.x += dot(float4(as_type<bfloat4>(wb.xy)), float4(as_type<bfloat4>(xb.xy)))
                  + dot(float4(as_type<bfloat4>(wb.zw)), float4(as_type<bfloat4>(xb.zw)));
        }
    }
    for (; i < a.k; i += 1024u) {
        const uint4 wv = *(const device uint4*)(w + i);
        const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
        Q4_BF16_ACC_STEP(w0, w1, i);
    }
    #define Q4_BF16_KS_ST(IDX, ACC) do { const float s = simd_sum(ACC); if (lane == 0u) part[sg][IDX] = s; } while (0)
    Q4_BF16_KS_ST(0u, a0.x);
    if constexpr (ROWS >= 4u) { Q4_BF16_KS_ST(1u, a0.y); Q4_BF16_KS_ST(2u, a0.z); Q4_BF16_KS_ST(3u, a0.w); }
    if constexpr (ROWS >= 8u) { Q4_BF16_KS_ST(4u, a1.x); Q4_BF16_KS_ST(5u, a1.y); Q4_BF16_KS_ST(6u, a1.z); Q4_BF16_KS_ST(7u, a1.w); }
    if constexpr (ROWS >= 16u) {
        Q4_BF16_KS_ST(8u, a2.x); Q4_BF16_KS_ST(9u, a2.y); Q4_BF16_KS_ST(10u, a2.z); Q4_BF16_KS_ST(11u, a2.w);
        Q4_BF16_KS_ST(12u, a3.x); Q4_BF16_KS_ST(13u, a3.y); Q4_BF16_KS_ST(14u, a3.z); Q4_BF16_KS_ST(15u, a3.w);
    }
    #undef Q4_BF16_KS_ST
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < active) {
        const float total = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane];
        Y[ulong(base + lane) * a.ldy + a.col_off + j] = q4_bf16_post(total, a.act_mode, a.streams);
    }
}
#undef Q4_BF16_ACC_STEP
#undef Q4_BF16_ACC_ROW

template <uint ROWS>
inline void q4_bf16_ksplit_multi(
    const device bfloat* X, const device bfloat* W, device bfloat* Y, constant Qwen4Bf16Args& a,
    uint tg, uint sg, uint lane, uint tid, threadgroup float (&part)[4][ROWS]
) {
    const uint j = tg;
    if (a.rows == 0u || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_ksplit_chunk<ROWS, true>(X, w, a, Y, j, sg, lane, tid, base, ROWS, part);
        else q4_bf16_ksplit_chunk<ROWS, false>(X, w, a, Y, j, sg, lane, tid, base, active, part);
    }
}

#define Q4_BF16_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]], \
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    q4_bf16_ksplit_multi<ROWS>(X, W, Y, a, tg, sg, lane, tid, part); \
}
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r1, 1u)
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r4, 4u)
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r8, 8u)
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_ksplit_r16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16Args& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float part[4][16];
    const uint j = tg.x;
    const uint base = tg.y * 16u;
    if (base >= a.rows || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    const uint active = min(16u, a.rows - base);
    if (active == 16u) q4_bf16_ksplit_chunk<16u, true>(X, w, a, Y, j, sg, lane, tid, base, 16u, part);
    else q4_bf16_ksplit_chunk<16u, false>(X, w, a, Y, j, sg, lane, tid, base, active, part);
}

// Fused HC down + inject k-split GEMV (decode rows <= 16): single dispatch for both projections.
template <uint ROWS>
inline void q4_hc_down_inject_ksplit_multi(
    const device bfloat* X, const device bfloat* W_down, const device bfloat* W_inj,
    device bfloat* Y_down, device bfloat* Y_inj, constant Qwen4HcDownInjectArgs& a,
    uint tg, uint sg, uint lane, uint tid, threadgroup float (&part)[4][ROWS]
) {
    const bool is_inj = tg >= a.n_down;
    const uint j = is_inj ? (tg - a.n_down) : tg;
    const uint n = is_inj ? a.n_inj : a.n_down;
    if (a.rows == 0u || j >= n) return;
    const Qwen4Bf16Args b = { a.rows, n, a.k, is_inj ? a.ldy_inj : a.ldy_down, 0u, is_inj ? 2u : 1u, a.streams, 0u };
    const device bfloat* w = (is_inj ? W_inj : W_down) + ulong(j) * a.k;
    device bfloat* Y = is_inj ? Y_inj : Y_down;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_ksplit_chunk<ROWS, true>(X, w, b, Y, j, sg, lane, tid, base, ROWS, part);
        else q4_bf16_ksplit_chunk<ROWS, false>(X, w, b, Y, j, sg, lane, tid, base, active, part);
    }
}

#define Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W_down [[buffer(1)]], const device bfloat* W_inj [[buffer(2)]], \
    device bfloat* Y_down [[buffer(3)]], device bfloat* Y_inj [[buffer(4)]], constant Qwen4HcDownInjectArgs& a [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    q4_hc_down_inject_ksplit_multi<ROWS>(X, W_down, W_inj, Y_down, Y_inj, a, tg, sg, lane, tid, part); \
}
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r1, 1u)
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r4, 4u)
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r8, 8u)
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_down_inject_ksplit_r16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W_down [[buffer(1)]], const device bfloat* W_inj [[buffer(2)]],
    device bfloat* Y_down [[buffer(3)]], device bfloat* Y_inj [[buffer(4)]], constant Qwen4HcDownInjectArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float part[4][16];
    const bool is_inj = tg.x >= a.n_down;
    const uint j = is_inj ? (tg.x - a.n_down) : tg.x;
    const uint n = is_inj ? a.n_inj : a.n_down;
    const uint base = tg.y * 16u;
    if (base >= a.rows || j >= n) return;
    const Qwen4Bf16Args b = { a.rows, n, a.k, is_inj ? a.ldy_inj : a.ldy_down, 0u, is_inj ? 2u : 1u, a.streams, 0u };
    const device bfloat* w = (is_inj ? W_inj : W_down) + ulong(j) * a.k;
    device bfloat* Y = is_inj ? Y_inj : Y_down;
    const uint active = min(16u, a.rows - base);
    if (active == 16u) q4_bf16_ksplit_chunk<16u, true>(X, w, b, Y, j, sg, lane, tid, base, 16u, part);
    else q4_bf16_ksplit_chunk<16u, false>(X, w, b, Y, j, sg, lane, tid, base, active, part);
}

// Single-pass register-cached HC stream RMS norm: reads H once when hidden==2048.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_norm_fused(
    const device bfloat* H [[buffer(0)]], const device float* NW [[buffer(1)]], device bfloat* NORMED [[buffer(2)]],
    constant Qwen4HcNormArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint s = tg.x, r = tg.y;
    if (s >= a.streams || r >= a.rows) return;
    const ulong base = ulong(r * a.streams + s) * a.hidden, wbase = ulong(s) * a.hidden;
    threadgroup float tg_sum[8];
    if (a.hidden == 2048u) {
        const uint i0 = tid * 4u, i1 = i0 + 1024u;
        const float4 v0 = float4(*(const device bfloat4*)(H + base + i0)), v1 = float4(*(const device bfloat4*)(H + base + i1));
        const float ssum = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) tg_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) * (1.0f / 2048.0f) + a.eps);
        *(device bfloat4*)(NORMED + base + i0) = bfloat4((v0 * rv) * *(const device float4*)(NW + wbase + i0));
        *(device bfloat4*)(NORMED + base + i1) = bfloat4((v1 * rv) * *(const device float4*)(NW + wbase + i1));
        return;
    }
    float acc = 0.0f;
    for (uint i = tid * 4u; i < a.hidden; i += 1024u) { const float4 v = float4(*(const device bfloat4*)(H + base + i)); acc += dot(v, v); }
    const float ssum = simd_sum(acc); if (lane == 0u) tg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) / float(a.hidden) + a.eps);
    for (uint i = tid * 4u; i < a.hidden; i += 1024u)
        *(device bfloat4*)(NORMED + base + i) = bfloat4((float4(*(const device bfloat4*)(H + base + i)) * rv) * *(const device float4*)(NW + wbase + i));
}

// Fused HC up-projection + stream sigmoid mix: eliminates the [rows, S*D] intermediate buffer and 1 barrier.
template <uint ROWS, bool FULL>
inline void q4_hc_up_mix_chunk(
    const device bfloat* LOW, const device bfloat* W, const device bfloat* NORMED, device bfloat* MIXED,
    constant Qwen4HcUpMixArgs& a, uint d, uint lane, uint base, uint active
) {
    float total[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) total[r] = 0.0f;
    const ulong wide = ulong(a.streams) * a.hidden;
    for (uint s = 0u; s < a.streams; ++s) {
        const device bfloat* w = W + ulong(s * a.hidden + d) * a.k;
        float acc[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
        for (uint i = 8u * lane; i < a.k; i += 256u) {
            const float4 w0 = float4(*(const device bfloat4*)(w + i));
            const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint rr = FULL ? r : min(r, active - 1u);
                const device bfloat* xr = LOW + ulong(base + rr) * a.k + i;
                acc[r] += dot(w0, float4(*(const device bfloat4*)xr)) + dot(w1, float4(*(const device bfloat4*)(xr + 4u)));
            }
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const float u = simd_sum(acc[r]);
            if (lane == 0u && r < active) {
                const float uf = float(bfloat(u));
                const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-uf))));
                const float nv = float(NORMED[ulong(base + r) * wide + ulong(s) * a.hidden + d]);
                total[r] += float(bfloat(sig * nv));
            }
        }
    }
    if (lane == 0u) {
        const float inv_s = 1.0f / float(a.streams);
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            if (r < active) MIXED[ulong(base + r) * a.hidden + d] = bfloat(total[r] * inv_s);
        }
    }
}

__attribute__((always_inline)) inline float4 q4_hc_up_row4(
    bfloat4 wa0, bfloat4 wb0, bfloat4 wa1, bfloat4 wb1,
    bfloat4 wa2, bfloat4 wb2, bfloat4 wa3, bfloat4 wb3, const device bfloat* xr) {
    const uint4 xv = *(const device uint4*)xr;
    const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
    return float4(simd_sum(dot(float4(wa0), x0) + dot(float4(wb0), x1)), simd_sum(dot(float4(wa1), x0) + dot(float4(wb1), x1)),
                  simd_sum(dot(float4(wa2), x0) + dot(float4(wb2), x1)), simd_sum(dot(float4(wa3), x0) + dot(float4(wb3), x1)));
}

template <uint ROWS>
__attribute__((always_inline)) inline void q4_hc_up_mix_multi(
    const device bfloat* LOW, const device bfloat* W, const device bfloat* NORMED, device bfloat* MIXED,
    constant Qwen4HcUpMixArgs& a, uint tg, uint sg, uint lane
) {
    const uint d = tg * 2u + sg;
    if (a.rows == 0u || d >= a.hidden) return;
    if (a.k == 256u && a.streams == 4u) {
        const uint i = 8u * lane;
        const ulong wide = 4ul * a.hidden;
        const uint4 wv0 = *(const device uint4*)(W + ulong(0u * a.hidden + d) * 256u + i);
        const uint4 wv1 = *(const device uint4*)(W + ulong(1u * a.hidden + d) * 256u + i);
        const uint4 wv2 = *(const device uint4*)(W + ulong(2u * a.hidden + d) * 256u + i);
        const uint4 wv3 = *(const device uint4*)(W + ulong(3u * a.hidden + d) * 256u + i);
        const bfloat4 wa0 = as_type<bfloat4>(wv0.xy), wb0 = as_type<bfloat4>(wv0.zw);
        const bfloat4 wa1 = as_type<bfloat4>(wv1.xy), wb1 = as_type<bfloat4>(wv1.zw);
        const bfloat4 wa2 = as_type<bfloat4>(wv2.xy), wb2 = as_type<bfloat4>(wv2.zw);
        const bfloat4 wa3 = as_type<bfloat4>(wv3.xy), wb3 = as_type<bfloat4>(wv3.zw);
        for (uint base = 0u; base < a.rows; base += ROWS) {
            const uint active = min(ROWS, a.rows - base);
            float4 my_u = float4(0.0f);
            if (active == ROWS) {
                #pragma unroll
                for (uint r = 0u; r < ROWS; ++r) { const float4 u4 = q4_hc_up_row4(wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3, LOW + ulong(base + r) * 256u + i); if (lane == r) my_u = u4; }
            } else {
                for (uint r = 0u; r < active; ++r) { const float4 u4 = q4_hc_up_row4(wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3, LOW + ulong(base + r) * 256u + i); if (lane == r) my_u = u4; }
            }
            if (lane < active) {
                const ulong nb = ulong(base + lane) * wide + d;
                float tot = 0.0f;
                tot += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(my_u.x)))))) * float(NORMED[nb + 0ul * a.hidden])));
                tot += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(my_u.y)))))) * float(NORMED[nb + 1ul * a.hidden])));
                tot += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(my_u.z)))))) * float(NORMED[nb + 2ul * a.hidden])));
                tot += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(my_u.w)))))) * float(NORMED[nb + 3ul * a.hidden])));
                MIXED[ulong(base + lane) * a.hidden + d] = bfloat(tot * 0.25f);
            }
        }
        return;
    }
    for (uint base = 0u; base < a.rows; base += ROWS) {
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_hc_up_mix_chunk<ROWS, true>(LOW, W, NORMED, MIXED, a, d, lane, base, ROWS);
        else q4_hc_up_mix_chunk<ROWS, false>(LOW, W, NORMED, MIXED, a, d, lane, base, active);
    }
}

#define Q4_HC_UP_MIX_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(64)]] void NAME( \
    const device bfloat* LOW [[buffer(0)]], const device bfloat* W [[buffer(1)]], \
    const device bfloat* NORMED [[buffer(2)]], device bfloat* MIXED [[buffer(3)]], \
    constant Qwen4HcUpMixArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    q4_hc_up_mix_multi<ROWS>(LOW, W, NORMED, MIXED, a, tg, sg, lane); \
}
// Fast rows=1 HC up-mix: 4 SGs x 2 cols/SG, keeps LOW[0..255] in registers and pipelines all 4 streams (0-alloca!).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_up_mix_r1(
    const device bfloat* LOW [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    const device bfloat* NORMED [[buffer(2)]], device bfloat* MIXED [[buffer(3)]],
    constant Qwen4HcUpMixArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint d0 = tg * 8u + sg * 2u, d1 = d0 + 1u;
    if (a.rows == 0u || d0 >= a.hidden) return;
    const bool has1 = d1 < a.hidden;
    if (a.k == 256u && a.streams == 4u) {
        const uint i = 8u * lane;
        const uint4 xv = *(const device uint4*)(LOW + i);
        const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
        float t0 = 0.0f, t1 = 0.0f;
        #define Q4_HC_UP_R1_S(S) do { \
            const uint4 w0v = *(const device uint4*)(W + ulong((S) * a.hidden + d0) * 256u + i); \
            const uint4 w1v = has1 ? *(const device uint4*)(W + ulong((S) * a.hidden + d1) * 256u + i) : uint4(0u); \
            const float u0 = simd_sum(dot(float4(as_type<bfloat4>(w0v.xy)), x0) + dot(float4(as_type<bfloat4>(w0v.zw)), x1)); \
            const float u1 = has1 ? simd_sum(dot(float4(as_type<bfloat4>(w1v.xy)), x0) + dot(float4(as_type<bfloat4>(w1v.zw)), x1)) : 0.0f; \
            if (lane == 0u) { \
                t0 += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u0)))))) * float(NORMED[ulong(S) * a.hidden + d0]))); \
                if (has1) t1 += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u1)))))) * float(NORMED[ulong(S) * a.hidden + d1]))); \
            } \
        } while (0)
        Q4_HC_UP_R1_S(0u);
        Q4_HC_UP_R1_S(1u);
        Q4_HC_UP_R1_S(2u);
        Q4_HC_UP_R1_S(3u);
        #undef Q4_HC_UP_R1_S
        if (lane == 0u) { MIXED[d0] = bfloat(t0 * 0.25f); if (has1) MIXED[d1] = bfloat(t1 * 0.25f); }
        return;
    }
    q4_hc_up_mix_chunk<1u, true>(LOW, W, NORMED, MIXED, a, d0, lane, 0u, 1u);
    if (has1) q4_hc_up_mix_chunk<1u, true>(LOW, W, NORMED, MIXED, a, d1, lane, 0u, 1u);
}

Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r4, 4u)
Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r8, 8u)
Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r16, 16u)
