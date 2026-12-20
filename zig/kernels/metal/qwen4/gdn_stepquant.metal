// SiOQ v0.9.8 STEPQuant + LeapQuant DAMP GDN Recurrent-State Quantization (Metal).
// In-place per-head [128 x 128] float32 state quantization:
//   1. STEPQuant column geometric-RMS equalization c_j = clamp(sqrt(rms_j / geo_mean), 0.125, 8.0)
//   2. LeapQuant kurtosis > 12 detection -> bit elevation (base_bits -> min(base_bits+2, 8)) + 4.5*sigma clamp
//   3. Per-row MSE-optimal 5-candidate clipping grid [0.80, 0.85, 0.90, 0.95, 1.00] + inverse column rescale.
// Grid: (nv, rows_to_quant, 1), Threads: 128 (4 simdgroups of 32).

#include <metal_stdlib>
using namespace metal;

struct StepQuantArgs {
    uint nv;
    uint rows;
    uint base_bits;
    uint pad0;
    uint64_t state_stride_bytes; // 0 if single state, else bytes between row snapshots
};

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_gdn_stepquant_f32(
    device float* states [[buffer(0)]],
    constant StepQuantArgs& a [[buffer(1)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= a.nv || r >= a.rows) return;

    const uint64_t row_off_floats = (a.state_stride_bytes >> 2u) * (uint64_t)r;
    device float* S = states + row_off_floats + (size_t)h * (128u * 128u);

    threadgroup float tg_col_scale[128];
    threadgroup float tg_inv_col[128];
    threadgroup float tg_partial[4];
    threadgroup float tg_partial2[4];
    threadgroup uint  tg_nz[4];
    threadgroup float tg_meta[4]; // [0]=geo_mean, [1]=clamp_lim, [2]=qmax, [3]=trigger_leap

    // Pass 1: Column j = tid RMS across 128 rows.
    float col_ss = 0.0f;
    for (uint i = 0u; i < 128u; ++i) {
        const float v = S[i * 128u + tid];
        col_ss = fma(v, v, col_ss);
    }
    const float rms = sqrt(col_ss * (1.0f / 128.0f));
    const uint is_nz = (rms > 1e-12f) ? 1u : 0u;
    const float lg = is_nz ? metal::log(rms) : 0.0f;

    const float sg_lg = simd_sum(lg);
    const uint sg_nz = simd_sum(is_nz);
    if (lane == 0u) {
        tg_partial[sg] = sg_lg;
        tg_nz[sg] = sg_nz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint total_nz = tg_nz[0] + tg_nz[1] + tg_nz[2] + tg_nz[3];
        const float total_lg = tg_partial[0] + tg_partial[1] + tg_partial[2] + tg_partial[3];
        tg_meta[0] = (total_nz > 0u) ? metal::exp(total_lg / float(total_nz)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float geo = tg_meta[0];
    if (geo <= 0.0f) return;

    const float c_j = is_nz ? clamp(sqrt(rms / geo), 0.125f, 8.0f) : 1.0f;
    const float inv_c = 1.0f / c_j;
    tg_col_scale[tid] = c_j;
    tg_inv_col[tid] = inv_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: LeapQuant excess kurtosis on raw state (exact match to sioq_damp_quantize_head_step).
    device float* row = S + tid * 128u;
    float r_s1 = 0.0f;
    for (uint j = 0u; j < 128u; ++j) r_s1 += row[j];
    const float sg_s1 = simd_sum(r_s1);
    if (lane == 0u) tg_partial[sg] = sg_s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        tg_meta[1] = (tg_partial[0] + tg_partial[1] + tg_partial[2] + tg_partial[3]) * (1.0f / 16384.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_meta[1];

    float r_s2 = 0.0f;
    float r_s4 = 0.0f;
    for (uint j = 0u; j < 128u; ++j) {
        const float d = row[j] - mean;
        const float d2 = d * d;
        r_s2 += d2;
        r_s4 = fma(d2, d2, r_s4);
    }
    const float sg_s2 = simd_sum(r_s2);
    const float sg_s4 = simd_sum(r_s4);
    if (lane == 0u) {
        tg_partial[sg] = sg_s2;
        tg_partial2[sg] = sg_s4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float m2 = (tg_partial[0] + tg_partial[1] + tg_partial[2] + tg_partial[3]) * (1.0f / 16384.0f);
        const float m4 = (tg_partial2[0] + tg_partial2[1] + tg_partial2[2] + tg_partial2[3]) * (1.0f / 16384.0f);
        const float kappa = (m2 > 1e-24f) ? (m4 / (m2 * m2) - 3.0f) : 0.0f;
        const bool leap = (kappa > 12.0f);
        const uint eff_bits = leap ? min(8u, a.base_bits + 2u) : clamp(a.base_bits, 4u, 8u);
        tg_meta[2] = float((1u << (eff_bits - 1u)) - 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float qmax = tg_meta[2];

    // Pass 3: Per-row MSE-optimal 5-candidate clipping grid [0.80..1.00] with per-row LeapQuant 4.5*rms cap.
    float rmax = 0.0f;
    float rss = 0.0f;
    for (uint j = 0u; j < 128u; ++j) {
        const float eq = row[j] * tg_inv_col[j];
        rmax = max(rmax, fabs(eq));
        rss = fma(eq, eq, rss);
    }
    if (rmax <= 1e-20f) return;
    const float row_rms = sqrt(rss * (1.0f / 128.0f));
    const float leap_cap = (row_rms > 1e-12f && rmax > 4.5f * row_rms) ? (4.5f * row_rms) : rmax;

    const float caps[6] = { 0.80f * leap_cap, 0.85f * leap_cap, 0.90f * leap_cap, 0.95f * leap_cap, leap_cap, rmax };
    float best_sc = rmax / qmax;
    float best_mse = INFINITY;
    for (uint ai = 0u; ai < 6u; ++ai) {
        const float sc = caps[ai] / qmax;
        if (sc <= 1e-20f) continue;
        const float inv = 1.0f / sc;
        float mse = 0.0f;
        for (uint j = 0u; j < 128u; ++j) {
            const float eq = row[j] * tg_inv_col[j];
            const float q = clamp(rint(eq * inv), -qmax, qmax);
            const float diff = row[j] - (q * sc) * tg_col_scale[j];
            mse = fma(diff, diff, mse);
        }
        if (mse < best_mse) {
            best_mse = mse;
            best_sc = sc;
        }
    }

    const float inv_best = 1.0f / best_sc;
    for (uint j = 0u; j < 128u; ++j) {
        const float eq = row[j] * tg_inv_col[j];
        const float q = clamp(rint(eq * inv_best), -qmax, qmax);
        row[j] = (q * best_sc) * tg_col_scale[j];
    }
}
