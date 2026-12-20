// Muse Glimmer GQA decode and verify attention with sliding/full KV and fused sigmoid gate.
// Portable sm_70+ (V100, Ampere, Hopper, Blackwell): zero cp.async / mma.m16n8k16 / __nv_bfloat162.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/reduce.cuh"

namespace mg_attn {

using tf_common::warp_sum;
using tf_glue::tf_exp;
using tf_glue::tf_sigmoid;

constexpr int kHeadDim = 128;
constexpr int kPerLane = kHeadDim / 32;        // 4 (for 32-lane fallback)
constexpr int kVec = 8;                        // 8 x BF16/FP16 per uint4 (128-bit)
constexpr int kLanesPerTok = kHeadDim / kVec;  // 16 lanes cover 128 elements (256 B)
constexpr float kLog2e = 1.44269504088896340736f;

__device__ __forceinline__ float load16(const uint16_t* p, int64_t idx, int is_fp16) {
    const uint16_t raw = p[idx];
    return is_fp16 ? __half2float(__ushort_as_half(raw))
                   : __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ uint16_t store16(float v, int is_fp16) {
    return is_fp16 ? __half_as_ushort(__float2half_rn(v))
                   : __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

// Single-instruction hardware MUFU.EX2 (portable sm_20..sm_121a).
// Max relative error ~2e-7; returns exact +0.0f for x = -inf and x < -126.
__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Portable bit-exact BF16x8 -> 2 x float4 (zero __nv_bfloat162 intrinsics).
__device__ __forceinline__ void unpack8_bf16(uint4 u, float4& lo, float4& hi) {
    lo.x = __uint_as_float(u.x << 16);
    lo.y = __uint_as_float(u.x & 0xFFFF0000u);
    lo.z = __uint_as_float(u.y << 16);
    lo.w = __uint_as_float(u.y & 0xFFFF0000u);
    hi.x = __uint_as_float(u.z << 16);
    hi.y = __uint_as_float(u.z & 0xFFFF0000u);
    hi.z = __uint_as_float(u.w << 16);
    hi.w = __uint_as_float(u.w & 0xFFFF0000u);
}

// Portable FP16x8 -> 2 x float4 via __half22float2 (native on sm_53+, sm_70..sm_121a).
__device__ __forceinline__ void unpack8_fp16(uint4 u, float4& lo, float4& hi) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    lo = make_float4(a.x, a.y, b.x, b.y);
    hi = make_float4(c.x, c.y, d.x, d.y);
}

template <bool IS_FP16>
__device__ __forceinline__ void unpack8_f4(uint4 u, float4& lo, float4& hi) {
    if constexpr (IS_FP16) {
        unpack8_fp16(u, lo, hi);
    } else {
        unpack8_bf16(u, lo, hi);
    }
}

__device__ __forceinline__ float dot_f4(float4 a0, float4 a1, float4 b0, float4 b1) {
    float d = __fmul_rn(a0.x, b0.x);
    d = __fmaf_rn(a0.y, b0.y, d);
    d = __fmaf_rn(a0.z, b0.z, d);
    d = __fmaf_rn(a0.w, b0.w, d);
    d = __fmaf_rn(a1.x, b1.x, d);
    d = __fmaf_rn(a1.y, b1.y, d);
    d = __fmaf_rn(a1.z, b1.z, d);
    d = __fmaf_rn(a1.w, b1.w, d);
    return d;
}

__device__ __forceinline__ void fma_f4(float4& acc0, float4& acc1, float w, float4 v0, float4 v1) {
    acc0.x = __fmaf_rn(w, v0.x, acc0.x);
    acc0.y = __fmaf_rn(w, v0.y, acc0.y);
    acc0.z = __fmaf_rn(w, v0.z, acc0.z);
    acc0.w = __fmaf_rn(w, v0.w, acc0.w);
    acc1.x = __fmaf_rn(w, v1.x, acc1.x);
    acc1.y = __fmaf_rn(w, v1.y, acc1.y);
    acc1.z = __fmaf_rn(w, v1.z, acc1.z);
    acc1.w = __fmaf_rn(w, v1.w, acc1.w);
}

__device__ __forceinline__ void scale_f4(float4& a0, float4& a1, float s) {
    a0.x = __fmul_rn(a0.x, s);
    a0.y = __fmul_rn(a0.y, s);
    a0.z = __fmul_rn(a0.z, s);
    a0.w = __fmul_rn(a0.w, s);
    a1.x = __fmul_rn(a1.x, s);
    a1.y = __fmul_rn(a1.y, s);
    a1.z = __fmul_rn(a1.z, s);
    a1.w = __fmul_rn(a1.w, s);
}

template <bool IS_FP16>
__device__ __forceinline__ uint4 pack8_f4(float4 lo, float4 hi) {
    uint4 u;
    if constexpr (IS_FP16) {
        u.x = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo.x))) |
              (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo.y))) << 16);
        u.y = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo.z))) |
              (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo.w))) << 16);
        u.z = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi.x))) |
              (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi.y))) << 16);
        u.w = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi.z))) |
              (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi.w))) << 16);
    } else {
        u.x = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo.x))) |
              (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo.y))) << 16);
        u.y = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo.z))) |
              (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo.w))) << 16);
        u.z = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi.x))) |
              (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi.y))) << 16);
        u.w = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi.z))) |
              (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi.w))) << 16);
    }
    return u;
}

// Half-warp mask safe under Volta sm_70+ independent thread scheduling.
__device__ __forceinline__ unsigned h16_mask() {
    return (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
}

__device__ __forceinline__ float h16_sum(float v) {
    const unsigned m = h16_mask();
    v = __fadd_rn(v, __shfl_xor_sync(m, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(m, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(m, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(m, v, 1));
    return v;
}

// Packed BF16/FP16 shared-memory KV tile (8 KiB total): keeps 2x less smem
// and higher occupancy/throughput than unpacked float4 across sm_70..sm_121a.
struct SmemTile16 {
    uint4 k[16][kLanesPerTok];  // 4 KiB
    uint4 v[16][kLanesPerTok];  // 4 KiB
};

template <bool IS_FP16>
__device__ __forceinline__ void smem_store(SmemTile16& s, int tok, int lane16, uint4 ku, uint4 vu) {
    s.k[tok][lane16] = ku;
    s.v[tok][lane16] = vu;
}

template <bool IS_FP16>
__device__ __forceinline__ void smem_load_k(const SmemTile16& s, int tok, int lane16, float4& lo, float4& hi) {
    unpack8_f4<IS_FP16>(s.k[tok][lane16], lo, hi);
}

template <bool IS_FP16>
__device__ __forceinline__ void smem_load_v(const SmemTile16& s, int tok, int lane16, float4& lo, float4& hi) {
    unpack8_f4<IS_FP16>(s.v[tok][lane16], lo, hi);
}

__device__ __forceinline__ int64_t next_ring_slot(int64_t slot, int64_t kv_slots, int ring_window) {
    slot += 1;
    if (ring_window > 0 && slot == kv_slots) slot = 0;
    return slot;
}

__device__ __forceinline__ int64_t compute_start(int64_t pos, int ring_window) {
    return (ring_window > 0 && pos >= static_cast<int64_t>(ring_window))
               ? (pos - static_cast<int64_t>(ring_window) + 1)
               : 0;
}

__device__ __forceinline__ int64_t compute_end_inclusive(int64_t pos, int64_t kv_slots, int ring_window) {
    if (ring_window > 0) return pos;
    const int64_t max_pos = kv_slots - 1;
    return pos < max_pos ? pos : max_pos;
}

// -----------------------------------------------------------------------------
// Kernel 1: Drop-in tf_mg_gqa_decode_gated (block=128, grid=(ceil(q_heads/4), rows))
// -----------------------------------------------------------------------------
template <bool IS_FP16>
__device__ __forceinline__ void gqa_decode_dropin_impl(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out, const int64_t* __restrict__ positions,
    int q_heads, int kv_heads, int64_t kv_slots, int ring_window, float sm_scale,
    SmemTile16& smem) {
    constexpr int kBC = 16;
    constexpr int kWarps = 4;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_in_warp = lane >> 4;
    const int warp = tid >> 5;
    const int qh0 = static_cast<int>(blockIdx.x) * kWarps;
    const int q_head = qh0 + warp;
    const int64_t row = blockIdx.y;
    const int group = q_heads / kv_heads;
    const int kv_head = q_head / group;
    const int64_t pos = positions[row];

    const bool valid_head = (q_head < q_heads);
    const int qh_last = (qh0 + kWarps - 1 < q_heads) ? (qh0 + kWarps - 1) : (q_heads - 1);
    const bool same_kv = (qh0 < q_heads) && ((qh0 / group) == (qh_last / group));
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(q) |
                              reinterpret_cast<uintptr_t>(k_cache) |
                              reinterpret_cast<uintptr_t>(v_cache) |
                              reinterpret_cast<uintptr_t>(out) |
                              reinterpret_cast<uintptr_t>(gate)) & 15u) == 0u);

    if (pos < 0 || kv_slots <= 0) {
        if (valid_head && half_in_warp == 0) {
            const int64_t q_base = (row * static_cast<int64_t>(q_heads) + q_head) * kHeadDim;
            if (aligned16) {
                reinterpret_cast<uint4*>(out + q_base)[lane16] = make_uint4(0, 0, 0, 0);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) out[q_base + lane16 * 8 + j] = 0;
            }
        }
        return;
    }

    const int64_t start = compute_start(pos, ring_window);
    const int64_t end_inc = compute_end_inclusive(pos, kv_slots, ring_window);
    if (start > end_inc) {
        if (valid_head && half_in_warp == 0) {
            const int64_t q_base = (row * static_cast<int64_t>(q_heads) + q_head) * kHeadDim;
            if (aligned16) {
                reinterpret_cast<uint4*>(out + q_base)[lane16] = make_uint4(0, 0, 0, 0);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) out[q_base + lane16 * 8 + j] = 0;
            }
        }
        return;
    }

    if (!same_kv || !aligned16) {
        if (!valid_head) return;
        const int64_t q_base = (row * static_cast<int64_t>(q_heads) + q_head) * kHeadDim;
        float q_reg[kPerLane];
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) q_reg[j] = load16(q, q_base + lane + j * 32, IS_FP16);
        float acc[kPerLane] = {0.f, 0.f, 0.f, 0.f};
        float rmax = -INFINITY, rsum = 0.0f;
        const int64_t kv_row_stride = static_cast<int64_t>(kv_heads) * kHeadDim;
        const int64_t kv_head_off = static_cast<int64_t>(kv_head) * kHeadDim;
        int64_t slot = ring_window > 0 ? (start % kv_slots) : start;
        for (int64_t t = start; t <= end_inc; ++t) {
            const int64_t kv_base = slot * kv_row_stride + kv_head_off;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                dot = __fmaf_rn(q_reg[j], load16(k_cache, kv_base + lane + j * 32, IS_FP16), dot);
            }
            const float score = __fmul_rn(warp_sum(dot), sm_scale);
            const float nm = fmaxf(rmax, score);
            const float alpha = rsum > 0.0f ? tf_exp(__fsub_rn(rmax, nm)) : 0.0f;
            const float w = tf_exp(__fsub_rn(score, nm));
            rsum = __fmaf_rn(rsum, alpha, w);
            rmax = nm;
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                acc[j] = __fmaf_rn(acc[j], alpha, __fmul_rn(w, load16(v_cache, kv_base + lane + j * 32, IS_FP16)));
            }
            slot = next_ring_slot(slot, kv_slots, ring_window);
        }
        const float inv = rsum > 0.0f ? __fdiv_rn(1.0f, rsum) : 0.0f;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const int d = lane + j * 32;
            const float att = __fmul_rn(acc[j], inv);
            const float g = gate ? tf_sigmoid(load16(gate, q_base + d, IS_FP16)) : 1.0f;
            out[q_base + d] = store16(__fmul_rn(att, g), IS_FP16);
        }
        return;
    }

    const float scale_log2 = __fmul_rn(sm_scale, kLog2e);
    const int64_t kv_row_stride_u4 = static_cast<int64_t>(kv_heads) * kLanesPerTok;
    const int64_t kv_head_off_u4 = static_cast<int64_t>(qh0 / group) * kLanesPerTok;
    const uint4* __restrict__ k_u4 = reinterpret_cast<const uint4*>(k_cache) + kv_head_off_u4;
    const uint4* __restrict__ v_u4 = reinterpret_cast<const uint4*>(v_cache) + kv_head_off_u4;

    float4 q0 = make_float4(0, 0, 0, 0), q1 = make_float4(0, 0, 0, 0);
    float4 a0 = make_float4(0, 0, 0, 0), a1 = make_float4(0, 0, 0, 0);
    if (valid_head) {
        const int64_t q_base_u4 = (row * static_cast<int64_t>(q_heads) + q_head) * kLanesPerTok;
        unpack8_f4<IS_FP16>(reinterpret_cast<const uint4*>(q)[q_base_u4 + lane16], q0, q1);
    }

    float rmax = -INFINITY;
    float rsum = 0.0f;
    const int64_t total_len = end_inc - start + 1;
    const int half_id = tid >> 4;  // 0..7
    int64_t slot_base = ring_window > 0 ? (start % kv_slots) : start;

    for (int64_t t0 = 0; t0 < total_len; t0 += kBC) {
        const int tile_len = static_cast<int>((total_len - t0) < kBC ? (total_len - t0) : kBC);

        uint4 ku0, vu0, ku1, vu1;
        const int tok0 = half_id;
        const int tok1 = half_id + 8;
        if (tok0 < tile_len) {
            int64_t s = slot_base + tok0;
            if (ring_window > 0 && s >= kv_slots) s -= kv_slots;
            const int64_t off = s * kv_row_stride_u4 + lane16;
            ku0 = k_u4[off];
            vu0 = v_u4[off];
        }
        if (tok1 < tile_len) {
            int64_t s = slot_base + tok1;
            if (ring_window > 0 && s >= kv_slots) s -= kv_slots;
            const int64_t off = s * kv_row_stride_u4 + lane16;
            ku1 = k_u4[off];
            vu1 = v_u4[off];
        }
        if (tok0 < tile_len) smem_store<IS_FP16>(smem, tok0, lane16, ku0, vu0);
        if (tok1 < tile_len) smem_store<IS_FP16>(smem, tok1, lane16, ku1, vu1);
        slot_base += tile_len;
        if (ring_window > 0 && slot_base >= kv_slots) slot_base -= kv_slots;
        __syncthreads();

        if (valid_head) {
            if (tile_len == kBC) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int b = half_in_warp + sub * 8;
                    float4 k0, k1;
                    smem_load_k<IS_FP16>(smem, b + 0, lane16, k0, k1);
                    const float sc0 = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);
                    smem_load_k<IS_FP16>(smem, b + 2, lane16, k0, k1);
                    const float sc1 = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);
                    smem_load_k<IS_FP16>(smem, b + 4, lane16, k0, k1);
                    const float sc2 = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);
                    smem_load_k<IS_FP16>(smem, b + 6, lane16, k0, k1);
                    const float sc3 = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);

                    const float tm = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                    const float nm = fmaxf(rmax, tm);
                    const float alpha = rsum > 0.0f ? fast_exp2(__fsub_rn(rmax, nm)) : 0.0f;
                    rsum = __fmul_rn(rsum, alpha);
                    scale_f4(a0, a1, alpha);
                    rmax = nm;

                    const float w0 = fast_exp2(__fsub_rn(sc0, nm));
                    const float w1 = fast_exp2(__fsub_rn(sc1, nm));
                    const float w2 = fast_exp2(__fsub_rn(sc2, nm));
                    const float w3 = fast_exp2(__fsub_rn(sc3, nm));
                    rsum = __fadd_rn(rsum, __fadd_rn(__fadd_rn(w0, w1), __fadd_rn(w2, w3)));

                    float4 v0, v1;
                    smem_load_v<IS_FP16>(smem, b + 0, lane16, v0, v1);
                    fma_f4(a0, a1, w0, v0, v1);
                    smem_load_v<IS_FP16>(smem, b + 2, lane16, v0, v1);
                    fma_f4(a0, a1, w1, v0, v1);
                    smem_load_v<IS_FP16>(smem, b + 4, lane16, v0, v1);
                    fma_f4(a0, a1, w2, v0, v1);
                    smem_load_v<IS_FP16>(smem, b + 6, lane16, v0, v1);
                    fma_f4(a0, a1, w3, v0, v1);
                }
            } else {
                for (int tok = half_in_warp; tok < tile_len; tok += 2) {
                    float4 k0, k1, v0, v1;
                    smem_load_k<IS_FP16>(smem, tok, lane16, k0, k1);
                    const float sc = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);
                    const float nm = fmaxf(rmax, sc);
                    const float alpha = rsum > 0.0f ? fast_exp2(__fsub_rn(rmax, nm)) : 0.0f;
                    const float w = fast_exp2(__fsub_rn(sc, nm));
                    rsum = __fmaf_rn(rsum, alpha, w);
                    scale_f4(a0, a1, alpha);
                    smem_load_v<IS_FP16>(smem, tok, lane16, v0, v1);
                    fma_f4(a0, a1, w, v0, v1);
                    rmax = nm;
                }
            }
        }
        __syncthreads();
    }

    if (!valid_head) return;

    const float o_max = __shfl_xor_sync(0xffffffffu, rmax, 16);
    const float o_sum = __shfl_xor_sync(0xffffffffu, rsum, 16);
    const float fmax = fmaxf(rmax, o_max);
    const float s_me = rsum > 0.0f ? fast_exp2(__fsub_rn(rmax, fmax)) : 0.0f;
    const float s_ot = o_sum > 0.0f ? fast_exp2(__fsub_rn(o_max, fmax)) : 0.0f;
    const float total_sum = __fmaf_rn(rsum, s_me, __fmul_rn(o_sum, s_ot));
    const float inv_sum = total_sum > 0.0f ? __fdiv_rn(1.0f, total_sum) : 0.0f;

    float4 r0, r1;
    r0.x = __fmul_rn(__fmaf_rn(a0.x, s_me, __fmul_rn(__shfl_xor_sync(0xffffffffu, a0.x, 16), s_ot)), inv_sum);
    r0.y = __fmul_rn(__fmaf_rn(a0.y, s_me, __fmul_rn(__shfl_xor_sync(0xffffffffu, a0.y, 16), s_ot)), inv_sum);
    r0.z = __fmul_rn(__fmaf_rn(a0.z, s_me, __fmul_rn(__shfl_xor_sync(0xffffffffu, a0.z, 16), s_ot)), inv_sum);
    r0.w = __fmul_rn(__fmaf_rn(a0.w, s_me, __fmul_rn(__shfl_xor_sync(0xffffffffu, a0.w, 16), s_ot)), inv_sum);
    r1.x = __fmul_rn(__fmaf_rn(a1.x, s_me, __fmul_rn(__shfl_xor_sync(0xffffffffu, a1.x, 16), s_ot)), inv_sum);
    r1.y = __fmul_rn(__fmaf_rn(a1.y, s_me, __fmul_rn(__shfl_xor_sync(0xffffffffu, a1.y, 16), s_ot)), inv_sum);
    r1.z = __fmul_rn(__fmaf_rn(a1.z, s_me, __fmul_rn(__shfl_xor_sync(0xffffffffu, a1.z, 16), s_ot)), inv_sum);
    r1.w = __fmul_rn(__fmaf_rn(a1.w, s_me, __fmul_rn(__shfl_xor_sync(0xffffffffu, a1.w, 16), s_ot)), inv_sum);

    if (half_in_warp == 0) {
        const int64_t q_base_u4 = (row * static_cast<int64_t>(q_heads) + q_head) * kLanesPerTok;
        if (gate) {
            float4 g0, g1;
            unpack8_f4<IS_FP16>(reinterpret_cast<const uint4*>(gate)[q_base_u4 + lane16], g0, g1);
            r0.x = __fmul_rn(r0.x, tf_sigmoid(g0.x));
            r0.y = __fmul_rn(r0.y, tf_sigmoid(g0.y));
            r0.z = __fmul_rn(r0.z, tf_sigmoid(g0.z));
            r0.w = __fmul_rn(r0.w, tf_sigmoid(g0.w));
            r1.x = __fmul_rn(r1.x, tf_sigmoid(g1.x));
            r1.y = __fmul_rn(r1.y, tf_sigmoid(g1.y));
            r1.z = __fmul_rn(r1.z, tf_sigmoid(g1.z));
            r1.w = __fmul_rn(r1.w, tf_sigmoid(g1.w));
        }
        reinterpret_cast<uint4*>(out)[q_base_u4 + lane16] = pack8_f4<IS_FP16>(r0, r1);
    }
}

// -----------------------------------------------------------------------------
// Kernel 2A: Split-K FlashDecoding partial (16x GQA reuse, prefetch, MUFU.EX2).
// Grid:  (kv_heads, splits, rows), Block: 256 (16 half-warps = 16 q_heads).
// Uses sub-tile size 4 -> 0 B stack, 0 B spills on sm_70, sm_80, sm_120a!
// -----------------------------------------------------------------------------
template <bool IS_FP16>
__device__ __forceinline__ void gqa_decode_splitk_partial_impl(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, float* __restrict__ partial_acc,
    float* __restrict__ partial_max, float* __restrict__ partial_sum,
    const int64_t* __restrict__ positions,
    int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
    float sm_scale, int splits, SmemTile16& smem) {
    constexpr int kBC = 16;

    const int kv_head = blockIdx.x;
    const int split_idx = blockIdx.y;
    const int64_t row = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane16 = tid & 15;
    const int l2 = lane16 * 2;
    const int half_id = tid >> 4;  // 0..15
    const int group = q_heads / kv_heads;
    const int64_t pos = positions[row];

    const int64_t start = (pos >= 0 && kv_slots > 0) ? compute_start(pos, ring_window) : 1;
    const int64_t end_inc = (pos >= 0 && kv_slots > 0) ? compute_end_inclusive(pos, kv_slots, ring_window) : 0;
    const int64_t total_len = end_inc - start + 1;

    int64_t s0 = 0, s1 = 0;
    if (total_len > 0) {
        const int64_t tiles = (total_len + kBC - 1) / kBC;
        const int64_t tiles_per_split = (tiles + splits - 1) / splits;
        s0 = static_cast<int64_t>(split_idx) * tiles_per_split * kBC;
        s1 = s0 + tiles_per_split * kBC;
        if (s1 > total_len) s1 = total_len;
    }

    if (s0 >= s1) {
        for (int g = half_id; g < group; g += 16) {
            const int q_head = kv_head * group + g;
            if (lane16 == 0) {
                const int64_t ms_idx = (row * static_cast<int64_t>(q_heads) + q_head) * splits + split_idx;
                partial_max[ms_idx] = -INFINITY;
                partial_sum[ms_idx] = 0.0f;
            }
        }
        return;
    }

    const float scale_log2 = __fmul_rn(sm_scale, kLog2e);
    const int64_t kv_row_stride_u4 = static_cast<int64_t>(kv_heads) * kLanesPerTok;
    const int64_t kv_head_off_u4 = static_cast<int64_t>(kv_head) * kLanesPerTok;
    const uint4* __restrict__ k_u4 = reinterpret_cast<const uint4*>(k_cache) + kv_head_off_u4;
    const uint4* __restrict__ v_u4 = reinterpret_cast<const uint4*>(v_cache) + kv_head_off_u4;
    const uint4* __restrict__ q_u4 = reinterpret_cast<const uint4*>(q);

    for (int g_base = 0; g_base < group; g_base += 16) {
        const int g = g_base + half_id;
        const bool active_q = (g < group);
        const int q_head = kv_head * group + g;

        float4 q0 = make_float4(0, 0, 0, 0), q1 = make_float4(0, 0, 0, 0);
        float4 a0 = make_float4(0, 0, 0, 0), a1 = make_float4(0, 0, 0, 0);
        if (active_q) {
            const int64_t q_base_u4 = (row * static_cast<int64_t>(q_heads) + q_head) * kLanesPerTok;
            unpack8_f4<IS_FP16>(q_u4[q_base_u4 + lane16], q0, q1);
        }

        float rmax = -INFINITY;
        float rsum = 0.0f;
        const int64_t t_first = start + s0;
        int64_t slot_base = ring_window > 0 ? (t_first % kv_slots) : t_first;

        // Software-pipelined prefetch: tile 0 loaded before entering loop.
        int64_t t_cur = s0;
        int tile_len = static_cast<int>((s1 - t_cur) < kBC ? (s1 - t_cur) : kBC);
        uint4 k_pf = make_uint4(0, 0, 0, 0);
        uint4 v_pf = make_uint4(0, 0, 0, 0);
        if (half_id < tile_len) {
            int64_t s = slot_base + half_id;
            if (ring_window > 0 && s >= kv_slots) s -= kv_slots;
            const int64_t off = s * kv_row_stride_u4 + lane16;
            k_pf = k_u4[off];
            v_pf = v_u4[off];
        }
        slot_base += tile_len;
        if (ring_window > 0 && slot_base >= kv_slots) slot_base -= kv_slots;

        while (t_cur < s1) {
            if (half_id < tile_len) smem_store<IS_FP16>(smem, half_id, lane16, k_pf, v_pf);
            __syncthreads();

            const int64_t t_next = t_cur + kBC;
            const int next_len = (t_next < s1) ? static_cast<int>((s1 - t_next) < kBC ? (s1 - t_next) : kBC) : 0;
            if (half_id < next_len) {
                int64_t s = slot_base + half_id;
                if (ring_window > 0 && s >= kv_slots) s -= kv_slots;
                const int64_t off = s * kv_row_stride_u4 + lane16;
                k_pf = k_u4[off];
                v_pf = v_u4[off];
            }
            slot_base += next_len;
            if (ring_window > 0 && slot_base >= kv_slots) slot_base -= kv_slots;

            if (active_q) {
                if (tile_len == kBC) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int base = sub * 4;
                        float4 k0, k1;
                        smem_load_k<IS_FP16>(smem, base + 0, lane16, k0, k1);
                        const float sc0 = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);
                        smem_load_k<IS_FP16>(smem, base + 1, lane16, k0, k1);
                        const float sc1 = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);
                        smem_load_k<IS_FP16>(smem, base + 2, lane16, k0, k1);
                        const float sc2 = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);
                        smem_load_k<IS_FP16>(smem, base + 3, lane16, k0, k1);
                        const float sc3 = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);

                        const float tm = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                        const float nm = fmaxf(rmax, tm);
                        const float alpha = rsum > 0.0f ? fast_exp2(__fsub_rn(rmax, nm)) : 0.0f;
                        rsum = __fmul_rn(rsum, alpha);
                        scale_f4(a0, a1, alpha);
                        rmax = nm;

                        const float w0 = fast_exp2(__fsub_rn(sc0, nm));
                        const float w1 = fast_exp2(__fsub_rn(sc1, nm));
                        const float w2 = fast_exp2(__fsub_rn(sc2, nm));
                        const float w3 = fast_exp2(__fsub_rn(sc3, nm));
                        rsum = __fadd_rn(rsum, __fadd_rn(__fadd_rn(w0, w1), __fadd_rn(w2, w3)));

                        float4 v0, v1;
                        smem_load_v<IS_FP16>(smem, base + 0, lane16, v0, v1);
                        fma_f4(a0, a1, w0, v0, v1);
                        smem_load_v<IS_FP16>(smem, base + 1, lane16, v0, v1);
                        fma_f4(a0, a1, w1, v0, v1);
                        smem_load_v<IS_FP16>(smem, base + 2, lane16, v0, v1);
                        fma_f4(a0, a1, w2, v0, v1);
                        smem_load_v<IS_FP16>(smem, base + 3, lane16, v0, v1);
                        fma_f4(a0, a1, w3, v0, v1);
                    }
                } else {
                    for (int tok = 0; tok < tile_len; ++tok) {
                        float4 k0, k1, v0, v1;
                        smem_load_k<IS_FP16>(smem, tok, lane16, k0, k1);
                        const float sc = __fmul_rn(h16_sum(dot_f4(q0, q1, k0, k1)), scale_log2);
                        const float nm = fmaxf(rmax, sc);
                        const float alpha = rsum > 0.0f ? fast_exp2(__fsub_rn(rmax, nm)) : 0.0f;
                        const float w = fast_exp2(__fsub_rn(sc, nm));
                        rsum = __fmaf_rn(rsum, alpha, w);
                        scale_f4(a0, a1, alpha);
                        smem_load_v<IS_FP16>(smem, tok, lane16, v0, v1);
                        fma_f4(a0, a1, w, v0, v1);
                        rmax = nm;
                    }
                }
            }
            t_cur = t_next;
            tile_len = next_len;
            __syncthreads();
        }

        if (active_q) {
            const int64_t ms_idx = (row * static_cast<int64_t>(q_heads) + q_head) * splits + split_idx;
            float4* p_acc_f4 = reinterpret_cast<float4*>(partial_acc + ms_idx * kHeadDim);
            p_acc_f4[l2] = a0;
            p_acc_f4[l2 + 1] = a1;
            if (lane16 == 0) {
                partial_max[ms_idx] = rmax;
                partial_sum[ms_idx] = rsum;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2B: Split-K FlashDecoding reduce + fused sigmoid output gate.
// -----------------------------------------------------------------------------
template <bool IS_FP16>
__device__ __forceinline__ void gqa_decode_splitk_reduce_impl(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_max,
    const float* __restrict__ partial_sum, const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out, const int64_t* __restrict__ positions,
    int q_heads, int kv_heads, int64_t kv_slots, int ring_window, int splits) {
    (void)kv_heads;
    (void)ring_window;
    const int q_head = blockIdx.x;
    const int64_t row = blockIdx.y;
    const int d = threadIdx.x;
    const int64_t q_base = (row * static_cast<int64_t>(q_heads) + q_head) * kHeadDim;
    const int64_t pos = positions[row];

    if (pos < 0 || kv_slots <= 0) {
        out[q_base + d] = 0;
        return;
    }

    const int64_t ms_base = (row * static_cast<int64_t>(q_heads) + q_head) * splits;
    const int64_t acc_base = ms_base * kHeadDim;

    float gmax = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float sm = partial_max[ms_base + s];
        if (partial_sum[ms_base + s] > 0.0f) gmax = fmaxf(gmax, sm);
    }

    float gsum = 0.0f;
    float gacc = 0.0f;
    if (gmax > -INFINITY) {
        for (int s = 0; s < splits; ++s) {
            const float ps = partial_sum[ms_base + s];
            if (ps > 0.0f) {
                const float alpha = fast_exp2(__fsub_rn(partial_max[ms_base + s], gmax));
                gsum = __fmaf_rn(ps, alpha, gsum);
                gacc = __fmaf_rn(partial_acc[acc_base + static_cast<int64_t>(s) * kHeadDim + d], alpha, gacc);
            }
        }
    }

    const float inv = gsum > 0.0f ? __fdiv_rn(1.0f, gsum) : 0.0f;
    const float att = __fmul_rn(gacc, inv);
    const float g = gate ? tf_sigmoid(load16(gate, q_base + d, IS_FP16)) : 1.0f;
    out[q_base + d] = store16(__fmul_rn(att, g), IS_FP16);
}

// -----------------------------------------------------------------------------
// Kernel 3: GQA-grouped FlashAttention prefill (BR=2 rows x 16 q_heads per block).
// -----------------------------------------------------------------------------
template <bool IS_FP16>
__device__ __forceinline__ void gqa_prefill_gated_impl(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out, const int64_t* __restrict__ positions,
    int rows, int q_heads, int kv_heads, int64_t kv_slots, int ring_window, float sm_scale,
    SmemTile16& smem) {
    constexpr int kBC = 16;

    const int row0 = static_cast<int>(blockIdx.x) * 2;
    const int row1 = row0 + 1;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane16 = tid & 15;
    const int half_id = tid >> 4;  // 0..15
    const int group = q_heads / kv_heads;

    int64_t st0 = 1, en0 = 0, st1 = 1, en1 = 0;
    bool v0 = false, v1 = false;
    if (row0 < rows) {
        const int64_t p0 = positions[row0];
        if (p0 >= 0 && kv_slots > 0) {
            st0 = compute_start(p0, ring_window);
            en0 = compute_end_inclusive(p0, kv_slots, ring_window);
            v0 = (st0 <= en0);
        }
    }
    if (row1 < rows) {
        const int64_t p1 = positions[row1];
        if (p1 >= 0 && kv_slots > 0) {
            st1 = compute_start(p1, ring_window);
            en1 = compute_end_inclusive(p1, kv_slots, ring_window);
            v1 = (st1 <= en1);
        }
    }

    const uint4* __restrict__ q_u4 = reinterpret_cast<const uint4*>(q);
    const uint4* __restrict__ g_u4 = reinterpret_cast<const uint4*>(gate);
    uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(out);

    if (!v0 && !v1) {
        for (int g = half_id; g < group; g += 16) {
            const int q_head = kv_head * group + g;
            if (row0 < rows) out_u4[(static_cast<int64_t>(row0) * q_heads + q_head) * kLanesPerTok + lane16] = make_uint4(0, 0, 0, 0);
            if (row1 < rows) out_u4[(static_cast<int64_t>(row1) * q_heads + q_head) * kLanesPerTok + lane16] = make_uint4(0, 0, 0, 0);
        }
        return;
    }

    const int64_t blk_start = (v0 && v1) ? (st0 < st1 ? st0 : st1) : (v0 ? st0 : st1);
    const int64_t blk_end = (v0 && v1) ? (en0 > en1 ? en0 : en1) : (v0 ? en0 : en1);
    const int64_t inner_start = (v0 && v1) ? (st0 > st1 ? st0 : st1) : blk_start;
    const int64_t inner_end = (v0 && v1) ? (en0 < en1 ? en0 : en1) : blk_end;
    const int64_t total_len = blk_end - blk_start + 1;

    const float scale_log2 = __fmul_rn(sm_scale, kLog2e);
    const int64_t kv_row_stride_u4 = static_cast<int64_t>(kv_heads) * kLanesPerTok;
    const int64_t kv_head_off_u4 = static_cast<int64_t>(kv_head) * kLanesPerTok;
    const uint4* __restrict__ k_u4 = reinterpret_cast<const uint4*>(k_cache) + kv_head_off_u4;
    const uint4* __restrict__ v_u4 = reinterpret_cast<const uint4*>(v_cache) + kv_head_off_u4;

    for (int g_base = 0; g_base < group; g_base += 16) {
        const int g = g_base + half_id;
        const bool active_q = (g < group);
        const int q_head = kv_head * group + g;

        float4 q00 = make_float4(0, 0, 0, 0), q01 = make_float4(0, 0, 0, 0);
        float4 q10 = make_float4(0, 0, 0, 0), q11 = make_float4(0, 0, 0, 0);
        float4 a00 = make_float4(0, 0, 0, 0), a01 = make_float4(0, 0, 0, 0);
        float4 a10 = make_float4(0, 0, 0, 0), a11 = make_float4(0, 0, 0, 0);
        float rmax0 = -INFINITY, rsum0 = 0.0f;
        float rmax1 = -INFINITY, rsum1 = 0.0f;

        if (active_q && v0) {
            unpack8_f4<IS_FP16>(q_u4[(static_cast<int64_t>(row0) * q_heads + q_head) * kLanesPerTok + lane16], q00, q01);
        }
        if (active_q && v1) {
            unpack8_f4<IS_FP16>(q_u4[(static_cast<int64_t>(row1) * q_heads + q_head) * kLanesPerTok + lane16], q10, q11);
        }

        int64_t slot_base = ring_window > 0 ? (blk_start % kv_slots) : blk_start;
        for (int64_t t0 = 0; t0 < total_len; t0 += kBC) {
            const int64_t tile_t_start = blk_start + t0;
            const int tile_len = static_cast<int>((total_len - t0) < kBC ? (total_len - t0) : kBC);
            const int64_t tile_t_end = tile_t_start + tile_len - 1;

            if (half_id < tile_len) {
                int64_t s = slot_base + half_id;
                if (ring_window > 0 && s >= kv_slots) s -= kv_slots;
                const int64_t off = s * kv_row_stride_u4 + lane16;
                smem_store<IS_FP16>(smem, half_id, lane16, k_u4[off], v_u4[off]);
            }
            slot_base += tile_len;
            if (ring_window > 0 && slot_base >= kv_slots) slot_base -= kv_slots;
            __syncthreads();

            if (active_q) {
                const bool full_both = v0 && v1 && (tile_len == kBC) &&
                                       (tile_t_start >= inner_start) && (tile_t_end <= inner_end);
                if (full_both) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int base = sub * 4;
                        float4 k0, k1;
                        smem_load_k<IS_FP16>(smem, base + 0, lane16, k0, k1);
                        const float s0_0 = __fmul_rn(h16_sum(dot_f4(q00, q01, k0, k1)), scale_log2);
                        const float s1_0 = __fmul_rn(h16_sum(dot_f4(q10, q11, k0, k1)), scale_log2);
                        smem_load_k<IS_FP16>(smem, base + 1, lane16, k0, k1);
                        const float s0_1 = __fmul_rn(h16_sum(dot_f4(q00, q01, k0, k1)), scale_log2);
                        const float s1_1 = __fmul_rn(h16_sum(dot_f4(q10, q11, k0, k1)), scale_log2);
                        smem_load_k<IS_FP16>(smem, base + 2, lane16, k0, k1);
                        const float s0_2 = __fmul_rn(h16_sum(dot_f4(q00, q01, k0, k1)), scale_log2);
                        const float s1_2 = __fmul_rn(h16_sum(dot_f4(q10, q11, k0, k1)), scale_log2);
                        smem_load_k<IS_FP16>(smem, base + 3, lane16, k0, k1);
                        const float s0_3 = __fmul_rn(h16_sum(dot_f4(q00, q01, k0, k1)), scale_log2);
                        const float s1_3 = __fmul_rn(h16_sum(dot_f4(q10, q11, k0, k1)), scale_log2);

                        const float nm0 = fmaxf(rmax0, fmaxf(fmaxf(s0_0, s0_1), fmaxf(s0_2, s0_3)));
                        const float nm1 = fmaxf(rmax1, fmaxf(fmaxf(s1_0, s1_1), fmaxf(s1_2, s1_3)));
                        const float al0 = rsum0 > 0.0f ? fast_exp2(__fsub_rn(rmax0, nm0)) : 0.0f;
                        const float al1 = rsum1 > 0.0f ? fast_exp2(__fsub_rn(rmax1, nm1)) : 0.0f;
                        rsum0 = __fmul_rn(rsum0, al0);
                        rsum1 = __fmul_rn(rsum1, al1);
                        scale_f4(a00, a01, al0);
                        scale_f4(a10, a11, al1);
                        rmax0 = nm0;
                        rmax1 = nm1;

                        const float w0_0 = fast_exp2(__fsub_rn(s0_0, nm0));
                        const float w1_0 = fast_exp2(__fsub_rn(s1_0, nm1));
                        const float w0_1 = fast_exp2(__fsub_rn(s0_1, nm0));
                        const float w1_1 = fast_exp2(__fsub_rn(s1_1, nm1));
                        const float w0_2 = fast_exp2(__fsub_rn(s0_2, nm0));
                        const float w1_2 = fast_exp2(__fsub_rn(s1_2, nm1));
                        const float w0_3 = fast_exp2(__fsub_rn(s0_3, nm0));
                        const float w1_3 = fast_exp2(__fsub_rn(s1_3, nm1));

                        rsum0 = __fadd_rn(rsum0, __fadd_rn(__fadd_rn(w0_0, w0_1), __fadd_rn(w0_2, w0_3)));
                        rsum1 = __fadd_rn(rsum1, __fadd_rn(__fadd_rn(w1_0, w1_1), __fadd_rn(w1_2, w1_3)));

                        float4 vv0, vv1;
                        smem_load_v<IS_FP16>(smem, base + 0, lane16, vv0, vv1);
                        fma_f4(a00, a01, w0_0, vv0, vv1);
                        fma_f4(a10, a11, w1_0, vv0, vv1);
                        smem_load_v<IS_FP16>(smem, base + 1, lane16, vv0, vv1);
                        fma_f4(a00, a01, w0_1, vv0, vv1);
                        fma_f4(a10, a11, w1_1, vv0, vv1);
                        smem_load_v<IS_FP16>(smem, base + 2, lane16, vv0, vv1);
                        fma_f4(a00, a01, w0_2, vv0, vv1);
                        fma_f4(a10, a11, w1_2, vv0, vv1);
                        smem_load_v<IS_FP16>(smem, base + 3, lane16, vv0, vv1);
                        fma_f4(a00, a01, w0_3, vv0, vv1);
                        fma_f4(a10, a11, w1_3, vv0, vv1);
                    }
                } else {
                    for (int tok = 0; tok < tile_len; ++tok) {
                        const int64_t t = tile_t_start + tok;
                        const bool m0 = v0 && (t >= st0) && (t <= en0);
                        const bool m1 = v1 && (t >= st1) && (t <= en1);
                        if (!m0 && !m1) continue;
                        float4 k0, k1, vv0, vv1;
                        smem_load_k<IS_FP16>(smem, tok, lane16, k0, k1);
                        smem_load_v<IS_FP16>(smem, tok, lane16, vv0, vv1);
                        if (m0) {
                            const float sc = __fmul_rn(h16_sum(dot_f4(q00, q01, k0, k1)), scale_log2);
                            const float nm = fmaxf(rmax0, sc);
                            const float al = rsum0 > 0.0f ? fast_exp2(__fsub_rn(rmax0, nm)) : 0.0f;
                            const float w = fast_exp2(__fsub_rn(sc, nm));
                            rsum0 = __fmaf_rn(rsum0, al, w);
                            scale_f4(a00, a01, al);
                            fma_f4(a00, a01, w, vv0, vv1);
                            rmax0 = nm;
                        }
                        if (m1) {
                            const float sc = __fmul_rn(h16_sum(dot_f4(q10, q11, k0, k1)), scale_log2);
                            const float nm = fmaxf(rmax1, sc);
                            const float al = rsum1 > 0.0f ? fast_exp2(__fsub_rn(rmax1, nm)) : 0.0f;
                            const float w = fast_exp2(__fsub_rn(sc, nm));
                            rsum1 = __fmaf_rn(rsum1, al, w);
                            scale_f4(a10, a11, al);
                            fma_f4(a10, a11, w, vv0, vv1);
                            rmax1 = nm;
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_q) {
            if (row0 < rows) {
                const int64_t q_base_u4 = (static_cast<int64_t>(row0) * q_heads + q_head) * kLanesPerTok;
                if (!v0) {
                    out_u4[q_base_u4 + lane16] = make_uint4(0, 0, 0, 0);
                } else {
                    const float inv = rsum0 > 0.0f ? __fdiv_rn(1.0f, rsum0) : 0.0f;
                    scale_f4(a00, a01, inv);
                    if (gate) {
                        float4 g0, g1;
                        unpack8_f4<IS_FP16>(g_u4[q_base_u4 + lane16], g0, g1);
                        a00.x = __fmul_rn(a00.x, tf_sigmoid(g0.x));
                        a00.y = __fmul_rn(a00.y, tf_sigmoid(g0.y));
                        a00.z = __fmul_rn(a00.z, tf_sigmoid(g0.z));
                        a00.w = __fmul_rn(a00.w, tf_sigmoid(g0.w));
                        a01.x = __fmul_rn(a01.x, tf_sigmoid(g1.x));
                        a01.y = __fmul_rn(a01.y, tf_sigmoid(g1.y));
                        a01.z = __fmul_rn(a01.z, tf_sigmoid(g1.z));
                        a01.w = __fmul_rn(a01.w, tf_sigmoid(g1.w));
                    }
                    out_u4[q_base_u4 + lane16] = pack8_f4<IS_FP16>(a00, a01);
                }
            }
            if (row1 < rows) {
                const int64_t q_base_u4 = (static_cast<int64_t>(row1) * q_heads + q_head) * kLanesPerTok;
                if (!v1) {
                    out_u4[q_base_u4 + lane16] = make_uint4(0, 0, 0, 0);
                } else {
                    const float inv = rsum1 > 0.0f ? __fdiv_rn(1.0f, rsum1) : 0.0f;
                    scale_f4(a10, a11, inv);
                    if (gate) {
                        float4 g0, g1;
                        unpack8_f4<IS_FP16>(g_u4[q_base_u4 + lane16], g0, g1);
                        a10.x = __fmul_rn(a10.x, tf_sigmoid(g0.x));
                        a10.y = __fmul_rn(a10.y, tf_sigmoid(g0.y));
                        a10.z = __fmul_rn(a10.z, tf_sigmoid(g0.z));
                        a10.w = __fmul_rn(a10.w, tf_sigmoid(g0.w));
                        a11.x = __fmul_rn(a11.x, tf_sigmoid(g1.x));
                        a11.y = __fmul_rn(a11.y, tf_sigmoid(g1.y));
                        a11.z = __fmul_rn(a11.z, tf_sigmoid(g1.z));
                        a11.w = __fmul_rn(a11.w, tf_sigmoid(g1.w));
                    }
                    out_u4[q_base_u4 + lane16] = pack8_f4<IS_FP16>(a10, a11);
                }
            }
        }
    }
}

}  // namespace mg_attn

extern "C" __global__ void __launch_bounds__(128, 4)
tf_mg_gqa_decode_gated(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
                       const uint16_t* __restrict__ v_cache, const uint16_t* __restrict__ gate,
                       uint16_t* __restrict__ out, const int64_t* __restrict__ positions,
                       int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                       float sm_scale, int is_fp16) {
    __shared__ mg_attn::SmemTile16 smem;
    if (is_fp16) {
        mg_attn::gqa_decode_dropin_impl<true>(q, k_cache, v_cache, gate, out, positions,
                                              q_heads, kv_heads, kv_slots, ring_window, sm_scale, smem);
    } else {
        mg_attn::gqa_decode_dropin_impl<false>(q, k_cache, v_cache, gate, out, positions,
                                               q_heads, kv_heads, kv_slots, ring_window, sm_scale, smem);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_mg_gqa_decode_splitk_partial(const uint16_t* __restrict__ q,
                                const uint16_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ v_cache,
                                float* __restrict__ partial_acc,
                                float* __restrict__ partial_max,
                                float* __restrict__ partial_sum,
                                const int64_t* __restrict__ positions,
                                int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                                float sm_scale, int is_fp16, int splits) {
    __shared__ mg_attn::SmemTile16 smem;
    if (is_fp16) {
        mg_attn::gqa_decode_splitk_partial_impl<true>(q, k_cache, v_cache, partial_acc,
                                                      partial_max, partial_sum, positions,
                                                      q_heads, kv_heads, kv_slots, ring_window,
                                                      sm_scale, splits, smem);
    } else {
        mg_attn::gqa_decode_splitk_partial_impl<false>(q, k_cache, v_cache, partial_acc,
                                                       partial_max, partial_sum, positions,
                                                       q_heads, kv_heads, kv_slots, ring_window,
                                                       sm_scale, splits, smem);
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_mg_gqa_decode_splitk_reduce(const float* __restrict__ partial_acc,
                               const float* __restrict__ partial_max,
                               const float* __restrict__ partial_sum,
                               const uint16_t* __restrict__ gate,
                               uint16_t* __restrict__ out,
                               const int64_t* __restrict__ positions,
                               int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                               int splits, int is_fp16) {
    if (is_fp16) {
        mg_attn::gqa_decode_splitk_reduce_impl<true>(partial_acc, partial_max, partial_sum,
                                                     gate, out, positions,
                                                     q_heads, kv_heads, kv_slots, ring_window, splits);
    } else {
        mg_attn::gqa_decode_splitk_reduce_impl<false>(partial_acc, partial_max, partial_sum,
                                                      gate, out, positions,
                                                      q_heads, kv_heads, kv_slots, ring_window, splits);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_mg_gqa_prefill_gated(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
                        const uint16_t* __restrict__ v_cache, const uint16_t* __restrict__ gate,
                        uint16_t* __restrict__ out, const int64_t* __restrict__ positions,
                        int rows, int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                        float sm_scale, int is_fp16) {
    __shared__ mg_attn::SmemTile16 smem;
    if (is_fp16) {
        mg_attn::gqa_prefill_gated_impl<true>(q, k_cache, v_cache, gate, out, positions,
                                              rows, q_heads, kv_heads, kv_slots, ring_window, sm_scale, smem);
    } else {
        mg_attn::gqa_prefill_gated_impl<false>(q, k_cache, v_cache, gate, out, positions,
                                               rows, q_heads, kv_heads, kv_slots, ring_window, sm_scale, smem);
    }
}

extern "C" int tf_mg_gqa_choose_splits(int rows, int kv_heads, int64_t max_len, int sm_count) {
    if (rows <= 0 || kv_heads <= 0 || max_len <= 0) return 1;
    const int base_blocks = rows * kv_heads;
    const int target_blocks = sm_count > 0 ? sm_count * 2 : 160;
    int splits = (target_blocks + base_blocks - 1) / base_blocks;
    int max_by_len = static_cast<int>((max_len + 63) / 64);
    if (max_by_len < 1) max_by_len = 1;
    if (splits > max_by_len) splits = max_by_len;
    if (splits > 128) splits = 128;
    if (splits < 1) splits = 1;
    return splits;
}
