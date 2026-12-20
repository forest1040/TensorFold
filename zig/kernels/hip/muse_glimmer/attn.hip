// Muse Glimmer hybrid 3:1 SWA/NoPE gated GQA attention kernel for HIP (Wave32, gfx1151).
// Cooperative LDS K/V tile loader shared across 4 Q heads per block when same_kv holds
// (true for Muse-Glimmer: q_heads=32, kv_heads=2 -> group=16, 4 Q heads/CTA).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace mg_hip_attn {

constexpr int kHeadDim = 128;
constexpr int kPerLane = kHeadDim / 32;  // 4
constexpr int kLanesPerTok = kHeadDim / 8;  // 16 uint4s per token
constexpr int kBC = 16;
constexpr int kWarps = 4;
constexpr float kLog2e = 1.4426950408889634f;

struct SmemTile16 {
    uint4 k[kBC][kLanesPerTok + 1];
    uint4 v[kBC][kLanesPerTok + 1];
};

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
        return static_cast<uint16_t>(u >> 16u);
    }
    const uint32_t bias = 0x00007FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16u);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

__device__ __forceinline__ uint16_t f32_to_fp16_rn(float v) {
    const __half hv = __float2half_rn(v);
    uint16_t bits;
    memcpy(&bits, &hv, sizeof(bits));
    return bits;
}

template <bool IS_FP16>
__device__ __forceinline__ float load16(const uint16_t* p, int64_t idx) {
    const uint16_t raw = p[idx];
    return IS_FP16 ? fp16_to_f32(raw) : bf16_to_f32(raw);
}

template <bool IS_FP16>
__device__ __forceinline__ uint16_t store16(float v) {
    return IS_FP16 ? f32_to_fp16_rn(v) : f32_to_bf16_rn(v);
}

template <bool IS_FP16>
__device__ __forceinline__ void unpack8_f4(uint4 raw, float4& o0, float4& o1) {
    o0.x = IS_FP16 ? fp16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)) : bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    o0.y = IS_FP16 ? fp16_to_f32(static_cast<uint16_t>(raw.x >> 16u))    : bf16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
    o0.z = IS_FP16 ? fp16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)) : bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    o0.w = IS_FP16 ? fp16_to_f32(static_cast<uint16_t>(raw.y >> 16u))    : bf16_to_f32(static_cast<uint16_t>(raw.y >> 16u));
    o1.x = IS_FP16 ? fp16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu)) : bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
    o1.y = IS_FP16 ? fp16_to_f32(static_cast<uint16_t>(raw.z >> 16u))    : bf16_to_f32(static_cast<uint16_t>(raw.z >> 16u));
    o1.z = IS_FP16 ? fp16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu)) : bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
    o1.w = IS_FP16 ? fp16_to_f32(static_cast<uint16_t>(raw.w >> 16u))    : bf16_to_f32(static_cast<uint16_t>(raw.w >> 16u));
}

template <bool IS_FP16>
__device__ __forceinline__ uint4 pack8_f4(float4 a, float4 b) {
    uint4 out;
    out.x = static_cast<uint32_t>(store16<IS_FP16>(a.x)) | (static_cast<uint32_t>(store16<IS_FP16>(a.y)) << 16u);
    out.y = static_cast<uint32_t>(store16<IS_FP16>(a.z)) | (static_cast<uint32_t>(store16<IS_FP16>(a.w)) << 16u);
    out.z = static_cast<uint32_t>(store16<IS_FP16>(b.x)) | (static_cast<uint32_t>(store16<IS_FP16>(b.y)) << 16u);
    out.w = static_cast<uint32_t>(store16<IS_FP16>(b.z)) | (static_cast<uint32_t>(store16<IS_FP16>(b.w)) << 16u);
    return out;
}

__device__ __forceinline__ float dot_f4(float4 a0, float4 a1, float4 b0, float4 b1) {
    return (a0.x * b0.x + a0.y * b0.y) + (a0.z * b0.z + a0.w * b0.w)
         + (a1.x * b1.x + a1.y * b1.y) + (a1.z * b1.z + a1.w * b1.w);
}

__device__ __forceinline__ void scale_f4(float4& a0, float4& a1, float s) {
    a0.x *= s; a0.y *= s; a0.z *= s; a0.w *= s;
    a1.x *= s; a1.y *= s; a1.z *= s; a1.w *= s;
}

__device__ __forceinline__ void fma_f4(float4& a0, float4& a1, float w, float4 v0, float4 v1) {
    a0.x += w * v0.x; a0.y += w * v0.y; a0.z += w * v0.z; a0.w += w * v0.w;
    a1.x += w * v1.x; a1.y += w * v1.y; a1.z += w * v1.z; a1.w += w * v1.w;
}

__device__ __forceinline__ float h16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    return h16_sum(v);
}

__device__ __forceinline__ float tf_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = expf(-x);
        return 1.0f / (1.0f + z);
    } else {
        const float z = expf(x);
        return z / (1.0f + z);
    }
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

template <bool IS_FP16>
__device__ __forceinline__ void gqa_decode_impl(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    const int64_t* __restrict__ positions,
    int q_heads, int kv_heads, int64_t kv_slots, int ring_window, float sm_scale,
    SmemTile16& smem) {
    #pragma clang fp contract(off)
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
        for (int j = 0; j < kPerLane; ++j) q_reg[j] = load16<IS_FP16>(q, q_base + lane + j * 32);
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
                dot += q_reg[j] * load16<IS_FP16>(k_cache, kv_base + lane + j * 32);
            }
            const float score = warp_sum(dot) * sm_scale;
            const float nm = fmaxf(rmax, score);
            const float alpha = rsum > 0.0f ? expf(rmax - nm) : 0.0f;
            const float w = expf(score - nm);
            rsum = rsum * alpha + w;
            rmax = nm;
            #pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                acc[j] = acc[j] * alpha + w * load16<IS_FP16>(v_cache, kv_base + lane + j * 32);
            }
            slot = next_ring_slot(slot, kv_slots, ring_window);
        }
        const float inv = rsum > 0.0f ? (1.0f / rsum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            const int d = lane + j * 32;
            const float att = acc[j] * inv;
            const float g = gate ? tf_sigmoid(load16<IS_FP16>(gate, q_base + d)) : 1.0f;
            out[q_base + d] = store16<IS_FP16>(att * g);
        }
        return;
    }

    const float scale_log2 = sm_scale * kLog2e;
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

        const int tok0 = half_id;
        const int tok1 = half_id + 8;
        if (tok0 < tile_len) {
            int64_t s = slot_base + tok0;
            if (ring_window > 0 && s >= kv_slots) s -= kv_slots;
            const int64_t off = s * kv_row_stride_u4 + lane16;
            smem.k[tok0][lane16] = k_u4[off];
            smem.v[tok0][lane16] = v_u4[off];
        }
        if (tok1 < tile_len) {
            int64_t s = slot_base + tok1;
            if (ring_window > 0 && s >= kv_slots) s -= kv_slots;
            const int64_t off = s * kv_row_stride_u4 + lane16;
            smem.k[tok1][lane16] = k_u4[off];
            smem.v[tok1][lane16] = v_u4[off];
        }
        slot_base += tile_len;
        if (ring_window > 0 && slot_base >= kv_slots) slot_base -= kv_slots;
        __syncthreads();

        if (valid_head) {
            if (tile_len == kBC) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int b = half_in_warp + sub * 8;
                    float4 k0, k1;
                    unpack8_f4<IS_FP16>(smem.k[b + 0][lane16], k0, k1);
                    const float sc0 = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;
                    unpack8_f4<IS_FP16>(smem.k[b + 2][lane16], k0, k1);
                    const float sc1 = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;
                    unpack8_f4<IS_FP16>(smem.k[b + 4][lane16], k0, k1);
                    const float sc2 = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;
                    unpack8_f4<IS_FP16>(smem.k[b + 6][lane16], k0, k1);
                    const float sc3 = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;

                    const float tm = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                    const float nm = fmaxf(rmax, tm);
                    const float alpha = rsum > 0.0f ? exp2f(rmax - nm) : 0.0f;
                    rsum *= alpha;
                    scale_f4(a0, a1, alpha);
                    rmax = nm;

                    const float w0 = exp2f(sc0 - nm);
                    const float w1 = exp2f(sc1 - nm);
                    const float w2 = exp2f(sc2 - nm);
                    const float w3 = exp2f(sc3 - nm);
                    rsum += (w0 + w1) + (w2 + w3);

                    float4 v0, v1;
                    unpack8_f4<IS_FP16>(smem.v[b + 0][lane16], v0, v1);
                    fma_f4(a0, a1, w0, v0, v1);
                    unpack8_f4<IS_FP16>(smem.v[b + 2][lane16], v0, v1);
                    fma_f4(a0, a1, w1, v0, v1);
                    unpack8_f4<IS_FP16>(smem.v[b + 4][lane16], v0, v1);
                    fma_f4(a0, a1, w2, v0, v1);
                    unpack8_f4<IS_FP16>(smem.v[b + 6][lane16], v0, v1);
                    fma_f4(a0, a1, w3, v0, v1);
                }
            } else {
                for (int tok = half_in_warp; tok < tile_len; tok += 2) {
                    float4 k0, k1, v0, v1;
                    unpack8_f4<IS_FP16>(smem.k[tok][lane16], k0, k1);
                    const float sc = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;
                    const float nm = fmaxf(rmax, sc);
                    const float alpha = rsum > 0.0f ? exp2f(rmax - nm) : 0.0f;
                    const float w = exp2f(sc - nm);
                    rsum = rsum * alpha + w;
                    scale_f4(a0, a1, alpha);
                    unpack8_f4<IS_FP16>(smem.v[tok][lane16], v0, v1);
                    fma_f4(a0, a1, w, v0, v1);
                    rmax = nm;
                }
            }
        }
        __syncthreads();
    }

    if (!valid_head) return;

    const float o_max = __shfl_xor(rmax, 16, 32);
    const float o_sum = __shfl_xor(rsum, 16, 32);
    const float fmax_v = fmaxf(rmax, o_max);
    const float s_me = rsum > 0.0f ? exp2f(rmax - fmax_v) : 0.0f;
    const float s_ot = o_sum > 0.0f ? exp2f(o_max - fmax_v) : 0.0f;
    const float total_sum = rsum * s_me + o_sum * s_ot;
    const float inv_sum = total_sum > 0.0f ? (1.0f / total_sum) : 0.0f;

    float4 r0, r1;
    r0.x = (a0.x * s_me + __shfl_xor(a0.x, 16, 32) * s_ot) * inv_sum;
    r0.y = (a0.y * s_me + __shfl_xor(a0.y, 16, 32) * s_ot) * inv_sum;
    r0.z = (a0.z * s_me + __shfl_xor(a0.z, 16, 32) * s_ot) * inv_sum;
    r0.w = (a0.w * s_me + __shfl_xor(a0.w, 16, 32) * s_ot) * inv_sum;
    r1.x = (a1.x * s_me + __shfl_xor(a1.x, 16, 32) * s_ot) * inv_sum;
    r1.y = (a1.y * s_me + __shfl_xor(a1.y, 16, 32) * s_ot) * inv_sum;
    r1.z = (a1.z * s_me + __shfl_xor(a1.z, 16, 32) * s_ot) * inv_sum;
    r1.w = (a1.w * s_me + __shfl_xor(a1.w, 16, 32) * s_ot) * inv_sum;

    if (half_in_warp == 0) {
        const int64_t q_base_u4 = (row * static_cast<int64_t>(q_heads) + q_head) * kLanesPerTok;
        if (gate) {
            float4 g0, g1;
            unpack8_f4<IS_FP16>(reinterpret_cast<const uint4*>(gate)[q_base_u4 + lane16], g0, g1);
            r0.x *= tf_sigmoid(g0.x); r0.y *= tf_sigmoid(g0.y);
            r0.z *= tf_sigmoid(g0.z); r0.w *= tf_sigmoid(g0.w);
            r1.x *= tf_sigmoid(g1.x); r1.y *= tf_sigmoid(g1.y);
            r1.z *= tf_sigmoid(g1.z); r1.w *= tf_sigmoid(g1.w);
        }
        reinterpret_cast<uint4*>(out)[q_base_u4 + lane16] = pack8_f4<IS_FP16>(r0, r1);
    }
}

}  // namespace mg_hip_attn

extern "C" __global__ void __launch_bounds__(128)
tf_mg_gqa_decode_gated(const uint16_t* __restrict__ q,
                       const uint16_t* __restrict__ k_cache,
                       const uint16_t* __restrict__ v_cache,
                       const uint16_t* __restrict__ gate,
                       uint16_t* __restrict__ out,
                       const int64_t* __restrict__ positions,
                       int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                       float sm_scale, int is_fp16) {
    __shared__ mg_hip_attn::SmemTile16 smem;
    if (is_fp16) {
        mg_hip_attn::gqa_decode_impl<true>(
            q, k_cache, v_cache, gate, out, positions,
            q_heads, kv_heads, kv_slots, ring_window, sm_scale, smem);
    } else {
        mg_hip_attn::gqa_decode_impl<false>(
            q, k_cache, v_cache, gate, out, positions,
            q_heads, kv_heads, kv_slots, ring_window, sm_scale, smem);
    }
}

// Split-KV Flash-Decoding partial kernel (16x GQA reuse per KV head, software-pipelined prefetch).
// Grid: (kv_heads, splits, rows), Block: (256, 1, 1) (16 half-waves = 16 Q heads sharing one K/V tile).
// Matches CUDA Lane C layout: partial_m/l at ((row * q_heads + q_head) * splits + split_idx),
// partial_o at ms_idx * 128.
template <bool IS_FP16>
__device__ __forceinline__ void gqa_decode_splitk_partial_impl(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int64_t* __restrict__ positions,
    int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
    float sm_scale, int splits, mg_hip_attn::SmemTile16& smem) {
    #pragma clang fp contract(off)
    using namespace mg_hip_attn;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int64_t row = static_cast<int64_t>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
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
                const int64_t ml_idx = (row * static_cast<int64_t>(q_heads) + q_head) * splits + split_idx;
                partial_m[ml_idx] = -INFINITY;
                partial_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    const float scale_log2 = sm_scale * kLog2e;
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
            if (half_id < tile_len) {
                smem.k[half_id][lane16] = k_pf;
                smem.v[half_id][lane16] = v_pf;
            }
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
                        unpack8_f4<IS_FP16>(smem.k[base + 0][lane16], k0, k1);
                        const float sc0 = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;
                        unpack8_f4<IS_FP16>(smem.k[base + 1][lane16], k0, k1);
                        const float sc1 = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;
                        unpack8_f4<IS_FP16>(smem.k[base + 2][lane16], k0, k1);
                        const float sc2 = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;
                        unpack8_f4<IS_FP16>(smem.k[base + 3][lane16], k0, k1);
                        const float sc3 = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;

                        const float tm = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                        const float nm = fmaxf(rmax, tm);
                        const float alpha = rsum > 0.0f ? exp2f(rmax - nm) : 0.0f;
                        rsum *= alpha;
                        scale_f4(a0, a1, alpha);
                        rmax = nm;

                        const float w0 = exp2f(sc0 - nm);
                        const float w1 = exp2f(sc1 - nm);
                        const float w2 = exp2f(sc2 - nm);
                        const float w3 = exp2f(sc3 - nm);
                        rsum += (w0 + w1) + (w2 + w3);

                        float4 v0, v1;
                        unpack8_f4<IS_FP16>(smem.v[base + 0][lane16], v0, v1);
                        fma_f4(a0, a1, w0, v0, v1);
                        unpack8_f4<IS_FP16>(smem.v[base + 1][lane16], v0, v1);
                        fma_f4(a0, a1, w1, v0, v1);
                        unpack8_f4<IS_FP16>(smem.v[base + 2][lane16], v0, v1);
                        fma_f4(a0, a1, w2, v0, v1);
                        unpack8_f4<IS_FP16>(smem.v[base + 3][lane16], v0, v1);
                        fma_f4(a0, a1, w3, v0, v1);
                    }
                } else {
                    for (int tok = 0; tok < tile_len; ++tok) {
                        float4 k0, k1, v0, v1;
                        unpack8_f4<IS_FP16>(smem.k[tok][lane16], k0, k1);
                        const float sc = h16_sum(dot_f4(q0, q1, k0, k1)) * scale_log2;
                        const float nm = fmaxf(rmax, sc);
                        const float alpha = rsum > 0.0f ? exp2f(rmax - nm) : 0.0f;
                        const float w = exp2f(sc - nm);
                        rsum = rsum * alpha + w;
                        scale_f4(a0, a1, alpha);
                        unpack8_f4<IS_FP16>(smem.v[tok][lane16], v0, v1);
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
            const int64_t ml_idx = (row * static_cast<int64_t>(q_heads) + q_head) * splits + split_idx;
            float4* dst = reinterpret_cast<float4*>(partial_o + ml_idx * kHeadDim);
            dst[l2] = a0;
            dst[l2 + 1] = a1;
            if (lane16 == 0) {
                partial_m[ml_idx] = rmax;
                partial_l[ml_idx] = rsum;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_mg_gqa_decode_splitk_partial(const uint16_t* __restrict__ q,
                                const uint16_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ v_cache,
                                float* __restrict__ partial_o,
                                float* __restrict__ partial_m,
                                float* __restrict__ partial_l,
                                const int64_t* __restrict__ positions,
                                int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                                float sm_scale, int is_fp16, int splits) {
    __shared__ mg_hip_attn::SmemTile16 smem;
    if (is_fp16) {
        gqa_decode_splitk_partial_impl<true>(
            q, k_cache, v_cache, partial_o, partial_m, partial_l, positions,
            q_heads, kv_heads, kv_slots, ring_window, sm_scale, splits, smem);
    } else {
        gqa_decode_splitk_partial_impl<false>(
            q, k_cache, v_cache, partial_o, partial_m, partial_l, positions,
            q_heads, kv_heads, kv_slots, ring_window, sm_scale, splits, smem);
    }
}

// Reduce split-KV partials into final gated BF16/FP16 output.
// Grid: (q_heads, 1, rows), Block: (128, 1, 1).
template <bool IS_FP16>
__device__ __forceinline__ void gqa_decode_splitk_reduce_impl(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out,
    const int64_t* __restrict__ positions,
    int q_heads, int64_t kv_slots, int splits) {
    #pragma clang fp contract(off)
    using namespace mg_hip_attn;
    const int q_head = static_cast<int>(blockIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.z);
    const int d = static_cast<int>(threadIdx.x);
    const int64_t out_base = (row * static_cast<int64_t>(q_heads) + q_head) * kHeadDim;
    const int64_t pos = positions[row];

    if (pos < 0 || kv_slots <= 0) {
        out[out_base + d] = 0;
        return;
    }

    const int64_t ms_base = (row * static_cast<int64_t>(q_heads) + q_head) * splits;
    const int64_t acc_base = ms_base * kHeadDim;

    float gmax = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float pl = partial_l[ms_base + s];
        if (pl > 0.0f) gmax = fmaxf(gmax, partial_m[ms_base + s]);
    }

    float gsum = 0.0f;
    float acc = 0.0f;
    if (gmax > -INFINITY) {
        for (int s = 0; s < splits; ++s) {
            const float pl = partial_l[ms_base + s];
            if (pl > 0.0f) {
                const float w = exp2f(partial_m[ms_base + s] - gmax);
                gsum += pl * w;
                acc += partial_o[acc_base + static_cast<int64_t>(s) * kHeadDim + d] * w;
            }
        }
    }

    const float inv = gsum > 0.0f ? (1.0f / gsum) : 0.0f;
    float val = acc * inv;
    if (gate) val *= tf_sigmoid(load16<IS_FP16>(gate, out_base + d));
    out[out_base + d] = store16<IS_FP16>(val);
}

extern "C" __global__ void __launch_bounds__(128)
tf_mg_gqa_decode_splitk_reduce(const float* __restrict__ partial_o,
                               const float* __restrict__ partial_m,
                               const float* __restrict__ partial_l,
                               const uint16_t* __restrict__ gate,
                               uint16_t* __restrict__ out,
                               const int64_t* __restrict__ positions,
                               int q_heads, int64_t kv_slots, int splits, int is_fp16) {
    if (is_fp16) {
        gqa_decode_splitk_reduce_impl<true>(
            partial_o, partial_m, partial_l, gate, out, positions, q_heads, kv_slots, splits);
    } else {
        gqa_decode_splitk_reduce_impl<false>(
            partial_o, partial_m, partial_l, gate, out, positions, q_heads, kv_slots, splits);
    }
}
