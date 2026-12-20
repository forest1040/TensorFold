// Muse Glimmer dense BF16/FP16 HIP (Wave32) pointwise, norm, QK-norm/rotary, and softcap kernels.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace mg_hip {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr float kSoftcapClamp = 15.0f;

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

__device__ __forceinline__ float load_f16_or_bf16(const uint16_t* p, int64_t idx, int is_fp16) {
    const uint16_t raw = p[idx];
    return is_fp16 ? fp16_to_f32(raw) : bf16_to_f32(raw);
}

__device__ __forceinline__ uint16_t store_f16_or_bf16(float v, int is_fp16) {
    return is_fp16 ? f32_to_fp16_rn(v) : f32_to_bf16_rn(v);
}

__device__ __forceinline__ float round_f16_or_bf16(float v, int is_fp16) {
    const uint16_t raw = store_f16_or_bf16(v, is_fp16);
    return is_fp16 ? fp16_to_f32(raw) : bf16_to_f32(raw);
}

__device__ __forceinline__ float norm_weight(const uint16_t* w, int idx, int centered, int is_fp16) {
    const float val = load_f16_or_bf16(w, static_cast<int64_t>(idx), is_fp16);
    return centered ? (1.0f + val) : val;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float block_sum_serial(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float acc = 0.0f;
        for (int w = 0; w < kWarps; ++w) acc += scratch[w];
        scratch[0] = acc;
    }
    __syncthreads();
    return scratch[0];
}

__device__ __forceinline__ float rms_scale(float ss, int hidden, float eps) {
    return rsqrtf(ss / static_cast<float>(hidden) + eps);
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

__device__ __forceinline__ float tf_silu(float x) {
    return x * tf_sigmoid(x);
}

}  // namespace mg_hip

// Gather embeddings and apply weightless RMSNorm (embed_norm) into FP32 residual rows.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_embed_lookup(const uint16_t* __restrict__ table, const uint32_t* __restrict__ ids,
                   float* __restrict__ out, int hidden, int vocab, float eps, int is_fp16) {
    #pragma clang fp contract(off)
    __shared__ float scratch[mg_hip::kWarps];
    const int64_t row = blockIdx.x;
    const int64_t dst_base = row * static_cast<int64_t>(hidden);
    const uint32_t tok = ids[row];
    if (tok >= static_cast<uint32_t>(vocab)) {
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) out[dst_base + d] = 0.0f;
        return;
    }
    const int64_t src_base = static_cast<int64_t>(tok) * static_cast<int64_t>(hidden);
    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = mg_hip::load_f16_or_bf16(table, src_base + d, is_fp16);
        ss += v * v;
    }
    ss = mg_hip::block_sum_serial(ss, scratch);
    const float inv = mg_hip::rms_scale(ss, hidden, eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = mg_hip::load_f16_or_bf16(table, src_base + d, is_fp16);
        out[dst_base + d] = mg_hip::round_f16_or_bf16(v * inv, is_fp16);
    }
}

// RMSNorm (centered 1+w for layer norms, plain w for final norm) into verbatim BF16/FP16 output.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_rmsnorm(const void* __restrict__ x, int x_is_f32, const uint16_t* __restrict__ w,
              uint16_t* __restrict__ out, int hidden, float eps, int centered, int is_fp16) {
    #pragma clang fp contract(off)
    __shared__ float scratch[mg_hip::kWarps];
    const int64_t row = blockIdx.x;
    const int64_t base = row * static_cast<int64_t>(hidden);
    const float* xf = static_cast<const float*>(x);
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = x_is_f32 ? xf[base + d] : mg_hip::load_f16_or_bf16(x16, base + d, is_fp16);
        ss += v * v;
    }
    ss = mg_hip::block_sum_serial(ss, scratch);
    const float inv = mg_hip::rms_scale(ss, hidden, eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = x_is_f32 ? xf[base + d] : mg_hip::load_f16_or_bf16(x16, base + d, is_fp16);
        const float scale = mg_hip::norm_weight(w, d, centered, is_fp16);
        const float normed = (v * inv) * scale;
        out[base + d] = mg_hip::store_f16_or_bf16(normed, is_fp16);
    }
}

// Post-sublayer centered RMSNorm added into FP32 residual, with optional next norm (centered or plain).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_post_norm_residual(float* __restrict__ residual, const uint16_t* __restrict__ sublayer,
                         const uint16_t* __restrict__ post_w, const uint16_t* __restrict__ next_w,
                         uint16_t* __restrict__ next_out, int hidden, float post_eps,
                         float next_eps, int next_centered, int is_fp16) {
    #pragma clang fp contract(off)
    __shared__ float scratch[mg_hip::kWarps];
    const int64_t row = blockIdx.x;
    const int64_t base = row * static_cast<int64_t>(hidden);
    float ss_sub = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float y = mg_hip::load_f16_or_bf16(sublayer, base + d, is_fp16);
        ss_sub += y * y;
    }
    ss_sub = mg_hip::block_sum_serial(ss_sub, scratch);
    const float inv_sub = mg_hip::rms_scale(ss_sub, hidden, post_eps);
    float ss_res = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float y = mg_hip::load_f16_or_bf16(sublayer, base + d, is_fp16);
        const float pw = mg_hip::norm_weight(post_w, d, 1, is_fp16);
        const float upd = residual[base + d] + (y * inv_sub) * pw;
        residual[base + d] = upd;
        ss_res += upd * upd;
    }
    if (!next_w || !next_out) return;
    ss_res = mg_hip::block_sum_serial(ss_res, scratch);
    const float inv_res = mg_hip::rms_scale(ss_res, hidden, next_eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float r = residual[base + d];
        const float nw = mg_hip::norm_weight(next_w, d, next_centered, is_fp16);
        next_out[base + d] = mg_hip::store_f16_or_bf16((r * inv_res) * nw, is_fp16);
    }
}

// Per-head weightless QK-norm (Q scaled by qk_scale), NeoX RoPE/NoPE, and verbatim KV cache write.
// Precomputes exact FP64 cos/sin once per block into LDS to avoid redundant trig across 34 heads.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_rope_neox_kv_write(uint16_t* __restrict__ q_io, const uint16_t* __restrict__ k_in,
                         const uint16_t* __restrict__ v_in, uint16_t* __restrict__ k_cache,
                         uint16_t* __restrict__ v_cache, const int64_t* __restrict__ positions,
                         int q_heads, int kv_heads, int head_dim, int64_t kv_slots,
                         int ring_window, double rope_theta, float qk_scale, float eps,
                         int is_fp16) {
    #pragma clang fp contract(off)
    const int64_t row = blockIdx.x;
    const int64_t pos = positions[row];
    if (pos < 0 || kv_slots <= 0) return;
    const int64_t slot = ring_window > 0 ? (pos % kv_slots) : pos;
    if (slot < 0 || slot >= kv_slots) return;
    const int half = head_dim >> 1;
    if (half > 256) return;
    const bool use_rope = rope_theta > 0.0;
    __shared__ float sm_cos[256];
    __shared__ float sm_sin[256];
    if (use_rope) {
        const double neg_log_theta = -log(rope_theta);
        for (int p = threadIdx.x; p < half; p += blockDim.x) {
            const double inv = exp(neg_log_theta * (2.0 * static_cast<double>(p) / static_cast<double>(head_dim)));
            const double ang = static_cast<double>(pos) * inv;
            double sd, cd;
            sincos(ang, &sd, &cd);
            sm_cos[p] = static_cast<float>(cd);
            sm_sin[p] = static_cast<float>(sd);
        }
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int64_t q_row_base = row * static_cast<int64_t>(q_heads) * static_cast<int64_t>(head_dim);
    for (int h = warp; h < q_heads; h += warps) {
        const int64_t off = q_row_base + static_cast<int64_t>(h) * head_dim;
        float ss = 0.0f;
        for (int p = lane; p < half; p += 32) {
            const float a0 = mg_hip::load_f16_or_bf16(q_io, off + p, is_fp16);
            const float a1 = mg_hip::load_f16_or_bf16(q_io, off + p + half, is_fp16);
            ss += a0 * a0;
            ss += a1 * a1;
        }
        ss = mg_hip::warp_sum(ss);
        const float q_mult = mg_hip::rms_scale(ss, head_dim, eps) * qk_scale;
        for (int p = lane; p < half; p += 32) {
            const float x0 = mg_hip::round_f16_or_bf16(
                mg_hip::load_f16_or_bf16(q_io, off + p, is_fp16) * q_mult, is_fp16);
            const float x1 = mg_hip::round_f16_or_bf16(
                mg_hip::load_f16_or_bf16(q_io, off + p + half, is_fp16) * q_mult, is_fp16);
            if (use_rope) {
                const float c = sm_cos[p];
                const float s = sm_sin[p];
                q_io[off + p] = mg_hip::store_f16_or_bf16(x0 * c - x1 * s, is_fp16);
                q_io[off + p + half] = mg_hip::store_f16_or_bf16(x0 * s + x1 * c, is_fp16);
            } else {
                q_io[off + p] = mg_hip::store_f16_or_bf16(x0, is_fp16);
                q_io[off + p + half] = mg_hip::store_f16_or_bf16(x1, is_fp16);
            }
        }
    }
    const int64_t kv_in_base = row * static_cast<int64_t>(kv_heads) * static_cast<int64_t>(head_dim);
    const int64_t kv_dst_base = slot * static_cast<int64_t>(kv_heads) * static_cast<int64_t>(head_dim);
    for (int h = warp; h < kv_heads; h += warps) {
        const int64_t src_off = kv_in_base + static_cast<int64_t>(h) * head_dim;
        const int64_t dst_off = kv_dst_base + static_cast<int64_t>(h) * head_dim;
        float ss = 0.0f;
        for (int p = lane; p < half; p += 32) {
            const float a0 = mg_hip::load_f16_or_bf16(k_in, src_off + p, is_fp16);
            const float a1 = mg_hip::load_f16_or_bf16(k_in, src_off + p + half, is_fp16);
            ss += a0 * a0;
            ss += a1 * a1;
        }
        ss = mg_hip::warp_sum(ss);
        const float k_mult = mg_hip::rms_scale(ss, head_dim, eps);
        for (int p = lane; p < half; p += 32) {
            const float k0 = mg_hip::round_f16_or_bf16(
                mg_hip::load_f16_or_bf16(k_in, src_off + p, is_fp16) * k_mult, is_fp16);
            const float k1 = mg_hip::round_f16_or_bf16(
                mg_hip::load_f16_or_bf16(k_in, src_off + p + half, is_fp16) * k_mult, is_fp16);
            if (use_rope) {
                const float c = sm_cos[p];
                const float s = sm_sin[p];
                k_cache[dst_off + p] = mg_hip::store_f16_or_bf16(k0 * c - k1 * s, is_fp16);
                k_cache[dst_off + p + half] = mg_hip::store_f16_or_bf16(k0 * s + k1 * c, is_fp16);
            } else {
                k_cache[dst_off + p] = mg_hip::store_f16_or_bf16(k0, is_fp16);
                k_cache[dst_off + p + half] = mg_hip::store_f16_or_bf16(k1, is_fp16);
            }
            v_cache[dst_off + p] = v_in[src_off + p];
            v_cache[dst_off + p + half] = v_in[src_off + p + half];
        }
    }
}

// Sigmoid attention output gating: out = round(attn * sigmoid(gate)).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_attn_gate_sigmoid(const uint16_t* __restrict__ attn, const uint16_t* __restrict__ gate,
                        uint16_t* __restrict__ out, int64_t count, int is_fp16) {
    #pragma clang fp contract(off)
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float a = mg_hip::load_f16_or_bf16(attn, i, is_fp16);
    const float g = mg_hip::load_f16_or_bf16(gate, i, is_fp16);
    out[i] = mg_hip::store_f16_or_bf16(a * mg_hip::tf_sigmoid(g), is_fp16);
}

// Dense SwiGLU activation: out = round(silu(gate) * up).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_swiglu(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
             uint16_t* __restrict__ out, int64_t count, int is_fp16) {
    #pragma clang fp contract(off)
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float g = mg_hip::load_f16_or_bf16(gate, i, is_fp16);
    const float u = mg_hip::load_f16_or_bf16(up, i, is_fp16);
    out[i] = mg_hip::store_f16_or_bf16(mg_hip::tf_silu(g) * u, is_fp16);
}

// Final logits post-op: scale by output_multiplier, then apply clamped tanh softcap [-15, 15].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_logit_softcap(float* __restrict__ logits, int64_t count, float output_multiplier, float softcap) {
    #pragma clang fp contract(off)
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float scaled = logits[i] * output_multiplier;
    if (softcap <= 0.0f) {
        logits[i] = scaled;
        return;
    }
    if (isnan(scaled)) {
        logits[i] = scaled;
        return;
    }
    float u = scaled / softcap;
    if (u > mg_hip::kSoftcapClamp) u = mg_hip::kSoftcapClamp;
    if (u < -mg_hip::kSoftcapClamp) u = -mg_hip::kSoftcapClamp;
    logits[i] = softcap * tanhf(u);
}

// Exact FP32 greedy argmax per row with first-max tie-break and non-finite (NaN/Inf) detection.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_argmax_f32(const float* __restrict__ logits, uint32_t* __restrict__ out_tokens,
                 uint32_t* __restrict__ out_nonfinite, int vocab) {
    #pragma clang fp contract(off)
    __shared__ float s_val[mg_hip::kWarps];
    __shared__ uint32_t s_idx[mg_hip::kWarps];
    __shared__ uint32_t s_nf[mg_hip::kWarps];
    const int64_t row = blockIdx.x;
    const int64_t base = row * static_cast<int64_t>(vocab);
    float best_val = -INFINITY;
    uint32_t best_idx = 0u;
    uint32_t has_nf = (vocab <= 0) ? 1u : 0u;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = logits[base + i];
        if (!isfinite(v)) {
            has_nf = 1u;
        } else if (v > best_val || (v == best_val && static_cast<uint32_t>(i) < best_idx)) {
            best_val = v;
            best_idx = static_cast<uint32_t>(i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_val, off, 32);
        const uint32_t oi = __shfl_xor(best_idx, off, 32);
        const uint32_t onf = __shfl_xor(has_nf, off, 32);
        has_nf |= onf;
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
        s_nf[warp] = has_nf;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_val[0];
        uint32_t bi = s_idx[0];
        uint32_t nf = s_nf[0];
        for (int w = 1; w < mg_hip::kWarps; ++w) {
            nf |= s_nf[w];
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        out_nonfinite[row] = nf;
        out_tokens[row] = nf ? 0u : bi;
    }
}
