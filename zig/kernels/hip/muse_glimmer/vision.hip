// Muse Glimmer 1.5 50L Vision Tower, Projector, and Multimodal Embedding Override HIP Kernels.
// Portable AMD HIP (gfx1151 wave32 & wave64 safe via width=32 shuffles), compiled with -O2 -fno-fast-math -ffp-contract=off.
// Exact integer BF16 shifts match zig/kernels/hip/muse_glimmer/ops.hip; target 0 B spills.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace mg_vis_hip {

constexpr int kNormThreads = 256;
constexpr int kNormWarps = kNormThreads / 32;  // 8 logical 32-lane sub-warps
constexpr int kPatchThreads = 128;
constexpr int kAttnThreads = 128;
constexpr int kAttnHeadDim = 96;
constexpr int kAttnTile = 16;

// Exact integer BF16 conversions matching ops.hip (RNE with quiet-NaN preservation).
__device__ __forceinline__ float bf16_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
        return static_cast<uint16_t>(u >> 16u);
    }
    const uint32_t bias = 0x00007FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16u);
}

// 32-lane sub-warp reduction (works identically on wave32 RDNA3/3.5/4 and wave64 CDNA3).
__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float mg_erf(float x) {
    // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7; matches vision.cu and mg_vision.metal.
    const float a = fabsf(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = 1.061405429f * t - 1.453152027f;
    poly = poly * t + 1.421413741f;
    poly = poly * t - 0.284496736f;
    poly = poly * t + 0.254829592f;
    poly *= t;
    const float e = 1.0f - poly * expf(-(a * a));
    return x < 0.0f ? -e : e;
}

__device__ __forceinline__ float mg_gelu_erf(float x) {
    return (0.5f * x) * (1.0f + mg_erf(x * 0.70710678118654752f));
}

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace mg_vis_hip

// 1. Patch projection (f32[N, K] @ bf16[D, K]^T) + bilinearly interpolated 2D pos embedding -> bf16[N, D].
// Grid: (ceilDiv(D, 4), N, 1), Block: (128, 1, 1) (4 logical 32-lane warps per block, 1 warp per output dim).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_patch_embed(
    const float* __restrict__ pixels,
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ pos_emb,
    uint16_t* __restrict__ out,
    uint32_t N,
    uint32_t K,
    uint32_t D,
    uint32_t gh,
    uint32_t gw,
    uint32_t pos_h,
    uint32_t pos_w,
    uint32_t use_ij) {
    #pragma clang fp contract(off)
    const uint32_t r = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 4u + warp;
    if (r >= N || d >= D) return;

    const float* xr = pixels + static_cast<uint64_t>(r) * K;
    const uint16_t* wr = W + static_cast<uint64_t>(d) * K;
    const bool aligned_vec = ((K & 3u) == 0u) &&
                             (((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(wr) & 7u) == 0u));
    float acc = 0.0f;
    if (aligned_vec) {
        const uint32_t k4 = K >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const uint2* wr4 = reinterpret_cast<const uint2*>(wr);
        for (uint32_t i = lane; i < k4; i += 32u) {
            const float4 xv = xr4[i];
            const uint2 wv = wr4[i];
            const float w0 = mg_vis_hip::bf16_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
            const float w1 = mg_vis_hip::bf16_to_f32(static_cast<uint16_t>(wv.x >> 16u));
            const float w2 = mg_vis_hip::bf16_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
            const float w3 = mg_vis_hip::bf16_to_f32(static_cast<uint16_t>(wv.y >> 16u));
            acc += xv.x * w0;
            acc += xv.y * w1;
            acc += xv.z * w2;
            acc += xv.w * w3;
        }
    } else {
        for (uint32_t i = lane; i < K; i += 32u) {
            acc += xr[i] * mg_vis_hip::bf16_to_f32(wr[i]);
        }
    }
    acc = mg_vis_hip::warp_sum32(acc);

    if (lane == 0u) {
        const uint32_t gh_eff = (use_ij != 0u) ? gh : gw;
        const uint32_t gw_eff = (use_ij != 0u) ? gw : gh;
        const uint32_t py = r / gw_eff;
        const uint32_t px = r % gw_eff;
        const float h_pos = (static_cast<float>(py) + 0.5f) *
                                (static_cast<float>(pos_h) / static_cast<float>(gh_eff)) -
                            0.5f;
        const float w_pos = (static_cast<float>(px) + 0.5f) *
                                (static_cast<float>(pos_w) / static_cast<float>(gw_eff)) -
                            0.5f;
        const int hf = static_cast<int>(floorf(h_pos));
        const int wf = static_cast<int>(floorf(w_pos));
        const int hc = hf + 1;
        const int wc = wf + 1;
        const float h_frac = h_pos - static_cast<float>(hf);
        const float w_frac = w_pos - static_cast<float>(wf);
        const float one_mh = 1.0f - h_frac;
        const float one_mw = 1.0f - w_frac;

        const int ph = static_cast<int>(pos_h);
        const int pw = static_cast<int>(pos_w);
        const bool hf_ok = (hf >= 0 && hf < ph);
        const bool hc_ok = (hc >= 0 && hc < ph);
        const bool wf_ok = (wf >= 0 && wf < pw);
        const bool wc_ok = (wc >= 0 && wc < pw);

        const uint32_t hf_c = static_cast<uint32_t>(mg_vis_hip::clamp_i(hf, 0, ph - 1));
        const uint32_t hc_c = static_cast<uint32_t>(mg_vis_hip::clamp_i(hc, 0, ph - 1));
        const uint32_t wf_c = static_cast<uint32_t>(mg_vis_hip::clamp_i(wf, 0, pw - 1));
        const uint32_t wc_c = static_cast<uint32_t>(mg_vis_hip::clamp_i(wc, 0, pw - 1));

        const float w00 = (hf_ok && wf_ok) ? (one_mh * one_mw) : 0.0f;
        const float w01 = (hf_ok && wc_ok) ? (one_mh * w_frac) : 0.0f;
        const float w10 = (hc_ok && wf_ok) ? (h_frac * one_mw) : 0.0f;
        const float w11 = (hc_ok && wc_ok) ? (h_frac * w_frac) : 0.0f;

        const uint64_t i00 = static_cast<uint64_t>(hf_c * pos_w + wf_c) * D + d;
        const uint64_t i01 = static_cast<uint64_t>(hf_c * pos_w + wc_c) * D + d;
        const uint64_t i10 = static_cast<uint64_t>(hc_c * pos_w + wf_c) * D + d;
        const uint64_t i11 = static_cast<uint64_t>(hc_c * pos_w + wc_c) * D + d;

        float pval = w00 * mg_vis_hip::bf16_to_f32(pos_emb[i00]);
        pval += w01 * mg_vis_hip::bf16_to_f32(pos_emb[i01]);
        pval += w10 * mg_vis_hip::bf16_to_f32(pos_emb[i10]);
        pval += w11 * mg_vis_hip::bf16_to_f32(pos_emb[i11]);
        out[static_cast<uint64_t>(r) * D + d] = mg_vis_hip::f32_to_bf16(acc + pval);
    }
}

// 2. Standard FP32 LayerNorm: y = ((x - mean) * rsqrt(var + eps)) * w + b.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_layer_norm(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y,
    uint32_t rows,
    uint32_t D,
    float eps) {
    #pragma clang fp contract(off)
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t* xr = X + static_cast<uint64_t>(r) * D;
    uint16_t* yr = Y + static_cast<uint64_t>(r) * D;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ float sm[mg_vis_hip::kNormWarps + 2];

    float sum = 0.0f;
    for (uint32_t d = tid; d < D; d += mg_vis_hip::kNormThreads) {
        sum += mg_vis_hip::bf16_to_f32(xr[d]);
    }
    sum = mg_vis_hip::warp_sum32(sum);
    if (lane == 0u) sm[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < mg_vis_hip::kNormWarps) ? sm[lane] : 0.0f;
        v = mg_vis_hip::warp_sum32(v);
        if (lane == 0u) sm[mg_vis_hip::kNormWarps] = v / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = sm[mg_vis_hip::kNormWarps];

    float vsum = 0.0f;
    for (uint32_t d = tid; d < D; d += mg_vis_hip::kNormThreads) {
        const float diff = mg_vis_hip::bf16_to_f32(xr[d]) - mean;
        vsum += diff * diff;
    }
    vsum = mg_vis_hip::warp_sum32(vsum);
    if (lane == 0u) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < mg_vis_hip::kNormWarps) ? sm[lane] : 0.0f;
        v = mg_vis_hip::warp_sum32(v);
        if (lane == 0u) {
            sm[mg_vis_hip::kNormWarps + 1] = rsqrtf(v / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    const float inv = sm[mg_vis_hip::kNormWarps + 1];

    for (uint32_t d = tid; d < D; d += mg_vis_hip::kNormThreads) {
        const float n = (mg_vis_hip::bf16_to_f32(xr[d]) - mean) * inv;
        const float scaled = n * mg_vis_hip::bf16_to_f32(W[d]) + mg_vis_hip::bf16_to_f32(B[d]);
        yr[d] = mg_vis_hip::f32_to_bf16(scaled);
    }
}

// 3. Weightless FP32 RMSNorm (perception_emb_norm): y = x * rsqrt(mean(x^2) + eps).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rms_norm_weightless(
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ Y,
    uint32_t rows,
    uint32_t D,
    float eps) {
    #pragma clang fp contract(off)
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t* xr = X + static_cast<uint64_t>(r) * D;
    uint16_t* yr = Y + static_cast<uint64_t>(r) * D;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ float sm[mg_vis_hip::kNormWarps];

    float ssq = 0.0f;
    for (uint32_t d = tid; d < D; d += mg_vis_hip::kNormThreads) {
        const float v = mg_vis_hip::bf16_to_f32(xr[d]);
        ssq += v * v;
    }
    ssq = mg_vis_hip::warp_sum32(ssq);
    if (lane == 0u) sm[warp] = ssq;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < mg_vis_hip::kNormWarps) ? sm[lane] : 0.0f;
        v = mg_vis_hip::warp_sum32(v);
        if (lane == 0u) {
            sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    const float inv = sm[0];

    for (uint32_t d = tid; d < D; d += mg_vis_hip::kNormThreads) {
        yr[d] = mg_vis_hip::f32_to_bf16(mg_vis_hip::bf16_to_f32(xr[d]) * inv);
    }
}

// 4. In-place y[r, d] += b[d]. Grid: (ceilDiv(D, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_add_bias(
    uint16_t* __restrict__ Y,
    const uint16_t* __restrict__ B,
    uint32_t rows,
    uint32_t D) {
    #pragma clang fp contract(off)
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const uint64_t i = static_cast<uint64_t>(r) * D + d;
    Y[i] = mg_vis_hip::f32_to_bf16(mg_vis_hip::bf16_to_f32(Y[i]) + mg_vis_hip::bf16_to_f32(B[d]));
}

// 5. In-place y[r, d] = gelu_erf(y[r, d] + b[d]). Grid: (ceilDiv(D, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_gelu(
    uint16_t* __restrict__ Y,
    const uint16_t* __restrict__ B,
    uint32_t rows,
    uint32_t D) {
    #pragma clang fp contract(off)
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const uint64_t i = static_cast<uint64_t>(r) * D + d;
    const float v = mg_vis_hip::bf16_to_f32(Y[i]) + mg_vis_hip::bf16_to_f32(B[d]);
    Y[i] = mg_vis_hip::f32_to_bf16(mg_vis_hip::mg_gelu_erf(v));
}

// 6. In-place y[r, d] = gelu_erf(y[r, d]) (no bias, for vision_adapter).
// Grid: (ceilDiv(D, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gelu(
    uint16_t* __restrict__ Y,
    uint32_t rows,
    uint32_t D) {
    #pragma clang fp contract(off)
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const uint64_t i = static_cast<uint64_t>(r) * D + d;
    Y[i] = mg_vis_hip::f32_to_bf16(mg_vis_hip::mg_gelu_erf(mg_vis_hip::bf16_to_f32(Y[i])));
}

// 7. Residual update: res[r, d] = res[r, d] + upd[r, d] + b[d].
// Grid: (ceilDiv(D, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_res_add(
    uint16_t* __restrict__ res,
    const uint16_t* __restrict__ upd,
    const uint16_t* __restrict__ B,
    uint32_t rows,
    uint32_t D) {
    #pragma clang fp contract(off)
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const uint64_t i = static_cast<uint64_t>(r) * D + d;
    const float sum = (mg_vis_hip::bf16_to_f32(res[i]) + mg_vis_hip::bf16_to_f32(upd[i])) +
                      mg_vis_hip::bf16_to_f32(B[d]);
    res[i] = mg_vis_hip::f32_to_bf16(sum);
}

// 8. Row permutation: out[r, d] = in[perm[r], d] (D multiple of 4).
// Grid: (ceilDiv(D / 4, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_permute(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    const uint32_t* __restrict__ perm,
    uint32_t rows,
    uint32_t D) {
    const uint32_t d4_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t d4 = D >> 2;
    if (d4_idx >= d4 || r >= rows) return;
    const uint32_t sr = perm[r];
    const uint2* s2 = reinterpret_cast<const uint2*>(src + static_cast<uint64_t>(sr) * D);
    uint2* o2 = reinterpret_cast<uint2*>(dst + static_cast<uint64_t>(r) * D);
    o2[d4_idx] = s2[d4_idx];
}

// 9. In-place NeoX half-split 2D RoPE on Q and K ([rows, n_heads, head_dim]).
// Grid: (ceilDiv(n_heads * half_dim, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rope2d(
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    uint32_t rows,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t half_dim) {
    #pragma clang fp contract(off)
    const uint32_t hd_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t total = n_heads * half_dim;
    if (hd_idx >= total || r >= rows) return;
    const uint32_t h = hd_idx / half_dim;
    const uint32_t d = hd_idx % half_dim;
    const uint64_t row_base = static_cast<uint64_t>(r) * (n_heads * head_dim) +
                              static_cast<uint64_t>(h) * head_dim;
    const uint64_t cs_idx = static_cast<uint64_t>(r) * half_dim + d;
    const float c = cos_tbl[cs_idx];
    const float s = sin_tbl[cs_idx];

    const float q0 = mg_vis_hip::bf16_to_f32(Q[row_base + d]);
    const float q1 = mg_vis_hip::bf16_to_f32(Q[row_base + d + half_dim]);
    Q[row_base + d] = mg_vis_hip::f32_to_bf16(q0 * c - q1 * s);
    Q[row_base + d + half_dim] = mg_vis_hip::f32_to_bf16(q1 * c + q0 * s);

    const float k0 = mg_vis_hip::bf16_to_f32(K[row_base + d]);
    const float k1 = mg_vis_hip::bf16_to_f32(K[row_base + d + half_dim]);
    K[row_base + d] = mg_vis_hip::f32_to_bf16(k0 * c - k1 * s);
    K[row_base + d + half_dim] = mg_vis_hip::f32_to_bf16(k1 * c + k0 * s);
}

// 10. Bidirectional tiled FlashAttention for ViT (head_dim = 96 fixed, 16 heads, 4 logical 32-lane warps/block).
// LDS: 2 * 16 * 97 * 2 B = 6,208 B (padded to avoid bank conflicts).
// Grid: (n_heads, ceilDiv(rows, 4), 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_attn(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t* __restrict__ O,
    const uint2* __restrict__ seg_bounds,
    uint32_t rows,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t full_attn,
    float sm_scale) {
    #pragma clang fp contract(off)
    (void)head_dim;  // fixed 96 (3 * 32)
    const uint32_t h = blockIdx.x;
    const uint32_t row0 = blockIdx.y * 4u;
    if (h >= n_heads || row0 >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = row0 + warp;
    const bool valid = (r < rows);
    const uint32_t H = n_heads * mg_vis_hip::kAttnHeadDim;
    const uint32_t h_off = h * mg_vis_hip::kAttnHeadDim;

    uint32_t my_start = 0u;
    uint32_t my_end = rows;
    if (full_attn == 0u && valid) {
        const uint2 sb = seg_bounds[r];
        my_start = sb.x;
        my_end = sb.y;
    }

    // Union of KV range across the 4 query rows so cooperative K/V loads cover all 4 warps.
    uint32_t k_start = 0u;
    uint32_t k_end = rows;
    if (full_attn == 0u) {
        k_start = rows;
        k_end = 0u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (row0 + q < rows) {
                const uint2 sb = seg_bounds[row0 + q];
                k_start = sb.x < k_start ? sb.x : k_start;
                k_end = sb.y > k_end ? sb.y : k_end;
            }
        }
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (valid) {
        const uint16_t* qp = Q + static_cast<uint64_t>(r) * H + h_off;
        q0 = mg_vis_hip::bf16_to_f32(qp[lane]) * sm_scale;
        q1 = mg_vis_hip::bf16_to_f32(qp[lane + 32u]) * sm_scale;
        q2 = mg_vis_hip::bf16_to_f32(qp[lane + 64u]) * sm_scale;
    }

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    __shared__ uint16_t tk[mg_vis_hip::kAttnTile][mg_vis_hip::kAttnHeadDim + 1];
    __shared__ uint16_t tv[mg_vis_hip::kAttnTile][mg_vis_hip::kAttnHeadDim + 1];

    for (uint32_t kb = k_start; kb < k_end; kb += mg_vis_hip::kAttnTile) {
        const uint32_t rem = k_end - kb;
        const uint32_t tile_len = rem < mg_vis_hip::kAttnTile ? rem : mg_vis_hip::kAttnTile;
        const uint32_t total_elems = tile_len * mg_vis_hip::kAttnHeadDim;
        for (uint32_t idx = tid; idx < total_elems; idx += mg_vis_hip::kAttnThreads) {
            const uint32_t kk = idx / mg_vis_hip::kAttnHeadDim;
            const uint32_t dd = idx % mg_vis_hip::kAttnHeadDim;
            const uint64_t off = static_cast<uint64_t>(kb + kk) * H + h_off + dd;
            tk[kk][dd] = K[off];
            tv[kk][dd] = V[off];
        }
        __syncthreads();

        if (valid) {
            for (uint32_t kk = 0u; kk < tile_len; ++kk) {
                const uint32_t k_idx = kb + kk;
                if (k_idx < my_start || k_idx >= my_end) continue;
                float partial = q0 * mg_vis_hip::bf16_to_f32(tk[kk][lane]);
                partial += q1 * mg_vis_hip::bf16_to_f32(tk[kk][lane + 32u]);
                partial += q2 * mg_vis_hip::bf16_to_f32(tk[kk][lane + 64u]);
                const float score = mg_vis_hip::warp_sum32(partial);
                const float m_new = score > m ? score : m;
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float p = expf(score - m_new);
                l = l * alpha + p;
                a0 = a0 * alpha + p * mg_vis_hip::bf16_to_f32(tv[kk][lane]);
                a1 = a1 * alpha + p * mg_vis_hip::bf16_to_f32(tv[kk][lane + 32u]);
                a2 = a2 * alpha + p * mg_vis_hip::bf16_to_f32(tv[kk][lane + 64u]);
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        uint16_t* op = O + static_cast<uint64_t>(r) * H + h_off;
        op[lane] = mg_vis_hip::f32_to_bf16(a0 * inv_l);
        op[lane + 32u] = mg_vis_hip::f32_to_bf16(a1 * inv_l);
        op[lane + 64u] = mg_vis_hip::f32_to_bf16(a2 * inv_l);
    }
}

// 11. Video spatial 2x2 average pooling in FP32: [gh * gw, D] -> [(gh/2) * (gw/2), D].
// Grid: (ceilDiv(D, 32), ceilDiv((gh/2)*(gw/2), 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_video_pool(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t gh,
    uint32_t gw,
    uint32_t D) {
    #pragma clang fp contract(off)
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t out_r = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t oh = gh >> 1;
    const uint32_t ow = gw >> 1;
    const uint32_t n_out = oh * ow;
    if (d >= D || out_r >= n_out) return;
    const uint32_t ry = out_r / ow;
    const uint32_t rx = out_r % ow;
    const uint64_t r00 = static_cast<uint64_t>((ry * 2u) * gw + (rx * 2u)) * D + d;
    const uint64_t r01 = static_cast<uint64_t>((ry * 2u) * gw + (rx * 2u + 1u)) * D + d;
    const uint64_t r10 = static_cast<uint64_t>((ry * 2u + 1u) * gw + (rx * 2u)) * D + d;
    const uint64_t r11 = static_cast<uint64_t>((ry * 2u + 1u) * gw + (rx * 2u + 1u)) * D + d;
    float sum = mg_vis_hip::bf16_to_f32(src[r00]) + mg_vis_hip::bf16_to_f32(src[r01]);
    sum += mg_vis_hip::bf16_to_f32(src[r10]);
    sum += mg_vis_hip::bf16_to_f32(src[r11]);
    dst[static_cast<uint64_t>(out_r) * D + d] = mg_vis_hip::f32_to_bf16(0.25f * sum);
}

// 12. 2x2 channel-major pixel shuffle: [gh * gw, D] -> [(gh/2) * (gw/2), D * 4].
// Grid: (ceilDiv(D, 32), ceilDiv((gh/2)*(gw/2), 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_pixel_shuffle(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t gh,
    uint32_t gw,
    uint32_t D) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t out_r = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t oh = gh >> 1;
    const uint32_t ow = gw >> 1;
    const uint32_t n_out = oh * ow;
    if (c >= D || out_r >= n_out) return;
    const uint32_t ty = out_r / ow;
    const uint32_t tx = out_r % ow;
    const uint16_t v0 = src[static_cast<uint64_t>((ty * 2u) * gw + (tx * 2u)) * D + c];
    const uint16_t v1 = src[static_cast<uint64_t>((ty * 2u) * gw + (tx * 2u + 1u)) * D + c];
    const uint16_t v2 = src[static_cast<uint64_t>((ty * 2u + 1u) * gw + (tx * 2u)) * D + c];
    const uint16_t v3 = src[static_cast<uint64_t>((ty * 2u + 1u) * gw + (tx * 2u + 1u)) * D + c];
    uint16_t* op = dst + static_cast<uint64_t>(out_r) * (D * 4u) + static_cast<uint64_t>(c) * 4u;
    op[0] = v0;
    op[1] = v1;
    op[2] = v2;
    op[3] = v3;
}

// 13. Scatter-inject `count` visual embedding rows (BF16) into FP32 text residual (`sc.residual`).
// Grid: (ceilDiv(D, 32), ceilDiv(count, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_embed_override(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    uint32_t count,
    uint32_t D,
    uint32_t src_row,
    uint32_t dst_row) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= count) return;
    const uint64_t si = static_cast<uint64_t>(src_row + r) * D + d;
    const uint64_t di = static_cast<uint64_t>(dst_row + r) * D + d;
    dst[di] = mg_vis_hip::bf16_to_f32(src[si]);
}
