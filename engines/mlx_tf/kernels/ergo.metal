// Amazon-FMR/Ergo (ErgoForCausalLM) Native Apple Silicon Metal 3.1+ Kernels.
//
// Matches ERGO_TENSORFOLD_SPEC.md & vLLM#71117 1:1:
//   - FP32 residual stream from tok_embeddings through all 64 layers
//   - rms_norm_eps = 1e-12 across every RMSNorm
//   - Gated spherical residual with numerically stable large-scale branch (s < 1 vs s >= 1)
//   - Per-head QK RMSNorm (BF16-rounded) + interleaved-pair (2i, 2i+1) FP32 RoPE (theta=1e6)
//     for local layers ((l+1)%4 != 0, window=512) and NoPE for global layers ((l+1)%4 == 0)
//   - FP32 sigmoid + router_bias top-8 router with routed_scaling_factor = 2*sqrt(2)
//   - Exact bf16(relu(f32(x))^2) activation for Layer 0 dense FFN and shared experts
//   - Per-expert output RMSNorm (eps=1e-12, BF16-rounded) BEFORE FP32-accumulated top-8 sum
#include <metal_stdlib>
using namespace metal;

#define ERGO_UNROLL _Pragma("clang loop unroll(full)")

// Numerically stable spherical residual gate coefficients:
//   alpha = sigmoid(s)
//   beta  = sqrt(1 - alpha^2)                for s < 1
//         = alpha * sqrt(2*exp(-s) + exp(-2s)) for s >= 1
inline float2 ergo_spherical_coefs(float s) {
    float sig = (s >= 0.0f) ? (1.0f / (1.0f + exp(-s)))
                            : (exp(s) / (1.0f + exp(s)));
    float res_coef;
    if (s < 1.0f) {
        res_coef = sqrt(max(1.0f - sig * sig, 0.0f));
    } else {
        float es = exp(-s);
        res_coef = sig * sqrt(fma(2.0f, es, es * es));
    }
    return float2(sig, res_coef);
}

inline float ergo_tg_sum_256(float partial, threadgroup float* sg_buf, ushort sg, ushort lane) {
    float s = simd_sum(partial);
    // Barrier before writing sg_buf prevents a WAR hazard when ergo_tg_sum_256 is called
    // multiple times consecutively on the same sg_buf (e.g. ergo_residual_norm_f32_bf16).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = (lane < 8u) ? sg_buf[lane] : 0.0f;
    return simd_sum(v);
}

// ============================================================================
// 1. Token Embedding Lookup (F32/BF16/F16) -> FP32 Residual + Layer-0 RMSNorm -> BF16
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoEmbedParams {
    uint  rows;
    uint  hidden;
    uint  embed_dtype; // 0 = bf16, 1 = f16, 2 = f32
    float eps;         // 1e-12
};

inline float ergo_load_embed(const device uchar* base, ulong idx, uint dtype) {
    if (dtype == 2u) return ((const device float*)base)[idx];
    if (dtype == 1u) return float(((const device half*)base)[idx]);
    return float(((const device bfloat*)base)[idx]);
}

kernel void ergo_embed_norm_f32_bf16(
    const device uint* tokens      [[buffer(0)]],
    const device uchar* embed_w    [[buffer(1)]],
    const device float* norm0_w    [[buffer(2)]],
    device float* residual_out     [[buffer(3)]],
    device bfloat* h_out           [[buffer(4)]],
    constant ErgoEmbedParams& p    [[buffer(5)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint tok = tokens[row];
    uint H = p.hidden;
    ulong tok_base = ulong(tok) * H;
    device float* r_dst = residual_out + ulong(row) * H;
    device bfloat* h_dst = h_out + ulong(row) * H;

    float sq = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float v = ergo_load_embed(embed_w, tok_base + c, p.embed_dtype);
        r_dst[c] = v;
        sq = fma(v, v, sq);
    }
    threadgroup float sg_buf[8];
    float total_sq = ergo_tg_sum_256(sq, sg_buf, sg, lane);
    float inv_rms = rsqrt(total_sq / float(H) + p.eps);

    for (uint c = uint(tid); c < H; c += 256u) {
        h_dst[c] = bfloat(r_dst[c] * inv_rms * norm0_w[c]);
    }
}

// ============================================================================
// 2. Exact Fused Sublayer Boundary: ergo_residual_norm_f32_bf16
//    1. Optional shared expert RMSNorm (eps=1e-12, BF16) + BF16 add to branch
//    2. post_norm (FP32 RMSNorm, eps=1e-12)
//    3. Gated spherical residual -> FP32 residual_out (in-place)
//    4. Optional next_norm (FP32 RMSNorm, eps=1e-12) -> BF16 next_input
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoResidualNormParams {
    uint  rows;
    uint  hidden;
    uint  has_shared;    // 1 on MoE FFN boundary, 0 on Attention / L0 dense boundary
    uint  has_next_norm; // 1 to write bf16 next_input
    float eps;           // 1e-12
    uint  pad0;
};

kernel void ergo_residual_norm_f32_bf16(
    const device bfloat* branch       [[buffer(0)]],
    const device bfloat* shared       [[buffer(1)]],
    const device float* shared_scale  [[buffer(2)]],
    const device float* post_w        [[buffer(3)]],
    const device float* res_scale     [[buffer(4)]],
    const device float* next_w        [[buffer(5)]],
    device float* residual            [[buffer(6)]],
    device bfloat* next_input         [[buffer(7)]],
    constant ErgoResidualNormParams& p [[buffer(8)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort tid                        [[thread_index_in_threadgroup]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;
    ulong row_off = ulong(row) * H;

    const device bfloat* br = branch + row_off;
    const device bfloat* sh = shared + row_off;
    device float* res = residual + row_off;
    device bfloat* nxt = next_input + row_off;

    threadgroup float sg_buf[8];

    if ((H & 3u) == 0u && H <= 8192u) {
        const uint h4 = H >> 2;
        const device vec<bfloat, 4>* br4 = (const device vec<bfloat, 4>*)br;
        const device vec<bfloat, 4>* sh4 = (const device vec<bfloat, 4>*)sh;
        const device float4* shsc4 = (const device float4*)shared_scale;
        const device float4* post4 = (const device float4*)post_w;
        const device float4* rsc4  = (const device float4*)res_scale;
        const device float4* nxt4  = (const device float4*)next_w;
        device float4* res4 = (device float4*)res;
        device vec<bfloat, 4>* out4 = (device vec<bfloat, 4>*)nxt;

        // Cache combined BF16 branch in TGEM (16 KiB <= 32 KiB) so Step 3 never re-reads br/sh/shared_scale!
        threadgroup vec<bfloat, 4> sm_b[2048];

        float inv_s = 0.0f;
        if (p.has_shared != 0u) {
            float4 sq_s4 = float4(0.0f);
            for (uint i = uint(tid); i < h4; i += 256u) {
                float4 sv = float4(sh4[i]);
                sq_s4 = fma(sv, sv, sq_s4);
            }
            float tot_s = ergo_tg_sum_256((sq_s4.x + sq_s4.y) + (sq_s4.z + sq_s4.w), sg_buf, sg, lane);
            inv_s = rsqrt(tot_s / float(H) + p.eps);
        }

        float4 sq_b4 = float4(0.0f);
        if (p.has_shared != 0u) {
            for (uint i = uint(tid); i < h4; i += 256u) {
                float4 bv = float4(br4[i]);
                vec<bfloat, 4> sn = vec<bfloat, 4>(float4(sh4[i]) * inv_s * shsc4[i]);
                vec<bfloat, 4> bc = vec<bfloat, 4>(bv + float4(sn));
                sm_b[i] = bc;
                float4 bcf = float4(bc);
                sq_b4 = fma(bcf, bcf, sq_b4);
            }
        } else {
            for (uint i = uint(tid); i < h4; i += 256u) {
                vec<bfloat, 4> bc = br4[i];
                sm_b[i] = bc;
                float4 bcf = float4(bc);
                sq_b4 = fma(bcf, bcf, sq_b4);
            }
        }
        float tot_b = ergo_tg_sum_256((sq_b4.x + sq_b4.y) + (sq_b4.z + sq_b4.w), sg_buf, sg, lane);
        float inv_b = rsqrt(tot_b / float(H) + p.eps);

        float4 sq_r4 = float4(0.0f);
        for (uint i = uint(tid); i < h4; i += 256u) {
            float4 bn = float4(sm_b[i]) * inv_b * post4[i];
            float4 rs = rsc4[i];
            float4 rv = res4[i];
            float2 c0 = ergo_spherical_coefs(rs.x);
            float2 c1 = ergo_spherical_coefs(rs.y);
            float2 c2 = ergo_spherical_coefs(rs.z);
            float2 c3 = ergo_spherical_coefs(rs.w);
            float4 rn = float4(
                fma(c0.x, bn.x, c0.y * rv.x),
                fma(c1.x, bn.y, c1.y * rv.y),
                fma(c2.x, bn.z, c2.y * rv.z),
                fma(c3.x, bn.w, c3.y * rv.w)
            );
            res4[i] = rn;
            sq_r4 = fma(rn, rn, sq_r4);
        }

        if (p.has_next_norm != 0u) {
            float tot_r = ergo_tg_sum_256((sq_r4.x + sq_r4.y) + (sq_r4.z + sq_r4.w), sg_buf, sg, lane);
            float inv_r = rsqrt(tot_r / float(H) + p.eps);
            for (uint i = uint(tid); i < h4; i += 256u) {
                out4[i] = vec<bfloat, 4>(res4[i] * inv_r * nxt4[i]);
            }
        }
        return;
    }

    // Step 1: Optional shared expert RMSNorm -> BF16 round -> BF16 add with branch
    float inv_s = 0.0f;
    if (p.has_shared != 0u) {
        float sq_s = 0.0f;
        for (uint c = uint(tid); c < H; c += 256u) {
            float sv = float(sh[c]);
            sq_s = fma(sv, sv, sq_s);
        }
        float tot_s = ergo_tg_sum_256(sq_s, sg_buf, sg, lane);
        inv_s = rsqrt(tot_s / float(H) + p.eps);
    }

    // Step 2: Sum of squares for post_norm on (combined) BF16 branch
    float sq_b = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float b_val = float(br[c]);
        if (p.has_shared != 0u) {
            bfloat s_norm = bfloat(float(sh[c]) * inv_s * shared_scale[c]);
            bfloat b_comb = bfloat(b_val + float(s_norm));
            b_val = float(b_comb);
        }
        sq_b = fma(b_val, b_val, sq_b);
    }
    float tot_b = ergo_tg_sum_256(sq_b, sg_buf, sg, lane);
    float inv_b = rsqrt(tot_b / float(H) + p.eps);

    // Step 3: post_norm -> gated spherical residual -> FP32 residual_out + sq for next_norm
    float sq_r = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float b_val = float(br[c]);
        if (p.has_shared != 0u) {
            bfloat s_norm = bfloat(float(sh[c]) * inv_s * shared_scale[c]);
            bfloat b_comb = bfloat(b_val + float(s_norm));
            b_val = float(b_comb);
        }
        float b_norm = b_val * inv_b * post_w[c];
        float2 coefs = ergo_spherical_coefs(res_scale[c]);
        float r_new = fma(coefs.x, b_norm, coefs.y * res[c]);
        res[c] = r_new;
        sq_r = fma(r_new, r_new, sq_r);
    }

    // Step 4: Optional next_norm -> BF16 next_input
    if (p.has_next_norm != 0u) {
        float tot_r = ergo_tg_sum_256(sq_r, sg_buf, sg, lane);
        float inv_r = rsqrt(tot_r / float(H) + p.eps);
        for (uint c = uint(tid); c < H; c += 256u) {
            nxt[c] = bfloat(res[c] * inv_r * next_w[c]);
        }
    }
}

// ============================================================================
// 3. Per-Head QK RMSNorm (eps=1e-12, BF16-rounded) + Interleaved-Pair (2i, 2i+1)
//    FP32 RoPE (theta=1e6) for local layers, or NoPE for global layers.
//    Supports ring-buffer KV slots (pos % 512) for local layers and linear slots for global!
//    Grid: threadgroups(num_heads + num_kv_heads, rows, 1) of 32 threads (1 simdgroup/head).
// ============================================================================
struct ErgoQkRopeParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  head_dim;
    uint  qkv_stride;
    uint  use_rope;      // 1 for local layers ((l+1)%4 != 0), 0 for global NoPE layers
    uint  ring_size;     // 512 for local sliding-window ring buffer, 0 for linear global cache
    float eps;           // 1e-12
    float qk_scale;      // global layers: bf16(sqrt(global_attention_scale)), Q and K each times it in bf16; 0: none
};

kernel void ergo_qk_norm_interleaved_rope(
    const device bfloat* qkv_buf   [[buffer(0)]],
    const device float* q_norm     [[buffer(1)]],
    const device float* k_norm     [[buffer(2)]],
    const device float2* rope_cs   [[buffer(3)]], // per row and pair: fp64 cos, sin rounded to fp32 (:113-118)
    const device uint* positions   [[buffer(4)]],
    const device uint* kv_slots    [[buffer(5)]],
    device bfloat* q_out           [[buffer(6)]],
    device bfloat* k_cache         [[buffer(7)]],
    device bfloat* v_cache         [[buffer(8)]],
    constant ErgoQkRopeParams& p   [[buffer(9)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    uint hd = p.head_dim;
    uint half_hd = hd >> 1;
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * hd;
        device bfloat* dst = q_out + (ulong(row) * p.num_heads + idx) * hd;

        if (hd == 128u) {
            const device vec<bfloat, 2>* src2 = (const device vec<bfloat, 2>*)src;
            const device float2* qn2 = (const device float2*)q_norm;
            device vec<bfloat, 2>* dst2 = (device vec<bfloat, 2>*)dst;
            float2 s0 = float2(src2[lane]);
            float2 s1 = float2(src2[lane + 32u]);
            float sq = fma(s0.x, s0.x, fma(s0.y, s0.y, fma(s1.x, s1.x, s1.y * s1.y)));
            float inv = rsqrt(simd_sum(sq) / 128.0f + p.eps);

            float2 n0 = qn2[lane];
            float2 n1 = qn2[lane + 32u];
            float a0 = float(bfloat(s0.x * inv * n0.x)), b0 = float(bfloat(s0.y * inv * n0.y));
            float a1 = float(bfloat(s1.x * inv * n1.x)), b1 = float(bfloat(s1.y * inv * n1.y));
            if (p.use_rope != 0u) {
                float2 cs0 = rope_cs[ulong(row) * 64u + uint(lane)];
                float2 cs1 = rope_cs[ulong(row) * 64u + uint(lane) + 32u];
                float p0 = a0 * cs0.x, p1 = b0 * cs0.y, p2 = b0 * cs0.x, p3 = a0 * cs0.y;
                float q0 = a1 * cs1.x, q1 = b1 * cs1.y, q2 = b1 * cs1.x, q3 = a1 * cs1.y;
                a0 = p0 - p1; b0 = p2 + p3;
                a1 = q0 - q1; b1 = q2 + q3;
            }
            if (p.qk_scale != 0.0f) {
                dst2[lane]       = vec<bfloat, 2>(bfloat(float(bfloat(a0)) * p.qk_scale), bfloat(float(bfloat(b0)) * p.qk_scale));
                dst2[lane + 32u] = vec<bfloat, 2>(bfloat(float(bfloat(a1)) * p.qk_scale), bfloat(float(bfloat(b1)) * p.qk_scale));
            } else {
                dst2[lane]       = vec<bfloat, 2>(bfloat(a0), bfloat(b0));
                dst2[lane + 32u] = vec<bfloat, 2>(bfloat(a1), bfloat(b1));
            }
            return;
        }

        float sq = 0.0f;
        for (uint i = uint(lane); i < half_hd; i += 32u) {
            float a = float(src[2u * i]);
            float b = float(src[2u * i + 1u]);
            sq = fma(a, a, fma(b, b, sq));
        }
        float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);

        for (uint i = uint(lane); i < half_hd; i += 32u) {
            // BF16-rounded QK RMSNorm before optional interleaved FP32 RoPE
            float a = float(bfloat(float(src[2u * i])      * inv * q_norm[2u * i]));
            float b = float(bfloat(float(src[2u * i + 1u]) * inv * q_norm[2u * i + 1u]));
            if (p.use_rope != 0u) {
                float2 cs = rope_cs[ulong(row) * half_hd + i];
                float p0 = a * cs.x, p1 = b * cs.y, p2 = b * cs.x, p3 = a * cs.y; // each product rounded
                a = p0 - p1;
                b = p2 + p3;
            }
            dst[2u * i]      = p.qk_scale != 0.0f ? bfloat(float(bfloat(a)) * p.qk_scale) : bfloat(a);
            dst[2u * i + 1u] = p.qk_scale != 0.0f ? bfloat(float(bfloat(b)) * p.qk_scale) : bfloat(b);
        }
        return;
    }

    uint kh = idx - p.num_heads;
    uint raw_slot = kv_slots[row];
    uint slot = (p.ring_size != 0u) ? (raw_slot % p.ring_size) : raw_slot;

    ulong k_off = ulong(p.num_heads + kh) * hd;
    ulong v_off = ulong(p.num_heads + p.num_kv_heads + kh) * hd;
    const device bfloat* k_src = row_ptr + k_off;
    const device bfloat* v_src = row_ptr + v_off;

    ulong cache_base = (ulong(slot) * p.num_kv_heads + kh) * hd;
    device bfloat* k_dst = k_cache + cache_base;
    device bfloat* v_dst = v_cache + cache_base;

    if (hd == 128u) {
        const device vec<bfloat, 2>* ks2 = (const device vec<bfloat, 2>*)k_src;
        const device vec<bfloat, 4>* vs4 = (const device vec<bfloat, 4>*)v_src;
        const device float2* kn2 = (const device float2*)k_norm;
        device vec<bfloat, 2>* kd2 = (device vec<bfloat, 2>*)k_dst;
        device vec<bfloat, 4>* vd4 = (device vec<bfloat, 4>*)v_dst;
        vd4[lane] = vs4[lane];
        float2 s0 = float2(ks2[lane]);
        float2 s1 = float2(ks2[lane + 32u]);
        float sq = fma(s0.x, s0.x, fma(s0.y, s0.y, fma(s1.x, s1.x, s1.y * s1.y)));
        float inv = rsqrt(simd_sum(sq) / 128.0f + p.eps);

        float2 n0 = kn2[lane];
        float2 n1 = kn2[lane + 32u];
        float a0 = float(bfloat(s0.x * inv * n0.x)), b0 = float(bfloat(s0.y * inv * n0.y));
        float a1 = float(bfloat(s1.x * inv * n1.x)), b1 = float(bfloat(s1.y * inv * n1.y));
        if (p.use_rope != 0u) {
            float2 cs0 = rope_cs[ulong(row) * 64u + uint(lane)];
            float2 cs1 = rope_cs[ulong(row) * 64u + uint(lane) + 32u];
            float p0 = a0 * cs0.x, p1 = b0 * cs0.y, p2 = b0 * cs0.x, p3 = a0 * cs0.y;
            float q0 = a1 * cs1.x, q1 = b1 * cs1.y, q2 = b1 * cs1.x, q3 = a1 * cs1.y;
            a0 = p0 - p1; b0 = p2 + p3;
            a1 = q0 - q1; b1 = q2 + q3;
        }
        if (p.qk_scale != 0.0f) {
            kd2[lane]       = vec<bfloat, 2>(bfloat(float(bfloat(a0)) * p.qk_scale), bfloat(float(bfloat(b0)) * p.qk_scale));
            kd2[lane + 32u] = vec<bfloat, 2>(bfloat(float(bfloat(a1)) * p.qk_scale), bfloat(float(bfloat(b1)) * p.qk_scale));
        } else {
            kd2[lane]       = vec<bfloat, 2>(bfloat(a0), bfloat(b0));
            kd2[lane + 32u] = vec<bfloat, 2>(bfloat(a1), bfloat(b1));
        }
        return;
    }

    float sq = 0.0f;
    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float a = float(k_src[2u * i]);
        float b = float(k_src[2u * i + 1u]);
        sq = fma(a, a, fma(b, b, sq));
    }
    float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);

    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float a = float(bfloat(float(k_src[2u * i])      * inv * k_norm[2u * i]));
        float b = float(bfloat(float(k_src[2u * i + 1u]) * inv * k_norm[2u * i + 1u]));
        if (p.use_rope != 0u) {
            float2 cs = rope_cs[ulong(row) * half_hd + i];
            float p0 = a * cs.x, p1 = b * cs.y, p2 = b * cs.x, p3 = a * cs.y; // each product rounded
            a = p0 - p1;
            b = p2 + p3;
        }
        k_dst[2u * i]      = p.qk_scale != 0.0f ? bfloat(float(bfloat(a)) * p.qk_scale) : bfloat(a);
        k_dst[2u * i + 1u] = p.qk_scale != 0.0f ? bfloat(float(bfloat(b)) * p.qk_scale) : bfloat(b);
        v_dst[2u * i]      = v_src[2u * i];
        v_dst[2u * i + 1u] = v_src[2u * i + 1u];
    }
}

// ============================================================================
// 4. Ergo Hybrid Local (512-tok Ring Buffer) / Global Causal Flash GQA (HD=128)
//    Grid: threadgroups(num_heads, rows, 1) of 128 threads (4 simdgroups).
// ============================================================================
struct ErgoAttnParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;      // 512 for local ring buffer, 0 for linear global cache
    uint  sliding_window; // 512 for local layers, 0 for global full causal
    float scale;          // 1/sqrt(128) (* global_attention_scale for global)
};

kernel void ergo_flash_attn(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint* seq_lens  [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    constant ErgoAttnParams& p   [[buffer(5)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

    uint kv_head = head / (p.num_heads / p.num_kv_heads);
    const device bfloat* q_ptr = q_in + (ulong(row) * p.num_heads + head) * H128;

    float q0 = float(q_ptr[lane]) * p.scale;
    float q1 = float(q_ptr[32u + lane]) * p.scale;
    float q2 = float(q_ptr[64u + lane]) * p.scale;
    float q3 = float(q_ptr[96u + lane]) * p.scale;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    ulong kv_stride = ulong(p.num_kv_heads) * H128;
    ulong kh_off = ulong(kv_head) * H128;
    uint total_seq = seq_lens[row];
    uint sw_start = (p.sliding_window != 0u && total_seq > p.sliding_window)
        ? (total_seq - p.sliding_window) : 0u;
    uint t_first = uint(sg);
    if (t_first < sw_start) t_first += ((sw_start - t_first + 3u) & ~3u);

    for (uint t = t_first; t < total_seq; t += 4u) {
        uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
        const device bfloat* kp = k_cache + ulong(slot) * kv_stride + kh_off;
        float dot_part = fma(q0, float(kp[lane]),
                         fma(q1, float(kp[32u + lane]),
                         fma(q2, float(kp[64u + lane]),
                             q3 * float(kp[96u + lane]))));
        float score = simd_sum(dot_part);
        float new_m = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        float prob = exp(score - new_m);
        l_val = fma(l_val, alpha, prob);
        m_val = new_m;

        const device bfloat* vp = v_cache + ulong(slot) * kv_stride + kh_off;
        a0 = fma(a0, alpha, prob * float(vp[lane]));
        a1 = fma(a1, alpha, prob * float(vp[32u + lane]));
        a2 = fma(a2, alpha, prob * float(vp[64u + lane]));
        a3 = fma(a3, alpha, prob * float(vp[96u + lane]));
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4][H128];

    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    tg_acc[sg][lane]       = a0;
    tg_acc[sg][32u + lane] = a1;
    tg_acc[sg][64u + lane] = a2;
    tg_acc[sg][96u + lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float w[4];
    float gl = 0.0f;
    ERGO_UNROLL for (uint s = 0u; s < 4u; ++s) {
        w[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
        gl += tg_l[s] * w[s];
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    device bfloat* out_ptr = out + (ulong(row) * p.num_heads + head) * H128;
    ERGO_UNROLL for (uint q = 0u; q < 4u; ++q) {
        uint idx = q * 32u + uint(lane);
        float o = 0.0f;
        ERGO_UNROLL for (uint s = 0u; s < 4u; ++s) {
            o = fma(tg_acc[s][idx], w[s], o);
        }
        out_ptr[idx] = bfloat(o * inv_l);
    }
}

// ============================================================================
// 5. GQA 8:1 Shared-KV + Split-KV Flash Attention for Ergo (HD=128)
//    Reads each K/V token ONCE for all 8 query heads sharing a KV head (8x less KV DRAM!),
//    using coalesced 64-bit vec<bfloat,4> loads and optional Split-KV across long contexts.
//    Grid: threadgroups(num_kv_heads, num_splits, rows) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoSplitAttnParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;
    uint  sliding_window;
    uint  num_splits;
    float scale;
    uint  pad0;
};

kernel void ergo_flash_attn_gqa8(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint* seq_lens  [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    device float* partial_acc    [[buffer(5)]],
    device float2* partial_ml    [[buffer(6)]],
    constant ErgoSplitAttnParams& p [[buffer(7)]],
    uint3 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    const uint kv_head = grp.x;
    const uint split_id = grp.y;
    const uint row = grp.z;
    if (kv_head >= p.num_kv_heads || split_id >= p.num_splits || row >= p.rows) return;

    const uint q_head = kv_head * 8u + uint(sg);
    const device vec<bfloat, 4>* qp =
        (const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + q_head) * H128);
    const float4 qv = float4(qp[lane]) * p.scale;

    const ulong kv_stride = ulong(p.num_kv_heads) * H128;
    const ulong kh_off = ulong(kv_head) * H128;
    const uint total_seq = seq_lens[row];
    const uint sw_start = (p.sliding_window != 0u && total_seq > p.sliding_window)
        ? (total_seq - p.sliding_window) : 0u;
    const uint win_len = (total_seq > sw_start) ? (total_seq - sw_start) : 0u;
    const uint chunk = (win_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = sw_start + min(split_id * chunk, win_len);
    const uint t_end = sw_start + min((split_id + 1u) * chunk, win_len);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    threadgroup vec<bfloat, 4> tg_k[8][32];
    threadgroup vec<bfloat, 4> tg_v[8][32];

    for (uint tb = t_start; tb < t_end; tb += 8u) {
        const uint cnt = min(8u, t_end - tb);
        if (uint(sg) < cnt) {
            const uint t = tb + uint(sg);
            const uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
            const ulong off = ulong(slot) * kv_stride + kh_off;
            tg_k[sg][lane] = ((const device vec<bfloat, 4>*)(k_cache + off))[lane];
            tg_v[sg][lane] = ((const device vec<bfloat, 4>*)(v_cache + off))[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < cnt; ++dt) {
            const float4 kv = float4(tg_k[dt][lane]);
            const float dot_part = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
            const float score = simd_sum(dot_part);
            const float new_m = max(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
            const float prob = exp(score - new_m);
            l_val = fma(l_val, alpha, prob);
            m_val = new_m;
            const float4 vv = float4(tg_v[dt][lane]);
            acc = fma(acc, float4(alpha), float4(prob) * vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits == 1u) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        device vec<bfloat, 4>* out4 =
            (device vec<bfloat, 4>*)(out + (ulong(row) * p.num_heads + q_head) * H128);
        out4[lane] = vec<bfloat, 4>(acc * inv_l);
        return;
    }

    const ulong pidx = (ulong(row) * p.num_splits + split_id) * p.num_heads + q_head;
    ((device float4*)(partial_acc + pidx * H128))[lane] = acc;
    if (lane == 0u) {
        partial_ml[pidx] = float2(m_val, l_val);
    }
}

// Grid: threadgroups(num_heads, rows, 1) of 32 threads.
kernel void ergo_flash_attn_gqa8_combine(
    const device float* partial_acc [[buffer(0)]],
    const device float2* partial_ml [[buffer(1)]],
    device bfloat* out              [[buffer(2)]],
    constant ErgoSplitAttnParams& p [[buffer(3)]],
    uint2 grp                       [[threadgroup_position_in_grid]],
    ushort lane                     [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    const uint head = grp.x;
    const uint row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

    float gm = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        const ulong pidx = (ulong(row) * p.num_splits + s) * p.num_heads + head;
        const float2 ml = partial_ml[pidx];
        if (ml.y > 0.0f) gm = max(gm, ml.x);
    }

    float gl = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        const ulong pidx = (ulong(row) * p.num_splits + s) * p.num_heads + head;
        const float2 ml = partial_ml[pidx];
        if (ml.y > 0.0f) {
            const float w = exp(ml.x - gm);
            gl += ml.y * w;
            const float4 pa = ((const device float4*)(partial_acc + pidx * H128))[lane];
            acc = fma(pa, float4(w), acc);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device vec<bfloat, 4>* out4 =
        (device vec<bfloat, 4>*)(out + (ulong(row) * p.num_heads + head) * H128);
    out4[lane] = vec<bfloat, 4>(acc * inv_l);
}

// ============================================================================
// 6. INT8 Symmetric Per-Head Global KV Cache Store (`ergo_qk_norm_store_i8`)
//    Cuts global KV RAM by 49.2% (2.03 GiB vs 4.00 GiB @ 64K!) with exact qk_scale parity.
//    Grid: threadgroups(num_heads + num_kv_heads, rows, 1) of 32 threads.
// ============================================================================
kernel void ergo_qk_norm_store_i8(
    const device bfloat* qkv_buf   [[buffer(0)]],
    const device float* q_norm     [[buffer(1)]],
    const device float* k_norm     [[buffer(2)]],
    const device uint* kv_slots    [[buffer(3)]],
    device bfloat* q_out           [[buffer(4)]],
    device int8_t* k_cache_i8      [[buffer(5)]],
    device int8_t* v_cache_i8      [[buffer(6)]],
    device half* k_sc_out          [[buffer(7)]],
    device half* v_sc_out          [[buffer(8)]],
    constant ErgoQkRopeParams& p   [[buffer(9)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    constexpr uint HD = 128u;
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;
    uint d4 = uint(lane) * 4u;

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * HD;
        device bfloat* dst = q_out + (ulong(row) * p.num_heads + idx) * HD;
        float4 qv = float4(*(const device vec<bfloat, 4>*)(src + d4));
        float4 qw = *(const device float4*)(q_norm + d4);
        float inv = rsqrt(simd_sum(dot(qv, qv)) / float(HD) + p.eps);
        vec<bfloat, 4> qn = vec<bfloat, 4>(qv * inv * qw);
        if (p.qk_scale != 0.0f) {
            qn = vec<bfloat, 4>(float4(qn) * p.qk_scale);
        }
        *(device vec<bfloat, 4>*)(dst + d4) = qn;
        return;
    }

    uint kh = idx - p.num_heads;
    uint slot = kv_slots[row];
    const device bfloat* k_src = row_ptr + ulong(p.num_heads + kh) * HD;
    const device bfloat* v_src = row_ptr + ulong(p.num_heads + p.num_kv_heads + kh) * HD;

    float4 kv = float4(*(const device vec<bfloat, 4>*)(k_src + d4));
    float4 kw = *(const device float4*)(k_norm + d4);
    float inv = rsqrt(simd_sum(dot(kv, kv)) / float(HD) + p.eps);
    vec<bfloat, 4> kn_bf = vec<bfloat, 4>(kv * inv * kw);
    if (p.qk_scale != 0.0f) {
        kn_bf = vec<bfloat, 4>(float4(kn_bf) * p.qk_scale);
    }
    float4 kn = float4(kn_bf);
    float4 ka = abs(kn);
    float k_amax = simd_max(max(max(ka.x, ka.y), max(ka.z, ka.w)));
    float k_sc   = (k_amax > 0.0f) ? (k_amax / 127.0f) : 0.0f;
    float inv_k  = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
    float4 kq    = clamp(rint(kn * inv_k), float4(-127.0f), float4(127.0f));

    float4 vv = float4(*(const device vec<bfloat, 4>*)(v_src + d4));
    float4 va = abs(vv);
    float v_amax = simd_max(max(max(va.x, va.y), max(va.z, va.w)));
    float v_sc   = (v_amax > 0.0f) ? (v_amax / 127.0f) : 0.0f;
    float inv_v  = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
    float4 vq    = clamp(rint(vv * inv_v), float4(-127.0f), float4(127.0f));

    ulong cache_base = (ulong(slot) * p.num_kv_heads + kh) * HD + d4;
    *(device char4*)(k_cache_i8 + cache_base) = char4(int8_t(kq.x), int8_t(kq.y), int8_t(kq.z), int8_t(kq.w));
    *(device char4*)(v_cache_i8 + cache_base) = char4(int8_t(vq.x), int8_t(vq.y), int8_t(vq.z), int8_t(vq.w));
    if (lane == 0u) {
        ulong sc_idx = ulong(slot) * p.num_kv_heads + kh;
        k_sc_out[sc_idx] = half(k_sc);
        v_sc_out[sc_idx] = half(v_sc);
    }
}

// ============================================================================
// 7. GQA 8:1 Shared-KV + Split-KV Flash Attention for INT8 Global KV Cache
//    Grid: threadgroups(num_kv_heads, num_splits, rows) of 256 threads (8 simdgroups).
// ============================================================================
kernel void ergo_flash_attn_gqa8_i8(
    const device bfloat* q_in    [[buffer(0)]],
    const device int8_t* k_i8    [[buffer(1)]],
    const device int8_t* v_i8    [[buffer(2)]],
    const device half* k_sc      [[buffer(3)]],
    const device half* v_sc      [[buffer(4)]],
    const device uint* seq_lens  [[buffer(5)]],
    device bfloat* out           [[buffer(6)]],
    device float* partial_acc    [[buffer(7)]],
    device float2* partial_ml    [[buffer(8)]],
    constant ErgoSplitAttnParams& p [[buffer(9)]],
    uint3 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    const uint kv_head = grp.x;
    const uint split_id = grp.y;
    const uint row = grp.z;
    if (kv_head >= p.num_kv_heads || split_id >= p.num_splits || row >= p.rows) return;

    const uint q_head = kv_head * 8u + uint(sg);
    const device vec<bfloat, 4>* qp =
        (const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + q_head) * H128);
    const float4 qv = float4(qp[lane]) * p.scale;

    const ulong kv_stride = ulong(p.num_kv_heads) * H128;
    const ulong kh_off = ulong(kv_head) * H128;
    const uint total_seq = seq_lens[row];
    const uint chunk = (total_seq + p.num_splits - 1u) / p.num_splits;
    const uint t_start = min(split_id * chunk, total_seq);
    const uint t_end = min((split_id + 1u) * chunk, total_seq);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    threadgroup char4 tg_k[8][32];
    threadgroup char4 tg_v[8][32];
    threadgroup float tg_ks[8];
    threadgroup float tg_vs[8];

    for (uint tb = t_start; tb < t_end; tb += 8u) {
        const uint cnt = min(8u, t_end - tb);
        if (uint(sg) < cnt) {
            const uint t = tb + uint(sg);
            const ulong off = ulong(t) * kv_stride + kh_off;
            tg_k[sg][lane] = ((const device char4*)(k_i8 + off))[lane];
            tg_v[sg][lane] = ((const device char4*)(v_i8 + off))[lane];
            if (lane == 0u) {
                ulong sidx = ulong(t) * p.num_kv_heads + kv_head;
                tg_ks[sg] = float(k_sc[sidx]);
                tg_vs[sg] = float(v_sc[sidx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < cnt; ++dt) {
            const float4 kv = float4(tg_k[dt][lane]) * tg_ks[dt];
            const float dot_part = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
            const float score = simd_sum(dot_part);
            const float new_m = max(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
            const float prob = exp(score - new_m);
            l_val = fma(l_val, alpha, prob);
            m_val = new_m;
            const float4 vv = float4(tg_v[dt][lane]) * tg_vs[dt];
            acc = fma(acc, float4(alpha), float4(prob) * vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits == 1u) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        device vec<bfloat, 4>* out4 =
            (device vec<bfloat, 4>*)(out + (ulong(row) * p.num_heads + q_head) * H128);
        out4[lane] = vec<bfloat, 4>(acc * inv_l);
        return;
    }

    const ulong pidx = (ulong(row) * p.num_splits + split_id) * p.num_heads + q_head;
    ((device float4*)(partial_acc + pidx * H128))[lane] = acc;
    if (lane == 0u) {
        partial_ml[pidx] = float2(m_val, l_val);
    }
}

// ============================================================================
// 8. Batched Multi-Stream Ergo Attention (`c = 2..4` concurrent streams, 0-ULP vs c=1)
// ============================================================================
struct ErgoRowKvDesc {
    uint local_base;
    uint local_ring;
    uint global_base;
    uint seq_len;
};

kernel void ergo_qk_norm_rope_batched(
    const device bfloat* qkv_buf          [[buffer(0)]],
    const device float* q_norm            [[buffer(1)]],
    const device float* k_norm            [[buffer(2)]],
    const device float2* rope_cs          [[buffer(3)]],
    const device uint* positions          [[buffer(4)]],
    const device uint* kv_slots           [[buffer(5)]],
    device bfloat* q_out                  [[buffer(6)]],
    device bfloat* k_cache                [[buffer(7)]],
    device bfloat* v_cache                [[buffer(8)]],
    constant ErgoQkRopeParams& p          [[buffer(9)]],
    const device ErgoRowKvDesc* row_descs [[buffer(10)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    constexpr uint HD = 128u;
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;

    if (idx < p.num_heads) {
        const device vec<bfloat, 2>* src2 = (const device vec<bfloat, 2>*)(row_ptr + ulong(idx) * HD);
        const device float2* qn2 = (const device float2*)q_norm;
        device vec<bfloat, 2>* dst2 = (device vec<bfloat, 2>*)(q_out + (ulong(row) * p.num_heads + idx) * HD);
        float2 s0 = float2(src2[lane]);
        float2 s1 = float2(src2[lane + 32u]);
        float sq = fma(s0.x, s0.x, fma(s0.y, s0.y, fma(s1.x, s1.x, s1.y * s1.y)));
        float inv = rsqrt(simd_sum(sq) / 128.0f + p.eps);

        float2 n0 = qn2[lane];
        float2 n1 = qn2[lane + 32u];
        float a0 = float(bfloat(s0.x * inv * n0.x)), b0 = float(bfloat(s0.y * inv * n0.y));
        float a1 = float(bfloat(s1.x * inv * n1.x)), b1 = float(bfloat(s1.y * inv * n1.y));
        if (p.use_rope != 0u) {
            float2 cs0 = rope_cs[ulong(row) * 64u + uint(lane)];
            float2 cs1 = rope_cs[ulong(row) * 64u + uint(lane) + 32u];
            float p0 = a0 * cs0.x, p1 = b0 * cs0.y, p2 = b0 * cs0.x, p3 = a0 * cs0.y;
            float q0 = a1 * cs1.x, q1 = b1 * cs1.y, q2 = b1 * cs1.x, q3 = a1 * cs1.y;
            a0 = p0 - p1; b0 = p2 + p3;
            a1 = q0 - q1; b1 = q2 + q3;
        }
        if (p.qk_scale != 0.0f) {
            dst2[lane]       = vec<bfloat, 2>(bfloat(float(bfloat(a0)) * p.qk_scale), bfloat(float(bfloat(b0)) * p.qk_scale));
            dst2[lane + 32u] = vec<bfloat, 2>(bfloat(float(bfloat(a1)) * p.qk_scale), bfloat(float(bfloat(b1)) * p.qk_scale));
        } else {
            dst2[lane]       = vec<bfloat, 2>(bfloat(a0), bfloat(b0));
            dst2[lane + 32u] = vec<bfloat, 2>(bfloat(a1), bfloat(b1));
        }
        return;
    }

    uint kh = idx - p.num_heads;
    ErgoRowKvDesc d = row_descs[row];
    uint raw_slot = kv_slots[row];
    uint slot = (p.ring_size != 0u) ? (d.local_base + (raw_slot % d.local_ring)) : (d.global_base + raw_slot);

    const device vec<bfloat, 2>* k_src2 = (const device vec<bfloat, 2>*)(row_ptr + ulong(p.num_heads + kh) * HD);
    const device vec<bfloat, 2>* v_src2 = (const device vec<bfloat, 2>*)(row_ptr + ulong(p.num_heads + p.num_kv_heads + kh) * HD);
    const device float2* kn2 = (const device float2*)k_norm;
    ulong cache_base = (ulong(slot) * p.num_kv_heads + kh) * HD;
    device vec<bfloat, 2>* k_dst2 = (device vec<bfloat, 2>*)(k_cache + cache_base);
    device vec<bfloat, 2>* v_dst2 = (device vec<bfloat, 2>*)(v_cache + cache_base);

    float2 k0 = float2(k_src2[lane]);
    float2 k1 = float2(k_src2[lane + 32u]);
    float sq = fma(k0.x, k0.x, fma(k0.y, k0.y, fma(k1.x, k1.x, k1.y * k1.y)));
    float inv = rsqrt(simd_sum(sq) / 128.0f + p.eps);

    float2 n0 = kn2[lane];
    float2 n1 = kn2[lane + 32u];
    float a0 = float(bfloat(k0.x * inv * n0.x)), b0 = float(bfloat(k0.y * inv * n0.y));
    float a1 = float(bfloat(k1.x * inv * n1.x)), b1 = float(bfloat(k1.y * inv * n1.y));
    if (p.use_rope != 0u) {
        float2 cs0 = rope_cs[ulong(row) * 64u + uint(lane)];
        float2 cs1 = rope_cs[ulong(row) * 64u + uint(lane) + 32u];
        float p0 = a0 * cs0.x, p1 = b0 * cs0.y, p2 = b0 * cs0.x, p3 = a0 * cs0.y;
        float q0 = a1 * cs1.x, q1 = b1 * cs1.y, q2 = b1 * cs1.x, q3 = a1 * cs1.y;
        a0 = p0 - p1; b0 = p2 + p3;
        a1 = q0 - q1; b1 = q2 + q3;
    }
    if (p.qk_scale != 0.0f) {
        k_dst2[lane]       = vec<bfloat, 2>(bfloat(float(bfloat(a0)) * p.qk_scale), bfloat(float(bfloat(b0)) * p.qk_scale));
        k_dst2[lane + 32u] = vec<bfloat, 2>(bfloat(float(bfloat(a1)) * p.qk_scale), bfloat(float(bfloat(b1)) * p.qk_scale));
    } else {
        k_dst2[lane]       = vec<bfloat, 2>(bfloat(a0), bfloat(b0));
        k_dst2[lane + 32u] = vec<bfloat, 2>(bfloat(a1), bfloat(b1));
    }
    v_dst2[lane]       = v_src2[lane];
    v_dst2[lane + 32u] = v_src2[lane + 32u];
}

// 0-ULP bit-exact multi-stream INT8 global KV store (`slot = row_descs[row].global_base + kv_slots[row]`).
kernel void ergo_qk_norm_store_i8_batched(
    const device bfloat* qkv_buf          [[buffer(0)]],
    const device float* q_norm            [[buffer(1)]],
    const device float* k_norm            [[buffer(2)]],
    const device uint* kv_slots           [[buffer(3)]],
    device bfloat* q_out                  [[buffer(4)]],
    device int8_t* k_cache_i8             [[buffer(5)]],
    device int8_t* v_cache_i8             [[buffer(6)]],
    device half* k_sc_out                 [[buffer(7)]],
    device half* v_sc_out                 [[buffer(8)]],
    constant ErgoQkRopeParams& p          [[buffer(9)]],
    const device ErgoRowKvDesc* row_descs [[buffer(10)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    constexpr uint HD = 128u;
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;
    uint d4 = uint(lane) * 4u;

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * HD;
        device bfloat* dst = q_out + (ulong(row) * p.num_heads + idx) * HD;
        float4 qv = float4(*(const device vec<bfloat, 4>*)(src + d4));
        float4 qw = *(const device float4*)(q_norm + d4);
        float inv = rsqrt(simd_sum(dot(qv, qv)) / float(HD) + p.eps);
        vec<bfloat, 4> qn = vec<bfloat, 4>(qv * inv * qw);
        if (p.qk_scale != 0.0f) {
            qn = vec<bfloat, 4>(float4(qn) * p.qk_scale);
        }
        *(device vec<bfloat, 4>*)(dst + d4) = qn;
        return;
    }

    uint kh = idx - p.num_heads;
    uint slot = row_descs[row].global_base + kv_slots[row];
    const device bfloat* k_src = row_ptr + ulong(p.num_heads + kh) * HD;
    const device bfloat* v_src = row_ptr + ulong(p.num_heads + p.num_kv_heads + kh) * HD;

    float4 kv = float4(*(const device vec<bfloat, 4>*)(k_src + d4));
    float4 kw = *(const device float4*)(k_norm + d4);
    float inv = rsqrt(simd_sum(dot(kv, kv)) / float(HD) + p.eps);
    vec<bfloat, 4> kn_bf = vec<bfloat, 4>(kv * inv * kw);
    if (p.qk_scale != 0.0f) {
        kn_bf = vec<bfloat, 4>(float4(kn_bf) * p.qk_scale);
    }
    float4 kn = float4(kn_bf);
    float4 ka = abs(kn);
    float k_amax = simd_max(max(max(ka.x, ka.y), max(ka.z, ka.w)));
    float k_sc   = (k_amax > 0.0f) ? (k_amax / 127.0f) : 0.0f;
    float inv_k  = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
    float4 kq    = clamp(rint(kn * inv_k), float4(-127.0f), float4(127.0f));

    float4 vv = float4(*(const device vec<bfloat, 4>*)(v_src + d4));
    float4 va = abs(vv);
    float v_amax = simd_max(max(max(va.x, va.y), max(va.z, va.w)));
    float v_sc   = (v_amax > 0.0f) ? (v_amax / 127.0f) : 0.0f;
    float inv_v  = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
    float4 vq    = clamp(rint(vv * inv_v), float4(-127.0f), float4(127.0f));

    ulong cache_base = (ulong(slot) * p.num_kv_heads + kh) * HD + d4;
    *(device char4*)(k_cache_i8 + cache_base) = char4(int8_t(kq.x), int8_t(kq.y), int8_t(kq.z), int8_t(kq.w));
    *(device char4*)(v_cache_i8 + cache_base) = char4(int8_t(vq.x), int8_t(vq.y), int8_t(vq.z), int8_t(vq.w));
    if (lane == 0u) {
        ulong sc_idx = ulong(slot) * p.num_kv_heads + kh;
        k_sc_out[sc_idx] = half(k_sc);
        v_sc_out[sc_idx] = half(v_sc);
    }
}

// 0-ULP bit-exact multi-stream GQA8 Flash Attention (local sliding-window OR global BF16 KV).
kernel void ergo_flash_attn_gqa8_batched(
    const device bfloat* q_in             [[buffer(0)]],
    const device bfloat* k_cache          [[buffer(1)]],
    const device bfloat* v_cache          [[buffer(2)]],
    const device ErgoRowKvDesc* row_descs [[buffer(3)]],
    device bfloat* out                    [[buffer(4)]],
    device float* partial_acc             [[buffer(5)]],
    device float2* partial_ml             [[buffer(6)]],
    constant ErgoSplitAttnParams& p       [[buffer(7)]],
    uint3 grp                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    const uint kv_head = grp.x;
    const uint split_id = grp.y;
    const uint row = grp.z;
    if (kv_head >= p.num_kv_heads || split_id >= p.num_splits || row >= p.rows) return;

    const uint q_head = kv_head * 8u + uint(sg);
    const device vec<bfloat, 4>* qp =
        (const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + q_head) * H128);
    const float4 qv = float4(qp[lane]) * p.scale;

    const ulong kv_stride = ulong(p.num_kv_heads) * H128;
    const ulong kh_off = ulong(kv_head) * H128;
    const ErgoRowKvDesc d = row_descs[row];
    const uint total_seq = d.seq_len;
    const uint sw_start = (p.sliding_window != 0u && total_seq > p.sliding_window)
        ? (total_seq - p.sliding_window) : 0u;
    const uint win_len = (total_seq > sw_start) ? (total_seq - sw_start) : 0u;
    const uint chunk = (win_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = sw_start + min(split_id * chunk, win_len);
    const uint t_end = sw_start + min((split_id + 1u) * chunk, win_len);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    threadgroup vec<bfloat, 4> tg_k[8][32];
    threadgroup vec<bfloat, 4> tg_v[8][32];

    for (uint tb = t_start; tb < t_end; tb += 8u) {
        const uint cnt = min(8u, t_end - tb);
        if (uint(sg) < cnt) {
            const uint t = tb + uint(sg);
            const uint slot = (p.ring_size != 0u) ? (d.local_base + (t % d.local_ring)) : (d.global_base + t);
            const ulong off = ulong(slot) * kv_stride + kh_off;
            tg_k[sg][lane] = ((const device vec<bfloat, 4>*)(k_cache + off))[lane];
            tg_v[sg][lane] = ((const device vec<bfloat, 4>*)(v_cache + off))[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < cnt; ++dt) {
            const float4 kv = float4(tg_k[dt][lane]);
            const float dot_part = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
            const float score = simd_sum(dot_part);
            const float new_m = max(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
            const float prob = exp(score - new_m);
            l_val = fma(l_val, alpha, prob);
            m_val = new_m;
            const float4 vv = float4(tg_v[dt][lane]);
            acc = fma(acc, float4(alpha), float4(prob) * vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits == 1u) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        device vec<bfloat, 4>* out4 =
            (device vec<bfloat, 4>*)(out + (ulong(row) * p.num_heads + q_head) * H128);
        out4[lane] = vec<bfloat, 4>(acc * inv_l);
        return;
    }

    const ulong pidx = (ulong(row) * p.num_splits + split_id) * p.num_heads + q_head;
    ((device float4*)(partial_acc + pidx * H128))[lane] = acc;
    if (lane == 0u) {
        partial_ml[pidx] = float2(m_val, l_val);
    }
}

// 0-ULP bit-exact multi-stream GQA8 Flash Attention for global INT8 (Q8) KV cache.
kernel void ergo_flash_attn_gqa8_i8_batched(
    const device bfloat* q_in             [[buffer(0)]],
    const device int8_t* k_i8             [[buffer(1)]],
    const device int8_t* v_i8             [[buffer(2)]],
    const device half* k_sc               [[buffer(3)]],
    const device half* v_sc               [[buffer(4)]],
    const device ErgoRowKvDesc* row_descs [[buffer(5)]],
    device bfloat* out                    [[buffer(6)]],
    device float* partial_acc             [[buffer(7)]],
    device float2* partial_ml             [[buffer(8)]],
    constant ErgoSplitAttnParams& p       [[buffer(9)]],
    uint3 grp                             [[threadgroup_position_in_grid]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    const uint kv_head = grp.x;
    const uint split_id = grp.y;
    const uint row = grp.z;
    if (kv_head >= p.num_kv_heads || split_id >= p.num_splits || row >= p.rows) return;

    const uint q_head = kv_head * 8u + uint(sg);
    const device vec<bfloat, 4>* qp =
        (const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + q_head) * H128);
    const float4 qv = float4(qp[lane]) * p.scale;

    const ulong kv_stride = ulong(p.num_kv_heads) * H128;
    const ulong kh_off = ulong(kv_head) * H128;
    const ErgoRowKvDesc d = row_descs[row];
    const uint total_seq = d.seq_len;
    const uint chunk = (total_seq + p.num_splits - 1u) / p.num_splits;
    const uint t_start = min(split_id * chunk, total_seq);
    const uint t_end = min((split_id + 1u) * chunk, total_seq);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    threadgroup char4 tg_k[8][32];
    threadgroup char4 tg_v[8][32];
    threadgroup float tg_ks[8];
    threadgroup float tg_vs[8];

    for (uint tb = t_start; tb < t_end; tb += 8u) {
        const uint cnt = min(8u, t_end - tb);
        if (uint(sg) < cnt) {
            const uint slot = d.global_base + tb + uint(sg);
            const ulong off = ulong(slot) * kv_stride + kh_off;
            tg_k[sg][lane] = ((const device char4*)(k_i8 + off))[lane];
            tg_v[sg][lane] = ((const device char4*)(v_i8 + off))[lane];
            if (lane == 0u) {
                ulong sidx = ulong(slot) * p.num_kv_heads + kv_head;
                tg_ks[sg] = float(k_sc[sidx]);
                tg_vs[sg] = float(v_sc[sidx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < cnt; ++dt) {
            const float4 kv = float4(tg_k[dt][lane]) * tg_ks[dt];
            const float dot_part = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
            const float score = simd_sum(dot_part);
            const float new_m = max(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
            const float prob = exp(score - new_m);
            l_val = fma(l_val, alpha, prob);
            m_val = new_m;
            const float4 vv = float4(tg_v[dt][lane]) * tg_vs[dt];
            acc = fma(acc, float4(alpha), float4(prob) * vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.num_splits == 1u) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        device vec<bfloat, 4>* out4 =
            (device vec<bfloat, 4>*)(out + (ulong(row) * p.num_heads + q_head) * H128);
        out4[lane] = vec<bfloat, 4>(acc * inv_l);
        return;
    }

    const ulong pidx = (ulong(row) * p.num_splits + split_id) * p.num_heads + q_head;
    ((device float4*)(partial_acc + pidx * H128))[lane] = acc;
    if (lane == 0u) {
        partial_ml[pidx] = float2(m_val, l_val);
    }
}
