// Inkling 2 attention: q/k/v/rel preparation, the relative-bias table, chunked tensor-core attention and the merge.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common/qmm_frag.cuh"
#if __CUDA_ARCH__ == 1200
#include "common/cp_async.cuh"
#endif

namespace ink2 {

constexpr int kDim = 128;
constexpr int kRel = 16;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kPad = kDim + 8;
constexpr float kLog2e = 1.4426950408889634f;

// One stream's rows in a call: rows row0..row0+n-1 sit at positions p0..p0+n-1; `off` is its cache's element offset.
struct Seg {
    int row0;
    int n;
    int p0;
    int pad;
    long long off;
};

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// L2 clip of one head vector held 4 values a lane: scale down to `thr` when longer, as Inkling2L2Clip.
__device__ __forceinline__ void clip(float* x, float thr) {
    const float norm = sqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
    const float f = fminf(thr / (norm + 1e-6f), 1.0f);
    for (int i = 0; i < 4; ++i) x[i] *= f;
}

// Per row and head: q = clip(q * q_scale) (* tau), rel = clip(rel * rel_scale) (* tau), k = clip(k), v = rms(v).
__device__ __forceinline__ void prepRow(const uint16_t* __restrict__ q_raw, const uint16_t* __restrict__ k_raw,
                                        const uint16_t* __restrict__ v_raw, const uint16_t* __restrict__ rel_raw,
                                        const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ rel_scale,
                                        const int* __restrict__ rpos, const int* __restrict__ rseg,
                                        const Seg* __restrict__ segs, uint16_t* __restrict__ q_out,
                                        uint16_t* __restrict__ rel_out, uint16_t* __restrict__ kc,
                                        uint16_t* __restrict__ vc, int heads, int kv_heads, int ring, int global,
                                        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps) {

    const int row = blockIdx.x, y = blockIdx.y, lane = threadIdx.x;
    const int pos = rpos[row];
    const float tau = global ? 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)) : 1.0f;
    float x[4];
    if (y < heads) {
        const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + y) * kDim;
        for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]) * bf(q_scale[y * kDim + lane * 4 + i]);
        clip(x, qk_clip);
        uint16_t* dst = q_out + (static_cast<size_t>(row) * heads + y) * kDim;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = global ? tobf(bf(tobf(x[i])) * tau) : tobf(x[i]);
        float r = lane < kRel ? bf(rel_raw[(static_cast<size_t>(row) * heads + y) * kRel + lane]) *
                                    bf(rel_scale[y * kRel + lane])
                              : 0.0f;
        const float norm = sqrtf(warpSum(r * r));
        r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < kRel) {
            const uint16_t v = global ? tobf(bf(tobf(r)) * tau) : tobf(r);
            rel_out[(static_cast<size_t>(row) * heads + y) * kRel + lane] = v;
        }
        return;
    }
    const bool key = y < heads + kv_heads;
    const int h = key ? y - heads : y - heads - kv_heads;
    const uint16_t* src = (key ? k_raw : v_raw) + (static_cast<size_t>(row) * kv_heads + h) * kDim;
    for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]);
    if (key) {
        clip(x, qk_clip);
    } else {
        const float r = rsqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + eps);
        for (int i = 0; i < 4; ++i) x[i] *= r;
    }
    const Seg s = segs[rseg[row]];
    uint16_t* dst = (key ? kc : vc) + s.off + (static_cast<size_t>(h) * ring + pos % ring) * kDim;
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = tobf(x[i]);
}

}  // namespace ink2

using ink2::Seg;

#define TF_INK2_PREP_ARGS                                                                                          \
    const uint16_t *__restrict__ q_raw, const uint16_t *__restrict__ k_raw, const uint16_t *__restrict__ v_raw,    \
        const uint16_t *__restrict__ rel_raw, const uint16_t *__restrict__ q_scale,                                \
        const uint16_t *__restrict__ rel_scale, const int *__restrict__ rpos, const int *__restrict__ rseg,        \
        const Seg *__restrict__ segs, uint16_t *__restrict__ q_out, uint16_t *__restrict__ rel_out,                \
        uint16_t *__restrict__ kc, uint16_t *__restrict__ vc, int heads, int kv_heads, int ring, int global,       \
        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps
#define TF_INK2_PREP_PASS                                                                                          \
    q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, kc, vc, heads, kv_heads,   \
        ring, global, qk_clip, rel_clip, floor_pos, alpha, eps

extern "C" __global__ void tf_ink2_prep(TF_INK2_PREP_ARGS) {
    ink2::prepRow(TF_INK2_PREP_PASS);
}

// tab[row, head, d] = bf16(rel[row, head, :] . proj[:, d]) for d < 1024, fp32 sums in tap order (rel_logits_proj).
extern "C" __global__ void tf_ink2_rel_table(const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj,
                                             uint16_t* __restrict__ tab) {
    using namespace ink2;
    const size_t rh = blockIdx.x;
    float r[kRel];
    for (int j = 0; j < kRel; ++j) r[j] = bf(rel[rh * kRel + j]);
    for (int d = threadIdx.x; d < kExtent; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kRel; ++j) acc += r[j] * bf(proj[j * kExtent + d]);
        tab[rh * kExtent + d] = tobf(acc);
    }
}

namespace ink2 {

// A global chunk's keys fold in sub-chunks of kSub, in a block each (split) or in order in the chunk's: same bits.
constexpr int kSub = 1024;

// A part (m, l) into a running (mm, ll); a, b scale old and new sums (explicit roundings: both kernels fold alike).
__device__ __forceinline__ void fold(float& mm, float& ll, float m, float l, float& a, float& b) {
    const float mn = fmaxf(mm, m);
    a = exp2f(mm - mn);
    b = exp2f(m - mn);
    ll = __fadd_rn(__fmul_rn(ll, a), __fmul_rn(l, b));
    mm = mn;
}

__device__ __forceinline__ float scaled(float o, float a, float p, float b) {
    return __fadd_rn(__fmul_rn(o, a), __fmul_rn(p, b));
}

// 64 (row, head) pairs of a key head over a block's keys (FOLD: a global chunk, split: a sub-chunk, else a chunk).
template <bool FOLD>
__device__ __forceinline__ void attnTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                         const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                                         float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                                         int kv_heads, int ring, int window, int chunk, int c0, int chunks,
                                         float scale, int split, uint16_t* ks, uint16_t* vs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Volta sm_70 zero-shuffle HMMA.884 attention (19.6 KiB SMEM = 2 CTAs/SM, 32-key tiles, 300x fewer shuffles!).
    const int2 tile = tiles[blockIdx.x];
    const Seg s = segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = window > 0 ? max(0, s.p0 + m0 / group - window + 1) : 0;
    const int subs = chunk / kSub;
    const int kvh = blockIdx.y;
    int c, sub = 0;
    if (split) {
        c = c0 + static_cast<int>(blockIdx.z) / subs;
        sub = static_cast<int>(blockIdx.z) % subs;
    } else {
        c = (window > 0 ? tile_lo / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qp = (lane >> 2) & 3;
    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int r_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_hi = r_lo | 2;
    const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const int c4[4] = { col0, col0 + 1, col0 + 4, col0 + 5 };

    // Reuse ks/vs caller buffer (29.0 KiB -> 3 CTAs/SM: sQ[32][136] + sK[32][136] + sV_T[128][40] + sP[32][32])
    __half* sQ = reinterpret_cast<__half*>(ks);                  //  32 * 136 half =  8,704 B
    __half* sK = sQ + 32 * 136;                                  //  32 * 136 half =  8,704 B
    __half* sV_T = sK + 32 * 136;                                // 128 *  40 half = 10,240 B (8B-aligned uint2 reads!)
    __half* sP = sV_T + 128 * 40;                                //  32 *  32 half =  2,048 B
    (void)vs;

    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int step = FOLD ? kSub : b_hi - b_lo + 1;
    const int passes = (total - m0 <= 32) ? 1 : 2;
    auto mma884 = [](float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
              "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    };

    for (int pass = 0; pass < passes; ++pass) {
        const int pm0 = m0 + pass * 32;
        const int p_cnt = min(32, total - pm0);
        if (p_cnt <= 0) break;
        const int wm0 = pm0 + warp * 8;
        const bool busy = wm0 < total;

        // Pre-stage Q[pm0..pm0+31] scaled by `scale` as FP16 into sQ[32][136]
        for (int e = threadIdx.x; e < 32 * (kDim / 8); e += 128) {
            const int mr_loc = e >> 4, col = (e & 15) * 8;
            const int mr = pm0 + mr_loc;
            if (mr < total) {
                const int lr = mr / group;
                const size_t pr = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (mr % group);
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(q + pr * kDim + col));
                const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
                __half2 ho[4];
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    ho[p] = __floats2half2_rn(__uint_as_float((uw[p] & 0xFFFFu) << 16) * scale,
                                              __uint_as_float(uw[p] & 0xFFFF0000u) * scale);
                *reinterpret_cast<uint4*>(sQ + mr_loc * 136 + col) = *reinterpret_cast<const uint4*>(ho);
            } else {
                *reinterpret_cast<uint4*>(sQ + mr_loc * 136 + col) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        int mr_r[2] = { wm0 + r_lo, wm0 + r_hi };
        bool ok_r[2] = { mr_r[0] < total, mr_r[1] < total };
        int pos_r[2], lo_r[2];
        size_t prow_r[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int lr = ok_r[i] ? mr_r[i] / group : 0;
            pos_r[i] = ok_r[i] ? s.p0 + lr : -1;
            lo_r[i] = window > 0 ? max(0, pos_r[i] - window + 1) : 0;
            prow_r[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok_r[i] ? mr_r[i] % group : 0);
        }

        float O_fold[FOLD ? 4 : 1][8];
        float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
        if constexpr (FOLD) {
#pragma unroll
            for (int db = 0; db < 4; ++db)
#pragma unroll
                for (int i = 0; i < 8; ++i) O_fold[db][i] = 0.0f;
        }

        float O[4][8];
        float m_cur[2], l_cur[2];
        for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
            const int s_hi = s_lo + step - 1;
#pragma unroll
            for (int db = 0; db < 4; ++db)
#pragma unroll
                for (int i = 0; i < 8; ++i) O[db][i] = 0.0f;
            m_cur[0] = m_cur[1] = -INFINITY;
            l_cur[0] = l_cur[1] = 0.0f;
            const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
            for (int kt = k_lo & ~31; kt <= k_hi; kt += 32) {
                // Stage 32 keys of K into sK[32][136] AND transposed V into sV_T[128][40] in ONE loop (1 barrier!)
                for (int e = threadIdx.x; e < 32 * (kDim / 8); e += 128) {
                    const int key = e >> 4, col = (e & 15) * 8;
                    const int kp = kt + key;
                    if (kp >= k_lo && kp <= k_hi) {
                        const size_t koff = head_base + static_cast<size_t>(kp % ring) * kDim + col;
                        const uint4 uk = __ldg(reinterpret_cast<const uint4*>(kc + koff));
                        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(vc + koff));
                        const uint32_t ukw[4] = {uk.x, uk.y, uk.z, uk.w};
                        const uint32_t uvw[4] = {uv.x, uv.y, uv.z, uv.w};
                        __half2 hk[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            hk[p] = __floats2half2_rn(__uint_as_float((ukw[p] & 0xFFFFu) << 16), __uint_as_float(ukw[p] & 0xFFFF0000u));
                        *reinterpret_cast<uint4*>(sK + key * 136 + col) = *reinterpret_cast<const uint4*>(hk);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            sV_T[(col + 2 * p + 0) * 40 + key] = __float2half_rn(__uint_as_float((uvw[p] & 0xFFFFu) << 16));
                            sV_T[(col + 2 * p + 1) * 40 + key] = __float2half_rn(__uint_as_float(uvw[p] & 0xFFFF0000u));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(sK + key * 136 + col) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                        for (int p = 0; p < 8; ++p) sV_T[(col + p) * 40 + key] = __float2half_rn(0.0f);
                    }
                }
                __syncthreads();

                if (busy) {
                    float S[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const __half* qr = sQ + (warp * 8 + r8) * 136;
                    const __half* kr = sK + (qp * 8 + r8) * 136;
#pragma unroll 4
                    for (int k = 0; k < 128; k += 8) {
                        const uint4 a = *reinterpret_cast<const uint4*>(qr + k);
                        const uint4 b = *reinterpret_cast<const uint4*>(kr + k);
                        mma884(S, a.x, a.y, b.x, b.y);
                        mma884(S, a.z, a.w, b.z, b.w);
                    }
                    // Online softmax across 32 keys (row_lo = S[0,1,4,5], row_hi = S[2,3,6,7])
                    const int idx_map[2][4] = { {0, 1, 4, 5}, {2, 3, 6, 7} };
                    float alpha[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float mx = -INFINITY;
                        float sv[4];
#pragma unroll
                        for (int qk = 0; qk < 4; ++qk) {
                            const int kp = kt + c4[qk];
                            const bool live = ok_r[i] && kp >= lo_r[i] && kp <= pos_r[i] && kp >= s_lo && kp <= s_hi;
                            const int d = pos_r[i] - kp;
                            const float bias = (live && d < kExtent) ? bf(tab[prow_r[i] * kExtent + d]) : 0.0f;
                            sv[qk] = live ? (S[idx_map[i][qk]] + bias) * kLog2e : -INFINITY;
                            mx = fmaxf(mx, sv[qk]);
                        }
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                        const float mn = fmaxf(m_cur[i], mx);
                        const float mu = (mn == -INFINITY) ? 0.0f : mn;
                        alpha[i] = exp2f(m_cur[i] - mu);
                        m_cur[i] = mn;
                        float l_add = 0.0f;
                        const int rloc = warp * 8 + (i == 0 ? r_lo : r_hi);
#pragma unroll
                        for (int qk = 0; qk < 4; ++qk) {
                            const float pv = (sv[qk] == -INFINITY) ? 0.0f : exp2f(sv[qk] - mu);
                            l_add += pv;
                            sP[rloc * 32 + c4[qk]] = __float2half_rn(pv);
                        }
                        l_add += __shfl_xor_sync(0xffffffffu, l_add, 2);
                        l_add += __shfl_xor_sync(0xffffffffu, l_add, 4);
                        l_add += __shfl_xor_sync(0xffffffffu, l_add, 8);
                        l_cur[i] = l_cur[i] * alpha[i] + l_add;
                    }
#pragma unroll
                    for (int db = 0; db < 4; ++db) {
                        O[db][0] *= alpha[0]; O[db][1] *= alpha[0]; O[db][4] *= alpha[0]; O[db][5] *= alpha[0];
                        O[db][2] *= alpha[1]; O[db][3] *= alpha[1]; O[db][6] *= alpha[1]; O[db][7] *= alpha[1];
                    }
                    __syncwarp();
                    const __half* pr = sP + (warp * 8 + r8) * 32;
                    const int d32 = qp * 8 + r8;
#pragma unroll 1
                    for (int k4 = 0; k4 < 32; k4 += 4) {
                        const uint2 a = *reinterpret_cast<const uint2*>(pr + k4);
#pragma unroll
                        for (int db = 0; db < 4; ++db) {
                            const int dc = db * 32 + d32;
                            const uint2 b = *reinterpret_cast<const uint2*>(sV_T + dc * 40 + k4);
                            mma884(O[db], a.x, a.y, b.x, b.y);
                        }
                    }
                }
                __syncthreads();
            }

            if constexpr (FOLD) {
                if (busy) {
                    for (int i = 0; i < 2; ++i) {
                        if (!ok_r[i] || s_lo > pos_r[i]) continue;
                        float a, b;
                        fold(M[i], L[i], m_cur[i], l_cur[i], a, b);
                        if (i == 0) {
#pragma unroll
                            for (int db = 0; db < 4; ++db) {
                                O_fold[db][0] = scaled(O_fold[db][0], a, O[db][0], b);
                                O_fold[db][1] = scaled(O_fold[db][1], a, O[db][1], b);
                                O_fold[db][4] = scaled(O_fold[db][4], a, O[db][4], b);
                                O_fold[db][5] = scaled(O_fold[db][5], a, O[db][5], b);
                            }
                        } else {
#pragma unroll
                            for (int db = 0; db < 4; ++db) {
                                O_fold[db][2] = scaled(O_fold[db][2], a, O[db][2], b);
                                O_fold[db][3] = scaled(O_fold[db][3], a, O[db][3], b);
                                O_fold[db][6] = scaled(O_fold[db][6], a, O[db][6], b);
                                O_fold[db][7] = scaled(O_fold[db][7], a, O[db][7], b);
                            }
                        }
                    }
                }
            }
        }

        if (busy) {
            for (int i = 0; i < 2; ++i) {
                if (!ok_r[i] || c < lo_r[i] / chunk || c > pos_r[i] / chunk || b_lo > pos_r[i]) continue;
                const size_t at = split ? prow_r[i] * chunks + (c - c0) * subs + sub
                                        : prow_r[i] * chunks + (c - (window > 0 ? lo_r[i] / chunk : c0));
                if (qp == 0 && (lane & 2) == 0) part_ml[at] = FOLD ? make_float2(M[i], L[i]) : make_float2(m_cur[i], l_cur[i]);
                float* dst = part_o + at * kDim;
#pragma unroll
                for (int db = 0; db < 4; ++db) {
                    const float v0 = FOLD ? O_fold[FOLD ? db : 0][i == 0 ? 0 : 2] : O[db][i == 0 ? 0 : 2];
                    const float v1 = FOLD ? O_fold[FOLD ? db : 0][i == 0 ? 1 : 3] : O[db][i == 0 ? 1 : 3];
                    const float v4 = FOLD ? O_fold[FOLD ? db : 0][i == 0 ? 4 : 6] : O[db][i == 0 ? 4 : 6];
                    const float v5 = FOLD ? O_fold[FOLD ? db : 0][i == 0 ? 5 : 7] : O[db][i == 0 ? 5 : 7];
                    dst[db * 32 + c4[0]] = v0;
                    dst[db * 32 + c4[1]] = v1;
                    dst[db * 32 + c4[2]] = v4;
                    dst[db * 32 + c4[3]] = v5;
                }
            }
        }
        __syncthreads();
    }
    return;
#else
    const int2 tile = tiles[blockIdx.x];
    const Seg s = segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = window > 0 ? max(0, s.p0 + m0 / group - window + 1) : 0;
    const int subs = chunk / kSub;
    const int kvh = blockIdx.y;
    // sliding layers count chunks from the tile's first key and store them from each row's first chunk
    int c, sub = 0;
    if (split) {
        c = c0 + static_cast<int>(blockIdx.z) / subs;
        sub = static_cast<int>(blockIdx.z) % subs;
    } else {
        c = (window > 0 ? tile_lo / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool busy = m0 + warp * 16 < total;  // a warp past the tile's pairs only loads keys
    int mr[2], pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        mr[i] = m0 + warp * 16 + g + i * 8;
        ok[i] = mr[i] < total;
        const int lr = ok[i] ? mr[i] / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = window > 0 ? max(0, pos[i] - window + 1) : 0;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr[i] % group : 0);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    float acc[16][4];
    float m[2], l[2];
    float O[FOLD ? 16 : 1][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    if (FOLD)
        for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int step = FOLD ? kSub : b_hi - b_lo + 1;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.0f;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        for (int kt = k_lo & ~(kKeys - 1); kt <= k_hi; kt += kKeys) {
            __syncthreads();
            const size_t slot0 = static_cast<size_t>(kt % ring);
            for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
                const int key = e >> 4, col = (e & 15) * 8;
                const int kp = kt + key;
#if __CUDA_ARCH__ == 1200
                const bool live = kp >= k_lo && kp <= k_hi;
                const size_t at = live ? head_base + (slot0 + key) * kDim + col : head_base;
                tf_common::cp16z(ks + key * kPad + col, kc + at, live);
                tf_common::cp16z(vs + key * kPad + col, vc + at, live);
#else
                uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (kp >= k_lo && kp <= k_hi) {
                    const size_t at = head_base + (slot0 + key) * kDim + col;
                    kv = *reinterpret_cast<const uint4*>(kc + at);
                    vv = *reinterpret_cast<const uint4*>(vc + at);
                }
                *reinterpret_cast<uint4*>(ks + key * kPad + col) = kv;
                *reinterpret_cast<uint4*>(vs + key * kPad + col) = vv;
#endif
            }
#if __CUDA_ARCH__ == 1200
            // Each warp waits for its copies before the block shares the K/V tile.
            tf_common::cp_commit();
            tf_common::cp_wait<0>();
#endif
            __syncthreads();
            if (!busy) continue;
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                const uint16_t* krow = ks + (8 * j + g) * kPad + 2 * t;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const int kp = kt + 8 * j + 2 * t + (e & 1);
                    const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                    const int d = pos[i] - kp;
                    const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                    sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                    mx[i] = fmaxf(mx[i], sc[j][e]);
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint16_t p[8][4];
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[j][e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[j][e]);
                }
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pack(p[2 * u][0], p[2 * u][1]), a1 = pack(p[2 * u][2], p[2 * u][3]);
                const uint32_t a2 = pack(p[2 * u + 1][0], p[2 * u + 1][1]);
                const uint32_t a3 = pack(p[2 * u + 1][2], p[2 * u + 1][3]);
                const uint16_t* v0 = vs + (16 * u + 2 * t) * kPad + g;
                for (int n = 0; n < 16; ++n) {
                    const uint16_t* vp = v0 + 8 * n;
                    const uint32_t b0 = pack(vp[0], vp[kPad]);
                    const uint32_t b1 = pack(vp[8 * kPad], vp[9 * kPad]);
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
        if (FOLD) {
            for (int i = 0; i < 2; ++i) {
                if (!ok[i] || s_lo > pos[i]) continue;  // the merge folds a row's sub-chunks up to its own
                float a, b;
                fold(M[i], L[i], m[i], l[i], a, b);
                for (int n = 0; n < 16; ++n) {
                    O[n][2 * i] = scaled(O[n][2 * i], a, acc[n][2 * i], b);
                    O[n][2 * i + 1] = scaled(O[n][2 * i + 1], a, acc[n][2 * i + 1], b);
                }
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        // a chunk outside the row's keys stores nothing: its slot is a neighbour (row, head)'s (kernels.partialSlot)
        if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk || b_lo > pos[i]) continue;
        const size_t at = split ? prow[i] * chunks + (c - c0) * subs + sub
                                : prow[i] * chunks + (c - (window > 0 ? lo[i] / chunk : c0));
        if (t == 0) part_ml[at] = FOLD ? make_float2(M[i], L[i]) : make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) {
            const float x = FOLD ? O[FOLD ? n : 0][2 * i] : acc[n][2 * i];
            const float y = FOLD ? O[FOLD ? n : 0][2 * i + 1] : acc[n][2 * i + 1];
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(x, y);
        }
    }
#endif
}

}  // namespace ink2

// Sliding layers (a chunk a block) and split global calls (a sub-chunk a block, `chunks` partials a row and head).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                 const uint16_t* __restrict__ tab, const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                 float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                 int window, int chunk, int c0, int chunks, float scale, int split) {
    using namespace ink2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __shared__ __align__(16) uint16_t sm[32 * 136 * 2 + 128 * 40 + 32 * 32]; // 29.0 KiB -> 3 CTAs/SM!
    attnTile<false>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks,
                    scale, split, sm, sm);
#else
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<false>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks,
                    scale, split, ks, vs);
#endif
}

// Global layers a chunk a block, its sub-chunks folded in order (prompt calls: no partial a sub-chunk).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                      const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                      const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                      int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale) {
    using namespace ink2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __shared__ __align__(16) uint16_t sm[32 * 136 * 2 + 128 * 40 + 32 * 32]; // 29.0 KiB -> 3 CTAs/SM!
    attnTile<true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks, scale,
                   0, sm, sm);
#else
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks, scale,
                   0, ks, vs);
#endif
}

// Per (row, head): its chunks folded in order (subs > 1: each from its sub-chunks first), the sink, then the gate.
extern "C" __global__ void tf_ink2_merge(const float* __restrict__ part_o, const float2* __restrict__ part_ml,
                                         const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
                                         const int* __restrict__ rpos, uint16_t* __restrict__ out, int heads,
                                         int window, int chunk, int c0, int chunks, int subs) {
    using namespace ink2;
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / heads), d = threadIdx.x;
    const int pos = rpos[row];
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int c = lo / chunk; c <= pos / chunk; ++c) {
        float2 ml;
        float po;
        if (subs > 1) {
            float M = -INFINITY, L = 0.0f, O = 0.0f;
            const int last = min(subs - 1, (pos - c * chunk) / kSub);
            for (int u = 0; u <= last; ++u) {
                const size_t at = rh * chunks + (c - c0) * subs + u;
                const float2 sm = part_ml[at];
                float a, b;
                fold(M, L, sm.x, sm.y, a, b);
                O = scaled(O, a, part_o[at * kDim + d], b);
            }
            ml = make_float2(M, L);
            po = O;
        } else {
            const size_t at = rh * chunks + (c - (window > 0 ? lo / chunk : c0));
            ml = part_ml[at];
            po = part_o[at * kDim + d];
        }
        const float mn = fmaxf(mm, ml.x);
        const float a = exp2f(mm - mn), b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = o * a + po * b;
        mm = mn;
    }
    const float sk = bf(sink[rh]) * kLog2e;
    const float mf = fmaxf(mm, sk);
    const float a = exp2f(mm - mf);
    const float y = o * a / (ll * a + exp2f(sk - mf));
    const float gv = bf(gate[rh * kDim + d]);
    out[rh * kDim + d] = tobf(y * (1.0f / (1.0f + expf(-gv))));
}

#include "attention_slide_v2.cuh"

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_slide_v2(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                          const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                          const Seg* __restrict__ segs, const int2* __restrict__ tiles, float* __restrict__ part_o,
                          float2* __restrict__ part_ml, int heads, int kv_heads, int ring, int window, int chunk,
                          int chunks, float scale) {
    ink2::attnSlideV2(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk, chunks,
                      scale);
}
