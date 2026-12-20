// Opt-in native CUDA streaming top-k indexer (H=32, D=128, RB=4, K=512; inside namespace dsv41_attn; 87,296 B SMEM).
#pragma once

constexpr int ST_NT = 512;
constexpr int ST_RB = 4;
constexpr int ST_H = 32;
constexpr int ST_D = 128;
constexpr int ST_IKB = 132;
constexpr int ST_BT = 128;
constexpr int ST_K = 512;
constexpr int ST_CAP = 1024;
constexpr long long ST_KEY_NONE = static_cast<long long>(1ull << 63);

constexpr uint32_t ST_SM_IKBF = 0;                   // [128, 128] bf16 swizzled (also QI load in prologue) 32,768
constexpr uint32_t ST_SM_IK8 = 0;                    // [128, 128] e4m3 swizzled (sm_89+; aliases QI8)      16,384
constexpr uint32_t ST_SM_IKSC = ST_SM_IK8 + 16384;   // [128] fp32 key scales (sm_89+)                         512
constexpr uint32_t ST_SM_IKRAW = ST_SM_IKBF + 32768; // [128, 132] u8 raw e4m3+fp32 key rows (cp.async)     16,896
constexpr uint32_t ST_SM_S = ST_SM_IKRAW + 16896;    // [4][2][128] fp32 partial scores (aliases hist[4][256]) 4,096
constexpr uint32_t ST_SM_BUFS = ST_SM_S + 4096;      // [4][1024] u32 order-preserving score keys (hi 32)   16,384
constexpr uint32_t ST_SM_BUFP = ST_SM_BUFS + 16384;  // [4][1024] u32 tie-break position keys (lo 32)       16,384
constexpr uint32_t ST_SM_W = ST_SM_BUFP + 16384;     // [4][32] fp32 pre-scaled head weights                   512
constexpr uint32_t ST_SM_META = ST_SM_W + 512;       // [4][16] u32 per-row scan and radix broadcast           256
constexpr uint32_t ST_SMEM = ST_SM_META + 256;       // 87,296 B (<= 101,376 B on sm_120/sm_121)
static_assert(ST_SM_IKSC + 512u <= ST_SM_IKRAW, "attn_pf_stream e4m3 stage overlaps raw buffer");
static_assert(ST_SMEM == 87296u && ST_SMEM <= 101376u, "attn_pf_stream shared memory exceeds limit");
static_assert((ST_SMEM & 127u) == 0u, "attn_pf_stream shared memory alignment");

struct StreamArgs {
    const uint16_t* qi;
    const float* w;
    const uint8_t* ik;
    const int* pos;
    const int* pt;
    long long* buf;
    long long w_stride;
    int R;
    int nsplit;
    int psh;
    int split_keys;
    int ratio;
    int _pad;
};
static_assert(sizeof(StreamArgs) == 80, "StreamArgs ABI size");

__device__ __forceinline__ uint32_t st_swz128(int r, int c) { return static_cast<uint32_t>((r * 16 + (c ^ (r & 7))) << 4); }
__device__ __forceinline__ uint32_t st_swz128b(int r, int c) { return static_cast<uint32_t>((r * 8 + (c ^ (r & 7))) << 4); }

__device__ __forceinline__ float2 st_lds2f(uint32_t a) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a));
    return v;
}

__device__ __forceinline__ void st_bar(int r) {
    if (r == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
    else if (r == 1) asm volatile("bar.sync 2, 128;" ::: "memory");
    else if (r == 2) asm volatile("bar.sync 3, 128;" ::: "memory");
    else asm volatile("bar.sync 4, 128;" ::: "memory");
}

__device__ __forceinline__ void st_sm_inc(uint32_t addr) {
    asm volatile("red.shared.add.u32 [%0], 1;" :: "r"(addr) : "memory");
}

__device__ __forceinline__ uint32_t st_scan128(uint32_t meta, int r, int rtid, uint32_t val, uint32_t& total) {
    const int rw = rtid >> 5, rl = rtid & 31;
    uint32_t x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t y = __shfl_up_sync(FULL, x, off);
        if (rl >= off) x += y;
    }
    if (rl == 31) pf_sts32(meta + static_cast<uint32_t>(rw * 4), x);
    st_bar(r);
    const uint32_t w0 = pf_lds32(meta);
    const uint32_t w1 = pf_lds32(meta + 4u);
    const uint32_t w2 = pf_lds32(meta + 8u);
    const uint32_t w3 = pf_lds32(meta + 12u);
    total = w0 + w1 + w2 + w3;
    const uint32_t woff = (rw == 0) ? 0u : (rw == 1 ? w0 : (rw == 2 ? (w0 + w1) : (w0 + w1 + w2)));
    st_bar(r);
    return woff + x - val;
}

__device__ __forceinline__ void st_radix_pick(uint32_t hist, uint32_t meta, int r, int rtid, uint32_t need,
                                              uint32_t& digit_out, uint32_t& rem_out, bool& exact_out) {
    const uint32_t d0 = static_cast<uint32_t>(255 - 2 * rtid);
    const uint32_t d1 = d0 - 1u;
    const uint32_t h0 = pf_lds32(hist + d0 * 4u);
    const uint32_t h1 = pf_lds32(hist + d1 * 4u);
    uint32_t tot = 0u;
    const uint32_t prev = st_scan128(meta, r, rtid, h0 + h1, tot);
    if (prev < need && prev + h0 >= need) {
        const uint32_t rem = need - prev;
        pf_sts32(meta + 16u, d0);
        pf_sts32(meta + 20u, rem);
        pf_sts32(meta + 24u, h0 == rem ? 1u : 0u);
    } else if (prev + h0 < need && prev + h0 + h1 >= need) {
        const uint32_t rem = need - (prev + h0);
        pf_sts32(meta + 16u, d1);
        pf_sts32(meta + 20u, rem);
        pf_sts32(meta + 24u, h1 == rem ? 1u : 0u);
    }
    st_bar(r);
    digit_out = pf_lds32(meta + 16u);
    rem_out = pf_lds32(meta + 20u);
    exact_out = pf_lds32(meta + 24u) != 0u;
}

__device__ __forceinline__ void st_score_key(float s, uint32_t j, uint32_t& us, uint32_t& up) {
    int b = __float_as_int(s);
    if (s == 0.0f) b = 0;
    if (s != s) b = 0x7FC00000;
    if (b < 0) b ^= 0x7FFFFFFF;
    us = static_cast<uint32_t>(b) ^ 0x80000000u;
    up = 0x7FFFFFFFu - j;
}

__device__ __forceinline__ bool st_gt(uint32_t as, uint32_t ap, uint32_t bs, uint32_t bp) {
    return (as > bs) || (as == bs && ap > bp);
}

__device__ __forceinline__ void st_issue_cp(const StreamArgs& a, uint8_t* sm_u8, uint32_t sm_base, int t0, int hi) {
    const int ft = pf_ftid();
    const bool full = (t0 + ST_BT <= hi);
    const bool bulk = full && (a.psh == 0 || a.psh >= 7) && ((reinterpret_cast<uintptr_t>(a.ik) & 15u) == 0u);
    if (bulk) {
        const long long p0 = a.psh > 0
                                 ? (static_cast<long long>(a.pt[t0 >> a.psh]) << a.psh) + (t0 & ((1 << a.psh) - 1))
                                 : static_cast<long long>(t0);
        const uint8_t* src = a.ik + p0 * ST_IKB;
        const uint32_t dst = sm_base + ST_SM_IKRAW;
        tf_common::cp16z(dst + static_cast<uint32_t>(ft * 16), src + ft * 16, true);
        tf_common::cp16z(dst + static_cast<uint32_t>((ft + 512) * 16), src + (ft + 512) * 16, true);
        if (ft < 32) tf_common::cp16z(dst + static_cast<uint32_t>((ft + 1024) * 16), src + (ft + 1024) * 16, true);
        return;
    }
#pragma unroll 1
    for (int i = ft; i < ST_BT * (ST_IKB / 4); i += ST_NT) {
        const int key = i / 33;
        const int w = i - key * 33;
        const int j = t0 + key;
        if (j < hi) {
            const long long phys = a.psh > 0
                                       ? (static_cast<long long>(a.pt[j >> a.psh]) << a.psh) + (j & ((1 << a.psh) - 1))
                                       : static_cast<long long>(j);
            tf_common::cp4(sm_u8 + ST_SM_IKRAW + i * 4, a.ik + phys * ST_IKB + w * 4);
        } else {
            pf_sts32(sm_base + ST_SM_IKRAW + static_cast<uint32_t>(i * 4), 0u);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Repack [128, 132] u8 raw e4m3+fp32 rows into swizzled [128, 128] e4m3 + [128] fp32 scales (bank-conflict free).
__device__ __forceinline__ void st_pack_ik(uint32_t sm_base) {
    const int ft = pf_ftid();
    const int k_grp = ft >> 7, c_grp = (ft >> 5) & 3, kl = ft & 31;
    const int key = k_grp * 32 + kl;
    const uint32_t raw_row = sm_base + ST_SM_IKRAW + static_cast<uint32_t>(key * ST_IKB);
    const uint32_t base = raw_row + static_cast<uint32_t>(c_grp * 32);
    const uint4 v0 = make_uint4(pf_lds32(base), pf_lds32(base + 4u), pf_lds32(base + 8u), pf_lds32(base + 12u));
    const uint4 v1 = make_uint4(pf_lds32(base + 16u), pf_lds32(base + 20u), pf_lds32(base + 24u), pf_lds32(base + 28u));
    pf_sts128(sm_base + ST_SM_IK8 + st_swz128b(key, c_grp * 2), v0);
    pf_sts128(sm_base + ST_SM_IK8 + st_swz128b(key, c_grp * 2 + 1), v1);
    if (c_grp == 0) pf_stsf32(sm_base + ST_SM_IKSC + static_cast<uint32_t>(key * 4), pf_ldsf32(raw_row + 128u));
}
#else
__device__ __forceinline__ void st_dequant_tile(uint32_t sm_base) {
    const int ft = pf_ftid();
    const int k_base = ft >> 3, l8 = ft & 7;
#pragma unroll
    for (int hk = 0; hk < 2; ++hk) {
        const int key = k_base + hk * 64;
        const uint32_t raw_row = sm_base + ST_SM_IKRAW + static_cast<uint32_t>(key * ST_IKB);
        const float sc = pf_ldsf32(raw_row + 128u);
#pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
            const int c = hc * 8 + l8;
            const uint32_t ra = raw_row + static_cast<uint32_t>(c * 8);
            const uint32_t r0 = pf_lds32(ra);
            const uint32_t r1 = pf_lds32(ra + 4u);
            const uint4 out8 = make_uint4(deq2(r0 & 0xffffu, sc, sc), deq2(r0 >> 16, sc, sc),
                                          deq2(r1 & 0xffffu, sc, sc), deq2(r1 >> 16, sc, sc));
            pf_sts128(sm_base + ST_SM_IKBF + st_swz128(key, c), out8);
        }
    }
}
#endif

// Compact row r [0..n) -> [0..512) in place (aliases sm_S[r] as hist[256]); requires uniform n > ST_K.
__device__ __forceinline__ void st_compact(uint32_t sm_base, int r, int rtid, uint32_t& n, uint32_t& thr_s,
                                           uint32_t& thr_p) {
    const uint32_t bs = sm_base + ST_SM_BUFS + static_cast<uint32_t>(r * ST_CAP * 4);
    const uint32_t bp = sm_base + ST_SM_BUFP + static_cast<uint32_t>(r * ST_CAP * 4);
    const uint32_t hist = sm_base + ST_SM_S + static_cast<uint32_t>(r * 1024);
    const uint32_t meta = sm_base + ST_SM_META + static_cast<uint32_t>(r * 64);

    uint32_t pref_s = 0u, mask_s = 0u, need = static_cast<uint32_t>(ST_K);
    bool exact = false;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        pf_sts32(hist + static_cast<uint32_t>(rtid * 4), 0u);
        pf_sts32(hist + static_cast<uint32_t>((rtid + 128) * 4), 0u);
        st_bar(r);
        for (int k = 0; k < 8; ++k) {
            const uint32_t i = static_cast<uint32_t>(k * 128 + rtid);
            if (i < n) {
                const uint32_t u = pf_lds32(bs + i * 4u);
                if ((u & mask_s) == pref_s) st_sm_inc(hist + ((u >> shift) & 255u) * 4u);
            }
        }
        st_bar(r);
        uint32_t d = 0u, rem = 0u;
        st_radix_pick(hist, meta, r, rtid, need, d, rem, exact);
        pref_s |= d << shift;
        mask_s |= 255u << shift;
        need = rem;
        if (exact) break;
    }

    uint32_t pref_p = 0u, mask_p = 0u;
    if (!exact) {
#pragma unroll 1
        for (int shift = 24; shift >= 0; shift -= 8) {
            pf_sts32(hist + static_cast<uint32_t>(rtid * 4), 0u);
            pf_sts32(hist + static_cast<uint32_t>((rtid + 128) * 4), 0u);
            st_bar(r);
            for (int k = 0; k < 8; ++k) {
                const uint32_t i = static_cast<uint32_t>(k * 128 + rtid);
                if (i < n && pf_lds32(bs + i * 4u) == pref_s) {
                    const uint32_t p = pf_lds32(bp + i * 4u);
                    if ((p & mask_p) == pref_p) st_sm_inc(hist + ((p >> shift) & 255u) * 4u);
                }
            }
            st_bar(r);
            uint32_t d = 0u, rem = 0u;
            bool ex_p = false;
            st_radix_pick(hist, meta, r, rtid, need, d, rem, ex_p);
            pref_p |= d << shift;
            mask_p |= 255u << shift;
            need = rem;
            if (ex_p) break;
        }
    }

    // Load into registers (dots is dead) before overwriting sm_bufs/sm_bufp[0..512) in place.
    uint32_t us[8], up[8];
    uint32_t kmask = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t i = static_cast<uint32_t>(k * 128 + rtid);
        if (i < n) {
            const uint32_t u = pf_lds32(bs + i * 4u);
            const uint32_t p = pf_lds32(bp + i * 4u);
            us[k] = u;
            up[k] = p;
            if ((u > pref_s) || (u == pref_s && p >= pref_p)) kmask |= 1u << k;
        } else {
            us[k] = 0u;
            up[k] = 0u;
        }
    }
    uint32_t tot = 0u;
    uint32_t dst = st_scan128(meta, r, rtid, static_cast<uint32_t>(__popc(kmask)), tot);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if ((kmask >> k) & 1u) {
            pf_sts32(bs + dst * 4u, us[k]);
            pf_sts32(bp + dst * 4u, up[k]);
            ++dst;
        }
    }
    st_bar(r);
    n = static_cast<uint32_t>(ST_K);
    thr_s = pref_s;
    thr_p = pref_p;
}

__device__ __forceinline__ void stream_topk_body(StreamArgs a) {
    extern __shared__ __align__(16) uint4 sm_raw[];
    uint8_t* sm_u8 = reinterpret_cast<uint8_t*>(sm_raw);
    const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm_raw));
    const int r0 = static_cast<int>(blockIdx.x) * ST_RB;
    const int c = static_cast<int>(blockIdx.y);
    const int q0 = a.pos[0] + r0;
    const int lo = static_cast<int>(static_cast<long long>(c) * a.split_keys);
    const int split_end = lo + a.split_keys;
    const int h0 = min(split_end, (q0 + 1) / a.ratio);
    const int h1 = (r0 + 1 < a.R) ? min(split_end, (q0 + 2) / a.ratio) : lo;
    const int h2 = (r0 + 2 < a.R) ? min(split_end, (q0 + 3) / a.ratio) : lo;
    const int h3 = (r0 + 3 < a.R) ? min(split_end, (q0 + 4) / a.ratio) : lo;
    const int hi = max(max(h0, h1), max(h2, h3));

    if (hi > lo) {
        st_issue_cp(a, sm_u8, sm_base, lo, hi);
        tf_common::cp_commit();
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qf[4][4];
    if (hi > lo) {
        const uint64_t evict_pol = tf_common::l2_evict_first_policy();
        const int ft = pf_ftid();
        const int r_in = ft >> 4, cc = ft & 15;
        const float ws = __int_as_float(0x3E3504F3); // 1 / sqrt(32)
        const float ds = __int_as_float(0x3DB504F3); // 1 / sqrt(128)
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int mr = blk * 32 + r_in;
            const int rg = min(r0 + (mr >> 5), a.R - 1);
            const uint4* q4 = reinterpret_cast<const uint4*>(
                a.qi + (static_cast<long long>(rg) * ST_H + (mr & 31)) * ST_D);
            const uint4 u = tf_common::ld_global_l2(q4 + cc, evict_pol);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, off));
            const float q_sc = __fdiv_rn(fmaxf(amax, 1e-12f), 448.0f);
            const float q_inv = __frcp_rn(q_sc);
            const uint32_t q0 = pf_e4m3x4(__fmul_rn(f0.x, q_inv), __fmul_rn(f0.y, q_inv),
                                          __fmul_rn(f1.x, q_inv), __fmul_rn(f1.y, q_inv));
            const uint32_t q1 = pf_e4m3x4(__fmul_rn(f2.x, q_inv), __fmul_rn(f2.y, q_inv),
                                          __fmul_rn(f3.x, q_inv), __fmul_rn(f3.y, q_inv));
            pf_sts64(sm_base + ST_SM_IK8 + st_swz128b(mr, cc >> 1) + static_cast<uint32_t>((cc & 1) * 8),
                     make_uint2(q0, q1));
            if (cc == 0) {
                const float wv = a.w[static_cast<long long>(rg) * a.w_stride + (mr & 31)];
                pf_stsf32(sm_base + ST_SM_W + static_cast<uint32_t>(mr * 4),
                          __fmul_rn(__fmul_rn(wv, ws), __fmul_rn(q_sc, ds)));
            }
        }
        __syncthreads();
        const int fw = ft >> 5, fl = ft & 31;
        const int wm = fw >> 1;
        const int qr = 16 * wm + ((fl >> 3) & 1) * 8 + (fl & 7);
        const int q_sub = fl >> 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            qmm_frag::ldmatrix4(qf[s], sm_base + ST_SM_IK8 + st_swz128b(qr, s * 2 + q_sub));
        }
        tf_common::cp_wait<0>();
        asm volatile("" ::: "memory");
        __syncthreads();
        st_pack_ik(sm_base);
        __syncthreads();
    }
#else
    uint32_t qf[8][4];
    if (hi > lo) {
        const uint64_t evict_pol = tf_common::l2_evict_first_policy();
        const int ft = pf_ftid();
        const int r_in = ft >> 4, cc = ft & 15;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int mr = blk * 32 + r_in;
            const int rg = min(r0 + (mr >> 5), a.R - 1);
            const uint4* q4 = reinterpret_cast<const uint4*>(
                a.qi + (static_cast<long long>(rg) * ST_H + (mr & 31)) * ST_D);
            pf_sts128(sm_base + ST_SM_IKBF + st_swz128(mr, cc), tf_common::ld_global_l2(q4 + cc, evict_pol));
        }
        if (ft < ST_RB * ST_H) {
            const int rg = min(r0 + (ft >> 5), a.R - 1);
            const float ws = __int_as_float(0x3E3504F3); // 1 / sqrt(32)
            pf_stsf32(sm_base + ST_SM_W + static_cast<uint32_t>(ft * 4),
                      __fmul_rn(a.w[static_cast<long long>(rg) * a.w_stride + (ft & 31)], ws));
        }
        __syncthreads();
        const int fw = ft >> 5, fl = ft & 31;
        const int wm = fw >> 1;
        const int qr = 16 * wm + ((fl >> 3) & 1) * 8 + (fl & 7);
        const int q_sub = fl >> 4;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            qmm_frag::ldmatrix4(qf[s], sm_base + ST_SM_IKBF + st_swz128(qr, s * 2 + q_sub));
        }
        tf_common::cp_wait<0>();
        asm volatile("" ::: "memory");
        __syncthreads();
        st_dequant_tile(sm_base);
        __syncthreads();
    }
#endif

    uint32_t n = 0u, thr_s = 0u, thr_p = 0u;
    const int my_r = pf_ftid() >> 7;
    const int my_hi = (my_r == 0) ? h0 : (my_r == 1 ? h1 : (my_r == 2 ? h2 : h3));
    const bool my_live = (r0 + my_r < a.R);

#pragma unroll 1
    for (int t0 = lo; t0 < hi; t0 += ST_BT) {
        const bool has_nxt = (t0 + ST_BT < hi);
        if (has_nxt) {
            st_issue_cp(a, sm_u8, sm_base, t0 + ST_BT, hi);
            tf_common::cp_commit();
        }
        {
            const int ft = pf_ftid(), fw = ft >> 5, fl = ft & 31;
            const int wn = fw & 1;
            const int kr_lo = (fl >> 4) * 8 + (fl & 7);
            const int k_sub = (fl >> 3) & 1;
            float dots[8][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t kb[4];
                qmm_frag::ldmatrix4(kb, sm_base + ST_SM_IK8 + st_swz128b(wn * 64 + kr_lo, s * 2 + k_sub));
#pragma unroll
                for (int nblk = 0; nblk < 4; ++nblk) {
                    uint32_t kn[4];
                    if (nblk + 1 < 4) {
                        qmm_frag::ldmatrix4(
                            kn, sm_base + ST_SM_IK8 + st_swz128b(wn * 64 + (nblk + 1) * 16 + kr_lo, s * 2 + k_sub));
                    }
                    if (s == 0) {
                        tf_common::mma0_e4m3(dots[2 * nblk], qf[s], kb[0], kb[1]);
                        tf_common::mma0_e4m3(dots[2 * nblk + 1], qf[s], kb[2], kb[3]);
                    } else {
                        tf_common::mma_e4m3(dots[2 * nblk], qf[s], kb[0], kb[1]);
                        tf_common::mma_e4m3(dots[2 * nblk + 1], qf[s], kb[2], kb[3]);
                    }
                    if (nblk + 1 < 4) {
                        kb[0] = kn[0]; kb[1] = kn[1]; kb[2] = kn[2]; kb[3] = kn[3];
                    }
                }
            }
#else
#pragma unroll
            for (int s = 0; s < 8; ++s) {
#pragma unroll
                for (int nblk = 0; nblk < 4; ++nblk) {
                    uint32_t kb[4];
                    qmm_frag::ldmatrix4(kb, sm_base + ST_SM_IKBF + st_swz128(wn * 64 + nblk * 16 + kr_lo, s * 2 + k_sub));
                    if (s == 0) {
                        qmm_frag::mma0(dots[2 * nblk], qf[s], kb[0], kb[1]);
                        qmm_frag::mma0(dots[2 * nblk + 1], qf[s], kb[2], kb[3]);
                    } else {
                        qmm_frag::mma(dots[2 * nblk], qf[s], kb[0], kb[1]);
                        qmm_frag::mma(dots[2 * nblk + 1], qf[s], kb[2], kb[3]);
                    }
                }
            }
#endif
            const int wm = fw >> 1, rr = wm >> 1, hh = wm & 1;
            const int g = fl >> 2, tq = fl & 3;
            const float w0 = pf_ldsf32(sm_base + ST_SM_W + static_cast<uint32_t>((rr * 32 + hh * 16 + g) * 4));
            const float w1 = pf_ldsf32(sm_base + ST_SM_W + static_cast<uint32_t>((rr * 32 + hh * 16 + g + 8) * 4));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t ks_base = sm_base + ST_SM_IKSC + static_cast<uint32_t>((wn * 64 + 2 * tq) * 4);
#else
            const float sc = __int_as_float(0x3DB504F3); // 1 / sqrt(128)
#endif
            const uint32_t s_row = sm_base + ST_SM_S + static_cast<uint32_t>((rr * 2 + hh) * 512 + (wn * 64 + 2 * tq) * 4);
#pragma unroll
            for (int n8 = 0; n8 < 8; ++n8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const float2 ks = st_lds2f(ks_base + static_cast<uint32_t>(n8 * 32));
                const float sc0 = ks.x, sc1 = ks.y;
#else
                const float sc0 = sc, sc1 = sc;
#endif
                float v0 = __fadd_rn(__fmul_rn(w0, fmaxf(__fmul_rn(dots[n8][0], sc0), 0.0f)),
                                     __fmul_rn(w1, fmaxf(__fmul_rn(dots[n8][2], sc0), 0.0f)));
                float v1 = __fadd_rn(__fmul_rn(w0, fmaxf(__fmul_rn(dots[n8][1], sc1), 0.0f)),
                                     __fmul_rn(w1, fmaxf(__fmul_rn(dots[n8][3], sc1), 0.0f)));
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    v0 = __fadd_rn(v0, __shfl_xor_sync(FULL, v0, off));
                    v1 = __fadd_rn(v1, __shfl_xor_sync(FULL, v1, off));
                }
                if (g == 0) {
                    pf_sts64(s_row + static_cast<uint32_t>(n8 * 32),
                             make_uint2(__float_as_uint(v0), __float_as_uint(v1)));
                }
            }
        }
        if (has_nxt) {
            tf_common::cp_wait<0>();
            asm volatile("" ::: "memory");
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        if (has_nxt) st_pack_ik(sm_base);
#else
        if (has_nxt) st_dequant_tile(sm_base);
#endif

        if (my_live) {
            const int ft = pf_ftid(), r = ft >> 7, rtid = ft & 127;
            const int j = t0 + rtid;
            const bool ok = (j < my_hi);
            const uint32_t s_base = sm_base + ST_SM_S + static_cast<uint32_t>(r * 1024 + rtid * 4);
            const float sv = ok ? __fadd_rn(pf_ldsf32(s_base), pf_ldsf32(s_base + 512u)) : -INFINITY;
            uint32_t us = 0u, up = 0u;
            st_score_key(sv, static_cast<uint32_t>(j), us, up);
            const uint32_t meta = sm_base + ST_SM_META + static_cast<uint32_t>(r * 64);
            bool m = ok && st_gt(us, up, thr_s, thr_p);
            uint32_t cnt = 0u;
            uint32_t off = st_scan128(meta, r, rtid, m ? 1u : 0u, cnt);
            if (n + cnt > static_cast<uint32_t>(ST_CAP)) {
                st_compact(sm_base, r, rtid, n, thr_s, thr_p);
                m = ok && st_gt(us, up, thr_s, thr_p);
                off = st_scan128(meta, r, rtid, m ? 1u : 0u, cnt);
            }
            if (cnt > 0u) {
                if (m) {
                    const uint32_t idx = (n + off) * 4u;
                    pf_sts32(sm_base + ST_SM_BUFS + static_cast<uint32_t>(r * ST_CAP * 4) + idx, us);
                    pf_sts32(sm_base + ST_SM_BUFP + static_cast<uint32_t>(r * ST_CAP * 4) + idx, up);
                }
                n += cnt;
            }
        }
        if (has_nxt) __syncthreads();
    }

    if (my_live) {
        const int ft = pf_ftid(), r = ft >> 7, rtid = ft & 127;
        st_bar(r);
        if (n > static_cast<uint32_t>(ST_K)) st_compact(sm_base, r, rtid, n, thr_s, thr_p);
        long long* dst = a.buf + (static_cast<long long>(r0 + r) * a.nsplit + c) * ST_CAP;
        const uint32_t bs = sm_base + ST_SM_BUFS + static_cast<uint32_t>(r * ST_CAP * 4);
        const uint32_t bp = sm_base + ST_SM_BUFP + static_cast<uint32_t>(r * ST_CAP * 4);
        const uint32_t keep_n = n;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t i = static_cast<uint32_t>(k * 128 + rtid);
            if (i < keep_n) {
                const uint32_t u = pf_lds32(bs + i * 4u);
                const uint32_t p = pf_lds32(bp + i * 4u);
                dst[i] = static_cast<long long>((static_cast<unsigned long long>(u ^ 0x80000000u) << 32) |
                                                static_cast<unsigned long long>(p));
            } else {
                dst[i] = ST_KEY_NONE;
            }
        }
    }
}
