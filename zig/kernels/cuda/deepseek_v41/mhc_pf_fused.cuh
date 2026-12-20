// Fused single-pass prefill mHC site+finish and CUDA post-only (clean-room Apache-2.0, inside namespace dsv41_mhc_pf).
#pragma once

namespace fused {

constexpr int BM = 4, NT = 512, POST_NT = 256, NP = BM * 25;
constexpr int NB_PAIR = NB / 2, NB_PSM_K = 17, NB_PSM = NB_PSM_K * 2, NB_TAIL = NB - NB_PSM;
constexpr int XS_PAIR_U4 = 2 * 4 * BM * G8, XS_PAIR_BYTES = XS_PAIR_U4 * 16;
constexpr long long FN_MSTRIDE = 8LL * 4 * D;
static_assert(NB % 2 == 0 && NB_PAIR >= 3 && NB_TAIL == 6, "2-tile pairing and tail split");

struct Lay {
    static constexpr int CS = BM * D * 2, PSM = 3 * NB_PSM * NP * 4, XS_PAIR = XS_PAIR_BYTES;
    static constexpr int PSM_TAIL = 3 * NB_TAIL * NP * 4, SUM0_SM = NP * 4, MX = BM * 32 * 4;
    static constexpr int BYTES = CS + PSM + 2 * XS_PAIR;
};
static_assert(Lay::BYTES == 98144 && Lay::BYTES <= 98752, "site_finish_kernel exceeds contract SMEM");
static_assert(Lay::PSM_TAIL + Lay::SUM0_SM <= Lay::XS_PAIR && Lay::MX <= Lay::XS_PAIR, "epilogue overlays");
static_assert(Lay::CS % 16 == 0 && Lay::PSM % 16 == 0 && Lay::XS_PAIR % 16 == 0, "16B align");

__device__ __forceinline__ int xs_row_off(int p, int s, int rl) { return ((p * 4 + s) * BM + rl) * G8; }
__device__ __forceinline__ int xs_swz(int p, int rl) { return (p << 2) | rl; }
__device__ __forceinline__ void cta_sync() { asm volatile("bar.sync 0;\n" ::: "memory"); }

__device__ __forceinline__ uint4 ld_cs(const void* p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}
__device__ __forceinline__ void st_cs(void* p, const uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint64_t ld_fn_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_fn(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
#else
    (void)pol;
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ float ex2a(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float divf(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ void load8_evict(const void* p, bool bf, uint64_t pol, float (&f)[8]) {
    if (bf) {
        widen8(tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(p), pol), f);
    } else {
        const float4 a = __ldg(reinterpret_cast<const float4*>(p));
        const float4 b = __ldg(reinterpret_cast<const float4*>(p) + 1);
        f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
        f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
    }
}

__device__ __forceinline__ void load_g_sum(const void* g, long long gr, const void* g1, int world,
                                           bool gbf16, uint64_t pol, int r, int col, float (&br)[8]) {
    const char* gp = static_cast<const char*>(g);
    const int gsz = gbf16 ? 2 : 4;
    const long long off = static_cast<long long>(r) * D + col;
    load8_evict(gp + off * gsz, gbf16, pol, br);
    if (g1 != nullptr) {
        float gv[8];
        load8_evict(static_cast<const char*>(g1) + off * gsz, gbf16, pol, gv);
#pragma unroll
        for (int k = 0; k < 8; ++k) br[k] = __fadd_rn(br[k], gv[k]);
    } else {
        for (int rk = 1; rk < world; ++rk) {
            float gv[8];
            load8_evict(gp + (rk * gr + off) * gsz, gbf16, pol, gv);
#pragma unroll
            for (int k = 0; k < 8; ++k) br[k] = __fadd_rn(br[k], gv[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) br[k] = bfr(br[k]);
}

__device__ __forceinline__ void post1_raw(const float* post, const float* comb, int r, int i,
                                          const float (&br)[8], const float (&x)[4][8], float (&y)[8]) {
    const float p = __ldg(post + r * 4 + i);
    const float c0 = __ldg(comb + r * 16 + i), c1 = __ldg(comb + r * 16 + 4 + i);
    const float c2 = __ldg(comb + r * 16 + 8 + i), c3 = __ldg(comb + r * 16 + 12 + i);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float m = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, x[0][k]), __fmul_rn(c1, x[1][k])),
                                            __fmul_rn(c2, x[2][k])), __fmul_rn(c3, x[3][k]));
        y[k] = bfr(__fadd_rn(__fmul_rn(p, br[k]), m));
    }
}

__device__ __forceinline__ float sq_sum_128_swz(const uint4* sr, int swz) {
    float acc = 0.0f;
#pragma unroll 4
    for (int u = 0; u < G8; ++u) {
        float v[8];
        widen8(sr[u ^ swz], v);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc = __fmaf_rn(v[i], v[i], acc);
    }
    return acc;
}

__device__ __forceinline__ void coefs_of(const float* base, const float* scale, float* opre, float* opost,
                                         float* ocomb, float eps, float hc_eps, float post_alpha, int iters,
                                         const float* mx, int r, bool store, int e) {
    const float rinv = tf_common::rms_scale(mx[24], 4 * D, eps);
    const float LOG2E = __int_as_float(0x3FB8AA3B), NLOG2E = __int_as_float(0xBFB8AA3B);
    if (e < 4) {
        const float pl = __fadd_rn(__fmul_rn(__fmul_rn(mx[e], rinv), __ldg(scale + 0)), __ldg(base + e));
        const float ql = __fadd_rn(__fmul_rn(__fmul_rn(mx[4 + e], rinv), __ldg(scale + 1)), __ldg(base + 4 + e));
        const float pre = __fadd_rn(hc_eps, divf(1.0f, __fadd_rn(ex2a(__fmul_rn(pl, NLOG2E)), 1.0f)));
        const float post = __fmul_rn(post_alpha, divf(1.0f, __fadd_rn(ex2a(__fmul_rn(ql, NLOG2E)), 1.0f)));
        if (store) { opre[r * 4 + e] = pre; opost[r * 4 + e] = post; }
    }
    const float cl = __fadd_rn(__fmul_rn(__fmul_rn(mx[8 + e], rinv), __ldg(scale + 2)), __ldg(base + 8 + e));
    float mxv = fmaxf(cl, __shfl_xor_sync(0xffffffffu, cl, 2));
    mxv = fmaxf(mxv, __shfl_xor_sync(0xffffffffu, mxv, 1));
    const float ce = ex2a(__fmul_rn(__fsub_rn(cl, mxv), LOG2E));
    float s = __fadd_rn(ce, __shfl_xor_sync(0xffffffffu, ce, 2));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
    float cm = __fadd_rn(hc_eps, divf(ce, s));
    s = __fadd_rn(cm, __shfl_xor_sync(0xffffffffu, cm, 8));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
    cm = divf(cm, __fadd_rn(hc_eps, s));
    for (int it = 1; it < iters; ++it) {
        s = __fadd_rn(cm, __shfl_xor_sync(0xffffffffu, cm, 2));
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
        cm = divf(cm, __fadd_rn(hc_eps, s));
        s = __fadd_rn(cm, __shfl_xor_sync(0xffffffffu, cm, 8));
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
        cm = divf(cm, __fadd_rn(hc_eps, s));
    }
    if (store) ocomb[r * 16 + e] = cm;
}

__device__ __forceinline__ void post_4streams(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
                                              float b0, float b1, const float (&pw)[4], const float (&cw)[4][4],
                                              uint32_t (&yo)[4]) {
    const float f00 = __uint_as_float(x0 << 16), f01 = __uint_as_float(x0 & 0xffff0000u);
    const float f10 = __uint_as_float(x1 << 16), f11 = __uint_as_float(x1 & 0xffff0000u);
    const float f20 = __uint_as_float(x2 << 16), f21 = __uint_as_float(x2 & 0xffff0000u);
    const float f30 = __uint_as_float(x3 << 16), f31 = __uint_as_float(x3 & 0xffff0000u);
#pragma unroll
    for (int ss = 0; ss < 4; ++ss) {
        const float m0 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(cw[ss][0], f00), __fmul_rn(cw[ss][1], f10)),
                                             __fmul_rn(cw[ss][2], f20)), __fmul_rn(cw[ss][3], f30));
        const float m1 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(cw[ss][0], f01), __fmul_rn(cw[ss][1], f11)),
                                             __fmul_rn(cw[ss][2], f21)), __fmul_rn(cw[ss][3], f31));
        yo[ss] = bfbits(__fadd_rn(__fmul_rn(pw[ss], b0), m0)) | (bfbits(__fadd_rn(__fmul_rn(pw[ss], b1), m1)) << 16);
    }
}

__device__ __forceinline__ uint32_t coll_pair(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
                                              float q0, float q1, float q2, float q3) {
    const float m0 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(q0, __uint_as_float(x0 << 16)),
                                                   __fmul_rn(q1, __uint_as_float(x1 << 16))),
                                         __fmul_rn(q2, __uint_as_float(x2 << 16))),
                               __fmul_rn(q3, __uint_as_float(x3 << 16)));
    const float m1 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(q0, __uint_as_float(x0 & 0xffff0000u)),
                                                   __fmul_rn(q1, __uint_as_float(x1 & 0xffff0000u))),
                                         __fmul_rn(q2, __uint_as_float(x2 & 0xffff0000u))),
                               __fmul_rn(q3, __uint_as_float(x3 & 0xffff0000u)));
    return bfbits(m0) | (bfbits(m1) << 16);
}

__device__ __forceinline__ uint32_t tap_pair(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
    const float s0 = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(x0 << 16), __uint_as_float(x1 << 16)),
                                         __uint_as_float(x2 << 16)), __uint_as_float(x3 << 16));
    const float s1 = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(x0 & 0xffff0000u), __uint_as_float(x1 & 0xffff0000u)),
                                         __uint_as_float(x2 & 0xffff0000u)), __uint_as_float(x3 & 0xffff0000u));
    return bfbits(__fmul_rn(s0, 0.25f)) | (bfbits(__fmul_rn(s1, 0.25f)) << 16);
}

__device__ __forceinline__ uint4 shfl_xor1(uint4 v) {
    return make_uint4(__shfl_xor_sync(0xffffffffu, v.x, 1), __shfl_xor_sync(0xffffffffu, v.y, 1),
                      __shfl_xor_sync(0xffffffffu, v.z, 1), __shfl_xor_sync(0xffffffffu, v.w, 1));
}
__device__ __forceinline__ uint4 sel_u4(bool c, uint4 a, uint4 b) {
    return make_uint4(c ? a.x : b.x, c ? a.y : b.y, c ? a.z : b.z, c ? a.w : b.w);
}
__device__ __forceinline__ void fma_bf16x2(uint32_t v0, uint32_t v1, uint32_t w0, uint32_t w1, uint32_t w2,
                                           float (&acc)[3][2]) {
    const float a00 = __uint_as_float(v0 << 16), a01 = __uint_as_float(v0 & 0xffff0000u);
    const float a10 = __uint_as_float(v1 << 16), a11 = __uint_as_float(v1 & 0xffff0000u);
    const float b00 = __uint_as_float(w0 << 16), b01 = __uint_as_float(w0 & 0xffff0000u);
    const float b10 = __uint_as_float(w1 << 16), b11 = __uint_as_float(w1 & 0xffff0000u);
    const float b20 = __uint_as_float(w2 << 16), b21 = __uint_as_float(w2 & 0xffff0000u);
    acc[0][0] = __fmaf_rn(a00, b00, acc[0][0]); acc[0][1] = __fmaf_rn(a10, b00, acc[0][1]);
    acc[1][0] = __fmaf_rn(a00, b10, acc[1][0]); acc[1][1] = __fmaf_rn(a10, b10, acc[1][1]);
    acc[2][0] = __fmaf_rn(a00, b20, acc[2][0]); acc[2][1] = __fmaf_rn(a10, b20, acc[2][1]);
    acc[0][0] = __fmaf_rn(a01, b01, acc[0][0]); acc[0][1] = __fmaf_rn(a11, b01, acc[0][1]);
    acc[1][0] = __fmaf_rn(a01, b11, acc[1][0]); acc[1][1] = __fmaf_rn(a11, b11, acc[1][1]);
    acc[2][0] = __fmaf_rn(a01, b21, acc[2][0]); acc[2][1] = __fmaf_rn(a11, b21, acc[2][1]);
}
__device__ __forceinline__ void mix_u8(uint4 v0, uint4 v1, uint4 w0, uint4 w1, uint4 w2, float (&acc)[3][2]) {
    fma_bf16x2(v0.x, v1.x, w0.x, w1.x, w2.x, acc); fma_bf16x2(v0.y, v1.y, w0.y, w1.y, w2.y, acc);
    fma_bf16x2(v0.z, v1.z, w0.z, w1.z, w2.z, acc); fma_bf16x2(v0.w, v1.w, w0.w, w1.w, w2.w, acc);
}
__device__ __forceinline__ void sum_g2_f2(uint32_t g0, uint32_t g1, float& b0, float& b1) {
    b0 = bfr(__fadd_rn(__uint_as_float(g0 << 16), __uint_as_float(g1 << 16)));
    b1 = bfr(__fadd_rn(__uint_as_float(g0 & 0xffff0000u), __uint_as_float(g1 & 0xffff0000u)));
}

}  // namespace fused

struct FusedArgs {
    const uint16_t* x; long long xs;
    uint16_t* xout;
    const void* g; long long gr;
    const void* g1;
    const float* post; const float* comb; const float* pre;
    const void* fn;
    const float* base; const float* scale;
    const void* nw;
    uint16_t* out; long long os;
    float* opre; float* opost; float* ocomb;
    uint16_t* tap; long long ts;
    int R, world, gbf16, nwbf16;
    float eps, hc_eps, post_alpha; int iters;
};
static_assert(sizeof(FusedArgs) == 192, "FusedArgs ABI size");

struct PostArgs {
    const uint16_t* x; long long xs;
    uint16_t* xout;
    const void* g; long long gr;
    const void* g1;
    const float* post; const float* comb;
    int R, world, gbf16, _pad;
};
static_assert(sizeof(PostArgs) == 80, "PostArgs ABI size");

namespace fused {

template <bool POST>
__device__ __forceinline__ void load_tile(const FusedArgs& a, bool g_fast, uint64_t pol, bool lok,
                                          long long x_off, long long g_off, uint4 (&xv)[4], uint4& g0v, uint4& g1v) {
    if (!lok) return;
#pragma unroll
    for (int ss = 0; ss < 4; ++ss) xv[ss] = ld_cs(a.x + x_off + ss * D);
    if constexpr (POST) {
        if (g_fast) {
            const uint16_t* g0p = static_cast<const uint16_t*>(a.g) + g_off;
            const uint16_t* g1p = (a.g1 != nullptr) ? (static_cast<const uint16_t*>(a.g1) + g_off) : (g0p + a.gr);
            g0v = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(g0p), pol);
            g1v = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(g1p), pol);
        }
    }
}

template <bool POST>
__device__ __forceinline__ void store_tile(uint4* xs_dst, const FusedArgs& a, bool g_fast, uint64_t pol,
                                           bool lok, int lp, int lrl, int lq, int lr, int col_off,
                                           const uint4 (&xv)[4], uint4 g0v, uint4 g1v) {
    const int swz_q = lq ^ xs_swz(lp, lrl);
    if (lok) {
        if constexpr (POST) {
            float br[8];
            if (g_fast) {
                sum_g2_f2(g0v.x, g1v.x, br[0], br[1]); sum_g2_f2(g0v.y, g1v.y, br[2], br[3]);
                sum_g2_f2(g0v.z, g1v.z, br[4], br[5]); sum_g2_f2(g0v.w, g1v.w, br[6], br[7]);
            } else {
                load_g_sum(a.g, a.gr, a.g1, a.world, a.gbf16 != 0, pol, lr, col_off, br);
            }
            float pw[4], cw[4][4];
#pragma unroll
            for (int ss = 0; ss < 4; ++ss) {
                pw[ss] = __ldg(a.post + lr * 4 + ss);
                cw[ss][0] = __ldg(a.comb + lr * 16 + ss);      cw[ss][1] = __ldg(a.comb + lr * 16 + 4 + ss);
                cw[ss][2] = __ldg(a.comb + lr * 16 + 8 + ss);  cw[ss][3] = __ldg(a.comb + lr * 16 + 12 + ss);
            }
            uint32_t yx[4], yy[4], yz[4], yw[4];
            post_4streams(xv[0].x, xv[1].x, xv[2].x, xv[3].x, br[0], br[1], pw, cw, yx);
            post_4streams(xv[0].y, xv[1].y, xv[2].y, xv[3].y, br[2], br[3], pw, cw, yy);
            post_4streams(xv[0].z, xv[1].z, xv[2].z, xv[3].z, br[4], br[5], pw, cw, yz);
            post_4streams(xv[0].w, xv[1].w, xv[2].w, xv[3].w, br[6], br[7], pw, cw, yw);
            uint16_t* xo = a.xout + static_cast<long long>(lr) * 4 * D + col_off;
#pragma unroll
            for (int ss = 0; ss < 4; ++ss) {
                const uint4 yv = make_uint4(yx[ss], yy[ss], yz[ss], yw[ss]);
                st_cs(xo + ss * D, yv);
                xs_dst[xs_row_off(lp, ss, lrl) + swz_q] = yv;
            }
        } else {
            (void)a; (void)g_fast; (void)pol; (void)lr; (void)col_off; (void)g0v; (void)g1v;
#pragma unroll
            for (int ss = 0; ss < 4; ++ss) xs_dst[xs_row_off(lp, ss, lrl) + swz_q] = xv[ss];
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int ss = 0; ss < 4; ++ss) xs_dst[xs_row_off(lp, ss, lrl) + swz_q] = z;
    }
}

__device__ __forceinline__ void mix_q_step(int q, bool sub0, const uint4* vr0, const uint4* vr1,
                                           int swz0, int swz1, const uint4 (&mine)[3],
                                           uint4& vl0, uint4& vl1, float (&acc)[3][2]) {
    const uint4 p0 = shfl_xor1(mine[0]), p1 = shfl_xor1(mine[1]), p2 = shfl_xor1(mine[2]);
    const uint4 vh0 = vr0[(2 * q + 1) ^ swz0], vh1 = vr1[(2 * q + 1) ^ swz1];
    mix_u8(vl0, vl1, sel_u4(sub0, mine[0], p0), sel_u4(sub0, mine[1], p1), sel_u4(sub0, mine[2], p2), acc);
    if (q + 1 < 8) { vl0 = vr0[(2 * q + 2) ^ swz0]; vl1 = vr1[(2 * q + 2) ^ swz1]; }
    mix_u8(vh0, vh1, sel_u4(sub0, p0, mine[0]), sel_u4(sub0, p1, mine[1]), sel_u4(sub0, p2, mine[2]), acc);
}

__device__ __forceinline__ void copy_3x2(float (&d)[3][2], const float (&s)[3][2]) {
#pragma unroll
    for (int m = 0; m < 3; ++m) { d[m][0] = s[m][0]; d[m][1] = s[m][1]; }
}
__device__ __forceinline__ void store_mix_tail(float* psm_tail, int mj, int mp, int mbk0, int sub,
                                               const float (&t0)[3][2], const float (&t1)[3][2],
                                               const float (&cur)[3][2]) {
    const int base = (mj - 1) * NB_TAIL;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const int mti0 = (mbk0 + m * 8) * BM + sub * 2;
        psm_tail[(base + mp) * NP + mti0] = t0[m][0];      psm_tail[(base + mp) * NP + mti0 + 1] = t0[m][1];
        psm_tail[(base + 2 + mp) * NP + mti0] = t1[m][0];  psm_tail[(base + 2 + mp) * NP + mti0 + 1] = t1[m][1];
        psm_tail[(base + 4 + mp) * NP + mti0] = cur[m][0]; psm_tail[(base + 4 + mp) * NP + mti0 + 1] = cur[m][1];
    }
}

template <bool POST, int COLL, bool TAP>
__device__ __forceinline__ void collapse_item(uint16_t* cs, const uint4* xs_use, const FusedArgs& a,
                                              bool lok, int lp, int lrl, int lq, int lr, int k) {
    const int swz_q = lq ^ xs_swz(lp, lrl);
    const int col = (2 * k + lp) * CB + lq * 8;
    uint4 cp = make_uint4(0u, 0u, 0u, 0u);
    if (lok) {
        const uint4 x0 = xs_use[xs_row_off(lp, 0, lrl) + swz_q];
        if constexpr (COLL == 2 || (POST && TAP)) {
            const uint4 x1 = xs_use[xs_row_off(lp, 1, lrl) + swz_q];
            const uint4 x2 = xs_use[xs_row_off(lp, 2, lrl) + swz_q];
            const uint4 x3 = xs_use[xs_row_off(lp, 3, lrl) + swz_q];
            if constexpr (COLL == 2) {
                const float q0 = __ldg(a.pre + lr * 4 + 0), q1 = __ldg(a.pre + lr * 4 + 1);
                const float q2 = __ldg(a.pre + lr * 4 + 2), q3 = __ldg(a.pre + lr * 4 + 3);
                cp = make_uint4(coll_pair(x0.x, x1.x, x2.x, x3.x, q0, q1, q2, q3),
                                coll_pair(x0.y, x1.y, x2.y, x3.y, q0, q1, q2, q3),
                                coll_pair(x0.z, x1.z, x2.z, x3.z, q0, q1, q2, q3),
                                coll_pair(x0.w, x1.w, x2.w, x3.w, q0, q1, q2, q3));
            } else { cp = x0; }
            if constexpr (POST && TAP) {
                const uint4 tv = make_uint4(tap_pair(x0.x, x1.x, x2.x, x3.x), tap_pair(x0.y, x1.y, x2.y, x3.y),
                                            tap_pair(x0.z, x1.z, x2.z, x3.z), tap_pair(x0.w, x1.w, x2.w, x3.w));
                st_cs(a.tap + static_cast<long long>(lr) * a.ts + col, tv);
            }
        } else { cp = x0; }
    }
    *reinterpret_cast<uint4*>(cs + lrl * D + col) = cp;
}

}  // namespace fused

template <bool POST, int COLL, bool TAP>
__global__ void __launch_bounds__(fused::NT, 1) site_finish_kernel(const FusedArgs a) {
    extern __shared__ __align__(16) unsigned char sm[];
    uint16_t* cs = reinterpret_cast<uint16_t*>(sm);
    float* psm = reinterpret_cast<float*>(sm + fused::Lay::CS);
    uint4* xs_p0 = reinterpret_cast<uint4*>(sm + fused::Lay::CS + fused::Lay::PSM);
    uint4* xs_p1 = xs_p0 + fused::XS_PAIR_U4;
    float* psm_tail = reinterpret_cast<float*>(xs_p0);
    float* sum0_sm = psm_tail + 3 * fused::NB_TAIL * fused::NP;
    float* mx = reinterpret_cast<float*>(xs_p1);

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int r0 = static_cast<int>(blockIdx.x) * fused::BM, R = a.R;
    const uint64_t pol = tf_common::ld_nc_evict_pol();

    if (warp < 4) {
        // Warps 0..3: mix (1/SMSP, 1 stream/warp, 3 mixes x 2 rows/thread, 2 tiles/iter), then PSM reduction.
        const uint64_t pol_fn = fused::ld_fn_pol();
        const int mj = warp, mp = lane >> 4, mbk0 = (lane & 15) >> 1, msub = lane & 1;
        const bool msub0 = (msub == 0);
        const int mswz0 = fused::xs_swz(mp, msub * 2), mswz1 = fused::xs_swz(mp, msub * 2 + 1);
        const uint16_t* fr0 = static_cast<const uint16_t*>(a.fn) +
                              (static_cast<long long>(mbk0) * 4 + mj) * D + mp * CB + msub * 8;
        const uint16_t* fr1 = fr0 + fused::FN_MSTRIDE;
        const uint16_t* fr2 = fr1 + fused::FN_MSTRIDE;
        uint4 fw[2][3];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            fw[q][0] = fused::ld_fn(fr0 + q * 16, pol_fn); fw[q][1] = fused::ld_fn(fr1 + q * 16, pol_fn);
            fw[q][2] = fused::ld_fn(fr2 + q * 16, pol_fn);
        }
        fused::cta_sync();
        // r0_m holds running sum0 for mj==0 and tail k=NB_PSM_K for mj>0; r1_m holds tail k=NB_PSM_K+1 for mj>0.
        float r0_m[3][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}}, r1_m[3][2];
#pragma unroll 1
        for (int k = 0; k < fused::NB_PAIR; ++k) {
            const bool has_next = (k + 1) < fused::NB_PAIR;
            const uint4* xs_use = (k & 1) == 0 ? xs_p0 : xs_p1;
            const uint4* vr0 = xs_use + fused::xs_row_off(mp, mj, msub * 2);
            const uint4* vr1 = vr0 + G8;
            uint4 vl0 = vr0[mswz0], vl1 = vr1[mswz1];
            float acc[3][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
#pragma unroll 1
            for (int q2 = 0; q2 < 4; ++q2) {
                const bool do_ld = (q2 < 3) || has_next;
                const int noff = (q2 < 3) ? ((q2 + 1) * 32) : (2 * CB);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint4 mine[3] = {fw[q][0], fw[q][1], fw[q][2]};
                    if (do_ld) {
                        fw[q][0] = fused::ld_fn(fr0 + noff + q * 16, pol_fn);
                        fw[q][1] = fused::ld_fn(fr1 + noff + q * 16, pol_fn);
                        fw[q][2] = fused::ld_fn(fr2 + noff + q * 16, pol_fn);
                    }
                    fused::mix_q_step(q2 * 2 + q, msub0, vr0, vr1, mswz0, mswz1, mine, vl0, vl1, acc);
                }
            }
            fr0 += 2 * CB; fr1 += 2 * CB; fr2 += 2 * CB;
            if (mj == 0) {
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    const float o0 = __shfl_down_sync(0xffffffffu, acc[m][0], 16);
                    const float o1 = __shfl_down_sync(0xffffffffu, acc[m][1], 16);
                    if (mp == 0) {
                        r0_m[m][0] = __fadd_rn(__fadd_rn(r0_m[m][0], acc[m][0]), o0);
                        r0_m[m][1] = __fadd_rn(__fadd_rn(r0_m[m][1], acc[m][1]), o1);
                    }
                }
                if (k == fused::NB_PAIR - 1 && mp == 0) {
#pragma unroll
                    for (int m = 0; m < 3; ++m) {
                        const int mti0 = (mbk0 + m * 8) * fused::BM + msub * 2;
                        sum0_sm[mti0] = r0_m[m][0]; sum0_sm[mti0 + 1] = r0_m[m][1];
                    }
                }
            } else if (k < fused::NB_PSM_K) {
                float* dst = psm + ((mj - 1) * fused::NB_PSM + 2 * k + mp) * fused::NP;
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    const int mti0 = (mbk0 + m * 8) * fused::BM + msub * 2;
                    dst[mti0] = acc[m][0]; dst[mti0 + 1] = acc[m][1];
                }
            } else if (k == fused::NB_PSM_K) {
                fused::copy_3x2(r0_m, acc);
            } else if (k == fused::NB_PSM_K + 1) {
                fused::copy_3x2(r1_m, acc);
            } else {
                fused::store_mix_tail(psm_tail, mj, mp, mbk0, msub, r0_m, r1_m, acc);
            }
            fused::cta_sync();
        }
        if (t < fused::NP) {
            float acc = sum0_sm[t];
#pragma unroll 1
            for (int j1 = 0; j1 < 3; ++j1) {
#pragma unroll 8
                for (int b = 0; b < fused::NB_PSM; ++b)
                    acc = __fadd_rn(acc, psm[(j1 * fused::NB_PSM + b) * fused::NP + t]);
#pragma unroll
                for (int bt = 0; bt < fused::NB_TAIL; ++bt)
                    acc = __fadd_rn(acc, psm_tail[(j1 * fused::NB_TAIL + bt) * fused::NP + t]);
            }
            if (t < 96) mx[(t & 3) * 32 + (t >> 2)] = acc;
            else mx[(t - 96) * 32 + 24] = acc;
        }
    } else if (warp < 12) {
        // Warps 4..7 (bank 0) and 8..11 (bank 1): ping-pong 2-tile-pair DRAM loaders + post + xout store.
        const bool g_fast = POST && (a.gbf16 != 0) && (a.g1 != nullptr || a.world == 2);
        const int lbank = (warp - 4) >> 2, lt = t & 127, lp = lt >> 6, lrl = (lt >> 4) & 3, lq = lt & 15;
        const int lr = r0 + lrl;
        const bool lok = (lr < R);
        const long long x_lrow = static_cast<long long>(lr) * a.xs + lp * CB + lq * 8;
        const long long g_lrow = static_cast<long long>(lr) * D + lp * CB + lq * 8;
        uint4 xv_buf[4], g0_buf = make_uint4(0u, 0u, 0u, 0u), g1_buf = make_uint4(0u, 0u, 0u, 0u);
        if (lbank == 0) {
            fused::load_tile<POST>(a, g_fast, pol, lok, x_lrow, g_lrow, xv_buf, g0_buf, g1_buf);
            fused::store_tile<POST>(xs_p0, a, g_fast, pol, lok, lp, lrl, lq, lr, lp * CB + lq * 8,
                                    xv_buf, g0_buf, g1_buf);
            fused::load_tile<POST>(a, g_fast, pol, lok, x_lrow + 4 * CB, g_lrow + 4 * CB, xv_buf, g0_buf, g1_buf);
        } else {
            fused::load_tile<POST>(a, g_fast, pol, lok, x_lrow + 2 * CB, g_lrow + 2 * CB, xv_buf, g0_buf, g1_buf);
        }
        fused::cta_sync();
#pragma unroll 1
        for (int k = 0; k < fused::NB_PAIR; ++k) {
            if (k + 1 < fused::NB_PAIR && lbank == ((k + 1) & 1)) {
                uint4* xs_nxt = (k & 1) == 0 ? xs_p1 : xs_p0;
                const int col_off = (2 * (k + 1) + lp) * CB + lq * 8;
                fused::store_tile<POST>(xs_nxt, a, g_fast, pol, lok, lp, lrl, lq, lr, col_off, xv_buf, g0_buf, g1_buf);
                if (k + 3 < fused::NB_PAIR) {
                    const int pf_off = (k + 3) * 2 * CB;
                    fused::load_tile<POST>(a, g_fast, pol, lok, x_lrow + pf_off, g_lrow + pf_off,
                                           xv_buf, g0_buf, g1_buf);
                }
            }
            fused::cta_sync();
        }
    } else {
        // Warps 12..15: 128-thread collapse for 2 tiles + convergent sq_sum (10 lanes/warp).
        const int sj = warp - 12, lt = t & 127, lp = lt >> 6, lrl = (lt >> 4) & 3, lq = lt & 15;
        const int lr = r0 + lrl;
        const bool lok = (lr < R);
        fused::cta_sync();
        float sq_r0 = 0.0f, sq_r1 = 0.0f, ssc = 0.0f;
#pragma unroll 1
        for (int k = 0; k < fused::NB_PAIR; ++k) {
            const uint4* xs_use = (k & 1) == 0 ? xs_p0 : xs_p1;
            fused::collapse_item<POST, COLL, TAP>(cs, xs_use, a, lok, lp, lrl, lq, lr, k);
            float s_acc = 0.0f;
            if (lane < 8 || (lane < 10 && k > 0)) {
                const int sp = lane >> 2, srl = lane & 3;
                const uint4* sr = (lane < 8)
                    ? (xs_use + fused::xs_row_off(sp, sj, srl))
                    : reinterpret_cast<const uint4*>(cs + sj * D + (2 * k - 2 + (lane - 8)) * CB);
                s_acc = fused::sq_sum_128_swz(sr, (lane < 8) ? fused::xs_swz(sp, srl) : 0);
            }
            const float odd_x = __shfl_down_sync(0xffffffffu, s_acc, 4);
            const float odd_c = __shfl_down_sync(0xffffffffu, s_acc, 1);
            if (sj == 0) {
                if (lane < 4) sq_r0 = __fadd_rn(__fadd_rn(sq_r0, s_acc), odd_x);
                if (k == fused::NB_PAIR - 1 && lane < 4) sum0_sm[96 + lane] = sq_r0;
            } else if (lane < 8) {
                const int sp = lane >> 2, srl = lane & 3;
                if (k < fused::NB_PSM_K) psm[((sj - 1) * fused::NB_PSM + 2 * k + sp) * fused::NP + 96 + srl] = s_acc;
                else if (k == fused::NB_PSM_K) sq_r0 = s_acc;
                else if (k == fused::NB_PSM_K + 1) sq_r1 = s_acc;
                else {
                    const int base = (sj - 1) * fused::NB_TAIL;
                    psm_tail[(base + sp) * fused::NP + 96 + srl] = sq_r0;
                    psm_tail[(base + 2 + sp) * fused::NP + 96 + srl] = sq_r1;
                    psm_tail[(base + 4 + sp) * fused::NP + 96 + srl] = s_acc;
                }
            }
            if (lane == 8 && k > 0) ssc = __fadd_rn(__fadd_rn(ssc, s_acc), odd_c);
            fused::cta_sync();
        }
        const float c_acc = (lane >= 8 && lane < 10)
            ? fused::sq_sum_128_swz(reinterpret_cast<const uint4*>(cs + sj * D + (NB - 2 + (lane - 8)) * CB), 0)
            : 0.0f;
        const float odd_c = __shfl_down_sync(0xffffffffu, c_acc, 1);
        if (lane == 8) {
            ssc = __fadd_rn(__fadd_rn(ssc, c_acc), odd_c);
            mx[sj * 32 + 25] = tf_common::rms_scale(ssc, D, a.eps);
        }
    }
    __syncthreads();

    if (warp < 2) {
        const int rl = warp * 2 + (lane >> 4), r = r0 + rl;
        fused::coefs_of(a.base, a.scale, a.opre, a.opost, a.ocomb, a.eps, a.hc_eps, a.post_alpha,
                        a.iters, mx + rl * 32, r < R ? r : R - 1, r < R, lane & 15);
    }

    const bool nwbf = a.nwbf16 != 0;
#pragma unroll
    for (int i = t; i < fused::BM * (D / 8); i += fused::NT) {
        const int rl = i / (D / 8), r = r0 + rl;
        if (r < R) {
            const int d0 = (i % (D / 8)) * 8;
            const float rn = mx[rl * 32 + 25];
            float cv[8], w[8], o[8];
            widen8(*reinterpret_cast<const uint4*>(cs + rl * D + d0), cv);
            load8f(static_cast<const char*>(a.nw) + d0 * (nwbf ? 2 : 4), nwbf, w);
#pragma unroll
            for (int k = 0; k < 8; ++k) o[k] = __fmul_rn(__fmul_rn(cv[k], rn), w[k]);
            fused::st_cs(a.out + static_cast<long long>(r) * a.os + d0, pack8(o));
        }
    }
}

__global__ void __launch_bounds__(fused::POST_NT) post_only_kernel(const PostArgs a) {
    constexpr int W8 = D / 8;
    const long long idx = static_cast<long long>(blockIdx.x) * fused::POST_NT + threadIdx.x;
    const long long total = static_cast<long long>(a.R) * W8;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / W8);
    const int col = static_cast<int>(idx % W8) * 8;
    const uint64_t pol = tf_common::ld_nc_evict_pol();
    float x[4][8], br[8], y[4][8];
    const uint16_t* xr = a.x + static_cast<long long>(r) * a.xs + col;
#pragma unroll
    for (int s = 0; s < 4; ++s) widen8(fused::ld_cs(xr + s * D), x[s]);
    fused::load_g_sum(a.g, a.gr, a.g1, a.world, a.gbf16 != 0, pol, r, col, br);
#pragma unroll
    for (int s = 0; s < 4; ++s) fused::post1_raw(a.post, a.comb, r, s, br, x, y[s]);
    uint16_t* xo = a.xout + static_cast<long long>(r) * 4 * D + col;
#pragma unroll
    for (int s = 0; s < 4; ++s) fused::st_cs(xo + s * D, pack8(y[s]));
}
