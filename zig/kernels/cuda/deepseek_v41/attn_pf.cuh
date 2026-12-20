// Opt-in native CUDA CSA2/SWA prefill attention (TF_DSV41_ATTN_PF_CUDA=1, inside namespace dsv41_attn; 88,832 B SMEM).
#pragma once

constexpr int PF_BMQ = 32;
constexpr int PF_KT = 32;
constexpr int PF_NT = 256;

constexpr int PF_SM_Q = 0;                        // [32, 512] bf16, swizzled 16B chunks (reused for OUT)   32,768
constexpr int PF_SM_KVBF = PF_SM_Q + 32768;       // [32, 512] bf16 dequantized tile, swizzled 16B chunks   32,768
constexpr int PF_SM_KVRAW = PF_SM_KVBF + 32768;   // [32, 576] u8 raw fp8_ds_mla rows (cp.async target)     18,432
constexpr int PF_SM_SC = PF_SM_KVRAW + 18432;     // [32, 8] u8 ue8m0 scale bytes                              256
constexpr int PF_SM_P = PF_SM_SC + 256;           // [32, 32] bf16 softmax weights, swizzled 16B chunks      2,048
constexpr int PF_SM_TMAX = PF_SM_P + 2048;        // [2 wm][4 wn][16] fp32 tile maxima                         512
constexpr int PF_SM_WSUM = PF_SM_TMAX + 512;      // [2 wm][4 wn][16] fp32 warp row sums                       512
constexpr int PF_SM_ROW = PF_SM_WSUM + 512;       // [3][32] fp32: nm, alpha, active                           384
constexpr int PF_SM_PHYS = PF_SM_ROW + 384;       // [2][32] int32 ping-pong physical rows (-1: masked)        256
constexpr int PF_SM_HAS = PF_SM_PHYS + 256;       // [2] int32 non-empty tile flags + pad                      128
constexpr int PF_SM_ML = PF_SM_HAS + 128;         // [4][32] fp32: m, l, af, den                               512
constexpr int PF_SM_CS = PF_SM_ML + 512;          // [64] fp32 cos/sin pairs at pos[0] + r                     256
constexpr int PF_SMEM = PF_SM_CS + 256;           // 88,832 B (<= 101,376 B on sm_120/sm_121)
static_assert(PF_SMEM == 88832 && PF_SMEM <= 101376, "attn_pf shared memory exceeds sm_120/sm_121 limit");
static_assert((PF_SMEM & 127) == 0, "attn_pf shared memory alignment");

struct PfArgs {
    const uint16_t* q;
    const uint8_t* cv;
    const uint8_t* csc;
    long long cvs;
    long long css;
    const int* tok;
    long long ts;
    const int* cnt;
    const uint8_t* sv;
    const uint8_t* ssc;
    long long svs;
    long long sss;
    const int* lo;
    const int* pos;
    const int* pt;
    const float* sink;
    const float* cs;
    long long csst;
    uint16_t* out;
    int R;
    int H;
    int ring;
    int psh;
    int hg;
    int or_rows;
};
static_assert(sizeof(PfArgs) == 176, "PfArgs ABI size");

__device__ __forceinline__ int pf_swz512(int r, int c) { return (r * 64 + (c ^ (r & 7))) << 4; }
__device__ __forceinline__ int pf_swz32(int r, int c) { return (r * 4 + (c ^ ((r >> 1) & 3))) << 4; }

// Retained for attn_pf_stream.cuh.
__device__ __forceinline__ int pf_ftid() {
    int t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}
__device__ __forceinline__ uint32_t pf_lds32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ float pf_ldsf32(uint32_t a) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ void pf_sts32(uint32_t a, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void pf_stsf32(uint32_t a, float v) {
    asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void pf_sts64(uint32_t a, uint2 v) {
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(a), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void pf_sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t pf_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("{\n\t.reg .b16 lo, hi;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\t"
        "mov.b32 %0, {lo, hi};\n\t}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
#else
    (void)v0; (void)v1; (void)v2; (void)v3;
    __trap();
    return 0u;
#endif
}

template <bool COMP>
__device__ __forceinline__ void pf_resolve(const PfArgs& a, int* sm_phys, int* sm_has, int tid, int r, int qpos,
                                           int lo, int ring_mask, int n_comp, int n_comp_tiles, int total_tiles,
                                           int tile, int slot) {
    if (tid < PF_KT) {
        int row = -1;
        if (tile < total_tiles) {
            if constexpr (COMP) {
                if (tile < n_comp_tiles) {
                    const int idx = tile * PF_KT + tid;
                    if (idx < n_comp) {
                        const int tk = a.tok[static_cast<long long>(r) * a.ts + idx];
                        if (tk >= 0) {
                            row = tk;
                            if (a.psh > 0) row = (a.pt[tk >> a.psh] << a.psh) + (tk & ((1 << a.psh) - 1));
                        }
                    }
                } else {
                    const int st = tile - n_comp_tiles;
                    const int p = qpos - (WINDOW - 1) + st * PF_KT + tid;
                    if (p >= lo && p >= 0) row = p & ring_mask;
                }
            } else {
                const int p = qpos - (WINDOW - 1) + tile * PF_KT + tid;
                if (p >= lo && p >= 0) row = p & ring_mask;
            }
        }
        sm_phys[slot * PF_KT + tid] = row;
        const int any = __any_sync(FULL, row >= 0) ? 1 : 0;
        if (tid == 0) sm_has[slot] = any;
    }
}

template <bool COMP>
__device__ __forceinline__ void pf_issue_cp(const PfArgs& a, uint32_t sm_base, const int* sm_phys, int tid,
                                            int n_comp_tiles, int tile, int slot) {
    const bool comp = COMP && (tile < n_comp_tiles);
    const uint8_t* V = comp ? a.cv : a.sv;
    const uint8_t* S = comp ? a.csc : a.ssc;
    const long long vs = comp ? a.cvs : a.svs;
    const long long ss = comp ? a.css : a.sss;
    const int key = tid >> 3, lane8 = tid & 7;
    const int row = sm_phys[slot * PF_KT + key];
    const bool ok = row >= 0;
    const long long rr = ok ? static_cast<long long>(row) : 0;
#pragma unroll
    for (int blk = 0; blk < 9; ++blk) {
        const int off = blk * 64 + lane8 * 8;
        cp8(sm_base + PF_SM_KVRAW + key * VB + off, V + rr * vs + off, ok);
    }
    if (lane8 == 0) cp8(sm_base + PF_SM_SC + key * SB, S + rr * ss, ok);
    tf_common::cp_commit();
}

__device__ __forceinline__ void pf_dequant_tile(uint8_t* sm, int tid) {
    const int key = tid >> 3, lane8 = tid & 7;
    const uint32_t sc0 = *reinterpret_cast<const uint32_t*>(sm + PF_SM_SC + key * SB);
    const uint32_t sc1 = *reinterpret_cast<const uint32_t*>(sm + PF_SM_SC + key * SB + 4);
#pragma unroll
    for (int blk = 0; blk < 7; ++blk) {
        const uint32_t sb = ((blk < 4 ? sc0 : sc1) >> ((blk & 3) * 8)) & 0xffu;
        const float s = pow2b(sb);
        const uint2 raw = *reinterpret_cast<const uint2*>(sm + PF_SM_KVRAW + key * VB + blk * 64 + lane8 * 8);
        uint4 out8;
        out8.x = deq2(raw.x & 0xffffu, s, s);
        out8.y = deq2(raw.x >> 16, s, s);
        out8.z = deq2(raw.y & 0xffffu, s, s);
        out8.w = deq2(raw.y >> 16, s, s);
        *reinterpret_cast<uint4*>(sm + PF_SM_KVBF + pf_swz512(key, blk * 8 + lane8)) = out8;
    }
    const uint4 rope8 = *reinterpret_cast<const uint4*>(sm + PF_SM_KVRAW + key * VB + NOPE + lane8 * 16);
    *reinterpret_cast<uint4*>(sm + PF_SM_KVBF + pf_swz512(key, 56 + lane8)) = rope8;
}

template <bool COMP>
__device__ __forceinline__ void pf_body(PfArgs a) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int r = blockIdx.x, hb = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3, g = lane >> 2, tq = lane & 3;
    const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint64_t evict_pol = tf_common::l2_evict_first_policy();

    const int qpos = a.pos[0] + r;
    const int lo = max(a.lo[r], qpos - (WINDOW - 1));
    const int ring_mask = a.ring - 1;
    const int n_comp = COMP ? max(a.cnt[r], 0) : 0;
    const int n_comp_tiles = COMP ? ((n_comp + PF_KT - 1) >> 5) : 0;
    const int total_tiles = n_comp_tiles + (WINDOW / PF_KT);

    float* sm_tmax = reinterpret_cast<float*>(sm + PF_SM_TMAX);
    float* sm_wsum = reinterpret_cast<float*>(sm + PF_SM_WSUM);
    float* sm_nm = reinterpret_cast<float*>(sm + PF_SM_ROW);
    float* sm_al = sm_nm + PF_BMQ;
    float* sm_act = sm_al + PF_BMQ;
    int* sm_phys = reinterpret_cast<int*>(sm + PF_SM_PHYS);
    int* sm_has = reinterpret_cast<int*>(sm + PF_SM_HAS);
    float* sm_m = reinterpret_cast<float*>(sm + PF_SM_ML);
    float* sm_l = sm_m + PF_BMQ;
    float* sm_af = sm_l + PF_BMQ;
    float* sm_den = sm_af + PF_BMQ;
    float* sm_cs = reinterpret_cast<float*>(sm + PF_SM_CS);
    const float NINF = -INFINITY;

    {
        const int hl = tid >> 3, lane8 = tid & 7;
        const uint4* q4 = reinterpret_cast<const uint4*>(
            a.q + (static_cast<long long>(r) * a.H + hb * PF_BMQ + hl) * D);
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const int c = blk * 8 + lane8;
            *reinterpret_cast<uint4*>(sm + PF_SM_Q + pf_swz512(hl, c)) = tf_common::ld_global_l2(q4 + c, evict_pol);
        }
    }
    if (tid < PF_BMQ) {
        sm_m[tid] = NINF;
        sm_l[tid] = 0.0f;
    }
    if (tid < 64) sm_cs[tid] = a.cs[static_cast<long long>(qpos) * a.csst + tid];
    pf_resolve<COMP>(a, sm_phys, sm_has, tid, r, qpos, lo, ring_mask, n_comp, n_comp_tiles, total_tiles, 0, 0);
    __syncthreads();

    if (sm_has[0]) {
        pf_issue_cp<COMP>(a, sm_base, sm_phys, tid, n_comp_tiles, 0, 0);
        tf_common::cp_wait<0>();
        __syncthreads();
        pf_dequant_tile(sm, tid);
    }
    pf_resolve<COMP>(a, sm_phys, sm_has, tid, r, qpos, lo, ring_mask, n_comp, n_comp_tiles, total_tiles, 1, 1);
    __syncthreads();

    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j)
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;

    const int qr = 16 * wm + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int kr = 8 * wn + (lane & 7);
    const int vr_off = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int q_sub = lane >> 4;
    const int k_sub = (lane >> 3) & 1;

    for (int tile = 0; tile < total_tiles; ++tile) {
        const int cur = tile & 1, nxt = cur ^ 1;
        const bool fetch_nxt = (tile + 1 < total_tiles) && (sm_has[nxt] != 0);
        if (fetch_nxt) pf_issue_cp<COMP>(a, sm_base, sm_phys, tid, n_comp_tiles, tile + 1, nxt);

        if (sm_has[cur]) {
            float sv[4] = {};
            uint32_t qa[4], kb[2];
#pragma unroll 4
            for (int s = 0; s < 32; ++s) {
                const int c0 = s * 2;
                qmm_frag::ldmatrix4(qa, sm_base + PF_SM_Q + pf_swz512(qr, c0 + q_sub));
                qmm_frag::ldmatrix2(kb, sm_base + PF_SM_KVBF + pf_swz512(kr, c0 + k_sub));
                if (s == 0) qmm_frag::mma0(sv, qa, kb[0], kb[1]);
                else qmm_frag::mma(sv, qa, kb[0], kb[1]);
            }
            const int kc = 8 * wn + 2 * tq;
            const bool v0 = sm_phys[cur * PF_KT + kc] >= 0;
            const bool v1 = sm_phys[cur * PF_KT + kc + 1] >= 0;
            const float sc = __int_as_float(0x3D3504F3);
            sv[0] = v0 ? __fmul_rn(sv[0], sc) : NINF;
            sv[1] = v1 ? __fmul_rn(sv[1], sc) : NINF;
            sv[2] = v0 ? __fmul_rn(sv[2], sc) : NINF;
            sv[3] = v1 ? __fmul_rn(sv[3], sc) : NINF;
            float m0 = fmaxf(sv[0], sv[1]), m1 = fmaxf(sv[2], sv[3]);
            m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, 2));
            m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, 1));
            if (tq == 0) {
                sm_tmax[(wm * 4 + wn) * 16 + g] = m0;
                sm_tmax[(wm * 4 + wn) * 16 + g + 8] = m1;
            }
            __syncthreads();

            if (tid < PF_BMQ) {
                const float* tm4 = sm_tmax + (tid >> 4) * 64 + (tid & 15);
                const float tm = fmaxf(fmaxf(tm4[0], tm4[16]), fmaxf(tm4[32], tm4[48]));
                const bool act = tm != NINF;
                const float om = sm_m[tid];
                const float nm = act ? fmaxf(om, tm) : om;
                sm_nm[tid] = nm;
                sm_al[tid] = act ? (om == NINF ? 0.0f : texp(__fsub_rn(om, nm))) : 1.0f;
                sm_act[tid] = act ? 1.0f : 0.0f;
                sm_m[tid] = nm;
            }
            __syncthreads();

            const int h0 = 16 * wm + g, h1 = h0 + 8;
            const bool act0 = sm_act[h0] != 0.0f, act1 = sm_act[h1] != 0.0f;
            const float nm0 = sm_nm[h0], nm1 = sm_nm[h1];
            const float p0 = (v0 && act0) ? texp(__fsub_rn(sv[0], nm0)) : 0.0f;
            const float p1 = (v1 && act0) ? texp(__fsub_rn(sv[1], nm0)) : 0.0f;
            const float p2 = (v0 && act1) ? texp(__fsub_rn(sv[2], nm1)) : 0.0f;
            const float p3 = (v1 && act1) ? texp(__fsub_rn(sv[3], nm1)) : 0.0f;
            float a0 = __fadd_rn(p0, p1), a1 = __fadd_rn(p2, p3);
            a0 = __fadd_rn(a0, __shfl_xor_sync(FULL, a0, 2));
            a0 = __fadd_rn(a0, __shfl_xor_sync(FULL, a0, 1));
            a1 = __fadd_rn(a1, __shfl_xor_sync(FULL, a1, 2));
            a1 = __fadd_rn(a1, __shfl_xor_sync(FULL, a1, 1));
            if (tq == 0) {
                sm_wsum[(wm * 4 + wn) * 16 + g] = a0;
                sm_wsum[(wm * 4 + wn) * 16 + g + 8] = a1;
            }
            const __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0, p1);
            const __nv_bfloat162 hi2 = __floats2bfloat162_rn(p2, p3);
            reinterpret_cast<uint32_t*>(sm + PF_SM_P + pf_swz32(h0, wn))[tq] =
                *reinterpret_cast<const uint32_t*>(&lo2);
            reinterpret_cast<uint32_t*>(sm + PF_SM_P + pf_swz32(h1, wn))[tq] =
                *reinterpret_cast<const uint32_t*>(&hi2);
            __syncthreads();

            if (tid < PF_BMQ) {
                const float* w4 = sm_wsum + (tid >> 4) * 64 + (tid & 15);
                const float sum = __fadd_rn(__fadd_rn(w4[0], w4[32]), __fadd_rn(w4[16], w4[48]));
                sm_l[tid] = __fmaf_rn(sm_l[tid], sm_al[tid], sum);
            }
            const float al0 = sm_al[h0], al1 = sm_al[h1];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][0] = __fmul_rn(acc[j][0], al0);
                acc[j][1] = __fmul_rn(acc[j][1], al0);
                acc[j][2] = __fmul_rn(acc[j][2], al1);
                acc[j][3] = __fmul_rn(acc[j][3], al1);
            }
            uint32_t pa[4], vb[4];
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                qmm_frag::ldmatrix4(pa, sm_base + PF_SM_P + pf_swz32(qr, 2 * step + q_sub));
                const int vr = 16 * step + vr_off;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const int vc0 = wn * 16 + jj * 2;
                    qmm_frag::ldmatrix4t(vb, sm_base + PF_SM_KVBF + pf_swz512(vr, vc0 + q_sub));
                    qmm_frag::mma(acc[2 * jj], pa, vb[0], vb[1]);
                    qmm_frag::mma(acc[2 * jj + 1], pa, vb[2], vb[3]);
                }
            }
        }

        if (fetch_nxt) tf_common::cp_wait<0>();
        __syncthreads();
        if (tile + 1 < total_tiles) {
            if (fetch_nxt) pf_dequant_tile(sm, tid);
            pf_resolve<COMP>(a, sm_phys, sm_has, tid, r, qpos, lo, ring_mask, n_comp, n_comp_tiles, total_tiles,
                             tile + 2, cur);
            __syncthreads();
        }
    }

    if (tid < PF_BMQ) {
        const float m = sm_m[tid], l = sm_l[tid];
        const float sink = a.sink[hb * PF_BMQ + tid];
        const float top = fmaxf(m, sink);
        const float af = (m == NINF) ? 0.0f : texp(__fsub_rn(m, top));
        const float ev = (sink == NINF) ? 0.0f : texp(__fsub_rn(sink, top));
        sm_af[tid] = af;
        sm_den[tid] = __fmaf_rn(l, af, ev);
    }
    __syncthreads();

    {
        const int h0 = 16 * wm + g, h1 = h0 + 8;
        const float af0 = sm_af[h0], den0 = sm_den[h0];
        const float af1 = sm_af[h1], den1 = sm_den[h1];
        uint32_t* so = reinterpret_cast<uint32_t*>(sm + PF_SM_Q);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d0 = 128 * wn + 8 * j + 2 * tq;
            float x0 = div_full(__fmul_rn(acc[j][0], af0), den0);
            float x1 = div_full(__fmul_rn(acc[j][1], af0), den0);
            float y0 = div_full(__fmul_rn(acc[j][2], af1), den1);
            float y1 = div_full(__fmul_rn(acc[j][3], af1), den1);
            if (d0 >= NOPE) {
                const int p = (d0 - NOPE) >> 1;
                const float cv_r = sm_cs[p], sv_r = sm_cs[32 + p];
                const float nx0 = __fmaf_rn(x0, cv_r, __fmul_rn(x1, sv_r));
                const float nx1 = __fmaf_rn(x1, cv_r, -__fmul_rn(x0, sv_r));
                const float ny0 = __fmaf_rn(y0, cv_r, __fmul_rn(y1, sv_r));
                const float ny1 = __fmaf_rn(y1, cv_r, -__fmul_rn(y0, sv_r));
                x0 = nx0; x1 = nx1; y0 = ny0; y1 = ny1;
            }
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(y0, y1);
            so[h0 * 256 + (d0 >> 1)] = *reinterpret_cast<const uint32_t*>(&b0);
            so[h1 * 256 + (d0 >> 1)] = *reinterpret_cast<const uint32_t*>(&b1);
        }
    }
    __syncthreads();

    {
        const uint4* so4 = reinterpret_cast<const uint4*>(sm + PF_SM_Q);
        const int hl = tid >> 3, lane8 = tid & 7;
        const int h = hb * PF_BMQ + hl;
        const long long dst = a.hg > 0 ? (static_cast<long long>(h / a.hg) * a.or_rows + r) * a.hg + (h % a.hg)
                                       : static_cast<long long>(r) * a.H + h;
        uint4* out4 = reinterpret_cast<uint4*>(a.out + dst * D);
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const int c = blk * 8 + lane8;
            tf_common::st_global_l2(out4 + c, so4[hl * 64 + c], evict_pol);
        }
    }
}
