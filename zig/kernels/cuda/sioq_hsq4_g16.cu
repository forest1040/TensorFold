// SiOQ v0.9.8 HSQ4_GAUSS_G16 (tier=18, scale_mode=8), Uniform HI6_G128 (tier=23, scale_mode=12),
// BF16/FP16 FWHT-128 INT8 activation quantizer, FP32 -> BF16/FP16 cast, and routed HSQ4 MoE.
//
// Preserves BOTH the legacy ABI entry points (tf_sioq_hsq4_g16_{decode_m1,decode_m4,decode_m8,prefill},
// tf_sioq_hsq4_moe_*, tf_sioq_bcast_row_scales, tf_sioq_f32_fwht_quant_i8) AND the blk128/rot/hi6_unif
// entry points (*_blk128, *_rot, tf_sioq_hi6_unif_*, tf_sioq_bf16_fwht_quant_i8, tf_sioq_f32_to_out).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace tf_sioq_hsq4 {

// Exact 16x16 = 256-byte lookup table for HSQ4_ROW_U4_G16 matching mg_sioq.metal and sioq_sm12x.cu bit-for-bit.
// d_hsq4_g16_tab[(mg4 << 4) | q4] where mg4 in 0..15 corresponds to multiplier mg = mg4 + 1.
__constant__ int8_t d_hsq4_g16_tab[256] = {
    /* mg= 1 */   -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
    /* mg= 2 */  -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
    /* mg= 3 */  -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
    /* mg= 4 */  -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
    /* mg= 5 */  -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
    /* mg= 6 */  -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
    /* mg= 7 */  -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
    /* mg= 8 */  -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
    /* mg= 9 */  -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
    /* mg=10 */  -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
    /* mg=11 */  -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
    /* mg=12 */  -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
    /* mg=13 */ -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
    /* mg=14 */ -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
    /* mg=15 */ -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
    /* mg=16 */ -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

static __device__ __forceinline__ float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

namespace legacy {
// Antisymmetric 128B half-table lookup (positive half q=8..15 stored as 16 x uint2).
// tab[mg][15-q] == -tab[mg][q], all magnitudes in [0..124].
// Decodes 4 HSQ4 weights in registers via a single PRMT (__byte_perm) + carry-free negate.
static __device__ __forceinline__ uint32_t hsq4_g16_pack4_prmt(uint2 t, uint32_t u16) {
    const uint32_t neg = (~u16) & 0x8888u;
    const uint32_t sel = (u16 ^ (neg - (neg >> 3u))) & 0x7777u;
    const uint32_t mags = __byte_perm(t.x, t.y, sel);
    const uint32_t n0 = (neg & 0x0088u) | ((neg & 0x8800u) << 8u);
    const uint32_t b01 = ((n0 >> 3u) & 0x00010001u) | ((n0 << 1u) & 0x01000100u);
    const uint32_t m_sign = b01 << 7u;
    const uint32_t m_7f = m_sign - b01;
    return ((mags ^ m_7f) + b01) ^ m_sign;
}

static __device__ __forceinline__ void load_sm_half(uint2* sm_half, uint32_t tid) {
    if (tid < 16u) {
        const int8_t* p = d_hsq4_g16_tab + (tid << 4u) + 8u;
        const uint32_t tx = static_cast<uint32_t>(static_cast<uint8_t>(p[0]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24u);
        const uint32_t ty = static_cast<uint32_t>(static_cast<uint8_t>(p[4]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[5])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[6])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[7])) << 24u);
        sm_half[tid] = make_uint2(tx, ty);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void ptx_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

static __device__ __forceinline__ void ptx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
static __device__ __forceinline__ void ptx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

static __device__ __forceinline__ void ptx_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
static __device__ __forceinline__ uint32_t sm70_hsub2_u32(uint32_t a, uint32_t b) {
    const half2 r = __hsub2(*reinterpret_cast<const half2*>(&a),
                            *reinterpret_cast<const half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Exact lossless INT8x8 -> FP16x8 via Volta biased16 trick:
//   u = s8 ^ 0x80 = s8 + 128 in [0, 255]; (0x6400 | u) - 1152.0 == exact s8 in FP16.
static __device__ __forceinline__ uint4 sm70_i8x8_to_f16x8(uint2 v) {
    constexpr uint32_t b1152 = 0x64806480u;
    const uint32_t u0 = v.x ^ 0x80808080u;
    const uint32_t u1 = v.y ^ 0x80808080u;
    return make_uint4(
        sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5140u), b1152),
        sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5342u), b1152),
        sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5140u), b1152),
        sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5342u), b1152));
}

static __device__ __forceinline__ uint4 sm70_hsq4_g16_x8_to_f16x8(
    const uint16_t* __restrict__ smh, uint32_t w32, uint32_t mg4) {
    const uint16_t* rh = smh + (mg4 << 4u);
    return make_uint4(
        static_cast<uint32_t>(rh[(w32 >>  0u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >>  4u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >>  8u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 12u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >> 16u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 20u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >> 24u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 28u) & 0x0Fu]) << 16u));
}

static __device__ __forceinline__ void sm70_mma884(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ int32_t sm70_swz(int32_t x) {
    return ((x >> 1) & 1) | ((x >> 2) & 2);
}

static __device__ __forceinline__ uint32_t sm70_saddr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ uint4 sm70_lds128(uint32_t a) {
    uint4 v;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(a));
    return v;
}

static __device__ __forceinline__ void sm70_sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
#endif

// =========================================================================
// HSQ4_GAUSS_G16 Decode (M=1..8, 4 rows/CTA, 1 row/warp, RPW=32, odd-N safe)
// =========================================================================
template <int MAX_M>
static __device__ __forceinline__ void hsq4_g16_decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u) return;
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5u;          // 0..3
    const uint32_t lane     = tid & 31u;          // 0..31

    __shared__ uint2 sm_half[16];
    load_sm_half(sm_half, tid);
    __syncthreads();

    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (n >= N) return; // warp-uniform

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const uint32_t n_iters = nb >> 3u; // K / 1024
    const uint32_t base_c_off = lane << 4u; // 16 B (32 nibbles) per lane
    const uint32_t base_k     = lane << 5u; // 32 K elements per lane

    const uint8_t* codes_row = hsq_codes + static_cast<size_t>(n) * (K >> 1u);
    const uint8_t* sub_row = sub_u4 + static_cast<size_t>(n) * (K >> 5u);
    const float super_w = (lane == 0u) ? f16_to_f32(__ldg(super_f16 + n)) : 0.0f;

    int32_t iacc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) iacc[m] = 0;

    // Main loop: K=1024 per iteration (32 lanes x 16B uint4 __ldcs = 512B coalesced codes + 32B sub_u4), kAhead=2.
    if (n_iters > 0u) {
        uint4 c_cur = __ldcs(reinterpret_cast<const uint4*>(codes_row + base_c_off));
        uint8_t s_cur = __ldcs(sub_row + lane);

#pragma unroll 1
        for (uint32_t it = 0u; it < n_iters; ++it) {
            const bool has_next = (it + 1u < n_iters);
            uint4 c_nxt;
            uint8_t s_nxt = 0u;
            if (has_next) {
                const uint32_t nc = ((it + 1u) << 9u) + base_c_off;
                const uint32_t ns = ((it + 1u) << 5u) + lane;
                c_nxt = __ldcs(reinterpret_cast<const uint4*>(codes_row + nc));
                s_nxt = __ldcs(sub_row + ns);
            }

            // Each lane owns 32 consecutive weights = 1 sub_u4 byte (lo = first 16, hi = second 16).
            const uint2 t0 = sm_half[s_cur & 0x0Fu];
            const uint2 t1 = sm_half[s_cur >> 4u];

            const uint32_t w0 = hsq4_g16_pack4_prmt(t0, c_cur.x & 0xFFFFu);
            const uint32_t w1 = hsq4_g16_pack4_prmt(t0, c_cur.x >> 16u);
            const uint32_t w2 = hsq4_g16_pack4_prmt(t0, c_cur.y & 0xFFFFu);
            const uint32_t w3 = hsq4_g16_pack4_prmt(t0, c_cur.y >> 16u);
            const uint32_t w4 = hsq4_g16_pack4_prmt(t1, c_cur.z & 0xFFFFu);
            const uint32_t w5 = hsq4_g16_pack4_prmt(t1, c_cur.z >> 16u);
            const uint32_t w6 = hsq4_g16_pack4_prmt(t1, c_cur.w & 0xFFFFu);
            const uint32_t w7 = hsq4_g16_pack4_prmt(t1, c_cur.w >> 16u);

            const uint32_t ko = (it << 10u) + base_k;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint4* ap = reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + ko);
                    const uint4 a0 = __ldg(ap + 0);
                    const uint4 a1 = __ldg(ap + 1);
                    int32_t d = iacc[m];
                    d = __dp4a(static_cast<int>(a0.x), static_cast<int>(w0), d);
                    d = __dp4a(static_cast<int>(a0.y), static_cast<int>(w1), d);
                    d = __dp4a(static_cast<int>(a0.z), static_cast<int>(w2), d);
                    d = __dp4a(static_cast<int>(a0.w), static_cast<int>(w3), d);
                    d = __dp4a(static_cast<int>(a1.x), static_cast<int>(w4), d);
                    d = __dp4a(static_cast<int>(a1.y), static_cast<int>(w5), d);
                    d = __dp4a(static_cast<int>(a1.z), static_cast<int>(w6), d);
                    d = __dp4a(static_cast<int>(a1.w), static_cast<int>(w7), d);
                    iacc[m] = d;
                }
            }
            if (has_next) {
                c_cur = c_nxt;
                s_cur = s_nxt;
            }
        }
    }

    // Wide 4-block tail (K=512: 32 lanes x uint2 = 256B coalesced codes + 16B sub_u4).
    uint32_t kb_done = n_iters << 3u;
    if ((nb - kb_done) >= 4u) {
        const uint32_t k0 = kb_done << 7u;
        const uint2 c8 = __ldcs(reinterpret_cast<const uint2*>(codes_row + (k0 >> 1u) + (lane << 3u)));
        const uint8_t sb_lane = __ldcs(sub_row + (k0 >> 5u) + (lane >> 1u));
        const uint2 t = sm_half[(lane & 1u) ? (sb_lane >> 4u) : (sb_lane & 0x0Fu)];
        const uint32_t w0 = hsq4_g16_pack4_prmt(t, c8.x & 0xFFFFu);
        const uint32_t w1 = hsq4_g16_pack4_prmt(t, c8.x >> 16u);
        const uint32_t w2 = hsq4_g16_pack4_prmt(t, c8.y & 0xFFFFu);
        const uint32_t w3 = hsq4_g16_pack4_prmt(t, c8.y >> 16u);
        const uint32_t ko = k0 + (lane << 4u);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + ko));
                int32_t d = iacc[m];
                d = __dp4a(static_cast<int>(a0.x), static_cast<int>(w0), d);
                d = __dp4a(static_cast<int>(a0.y), static_cast<int>(w1), d);
                d = __dp4a(static_cast<int>(a0.z), static_cast<int>(w2), d);
                d = __dp4a(static_cast<int>(a0.w), static_cast<int>(w3), d);
                iacc[m] = d;
            }
        }
        kb_done += 4u;
    }

    // Leftover tail (0..3 blocks of 128 weights; 16 lanes cover 1 block = 8 weights/lane).
    const uint32_t l_rem = nb - kb_done;
    for (uint32_t ti = 0u; ti < l_rem; ++ti) {
        const uint32_t kb = kb_done + ti;
        if (lane < 16u) {
            const uint32_t g16 = lane >> 1u;
            const uint8_t sb = __ldg(sub_row + kb * 4u + (g16 >> 1u));
            const uint2 t = sm_half[(g16 & 1u) ? (sb >> 4u) : (sb & 0x0Fu)];
            const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(codes_row + (kb << 6u) + (lane << 2u)));
            const uint32_t w0 = hsq4_g16_pack4_prmt(t, w32 & 0xFFFFu);
            const uint32_t w1 = hsq4_g16_pack4_prmt(t, w32 >> 16u);
            const uint32_t ko = (kb << 7u) + (lane << 3u);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint2 a8 = __ldg(reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(m) * K + ko));
                    int32_t d = iacc[m];
                    d = __dp4a(static_cast<int>(a8.x), static_cast<int>(w0), d);
                    d = __dp4a(static_cast<int>(a8.y), static_cast<int>(w1), d);
                    iacc[m] = d;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        int32_t s = iacc[m];
        s += __shfl_down_sync(0xFFFFFFFFu, s, 16);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 8);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_down_sync(0xFFFFFFFFu, s, 1);
        if (lane == 0u && (MAX_M == 1 || static_cast<uint32_t>(m) < M)) {
            out_C[static_cast<size_t>(m) * N + n] =
                __fmul_rn(__fmul_rn(static_cast<float>(s), __ldg(act_scale + m)), super_w);
        }
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
template <bool FULL_TILE>
static __device__ __forceinline__ void hsq4_g16_sm70_prefill_64x64(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint16_t* __restrict__ super_f16,
    const uint8_t* __restrict__ sub_u4,
    uint8_t* __restrict__ sm_buf,
    const uint16_t* __restrict__ sm_tab_h,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    // BM=64, BN=64, BK=32, 256 threads (WM=4, WN=2; each warp owns 16x32 = 2 HMMA 16x16 quads).
    constexpr int WM = 4, WN = 2;
    constexpr int BM = 16 * WM; // 64
    constexpr int BN = 32 * WN; // 64
    constexpr int T  = WM * WN * 32; // 256
    constexpr int SB = (BM + BN) * 64; // 8192

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp % WM;
    const int wn   = warp / WM;
    const int q    = (lane >> 2) & 3;
    const int ra   = (lane & 3) | ((lane >> 2) & 4);
    const int row0 = static_cast<int>(blockIdx.y) * BM;
    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const int steps = static_cast<int>(K >> 5u);
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride  = static_cast<size_t>(K >> 5u);

    const uint32_t s0 = sm70_saddr(sm_buf);
    const int r_a = 16 * wm + 8 * (q & 1) + ra;
    const uint32_t a_off = static_cast<uint32_t>(r_a * 64);
    const int a_swz = sm70_swz(r_a);
    uint32_t b_off[2];
    int b_swz[2];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c = 32 * wn + 16 * ni + 8 * (q >> 1) + ra;
        b_off[ni] = static_cast<uint32_t>(BM * 64 + c * 64);
        b_swz[ni] = sm70_swz(c);
    }
    const int lr = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = 2 * ((lane >> 1) & 1);

    float iacc[2][8];
    int32_t acc_i[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            iacc[t][j] = 0.0f;
            acc_i[t][j] = 0;
        }
    }

    uint2 sa;
    uint32_t sbl;
    uint8_t sbs;
    const int ci_r = tid >> 2;
    const int ci_c = tid & 3;
    const int gr_a = row0 + ci_r;
    const int gc_b = col0 + ci_r;

    auto fetch = [&](int s) {
        const int k0 = s * 32;
        sa = (FULL_TILE || gr_a < static_cast<int>(M))
            ? __ldg(reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(gr_a) * K + k0 + 8 * ci_c))
            : make_uint2(0u, 0u);
        if (FULL_TILE || gc_b < static_cast<int>(N)) {
            const uint8_t* pw = hsq_codes + static_cast<size_t>(gc_b) * code_stride;
            const int gk = k0 + 8 * ci_c;
            sbl = __ldg(reinterpret_cast<const uint32_t*>(pw + (gk >> 1)));
            sbs = __ldg(sub_u4 + static_cast<size_t>(gc_b) * sub_stride + static_cast<size_t>(s));
        } else {
            sbl = 0u;
            sbs = 0u;
        }
    };

    auto store = [&](int buf) {
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
        sm70_sts128(base + static_cast<uint32_t>(ci_r * 64 + 16 * (ci_c ^ sm70_swz(ci_r))),
                    sm70_i8x8_to_f16x8(sa));
        const uint32_t mg4 = (ci_c & 2) ? static_cast<uint32_t>(sbs >> 4u)
                                        : static_cast<uint32_t>(sbs & 0x0Fu);
        const uint4 bh = (FULL_TILE || gc_b < static_cast<int>(N))
            ? sm70_hsq4_g16_x8_to_f16x8(sm_tab_h, sbl, mg4)
            : make_uint4(0u, 0u, 0u, 0u);
        sm70_sts128(base + static_cast<uint32_t>(BM * 64 + ci_r * 64 + 16 * (ci_c ^ sm70_swz(ci_r))), bh);
    };

    fetch(0);
    store(0);
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
        if (s + 1 < steps) fetch(s + 1);

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 bf0 = sm70_lds128(base + b_off[0] + static_cast<uint32_t>(16 * (c ^ b_swz[0])));
            const uint4 bf1 = sm70_lds128(base + b_off[1] + static_cast<uint32_t>(16 * (c ^ b_swz[1])));
            const uint4 af  = sm70_lds128(base + a_off    + static_cast<uint32_t>(16 * (c ^ a_swz)));
            sm70_mma884(iacc[0], af.x, af.y, bf0.x, bf0.y);
            sm70_mma884(iacc[1], af.x, af.y, bf1.x, bf1.y);
            sm70_mma884(iacc[0], af.z, af.w, bf0.z, bf0.w);
            sm70_mma884(iacc[1], af.z, af.w, bf1.z, bf1.w);
        }

        // Exact int32 flush per K=128 block (|d_kb| <= 2^21 << 2^24 is exact in FP32).
        if ((s & 3) == 3) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc_i[t][j] += __float2int_rn(iacc[t][j]);
                    iacc[t][j] = 0.0f;
                }
            }
        }

        if (s + 1 < steps) {
            store(buf ^ 1);
            __syncthreads();
        }
    }

    const int gr0 = row0 + 16 * wm + 8 * (q & 1) + lr;
    const int gr1 = gr0 + 2;
    const float as0 = (FULL_TILE || gr0 < static_cast<int>(M)) ? __ldg(act_scale + gr0) : 0.0f;
    const float as1 = (FULL_TILE || gr1 < static_cast<int>(M)) ? __ldg(act_scale + gr1) : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int gc0 = col0 + 32 * wn + 16 * ni + 8 * (q >> 1) + cc;
        const float w0 = (FULL_TILE || gc0 + 0 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 0)) : 0.0f;
        const float w1 = (FULL_TILE || gc0 + 1 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 1)) : 0.0f;
        const float w4 = (FULL_TILE || gc0 + 4 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 4)) : 0.0f;
        const float w5 = (FULL_TILE || gc0 + 5 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 5)) : 0.0f;
        const int32_t* it = acc_i[ni];
        const float v0 = __fmul_rn(__fmul_rn(static_cast<float>(it[0]), as0), w0);
        const float v1 = __fmul_rn(__fmul_rn(static_cast<float>(it[1]), as0), w1);
        const float v2 = __fmul_rn(__fmul_rn(static_cast<float>(it[2]), as1), w0);
        const float v3 = __fmul_rn(__fmul_rn(static_cast<float>(it[3]), as1), w1);
        const float v4 = __fmul_rn(__fmul_rn(static_cast<float>(it[4]), as0), w4);
        const float v5 = __fmul_rn(__fmul_rn(static_cast<float>(it[5]), as0), w5);
        const float v6 = __fmul_rn(__fmul_rn(static_cast<float>(it[6]), as1), w4);
        const float v7 = __fmul_rn(__fmul_rn(static_cast<float>(it[7]), as1), w5);
        if constexpr (FULL_TILE) {
            float* r0 = out_C + static_cast<size_t>(gr0) * N + gc0;
            float* r1 = out_C + static_cast<size_t>(gr1) * N + gc0;
            r0[0] = v0; r0[1] = v1; r0[4] = v4; r0[5] = v5;
            r1[0] = v2; r1[1] = v3; r1[4] = v6; r1[5] = v7;
        } else {
            if (gr0 < static_cast<int>(M)) {
                if (gc0 + 0 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 0] = v0;
                if (gc0 + 1 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 1] = v1;
                if (gc0 + 4 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 4] = v4;
                if (gc0 + 5 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 5] = v5;
            }
            if (gr1 < static_cast<int>(M)) {
                if (gc0 + 0 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 0] = v2;
                if (gc0 + 1 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 1] = v3;
                if (gc0 + 4 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 4] = v6;
                if (gc0 + 5 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 5] = v7;
            }
        }
    }
}
#endif

} // namespace legacy

} // namespace tf_sioq_hsq4

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
#define TF_HSQ4_DEC_M1_LB __launch_bounds__(128, 10)
#define TF_HSQ4_PREFILL_LB __launch_bounds__(256, 2)
#else
#define TF_HSQ4_DEC_M1_LB __launch_bounds__(128)
#define TF_HSQ4_PREFILL_LB __launch_bounds__(256)
#endif

extern "C" __global__ void TF_HSQ4_DEC_M1_LB tf_sioq_hsq4_g16_decode_m1(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::legacy::hsq4_g16_decode_impl<1>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m4(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::legacy::hsq4_g16_decode_impl<4>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m8(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::legacy::hsq4_g16_decode_impl<8>(act_i8, act_scale, hsq_codes, hsq_scales, out_C, M, N, K);
}

// Prefill tile (BM=64 x BN=64, 256 threads, exact grid=((N+63)/64,(M+63)/64,1)).
// Exact int32 accumulation -> single FP32 epilogue scale multiply (0-ULP).
extern "C" __global__ void TF_HSQ4_PREFILL_LB tf_sioq_hsq4_g16_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    constexpr int BM = 64, BN = 64, BK = 64, PAD = 16;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 2u) * 32u; // 2 warp rows x 32 = 64
    const uint32_t warp_n = (warp_id & 3u) * 16u;  // 4 warp cols x 16 = 64
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t n_stages = K >> 6u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];
    __shared__ uint2 sm_half[16];
    tf_sioq_hsq4::legacy::load_sm_half(sm_half, tid);

    int32_t iacc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) iacc[mi][ni][r] = 0;

    const uint32_t r_loc = tid >> 2u; // 0..63
    const uint32_t q_k   = tid & 3u;  // 0..3 (16 weights/thread/stage)
    const uint32_t a_c   = q_k << 4u;
    const uint32_t gm_a  = bm + r_loc;
    const bool valid_a   = (gm_a < M);
    const uint32_t gr_w  = bn + r_loc;
    const bool valid_w   = (gr_w < N);

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        tf_sioq_hsq4::legacy::ptx_cp_async_16(
            &smA[st][r_loc][a_c],
            valid_a ? (const void*)(act_i8 + static_cast<size_t>(gm_a) * K + k0 + a_c)
                    : (const void*)act_i8,
            valid_a);
        tf_sioq_hsq4::legacy::ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t k0) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&smW[st][r_loc][a_c]);
        if (valid_w) {
            const uint2 c8 = __ldcs(reinterpret_cast<const uint2*>(
                hsq_codes + static_cast<size_t>(gr_w) * (K >> 1u) + (k0 >> 1u) + (q_k << 3u)));
            const uint8_t sb = __ldg(sub_u4 + static_cast<size_t>(gr_w) * (K >> 5u) + (k0 >> 5u) + (q_k >> 1u));
            const uint2 t = sm_half[(q_k & 1u) ? (sb >> 4u) : (sb & 0x0Fu)];
            dst32[0] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.x & 0xFFFFu);
            dst32[1] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.x >> 16u);
            dst32[2] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.y & 0xFFFFu);
            dst32[3] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.y >> 16u);
        } else {
            *reinterpret_cast<uint4*>(dst32) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_load_a(0u, 0u);
    __syncthreads();
    unpack_w(0u, 0u);
    tf_sioq_hsq4::legacy::ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        if (has_next) issue_load_a(cur ^ 1u, (s + 1u) << 6u);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 4u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + tid4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    tf_sioq_hsq4::legacy::ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if (has_next) {
            unpack_w(cur ^ 1u, (s + 1u) << 6u);
            tf_sioq_hsq4::legacy::ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float as0 = (r0 < M) ? __ldg(act_scale + r0) : 0.0f;
        const float as1 = (r1 < M) ? __ldg(act_scale + r1) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ws0 = (c0 < N) ? tf_sioq_hsq4::f16_to_f32(__ldg(super_f16 + c0)) : 0.0f;
            const float ws1 = (c1 < N) ? tf_sioq_hsq4::f16_to_f32(__ldg(super_f16 + c1)) : 0.0f;
            if (r0 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r0) * N + c0] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][0]), as0), ws0);
                if (c1 < N) out_C[static_cast<size_t>(r0) * N + c1] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][1]), as0), ws1);
            }
            if (r1 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r1) * N + c0] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][2]), as1), ws0);
                if (c1 < N) out_C[static_cast<size_t>(r1) * N + c1] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][3]), as1), ws1);
            }
        }
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    __shared__ __align__(16) uint8_t  sm_buf[2 * 8192];
    __shared__ __align__(16) uint16_t sm_tab_h[256];
    const uint32_t tid = threadIdx.x;
    sm_tab_h[tid] = __half_as_ushort(__float2half_rn(static_cast<float>(tf_sioq_hsq4::d_hsq4_g16_tab[tid])));
    __syncthreads();
    const bool full_tile = (blockIdx.y * 64u + 64u <= M) && (blockIdx.x * 64u + 64u <= N);
    if (full_tile) {
        tf_sioq_hsq4::legacy::hsq4_g16_sm70_prefill_64x64<true>(
            act_i8, act_scale, hsq_codes, super_f16, sub_u4, sm_buf, sm_tab_h, out_C, M, N, K);
    } else {
        tf_sioq_hsq4::legacy::hsq4_g16_sm70_prefill_64x64<false>(
            act_i8, act_scale, hsq_codes, super_f16, sub_u4, sm_buf, sm_tab_h, out_C, M, N, K);
    }
#else
    // Portable sm_75 (Turing) / fallback __dp4a prefill tile (BM=64 x BN=64 x BK=32, 256 thr)
    // using bank-conflict-free 128B sm_half[16] + PRMT unpacking.
    constexpr uint32_t BM = 64u, BN = 64u, BK = 32u;
    __shared__ uint2 sm_half[16];
    __shared__ uint32_t smA[BM][BK / 4u + 1u];
    __shared__ uint32_t smW[BN][BK / 4u + 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t ty = tid >> 4u;
    const uint32_t tx = tid & 15u;

    tf_sioq_hsq4::legacy::load_sm_half(sm_half, tid);
    __syncthreads();

    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);

    int32_t acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
#pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            const uint32_t idx = tid + u * 256u;
            const uint32_t r = idx >> 3u;
            const uint32_t c4 = idx & 7u;
            const uint32_t gm = bm + r;
            const uint32_t gk = k0 + (c4 << 2u);
            smA[r][c4] = (gm < M && gk < K)
                ? *reinterpret_cast<const uint32_t*>(act_i8 + static_cast<size_t>(gm) * K + gk)
                : 0u;
        }
        if (tid < 128u) {
            const uint32_t r = tid >> 1u;
            const uint32_t half = tid & 1u;
            const uint32_t gn = bn + r;
            const uint32_t dst_c = half * 4u;
            if (gn < N && k0 < K) {
                const uint8_t sb = sub_u4[static_cast<size_t>(gn) * sub_stride + (k0 >> 5u)];
                const uint2 t = sm_half[half ? (sb >> 4u) : (sb & 0x0Fu)];
                const uint2 c8 = *reinterpret_cast<const uint2*>(
                    hsq_codes + static_cast<size_t>(gn) * code_stride + (k0 >> 1u) + half * 8u);
                smW[r][dst_c + 0u] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.x & 0xFFFFu);
                smW[r][dst_c + 1u] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.x >> 16u);
                smW[r][dst_c + 2u] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.y & 0xFFFFu);
                smW[r][dst_c + 3u] = tf_sioq_hsq4::legacy::hsq4_g16_pack4_prmt(t, c8.y >> 16u);
            } else {
                smW[r][dst_c + 0u] = 0u;
                smW[r][dst_c + 1u] = 0u;
                smW[r][dst_c + 2u] = 0u;
                smW[r][dst_c + 3u] = 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint32_t a4[4], w4[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a4[i] = smA[ty * 4u + i][ks];
#pragma unroll
            for (int j = 0; j < 4; ++j) w4[j] = smW[tx * 4u + j][ks];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __dp4a(static_cast<int>(a4[i]), static_cast<int>(w4[j]), acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t gm = bm + ty * 4u + i;
        if (gm >= M) continue;
        const float as = __ldg(act_scale + gm);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t gn = bn + tx * 4u + j;
            if (gn < N) {
                const float ws = tf_sioq_hsq4::f16_to_f32(__ldg(super_f16 + gn));
                out_C[static_cast<size_t>(gm) * N + gn] =
                    __fmul_rn(__fmul_rn(static_cast<float>(acc[i][j]), as), ws);
            }
        }
    }
#endif
}

// --- SiOQ v0.9.8 Qwen4 sm_70+ FWHT-128 activation quant, scale broadcast, cast, and routed HSQ4 MoE ---

namespace tf_sioq_hsq4 {
using legacy::hsq4_g16_pack4_prmt;
using legacy::load_sm_half;

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
#else
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return 0x7FC0u;
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
#endif
}

static __device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

static __device__ __forceinline__ uint32_t hsq4_g16_pack4(uint32_t u16, const int8_t* rl) {
    return static_cast<uint32_t>(static_cast<uint8_t>(rl[(u16 >>  0u) & 0x0Fu]))
         | (static_cast<uint32_t>(static_cast<uint8_t>(rl[(u16 >>  4u) & 0x0Fu])) <<  8u)
         | (static_cast<uint32_t>(static_cast<uint8_t>(rl[(u16 >>  8u) & 0x0Fu])) << 16u)
         | (static_cast<uint32_t>(static_cast<uint8_t>(rl[(u16 >> 12u) & 0x0Fu])) << 24u);
}

static __device__ __forceinline__ uint32_t hi6_unif_pack4(uint32_t lo16, uint32_t h8) {
    const uint32_t u0 = ((lo16 >>  0u) & 0x0Fu) | (((h8 >> 0u) & 3u) << 4u);
    const uint32_t u1 = ((lo16 >>  4u) & 0x0Fu) | (((h8 >> 2u) & 3u) << 4u);
    const uint32_t u2 = ((lo16 >>  8u) & 0x0Fu) | (((h8 >> 4u) & 3u) << 4u);
    const uint32_t u3 = ((lo16 >> 12u) & 0x0Fu) | (((h8 >> 6u) & 3u) << 4u);
    const uint32_t p = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
    return ((p << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
}

static __device__ __forceinline__ void ptx_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    uint4* dst = reinterpret_cast<uint4*>(smem_ptr);
    *dst = pred ? *reinterpret_cast<const uint4*>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void ptx_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void ptx_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

static __device__ __forceinline__ void ptx_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Exact FWHT-128 butterfly matching mg_sioq.metal::sioq_fwht128_exact_simd4 and C11 sioq_fwht128_1d bit-for-bit.
static __device__ __forceinline__ void fwht128_exact_warp4(float4& v, uint32_t lane) {
    { float a = v.x, b = v.y; v.x = a + b; v.y = a - b; }
    { float a = v.z, b = v.w; v.z = a + b; v.w = a - b; }
    { float a = v.x, b = v.z; v.x = a + b; v.z = a - b; }
    { float a = v.y, b = v.w; v.y = a + b; v.w = a - b; }
#pragma unroll
    for (uint32_t m = 1u; m <= 16u; m <<= 1u) {
        const bool hi = (lane & m) != 0u;
        const float px = __shfl_xor_sync(0xFFFFFFFFu, v.x, m);
        const float py = __shfl_xor_sync(0xFFFFFFFFu, v.y, m);
        const float pz = __shfl_xor_sync(0xFFFFFFFFu, v.z, m);
        const float pw = __shfl_xor_sync(0xFFFFFFFFu, v.w, m);
        v.x = hi ? (px - v.x) : (v.x + px);
        v.y = hi ? (py - v.y) : (v.y + py);
        v.z = hi ? (pz - v.z) : (v.z + pz);
        v.w = hi ? (pw - v.w) : (v.w + pw);
    }
    constexpr float inv_sqrt128 = 0.088388347648318443f;
    v.x *= inv_sqrt128;
    v.y *= inv_sqrt128;
    v.z *= inv_sqrt128;
    v.w *= inv_sqrt128;
}

static __device__ __forceinline__ int8_t clamp_i8_rn(float x) {
    int q = __float2int_rn(x);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

static __device__ __forceinline__ float4 load_x4(const uint16_t* row_ptr, uint32_t off, bool is_f16) {
    const uint2 raw = *reinterpret_cast<const uint2*>(row_ptr + off);
    const uint16_t h0 = static_cast<uint16_t>(raw.x & 0xFFFFu);
    const uint16_t h1 = static_cast<uint16_t>(raw.x >> 16u);
    const uint16_t h2 = static_cast<uint16_t>(raw.y & 0xFFFFu);
    const uint16_t h3 = static_cast<uint16_t>(raw.y >> 16u);
    if (is_f16) {
        return make_float4(f16_to_f32(h0), f16_to_f32(h1), f16_to_f32(h2), f16_to_f32(h3));
    }
    return make_float4(bf16_to_f32(h0), bf16_to_f32(h1), bf16_to_f32(h2), bf16_to_f32(h3));
}

// =========================================================================
// HSQ4_GAUSS_G16 Decode (M = 1..8, 8 rows/CTA, 2 rows/warp, odd-N active-lane safe)
// =========================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
// Antisymmetric 128B half-table lookup (positive half q=8..15 stored as 16 x uint2, 0 bank conflicts on sm_70):
// tab[mg][15-q] == -tab[mg][q], all magnitudes in [0..124].
// Decodes 4 HSQ4 weights in registers via a single PRMT (__byte_perm) + carry-free two's-complement negate.
static __device__ __forceinline__ uint32_t sm70_hsq4_g16_pack4_prmt(uint2 t, uint32_t u16) {
    const uint32_t neg = (~u16) & 0x8888u;
    const uint32_t sel = (u16 ^ (neg - (neg >> 3u))) & 0x7777u;
    const uint32_t mags = __byte_perm(t.x, t.y, sel);
    const uint32_t n0 = (neg & 0x0088u) | ((neg & 0x8800u) << 8u);
    const uint32_t b01 = ((n0 >> 3u) & 0x00010001u) | ((n0 << 1u) & 0x01000100u);
    const uint32_t m_sign = b01 << 7u;
    const uint32_t m_7f = m_sign - b01;
    return ((mags ^ m_7f) + b01) ^ m_sign;
}

static __device__ __forceinline__ uint32_t sm70_hsub2_u32(uint32_t a, uint32_t b) {
    const half2 r = __hsub2(*reinterpret_cast<const half2*>(&a),
                            *reinterpret_cast<const half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Exact lossless INT8x8 -> FP16x8 via Volta biased16 trick:
//   u = s8 ^ 0x80 = s8 + 128 in [0, 255]
//   (0x6400 | u) is exact 1024.0 + u in FP16
//   subtract 1152.0 (0x6480) -> exact s8 in [-128, 127] in FP16.
static __device__ __forceinline__ uint4 sm70_i8x8_to_f16x8(uint2 v) {
    constexpr uint32_t b1152 = 0x64806480u;
    const uint32_t u0 = v.x ^ 0x80808080u;
    const uint32_t u1 = v.y ^ 0x80808080u;
    return make_uint4(
        sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5140u), b1152),
        sm70_hsub2_u32(__byte_perm(u0, 0x64646464u, 0x5342u), b1152),
        sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5140u), b1152),
        sm70_hsub2_u32(__byte_perm(u1, 0x64646464u, 0x5342u), b1152));
}

// HSQ4_GAUSS_G16 x8 -> exact FP16x8 via 512B __shared__ uint16_t sm_tab_h[256].
// All 8 weights in a K=8-aligned uint32_t share the exact same mg4 sub-scale nibble.
static __device__ __forceinline__ uint4 sm70_hsq4_g16_x8_to_f16x8(
    const uint16_t* __restrict__ smh, uint32_t w32, uint32_t mg4) {
    const uint16_t* rh = smh + (mg4 << 4u);
    return make_uint4(
        static_cast<uint32_t>(rh[(w32 >>  0u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >>  4u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >>  8u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 12u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >> 16u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 20u) & 0x0Fu]) << 16u),
        static_cast<uint32_t>(rh[(w32 >> 24u) & 0x0Fu])
            | (static_cast<uint32_t>(rh[(w32 >> 28u) & 0x0Fu]) << 16u));
}

static __device__ __forceinline__ void sm70_mma884(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ int32_t sm70_swz(int32_t x) {
    return ((x >> 1) & 1) | ((x >> 2) & 2);
}

static __device__ __forceinline__ uint32_t sm70_saddr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ uint4 sm70_lds128(uint32_t a) {
    uint4 v;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(a));
    return v;
}

static __device__ __forceinline__ void sm70_sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
#endif

template <int MAX_M, bool BLK128>
static __device__ __forceinline__ void hsq4_g16_decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    // Volta sm_70 optimized decode path:
    // - __shared__ uint2 sm_half[16] (128B antisymmetric positive half, 0 bank conflicts on sm_70)
    //   + single-instruction PRMT (__byte_perm) decode (replaces 32 bank-conflicting LDS.U8/iter!)
    // - RPW=32 full-warp/row (2 sequential rows/warp = 8 rows/CTA, 128 thr, matches (N+7)/8 grid):
    //   512B coalesced uint4 __ldcs codes + 32B (1 full sector) coalesced sub_u4 per iter, kAhead=2
    // - Exact ascending-kb 0-ULP accumulation for BLK128 (with as_nxt prefetch);
    //   exact per-lane int32 accumulation for ROT (1 warp reduction after the K loop)
    // - Odd-N safe: row-level continue is warp-uniform across all 32 lanes
    if (N == 0u || K == 0u) return;
    constexpr int BLKS_PER_ITER = 8;
    constexpr int K_PER_ITER = BLKS_PER_ITER * 128; // 1024

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5u;          // 0..3
    const uint32_t lane     = tid & 31u;          // 0..31
    const uint32_t sub_id   = lane >> 2u;         // 0..7
    const uint32_t sub_lane = lane & 3u;          // 0..3

    __shared__ uint2 sm_half[16];
    if (tid < 16u) {
        const int8_t* p = d_hsq4_g16_tab + (tid << 4u) + 8u;
        const uint32_t tx = static_cast<uint32_t>(static_cast<uint8_t>(p[0]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24u);
        const uint32_t ty = static_cast<uint32_t>(static_cast<uint8_t>(p[4]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[5])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[6])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[7])) << 24u);
        sm_half[tid] = make_uint2(tx, ty);
    }
    __syncthreads();

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const uint32_t n_iters = nb >> 3u; // nb / 8
    const uint32_t base_c_off = lane << 4u; // 16 B (32 nibbles) per lane
    const uint32_t base_k     = lane << 5u; // 32 K elements per lane
    const uint32_t n_base     = blockIdx.x * 8u + warp_id * 2u;

#pragma unroll 1
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
        const uint32_t n = n_base + ri;
        if (n >= N) return; // warp-uniform!

        const uint8_t* codes_row = hsq_codes + static_cast<size_t>(n) * (K >> 1u);
        const uint8_t* sub_row = sub_u4 + static_cast<size_t>(n) * (K >> 5u);
        const float super_w = (lane == 0u) ? f16_to_f32(__ldg(super_f16 + n)) : 0.0f;

        float facc[MAX_M];
        int32_t iacc[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            facc[m] = 0.0f;
            iacc[m] = 0;
        }

        if (n_iters > 0u) {
            uint4 c_cur = __ldcs(reinterpret_cast<const uint4*>(codes_row + base_c_off));
            uint8_t sb_cur = __ldcs(sub_row + lane);
            float as_cur = (BLK128 && MAX_M == 1 && sub_lane == 0u) ? __ldg(act_scales + sub_id) : 0.0f;
#pragma unroll 1
            for (uint32_t it = 0u; it < n_iters; ++it) {
                uint4 c_nxt;
                uint8_t sb_nxt = 0u;
                float as_nxt = 0.0f;
                if (it + 1u < n_iters) {
                    const uint32_t nit = it + 1u;
                    c_nxt = __ldcs(reinterpret_cast<const uint4*>(codes_row + nit * (K_PER_ITER >> 1u) + base_c_off));
                    sb_nxt = __ldcs(sub_row + nit * 32u + lane);
                    if constexpr (BLK128 && MAX_M == 1) {
                        if (sub_lane == 0u) as_nxt = __ldg(act_scales + nit * BLKS_PER_ITER + sub_id);
                    }
                }
                const uint32_t kb = it << 3u;
                const uint32_t k_idx = it * K_PER_ITER + base_k;
                const uint2 t0 = sm_half[sb_cur & 0x0Fu];
                const uint2 t1 = sm_half[sb_cur >> 4u];

                if constexpr (MAX_M == 1) {
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_i8 + k_idx));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(act_i8 + k_idx + 16u));
                    int32_t d = 0;
                    d = __dp4a(static_cast<int>(a0.x), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t0, c_cur.x & 0xFFFFu)), d);
                    d = __dp4a(static_cast<int>(a0.y), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t0, c_cur.x >> 16u)),    d);
                    d = __dp4a(static_cast<int>(a0.z), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t0, c_cur.y & 0xFFFFu)), d);
                    d = __dp4a(static_cast<int>(a0.w), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t0, c_cur.y >> 16u)),    d);
                    d = __dp4a(static_cast<int>(a1.x), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t1, c_cur.z & 0xFFFFu)), d);
                    d = __dp4a(static_cast<int>(a1.y), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t1, c_cur.z >> 16u)),    d);
                    d = __dp4a(static_cast<int>(a1.z), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t1, c_cur.w & 0xFFFFu)), d);
                    d = __dp4a(static_cast<int>(a1.w), static_cast<int>(sm70_hsq4_g16_pack4_prmt(t1, c_cur.w >> 16u)),    d);
                    if constexpr (BLK128) {
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                        const float term = (sub_lane == 0u) ? __fmul_rn(static_cast<float>(d), as_cur) : 0.0f;
#pragma unroll
                        for (int b = 0; b < BLKS_PER_ITER; ++b) {
                            const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 2));
                            if (lane == 0u) facc[0] = __fadd_rn(facc[0], tb);
                        }
                    } else {
                        iacc[0] += d;
                    }
                } else {
                    uint32_t w[8];
                    w[0] = sm70_hsq4_g16_pack4_prmt(t0, c_cur.x & 0xFFFFu);
                    w[1] = sm70_hsq4_g16_pack4_prmt(t0, c_cur.x >> 16u);
                    w[2] = sm70_hsq4_g16_pack4_prmt(t0, c_cur.y & 0xFFFFu);
                    w[3] = sm70_hsq4_g16_pack4_prmt(t0, c_cur.y >> 16u);
                    w[4] = sm70_hsq4_g16_pack4_prmt(t1, c_cur.z & 0xFFFFu);
                    w[5] = sm70_hsq4_g16_pack4_prmt(t1, c_cur.z >> 16u);
                    w[6] = sm70_hsq4_g16_pack4_prmt(t1, c_cur.w & 0xFFFFu);
                    w[7] = sm70_hsq4_g16_pack4_prmt(t1, c_cur.w >> 16u);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (static_cast<uint32_t>(m) < M) {
                            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + k_idx));
                            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + k_idx + 16u));
                            int32_t d = 0;
                            d = __dp4a(static_cast<int>(a0.x), static_cast<int>(w[0]), d);
                            d = __dp4a(static_cast<int>(a0.y), static_cast<int>(w[1]), d);
                            d = __dp4a(static_cast<int>(a0.z), static_cast<int>(w[2]), d);
                            d = __dp4a(static_cast<int>(a0.w), static_cast<int>(w[3]), d);
                            d = __dp4a(static_cast<int>(a1.x), static_cast<int>(w[4]), d);
                            d = __dp4a(static_cast<int>(a1.y), static_cast<int>(w[5]), d);
                            d = __dp4a(static_cast<int>(a1.z), static_cast<int>(w[6]), d);
                            d = __dp4a(static_cast<int>(a1.w), static_cast<int>(w[7]), d);
                            if constexpr (BLK128) {
                                d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                                d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                                float term = 0.0f;
                                if (sub_lane == 0u) {
                                    const float as_val = __ldg(act_scales + static_cast<size_t>(m) * nb + kb + sub_id);
                                    term = __fmul_rn(static_cast<float>(d), as_val);
                                }
#pragma unroll
                                for (int b = 0; b < BLKS_PER_ITER; ++b) {
                                    const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 2));
                                    if (lane == 0u) facc[m] = __fadd_rn(facc[m], tb);
                                }
                            } else {
                                iacc[m] += d;
                            }
                        }
                    }
                }
                c_cur = c_nxt;
                sb_cur = sb_nxt;
                as_cur = as_nxt;
            }
        }

        // Wide 4-block tail: handles nb % 8 >= 4 (e.g. K = 512, 6656, 19968, 11008).
        // 32 lanes x 16 weights/lane (uint2 = 8B codes = 256B coalesced, 1 g16 nibble/lane) = 512 weights.
        // Enabled for MAX_M==1 and ROT (keeps MAX_M>=4 BLK128 at <=56 regs, 0 B spills).
        uint32_t kb_tail = n_iters << 3u;
        if constexpr (MAX_M == 1 || !BLK128) if (kb_tail + 4u <= nb) {
            const uint2 w2 = __ldcs(reinterpret_cast<const uint2*>(codes_row + kb_tail * 64u + (lane << 3u)));
            const uint8_t sb = __ldcs(sub_row + kb_tail * 4u + (lane >> 1u));
            const uint32_t mg4 = (lane & 1u) ? static_cast<uint32_t>(sb >> 4u) : static_cast<uint32_t>(sb & 0x0Fu);
            const uint2 t = sm_half[mg4];
            const uint32_t w0 = sm70_hsq4_g16_pack4_prmt(t, w2.x & 0xFFFFu);
            const uint32_t w1 = sm70_hsq4_g16_pack4_prmt(t, w2.x >> 16u);
            const uint32_t w2p = sm70_hsq4_g16_pack4_prmt(t, w2.y & 0xFFFFu);
            const uint32_t w3 = sm70_hsq4_g16_pack4_prmt(t, w2.y >> 16u);
            const uint32_t ko = (kb_tail << 7u) + (lane << 4u);
            const uint32_t sid4 = lane >> 3u;
            const uint32_t sl4  = lane & 7u;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint4 a16 = __ldg(reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(m) * K + ko));
                    int32_t d = __dp4a(static_cast<int>(a16.x), static_cast<int>(w0), 0);
                    d = __dp4a(static_cast<int>(a16.y), static_cast<int>(w1), d);
                    d = __dp4a(static_cast<int>(a16.z), static_cast<int>(w2p), d);
                    d = __dp4a(static_cast<int>(a16.w), static_cast<int>(w3), d);
                    if constexpr (BLK128) {
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                        float term = 0.0f;
                        if (sl4 == 0u) {
                            const float as_val = __ldg(act_scales + static_cast<size_t>(m) * nb + kb_tail + sid4);
                            term = __fmul_rn(static_cast<float>(d), as_val);
                        }
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 3));
                            if (lane == 0u) facc[m] = __fadd_rn(facc[m], tb);
                        }
                    } else {
                        iacc[m] += d;
                    }
                }
            }
            kb_tail += 4u;
        }

        // Remaining 0..3 tail blocks (e.g. K = 128, 256, 384, 640, 1408, 11008). 32 lanes x 4 weights = 128.
#pragma unroll 1
        for (uint32_t kb = kb_tail; kb < nb; ++kb) {
            const uint32_t g16 = lane >> 2u; // 0..7
            const uint8_t sub_byte = __ldg(sub_row + kb * 4u + (g16 >> 1u));
            const uint32_t mg4 = (g16 & 1u) ? static_cast<uint32_t>(sub_byte >> 4u) : static_cast<uint32_t>(sub_byte & 0x0Fu);
            const uint2 t = sm_half[mg4];
            const uint16_t w16 = __ldg(reinterpret_cast<const uint16_t*>(codes_row + kb * 64u + (lane << 1u)));
            const uint32_t w4 = sm70_hsq4_g16_pack4_prmt(t, w16);
            const uint32_t ko = (kb << 7u) + (lane << 2u);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    const uint32_t a4 = __ldg(reinterpret_cast<const uint32_t*>(act_i8 + static_cast<size_t>(m) * K + ko));
                    int32_t d = __dp4a(static_cast<int>(a4), static_cast<int>(w4), 0);
                    if constexpr (BLK128) {
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 16);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                        d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                        if (lane == 0u) {
                            const float as = __ldg(act_scales + static_cast<size_t>(m) * nb + kb);
                            facc[m] = __fadd_rn(facc[m], __fmul_rn(static_cast<float>(d), as));
                        }
                    } else {
                        iacc[m] += d;
                    }
                }
            }
        }

        if constexpr (!BLK128) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    int32_t s = iacc[m];
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 16);
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 8);
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 4);
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 2);
                    s += __shfl_down_sync(0xFFFFFFFFu, s, 1);
                    iacc[m] = s;
                }
            }
        }

        if (lane == 0u) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                    if constexpr (BLK128) {
                        out_C[static_cast<size_t>(m) * N + n] = __fmul_rn(facc[m], super_w);
                    } else {
                        const float as = __ldg(act_scales + m);
                        out_C[static_cast<size_t>(m) * N + n] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[m]), as), super_w);
                    }
                }
            }
        }
    }
#else
    __shared__ int8_t sm_hsq4_tab[256];
    reinterpret_cast<uint16_t*>(sm_hsq4_tab)[threadIdx.x] =
        reinterpret_cast<const uint16_t*>(d_hsq4_g16_tab)[threadIdx.x];
    __syncthreads();
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half_id = lane >> 4u;
    const uint32_t l16 = lane & 15u;
    const uint32_t n_base = blockIdx.x * 8u + warp_id * 2u;
    if (n_base >= N) return;
    const uint32_t n = n_base + half_id;
    const bool valid_n = (n < N);
    const uint32_t safe_n = valid_n ? n : 0u;

    const uint32_t nb = K >> 7u;
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const uint32_t* codes32 = reinterpret_cast<const uint32_t*>(hsq_codes + static_cast<size_t>(safe_n) * (K >> 1u));
    const uint8_t* sub_row = sub_u4 + static_cast<size_t>(safe_n) * (K >> 5u);
    const float super_w = valid_n ? f16_to_f32(__ldg(super_f16 + safe_n)) : 0.0f;

    float facc[MAX_M];
    int32_t iacc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        facc[m] = 0.0f;
        iacc[m] = 0;
    }

    for (uint32_t kb = 0u; kb < nb; ++kb) {
        // 8 consecutive weights per lane (offset = l16 * 8); 16-weight sub-scale group = l16 >> 1.
        const uint32_t g16 = l16 >> 1u;
        const uint8_t sub_byte = valid_n ? __ldg(sub_row + kb * 4u + (g16 >> 1u)) : 0u;
        const uint32_t mg4 = (g16 & 1u) ? static_cast<uint32_t>(sub_byte >> 4u) : static_cast<uint32_t>(sub_byte & 0x0Fu);
        const int8_t* rl = sm_hsq4_tab + (mg4 << 4u);
        const uint32_t w32 = valid_n ? __ldg(codes32 + kb * 16u + l16) : 0u;
        const uint32_t w0 = hsq4_g16_pack4(w32 & 0xFFFFu, rl);
        const uint32_t w1 = hsq4_g16_pack4(w32 >> 16u, rl);
        const uint32_t ko = (kb << 7u) + (l16 << 3u);

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                const uint2 a8 = *reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(m) * K + ko);
                int32_t d = __dp4a(static_cast<int>(a8.x), static_cast<int>(w0), 0);
                d = __dp4a(static_cast<int>(a8.y), static_cast<int>(w1), d);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                if (l16 == 0u && valid_n) {
                    if constexpr (BLK128) {
                        const float as = __ldg(act_scales + static_cast<size_t>(m) * nb + kb);
                        facc[m] = __fadd_rn(facc[m], __fmul_rn(static_cast<float>(d), as));
                    } else {
                        iacc[m] += d;
                    }
                }
            }
        }
    }

    if (l16 == 0u && valid_n) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || static_cast<uint32_t>(m) < M) {
                if constexpr (BLK128) {
                    out_C[static_cast<size_t>(m) * N + n] = __fmul_rn(facc[m], super_w);
                } else {
                    const float as = __ldg(act_scales + m);
                    out_C[static_cast<size_t>(m) * N + n] = __fmul_rn(__fmul_rn(static_cast<float>(iacc[m]), as), super_w);
                }
            }
        }
    }
#endif
}

// =========================================================================
// HSQ4_GAUSS_G16 Prefill (sm_80+ cp.async + mma.sync.m16n8k32.s8; sm_70 HMMA.884 biased16)
// =========================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
template <bool BLK128, bool FULL_TILE>
static __device__ __forceinline__ void hsq4_g16_sm70_prefill_body(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint16_t* __restrict__ super_f16,
    const uint8_t* __restrict__ sub_u4,
    uint8_t* __restrict__ sm_buf,
    const uint16_t* __restrict__ sm_tab_h,
    float (*sm_as)[128],
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int WM = 4, WN = 2;
    constexpr int BM = 32 * WM; // 128
    constexpr int BN = 32 * WN; // 64
    constexpr int T  = WM * WN * 32; // 256
    constexpr int A_ITER = (BM * 4) / T; // 2
    constexpr int B_ITER = (BN * 4) / T; // 1
    constexpr int SB = (BM + BN) * 64;   // 12288

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp % WM;
    const int wn   = warp / WM;
    const int q    = (lane >> 2) & 3;
    const int ra   = (lane & 3) | ((lane >> 2) & 4);
    const int row0 = static_cast<int>(blockIdx.y) * BM;
    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const uint32_t nb = K >> 7u;
    const int steps = static_cast<int>(K >> 5u);
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride  = static_cast<size_t>(K >> 5u);

    const uint32_t s0 = sm70_saddr(sm_buf);
    uint32_t a_off[2], b_off[2];
    int a_swz[2], b_swz[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r = 32 * wm + 16 * mi + 8 * (q & 1) + ra;
        a_off[mi] = static_cast<uint32_t>(r * 64);
        a_swz[mi] = sm70_swz(r);
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c = 32 * wn + 16 * ni + 8 * (q >> 1) + ra;
        b_off[ni] = static_cast<uint32_t>(BM * 64 + c * 64);
        b_swz[ni] = sm70_swz(c);
    }
    const int lr = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int cc = 2 * ((lane >> 1) & 1);

    float iacc[4][8];
    union {
        float   f[4][8];
        int32_t i[4][8];
    } acc;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            iacc[t][j] = 0.0f;
            if constexpr (BLK128) acc.f[t][j] = 0.0f;
            else acc.i[t][j] = 0;
        }
    }

    uint2    sa[A_ITER];
    uint32_t sbl[B_ITER];
    uint8_t  sbs[B_ITER];

    auto fetch = [&](int s) {
        const int k0 = s * 32;
#pragma unroll
        for (int i = 0; i < A_ITER; ++i) {
            const int ci = tid + i * T;
            const int r = ci >> 2, c = ci & 3;
            const int gr = row0 + r;
            sa[i] = (FULL_TILE || gr < static_cast<int>(M))
                  ? __ldg(reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(gr) * K + k0 + 8 * c))
                  : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < B_ITER; ++i) {
            const int ci = tid + i * T;
            const int col = ci >> 2, c = ci & 3;
            const int gc = col0 + col;
            if (FULL_TILE || gc < static_cast<int>(N)) {
                const uint8_t* pw = hsq_codes + static_cast<size_t>(gc) * code_stride;
                const int gk = k0 + 8 * c;
                sbl[i] = __ldg(reinterpret_cast<const uint32_t*>(pw + (gk >> 1)));
                sbs[i] = __ldg(sub_u4 + static_cast<size_t>(gc) * sub_stride + static_cast<size_t>(s));
            } else {
                sbl[i] = 0u;
                sbs[i] = 0u;
            }
        }
    };

    auto store = [&](int buf) {
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
#pragma unroll
        for (int i = 0; i < A_ITER; ++i) {
            const int ci = tid + i * T;
            const int r = ci >> 2, c = ci & 3;
            sm70_sts128(base + static_cast<uint32_t>(r * 64 + 16 * (c ^ sm70_swz(r))),
                        sm70_i8x8_to_f16x8(sa[i]));
        }
#pragma unroll
        for (int i = 0; i < B_ITER; ++i) {
            const int ci = tid + i * T;
            const int col = ci >> 2, c = ci & 3;
            const uint32_t mg4 = (c & 2) ? static_cast<uint32_t>(sbs[i] >> 4u)
                                         : static_cast<uint32_t>(sbs[i] & 0x0Fu);
            const uint4 bh = (FULL_TILE || col0 + col < static_cast<int>(N))
                ? sm70_hsq4_g16_x8_to_f16x8(sm_tab_h, sbl[i], mg4)
                : make_uint4(0u, 0u, 0u, 0u);
            sm70_sts128(base + static_cast<uint32_t>(BM * 64 + col * 64 + 16 * (c ^ sm70_swz(col))), bh);
        }
    };

    fetch(0);
    store(0);
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
        if (s + 1 < steps) fetch(s + 1);

        if constexpr (BLK128) {
            if ((s & 3) == 2 && s + 2 < steps) {
                const uint32_t nkb = static_cast<uint32_t>((s >> 2) + 1);
                const int sbuf = static_cast<int>(nkb & 1u);
                if (tid < BM) {
                    sm_as[sbuf][tid] = (FULL_TILE || row0 + tid < static_cast<int>(M))
                        ? __ldg(act_scales + static_cast<size_t>(row0 + tid) * nb + nkb)
                        : 0.0f;
                }
            }
        }

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 bf[2], af[2];
            bf[0] = sm70_lds128(base + b_off[0] + static_cast<uint32_t>(16 * (c ^ b_swz[0])));
            bf[1] = sm70_lds128(base + b_off[1] + static_cast<uint32_t>(16 * (c ^ b_swz[1])));
            af[0] = sm70_lds128(base + a_off[0] + static_cast<uint32_t>(16 * (c ^ a_swz[0])));
            af[1] = sm70_lds128(base + a_off[1] + static_cast<uint32_t>(16 * (c ^ a_swz[1])));
            sm70_mma884(iacc[0], af[0].x, af[0].y, bf[0].x, bf[0].y);
            sm70_mma884(iacc[1], af[0].x, af[0].y, bf[1].x, bf[1].y);
            sm70_mma884(iacc[2], af[1].x, af[1].y, bf[0].x, bf[0].y);
            sm70_mma884(iacc[3], af[1].x, af[1].y, bf[1].x, bf[1].y);
            sm70_mma884(iacc[0], af[0].z, af[0].w, bf[0].z, bf[0].w);
            sm70_mma884(iacc[1], af[0].z, af[0].w, bf[1].z, bf[1].w);
            sm70_mma884(iacc[2], af[1].z, af[1].w, bf[0].z, bf[0].w);
            sm70_mma884(iacc[3], af[1].z, af[1].w, bf[1].z, bf[1].w);
        }

        if ((s & 3) == 3) {
            if constexpr (BLK128) {
                const int sbuf = (s >> 2) & 1;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int rl0 = 32 * wm + 16 * mi + 8 * (q & 1) + lr;
                    const float a0 = sm_as[sbuf][rl0];
                    const float a1 = sm_as[sbuf][rl0 + 2];
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        float* it = iacc[2 * mi + ni];
                        float* ft = acc.f[2 * mi + ni];
                        ft[0] = __fadd_rn(ft[0], __fmul_rn(it[0], a0));
                        ft[1] = __fadd_rn(ft[1], __fmul_rn(it[1], a0));
                        ft[2] = __fadd_rn(ft[2], __fmul_rn(it[2], a1));
                        ft[3] = __fadd_rn(ft[3], __fmul_rn(it[3], a1));
                        ft[4] = __fadd_rn(ft[4], __fmul_rn(it[4], a0));
                        ft[5] = __fadd_rn(ft[5], __fmul_rn(it[5], a0));
                        ft[6] = __fadd_rn(ft[6], __fmul_rn(it[6], a1));
                        ft[7] = __fadd_rn(ft[7], __fmul_rn(it[7], a1));
#pragma unroll
                        for (int j = 0; j < 8; ++j) it[j] = 0.0f;
                    }
                }
            } else {
                // Exact int32 accumulation per K=128 block (|d_kb| <= 2^21 << 2^24 is exact in FP32).
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc.i[t][j] += __float2int_rn(iacc[t][j]);
                        iacc[t][j] = 0.0f;
                    }
                }
            }
        }

        if (s + 1 < steps) {
            store(buf ^ 1);
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr0 = row0 + 32 * wm + 16 * mi + 8 * (q & 1) + lr;
        const int gr1 = gr0 + 2;
        const float as0 = (!BLK128 && (FULL_TILE || gr0 < static_cast<int>(M))) ? __ldg(act_scales + gr0) : 0.0f;
        const float as1 = (!BLK128 && (FULL_TILE || gr1 < static_cast<int>(M))) ? __ldg(act_scales + gr1) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gc0 = col0 + 32 * wn + 16 * ni + 8 * (q >> 1) + cc;
            const float w0 = (FULL_TILE || gc0 + 0 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 0)) : 0.0f;
            const float w1 = (FULL_TILE || gc0 + 1 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 1)) : 0.0f;
            const float w4 = (FULL_TILE || gc0 + 4 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 4)) : 0.0f;
            const float w5 = (FULL_TILE || gc0 + 5 < static_cast<int>(N)) ? f16_to_f32(__ldg(super_f16 + gc0 + 5)) : 0.0f;
            float v0, v1, v2, v3, v4, v5, v6, v7;
            if constexpr (BLK128) {
                const float* ft = acc.f[2 * mi + ni];
                v0 = __fmul_rn(ft[0], w0);
                v1 = __fmul_rn(ft[1], w1);
                v2 = __fmul_rn(ft[2], w0);
                v3 = __fmul_rn(ft[3], w1);
                v4 = __fmul_rn(ft[4], w4);
                v5 = __fmul_rn(ft[5], w5);
                v6 = __fmul_rn(ft[6], w4);
                v7 = __fmul_rn(ft[7], w5);
            } else {
                const int32_t* it = acc.i[2 * mi + ni];
                v0 = __fmul_rn(__fmul_rn(static_cast<float>(it[0]), as0), w0);
                v1 = __fmul_rn(__fmul_rn(static_cast<float>(it[1]), as0), w1);
                v2 = __fmul_rn(__fmul_rn(static_cast<float>(it[2]), as1), w0);
                v3 = __fmul_rn(__fmul_rn(static_cast<float>(it[3]), as1), w1);
                v4 = __fmul_rn(__fmul_rn(static_cast<float>(it[4]), as0), w4);
                v5 = __fmul_rn(__fmul_rn(static_cast<float>(it[5]), as0), w5);
                v6 = __fmul_rn(__fmul_rn(static_cast<float>(it[6]), as1), w4);
                v7 = __fmul_rn(__fmul_rn(static_cast<float>(it[7]), as1), w5);
            }
            if constexpr (FULL_TILE) {
                float* r0 = out_C + static_cast<size_t>(gr0) * N + gc0;
                float* r1 = out_C + static_cast<size_t>(gr1) * N + gc0;
                r0[0] = v0; r0[1] = v1; r0[4] = v4; r0[5] = v5;
                r1[0] = v2; r1[1] = v3; r1[4] = v6; r1[5] = v7;
            } else {
                if (gr0 < static_cast<int>(M)) {
                    if (gc0 + 0 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 0] = v0;
                    if (gc0 + 1 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 1] = v1;
                    if (gc0 + 4 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 4] = v4;
                    if (gc0 + 5 < static_cast<int>(N)) out_C[static_cast<size_t>(gr0) * N + gc0 + 5] = v5;
                }
                if (gr1 < static_cast<int>(M)) {
                    if (gc0 + 0 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 0] = v2;
                    if (gc0 + 1 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 1] = v3;
                    if (gc0 + 4 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 4] = v6;
                    if (gc0 + 5 < static_cast<int>(N)) out_C[static_cast<size_t>(gr1) * N + gc0 + 5] = v7;
                }
            }
        }
    }
}
#endif
template <bool BLK128>
static __device__ __forceinline__ void hsq4_g16_prefill_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint8_t* __restrict__ hsq_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq_scales);
    const uint8_t* sub_u4 = hsq_scales + static_cast<size_t>(N) * 2u;
    const uint32_t nb = K >> 7u;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    const uint32_t tile_n = blockIdx.x;
    const uint32_t tile_m = blockIdx.y;
    const uint32_t bm = tile_m * BM;
    const uint32_t bn = tile_n * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t n_stages = K >> 6u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];
    __shared__ int8_t sm_hsq4_tab[256];
    sm_hsq4_tab[tid] = d_hsq4_g16_tab[tid];

    int32_t iacc[2][4][4];
    float facc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) { iacc[mi][ni][r] = 0; facc[mi][ni][r] = 0.0f; }

    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k = tid & 3u;
    const uint32_t a_c = q_k << 4u;
    const uint32_t gr = bn + r_loc;
    const bool valid_gr = (gr < N);

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void*)(act_i8 + static_cast<size_t>(bm + r_loc) * K + k0 + a_c) : (const void*)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void*)(act_i8 + static_cast<size_t>(bm + r_loc + 64u) * K + k0 + a_c) : (const void*)act_i8, va1);
        ptx_cp_async_commit();
    };

    auto unpack_w = [&](uint32_t st, uint32_t k0) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&smW[st][r_loc][a_c]);
        if (valid_gr) {
            const uint32_t* cp32 = reinterpret_cast<const uint32_t*>(hsq_codes + static_cast<size_t>(gr) * (K >> 1u) + (k0 >> 1u) + (q_k << 3u));
            const uint8_t sb = __ldg(sub_u4 + static_cast<size_t>(gr) * (K >> 5u) + (k0 >> 5u) + (q_k >> 1u));
            const uint32_t m_off = static_cast<uint32_t>((q_k & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
            const int8_t* rl = sm_hsq4_tab + m_off;
            const uint32_t w0 = cp32[0];
            const uint32_t w1 = cp32[1];
            dst32[0] = hsq4_g16_pack4(w0 & 0xFFFFu, rl);
            dst32[1] = hsq4_g16_pack4(w0 >> 16u,    rl);
            dst32[2] = hsq4_g16_pack4(w1 & 0xFFFFu, rl);
            dst32[3] = hsq4_g16_pack4(w1 >> 16u,    rl);
        } else {
            *reinterpret_cast<uint4*>(dst32) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_load_a(0u, 0u);
    __syncthreads();
    unpack_w(0u, 0u);
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        if (has_next) issue_load_a(cur ^ 1u, (s + 1u) << 6u);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 4u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + tid4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if constexpr (BLK128) {
            if ((s & 1u) == 1u) {
                const uint32_t kb = s >> 1u;
                const uint32_t r00 = bm + warp_m + gid;
                const uint32_t r01 = r00 + 8u;
                const uint32_t r10 = r00 + 16u;
                const uint32_t r11 = r10 + 8u;
                const float as00 = (r00 < M) ? __ldg(act_scales + static_cast<size_t>(r00) * nb + kb) : 0.0f;
                const float as01 = (r01 < M) ? __ldg(act_scales + static_cast<size_t>(r01) * nb + kb) : 0.0f;
                const float as10 = (r10 < M) ? __ldg(act_scales + static_cast<size_t>(r10) * nb + kb) : 0.0f;
                const float as11 = (r11 < M) ? __ldg(act_scales + static_cast<size_t>(r11) * nb + kb) : 0.0f;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    facc[0][ni][0] = __fadd_rn(facc[0][ni][0], __fmul_rn(static_cast<float>(iacc[0][ni][0]), as00));
                    facc[0][ni][1] = __fadd_rn(facc[0][ni][1], __fmul_rn(static_cast<float>(iacc[0][ni][1]), as00));
                    facc[0][ni][2] = __fadd_rn(facc[0][ni][2], __fmul_rn(static_cast<float>(iacc[0][ni][2]), as01));
                    facc[0][ni][3] = __fadd_rn(facc[0][ni][3], __fmul_rn(static_cast<float>(iacc[0][ni][3]), as01));
                    facc[1][ni][0] = __fadd_rn(facc[1][ni][0], __fmul_rn(static_cast<float>(iacc[1][ni][0]), as10));
                    facc[1][ni][1] = __fadd_rn(facc[1][ni][1], __fmul_rn(static_cast<float>(iacc[1][ni][1]), as10));
                    facc[1][ni][2] = __fadd_rn(facc[1][ni][2], __fmul_rn(static_cast<float>(iacc[1][ni][2]), as11));
                    facc[1][ni][3] = __fadd_rn(facc[1][ni][3], __fmul_rn(static_cast<float>(iacc[1][ni][3]), as11));
                    iacc[0][ni][0] = iacc[0][ni][1] = iacc[0][ni][2] = iacc[0][ni][3] = 0;
                    iacc[1][ni][0] = iacc[1][ni][1] = iacc[1][ni][2] = iacc[1][ni][3] = 0;
                }
            }
        }
        if (has_next) {
            unpack_w(cur ^ 1u, (s + 1u) << 6u);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float as0 = (!BLK128 && r0 < M) ? __ldg(act_scales + r0) : 0.0f;
        const float as1 = (!BLK128 && r1 < M) ? __ldg(act_scales + r1) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ws0 = (c0 < N) ? f16_to_f32(__ldg(super_f16 + c0)) : 0.0f;
            const float ws1 = (c1 < N) ? f16_to_f32(__ldg(super_f16 + c1)) : 0.0f;
            if (r0 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r0) * N + c0] = BLK128 ? __fmul_rn(facc[mi][ni][0], ws0) : __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][0]), as0), ws0);
                if (c1 < N) out_C[static_cast<size_t>(r0) * N + c1] = BLK128 ? __fmul_rn(facc[mi][ni][1], ws1) : __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][1]), as0), ws1);
            }
            if (r1 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r1) * N + c0] = BLK128 ? __fmul_rn(facc[mi][ni][2], ws0) : __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][2]), as1), ws0);
                if (c1 < N) out_C[static_cast<size_t>(r1) * N + c1] = BLK128 ? __fmul_rn(facc[mi][ni][3], ws1) : __fmul_rn(__fmul_rn(static_cast<float>(iacc[mi][ni][3]), as1), ws1);
            }
        }
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    // Volta sm_70 HMMA.884 biased16 exact-integer prefill (BM=128, BN=64, BK=32, 256 thr, 2 CTAs/SM).
    if (M == 0u || N == 0u || K == 0u) return;
    constexpr int BM = 128, BN = 64, SB = (BM + BN) * 64;
    (void)BN;
    __shared__ __align__(16) uint8_t  sm_buf[2 * SB];
    __shared__ __align__(16) uint16_t sm_tab_h[256];
    __shared__ __align__(16) float    sm_as[2][BM];

    const int tid  = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * BM;
    sm_tab_h[tid] = __half_as_ushort(__float2half_rn(static_cast<float>(d_hsq4_g16_tab[tid])));
    if constexpr (BLK128) {
        if (tid < BM) {
            sm_as[0][tid] = (row0 + tid < static_cast<int>(M))
                ? __ldg(act_scales + static_cast<size_t>(row0 + tid) * nb)
                : 0.0f;
        }
    }
    __syncthreads();

    // Dispatch single body (avoids dual-body register pressure / spilling under launch_bounds(256, 2)).
    hsq4_g16_sm70_prefill_body<BLK128, false>(
        act_i8, act_scales, hsq_codes, super_f16, sub_u4,
        sm_buf, sm_tab_h, sm_as, out_C, M, N, K);
#else
    // Generic fallback (grid covers (ceil(N/64), ceil(M/128)), 256 threads).
    const uint32_t bm = blockIdx.y * 128u;
    const uint32_t bn = blockIdx.x * 64u;
    const uint32_t tid = threadIdx.x;
    __shared__ int8_t sm_hsq4_tab[256];
    sm_hsq4_tab[tid] = d_hsq4_g16_tab[tid];
    __syncthreads();
    for (uint32_t idx = tid; idx < 128u * 64u; idx += 256u) {
        const uint32_t rm = idx >> 6u;
        const uint32_t rn = idx & 63u;
        const uint32_t m = bm + rm;
        const uint32_t n = bn + rn;
        if (m >= M || n >= N) continue;
        const uint32_t* codes32 = reinterpret_cast<const uint32_t*>(hsq_codes + static_cast<size_t>(n) * (K >> 1u));
        const uint8_t* sub_row = sub_u4 + static_cast<size_t>(n) * (K >> 5u);
        const int8_t* a_row = act_i8 + static_cast<size_t>(m) * K;
        float facc = 0.0f;
        int32_t iacc = 0;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            int32_t d = 0;
            for (uint32_t g16 = 0u; g16 < 8u; ++g16) {
                const uint8_t sub_byte = __ldg(sub_row + kb * 4u + (g16 >> 1u));
                const uint32_t mg4 = (g16 & 1u) ? static_cast<uint32_t>(sub_byte >> 4u) : static_cast<uint32_t>(sub_byte & 0x0Fu);
                const int8_t* rl = sm_hsq4_tab + (mg4 << 4u);
                const uint32_t w32a = __ldg(codes32 + kb * 16u + g16 * 2u + 0u);
                const uint32_t w32b = __ldg(codes32 + kb * 16u + g16 * 2u + 1u);
                const uint4 a16 = *reinterpret_cast<const uint4*>(a_row + (kb << 7u) + (g16 << 4u));
                d = __dp4a(static_cast<int>(a16.x), static_cast<int>(hsq4_g16_pack4(w32a & 0xFFFFu, rl)), d);
                d = __dp4a(static_cast<int>(a16.y), static_cast<int>(hsq4_g16_pack4(w32a >> 16u,    rl)), d);
                d = __dp4a(static_cast<int>(a16.z), static_cast<int>(hsq4_g16_pack4(w32b & 0xFFFFu, rl)), d);
                d = __dp4a(static_cast<int>(a16.w), static_cast<int>(hsq4_g16_pack4(w32b >> 16u,    rl)), d);
            }
            if constexpr (BLK128) {
                facc = __fadd_rn(facc, __fmul_rn(static_cast<float>(d), __ldg(act_scales + static_cast<size_t>(m) * nb + kb)));
            } else {
                iacc += d;
            }
        }
        const float ws = f16_to_f32(__ldg(super_f16 + n));
        out_C[static_cast<size_t>(m) * N + n] = BLK128
            ? __fmul_rn(facc, ws)
            : __fmul_rn(__fmul_rn(static_cast<float>(iacc), __ldg(act_scales + m)), ws);
    }
#endif
}

// =========================================================================
// Uniform HI6_G128 Decode & Prefill (for NemoChonk HI6_G128 on sm_80+/sm_121a/sm_70)
// =========================================================================
template <int MAX_M>
static __device__ __forceinline__ void hi6_unif_decode_impl(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes,
    const uint16_t* __restrict__ hi_scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = static_cast<size_t>(K >> 1u);
    const size_t row_stride = lo_bytes + static_cast<size_t>(K >> 2u);

    if constexpr (MAX_M == 1) {
        const uint32_t n = blockIdx.x * 4u + warp_id;
        if (n >= N) return;
        const uint8_t* rp = hi6_codes + static_cast<size_t>(n) * row_stride;
        const uint16_t* sf = hi_scales_f16 + static_cast<size_t>(n) * nb;
        float facc = 0.0f;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const uint32_t k_idx = (kb << 7u) + (lane << 2u);
            const uint32_t lo16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp + (k_idx >> 1u)));
            const uint32_t h8 = static_cast<uint32_t>(rp[lo_bytes + (k_idx >> 2u)]);
            const uint32_t w4 = hi6_unif_pack4(lo16, h8);
            const uint32_t a4 = *reinterpret_cast<const uint32_t*>(act_i8 + k_idx);
            int32_t d = __dp4a(static_cast<int>(a4), static_cast<int>(w4), 0);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 16);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            if (lane == 0u) {
                const float ws = f16_to_f32(__ldg(sf + kb));
                const float as = __ldg(act_scales_blk128 + kb);
                facc = __fadd_rn(facc, __fmul_rn(__fmul_rn(static_cast<float>(d), as), ws));
            }
        }
        if (lane == 0u) out_C[n] = facc;
    } else {
        const uint32_t half_id = lane >> 4u;
        const uint32_t l16 = lane & 15u;
        const uint32_t n = blockIdx.x * 8u + warp_id * 2u + half_id;
        const bool valid_n = (n < N);
        const uint32_t safe_n = valid_n ? n : 0u;
        const uint8_t* rp = hi6_codes + static_cast<size_t>(safe_n) * row_stride;
        const uint16_t* sf = hi_scales_f16 + static_cast<size_t>(safe_n) * nb;

        float facc[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) facc[m] = 0.0f;

        for (uint32_t kb = 0u; kb < nb; ++kb) {
            const uint32_t k_idx = (kb << 7u) + (l16 << 3u);
            const uint32_t lo32 = valid_n ? *reinterpret_cast<const uint32_t*>(rp + (k_idx >> 1u)) : 0u;
            const uint32_t hi16 = valid_n ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp + lo_bytes + (k_idx >> 2u))) : 0u;
            const uint32_t w0 = hi6_unif_pack4(lo32 & 0xFFFFu, hi16 & 0xFFu);
            const uint32_t w1 = hi6_unif_pack4(lo32 >> 16u, hi16 >> 8u);
            const float ws = valid_n ? f16_to_f32(__ldg(sf + kb)) : 0.0f;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (static_cast<uint32_t>(m) < M) {
                    const uint2 a8 = *reinterpret_cast<const uint2*>(act_i8 + static_cast<size_t>(m) * K + k_idx);
                    int32_t d = __dp4a(static_cast<int>(a8.x), static_cast<int>(w0), 0);
                    d = __dp4a(static_cast<int>(a8.y), static_cast<int>(w1), d);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 8);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
                    d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
                    if (l16 == 0u && valid_n) {
                        const float as = __ldg(act_scales_blk128 + static_cast<size_t>(m) * nb + kb);
                        facc[m] = __fadd_rn(facc[m], __fmul_rn(__fmul_rn(static_cast<float>(d), as), ws));
                    }
                }
            }
        }
        if (l16 == 0u && valid_n) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (static_cast<uint32_t>(m) < M) out_C[static_cast<size_t>(m) * N + n] = facc[m];
            }
        }
    }
}

// Helper: exact single-row BLK128 HSQ4_GAUSS_G16 warp dot (32 lanes/warp, ascending kb, 0-ULP).
static __device__ __forceinline__ float hsq4_moe_warp_dot_blk128(
    const uint2* __restrict__ sm_half,
    const int8_t* __restrict__ act_row,
    const float* __restrict__ act_sc_row,
    const uint8_t* __restrict__ codes_row,
    const uint8_t* __restrict__ sub_row,
    float super_w,
    uint32_t K,
    uint32_t lane) {
    const uint32_t nb = K >> 7u;
    const uint32_t sub_id = lane >> 2u;    // 0..7
    const uint32_t sub_lane = lane & 3u;   // 0..3
    const uint32_t n_iters = nb >> 3u;     // 1024-elem iters
    const uint32_t base_c_off = lane << 4u;
    const uint32_t base_k = lane << 5u;

    float facc = 0.0f;
    if (n_iters > 0u) {
        uint4 c_cur = __ldcs(reinterpret_cast<const uint4*>(codes_row + base_c_off));
        uint8_t sb_cur = __ldcs(sub_row + lane);
        float as_cur = (sub_lane == 0u) ? __ldg(act_sc_row + sub_id) : 0.0f;
#pragma unroll 1
        for (uint32_t it = 0u; it < n_iters; ++it) {
            uint4 c_nxt;
            uint8_t sb_nxt = 0u;
            float as_nxt = 0.0f;
            if (it + 1u < n_iters) {
                const uint32_t nit = it + 1u;
                c_nxt = __ldcs(reinterpret_cast<const uint4*>(codes_row + nit * 512u + base_c_off));
                sb_nxt = __ldcs(sub_row + nit * 32u + lane);
                if (sub_lane == 0u) as_nxt = __ldg(act_sc_row + nit * 8u + sub_id);
            }
            const uint32_t k_idx = it * 1024u + base_k;
            const uint2 t0 = sm_half[sb_cur & 0x0Fu];
            const uint2 t1 = sm_half[sb_cur >> 4u];
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_row + k_idx));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(act_row + k_idx + 16u));
            int32_t d = 0;
            d = __dp4a(static_cast<int>(a0.x), static_cast<int>(hsq4_g16_pack4_prmt(t0, c_cur.x & 0xFFFFu)), d);
            d = __dp4a(static_cast<int>(a0.y), static_cast<int>(hsq4_g16_pack4_prmt(t0, c_cur.x >> 16u)),    d);
            d = __dp4a(static_cast<int>(a0.z), static_cast<int>(hsq4_g16_pack4_prmt(t0, c_cur.y & 0xFFFFu)), d);
            d = __dp4a(static_cast<int>(a0.w), static_cast<int>(hsq4_g16_pack4_prmt(t0, c_cur.y >> 16u)),    d);
            d = __dp4a(static_cast<int>(a1.x), static_cast<int>(hsq4_g16_pack4_prmt(t1, c_cur.z & 0xFFFFu)), d);
            d = __dp4a(static_cast<int>(a1.y), static_cast<int>(hsq4_g16_pack4_prmt(t1, c_cur.z >> 16u)),    d);
            d = __dp4a(static_cast<int>(a1.z), static_cast<int>(hsq4_g16_pack4_prmt(t1, c_cur.w & 0xFFFFu)), d);
            d = __dp4a(static_cast<int>(a1.w), static_cast<int>(hsq4_g16_pack4_prmt(t1, c_cur.w >> 16u)),    d);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            const float term = (sub_lane == 0u) ? __fmul_rn(static_cast<float>(d), as_cur) : 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 2));
                if (lane == 0u) facc = __fadd_rn(facc, tb);
            }
            c_cur = c_nxt;
            sb_cur = sb_nxt;
            as_cur = as_nxt;
        }
    }

    uint32_t kb_tail = n_iters << 3u;
    if (kb_tail + 4u <= nb) {
        const uint2 w2 = __ldcs(reinterpret_cast<const uint2*>(codes_row + kb_tail * 64u + (lane << 3u)));
        const uint8_t sb = __ldcs(sub_row + kb_tail * 4u + (lane >> 1u));
        const uint32_t mg4 = (lane & 1u) ? static_cast<uint32_t>(sb >> 4u) : static_cast<uint32_t>(sb & 0x0Fu);
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_row + kb_tail * 128u + (lane << 4u)));
        const uint2 t = sm_half[mg4];
        int32_t d = 0;
        d = __dp4a(static_cast<int>(a0.x), static_cast<int>(hsq4_g16_pack4_prmt(t, w2.x & 0xFFFFu)), d);
        d = __dp4a(static_cast<int>(a0.y), static_cast<int>(hsq4_g16_pack4_prmt(t, w2.x >> 16u)),    d);
        d = __dp4a(static_cast<int>(a0.z), static_cast<int>(hsq4_g16_pack4_prmt(t, w2.y & 0xFFFFu)), d);
        d = __dp4a(static_cast<int>(a0.w), static_cast<int>(hsq4_g16_pack4_prmt(t, w2.y >> 16u)),    d);
        const uint32_t g8 = lane >> 3u;
        const uint32_t l8 = lane & 7u;
        d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
        d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
        d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
        const float term = (l8 == 0u) ? __fmul_rn(static_cast<float>(d), __ldg(act_sc_row + kb_tail + g8)) : 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 3));
            if (lane == 0u) facc = __fadd_rn(facc, tb);
        }
        kb_tail += 4u;
    }

    for (uint32_t kb = kb_tail; kb < nb; ++kb) {
        const uint32_t k_idx = (kb << 7u) + (lane << 2u);
        const uint32_t u16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(codes_row + (k_idx >> 1u)));
        const uint8_t sb = sub_row[k_idx >> 5u];
        const uint32_t mg4 = ((k_idx >> 4u) & 1u) ? static_cast<uint32_t>(sb >> 4u) : static_cast<uint32_t>(sb & 0x0Fu);
        const uint32_t a4 = *reinterpret_cast<const uint32_t*>(act_row + k_idx);
        int32_t d = __dp4a(static_cast<int>(a4), static_cast<int>(hsq4_g16_pack4_prmt(sm_half[mg4], u16)), 0);
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) d += __shfl_down_sync(0xFFFFFFFFu, d, m);
        if (lane == 0u) facc = __fadd_rn(facc, __fmul_rn(static_cast<float>(d), __ldg(act_sc_row + kb)));
    }
    return __fmul_rn(facc, super_w);
}

} // namespace tf_sioq_hsq4

extern "C" {

// BF16/FP16 activation optional SplitMix64 sign + exact FWHT-128 + symmetric INT8 quantization.
// Grid: (M, 1, 1), Block: (128, 1, 1).
// flags: bit 0 = use_rot, bit 1 = blk128 (1=I8_BLK128, 0=I8_ROT), bit 2 = input_is_fp16.
__global__ void __launch_bounds__(128) tf_sioq_bf16_fwht_quant_i8(
    const uint16_t* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale,
    uint32_t M, uint32_t K, uint32_t x_stride, uint32_t flags) {
    using namespace tf_sioq_hsq4;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_rot = (flags & 1u) != 0u;
    const bool blk128 = (flags & 2u) != 0u;
    const bool is_f16 = (flags & 4u) != 0u;

    const uint16_t* x_row = x_in + static_cast<size_t>(row) * x_stride;
    int8_t* q_row = act_i8 + static_cast<size_t>(row) * K;

    if (blk128) {
        float* s_row = act_scale + static_cast<size_t>(row) * nb;
        for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
            const uint32_t off = (kb << 7u) + (lane << 2u);
            float4 v = load_x4(x_row, off, is_f16);
            if (use_rot) {
                const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
                v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
                fwht128_exact_warp4(v, lane);
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            const float inv_sc = 1.0f / sc;
            if (lane == 0u) s_row[kb] = sc;
            *reinterpret_cast<char4*>(q_row + off) = make_char4(
                clamp_i8_rn(v.x * inv_sc),
                clamp_i8_rn(v.y * inv_sc),
                clamp_i8_rn(v.z * inv_sc),
                clamp_i8_rn(v.w * inv_sc));
        }
        return;
    }

    float row_amax = 0.0f;
    for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x4(x_row, off, is_f16);
        if (use_rot) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
            fwht128_exact_warp4(v, lane);
        }
        row_amax = fmaxf(row_amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) row_amax = fmaxf(row_amax, __shfl_xor_sync(0xFFFFFFFFu, row_amax, m));
    __shared__ float sm_amax[4];
    if (lane == 0u) sm_amax[warp_id] = row_amax;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_amax[0], sm_amax[1]), fmaxf(sm_amax[2], sm_amax[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0u) act_scale[row] = sc;

    for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = load_x4(x_row, off, is_f16);
        if (use_rot) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
            fwht128_exact_warp4(v, lane);
        }
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_i8_rn(v.x * inv_sc),
            clamp_i8_rn(v.y * inv_sc),
            clamp_i8_rn(v.z * inv_sc),
            clamp_i8_rn(v.w * inv_sc));
    }
}

// Convert FP32 GEMM output [M, N] -> strided BF16/FP16 [M, y_stride] (or strided FP32 if out_dtype == 2).
// Grid: (ceil(N/256), M, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) tf_sioq_f32_to_out(
    const float* __restrict__ src,
    void* __restrict__ dst,
    uint32_t M, uint32_t N, uint32_t y_stride, uint32_t out_dtype) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= N || r >= M) return;
    const float v = src[static_cast<size_t>(r) * N + c];
    const size_t di = static_cast<size_t>(r) * y_stride + c;
    if (out_dtype == 2u) {
        reinterpret_cast<float*>(dst)[di] = v;
    } else if (out_dtype == 1u) {
        reinterpret_cast<uint16_t*>(dst)[di] = tf_sioq_hsq4::f32_to_f16_bits(v);
    } else {
        reinterpret_cast<uint16_t*>(dst)[di] = tf_sioq_hsq4::f32_to_bf16_bits(v);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
#define TF_HSQ4_DECODE_M1_LB __launch_bounds__(128, 10)
#else
#define TF_HSQ4_DECODE_M1_LB __launch_bounds__(128)
#endif
__global__ void TF_HSQ4_DECODE_M1_LB tf_sioq_hsq4_g16_decode_m1_blk128(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<1, true>(a, as, c, s, out, M, N, K);
}
__global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m4_blk128(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<4, true>(a, as, c, s, out, M, N, K);
}
__global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m8_blk128(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<8, true>(a, as, c, s, out, M, N, K);
}
__global__ void TF_HSQ4_DECODE_M1_LB tf_sioq_hsq4_g16_decode_m1_rot(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<1, false>(a, as, c, s, out, M, N, K);
}
#undef TF_HSQ4_DECODE_M1_LB
__global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m4_rot(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<4, false>(a, as, c, s, out, M, N, K);
}
__global__ void __launch_bounds__(128) tf_sioq_hsq4_g16_decode_m8_rot(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_decode_impl<8, false>(a, as, c, s, out, M, N, K);
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
#define TF_HSQ4_PREFILL_LB __launch_bounds__(256, 2)
#else
#define TF_HSQ4_PREFILL_LB __launch_bounds__(256)
#endif
__global__ void TF_HSQ4_PREFILL_LB tf_sioq_hsq4_g16_prefill_blk128(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_prefill_impl<true>(a, as, c, s, out, M, N, K);
}
__global__ void TF_HSQ4_PREFILL_LB tf_sioq_hsq4_g16_prefill_rot(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint8_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hsq4_g16_prefill_impl<false>(a, as, c, s, out, M, N, K);
}
#undef TF_HSQ4_PREFILL_LB

__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m1(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint16_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hi6_unif_decode_impl<1>(a, as, c, s, out, M, N, K);
}
__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m4(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint16_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hi6_unif_decode_impl<4>(a, as, c, s, out, M, N, K);
}
__global__ void __launch_bounds__(128) tf_sioq_hi6_unif_decode_m8(
    const int8_t* __restrict__ a, const float* __restrict__ as,
    const uint8_t* __restrict__ c, const uint16_t* __restrict__ s,
    float* __restrict__ out, uint32_t M, uint32_t N, uint32_t K) {
    tf_sioq_hsq4::hi6_unif_decode_impl<8>(a, as, c, s, out, M, N, K);
}

__global__ void __launch_bounds__(256) tf_sioq_hi6_unif_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales_blk128,
    const uint8_t* __restrict__ hi6_codes,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
    using namespace tf_sioq_hsq4;
    const uint32_t nb = K >> 7u;
    const size_t lo_bytes = static_cast<size_t>(K >> 1u);
    const size_t row_stride = lo_bytes + static_cast<size_t>(K >> 2u);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 16;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;
    const uint32_t n_stages = K >> 6u;

    __shared__ int8_t smA[2][BM][BK + PAD];
    __shared__ int8_t smW[2][BN][BK + PAD];

    int32_t iacc[2][4][4];
    float facc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) { iacc[mi][ni][r] = 0; facc[mi][ni][r] = 0.0f; }

    const uint32_t r_loc = tid >> 2u;
    const uint32_t q_k = tid & 3u;
    const uint32_t a_c = q_k << 4u;
    const uint32_t gr = bn + r_loc;
    const bool valid_gr = (gr < N);
    const uint8_t* w_rp = valid_gr ? (hi6_codes + static_cast<size_t>(gr) * row_stride) : hi6_codes;

    auto issue_load_a = [&](uint32_t st, uint32_t k0) {
        const bool va0 = (bm + r_loc < M);
        const bool va1 = (bm + r_loc + 64u < M);
        ptx_cp_async_16(&smA[st][r_loc][a_c],       va0 ? (const void*)(act_i8 + static_cast<size_t>(bm + r_loc) * K + k0 + a_c) : (const void*)act_i8, va0);
        ptx_cp_async_16(&smA[st][r_loc + 64u][a_c], va1 ? (const void*)(act_i8 + static_cast<size_t>(bm + r_loc + 64u) * K + k0 + a_c) : (const void*)act_i8, va1);
        ptx_cp_async_commit();
    };
    auto store_unpacked_w = [&](uint32_t st, uint2 lo8, uint32_t hi4) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(&smW[st][r_loc][a_c]);
        if (valid_gr) {
            dst32[0] = hi6_unif_pack4(lo8.x & 0xFFFFu, (hi4 >>  0u) & 0xFFu);
            dst32[1] = hi6_unif_pack4(lo8.x >> 16u,    (hi4 >>  8u) & 0xFFu);
            dst32[2] = hi6_unif_pack4(lo8.y & 0xFFFFu, (hi4 >> 16u) & 0xFFu);
            dst32[3] = hi6_unif_pack4(lo8.y >> 16u,    (hi4 >> 24u) & 0xFFu);
        } else {
            *reinterpret_cast<uint4*>(dst32) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_load_a(0u, 0u);
    {
        uint2 lo8 = valid_gr ? *reinterpret_cast<const uint2*>(w_rp + (a_c >> 1u)) : make_uint2(0u, 0u);
        uint32_t hi4 = valid_gr ? *reinterpret_cast<const uint32_t*>(w_rp + lo_bytes + (a_c >> 2u)) : 0u;
        store_unpacked_w(0u, lo8, hi4);
    }
    ptx_cp_async_wait<0>();
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const bool has_next = (s + 1u < n_stages);
        uint2 next_lo8 = make_uint2(0u, 0u);
        uint32_t next_hi4 = 0u;
        if (has_next) {
            const uint32_t next_k0 = (s + 1u) << 6u;
            issue_load_a(cur ^ 1u, next_k0);
            if (valid_gr) {
                const uint32_t kk = next_k0 + a_c;
                next_lo8 = *reinterpret_cast<const uint2*>(w_rp + (kk >> 1u));
                next_hi4 = *reinterpret_cast<const uint32_t*>(w_rp + lo_bytes + (kk >> 2u));
            }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 32u;
            uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mb = warp_m + mi * 16u;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + tid4 * 4u]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + tid4 * 4u]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid][k_sub + 16u + tid4 * 4u]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][mb + gid + 8u][k_sub + 16u + tid4 * 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nb_off = warp_n + ni * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + tid4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smW[cur][nb_off + gid][k_sub + 16u + tid4 * 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ptx_mma_m16n8k32_s8(
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                        iacc[mi][ni][0], iacc[mi][ni][1], iacc[mi][ni][2], iacc[mi][ni][3]);
                }
            }
        }
        if ((s & 1u) == 1u) {
            const uint32_t kb = s >> 1u;
            const uint32_t r00 = bm + warp_m + gid;
            const uint32_t r01 = r00 + 8u;
            const uint32_t r10 = r00 + 16u;
            const uint32_t r11 = r10 + 8u;
            const float as00 = (r00 < M) ? __ldg(act_scales_blk128 + static_cast<size_t>(r00) * nb + kb) : 0.0f;
            const float as01 = (r01 < M) ? __ldg(act_scales_blk128 + static_cast<size_t>(r01) * nb + kb) : 0.0f;
            const float as10 = (r10 < M) ? __ldg(act_scales_blk128 + static_cast<size_t>(r10) * nb + kb) : 0.0f;
            const float as11 = (r11 < M) ? __ldg(act_scales_blk128 + static_cast<size_t>(r11) * nb + kb) : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float ws0 = (c0 < N) ? f16_to_f32(__ldg(scales_f16 + static_cast<size_t>(c0) * nb + kb)) : 0.0f;
                const float ws1 = (c1 < N) ? f16_to_f32(__ldg(scales_f16 + static_cast<size_t>(c1) * nb + kb)) : 0.0f;
                facc[0][ni][0] = __fadd_rn(facc[0][ni][0], __fmul_rn(__fmul_rn(static_cast<float>(iacc[0][ni][0]), as00), ws0));
                facc[0][ni][1] = __fadd_rn(facc[0][ni][1], __fmul_rn(__fmul_rn(static_cast<float>(iacc[0][ni][1]), as00), ws1));
                facc[0][ni][2] = __fadd_rn(facc[0][ni][2], __fmul_rn(__fmul_rn(static_cast<float>(iacc[0][ni][2]), as01), ws0));
                facc[0][ni][3] = __fadd_rn(facc[0][ni][3], __fmul_rn(__fmul_rn(static_cast<float>(iacc[0][ni][3]), as01), ws1));
                facc[1][ni][0] = __fadd_rn(facc[1][ni][0], __fmul_rn(__fmul_rn(static_cast<float>(iacc[1][ni][0]), as10), ws0));
                facc[1][ni][1] = __fadd_rn(facc[1][ni][1], __fmul_rn(__fmul_rn(static_cast<float>(iacc[1][ni][1]), as10), ws1));
                facc[1][ni][2] = __fadd_rn(facc[1][ni][2], __fmul_rn(__fmul_rn(static_cast<float>(iacc[1][ni][2]), as11), ws0));
                facc[1][ni][3] = __fadd_rn(facc[1][ni][3], __fmul_rn(__fmul_rn(static_cast<float>(iacc[1][ni][3]), as11), ws1));
                iacc[0][ni][0] = iacc[0][ni][1] = iacc[0][ni][2] = iacc[0][ni][3] = 0;
                iacc[1][ni][0] = iacc[1][ni][1] = iacc[1][ni][2] = iacc[1][ni][3] = 0;
            }
        }
        if (has_next) {
            store_unpacked_w(cur ^ 1u, next_lo8, next_hi4);
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r0) * N + c0] = facc[mi][ni][0];
                if (c1 < N) out_C[static_cast<size_t>(r0) * N + c1] = facc[mi][ni][1];
            }
            if (r1 < M) {
                if (c0 < N) out_C[static_cast<size_t>(r1) * N + c0] = facc[mi][ni][2];
                if (c1 < N) out_C[static_cast<size_t>(r1) * N + c1] = facc[mi][ni][3];
            }
        }
    }
#else
    const uint32_t bm = blockIdx.y * 128u;
    const uint32_t bn = blockIdx.x * 64u;
    for (uint32_t idx = threadIdx.x; idx < 128u * 64u; idx += 256u) {
        const uint32_t m = bm + (idx >> 6u);
        const uint32_t n = bn + (idx & 63u);
        if (m >= M || n >= N) continue;
        const uint8_t* rp = hi6_codes + static_cast<size_t>(n) * row_stride;
        const uint16_t* sf = scales_f16 + static_cast<size_t>(n) * nb;
        const int8_t* a_row = act_i8 + static_cast<size_t>(m) * K;
        float facc = 0.0f;
        for (uint32_t kb = 0u; kb < nb; ++kb) {
            int32_t d = 0;
            for (uint32_t kk = 0u; kk < 128u; kk += 4u) {
                const uint32_t k_idx = (kb << 7u) + kk;
                const uint32_t lo16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp + (k_idx >> 1u)));
                const uint32_t h8 = static_cast<uint32_t>(rp[lo_bytes + (k_idx >> 2u)]);
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(a_row + k_idx);
                d = __dp4a(static_cast<int>(a4), static_cast<int>(hi6_unif_pack4(lo16, h8)), d);
            }
            const float ws = f16_to_f32(__ldg(sf + kb));
            const float as = __ldg(act_scales_blk128 + static_cast<size_t>(m) * nb + kb);
            facc = __fadd_rn(facc, __fmul_rn(__fmul_rn(static_cast<float>(d), as), ws));
        }
        out_C[static_cast<size_t>(m) * N + n] = facc;
    }
#endif
}

// Broadcast per-row FP32 scales [M] -> per-block-128 scales [M, nb] for Sm70Kernels.hi6Gemm (act_mode=2).
__global__ void __launch_bounds__(256) tf_sioq_bcast_row_scales(
    const float* __restrict__ row_scales,
    float* __restrict__ blk_scales,
    uint32_t M, uint32_t nb) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = M * nb;
    if (idx >= total) return;
    blk_scales[idx] = row_scales[idx / nb];
}

// FP32 activation optional SplitMix64 sign + exact FWHT-128 + symmetric INT8 quantization.
// Grid: (M, 1, 1), Block: (128, 1, 1).
// flags: bit 0 = use_rot, bit 1 = blk128 (1=I8_BLK128, 0=I8_ROT).
__global__ void __launch_bounds__(128) tf_sioq_f32_fwht_quant_i8(
    const float* __restrict__ x_in,
    const float* __restrict__ rot_signs,
    int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale,
    uint32_t M, uint32_t K, uint32_t x_stride, uint32_t flags) {
    using namespace tf_sioq_hsq4;
    const uint32_t row = blockIdx.x;
    if (row >= M || K == 0u || (K & 127u) != 0u) return;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = K >> 7u;
    const bool use_rot = (flags & 1u) != 0u;
    const bool blk128 = (flags & 2u) != 0u;

    const float* x_row = x_in + static_cast<size_t>(row) * x_stride;
    int8_t* q_row = act_i8 + static_cast<size_t>(row) * K;

    if (blk128) {
        float* s_row = act_scale + static_cast<size_t>(row) * nb;
        for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
            const uint32_t off = (kb << 7u) + (lane << 2u);
            float4 v = *reinterpret_cast<const float4*>(x_row + off);
            if (use_rot) {
                const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
                v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
                fwht128_exact_warp4(v, lane);
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            const float inv_sc = 1.0f / sc;
            if (lane == 0u) s_row[kb] = sc;
            *reinterpret_cast<char4*>(q_row + off) = make_char4(
                clamp_i8_rn(v.x * inv_sc),
                clamp_i8_rn(v.y * inv_sc),
                clamp_i8_rn(v.z * inv_sc),
                clamp_i8_rn(v.w * inv_sc));
        }
        return;
    }

    float row_amax = 0.0f;
    for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<const float4*>(x_row + off);
        if (use_rot) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
            fwht128_exact_warp4(v, lane);
        }
        row_amax = fmaxf(row_amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) row_amax = fmaxf(row_amax, __shfl_xor_sync(0xFFFFFFFFu, row_amax, m));
    __shared__ float sm_amax[4];
    if (lane == 0u) sm_amax[warp_id] = row_amax;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_amax[0], sm_amax[1]), fmaxf(sm_amax[2], sm_amax[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0u) act_scale[row] = sc;

    for (uint32_t kb = warp_id; kb < nb; kb += 4u) {
        const uint32_t off = (kb << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<const float4*>(x_row + off);
        if (use_rot) {
            const float4 rs = *reinterpret_cast<const float4*>(rot_signs + off);
            v.x *= rs.x; v.y *= rs.y; v.z *= rs.z; v.w *= rs.w;
            fwht128_exact_warp4(v, lane);
        }
        *reinterpret_cast<char4*>(q_row + off) = make_char4(
            clamp_i8_rn(v.x * inv_sc),
            clamp_i8_rn(v.y * inv_sc),
            clamp_i8_rn(v.z * inv_sc),
            clamp_i8_rn(v.w * inv_sc));
    }
}

// Fused routed MoE gate_up + SwiGLU for stacked 3D HSQ4_GAUSS_G16 BLK128 banks.
// Stacked bank layout: codes[E, 2*I, K/2], super_f16[E, 2*I], sub_u4[E, 2*I, K/32].
// Grid: ((I + 3) / 4, M * top_k, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) tf_sioq_hsq4_moe_gate_up_swiglu(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint16_t* __restrict__ super_f16,
    const uint8_t* __restrict__ sub_u4,
    const int32_t* __restrict__ picks,
    uint16_t* __restrict__ out_bf16,
    uint32_t M, uint32_t top_k, uint32_t I, uint32_t K) {
    __shared__ uint2 sm_half[16];
    tf_sioq_hsq4::load_sm_half(sm_half, threadIdx.x);
    __syncthreads();

    const uint32_t pair = blockIdx.y;
    const uint32_t row_m = pair / top_k;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (row_m >= M || n >= I) return;

    const int32_t eid = picks[pair];
    const uint32_t e = (eid >= 0) ? static_cast<uint32_t>(eid) : 0u;
    const uint32_t rpe = 2u * I;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);
    const uint32_t nb = K >> 7u;

    const uint8_t* e_codes = hsq_codes + static_cast<size_t>(e) * rpe * code_stride;
    const uint16_t* e_super = super_f16 + static_cast<size_t>(e) * rpe;
    const uint8_t* e_sub = sub_u4 + static_cast<size_t>(e) * rpe * sub_stride;
    const int8_t* a_row = act_i8 + static_cast<size_t>(row_m) * K;
    const float* as_row = act_scales + static_cast<size_t>(row_m) * nb;

    const float sup_g = (lane == 0u) ? tf_sioq_hsq4::f16_to_f32(__ldg(e_super + n)) : 0.0f;
    const float sup_u = (lane == 0u) ? tf_sioq_hsq4::f16_to_f32(__ldg(e_super + I + n)) : 0.0f;

    const float gv = tf_sioq_hsq4::hsq4_moe_warp_dot_blk128(sm_half, a_row, as_row, e_codes + static_cast<size_t>(n) * code_stride, e_sub + static_cast<size_t>(n) * sub_stride, sup_g, K, lane);
    const float uv = tf_sioq_hsq4::hsq4_moe_warp_dot_blk128(sm_half, a_row, as_row, e_codes + static_cast<size_t>(I + n) * code_stride, e_sub + static_cast<size_t>(I + n) * sub_stride, sup_u, K, lane);
    if (lane == 0u) {
        const float gb = tf_sioq_hsq4::bf16_to_f32(tf_sioq_hsq4::f32_to_bf16_bits(gv));
        const float ub = tf_sioq_hsq4::bf16_to_f32(tf_sioq_hsq4::f32_to_bf16_bits(uv));
        const float sg = tf_sioq_hsq4::bf16_to_f32(tf_sioq_hsq4::f32_to_bf16_bits(gb / (1.0f + expf(-gb))));
        out_bf16[static_cast<size_t>(pair) * I + n] = tf_sioq_hsq4::f32_to_bf16_bits(sg * ub);
    }
}

// Routed MoE down_proj for stacked 3D HSQ4_GAUSS_G16 BLK128 banks.
// Stacked bank layout: codes[E, H, K/2], super_f16[E, H], sub_u4[E, H, K/32].
// Grid: ((H + 3) / 4, pairs, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) tf_sioq_hsq4_moe_down(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint16_t* __restrict__ super_f16,
    const uint8_t* __restrict__ sub_u4,
    const int32_t* __restrict__ picks,
    uint16_t* __restrict__ out_bf16,
    uint32_t pairs, uint32_t H, uint32_t K) {
    __shared__ uint2 sm_half[16];
    tf_sioq_hsq4::load_sm_half(sm_half, threadIdx.x);
    __syncthreads();

    const uint32_t pair = blockIdx.y;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (pair >= pairs || n >= H) return;

    const int32_t eid = picks[pair];
    const uint32_t e = (eid >= 0) ? static_cast<uint32_t>(eid) : 0u;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);
    const uint32_t nb = K >> 7u;

    const uint8_t* e_codes = hsq_codes + static_cast<size_t>(e) * H * code_stride;
    const uint16_t* e_super = super_f16 + static_cast<size_t>(e) * H;
    const uint8_t* e_sub = sub_u4 + static_cast<size_t>(e) * H * sub_stride;
    const int8_t* a_row = act_i8 + static_cast<size_t>(pair) * K;
    const float* as_row = act_scales + static_cast<size_t>(pair) * nb;

    const float sup_w = (lane == 0u) ? tf_sioq_hsq4::f16_to_f32(__ldg(e_super + n)) : 0.0f;
    const float dv = tf_sioq_hsq4::hsq4_moe_warp_dot_blk128(sm_half, a_row, as_row, e_codes + static_cast<size_t>(n) * code_stride, e_sub + static_cast<size_t>(n) * sub_stride, sup_w, K, lane);
    if (lane == 0u) {
        out_bf16[static_cast<size_t>(pair) * H + n] = tf_sioq_hsq4::f32_to_bf16_bits(dv);
    }
}

} // extern "C"
