// TF_DSV41_RG_TC: prefill's router logits and the indexer's head weights on bf16 mma.sync (fp32 accumulators).

// route_tc_kernel: 64 x 128 tile (8 warps, 32 x 32 each), BK = 64, XOR-swizzled 48 KiB SMEM, cp.async double-buffered.

// ix_wp_tc_kernel: 64 x 64 tile (4 warps), BK = 32, W fp32 rows holding bf16 values (N = IH = 32).

constexpr int TC_BM = 64, TC_BN = 128, TC_BK = 64, TC_NT = 256, TC_KS = D / TC_BK;
constexpr int WP_BM = 64, WP_BN = 64, WP_BK = 32, WP_LD = WP_BK + 8, WP_NT = 128, WP_KS = D / WP_BK;
static_assert(D % TC_BK == 0 && D % WP_BK == 0, "whole k steps");

struct WpArgs {
    const uint16_t* x;      // [R, xs] bf16, rows 16-byte aligned
    long long xs;
    const float* w;         // [N, D] fp32 holding bf16 values
    float* out;             // [R, N] fp32
    int R, N;
};

__device__ __forceinline__ void tc_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void tc_ldsm4(uint32_t (&r)[4], const uint16_t* p) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

// two fp32 holding bf16 values -> one bf16x2 word (truncation is exact on them), the lower k in the low half
__device__ __forceinline__ uint32_t tc_pack(float lo, float hi) {
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}

// 8-chunk (128 B) row XOR swizzle: bank-conflict-free 8-row ldmatrix.x4 phases with zero padding.
__device__ __forceinline__ int tc_swz(int r, int c) { return c ^ (r & 7); }

__device__ __forceinline__ int wp_row(int i, int q) { return ((threadIdx.x >> 5) >> 1) * 32 + i * 16 + ((threadIdx.x & 31) >> 2) + (q >> 1) * 8; }
__device__ __forceinline__ int wp_col(int j, int q) { return ((threadIdx.x >> 5) & 1) * 32 + j * 8 + (threadIdx.x & 3) * 2 + (q & 1); }

__global__ void __launch_bounds__(TC_NT, 2) route_tc_kernel(const Args a) {
    __shared__ __align__(128) uint16_t as[2][TC_BM][TC_BK];
    __shared__ __align__(128) uint16_t bs[2][TC_BN][TC_BK];
    constexpr uint32_t A_ST = (uint32_t)(TC_BM * TC_BK * sizeof(uint16_t));
    constexpr uint32_t B_ST = (uint32_t)(TC_BN * TC_BK * sizeof(uint16_t));
    static_assert(sizeof(as) + sizeof(bs) == 49152, "fits 48 KiB default SMEM (2 CTAs/SM)");

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int r0 = blockIdx.y * TC_BM, n0 = blockIdx.x * TC_BN, nr = min(TC_BM, a.R - r0);
    const uint16_t* ap[2];
    uint32_t ad[2];
    bool aok[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int u = tid + TC_NT * h, row = u >> 3, c = u & 7;
        aok[h] = r0 + row < a.R;
        ap[h] = a.x + (size_t)(aok[h] ? r0 + row : 0) * a.xs + c * 8;
        ad[h] = tf_common::smem(&as[0][row][tc_swz(row, c) * 8]);
    }
    const uint16_t* bp[4];
    uint32_t bd[4];
    bool bok[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int u = tid + TC_NT * h, row = u >> 3, c = u & 7;
        bok[h] = n0 + row < a.E;
        bp[h] = a.w + (size_t)(bok[h] ? n0 + row : 0) * D + c * 8;
        bd[h] = tf_common::smem(&bs[0][row][tc_swz(row, c) * 8]);
    }
    auto issue = [&](uint32_t a_off, uint32_t b_off) {
#pragma unroll
        for (int h = 0; h < 2; ++h) { tf_common::cp16z(ad[h] + a_off, ap[h], aok[h]); ap[h] += TC_BK; }
#pragma unroll
        for (int h = 0; h < 4; ++h) { tf_common::cp16z(bd[h] + b_off, bp[h], bok[h]); bp[h] += TC_BK; }
        tf_common::cp_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    issue(0u, 0u);
    tf_common::cp_wait<0>();
    __syncthreads();
#pragma unroll 1
    for (int ks = 0; ks < TC_KS; ++ks) {
        const int buf = ks & 1;
        if (ks + 1 < TC_KS) issue(buf ? 0u : A_ST, buf ? 0u : B_ST);
#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            uint32_t af[2][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = wm * 32 + i * 16 + (lane & 15);
                tc_ldsm4(af[i], &as[buf][r][tc_swz(r, (kk >> 3) + (lane >> 4)) * 8]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n = wn * 32 + j * 16 + (lane >> 4) * 8 + (lane & 7);
                tc_ldsm4(bf[j], &bs[buf][n][tc_swz(n, (kk >> 3) + ((lane >> 3) & 1)) * 8]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tc_mma(acc[i][j], af[i], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
        }
        if (ks + 1 < TC_KS) {
            tf_common::cp_wait<0>();
            __syncthreads();
        }
    }

    const bool vec2 = ((a.E & 1) == 0) && ((reinterpret_cast<uintptr_t>(a.lg) & 7u) == 0u);
    const int gr = wm * 32 + (lane >> 2);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int rr0 = gr + i * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = n0 + wn * 32 + j * 8 + (lane & 3) * 2;
            if (e >= a.E) continue;
            if (rr0 < nr) {
                float* dst = a.lg + (size_t)(r0 + rr0) * a.E + e;
                if (vec2) *reinterpret_cast<float2*>(dst) = make_float2(acc[i][j][0], acc[i][j][1]);
                else { dst[0] = acc[i][j][0]; if (e + 1 < a.E) dst[1] = acc[i][j][1]; }
            }
            if (rr0 + 8 < nr) {
                float* dst = a.lg + (size_t)(r0 + rr0 + 8) * a.E + e;
                if (vec2) *reinterpret_cast<float2*>(dst) = make_float2(acc[i][j][2], acc[i][j][3]);
                else { dst[0] = acc[i][j][2]; if (e + 1 < a.E) dst[1] = acc[i][j][3]; }
            }
        }
    }
    static_assert(sizeof(as) >= (TC_BM * (KMAX + 1) + 1) * sizeof(int), "the tail's picks fit the staged x");
    if (a.select) {
        __syncthreads();
        int* sh = reinterpret_cast<int*>(&as[0][0][0]);
        tail_body<TC_NT / 32, false>(a, r0, nr, tid, sh, sh[TC_BM * (KMAX + 1)]);
    }
}

__global__ void __launch_bounds__(WP_NT) ix_wp_tc_kernel(const WpArgs a) {
    __shared__ __align__(16) uint16_t as[2][WP_BM][WP_LD];
    __shared__ __align__(16) uint16_t bs[2][WP_BN][WP_LD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int r0 = blockIdx.y * WP_BM, n0 = blockIdx.x * WP_BN;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
    uint4 ra[2], rb[2];
    auto load = [&](int ks) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int u = tid + WP_NT * h, row = u >> 2, k8 = ks * (WP_BK / 8) + (u & 3);
            ra[h] = make_uint4(0u, 0u, 0u, 0u);
            if (r0 + row < a.R) ra[h] = __ldg(reinterpret_cast<const uint4*>(a.x + (size_t)(r0 + row) * a.xs + k8 * 8));
            if (n0 + row < a.N) {
                const float4* p = reinterpret_cast<const float4*>(a.w + (size_t)(n0 + row) * D + k8 * 8);
                const float4 u4 = __ldg(p), v4 = __ldg(p + 1);
                rb[h] = make_uint4(tc_pack(u4.x, u4.y), tc_pack(u4.z, u4.w), tc_pack(v4.x, v4.y), tc_pack(v4.z, v4.w));
            } else rb[h] = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int u = tid + WP_NT * h, row = u >> 2, c = (u & 3) * 8;
            *reinterpret_cast<uint4*>(&as[buf][row][c]) = ra[h];
            *reinterpret_cast<uint4*>(&bs[buf][row][c]) = rb[h];
        }
    };
    load(0);
    store(0);
    __syncthreads();
    for (int ks = 0; ks < WP_KS; ++ks) {
        const int buf = ks & 1;
        if (ks + 1 < WP_KS) load(ks + 1);
#pragma unroll
        for (int kk = 0; kk < WP_BK; kk += 16) {
            uint32_t af[2][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                tc_ldsm4(af[i], &as[buf][wm * 32 + i * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                tc_ldsm4(bf[j], &bs[buf][wn * 32 + j * 16 + (lane >> 4) * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tc_mma(acc[i][j], af[i], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
        }
        if (ks + 1 < WP_KS) store(buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = r0 + wp_row(i, q), n = n0 + wp_col(j, q);
                if (r < a.R && n < a.N) a.out[(size_t)r * a.N + n] = __bfloat162float(__float2bfloat16_rn(acc[i][j][q]));
            }
}
