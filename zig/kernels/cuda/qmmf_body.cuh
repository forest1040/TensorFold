// Strided stores are instantiated only by the shared-slot entries.
#ifdef TF_QMMF_K32
    using T = PromptK32Tile;
    static_assert(BK == 32 && MODE == BF16 && !CLUSTER && !FUSE && BN == 128, "unsplit BF16 K32");
#else
    using T = Tile<MODE, BM, BN, WM, WN, STAGES>;
#endif
#ifdef TF_QMMF_STRIDED
    static_assert(BN == 64 || BN == 32 || (MODE == BF16 && BN == 16), "a block reads 64/32/16-col tiles");
#else
    static_assert(BN == 64 || BN == 32 || ((MODE == BF16 || MODE == FP4 || MODE == MXFP8 || MODE == E2M3) && BN == 128) || (MODE == BF16 && BN == 16), "packed column tiles");
#endif
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
#ifdef TF_QMMF_K32
    const int KG = K / GS, steps = K / BK, slice_groups = steps / SK, per = FUSE ? steps : slice_groups;
#else
    const int KG = K / GS, slice_groups = KG / SK, per = FUSE ? KG : slice_groups;
#endif
#ifdef TF_QMMF_GROUP
    // a grouped launch's block: its projection's tile and K slice, as that projection's own launch numbers them
    const int2 at = tile_of(tile, M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y, g0 = slice * per;
#elif defined(TF_QMMF_GROUPED)
    const int2 at = tile_of(local_tile, M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y, slice = FUSE ? 0 : blockIdx.z, g0 = slice * per;
#else
    const int2 at = tile_of(blockIdx.x, M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y, slice = FUSE ? 0 : blockIdx.z, g0 = slice * per;
#endif

#ifndef TF_QMMF_STRIDED
    [[maybe_unused]] uint64_t* ready = reinterpret_cast<uint64_t*>(buf + STAGES * T::STAGE); // K32 has no barriers
#if __CUDA_ARCH__ >= 1200
    if constexpr (T::BARRIERS > 0) {
        if (tid == 0) {
#pragma unroll
            for (int s = 0; s < STAGES; ++s)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(ready + s)) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
    }
#endif
#endif
    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto load = [&](int s, int g, int what = 3) {  // what: 1 the input rows, 2 the weights and scales
        unsigned char* p = stage(s);
        if (what & 1)
        for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
#ifdef TF_QMMF_K32
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16, x + static_cast<size_t>(row) * ldx + g * BK + ch * 8,
                  m0 + r < M);
#else
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16, x + static_cast<size_t>(row) * ldx + g * GS + ch * 8,
                  m0 + r < M);
#endif
        }
        if (!(what & 2)) return;
        unsigned char* pw = p + T::X;
        constexpr int TILE_BYTES = MODE == FP4 ? 64 * GS / 2 : MODE == E2M3 ? 64 * GS * 3 / 4 : MODE == BF16 ? 64 * GS * 2 : 64 * GS;
#if __CUDA_ARCH__ >= 1200 && !defined(TF_QMMF_STRIDED)
        if constexpr (T::BARRIERS > 0) {
            if (tid == 0) {
                const uint32_t bar = smem(ready + s);
                // the stage's last ldmatrix reads (generic proxy, ordered by the CTA barrier) before the bulk writes
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(bar), "r"(T::W) : "memory");
#pragma unroll
                for (int t = 0; t < BN / 64; ++t) {
                    const void* src = w + (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES;
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                 :: "r"(smem(pw + t * TILE_BYTES)), "l"(src), "r"(TILE_BYTES), "r"(bar) : "memory");
                }
            }
        } else
#endif
#ifdef TF_QMMF_K32
        if constexpr (BK == 32) {
            // Gather each n8 tile's two K16 fragments from the unchanged K64 pack.
            constexpr int FRAG_BYTES = 32 * 8, HALF_BYTES = 2 * FRAG_BYTES;
            for (int c = tid; c < T::W / 16; c += T::THREADS) {
                const int t = c / (8 * HALF_BYTES / 16), off = c % (8 * HALF_BYTES / 16);
                const int jj = off / (HALF_BYTES / 16), pair = off % (HALF_BYTES / 16);
                const size_t src = (static_cast<size_t>(n0 / 64 + t) * KG + g / 2) * TILE_BYTES;
                cp16(pw + c * 16, w + src + jj * 2 * HALF_BYTES + (g & 1) * HALF_BYTES + pair * 16);
            }
        } else
#endif
        if constexpr (BN == 32) {
            // half a packed 64-column tile: its n8 tiles 0-3 or 4-7, contiguous in every format's word order
            const int half = (n0 % 64) / 32;
            for (int c = tid; c < T::W / 16; c += T::THREADS)
                cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64) * KG + g) * TILE_BYTES + half * (TILE_BYTES / 2) + c * 16);
            if constexpr (T::S > 0) {
                unsigned char* ps = pw + T::W;
                for (int c = tid; c < T::S / 16; c += T::THREADS)
                    cp16(ps + c * 16, bs + (static_cast<size_t>(n0 / 64) * KG + g) * (2 * T::S) + half * T::S + c * 16);
            }
        } else if constexpr (BN == 16) {
            const int quarter = (n0 % 64) / 16;
            for (int c = tid; c < T::W / 16; c += T::THREADS)
                cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64) * KG + g) * TILE_BYTES + quarter * (TILE_BYTES / 4) + c * 16);
        } else {
        for (int c = tid; c < T::W / 16; c += T::THREADS) {
            const int t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
            cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES + off * 16);
        }
        if constexpr (T::S > 0) {
            unsigned char* ps = pw + T::W;
            constexpr int SCALE_TILE = (MODE == FP4 || MODE == FP8G) ? 64 * 4 : 64 * 2;
            for (int c = tid; c < T::S / 16; c += T::THREADS) {
                if constexpr (MODE == FP4 && BN == 128)
                    cp16(ps + c * 16, bs + tf_qmmf_wide_layout::offset(n0 / 64, KG, g, c, SCALE_TILE));
                else {
                    const int t = c / (SCALE_TILE / 16), off = c % (SCALE_TILE / 16);
                    cp16(ps + c * 16, bs + (static_cast<size_t>(n0 / 64 + t) * KG + g) * SCALE_TILE + off * 16);
                }
            }
        }
        }
    };

    float acc[T::MT][T::NT][4];
    float tot[FUSE ? T::MT : 1][FUSE ? T::NT : 1][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(TF_QMMF_REVERSE_K16) && !defined(TF_QMMF_K32)
    // Zero-smem, zero-shuffle direct-FP32 warp-GEMV fast path for E2M3 decode, MTP & DFlash2 verify (M <= 8).
    // Uses zero-HMUL2 raw E2M3 shift (V_6 * 2^-14) compensated in FP32 by ue8m0_times_2p14_f32_sm70.
    if constexpr (MODE == E2M3 && BM == 16 && T::MT == 1 && !FUSE && !CLUSTER && (BN == 64 || BN == 32)) {
        if (m0 == 0 && M <= 8) {
            const int gq = lane >> 2, t = lane & 3;
            const int half = (BN == 32) ? ((n0 % 64) / 32) : 0;
            const int jj0 = half * 4 + wn * T::NT;
            const size_t n64 = static_cast<size_t>(n0 / 64);
            auto run_e2m3_gemv = [&](auto rows_tag) {
                constexpr int ROWS = decltype(rows_tag)::value;
                float racc[ROWS][T::NT];
#pragma unroll
                for (int r = 0; r < ROWS; ++r)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) racc[r][j] = 0.0f;
                for (int it = 0; it < per; ++it) {
                    const int g = g0 + it;
                    const size_t tile = n64 * KG + g;
                    uint3 wq[T::NT];
                    float sc0[T::NT], sc1[T::NT];
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        const int jg = jj0 + j;
                        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w) + tile * 768u + jg * 96u;
                        wq[j] = make_uint3(__ldg(p32 + lane), __ldg(p32 + 32 + lane), __ldg(p32 + 64 + lane));
                        const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(bs + tile * 128u + (jg * 8 + gq) * 2));
                        sc0[j] = tf_common::ue8m0_times_2p14_f32_sm70(static_cast<uint32_t>(s2 & 0xFFu));
                        sc1[j] = tf_common::ue8m0_times_2p14_f32_sm70(static_cast<uint32_t>(s2 >> 8));
                    }
#pragma unroll
                    for (int kp = 0; kp < 2; ++kp) {
                        float x0[ROWS][4], x1[ROWS][4];
                        const int k_base = g * 64 + kp * 32 + 2 * t;
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const int rr = (r < M) ? r : 0;
                            const __nv_bfloat16* xr = x + static_cast<size_t>(rr) * ldx + k_base;
                            const uint32_t v0 = __ldg(reinterpret_cast<const uint32_t*>(xr));
                            const uint32_t v1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 8));
                            const uint32_t v2 = __ldg(reinterpret_cast<const uint32_t*>(xr + 16));
                            const uint32_t v3 = __ldg(reinterpret_cast<const uint32_t*>(xr + 24));
                            x0[r][0] = __uint_as_float((v0 & 0xFFFFu) << 16);
                            x0[r][1] = __uint_as_float(v0 & 0xFFFF0000u);
                            x0[r][2] = __uint_as_float((v1 & 0xFFFFu) << 16);
                            x0[r][3] = __uint_as_float(v1 & 0xFFFF0000u);
                            x1[r][0] = __uint_as_float((v2 & 0xFFFFu) << 16);
                            x1[r][1] = __uint_as_float(v2 & 0xFFFF0000u);
                            x1[r][2] = __uint_as_float((v3 & 0xFFFFu) << 16);
                            x1[r][3] = __uint_as_float(v3 & 0xFFFF0000u);
                        }
#pragma unroll
                        for (int j = 0; j < T::NT; ++j) {
                            const uint32_t u0 = (kp == 0) ? wq[j].x : ((wq[j].y >> 16) | (wq[j].z << 16));
                            const uint32_t u1 = (kp == 0) ? ((wq[j].x >> 24) | (wq[j].y << 8)) : (wq[j].z >> 8);
                            const uint32_t h00 = tf_common::e2m3pair_raw_h2_sm70(u0 & 0xFFFu);
                            const uint32_t h01 = tf_common::e2m3pair_raw_h2_sm70((u0 >> 12) & 0xFFFu);
                            const uint32_t h10 = tf_common::e2m3pair_raw_h2_sm70(u1 & 0xFFFu);
                            const uint32_t h11 = tf_common::e2m3pair_raw_h2_sm70((u1 >> 12) & 0xFFFu);
                            const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h00));
                            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
                            const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h10));
                            const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h11));
                            const float sc = (kp == 0) ? sc0[j] : sc1[j];
#pragma unroll
                            for (int r = 0; r < ROWS; ++r) {
                                float dot = fmaf(x0[r][0], f00.x, 0.0f);
                                dot = fmaf(x0[r][1], f00.y, dot);
                                dot = fmaf(x0[r][2], f01.x, dot);
                                dot = fmaf(x0[r][3], f01.y, dot);
                                dot = fmaf(x1[r][0], f10.x, dot);
                                dot = fmaf(x1[r][1], f10.y, dot);
                                dot = fmaf(x1[r][2], f11.x, dot);
                                dot = fmaf(x1[r][3], f11.y, dot);
                                racc[r][j] = fmaf(dot, sc, racc[r][j]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        float s = racc[r][j];
                        s += __shfl_xor_sync(0xffffffffu, s, 1);
                        s += __shfl_xor_sync(0xffffffffu, s, 2);
                        const float c0 = __shfl_sync(0xffffffffu, s, t << 3);
                        const float c1 = __shfl_sync(0xffffffffu, s, (t << 3) + 4);
                        if (gq == r) {
                            acc[0][j][0] = c0;
                            acc[0][j][1] = c1;
                        }
                    }
                }
            };
            if (M == 1) run_e2m3_gemv(qmm_frag::Sm70Int<1>{});
            else if (M == 2) run_e2m3_gemv(qmm_frag::Sm70Int<2>{});
            else if (M <= 4) run_e2m3_gemv(qmm_frag::Sm70Int<4>{});
            else if (M <= 6) run_e2m3_gemv(qmm_frag::Sm70Int<6>{});
            else run_e2m3_gemv(qmm_frag::Sm70Int<8>{});
            goto qmmf_epilogue_sm70;
        }
    }
#endif
#ifdef TF_QMMF_WFIRST
    // weights stream in while the kernel before ends; its outputs (the input rows) only after the wait
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s)
        if (s < per) load(s, g0 + s, 2);
    qmm_frag::grid_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s, 1);
        commit();
    }
#else
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s);
        commit();
    }
#endif
    for (int it = 0; it < per; ++it) {
        if constexpr (FUSE) {
            if (it > 0 && it % slice_groups == 0) {
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            tot[i][j][e] = it == slice_groups ? acc[i][j][e] : tot[i][j][e] + acc[i][j][e];
                            acc[i][j][e] = 0.0f;
                        }
            }
        }
        wait<STAGES - 2>();
#if __CUDA_ARCH__ >= 1200 && !defined(TF_QMMF_STRIDED)
        if constexpr (T::BARRIERS > 0) {
            const uint32_t bar = smem(ready + it % STAGES), phase = (it / STAGES) & 1;
            asm volatile("{ .reg .pred done; WAIT: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;"
                         " @!done bra WAIT; }" :: "r"(bar), "r"(phase) : "memory");
        }
#endif
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();
        const unsigned char* p = stage(it % STAGES);
        const unsigned char* pw = p + T::X;
        const uint8_t* ps = p + T::X + T::W;
        float d[T::MT][T::NT][4];
        uint4 wq[T::NT];
        uint32_t sq[T::NT][2];
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int jj = wn * T::NT + j;
            const int col = wn * (BN / WN) + j * 8 + (lane & 3) * 2;
            if constexpr (MODE == FP4 || MODE == FP8G) {
                const uint2 v = *reinterpret_cast<const uint2*>(ps + col * 4);
                sq[j][0] = v.x;
                sq[j][1] = v.y;
            } else if constexpr (MODE == MXFP8 || MODE == E2M3) {
                const uint32_t v = *reinterpret_cast<const uint32_t*>(ps + col * 2);
                sq[j][0] = v & 0xFFFFu;
                sq[j][1] = v >> 16;
            }
            if constexpr (MODE == FP4) {
                const uint2 u = reinterpret_cast<const uint2*>(pw)[jj * 32 + lane];
                wq[j] = make_uint4(u.x, u.y, 0u, 0u);
            } else if constexpr (MODE == E2M3) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(pw) + jj * 96;
                wq[j] = make_uint4(p32[lane], p32[32 + lane], p32[64 + lane], 0u);
            } else if constexpr (MODE != BF16) {
                wq[j] = reinterpret_cast<const uint4*>(pw)[jj * 32 + lane];
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        auto sm70_step = [&](auto do_hi_tag) {
            constexpr bool DO_HI = decltype(do_hi_tag)::value;
#if !defined(TF_QMMF_REVERSE_K16) && !defined(TF_QMMF_K32)
            if constexpr (MODE == MXFP8 || MODE == E2M3) {
#pragma unroll 1
                for (int kp = 0; kp < 2; ++kp) {
                    const int kt0 = kp * 2, kt1 = kp * 2 + 1;
                    qmm_frag::Sm70B pb0[T::NT], pb1[T::NT];
                    float s0v[T::NT], s1v[T::NT];
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        uint32_t b00, b01, b10, b11;
                        if constexpr (MODE == E2M3) {
                            const uint32_t u0 = (kp == 0) ? wq[j].x : ((wq[j].y >> 16) | (wq[j].z << 16));
                            const uint32_t u1 = (kp == 0) ? ((wq[j].x >> 24) | (wq[j].y << 8)) : (wq[j].z >> 8);
                            b00 = tf_common::e2m3pair_raw_h2_sm70(u0 & 0xFFFu);
                            b01 = tf_common::e2m3pair_raw_h2_sm70((u0 >> 12) & 0xFFFu);
                            b10 = tf_common::e2m3pair_raw_h2_sm70(u1 & 0xFFFu);
                            b11 = tf_common::e2m3pair_raw_h2_sm70((u1 >> 12) & 0xFFFu);
                        } else {
                            const uint32_t w0 = comp(wq[j], kt0);
                            const uint32_t w1 = comp(wq[j], kt1);
                            b00 = tf_common::fp8pair_h2_sm70(w0 & 0xFFFFu);
                            b01 = tf_common::fp8pair_h2_sm70(w0 >> 16);
                            b10 = tf_common::fp8pair_h2_sm70(w1 & 0xFFFFu);
                            b11 = tf_common::fp8pair_h2_sm70(w1 >> 16);
                        }
                        pb0[j] = qmm_frag::sm70_prep_b<false>(b00, b01);
                        pb1[j] = qmm_frag::sm70_prep_b<false>(b10, b11);
                        if constexpr (MODE == E2M3) {
                            s0v[j] = tf_common::ue8m0_times_2p14_f32_sm70(static_cast<uint32_t>(sq[j][0] >> (8 * kp)) & 0xFFu);
                            s1v[j] = tf_common::ue8m0_times_2p14_f32_sm70(static_cast<uint32_t>(sq[j][1] >> (8 * kp)) & 0xFFu);
                        } else {
                            s0v[j] = e8m0f(static_cast<uint8_t>(sq[j][0] >> (8 * kp)));
                            s1v[j] = e8m0f(static_cast<uint8_t>(sq[j][1] >> (8 * kp)));
                        }
                    }
#pragma unroll
                    for (int i = 0; i < T::MT; ++i) {
                        uint32_t a0[4], a1[4];
                        const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        ldmatrix4(a0, p + r * T::ROW + swz<T::CHUNKS>(r, kt0 * 2 + (lane >> 4)) * 16);
                        ldmatrix4(a1, p + r * T::ROW + swz<T::CHUNKS>(r, kt1 * 2 + (lane >> 4)) * 16);
                        const qmm_frag::Sm70A pa0 = qmm_frag::sm70_prep_a<true, DO_HI>(a0[0], a0[1], a0[2], a0[3]);
                        const qmm_frag::Sm70A pa1 = qmm_frag::sm70_prep_a<true, DO_HI>(a1[0], a1[1], a1[2], a1[3]);
#pragma unroll
                        for (int j = 0; j < T::NT; ++j) {
                            float dd[4];
                            qmm_frag::sm70_mma_pair_prepped<false, DO_HI>(dd, pa0, pb0[j], pa1, pb1[j]);
                            acc[i][j][0] = __fmaf_rn(dd[0], s0v[j], acc[i][j][0]);
                            acc[i][j][1] = __fmaf_rn(dd[1], s1v[j], acc[i][j][1]);
                            if constexpr (DO_HI) {
                                acc[i][j][2] = __fmaf_rn(dd[2], s0v[j], acc[i][j][2]);
                                acc[i][j][3] = __fmaf_rn(dd[3], s1v[j], acc[i][j][3]);
                            }
                        }
                    }
                }
                return;
            }
#endif
#pragma unroll 1
#if defined(TF_QMMF_REVERSE_K16)
            for (int reverse = 0; reverse < GS / 16; ++reverse) {
                const int kt = GS / 16 - 1 - reverse;
#elif defined(TF_QMMF_K32)
            for (int kt = 0; kt < BK / 16; ++kt) {
#else
            for (int kt = 0; kt < GS / 16; ++kt) {
#endif
                qmm_frag::Sm70A pa[T::MT];
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    uint32_t a[4];
                    const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int ch = kt * 2 + (lane >> 4);
                    ldmatrix4(a, p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
                    pa[i] = qmm_frag::sm70_prep_a<true, DO_HI>(a[0], a[1], a[2], a[3]);
                }
#pragma unroll
                for (int j = 0; j < T::NT; ++j) {
                    qmm_frag::Sm70B pb;
                    if constexpr (MODE == FP4) {
                        const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
                        pb = qmm_frag::sm70_prep_b<false>(
                            tf_common::fp4pair_h2_sm70(word, (kt & 1) * 8),
                            tf_common::fp4pair_h2_sm70(word, (kt & 1) * 8 + 4));
                    } else if constexpr (MODE == BF16) {
#ifdef TF_QMMF_K32
                        const uint2 v = reinterpret_cast<const uint2*>(pw)[((wn * T::NT + j) * (BK / 16) + kt) * 32 + lane];
#else
                        const uint2 v = reinterpret_cast<const uint2*>(pw)[((wn * T::NT + j) * 4 + kt) * 32 + lane];
#endif
                        pb = qmm_frag::sm70_prep_b<true>(v.x, v.y);
                    } else if constexpr (MODE == E2M3) {
                        const uint32_t u24 = (kt == 0) ? wq[j].x
                                           : (kt == 1) ? ((wq[j].x >> 24) | (wq[j].y << 8))
                                           : (kt == 2) ? ((wq[j].y >> 16) | (wq[j].z << 16))
                                           : (wq[j].z >> 8);
                        pb = qmm_frag::sm70_prep_b<false>(
                            tf_common::e2m3pair_h2_sm70(u24 & 0xFFFu),
                            tf_common::e2m3pair_h2_sm70((u24 >> 12) & 0xFFFu));
                    } else {
                        const uint32_t word = comp(wq[j], kt);
                        pb = qmm_frag::sm70_prep_b<false>(
                            tf_common::fp8pair_h2_sm70(word & 0xFFFFu),
                            tf_common::fp8pair_h2_sm70(word >> 16));
                    }
#pragma unroll
                    for (int i = 0; i < T::MT; ++i) {
                        if constexpr (MODE == FP8 || MODE == BF16)
                            qmm_frag::sm70_mma_prepped<true, DO_HI>(acc[i][j], pa[i], pb);
                        else if (MODE == FP4 || ((MODE == MXFP8 || MODE == E2M3) && (kt & 1) == 0) || (MODE == FP8G && kt == 0))
                            qmm_frag::sm70_mma_prepped<false, DO_HI>(d[i][j], pa[i], pb);
                        else
                            qmm_frag::sm70_mma_prepped<true, DO_HI>(d[i][j], pa[i], pb);
                    }
                }
                if constexpr (MODE == FP4 || MODE == MXFP8 || MODE == E2M3 || MODE == FP8G) {
                    if (MODE == FP4 || ((MODE == MXFP8 || MODE == E2M3) && (kt & 1)) || (MODE == FP8G && kt == GS / 16 - 1)) {
                        const int blk = MODE == FP4 ? kt : kt / 2;
#pragma unroll
                        for (int j = 0; j < T::NT; ++j) {
                            float s0, s1;
                            if constexpr (MODE == FP8G) {
                                s0 = __uint_as_float(sq[j][0]);
                                s1 = __uint_as_float(sq[j][1]);
                            } else if constexpr (MODE == FP4) {
                                s0 = e4m3f(static_cast<uint8_t>(sq[j][0] >> (8 * blk)));
                                s1 = e4m3f(static_cast<uint8_t>(sq[j][1] >> (8 * blk)));
                            } else {
                                s0 = e8m0f(static_cast<uint8_t>(sq[j][0] >> (8 * blk)));
                                s1 = e8m0f(static_cast<uint8_t>(sq[j][1] >> (8 * blk)));
                            }
#pragma unroll
                            for (int i = 0; i < T::MT; ++i) {
                                acc[i][j][0] = __fmaf_rn(d[i][j][0], s0, acc[i][j][0]);
                                acc[i][j][1] = __fmaf_rn(d[i][j][1], s1, acc[i][j][1]);
                                if constexpr (DO_HI) {
                                    acc[i][j][2] = __fmaf_rn(d[i][j][2], s0, acc[i][j][2]);
                                    acc[i][j][3] = __fmaf_rn(d[i][j][3], s1, acc[i][j][3]);
                                }
                            }
                        }
                    }
                }
            }
        };
        if constexpr (BM == 16 && T::MT == 1) {
            if (m0 + wm * (BM / WM) + 8 < M) sm70_step(qmm_frag::Sm70Bool<true>{});
            else sm70_step(qmm_frag::Sm70Bool<false>{});
        } else {
            sm70_step(qmm_frag::Sm70Bool<true>{});
        }
#else
#pragma unroll
#if defined(TF_QMMF_REVERSE_K16)
        for (int reverse = 0; reverse < GS / 16; ++reverse) {
            const int kt = GS / 16 - 1 - reverse;
#elif defined(TF_QMMF_K32)
        for (int kt = 0; kt < BK / 16; ++kt) {
#else
        for (int kt = 0; kt < GS / 16; ++kt) {
#endif
            uint32_t a[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                uint32_t b0, b1;
                if constexpr (MODE == FP4) {
                    const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
#if TF_FP_NATIVE
                    tf_common::e2m1_pairs(word, kt & 1, b0, b1);
#else
                    b0 = fp4pair(word, (kt & 1) * 8);
                    b1 = fp4pair(word, (kt & 1) * 8 + 4);
#endif
                } else if constexpr (MODE == BF16) {
#ifdef TF_QMMF_K32
                    const uint2 v = reinterpret_cast<const uint2*>(pw)[((wn * T::NT + j) * (BK / 16) + kt) * 32 + lane];
#else
                    const uint2 v = reinterpret_cast<const uint2*>(pw)[((wn * T::NT + j) * 4 + kt) * 32 + lane];
#endif
                    b0 = v.x;
                    b1 = v.y;
                } else if constexpr (MODE == E2M3) {
                    const uint32_t u24 = (kt == 0) ? wq[j].x
                                       : (kt == 1) ? ((wq[j].x >> 24) | (wq[j].y << 8))
                                       : (kt == 2) ? ((wq[j].y >> 16) | (wq[j].z << 16))
                                       : (wq[j].z >> 8);
                    b0 = e2m3pair(u24 & 0xFFFu);
                    b1 = e2m3pair((u24 >> 12) & 0xFFFu);
                } else {
                    const uint32_t word = comp(wq[j], kt);
                    b0 = fp8pair(word & 0xFFFFu);
                    b1 = fp8pair(word >> 16);
                }
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    if constexpr (MODE == FP8 || MODE == BF16) mma(acc[i][j], a[i], b0, b1);
                    else if (MODE == FP4 || ((MODE == MXFP8 || MODE == E2M3) && (kt & 1) == 0) || (MODE == FP8G && kt == 0))
                        mma0(d[i][j], a[i], b0, b1);
                    else mma(d[i][j], a[i], b0, b1);
                }
            }
            if constexpr (MODE == FP4 || MODE == MXFP8 || MODE == E2M3 || MODE == FP8G) {
                if (MODE == FP4 || ((MODE == MXFP8 || MODE == E2M3) && (kt & 1)) || (MODE == FP8G && kt == GS / 16 - 1)) {
                    const int blk = MODE == FP4 ? kt : kt / 2;
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        float s0, s1;
                        if constexpr (MODE == FP8G) {
                            s0 = __uint_as_float(sq[j][0]);
                            s1 = __uint_as_float(sq[j][1]);
                        } else if constexpr (MODE == FP4) {
                            s0 = e4m3f(static_cast<uint8_t>(sq[j][0] >> (8 * blk)));
                            s1 = e4m3f(static_cast<uint8_t>(sq[j][1] >> (8 * blk)));
                        } else {
                            s0 = e8m0f(static_cast<uint8_t>(sq[j][0] >> (8 * blk)));
                            s1 = e8m0f(static_cast<uint8_t>(sq[j][1] >> (8 * blk)));
                        }
#pragma unroll
                        for (int i = 0; i < T::MT; ++i)
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] = __fmaf_rn(d[i][j][e], (e & 1) ? s1 : s0, acc[i][j][e]);
                    }
                }
            }
        }
#endif
    }
    wait<0>();
    __syncthreads();
    if constexpr (FUSE) {
        if (SK > 1) {
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int j = 0; j < T::NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] = tot[i][j][e] + acc[i][j][e];
        }
    }
    if constexpr (CLUSTER) {
#if __CUDA_ARCH__ < 900
        __trap();
#else
        auto cluster = cooperative_groups::this_cluster();
        float* mine = reinterpret_cast<float*>(buf);
        if (slice != 0) {
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int j = 0; j < T::NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) mine[((i * T::NT + j) * 4 + e) * T::THREADS + tid] = acc[i][j][e];
        }
        cluster.sync();
        if (slice == 0) {
            for (int peer = 1; peer < SK; ++peer) {
#ifdef TF_QMMF_GROUP
                // the tile's slices sit side by side in the cluster, slice 0 first
                const float* theirs = cluster.map_shared_rank(mine, cluster.block_rank() - slice + peer);
#else
                const float* theirs = cluster.map_shared_rank(mine, peer);
#endif
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            acc[i][j][e] = acc[i][j][e] + theirs[((i * T::NT + j) * 4 + e) * T::THREADS + tid];
            }
        }
        cluster.sync();
        if (slice != 0) return;
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800 && !defined(TF_QMMF_REVERSE_K16) && !defined(TF_QMMF_K32)
qmmf_epilogue_sm70:
#endif
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                if (SK > 1 && !CLUSTER && !FUSE) {
                    float* dst = part + (static_cast<size_t>(slice) * M + row) * N + col;
                    if (col < N) dst[0] = acc[i][j][2 * h];
                    if (col + 1 < N) dst[1] = acc[i][j][2 * h + 1];
                    continue;
                }
                const float v0 = acc[i][j][2 * h] * scale, v1 = acc[i][j][2 * h + 1] * scale;
                if (F32) {
#ifdef TF_QMMF_STRIDED
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * ldy + col;
#else
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
#endif
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
#ifdef TF_QMMF_STRIDED
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * ldy + col;
#else
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
#endif
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
