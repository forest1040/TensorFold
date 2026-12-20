#pragma once

// gfx11 WMMA prefill GEMM (BF16, m >= 16): codes are exact in BF16, so WMMA sums match the dot2 chain bit for bit.

#include "common/wmma.hpp"
#include "tiles/epilogue.hpp"
#include "tiles/gemm.hpp"
#include "tiles/plan.hpp"

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX11
__device__ __forceinline__ void wmma_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ uint32_t wmma_cvt_u8(uint32_t v, int b) {
    uint32_t r;
    switch (b) {
        case 0: asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(r) : "v"(v)); break;
        case 1: asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(r) : "v"(v)); break;
        case 2: asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(r) : "v"(v)); break;
        default: asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(r) : "v"(v)); break;
    }
    return r;
}

__device__ __forceinline__ uint32_t wmma_pack_bf16(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

// Decode one 32-code chunk into 16 in-order BF16 pairs (4 x u32x4), bit-equal to Dec::pair<T>.
template <class Dec, class T>
__device__ __forceinline__ void wmma_decode_chunk(const uint32_t (&w)[Dec::kWords], u32x4* dst) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        uint32_t d[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            d[h] = __builtin_bit_cast(uint32_t, Dec::template pair<T>(w, v * 8 + h * 2));
        }
        dst[v] = u32x4{d[0], d[1], d[2], d[3]};
    }
}
#endif

// Dec reads the words and group terms, Act the rows of x, T (a matrix-core Dot) multiplies and Epi stores.
// SKEW stages x and the codes in unpadded rows (less LDS, so three blocks a WGP on RDNA3.5); the sums are the same.
template <class Dec, class Act, class T, class Epi, bool SKEW = false, bool PAIR_ROWS = false>
__device__ __forceinline__ void wmma_gemm_tile(typename Dec::Args& a) {
#if TF_DEVICE_WMMA_GFX11
    if (!Dec::take_item(a, blockIdx.z)) return;
    int bx, by;
    if constexpr (PAIR_ROWS) {
        // Visit the two row tiles sharing a weight panel together. A final odd row keeps its own columns.
        const int row = blockIdx.y & ~1;
        const int pos = (blockIdx.y & 1) * gridDim.x + blockIdx.x;
        const bool pair = row + 1 < static_cast<int>(gridDim.y);
        by = row + (pair ? (pos & 1) : 0);
        bx = pair ? pos >> 1 : pos;
    } else {
        band_tile(bx, by);
    }
    const int m0 = by * kGemmM;
    const int n0 = bx * kGemmN;
    if (m0 >= a.m || n0 >= a.n) return;
    // Rows padded to 20 words, or with SKEW unpadded, a pair 16 bytes on in 8-row groups: 8 readers on 8 bank groups.
    constexpr int kLdw = SKEW ? kGemmK / 2 : kGemmLd / 2;
    constexpr int kGroupW = SKEW ? 8 * kLdw + 12 : 8 * kLdw;
    constexpr int kLdw64 = 36;  // 64 BF16 + 8-half pad (144 B): 16B-aligned, bank-conflict-free for 128-bit LDS ops
    auto rowat = [](int r) { return SKEW ? (r >> 3) * kGroupW + (r & 7) * kLdw + (((r >> 1) & 3) << 2) : r * kLdw; };
    union Shared {
        struct {
            alignas(16) uint32_t xs[2][kGemmM / 8 * kGroupW];
            alignas(16) uint32_t ws[2][kGemmN / 8 * kGroupW];
            float sx[Dec::kBias ? 2 : 1][Dec::kBias ? kGemmM : 1];
            float sc[Dec::kBias ? 3 : 1][Dec::kBias ? kGemmN : 1];
            float bi[Dec::kBias ? 3 : 1][Dec::kBias ? kGemmN : 1];
        } k32;
        struct {
            alignas(16) uint32_t xs[Dec::kBias ? kGemmM * kLdw64 : 1];
            alignas(16) uint32_t ws[Dec::kBias ? kGemmN * kLdw64 : 1];
            float sx[Dec::kBias ? kGemmM : 1];
            float sc[Dec::kBias ? kGemmN : 1];
            float bi[Dec::kBias ? kGemmN : 1];
        } k64;
    };
    __shared__ Shared sh;

    const int tid = threadIdx.x;
    const int words_row = Dec::template row_words<int>(a);
    const int groups = Dec::kBias ? (a.k / a.group) : 1;
    const int rows_left = a.m - m0;
    const int line = tid & (kGemmN - 1);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int wm = wave & 3;
    const int wn = wave >> 2;
    const int rl = lane & 15;
    const int rh = lane >> 4;
    const bool live0 = wm * 32 < rows_left;
    const bool live1 = wm * 32 + 16 < rows_left;

    // Single-group K=64 fast path (group == 64): one 64-code group per iteration, register-prefetched, LDS-only sync.
    if constexpr (Dec::kBias) {
    if (a.group == 64) {
        const bool is_w = (tid >= 128);
        const bool wlive = wn * 64 < a.n - n0;
        const int row_s = m0 + line < a.m ? m0 + line : 0;
        const int col_s = n0 + line < a.n ? n0 + line : a.n - 1;
        const u32x4* xsrc = reinterpret_cast<const u32x4*>(Act::row(a, row_s));
        const uint32_t* wsrc = Dec::words(a) + static_cast<long long>(col_s) * words_row;
        const long long sb = static_cast<long long>(col_s) * groups;
        constexpr bool kCoalW8 = (Dec::kBits == 8 && !std::is_same_v<typename T::elem, __half>);
        constexpr bool kCoalW6 = (Dec::kBits == 6 && !std::is_same_v<typename T::elem, __half>);
        constexpr bool kCoalW4 = (Dec::kBits == 4 && !std::is_same_v<typename T::elem, __half>);

        // X-waves only touch pf.x and W-waves only touch pf.wt, so overlay them to stay <= 240 VGPRs (3 WGs/WGP).
        union {
            u32x4 x[8];
            struct {
                uint32_t w[2][Dec::kWords];
                typename Dec::Term term;
            } wt;
            struct {
                u32x4 w[kCoalW8 ? 4 : 2];
                typename Dec::Term term;
            } wc;
            struct {
                uint3 w[4];
                typename Dec::Term term;
            } wc6;
        } pf;

        auto fetch64 = [&](int g) {
            if (!is_w) {
#pragma unroll
                for (int v = 0; v < 8; ++v) pf.x[v] = xsrc[g * 8 + v];
            } else if constexpr (kCoalW8) {
                // 4 consecutive lanes load one column's 64 bytes (4 x 16B) contiguously across 4 passes of 32 columns.
                const int w_col4 = line & 3;
                const int w_c0 = line >> 2;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int c = n0 + w_c0 + p * 32;
                    const int cs = c < a.n ? c : a.n - 1;
                    const u32x4* wp = reinterpret_cast<const u32x4*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                    pf.wc.w[p] = wp[g * 4 + w_col4];
                }
                pf.wc.term = Dec::term(a, sb + g);
            } else if constexpr (kCoalW6) {
                // 4 consecutive lanes load one column's 48 bytes (4 x 12B uint3) contiguously across 4 passes of 32 columns.
                const int w_col4 = line & 3;
                const int w_c0 = line >> 2;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int c = n0 + w_c0 + p * 32;
                    const int cs = c < a.n ? c : a.n - 1;
                    const uint3* wp = reinterpret_cast<const uint3*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                    pf.wc6.w[p] = wp[g * 4 + w_col4];
                }
                pf.wc6.term = Dec::term(a, sb + g);
            } else if constexpr (kCoalW4) {
                // 2 consecutive lanes load one column's 32 bytes (2 x 16B) contiguously across 2 passes of 64 columns.
                const int w_col2 = line & 1;
                const int w_c0 = line >> 1;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int c = n0 + w_c0 + p * 64;
                    const int cs = c < a.n ? c : a.n - 1;
                    const u32x4* wp = reinterpret_cast<const u32x4*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                    pf.wc.w[p] = wp[g * 2 + w_col2];
                }
                pf.wc.term = Dec::term(a, sb + g);
            } else {
                Dec::template load<true>(wsrc + (2 * g + 0) * Dec::kWords, pf.wt.w[0]);
                Dec::template load<true>(wsrc + (2 * g + 1) * Dec::kWords, pf.wt.w[1]);
                pf.wt.term = Dec::term(a, sb + g);
            }
        };

        auto stash64 = [&]() {
            if (!is_w) {
                u32x4* xdst = reinterpret_cast<u32x4*>(sh.k64.xs + line * kLdw64);
                float run = 0.f;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    xdst[v] = pf.x[v];
                    const uint32_t q[4] = {pf.x[v].x, pf.x[v].y, pf.x[v].z, pf.x[v].w};
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const typename T::pair p = __builtin_bit_cast(typename T::pair, q[h]);
                        run += T::lo(p);
                        run += T::hi(p);
                    }
                }
                sh.k64.sx[line] = run;
            } else if constexpr (kCoalW8) {
                const int w_col4 = line & 3;
                const int w_c0 = line >> 2;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t w0 = pf.wc.w[p].x, w1 = pf.wc.w[p].y, w2 = pf.wc.w[p].z, w3 = pf.wc.w[p].w;
                    u32x4* wdst = reinterpret_cast<u32x4*>(sh.k64.ws + (w_c0 + p * 32) * kLdw64);
                    wdst[w_col4 * 2 + 0] = u32x4{
                        wmma_pack_bf16(wmma_cvt_u8(w0, 0), wmma_cvt_u8(w0, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(w0, 2), wmma_cvt_u8(w0, 3)),
                        wmma_pack_bf16(wmma_cvt_u8(w1, 0), wmma_cvt_u8(w1, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(w1, 2), wmma_cvt_u8(w1, 3)),
                    };
                    wdst[w_col4 * 2 + 1] = u32x4{
                        wmma_pack_bf16(wmma_cvt_u8(w2, 0), wmma_cvt_u8(w2, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(w2, 2), wmma_cvt_u8(w2, 3)),
                        wmma_pack_bf16(wmma_cvt_u8(w3, 0), wmma_cvt_u8(w3, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(w3, 2), wmma_cvt_u8(w3, 3)),
                    };
                }
                sh.k64.sc[line] = Dec::scale_value(a, pf.wc.term);
                sh.k64.bi[line] = Dec::bias_value(a, pf.wc.term);
            } else if constexpr (kCoalW6) {
                const int w_col4 = line & 3;
                const int w_c0 = line >> 2;
                auto pack4 = [](uint32_t v24) -> uint32_t {
                    return (v24 & 0x0000003Fu) | ((v24 << 2) & 0x00003F00u) |
                           ((v24 << 4) & 0x003F0000u) | ((v24 << 6) & 0x3F000000u);
                };
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t u0 = pf.wc6.w[p].x, u1 = pf.wc6.w[p].y, u2 = pf.wc6.w[p].z;
                    const uint32_t p0 = pack4(u0);
                    const uint32_t p1 = pack4((u0 >> 24) | (u1 << 8));
                    const uint32_t p2 = pack4((u1 >> 16) | (u2 << 16));
                    const uint32_t p3 = pack4(u2 >> 8);
                    u32x4* wdst = reinterpret_cast<u32x4*>(sh.k64.ws + (w_c0 + p * 32) * kLdw64);
                    wdst[w_col4 * 2 + 0] = u32x4{
                        wmma_pack_bf16(wmma_cvt_u8(p0, 0), wmma_cvt_u8(p0, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(p0, 2), wmma_cvt_u8(p0, 3)),
                        wmma_pack_bf16(wmma_cvt_u8(p1, 0), wmma_cvt_u8(p1, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(p1, 2), wmma_cvt_u8(p1, 3)),
                    };
                    wdst[w_col4 * 2 + 1] = u32x4{
                        wmma_pack_bf16(wmma_cvt_u8(p2, 0), wmma_cvt_u8(p2, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(p2, 2), wmma_cvt_u8(p2, 3)),
                        wmma_pack_bf16(wmma_cvt_u8(p3, 0), wmma_cvt_u8(p3, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(p3, 2), wmma_cvt_u8(p3, 3)),
                    };
                }
                sh.k64.sc[line] = Dec::scale_value(a, pf.wc6.term);
                sh.k64.bi[line] = Dec::bias_value(a, pf.wc6.term);
            } else if constexpr (kCoalW4) {
                const int w_col2 = line & 1;
                const int w_c0 = line >> 1;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t words[4] = {pf.wc.w[p].x, pf.wc.w[p].y, pf.wc.w[p].z, pf.wc.w[p].w};
                    u32x4* wdst = reinterpret_cast<u32x4*>(sh.k64.ws + (w_c0 + p * 64) * kLdw64);
#pragma unroll
                    for (int wd = 0; wd < 4; ++wd) {
                        const uint32_t e = words[wd] & 0x0F0F0F0Fu;
                        const uint32_t o = (words[wd] >> 4) & 0x0F0F0F0Fu;
                        wdst[w_col2 * 4 + wd] = u32x4{
                            wmma_pack_bf16(wmma_cvt_u8(e, 0), wmma_cvt_u8(o, 0)),
                            wmma_pack_bf16(wmma_cvt_u8(e, 1), wmma_cvt_u8(o, 1)),
                            wmma_pack_bf16(wmma_cvt_u8(e, 2), wmma_cvt_u8(o, 2)),
                            wmma_pack_bf16(wmma_cvt_u8(e, 3), wmma_cvt_u8(o, 3)),
                        };
                    }
                }
                sh.k64.sc[line] = Dec::scale_value(a, pf.wc.term);
                sh.k64.bi[line] = Dec::bias_value(a, pf.wc.term);
            } else {
                u32x4* wdst = reinterpret_cast<u32x4*>(sh.k64.ws + line * kLdw64);
                wmma_decode_chunk<Dec, T>(pf.wt.w[0], wdst);
                wmma_decode_chunk<Dec, T>(pf.wt.w[1], wdst + 4);
                sh.k64.sc[line] = Dec::scale_value(a, pf.wt.term);
                sh.k64.bi[line] = Dec::bias_value(a, pf.wt.term);
            }
        };

        const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = zero;

        fetch64(0);
        for (int g = 0; g < groups; ++g) {
            stash64();
            wmma_lds_sync();
            if (g + 1 < groups) fetch64(g + 1);
            if (live0 && wlive) {
                f32x8 d[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) d[mt][nt] = zero;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    bf16x16 bf[4];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        bf[nt] = frag16(sh.k64.ws + (wn * 64 + nt * 16 + rl) * kLdw64 + t * 8);
                    }
                    const bf16x16 a0 = frag16(sh.k64.xs + (wm * 32 + rl) * kLdw64 + t * 8);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) d[0][nt] = T::mma(a0, bf[nt], d[0][nt]);
                    if (live1) {
                        const bf16x16 a1 = frag16(sh.k64.xs + (wm * 32 + 16 + rl) * kLdw64 + t * 8);
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) d[1][nt] = T::mma(a1, bf[nt], d[1][nt]);
                    }
                }
                float sc[4], bi[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    sc[nt] = sh.k64.sc[wn * 64 + nt * 16 + rl];
                    bi[nt] = sh.k64.bi[wn * 64 + nt * 16 + rl];
                }
                float sx[2][8];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) sx[mt][i] = sh.k64.sx[wm * 32 + mt * 16 + 2 * i + rh];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[mt][nt][i] = Dec::fold_scale(acc[mt][nt][i], d[mt][nt][i], sc[nt]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[mt][nt][i] = Dec::fold_bias(acc[mt][nt][i], sx[mt][i], bi[nt]);
            }
            wmma_lds_sync();
        }
        if constexpr (PAIR_ROWS) {
            static_assert(std::is_same_v<Epi, GemmOut<T>>);
            // Resolve a routed row once for all four stores. The output type is uniform across the grid.
            auto store = [&](auto* dst) {
                using Out = std::remove_pointer_t<decltype(dst)>;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = m0 + wm * 32 + mt * 16 + 2 * i + rh;
                        if (row >= a.m) continue;
                        Out* target = dst + out_row(a, row) * a.n;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int col = n0 + wn * 64 + nt * 16 + rl;
                            if (col >= a.n) continue;
                            if constexpr (std::is_same_v<Out, float>) target[col] = acc[mt][nt][i];
                            else target[col] = narrow<T>(acc[mt][nt][i]);
                        }
                    }
                }
            };
            if (a.out16) store(reinterpret_cast<typename T::elem*>(a.out16));
            else store(a.out);
            return;
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m0 + wm * 32 + mt * 16 + 2 * i + rh;
                if (row >= a.m) continue;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = n0 + wn * 64 + nt * 16 + rl;
                    if (col < a.n) Epi::store(a, row, col, acc[mt][nt][i]);
                }
            }
        }
        return;
    }
    }

    auto& xs = sh.k32.xs;
    auto& ws = sh.k32.ws;
    auto& sx = sh.k32.sx;
    auto& sc = sh.k32.sc;
    auto& bi = sh.k32.bi;
    const int stages = a.k / kGemmK;
    const int per = Dec::kBias ? (a.group / kGemmK) : 1;
    const int per_log2 = Dec::kBias ? __builtin_ctz(per) : 0;  // groups are 32, 64 or 128 codes: one, two or four stages
    auto group_of = [&](int st) { return st >> per_log2; };
    auto group_start = [&](int st) { return (st & (per - 1)) == 0; };
    auto group_end = [&](int st) { return (st & (per - 1)) == per - 1; };
    const int side = __builtin_amdgcn_readfirstlane(tid >> 7);

    // Staging as in gemm_tile: half a column's codes and half a row of x a thread, two stages a fetch.
    const int col_s = n0 + line < a.n ? n0 + line : a.n - 1;
    const uint32_t* wsrc = Dec::words(a) + static_cast<long long>(col_s) * words_row;
    const int xrow = tid >> 1;
    const int xhalf = tid & 1;
    const bool xlive = wave * 16 < rows_left;
    const bool sums = side == 1 && (line & ~31) < rows_left;
    const int row_s = m0 + xrow < a.m ? m0 + xrow : 0;
    const typename Act::elem* xrow_ptr = Act::row(a, row_s);
    const u32x4* xsrc = reinterpret_cast<const u32x4*>(xrow_ptr);
    uint32_t wreg[2][Dec::kWords];
    u32x4 xreg[4];
    typename Dec::Term term[2];
    float run = 0.f;
    auto fetch = [&](int st0) {
        const int st1 = st0 + 1 < stages ? st0 + 1 : stages - 1;
        const int st = st0 < stages ? st0 : stages - 1;
        Dec::template load<true>(wsrc + st * Dec::kWords, wreg[0]);
        Dec::template load<true>(wsrc + st1 * Dec::kWords, wreg[1]);
        const int sx_ = xhalf ? st1 : st;
        if (xlive) {
#pragma unroll
            for (int v = 0; v < 4; ++v) xreg[v] = xsrc[sx_ * 4 + v];
        }
        if constexpr (Dec::kBias) {
            const long long base = static_cast<long long>(col_s) * groups;
            term[0] = Dec::term(a, base + group_of(st));
            term[1] = Dec::term(a, base + group_of(st1));
        }
    };
    auto stash = [&]<int J>(std::integral_constant<int, J>, int st, int buf) {
        u32x4* dst = reinterpret_cast<u32x4*>(ws[buf] + rowat(line) + side * 8);
        auto decode = [&]<int S>(std::integral_constant<int, S>) {
            if constexpr (requires { Dec::template decode_half_bf16<T, S>(wreg[J], dst); }) {
                Dec::template decode_half_bf16<T, S>(wreg[J], dst);
            } else {
#pragma unroll
                for (int v = 0; v < 2; ++v) {
                    uint32_t d[4];
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const int t = S * 16 + v * 8 + h * 2;
                        d[h] = __builtin_bit_cast(uint32_t, Dec::template pair<T>(wreg[J], t));
                    }
                    dst[v] = u32x4{d[0], d[1], d[2], d[3]};
                }
            }
        };
        if (side == 0) decode(std::integral_constant<int, 0>{}); else decode(std::integral_constant<int, 1>{});
        if (xhalf == J && xlive) {
            u32x4* xdst = reinterpret_cast<u32x4*>(xs[buf] + rowat(xrow));
#pragma unroll
            for (int v = 0; v < 4; ++v) xdst[v] = xreg[v];
        }
        if constexpr (Dec::kBias) {
            if (side == 0 && group_end(st)) {
                sc[group_of(st) % 3][line] = Dec::scale_value(a, term[J]);
                bi[group_of(st) % 3][line] = Dec::bias_value(a, term[J]);
            }
        }
    };
    auto sumx = [&](int st, int buf) {
        if (group_start(st)) run = 0.f;
        const u32x4* src = reinterpret_cast<const u32x4*>(xs[buf] + rowat(line));
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const u32x4 u = src[v];
            const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const typename T::pair p = __builtin_bit_cast(typename T::pair, q[h]);
                run += T::lo(p);
                run += T::hi(p);
            }
        }
        if (group_end(st)) sx[group_of(st) & 1][line] = run;
    };

    // Wave (wm, wn) owns rows 32 wm.., columns 64 wn.. (2 x 4 tiles); a lane: column lane % 16, rows 2 i + lane / 16.
    f32x8 acc[2][4];
    f32x8 d[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            d[mt][nt] = acc[mt][nt];
        }
    }
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    auto apply_bias = [&](int slot, int g) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (mt == 1 && !live1) continue;
            float s_x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s_x[i] = sx[g][wm * 32 + mt * 16 + 2 * i + rh];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float bias = bi[slot][wn * 64 + nt * 16 + rl];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = Dec::fold_bias(acc[mt][nt][i], s_x[i], bias);
            }
        }
    };
    fetch(0);
    stash(std::integral_constant<int, 0>{}, 0, 0);
    __syncthreads();
    auto step = [&]<int P>(std::integral_constant<int, P>, int s) {
        constexpr int cur = P;
        if constexpr (Dec::kBias) {
            if (live0 && s > 0 && group_end(s - 1)) apply_bias(group_of(s - 1) % 3, group_of(s - 1) & 1);
        }
        if constexpr (P == 1) fetch(s + 1);
        if (live0) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                bf16x16 bf[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) bf[nt] = frag16(ws[cur] + (wn * 8 + nt * 2) * kGroupW + rowat(rl) + t * 8);
                if constexpr (!Dec::kBias) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if (mt == 1 && !live1) continue;
                        const bf16x16 af = frag16(xs[cur] + (wm * 4 + mt * 2) * kGroupW + rowat(rl) + t * 8);
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = T::mma(af, bf[nt], acc[mt][nt]);
                    }
                } else {
                    // A group's first product starts from zero on a uniform branch, not a select per accumulator.
                    const bool first = t == 0 && group_start(s);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if (mt == 1 && !live1) continue;
                        const bf16x16 af = frag16(xs[cur] + (wm * 4 + mt * 2) * kGroupW + rowat(rl) + t * 8);
                        if (first) {
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt) d[mt][nt] = T::mma(af, bf[nt], zero);
                        } else {
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt) d[mt][nt] = T::mma(af, bf[nt], d[mt][nt]);
                        }
                    }
                }
            }
            if constexpr (Dec::kBias) {
                if (group_end(s)) {
                    const int g = group_of(s) % 3;
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if (mt == 1 && !live1) continue;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const float scale = sc[g][wn * 64 + nt * 16 + rl];
#pragma unroll
                            for (int i = 0; i < 8; ++i) acc[mt][nt][i] = Dec::fold_scale(acc[mt][nt][i], d[mt][nt][i], scale);
                        }
                    }
                }
            }
        }
        if constexpr (Dec::kBias) {
            if (sums) sumx(s, cur);
        }
        stash(std::integral_constant<int, P ^ 1>{}, s + 1, cur ^ 1);
        __syncthreads();
    };
    for (int s = 0; s < stages; s += 2) {
        step(std::integral_constant<int, 0>{}, s);
        if (s + 1 < stages) step(std::integral_constant<int, 1>{}, s + 1);
    }
    if constexpr (Dec::kBias) {
        if (live0 && group_end(stages - 1)) apply_bias(group_of(stages - 1) % 3, group_of(stages - 1) & 1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = m0 + wm * 32 + mt * 16 + 2 * i + rh;
            if (row >= a.m) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = n0 + wn * 64 + nt * 16 + rl;
                if (col < a.n) Epi::store(a, row, col, acc[mt][nt][i]);
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

// gfx11 Wave32 64x64 BF16 WMMA tile (BM=64, BN=64, BK=64, group=64, bits in {4,6,8}):
// Designed for M=33..64 (c=16 batched decode & medium prompts): 4 M-waves x 2 N-waves (8 waves = 100% active),
// 19.2 KiB LDS (3 blocks/CU), grid.y=1 (1x weight reads), 2x grid.x vs 128x128, 0-ULP bit-exact with wmma_gemm.
template <class Dec, class Act, class T, class Epi>
__device__ __forceinline__ void wmma_m64_tile(typename Dec::Args& a) {
#if TF_DEVICE_WMMA_GFX11
    constexpr int kM64 = 64;
    constexpr int kN64 = 64;
    constexpr int kLdw64 = 36;
    const int m0 = static_cast<int>(blockIdx.y) * kM64;
    const int n0 = static_cast<int>(blockIdx.x) * kN64;
    if (m0 >= a.m || n0 >= a.n) return;

    struct SharedM64 {
        alignas(16) uint32_t xs[kM64 * kLdw64];
        alignas(16) uint32_t ws[kN64 * kLdw64];
        float sx[kM64];
        float sc[kN64];
        float bi[kN64];
    };
    __shared__ SharedM64 sh;

    const int tid = threadIdx.x;
    const bool is_w = (tid >= 128);
    const int line = tid & 127;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int wm = wave & 3;   // 0..3 -> rows 0..15, 16..31, 32..47, 48..63
    const int wn = wave >> 2;  // 0..1 -> cols 0..31, 32..63 (2 x 16)
    const int rl = lane & 15;
    const int rh = lane >> 4;
    const int rows_left = a.m - m0;
    const int cols_left = a.n - n0;
    const bool wlive = (wm * 16 < rows_left) && (wn * 32 < cols_left);

    const int words_row = Dec::template row_words<int>(a);
    const int groups = a.k / 64;

    const int x_row = line >> 1;  // 0..63
    const int x_q = line & 1;     // 0..1 (2 lanes = 128B row, 4 u32x4 per lane)
    const int row_s = (m0 + x_row < a.m) ? (m0 + x_row) : 0;
    const u32x4* xsrc = reinterpret_cast<const u32x4*>(Act::row(a, row_s));

    const int col_term = (n0 + line < a.n) ? (n0 + line) : (a.n - 1);
    const long long sb_term = static_cast<long long>(col_term) * groups;

    constexpr bool kCoalW8 = (Dec::kBits == 8);
    constexpr bool kCoalW6 = (Dec::kBits == 6);
    constexpr bool kCoalW4 = (Dec::kBits == 4);

    union {
        u32x4 x[4];
        struct {
            u32x4 w[kCoalW8 ? 2 : 1];
            typename Dec::Term term;
        } wc;
        struct {
            uint3 w[2];
            typename Dec::Term term;
        } wc6;
    } pf;

    auto fetch64 = [&](int g) {
        if (!is_w) {
#pragma unroll
            for (int v = 0; v < 4; ++v) pf.x[v] = xsrc[g * 8 + x_q * 4 + v];
        } else if constexpr (kCoalW8) {
            const int w_col4 = line & 3;
            const int w_c0 = line >> 2;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c = n0 + w_c0 + p * 32;
                const int cs = c < a.n ? c : a.n - 1;
                const u32x4* wp = reinterpret_cast<const u32x4*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                pf.wc.w[p] = wp[g * 4 + w_col4];
            }
            if (line < kN64) pf.wc.term = Dec::term(a, sb_term + g);
        } else if constexpr (kCoalW6) {
            const int w_col4 = line & 3;
            const int w_c0 = line >> 2;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c = n0 + w_c0 + p * 32;
                const int cs = c < a.n ? c : a.n - 1;
                const uint3* wp = reinterpret_cast<const uint3*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                pf.wc6.w[p] = wp[g * 4 + w_col4];
            }
            if (line < kN64) pf.wc6.term = Dec::term(a, sb_term + g);
        } else if constexpr (kCoalW4) {
            const int w_col2 = line & 1;
            const int w_c = line >> 1;
            const int c = n0 + w_c;
            const int cs = c < a.n ? c : a.n - 1;
            const u32x4* wp = reinterpret_cast<const u32x4*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
            pf.wc.w[0] = wp[g * 2 + w_col2];
            if (line < kN64) pf.wc.term = Dec::term(a, sb_term + g);
        }
    };

    auto stash64 = [&]() {
        if (!is_w) {
            u32x4* xdst = reinterpret_cast<u32x4*>(sh.xs + x_row * kLdw64);
#pragma unroll
            for (int v = 0; v < 4; ++v) xdst[x_q * 4 + v] = pf.x[v];
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (x_q == 0) {
                float run = 0.f;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const u32x4 u = xdst[v];
                    const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const typename T::pair p = __builtin_bit_cast(typename T::pair, q[h]);
                        run += T::lo(p);
                        run += T::hi(p);
                    }
                }
                sh.sx[x_row] = run;
            }
        } else if constexpr (kCoalW8) {
            const int w_col4 = line & 3;
            const int w_c0 = line >> 2;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t w0 = pf.wc.w[p].x, w1 = pf.wc.w[p].y, w2 = pf.wc.w[p].z, w3 = pf.wc.w[p].w;
                u32x4* wdst = reinterpret_cast<u32x4*>(sh.ws + (w_c0 + p * 32) * kLdw64);
                wdst[w_col4 * 2 + 0] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(w0, 0), wmma_cvt_u8(w0, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(w0, 2), wmma_cvt_u8(w0, 3)),
                    wmma_pack_bf16(wmma_cvt_u8(w1, 0), wmma_cvt_u8(w1, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(w1, 2), wmma_cvt_u8(w1, 3)),
                };
                wdst[w_col4 * 2 + 1] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(w2, 0), wmma_cvt_u8(w2, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(w2, 2), wmma_cvt_u8(w2, 3)),
                    wmma_pack_bf16(wmma_cvt_u8(w3, 0), wmma_cvt_u8(w3, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(w3, 2), wmma_cvt_u8(w3, 3)),
                };
            }
            if (line < kN64) {
                sh.sc[line] = Dec::scale_value(a, pf.wc.term);
                sh.bi[line] = Dec::bias_value(a, pf.wc.term);
            }
        } else if constexpr (kCoalW6) {
            const int w_col4 = line & 3;
            const int w_c0 = line >> 2;
            auto pack4 = [](uint32_t v24) -> uint32_t {
                return (v24 & 0x0000003Fu) | ((v24 << 2) & 0x00003F00u) |
                       ((v24 << 4) & 0x003F0000u) | ((v24 << 6) & 0x3F000000u);
            };
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t u0 = pf.wc6.w[p].x, u1 = pf.wc6.w[p].y, u2 = pf.wc6.w[p].z;
                const uint32_t p0 = pack4(u0);
                const uint32_t p1 = pack4((u0 >> 24) | (u1 << 8));
                const uint32_t p2 = pack4((u1 >> 16) | (u2 << 16));
                const uint32_t p3 = pack4(u2 >> 8);
                u32x4* wdst = reinterpret_cast<u32x4*>(sh.ws + (w_c0 + p * 32) * kLdw64);
                wdst[w_col4 * 2 + 0] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(p0, 0), wmma_cvt_u8(p0, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(p0, 2), wmma_cvt_u8(p0, 3)),
                    wmma_pack_bf16(wmma_cvt_u8(p1, 0), wmma_cvt_u8(p1, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(p1, 2), wmma_cvt_u8(p1, 3)),
                };
                wdst[w_col4 * 2 + 1] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(p2, 0), wmma_cvt_u8(p2, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(p2, 2), wmma_cvt_u8(p2, 3)),
                    wmma_pack_bf16(wmma_cvt_u8(p3, 0), wmma_cvt_u8(p3, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(p3, 2), wmma_cvt_u8(p3, 3)),
                };
            }
            if (line < kN64) {
                sh.sc[line] = Dec::scale_value(a, pf.wc6.term);
                sh.bi[line] = Dec::bias_value(a, pf.wc6.term);
            }
        } else if constexpr (kCoalW4) {
            const int w_col2 = line & 1;
            const int w_c = line >> 1;
            const uint32_t words[4] = {pf.wc.w[0].x, pf.wc.w[0].y, pf.wc.w[0].z, pf.wc.w[0].w};
            u32x4* wdst = reinterpret_cast<u32x4*>(sh.ws + w_c * kLdw64);
#pragma unroll
            for (int wd = 0; wd < 4; ++wd) {
                const uint32_t e = words[wd] & 0x0F0F0F0Fu;
                const uint32_t o = (words[wd] >> 4) & 0x0F0F0F0Fu;
                wdst[w_col2 * 4 + wd] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(e, 0), wmma_cvt_u8(o, 0)),
                    wmma_pack_bf16(wmma_cvt_u8(e, 1), wmma_cvt_u8(o, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(e, 2), wmma_cvt_u8(o, 2)),
                    wmma_pack_bf16(wmma_cvt_u8(e, 3), wmma_cvt_u8(o, 3)),
                };
            }
            if (line < kN64) {
                sh.sc[line] = Dec::scale_value(a, pf.wc.term);
                sh.bi[line] = Dec::bias_value(a, pf.wc.term);
            }
        }
    };

    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc[2] = {zero, zero};

    fetch64(0);
    for (int g = 0; g < groups; ++g) {
        stash64();
        wmma_lds_sync();
        if (g + 1 < groups) fetch64(g + 1);
        if (wlive) {
            f32x8 d[2] = {zero, zero};
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const bf16x16 af = frag16(sh.xs + (wm * 16 + rl) * kLdw64 + t * 8);
                const bf16x16 bf0 = frag16(sh.ws + (wn * 32 + rl) * kLdw64 + t * 8);
                const bf16x16 bf1 = frag16(sh.ws + (wn * 32 + 16 + rl) * kLdw64 + t * 8);
                d[0] = T::mma(af, bf0, d[0]);
                d[1] = T::mma(af, bf1, d[1]);
            }
            float sx_r[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) sx_r[i] = sh.sx[wm * 16 + 2 * i + rh];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const float scale = sh.sc[wn * 32 + nt * 16 + rl];
                const float bias = sh.bi[wn * 32 + nt * 16 + rl];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[nt][i] = Dec::fold_scale(acc[nt][i], d[nt][i], scale);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[nt][i] = Dec::fold_bias(acc[nt][i], sx_r[i], bias);
            }
        }
        wmma_lds_sync();
    }
    if (wlive) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = n0 + wn * 32 + nt * 16 + rl;
            if (col >= a.n) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m0 + wm * 16 + 2 * i + rh;
                if (row < a.m) Epi::store(a, row, col, acc[nt][i]);
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

// Dedicated gfx11 Wave32 BF16 WMMA tile for group == 64 (BITS in {4, 6, 8}), breaking BOTH occupancy cliffs
// without adding a single extra barrier per group:
// - Tile: BM=64, BN=128, BK=64, 256 threads (8 waves: 2 in M x 4 in N, each wave owns 32x32 = acc[2][2]).
// - LDS: xs[64*36] (9,216 B) + ws[128*36] (18,432 B) + sx[64] (256 B) + sc[128] (512 B) + bi[128] (512 B)
//        = 28,928 B (28.25 KiB <= 32 KiB) -> 2 WG/CU fit in 64 KiB LDS.
// - VGPR: acc[2][2] (32) + d[2][2] (32) + 2-thread/row X prefetch (16) -> <= 140 VGPR (130..137, 0 spills) -> 2 WG/CU (16 waves/CU)!
// - Full BK=64 per iteration: only 2 barriers/group (same as affine_wmma_skew) and full BN=128 weight reuse.
template <class Dec, class Act, class T, class Epi>
__device__ __forceinline__ void wmma_g64_32k_tile(typename Dec::Args& a) {
#if TF_DEVICE_WMMA_GFX11
    static_assert(Dec::kBias && (Dec::kBits == 4 || Dec::kBits == 6 || Dec::kBits == 8),
                  "wmma_g64_32k_tile specializes MLX group=64 for 4/6/8-bit");
    if (!Dec::take_item(a, blockIdx.z)) return;
    if (a.group != 64 || a.k <= 0 || (a.k & 63) != 0) __builtin_trap();
    constexpr int kBm = 64;
    constexpr int kBn = 128;
    constexpr int kLdw64 = 36;  // 64 BF16 + 8-BF16 pad (144 B = 9 x u32x4): 16B-aligned, bank-conflict-free
    int bx, by;
    band_tile(bx, by);
    const int m0 = by * kBm;
    const int n0 = bx * kBn;
    if (m0 >= a.m || n0 >= a.n) return;

    struct SharedG64_64x128 {
        alignas(16) uint32_t xs[kBm * kLdw64];
        alignas(16) uint32_t ws[kBn * kLdw64];
        float sx[kBm];
        float sc[kBn];
        float bi[kBn];
    };
    static_assert(sizeof(SharedG64_64x128) == 28928, "wmma_g64_32k_tile LDS must be 28,928 B");
    __shared__ SharedG64_64x128 sh;

    const int tid = threadIdx.x;
    const int words_row = Dec::template row_words<int>(a);
    const int groups = a.k >> 6;
    const int rows_left = a.m - m0;
    const int line = tid & (kBn - 1);
    const int x_row = tid >> 1;
    const int x_half = tid & 1;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int wm = wave & 1;
    const int wn = wave >> 1;
    const int rl = lane & 15;
    const int rh = lane >> 4;
    const bool live0 = wm * 32 < rows_left;
    const bool live1 = wm * 32 + 16 < rows_left;
    const bool wlive = wn * 32 < a.n - n0;
    const bool is_w = (tid >= 128);

    const int row_s = (!is_w && (m0 + x_row < a.m)) ? (m0 + x_row) : 0;
    const int col_s = n0 + line < a.n ? n0 + line : a.n - 1;
    const u32x4* xsrc = reinterpret_cast<const u32x4*>(Act::row(a, row_s));
    const long long sb = static_cast<long long>(col_s) * groups;
    constexpr bool kCoalW8 = (Dec::kBits == 8 && !std::is_same_v<typename T::elem, __half>);
    constexpr bool kCoalW6 = (Dec::kBits == 6 && !std::is_same_v<typename T::elem, __half>);
    constexpr bool kCoalW4 = (Dec::kBits == 4 && !std::is_same_v<typename T::elem, __half>);

    union {
        u32x4 x[4];
        struct {
            u32x4 w[kCoalW8 ? 4 : 2];
            typename Dec::Term term;
        } wc;
        struct {
            uint3 w[4];
            typename Dec::Term term;
        } wc6;
    } pf;

    auto fetch64 = [&](int g) {
        if (!is_w) {
#pragma unroll
            for (int v = 0; v < 4; ++v) pf.x[v] = xsrc[g * 8 + x_half * 4 + v];
        } else if constexpr (kCoalW8) {
            const int w_col4 = line & 3;
            const int w_c0 = line >> 2;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int c = n0 + w_c0 + p * 32;
                const int cs = c < a.n ? c : a.n - 1;
                const u32x4* wp = reinterpret_cast<const u32x4*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                pf.wc.w[p] = wp[g * 4 + w_col4];
            }
            pf.wc.term = Dec::term(a, sb + g);
        } else if constexpr (kCoalW6) {
            const int w_col4 = line & 3;
            const int w_c0 = line >> 2;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int c = n0 + w_c0 + p * 32;
                const int cs = c < a.n ? c : a.n - 1;
                const uint3* wp = reinterpret_cast<const uint3*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                pf.wc6.w[p] = wp[g * 4 + w_col4];
            }
            pf.wc6.term = Dec::term(a, sb + g);
        } else if constexpr (kCoalW4) {
            const int w_col2 = line & 1;
            const int w_c0 = line >> 1;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c = n0 + w_c0 + p * 64;
                const int cs = c < a.n ? c : a.n - 1;
                const u32x4* wp = reinterpret_cast<const u32x4*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                pf.wc.w[p] = wp[g * 2 + w_col2];
            }
            pf.wc.term = Dec::term(a, sb + g);
        }
    };

    auto stash64 = [&]() {
        if (!is_w) {
            u32x4* xdst = reinterpret_cast<u32x4*>(sh.xs + x_row * kLdw64) + x_half * 4;
            float run = 0.f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                xdst[v] = pf.x[v];
                const uint32_t q[4] = {pf.x[v].x, pf.x[v].y, pf.x[v].z, pf.x[v].w};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const typename T::pair p = __builtin_bit_cast(typename T::pair, q[h]);
                    run += T::lo(p);
                    run += T::hi(p);
                }
            }
            const float other = __shfl_xor(run, 1);
            if (x_half == 0) sh.sx[x_row] = run + other;
        } else if constexpr (kCoalW8) {
            const int w_col4 = line & 3;
            const int w_c0 = line >> 2;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t w0 = pf.wc.w[p].x, w1 = pf.wc.w[p].y, w2 = pf.wc.w[p].z, w3 = pf.wc.w[p].w;
                u32x4* wdst = reinterpret_cast<u32x4*>(sh.ws + (w_c0 + p * 32) * kLdw64);
                wdst[w_col4 * 2 + 0] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(w0, 0), wmma_cvt_u8(w0, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(w0, 2), wmma_cvt_u8(w0, 3)),
                    wmma_pack_bf16(wmma_cvt_u8(w1, 0), wmma_cvt_u8(w1, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(w1, 2), wmma_cvt_u8(w1, 3)),
                };
                wdst[w_col4 * 2 + 1] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(w2, 0), wmma_cvt_u8(w2, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(w2, 2), wmma_cvt_u8(w2, 3)),
                    wmma_pack_bf16(wmma_cvt_u8(w3, 0), wmma_cvt_u8(w3, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(w3, 2), wmma_cvt_u8(w3, 3)),
                };
            }
            sh.sc[line] = Dec::scale_value(a, pf.wc.term);
            sh.bi[line] = Dec::bias_value(a, pf.wc.term);
        } else if constexpr (kCoalW6) {
            const int w_col4 = line & 3;
            const int w_c0 = line >> 2;
            auto pack4 = [](uint32_t v24) -> uint32_t {
                return (v24 & 0x0000003Fu) | ((v24 << 2) & 0x00003F00u) |
                       ((v24 << 4) & 0x003F0000u) | ((v24 << 6) & 0x3F000000u);
            };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t u0 = pf.wc6.w[p].x, u1 = pf.wc6.w[p].y, u2 = pf.wc6.w[p].z;
                const uint32_t p0 = pack4(u0);
                const uint32_t p1 = pack4((u0 >> 24) | (u1 << 8));
                const uint32_t p2 = pack4((u1 >> 16) | (u2 << 16));
                const uint32_t p3 = pack4(u2 >> 8);
                u32x4* wdst = reinterpret_cast<u32x4*>(sh.ws + (w_c0 + p * 32) * kLdw64);
                wdst[w_col4 * 2 + 0] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(p0, 0), wmma_cvt_u8(p0, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(p0, 2), wmma_cvt_u8(p0, 3)),
                    wmma_pack_bf16(wmma_cvt_u8(p1, 0), wmma_cvt_u8(p1, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(p1, 2), wmma_cvt_u8(p1, 3)),
                };
                wdst[w_col4 * 2 + 1] = u32x4{
                    wmma_pack_bf16(wmma_cvt_u8(p2, 0), wmma_cvt_u8(p2, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(p2, 2), wmma_cvt_u8(p2, 3)),
                    wmma_pack_bf16(wmma_cvt_u8(p3, 0), wmma_cvt_u8(p3, 1)),
                    wmma_pack_bf16(wmma_cvt_u8(p3, 2), wmma_cvt_u8(p3, 3)),
                };
            }
            sh.sc[line] = Dec::scale_value(a, pf.wc6.term);
            sh.bi[line] = Dec::bias_value(a, pf.wc6.term);
        } else if constexpr (kCoalW4) {
            const int w_col2 = line & 1;
            const int w_c0 = line >> 1;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t words[4] = {pf.wc.w[p].x, pf.wc.w[p].y, pf.wc.w[p].z, pf.wc.w[p].w};
                u32x4* wdst = reinterpret_cast<u32x4*>(sh.ws + (w_c0 + p * 64) * kLdw64);
#pragma unroll
                for (int wd = 0; wd < 4; ++wd) {
                    const uint32_t e = words[wd] & 0x0F0F0F0Fu;
                    const uint32_t o = (words[wd] >> 4) & 0x0F0F0F0Fu;
                    wdst[w_col2 * 4 + wd] = u32x4{
                        wmma_pack_bf16(wmma_cvt_u8(e, 0), wmma_cvt_u8(o, 0)),
                        wmma_pack_bf16(wmma_cvt_u8(e, 1), wmma_cvt_u8(o, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(e, 2), wmma_cvt_u8(o, 2)),
                        wmma_pack_bf16(wmma_cvt_u8(e, 3), wmma_cvt_u8(o, 3)),
                    };
                }
            }
            sh.sc[line] = Dec::scale_value(a, pf.wc.term);
            sh.bi[line] = Dec::bias_value(a, pf.wc.term);
        }
    };

    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc[2][2] = {{zero, zero}, {zero, zero}};

    fetch64(0);
    for (int g = 0; g < groups; ++g) {
        stash64();
        wmma_lds_sync();
        if (g + 1 < groups) fetch64(g + 1);
        if (live0 && wlive) {
            f32x8 d[2][2] = {{zero, zero}, {zero, zero}};
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const bf16x16 bf0 = frag16(sh.ws + (wn * 32 + 0 + rl) * kLdw64 + t * 8);
                const bf16x16 bf1 = frag16(sh.ws + (wn * 32 + 16 + rl) * kLdw64 + t * 8);
                const bf16x16 a0 = frag16(sh.xs + (wm * 32 + rl) * kLdw64 + t * 8);
                d[0][0] = T::mma(a0, bf0, d[0][0]);
                d[0][1] = T::mma(a0, bf1, d[0][1]);
                if (live1) {
                    const bf16x16 a1 = frag16(sh.xs + (wm * 32 + 16 + rl) * kLdw64 + t * 8);
                    d[1][0] = T::mma(a1, bf0, d[1][0]);
                    d[1][1] = T::mma(a1, bf1, d[1][1]);
                }
            }
            const float sc0 = sh.sc[wn * 32 + 0 + rl];
            const float sc1 = sh.sc[wn * 32 + 16 + rl];
            const float bi0 = sh.bi[wn * 32 + 0 + rl];
            const float bi1 = sh.bi[wn * 32 + 16 + rl];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if (mt == 1 && !live1) break;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sx_v = sh.sx[wm * 32 + mt * 16 + 2 * i + rh];
                    acc[mt][0][i] = Dec::fold_bias(Dec::fold_scale(acc[mt][0][i], d[mt][0][i], sc0), sx_v, bi0);
                    acc[mt][1][i] = Dec::fold_bias(Dec::fold_scale(acc[mt][1][i], d[mt][1][i], sc1), sx_v, bi1);
                }
            }
        }
        if (g + 1 < groups) wmma_lds_sync();
    }
    if (live0 && wlive) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (mt == 1 && !live1) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m0 + wm * 32 + mt * 16 + 2 * i + rh;
                if (row >= a.m) continue;
                const int col0 = n0 + wn * 32 + 0 + rl;
                const int col1 = n0 + wn * 32 + 16 + rl;
                if (col0 < a.n) Epi::store(a, row, col0, acc[mt][0][i]);
                if (col1 < a.n) Epi::store(a, row, col1, acc[mt][1][i]);
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace rocm
}  // namespace tf
