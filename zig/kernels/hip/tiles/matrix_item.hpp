#pragma once

// gfx11 WMMA prefill GEMM for a routed item of few rows: RM x 16 rows a block, all 8 waves split the 128 columns.

#include "common/wmma.hpp"
#include "tiles/gemm.hpp"
#include "tiles/gemm_kp.hpp"
#include "tiles/plan.hpp"

namespace tf {
namespace rocm {

// The most rows a launch's cut sends to K-parallel passes, the rows a pass takes and the columns a lane takes in it.
constexpr int kItemFewRows = 8;
constexpr int kItemFewPass = 2;
constexpr int kItemFewCols = 2;

// Same staging, stage order and per-element sums as wmma_gemm_tile, so each output equals that tile's byte for byte.
template <class Dec, class Act, class T, class Epi, int RM, class Few>
__device__ __forceinline__ void wmma_item_tile(typename Dec::Args& a) {
#if TF_DEVICE_WMMA_GFX11
    if (!Dec::take_item(a, blockIdx.z)) return;
    constexpr int kRows = RM * 16;
    const int bx = blockIdx.x;
    const int m0 = blockIdx.y * kRows;
    if (m0 >= a.m) return;
    constexpr int kLdw = kGemmLd / 2;
    __shared__ __attribute__((aligned(16))) uint32_t xs[2][kRows * kLdw];
    __shared__ __attribute__((aligned(16))) uint32_t ws[2][kGemmN * kLdw];
    __shared__ float sx[2][kRows];
    __shared__ float sc[3][kGemmN];
    __shared__ float bi[3][kGemmN];

    const int tid = threadIdx.x;
    const int n0 = bx * kGemmN;

    // An item within the launch's cut takes K-parallel passes with Few's Dot and epilogue: same bytes, no matrix core.
    if (a.m <= (a.route.few < kItemFewRows ? a.route.few : kItemFewRows)) {
        constexpr int CB = kItemFewCols;
        constexpr int R = kItemFewPass;
        // a pass's partials, a row a lane: each wave's own slice of the two code stages, which this path leaves unused
        constexpr int kLane = (R * CB + 1) + (R + 1) + 2 * (CB + 1);
        static_assert(8 * 32 * kLane <= 2 * kGemmN * kLdw, "the few-row passes' partials fit the tile's code stages");
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
        const auto lds = [wave](int lane) {
            float* const row = reinterpret_cast<float*>(&ws[0][0]) + (wave * 32 + lane) * kLane;
            return KpRows{row, row + R * CB + 1, row + R * CB + 1 + R + 1, row + R * CB + 1 + R + 1 + CB + 1};
        };
        // The 8 waves walk the block's columns side by side, CB a lane set a pass, R rows of the item a pass.
        const int span = CB * (32 / kp_lanes(a.k / a.group));
        const int end = n0 + kGemmN < a.n ? n0 + kGemmN : a.n;
        for (int colw = n0 + wave * span; colw < end; colw += 8 * span) {
            gemm_kp_wave<Dec, Act, typename Few::Dot, typename Few::Epi, CB, R, true>(a, colw, 0, R, lds);
            if constexpr (!Few::every_pass) break;  // the contract's control stops after a wave's first
        }
        return;
    }
    const int words_row = Dec::template row_words<int>(a);
    const int groups = a.k / a.group;
    const int stages = a.k / kGemmK;
    const int per = a.group / kGemmK;
    const int rows_left = a.m - m0;
    const int line = tid & (kGemmN - 1);
    const int side = __builtin_amdgcn_readfirstlane(tid >> 7);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;

    // Weights as in wmma_gemm_tile; x is staged by the first 2 * kRows threads, two stages a fetch.
    const int col_s = n0 + line < a.n ? n0 + line : a.n - 1;
    const uint32_t* wsrc = Dec::words(a) + static_cast<long long>(col_s) * words_row;
    const int xrow = tid >> 1;
    const int xhalf = tid & 1;
    const bool xlive = xrow < kRows && (xrow & ~15) < rows_left;
    const bool sums = side == 1 && line < kRows;
    const int row_s = xrow < kRows && m0 + xrow < a.m ? m0 + xrow : 0;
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
        const long long base = static_cast<long long>(col_s) * groups;
        term[0] = Dec::term(a, base + st / per);
        term[1] = Dec::term(a, base + st1 / per);
    };
    auto stash = [&]<int J>(std::integral_constant<int, J>, int st, int buf) {
        u32x4* dst = reinterpret_cast<u32x4*>(ws[buf] + line * kLdw + side * 8);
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
            u32x4* xdst = reinterpret_cast<u32x4*>(xs[buf] + xrow * kLdw);
#pragma unroll
            for (int v = 0; v < 4; ++v) xdst[v] = xreg[v];
        }
        if (side == 0 && st % per == per - 1) {
            sc[(st / per) % 3][line] = Dec::scale_value(a, term[J]);
            bi[(st / per) % 3][line] = Dec::bias_value(a, term[J]);
        }
    };
    auto sumx = [&](int st, int buf) {
        if (st % per == 0) run = 0.f;
        const u32x4* src = reinterpret_cast<const u32x4*>(xs[buf] + line * kLdw);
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
        if (st % per == per - 1) sx[(st / per) & 1][line] = run;
    };

    // Wave w owns columns 16 w..; a lane: column lane % 16, rows 2 i + lane / 16 of each of the RM row tiles.
    const int rl = lane & 15;
    const int rh = lane >> 4;
    const int cw = wave * 16;
    f32x8 acc[RM];
    f32x8 d[RM];
#pragma unroll
    for (int mt = 0; mt < RM; ++mt) {
        acc[mt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        d[mt] = acc[mt];
    }
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    auto apply_bias = [&](int slot, int g) {
        const float bias = bi[slot][cw + rl];
#pragma unroll
        for (int mt = 0; mt < RM; ++mt) {
            if (mt * 16 >= rows_left) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mt][i] = Dec::fold_bias(acc[mt][i], sx[g][mt * 16 + 2 * i + rh], bias);
        }
    };
    fetch(0);
    stash(std::integral_constant<int, 0>{}, 0, 0);
    __syncthreads();
    auto step = [&]<int P>(std::integral_constant<int, P>, int s) {
        constexpr int cur = P;
        if (s > 0 && (s - 1) % per == per - 1) apply_bias(((s - 1) / per) % 3, ((s - 1) / per) & 1);
        if constexpr (P == 1) fetch(s + 1);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const bf16x16 bf = frag16(ws[cur] + (cw + rl) * kLdw + t * 8);
            const bool first = t == 0 && s % per == 0;
#pragma unroll
            for (int mt = 0; mt < RM; ++mt) {
                if (mt * 16 >= rows_left) continue;
                const bf16x16 af = frag16(xs[cur] + (mt * 16 + rl) * kLdw + t * 8);
                d[mt] = T::mma(af, bf, first ? zero : d[mt]);
            }
        }
        if (s % per == per - 1) {
            const float scale = sc[(s / per) % 3][cw + rl];
#pragma unroll
            for (int mt = 0; mt < RM; ++mt) {
                if (mt * 16 >= rows_left) continue;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] = Dec::fold_scale(acc[mt][i], d[mt][i], scale);
            }
        }
        if (sums) sumx(s, cur);
        stash(std::integral_constant<int, P ^ 1>{}, s + 1, cur ^ 1);
        __syncthreads();
    };
    for (int s = 0; s < stages; s += 2) {
        step(std::integral_constant<int, 0>{}, s);
        if (s + 1 < stages) step(std::integral_constant<int, 1>{}, s + 1);
    }
    if ((stages - 1) % per == per - 1) apply_bias(((stages - 1) / per) % 3, ((stages - 1) / per) & 1);
    const int col = n0 + cw + rl;
    if (col >= a.n) return;
#pragma unroll
    for (int mt = 0; mt < RM; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = m0 + mt * 16 + 2 * i + rh;
            if (row < a.m) Epi::store(a, row, col, acc[mt][i]);
        }
    }
#else
    // Never launched off gfx11; the lanes' own id keeps the stub a kernel the limits records can name.
    if (threadIdx.x < 100u) __builtin_trap();
#endif
}


// Dequantize 16 consecutive 4-bit MLX codes (2 uint32 words) directly into a gfx11 BF16 WMMA B-fragment (zero ws LDS).
__device__ __forceinline__ bf16x16 mlx4_frag16_bf16(uint32_t w0, uint32_t w1) {
    auto cvt = [](uint32_t v, int b) -> uint32_t {
        uint32_t r;
        switch (b) {
            case 0: asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(r) : "v"(v)); break;
            case 1: asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(r) : "v"(v)); break;
            case 2: asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(r) : "v"(v)); break;
            default: asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(r) : "v"(v)); break;
        }
        return r;
    };
    auto pack2 = [](uint32_t lo, uint32_t hi) -> uint32_t {
        return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
    };
    uint32_t out[8];
    const uint32_t ws[2] = {w0, w1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t e = ws[i] & 0x0F0F0F0Fu;
        const uint32_t o = (ws[i] >> 4) & 0x0F0F0F0Fu;
        out[4 * i + 0] = pack2(cvt(e, 0), cvt(o, 0));
        out[4 * i + 1] = pack2(cvt(e, 1), cvt(o, 1));
        out[4 * i + 2] = pack2(cvt(e, 2), cvt(o, 2));
        out[4 * i + 3] = pack2(cvt(e, 3), cvt(o, 3));
    }
    return __builtin_bit_cast(bf16x16, out);
}

// Zero-ws K_TILE=64 fused Gate+Up+SwiGLU grouped WMMA for 4-bit g64 routed MoE prefill (kills `both` + moeAct!).
// Grid: (cdiv(width, 64), cdiv(m, 64), live), Block: (128, 1, 1). a.out16 = BF16 act[pairs, width], a.n = 2 * width.
__device__ __forceinline__ void wmma_item_gu_silu_4_body(Affine a, float limit) {
#if TF_DEVICE_WMMA_GFX11
    if (!MlxDecoder<4>::take_item(a, blockIdx.z)) return;
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    if (m0 >= a.m) return;
    const int rows_left = a.m - m0;
    const int width = a.n >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lid = tid & 31, rl = lid & 15, rh = lid >> 4;
    const int col = static_cast<int>(blockIdx.x) * 64 + wid * 16 + rl;
    const int col_c = col < width ? col : width - 1;
    const int groups = a.k >> 6;
    const int words_row = a.k >> 3;

    __shared__ __attribute__((aligned(16))) uint16_t sX[64][72];
    __shared__ float sSum[64];

    const int xrow = tid >> 1, xhalf = tid & 1;
    const uint16_t* xsrc = reinterpret_cast<const uint16_t*>(BF16Act::row(a, m0 + xrow < a.m ? m0 + xrow : 0));
    const uint32_t* wg_base = a.words + static_cast<long long>(col_c) * words_row;
    const uint32_t* wu_base = a.words + static_cast<long long>(col_c + width) * words_row;
    const typename MlxDecoder<4>::StreamTerms terms(a);
    const long long sg_base = static_cast<long long>(col_c) * groups;
    const long long su_base = static_cast<long long>(col_c + width) * groups;

    f32x8 acc_g[4] = {}, acc_u[4] = {};
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int g = 0; g < groups; ++g) {
        const u32x4* xp = reinterpret_cast<const u32x4*>(xsrc + g * 64 + xhalf * 32);
        u32x4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3];
        u32x4* dst = reinterpret_cast<u32x4*>(&sX[xrow][xhalf * 32]);
        dst[0] = xv0; dst[1] = xv1; dst[2] = xv2; dst[3] = xv3;
        const uint32_t raw[16] = {xv0.x,xv0.y,xv0.z,xv0.w, xv1.x,xv1.y,xv1.z,xv1.w,
                                  xv2.x,xv2.y,xv2.z,xv2.w, xv3.x,xv3.y,xv3.z,xv3.w};
        float rs = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) rs = DotBF16::dot(__builtin_bit_cast(DotBF16::pair, raw[i]),
                                                       __builtin_bit_cast(DotBF16::pair, 0x3f803f80u), rs);
        rs += __shfl_xor(rs, 1, 32);
        if (xhalf == 0) sSum[xrow] = rs;

        const u32x4 gw0 = reinterpret_cast<const u32x4*>(wg_base + g * 8)[0];
        const u32x4 gw1 = reinterpret_cast<const u32x4*>(wg_base + g * 8)[1];
        const u32x4 uw0 = reinterpret_cast<const u32x4*>(wu_base + g * 8)[0];
        const u32x4 uw1 = reinterpret_cast<const u32x4*>(wu_base + g * 8)[1];
        const float scg = terms.widen(terms.scale_raw(sg_base + g)), big = terms.widen(terms.bias_raw(sg_base + g));
        const float scu = terms.widen(terms.scale_raw(su_base + g)), biu = terms.widen(terms.bias_raw(su_base + g));
        __syncthreads();

        const uint32_t gw[8] = {gw0.x,gw0.y,gw0.z,gw0.w, gw1.x,gw1.y,gw1.z,gw1.w};
        const uint32_t uw[8] = {uw0.x,uw0.y,uw0.z,uw0.w, uw1.x,uw1.y,uw1.z,uw1.w};
        f32x8 dg[4] = {zero, zero, zero, zero}, du[4] = {zero, zero, zero, zero};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const bf16x16 fg = mlx4_frag16_bf16(gw[2 * sub], gw[2 * sub + 1]);
            const bf16x16 fu = mlx4_frag16_bf16(uw[2 * sub], uw[2 * sub + 1]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= rows_left) break;
                const bf16x16 fa = frag16(reinterpret_cast<const uint32_t*>(&sX[mt * 16 + rl][sub * 16]));
                dg[mt] = WmmaBF16::mma(fa, fg, dg[mt]);
                du[mt] = WmmaBF16::mma(fa, fu, du[mt]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt * 16 >= rows_left) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sx = sSum[mt * 16 + 2 * i + rh];
                acc_g[mt][i] = fmaf(sx, big, fmaf(dg[mt][i], scg, acc_g[mt][i]));
                acc_u[mt][i] = fmaf(sx, biu, fmaf(du[mt][i], scu, acc_u[mt][i]));
            }
        }
        __syncthreads();
    }
    if (col >= width) return;
    __bf16* out16 = static_cast<__bf16*>(static_cast<void*>(a.out16));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt * 16 >= rows_left) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = m0 + mt * 16 + 2 * i + rh;
            if (r >= a.m) continue;
            float gv = acc_g[mt][i], uv = acc_u[mt][i];
            if (limit > 0.f) { gv = fminf(gv, limit); uv = fminf(fmaxf(uv, -limit), limit); }
            out16[out_row(a, r) * width + col] = narrow<DotBF16>((gv / (1.f + expf(-gv))) * uv);
        }
    }
#else
    if (threadIdx.x < 100u) __builtin_trap();
#endif
}

// Zero-ws K_TILE=64 grouped BF16 WMMA for 4-bit g64 routed MoE down_proj prefill (FP32 output).
// Grid: (cdiv(n, 128), cdiv(m, 64), live), Block: (256, 1, 1) -> 8 waves x 16 cols, 9.5 KiB LDS!
__device__ __forceinline__ void wmma_item_down_4_body(Affine a) {
#if TF_DEVICE_WMMA_GFX11
    if (!MlxDecoder<4>::take_item(a, blockIdx.z)) return;
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    if (m0 >= a.m) return;
    const int rows_left = a.m - m0;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lid = tid & 31, rl = lid & 15, rh = lid >> 4;
    const int col = static_cast<int>(blockIdx.x) * 128 + wid * 16 + rl;
    const int col_c = col < a.n ? col : a.n - 1;
    const int groups = a.k >> 6;
    const int words_row = a.k >> 3;

    __shared__ __attribute__((aligned(16))) uint16_t sX[64][72];
    __shared__ float sSum[64];

    const int xrow = tid >> 2, xq = tid & 3;
    const uint16_t* xsrc = reinterpret_cast<const uint16_t*>(BF16Act::row(a, m0 + xrow < a.m ? m0 + xrow : 0));
    const uint32_t* w_base = a.words + static_cast<long long>(col_c) * words_row;
    const typename MlxDecoder<4>::StreamTerms terms(a);
    const long long s_base = static_cast<long long>(col_c) * groups;

    f32x8 acc[4] = {};
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int g = 0; g < groups; ++g) {
        const u32x4* xp = reinterpret_cast<const u32x4*>(xsrc + g * 64 + xq * 16);
        const u32x4 xv0 = xp[0], xv1 = xp[1];
        u32x4* dst = reinterpret_cast<u32x4*>(&sX[xrow][xq * 16]);
        dst[0] = xv0; dst[1] = xv1;
        const uint32_t raw[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
        float rs = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            rs = DotBF16::dot(__builtin_bit_cast(DotBF16::pair, raw[i]),
                              __builtin_bit_cast(DotBF16::pair, 0x3f803f80u), rs);
        rs += __shfl_xor(rs, 1, 32);
        rs += __shfl_xor(rs, 2, 32);
        if (xq == 0) sSum[xrow] = rs;

        const u32x4 wv0 = reinterpret_cast<const u32x4*>(w_base + g * 8)[0];
        const u32x4 wv1 = reinterpret_cast<const u32x4*>(w_base + g * 8)[1];
        const float sc = terms.widen(terms.scale_raw(s_base + g));
        const float bi = terms.widen(terms.bias_raw(s_base + g));
        __syncthreads();

        const uint32_t gw[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
        f32x8 d[4] = {zero, zero, zero, zero};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const bf16x16 fb = mlx4_frag16_bf16(gw[2 * sub], gw[2 * sub + 1]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= rows_left) break;
                const bf16x16 fa = frag16(reinterpret_cast<const uint32_t*>(&sX[mt * 16 + rl][sub * 16]));
                d[mt] = WmmaBF16::mma(fa, fb, d[mt]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt * 16 >= rows_left) break;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[mt][i] = fmaf(sSum[mt * 16 + 2 * i + rh], bi, fmaf(d[mt][i], sc, acc[mt][i]));
        }
        __syncthreads();
    }
    if (col >= a.n) return;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt * 16 >= rows_left) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = m0 + mt * 16 + 2 * i + rh;
            if (r < a.m) a.out[out_row(a, r) * a.n + col] = acc[mt][i];
        }
    }
#else
    if (threadIdx.x < 100u) __builtin_trap();
#endif
}

}  // namespace rocm
}  // namespace tf
