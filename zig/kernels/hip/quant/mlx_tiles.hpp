#pragma once

// MLX affine kernels: each shared tile over the MLX decoder, identity encoder and Dot, named as the launchers look up.

#include <type_traits>

#include "quant/act.hpp"
#include "quant/mlx_decoder.hpp"
#include "tiles/dot2.hpp"
#include "tiles/epilogue.hpp"
#include "tiles/gemm.hpp"
#include "tiles/gemm_kp.hpp"
#include "tiles/matrix_gemm.hpp"
#include "tiles/matrix_gemm_iu8.hpp"
#include "tiles/matrix_item.hpp"
#include "tiles/stream.hpp"
#include "tiles/wmma12_affine.hpp"

namespace tf {
namespace rocm {

// ---- the prefill GEMM tile ----

template <typename T, int BITS, int RT>
__global__ void __launch_bounds__(256) affine_gemm_block(Affine a) {
    gemm_tile<MlxDecoder<BITS>, IdentityAct<T>, T, GemmOut<T>, RT>(a);
}

// ---- the K-parallel tiles of a short prompt ----

template <typename T, int BITS, int CB, int R, int WAVES, int RB, bool LOOP>
__global__ void __launch_bounds__(32 * WAVES) affine_gemm_kp(Affine a) {
    gemm_kp_tile<MlxDecoder<BITS>, IdentityAct<T>, T, GemmOut<T>, CB, R, WAVES, RB, LOOP>(a);
}

// ---- the prefill GEMM tile on the matrix cores of gfx11 ----

template <int BITS>
__global__ void __launch_bounds__(256) affine_wmma_gemm(Affine a) {
    wmma_gemm_tile<MlxDecoder<BITS>, BF16Act, WmmaBF16, GemmOut<WmmaBF16>>(a);
}

// ---- the same with unpadded, skewed staging rows: less LDS, three blocks a WGP on RDNA3.5 ----

template <int BITS>
__global__ void __launch_bounds__(256) affine_wmma_skew(Affine a) {
    wmma_gemm_tile<MlxDecoder<BITS>, BF16Act, WmmaBF16, GemmOut<WmmaBF16>, true>(a);
}

// ---- Dedicated group==64 WMMA tile: BM=64, BN=128, BK=64 (28,928 B LDS, <=140 VGPR, 2 WG/CU) ----

template <int BITS>
__global__ void __launch_bounds__(256, 2) affine_wmma_g64_32k(Affine a) {
    wmma_g64_32k_tile<MlxDecoder<BITS>, BF16Act, WmmaBF16, GemmOut<WmmaBF16>>(a);
}

// ---- Wave32 iu8 WMMA prefill tile (A8W4 / A8W6, BM=128, BN=128, BK=64, 2x BF16 WMMA TOPS on gfx1151) ----

template <int BITS>
__global__ void __launch_bounds__(256) affine_wmma_iu8(Affine a) {
    wmma_iu8_gemm_tile<MlxDecoder<BITS>, BF16Act, GemmOut<WmmaBF16>>(a);
}

template <int BITS>
__global__ void __launch_bounds__(256) affine_wmma_iu8_hoisted(Affine a, const int8_t* x_i8, const float* x_sc,
                                                               const float* x_sum) {
    wmma_iu8_hoisted_tile<MlxDecoder<BITS>, BF16Act, GemmOut<WmmaBF16>>(a, x_i8, x_sc, x_sum);
}

// ---- the prefill GEMM tile on the matrix cores of gfx12 ----

template <int BITS>
__global__ void __launch_bounds__(W12Affine::Threads) affine_wmma12_gemm(Affine a) {
    wmma12_affine_tile<W12Affine, MlxDecoder<BITS>, BF16Act, GemmOut<DotBF16>>(a);
}

// ---- the same on 64 or 32 rows a block, for a routed item or a product of few rows ----

template <int ROWS>
using W12AffineRows = std::conditional_t<ROWS == 32, W12Affine32, W12Affine64>;

template <int BITS, int ROWS>
__global__ void __launch_bounds__(W12AffineRows<ROWS>::Threads) affine_wmma12_rows(Affine a) {
    wmma12_affine_tile<W12AffineRows<ROWS>, MlxDecoder<BITS>, BF16Act, GemmOut<DotBF16>>(a);
}

// ---- the same on 16 rows a block, its waves splitting k by groups, for a routed item or a product of a few rows ----

template <int BITS, int W, int TN>
__global__ void __launch_bounds__((W12KpGeo<W, TN>::Threads)) affine_wmma12_kp(Affine a) {
    wmma12_affine_kp_tile<W12KpGeo<W, TN>, MlxDecoder<BITS>, BF16Act, GemmOut<DotBF16>>(a);
}

// ---- the same on RM x 16 rows a block, for a routed item of few rows; K-parallel passes for one of very few ----

// The item tile's few-row passes as served: BF16 dot2 into the fp32 sums, every pass of a wave's columns.
struct ItemFew {
    using Dot = DotBF16;
    using Epi = GemmOut<DotBF16>;
    static constexpr bool every_pass = true;
};

template <int BITS, int RM>
__global__ void __launch_bounds__(256) affine_wmma_item(Affine a) {
    wmma_item_tile<MlxDecoder<BITS>, BF16Act, WmmaBF16, GemmOut<WmmaBF16>, RM, ItemFew>(a);
}

// ---- the decode stream tile ----

// Up to four products sharing x, K, width and group in one launch; side s owns blocks [first[s], first[s + 1]).
constexpr int kStreamSides = 4;

struct StreamSides {
    const uint32_t* words[kStreamSides];
    const void* scale[kStreamSides];
    const void* bias[kStreamSides];
    void* out[kStreamSides];
    int n[kStreamSides];
    int first[kStreamSides + 1];
    int count;  // 0 is the plain product of the Affine
    int out_half;
    int pair_cols;  // > 0: the (gate | up) rows of a stacked product with this many columns each, out is its activation
    float limit;    // the activation's clamp when above 0
};

// Item z of the plan (or the plain product, or a group's side) at CB columns a lane, R rows; PAIR fuses the activation.
template <typename T, int BITS, int R, int CB, bool PAIR>
__global__ void __launch_bounds__(32 * kStreamWaves) affine_dot2_stream(Affine a, StreamSides sides, int lpc_log2,
                                                                       int gshift) {
    using Epi = std::conditional_t<PAIR, StreamSwiglu<T>, StreamRound<T>>;
    stream_tile<MlxDecoder<BITS>, IdentityAct<T>, T, Epi, R, CB>(a, sides, lpc_log2, gshift);
}

// The plain product (or plan item) with Nemotron's relu^2 as the epilogue, into a.out16 in the activation type.
template <typename T, int BITS, int R, int CB>
__global__ void __launch_bounds__(32 * kStreamWaves) affine_dot2_stream_relu2(Affine a, StreamSides sides, int lpc_log2,
                                                                             int gshift) {
    stream_tile<MlxDecoder<BITS>, IdentityAct<T>, T, StreamRelu2<T>, R, CB>(a, sides, lpc_log2, gshift);
}

// Relu^2 products of one x in one launch: plan a (items on z) on the first `split` blocks, plain b past them at z 0.
template <typename T, int BITS, int R, int CB>
__global__ void __launch_bounds__(32 * kStreamWaves) affine_dot2_stream_relu2_pair(Affine a, Affine b, int split,
                                                                                  int lpc_log2, int gshift) {
    StreamSides sides{};
    if (static_cast<int>(blockIdx.x) < split) {
        stream_tile<MlxDecoder<BITS>, IdentityAct<T>, T, StreamRelu2<T>, R, CB>(a, sides, lpc_log2, gshift);
        return;
    }
    if (blockIdx.z != 0) return;
    sides.count = 1;
    sides.first[0] = split;
    sides.first[1] = gridDim.x;
    sides.words[0] = b.words;
    sides.scale[0] = b.scale.p;
    sides.bias[0] = b.bias.p;
    sides.out[0] = b.out16;
    sides.n[0] = b.n;
    sides.out_half = 1;
    stream_tile<MlxDecoder<BITS>, IdentityAct<T>, T, StreamRelu2<T>, R, CB>(b, sides, lpc_log2, gshift);
}


// Fused Flash Next hc.down + hc_gates via stream_tile (0-ULP bit-exact, zero z DRAM, kills 80 launches/step).
template <typename T, int BITS, int R, int CB>
__device__ inline void hc_down_gates_body(Affine a, int low, float inv_streams, int lpc_log2, int gshift) {
    StreamSides sides{};
    sides.pair_cols = low;
    sides.limit = inv_streams;
    stream_tile<MlxDecoder<BITS>, IdentityAct<T>, T, StreamHcGates<T>, R, CB>(a, sides, lpc_log2, gshift);
}

// Fused Flash Next hc.up (K=256, N=4*hidden) + hc_mix (streams=4, BF16): 0-ULP bit-exact, zero g[rows,8192] DRAM!
// Grid: stream_layout.grid(interleave, cdiv(hidden, 16), cdiv(rows, R), 1), Block: (128, 1, 1) (4 waves x 4 cols/wave).
// Stages x[R, 256] into LDS (<=4 KiB) to eliminate 128-VGPR spill at R=8 and prefetches all 4 streams' weights up front.
template <int BITS, int R>
__device__ inline void hc_up_mix_bf16_body(Affine a, const uint16_t* x_in, uint16_t* mixed, int hidden, int gshift) {
    using Dec = MlxDecoder<BITS>;
    using T = DotBF16;
    using pair = typename T::pair;
    constexpr uint32_t kOne = 0x3f803f80u;

    const int nby = (a.m + R - 1) / R;
    const bool interleaved = (gridDim.y == 1) && (nby > 1);
    const int bx = interleaved ? static_cast<int>(blockIdx.x) / nby : static_cast<int>(blockIdx.x);
    const int by = interleaved ? static_cast<int>(blockIdx.x) % nby : static_cast<int>(blockIdx.y);
    const int row0 = by * R;
    if (row0 >= a.m) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int j = lane & 7;       // chunk 0..7 of K=256 (32 elems each)
    const int cw = lane >> 3;     // col 0..3 within wave
    const int d = bx * 16 + wave * 4 + cw;
    const int d_clamped = d < hidden ? d : hidden - 1;

    // Cooperatively load x[row0..row0+R-1, 256] (8 chunks x 16 uint32 pairs/row) into LDS once for all 4 waves!
    __shared__ uint32_t s_act[R][8][16];
    const uint16_t* act_base = static_cast<const uint16_t*>(a.x);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < a.m) ? (row0 + r) : 0;
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(act_base + static_cast<long long>(rr) * 256);
        s_act[r][tid >> 4][tid & 15] = src32[tid];
    }
    __syncthreads();

    float sx[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) s = T::dot(__builtin_bit_cast(pair, s_act[r][j][i]), __builtin_bit_cast(pair, kOne), s);
        sx[r] = s;
    }

    const long long words_row = Dec::template row_words<long long>(a);
    const long long groups = a.k / a.group;
    const typename Dec::StreamTerms terms(a);
    const bool wide_ok = Dec::wide_aligned(a);

    float total[R];
#pragma unroll
    for (int r = 0; r < R; ++r) total[r] = 0.f;

    // Stream 1 hyper-connection stream at a time to keep VGPR count low (avoid spilling 4x8=32 VGPRs on 8-bit hc.up).
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        uint32_t ws[Dec::kWords];
        const long long col = static_cast<long long>(s) * hidden + d_clamped;
        const uint32_t* wp = Dec::words(a) + col * words_row + static_cast<long long>(j) * Dec::kWords;
        if (wide_ok) Dec::template load<true>(wp, ws);
        else Dec::template load<false>(wp, ws);
        const long long at = col * groups + (j >> gshift);
        const float scs = terms.widen(terms.scale_raw(at));
        const float bis = terms.widen(terms.bias_raw(at));
        pair qp[16];
        stream_codes<Dec, T>(ws, qp, std::make_integer_sequence<int, 16>{});
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= a.m) break;
            pair xp[16];
            stream_x_pairs<Dec, T>(s_act[r][j], xp, std::make_integer_sequence<int, 16>{});
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) dot = T::dot(xp[i], qp[i], dot);
            float gval = Dec::fold_bias(Dec::fold_scale(0.f, dot, scs), sx[r], bis);
            gval += __shfl_xor(gval, 4, 32);
            gval += __shfl_xor(gval, 2, 32);
            gval += __shfl_xor(gval, 1, 32);
            if (j == 0 && d < hidden) {
                const float g_bf = StreamHcGates<T>::widen_e(narrow<T>(gval));
                const float gate = StreamHcGates<T>::widen_e(narrow<T>(1.f / (1.f + expf(-g_bf))));
                const uint16_t xb = x_in[(static_cast<long long>(row0 + r) * 4 + s) * hidden + d];
                const float xv = __uint_as_float(static_cast<uint32_t>(xb) << 16);
                total[r] += StreamHcGates<T>::widen_e(narrow<T>(gate * xv));
            }
        }
    }
    if (j == 0 && d < hidden) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= a.m) break;
            const auto out_e = narrow<T>(total[r] * 0.25f);
            mixed[static_cast<long long>(row0 + r) * hidden + d] = __builtin_bit_cast(uint16_t, out_e);
        }
    }
}

}  // namespace rocm
}  // namespace tf
