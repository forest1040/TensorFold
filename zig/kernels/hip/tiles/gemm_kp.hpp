#pragma once

// Few-row prefill GEMM, a lane a column's group: outputs match affine_gemm_block bit for bit (same chains, fold order).

#include "common/dot2.hpp"
#include "tiles/gemm.hpp"
#include "tiles/plan.hpp"

namespace tf {
namespace rocm {

// The lanes a column takes, a group each: 32, or 16 or 8 when it has few groups (a wave then takes more columns).
__host__ __device__ inline int kp_lanes(int groups) { return groups > 16 ? 32 : groups > 8 ? 16 : 8; }

// A lane's row of each of a wave's LDS tables, what `lds(lane)` names: R * CB dots, R sums of x, CB scales, CB biases.
struct KpRows {
    float* part;
    float* spart;
    float* scl;
    float* bil;
};

// A wave's passes over its columns from `colw`, CB a lane and R rows a pass: rows from `first`, every `step` when LOOP.
template <class Dec, class Act, class T, class Epi, int CB, int R, bool LOOP, class Lds>
__device__ __forceinline__ void gemm_kp_wave(typename Dec::Args& a, int colw, int first, int step, Lds lds) {
    constexpr int NO = R * CB;  // outputs of a lane set
    constexpr int OPL = (4 * NO + 31) / 32;  // outputs a lane folds, at most
    const int groups = a.k / a.group;
    const int gp = kp_lanes(groups);  // the lanes of a set; a wave has 32 / gp sets
    const int sets = 32 / gp;
    const int lane = threadIdx.x & 31;
    const int per = a.group / 32;
    const int rounds = (groups + gp - 1) / gp;
    const int gi = lane & (gp - 1);
    const int col0 = colw + (lane / gp) * CB;  // this lane's columns
    const long long words_row = Dec::template row_words<long long>(a);
    // Compute column weight/table offsets inline to avoid pinning 2*CB 64-bit VGPR arrays across the K-loop.
    auto col_of = [&](int c) { return col0 + c < a.n ? col0 + c : a.n - 1; };
    constexpr bool kPrefetch = (R * CB < 16) && (CB * Dec::kWords < 32);

    auto pass = [&](int row0) {
        const typename Act::elem* xr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) xr[r] = Act::row(a, row0 + r < a.m ? row0 + r : 0);
        float acc[OPL];
#pragma unroll
        for (int t = 0; t < OPL; ++t) acc[t] = 0.f;

        // Stage s of group g's code words for every column (groups past the last repeat it).
        uint32_t w[CB][Dec::kWords];
        auto fetch = [&](uint32_t (&dst)[CB][Dec::kWords], int g, int s) {
            const int gl = g < groups ? g : groups - 1;
            const long long off = (static_cast<long long>(gl) * per + s) * Dec::kWords;
#pragma unroll
            for (int c = 0; c < CB; ++c) {
                Dec::template load<true>(Dec::words(a) + static_cast<long long>(col_of(c)) * words_row + off, dst[c]);
            }
        };
        if constexpr (kPrefetch) fetch(w, gi, 0);
        for (int round = 0; round < rounds; ++round) {
            const int g = round * gp + gi;
            const int gl = g < groups ? g : groups - 1;
            float d[R][CB];
            float sx[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                sx[r] = 0.f;
#pragma unroll
                for (int c = 0; c < CB; ++c) d[r][c] = 0.f;
            }
            for (int s = 0; s < per; ++s) {
                uint32_t wn[kPrefetch ? CB : 1][kPrefetch ? Dec::kWords : 1];
                if constexpr (kPrefetch) {
                    // the next stage's loads (the next round's first) go out before this stage's dots
                    if (s + 1 < per) fetch(wn, g, s + 1);
                    else if (round + 1 < rounds) fetch(wn, g + gp, 0);
                } else {
                    fetch(w, g, s);
                }
                const long long x_stage = static_cast<long long>(gl) * a.group + s * 32;
                // Sub-chunk 4 pairs at a time (v = 0..3) in exact i = 0..15 order to eliminate wd[CB][16] VGPR spills.
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if constexpr (R == 1) {
                        const u32x4 u = reinterpret_cast<const u32x4*>(xr[0] + x_stage)[v];
                        const uint32_t xn[4] = {u.x, u.y, u.z, u.w};
                        float run = sx[0];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const typename T::pair xp = __builtin_bit_cast(typename T::pair, xn[i]);
                            run += T::lo(xp);
                            run += T::hi(xp);
                        }
                        sx[0] = run;
#pragma unroll
                        for (int c = 0; c < CB; ++c) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const typename T::pair xp = __builtin_bit_cast(typename T::pair, xn[i]);
                                d[0][c] = T::dot(xp, Dec::template pair<T>(w[c], 8 * v + 2 * i), d[0][c]);
                            }
                        }
                    } else {
                        typename T::pair wd_sub[CB][4];
#pragma unroll
                        for (int c = 0; c < CB; ++c) {
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                wd_sub[c][u] = Dec::template pair<T>(w[c], 8 * v + 2 * u);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const u32x4 u = reinterpret_cast<const u32x4*>(xr[r] + x_stage)[v];
                            const uint32_t xn[4] = {u.x, u.y, u.z, u.w};
                            float run = sx[r];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const typename T::pair xp = __builtin_bit_cast(typename T::pair, xn[i]);
                                run += T::lo(xp);
                                run += T::hi(xp);
                            }
                            sx[r] = run;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const typename T::pair xp = __builtin_bit_cast(typename T::pair, xn[i]);
#pragma unroll
                                for (int c = 0; c < CB; ++c) d[r][c] = T::dot(xp, wd_sub[c][i], d[r][c]);
                            }
                            if constexpr (R * CB >= 16) __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                if constexpr (kPrefetch) {
#pragma unroll
                    for (int c = 0; c < CB; ++c) {
#pragma unroll
                        for (int i = 0; i < Dec::kWords; ++i) w[c][i] = wn[c][i];
                    }
                }
            }
            // this group's results and scale/bias terms to LDS, then fold the round's groups in order
            typename Dec::Term term[CB];
#pragma unroll
            for (int c = 0; c < CB; ++c) {
                term[c] = Dec::term(a, static_cast<long long>(col_of(c)) * groups + gl);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                lds(lane).spart[r] = sx[r];
#pragma unroll
                for (int c = 0; c < CB; ++c) lds(lane).part[r * CB + c] = d[r][c];
            }
#pragma unroll
            for (int c = 0; c < CB; ++c) {
                lds(lane).scl[c] = Dec::scale_value(a, term[c]);
                lds(lane).bil[c] = Dec::bias_value(a, term[c]);
            }
            __syncwarp();
            const int count = groups - round * gp < gp ? groups - round * gp : gp;
#pragma unroll
            for (int t = 0; t < OPL; ++t) {
                const int os = lane + 32 * t;
                if (os >= NO * sets) continue;
                const int base = (os / NO) * gp;  // the first lane of the output's set
                const int o = os % NO;
                const int r = o / CB;
                const int c = o % CB;
                float v = acc[t];
                for (int gg = 0; gg < count; ++gg) {
                    v = Dec::fold_scale(v, lds(base + gg).part[o], lds(base + gg).scl[c]);
                    v = Dec::fold_bias(v, lds(base + gg).spart[r], lds(base + gg).bil[c]);
                }
                acc[t] = v;
            }
            __syncwarp();
        }
#pragma unroll
        for (int t = 0; t < OPL; ++t) {
            const int os = lane + 32 * t;
            if (os >= NO * sets) continue;
            const int o = os % NO;
            const int row = row0 + o / CB;
            const int col = colw + (os / NO) * CB + o % CB;
            if (row < a.m && col < a.n) Epi::store(a, row, col, acc[t]);
        }
    };
    if constexpr (LOOP) {
        for (int row0 = first; row0 < a.m; row0 += step) pass(row0);
    } else {
        pass(first);
    }
}

// CB columns a lane, R rows a pass, WAVES waves a block; passes span <= RB adjacent row blocks to share weights.
template <class Dec, class Act, class T, class Epi, int CB, int R, int WAVES, int RB, bool LOOP>
__device__ __forceinline__ void gemm_kp_tile(typename Dec::Args& a) {
    const int blocks = (a.m + R - 1) / R < RB ? (a.m + R - 1) / R : RB;  // of the launch: a routed item has its own rows
    if (!Dec::take_item(a, blockIdx.z)) return;
    const int sets = 32 / kp_lanes(a.k / a.group);
    const int colw = ((blockIdx.x / blocks) * WAVES + (threadIdx.x >> 5)) * CB * sets;
    if (colw >= a.n) return;
    __shared__ float part[WAVES][32][R * CB + 1];
    __shared__ float spart[WAVES][32][R + 1];
    __shared__ float scl[WAVES][32][CB + 1];
    __shared__ float bil[WAVES][32][CB + 1];
    const int wave = threadIdx.x >> 5;
    const auto lds = [wave](int lane) { return KpRows{part[wave][lane], spart[wave][lane], scl[wave][lane], bil[wave][lane]}; };
    gemm_kp_wave<Dec, Act, T, Epi, CB, R, LOOP>(a, colw, (blockIdx.x % blocks) * R, blocks * R, lds);
}

}  // namespace rocm
}  // namespace tf
