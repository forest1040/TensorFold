// Ergo-SiOQ v0.7 Metal Compute Kernels:
//   1. Routed up_proj : TFP6 v6 Zero-LUT Pure-ALU Native-INT8 Trellis (2.5..4.0 bpw, any 3..12)
//      - M=1: Pre-FWHT FP32 X_ROT + Split-K=4 zero-barrier partial + reduce+FWHT+sv+ReLU^2
//      - M=2..31: Bucketed batched (tile_bm=16) with quarter-K SK=4 bit-exact parity!
//   2. Routed down_proj: SIOQ7DN1 Output-FWHT-128 Neuron-Major Sparse Q4_aff_g128 / Q3_aff_g128
//      - M=1..16: 512-thread exact ReLU^2 non-zero compaction (~88.3% exact zeros skipped!)
//                 + SK=4 coalesced Q4/Q3 sparse dot + single Output-FWHT-128 -> FP32 Y_OUT
//                 (100% 0-ULP bit-identical between M=1 and M=9!)
#include <metal_stdlib>
using namespace metal;

#define SIOQ7_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint SIOQ7_SEED = 0x9E375A5Au;
constant constexpr uint SIOQ7_MASK = 0x0003FFFFu;
constant constexpr uint SIOQ7_FLAG_HAS_SU = 1u << 0;
constant constexpr uint SIOQ7_FLAG_HAS_SV = 1u << 1;
constant constexpr uint SIOQ7_NO_VEC = 0xFFFFFFFFu;
constant constexpr uint SIOQ7_MOE_TILE_BM = 16u;
constant constexpr uint SIOQ7_MAX_EXPERTS = 512u;

constant uint SIOQ7_A_MUL[13] = { 0u, 0u, 0u, 1u, 1u, 1u, 1u, 1u, 2u, 3u, 3u, 3u, 3u };
constant uint SIOQ7_B2_MUL[13] = { 0u, 0u, 0u, 0u, 0u, 12u, 10u, 6u, 10u, 10u, 10u, 4u, 4u };
constant uint SIOQ7_BIAS_SWAR[13] = {
    0u, 0u, 0u,
    0x62626262u, 0x62626262u, 0x5C5C5C5Cu, 0x5D5D5D5Du,
    0x59595959u, 0x35353535u, 0x03030303u, 0x03030303u,
    0x08080808u, 0x08080808u
};
constant uint SIOQ7_UNIT_U32[13] = {
    0u, 0u, 0u,
    0x3DD1EB85u, 0x3DE56042u, 0x3DC7AE14u, 0x3DD91687u,
    0x3DCCCCCDu, 0x3D54FDF4u, 0x3CFDF3B6u, 0x3CFDF3B6u,
    0x3D1374BCu, 0x3D16BB99u
};

inline float sioq7_unit_f32(uint r2) {
    return as_type<float>(SIOQ7_UNIT_U32[r2]);
}

struct Sioq7UpDesc {
    ulong word_off;
    uint  sc_off;
    uint  su_off;
    uint  sv_off;
    uint  rate_x2;
    uint  flags;
    uint  pad0;
};

struct Sioq7DownDesc {
    uint  bits;
    uint  flags;
    ulong codes_off;
    ulong sb_off;
    ulong codes_len;
};

struct Sioq7MoeParams {
    uint rows;
    uint n;
    uint k;
    uint orig_n;
    uint orig_k;
    uint top_k;
    uint num_experts;
    uint mode_flags; // up batched: 1 = quarter-K SK=4 parity mode
};

struct Sioq7MoeTile {
    uint expert;
    uint off;
    uint nb;
    uint pad0;
};

inline uint sioq7_ror18_7(uint x) {
    return insert_bits(x >> 7u, x, 11u, 7u);
}

inline void sioq7_fwht128_simd4(thread float4& v, ushort lane) {
    SIOQ7_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

inline float sioq7_fma8_exact(char4 w0, char4 w1, float4 x0, float4 x1, float acc) {
    acc = fma(float(w0.x), x0.x, acc);
    acc = fma(float(w0.y), x0.y, acc);
    acc = fma(float(w0.z), x0.z, acc);
    acc = fma(float(w0.w), x0.w, acc);
    acc = fma(float(w1.x), x1.x, acc);
    acc = fma(float(w1.y), x1.y, acc);
    acc = fma(float(w1.z), x1.z, acc);
    acc = fma(float(w1.w), x1.w, acc);
    return acc;
}

template <uint FIXED_RATE>
inline void sioq7_tfp6_decode_lane8(const device uint* w, uint r2_dyn, ushort lane, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    if (FIXED_RATE >= 3u) {
        constexpr uint KS_C    = ((FIXED_RATE & 1u) != 0u) ? 6u : 8u;
        constexpr uint F_BITS  = (FIXED_RATE - 3u) >> 1;
        constexpr uint W_C     = (64u * KS_C) / 32u;
        constexpr uint B0_BASE = 32u - 18u + KS_C;
        constexpr uint WIN_SH  = 64u - (18u + KS_C);
        constexpr uint A_MUL   = (FIXED_RATE == 8u) ? 2u : ((FIXED_RATE >= 9u) ? 3u : 1u);
        constexpr uint B2_MUL  = (FIXED_RATE == 5u) ? 12u
                               : (FIXED_RATE == 7u) ? 6u
                               : (FIXED_RATE >= 11u) ? 4u
                               : (FIXED_RATE >= 6u) ? 10u : 0u;
        constexpr uint BIAS_SWAR = (FIXED_RATE <= 4u) ? 0x62626262u
                                 : (FIXED_RATE == 5u) ? 0x5C5C5C5Cu
                                 : (FIXED_RATE == 6u) ? 0x5D5D5D5Du
                                 : (FIXED_RATE == 7u) ? 0x59595959u
                                 : (FIXED_RATE == 8u) ? 0x35353535u
                                 : (FIXED_RATE <= 10u) ? 0x03030303u : 0x08080808u;

        uint b0   = B0_BASE + (2u * KS_C) * uint(lane);
        uint widx = b0 >> 5;
        uint off  = b0 & 31u;
        uint t0w  = (widx == 0u) ? SIOQ7_SEED : w[widx - 1u];
        uint t1w  = w[min(widx, W_C - 1u)];
        uint win  = uint((((ulong(t0w) << 32) | ulong(t1w)) << off) >> WIN_SH);
        uint x0   = (win >> KS_C) & SIOQ7_MASK;
        uint x1   = win & SIOQ7_MASK;

        bool odd = ((uint(lane) & 1u) != 0u);
        uint m0_0 = odd ? 0x3C6EF373u : 0x6A09E667u;
        uint m1_0 = odd ? 0x1F83D9ABu : 0x510E527Fu;
        uint m0_1 = odd ? 0xA54FF53Bu : 0xBB67AE85u;
        uint m1_1 = odd ? 0x5BE0CD19u : 0x9B05688Du;
        uint A0 = x0 * m0_0, B0 = sioq7_ror18_7(x0) * m1_0;
        uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
        uint A1 = x1 * m0_1, B1 = sioq7_ror18_7(x1) * m1_1;
        uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);

        uint u0 = (A_MUL == 1u) ? s0 : ((A_MUL == 2u) ? (s0 << 1) : (s0 * A_MUL));
        uint u1 = (A_MUL == 1u) ? s1 : ((A_MUL == 2u) ? (s1 << 1) : (s1 * A_MUL));
        if (F_BITS == 1u) {
            uint fw = w[W_C + (uint(lane) >> 2)] >> ((uint(lane) & 3u) * 2u);
            u0 += (fw & 0x01010101u) * B2_MUL;
            u1 += ((fw >> 1) & 0x01010101u) * B2_MUL;
        } else if (F_BITS == 2u) {
            uint fw = w[W_C + (uint(lane) >> 1)] >> ((uint(lane) & 1u) * 4u);
            u0 += (fw & 0x03030303u) * B2_MUL;
            u1 += ((fw >> 2) & 0x03030303u) * B2_MUL;
        } else if (F_BITS == 3u) {
            uint wi = uint(lane) >> 2, sh = (uint(lane) & 3u) * 2u;
            uint p0 = w[W_C + wi] >> sh, p1 = w[W_C + wi + 8u] >> sh, p2 = w[W_C + wi + 16u] >> sh;
            uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
            uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
            u0 += f0 * B2_MUL;
            u1 += f1 * B2_MUL;
        } else if (F_BITS == 4u) {
            uint fw = w[W_C + uint(lane)];
            u0 += (fw & 0x0F0F0F0Fu) * B2_MUL;
            u1 += ((fw >> 4) & 0x0F0F0F0Fu) * B2_MUL;
        }
        w0 = as_type<char4>((u0 + BIAS_SWAR) ^ 0x80808080u);
        w1 = as_type<char4>((u1 + BIAS_SWAR) ^ 0x80808080u);
    } else {
        uint kS   = ((r2_dyn & 1u) != 0u) ? 6u : 8u;
        uint W_c  = ((r2_dyn & 1u) != 0u) ? 12u : 16u;
        uint fb   = (r2_dyn - 3u) >> 1;
        uint b0   = (32u - 18u + kS) + (2u * kS) * uint(lane);
        uint widx = b0 >> 5;
        uint off  = b0 & 31u;
        uint t0w  = (widx == 0u) ? SIOQ7_SEED : w[widx - 1u];
        uint t1w  = w[min(widx, W_c - 1u)];
        uint win  = uint((((ulong(t0w) << 32) | ulong(t1w)) << off) >> (64u - 18u - kS));
        uint x0   = (win >> kS) & SIOQ7_MASK;
        uint x1   = win & SIOQ7_MASK;

        bool odd = ((uint(lane) & 1u) != 0u);
        uint m0_0 = odd ? 0x3C6EF373u : 0x6A09E667u;
        uint m1_0 = odd ? 0x1F83D9ABu : 0x510E527Fu;
        uint m0_1 = odd ? 0xA54FF53Bu : 0xBB67AE85u;
        uint m1_1 = odd ? 0x5BE0CD19u : 0x9B05688Du;
        uint A0 = x0 * m0_0, B0 = sioq7_ror18_7(x0) * m1_0;
        uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
        uint A1 = x1 * m0_1, B1 = sioq7_ror18_7(x1) * m1_1;
        uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);

        uint a_mul = SIOQ7_A_MUL[r2_dyn];
        uint b2    = SIOQ7_B2_MUL[r2_dyn];
        uint u0 = s0 * a_mul;
        uint u1 = s1 * a_mul;
        if (fb == 1u) {
            uint fw = w[W_c + (uint(lane) >> 2)] >> ((uint(lane) & 3u) * 2u);
            u0 += (fw & 0x01010101u) * b2;
            u1 += ((fw >> 1) & 0x01010101u) * b2;
        } else if (fb == 2u) {
            uint fw = w[W_c + (uint(lane) >> 1)] >> ((uint(lane) & 1u) * 4u);
            u0 += (fw & 0x03030303u) * b2;
            u1 += ((fw >> 2) & 0x03030303u) * b2;
        } else if (fb == 3u) {
            uint wi = uint(lane) >> 2, sh = (uint(lane) & 3u) * 2u;
            uint p0 = w[W_c + wi] >> sh, p1 = w[W_c + wi + 8u] >> sh, p2 = w[W_c + wi + 16u] >> sh;
            uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
            uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
            u0 += f0 * b2;
            u1 += f1 * b2;
        } else if (fb == 4u) {
            uint fw = w[W_c + uint(lane)];
            u0 += (fw & 0x0F0F0F0Fu) * b2;
            u1 += ((fw >> 4) & 0x0F0F0F0Fu) * b2;
        }
        uint bias = SIOQ7_BIAS_SWAR[r2_dyn];
        w0 = as_type<char4>((u0 + bias) ^ 0x80808080u);
        w1 = as_type<char4>((u1 + bias) ^ 0x80808080u);
    }
}

// ============================================================================
// 0. Parallel Token-to-Expert Bucketing (Grid: (1,1,1) of 256 threads)
// ============================================================================
kernel void sioq7_moe_bucket_tokens(
    const device uint* INDICES       [[buffer(0)]],
    device Sioq7MoeTile* TILES       [[buffer(1)]],
    device uint* BUCKET_SLOTS        [[buffer(2)]],
    constant Sioq7MoeParams& P       [[buffer(3)]],
    ushort tid                       [[thread_index_in_threadgroup]]
) {
    uint total = P.rows * P.top_k;
    uint n_exp = min(P.num_experts, SIOQ7_MAX_EXPERTS);
    uint tile_bm = (P.mode_flags > 1u) ? P.mode_flags : SIOQ7_MOE_TILE_BM;
    uint max_tiles = (total + tile_bm - 1u) / tile_bm + n_exp;

    threadgroup atomic_uint tg_cnt[SIOQ7_MAX_EXPERTS];
    threadgroup uint tg_off[SIOQ7_MAX_EXPERTS];
    threadgroup uint tg_tile_off[SIOQ7_MAX_EXPERTS];
    threadgroup atomic_uint tg_cur[SIOQ7_MAX_EXPERTS];

    for (uint e = uint(tid); e < n_exp; e += 256u) {
        atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < total; s += 256u) {
        uint e = INDICES[s];
        if (e < n_exp) {
            atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint tg_total_tiles;
    if (tid == 0u) {
        uint off = 0u;
        uint toff = 0u;
        for (uint e = 0u; e < n_exp; ++e) {
            uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
            tg_off[e] = off;
            tg_tile_off[e] = toff;
            atomic_store_explicit(&tg_cur[e], off, memory_order_relaxed);
            off += c;
            toff += (c + tile_bm - 1u) / tile_bm;
        }
        tg_total_tiles = toff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = uint(tid); s < total; s += 256u) {
        uint e = INDICES[s];
        if (e < n_exp) {
            uint pos = atomic_fetch_add_explicit(&tg_cur[e], 1u, memory_order_relaxed);
            BUCKET_SLOTS[pos] = s;
        }
    }

    for (uint e = uint(tid); e < n_exp; e += 256u) {
        uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
        uint base = tg_off[e];
        uint tb = tg_tile_off[e];
        uint n_t = (c + tile_bm - 1u) / tile_bm;
        for (uint ti = 0u; ti < n_t; ++ti) {
            uint sub = ti * tile_bm;
            uint nb = min(tile_bm, c - sub);
            TILES[tb + ti] = { e, base + sub, nb, 0u };
        }
    }

    uint total_tiles = tg_total_tiles;
    for (uint ti = total_tiles + uint(tid); ti < max_tiles; ti += 256u) {
        TILES[ti] = { 0u, 0u, 0u, 0u };
    }
}

// ============================================================================
// 1. M=1 Pre-FWHT FP32 X_ROT for TFP6 up_proj
//    Grid: (k / 128, top_k, 1) of 32 threads.
// ============================================================================
kernel void sioq7_tfp6_fwht_x_f32(
    const device half* SU_SV         [[buffer(0)]],
    const device Sioq7UpDesc* DESCS  [[buffer(1)]],
    const device bfloat* X_IN        [[buffer(2)]],
    const device uint* INDICES       [[buffer(3)]],
    device float* X_ROT              [[buffer(4)]],
    constant Sioq7MoeParams& P       [[buffer(5)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x;
    uint slot = gid.y;
    uint c0 = bc * 128u;
    uint total_slots = P.rows * P.top_k;
    if (c0 >= P.k || slot >= total_slots) return;

    Sioq7UpDesc desc = DESCS[INDICES[slot]];
    bool has_su = ((desc.flags & SIOQ7_FLAG_HAS_SU) != 0u) && (desc.su_off != SIOQ7_NO_VEC);
    uint src_row = slot / P.top_k;
    const device bfloat* xr = X_IN + ulong(src_row) * P.orig_k;

    uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
    float4 vx = float4(
        (i0 < P.orig_k) ? float(xr[i0]) : 0.0f,
        (i1 < P.orig_k) ? float(xr[i1]) : 0.0f,
        (i2 < P.orig_k) ? float(xr[i2]) : 0.0f,
        (i3 < P.orig_k) ? float(xr[i3]) : 0.0f
    );
    if (has_su) {
        const device half* sp = SU_SV + desc.su_off + c0;
        vx *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    sioq7_fwht128_simd4(vx, lane);
    device float* dst = X_ROT + ulong(slot) * P.k + c0;
    dst[lane]       = vx.x;
    dst[lane + 32u] = vx.y;
    dst[lane + 64u] = vx.z;
    dst[lane + 96u] = vx.w;
}

kernel void sioq7_tfp6_fwht_x_f16(
    const device half* SU_SV         [[buffer(0)]],
    const device Sioq7UpDesc* DESCS  [[buffer(1)]],
    const device bfloat* X_IN        [[buffer(2)]],
    const device uint* INDICES       [[buffer(3)]],
    device half* X_ROT               [[buffer(4)]],
    constant Sioq7MoeParams& P       [[buffer(5)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x;
    uint slot = gid.y;
    uint c0 = bc * 128u;
    uint total_slots = P.rows * P.top_k;
    if (c0 >= P.k || slot >= total_slots) return;

    Sioq7UpDesc desc = DESCS[INDICES[slot]];
    bool has_su = ((desc.flags & SIOQ7_FLAG_HAS_SU) != 0u) && (desc.su_off != SIOQ7_NO_VEC);
    uint src_row = slot / P.top_k;
    const device bfloat* xr = X_IN + ulong(src_row) * P.orig_k;

    uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
    float4 vx = float4(
        (i0 < P.orig_k) ? float(xr[i0]) : 0.0f,
        (i1 < P.orig_k) ? float(xr[i1]) : 0.0f,
        (i2 < P.orig_k) ? float(xr[i2]) : 0.0f,
        (i3 < P.orig_k) ? float(xr[i3]) : 0.0f
    );
    if (has_su) {
        const device half* sp = SU_SV + desc.su_off + c0;
        vx *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    sioq7_fwht128_simd4(vx, lane);
    device half* dst = X_ROT + ulong(slot) * P.k + c0;
    dst[lane]       = half(vx.x);
    dst[lane + 32u] = half(vx.y);
    dst[lane + 64u] = half(vx.z);
    dst[lane + 96u] = half(vx.w);
}

// ============================================================================
// 2. M=1 Split-K=4 TFP6 Pure-ALU up_proj Partial (ZERO LUT, ZERO K-barrier!)
//    Grid: (n / 128, top_k, 4) of 256 threads (8 simdgroups).
// ============================================================================
template <uint FIXED_RATE>
inline float sioq7_tfp6_sk4_inner(
    const device uint* W_rb,
    const device half* sc_row,
    const device float* x_slot,
    uint r2_dyn,
    uint bc_start,
    uint bc_end,
    ushort sg,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;
    float acc = 0.0f;
    const device uint* W_sg = W_rb + ulong(sg) * ulong(tw);

    for (uint bc = bc_start; bc < bc_end; ++bc) {
        const device float* xb = x_slot + bc * 128u + col8;
        const device uint* bw = W_sg + ulong(bc) * blk_stride;
        float4 bacc4 = float4(0.0f);
        if (FIXED_RATE >= 3u) {
            SIOQ7_UNROLL
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + (8u * tc8) * tw, r2_dyn, lane, w0, w1);
                const device float4* xp4 = reinterpret_cast<const device float4*>(xb + tc8 * 16u);
                bacc4 = fma(float4(w0), xp4[0], bacc4);
                bacc4 = fma(float4(w1), xp4[1], bacc4);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + (8u * tc8) * tw, r2_dyn, lane, w0, w1);
                const device float4* xp4 = reinterpret_cast<const device float4*>(xb + tc8 * 16u);
                bacc4 = fma(float4(w0), xp4[0], bacc4);
                bacc4 = fma(float4(w1), xp4[1], bacc4);
            }
        }
        float bacc = (bacc4.x + bacc4.y) + (bacc4.z + bacc4.w);
        float s = bacc + simd_shuffle_xor(bacc, 1);
        acc = fma(s, float(sc_row[bc]) * unit, acc);
    }
    return acc;
}

kernel void sioq7_tfp6_moe_up_sk4_partial_f32(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device float* X_ROT        [[buffer(3)]],
    const device uint* INDICES       [[buffer(4)]],
    device float* PARTIAL            [[buffer(5)]],
    constant Sioq7MoeParams& P       [[buffer(6)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint rb_half = gid.x;
    uint rb = rb_half >> 1;
    uint sg_id = ((rb_half & 1u) << 2) + uint(sg);
    uint slot = gid.y;
    uint sk = gid.z;
    uint r0 = rb * 128u;
    uint total_slots = P.rows * P.top_k;
    uint n_sk = (P.mode_flags == 32u) ? 32u : ((P.mode_flags == 16u) ? 16u : ((P.mode_flags == 8u) ? 8u : 4u));
    if (r0 >= P.n || slot >= total_slots || sk >= n_sk) return;

    Sioq7UpDesc desc = DESCS[INDICES[slot]];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = (n_sk == 32u) ? (n_bc >> 5) : ((n_sk == 16u) ? (n_bc >> 4) : ((n_sk == 8u) ? (n_bc >> 3) : (n_bc >> 2)));
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device float* x_slot = X_ROT + ulong(slot) * P.k;

    float acc = 0.0f;
    switch (r2) {
        case 5u: acc = sioq7_tfp6_sk4_inner<5u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 6u: acc = sioq7_tfp6_sk4_inner<6u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 7u: acc = sioq7_tfp6_sk4_inner<7u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 8u: acc = sioq7_tfp6_sk4_inner<8u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        default: acc = sioq7_tfp6_sk4_inner<0u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
    }

    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + sg_id * 16u + row_in_tile;
        PARTIAL[(ulong(sk) * total_slots + slot) * P.n + out_r] = acc;
    }
}

// ============================================================================
// 2b. Zero-TGEM Split-K=4 Batched TFP6 up_proj Partials (M=2..16!)
//     128-thread (4 simdgroup) granularity for 2x finer M5 core scheduling,
//     AND split into TWO ultra-lean kernels dispatched without a barrier:
//       - sioq7_tfp6_moe_up_sk4_t1_f32: ONLY tl.nb == 1 (~85% of tiles, min registers!)
//       - sioq7_tfp6_moe_up_sk4_tm_f32: ONLY tl.nb == 2..4 (up to 4x expert sharing!)
//     Plus legacy sioq7_tfp6_moe_up_sk4_batched_partial_f32 kept for unit-test parity.
// ============================================================================
template <uint FIXED_RATE>
inline float sioq7_tfp6_sk4_nb1_inner(
    const device uint* W_rb,
    const device half* sc_row,
    const device float* x_s0,
    uint r2_dyn,
    uint bc_start,
    uint bc_end,
    ushort sg_id,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;
    float a0 = 0.0f;
    const device uint* W_sg = W_rb + ulong(sg_id) * ulong(tw);

    for (uint bc = bc_start; bc < bc_end; ++bc) {
        const device float* xb = x_s0 + bc * 128u + col8;
        const device uint* bw = W_sg + ulong(bc) * blk_stride;
        float4 b0v = float4(0.0f);
        if (FIXED_RATE >= 3u) {
            SIOQ7_UNROLL
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + (8u * tc8) * tw, r2_dyn, lane, w0, w1);
                const device float4* xp4 = reinterpret_cast<const device float4*>(xb + tc8 * 16u);
                b0v = fma(float4(w0), xp4[0], b0v);
                b0v = fma(float4(w1), xp4[1], b0v);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + (8u * tc8) * tw, r2_dyn, lane, w0, w1);
                const device float4* xp4 = reinterpret_cast<const device float4*>(xb + tc8 * 16u);
                b0v = fma(float4(w0), xp4[0], b0v);
                b0v = fma(float4(w1), xp4[1], b0v);
            }
        }
        float b0 = (b0v.x + b0v.y) + (b0v.z + b0v.w);
        a0 = fma(b0 + simd_shuffle_xor(b0, 1), float(sc_row[bc]) * unit, a0);
    }
    return a0;
}

kernel void sioq7_tfp6_moe_up_sk4_t1_f32(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device float* X_ROT        [[buffer(3)]],
    const device Sioq7MoeTile* TILES [[buffer(4)]],
    const device uint* BUCKET_SLOTS  [[buffer(5)]],
    device float* PARTIAL            [[buffer(6)]],
    constant Sioq7MoeParams& P       [[buffer(7)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb != 1u) return;
    uint rb_half = gid.y;
    uint rb = rb_half >> 1;
    uint sg_id = ((rb_half & 1u) << 2) + uint(sg);
    uint sk = gid.z;
    uint r0 = rb * 128u;
    uint n_sk = (P.mode_flags == 32u) ? 32u : ((P.mode_flags == 16u) ? 16u : ((P.mode_flags == 8u) ? 8u : 4u));
    if (r0 >= P.n || sk >= n_sk) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = (n_sk == 32u) ? (n_bc >> 5) : ((n_sk == 16u) ? (n_bc >> 4) : ((n_sk == 8u) ? (n_bc >> 3) : (n_bc >> 2)));
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;
    uint s0 = BUCKET_SLOTS[tl.off];
    const device float* x_s0 = X_ROT + ulong(s0) * P.k;

    float a0 = 0.0f;
    switch (r2) {
        case 5u: a0 = sioq7_tfp6_sk4_nb1_inner<5u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 6u: a0 = sioq7_tfp6_sk4_nb1_inner<6u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 7u: a0 = sioq7_tfp6_sk4_nb1_inner<7u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 8u: a0 = sioq7_tfp6_sk4_nb1_inner<8u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        default: a0 = sioq7_tfp6_sk4_nb1_inner<0u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
    }

    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + sg_id * 16u + row_in_tile;
        ulong total_slots = ulong(P.rows) * P.top_k;
        PARTIAL[(ulong(sk) * total_slots + s0) * P.n + out_r] = a0;
    }
}

template <uint FIXED_RATE>
inline void sioq7_tfp6_sk4_nbm_inner(
    const device uint* W_rb,
    const device half* sc_row,
    const device float* X_ROT,
    uint k_stride,
    uint nb,
    uint s0, uint s1, uint s2, uint s3,
    uint r2_dyn,
    uint bc_start,
    uint bc_end,
    ushort sg_id,
    ushort lane,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;

    const device float* x_s0 = X_ROT + ulong(s0) * k_stride;
    const device float* x_s1 = X_ROT + ulong(s1) * k_stride;
    const device float* x_s2 = (nb >= 3u) ? (X_ROT + ulong(s2) * k_stride) : x_s0;
    const device float* x_s3 = (nb >= 4u) ? (X_ROT + ulong(s3) * k_stride) : x_s0;

    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
    for (uint bc = bc_start; bc < bc_end; ++bc) {
        uint x_base = bc * 128u + col8;
        const device uint* bw = W_rb + ulong(bc) * blk_stride;
        float4 b0v = float4(0.0f), b1v = float4(0.0f), b2v = float4(0.0f), b3v = float4(0.0f);
        #pragma clang loop unroll(disable)
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + ulong(8u * tc8 + uint(sg_id)) * ulong(tw), r2_dyn, lane, w0, w1);
            float4 fw0 = float4(w0), fw1 = float4(w1);
            uint xoff = x_base + tc8 * 16u;
            {
                const device float4* xp4 = reinterpret_cast<const device float4*>(x_s0 + xoff);
                b0v = fma(fw0, xp4[0], b0v);
                b0v = fma(fw1, xp4[1], b0v);
            }
            {
                const device float4* xp4 = reinterpret_cast<const device float4*>(x_s1 + xoff);
                b1v = fma(fw0, xp4[0], b1v);
                b1v = fma(fw1, xp4[1], b1v);
            }
            if (nb >= 3u) {
                const device float4* xp4 = reinterpret_cast<const device float4*>(x_s2 + xoff);
                b2v = fma(fw0, xp4[0], b2v);
                b2v = fma(fw1, xp4[1], b2v);
            }
            if (nb >= 4u) {
                const device float4* xp4 = reinterpret_cast<const device float4*>(x_s3 + xoff);
                b3v = fma(fw0, xp4[0], b3v);
                b3v = fma(fw1, xp4[1], b3v);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        float b0 = (b0v.x + b0v.y) + (b0v.z + b0v.w);
        float b1 = (b1v.x + b1v.y) + (b1v.z + b1v.w);
        a0 = fma(b0 + simd_shuffle_xor(b0, 1), wsc, a0);
        a1 = fma(b1 + simd_shuffle_xor(b1, 1), wsc, a1);
        if (nb >= 3u) {
            float b2 = (b2v.x + b2v.y) + (b2v.z + b2v.w);
            a2 = fma(b2 + simd_shuffle_xor(b2, 1), wsc, a2);
        }
        if (nb >= 4u) {
            float b3 = (b3v.x + b3v.y) + (b3v.z + b3v.w);
            a3 = fma(b3 + simd_shuffle_xor(b3, 1), wsc, a3);
        }
    }
}

template <uint FIXED_RATE>
inline void sioq7_tfp6_sk4_nb8_inner(
    const device uint* W_rb,
    const device half* sc_row,
    const device float* X_ROT,
    uint k_stride,
    uint nb,
    const thread uint* slots,
    uint r2_dyn,
    uint bc_start,
    uint bc_end,
    ushort sg_id,
    ushort lane,
    thread float* acc
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;

    for (uint i = 0u; i < 8u; ++i) acc[i] = 0.0f;
    for (uint bc = bc_start; bc < bc_end; ++bc) {
        uint x_base = bc * 128u + col8;
        const device uint* bw = W_rb + ulong(bc) * blk_stride;
        float4 bv[8];
        for (uint i = 0u; i < 8u; ++i) bv[i] = float4(0.0f);
        #pragma clang loop unroll(disable)
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + ulong(8u * tc8 + uint(sg_id)) * ulong(tw), r2_dyn, lane, w0, w1);
            float4 fw0 = float4(w0), fw1 = float4(w1);
            uint xoff = x_base + tc8 * 16u;
            for (uint i = 0u; i < nb; ++i) {
                const device float4* xp4 = reinterpret_cast<const device float4*>(X_ROT + ulong(slots[i]) * k_stride + xoff);
                bv[i] = fma(fw0, xp4[0], bv[i]);
                bv[i] = fma(fw1, xp4[1], bv[i]);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        for (uint i = 0u; i < nb; ++i) {
            float b = (bv[i].x + bv[i].y) + (bv[i].z + bv[i].w);
            acc[i] = fma(b + simd_shuffle_xor(b, 1), wsc, acc[i]);
        }
    }
}

kernel void sioq7_tfp6_moe_up_sk4_tm_f32(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device float* X_ROT        [[buffer(3)]],
    const device Sioq7MoeTile* TILES [[buffer(4)]],
    const device uint* BUCKET_SLOTS  [[buffer(5)]],
    device float* PARTIAL            [[buffer(6)]],
    constant Sioq7MoeParams& P       [[buffer(7)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb < 2u || tl.nb > 4u) return;
    uint rb_half = gid.y;
    uint rb = rb_half >> 1;
    uint sg_id = ((rb_half & 1u) << 2) + uint(sg);
    uint sk = gid.z;
    uint r0 = rb * 128u;
    uint n_sk = (P.mode_flags == 32u) ? 32u : ((P.mode_flags == 16u) ? 16u : ((P.mode_flags == 8u) ? 8u : 4u));
    if (r0 >= P.n || sk >= n_sk) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = (n_sk == 32u) ? (n_bc >> 5) : ((n_sk == 16u) ? (n_bc >> 4) : ((n_sk == 8u) ? (n_bc >> 3) : (n_bc >> 2)));
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;

    uint s0 = BUCKET_SLOTS[tl.off];
    uint s1 = BUCKET_SLOTS[tl.off + 1u];
    uint s2 = (tl.nb >= 3u) ? BUCKET_SLOTS[tl.off + 2u] : s0;
    uint s3 = (tl.nb >= 4u) ? BUCKET_SLOTS[tl.off + 3u] : s0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    switch (r2) {
        case 5u: sioq7_tfp6_sk4_nbm_inner<5u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 6u: sioq7_tfp6_sk4_nbm_inner<6u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 7u: sioq7_tfp6_sk4_nbm_inner<7u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 8u: sioq7_tfp6_sk4_nbm_inner<8u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        default: sioq7_tfp6_sk4_nbm_inner<0u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
    }

    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + sg_id * 16u + row_in_tile;
        ulong total_slots = ulong(P.rows) * P.top_k;
        ulong sk_base = ulong(sk) * total_slots;
        PARTIAL[(sk_base + s0) * P.n + out_r] = a0;
        PARTIAL[(sk_base + s1) * P.n + out_r] = a1;
        if (tl.nb >= 3u) PARTIAL[(sk_base + s2) * P.n + out_r] = a2;
        if (tl.nb >= 4u) PARTIAL[(sk_base + s3) * P.n + out_r] = a3;
    }
}

kernel void sioq7_tfp6_moe_up_sk4_tm8_f32(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device float* X_ROT        [[buffer(3)]],
    const device Sioq7MoeTile* TILES [[buffer(4)]],
    const device uint* BUCKET_SLOTS  [[buffer(5)]],
    device float* PARTIAL            [[buffer(6)]],
    constant Sioq7MoeParams& P       [[buffer(7)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb < 5u) return;
    uint rb_half = gid.y;
    uint rb = rb_half >> 1;
    uint sg_id = ((rb_half & 1u) << 2) + uint(sg);
    uint sk = gid.z;
    uint r0 = rb * 128u;
    uint n_sk = (P.mode_flags == 32u) ? 32u : ((P.mode_flags == 16u) ? 16u : ((P.mode_flags == 8u) ? 8u : 4u));
    if (r0 >= P.n || sk >= n_sk) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = (n_sk == 32u) ? (n_bc >> 5) : ((n_sk == 16u) ? (n_bc >> 4) : ((n_sk == 8u) ? (n_bc >> 3) : (n_bc >> 2)));
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;

    uint nb = min(tl.nb, 8u);
    uint slots[8];
    for (uint i = 0u; i < nb; ++i) slots[i] = BUCKET_SLOTS[tl.off + i];
    float acc[8];
    switch (r2) {
        case 5u: sioq7_tfp6_sk4_nb8_inner<5u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
        case 6u: sioq7_tfp6_sk4_nb8_inner<6u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
        case 7u: sioq7_tfp6_sk4_nb8_inner<7u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
        case 8u: sioq7_tfp6_sk4_nb8_inner<8u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
        default: sioq7_tfp6_sk4_nb8_inner<0u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
    }
    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + sg_id * 16u + row_in_tile;
        ulong total_slots = ulong(P.rows) * P.top_k;
        ulong sk_base = ulong(sk) * total_slots;
        for (uint i = 0u; i < nb; ++i) {
            PARTIAL[(sk_base + slots[i]) * P.n + out_r] = acc[i];
        }
    }
}

// ============================================================================
// 2c. FP16 X_ROT + 2-Accumulator half4 FMA TFP6 up_proj Partials (M=1..16)
//     Uses IDENTICAL half4 2-acc per-block dot + FP32 scale/acc across M=1,
//     t1, tm (nb=2..4), and tm8 (nb=5..8) -> 0-ULP bit-exact M=1 vs M=9 parity!
// ============================================================================
template <uint FIXED_RATE>
inline float sioq7_tfp6_sk4_inner_f16(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* x_slot,
    uint r2_dyn,
    uint bc_start,
    uint bc_end,
    ushort sg_id,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;
    float a0 = 0.0f;
    const device uint* W_sg = W_rb + ulong(sg_id) * ulong(tw);

    for (uint bc = bc_start; bc < bc_end; ++bc) {
        const device half* xb = x_slot + bc * 128u + col8;
        const device uint* bw = W_sg + ulong(bc) * blk_stride;
        half4 b0v = half4(0.0h), b1v = half4(0.0h);
        if (FIXED_RATE >= 3u) {
            SIOQ7_UNROLL
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + (8u * tc8) * tw, r2_dyn, lane, w0, w1);
                uint4 x16 = *reinterpret_cast<const device uint4*>(xb + tc8 * 16u);
                b0v = fma(half4(w0), as_type<half4>(x16.xy), b0v);
                b1v = fma(half4(w1), as_type<half4>(x16.zw), b1v);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + (8u * tc8) * tw, r2_dyn, lane, w0, w1);
                uint4 x16 = *reinterpret_cast<const device uint4*>(xb + tc8 * 16u);
                b0v = fma(half4(w0), as_type<half4>(x16.xy), b0v);
                b1v = fma(half4(w1), as_type<half4>(x16.zw), b1v);
            }
        }
        float4 bv = float4(b0v) + float4(b1v);
        float b0 = (bv.x + bv.y) + (bv.z + bv.w);
        a0 = fma(b0 + simd_shuffle_xor(b0, 1), float(sc_row[bc]) * unit, a0);
    }
    return a0;
}

template <uint FIXED_RATE>
inline void sioq7_tfp6_sk4_nbm_inner_f16(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* X_ROT,
    uint k_stride,
    uint nb,
    uint s0, uint s1, uint s2, uint s3,
    uint r2_dyn,
    uint bc_start,
    uint bc_end,
    ushort sg_id,
    ushort lane,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;

    const device half* x_s0 = X_ROT + ulong(s0) * k_stride;
    const device half* x_s1 = X_ROT + ulong(s1) * k_stride;
    const device half* x_s2 = (nb >= 3u) ? (X_ROT + ulong(s2) * k_stride) : x_s0;
    const device half* x_s3 = (nb >= 4u) ? (X_ROT + ulong(s3) * k_stride) : x_s0;
    const device uint* W_sg = W_rb + ulong(sg_id) * ulong(tw);

    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
    for (uint bc = bc_start; bc < bc_end; ++bc) {
        uint x_base = bc * 128u + col8;
        const device uint* bw = W_sg + ulong(bc) * blk_stride;
        half4 b0_0 = half4(0.0h), b0_1 = half4(0.0h);
        half4 b1_0 = half4(0.0h), b1_1 = half4(0.0h);
        half4 b2_0 = half4(0.0h), b2_1 = half4(0.0h);
        half4 b3_0 = half4(0.0h), b3_1 = half4(0.0h);
        #pragma clang loop unroll(enable)
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + (8u * tc8) * tw, r2_dyn, lane, w0, w1);
            half4 hw0 = half4(w0), hw1 = half4(w1);
            uint xoff = x_base + tc8 * 16u;
            {
                uint4 x16 = *reinterpret_cast<const device uint4*>(x_s0 + xoff);
                b0_0 = fma(hw0, as_type<half4>(x16.xy), b0_0);
                b0_1 = fma(hw1, as_type<half4>(x16.zw), b0_1);
            }
            {
                uint4 x16 = *reinterpret_cast<const device uint4*>(x_s1 + xoff);
                b1_0 = fma(hw0, as_type<half4>(x16.xy), b1_0);
                b1_1 = fma(hw1, as_type<half4>(x16.zw), b1_1);
            }
            if (nb >= 3u) {
                uint4 x16 = *reinterpret_cast<const device uint4*>(x_s2 + xoff);
                b2_0 = fma(hw0, as_type<half4>(x16.xy), b2_0);
                b2_1 = fma(hw1, as_type<half4>(x16.zw), b2_1);
            }
            if (nb >= 4u) {
                uint4 x16 = *reinterpret_cast<const device uint4*>(x_s3 + xoff);
                b3_0 = fma(hw0, as_type<half4>(x16.xy), b3_0);
                b3_1 = fma(hw1, as_type<half4>(x16.zw), b3_1);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        float4 fv0 = float4(b0_0) + float4(b0_1);
        float b0 = (fv0.x + fv0.y) + (fv0.z + fv0.w);
        float4 fv1 = float4(b1_0) + float4(b1_1);
        float b1 = (fv1.x + fv1.y) + (fv1.z + fv1.w);
        a0 = fma(b0 + simd_shuffle_xor(b0, 1), wsc, a0);
        a1 = fma(b1 + simd_shuffle_xor(b1, 1), wsc, a1);
        if (nb >= 3u) {
            float4 fv2 = float4(b2_0) + float4(b2_1);
            float b2 = (fv2.x + fv2.y) + (fv2.z + fv2.w);
            a2 = fma(b2 + simd_shuffle_xor(b2, 1), wsc, a2);
        }
        if (nb >= 4u) {
            float4 fv3 = float4(b3_0) + float4(b3_1);
            float b3 = (fv3.x + fv3.y) + (fv3.z + fv3.w);
            a3 = fma(b3 + simd_shuffle_xor(b3, 1), wsc, a3);
        }
    }
}

template <uint FIXED_RATE>
inline void sioq7_tfp6_sk4_nb8_inner_f16(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* X_ROT,
    uint k_stride,
    uint nb,
    const thread uint* slots,
    uint r2_dyn,
    uint bc_start,
    uint bc_end,
    ushort sg_id,
    ushort lane,
    thread float* acc
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;
    const device uint* W_sg = W_rb + ulong(sg_id) * ulong(tw);

    for (uint i = 0u; i < 8u; ++i) acc[i] = 0.0f;
    for (uint bc = bc_start; bc < bc_end; ++bc) {
        uint x_base = bc * 128u + col8;
        const device uint* bw = W_sg + ulong(bc) * blk_stride;
        half4 b0v[8], b1v[8];
        for (uint i = 0u; i < 8u; ++i) { b0v[i] = half4(0.0h); b1v[i] = half4(0.0h); }
        #pragma clang loop unroll(disable)
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + (8u * tc8) * tw, r2_dyn, lane, w0, w1);
            half4 hw0 = half4(w0), hw1 = half4(w1);
            uint xoff = x_base + tc8 * 16u;
            for (uint i = 0u; i < nb; ++i) {
                const device half4* xp4 = reinterpret_cast<const device half4*>(X_ROT + ulong(slots[i]) * k_stride + xoff);
                b0v[i] = fma(hw0, xp4[0], b0v[i]);
                b1v[i] = fma(hw1, xp4[1], b1v[i]);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        for (uint i = 0u; i < nb; ++i) {
            float4 fv = float4(b0v[i]) + float4(b1v[i]);
            float b = (fv.x + fv.y) + (fv.z + fv.w);
            acc[i] = fma(b + simd_shuffle_xor(b, 1), wsc, acc[i]);
        }
    }
}

kernel void sioq7_tfp6_moe_up_sk4_partial_f16(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device half* X_ROT         [[buffer(3)]],
    const device uint* INDICES       [[buffer(4)]],
    device float* PARTIAL            [[buffer(5)]],
    constant Sioq7MoeParams& P       [[buffer(6)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint rb_half = gid.x;
    uint rb = rb_half >> 1;
    uint sg_id = ((rb_half & 1u) << 2) + uint(sg);
    uint slot = gid.y;
    uint sk = gid.z;
    uint r0 = rb * 128u;
    uint total_slots = P.rows * P.top_k;
    uint n_sk = (P.mode_flags == 32u) ? 32u : ((P.mode_flags == 16u) ? 16u : ((P.mode_flags == 8u) ? 8u : 4u));
    if (r0 >= P.n || slot >= total_slots || sk >= n_sk) return;

    Sioq7UpDesc desc = DESCS[INDICES[slot]];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = (n_sk == 32u) ? (n_bc >> 5) : ((n_sk == 16u) ? (n_bc >> 4) : ((n_sk == 8u) ? (n_bc >> 3) : (n_bc >> 2)));
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* x_slot = X_ROT + ulong(slot) * P.k;

    float acc = 0.0f;
    switch (r2) {
        case 4u: acc = sioq7_tfp6_sk4_inner_f16<4u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 5u: acc = sioq7_tfp6_sk4_inner_f16<5u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 6u: acc = sioq7_tfp6_sk4_inner_f16<6u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 7u: acc = sioq7_tfp6_sk4_inner_f16<7u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 8u: acc = sioq7_tfp6_sk4_inner_f16<8u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 9u: acc = sioq7_tfp6_sk4_inner_f16<9u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 10u: acc = sioq7_tfp6_sk4_inner_f16<10u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        default: acc = sioq7_tfp6_sk4_inner_f16<0u>(W_rb, sc_row, x_slot, r2, bc_start, bc_end, ushort(sg_id), lane); break;
    }

    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + sg_id * 16u + row_in_tile;
        PARTIAL[(ulong(sk) * total_slots + slot) * P.n + out_r] = acc;
    }
}

kernel void sioq7_tfp6_moe_up_sk4_t1_f16(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device half* X_ROT         [[buffer(3)]],
    const device Sioq7MoeTile* TILES [[buffer(4)]],
    const device uint* BUCKET_SLOTS  [[buffer(5)]],
    device float* PARTIAL            [[buffer(6)]],
    constant Sioq7MoeParams& P       [[buffer(7)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb != 1u) return;
    uint rb_half = gid.y;
    uint rb = rb_half >> 1;
    uint sg_id = ((rb_half & 1u) << 2) + uint(sg);
    uint sk = gid.z;
    uint r0 = rb * 128u;
    uint n_sk = (P.mode_flags == 32u) ? 32u : ((P.mode_flags == 16u) ? 16u : ((P.mode_flags == 8u) ? 8u : 4u));
    if (r0 >= P.n || sk >= n_sk) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = (n_sk == 32u) ? (n_bc >> 5) : ((n_sk == 16u) ? (n_bc >> 4) : ((n_sk == 8u) ? (n_bc >> 3) : (n_bc >> 2)));
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;
    uint s0 = BUCKET_SLOTS[tl.off];
    const device half* x_s0 = X_ROT + ulong(s0) * P.k;

    float a0 = 0.0f;
    switch (r2) {
        case 4u: a0 = sioq7_tfp6_sk4_inner_f16<4u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 5u: a0 = sioq7_tfp6_sk4_inner_f16<5u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 6u: a0 = sioq7_tfp6_sk4_inner_f16<6u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 7u: a0 = sioq7_tfp6_sk4_inner_f16<7u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 8u: a0 = sioq7_tfp6_sk4_inner_f16<8u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 9u: a0 = sioq7_tfp6_sk4_inner_f16<9u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        case 10u: a0 = sioq7_tfp6_sk4_inner_f16<10u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
        default: a0 = sioq7_tfp6_sk4_inner_f16<0u>(W_rb, sc_row, x_s0, r2, bc_start, bc_end, ushort(sg_id), lane); break;
    }

    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + sg_id * 16u + row_in_tile;
        ulong total_slots = ulong(P.rows) * P.top_k;
        PARTIAL[(ulong(sk) * total_slots + s0) * P.n + out_r] = a0;
    }
}

kernel void sioq7_tfp6_moe_up_sk4_tm_f16(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device half* X_ROT         [[buffer(3)]],
    const device Sioq7MoeTile* TILES [[buffer(4)]],
    const device uint* BUCKET_SLOTS  [[buffer(5)]],
    device float* PARTIAL            [[buffer(6)]],
    constant Sioq7MoeParams& P       [[buffer(7)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb < 2u || tl.nb > 4u) return;
    uint rb_half = gid.y;
    uint rb = rb_half >> 1;
    uint sg_id = ((rb_half & 1u) << 2) + uint(sg);
    uint sk = gid.z;
    uint r0 = rb * 128u;
    uint n_sk = (P.mode_flags == 32u) ? 32u : ((P.mode_flags == 16u) ? 16u : ((P.mode_flags == 8u) ? 8u : 4u));
    if (r0 >= P.n || sk >= n_sk) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = (n_sk == 32u) ? (n_bc >> 5) : ((n_sk == 16u) ? (n_bc >> 4) : ((n_sk == 8u) ? (n_bc >> 3) : (n_bc >> 2)));
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;

    uint s0 = BUCKET_SLOTS[tl.off];
    uint s1 = BUCKET_SLOTS[tl.off + 1u];
    uint s2 = (tl.nb >= 3u) ? BUCKET_SLOTS[tl.off + 2u] : s0;
    uint s3 = (tl.nb >= 4u) ? BUCKET_SLOTS[tl.off + 3u] : s0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    switch (r2) {
        case 4u: sioq7_tfp6_sk4_nbm_inner_f16<4u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 5u: sioq7_tfp6_sk4_nbm_inner_f16<5u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 6u: sioq7_tfp6_sk4_nbm_inner_f16<6u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 7u: sioq7_tfp6_sk4_nbm_inner_f16<7u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 8u: sioq7_tfp6_sk4_nbm_inner_f16<8u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 9u: sioq7_tfp6_sk4_nbm_inner_f16<9u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        case 10u: sioq7_tfp6_sk4_nbm_inner_f16<10u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
        default: sioq7_tfp6_sk4_nbm_inner_f16<0u>(W_rb, sc_row, X_ROT, P.k, tl.nb, s0, s1, s2, s3, r2, bc_start, bc_end, ushort(sg_id), lane, a0, a1, a2, a3); break;
    }

    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + sg_id * 16u + row_in_tile;
        ulong total_slots = ulong(P.rows) * P.top_k;
        ulong sk_base = ulong(sk) * total_slots;
        PARTIAL[(sk_base + s0) * P.n + out_r] = a0;
        PARTIAL[(sk_base + s1) * P.n + out_r] = a1;
        if (tl.nb >= 3u) PARTIAL[(sk_base + s2) * P.n + out_r] = a2;
        if (tl.nb >= 4u) PARTIAL[(sk_base + s3) * P.n + out_r] = a3;
    }
}

kernel void sioq7_tfp6_moe_up_sk4_tm8_f16(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device half* X_ROT         [[buffer(3)]],
    const device Sioq7MoeTile* TILES [[buffer(4)]],
    const device uint* BUCKET_SLOTS  [[buffer(5)]],
    device float* PARTIAL            [[buffer(6)]],
    constant Sioq7MoeParams& P       [[buffer(7)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb < 5u) return;
    uint rb_half = gid.y;
    uint rb = rb_half >> 1;
    uint sg_id = ((rb_half & 1u) << 2) + uint(sg);
    uint sk = gid.z;
    uint r0 = rb * 128u;
    uint n_sk = (P.mode_flags == 32u) ? 32u : ((P.mode_flags == 16u) ? 16u : ((P.mode_flags == 8u) ? 8u : 4u));
    if (r0 >= P.n || sk >= n_sk) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = (n_sk == 32u) ? (n_bc >> 5) : ((n_sk == 16u) ? (n_bc >> 4) : ((n_sk == 8u) ? (n_bc >> 3) : (n_bc >> 2)));
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;

    uint nb = min(tl.nb, 8u);
    uint slots[8];
    for (uint i = 0u; i < nb; ++i) slots[i] = BUCKET_SLOTS[tl.off + i];
    float acc[8];
    switch (r2) {
        case 5u: sioq7_tfp6_sk4_nb8_inner_f16<5u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
        case 6u: sioq7_tfp6_sk4_nb8_inner_f16<6u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
        case 7u: sioq7_tfp6_sk4_nb8_inner_f16<7u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
        case 8u: sioq7_tfp6_sk4_nb8_inner_f16<8u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
        default: sioq7_tfp6_sk4_nb8_inner_f16<0u>(W_rb, sc_row, X_ROT, P.k, nb, slots, r2, bc_start, bc_end, ushort(sg_id), lane, acc); break;
    }
    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + sg_id * 16u + row_in_tile;
        ulong total_slots = ulong(P.rows) * P.top_k;
        ulong sk_base = ulong(sk) * total_slots;
        for (uint i = 0u; i < nb; ++i) {
            PARTIAL[(sk_base + slots[i]) * P.n + out_r] = acc[i];
        }
    }
}

template <uint FIXED_RATE, uint NB>
inline void sioq7_tfp6_sk4_batched_inner(
    const device uint* W_rb,
    const device half* sc_row,
    const device float* X_ROT,
    uint k_stride,
    uint s0, uint s1,
    uint r2_dyn,
    uint bc_start,
    uint bc_end,
    ushort sg,
    ushort lane,
    thread float& a0, thread float& a1
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;

    const device float* x_s0 = X_ROT + ulong(s0) * k_stride;
    const device float* x_s1 = (NB >= 2u) ? (X_ROT + ulong(s1) * k_stride) : x_s0;

    a0 = 0.0f; a1 = 0.0f;
    for (uint bc = bc_start; bc < bc_end; ++bc) {
        uint x_base = bc * 128u + col8;
        const device uint* bw = W_rb + ulong(bc) * blk_stride;
        float4 b0v = float4(0.0f), b1v = float4(0.0f);
        #pragma clang loop unroll(disable)
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2_dyn, lane, w0, w1);
            float4 fw0 = float4(w0), fw1 = float4(w1);
            uint xoff = x_base + tc8 * 16u;
            {
                const device float4* xp4 = reinterpret_cast<const device float4*>(x_s0 + xoff);
                b0v = fma(fw0, xp4[0], b0v);
                b0v = fma(fw1, xp4[1], b0v);
            }
            if (NB >= 2u) {
                const device float4* xp4 = reinterpret_cast<const device float4*>(x_s1 + xoff);
                b1v = fma(fw0, xp4[0], b1v);
                b1v = fma(fw1, xp4[1], b1v);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        float b0 = (b0v.x + b0v.y) + (b0v.z + b0v.w);
        a0 = fma(b0 + simd_shuffle_xor(b0, 1), wsc, a0);
        if (NB >= 2u) {
            float b1 = (b1v.x + b1v.y) + (b1v.z + b1v.w);
            a1 = fma(b1 + simd_shuffle_xor(b1, 1), wsc, a1);
        }
    }
}

template <uint NB>
inline void sioq7_tfp6_sk4_batched_dispatch_rate(
    const device uint* W_rb,
    const device half* sc_row,
    const device float* X_ROT,
    uint k_stride,
    uint s0, uint s1,
    uint r2,
    uint bc_start,
    uint bc_end,
    ushort sg,
    ushort lane,
    thread float& a0, thread float& a1
) {
    switch (r2) {
        case 5u: sioq7_tfp6_sk4_batched_inner<5u, NB>(W_rb, sc_row, X_ROT, k_stride, s0, s1, r2, bc_start, bc_end, sg, lane, a0, a1); break;
        case 6u: sioq7_tfp6_sk4_batched_inner<6u, NB>(W_rb, sc_row, X_ROT, k_stride, s0, s1, r2, bc_start, bc_end, sg, lane, a0, a1); break;
        case 7u: sioq7_tfp6_sk4_batched_inner<7u, NB>(W_rb, sc_row, X_ROT, k_stride, s0, s1, r2, bc_start, bc_end, sg, lane, a0, a1); break;
        case 8u: sioq7_tfp6_sk4_batched_inner<8u, NB>(W_rb, sc_row, X_ROT, k_stride, s0, s1, r2, bc_start, bc_end, sg, lane, a0, a1); break;
        default: sioq7_tfp6_sk4_batched_inner<0u, NB>(W_rb, sc_row, X_ROT, k_stride, s0, s1, r2, bc_start, bc_end, sg, lane, a0, a1); break;
    }
}

kernel void sioq7_tfp6_moe_up_sk4_batched_partial_f32(
    const device uint* W             [[buffer(0)]],
    const device half* SCALES        [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device float* X_ROT        [[buffer(3)]],
    const device Sioq7MoeTile* TILES [[buffer(4)]],
    const device uint* BUCKET_SLOTS  [[buffer(5)]],
    device float* PARTIAL            [[buffer(6)]],
    constant Sioq7MoeParams& P       [[buffer(7)]],
    uint3 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint sk = gid.z;
    uint r0 = rb * 128u;
    if (r0 >= P.n || sk >= 4u) return;
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb == 0u) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint q_len = n_bc >> 2;
    uint bc_start = sk * q_len;
    uint bc_end = bc_start + q_len;

    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;

    uint s0 = BUCKET_SLOTS[tl.off];
    uint s1 = (tl.nb >= 2u) ? BUCKET_SLOTS[tl.off + 1u] : s0;

    float a0 = 0.0f, a1 = 0.0f;
    if (tl.nb == 1u) {
        sioq7_tfp6_sk4_batched_dispatch_rate<1u>(W_rb, sc_row, X_ROT, P.k, s0, s1, r2, bc_start, bc_end, sg, lane, a0, a1);
    } else {
        sioq7_tfp6_sk4_batched_dispatch_rate<2u>(W_rb, sc_row, X_ROT, P.k, s0, s1, r2, bc_start, bc_end, sg, lane, a0, a1);
    }

    if ((lane & 1u) == 0u) {
        uint row_in_tile = uint(lane) >> 1;
        uint out_r = r0 + uint(sg) * 16u + row_in_tile;
        ulong total_slots = ulong(P.rows) * P.top_k;
        ulong sk_base = ulong(sk) * total_slots;
        PARTIAL[(sk_base + s0) * P.n + out_r] = a0;
        if (tl.nb >= 2u) PARTIAL[(sk_base + s1) * P.n + out_r] = a1;
    }
}

// ============================================================================
// 3b. Fused SK=4 Reduce + FWHT-128 + sv + ReLU^2 + Exact Non-Zero Compaction!
//     Eliminates all 63 sioq7_moe_relu2_sparse_index launches, 63 barriers,
//     and 100% of MOE_ACT writes/reads on M = 1..16 (0-ULP sorted-k parity!).
//     Grid: (total_slots, 1, 1) of (n / 128) * 32 threads (12 simdgroups = 384 threads for n=1536).
// ============================================================================
kernel void sioq7_tfp6_moe_up_sk4_reduce_sparse(
    const device float* PARTIAL      [[buffer(0)]],
    const device half* SU_SV         [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device uint* INDICES       [[buffer(3)]],
    device uint* ACTIVE_IDX          [[buffer(4)]],
    device bfloat* ACTIVE_VAL        [[buffer(5)]],
    device uint* ACTIVE_CNT          [[buffer(6)]],
    constant Sioq7MoeParams& P       [[buffer(7)]],
    uint gid                         [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint slot = gid;
    uint total_slots = P.rows * P.top_k;
    uint n_rb = P.n >> 7;
    if (slot >= total_slots || uint(sg) >= n_rb) return;

    uint rb = uint(sg);
    uint r0 = rb * 128u;
    ulong sk_stride = ulong(total_slots) * P.n;
    ulong base = ulong(slot) * P.n + r0;
    const device float* p0 = PARTIAL + 0ul * sk_stride + base;
    const device float* p1 = PARTIAL + 1ul * sk_stride + base;
    const device float* p2 = PARTIAL + 2ul * sk_stride + base;
    const device float* p3 = PARTIAL + 3ul * sk_stride + base;

    float4 v0 = float4(p0[lane], p0[lane + 32u], p0[lane + 64u], p0[lane + 96u]);
    float4 v1 = float4(p1[lane], p1[lane + 32u], p1[lane + 64u], p1[lane + 96u]);
    float4 v2 = float4(p2[lane], p2[lane + 32u], p2[lane + 64u], p2[lane + 96u]);
    float4 v3 = float4(p3[lane], p3[lane + 32u], p3[lane + 64u], p3[lane + 96u]);
    float4 v = (v0 + v1) + (v2 + v3);
    if (P.mode_flags >= 8u) {
        const device float* p4 = PARTIAL + 4ul * sk_stride + base;
        const device float* p5 = PARTIAL + 5ul * sk_stride + base;
        const device float* p6 = PARTIAL + 6ul * sk_stride + base;
        const device float* p7 = PARTIAL + 7ul * sk_stride + base;
        float4 v4 = float4(p4[lane], p4[lane + 32u], p4[lane + 64u], p4[lane + 96u]);
        float4 v5 = float4(p5[lane], p5[lane + 32u], p5[lane + 64u], p5[lane + 96u]);
        float4 v6 = float4(p6[lane], p6[lane + 32u], p6[lane + 64u], p6[lane + 96u]);
        float4 v7 = float4(p7[lane], p7[lane + 32u], p7[lane + 64u], p7[lane + 96u]);
        v += (v4 + v5) + (v6 + v7);
        if (P.mode_flags >= 16u) {
            uint n_sk = (P.mode_flags == 32u) ? 32u : 16u;
            float4 s_hi = float4(0.0f);
            for (uint sk = 8u; sk < n_sk; sk += 4u) {
                const device float* qa = PARTIAL + ulong(sk) * sk_stride + base;
                const device float* qb = PARTIAL + ulong(sk + 1u) * sk_stride + base;
                const device float* qc = PARTIAL + ulong(sk + 2u) * sk_stride + base;
                const device float* qd = PARTIAL + ulong(sk + 3u) * sk_stride + base;
                float4 va = float4(qa[lane], qa[lane + 32u], qa[lane + 64u], qa[lane + 96u]);
                float4 vb = float4(qb[lane], qb[lane + 32u], qb[lane + 64u], qb[lane + 96u]);
                float4 vc = float4(qc[lane], qc[lane + 32u], qc[lane + 64u], qc[lane + 96u]);
                float4 vd = float4(qd[lane], qd[lane + 32u], qd[lane + 64u], qd[lane + 96u]);
                s_hi += (va + vb) + (vc + vd);
            }
            v += s_hi;
        }
    }

    sioq7_fwht128_simd4(v, lane);

    Sioq7UpDesc desc = DESCS[INDICES[slot]];
    bool has_sv = ((desc.flags & SIOQ7_FLAG_HAS_SV) != 0u) && (desc.sv_off != SIOQ7_NO_VEC);
    if (has_sv) {
        const device half* sv = SU_SV + desc.sv_off + r0;
        v *= float4(float(sv[lane]), float(sv[lane + 32u]), float(sv[lane + 64u]), float(sv[lane + 96u]));
    }
    v = max(v, float4(0.0f));
    v = v * v;

    uint i0 = r0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
    bfloat b0 = bfloat(v.x), b1 = bfloat(v.y), b2 = bfloat(v.z), b3 = bfloat(v.w);
    uint f0 = (i0 < P.orig_n && float(b0) > 0.0f) ? 1u : 0u;
    uint f1 = (i1 < P.orig_n && float(b1) > 0.0f) ? 1u : 0u;
    uint f2 = (i2 < P.orig_n && float(b2) > 0.0f) ? 1u : 0u;
    uint f3 = (i3 < P.orig_n && float(b3) > 0.0f) ? 1u : 0u;

    uint o0 = simd_prefix_exclusive_sum(f0);
    uint c0 = simd_sum(f0);
    uint o1 = c0 + simd_prefix_exclusive_sum(f1);
    uint c1 = c0 + simd_sum(f1);
    uint o2 = c1 + simd_prefix_exclusive_sum(f2);
    uint c2 = c1 + simd_sum(f2);
    uint o3 = c2 + simd_prefix_exclusive_sum(f3);
    uint sg_cnt = c2 + simd_sum(f3);

    threadgroup uint sg_totals[32];
    threadgroup uint sg_offsets[32];
    if (lane == 0u) sg_totals[rb] = sg_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rb == 0u) {
        uint my_c = (uint(lane) < n_rb) ? sg_totals[lane] : 0u;
        uint my_off = simd_prefix_exclusive_sum(my_c);
        uint tot = simd_sum(my_c);
        if (uint(lane) < n_rb) sg_offsets[lane] = my_off;
        if (lane == 0u) ACTIVE_CNT[slot] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_off = sg_offsets[rb];
    device uint* dst_idx = ACTIVE_IDX + ulong(slot) * P.orig_n;
    device bfloat* dst_val = ACTIVE_VAL + ulong(slot) * P.orig_n;
    if (f0 != 0u) { dst_idx[base_off + o0] = i0; dst_val[base_off + o0] = b0; }
    if (f1 != 0u) { dst_idx[base_off + o1] = i1; dst_val[base_off + o1] = b1; }
    if (f2 != 0u) { dst_idx[base_off + o2] = i2; dst_val[base_off + o2] = b2; }
    if (f3 != 0u) { dst_idx[base_off + o3] = i3; dst_val[base_off + o3] = b3; }
}

// ============================================================================
// 3. M=1 Split-K=4 Reduce + FWHT-128 + sv + ReLU^2 -> BF16 MOE_ACT
//    Grid: (n / 128, top_k, 1) of 32 threads.
// ============================================================================
kernel void sioq7_tfp6_moe_up_sk4_reduce_relu2_bf16(
    const device float* PARTIAL      [[buffer(0)]],
    const device half* SU_SV         [[buffer(1)]],
    const device Sioq7UpDesc* DESCS  [[buffer(2)]],
    const device uint* INDICES       [[buffer(3)]],
    device bfloat* MOE_ACT           [[buffer(4)]],
    constant Sioq7MoeParams& P       [[buffer(5)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x;
    uint slot = gid.y;
    uint r0 = rb * 128u;
    uint total_slots = P.rows * P.top_k;
    if (r0 >= P.n || slot >= total_slots) return;

    ulong sk_stride = ulong(total_slots) * P.n;
    ulong base = ulong(slot) * P.n + r0;
    const device float* p0 = PARTIAL + 0ul * sk_stride + base;
    const device float* p1 = PARTIAL + 1ul * sk_stride + base;
    const device float* p2 = PARTIAL + 2ul * sk_stride + base;
    const device float* p3 = PARTIAL + 3ul * sk_stride + base;

    float4 v0 = float4(p0[lane], p0[lane + 32u], p0[lane + 64u], p0[lane + 96u]);
    float4 v1 = float4(p1[lane], p1[lane + 32u], p1[lane + 64u], p1[lane + 96u]);
    float4 v2 = float4(p2[lane], p2[lane + 32u], p2[lane + 64u], p2[lane + 96u]);
    float4 v3 = float4(p3[lane], p3[lane + 32u], p3[lane + 64u], p3[lane + 96u]);
    float4 v = (v0 + v1) + (v2 + v3);
    if (P.mode_flags >= 8u) {
        const device float* p4 = PARTIAL + 4ul * sk_stride + base;
        const device float* p5 = PARTIAL + 5ul * sk_stride + base;
        const device float* p6 = PARTIAL + 6ul * sk_stride + base;
        const device float* p7 = PARTIAL + 7ul * sk_stride + base;
        float4 v4 = float4(p4[lane], p4[lane + 32u], p4[lane + 64u], p4[lane + 96u]);
        float4 v5 = float4(p5[lane], p5[lane + 32u], p5[lane + 64u], p5[lane + 96u]);
        float4 v6 = float4(p6[lane], p6[lane + 32u], p6[lane + 64u], p6[lane + 96u]);
        float4 v7 = float4(p7[lane], p7[lane + 32u], p7[lane + 64u], p7[lane + 96u]);
        v += (v4 + v5) + (v6 + v7);
        if (P.mode_flags >= 16u) {
            uint n_sk = (P.mode_flags == 32u) ? 32u : 16u;
            float4 s_hi = float4(0.0f);
            for (uint sk = 8u; sk < n_sk; sk += 4u) {
                const device float* qa = PARTIAL + ulong(sk) * sk_stride + base;
                const device float* qb = PARTIAL + ulong(sk + 1u) * sk_stride + base;
                const device float* qc = PARTIAL + ulong(sk + 2u) * sk_stride + base;
                const device float* qd = PARTIAL + ulong(sk + 3u) * sk_stride + base;
                float4 va = float4(qa[lane], qa[lane + 32u], qa[lane + 64u], qa[lane + 96u]);
                float4 vb = float4(qb[lane], qb[lane + 32u], qb[lane + 64u], qb[lane + 96u]);
                float4 vc = float4(qc[lane], qc[lane + 32u], qc[lane + 64u], qc[lane + 96u]);
                float4 vd = float4(qd[lane], qd[lane + 32u], qd[lane + 64u], qd[lane + 96u]);
                s_hi += (va + vb) + (vc + vd);
            }
            v += s_hi;
        }
    }

    sioq7_fwht128_simd4(v, lane);

    Sioq7UpDesc desc = DESCS[INDICES[slot]];
    bool has_sv = ((desc.flags & SIOQ7_FLAG_HAS_SV) != 0u) && (desc.sv_off != SIOQ7_NO_VEC);
    if (has_sv) {
        const device half* sv = SU_SV + desc.sv_off + r0;
        v *= float4(float(sv[lane]), float(sv[lane + 32u]), float(sv[lane + 64u]), float(sv[lane + 96u]));
    }
    v = max(v, float4(0.0f));
    v = v * v;

    device bfloat* dst = MOE_ACT + ulong(slot) * P.orig_n;
    uint i0 = r0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
    if (i0 < P.orig_n) dst[i0] = bfloat(v.x);
    if (i1 < P.orig_n) dst[i1] = bfloat(v.y);
    if (i2 < P.orig_n) dst[i2] = bfloat(v.z);
    if (i3 < P.orig_n) dst[i3] = bfloat(v.w);
}

// ============================================================================
// 4. Batched TFP6 Pure-ALU up_proj + ReLU^2 (M=2..31, 0-ULP SK=4 Parity!)
//    Grid: (max_tiles, n / 128, 1) of 256 threads (tile_bm = 16).
// ============================================================================
template <uint FIXED_RATE>
inline void sioq7_tfp6_batched_quarter(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    bool has_su,
    uint r2_dyn,
    const device bfloat* X_in,
    const threadgroup uint* sm_slots,
    threadgroup float* sm_a,
    thread float* acc,
    constant Sioq7MoeParams& P,
    uint nb,
    uint bc_start,
    uint bc_end,
    ushort sg,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    ulong blk_stride = 64ul * ulong(tw);
    float unit = sioq7_unit_f32(r2);
    uint col8 = (uint(lane) & 1u) * 8u;

    SIOQ7_UNROLL for (uint m = 0u; m < SIOQ7_MOE_TILE_BM; ++m) acc[m] = 0.0f;

    for (uint bc = bc_start; bc < bc_end; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < nb; rl += 8u) {
            uint src_row = sm_slots[rl] / P.top_k;
            const device bfloat* xr = X_in + ulong(src_row) * P.orig_k;
            uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
            float4 vx = float4(
                (i0 < P.orig_k) ? float(xr[i0]) : 0.0f,
                (i1 < P.orig_k) ? float(xr[i1]) : 0.0f,
                (i2 < P.orig_k) ? float(xr[i2]) : 0.0f,
                (i3 < P.orig_k) ? float(xr[i3]) : 0.0f
            );
            if (has_su) {
                vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
            }
            sioq7_fwht128_simd4(vx, lane);
            threadgroup float* dst = sm_a + rl * 128u;
            dst[lane]       = vx.x;
            dst[lane + 32u] = vx.y;
            dst[lane + 64u] = vx.z;
            dst[lane + 96u] = vx.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint* bw = W_rb + ulong(bc) * blk_stride;
        float4 bacc4[SIOQ7_MOE_TILE_BM];
        SIOQ7_UNROLL for (uint m = 0u; m < SIOQ7_MOE_TILE_BM; ++m) bacc4[m] = float4(0.0f);
        SIOQ7_UNROLL
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            sioq7_tfp6_decode_lane8<FIXED_RATE>(bw + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2_dyn, lane, w0, w1);
            float4 fw0 = float4(w0), fw1 = float4(w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < nb; ++m) {
                const threadgroup float* xp = sm_a + m * 128u + xoff;
                float4 x0 = float4(xp[0], xp[1], xp[2], xp[3]);
                float4 x1 = float4(xp[4], xp[5], xp[6], xp[7]);
                bacc4[m] = fma(fw0, x0, bacc4[m]);
                bacc4[m] = fma(fw1, x1, bacc4[m]);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        for (uint m = 0u; m < nb; ++m) {
            float bm = (bacc4[m].x + bacc4[m].y) + (bacc4[m].z + bacc4[m].w);
            float s = bm + simd_shuffle_xor(bm, 1);
            if ((lane & 1u) == 0u) acc[m] = fma(s, wsc, acc[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sioq7_tfp6_moe_up_relu2_batched_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* SCALES          [[buffer(1)]],
    const device half* SU_SV           [[buffer(2)]],
    const device Sioq7UpDesc* DESCS    [[buffer(3)]],
    const device bfloat* X_IN          [[buffer(4)]],
    const device Sioq7MoeTile* TILES   [[buffer(5)]],
    const device uint* BUCKET_SLOTS    [[buffer(6)]],
    device bfloat* MOE_ACT             [[buffer(7)]],
    constant Sioq7MoeParams& P         [[buffer(8)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb == 0u) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & SIOQ7_FLAG_HAS_SU) != 0u) && (desc.su_off != SIOQ7_NO_VEC);
    bool has_sv = ((desc.flags & SIOQ7_FLAG_HAS_SV) != 0u) && (desc.sv_off != SIOQ7_NO_VEC);
    const device half* su_ptr = has_su ? (SU_SV + desc.su_off) : SU_SV;
    const device half* sv_ptr = has_sv ? (SU_SV + desc.sv_off) : SU_SV;

    threadgroup float sm_a[SIOQ7_MOE_TILE_BM * 128u];     // 8 KiB
    threadgroup float sm_out[SIOQ7_MOE_TILE_BM * 128u];   // 8 KiB
    threadgroup float sm_q2[SIOQ7_MOE_TILE_BM * 128u];    // 8 KiB (24 KiB total <= 32 KiB)
    threadgroup uint sm_slots[SIOQ7_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = BUCKET_SLOTS[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_in_tile = uint(lane) >> 1;
    uint out_c = uint(sg) * 16u + row_in_tile;
    bool use_q4 = (P.mode_flags != 0u) && ((n_bc & 3u) == 0u);
    uint n_quarters = use_q4 ? 4u : 1u;
    uint q_len = use_q4 ? (n_bc >> 2) : n_bc;

    for (uint q = 0u; q < n_quarters; ++q) {
        float acc[SIOQ7_MOE_TILE_BM];
        uint bc_s = q * q_len;
        uint bc_e = bc_s + q_len;
        switch (r2) {
            case 5u: sioq7_tfp6_batched_quarter<5u>(W_rb, sc_row, su_ptr, has_su, r2, X_IN, sm_slots, sm_a, acc, P, tl.nb, bc_s, bc_e, sg, lane); break;
            case 6u: sioq7_tfp6_batched_quarter<6u>(W_rb, sc_row, su_ptr, has_su, r2, X_IN, sm_slots, sm_a, acc, P, tl.nb, bc_s, bc_e, sg, lane); break;
            case 7u: sioq7_tfp6_batched_quarter<7u>(W_rb, sc_row, su_ptr, has_su, r2, X_IN, sm_slots, sm_a, acc, P, tl.nb, bc_s, bc_e, sg, lane); break;
            case 8u: sioq7_tfp6_batched_quarter<8u>(W_rb, sc_row, su_ptr, has_su, r2, X_IN, sm_slots, sm_a, acc, P, tl.nb, bc_s, bc_e, sg, lane); break;
            default: sioq7_tfp6_batched_quarter<0u>(W_rb, sc_row, su_ptr, has_su, r2, X_IN, sm_slots, sm_a, acc, P, tl.nb, bc_s, bc_e, sg, lane); break;
        }
        if ((lane & 1u) == 0u) {
            for (uint m = 0u; m < tl.nb; ++m) {
                uint idx = m * 128u + out_c;
                if (q == 0u) {
                    sm_out[idx] = acc[m];
                } else if (q == 1u) {
                    sm_out[idx] = sm_out[idx] + acc[m];
                } else if (q == 2u) {
                    sm_q2[idx] = acc[m];
                } else {
                    sm_out[idx] = sm_out[idx] + (sm_q2[idx] + acc[m]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = sm_out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        sioq7_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        v = max(v, float4(0.0f));
        v = v * v;
        device bfloat* dst = MOE_ACT + ulong(sm_slots[rl]) * P.orig_n;
        uint i0 = r0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        if (i0 < P.orig_n) dst[i0] = bfloat(v.x);
        if (i1 < P.orig_n) dst[i1] = bfloat(v.y);
        if (i2 < P.orig_n) dst[i2] = bfloat(v.z);
        if (i3 < P.orig_n) dst[i3] = bfloat(v.w);
    }
}

// ============================================================================
// 5. Exact ReLU^2 Non-Zero Compaction for Routed MoE Experts (~88.3% exact zeros!)
//    Grid: (top_k, rows, 1) of 512 threads (16 simdgroups).
//    Input MOE_ACT is already post-ReLU^2 BF16 (>= 0); extracts strictly > 0.
// ============================================================================
kernel void sioq7_moe_relu2_sparse_index(
    const device bfloat* MOE_ACT     [[buffer(0)]],
    device uint* ACTIVE_IDX          [[buffer(1)]],
    device bfloat* ACTIVE_VAL        [[buffer(2)]],
    device uint* ACTIVE_CNT          [[buffer(3)]],
    constant Sioq7MoeParams& P       [[buffer(4)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]],
    ushort tid                       [[thread_index_in_threadgroup]]
) {
    uint k_slot = gid.x;
    uint row = gid.y;
    if (k_slot >= P.top_k || row >= P.rows) return;
    uint slot = row * P.top_k + k_slot;

    const device bfloat* src = MOE_ACT + ulong(slot) * P.k;
    device uint* dst_idx = ACTIVE_IDX + ulong(slot) * P.k;
    device bfloat* dst_val = ACTIVE_VAL + ulong(slot) * P.k;

    threadgroup uint sg_totals[16];
    threadgroup uint sg_offsets[16];
    threadgroup uint total_cnt;
    if (tid == 0u) total_cnt = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < P.k; base += 512u) {
        uint idx = base + uint(tid);
        bfloat bv = (idx < P.k) ? src[idx] : bfloat(0.0f);
        float fv = float(bv);
        bool active = (idx < P.k) && (fv > 0.0f);
        uint flag = active ? 1u : 0u;

        uint lane_off = simd_prefix_exclusive_sum(flag);
        uint sg_sum = simd_sum(flag);
        if (lane == 0u) sg_totals[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint my_sg = (lane < 16u) ? sg_totals[lane] : 0u;
            uint my_off = simd_prefix_exclusive_sum(my_sg);
            uint chunk_sum = simd_sum(my_sg);
            if (lane < 16u) sg_offsets[lane] = total_cnt + my_off;
            if (lane == 0u) total_cnt += chunk_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint pos = sg_offsets[sg] + lane_off;
            dst_idx[pos] = idx;
            dst_val[pos] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        ACTIVE_CNT[slot] = total_cnt;
    }
}

// ============================================================================
// 6. Output-FWHT-128 Neuron-Major Sparse Q4_aff_g128 / Q3_aff_g128 down_proj
//    Grid: (H / 128, top_k, rows) of 128 threads (4 simdgroups = SK=4 on nnz!).
//    100% 0-ULP bit-identical between M=1 and M=9!
// ============================================================================
kernel void sioq7_dn_sparse_f32(
    const device uchar* PAYLOAD       [[buffer(0)]],
    const device Sioq7DownDesc* DESCS [[buffer(1)]],
    const device uint* INDICES        [[buffer(2)]],
    const device uint* ACTIVE_IDX     [[buffer(3)]],
    const device bfloat* ACTIVE_VAL   [[buffer(4)]],
    const device uint* ACTIVE_CNT     [[buffer(5)]],
    device float* Y_OUT               [[buffer(6)]],
    constant Sioq7MoeParams& P        [[buffer(7)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint gb = gid.x;
    uint k_slot = gid.y;
    uint row = gid.z;
    uint ng = P.n >> 7;
    if (gb >= ng || k_slot >= P.top_k || row >= P.rows) return;

    uint slot = row * P.top_k + k_slot;
    uint nnz = ACTIVE_CNT[slot];
    device float* dst = Y_OUT + ulong(slot) * P.n + gb * 128u;
    if (nnz == 0u) {
        if (sg == 0u) {
            dst[lane]       = 0.0f;
            dst[lane + 32u] = 0.0f;
            dst[lane + 64u] = 0.0f;
            dst[lane + 96u] = 0.0f;
        }
        return;
    }

    Sioq7DownDesc desc = DESCS[INDICES[slot]];
    const device uchar* codes_base = PAYLOAD + desc.codes_off;
    const device uint* sb_base = reinterpret_cast<const device uint*>(PAYLOAD + desc.sb_off);
    const device uint* aidx = ACTIVE_IDX + ulong(slot) * P.k;
    const device bfloat* aval = ACTIVE_VAL + ulong(slot) * P.k;

    uint j0 = (nnz * uint(sg)) >> 2;
    uint j1 = (nnz * (uint(sg) + 1u)) >> 2;

    float4 acc = float4(0.0f);
    float bias_acc = 0.0f;

    if (desc.bits == 4u) {
        uint j = j0;
        for (; j + 1u < j1; j += 2u) {
            uint k0 = aidx[j], k1 = aidx[j + 1u];
            float x0 = float(aval[j]), x1 = float(aval[j + 1u]);
            ulong g0 = ulong(k0) * ng + gb, g1 = ulong(k1) * ng + gb;
            uint sb0 = sb_base[g0], sb1 = sb_base[g1];
            const device ushort* c40 = reinterpret_cast<const device ushort*>(codes_base + g0 * 64ul);
            const device ushort* c41 = reinterpret_cast<const device ushort*>(codes_base + g1 * 64ul);
            ushort cw0 = c40[lane], cw1 = c41[lane];

            float xs0 = x0 * as_type<float>((sb0 & 0xFFFFu) << 16);
            bias_acc = fma(x0, as_type<float>(sb0 & 0xFFFF0000u), bias_acc);
            acc = fma(float4(float(cw0 & 0xFu), float((cw0 >> 4u) & 0xFu), float((cw0 >> 8u) & 0xFu), float((cw0 >> 12u) & 0xFu)), float4(xs0), acc);

            float xs1 = x1 * as_type<float>((sb1 & 0xFFFFu) << 16);
            bias_acc = fma(x1, as_type<float>(sb1 & 0xFFFF0000u), bias_acc);
            acc = fma(float4(float(cw1 & 0xFu), float((cw1 >> 4u) & 0xFu), float((cw1 >> 8u) & 0xFu), float((cw1 >> 12u) & 0xFu)), float4(xs1), acc);
        }
        if (j < j1) {
            uint k = aidx[j];
            float x_k = float(aval[j]);
            ulong grp_idx = ulong(k) * ng + gb;
            uint sb_w = sb_base[grp_idx];
            float sc = as_type<float>((sb_w & 0xFFFFu) << 16);
            float lo = as_type<float>(sb_w & 0xFFFF0000u);
            float xs = x_k * sc;
            bias_acc = fma(x_k, lo, bias_acc);

            const device ushort* c4 = reinterpret_cast<const device ushort*>(codes_base + grp_idx * 64ul);
            ushort cw = c4[lane];
            float4 qv = float4(
                float(cw & 0xFu),
                float((cw >> 4u) & 0xFu),
                float((cw >> 8u) & 0xFu),
                float((cw >> 12u) & 0xFu)
            );
            acc = fma(qv, float4(xs), acc);
        }
    } else {
        for (uint j = j0; j < j1; ++j) {
            uint k = aidx[j];
            float x_k = float(aval[j]);
            ulong grp_idx = ulong(k) * ng + gb;
            uint sb_w = sb_base[grp_idx];
            float sc = as_type<float>((sb_w & 0xFFFFu) << 16);
            float lo = as_type<float>(sb_w & 0xFFFF0000u);
            float xs = x_k * sc;
            bias_acc = fma(x_k, lo, bias_acc);

            const device uint4* c3v = reinterpret_cast<const device uint4*>(codes_base + grp_idx * 48ul);
            uint4 p0 = c3v[0], p1 = c3v[1], p2 = c3v[2];
            float q0 = float(((p0.x >> lane) & 1u) | (((p1.x >> lane) & 1u) << 1u) | (((p2.x >> lane) & 1u) << 2u));
            float q1 = float(((p0.y >> lane) & 1u) | (((p1.y >> lane) & 1u) << 1u) | (((p2.y >> lane) & 1u) << 2u));
            float q2 = float(((p0.z >> lane) & 1u) | (((p1.z >> lane) & 1u) << 1u) | (((p2.z >> lane) & 1u) << 2u));
            float q3 = float(((p0.w >> lane) & 1u) | (((p1.w >> lane) & 1u) << 1u) | (((p2.w >> lane) & 1u) << 2u));
            acc = fma(float4(q0, q1, q2, q3), float4(xs), acc);
        }
    }

    threadgroup float4 sm_acc[4][32];
    threadgroup float sm_bias[4];
    sm_acc[sg][lane] = acc;
    if (lane == 0u) sm_bias[sg] = bias_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = (sm_acc[0][lane] + sm_acc[1][lane]) + (sm_acc[2][lane] + sm_acc[3][lane]);
        float b = (sm_bias[0] + sm_bias[1]) + (sm_bias[2] + sm_bias[3]);
        v += float4(b);
        sioq7_fwht128_simd4(v, lane);
        dst[lane]       = v.x;
        dst[lane + 32u] = v.y;
        dst[lane + 64u] = v.z;
        dst[lane + 96u] = v.w;
    }
}

// ============================================================================
// 6b. Fused Output-FWHT-128 Sparse down_proj + Per-128-Group Sum-of-Squares
//     Writes SQ_PARTIAL[slot * ng + gb] = sum_{i=0..127} v_i^2 (~2 ns, 0 extra DRAM reads!)
//     Eliminates ergo_expert_inv_rms_f32 (63 launches + 63 barriers + 63 full buffer reads)!
// ============================================================================
kernel void sioq7_dn_sparse_sq_f32(
    const device uchar* PAYLOAD       [[buffer(0)]],
    const device Sioq7DownDesc* DESCS [[buffer(1)]],
    const device uint* INDICES        [[buffer(2)]],
    const device uint* ACTIVE_IDX     [[buffer(3)]],
    const device bfloat* ACTIVE_VAL   [[buffer(4)]],
    const device uint* ACTIVE_CNT     [[buffer(5)]],
    device float* Y_OUT               [[buffer(6)]],
    device float* SQ_PARTIAL          [[buffer(7)]],
    constant Sioq7MoeParams& P        [[buffer(8)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint gb = gid.x;
    uint k_slot = gid.y;
    uint row = gid.z;
    uint ng = P.n >> 7;
    if (gb >= ng || k_slot >= P.top_k || row >= P.rows) return;

    uint slot = row * P.top_k + k_slot;
    uint nnz = ACTIVE_CNT[slot];
    device float* dst = Y_OUT + ulong(slot) * P.n + gb * 128u;
    if (nnz == 0u) {
        if (sg == 0u) {
            dst[lane]       = 0.0f;
            dst[lane + 32u] = 0.0f;
            dst[lane + 64u] = 0.0f;
            dst[lane + 96u] = 0.0f;
            if (lane == 0u) SQ_PARTIAL[ulong(slot) * ng + gb] = 0.0f;
        }
        return;
    }

    Sioq7DownDesc desc = DESCS[INDICES[slot]];
    const device uchar* codes_base = PAYLOAD + desc.codes_off;
    const device uint* sb_base = reinterpret_cast<const device uint*>(PAYLOAD + desc.sb_off);
    const device uint* aidx = ACTIVE_IDX + ulong(slot) * P.k;
    const device bfloat* aval = ACTIVE_VAL + ulong(slot) * P.k;

    uint j0 = (nnz * uint(sg)) >> 2;
    uint j1 = (nnz * (uint(sg) + 1u)) >> 2;

    float4 acc = float4(0.0f);
    float bias_acc = 0.0f;

    if (desc.bits == 4u) {
        uint j = j0;
        for (; j + 1u < j1; j += 2u) {
            uint k0 = aidx[j], k1 = aidx[j + 1u];
            float x0 = float(aval[j]), x1 = float(aval[j + 1u]);
            ulong g0 = ulong(k0) * ng + gb, g1 = ulong(k1) * ng + gb;
            uint sb0 = sb_base[g0], sb1 = sb_base[g1];
            const device ushort* c40 = reinterpret_cast<const device ushort*>(codes_base + g0 * 64ul);
            const device ushort* c41 = reinterpret_cast<const device ushort*>(codes_base + g1 * 64ul);
            ushort cw0 = c40[lane], cw1 = c41[lane];

            float xs0 = x0 * as_type<float>((sb0 & 0xFFFFu) << 16);
            bias_acc = fma(x0, as_type<float>(sb0 & 0xFFFF0000u), bias_acc);
            acc = fma(float4(float(cw0 & 0xFu), float((cw0 >> 4u) & 0xFu), float((cw0 >> 8u) & 0xFu), float((cw0 >> 12u) & 0xFu)), float4(xs0), acc);

            float xs1 = x1 * as_type<float>((sb1 & 0xFFFFu) << 16);
            bias_acc = fma(x1, as_type<float>(sb1 & 0xFFFF0000u), bias_acc);
            acc = fma(float4(float(cw1 & 0xFu), float((cw1 >> 4u) & 0xFu), float((cw1 >> 8u) & 0xFu), float((cw1 >> 12u) & 0xFu)), float4(xs1), acc);
        }
        if (j < j1) {
            uint k = aidx[j];
            float x_k = float(aval[j]);
            ulong grp_idx = ulong(k) * ng + gb;
            uint sb_w = sb_base[grp_idx];
            float sc = as_type<float>((sb_w & 0xFFFFu) << 16);
            float lo = as_type<float>(sb_w & 0xFFFF0000u);
            float xs = x_k * sc;
            bias_acc = fma(x_k, lo, bias_acc);

            const device ushort* c4 = reinterpret_cast<const device ushort*>(codes_base + grp_idx * 64ul);
            ushort cw = c4[lane];
            float4 qv = float4(
                float(cw & 0xFu),
                float((cw >> 4u) & 0xFu),
                float((cw >> 8u) & 0xFu),
                float((cw >> 12u) & 0xFu)
            );
            acc = fma(qv, float4(xs), acc);
        }
    } else {
        uint j = j0;
        for (; j + 1u < j1; j += 2u) {
            uint k0 = aidx[j], k1 = aidx[j + 1u];
            float x0 = float(aval[j]), x1 = float(aval[j + 1u]);
            ulong g0 = ulong(k0) * ng + gb, g1 = ulong(k1) * ng + gb;
            uint sb0 = sb_base[g0], sb1 = sb_base[g1];
            const device uint4* c30 = reinterpret_cast<const device uint4*>(codes_base + g0 * 48ul);
            const device uint4* c31 = reinterpret_cast<const device uint4*>(codes_base + g1 * 48ul);
            uint4 p00 = c30[0], p01 = c30[1], p02 = c30[2];
            uint4 p10 = c31[0], p11 = c31[1], p12 = c31[2];

            float xs0 = x0 * as_type<float>((sb0 & 0xFFFFu) << 16);
            bias_acc = fma(x0, as_type<float>(sb0 & 0xFFFF0000u), bias_acc);
            float4 qv0 = float4(
                float(((p00.x >> lane) & 1u) | (((p01.x >> lane) & 1u) << 1u) | (((p02.x >> lane) & 1u) << 2u)),
                float(((p00.y >> lane) & 1u) | (((p01.y >> lane) & 1u) << 1u) | (((p02.y >> lane) & 1u) << 2u)),
                float(((p00.z >> lane) & 1u) | (((p01.z >> lane) & 1u) << 1u) | (((p02.z >> lane) & 1u) << 2u)),
                float(((p00.w >> lane) & 1u) | (((p01.w >> lane) & 1u) << 1u) | (((p02.w >> lane) & 1u) << 2u))
            );
            acc = fma(qv0, float4(xs0), acc);

            float xs1 = x1 * as_type<float>((sb1 & 0xFFFFu) << 16);
            bias_acc = fma(x1, as_type<float>(sb1 & 0xFFFF0000u), bias_acc);
            float4 qv1 = float4(
                float(((p10.x >> lane) & 1u) | (((p11.x >> lane) & 1u) << 1u) | (((p12.x >> lane) & 1u) << 2u)),
                float(((p10.y >> lane) & 1u) | (((p11.y >> lane) & 1u) << 1u) | (((p12.y >> lane) & 1u) << 2u)),
                float(((p10.z >> lane) & 1u) | (((p11.z >> lane) & 1u) << 1u) | (((p12.z >> lane) & 1u) << 2u)),
                float(((p10.w >> lane) & 1u) | (((p11.w >> lane) & 1u) << 1u) | (((p12.w >> lane) & 1u) << 2u))
            );
            acc = fma(qv1, float4(xs1), acc);
        }
        if (j < j1) {
            uint k = aidx[j];
            float x_k = float(aval[j]);
            ulong grp_idx = ulong(k) * ng + gb;
            uint sb_w = sb_base[grp_idx];
            float sc = as_type<float>((sb_w & 0xFFFFu) << 16);
            float lo = as_type<float>(sb_w & 0xFFFF0000u);
            float xs = x_k * sc;
            bias_acc = fma(x_k, lo, bias_acc);

            const device uint4* c3v = reinterpret_cast<const device uint4*>(codes_base + grp_idx * 48ul);
            uint4 p0 = c3v[0], p1 = c3v[1], p2 = c3v[2];
            float q0 = float(((p0.x >> lane) & 1u) | (((p1.x >> lane) & 1u) << 1u) | (((p2.x >> lane) & 1u) << 2u));
            float q1 = float(((p0.y >> lane) & 1u) | (((p1.y >> lane) & 1u) << 1u) | (((p2.y >> lane) & 1u) << 2u));
            float q2 = float(((p0.z >> lane) & 1u) | (((p1.z >> lane) & 1u) << 1u) | (((p2.z >> lane) & 1u) << 2u));
            float q3 = float(((p0.w >> lane) & 1u) | (((p1.w >> lane) & 1u) << 1u) | (((p2.w >> lane) & 1u) << 2u));
            acc = fma(float4(q0, q1, q2, q3), float4(xs), acc);
        }
    }

    threadgroup float4 sm_acc[4][32];
    threadgroup float sm_bias[4];
    sm_acc[sg][lane] = acc;
    if (lane == 0u) sm_bias[sg] = bias_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = (sm_acc[0][lane] + sm_acc[1][lane]) + (sm_acc[2][lane] + sm_acc[3][lane]);
        float b = (sm_bias[0] + sm_bias[1]) + (sm_bias[2] + sm_bias[3]);
        v += float4(b);
        sioq7_fwht128_simd4(v, lane);
        dst[lane]       = v.x;
        dst[lane + 32u] = v.y;
        dst[lane + 64u] = v.z;
        dst[lane + 96u] = v.w;
        float sq_gb = simd_sum(fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w))));
        if (lane == 0u) SQ_PARTIAL[ulong(slot) * ng + gb] = sq_gb;
    }
}
