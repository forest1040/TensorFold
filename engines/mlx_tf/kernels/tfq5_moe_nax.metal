// Metal 4.1 Hardware Tensor-Unit (NAX) Batched Ergo MoE Prefill Kernels (BM = 32, BN = 128).
// Unpacks 16x16 TFQ5/SiOQ Weyl trellis blocks into per-simdgroup threadgroup half tiles and runs
// mpp::tensor_ops::matmul2d(16, 16, 16, false, false, false, mode::multiply_accumulate) in hardware!
// Also caches the 4 KiB Weyl LUT in threadgroup memory (256 threads x 8 half loads once per TG).
//
// Used for chunked prompt prefill (rows >= 32); decode & speculative verify (rows <= 16) stay on
// the 0-ULP bit-exact scalar path for 100% 0-byte-diff greedy parity.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define TFQ5_NAX_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint TFQ5_FLAG_HAS_SU          = 1u << 0;
constant constexpr uint TFQ5_FLAG_HAS_SV          = 1u << 1;
constant constexpr uint TFQ5_FLAG_PER_ROWBLK_RATE = 1u << 2;
constant constexpr uint TFQ5_NO_VEC               = 0xFFFFFFFFu;
constant constexpr uint TFQ5_NAX_BM               = 32u;

struct Tfq5ExpertDesc {
    ulong word_off;
    uint  sc_off;
    uint  su_off;
    uint  sv_off;
    uint  rate_x2;
    uint  flags;
    uint  rb_rates_off;
    uint  rb_woffs_off;
    uint  pad0;
};

struct Tfq5MoeParams {
    uint  rows;
    uint  top_k;
    uint  n;
    uint  k;
    uint  orig_n;
    uint  orig_k;
    uint  add_res;
    float eps;
};

struct Tfq5MoeTile {
    uint expert;
    uint off;
    uint nb;
    uint pad0;
};

union Tfq5NaxSmBuf {
    half  a[TFQ5_NAX_BM * 128u];      // 8 KiB
    float out[TFQ5_NAX_BM * 128u];    // 16 KiB
};

inline void tfq5_nax_fwht128_simd4(thread float4& v, ushort lane) {
    TFQ5_NAX_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

inline float4 tfq5_nax_load4_padded(const device bfloat* row_ptr, uint c0, uint orig_k, ushort lane) {
    uint i0 = c0 + uint(lane);
    uint i1 = i0 + 32u;
    uint i2 = i0 + 64u;
    uint i3 = i0 + 96u;
    return float4(
        (i0 < orig_k) ? float(row_ptr[i0]) : 0.0f,
        (i1 < orig_k) ? float(row_ptr[i1]) : 0.0f,
        (i2 < orig_k) ? float(row_ptr[i2]) : 0.0f,
        (i3 < orig_k) ? float(row_ptr[i3]) : 0.0f
    );
}

inline void tfq5_nax_store4_padded(device bfloat* row_ptr, uint r0, uint orig_n, ushort lane, float4 v) {
    uint i0 = r0 + uint(lane);
    uint i1 = i0 + 32u;
    uint i2 = i0 + 64u;
    uint i3 = i0 + 96u;
    if (i0 < orig_n) row_ptr[i0] = bfloat(v.x);
    if (i1 < orig_n) row_ptr[i1] = bfloat(v.y);
    if (i2 < orig_n) row_ptr[i2] = bfloat(v.z);
    if (i3 < orig_n) row_ptr[i3] = bfloat(v.w);
}

inline const device uint* tfq5_nax_resolve_rb(
    const device uint* W,
    const device uchar* rb_rates,
    const device ulong* rb_woffs,
    Tfq5ExpertDesc desc,
    uint rb,
    uint n_bc,
    thread uint& out_r2
) {
    if ((desc.flags & TFQ5_FLAG_PER_ROWBLK_RATE) != 0u) {
        out_r2 = uint(rb_rates[desc.rb_rates_off + rb]);
        return W + desc.word_off + rb_woffs[desc.rb_woffs_off + rb];
    }
    out_r2 = desc.rate_x2;
    return W + desc.word_off + ulong(rb) * n_bc * (64ul * 4ul * out_r2);
}

template <uint RATE_X2>
inline uint3 tfq5_nax_load_words(const device uint* w, ushort lane) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint NW = 4u * RATE_X2;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint widx = b0 >> 5;
    uint t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? w[widx - 1u] : 0u);
    uint t1 = ((widx + 1u) <= NW) ? w[widx] : 0u;
    uint t2 = ((widx + 2u) <= NW) ? w[widx + 1u] : 0u;
    return uint3(t0, t1, t2);
}

template <uint RATE_X2>
inline void tfq5_nax_decode_words8(
    uint3 tw, const threadgroup half* tg_lut, ushort lane, thread half (&wv)[8]
) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint KO = (RATE_X2 + 1u) >> 1;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint off = b0 & 31u;
    ulong hi = (ulong(tw.x) << 32) | ulong(tw.y);
    ulong bits = (hi << off) | ((ulong(tw.z) << off) >> 32);
    TFQ5_NAX_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint se = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        uint so = uint((bits >> (48u - pair * RATE_X2 - KO)) & 0xFFFFul);
        wv[2u * pair + 0u] = tg_lut[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = tg_lut[(so * 0x61C88647u) >> 21];
    }
}

template <uint RATE_X2, bool IS_UP>
inline void tfq5_moe_nax_body(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    const threadgroup half* tg_lut,
    bool has_su,
    bool has_sv,
    const device bfloat* X_in,
    device bfloat* ACT_OUT,
    device float* Y_OUT,
    constant Tfq5MoeParams& P,
    threadgroup Tfq5NaxSmBuf& sm,
    threadgroup half (&sm_b)[8][256],
    const threadgroup uint* sm_slots,
    uint rb,
    uint nb,
    ushort sg,
    ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    const uint r0 = rb * 128u;
    const uint n_bc = P.k >> 7;

    const uint out_r0 = uint(lane) >> 2;        // 0..7
    const uint out_r1 = out_r0 + 8u;            // 8..15
    const uint k0 = (uint(lane) & 3u) << 1;     // 0,2,4,6
    threadgroup half* sb = sm_b[sg];

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> ta_all(sm.a, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tb(sb, dextents<int32_t, 2>(16, 16));
    auto a_proto = ta_all.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(tb), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(tb), float>();
    auto blk0 = op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(tb), float>();
    auto blk1 = op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(tb), float>();

    TFQ5_NAX_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        const uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < TFQ5_NAX_BM; rl += 8u) {
            threadgroup half* dst_a = sm.a + rl * 128u;
            if (rl < nb) {
                const uint sl = sm_slots[rl];
                const uint src_row = IS_UP ? (sl / P.top_k) : sl;
                float4 vx = tfq5_nax_load4_padded(X_in + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
                if (has_su) {
                    vx.x *= float(su_ptr[c0 + lane +  0u]);
                    vx.y *= float(su_ptr[c0 + lane + 32u]);
                    vx.z *= float(su_ptr[c0 + lane + 64u]);
                    vx.w *= float(su_ptr[c0 + lane + 96u]);
                }
                tfq5_nax_fwht128_simd4(vx, lane);
                dst_a[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                dst_a[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                dst_a[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                dst_a[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
            } else {
                dst_a[lane +  0u] = half(0.0h);
                dst_a[lane + 32u] = half(0.0h);
                dst_a[lane + 64u] = half(0.0h);
                dst_a[lane + 96u] = half(0.0h);
            }
        }
        const ulong blk_w = ulong(bc) * (64ul * TW);
        uint3 cur_tw = tfq5_nax_load_words<RATE_X2>(W_rb + blk_w + ulong(uint(sg)) * TW, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TFQ5_NAX_UNROLL for (ushort i = 0; i < blk0.get_capacity(); ++i) {
            blk0[i] = 0.0f;
            blk1[i] = 0.0f;
        }

        TFQ5_NAX_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint3 next_tw = (tc8 + 1u < 8u)
                ? tfq5_nax_load_words<RATE_X2>(W_rb + blk_w + ulong(8u * (tc8 + 1u) + uint(sg)) * TW, lane)
                : uint3(0u);
            half wv[8];
            tfq5_nax_decode_words8<RATE_X2>(cur_tw, tg_lut, lane, wv);
            cur_tw = next_tw;

            sb[(k0 + 0u) * 16u + out_r0] = wv[0];
            sb[(k0 + 1u) * 16u + out_r0] = wv[1];
            sb[(k0 + 8u) * 16u + out_r0] = wv[2];
            sb[(k0 + 9u) * 16u + out_r0] = wv[3];
            sb[(k0 + 0u) * 16u + out_r1] = wv[4];
            sb[(k0 + 1u) * 16u + out_r1] = wv[5];
            sb[(k0 + 8u) * 16u + out_r1] = wv[6];
            sb[(k0 + 9u) * 16u + out_r1] = wv[7];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int kc = int(tc8 * 16u);
            op.run(ta_all.slice(kc, 0), tb, blk0);
            if (nb > 16u) {
                op.run(ta_all.slice(kc, 16), tb, blk1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float fsc = float(sc_row[bc]);
        TFQ5_NAX_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
            acc0[i] = fma(blk0[i], fsc, acc0[i]);
            if (nb > 16u) acc1[i] = fma(blk1[i], fsc, acc1[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // All simdgroups have finished reading sm.a; alias sm.out safely!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> out_all(sm.out, dextents<int32_t, 2>(128, 32));
    acc0.store(out_all.slice(int(sg) * 16, 0));
    if (nb > 16u) {
        acc1.store(out_all.slice(int(sg) * 16, 16));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rl = uint(sg); rl < nb; rl += 8u) {
        const threadgroup float* ys = sm.out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq5_nax_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[r0 + lane +  0u]);
            v.y *= float(sv_ptr[r0 + lane + 32u]);
            v.z *= float(sv_ptr[r0 + lane + 64u]);
            v.w *= float(sv_ptr[r0 + lane + 96u]);
        }
        const uint sl = sm_slots[rl];
        if (IS_UP) {
            float4 r = max(v, float4(0.0f));
            float4 a = r * r;
            tfq5_nax_store4_padded(ACT_OUT + ulong(sl) * P.orig_n, r0, P.orig_n, lane, a);
        } else {
            device float* dst = Y_OUT + ulong(sl) * P.orig_n;
            const uint i0 = r0 + uint(lane);
            if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
            if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
            if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
            if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
        }
    }
}

template <bool IS_UP>
inline void tfq5_moe_nax_dispatch(
    const device uint* W,
    const device half* scales,
    const device half* su_sv,
    constant half* lut_fp16,
    const device uchar* rb_rates,
    const device ulong* rb_woffs,
    const device Tfq5ExpertDesc* descs,
    const device bfloat* X_in,
    const device Tfq5MoeTile* tiles,
    const device uint* bucket_slots,
    device bfloat* ACT_OUT,
    device float* Y_OUT,
    constant Tfq5MoeParams& P,
    uint2 gid,
    ushort tid,
    ushort sg,
    ushort lane
) {
    const uint rb = gid.y;
    if (rb * 128u >= P.n) return;
    const Tfq5MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    threadgroup half tg_lut[2048];
    TFQ5_NAX_UNROLL for (uint i = 0u; i < 8u; ++i) {
        tg_lut[i * 256u + uint(tid)] = lut_fp16[i * 256u + uint(tid)];
    }
    threadgroup uint sm_slots[TFQ5_NAX_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const Tfq5ExpertDesc desc = descs[tl.expert];
    const uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq5_nax_resolve_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    const bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq5NaxSmBuf sm;
    threadgroup half sm_b[8][256];

    switch (r2) {
        case 3u:  tfq5_moe_nax_body<3u,  IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, tg_lut, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_b, sm_slots, rb, tl.nb, sg, lane); break;
        case 4u:  tfq5_moe_nax_body<4u,  IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, tg_lut, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_b, sm_slots, rb, tl.nb, sg, lane); break;
        case 5u:  tfq5_moe_nax_body<5u,  IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, tg_lut, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_b, sm_slots, rb, tl.nb, sg, lane); break;
        case 6u:  tfq5_moe_nax_body<6u,  IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, tg_lut, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_b, sm_slots, rb, tl.nb, sg, lane); break;
        case 7u:  tfq5_moe_nax_body<7u,  IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, tg_lut, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_b, sm_slots, rb, tl.nb, sg, lane); break;
        case 8u:  tfq5_moe_nax_body<8u,  IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, tg_lut, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_b, sm_slots, rb, tl.nb, sg, lane); break;
        case 9u:  tfq5_moe_nax_body<9u,  IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, tg_lut, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_b, sm_slots, rb, tl.nb, sg, lane); break;
        default:  tfq5_moe_nax_body<10u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, tg_lut, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_b, sm_slots, rb, tl.nb, sg, lane); break;
    }
}

kernel void tfq5_moe_up_relu2_nax_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* X             [[buffer(7)]],
    const device Tfq5MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device bfloat* ACT_OUT             [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    device float* unused_y = nullptr;
    tfq5_moe_nax_dispatch<true>(W, scales, su_sv, lut_fp16, rb_rates, rb_woffs, descs, X, tiles, bucket_slots, ACT_OUT, unused_y, P, gid, tid, sg, lane);
}

kernel void tfq5_moe_down_nax_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* ACT_IN        [[buffer(7)]],
    const device Tfq5MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device float* Y_OUT                [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    device bfloat* unused_act = nullptr;
    tfq5_moe_nax_dispatch<false>(W, scales, su_sv, lut_fp16, rb_rates, rb_woffs, descs, ACT_IN, tiles, bucket_slots, unused_act, Y_OUT, P, gid, tid, sg, lane);
}
