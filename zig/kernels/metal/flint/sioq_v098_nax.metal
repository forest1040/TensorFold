// SiOQ v0.9.8 Metal 4.1 NAX prefill kernels for Flint-1.1 (`matmul2d` tensor units).
// Strict #pragma clang fp contract(off) + MTLMathModeSafe + precise math functions.
//
// Kernels:
//   - fl_sioq_nax_hi6:             32x64 matmul2d (16x32x128) for HI6_LUT64 (scale=22) & uniform HI6 (scale=12)
//                                  with exact per-block (row, kb) FP32 accumulation (0-ULP vs decode!).
//   - fl_sioq_nax_hsq4_g16:        64x64 matmul2d (32x32x128) for dense HSQ4-G16 (scale=8).
//   - fl_sioq_nax_hsq4_g16_gather: Grouped-by-expert MoE prefill for stacked 3D HSQ4-G16 (optional scatter order).
//
// Every kernel guards tail rows/cols with TG-staged in-bounds reads for odd-M / odd-N safety.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#pragma clang fp contract(off)

#define FL_NAX_UNROLL _Pragma("clang loop unroll(full)")

struct FlSioqNaxArgs {
    uint rows;
    uint n;
    uint k;
    uint scale_mode;
    uint ldy;
    uint col_off;
    uint num_experts;
    uint has_order;
};

constant int8_t FL_NAX_HSQ4_G16_TAB[256] = {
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

// Metal 4.1 NAX HI6 (HI6_LUT64 scale_mode==22 / uniform HI6 scale_mode==12) 32x64 -> BF16 Y.
// Uses per-128-block A_sc[row * nb + kb] and W_sc[col * nb + kb] for exact 0-ULP block accumulation.
// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void fl_sioq_nax_hi6(
    const device int8_t*  A_i8   [[buffer(0)]],
    const device float*   A_sc   [[buffer(1)]],
    const device uint8_t* W_data [[buffer(2)]],
    const device uint8_t* W_sc_b [[buffer(3)]],
    device bfloat*        Y      [[buffer(4)]],
    constant FlSioqNaxArgs& a    [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
    const uint col0 = tgid.x * 64u;
    const uint row0 = tgid.y * 32u;
    if (row0 >= a.rows || col0 >= a.n || a.k == 0u || (a.k & 127u) != 0u) return;
    const uint live_rows = metal::min(32u, a.rows - row0);
    const uint live_cols = metal::min(64u, a.n - col0);
    const uint t = sg * 32u + lane;
    const uint r_loc = t >> 1u;
    const uint half_k = t & 1u;
    const uint a_r = t >> 2u;       // 0..31
    const uint a_q = t & 3u;        // 0..3 (32 bytes each)
    const uint tm = 16u * (sg >> 1u);
    const uint tn = 32u * (sg & 1u);
    const uint nb = a.k >> 7u;
    const size_t lo_bytes = size_t(a.k >> 1u);
    const size_t row_stride = lo_bytes + size_t(a.k >> 2u);
    const bool is_lut64 = (a.scale_mode == 22u);
    const device int8_t* lut64 = (const device int8_t*)W_sc_b;
    const device half* W_sc = is_lut64 ? (const device half*)(W_sc_b + 64u) : (const device half*)W_sc_b;

    threadgroup int8_t tg_a[32 * 128];
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape_mul, execution_simdgroup> op_mul;

    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    auto a0 = a_ten.template slice<128, 16>(0, int32_t(tm));
    auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
    auto blk_acc = op_mul.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>,
        metal::remove_addrspace_t<decltype(b0)>,
        int32_t>();
    const uint cap = blk_acc.get_capacity();
    float f_acc[16];
    ushort rr_loc[16];
    ushort cc_loc[16];
    FL_NAX_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
        f_acc[e] = 0.0f;
        if (e < cap) {
            blk_acc[e] = 0;
            const auto idx = blk_acc.get_multidimensional_index(e);
            cc_loc[e] = ushort(idx[0]);
            rr_loc[e] = ushort(idx[1]);
        } else {
            cc_loc[e] = 0u;
            rr_loc[e] = 0u;
        }
    }

    const uint ar_src = row0 + (a_r < live_rows ? a_r : 0u);
    const device int8_t* a_row_p = A_i8 + size_t(ar_src) * size_t(a.k);
    const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
    const device uint8_t* w_row_p = W_data + size_t(wr_src) * row_stride;
    const bool ws_valid = (tn + lane < live_cols);
    const bool as_valid = (lane < 16u) && (tm + lane < live_rows);
    const device half* ws_lane_ptr = ws_valid ? (W_sc + size_t(col0 + tn + lane) * nb) : nullptr;
    const device float* as_lane_ptr = as_valid ? (A_sc + size_t(row0 + tm + lane) * nb) : nullptr;

    for (uint kb = 0u; kb < nb; ++kb) {
        // Stage A tile [32, 128] safely (tail-safe for odd M).
        {
            threadgroup uint4* da16 = (threadgroup uint4*)(tg_a + a_r * 128u + a_q * 32u);
            if (a_r < live_rows) {
                const device uint4* sa16 = (const device uint4*)(a_row_p + size_t(kb) * 128u + a_q * 32u);
                da16[0] = sa16[0];
                da16[1] = sa16[1];
            } else {
                da16[0] = uint4(0u);
                da16[1] = uint4(0u);
            }
        }
        // Unpack W tile [64, 128] safely (tail-safe for odd N).
        for (uint q2 = 0u; q2 < 2u; ++q2) {
            const uint q_k = half_k * 2u + q2;
            threadgroup uint32_t* dst32 = (threadgroup uint32_t*)(tg_w + r_loc * 128u + q_k * 32u);
            if (r_loc < live_cols) {
                const uint kk = (kb << 7u) + q_k * 32u;
                const uint4 lo_v = *(const device uint4*)(w_row_p + (kk >> 1u));
                const uint2 hi_v = *(const device uint2*)(w_row_p + lo_bytes + (kk >> 2u));
                const uint32_t lo_arr[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
                const uint32_t hi_arr[2] = { hi_v.x, hi_v.y };
                FL_NAX_UNROLL
                for (uint g = 0u; g < 4u; ++g) {
                    const uint32_t lv = lo_arr[g];
                    const uint32_t hv = (hi_arr[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
                    const uint32_t b0b = lv & 0xFFu, b1b = (lv >> 8u) & 0xFFu;
                    const uint32_t b2b = (lv >> 16u) & 0xFFu, b3b = lv >> 24u;
                    const uint32_t h0 = hv & 0xFFu, h1 = hv >> 8u;
                    if (is_lut64) {
                        threadgroup char4* dst4 = (threadgroup char4*)dst32;
                        dst4[g * 2u + 0u] = char4(
                            lut64[(b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)],
                            lut64[(b0b >> 4u)  | (((h0 >> 2u) & 3u) << 4u)],
                            lut64[(b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)],
                            lut64[(b1b >> 4u)  | (((h0 >> 6u) & 3u) << 4u)]);
                        dst4[g * 2u + 1u] = char4(
                            lut64[(b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)],
                            lut64[(b2b >> 4u)  | (((h1 >> 2u) & 3u) << 4u)],
                            lut64[(b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)],
                            lut64[(b3b >> 4u)  | (((h1 >> 6u) & 3u) << 4u)]);
                    } else {
                        const uint32_t p0 = (b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
                                          | (((b0b >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                                          | (((b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
                                          | (((b1b >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
                        const uint32_t p1 = (b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
                                          | (((b2b >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                                          | (((b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
                                          | (((b3b >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
                        dst32[g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
                        dst32[g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
                    }
                }
            } else {
                FL_NAX_UNROLL
                for (uint g = 0u; g < 8u; ++g) dst32[g] = 0u;
            }
        }
        const float ws_lane = ws_valid ? float(ws_lane_ptr[kb]) : 0.0f;
        const float as_lane = as_valid ? as_lane_ptr[kb] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a_sl = a_ten.template slice<128, 16>(0, int32_t(tm));
        auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
        op_mul.run(a_sl, b_sl, blk_acc);
        FL_NAX_UNROLL
        for (uint e = 0u; e < 16u; ++e) {
            if (e < cap) {
                const float ws_e = simd_shuffle(ws_lane, cc_loc[e]);
                const float as_e = simd_shuffle(as_lane, rr_loc[e]);
                f_acc[e] = f_acc[e] + (float(blk_acc[e]) * as_e) * ws_e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FL_NAX_UNROLL
    for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) {
            const uint cc = tn + uint(cc_loc[e]);
            const uint rr = tm + uint(rr_loc[e]);
            if (cc < live_cols && rr < live_rows) {
                Y[ulong(row0 + rr) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(f_acc[e]);
            }
        }
    }
}

// Helper: unpack one 128-element HSQ4-G16 row chunk into tg_w (2 threads per row, half_k in {0, 1}).
inline void fl_nax_unpack_hsq4_g16_half(
    threadgroup char4* tgw4,
    const device uint32_t* cp32,
    const device uint8_t* sp,
    bool valid) {
    if (!valid) {
        FL_NAX_UNROLL
        for (int g = 0; g < 16; ++g) tgw4[g] = char4(0);
        return;
    }
    const uint8_t sp0 = sp[0];
    const uint8_t sp1 = sp[1];
    const uint32_t m_off[4] = {
        uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
        uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u
    };
    FL_NAX_UNROLL
    for (int g = 0; g < 4; ++g) {
        const constant int8_t* rl = FL_NAX_HSQ4_G16_TAB + m_off[g];
        const uint32_t w0 = cp32[g * 2 + 0];
        const uint32_t w1 = cp32[g * 2 + 1];
        tgw4[g * 4 + 0] = char4(rl[(w0 >> 0u) & 0x0Fu], rl[(w0 >> 4u) & 0x0Fu], rl[(w0 >> 8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
        tgw4[g * 4 + 2] = char4(rl[(w1 >> 0u) & 0x0Fu], rl[(w1 >> 4u) & 0x0Fu], rl[(w1 >> 8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
    }
}

// Metal 4.1 NAX dense HSQ4-G16 (scale_mode=8) 64x64 matmul2d (32x32x128) -> BF16 Y.
// Exact int32_t accumulation across all kb blocks -> 0-ULP vs decode.
// Grid: (ceil(N/64), ceil(M/64), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void fl_sioq_nax_hsq4_g16(
    const device int8_t*  A_i8      [[buffer(0)]],
    const device float*   A_sc      [[buffer(1)]],
    const device uint8_t* W_codes   [[buffer(2)]],
    const device half*    super_f16 [[buffer(3)]],
    const device uint8_t* sub_u4    [[buffer(4)]],
    device bfloat*        Y         [[buffer(5)]],
    constant FlSioqNaxArgs& a       [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
    const uint col0 = tgid.x * 64u;
    const uint row0 = tgid.y * 64u;
    if (row0 >= a.rows || col0 >= a.n || a.k == 0u || (a.k & 127u) != 0u) return;
    const uint live_rows = metal::min(64u, a.rows - row0);
    const uint live_cols = metal::min(64u, a.n - col0);
    const uint t = sg * 32u + lane;
    const uint r_loc = t >> 1u;
    const uint half_k = t & 1u;
    const uint tm = 32u * (sg >> 1u);
    const uint tn = 32u * (sg & 1u);
    const uint nb = a.k >> 7u;

    threadgroup int8_t tg_a[64 * 128];
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_acc, execution_simdgroup> op_acc;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    auto a0 = a_ten.template slice<128, 32>(0, int32_t(tm));
    auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
    auto acc = op_acc.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>,
        metal::remove_addrspace_t<decltype(b0)>,
        int32_t>();
    const uint cap = acc.get_capacity();
    FL_NAX_UNROLL
    for (uint e = 0u; e < cap; ++e) acc[e] = 0;

    const uint ar_src = row0 + (r_loc < live_rows ? r_loc : 0u);
    const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
    const device int8_t*  a_base  = A_i8 + size_t(ar_src) * size_t(a.k) + half_k * 64u;
    const device uint8_t* wc_base = W_codes + size_t(wr_src) * size_t(a.k >> 1u) + half_k * 32u;
    const device uint8_t* ws_base = sub_u4 + size_t(wr_src) * size_t(a.k >> 5u) + half_k * 2u;

    for (uint kb = 0u; kb < nb; ++kb) {
        threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 128u + half_k * 64u);
        if (r_loc < live_rows) {
            const device uint4* sa4 = (const device uint4*)(a_base + size_t(kb) * 128u);
            tga4[0] = sa4[0]; tga4[1] = sa4[1]; tga4[2] = sa4[2]; tga4[3] = sa4[3];
        } else {
            tga4[0] = uint4(0u); tga4[1] = uint4(0u); tga4[2] = uint4(0u); tga4[3] = uint4(0u);
        }
        threadgroup char4* tgw4 = (threadgroup char4*)(tg_w + r_loc * 128u + half_k * 64u);
        fl_nax_unpack_hsq4_g16_half(
            tgw4,
            (const device uint32_t*)(wc_base + size_t(kb) * 64u),
            ws_base + size_t(kb) * 4u,
            r_loc < live_cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
        auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
        op_acc.run(a_sl, b_sl, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FL_NAX_UNROLL
    for (uint e = 0u; e < cap; ++e) {
        const auto idx = acc.get_multidimensional_index(e);
        const uint cc = tn + uint(idx[0]);
        const uint rr = tm + uint(idx[1]);
        if (cc < live_cols && rr < live_rows) {
            const float v = (float(acc[e]) * A_sc[row0 + rr]) * float(super_f16[col0 + cc]);
            Y[ulong(row0 + rr) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(v);
        }
    }
}

// Metal 4.1 NAX grouped-by-expert HSQ4-G16 MoE prefill (64x64 tile, loops over M tiles per expert).
// Uses offsets[E] from fl_sort; when has_order != 0 scatters output rows via order[slot] (for down_proj).
// Grid: (ceil(N/64), E, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void fl_sioq_nax_hsq4_g16_gather(
    const device int8_t*  A_i8      [[buffer(0)]],
    const device float*   A_sc      [[buffer(1)]],
    const device uint8_t* W_codes   [[buffer(2)]],
    const device half*    super_f16 [[buffer(3)]],
    const device uint8_t* sub_u4    [[buffer(4)]],
    const device int*     offsets   [[buffer(5)]],
    const device int*     order     [[buffer(6)]],
    device bfloat*        Y         [[buffer(7)]],
    constant FlSioqNaxArgs& a       [[buffer(8)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]]) {
    const uint exp_id = tgid.y;
    const uint col0 = tgid.x * 64u;
    if (exp_id >= a.num_experts || col0 >= a.n || a.k == 0u || (a.k & 127u) != 0u) return;

    const uint first = uint(offsets[exp_id]);
    const uint end   = (exp_id + 1u < a.num_experts) ? uint(offsets[exp_id + 1u]) : a.rows;
    if (first >= end || end > a.rows) return;
    const uint cnt = end - first;
    const uint live_cols = metal::min(64u, a.n - col0);
    const uint t = sg * 32u + lane;
    const uint r_loc = t >> 1u;
    const uint half_k = t & 1u;
    const uint tm = 32u * (sg >> 1u);
    const uint tn = 32u * (sg & 1u);
    const uint nb = a.k >> 7u;

    threadgroup int8_t tg_a[64 * 128];
    threadgroup int8_t tg_w[64 * 128];
    constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_acc, execution_simdgroup> op_acc;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    auto a0 = a_ten.template slice<128, 32>(0, int32_t(tm));
    auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
    auto acc = op_acc.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>,
        metal::remove_addrspace_t<decltype(b0)>,
        int32_t>();
    const uint cap = acc.get_capacity();

    const size_t w_row_base = size_t(exp_id) * size_t(a.n) + size_t(col0 + (r_loc < live_cols ? r_loc : 0u));
    const device uint8_t* wc_base = W_codes + w_row_base * size_t(a.k >> 1u) + half_k * 32u;
    const device uint8_t* ws_base = sub_u4 + w_row_base * size_t(a.k >> 5u) + half_k * 2u;
    const size_t exp_sup_base = size_t(exp_id) * size_t(a.n) + size_t(col0);

    for (uint row0 = 0u; row0 < cnt; row0 += 64u) {
        const uint live_rows = metal::min(64u, cnt - row0);
        FL_NAX_UNROLL
        for (uint e = 0u; e < cap; ++e) acc[e] = 0;

        const uint ar_src = first + row0 + (r_loc < live_rows ? r_loc : 0u);
        const device int8_t* a_base = A_i8 + size_t(ar_src) * size_t(a.k) + half_k * 64u;

        for (uint kb = 0u; kb < nb; ++kb) {
            threadgroup uint4* tga4 = (threadgroup uint4*)(tg_a + r_loc * 128u + half_k * 64u);
            if (r_loc < live_rows) {
                const device uint4* sa4 = (const device uint4*)(a_base + size_t(kb) * 128u);
                tga4[0] = sa4[0]; tga4[1] = sa4[1]; tga4[2] = sa4[2]; tga4[3] = sa4[3];
            } else {
                tga4[0] = uint4(0u); tga4[1] = uint4(0u); tga4[2] = uint4(0u); tga4[3] = uint4(0u);
            }
            threadgroup char4* tgw4 = (threadgroup char4*)(tg_w + r_loc * 128u + half_k * 64u);
            fl_nax_unpack_hsq4_g16_half(
                tgw4,
                (const device uint32_t*)(wc_base + size_t(kb) * 64u),
                ws_base + size_t(kb) * 4u,
                r_loc < live_cols);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
            auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
            op_acc.run(a_sl, b_sl, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        FL_NAX_UNROLL
        for (uint e = 0u; e < cap; ++e) {
            const auto idx = acc.get_multidimensional_index(e);
            const uint cc = tn + uint(idx[0]);
            const uint rr = tm + uint(idx[1]);
            if (cc < live_cols && rr < live_rows) {
                const uint sorted_r = first + row0 + rr;
                const uint dst_r = (a.has_order != 0u) ? uint(order[sorted_r]) : sorted_r;
                const float v = (float(acc[e]) * A_sc[sorted_r]) * float(super_f16[exp_sup_base + cc]);
                Y[ulong(dst_r) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(v);
            }
        }
    }
}
