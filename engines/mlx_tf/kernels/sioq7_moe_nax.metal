// Ergo-SiOQ v0.7 Metal 4.1 Hardware NAX Prefill Kernels (M >= 17):
//   1. sioq7_tfp6_moe_up_relu2_nax_i8_bf16_{16,32}:
//      Zero-LUT Pure-ALU TFP6 (hoisted decode params + unroll(disable)) -> threadgroup int8_t[128, 128]
//      + dynamic A8 X_rot -> Metal 4.1 int8_t x int8_t -> int32_t NAX matmul2d(BM, 128, 128) + FWHT-128 + sv + ReLU^2!
//   2. sioq7_dn_nax_{f32,sq_f32}_{16,32}:
//      Zero-LUT Q4_aff_g128 / Q3_aff_g128 (double-buffered hoisted sm_sc/sm_lo + 16-byte uint4 Q3 loads
//      + ZERO-BANK-CONFLICT contiguous [K=64, N=128] sm_b with transpose_right=false!)
//      -> Metal 4.1 bfloat x int8_t -> float NAX matmul2d(BM, 128, 64) + bias_acc + Output-FWHT-128 + fused SQ!
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define SIOQ7_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint SIOQ7_SEED = 0x9E375A5Au;
constant constexpr uint SIOQ7_MASK = 0x0003FFFFu;
constant constexpr uint SIOQ7_FLAG_HAS_SU = 1u << 0;
constant constexpr uint SIOQ7_FLAG_HAS_SV = 1u << 1;
constant constexpr uint SIOQ7_NO_VEC = 0xFFFFFFFFu;

constant uint SIOQ7_M0[4] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu };
constant uint SIOQ7_M1[4] = { 0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u };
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
    uint mode_flags;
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

struct Sioq7Tfp6LaneCfg {
    uint kS;
    uint W_c;
    uint fb;
    uint widx;
    uint widx_m1;
    uint widx1;
    uint off;
    uint win_sh;
    uint f1_idx;
    uint f1_sh;
    uint f2_idx;
    uint f2_sh;
    uint m0_0;
    uint m1_0;
    uint m0_1;
    uint m1_1;
    uint a_mul;
    uint b2;
    uint bias;
};

inline Sioq7Tfp6LaneCfg sioq7_make_lane_cfg(uint r2_dyn, ushort lane) {
    Sioq7Tfp6LaneCfg cfg;
    cfg.kS = ((r2_dyn & 1u) != 0u) ? 6u : 8u;
    cfg.W_c = ((r2_dyn & 1u) != 0u) ? 12u : 16u;
    cfg.fb = (r2_dyn - 3u) >> 1;
    uint b0 = (32u - 18u + cfg.kS) + (2u * cfg.kS) * uint(lane);
    cfg.widx = b0 >> 5;
    cfg.widx_m1 = (cfg.widx > 0u) ? (cfg.widx - 1u) : 0u;
    cfg.widx1 = min(cfg.widx, cfg.W_c - 1u);
    cfg.off = b0 & 31u;
    cfg.win_sh = 64u - 18u - cfg.kS;
    cfg.f1_idx = cfg.W_c + (uint(lane) >> 2);
    cfg.f1_sh = (uint(lane) & 3u) * 2u;
    cfg.f2_idx = cfg.W_c + (uint(lane) >> 1);
    cfg.f2_sh = (uint(lane) & 1u) * 4u;
    uint ph0 = (uint(lane) & 1u) << 1;
    cfg.m0_0 = SIOQ7_M0[ph0];
    cfg.m1_0 = SIOQ7_M1[ph0];
    cfg.m0_1 = SIOQ7_M0[ph0 + 1u];
    cfg.m1_1 = SIOQ7_M1[ph0 + 1u];
    cfg.a_mul = SIOQ7_A_MUL[r2_dyn];
    cfg.b2 = SIOQ7_B2_MUL[r2_dyn];
    cfg.bias = SIOQ7_BIAS_SWAR[r2_dyn];
    return cfg;
}

// Direct-to-NAX-Register TFP6 per-group4 descriptor (for execution_simdgroup RB[0..7]):
// Each lane decodes g0 = 4*n0 + (k0>>2) into RB[0..3] and g1 = g0+32 into RB[4..7]
// straight from 1 coalesced 32-lane raw load via simd_shuffle (ZERO tg.sm_b, ZERO bank conflicts!).
struct Sioq7Tfp6RegCfg {
    uint kS;
    uint W_c;
    uint fb;
    uint widx0;
    uint widx0_m1;
    uint widx0_1;
    uint off0;
    uint widx1;
    uint widx1_m1;
    uint widx1_1;
    uint off1;
    uint f_idx0;
    uint f_sh0;
    uint f_idx1;
    uint f_sh1;
    uint m0;
    uint m1;
    uint a_mul;
    uint b2;
    uint bias;
};

inline Sioq7Tfp6RegCfg sioq7_make_reg_cfg(uint r2_dyn, uint g0, uint g1) {
    Sioq7Tfp6RegCfg cfg;
    cfg.kS = ((r2_dyn & 1u) != 0u) ? 6u : 8u;
    cfg.W_c = ((r2_dyn & 1u) != 0u) ? 12u : 16u;
    cfg.fb = (r2_dyn - 3u) >> 1;

    uint b0 = 14u + cfg.kS * (g0 + 1u);
    cfg.widx0 = b0 >> 5;
    cfg.widx0_m1 = (cfg.widx0 > 0u) ? (cfg.widx0 - 1u) : 0u;
    cfg.widx0_1 = min(cfg.widx0, cfg.W_c - 1u);
    cfg.off0 = b0 & 31u;

    uint b1 = 14u + cfg.kS * (g1 + 1u);
    cfg.widx1 = b1 >> 5;
    cfg.widx1_m1 = (cfg.widx1 > 0u) ? (cfg.widx1 - 1u) : 0u;
    cfg.widx1_1 = min(cfg.widx1, cfg.W_c - 1u);
    cfg.off1 = b1 & 31u;

    if (cfg.fb == 1u) {
        cfg.f_idx0 = cfg.W_c + (g0 >> 3);
        cfg.f_sh0 = g0 & 7u;
        cfg.f_idx1 = cfg.W_c + (g1 >> 3);
        cfg.f_sh1 = g1 & 7u;
    } else if (cfg.fb == 2u) {
        cfg.f_idx0 = cfg.W_c + (g0 >> 2);
        cfg.f_sh0 = (g0 & 3u) * 2u;
        cfg.f_idx1 = cfg.W_c + (g1 >> 2);
        cfg.f_sh1 = (g1 & 3u) * 2u;
    } else if (cfg.fb == 3u) {
        cfg.f_idx0 = cfg.W_c + (g0 >> 3);
        cfg.f_sh0 = g0 & 7u;
        cfg.f_idx1 = cfg.W_c + (g1 >> 3);
        cfg.f_sh1 = g1 & 7u;
    } else {
        cfg.f_idx0 = cfg.W_c + (g0 >> 1);
        cfg.f_sh0 = (g0 & 1u) * 4u;
        cfg.f_idx1 = cfg.W_c + (g1 >> 1);
        cfg.f_sh1 = (g1 & 1u) * 4u;
    }

    uint ph = g0 & 3u;
    cfg.m0 = SIOQ7_M0[ph];
    cfg.m1 = SIOQ7_M1[ph];
    cfg.a_mul = SIOQ7_A_MUL[r2_dyn];
    cfg.b2 = SIOQ7_B2_MUL[r2_dyn];
    cfg.bias = SIOQ7_BIAS_SWAR[r2_dyn];
    return cfg;
}

inline void sioq7_tfp6_decode_reg_fb1(uint raw, Sioq7Tfp6RegCfg cfg, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint t0a = (cfg.widx0 == 0u) ? SIOQ7_SEED : simd_shuffle(raw, ushort(cfg.widx0_m1));
    uint t1a = simd_shuffle(raw, ushort(cfg.widx0_1));
    uint x0 = uint((((ulong(t0a) << 32) | ulong(t1a)) << cfg.off0) >> 46u) & SIOQ7_MASK;
    uint A0 = x0 * cfg.m0, B0 = sioq7_ror18_7(x0) * cfg.m1;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint fw0 = (simd_shuffle(raw, ushort(cfg.f_idx0)) >> cfg.f_sh0) & 0x01010101u;
    w0 = as_type<char4>((s0 + fw0 * cfg.b2 + cfg.bias) ^ 0x80808080u);

    uint t0b = simd_shuffle(raw, ushort(cfg.widx1_m1));
    uint t1b = simd_shuffle(raw, ushort(cfg.widx1_1));
    uint x1 = uint((((ulong(t0b) << 32) | ulong(t1b)) << cfg.off1) >> 46u) & SIOQ7_MASK;
    uint A1 = x1 * cfg.m0, B1 = sioq7_ror18_7(x1) * cfg.m1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    uint fw1 = (simd_shuffle(raw, ushort(cfg.f_idx1)) >> cfg.f_sh1) & 0x01010101u;
    w1 = as_type<char4>((s1 + fw1 * cfg.b2 + cfg.bias) ^ 0x80808080u);
}

inline void sioq7_tfp6_decode_reg_fb2(uint raw, Sioq7Tfp6RegCfg cfg, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint t0a = (cfg.widx0 == 0u) ? SIOQ7_SEED : simd_shuffle(raw, ushort(cfg.widx0_m1));
    uint t1a = simd_shuffle(raw, ushort(cfg.widx0_1));
    uint x0 = uint((((ulong(t0a) << 32) | ulong(t1a)) << cfg.off0) >> 46u) & SIOQ7_MASK;
    uint A0 = x0 * cfg.m0, B0 = sioq7_ror18_7(x0) * cfg.m1;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint fw0 = (simd_shuffle(raw, ushort(cfg.f_idx0)) >> cfg.f_sh0) & 0x03030303u;
    w0 = as_type<char4>((s0 * cfg.a_mul + fw0 * cfg.b2 + cfg.bias) ^ 0x80808080u);

    uint t0b = simd_shuffle(raw, ushort(cfg.widx1_m1));
    uint t1b = simd_shuffle(raw, ushort(cfg.widx1_1));
    uint x1 = uint((((ulong(t0b) << 32) | ulong(t1b)) << cfg.off1) >> 46u) & SIOQ7_MASK;
    uint A1 = x1 * cfg.m0, B1 = sioq7_ror18_7(x1) * cfg.m1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    uint fw1 = (simd_shuffle(raw, ushort(cfg.f_idx1)) >> cfg.f_sh1) & 0x03030303u;
    w1 = as_type<char4>((s1 * cfg.a_mul + fw1 * cfg.b2 + cfg.bias) ^ 0x80808080u);
}

inline void sioq7_tfp6_decode_reg_any(const device uint* w, Sioq7Tfp6RegCfg cfg, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint t0a = (cfg.widx0 == 0u) ? SIOQ7_SEED : w[cfg.widx0_m1];
    uint t1a = w[cfg.widx0_1];
    uint x0 = uint((((ulong(t0a) << 32) | ulong(t1a)) << cfg.off0) >> 46u) & SIOQ7_MASK;
    uint A0 = x0 * cfg.m0, B0 = sioq7_ror18_7(x0) * cfg.m1;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint u0 = s0 * cfg.a_mul;

    uint t0b = w[cfg.widx1_m1];
    uint t1b = w[cfg.widx1_1];
    uint x1 = uint((((ulong(t0b) << 32) | ulong(t1b)) << cfg.off1) >> 46u) & SIOQ7_MASK;
    uint A1 = x1 * cfg.m0, B1 = sioq7_ror18_7(x1) * cfg.m1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);
    uint u1 = s1 * cfg.a_mul;

    if (cfg.fb == 1u) {
        u0 += ((w[cfg.f_idx0] >> cfg.f_sh0) & 0x01010101u) * cfg.b2;
        u1 += ((w[cfg.f_idx1] >> cfg.f_sh1) & 0x01010101u) * cfg.b2;
    } else if (cfg.fb == 2u) {
        u0 += ((w[cfg.f_idx0] >> cfg.f_sh0) & 0x03030303u) * cfg.b2;
        u1 += ((w[cfg.f_idx1] >> cfg.f_sh1) & 0x03030303u) * cfg.b2;
    } else if (cfg.fb == 3u) {
        uint p0a = w[cfg.f_idx0] >> cfg.f_sh0, p1a = w[cfg.f_idx0 + 8u] >> cfg.f_sh0, p2a = w[cfg.f_idx0 + 16u] >> cfg.f_sh0;
        uint f0 = (p0a & 0x01010101u) | ((p1a & 0x01010101u) << 1) | ((p2a & 0x01010101u) << 2);
        uint p0b = w[cfg.f_idx1] >> cfg.f_sh1, p1b = w[cfg.f_idx1 + 8u] >> cfg.f_sh1, p2b = w[cfg.f_idx1 + 16u] >> cfg.f_sh1;
        uint f1 = (p0b & 0x01010101u) | ((p1b & 0x01010101u) << 1) | ((p2b & 0x01010101u) << 2);
        u0 += f0 * cfg.b2;
        u1 += f1 * cfg.b2;
    } else if (cfg.fb == 4u) {
        u0 += ((w[cfg.f_idx0] >> cfg.f_sh0) & 0x0F0F0F0Fu) * cfg.b2;
        u1 += ((w[cfg.f_idx1] >> cfg.f_sh1) & 0x0F0F0F0Fu) * cfg.b2;
    }
    w0 = as_type<char4>((u0 + cfg.bias) ^ 0x80808080u);
    w1 = as_type<char4>((u1 + cfg.bias) ^ 0x80808080u);
}

inline void sioq7_tfp6_decode_lane8_cfg(const device uint* w, Sioq7Tfp6LaneCfg cfg, ushort lane, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    uint t0w = (cfg.widx == 0u) ? SIOQ7_SEED : w[cfg.widx - 1u];
    uint t1w = w[min(cfg.widx, cfg.W_c - 1u)];
    uint win = uint((((ulong(t0w) << 32) | ulong(t1w)) << cfg.off) >> cfg.win_sh);
    uint x0  = (win >> cfg.kS) & SIOQ7_MASK;
    uint x1  = win & SIOQ7_MASK;

    uint A0 = x0 * cfg.m0_0, B0 = sioq7_ror18_7(x0) * cfg.m1_0;
    uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
    uint A1 = x1 * cfg.m0_1, B1 = sioq7_ror18_7(x1) * cfg.m1_1;
    uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);

    uint u0 = s0 * cfg.a_mul;
    uint u1 = s1 * cfg.a_mul;
    if (cfg.fb == 1u) {
        uint fw = w[cfg.W_c + (uint(lane) >> 2)] >> ((uint(lane) & 3u) * 2u);
        u0 += (fw & 0x01010101u) * cfg.b2;
        u1 += ((fw >> 1) & 0x01010101u) * cfg.b2;
    } else if (cfg.fb == 2u) {
        uint fw = w[cfg.W_c + (uint(lane) >> 1)] >> ((uint(lane) & 1u) * 4u);
        u0 += (fw & 0x03030303u) * cfg.b2;
        u1 += ((fw >> 2) & 0x03030303u) * cfg.b2;
    } else if (cfg.fb == 3u) {
        uint wi = uint(lane) >> 2, sh = (uint(lane) & 3u) * 2u;
        uint p0 = w[cfg.W_c + wi] >> sh, p1 = w[cfg.W_c + wi + 8u] >> sh, p2 = w[cfg.W_c + wi + 16u] >> sh;
        uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
        uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
        u0 += f0 * cfg.b2;
        u1 += f1 * cfg.b2;
    } else if (cfg.fb == 4u) {
        uint fw = w[cfg.W_c + uint(lane)];
        u0 += (fw & 0x0F0F0F0Fu) * cfg.b2;
        u1 += ((fw >> 4) & 0x0F0F0F0Fu) * cfg.b2;
    }
    w0 = as_type<char4>((u0 + cfg.bias) ^ 0x80808080u);
    w1 = as_type<char4>((u1 + cfg.bias) ^ 0x80808080u);
}

template <uint TILE_BM>
union Sioq7UpNaxTgT {
    int8_t sm_b[128 * 128];
    float  out[TILE_BM * 128u];
};

// ============================================================================
// 1. Metal 4.1 INT8 x INT8 -> INT32 NAX TFP6 up_proj + ReLU^2 (BM = 16 or 32)
// ============================================================================
template <uint TILE_BM>
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_impl(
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
    uint tw = 4u * r2;
    float unit = sioq7_unit_f32(r2);
    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & SIOQ7_FLAG_HAS_SU) != 0u) && (desc.su_off != SIOQ7_NO_VEC);
    bool has_sv = ((desc.flags & SIOQ7_FLAG_HAS_SV) != 0u) && (desc.sv_off != SIOQ7_NO_VEC);
    const device half* su_ptr = has_su ? (SU_SV + desc.su_off) : SU_SV;
    const device half* sv_ptr = has_sv ? (SU_SV + desc.sv_off) : SU_SV;
    Sioq7Tfp6LaneCfg lcfg = sioq7_make_lane_cfg(r2, lane);

    threadgroup Sioq7UpNaxTgT<TILE_BM> tg;
    threadgroup int8_t sm_a[TILE_BM * 128u];
    threadgroup float  sm_xsc[TILE_BM];
    threadgroup uint   sm_slots[TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = BUCKET_SLOTS[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mdesc = matmul2d_descriptor(int(TILE_BM), 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, int32_t(TILE_BM)));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));

    auto acc_coop = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    SIOQ7_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < TILE_BM; rl += 8u) {
            threadgroup int8_t* dst = sm_a + rl * 128u;
            if (rl < tl.nb) {
                uint src_row = sm_slots[rl] / P.top_k;
                const device bfloat* xr = X_IN + ulong(src_row) * P.orig_k;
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
                float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
                float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
                dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
                dst[lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
                dst[lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
                dst[lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
                if (lane == 0u) sm_xsc[rl] = sc;
            } else {
                dst[lane] = 0; dst[lane + 32u] = 0; dst[lane + 64u] = 0; dst[lane + 96u] = 0;
                if (lane == 0u) sm_xsc[rl] = 0.0f;
            }
        }

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        #pragma clang loop unroll(disable)
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            sioq7_tfp6_decode_lane8_cfg(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), lcfg, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, c_coop);

        float wsc = float(sc_row[bc]) * unit;
        SIOQ7_UNROLL
        for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                if (uint(idx[1]) < tl.nb) {
                    acc_coop[i] = fma(float(c_coop[i]), wsc * sm_xsc[uint(idx[1])], acc_coop[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, int32_t(TILE_BM)));
    acc_coop.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = tg.out + rl * 128u;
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

template [[host_name("sioq7_tfp6_moe_up_relu2_nax_i8_bf16")]]
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_impl<16u>(
    const device uint*, const device half*, const device half*, const device Sioq7UpDesc*,
    const device bfloat*, const device Sioq7MoeTile*, const device uint*, device bfloat*,
    constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template [[host_name("sioq7_tfp6_moe_up_relu2_nax_i8_bf16_32")]]
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_impl<32u>(
    const device uint*, const device half*, const device half*, const device Sioq7UpDesc*,
    const device bfloat*, const device Sioq7MoeTile*, const device uint*, device bfloat*,
    constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

// ============================================================================
// 1b. Multi-Subtile Metal 4.1 INT8 NAX TFP6 up_proj (BM = 64 or 128 = NSUB x 32)
//     Unpacks TFP6 into tg.sm_b[128*128] ONCE per bc block and reuses it across
//     up to NSUB 32-row sub-tiles -> 2x-4x less TFP6 unpack work on 1K-4K prefill!
//     Zero extra TGEM vs BM=32 (reuses sm_a[32*128] and union tg.out[32*128]).
// ============================================================================
template <uint NSUB>
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_mt_impl(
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
    constexpr uint TILE_BM = NSUB * 32u;
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb == 0u) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint tw = 4u * r2;
    float unit = sioq7_unit_f32(r2);
    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & SIOQ7_FLAG_HAS_SU) != 0u) && (desc.su_off != SIOQ7_NO_VEC);
    bool has_sv = ((desc.flags & SIOQ7_FLAG_HAS_SV) != 0u) && (desc.sv_off != SIOQ7_NO_VEC);
    const device half* su_ptr = has_su ? (SU_SV + desc.su_off) : SU_SV;
    const device half* sv_ptr = has_sv ? (SU_SV + desc.sv_off) : SU_SV;
    Sioq7Tfp6LaneCfg lcfg = sioq7_make_lane_cfg(r2, lane);

    threadgroup Sioq7UpNaxTgT<32u> tg;
    threadgroup int8_t sm_a[32u * 128u];
    threadgroup float  sm_xsc[32u];
    threadgroup uint   sm_slots[TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = BUCKET_SLOTS[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mdesc = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));

    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto acc2 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto acc3 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    SIOQ7_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        if (NSUB >= 2u) acc1[i] = 0.0f;
        if (NSUB >= 3u) acc2[i] = 0.0f;
        if (NSUB >= 4u) acc3[i] = 0.0f;
    }

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        float wsc = float(sc_row[bc]) * unit;

        // Unpack TFP6 weights ONCE into tg.sm_b for all NSUB sub-tiles!
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        #pragma clang loop unroll(disable)
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            sioq7_tfp6_decode_lane8_cfg(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), lcfg, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }

        SIOQ7_UNROLL
        for (uint sub = 0u; sub < NSUB; ++sub) {
            uint base_r = sub * 32u;
            if (base_r >= tl.nb) break;
            uint sub_nb = min(32u, tl.nb - base_r);
            for (uint rl = uint(sg); rl < 32u; rl += 8u) {
                threadgroup int8_t* dst = sm_a + rl * 128u;
                if (rl < sub_nb) {
                    uint src_row = sm_slots[base_r + rl] / P.top_k;
                    const device bfloat* xr = X_IN + ulong(src_row) * P.orig_k;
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
                    float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
                    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
                    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
                    dst[lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
                    dst[lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
                    dst[lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
                    if (lane == 0u) sm_xsc[rl] = sc;
                } else {
                    dst[lane] = 0; dst[lane + 32u] = 0; dst[lane + 64u] = 0; dst[lane + 96u] = 0;
                    if (lane == 0u) sm_xsc[rl] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
            op.run(tA, tB, c_coop);

            SIOQ7_UNROLL
            for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) {
                    auto idx = c_coop.get_multidimensional_index(i);
                    if (uint(idx[1]) < sub_nb) {
                        float sc_eff = wsc * sm_xsc[uint(idx[1])];
                        if (sub == 0u) acc0[i] = fma(float(c_coop[i]), sc_eff, acc0[i]);
                        else if (sub == 1u) acc1[i] = fma(float(c_coop[i]), sc_eff, acc1[i]);
                        else if (sub == 2u) acc2[i] = fma(float(c_coop[i]), sc_eff, acc2[i]);
                        else acc3[i] = fma(float(c_coop[i]), sc_eff, acc3[i]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, 32));
    SIOQ7_UNROLL
    for (uint sub = 0u; sub < NSUB; ++sub) {
        uint base_r = sub * 32u;
        if (base_r >= tl.nb) break;
        uint sub_nb = min(32u, tl.nb - base_r);
        if (sub == 0u) acc0.store(tOut);
        else if (sub == 1u) acc1.store(tOut);
        else if (sub == 2u) acc2.store(tOut);
        else acc3.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rl = uint(sg); rl < sub_nb; rl += 8u) {
            const threadgroup float* ys = tg.out + rl * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            sioq7_fwht128_simd4(v, lane);
            if (has_sv) {
                v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
            }
            v = max(v, float4(0.0f));
            v = v * v;
            device bfloat* dst = MOE_ACT + ulong(sm_slots[base_r + rl]) * P.orig_n;
            uint i0 = r0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
            if (i0 < P.orig_n) dst[i0] = bfloat(v.x);
            if (i1 < P.orig_n) dst[i1] = bfloat(v.y);
            if (i2 < P.orig_n) dst[i2] = bfloat(v.z);
            if (i3 < P.orig_n) dst[i3] = bfloat(v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("sioq7_tfp6_moe_up_relu2_nax_i8_bf16_64")]]
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_mt_impl<2u>(
    const device uint*, const device half*, const device half*, const device Sioq7UpDesc*,
    const device bfloat*, const device Sioq7MoeTile*, const device uint*, device bfloat*,
    constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template [[host_name("sioq7_tfp6_moe_up_relu2_nax_i8_bf16_128")]]
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_mt_impl<4u>(
    const device uint*, const device half*, const device half*, const device Sioq7UpDesc*,
    const device bfloat*, const device Sioq7MoeTile*, const device uint*, device bfloat*,
    constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

// ============================================================================
// 1c. Shared Sibling FWHT-128 Pre-Rotation (`Rapid-MLX #6081` pattern):
//     Computes su * X -> FWHT-128 -> A8 quant ONCE per (bucket_pos, bc) into
//     contiguous [n_bc][total_slots][128] int8_t + [n_bc][total_slots] float
//     scales inside idle ergo_expert_f32_buf -> eliminates 31/32 (97%) of
//     redundant X_IN reads, su loads, FWHT shuffles & A8 quant across 32 rb!
//     Grid: threadgroups(n_bc, total_slots, 1) of 32 threads (1 simdgroup).
// ============================================================================
kernel void sioq7_tfp6_pre_fwht_a8(
    const device half* SU_SV           [[buffer(0)]],
    const device Sioq7UpDesc* DESCS    [[buffer(1)]],
    const device bfloat* X_IN          [[buffer(2)]],
    const device uint* INDICES         [[buffer(3)]],
    const device uint* BUCKET_SLOTS    [[buffer(4)]],
    device int8_t* X_ROT_I8            [[buffer(5)]],
    device float* X_ROT_SC             [[buffer(6)]],
    constant Sioq7MoeParams& P         [[buffer(7)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x;
    uint bpos = gid.y;
    uint n_bc = P.k >> 7;
    uint total_slots = P.rows * P.top_k;
    if (bc >= n_bc || bpos >= total_slots) return;

    uint slot = BUCKET_SLOTS[bpos];
    uint src_row = slot / P.top_k;
    uint expert = INDICES[slot];
    Sioq7UpDesc desc = DESCS[expert];
    bool has_su = ((desc.flags & SIOQ7_FLAG_HAS_SU) != 0u) && (desc.su_off != SIOQ7_NO_VEC);

    uint c0 = bc * 128u;
    const device bfloat* xr = X_IN + ulong(src_row) * P.orig_k;
    uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
    float4 vx = float4(
        (i0 < P.orig_k) ? float(xr[i0]) : 0.0f,
        (i1 < P.orig_k) ? float(xr[i1]) : 0.0f,
        (i2 < P.orig_k) ? float(xr[i2]) : 0.0f,
        (i3 < P.orig_k) ? float(xr[i3]) : 0.0f
    );
    if (has_su) {
        const device half* su_ptr = SU_SV + desc.su_off + c0;
        vx *= float4(float(su_ptr[lane]), float(su_ptr[lane + 32u]), float(su_ptr[lane + 64u]), float(su_ptr[lane + 96u]));
    }
    sioq7_fwht128_simd4(vx, lane);
    float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    ulong dst_idx = ulong(bc) * ulong(total_slots) + ulong(bpos);
    device int8_t* dst = X_ROT_I8 + dst_idx * 128ul;
    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
    dst[lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
    dst[lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
    dst[lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
    if (lane == 0u) X_ROT_SC[dst_idx] = sc;
}

template <uint NSUB>
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_pre_mt_impl(
    const device uint* W               [[buffer(0)]],
    const device half* SCALES          [[buffer(1)]],
    const device half* SU_SV           [[buffer(2)]],
    const device Sioq7UpDesc* DESCS    [[buffer(3)]],
    const device int8_t* X_ROT_I8      [[buffer(4)]],
    const device float* X_ROT_SC       [[buffer(5)]],
    const device Sioq7MoeTile* TILES   [[buffer(6)]],
    const device uint* BUCKET_SLOTS    [[buffer(7)]],
    device bfloat* MOE_ACT             [[buffer(8)]],
    constant Sioq7MoeParams& P         [[buffer(9)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    constexpr uint TILE_BM = NSUB * 32u;
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb == 0u) return;

    Sioq7UpDesc desc = DESCS[tl.expert];
    uint r2 = desc.rate_x2;
    uint n_bc = P.k >> 7;
    uint tw = 4u * r2;
    float unit = sioq7_unit_f32(r2);
    uint total_slots = P.rows * P.top_k;
    ulong rb_stride = ulong(n_bc) * 256ul * ulong(r2);
    const device uint* W_rb = W + desc.word_off + ulong(rb) * rb_stride;
    const device half* sc_row = SCALES + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_sv = ((desc.flags & SIOQ7_FLAG_HAS_SV) != 0u) && (desc.sv_off != SIOQ7_NO_VEC);
    const device half* sv_ptr = has_sv ? (SU_SV + desc.sv_off) : SU_SV;
    // Fused Register-to-NAX TFP6 Prefill (`execution_simdgroup` per 16 output rows, K=32!):
    // - ZERO tg.sm_b (16 KiB TGEM gone, ZERO 16-way bank conflicts!)
    // - Stage sm_a[TILE_BM * 128] ONCE per bc inside the exact 16.000 KiB union with tg.out
    //   (eliminates 8x redundant device reads of X_ROT_I8 across the 8 simdgroups!)
    // - K=32 native M5 NAX INT8 tile (RB[0..7] = tc8=2p, RB[8..15] = tc8=2p+1 -> 2x fewer op.run calls!)
    // - Total TGEM = 16.000 KiB exact (2x occupancy per 32 KiB M5 core!)
    union Sioq7UpRegTg {
        int8_t sm_a[TILE_BM * 128u];
        float  out[32u * 128u];
    };
    threadgroup Sioq7UpRegTg tg;

    constexpr auto mdesc = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroup> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA0(tg.sm_a, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA1(tg.sm_a + ((NSUB >= 2u) ? (32u * 128u) : 0u), dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA2(tg.sm_a + ((NSUB >= 3u) ? (64u * 128u) : 0u), dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA3(tg.sm_a + ((NSUB >= 4u) ? (96u * 128u) : 0u), dextents<int32_t, 2>(128, 32));
    auto RB = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

    // Determine exact (k0, n0) owned by this lane in hardware K=32 RB[0..15] layout:
    // RB[0..3] = (k0..k0+3, n0), RB[4..7] = (k0..k0+3, n0+8)         [tc8 = 2*p]
    // RB[8..11] = (k0+16..k0+19, n0), RB[12..15] = (k0+16..k0+19, n0+8) [tc8 = 2*p+1]
    auto c_home = RB.get_multidimensional_index(ushort(0));
    uint k0_lane = uint(c_home[0]);
    uint n0_lane = uint(c_home[1]);
    uint g0 = n0_lane * 4u + (k0_lane >> 2);
    uint g1 = (n0_lane + 8u) * 4u + (k0_lane >> 2);
    Sioq7Tfp6RegCfg rcfg = sioq7_make_reg_cfg(r2, g0, g1);

    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, float>();
    auto acc2 = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, float>();
    auto acc3 = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, float>();
    auto c0   = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, int32_t>();
    auto c1   = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, int32_t>();
    auto c2   = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, int32_t>();
    auto c3   = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, int32_t>();
    SIOQ7_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        if (NSUB >= 2u) acc1[i] = 0.0f;
        if (NSUB >= 3u) acc2[i] = 0.0f;
        if (NSUB >= 4u) acc3[i] = 0.0f;
    }

    const bool bucket_act = ((P.mode_flags & 2u) != 0u);
    const ulong tc8_stride = 8ul * ulong(tw);
    const uint r_ld = uint(tid) >> 3;
    const uint c_ld = (uint(tid) & 7u) * 16u;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        float wsc = float(sc_row[bc]) * unit;
        ulong bc_base = ulong(bc) * ulong(total_slots) + ulong(tl.off);

        // Coalesced 128-bit load of X_ROT_I8 into tg.sm_a ONCE per bc (shared across all 8 simdgroups!)
        SIOQ7_UNROLL
        for (uint sub = 0u; sub < NSUB; ++sub) {
            uint row_l = sub * 32u + r_ld;
            int4 v = (row_l < tl.nb)
                ? *reinterpret_cast<const device int4*>(X_ROT_I8 + (bc_base + ulong(row_l)) * 128ul + c_ld)
                : int4(0);
            *reinterpret_cast<threadgroup int4*>(tg.sm_a + row_l * 128u + c_ld) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        SIOQ7_UNROLL for (ushort i = 0; i < c0.get_capacity(); ++i) {
            c0[i] = 0;
            if (NSUB >= 2u) c1[i] = 0;
            if (NSUB >= 3u) c2[i] = 0;
            if (NSUB >= 4u) c3[i] = 0;
        }

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        const device uint* w_sg = W_rb + blk_w + ulong(uint(sg)) * ulong(tw);
        if (rcfg.fb == 1u) {
            #pragma clang loop unroll(disable)
            for (uint p = 0u; p < 4u; ++p) {
                uint raw0 = (uint(lane) < tw) ? w_sg[(2u * p) * tc8_stride + lane] : 0u;
                uint raw1 = (uint(lane) < tw) ? w_sg[(2u * p + 1u) * tc8_stride + lane] : 0u;
                char4 w0, w1, w2, w3;
                sioq7_tfp6_decode_reg_fb1(raw0, rcfg, w0, w1);
                sioq7_tfp6_decode_reg_fb1(raw1, rcfg, w2, w3);
                RB[0]  = w0.x; RB[1]  = w0.y; RB[2]  = w0.z; RB[3]  = w0.w;
                RB[4]  = w1.x; RB[5]  = w1.y; RB[6]  = w1.z; RB[7]  = w1.w;
                RB[8]  = w2.x; RB[9]  = w2.y; RB[10] = w2.z; RB[11] = w2.w;
                RB[12] = w3.x; RB[13] = w3.y; RB[14] = w3.z; RB[15] = w3.w;
                int k_off = int(p * 32u);
                auto sl0 = tA0.slice(k_off, 0);
                op.run(sl0, RB, c0);
                if (NSUB >= 2u && tl.nb > 32u) { auto sl1 = tA1.slice(k_off, 0); op.run(sl1, RB, c1); }
                if (NSUB >= 3u && tl.nb > 64u) { auto sl2 = tA2.slice(k_off, 0); op.run(sl2, RB, c2); }
                if (NSUB >= 4u && tl.nb > 96u) { auto sl3 = tA3.slice(k_off, 0); op.run(sl3, RB, c3); }
            }
        } else if (rcfg.fb == 2u) {
            #pragma clang loop unroll(disable)
            for (uint p = 0u; p < 4u; ++p) {
                uint raw0 = (uint(lane) < tw) ? w_sg[(2u * p) * tc8_stride + lane] : 0u;
                uint raw1 = (uint(lane) < tw) ? w_sg[(2u * p + 1u) * tc8_stride + lane] : 0u;
                char4 w0, w1, w2, w3;
                sioq7_tfp6_decode_reg_fb2(raw0, rcfg, w0, w1);
                sioq7_tfp6_decode_reg_fb2(raw1, rcfg, w2, w3);
                RB[0]  = w0.x; RB[1]  = w0.y; RB[2]  = w0.z; RB[3]  = w0.w;
                RB[4]  = w1.x; RB[5]  = w1.y; RB[6]  = w1.z; RB[7]  = w1.w;
                RB[8]  = w2.x; RB[9]  = w2.y; RB[10] = w2.z; RB[11] = w2.w;
                RB[12] = w3.x; RB[13] = w3.y; RB[14] = w3.z; RB[15] = w3.w;
                int k_off = int(p * 32u);
                auto sl0 = tA0.slice(k_off, 0);
                op.run(sl0, RB, c0);
                if (NSUB >= 2u && tl.nb > 32u) { auto sl1 = tA1.slice(k_off, 0); op.run(sl1, RB, c1); }
                if (NSUB >= 3u && tl.nb > 64u) { auto sl2 = tA2.slice(k_off, 0); op.run(sl2, RB, c2); }
                if (NSUB >= 4u && tl.nb > 96u) { auto sl3 = tA3.slice(k_off, 0); op.run(sl3, RB, c3); }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (uint p = 0u; p < 4u; ++p) {
                char4 w0, w1, w2, w3;
                sioq7_tfp6_decode_reg_any(w_sg + (2u * p) * tc8_stride, rcfg, w0, w1);
                sioq7_tfp6_decode_reg_any(w_sg + (2u * p + 1u) * tc8_stride, rcfg, w2, w3);
                RB[0]  = w0.x; RB[1]  = w0.y; RB[2]  = w0.z; RB[3]  = w0.w;
                RB[4]  = w1.x; RB[5]  = w1.y; RB[6]  = w1.z; RB[7]  = w1.w;
                RB[8]  = w2.x; RB[9]  = w2.y; RB[10] = w2.z; RB[11] = w2.w;
                RB[12] = w3.x; RB[13] = w3.y; RB[14] = w3.z; RB[15] = w3.w;
                int k_off = int(p * 32u);
                auto sl0 = tA0.slice(k_off, 0);
                op.run(sl0, RB, c0);
                if (NSUB >= 2u && tl.nb > 32u) { auto sl1 = tA1.slice(k_off, 0); op.run(sl1, RB, c1); }
                if (NSUB >= 3u && tl.nb > 64u) { auto sl2 = tA2.slice(k_off, 0); op.run(sl2, RB, c2); }
                if (NSUB >= 4u && tl.nb > 96u) { auto sl3 = tA3.slice(k_off, 0); op.run(sl3, RB, c3); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale int32 accumulators into FP32 ONCE per bc=128 block!
        SIOQ7_UNROLL
        for (uint sub = 0u; sub < NSUB; ++sub) {
            uint base_r = sub * 32u;
            if (base_r >= tl.nb) break;
            uint sub_nb = min(32u, tl.nb - base_r);
            const device float* xsc_sub = X_ROT_SC + bc_base + ulong(base_r);
            uint last_r = 0xFFFFFFFFu;
            float last_sc = 0.0f;
            SIOQ7_UNROLL
            for (ushort i = 0; i < c0.get_capacity(); ++i) {
                if (c0.is_valid_element(i)) {
                    auto idx = c0.get_multidimensional_index(i);
                    uint r = uint(idx[1]);
                    if (r < sub_nb) {
                        if (r != last_r) {
                            last_r = r;
                            last_sc = wsc * xsc_sub[r];
                        }
                        if (sub == 0u) acc0[i] = fma(float(c0[i]), last_sc, acc0[i]);
                        else if (sub == 1u) acc1[i] = fma(float(c1[i]), last_sc, acc1[i]);
                        else if (sub == 2u) acc2[i] = fma(float(c2[i]), last_sc, acc2[i]);
                        else acc3[i] = fma(float(c3[i]), last_sc, acc3[i]);
                    }
                }
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, 32));
    auto tOut_sg = tOut.slice(int(sg) * 16, 0);
    SIOQ7_UNROLL
    for (uint sub = 0u; sub < NSUB; ++sub) {
        uint base_r = sub * 32u;
        if (base_r >= tl.nb) break;
        uint sub_nb = min(32u, tl.nb - base_r);
        if (sub == 0u) acc0.store(tOut_sg);
        else if (sub == 1u) acc1.store(tOut_sg);
        else if (sub == 2u) acc2.store(tOut_sg);
        else acc3.store(tOut_sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rl = uint(sg); rl < sub_nb; rl += 8u) {
            const threadgroup float* ys = tg.out + rl * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            sioq7_fwht128_simd4(v, lane);
            if (has_sv) {
                v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
            }
            v = max(v, float4(0.0f));
            v = v * v;
            uint dst_row = bucket_act ? (tl.off + base_r + rl) : BUCKET_SLOTS[tl.off + base_r + rl];
            device bfloat* dst = MOE_ACT + ulong(dst_row) * P.orig_n;
            uint i0 = r0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
            if (i0 < P.orig_n) dst[i0] = bfloat(v.x);
            if (i1 < P.orig_n) dst[i1] = bfloat(v.y);
            if (i2 < P.orig_n) dst[i2] = bfloat(v.z);
            if (i3 < P.orig_n) dst[i3] = bfloat(v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("sioq7_tfp6_moe_up_pre_nax_32")]]
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_pre_mt_impl<1u>(
    const device uint*, const device half*, const device half*, const device Sioq7UpDesc*,
    const device int8_t*, const device float*, const device Sioq7MoeTile*, const device uint*,
    device bfloat*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template [[host_name("sioq7_tfp6_moe_up_pre_nax_64")]]
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_pre_mt_impl<2u>(
    const device uint*, const device half*, const device half*, const device Sioq7UpDesc*,
    const device int8_t*, const device float*, const device Sioq7MoeTile*, const device uint*,
    device bfloat*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template [[host_name("sioq7_tfp6_moe_up_pre_nax_128")]]
kernel void sioq7_tfp6_moe_up_relu2_nax_i8_pre_mt_impl<4u>(
    const device uint*, const device half*, const device half*, const device Sioq7UpDesc*,
    const device int8_t*, const device float*, const device Sioq7MoeTile*, const device uint*,
    device bfloat*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template <uint TILE_BM>
union Sioq7DnNaxTgT {
    int8_t sm_b[64 * 128];          // 8 KiB, row-major [K=64, N=128] -> 0 bank conflicts!
    float  out[TILE_BM * 128u];     // 8 KiB (BM=16) or 16 KiB (BM=32)
};

// ============================================================================
// 2. Metal 4.1 BF16 x INT8 -> FP32 NAX SIOQ7DN1 down_proj Prefill (BM = 16 or 32)
//    - Double-buffered sm_sc/sm_lo eliminates 16x-32x redundant strided sb_base reads!
//    - Contiguous [K=64, N=128] sm_b + transpose_right=false eliminates 16-way TGEM bank conflicts!
//    - 16-byte uint4 loads for Q3 bitplanes!
// ============================================================================
template <uint TILE_BM, bool WRITE_SQ>
kernel void sioq7_dn_nax_impl(
    const device uchar* PAYLOAD        [[buffer(0)]],
    const device Sioq7DownDesc* DESCS  [[buffer(1)]],
    const device bfloat* MOE_ACT       [[buffer(2)]],
    const device Sioq7MoeTile* TILES   [[buffer(3)]],
    const device uint* BUCKET_SLOTS    [[buffer(4)]],
    device float* Y_OUT                [[buffer(5)]],
    device float* SQ_PARTIAL           [[buffer(6)]],
    constant Sioq7MoeParams& P         [[buffer(7)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint gb = gid.y;
    uint ng = P.n >> 7;
    if (gb >= ng) return;
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb == 0u) return;

    Sioq7DownDesc desc = DESCS[tl.expert];
    const device uchar* codes_base = PAYLOAD + desc.codes_off;
    const device uint* sb_base = reinterpret_cast<const device uint*>(PAYLOAD + desc.sb_off);
    uint n_kb = P.k >> 6;

    threadgroup Sioq7DnNaxTgT<TILE_BM> tg;
    threadgroup bfloat sm_a[TILE_BM * 64u];
    threadgroup float  sm_sc[2][64];
    threadgroup float  sm_lo[2][64];
    threadgroup float  sm_bias[TILE_BM];
    threadgroup uint   sm_slots[TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = BUCKET_SLOTS[tl.off + uint(tid)];
    if (uint(tid) < TILE_BM) sm_bias[tid] = 0.0f;
    if (n_kb > 0u && uint(tid) < 64u) {
        uint sb = sb_base[ulong(tid) * ng + gb];
        sm_sc[0][tid] = as_type<float>((sb & 0xFFFFu) << 16);
        sm_lo[0][tid] = as_type<float>(sb & 0xFFFF0000u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // transpose_right = false: tB is [K=64, N=128] contiguous in N -> 0-way TGEM bank conflicts!
    constexpr auto mdesc = matmul2d_descriptor(int(TILE_BM), 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(64, int32_t(TILE_BM)));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 64));

    auto acc_coop = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    SIOQ7_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    for (uint kb = 0u; kb < n_kb; ++kb) {
        uint k0 = kb * 64u;
        uint cur = kb & 1u;
        uint nxt = cur ^ 1u;

        float sc_a = sm_sc[cur][lane];
        float lo_a = sm_lo[cur][lane];
        float sc_b = sm_sc[cur][lane + 32u];
        float lo_b = sm_lo[cur][lane + 32u];
        for (uint rl = uint(sg); rl < TILE_BM; rl += 8u) {
            threadgroup bfloat* arow = sm_a + rl * 64u;
            if (rl < tl.nb) {
                const device bfloat* xr = MOE_ACT + ulong(sm_slots[rl]) * P.k + k0;
                float xa = float(xr[lane]);
                float xb = float(xr[lane + 32u]);
                arow[lane]       = bfloat(xa * sc_a);
                arow[lane + 32u] = bfloat(xb * sc_b);
                float bsum = simd_sum(fma(xa, lo_a, xb * lo_b));
                if (lane == 0u) sm_bias[rl] += bsum;
            } else {
                arow[lane] = bfloat(0.0f);
                arow[lane + 32u] = bfloat(0.0f);
            }
        }

        if (kb + 1u < n_kb && uint(tid) < 64u) {
            uint sb = sb_base[ulong((kb + 1u) * 64u + uint(tid)) * ng + gb];
            sm_sc[nxt][tid] = as_type<float>((sb & 0xFFFFu) << 16);
            sm_lo[nxt][tid] = as_type<float>(sb & 0xFFFF0000u);
        }

        if (desc.bits == 4u) {
            for (uint kk = uint(sg); kk < 64u; kk += 8u) {
                ulong grp_idx = ulong(k0 + kk) * ng + gb;
                const device ushort* c4 = reinterpret_cast<const device ushort*>(codes_base + grp_idx * 64ul);
                ushort cw = c4[lane];
                threadgroup int8_t* brow = tg.sm_b + kk * 128u;
                brow[uint(lane) +  0u] = int8_t(cw & 0xFu);
                brow[uint(lane) + 32u] = int8_t((cw >> 4u) & 0xFu);
                brow[uint(lane) + 64u] = int8_t((cw >> 8u) & 0xFu);
                brow[uint(lane) + 96u] = int8_t((cw >> 12u) & 0xFu);
            }
        } else {
            for (uint kk = uint(sg); kk < 64u; kk += 8u) {
                ulong grp_idx = ulong(k0 + kk) * ng + gb;
                const device uint4* c3 = reinterpret_cast<const device uint4*>(codes_base + grp_idx * 48ul);
                uint4 w0 = c3[0], w1 = c3[1], w2 = c3[2];
                threadgroup int8_t* brow = tg.sm_b + kk * 128u;
                brow[uint(lane) +  0u] = int8_t(((w0.x >> lane) & 1u) | (((w1.x >> lane) & 1u) << 1u) | (((w2.x >> lane) & 1u) << 2u));
                brow[uint(lane) + 32u] = int8_t(((w0.y >> lane) & 1u) | (((w1.y >> lane) & 1u) << 1u) | (((w2.y >> lane) & 1u) << 2u));
                brow[uint(lane) + 64u] = int8_t(((w0.z >> lane) & 1u) | (((w1.z >> lane) & 1u) << 1u) | (((w2.z >> lane) & 1u) << 2u));
                brow[uint(lane) + 96u] = int8_t(((w0.w >> lane) & 1u) | (((w1.w >> lane) & 1u) << 1u) | (((w2.w >> lane) & 1u) << 2u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, acc_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, int32_t(TILE_BM)));
    acc_coop.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = tg.out + rl * 128u;
        float b = sm_bias[rl];
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]) + float4(b);
        sioq7_fwht128_simd4(v, lane);
        uint s_idx = sm_slots[rl];
        device float* dst = Y_OUT + ulong(s_idx) * P.n + gb * 128u;
        dst[lane]       = v.x;
        dst[lane + 32u] = v.y;
        dst[lane + 64u] = v.z;
        dst[lane + 96u] = v.w;
        if (WRITE_SQ) {
            float sq_gb = simd_sum(fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w))));
            if (lane == 0u) SQ_PARTIAL[ulong(s_idx) * ng + gb] = sq_gb;
        }
    }
}

template [[host_name("sioq7_dn_nax_sq_f32")]]
kernel void sioq7_dn_nax_impl<16u, true>(
    const device uchar*, const device Sioq7DownDesc*, const device bfloat*, const device Sioq7MoeTile*,
    const device uint*, device float*, device float*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template [[host_name("sioq7_dn_nax_sq_f32_32")]]
kernel void sioq7_dn_nax_impl<32u, true>(
    const device uchar*, const device Sioq7DownDesc*, const device bfloat*, const device Sioq7MoeTile*,
    const device uint*, device float*, device float*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

// ============================================================================
// 2b. Multi-Subtile Metal 4.1 BF16 x INT8 NAX SIOQ7DN1 down_proj (BM = 64 or 128)
//     Unpacks Q4/Q3 SIOQ7DN1 into tg.sm_b[64*128] ONCE per kb block and reuses it
//     across up to NSUB 32-row sub-tiles -> 2x-4x less down_proj unpack work!
// ============================================================================
template <uint NSUB, bool WRITE_SQ>
kernel void sioq7_dn_nax_mt_impl(
    const device uchar* PAYLOAD        [[buffer(0)]],
    const device Sioq7DownDesc* DESCS  [[buffer(1)]],
    const device bfloat* MOE_ACT       [[buffer(2)]],
    const device Sioq7MoeTile* TILES   [[buffer(3)]],
    const device uint* BUCKET_SLOTS    [[buffer(4)]],
    device float* Y_OUT                [[buffer(5)]],
    device float* SQ_PARTIAL           [[buffer(6)]],
    constant Sioq7MoeParams& P         [[buffer(7)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    constexpr uint TILE_BM = NSUB * 32u;
    uint gb = gid.y;
    uint ng = P.n >> 7;
    if (gb >= ng) return;
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb == 0u) return;

    Sioq7DownDesc desc = DESCS[tl.expert];
    const device uchar* codes_base = PAYLOAD + desc.codes_off;
    const device uint* sb_base = reinterpret_cast<const device uint*>(PAYLOAD + desc.sb_off);
    uint n_kb = P.k >> 6;

    // Fused Register-to-NAX SIOQ7DN1 Prefill (`execution_simdgroup` per 16 output cols!):
    // - ZERO tg.sm_b (8 KiB TGEM gone! Q3/Q4 unpack directly into NAX RB[0..15] registers!)
    // - Total TGEM = 16.000 KiB union exact (2x occupancy per 32 KiB M5 core!)
    // - For NSUB==2 (BM=64): sm_a[64*64] (8 KiB) + sm_sc/sm_lo (1 KiB) = 9 KiB inside 16 KiB union -> 2x fewer barriers!
    constexpr uint SMA_ROWS = (NSUB == 2u) ? 64u : 32u;
    union Sioq7DnRegTg {
        struct {
            bfloat sm_a[SMA_ROWS * 64u];
            float  sm_sc[2][64];
            float  sm_lo[2][64];
        } k;
        float out[32u * 128u];
    };
    threadgroup Sioq7DnRegTg tg;
    if (n_kb > 0u && uint(tid) < 64u) {
        uint sb = sb_base[ulong(tid) * ng + gb];
        tg.k.sm_sc[0][tid] = as_type<float>((sb & 0xFFFFu) << 16);
        tg.k.sm_lo[0][tid] = as_type<float>(sb & 0xFFFF0000u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool bucket_act = ((P.mode_flags & 2u) != 0u);
    float bias_reg[NSUB][4];
    SIOQ7_UNROLL for (uint s = 0u; s < NSUB; ++s) {
        bias_reg[s][0] = 0.0f;
        bias_reg[s][1] = 0.0f;
        bias_reg[s][2] = 0.0f;
        bias_reg[s][3] = 0.0f;
    }

    constexpr auto mdesc = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroup> op;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA0(tg.k.sm_a, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA1(tg.k.sm_a + ((NSUB == 2u) ? (32u * 64u) : 0u), dextents<int32_t, 2>(64, 32));
    auto RB = op.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();

    // Exact (col_in_16, row_in_8) owned by this lane in hardware RB[0..15]:
    // RB[4*j + 0..3] = (sg*16 + c0..c0+3, k_half + r0 + j*8) for j=0..3!
    auto rb_home = RB.get_multidimensional_index(ushort(0));
    const uint c0_in16 = uint(rb_home[0]);
    const uint r0_in8  = uint(rb_home[1]);
    // Q3 bitplane addressing for sg's 16 cols (word_idx in 0..3, bit_off in 0..28 step 4)
    const uint q3_word = uint(sg) >> 1;
    const uint q3_sh   = ((uint(sg) & 1u) * 16u) + c0_in16;
    // Q4 nibble addressing for sg's 16 cols (nib_sh in {0,4,8,12}, c4_idx in 0..28 step 4)
    const uint q4_sh   = (uint(sg) >> 1) * 4u;
    const uint q4_idx  = ((uint(sg) & 1u) * 16u) + c0_in16;

    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, float>();
    auto acc2 = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, float>();
    auto acc3 = op.template get_destination_cooperative_tensor<decltype(tA0), remove_addrspace_t<decltype(RB)>, float>();
    SIOQ7_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        if (NSUB >= 2u) acc1[i] = 0.0f;
        if (NSUB >= 3u) acc2[i] = 0.0f;
        if (NSUB >= 4u) acc3[i] = 0.0f;
    }

    for (uint kb = 0u; kb < n_kb; ++kb) {
        uint k0 = kb * 64u;
        uint cur = kb & 1u;
        uint nxt = cur ^ 1u;
        float sc_a = tg.k.sm_sc[cur][lane];
        float lo_a = tg.k.sm_lo[cur][lane];
        float sc_b = tg.k.sm_sc[cur][lane + 32u];
        float lo_b = tg.k.sm_lo[cur][lane + 32u];

        if (kb + 1u < n_kb && uint(tid) < 64u) {
            uint sb = sb_base[ulong((kb + 1u) * 64u + uint(tid)) * ng + gb];
            tg.k.sm_sc[nxt][tid] = as_type<float>((sb & 0xFFFFu) << 16);
            tg.k.sm_lo[nxt][tid] = as_type<float>(sb & 0xFFFF0000u);
        }

        if (NSUB == 2u) {
            SIOQ7_UNROLL
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint base_r = sub * 32u;
                if (base_r >= tl.nb) break;
                uint sub_nb = min(32u, tl.nb - base_r);
                SIOQ7_UNROLL
                for (uint r_i = 0u; r_i < 4u; ++r_i) {
                    uint rl = uint(sg) + r_i * 8u;
                    threadgroup bfloat* arow = tg.k.sm_a + (base_r + rl) * 64u;
                    if (rl < sub_nb) {
                        uint src_row = bucket_act ? (tl.off + base_r + rl) : BUCKET_SLOTS[tl.off + base_r + rl];
                        const device bfloat* xr = MOE_ACT + ulong(src_row) * P.k + k0;
                        float xa = float(xr[lane]);
                        float xb = float(xr[lane + 32u]);
                        arow[lane]       = bfloat(xa * sc_a);
                        arow[lane + 32u] = bfloat(xb * sc_b);
                        bias_reg[sub][r_i] += simd_sum(fma(xa, lo_a, xb * lo_b));
                    } else {
                        arow[lane]       = bfloat(0.0f);
                        arow[lane + 32u] = bfloat(0.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Two K=32 halves: unpack Q4/Q3 straight into NAX RB registers & run both sub-tiles!
            SIOQ7_UNROLL
            for (uint kh = 0u; kh < 2u; ++kh) {
                uint k_half = k0 + kh * 32u;
                if (desc.bits == 4u) {
                    SIOQ7_UNROLL
                    for (uint j = 0u; j < 4u; ++j) {
                        ulong grp_idx = ulong(k_half + r0_in8 + j * 8u) * ng + gb;
                        const device ushort* c4 = reinterpret_cast<const device ushort*>(codes_base + grp_idx * 64ul) + q4_idx;
                        ushort4 cw = *reinterpret_cast<const device ushort4*>(c4);
                        RB[4u * j + 0u] = int8_t((cw.x >> q4_sh) & 0xFu);
                        RB[4u * j + 1u] = int8_t((cw.y >> q4_sh) & 0xFu);
                        RB[4u * j + 2u] = int8_t((cw.z >> q4_sh) & 0xFu);
                        RB[4u * j + 3u] = int8_t((cw.w >> q4_sh) & 0xFu);
                    }
                } else {
                    SIOQ7_UNROLL
                    for (uint j = 0u; j < 4u; ++j) {
                        ulong grp_idx = ulong(k_half + r0_in8 + j * 8u) * ng + gb;
                        const device uint* c3 = reinterpret_cast<const device uint*>(codes_base + grp_idx * 48ul);
                        uint b0 = (c3[q3_word]      >> q3_sh) & 0xFu;
                        uint b1 = (c3[4u + q3_word] >> q3_sh) & 0xFu;
                        uint b2 = (c3[8u + q3_word] >> q3_sh) & 0xFu;
                        RB[4u * j + 0u] = int8_t((b0 & 1u) | ((b1 & 1u) << 1u) | ((b2 & 1u) << 2u));
                        RB[4u * j + 1u] = int8_t(((b0 >> 1u) & 1u) | (((b1 >> 1u) & 1u) << 1u) | (((b2 >> 1u) & 1u) << 2u));
                        RB[4u * j + 2u] = int8_t(((b0 >> 2u) & 1u) | (((b1 >> 2u) & 1u) << 1u) | (((b2 >> 2u) & 1u) << 2u));
                        RB[4u * j + 3u] = int8_t(((b0 >> 3u) & 1u) | (((b1 >> 3u) & 1u) << 1u) | (((b2 >> 3u) & 1u) << 2u));
                    }
                }
                int k_sl = int(kh * 32u);
                auto sl0 = tA0.slice(k_sl, 0);
                op.run(sl0, RB, acc0);
                if (tl.nb > 32u) { auto sl1 = tA1.slice(k_sl, 0); op.run(sl1, RB, acc1); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // NSUB != 2 (e.g. BM=128): unpack both K=32 halves into RB0/RB1 ONCE per kb!
            auto RB1 = op.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();
            if (desc.bits == 4u) {
                SIOQ7_UNROLL
                for (uint j = 0u; j < 4u; ++j) {
                    ulong g0 = ulong(k0 + r0_in8 + j * 8u) * ng + gb;
                    ushort4 cw0 = *reinterpret_cast<const device ushort4*>(reinterpret_cast<const device ushort*>(codes_base + g0 * 64ul) + q4_idx);
                    RB[4u * j + 0u] = int8_t((cw0.x >> q4_sh) & 0xFu);
                    RB[4u * j + 1u] = int8_t((cw0.y >> q4_sh) & 0xFu);
                    RB[4u * j + 2u] = int8_t((cw0.z >> q4_sh) & 0xFu);
                    RB[4u * j + 3u] = int8_t((cw0.w >> q4_sh) & 0xFu);
                    ulong g1 = ulong(k0 + 32u + r0_in8 + j * 8u) * ng + gb;
                    ushort4 cw1 = *reinterpret_cast<const device ushort4*>(reinterpret_cast<const device ushort*>(codes_base + g1 * 64ul) + q4_idx);
                    RB1[4u * j + 0u] = int8_t((cw1.x >> q4_sh) & 0xFu);
                    RB1[4u * j + 1u] = int8_t((cw1.y >> q4_sh) & 0xFu);
                    RB1[4u * j + 2u] = int8_t((cw1.z >> q4_sh) & 0xFu);
                    RB1[4u * j + 3u] = int8_t((cw1.w >> q4_sh) & 0xFu);
                }
            } else {
                SIOQ7_UNROLL
                for (uint j = 0u; j < 4u; ++j) {
                    ulong g0 = ulong(k0 + r0_in8 + j * 8u) * ng + gb;
                    const device uint* c30 = reinterpret_cast<const device uint*>(codes_base + g0 * 48ul);
                    uint b0 = (c30[q3_word] >> q3_sh) & 0xFu, b1 = (c30[4u + q3_word] >> q3_sh) & 0xFu, b2 = (c30[8u + q3_word] >> q3_sh) & 0xFu;
                    RB[4u * j + 0u] = int8_t((b0 & 1u) | ((b1 & 1u) << 1u) | ((b2 & 1u) << 2u));
                    RB[4u * j + 1u] = int8_t(((b0 >> 1u) & 1u) | (((b1 >> 1u) & 1u) << 1u) | (((b2 >> 1u) & 1u) << 2u));
                    RB[4u * j + 2u] = int8_t(((b0 >> 2u) & 1u) | (((b1 >> 2u) & 1u) << 1u) | (((b2 >> 2u) & 1u) << 2u));
                    RB[4u * j + 3u] = int8_t(((b0 >> 3u) & 1u) | (((b1 >> 3u) & 1u) << 1u) | (((b2 >> 3u) & 1u) << 2u));
                    ulong g1 = ulong(k0 + 32u + r0_in8 + j * 8u) * ng + gb;
                    const device uint* c31 = reinterpret_cast<const device uint*>(codes_base + g1 * 48ul);
                    uint d0 = (c31[q3_word] >> q3_sh) & 0xFu, d1 = (c31[4u + q3_word] >> q3_sh) & 0xFu, d2 = (c31[8u + q3_word] >> q3_sh) & 0xFu;
                    RB1[4u * j + 0u] = int8_t((d0 & 1u) | ((d1 & 1u) << 1u) | ((d2 & 1u) << 2u));
                    RB1[4u * j + 1u] = int8_t(((d0 >> 1u) & 1u) | (((d1 >> 1u) & 1u) << 1u) | (((d2 >> 1u) & 1u) << 2u));
                    RB1[4u * j + 2u] = int8_t(((d0 >> 2u) & 1u) | (((d1 >> 2u) & 1u) << 1u) | (((d2 >> 2u) & 1u) << 2u));
                    RB1[4u * j + 3u] = int8_t(((d0 >> 3u) & 1u) | (((d1 >> 3u) & 1u) << 1u) | (((d2 >> 3u) & 1u) << 2u));
                }
            }
            SIOQ7_UNROLL
            for (uint sub = 0u; sub < NSUB; ++sub) {
                uint base_r = sub * 32u;
                if (base_r >= tl.nb) break;
                uint sub_nb = min(32u, tl.nb - base_r);
                SIOQ7_UNROLL
                for (uint r_i = 0u; r_i < 4u; ++r_i) {
                    uint rl = uint(sg) + r_i * 8u;
                    threadgroup bfloat* arow = tg.k.sm_a + rl * 64u;
                    if (rl < sub_nb) {
                        uint src_row = bucket_act ? (tl.off + base_r + rl) : BUCKET_SLOTS[tl.off + base_r + rl];
                        const device bfloat* xr = MOE_ACT + ulong(src_row) * P.k + k0;
                        float xa = float(xr[lane]);
                        float xb = float(xr[lane + 32u]);
                        arow[lane]       = bfloat(xa * sc_a);
                        arow[lane + 32u] = bfloat(xb * sc_b);
                        bias_reg[sub][r_i] += simd_sum(fma(xa, lo_a, xb * lo_b));
                    } else {
                        arow[lane]       = bfloat(0.0f);
                        arow[lane + 32u] = bfloat(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto sl0 = tA0.slice(0, 0);
                auto sl1 = tA0.slice(32, 0);
                if (sub == 0u) { op.run(sl0, RB, acc0); op.run(sl1, RB1, acc0); }
                else if (sub == 1u) { op.run(sl0, RB, acc1); op.run(sl1, RB1, acc1); }
                else if (sub == 2u) { op.run(sl0, RB, acc2); op.run(sl1, RB1, acc2); }
                else { op.run(sl0, RB, acc3); op.run(sl1, RB1, acc3); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, 32));
    auto tOut_sg = tOut.slice(int(sg) * 16, 0);
    SIOQ7_UNROLL
    for (uint sub = 0u; sub < NSUB; ++sub) {
        uint base_r = sub * 32u;
        if (base_r >= tl.nb) break;
        uint sub_nb = min(32u, tl.nb - base_r);
        if (sub == 0u) acc0.store(tOut_sg);
        else if (sub == 1u) acc1.store(tOut_sg);
        else if (sub == 2u) acc2.store(tOut_sg);
        else acc3.store(tOut_sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        SIOQ7_UNROLL
        for (uint r_i = 0u; r_i < 4u; ++r_i) {
            uint rl = uint(sg) + r_i * 8u;
            if (rl >= sub_nb) break;
            const threadgroup float* ys = tg.out + rl * 128u;
            float b = bias_reg[sub][r_i];
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]) + float4(b);
            sioq7_fwht128_simd4(v, lane);
            uint s_idx = BUCKET_SLOTS[tl.off + base_r + rl];
            device float* dst = Y_OUT + ulong(s_idx) * P.n + gb * 128u;
            dst[lane]       = v.x;
            dst[lane + 32u] = v.y;
            dst[lane + 64u] = v.z;
            dst[lane + 96u] = v.w;
            if (WRITE_SQ) {
                float sq_gb = simd_sum(fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w))));
                if (lane == 0u) SQ_PARTIAL[ulong(s_idx) * ng + gb] = sq_gb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("sioq7_dn_nax_sq_f32_64")]]
kernel void sioq7_dn_nax_mt_impl<2u, true>(
    const device uchar*, const device Sioq7DownDesc*, const device bfloat*, const device Sioq7MoeTile*,
    const device uint*, device float*, device float*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template [[host_name("sioq7_dn_nax_sq_f32_128")]]
kernel void sioq7_dn_nax_mt_impl<4u, true>(
    const device uchar*, const device Sioq7DownDesc*, const device bfloat*, const device Sioq7MoeTile*,
    const device uint*, device float*, device float*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

// ============================================================================
// 2c. SiOQ v0.8 Active-Neuron Zero-Skip + Metal 4.1 INT8 x INT8 -> INT32 NAX
//     SIOQ7DN1 down_proj Prefill (BM = 32, 64, 128; 0 GiB extra RAM, 0 repack!)
//     - Single pass loads MOE_ACT for all NSUB sub-tiles into compact int8_t
//       sm_a[NSUB][32*64], computes exact sm_bias, and builds 64-bit active mask.
//     - Skips entire kb=64 block when all rows are 0; skips device loads & unpack
//       for every inactive neuron kk (0 * int8 == 0 exact!).
//     - Runs 2x-throughput INT8 x INT8 -> INT32 NAX matmul2d with 4x fewer barriers!
// ============================================================================
template <uint NSUB, bool WRITE_SQ>
kernel void sioq7_dn_nax_i8_mt_impl(
    const device uchar* PAYLOAD        [[buffer(0)]],
    const device Sioq7DownDesc* DESCS  [[buffer(1)]],
    const device bfloat* MOE_ACT       [[buffer(2)]],
    const device Sioq7MoeTile* TILES   [[buffer(3)]],
    const device uint* BUCKET_SLOTS    [[buffer(4)]],
    device float* Y_OUT                [[buffer(5)]],
    device float* SQ_PARTIAL           [[buffer(6)]],
    constant Sioq7MoeParams& P         [[buffer(7)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    constexpr uint TILE_BM = NSUB * 32u;
    uint gb = gid.y;
    uint ng = P.n >> 7;
    if (gb >= ng) return;
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb == 0u) return;

    Sioq7DownDesc desc = DESCS[tl.expert];
    const device uchar* codes_base = PAYLOAD + desc.codes_off;
    const device uint* sb_base = reinterpret_cast<const device uint*>(PAYLOAD + desc.sb_off);
    uint n_kb = P.k >> 6;

    threadgroup Sioq7DnNaxTgT<32u> tg;
    threadgroup int8_t sm_a[NSUB][32u * 64u];
    threadgroup float  sm_asc[TILE_BM];
    threadgroup float  sm_sc[2][64];
    threadgroup float  sm_lo[2][64];
    threadgroup float  sm_bias[TILE_BM];
    threadgroup uint   sm_slots[TILE_BM];
    threadgroup atomic_uint tg_nz_lo[2];
    threadgroup atomic_uint tg_nz_hi[2];
    threadgroup atomic_uint tg_sub_mask[2];

    if (uint(tid) < tl.nb) sm_slots[tid] = BUCKET_SLOTS[tl.off + uint(tid)];
    if (uint(tid) < TILE_BM) {
        sm_bias[tid] = 0.0f;
        sm_asc[tid] = 0.0f;
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_nz_lo[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_nz_hi[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_sub_mask[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_nz_lo[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_nz_hi[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_sub_mask[1], 0u, memory_order_relaxed);
    }
    if (n_kb > 0u && uint(tid) < 64u) {
        uint sb = sb_base[ulong(tid) * ng + gb];
        sm_sc[0][tid] = as_type<float>((sb & 0xFFFFu) << 16);
        sm_lo[0][tid] = as_type<float>(sb & 0xFFFF0000u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mdesc = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA0(sm_a[0], dextents<int32_t, 2>(64, 32));

    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto acc2 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto acc3 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    SIOQ7_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        if (NSUB >= 2u) acc1[i] = 0.0f;
        if (NSUB >= 3u) acc2[i] = 0.0f;
        if (NSUB >= 4u) acc3[i] = 0.0f;
    }

    for (uint kb = 0u; kb < n_kb; ++kb) {
        uint k0 = kb * 64u;
        uint cur = kb & 1u;
        uint nxt = cur ^ 1u;

        float sc_a = sm_sc[cur][lane];
        float lo_a = sm_lo[cur][lane];
        float sc_b = sm_sc[cur][lane + 32u];
        float lo_b = sm_lo[cur][lane + 32u];

        if (kb + 1u < n_kb && uint(tid) < 64u) {
            uint sb = sb_base[ulong((kb + 1u) * 64u + uint(tid)) * ng + gb];
            sm_sc[nxt][tid] = as_type<float>((sb & 0xFFFFu) << 16);
            sm_lo[nxt][tid] = as_type<float>(sb & 0xFFFF0000u);
        }
        if (tid == 0u) {
            atomic_store_explicit(&tg_nz_lo[nxt], 0u, memory_order_relaxed);
            atomic_store_explicit(&tg_nz_hi[nxt], 0u, memory_order_relaxed);
            atomic_store_explicit(&tg_sub_mask[nxt], 0u, memory_order_relaxed);
        }

        bool any_lo = false;
        bool any_hi = false;
        uint local_sub_mask = 0u;

        SIOQ7_UNROLL
        for (uint sub = 0u; sub < NSUB; ++sub) {
            uint base_r = sub * 32u;
            if (base_r >= tl.nb) break;
            uint sub_nb = min(32u, tl.nb - base_r);
            for (uint rl = uint(sg); rl < 32u; rl += 8u) {
                threadgroup int8_t* arow = sm_a[sub] + rl * 64u;
                if (rl < sub_nb) {
                    uint r_idx = base_r + rl;
                    const device bfloat* xr = MOE_ACT + ulong(sm_slots[r_idx]) * P.k + k0;
                    float xa = float(xr[lane]);
                    float xb = float(xr[lane + 32u]);
                    float va = xa * sc_a;
                    float vb = xb * sc_b;
                    float bsum = simd_sum(fma(xa, lo_a, xb * lo_b));
                    if (lane == 0u) sm_bias[r_idx] += bsum;
                    float amax = simd_max(max(fabs(va), fabs(vb)));
                    if (amax > 0.0f) {
                        float asc = amax / 127.0f;
                        float inv_asc = 127.0f / amax;
                        int8_t qa = int8_t(clamp(rint(va * inv_asc), -127.0f, 127.0f));
                        int8_t qb = int8_t(clamp(rint(vb * inv_asc), -127.0f, 127.0f));
                        arow[lane]       = qa;
                        arow[lane + 32u] = qb;
                        if (lane == 0u) sm_asc[r_idx] = asc;
                        if (qa != 0) any_lo = true;
                        if (qb != 0) any_hi = true;
                        local_sub_mask |= (1u << sub);
                    } else {
                        arow[lane]       = 0;
                        arow[lane + 32u] = 0;
                        if (lane == 0u) sm_asc[r_idx] = 0.0f;
                    }
                } else {
                    arow[lane]       = 0;
                    arow[lane + 32u] = 0;
                }
            }
        }

        uint m_lo = simd_or(any_lo ? (1u << lane) : 0u);
        uint m_hi = simd_or(any_hi ? (1u << lane) : 0u);
        if (lane == 0u) {
            if (m_lo != 0u) atomic_fetch_or_explicit(&tg_nz_lo[cur], m_lo, memory_order_relaxed);
            if (m_hi != 0u) atomic_fetch_or_explicit(&tg_nz_hi[cur], m_hi, memory_order_relaxed);
            if (local_sub_mask != 0u) atomic_fetch_or_explicit(&tg_sub_mask[cur], local_sub_mask, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint nz_lo = atomic_load_explicit(&tg_nz_lo[cur], memory_order_relaxed);
        uint nz_hi = atomic_load_explicit(&tg_nz_hi[cur], memory_order_relaxed);
        uint sub_mask = atomic_load_explicit(&tg_sub_mask[cur], memory_order_relaxed);
        if ((nz_lo | nz_hi) == 0u || sub_mask == 0u) {
            continue;
        }

        // Unpack ONLY active neurons into tg.sm_b (inactive kk have sm_a==0 across all rows -> 0*b==0 exact!)
        if (desc.bits == 4u) {
            for (uint kk = uint(sg); kk < 64u; kk += 8u) {
                bool is_nz = ((kk < 32u) ? ((nz_lo >> kk) & 1u) : ((nz_hi >> (kk - 32u)) & 1u)) != 0u;
                if (!is_nz) continue;
                ulong grp_idx = ulong(k0 + kk) * ng + gb;
                const device ushort* c4 = reinterpret_cast<const device ushort*>(codes_base + grp_idx * 64ul);
                ushort cw = c4[lane];
                threadgroup int8_t* brow = tg.sm_b + kk * 128u;
                brow[uint(lane) +  0u] = int8_t(cw & 0xFu);
                brow[uint(lane) + 32u] = int8_t((cw >> 4u) & 0xFu);
                brow[uint(lane) + 64u] = int8_t((cw >> 8u) & 0xFu);
                brow[uint(lane) + 96u] = int8_t((cw >> 12u) & 0xFu);
            }
        } else {
            for (uint kk = uint(sg); kk < 64u; kk += 8u) {
                bool is_nz = ((kk < 32u) ? ((nz_lo >> kk) & 1u) : ((nz_hi >> (kk - 32u)) & 1u)) != 0u;
                if (!is_nz) continue;
                ulong grp_idx = ulong(k0 + kk) * ng + gb;
                const device uint4* c3 = reinterpret_cast<const device uint4*>(codes_base + grp_idx * 48ul);
                uint4 w0 = c3[0], w1 = c3[1], w2 = c3[2];
                threadgroup int8_t* brow = tg.sm_b + kk * 128u;
                brow[uint(lane) +  0u] = int8_t(((w0.x >> lane) & 1u) | (((w1.x >> lane) & 1u) << 1u) | (((w2.x >> lane) & 1u) << 2u));
                brow[uint(lane) + 32u] = int8_t(((w0.y >> lane) & 1u) | (((w1.y >> lane) & 1u) << 1u) | (((w2.y >> lane) & 1u) << 2u));
                brow[uint(lane) + 64u] = int8_t(((w0.z >> lane) & 1u) | (((w1.z >> lane) & 1u) << 1u) | (((w2.z >> lane) & 1u) << 2u));
                brow[uint(lane) + 96u] = int8_t(((w0.w >> lane) & 1u) | (((w1.w >> lane) & 1u) << 1u) | (((w2.w >> lane) & 1u) << 2u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        SIOQ7_UNROLL
        for (uint sub = 0u; sub < NSUB; ++sub) {
            if ((sub_mask & (1u << sub)) == 0u) continue;
            uint base_r = sub * 32u;
            uint sub_nb = min(32u, tl.nb - base_r);
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tAs(sm_a[sub], dextents<int32_t, 2>(64, 32));
            auto c_coop = op.template get_destination_cooperative_tensor<decltype(tAs), decltype(tB), int32_t>();
            op.run(tAs, tB, c_coop);
            SIOQ7_UNROLL
            for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
                if (c_coop.is_valid_element(i)) {
                    auto idx = c_coop.get_multidimensional_index(i);
                    if (uint(idx[1]) < sub_nb) {
                        float sc_eff = sm_asc[base_r + uint(idx[1])];
                        if (sub == 0u) acc0[i] = fma(float(c_coop[i]), sc_eff, acc0[i]);
                        else if (sub == 1u) acc1[i] = fma(float(c_coop[i]), sc_eff, acc1[i]);
                        else if (sub == 2u) acc2[i] = fma(float(c_coop[i]), sc_eff, acc2[i]);
                        else acc3[i] = fma(float(c_coop[i]), sc_eff, acc3[i]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, 32));
    SIOQ7_UNROLL
    for (uint sub = 0u; sub < NSUB; ++sub) {
        uint base_r = sub * 32u;
        if (base_r >= tl.nb) break;
        uint sub_nb = min(32u, tl.nb - base_r);
        if (sub == 0u) acc0.store(tOut);
        else if (sub == 1u) acc1.store(tOut);
        else if (sub == 2u) acc2.store(tOut);
        else acc3.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rl = uint(sg); rl < sub_nb; rl += 8u) {
            const threadgroup float* ys = tg.out + rl * 128u;
            float b = sm_bias[base_r + rl];
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]) + float4(b);
            sioq7_fwht128_simd4(v, lane);
            uint s_idx = sm_slots[base_r + rl];
            device float* dst = Y_OUT + ulong(s_idx) * P.n + gb * 128u;
            dst[lane]       = v.x;
            dst[lane + 32u] = v.y;
            dst[lane + 64u] = v.z;
            dst[lane + 96u] = v.w;
            if (WRITE_SQ) {
                float sq_gb = simd_sum(fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w))));
                if (lane == 0u) SQ_PARTIAL[ulong(s_idx) * ng + gb] = sq_gb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("sioq7_dn_nax_i8_sq_f32_32")]]
kernel void sioq7_dn_nax_i8_mt_impl<1u, true>(
    const device uchar*, const device Sioq7DownDesc*, const device bfloat*, const device Sioq7MoeTile*,
    const device uint*, device float*, device float*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template [[host_name("sioq7_dn_nax_i8_sq_f32_64")]]
kernel void sioq7_dn_nax_i8_mt_impl<2u, true>(
    const device uchar*, const device Sioq7DownDesc*, const device bfloat*, const device Sioq7MoeTile*,
    const device uint*, device float*, device float*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

template [[host_name("sioq7_dn_nax_i8_sq_f32_128")]]
kernel void sioq7_dn_nax_i8_mt_impl<4u, true>(
    const device uchar*, const device Sioq7DownDesc*, const device bfloat*, const device Sioq7MoeTile*,
    const device uint*, device float*, device float*, constant Sioq7MoeParams&, uint2, ushort, ushort, ushort);

// Legacy non-SQ entry point (buffer(6) = params) for unit tests and fallback
kernel void sioq7_dn_nax_f32(
    const device uchar* PAYLOAD        [[buffer(0)]],
    const device Sioq7DownDesc* DESCS  [[buffer(1)]],
    const device bfloat* MOE_ACT       [[buffer(2)]],
    const device Sioq7MoeTile* TILES   [[buffer(3)]],
    const device uint* BUCKET_SLOTS    [[buffer(4)]],
    device float* Y_OUT                [[buffer(5)]],
    constant Sioq7MoeParams& P         [[buffer(6)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint gb = gid.y;
    uint ng = P.n >> 7;
    if (gb >= ng) return;
    Sioq7MoeTile tl = TILES[gid.x];
    if (tl.nb == 0u) return;

    Sioq7DownDesc desc = DESCS[tl.expert];
    const device uchar* codes_base = PAYLOAD + desc.codes_off;
    const device uint* sb_base = reinterpret_cast<const device uint*>(PAYLOAD + desc.sb_off);
    uint n_kb = P.k >> 6;

    threadgroup Sioq7DnNaxTgT<16u> tg;
    threadgroup bfloat sm_a[16u * 64u];
    threadgroup float  sm_sc[2][64];
    threadgroup float  sm_lo[2][64];
    threadgroup float  sm_bias[16u];
    threadgroup uint   sm_slots[16u];
    if (uint(tid) < tl.nb) sm_slots[tid] = BUCKET_SLOTS[tl.off + uint(tid)];
    if (uint(tid) < 16u) sm_bias[tid] = 0.0f;
    if (n_kb > 0u && uint(tid) < 64u) {
        uint sb = sb_base[ulong(tid) * ng + gb];
        sm_sc[0][tid] = as_type<float>((sb & 0xFFFFu) << 16);
        sm_lo[0][tid] = as_type<float>(sb & 0xFFFF0000u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mdesc = matmul2d_descriptor(16, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 64));

    auto acc_coop = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    SIOQ7_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    for (uint kb = 0u; kb < n_kb; ++kb) {
        uint k0 = kb * 64u;
        uint cur = kb & 1u;
        uint nxt = cur ^ 1u;

        float sc_a = sm_sc[cur][lane];
        float lo_a = sm_lo[cur][lane];
        float sc_b = sm_sc[cur][lane + 32u];
        float lo_b = sm_lo[cur][lane + 32u];
        for (uint rl = uint(sg); rl < 16u; rl += 8u) {
            threadgroup bfloat* arow = sm_a + rl * 64u;
            if (rl < tl.nb) {
                const device bfloat* xr = MOE_ACT + ulong(sm_slots[rl]) * P.k + k0;
                float xa = float(xr[lane]);
                float xb = float(xr[lane + 32u]);
                arow[lane]       = bfloat(xa * sc_a);
                arow[lane + 32u] = bfloat(xb * sc_b);
                float bsum = simd_sum(fma(xa, lo_a, xb * lo_b));
                if (lane == 0u) sm_bias[rl] += bsum;
            } else {
                arow[lane] = bfloat(0.0f);
                arow[lane + 32u] = bfloat(0.0f);
            }
        }

        if (kb + 1u < n_kb && uint(tid) < 64u) {
            uint sb = sb_base[ulong((kb + 1u) * 64u + uint(tid)) * ng + gb];
            sm_sc[nxt][tid] = as_type<float>((sb & 0xFFFFu) << 16);
            sm_lo[nxt][tid] = as_type<float>(sb & 0xFFFF0000u);
        }

        if (desc.bits == 4u) {
            for (uint kk = uint(sg); kk < 64u; kk += 8u) {
                ulong grp_idx = ulong(k0 + kk) * ng + gb;
                const device ushort* c4 = reinterpret_cast<const device ushort*>(codes_base + grp_idx * 64ul);
                ushort cw = c4[lane];
                threadgroup int8_t* brow = tg.sm_b + kk * 128u;
                brow[uint(lane) +  0u] = int8_t(cw & 0xFu);
                brow[uint(lane) + 32u] = int8_t((cw >> 4u) & 0xFu);
                brow[uint(lane) + 64u] = int8_t((cw >> 8u) & 0xFu);
                brow[uint(lane) + 96u] = int8_t((cw >> 12u) & 0xFu);
            }
        } else {
            for (uint kk = uint(sg); kk < 64u; kk += 8u) {
                ulong grp_idx = ulong(k0 + kk) * ng + gb;
                const device uint4* c3 = reinterpret_cast<const device uint4*>(codes_base + grp_idx * 48ul);
                uint4 w0 = c3[0], w1 = c3[1], w2 = c3[2];
                threadgroup int8_t* brow = tg.sm_b + kk * 128u;
                brow[uint(lane) +  0u] = int8_t(((w0.x >> lane) & 1u) | (((w1.x >> lane) & 1u) << 1u) | (((w2.x >> lane) & 1u) << 2u));
                brow[uint(lane) + 32u] = int8_t(((w0.y >> lane) & 1u) | (((w1.y >> lane) & 1u) << 1u) | (((w2.y >> lane) & 1u) << 2u));
                brow[uint(lane) + 64u] = int8_t(((w0.z >> lane) & 1u) | (((w1.z >> lane) & 1u) << 1u) | (((w2.z >> lane) & 1u) << 2u));
                brow[uint(lane) + 96u] = int8_t(((w0.w >> lane) & 1u) | (((w1.w >> lane) & 1u) << 1u) | (((w2.w >> lane) & 1u) << 2u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, acc_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, 16));
    acc_coop.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = tg.out + rl * 128u;
        float b = sm_bias[rl];
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]) + float4(b);
        sioq7_fwht128_simd4(v, lane);
        device float* dst = Y_OUT + ulong(sm_slots[rl]) * P.n + gb * 128u;
        dst[lane]       = v.x;
        dst[lane + 32u] = v.y;
        dst[lane + 64u] = v.z;
        dst[lane + 96u] = v.w;
    }
}
