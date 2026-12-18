//! Zero-copy SiOQ v0.9.3 Family H (`HI8`, `HI6`, `HI4_ROW_U4`, `HI4_G128_U4`, `HSQ4_ROW_U2_G8`, `HSQ4_ROW_U4_G16`)
//! + selective `ROT_HWIDE` Metal dense linear engine for Qwen4.
//!
//! Maps optional `dense_sioq_hi.sioq` (`SIOQ0001` 16 KiB-aligned shard) via `mmap` ->
//! `MTLDevice.newBufferWithBytesNoCopy` (zero host copy, zero VRAM duplication) and dispatches
//! tagged `Model.Matrix` projections with exact bit-parity to `sioq/src/core/sioq_math.c`.
const std = @import("std");
const cfg = @import("config.zig");

pub const filename = "dense_sioq_hi.sioq";

const header_size: usize = 256;
const desc_size: usize = 256;
const magic_bytes = "SIOQ0001";

const tier_hi8: u32 = 17;
const tier_hsq4: u32 = 18;
const tier_hi6: u32 = 23;
const tier_hi4: u32 = 24;

const rot_none: u32 = 0;
const rot_h128: u32 = 1;
const rot_hwide: u32 = 2;

const scale_hsq4_row_u4_g16: u32 = 8;
const scale_hi_row_f16: u32 = 11;
const scale_hi_g128_f16: u32 = 12;
const scale_hi4_g128_u4: u32 = 13;
const scale_hsq4_row_u2_g8: u32 = 14;
const scale_hi4_row_u4: u32 = 15;

pub const Entry = struct {
    data_off: usize,
    scale_off: usize,
    rows: u32,
    cols: u32,
    tier: u32,
    scale_mode: u32,
    rotation: u32,
    rot_seed_right: u64,
    sign_off: usize = 0,
};

const RotArgs = extern struct {
    rows: u32,
    cols: u32,
    rot_width: u32,
    has_signs: u32,
};

const LinearArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    tier: u32,
    scale_mode: u32,
    ldy: u32 = 0,
    col_off: u32 = 0,
    pad2: u32 = 0,
};

pub const metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct HiRotArgs {
    \\  uint rows, cols, rot_width, has_signs;
    \\};
    \\
    \\struct HiLinearArgs {
    \\  uint rows, n, k, tier, scale_mode, ldy, col_off, pad2;
    \\};
    \\
    \\// Exact normalized Sylvester FWHT over `rot_width` in {128, 256, 512, 1024, 2048, 4096}.
    \\// 1 threadgroup (128 threads) per (row, rot_width-block). Matches sioq_rot_h128_1d / sioq_rot_hwide_1d!
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_rot_x(
    \\    const device bfloat* X     [[buffer(0)]],
    \\    const device float* signsR [[buffer(1)]],
    \\    device float* X_rot        [[buffer(2)]],
    \\    constant HiRotArgs& a      [[buffer(3)]],
    \\    uint2 tgid                 [[threadgroup_position_in_grid]],
    \\    uint tid                   [[thread_index_in_threadgroup]])
    \\{
    \\  const uint rw = a.rot_width;
    \\  const uint blk = tgid.x;
    \\  const uint row = tgid.y;
    \\  const uint c0 = blk * rw;
    \\  if (row >= a.rows || c0 >= a.cols) return;
    \\
    \\  const device bfloat* src = X + ulong(row) * ulong(a.cols) + c0;
    \\  device float* dst = X_rot + ulong(row) * ulong(a.cols) + c0;
    \\
    \\  if (rw <= 1u) {
    \\    for (uint i = tid; i < a.cols; i += 128u) {
    \\      dst[i] = float(src[i]);
    \\    }
    \\    return;
    \\  }
    \\
    \\  threadgroup float tg[4096];
    \\  const device float* sr = signsR + c0;
    \\  for (uint i = tid; i < rw; i += 128u) {
    \\    float v = float(src[i]);
    \\    tg[i] = (a.has_signs != 0u) ? (v * sr[i]) : v;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  const uint half_w = rw >> 1u;
    \\  for (uint len = 1u; len < rw; len <<= 1u) {
    \\    const uint mask = len - 1u;
    \\    for (uint p = tid; p < half_w; p += 128u) {
    \\      const uint g = p / len;
    \\      const uint o = p & mask;
    \\      const uint i0 = (g * (len << 1u)) + o;
    \\      const uint i1 = i0 + len;
    \\      const float x0 = tg[i0];
    \\      const float x1 = tg[i1];
    \\      tg[i0] = x0 + x1;
    \\      tg[i1] = x0 - x1;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  const float inv_sq = rsqrt(float(rw));
    \\  for (uint i = tid; i < rw; i += 128u) {
    \\    dst[i] = tg[i] * inv_sq;
    \\  }
    \\}
    \\
    \\// Precomputed 16x16 = 256-byte exact table for HSQ4-Gauss-G16 (0 multiplies, 0 branches, 0-ULP)
    \\constant char SIOQ_HSQ4_G16_TAB[256] = {
    \\    -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
    \\   -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
    \\   -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
    \\   -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
    \\   -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
    \\   -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
    \\   -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
    \\   -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
    \\   -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
    \\   -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
    \\   -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
    \\   -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
    \\  -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
    \\  -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
    \\  -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
    \\  -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
    \\};
    \\
    \\// Zero-alloca SSA-register Family H linear projection: HI8 (17), HSQ4 (18), HI6 (23), HI4 (24) -> BF16 Y[rows, N].
    \\// Batched up to BM=8 tokens per threadgroup: unpacks weights ONCE across 8 rows with identical
    \\// per-token FMA order (0-ULP bit-exact c=1 == c=N batch invariance!).
    \\template <uint RN>
    \\__attribute__((always_inline)) inline void q4_hi_accum_rn(
    \\    const device float* X_rot, ulong row0, uint K, uint k0, uint cnt,
    \\    float4 w4, bool is_row_sc, float sc_b, thread float4& al, thread float4& ah)
    \\{
    \\  #define Q4_HI_ACC_M(M, ACC) do { \
    \\    const float4 x4 = *(const device float4*)(X_rot + ulong(row0 + M) * ulong(K) + k0); \
    \\    const float d = dot(w4, x4); \
    \\    ACC = is_row_sc ? (ACC + d) : fma(d, sc_b, ACC); \
    \\  } while (0)
    \\  Q4_HI_ACC_M(0u, al.x);
    \\  if (RN >= 2u && 1u < cnt) Q4_HI_ACC_M(1u, al.y);
    \\  if (RN >= 4u && 2u < cnt) Q4_HI_ACC_M(2u, al.z);
    \\  if (RN >= 4u && 3u < cnt) Q4_HI_ACC_M(3u, al.w);
    \\  if (RN >= 8u && 4u < cnt) Q4_HI_ACC_M(4u, ah.x);
    \\  if (RN >= 8u && 5u < cnt) Q4_HI_ACC_M(5u, ah.y);
    \\  if (RN >= 8u && 6u < cnt) Q4_HI_ACC_M(6u, ah.z);
    \\  if (RN >= 8u && 7u < cnt) Q4_HI_ACC_M(7u, ah.w);
    \\  #undef Q4_HI_ACC_M
    \\}
    \\
    \\template <uint RN>
    \\__attribute__((always_inline)) inline void q4_hi_store_rn(
    \\    device bfloat* Y, ulong row0, uint ldy, uint col_off, uint out_r, uint cnt,
    \\    bool is_row_sc, float rsc, uint lane, float4 al, float4 ah)
    \\{
    \\  #define Q4_HI_ST_M(M, ACC) do { \
    \\    float sum = simd_sum(ACC); \
    \\    if (is_row_sc) sum *= rsc; \
    \\    if (lane == 0u) Y[ulong(row0 + M) * ulong(ldy) + ulong(col_off) + out_r] = bfloat(sum); \
    \\  } while (0)
    \\  Q4_HI_ST_M(0u, al.x);
    \\  if (RN >= 2u && 1u < cnt) Q4_HI_ST_M(1u, al.y);
    \\  if (RN >= 4u && 2u < cnt) Q4_HI_ST_M(2u, al.z);
    \\  if (RN >= 4u && 3u < cnt) Q4_HI_ST_M(3u, al.w);
    \\  if (RN >= 8u && 4u < cnt) Q4_HI_ST_M(4u, ah.x);
    \\  if (RN >= 8u && 5u < cnt) Q4_HI_ST_M(5u, ah.y);
    \\  if (RN >= 8u && 6u < cnt) Q4_HI_ST_M(6u, ah.z);
    \\  if (RN >= 8u && 7u < cnt) Q4_HI_ST_M(7u, ah.w);
    \\  #undef Q4_HI_ST_M
    \\}
    \\
    \\template <uint RN>
    \\__attribute__((always_inline)) inline void q4_hi_linear_rn(
    \\    const device float* X_rot,
    \\    const device uchar* W_data,
    \\    const device uchar* W_sc,
    \\    device bfloat* Y,
    \\    constant HiLinearArgs& a,
    \\    uint out_r, uint row0, uint cnt, uint lane)
    \\{
    \\  const uint K = a.k;
    \\  const uint k_blocks = K >> 7u;
    \\  const device half* super_f16 = (const device half*)W_sc;
    \\  float4 al = float4(0.0f), ah = float4(0.0f);
    \\
    \\  if (a.tier == 17u) {
    \\    const device char* w_row = ((const device char*)W_data) + ulong(out_r) * ulong(K);
    \\    const bool is_row_sc = (a.scale_mode == 11u);
    \\    for (uint b = 0u; b < k_blocks; ++b) {
    \\      const uint k0 = b * 128u + lane * 4u;
    \\      const float4 w4 = float4(*(const device char4*)(w_row + k0));
    \\      const float sc_b = is_row_sc ? 1.0f : float(super_f16[ulong(out_r) * ulong(k_blocks) + b]);
    \\      q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, is_row_sc, sc_b, al, ah);
    \\    }
    \\    const float rsc = is_row_sc ? float(super_f16[out_r]) : 1.0f;
    \\    q4_hi_store_rn<RN>(Y, row0, a.ldy, a.col_off, out_r, cnt, is_row_sc, rsc, lane, al, ah);
    \\  } else if (a.tier == 23u) {
    \\    const ulong lo_bytes = ulong(K >> 1u);
    \\    const ulong row_stride = lo_bytes + ulong(K >> 2u);
    \\    const device uchar* lo4 = W_data + ulong(out_r) * row_stride;
    \\    const device uchar* hi2 = lo4 + lo_bytes;
    \\    const bool is_row_sc = (a.scale_mode == 11u);
    \\    for (uint b = 0u; b < k_blocks; ++b) {
    \\      const uint k0 = b * 128u + lane * 4u;
    \\      const uint lo16 = uint(*(const device ushort*)(lo4 + (k0 >> 1u)));
    \\      const uchar h = hi2[k0 >> 2u];
    \\      const uint u0 = (lo16 & 0x0Fu) | ((uint(h >> 0u) & 3u) << 4u);
    \\      const uint u1 = ((lo16 >> 4u) & 0x0Fu) | ((uint(h >> 2u) & 3u) << 4u);
    \\      const uint u2 = ((lo16 >> 8u) & 0x0Fu) | ((uint(h >> 4u) & 3u) << 4u);
    \\      const uint u3 = ((lo16 >> 12u) & 0x0Fu) | ((uint(h >> 6u) & 3u) << 4u);
    \\      const float4 w4 = float4(
    \\          float(char(((u0 & 0x3Fu) << 2u) ^ 0x80u)),
    \\          float(char(((u1 & 0x3Fu) << 2u) ^ 0x80u)),
    \\          float(char(((u2 & 0x3Fu) << 2u) ^ 0x80u)),
    \\          float(char(((u3 & 0x3Fu) << 2u) ^ 0x80u)));
    \\      const float sc_b = is_row_sc ? 1.0f : float(super_f16[ulong(out_r) * ulong(k_blocks) + b]);
    \\      q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, is_row_sc, sc_b, al, ah);
    \\    }
    \\    const float rsc = is_row_sc ? float(super_f16[out_r]) : 1.0f;
    \\    q4_hi_store_rn<RN>(Y, row0, a.ldy, a.col_off, out_r, cnt, is_row_sc, rsc, lane, al, ah);
    \\  } else if (a.tier == 18u) {
    \\    const device uchar* sub_base = W_sc + ulong(a.n) * 2ul;
    \\    const device uchar* rcodes = W_data + ulong(out_r) * ulong(K >> 1u);
    \\    const device uchar* rsubs  = sub_base + ulong(out_r) * ulong(K >> 5u);
    \\    if (a.scale_mode == 14u) {
    \\      for (uint b = 0u; b < k_blocks; ++b) {
    \\        const uint k0 = b * 128u + lane * 4u;
    \\        const uint g8 = k0 >> 3u;
    \\        const uchar sp = rsubs[g8 >> 2u];
    \\        const uint cg = (uint(sp) >> ((g8 & 3u) * 2u)) & 3u;
    \\        const int mult = 2 * (4 - int(cg));
    \\        const uint lo16 = uint(*(const device ushort*)(rcodes + (k0 >> 1u)));
    \\        const float4 w4 = float4(
    \\            float((2 * int(lo16 & 0x0Fu) - 15) * mult),
    \\            float((2 * int((lo16 >> 4u) & 0x0Fu) - 15) * mult),
    \\            float((2 * int((lo16 >> 8u) & 0x0Fu) - 15) * mult),
    \\            float((2 * int((lo16 >> 12u) & 0x0Fu) - 15) * mult));
    \\        q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, true, 1.0f, al, ah);
    \\      }
    \\    } else {
    \\      for (uint b = 0u; b < k_blocks; ++b) {
    \\        const uint k0 = b * 128u + lane * 4u;
    \\        const uint sg = k0 >> 4u;
    \\        const uchar sb = rsubs[sg >> 1u];
    \\        const uint m_off = uint(((sg & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
    \\        const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
    \\        const uint lo16 = uint(*(const device ushort*)(rcodes + (k0 >> 1u)));
    \\        const float4 w4 = float4(
    \\            float(rl[lo16 & 0x0Fu]), float(rl[(lo16 >> 4u) & 0x0Fu]),
    \\            float(rl[(lo16 >> 8u) & 0x0Fu]), float(rl[(lo16 >> 12u) & 0x0Fu]));
    \\        q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, true, 1.0f, al, ah);
    \\      }
    \\    }
    \\    const float rsc = float(super_f16[out_r]);
    \\    q4_hi_store_rn<RN>(Y, row0, a.ldy, a.col_off, out_r, cnt, true, rsc, lane, al, ah);
    \\  } else {
    \\    const bool is_row_sc = (a.scale_mode == 15u);
    \\    const ulong sup_count = is_row_sc ? ulong(a.n) : (ulong(a.n) * ulong(k_blocks));
    \\    const device uchar* sub_base = W_sc + sup_count * 2ul;
    \\    const device uchar* rcodes = W_data + ulong(out_r) * ulong(K >> 1u);
    \\    const device uchar* rsubs  = sub_base + ulong(out_r) * ulong(K >> 5u);
    \\    for (uint b = 0u; b < k_blocks; ++b) {
    \\      const uint k0 = b * 128u + lane * 4u;
    \\      const uint sg = k0 >> 4u;
    \\      const uchar sb = rsubs[sg >> 1u];
    \\      const int mv = int(((sg & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) + 1;
    \\      const uint lo16 = uint(*(const device ushort*)(rcodes + (k0 >> 1u)));
    \\      const float4 w4 = float4(
    \\          float(clamp(int(lo16 & 0x0Fu) - 8, -7, 7) * mv),
    \\          float(clamp(int((lo16 >> 4u) & 0x0Fu) - 8, -7, 7) * mv),
    \\          float(clamp(int((lo16 >> 8u) & 0x0Fu) - 8, -7, 7) * mv),
    \\          float(clamp(int((lo16 >> 12u) & 0x0Fu) - 8, -7, 7) * mv));
    \\      const float sc_b = is_row_sc ? 1.0f : float(super_f16[ulong(out_r) * ulong(k_blocks) + b]);
    \\      q4_hi_accum_rn<RN>(X_rot, row0, K, k0, cnt, w4, is_row_sc, sc_b, al, ah);
    \\    }
    \\    const float rsc = is_row_sc ? float(super_f16[out_r]) : 1.0f;
    \\    q4_hi_store_rn<RN>(Y, row0, a.ldy, a.col_off, out_r, cnt, is_row_sc, rsc, lane, al, ah);
    \\  }
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_linear_bf16(
    \\    const device float* X_rot  [[buffer(0)]],
    \\    const device uchar* W_data [[buffer(1)]],
    \\    const device uchar* W_sc   [[buffer(2)]],
    \\    device bfloat* Y           [[buffer(3)]],
    \\    constant HiLinearArgs& a   [[buffer(4)]],
    \\    uint2 tgid                 [[threadgroup_position_in_grid]],
    \\    uint sgi                   [[simdgroup_index_in_threadgroup]],
    \\    uint lane                  [[thread_index_in_simdgroup]])
    \\{
    \\  const uint out_r = tgid.x * 4u + sgi;
    \\  const uint row0  = tgid.y * 8u;
    \\  if (out_r >= a.n || row0 >= a.rows) return;
    \\  const uint cnt = min(8u, a.rows - row0);
    \\  if (cnt == 1u) {
    \\    q4_hi_linear_rn<1u>(X_rot, W_data, W_sc, Y, a, out_r, row0, cnt, lane);
    \\  } else if (cnt <= 2u) {
    \\    q4_hi_linear_rn<2u>(X_rot, W_data, W_sc, Y, a, out_r, row0, cnt, lane);
    \\  } else if (cnt <= 4u) {
    \\    q4_hi_linear_rn<4u>(X_rot, W_data, W_sc, Y, a, out_r, row0, cnt, lane);
    \\  } else {
    \\    q4_hi_linear_rn<8u>(X_rot, W_data, W_sc, Y, a, out_r, row0, cnt, lane);
    \\  }
    \\}
;

const nax_metal_source =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\
    \\#define Q4_HI_UNROLL _Pragma("clang loop unroll(full)")
    \\
    \\struct HiRotArgs {
    \\  uint rows, cols, rot_width, has_signs;
    \\};
    \\
    \\struct HiLinearArgs {
    \\  uint rows, n, k, tier, scale_mode, ldy, col_off, pad2;
    \\};
    \\
    \\constant int8_t SIOQ_NAX_HSQ4_G16_TAB[256] = {
    \\    -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
    \\   -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
    \\   -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
    \\   -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
    \\   -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
    \\   -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
    \\   -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
    \\   -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
    \\   -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
    \\   -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
    \\   -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
    \\   -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
    \\  -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
    \\  -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
    \\  -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
    \\  -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
    \\};
    \\
    \\// Single-pass FWHT (NONE / H128 / HWIDE) + per-row INT8 activation quantization for Direct-NAX GEMM.
    \\// Grid: (rows, 1, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_rot_quant_a8(
    \\    const device bfloat* X     [[buffer(0)]],
    \\    const device float* signsR [[buffer(1)]],
    \\    device int8_t*       A_i8  [[buffer(2)]],
    \\    device float*        A_sc  [[buffer(3)]],
    \\    constant HiRotArgs&  a     [[buffer(4)]],
    \\    uint                 row   [[threadgroup_position_in_grid]],
    \\    uint                 tid   [[thread_index_in_threadgroup]])
    \\{
    \\  if (row >= a.rows) return;
    \\  const uint K = a.cols;
    \\  const uint rw = a.rot_width;
    \\  const device bfloat* src = X + ulong(row) * ulong(K);
    \\  device int8_t* dst = A_i8 + ulong(row) * ulong(K);
    \\
    \\  threadgroup float tg[4096];
    \\  threadgroup float sg_max[4];
    \\  float local_max = 0.0f;
    \\
    \\  if (rw <= 1u) {
    \\    for (uint i = tid; i < K; i += 128u) {
    \\      local_max = metal::max(local_max, metal::fabs(float(src[i])));
    \\    }
    \\    const float sm = simd_max(local_max);
    \\    if ((tid & 31u) == 0u) sg_max[tid >> 5u] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    \\    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\    if (tid == 0u) A_sc[row] = sc;
    \\    for (uint i = tid; i < K; i += 128u) {
    \\      dst[i] = int8_t(metal::clamp(metal::rint(float(src[i]) * inv_sc), -127.0f, 127.0f));
    \\    }
    \\    return;
    \\  }
    \\
    \\  if (K <= 4096u) {
    \\    const uint nblk = K / rw;
    \\    const float inv_sq = rsqrt(float(rw));
    \\    for (uint b = 0u; b < nblk; ++b) {
    \\      const uint c0 = b * rw;
    \\      for (uint i = tid; i < rw; i += 128u) {
    \\        float v = float(src[c0 + i]);
    \\        tg[c0 + i] = (a.has_signs != 0u) ? (v * signsR[c0 + i]) : v;
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      const uint half_w = rw >> 1u;
    \\      for (uint len = 1u; len < rw; len <<= 1u) {
    \\        const uint mask = len - 1u;
    \\        for (uint p = tid; p < half_w; p += 128u) {
    \\          const uint g = p / len;
    \\          const uint o = p & mask;
    \\          const uint i0 = c0 + (g * (len << 1u)) + o;
    \\          const uint i1 = i0 + len;
    \\          const float x0 = tg[i0];
    \\          const float x1 = tg[i1];
    \\          tg[i0] = x0 + x1;
    \\          tg[i1] = x0 - x1;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\      for (uint i = tid; i < rw; i += 128u) {
    \\        const float v = tg[c0 + i] * inv_sq;
    \\        tg[c0 + i] = v;
    \\        local_max = metal::max(local_max, metal::fabs(v));
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    const float sm = simd_max(local_max);
    \\    if ((tid & 31u) == 0u) sg_max[tid >> 5u] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    \\    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\    if (tid == 0u) A_sc[row] = sc;
    \\    for (uint i = tid; i < K; i += 128u) {
    \\      dst[i] = int8_t(metal::clamp(metal::rint(tg[i] * inv_sc), -127.0f, 127.0f));
    \\    }
    \\  } else {
    \\    const uint nblk = K / rw;
    \\    const float inv_sq = rsqrt(float(rw));
    \\    for (uint pass = 0u; pass < 2u; ++pass) {
    \\      float inv_sc = 0.0f;
    \\      if (pass == 1u) {
    \\        const float sm = simd_max(local_max);
    \\        if ((tid & 31u) == 0u) sg_max[tid >> 5u] = sm;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    \\        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\        inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\        if (tid == 0u) A_sc[row] = sc;
    \\      }
    \\      for (uint b = 0u; b < nblk; ++b) {
    \\        const uint c0 = b * rw;
    \\        for (uint i = tid; i < rw; i += 128u) {
    \\          float v = float(src[c0 + i]);
    \\          tg[i] = (a.has_signs != 0u) ? (v * signsR[c0 + i]) : v;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const uint half_w = rw >> 1u;
    \\        for (uint len = 1u; len < rw; len <<= 1u) {
    \\          const uint mask = len - 1u;
    \\          for (uint p = tid; p < half_w; p += 128u) {
    \\            const uint g = p / len;
    \\            const uint o = p & mask;
    \\            const uint i0 = (g * (len << 1u)) + o;
    \\            const uint i1 = i0 + len;
    \\            const float x0 = tg[i0];
    \\            const float x1 = tg[i1];
    \\            tg[i0] = x0 + x1;
    \\            tg[i1] = x0 - x1;
    \\          }
    \\          threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\        if (pass == 0u) {
    \\          for (uint i = tid; i < rw; i += 128u) {
    \\            local_max = metal::max(local_max, metal::fabs(tg[i] * inv_sq));
    \\          }
    \\        } else {
    \\          for (uint i = tid; i < rw; i += 128u) {
    \\            dst[c0 + i] = int8_t(metal::clamp(metal::rint((tg[i] * inv_sq) * inv_sc), -127.0f, 127.0f));
    \\          }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\// Direct-NAX HI8 (HI_ROW_F16 / HI_G128_F16) 32x64 (4 SGs = 128 threads, 8 KB TG SRAM, zero reg spill) -> BF16 Y
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_nax_hi8(
    \\    const device int8_t* A_i8   [[buffer(0)]],
    \\    const device float*  A_sc   [[buffer(1)]],
    \\    const device int8_t* W_data [[buffer(2)]],
    \\    const device half*   W_sc   [[buffer(3)]],
    \\    device bfloat*       Y      [[buffer(4)]],
    \\    constant HiLinearArgs& a    [[buffer(5)]],
    \\    uint2 tgid                  [[threadgroup_position_in_grid]],
    \\    uint  sg                    [[simdgroup_index_in_threadgroup]],
    \\    uint  lane                  [[thread_index_in_simdgroup]])
    \\{
    \\  const uint col0 = tgid.x * 64u;
    \\  const uint row0 = tgid.y * 32u;
    \\  if (row0 >= a.rows || col0 >= a.n) return;
    \\  const uint live_rows = metal::min(32u, a.rows - row0);
    \\  const uint live_cols = metal::min(64u, a.n - col0);
    \\  const uint t = sg * 32u + lane;
    \\  const uint r_loc = t >> 1u;
    \\  const uint half_k = t & 1u;
    \\  const uint tm = 16u * (sg >> 1u);
    \\  const uint tn = 32u * (sg & 1u);
    \\  const uint nb = a.k >> 7u;
    \\  const bool w_per_blk = (a.scale_mode == 12u);
    \\
    \\  threadgroup int8_t tg_w[64 * 128];
    \\  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape_mul, execution_simdgroup> op_mul;
    \\  matmul2d<shape_acc, execution_simdgroup> op_acc;
    \\
    \\  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev((device int8_t*)A_i8, dextents<int32_t, 2>(int32_t(a.k), int32_t(a.rows)));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    \\  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
    \\  auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
    \\  auto blk_acc = op_mul.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, int32_t>();
    \\  const uint cap = blk_acc.get_capacity();
    \\  float f_acc[16];
    \\  ushort rr_loc[16];
    \\  ushort cc_loc[16];
    \\  Q4_HI_UNROLL
    \\  for (uint e = 0u; e < 16u; ++e) {
    \\    f_acc[e] = 0.0f;
    \\    if (e < cap) {
    \\      blk_acc[e] = 0;
    \\      const auto idx = blk_acc.get_multidimensional_index(e);
    \\      cc_loc[e] = ushort(idx[0]);
    \\      rr_loc[e] = ushort(idx[1]);
    \\    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
    \\  }
    \\
    \\  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
    \\  const device int8_t* w_row = W_data + size_t(wr_src) * a.k;
    \\  const bool ws_valid = (tn + lane < live_cols);
    \\  const device half* ws_lane_ptr = (w_per_blk && ws_valid) ? (W_sc + size_t(col0 + tn + lane) * nb) : nullptr;
    \\
    \\  for (uint kb = 0u; kb < nb; ++kb) {
    \\    threadgroup uint4* dst16 = (threadgroup uint4*)(tg_w + r_loc * 128u + half_k * 64u);
    \\    const device uint4* src16 = (const device uint4*)(w_row + size_t(kb) * 128u + half_k * 64u);
    \\    dst16[0] = src16[0]; dst16[1] = src16[1]; dst16[2] = src16[2]; dst16[3] = src16[3];
    \\    const float ws_lane = (w_per_blk && ws_valid) ? float(ws_lane_ptr[kb]) : 0.0f;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
    \\    auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
    \\    if (w_per_blk) {
    \\      op_mul.run(a_sl, b_sl, blk_acc);
    \\      Q4_HI_UNROLL
    \\      for (uint e = 0u; e < 16u; ++e) {
    \\        if (e < cap) f_acc[e] = fma(float(blk_acc[e]), simd_shuffle(ws_lane, cc_loc[e]), f_acc[e]);
    \\      }
    \\    } else {
    \\      op_acc.run(a_sl, b_sl, blk_acc);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  Q4_HI_UNROLL
    \\  for (uint e = 0u; e < 16u; ++e) {
    \\    if (e < cap) {
    \\      const uint cc = tn + uint(cc_loc[e]);
    \\      const uint rr = tm + uint(rr_loc[e]);
    \\      if (cc < live_cols && rr < live_rows) {
    \\        float v = w_per_blk ? (f_acc[e] * A_sc[row0 + rr]) : ((float(blk_acc[e]) * A_sc[row0 + rr]) * float(W_sc[col0 + cc]));
    \\        Y[ulong(row0 + rr) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(v);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\// Direct-NAX HI6 (HI_ROW_F16 / HI_G128_F16) 32x64 (4 SGs = 128 threads, 8 KB TG SRAM, zero reg spill) -> BF16 Y
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_nax_hi6(
    \\    const device int8_t*  A_i8   [[buffer(0)]],
    \\    const device float*   A_sc   [[buffer(1)]],
    \\    const device uint8_t* W_data [[buffer(2)]],
    \\    const device half*    W_sc   [[buffer(3)]],
    \\    device bfloat*        Y      [[buffer(4)]],
    \\    constant HiLinearArgs& a     [[buffer(5)]],
    \\    uint2 tgid                   [[threadgroup_position_in_grid]],
    \\    uint  sg                     [[simdgroup_index_in_threadgroup]],
    \\    uint  lane                   [[thread_index_in_simdgroup]])
    \\{
    \\  const uint col0 = tgid.x * 64u;
    \\  const uint row0 = tgid.y * 32u;
    \\  if (row0 >= a.rows || col0 >= a.n) return;
    \\  const uint live_rows = metal::min(32u, a.rows - row0);
    \\  const uint live_cols = metal::min(64u, a.n - col0);
    \\  const uint t = sg * 32u + lane;
    \\  const uint r_loc = t >> 1u;
    \\  const uint half_k = t & 1u;
    \\  const uint tm = 16u * (sg >> 1u);
    \\  const uint tn = 32u * (sg & 1u);
    \\  const uint nb = a.k >> 7u;
    \\  const size_t lo_bytes = size_t(a.k >> 1u);
    \\  const size_t row_stride = lo_bytes + size_t(a.k >> 2u);
    \\  const bool w_per_blk = (a.scale_mode == 12u);
    \\
    \\  threadgroup int8_t tg_w[64 * 128];
    \\  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape_mul, execution_simdgroup> op_mul;
    \\  matmul2d<shape_acc, execution_simdgroup> op_acc;
    \\
    \\  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev((device int8_t*)A_i8, dextents<int32_t, 2>(int32_t(a.k), int32_t(a.rows)));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
    \\  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
    \\  auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
    \\  auto blk_acc = op_mul.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, int32_t>();
    \\  const uint cap = blk_acc.get_capacity();
    \\  float f_acc[16];
    \\  ushort rr_loc[16];
    \\  ushort cc_loc[16];
    \\  Q4_HI_UNROLL
    \\  for (uint e = 0u; e < 16u; ++e) {
    \\    f_acc[e] = 0.0f;
    \\    if (e < cap) {
    \\      blk_acc[e] = 0;
    \\      const auto idx = blk_acc.get_multidimensional_index(e);
    \\      cc_loc[e] = ushort(idx[0]);
    \\      rr_loc[e] = ushort(idx[1]);
    \\    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
    \\  }
    \\
    \\  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
    \\  const device uint8_t* row_p = W_data + size_t(wr_src) * row_stride;
    \\  const bool ws_valid = (tn + lane < live_cols);
    \\  const device half* ws_lane_ptr = (w_per_blk && ws_valid) ? (W_sc + size_t(col0 + tn + lane) * nb) : nullptr;
    \\
    \\  for (uint kb = 0u; kb < nb; ++kb) {
    \\    for (uint q2 = 0u; q2 < 2u; ++q2) {
    \\      const uint q_k = half_k * 2u + q2;
    \\      threadgroup uint32_t* dst32 = (threadgroup uint32_t*)(tg_w + r_loc * 128u + q_k * 32u);
    \\      const uint kk = (kb << 7u) + q_k * 32u;
    \\      const uint4 lo_v = *(const device uint4*)(row_p + (kk >> 1u));
    \\      const uint2 hi_v = *(const device uint2*)(row_p + lo_bytes + (kk >> 2u));
    \\      const uint32_t lo_arr[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
    \\      const uint32_t hi_arr[2] = { hi_v.x, hi_v.y };
    \\      Q4_HI_UNROLL
    \\      for (uint g = 0u; g < 4u; ++g) {
    \\        const uint32_t lv = lo_arr[g];
    \\        const uint32_t hv = (hi_arr[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
    \\        const uint32_t b0b = lv & 0xFFu, b1b = (lv >> 8u) & 0xFFu;
    \\        const uint32_t b2b = (lv >> 16u) & 0xFFu, b3b = lv >> 24u;
    \\        const uint32_t h0 = hv & 0xFFu, h1 = hv >> 8u;
    \\        const uint32_t p0 = (b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
    \\                          | (((b0b >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
    \\                          | (((b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
    \\                          | (((b1b >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
    \\        const uint32_t p1 = (b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
    \\                          | (((b2b >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
    \\                          | (((b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
    \\                          | (((b3b >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
    \\        dst32[g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    \\        dst32[g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    \\      }
    \\    }
    \\    const float ws_lane = (w_per_blk && ws_valid) ? float(ws_lane_ptr[kb]) : 0.0f;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
    \\    auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
    \\    if (w_per_blk) {
    \\      op_mul.run(a_sl, b_sl, blk_acc);
    \\      Q4_HI_UNROLL
    \\      for (uint e = 0u; e < 16u; ++e) {
    \\        if (e < cap) f_acc[e] = fma(float(blk_acc[e]), simd_shuffle(ws_lane, cc_loc[e]), f_acc[e]);
    \\      }
    \\    } else {
    \\      op_acc.run(a_sl, b_sl, blk_acc);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  Q4_HI_UNROLL
    \\  for (uint e = 0u; e < 16u; ++e) {
    \\    if (e < cap) {
    \\      const uint cc = tn + uint(cc_loc[e]);
    \\      const uint rr = tm + uint(rr_loc[e]);
    \\      if (cc < live_cols && rr < live_rows) {
    \\        float v = w_per_blk ? (f_acc[e] * A_sc[row0 + rr]) : ((float(blk_acc[e]) * A_sc[row0 + rr]) * float(W_sc[col0 + cc]));
    \\        Y[ulong(row0 + rr) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(v);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\// Direct-NAX HSQ4 (Unif-G8 scale_mode==14 OR Gauss-G16 scale_mode==8) 64x64 32x32x128 matmul2d -> BF16 Y
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_nax_hsq4(
    \\    const device int8_t*  A_i8   [[buffer(0)]],
    \\    const device float*   A_sc   [[buffer(1)]],
    \\    const device uint8_t* W_data [[buffer(2)]],
    \\    const device uint8_t* W_sc   [[buffer(3)]],
    \\    device bfloat*        Y      [[buffer(4)]],
    \\    constant HiLinearArgs& a     [[buffer(5)]],
    \\    uint2 tgid                   [[threadgroup_position_in_grid]],
    \\    uint  sg                     [[simdgroup_index_in_threadgroup]],
    \\    uint  lane                   [[thread_index_in_simdgroup]])
    \\{
    \\  const uint col0 = tgid.x * 64u;
    \\  const uint row0 = tgid.y * 64u;
    \\  if (row0 >= a.rows || col0 >= a.n) return;
    \\  const uint live_rows = metal::min(64u, a.rows - row0);
    \\  const uint live_cols = metal::min(64u, a.n - col0);
    \\  const uint t = sg * 32u + lane;
    \\  const uint r_loc = t >> 1u;
    \\  const uint half_k = t & 1u;
    \\  const uint tm = 32u * (sg >> 1u);
    \\  const uint tn = 32u * (sg & 1u);
    \\  const uint nb = a.k >> 7u;
    \\  const bool is_u8 = (a.scale_mode == 14u);
    \\
    \\  threadgroup int8_t tg_w[2][64 * 128];
    \\  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape_acc, execution_simdgroup> op_acc;
    \\  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev((device int8_t*)A_i8, dextents<int32_t, 2>(int32_t(a.k), int32_t(a.rows)));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));
    \\  auto a0 = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
    \\  auto b0 = b_ten0.template slice<128, 32>(0, int32_t(tn));
    \\  auto acc = op_acc.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, int32_t>();
    \\  const uint cap = acc.get_capacity();
    \\  Q4_HI_UNROLL
    \\  for (uint e = 0u; e < cap; ++e) acc[e] = 0;
    \\
    \\  const device half* super_f16 = (const device half*)W_sc;
    \\  const device uint8_t* sub_base = W_sc + size_t(a.n) * 2u;
    \\  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
    \\  const device uint8_t* wc_base = W_data + size_t(wr_src) * (a.k >> 1u) + half_k * 32u;
    \\  const device uint8_t* ws_base = sub_base + size_t(wr_src) * (a.k >> 5u) + half_k * 2u;
    \\
    \\  for (uint b = 0u; b < nb; ++b) {
    \\    const uint ping = b & 1u;
    \\    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    \\    const device uint8_t* cp = wc_base + size_t(b) * 64u;
    \\    const device uint8_t* sp = ws_base + size_t(b) * 4u;
    \\    const uint8_t sp0 = sp[0];
    \\    const uint8_t sp1 = sp[1];
    \\    if (is_u8) {
    \\      const int m2[8] = {
    \\        2 * (4 - int((sp0 >> 0u) & 3u)), 2 * (4 - int((sp0 >> 2u) & 3u)),
    \\        2 * (4 - int((sp0 >> 4u) & 3u)), 2 * (4 - int((sp0 >> 6u) & 3u)),
    \\        2 * (4 - int((sp1 >> 0u) & 3u)), 2 * (4 - int((sp1 >> 2u) & 3u)),
    \\        2 * (4 - int((sp1 >> 4u) & 3u)), 2 * (4 - int((sp1 >> 6u) & 3u))
    \\      };
    \\      Q4_HI_UNROLL
    \\      for (int g = 0; g < 8; ++g) {
    \\        const int mg2 = m2[g];
    \\        const uint8_t b0 = cp[g * 4 + 0], b1 = cp[g * 4 + 1], b2 = cp[g * 4 + 2], b3 = cp[g * 4 + 3];
    \\        tgw4[g * 2 + 0] = char4(int8_t((2 * int(b0 & 0x0Fu) - 15) * mg2), int8_t((2 * int(b0 >> 4u) - 15) * mg2),
    \\                                int8_t((2 * int(b1 & 0x0Fu) - 15) * mg2), int8_t((2 * int(b1 >> 4u) - 15) * mg2));
    \\        tgw4[g * 2 + 1] = char4(int8_t((2 * int(b2 & 0x0Fu) - 15) * mg2), int8_t((2 * int(b2 >> 4u) - 15) * mg2),
    \\                                int8_t((2 * int(b3 & 0x0Fu) - 15) * mg2), int8_t((2 * int(b3 >> 4u) - 15) * mg2));
    \\      }
    \\    } else {
    \\      const device uint32_t* cp32 = (const device uint32_t*)cp;
    \\      const uint32_t m_off[4] = { uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
    \\                                  uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u };
    \\      Q4_HI_UNROLL
    \\      for (int g = 0; g < 4; ++g) {
    \\        const constant int8_t* rl = SIOQ_NAX_HSQ4_G16_TAB + m_off[g];
    \\        const uint32_t w0 = cp32[g * 2 + 0], w1 = cp32[g * 2 + 1];
    \\        tgw4[g * 4 + 0] = char4(rl[(w0 >> 0u) & 0x0Fu], rl[(w0 >> 4u) & 0x0Fu], rl[(w0 >> 8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
    \\        tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
    \\        tgw4[g * 4 + 2] = char4(rl[(w1 >> 0u) & 0x0Fu], rl[(w1 >> 4u) & 0x0Fu], rl[(w1 >> 8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
    \\        tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    \\    if (ping == 0u) { auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn)); op_acc.run(a_sl, b_sl, acc); }
    \\    else            { auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn)); op_acc.run(a_sl, b_sl, acc); }
    \\  }
    \\  Q4_HI_UNROLL
    \\  for (uint e = 0u; e < cap; ++e) {
    \\    const auto idx = acc.get_multidimensional_index(e);
    \\    const uint cc = tn + uint(idx[0]);
    \\    const uint rr = tm + uint(idx[1]);
    \\    if (cc < live_cols && rr < live_rows) {
    \\      float v = (float(acc[e]) * A_sc[row0 + rr]) * float(super_f16[col0 + cc]);
    \\      Y[ulong(row0 + rr) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(v);
    \\    }
    \\  }
    \\}
;

fn readU16(b: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, b[off..][0..2], .little);
}
fn readU32(b: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, b[off..][0..4], .little);
}
fn readU64(b: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, b[off..][0..8], .little);
}

fn descName(desc: []const u8) []const u8 {
    const raw = desc[0..128];
    return raw[0 .. std.mem.indexOfScalar(u8, raw, 0) orelse 128];
}

fn stripWeightSuffix(name: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - 7] else name;
}

fn stripModelPrefix(name: []const u8) []const u8 {
    if (std.mem.startsWith(u8, name, "model.language_model.")) return name["model.language_model.".len..];
    if (std.mem.startsWith(u8, name, "model.")) return name["model.".len..];
    return name;
}

pub fn rotWideWidth(cols: u32) u32 {
    var w: u32 = 4096;
    while (w > 128 and (w > cols or (cols % w) != 0)) : (w >>= 1) {}
    return w;
}

/// Exact match to `sioq_gen_signs` in `sioq/src/core/sioq_math.c`:
/// 1 SplitMix64 word per 64 signs, bit 1 -> +1.0f, bit 0 -> -1.0f.
pub fn fillSplitMixSignsF32(seed: u64, out: []f32) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var x: u64 = st;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1.0 else -1.0;
    }
}

fn headerCrc32c(hdr: []const u8) u32 {
    var copy: [header_size]u8 = undefined;
    @memcpy(&copy, hdr[0..header_size]);
    @memset(copy[68..72], 0);
    return std.hash.crc.@"CRC-32/ISCSI".hash(&copy);
}

fn isSupportedHiDesc(tier: u32, scale_mode: u32, rotation: u32, cols: u32) bool {
    if (cols == 0 or (cols & 127) != 0) return false;
    if (rotation != rot_none and rotation != rot_h128 and rotation != rot_hwide) return false;
    return switch (tier) {
        tier_hi8, tier_hi6 => scale_mode == scale_hi_row_f16 or scale_mode == scale_hi_g128_f16,
        tier_hi4 => scale_mode == scale_hi4_row_u4 or scale_mode == scale_hi4_g128_u4,
        tier_hsq4 => scale_mode == scale_hsq4_row_u2_g8 or scale_mode == scale_hsq4_row_u4_g16,
        else => false,
    };
}

pub fn hasContainer(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    _ = a;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, filename }) catch return false;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

pub const Index = struct {
    const Info = struct { id: u32, rows: u32, cols: u32 };
    a: std.mem.Allocator,
    table: []u8,
    by_stem: std.StringHashMapUnmanaged(Info) = .empty,
    file_bytes: u64 = 0,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, p: *cfg.Problem) !Index {
        const path = try std.fs.path.join(a, &.{ dir, filename });
        defer a.free(path);
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const st = try f.stat(io);

        var hdr: [header_size]u8 = undefined;
        if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return p.reject(filename);
        if (!std.mem.eql(u8, hdr[0..8], magic_bytes)) return p.reject(filename);
        const ver_major = readU16(&hdr, 8);
        const hdr_bytes = readU32(&hdr, 12);
        const tensor_count = readU32(&hdr, 28);
        const table_off = readU64(&hdr, 40);
        const hdr_crc = readU32(&hdr, 68);
        if (ver_major < 8 or ver_major > 9 or hdr_bytes != header_size) return p.reject(filename);
        if (headerCrc32c(&hdr) != hdr_crc) return p.reject(filename);

        const table_bytes = try std.math.mul(usize, tensor_count, desc_size);
        const table = try a.alloc(u8, table_bytes);
        errdefer a.free(table);
        if ((try f.readPositionalAll(io, table, table_off)) != table_bytes) return p.reject(filename);

        var by_stem: std.StringHashMapUnmanaged(Info) = .empty;
        errdefer by_stem.deinit(a);

        var entry_idx: u32 = 0;
        for (0..tensor_count) |i| {
            const desc = table[i * desc_size ..][0..desc_size];
            const tier = readU32(desc, 132);
            const rotation = readU32(desc, 140);
            const scale_mode = readU32(desc, 144);
            const rows = readU32(desc, 156);
            const cols = readU32(desc, 160);
            if (!isSupportedHiDesc(tier, scale_mode, rotation, cols)) continue;
            entry_idx += 1;
            const stem = stripModelPrefix(stripWeightSuffix(descName(desc)));
            try by_stem.put(a, stem, .{ .id = entry_idx, .rows = rows, .cols = cols });
        }
        return .{ .a = a, .table = table, .by_stem = by_stem, .file_bytes = st.size };
    }

    pub fn lookup(self: *const Index, name: []const u8, rows: usize, cols: usize) ?u32 {
        const stem = stripModelPrefix(stripWeightSuffix(name));
        if (std.mem.eql(u8, stem, "lm_head")) {
            const want_hi_lm = if (std.c.getenv("TF_QWEN4_SIOQ_HI_LM_HEAD")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
            if (!want_hi_lm) return null;
        }
        const info = self.by_stem.get(stem) orelse return null;
        if (@as(usize, info.rows) == rows and @as(usize, info.cols) == cols) return info.id;
        return null;
    }

    pub fn deinit(self: *Index) void {
        self.by_stem.deinit(self.a);
        self.a.free(self.table);
    }
};

/// Tag matching `Matrix` entries in `matrices` with 1-based `sioq_hi_id` by reading only the
/// 256-byte descriptor table of `dense_sioq_hi.sioq` (before `Model.init` copies descriptors).
pub fn tagMatrices(a: std.mem.Allocator, io: std.Io, dir: []const u8, matrices: anytype, p: *cfg.Problem) !usize {
    const path = try std.fs.path.join(a, &.{ dir, filename });
    defer a.free(path);
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return 0;
    defer f.close(io);

    var hdr: [header_size]u8 = undefined;
    if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return p.reject(filename);
    if (!std.mem.eql(u8, hdr[0..8], magic_bytes)) return p.reject(filename);
    const ver_major = readU16(&hdr, 8);
    const hdr_bytes = readU32(&hdr, 12);
    const tensor_count = readU32(&hdr, 28);
    const table_off = readU64(&hdr, 40);
    const hdr_crc = readU32(&hdr, 68);
    if (ver_major < 8 or ver_major > 9 or hdr_bytes != header_size) return p.reject(filename);
    if (headerCrc32c(&hdr) != hdr_crc) return p.reject(filename);

    const table_bytes = try std.math.mul(usize, tensor_count, desc_size);
    const table = try a.alloc(u8, table_bytes);
    defer a.free(table);
    if ((try f.readPositionalAll(io, table, table_off)) != table_bytes) return p.reject(filename);

    // Map canonicalized stem -> 1-based entry index in dense_sioq_hi.sioq order
    var by_stem: std.StringHashMapUnmanaged(struct { id: u32, rows: u32, cols: u32 }) = .empty;
    defer by_stem.deinit(a);

    var entry_idx: u32 = 0;
    for (0..tensor_count) |i| {
        const desc = table[i * desc_size ..][0..desc_size];
        const tier = readU32(desc, 132);
        const rotation = readU32(desc, 140);
        const scale_mode = readU32(desc, 144);
        const rows = readU32(desc, 156);
        const cols = readU32(desc, 160);
        if (!isSupportedHiDesc(tier, scale_mode, rotation, cols)) continue;
        entry_idx += 1;
        const stem = stripModelPrefix(stripWeightSuffix(descName(desc)));
        try by_stem.put(a, stem, .{ .id = entry_idx, .rows = rows, .cols = cols });
    }

    var matched: usize = 0;
    var it = matrices.iterator();
    while (it.next()) |kv| {
        const stem = stripModelPrefix(stripWeightSuffix(kv.key_ptr.*));
        if (by_stem.get(stem)) |info| {
            const m = kv.value_ptr;
            if (@as(u32, @intCast(m.params.n)) == info.rows and @as(u32, @intCast(m.params.k)) == info.cols) {
                m.sioq_hi_id = info.id;
                matched += 1;
            }
        }
    }
    return matched;
}

pub fn DenseHi(comptime M: type) type {
    return struct {
        const Self = @This();
        const NaxDense = struct {
            lib: M.Library,
            rot_a8: M.Pipeline,
            hi8: M.Pipeline,
            hi6: M.Pipeline,
            hsq4: M.Pipeline,
            a_i8_buf: M.Buffer,
            a_sc_buf: M.Buffer,

            fn load(device: M.Device, cap_elems: usize, max_r: usize) ?@This() {
                if (comptime !@hasDecl(M.Device, "tensorUnits")) return null;
                if (!device.tensorUnits()) return null;
                const lib = M.Library.fromSourceNoLog(device, nax_metal_source, M.CompileOptions.mlx()) catch return null;
                errdefer lib.deinit();
                const rot_a8 = M.Pipeline.initOptional(device, lib, "q4_hi_rot_quant_a8", false) catch return null;
                errdefer rot_a8.deinit();
                const hi8 = M.Pipeline.initOptional(device, lib, "q4_hi_nax_hi8", false) catch return null;
                errdefer hi8.deinit();
                const hi6 = M.Pipeline.initOptional(device, lib, "q4_hi_nax_hi6", false) catch return null;
                errdefer hi6.deinit();
                const hsq4 = M.Pipeline.initOptional(device, lib, "q4_hi_nax_hsq4", false) catch return null;
                errdefer hsq4.deinit();
                const a_i8_buf = device.buffer(@max(@as(usize, 4096), cap_elems), M.ResourceOptions.private) catch return null;
                errdefer a_i8_buf.deinit();
                const a_sc_buf = device.buffer(@max(@as(usize, 4096), @max(@as(usize, 1), max_r) * 4), M.ResourceOptions.private) catch return null;
                return .{
                    .lib = lib,
                    .rot_a8 = rot_a8,
                    .hi8 = hi8,
                    .hi6 = hi6,
                    .hsq4 = hsq4,
                    .a_i8_buf = a_i8_buf,
                    .a_sc_buf = a_sc_buf,
                };
            }

            fn deinit(n: *@This()) void {
                n.a_sc_buf.deinit();
                n.a_i8_buf.deinit();
                n.hsq4.deinit();
                n.hi6.deinit();
                n.hi8.deinit();
                n.rot_a8.deinit();
                n.lib.deinit();
            }
        };

        a: std.mem.Allocator,
        mapped: M.MappedFile,
        shard_buf: M.Buffer,
        signs_buf: M.Buffer,
        x_rot_buf: M.Buffer,
        x_rot_cap_elems: usize,
        entries: []Entry,
        lib: M.Library,
        rot_pipe: M.Pipeline,
        lin_pipe: M.Pipeline,
        nax: ?NaxDense = null,
        nax_min_rows: u32 = 16,

        pub fn load(a: std.mem.Allocator, dir: []const u8, device: M.Device, max_rows: usize, max_k: usize, p: *cfg.Problem) !Self {
            const path = try std.fs.path.join(a, &.{ dir, filename });
            defer a.free(path);
            const zpath = try a.allocSentinel(u8, path.len, 0);
            defer a.free(zpath);
            @memcpy(zpath, path);

            const mapped = M.MappedFile.open(zpath) catch return p.reject(filename);
            errdefer mapped.deinit();
            if (mapped.size < header_size) return p.reject(filename);
            const raw = mapped.bytes[0..mapped.size];
            if (!std.mem.eql(u8, raw[0..8], magic_bytes)) return p.reject(filename);
            const ver_major = readU16(raw, 8);
            const hdr_bytes = readU32(raw, 12);
            const tensor_count = readU32(raw, 28);
            const table_off = readU64(raw, 40);
            const hdr_crc = readU32(raw, 68);
            if (ver_major < 8 or ver_major > 9 or hdr_bytes != header_size) return p.reject(filename);
            if (headerCrc32c(raw[0..header_size]) != hdr_crc) return p.reject(filename);
            const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return p.reject(filename);
            if (table_off + table_bytes > mapped.size) return p.reject(filename);

            _ = mapped.touchResident(.{});

            var list: std.ArrayList(Entry) = .empty;
            defer list.deinit(a);
            var sign_floats: usize = 128; // minimum 128 dummy floats
            var observed_max_k: usize = max_k;

            for (0..tensor_count) |i| {
                const d_off: usize = @intCast(table_off + i * desc_size);
                const desc = raw[d_off..][0..desc_size];
                const tier = readU32(desc, 132);
                const rotation = readU32(desc, 140);
                const scale_mode = readU32(desc, 144);
                const rows = readU32(desc, 156);
                const cols = readU32(desc, 160);
                const data_off = readU64(desc, 172);
                const data_bytes = readU64(desc, 180);
                const scale_off = readU64(desc, 188);
                const scale_bytes = readU64(desc, 196);
                const seed_r = readU64(desc, 228);

                if (!isSupportedHiDesc(tier, scale_mode, rotation, cols)) continue;
                if (data_off + data_bytes > mapped.size or scale_off + scale_bytes > mapped.size) return p.reject(descName(desc));
                if ((data_off & 15) != 0 or (scale_off & 15) != 0) return p.reject(descName(desc));
                if (tier == tier_hsq4) {
                    const need_data: u64 = @as(u64, rows) * @as(u64, cols >> 1);
                    const need_scale: u64 = @as(u64, rows) * 2 + @as(u64, rows) * @as(u64, cols >> 5);
                    if (data_bytes < need_data or scale_bytes < need_scale) return p.reject(descName(desc));
                }

                var ent: Entry = .{
                    .data_off = @intCast(data_off),
                    .scale_off = @intCast(scale_off),
                    .rows = rows,
                    .cols = cols,
                    .tier = tier,
                    .scale_mode = scale_mode,
                    .rotation = rotation,
                    .rot_seed_right = seed_r,
                    .sign_off = 0,
                };
                if (rotation != rot_none and seed_r != 0) {
                    ent.sign_off = sign_floats * @sizeOf(f32);
                    sign_floats += cols;
                }
                if (cols > observed_max_k) observed_max_k = cols;
                try list.append(a, ent);
            }

            const entries = try list.toOwnedSlice(a);
            errdefer a.free(entries);

            const shard_buf = try device.bufferNoCopy(mapped.bytes.ptr, mapped.bytes.len, M.ResourceOptions.shared);
            errdefer shard_buf.deinit();

            const signs_buf = try device.buffer(sign_floats * @sizeOf(f32), M.ResourceOptions.shared);
            errdefer signs_buf.deinit();
            const signs_slice = signs_buf.slice(f32, sign_floats);
            @memset(signs_slice[0..128], 1.0);
            for (entries) |ent| {
                if (ent.rotation != rot_none and ent.rot_seed_right != 0) {
                    const base = ent.sign_off / @sizeOf(f32);
                    fillSplitMixSignsF32(ent.rot_seed_right, signs_slice[base..][0..ent.cols]);
                }
            }

            const x_rot_elems = @max(@as(usize, 1), max_rows) * @max(@as(usize, 128), observed_max_k);
            const x_rot_buf = try device.buffer(x_rot_elems * @sizeOf(f32), M.ResourceOptions.private);
            errdefer x_rot_buf.deinit();

            const lib = try M.Library.fromSource(device, metal_source, .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise });
            errdefer lib.deinit();
            const rot_pipe = try M.Pipeline.init(device, lib, "q4_hi_rot_x", false);
            errdefer rot_pipe.deinit();
            const lin_pipe = try M.Pipeline.init(device, lib, "q4_hi_linear_bf16", false);
            errdefer lin_pipe.deinit();

            const nax = NaxDense.load(device, x_rot_elems, max_rows);
            const nax_min: u32 = blk: {
                if (std.c.getenv("TF_QWEN4_SIOQ_NAX_MIN_ROWS")) |env_min| {
                    break :blk std.fmt.parseInt(u32, std.mem.span(env_min), 10) catch 16;
                }
                break :blk 16;
            };
            std.log.info("qwen4 sioq-hi: {d} dense entries loaded (Metal 4.1 NAX={s}, min_rows={d})", .{
                entries.len,
                if (nax != null) "ON" else "OFF",
                nax_min,
            });

            return .{
                .a = a,
                .mapped = mapped,
                .shard_buf = shard_buf,
                .signs_buf = signs_buf,
                .x_rot_buf = x_rot_buf,
                .x_rot_cap_elems = x_rot_elems,
                .entries = entries,
                .lib = lib,
                .rot_pipe = rot_pipe,
                .lin_pipe = lin_pipe,
                .nax = nax,
                .nax_min_rows = nax_min,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.nax) |*n| n.deinit();
            self.lin_pipe.deinit();
            self.rot_pipe.deinit();
            self.lib.deinit();
            self.x_rot_buf.deinit();
            self.signs_buf.deinit();
            self.shard_buf.deinit();
            self.mapped.deinit();
            self.a.free(self.entries);
            self.* = undefined;
        }

        pub fn canShareInput(self: *const Self, idx0: usize, idx1: usize) bool {
            if (idx0 >= self.entries.len or idx1 >= self.entries.len) return false;
            const e0 = self.entries[idx0];
            const e1 = self.entries[idx1];
            return e0.cols == e1.cols and e0.rotation == e1.rotation and e0.rot_seed_right == e1.rot_seed_right;
        }

        pub fn supportsNax(ent: Entry) bool {
            return ent.tier == tier_hi8 or ent.tier == tier_hi6 or ent.tier == tier_hsq4;
        }

        pub fn encodeRotate(self: *const Self, enc: M.ComputeEncoder, ent: Entry, x: anytype, use_nax: bool) !void {
            const rows: u32 = @intCast(x.rows);
            const rw: u32 = switch (ent.rotation) {
                rot_none => 1,
                rot_h128 => 128,
                rot_hwide => rotWideWidth(ent.cols),
                else => return error.Qwen4RoutedLayer,
            };
            const ra: RotArgs = .{
                .rows = rows,
                .cols = ent.cols,
                .rot_width = rw,
                .has_signs = if (ent.rotation != rot_none and ent.rot_seed_right != 0) 1 else 0,
            };
            if (use_nax) {
                const nax = self.nax.?;
                enc.setPipeline(nax.rot_a8);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(self.signs_buf, ent.sign_off, 1);
                enc.setBuffer(nax.a_i8_buf, 0, 2);
                enc.setBuffer(nax.a_sc_buf, 0, 3);
                enc.setBytes(std.mem.asBytes(&ra), 4);
                enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                const blocks_x: usize = if (rw <= 1) 1 else @as(usize, ent.cols / rw);
                enc.setPipeline(self.rot_pipe);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(self.signs_buf, ent.sign_off, 1);
                enc.setBuffer(self.x_rot_buf, 0, 2);
                enc.setBytes(std.mem.asBytes(&ra), 3);
                enc.dispatchGroups(.{ .width = blocks_x, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }

        pub fn encodeLinear(self: *const Self, enc: M.ComputeEncoder, ent: Entry, rows: u32, y: anytype, ldy: u32, col_off: u32, use_nax: bool) void {
            const la: LinearArgs = .{
                .rows = rows,
                .n = ent.rows,
                .k = ent.cols,
                .tier = ent.tier,
                .scale_mode = ent.scale_mode,
                .ldy = ldy,
                .col_off = col_off,
            };
            if (use_nax) {
                const nax = self.nax.?;
                const pipe = switch (ent.tier) {
                    tier_hi8 => nax.hi8,
                    tier_hi6 => nax.hi6,
                    tier_hsq4 => nax.hsq4,
                    else => unreachable,
                };
                const tg_w: usize = 128;
                const tile_m: u32 = if (ent.tier == tier_hsq4) 64 else 32;
                enc.setPipeline(pipe);
                enc.setBuffer(nax.a_i8_buf, 0, 0);
                enc.setBuffer(nax.a_sc_buf, 0, 1);
                enc.setBuffer(self.shard_buf, ent.data_off, 2);
                enc.setBuffer(self.shard_buf, ent.scale_off, 3);
                enc.setBuffer(y.buffer, y.offset, 4);
                enc.setBytes(std.mem.asBytes(&la), 5);
                enc.dispatchGroups(.{ .width = (ent.rows + 63) / 64, .height = (rows + tile_m - 1) / tile_m, .depth = 1 }, .{ .width = tg_w, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(self.lin_pipe);
                enc.setBuffer(self.x_rot_buf, 0, 0);
                enc.setBuffer(self.shard_buf, ent.data_off, 1);
                enc.setBuffer(self.shard_buf, ent.scale_off, 2);
                enc.setBuffer(y.buffer, y.offset, 3);
                enc.setBytes(std.mem.asBytes(&la), 4);
                enc.dispatchGroups(.{ .width = (ent.rows + 3) / 4, .height = (rows + 7) / 8, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
        }

        pub fn project(self: *const Self, enc: M.ComputeEncoder, entry_index: usize, x: anytype, y: anytype) !void {
            if (entry_index >= self.entries.len) return error.Qwen4RoutedLayer;
            const ent = self.entries[entry_index];
            const rows: u32 = @intCast(x.rows);
            if (rows == 0 or @as(u32, @intCast(x.width)) != ent.cols or @as(u32, @intCast(y.width)) != ent.rows) {
                return error.Qwen4ProjectionShape;
            }
            if (@as(usize, rows) * @as(usize, ent.cols) > self.x_rot_cap_elems) {
                return error.Qwen4ProjectionShape;
            }
            const use_nax = self.nax != null and rows >= self.nax_min_rows and supportsNax(ent);
            try self.encodeRotate(enc, ent, x, use_nax);
            self.encodeLinear(enc, ent, rows, y, ent.rows, 0, use_nax);
            enc.barrier();
        }

        /// Shared-input pair projection (e.g. gate+up): rotates X ONCE, dispatches both projections with 1 barrier.
        pub fn projectPair(self: *const Self, enc: M.ComputeEncoder, idx0: usize, idx1: usize, x: anytype, y0: anytype, y1: anytype) !bool {
            if (!self.canShareInput(idx0, idx1)) return false;
            const e0 = self.entries[idx0];
            const e1 = self.entries[idx1];
            const rows: u32 = @intCast(x.rows);
            if (rows == 0 or @as(u32, @intCast(x.width)) != e0.cols or @as(u32, @intCast(y0.width)) != e0.rows or @as(u32, @intCast(y1.width)) != e1.rows) return false;
            if (@as(usize, rows) * @as(usize, e0.cols) > self.x_rot_cap_elems) return false;
            const use_nax = self.nax != null and rows >= self.nax_min_rows and supportsNax(e0) and supportsNax(e1);
            try self.encodeRotate(enc, e0, x, use_nax);
            self.encodeLinear(enc, e0, rows, y0, e0.rows, 0, use_nax);
            self.encodeLinear(enc, e1, rows, y1, e1.rows, 0, use_nax);
            enc.barrier();
            return true;
        }

        /// Shared-input packed projection (e.g. q/k/v): rotates X ONCE, writes sibling projections into out[:, col_off..].
        pub fn projectPacked(self: *const Self, enc: M.ComputeEncoder, ids: []const usize, x: anytype, out: anytype) !bool {
            if (ids.len == 0) return false;
            const e0 = if (ids[0] < self.entries.len) self.entries[ids[0]] else return false;
            const rows: u32 = @intCast(x.rows);
            if (rows == 0 or @as(u32, @intCast(x.width)) != e0.cols) return false;
            if (@as(usize, rows) * @as(usize, e0.cols) > self.x_rot_cap_elems) return false;
            var total_n: u32 = 0;
            var all_nax = self.nax != null and rows >= self.nax_min_rows;
            for (ids) |id| {
                if (!self.canShareInput(ids[0], id)) return false;
                const e = self.entries[id];
                total_n += e.rows;
                if (!supportsNax(e)) all_nax = false;
            }
            if (out.rows != x.rows or @as(u32, @intCast(out.width)) != total_n) return false;
            try self.encodeRotate(enc, e0, x, all_nax);
            var col_off: u32 = 0;
            for (ids) |id| {
                const e = self.entries[id];
                self.encodeLinear(enc, e, rows, out, total_n, col_off, all_nax);
                col_off += e.rows;
            }
            enc.barrier();
            return true;
        }
    };
}
