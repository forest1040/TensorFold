//! Zero-copy SiOQ v0.9.3..v0.9.8 Family H (`HI8`, `HI6`, `HI6_LUT64`, `HI4_ROW_U4`,
//! `HI4_G128_U4`, `HSQ4_ROW_U2_G8`, `HSQ4_ROW_U4_G16`) + `SLAB_TRELLIS_I8 (19)` (`SoftWater`
//! `lm_head`) + selective `ROT_HWIDE` Metal dense linear engine for Qwen4.
//!
//! Supports both:
//!   1. Unified multi-shard `model-00000.sioq`..`model-NNNNN.sioq` (`SIOQ0001 v0.9.x`, 16 KiB-aligned)
//!   2. Legacy single-file `dense_sioq_hi.sioq` sidecar
//! via `mmap` -> `MTLDevice.newBufferWithBytesNoCopy` (zero host copy, zero VRAM duplication)
//! with `MTLMathModeSafe` (`0-ULP` parity to `sioq/src/core/sioq_math.c` & `sioq_v093_codecs.c`).
const std = @import("std");
const cfg = @import("config.zig");

pub const filename = "dense_sioq_hi.sioq";
pub const unified_shard0_filename = "model-00000.sioq";

const header_size: usize = 256;
const desc_size: usize = 256;
const slab_desc_size: usize = 16;
const magic_bytes = "SIOQ0001";
pub const max_shards: u32 = 64;

const tier_hi8: u32 = 17;
const tier_hsq4: u32 = 18;
const tier_slab_trellis_i8: u32 = 19;
const tier_hi6: u32 = 23;
const tier_hi4: u32 = 24;

const rot_none: u32 = 0;
const rot_h128: u32 = 1;
const rot_hwide: u32 = 2;

const scale_tile128_fp16: u32 = 1;
const scale_hsq4_row_u4_g16: u32 = 8;
const scale_hi_row_f16: u32 = 11;
const scale_hi_g128_f16: u32 = 12;
const scale_hi4_g128_u4: u32 = 13;
const scale_hsq4_row_u2_g8: u32 = 14;
const scale_hi4_row_u4: u32 = 15;
const scale_trellis_g128_f16: u32 = 16;
const scale_trellis_row_u4_g128: u32 = 17;
const scale_hi6_lut64_g128: u32 = 22;

const codebook_cpt_i8: u32 = 1;
const codebook_cpt_fp8: u32 = 2;
const codebook_pop25: u32 = 8;
const tflag_row_contig_ring: u8 = 1 << 5;

pub const Entry = struct {
    data_off: usize,
    scale_off: usize,
    rows: u32,
    cols: u32,
    tier: u32,
    scale_mode: u32,
    rotation: u32,
    rot_seed_right: u64,
    rot_seed_left: u64 = 0,
    sign_off: usize = 0,
    sign_l_off: usize = 0,
    shard_idx: u32 = 0,
    aux_off: usize = 0,
    aux_bytes: usize = 0,
    state_bits: u16 = 0,
    tensor_flags: u8 = 0,
    act_mode: u32 = 0,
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

const V098GemmArgs = extern struct {
    M: u32,
    N: u32,
    K: u32,
    pad: u32 = 0,
};

const V098SlabDecodeArgs = extern struct {
    M: u32,
    N: u32,
    K: u32,
    state_bits: u32,
    scale_mode: u32,
    act_mode: u32,
    flags: u32,
    pad: u32 = 0,
};

const V098QuantArgs = extern struct {
    M: u32,
    K: u32,
    rot_width: u32,
    flags: u32, // bit 0: use rot_signs, bit 1: blk128 scales (else per-row)
};

const V098CastArgs = extern struct {
    M: u32,
    N: u32,
    ldy: u32,
    col_off: u32,
    row_off: u32,
    pad0: u32 = 0,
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
    \\    const bool is_lut64 = (a.scale_mode == 22u);
    \\    const bool is_row_sc = (a.scale_mode == 11u);
    \\    const device char* lut64 = (const device char*)W_sc;
    \\    const device half* blk_sc = is_lut64 ? (const device half*)(W_sc + 64ul) : super_f16;
    \\    for (uint b = 0u; b < k_blocks; ++b) {
    \\      const uint k0 = b * 128u + lane * 4u;
    \\      const uint lo16 = uint(*(const device ushort*)(lo4 + (k0 >> 1u)));
    \\      const uchar h = hi2[k0 >> 2u];
    \\      const uint u0 = (lo16 & 0x0Fu) | ((uint(h >> 0u) & 3u) << 4u);
    \\      const uint u1 = ((lo16 >> 4u) & 0x0Fu) | ((uint(h >> 2u) & 3u) << 4u);
    \\      const uint u2 = ((lo16 >> 8u) & 0x0Fu) | ((uint(h >> 4u) & 3u) << 4u);
    \\      const uint u3 = ((lo16 >> 12u) & 0x0Fu) | ((uint(h >> 6u) & 3u) << 4u);
    \\      const float4 w4 = is_lut64
    \\          ? float4(float(lut64[u0]), float(lut64[u1]), float(lut64[u2]), float(lut64[u3]))
    \\          : float4(
    \\                float(char(((u0 & 0x3Fu) << 2u) ^ 0x80u)),
    \\                float(char(((u1 & 0x3Fu) << 2u) ^ 0x80u)),
    \\                float(char(((u2 & 0x3Fu) << 2u) ^ 0x80u)),
    \\                float(char(((u3 & 0x3Fu) << 2u) ^ 0x80u)));
    \\      const float sc_b = is_row_sc ? 1.0f : float(blk_sc[ulong(out_r) * ulong(k_blocks) + b]);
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
    \\// Direct-NAX HI6 (HI_ROW_F16 / HI_G128_F16 / HI6_LUT64_G128) 32x64 (4 SGs = 128 threads, 8 KB TG SRAM, zero reg spill) -> BF16 Y
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_nax_hi6(
    \\    const device int8_t*  A_i8   [[buffer(0)]],
    \\    const device float*   A_sc   [[buffer(1)]],
    \\    const device uint8_t* W_data [[buffer(2)]],
    \\    const device uint8_t* W_sc_b [[buffer(3)]],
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
    \\  const bool is_lut64 = (a.scale_mode == 22u);
    \\  const bool w_per_blk = (a.scale_mode == 12u) || is_lut64;
    \\  const device int8_t* lut64 = (const device int8_t*)W_sc_b;
    \\  const device half* W_sc = is_lut64 ? (const device half*)(W_sc_b + 64u) : (const device half*)W_sc_b;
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
    \\        if (is_lut64) {
    \\          threadgroup char4* dst4 = (threadgroup char4*)dst32;
    \\          dst4[g * 2u + 0u] = char4(
    \\              lut64[(b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)],
    \\              lut64[(b0b >> 4u)  | (((h0 >> 2u) & 3u) << 4u)],
    \\              lut64[(b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)],
    \\              lut64[(b1b >> 4u)  | (((h0 >> 6u) & 3u) << 4u)]);
    \\          dst4[g * 2u + 1u] = char4(
    \\              lut64[(b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)],
    \\              lut64[(b2b >> 4u)  | (((h1 >> 2u) & 3u) << 4u)],
    \\              lut64[(b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)],
    \\              lut64[(b3b >> 4u)  | (((h1 >> 6u) & 3u) << 4u)]);
    \\        } else {
    \\          const uint32_t p0 = (b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
    \\                            | (((b0b >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
    \\                            | (((b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
    \\                            | (((b1b >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
    \\          const uint32_t p1 = (b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
    \\                            | (((b2b >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
    \\                            | (((b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
    \\                            | (((b3b >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
    \\          dst32[g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    \\          dst32[g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    \\        }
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

/// Ported SiOQ v0.9.8 Metal decode kernels (from d987ec2 + bcb8855):
/// - k_sioq_rmsnorm_fwht128_quant_i8_blk128 (fused RMSNorm + FWHT-128 + blk128 INT8)
/// - k_sioq_hi6_lut64_decode (hoisted exact FP32 dot/fma <= 2^21 << 2^24, 0-ULP, M=1..8)
/// - k_sioq_hsq4_g16_decode (exact int32_t accumulation, 0-ULP, M=1..8)
/// - k_sioq_slab_trellis_decode (tier=19 SoftWater variable-rate 128-row slabs, M=1..8)
/// - q4_sioq_bf16_fwht_quant_i8 / q4_sioq_f32_to_bf16 (Q4 BF16 activation/output adapters)
/// Compiled with MTLMathModeSafe + precise math functions (0-ULP parity).
pub const v098_decode_metal_source =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup>
    \\using namespace metal;
    \\
    \\#define HINT_UNROLL _Pragma("clang loop unroll(full)")
    \\
    \\struct SioqV09GemmArgs {
    \\  uint M;
    \\  uint N;
    \\  uint K;
    \\  uint pad;
    \\};
    \\
    \\struct SioqRmsFwhtQuantArgs {
    \\  uint  M;
    \\  uint  K;
    \\  float eps;
    \\  uint  flags; // bit 0: use norm_w, bit 1: use rot_signs
    \\};
    \\
    \\struct Q4SioqQuantArgs {
    \\  uint M;
    \\  uint K;
    \\  uint rot_width;
    \\  uint flags; // bit 0: use rot_signs, bit 1: blk128 scales (else per-row)
    \\};
    \\
    \\struct Q4SioqCastArgs {
    \\  uint M;
    \\  uint N;
    \\  uint ldy;
    \\  uint col_off;
    \\  uint row_off;
    \\  uint pad0;
    \\};
    \\
    \\struct SioqSlabDesc {
    \\  uint16_t rate_q4;
    \\  uint16_t codebook;
    \\  uint32_t data_bytes;
    \\  uint64_t data_rel_off;
    \\};
    \\
    \\struct SioqSlabDecodeArgs {
    \\  uint32_t M;           // 1..8
    \\  uint32_t N;           // rows, multiple of 128
    \\  uint32_t K;           // cols, multiple of 128
    \\  uint32_t state_bits;  // 12 or 16
    \\  uint32_t scale_mode;  // 1=TILE128_FP16, 16=TRELLIS_G128_F16, 17=TRELLIS_ROW_U4_G128
    \\  uint32_t act_mode;    // 0=per-row act_scale[M], 1=blk128 act_scale[M * (K/128)]
    \\  uint32_t flags;       // bit 0: 0=stripe32, 1=row_contig_ring
    \\  uint32_t pad;
    \\};
    \\
    \\constant int8_t SIOQ_V093_CPT_LUT_I8[64] = {
    \\    -120, -105, -95, -88, -82, -77, -72, -68,
    \\     -64,  -60, -57, -54, -51, -48, -45, -42,
    \\     -39,  -36, -34, -31, -29, -26, -24, -21,
    \\     -19,  -16, -13, -11,  -8,  -6,  -3,   0,
    \\       3,    6,   8,  11,  13,  16,  19,  21,
    \\      24,   26,  29,  31,  34,  36,  39,  42,
    \\      45,   48,  51,  54,  57,  60,  64,  68,
    \\      72,   77,  82,  88,  95, 105, 120,   0
    \\};
    \\
    \\constant uint8_t SIOQ_V098_CPT_LUT_FP8[64] = {
    \\  0xDDu, 0xDCu, 0xDAu, 0xDAu, 0xD9u, 0xD8u, 0xD8u, 0xD7u,
    \\  0xD6u, 0xD5u, 0xD5u, 0xD4u, 0xD3u, 0xD2u, 0xD2u, 0xD1u,
    \\  0xD1u, 0xD0u, 0xCFu, 0xCEu, 0xCDu, 0xCBu, 0xCAu, 0xC9u,
    \\  0xC8u, 0xC6u, 0xC4u, 0xC2u, 0xBEu, 0xBAu, 0xB2u, 0x00u,
    \\  0x32u, 0x3Au, 0x3Eu, 0x42u, 0x44u, 0x46u, 0x48u, 0x49u,
    \\  0x4Au, 0x4Bu, 0x4Du, 0x4Eu, 0x4Fu, 0x50u, 0x51u, 0x51u,
    \\  0x52u, 0x52u, 0x53u, 0x54u, 0x55u, 0x55u, 0x56u, 0x57u,
    \\  0x58u, 0x58u, 0x59u, 0x5Au, 0x5Au, 0x5Cu, 0x5Du, 0x00u
    \\};
    \\
    \\constant int8_t SIOQ_V096_HSQ4_G16_TAB[256] = {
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
    \\inline int8_t sioq_v09_pop25_i8(uint16_t state16) {
    \\  const uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    \\  return int8_t(int(popcount(m)) - 12);
    \\}
    \\
    \\inline uint32_t sioq_v093_cpt_idx(uint16_t state16) {
    \\  const uint32_t u1 = (uint32_t(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    \\  const uint32_t u2 = (uint32_t(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    \\  return u1 + u2;
    \\}
    \\
    \\inline float sioq_v098_e4m3_to_f32(uint8_t bits) {
    \\  const float sgn = (bits & 0x80u) ? -1.0f : 1.0f;
    \\  const uint32_t e = (uint32_t(bits) >> 3u) & 0x0Fu;
    \\  const uint32_t m = uint32_t(bits) & 0x07u;
    \\  if (e == 15u && m == 7u) return 0.0f;
    \\  if (e == 0u) return sgn * (float(m) * 0.125f) * 0.015625f;
    \\  return sgn * (1.0f + float(m) * 0.125f) * as_type<float>((e + 120u) << 23u);
    \\}
    \\
    \\inline int sioq_hi6_half_simd_sum(int v) {
    \\  v += simd_shuffle_xor(v, 8u);
    \\  v += simd_shuffle_xor(v, 4u);
    \\  v += simd_shuffle_xor(v, 2u);
    \\  v += simd_shuffle_xor(v, 1u);
    \\  return v;
    \\}
    \\
    \\inline float sioq_hi6_half_simd_sum_f(float v) {
    \\  v += simd_shuffle_xor(v, 8u);
    \\  v += simd_shuffle_xor(v, 4u);
    \\  v += simd_shuffle_xor(v, 2u);
    \\  v += simd_shuffle_xor(v, 1u);
    \\  return v;
    \\}
    \\
    \\inline float2 sioq_hi6_half_simd_sum2_f(float2 v) {
    \\  v += simd_shuffle_xor(v, 8u);
    \\  v += simd_shuffle_xor(v, 4u);
    \\  v += simd_shuffle_xor(v, 2u);
    \\  v += simd_shuffle_xor(v, 1u);
    \\  return v;
    \\}
    \\
    \\inline float4 sioq_hi6_half_simd_sum4_f(float4 v) {
    \\  v += simd_shuffle_xor(v, 8u);
    \\  v += simd_shuffle_xor(v, 4u);
    \\  v += simd_shuffle_xor(v, 2u);
    \\  v += simd_shuffle_xor(v, 1u);
    \\  return v;
    \\}
    \\
    \\// Hoisted HI6_LUT64 decode (d987ec2): exact FP32 dot/fma (<= 2^21 << 2^24 => 0-ULP).
    \\inline void sioq_hi6_lut64_unpack_f4(
    \\    const device int8_t* lut,
    \\    uint32_t l32,
    \\    uint32_t h16,
    \\    thread float4& w0,
    \\    thread float4& w1) {
    \\  w0 = float4(
    \\      float(lut[((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u)]),
    \\      float(lut[((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u)]),
    \\      float(lut[((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u)]),
    \\      float(lut[((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u)]));
    \\  w1 = float4(
    \\      float(lut[((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u)]),
    \\      float(lut[((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u)]),
    \\      float(lut[((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u)]),
    \\      float(lut[((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u)]));
    \\}
    \\
    \\template <uint TM, bool UNROLL2>
    \\inline void sioq_hi6_lut64_decode_impl(
    \\    const device int8_t*   act_i8,
    \\    const device float*    act_scales_b,
    \\    const device uint32_t* lo4_32,
    \\    const device uint16_t* hi2_16,
    \\    const device half*     s_row,
    \\    const device int8_t*   lut,
    \\    device float*          out_C,
    \\    uint N, uint K, uint nb, uint n, bool valid_n, uint l16) {
    \\  float facc[TM];
    \\  #pragma unroll
    \\  for (uint m = 0u; m < TM; ++m) facc[m] = 0.0f;
    \\
    \\  uint kb = 0u;
    \\  if constexpr (UNROLL2) {
    \\    for (; kb + 1u < nb; kb += 2u) {
    \\      const uint ko0 = kb * 128u + l16 * 8u;
    \\      const uint ko1 = ko0 + 128u;
    \\      const uint32_t l0 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
    \\      const uint32_t h0 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
    \\      const uint32_t l1 = valid_n ? lo4_32[(kb + 1u) * 16u + l16] : 0u;
    \\      const uint32_t h1 = valid_n ? uint(hi2_16[(kb + 1u) * 16u + l16]) : 0u;
    \\      float4 w00, w01, w10, w11;
    \\      sioq_hi6_lut64_unpack_f4(lut, l0, h0, w00, w01);
    \\      sioq_hi6_lut64_unpack_f4(lut, l1, h1, w10, w11);
    \\      const float ws0 = valid_n ? float(s_row[kb]) : 0.0f;
    \\      const float ws1 = valid_n ? float(s_row[kb + 1u]) : 0.0f;
    \\
    \\      float d0[TM], d1[TM];
    \\      #pragma unroll
    \\      for (uint m = 0u; m < TM; ++m) {
    \\        const uint2 au0 = *(const device uint2*)(act_i8 + size_t(m) * K + ko0);
    \\        d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
    \\                metal::dot(float4(as_type<char4>(au0.y)), w01);
    \\      }
    \\      #pragma unroll
    \\      for (uint m = 0u; m < TM; ++m) {
    \\        const uint2 au1 = *(const device uint2*)(act_i8 + size_t(m) * K + ko1);
    \\        d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
    \\                metal::dot(float4(as_type<char4>(au1.y)), w11);
    \\      }
    \\
    \\      uint mi = 0u;
    \\      #pragma unroll
    \\      for (; mi + 4u <= TM; mi += 4u) {
    \\        const float4 s0 = sioq_hi6_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
    \\        const float4 s1 = sioq_hi6_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
    \\        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
    \\        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
    \\      }
    \\      #pragma unroll
    \\      for (; mi + 2u <= TM; mi += 2u) {
    \\        const float2 s0 = sioq_hi6_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
    \\        const float2 s1 = sioq_hi6_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
    \\        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
    \\        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
    \\      }
    \\      if (mi < TM) {
    \\        d0[mi] = sioq_hi6_half_simd_sum_f(d0[mi]);
    \\        d1[mi] = sioq_hi6_half_simd_sum_f(d1[mi]);
    \\      }
    \\
    \\      #pragma unroll
    \\      for (uint m = 0u; m < TM; ++m) {
    \\        facc[m] += (d0[m] * act_scales_b[size_t(m) * nb + kb]) * ws0;
    \\        facc[m] += (d1[m] * act_scales_b[size_t(m) * nb + kb + 1u]) * ws1;
    \\      }
    \\    }
    \\  }
    \\
    \\  for (; kb < nb; ++kb) {
    \\    const uint ko = kb * 128u + l16 * 8u;
    \\    const uint32_t l32 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
    \\    const uint32_t h16 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
    \\    float4 w0, w1;
    \\    sioq_hi6_lut64_unpack_f4(lut, l32, h16, w0, w1);
    \\    const float ws = valid_n ? float(s_row[kb]) : 0.0f;
    \\
    \\    float ds[TM];
    \\    #pragma unroll
    \\    for (uint m = 0u; m < TM; ++m) {
    \\      const uint2 au = *(const device uint2*)(act_i8 + size_t(m) * K + ko);
    \\      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
    \\              metal::dot(float4(as_type<char4>(au.y)), w1);
    \\    }
    \\
    \\    uint mi = 0u;
    \\    #pragma unroll
    \\    for (; mi + 4u <= TM; mi += 4u) {
    \\      const float4 s4 = sioq_hi6_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
    \\      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    \\    }
    \\    #pragma unroll
    \\    for (; mi + 2u <= TM; mi += 2u) {
    \\      const float2 s2 = sioq_hi6_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
    \\      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    \\    }
    \\    if (mi < TM) {
    \\      ds[mi] = sioq_hi6_half_simd_sum_f(ds[mi]);
    \\    }
    \\
    \\    #pragma unroll
    \\    for (uint m = 0u; m < TM; ++m) {
    \\      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    \\    }
    \\  }
    \\
    \\  if (valid_n && l16 == 0u) {
    \\    #pragma unroll
    \\    for (uint m = 0u; m < TM; ++m) out_C[size_t(m) * N + n] = facc[m];
    \\  }
    \\}
    \\
    \\[[kernel]] void k_sioq_hi6_lut64_decode(
    \\    const device int8_t*  act_i8        [[buffer(0)]],
    \\    const device float*   act_scales_b  [[buffer(1)]],
    \\    const device uint8_t* codes         [[buffer(2)]],
    \\    const device uint8_t* scales_packed [[buffer(3)]],
    \\    device float*         out_C         [[buffer(4)]],
    \\    constant SioqV09GemmArgs& a         [[buffer(5)]],
    \\    uint3 tgid                          [[threadgroup_position_in_grid]],
    \\    uint  sg                            [[simdgroup_index_in_threadgroup]],
    \\    uint  lane                          [[thread_index_in_simdgroup]]) {
    \\  if (a.M == 0u || a.M > 8u) return;
    \\  const device int8_t* lut = (const device int8_t*)scales_packed;
    \\
    \\  const uint half_sg   = lane >> 4u;
    \\  const uint l16       = lane & 15u;
    \\  const uint n_sg_base = tgid.x * 8u + sg * 2u;
    \\  if (n_sg_base >= a.N) return;
    \\  const uint n         = n_sg_base + half_sg;
    \\  const bool valid_n   = (n < a.N);
    \\  const uint n_safe    = valid_n ? n : 0u;
    \\
    \\  const uint K = a.K;
    \\  const uint nb = K >> 7u;
    \\  const uint lo_bytes = K >> 1u;
    \\  const uint row_bytes = lo_bytes + (K >> 2u);
    \\  const device uint32_t* lo4_32 = (const device uint32_t*)(codes + size_t(n_safe) * row_bytes);
    \\  const device uint16_t* hi2_16 = (const device uint16_t*)(codes + size_t(n_safe) * row_bytes + lo_bytes);
    \\  const device half*     s_row  = (const device half*)(scales_packed + 64u) + size_t(n_safe) * nb;
    \\
    \\  switch (a.M) {
    \\    case 1u: sioq_hi6_lut64_decode_impl<1u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    \\    case 2u: sioq_hi6_lut64_decode_impl<2u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    \\    case 3u: sioq_hi6_lut64_decode_impl<3u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    \\    case 4u: sioq_hi6_lut64_decode_impl<4u, true >(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    \\    case 5u: sioq_hi6_lut64_decode_impl<5u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    \\    case 6u: sioq_hi6_lut64_decode_impl<6u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    \\    case 7u: sioq_hi6_lut64_decode_impl<7u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    \\    default: sioq_hi6_lut64_decode_impl<8u, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, lut, out_C, a.N, K, nb, n, valid_n, l16); break;
    \\  }
    \\}
    \\
    \\inline void sioq_fwht128_exact_simd4(thread float4& v, uint lane) {
    \\  { float a = v.x, b = v.y; v.x = a + b; v.y = a - b; }
    \\  { float a = v.z, b = v.w; v.z = a + b; v.w = a - b; }
    \\  { float a = v.x, b = v.z; v.x = a + b; v.z = a - b; }
    \\  { float a = v.y, b = v.w; v.y = a + b; v.w = a - b; }
    \\  #pragma unroll
    \\  for (uint m = 1u; m <= 16u; m <<= 1u) {
    \\    const bool hi = (lane & m) != 0u;
    \\    const float4 p = simd_shuffle_xor(v, ushort(m));
    \\    v = hi ? (p - v) : (v + p);
    \\  }
    \\  constexpr float inv_sqrt128 = 0.088388347648318443f;
    \\  v *= inv_sqrt128;
    \\}
    \\
    \\[[kernel]] void k_sioq_rmsnorm_fwht128_quant_i8_blk128(
    \\    const device float*           x_in          [[buffer(0)]],
    \\    const device float*           norm_w        [[buffer(1)]],
    \\    const device float*           rot_signs     [[buffer(2)]],
    \\    device int8_t*                act_i8        [[buffer(3)]],
    \\    device float*                 act_scales_b  [[buffer(4)]],
    \\    constant SioqRmsFwhtQuantArgs& a            [[buffer(5)]],
    \\    uint3 tgid                                  [[threadgroup_position_in_grid]],
    \\    uint  sg                                    [[simdgroup_index_in_threadgroup]],
    \\    uint  lane                                  [[thread_index_in_simdgroup]]) {
    \\  const uint row = tgid.x;
    \\  if (row >= a.M || a.K == 0u || (a.K & 127u) != 0u) return;
    \\
    \\  const uint K = a.K;
    \\  const uint nb = K >> 7u;
    \\  const bool use_nw = (a.flags & 1u) != 0u;
    \\  const bool use_rs = (a.flags & 2u) != 0u;
    \\  const device float* x_row = x_in + size_t(row) * K;
    \\  device int8_t*      q_row = act_i8 + size_t(row) * K;
    \\  device float*       s_row = act_scales_b + size_t(row) * nb;
    \\
    \\  float ss = 0.0f;
    \\  for (uint kb = sg; kb < nb; kb += 4u) {
    \\    const uint off = (kb << 7u) + (lane << 2u);
    \\    const float4 xv = *(const device float4*)(x_row + off);
    \\    ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    \\  }
    \\  ss += simd_shuffle_xor(ss, 16u);
    \\  ss += simd_shuffle_xor(ss, 8u);
    \\  ss += simd_shuffle_xor(ss, 4u);
    \\  ss += simd_shuffle_xor(ss, 2u);
    \\  ss += simd_shuffle_xor(ss, 1u);
    \\
    \\  threadgroup float tg_ss[4];
    \\  if (lane == 0u) tg_ss[sg] = ss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float total_ss = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]);
    \\  const float inv_rms = 1.0f / metal::sqrt(total_ss / float(K) + a.eps);
    \\
    \\  for (uint kb = sg; kb < nb; kb += 4u) {
    \\    const uint off = (kb << 7u) + (lane << 2u);
    \\    float4 v = *(const device float4*)(x_row + off);
    \\    if (use_nw) v *= *(const device float4*)(norm_w + off);
    \\    v *= inv_rms;
    \\    if (use_rs) v *= *(const device float4*)(rot_signs + off);
    \\
    \\    sioq_fwht128_exact_simd4(v, lane);
    \\
    \\    float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
    \\                            metal::max(metal::abs(v.z), metal::abs(v.w)));
    \\    amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
    \\    amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
    \\    amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
    \\    amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
    \\    amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    \\
    \\    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    \\    const float inv_sc = 1.0f / sc;
    \\    if (lane == 0u) s_row[kb] = sc;
    \\
    \\    const char4 q4 = char4(
    \\        int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
    \\        int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
    \\        int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
    \\        int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    \\    *(device char4*)(q_row + off) = q4;
    \\  }
    \\}
    \\
    \\// HSQ4-Gauss-G16-U4 Decode (bcb8855): 8 rows/TG, 2 rows/SG, int32_t exact accumulation (0-ULP).
    \\inline void sioq_hsq4_g16_unpack16_f4(
    \\    const constant int8_t* rl,
    \\    uint32_t c0,
    \\    uint32_t c1,
    \\    thread float4& w0,
    \\    thread float4& w1,
    \\    thread float4& w2,
    \\    thread float4& w3) {
    \\  w0 = float4(float(rl[(c0 >>  0u) & 0x0Fu]), float(rl[(c0 >>  4u) & 0x0Fu]),
    \\              float(rl[(c0 >>  8u) & 0x0Fu]), float(rl[(c0 >> 12u) & 0x0Fu]));
    \\  w1 = float4(float(rl[(c0 >> 16u) & 0x0Fu]), float(rl[(c0 >> 20u) & 0x0Fu]),
    \\              float(rl[(c0 >> 24u) & 0x0Fu]), float(rl[(c0 >> 28u) & 0x0Fu]));
    \\  w2 = float4(float(rl[(c1 >>  0u) & 0x0Fu]), float(rl[(c1 >>  4u) & 0x0Fu]),
    \\              float(rl[(c1 >>  8u) & 0x0Fu]), float(rl[(c1 >> 12u) & 0x0Fu]));
    \\  w3 = float4(float(rl[(c1 >> 16u) & 0x0Fu]), float(rl[(c1 >> 20u) & 0x0Fu]),
    \\              float(rl[(c1 >> 24u) & 0x0Fu]), float(rl[(c1 >> 28u) & 0x0Fu]));
    \\}
    \\
    \\template <uint TM>
    \\inline void sioq_hsq4_g16_decode_impl(
    \\    const device int8_t*  act_i8,
    \\    const device float*   act_scale,
    \\    const device uint4*   wc_row4,
    \\    const device uint8_t* ws_row,
    \\    float                 sup,
    \\    device float*         out_C,
    \\    uint N, uint K, uint n_b32, uint n, bool valid_n, uint l16) {
    \\  int32_t acc[TM];
    \\  #pragma unroll
    \\  for (uint m = 0u; m < TM; ++m) acc[m] = 0;
    \\
    \\  for (uint b32 = l16; b32 < n_b32; b32 += 16u) {
    \\    const uint4 cp = valid_n ? wc_row4[b32] : uint4(0u);
    \\    const uint8_t sp = valid_n ? ws_row[b32] : 0u;
    \\    const uint ko = b32 * 32u;
    \\    {
    \\      const constant int8_t* rl0 = SIOQ_V096_HSQ4_G16_TAB + (uint32_t(sp & 0x0Fu) << 4u);
    \\      float4 w0, w1, w2, w3;
    \\      sioq_hsq4_g16_unpack16_f4(rl0, cp.x, cp.y, w0, w1, w2, w3);
    \\      #pragma unroll
    \\      for (uint m = 0u; m < TM; ++m) {
    \\        const uint4 a0 = *(const device uint4*)(act_i8 + size_t(m) * K + ko);
    \\        const float d0 =
    \\            (metal::dot(float4(as_type<char4>(a0.x)), w0) +
    \\             metal::dot(float4(as_type<char4>(a0.y)), w1)) +
    \\            (metal::dot(float4(as_type<char4>(a0.z)), w2) +
    \\             metal::dot(float4(as_type<char4>(a0.w)), w3));
    \\        acc[m] += int32_t(d0);
    \\      }
    \\    }
    \\    {
    \\      const constant int8_t* rl1 = SIOQ_V096_HSQ4_G16_TAB + (uint32_t(sp >> 4u) << 4u);
    \\      float4 w0, w1, w2, w3;
    \\      sioq_hsq4_g16_unpack16_f4(rl1, cp.z, cp.w, w0, w1, w2, w3);
    \\      #pragma unroll
    \\      for (uint m = 0u; m < TM; ++m) {
    \\        const uint4 a1 = *(const device uint4*)(act_i8 + size_t(m) * K + ko + 16u);
    \\        const float d1 =
    \\            (metal::dot(float4(as_type<char4>(a1.x)), w0) +
    \\             metal::dot(float4(as_type<char4>(a1.y)), w1)) +
    \\            (metal::dot(float4(as_type<char4>(a1.z)), w2) +
    \\             metal::dot(float4(as_type<char4>(a1.w)), w3));
    \\        acc[m] += int32_t(d1);
    \\      }
    \\    }
    \\  }
    \\
    \\  #pragma unroll
    \\  for (uint m = 0u; m < TM; ++m) {
    \\    const int32_t sum = sioq_hi6_half_simd_sum(acc[m]);
    \\    if (valid_n && l16 == 0u) {
    \\      out_C[size_t(m) * N + n] = (float(sum) * act_scale[m]) * sup;
    \\    }
    \\  }
    \\}
    \\
    \\[[kernel]] void k_sioq_hsq4_g16_decode(
    \\    const device int8_t*  act_i8      [[buffer(0)]],
    \\    const device float*   act_scale   [[buffer(1)]],
    \\    const device uint8_t* hsq_codes   [[buffer(2)]],
    \\    const device uint8_t* hsq_scales  [[buffer(3)]],
    \\    device float*         out_C       [[buffer(4)]],
    \\    constant SioqV09GemmArgs& a       [[buffer(5)]],
    \\    uint3 tgid                        [[threadgroup_position_in_grid]],
    \\    uint  sg                          [[simdgroup_index_in_threadgroup]],
    \\    uint  lane                        [[thread_index_in_simdgroup]]) {
    \\  if (a.M == 0u || a.M > 8u || a.K == 0u || (a.K & 127u) != 0u) return;
    \\
    \\  const uint half_sg   = lane >> 4u;
    \\  const uint l16       = lane & 15u;
    \\  const uint n_sg_base = tgid.x * 8u + sg * 2u;
    \\  if (n_sg_base >= a.N) return;
    \\  const uint n         = n_sg_base + half_sg;
    \\  const bool valid_n   = (n < a.N);
    \\  const uint n_safe    = valid_n ? n : 0u;
    \\
    \\  const uint K = a.K;
    \\  const uint n_b32 = K >> 5u;
    \\  const device half*    super_f16 = (const device half*)hsq_scales;
    \\  const device uint8_t* sub_u4    = hsq_scales + size_t(a.N) * 2u;
    \\  const device uint4*   wc_row4   = (const device uint4*)(hsq_codes + size_t(n_safe) * (K >> 1u));
    \\  const device uint8_t* ws_row    = sub_u4 + size_t(n_safe) * n_b32;
    \\  const float sup = valid_n ? float(super_f16[n_safe]) : 0.0f;
    \\
    \\  switch (a.M) {
    \\    case 1u: sioq_hsq4_g16_decode_impl<1u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    \\    case 2u: sioq_hsq4_g16_decode_impl<2u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    \\    case 3u: sioq_hsq4_g16_decode_impl<3u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    \\    case 4u: sioq_hsq4_g16_decode_impl<4u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    \\    case 5u: sioq_hsq4_g16_decode_impl<5u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    \\    case 6u: sioq_hsq4_g16_decode_impl<6u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    \\    case 7u: sioq_hsq4_g16_decode_impl<7u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    \\    default: sioq_hsq4_g16_decode_impl<8u>(act_i8, act_scale, wc_row4, ws_row, sup, out_C, a.N, K, n_b32, n, valid_n, l16); break;
    \\  }
    \\}
    \\
    \\template <uint NW>
    \\inline void sioq_v097_load_stripe_words(const device uint32_t* sg_ptr, uint lane, thread uint32_t (&w)[NW]) {
    \\  uint off = 0u;
    \\  HINT_UNROLL
    \\  for (uint s = 0u; s < NW / 4u; ++s) {
    \\    const uint4 v = *(const device uint4*)(sg_ptr + off + lane * 4u);
    \\    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    \\    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    \\    off += 128u;
    \\  }
    \\  if constexpr ((NW & 2u) != 0u) {
    \\    const uint2 v = *(const device uint2*)(sg_ptr + off + lane * 2u);
    \\    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    \\    off += 64u;
    \\  }
    \\  if constexpr ((NW & 1u) != 0u) {
    \\    w[NW - 1u] = sg_ptr[off + lane];
    \\  }
    \\}
    \\
    \\inline float sioq_v097_trellis_scale_raw(
    \\    const device uint8_t* w_scales_raw,
    \\    uint n_col, uint N, uint kb, uint nb, uint scale_sel) {
    \\  const device half* h_base = (const device half*)w_scales_raw;
    \\  if (scale_sel == 2u) {
    \\    return float(h_base[size_t(n_col) * nb + kb]);
    \\  }
    \\  if (scale_sel == 1u) {
    \\    const float sup = float(h_base[n_col]);
    \\    const uint sub_row_bytes = (nb + 1u) >> 1u;
    \\    const device uint8_t* sub_u4 = w_scales_raw + size_t(N) * 2u;
    \\    const uint8_t by = sub_u4[size_t(n_col) * sub_row_bytes + (kb >> 1u)];
    \\    const uint nib = (kb & 1u) ? (by >> 4u) : (by & 0x0Fu);
    \\    return sup * (float(nib + 1u) * 0.0625f);
    \\  }
    \\  return float(h_base[size_t(n_col >> 7u) * nb + kb]);
    \\}
    \\
    \\// SLAB_TRELLIS_I8 (tier=19) Variable-Rate 128-Neuron Slab Decode (bcb8855, M=1..8).
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3>
    \\inline void sioq_slab_decode_rate_cpt_i8_m1(
    \\    const device int8_t*   act_i8,
    \\    const device float*    act_scale,
    \\    const device uint32_t* slab_words,
    \\    const device uint8_t*  w_scales_raw,
    \\    device float*          out_C,
    \\    uint N, uint K, uint nb,
    \\    uint n, uint sg_in_slab, uint scale_sel,
    \\    bool row_contig, bool is_s12, bool is_blk128_act,
    \\    uint sg, uint lane,
    \\    threadgroup float (&tg_pf)[8][32]) {
    \\  const uint lr = sg_in_slab * 32u + lane;
    \\  const uint state_mask = is_s12 ? 0x0FFFu : 0xFFFFu;
    \\  const uint state_shift = is_s12 ? 4u : 0u;
    \\  constexpr uint SG_WORDS = NW * 32u;
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint P[4] = { P0, P1, P2, P3 };
    \\
    \\  float f_acc = 0.0f;
    \\  for (uint b = sg; b < nb; b += 8u) {
    \\    uint32_t w[NW];
    \\    if (!row_contig) {
    \\      sioq_v097_load_stripe_words<NW>(slab_words + (size_t(sg_in_slab) * nb + b) * SG_WORDS, lane, w);
    \\    } else {
    \\      const device uint32_t* rw = slab_words + (size_t(lr) * nb + b) * NW;
    \\      HINT_UNROLL
    \\      for (uint wi = 0u; wi < NW; ++wi) w[wi] = rw[wi];
    \\    }
    \\    const device char4* ab4 = (const device char4*)(act_i8 + size_t(b) * 128u);
    \\    int32_t blk_acc = 0;
    \\    HINT_UNROLL
    \\    for (uint g = 0u; g < 32u; ++g) {
    \\      const char4 av = ab4[g];
    \\      uint base_eb = g * STEP4;
    \\      int wv[4];
    \\      HINT_UNROLL
    \\      for (uint j = 0u; j < 4u; ++j) {
    \\        base_eb += P[j];
    \\        const uint bp = TOTAL_BITS - base_eb;
    \\        const uint wi = bp >> 5u;
    \\        const uint bo = bp & 31u;
    \\        uint val = w[wi] >> bo;
    \\        if (bo > 16u) {
    \\          const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\          val |= w[wi1] << (32u - bo);
    \\        }
    \\        const uint16_t st16 = uint16_t((val & state_mask) << state_shift);
    \\        wv[j] = int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(st16)]);
    \\      }
    \\      blk_acc += int32_t(av.x) * wv[0] + int32_t(av.y) * wv[1]
    \\               + int32_t(av.z) * wv[2] + int32_t(av.w) * wv[3];
    \\    }
    \\    const float ws = sioq_v097_trellis_scale_raw(w_scales_raw, n, N, b, nb, scale_sel);
    \\    f_acc += is_blk128_act ? ((float(blk_acc) * act_scale[b]) * ws) : (float(blk_acc) * ws);
    \\  }
    \\  tg_pf[sg][lane] = f_acc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg == 0u) {
    \\    const float sum = ((tg_pf[0][lane] + tg_pf[1][lane]) + (tg_pf[2][lane] + tg_pf[3][lane]))
    \\                    + ((tg_pf[4][lane] + tg_pf[5][lane]) + (tg_pf[6][lane] + tg_pf[7][lane]));
    \\    out_C[n] = is_blk128_act ? sum : (sum * act_scale[0]);
    \\  }
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3>
    \\inline void sioq_slab_decode_rate_impl(
    \\    const device int8_t*   act_i8,
    \\    const device float*    act_scale,
    \\    const device uint32_t* slab_words,
    \\    const device uint8_t*  w_scales_raw,
    \\    device float*          out_C,
    \\    constant SioqSlabDecodeArgs& a,
    \\    uint n,
    \\    uint sg_in_slab,
    \\    uint scale_sel,
    \\    uint codebook,
    \\    uint sg,
    \\    uint lane,
    \\    threadgroup float (&tg_pf)[8][32]) {
    \\  const uint M = a.M;
    \\  const uint N = a.N;
    \\  const uint K = a.K;
    \\  const uint nb = K >> 7u;
    \\  const uint lr = sg_in_slab * 32u + lane;
    \\  const bool row_contig = (a.flags & 1u) != 0u;
    \\  const bool is_s12 = (a.state_bits == 12u);
    \\  const bool is_blk128_act = (a.act_mode == 1u);
    \\
    \\  if (codebook == 1u && M == 1u) {
    \\    sioq_slab_decode_rate_cpt_i8_m1<NW, P0, P1, P2, P3>(
    \\        act_i8, act_scale, slab_words, w_scales_raw, out_C,
    \\        N, K, nb, n, sg_in_slab, scale_sel, row_contig, is_s12, is_blk128_act,
    \\        sg, lane, tg_pf);
    \\    return;
    \\  }
    \\
    \\  const uint state_mask = is_s12 ? 0x0FFFu : 0xFFFFu;
    \\  const uint state_shift = is_s12 ? 4u : 0u;
    \\  constexpr uint SG_WORDS = NW * 32u;
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint P[4] = { P0, P1, P2, P3 };
    \\
    \\  float f_acc[8];
    \\  #pragma unroll
    \\  for (uint m = 0u; m < 8u; ++m) f_acc[m] = 0.0f;
    \\
    \\  for (uint b = sg; b < nb; b += 8u) {
    \\    uint32_t w[NW];
    \\    if (!row_contig) {
    \\      sioq_v097_load_stripe_words<NW>(slab_words + (size_t(sg_in_slab) * nb + b) * SG_WORDS, lane, w);
    \\    } else {
    \\      const device uint32_t* rw = slab_words + (size_t(lr) * nb + b) * NW;
    \\      HINT_UNROLL
    \\      for (uint wi = 0u; wi < NW; ++wi) w[wi] = rw[wi];
    \\    }
    \\    const float ws = sioq_v097_trellis_scale_raw(w_scales_raw, n, N, b, nb, scale_sel);
    \\    const uint ko = b * 128u;
    \\
    \\    if (codebook == 2u) {
    \\      float blk_f32[8];
    \\      #pragma unroll
    \\      for (uint m = 0u; m < 8u; ++m) blk_f32[m] = 0.0f;
    \\      for (uint g = 0u; g < 32u; ++g) {
    \\        uint base_eb = g * STEP4;
    \\        float4 wv;
    \\        HINT_UNROLL
    \\        for (uint j = 0u; j < 4u; ++j) {
    \\          base_eb += P[j];
    \\          const uint bp = TOTAL_BITS - base_eb;
    \\          const uint wi = bp >> 5u;
    \\          const uint bo = bp & 31u;
    \\          uint val = w[wi] >> bo;
    \\          if (bo > 16u) {
    \\            const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\            val |= w[wi1] << (32u - bo);
    \\          }
    \\          const uint16_t st16 = uint16_t((val & state_mask) << state_shift);
    \\          wv[j] = sioq_v098_e4m3_to_f32(SIOQ_V098_CPT_LUT_FP8[sioq_v093_cpt_idx(st16)]);
    \\        }
    \\        #pragma unroll
    \\        for (uint m = 0u; m < 8u; ++m) {
    \\          if (m < M) {
    \\            const char4 av = *(const device char4*)(act_i8 + size_t(m) * K + ko + g * 4u);
    \\            blk_f32[m] += metal::dot(float4(av), wv);
    \\          }
    \\        }
    \\      }
    \\      #pragma unroll
    \\      for (uint m = 0u; m < 8u; ++m) {
    \\        if (m < M) {
    \\          f_acc[m] += is_blk128_act
    \\              ? ((blk_f32[m] * act_scale[size_t(m) * nb + b]) * ws)
    \\              : (blk_f32[m] * ws);
    \\        }
    \\      }
    \\    } else {
    \\      int32_t blk_i32[8];
    \\      #pragma unroll
    \\      for (uint m = 0u; m < 8u; ++m) blk_i32[m] = 0;
    \\      for (uint g = 0u; g < 32u; ++g) {
    \\        uint base_eb = g * STEP4;
    \\        int wv[4];
    \\        HINT_UNROLL
    \\        for (uint j = 0u; j < 4u; ++j) {
    \\          base_eb += P[j];
    \\          const uint bp = TOTAL_BITS - base_eb;
    \\          const uint wi = bp >> 5u;
    \\          const uint bo = bp & 31u;
    \\          uint val = w[wi] >> bo;
    \\          if (bo > 16u) {
    \\            const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\            val |= w[wi1] << (32u - bo);
    \\          }
    \\          const uint16_t st16 = uint16_t((val & state_mask) << state_shift);
    \\          wv[j] = (codebook == 1u)
    \\              ? int(SIOQ_V093_CPT_LUT_I8[sioq_v093_cpt_idx(st16)])
    \\              : int(sioq_v09_pop25_i8(st16));
    \\        }
    \\        #pragma unroll
    \\        for (uint m = 0u; m < 8u; ++m) {
    \\          if (m < M) {
    \\            const char4 av = *(const device char4*)(act_i8 + size_t(m) * K + ko + g * 4u);
    \\            blk_i32[m] += int32_t(av.x) * wv[0] + int32_t(av.y) * wv[1]
    \\                        + int32_t(av.z) * wv[2] + int32_t(av.w) * wv[3];
    \\          }
    \\        }
    \\      }
    \\      #pragma unroll
    \\      for (uint m = 0u; m < 8u; ++m) {
    \\        if (m < M) {
    \\          f_acc[m] += is_blk128_act
    \\              ? ((float(blk_i32[m]) * act_scale[size_t(m) * nb + b]) * ws)
    \\              : (float(blk_i32[m]) * ws);
    \\        }
    \\      }
    \\    }
    \\  }
    \\
    \\  #pragma unroll
    \\  for (uint m = 0u; m < 8u; ++m) {
    \\    if (m < M) {
    \\      tg_pf[sg][lane] = f_acc[m];
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (sg == 0u) {
    \\        const float sum = ((tg_pf[0][lane] + tg_pf[1][lane]) + (tg_pf[2][lane] + tg_pf[3][lane]))
    \\                        + ((tg_pf[4][lane] + tg_pf[5][lane]) + (tg_pf[6][lane] + tg_pf[7][lane]));
    \\        out_C[size_t(m) * N + n] = is_blk128_act ? sum : (sum * act_scale[m]);
    \\      }
    \\      if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void k_sioq_slab_trellis_decode(
    \\    const device int8_t*       act_i8       [[buffer(0)]],
    \\    const device float*        act_scale    [[buffer(1)]],
    \\    const device uint8_t*      data         [[buffer(2)]],
    \\    const device uint8_t*      w_scales_raw [[buffer(3)]],
    \\    const device SioqSlabDesc* slabs        [[buffer(4)]],
    \\    device float*              out_C        [[buffer(5)]],
    \\    constant SioqSlabDecodeArgs& a          [[buffer(6)]],
    \\    uint3 tgid                              [[threadgroup_position_in_grid]],
    \\    uint  sg                                [[simdgroup_index_in_threadgroup]],
    \\    uint  lane                              [[thread_index_in_simdgroup]]) {
    \\  if (a.M == 0u || a.M > 8u || a.N == 0u || a.K == 0u ||
    \\      (a.N & 127u) != 0u || (a.K & 127u) != 0u) return;
    \\  if (a.state_bits != 12u && a.state_bits != 16u) return;
    \\
    \\  const uint scale_sel =
    \\      (a.scale_mode == 16u) ? 2u :
    \\      (a.scale_mode == 17u) ? 1u :
    \\      (a.scale_mode == 1u)  ? 0u : 255u;
    \\  if (scale_sel == 255u) return;
    \\
    \\  const uint sg_row = tgid.x;
    \\  const uint slab_idx = sg_row >> 2u;
    \\  if (slab_idx >= (a.N >> 7u)) return;
    \\
    \\  const SioqSlabDesc sd = slabs[slab_idx];
    \\  const uint cb = uint(sd.codebook);
    \\  if (cb != 1u && cb != 2u && cb != 8u) return;
    \\
    \\  const uint sg_in_slab = sg_row & 3u;
    \\  const uint n = sg_row * 32u + lane;
    \\  const device uint32_t* slab_words = (const device uint32_t*)(data + sd.data_rel_off);
    \\
    \\  threadgroup float tg_pf[8][32];
    \\  switch (uint(sd.rate_q4)) {
    \\    case  8u: sioq_slab_decode_rate_impl< 8u, 2u, 2u, 2u, 2u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    \\    case  9u: sioq_slab_decode_rate_impl< 9u, 2u, 2u, 2u, 3u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    \\    case 10u: sioq_slab_decode_rate_impl<10u, 2u, 3u, 2u, 3u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    \\    case 11u: sioq_slab_decode_rate_impl<11u, 2u, 3u, 3u, 3u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    \\    case 12u: sioq_slab_decode_rate_impl<12u, 3u, 3u, 3u, 3u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    \\    case 13u: sioq_slab_decode_rate_impl<13u, 3u, 3u, 3u, 4u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    \\    case 14u: sioq_slab_decode_rate_impl<14u, 3u, 4u, 3u, 4u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    \\    case 16u: sioq_slab_decode_rate_impl<16u, 4u, 4u, 4u, 4u>(act_i8, act_scale, slab_words, w_scales_raw, out_C, a, n, sg_in_slab, scale_sel, cb, sg, lane, tg_pf); break;
    \\    default: break;
    \\  }
    \\}
    \\
    \\// Qwen4 BF16 -> signed FWHT(NONE / H128 / HWIDE) -> INT8 (blk128 or per-row scales).
    \\// Grid: (M, 1, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sioq_bf16_fwht_quant_i8(
    \\    const device bfloat*      X          [[buffer(0)]],
    \\    const device float*       rot_signs  [[buffer(1)]],
    \\    device int8_t*            act_i8     [[buffer(2)]],
    \\    device float*             act_scales [[buffer(3)]],
    \\    constant Q4SioqQuantArgs& a          [[buffer(4)]],
    \\    uint                      row        [[threadgroup_position_in_grid]],
    \\    uint                      sg         [[simdgroup_index_in_threadgroup]],
    \\    uint                      lane       [[thread_index_in_simdgroup]]) {
    \\  if (row >= a.M || a.K == 0u || (a.K & 127u) != 0u) return;
    \\  const uint K = a.K;
    \\  const uint nb = K >> 7u;
    \\  const uint rw = a.rot_width;
    \\  const bool use_rs = (a.flags & 1u) != 0u;
    \\  const bool blk128 = (a.flags & 2u) != 0u;
    \\  const uint tid = sg * 32u + lane;
    \\  const device bfloat* x_row = X + size_t(row) * K;
    \\  device int8_t* q_row = act_i8 + size_t(row) * K;
    \\
    \\  if (rw == 128u && blk128) {
    \\    device float* s_row = act_scales + size_t(row) * nb;
    \\    for (uint kb = sg; kb < nb; kb += 4u) {
    \\      const uint off = (kb << 7u) + (lane << 2u);
    \\      const device bfloat* xp = x_row + off;
    \\      float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
    \\      if (use_rs) v *= *(const device float4*)(rot_signs + off);
    \\      sioq_fwht128_exact_simd4(v, lane);
    \\      float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
    \\                              metal::max(metal::abs(v.z), metal::abs(v.w)));
    \\      amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
    \\      amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
    \\      amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
    \\      amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
    \\      amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    \\      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    \\      const float inv_sc = 1.0f / sc;
    \\      if (lane == 0u) s_row[kb] = sc;
    \\      *(device char4*)(q_row + off) = char4(
    \\          int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
    \\          int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
    \\          int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
    \\          int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    \\    }
    \\    return;
    \\  }
    \\
    \\  threadgroup float tg[4096];
    \\  threadgroup float sg_max[4];
    \\  float local_max = 0.0f;
    \\  if (rw <= 1u) {
    \\    if (blk128) {
    \\      device float* s_row = act_scales + size_t(row) * nb;
    \\      for (uint kb = sg; kb < nb; kb += 4u) {
    \\        const uint off = (kb << 7u) + (lane << 2u);
    \\        const device bfloat* xp = x_row + off;
    \\        float4 v = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
    \\        float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
    \\                                metal::max(metal::abs(v.z), metal::abs(v.w)));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    \\        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    \\        const float inv_sc = 1.0f / sc;
    \\        if (lane == 0u) s_row[kb] = sc;
    \\        *(device char4*)(q_row + off) = char4(
    \\            int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
    \\            int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
    \\            int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
    \\            int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    \\      }
    \\      return;
    \\    }
    \\    for (uint i = tid; i < K; i += 128u) local_max = metal::max(local_max, metal::abs(float(x_row[i])));
    \\    const float sm = simd_max(local_max);
    \\    if (lane == 0u) sg_max[sg] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    \\    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\    if (tid == 0u) act_scales[row] = sc;
    \\    for (uint i = tid; i < K; i += 128u) q_row[i] = int8_t(metal::clamp(int(metal::rint(float(x_row[i]) * inv_sc)), -127, 127));
    \\    return;
    \\  }
    \\
    \\  // rw == 128 (per-row) or rw > 128 (HWIDE up to 4096)
    \\  const uint nblk = K / rw;
    \\  const float inv_sq = rsqrt(float(rw));
    \\  if (K <= 4096u) {
    \\    for (uint b = 0u; b < nblk; ++b) {
    \\      const uint c0 = b * rw;
    \\      for (uint i = tid; i < rw; i += 128u) {
    \\        float v = float(x_row[c0 + i]);
    \\        tg[c0 + i] = use_rs ? (v * rot_signs[c0 + i]) : v;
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
    \\          const float x0 = tg[i0], x1 = tg[i1];
    \\          tg[i0] = x0 + x1;
    \\          tg[i1] = x0 - x1;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\      for (uint i = tid; i < rw; i += 128u) {
    \\        const float v = tg[c0 + i] * inv_sq;
    \\        tg[c0 + i] = v;
    \\        local_max = metal::max(local_max, metal::abs(v));
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (blk128) {
    \\      device float* s_row = act_scales + size_t(row) * nb;
    \\      for (uint kb = sg; kb < nb; kb += 4u) {
    \\        const uint off = (kb << 7u) + (lane << 2u);
    \\        const float4 v = float4(tg[off], tg[off + 1u], tg[off + 2u], tg[off + 3u]);
    \\        float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
    \\                                metal::max(metal::abs(v.z), metal::abs(v.w)));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
    \\        amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    \\        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    \\        const float inv_sc = 1.0f / sc;
    \\        if (lane == 0u) s_row[kb] = sc;
    \\        *(device char4*)(q_row + off) = char4(
    \\            int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
    \\            int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
    \\            int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
    \\            int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    \\      }
    \\    } else {
    \\      const float sm = simd_max(local_max);
    \\      if (lane == 0u) sg_max[sg] = sm;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    \\      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\      const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\      if (tid == 0u) act_scales[row] = sc;
    \\      for (uint i = tid; i < K; i += 128u) q_row[i] = int8_t(metal::clamp(int(metal::rint(tg[i] * inv_sc)), -127, 127));
    \\    }
    \\  } else {
    \\    // K > 4096 fallback (two-pass per rot_width block)
    \\    for (uint pass = 0u; pass < (blk128 ? 1u : 2u); ++pass) {
    \\      float inv_sc_row = 0.0f;
    \\      if (!blk128 && pass == 1u) {
    \\        const float sm = simd_max(local_max);
    \\        if (lane == 0u) sg_max[sg] = sm;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    \\        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\        inv_sc_row = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\        if (tid == 0u) act_scales[row] = sc;
    \\      }
    \\      for (uint b = 0u; b < nblk; ++b) {
    \\        const uint c0 = b * rw;
    \\        for (uint i = tid; i < rw; i += 128u) {
    \\          float v = float(x_row[c0 + i]);
    \\          tg[i] = use_rs ? (v * rot_signs[c0 + i]) : v;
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
    \\            const float x0 = tg[i0], x1 = tg[i1];
    \\            tg[i0] = x0 + x1;
    \\            tg[i1] = x0 - x1;
    \\          }
    \\          threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\        if (blk128) {
    \\          device float* s_row = act_scales + size_t(row) * nb;
    \\          const uint sub_nb = rw >> 7u;
    \\          for (uint sb = sg; sb < sub_nb; sb += 4u) {
    \\            const uint loc = (sb << 7u) + (lane << 2u);
    \\            const float4 v = float4(tg[loc], tg[loc + 1u], tg[loc + 2u], tg[loc + 3u]) * inv_sq;
    \\            float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
    \\                                    metal::max(metal::abs(v.z), metal::abs(v.w)));
    \\            amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
    \\            amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
    \\            amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
    \\            amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
    \\            amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
    \\            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    \\            const float inv_sc = 1.0f / sc;
    \\            if (lane == 0u) s_row[(c0 >> 7u) + sb] = sc;
    \\            *(device char4*)(q_row + c0 + loc) = char4(
    \\                int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
    \\                int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
    \\                int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
    \\                int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
    \\          }
    \\        } else if (pass == 0u) {
    \\          for (uint i = tid; i < rw; i += 128u) local_max = metal::max(local_max, metal::abs(tg[i] * inv_sq));
    \\        } else {
    \\          for (uint i = tid; i < rw; i += 128u) {
    \\            q_row[c0 + i] = int8_t(metal::clamp(int(metal::rint((tg[i] * inv_sq) * inv_sc_row)), -127, 127));
    \\          }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\[[kernel]] void q4_sioq_f32_to_bf16(
    \\    const device float*     src [[buffer(0)]],
    \\    device bfloat*          dst [[buffer(1)]],
    \\    constant Q4SioqCastArgs& a  [[buffer(2)]],
    \\    uint2                   gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.N || gid.y >= a.M) return;
    \\  dst[ulong(a.row_off + gid.y) * ulong(a.ldy) + ulong(a.col_off) + gid.x] = bfloat(src[ulong(gid.y) * ulong(a.N) + gid.x]);
    \\}
    \\
    \\// Left inverse FWHT-128 unrotation (y = D_L * H_128 * y_rot) for 2D-rotated tier=19 SoftWater lm_head.
    \\// 1 simdgroup (32 threads x float4 = 128 elements) per (slab, row).
    \\[[kernel]] void q4_sioq_fwht128_left_unrot_bf16(
    \\    const device float*     src     [[buffer(0)]],
    \\    const device float*     signs_l [[buffer(1)]],
    \\    device bfloat*          dst     [[buffer(2)]],
    \\    constant Q4SioqCastArgs& a      [[buffer(3)]],
    \\    uint3                   tgid    [[threadgroup_position_in_grid]],
    \\    uint                    lane    [[thread_index_in_simdgroup]]) {
    \\  const uint col0 = tgid.x << 7u;
    \\  const uint m = tgid.y;
    \\  if (m >= a.M || col0 + 128u > a.N) return;
    \\  const uint off = col0 + (lane << 2u);
    \\  float4 v = *(const device float4*)(src + ulong(m) * ulong(a.N) + off);
    \\  sioq_fwht128_exact_simd4(v, lane);
    \\  const float4 sl = *(const device float4*)(signs_l + off);
    \\  v *= sl;
    \\  device bfloat* out = dst + ulong(a.row_off + m) * ulong(a.ldy) + ulong(a.col_off) + off;
    \\  out[0] = bfloat(v.x);
    \\  out[1] = bfloat(v.y);
    \\  out[2] = bfloat(v.z);
    \\  out[3] = bfloat(v.w);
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

fn isValidSlabRate(rate_q4: u16) bool {
    return switch (rate_q4) {
        8, 9, 10, 11, 12, 13, 14, 16 => true,
        else => false,
    };
}

fn isValidSlabCodebook(cb: u16) bool {
    return cb == codebook_cpt_i8 or cb == codebook_cpt_fp8 or cb == codebook_pop25;
}

pub fn isSupportedHiDesc(ver_major: u16, ver_minor: u16, tier: u32, scale_mode: u32, rotation: u32, cols: u32) bool {
    if (cols == 0 or (cols & 127) != 0) return false;
    if (rotation != rot_none and rotation != rot_h128 and rotation != rot_hwide) return false;
    return switch (tier) {
        tier_hi8 => scale_mode == scale_hi_row_f16 or scale_mode == scale_hi_g128_f16,
        tier_hi6 => scale_mode == scale_hi_row_f16 or
            scale_mode == scale_hi_g128_f16 or
            (scale_mode == scale_hi6_lut64_g128 and ver_major >= 9 and ver_minor >= 8),
        tier_hi4 => scale_mode == scale_hi4_row_u4 or scale_mode == scale_hi4_g128_u4,
        tier_hsq4 => scale_mode == scale_hsq4_row_u2_g8 or scale_mode == scale_hsq4_row_u4_g16,
        tier_slab_trellis_i8 => ver_major >= 9 and ver_minor >= 7 and
            (scale_mode == scale_tile128_fp16 or scale_mode == scale_trellis_g128_f16 or scale_mode == scale_trellis_row_u4_g128),
        else => false,
    };
}

fn validateSlabTrellisDesc(
    raw: []const u8,
    rows: u32,
    cols: u32,
    scale_mode: u32,
    state_bits: u16,
    data_bytes: u64,
    scale_off: u64,
    scale_bytes: u64,
    aux_off: u64,
    aux_bytes: u64,
) bool {
    if (rows == 0 or cols == 0 or (rows & 127) != 0 or (cols & 127) != 0) return false;
    if (state_bits != 12 and state_bits != 16) return false;
    const nb: u64 = @as(u64, cols >> 7);
    const num_slabs: u64 = @as(u64, rows >> 7);
    const need_aux: u64 = std.math.mul(u64, num_slabs, slab_desc_size) catch return false;
    if (aux_bytes != need_aux or (aux_off & 15) != 0) return false;
    if (aux_off + aux_bytes > raw.len) return false;
    if (scale_off + scale_bytes > raw.len) return false;
    const need_scale: u64 = switch (scale_mode) {
        scale_tile128_fp16 => blk: {
            const t = std.math.mul(u64, num_slabs, nb) catch return false;
            break :blk std.math.mul(u64, t, 2) catch return false;
        },
        scale_trellis_g128_f16 => blk: {
            const t = std.math.mul(u64, @as(u64, rows), nb) catch return false;
            break :blk std.math.mul(u64, t, 2) catch return false;
        },
        scale_trellis_row_u4_g128 => blk: {
            const sup = std.math.mul(u64, @as(u64, rows), 2) catch return false;
            const sub = std.math.mul(u64, @as(u64, rows), (nb + 1) >> 1) catch return false;
            break :blk std.math.add(u64, sup, sub) catch return false;
        },
        else => return false,
    };
    if (scale_bytes != need_scale) return false;
    const sc_slice = raw[@intCast(scale_off)..@intCast(scale_off + scale_bytes)];
    const fin_len: usize = if (scale_mode == scale_trellis_row_u4_g128) @intCast(@as(u64, rows) * 2) else sc_slice.len;
    if (!fp16BufFinite(sc_slice[0..fin_len])) return false;

    const aux_slice = raw[@intCast(aux_off)..@intCast(aux_off + aux_bytes)];
    var s: u64 = 0;
    while (s < num_slabs) : (s += 1) {
        const base: usize = @intCast(s * slab_desc_size);
        const rate_q4 = readU16(aux_slice, base + 0);
        const cb = readU16(aux_slice, base + 2);
        const s_data_bytes = readU32(aux_slice, base + 4);
        const s_rel_off = readU64(aux_slice, base + 8);
        if (!isValidSlabRate(rate_q4) or !isValidSlabCodebook(cb)) return false;
        if ((s_rel_off & 127) != 0) return false;
        // 128 rows = 4 stripes of 32 rows; each 32x128 ring128 group = rate_q4 * 128 bytes
        const expect_bytes = std.math.mul(u64, 4 * nb, @as(u64, rate_q4) * 128) catch return false;
        if (@as(u64, s_data_bytes) != expect_bytes) return false;
        const end = std.math.add(u64, s_rel_off, s_data_bytes) catch return false;
        if (end > data_bytes) return false;
    }
    return true;
}

fn fp16BufFinite(buf: []const u8) bool {
    if ((buf.len & 1) != 0) return false;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
        if ((h & 0x7C00) == 0x7C00) return false;
    }
    return true;
}

pub fn shardPath(buf: []u8, dir: []const u8, shard_idx: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/model-{d:0>5}.sioq", .{ dir, shard_idx });
}

fn readAndValidateHeader(io: std.Io, path: []const u8, expected_shard_idx: u32) !struct {
    ver_major: u16,
    ver_minor: u16,
    shard_count: u32,
    tensor_count: u32,
    table_off: u64,
    file_size: u64,
} {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    var hdr: [header_size]u8 = undefined;
    if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return error.InvalidSioqHeader;
    if (!std.mem.eql(u8, hdr[0..8], magic_bytes)) return error.InvalidSioqHeader;
    const ver_major = readU16(&hdr, 8);
    const ver_minor = readU16(&hdr, 10);
    const hdr_bytes = readU32(&hdr, 12);
    const shard_idx = readU32(&hdr, 20);
    const shard_count = readU32(&hdr, 24);
    const tensor_count = readU32(&hdr, 28);
    const table_off = readU64(&hdr, 40);
    const hdr_crc = readU32(&hdr, 68);
    if (ver_major < 8 or ver_major > 9 or (ver_major == 9 and ver_minor > 8) or hdr_bytes != header_size) return error.InvalidSioqHeader;
    if (shard_count == 0 or shard_count > max_shards or shard_idx != expected_shard_idx) return error.InvalidSioqHeader;
    if (headerCrc32c(&hdr) != hdr_crc) return error.InvalidSioqHeader;
    return .{
        .ver_major = ver_major,
        .ver_minor = ver_minor,
        .shard_count = shard_count,
        .tensor_count = tensor_count,
        .table_off = table_off,
        .file_size = st.size,
    };
}

pub fn hasUnifiedContainer(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    _ = a;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = shardPath(&path_buf, dir, 0) catch return false;
    _ = readAndValidateHeader(io, path, 0) catch return false;
    return true;
}

pub fn discoverContainer(a: std.mem.Allocator, io: std.Io, dir: []const u8) ?struct { is_unified: bool, shard_count: u32 } {
    _ = a;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (shardPath(&path_buf, dir, 0)) |p0| {
        if (readAndValidateHeader(io, p0, 0)) |h| {
            return .{ .is_unified = true, .shard_count = h.shard_count };
        } else |_| {}
    } else |_| {}
    if (std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, filename })) |ps| {
        const f = std.Io.Dir.cwd().openFile(io, ps, .{}) catch return null;
        f.close(io);
        return .{ .is_unified = false, .shard_count = 1 };
    } else |_| return null;
}

pub fn hasContainer(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return discoverContainer(a, io, dir) != null;
}

fn isMoeBankName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mlp.experts.") != null;
}

pub const Index = struct {
    const Info = struct { id: u32, rows: u32, cols: u32 };
    a: std.mem.Allocator,
    table: []u8,
    by_stem: std.StringHashMapUnmanaged(Info) = .empty,
    file_bytes: u64 = 0,
    is_unified: bool = false,
    shard_count: u32 = 1,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, p: *cfg.Problem) !Index {
        const disc = discoverContainer(a, io, dir) orelse return p.reject(filename);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path0 = if (disc.is_unified)
            try shardPath(&path_buf, dir, 0)
        else
            try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, filename });
        const h0 = readAndValidateHeader(io, path0, 0) catch return p.reject(if (disc.is_unified) unified_shard0_filename else filename);

        var total_bytes: u64 = h0.file_size;
        if (disc.is_unified) {
            var si: u32 = 1;
            while (si < h0.shard_count) : (si += 1) {
                var sp_buf: [std.fs.max_path_bytes]u8 = undefined;
                const sp = shardPath(&sp_buf, dir, si) catch return p.reject(unified_shard0_filename);
                const hs = readAndValidateHeader(io, sp, si) catch return p.reject(unified_shard0_filename);
                if (hs.shard_count != h0.shard_count) return p.reject(unified_shard0_filename);
                total_bytes = std.math.add(u64, total_bytes, hs.file_size) catch return p.reject(unified_shard0_filename);
            }
        }

        const f = try std.Io.Dir.cwd().openFile(io, path0, .{});
        defer f.close(io);
        const table_bytes = try std.math.mul(usize, h0.tensor_count, desc_size);
        const table = try a.alloc(u8, table_bytes);
        errdefer a.free(table);
        if ((try f.readPositionalAll(io, table, h0.table_off)) != table_bytes) {
            return p.reject(if (disc.is_unified) unified_shard0_filename else filename);
        }

        var by_stem: std.StringHashMapUnmanaged(Info) = .empty;
        errdefer by_stem.deinit(a);

        var entry_idx: u32 = 0;
        for (0..h0.tensor_count) |i| {
            const desc = table[i * desc_size ..][0..desc_size];
            const name = descName(desc);
            if (disc.is_unified and (isMoeBankName(name) or std.mem.startsWith(u8, name, "mtp."))) continue;
            const shard_idx = readU32(desc, 128);
            const tier = readU32(desc, 132);
            const rotation = readU32(desc, 140);
            const scale_mode = readU32(desc, 144);
            const rows = readU32(desc, 156);
            const cols = readU32(desc, 160);
            if (shard_idx >= h0.shard_count) return p.reject(name);
            if (!isSupportedHiDesc(h0.ver_major, h0.ver_minor, tier, scale_mode, rotation, cols)) continue;
            entry_idx += 1;
            const stem = stripModelPrefix(stripWeightSuffix(name));
            try by_stem.put(a, stem, .{ .id = entry_idx, .rows = rows, .cols = cols });
        }
        return .{
            .a = a,
            .table = table,
            .by_stem = by_stem,
            .file_bytes = total_bytes,
            .is_unified = disc.is_unified,
            .shard_count = h0.shard_count,
        };
    }

    pub fn lookup(self: *const Index, name: []const u8, rows: usize, cols: usize) ?u32 {
        const stem = stripModelPrefix(stripWeightSuffix(name));
        if (!self.is_unified and std.mem.eql(u8, stem, "lm_head")) {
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
/// 256-byte descriptor table of `model-00000.sioq` (unified) or `dense_sioq_hi.sioq` (sidecar).
pub fn tagMatrices(a: std.mem.Allocator, io: std.Io, dir: []const u8, matrices: anytype, p: *cfg.Problem) !usize {
    var idx = Index.open(a, io, dir, p) catch return 0;
    defer idx.deinit();

    var matched: usize = 0;
    var it = matrices.iterator();
    while (it.next()) |kv| {
        const stem = stripModelPrefix(stripWeightSuffix(kv.key_ptr.*));
        if (idx.by_stem.get(stem)) |info| {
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

        const V098Decode = struct {
            lib: M.Library,
            hi6_lut64_dec: M.Pipeline,
            hsq4_g16_dec: M.Pipeline,
            slab_dec: M.Pipeline,
            rmsnorm_fwht_i8: M.Pipeline,
            bf16_fwht_i8: M.Pipeline,
            f32_to_bf16: M.Pipeline,
            left_unrot_bf16: M.Pipeline,
            act_i8_buf: M.Buffer,
            act_sc_buf: M.Buffer,
            out_f32_buf: M.Buffer,
            out_f32_cap: usize,

            fn load(device: M.Device, max_k: usize, max_n: usize) !@This() {
                const lib = try M.Library.fromSource(device, v098_decode_metal_source, .{
                    .math_mode = .safe,
                    .language = M.CompileOptions.mlx().language,
                    .math_functions = .precise,
                });
                errdefer lib.deinit();
                const hi6_lut64_dec = try M.Pipeline.init(device, lib, "k_sioq_hi6_lut64_decode", false);
                errdefer hi6_lut64_dec.deinit();
                const hsq4_g16_dec = try M.Pipeline.init(device, lib, "k_sioq_hsq4_g16_decode", false);
                errdefer hsq4_g16_dec.deinit();
                const slab_dec = try M.Pipeline.init(device, lib, "k_sioq_slab_trellis_decode", false);
                errdefer slab_dec.deinit();
                const rmsnorm_fwht_i8 = try M.Pipeline.init(device, lib, "k_sioq_rmsnorm_fwht128_quant_i8_blk128", false);
                errdefer rmsnorm_fwht_i8.deinit();
                const bf16_fwht_i8 = try M.Pipeline.init(device, lib, "q4_sioq_bf16_fwht_quant_i8", false);
                errdefer bf16_fwht_i8.deinit();
                const f32_to_bf16 = try M.Pipeline.init(device, lib, "q4_sioq_f32_to_bf16", false);
                errdefer f32_to_bf16.deinit();
                const left_unrot_bf16 = try M.Pipeline.init(device, lib, "q4_sioq_fwht128_left_unrot_bf16", false);
                errdefer left_unrot_bf16.deinit();

                const act_i8_bytes = @max(@as(usize, 4096), 8 * @max(@as(usize, 128), max_k));
                const act_i8_buf = try device.buffer(act_i8_bytes, M.ResourceOptions.private);
                errdefer act_i8_buf.deinit();
                const act_sc_bytes = @max(@as(usize, 4096), 8 * (@max(@as(usize, 128), max_k) / 128) * @sizeOf(f32));
                const act_sc_buf = try device.buffer(act_sc_bytes, M.ResourceOptions.private);
                errdefer act_sc_buf.deinit();
                const out_cap = @max(@as(usize, 1024), 8 * @max(@as(usize, 128), max_n));
                const out_f32_buf = try device.buffer(out_cap * @sizeOf(f32), M.ResourceOptions.private);
                return .{
                    .lib = lib,
                    .hi6_lut64_dec = hi6_lut64_dec,
                    .hsq4_g16_dec = hsq4_g16_dec,
                    .slab_dec = slab_dec,
                    .rmsnorm_fwht_i8 = rmsnorm_fwht_i8,
                    .bf16_fwht_i8 = bf16_fwht_i8,
                    .f32_to_bf16 = f32_to_bf16,
                    .left_unrot_bf16 = left_unrot_bf16,
                    .act_i8_buf = act_i8_buf,
                    .act_sc_buf = act_sc_buf,
                    .out_f32_buf = out_f32_buf,
                    .out_f32_cap = out_cap,
                };
            }

            fn deinit(v: *@This()) void {
                v.out_f32_buf.deinit();
                v.act_sc_buf.deinit();
                v.act_i8_buf.deinit();
                v.left_unrot_bf16.deinit();
                v.f32_to_bf16.deinit();
                v.bf16_fwht_i8.deinit();
                v.rmsnorm_fwht_i8.deinit();
                v.slab_dec.deinit();
                v.hsq4_g16_dec.deinit();
                v.hi6_lut64_dec.deinit();
                v.lib.deinit();
            }
        };

        a: std.mem.Allocator,
        mappeds: []M.MappedFile,
        shard_bufs: []M.Buffer,
        is_unified: bool,
        signs_buf: M.Buffer,
        x_rot_buf: M.Buffer,
        x_rot_cap_elems: usize,
        entries: []Entry,
        lib: M.Library,
        rot_pipe: M.Pipeline,
        lin_pipe: M.Pipeline,
        nax: ?NaxDense = null,
        v098: ?V098Decode = null,
        nax_min_rows: u32 = 16,

        pub fn load(a: std.mem.Allocator, dir: []const u8, device: M.Device, max_rows: usize, max_k: usize, p: *cfg.Problem) !Self {
            const disc = discoverContainer(a, std.Io.Threaded.global_single_threaded.io(), dir) orelse return p.reject(filename);
            const tag_name = if (disc.is_unified) unified_shard0_filename else filename;

            const mappeds = try a.alloc(M.MappedFile, disc.shard_count);
            var mapped_count: usize = 0;
            errdefer {
                for (mappeds[0..mapped_count]) |mf| mf.deinit();
                a.free(mappeds);
            }

            var path_buf: [std.fs.max_path_bytes]u8 = undefined;
            var ver_major: u16 = 0;
            var ver_minor: u16 = 0;
            var tensor_count: u32 = 0;
            var table_off: u64 = 0;

            for (0..disc.shard_count) |si| {
                const sp = if (disc.is_unified)
                    shardPath(&path_buf, dir, @intCast(si)) catch return p.reject(tag_name)
                else
                    std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, filename }) catch return p.reject(tag_name);
                const zpath = try a.allocSentinel(u8, sp.len, 0);
                defer a.free(zpath);
                @memcpy(zpath, sp);

                const mf = M.MappedFile.open(zpath) catch return p.reject(tag_name);
                mappeds[si] = mf;
                mapped_count += 1;
                if (mf.size < header_size) return p.reject(tag_name);
                const raw = mf.bytes[0..mf.size];
                if (!std.mem.eql(u8, raw[0..8], magic_bytes)) return p.reject(tag_name);
                const vmaj = readU16(raw, 8);
                const vmin = readU16(raw, 10);
                const hdr_bytes = readU32(raw, 12);
                const s_idx = readU32(raw, 20);
                const s_cnt = readU32(raw, 24);
                const tc = readU32(raw, 28);
                const toff = readU64(raw, 40);
                const hdr_crc = readU32(raw, 68);
                if (vmaj < 8 or vmaj > 9 or (vmaj == 9 and vmin > 8) or hdr_bytes != header_size) return p.reject(tag_name);
                if (s_idx != @as(u32, @intCast(si)) or s_cnt != disc.shard_count) return p.reject(tag_name);
                if (headerCrc32c(raw[0..header_size]) != hdr_crc) return p.reject(tag_name);
                if (si == 0) {
                    ver_major = vmaj;
                    ver_minor = vmin;
                    tensor_count = tc;
                    table_off = toff;
                    const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return p.reject(tag_name);
                    if (table_off + table_bytes > mf.size) return p.reject(tag_name);
                }
                _ = mf.touchResident(.{});
            }

            const raw0 = mappeds[0].bytes[0..mappeds[0].size];
            var list: std.ArrayList(Entry) = .empty;
            defer list.deinit(a);
            var sign_floats: usize = 128; // minimum 128 dummy floats
            var observed_max_k: usize = max_k;
            var observed_max_n: usize = 128;
            var needs_v098 = false;

            for (0..tensor_count) |i| {
                const d_off: usize = @intCast(table_off + i * desc_size);
                const desc = raw0[d_off..][0..desc_size];
                const name = descName(desc);
                if (disc.is_unified and (isMoeBankName(name) or std.mem.startsWith(u8, name, "mtp."))) continue;
                const shard_idx = readU32(desc, 128);
                const tier = readU32(desc, 132);
                const act_mode = readU32(desc, 136);
                const rotation = readU32(desc, 140);
                const scale_mode = readU32(desc, 144);
                const state_bits = readU16(desc, 154);
                const rows = readU32(desc, 156);
                const cols = readU32(desc, 160);
                const data_off = readU64(desc, 172);
                const data_bytes = readU64(desc, 180);
                const scale_off = readU64(desc, 188);
                const scale_bytes = readU64(desc, 196);
                const aux_off = readU64(desc, 204);
                const aux_bytes = readU64(desc, 212);
                const seed_l = readU64(desc, 220);
                const seed_r = readU64(desc, 228);
                const tensor_flags = desc[240];

                if (shard_idx >= disc.shard_count) return p.reject(name);
                if (!isSupportedHiDesc(ver_major, ver_minor, tier, scale_mode, rotation, cols)) continue;

                const sraw = mappeds[shard_idx].bytes[0..mappeds[shard_idx].size];
                if (data_off + data_bytes > sraw.len or scale_off + scale_bytes > sraw.len) return p.reject(name);
                if ((data_off & 15) != 0 or (scale_off & 15) != 0) return p.reject(name);
                if (tier == tier_hsq4) {
                    const need_data: u64 = @as(u64, rows) * @as(u64, cols >> 1);
                    const need_scale: u64 = @as(u64, rows) * 2 + @as(u64, rows) * @as(u64, cols >> 5);
                    if (data_bytes < need_data or scale_bytes < need_scale) return p.reject(name);
                    if (scale_mode == scale_hsq4_row_u4_g16) needs_v098 = true;
                }
                if (tier == tier_hi6 and scale_mode == scale_hi6_lut64_g128) {
                    const need_data: u64 = @as(u64, rows) * @as(u64, cols >> 2) * 3;
                    const need_scale: u64 = 64 + @as(u64, rows) * @as(u64, cols >> 7) * 2;
                    if (data_bytes != need_data or scale_bytes != need_scale) return p.reject(name);
                    const sc_slice = sraw[@intCast(scale_off)..@intCast(scale_off + scale_bytes)];
                    for (sc_slice[0..64]) |b| {
                        if (b == 0x80) return p.reject(name);
                    }
                    if (!fp16BufFinite(sc_slice[64..])) return p.reject(name);
                    needs_v098 = true;
                }
                if (tier == tier_slab_trellis_i8) {
                    if (!validateSlabTrellisDesc(sraw, rows, cols, scale_mode, state_bits, data_bytes, scale_off, scale_bytes, aux_off, aux_bytes)) {
                        return p.reject(name);
                    }
                    needs_v098 = true;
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
                    .rot_seed_left = seed_l,
                    .sign_off = 0,
                    .sign_l_off = 0,
                    .shard_idx = shard_idx,
                    .aux_off = @intCast(aux_off),
                    .aux_bytes = @intCast(aux_bytes),
                    .state_bits = state_bits,
                    .tensor_flags = tensor_flags,
                    .act_mode = act_mode,
                };
                if (rotation != rot_none and seed_r != 0) {
                    ent.sign_off = sign_floats * @sizeOf(f32);
                    sign_floats += cols;
                }
                if (tier == tier_slab_trellis_i8 and rotation == rot_h128 and seed_l != 0) {
                    ent.sign_l_off = sign_floats * @sizeOf(f32);
                    sign_floats += rows;
                }
                if (cols > observed_max_k) observed_max_k = cols;
                if (rows > observed_max_n) observed_max_n = rows;
                try list.append(a, ent);
            }

            const entries = try list.toOwnedSlice(a);
            errdefer a.free(entries);

            const shard_bufs = try a.alloc(M.Buffer, disc.shard_count);
            var buf_count: usize = 0;
            errdefer {
                for (shard_bufs[0..buf_count]) |b| b.deinit();
                a.free(shard_bufs);
            }
            for (0..disc.shard_count) |si| {
                shard_bufs[si] = try device.bufferNoCopy(mappeds[si].bytes.ptr, mappeds[si].bytes.len, M.ResourceOptions.shared);
                buf_count += 1;
            }

            const signs_buf = try device.buffer(sign_floats * @sizeOf(f32), M.ResourceOptions.shared);
            errdefer signs_buf.deinit();
            const signs_slice = signs_buf.slice(f32, sign_floats);
            @memset(signs_slice[0..128], 1.0);
            for (entries) |ent| {
                if (ent.rotation != rot_none and ent.rot_seed_right != 0) {
                    const base = ent.sign_off / @sizeOf(f32);
                    fillSplitMixSignsF32(ent.rot_seed_right, signs_slice[base..][0..ent.cols]);
                }
                if (ent.tier == tier_slab_trellis_i8 and ent.rotation == rot_h128 and ent.rot_seed_left != 0) {
                    const base_l = ent.sign_l_off / @sizeOf(f32);
                    fillSplitMixSignsF32(ent.rot_seed_left, signs_slice[base_l..][0..ent.rows]);
                }
            }

            const x_rot_elems = @max(@as(usize, 1), max_rows) * @max(@as(usize, 128), observed_max_k);
            const x_rot_buf = try device.buffer(x_rot_elems * @sizeOf(f32), M.ResourceOptions.private);
            errdefer x_rot_buf.deinit();

            const lib = try M.Library.fromSource(device, metal_source, .{ .math_mode = .safe, .language = M.CompileOptions.mlx().language, .math_functions = .precise });
            errdefer lib.deinit();
            const rot_pipe = try M.Pipeline.init(device, lib, "q4_hi_rot_x", false);
            errdefer rot_pipe.deinit();
            const lin_pipe = try M.Pipeline.init(device, lib, "q4_hi_linear_bf16", false);
            errdefer lin_pipe.deinit();

            const v098: ?V098Decode = if (needs_v098) try V098Decode.load(device, observed_max_k, observed_max_n) else null;
            errdefer if (v098) |*v| @constCast(v).deinit();

            const nax = NaxDense.load(device, x_rot_elems, max_rows);
            const nax_min: u32 = blk: {
                if (std.c.getenv("TF_QWEN4_SIOQ_NAX_MIN_ROWS")) |env_min| {
                    break :blk std.fmt.parseInt(u32, std.mem.span(env_min), 10) catch 16;
                }
                break :blk 16;
            };
            std.log.info("qwen4 sioq-hi: {d} dense/head entries loaded across {d} shard(s) (unified={s}, v098_dec={s}, Metal 4.1 NAX={s}, min_rows={d})", .{
                entries.len,
                disc.shard_count,
                if (disc.is_unified) "yes" else "no",
                if (v098 != null) "ON" else "OFF",
                if (nax != null) "ON" else "OFF",
                nax_min,
            });

            return .{
                .a = a,
                .mappeds = mappeds,
                .shard_bufs = shard_bufs,
                .is_unified = disc.is_unified,
                .signs_buf = signs_buf,
                .x_rot_buf = x_rot_buf,
                .x_rot_cap_elems = x_rot_elems,
                .entries = entries,
                .lib = lib,
                .rot_pipe = rot_pipe,
                .lin_pipe = lin_pipe,
                .nax = nax,
                .v098 = v098,
                .nax_min_rows = nax_min,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.nax) |*n| n.deinit();
            if (self.v098) |*v| v.deinit();
            self.lin_pipe.deinit();
            self.rot_pipe.deinit();
            self.lib.deinit();
            self.x_rot_buf.deinit();
            self.signs_buf.deinit();
            for (self.shard_bufs) |b| b.deinit();
            self.a.free(self.shard_bufs);
            for (self.mappeds) |mf| mf.deinit();
            self.a.free(self.mappeds);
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

        pub fn canUseV098Decode(self: *const Self, ent: Entry, rows: u32) bool {
            if (self.v098 == null or rows == 0 or rows > 8) return false;
            return (ent.tier == tier_hi6 and ent.scale_mode == scale_hi6_lut64_g128) or
                (ent.tier == tier_hsq4 and ent.scale_mode == scale_hsq4_row_u4_g16) or
                (ent.tier == tier_slab_trellis_i8);
        }

        fn encodeQuantI8(self: *const Self, enc: M.ComputeEncoder, ent: Entry, x: anytype, row_off: u32, cnt: u32, blk128: bool) !void {
            const v = self.v098.?;
            const rw: u32 = switch (ent.rotation) {
                rot_none => 1,
                rot_h128 => 128,
                rot_hwide => rotWideWidth(ent.cols),
                else => return error.Qwen4RoutedLayer,
            };
            const has_rs: u32 = if (ent.rotation != rot_none and ent.rot_seed_right != 0) 1 else 0;
            const qa: V098QuantArgs = .{
                .M = cnt,
                .K = ent.cols,
                .rot_width = rw,
                .flags = has_rs | (if (blk128) @as(u32, 2) else 0),
            };
            const x_off = x.offset + @as(usize, row_off) * @as(usize, ent.cols) * 2;
            enc.setPipeline(v.bf16_fwht_i8);
            enc.setBuffer(x.buffer, x_off, 0);
            enc.setBuffer(self.signs_buf, ent.sign_off, 1);
            enc.setBuffer(v.act_i8_buf, 0, 2);
            enc.setBuffer(v.act_sc_buf, 0, 3);
            enc.setBytes(std.mem.asBytes(&qa), 4);
            enc.dispatchGroups(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }

        fn encodeV098DecodeChunk(self: *const Self, enc: M.ComputeEncoder, ent: Entry, x: anytype, row_off: u32, cnt: u32, y: anytype, ldy: u32, col_off: u32) !void {
            const v = self.v098.?;
            const sbuf = self.shard_bufs[ent.shard_idx];
            const blk128 = (ent.tier == tier_hi6 and ent.scale_mode == scale_hi6_lut64_g128) or
                (ent.tier == tier_slab_trellis_i8 and ent.act_mode == 3);
            try self.encodeQuantI8(enc, ent, x, row_off, cnt, blk128);

            if (ent.tier == tier_slab_trellis_i8) {
                const sa: V098SlabDecodeArgs = .{
                    .M = cnt,
                    .N = ent.rows,
                    .K = ent.cols,
                    .state_bits = ent.state_bits,
                    .scale_mode = ent.scale_mode,
                    .act_mode = if (blk128) 1 else 0,
                    .flags = if ((ent.tensor_flags & tflag_row_contig_ring) != 0) 1 else 0,
                };
                enc.setPipeline(v.slab_dec);
                enc.setBuffer(v.act_i8_buf, 0, 0);
                enc.setBuffer(v.act_sc_buf, 0, 1);
                enc.setBuffer(sbuf, ent.data_off, 2);
                enc.setBuffer(sbuf, ent.scale_off, 3);
                enc.setBuffer(sbuf, ent.aux_off, 4);
                enc.setBuffer(v.out_f32_buf, 0, 5);
                enc.setBytes(std.mem.asBytes(&sa), 6);
                enc.dispatchGroups(.{ .width = ent.rows / 32, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                const ga: V098GemmArgs = .{ .M = cnt, .N = ent.rows, .K = ent.cols };
                const pipe = if (ent.tier == tier_hi6) v.hi6_lut64_dec else v.hsq4_g16_dec;
                enc.setPipeline(pipe);
                enc.setBuffer(v.act_i8_buf, 0, 0);
                enc.setBuffer(v.act_sc_buf, 0, 1);
                enc.setBuffer(sbuf, ent.data_off, 2);
                enc.setBuffer(sbuf, ent.scale_off, 3);
                enc.setBuffer(v.out_f32_buf, 0, 4);
                enc.setBytes(std.mem.asBytes(&ga), 5);
                enc.dispatchGroups(.{ .width = (ent.rows + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            enc.barrier();

            const ca: V098CastArgs = .{ .M = cnt, .N = ent.rows, .ldy = ldy, .col_off = col_off, .row_off = row_off };
            if (ent.tier == tier_slab_trellis_i8 and ent.rotation == rot_h128 and ent.rot_seed_left != 0) {
                enc.setPipeline(v.left_unrot_bf16);
                enc.setBuffer(v.out_f32_buf, 0, 0);
                enc.setBuffer(self.signs_buf, ent.sign_l_off, 1);
                enc.setBuffer(y.buffer, y.offset, 2);
                enc.setBytes(std.mem.asBytes(&ca), 3);
                enc.dispatchGroups(.{ .width = ent.rows / 128, .height = cnt, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(v.f32_to_bf16);
                enc.setBuffer(v.out_f32_buf, 0, 0);
                enc.setBuffer(y.buffer, y.offset, 1);
                enc.setBytes(std.mem.asBytes(&ca), 2);
                enc.dispatchThreads(.{ .width = ent.rows, .height = cnt, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            }
            enc.barrier();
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
            const sbuf = self.shard_bufs[ent.shard_idx];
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
                enc.setBuffer(sbuf, ent.data_off, 2);
                enc.setBuffer(sbuf, ent.scale_off, 3);
                enc.setBuffer(y.buffer, y.offset, 4);
                enc.setBytes(std.mem.asBytes(&la), 5);
                enc.dispatchGroups(.{ .width = (ent.rows + 63) / 64, .height = (rows + tile_m - 1) / tile_m, .depth = 1 }, .{ .width = tg_w, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(self.lin_pipe);
                enc.setBuffer(self.x_rot_buf, 0, 0);
                enc.setBuffer(sbuf, ent.data_off, 1);
                enc.setBuffer(sbuf, ent.scale_off, 2);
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
            if (ent.tier == tier_slab_trellis_i8) {
                if (self.v098 == null) return error.Qwen4RoutedLayer;
                var r0: u32 = 0;
                while (r0 < rows) {
                    const cnt = @min(@as(u32, 8), rows - r0);
                    try self.encodeV098DecodeChunk(enc, ent, x, r0, cnt, y, ent.rows, 0);
                    r0 += cnt;
                }
                return;
            }
            if (self.canUseV098Decode(ent, rows)) {
                try self.encodeV098DecodeChunk(enc, ent, x, 0, rows, y, ent.rows, 0);
                return;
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
            if (e0.tier == tier_slab_trellis_i8 or e1.tier == tier_slab_trellis_i8) return false;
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
                if (id >= self.entries.len) return false;
                const e = self.entries[id];
                if (e.cols != e0.cols or e.tier == tier_slab_trellis_i8) return false;
                total_n += e.rows;
                if (!supportsNax(e)) all_nax = false;
            }
            if (out.rows != x.rows or @as(u32, @intCast(out.width)) != total_n) return false;
            var last_id: ?usize = null;
            var col_off: u32 = 0;
            for (ids) |id| {
                const e = self.entries[id];
                if (last_id == null or !self.canShareInput(last_id.?, id)) {
                    if (last_id != null) enc.barrier();
                    try self.encodeRotate(enc, e, x, all_nax);
                    last_id = id;
                }
                self.encodeLinear(enc, e, rows, out, total_n, col_off, all_nax);
                col_off += e.rows;
            }
            enc.barrier();
            return true;
        }
    };
}
