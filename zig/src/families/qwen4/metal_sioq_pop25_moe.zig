//! Zero-copy mmap SiOQ v0.9.3..v0.9.8 (SIOQ0001) Family T (`POP25`, `CPT-I8`, `CurveTQ` `ROT_NONE`)
//! + `HSQ4_GAUSS_G16` / `HSQ4_UNIF_G8` + `PRQ-I8` routed MoE loader & Metal kernels for Qwen4.
//! Supports:
//!   - Unified multi-shard `model-00000.sioq`..`model-NNNNN.sioq` (both stacked `gate_up_proj`/`down_proj`
//!     as in `Qwen4-35B-A3B-SiOQ-4.6bpw-nax` and split `w_gate`/`w_up`/`w_down` as in `3.3bpw-nax`).
//!   - Legacy single-file sidecars (`moe_sioq.sioq`, `moe_hsq4.sioq`, `moe_pop25.sioq`).
//!   - All quarter-step trellis rates (1.50..4.00 bpw, rate_q4 in {6..14, 16}, incl. specialized r11/r13),
//!     12-bit/16-bit states, per-layer heterogeneous rates/codecs/rotations, and plain SwiGLU.
const std = @import("std");
const cfg = @import("config.zig");
const arena = @import("arena.zig");
const moe_quant = @import("moe_quant.zig");
const metal_experts = @import("metal_experts.zig");

pub const filename = "moe_pop25.sioq";
pub const unified_shard0_filename = "model-00000.sioq";
pub const candidate_filenames = [_][]const u8{ "moe_sioq.sioq", "moe_hsq4.sioq", "moe_pop25.sioq" };
pub const max_shards: u32 = 64;
pub const magic_bytes = "SIOQ0001";
pub const header_size: usize = 256;
pub const desc_size: usize = 256;
pub const tier_trellis_i8: u32 = 6;
pub const tier_prq_i8: u32 = 7;
pub const tier_hsq4: u32 = 18;
pub const tier_hi6: u32 = 23;
pub const rotation_none: u32 = 0;
pub const rotation_h128: u32 = 1;
pub const scale_tile128_fp16: u32 = 1;
pub const scale_hsq4_row_u4_g16: u32 = 8;
pub const scale_hi_row_f16: u32 = 11;
pub const scale_hi_g128_f16: u32 = 12;
pub const scale_hsq4_row_u2_g8: u32 = 14;
pub const scale_trellis_row_u4_g128: u32 = 17;
pub const abi_flags_known_mask: u16 = 0x0007;
pub const codebook_cpt_i8: u32 = 1;
pub const codebook_pop25: u32 = 8;
pub const tflag_shared_moe_seed: u8 = 1 << 2;
pub const tflag_curvetq_norot: u8 = 1 << 3;

pub const TensorView = struct {
    data_off: usize,
    scale_off: usize,
    per_expert_data: usize,
    per_expert_scale: usize,
    tier: u32,
    scale_mode: u32,
    codebook: u32,
    rotation: u32,
    tensor_flags: u8,
    rate_q4: u16,
    state_bits: u16,
    rot_seed_left: u64,
    rot_seed_right: u64,
    shard_idx: u32 = 0,
    sub_off: u64 = 0,
    per_exp_super: u32 = 0,
    per_exp_sub: u32 = 0,
    row_off: u32 = 0,
};

pub const LayerViews = struct {
    gate: TensorView,
    up: TensorView,
    down: TensorView,
    signs_r_in_off: usize,
    signs_l_gate_off: usize,
    signs_l_up_off: usize,
    signs_r_down_off: usize,
    signs_l_down_off: usize,
};

const FwhtArgs = extern struct {
    rows: u32,
    hidden: u32,
    use_rot: u32,
    pad0: u32 = 0,
};

const BucketArgs = extern struct {
    slots: u32,
    experts: u32,
    tile_m: u32 = 8,
    pad1: u32 = 0,
};

const GuArgs = extern struct {
    rows: u32,
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4_gate: u32,
    rate_q4_up: u32,
    state_bits: u32,
    per_expert_data_gate: u64,
    per_expert_data_up: u64,
    per_expert_scale_gate: u32,
    per_expert_scale_up: u32,
    tier_gate: u32,
    tier_up: u32,
    cb_gate: u32,
    cb_up: u32,
    rot_l_gate: u32,
    rot_l_up: u32,
    rot_r_down: u32,
    state_bits_up: u32,
    scale_mode_gate: u32,
    scale_mode_up: u32,
    sub_off_gate: u64,
    sub_off_up: u64,
    per_exp_super_gate: u32,
    per_exp_super_up: u32,
    per_exp_sub_gate: u32,
    per_exp_sub_up: u32,
    row_off_gate: u32,
    row_off_up: u32,
};

const DownArgs = extern struct {
    rows: u32,
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4: u32,
    state_bits: u32,
    tier: u32,
    per_expert_data: u64,
    per_expert_scale: u32,
    cb: u32,
    rot_l: u32,
    scale_mode: u32,
    sub_off: u64,
    per_exp_super: u32,
    per_exp_sub: u32,
};

const MixInvFwhtArgs = extern struct {
    rows: u32,
    hidden: u32,
    topk: u32,
    pad0: u32 = 0,
};

const metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct FwhtArgs { uint rows; uint hidden; uint use_rot; uint pad0; };
    \\struct BucketArgs { uint slots; uint experts; uint tile_m; uint pad1; };
    \\struct MoeTile { uint eid; uint base; uint cnt; uint pad; };
    \\struct GuArgs {
    \\  uint rows, hidden, inter, experts, topk;
    \\  uint rate_q4_gate, rate_q4_up, state_bits;
    \\  ulong per_expert_data_gate, per_expert_data_up;
    \\  uint per_expert_scale_gate, per_expert_scale_up;
    \\  uint tier_gate, tier_up, cb_gate, cb_up;
    \\  uint rot_l_gate, rot_l_up, rot_r_down, state_bits_up;
    \\  uint scale_mode_gate, scale_mode_up;
    \\  ulong sub_off_gate, sub_off_up;
    \\  uint per_exp_super_gate, per_exp_super_up;
    \\  uint per_exp_sub_gate, per_exp_sub_up;
    \\  uint row_off_gate, row_off_up;
    \\};
    \\struct DownArgs {
    \\  uint rows, hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits, tier;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, cb;
    \\  uint rot_l, scale_mode;
    \\  ulong sub_off;
    \\  uint per_exp_super, per_exp_sub;
    \\};
    \\
    \\inline char sioq_pop25_i8(ushort state16) {
    \\  uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    \\  return char(int(popcount(m)) - 12);
    \\}
    \\
    \\constant char SIOQ_CPT_LUT_I8[64] = {
    \\  -120, -105, -95, -88, -82, -77, -72, -68,
    \\   -64,  -60, -57, -54, -51, -48, -45, -42,
    \\   -39,  -36, -34, -31, -29, -26, -24, -21,
    \\   -19,  -16, -13, -11,  -8,  -6,  -3,   0,
    \\     3,    6,   8,  11,  13,  16,  19,  21,
    \\    24,   26,  29,  31,  34,  36,  39,  42,
    \\    45,   48,  51,  54,  57,  60,  64,  68,
    \\    72,   77,  82,  88,  95, 105, 120,   0
    \\};
    \\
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
    \\inline float hi6_dot_tile(
    \\    const device uchar* lo4_tile,
    \\    const device uchar* hi2_tile,
    \\    float sc_b,
    \\    const threadgroup half* tg_x)
    \\{
    \\  const device uint4* lo_p = (const device uint4*)lo4_tile;
    \\  const device uint2* hi_p = (const device uint2*)hi2_tile;
    \\  const threadgroup half4* x4 = (const threadgroup half4*)tg_x;
    \\  float acc = 0.0f;
    \\  for (uint g = 0u; g < 4u; ++g) {
    \\    const uint4 lv = lo_p[g];
    \\    const uint2 hv = hi_p[g];
    \\    const uint lo_a[4] = { lv.x, lv.y, lv.z, lv.w };
    \\    const uint hi_a[2] = { hv.x, hv.y };
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      const uint w = lo_a[j];
    \\      const uint h = (hi_a[j >> 1u] >> ((j & 1u) * 16u)) & 0xFFFFu;
    \\      const float4 w0 = float4(
    \\          float(char((((w >>  0u) & 0x0Fu) | (((h >>  0u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >>  4u) & 0x0Fu) | (((h >>  2u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >>  8u) & 0x0Fu) | (((h >>  4u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >> 12u) & 0x0Fu) | (((h >>  6u) & 3u) << 4u)) << 2u ^ 0x80u)));
    \\      const float4 w1 = float4(
    \\          float(char((((w >> 16u) & 0x0Fu) | (((h >>  8u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >> 20u) & 0x0Fu) | (((h >> 10u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >> 24u) & 0x0Fu) | (((h >> 12u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >> 28u) & 0x0Fu) | (((h >> 14u) & 3u) << 4u)) << 2u ^ 0x80u)));
    \\      acc += dot(w0, float4(x4[g * 8u + j * 2u + 0u]));
    \\      acc += dot(w1, float4(x4[g * 8u + j * 2u + 1u]));
    \\    }
    \\  }
    \\  return acc * sc_b;
    \\}
    \\
    \\inline void hi6_dot_batch8(
    \\    const device uchar* lo4_tile,
    \\    const device uchar* hi2_tile,
    \\    float sc_b,
    \\    const threadgroup half tg_x[8][128],
    \\    uint cnt,
    \\    thread float out[8])
    \\{
    \\  for (uint m = 0u; m < cnt; ++m) out[m] = 0.0f;
    \\  const device uint4* lo_p = (const device uint4*)lo4_tile;
    \\  const device uint2* hi_p = (const device uint2*)hi2_tile;
    \\  for (uint g = 0u; g < 4u; ++g) {
    \\    const uint4 lv = lo_p[g];
    \\    const uint2 hv = hi_p[g];
    \\    const uint lo_a[4] = { lv.x, lv.y, lv.z, lv.w };
    \\    const uint hi_a[2] = { hv.x, hv.y };
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      const uint w = lo_a[j];
    \\      const uint h = (hi_a[j >> 1u] >> ((j & 1u) * 16u)) & 0xFFFFu;
    \\      const float4 w0 = float4(
    \\          float(char((((w >>  0u) & 0x0Fu) | (((h >>  0u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >>  4u) & 0x0Fu) | (((h >>  2u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >>  8u) & 0x0Fu) | (((h >>  4u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >> 12u) & 0x0Fu) | (((h >>  6u) & 3u) << 4u)) << 2u ^ 0x80u)));
    \\      const float4 w1 = float4(
    \\          float(char((((w >> 16u) & 0x0Fu) | (((h >>  8u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >> 20u) & 0x0Fu) | (((h >> 10u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >> 24u) & 0x0Fu) | (((h >> 12u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\          float(char((((w >> 28u) & 0x0Fu) | (((h >> 14u) & 3u) << 4u)) << 2u ^ 0x80u)));
    \\      const uint xi = g * 8u + j * 2u;
    \\      for (uint m = 0u; m < cnt; ++m) {
    \\        const threadgroup half4* x4 = (const threadgroup half4*)tg_x[m];
    \\        out[m] += dot(w0, float4(x4[xi + 0u]));
    \\        out[m] += dot(w1, float4(x4[xi + 1u]));
    \\      }
    \\    }
    \\  }
    \\  for (uint m = 0u; m < cnt; ++m) out[m] *= sc_b;
    \\}
    \\
    \\__attribute__((always_inline)) inline float hsq4_dot_tile(
    \\    const device uchar* codes64,
    \\    const device uchar* subs4,
    \\    uint scale_mode,
    \\    const threadgroup half* tg_x)
    \\{
    \\  const device uint* cw = (const device uint*)codes64;
    \\  const uint sp_all = *(const device uint*)subs4;
    \\  const threadgroup half4* x4 = (const threadgroup half4*)tg_x;
    \\  float acc = 0.0f;
    \\  if (scale_mode == 14u) {
    \\    for (uint g = 0u; g < 16u; ++g) {
    \\      const float mg2 = float(2 * (4 - int((sp_all >> (g * 2u)) & 3u)));
    \\      const uint w = cw[g];
    \\      const float4 a0 = float4(x4[g * 2u + 0u]);
    \\      const float4 a1 = float4(x4[g * 2u + 1u]);
    \\      const float4 w0 = float4(
    \\          float(2 * int((w >>  0u) & 0x0Fu) - 15),
    \\          float(2 * int((w >>  4u) & 0x0Fu) - 15),
    \\          float(2 * int((w >>  8u) & 0x0Fu) - 15),
    \\          float(2 * int((w >> 12u) & 0x0Fu) - 15));
    \\      const float4 w1 = float4(
    \\          float(2 * int((w >> 16u) & 0x0Fu) - 15),
    \\          float(2 * int((w >> 20u) & 0x0Fu) - 15),
    \\          float(2 * int((w >> 24u) & 0x0Fu) - 15),
    \\          float(2 * int((w >> 28u) & 0x0Fu) - 15));
    \\      acc = fma(dot(w0, a0) + dot(w1, a1), mg2, acc);
    \\    }
    \\  } else {
    \\    for (uint g = 0u; g < 8u; ++g) {
    \\      const uint m_off = ((sp_all >> (g * 4u)) & 0x0Fu) << 4u;
    \\      const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
    \\      const uint w_lo = cw[g * 2u + 0u];
    \\      const uint w_hi = cw[g * 2u + 1u];
    \\      const float4 f0 = float4(float(rl[(w_lo >>  0u) & 0x0Fu]), float(rl[(w_lo >>  4u) & 0x0Fu]),
    \\                               float(rl[(w_lo >>  8u) & 0x0Fu]), float(rl[(w_lo >> 12u) & 0x0Fu]));
    \\      const float4 f1 = float4(float(rl[(w_lo >> 16u) & 0x0Fu]), float(rl[(w_lo >> 20u) & 0x0Fu]),
    \\                               float(rl[(w_lo >> 24u) & 0x0Fu]), float(rl[(w_lo >> 28u) & 0x0Fu]));
    \\      const float4 f2 = float4(float(rl[(w_hi >>  0u) & 0x0Fu]), float(rl[(w_hi >>  4u) & 0x0Fu]),
    \\                               float(rl[(w_hi >>  8u) & 0x0Fu]), float(rl[(w_hi >> 12u) & 0x0Fu]));
    \\      const float4 f3 = float4(float(rl[(w_hi >> 16u) & 0x0Fu]), float(rl[(w_hi >> 20u) & 0x0Fu]),
    \\                               float(rl[(w_hi >> 24u) & 0x0Fu]), float(rl[(w_hi >> 28u) & 0x0Fu]));
    \\      acc += dot(f0, float4(x4[g * 4u + 0u])) + dot(f1, float4(x4[g * 4u + 1u]))
    \\           + dot(f2, float4(x4[g * 4u + 2u])) + dot(f3, float4(x4[g * 4u + 3u]));
    \\    }
    \\  }
    \\  return acc;
    \\}
    \\
    \\inline void hsq4_dot_batch8(
    \\    const device uchar* codes64,
    \\    const device uchar* subs4,
    \\    uint scale_mode,
    \\    const threadgroup half tg_x[8][128],
    \\    uint cnt,
    \\    thread float out_d[8])
    \\{
    \\  for (uint m = 0u; m < 8u; ++m) out_d[m] = 0.0f;
    \\  if (scale_mode == 14u) {
    \\    for (uint g = 0u; g < 16u; ++g) {
    \\      const uchar sp = subs4[g >> 2u];
    \\      const float mg2 = float(2 * (4 - int((sp >> ((g & 3u) * 2u)) & 3u)));
    \\      const uint k0 = g * 8u;
    \\      float w8[8];
    \\      #pragma clang loop unroll(full)
    \\      for (uint j = 0u; j < 4u; ++j) {
    \\        const uchar b = codes64[g * 4u + j];
    \\        w8[j * 2u + 0u] = float(2 * int(b & 0x0Fu) - 15) * mg2;
    \\        w8[j * 2u + 1u] = float(2 * int(b >> 4u)   - 15) * mg2;
    \\      }
    \\      for (uint m = 0u; m < cnt; ++m) {
    \\        float a = out_d[m];
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 8u; ++j) a = fma(w8[j], float(tg_x[m][k0 + j]), a);
    \\        out_d[m] = a;
    \\      }
    \\    }
    \\  } else {
    \\    for (uint g = 0u; g < 8u; ++g) {
    \\      const uchar sb = subs4[g >> 1u];
    \\      const uint m_off = uint(((g & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
    \\      const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
    \\      const uint k0 = g * 16u;
    \\      float w16[16];
    \\      #pragma clang loop unroll(full)
    \\      for (uint j = 0u; j < 8u; ++j) {
    \\        const uchar b = codes64[g * 8u + j];
    \\        w16[j * 2u + 0u] = float(rl[b & 0x0Fu]);
    \\        w16[j * 2u + 1u] = float(rl[b >> 4u]);
    \\      }
    \\      for (uint m = 0u; m < cnt; ++m) {
    \\        float a = out_d[m];
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 16u; ++j) a = fma(w16[j], float(tg_x[m][k0 + j]), a);
    \\        out_d[m] = a;
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\inline char sioq_cpt_i8(ushort state16) {
    \\  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    \\  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    \\  return SIOQ_CPT_LUT_I8[u1 + u2];
    \\}
    \\
    \\inline void sioq_prq_decode8_i8(ushort seed, thread char out8[8]) {
    \\  const uint base = uint(seed & 0x7FFFu);
    \\  const int sign = ((seed & 0x8000u) != 0u) ? -1 : 1;
    \\  uint h0 = base * 0x9E3779B1u + 0x85EBCA77u;
    \\  h0 ^= h0 >> 16u;
    \\  h0 *= 0x7FEB352Du;
    \\  h0 ^= h0 >> 15u;
    \\  uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
    \\  h1 ^= h1 >> 15u;
    \\  h1 *= 0x165667B1u;
    \\  h1 ^= h1 >> 16u;
    \\  out8[0] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >>  0u) & 63u]));
    \\  out8[1] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >>  6u) & 63u]));
    \\  out8[2] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >> 12u) & 63u]));
    \\  out8[3] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >> 18u) & 63u]));
    \\  out8[4] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >>  0u) & 63u]));
    \\  out8[5] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >>  6u) & 63u]));
    \\  out8[6] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >> 12u) & 63u]));
    \\  out8[7] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >> 18u) & 63u]));
    \\}
    \\
    \\inline float prq_i8_dot_tile(
    \\    const device ushort* seeds16,
    \\    const threadgroup half* tg_x)
    \\{
    \\  float acc = 0.0f;
    \\  for (uint g = 0u; g < 16u; ++g) {
    \\    char w8[8];
    \\    sioq_prq_decode8_i8(seeds16[g], w8);
    \\    const uint k0 = g * 8u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 8u; ++j) {
    \\      acc = fma(float(w8[j]), float(tg_x[k0 + j]), acc);
    \\    }
    \\  }
    \\  return acc;
    \\}
    \\
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB>
    \\inline float pop25_ring128_dot_fast(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half* tg_x,
    \\    ushort lane)
    \\{
    \\  uint w[NW];
    \\  uint off = 0u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint s = 0u; s < NW / 4u; ++s) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    \\    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    \\    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    \\    off += 128u;
    \\  }
    \\  if ((NW & 2u) != 0u) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    \\    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    \\    off += 64u;
    \\  }
    \\  if ((NW & 1u) != 0u) {
    \\    w[NW - 1u] = sg_ptr[off + uint(lane)];
    \\  }
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint S_MASK = (1u << S_BITS) - 1u;
    \\  constexpr uint SHIFT_UP = 16u - S_BITS;
    \\  float acc = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < 32u; ++g) {
    \\    constexpr uint P[4] = { P0, P1, P2, P3 };
    \\    uint base_eb = g * STEP4;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += P[j];
    \\      const uint bp = TOTAL_BITS - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + S_BITS > 32u) {
    \\        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
    \\      const char q = (CB == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
    \\      acc = fma(float(q), float(tg_x[g * 4u + j]), acc);
    \\    }
    \\  }
    \\  return acc;
    \\}
    \\
    \\inline void sioq_rate_pat(uint rq4, thread uchar pat[4]) {
    \\  switch (rq4) {
    \\    case  6u: pat[0]=1; pat[1]=2; pat[2]=1; pat[3]=2; break;
    \\    case  7u: pat[0]=1; pat[1]=2; pat[2]=2; pat[3]=2; break;
    \\    case  8u: pat[0]=2; pat[1]=2; pat[2]=2; pat[3]=2; break;
    \\    case  9u: pat[0]=2; pat[1]=2; pat[2]=2; pat[3]=3; break;
    \\    case 10u: pat[0]=2; pat[1]=3; pat[2]=2; pat[3]=3; break;
    \\    case 11u: pat[0]=2; pat[1]=3; pat[2]=3; pat[3]=3; break;
    \\    case 12u: pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=3; break;
    \\    case 13u: pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=4; break;
    \\    case 14u: pat[0]=3; pat[1]=4; pat[2]=3; pat[3]=4; break;
    \\    case 16u: pat[0]=4; pat[1]=4; pat[2]=4; pat[3]=4; break;
    \\    default:  pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=3; break;
    \\  }
    \\}
    \\
    \\inline void fwht128_simd4(thread float4& v, ushort lane) {
    \\  #pragma clang loop unroll(full)
    \\  for (ushort d = 1; d <= 16; d <<= 1) {
    \\    float4 o = simd_shuffle_xor(v, d);
    \\    v = ((lane & d) == 0u) ? (v + o) : (o - v);
    \\  }
    \\  float a0 = v.x + v.y, b0 = v.x - v.y;
    \\  float a1 = v.z + v.w, b1 = v.z - v.w;
    \\  v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
    \\}
    \\
    \\inline float q4_swiglu(float g, float u) {
    \\  const float gate = float(bfloat(g));
    \\  const float up = float(bfloat(u));
    \\  const float silu = gate * metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-gate));
    \\  return float(bfloat(silu * up));
    \\}
    \\
    \\inline float pop25_ring128_dot_tile(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half* tg_x,
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    ushort lane)
    \\{
    \\  if (cb == 1u) {
    \\    if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 12u, 1u>(sg_ptr, tg_x, lane);
    \\        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 12u, 1u>(sg_ptr, tg_x, lane);
    \\        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 12u, 1u>(sg_ptr, tg_x, lane);
    \\        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, tg_x, lane);
    \\        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, tg_x, lane);
    \\        case 13u: return pop25_ring128_dot_fast<13u, 3u, 3u, 3u, 4u, 12u, 1u>(sg_ptr, tg_x, lane);
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case 13u: return pop25_ring128_dot_fast<13u, 3u, 3u, 3u, 4u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        default: break;
    \\      }
    \\    }
    \\  } else {
    \\    if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 12u, 8u>(sg_ptr, tg_x, lane);
    \\        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 12u, 8u>(sg_ptr, tg_x, lane);
    \\        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 12u, 8u>(sg_ptr, tg_x, lane);
    \\        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, tg_x, lane);
    \\        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, tg_x, lane);
    \\        case 13u: return pop25_ring128_dot_fast<13u, 3u, 3u, 3u, 4u, 12u, 8u>(sg_ptr, tg_x, lane);
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case 13u: return pop25_ring128_dot_fast<13u, 3u, 3u, 3u, 4u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        default: break;
    \\      }
    \\    }
    \\  }
    \\  uint w[16];
    \\  uint w_off = 0u, in_off = 0u;
    \\  while (w_off + 4u <= nw) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + in_off + uint(lane) * 4u);
    \\    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    \\    w[w_off + 2u] = v.z; w[w_off + 3u] = v.w;
    \\    w_off += 4u; in_off += 128u;
    \\  }
    \\  if (w_off + 2u <= nw) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + in_off + uint(lane) * 2u);
    \\    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    \\    w_off += 2u; in_off += 64u;
    \\  }
    \\  if (w_off + 1u <= nw) {
    \\    w[w_off] = sg_ptr[in_off + uint(lane)];
    \\  }
    \\  uchar pat[4];
    \\  sioq_rate_pat(nw, pat);
    \\  const uint total_bits = nw * 32u;
    \\  const uint s_mask = (1u << s_bits) - 1u;
    \\  const uint shift_up = 16u - s_bits;
    \\  uint end_bit = 0u;
    \\  float acc = 0.0f;
    \\  for (uint t = 0u; t < 128u; t += 4u) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      end_bit += uint(pat[j]);
    \\      const uint bp = total_bits - end_bit;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + s_bits > 32u) {
    \\        uint wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      ushort st16 = ushort((val & s_mask) << shift_up);
    \\      const char q = (cb == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
    \\      acc = fma(float(q), float(tg_x[t + j]), acc);
    \\    }
    \\  }
    \\  return acc;
    \\}
    \\
    \\// Compile-time specialized batch-8 grouped trellis dot product (0 dynamic array spill, 0-ULP!)
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB>
    \\inline void pop25_ring128_dot_batch8_fast(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half tg_x[8][128],
    \\    uint cnt,
    \\    ushort lane,
    \\    thread float out_d[8])
    \\{
    \\  uint w[NW];
    \\  uint off = 0u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint s = 0u; s < NW / 4u; ++s) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    \\    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    \\    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    \\    off += 128u;
    \\  }
    \\  if ((NW & 2u) != 0u) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    \\    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    \\    off += 64u;
    \\  }
    \\  if ((NW & 1u) != 0u) {
    \\    w[NW - 1u] = sg_ptr[off + uint(lane)];
    \\  }
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint S_MASK = (1u << S_BITS) - 1u;
    \\  constexpr uint SHIFT_UP = 16u - S_BITS;
    \\  #pragma clang loop unroll(full)
    \\  for (uint m = 0u; m < 8u; ++m) out_d[m] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (uint g = 0u; g < 32u; ++g) {
    \\    constexpr uint P[4] = { P0, P1, P2, P3 };
    \\    uint base_eb = g * STEP4;
    \\    float fq[4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += P[j];
    \\      const uint bp = TOTAL_BITS - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + S_BITS > 32u) {
    \\        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
    \\      const char q = (CB == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
    \\      fq[j] = float(q);
    \\    }
    \\    const uint k0 = g * 4u;
    \\    for (uint m = 0u; m < cnt; ++m) {
    \\      float a = out_d[m];
    \\      a = fma(fq[0], float(tg_x[m][k0 + 0u]), a);
    \\      a = fma(fq[1], float(tg_x[m][k0 + 1u]), a);
    \\      a = fma(fq[2], float(tg_x[m][k0 + 2u]), a);
    \\      a = fma(fq[3], float(tg_x[m][k0 + 3u]), a);
    \\      out_d[m] = a;
    \\    }
    \\  }
    \\}
    \\
    \\// Batch-8 grouped trellis dot product: dispatches compile-time specialized fast paths (0 spill, 0-ULP!)
    \\inline void pop25_ring128_dot_batch8(
    \\    const device uint* sg_ptr,
    \\    const threadgroup half tg_x[8][128],
    \\    uint cnt,
    \\    uint nw,
    \\    uint s_bits,
    \\    uint cb,
    \\    ushort lane,
    \\    thread float out_d[8])
    \\{
    \\  if (cb == 1u) {
    \\    if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_batch8_fast< 8u, 2u, 2u, 2u, 2u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case  9u: pop25_ring128_dot_batch8_fast< 9u, 2u, 2u, 2u, 3u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 10u: pop25_ring128_dot_batch8_fast<10u, 2u, 3u, 2u, 3u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 11u: pop25_ring128_dot_batch8_fast<11u, 2u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 12u: pop25_ring128_dot_batch8_fast<12u, 3u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 13u: pop25_ring128_dot_batch8_fast<13u, 3u, 3u, 3u, 4u, 12u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_batch8_fast< 8u, 2u, 2u, 2u, 2u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case  9u: pop25_ring128_dot_batch8_fast< 9u, 2u, 2u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 10u: pop25_ring128_dot_batch8_fast<10u, 2u, 3u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 11u: pop25_ring128_dot_batch8_fast<11u, 2u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 12u: pop25_ring128_dot_batch8_fast<12u, 3u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 13u: pop25_ring128_dot_batch8_fast<13u, 3u, 3u, 3u, 4u, 16u, 1u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        default: break;
    \\      }
    \\    }
    \\  } else {
    \\    if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_batch8_fast< 8u, 2u, 2u, 2u, 2u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case  9u: pop25_ring128_dot_batch8_fast< 9u, 2u, 2u, 2u, 3u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 10u: pop25_ring128_dot_batch8_fast<10u, 2u, 3u, 2u, 3u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 11u: pop25_ring128_dot_batch8_fast<11u, 2u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 12u: pop25_ring128_dot_batch8_fast<12u, 3u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 13u: pop25_ring128_dot_batch8_fast<13u, 3u, 3u, 3u, 4u, 12u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: pop25_ring128_dot_batch8_fast< 8u, 2u, 2u, 2u, 2u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case  9u: pop25_ring128_dot_batch8_fast< 9u, 2u, 2u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 10u: pop25_ring128_dot_batch8_fast<10u, 2u, 3u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 11u: pop25_ring128_dot_batch8_fast<11u, 2u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 12u: pop25_ring128_dot_batch8_fast<12u, 3u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        case 13u: pop25_ring128_dot_batch8_fast<13u, 3u, 3u, 3u, 4u, 16u, 8u>(sg_ptr, tg_x, cnt, lane, out_d); return;
    \\        default: break;
    \\      }
    \\    }
    \\  }
    \\  uint w[16];
    \\  uint w_off = 0u, in_off = 0u;
    \\  while (w_off + 4u <= nw) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + in_off + uint(lane) * 4u);
    \\    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    \\    w[w_off + 2u] = v.z; w[w_off + 3u] = v.w;
    \\    w_off += 4u; in_off += 128u;
    \\  }
    \\  if (w_off + 2u <= nw) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + in_off + uint(lane) * 2u);
    \\    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    \\    w_off += 2u; in_off += 64u;
    \\  }
    \\  if (w_off + 1u <= nw) {
    \\    w[w_off] = sg_ptr[in_off + uint(lane)];
    \\  }
    \\  uchar pat[4];
    \\  sioq_rate_pat(nw, pat);
    \\  const uint total_bits = nw * 32u;
    \\  const uint s_mask = (1u << s_bits) - 1u;
    \\  const uint shift_up = 16u - s_bits;
    \\  uint end_bit = 0u;
    \\  for (uint m = 0u; m < 8u; ++m) out_d[m] = 0.0f;
    \\  for (uint t = 0u; t < 128u; t += 4u) {
    \\    float fq[4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      end_bit += uint(pat[j]);
    \\      const uint bp = total_bits - end_bit;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + s_bits > 32u) {
    \\        uint wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      ushort st16 = ushort((val & s_mask) << shift_up);
    \\      const char q = (cb == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
    \\      fq[j] = float(q);
    \\    }
    \\    for (uint m = 0u; m < cnt; ++m) {
    \\      float a = out_d[m];
    \\      a = fma(fq[0], float(tg_x[m][t + 0u]), a);
    \\      a = fma(fq[1], float(tg_x[m][t + 1u]), a);
    \\      a = fma(fq[2], float(tg_x[m][t + 2u]), a);
    \\      a = fma(fq[3], float(tg_x[m][t + 3u]), a);
    \\      out_d[m] = a;
    \\    }
    \\  }
    \\}
    \\
    \\inline void prq_i8_dot_batch8(
    \\    const device ushort* seeds16,
    \\    const threadgroup half tg_x[8][128],
    \\    uint cnt,
    \\    thread float out_d[8])
    \\{
    \\  for (uint m = 0u; m < 8u; ++m) out_d[m] = 0.0f;
    \\  for (uint g = 0u; g < 16u; ++g) {
    \\    char w8[8];
    \\    sioq_prq_decode8_i8(seeds16[g], w8);
    \\    const uint k0 = g * 8u;
    \\    for (uint m = 0u; m < cnt; ++m) {
    \\      float a = out_d[m];
    \\      #pragma clang loop unroll(full)
    \\      for (uint j = 0u; j < 8u; ++j) {
    \\        a = fma(float(w8[j]), float(tg_x[m][k0 + j]), a);
    \\      }
    \\      out_d[m] = a;
    \\    }
    \\  }
    \\}
    \\
    \\// Fast 2-pass parallel atomic counting-sort expert bucketer (supports slots up to 65536, tile_m in {8,16})
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_bucket_experts(
    \\    const device int* picks       [[buffer(0)]],
    \\    device uint*      slot_order  [[buffer(1)]],
    \\    device MoeTile*   tiles       [[buffer(2)]],
    \\    device uint*      tile_total  [[buffer(3)]],
    \\    constant BucketArgs& a        [[buffer(4)]],
    \\    uint tid                      [[thread_index_in_threadgroup]])
    \\{
    \\  threadgroup atomic_uint cnts[512];
    \\  threadgroup uint offs[512];
    \\  threadgroup uint t_offs[512];
    \\  threadgroup atomic_uint cursors[512];
    \\  const uint tm = (a.tile_m >= 16u) ? 16u : 8u;
    \\  for (uint e = tid; e < a.experts; e += 256u) {
    \\    atomic_store_explicit(&cnts[e], 0u, memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint s = tid; s < a.slots; s += 256u) {
    \\    const int e = picks[s];
    \\    if (e >= 0 && uint(e) < a.experts) {
    \\      atomic_fetch_add_explicit(&cnts[uint(e)], 1u, memory_order_relaxed);
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid == 0u) {
    \\    uint p = 0u, tp = 0u;
    \\    for (uint e = 0u; e < a.experts; ++e) {
    \\      offs[e] = p;
    \\      t_offs[e] = tp;
    \\      const uint c = atomic_load_explicit(&cnts[e], memory_order_relaxed);
    \\      p += c;
    \\      tp += (c + tm - 1u) / tm;
    \\    }
    \\    tile_total[0] = tp;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint e = tid; e < a.experts; e += 256u) {
    \\    atomic_store_explicit(&cursors[e], offs[e], memory_order_relaxed);
    \\    const uint c = atomic_load_explicit(&cnts[e], memory_order_relaxed);
    \\    if (c == 0u) continue;
    \\    const uint nt = (c + tm - 1u) / tm;
    \\    const uint t0 = t_offs[e];
    \\    const uint b0 = offs[e];
    \\    for (uint ti = 0u; ti < nt; ++ti) {
    \\      const uint rem = c - ti * tm;
    \\      tiles[t0 + ti] = { e, b0 + ti * tm, (rem > tm) ? tm : rem, 0u };
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint s = tid; s < a.slots; s += 256u) {
    \\    const int e = picks[s];
    \\    if (e >= 0 && uint(e) < a.experts) {
    \\      const uint dst = atomic_fetch_add_explicit(&cursors[uint(e)], 1u, memory_order_relaxed);
    \\      slot_order[dst] = s;
    \\    }
    \\  }
    \\}
    \\
    \\// Grouped BM_E=8 POP25/CPT-I8/PRQ-I8 Gate+Up+SwiGLU (8x weight & unpack reuse, 0-ULP exact!)
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_moe_gu_grouped(
    \\    const device uint*    W_gate     [[buffer(0)]],
    \\    const device half*    S_gate     [[buffer(1)]],
    \\    const device uint*    W_up       [[buffer(2)]],
    \\    const device half*    S_up       [[buffer(3)]],
    \\    const device half*    X_rot      [[buffer(4)]],
    \\    const device uint*    slot_order [[buffer(5)]],
    \\    const device MoeTile* tiles      [[buffer(6)]],
    \\    const device uint*    tile_total [[buffer(7)]],
    \\    const device float*   signs_lg   [[buffer(8)]],
    \\    const device float*   signs_lu   [[buffer(9)]],
    \\    const device float*   signs_rd   [[buffer(10)]],
    \\    device half*          act_rot    [[buffer(11)]],
    \\    constant GuArgs&      a          [[buffer(12)]],
    \\    uint2                 gid        [[threadgroup_position_in_grid]],
    \\    ushort                sg         [[simdgroup_index_in_threadgroup]],
    \\    ushort                lane       [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= tile_total[0]) return;
    \\  const MoeTile tile = tiles[gid.y];
    \\  const uint eid = tile.eid;
    \\  const uint cnt = tile.cnt;
    \\  const uint tr  = gid.x;
    \\
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  const uint nwg = a.rate_q4_gate;
    \\  const uint nwu = a.rate_q4_up;
    \\  const ulong sg_words_g = ulong(nwg) * 32ul;
    \\  const ulong sg_words_u = ulong(nwu) * 32ul;
    \\  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
    \\      + ((a.tier_gate == 18u) ? (ulong(a.row_off_gate) * ulong(a.hidden >> 3u))
    \\         : (a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
    \\  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
    \\      + ((a.tier_up == 18u) ? (ulong(a.row_off_up) * ulong(a.hidden >> 3u))
    \\         : (a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
    \\  const device ushort* wg_prq_e = (const device ushort*)wg_e;
    \\  const device ushort* wu_prq_e = (const device ushort*)wu_e;
    \\  const device uchar* sg_raw = ((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate);
    \\  const device uchar* su_raw = ((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up);
    \\  const device half* sg_base = (const device half*)sg_raw
    \\      + ((a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong(tc_cnt)) : ulong(a.row_off_gate));
    \\  const device half* su_base = (const device half*)su_raw
    \\      + ((a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong(tc_cnt)) : ulong(a.row_off_up));
    \\  const device half* sg_e = sg_base + ulong(tr) * ulong(tc_cnt);
    \\  const device half* su_e = su_base + ulong(tr) * ulong(tc_cnt);
    \\  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
    \\      + ulong(a.row_off_gate) * ulong((a.tier_gate == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
    \\  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
    \\      + ulong(a.row_off_up) * ulong((a.tier_up == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
    \\  const uint sub_rb = (tc_cnt + 1u) >> 1u;
    \\
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const uint out_r  = tr * 128u + r_loc;
    \\  const ulong prq_row_seeds = ulong(a.hidden >> 3u);
    \\
    \\  threadgroup half  tg_x[2][8][128];
    \\  threadgroup float tg_g[2][128];
    \\  threadgroup float tg_u[2][128];
    \\  uint slots_loc[8];
    \\  uint rows_loc[8];
    \\  for (uint m = 0u; m < cnt; ++m) {
    \\    slots_loc[m] = slot_order[tile.base + m];
    \\    rows_loc[m]  = slots_loc[m] / a.topk;
    \\  }
    \\
    \\  float acc_g[8], acc_u[8];
    \\  for (uint m = 0u; m < 8u; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }
    \\  const uint sg_row = tr * 4u + r_sg;
    \\
    \\  for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\    const uint tc = tc_base + k_half;
    \\    if (tc < tc_cnt) {
    \\      for (uint m = 0u; m < cnt; ++m) {
    \\        tg_x[k_half][m][r_loc] = X_rot[ulong(rows_loc[m]) * ulong(a.hidden) + tc * 128u + r_loc];
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tc < tc_cnt) {
    \\      float dg[8], du[8];
    \\      if (a.tier_gate == 7u) {
    \\        prq_i8_dot_batch8(wg_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], cnt, dg);
    \\        for (uint m = 0u; m < cnt; ++m) acc_g[m] += dg[m];
    \\      } else if (a.tier_gate == 18u) {
    \\        const device uchar* wg_c = ((const device uchar*)wg_e) + ulong(out_r) * ulong(a.hidden >> 1u) + ulong(tc) * 64ul;
    \\        const device uchar* wg_s = sg_u4 + ulong(out_r) * ulong(a.hidden >> 5u) + ulong(tc) * 4ul;
    \\        hsq4_dot_batch8(wg_c, wg_s, a.scale_mode_gate, tg_x[k_half], cnt, dg);
    \\        for (uint m = 0u; m < cnt; ++m) acc_g[m] += dg[m];
    \\      } else if (a.tier_gate == 23u) {
    \\        const device uchar* wg_r = ((const device uchar*)wg_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
    \\        hi6_dot_batch8(wg_r + ulong(tc) * 64ul, wg_r + ulong(a.hidden >> 1u) + ulong(tc) * 32ul,
    \\                       float(sg_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half], cnt, dg);
    \\        for (uint m = 0u; m < cnt; ++m) acc_g[m] += dg[m];
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        pop25_ring128_dot_batch8(wg_e + sg_idx * sg_words_g, tg_x[k_half], cnt, nwg, a.state_bits, a.cb_gate, lane, dg);
    \\        float scg;
    \\        if (a.scale_mode_gate == 17u) {
    \\          const uchar pb = sg_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\          scg = float(sg_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\        } else {
    \\          scg = float(sg_e[tc]);
    \\        }
    \\        for (uint m = 0u; m < cnt; ++m) acc_g[m] = fma(dg[m], scg, acc_g[m]);
    \\      }
    \\      if (a.tier_up == 7u) {
    \\        prq_i8_dot_batch8(wu_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], cnt, du);
    \\        for (uint m = 0u; m < cnt; ++m) acc_u[m] += du[m];
    \\      } else if (a.tier_up == 18u) {
    \\        const device uchar* wu_c = ((const device uchar*)wu_e) + ulong(out_r) * ulong(a.hidden >> 1u) + ulong(tc) * 64ul;
    \\        const device uchar* wu_s = su_u4 + ulong(out_r) * ulong(a.hidden >> 5u) + ulong(tc) * 4ul;
    \\        hsq4_dot_batch8(wu_c, wu_s, a.scale_mode_up, tg_x[k_half], cnt, du);
    \\        for (uint m = 0u; m < cnt; ++m) acc_u[m] += du[m];
    \\      } else if (a.tier_up == 23u) {
    \\        const device uchar* wu_r = ((const device uchar*)wu_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
    \\        hi6_dot_batch8(wu_r + ulong(tc) * 64ul, wu_r + ulong(a.hidden >> 1u) + ulong(tc) * 32ul,
    \\                       float(su_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half], cnt, du);
    \\        for (uint m = 0u; m < cnt; ++m) acc_u[m] += du[m];
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        pop25_ring128_dot_batch8(wu_e + sg_idx * sg_words_u, tg_x[k_half], cnt, nwu, a.state_bits_up, a.cb_up, lane, du);
    \\        float scu;
    \\        if (a.scale_mode_up == 17u) {
    \\          const uchar pb = su_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\          scu = float(su_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\        } else {
    \\          scu = float(su_e[tc]);
    \\        }
    \\        for (uint m = 0u; m < cnt; ++m) acc_u[m] = fma(du[m], scu, acc_u[m]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  const uint r0 = tr * 128u;
    \\  for (uint m = 0u; m < cnt; ++m) {
    \\    tg_g[k_half][r_loc] = acc_g[m];
    \\    tg_u[k_half][r_loc] = acc_u[m];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg == 0u) {
    \\      float4 gv = float4(tg_g[0][lane]       + tg_g[1][lane],
    \\                         tg_g[0][lane + 32u] + tg_g[1][lane + 32u],
    \\                         tg_g[0][lane + 64u] + tg_g[1][lane + 64u],
    \\                         tg_g[0][lane + 96u] + tg_g[1][lane + 96u]);
    \\      float4 uv = float4(tg_u[0][lane]       + tg_u[1][lane],
    \\                         tg_u[0][lane + 32u] + tg_u[1][lane + 32u],
    \\                         tg_u[0][lane + 64u] + tg_u[1][lane + 64u],
    \\                         tg_u[0][lane + 96u] + tg_u[1][lane + 96u]);
    \\      if (a.tier_gate == 7u || a.tier_gate == 18u) {
    \\        const device half* srg = sg_base + ulong(r0);
    \\        gv.x *= float(srg[lane + 0u]); gv.y *= float(srg[lane + 32u]);
    \\        gv.z *= float(srg[lane + 64u]); gv.w *= float(srg[lane + 96u]);
    \\      }
    \\      if (a.tier_up == 7u || a.tier_up == 18u) {
    \\        const device half* sru = su_base + ulong(r0);
    \\        uv.x *= float(sru[lane + 0u]); uv.y *= float(sru[lane + 32u]);
    \\        uv.z *= float(sru[lane + 64u]); uv.w *= float(sru[lane + 96u]);
    \\      }
    \\      if (a.rot_l_gate != 0u) {
    \\        fwht128_simd4(gv, lane);
    \\        gv.x *= signs_lg[r0 + lane + 0u]; gv.y *= signs_lg[r0 + lane + 32u];
    \\        gv.z *= signs_lg[r0 + lane + 64u]; gv.w *= signs_lg[r0 + lane + 96u];
    \\      }
    \\      if (a.rot_l_up != 0u) {
    \\        fwht128_simd4(uv, lane);
    \\        uv.x *= signs_lu[r0 + lane + 0u]; uv.y *= signs_lu[r0 + lane + 32u];
    \\        uv.z *= signs_lu[r0 + lane + 64u]; uv.w *= signs_lu[r0 + lane + 96u];
    \\      }
    \\      float4 z = float4(q4_swiglu(gv.x, uv.x), q4_swiglu(gv.y, uv.y),
    \\                        q4_swiglu(gv.z, uv.z), q4_swiglu(gv.w, uv.w));
    \\      if (a.rot_r_down != 0u) {
    \\        z.x *= signs_rd[r0 + lane + 0u]; z.y *= signs_rd[r0 + lane + 32u];
    \\        z.z *= signs_rd[r0 + lane + 64u]; z.w *= signs_rd[r0 + lane + 96u];
    \\        fwht128_simd4(z, lane);
    \\      }
    \\      device half* dst = act_rot + ulong(slots_loc[m]) * ulong(a.inter) + r0;
    \\      dst[lane + 0u] = half(z.x); dst[lane + 32u] = half(z.y);
    \\      dst[lane + 64u] = half(z.z); dst[lane + 96u] = half(z.w);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Grouped BM_E=8 POP25/CPT-I8/PRQ-I8 Down Projection (8x weight & unpack reuse, 0-ULP exact!)
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_moe_down_grouped(
    \\    const device uint*    W_down     [[buffer(0)]],
    \\    const device half*    S_down     [[buffer(1)]],
    \\    const device half*    act_rot    [[buffer(2)]],
    \\    const device uint*    slot_order [[buffer(3)]],
    \\    const device MoeTile* tiles      [[buffer(4)]],
    \\    const device uint*    tile_total [[buffer(5)]],
    \\    const device float*   signs_ld   [[buffer(6)]],
    \\    device bfloat*        down_out   [[buffer(7)]],
    \\    constant DownArgs&    a          [[buffer(8)]],
    \\    uint2                 gid        [[threadgroup_position_in_grid]],
    \\    ushort                sg         [[simdgroup_index_in_threadgroup]],
    \\    ushort                lane       [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= tile_total[0]) return;
    \\  const MoeTile tile = tiles[gid.y];
    \\  const uint eid = tile.eid;
    \\  const uint cnt = tile.cnt;
    \\  const uint tr  = gid.x;
    \\
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  const uint nw = a.rate_q4;
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device uint* wd_e = W_down + (ulong(eid) * a.per_expert_data) / 4ul;
    \\  const device ushort* wd_prq_e = (const device ushort*)wd_e;
    \\  const device uchar* sd_raw = ((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super);
    \\  const device half* sd_base = (const device half*)sd_raw;
    \\  const device half* sd_e = sd_base + ulong(tr) * ulong(tc_cnt);
    \\  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);
    \\  const uint sub_rb = (tc_cnt + 1u) >> 1u;
    \\
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const uint out_r  = tr * 128u + r_loc;
    \\  const ulong prq_row_seeds = ulong(a.inter >> 3u);
    \\
    \\  threadgroup half  tg_x[2][8][128];
    \\  threadgroup float tg_y[2][128];
    \\  uint slots_loc[8];
    \\  for (uint m = 0u; m < cnt; ++m) slots_loc[m] = slot_order[tile.base + m];
    \\
    \\  float acc[8];
    \\  for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    \\  const uint sg_row = tr * 4u + r_sg;
    \\
    \\  for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\    const uint tc = tc_base + k_half;
    \\    if (tc < tc_cnt) {
    \\      for (uint m = 0u; m < cnt; ++m) {
    \\        tg_x[k_half][m][r_loc] = act_rot[ulong(slots_loc[m]) * ulong(a.inter) + tc * 128u + r_loc];
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tc < tc_cnt) {
    \\      float dd[8];
    \\      if (a.tier == 7u) {
    \\        prq_i8_dot_batch8(wd_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half], cnt, dd);
    \\        for (uint m = 0u; m < cnt; ++m) acc[m] += dd[m];
    \\      } else if (a.tier == 18u) {
    \\        const device uchar* wd_c = ((const device uchar*)wd_e) + ulong(out_r) * ulong(a.inter >> 1u) + ulong(tc) * 64ul;
    \\        const device uchar* wd_s = sd_u4 + ulong(out_r) * ulong(a.inter >> 5u) + ulong(tc) * 4ul;
    \\        hsq4_dot_batch8(wd_c, wd_s, a.scale_mode, tg_x[k_half], cnt, dd);
    \\        for (uint m = 0u; m < cnt; ++m) acc[m] += dd[m];
    \\      } else if (a.tier == 23u) {
    \\        const device uchar* wd_r = ((const device uchar*)wd_e) + ulong(out_r) * ulong((a.inter >> 2u) * 3u);
    \\        hi6_dot_batch8(wd_r + ulong(tc) * 64ul, wd_r + ulong(a.inter >> 1u) + ulong(tc) * 32ul,
    \\                       float(sd_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half], cnt, dd);
    \\        for (uint m = 0u; m < cnt; ++m) acc[m] += dd[m];
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        pop25_ring128_dot_batch8(wd_e + sg_idx * sg_words, tg_x[k_half], cnt, nw, a.state_bits, a.cb, lane, dd);
    \\        float scd;
    \\        if (a.scale_mode == 17u) {
    \\          const uchar pb = sd_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\          scd = float(sd_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\        } else {
    \\          scd = float(sd_e[tc]);
    \\        }
    \\        for (uint m = 0u; m < cnt; ++m) acc[m] = fma(dd[m], scd, acc[m]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  const uint r0 = tr * 128u;
    \\  for (uint m = 0u; m < cnt; ++m) {
    \\    tg_y[k_half][r_loc] = acc[m];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg == 0u) {
    \\      float4 v = float4(tg_y[0][lane]       + tg_y[1][lane],
    \\                        tg_y[0][lane + 32u] + tg_y[1][lane + 32u],
    \\                        tg_y[0][lane + 64u] + tg_y[1][lane + 64u],
    \\                        tg_y[0][lane + 96u] + tg_y[1][lane + 96u]);
    \\      if (a.tier == 7u || a.tier == 18u) {
    \\        const device half* srd = sd_base + ulong(r0);
    \\        v.x *= float(srd[lane + 0u]); v.y *= float(srd[lane + 32u]);
    \\        v.z *= float(srd[lane + 64u]); v.w *= float(srd[lane + 96u]);
    \\      }
    \\      if (a.rot_l != 0u) {
    \\        fwht128_simd4(v, lane);
    \\        v.x *= signs_ld[r0 + lane + 0u]; v.y *= signs_ld[r0 + lane + 32u];
    \\        v.z *= signs_ld[r0 + lane + 64u]; v.w *= signs_ld[r0 + lane + 96u];
    \\      }
    \\      device bfloat* dst = down_out + ulong(slots_loc[m]) * ulong(a.hidden) + r0;
    \\      dst[lane + 0u] = bfloat(v.x); dst[lane + 32u] = bfloat(v.y);
    \\      dst[lane + 64u] = bfloat(v.z); dst[lane + 96u] = bfloat(v.w);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void q4_pop25_fwht_x(
    \\    const device bfloat* X     [[buffer(0)]],
    \\    const device float* signsR [[buffer(1)]],
    \\    device half* X_rot         [[buffer(2)]],
    \\    constant FwhtArgs& a       [[buffer(3)]],
    \\    uint2 gid                  [[threadgroup_position_in_grid]],
    \\    ushort lane                [[thread_index_in_simdgroup]])
    \\{
    \\  const uint row = gid.y, c0 = gid.x * 128u;
    \\  const device bfloat* src = X + ulong(row) * ulong(a.hidden) + c0;
    \\  device half* dst = X_rot + ulong(row) * ulong(a.hidden) + c0;
    \\  if (a.use_rot == 0u) {
    \\    dst[lane +  0u] = half(float(src[lane +  0u]));
    \\    dst[lane + 32u] = half(float(src[lane + 32u]));
    \\    dst[lane + 64u] = half(float(src[lane + 64u]));
    \\    dst[lane + 96u] = half(float(src[lane + 96u]));
    \\    return;
    \\  }
    \\  const device float* sr = signsR + c0;
    \\  float4 v;
    \\  v.x = float(src[lane +  0u]) * sr[lane +  0u];
    \\  v.y = float(src[lane + 32u]) * sr[lane + 32u];
    \\  v.z = float(src[lane + 64u]) * sr[lane + 64u];
    \\  v.w = float(src[lane + 96u]) * sr[lane + 96u];
    \\  fwht128_simd4(v, lane);
    \\  dst[lane +  0u] = half(v.x);
    \\  dst[lane + 32u] = half(v.y);
    \\  dst[lane + 64u] = half(v.z);
    \\  dst[lane + 96u] = half(v.w);
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_moe_gu(
    \\    const device uint*  W_gate      [[buffer(0)]],
    \\    const device half*  S_gate      [[buffer(1)]],
    \\    const device uint*  W_up        [[buffer(2)]],
    \\    const device half*  S_up        [[buffer(3)]],
    \\    const device half*  X_rot       [[buffer(4)]],
    \\    const device int*   picks       [[buffer(5)]],
    \\    const device float* signs_lg    [[buffer(6)]],
    \\    const device float* signs_lu    [[buffer(7)]],
    \\    const device float* signs_rd    [[buffer(8)]],
    \\    device half*        act_rot     [[buffer(9)]],
    \\    constant GuArgs&    a           [[buffer(10)]],
    \\    uint2               gid         [[threadgroup_position_in_grid]],
    \\    uint                tid         [[thread_index_in_threadgroup]],
    \\    ushort              sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane        [[thread_index_in_simdgroup]])
    \\{
    \\  const uint tr = gid.x, slot_flat = gid.y;
    \\  const uint row = slot_flat / a.topk;
    \\  const int eid = picks[slot_flat];
    \\  if (eid < 0 || uint(eid) >= a.experts) return;
    \\
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  const uint nwg = a.rate_q4_gate;
    \\  const uint nwu = a.rate_q4_up;
    \\  const ulong sg_words_g = ulong(nwg) * 32ul;
    \\  const ulong sg_words_u = ulong(nwu) * 32ul;
    \\  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
    \\      + ((a.tier_gate == 18u) ? (ulong(a.row_off_gate) * ulong(a.hidden >> 3u))
    \\         : (a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
    \\  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
    \\      + ((a.tier_up == 18u) ? (ulong(a.row_off_up) * ulong(a.hidden >> 3u))
    \\         : (a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
    \\  const device ushort* wg_prq_e = (const device ushort*)wg_e;
    \\  const device ushort* wu_prq_e = (const device ushort*)wu_e;
    \\  const device uchar* sg_raw = ((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate);
    \\  const device uchar* su_raw = ((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up);
    \\  const device half* sg_base = (const device half*)sg_raw
    \\      + ((a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong(tc_cnt)) : ulong(a.row_off_gate));
    \\  const device half* su_base = (const device half*)su_raw
    \\      + ((a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong(tc_cnt)) : ulong(a.row_off_up));
    \\  const device half* sg_e = sg_base + ulong(tr) * ulong(tc_cnt);
    \\  const device half* su_e = su_base + ulong(tr) * ulong(tc_cnt);
    \\  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
    \\      + ulong(a.row_off_gate) * ulong((a.tier_gate == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
    \\  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
    \\      + ulong(a.row_off_up) * ulong((a.tier_up == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
    \\  const uint sub_rb = (tc_cnt + 1u) >> 1u;
    \\  const device half* xr_row = X_rot + ulong(row) * ulong(a.hidden);
    \\
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const uint out_r  = tr * 128u + r_loc;
    \\  const ulong prq_row_seeds = ulong(a.hidden >> 3u);
    \\  threadgroup half  tg_x[2][128];
    \\  threadgroup float tg_g[2][128];
    \\  threadgroup float tg_u[2][128];
    \\
    \\  float acc_g = 0.0f, acc_u = 0.0f;
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\    const uint tc = tc_base + k_half;
    \\    if (tc < tc_cnt) {
    \\      tg_x[k_half][r_loc] = xr_row[tc * 128u + r_loc];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tc < tc_cnt) {
    \\      if (a.tier_gate == 7u) {
    \\        acc_g += prq_i8_dot_tile(wg_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half]);
    \\      } else if (a.tier_gate == 18u) {
    \\        const device uchar* wg_c = ((const device uchar*)wg_e) + ulong(out_r) * ulong(a.hidden >> 1u) + ulong(tc) * 64ul;
    \\        const device uchar* wg_s = sg_u4 + ulong(out_r) * ulong(a.hidden >> 5u) + ulong(tc) * 4ul;
    \\        acc_g += hsq4_dot_tile(wg_c, wg_s, a.scale_mode_gate, tg_x[k_half]);
    \\      } else if (a.tier_gate == 23u) {
    \\        const device uchar* wg_r = ((const device uchar*)wg_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
    \\        acc_g += hi6_dot_tile(wg_r + ulong(tc) * 64ul, wg_r + ulong(a.hidden >> 1u) + ulong(tc) * 32ul,
    \\                              float(sg_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half]);
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        float dg = pop25_ring128_dot_tile(wg_e + sg_idx * sg_words_g, tg_x[k_half], nwg, a.state_bits, a.cb_gate, lane);
    \\        float scg;
    \\        if (a.scale_mode_gate == 17u) {
    \\          const uchar pb = sg_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\          scg = float(sg_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\        } else {
    \\          scg = float(sg_e[tc]);
    \\        }
    \\        acc_g = fma(dg, scg, acc_g);
    \\      }
    \\      if (a.tier_up == 7u) {
    \\        acc_u += prq_i8_dot_tile(wu_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half]);
    \\      } else if (a.tier_up == 18u) {
    \\        const device uchar* wu_c = ((const device uchar*)wu_e) + ulong(out_r) * ulong(a.hidden >> 1u) + ulong(tc) * 64ul;
    \\        const device uchar* wu_s = su_u4 + ulong(out_r) * ulong(a.hidden >> 5u) + ulong(tc) * 4ul;
    \\        acc_u += hsq4_dot_tile(wu_c, wu_s, a.scale_mode_up, tg_x[k_half]);
    \\      } else if (a.tier_up == 23u) {
    \\        const device uchar* wu_r = ((const device uchar*)wu_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
    \\        acc_u += hi6_dot_tile(wu_r + ulong(tc) * 64ul, wu_r + ulong(a.hidden >> 1u) + ulong(tc) * 32ul,
    \\                              float(su_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half]);
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        float du = pop25_ring128_dot_tile(wu_e + sg_idx * sg_words_u, tg_x[k_half], nwu, a.state_bits_up, a.cb_up, lane);
    \\        float scu;
    \\        if (a.scale_mode_up == 17u) {
    \\          const uchar pb = su_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\          scu = float(su_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\        } else {
    \\          scu = float(su_e[tc]);
    \\        }
    \\        acc_u = fma(du, scu, acc_u);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  tg_g[k_half][r_loc] = acc_g;
    \\  tg_u[k_half][r_loc] = acc_u;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  if (sg == 0u) {
    \\    const uint r0 = tr * 128u;
    \\    float4 gv = float4(tg_g[0][lane]       + tg_g[1][lane],
    \\                       tg_g[0][lane + 32u] + tg_g[1][lane + 32u],
    \\                       tg_g[0][lane + 64u] + tg_g[1][lane + 64u],
    \\                       tg_g[0][lane + 96u] + tg_g[1][lane + 96u]);
    \\    float4 uv = float4(tg_u[0][lane]       + tg_u[1][lane],
    \\                       tg_u[0][lane + 32u] + tg_u[1][lane + 32u],
    \\                       tg_u[0][lane + 64u] + tg_u[1][lane + 64u],
    \\                       tg_u[0][lane + 96u] + tg_u[1][lane + 96u]);
    \\    if (a.tier_gate == 7u || a.tier_gate == 18u) {
    \\      const device half* srg = sg_base + ulong(r0);
    \\      gv.x *= float(srg[lane +  0u]);
    \\      gv.y *= float(srg[lane + 32u]);
    \\      gv.z *= float(srg[lane + 64u]);
    \\      gv.w *= float(srg[lane + 96u]);
    \\    }
    \\    if (a.tier_up == 7u || a.tier_up == 18u) {
    \\      const device half* sru = su_base + ulong(r0);
    \\      uv.x *= float(sru[lane +  0u]);
    \\      uv.y *= float(sru[lane + 32u]);
    \\      uv.z *= float(sru[lane + 64u]);
    \\      uv.w *= float(sru[lane + 96u]);
    \\    }
    \\    if (a.rot_l_gate != 0u) {
    \\      fwht128_simd4(gv, lane);
    \\      gv.x *= signs_lg[r0 + lane +  0u];
    \\      gv.y *= signs_lg[r0 + lane + 32u];
    \\      gv.z *= signs_lg[r0 + lane + 64u];
    \\      gv.w *= signs_lg[r0 + lane + 96u];
    \\    }
    \\    if (a.rot_l_up != 0u) {
    \\      fwht128_simd4(uv, lane);
    \\      uv.x *= signs_lu[r0 + lane +  0u];
    \\      uv.y *= signs_lu[r0 + lane + 32u];
    \\      uv.z *= signs_lu[r0 + lane + 64u];
    \\      uv.w *= signs_lu[r0 + lane + 96u];
    \\    }
    \\    float4 z;
    \\    z.x = q4_swiglu(gv.x, uv.x);
    \\    z.y = q4_swiglu(gv.y, uv.y);
    \\    z.z = q4_swiglu(gv.z, uv.z);
    \\    z.w = q4_swiglu(gv.w, uv.w);
    \\    if (a.rot_r_down != 0u) {
    \\      z.x *= signs_rd[r0 + lane +  0u];
    \\      z.y *= signs_rd[r0 + lane + 32u];
    \\      z.z *= signs_rd[r0 + lane + 64u];
    \\      z.w *= signs_rd[r0 + lane + 96u];
    \\      fwht128_simd4(z, lane);
    \\    }
    \\    device half* dst = act_rot + ulong(slot_flat) * ulong(a.inter) + r0;
    \\    dst[lane +  0u] = half(z.x);
    \\    dst[lane + 32u] = half(z.y);
    \\    dst[lane + 64u] = half(z.z);
    \\    dst[lane + 96u] = half(z.w);
    \\  }
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void q4_pop25_moe_down(
    \\    const device uint*  W_down      [[buffer(0)]],
    \\    const device half*  S_down      [[buffer(1)]],
    \\    const device half*  act_rot     [[buffer(2)]],
    \\    const device int*   picks       [[buffer(3)]],
    \\    const device float* signs_ld    [[buffer(4)]],
    \\    device bfloat*      down_out    [[buffer(5)]],
    \\    constant DownArgs&  a           [[buffer(6)]],
    \\    uint2               gid         [[threadgroup_position_in_grid]],
    \\    uint                tid         [[thread_index_in_threadgroup]],
    \\    ushort              sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane        [[thread_index_in_simdgroup]])
    \\{
    \\  const uint tr = gid.x, slot_flat = gid.y;
    \\  const int eid = picks[slot_flat];
    \\  if (eid < 0 || uint(eid) >= a.experts) return;
    \\
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  const uint nw = a.rate_q4;
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device uint* wd_e = W_down + (ulong(eid) * a.per_expert_data) / 4ul;
    \\  const device ushort* wd_prq_e = (const device ushort*)wd_e;
    \\  const device uchar* sd_raw = ((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super);
    \\  const device half* sd_base = (const device half*)sd_raw;
    \\  const device half* sd_e = sd_base + ulong(tr) * ulong(tc_cnt);
    \\  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);
    \\  const uint sub_rb = (tc_cnt + 1u) >> 1u;
    \\  const device half* ar_row = act_rot + ulong(slot_flat) * ulong(a.inter);
    \\
    \\  const uint k_half = uint(sg) >> 2u;
    \\  const uint r_sg   = uint(sg) & 3u;
    \\  const uint r_loc  = r_sg * 32u + uint(lane);
    \\  const uint out_r  = tr * 128u + r_loc;
    \\  const ulong prq_row_seeds = ulong(a.inter >> 3u);
    \\  threadgroup half  tg_x[2][128];
    \\  threadgroup float tg_y[2][128];
    \\
    \\  float acc = 0.0f;
    \\  const uint sg_row = tr * 4u + r_sg;
    \\  for (uint tc_base = 0u; tc_base < tc_cnt; tc_base += 2u) {
    \\    const uint tc = tc_base + k_half;
    \\    if (tc < tc_cnt) {
    \\      tg_x[k_half][r_loc] = ar_row[tc * 128u + r_loc];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tc < tc_cnt) {
    \\      if (a.tier == 7u) {
    \\        acc += prq_i8_dot_tile(wd_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half]);
    \\      } else if (a.tier == 18u) {
    \\        const device uchar* wd_c = ((const device uchar*)wd_e) + ulong(out_r) * ulong(a.inter >> 1u) + ulong(tc) * 64ul;
    \\        const device uchar* wd_s = sd_u4 + ulong(out_r) * ulong(a.inter >> 5u) + ulong(tc) * 4ul;
    \\        acc += hsq4_dot_tile(wd_c, wd_s, a.scale_mode, tg_x[k_half]);
    \\      } else if (a.tier == 23u) {
    \\        const device uchar* wd_r = ((const device uchar*)wd_e) + ulong(out_r) * ulong((a.inter >> 2u) * 3u);
    \\        acc += hi6_dot_tile(wd_r + ulong(tc) * 64ul, wd_r + ulong(a.inter >> 1u) + ulong(tc) * 32ul,
    \\                            float(sd_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]), tg_x[k_half]);
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        float d = pop25_ring128_dot_tile(wd_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane);
    \\        float scd;
    \\        if (a.scale_mode == 17u) {
    \\          const uchar pb = sd_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\          const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\          scd = float(sd_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\        } else {
    \\          scd = float(sd_e[tc]);
    \\        }
    \\        acc = fma(d, scd, acc);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  tg_y[k_half][r_loc] = acc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  if (sg == 0u) {
    \\    const uint r0 = tr * 128u;
    \\    float4 v = float4(tg_y[0][lane]       + tg_y[1][lane],
    \\                      tg_y[0][lane + 32u] + tg_y[1][lane + 32u],
    \\                      tg_y[0][lane + 64u] + tg_y[1][lane + 64u],
    \\                      tg_y[0][lane + 96u] + tg_y[1][lane + 96u]);
    \\    if (a.tier == 7u || a.tier == 18u) {
    \\      const device half* srd = sd_base + ulong(r0);
    \\      v.x *= float(srd[lane +  0u]);
    \\      v.y *= float(srd[lane + 32u]);
    \\      v.z *= float(srd[lane + 64u]);
    \\      v.w *= float(srd[lane + 96u]);
    \\    }
    \\    if (a.rot_l != 0u) {
    \\      fwht128_simd4(v, lane);
    \\      v.x *= signs_ld[r0 + lane +  0u];
    \\      v.y *= signs_ld[r0 + lane + 32u];
    \\      v.z *= signs_ld[r0 + lane + 64u];
    \\      v.w *= signs_ld[r0 + lane + 96u];
    \\    }
    \\    device bfloat* dst = down_out + ulong(slot_flat) * ulong(a.hidden) + r0;
    \\    dst[lane +  0u] = bfloat(v.x);
    \\    dst[lane + 32u] = bfloat(v.y);
    \\    dst[lane + 64u] = bfloat(v.z);
    \\    dst[lane + 96u] = bfloat(v.w);
    \\  }
    \\}
    \\
    \\struct MixInvFwhtArgs { uint rows; uint hidden; uint topk; uint pad0; };
    \\
    \\// CVQ W2 Amortized Post-Sum MoE Output Inverse-FWHT (SIOQ_TFLAG_SHARED_MOE_SEED):
    \\// Sums topk rotated expert down_proj outputs with router weights -> 1x FWHT-128 + D_L signs -> adds gated shared expert!
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void q4_pop25_mix_inv_fwht(
    \\    const device bfloat*     experts  [[buffer(0)]],
    \\    const device bfloat*     weights  [[buffer(1)]],
    \\    const device bfloat*     shared   [[buffer(2)]],
    \\    const device bfloat*     gate     [[buffer(3)]],
    \\    const device float*      signs_ld [[buffer(4)]],
    \\    device bfloat*           out      [[buffer(5)]],
    \\    constant MixInvFwhtArgs& a        [[buffer(6)]],
    \\    uint2                    gid      [[threadgroup_position_in_grid]],
    \\    ushort                   lane     [[thread_index_in_simdgroup]])
    \\{
    \\  const uint row = gid.y, c0 = gid.x * 128u;
    \\  if (row >= a.rows || c0 + 128u > a.hidden) return;
    \\  float4 v = float4(0.0f);
    \\  const ulong slot0 = ulong(row) * ulong(a.topk);
    \\  for (uint j = 0u; j < a.topk; ++j) {
    \\    const ulong sl = slot0 + j;
    \\    const float w = float(weights[sl]);
    \\    const device bfloat* e = experts + sl * ulong(a.hidden) + c0;
    \\    v.x += float(e[lane +  0u]) * w;
    \\    v.y += float(e[lane + 32u]) * w;
    \\    v.z += float(e[lane + 64u]) * w;
    \\    v.w += float(e[lane + 96u]) * w;
    \\  }
    \\  fwht128_simd4(v, lane);
    \\  const device float* sl = signs_ld + c0;
    \\  v.x *= sl[lane +  0u];
    \\  v.y *= sl[lane + 32u];
    \\  v.z *= sl[lane + 64u];
    \\  v.w *= sl[lane + 96u];
    \\  const float g = float(bfloat(1.0f / (1.0f + precise::exp(-float(gate[row])))));
    \\  const ulong base = ulong(row) * ulong(a.hidden) + c0;
    \\  const device bfloat* sh = shared + base;
    \\  device bfloat* dst = out + base;
    \\  dst[lane +  0u] = bfloat(float(bfloat(v.x)) + float(bfloat(float(sh[lane +  0u]) * g)));
    \\  dst[lane + 32u] = bfloat(float(bfloat(v.y)) + float(bfloat(float(sh[lane + 32u]) * g)));
    \\  dst[lane + 64u] = bfloat(float(bfloat(v.z)) + float(bfloat(float(sh[lane + 64u]) * g)));
    \\  dst[lane + 96u] = bfloat(float(bfloat(v.w)) + float(bfloat(float(sh[lane + 96u]) * g)));
    \\}
    \\
    \\struct Hsq4W8 { float4 lo, hi; };
    \\struct Hsq4W16 { float4 f0, f1, f2, f3; };
    \\
    \\// Helper: unpack 16 nibbles (1 uint2 = 1 exact G16 scale group!) into four float4s (0 allocas, 1/2 scale loads!)
    \\__attribute__((always_inline)) inline Hsq4W16 hsq4_unpack16_f4(
    \\    uint2 w2,
    \\    uint g16,
    \\    const device uchar* subs,
    \\    uint scale_mode)
    \\{
    \\  const uint w0 = w2.x, w1 = w2.y;
    \\  if (scale_mode == 14u) {
    \\    const uint kw0 = g16 << 1u;
    \\    const uchar sp = subs[g16 >> 1u];
    \\    const uint sh0 = (kw0 & 3u) * 2u;
    \\    const float fmg0 = float(2 * (4 - int((sp >> sh0) & 3u)));
    \\    const float fmg1 = float(2 * (4 - int((sp >> (sh0 + 2u)) & 3u)));
    \\    return Hsq4W16{
    \\      float4(float(2 * int((w0 >>  0u) & 0x0Fu) - 15), float(2 * int((w0 >>  4u) & 0x0Fu) - 15),
    \\             float(2 * int((w0 >>  8u) & 0x0Fu) - 15), float(2 * int((w0 >> 12u) & 0x0Fu) - 15)) * fmg0,
    \\      float4(float(2 * int((w0 >> 16u) & 0x0Fu) - 15), float(2 * int((w0 >> 20u) & 0x0Fu) - 15),
    \\             float(2 * int((w0 >> 24u) & 0x0Fu) - 15), float(2 * int((w0 >> 28u) & 0x0Fu) - 15)) * fmg0,
    \\      float4(float(2 * int((w1 >>  0u) & 0x0Fu) - 15), float(2 * int((w1 >>  4u) & 0x0Fu) - 15),
    \\             float(2 * int((w1 >>  8u) & 0x0Fu) - 15), float(2 * int((w1 >> 12u) & 0x0Fu) - 15)) * fmg1,
    \\      float4(float(2 * int((w1 >> 16u) & 0x0Fu) - 15), float(2 * int((w1 >> 20u) & 0x0Fu) - 15),
    \\             float(2 * int((w1 >> 24u) & 0x0Fu) - 15), float(2 * int((w1 >> 28u) & 0x0Fu) - 15)) * fmg1
    \\    };
    \\  } else {
    \\    const uchar sb = subs[g16 >> 1u];
    \\    const uint m_off = uint(((g16 & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
    \\    const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
    \\    return Hsq4W16{
    \\      float4(float(rl[(w0 >>  0u) & 0x0Fu]), float(rl[(w0 >>  4u) & 0x0Fu]),
    \\             float(rl[(w0 >>  8u) & 0x0Fu]), float(rl[(w0 >> 12u) & 0x0Fu])),
    \\      float4(float(rl[(w0 >> 16u) & 0x0Fu]), float(rl[(w0 >> 20u) & 0x0Fu]),
    \\             float(rl[(w0 >> 24u) & 0x0Fu]), float(rl[(w0 >> 28u) & 0x0Fu])),
    \\      float4(float(rl[(w1 >>  0u) & 0x0Fu]), float(rl[(w1 >>  4u) & 0x0Fu]),
    \\             float(rl[(w1 >>  8u) & 0x0Fu]), float(rl[(w1 >> 12u) & 0x0Fu])),
    \\      float4(float(rl[(w1 >> 16u) & 0x0Fu]), float(rl[(w1 >> 20u) & 0x0Fu]),
    \\             float(rl[(w1 >> 24u) & 0x0Fu]), float(rl[(w1 >> 28u) & 0x0Fu]))
    \\    };
    \\  }
    \\}
    \\
    \\__attribute__((always_inline)) inline float hsq4_dot16(Hsq4W16 w, const device half* xp_base) {
    \\  const device uint4* xp = (const device uint4*)xp_base;
    \\  const uint4 u0 = xp[0], u1 = xp[1];
    \\  return (dot(w.f0, float4(as_type<half4>(u0.xy))) + dot(w.f1, float4(as_type<half4>(u0.zw))))
    \\       + (dot(w.f2, float4(as_type<half4>(u1.xy))) + dot(w.f3, float4(as_type<half4>(u1.zw))));
    \\}
    \\
    \\// Helper: unpack 8 nibbles (1 uint32_t) of HSQ4 into two float4s (G8 uniform or G16 Gaussian, 0 allocas!)
    \\__attribute__((always_inline)) inline Hsq4W8 hsq4_unpack8_f4(
    \\    uint w,
    \\    uint k_word,
    \\    const device uchar* subs,
    \\    uint scale_mode)
    \\{
    \\  if (scale_mode == 14u) {
    \\    const uchar sp = subs[k_word >> 2u];
    \\    const float fmg = float(2 * (4 - int((sp >> ((k_word & 3u) * 2u)) & 3u)));
    \\    return Hsq4W8{
    \\      float4(float(2 * int((w >>  0u) & 0x0Fu) - 15),
    \\             float(2 * int((w >>  4u) & 0x0Fu) - 15),
    \\             float(2 * int((w >>  8u) & 0x0Fu) - 15),
    \\             float(2 * int((w >> 12u) & 0x0Fu) - 15)) * fmg,
    \\      float4(float(2 * int((w >> 16u) & 0x0Fu) - 15),
    \\             float(2 * int((w >> 20u) & 0x0Fu) - 15),
    \\             float(2 * int((w >> 24u) & 0x0Fu) - 15),
    \\             float(2 * int((w >> 28u) & 0x0Fu) - 15)) * fmg
    \\    };
    \\  } else {
    \\    const uint g16 = k_word >> 1u;
    \\    const uchar sb = subs[g16 >> 1u];
    \\    const uint m_off = uint(((g16 & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
    \\    const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
    \\    return Hsq4W8{
    \\      float4(float(rl[(w >>  0u) & 0x0Fu]), float(rl[(w >>  4u) & 0x0Fu]),
    \\             float(rl[(w >>  8u) & 0x0Fu]), float(rl[(w >> 12u) & 0x0Fu])),
    \\      float4(float(rl[(w >> 16u) & 0x0Fu]), float(rl[(w >> 20u) & 0x0Fu]),
    \\             float(rl[(w >> 24u) & 0x0Fu]), float(rl[(w >> 28u) & 0x0Fu]))
    \\    };
    \\  }
    \\}
    \\
    \\// Zero-array SSA-register inner loop helper for true 0-alloca coalesced HSQ4 Gate+Up+SwiGLU
    \\template <uint RN>
    \\__attribute__((always_inline)) inline void hsq4_moe_gu_coal_rn(
    \\    const device uint*  wg_e,
    \\    const device half*  sg_base,
    \\    const device uchar* sg_u4,
    \\    const device uint*  wu_e,
    \\    const device half*  su_base,
    \\    const device uchar* su_u4,
    \\    const device half*  X_rot,
    \\    const threadgroup uint*  tg_slots,
    \\    const threadgroup ulong* tg_xoff,
    \\    threadgroup float (&tg_z)[8][128],
    \\    device half*        act_rot,
    \\    constant GuArgs&    a,
    \\    uint                r0,
    \\    uint                cnt,
    \\    ushort              sg,
    \\    ushort              lane)
    \\{
    \\  const uint k_words = a.hidden >> 3u;
    \\  const uint sub_stride = a.hidden >> 5u;
    \\  for (uint rs = 0u; rs < 16u; ++rs) {
    \\    const uint r_loc = rs * 8u + uint(sg);
    \\    const uint out_r = r0 + r_loc;
    \\    const device uint* wg_row = wg_e + ulong(out_r) * ulong(k_words);
    \\    const device uint* wu_row = wu_e + ulong(out_r) * ulong(k_words);
    \\    const device uchar* sg_row = sg_u4 + ulong(out_r) * ulong(sub_stride);
    \\    const device uchar* su_row = su_u4 + ulong(out_r) * ulong(sub_stride);
    \\
    \\    float4 gl = float4(0.0f), gh = float4(0.0f);
    \\    float4 ul = float4(0.0f), uh = float4(0.0f);
    \\
    \\    for (uint kb = 0u; kb < k_words; kb += 32u) {
    \\      const uint kw = kb + uint(lane);
    \\      if (kw < k_words) {
    \\        const Hsq4W8 gw = hsq4_unpack8_f4(wg_row[kw], kw, sg_row, a.scale_mode_gate);
    \\        const Hsq4W8 uw = hsq4_unpack8_f4(wu_row[kw], kw, su_row, a.scale_mode_up);
    \\        const uint k8 = kw * 8u;
    \\        {
    \\          const device half4* xp = (const device half4*)(X_rot + tg_xoff[0] + k8);
    \\          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    \\          gl.x += dot(gw.lo, x0) + dot(gw.hi, x1);
    \\          ul.x += dot(uw.lo, x0) + dot(uw.hi, x1);
    \\        }
    \\        if (RN >= 2u && 1u < cnt) {
    \\          const device half4* xp = (const device half4*)(X_rot + tg_xoff[1] + k8);
    \\          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    \\          gl.y += dot(gw.lo, x0) + dot(gw.hi, x1);
    \\          ul.y += dot(uw.lo, x0) + dot(uw.hi, x1);
    \\        }
    \\        if (RN >= 4u && 2u < cnt) {
    \\          const device half4* xp = (const device half4*)(X_rot + tg_xoff[2] + k8);
    \\          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    \\          gl.z += dot(gw.lo, x0) + dot(gw.hi, x1);
    \\          ul.z += dot(uw.lo, x0) + dot(uw.hi, x1);
    \\        }
    \\        if (RN >= 4u && 3u < cnt) {
    \\          const device half4* xp = (const device half4*)(X_rot + tg_xoff[3] + k8);
    \\          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    \\          gl.w += dot(gw.lo, x0) + dot(gw.hi, x1);
    \\          ul.w += dot(uw.lo, x0) + dot(uw.hi, x1);
    \\        }
    \\        if (RN >= 8u && 4u < cnt) {
    \\          const device half4* xp = (const device half4*)(X_rot + tg_xoff[4] + k8);
    \\          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    \\          gh.x += dot(gw.lo, x0) + dot(gw.hi, x1);
    \\          uh.x += dot(uw.lo, x0) + dot(uw.hi, x1);
    \\        }
    \\        if (RN >= 8u && 5u < cnt) {
    \\          const device half4* xp = (const device half4*)(X_rot + tg_xoff[5] + k8);
    \\          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    \\          gh.y += dot(gw.lo, x0) + dot(gw.hi, x1);
    \\          uh.y += dot(uw.lo, x0) + dot(uw.hi, x1);
    \\        }
    \\        if (RN >= 8u && 6u < cnt) {
    \\          const device half4* xp = (const device half4*)(X_rot + tg_xoff[6] + k8);
    \\          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    \\          gh.z += dot(gw.lo, x0) + dot(gw.hi, x1);
    \\          uh.z += dot(uw.lo, x0) + dot(uw.hi, x1);
    \\        }
    \\        if (RN >= 8u && 7u < cnt) {
    \\          const device half4* xp = (const device half4*)(X_rot + tg_xoff[7] + k8);
    \\          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
    \\          gh.w += dot(gw.lo, x0) + dot(gw.hi, x1);
    \\          uh.w += dot(uw.lo, x0) + dot(uw.hi, x1);
    \\        }
    \\      }
    \\    }
    \\
    \\    const float row_sg = float(sg_base[out_r]);
    \\    const float row_su = float(su_base[out_r]);
    \\    #define Q4_HSQ4_GU_STORE(M, AG, AU) do { \
    \\      const float gv = simd_sum(AG) * row_sg; \
    \\      const float uv = simd_sum(AU) * row_su; \
    \\      if (lane == 0u) { \
    \\        const float zv = q4_swiglu(gv, uv); \
    \\        if (a.rot_r_down != 0u) tg_z[M][r_loc] = zv; \
    \\        else act_rot[ulong(tg_slots[M]) * ulong(a.inter) + out_r] = half(zv); \
    \\      } \
    \\    } while (0)
    \\    Q4_HSQ4_GU_STORE(0u, gl.x, ul.x);
    \\    if (RN >= 2u && 1u < cnt) Q4_HSQ4_GU_STORE(1u, gl.y, ul.y);
    \\    if (RN >= 4u && 2u < cnt) Q4_HSQ4_GU_STORE(2u, gl.z, ul.z);
    \\    if (RN >= 4u && 3u < cnt) Q4_HSQ4_GU_STORE(3u, gl.w, ul.w);
    \\    if (RN >= 8u && 4u < cnt) Q4_HSQ4_GU_STORE(4u, gh.x, uh.x);
    \\    if (RN >= 8u && 5u < cnt) Q4_HSQ4_GU_STORE(5u, gh.y, uh.y);
    \\    if (RN >= 8u && 6u < cnt) Q4_HSQ4_GU_STORE(6u, gh.z, uh.z);
    \\    if (RN >= 8u && 7u < cnt) Q4_HSQ4_GU_STORE(7u, gh.w, uh.w);
    \\    #undef Q4_HSQ4_GU_STORE
    \\  }
    \\}
    \\
    \\// 100%-coalesced simdgroup-along-K HSQ4 Gate+Up+SwiGLU grouped decode kernel (M=1..8, 0 B private alloca!)
    \\// Grid: (inter/128, max_tiles, 1), TG: (256, 1, 1) = 8 simdgroups, 16 rows/sg
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void q4_hsq4_moe_gu_coal(
    \\    const device uint*  W_gate      [[buffer(0)]],
    \\    const device half*  S_gate      [[buffer(1)]],
    \\    const device uint*  W_up        [[buffer(2)]],
    \\    const device half*  S_up        [[buffer(3)]],
    \\    const device half*  X_rot       [[buffer(4)]],
    \\    const device uint*  slot_order  [[buffer(5)]],
    \\    const device MoeTile* tiles     [[buffer(6)]],
    \\    const device uint*  tile_total  [[buffer(7)]],
    \\    const device float* signs_lg    [[buffer(8)]],
    \\    const device float* signs_lu    [[buffer(9)]],
    \\    const device float* signs_rd    [[buffer(10)]],
    \\    device half*        act_rot     [[buffer(11)]],
    \\    constant GuArgs&    a           [[buffer(12)]],
    \\    uint2               gid         [[threadgroup_position_in_grid]],
    \\    ushort              sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane        [[thread_index_in_simdgroup]])
    \\{
    \\  const uint tile_id = gid.y;
    \\  if (tile_id >= tile_total[0]) return;
    \\  const MoeTile mt = tiles[tile_id];
    \\  const uint eid = mt.eid;
    \\  const uint cnt = mt.cnt;
    \\  if (cnt == 0u || eid >= a.experts) return;
    \\
    \\  const uint tr = gid.x;
    \\  const uint r0 = tr * 128u;
    \\
    \\  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
    \\      + ulong(a.row_off_gate) * ulong(a.hidden >> 3u);
    \\  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
    \\      + ulong(a.row_off_up) * ulong(a.hidden >> 3u);
    \\  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate);
    \\  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up)) + ulong(a.row_off_up);
    \\  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
    \\      + ulong(a.row_off_gate) * ulong(a.hidden >> 5u);
    \\  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
    \\      + ulong(a.row_off_up) * ulong(a.hidden >> 5u);
    \\
    \\  threadgroup uint  tg_slots[8];
    \\  threadgroup ulong tg_xoff[8];
    \\  threadgroup float tg_z[8][128];
    \\  if (sg == 0u && uint(lane) < cnt) {
    \\    const uint sf = slot_order[mt.base + uint(lane)];
    \\    tg_slots[lane] = sf;
    \\    tg_xoff[lane] = ulong(sf / a.topk) * ulong(a.hidden);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  if (cnt == 1u) {
    \\    hsq4_moe_gu_coal_rn<1u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 2u) {
    \\    hsq4_moe_gu_coal_rn<2u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 4u) {
    \\    hsq4_moe_gu_coal_rn<4u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
    \\  } else {
    \\    hsq4_moe_gu_coal_rn<8u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
    \\  }
    \\
    \\  if (a.rot_r_down != 0u) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (uint(sg) < cnt) {
    \\      const uint m = uint(sg);
    \\      float4 z = float4(tg_z[m][lane +  0u] * signs_rd[r0 + lane +  0u],
    \\                        tg_z[m][lane + 32u] * signs_rd[r0 + lane + 32u],
    \\                        tg_z[m][lane + 64u] * signs_rd[r0 + lane + 64u],
    \\                        tg_z[m][lane + 96u] * signs_rd[r0 + lane + 96u]);
    \\      fwht128_simd4(z, lane);
    \\      device half* dst = act_rot + ulong(tg_slots[m]) * ulong(a.inter) + r0;
    \\      dst[lane +  0u] = half(z.x);
    \\      dst[lane + 32u] = half(z.y);
    \\      dst[lane + 64u] = half(z.z);
    \\      dst[lane + 96u] = half(z.w);
    \\    }
    \\  }
    \\}
    \\
    \\template <uint RN>
    \\__attribute__((always_inline)) inline void hsq4_moe_down_coal_rn(
    \\    const device uint*  wd_e,
    \\    const device half*  sd_base,
    \\    const device uchar* sd_u4,
    \\    const device half*  act_rot,
    \\    const threadgroup uint*  tg_slots,
    \\    const threadgroup ulong* tg_xoff,
    \\    device bfloat*      down_out,
    \\    constant DownArgs&  a,
    \\    uint                r0,
    \\    uint                cnt,
    \\    ushort              sg,
    \\    ushort              lane)
    \\{
    \\  const uint k_g16 = a.inter >> 4u;
    \\  const uint sub_stride = a.inter >> 5u;
    \\  const device uint2* wd_e2 = (const device uint2*)wd_e;
    \\  for (uint rs = 0u; rs < 8u; ++rs) {
    \\    const uint out_r = r0 + rs * 4u + uint(sg);
    \\    if (out_r >= a.hidden) break;
    \\    const device uint2* wd_row = wd_e2 + ulong(out_r) * ulong(k_g16);
    \\    const device uchar* sd_row = sd_u4 + ulong(out_r) * ulong(sub_stride);
    \\
    \\    float4 al = float4(0.0f), ah = float4(0.0f);
    \\
    \\    for (uint kb = 0u; kb < k_g16; kb += 32u) {
    \\      const uint g16 = kb + uint(lane);
    \\      if (g16 < k_g16) {
    \\        const Hsq4W16 dw = hsq4_unpack16_f4(wd_row[g16], g16, sd_row, a.scale_mode);
    \\        const uint k16 = g16 << 4u;
    \\        al.x += hsq4_dot16(dw, act_rot + tg_xoff[0] + k16);
    \\        if (RN >= 2u && 1u < cnt) al.y += hsq4_dot16(dw, act_rot + tg_xoff[1] + k16);
    \\        if (RN >= 4u && 2u < cnt) al.z += hsq4_dot16(dw, act_rot + tg_xoff[2] + k16);
    \\        if (RN >= 4u && 3u < cnt) al.w += hsq4_dot16(dw, act_rot + tg_xoff[3] + k16);
    \\        if (RN >= 8u && 4u < cnt) ah.x += hsq4_dot16(dw, act_rot + tg_xoff[4] + k16);
    \\        if (RN >= 8u && 5u < cnt) ah.y += hsq4_dot16(dw, act_rot + tg_xoff[5] + k16);
    \\        if (RN >= 8u && 6u < cnt) ah.z += hsq4_dot16(dw, act_rot + tg_xoff[6] + k16);
    \\        if (RN >= 8u && 7u < cnt) ah.w += hsq4_dot16(dw, act_rot + tg_xoff[7] + k16);
    \\      }
    \\    }
    \\
    \\    const float row_sd = float(sd_base[out_r]);
    \\    #define Q4_HSQ4_DN_STORE(M, AV) do { \
    \\      const float yv = simd_sum(AV) * row_sd; \
    \\      if (lane == 0u) down_out[ulong(tg_slots[M]) * ulong(a.hidden) + out_r] = bfloat(yv); \
    \\    } while (0)
    \\    Q4_HSQ4_DN_STORE(0u, al.x);
    \\    if (RN >= 2u && 1u < cnt) Q4_HSQ4_DN_STORE(1u, al.y);
    \\    if (RN >= 4u && 2u < cnt) Q4_HSQ4_DN_STORE(2u, al.z);
    \\    if (RN >= 4u && 3u < cnt) Q4_HSQ4_DN_STORE(3u, al.w);
    \\    if (RN >= 8u && 4u < cnt) Q4_HSQ4_DN_STORE(4u, ah.x);
    \\    if (RN >= 8u && 5u < cnt) Q4_HSQ4_DN_STORE(5u, ah.y);
    \\    if (RN >= 8u && 6u < cnt) Q4_HSQ4_DN_STORE(6u, ah.z);
    \\    if (RN >= 8u && 7u < cnt) Q4_HSQ4_DN_STORE(7u, ah.w);
    \\    #undef Q4_HSQ4_DN_STORE
    \\  }
    \\}
    \\
    \\// 100%-coalesced simdgroup-along-K HSQ4 Down grouped decode kernel (M=1..8, 0 B private alloca, 96 B TG!)
    \\// Grid: (hidden/32, max_tiles, 1), TG: (128, 1, 1) = 4 simdgroups, 8 rows/sg
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hsq4_moe_down_coal(
    \\    const device uint*  W_down      [[buffer(0)]],
    \\    const device half*  S_down      [[buffer(1)]],
    \\    const device half*  act_rot     [[buffer(2)]],
    \\    const device uint*  slot_order  [[buffer(3)]],
    \\    const device MoeTile* tiles     [[buffer(4)]],
    \\    const device uint*  tile_total  [[buffer(5)]],
    \\    const device float* signs_ld    [[buffer(6)]],
    \\    device bfloat*      down_out    [[buffer(7)]],
    \\    constant DownArgs&  a           [[buffer(8)]],
    \\    uint2               gid         [[threadgroup_position_in_grid]],
    \\    ushort              sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane        [[thread_index_in_simdgroup]])
    \\{
    \\  const uint tile_id = gid.y;
    \\  if (tile_id >= tile_total[0]) return;
    \\  const MoeTile mt = tiles[tile_id];
    \\  const uint eid = mt.eid;
    \\  const uint cnt = mt.cnt;
    \\  if (cnt == 0u || eid >= a.experts) return;
    \\
    \\  const uint r0 = gid.x * 32u;
    \\  const device uint* wd_e = W_down + (ulong(eid) * a.per_expert_data) / 4ul;
    \\  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
    \\  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);
    \\
    \\  threadgroup uint  tg_slots[8];
    \\  threadgroup ulong tg_xoff[8];
    \\  if (sg == 0u && uint(lane) < cnt) {
    \\    const uint sf = slot_order[mt.base + uint(lane)];
    \\    tg_slots[lane] = sf;
    \\    tg_xoff[lane] = ulong(sf) * ulong(a.inter);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  if (cnt == 1u) {
    \\    hsq4_moe_down_coal_rn<1u>(wd_e, sd_base, sd_u4, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 2u) {
    \\    hsq4_moe_down_coal_rn<2u>(wd_e, sd_base, sd_u4, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 4u) {
    \\    hsq4_moe_down_coal_rn<4u>(wd_e, sd_base, sd_u4, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
    \\  } else {
    \\    hsq4_moe_down_coal_rn<8u>(wd_e, sd_base, sd_u4, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
    \\  }
    \\}
    \\
    \\// 32-row/TG, 96 B TG SRAM, 0-alloca, 16-nibble uint2 G16 coalesced HSQ4 Gate+Up+SwiGLU for ROT_NONE
    \\template <uint RN>
    \\__attribute__((always_inline)) inline void hsq4_moe_gu_coal_32_rn(
    \\    const device uint*  wg_e,
    \\    const device half*  sg_base,
    \\    const device uchar* sg_u4,
    \\    const device uint*  wu_e,
    \\    const device half*  su_base,
    \\    const device uchar* su_u4,
    \\    const device half*  X_rot,
    \\    const threadgroup uint*  tg_slots,
    \\    const threadgroup ulong* tg_xoff,
    \\    device half*        act_rot,
    \\    constant GuArgs&    a,
    \\    uint                r0,
    \\    uint                cnt,
    \\    ushort              sg,
    \\    ushort              lane)
    \\{
    \\  const uint k_g16 = a.hidden >> 4u;
    \\  const uint sub_stride = a.hidden >> 5u;
    \\  const device uint2* wg_e2 = (const device uint2*)wg_e;
    \\  const device uint2* wu_e2 = (const device uint2*)wu_e;
    \\  for (uint rs = 0u; rs < 8u; ++rs) {
    \\    const uint out_r = r0 + rs * 4u + uint(sg);
    \\    if (out_r >= a.inter) break;
    \\    const device uint2* wg_row = wg_e2 + ulong(out_r) * ulong(k_g16);
    \\    const device uint2* wu_row = wu_e2 + ulong(out_r) * ulong(k_g16);
    \\    const device uchar* sg_row = sg_u4 + ulong(out_r) * ulong(sub_stride);
    \\    const device uchar* su_row = su_u4 + ulong(out_r) * ulong(sub_stride);
    \\
    \\    float4 gl = float4(0.0f), gh = float4(0.0f);
    \\    float4 ul = float4(0.0f), uh = float4(0.0f);
    \\
    \\    for (uint kb = 0u; kb < k_g16; kb += 32u) {
    \\      const uint g16 = kb + uint(lane);
    \\      if (g16 < k_g16) {
    \\        const Hsq4W16 gw = hsq4_unpack16_f4(wg_row[g16], g16, sg_row, a.scale_mode_gate);
    \\        const Hsq4W16 uw = hsq4_unpack16_f4(wu_row[g16], g16, su_row, a.scale_mode_up);
    \\        const uint k16 = g16 << 4u;
    \\        #define Q4_GU16_M(M, AG, AU) do { \
    \\          const device uint4* xp = (const device uint4*)(X_rot + tg_xoff[M] + k16); \
    \\          const uint4 u0 = xp[0], u1 = xp[1]; \
    \\          const float4 x0 = float4(as_type<half4>(u0.xy)), x1 = float4(as_type<half4>(u0.zw)); \
    \\          const float4 x2 = float4(as_type<half4>(u1.xy)), x3 = float4(as_type<half4>(u1.zw)); \
    \\          AG += (dot(gw.f0, x0) + dot(gw.f1, x1)) + (dot(gw.f2, x2) + dot(gw.f3, x3)); \
    \\          AU += (dot(uw.f0, x0) + dot(uw.f1, x1)) + (dot(uw.f2, x2) + dot(uw.f3, x3)); \
    \\        } while (0)
    \\        Q4_GU16_M(0u, gl.x, ul.x);
    \\        if (RN >= 2u && 1u < cnt) Q4_GU16_M(1u, gl.y, ul.y);
    \\        if (RN >= 4u && 2u < cnt) Q4_GU16_M(2u, gl.z, ul.z);
    \\        if (RN >= 4u && 3u < cnt) Q4_GU16_M(3u, gl.w, ul.w);
    \\        if (RN >= 8u && 4u < cnt) Q4_GU16_M(4u, gh.x, uh.x);
    \\        if (RN >= 8u && 5u < cnt) Q4_GU16_M(5u, gh.y, uh.y);
    \\        if (RN >= 8u && 6u < cnt) Q4_GU16_M(6u, gh.z, uh.z);
    \\        if (RN >= 8u && 7u < cnt) Q4_GU16_M(7u, gh.w, uh.w);
    \\        #undef Q4_GU16_M
    \\      }
    \\    }
    \\
    \\    const float row_sg = float(sg_base[out_r]);
    \\    const float row_su = float(su_base[out_r]);
    \\    #define Q4_HSQ4_GU32_ST(M, AG, AU) do { \
    \\      const float gv = simd_sum(AG) * row_sg; \
    \\      const float uv = simd_sum(AU) * row_su; \
    \\      if (lane == 0u) act_rot[ulong(tg_slots[M]) * ulong(a.inter) + out_r] = half(q4_swiglu(gv, uv)); \
    \\    } while (0)
    \\    Q4_HSQ4_GU32_ST(0u, gl.x, ul.x);
    \\    if (RN >= 2u && 1u < cnt) Q4_HSQ4_GU32_ST(1u, gl.y, ul.y);
    \\    if (RN >= 4u && 2u < cnt) Q4_HSQ4_GU32_ST(2u, gl.z, ul.z);
    \\    if (RN >= 4u && 3u < cnt) Q4_HSQ4_GU32_ST(3u, gl.w, ul.w);
    \\    if (RN >= 8u && 4u < cnt) Q4_HSQ4_GU32_ST(4u, gh.x, uh.x);
    \\    if (RN >= 8u && 5u < cnt) Q4_HSQ4_GU32_ST(5u, gh.y, uh.y);
    \\    if (RN >= 8u && 6u < cnt) Q4_HSQ4_GU32_ST(6u, gh.z, uh.z);
    \\    if (RN >= 8u && 7u < cnt) Q4_HSQ4_GU32_ST(7u, gh.w, uh.w);
    \\    #undef Q4_HSQ4_GU32_ST
    \\  }
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hsq4_moe_gu_coal_32(
    \\    const device uint*  W_gate      [[buffer(0)]],
    \\    const device half*  S_gate      [[buffer(1)]],
    \\    const device uint*  W_up        [[buffer(2)]],
    \\    const device half*  S_up        [[buffer(3)]],
    \\    const device half*  X_rot       [[buffer(4)]],
    \\    const device uint*  slot_order  [[buffer(5)]],
    \\    const device MoeTile* tiles     [[buffer(6)]],
    \\    const device uint*  tile_total  [[buffer(7)]],
    \\    const device float* signs_lg    [[buffer(8)]],
    \\    const device float* signs_lu    [[buffer(9)]],
    \\    const device float* signs_rd    [[buffer(10)]],
    \\    device half*        act_rot     [[buffer(11)]],
    \\    constant GuArgs&    a           [[buffer(12)]],
    \\    uint2               gid         [[threadgroup_position_in_grid]],
    \\    ushort              sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane        [[thread_index_in_simdgroup]])
    \\{
    \\  const uint tile_id = gid.y;
    \\  if (tile_id >= tile_total[0]) return;
    \\  const MoeTile mt = tiles[tile_id];
    \\  const uint eid = mt.eid;
    \\  const uint cnt = mt.cnt;
    \\  if (cnt == 0u || eid >= a.experts) return;
    \\
    \\  const uint r0 = gid.x * 32u;
    \\  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
    \\      + ulong(a.row_off_gate) * ulong(a.hidden >> 3u);
    \\  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
    \\      + ulong(a.row_off_up) * ulong(a.hidden >> 3u);
    \\  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate);
    \\  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up)) + ulong(a.row_off_up);
    \\  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
    \\      + ulong(a.row_off_gate) * ulong(a.hidden >> 5u);
    \\  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
    \\      + ulong(a.row_off_up) * ulong(a.hidden >> 5u);
    \\
    \\  threadgroup uint  tg_slots[8];
    \\  threadgroup ulong tg_xoff[8];
    \\  if (sg == 0u && uint(lane) < cnt) {
    \\    const uint sf = slot_order[mt.base + uint(lane)];
    \\    tg_slots[lane] = sf;
    \\    tg_xoff[lane] = ulong(sf / a.topk) * ulong(a.hidden);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  if (cnt == 1u) {
    \\    hsq4_moe_gu_coal_32_rn<1u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, act_rot, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 2u) {
    \\    hsq4_moe_gu_coal_32_rn<2u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, act_rot, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 4u) {
    \\    hsq4_moe_gu_coal_32_rn<4u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, act_rot, a, r0, cnt, sg, lane);
    \\  } else {
    \\    hsq4_moe_gu_coal_32_rn<8u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, act_rot, a, r0, cnt, sg, lane);
    \\  }
    \\}
    \\
    \\// Zero-bucket, 0 B TG SRAM, 0-alloca, 16-nibble uint2 M=1 coalesced HSQ4 Gate+Up+SwiGLU
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hsq4_moe_gu_coal_32_m1(
    \\    const device uint*  W_gate      [[buffer(0)]],
    \\    const device half*  S_gate      [[buffer(1)]],
    \\    const device uint*  W_up        [[buffer(2)]],
    \\    const device half*  S_up        [[buffer(3)]],
    \\    const device half*  X_rot       [[buffer(4)]],
    \\    const device uint*  picks       [[buffer(5)]],
    \\    device half*        act_rot     [[buffer(6)]],
    \\    constant GuArgs&    a           [[buffer(7)]],
    \\    uint2               gid         [[threadgroup_position_in_grid]],
    \\    ushort              sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane        [[thread_index_in_simdgroup]])
    \\{
    \\  const uint sf = gid.y;
    \\  const uint eid = picks[sf];
    \\  if (eid >= a.experts) return;
    \\  const uint r0 = gid.x * 32u;
    \\  const uint k_g16 = a.hidden >> 4u;
    \\  const uint sub_stride = a.hidden >> 5u;
    \\  const ulong xoff = ulong(sf / a.topk) * ulong(a.hidden);
    \\  const device uint2* wg_e = (const device uint2*)(W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
    \\      + ulong(a.row_off_gate) * ulong(a.hidden >> 3u));
    \\  const device uint2* wu_e = (const device uint2*)(W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
    \\      + ulong(a.row_off_up) * ulong(a.hidden >> 3u));
    \\  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate);
    \\  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up)) + ulong(a.row_off_up);
    \\  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
    \\      + ulong(a.row_off_gate) * ulong(a.hidden >> 5u);
    \\  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
    \\      + ulong(a.row_off_up) * ulong(a.hidden >> 5u);
    \\  for (uint rs = 0u; rs < 8u; ++rs) {
    \\    const uint out_r = r0 + rs * 4u + uint(sg);
    \\    if (out_r >= a.inter) break;
    \\    const device uint2* wg_row = wg_e + ulong(out_r) * ulong(k_g16);
    \\    const device uint2* wu_row = wu_e + ulong(out_r) * ulong(k_g16);
    \\    const device uchar* sg_row = sg_u4 + ulong(out_r) * ulong(sub_stride);
    \\    const device uchar* su_row = su_u4 + ulong(out_r) * ulong(sub_stride);
    \\    float ag = 0.0f, au = 0.0f;
    \\    for (uint kb = 0u; kb < k_g16; kb += 32u) {
    \\      const uint g16 = kb + uint(lane);
    \\      if (g16 < k_g16) {
    \\        const Hsq4W16 gw = hsq4_unpack16_f4(wg_row[g16], g16, sg_row, a.scale_mode_gate);
    \\        const Hsq4W16 uw = hsq4_unpack16_f4(wu_row[g16], g16, su_row, a.scale_mode_up);
    \\        const device uint4* xp = (const device uint4*)(X_rot + xoff + (g16 << 4u));
    \\        const uint4 u0 = xp[0], u1 = xp[1];
    \\        const float4 x0 = float4(as_type<half4>(u0.xy)), x1 = float4(as_type<half4>(u0.zw));
    \\        const float4 x2 = float4(as_type<half4>(u1.xy)), x3 = float4(as_type<half4>(u1.zw));
    \\        ag += (dot(gw.f0, x0) + dot(gw.f1, x1)) + (dot(gw.f2, x2) + dot(gw.f3, x3));
    \\        au += (dot(uw.f0, x0) + dot(uw.f1, x1)) + (dot(uw.f2, x2) + dot(uw.f3, x3));
    \\      }
    \\    }
    \\    const float gv = simd_sum(ag) * float(sg_base[out_r]);
    \\    const float uv = simd_sum(au) * float(su_base[out_r]);
    \\    if (lane == 0u) act_rot[ulong(sf) * ulong(a.inter) + out_r] = half(q4_swiglu(gv, uv));
    \\  }
    \\}
    \\
    \\// Zero-bucket, 0 B TG SRAM, 0-alloca, 16-nibble uint2 M=1 coalesced HSQ4 Down (single-pass on inter=512!)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hsq4_moe_down_coal_m1(
    \\    const device uint*  W_down      [[buffer(0)]],
    \\    const device half*  S_down      [[buffer(1)]],
    \\    const device half*  act_rot     [[buffer(2)]],
    \\    const device uint*  picks       [[buffer(3)]],
    \\    device bfloat*      down_out    [[buffer(4)]],
    \\    constant DownArgs&  a           [[buffer(5)]],
    \\    uint2               gid         [[threadgroup_position_in_grid]],
    \\    ushort              sg          [[simdgroup_index_in_threadgroup]],
    \\    ushort              lane        [[thread_index_in_simdgroup]])
    \\{
    \\  const uint sf = gid.y;
    \\  const uint eid = picks[sf];
    \\  if (eid >= a.experts) return;
    \\  const uint r0 = gid.x * 32u;
    \\  const uint k_g16 = a.inter >> 4u;
    \\  const uint sub_stride = a.inter >> 5u;
    \\  const ulong xoff = ulong(sf) * ulong(a.inter);
    \\  const device uint2* wd_e = (const device uint2*)(W_down + (ulong(eid) * a.per_expert_data) / 4ul);
    \\  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
    \\  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);
    \\  for (uint rs = 0u; rs < 8u; ++rs) {
    \\    const uint out_r = r0 + rs * 4u + uint(sg);
    \\    if (out_r >= a.hidden) break;
    \\    const device uint2* wd_row = wd_e + ulong(out_r) * ulong(k_g16);
    \\    const device uchar* sd_row = sd_u4 + ulong(out_r) * ulong(sub_stride);
    \\    float acc = 0.0f;
    \\    for (uint kb = 0u; kb < k_g16; kb += 32u) {
    \\      const uint g16 = kb + uint(lane);
    \\      if (g16 < k_g16) {
    \\        const Hsq4W16 dw = hsq4_unpack16_f4(wd_row[g16], g16, sd_row, a.scale_mode);
    \\        acc += hsq4_dot16(dw, act_rot + xoff + (g16 << 4u));
    \\      }
    \\    }
    \\    const float yv = simd_sum(acc) * float(sd_base[out_r]);
    \\    if (lane == 0u) down_out[ulong(sf) * ulong(a.hidden) + out_r] = bfloat(yv);
    \\  }
    \\}
    \\
    \\// ===== 100%-Coalesced Warp-per-Row HI6 (tier=23, scale_mode=12, HI_G128_F16) MoE Kernels =====
    \\__attribute__((always_inline)) inline Hsq4W16 hi6_unpack16_f4(uint2 lo2, uint h) {
    \\  const uint w0 = lo2.x, w1 = lo2.y;
    \\  return Hsq4W16{
    \\    float4(float(char((((w0 >>  0u) & 0x0Fu) | (((h >>  0u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w0 >>  4u) & 0x0Fu) | (((h >>  2u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w0 >>  8u) & 0x0Fu) | (((h >>  4u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w0 >> 12u) & 0x0Fu) | (((h >>  6u) & 3u) << 4u)) << 2u ^ 0x80u))),
    \\    float4(float(char((((w0 >> 16u) & 0x0Fu) | (((h >>  8u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w0 >> 20u) & 0x0Fu) | (((h >> 10u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w0 >> 24u) & 0x0Fu) | (((h >> 12u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w0 >> 28u) & 0x0Fu) | (((h >> 14u) & 3u) << 4u)) << 2u ^ 0x80u))),
    \\    float4(float(char((((w1 >>  0u) & 0x0Fu) | (((h >> 16u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w1 >>  4u) & 0x0Fu) | (((h >> 18u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w1 >>  8u) & 0x0Fu) | (((h >> 20u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w1 >> 12u) & 0x0Fu) | (((h >> 22u) & 3u) << 4u)) << 2u ^ 0x80u))),
    \\    float4(float(char((((w1 >> 16u) & 0x0Fu) | (((h >> 24u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w1 >> 20u) & 0x0Fu) | (((h >> 26u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w1 >> 24u) & 0x0Fu) | (((h >> 28u) & 3u) << 4u)) << 2u ^ 0x80u)),
    \\           float(char((((w1 >> 28u) & 0x0Fu) | (((h >> 30u) & 3u) << 4u)) << 2u ^ 0x80u)))
    \\  };
    \\}
    \\
    \\template <uint RN>
    \\__attribute__((always_inline)) inline void hi6_moe_gu_coal_rn(
    \\    const device uchar* wg_e,
    \\    const device half*  sg_base,
    \\    const device uchar* wu_e,
    \\    const device half*  su_base,
    \\    const device half*  X_rot,
    \\    const threadgroup uint*  tg_slots,
    \\    const threadgroup ulong* tg_xoff,
    \\    threadgroup float (&tg_z)[8][128],
    \\    device half*        act_rot,
    \\    constant GuArgs&    a,
    \\    uint                r0,
    \\    uint                cnt,
    \\    ushort              sg,
    \\    ushort              lane)
    \\{
    \\  const uint k_g16 = a.hidden >> 4u;
    \\  const uint nb = a.hidden >> 7u;
    \\  const ulong lo_bytes = ulong(a.hidden >> 1u);
    \\  const ulong row_stride = lo_bytes + ulong(a.hidden >> 2u);
    \\  for (uint rs = 0u; rs < 16u; ++rs) {
    \\    const uint r_loc = rs * 8u + uint(sg);
    \\    const uint out_r = r0 + r_loc;
    \\    const device uchar* wg_r = wg_e + ulong(out_r) * row_stride;
    \\    const device uchar* wu_r = wu_e + ulong(out_r) * row_stride;
    \\    const device uint2* wg_lo = (const device uint2*)wg_r;
    \\    const device uint*  wg_hi = (const device uint*)(wg_r + lo_bytes);
    \\    const device uint2* wu_lo = (const device uint2*)wu_r;
    \\    const device uint*  wu_hi = (const device uint*)(wu_r + lo_bytes);
    \\    const device half*  sg_r = sg_base + ulong(out_r) * ulong(nb);
    \\    const device half*  su_r = su_base + ulong(out_r) * ulong(nb);
    \\    float4 gl = float4(0.0f), gh = float4(0.0f);
    \\    float4 ul = float4(0.0f), uh = float4(0.0f);
    \\    for (uint kb = 0u; kb < k_g16; kb += 32u) {
    \\      const uint g16 = kb + uint(lane);
    \\      if (g16 < k_g16) {
    \\        const uint blk = g16 >> 3u;
    \\        const float scg = float(sg_r[blk]);
    \\        const float scu = float(su_r[blk]);
    \\        const Hsq4W16 gw = hi6_unpack16_f4(wg_lo[g16], wg_hi[g16]);
    \\        const Hsq4W16 uw = hi6_unpack16_f4(wu_lo[g16], wu_hi[g16]);
    \\        const uint k16 = g16 << 4u;
    \\        #define Q4_HI6_GU_ACC(M, GV, UV) do { \
    \\          const device uint4* xp = (const device uint4*)(X_rot + tg_xoff[M] + k16); \
    \\          const uint4 u0 = xp[0], u1 = xp[1]; \
    \\          const float4 x0 = float4(as_type<half4>(u0.xy)), x1 = float4(as_type<half4>(u0.zw)); \
    \\          const float4 x2 = float4(as_type<half4>(u1.xy)), x3 = float4(as_type<half4>(u1.zw)); \
    \\          GV += ((dot(gw.f0, x0) + dot(gw.f1, x1)) + (dot(gw.f2, x2) + dot(gw.f3, x3))) * scg; \
    \\          UV += ((dot(uw.f0, x0) + dot(uw.f1, x1)) + (dot(uw.f2, x2) + dot(uw.f3, x3))) * scu; \
    \\        } while (0)
    \\        Q4_HI6_GU_ACC(0u, gl.x, ul.x);
    \\        if (RN >= 2u && 1u < cnt) Q4_HI6_GU_ACC(1u, gl.y, ul.y);
    \\        if (RN >= 4u && 2u < cnt) Q4_HI6_GU_ACC(2u, gl.z, ul.z);
    \\        if (RN >= 4u && 3u < cnt) Q4_HI6_GU_ACC(3u, gl.w, ul.w);
    \\        if (RN >= 8u && 4u < cnt) Q4_HI6_GU_ACC(4u, gh.x, uh.x);
    \\        if (RN >= 8u && 5u < cnt) Q4_HI6_GU_ACC(5u, gh.y, uh.y);
    \\        if (RN >= 8u && 6u < cnt) Q4_HI6_GU_ACC(6u, gh.z, uh.z);
    \\        if (RN >= 8u && 7u < cnt) Q4_HI6_GU_ACC(7u, gh.w, uh.w);
    \\        #undef Q4_HI6_GU_ACC
    \\      }
    \\    }
    \\    #define Q4_HI6_GU_ST(M, GV, UV) do { \
    \\      const float gv = simd_sum(GV); \
    \\      const float uv = simd_sum(UV); \
    \\      if (lane == 0u) { \
    \\        const float zv = q4_swiglu(gv, uv); \
    \\        if (a.rot_r_down != 0u) tg_z[M][r_loc] = zv; \
    \\        else act_rot[ulong(tg_slots[M]) * ulong(a.inter) + out_r] = half(zv); \
    \\      } \
    \\    } while (0)
    \\    Q4_HI6_GU_ST(0u, gl.x, ul.x);
    \\    if (RN >= 2u && 1u < cnt) Q4_HI6_GU_ST(1u, gl.y, ul.y);
    \\    if (RN >= 4u && 2u < cnt) Q4_HI6_GU_ST(2u, gl.z, ul.z);
    \\    if (RN >= 4u && 3u < cnt) Q4_HI6_GU_ST(3u, gl.w, ul.w);
    \\    if (RN >= 8u && 4u < cnt) Q4_HI6_GU_ST(4u, gh.x, uh.x);
    \\    if (RN >= 8u && 5u < cnt) Q4_HI6_GU_ST(5u, gh.y, uh.y);
    \\    if (RN >= 8u && 6u < cnt) Q4_HI6_GU_ST(6u, gh.z, uh.z);
    \\    if (RN >= 8u && 7u < cnt) Q4_HI6_GU_ST(7u, gh.w, uh.w);
    \\    #undef Q4_HI6_GU_ST
    \\  }
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void q4_hi6_moe_gu_coal(
    \\    const device uint*    W_gate     [[buffer(0)]],
    \\    const device half*    S_gate     [[buffer(1)]],
    \\    const device uint*    W_up       [[buffer(2)]],
    \\    const device half*    S_up       [[buffer(3)]],
    \\    const device half*    X_rot      [[buffer(4)]],
    \\    const device uint*    slot_order [[buffer(5)]],
    \\    const device MoeTile* tiles      [[buffer(6)]],
    \\    const device uint*    tile_total [[buffer(7)]],
    \\    const device float*   signs_rd   [[buffer(8)]],
    \\    device half*          act_rot    [[buffer(9)]],
    \\    constant GuArgs&      a          [[buffer(10)]],
    \\    uint2                 gid        [[threadgroup_position_in_grid]],
    \\    ushort                sg         [[simdgroup_index_in_threadgroup]],
    \\    ushort                lane       [[thread_index_in_simdgroup]])
    \\{
    \\  const uint tile_id = gid.y;
    \\  if (tile_id >= tile_total[0]) return;
    \\  const MoeTile mt = tiles[tile_id];
    \\  const uint eid = mt.eid;
    \\  const uint cnt = mt.cnt;
    \\  if (cnt == 0u || eid >= a.experts) return;
    \\  const uint tr = gid.x;
    \\  const uint r0 = tr * 128u;
    \\  const uint nb = a.hidden >> 7u;
    \\  const ulong row_stride = ulong((a.hidden >> 2u) * 3u);
    \\  const device uchar* wg_e = ((const device uchar*)W_gate) + ulong(eid) * ulong(a.per_expert_data_gate) + ulong(a.row_off_gate) * row_stride;
    \\  const device uchar* wu_e = ((const device uchar*)W_up)   + ulong(eid) * ulong(a.per_expert_data_up)   + ulong(a.row_off_up)   * row_stride;
    \\  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate) * ulong(nb);
    \\  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up))   + ulong(a.row_off_up)   * ulong(nb);
    \\
    \\  threadgroup uint  tg_slots[8];
    \\  threadgroup ulong tg_xoff[8];
    \\  threadgroup float tg_z[8][128];
    \\  if (sg == 0u && uint(lane) < cnt) {
    \\    const uint sf = slot_order[mt.base + uint(lane)];
    \\    tg_slots[lane] = sf;
    \\    tg_xoff[lane] = ulong(sf / a.topk) * ulong(a.hidden);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  if (cnt == 1u) {
    \\    hi6_moe_gu_coal_rn<1u>(wg_e, sg_base, wu_e, su_base, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 2u) {
    \\    hi6_moe_gu_coal_rn<2u>(wg_e, sg_base, wu_e, su_base, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 4u) {
    \\    hi6_moe_gu_coal_rn<4u>(wg_e, sg_base, wu_e, su_base, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
    \\  } else {
    \\    hi6_moe_gu_coal_rn<8u>(wg_e, sg_base, wu_e, su_base, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
    \\  }
    \\
    \\  if (a.rot_r_down != 0u) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (uint(sg) < cnt) {
    \\      const uint m = uint(sg);
    \\      float4 z = float4(tg_z[m][lane +  0u] * signs_rd[r0 + lane +  0u],
    \\                        tg_z[m][lane + 32u] * signs_rd[r0 + lane + 32u],
    \\                        tg_z[m][lane + 64u] * signs_rd[r0 + lane + 64u],
    \\                        tg_z[m][lane + 96u] * signs_rd[r0 + lane + 96u]);
    \\      fwht128_simd4(z, lane);
    \\      device half* dst = act_rot + ulong(tg_slots[m]) * ulong(a.inter) + r0;
    \\      dst[lane +  0u] = half(z.x);
    \\      dst[lane + 32u] = half(z.y);
    \\      dst[lane + 64u] = half(z.z);
    \\      dst[lane + 96u] = half(z.w);
    \\    }
    \\  }
    \\}
    \\
    \\template <uint RN>
    \\__attribute__((always_inline)) inline void hi6_moe_down_coal_rn(
    \\    const device uchar* wd_e,
    \\    const device half*  sd_base,
    \\    const device half*  act_rot,
    \\    const threadgroup uint*  tg_slots,
    \\    const threadgroup ulong* tg_xoff,
    \\    device bfloat*      down_out,
    \\    constant DownArgs&  a,
    \\    uint                r0,
    \\    uint                cnt,
    \\    ushort              sg,
    \\    ushort              lane)
    \\{
    \\  const uint k_g16 = a.inter >> 4u;
    \\  const uint nb = a.inter >> 7u;
    \\  const ulong lo_bytes = ulong(a.inter >> 1u);
    \\  const ulong row_stride = lo_bytes + ulong(a.inter >> 2u);
    \\  for (uint rs = 0u; rs < 8u; ++rs) {
    \\    const uint out_r = r0 + rs * 4u + uint(sg);
    \\    if (out_r >= a.hidden) break;
    \\    const device uchar* wd_r = wd_e + ulong(out_r) * row_stride;
    \\    const device uint2* wd_lo = (const device uint2*)wd_r;
    \\    const device uint*  wd_hi = (const device uint*)(wd_r + lo_bytes);
    \\    const device half*  sd_r = sd_base + ulong(out_r) * ulong(nb);
    \\    float4 al = float4(0.0f), ah = float4(0.0f);
    \\    for (uint kb = 0u; kb < k_g16; kb += 32u) {
    \\      const uint g16 = kb + uint(lane);
    \\      if (g16 < k_g16) {
    \\        const float scd = float(sd_r[g16 >> 3u]);
    \\        const Hsq4W16 dw = hi6_unpack16_f4(wd_lo[g16], wd_hi[g16]);
    \\        const uint k16 = g16 << 4u;
    \\        al.x += hsq4_dot16(dw, act_rot + tg_xoff[0] + k16) * scd;
    \\        if (RN >= 2u && 1u < cnt) al.y += hsq4_dot16(dw, act_rot + tg_xoff[1] + k16) * scd;
    \\        if (RN >= 4u && 2u < cnt) al.z += hsq4_dot16(dw, act_rot + tg_xoff[2] + k16) * scd;
    \\        if (RN >= 4u && 3u < cnt) al.w += hsq4_dot16(dw, act_rot + tg_xoff[3] + k16) * scd;
    \\        if (RN >= 8u && 4u < cnt) ah.x += hsq4_dot16(dw, act_rot + tg_xoff[4] + k16) * scd;
    \\        if (RN >= 8u && 5u < cnt) ah.y += hsq4_dot16(dw, act_rot + tg_xoff[5] + k16) * scd;
    \\        if (RN >= 8u && 6u < cnt) ah.z += hsq4_dot16(dw, act_rot + tg_xoff[6] + k16) * scd;
    \\        if (RN >= 8u && 7u < cnt) ah.w += hsq4_dot16(dw, act_rot + tg_xoff[7] + k16) * scd;
    \\      }
    \\    }
    \\    #define Q4_HI6_DN_STORE(M, AV) do { \
    \\      const float yv = simd_sum(AV); \
    \\      if (lane == 0u) down_out[ulong(tg_slots[M]) * ulong(a.hidden) + out_r] = bfloat(yv); \
    \\    } while (0)
    \\    Q4_HI6_DN_STORE(0u, al.x);
    \\    if (RN >= 2u && 1u < cnt) Q4_HI6_DN_STORE(1u, al.y);
    \\    if (RN >= 4u && 2u < cnt) Q4_HI6_DN_STORE(2u, al.z);
    \\    if (RN >= 4u && 3u < cnt) Q4_HI6_DN_STORE(3u, al.w);
    \\    if (RN >= 8u && 4u < cnt) Q4_HI6_DN_STORE(4u, ah.x);
    \\    if (RN >= 8u && 5u < cnt) Q4_HI6_DN_STORE(5u, ah.y);
    \\    if (RN >= 8u && 6u < cnt) Q4_HI6_DN_STORE(6u, ah.z);
    \\    if (RN >= 8u && 7u < cnt) Q4_HI6_DN_STORE(7u, ah.w);
    \\    #undef Q4_HI6_DN_STORE
    \\  }
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi6_moe_down_coal(
    \\    const device uint*    W_down     [[buffer(0)]],
    \\    const device half*    S_down     [[buffer(1)]],
    \\    const device half*    act_rot    [[buffer(2)]],
    \\    const device uint*    slot_order [[buffer(3)]],
    \\    const device MoeTile* tiles      [[buffer(4)]],
    \\    const device uint*    tile_total [[buffer(5)]],
    \\    device bfloat*        down_out   [[buffer(6)]],
    \\    constant DownArgs&    a          [[buffer(7)]],
    \\    uint2                 gid        [[threadgroup_position_in_grid]],
    \\    ushort                sg         [[simdgroup_index_in_threadgroup]],
    \\    ushort                lane       [[thread_index_in_simdgroup]])
    \\{
    \\  const uint tile_id = gid.y;
    \\  if (tile_id >= tile_total[0]) return;
    \\  const MoeTile mt = tiles[tile_id];
    \\  const uint eid = mt.eid;
    \\  const uint cnt = mt.cnt;
    \\  if (cnt == 0u || eid >= a.experts) return;
    \\  const uint r0 = gid.x * 32u;
    \\  const device uchar* wd_e = ((const device uchar*)W_down) + ulong(eid) * ulong(a.per_expert_data);
    \\  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
    \\
    \\  threadgroup uint  tg_slots[8];
    \\  threadgroup ulong tg_xoff[8];
    \\  if (sg == 0u && uint(lane) < cnt) {
    \\    const uint sf = slot_order[mt.base + uint(lane)];
    \\    tg_slots[lane] = sf;
    \\    tg_xoff[lane] = ulong(sf) * ulong(a.inter);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  if (cnt == 1u) {
    \\    hi6_moe_down_coal_rn<1u>(wd_e, sd_base, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 2u) {
    \\    hi6_moe_down_coal_rn<2u>(wd_e, sd_base, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
    \\  } else if (cnt <= 4u) {
    \\    hi6_moe_down_coal_rn<4u>(wd_e, sd_base, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
    \\  } else {
    \\    hi6_moe_down_coal_rn<8u>(wd_e, sd_base, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
    \\  }
    \\}
    \\
    \\// Zero-bucket, 0 B TG SRAM, 32-row/TG M=1 coalesced HI6 Gate+Up+SwiGLU (128 TGs for inter=512, topk=8!)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi6_moe_gu_coal_m1(
    \\    const device uint* W_gate  [[buffer(0)]],
    \\    const device half* S_gate  [[buffer(1)]],
    \\    const device uint* W_up    [[buffer(2)]],
    \\    const device half* S_up    [[buffer(3)]],
    \\    const device half* X_rot   [[buffer(4)]],
    \\    const device uint* picks   [[buffer(5)]],
    \\    device half*       act_rot [[buffer(6)]],
    \\    constant GuArgs&   a       [[buffer(7)]],
    \\    uint2              gid     [[threadgroup_position_in_grid]],
    \\    ushort             sg      [[simdgroup_index_in_threadgroup]],
    \\    ushort             lane    [[thread_index_in_simdgroup]])
    \\{
    \\  const uint sf = gid.y;
    \\  const uint eid = picks[sf];
    \\  if (eid >= a.experts) return;
    \\  const uint r0 = gid.x * 32u;
    \\  const uint k_g16 = a.hidden >> 4u;
    \\  const uint nb = a.hidden >> 7u;
    \\  const ulong lo_bytes = ulong(a.hidden >> 1u);
    \\  const ulong row_stride = lo_bytes + ulong(a.hidden >> 2u);
    \\  const ulong xoff = ulong(sf / a.topk) * ulong(a.hidden);
    \\  const device uchar* wg_e = ((const device uchar*)W_gate) + ulong(eid) * ulong(a.per_expert_data_gate) + ulong(a.row_off_gate) * row_stride;
    \\  const device uchar* wu_e = ((const device uchar*)W_up)   + ulong(eid) * ulong(a.per_expert_data_up)   + ulong(a.row_off_up)   * row_stride;
    \\  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate) * ulong(nb);
    \\  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up))   + ulong(a.row_off_up)   * ulong(nb);
    \\  for (uint rs = 0u; rs < 8u; ++rs) {
    \\    const uint out_r = r0 + rs * 4u + uint(sg);
    \\    if (out_r >= a.inter) break;
    \\    const device uchar* wg_r = wg_e + ulong(out_r) * row_stride;
    \\    const device uchar* wu_r = wu_e + ulong(out_r) * row_stride;
    \\    const device uint2* wg_lo = (const device uint2*)wg_r;
    \\    const device uint*  wg_hi = (const device uint*)(wg_r + lo_bytes);
    \\    const device uint2* wu_lo = (const device uint2*)wu_r;
    \\    const device uint*  wu_hi = (const device uint*)(wu_r + lo_bytes);
    \\    const device half*  sg_r = sg_base + ulong(out_r) * ulong(nb);
    \\    const device half*  su_r = su_base + ulong(out_r) * ulong(nb);
    \\    float ag = 0.0f, au = 0.0f;
    \\    for (uint kb = 0u; kb < k_g16; kb += 32u) {
    \\      const uint g16 = kb + uint(lane);
    \\      if (g16 < k_g16) {
    \\        const uint blk = g16 >> 3u;
    \\        const float scg = float(sg_r[blk]);
    \\        const float scu = float(su_r[blk]);
    \\        const Hsq4W16 gw = hi6_unpack16_f4(wg_lo[g16], wg_hi[g16]);
    \\        const Hsq4W16 uw = hi6_unpack16_f4(wu_lo[g16], wu_hi[g16]);
    \\        const device uint4* xp = (const device uint4*)(X_rot + xoff + (g16 << 4u));
    \\        const uint4 u0 = xp[0], u1 = xp[1];
    \\        const float4 x0 = float4(as_type<half4>(u0.xy)), x1 = float4(as_type<half4>(u0.zw));
    \\        const float4 x2 = float4(as_type<half4>(u1.xy)), x3 = float4(as_type<half4>(u1.zw));
    \\        ag += ((dot(gw.f0, x0) + dot(gw.f1, x1)) + (dot(gw.f2, x2) + dot(gw.f3, x3))) * scg;
    \\        au += ((dot(uw.f0, x0) + dot(uw.f1, x1)) + (dot(uw.f2, x2) + dot(uw.f3, x3))) * scu;
    \\      }
    \\    }
    \\    const float gv = simd_sum(ag);
    \\    const float uv = simd_sum(au);
    \\    if (lane == 0u) act_rot[ulong(sf) * ulong(a.inter) + out_r] = half(q4_swiglu(gv, uv));
    \\  }
    \\}
    \\
    \\// Tiny 1-warp in-place D_R * FWHT-128 on HI6 M=1 SwiGLU activations (8 KiB for topk=8, inter=512).
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void q4_hi6_fwht_act(
    \\    device half*        act_rot  [[buffer(0)]],
    \\    const device float* signs_rd [[buffer(1)]],
    \\    constant GuArgs&    a        [[buffer(2)]],
    \\    uint2               gid      [[threadgroup_position_in_grid]],
    \\    ushort              lane     [[thread_index_in_simdgroup]])
    \\{
    \\  const uint sf = gid.y;
    \\  const uint r0 = gid.x * 128u;
    \\  device half* dst = act_rot + ulong(sf) * ulong(a.inter) + r0;
    \\  float4 z = float4(float(dst[lane +  0u]) * signs_rd[r0 + lane +  0u],
    \\                    float(dst[lane + 32u]) * signs_rd[r0 + lane + 32u],
    \\                    float(dst[lane + 64u]) * signs_rd[r0 + lane + 64u],
    \\                    float(dst[lane + 96u]) * signs_rd[r0 + lane + 96u]);
    \\  fwht128_simd4(z, lane);
    \\  dst[lane +  0u] = half(z.x);
    \\  dst[lane + 32u] = half(z.y);
    \\  dst[lane + 64u] = half(z.z);
    \\  dst[lane + 96u] = half(z.w);
    \\}
    \\
    \\// Zero-bucket, 0 B TG SRAM, single-pass inter=512 M=1 coalesced HI6 Down projection
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi6_moe_down_coal_m1(
    \\    const device uint* W_down   [[buffer(0)]],
    \\    const device half* S_down   [[buffer(1)]],
    \\    const device half* act_rot  [[buffer(2)]],
    \\    const device uint* picks    [[buffer(3)]],
    \\    device bfloat*     down_out [[buffer(4)]],
    \\    constant DownArgs& a        [[buffer(5)]],
    \\    uint2              gid      [[threadgroup_position_in_grid]],
    \\    ushort             sg       [[simdgroup_index_in_threadgroup]],
    \\    ushort             lane     [[thread_index_in_simdgroup]])
    \\{
    \\  const uint sf = gid.y;
    \\  const uint eid = picks[sf];
    \\  if (eid >= a.experts) return;
    \\  const uint r0 = gid.x * 32u;
    \\  const uint k_g16 = a.inter >> 4u;
    \\  const uint nb = a.inter >> 7u;
    \\  const ulong lo_bytes = ulong(a.inter >> 1u);
    \\  const ulong row_stride = lo_bytes + ulong(a.inter >> 2u);
    \\  const ulong xoff = ulong(sf) * ulong(a.inter);
    \\  const device uchar* wd_e = ((const device uchar*)W_down) + ulong(eid) * ulong(a.per_expert_data);
    \\  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
    \\  for (uint rs = 0u; rs < 8u; ++rs) {
    \\    const uint out_r = r0 + rs * 4u + uint(sg);
    \\    if (out_r >= a.hidden) break;
    \\    const device uchar* wd_r = wd_e + ulong(out_r) * row_stride;
    \\    const device uint2* wd_lo = (const device uint2*)wd_r;
    \\    const device uint*  wd_hi = (const device uint*)(wd_r + lo_bytes);
    \\    const device half*  sd_r = sd_base + ulong(out_r) * ulong(nb);
    \\    float acc = 0.0f;
    \\    for (uint kb = 0u; kb < k_g16; kb += 32u) {
    \\      const uint g16 = kb + uint(lane);
    \\      if (g16 < k_g16) {
    \\        const float scd = float(sd_r[g16 >> 3u]);
    \\        const Hsq4W16 dw = hi6_unpack16_f4(wd_lo[g16], wd_hi[g16]);
    \\        acc += hsq4_dot16(dw, act_rot + xoff + (g16 << 4u)) * scd;
    \\      }
    \\    }
    \\    const float yv = simd_sum(acc);
    \\    if (lane == 0u) down_out[ulong(sf) * ulong(a.hidden) + out_r] = bfloat(yv);
    \\  }
    \\}
;

const nax_moe_source =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\
    \\#define Q4_NAX_UNROLL _Pragma("clang loop unroll(full)")
    \\
    \\struct FwhtArgs { uint rows; uint hidden; uint use_rot; uint pad0; };
    \\struct MoeTile { uint eid; uint base; uint cnt; uint pad; };
    \\struct GuArgs {
    \\  uint rows, hidden, inter, experts, topk;
    \\  uint rate_q4_gate, rate_q4_up, state_bits;
    \\  ulong per_expert_data_gate, per_expert_data_up;
    \\  uint per_expert_scale_gate, per_expert_scale_up;
    \\  uint tier_gate, tier_up, cb_gate, cb_up;
    \\  uint rot_l_gate, rot_l_up, rot_r_down, state_bits_up;
    \\  uint scale_mode_gate, scale_mode_up;
    \\  ulong sub_off_gate, sub_off_up;
    \\  uint per_exp_super_gate, per_exp_super_up;
    \\  uint per_exp_sub_gate, per_exp_sub_up;
    \\  uint row_off_gate, row_off_up;
    \\};
    \\struct DownArgs {
    \\  uint rows, hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits, tier;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, cb;
    \\  uint rot_l, scale_mode;
    \\  ulong sub_off;
    \\  uint per_exp_super, per_exp_sub;
    \\};
    \\
    \\constant int8_t NAX_CPT_LUT_I8[64] = {
    \\  -120, -105, -95, -88, -82, -77, -72, -68,
    \\   -64,  -60, -57, -54, -51, -48, -45, -42,
    \\   -39,  -36, -34, -31, -29, -26, -24, -21,
    \\   -19,  -16, -13, -11,  -8,  -6,  -3,   0,
    \\     3,    6,   8,  11,  13,  16,  19,  21,
    \\    24,   26,  29,  31,  34,  36,  39,  42,
    \\    45,   48,  51,  54,  57,  60,  64,  68,
    \\    72,   77,  82,  88,  95, 105, 120,   0
    \\};
    \\
    \\constant int8_t NAX_HSQ4_G16_TAB[256] = {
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
    \\inline int8_t nax_pop25_i8(ushort state16) {
    \\  uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
    \\  return int8_t(int(popcount(m)) - 12);
    \\}
    \\inline int8_t nax_cpt_i8(ushort state16) {
    \\  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
    \\  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
    \\  return NAX_CPT_LUT_I8[u1 + u2];
    \\}
    \\inline void nax_fwht128_simd4(thread float4& v, ushort lane) {
    \\  Q4_NAX_UNROLL
    \\  for (ushort d = 1; d <= 16; d <<= 1) {
    \\    float4 o = simd_shuffle_xor(v, d);
    \\    v = ((lane & d) == 0u) ? (v + o) : (o - v);
    \\  }
    \\  float a0 = v.x + v.y, b0 = v.x - v.y;
    \\  float a1 = v.z + v.w, b1 = v.z - v.w;
    \\  v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
    \\}
    \\inline float nax_q4_swiglu(float g, float u) {
    \\  const float gate = float(bfloat(g));
    \\  const float up = float(bfloat(u));
    \\  const float silu = gate * (1.0f / (1.0f + metal::exp(-gate)));
    \\  return float(bfloat(silu * up));
    \\}
    \\
    \\// Unpack 128 int8 weights for one output row (lane of 32-row stripe) into tg_row[0..127]
    \\template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB>
    \\inline void nax_unpack_trellis_fast(const device uint* sg_ptr, threadgroup int8_t* dst, ushort lane) {
    \\  uint w[NW];
    \\  uint off = 0u;
    \\  Q4_NAX_UNROLL
    \\  for (uint s = 0u; s < NW / 4u; ++s) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    \\    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    \\    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    \\    off += 128u;
    \\  }
    \\  if ((NW & 2u) != 0u) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    \\    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    \\    off += 64u;
    \\  }
    \\  if ((NW & 1u) != 0u) w[NW - 1u] = sg_ptr[off + uint(lane)];
    \\  constexpr uint TOTAL_BITS = NW * 32u;
    \\  constexpr uint STEP4 = P0 + P1 + P2 + P3;
    \\  constexpr uint S_MASK = (1u << S_BITS) - 1u;
    \\  constexpr uint SHIFT_UP = 16u - S_BITS;
    \\  threadgroup char4* dst4 = (threadgroup char4*)dst;
    \\  Q4_NAX_UNROLL
    \\  for (uint g = 0u; g < 32u; ++g) {
    \\    constexpr uint P[4] = { P0, P1, P2, P3 };
    \\    uint base_eb = g * STEP4;
    \\    int8_t q4[4];
    \\    Q4_NAX_UNROLL
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      base_eb += P[j];
    \\      const uint bp = TOTAL_BITS - base_eb;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + S_BITS > 32u) {
    \\        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
    \\        val |= w[wi1] << (32u - bo);
    \\      }
    \\      ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
    \\      q4[j] = (CB == 1u) ? nax_cpt_i8(st16) : nax_pop25_i8(st16);
    \\    }
    \\    dst4[g] = char4(q4[0], q4[1], q4[2], q4[3]);
    \\  }
    \\}
    \\
    \\inline void nax_unpack_trellis(const device uint* sg_ptr, threadgroup int8_t* dst, uint nw, uint s_bits, uint cb, ushort lane) {
    \\  if (cb == 1u) {
    \\    if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: nax_unpack_trellis_fast< 8u, 2u, 2u, 2u, 2u, 12u, 1u>(sg_ptr, dst, lane); return;
    \\        case  9u: nax_unpack_trellis_fast< 9u, 2u, 2u, 2u, 3u, 12u, 1u>(sg_ptr, dst, lane); return;
    \\        case 10u: nax_unpack_trellis_fast<10u, 2u, 3u, 2u, 3u, 12u, 1u>(sg_ptr, dst, lane); return;
    \\        case 11u: nax_unpack_trellis_fast<11u, 2u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, dst, lane); return;
    \\        case 12u: nax_unpack_trellis_fast<12u, 3u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, dst, lane); return;
    \\        case 13u: nax_unpack_trellis_fast<13u, 3u, 3u, 3u, 4u, 12u, 1u>(sg_ptr, dst, lane); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: nax_unpack_trellis_fast< 8u, 2u, 2u, 2u, 2u, 16u, 1u>(sg_ptr, dst, lane); return;
    \\        case  9u: nax_unpack_trellis_fast< 9u, 2u, 2u, 2u, 3u, 16u, 1u>(sg_ptr, dst, lane); return;
    \\        case 10u: nax_unpack_trellis_fast<10u, 2u, 3u, 2u, 3u, 16u, 1u>(sg_ptr, dst, lane); return;
    \\        case 11u: nax_unpack_trellis_fast<11u, 2u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, dst, lane); return;
    \\        case 12u: nax_unpack_trellis_fast<12u, 3u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, dst, lane); return;
    \\        case 13u: nax_unpack_trellis_fast<13u, 3u, 3u, 3u, 4u, 16u, 1u>(sg_ptr, dst, lane); return;
    \\        default: break;
    \\      }
    \\    }
    \\  } else {
    \\    if (s_bits == 12u) {
    \\      switch (nw) {
    \\        case  8u: nax_unpack_trellis_fast< 8u, 2u, 2u, 2u, 2u, 12u, 8u>(sg_ptr, dst, lane); return;
    \\        case  9u: nax_unpack_trellis_fast< 9u, 2u, 2u, 2u, 3u, 12u, 8u>(sg_ptr, dst, lane); return;
    \\        case 10u: nax_unpack_trellis_fast<10u, 2u, 3u, 2u, 3u, 12u, 8u>(sg_ptr, dst, lane); return;
    \\        case 11u: nax_unpack_trellis_fast<11u, 2u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, dst, lane); return;
    \\        case 12u: nax_unpack_trellis_fast<12u, 3u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, dst, lane); return;
    \\        case 13u: nax_unpack_trellis_fast<13u, 3u, 3u, 3u, 4u, 12u, 8u>(sg_ptr, dst, lane); return;
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: nax_unpack_trellis_fast< 8u, 2u, 2u, 2u, 2u, 16u, 8u>(sg_ptr, dst, lane); return;
    \\        case  9u: nax_unpack_trellis_fast< 9u, 2u, 2u, 2u, 3u, 16u, 8u>(sg_ptr, dst, lane); return;
    \\        case 10u: nax_unpack_trellis_fast<10u, 2u, 3u, 2u, 3u, 16u, 8u>(sg_ptr, dst, lane); return;
    \\        case 11u: nax_unpack_trellis_fast<11u, 2u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, dst, lane); return;
    \\        case 12u: nax_unpack_trellis_fast<12u, 3u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, dst, lane); return;
    \\        case 13u: nax_unpack_trellis_fast<13u, 3u, 3u, 3u, 4u, 16u, 8u>(sg_ptr, dst, lane); return;
    \\        default: break;
    \\      }
    \\    }
    \\  }
    \\  uint w[16];
    \\  uint w_off = 0u, in_off = 0u;
    \\  while (w_off + 4u <= nw) {
    \\    uint4 v = *(const device uint4*)(sg_ptr + in_off + uint(lane) * 4u);
    \\    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y; w[w_off + 2u] = v.z; w[w_off + 3u] = v.w;
    \\    w_off += 4u; in_off += 128u;
    \\  }
    \\  if (w_off + 2u <= nw) {
    \\    uint2 v = *(const device uint2*)(sg_ptr + in_off + uint(lane) * 2u);
    \\    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    \\    w_off += 2u; in_off += 64u;
    \\  }
    \\  if (w_off + 1u <= nw) w[w_off] = sg_ptr[in_off + uint(lane)];
    \\  uchar pat[4];
    \\  switch (nw) {
    \\    case  6u: pat[0]=1; pat[1]=2; pat[2]=1; pat[3]=2; break;
    \\    case  7u: pat[0]=1; pat[1]=2; pat[2]=2; pat[3]=2; break;
    \\    case 13u: pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=4; break;
    \\    case 14u: pat[0]=3; pat[1]=4; pat[2]=3; pat[3]=4; break;
    \\    case 16u: pat[0]=4; pat[1]=4; pat[2]=4; pat[3]=4; break;
    \\    default:  pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=3; break;
    \\  }
    \\  const uint total_bits = nw * 32u;
    \\  const uint s_mask = (1u << s_bits) - 1u;
    \\  const uint shift_up = 16u - s_bits;
    \\  uint end_bit = 0u;
    \\  threadgroup char4* dst4 = (threadgroup char4*)dst;
    \\  for (uint g = 0u; g < 32u; ++g) {
    \\    int8_t q4[4];
    \\    Q4_NAX_UNROLL
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\      end_bit += uint(pat[j]);
    \\      const uint bp = total_bits - end_bit;
    \\      const uint wi = bp >> 5u;
    \\      const uint bo = bp & 31u;
    \\      uint val = w[wi] >> bo;
    \\      if (bo + s_bits > 32u) val |= w[(wi + 1u < nw) ? (wi + 1u) : 0u] << (32u - bo);
    \\      ushort st16 = ushort((val & s_mask) << shift_up);
    \\      q4[j] = (cb == 1u) ? nax_cpt_i8(st16) : nax_pop25_i8(st16);
    \\    }
    \\    dst4[g] = char4(q4[0], q4[1], q4[2], q4[3]);
    \\  }
    \\}
    \\
    \\inline void nax_unpack_hsq4_coop(
    \\    const device uchar* W_e,
    \\    const device uchar* S_u4,
    \\    uint r0,
    \\    uint k_dim,
    \\    uint tc,
    \\    uint scale_mode,
    \\    threadgroup int8_t* tg_w,
    \\    ushort sg,
    \\    ushort lane)
    \\{
    \\  const uint sub_r = uint(lane) >> 3u;
    \\  const uint g = uint(lane) & 7u;
    \\  const ulong row_bytes = ulong(k_dim >> 1u);
    \\  const ulong sub_bytes = ulong(k_dim >> 5u);
    \\  const ulong tc_c_off = ulong(tc) * 64ul;
    \\  const ulong tc_s_off = ulong(tc) * 4ul;
    \\  const uint sg_r0 = uint(sg) * 32u;
    \\  threadgroup char4* tg_w4 = (threadgroup char4*)tg_w;
    \\  if (scale_mode == 14u) {
    \\    Q4_NAX_UNROLL
    \\    for (uint rb = 0u; rb < 32u; rb += 4u) {
    \\      const uint r_tg = sg_r0 + rb + sub_r;
    \\      const uint out_r = r0 + r_tg;
    \\      const device uint2* cp64 = (const device uint2*)(W_e + ulong(out_r) * row_bytes + tc_c_off);
    \\      const uint2 w01 = cp64[g];
    \\      const uchar sp = S_u4[ulong(out_r) * sub_bytes + tc_s_off + (g >> 1u)];
    \\      const uint sh0 = (g & 1u) * 4u;
    \\      const int mg0 = 2 * (4 - int((sp >> sh0) & 3u));
    \\      const int mg1 = 2 * (4 - int((sp >> (sh0 + 2u)) & 3u));
    \\      const uint w0 = w01.x, w1 = w01.y;
    \\      const uint d_off = r_tg * 32u + g * 4u;
    \\      tg_w4[d_off + 0u] = char4(
    \\          int8_t((2 * int((w0 >>  0u) & 0x0Fu) - 15) * mg0), int8_t((2 * int((w0 >>  4u) & 0x0Fu) - 15) * mg0),
    \\          int8_t((2 * int((w0 >>  8u) & 0x0Fu) - 15) * mg0), int8_t((2 * int((w0 >> 12u) & 0x0Fu) - 15) * mg0));
    \\      tg_w4[d_off + 1u] = char4(
    \\          int8_t((2 * int((w0 >> 16u) & 0x0Fu) - 15) * mg0), int8_t((2 * int((w0 >> 20u) & 0x0Fu) - 15) * mg0),
    \\          int8_t((2 * int((w0 >> 24u) & 0x0Fu) - 15) * mg0), int8_t((2 * int((w0 >> 28u) & 0x0Fu) - 15) * mg0));
    \\      tg_w4[d_off + 2u] = char4(
    \\          int8_t((2 * int((w1 >>  0u) & 0x0Fu) - 15) * mg1), int8_t((2 * int((w1 >>  4u) & 0x0Fu) - 15) * mg1),
    \\          int8_t((2 * int((w1 >>  8u) & 0x0Fu) - 15) * mg1), int8_t((2 * int((w1 >> 12u) & 0x0Fu) - 15) * mg1));
    \\      tg_w4[d_off + 3u] = char4(
    \\          int8_t((2 * int((w1 >> 16u) & 0x0Fu) - 15) * mg1), int8_t((2 * int((w1 >> 20u) & 0x0Fu) - 15) * mg1),
    \\          int8_t((2 * int((w1 >> 24u) & 0x0Fu) - 15) * mg1), int8_t((2 * int((w1 >> 28u) & 0x0Fu) - 15) * mg1));
    \\    }
    \\  } else {
    \\    Q4_NAX_UNROLL
    \\    for (uint rb = 0u; rb < 32u; rb += 4u) {
    \\      const uint r_tg = sg_r0 + rb + sub_r;
    \\      const uint out_r = r0 + r_tg;
    \\      const device uint2* cp64 = (const device uint2*)(W_e + ulong(out_r) * row_bytes + tc_c_off);
    \\      const uint2 w01 = cp64[g];
    \\      const uchar sb = S_u4[ulong(out_r) * sub_bytes + tc_s_off + (g >> 1u)];
    \\      const uint m_off = uint(((g & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
    \\      const constant int8_t* rl = NAX_HSQ4_G16_TAB + m_off;
    \\      const uint w0 = w01.x, w1 = w01.y;
    \\      const uint d_off = r_tg * 32u + g * 4u;
    \\      tg_w4[d_off + 0u] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
    \\      tg_w4[d_off + 1u] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
    \\      tg_w4[d_off + 2u] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
    \\      tg_w4[d_off + 3u] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
    \\    }
    \\  }
    \\}
    \\
    \\inline void nax_unpack_prq(const device ushort* seeds16, threadgroup int8_t* dst) {
    \\  threadgroup char4* dst4 = (threadgroup char4*)dst;
    \\  Q4_NAX_UNROLL
    \\  for (uint g = 0u; g < 16u; ++g) {
    \\    const ushort seed = seeds16[g];
    \\    const uint base = uint(seed & 0x7FFFu);
    \\    const int sign = ((seed & 0x8000u) != 0u) ? -1 : 1;
    \\    uint h0 = base * 0x9E3779B1u + 0x85EBCA77u; h0 ^= h0 >> 16u; h0 *= 0x7FEB352Du; h0 ^= h0 >> 15u;
    \\    uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu; h1 ^= h1 >> 15u; h1 *= 0x165667B1u; h1 ^= h1 >> 16u;
    \\    dst4[g * 2u + 0u] = char4(int8_t(sign * int(NAX_CPT_LUT_I8[(h0 >>  0u) & 63u])), int8_t(sign * int(NAX_CPT_LUT_I8[(h0 >>  6u) & 63u])),
    \\                              int8_t(sign * int(NAX_CPT_LUT_I8[(h0 >> 12u) & 63u])), int8_t(sign * int(NAX_CPT_LUT_I8[(h0 >> 18u) & 63u])));
    \\    dst4[g * 2u + 1u] = char4(int8_t(sign * int(NAX_CPT_LUT_I8[(h1 >>  0u) & 63u])), int8_t(sign * int(NAX_CPT_LUT_I8[(h1 >>  6u) & 63u])),
    \\                              int8_t(sign * int(NAX_CPT_LUT_I8[(h1 >> 12u) & 63u])), int8_t(sign * int(NAX_CPT_LUT_I8[(h1 >> 18u) & 63u])));
    \\  }
    \\}
    \\
    \\// Single-pass D_R * FWHT-128 (or bypass) -> int8_t X_i8[rows, hidden] + float X_sc_blk[rows, hidden/128]
    \\// Grid: (hidden/128, rows, 1), TG: (32, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void q4_sioq_fwht_quant_a8(
    \\    const device bfloat* X       [[buffer(0)]],
    \\    const device float*  signsR  [[buffer(1)]],
    \\    device int8_t*       X_i8    [[buffer(2)]],
    \\    device float*        X_sc    [[buffer(3)]],
    \\    constant FwhtArgs&   a       [[buffer(4)]],
    \\    uint2 gid                    [[threadgroup_position_in_grid]],
    \\    ushort lane                  [[thread_index_in_simdgroup]])
    \\{
    \\  const uint blk = gid.x, row = gid.y;
    \\  const uint c0 = blk * 128u;
    \\  const device bfloat* src = X + ulong(row) * ulong(a.hidden) + c0;
    \\  float4 v;
    \\  if (a.use_rot != 0u) {
    \\    const device float* sr = signsR + c0;
    \\    v = float4(float(src[lane + 0u]) * sr[lane + 0u], float(src[lane + 32u]) * sr[lane + 32u],
    \\               float(src[lane + 64u]) * sr[lane + 64u], float(src[lane + 96u]) * sr[lane + 96u]);
    \\    nax_fwht128_simd4(v, lane);
    \\  } else {
    \\    v = float4(float(src[lane + 0u]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
    \\  }
    \\  const float lmax = metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)), metal::max(metal::fabs(v.z), metal::fabs(v.w)));
    \\  const float amax = simd_max(lmax);
    \\  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\  const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\  if (lane == 0u) X_sc[ulong(row) * ulong(a.hidden >> 7u) + blk] = sc;
    \\  device int8_t* dst = X_i8 + ulong(row) * ulong(a.hidden) + c0;
    \\  dst[lane +  0u] = int8_t(metal::clamp(metal::rint(v.x * inv), -127.0f, 127.0f));
    \\  dst[lane + 32u] = int8_t(metal::clamp(metal::rint(v.y * inv), -127.0f, 127.0f));
    \\  dst[lane + 64u] = int8_t(metal::clamp(metal::rint(v.z * inv), -127.0f, 127.0f));
    \\  dst[lane + 96u] = int8_t(metal::clamp(metal::rint(v.w * inv), -127.0f, 127.0f));
    \\}
    \\
    \\// Metal 4.1 Direct-NAX Grouped Gate+Up+SwiGLU+A8Quant (M_tile=16, N_tile=128, 4 SGs x matmul2d(16,32,128))
    \\inline void nax_unpack_hi6(
    \\    const device uchar* row_p,
    \\    uint k_dim,
    \\    uint tc,
    \\    threadgroup int8_t* dst)
    \\{
    \\  const size_t lo_bytes = size_t(k_dim >> 1u);
    \\  threadgroup uint* dst32 = (threadgroup uint*)dst;
    \\  Q4_NAX_UNROLL
    \\  for (uint q = 0u; q < 4u; ++q) {
    \\    const uint kk = (tc << 7u) + q * 32u;
    \\    const uint4 lo_v = *(const device uint4*)(row_p + (kk >> 1u));
    \\    const uint2 hi_v = *(const device uint2*)(row_p + lo_bytes + (kk >> 2u));
    \\    const uint lo_a[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
    \\    const uint hi_a[2] = { hi_v.x, hi_v.y };
    \\    Q4_NAX_UNROLL
    \\    for (uint g = 0u; g < 4u; ++g) {
    \\      const uint lv = lo_a[g];
    \\      const uint hv = (hi_a[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
    \\      const uint b0 = lv & 0xFFu, b1 = (lv >> 8u) & 0xFFu, b2 = (lv >> 16u) & 0xFFu, b3 = lv >> 24u;
    \\      const uint h0 = hv & 0xFFu, h1 = hv >> 8u;
    \\      const uint p0 = (b0 & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
    \\                    | (((b0 >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
    \\                    | (((b1 & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
    \\                    | (((b1 >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
    \\      const uint p1 = (b2 & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
    \\                    | (((b2 >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
    \\                    | (((b3 & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
    \\                    | (((b3 >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
    \\      dst32[q * 8u + g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    \\      dst32[q * 8u + g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    \\    }
    \\  }
    \\}
    \\
    \\// Supports POP25, CPT-I8, HSQ4-Unif-G8, HSQ4-Gauss-G16, PRQ-I8, HI6. Grid: (inter/128, max_tiles, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sioq_moe_gu_nax16(
    \\    const device uint*    W_gate     [[buffer(0)]],
    \\    const device half*    S_gate     [[buffer(1)]],
    \\    const device uint*    W_up       [[buffer(2)]],
    \\    const device half*    S_up       [[buffer(3)]],
    \\    const device int8_t*  X_i8       [[buffer(4)]],
    \\    const device float*   X_sc       [[buffer(5)]],
    \\    const device uint*    slot_order [[buffer(6)]],
    \\    const device MoeTile* tiles      [[buffer(7)]],
    \\    const device uint*    tile_total [[buffer(8)]],
    \\    const device float*   signs_lg   [[buffer(9)]],
    \\    const device float*   signs_lu   [[buffer(10)]],
    \\    const device float*   signs_rd   [[buffer(11)]],
    \\    device int8_t*        act_i8     [[buffer(12)]],
    \\    device float*         act_sc     [[buffer(13)]],
    \\    constant GuArgs&      a          [[buffer(14)]],
    \\    uint2                 gid        [[threadgroup_position_in_grid]],
    \\    ushort                sg         [[simdgroup_index_in_threadgroup]],
    \\    ushort                lane       [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= tile_total[0]) return;
    \\  const MoeTile tile = tiles[gid.y];
    \\  const uint eid = tile.eid;
    \\  const uint cnt = tile.cnt;
    \\  const uint tr  = gid.x;
    \\  const uint tc_cnt = a.hidden >> 7u;
    \\  const uint nwg = a.rate_q4_gate;
    \\  const uint nwu = a.rate_q4_up;
    \\  const ulong sg_words_g = ulong(nwg) * 32ul;
    \\  const ulong sg_words_u = ulong(nwu) * 32ul;
    \\  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
    \\      + ((a.tier_gate == 18u) ? (ulong(a.row_off_gate) * ulong(a.hidden >> 3u))
    \\         : (a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
    \\  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
    \\      + ((a.tier_up == 18u) ? (ulong(a.row_off_up) * ulong(a.hidden >> 3u))
    \\         : (a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
    \\  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate))
    \\      + ((a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong(tc_cnt)) : ulong(a.row_off_gate));
    \\  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up))
    \\      + ((a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong(tc_cnt)) : ulong(a.row_off_up));
    \\  const device half* sg_e = sg_base + ulong(tr) * ulong(tc_cnt);
    \\  const device half* su_e = su_base + ulong(tr) * ulong(tc_cnt);
    \\  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
    \\      + ulong(a.row_off_gate) * ulong((a.tier_gate == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
    \\  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
    \\      + ulong(a.row_off_up) * ulong((a.tier_up == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
    \\  const uint sub_rb = (tc_cnt + 1u) >> 1u;
    \\
    \\  const uint r_loc = uint(sg) * 32u + uint(lane);
    \\  const uint out_r = tr * 128u + r_loc;
    \\  const uint sg_row = tr * 4u + uint(sg);
    \\  const ulong prq_row_seeds = ulong(a.hidden >> 3u);
    \\
    \\  threadgroup int8_t tg_a[16 * 128];
    \\  threadgroup float  tg_as[16];
    \\  threadgroup int8_t tg_w[128 * 128];
    \\  threadgroup float  tg_g[4][128];
    \\  threadgroup float  tg_u[4][128];
    \\  threadgroup uint   tg_slots[16];
    \\  threadgroup uint   tg_rows[16];
    \\  if (r_loc < 16u) {
    \\    const uint s = (r_loc < cnt) ? slot_order[tile.base + r_loc] : slot_order[tile.base];
    \\    tg_slots[r_loc] = s;
    \\    tg_rows[r_loc]  = s / a.topk;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<shape_mul, execution_simdgroup> op_mul;
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 16));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 128));
    \\  auto a_sl = a_ten.template slice<128, 16>(0, 0);
    \\  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(uint(sg) * 32u));
    \\  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
    \\      metal::remove_addrspace_t<decltype(a_sl)>, metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
    \\  const uint cap = blk_acc.get_capacity();
    \\  float f_acc_g[16], f_acc_u[16];
    \\  ushort cc_loc[16], rr_loc[16];
    \\  Q4_NAX_UNROLL
    \\  for (uint e = 0u; e < 16u; ++e) {
    \\    f_acc_g[e] = 0.0f; f_acc_u[e] = 0.0f;
    \\    if (e < cap) {
    \\      const auto idx = blk_acc.get_multidimensional_index(e);
    \\      cc_loc[e] = ushort(idx[0]);
    \\      rr_loc[e] = ushort(idx[1]);
    \\    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
    \\  }
    \\
    \\  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\    // Load 16x128 int8 activations (4 rows per SG, 32 char4 per row)
    \\    if (r_loc < 16u) tg_as[r_loc] = (r_loc < cnt) ? X_sc[ulong(tg_rows[r_loc]) * ulong(tc_cnt) + tc] : 0.0f;
    \\    for (uint m = uint(sg); m < 16u; m += 4u) {
    \\      threadgroup char4* dst4 = (threadgroup char4*)(tg_a + m * 128u);
    \\      if (m < cnt) {
    \\        const device char4* src4 = (const device char4*)(X_i8 + ulong(tg_rows[m]) * ulong(a.hidden) + tc * 128u);
    \\        dst4[lane] = src4[lane];
    \\      } else {
    \\        dst4[lane] = char4(0);
    \\      }
    \\    }
    \\    // Unpack Gate weights into tg_w[r_loc][0..127]
    \\    float scg_lane = 1.0f;
    \\    if (a.tier_gate == 7u) {
    \\      nax_unpack_prq(((const device ushort*)wg_e) + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_w + r_loc * 128u);
    \\    } else if (a.tier_gate == 18u) {
    \\      nax_unpack_hsq4_coop((const device uchar*)wg_e, sg_u4, tr * 128u, a.hidden, tc, a.scale_mode_gate, tg_w, sg, lane);
    \\    } else if (a.tier_gate == 23u) {
    \\      const device uchar* wg_r = ((const device uchar*)wg_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
    \\      nax_unpack_hi6(wg_r, a.hidden, tc, tg_w + r_loc * 128u);
    \\      scg_lane = float(sg_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]);
    \\    } else {
    \\      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\      nax_unpack_trellis(wg_e + sg_idx * sg_words_g, tg_w + r_loc * 128u, nwg, a.state_bits, a.cb_gate, lane);
    \\      if (a.scale_mode_gate == 17u) {
    \\        const uchar pb = sg_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\        const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\        scg_lane = float(sg_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\      } else {
    \\        scg_lane = float(sg_e[tc]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    op_mul.run(a_sl, b_sl, blk_acc);
    \\    if (a.tier_gate == 18u || a.tier_gate == 7u) {
    \\      Q4_NAX_UNROLL
    \\      for (uint e = 0u; e < 16u; ++e) {
    \\        if (e < cap) f_acc_g[e] = fma(float(blk_acc[e]), tg_as[rr_loc[e]], f_acc_g[e]);
    \\      }
    \\    } else {
    \\      Q4_NAX_UNROLL
    \\      for (uint e = 0u; e < 16u; ++e) {
    \\        if (e < cap) f_acc_g[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], simd_shuffle(scg_lane, cc_loc[e]), f_acc_g[e]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    // Unpack Up weights into tg_w[r_loc][0..127]
    \\    float scu_lane = 1.0f;
    \\    if (a.tier_up == 7u) {
    \\      nax_unpack_prq(((const device ushort*)wu_e) + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_w + r_loc * 128u);
    \\    } else if (a.tier_up == 18u) {
    \\      nax_unpack_hsq4_coop((const device uchar*)wu_e, su_u4, tr * 128u, a.hidden, tc, a.scale_mode_up, tg_w, sg, lane);
    \\    } else if (a.tier_up == 23u) {
    \\      const device uchar* wu_r = ((const device uchar*)wu_e) + ulong(out_r) * ulong((a.hidden >> 2u) * 3u);
    \\      nax_unpack_hi6(wu_r, a.hidden, tc, tg_w + r_loc * 128u);
    \\      scu_lane = float(su_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]);
    \\    } else {
    \\      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\      nax_unpack_trellis(wu_e + sg_idx * sg_words_u, tg_w + r_loc * 128u, nwu, a.state_bits_up, a.cb_up, lane);
    \\      if (a.scale_mode_up == 17u) {
    \\        const uchar pb = su_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\        const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\        scu_lane = float(su_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\      } else {
    \\        scu_lane = float(su_e[tc]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    op_mul.run(a_sl, b_sl, blk_acc);
    \\    if (a.tier_up == 18u || a.tier_up == 7u) {
    \\      Q4_NAX_UNROLL
    \\      for (uint e = 0u; e < 16u; ++e) {
    \\        if (e < cap) f_acc_u[e] = fma(float(blk_acc[e]), tg_as[rr_loc[e]], f_acc_u[e]);
    \\      }
    \\    } else {
    \\      Q4_NAX_UNROLL
    \\      for (uint e = 0u; e < 16u; ++e) {
    \\        if (e < cap) f_acc_u[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], simd_shuffle(scu_lane, cc_loc[e]), f_acc_u[e]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  // 4-SG parallel epilogue: 4 tokens per pass -> inv-FWHT + SwiGLU + fwd-FWHT + per-128-blk A8 quant
    \\  const uint r0 = tr * 128u;
    \\  const uint inter_blks = a.inter >> 7u;
    \\  for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
    \\    Q4_NAX_UNROLL
    \\    for (uint e = 0u; e < 16u; ++e) {
    \\      if (e < cap) {
    \\        const uint rr = uint(rr_loc[e]);
    \\        if (rr >= m0 && rr < m0 + 4u) {
    \\          const uint col = uint(sg) * 32u + uint(cc_loc[e]);
    \\          tg_g[rr - m0][col] = f_acc_g[e];
    \\          tg_u[rr - m0][col] = f_acc_u[e];
    \\        }
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint m = m0 + uint(sg);
    \\    if (m < cnt) {
    \\      float4 gv = float4(tg_g[sg][lane], tg_g[sg][lane + 32u], tg_g[sg][lane + 64u], tg_g[sg][lane + 96u]);
    \\      float4 uv = float4(tg_u[sg][lane], tg_u[sg][lane + 32u], tg_u[sg][lane + 64u], tg_u[sg][lane + 96u]);
    \\      if (a.tier_gate == 7u || a.tier_gate == 18u) {
    \\        const device half* srg = sg_base + ulong(r0);
    \\        gv.x *= float(srg[lane]); gv.y *= float(srg[lane + 32u]); gv.z *= float(srg[lane + 64u]); gv.w *= float(srg[lane + 96u]);
    \\      }
    \\      if (a.tier_up == 7u || a.tier_up == 18u) {
    \\        const device half* sru = su_base + ulong(r0);
    \\        uv.x *= float(sru[lane]); uv.y *= float(sru[lane + 32u]); uv.z *= float(sru[lane + 64u]); uv.w *= float(sru[lane + 96u]);
    \\      }
    \\      if (a.rot_l_gate != 0u) {
    \\        nax_fwht128_simd4(gv, lane);
    \\        gv.x *= signs_lg[r0 + lane]; gv.y *= signs_lg[r0 + lane + 32u]; gv.z *= signs_lg[r0 + lane + 64u]; gv.w *= signs_lg[r0 + lane + 96u];
    \\      }
    \\      if (a.rot_l_up != 0u) {
    \\        nax_fwht128_simd4(uv, lane);
    \\        uv.x *= signs_lu[r0 + lane]; uv.y *= signs_lu[r0 + lane + 32u]; uv.z *= signs_lu[r0 + lane + 64u]; uv.w *= signs_lu[r0 + lane + 96u];
    \\      }
    \\      float4 z = float4(nax_q4_swiglu(gv.x, uv.x), nax_q4_swiglu(gv.y, uv.y), nax_q4_swiglu(gv.z, uv.z), nax_q4_swiglu(gv.w, uv.w));
    \\      if (a.rot_r_down != 0u) {
    \\        z.x *= signs_rd[r0 + lane]; z.y *= signs_rd[r0 + lane + 32u]; z.z *= signs_rd[r0 + lane + 64u]; z.w *= signs_rd[r0 + lane + 96u];
    \\        nax_fwht128_simd4(z, lane);
    \\      }
    \\      const float lmax = metal::max(metal::max(metal::fabs(z.x), metal::fabs(z.y)), metal::max(metal::fabs(z.z), metal::fabs(z.w)));
    \\      const float amax = simd_max(lmax);
    \\      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    \\      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    \\      const uint slot = tg_slots[m];
    \\      if (lane == 0u) act_sc[ulong(slot) * ulong(inter_blks) + tr] = sc;
    \\      device int8_t* dst = act_i8 + ulong(slot) * ulong(a.inter) + r0;
    \\      dst[lane +  0u] = int8_t(metal::clamp(metal::rint(z.x * inv), -127.0f, 127.0f));
    \\      dst[lane + 32u] = int8_t(metal::clamp(metal::rint(z.y * inv), -127.0f, 127.0f));
    \\      dst[lane + 64u] = int8_t(metal::clamp(metal::rint(z.z * inv), -127.0f, 127.0f));
    \\      dst[lane + 96u] = int8_t(metal::clamp(metal::rint(z.w * inv), -127.0f, 127.0f));
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\// Metal 4.1 Direct-NAX Grouped Down Projection (M_tile=16, N_tile=128, 4 SGs x matmul2d(16,32,128))
    \\// Grid: (hidden/128, max_tiles, 1), TG: (128, 1, 1)
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sioq_moe_down_nax16(
    \\    const device uint*    W_down     [[buffer(0)]],
    \\    const device half*    S_down     [[buffer(1)]],
    \\    const device int8_t*  act_i8     [[buffer(2)]],
    \\    const device float*   act_sc     [[buffer(3)]],
    \\    const device uint*    slot_order [[buffer(4)]],
    \\    const device MoeTile* tiles      [[buffer(5)]],
    \\    const device uint*    tile_total [[buffer(6)]],
    \\    const device float*   signs_ld   [[buffer(7)]],
    \\    device bfloat*        down_out   [[buffer(8)]],
    \\    constant DownArgs&    a          [[buffer(9)]],
    \\    uint2                 gid        [[threadgroup_position_in_grid]],
    \\    ushort                sg         [[simdgroup_index_in_threadgroup]],
    \\    ushort                lane       [[thread_index_in_simdgroup]])
    \\{
    \\  if (gid.y >= tile_total[0]) return;
    \\  const MoeTile tile = tiles[gid.y];
    \\  const uint eid = tile.eid;
    \\  const uint cnt = tile.cnt;
    \\  const uint tr  = gid.x;
    \\  const uint tc_cnt = a.inter >> 7u;
    \\  const uint nw = a.rate_q4;
    \\  const ulong sg_words = ulong(nw) * 32ul;
    \\  const device uint* wd_e = W_down + (ulong(eid) * a.per_expert_data) / 4ul;
    \\  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
    \\  const device half* sd_e = sd_base + ulong(tr) * ulong(tc_cnt);
    \\  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);
    \\  const uint sub_rb = (tc_cnt + 1u) >> 1u;
    \\
    \\  const uint r_loc = uint(sg) * 32u + uint(lane);
    \\  const uint out_r = tr * 128u + r_loc;
    \\  const uint sg_row = tr * 4u + uint(sg);
    \\  const ulong prq_row_seeds = ulong(a.inter >> 3u);
    \\
    \\  threadgroup int8_t tg_a[16 * 128];
    \\  threadgroup float  tg_as[16];
    \\  threadgroup int8_t tg_w[128 * 128];
    \\  threadgroup float  tg_y[4][128];
    \\  threadgroup uint   tg_slots[16];
    \\  if (r_loc < 16u) tg_slots[r_loc] = (r_loc < cnt) ? slot_order[tile.base + r_loc] : slot_order[tile.base];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<shape_mul, execution_simdgroup> op_mul;
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 16));
    \\  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 128));
    \\  auto a_sl = a_ten.template slice<128, 16>(0, 0);
    \\  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(uint(sg) * 32u));
    \\  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
    \\      metal::remove_addrspace_t<decltype(a_sl)>, metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
    \\  const uint cap = blk_acc.get_capacity();
    \\  float f_acc[16];
    \\  ushort cc_loc[16], rr_loc[16];
    \\  Q4_NAX_UNROLL
    \\  for (uint e = 0u; e < 16u; ++e) {
    \\    f_acc[e] = 0.0f;
    \\    if (e < cap) {
    \\      const auto idx = blk_acc.get_multidimensional_index(e);
    \\      cc_loc[e] = ushort(idx[0]);
    \\      rr_loc[e] = ushort(idx[1]);
    \\    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
    \\  }
    \\
    \\  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    \\    if (r_loc < 16u) tg_as[r_loc] = (r_loc < cnt) ? act_sc[ulong(tg_slots[r_loc]) * ulong(tc_cnt) + tc] : 0.0f;
    \\    for (uint m = uint(sg); m < 16u; m += 4u) {
    \\      threadgroup char4* dst4 = (threadgroup char4*)(tg_a + m * 128u);
    \\      if (m < cnt) {
    \\        const device char4* src4 = (const device char4*)(act_i8 + ulong(tg_slots[m]) * ulong(a.inter) + tc * 128u);
    \\        dst4[lane] = src4[lane];
    \\      } else {
    \\        dst4[lane] = char4(0);
    \\      }
    \\    }
    \\    float scd_lane = 1.0f;
    \\    if (a.tier == 7u) {
    \\      nax_unpack_prq(((const device ushort*)wd_e) + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_w + r_loc * 128u);
    \\    } else if (a.tier == 18u) {
    \\      nax_unpack_hsq4_coop((const device uchar*)wd_e, sd_u4, tr * 128u, a.inter, tc, a.scale_mode, tg_w, sg, lane);
    \\    } else if (a.tier == 23u) {
    \\      const device uchar* wd_r = ((const device uchar*)wd_e) + ulong(out_r) * ulong((a.inter >> 2u) * 3u);
    \\      nax_unpack_hi6(wd_r, a.inter, tc, tg_w + r_loc * 128u);
    \\      scd_lane = float(sd_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]);
    \\    } else {
    \\      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\      nax_unpack_trellis(wd_e + sg_idx * sg_words, tg_w + r_loc * 128u, nw, a.state_bits, a.cb, lane);
    \\      if (a.scale_mode == 17u) {
    \\        const uchar pb = sd_u4[ulong(out_r) * ulong(sub_rb) + (tc >> 1u)];
    \\        const uint nib = ((tc & 1u) != 0u) ? (uint(pb) >> 4u) : (uint(pb) & 0x0Fu);
    \\        scd_lane = float(sd_base[out_r]) * (float(nib + 1u) * 0.0625f);
    \\      } else {
    \\        scd_lane = float(sd_e[tc]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    op_mul.run(a_sl, b_sl, blk_acc);
    \\    if (a.tier == 18u || a.tier == 7u) {
    \\      Q4_NAX_UNROLL
    \\      for (uint e = 0u; e < 16u; ++e) {
    \\        if (e < cap) f_acc[e] = fma(float(blk_acc[e]), tg_as[rr_loc[e]], f_acc[e]);
    \\      }
    \\    } else {
    \\      Q4_NAX_UNROLL
    \\      for (uint e = 0u; e < 16u; ++e) {
    \\        if (e < cap) f_acc[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], simd_shuffle(scd_lane, cc_loc[e]), f_acc[e]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\
    \\  const uint r0 = tr * 128u;
    \\  for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
    \\    Q4_NAX_UNROLL
    \\    for (uint e = 0u; e < 16u; ++e) {
    \\      if (e < cap) {
    \\        const uint rr = uint(rr_loc[e]);
    \\        if (rr >= m0 && rr < m0 + 4u) tg_y[rr - m0][uint(sg) * 32u + uint(cc_loc[e])] = f_acc[e];
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint m = m0 + uint(sg);
    \\    if (m < cnt) {
    \\      float4 v = float4(tg_y[sg][lane], tg_y[sg][lane + 32u], tg_y[sg][lane + 64u], tg_y[sg][lane + 96u]);
    \\      if (a.tier == 7u || a.tier == 18u) {
    \\        const device half* srd = sd_base + ulong(r0);
    \\        v.x *= float(srd[lane]); v.y *= float(srd[lane + 32u]); v.z *= float(srd[lane + 64u]); v.w *= float(srd[lane + 96u]);
    \\      }
    \\      if (a.rot_l != 0u) {
    \\        nax_fwht128_simd4(v, lane);
    \\        v.x *= signs_ld[r0 + lane]; v.y *= signs_ld[r0 + lane + 32u]; v.z *= signs_ld[r0 + lane + 64u]; v.w *= signs_ld[r0 + lane + 96u];
    \\      }
    \\      device bfloat* dst = down_out + ulong(tg_slots[m]) * ulong(a.hidden) + r0;
    \\      dst[lane +  0u] = bfloat(v.x); dst[lane + 32u] = bfloat(v.y);
    \\      dst[lane + 64u] = bfloat(v.z); dst[lane + 96u] = bfloat(v.w);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
;

fn readU16(buf: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}
fn readU32(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}
fn readU64(buf: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, buf[off..][0..8], .little);
}

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

fn headerCrc32c(hdr: *const [header_size]u8) u32 {
    var copy = hdr.*;
    @memset(copy[68..72], 0);
    return Crc32c.hash(&copy);
}

fn descName(desc: []const u8) []const u8 {
    const raw = desc[0..128];
    const nul = std.mem.indexOfScalar(u8, raw, 0) orelse raw.len;
    return raw[0..nul];
}

fn splitmix64Next(st: *u64) u64 {
    st.* +%= 0x9E3779B97F4A7C15;
    var z = st.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn fillSigns(seed: u64, dst: []f32) void {
    var st = seed;
    var bits: u64 = 0;
    for (dst, 0..) |*out, i| {
        if ((i & 63) == 0) bits = splitmix64Next(&st);
        out.* = if (((bits >> @intCast(i & 63)) & 1) != 0) 1.0 else -1.0;
    }
}

fn hasRotation(tv: TensorView) bool {
    return tv.rotation != rotation_none and (tv.tensor_flags & tflag_curvetq_norot) == 0;
}

fn checked(t: anytype, rows: usize, width: usize, kind: arena.Kind) !u32 {
    try moe_quant.shape(t, rows, width, kind);
    return t.allocatedElements(t.buffer.length());
}

pub fn shardPath(buf: []u8, dir: []const u8, shard_idx: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/model-{d:0>5}.sioq", .{ dir, shard_idx });
}

fn readMoeHeader(io: std.Io, path: []const u8, expected_shard_idx: u32) !struct {
    ver_major: u16,
    ver_minor: u16,
    abi_flags: u16,
    shard_count: u32,
    tensor_count: u32,
    table_off: u64,
    payload_off: u64,
    payload_bytes: u64,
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
    const payload_off = readU64(&hdr, 48);
    const payload_bytes = readU64(&hdr, 56);
    const hdr_crc = readU32(&hdr, 68);
    const abi_flags = readU16(&hdr, 182);
    if (ver_major < 7 or ver_major > 9 or (ver_major == 9 and ver_minor > 8) or hdr_bytes != header_size) return error.InvalidSioqHeader;
    if ((abi_flags & ~abi_flags_known_mask) != 0) return error.InvalidSioqHeader;
    if (shard_count == 0 or shard_count > max_shards or shard_idx != expected_shard_idx) return error.InvalidSioqHeader;
    if (headerCrc32c(&hdr) != hdr_crc) return error.InvalidSioqHeader;
    return .{
        .ver_major = ver_major,
        .ver_minor = ver_minor,
        .abi_flags = abi_flags,
        .shard_count = shard_count,
        .tensor_count = tensor_count,
        .table_off = table_off,
        .payload_off = payload_off,
        .payload_bytes = payload_bytes,
        .file_size = st.size,
    };
}

fn isSupportedMoeSuffix(suffix: []const u8) bool {
    return std.mem.eql(u8, suffix, "mlp.experts.w_gate") or
        std.mem.eql(u8, suffix, "mlp.experts.w_up") or
        std.mem.eql(u8, suffix, "mlp.experts.w_down") or
        std.mem.eql(u8, suffix, "mlp.experts.gate_up_proj") or
        std.mem.eql(u8, suffix, "mlp.experts.down_proj");
}

pub fn hasUnifiedMoe(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path0 = shardPath(&path_buf, dir, 0) catch return false;
    const h0 = readMoeHeader(io, path0, 0) catch return false;
    const f = std.Io.Dir.cwd().openFile(io, path0, .{}) catch return false;
    defer f.close(io);
    const table_bytes = std.math.mul(usize, h0.tensor_count, desc_size) catch return false;
    const table = a.alloc(u8, table_bytes) catch return false;
    defer a.free(table);
    if ((f.readPositionalAll(io, table, h0.table_off) catch return false) != table_bytes) return false;
    for (0..h0.tensor_count) |i| {
        const desc = table[i * desc_size ..][0..desc_size];
        const name = descName(desc);
        if (std.mem.startsWith(u8, name, "mtp.")) continue;
        const pos = std.mem.indexOf(u8, name, "layers.") orelse continue;
        const rest = name[pos + "layers.".len ..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
        if (isSupportedMoeSuffix(rest[dot + 1 ..])) return true;
    }
    return false;
}

fn resolveFilename(a: std.mem.Allocator, io: std.Io, dir: []const u8) ?[]const u8 {
    if (hasUnifiedMoe(a, io, dir)) return unified_shard0_filename;
    for (candidate_filenames) |name| {
        const path = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(path);
        _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch continue;
        return name;
    }
    return null;
}

pub fn hasFile(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return resolveFilename(a, io, dir) != null;
}

pub fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, max_rows: usize, p: *cfg.Problem) !usize {
    try moe_quant.geometry(c);
    if ((c.hidden & 127) != 0 or (c.intermediate & 127) != 0) return p.reject("POP25 requires hidden/intermediate % 128 == 0");
    const fname = resolveFilename(a, io, dir) orelse filename;
    const is_unified = std.mem.eql(u8, fname, unified_shard0_filename);
    const weight_bytes: usize = if (is_unified) blk: {
        // Count MoE payload bytes directly so callers can add full container shard sizes once without double-counting.
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path0 = shardPath(&path_buf, dir, 0) catch return p.reject(fname);
        const h0 = readMoeHeader(io, path0, 0) catch return p.reject(fname);
        const f = std.Io.Dir.cwd().openFile(io, path0, .{}) catch |err| return moe_quant.fileError(p, fname, err);
        defer f.close(io);
        const table_bytes = try std.math.mul(usize, h0.tensor_count, desc_size);
        const table = try a.alloc(u8, table_bytes);
        defer a.free(table);
        if ((try f.readPositionalAll(io, table, h0.table_off)) != table_bytes) return p.reject(fname);
        var sum: usize = 0;
        for (0..h0.tensor_count) |i| {
            const desc = table[i * desc_size ..][0..desc_size];
            const name = descName(desc);
            if (std.mem.startsWith(u8, name, "mtp.")) continue;
            const pos = std.mem.indexOf(u8, name, "layers.") orelse continue;
            const rest = name[pos + "layers.".len ..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
            if (!isSupportedMoeSuffix(rest[dot + 1 ..])) continue;
            const db: usize = @intCast(readU64(desc, 180));
            const sb: usize = @intCast(readU64(desc, 196));
            sum = try std.math.add(usize, sum, try std.math.add(usize, db, sb));
        }
        break :blk sum;
    } else blk: {
        const path = try std.fs.path.join(a, &.{ dir, fname });
        defer a.free(path);
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| return moe_quant.fileError(p, fname, err);
        break :blk @intCast(st.size);
    };
    const per_layer_floats = c.hidden * 2 + c.intermediate * 3;
    const signs_b = try std.math.mul(usize, c.layers, try std.math.mul(usize, per_layer_floats, 4));
    const r_cap = @max(max_rows, 128);
    const xrot_b = try std.math.mul(usize, r_cap, try std.math.mul(usize, c.hidden, 2));
    const max_slots = try std.math.mul(usize, r_cap, c.top_k);
    const bucket_b = max_slots * 4 + max_slots * 16 + 16;
    const nax_b = r_cap * c.hidden + r_cap * (c.hidden / 128) * 4 + max_slots * c.intermediate + max_slots * (c.intermediate / 128) * 4;
    return std.math.add(usize, weight_bytes, try std.math.add(usize, signs_b, try std.math.add(usize, xrot_b, try std.math.add(usize, bucket_b, nax_b))));
}

/// Scratch/runtime bytes only (excluding shard payload bytes) for unified `model-*.sioq` plans.
pub fn scratchBytes(c: *const cfg.Config, max_rows: usize) !usize {
    const per_layer_floats = c.hidden * 2 + c.intermediate * 3;
    const signs_b = try std.math.mul(usize, c.layers, try std.math.mul(usize, per_layer_floats, 4));
    const r_cap = @max(max_rows, 128);
    const xrot_b = try std.math.mul(usize, r_cap, try std.math.mul(usize, c.hidden, 2));
    const max_slots = try std.math.mul(usize, r_cap, c.top_k);
    const bucket_b = max_slots * 4 + max_slots * 16 + 16;
    const nax_b = r_cap * c.hidden + r_cap * (c.hidden / 128) * 4 + max_slots * c.intermediate + max_slots * (c.intermediate / 128) * 4;
    return std.math.add(usize, signs_b, try std.math.add(usize, xrot_b, try std.math.add(usize, bucket_b, nax_b)));
}

pub fn Experts(comptime M: type) type {
    return struct {
        const Self = @This();
        const NaxMoe = struct {
            lib: M.Library,
            fwht_a8: M.Pipeline,
            gu_nax16: M.Pipeline,
            down_nax16: M.Pipeline,
            x_i8: M.Buffer,
            x_sc: M.Buffer,
            act_i8: M.Buffer,
            act_sc: M.Buffer,

            fn load(device: M.Device, metal4: bool, xrot_rows: usize, max_slots: usize, hidden: usize, inter: usize) ?@This() {
                if (comptime !@hasDecl(M.Device, "tensorUnits")) return null;
                if (!metal4 or !device.tensorUnits()) return null;
                const lib = M.Library.fromSourceNoLog(device, nax_moe_source, M.CompileOptions.mlx()) catch return null;
                errdefer lib.deinit();
                const fwht_a8 = M.Pipeline.initOptional(device, lib, "q4_sioq_fwht_quant_a8", false) catch return null;
                errdefer fwht_a8.deinit();
                const gu_nax16 = M.Pipeline.initOptional(device, lib, "q4_sioq_moe_gu_nax16", false) catch return null;
                errdefer gu_nax16.deinit();
                const down_nax16 = M.Pipeline.initOptional(device, lib, "q4_sioq_moe_down_nax16", false) catch return null;
                errdefer down_nax16.deinit();
                const x_i8 = device.buffer(@max(@as(usize, 4096), xrot_rows * hidden), M.ResourceOptions.private) catch return null;
                errdefer x_i8.deinit();
                const x_sc = device.buffer(@max(@as(usize, 4096), xrot_rows * (hidden / 128) * 4), M.ResourceOptions.private) catch return null;
                errdefer x_sc.deinit();
                const act_i8 = device.buffer(@max(@as(usize, 4096), max_slots * inter), M.ResourceOptions.private) catch return null;
                errdefer act_i8.deinit();
                const act_sc = device.buffer(@max(@as(usize, 4096), max_slots * (inter / 128) * 4), M.ResourceOptions.private) catch return null;
                return .{
                    .lib = lib,
                    .fwht_a8 = fwht_a8,
                    .gu_nax16 = gu_nax16,
                    .down_nax16 = down_nax16,
                    .x_i8 = x_i8,
                    .x_sc = x_sc,
                    .act_i8 = act_i8,
                    .act_sc = act_sc,
                };
            }

            fn deinit(n: *@This()) void {
                n.act_sc.deinit();
                n.act_i8.deinit();
                n.x_sc.deinit();
                n.x_i8.deinit();
                n.down_nax16.deinit();
                n.gu_nax16.deinit();
                n.fwht_a8.deinit();
                n.lib.deinit();
            }
        };

        a: std.mem.Allocator,
        mappeds: []M.MappedFile,
        shard_bufs: []M.Buffer,
        is_unified: bool,
        signs_buf: M.Buffer,
        xrot: M.Buffer,
        bucket_order: M.Buffer,
        bucket_tiles: M.Buffer,
        bucket_total: M.Buffer,
        xrot_max_rows: usize,
        route: M.Pipeline,
        mix: M.Pipeline,
        mix_inv_fwht: M.Pipeline,
        fwht_x: M.Pipeline,
        bucket_pipe: M.Pipeline,
        moe_gu: M.Pipeline,
        moe_down: M.Pipeline,
        moe_gu_grouped: M.Pipeline,
        moe_down_grouped: M.Pipeline,
        hsq4_gu_coal: M.Pipeline,
        hsq4_gu_coal_32: M.Pipeline,
        hsq4_gu_coal_32_m1: M.Pipeline,
        hsq4_down_coal: M.Pipeline,
        hsq4_down_coal_m1: M.Pipeline,
        hi6_gu_coal: M.Pipeline,
        hi6_gu_coal_m1: M.Pipeline,
        hi6_fwht_act: M.Pipeline,
        hi6_down_coal: M.Pipeline,
        hi6_down_coal_m1: M.Pipeline,
        use_hsq4_coal: bool = true,
        use_hi6_coal: bool = true,
        hsq4_coal_min_rows: usize = 1,
        nax: ?NaxMoe = null,
        nax_min_rows: usize = 64,
        layers: []LayerViews,

        pub fn load(a: std.mem.Allocator, dir: []const u8, g: anytype, max_rows: usize, p: *cfg.Problem) !Self {
            const c = g.c;
            try moe_quant.geometry(c);
            if ((c.hidden & 127) != 0 or (c.intermediate & 127) != 0) return p.reject("POP25 requires hidden/intermediate % 128 == 0");
            const device = g.backend.device;
            const io = std.Io.Threaded.global_single_threaded.io();

            const is_unified = hasUnifiedMoe(a, io, dir);
            var chosen_name: []const u8 = if (is_unified) unified_shard0_filename else filename;
            var shard_count: u32 = 1;
            var path_buf: [std.fs.max_path_bytes]u8 = undefined;

            if (is_unified) {
                const p0 = shardPath(&path_buf, dir, 0) catch return p.reject(unified_shard0_filename);
                const h0 = readMoeHeader(io, p0, 0) catch return p.reject(unified_shard0_filename);
                shard_count = h0.shard_count;
            } else {
                var found = false;
                for (candidate_filenames) |cand| {
                    const path = try std.fs.path.join(a, &.{ dir, cand });
                    defer a.free(path);
                    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch continue;
                    chosen_name = cand;
                    found = true;
                    break;
                }
                if (!found) return moe_quant.fileError(p, filename, error.FileNotFound);
            }

            const mappeds = try a.alloc(M.MappedFile, shard_count);
            var mapped_count: usize = 0;
            errdefer {
                for (mappeds[0..mapped_count]) |mf| mf.deinit();
                a.free(mappeds);
            }

            var tensor_count: u32 = 0;
            var table_off: u64 = 0;
            var total_bytes: u64 = 0;
            for (0..shard_count) |si| {
                const sp = if (is_unified)
                    shardPath(&path_buf, dir, @intCast(si)) catch return p.reject(chosen_name)
                else
                    std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, chosen_name }) catch return p.reject(chosen_name);
                const zpath = try a.allocSentinel(u8, sp.len, 0);
                defer a.free(zpath);
                @memcpy(zpath, sp);
                const mf = M.MappedFile.open(zpath) catch return moe_quant.fileError(p, chosen_name, error.FileNotFound);
                mappeds[si] = mf;
                mapped_count += 1;
                if (mf.size < header_size) return p.reject(chosen_name);
                const raw = mf.bytes[0..mf.size];
                if (!std.mem.eql(u8, raw[0..8], magic_bytes)) return p.reject(chosen_name);
                const ver_major = readU16(raw, 8);
                const ver_minor = readU16(raw, 10);
                const hdr_bytes = readU32(raw, 12);
                const s_idx = readU32(raw, 20);
                const s_cnt = readU32(raw, 24);
                const tc = readU32(raw, 28);
                const toff = readU64(raw, 40);
                const payload_off = readU64(raw, 48);
                const payload_bytes = readU64(raw, 56);
                const hdr_crc = readU32(raw, 68);
                const abi_flags = readU16(raw, 182);
                if (ver_major < 7 or ver_major > 9 or (ver_major == 9 and ver_minor > 8) or hdr_bytes != header_size) return p.reject(chosen_name);
                if ((abi_flags & ~abi_flags_known_mask) != 0) return p.reject(chosen_name);
                if (s_idx != @as(u32, @intCast(si)) or s_cnt != shard_count) return p.reject(chosen_name);
                if (headerCrc32c(raw[0..header_size]) != hdr_crc) return p.reject(chosen_name);
                if (payload_off + payload_bytes > mf.size) return p.reject(chosen_name);
                if (si == 0) {
                    tensor_count = tc;
                    table_off = toff;
                    const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return p.reject(chosen_name);
                    if (table_off + table_bytes > mf.size) return p.reject(chosen_name);
                }
                _ = mf.touchResident(.{});
                total_bytes += mf.bytes.len;
            }

            const raw0 = mappeds[0].bytes[0..mappeds[0].size];
            const layers = try a.alloc(LayerViews, c.layers);
            errdefer a.free(layers);
            const seen = try a.alloc([3]bool, c.layers);
            defer a.free(seen);
            @memset(seen, .{ false, false, false });

            for (0..tensor_count) |i| {
                const d_off: usize = @intCast(table_off + i * desc_size);
                const desc = raw0[d_off..][0..desc_size];
                const name = descName(desc);
                if (is_unified and std.mem.startsWith(u8, name, "mtp.")) continue;

                const marker = "layers.";
                const pos = std.mem.indexOf(u8, name, marker) orelse continue;
                const rest = name[pos + marker.len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const l_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
                if (l_idx >= c.layers) continue;
                const suffix = rest[dot + 1 ..];

                const is_stacked_gu = std.mem.eql(u8, suffix, "mlp.experts.gate_up_proj");
                const is_stacked_dn = std.mem.eql(u8, suffix, "mlp.experts.down_proj");
                const is_split_g = std.mem.eql(u8, suffix, "mlp.experts.w_gate");
                const is_split_u = std.mem.eql(u8, suffix, "mlp.experts.w_up");
                const is_split_d = std.mem.eql(u8, suffix, "mlp.experts.w_down");
                if (!is_stacked_gu and !is_stacked_dn and !is_split_g and !is_split_u and !is_split_d) continue;

                const shard_idx = readU32(desc, 128);
                const tier = readU32(desc, 132);
                const rotation = readU32(desc, 140);
                const scale_mode = readU32(desc, 144);
                const codebook = readU32(desc, 148);
                const rate_q4 = readU16(desc, 152);
                const state_bits = readU16(desc, 154);
                const rows_u32 = readU32(desc, 156);
                const cols_u32 = readU32(desc, 160);
                const n_exp = readU32(desc, 164);
                const data_off = readU64(desc, 172);
                const data_bytes = readU64(desc, 180);
                const scale_off = readU64(desc, 188);
                const scale_bytes = readU64(desc, 196);
                const seed_l = readU64(desc, 220);
                const seed_r = readU64(desc, 228);
                const tensor_flags = desc[240];

                if (shard_idx >= shard_count) return p.reject(name);
                const sraw = mappeds[shard_idx].bytes[0..mappeds[shard_idx].size];

                const is_trellis = (tier == tier_trellis_i8);
                const is_prq = (tier == tier_prq_i8);
                const is_hsq4 = (tier == tier_hsq4);
                const is_hi6 = (tier == tier_hi6);
                if (!is_trellis and !is_prq and !is_hsq4 and !is_hi6) return p.reject(name);
                if (rotation != rotation_h128 and rotation != rotation_none) return p.reject(name);
                if (is_trellis) {
                    if (scale_mode != scale_tile128_fp16 and scale_mode != scale_trellis_row_u4_g128) return p.reject(name);
                    if (codebook != codebook_pop25 and codebook != codebook_cpt_i8) return p.reject(name);
                    if (state_bits != 12 and state_bits != 16) return p.reject(name);
                } else if (is_hsq4) {
                    if (scale_mode != scale_hsq4_row_u2_g8 and scale_mode != scale_hsq4_row_u4_g16) return p.reject(name);
                } else if (is_hi6) {
                    if (scale_mode != scale_hi_g128_f16) return p.reject(name);
                } else {
                    if (scale_mode != scale_hi_row_f16) return p.reject(name);
                }
                if (n_exp != c.experts) return p.reject(name);
                if (data_off + data_bytes > sraw.len or scale_off + scale_bytes > sraw.len) return p.reject(name);
                if ((data_off & 15) != 0 or (scale_off & 15) != 0) return p.reject(name);

                const is_down = is_split_d or is_stacked_dn;
                const want_r: usize = if (is_down) c.hidden else if (is_stacked_gu) (2 * c.intermediate) else c.intermediate;
                const want_c: usize = if (is_down) c.intermediate else c.hidden;
                const is_stacked_layout = (rows_u32 == want_r * c.experts);
                if (rows_u32 != want_r and !is_stacked_layout) return p.reject(name);
                if (cols_u32 != want_c) return p.reject(name);
                if (is_stacked_gu and is_trellis) return p.reject(name); // trellis banks are split w_gate/w_up

                const per_e_data = if (is_prq)
                    want_r * (want_c / 8) * 2
                else if (is_hsq4)
                    want_r * (want_c / 2)
                else if (is_hi6)
                    want_r * ((want_c / 4) * 3)
                else
                    (want_r / 32) * (want_c / 128) * (@as(usize, rate_q4) * 128);
                const sub_row_bytes: usize = if (is_hsq4)
                    want_c / 32
                else if (scale_mode == scale_trellis_row_u4_g128)
                    (((want_c / 128) + 1) / 2)
                else
                    0;
                const per_e_scale = if (is_prq)
                    want_r * 2
                else if (is_hi6)
                    want_r * (want_c / 128) * 2
                else if (is_hsq4 or scale_mode == scale_trellis_row_u4_g128)
                    want_r * 2 + want_r * sub_row_bytes
                else
                    (want_r / 128) * (want_c / 128) * 2;
                if (data_bytes != per_e_data * c.experts or scale_bytes != per_e_scale * c.experts) return p.reject(name);

                const has_split_sub = is_hsq4 or (is_trellis and scale_mode == scale_trellis_row_u4_g128);
                const sub_off: u64 = if (!has_split_sub)
                    0
                else if (is_stacked_layout)
                    @as(u64, rows_u32) * 2
                else
                    @as(u64, want_r) * 2;
                const per_exp_super: u32 = if (has_split_sub and is_stacked_layout)
                    @intCast(want_r * 2)
                else
                    @intCast(per_e_scale);
                const per_exp_sub: u32 = if (!has_split_sub)
                    0
                else if (is_stacked_layout)
                    @intCast(want_r * sub_row_bytes)
                else
                    @intCast(per_e_scale);

                const tv_base: TensorView = .{
                    .data_off = @intCast(data_off),
                    .scale_off = @intCast(scale_off),
                    .per_expert_data = per_e_data,
                    .per_expert_scale = per_e_scale,
                    .tier = tier,
                    .scale_mode = scale_mode,
                    .codebook = codebook,
                    .rotation = rotation,
                    .tensor_flags = tensor_flags,
                    .rate_q4 = if (is_hsq4) 17 else if (is_hi6) 24 else if (is_prq and rate_q4 == 0) 8 else rate_q4,
                    .state_bits = state_bits,
                    .rot_seed_left = seed_l,
                    .rot_seed_right = seed_r,
                    .shard_idx = shard_idx,
                    .sub_off = sub_off,
                    .per_exp_super = per_exp_super,
                    .per_exp_sub = per_exp_sub,
                    .row_off = 0,
                };
                if (is_stacked_gu) {
                    layers[l_idx].gate = tv_base;
                    var tv_up = tv_base;
                    tv_up.row_off = @intCast(c.intermediate);
                    layers[l_idx].up = tv_up;
                    seen[l_idx][0] = true;
                    seen[l_idx][1] = true;
                } else if (is_split_g) {
                    layers[l_idx].gate = tv_base;
                    seen[l_idx][0] = true;
                } else if (is_split_u) {
                    layers[l_idx].up = tv_base;
                    seen[l_idx][1] = true;
                } else {
                    layers[l_idx].down = tv_base;
                    seen[l_idx][2] = true;
                }
            }

            const per_layer_floats = c.hidden * 2 + c.intermediate * 3;
            const signs_bytes = c.layers * per_layer_floats * @sizeOf(f32);
            const signs_buf = try device.buffer(signs_bytes, M.ResourceOptions.shared);
            errdefer signs_buf.deinit();
            const signs_ptr: [*]f32 = @ptrCast(@alignCast(signs_buf.contents()));

            for (0..c.layers) |li| {
                if (!seen[li][0] or !seen[li][1] or !seen[li][2]) return p.reject(chosen_name);
                const gate_rot = hasRotation(layers[li].gate);
                const up_rot = hasRotation(layers[li].up);
                const down_rot = hasRotation(layers[li].down);
                if (gate_rot != up_rot) return p.reject(chosen_name);
                if (gate_rot and layers[li].gate.rot_seed_right != layers[li].up.rot_seed_right) return p.reject(chosen_name);
                var f_off = li * per_layer_floats;
                layers[li].signs_r_in_off = f_off * 4;
                if (gate_rot) {
                    fillSigns(layers[li].gate.rot_seed_right, signs_ptr[f_off..][0..c.hidden]);
                } else {
                    @memset(signs_ptr[f_off..][0..c.hidden], 1.0);
                }
                f_off += c.hidden;
                layers[li].signs_l_gate_off = f_off * 4;
                if (layers[li].gate.tier == tier_trellis_i8 and gate_rot) {
                    fillSigns(layers[li].gate.rot_seed_left, signs_ptr[f_off..][0..c.intermediate]);
                } else {
                    @memset(signs_ptr[f_off..][0..c.intermediate], 1.0);
                }
                f_off += c.intermediate;
                layers[li].signs_l_up_off = f_off * 4;
                if (layers[li].up.tier == tier_trellis_i8 and up_rot) {
                    fillSigns(layers[li].up.rot_seed_left, signs_ptr[f_off..][0..c.intermediate]);
                } else {
                    @memset(signs_ptr[f_off..][0..c.intermediate], 1.0);
                }
                f_off += c.intermediate;
                layers[li].signs_r_down_off = f_off * 4;
                if (down_rot) {
                    fillSigns(layers[li].down.rot_seed_right, signs_ptr[f_off..][0..c.intermediate]);
                } else {
                    @memset(signs_ptr[f_off..][0..c.intermediate], 1.0);
                }
                f_off += c.intermediate;
                layers[li].signs_l_down_off = f_off * 4;
                if (layers[li].down.tier == tier_trellis_i8 and down_rot) {
                    fillSigns(layers[li].down.rot_seed_left, signs_ptr[f_off..][0..c.hidden]);
                } else {
                    @memset(signs_ptr[f_off..][0..c.hidden], 1.0);
                }
            }

            const shard_bufs = try a.alloc(M.Buffer, shard_count);
            var buf_count: usize = 0;
            errdefer {
                for (shard_bufs[0..buf_count]) |b| b.deinit();
                a.free(shard_bufs);
            }
            for (0..shard_count) |si| {
                shard_bufs[si] = try device.bufferNoCopy(mappeds[si].bytes.ptr, mappeds[si].bytes.len, M.ResourceOptions.shared);
                buf_count += 1;
            }

            const xrot_rows = @max(max_rows, 128);
            const xrot = try device.buffer(xrot_rows * c.hidden * 2, M.ResourceOptions.private);
            errdefer xrot.deinit();
            const max_slots = xrot_rows * c.top_k;
            const bucket_order = try device.buffer(max_slots * 4, M.ResourceOptions.private);
            errdefer bucket_order.deinit();
            const bucket_tiles = try device.buffer(max_slots * 16, M.ResourceOptions.private);
            errdefer bucket_tiles.deinit();
            const bucket_total = try device.buffer(16, M.ResourceOptions.private);
            errdefer bucket_total.deinit();

            const rlib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer rlib.deinit();
            const route = try M.Pipeline.init(device, rlib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, rlib, "q4_mix", false);
            errdefer mix.deinit();
            if (route.maxThreads() < metal_experts.dispatch.routeThreads().width or mix.maxThreads() < metal_experts.dispatch.mixThreads().width)
                return error.Qwen4RouteThreadLimit;

            const plib = try M.Library.fromSource(device, metal_source, .{ .math_mode = .safe, .language = M.CompileOptions.mlx().language, .math_functions = .precise });
            defer plib.deinit();
            const fwht_x = try M.Pipeline.init(device, plib, "q4_pop25_fwht_x", false);
            errdefer fwht_x.deinit();
            const mix_inv_fwht = try M.Pipeline.init(device, plib, "q4_pop25_mix_inv_fwht", false);
            errdefer mix_inv_fwht.deinit();
            const bucket_pipe = try M.Pipeline.init(device, plib, "q4_pop25_bucket_experts", false);
            errdefer bucket_pipe.deinit();
            const moe_gu = try M.Pipeline.init(device, plib, "q4_pop25_moe_gu", false);
            errdefer moe_gu.deinit();
            const moe_down = try M.Pipeline.init(device, plib, "q4_pop25_moe_down", false);
            errdefer moe_down.deinit();
            const moe_gu_grouped = try M.Pipeline.init(device, plib, "q4_pop25_moe_gu_grouped", false);
            errdefer moe_gu_grouped.deinit();
            const moe_down_grouped = try M.Pipeline.init(device, plib, "q4_pop25_moe_down_grouped", false);
            errdefer moe_down_grouped.deinit();
            const hsq4_gu_coal = try M.Pipeline.init(device, plib, "q4_hsq4_moe_gu_coal", false);
            errdefer hsq4_gu_coal.deinit();
            const hsq4_gu_coal_32 = try M.Pipeline.init(device, plib, "q4_hsq4_moe_gu_coal_32", false);
            errdefer hsq4_gu_coal_32.deinit();
            const hsq4_gu_coal_32_m1 = try M.Pipeline.init(device, plib, "q4_hsq4_moe_gu_coal_32_m1", false);
            errdefer hsq4_gu_coal_32_m1.deinit();
            const hsq4_down_coal = try M.Pipeline.init(device, plib, "q4_hsq4_moe_down_coal", false);
            errdefer hsq4_down_coal.deinit();
            const hsq4_down_coal_m1 = try M.Pipeline.init(device, plib, "q4_hsq4_moe_down_coal_m1", false);
            errdefer hsq4_down_coal_m1.deinit();
            const hi6_gu_coal = try M.Pipeline.init(device, plib, "q4_hi6_moe_gu_coal", false);
            errdefer hi6_gu_coal.deinit();
            const hi6_gu_coal_m1 = try M.Pipeline.init(device, plib, "q4_hi6_moe_gu_coal_m1", false);
            errdefer hi6_gu_coal_m1.deinit();
            const hi6_fwht_act = try M.Pipeline.init(device, plib, "q4_hi6_fwht_act", false);
            errdefer hi6_fwht_act.deinit();
            const hi6_down_coal = try M.Pipeline.init(device, plib, "q4_hi6_moe_down_coal", false);
            errdefer hi6_down_coal.deinit();
            const hi6_down_coal_m1 = try M.Pipeline.init(device, plib, "q4_hi6_moe_down_coal_m1", false);
            errdefer hi6_down_coal_m1.deinit();
            const use_hsq4_coal = if (std.c.getenv("TF_QWEN4_HSQ4_COAL")) |ev| !std.mem.eql(u8, std.mem.span(ev), "0") else true;
            const use_hi6_coal = if (std.c.getenv("TF_QWEN4_HI6_COAL")) |ev| !std.mem.eql(u8, std.mem.span(ev), "0") else true;
            const hsq4_coal_min: usize = blk: {
                const coal_min_raw = std.c.getenv("TF_QWEN4_HSQ4_COAL_MIN") orelse break :blk 1;
                break :blk std.fmt.parseInt(usize, std.mem.trim(u8, std.mem.span(coal_min_raw), " \t\r\n"), 10) catch 1;
            };

            const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4");
            const metal4 = if (has_m4) g.backend.queue.isMetal4() else false;
            const nax = NaxMoe.load(device, metal4, xrot_rows, max_slots, c.hidden, c.intermediate);
            const nax_min: usize = blk: {
                if (std.c.getenv("TF_QWEN4_SIOQ_NAX_MIN_ROWS")) |env_min| {
                    break :blk std.fmt.parseInt(usize, std.mem.span(env_min), 10) catch 32;
                }
                break :blk if (layers[0].gate.tier == tier_hsq4) 32 else 64;
            };

            std.log.info("qwen4 sioq-moe ({s}, {d} shard(s), unified={s}): zero-copy mmap {d:.2} GiB ({d} layers, tier={d}, L0={d:.2}bpw, L{d}={d:.2}bpw, max_rows={d}, Metal4-NAX16={s}, min_rows={d})", .{
                chosen_name,
                shard_count,
                if (is_unified) "yes" else "no",
                @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                c.layers,
                layers[0].gate.tier,
                @as(f64, @floatFromInt(layers[0].gate.rate_q4)) / 4.0,
                c.layers - 1,
                @as(f64, @floatFromInt(layers[c.layers - 1].gate.rate_q4)) / 4.0,
                xrot_rows,
                if (nax != null) "ON" else "OFF",
                nax_min,
            });

            return .{
                .a = a,
                .mappeds = mappeds,
                .shard_bufs = shard_bufs,
                .is_unified = is_unified,
                .signs_buf = signs_buf,
                .xrot = xrot,
                .bucket_order = bucket_order,
                .bucket_tiles = bucket_tiles,
                .bucket_total = bucket_total,
                .xrot_max_rows = xrot_rows,
                .route = route,
                .mix = mix,
                .mix_inv_fwht = mix_inv_fwht,
                .fwht_x = fwht_x,
                .bucket_pipe = bucket_pipe,
                .moe_gu = moe_gu,
                .moe_down = moe_down,
                .moe_gu_grouped = moe_gu_grouped,
                .moe_down_grouped = moe_down_grouped,
                .hsq4_gu_coal = hsq4_gu_coal,
                .hsq4_gu_coal_32 = hsq4_gu_coal_32,
                .hsq4_gu_coal_32_m1 = hsq4_gu_coal_32_m1,
                .hsq4_down_coal = hsq4_down_coal,
                .hsq4_down_coal_m1 = hsq4_down_coal_m1,
                .hi6_gu_coal = hi6_gu_coal,
                .hi6_gu_coal_m1 = hi6_gu_coal_m1,
                .hi6_fwht_act = hi6_fwht_act,
                .hi6_down_coal = hi6_down_coal,
                .hi6_down_coal_m1 = hi6_down_coal_m1,
                .use_hsq4_coal = use_hsq4_coal,
                .use_hi6_coal = use_hi6_coal,
                .hsq4_coal_min_rows = hsq4_coal_min,
                .nax = nax,
                .nax_min_rows = nax_min,
                .layers = layers,
            };
        }

        pub fn deinit(s: *Self) void {
            if (s.nax) |*n| n.deinit();
            s.hi6_down_coal_m1.deinit();
            s.hi6_down_coal.deinit();
            s.hi6_fwht_act.deinit();
            s.hi6_gu_coal_m1.deinit();
            s.hi6_gu_coal.deinit();
            s.hsq4_down_coal_m1.deinit();
            s.hsq4_down_coal.deinit();
            s.hsq4_gu_coal_32_m1.deinit();
            s.hsq4_gu_coal_32.deinit();
            s.hsq4_gu_coal.deinit();
            s.moe_down_grouped.deinit();
            s.moe_gu_grouped.deinit();
            s.moe_down.deinit();
            s.moe_gu.deinit();
            s.bucket_pipe.deinit();
            s.mix_inv_fwht.deinit();
            s.fwht_x.deinit();
            s.mix.deinit();
            s.route.deinit();
            s.bucket_total.deinit();
            s.bucket_tiles.deinit();
            s.bucket_order.deinit();
            s.xrot.deinit();
            s.signs_buf.deinit();
            for (s.shard_bufs) |b| b.deinit();
            s.a.free(s.shard_bufs);
            for (s.mappeds) |mf| mf.deinit();
            s.a.free(s.mappeds);
            s.a.free(s.layers);
            s.* = undefined;
        }

        pub fn forward(s: *const Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const c = g.c;
            const rows = x.rows;
            if (layer >= s.layers.len) return error.Qwen4RouterShape;
            if (rows == 0 or rows > s.xrot_max_rows) return error.Qwen4BatchRows;
            const hidden = c.hidden;
            const inter = c.intermediate;
            const top = c.top_k;
            const slots = rows * top;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(acts, rows, try std.math.mul(usize, top, inter), .bf16);

            const route_args: metal_experts.Route = .{
                .width = @intCast(c.experts),
                .top = @intCast(top),
                .rows = @intCast(rows),
                .logits = try checked(logits, rows, c.experts, .bf16),
                .picks = try checked(picks, rows, top, .i32),
                .weights = try checked(weights, rows, top, .bf16),
            };
            const mix_args: metal_experts.Mix = .{
                .width = @intCast(hidden),
                .rows = @intCast(rows),
                .experts = try checked(expert_out, rows, try std.math.mul(usize, top, hidden), .bf16),
                .weights = route_args.weights,
                .shared = try checked(shared, rows, hidden, .bf16),
                .gate = try checked(shared_gate, rows, 1, .bf16),
                .out = try checked(y, rows, hidden, .bf16),
            };

            const enc = try g.backend.commands.?.encoder();
            // 1. Route top-k experts
            enc.setPipeline(s.route);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&route_args), 3);
            const r_grid = metal_experts.dispatch.routeGrid(rows);
            const r_tg = metal_experts.dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = r_grid.width, .height = r_grid.height, .depth = r_grid.depth }, .{ .width = r_tg.width, .height = r_tg.height, .depth = r_tg.depth });
            enc.barrier();

            const lv = &s.layers[layer];
            const gate_rot = hasRotation(lv.gate);
            const up_rot = hasRotation(lv.up);
            const down_rot = hasRotation(lv.down);
            const amortize_down_fwht = (lv.down.tier == tier_trellis_i8 and down_rot and ((lv.down.tensor_flags & tflag_shared_moe_seed) != 0));

            const use_nax = (s.nax != null and rows >= s.nax_min_rows and c.experts <= 512);
            if (use_nax) {
                const nax = s.nax.?;
                // 2. Single-pass D_R * FWHT-128 -> int8 X_i8 + per-128-blk float X_sc
                const fa: FwhtArgs = .{
                    .rows = @intCast(rows),
                    .hidden = @intCast(hidden),
                    .use_rot = if (gate_rot) 1 else 0,
                };
                enc.setPipeline(nax.fwht_a8);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(s.signs_buf, lv.signs_r_in_off, 1);
                enc.setBuffer(nax.x_i8, 0, 2);
                enc.setBuffer(nax.x_sc, 0, 3);
                enc.setBytes(std.mem.asBytes(&fa), 4);
                enc.dispatchGroups(.{ .width = hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                // 3. Parallel atomic counting-sort bucketing (tile_m=16)
                const ba: BucketArgs = .{ .slots = @intCast(slots), .experts = @intCast(c.experts), .tile_m = 16 };
                enc.setPipeline(s.bucket_pipe);
                enc.setBuffer(picks.buffer, picks.offset, 0);
                enc.setBuffer(s.bucket_order, 0, 1);
                enc.setBuffer(s.bucket_tiles, 0, 2);
                enc.setBuffer(s.bucket_total, 0, 3);
                enc.setBytes(std.mem.asBytes(&ba), 4);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                const gbuf = s.shard_bufs[lv.gate.shard_idx];
                const ubuf = s.shard_bufs[lv.up.shard_idx];
                const dbuf = s.shard_bufs[lv.down.shard_idx];
                const max_tiles = @min(slots, (slots / 16) + c.experts);
                const ga: GuArgs = .{
                    .rows = @intCast(rows),
                    .hidden = @intCast(hidden),
                    .inter = @intCast(inter),
                    .experts = @intCast(c.experts),
                    .topk = @intCast(top),
                    .rate_q4_gate = lv.gate.rate_q4,
                    .rate_q4_up = lv.up.rate_q4,
                    .state_bits = lv.gate.state_bits,
                    .per_expert_data_gate = lv.gate.per_expert_data,
                    .per_expert_data_up = lv.up.per_expert_data,
                    .per_expert_scale_gate = @intCast(lv.gate.per_expert_scale),
                    .per_expert_scale_up = @intCast(lv.up.per_expert_scale),
                    .tier_gate = lv.gate.tier,
                    .tier_up = lv.up.tier,
                    .cb_gate = lv.gate.codebook,
                    .cb_up = lv.up.codebook,
                    .rot_l_gate = if (lv.gate.tier == tier_trellis_i8 and gate_rot) 1 else 0,
                    .rot_l_up = if (lv.up.tier == tier_trellis_i8 and up_rot) 1 else 0,
                    .rot_r_down = if (down_rot) 1 else 0,
                    .state_bits_up = lv.up.state_bits,
                    .scale_mode_gate = lv.gate.scale_mode,
                    .scale_mode_up = lv.up.scale_mode,
                    .sub_off_gate = lv.gate.sub_off,
                    .sub_off_up = lv.up.sub_off,
                    .per_exp_super_gate = lv.gate.per_exp_super,
                    .per_exp_super_up = lv.up.per_exp_super,
                    .per_exp_sub_gate = lv.gate.per_exp_sub,
                    .per_exp_sub_up = lv.up.per_exp_sub,
                    .row_off_gate = lv.gate.row_off,
                    .row_off_up = lv.up.row_off,
                };
                const da: DownArgs = .{
                    .rows = @intCast(rows),
                    .hidden = @intCast(hidden),
                    .inter = @intCast(inter),
                    .experts = @intCast(c.experts),
                    .topk = @intCast(top),
                    .rate_q4 = lv.down.rate_q4,
                    .state_bits = lv.down.state_bits,
                    .tier = lv.down.tier,
                    .per_expert_data = lv.down.per_expert_data,
                    .per_expert_scale = @intCast(lv.down.per_expert_scale),
                    .cb = lv.down.codebook,
                    .rot_l = if (lv.down.tier == tier_trellis_i8 and down_rot and !amortize_down_fwht) 1 else 0,
                    .scale_mode = lv.down.scale_mode,
                    .sub_off = lv.down.sub_off,
                    .per_exp_super = lv.down.per_exp_super,
                    .per_exp_sub = lv.down.per_exp_sub,
                };

                // 4. Metal 4.1 Direct-NAX Gate+Up+SwiGLU+A8Quant
                enc.setPipeline(nax.gu_nax16);
                enc.setBuffer(gbuf, lv.gate.data_off, 0);
                enc.setBuffer(gbuf, lv.gate.scale_off, 1);
                enc.setBuffer(ubuf, lv.up.data_off, 2);
                enc.setBuffer(ubuf, lv.up.scale_off, 3);
                enc.setBuffer(nax.x_i8, 0, 4);
                enc.setBuffer(nax.x_sc, 0, 5);
                enc.setBuffer(s.bucket_order, 0, 6);
                enc.setBuffer(s.bucket_tiles, 0, 7);
                enc.setBuffer(s.bucket_total, 0, 8);
                enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 9);
                enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 10);
                enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 11);
                enc.setBuffer(nax.act_i8, 0, 12);
                enc.setBuffer(nax.act_sc, 0, 13);
                enc.setBytes(std.mem.asBytes(&ga), 14);
                enc.dispatchGroups(.{ .width = inter / 128, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();

                // 5. Metal 4.1 Direct-NAX Down Projection
                enc.setPipeline(nax.down_nax16);
                enc.setBuffer(dbuf, lv.down.data_off, 0);
                enc.setBuffer(dbuf, lv.down.scale_off, 1);
                enc.setBuffer(nax.act_i8, 0, 2);
                enc.setBuffer(nax.act_sc, 0, 3);
                enc.setBuffer(s.bucket_order, 0, 4);
                enc.setBuffer(s.bucket_tiles, 0, 5);
                enc.setBuffer(s.bucket_total, 0, 6);
                enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 7);
                enc.setBuffer(expert_out.buffer, expert_out.offset, 8);
                enc.setBytes(std.mem.asBytes(&da), 9);
                enc.dispatchGroups(.{ .width = hidden / 128, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                // 2. Forward D_R * FWHT-128 on BF16 x -> FP16 xrot (bypassed when ROT_NONE / CurveTQ)
                const fa: FwhtArgs = .{
                    .rows = @intCast(rows),
                    .hidden = @intCast(hidden),
                    .use_rot = if (gate_rot) 1 else 0,
                };
                enc.setPipeline(s.fwht_x);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(s.signs_buf, lv.signs_r_in_off, 1);
                enc.setBuffer(s.xrot, 0, 2);
                enc.setBytes(std.mem.asBytes(&fa), 3);
                enc.dispatchGroups(.{ .width = hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                // 3 & 4. Gate+Up+SwiGLU and Down projection:
                // When rows > 1 (prefill / batched decode) and experts <= 512, bucket slots by expert
                // into BM_E=8 grouped tiles (8x weight & unpack reuse, 0-ULP identical FMA order to M=1).
                const gbuf = s.shard_bufs[lv.gate.shard_idx];
                const ubuf = s.shard_bufs[lv.up.shard_idx];
                const dbuf = s.shard_bufs[lv.down.shard_idx];
                const ga: GuArgs = .{
                    .rows = @intCast(rows),
                    .hidden = @intCast(hidden),
                    .inter = @intCast(inter),
                    .experts = @intCast(c.experts),
                    .topk = @intCast(top),
                    .rate_q4_gate = lv.gate.rate_q4,
                    .rate_q4_up = lv.up.rate_q4,
                    .state_bits = lv.gate.state_bits,
                    .per_expert_data_gate = lv.gate.per_expert_data,
                    .per_expert_data_up = lv.up.per_expert_data,
                    .per_expert_scale_gate = @intCast(lv.gate.per_expert_scale),
                    .per_expert_scale_up = @intCast(lv.up.per_expert_scale),
                    .tier_gate = lv.gate.tier,
                    .tier_up = lv.up.tier,
                    .cb_gate = lv.gate.codebook,
                    .cb_up = lv.up.codebook,
                    .rot_l_gate = if (lv.gate.tier == tier_trellis_i8 and gate_rot) 1 else 0,
                    .rot_l_up = if (lv.up.tier == tier_trellis_i8 and up_rot) 1 else 0,
                    .rot_r_down = if (down_rot) 1 else 0,
                    .state_bits_up = lv.up.state_bits,
                    .scale_mode_gate = lv.gate.scale_mode,
                    .scale_mode_up = lv.up.scale_mode,
                    .sub_off_gate = lv.gate.sub_off,
                    .sub_off_up = lv.up.sub_off,
                    .per_exp_super_gate = lv.gate.per_exp_super,
                    .per_exp_super_up = lv.up.per_exp_super,
                    .per_exp_sub_gate = lv.gate.per_exp_sub,
                    .per_exp_sub_up = lv.up.per_exp_sub,
                    .row_off_gate = lv.gate.row_off,
                    .row_off_up = lv.up.row_off,
                };
                const da: DownArgs = .{
                    .rows = @intCast(rows),
                    .hidden = @intCast(hidden),
                    .inter = @intCast(inter),
                    .experts = @intCast(c.experts),
                    .topk = @intCast(top),
                    .rate_q4 = lv.down.rate_q4,
                    .state_bits = lv.down.state_bits,
                    .tier = lv.down.tier,
                    .per_expert_data = lv.down.per_expert_data,
                    .per_expert_scale = @intCast(lv.down.per_expert_scale),
                    .cb = lv.down.codebook,
                    .rot_l = if (lv.down.tier == tier_trellis_i8 and down_rot and !amortize_down_fwht) 1 else 0,
                    .scale_mode = lv.down.scale_mode,
                    .sub_off = lv.down.sub_off,
                    .per_exp_super = lv.down.per_exp_super,
                    .per_exp_sub = lv.down.per_exp_sub,
                };

                const is_hsq4_all = (lv.gate.tier == tier_hsq4 and lv.up.tier == tier_hsq4 and lv.down.tier == tier_hsq4 and c.experts <= 512);
                const is_hsq4_coal_m1 = (s.use_hsq4_coal and rows == 1 and s.hsq4_coal_min_rows <= 1 and is_hsq4_all and !down_rot);
                const is_hsq4_coal = (s.use_hsq4_coal and rows >= @max(s.hsq4_coal_min_rows, 2) and is_hsq4_all);
                const is_hi6_all = (lv.gate.tier == tier_hi6 and lv.up.tier == tier_hi6 and lv.down.tier == tier_hi6 and c.experts <= 512);
                const is_hi6_coal_m1 = (s.use_hi6_coal and rows == 1 and is_hi6_all);
                const is_hi6_coal = (s.use_hi6_coal and rows > 1 and is_hi6_all);
                if (is_hsq4_coal_m1) {
                    enc.setPipeline(s.hsq4_gu_coal_32_m1);
                    enc.setBuffer(gbuf, lv.gate.data_off, 0);
                    enc.setBuffer(gbuf, lv.gate.scale_off, 1);
                    enc.setBuffer(ubuf, lv.up.data_off, 2);
                    enc.setBuffer(ubuf, lv.up.scale_off, 3);
                    enc.setBuffer(s.xrot, 0, 4);
                    enc.setBuffer(picks.buffer, picks.offset, 5);
                    enc.setBuffer(acts.buffer, acts.offset, 6);
                    enc.setBytes(std.mem.asBytes(&ga), 7);
                    enc.dispatchGroups(.{ .width = (inter + 31) / 32, .height = slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(s.hsq4_down_coal_m1);
                    enc.setBuffer(dbuf, lv.down.data_off, 0);
                    enc.setBuffer(dbuf, lv.down.scale_off, 1);
                    enc.setBuffer(acts.buffer, acts.offset, 2);
                    enc.setBuffer(picks.buffer, picks.offset, 3);
                    enc.setBuffer(expert_out.buffer, expert_out.offset, 4);
                    enc.setBytes(std.mem.asBytes(&da), 5);
                    enc.dispatchGroups(.{ .width = (hidden + 31) / 32, .height = slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                } else if (is_hsq4_coal) {
                    const ba: BucketArgs = .{ .slots = @intCast(slots), .experts = @intCast(c.experts), .tile_m = 8 };
                    enc.setPipeline(s.bucket_pipe);
                    enc.setBuffer(picks.buffer, picks.offset, 0);
                    enc.setBuffer(s.bucket_order, 0, 1);
                    enc.setBuffer(s.bucket_tiles, 0, 2);
                    enc.setBuffer(s.bucket_total, 0, 3);
                    enc.setBytes(std.mem.asBytes(&ba), 4);
                    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    const max_tiles = @min(slots, (slots / 8) + c.experts);
                    if (!down_rot) {
                        enc.setPipeline(s.hsq4_gu_coal_32);
                    } else {
                        enc.setPipeline(s.hsq4_gu_coal);
                    }
                    enc.setBuffer(gbuf, lv.gate.data_off, 0);
                    enc.setBuffer(gbuf, lv.gate.scale_off, 1);
                    enc.setBuffer(ubuf, lv.up.data_off, 2);
                    enc.setBuffer(ubuf, lv.up.scale_off, 3);
                    enc.setBuffer(s.xrot, 0, 4);
                    enc.setBuffer(s.bucket_order, 0, 5);
                    enc.setBuffer(s.bucket_tiles, 0, 6);
                    enc.setBuffer(s.bucket_total, 0, 7);
                    enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 8);
                    enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 9);
                    enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 10);
                    enc.setBuffer(acts.buffer, acts.offset, 11);
                    enc.setBytes(std.mem.asBytes(&ga), 12);
                    if (!down_rot) {
                        enc.dispatchGroups(.{ .width = (inter + 31) / 32, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    } else {
                        enc.dispatchGroups(.{ .width = inter / 128, .height = max_tiles, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    }
                    enc.barrier();

                    enc.setPipeline(s.hsq4_down_coal);
                    enc.setBuffer(dbuf, lv.down.data_off, 0);
                    enc.setBuffer(dbuf, lv.down.scale_off, 1);
                    enc.setBuffer(acts.buffer, acts.offset, 2);
                    enc.setBuffer(s.bucket_order, 0, 3);
                    enc.setBuffer(s.bucket_tiles, 0, 4);
                    enc.setBuffer(s.bucket_total, 0, 5);
                    enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 6);
                    enc.setBuffer(expert_out.buffer, expert_out.offset, 7);
                    enc.setBytes(std.mem.asBytes(&da), 8);
                    enc.dispatchGroups(.{ .width = (hidden + 31) / 32, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                } else if (is_hi6_coal_m1) {
                    enc.setPipeline(s.hi6_gu_coal_m1);
                    enc.setBuffer(gbuf, lv.gate.data_off, 0);
                    enc.setBuffer(gbuf, lv.gate.scale_off, 1);
                    enc.setBuffer(ubuf, lv.up.data_off, 2);
                    enc.setBuffer(ubuf, lv.up.scale_off, 3);
                    enc.setBuffer(s.xrot, 0, 4);
                    enc.setBuffer(picks.buffer, picks.offset, 5);
                    enc.setBuffer(acts.buffer, acts.offset, 6);
                    enc.setBytes(std.mem.asBytes(&ga), 7);
                    enc.dispatchGroups(.{ .width = (inter + 31) / 32, .height = slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();

                    if (down_rot) {
                        enc.setPipeline(s.hi6_fwht_act);
                        enc.setBuffer(acts.buffer, acts.offset, 0);
                        enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 1);
                        enc.setBytes(std.mem.asBytes(&ga), 2);
                        enc.dispatchGroups(.{ .width = inter / 128, .height = slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    enc.setPipeline(s.hi6_down_coal_m1);
                    enc.setBuffer(dbuf, lv.down.data_off, 0);
                    enc.setBuffer(dbuf, lv.down.scale_off, 1);
                    enc.setBuffer(acts.buffer, acts.offset, 2);
                    enc.setBuffer(picks.buffer, picks.offset, 3);
                    enc.setBuffer(expert_out.buffer, expert_out.offset, 4);
                    enc.setBytes(std.mem.asBytes(&da), 5);
                    enc.dispatchGroups(.{ .width = (hidden + 31) / 32, .height = slots, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                } else if (is_hi6_coal) {
                    const ba: BucketArgs = .{ .slots = @intCast(slots), .experts = @intCast(c.experts), .tile_m = 8 };
                    enc.setPipeline(s.bucket_pipe);
                    enc.setBuffer(picks.buffer, picks.offset, 0);
                    enc.setBuffer(s.bucket_order, 0, 1);
                    enc.setBuffer(s.bucket_tiles, 0, 2);
                    enc.setBuffer(s.bucket_total, 0, 3);
                    enc.setBytes(std.mem.asBytes(&ba), 4);
                    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    const max_tiles = @min(slots, (slots / 8) + c.experts);
                    enc.setPipeline(s.hi6_gu_coal);
                    enc.setBuffer(gbuf, lv.gate.data_off, 0);
                    enc.setBuffer(gbuf, lv.gate.scale_off, 1);
                    enc.setBuffer(ubuf, lv.up.data_off, 2);
                    enc.setBuffer(ubuf, lv.up.scale_off, 3);
                    enc.setBuffer(s.xrot, 0, 4);
                    enc.setBuffer(s.bucket_order, 0, 5);
                    enc.setBuffer(s.bucket_tiles, 0, 6);
                    enc.setBuffer(s.bucket_total, 0, 7);
                    enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 8);
                    enc.setBuffer(acts.buffer, acts.offset, 9);
                    enc.setBytes(std.mem.asBytes(&ga), 10);
                    enc.dispatchGroups(.{ .width = inter / 128, .height = max_tiles, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(s.hi6_down_coal);
                    enc.setBuffer(dbuf, lv.down.data_off, 0);
                    enc.setBuffer(dbuf, lv.down.scale_off, 1);
                    enc.setBuffer(acts.buffer, acts.offset, 2);
                    enc.setBuffer(s.bucket_order, 0, 3);
                    enc.setBuffer(s.bucket_tiles, 0, 4);
                    enc.setBuffer(s.bucket_total, 0, 5);
                    enc.setBuffer(expert_out.buffer, expert_out.offset, 6);
                    enc.setBytes(std.mem.asBytes(&da), 7);
                    enc.dispatchGroups(.{ .width = (hidden + 31) / 32, .height = max_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                } else if (rows > 1 and c.experts <= 512) {
                    const ba: BucketArgs = .{ .slots = @intCast(slots), .experts = @intCast(c.experts), .tile_m = 8 };
                    enc.setPipeline(s.bucket_pipe);
                    enc.setBuffer(picks.buffer, picks.offset, 0);
                    enc.setBuffer(s.bucket_order, 0, 1);
                    enc.setBuffer(s.bucket_tiles, 0, 2);
                    enc.setBuffer(s.bucket_total, 0, 3);
                    enc.setBytes(std.mem.asBytes(&ba), 4);
                    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    const max_tiles = @min(slots, (slots / 8) + c.experts);
                    enc.setPipeline(s.moe_gu_grouped);
                    enc.setBuffer(gbuf, lv.gate.data_off, 0);
                    enc.setBuffer(gbuf, lv.gate.scale_off, 1);
                    enc.setBuffer(ubuf, lv.up.data_off, 2);
                    enc.setBuffer(ubuf, lv.up.scale_off, 3);
                    enc.setBuffer(s.xrot, 0, 4);
                    enc.setBuffer(s.bucket_order, 0, 5);
                    enc.setBuffer(s.bucket_tiles, 0, 6);
                    enc.setBuffer(s.bucket_total, 0, 7);
                    enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 8);
                    enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 9);
                    enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 10);
                    enc.setBuffer(acts.buffer, acts.offset, 11);
                    enc.setBytes(std.mem.asBytes(&ga), 12);
                    enc.dispatchGroups(.{ .width = inter / 128, .height = max_tiles, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(s.moe_down_grouped);
                    enc.setBuffer(dbuf, lv.down.data_off, 0);
                    enc.setBuffer(dbuf, lv.down.scale_off, 1);
                    enc.setBuffer(acts.buffer, acts.offset, 2);
                    enc.setBuffer(s.bucket_order, 0, 3);
                    enc.setBuffer(s.bucket_tiles, 0, 4);
                    enc.setBuffer(s.bucket_total, 0, 5);
                    enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 6);
                    enc.setBuffer(expert_out.buffer, expert_out.offset, 7);
                    enc.setBytes(std.mem.asBytes(&da), 8);
                    enc.dispatchGroups(.{ .width = hidden / 128, .height = max_tiles, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                } else {
                    enc.setPipeline(s.moe_gu);
                    enc.setBuffer(gbuf, lv.gate.data_off, 0);
                    enc.setBuffer(gbuf, lv.gate.scale_off, 1);
                    enc.setBuffer(ubuf, lv.up.data_off, 2);
                    enc.setBuffer(ubuf, lv.up.scale_off, 3);
                    enc.setBuffer(s.xrot, 0, 4);
                    enc.setBuffer(picks.buffer, picks.offset, 5);
                    enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 6);
                    enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 7);
                    enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 8);
                    enc.setBuffer(acts.buffer, acts.offset, 9);
                    enc.setBytes(std.mem.asBytes(&ga), 10);
                    enc.dispatchGroups(.{ .width = inter / 128, .height = slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(s.moe_down);
                    enc.setBuffer(dbuf, lv.down.data_off, 0);
                    enc.setBuffer(dbuf, lv.down.scale_off, 1);
                    enc.setBuffer(acts.buffer, acts.offset, 2);
                    enc.setBuffer(picks.buffer, picks.offset, 3);
                    enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 4);
                    enc.setBuffer(expert_out.buffer, expert_out.offset, 5);
                    enc.setBytes(std.mem.asBytes(&da), 6);
                    enc.dispatchGroups(.{ .width = hidden / 128, .height = slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                }
            }

            // 5. Weighted mix with shared expert (CVQ W2: 1x post-sum inverse-FWHT when SHARED_MOE_SEED is set)
            if (amortize_down_fwht) {
                const ma: MixInvFwhtArgs = .{
                    .rows = @intCast(rows),
                    .hidden = @intCast(hidden),
                    .topk = @intCast(top),
                };
                enc.setPipeline(s.mix_inv_fwht);
                enc.setBuffer(expert_out.buffer, expert_out.offset, 0);
                enc.setBuffer(weights.buffer, weights.offset, 1);
                enc.setBuffer(shared.buffer, shared.offset, 2);
                enc.setBuffer(shared_gate.buffer, shared_gate.offset, 3);
                enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 4);
                enc.setBuffer(y.buffer, y.offset, 5);
                enc.setBytes(std.mem.asBytes(&ma), 6);
                enc.dispatchGroups(.{ .width = hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                enc.setPipeline(s.mix);
                inline for (.{ expert_out, weights, shared, shared_gate, y }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
                enc.setBytes(std.mem.asBytes(&mix_args), 5);
                const m_grid = metal_experts.dispatch.mixGrid(x.width, rows);
                const m_tg = metal_experts.dispatch.mixThreads();
                enc.dispatchThreads(.{ .width = m_grid.width, .height = m_grid.height, .depth = m_grid.depth }, .{ .width = m_tg.width, .height = m_tg.height, .depth = m_tg.depth });
                enc.barrier();
            }
        }
    };
}
