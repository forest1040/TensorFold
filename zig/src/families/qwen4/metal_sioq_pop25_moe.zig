//! Zero-copy mmap SiOQ v0.9.3 (SIOQ0001) Family T (`POP25`, `CPT-I8`, `CurveTQ` `ROT_NONE`) & `PRQ-I8`
//! routed MoE loader & Metal kernels for Qwen4.
//! Supports all quarter-step trellis rates (1.50..4.00 bpw, rate_q4 in {6..14, 16}), 12-bit/16-bit states,
//! per-layer heterogeneous rates/codecs, stateless 2.00 bpw PRQ-I8, and exact Qwen4 plain SwiGLU (silu(gate) * up).
const std = @import("std");
const cfg = @import("config.zig");
const arena = @import("arena.zig");
const moe_quant = @import("moe_quant.zig");
const metal_experts = @import("metal_experts.zig");

pub const filename = "moe_pop25.sioq";
pub const magic_bytes = "SIOQ0001";
pub const header_size: usize = 256;
pub const desc_size: usize = 256;
pub const tier_trellis_i8: u32 = 6;
pub const tier_prq_i8: u32 = 7;
pub const rotation_none: u32 = 0;
pub const rotation_h128: u32 = 1;
pub const scale_tile128_fp16: u32 = 1;
pub const scale_hi_row_f16: u32 = 11;
pub const codebook_cpt_i8: u32 = 1;
pub const codebook_pop25: u32 = 8;
pub const tflag_curvetq_norot: u8 = 1 << 3;

pub const TensorView = struct {
    data_off: usize,
    scale_off: usize,
    per_expert_data: usize,
    per_expert_scale: usize,
    tier: u32,
    codebook: u32,
    rotation: u32,
    tensor_flags: u8,
    rate_q4: u16,
    state_bits: u16,
    rot_seed_left: u64,
    rot_seed_right: u64,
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
    pad0: u32 = 0,
};

const metal_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct FwhtArgs { uint rows; uint hidden; uint use_rot; uint pad0; };
    \\struct GuArgs {
    \\  uint rows, hidden, inter, experts, topk;
    \\  uint rate_q4_gate, rate_q4_up, state_bits;
    \\  ulong per_expert_data_gate, per_expert_data_up;
    \\  uint per_expert_scale_gate, per_expert_scale_up;
    \\  uint tier_gate, tier_up, cb_gate, cb_up;
    \\  uint rot_l_gate, rot_l_up, rot_r_down, state_bits_up;
    \\};
    \\struct DownArgs {
    \\  uint rows, hidden, inter, experts, topk;
    \\  uint rate_q4, state_bits, tier;
    \\  ulong per_expert_data;
    \\  uint per_expert_scale, cb;
    \\  uint rot_l, pad0;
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
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
    \\        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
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
    \\        default: break;
    \\      }
    \\    } else if (s_bits == 16u) {
    \\      switch (nw) {
    \\        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
    \\        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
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
    \\  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul;
    \\  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul;
    \\  const device ushort* wg_prq_e = (const device ushort*)wg_e;
    \\  const device ushort* wu_prq_e = (const device ushort*)wu_e;
    \\  const device half* sg_base = S_gate + (ulong(eid) * ulong(a.per_expert_scale_gate)) / 2ul;
    \\  const device half* su_base = S_up   + (ulong(eid) * ulong(a.per_expert_scale_up)) / 2ul;
    \\  const device half* sg_e = sg_base + ulong(tr) * ulong(tc_cnt);
    \\  const device half* su_e = su_base + ulong(tr) * ulong(tc_cnt);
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
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        float dg = pop25_ring128_dot_tile(wg_e + sg_idx * sg_words_g, tg_x[k_half], nwg, a.state_bits, a.cb_gate, lane);
    \\        acc_g = fma(dg, float(sg_e[tc]), acc_g);
    \\      }
    \\      if (a.tier_up == 7u) {
    \\        acc_u += prq_i8_dot_tile(wu_prq_e + ulong(out_r) * prq_row_seeds + ulong(tc) * 16ul, tg_x[k_half]);
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        float du = pop25_ring128_dot_tile(wu_e + sg_idx * sg_words_u, tg_x[k_half], nwu, a.state_bits_up, a.cb_up, lane);
    \\        acc_u = fma(du, float(su_e[tc]), acc_u);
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
    \\    if (a.tier_gate == 7u) {
    \\      const device half* srg = sg_base + ulong(r0);
    \\      gv.x *= float(srg[lane +  0u]);
    \\      gv.y *= float(srg[lane + 32u]);
    \\      gv.z *= float(srg[lane + 64u]);
    \\      gv.w *= float(srg[lane + 96u]);
    \\    }
    \\    if (a.tier_up == 7u) {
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
    \\  const device half* sd_base = S_down + (ulong(eid) * ulong(a.per_expert_scale)) / 2ul;
    \\  const device half* sd_e = sd_base + ulong(tr) * ulong(tc_cnt);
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
    \\      } else {
    \\        const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    \\        float d = pop25_ring128_dot_tile(wd_e + sg_idx * sg_words, tg_x[k_half], nw, a.state_bits, a.cb, lane);
    \\        acc = fma(d, float(sd_e[tc]), acc);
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
    \\    if (a.tier == 7u) {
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

pub fn hasFile(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, filename }) catch return false;
    defer a.free(path);
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

pub fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, max_rows: usize, p: *cfg.Problem) !usize {
    try moe_quant.geometry(c);
    if ((c.hidden & 127) != 0 or (c.intermediate & 127) != 0) return p.reject("POP25 requires hidden/intermediate % 128 == 0");
    const path = try std.fs.path.join(a, &.{ dir, filename });
    defer a.free(path);
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| return moe_quant.fileError(p, filename, err);
    const per_layer_floats = c.hidden * 2 + c.intermediate * 3;
    const signs_b = try std.math.mul(usize, c.layers, try std.math.mul(usize, per_layer_floats, 4));
    const xrot_b = try std.math.mul(usize, @max(max_rows, 128), try std.math.mul(usize, c.hidden, 2));
    return std.math.add(usize, @intCast(st.size), try std.math.add(usize, signs_b, xrot_b));
}

pub fn Experts(comptime M: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        mapped: M.MappedFile,
        buf: M.Buffer,
        signs_buf: M.Buffer,
        xrot: M.Buffer,
        xrot_max_rows: usize,
        route: M.Pipeline,
        mix: M.Pipeline,
        fwht_x: M.Pipeline,
        moe_gu: M.Pipeline,
        moe_down: M.Pipeline,
        layers: []LayerViews,

        pub fn load(a: std.mem.Allocator, dir: []const u8, g: anytype, max_rows: usize, p: *cfg.Problem) !Self {
            const c = g.c;
            try moe_quant.geometry(c);
            if ((c.hidden & 127) != 0 or (c.intermediate & 127) != 0) return p.reject("POP25 requires hidden/intermediate % 128 == 0");
            const device = g.backend.device;

            const path = try std.fs.path.join(a, &.{ dir, filename });
            defer a.free(path);
            const zpath = try a.allocSentinel(u8, path.len, 0);
            defer a.free(zpath);
            @memcpy(zpath, path);

            const mapped = M.MappedFile.open(zpath) catch |err| return moe_quant.fileError(p, filename, err);
            errdefer mapped.deinit();
            if (mapped.size < header_size) return p.reject(filename);
            const raw = mapped.bytes[0..mapped.size];
            if (!std.mem.eql(u8, raw[0..8], magic_bytes)) return p.reject(filename);
            const ver_major = readU16(raw, 8);
            const hdr_bytes = readU32(raw, 12);
            const tensor_count = readU32(raw, 28);
            const table_off = readU64(raw, 40);
            const payload_off = readU64(raw, 48);
            const payload_bytes = readU64(raw, 56);
            const hdr_crc = readU32(raw, 68);
            if (ver_major < 7 or ver_major > 9 or hdr_bytes != header_size) return p.reject(filename);
            if (headerCrc32c(raw[0..header_size]) != hdr_crc) return p.reject(filename);
            const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return p.reject(filename);
            if (table_off + table_bytes > mapped.size or payload_off + payload_bytes > mapped.size) return p.reject(filename);

            _ = mapped.touchResident(.{});

            const layers = try a.alloc(LayerViews, c.layers);
            errdefer a.free(layers);
            const seen = try a.alloc([3]bool, c.layers);
            defer a.free(seen);
            @memset(seen, .{ false, false, false });

            for (0..tensor_count) |i| {
                const d_off: usize = @intCast(table_off + i * desc_size);
                const desc = raw[d_off..][0..desc_size];
                const name = descName(desc);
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

                const is_trellis = (tier == tier_trellis_i8);
                const is_prq = (tier == tier_prq_i8);
                if (!is_trellis and !is_prq) return p.reject(name);
                if (rotation != rotation_h128 and rotation != rotation_none) return p.reject(name);
                if (is_trellis) {
                    if (scale_mode != scale_tile128_fp16) return p.reject(name);
                    if (codebook != codebook_pop25 and codebook != codebook_cpt_i8) return p.reject(name);
                    if (state_bits != 12 and state_bits != 16) return p.reject(name);
                } else {
                    if (scale_mode != scale_hi_row_f16) return p.reject(name);
                }
                if (n_exp != c.experts) return p.reject(name);
                if (data_off + data_bytes > mapped.size or scale_off + scale_bytes > mapped.size) return p.reject(name);
                if ((data_off & 15) != 0 or (scale_off & 15) != 0) return p.reject(name);

                const marker = "layers.";
                const pos = std.mem.indexOf(u8, name, marker) orelse continue;
                const rest = name[pos + marker.len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
                const l_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
                if (l_idx >= c.layers) continue;
                const suffix = rest[dot + 1 ..];

                const slot: usize = if (std.mem.eql(u8, suffix, "mlp.experts.w_gate"))
                    0
                else if (std.mem.eql(u8, suffix, "mlp.experts.w_up"))
                    1
                else if (std.mem.eql(u8, suffix, "mlp.experts.w_down"))
                    2
                else
                    continue;

                const want_r: usize = if (slot == 2) c.hidden else c.intermediate;
                const want_c: usize = if (slot == 2) c.intermediate else c.hidden;
                if (rows_u32 != want_r and rows_u32 != want_r * c.experts) return p.reject(name);
                if (cols_u32 != want_c) return p.reject(name);

                const per_e_data = if (is_prq)
                    want_r * (want_c / 8) * 2
                else
                    (want_r / 32) * (want_c / 128) * (@as(usize, rate_q4) * 128);
                const per_e_scale = if (is_prq)
                    want_r * 2
                else
                    (want_r / 128) * (want_c / 128) * 2;
                if (data_bytes != per_e_data * c.experts or scale_bytes != per_e_scale * c.experts) return p.reject(name);

                const tv: TensorView = .{
                    .data_off = @intCast(data_off),
                    .scale_off = @intCast(scale_off),
                    .per_expert_data = per_e_data,
                    .per_expert_scale = per_e_scale,
                    .tier = tier,
                    .codebook = codebook,
                    .rotation = rotation,
                    .tensor_flags = tensor_flags,
                    .rate_q4 = if (is_prq and rate_q4 == 0) 8 else rate_q4,
                    .state_bits = state_bits,
                    .rot_seed_left = seed_l,
                    .rot_seed_right = seed_r,
                };
                switch (slot) {
                    0 => layers[l_idx].gate = tv,
                    1 => layers[l_idx].up = tv,
                    2 => layers[l_idx].down = tv,
                    else => unreachable,
                }
                seen[l_idx][slot] = true;
            }

            const per_layer_floats = c.hidden * 2 + c.intermediate * 3;
            const signs_bytes = c.layers * per_layer_floats * @sizeOf(f32);
            const signs_buf = try device.buffer(signs_bytes, M.ResourceOptions.shared);
            errdefer signs_buf.deinit();
            const signs_ptr: [*]f32 = @ptrCast(@alignCast(signs_buf.contents()));

            for (0..c.layers) |li| {
                if (!seen[li][0] or !seen[li][1] or !seen[li][2]) return p.reject(filename);
                const gate_rot = hasRotation(layers[li].gate);
                const up_rot = hasRotation(layers[li].up);
                const down_rot = hasRotation(layers[li].down);
                if (gate_rot != up_rot) return p.reject(filename);
                if (gate_rot and layers[li].gate.rot_seed_right != layers[li].up.rot_seed_right) return p.reject(filename);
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

            const buf = try device.bufferNoCopy(mapped.bytes.ptr, mapped.bytes.len, M.ResourceOptions.shared);
            errdefer buf.deinit();

            const xrot_rows = @max(max_rows, 128);
            const xrot = try device.buffer(xrot_rows * c.hidden * 2, M.ResourceOptions.private);
            errdefer xrot.deinit();

            const rlib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer rlib.deinit();
            const route = try M.Pipeline.init(device, rlib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, rlib, "q4_mix", false);
            errdefer mix.deinit();
            if (route.maxThreads() < metal_experts.dispatch.routeThreads().width or mix.maxThreads() < metal_experts.dispatch.mixThreads().width)
                return error.Qwen4RouteThreadLimit;

            const plib = try M.Library.fromSource(device, metal_source, .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise });
            defer plib.deinit();
            const fwht_x = try M.Pipeline.init(device, plib, "q4_pop25_fwht_x", false);
            errdefer fwht_x.deinit();
            const moe_gu = try M.Pipeline.init(device, plib, "q4_pop25_moe_gu", false);
            errdefer moe_gu.deinit();
            const moe_down = try M.Pipeline.init(device, plib, "q4_pop25_moe_down", false);
            errdefer moe_down.deinit();

            std.log.info("qwen4 sioq-pop25: zero-copy mmap {d:.2} GiB ({d} layers, L0={d:.2}bpw, L{d}={d:.2}bpw)", .{
                @as(f64, @floatFromInt(mapped.bytes.len)) / (1024.0 * 1024.0 * 1024.0),
                c.layers,
                @as(f64, @floatFromInt(layers[0].gate.rate_q4)) / 4.0,
                c.layers - 1,
                @as(f64, @floatFromInt(layers[c.layers - 1].gate.rate_q4)) / 4.0,
            });

            return .{
                .a = a,
                .mapped = mapped,
                .buf = buf,
                .signs_buf = signs_buf,
                .xrot = xrot,
                .xrot_max_rows = xrot_rows,
                .route = route,
                .mix = mix,
                .fwht_x = fwht_x,
                .moe_gu = moe_gu,
                .moe_down = moe_down,
                .layers = layers,
            };
        }

        pub fn deinit(s: *Self) void {
            s.moe_down.deinit();
            s.moe_gu.deinit();
            s.fwht_x.deinit();
            s.mix.deinit();
            s.route.deinit();
            s.xrot.deinit();
            s.signs_buf.deinit();
            s.buf.deinit();
            s.mapped.deinit();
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

            // 3. Fused POP25/CPT-I8/PRQ-I8 gate + up -> optional inv-FWHT-128 -> plain SwiGLU -> optional fwd-FWHT-128 -> acts (FP16)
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
            };
            enc.setPipeline(s.moe_gu);
            enc.setBuffer(s.buf, lv.gate.data_off, 0);
            enc.setBuffer(s.buf, lv.gate.scale_off, 1);
            enc.setBuffer(s.buf, lv.up.data_off, 2);
            enc.setBuffer(s.buf, lv.up.scale_off, 3);
            enc.setBuffer(s.xrot, 0, 4);
            enc.setBuffer(picks.buffer, picks.offset, 5);
            enc.setBuffer(s.signs_buf, lv.signs_l_gate_off, 6);
            enc.setBuffer(s.signs_buf, lv.signs_l_up_off, 7);
            enc.setBuffer(s.signs_buf, lv.signs_r_down_off, 8);
            enc.setBuffer(acts.buffer, acts.offset, 9);
            enc.setBytes(std.mem.asBytes(&ga), 10);
            enc.dispatchGroups(.{ .width = inter / 128, .height = slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            // 4. Fused POP25/CPT-I8/PRQ-I8 down -> optional inv-FWHT-128 -> BF16 expert_out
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
                .rot_l = if (lv.down.tier == tier_trellis_i8 and down_rot) 1 else 0,
            };
            enc.setPipeline(s.moe_down);
            enc.setBuffer(s.buf, lv.down.data_off, 0);
            enc.setBuffer(s.buf, lv.down.scale_off, 1);
            enc.setBuffer(acts.buffer, acts.offset, 2);
            enc.setBuffer(picks.buffer, picks.offset, 3);
            enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 4);
            enc.setBuffer(expert_out.buffer, expert_out.offset, 5);
            enc.setBytes(std.mem.asBytes(&da), 6);
            enc.dispatchGroups(.{ .width = hidden / 128, .height = slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            // 5. Weighted mix with shared expert
            enc.setPipeline(s.mix);
            inline for (.{ expert_out, weights, shared, shared_gate, y }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&mix_args), 5);
            const m_grid = metal_experts.dispatch.mixGrid(x.width, rows);
            const m_tg = metal_experts.dispatch.mixThreads();
            enc.dispatchThreads(.{ .width = m_grid.width, .height = m_grid.height, .depth = m_grid.depth }, .{ .width = m_tg.width, .height = m_tg.height, .depth = m_tg.depth });
            enc.barrier();
        }
    };
}
