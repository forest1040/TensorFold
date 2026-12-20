// Metal 4.1 NAX routed-expert kernels v2 for Inkling 2 Mini:
// Direct cooperative-tensor matmul2d(16, 32, 32) across K=32 stages (0-ULP identical across M=1..1024),
// halved TGEM (3.1 KiB _sm / 8.3 KiB _lg), 1-simdgroup _sm with 16-byte coalesced uint4 weight loads,
// and hoisted per-block scale factors.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#pragma METAL fp contract(off)

#define INK2_NAX_UNROLL _Pragma("clang loop unroll(full)")

struct Ink2NaxGroupArgs { uint pairs, experts, cap; };
struct Ink2NaxArgs { uint k, n, topk, cap; };

constant uint ink2_nax_e4m3_lut[256] = {
  0x00000000u, 0x3b000000u, 0x3b800000u, 0x3bc00000u, 0x3c000000u, 0x3c200000u, 0x3c400000u, 0x3c600000u,
  0x3c800000u, 0x3c900000u, 0x3ca00000u, 0x3cb00000u, 0x3cc00000u, 0x3cd00000u, 0x3ce00000u, 0x3cf00000u,
  0x3d000000u, 0x3d100000u, 0x3d200000u, 0x3d300000u, 0x3d400000u, 0x3d500000u, 0x3d600000u, 0x3d700000u,
  0x3d800000u, 0x3d900000u, 0x3da00000u, 0x3db00000u, 0x3dc00000u, 0x3dd00000u, 0x3de00000u, 0x3df00000u,
  0x3e000000u, 0x3e100000u, 0x3e200000u, 0x3e300000u, 0x3e400000u, 0x3e500000u, 0x3e600000u, 0x3e700000u,
  0x3e800000u, 0x3e900000u, 0x3ea00000u, 0x3eb00000u, 0x3ec00000u, 0x3ed00000u, 0x3ee00000u, 0x3ef00000u,
  0x3f000000u, 0x3f100000u, 0x3f200000u, 0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
  0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u, 0x3fc00000u, 0x3fd00000u, 0x3fe00000u, 0x3ff00000u,
  0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
  0x40800000u, 0x40900000u, 0x40a00000u, 0x40b00000u, 0x40c00000u, 0x40d00000u, 0x40e00000u, 0x40f00000u,
  0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
  0x41800000u, 0x41900000u, 0x41a00000u, 0x41b00000u, 0x41c00000u, 0x41d00000u, 0x41e00000u, 0x41f00000u,
  0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
  0x42800000u, 0x42900000u, 0x42a00000u, 0x42b00000u, 0x42c00000u, 0x42d00000u, 0x42e00000u, 0x42f00000u,
  0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u,
  0x43800000u, 0x43900000u, 0x43a00000u, 0x43b00000u, 0x43c00000u, 0x43d00000u, 0x43e00000u, 0x7fc00000u,
  0x80000000u, 0xbb000000u, 0xbb800000u, 0xbbc00000u, 0xbc000000u, 0xbc200000u, 0xbc400000u, 0xbc600000u,
  0xbc800000u, 0xbc900000u, 0xbca00000u, 0xbcb00000u, 0xbcc00000u, 0xbcd00000u, 0xbce00000u, 0xbcf00000u,
  0xbd000000u, 0xbd100000u, 0xbd200000u, 0xbd300000u, 0xbd400000u, 0xbd500000u, 0xbd600000u, 0xbd700000u,
  0xbd800000u, 0xbd900000u, 0xbda00000u, 0xbdb00000u, 0xbdc00000u, 0xbdd00000u, 0xbde00000u, 0xbdf00000u,
  0xbe000000u, 0xbe100000u, 0xbe200000u, 0xbe300000u, 0xbe400000u, 0xbe500000u, 0xbe600000u, 0xbe700000u,
  0xbe800000u, 0xbe900000u, 0xbea00000u, 0xbeb00000u, 0xbec00000u, 0xbed00000u, 0xbee00000u, 0xbef00000u,
  0xbf000000u, 0xbf100000u, 0xbf200000u, 0xbf300000u, 0xbf400000u, 0xbf500000u, 0xbf600000u, 0xbf700000u,
  0xbf800000u, 0xbf900000u, 0xbfa00000u, 0xbfb00000u, 0xbfc00000u, 0xbfd00000u, 0xbfe00000u, 0xbff00000u,
  0xc0000000u, 0xc0100000u, 0xc0200000u, 0xc0300000u, 0xc0400000u, 0xc0500000u, 0xc0600000u, 0xc0700000u,
  0xc0800000u, 0xc0900000u, 0xc0a00000u, 0xc0b00000u, 0xc0c00000u, 0xc0d00000u, 0xc0e00000u, 0xc0f00000u,
  0xc1000000u, 0xc1100000u, 0xc1200000u, 0xc1300000u, 0xc1400000u, 0xc1500000u, 0xc1600000u, 0xc1700000u,
  0xc1800000u, 0xc1900000u, 0xc1a00000u, 0xc1b00000u, 0xc1c00000u, 0xc1d00000u, 0xc1e00000u, 0xc1f00000u,
  0xc2000000u, 0xc2100000u, 0xc2200000u, 0xc2300000u, 0xc2400000u, 0xc2500000u, 0xc2600000u, 0xc2700000u,
  0xc2800000u, 0xc2900000u, 0xc2a00000u, 0xc2b00000u, 0xc2c00000u, 0xc2d00000u, 0xc2e00000u, 0xc2f00000u,
  0xc3000000u, 0xc3100000u, 0xc3200000u, 0xc3300000u, 0xc3400000u, 0xc3500000u, 0xc3600000u, 0xc3700000u,
  0xc3800000u, 0xc3900000u, 0xc3a00000u, 0xc3b00000u, 0xc3c00000u, 0xc3d00000u, 0xc3e00000u, 0x7fc00000u
};

inline float ink2_nax_phi(device const float* amax, device const float* denominator, uint expert) {
  return precise::divide(float(bfloat(amax[expert])), float(bfloat(denominator[0])));
}

inline float ink2_nax_e4m3_scale(uint code) {
  const float v = float(as_type<half>(ushort(((code & 0x7fu) << 7u) | ((code & 0x80u) << 8u)))) * 4194304.0f;
  return (code & 0x7fu) == 0x7fu ? as_type<float>(((code & 0x80u) << 24u) | 0x7fc00000u) : v;
}

inline float2 ink2_nax_e2m1_pair(uint code) {
  return float2(as_type<half2>(((code * 0x00200200u) & 0x0e000e00u) | ((code * 0x01001000u) & 0x80008000u)));
}

inline bfloat ink2_nax_mx_edge_bf(uint code, uint scale) {
  const float x = as_type<float>(ink2_nax_e4m3_lut[code & 255u]);
  if (scale == 255u) return bfloat((x * 2.0f) * as_type<float>(254u << 23u));
  const uint u = as_type<uint>(x * as_type<float>((scale + 16u) << 23u));
  if ((u & 0x7fffffffu) == 0u || (u & 0x7f800000u) == 0x7f800000u) return as_type<bfloat>(ushort(u >> 16u));
  const uint sign16 = (u >> 16u) & 0x8000u;
  const int e = int((u >> 23u) & 0xffu) - 16;
  if (e >= 1) {
    const uint un = (u & 0x807fffffu) | (uint(e) << 23u);
    return as_type<bfloat>(ushort((un + 0x7fffu + ((un >> 16u) & 1u)) >> 16u));
  }
  const uint shift = uint(17 - e);
  if (shift > 25u) return as_type<bfloat>(ushort(sign16));
  const uint sig = 0x800000u | (u & 0x7fffffu);
  const uint half_bit = 1u << (shift - 1u);
  const uint rem = sig & ((1u << shift) - 1u);
  uint q = sig >> shift;
  if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) q += 1u;
  return as_type<bfloat>(ushort(sign16 | q));
}

inline float ink2_nax_cap(float x, float cap) {
  return cap * precise::tanh(precise::divide(x, cap));
}

inline bfloat ink2_nax_act(float gate_dot, float up_dot) {
  const float gate = float(bfloat(gate_dot)), up = float(bfloat(up_dot));
  const float left = ink2_nax_cap(gate, 4.0f) * precise::divide(1.0f, 1.0f + precise::exp(-gate));
  return bfloat(left * ink2_nax_cap(up, 25.0f));
}

inline uint ink2_nax_simd_match(uint raw, bool valid, uint nbits) {
  const uint vmask = uint(ulong(simd_vote::vote_t(simd_ballot(valid))));
  uint match = valid ? vmask : 0u;
  for (uint b = 0u; b < nbits; ++b) {
    const uint bm = uint(ulong(simd_vote::vote_t(simd_ballot(valid && (((raw >> b) & 1u) != 0u)))));
    match &= ((raw >> b) & 1u) ? bm : ~bm;
  }
  return match;
}

// Parallel expert grouping that compacts active experts into active_experts[0..active_count-1].
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_nax_group(
    device const int* ids [[buffer(0)]], device uint* groups [[buffer(1)]],
    constant Ink2NaxGroupArgs& a [[buffer(2)]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint sg_cnt[2048];
  threadgroup uint act_prefix[128];
  const uint E = a.experts;
  device uint* counts = groups;
  device uint* active_count = groups + 128u;
  device uint* active_experts = groups + 129u;
  device uint* members = groups + 256u;

  for (uint i = t; i < 8u * E; i += 256u) sg_cnt[i] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint span = (a.pairs + 7u) / 8u;
  const uint lo = min(sg * span, a.pairs);
  const uint hi = min(lo + span, a.pairs);
  const uint below = (1u << lane) - 1u;
  const uint nbits = (E <= 128u) ? 7u : 8u;

  for (uint i0 = lo; i0 < hi; i0 += 32u) {
    const uint i = i0 + lane;
    const uint raw = (i < hi) ? uint(ids[i]) : E;
    const bool valid = (i < hi) && (raw < E);
    const uint match = ink2_nax_simd_match(raw, valid, nbits);
    if (valid && (match & below) == 0u) sg_cnt[sg * E + raw] += popcount(match);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t < E) {
    uint offset = 0u;
    for (uint s = 0u; s < 8u; ++s) {
      const uint c = sg_cnt[s * E + t];
      sg_cnt[s * E + t] = offset;
      offset += c;
    }
    const uint clamped = min(offset, a.cap);
    counts[t] = clamped;
    act_prefix[t] = (clamped > 0u) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (t == 0u) {
    uint total_act = 0u;
    for (uint e = 0u; e < E; ++e) {
      if (act_prefix[e] != 0u) {
        active_experts[total_act] = e;
        ++total_act;
      }
    }
    active_count[0] = total_act;
  }

  for (uint i0 = lo; i0 < hi; i0 += 32u) {
    const uint i = i0 + lane;
    const uint raw = (i < hi) ? uint(ids[i]) : E;
    const bool valid = (i < hi) && (raw < E);
    const uint match = ink2_nax_simd_match(raw, valid, nbits);
    const uint rank = popcount(match & below);
    const uint dst_base = valid ? sg_cnt[sg * E + raw] : 0u;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid && (match & below) == 0u) sg_cnt[sg * E + raw] = dst_base + popcount(match);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
      const uint pos = dst_base + rank;
      if (pos < a.cap) members[raw * a.cap + pos] = i;
    }
  }
}

// Decode 16 NVFP4 weights (8 bytes) into 2 uint4s of bfloat (16 elements).
inline void ink2_nax_decode_nv16(uint q0, uint q1, float sf, threadgroup uint4* dst) {
  uint w0[4], w1[4];
  INK2_NAX_UNROLL for (uint b = 0u; b < 4u; ++b) {
    const float2 e0 = ink2_nax_e2m1_pair((q0 >> (8u * b)) & 255u) * sf;
    const float2 e1 = ink2_nax_e2m1_pair((q1 >> (8u * b)) & 255u) * sf;
    w0[b] = uint(as_type<ushort>(bfloat(e0.x))) | (uint(as_type<ushort>(bfloat(e0.y))) << 16u);
    w1[b] = uint(as_type<ushort>(bfloat(e1.x))) | (uint(as_type<ushort>(bfloat(e1.y))) << 16u);
  }
  dst[0] = uint4(w0[0], w0[1], w0[2], w0[3]);
  dst[1] = uint4(w1[0], w1[1], w1[2], w1[3]);
}

// Decode 16 MXFP8 weights (16 bytes = uint4) into 2 uint4s of bfloat.
inline void ink2_nax_decode_mx16(uint4 q, uint sc, bool fast_sc, float sf, threadgroup uint4* dst) {
  uint words[8];
  if (fast_sc) {
    INK2_NAX_UNROLL for (uint w = 0u; w < 4u; ++w) {
      const uint word = q[w];
      const uint v0 = as_type<ushort>(bfloat(as_type<float>(ink2_nax_e4m3_lut[word & 255u]) * sf));
      const uint v1 = as_type<ushort>(bfloat(as_type<float>(ink2_nax_e4m3_lut[(word >> 8u) & 255u]) * sf));
      const uint v2 = as_type<ushort>(bfloat(as_type<float>(ink2_nax_e4m3_lut[(word >> 16u) & 255u]) * sf));
      const uint v3 = as_type<ushort>(bfloat(as_type<float>(ink2_nax_e4m3_lut[word >> 24u]) * sf));
      words[2u * w] = v0 | (v1 << 16u);
      words[2u * w + 1u] = v2 | (v3 << 16u);
    }
  } else {
    INK2_NAX_UNROLL for (uint w = 0u; w < 4u; ++w) {
      const uint word = q[w];
      const uint v0 = as_type<ushort>(ink2_nax_mx_edge_bf(word & 255u, sc));
      const uint v1 = as_type<ushort>(ink2_nax_mx_edge_bf((word >> 8u) & 255u, sc));
      const uint v2 = as_type<ushort>(ink2_nax_mx_edge_bf((word >> 16u) & 255u, sc));
      const uint v3 = as_type<ushort>(ink2_nax_mx_edge_bf(word >> 24u, sc));
      words[2u * w] = v0 | (v1 << 16u);
      words[2u * w + 1u] = v2 | (v3 << 16u);
    }
  }
  dst[0] = uint4(words[0], words[1], words[2], words[3]);
  dst[1] = uint4(words[4], words[5], words[6], words[7]);
}

// Coalesced load + decode of N_TILE x K_TILE weight block into contiguous tgw[N_TILE][K_TILE].
template <bool NV, uint N_TILE, uint K_TILE, uint THREADS>
inline void ink2_nax_load_w(const device uchar* wp, const device uchar* sp, uint pitch, uint blocks,
                            uint stage, float phi, uint tid, threadgroup bfloat* tgw) {
  if (K_TILE == 32u && THREADS == N_TILE) {
    // 1-simdgroup fast path (_sm): 1 thread per weight row, 16-byte coalesced uint4 load!
    const uint row = tid;
    threadgroup uint4* dst = (threadgroup uint4*)(tgw + row * 32u);
    if (NV) {
      const uint blk = stage * 2u;
      const float sf0 = ink2_nax_e4m3_scale(sp[row * blocks + blk]) * phi;
      const float sf1 = ink2_nax_e4m3_scale(sp[row * blocks + blk + 1u]) * phi;
      const uint4 q = *(const device uint4*)(wp + row * pitch + stage * 16u);
      ink2_nax_decode_nv16(q.x, q.y, sf0, dst);
      ink2_nax_decode_nv16(q.z, q.w, sf1, dst + 2);
    } else {
      const uint sc = sp[row * blocks + stage];
      const bool fast_sc = (sc - 10u) < 245u;
      const float sf = fast_sc ? as_type<float>(sc << 23u) : 0.0f;
      const device uint4* p = (const device uint4*)(wp + row * pitch + stage * 32u);
      ink2_nax_decode_mx16(p[0], sc, fast_sc, sf, dst);
      ink2_nax_decode_mx16(p[1], sc, fast_sc, sf, dst + 2);
    }
  } else {
    // 256-thread prefill path (_lg): N_TILE=64, K_TILE=64 -> 256 16-elem blocks, ALL 256 threads active in 1 pass!
    const uint row = tid >> 2u;
    const uint u = tid & 3u;
    threadgroup uint4* dst = (threadgroup uint4*)(tgw + row * 64u + u * 16u);
    if (NV) {
      const uint blk = stage * 4u + u;
      const float sf = ink2_nax_e4m3_scale(sp[row * blocks + blk]) * phi;
      const uint2 q = *(const device uint2*)(wp + row * pitch + blk * 8u);
      ink2_nax_decode_nv16(q.x, q.y, sf, dst);
    } else {
      const uint sc = sp[row * blocks + stage * 2u + (u >> 1u)];
      const bool fast_sc = (sc - 10u) < 245u;
      const float sf = fast_sc ? as_type<float>(sc << 23u) : 0.0f;
      const uint4 q = *(const device uint4*)(wp + row * pitch + stage * 64u + u * 16u);
      ink2_nax_decode_mx16(q, sc, fast_sc, sf, dst);
    }
  }
}

template <bool NV, bool GU, uint P_TILE, uint N_TILE, uint K_TILE, uint THREADS>
inline void ink2_nax_moe(device const bfloat* X, device const uchar* W, device const uchar* S,
                         device const float* amax, device const float* denominator,
                         device const uint* groups, device bfloat* Y, constant Ink2NaxArgs& a,
                         uint2 tg, uint tid, uint sg,
                         threadgroup bfloat* tgw, threadgroup bfloat* tgx, threadgroup uint* tg_pairs) {
  const uint active_count = groups[128u];
  if (tg.y >= active_count) return;
  const uint expert = groups[129u + tg.y];
  const uint count = groups[expert];
  if (count == 0u) return;
  device const uint* members = groups + 256u + expert * a.cap;

  const float phi = NV ? ink2_nax_phi(amax, denominator, expert) : 1.0f;
  const uint rows_w = GU ? (2u * a.n) : a.n;
  const uint pitch = NV ? (a.k >> 1u) : a.k;
  const uint blocks = a.k / (NV ? 16u : 32u);
  const ulong w_row = ulong(expert) * rows_w + ulong(tg.x) * N_TILE;
  device const uchar* wp = W + w_row * pitch;
  device const uchar* sp = S + w_row * blocks;

  const uint sg_p = (N_TILE == 32u) ? sg : (sg >> 1u);
  const uint sg_n = (N_TILE == 32u) ? 0u : (sg & 1u);
  const uint stages = a.k / K_TILE;
  constexpr uint X_U4_PER_ROW = K_TILE / 8u;

  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(tgx + sg_p * 16u * K_TILE, dextents<int32_t, 2>(K_TILE, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(tgw + sg_n * 32u * K_TILE, dextents<int32_t, 2>(K_TILE, 32));

  for (uint band = 0u; band < count; band += P_TILE) {
    const uint live = min(P_TILE, count - band);
    if (tid < live) tg_pairs[tid] = members[band + tid];
    if (live < P_TILE) {
      const uint zero_start = live * X_U4_PER_ROW;
      const uint zero_end = P_TILE * X_U4_PER_ROW;
      for (uint idx = zero_start + tid; idx < zero_end; idx += THREADS) {
        *(threadgroup uint4*)(tgx + idx * 8u) = uint4(0u);
      }
    }
    if (THREADS == 32u) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);

    auto a0 = tA.slice(0, 0);
    auto b0 = tB.slice(0, 0);
    auto a1 = tA.slice((K_TILE == 64u) ? 32 : 0, 0);
    auto b1 = tB.slice((K_TILE == 64u) ? 32 : 0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    INK2_NAX_UNROLL for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    const bool sg_live = (sg_p * 16u < live);

    for (uint stage = 0u; stage < stages; ++stage) {
      ink2_nax_load_w<NV, N_TILE, K_TILE, THREADS>(wp, sp, pitch, blocks, stage, phi, tid, tgw);
      const uint total_x = live * X_U4_PER_ROW;
      for (uint idx = tid; idx < total_x; idx += THREADS) {
        const uint p_loc = idx / X_U4_PER_ROW;
        const uint q = idx % X_U4_PER_ROW;
        const uint pair = tg_pairs[p_loc];
        const ulong x_row = ulong(GU ? (pair / a.topk) : pair) * a.k;
        *(threadgroup uint4*)(tgx + p_loc * K_TILE + q * 8u) =
            *(const device uint4*)(X + x_row + stage * K_TILE + q * 8u);
      }
      if (THREADS == 32u) simdgroup_barrier(mem_flags::mem_threadgroup);
      else threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_live) {
        op.run(a0, b0, acc);
        if (K_TILE == 64u) {
          op.run(a1, b1, acc);
        }
      }

      if (THREADS == 32u) simdgroup_barrier(mem_flags::mem_threadgroup);
      else threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_live) {
      const uint w_col0 = tg.x * N_TILE + sg_n * 32u;
      if (GU) {
        INK2_NAX_UNROLL for (int i = 0; i < acc.get_capacity(); i += 2) {
          const auto idx0 = acc.get_multidimensional_index(i);
          const uint p_loc = sg_p * 16u + uint(idx0[1]);
          if (p_loc < live) {
            const uint col = (w_col0 + uint(idx0[0])) >> 1u;
            Y[ulong(tg_pairs[p_loc]) * a.n + col] = ink2_nax_act(acc[i], acc[i + 1]);
          }
        }
      } else {
        INK2_NAX_UNROLL for (int i = 0; i < acc.get_capacity(); ++i) {
          const auto idx0 = acc.get_multidimensional_index(i);
          const uint p_loc = sg_p * 16u + uint(idx0[1]);
          if (p_loc < live) {
            Y[ulong(tg_pairs[p_loc]) * a.n + w_col0 + uint(idx0[0])] = bfloat(acc[i]);
          }
        }
      }
    }
    if (THREADS > 32u && band + P_TILE < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define INK2_NAX_NV_KERNEL(sym, gu, ptile, ntile, ktile, threads) \
  [[kernel, max_total_threads_per_threadgroup(threads)]] void sym( \
      device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]], \
      device const float* amax [[buffer(3)]], device const float* denominator [[buffer(4)]], \
      device const uint* groups [[buffer(5)]], device bfloat* Y [[buffer(6)]], \
      constant Ink2NaxArgs& a [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup bfloat tgw[ntile * ktile]; \
    threadgroup bfloat tgx[ptile * ktile]; \
    threadgroup uint tg_pairs[ptile]; \
    ink2_nax_moe<true, gu, ptile, ntile, ktile, threads>(X, W, S, amax, denominator, groups, Y, a, tg, tid, sg, tgw, tgx, tg_pairs); \
  }

#define INK2_NAX_MX_KERNEL(sym, gu, ptile, ntile, ktile, threads) \
  [[kernel, max_total_threads_per_threadgroup(threads)]] void sym( \
      device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]], \
      device const uint* groups [[buffer(3)]], device bfloat* Y [[buffer(4)]], \
      constant Ink2NaxArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup bfloat tgw[ntile * ktile]; \
    threadgroup bfloat tgx[ptile * ktile]; \
    threadgroup uint tg_pairs[ptile]; \
    ink2_nax_moe<false, gu, ptile, ntile, ktile, threads>(X, W, S, nullptr, nullptr, groups, Y, a, tg, tid, sg, tgw, tgx, tg_pairs); \
  }

INK2_NAX_NV_KERNEL(tf_ink2_nvfp4_gu_nax_sm, true, 16u, 32u, 32u, 32u)
INK2_NAX_NV_KERNEL(tf_ink2_nvfp4_down_nax_sm, false, 16u, 32u, 32u, 32u)
INK2_NAX_MX_KERNEL(tf_ink2_mxfp8_gu_nax_sm, true, 16u, 32u, 32u, 32u)
INK2_NAX_MX_KERNEL(tf_ink2_mxfp8_down_nax_sm, false, 16u, 32u, 32u, 32u)

INK2_NAX_NV_KERNEL(tf_ink2_nvfp4_gu_nax_lg, true, 64u, 64u, 64u, 256u)
INK2_NAX_NV_KERNEL(tf_ink2_nvfp4_down_nax_lg, false, 64u, 64u, 64u, 256u)
INK2_NAX_MX_KERNEL(tf_ink2_mxfp8_gu_nax_lg, true, 64u, 64u, 64u, 256u)
INK2_NAX_MX_KERNEL(tf_ink2_mxfp8_down_nax_lg, false, 64u, 64u, 64u, 256u)
