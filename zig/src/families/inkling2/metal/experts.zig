//! Real Metal dispatch for Inkling 2 Mini's M3 NVFP4/MXFP8 routed experts.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_metal");
const plan = @import("experts_plan.zig");
const unit_sums = @import("unit_sums.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Format = plan.Format;
pub const Call = plan.Call;
pub const Operation = enum {
    nvfp4_gu,
    nvfp4_down,
    mxfp8_gu,
    mxfp8_down,
    nvfp4_quantize,
    mxfp8_quantize,
    combine,
    expert_group,
    nvfp4_gu_grouped,
    nvfp4_down_grouped,
    mxfp8_gu_grouped,
    mxfp8_down_grouped,
};

pub const function_names = [_][:0]const u8{
    "tf_ink2_nvfp4_gu",
    "tf_ink2_nvfp4_down",
    "tf_ink2_mxfp8_gu",
    "tf_ink2_mxfp8_down",
    "tf_ink2_nvfp4_quantize",
    "tf_ink2_mxfp8_quantize",
    "tf_ink2_combine",
    "tf_ink2_expert_group",
    "tf_ink2_nvfp4_gu_grouped",
    "tf_ink2_nvfp4_down_grouped",
    "tf_ink2_mxfp8_gu_grouped",
    "tf_ink2_mxfp8_down_grouped",
};

/// The grouping launch, then gate-up and down for each format, on simdgroup matrices.
const mma_names = [_][:0]const u8{ "tf_ink2_mma_group", "tf_ink2_nvfp4_gu_mma", "tf_ink2_nvfp4_down_mma", "tf_ink2_mxfp8_gu_mma", "tf_ink2_mxfp8_down_mma" };
const nax_names = [_][:0]const u8{
    "tf_ink2_nax_group",
    "tf_ink2_nvfp4_gu_nax_sm",
    "tf_ink2_nvfp4_down_nax_sm",
    "tf_ink2_mxfp8_gu_nax_sm",
    "tf_ink2_mxfp8_down_nax_sm",
    "tf_ink2_nvfp4_gu_nax_lg",
    "tf_ink2_nvfp4_down_nax_lg",
    "tf_ink2_mxfp8_gu_nax_lg",
    "tf_ink2_mxfp8_down_nax_lg",
};
const small_nax_names = [_][:0]const u8{
    "tf_ink2_nax_compact",
    "tf_ink2_nvfp4_gu_nax_16",
    "tf_ink2_nvfp4_down_nax_16",
    "tf_ink2_mxfp8_gu_nax_16",
    "tf_ink2_mxfp8_down_nax_16",
    "tf_ink2_nvfp4_gu_nax_32",
    "tf_ink2_nvfp4_down_nax_32",
    "tf_ink2_mxfp8_gu_nax_32",
    "tf_ink2_mxfp8_down_nax_32",
};
/// The weight rows a simdgroup-matrix threadgroup takes.
const mma_tile_rows = 64;
/// The route pairs one expert may take: a chunk's rows, each of which names an expert once.
pub const mma_cap: u32 = 1024;
/// A chunk of at least this many rows takes the simdgroup-matrix kernels (fallback when NAX is absent).
pub const mma_rows: u32 = 2;
pub const max_grouped_rows: u32 = plan.max_grouped_rows;

const experts_nax_source =
    \\#include <metal_stdlib>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\struct Ink2NaxGroupArgs { uint experts; };
    \\struct Ink2NaxArgs { uint k, n, topk, cap; };
    \\inline float ink2_nax_phi(device const float* amax, device const float* denominator, uint expert) {
    \\  return precise::divide(float(bfloat(amax[expert])), float(bfloat(denominator[0])));
    \\}
    \\inline float ink2_nax_e4m3(uint b) {
    \\  const float v = float(as_type<half>(ushort(((b & 0x7fu) << 7) | ((b & 0x80u) << 8)))) * 256.0f;
    \\  return (b & 0x7fu) == 0x7fu ? as_type<float>(((b & 0x80u) << 24) | 0x7fc00000u) : v;
    \\}
    \\inline float2 ink2_nax_e2m1_pair(uint code) {
    \\  return float2(as_type<half2>(((code * 0x00200200u) & 0x0e000e00u) | ((code * 0x01001000u) & 0x80008000u)));
    \\}
    \\inline bfloat ink2_nax_mx_bf(uint code, uint scale) {
    \\  if ((code & 0x7fu) == 0x7fu) return as_type<bfloat>(ushort(((code & 0x80u) << 8) | 0x7fc0u));
    \\  const float x = ink2_nax_e4m3(code);
    \\  if (scale == 255u) return bfloat((x * 2.0f) * as_type<float>(254u << 23u));
    \\  if (scale >= 10u) return bfloat(x * as_type<float>(scale << 23u));
    \\  const uint u = as_type<uint>(x * as_type<float>((scale + 16u) << 23u));
    \\  if ((u & 0x7fffffffu) == 0u || (u & 0x7f800000u) == 0x7f800000u) return as_type<bfloat>(ushort(u >> 16u));
    \\  const uint sign16 = (u >> 16u) & 0x8000u;
    \\  const int e = int((u >> 23u) & 0xffu) - 16;
    \\  if (e >= 1) {
    \\    const uint un = (u & 0x807fffffu) | (uint(e) << 23u);
    \\    return as_type<bfloat>(ushort((un + 0x7fffu + ((un >> 16u) & 1u)) >> 16u));
    \\  }
    \\  const uint shift = uint(17 - e);
    \\  if (shift > 25u) return as_type<bfloat>(ushort(sign16));
    \\  const uint sig = 0x800000u | (u & 0x7fffffu);
    \\  const uint half_bit = 1u << (shift - 1u);
    \\  const uint rem = sig & ((1u << shift) - 1u);
    \\  uint q = sig >> shift;
    \\  if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) q += 1u;
    \\  return as_type<bfloat>(ushort(sign16 | q));
    \\}
    \\inline float ink2_nax_cap(float x, float cap) {
    \\  return cap * precise::tanh(precise::divide(x, cap));
    \\}
    \\inline bfloat ink2_nax_act(float gate_dot, float up_dot) {
    \\  const float gate = float(bfloat(gate_dot)), up = float(bfloat(up_dot));
    \\  const float left = ink2_nax_cap(gate, 4.0f) * precise::divide(1.0f, 1.0f + precise::exp(-gate));
    \\  return bfloat(left * ink2_nax_cap(up, 25.0f));
    \\}
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_nax_compact(
    \\    device const uint* counts [[buffer(0)]], device uint* active [[buffer(1)]],
    \\    constant Ink2NaxGroupArgs& a [[buffer(2)]], uint t [[thread_index_in_threadgroup]]) {
    \\  threadgroup atomic_uint n_act;
    \\  if (t == 0u) atomic_store_explicit(&n_act, 0u, memory_order_relaxed);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint e = t; e < a.experts; e += 256u) {
    \\    if (counts[e] > 0u) {
    \\      const uint pos = atomic_fetch_add_explicit(&n_act, 1u, memory_order_relaxed);
    \\      active[1u + pos] = e;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (t == 0u) active[0] = atomic_load_explicit(&n_act, memory_order_relaxed);
    \\}
    \\struct Ink2NaxRaw { uint code; uint4 q; };
    \\inline uint ink2_nax_row(uint i) { return i >> 2u; }
    \\inline uint ink2_nax_unit(uint i) { return i & 3u; }
    \\template <bool NV>
    \\inline Ink2NaxRaw ink2_nax_load(const device uchar* wp, const device uchar* sp, uint pitch, uint blocks, uint stage, uint i) {
    \\  Ink2NaxRaw raw = {0u, uint4(0u)};
    \\  const uint row = ink2_nax_row(i), u = ink2_nax_unit(i);
    \\  if (NV) {
    \\    const uint block = 4u * stage + u;
    \\    raw.code = sp[row * blocks + block];
    \\    const device uint* p = (const device uint*)(wp + row * pitch + block * 8u);
    \\    raw.q = uint4(p[0], p[1], 0u, 0u);
    \\  } else {
    \\    raw.code = sp[row * blocks + 2u * stage + (u >> 1u)];
    \\    raw.q = *(const device uint4*)(wp + row * pitch + stage * 64u + u * 16u);
    \\  }
    \\  return raw;
    \\}
    \\template <bool NV>
    \\inline void ink2_nax_decode(Ink2NaxRaw raw, float phi, uint i, threadgroup bfloat* tgw) {
    \\  const uint row = ink2_nax_row(i), u = ink2_nax_unit(i);
    \\  threadgroup uint* dst = (threadgroup uint*)(tgw + row * 64u + u * 16u);
    \\  uint words[8];
    \\  if (NV) {
    \\    const float sc = ink2_nax_e4m3(raw.code) * 16384.0f;
    \\    for (uint w = 0u; w < 2u; ++w) {
    \\      for (uint b = 0u; b < 4u; ++b) {
    \\        const float2 e = ink2_nax_e2m1_pair((raw.q[w] >> (8u * b)) & 255u);
    \\        const uint lo = as_type<ushort>(bfloat((e.x * sc) * phi));
    \\        const uint hi = as_type<ushort>(bfloat((e.y * sc) * phi));
    \\        words[4u * w + b] = lo | (hi << 16u);
    \\      }
    \\    }
    \\  } else {
    \\    for (uint w = 0u; w < 4u; ++w) {
    \\      const uint word = raw.q[w];
    \\      const uint v0 = as_type<ushort>(ink2_nax_mx_bf(word & 255u, raw.code));
    \\      const uint v1 = as_type<ushort>(ink2_nax_mx_bf((word >> 8u) & 255u, raw.code));
    \\      const uint v2 = as_type<ushort>(ink2_nax_mx_bf((word >> 16u) & 255u, raw.code));
    \\      const uint v3 = as_type<ushort>(ink2_nax_mx_bf(word >> 24u, raw.code));
    \\      words[2u * w] = v0 | (v1 << 16u);
    \\      words[2u * w + 1u] = v2 | (v3 << 16u);
    \\    }
    \\  }
    \\  *(threadgroup uint4*)dst = uint4(words[0], words[1], words[2], words[3]);
    \\  *(threadgroup uint4*)(dst + 4u) = uint4(words[4], words[5], words[6], words[7]);
    \\}
    \\template <uint TILE_M>
    \\union Ink2NaxTg {
    \\  bfloat tgw[64u * 64u];
    \\  float  out[TILE_M * 64u];
    \\};
    \\template <bool NV, bool GU, uint TILE_M>
    \\inline void ink2_nax_run(
    \\    device const bfloat* X, device const uchar* W, device const uchar* S, float phi,
    \\    device const uint* counts, device const uint* members, device const uint* active,
    \\    device bfloat* Y, constant Ink2NaxArgs& a, uint2 tg, uint t,
    \\    threadgroup Ink2NaxTg<TILE_M>& buf, threadgroup bfloat* tgx, threadgroup uint* sm_pairs) {
    \\  if (tg.y >= active[0]) return;
    \\  const uint expert = active[1u + tg.y];
    \\  const uint count = counts[expert];
    \\  if (count == 0u) return;
    \\  const uint rows_w = GU ? 2u * a.n : a.n;
    \\  const uint pitch = NV ? (a.k >> 1u) : a.k;
    \\  const uint blocks = a.k / (NV ? 16u : 32u);
    \\  const ulong w_row = ulong(expert) * rows_w + ulong(tg.x) * 64u;
    \\  device const uchar* wp = W + w_row * pitch;
    \\  device const uchar* sp = S + w_row * blocks;
    \\  const uint stages = a.k >> 6u;
    \\  constexpr auto mdesc = matmul2d_descriptor(int(TILE_M), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<mdesc, execution_simdgroups<8>> op;
    \\  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(tgx, dextents<int32_t, 2>(64, int32_t(TILE_M)));
    \\  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tB(buf.tgw, dextents<int32_t, 2>(64, 64));
    \\  const uint xp = t % TILE_M;
    \\  const uint xo = t / TILE_M;
    \\  for (uint band = 0u; band < count; band += TILE_M) {
    \\    const uint live = min(TILE_M, count - band);
    \\    if (t < live) sm_pairs[t] = members[expert * a.cap + band + t];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint my_pair = (xp < live) ? sm_pairs[xp] : 0u;
    \\    const device bfloat* xrow = X + ulong(GU ? (my_pair / a.topk) : my_pair) * a.k;
    \\    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    \\    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    \\    Ink2NaxRaw raw = ink2_nax_load<NV>(wp, sp, pitch, blocks, 0u, t);
    \\    uint4 xq32 = (TILE_M == 32u && xp < live) ? *(const device uint4*)(xrow + xo * 8u) : uint4(0u);
    \\    uint2 xq16 = (TILE_M == 16u && xp < live) ? *(const device uint2*)(xrow + xo * 4u) : uint2(0u);
    \\    for (uint stage = 0u; stage < stages; ++stage) {
    \\      ink2_nax_decode<NV>(raw, phi, t, buf.tgw);
    \\      if (TILE_M == 32u) {
    \\        *(threadgroup uint4*)(tgx + xp * 64u + xo * 8u) = xq32;
    \\      } else {
    \\        *(threadgroup uint2*)(tgx + xp * 64u + xo * 4u) = xq16;
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (stage + 1u < stages) {
    \\        raw = ink2_nax_load<NV>(wp, sp, pitch, blocks, stage + 1u, t);
    \\        if (TILE_M == 32u) xq32 = (xp < live) ? *(const device uint4*)(xrow + (stage + 1u) * 64u + xo * 8u) : uint4(0u);
    \\        else xq16 = (xp < live) ? *(const device uint2*)(xrow + (stage + 1u) * 64u + xo * 4u) : uint2(0u);
    \\      }
    \\      op.run(tA, tB, acc);
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(buf.out, dextents<int32_t, 2>(64, int32_t(TILE_M)));
    \\    acc.store(tOut);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (GU) {
    \\      const uint col0 = tg.x * 32u;
    \\      for (uint idx = t; idx < live * 32u; idx += 256u) {
    \\        const uint m = idx >> 5u, c = idx & 31u;
    \\        const float g = buf.out[m * 64u + 2u * c];
    \\        const float u = buf.out[m * 64u + 2u * c + 1u];
    \\        Y[ulong(sm_pairs[m]) * a.n + col0 + c] = ink2_nax_act(g, u);
    \\      }
    \\    } else {
    \\      const uint col0 = tg.x * 64u;
    \\      for (uint idx = t; idx < live * 64u; idx += 256u) {
    \\        const uint m = idx >> 6u, c = idx & 63u;
    \\        Y[ulong(sm_pairs[m]) * a.n + col0 + c] = bfloat(buf.out[m * 64u + c]);
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\#define INK2_NAX_NV(sym, gu, tm) \
    \\  [[kernel, max_total_threads_per_threadgroup(256)]] void sym( \
    \\      device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]], \
    \\      device const float* amax [[buffer(3)]], device const float* denominator [[buffer(4)]], \
    \\      device const uint* counts [[buffer(5)]], device const uint* members [[buffer(6)]], device const uint* active [[buffer(7)]], \
    \\      device bfloat* Y [[buffer(8)]], constant Ink2NaxArgs& a [[buffer(9)]], \
    \\      uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) { \
    \\    threadgroup Ink2NaxTg<tm> buf; \
    \\    threadgroup bfloat tgx[tm * 64u]; \
    \\    threadgroup uint sm_pairs[tm]; \
    \\    const float phi = (tg.y < active[0]) ? ink2_nax_phi(amax, denominator, active[1u + tg.y]) : 0.0f; \
    \\    ink2_nax_run<true, gu, tm>(X, W, S, phi, counts, members, active, Y, a, tg, t, buf, tgx, sm_pairs); \
    \\  }
    \\#define INK2_NAX_MX(sym, gu, tm) \
    \\  [[kernel, max_total_threads_per_threadgroup(256)]] void sym( \
    \\      device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]], \
    \\      device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]], device const uint* active [[buffer(5)]], \
    \\      device bfloat* Y [[buffer(6)]], constant Ink2NaxArgs& a [[buffer(7)]], \
    \\      uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) { \
    \\    threadgroup Ink2NaxTg<tm> buf; \
    \\    threadgroup bfloat tgx[tm * 64u]; \
    \\    threadgroup uint sm_pairs[tm]; \
    \\    ink2_nax_run<false, gu, tm>(X, W, S, 1.0f, counts, members, active, Y, a, tg, t, buf, tgx, sm_pairs); \
    \\  }
    \\INK2_NAX_NV(tf_ink2_nvfp4_gu_nax_16, true, 16u)
    \\INK2_NAX_NV(tf_ink2_nvfp4_down_nax_16, false, 16u)
    \\INK2_NAX_MX(tf_ink2_mxfp8_gu_nax_16, true, 16u)
    \\INK2_NAX_MX(tf_ink2_mxfp8_down_nax_16, false, 16u)
    \\INK2_NAX_NV(tf_ink2_nvfp4_gu_nax_32, true, 32u)
    \\INK2_NAX_NV(tf_ink2_nvfp4_down_nax_32, false, 32u)
    \\INK2_NAX_MX(tf_ink2_mxfp8_gu_nax_32, true, 32u)
    \\INK2_NAX_MX(tf_ink2_mxfp8_down_nax_32, false, 32u)
;

const MmaGroupArgs = extern struct { pairs: u32, experts: u32, cap: u32 };
const MmaArgs = extern struct { k: u32, n: u32, topk: u32, cap: u32 };
pub const Globals = struct { amax: Ref, denominator: Ref };

/// The columns the units kernels read a row: experts_units.metal's INK2_GU_K and INK2_DOWN_K.
const units_gu_k = 2304;
const units_down_k = 1152;
const units_names = [_][:0]const u8{ "tf_ink2_nvfp4_gu_units", "tf_ink2_nvfp4_down_units", "tf_ink2_mxfp8_gu_units", "tf_ink2_mxfp8_down_units", "tf_ink2_logits_units", "tf_ink2_dense_units", "tf_ink2_nvfp4_gu_units_t", "tf_ink2_nvfp4_down_units_t", "tf_ink2_mxfp8_gu_units_t", "tf_ink2_mxfp8_down_units_t" };

pub const Pipelines = struct {
    units: ?[units_names.len]mtl.Pipeline = null,
    entries: [function_names.len]mtl.Pipeline,
    /// Each expert's count, then its route pairs: launches in one encoder run in order, so they share it.
    groups: ?mtl.Buffer = null,
    mma: ?[mma_names.len]mtl.Pipeline = null,
    small_nax: ?[small_nax_names.len]mtl.Pipeline = null,
    group_wide: ?mtl.Pipeline = null,
    nax: ?[nax_names.len]mtl.Pipeline = null,
    nax_groups: ?mtl.Buffer = null,
    max_experts: u32 = plan.expert_count,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadFor(device, plan.expert_count);
    }

    pub fn loadFor(device: mtl.Device, max_experts: u32) !Pipelines {
        var out = try loadSource(device, src.experts);
        errdefer out.deinit();
        out.max_experts = max_experts;
        try out.loadMma(device, src.experts_mma);
        // main's kernels serve every GPU unless TF_INKLING2_UNIT_SUMS=1 asks for the tensor-unit sums
        const opted = try @import("sys").environment.read(bool, "TF_INKLING2_UNIT_SUMS", false);
        if (unit_sums.load(device.tensorUnits(), opted)) try out.loadUnits(device, src.experts_units);
        if (device.tensorUnits()) {
            if (max_experts <= plan.expert_count and std.c.getenv("TF_INK2_EXPERTS_LEGACY") == null) {
                try out.loadNax(device, src.experts_nax);
            }
            if (max_experts > plan.expert_count) {
                out.loadSmallNax(device) catch |err| {
                    std.log.warn("inkling2 experts_nax unavailable ({s}); using simdgroup mma", .{@errorName(err)});
                };
            }
        }
        return out;
    }

    pub fn loadNax(p: *Pipelines, device: mtl.Device, text: []const u8) !void {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [nax_names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (nax_names, 0..) |name, i| {
            pipes[i] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            const need: usize = if (i == 0 or i >= 5) 256 else 32;
            if (pipes[i].maxThreads() < need) return error.ExpertThreads;
        }
        const buf = try device.buffer((256 + plan.expert_count * mma_cap) * @sizeOf(u32), mtl.ResourceOptions.shared);
        if (p.nax) |old| for (old) |pipe| pipe.deinit();
        if (p.nax_groups) |old| old.deinit();
        p.nax = pipes;
        p.nax_groups = buf;
    }

    pub fn loadSmallNax(p: *Pipelines, device: mtl.Device) !void {
        const lib = try mtl.Library.fromSource(device, experts_nax_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [small_nax_names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (small_nax_names, 0..) |name, i| {
            pipes[i] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            if (pipes[i].maxThreads() < 256) return error.ExpertThreads;
        }
        if (p.small_nax) |old| for (old) |pipe| pipe.deinit();
        p.small_nax = pipes;
    }

    /// The simdgroup-matrix kernels from `text`; the contract's controls pass an edited one.
    pub fn loadMma(p: *Pipelines, device: mtl.Device, text: []const u8) !void {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [mma_names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (mma_names, 0..) |name, i| {
            pipes[i] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            const need: usize = if (i == 0) 128 else 256;
            if (pipes[i].maxThreads() < need) return error.ExpertThreads;
        }
        const wide = try mtl.Pipeline.init(device, lib, "tf_ink2_group_wide", false);
        errdefer wide.deinit();
        if (wide.maxThreads() < 256) return error.ExpertThreads;
        const me: usize = p.max_experts;
        const groups = try device.buffer((me + me * mma_cap + 1 + me) * @sizeOf(u32), mtl.ResourceOptions.shared);
        if (p.mma) |old| for (old) |pipe| pipe.deinit();
        if (p.groups) |old| old.deinit();
        if (p.group_wide) |old| old.deinit();
        p.mma = pipes;
        p.groups = groups;
        p.group_wide = wide;
    }

    /// The tensor-unit kernels from `text`; the contract's controls pass an edited one. The GPU must have the units.
    pub fn loadUnits(p: *Pipelines, device: mtl.Device, text: []const u8) !void {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [units_names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (units_names, &pipes) |name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            if (pipe.maxThreads() < 256) return error.ExpertThreads;
        }
        if (p.units) |old| for (old) |pipe| pipe.deinit();
        p.units = pipes;
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var out: Pipelines = .{ .entries = undefined };
        var made: usize = 0;
        errdefer for (out.entries[0..made]) |pipe| pipe.deinit();
        for (function_names, 0..) |name, i| {
            out.entries[i] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            const op: Operation = @fromBackingInt(@intCast(i));
            const need: usize = switch (op) {
                .expert_group, .combine => 128,
                .nvfp4_gu_grouped, .nvfp4_down_grouped, .mxfp8_gu_grouped, .mxfp8_down_grouped => 64,
                else => 32,
            };
            if (out.entries[i].maxThreads() < need) return error.ExpertThreads;
        }
        return out;
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.units) |pipes| for (pipes) |pipe| pipe.deinit();
        if (p.nax) |pipes| for (pipes) |pipe| pipe.deinit();
        if (p.nax_groups) |buf| buf.deinit();
        if (p.small_nax) |pipes| for (pipes) |pipe| pipe.deinit();
        if (p.mma) |pipes| for (pipes) |pipe| pipe.deinit();
        if (p.groups) |buf| buf.deinit();
        if (p.group_wide) |pipe| pipe.deinit();
        for (p.entries) |pipe| pipe.deinit();
    }

    fn get(p: *const Pipelines, op: Operation) mtl.Pipeline {
        return p.entries[@backingInt(op)];
    }
};

fn args(c: Call) plan.MatrixArgs {
    return .{ .k = c.k, .n = c.n, .topk = c.topk, .experts = c.experts };
}

fn groupedArgs(c: Call) plan.GroupedMatrixArgs {
    return .{ .rows = c.rows, .k = c.k, .n = c.n, .topk = c.topk, .experts = c.experts };
}

fn launch(p: *const Pipelines, e: mtl.ComputeEncoder, op: Operation, groups: u32) void {
    e.setPipeline(p.get(op));
    e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(32, 1, 1));
}

/// Products and combine: groups along outputs (x) by route pairs or tokens (y); 16-byte words need 16-byte offsets.
fn launchGrid(p: *const Pipelines, e: mtl.ComputeEncoder, op: Operation, g: plan.Geometry, words: []const Ref) !void {
    for (words) |r| if (r.off % 16 != 0) return error.ExpertAlignment;
    e.setPipeline(p.get(op));
    e.dispatchGroups(mtl.Size.of(g.blocks, g.groups, 1), mtl.Size.of(g.threads, 1, 1));
}

/// Packed NVFP4 GU: X [rows,k], ids [rows,topk], Y [rows*topk,n].
pub fn nvfp4Gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ x, w, scales, amax, denominator, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 7);
    try launchGrid(p, e, .nvfp4_gu, plan.geometry(c), &.{ x, w });
}

/// Packed MXFP8 GU with UE8M0 scales per row/block32.
pub fn mxfp8Gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ x, w, scales, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 5);
    try launchGrid(p, e, .mxfp8_gu, plan.geometry(c), &.{ x, w });
}

pub fn nvfp4Down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ act, w, scales, amax, denominator, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 7);
    try launchGrid(p, e, .nvfp4_down, plan.geometry(c), &.{ act, w });
}

pub fn mxfp8Down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ act, w, scales, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 5);
    try launchGrid(p, e, .mxfp8_down, plan.geometry(c), &.{ act, w });
}

/// Decode one expert matrix to BF16, not an activation quantization operation.
pub fn nvfp4Quantize(p: *const Pipelines, e: mtl.ComputeEncoder, w: Ref, scales: Ref, amax: Ref, denominator: Ref, out: Ref, rows: u32, k: u32) !void {
    if (k == 0 or k % 16 != 0 or rows == 0) return error.BadExpertBlock;
    for ([_]Ref{ w, scales, amax, denominator, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(plan.DecodeArgs{ .rows = rows, .k = k }, 5);
    launch(p, e, .nvfp4_quantize, (rows * k + 31) / 32);
}

pub fn mxfp8Quantize(p: *const Pipelines, e: mtl.ComputeEncoder, w: Ref, scales: Ref, out: Ref, rows: u32, k: u32) !void {
    if (k == 0 or k % 32 != 0 or rows == 0) return error.BadExpertBlock;
    for ([_]Ref{ w, scales, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(plan.DecodeArgs{ .rows = rows, .k = k }, 3);
    launch(p, e, .mxfp8_quantize, (rows * k + 31) / 32);
}

/// Sum per-token BF16 down outputs in ascending expert index and round once to BF16.
pub fn combine(p: *const Pipelines, e: mtl.ComputeEncoder, down: Ref, ids: Ref, weights: Ref, out: Ref, c: Call) !void {
    try plan.check(c);
    // The kernel orders a token's routes in eight registers.
    if (c.topk > 8) return error.BadExpertShape;
    for ([_]Ref{ down, ids, weights, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 4);
    // Combine's rows are tokens, rather than route pairs.
    try launchGrid(p, e, .combine, plan.combineGeometry(c), &.{});
}

pub fn gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, nv_globals: ?struct { amax: Ref, denominator: Ref }, ids: Ref, out: Ref, c: Call) !void {
    switch (c.format) {
        .nvfp4 => if (nv_globals) |g| return nvfp4Gu(p, e, x, w, scales, g.amax, g.denominator, ids, out, c) else return error.MissingNvfp4Globals,
        .mxfp8 => return mxfp8Gu(p, e, x, w, scales, ids, out, c),
    }
}

/// Each expert's route pairs of `ids` [rows, topk], for the simdgroup-matrix products after it.
pub fn group(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    try plan.check(c);
    if (c.rows > mma_cap or c.experts > p.max_experts) return error.BadExpertShape;
    if (plan.wideGroup(c)) return groupWide(p, e, ids, c);
    return groupScalar(p, e, ids, c);
}

/// The current serial grouping launch, retained as the exact device reference.
pub fn groupScalar(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    const pipes = p.mma orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    if (c.rows > mma_cap or c.experts > p.max_experts) return error.BadExpertShape;
    const groups = p.groups.?;
    e.setPipeline(pipes[0]);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(groups, 0, 1);
    e.setBuffer(groups, @as(usize, p.max_experts) * @sizeOf(u32), 2);
    e.setValue(MmaGroupArgs{ .pairs = c.rows * c.topk, .experts = c.experts, .cap = mma_cap }, 3);
    const tg = @min(c.experts, 128);
    e.dispatchGroups(mtl.Size.of((c.experts + tg - 1) / tg, 1, 1), mtl.Size.of(tg, 1, 1));
}

/// Wide grouping preserves the serial table's ascending pair order and untouched tail.
pub fn groupWide(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    const wide = p.group_wide orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    if (c.rows > mma_cap or c.experts > p.max_experts) return error.BadExpertShape;
    const groups = p.groups.?;
    e.setPipeline(wide);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(groups, 0, 1);
    e.setBuffer(groups, @as(usize, p.max_experts) * @sizeOf(u32), 2);
    e.setValue(MmaGroupArgs{ .pairs = c.rows * c.topk, .experts = c.experts, .cap = mma_cap }, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Gate-up, or down (`down`), after `group`: 64 weight rows by bands of 32 of an expert's pairs a threadgroup.
pub fn mma(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    const pipes = p.mma orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    const weight_rows = if (down) c.n else 2 * c.n;
    if (weight_rows % mma_tile_rows != 0 or c.k % 64 != 0 or c.experts > p.max_experts) return error.BadExpertShape;
    const groups = p.groups.?;
    const nv = c.format == .nvfp4;
    e.setPipeline(pipes[1 + (if (nv) @as(usize, 0) else 2) + @intFromBool(down)]);
    var at: usize = 0;
    for ([_]Ref{ x, w, scales }) |b| {
        e.setBuffer(b.buf, b.off, at);
        at += 1;
    }
    if (nv) {
        const g = nv_globals orelse return error.MissingNvfp4Globals;
        for ([_]Ref{ g.amax, g.denominator }) |b| {
            e.setBuffer(b.buf, b.off, at);
            at += 1;
        }
    }
    e.setBuffer(groups, 0, at);
    e.setBuffer(groups, @as(usize, p.max_experts) * @sizeOf(u32), at + 1);
    e.setBuffer(out.buf, out.off, at + 2);
    e.setValue(MmaArgs{ .k = c.k, .n = c.n, .topk = c.topk, .cap = mma_cap }, at + 3);
    e.dispatchGroups(mtl.Size.of(weight_rows / mma_tile_rows, c.experts, 1), mtl.Size.of(256, 1, 1));
}

/// gu, or the down products (`down`), after group on the tensor units: an op is 16 of an expert's pairs by 32 rows.
pub fn units(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    return launchUnits(p, e, down, c.rows > 512, x, w, scales, nv_globals, out, c);
}

/// The same products on the turned tiles, 16 rows by 32 of an expert's pairs an op: the same sums, for wide chunks.
pub fn unitsTurned(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    return launchUnits(p, e, down, true, x, w, scales, nv_globals, out, c);
}

fn launchUnits(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, turned: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    try plan.check(c);
    const pipes = p.units orelse return error.NoTensorUnits;
    if (c.rows > mma_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    const table = p.groups orelse return error.NoSimdgroupMatrices;
    const counts = Ref{ .buf = table };
    const members = Ref{ .buf = table, .off = plan.expert_count * @sizeOf(u32) };
    const value = MmaArgs{ .k = c.k, .n = c.n, .topk = c.topk, .cap = mma_cap };
    // Gate and up rows interleave, so gu has two weight rows an output; the kernels fix the columns of each product.
    const weight_rows = if (down) c.n else 2 * c.n;
    if (c.k != @as(u32, if (down) units_down_k else units_gu_k) or weight_rows % 32 != 0) return error.BadExpertShape;
    switch (c.format) {
        .nvfp4 => {
            const g = nv_globals orelse return error.MissingNvfp4Globals;
            for ([_]Ref{ x, w, scales, g.amax, g.denominator, counts, members, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(value, 8);
            e.setPipeline(pipes[(if (turned) @as(usize, 6) else 0) + @intFromBool(down)]);
        },
        .mxfp8 => {
            for ([_]Ref{ x, w, scales, counts, members, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(value, 6);
            e.setPipeline(pipes[(if (turned) @as(usize, 6) else 0) + 2 + @as(usize, @intFromBool(down))]);
        },
    }
    e.dispatchGroups(mtl.Size.of(if (turned) weight_rows / 16 else (weight_rows + 31) / 32, c.experts, 1), mtl.Size.of(256, 1, 1));
}

const NaxGroupArgs = extern struct { experts: u32 };

/// Compact non-empty experts after `group(...)` into `active[0] = n_active, active[1..] = expert_ids`.
pub fn naxCompact(p: *const Pipelines, e: mtl.ComputeEncoder, c: Call) !void {
    const pipes = p.small_nax orelse return error.NoSimdgroupMatrices;
    const groups = p.groups.?;
    const active_off = (@as(usize, p.max_experts) + @as(usize, p.max_experts) * mma_cap) * @sizeOf(u32);
    e.setPipeline(pipes[0]);
    e.setBuffer(groups, 0, 0);
    e.setBuffer(groups, active_off, 1);
    e.setValue(NaxGroupArgs{ .experts = c.experts }, 2);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Metal 4.1 hardware NAX matmul2d routed experts (TILE_M=16 for rows<=32, TILE_M=32 for prefill).
pub fn naxMma(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    const pipes = p.small_nax orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    const weight_rows = if (down) c.n else 2 * c.n;
    if (weight_rows % mma_tile_rows != 0 or c.k % 64 != 0 or c.experts > p.max_experts) return error.BadExpertShape;
    const groups = p.groups.?;
    const active_off = (@as(usize, p.max_experts) + @as(usize, p.max_experts) * mma_cap) * @sizeOf(u32);
    const nv = c.format == .nvfp4;
    const base_idx: usize = if (c.rows > 32) 5 else 1;
    e.setPipeline(pipes[base_idx + (if (nv) @as(usize, 0) else 2) + @intFromBool(down)]);
    var at: usize = 0;
    for ([_]Ref{ x, w, scales }) |b| {
        e.setBuffer(b.buf, b.off, at);
        at += 1;
    }
    if (nv) {
        const g = nv_globals orelse return error.MissingNvfp4Globals;
        for ([_]Ref{ g.amax, g.denominator }) |b| {
            e.setBuffer(b.buf, b.off, at);
            at += 1;
        }
    }
    e.setBuffer(groups, 0, at);
    e.setBuffer(groups, @as(usize, p.max_experts) * @sizeOf(u32), at + 1);
    e.setBuffer(groups, active_off, at + 2);
    e.setBuffer(out.buf, out.off, at + 3);
    e.setValue(MmaArgs{ .k = c.k, .n = c.n, .topk = c.topk, .cap = mma_cap }, at + 4);
    const max_active = @min(c.rows * c.topk, c.experts);
    e.dispatchGroups(mtl.Size.of(weight_rows / mma_tile_rows, max_active, 1), mtl.Size.of(256, 1, 1));
}

/// Bucket route pairs by expert ID into <= 8-pair work items on GPU without host readback.
pub fn groupBuckets(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, out: Ref, c: Call) !void {
    try plan.checkGrouped(c);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(out.buf, out.off, 1);
    e.setValue(plan.GroupArgs{ .rows = c.rows, .topk = c.topk, .experts = c.experts }, 2);
    e.setPipeline(p.get(.expert_group));
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn nvfp4GuGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, group_buf: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.checkGrouped(c);
    for ([_]Ref{ x, w, scales, amax, denominator, group_buf, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(groupedArgs(c), 7);
    try launchGrid(p, e, .nvfp4_gu_grouped, plan.groupedGeometry(c), &.{ x, w });
}

pub fn mxfp8GuGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, group_buf: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.checkGrouped(c);
    for ([_]Ref{ x, w, scales, group_buf, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(groupedArgs(c), 5);
    try launchGrid(p, e, .mxfp8_gu_grouped, plan.groupedGeometry(c), &.{ x, w });
}

pub fn nvfp4DownGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, group_buf: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.checkGrouped(c);
    for ([_]Ref{ act, w, scales, amax, denominator, group_buf, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(groupedArgs(c), 7);
    try launchGrid(p, e, .nvfp4_down_grouped, plan.groupedGeometry(c), &.{ act, w });
}

pub fn mxfp8DownGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, group_buf: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.checkGrouped(c);
    for ([_]Ref{ act, w, scales, group_buf, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(groupedArgs(c), 5);
    try launchGrid(p, e, .mxfp8_down_grouped, plan.groupedGeometry(c), &.{ act, w });
}

pub fn guGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, nv_globals: ?struct { amax: Ref, denominator: Ref }, group_buf: Ref, out: Ref, c: Call) !void {
    switch (c.format) {
        .nvfp4 => if (nv_globals) |g| return nvfp4GuGrouped(p, e, x, w, scales, g.amax, g.denominator, group_buf, out, c) else return error.MissingNvfp4Globals,
        .mxfp8 => return mxfp8GuGrouped(p, e, x, w, scales, group_buf, out, c),
    }
}

const LogitArgs = extern struct { rows: u32, vocab: u32 };
/// Rows of h against the vocabulary on the tensor units: fp32 out[row][v], bf16-rounded and capped as the glue's.
pub fn logitsUnits(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, unembed: Ref, out: Ref, rows: u32, vocab: u32) !void {
    const pipes = p.units orelse return error.NoTensorUnits;
    for ([_]Ref{ h, unembed, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(LogitArgs{ .rows = rows, .vocab = vocab }, 3);
    e.setPipeline(pipes[4]);
    e.dispatchGroups(mtl.Size.of((vocab + 31) / 32, (rows + 15) / 16, 1), mtl.Size.of(256, 1, 1));
}

const DenseArgs = extern struct { rows: u32, n: u32, k: u32 };
/// A prompt's rows of x [rows][k] against a bf16 weight [n][k] on the tensor units; k is 2,304 or 3,072.
pub fn denseUnits(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, out: Ref, rows: u32, n: u32, k: u32) !void {
    const pipes = p.units orelse return error.NoTensorUnits;
    if ((k != 2304 and k != 3072) or rows == 0 or n == 0) return error.BadExpertShape;
    for ([_]Ref{ x, w, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(DenseArgs{ .rows = rows, .n = n, .k = k }, 3);
    e.setPipeline(pipes[5]);
    e.dispatchGroups(mtl.Size.of((n + 31) / 32, (rows + 15) / 16, 1), mtl.Size.of(256, 1, 1));
}

pub fn groupNax(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    const pipes = p.nax orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    if (c.rows > mma_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    const groups = p.nax_groups.?;
    e.setPipeline(pipes[0]);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(groups, 0, 1);
    e.setValue(MmaGroupArgs{ .pairs = c.rows * c.topk, .experts = c.experts, .cap = mma_cap }, 2);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Metal 4.1 NAX routed expert matmul (identically ordered mma_16x32 across M=1..1024).
pub fn naxMatmul(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    const pipes = p.nax orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    const weight_rows = if (down) c.n else 2 * c.n;
    if (weight_rows % mma_tile_rows != 0 or c.k % 64 != 0 or c.experts > plan.expert_count) return error.BadExpertShape;
    const groups = p.nax_groups.?;
    const nv = c.format == .nvfp4;
    const large = c.rows > 32;
    const base_idx: usize = if (large) 5 else 1;
    e.setPipeline(pipes[base_idx + (if (nv) @as(usize, 0) else 2) + @intFromBool(down)]);
    var at: usize = 0;
    for ([_]Ref{ x, w, scales }) |b| {
        e.setBuffer(b.buf, b.off, at);
        at += 1;
    }
    if (nv) {
        const g = nv_globals orelse return error.MissingNvfp4Globals;
        for ([_]Ref{ g.amax, g.denominator }) |b| {
            e.setBuffer(b.buf, b.off, at);
            at += 1;
        }
    }
    e.setBuffer(groups, 0, at);
    e.setBuffer(out.buf, out.off, at + 1);
    e.setValue(MmaArgs{ .k = c.k, .n = c.n, .topk = c.topk, .cap = mma_cap }, at + 2);
    const max_active = @min(c.experts, c.rows * c.topk);
    const n_tile: usize = if (large) 64 else 32;
    const threads: usize = if (large) 256 else 32;
    e.dispatchGroups(mtl.Size.of(weight_rows / n_tile, max_active, 1), mtl.Size.of(threads, 1, 1));
}
