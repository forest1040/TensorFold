//! Soft Thinking's embedding launch: a window's rows by `RowSpec`, discrete or mixed, in one kernel.
const std = @import("std");
const mtl = @import("metal");
const pipelines = @import("pipelines.zig");
const max_k = @import("soft_think_knobs.zig").max_k;

const Ref = pipelines.glue.Ref;

/// One row of `forward.encodeEmbed`; the kernel's `TfSoftRowSpec`, 288 bytes.
pub const RowSpec = extern struct {
    /// 0: the row's own token; 1: mixed on the GPU; 2: the CPU's staged vector
    mode: u32 = 0,
    rep_id: u32 = 0,
    k: u32 = 0,
    rms_mode: u32 = 0,
    alpha: f32 = 0.0,
    target_rms: f32 = 0.0,
    cpu_slot: u32 = 0,
    _pad: u32 = 0,
    ids: [max_k]u32 = @splat(0),
    weights: [max_k]f32 = @splat(0.0),
};
comptime {
    std.debug.assert(@sizeOf(RowSpec) == 288);
}

const EmbedArgs = extern struct {
    dim: u32,
    rows: u32,
    vocab: u32,
    _pad: u32 = 0,
};

pub const shader_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\#pragma clang fp contract(off)
    \\
    \\#define TF_SOFT_TG 256u
    \\
    \\inline float tf_soft_tree(float v) {
    \\  for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
    \\  return v;
    \\}
    \\
    \\inline float tf_soft_sum(float v, threadgroup float* part, uint lane, uint sg) {
    \\  v = tf_soft_tree(v);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (lane == 0) part[sg] = v;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float t = part[0];
    \\  for (uint k = 1; k < TF_SOFT_TG / 32; ++k) t += part[k];
    \\  return t;
    \\}
    \\
    \\struct TfSoftRowSpec {
    \\  uint mode;
    \\  uint rep_id;
    \\  uint k;
    \\  uint rms_mode;
    \\  float alpha;
    \\  float target_rms;
    \\  uint cpu_slot;
    \\  uint _pad;
    \\  uint ids[32];
    \\  float weights[32];
    \\};
    \\
    \\struct TfSoftEmbedArgs {
    \\  uint dim;
    \\  uint rows;
    \\  uint vocab;
    \\  uint _pad;
    \\};
    \\
    \\kernel void tf_dsv41_soft_embed(
    \\    const device ushort* T [[buffer(0)]],
    \\    const device uint* ID [[buffer(1)]],
    \\    const device TfSoftRowSpec* SPECS [[buffer(2)]],
    \\    const device ushort* CPU_VECS [[buffer(3)]],
    \\    device ushort* Y [[buffer(4)]],
    \\    device float* PRE [[buffer(5)]],
    \\    constant TfSoftEmbedArgs& a [[buffer(6)]],
    \\    uint r [[threadgroup_position_in_grid]],
    \\    uint t [[thread_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]]) {
    \\  if (r >= a.rows) return;
    \\  if (t < 4u) PRE[r * 4u + t] = (t == 0u) ? 1.0f : 0.0f;
    \\  const device TfSoftRowSpec& sp = SPECS[r];
    \\  if (sp.mode == 0u) {
    \\    const uint id = ID[r];
    \\    const bool bound = id < a.vocab;
    \\    for (uint i = t; i < a.dim; i += TF_SOFT_TG) {
    \\      const ushort v = bound ? T[ulong(id) * a.dim + i] : ushort(0);
    \\      for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\    }
    \\    return;
    \\  }
    \\  if (sp.mode == 2u) {
    \\    const device ushort* src = CPU_VECS + ulong(sp.cpu_slot) * a.dim;
    \\    for (uint i = t; i < a.dim; i += TF_SOFT_TG) {
    \\      const ushort v = src[i];
    \\      for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\    }
    \\    return;
    \\  }
    \\  // sp.mode == 1u: GPU fused Top-K weighted BF16 embedding gather + Marlin RMS rescaling + 4-stream mHC write.
    \\  if (sp.alpha == 0.0f && sp.rms_mode != 2u) {
    \\    const uint id = sp.rep_id;
    \\    const bool bound = id < a.vocab;
    \\    for (uint i = t; i < a.dim; i += TF_SOFT_TG) {
    \\      const ushort v = bound ? T[ulong(id) * a.dim + i] : ushort(0);
    \\      for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\    }
    \\    return;
    \\  }
    \\  if (sp.k == 1u && sp.alpha == 1.0f && sp.rms_mode == 0u && sp.ids[0] == sp.rep_id) {
    \\    const uint id = sp.rep_id;
    \\    const bool bound = id < a.vocab;
    \\    for (uint i = t; i < a.dim; i += TF_SOFT_TG) {
    \\      const ushort v = bound ? T[ulong(id) * a.dim + i] : ushort(0);
    \\      for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\    }
    \\    return;
    \\  }
    \\  threadgroup float part[TF_SOFT_TG / 32];
    \\  float zs[32];
    \\  uint n_elem = 0;
    \\  for (uint i = t; i < a.dim; i += TF_SOFT_TG, ++n_elem) {
    \\    float acc = 0.0f;
    \\    for (uint j = 0; j < sp.k; ++j) {
    \\      const uint tid = sp.ids[j];
    \\      const float ev = (tid < a.vocab) ? float(as_type<bfloat>(T[ulong(tid) * a.dim + i])) : 0.0f;
    \\      acc = fma(sp.weights[j], ev, acc);
    \\    }
    \\    zs[n_elem] = acc;
    \\  }
    \\  if (sp.rms_mode == 1u && sp.target_rms > 0.0f) {
    \\    float ss = 0.0f;
    \\    for (uint idx = 0; idx < n_elem; ++idx) ss += zs[idx] * zs[idx];
    \\    const float tot = tf_soft_sum(ss, part, lane, sg);
    \\    const float rms = precise::sqrt(tot / float(a.dim));
    \\    if (rms > 1e-20f) {
    \\      const float scale = sp.target_rms / rms;
    \\      for (uint idx = 0; idx < n_elem; ++idx) zs[idx] *= scale;
    \\    }
    \\  }
    \\  const float one_minus_a = 1.0f - sp.alpha;
    \\  const bool rep_bound = sp.rep_id < a.vocab;
    \\  for (uint idx = 0, i = t; idx < n_elem; ++idx, i += TF_SOFT_TG) {
    \\    const float ea = rep_bound ? float(as_type<bfloat>(T[ulong(sp.rep_id) * a.dim + i])) : 0.0f;
    \\    zs[idx] = (sp.alpha == 0.0f) ? ea : ((sp.alpha == 1.0f) ? zs[idx] : fma(sp.alpha, zs[idx], one_minus_a * ea));
    \\  }
    \\  if (sp.rms_mode == 2u && sp.target_rms > 0.0f) {
    \\    float ss = 0.0f;
    \\    for (uint idx = 0; idx < n_elem; ++idx) ss += zs[idx] * zs[idx];
    \\    const float tot = tf_soft_sum(ss, part, lane, sg);
    \\    const float rms = precise::sqrt(tot / float(a.dim));
    \\    if (rms > 1e-20f) {
    \\      const float scale = sp.target_rms / rms;
    \\      for (uint idx = 0; idx < n_elem; ++idx) zs[idx] *= scale;
    \\    }
    \\  }
    \\  for (uint idx = 0, i = t; idx < n_elem; ++idx, i += TF_SOFT_TG) {
    \\    const ushort v = as_type<ushort>(bfloat(zs[idx]));
    \\    for (uint s = 0; s < 4u; ++s) Y[(ulong(r) * 4u + s) * a.dim + i] = v;
    \\  }
    \\}
;

/// What `Ctx.soft_embed` holds for a launch with a mixed row.
pub const Launch = struct {
    pipe: mtl.Pipeline,
    specs: Ref,
    cpu_vecs: Ref,

    pub fn encode(
        l: *const Launch,
        e: mtl.ComputeEncoder,
        table: Ref,
        ids: Ref,
        y: Ref,
        pre: Ref,
        rows: u32,
        dim: u32,
        vocab: u32,
    ) !void {
        if (dim == 0 or vocab == 0 or dim > 8192) return error.BadEmbedShape;
        e.setPipeline(l.pipe);
        e.setBuffer(table.buf, table.off, 0);
        e.setBuffer(ids.buf, ids.off, 1);
        e.setBuffer(l.specs.buf, l.specs.off, 2);
        e.setBuffer(l.cpu_vecs.buf, l.cpu_vecs.off, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setBuffer(pre.buf, pre.off, 5);
        e.setValue(EmbedArgs{ .dim = dim, .rows = rows, .vocab = vocab }, 6);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }
};
