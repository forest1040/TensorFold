//! One layer of the real checkpoint, its activations and its Neural Engine planes, for every benchmark section.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const tools = @import("ane_bench_tools.zig");

const ane = mtl.ane;

pub const Rig = struct {
    a: std.mem.Allocator,
    io: std.Io,
    layer_idx: u32,
    c: host.config.Config,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: pkg.pipelines.Pipelines,
    ane_k: tools.AneKernels,
    pack: *host.pack.Pack,
    w: pkg.weights.Layer,
    H: usize,
    W: usize,
    mlp_blob: ane.Blob,
    w_gu_f16: []f16,
    w1_bf16_buf: mtl.Buffer,
    w2_bf16_buf: mtl.Buffer,
    w3_bf16_buf: mtl.Buffer,
    max_rows: u32,
    p0: u32,
    tables: pkg.rope.Tables,
    slot: pkg.kv.Slot,
    p_scratch: pkg.prompt_scratch.Scratch,
    d_scratch: pkg.scratch.Scratch,
    fp8_scratch: mtl.Buffer,
    io_bufs: [4]mtl.Buffer,
    min_valid_s: u32,
    in128: []ane.Surface,
    out128: []ane.Surface,
    req128: []ane.Request,
    in16: []ane.Surface,
    out16: []ane.Surface,
    req16: []ane.Request,
    fence: mtl.objc.Id,
};
