//! Muse-Glimmer-1.5-30B CUDA verbatim BF16/FP16 safetensors validator and GPU weight loader.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const sioq_mod = @import("cuda_sioq.zig");

const Config = cfg_mod.Config;
const Dtype = cfg_mod.Dtype;
const DeviceBuffer = cuda.DeviceBuffer;

/// One dense linear projection: either verbatim BF16/FP16 device pointer or a staged SiOQ v0.9.8 tensor.
pub const Linear = union(enum) {
    dense: u64,
    sioq: sioq_mod.DeviceTensor,
};

const vision_prefixes = [_][]const u8{
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.multi_modal_projector.",
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
    "multi_modal_projector.",
};

/// Device pointers / staged SiOQ descriptors for one Muse-Glimmer transformer layer.
pub const LayerWeights = struct {
    input_layernorm: u64 = 0,
    post_attention_layernorm: u64 = 0,
    pre_feedforward_layernorm: u64 = 0,
    post_feedforward_layernorm: u64 = 0,
    q_proj: Linear = .{ .dense = 0 },
    k_proj: Linear = .{ .dense = 0 },
    v_proj: Linear = .{ .dense = 0 },
    gate_proj: Linear = .{ .dense = 0 },
    o_proj: Linear = .{ .dense = 0 },
    mlp_gate_proj: Linear = .{ .dense = 0 },
    mlp_up_proj: Linear = .{ .dense = 0 },
    mlp_down_proj: Linear = .{ .dense = 0 },
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: Config,
    embed_tokens: u64 = 0,
    final_norm: u64 = 0,
    lm_head: Linear = .{ .dense = 0 },
    layers: []LayerWeights = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    sioq_pack: ?sioq_mod.StagedPack = null,
    has_sioq: bool = false,
    sioq_max_k: u32 = 0,
    sioq_max_n: u32 = 0,
    device_bytes: u64 = 0,
    ignored_vision_tensors: usize = 0,

    pub fn deinit(w: *Weights) void {
        if (w.sioq_pack) |*sp| sp.deinit();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(d, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.device_bytes += bytes.len;
        return b.ptr;
    }
};

pub fn safetensorsDtype(d: Dtype) core.checkpoint.DType {
    return switch (d) {
        .bf16 => .bf16,
        .fp16 => .f16,
    };
}

pub fn fromSafetensorsDtype(d: core.checkpoint.DType) !Dtype {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .fp16,
        else => error.UnsupportedDtype,
    };
}

/// Inspect all shards in `ck` and fail closed on missing, extra, mis-typed, or mis-shaped tensors.
pub fn validateCheckpoint(
    gpa: std.mem.Allocator,
    cfg: *const Config,
    ck: *const core.Checkpoint,
    vision: bool,
) !layout.ManifestSummary {
    if (vision) return error.VisionNotEnabled;
    var entries: std.ArrayList(layout.TensorEntry) = .empty;
    defer entries.deinit(gpa);
    for (ck.files.items) |*f| {
        const keys = f.names.keys();
        const vals = f.names.values();
        for (keys, vals) |name, meta| {
            if (layout.isVisionTensor(name)) {
                try entries.append(gpa, .{ .name = name, .dtype = cfg.dtype, .ndim = 0 });
                continue;
            }
            const dt = try fromSafetensorsDtype(meta.dtype);
            if (meta.rank != 1 and meta.rank != 2) return error.InvalidShape;
            try entries.append(gpa, .{
                .name = name,
                .dtype = dt,
                .ndim = meta.rank,
                .shape = .{ meta.shape[0], if (meta.rank == 2) meta.shape[1] else 0 },
            });
        }
    }
    return layout.validateManifest(gpa, cfg, entries.items, vision);
}

/// Validate config + safetensors (or SIOQ0001 v0.9.8) headers and return text weight bytes without GPU allocation.
pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    if (sioq_mod.dirHasSioq(io, gpa, dir)) {
        _ = try Config.readSioq(gpa, io, dir);
        return sioq_mod.textWeightBytes(dir, layout.isVisionTensor);
    }
    const cfg = try Config.read(gpa, io, dir);
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const summary = try validateCheckpoint(gpa, &cfg, &ck, false);
    return summary.text_bytes;
}

fn requireSioqNative(sp: *const sioq_mod.StagedPack, name: []const u8, want_n: u32, want_k: u32) !u64 {
    const t = sp.lookup(name) orelse return error.MissingTensor;
    if (t.kind != .native_bf16) return error.UnsupportedSioqTier;
    if (t.rows != want_n or (want_k > 1 and t.cols != want_k)) return error.InvalidShape;
    return t.data_ptr;
}

fn requireSioqLinear(sp: *const sioq_mod.StagedPack, name: []const u8, want_n: u32, want_k: u32) !Linear {
    const t = sp.lookup(name) orelse return error.MissingTensor;
    if (t.rows != want_n or t.cols != want_k) return error.InvalidShape;
    return if (t.kind == .native_bf16) .{ .dense = t.data_ptr } else .{ .sioq = t };
}

fn loadSioq(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    dir: []const u8,
    skip_vision: bool,
) !Weights {
    const cfg = try Config.readSioq(gpa, io, dir);
    if (cfg.dtype != .bf16) return error.UnsupportedDtype;
    const skip_fn: ?*const fn ([]const u8) bool = if (skip_vision) layout.isVisionTensor else null;
    var sp = try sioq_mod.StagedPack.loadFiltered(gpa, d, dir, skip_fn);
    errdefer sp.deinit();

    const pfx: []const u8 = if (sp.lookup("model.language_model.embed_tokens.weight") != null)
        "model.language_model."
    else
        "model.";
    const h: u32 = @intCast(cfg.hidden);
    const q_dim: u32 = @intCast(cfg.heads * cfg.head_dim);
    const kv_dim: u32 = @intCast(cfg.kv_heads * cfg.head_dim);
    const inter: u32 = @intCast(cfg.intermediate);
    const vocab: u32 = @intCast(cfg.vocab);

    var w: Weights = .{
        .gpa = gpa,
        .config = cfg,
        .device_bytes = sp.device_bytes,
        .ignored_vision_tensors = sp.ignored_vision_tensors,
        .sioq_max_k = sp.max_k,
        .sioq_max_n = sp.max_n,
    };
    var name_buf: [256]u8 = undefined;
    w.embed_tokens = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{pfx}), vocab, h);
    w.final_norm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{pfx}), h, 1);
    w.lm_head = try requireSioqLinear(&sp, "lm_head.weight", vocab, h);
    var has_sioq = (w.lm_head == .sioq);

    w.layers = try gpa.alloc(LayerWeights, cfg.layers);
    errdefer gpa.free(w.layers);
    @memset(w.layers, .{});
    for (w.layers, 0..) |*ly, i| {
        ly.input_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.input_layernorm.weight", .{ pfx, i }), h, 1);
        ly.post_attention_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, i }), h, 1);
        ly.pre_feedforward_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ pfx, i }), h, 1);
        ly.post_feedforward_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ pfx, i }), h, 1);
        ly.q_proj = try requireSioqLinear(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ pfx, i }), q_dim, h);
        ly.k_proj = try requireSioqLinear(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ pfx, i }), kv_dim, h);
        ly.v_proj = try requireSioqLinear(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ pfx, i }), kv_dim, h);
        ly.gate_proj = try requireSioqLinear(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.gate_proj.weight", .{ pfx, i }), q_dim, h);
        ly.o_proj = try requireSioqLinear(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ pfx, i }), h, q_dim);
        ly.mlp_gate_proj = try requireSioqLinear(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ pfx, i }), inter, h);
        ly.mlp_up_proj = try requireSioqLinear(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.up_proj.weight", .{ pfx, i }), inter, h);
        ly.mlp_down_proj = try requireSioqLinear(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.down_proj.weight", .{ pfx, i }), h, inter);
        if (ly.q_proj == .sioq or ly.k_proj == .sioq or ly.v_proj == .sioq or ly.gate_proj == .sioq or
            ly.o_proj == .sioq or ly.mlp_gate_proj == .sioq or ly.mlp_up_proj == .sioq or ly.mlp_down_proj == .sioq)
        {
            has_sioq = true;
        }
    }
    w.has_sioq = has_sioq;
    w.sioq_pack = sp;
    return w;
}

/// Load text weights verbatim (or stage `SIOQ0001 v0.9.8` packs), refusing `vision = true` in text-only mode.
pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    dir: []const u8,
    vision: bool,
) !Weights {
    if (vision) return error.VisionNotEnabled;
    return loadWithVision(gpa, io, d, dir, false, false);
}

/// Load weights with optional vision staging on `sm_80+`. Fails closed with `error.VisionNotEnabled` on `sm_70`.
/// For SiOQ packs with `load_vision = true`, vision tensors are retained in `sioq_pack` (not skipped).
/// For safetensors with `load_vision = true`, text tensors are loaded here and vision tensors by `cuda_vision.VisionTower`.
pub fn loadWithVision(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    dir: []const u8,
    load_vision: bool,
    is_sm70: bool,
) !Weights {
    if (load_vision and is_sm70) return error.VisionNotEnabled;
    if (sioq_mod.dirHasSioq(io, gpa, dir)) {
        return loadSioq(gpa, io, d, dir, !load_vision);
    }
    const cfg = try Config.read(gpa, io, dir);
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const summary = try validateCheckpoint(gpa, &cfg, &ck, false);
    for (vision_prefixes) |pfx| try ck.skip(pfx);
    var w: Weights = .{
        .gpa = gpa,
        .config = cfg,
        .ignored_vision_tensors = summary.ignored_vision_tensors,
    };
    errdefer w.deinit();
    const st_dt = safetensorsDtype(cfg.dtype);
    const pfx = cfg.tensorPrefix();
    const h = cfg.hidden;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const inter = cfg.intermediate;
    var name_buf: [256]u8 = undefined;
    w.embed_tokens = try uploadTensor(&w, d, &ck, try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{pfx}), st_dt, &.{ cfg.vocab, h });
    w.final_norm = try uploadTensor(&w, d, &ck, try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{pfx}), st_dt, &.{h});
    w.lm_head = .{ .dense = try uploadTensor(&w, d, &ck, "lm_head.weight", st_dt, &.{ cfg.vocab, h }) };
    w.layers = try gpa.alloc(LayerWeights, cfg.layers);
    @memset(w.layers, .{});
    for (w.layers, 0..) |*ly, i| {
        ly.input_layernorm = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "input_layernorm.weight", st_dt, &.{h});
        ly.post_attention_layernorm = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "post_attention_layernorm.weight", st_dt, &.{h});
        ly.pre_feedforward_layernorm = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "pre_feedforward_layernorm.weight", st_dt, &.{h});
        ly.post_feedforward_layernorm = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "post_feedforward_layernorm.weight", st_dt, &.{h});
        ly.q_proj = .{ .dense = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.q_proj.weight", st_dt, &.{ q_dim, h }) };
        ly.k_proj = .{ .dense = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.k_proj.weight", st_dt, &.{ kv_dim, h }) };
        ly.v_proj = .{ .dense = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.v_proj.weight", st_dt, &.{ kv_dim, h }) };
        ly.gate_proj = .{ .dense = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.gate_proj.weight", st_dt, &.{ q_dim, h }) };
        ly.o_proj = .{ .dense = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "self_attn.o_proj.weight", st_dt, &.{ h, q_dim }) };
        ly.mlp_gate_proj = .{ .dense = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "mlp.gate_proj.weight", st_dt, &.{ inter, h }) };
        ly.mlp_up_proj = .{ .dense = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "mlp.up_proj.weight", st_dt, &.{ inter, h }) };
        ly.mlp_down_proj = .{ .dense = try uploadLayer(&w, d, &ck, &name_buf, pfx, i, "mlp.down_proj.weight", st_dt, &.{ h, inter }) };
    }
    if (ck.unused() != 0) return error.UnexpectedTensor;
    if (w.device_bytes != summary.text_bytes) return error.InvalidShape;
    ck.release();
    return w;
}

fn uploadLayer(
    w: *Weights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    buf: *[256]u8,
    pfx: []const u8,
    layer: usize,
    suffix: []const u8,
    dt: core.checkpoint.DType,
    shape: []const usize,
) !u64 {
    const name = try std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ pfx, layer, suffix });
    return uploadTensor(w, d, ck, name, dt, shape);
}

fn uploadTensor(
    w: *Weights,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    name: []const u8,
    dt: core.checkpoint.DType,
    shape: []const usize,
) !u64 {
    const t = try ck.expect(name, dt, shape);
    return w.upload(d, t.bytes);
}
