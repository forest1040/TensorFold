//! Muse-Glimmer-1.5-30B HIP `SIOQ0001 v0.9.8` weight loader (optionally retains NATIVE_BF16 vision tower tensors).
const std = @import("std");
const hip = @import("hip");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const sioq_mod = @import("hip_sioq.zig");

const Config = cfg_mod.Config;

pub const Linear = union(enum) {
    sioq: sioq_mod.DeviceTensor,
};

pub const LayerWeights = struct {
    input_layernorm: u64 = 0,
    post_attention_layernorm: u64 = 0,
    pre_feedforward_layernorm: u64 = 0,
    post_feedforward_layernorm: u64 = 0,
    q_proj: Linear = undefined,
    k_proj: Linear = undefined,
    v_proj: Linear = undefined,
    gate_proj: Linear = undefined,
    o_proj: Linear = undefined,
    mlp_gate_proj: Linear = undefined,
    mlp_up_proj: Linear = undefined,
    mlp_down_proj: Linear = undefined,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: Config,
    embed_tokens: u64 = 0,
    final_norm: u64 = 0,
    lm_head: Linear = undefined,
    layers: []LayerWeights = &.{},
    sioq_pack: sioq_mod.StagedPack,
    sioq_max_k: u32 = 0,
    sioq_max_n: u32 = 0,
    device_bytes: u64 = 0,
    ignored_vision_tensors: usize = 0,

    pub fn deinit(w: *Weights) void {
        w.sioq_pack.deinit();
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }
};

fn requireSioqNative(sp: *const sioq_mod.StagedPack, name: []const u8, want_n: u32, want_k: u32) !u64 {
    const t = sp.lookup(name) orelse return error.MissingTensor;
    if (t.kind != .native_bf16) return error.UnsupportedSioqTier;
    if (t.rows != want_n or (want_k > 1 and t.cols != want_k)) return error.InvalidShape;
    return t.data_ptr;
}

fn requireSioqQuant(sp: *const sioq_mod.StagedPack, name: []const u8, want_n: u32, want_k: u32) !Linear {
    const t = sp.lookup(name) orelse return error.MissingTensor;
    if (t.kind == .native_bf16) return error.UnsupportedSioqTier;
    if (t.rows != want_n or t.cols != want_k) return error.InvalidShape;
    return .{ .sioq = t };
}

/// Load text weights from a `SIOQ0001 v0.9.8` pack (text-only; skips vision tower tensors).
pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    r: *const hip.Runtime,
    dir: []const u8,
) !Weights {
    return loadWithVision(gpa, io, r, dir, false);
}

/// Load `SIOQ0001 v0.9.8` text weights; when `load_vision` is true, also retain the 809 NATIVE_BF16 vision tensors in `sioq_pack`.
pub fn loadWithVision(
    gpa: std.mem.Allocator,
    io: std.Io,
    r: *const hip.Runtime,
    dir: []const u8,
    load_vision: bool,
) !Weights {
    if (!sioq_mod.dirHasSioq(io, gpa, dir)) return error.UnsupportedFormat;
    const cfg = try Config.readSioq(gpa, io, dir);
    if (cfg.dtype != .bf16) return error.UnsupportedDtype;
    const skip_fn: ?*const fn ([]const u8) bool = if (load_vision) null else layout.isVisionTensor;
    var sp = try sioq_mod.StagedPack.loadFiltered(gpa, r, dir, skip_fn);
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

    var name_buf: [256]u8 = undefined;
    const embed_tokens = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{pfx}), vocab, h);
    const final_norm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{pfx}), h, 1);
    const lm_head = try requireSioqQuant(&sp, "lm_head.weight", vocab, h);

    const layers = try gpa.alloc(LayerWeights, cfg.layers);
    errdefer gpa.free(layers);
    for (layers, 0..) |*ly, i| {
        ly.input_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.input_layernorm.weight", .{ pfx, i }), h, 1);
        ly.post_attention_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, i }), h, 1);
        ly.pre_feedforward_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ pfx, i }), h, 1);
        ly.post_feedforward_layernorm = try requireSioqNative(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ pfx, i }), h, 1);
        ly.q_proj = try requireSioqQuant(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ pfx, i }), q_dim, h);
        ly.k_proj = try requireSioqQuant(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ pfx, i }), kv_dim, h);
        ly.v_proj = try requireSioqQuant(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ pfx, i }), kv_dim, h);
        ly.gate_proj = try requireSioqQuant(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.gate_proj.weight", .{ pfx, i }), q_dim, h);
        ly.o_proj = try requireSioqQuant(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ pfx, i }), h, q_dim);
        ly.mlp_gate_proj = try requireSioqQuant(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ pfx, i }), inter, h);
        ly.mlp_up_proj = try requireSioqQuant(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.up_proj.weight", .{ pfx, i }), inter, h);
        ly.mlp_down_proj = try requireSioqQuant(&sp, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.down_proj.weight", .{ pfx, i }), h, inter);
    }

    return .{
        .gpa = gpa,
        .config = cfg,
        .embed_tokens = embed_tokens,
        .final_norm = final_norm,
        .lm_head = lm_head,
        .layers = layers,
        .sioq_pack = sp,
        .sioq_max_k = sp.max_k,
        .sioq_max_n = sp.max_n,
        .device_bytes = sp.device_bytes,
        .ignored_vision_tensors = sp.ignored_vision_tensors,
    };
}
