//! Native Ergo Metal 4.1 NAX `SIOQ0001 v0.9.8` shader source, ABI structs, and dispatch planner.
const std = @import("std");

pub const metal_source: []const u8 = @embedFile("ergo_sioq_v098.metal");

pub const KernelNames = struct {
    pub const rot_h128_i8_blk128 = "k_ergo_act_rot_h128_i8_blk128";
    pub const cpt_r13_prefill_bm256 = "k_ergo_cpt_i8_prefill_r13_bm256";
    pub const cpt_r13_prefill_bm128 = "k_ergo_cpt_i8_prefill_r13_bm128";
    pub const cpt_r13_decode_stripe32 = "k_ergo_cpt_i8_decode_stripe32_r13";
    pub const cpt_r13_moe_indexed = "k_ergo_cpt_i8_moe_indexed_r13";
    pub const hi6_lut64_decode = "k_ergo_hi6_lut64_decode";
    pub const hi6_lut64_prefill = "k_ergo_hi6_lut64_prefill";
    pub const hi6_decode = "k_ergo_hi6_decode";
    pub const hi6_prefill = "k_ergo_hi6_prefill";
    pub const relu2_expert_norm = "k_ergo_relu2_expert_norm";
    pub const spherical_res_mix = "k_ergo_spherical_res_mix";
    // End-to-end forward kernels (strict IEEE / no-contract):
    pub const embed_lookup = "k_ergo_embed_lookup";
    pub const rmsnorm_f32 = "k_ergo_rmsnorm_f32";
    pub const residual_norm_f32 = "k_ergo_residual_norm_f32";
    pub const qk_norm_rope_store = "k_ergo_qk_norm_rope_store";
    pub const gqa_attn_f32 = "k_ergo_gqa_attn_f32";
    pub const bf16_matvec = "k_ergo_bf16_matvec";
    pub const sigmoid_topk_router = "k_ergo_sigmoid_topk_router";
    pub const expert_rmsnorm_sum_f32 = "k_ergo_expert_rmsnorm_sum_f32";
    pub const argmax_f32 = "k_ergo_argmax_f32";
};

pub const GemmArgs = extern struct {
    m: u32,
    n: u32,
    k: u32,
    scale_sel: u32,
};

pub const RotArgs = extern struct {
    rows: u32,
    cols: u32,
    has_signs: u32,
    pad: u32 = 0,
};

pub const Relu2NormArgs = extern struct {
    rows: u32,
    cols: u32,
    eps: f32,
    apply_norm: u32,
};

pub const SphericalResArgs = extern struct {
    rows: u32,
    hidden: u32,
    scale_param: f32,
    eps: f32,
};

pub const EmbedArgs = extern struct {
    rows: u32,
    hidden: u32,
    vocab: u32,
    is_bf16: u32,
};

pub const NormArgs = extern struct {
    rows: u32,
    cols: u32,
    eps: f32,
    flags: u32, // bit 0: w_is_bf16, bit 1: round_out_bf16
};

pub const ResNormArgs = extern struct {
    rows: u32,
    hidden: u32,
    eps: f32,
    flags: u32, // bit 0: has_shared, bit 1: has_next, bit 2: post_bf16, bit 3: next_bf16, bit 4: shared_bf16, bit 5: res_scale_per_dim
};

pub const QkRopeArgs = extern struct {
    rows: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    ring_slots: u32, // 0 = linear global cache
    is_local: u32, // 1 = interleaved RoPE, 0 = NoPE
    kv_is_q8: u32,
    flags: u32, // bit 0: q_norm_bf16, bit 1: k_norm_bf16
    eps: f32,
    rope_theta: f32,
    qk_scale: f32, // global layer bf16 sqrt(global_attention_scale), 0/1 = none
    pad0: u32 = 0,
};

pub const AttnArgs = extern struct {
    rows: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    ring_slots: u32, // 0 = linear global cache
    window: u32, // 0 = full causal
    kv_is_q8: u32,
    scale_bits: f32, // 1 / sqrt(head_dim)
};

pub const Bf16Args = extern struct {
    m: u32,
    n: u32,
    k: u32,
    flags: u32, // bit 0: w_is_k_major ([K, N] transposed layout), bit 1: x_is_bf16
};

pub const RouterArgs = extern struct {
    rows: u32,
    num_experts: u32,
    top_k: u32,
    flags: u32, // bit 0: has_bias, bit 1: bias_is_bf16, bit 2: round_w_bf16
    routed_scaling_factor: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const MoeCptArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    topk: u32,
    num_experts: u32,
    scale_sel: u32,
    is_down: u32,
    pad0: u32 = 0,
};

pub const ExpertSumArgs = extern struct {
    rows: u32,
    dims: u32,
    num_experts: u32,
    top_k: u32,
    eps: f32,
    flags: u32, // bit 0: norm_per_expert, bit 1: norm_bf16, bit 2: round_norm_bf16
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const ArgmaxArgs = extern struct {
    rows: u32,
    vocab: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

comptime {
    if (@sizeOf(GemmArgs) != 16) @compileError("GemmArgs must be 16 bytes");
    if (@sizeOf(RotArgs) != 16) @compileError("RotArgs must be 16 bytes");
    if (@sizeOf(Relu2NormArgs) != 16) @compileError("Relu2NormArgs must be 16 bytes");
    if (@sizeOf(SphericalResArgs) != 16) @compileError("SphericalResArgs must be 16 bytes");
    if (@sizeOf(EmbedArgs) != 16) @compileError("EmbedArgs must be 16 bytes");
    if (@sizeOf(NormArgs) != 16) @compileError("NormArgs must be 16 bytes");
    if (@sizeOf(ResNormArgs) != 16) @compileError("ResNormArgs must be 16 bytes");
    if (@sizeOf(QkRopeArgs) != 48) @compileError("QkRopeArgs must be 48 bytes");
    if (@sizeOf(AttnArgs) != 32) @compileError("AttnArgs must be 32 bytes");
    if (@sizeOf(Bf16Args) != 16) @compileError("Bf16Args must be 16 bytes");
    if (@sizeOf(RouterArgs) != 32) @compileError("RouterArgs must be 32 bytes");
    if (@sizeOf(MoeCptArgs) != 32) @compileError("MoeCptArgs must be 32 bytes");
    if (@sizeOf(ExpertSumArgs) != 32) @compileError("ExpertSumArgs must be 32 bytes");
    if (@sizeOf(ArgmaxArgs) != 16) @compileError("ArgmaxArgs must be 16 bytes");
}

pub const DispatchPlan = struct {
    kernel: []const u8,
    grid: [3]u32,
    tg: [3]u32,
};

/// Selects the optimal `CPT-I8 r13` Metal 4.1 NAX dispatch (`BM=256` for `M >= 129`, `BM=128` otherwise).
pub fn cptR13PrefillDispatch(m: u32, n: u32, k: u32) !DispatchPlan {
    if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.BadDispatchShape;
    if (m >= 129) {
        return .{
            .kernel = KernelNames.cpt_r13_prefill_bm256,
            .grid = .{ (n + 63) / 64, (m + 255) / 256, 1 },
            .tg = .{ 256, 1, 1 },
        };
    }
    return .{
        .kernel = KernelNames.cpt_r13_prefill_bm128,
        .grid = .{ (n + 63) / 64, (m + 127) / 128, 1 },
        .tg = .{ 256, 1, 1 },
    };
}

pub fn cptR13DecodeDispatch(n: u32, k: u32) !DispatchPlan {
    if (n == 0 or k == 0 or (k & 127) != 0) return error.BadDispatchShape;
    return .{
        .kernel = KernelNames.cpt_r13_decode_stripe32,
        .grid = .{ (n + 31) / 32, 1, 1 },
        .tg = .{ 256, 1, 1 },
    };
}

pub fn hi6Lut64Dispatch(m: u32, n: u32, k: u32) !DispatchPlan {
    if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.BadDispatchShape;
    if (m <= 8) {
        return .{
            .kernel = KernelNames.hi6_lut64_decode,
            .grid = .{ (n + 7) / 8, 1, 1 },
            .tg = .{ 128, 1, 1 },
        };
    }
    return .{
        .kernel = KernelNames.hi6_lut64_prefill,
        .grid = .{ (n + 63) / 64, (m + 63) / 64, 1 },
        .tg = .{ 128, 1, 1 },
    };
}

pub fn hi6Dispatch(m: u32, n: u32, k: u32) !DispatchPlan {
    if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.BadDispatchShape;
    if (m == 1) {
        return .{
            .kernel = KernelNames.hi6_decode,
            .grid = .{ (n + 3) / 4, 1, 1 },
            .tg = .{ 128, 1, 1 },
        };
    }
    return .{
        .kernel = KernelNames.hi6_prefill,
        .grid = .{ (n + 63) / 64, (m + 63) / 64, 1 },
        .tg = .{ 256, 1, 1 },
    };
}

pub fn cptR13MoeIndexedDispatch(rows: u32, topk: u32, n: u32, k: u32) !DispatchPlan {
    if (rows == 0 or topk == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.BadDispatchShape;
    return .{
        .kernel = KernelNames.cpt_r13_moe_indexed,
        .grid = .{ (n + 31) / 32, rows * topk, 1 },
        .tg = .{ 256, 1, 1 },
    };
}

pub fn rotH128Dispatch(rows: u32, cols: u32) !DispatchPlan {
    if (rows == 0 or cols == 0 or (cols & 127) != 0) return error.BadDispatchShape;
    return .{
        .kernel = KernelNames.rot_h128_i8_blk128,
        .grid = .{ cols >> 7, rows, 1 },
        .tg = .{ 128, 1, 1 },
    };
}

test "ergo metal_sioq_v098: embeds shader source and computes valid NAX dispatch grids" {
    try std.testing.expect(std.mem.indexOf(u8, metal_source, KernelNames.cpt_r13_prefill_bm256) != null);
    try std.testing.expect(std.mem.indexOf(u8, metal_source, KernelNames.hi6_lut64_prefill) != null);
    try std.testing.expect(std.mem.indexOf(u8, metal_source, KernelNames.spherical_res_mix) != null);

    const p2048 = try cptR13PrefillDispatch(2048, 4096, 4096);
    try std.testing.expectEqualStrings(KernelNames.cpt_r13_prefill_bm256, p2048.kernel);
    try std.testing.expectEqual([3]u32{ 64, 8, 1 }, p2048.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, p2048.tg);

    const p64 = try cptR13PrefillDispatch(64, 4096, 4096);
    try std.testing.expectEqualStrings(KernelNames.cpt_r13_prefill_bm128, p64.kernel);
    try std.testing.expectEqual([3]u32{ 64, 1, 1 }, p64.grid);

    const d = try cptR13DecodeDispatch(4097, 8192);
    try std.testing.expectEqual([3]u32{ 129, 1, 1 }, d.grid);

    const hd = try hi6Lut64Dispatch(4, 262144, 8192);
    try std.testing.expectEqualStrings(KernelNames.hi6_lut64_decode, hd.kernel);
    const hp = try hi6Lut64Dispatch(512, 8192, 8192);
    try std.testing.expectEqualStrings(KernelNames.hi6_lut64_prefill, hp.kernel);

    try std.testing.expectError(error.BadDispatchShape, cptR13PrefillDispatch(512, 4096, 100));
}

test "ergo metal_sioq_v098: every KernelNames symbol exists in embedded shader with Metal 3.2 guard" {
    try std.testing.expect(std.mem.indexOf(u8, metal_source, "#pragma clang fp contract(off)") != null);
    try std.testing.expect(std.mem.indexOf(u8, metal_source, "#define ERGO_HAS_NAX 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, metal_source, "#define ERGO_HAS_NAX 0") != null);
    const all_names = [_][]const u8{
        KernelNames.rot_h128_i8_blk128,
        KernelNames.cpt_r13_prefill_bm256,
        KernelNames.cpt_r13_prefill_bm128,
        KernelNames.cpt_r13_decode_stripe32,
        KernelNames.cpt_r13_moe_indexed,
        KernelNames.hi6_lut64_decode,
        KernelNames.hi6_lut64_prefill,
        KernelNames.hi6_decode,
        KernelNames.hi6_prefill,
        KernelNames.relu2_expert_norm,
        KernelNames.spherical_res_mix,
        KernelNames.embed_lookup,
        KernelNames.rmsnorm_f32,
        KernelNames.residual_norm_f32,
        KernelNames.qk_norm_rope_store,
        KernelNames.gqa_attn_f32,
        KernelNames.bf16_matvec,
        KernelNames.sigmoid_topk_router,
        KernelNames.expert_rmsnorm_sum_f32,
        KernelNames.argmax_f32,
    };
    for (all_names) |name| {
        try std.testing.expect(std.mem.indexOf(u8, metal_source, name) != null);
    }
    const moe = try cptR13MoeIndexedDispatch(4, 8, 4097, 8192);
    try std.testing.expectEqualStrings(KernelNames.cpt_r13_moe_indexed, moe.kernel);
    try std.testing.expectEqual([3]u32{ 129, 32, 1 }, moe.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, moe.tg);
    // Field offset ABI checks matching `ergo_sioq_v098.metal`.
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(QkRopeArgs, "rows"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(QkRopeArgs, "eps"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(QkRopeArgs, "qk_scale"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(AttnArgs, "scale_bits"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(RouterArgs, "routed_scaling_factor"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(MoeCptArgs, "is_down"));
}
