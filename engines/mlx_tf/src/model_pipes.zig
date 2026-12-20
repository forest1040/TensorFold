//! Model parameter and pipeline declarations moved without arithmetic changes.
const owner_mod = @import("model.zig");
const Pipeline = owner_mod.Pipeline;
const mtl = owner_mod.mtl;
const shaders = owner_mod.shaders;
const Ledger = @import("model_pipelines_ledger.zig").Ledger;

pub const Tfq3Pipes = struct {
    lib: mtl.Library,
    fwht_x: Pipeline,
    fwht_y: Pipeline,
    dec_fused1: [3]Pipeline,
    dec_fused2: [3]Pipeline,
    dec_fused4: [3]Pipeline,
    dec_2dsk8_1: [3]Pipeline,
    dec_2dsk8_2: [3]Pipeline,
    dec_2dsk8_4: [3]Pipeline,
    prefill: [3]Pipeline,

    pub fn compile(ctx: *mtl.Context) !Tfq3Pipes {
        var own: Ledger(*mtl.Context, mtl.Library, Pipeline) = .{ .ctx = ctx };
        errdefer own.release();
        return compileInto(&own);
    }

    /// Every library and pipeline is kept in `own`, so the caller's ledger releases them if a later step fails.
    pub fn compileInto(own: anytype) !Tfq3Pipes {
        const lib = try own.compile(shaders.tfq3, .fast);
        return .{
            .lib = lib,
            .fwht_x = try own.make(lib, "tfq3_fwht_x"),
            .fwht_y = try own.make(lib, "tfq3_fwht_y"),
            .dec_fused1 = .{
                try own.make(lib, "tfq3_dec_fused1_3b"),
                try own.make(lib, "tfq3_dec_fused1_4b"),
                try own.make(lib, "tfq3_dec_fused1_5b"),
            },
            .dec_fused2 = .{
                try own.make(lib, "tfq3_dec_fused2_3b"),
                try own.make(lib, "tfq3_dec_fused2_4b"),
                try own.make(lib, "tfq3_dec_fused2_5b"),
            },
            .dec_fused4 = .{
                try own.make(lib, "tfq3_dec_fused4_3b"),
                try own.make(lib, "tfq3_dec_fused4_4b"),
                try own.make(lib, "tfq3_dec_fused4_5b"),
            },
            .dec_2dsk8_1 = .{
                try own.make(lib, "tfq3_dec_2dsk8_1_3b"),
                try own.make(lib, "tfq3_dec_2dsk8_1_4b"),
                try own.make(lib, "tfq3_dec_2dsk8_1_5b"),
            },
            .dec_2dsk8_2 = .{
                try own.make(lib, "tfq3_dec_2dsk8_2_3b"),
                try own.make(lib, "tfq3_dec_2dsk8_2_4b"),
                try own.make(lib, "tfq3_dec_2dsk8_2_5b"),
            },
            .dec_2dsk8_4 = .{
                try own.make(lib, "tfq3_dec_2dsk8_4_3b"),
                try own.make(lib, "tfq3_dec_2dsk8_4_4b"),
                try own.make(lib, "tfq3_dec_2dsk8_4_5b"),
            },
            .prefill = .{
                try own.make(lib, "tfq3_prefill_3b"),
                try own.make(lib, "tfq3_prefill_4b"),
                try own.make(lib, "tfq3_prefill_5b"),
            },
        };
    }

    pub fn deinit(self: *Tfq3Pipes) void {
        self.fwht_x.deinit();
        self.fwht_y.deinit();
        for (self.dec_fused1) |p| p.deinit();
        for (self.dec_fused2) |p| p.deinit();
        for (self.dec_fused4) |p| p.deinit();
        for (self.dec_2dsk8_1) |p| p.deinit();
        for (self.dec_2dsk8_2) |p| p.deinit();
        for (self.dec_2dsk8_4) |p| p.deinit();
        for (self.prefill) |p| p.deinit();
        self.lib.deinit();
    }
};

pub const Tfq5Pipes = struct {
    lib: mtl.Library,
    fwht_x_bf16: Pipeline,
    fwht_y_bf16: Pipeline,
    gemv_bf16: Pipeline,
    gemv_f16: Pipeline,
    gemm_bf16: Pipeline,
    moe_up_relu2_bf16: Pipeline,
    moe_down_f32: Pipeline,
    moe_down_rmsnorm_sum_bf16: Pipeline,
    moe_gate_up_silu_bf16: Pipeline,
    moe_down_sum_bf16: Pipeline,
    moe_bucket_tokens: Pipeline,
    moe_up_relu2_batched_bf16: Pipeline,
    moe_down_batched_f32: Pipeline,
    moe_fwht_x_bf16: Pipeline,
    moe_up_sk4_partial_f32: Pipeline,
    moe_up_sk4_batched_partial_f32: Pipeline,
    moe_up_sk4_reduce_relu2_bf16: Pipeline,
    moe_down_fast_f32: Pipeline,
    moe_down_fast_batched_f32: Pipeline,
    nax_lib: ?mtl.Library = null,
    moe_up_relu2_nax_bf16: ?Pipeline = null,
    moe_down_nax_f32: ?Pipeline = null,

    pub fn compile(ctx: *mtl.Context) !Tfq5Pipes {
        var own: Ledger(*mtl.Context, mtl.Library, Pipeline) = .{ .ctx = ctx };
        errdefer own.release();
        return compileInto(&own);
    }

    /// Every library and pipeline is kept in `own`, so the caller's ledger releases them if a later step fails.
    pub fn compileInto(own: anytype) !Tfq5Pipes {
        const lib = try own.compile(shaders.tfq5, .fast);
        var nax_lib: ?mtl.Library = null;
        var p_up_nax: ?Pipeline = null;
        var p_dn_nax: ?Pipeline = null;
        if (own.ctx.has_tensor_ops) {
            if (own.ctx.compileSourceM4(shaders.tfq5_nax, .fast)) |l_nax| {
                const pu = own.ctx.makePipeline(l_nax, "tfq5_moe_up_relu2_nax_bf16") catch null;
                const pd = if (pu != null) own.ctx.makePipeline(l_nax, "tfq5_moe_down_nax_f32") catch null else null;
                if (pd != null) {
                    nax_lib = own.library(l_nax);
                    p_up_nax = own.optional(pu);
                    p_dn_nax = own.optional(pd);
                } else {
                    if (pu) |x| own.drop(x);
                    own.drop(l_nax);
                }
            } else |_| {}
        }
        return .{
            .lib = lib,
            .fwht_x_bf16 = try own.make(lib, "tfq5_fwht_x_bf16"),
            .fwht_y_bf16 = try own.make(lib, "tfq5_fwht_y_bf16"),
            .gemv_bf16 = try own.make(lib, "tfq5_gemv_bf16"),
            .gemv_f16 = try own.make(lib, "tfq5_gemv_f16"),
            .gemm_bf16 = try own.make(lib, "tfq5_gemm_bf16"),
            .moe_up_relu2_bf16 = try own.make(lib, "tfq5_moe_up_relu2_bf16"),
            .moe_down_f32 = try own.make(lib, "tfq5_moe_down_f32"),
            .moe_down_rmsnorm_sum_bf16 = try own.make(lib, "tfq5_moe_down_rmsnorm_sum_bf16"),
            .moe_gate_up_silu_bf16 = try own.make(lib, "tfq5_moe_gate_up_silu_bf16"),
            .moe_down_sum_bf16 = try own.make(lib, "tfq5_moe_down_sum_bf16"),
            .moe_bucket_tokens = try own.make(lib, "tfq5_moe_bucket_tokens"),
            .moe_up_relu2_batched_bf16 = try own.make(lib, "tfq5_moe_up_relu2_batched_bf16"),
            .moe_down_batched_f32 = try own.make(lib, "tfq5_moe_down_batched_f32"),
            .moe_fwht_x_bf16 = try own.make(lib, "tfq5_moe_fwht_x_bf16"),
            .moe_up_sk4_partial_f32 = try own.make(lib, "tfq5_moe_up_sk4_partial_f32"),
            .moe_up_sk4_batched_partial_f32 = try own.make(lib, "tfq5_moe_up_sk4_batched_partial_f32"),
            .moe_up_sk4_reduce_relu2_bf16 = try own.make(lib, "tfq5_moe_up_sk4_reduce_relu2_bf16"),
            .moe_down_fast_f32 = try own.make(lib, "tfq5_moe_down_fast_f32"),
            .moe_down_fast_batched_f32 = try own.make(lib, "tfq5_moe_down_fast_batched_f32"),
            .nax_lib = nax_lib,
            .moe_up_relu2_nax_bf16 = p_up_nax,
            .moe_down_nax_f32 = p_dn_nax,
        };
    }

    pub fn deinit(self: *Tfq5Pipes) void {
        if (self.moe_down_nax_f32) |p| p.deinit();
        if (self.moe_up_relu2_nax_bf16) |p| p.deinit();
        if (self.nax_lib) |l| l.deinit();
        self.fwht_x_bf16.deinit();
        self.fwht_y_bf16.deinit();
        self.gemv_bf16.deinit();
        self.gemv_f16.deinit();
        self.gemm_bf16.deinit();
        self.moe_up_relu2_bf16.deinit();
        self.moe_down_f32.deinit();
        self.moe_down_rmsnorm_sum_bf16.deinit();
        self.moe_gate_up_silu_bf16.deinit();
        self.moe_down_sum_bf16.deinit();
        self.moe_bucket_tokens.deinit();
        self.moe_up_relu2_batched_bf16.deinit();
        self.moe_down_batched_f32.deinit();
        self.moe_fwht_x_bf16.deinit();
        self.moe_up_sk4_partial_f32.deinit();
        self.moe_up_sk4_batched_partial_f32.deinit();
        self.moe_up_sk4_reduce_relu2_bf16.deinit();
        self.moe_down_fast_f32.deinit();
        self.moe_down_fast_batched_f32.deinit();
        self.lib.deinit();
    }
};

pub const ErgoPipes = struct {
    lib: mtl.Library,
    embed_norm: Pipeline,
    residual_norm: Pipeline,
    qk_norm_rope: Pipeline,
    qk_norm_rope_batched: Pipeline,
    qk_norm_store_i8: Pipeline,
    qk_norm_store_i8_batched: Pipeline,
    flash_attn: Pipeline,
    flash_attn_gqa8: Pipeline,
    flash_attn_gqa8_i8: Pipeline,
    flash_attn_gqa8_batched: Pipeline,
    flash_attn_gqa8_i8_batched: Pipeline,
    flash_attn_gqa8_combine: Pipeline,
    m5_lib: ?mtl.Library = null,
    flash_attn_m5: ?Pipeline = null,
    flash_attn_m5_i8: ?Pipeline = null,
    dequant_kv_i8_to_bf16: ?Pipeline = null,
    router: Pipeline,
    router_logits: Pipeline,
    router_topk: Pipeline,
    relu2: Pipeline,
    expert_combine_bf16: Pipeline,
    expert_combine_f32: Pipeline,
    expert_inv_rms_f32: Pipeline,
    expert_combine_tiled_f32: Pipeline,
    expert_combine_sq_f32: Pipeline,
    row_sums: Pipeline,
    f32_to_bf16: Pipeline,
    ane_row_scale: Pipeline,
    bf16_to_ane_fp16: Pipeline,
    ane_fp16_to_bf16: Pipeline,

    pub fn compile(ctx: *mtl.Context) !ErgoPipes {
        var own: Ledger(*mtl.Context, mtl.Library, Pipeline) = .{ .ctx = ctx };
        errdefer own.release();
        return compileInto(&own);
    }

    /// Every library and pipeline is kept in `own`, so the caller's ledger releases them if a later step fails.
    pub fn compileInto(own: anytype) !ErgoPipes {
        const lib = try own.compile(shaders.ergo, .precise);
        var m5_lib: ?mtl.Library = null;
        var flash_m5: ?Pipeline = null;
        var flash_m5_i8: ?Pipeline = null;
        var deq_i8: ?Pipeline = null;
        if (own.ctx.has_tensor_ops) {
            if (own.ctx.compileSourceM4(shaders.ergo_m5, .fast)) |lm5| {
                const pf = own.ctx.makePipeline(lm5, "ergo_flash_attn_m5") catch null;
                if (pf != null) {
                    m5_lib = own.library(lm5);
                    flash_m5 = own.optional(pf);
                    flash_m5_i8 = own.maybe(lm5, "ergo_flash_attn_m5_i8");
                    deq_i8 = own.maybe(lm5, "ergo_dequant_kv_i8_to_bf16");
                } else {
                    own.drop(lm5);
                }
            } else |_| {}
        }
        return .{
            .lib = lib,
            .embed_norm = try own.make(lib, "ergo_embed_norm_f32_bf16"),
            .residual_norm = try own.make(lib, "ergo_residual_norm_f32_bf16"),
            .qk_norm_rope = try own.make(lib, "ergo_qk_norm_interleaved_rope"),
            .qk_norm_rope_batched = try own.make(lib, "ergo_qk_norm_rope_batched"),
            .qk_norm_store_i8 = try own.make(lib, "ergo_qk_norm_store_i8"),
            .qk_norm_store_i8_batched = try own.make(lib, "ergo_qk_norm_store_i8_batched"),
            .flash_attn = try own.make(lib, "ergo_flash_attn"),
            .flash_attn_gqa8 = try own.make(lib, "ergo_flash_attn_gqa8"),
            .flash_attn_gqa8_i8 = try own.make(lib, "ergo_flash_attn_gqa8_i8"),
            .flash_attn_gqa8_batched = try own.make(lib, "ergo_flash_attn_gqa8_batched"),
            .flash_attn_gqa8_i8_batched = try own.make(lib, "ergo_flash_attn_gqa8_i8_batched"),
            .flash_attn_gqa8_combine = try own.make(lib, "ergo_flash_attn_gqa8_combine"),
            .m5_lib = m5_lib,
            .flash_attn_m5 = flash_m5,
            .flash_attn_m5_i8 = flash_m5_i8,
            .dequant_kv_i8_to_bf16 = deq_i8,
            .router = try own.make(lib, "ergo_sigmoid_topk_router"),
            .router_logits = try own.make(lib, "ergo_router_logits"),
            .router_topk = try own.make(lib, "ergo_router_topk"),
            .relu2 = try own.make(lib, "ergo_relu2_bf16"),
            .expert_combine_bf16 = try own.make(lib, "ergo_expert_rmsnorm_weighted_sum"),
            .expert_combine_f32 = try own.make(lib, "ergo_expert_rmsnorm_weighted_sum_f32"),
            .expert_inv_rms_f32 = try own.make(lib, "ergo_expert_inv_rms_f32"),
            .expert_combine_tiled_f32 = try own.make(lib, "ergo_expert_combine_tiled_f32"),
            .expert_combine_sq_f32 = try own.make(lib, "ergo_expert_combine_sq_f32"),
            .row_sums = try own.make(lib, "ergo_row_sums"),
            .f32_to_bf16 = try own.make(lib, "ergo_f32_to_bf16"),
            .ane_row_scale = try own.make(lib, "ergo_ane_row_scale"),
            .bf16_to_ane_fp16 = try own.make(lib, "ergo_bf16_to_ane_fp16"),
            .ane_fp16_to_bf16 = try own.make(lib, "ergo_ane_fp16_to_bf16"),
        };
    }

    pub fn deinit(self: *ErgoPipes) void {
        if (self.dequant_kv_i8_to_bf16) |p| p.deinit();
        if (self.flash_attn_m5_i8) |p| p.deinit();
        if (self.flash_attn_m5) |p| p.deinit();
        if (self.m5_lib) |l| l.deinit();
        self.embed_norm.deinit();
        self.residual_norm.deinit();
        self.qk_norm_rope.deinit();
        self.qk_norm_rope_batched.deinit();
        self.qk_norm_store_i8.deinit();
        self.qk_norm_store_i8_batched.deinit();
        self.flash_attn.deinit();
        self.flash_attn_gqa8.deinit();
        self.flash_attn_gqa8_i8.deinit();
        self.flash_attn_gqa8_batched.deinit();
        self.flash_attn_gqa8_i8_batched.deinit();
        self.flash_attn_gqa8_combine.deinit();
        self.router.deinit();
        self.router_logits.deinit();
        self.router_topk.deinit();
        self.relu2.deinit();
        self.expert_combine_bf16.deinit();
        self.expert_combine_f32.deinit();
        self.expert_inv_rms_f32.deinit();
        self.expert_combine_tiled_f32.deinit();
        self.expert_combine_sq_f32.deinit();
        self.row_sums.deinit();
        self.f32_to_bf16.deinit();
        self.ane_row_scale.deinit();
        self.bf16_to_ane_fp16.deinit();
        self.ane_fp16_to_bf16.deinit();
        self.lib.deinit();
    }
};

pub const Sioq7Pipes = struct {
    lib: mtl.Library,
    moe_bucket_tokens: Pipeline,
    tfp6_fwht_x_f32: Pipeline,
    tfp6_fwht_x_f16: Pipeline,
    tfp6_moe_up_sk4_partial_f32: Pipeline,
    tfp6_moe_up_sk4_partial_f16: Pipeline,
    tfp6_moe_up_sk4_t1_f32: Pipeline,
    tfp6_moe_up_sk4_t1_f16: Pipeline,
    tfp6_moe_up_sk4_tm_f32: Pipeline,
    tfp6_moe_up_sk4_tm_f16: Pipeline,
    tfp6_moe_up_sk4_tm8_f32: Pipeline,
    tfp6_moe_up_sk4_tm8_f16: Pipeline,
    tfp6_moe_up_sk4_batched_partial_f32: Pipeline,
    tfp6_moe_up_sk4_reduce_relu2_bf16: Pipeline,
    tfp6_moe_up_sk4_reduce_sparse: Pipeline,
    tfp6_moe_up_relu2_batched_bf16: Pipeline,
    moe_relu2_sparse_index: Pipeline,
    dn_sparse_f32: Pipeline,
    dn_sparse_sq_f32: Pipeline,
    nax_lib: ?mtl.Library = null,
    tfp6_moe_up_relu2_nax_i8_bf16: ?Pipeline = null,
    tfp6_moe_up_relu2_nax_i8_bf16_32: ?Pipeline = null,
    tfp6_moe_up_relu2_nax_i8_bf16_64: ?Pipeline = null,
    tfp6_moe_up_relu2_nax_i8_bf16_128: ?Pipeline = null,
    tfp6_pre_fwht_a8: ?Pipeline = null,
    tfp6_moe_up_pre_nax_32: ?Pipeline = null,
    tfp6_moe_up_pre_nax_64: ?Pipeline = null,
    tfp6_moe_up_pre_nax_128: ?Pipeline = null,
    dn_nax_f32: ?Pipeline = null,
    dn_nax_sq_f32: ?Pipeline = null,
    dn_nax_sq_f32_32: ?Pipeline = null,
    dn_nax_sq_f32_64: ?Pipeline = null,
    dn_nax_sq_f32_128: ?Pipeline = null,
    dn_nax_i8_sq_f32_32: ?Pipeline = null,
    dn_nax_i8_sq_f32_64: ?Pipeline = null,
    dn_nax_i8_sq_f32_128: ?Pipeline = null,

    pub fn compile(ctx: *mtl.Context) !Sioq7Pipes {
        var own: Ledger(*mtl.Context, mtl.Library, Pipeline) = .{ .ctx = ctx };
        errdefer own.release();
        return compileInto(&own);
    }

    /// Every library and pipeline is kept in `own`, so the caller's ledger releases them if a later step fails.
    pub fn compileInto(own: anytype) !Sioq7Pipes {
        const lib = try own.compile(shaders.sioq7_moe, .fast);
        var nax_lib: ?mtl.Library = null;
        var p_up_nax: ?Pipeline = null;
        var p_up_nax_32: ?Pipeline = null;
        var p_up_nax_64: ?Pipeline = null;
        var p_up_nax_128: ?Pipeline = null;
        var p_pre_fwht: ?Pipeline = null;
        var p_up_pre_32: ?Pipeline = null;
        var p_up_pre_64: ?Pipeline = null;
        var p_up_pre_128: ?Pipeline = null;
        var p_dn_nax: ?Pipeline = null;
        var p_dn_nax_sq: ?Pipeline = null;
        var p_dn_nax_sq_32: ?Pipeline = null;
        var p_dn_nax_sq_64: ?Pipeline = null;
        var p_dn_nax_sq_128: ?Pipeline = null;
        var p_dn_nax_i8_sq_32: ?Pipeline = null;
        var p_dn_nax_i8_sq_64: ?Pipeline = null;
        var p_dn_nax_i8_sq_128: ?Pipeline = null;
        if (own.ctx.has_tensor_ops) {
            if (own.ctx.compileSourceM4(shaders.sioq7_moe_nax, .fast)) |l_nax| {
                const pu = own.ctx.makePipeline(l_nax, "sioq7_tfp6_moe_up_relu2_nax_i8_bf16") catch null;
                const pu32 = if (pu != null) own.ctx.makePipeline(l_nax, "sioq7_tfp6_moe_up_relu2_nax_i8_bf16_32") catch null else null;
                const pu64 = if (pu32 != null) own.ctx.makePipeline(l_nax, "sioq7_tfp6_moe_up_relu2_nax_i8_bf16_64") catch null else null;
                const pu128 = if (pu64 != null) own.ctx.makePipeline(l_nax, "sioq7_tfp6_moe_up_relu2_nax_i8_bf16_128") catch null else null;
                const pd = if (pu128 != null) own.ctx.makePipeline(l_nax, "sioq7_dn_nax_f32") catch null else null;
                const pds = if (pd != null) own.ctx.makePipeline(l_nax, "sioq7_dn_nax_sq_f32") catch null else null;
                const pds32 = if (pds != null) own.ctx.makePipeline(l_nax, "sioq7_dn_nax_sq_f32_32") catch null else null;
                const pds64 = if (pds32 != null) own.ctx.makePipeline(l_nax, "sioq7_dn_nax_sq_f32_64") catch null else null;
                const pds128 = if (pds64 != null) own.ctx.makePipeline(l_nax, "sioq7_dn_nax_sq_f32_128") catch null else null;
                if (pds128 != null) {
                    nax_lib = own.library(l_nax);
                    p_up_nax = own.optional(pu);
                    p_up_nax_32 = own.optional(pu32);
                    p_up_nax_64 = own.optional(pu64);
                    p_up_nax_128 = own.optional(pu128);
                    p_pre_fwht = own.maybe(l_nax, "sioq7_tfp6_pre_fwht_a8");
                    p_up_pre_32 = own.maybe(l_nax, "sioq7_tfp6_moe_up_pre_nax_32");
                    p_up_pre_64 = own.maybe(l_nax, "sioq7_tfp6_moe_up_pre_nax_64");
                    p_up_pre_128 = own.maybe(l_nax, "sioq7_tfp6_moe_up_pre_nax_128");
                    p_dn_nax = own.optional(pd);
                    p_dn_nax_sq = own.optional(pds);
                    p_dn_nax_sq_32 = own.optional(pds32);
                    p_dn_nax_sq_64 = own.optional(pds64);
                    p_dn_nax_sq_128 = own.optional(pds128);
                    p_dn_nax_i8_sq_32 = own.maybe(l_nax, "sioq7_dn_nax_i8_sq_f32_32");
                    p_dn_nax_i8_sq_64 = own.maybe(l_nax, "sioq7_dn_nax_i8_sq_f32_64");
                    p_dn_nax_i8_sq_128 = own.maybe(l_nax, "sioq7_dn_nax_i8_sq_f32_128");
                } else {
                    if (pds64) |x| own.drop(x);
                    if (pds32) |x| own.drop(x);
                    if (pds) |x| own.drop(x);
                    if (pd) |x| own.drop(x);
                    if (pu128) |x| own.drop(x);
                    if (pu64) |x| own.drop(x);
                    if (pu32) |x| own.drop(x);
                    if (pu) |x| own.drop(x);
                    own.drop(l_nax);
                }
            } else |_| {}
        }
        return .{
            .lib = lib,
            .moe_bucket_tokens = try own.make(lib, "sioq7_moe_bucket_tokens"),
            .tfp6_fwht_x_f32 = try own.make(lib, "sioq7_tfp6_fwht_x_f32"),
            .tfp6_fwht_x_f16 = try own.make(lib, "sioq7_tfp6_fwht_x_f16"),
            .tfp6_moe_up_sk4_partial_f32 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_partial_f32"),
            .tfp6_moe_up_sk4_partial_f16 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_partial_f16"),
            .tfp6_moe_up_sk4_t1_f32 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_t1_f32"),
            .tfp6_moe_up_sk4_t1_f16 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_t1_f16"),
            .tfp6_moe_up_sk4_tm_f32 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_tm_f32"),
            .tfp6_moe_up_sk4_tm_f16 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_tm_f16"),
            .tfp6_moe_up_sk4_tm8_f32 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_tm8_f32"),
            .tfp6_moe_up_sk4_tm8_f16 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_tm8_f16"),
            .tfp6_moe_up_sk4_batched_partial_f32 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_batched_partial_f32"),
            .tfp6_moe_up_sk4_reduce_relu2_bf16 = try own.make(lib, "sioq7_tfp6_moe_up_sk4_reduce_relu2_bf16"),
            .tfp6_moe_up_sk4_reduce_sparse = try own.make(lib, "sioq7_tfp6_moe_up_sk4_reduce_sparse"),
            .tfp6_moe_up_relu2_batched_bf16 = try own.make(lib, "sioq7_tfp6_moe_up_relu2_batched_bf16"),
            .moe_relu2_sparse_index = try own.make(lib, "sioq7_moe_relu2_sparse_index"),
            .dn_sparse_f32 = try own.make(lib, "sioq7_dn_sparse_f32"),
            .dn_sparse_sq_f32 = try own.make(lib, "sioq7_dn_sparse_sq_f32"),
            .nax_lib = nax_lib,
            .tfp6_moe_up_relu2_nax_i8_bf16 = p_up_nax,
            .tfp6_moe_up_relu2_nax_i8_bf16_32 = p_up_nax_32,
            .tfp6_moe_up_relu2_nax_i8_bf16_64 = p_up_nax_64,
            .tfp6_moe_up_relu2_nax_i8_bf16_128 = p_up_nax_128,
            .tfp6_pre_fwht_a8 = p_pre_fwht,
            .tfp6_moe_up_pre_nax_32 = p_up_pre_32,
            .tfp6_moe_up_pre_nax_64 = p_up_pre_64,
            .tfp6_moe_up_pre_nax_128 = p_up_pre_128,
            .dn_nax_f32 = p_dn_nax,
            .dn_nax_sq_f32 = p_dn_nax_sq,
            .dn_nax_sq_f32_32 = p_dn_nax_sq_32,
            .dn_nax_sq_f32_64 = p_dn_nax_sq_64,
            .dn_nax_sq_f32_128 = p_dn_nax_sq_128,
            .dn_nax_i8_sq_f32_32 = p_dn_nax_i8_sq_32,
            .dn_nax_i8_sq_f32_64 = p_dn_nax_i8_sq_64,
            .dn_nax_i8_sq_f32_128 = p_dn_nax_i8_sq_128,
        };
    }

    pub fn deinit(self: *Sioq7Pipes) void {
        if (self.dn_nax_i8_sq_f32_128) |p| p.deinit();
        if (self.dn_nax_i8_sq_f32_64) |p| p.deinit();
        if (self.dn_nax_i8_sq_f32_32) |p| p.deinit();
        if (self.dn_nax_sq_f32_128) |p| p.deinit();
        if (self.dn_nax_sq_f32_64) |p| p.deinit();
        if (self.dn_nax_sq_f32_32) |p| p.deinit();
        if (self.dn_nax_sq_f32) |p| p.deinit();
        if (self.dn_nax_f32) |p| p.deinit();
        if (self.tfp6_moe_up_pre_nax_128) |p| p.deinit();
        if (self.tfp6_moe_up_pre_nax_64) |p| p.deinit();
        if (self.tfp6_moe_up_pre_nax_32) |p| p.deinit();
        if (self.tfp6_pre_fwht_a8) |p| p.deinit();
        if (self.tfp6_moe_up_relu2_nax_i8_bf16_128) |p| p.deinit();
        if (self.tfp6_moe_up_relu2_nax_i8_bf16_64) |p| p.deinit();
        if (self.tfp6_moe_up_relu2_nax_i8_bf16_32) |p| p.deinit();
        if (self.tfp6_moe_up_relu2_nax_i8_bf16) |p| p.deinit();
        if (self.nax_lib) |l| l.deinit();
        self.dn_sparse_sq_f32.deinit();
        self.dn_sparse_f32.deinit();
        self.moe_relu2_sparse_index.deinit();
        self.tfp6_moe_up_relu2_batched_bf16.deinit();
        self.tfp6_moe_up_sk4_reduce_sparse.deinit();
        self.tfp6_moe_up_sk4_reduce_relu2_bf16.deinit();
        self.tfp6_moe_up_sk4_batched_partial_f32.deinit();
        self.tfp6_moe_up_sk4_tm8_f16.deinit();
        self.tfp6_moe_up_sk4_tm8_f32.deinit();
        self.tfp6_moe_up_sk4_tm_f16.deinit();
        self.tfp6_moe_up_sk4_tm_f32.deinit();
        self.tfp6_moe_up_sk4_t1_f16.deinit();
        self.tfp6_moe_up_sk4_t1_f32.deinit();
        self.tfp6_moe_up_sk4_partial_f16.deinit();
        self.tfp6_moe_up_sk4_partial_f32.deinit();
        self.tfp6_fwht_x_f16.deinit();
        self.tfp6_fwht_x_f32.deinit();
        self.moe_bucket_tokens.deinit();
        self.lib.deinit();
    }
};
