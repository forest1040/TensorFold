//! DeepSeek-V4.1-Flash-1214 HIP Kernel Launcher for AMD Strix Halo (gfx1151, Wave32, 0 VGPR spills).
//! Loads embedded `.hsaco` modules (`dsv41_e2e`, `topk512`, `route`, `tfq6`) and exposes typed launches
//! plus channel-safe pitch (`!= 2048 B` multiple) and sparse-gated 32 MiB MALL policy helpers.

const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const objects = @import("dsv41_hip_objects");

const Runtime = hip.Runtime;
const Module = hip.Module;
const Function = hip.Function;
const Stream = hip.Stream;
const Args = hip.launch.Args;
const Dim3 = hip.launch.Dim3;
const Error = hip.Error;
const tfq6_fmt = core.tfq6_format;

/// Strix Halo (gfx1151) hardware constants (matching dsv41_gfx1151.h).
pub const wave_size: u32 = 32;
pub const cu_count: u32 = 40;
pub const mall_bytes: u32 = 32 * 1024 * 1024;
pub const channel_cycle_bytes: u32 = 2048;
pub const mall_sparse_ctx_threshold: u32 = 8192;

/// Sparse-gated 32 MiB MALL policy (gufo #1431/#1433/#1452/#1453):
/// Short context (< 8192) & single stream: prefetch warm dense weights and use NT loads on cold sweeps.
/// Deep context (>= 8192) or multi-stream: gate OFF so sparse CSA2 KV gathers own the 32 MiB MALL.
pub const MallPolicy = struct {
    ctx_len: u32,
    active_streams: u32,
    enable_dense_prefetch: bool,
    use_nontemporal_cold: bool,

    pub fn forContext(ctx_len: u32, active_streams: u32) MallPolicy {
        const short_single = ctx_len < mall_sparse_ctx_threshold and active_streams <= 1;
        return .{
            .ctx_len = ctx_len,
            .active_streams = active_streams,
            .enable_dense_prefetch = short_single,
            .use_nontemporal_cold = short_single,
        };
    }
};

/// Returns true iff `row_bytes` aliases Strix Halo's 2048 B 8-channel LPDDR5X interleave cycle.
pub fn isChannelConflictBytes(row_bytes: u32) bool {
    return row_bytes >= channel_cycle_bytes and (row_bytes % channel_cycle_bytes) == 0;
}

/// Computes a channel-safe BF16 row stride in elements (16 B / 8-elem aligned, avoiding 2048 B multiples).
/// For DSV4.1 H = 5120 (10,240 B = 5 * 2048 B), pad_elems = 64 yields 5184 BF16 (10,368 B, +1.25% RAM).
pub fn channelSafeStrideBf16(k: u32, pad_elems: u32) u32 {
    var stride = (k + 7) & ~@as(u32, 7);
    if (isChannelConflictBytes(stride * 2)) {
        const pad = if (pad_elems >= 8) ((pad_elems + 7) & ~@as(u32, 7)) else 64;
        stride += pad;
    }
    return stride;
}

/// Computes a channel-safe FP8 (1 byte/elem) row stride avoiding 2048 B LPDDR5X interleave aliasing.
/// For wo_a (K_g=4096 B) -> 4224 B (+59% cold BW); for wo_b (K=8192 B) -> 8320 B (+48% cold BW).
pub fn channelSafeStrideFp8(k: u32) u32 {
    var stride = (k + 15) & ~@as(u32, 15);
    if (isChannelConflictBytes(stride)) {
        stride += 128;
    }
    return stride;
}

fn cdiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

fn dim(x: u32, y: u32, z: u32) Dim3 {
    return .{ .x = x, .y = y, .z = z };
}

pub const Tfq6Mode = enum { a8, bm8, wmma };

pub const Kernels = struct {
    r: *const Runtime,
    mod_e2e: Module,
    mod_topk: Module,
    mod_route: Module,
    mod_tfq6: Module,

    // dsv41_e2e_gfx1151.hip functions
    f_embed: Function,
    f_hc_mix: Function,
    f_hc_mix_part: Function,
    f_hc_mix_finish: Function,
    f_hc_pre_norm: Function,
    f_hc_post: Function,
    f_rmsnorm: Function,
    f_fp8_gemv: Function,
    f_fp8_gemv_w16: Function,
    f_fp8_gemv_w64: Function,
    f_fp8_gemv_multi_m: Function,
    f_fp8_shared_swiglu_m1: Function,
    f_fp8_shared_swiglu: Function,
    f_fp8_wo_a_grp: Function,
    f_fp8_wo_a_multi_m: Function,
    f_fp8_wo_a_wmma: Function,
    f_fp8_wmma: Function,
    f_bf16_gemv: Function,
    f_bf16_wmma: Function,
    f_mxfp4_gemv: Function,
    f_rope_inplace: Function,
    f_swa_store: Function,
    f_comp_pool2: Function,
    f_comp_store: Function,
    f_csa2_index_score: Function,
    f_csa2_gather_kv: Function,
    f_csa2_attn: Function,
    f_swiglu_bf16: Function,
    f_moe_plan: Function,
    f_moe_combine: Function,
    f_mall_prefetch: Function,
    f_argmax_f32: Function,
    f_q4_head_build: Function,
    f_q4_head_prep: Function,
    f_q4_head_screen: Function,
    f_q4_head_collect: Function,
    f_q4_head_rescore: Function,
    f_q4_head_pick: Function,
    f_hc_mean: Function,
    f_dspark_ring_store: Function,
    f_dspark_attn: Function,
    f_mxfp4_moe_gu: Function,
    f_mxfp4_moe_down: Function,
    f_q4_head_logits_m: Function,
    f_topk64_part1: Function,
    f_topk64_part2: Function,
    f_i8_head_build: Function,
    f_i8_head_prep: Function,
    f_i8_head_screen: Function,
    f_i8_head_logits_m: Function,

    // Existing TensorFold DSV4.1 & TFQ6 HIP kernels
    f_topk512: Function,
    f_route_backbone: Function,
    f_route_drafter: Function,
    f_tfq6_gu_a8: Function,
    f_tfq6_down_a8: Function,
    f_tfq6_gu_a8_bm8: Function,
    f_tfq6_down_a8_bm8: Function,
    f_tfq6_gu_a8_wmma: Function,
    f_tfq6_down_a8_wmma: Function,
    f_tfq6_prep_gu_a8: Function,
    f_tfq6_gu_a8_wmma_fused: Function,
    f_tfq6_down_a8_wmma_fused: Function,

    pub fn load(r: *const Runtime) Error!Kernels {
        if (objects.e2e.len == 0 or objects.topk512.len == 0 or objects.route.len == 0 or objects.tfq6.len == 0) {
            return error.Invalid;
        }
        var mod_e2e = try Module.load(r, objects.e2e);
        errdefer mod_e2e.unload();
        var mod_topk = try Module.load(r, objects.topk512);
        errdefer mod_topk.unload();
        var mod_route = try Module.load(r, objects.route);
        errdefer mod_route.unload();
        var mod_tfq6 = try Module.load(r, objects.tfq6);
        errdefer mod_tfq6.unload();

        return .{
            .r = r,
            .mod_e2e = mod_e2e,
            .mod_topk = mod_topk,
            .mod_route = mod_route,
            .mod_tfq6 = mod_tfq6,
            .f_embed = try mod_e2e.function("tf_dsv41_embed"),
            .f_hc_mix = try mod_e2e.function("tf_dsv41_hc_mix"),
            .f_hc_mix_part = try mod_e2e.function("tf_dsv41_hc_mix_part"),
            .f_hc_mix_finish = try mod_e2e.function("tf_dsv41_hc_mix_finish"),
            .f_hc_pre_norm = try mod_e2e.function("tf_dsv41_hc_pre_norm"),
            .f_hc_post = try mod_e2e.function("tf_dsv41_hc_post"),
            .f_rmsnorm = try mod_e2e.function("tf_dsv41_rmsnorm_bf16"),
            .f_fp8_gemv = try mod_e2e.function("tf_dsv41_fp8_gemv_w32"),
            .f_fp8_gemv_w16 = try mod_e2e.function("tf_dsv41_fp8_gemv_w16"),
            .f_fp8_gemv_w64 = try mod_e2e.function("tf_dsv41_fp8_gemv_w64"),
            .f_fp8_gemv_multi_m = try mod_e2e.function("tf_dsv41_fp8_gemv_multi_m"),
            .f_fp8_shared_swiglu_m1 = try mod_e2e.function("tf_dsv41_fp8_shared_swiglu_m1"),
            .f_fp8_shared_swiglu = try mod_e2e.function("tf_dsv41_fp8_shared_swiglu"),
            .f_fp8_wo_a_grp = try mod_e2e.function("tf_dsv41_fp8_wo_a_grp"),
            .f_fp8_wo_a_multi_m = try mod_e2e.function("tf_dsv41_fp8_wo_a_multi_m"),
            .f_fp8_wo_a_wmma = try mod_e2e.function("tf_dsv41_fp8_wo_a_wmma"),
            .f_fp8_wmma = try mod_e2e.function("tf_dsv41_fp8_wmma_gemm"),
            .f_bf16_gemv = try mod_e2e.function("tf_dsv41_bf16_gemv_e2e"),
            .f_bf16_wmma = try mod_e2e.function("tf_dsv41_bf16_wmma_e2e"),
            .f_mxfp4_gemv = try mod_e2e.function("tf_dsv41_mxfp4_gemv_e2e"),
            .f_rope_inplace = try mod_e2e.function("tf_dsv41_rope_inplace"),
            .f_swa_store = try mod_e2e.function("tf_dsv41_swa_store"),
            .f_comp_pool2 = try mod_e2e.function("tf_dsv41_comp_pool2"),
            .f_comp_store = try mod_e2e.function("tf_dsv41_comp_store"),
            .f_csa2_index_score = try mod_e2e.function("tf_dsv41_csa2_index_score"),
            .f_csa2_gather_kv = try mod_e2e.function("tf_dsv41_csa2_gather_kv"),
            .f_csa2_attn = try mod_e2e.function("tf_dsv41_csa2_attn"),
            .f_swiglu_bf16 = try mod_e2e.function("tf_dsv41_swiglu_bf16"),
            .f_moe_plan = try mod_e2e.function("tf_dsv41_moe_plan"),
            .f_moe_combine = try mod_e2e.function("tf_dsv41_moe_combine"),
            .f_mall_prefetch = try mod_e2e.function("tf_dsv41_mall_prefetch_e2e"),
            .f_argmax_f32 = try mod_e2e.function("tf_dsv41_argmax_f32"),
            .f_q4_head_build = try mod_e2e.function("tf_dsv41_q4_head_build"),
            .f_q4_head_prep = try mod_e2e.function("tf_dsv41_q4_head_prep"),
            .f_q4_head_screen = try mod_e2e.function("tf_dsv41_q4_head_screen"),
            .f_q4_head_collect = try mod_e2e.function("tf_dsv41_q4_head_collect"),
            .f_q4_head_rescore = try mod_e2e.function("tf_dsv41_q4_head_rescore"),
            .f_q4_head_pick = try mod_e2e.function("tf_dsv41_q4_head_pick"),
            .f_hc_mean = try mod_e2e.function("tf_dsv41_hc_mean"),
            .f_dspark_ring_store = try mod_e2e.function("tf_dsv41_dspark_ring_store"),
            .f_dspark_attn = try mod_e2e.function("tf_dsv41_dspark_attn"),
            .f_mxfp4_moe_gu = try mod_e2e.function("tf_dsv41_mxfp4_moe_gu"),
            .f_mxfp4_moe_down = try mod_e2e.function("tf_dsv41_mxfp4_moe_down"),
            .f_q4_head_logits_m = try mod_e2e.function("tf_dsv41_q4_head_logits_m"),
            .f_topk64_part1 = try mod_e2e.function("tf_dsv41_topk64_part1"),
            .f_topk64_part2 = try mod_e2e.function("tf_dsv41_topk64_part2"),
            .f_i8_head_build = try mod_e2e.function("tf_dsv41_i8_head_build"),
            .f_i8_head_prep = try mod_e2e.function("tf_dsv41_i8_head_prep"),
            .f_i8_head_screen = try mod_e2e.function("tf_dsv41_i8_head_screen"),
            .f_i8_head_logits_m = try mod_e2e.function("tf_dsv41_i8_head_logits_m"),
            .f_topk512 = try mod_topk.function("tf_dsv41_topk512"),
            .f_route_backbone = try mod_route.function("tf_dsv41_route_select_backbone"),
            .f_route_drafter = try mod_route.function("tf_dsv41_route_select_drafter"),
            .f_tfq6_gu_a8 = try mod_tfq6.function("tf_tfq6_moe_gu_a8"),
            .f_tfq6_down_a8 = try mod_tfq6.function("tf_tfq6_moe_down_a8"),
            .f_tfq6_gu_a8_bm8 = try mod_tfq6.function("tf_tfq6_moe_gu_a8_bm8"),
            .f_tfq6_down_a8_bm8 = try mod_tfq6.function("tf_tfq6_moe_down_a8_bm8"),
            .f_tfq6_gu_a8_wmma = try mod_tfq6.function("tf_tfq6_moe_gu_a8_wmma"),
            .f_tfq6_down_a8_wmma = try mod_tfq6.function("tf_tfq6_moe_down_a8_wmma"),
            .f_tfq6_prep_gu_a8 = try mod_tfq6.function("tf_tfq6_moe_prep_gu_a8"),
            .f_tfq6_gu_a8_wmma_fused = try mod_tfq6.function("tf_tfq6_moe_gu_a8_wmma_fused"),
            .f_tfq6_down_a8_wmma_fused = try mod_tfq6.function("tf_tfq6_moe_down_a8_wmma_fused"),
        };
    }

    pub fn unload(self: *Kernels) void {
        self.mod_tfq6.unload();
        self.mod_route.unload();
        self.mod_topk.unload();
        self.mod_e2e.unload();
    }

    pub fn embed(self: *const Kernels, table: u64, ids: u64, streams: u64, pre: u64, rows: u32, hidden: u32, vocab: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(table);
        try a.add(ids);
        try a.add(streams);
        try a.add(pre);
        try a.add(rows);
        try a.add(hidden);
        try a.add(vocab);
        try hip.launch.launch(self.f_embed, .{ .grid = dim(cdiv(hidden, 256), rows, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn hcMix(self: *const Kernels, x: u64, fn_w: u64, scale3: u64, base24: u64, out_pre: u64, out_post: u64, out_comb: u64, rows: u32, dim4: u32, iters: u32, eps: f32, hc_eps: f32, post_alpha: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(fn_w);
        try a.add(scale3);
        try a.add(base24);
        try a.add(out_pre);
        try a.add(out_post);
        try a.add(out_comb);
        try a.add(rows);
        try a.add(dim4);
        try a.add(iters);
        try a.add(eps);
        try a.add(hc_eps);
        try a.add(post_alpha);
        try hip.launch.launch(self.f_hc_mix, .{ .grid = dim(rows, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn hcMixFast(self: *const Kernels, x: u64, fn_w: u64, scale3: u64, base24: u64, part_buf: u64, out_pre: u64, out_post: u64, out_comb: u64, rows: u32, dim4: u32, parts: u32, iters: u32, eps: f32, hc_eps: f32, post_alpha: f32, s: Stream) Error!void {
        {
            var a: Args = .{};
            try a.add(x);
            try a.add(fn_w);
            try a.add(part_buf);
            try a.add(rows);
            try a.add(dim4);
            try a.add(parts);
            try hip.launch.launch(self.f_hc_mix_part, .{ .grid = dim(parts, rows, 1), .block = dim(64, 1, 1) }, s, &a);
        }
        {
            var a: Args = .{};
            try a.add(part_buf);
            try a.add(scale3);
            try a.add(base24);
            try a.add(out_pre);
            try a.add(out_post);
            try a.add(out_comb);
            try a.add(rows);
            try a.add(dim4);
            try a.add(parts);
            try a.add(iters);
            try a.add(eps);
            try a.add(hc_eps);
            try a.add(post_alpha);
            try hip.launch.launch(self.f_hc_mix_finish, .{ .grid = dim(rows, 1, 1), .block = dim(32, 1, 1) }, s, &a);
        }
    }

    pub fn hcPreNorm(self: *const Kernels, streams: u64, pre: u64, norm_w: u64, out: u64, rows: u32, hidden: u32, eps: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(streams);
        try a.add(pre);
        try a.add(norm_w);
        try a.add(out);
        try a.add(rows);
        try a.add(hidden);
        try a.add(eps);
        try hip.launch.launch(self.f_hc_pre_norm, .{ .grid = dim(rows, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn hcPost(self: *const Kernels, branch: u64, res: u64, post: u64, comb: u64, out: u64, rows: u32, hidden: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(branch);
        try a.add(res);
        try a.add(post);
        try a.add(comb);
        try a.add(out);
        try a.add(rows);
        try a.add(hidden);
        try hip.launch.launch(self.f_hc_post, .{ .grid = dim(cdiv(hidden, 256), rows, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn rmsnorm(self: *const Kernels, x: u64, w: u64, y: u64, rows: u32, d: u32, eps: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(y);
        try a.add(rows);
        try a.add(d);
        try a.add(eps);
        try hip.launch.launch(self.f_rmsnorm, .{ .grid = dim(rows, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn fp8Linear(self: *const Kernels, x: u64, w: u64, sc: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, nontemporal: bool, s: Stream) Error!void {
        if (m >= 16) {
            return self.fp8WmmaGemm(x, w, sc, out, m, n, k, w_stride, out_f32, s);
        }
        if (m >= 2 and m <= 6) {
            return self.fp8GemvMultiM(x, w, sc, out, m, n, k, w_stride, out_f32, nontemporal, s);
        }
        // Use 32-lane reduction for m == 1 so Phase 1, Phase 2 Raw, and Phase 2 DSpark (M=2..6)
        // share identical FP32 accumulation order (100% bit-exact T=0 token parity!)
        return self.fp8Gemv(x, w, sc, out, m, n, k, w_stride, out_f32, nontemporal, s);
    }

    pub fn fp8Gemv(self: *const Kernels, x: u64, w: u64, sc: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, nontemporal: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(sc);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(w_stride);
        try a.add(@as(u32, @intFromBool(out_f32)));
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_fp8_gemv, .{ .grid = dim(cdiv(n, 4), m, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn fp8GemvW16(self: *const Kernels, x: u64, w: u64, sc: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, nontemporal: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(sc);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(w_stride);
        try a.add(@as(u32, @intFromBool(out_f32)));
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_fp8_gemv_w16, .{ .grid = dim(cdiv(n, 16), m, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn fp8GemvW64(self: *const Kernels, x: u64, w: u64, sc: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, nontemporal: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(sc);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(w_stride);
        try a.add(@as(u32, @intFromBool(out_f32)));
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_fp8_gemv_w64, .{ .grid = dim(cdiv(n, 2), m, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn fp8GemvMultiM(self: *const Kernels, x: u64, w: u64, sc: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, nontemporal: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(sc);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(w_stride);
        try a.add(@as(u32, @intFromBool(out_f32)));
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_fp8_gemv_multi_m, .{ .grid = dim(cdiv(n, 4), 1, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn fp8SharedSwiglu(self: *const Kernels, x: u64, w1: u64, s1: u64, w3: u64, s3: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, limit: f32, nontemporal: bool, s: Stream) Error!void {
        // Unified 32-lane reduction across m=1..6 guarantees 0-ULP bit-exact T=0 parity between raw decode & DSpark verify!
        var a: Args = .{};
        try a.add(x);
        try a.add(w1);
        try a.add(s1);
        try a.add(w3);
        try a.add(s3);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(w_stride);
        try a.add(limit);
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_fp8_shared_swiglu, .{ .grid = dim(cdiv(n, 4), 1, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn fp8WmmaGemm(self: *const Kernels, x: u64, w: u64, sc: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(sc);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(w_stride);
        try a.add(@as(u32, @intFromBool(out_f32)));
        try hip.launch.launch(self.f_fp8_wmma, .{ .grid = dim(cdiv(n, 64), cdiv(m, 128), 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn fp8WoAGrp(self: *const Kernels, x: u64, w: u64, sc: u64, out: u64, m: u32, g: u32, n_g: u32, k_g: u32, w_stride: u32, nontemporal: bool, s: Stream) Error!void {
        if (m >= 16) {
            return self.fp8WoAWmma(x, w, sc, out, m, g, n_g, k_g, w_stride, s);
        }
        if (m >= 1 and m <= 6) {
            var a: Args = .{};
            try a.add(x);
            try a.add(w);
            try a.add(sc);
            try a.add(out);
            try a.add(m);
            try a.add(g);
            try a.add(n_g);
            try a.add(k_g);
            try a.add(w_stride);
            try a.add(@as(u32, @intFromBool(nontemporal)));
            return hip.launch.launch(self.f_fp8_wo_a_multi_m, .{ .grid = dim(cdiv(n_g, 4), 1, g), .block = dim(128, 1, 1) }, s, &a);
        }
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(sc);
        try a.add(out);
        try a.add(m);
        try a.add(g);
        try a.add(n_g);
        try a.add(k_g);
        try a.add(w_stride);
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_fp8_wo_a_grp, .{ .grid = dim(cdiv(n_g, 16), m, g), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn fp8WoAWmma(self: *const Kernels, x: u64, w: u64, sc: u64, out: u64, m: u32, g: u32, n_g: u32, k_g: u32, w_stride: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(sc);
        try a.add(out);
        try a.add(m);
        try a.add(g);
        try a.add(n_g);
        try a.add(k_g);
        try a.add(w_stride);
        try hip.launch.launch(self.f_fp8_wo_a_wmma, .{ .grid = dim(cdiv(n_g, 64), cdiv(m, 128), g), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn bf16Linear(self: *const Kernels, x: u64, w: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, nontemporal: bool, s: Stream) Error!void {
        if (m >= 16 and (k & 31) == 0) {
            return self.bf16WmmaGemm(x, w, out, m, n, k, w_stride, out_f32, s);
        }
        return self.bf16Gemv(x, w, out, m, n, k, w_stride, out_f32, nontemporal, s);
    }

    pub fn bf16Gemv(self: *const Kernels, x: u64, w: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, nontemporal: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(w_stride);
        try a.add(@as(u32, @intFromBool(out_f32)));
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_bf16_gemv, .{ .grid = dim(cdiv(n, 4), m, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn bf16WmmaGemm(self: *const Kernels, x: u64, w: u64, out: u64, m: u32, n: u32, k: u32, w_stride: u32, out_f32: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(w_stride);
        try a.add(@as(u32, @intFromBool(out_f32)));
        try hip.launch.launch(self.f_bf16_wmma, .{ .grid = dim(cdiv(n, 64), cdiv(m, 64), 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn mxfp4Gemv(self: *const Kernels, x: u64, w_codes: u64, w_scales: u64, out: u64, m: u32, n: u32, k: u32, out_f32: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w_codes);
        try a.add(w_scales);
        try a.add(out);
        try a.add(m);
        try a.add(n);
        try a.add(k);
        try a.add(@as(u32, @intFromBool(out_f32)));
        try hip.launch.launch(self.f_mxfp4_gemv, .{ .grid = dim(cdiv(n, 4), m, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn ropeInplace(self: *const Kernels, y: u64, pos: u64, cs: u64, rows: u32, heads: u32, head_dim: u32, max_pos: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(y);
        try a.add(pos);
        try a.add(cs);
        try a.add(rows);
        try a.add(heads);
        try a.add(head_dim);
        try a.add(max_pos);
        try hip.launch.launch(self.f_rope_inplace, .{ .grid = dim(heads, rows, 1), .block = dim(32, 1, 1) }, s, &a);
    }

    pub fn swaStore(self: *const Kernels, kv: u64, pos: u64, ring: u64, rows: u32, window: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(kv);
        try a.add(pos);
        try a.add(ring);
        try a.add(rows);
        try a.add(window - 1);
        try hip.launch.launch(self.f_swa_store, .{ .grid = dim(rows, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn compPool2(self: *const Kernels, kv_f32: u64, gate_f32: u64, carry: u64, carry_hist: u64, pos: u64, out_lat: u64, rows: u32, d: u32, save_hist: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(kv_f32);
        try a.add(gate_f32);
        try a.add(carry);
        try a.add(carry_hist);
        try a.add(pos);
        try a.add(out_lat);
        try a.add(rows);
        try a.add(d);
        try a.add(@as(u32, @intFromBool(save_hist)));
        try hip.launch.launch(self.f_comp_pool2, .{ .grid = dim(cdiv(d, 256), 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn compStore(self: *const Kernels, lat: u64, ik: u64, pos: u64, comp_pool: u64, ik_pool: u64, rows: u32, ratio: u32, max_comp: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(lat);
        try a.add(ik);
        try a.add(pos);
        try a.add(comp_pool);
        try a.add(ik_pool);
        try a.add(rows);
        try a.add(ratio);
        try a.add(max_comp);
        try hip.launch.launch(self.f_comp_store, .{ .grid = dim(rows, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn csa2IndexScore(self: *const Kernels, ixq: u64, ixw: u64, ik: u64, visible: u64, scores: u64, rows: u32, num_keys: u32, w_scale: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(ixq);
        try a.add(ixw);
        try a.add(ik);
        try a.add(visible);
        try a.add(scores);
        try a.add(rows);
        try a.add(num_keys);
        try a.add(w_scale);
        try hip.launch.launch(self.f_csa2_index_score, .{ .grid = dim(cdiv(num_keys, 4), rows, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn topk512(self: *const Kernels, scores: u64, visible: u64, selected: u64, rows: u32, width: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(scores);
        try a.add(visible);
        try a.add(selected);
        try a.add(width);
        try a.add(@as(c_int, 0));
        try hip.launch.launch(self.f_topk512, .{ .grid = dim(rows, 1, 1), .block = dim(1024, 1, 1) }, s, &a);
    }

    pub fn csa2GatherKv(self: *const Kernels, comp_pool: u64, sel: u64, out_kv: u64, out_sel: u64, total_slots: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(comp_pool);
        try a.add(sel);
        try a.add(out_kv);
        try a.add(out_sel);
        try a.add(total_slots);
        try hip.launch.launch(self.f_csa2_gather_kv, .{ .grid = dim(total_slots, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn csa2Attn(self: *const Kernels, q: u64, swa: u64, comp: u64, sel: u64, pos: u64, sink: u64, cs: u64, out: u64, rows: u32, heads: u32, window: u32, ring_mask: u32, has_comp: bool, ncomp_max: u32, scale: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(q);
        try a.add(swa);
        try a.add(comp);
        try a.add(sel);
        try a.add(pos);
        try a.add(sink);
        try a.add(cs);
        try a.add(out);
        try a.add(rows);
        try a.add(heads);
        try a.add(window);
        try a.add(ring_mask);
        try a.add(@as(u32, @intFromBool(has_comp)));
        try a.add(ncomp_max);
        try a.add(scale);
        try hip.launch.launch(self.f_csa2_attn, .{ .grid = dim(cdiv(heads, 4), rows, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn swigluBf16(self: *const Kernels, gate: u64, up: u64, out: u64, total: u32, limit: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(gate);
        try a.add(up);
        try a.add(out);
        try a.add(total);
        try a.add(limit);
        try hip.launch.launch(self.f_swiglu_bf16, .{ .grid = dim(cdiv(total, 256), 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn routeBackbone(self: *const Kernels, logits: u64, bias: u64, bias_vl: u64, image: u64, pick: u64, wts: u64, rows: u32, topk: u32, scale: f32, eps: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(logits);
        try a.add(bias);
        try a.add(bias_vl);
        try a.add(image);
        try a.add(@as(c_int, @intCast(rows)));
        try a.add(@as(c_int, @intCast(topk)));
        try a.add(scale);
        try a.add(eps);
        try a.add(pick);
        try a.add(wts);
        try a.add(@as(c_int, 0));
        try hip.launch.launch(self.f_route_backbone, .{ .grid = dim(cdiv(rows, 8), 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn routeDrafter(self: *const Kernels, logits: u64, bias: u64, bias_vl: u64, image: u64, pick: u64, wts: u64, rows: u32, topk: u32, scale: f32, eps: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(logits);
        try a.add(bias);
        try a.add(bias_vl);
        try a.add(image);
        try a.add(@as(c_int, @intCast(rows)));
        try a.add(@as(c_int, @intCast(topk)));
        try a.add(scale);
        try a.add(eps);
        try a.add(pick);
        try a.add(wts);
        try a.add(@as(c_int, 0));
        try hip.launch.launch(self.f_route_drafter, .{ .grid = dim(cdiv(rows, 8), 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn moePlan(self: *const Kernels, pick: u64, items: u64, members: u64, rows: u32, topk: u32, experts: u32, max_items: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(pick);
        try a.add(items);
        try a.add(members);
        try a.add(rows);
        try a.add(topk);
        try a.add(experts);
        try a.add(max_items);
        try hip.launch.launch(self.f_moe_plan, .{ .grid = dim(1, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn tfq6GuA8(self: *const Kernels, words: u64, scales: u64, su_sv: u64, metas: u64, x: u64, items: u64, members: u64, act_out: u64, dims: u32, inter: u32, experts: u32, item_count: u32, x_div: u32, x_stride: u32, limit: f32, mode: Tfq6Mode, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(words);
        try a.add(scales);
        try a.add(su_sv);
        try a.add(metas);
        try a.add(x);
        try a.add(items);
        try a.add(members);
        try a.add(act_out);
        try a.add(dims);
        try a.add(inter);
        try a.add(experts);
        try a.add(x_div);
        try a.add(x_stride);
        try a.add(@as(u32, @backingInt(tfq6_fmt.MoeActMode.swiglu_clamp)));
        try a.add(limit);
        try a.add(@as(f32, 0.0));
        try a.add(@as(u32, 0)); // BF16 in, BF16 out
        const func = switch (mode) {
            .a8 => self.f_tfq6_gu_a8,
            .bm8 => self.f_tfq6_gu_a8_bm8,
            .wmma => self.f_tfq6_gu_a8_wmma,
        };
        try hip.launch.launch(func, .{ .grid = dim(inter / 128, item_count, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn tfq6DownA8(self: *const Kernels, words: u64, scales: u64, su_sv: u64, metas: u64, act_in: u64, items: u64, members: u64, y_out: u64, dims: u32, inter: u32, experts: u32, item_count: u32, mode: Tfq6Mode, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(words);
        try a.add(scales);
        try a.add(su_sv);
        try a.add(metas);
        try a.add(act_in);
        try a.add(items);
        try a.add(members);
        try a.add(y_out);
        try a.add(dims);
        try a.add(inter);
        try a.add(experts);
        try a.add(@as(u32, 0)); // BF16 in, BF16 out
        const func = switch (mode) {
            .a8 => self.f_tfq6_down_a8,
            .bm8 => self.f_tfq6_down_a8_bm8,
            .wmma => self.f_tfq6_down_a8_wmma,
        };
        try hip.launch.launch(func, .{ .grid = dim(dims / 128, item_count, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn tfq6FusedWmma(
        self: *const Kernels,
        words: u64,
        scales: u64,
        su_sv: u64,
        metas: u64,
        x: u64,
        items: u64,
        members: u64,
        g_a8: u64,
        g_xsc: u64,
        u_a8: u64,
        u_xsc: u64,
        dn_a8: u64,
        dn_xsc: u64,
        y_out: u64,
        dims: u32,
        inter: u32,
        experts: u32,
        item_count: u32,
        x_div: u32,
        x_stride: u32,
        limit: f32,
        s: Stream,
    ) Error!void {
        {
            var a: Args = .{};
            try a.add(su_sv);
            try a.add(metas);
            try a.add(x);
            try a.add(items);
            try a.add(members);
            try a.add(g_a8);
            try a.add(g_xsc);
            try a.add(u_a8);
            try a.add(u_xsc);
            try a.add(dims);
            try a.add(experts);
            try a.add(x_div);
            try a.add(x_stride);
            try a.add(@as(u32, 0));
            try hip.launch.launch(self.f_tfq6_prep_gu_a8, .{ .grid = dim(dims / 128, item_count, 1), .block = dim(256, 1, 1) }, s, &a);
        }
        {
            var a: Args = .{};
            try a.add(words);
            try a.add(scales);
            try a.add(su_sv);
            try a.add(metas);
            try a.add(g_a8);
            try a.add(g_xsc);
            try a.add(u_a8);
            try a.add(u_xsc);
            try a.add(items);
            try a.add(dn_a8);
            try a.add(dn_xsc);
            try a.add(dims);
            try a.add(inter);
            try a.add(experts);
            try a.add(@as(u32, @backingInt(tfq6_fmt.MoeActMode.swiglu_clamp)));
            try a.add(limit);
            try a.add(@as(f32, 0.0));
            try a.add(@as(u32, 0));
            try hip.launch.launch(self.f_tfq6_gu_a8_wmma_fused, .{ .grid = dim(inter / 128, item_count, 1), .block = dim(512, 1, 1) }, s, &a);
        }
        {
            var a: Args = .{};
            try a.add(words);
            try a.add(scales);
            try a.add(su_sv);
            try a.add(metas);
            try a.add(dn_a8);
            try a.add(dn_xsc);
            try a.add(items);
            try a.add(members);
            try a.add(y_out);
            try a.add(dims);
            try a.add(inter);
            try a.add(experts);
            try a.add(@as(u32, 0));
            try hip.launch.launch(self.f_tfq6_down_a8_wmma_fused, .{ .grid = dim(dims / 128, item_count, 1), .block = dim(512, 1, 1) }, s, &a);
        }
    }

    pub fn moeCombine(self: *const Kernels, routed: u64, wts: u64, shared: u64, out: u64, rows: u32, hidden: u32, topk: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(routed);
        try a.add(wts);
        try a.add(shared);
        try a.add(out);
        try a.add(rows);
        try a.add(hidden);
        try a.add(topk);
        try hip.launch.launch(self.f_moe_combine, .{ .grid = dim(cdiv(hidden, 256), rows, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn mallPrefetch(self: *const Kernels, buf: u64, bytes: usize, policy: MallPolicy, sink: u64, s: Stream) Error!void {
        if (!policy.enable_dense_prefetch or bytes == 0) return;
        const n_words: u32 = @intCast(bytes / 4);
        const blocks: u32 = @min(256, cdiv(@intCast(bytes), 16384));
        var a: Args = .{};
        try a.add(buf);
        try a.add(n_words);
        try a.add(sink);
        try hip.launch.launch(self.f_mall_prefetch, .{ .grid = dim(blocks, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn argmaxF32(self: *const Kernels, logits: u64, out_id: u64, rows: u32, vocab: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(logits);
        try a.add(out_id);
        try a.add(rows);
        try a.add(vocab);
        try hip.launch.launch(self.f_argmax_f32, .{ .grid = dim(rows, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn q4HeadBuild(self: *const Kernels, w_bf16: u64, q4_codes: u64, q4_params: u64, q4_bounds: u64, v: u32, k: u32, w_stride: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(w_bf16);
        try a.add(q4_codes);
        try a.add(q4_params);
        try a.add(q4_bounds);
        try a.add(v);
        try a.add(k);
        try a.add(w_stride);
        try hip.launch.launch(self.f_q4_head_build, .{ .grid = dim(cdiv(v, 4), 1, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn q4HeadPrep(self: *const Kernels, x: u64, h_ev: u64, h_od: u64, h_sc: u64, h_sum_f: u64, h_norms: u64, l_max: u64, surv_cnt: u64, m: u32, k: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(h_ev);
        try a.add(h_od);
        try a.add(h_sc);
        try a.add(h_sum_f);
        try a.add(h_norms);
        try a.add(l_max);
        try a.add(surv_cnt);
        try a.add(m);
        try a.add(k);
        try hip.launch.launch(self.f_q4_head_prep, .{ .grid = dim(m, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn q4HeadScreen(self: *const Kernels, q4_codes: u64, q4_params: u64, q4_bounds: u64, h_ev: u64, h_od: u64, h_sc: u64, h_sum_f: u64, h_norms: u64, s_hi: u64, l_max: u64, m: u32, v: u32, k: u32, nontemporal: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(q4_codes);
        try a.add(q4_params);
        try a.add(q4_bounds);
        try a.add(h_ev);
        try a.add(h_od);
        try a.add(h_sc);
        try a.add(h_sum_f);
        try a.add(h_norms);
        try a.add(s_hi);
        try a.add(l_max);
        try a.add(m);
        try a.add(v);
        try a.add(k);
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_q4_head_screen, .{ .grid = dim(cdiv(v, 4), 1, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn q4HeadCollect(self: *const Kernels, s_hi: u64, l_max: u64, surv_idx: u64, surv_cnt: u64, m: u32, v: u32, max_surv: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(s_hi);
        try a.add(l_max);
        try a.add(surv_idx);
        try a.add(surv_cnt);
        try a.add(m);
        try a.add(v);
        try a.add(max_surv);
        try hip.launch.launch(self.f_q4_head_collect, .{ .grid = dim(cdiv(v, 256), m, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn q4HeadRescore(self: *const Kernels, x: u64, w_bf16: u64, surv_idx: u64, surv_cnt: u64, surv_val: u64, m: u32, k: u32, w_stride: u32, max_surv: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w_bf16);
        try a.add(surv_idx);
        try a.add(surv_cnt);
        try a.add(surv_val);
        try a.add(m);
        try a.add(k);
        try a.add(w_stride);
        try a.add(max_surv);
        try hip.launch.launch(self.f_q4_head_rescore, .{ .grid = dim(cdiv(max_surv, 4), m, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn q4HeadPick(self: *const Kernels, surv_idx: u64, surv_val: u64, surv_cnt: u64, out_id: u64, m: u32, max_surv: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(surv_idx);
        try a.add(surv_val);
        try a.add(surv_cnt);
        try a.add(out_id);
        try a.add(m);
        try a.add(max_surv);
        try hip.launch.launch(self.f_q4_head_pick, .{ .grid = dim(m, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn hcMean(self: *const Kernels, streams: u64, taps: u64, rows: u32, hidden: u32, tap_idx: u32, tap_stride: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(streams);
        try a.add(taps);
        try a.add(rows);
        try a.add(hidden);
        try a.add(tap_idx);
        try a.add(tap_stride);
        try hip.launch.launch(self.f_hc_mean, .{ .grid = dim(cdiv(hidden, 256), rows, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn dsparkRingStore(self: *const Kernels, kv: u64, dest: u64, ring: u64, rows: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(kv);
        try a.add(dest);
        try a.add(ring);
        try a.add(rows);
        try hip.launch.launch(self.f_dspark_ring_store, .{ .grid = dim(rows, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn dsparkAttn(self: *const Kernels, q: u64, ring: u64, sink: u64, cs: u64, out: u64, block_len: u32, heads: u32, window: u32, first_mod: u32, ctx_count: u32, start_pos: u32, scale: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(q);
        try a.add(ring);
        try a.add(sink);
        try a.add(cs);
        try a.add(out);
        try a.add(block_len);
        try a.add(heads);
        try a.add(window);
        try a.add(first_mod);
        try a.add(ctx_count);
        try a.add(start_pos);
        try a.add(scale);
        try hip.launch.launch(self.f_dspark_attn, .{ .grid = dim(cdiv(heads, 4), block_len, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn mxfp4MoeGu(self: *const Kernels, x: u64, w1c: u64, w1s: u64, w3c: u64, w3s: u64, pick: u64, act: u64, rows: u32, topk: u32, inter: u32, dims: u32, experts: u32, limit: f32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x);
        try a.add(w1c);
        try a.add(w1s);
        try a.add(w3c);
        try a.add(w3s);
        try a.add(pick);
        try a.add(act);
        try a.add(rows);
        try a.add(topk);
        try a.add(inter);
        try a.add(dims);
        try a.add(experts);
        try a.add(limit);
        try hip.launch.launch(self.f_mxfp4_moe_gu, .{ .grid = dim(cdiv(inter, 4), rows * topk, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn mxfp4MoeDown(self: *const Kernels, act: u64, w2c: u64, w2s: u64, pick: u64, out: u64, rows: u32, topk: u32, dims: u32, inter: u32, experts: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(act);
        try a.add(w2c);
        try a.add(w2s);
        try a.add(pick);
        try a.add(out);
        try a.add(rows);
        try a.add(topk);
        try a.add(dims);
        try a.add(inter);
        try a.add(experts);
        try hip.launch.launch(self.f_mxfp4_moe_down, .{ .grid = dim(cdiv(dims, 4), rows * topk, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn q4HeadLogitsM(self: *const Kernels, q4_codes: u64, q4_params: u64, h_ev: u64, h_od: u64, h_sc: u64, h_sum_f: u64, out_logits: u64, m: u32, v: u32, k: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(q4_codes);
        try a.add(q4_params);
        try a.add(h_ev);
        try a.add(h_od);
        try a.add(h_sc);
        try a.add(h_sum_f);
        try a.add(out_logits);
        try a.add(m);
        try a.add(v);
        try a.add(k);
        try hip.launch.launch(self.f_q4_head_logits_m, .{ .grid = dim(cdiv(v, 4), 1, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn topk64F32(self: *const Kernels, logits: u64, p_val: u64, p_idx: u64, out_val: u64, out_idx: u64, m: u32, v: u32, s: Stream) Error!void {
        {
            var a: Args = .{};
            try a.add(logits);
            try a.add(p_val);
            try a.add(p_idx);
            try a.add(m);
            try a.add(v);
            try hip.launch.launch(self.f_topk64_part1, .{ .grid = dim(64, m, 1), .block = dim(256, 1, 1) }, s, &a);
        }
        {
            var a: Args = .{};
            try a.add(p_val);
            try a.add(p_idx);
            try a.add(out_val);
            try a.add(out_idx);
            try a.add(m);
            try hip.launch.launch(self.f_topk64_part2, .{ .grid = dim(m, 1, 1), .block = dim(256, 1, 1) }, s, &a);
        }
    }

    pub fn i8HeadBuild(self: *const Kernels, w_bf16: u64, i8_codes: u64, i8_scales: u64, i8_bounds: u64, v: u32, k: u32, w_stride: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(w_bf16);
        try a.add(i8_codes);
        try a.add(i8_scales);
        try a.add(i8_bounds);
        try a.add(v);
        try a.add(k);
        try a.add(w_stride);
        try hip.launch.launch(self.f_i8_head_build, .{ .grid = dim(cdiv(v, 4), 1, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn i8HeadPrep(self: *const Kernels, x_bf16: u64, h_i8: u64, h_sc: u64, h_norms: u64, l_max: u64, surv_cnt: u64, m: u32, k: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(x_bf16);
        try a.add(h_i8);
        try a.add(h_sc);
        try a.add(h_norms);
        try a.add(l_max);
        try a.add(surv_cnt);
        try a.add(m);
        try a.add(k);
        try hip.launch.launch(self.f_i8_head_prep, .{ .grid = dim(m, 1, 1), .block = dim(256, 1, 1) }, s, &a);
    }

    pub fn i8HeadScreen(self: *const Kernels, i8_codes: u64, i8_scales: u64, i8_bounds: u64, h_i8: u64, h_sc: u64, h_norms: u64, s_hi: u64, l_max: u64, m: u32, v: u32, k: u32, nontemporal: bool, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(i8_codes);
        try a.add(i8_scales);
        try a.add(i8_bounds);
        try a.add(h_i8);
        try a.add(h_sc);
        try a.add(h_norms);
        try a.add(s_hi);
        try a.add(l_max);
        try a.add(m);
        try a.add(v);
        try a.add(k);
        try a.add(@as(u32, @intFromBool(nontemporal)));
        try hip.launch.launch(self.f_i8_head_screen, .{ .grid = dim(cdiv(v, 4), 1, 1), .block = dim(128, 1, 1) }, s, &a);
    }

    pub fn i8HeadLogitsM(self: *const Kernels, i8_codes: u64, i8_scales: u64, h_i8: u64, h_sc: u64, out_logits: u64, m: u32, v: u32, k: u32, s: Stream) Error!void {
        var a: Args = .{};
        try a.add(i8_codes);
        try a.add(i8_scales);
        try a.add(h_i8);
        try a.add(h_sc);
        try a.add(out_logits);
        try a.add(m);
        try a.add(v);
        try a.add(k);
        try hip.launch.launch(self.f_i8_head_logits_m, .{ .grid = dim(cdiv(v, 4), 1, 1), .block = dim(128, 1, 1) }, s, &a);
    }
};

test "dsv41 hip channel-safe stride breaks 2048 B LPDDR5X interleave aliasing" {
    // H=5120 -> 10,240 B = 5 * 2048 B -> conflict!
    try std.testing.expect(isChannelConflictBytes(5120 * 2));
    try std.testing.expectEqual(@as(u32, 5184), channelSafeStrideBf16(5120, 64));
    try std.testing.expect(!isChannelConflictBytes(channelSafeStrideBf16(5120, 64) * 2));
    try std.testing.expectEqual(@as(u32, 5248), channelSafeStrideBf16(5120, 128));
    // Non-conflict shapes stay unpadded
    try std.testing.expect(!isChannelConflictBytes(512 * 2));
    try std.testing.expectEqual(@as(u32, 512), channelSafeStrideBf16(512, 64));
    try std.testing.expectEqual(@as(u32, 1280), channelSafeStrideBf16(1280, 64));
    // FP8 channel-safe stride breaks 2048 B aliasing on wo_a (4096) & wo_b (8192)
    try std.testing.expectEqual(@as(u32, 4224), channelSafeStrideFp8(4096));
    try std.testing.expectEqual(@as(u32, 8320), channelSafeStrideFp8(8192));
    try std.testing.expectEqual(@as(u32, 1280), channelSafeStrideFp8(1280));
    try std.testing.expectEqual(@as(u32, 5120), channelSafeStrideFp8(5120));
}

test "dsv41 hip sparse-gated 32 MiB MALL policy gates off at >= 8192 ctx or multi-stream" {
    const short_p = MallPolicy.forContext(2048, 1);
    try std.testing.expect(short_p.enable_dense_prefetch);
    try std.testing.expect(short_p.use_nontemporal_cold);

    const deep_p = MallPolicy.forContext(8192, 1);
    try std.testing.expect(!deep_p.enable_dense_prefetch);
    try std.testing.expect(!deep_p.use_nontemporal_cold);

    const multi_p = MallPolicy.forContext(1024, 2);
    try std.testing.expect(!multi_p.enable_dense_prefetch);
    try std.testing.expect(!multi_p.use_nontemporal_cold);
}
