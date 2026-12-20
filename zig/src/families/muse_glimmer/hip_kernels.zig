//! Muse-Glimmer-1.5-30B HIP kernel module loader and launch helpers.
const std = @import("std");
const hip = @import("hip");
const cfg_mod = @import("cuda_config.zig");
const Dtype = cfg_mod.Dtype;

pub const ops_threads: u32 = 256;
pub const attn_threads: u32 = 128;
pub const attn_warps_per_block: u32 = attn_threads / 32;
pub const attn_splitk_partial_threads: u32 = 256;
pub const attn_splitk_reduce_threads: u32 = 128;
pub const attn_max_splits: u32 = 128;
pub const vis_patch_threads: u32 = 128;
pub const vis_norm_threads: u32 = 256;
pub const vis_elem_bx: u32 = 32;
pub const vis_elem_by: u32 = 8;
pub const vis_attn_threads: u32 = 128;

pub const KernelSpec = struct {
    image: []const u8,
    symbol: [:0]const u8,
    threads: u32,
};

pub const vision_contracts = [_]KernelSpec{
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_patch_embed", .threads = vis_patch_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_layer_norm", .threads = vis_norm_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_rms_norm_weightless", .threads = vis_norm_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_add_bias", .threads = vis_elem_bx * vis_elem_by },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_bias_gelu", .threads = vis_elem_bx * vis_elem_by },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_gelu", .threads = vis_elem_bx * vis_elem_by },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_bias_res_add", .threads = vis_elem_bx * vis_elem_by },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_permute", .threads = vis_elem_bx * vis_elem_by },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_rope2d", .threads = vis_elem_bx * vis_elem_by },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_attn", .threads = vis_attn_threads },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_video_pool", .threads = vis_elem_bx * vis_elem_by },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_vis_pixel_shuffle", .threads = vis_elem_bx * vis_elem_by },
    .{ .image = "muse_glimmer_vision", .symbol = "tf_mg_embed_override", .threads = vis_elem_bx * vis_elem_by },
};

/// Adaptive Split-KV split count matching CUDA Lane C `chooseSplits` for HIP wave32/wave64.
pub fn chooseSplits(rows: u32, kv_heads: u32, max_len: u64, cu_count: u32) u32 {
    if (rows == 0 or kv_heads == 0 or max_len == 0) return 1;
    const base_blocks: u64 = @as(u64, rows) * @as(u64, kv_heads);
    const target_blocks: u64 = if (cu_count > 0) @as(u64, cu_count) * 2 else 80;
    var splits: u64 = (target_blocks + base_blocks - 1) / base_blocks;
    const max_by_len: u64 = @max(@as(u64, 1), (max_len + 63) / 64);
    if (splits > max_by_len) splits = max_by_len;
    if (splits > attn_max_splits) splits = attn_max_splits;
    if (splits < 1) splits = 1;
    return @intCast(splits);
}

pub const Ops = struct {
    ops_mod: hip.Module,
    attn_mod: hip.Module,
    embed_lookup: hip.Function,
    rmsnorm: hip.Function,
    post_norm_residual: hip.Function,
    rope_neox_kv_write: hip.Function,
    attn_gate_sigmoid: hip.Function,
    swiglu: hip.Function,
    logit_softcap: hip.Function,
    argmax_f32: hip.Function,
    gqa_decode_gated: hip.Function,
    gqa_decode_splitk_partial: hip.Function,
    gqa_decode_splitk_reduce: hip.Function,

    pub fn load(r: *const hip.Runtime) !Ops {
        const ops_img = hip.kernels.images[@intFromEnum(hip.kernels.Group.muse_glimmer_ops)];
        const attn_img = hip.kernels.images[@intFromEnum(hip.kernels.Group.muse_glimmer_attn)];
        var ops_mod = try hip.Module.load(r, ops_img);
        errdefer ops_mod.unload();
        var attn_mod = try hip.Module.load(r, attn_img);
        errdefer attn_mod.unload();
        return .{
            .ops_mod = ops_mod,
            .attn_mod = attn_mod,
            .embed_lookup = try ops_mod.function("tf_mg_embed_lookup"),
            .rmsnorm = try ops_mod.function("tf_mg_rmsnorm"),
            .post_norm_residual = try ops_mod.function("tf_mg_post_norm_residual"),
            .rope_neox_kv_write = try ops_mod.function("tf_mg_rope_neox_kv_write"),
            .attn_gate_sigmoid = try ops_mod.function("tf_mg_attn_gate_sigmoid"),
            .swiglu = try ops_mod.function("tf_mg_swiglu"),
            .logit_softcap = try ops_mod.function("tf_mg_logit_softcap"),
            .argmax_f32 = try ops_mod.function("tf_mg_argmax_f32"),
            .gqa_decode_gated = try attn_mod.function("tf_mg_gqa_decode_gated"),
            .gqa_decode_splitk_partial = try attn_mod.function("tf_mg_gqa_decode_splitk_partial"),
            .gqa_decode_splitk_reduce = try attn_mod.function("tf_mg_gqa_decode_splitk_reduce"),
        };
    }

    pub fn unload(o: *Ops) void {
        o.attn_mod.unload();
        o.ops_mod.unload();
        o.* = undefined;
    }

    pub fn launchEmbed(
        o: *const Ops,
        s: hip.Stream,
        rows: u32,
        table: u64,
        ids: u64,
        out: u64,
        hidden: u32,
        vocab: u32,
        eps: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(table);
        try a.add(ids);
        try a.add(out);
        try a.add(@as(i32, @intCast(hidden)));
        try a.add(@as(i32, @intCast(vocab)));
        try a.add(eps);
        try a.add(dtype.isFp16());
        try hip.launch.launch(o.embed_lookup, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchRmsNorm(
        o: *const Ops,
        s: hip.Stream,
        rows: u32,
        x: u64,
        x_is_f32: bool,
        w: u64,
        out: u64,
        hidden: u32,
        eps: f32,
        centered: bool,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(x);
        try a.add(@as(i32, if (x_is_f32) 1 else 0));
        try a.add(w);
        try a.add(out);
        try a.add(@as(i32, @intCast(hidden)));
        try a.add(eps);
        try a.add(@as(i32, if (centered) 1 else 0));
        try a.add(dtype.isFp16());
        try hip.launch.launch(o.rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchCenteredRmsNorm(o: *const Ops, s: hip.Stream, rows: u32, x: u64, x_is_f32: bool, w: u64, out: u64, hidden: u32, eps: f32, dtype: Dtype) !void {
        return o.launchRmsNorm(s, rows, x, x_is_f32, w, out, hidden, eps, true, dtype);
    }

    pub fn launchPostNormResidual(
        o: *const Ops,
        s: hip.Stream,
        rows: u32,
        residual: u64,
        sublayer: u64,
        post_w: u64,
        next_w: u64,
        next_out: u64,
        hidden: u32,
        post_eps: f32,
        next_eps: f32,
        next_centered: bool,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(residual);
        try a.add(sublayer);
        try a.add(post_w);
        try a.add(next_w);
        try a.add(next_out);
        try a.add(@as(i32, @intCast(hidden)));
        try a.add(post_eps);
        try a.add(next_eps);
        try a.add(@as(i32, if (next_centered) 1 else 0));
        try a.add(dtype.isFp16());
        try hip.launch.launch(o.post_norm_residual, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchRopeKvWrite(
        o: *const Ops,
        s: hip.Stream,
        rows: u32,
        q_io: u64,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        positions: u64,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        kv_slots: u64,
        ring_window: u32,
        rope_theta: f64,
        qk_scale: f32,
        eps: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(q_io);
        try a.add(k_in);
        try a.add(v_in);
        try a.add(k_cache);
        try a.add(v_cache);
        try a.add(positions);
        try a.add(@as(i32, @intCast(q_heads)));
        try a.add(@as(i32, @intCast(kv_heads)));
        try a.add(@as(i32, @intCast(head_dim)));
        try a.add(@as(i64, @intCast(kv_slots)));
        try a.add(@as(i32, @intCast(ring_window)));
        try a.add(rope_theta);
        try a.add(qk_scale);
        try a.add(eps);
        try a.add(dtype.isFp16());
        try hip.launch.launch(o.rope_neox_kv_write, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchSwiglu(o: *const Ops, s: hip.Stream, gate: u64, up: u64, out: u64, count: u64, dtype: Dtype) !void {
        if (count == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(gate);
        try a.add(up);
        try a.add(out);
        try a.add(@as(i64, @intCast(count)));
        try a.add(dtype.isFp16());
        const blocks: u32 = @intCast((count + ops_threads - 1) / ops_threads);
        try hip.launch.launch(o.swiglu, .{ .grid = .{ .x = blocks }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchLogitSoftcap(o: *const Ops, s: hip.Stream, logits: u64, count: u64, output_multiplier: f32, softcap: f32) !void {
        if (count == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(logits);
        try a.add(@as(i64, @intCast(count)));
        try a.add(output_multiplier);
        try a.add(softcap);
        const blocks: u32 = @intCast((count + ops_threads - 1) / ops_threads);
        try hip.launch.launch(o.logit_softcap, .{ .grid = .{ .x = blocks }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchArgmaxF32(
        o: *const Ops,
        s: hip.Stream,
        rows: u32,
        logits: u64,
        out_tokens: u64,
        out_nonfinite: u64,
        vocab: u32,
    ) !void {
        if (rows == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(logits);
        try a.add(out_tokens);
        try a.add(out_nonfinite);
        try a.add(@as(i32, @intCast(vocab)));
        try hip.launch.launch(o.argmax_f32, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchGqaDecodeGated(
        o: *const Ops,
        s: hip.Stream,
        rows: u32,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        gate: u64,
        out: u64,
        positions: u64,
        q_heads: u32,
        kv_heads: u32,
        kv_slots: u64,
        ring_window: u32,
        sm_scale: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: hip.launch.Args = .{};
        try a.add(q);
        try a.add(k_cache);
        try a.add(v_cache);
        try a.add(gate);
        try a.add(out);
        try a.add(positions);
        try a.add(@as(i32, @intCast(q_heads)));
        try a.add(@as(i32, @intCast(kv_heads)));
        try a.add(@as(i64, @intCast(kv_slots)));
        try a.add(@as(i32, @intCast(ring_window)));
        try a.add(sm_scale);
        try a.add(dtype.isFp16());
        const head_blocks = (q_heads + attn_warps_per_block - 1) / attn_warps_per_block;
        try hip.launch.launch(o.gqa_decode_gated, .{ .grid = .{ .x = head_blocks, .y = rows }, .block = .{ .x = attn_threads } }, s, &a);
    }

    /// Launch Split-KV Flash-Decoding partial pass (`tf_mg_gqa_decode_splitk_partial`).
    /// Grid: `(kv_heads, splits, rows)`, Block: `(256, 1, 1)`.
    pub fn launchGqaDecodeSplitkPartial(
        o: *const Ops,
        s: hip.Stream,
        rows: u32,
        splits: u32,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        partial_o: u64,
        partial_m: u64,
        partial_l: u64,
        positions: u64,
        q_heads: u32,
        kv_heads: u32,
        kv_slots: u64,
        ring_window: u32,
        sm_scale: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0 or splits == 0) return;
        std.debug.assert(splits <= attn_max_splits);
        std.debug.assert(kv_heads > 0 and (q_heads % kv_heads) == 0);
        var a1: hip.launch.Args = .{};
        try a1.add(q);
        try a1.add(k_cache);
        try a1.add(v_cache);
        try a1.add(partial_o);
        try a1.add(partial_m);
        try a1.add(partial_l);
        try a1.add(positions);
        try a1.add(@as(i32, @intCast(q_heads)));
        try a1.add(@as(i32, @intCast(kv_heads)));
        try a1.add(@as(i64, @intCast(kv_slots)));
        try a1.add(@as(i32, @intCast(ring_window)));
        try a1.add(sm_scale);
        try a1.add(dtype.isFp16());
        try a1.add(@as(i32, @intCast(splits)));
        try hip.launch.launch(
            o.gqa_decode_splitk_partial,
            .{ .grid = .{ .x = kv_heads, .y = splits, .z = rows }, .block = .{ .x = attn_splitk_partial_threads } },
            s,
            &a1,
        );
    }

    /// Launch Split-KV Flash-Decoding reduce + fused sigmoid output gate (`tf_mg_gqa_decode_splitk_reduce`).
    /// Grid: `(q_heads, 1, rows)`, Block: `(128, 1, 1)`.
    pub fn launchGqaDecodeSplitkReduce(
        o: *const Ops,
        s: hip.Stream,
        rows: u32,
        splits: u32,
        partial_o: u64,
        partial_m: u64,
        partial_l: u64,
        gate: u64,
        out: u64,
        positions: u64,
        q_heads: u32,
        kv_slots: u64,
        dtype: Dtype,
    ) !void {
        if (rows == 0 or splits == 0) return;
        std.debug.assert(splits <= attn_max_splits);
        var a2: hip.launch.Args = .{};
        try a2.add(partial_o);
        try a2.add(partial_m);
        try a2.add(partial_l);
        try a2.add(gate);
        try a2.add(out);
        try a2.add(positions);
        try a2.add(@as(i32, @intCast(q_heads)));
        try a2.add(@as(i64, @intCast(kv_slots)));
        try a2.add(@as(i32, @intCast(splits)));
        try a2.add(dtype.isFp16());
        try hip.launch.launch(
            o.gqa_decode_splitk_reduce,
            .{ .grid = .{ .x = q_heads, .y = 1, .z = rows }, .block = .{ .x = attn_splitk_reduce_threads } },
            s,
            &a2,
        );
    }
};
