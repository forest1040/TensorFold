//! model: executeErgo in their own module.
const owner_mod = @import("model.zig");
const tfq5_mod = @import("tfq5.zig");
const ArgmaxParams = owner_mod.ArgmaxParams;
const ErgoAttnParams = owner_mod.ErgoAttnParams;
const ErgoM5AttnParams = owner_mod.ErgoM5AttnParams;
const ErgoSplitAttnParams = owner_mod.ErgoSplitAttnParams;
const ErgoEmbedParams = owner_mod.ErgoEmbedParams;
const ErgoExpertCombineParams = owner_mod.ErgoExpertCombineParams;
const ErgoQkRopeParams = owner_mod.ErgoQkRopeParams;
const ErgoResidualNormParams = owner_mod.ErgoResidualNormParams;
const ErgoRouterParams = owner_mod.ErgoRouterParams;
const ErgoRowSumsParams = owner_mod.ErgoRowSumsParams;
const ErgoAneLayoutParams = owner_mod.ErgoAneLayoutParams;
const ErgoRowKvDesc = owner_mod.ErgoRowKvDesc;
const SparseIndexParams = owner_mod.SparseIndexParams;
const SparseNmParams = owner_mod.SparseNmParams;
const ergo_ane_mod = owner_mod.ergo_ane_mod;
const Model = owner_mod.Model;
const Tfq5MoeParams = owner_mod.Tfq5MoeParams;
const Sioq7MoeParams = owner_mod.Sioq7MoeParams;
const ergo_mod = owner_mod.ergo_mod;
const nowMs = owner_mod.nowMs;
const dispatchQk = owner_mod.Model.dispatchQk;
const std = owner_mod.std;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn tf_ane_dspark_enqueue_async(
    handle: ?*anyopaque,
    gpu_cpu_ev: ?*anyopaque,
    wait_val: u64,
    wait_fn: *const fn (?*anyopaque, u64) callconv(.c) void,
    taps_base: [*]const u16,
    taps_layer_stride_bytes: usize,
    row_start: u32,
    n_rows: u32,
    kv_out_bf16: [*]u16,
    kv_out_layer_stride_elems: usize,
) void;
extern "c" fn tf_ane_dspark_wait(handle: ?*anyopaque) void;

fn ergoAneSlices(rows: u32, total_slices: u32) u32 {
    if (getenv("MLX_TF_ERGO_ANE_PCT")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseInt(u32, s, 10)) |pct| {
            if (pct == 0) return 0;
            const clamped = @min(pct, 100);
            return @max(1, @min(total_slices, (total_slices * clamped + 50) / 100));
        } else |_| {}
    }
    // Hybrid ANE + GPU Shared-Expert Split:
    // For rows <= 1024 (<=8 slices), ANE finishes before GPU Routed MoE -> 100% ANE.
    // For rows > 1024 (pp2K/pp4K), ANE's ~4.17 ms/slice/layer floor exceeds GPU Routed MoE,
    // so solve ANE(a) == GPU_non_shared(S) + GPU_shared(S - a) analytically:
    //   262.5*a = (750 + 180*S) + 50*(S - a)  =>  a = (750 + 230*S) / 313
    // Hits 14/16 slices at pp2K and 25/32 slices at pp4K with 0 extra RAM and 0 KL delta.
    if (rows <= 1024 or total_slices <= 8) return total_slices;
    return @max(1, @min(total_slices, (750 + 230 * total_slices) / 313));
}

fn ergoProfileEnabled() bool {
    const raw = getenv("MLX_TF_ERGO_PROFILE") orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

fn ergoCommitEvery(is_m4: bool, num_layers: usize) usize {
    if (getenv("MLX_TF_ERGO_COMMIT_EVERY")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseInt(usize, s, 10)) |v| {
            if (v >= 1 and v <= num_layers) return v;
        } else |_| {}
    }
    return if (is_m4 and num_layers >= 48) 8 else num_layers;
}

fn ergoStopLayer(num_layers: usize) usize {
    if (getenv("MLX_TF_STOP_LAYER")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseInt(usize, s, 10)) |v| {
            if (v >= 1 and v <= num_layers) return v;
        } else |_| {}
    }
    return num_layers;
}

fn q8ArgmaxUseSk8() bool {
    const raw = getenv("MLX_TF_Q8_SK") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "4");
}

fn sioq7PreFwhtEnabled() bool {
    if (getenv("MLX_TF_SIOQ7_PRE_FWHT")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        return true;
    }
    return true;
}

fn sioq7DnI8Enabled(rows: u32) bool {
    _ = rows;
    if (getenv("MLX_TF_ERGO_DN_I8")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        return false;
    }
    // Opt-in only: failed the 65,472-tok BF16 Gold KL gate (0.036502 > 0.0345 vs 0.034176 baseline)
    // and regressed chunk=1024 prefill (359.2 vs 372.8 tok/s) despite +3.0% at pp512.
    return false;
}

fn ergoM5AttnEnabled() bool {
    if (getenv("MLX_TF_ERGO_M5_ATTN")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        return true;
    }
    return true;
}

fn sioq7NaxBmOverride() u32 {
    if (getenv("MLX_TF_SIOQ7_NAX_BM")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "16")) return 16;
        if (std.mem.eql(u8, s, "32")) return 32;
        if (std.mem.eql(u8, s, "64")) return 64;
        if (std.mem.eql(u8, s, "128")) return 128;
    }
    return 0;
}

fn sioq7TmCap() u32 {
    if (getenv("MLX_TF_SIOQ7_TM_CAP")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "4")) return 4;
        if (std.mem.eql(u8, s, "8")) return 8;
    }
    return 4;
}

fn sioq7XrotF16() bool {
    if (getenv("MLX_TF_SIOQ7_XROT_F16")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        return true;
    }
    return true;
}

fn sioq7SplitK() u32 {
    if (getenv("MLX_TF_SIOQ7_SK")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "4")) return 4;
        if (std.mem.eql(u8, s, "8")) return 8;
        if (std.mem.eql(u8, s, "32")) return 32;
    }
    return 16;
}

const ErgoProfileStats = struct {
    embed: f64 = 0,
    wqkv: f64 = 0,
    qk_rope: f64 = 0,
    attn: f64 = 0,
    wo: f64 = 0,
    res1: f64 = 0,
    dense_ffn: f64 = 0,
    router: f64 = 0,
    moe_bucket: f64 = 0,
    moe_up: f64 = 0,
    moe_down: f64 = 0,
    moe_combine: f64 = 0,
    shared_up: f64 = 0,
    shared_down: f64 = 0,
    res2: f64 = 0,
    taps: f64 = 0,
    lm_head: f64 = 0,
    routed_nz: u64 = 0,
    routed_tot: u64 = 0,
    shared_nz: u64 = 0,
    shared_tot: u64 = 0,
    routed_layer_min_pct: f64 = 100.0,
    routed_layer_max_pct: f64 = 0.0,
};

fn dispatchErgoLinear(
    self: *const Model,
    enc: *owner_mod.mtl.Encoder,
    x: owner_mod.BufferRef,
    lw: owner_mod.LinearWeight,
    y: owner_mod.BufferRef,
    rows: u32,
) void {
    switch (lw) {
        .qk4 => |qm| {
            const ep = self.p.ergo.?;
            enc.setPipeline(ep.row_sums);
            enc.setRef(x, 0);
            enc.setBuffer(self.sums_buf, 0, 1);
            enc.setValue(ErgoRowSumsParams{
                .rows = rows,
                .width = qm.k,
                .sums_stride = @intCast(self.sums_stride),
            }, 2);
            enc.dispatchGroups(.{ .width = qm.k / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
            // Always use qk_16 for rows <= 16 (use_qmv_1 = false) so M=1 and M=9 are 0-ULP identical!
            @import("model_qk_flags.zig").Methods.dispatchQk4Opt(self, enc, x, qm, self.sums_buf.view(0), y, rows, 1, false, false);
        },
        else => self.dispatchQk(enc, x, lw, self.sums_buf.view(0), y, rows, 1),
    }
}

fn flushTimed(self: *Model, cb: *owner_mod.mtl.CommandBuffer, enc: *owner_mod.mtl.Encoder, acc: *f64) !void {
    const t0 = nowMs();
    enc.end();
    cb.commit();
    try self.ctx.waitIdle();
    acc.* += nowMs() - t0;
    cb.* = self.ctx.beginCommandBuffer();
    enc.* = cb.beginCompute();
}

pub const Methods = struct {
    pub fn executeErgo(
        self: *Model,
        rows: u32,
        want_logits: bool,
        all_row_logits: bool,
        need_full_logits: bool,
        t_start: f64,
    ) !void {
        if (ergoProfileEnabled()) {
            return executeErgoProfiled(self, rows, want_logits, all_row_logits, need_full_logits, t_start);
        }
        if (self.ane_dspark_pending and self.ane_dspark_ctx != null) {
            tf_ane_dspark_wait(self.ane_dspark_ctx);
        }
        self.ane_dspark_pending = false;
        self.ane_dspark_last_rows = 0;
        const c = self.c;
        const ep = self.p.ergo.?;
        const commit_every: usize = ergoCommitEvery(self.ctx.isMetal4(), c.num_layers);
        const H: u32 = @intCast(c.hidden_size);
        const hd: u32 = @intCast(c.head_dim);
        const qkv_stride: u32 = @intCast(c.num_heads * c.head_dim + 2 * c.num_kv_heads * c.head_dim);
        const local_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        // qk_scale: Q and K each, bf16, on global layers; inv_freq_buf: each row's fp32 cos/sin from cached inv_freq
        const qk_scale = ergo_mod.qkScale(c.global_attention_scale);
        ergo_mod.ropeTableWithInvFreq(
            self.inv_freq_buf.slice([2]f32, rows * hd / 2),
            self.positions_buf.slice(u32, rows),
            self.ergo_inv_freq[0 .. hd / 2],
        );

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        enc.setPipeline(ep.embed_norm); // 1. F32 embedding -> FP32 residual + layer 0 norm -> BF16 normed_buf
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(self.w.embed.codes, 1);
        enc.setRef(self.w.layers[0].ergo.attention_norm, 2);
        enc.setBuffer(self.ergo_res_buf, 0, 3);
        enc.setBuffer(self.normed_buf, 0, 4);
        enc.setValue(ErgoEmbedParams{
            .rows = rows,
            .hidden = H,
            .embed_dtype = @backingInt(self.w.embed.sb_dtype),
            .eps = c.rms_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        var local_idx: usize = 0; // 2. 64 layers: 48 local sliding-window RoPE + 16 global NoPE; L00 dense, then MoE
        var global_idx: usize = 0;
        var tap_cursor: usize = 0;
        const stop_layer: usize = ergoStopLayer(c.num_layers);

        for (0..stop_layer) |li| {
            const el = self.w.layers[li].ergo;

            // 2a. ErgoAttention: wqkv -> QK RMSNorm + Interleaved RoPE (local) / NoPE (global) -> Flash GQA -> wo
            dispatchErgoLinear(self, &enc, self.normed_buf.view(0), el.wqkv, self.proj_big_buf.view(0), rows);
            enc.barrier();

            const gi_cur = global_idx;
            const k_ref = if (el.is_local)
                self.ergo_local_k_buf.view(local_idx * self.ergo_local_kv_stride)
            else
                self.k_cache_buf.view(gi_cur * self.kv_layer_stride);
            const v_ref = if (el.is_local)
                self.ergo_local_v_buf.view(local_idx * self.ergo_local_kv_stride)
            else
                self.v_cache_buf.view(gi_cur * self.kv_layer_stride);
            const k_sc_ref = if (!el.is_local and self.ergo_kv_i8)
                self.ergo_global_k_sc_buf.view(gi_cur * self.ergo_kv_sc_stride)
            else
                self.ergo_global_k_sc_buf.view(0);
            const v_sc_ref = if (!el.is_local and self.ergo_kv_i8)
                self.ergo_global_v_sc_buf.view(gi_cur * self.ergo_kv_sc_stride)
            else
                self.ergo_global_v_sc_buf.view(0);
            const ring_sz: u32 = if (el.is_local) self.ergo_local_ring_size else 0;
            if (el.is_local) local_idx += 1 else global_idx += 1;

            const qk_p = ErgoQkRopeParams{
                .rows = rows,
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(c.num_kv_heads),
                .head_dim = hd,
                .qkv_stride = qkv_stride,
                .use_rope = if (el.is_local) 1 else 0,
                .ring_size = ring_sz,
                .eps = c.rms_eps,
                .qk_scale = if (el.is_local) 0 else qk_scale,
            };
            if (!el.is_local and self.ergo_kv_i8) {
                enc.setPipeline(if (self.ergo_batched_mode) ep.qk_norm_store_i8_batched else ep.qk_norm_store_i8);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setRef(el.q_norm, 1);
                enc.setRef(el.k_norm, 2);
                enc.setBuffer(self.kv_slots_buf, 0, 3);
                enc.setBuffer(self.attn_q_buf, 0, 4);
                enc.setRef(k_ref, 5);
                enc.setRef(v_ref, 6);
                enc.setRef(k_sc_ref, 7);
                enc.setRef(v_sc_ref, 8);
                enc.setValue(qk_p, 9);
                if (self.ergo_batched_mode) enc.setBuffer(self.ergo_row_kv_descs_buf, 0, 10);
                enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(if (self.ergo_batched_mode) ep.qk_norm_rope_batched else ep.qk_norm_rope);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setRef(el.q_norm, 1);
                enc.setRef(el.k_norm, 2);
                enc.setBuffer(self.inv_freq_buf, 0, 3);
                enc.setBuffer(self.positions_buf, 0, 4);
                enc.setBuffer(self.kv_slots_buf, 0, 5);
                enc.setBuffer(self.attn_q_buf, 0, 6);
                enc.setRef(k_ref, 7);
                enc.setRef(v_ref, 8);
                enc.setValue(qk_p, 9);
                if (self.ergo_batched_mode) enc.setBuffer(self.ergo_row_kv_descs_buf, 0, 10);
                enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            }
            enc.barrier();

            const use_gqa8 = (c.head_dim == 128 and c.num_kv_heads > 0 and c.num_heads == c.num_kv_heads * 8);
            var max_seq_len: u32 = self.seq_lens_buf.slice(u32, rows)[rows - 1];
            if (self.ergo_batched_mode) {
                const descs = self.ergo_row_kv_descs_buf.slice(ErgoRowKvDesc, rows);
                max_seq_len = 0;
                for (descs) |d| {
                    if (d.seq_len > max_seq_len) max_seq_len = d.seq_len;
                }
            }
            const use_m5_attn = (!self.ergo_batched_mode and ergoM5AttnEnabled() and rows >= 128 and c.head_dim == 128 and ep.flash_attn_m5 != null);
            if (!el.is_local and self.ergo_kv_i8) {
                if (use_m5_attn and max_seq_len <= self.ergo_kv_deq_max_seq and ep.dequant_kv_i8_to_bf16 != null) {
                    const m5_p = ErgoM5AttnParams{
                        .rows = rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .ring_size = 0,
                        .sliding_window = 0,
                        .scale = local_scale,
                    };
                    var deq_p = m5_p;
                    deq_p.rows = max_seq_len;
                    enc.setPipeline(ep.dequant_kv_i8_to_bf16.?);
                    enc.setRef(k_ref, 0);
                    enc.setRef(v_ref, 1);
                    enc.setRef(k_sc_ref, 2);
                    enc.setRef(v_sc_ref, 3);
                    enc.setBuffer(self.ergo_kv_deq_k_buf, 0, 4);
                    enc.setBuffer(self.ergo_kv_deq_v_buf, 0, 5);
                    enc.setValue(deq_p, 6);
                    enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = max_seq_len, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(ep.flash_attn_m5.?);
                    enc.setBuffer(self.attn_q_buf, 0, 0);
                    enc.setBuffer(self.ergo_kv_deq_k_buf, 0, 1);
                    enc.setBuffer(self.ergo_kv_deq_v_buf, 0, 2);
                    enc.setBuffer(self.seq_lens_buf, 0, 3);
                    enc.setBuffer(self.act_buf, 0, 4);
                    enc.setValue(m5_p, 5);
                    enc.dispatchGroups(.{ .width = (rows + 31) / 32, .height = c.num_heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                } else if (use_m5_attn and ep.flash_attn_m5_i8 != null) {
                    const m5_p = ErgoM5AttnParams{
                        .rows = rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .ring_size = 0,
                        .sliding_window = 0,
                        .scale = local_scale,
                    };
                    enc.setPipeline(ep.flash_attn_m5_i8.?);
                    enc.setBuffer(self.attn_q_buf, 0, 0);
                    enc.setRef(k_ref, 1);
                    enc.setRef(v_ref, 2);
                    enc.setRef(k_sc_ref, 3);
                    enc.setRef(v_sc_ref, 4);
                    enc.setBuffer(self.seq_lens_buf, 0, 5);
                    enc.setBuffer(self.act_buf, 0, 6);
                    enc.setValue(m5_p, 7);
                    enc.dispatchGroups(.{ .width = c.num_heads, .height = (rows + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                } else {
                    const num_splits: u32 = if (rows <= 16 and max_seq_len >= 1024)
                        @max(@as(u32, 1), @min(Model.max_splits / rows, max_seq_len / 512))
                    else
                        1;
                    const sp_p = ErgoSplitAttnParams{
                        .rows = rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .ring_size = 0,
                        .sliding_window = 0,
                        .num_splits = num_splits,
                        .scale = local_scale,
                    };
                    enc.setPipeline(if (self.ergo_batched_mode) ep.flash_attn_gqa8_i8_batched else ep.flash_attn_gqa8_i8);
                    enc.setBuffer(self.attn_q_buf, 0, 0);
                    enc.setRef(k_ref, 1);
                    enc.setRef(v_ref, 2);
                    enc.setRef(k_sc_ref, 3);
                    enc.setRef(v_sc_ref, 4);
                    if (self.ergo_batched_mode) {
                        enc.setBuffer(self.ergo_row_kv_descs_buf, 0, 5);
                    } else {
                        enc.setBuffer(self.seq_lens_buf, 0, 5);
                    }
                    enc.setBuffer(self.act_buf, 0, 6);
                    enc.setBuffer(self.partial_acc_buf, 0, 7);
                    enc.setBuffer(self.partial_ml_buf, 0, 8);
                    enc.setValue(sp_p, 9);
                    enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = num_splits, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                    if (num_splits > 1) {
                        enc.setPipeline(ep.flash_attn_gqa8_combine);
                        enc.setBuffer(self.partial_acc_buf, 0, 0);
                        enc.setBuffer(self.partial_ml_buf, 0, 1);
                        enc.setBuffer(self.act_buf, 0, 2);
                        enc.setValue(sp_p, 3);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                }
            } else if (use_m5_attn) {
                const m5_p = ErgoM5AttnParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .num_kv_heads = @intCast(c.num_kv_heads),
                    .ring_size = ring_sz,
                    .sliding_window = if (el.is_local) @intCast(c.local_attention_window) else 0,
                    .scale = local_scale,
                };
                enc.setPipeline(ep.flash_attn_m5.?);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setRef(k_ref, 1);
                enc.setRef(v_ref, 2);
                enc.setBuffer(self.seq_lens_buf, 0, 3);
                enc.setBuffer(self.act_buf, 0, 4);
                enc.setValue(m5_p, 5);
                enc.dispatchGroups(.{ .width = (rows + 31) / 32, .height = c.num_heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            } else if (use_gqa8) {
                const num_splits: u32 = if (!el.is_local and rows <= 16 and max_seq_len >= 1024)
                    @max(@as(u32, 1), @min(Model.max_splits / rows, max_seq_len / 512))
                else
                    1;
                const sp_p = ErgoSplitAttnParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .num_kv_heads = @intCast(c.num_kv_heads),
                    .ring_size = ring_sz,
                    .sliding_window = if (el.is_local) @intCast(c.local_attention_window) else 0,
                    .num_splits = num_splits,
                    .scale = local_scale,
                };
                enc.setPipeline(if (self.ergo_batched_mode) ep.flash_attn_gqa8_batched else ep.flash_attn_gqa8);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setRef(k_ref, 1);
                enc.setRef(v_ref, 2);
                if (self.ergo_batched_mode) {
                    enc.setBuffer(self.ergo_row_kv_descs_buf, 0, 3);
                } else {
                    enc.setBuffer(self.seq_lens_buf, 0, 3);
                }
                enc.setBuffer(self.act_buf, 0, 4);
                enc.setBuffer(self.partial_acc_buf, 0, 5);
                enc.setBuffer(self.partial_ml_buf, 0, 6);
                enc.setValue(sp_p, 7);
                enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = num_splits, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                if (num_splits > 1) {
                    enc.setPipeline(ep.flash_attn_gqa8_combine);
                    enc.setBuffer(self.partial_acc_buf, 0, 0);
                    enc.setBuffer(self.partial_ml_buf, 0, 1);
                    enc.setBuffer(self.act_buf, 0, 2);
                    enc.setValue(sp_p, 3);
                    enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();
                }
            } else {
                enc.setPipeline(ep.flash_attn);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setRef(k_ref, 1);
                enc.setRef(v_ref, 2);
                enc.setBuffer(self.seq_lens_buf, 0, 3);
                enc.setBuffer(self.act_buf, 0, 4);
                enc.setValue(ErgoAttnParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .num_kv_heads = @intCast(c.num_kv_heads),
                    .ring_size = ring_sz,
                    .sliding_window = if (el.is_local) @intCast(c.local_attention_window) else 0,
                    .scale = local_scale, // global layers' scale is in Q and K (qk_scale)
                }, 5);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }

            dispatchErgoLinear(self, &enc, self.act_buf.view(0), el.wo, self.delta_buf.view(0), rows);
            enc.barrier();

            // 2b. Fused Sublayer Boundary 1 (post_attention_norm -> spherical residual -> ffn_norm)
            enc.setPipeline(ep.residual_norm);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.moe_shared_out_buf, 0, 1);
            enc.setRef(el.post_attention_norm, 2); // unused when has_shared == 0
            enc.setRef(el.post_attention_norm, 3);
            enc.setRef(el.post_attention_residual_scale, 4);
            enc.setRef(el.ffn_norm, 5);
            enc.setBuffer(self.ergo_res_buf, 0, 6);
            enc.setBuffer(self.normed_buf, 0, 7);
            enc.setValue(ErgoResidualNormParams{
                .rows = rows,
                .hidden = H,
                .has_shared = 0,
                .has_next_norm = 1,
                .eps = c.rms_eps,
            }, 8);
            enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            // 2c. Feed-Forward (L00 Dense ReLU^2 or L01..L63 TFQ5 2-proj MoE + BF16 Shared Expert)
            var ane_sig_out: ?u64 = null;
            if (!el.is_moe) {
                dispatchErgoLinear(self, &enc, self.normed_buf.view(0), el.dense_up, self.proj_big_buf.view(0), rows);
                enc.barrier();

                const cnt: u32 = rows * @as(u32, @intCast(c.first_dense_intermediate_size));
                enc.setPipeline(ep.relu2);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setBuffer(self.proj_big_buf, 0, 1);
                enc.setValue(cnt, 2);
                enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                dispatchErgoLinear(self, &enc, self.proj_big_buf.view(0), el.dense_down, self.delta_buf.view(0), rows);
                enc.barrier();
            } else {
                // Async ANE Prefill Overlap: launch shared_expert on ANE before GPU Routed MoE
                // (for pp2K/pp4K, split slices between ANE and GPU tail to eliminate ANE floor!)
                const ane_slice_s: u32 = @intCast(ergo_ane_mod.ErgoAneShare.slice_s);
                const ane_max_rows: u32 = @intCast(ergo_ane_mod.ErgoAneShare.slice_s * ergo_ane_mod.ErgoAneShare.max_slices);
                const total_ane_slices: u32 = (rows + ane_slice_s - 1) / ane_slice_s;
                const ane_num_slices: u32 = ergoAneSlices(rows, total_ane_slices);
                const ane_rows: u32 = @min(rows, ane_num_slices * ane_slice_s);
                if (self.ergo_ane) |as| {
                    if (rows >= 128 and rows <= ane_max_rows and ane_num_slices > 0) {
                        if (as.slotForLayer(li)) |slot| {
                            enc.setPipeline(ep.ane_row_scale);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setBuffer(self.moe_shared_gate_buf, 0, 1);
                            enc.setValue(ErgoAneLayoutParams{
                                .row_offset = 0,
                                .row_count = ane_rows,
                                .hidden = H,
                                .slice_s = ane_slice_s,
                                .scale = as.in_scale,
                            }, 2);
                            enc.dispatchGroups(.{ .width = 1, .height = ane_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            for (0..ane_num_slices) |si| {
                                const row_off: u32 = @intCast(si * ane_slice_s);
                                const row_cnt: u32 = @min(ane_slice_s, ane_rows - row_off);
                                enc.setPipeline(ep.bf16_to_ane_fp16);
                                enc.setBuffer(self.normed_buf, 0, 0);
                                enc.setBuffer(self.moe_shared_gate_buf, 0, 1);
                                enc.setBuffer(as.in_surfs[si].buffer, 0, 2);
                                enc.setValue(ErgoAneLayoutParams{
                                    .row_offset = row_off,
                                    .row_count = row_cnt,
                                    .hidden = H,
                                    .slice_s = ane_slice_s,
                                    .scale = as.in_scale,
                                }, 3);
                                enc.dispatchGroups(.{ .width = ane_slice_s / 32, .height = (H + 31) / 32, .depth = 1 }, .{ .width = 32, .height = 8, .depth = 1 });
                            }
                            const sig = as.submit(slot, @intCast(ane_num_slices));
                            ane_sig_out = sig.sig_out;
                            enc.updateFence(self.fence);
                            enc.end();
                            cb.commitAndSignal(as.event, sig.sig_in);
                            cb = self.ctx.beginCommandBuffer();
                            enc = cb.beginCompute();
                            enc.waitFence(self.fence);
                        }
                    }
                }

                const rp = ErgoRouterParams{
                    .rows = rows,
                    .hidden = H,
                    .n_experts = @intCast(c.n_routed_experts),
                    .top_k = @intCast(c.num_experts_per_tok),
                    .has_bias = 1,
                    .routed_scaling_factor = c.routed_scaling_factor,
                };
                // Concurrent Decode Overlap (rows <= 16, zero barrier waste!):
                //   Wave 1: router_logits + shared_up (-> act_buf, sharing normed_buf in L2!)
                //   Wave 2: router_topk   + ergo_relu2_sparse_index (act_buf -> ergo_sparse_*)
                //   Wave 3: moe_bucket_tokens + tfp6_fwht_x_f32 + sparse_q8_nm_gemv (-> moe_shared_out_buf)
                // Eliminates 189 full-GPU barriers/forward pass and is 100% 0-ULP bit-identical!
                const overlap_shared: bool = (ane_sig_out == null and
                    rows <= 16 and
                    el.sioq7_moe != null and
                    (el.shared_up == .q8 or el.shared_up == .q6) and
                    el.shared_down == .sparse_q8_nm and
                    self.p.ergo_relu2_sparse_index != null and
                    self.p.sparse_q8_nm_gemv != null and
                    c.n_routed_experts <= 256 and
                    self.proj_big_buf.len >= @as(usize, rows) * c.n_routed_experts * 4 and
                    self.act_buf.len >= @as(usize, rows) * c.moe_shared_intermediate_size * 2);
                var shared_already_done: bool = false;
                if (c.n_routed_experts <= 256 and self.proj_big_buf.len >= @as(usize, rows) * c.n_routed_experts * 4) {
                    enc.setPipeline(ep.router_logits);
                    enc.setBuffer(self.normed_buf, 0, 0);
                    enc.setRef(el.gate_kernel_t, 1);
                    enc.setRef(el.router_bias, 2);
                    enc.setBuffer(self.moe_logits_buf, 0, 3);
                    enc.setBuffer(self.proj_big_buf, 0, 4);
                    enc.setValue(rp, 5);
                    enc.dispatchGroups(.{ .width = (c.n_routed_experts + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    if (overlap_shared) {
                        dispatchErgoLinear(self, &enc, self.normed_buf.view(0), el.shared_up, self.act_buf.view(0), rows);
                    }
                    enc.barrier();

                    enc.setPipeline(ep.router_topk);
                    enc.setBuffer(self.moe_logits_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                    enc.setBuffer(self.moe_weights_buf, 0, 3);
                    enc.setValue(rp, 4);
                    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    if (overlap_shared) {
                        const sh_dn = el.shared_down.sparse_q8_nm;
                        enc.setPipeline(self.p.ergo_relu2_sparse_index.?);
                        enc.setBuffer(self.act_buf, 0, 0);
                        enc.setBuffer(self.ergo_sparse_idx_buf, 0, 1);
                        enc.setBuffer(self.ergo_sparse_val_buf, 0, 2);
                        enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 3);
                        enc.setValue(SparseIndexParams{ .rows = rows, .width = sh_dn.k }, 4);
                        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
                    }
                    enc.barrier();
                } else {
                    enc.setPipeline(ep.router); // router: FP32 logits, sigmoid + bias top-8, scaled by 2*sqrt(2)
                    enc.setBuffer(self.normed_buf, 0, 0);
                    enc.setRef(el.gate_kernel_t, 1);
                    enc.setRef(el.router_bias, 2);
                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                    enc.setBuffer(self.moe_weights_buf, 0, 4);
                    enc.setValue(rp, 5);
                    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                }

                // Routed Experts: SiOQ v0.9.2 POP25 Cold + SIOQHI01 HI4_ROW_U4 Hot DynaMoE
                if (self.w.ergo_dynamoe_store) |dm| {
                    try dm.dispatchLayer(&enc, li, self.normed_buf, self.moe_inds_buf, self.ergo_expert_f32_buf, rows);
                    const top_k_u32: u32 = @intCast(c.num_experts_per_tok);
                    const cp = ErgoExpertCombineParams{
                        .rows = rows,
                        .hidden = H,
                        .top_k = top_k_u32,
                        .eps = c.rms_eps,
                    };
                    if (H % 4 == 0 and self.proj_big_buf.len >= @as(usize, rows) * top_k_u32 * 4) {
                        enc.setPipeline(ep.expert_inv_rms_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setValue(cp, 2);
                        enc.dispatchGroups(.{ .width = top_k_u32, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(ep.expert_combine_tiled_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_weights_buf, 0, 3);
                        enc.setRef(el.expert_output_norm, 4);
                        enc.setBuffer(self.delta_buf, 0, 5);
                        enc.setValue(cp, 6);
                        enc.dispatchGroups(.{ .width = (H + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(ep.expert_combine_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.moe_inds_buf, 0, 1);
                        enc.setBuffer(self.moe_weights_buf, 0, 2);
                        enc.setRef(el.expert_output_norm, 3);
                        enc.setBuffer(self.delta_buf, 0, 4);
                        enc.setValue(cp, 5);
                        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                } else if (el.sioq7_moe) |ml| {
                    const s7p = self.p.sioq7.?;
                    const top_k_u32: u32 = @intCast(c.num_experts_per_tok);
                    const up_p = Sioq7MoeParams{
                        .rows = rows,
                        .n = ml.padded_inter,
                        .k = ml.padded_hidden,
                        .orig_n = ml.moe_inter,
                        .orig_k = ml.hidden_size,
                        .top_k = top_k_u32,
                        .num_experts = ml.num_experts,
                        .mode_flags = if (ml.padded_hidden % 512 == 0) 1 else 0,
                    };
                    const dn_p = Sioq7MoeParams{
                        .rows = rows,
                        .n = ml.hidden_size,
                        .k = ml.moe_inter,
                        .orig_n = ml.hidden_size,
                        .orig_k = ml.moe_inter,
                        .top_k = top_k_u32,
                        .num_experts = ml.num_experts,
                        .mode_flags = 0,
                    };
                    const total_slots: u32 = rows * top_k_u32;
                    const env_bm = sioq7NaxBmOverride();
                    const has_nax_128 = (s7p.tfp6_moe_up_relu2_nax_i8_bf16_128 != null and s7p.dn_nax_sq_f32_128 != null);
                    const has_nax_64 = (s7p.tfp6_moe_up_relu2_nax_i8_bf16_64 != null and s7p.dn_nax_sq_f32_64 != null);
                    const has_nax_32 = (s7p.tfp6_moe_up_relu2_nax_i8_bf16_32 != null and s7p.dn_nax_sq_f32_32 != null);
                    const nax_bm: u32 = if (env_bm == 128 and has_nax_128)
                        128
                    else if (env_bm == 64 and has_nax_64)
                        64
                    else if (env_bm == 32 and has_nax_32)
                        32
                    else if (env_bm == 16)
                        16
                    else if (rows >= 768 and has_nax_64)
                        64
                    else if (rows >= 384 and has_nax_32)
                        32
                    else
                        16;
                    const max_tiles: u32 = (total_slots + nax_bm - 1) / nax_bm + ml.num_experts;
                    const dispatch_tiles: u32 = @min(total_slots, max_tiles);

                    const can_fused_sparse: bool = (rows <= 16 and ml.padded_inter / 128 <= 32);
                    const env_sk = sioq7SplitK();
                    const req_sk: u32 = if (env_sk == 32 and ml.padded_hidden % 4096 == 0 and self.ergo_expert_f32_buf.len >= 32 * @as(usize, total_slots) * ml.padded_inter * 4)
                        32
                    else if (env_sk >= 16 and ml.padded_hidden % 2048 == 0 and self.ergo_expert_f32_buf.len >= 16 * @as(usize, total_slots) * ml.padded_inter * 4)
                        16
                    else if (env_sk >= 8 and ml.padded_hidden % 1024 == 0 and self.ergo_expert_f32_buf.len >= 8 * @as(usize, total_slots) * ml.padded_inter * 4)
                        8
                    else
                        4;
                    var up_sk_p = up_p;
                    if (req_sk >= 8) up_sk_p.mode_flags = req_sk;
                    const use_xrot_f16 = sioq7XrotF16();
                    var sparse_already_done: bool = false;
                    if (rows == 1 and
                        ml.padded_hidden % 512 == 0 and
                        ml.padded_inter % 128 == 0 and
                        self.proj_big_buf.len >= @as(usize, top_k_u32) * ml.padded_hidden * 4 and
                        self.ergo_expert_f32_buf.len >= @as(usize, req_sk) * @as(usize, top_k_u32) * ml.padded_inter * 4)
                    {
                        enc.setPipeline(if (use_xrot_f16) s7p.tfp6_fwht_x_f16 else s7p.tfp6_fwht_x_f32);
                        enc.setBuffer(ml.up_su_sv_buf, 0, 0);
                        enc.setBuffer(ml.up_descs_buf, 0, 1);
                        enc.setBuffer(self.normed_buf, 0, 2);
                        enc.setBuffer(self.moe_inds_buf, 0, 3);
                        enc.setBuffer(self.proj_big_buf, 0, 4);
                        enc.setValue(up_p, 5);
                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = top_k_u32, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        if (overlap_shared) {
                            const sh_dn = el.shared_down.sparse_q8_nm;
                            enc.setPipeline(self.p.sparse_q8_nm_gemv.?);
                            enc.setBuffer(self.ergo_sparse_idx_buf, 0, 0);
                            enc.setBuffer(self.ergo_sparse_val_buf, 0, 1);
                            enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 2);
                            enc.setRef(sh_dn.weights, 3);
                            enc.setRef(sh_dn.scales, 4);
                            enc.setBuffer(self.moe_shared_out_buf, 0, 5);
                            enc.setValue(SparseNmParams{ .rows = rows, .K = sh_dn.k, .N = sh_dn.n, .add_res = 0 }, 6);
                            enc.dispatchGroups(.{ .width = sh_dn.n / 64, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            shared_already_done = true;
                        }
                        enc.barrier();

                        enc.setPipeline(if (use_xrot_f16) s7p.tfp6_moe_up_sk4_partial_f16 else s7p.tfp6_moe_up_sk4_partial_f32);
                        enc.setBuffer(ml.up_weights_buf, 0, 0);
                        enc.setBuffer(ml.up_scales_buf, 0, 1);
                        enc.setBuffer(ml.up_descs_buf, 0, 2);
                        enc.setBuffer(self.proj_big_buf, 0, 3);
                        enc.setBuffer(self.moe_inds_buf, 0, 4);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                        enc.setValue(up_sk_p, 6);
                        enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = top_k_u32, .depth = req_sk }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        if (can_fused_sparse) {
                            enc.setPipeline(s7p.tfp6_moe_up_sk4_reduce_sparse);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                            enc.setBuffer(ml.up_su_sv_buf, 0, 1);
                            enc.setBuffer(ml.up_descs_buf, 0, 2);
                            enc.setBuffer(self.moe_inds_buf, 0, 3);
                            enc.setBuffer(self.ergo_sparse_idx_buf, 0, 4);
                            enc.setBuffer(self.ergo_sparse_val_buf, 0, 5);
                            enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 6);
                            enc.setValue(up_sk_p, 7);
                            enc.dispatchGroups(.{ .width = top_k_u32, .height = 1, .depth = 1 }, .{ .width = (ml.padded_inter / 128) * 32, .height = 1, .depth = 1 });
                            enc.barrier();
                            sparse_already_done = true;
                        } else {
                            enc.setPipeline(s7p.tfp6_moe_up_sk4_reduce_relu2_bf16);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                            enc.setBuffer(ml.up_su_sv_buf, 0, 1);
                            enc.setBuffer(ml.up_descs_buf, 0, 2);
                            enc.setBuffer(self.moe_inds_buf, 0, 3);
                            enc.setBuffer(self.moe_act_buf, 0, 4);
                            enc.setValue(up_sk_p, 5);
                            enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = top_k_u32, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    } else if (rows >= 2 and rows <= 16 and
                        ml.padded_hidden % 512 == 0 and
                        ml.padded_inter % 128 == 0 and
                        self.proj_big_buf.len >= @as(usize, total_slots) * ml.padded_hidden * 4 and
                        self.ergo_expert_f32_buf.len >= @as(usize, req_sk) * @as(usize, total_slots) * ml.padded_inter * 4)
                    {
                        const tm_cap = sioq7TmCap();
                        var bkt_p = up_p;
                        bkt_p.mode_flags = tm_cap; // tile_bm = 8 (or 4) with zero-barrier split NB=1 (t1) + NB=2..tm_cap (tm)!
                        const max_tiles_4: u32 = (total_slots + tm_cap - 1) / tm_cap + ml.num_experts;
                        const dispatch_tiles_4: u32 = @min(total_slots, max_tiles_4);

                        enc.setPipeline(s7p.moe_bucket_tokens);
                        enc.setBuffer(self.moe_inds_buf, 0, 0);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 1);
                        enc.setBuffer(self.moe_buckets_buf, 0, 2);
                        enc.setValue(bkt_p, 3);
                        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                        enc.setPipeline(if (use_xrot_f16) s7p.tfp6_fwht_x_f16 else s7p.tfp6_fwht_x_f32);
                        enc.setBuffer(ml.up_su_sv_buf, 0, 0);
                        enc.setBuffer(ml.up_descs_buf, 0, 1);
                        enc.setBuffer(self.normed_buf, 0, 2);
                        enc.setBuffer(self.moe_inds_buf, 0, 3);
                        enc.setBuffer(self.proj_big_buf, 0, 4);
                        enc.setValue(up_p, 5);
                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        if (overlap_shared) {
                            const sh_dn = el.shared_down.sparse_q8_nm;
                            enc.setPipeline(self.p.sparse_q8_nm_gemv.?);
                            enc.setBuffer(self.ergo_sparse_idx_buf, 0, 0);
                            enc.setBuffer(self.ergo_sparse_val_buf, 0, 1);
                            enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 2);
                            enc.setRef(sh_dn.weights, 3);
                            enc.setRef(sh_dn.scales, 4);
                            enc.setBuffer(self.moe_shared_out_buf, 0, 5);
                            enc.setValue(SparseNmParams{ .rows = rows, .K = sh_dn.k, .N = sh_dn.n, .add_res = 0 }, 6);
                            enc.dispatchGroups(.{ .width = sh_dn.n / 64, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            shared_already_done = true;
                        }
                        enc.barrier();

                        enc.setPipeline(if (use_xrot_f16) s7p.tfp6_moe_up_sk4_t1_f16 else s7p.tfp6_moe_up_sk4_t1_f32);
                        enc.setBuffer(ml.up_weights_buf, 0, 0);
                        enc.setBuffer(ml.up_scales_buf, 0, 1);
                        enc.setBuffer(ml.up_descs_buf, 0, 2);
                        enc.setBuffer(self.proj_big_buf, 0, 3);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 4);
                        enc.setBuffer(self.moe_buckets_buf, 0, 5);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 6);
                        enc.setValue(up_sk_p, 7);
                        enc.dispatchGroups(.{ .width = dispatch_tiles_4, .height = ml.padded_inter / 64, .depth = req_sk }, .{ .width = 128, .height = 1, .depth = 1 });

                        // Zero-barrier concurrent dispatch: disjoint PARTIAL slots for NB=2..4 and NB=5..8!
                        enc.setPipeline(if (use_xrot_f16) s7p.tfp6_moe_up_sk4_tm_f16 else s7p.tfp6_moe_up_sk4_tm_f32);
                        enc.setBuffer(ml.up_weights_buf, 0, 0);
                        enc.setBuffer(ml.up_scales_buf, 0, 1);
                        enc.setBuffer(ml.up_descs_buf, 0, 2);
                        enc.setBuffer(self.proj_big_buf, 0, 3);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 4);
                        enc.setBuffer(self.moe_buckets_buf, 0, 5);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 6);
                        enc.setValue(up_sk_p, 7);
                        enc.dispatchGroups(.{ .width = dispatch_tiles_4, .height = ml.padded_inter / 64, .depth = req_sk }, .{ .width = 128, .height = 1, .depth = 1 });
                        if (tm_cap >= 8) {
                            enc.setPipeline(if (use_xrot_f16) s7p.tfp6_moe_up_sk4_tm8_f16 else s7p.tfp6_moe_up_sk4_tm8_f32);
                            enc.setBuffer(ml.up_weights_buf, 0, 0);
                            enc.setBuffer(ml.up_scales_buf, 0, 1);
                            enc.setBuffer(ml.up_descs_buf, 0, 2);
                            enc.setBuffer(self.proj_big_buf, 0, 3);
                            enc.setBuffer(self.ergo_moe_tiles_buf, 0, 4);
                            enc.setBuffer(self.moe_buckets_buf, 0, 5);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 6);
                            enc.setValue(up_sk_p, 7);
                            enc.dispatchGroups(.{ .width = dispatch_tiles_4, .height = ml.padded_inter / 64, .depth = req_sk }, .{ .width = 128, .height = 1, .depth = 1 });
                        }
                        enc.barrier();

                        if (can_fused_sparse) {
                            enc.setPipeline(s7p.tfp6_moe_up_sk4_reduce_sparse);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                            enc.setBuffer(ml.up_su_sv_buf, 0, 1);
                            enc.setBuffer(ml.up_descs_buf, 0, 2);
                            enc.setBuffer(self.moe_inds_buf, 0, 3);
                            enc.setBuffer(self.ergo_sparse_idx_buf, 0, 4);
                            enc.setBuffer(self.ergo_sparse_val_buf, 0, 5);
                            enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 6);
                            enc.setValue(up_sk_p, 7);
                            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = (ml.padded_inter / 128) * 32, .height = 1, .depth = 1 });
                            enc.barrier();
                            sparse_already_done = true;
                        } else {
                            enc.setPipeline(s7p.tfp6_moe_up_sk4_reduce_relu2_bf16);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                            enc.setBuffer(ml.up_su_sv_buf, 0, 1);
                            enc.setBuffer(ml.up_descs_buf, 0, 2);
                            enc.setBuffer(self.moe_inds_buf, 0, 3);
                            enc.setBuffer(self.moe_act_buf, 0, 4);
                            enc.setValue(up_sk_p, 5);
                            enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    } else {
                        const use_nax_up = (rows >= 17 and s7p.tfp6_moe_up_relu2_nax_i8_bf16 != null);
                        var bkt_nax_p = up_p;
                        if (nax_bm > 16) bkt_nax_p.mode_flags = nax_bm;
                        enc.setPipeline(s7p.moe_bucket_tokens);
                        enc.setBuffer(self.moe_inds_buf, 0, 0);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 1);
                        enc.setBuffer(self.moe_buckets_buf, 0, 2);
                        enc.setValue(bkt_nax_p, 3);
                        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        const xrot_i8_bytes: usize = @as(usize, total_slots) * ml.padded_hidden;
                        const xrot_sc_off: usize = (xrot_i8_bytes + 255) & ~@as(usize, 255);
                        const xrot_sc_bytes: usize = @as(usize, total_slots) * (ml.padded_hidden / 128) * 4;
                        const pre_up_pipe: ?owner_mod.Pipeline = if (sioq7PreFwhtEnabled() and
                            s7p.tfp6_pre_fwht_a8 != null and
                            self.ergo_expert_f32_buf.len >= xrot_sc_off + xrot_sc_bytes)
                        blk: {
                            if (nax_bm == 128) break :blk s7p.tfp6_moe_up_pre_nax_128;
                            if (nax_bm == 64) break :blk s7p.tfp6_moe_up_pre_nax_64;
                            if (nax_bm == 32) break :blk s7p.tfp6_moe_up_pre_nax_32;
                            break :blk null;
                        } else null;

                        const sq_bytes_pre: usize = @as(usize, total_slots) * (ml.hidden_size / 128) * 4;
                        const can_bucket_act: bool = (rows > 16 and H % 128 == 0 and self.proj_big_buf.len >= sq_bytes_pre and
                            s7p.dn_nax_sq_f32 != null and !sioq7DnI8Enabled(rows) and nax_bm >= 64 and pre_up_pipe != null);
                        if (pre_up_pipe) |pup| {
                            // Shared Sibling FWHT-128 (`Rapid-MLX #6081`): pre-rotate & A8-quantize ONCE
                            // per (bucket_pos, bc) into idle ergo_expert_f32_buf, shared across all 32 rb!
                            enc.setPipeline(s7p.tfp6_pre_fwht_a8.?);
                            enc.setBuffer(ml.up_su_sv_buf, 0, 0);
                            enc.setBuffer(ml.up_descs_buf, 0, 1);
                            enc.setBuffer(self.normed_buf, 0, 2);
                            enc.setBuffer(self.moe_inds_buf, 0, 3);
                            enc.setBuffer(self.moe_buckets_buf, 0, 4);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                            enc.setBuffer(self.ergo_expert_f32_buf, xrot_sc_off, 6);
                            enc.setValue(up_p, 7);
                            enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            enc.barrier();

                            var up_pre_p = up_p;
                            if (can_bucket_act) up_pre_p.mode_flags |= 2;
                            enc.setPipeline(pup);
                            enc.setBuffer(ml.up_weights_buf, 0, 0);
                            enc.setBuffer(ml.up_scales_buf, 0, 1);
                            enc.setBuffer(ml.up_su_sv_buf, 0, 2);
                            enc.setBuffer(ml.up_descs_buf, 0, 3);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 4);
                            enc.setBuffer(self.ergo_expert_f32_buf, xrot_sc_off, 5);
                            enc.setBuffer(self.ergo_moe_tiles_buf, 0, 6);
                            enc.setBuffer(self.moe_buckets_buf, 0, 7);
                            enc.setBuffer(self.moe_act_buf, 0, 8);
                            enc.setValue(up_pre_p, 9);
                            enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.padded_inter / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                        } else {
                            const up_pipe = if (nax_bm == 128)
                                s7p.tfp6_moe_up_relu2_nax_i8_bf16_128.?
                            else if (nax_bm == 64)
                                s7p.tfp6_moe_up_relu2_nax_i8_bf16_64.?
                            else if (nax_bm == 32)
                                s7p.tfp6_moe_up_relu2_nax_i8_bf16_32.?
                            else if (use_nax_up)
                                s7p.tfp6_moe_up_relu2_nax_i8_bf16.?
                            else
                                s7p.tfp6_moe_up_relu2_batched_bf16;
                            enc.setPipeline(up_pipe);
                            enc.setBuffer(ml.up_weights_buf, 0, 0);
                            enc.setBuffer(ml.up_scales_buf, 0, 1);
                            enc.setBuffer(ml.up_su_sv_buf, 0, 2);
                            enc.setBuffer(ml.up_descs_buf, 0, 3);
                            enc.setBuffer(self.normed_buf, 0, 4);
                            enc.setBuffer(self.ergo_moe_tiles_buf, 0, 5);
                            enc.setBuffer(self.moe_buckets_buf, 0, 6);
                            enc.setBuffer(self.moe_act_buf, 0, 7);
                            enc.setValue(up_p, 8);
                            enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.padded_inter / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    }

                    const sq_bytes: usize = @as(usize, total_slots) * (ml.hidden_size / 128) * 4;
                    const use_fused_sq: bool = (H % 128 == 0 and self.proj_big_buf.len >= sq_bytes);
                    if (rows <= 16 or s7p.dn_nax_f32 == null) {
                        if (!sparse_already_done) {
                            enc.setPipeline(s7p.moe_relu2_sparse_index);
                            enc.setBuffer(self.moe_act_buf, 0, 0);
                            enc.setBuffer(self.ergo_sparse_idx_buf, 0, 1);
                            enc.setBuffer(self.ergo_sparse_val_buf, 0, 2);
                            enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 3);
                            enc.setValue(dn_p, 4);
                            enc.dispatchGroups(.{ .width = top_k_u32, .height = rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                            enc.barrier();
                        }

                        if (use_fused_sq) {
                            enc.setPipeline(s7p.dn_sparse_sq_f32);
                            enc.setBuffer(ml.dn_payload_buf, 0, 0);
                            enc.setBuffer(ml.dn_descs_buf, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.ergo_sparse_idx_buf, 0, 3);
                            enc.setBuffer(self.ergo_sparse_val_buf, 0, 4);
                            enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 5);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 6);
                            enc.setBuffer(self.proj_big_buf, 0, 7);
                            enc.setValue(dn_p, 8);
                            enc.dispatchGroups(.{ .width = ml.hidden_size / 128, .height = top_k_u32, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        } else {
                            enc.setPipeline(s7p.dn_sparse_f32);
                            enc.setBuffer(ml.dn_payload_buf, 0, 0);
                            enc.setBuffer(ml.dn_descs_buf, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.ergo_sparse_idx_buf, 0, 3);
                            enc.setBuffer(self.ergo_sparse_val_buf, 0, 4);
                            enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 5);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 6);
                            enc.setValue(dn_p, 7);
                            enc.dispatchGroups(.{ .width = ml.hidden_size / 128, .height = top_k_u32, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    } else if (use_fused_sq and s7p.dn_nax_sq_f32 != null) {
                        const use_dn_i8 = sioq7DnI8Enabled(rows);
                        const xrot_i8_bytes_dn: usize = @as(usize, total_slots) * ml.padded_hidden;
                        const xrot_sc_off_dn: usize = (xrot_i8_bytes_dn + 255) & ~@as(usize, 255);
                        const xrot_sc_bytes_dn: usize = @as(usize, total_slots) * (ml.padded_hidden / 128) * 4;
                        const up_used_bucket_act: bool = (!use_dn_i8 and nax_bm >= 64 and sioq7PreFwhtEnabled() and
                            s7p.tfp6_pre_fwht_a8 != null and
                            self.ergo_expert_f32_buf.len >= xrot_sc_off_dn + xrot_sc_bytes_dn and
                            ((nax_bm == 128 and s7p.tfp6_moe_up_pre_nax_128 != null) or
                                (nax_bm == 64 and s7p.tfp6_moe_up_pre_nax_64 != null)));
                        var dn_nax_p = dn_p;
                        if (up_used_bucket_act) dn_nax_p.mode_flags |= 2;
                        const dn_pipe = if (use_dn_i8 and nax_bm == 128 and s7p.dn_nax_i8_sq_f32_128 != null)
                            s7p.dn_nax_i8_sq_f32_128.?
                        else if (use_dn_i8 and nax_bm == 64 and s7p.dn_nax_i8_sq_f32_64 != null)
                            s7p.dn_nax_i8_sq_f32_64.?
                        else if (use_dn_i8 and nax_bm == 32 and s7p.dn_nax_i8_sq_f32_32 != null)
                            s7p.dn_nax_i8_sq_f32_32.?
                        else if (nax_bm == 128)
                            s7p.dn_nax_sq_f32_128.?
                        else if (nax_bm == 64)
                            s7p.dn_nax_sq_f32_64.?
                        else if (nax_bm == 32)
                            s7p.dn_nax_sq_f32_32.?
                        else
                            s7p.dn_nax_sq_f32.?;
                        enc.setPipeline(dn_pipe);
                        enc.setBuffer(ml.dn_payload_buf, 0, 0);
                        enc.setBuffer(ml.dn_descs_buf, 0, 1);
                        enc.setBuffer(self.moe_act_buf, 0, 2);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 3);
                        enc.setBuffer(self.moe_buckets_buf, 0, 4);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                        enc.setBuffer(self.proj_big_buf, 0, 6);
                        enc.setValue(dn_nax_p, 7);
                        enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.hidden_size / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(s7p.dn_nax_f32.?);
                        enc.setBuffer(ml.dn_payload_buf, 0, 0);
                        enc.setBuffer(ml.dn_descs_buf, 0, 1);
                        enc.setBuffer(self.moe_act_buf, 0, 2);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 3);
                        enc.setBuffer(self.moe_buckets_buf, 0, 4);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                        enc.setValue(dn_p, 6);
                        enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.hidden_size / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    const cp = ErgoExpertCombineParams{
                        .rows = rows,
                        .hidden = H,
                        .top_k = top_k_u32,
                        .eps = c.rms_eps,
                    };
                    if (use_fused_sq and (rows <= 16 or s7p.dn_nax_sq_f32 != null)) {
                        enc.setPipeline(ep.expert_combine_sq_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_weights_buf, 0, 3);
                        enc.setRef(el.expert_output_norm, 4);
                        enc.setBuffer(self.delta_buf, 0, 5);
                        enc.setValue(cp, 6);
                        enc.dispatchGroups(.{ .width = (H + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else if (H % 4 == 0 and self.proj_big_buf.len >= @as(usize, rows) * top_k_u32 * 4) {
                        enc.setPipeline(ep.expert_inv_rms_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setValue(cp, 2);
                        enc.dispatchGroups(.{ .width = top_k_u32, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(ep.expert_combine_tiled_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_weights_buf, 0, 3);
                        enc.setRef(el.expert_output_norm, 4);
                        enc.setBuffer(self.delta_buf, 0, 5);
                        enc.setValue(cp, 6);
                        enc.dispatchGroups(.{ .width = (H + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(ep.expert_combine_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.moe_inds_buf, 0, 1);
                        enc.setBuffer(self.moe_weights_buf, 0, 2);
                        enc.setRef(el.expert_output_norm, 3);
                        enc.setBuffer(self.delta_buf, 0, 4);
                        enc.setValue(cp, 5);
                        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                } else if (el.tfq5_moe) |ml| {
                    const tp5 = self.p.tfq5.?;
                    const up_p = Tfq5MoeParams{
                        .rows = rows,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .n = ml.padded_inter,
                        .k = ml.padded_hidden,
                        .orig_n = ml.moe_inter,
                        .orig_k = ml.hidden_size,
                        .add_res = 0,
                        .eps = c.rms_eps,
                    };
                    const dn_p = Tfq5MoeParams{
                        .rows = rows,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .n = ml.padded_hidden,
                        .k = ml.padded_inter,
                        .orig_n = ml.hidden_size,
                        .orig_k = ml.moe_inter,
                        .add_res = 0,
                        .eps = c.rms_eps,
                    };
                    if (rows >= 2 and ml.padded_hidden % 128 == 0 and ml.padded_inter % 128 == 0 and c.n_routed_experts <= 512) {
                        const total_slots: u32 = rows * @as(u32, @intCast(c.num_experts_per_tok));
                        const use_nax_moe = (rows >= 32 and tp5.moe_up_relu2_nax_bf16 != null and tp5.moe_down_nax_f32 != null);
                        const tile_bm: u32 = if (use_nax_moe) 32 else tfq5_mod.moe_tile_bm;
                        const max_tiles: u32 = (total_slots + tile_bm - 1) / tile_bm + @as(u32, @intCast(c.n_routed_experts));
                        const dispatch_tiles = @min(total_slots, max_tiles);
                        enc.setPipeline(tp5.moe_bucket_tokens);
                        enc.setBuffer(self.moe_inds_buf, 0, 0);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 1);
                        enc.setBuffer(self.moe_buckets_buf, 0, 2);
                        enc.setValue(tfq5_mod.MoeBucketParams{
                            .rows = rows,
                            .top_k = @intCast(c.num_experts_per_tok),
                            .n_experts = @intCast(c.n_routed_experts),
                            .pad0 = if (use_nax_moe) tile_bm else 0,
                        }, 3);
                        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        var up_p_b = up_p;
                        if (!use_nax_moe and ml.padded_hidden % 512 == 0) up_p_b.add_res = 2; // exact 4-quarter-K parity with M=1 SK=4!
                        enc.setPipeline(if (use_nax_moe) tp5.moe_up_relu2_nax_bf16.? else tp5.moe_up_relu2_batched_bf16);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.up_descs_buf, 0, 6);
                        enc.setBuffer(self.normed_buf, 0, 7);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 8);
                        enc.setBuffer(self.moe_buckets_buf, 0, 9);
                        enc.setBuffer(self.moe_act_buf, 0, 10);
                        enc.setValue(up_p_b, 11);
                        enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.padded_inter / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(if (use_nax_moe) tp5.moe_down_nax_f32.? else tp5.moe_down_batched_f32);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.down_descs_buf, 0, 6);
                        enc.setBuffer(self.moe_act_buf, 0, 7);
                        enc.setBuffer(self.ergo_moe_tiles_buf, 0, 8);
                        enc.setBuffer(self.moe_buckets_buf, 0, 9);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 10);
                        enc.setValue(dn_p, 11);
                        enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.padded_hidden / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else if (rows == 1 and
                        ml.padded_hidden % 512 == 0 and
                        ml.padded_inter % 128 == 0 and
                        self.proj_big_buf.len >= @as(usize, c.num_experts_per_tok) * @max(ml.padded_hidden, ml.padded_inter) * 2 and
                        self.ergo_expert_f32_buf.len >= 4 * @as(usize, c.num_experts_per_tok) * ml.padded_inter * 4)
                    {
                        enc.setPipeline(tp5.moe_fwht_x_bf16);
                        enc.setBuffer(ml.su_sv_buf, 0, 0);
                        enc.setBuffer(ml.up_descs_buf, 0, 1);
                        enc.setBuffer(self.normed_buf, 0, 2);
                        enc.setBuffer(self.moe_inds_buf, 0, 3);
                        enc.setBuffer(self.proj_big_buf, 0, 4);
                        enc.setValue(up_p, 5);
                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(tp5.moe_up_sk4_partial_f32);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setRef(ml.lut_fp16, 2);
                        enc.setBuffer(ml.rb_rates_buf, 0, 3);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 4);
                        enc.setBuffer(ml.up_descs_buf, 0, 5);
                        enc.setBuffer(self.proj_big_buf, 0, 6);
                        enc.setBuffer(self.moe_inds_buf, 0, 7);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 8);
                        enc.setValue(up_p, 9);
                        enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = 4 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(tp5.moe_up_sk4_reduce_relu2_bf16);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(ml.su_sv_buf, 0, 1);
                        enc.setBuffer(ml.up_descs_buf, 0, 2);
                        enc.setBuffer(self.moe_inds_buf, 0, 3);
                        enc.setBuffer(self.moe_act_buf, 0, 4);
                        enc.setValue(up_p, 5);
                        enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        var dn_fwht_p = dn_p;
                        dn_fwht_p.add_res = 1;
                        enc.setPipeline(tp5.moe_fwht_x_bf16);
                        enc.setBuffer(ml.su_sv_buf, 0, 0);
                        enc.setBuffer(ml.down_descs_buf, 0, 1);
                        enc.setBuffer(self.moe_act_buf, 0, 2);
                        enc.setBuffer(self.moe_inds_buf, 0, 3);
                        enc.setBuffer(self.proj_big_buf, 0, 4);
                        enc.setValue(dn_fwht_p, 5);
                        enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(tp5.moe_down_fast_f32);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.down_descs_buf, 0, 6);
                        enc.setBuffer(self.proj_big_buf, 0, 7);
                        enc.setBuffer(self.moe_inds_buf, 0, 8);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                        enc.setValue(dn_p, 10);
                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(tp5.moe_up_relu2_bf16);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.up_descs_buf, 0, 6);
                        enc.setBuffer(self.normed_buf, 0, 7);
                        enc.setBuffer(self.moe_inds_buf, 0, 8);
                        enc.setBuffer(self.moe_act_buf, 0, 9);
                        enc.setValue(up_p, 10);
                        enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(tp5.moe_down_f32);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.down_descs_buf, 0, 6);
                        enc.setBuffer(self.moe_act_buf, 0, 7);
                        enc.setBuffer(self.moe_inds_buf, 0, 8);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                        enc.setValue(dn_p, 10);
                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    const cp = ErgoExpertCombineParams{
                        .rows = rows,
                        .hidden = H,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .eps = c.rms_eps,
                    };
                    if (H % 4 == 0 and self.proj_big_buf.len >= @as(usize, rows) * c.num_experts_per_tok * 4) {
                        enc.setPipeline(ep.expert_inv_rms_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setValue(cp, 2);
                        enc.dispatchGroups(.{ .width = c.num_experts_per_tok, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(ep.expert_combine_tiled_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_weights_buf, 0, 3);
                        enc.setRef(el.expert_output_norm, 4);
                        enc.setBuffer(self.delta_buf, 0, 5);
                        enc.setValue(cp, 6);
                        enc.dispatchGroups(.{ .width = (H + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(ep.expert_combine_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.moe_inds_buf, 0, 1);
                        enc.setBuffer(self.moe_weights_buf, 0, 2);
                        enc.setRef(el.expert_output_norm, 3);
                        enc.setBuffer(self.delta_buf, 0, 4);
                        enc.setValue(cp, 5);
                        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                }

                // Shared Expert: Hybrid ANE + GPU tail (prefill) or GPU shared_up -> ReLU^2 -> shared_down (decode)
                if (ane_sig_out) |sig_out| {
                    const as = self.ergo_ane.?;
                    // Compute tail rows [ane_rows .. rows) on GPU BEFORE waiting on ANE!
                    if (ane_rows < rows) {
                        const gpu_rows: u32 = rows - ane_rows;
                        const tail_byte_off: usize = @as(usize, ane_rows) * H * 2;
                        dispatchErgoLinear(self, &enc, self.normed_buf.view(tail_byte_off), el.shared_up, self.proj_big_buf.view(0), gpu_rows);
                        enc.barrier();

                        if (el.shared_down == .sparse_q8_nm) {
                            self.dispatchSparseQ8Nm(&enc, self.proj_big_buf.view(0), el.shared_down.sparse_q8_nm, self.moe_shared_out_buf.view(tail_byte_off), gpu_rows, false);
                            enc.barrier();
                        } else {
                            const sh_cnt: u32 = gpu_rows * @as(u32, @intCast(c.moe_shared_intermediate_size));
                            enc.setPipeline(ep.relu2);
                            enc.setBuffer(self.proj_big_buf, 0, 0);
                            enc.setBuffer(self.proj_big_buf, 0, 1);
                            enc.setValue(sh_cnt, 2);
                            enc.dispatchThreads(.{ .width = sh_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            dispatchErgoLinear(self, &enc, self.proj_big_buf.view(0), el.shared_down, self.moe_shared_out_buf.view(tail_byte_off), gpu_rows);
                            enc.barrier();
                        }
                    }
                    enc.updateFence(self.fence);
                    enc.end();
                    cb.commit();
                    cb = self.ctx.beginCommandBuffer();
                    cb.queueWaitForEvent(as.event, sig_out);
                    enc = cb.beginCompute();
                    enc.waitFence(self.fence);
                    for (0..ane_num_slices) |si| {
                        const row_off: u32 = @intCast(si * ane_slice_s);
                        const row_cnt: u32 = @min(ane_slice_s, ane_rows - row_off);
                        enc.setPipeline(ep.ane_fp16_to_bf16);
                        enc.setBuffer(as.out_surfs[si].buffer, 0, 0);
                        enc.setBuffer(self.moe_shared_gate_buf, 0, 1);
                        enc.setBuffer(self.moe_shared_out_buf, 0, 2);
                        enc.setValue(ErgoAneLayoutParams{
                            .row_offset = row_off,
                            .row_count = row_cnt,
                            .hidden = H,
                            .slice_s = ane_slice_s,
                            .scale = as.out_scale,
                        }, 3);
                        enc.dispatchGroups(.{ .width = ane_slice_s / 32, .height = (H + 31) / 32, .depth = 1 }, .{ .width = 32, .height = 8, .depth = 1 });
                    }
                    enc.barrier();
                } else if (!shared_already_done) {
                    dispatchErgoLinear(self, &enc, self.normed_buf.view(0), el.shared_up, self.proj_big_buf.view(0), rows);
                    enc.barrier();

                    if (el.shared_down == .sparse_q8_nm) {
                        self.dispatchSparseQ8Nm(&enc, self.proj_big_buf.view(0), el.shared_down.sparse_q8_nm, self.moe_shared_out_buf.view(0), rows, false);
                        enc.barrier();
                    } else {
                        const sh_cnt: u32 = rows * @as(u32, @intCast(c.moe_shared_intermediate_size));
                        enc.setPipeline(ep.relu2);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setValue(sh_cnt, 2);
                        enc.dispatchThreads(.{ .width = sh_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        dispatchErgoLinear(self, &enc, self.proj_big_buf.view(0), el.shared_down, self.moe_shared_out_buf.view(0), rows);
                        enc.barrier();
                    }
                }
            }

            // 2d. Fused Sublayer Boundary 2 (optional shared RMSNorm+add -> post_ffn_norm -> spherical residual -> next_norm)
            const has_next: bool = (li + 1 < c.num_layers) or want_logits;
            const next_w_ref = if (li + 1 < c.num_layers) self.w.layers[li + 1].ergo.attention_norm else self.w.final_norm;
            enc.setPipeline(ep.residual_norm);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.moe_shared_out_buf, 0, 1);
            enc.setRef(if (el.is_moe) el.shared_output_norm else el.post_ffn_norm, 2);
            enc.setRef(el.post_ffn_norm, 3);
            enc.setRef(el.post_ffn_residual_scale, 4);
            enc.setRef(next_w_ref, 5);
            enc.setBuffer(self.ergo_res_buf, 0, 6);
            enc.setBuffer(self.normed_buf, 0, 7);
            enc.setValue(ErgoResidualNormParams{
                .rows = rows,
                .hidden = H,
                .has_shared = if (el.is_moe) 1 else 0,
                .has_next_norm = if (has_next) 1 else 0,
                .eps = c.rms_eps,
            }, 8);
            enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            if (self.taps_buf) |tbuf| { // Ergo-dspark aux capture: post-FFN bf16(residual) after layer l
                if (tap_cursor < self.ergo_tap_count and li == self.ergo_tap_layers[tap_cursor]) {
                    const cnt: u32 = rows * H;
                    enc.setPipeline(ep.f32_to_bf16);
                    enc.setBuffer(self.ergo_res_buf, 0, 0);
                    enc.setBuffer(tbuf, tap_cursor * self.taps_layer_stride, 1);
                    enc.setValue(cnt, 2);
                    enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    tap_cursor += 1;

                    // As soon as Layer 61 post-FFN tap (tap 5/5) completes, launch Dual-Die 32-core ANE
                    // DSpark context projector asynchronously behind target GPU Layers 62 + 63 + lm_head!
                    if (tap_cursor == self.ergo_tap_count and rows <= 16 and
                        self.ane_dspark_active and
                        self.ane_dspark_ctx != null and self.ane_dspark_ev != null and self.ane_dspark_kv_ptr != null and
                        self.ctx.timeline == null)
                    {
                        enc.updateFence(self.fence);
                        enc.end();
                        self.ane_dspark_ev_val += 1;
                        cb.commitAndSignal(self.ane_dspark_ev.?, self.ane_dspark_ev_val);
                        const taps_ptr: [*]const u16 = @ptrCast(@alignCast(tbuf.ptr));
                        tf_ane_dspark_enqueue_async(
                            self.ane_dspark_ctx,
                            self.ane_dspark_ev.?.id,
                            self.ane_dspark_ev_val,
                            owner_mod.mtl.SharedEvent.waitCpuC,
                            taps_ptr,
                            self.taps_layer_stride,
                            0,
                            rows,
                            self.ane_dspark_kv_ptr.?,
                            self.ane_dspark_kv_stride_elems,
                        );
                        self.ane_dspark_pending = true;
                        self.ane_dspark_last_rows = rows;
                        cb = self.ctx.beginCommandBuffer();
                        enc = cb.beginCompute();
                        enc.waitFence(self.fence);
                    }
                }
            }

            if (ane_sig_out == null and (li + 1) % commit_every == 0 and li + 1 < c.num_layers) {
                enc.updateFence(self.fence);
                enc.end();
                cb.commit();
                cb = self.ctx.beginCommandBuffer();
                enc = cb.beginCompute();
                enc.waitFence(self.fence);
            }
        }

        // 3. LM Head (`output.weight`) + Argmax
        if (want_logits and stop_layer == c.num_layers) {
            const logit_rows: u32 = if (all_row_logits) rows else 1;
            const h_in_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * c.hidden_size * 2;
            if (!need_full_logits and logit_rows <= 16 and self.w.lm_head == .q8 and self.p.q8_nax_16_argmax != null) {
                const lm_q8 = self.w.lm_head.q8;
                const lm_tiles: u32 = @intCast(lm_q8.tiles());
                const use_sk8 = (q8ArgmaxUseSk8() and self.p.q8_nax_16_argmax_sk8 != null);
                enc.setPipeline(if (use_sk8) self.p.q8_nax_16_argmax_sk8.? else self.p.q8_nax_16_argmax.?);
                enc.setRef(self.normed_buf.view(h_in_off), 0);
                enc.setRef(lm_q8.ref, 1);
                enc.setBuffer(self.argmax_val_buf, 0, 2);
                enc.setBuffer(self.argmax_idx_buf, 0, 3);
                enc.setValue(owner_mod.Q8Params{
                    .M = @intCast(logit_rows),
                    .K = @intCast(lm_q8.k),
                    .N = @intCast(lm_q8.n),
                    .G = @intCast(lm_q8.groups()),
                    .first_row = 0,
                    .add_res = 0,
                    .tile_first = 0,
                }, 4);
                enc.dispatchGroups(.{ .width = 1, .height = lm_tiles, .depth = 1 }, .{ .width = if (use_sk8) 256 else 128, .height = 1, .depth = 1 });
                enc.barrier();

                const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = lm_tiles, .rows = logit_rows };
                enc.setPipeline(self.p.argmax_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setBuffer(self.out_val_buf, 0, 3);
                enc.setValue(ap, 4);
                enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                dispatchErgoLinear(self, &enc, self.normed_buf.view(h_in_off), self.w.lm_head, self.logits_buf.view(0), logit_rows);
                enc.barrier();

                const chunks: u32 = @intCast((c.vocab_size + 1023) / 1024);
                const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = chunks, .rows = logit_rows };
                enc.setPipeline(self.p.argmax_stage1);
                enc.setBuffer(self.logits_buf, 0, 0);
                enc.setBuffer(self.argmax_val_buf, 0, 1);
                enc.setBuffer(self.argmax_idx_buf, 0, 2);
                enc.setValue(ap, 3);
                enc.dispatchGroups(.{ .width = chunks, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.argmax_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setBuffer(self.out_val_buf, 0, 3);
                enc.setValue(ap, 4);
                enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }

        enc.end();
        cb.commit();
        const encode_ms = nowMs() - t_start;

        try self.ctx.waitIdle();
        if (self.w.ergo_dynamoe_store) |dm| dm.stepAndCommit(rows > 1);
        const wall_ms = nowMs() - t_start;
        self.last_timing = .{ .wall_ms = wall_ms, .encode_ms = encode_ms };
    }

    /// Prefill a prompt into a specific Ergo KV slot (`0 .. ergo_max_slots - 1`) starting at `start_pos`.
    /// Returns the greedy next token for the last row when `want_logits` is true.
    pub fn prefillErgoSlot(
        self: *Model,
        slot_id: u32,
        tokens: []const u32,
        start_pos: u32,
        want_logits: bool,
    ) !u32 {
        if (tokens.len == 0) return 0;
        if (slot_id >= self.ergo_max_slots) return error.InvalidSlot;
        const end_pos = start_pos + @as(u32, @intCast(tokens.len));
        if (end_pos > self.ergo_slot_global_cap) return error.ContextOverflow;

        const loc_base = self.ergoSlotLocalBase(slot_id);
        const loc_ring = self.ergoSlotLocalRing(slot_id);
        const glb_base = self.ergoSlotGlobalBase(slot_id);
        const loc_win: u32 = @intCast(self.c.local_attention_window);
        const chunk_cap: usize = if (slot_id == 0)
            @as(usize, self.max_rows)
        else
            @min(@as(usize, self.max_rows), @as(usize, loc_ring -| loc_win));

        var off: usize = 0;
        while (off < tokens.len) {
            const n: usize = @min(chunk_cap, tokens.len - off);
            const n32: u32 = @intCast(n);
            const is_last = (off + n == tokens.len);
            const t_buf = self.tokens_buf.slice(u32, n);
            const p_buf = self.positions_buf.slice(u32, n);
            const k_buf = self.kv_slots_buf.slice(u32, n);
            const s_buf = self.seq_lens_buf.slice(u32, n);
            const d_buf = self.ergo_row_kv_descs_buf.slice(ErgoRowKvDesc, n);
            for (0..n) |i| {
                const pos: u32 = start_pos + @as(u32, @intCast(off + i));
                t_buf[i] = tokens[off + i];
                p_buf[i] = pos;
                k_buf[i] = pos;
                s_buf[i] = pos + 1;
                d_buf[i] = .{
                    .local_base = loc_base,
                    .local_ring = loc_ring,
                    .global_base = glb_base,
                    .seq_len = pos + 1,
                };
            }
            const prev_mode = self.ergo_batched_mode;
            self.ergo_batched_mode = (slot_id != 0 or self.ergo_max_slots > 1);
            defer self.ergo_batched_mode = prev_mode;
            try self.executeErgo(n32, is_last and want_logits, false, false, nowMs());
            off += n;
        }
        return if (want_logits) self.out_tok_buf.slice(u32, 1)[0] else 0;
    }

    /// Execute a multi-stream batched forward pass across rows belonging to arbitrary Ergo KV slots.
    /// Returns greedy argmax tokens `out_tok_buf[0..tokens.len]` when `want_logits` is true.
    pub fn forwardErgoBatch(
        self: *Model,
        tokens: []const u32,
        positions: []const u32,
        slot_ids: []const u32,
        want_logits: bool,
        need_full_logits: bool,
    ) ![]const u32 {
        const n = tokens.len;
        if (n == 0 or n > self.max_rows) return error.InvalidBatchSize;
        if (positions.len != n or slot_ids.len != n) return error.InvalidBatchSize;
        const t_buf = self.tokens_buf.slice(u32, n);
        const p_buf = self.positions_buf.slice(u32, n);
        const k_buf = self.kv_slots_buf.slice(u32, n);
        const s_buf = self.seq_lens_buf.slice(u32, n);
        const d_buf = self.ergo_row_kv_descs_buf.slice(ErgoRowKvDesc, n);
        for (0..n) |i| {
            const sid = slot_ids[i];
            if (sid >= self.ergo_max_slots) return error.InvalidSlot;
            if (positions[i] >= self.ergo_slot_global_cap) return error.ContextOverflow;
            t_buf[i] = tokens[i];
            p_buf[i] = positions[i];
            k_buf[i] = positions[i];
            s_buf[i] = positions[i] + 1;
            d_buf[i] = .{
                .local_base = self.ergoSlotLocalBase(sid),
                .local_ring = self.ergoSlotLocalRing(sid),
                .global_base = self.ergoSlotGlobalBase(sid),
                .seq_len = positions[i] + 1,
            };
        }
        const prev_mode = self.ergo_batched_mode;
        self.ergo_batched_mode = true;
        defer self.ergo_batched_mode = prev_mode;
        try self.executeErgo(@intCast(n), want_logits, true, need_full_logits, nowMs());
        return self.out_tok_buf.slice(u32, n);
    }
};

fn executeErgoProfiled(
    self: *Model,
    rows: u32,
    want_logits: bool,
    all_row_logits: bool,
    need_full_logits: bool,
    t_start: f64,
) !void {
    const c = self.c;
    const ep = self.p.ergo.?;
    const H: u32 = @intCast(c.hidden_size);
    const hd: u32 = @intCast(c.head_dim);
    const qkv_stride: u32 = @intCast(c.num_heads * c.head_dim + 2 * c.num_kv_heads * c.head_dim);
    const local_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const qk_scale = ergo_mod.qkScale(c.global_attention_scale);
    ergo_mod.ropeTable(self.inv_freq_buf.slice([2]f32, rows * hd / 2), self.positions_buf.slice(u32, rows), hd, c.rope_theta);

    var ps = ErgoProfileStats{};
    var cb = self.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    enc.setPipeline(ep.embed_norm);
    enc.setBuffer(self.tokens_buf, 0, 0);
    enc.setRef(self.w.embed.codes, 1);
    enc.setRef(self.w.layers[0].ergo.attention_norm, 2);
    enc.setBuffer(self.ergo_res_buf, 0, 3);
    enc.setBuffer(self.normed_buf, 0, 4);
    enc.setValue(ErgoEmbedParams{
        .rows = rows,
        .hidden = H,
        .embed_dtype = @backingInt(self.w.embed.sb_dtype),
        .eps = c.rms_eps,
    }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    try flushTimed(self, &cb, &enc, &ps.embed);

    var local_idx: usize = 0;
    var global_idx: usize = 0;
    var tap_cursor: usize = 0;

    for (0..c.num_layers) |li| {
        const el = self.w.layers[li].ergo;

        dispatchErgoLinear(self, &enc, self.normed_buf.view(0), el.wqkv, self.proj_big_buf.view(0), rows);
        try flushTimed(self, &cb, &enc, &ps.wqkv);

        const k_ref = if (el.is_local)
            self.ergo_local_k_buf.view(local_idx * self.ergo_local_kv_stride)
        else
            self.k_cache_buf.view(global_idx * self.kv_layer_stride);
        const v_ref = if (el.is_local)
            self.ergo_local_v_buf.view(local_idx * self.ergo_local_kv_stride)
        else
            self.v_cache_buf.view(global_idx * self.kv_layer_stride);
        const ring_sz: u32 = if (el.is_local) self.ergo_local_ring_size else 0;
        if (el.is_local) local_idx += 1 else global_idx += 1;

        enc.setPipeline(ep.qk_norm_rope);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setRef(el.q_norm, 1);
        enc.setRef(el.k_norm, 2);
        enc.setBuffer(self.inv_freq_buf, 0, 3);
        enc.setBuffer(self.positions_buf, 0, 4);
        enc.setBuffer(self.kv_slots_buf, 0, 5);
        enc.setBuffer(self.attn_q_buf, 0, 6);
        enc.setRef(k_ref, 7);
        enc.setRef(v_ref, 8);
        enc.setValue(ErgoQkRopeParams{
            .rows = rows,
            .num_heads = @intCast(c.num_heads),
            .num_kv_heads = @intCast(c.num_kv_heads),
            .head_dim = hd,
            .qkv_stride = qkv_stride,
            .use_rope = if (el.is_local) 1 else 0,
            .ring_size = ring_sz,
            .eps = c.rms_eps,
            .qk_scale = if (el.is_local) 0 else qk_scale,
        }, 9);
        enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        try flushTimed(self, &cb, &enc, &ps.qk_rope);

        const use_gqa8 = (c.head_dim == 128 and c.num_kv_heads > 0 and c.num_heads == c.num_kv_heads * 8);
        if (use_gqa8) {
            const max_seq_len: u32 = self.seq_lens_buf.slice(u32, rows)[rows - 1];
            const num_splits: u32 = if (!el.is_local and rows <= 16 and max_seq_len >= 1024)
                @max(@as(u32, 1), @min(Model.max_splits / rows, max_seq_len / 512))
            else
                1;
            const sp_p = ErgoSplitAttnParams{
                .rows = rows,
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(c.num_kv_heads),
                .ring_size = ring_sz,
                .sliding_window = if (el.is_local) @intCast(c.local_attention_window) else 0,
                .num_splits = num_splits,
                .scale = local_scale,
            };
            enc.setPipeline(ep.flash_attn_gqa8);
            enc.setBuffer(self.attn_q_buf, 0, 0);
            enc.setRef(k_ref, 1);
            enc.setRef(v_ref, 2);
            enc.setBuffer(self.seq_lens_buf, 0, 3);
            enc.setBuffer(self.act_buf, 0, 4);
            enc.setBuffer(self.partial_acc_buf, 0, 5);
            enc.setBuffer(self.partial_ml_buf, 0, 6);
            enc.setValue(sp_p, 7);
            enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = num_splits, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
            if (num_splits > 1) {
                enc.barrier();
                enc.setPipeline(ep.flash_attn_gqa8_combine);
                enc.setBuffer(self.partial_acc_buf, 0, 0);
                enc.setBuffer(self.partial_ml_buf, 0, 1);
                enc.setBuffer(self.act_buf, 0, 2);
                enc.setValue(sp_p, 3);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            }
        } else {
            enc.setPipeline(ep.flash_attn);
            enc.setBuffer(self.attn_q_buf, 0, 0);
            enc.setRef(k_ref, 1);
            enc.setRef(v_ref, 2);
            enc.setBuffer(self.seq_lens_buf, 0, 3);
            enc.setBuffer(self.act_buf, 0, 4);
            enc.setValue(ErgoAttnParams{
                .rows = rows,
                .num_heads = @intCast(c.num_heads),
                .num_kv_heads = @intCast(c.num_kv_heads),
                .ring_size = ring_sz,
                .sliding_window = if (el.is_local) @intCast(c.local_attention_window) else 0,
                .scale = local_scale,
            }, 5);
            enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        try flushTimed(self, &cb, &enc, &ps.attn);

        dispatchErgoLinear(self, &enc, self.act_buf.view(0), el.wo, self.delta_buf.view(0), rows);
        try flushTimed(self, &cb, &enc, &ps.wo);

        enc.setPipeline(ep.residual_norm);
        enc.setBuffer(self.delta_buf, 0, 0);
        enc.setBuffer(self.moe_shared_out_buf, 0, 1);
        enc.setRef(el.post_attention_norm, 2);
        enc.setRef(el.post_attention_norm, 3);
        enc.setRef(el.post_attention_residual_scale, 4);
        enc.setRef(el.ffn_norm, 5);
        enc.setBuffer(self.ergo_res_buf, 0, 6);
        enc.setBuffer(self.normed_buf, 0, 7);
        enc.setValue(ErgoResidualNormParams{
            .rows = rows,
            .hidden = H,
            .has_shared = 0,
            .has_next_norm = 1,
            .eps = c.rms_eps,
        }, 8);
        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        try flushTimed(self, &cb, &enc, &ps.res1);

        if (!el.is_moe) {
            dispatchErgoLinear(self, &enc, self.normed_buf.view(0), el.dense_up, self.proj_big_buf.view(0), rows);
            enc.barrier();
            const cnt: u32 = rows * @as(u32, @intCast(c.first_dense_intermediate_size));
            enc.setPipeline(ep.relu2);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setBuffer(self.proj_big_buf, 0, 1);
            enc.setValue(cnt, 2);
            enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
            dispatchErgoLinear(self, &enc, self.proj_big_buf.view(0), el.dense_down, self.delta_buf.view(0), rows);
            try flushTimed(self, &cb, &enc, &ps.dense_ffn);
        } else {
            const rp = ErgoRouterParams{
                .rows = rows,
                .hidden = H,
                .n_experts = @intCast(c.n_routed_experts),
                .top_k = @intCast(c.num_experts_per_tok),
                .has_bias = 1,
                .routed_scaling_factor = c.routed_scaling_factor,
            };
            if (c.n_routed_experts <= 256 and self.proj_big_buf.len >= @as(usize, rows) * c.n_routed_experts * 4) {
                enc.setPipeline(ep.router_logits);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setRef(el.gate_kernel_t, 1);
                enc.setRef(el.router_bias, 2);
                enc.setBuffer(self.moe_logits_buf, 0, 3);
                enc.setBuffer(self.proj_big_buf, 0, 4);
                enc.setValue(rp, 5);
                enc.dispatchGroups(.{ .width = (c.n_routed_experts + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(ep.router_topk);
                enc.setBuffer(self.moe_logits_buf, 0, 0);
                enc.setBuffer(self.proj_big_buf, 0, 1);
                enc.setBuffer(self.moe_inds_buf, 0, 2);
                enc.setBuffer(self.moe_weights_buf, 0, 3);
                enc.setValue(rp, 4);
                enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(ep.router);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setRef(el.gate_kernel_t, 1);
                enc.setRef(el.router_bias, 2);
                enc.setBuffer(self.moe_inds_buf, 0, 3);
                enc.setBuffer(self.moe_weights_buf, 0, 4);
                enc.setValue(rp, 5);
                enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            try flushTimed(self, &cb, &enc, &ps.router);

            if (self.w.ergo_dynamoe_store) |dm| {
                try dm.dispatchLayer(&enc, li, self.normed_buf, self.moe_inds_buf, self.ergo_expert_f32_buf, rows);
                try flushTimed(self, &cb, &enc, &ps.moe_up);
                const top_k_u32: u32 = @intCast(c.num_experts_per_tok);
                const cp = ErgoExpertCombineParams{
                    .rows = rows,
                    .hidden = H,
                    .top_k = top_k_u32,
                    .eps = c.rms_eps,
                };
                enc.setPipeline(ep.expert_inv_rms_f32);
                enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                enc.setBuffer(self.proj_big_buf, 0, 1);
                enc.setValue(cp, 2);
                enc.dispatchGroups(.{ .width = top_k_u32, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(ep.expert_combine_tiled_f32);
                enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                enc.setBuffer(self.proj_big_buf, 0, 1);
                enc.setBuffer(self.moe_inds_buf, 0, 2);
                enc.setBuffer(self.moe_weights_buf, 0, 3);
                enc.setRef(el.expert_output_norm, 4);
                enc.setBuffer(self.delta_buf, 0, 5);
                enc.setValue(cp, 6);
                enc.dispatchGroups(.{ .width = (H + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                try flushTimed(self, &cb, &enc, &ps.moe_combine);
            } else if (el.sioq7_moe) |ml| {
                const s7p = self.p.sioq7.?;
                const top_k_u32: u32 = @intCast(c.num_experts_per_tok);
                const up_p = Sioq7MoeParams{
                    .rows = rows,
                    .n = ml.padded_inter,
                    .k = ml.padded_hidden,
                    .orig_n = ml.moe_inter,
                    .orig_k = ml.hidden_size,
                    .top_k = top_k_u32,
                    .num_experts = ml.num_experts,
                    .mode_flags = if (ml.padded_hidden % 512 == 0) 1 else 0,
                };
                const dn_p = Sioq7MoeParams{
                    .rows = rows,
                    .n = ml.hidden_size,
                    .k = ml.moe_inter,
                    .orig_n = ml.hidden_size,
                    .orig_k = ml.moe_inter,
                    .top_k = top_k_u32,
                    .num_experts = ml.num_experts,
                    .mode_flags = 0,
                };
                const total_slots: u32 = rows * top_k_u32;
                const env_bm = sioq7NaxBmOverride();
                const has_nax_128 = (s7p.tfp6_moe_up_relu2_nax_i8_bf16_128 != null and s7p.dn_nax_sq_f32_128 != null);
                const has_nax_64 = (s7p.tfp6_moe_up_relu2_nax_i8_bf16_64 != null and s7p.dn_nax_sq_f32_64 != null);
                const has_nax_32 = (s7p.tfp6_moe_up_relu2_nax_i8_bf16_32 != null and s7p.dn_nax_sq_f32_32 != null);
                const nax_bm_p: u32 = if (env_bm == 128 and has_nax_128)
                    128
                else if (env_bm == 64 and has_nax_64)
                    64
                else if (env_bm == 32 and has_nax_32)
                    32
                else if (env_bm == 16)
                    16
                else if (rows >= 768 and has_nax_64)
                    64
                else if (rows >= 384 and has_nax_32)
                    32
                else
                    16;
                const max_tiles: u32 = (total_slots + nax_bm_p - 1) / nax_bm_p + ml.num_experts;
                const dispatch_tiles: u32 = @min(total_slots, max_tiles);

                if (rows == 1 and
                    ml.padded_hidden % 512 == 0 and
                    ml.padded_inter % 128 == 0 and
                    self.proj_big_buf.len >= @as(usize, top_k_u32) * ml.padded_hidden * 4 and
                    self.ergo_expert_f32_buf.len >= 4 * @as(usize, top_k_u32) * ml.padded_inter * 4)
                {
                    enc.setPipeline(s7p.tfp6_fwht_x_f32);
                    enc.setBuffer(ml.up_su_sv_buf, 0, 0);
                    enc.setBuffer(ml.up_descs_buf, 0, 1);
                    enc.setBuffer(self.normed_buf, 0, 2);
                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                    enc.setBuffer(self.proj_big_buf, 0, 4);
                    enc.setValue(up_p, 5);
                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = top_k_u32, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(s7p.tfp6_moe_up_sk4_partial_f32);
                    enc.setBuffer(ml.up_weights_buf, 0, 0);
                    enc.setBuffer(ml.up_scales_buf, 0, 1);
                    enc.setBuffer(ml.up_descs_buf, 0, 2);
                    enc.setBuffer(self.proj_big_buf, 0, 3);
                    enc.setBuffer(self.moe_inds_buf, 0, 4);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                    enc.setValue(up_p, 6);
                    enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = top_k_u32, .depth = 4 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(s7p.tfp6_moe_up_sk4_reduce_relu2_bf16);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(ml.up_su_sv_buf, 0, 1);
                    enc.setBuffer(ml.up_descs_buf, 0, 2);
                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                    enc.setBuffer(self.moe_act_buf, 0, 4);
                    enc.setValue(up_p, 5);
                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = top_k_u32, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_up);
                } else if (rows >= 2 and rows <= 16 and
                    ml.padded_hidden % 512 == 0 and
                    ml.padded_inter % 128 == 0 and
                    self.proj_big_buf.len >= @as(usize, total_slots) * ml.padded_hidden * 4 and
                    self.ergo_expert_f32_buf.len >= 4 * @as(usize, total_slots) * ml.padded_inter * 4)
                {
                    var bkt_p = up_p;
                    bkt_p.mode_flags = 2;
                    const max_tiles_2: u32 = (total_slots + 1) / 2 + ml.num_experts;
                    const dispatch_tiles_2: u32 = @min(total_slots, max_tiles_2);

                    enc.setPipeline(s7p.moe_bucket_tokens);
                    enc.setBuffer(self.moe_inds_buf, 0, 0);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 1);
                    enc.setBuffer(self.moe_buckets_buf, 0, 2);
                    enc.setValue(bkt_p, 3);
                    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_bucket);

                    enc.setPipeline(s7p.tfp6_fwht_x_f32);
                    enc.setBuffer(ml.up_su_sv_buf, 0, 0);
                    enc.setBuffer(ml.up_descs_buf, 0, 1);
                    enc.setBuffer(self.normed_buf, 0, 2);
                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                    enc.setBuffer(self.proj_big_buf, 0, 4);
                    enc.setValue(up_p, 5);
                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(s7p.tfp6_moe_up_sk4_batched_partial_f32);
                    enc.setBuffer(ml.up_weights_buf, 0, 0);
                    enc.setBuffer(ml.up_scales_buf, 0, 1);
                    enc.setBuffer(ml.up_descs_buf, 0, 2);
                    enc.setBuffer(self.proj_big_buf, 0, 3);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 4);
                    enc.setBuffer(self.moe_buckets_buf, 0, 5);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 6);
                    enc.setValue(up_p, 7);
                    enc.dispatchGroups(.{ .width = dispatch_tiles_2, .height = ml.padded_inter / 128, .depth = 4 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(s7p.tfp6_moe_up_sk4_reduce_relu2_bf16);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(ml.up_su_sv_buf, 0, 1);
                    enc.setBuffer(ml.up_descs_buf, 0, 2);
                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                    enc.setBuffer(self.moe_act_buf, 0, 4);
                    enc.setValue(up_p, 5);
                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_up);
                } else {
                    const use_nax_up = (rows >= 17 and s7p.tfp6_moe_up_relu2_nax_i8_bf16 != null);
                    var bkt_nax_p = up_p;
                    if (nax_bm_p > 16) bkt_nax_p.mode_flags = nax_bm_p;
                    enc.setPipeline(s7p.moe_bucket_tokens);
                    enc.setBuffer(self.moe_inds_buf, 0, 0);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 1);
                    enc.setBuffer(self.moe_buckets_buf, 0, 2);
                    enc.setValue(bkt_nax_p, 3);
                    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_bucket);

                    const up_pipe_p = if (nax_bm_p == 128)
                        s7p.tfp6_moe_up_relu2_nax_i8_bf16_128.?
                    else if (nax_bm_p == 64)
                        s7p.tfp6_moe_up_relu2_nax_i8_bf16_64.?
                    else if (nax_bm_p == 32)
                        s7p.tfp6_moe_up_relu2_nax_i8_bf16_32.?
                    else if (use_nax_up)
                        s7p.tfp6_moe_up_relu2_nax_i8_bf16.?
                    else
                        s7p.tfp6_moe_up_relu2_batched_bf16;
                    enc.setPipeline(up_pipe_p);
                    enc.setBuffer(ml.up_weights_buf, 0, 0);
                    enc.setBuffer(ml.up_scales_buf, 0, 1);
                    enc.setBuffer(ml.up_su_sv_buf, 0, 2);
                    enc.setBuffer(ml.up_descs_buf, 0, 3);
                    enc.setBuffer(self.normed_buf, 0, 4);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 5);
                    enc.setBuffer(self.moe_buckets_buf, 0, 6);
                    enc.setBuffer(self.moe_act_buf, 0, 7);
                    enc.setValue(up_p, 8);
                    enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.padded_inter / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_up);
                }

                {
                    const n_act = @as(usize, rows) * top_k_u32 * ml.moe_inter;
                    const act_u16 = self.moe_act_buf.slice(u16, n_act);
                    var l_nz: u64 = 0;
                    for (act_u16) |bits| {
                        if ((bits & 0x7FFF) != 0) l_nz += 1;
                    }
                    ps.routed_nz += l_nz;
                    ps.routed_tot += n_act;
                    const pct = 100.0 * @as(f64, @floatFromInt(l_nz)) / @as(f64, @floatFromInt(n_act));
                    if (pct < ps.routed_layer_min_pct) ps.routed_layer_min_pct = pct;
                    if (pct > ps.routed_layer_max_pct) ps.routed_layer_max_pct = pct;
                }

                const sq_bytes: usize = @as(usize, total_slots) * (ml.hidden_size / 128) * 4;
                const use_fused_sq: bool = (H % 128 == 0 and self.proj_big_buf.len >= sq_bytes);
                if (rows <= 16 or s7p.dn_nax_f32 == null) {
                    enc.setPipeline(s7p.moe_relu2_sparse_index);
                    enc.setBuffer(self.moe_act_buf, 0, 0);
                    enc.setBuffer(self.ergo_sparse_idx_buf, 0, 1);
                    enc.setBuffer(self.ergo_sparse_val_buf, 0, 2);
                    enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 3);
                    enc.setValue(dn_p, 4);
                    enc.dispatchGroups(.{ .width = top_k_u32, .height = rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                    enc.barrier();

                    if (use_fused_sq) {
                        enc.setPipeline(s7p.dn_sparse_sq_f32);
                        enc.setBuffer(ml.dn_payload_buf, 0, 0);
                        enc.setBuffer(ml.dn_descs_buf, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.ergo_sparse_idx_buf, 0, 3);
                        enc.setBuffer(self.ergo_sparse_val_buf, 0, 4);
                        enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 5);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 6);
                        enc.setBuffer(self.proj_big_buf, 0, 7);
                        enc.setValue(dn_p, 8);
                        enc.dispatchGroups(.{ .width = ml.hidden_size / 128, .height = top_k_u32, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        try flushTimed(self, &cb, &enc, &ps.moe_down);
                    } else {
                        enc.setPipeline(s7p.dn_sparse_f32);
                        enc.setBuffer(ml.dn_payload_buf, 0, 0);
                        enc.setBuffer(ml.dn_descs_buf, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.ergo_sparse_idx_buf, 0, 3);
                        enc.setBuffer(self.ergo_sparse_val_buf, 0, 4);
                        enc.setBuffer(self.ergo_sparse_cnt_buf, 0, 5);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 6);
                        enc.setValue(dn_p, 7);
                        enc.dispatchGroups(.{ .width = ml.hidden_size / 128, .height = top_k_u32, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        try flushTimed(self, &cb, &enc, &ps.moe_down);
                    }
                } else if (use_fused_sq and s7p.dn_nax_sq_f32 != null) {
                    const dn_pipe_d = if (nax_bm_p == 128)
                        s7p.dn_nax_sq_f32_128.?
                    else if (nax_bm_p == 64)
                        s7p.dn_nax_sq_f32_64.?
                    else if (nax_bm_p == 32)
                        s7p.dn_nax_sq_f32_32.?
                    else
                        s7p.dn_nax_sq_f32.?;
                    enc.setPipeline(dn_pipe_d);
                    enc.setBuffer(ml.dn_payload_buf, 0, 0);
                    enc.setBuffer(ml.dn_descs_buf, 0, 1);
                    enc.setBuffer(self.moe_act_buf, 0, 2);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 3);
                    enc.setBuffer(self.moe_buckets_buf, 0, 4);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                    enc.setBuffer(self.proj_big_buf, 0, 6);
                    enc.setValue(dn_p, 7);
                    enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.hidden_size / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_down);
                } else {
                    enc.setPipeline(s7p.dn_nax_f32.?);
                    enc.setBuffer(ml.dn_payload_buf, 0, 0);
                    enc.setBuffer(ml.dn_descs_buf, 0, 1);
                    enc.setBuffer(self.moe_act_buf, 0, 2);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 3);
                    enc.setBuffer(self.moe_buckets_buf, 0, 4);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                    enc.setValue(dn_p, 6);
                    enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.hidden_size / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_down);
                }

                const cp = ErgoExpertCombineParams{
                    .rows = rows,
                    .hidden = H,
                    .top_k = top_k_u32,
                    .eps = c.rms_eps,
                };
                if (use_fused_sq and (rows <= 16 or s7p.dn_nax_sq_f32 != null)) {
                    enc.setPipeline(ep.expert_combine_sq_f32);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                    enc.setBuffer(self.moe_weights_buf, 0, 3);
                    enc.setRef(el.expert_output_norm, 4);
                    enc.setBuffer(self.delta_buf, 0, 5);
                    enc.setValue(cp, 6);
                    enc.dispatchGroups(.{ .width = (H + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                } else if (H % 4 == 0 and self.proj_big_buf.len >= @as(usize, rows) * top_k_u32 * 4) {
                    enc.setPipeline(ep.expert_inv_rms_f32);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setValue(cp, 2);
                    enc.dispatchGroups(.{ .width = top_k_u32, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(ep.expert_combine_tiled_f32);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                    enc.setBuffer(self.moe_weights_buf, 0, 3);
                    enc.setRef(el.expert_output_norm, 4);
                    enc.setBuffer(self.delta_buf, 0, 5);
                    enc.setValue(cp, 6);
                    enc.dispatchGroups(.{ .width = (H + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(ep.expert_combine_f32);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.moe_inds_buf, 0, 1);
                    enc.setBuffer(self.moe_weights_buf, 0, 2);
                    enc.setRef(el.expert_output_norm, 3);
                    enc.setBuffer(self.delta_buf, 0, 4);
                    enc.setValue(cp, 5);
                    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                }
                try flushTimed(self, &cb, &enc, &ps.moe_combine);
            } else if (el.tfq5_moe) |ml| {
                const tp5 = self.p.tfq5.?;
                const up_p = Tfq5MoeParams{
                    .rows = rows,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .n = ml.padded_inter,
                    .k = ml.padded_hidden,
                    .orig_n = ml.moe_inter,
                    .orig_k = ml.hidden_size,
                    .add_res = 0,
                    .eps = c.rms_eps,
                };
                const dn_p = Tfq5MoeParams{
                    .rows = rows,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .n = ml.padded_hidden,
                    .k = ml.padded_inter,
                    .orig_n = ml.hidden_size,
                    .orig_k = ml.moe_inter,
                    .add_res = 0,
                    .eps = c.rms_eps,
                };
                if (rows >= 2 and ml.padded_hidden % 128 == 0 and ml.padded_inter % 128 == 0 and c.n_routed_experts <= 512) {
                    const total_slots: u32 = rows * @as(u32, @intCast(c.num_experts_per_tok));
                    const use_nax_moe = (rows >= 32 and tp5.moe_up_relu2_nax_bf16 != null and tp5.moe_down_nax_f32 != null);
                    const tile_bm: u32 = if (use_nax_moe) 32 else tfq5_mod.moe_tile_bm;
                    const max_tiles: u32 = (total_slots + tile_bm - 1) / tile_bm + @as(u32, @intCast(c.n_routed_experts));
                    const dispatch_tiles = @min(total_slots, max_tiles);
                    enc.setPipeline(tp5.moe_bucket_tokens);
                    enc.setBuffer(self.moe_inds_buf, 0, 0);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 1);
                    enc.setBuffer(self.moe_buckets_buf, 0, 2);
                    enc.setValue(tfq5_mod.MoeBucketParams{
                        .rows = rows,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .n_experts = @intCast(c.n_routed_experts),
                        .pad0 = if (use_nax_moe) tile_bm else 0,
                    }, 3);
                    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_bucket);

                    var up_p_b = up_p;
                    if (!use_nax_moe and ml.padded_hidden % 512 == 0) up_p_b.add_res = 2;
                    enc.setPipeline(if (use_nax_moe) tp5.moe_up_relu2_nax_bf16.? else tp5.moe_up_relu2_batched_bf16);
                    enc.setBuffer(ml.weights_buf, 0, 0);
                    enc.setBuffer(ml.scales_buf, 0, 1);
                    enc.setBuffer(ml.su_sv_buf, 0, 2);
                    enc.setRef(ml.lut_fp16, 3);
                    enc.setBuffer(ml.rb_rates_buf, 0, 4);
                    enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                    enc.setBuffer(ml.up_descs_buf, 0, 6);
                    enc.setBuffer(self.normed_buf, 0, 7);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 8);
                    enc.setBuffer(self.moe_buckets_buf, 0, 9);
                    enc.setBuffer(self.moe_act_buf, 0, 10);
                    enc.setValue(up_p_b, 11);
                    enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.padded_inter / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_up);

                    // Measure live routed ReLU^2 non-zero %
                    const n_act = @as(usize, rows) * c.num_experts_per_tok * ml.moe_inter;
                    const act_u16 = self.moe_act_buf.slice(u16, n_act);
                    var l_nz: u64 = 0;
                    for (act_u16) |bits| {
                        if ((bits & 0x7FFF) != 0) l_nz += 1;
                    }
                    ps.routed_nz += l_nz;
                    ps.routed_tot += n_act;
                    const pct = 100.0 * @as(f64, @floatFromInt(l_nz)) / @as(f64, @floatFromInt(n_act));
                    if (pct < ps.routed_layer_min_pct) ps.routed_layer_min_pct = pct;
                    if (pct > ps.routed_layer_max_pct) ps.routed_layer_max_pct = pct;

                    enc.setPipeline(if (use_nax_moe) tp5.moe_down_nax_f32.? else tp5.moe_down_batched_f32);
                    enc.setBuffer(ml.weights_buf, 0, 0);
                    enc.setBuffer(ml.scales_buf, 0, 1);
                    enc.setBuffer(ml.su_sv_buf, 0, 2);
                    enc.setRef(ml.lut_fp16, 3);
                    enc.setBuffer(ml.rb_rates_buf, 0, 4);
                    enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                    enc.setBuffer(ml.down_descs_buf, 0, 6);
                    enc.setBuffer(self.moe_act_buf, 0, 7);
                    enc.setBuffer(self.ergo_moe_tiles_buf, 0, 8);
                    enc.setBuffer(self.moe_buckets_buf, 0, 9);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 10);
                    enc.setValue(dn_p, 11);
                    enc.dispatchGroups(.{ .width = dispatch_tiles, .height = ml.padded_hidden / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_down);
                } else if (rows == 1 and
                    ml.padded_hidden % 512 == 0 and
                    ml.padded_inter % 128 == 0 and
                    self.proj_big_buf.len >= @as(usize, c.num_experts_per_tok) * @max(ml.padded_hidden, ml.padded_inter) * 2 and
                    self.ergo_expert_f32_buf.len >= 4 * @as(usize, c.num_experts_per_tok) * ml.padded_inter * 4)
                {
                    enc.setPipeline(tp5.moe_fwht_x_bf16);
                    enc.setBuffer(ml.su_sv_buf, 0, 0);
                    enc.setBuffer(ml.up_descs_buf, 0, 1);
                    enc.setBuffer(self.normed_buf, 0, 2);
                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                    enc.setBuffer(self.proj_big_buf, 0, 4);
                    enc.setValue(up_p, 5);
                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(tp5.moe_up_sk4_partial_f32);
                    enc.setBuffer(ml.weights_buf, 0, 0);
                    enc.setBuffer(ml.scales_buf, 0, 1);
                    enc.setRef(ml.lut_fp16, 2);
                    enc.setBuffer(ml.rb_rates_buf, 0, 3);
                    enc.setBuffer(ml.rb_woffs_buf, 0, 4);
                    enc.setBuffer(ml.up_descs_buf, 0, 5);
                    enc.setBuffer(self.proj_big_buf, 0, 6);
                    enc.setBuffer(self.moe_inds_buf, 0, 7);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 8);
                    enc.setValue(up_p, 9);
                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = 4 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(tp5.moe_up_sk4_reduce_relu2_bf16);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(ml.su_sv_buf, 0, 1);
                    enc.setBuffer(ml.up_descs_buf, 0, 2);
                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                    enc.setBuffer(self.moe_act_buf, 0, 4);
                    enc.setValue(up_p, 5);
                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_up);

                    const n_act = @as(usize, rows) * c.num_experts_per_tok * ml.moe_inter;
                    const act_u16 = self.moe_act_buf.slice(u16, n_act);
                    var l_nz: u64 = 0;
                    for (act_u16) |bits| {
                        if ((bits & 0x7FFF) != 0) l_nz += 1;
                    }
                    ps.routed_nz += l_nz;
                    ps.routed_tot += n_act;
                    const pct = 100.0 * @as(f64, @floatFromInt(l_nz)) / @as(f64, @floatFromInt(n_act));
                    if (pct < ps.routed_layer_min_pct) ps.routed_layer_min_pct = pct;
                    if (pct > ps.routed_layer_max_pct) ps.routed_layer_max_pct = pct;

                    var dn_fwht_p = dn_p;
                    dn_fwht_p.add_res = 1;
                    enc.setPipeline(tp5.moe_fwht_x_bf16);
                    enc.setBuffer(ml.su_sv_buf, 0, 0);
                    enc.setBuffer(ml.down_descs_buf, 0, 1);
                    enc.setBuffer(self.moe_act_buf, 0, 2);
                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                    enc.setBuffer(self.proj_big_buf, 0, 4);
                    enc.setValue(dn_fwht_p, 5);
                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(tp5.moe_down_fast_f32);
                    enc.setBuffer(ml.weights_buf, 0, 0);
                    enc.setBuffer(ml.scales_buf, 0, 1);
                    enc.setBuffer(ml.su_sv_buf, 0, 2);
                    enc.setRef(ml.lut_fp16, 3);
                    enc.setBuffer(ml.rb_rates_buf, 0, 4);
                    enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                    enc.setBuffer(ml.down_descs_buf, 0, 6);
                    enc.setBuffer(self.proj_big_buf, 0, 7);
                    enc.setBuffer(self.moe_inds_buf, 0, 8);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                    enc.setValue(dn_p, 10);
                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_down);
                } else {
                    enc.setPipeline(tp5.moe_up_relu2_bf16);
                    enc.setBuffer(ml.weights_buf, 0, 0);
                    enc.setBuffer(ml.scales_buf, 0, 1);
                    enc.setBuffer(ml.su_sv_buf, 0, 2);
                    enc.setRef(ml.lut_fp16, 3);
                    enc.setBuffer(ml.rb_rates_buf, 0, 4);
                    enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                    enc.setBuffer(ml.up_descs_buf, 0, 6);
                    enc.setBuffer(self.normed_buf, 0, 7);
                    enc.setBuffer(self.moe_inds_buf, 0, 8);
                    enc.setBuffer(self.moe_act_buf, 0, 9);
                    enc.setValue(up_p, 10);
                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_up);

                    const n_act = @as(usize, rows) * c.num_experts_per_tok * ml.moe_inter;
                    const act_u16 = self.moe_act_buf.slice(u16, n_act);
                    var l_nz: u64 = 0;
                    for (act_u16) |bits| {
                        if ((bits & 0x7FFF) != 0) l_nz += 1;
                    }
                    ps.routed_nz += l_nz;
                    ps.routed_tot += n_act;
                    const pct = 100.0 * @as(f64, @floatFromInt(l_nz)) / @as(f64, @floatFromInt(n_act));
                    if (pct < ps.routed_layer_min_pct) ps.routed_layer_min_pct = pct;
                    if (pct > ps.routed_layer_max_pct) ps.routed_layer_max_pct = pct;

                    enc.setPipeline(tp5.moe_down_f32);
                    enc.setBuffer(ml.weights_buf, 0, 0);
                    enc.setBuffer(ml.scales_buf, 0, 1);
                    enc.setBuffer(ml.su_sv_buf, 0, 2);
                    enc.setRef(ml.lut_fp16, 3);
                    enc.setBuffer(ml.rb_rates_buf, 0, 4);
                    enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                    enc.setBuffer(ml.down_descs_buf, 0, 6);
                    enc.setBuffer(self.moe_act_buf, 0, 7);
                    enc.setBuffer(self.moe_inds_buf, 0, 8);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                    enc.setValue(dn_p, 10);
                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
                    try flushTimed(self, &cb, &enc, &ps.moe_down);
                }

                const cp = ErgoExpertCombineParams{
                    .rows = rows,
                    .hidden = H,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .eps = c.rms_eps,
                };
                if (H % 4 == 0 and self.proj_big_buf.len >= @as(usize, rows) * c.num_experts_per_tok * 4) {
                    enc.setPipeline(ep.expert_inv_rms_f32);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setValue(cp, 2);
                    enc.dispatchGroups(.{ .width = c.num_experts_per_tok, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(ep.expert_combine_tiled_f32);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                    enc.setBuffer(self.moe_weights_buf, 0, 3);
                    enc.setRef(el.expert_output_norm, 4);
                    enc.setBuffer(self.delta_buf, 0, 5);
                    enc.setValue(cp, 6);
                    enc.dispatchGroups(.{ .width = (H + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(ep.expert_combine_f32);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.moe_inds_buf, 0, 1);
                    enc.setBuffer(self.moe_weights_buf, 0, 2);
                    enc.setRef(el.expert_output_norm, 3);
                    enc.setBuffer(self.delta_buf, 0, 4);
                    enc.setValue(cp, 5);
                    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                }
                try flushTimed(self, &cb, &enc, &ps.moe_combine);
            }

            dispatchErgoLinear(self, &enc, self.normed_buf.view(0), el.shared_up, self.proj_big_buf.view(0), rows);
            try flushTimed(self, &cb, &enc, &ps.shared_up);

            if (el.shared_down == .sparse_q8_nm) {
                self.dispatchSparseQ8Nm(&enc, self.proj_big_buf.view(0), el.shared_down.sparse_q8_nm, self.moe_shared_out_buf.view(0), rows, false);
                try flushTimed(self, &cb, &enc, &ps.shared_down);
                if (rows <= 16) {
                    const cnts = self.ergo_sparse_cnt_buf.slice(u32, rows);
                    for (cnts) |ct| ps.shared_nz += ct;
                    ps.shared_tot += @as(u64, rows) * c.moe_shared_intermediate_size;
                }
            } else {
                const sh_cnt: u32 = rows * @as(u32, @intCast(c.moe_shared_intermediate_size));
                enc.setPipeline(ep.relu2);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setBuffer(self.proj_big_buf, 0, 1);
                enc.setValue(sh_cnt, 2);
                enc.dispatchThreads(.{ .width = sh_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                dispatchErgoLinear(self, &enc, self.proj_big_buf.view(0), el.shared_down, self.moe_shared_out_buf.view(0), rows);
                try flushTimed(self, &cb, &enc, &ps.shared_down);
            }
        }

        const has_next: bool = (li + 1 < c.num_layers) or want_logits;
        const next_w_ref = if (li + 1 < c.num_layers) self.w.layers[li + 1].ergo.attention_norm else self.w.final_norm;
        enc.setPipeline(ep.residual_norm);
        enc.setBuffer(self.delta_buf, 0, 0);
        enc.setBuffer(self.moe_shared_out_buf, 0, 1);
        enc.setRef(if (el.is_moe) el.shared_output_norm else el.post_ffn_norm, 2);
        enc.setRef(el.post_ffn_norm, 3);
        enc.setRef(el.post_ffn_residual_scale, 4);
        enc.setRef(next_w_ref, 5);
        enc.setBuffer(self.ergo_res_buf, 0, 6);
        enc.setBuffer(self.normed_buf, 0, 7);
        enc.setValue(ErgoResidualNormParams{
            .rows = rows,
            .hidden = H,
            .has_shared = if (el.is_moe) 1 else 0,
            .has_next_norm = if (has_next) 1 else 0,
            .eps = c.rms_eps,
        }, 8);
        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        try flushTimed(self, &cb, &enc, &ps.res2);

        if (self.taps_buf) |tbuf| {
            if (tap_cursor < self.ergo_tap_count and li == self.ergo_tap_layers[tap_cursor]) {
                const cnt: u32 = rows * H;
                enc.setPipeline(ep.f32_to_bf16);
                enc.setBuffer(self.ergo_res_buf, 0, 0);
                enc.setBuffer(tbuf, tap_cursor * self.taps_layer_stride, 1);
                enc.setValue(cnt, 2);
                enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                try flushTimed(self, &cb, &enc, &ps.taps);
                tap_cursor += 1;
            }
        }
    }

    if (want_logits) {
        const logit_rows: u32 = if (all_row_logits) rows else 1;
        const h_in_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * c.hidden_size * 2;
        if (!need_full_logits and logit_rows <= 16 and self.w.lm_head == .q8 and self.p.q8_nax_16_argmax != null) {
            const lm_q8 = self.w.lm_head.q8;
            const lm_tiles: u32 = @intCast(lm_q8.tiles());
            enc.setPipeline(self.p.q8_nax_16_argmax.?);
            enc.setRef(self.normed_buf.view(h_in_off), 0);
            enc.setRef(lm_q8.ref, 1);
            enc.setBuffer(self.argmax_val_buf, 0, 2);
            enc.setBuffer(self.argmax_idx_buf, 0, 3);
            enc.setValue(owner_mod.Q8Params{
                .M = @intCast(logit_rows),
                .K = @intCast(lm_q8.k),
                .N = @intCast(lm_q8.n),
                .G = @intCast(lm_q8.groups()),
                .first_row = 0,
                .add_res = 0,
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = 1, .height = lm_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = lm_tiles, .rows = logit_rows };
            enc.setPipeline(self.p.argmax_stage2);
            enc.setBuffer(self.argmax_val_buf, 0, 0);
            enc.setBuffer(self.argmax_idx_buf, 0, 1);
            enc.setBuffer(self.out_tok_buf, 0, 2);
            enc.setBuffer(self.out_val_buf, 0, 3);
            enc.setValue(ap, 4);
            enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            try flushTimed(self, &cb, &enc, &ps.lm_head);
        } else {
            dispatchErgoLinear(self, &enc, self.normed_buf.view(h_in_off), self.w.lm_head, self.logits_buf.view(0), logit_rows);
            enc.barrier();

            const chunks: u32 = @intCast((c.vocab_size + 1023) / 1024);
            const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = chunks, .rows = logit_rows };
            enc.setPipeline(self.p.argmax_stage1);
            enc.setBuffer(self.logits_buf, 0, 0);
            enc.setBuffer(self.argmax_val_buf, 0, 1);
            enc.setBuffer(self.argmax_idx_buf, 0, 2);
            enc.setValue(ap, 3);
            enc.dispatchGroups(.{ .width = chunks, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p.argmax_stage2);
            enc.setBuffer(self.argmax_val_buf, 0, 0);
            enc.setBuffer(self.argmax_idx_buf, 0, 1);
            enc.setBuffer(self.out_tok_buf, 0, 2);
            enc.setBuffer(self.out_val_buf, 0, 3);
            enc.setValue(ap, 4);
            enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            try flushTimed(self, &cb, &enc, &ps.lm_head);
        }
    }

    enc.end();
    cb.commit();
    try self.ctx.waitIdle();
    if (self.w.ergo_dynamoe_store) |dm| dm.stepAndCommit(rows > 1);

    const sum_ms = ps.embed + ps.wqkv + ps.qk_rope + ps.attn + ps.wo + ps.res1 + ps.dense_ffn +
        ps.router + ps.moe_bucket + ps.moe_up + ps.moe_down + ps.moe_combine +
        ps.shared_up + ps.shared_down + ps.res2 + ps.taps + ps.lm_head;
    const r_pct = if (ps.routed_tot > 0) 100.0 * @as(f64, @floatFromInt(ps.routed_nz)) / @as(f64, @floatFromInt(ps.routed_tot)) else 0.0;
    const s_pct = if (ps.shared_tot > 0) 100.0 * @as(f64, @floatFromInt(ps.shared_nz)) / @as(f64, @floatFromInt(ps.shared_tot)) else 0.0;

    std.debug.print(
        "[ERGO_PROFILE] rows={d} sum={d:.2}ms | wqkv={d:.2} qk_rope={d:.2} attn={d:.2} wo={d:.2} res1={d:.2} L0={d:.2} | router={d:.2} bkt={d:.2} moe_up={d:.2} moe_dn={d:.2} comb={d:.2} | sh_up={d:.2} sh_dn={d:.2} res2={d:.2} lm={d:.2} | routed_nz={d:.2}% (min={d:.2}% max={d:.2}%) shared_nz={d:.2}%\n",
        .{
            rows,       sum_ms,        ps.wqkv,                 ps.qk_rope,              ps.attn,        ps.wo,        ps.res1,        ps.dense_ffn,
            ps.router,  ps.moe_bucket, ps.moe_up,               ps.moe_down,             ps.moe_combine, ps.shared_up, ps.shared_down, ps.res2,
            ps.lm_head, r_pct,         ps.routed_layer_min_pct, ps.routed_layer_max_pct, s_pct,
        },
    );

    const wall_ms = nowMs() - t_start;
    self.last_timing = .{ .wall_ms = wall_ms, .encode_ms = 0 };
}
