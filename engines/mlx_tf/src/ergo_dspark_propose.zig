//! Context tap projection and block-8 proposal for Ergo-dspark.
const owner_mod = @import("ergo_dspark.zig");
const std = owner_mod.std;
const mtl = owner_mod.mtl;
const BufferRef = owner_mod.BufferRef;
const Pipeline = owner_mod.Pipeline;
const DsLinear = owner_mod.DsLinear;
const DsRowSumsParams = owner_mod.DsRowSumsParams;
const DsNormParams = owner_mod.DsNormParams;
const DsPrepParams = owner_mod.DsPrepParams;
const DsAttnParams = owner_mod.DsAttnParams;
const DsSwigluParams = owner_mod.DsSwigluParams;
const DsMarkovParams = owner_mod.DsMarkovParams;
const DsConfParams = owner_mod.DsConfParams;
const DraftProposal = owner_mod.DraftProposal;
const ErgoDspark = owner_mod.ErgoDspark;
const draft_mod = @import("drafter.zig");
const ArgmaxParams = @import("model_params.zig").ArgmaxParams;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn tf_ane_dspark_wait(handle: ?*anyopaque) void;

fn dsparkExtThreshold() f32 {
    if (getenv("MLX_TF_DSPARK_EXT_CONF")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseFloat(f32, s)) |v| return v else |_| {}
    }
    return 0.75;
}

fn dsparkExtSurv() f32 {
    if (getenv("MLX_TF_DSPARK_EXT_SURV")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseFloat(f32, s)) |v| return v else |_| {}
    }
    return 0.35;
}

fn dsparkDepthCtrlEnabled() bool {
    if (getenv("MLX_TF_DSPARK_DEPTH_CTRL")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
        return true;
    }
    return true;
}

fn dsparkBayesAlpha() ?f32 {
    if (getenv("MLX_TF_DSPARK_BAYES")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return null;
    }
    if (getenv("MLX_TF_DSPARK_BAYES_ALPHA")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseFloat(f32, s)) |v| return if (v > 0.0) v else null else |_| {}
    }
    return 0.18;
}

const PendingCtxChunk = struct {
    slot: u32,
    first_pos: u32,
    n_rows: u32,
    from_ane: bool = false,
};

fn runDraftForward(
    self: *ErgoDspark,
    n_rows: u32,
    tail_offset: u32,
    gamma: u32,
    anchor_tok: u32,
    run_conf: bool,
    pending_ctx: ?PendingCtxChunk,
) !void {
    const H: u32 = self.c.hidden_size;
    const I: u32 = self.c.intermediate_size;
    const V: u32 = self.c.vocab_size;

    var cb = self.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    // 0. Optional fused context-backlog flush in the SAME command buffer!
    //    Runs concurrently with Step 1 (target.dispatchEmbed writes h_buf, ctx writes ctx_kv_buf).
    if (pending_ctx) |pc| {
        if (pc.from_ane) {
            Methods.encodeAneStore(self, &enc, pc.first_pos, pc.n_rows);
            self.ane_pending_rows = 0;
        } else {
            Methods.encodeContextChunk(self, &enc, pc.slot, pc.first_pos, pc.n_rows);
        }
        self.ctx_end += pc.n_rows;
        const win: u64 = self.ring_size;
        if (self.ctx_end > self.ctx_begin + win) {
            self.ctx_begin = self.ctx_end - win;
        }
    }
    const base_pos: u32 = @intCast(self.ctx_end);

    // 1. Shared target embeddings for tokens_buf[0..n_rows]
    self.target.dispatchEmbed(&enc, self.tokens_buf.view(0), self.h_buf.view(0), n_rows);
    enc.barrier();

    const kv_layer_bytes: usize = @as(usize, self.ring_size) * self.kv_width * 2;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.c.head_dim)));
    const sums_str: u32 = if (self.prec == .qk4) ErgoDspark.sums_stride else 0;
    const use_gqa8: bool = (self.c.head_dim == 128 and self.c.num_kv_heads > 0 and self.c.num_heads == self.c.num_kv_heads * 8);

    // 2. Qwen3-style sliding-window draft layers (causal across n_rows <= 16)
    //    Fuses prior layer's MLP residual add into next layer's input_norm (eliminates all p_add_bf16 launches!).
    for (0..self.c.num_layers) |li| {
        const dl = self.layers[li];

        enc.setPipeline(self.p_rmsnorm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setBuffer(self.delta_buf, 0, 1);
        enc.setRef(dl.input_norm, 2);
        enc.setBuffer(self.normed_buf, 0, 3);
        enc.setBuffer(self.sums_buf, 0, 4);
        enc.setValue(DsNormParams{
            .rows = n_rows,
            .hidden = H,
            .sums_stride = sums_str,
            .add_res = if (li == 0) 0 else 1,
            .eps = self.c.rms_norm_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        self.dispatchLinear(&enc, self.normed_buf.view(0), dl.qkv, self.sums_buf.view(0), self.proj_big_buf.view(0), n_rows);
        enc.barrier();

        enc.setPipeline(self.p_qk_rope_store);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setRef(dl.q_norm, 1);
        enc.setRef(dl.k_norm, 2);
        enc.setBuffer(self.inv_freq_buf, 0, 3);
        enc.setBuffer(self.q_block_buf, 0, 4);
        enc.setBuffer(self.k_block_buf, 0, 5);
        enc.setBuffer(self.v_block_buf, 0, 6);
        enc.setValue(DsPrepParams{
            .rows = n_rows,
            .num_heads = self.c.num_heads,
            .num_kv_heads = self.c.num_kv_heads,
            .qkv_stride = self.q_width + 2 * self.kv_width,
            .is_ctx = 0,
            .base_pos = base_pos,
            .ring_size = self.ring_size,
            .eps = self.c.rms_norm_eps,
        }, 7);
        enc.dispatchGroups(.{ .width = self.c.num_heads + self.c.num_kv_heads, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        const k_ctx = self.ctx_kv_buf.view((2 * li) * kv_layer_bytes);
        const v_ctx = self.ctx_kv_buf.view((2 * li + 1) * kv_layer_bytes);
        const attn_p = DsAttnParams{
            .block_rows = n_rows,
            .num_heads = self.c.num_heads,
            .num_kv_heads = self.c.num_kv_heads,
            .ctx_begin = @intCast(self.ctx_begin),
            .ctx_end = @intCast(self.ctx_end),
            .ring_size = self.ring_size,
            .sums_stride = sums_str,
            .scale = attn_scale,
        };
        if (use_gqa8) {
            enc.setPipeline(self.p_sw_attn_gqa8);
            enc.setBuffer(self.q_block_buf, 0, 0);
            enc.setRef(k_ctx, 1);
            enc.setRef(v_ctx, 2);
            enc.setBuffer(self.k_block_buf, 0, 3);
            enc.setBuffer(self.v_block_buf, 0, 4);
            enc.setBuffer(self.act_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(attn_p, 7);
            enc.dispatchGroups(.{ .width = self.c.num_kv_heads, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(self.p_sw_attn);
            enc.setBuffer(self.q_block_buf, 0, 0);
            enc.setRef(k_ctx, 1);
            enc.setRef(v_ctx, 2);
            enc.setBuffer(self.k_block_buf, 0, 3);
            enc.setBuffer(self.v_block_buf, 0, 4);
            enc.setBuffer(self.act_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(attn_p, 7);
            enc.dispatchGroups(.{ .width = self.c.num_heads, .height = n_rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        enc.barrier();

        self.dispatchLinear(&enc, self.act_buf.view(0), dl.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), n_rows);
        enc.barrier();

        enc.setPipeline(self.p_rmsnorm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setBuffer(self.delta_buf, 0, 1);
        enc.setRef(dl.post_norm, 2);
        enc.setBuffer(self.normed_buf, 0, 3);
        enc.setBuffer(self.sums_buf, 0, 4);
        enc.setValue(DsNormParams{ .rows = n_rows, .hidden = H, .sums_stride = sums_str, .add_res = 1, .eps = self.c.rms_norm_eps }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        self.dispatchLinear(&enc, self.normed_buf.view(0), dl.gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), n_rows);
        enc.barrier();

        enc.setPipeline(self.p_swiglu_sums);
        enc.setBuffer(self.proj_big_buf, 0, 0);
        enc.setBuffer(self.act_buf, 0, 1);
        enc.setBuffer(self.sums_buf, 0, 2);
        enc.setValue(DsSwigluParams{ .rows = n_rows, .inter = I, .sums_stride = sums_str }, 3);
        enc.dispatchGroups(.{ .width = I / 64, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        self.dispatchLinear(&enc, self.act_buf.view(0), dl.down, self.sums_buf.view(0), self.delta_buf.view(0), n_rows);
        enc.barrier();
    }

    // 3. Final RMSNorm (fusing final layer's MLP residual add!) & shared target lm_head on rows [tail_offset .. tail_offset + gamma)
    const tail_bytes: usize = @as(usize, tail_offset) * H * 2;
    const masked_h = self.h_buf.view(tail_bytes);
    const masked_d = self.delta_buf.view(tail_bytes);
    enc.setPipeline(self.p_rmsnorm_sums);
    enc.setRef(masked_h, 0);
    enc.setRef(masked_d, 1);
    enc.setRef(self.final_norm, 2);
    enc.setBuffer(self.normed_buf, 0, 3);
    enc.setBuffer(self.sums_buf, 0, 4);
    enc.setValue(DsNormParams{ .rows = gamma, .hidden = H, .sums_stride = 0, .add_res = 1, .eps = self.c.rms_norm_eps }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    self.target.dispatchQkPub(&enc, self.normed_buf.view(0), self.target.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), gamma, 1);
    enc.barrier();

    // Seed out_tok_buf[0] = anchor_tok; draft picks land in out_tok_buf[1..gamma+1]
    const out_toks_init = self.out_tok_buf.slice(u32, gamma + 1);
    out_toks_init[0] = anchor_tok;

    const chunks: u32 = (V + 1023) / 1024;
    if (self.markov_w1 != null and self.markov_w2 != null and self.markov_w2_norm != null) {
        // Compute base argmax v0 for all gamma steps ONCE (~15 us) to seed exact Cauchy-Schwarz pruning bound!
        const ap = ArgmaxParams{ .vocab = V, .chunks = chunks, .rows = gamma };
        enc.setPipeline(self.target.p.argmax_stage1);
        enc.setBuffer(self.logits_buf, 0, 0);
        enc.setBuffer(self.argmax_val_buf, 0, 1);
        enc.setBuffer(self.argmax_idx_buf, 0, 2);
        enc.setValue(ap, 3);
        enc.dispatchGroups(.{ .width = chunks, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(self.target.p.argmax_stage2);
        enc.setBuffer(self.argmax_val_buf, 0, 0);
        enc.setBuffer(self.argmax_idx_buf, 0, 1);
        enc.setBuffer(self.base_top_buf, 0, 2);
        enc.setBuffer(self.out_val_buf, 0, 3);
        enc.setValue(ap, 4);
        enc.dispatchGroups(.{ .width = 1, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        for (0..gamma) |step| {
            const mp = DsMarkovParams{
                .vocab = V,
                .rank = self.c.markov_rank,
                .chunks = chunks,
                .step_idx = @intCast(step),
            };
            enc.setPipeline(self.p_markov_stage1);
            enc.setBuffer(self.logits_buf, 0, 0);
            enc.setRef(self.markov_w1.?, 1);
            enc.setRef(self.markov_w2.?, 2);
            enc.setBuffer(self.out_tok_buf, 0, 3);
            enc.setBuffer(self.argmax_val_buf, 0, 4);
            enc.setBuffer(self.argmax_idx_buf, 0, 5);
            enc.setRef(self.markov_w2_norm.?, 6);
            enc.setBuffer(self.base_top_buf, 0, 7);
            enc.setValue(mp, 8);
            enc.dispatchGroups(.{ .width = chunks, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p_markov_stage2);
            enc.setBuffer(self.argmax_val_buf, 0, 0);
            enc.setBuffer(self.argmax_idx_buf, 0, 1);
            enc.setBuffer(self.out_tok_buf, 0, 2);
            enc.setValue(mp, 3);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }
    } else {
        const ap = ArgmaxParams{ .vocab = V, .chunks = chunks, .rows = gamma };
        enc.setPipeline(self.target.p.argmax_stage1);
        enc.setBuffer(self.logits_buf, 0, 0);
        enc.setBuffer(self.argmax_val_buf, 0, 1);
        enc.setBuffer(self.argmax_idx_buf, 0, 2);
        enc.setValue(ap, 3);
        enc.dispatchGroups(.{ .width = chunks, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(self.target.p.argmax_stage2);
        enc.setBuffer(self.argmax_val_buf, 0, 0);
        enc.setBuffer(self.argmax_idx_buf, 0, 1);
        enc.setRef(self.out_tok_buf.view(4), 2);
        enc.setBuffer(self.out_val_buf, 0, 3);
        enc.setValue(ap, 4);
        enc.dispatchGroups(.{ .width = 1, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }

    if (run_conf) {
        const cw = self.conf_weight.?;
        const use_m: u32 = if (self.c.confidence_head_with_markov and self.markov_w1 != null) 1 else 0;
        enc.setPipeline(self.p_confidence);
        enc.setBuffer(self.normed_buf, 0, 0);
        enc.setRef(cw, 1);
        enc.setRef(self.markov_w1 orelse cw, 2);
        enc.setBuffer(self.out_tok_buf, 0, 3);
        enc.setBuffer(self.conf_out_buf, 0, 4);
        enc.setValue(DsConfParams{
            .rows = gamma,
            .hidden = H,
            .markov_rank = self.c.markov_rank,
            .has_markov = use_m,
            .bias = self.conf_bias,
        }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    enc.end();
    cb.commit();
    try self.ctx.waitIdle();
}

pub const Methods = struct {
    pub fn absorbRows(self: *ErgoDspark, rows: []const u32) void {
        const row_bytes: usize = @as(usize, self.c.hidden_size) * 2;
        const tap_stride: usize = @as(usize, self.tap_width) * 2;
        const dst_ring = self.ring_buf.ptr;
        for (rows) |r| {
            const slot: usize = @intCast(self.committed_end % self.ring_cap);
            const dst = dst_ring + slot * tap_stride;
            for (0..self.c.num_target_taps) |tp| {
                const src_slice = self.target.tapRowBf16(tp, r) orelse return error.TargetTapsDisabled;
                if (src_slice.len < self.c.hidden_size) return error.TargetTapsDisabled;
                const src_bytes: [*]const u8 = @ptrCast(src_slice.ptr);
                @memcpy(dst[tp * row_bytes ..][0..row_bytes], src_bytes[0..row_bytes]);
            }
            self.committed_end += 1;
        }
    }

    pub fn absorbContiguous(self: *ErgoDspark, count: usize) void {
        if (count > 0 and self.ane_handle != null and self.ane_kv_out_buf != null and
            self.target.ane_dspark_pending and count <= self.target.ane_dspark_last_rows and
            self.ane_pending_rows == 0 and self.committed_end == self.ctx_end)
        {
            self.ane_pending_rows = @intCast(count);
            self.ane_pending_first_pos = self.committed_end;
            self.committed_end += count;
            self.target.ane_dspark_pending = false;
            return;
        }
        var rows: [128]u32 = undefined;
        var off: usize = 0;
        while (off < count) {
            const n = @min(count - off, rows.len);
            for (0..n) |i| rows[i] = @intCast(off + i);
            self.absorbRows(rows[0..n]);
            off += n;
        }
    }

    fn encodeAneStore(self: *ErgoDspark, enc: *mtl.Encoder, first_pos: u32, n_rows: u32) void {
        const kv_layer_bytes: usize = @as(usize, self.ring_size) * self.kv_width * 2;
        const ane_layer_bytes: usize = self.ane_kv_layer_stride_elems * 2;
        const ane_buf = self.ane_kv_out_buf.?;
        for (0..self.c.num_layers) |li| {
            const k_ref = self.ctx_kv_buf.view((2 * li) * kv_layer_bytes);
            const v_ref = self.ctx_kv_buf.view((2 * li + 1) * kv_layer_bytes);
            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(ane_buf, li * ane_layer_bytes, 0);
            enc.setRef(self.layers[li].q_norm, 1);
            enc.setRef(self.layers[li].k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setRef(k_ref, 5);
            enc.setRef(v_ref, 6);
            enc.setValue(DsPrepParams{
                .rows = n_rows,
                .num_heads = self.c.num_heads,
                .num_kv_heads = self.c.num_kv_heads,
                .qkv_stride = 2 * self.kv_width,
                .is_ctx = 1,
                .base_pos = first_pos,
                .ring_size = self.ring_size,
                .eps = self.c.rms_norm_eps,
            }, 7);
            enc.dispatchGroups(.{ .width = self.c.num_kv_heads, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        }
    }

    pub fn dispatchLinear(self: *const ErgoDspark, enc: *mtl.Encoder, x: BufferRef, w: DsLinear, sums: BufferRef, y: BufferRef, rows: u32) void {
        switch (w) {
            .bf16 => |bm| {
                self.target.dispatchBf16(enc, x, bm, y, bm.k, bm.n, rows, false);
            },
            .q8 => |qm| {
                self.target.dispatchQk8(enc, x, qm, y, rows, false);
            },
            .q6 => |qm| {
                self.target.dispatchQk6(enc, x, qm, y, rows, false);
            },
            .qk4 => |qm| {
                const total_tiles = qm.tiles();
                if (self.target.p.has_tensor_ops) {
                    const pso: Pipeline = if (rows <= 16)
                        self.target.p.qk_16.?
                    else if (rows <= 32)
                        self.target.p.qk_32.?
                    else if (rows <= 48)
                        self.target.p.qk_48.?
                    else
                        self.target.p.qk_32.?;
                    const m_tiles: u32 = if (rows <= 48) 1 else (rows + 31) / 32;
                    enc.setPipeline(pso);
                    enc.setRef(x, 0);
                    enc.setRef(qm.ref, 1);
                    enc.setRef(sums, 2);
                    enc.setRef(y, 3);
                    enc.setValue(draft_mod.QkParams{
                        .M = @intCast(rows),
                        .K = @intCast(qm.k),
                        .N = @intCast(qm.n),
                        .G = @intCast(qm.groups()),
                        .first_row = 0,
                        .sums_stride = @intCast(ErgoDspark.sums_stride),
                        .tile_first = 0,
                    }, 4);
                    enc.dispatchGroups(.{ .width = m_tiles, .height = total_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    return;
                }
                var first_row: u32 = 0;
                while (first_row < rows) {
                    const step_rows: u32 = @min(rows - first_row, 16);
                    const pso: Pipeline = if (step_rows <= 8) self.target.p.qmm_simd_8 else self.target.p.qmm_simd_16;
                    enc.setPipeline(pso);
                    enc.setRef(x, 0);
                    enc.setRef(qm.ref, 1);
                    enc.setRef(sums, 2);
                    enc.setRef(y, 3);
                    enc.setValue(draft_mod.QkParams{
                        .M = @intCast(step_rows),
                        .K = @intCast(qm.k),
                        .N = @intCast(qm.n),
                        .G = @intCast(qm.groups()),
                        .first_row = @intCast(first_row),
                        .sums_stride = @intCast(ErgoDspark.sums_stride),
                        .tile_first = 0,
                    }, 4);
                    enc.dispatchGroups(.{ .width = total_tiles, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    first_row += step_rows;
                }
            },
        }
    }

    fn encodeContextChunk(self: *ErgoDspark, enc: *mtl.Encoder, slot_start: u32, first_pos: u32, n_rows: u32) void {
        const H = self.c.hidden_size;
        const tap_stride: usize = @as(usize, self.tap_width) * 2;
        const ring_ref = self.ring_buf.view(@as(usize, slot_start) * tap_stride);

        if (self.prec == .qk4) {
            enc.setPipeline(self.p_row_sums);
            enc.setRef(ring_ref, 0);
            enc.setBuffer(self.ctx_sums_buf, 0, 1);
            enc.setValue(DsRowSumsParams{ .rows = n_rows, .width = self.tap_width, .sums_stride = ErgoDspark.sums_stride }, 2);
            enc.dispatchGroups(.{ .width = self.tap_width / 64, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
        self.dispatchLinear(enc, ring_ref, self.fc, self.ctx_sums_buf.view(0), self.ctx_h_buf.view(0), n_rows);
        enc.barrier();

        enc.setPipeline(self.p_rmsnorm_sums);
        enc.setBuffer(self.ctx_h_buf, 0, 0);
        enc.setBuffer(self.ctx_h_buf, 0, 1);
        enc.setRef(self.hidden_norm, 2);
        enc.setBuffer(self.ctx_normed_buf, 0, 3);
        enc.setBuffer(self.ctx_sums_buf, 0, 4);
        enc.setValue(DsNormParams{
            .rows = n_rows,
            .hidden = H,
            .sums_stride = if (self.prec == .qk4) ErgoDspark.sums_stride else 0,
            .add_res = 0,
            .eps = self.c.rms_norm_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const kv_layer_bytes: usize = @as(usize, self.ring_size) * self.kv_width * 2;
        for (0..self.c.num_layers) |li| {
            self.dispatchLinear(enc, self.ctx_normed_buf.view(0), self.layers[li].kv_ctx, self.ctx_sums_buf.view(0), self.proj_big_buf.view(0), n_rows);
            enc.barrier();

            const k_ref = self.ctx_kv_buf.view((2 * li) * kv_layer_bytes);
            const v_ref = self.ctx_kv_buf.view((2 * li + 1) * kv_layer_bytes);
            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(self.layers[li].q_norm, 1);
            enc.setRef(self.layers[li].k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setRef(k_ref, 5);
            enc.setRef(v_ref, 6);
            enc.setValue(DsPrepParams{
                .rows = n_rows,
                .num_heads = self.c.num_heads,
                .num_kv_heads = self.c.num_kv_heads,
                .qkv_stride = 2 * self.kv_width,
                .is_ctx = 1,
                .base_pos = first_pos,
                .ring_size = self.ring_size,
                .eps = self.c.rms_norm_eps,
            }, 7);
            enc.dispatchGroups(.{ .width = self.c.num_kv_heads, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
    }

    pub fn flushBacklog(self: *ErgoDspark) !void {
        if (self.ane_pending_rows > 0) {
            if (self.ane_handle) |ah| tf_ane_dspark_wait(ah);
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            encodeAneStore(self, &enc, @intCast(self.ane_pending_first_pos), self.ane_pending_rows);
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();
            self.ctx_end = self.ane_pending_first_pos + self.ane_pending_rows;
            const win_a: u64 = self.ring_size;
            if (self.ctx_end > self.ctx_begin + win_a) {
                self.ctx_begin = self.ctx_end - win_a;
            }
            self.ane_pending_rows = 0;
        }
        if (self.committed_end <= self.ctx_end) return;
        const win: u64 = self.ring_size;
        if (self.committed_end > self.ctx_end + win) {
            self.ctx_end = self.committed_end - win;
            self.ctx_begin = self.ctx_end;
        }
        while (self.ctx_end < self.committed_end) {
            const slot: u32 = @intCast(self.ctx_end % self.ring_cap);
            const rem: u32 = @intCast(self.committed_end - self.ctx_end);
            const til_wrap: u32 = self.ring_cap - slot;
            const n: u32 = @min(@min(rem, til_wrap), ErgoDspark.max_ctx_batch);

            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            encodeContextChunk(self, &enc, slot, @intCast(self.ctx_end), n);
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();

            self.ctx_end += n;
            if (self.ctx_end > self.ctx_begin + win) {
                self.ctx_begin = self.ctx_end - win;
            }
        }
    }

    pub fn proposeBlock(self: *ErgoDspark, pending_token: u32, conf_threshold: ?f32) !DraftProposal {
        // Prepare fused single-CB backlog flush when backlog fits in 1 contiguous ring chunk!
        var pending_ctx: ?PendingCtxChunk = null;
        if (self.ane_pending_rows > 0 and self.ctx_end == self.ane_pending_first_pos and self.committed_end == self.ane_pending_first_pos + self.ane_pending_rows) {
            if (self.ane_handle) |ah| tf_ane_dspark_wait(ah);
            pending_ctx = .{
                .slot = 0,
                .first_pos = @intCast(self.ane_pending_first_pos),
                .n_rows = self.ane_pending_rows,
                .from_ane = true,
            };
        } else if (self.committed_end > self.ctx_end) {
            if (self.ane_pending_rows > 0) try self.flushBacklog();
            const win: u64 = self.ring_size;
            if (self.committed_end > self.ctx_end + win) {
                self.ctx_end = self.committed_end - win;
                self.ctx_begin = self.ctx_end;
            }
            const slot: u32 = @intCast(self.ctx_end % self.ring_cap);
            const rem: u32 = @intCast(self.committed_end - self.ctx_end);
            const til_wrap: u32 = self.ring_cap - slot;
            if (rem <= til_wrap and rem <= ErgoDspark.max_ctx_batch) {
                pending_ctx = .{ .slot = slot, .first_pos = @intCast(self.ctx_end), .n_rows = rem, .from_ane = false };
            } else {
                try self.flushBacklog();
            }
        }

        const B: u32 = self.c.block_size;
        const toks = self.tokens_buf.slice(u32, B);
        toks[0] = pending_token;
        for (1..B) |r| toks[r] = self.c.mask_token_id;

        const ext_tau = dsparkExtThreshold();
        const bayes_alpha = dsparkBayesAlpha();
        const use_depth_ctrl = (conf_threshold == null and dsparkDepthCtrlEnabled() and self.conf_weight != null);
        const want_ext = (B == 8 and ext_tau > 0.0 and self.conf_weight != null);
        const want_bayes = (conf_threshold == null and !use_depth_ctrl and bayes_alpha != null and self.conf_weight != null);
        const run_conf = (self.conf_weight != null) and (conf_threshold != null or want_ext or want_bayes or use_depth_ctrl);
        self.last_used_ext = false;
        try runDraftForward(self, B, 0, B, pending_token, run_conf, pending_ctx);

        const picks = self.out_tok_buf.slice(u32, B + 1);
        var prop = DraftProposal{ .len = B + 1 };
        for (0..B + 1) |r| prop.tokens[r] = picks[r];

        var keep: usize = B + 1;
        var surv_end: f32 = 1.0;
        var exp_end: f32 = 1.0;
        var best_rate_dc: f64 = -1.0;
        var surv_dc: f64 = 1.0;
        var exp_dc: f64 = 1.0;
        if (run_conf) {
            const scores = self.conf_out_buf.slice(f32, B);
            for (0..B) |i| self.depth_ctrl.last_confs[i] = scores[i];
        }
        if (conf_threshold) |tau| {
            if (self.conf_weight != null) {
                const scores = self.conf_out_buf.slice(f32, B);
                keep = 1;
                while (keep < B + 1 and scores[keep - 1] >= tau) : (keep += 1) {}
                prop.len = keep;
            }
        } else if (use_depth_ctrl) {
            // Shared-cost verify depth controller (`omlx #6059`): maximize E[accepted] / (T_propose + T_verify[k+1])
            // using cross-request EMA cycle times and empirically calibrated confidence scores!
            const scores = self.conf_out_buf.slice(f32, B);
            const t_prop = self.depth_ctrl.propose_ms;
            var best_k: usize = 1;
            var best_r: f64 = -1.0;
            var surv: f64 = 1.0;
            var exp_t: f64 = 1.0;
            for (1..B + 1) |k| {
                const p_i = self.depth_ctrl.calibratedProb(k - 1, scores[k - 1]);
                surv *= p_i;
                exp_t += surv;
                const t_cyc = t_prop + self.depth_ctrl.estVerifyMs(k + 1);
                const r = exp_t / t_cyc;
                if (r > best_r) {
                    best_r = r;
                    best_k = k;
                }
            }
            surv_dc = surv;
            exp_dc = exp_t;
            best_rate_dc = best_r;
            surv_end = @floatCast(surv);
            exp_end = @floatCast(exp_t);
            keep = 1 + best_k;
            prop.len = keep;
        } else if (want_bayes) {
            // Bayes-optimal expected-throughput pruning: argmax_{k in 1..B} (1 + sum_{j=1..k} prod_{i<j} c_i) / (1 + alpha*k)
            const scores = self.conf_out_buf.slice(f32, B);
            const alpha = bayes_alpha.?;
            var best_k: usize = 1;
            var best_rate: f32 = -1.0;
            var surv: f32 = 1.0;
            var exp_toks: f32 = 1.0;
            for (1..B + 1) |k| {
                const c_i = std.math.clamp(scores[k - 1], 0.0, 1.0);
                surv *= c_i;
                exp_toks += surv;
                const rate = exp_toks / (1.0 + alpha * @as(f32, @floatFromInt(k)));
                if (rate > best_rate) {
                    best_rate = rate;
                    best_k = k;
                }
            }
            surv_end = surv;
            exp_end = exp_toks;
            keep = 1 + best_k;
            prop.len = keep;
        }

        // Adaptive 2-block causal extension: when all 8 drafts pass and cumulative survival is high,
        // run a 15-row causal pass ([pending, d1..d8, mask*6]) to propose up to 7 more tokens
        // (total verify_len <= 16, still fitting in 1 single 16-row NAX tile!).
        if (want_ext and keep == B + 1) {
            const scores = self.conf_out_buf.slice(f32, B);
            var do_ext = false;
            if (use_depth_ctrl) {
                // Only pay for a 2nd draft forward if an optimistic extension could beat best_rate_dc
                const t_ext_opt = 2.0 * self.depth_ctrl.propose_ms + self.depth_ctrl.estVerifyMs(B + 4);
                const exp_ext_opt = exp_dc + surv_dc * 2.5;
                do_ext = (surv_dc >= @as(f64, dsparkExtSurv()) and (exp_ext_opt / t_ext_opt) > best_rate_dc);
            } else if (want_bayes) {
                // Trigger when cumulative survival prod(c_0..7) >= ext_surv
                do_ext = (surv_end >= dsparkExtSurv());
            } else {
                var min_s: f32 = 1.0;
                for (0..B) |i| {
                    if (scores[i] < min_s) min_s = scores[i];
                }
                do_ext = (min_s >= ext_tau);
            }
            if (do_ext) {
                const ext_rows: u32 = 15;
                const ext_gamma: u32 = 7;
                const toks2 = self.tokens_buf.slice(u32, ext_rows);
                for (0..9) |r| toks2[r] = prop.tokens[r];
                for (9..ext_rows) |r| toks2[r] = self.c.mask_token_id;

                self.last_used_ext = true;
                try runDraftForward(self, ext_rows, 8, ext_gamma, prop.tokens[8], true, null);

                const picks2 = self.out_tok_buf.slice(u32, ext_gamma + 1);
                const scores2 = self.conf_out_buf.slice(f32, ext_gamma);
                for (0..ext_gamma) |j| self.depth_ctrl.last_confs[B + j] = scores2[j];
                if (use_depth_ctrl) {
                    const t_prop2 = 2.0 * self.depth_ctrl.propose_ms;
                    var best_ext: usize = 0;
                    var best_r: f64 = exp_dc / (t_prop2 + self.depth_ctrl.estVerifyMs(B + 1));
                    var surv = surv_dc;
                    var exp_t = exp_dc;
                    for (0..ext_gamma) |j| {
                        const p_i = self.depth_ctrl.calibratedProb(B + j, scores2[j]);
                        surv *= p_i;
                        exp_t += surv;
                        const k_tot = B + 1 + j;
                        const r = exp_t / (t_prop2 + self.depth_ctrl.estVerifyMs(k_tot + 1));
                        if (r > best_r) {
                            best_r = r;
                            best_ext = j + 1;
                        }
                    }
                    for (0..best_ext) |j| prop.tokens[9 + j] = picks2[1 + j];
                    prop.len = 9 + best_ext;
                } else if (want_bayes) {
                    const alpha = bayes_alpha.?;
                    var best_ext: usize = 0;
                    var best_rate: f32 = exp_end / (1.0 + alpha * @as(f32, @floatFromInt(B)));
                    var surv = surv_end;
                    var exp_toks = exp_end;
                    for (0..ext_gamma) |j| {
                        const c_i = std.math.clamp(scores2[j], 0.0, 1.0);
                        surv *= c_i;
                        exp_toks += surv;
                        const k_tot = B + 1 + j;
                        const rate = exp_toks / (1.0 + alpha * @as(f32, @floatFromInt(k_tot)));
                        if (rate > best_rate) {
                            best_rate = rate;
                            best_ext = j + 1;
                        }
                    }
                    for (0..best_ext) |j| prop.tokens[9 + j] = picks2[1 + j];
                    prop.len = 9 + best_ext;
                } else {
                    const step_tau = @max(conf_threshold orelse 0.4, 0.55);
                    var ext_keep: usize = 0;
                    while (ext_keep < ext_gamma and scores2[ext_keep] >= step_tau) : (ext_keep += 1) {
                        prop.tokens[9 + ext_keep] = picks2[1 + ext_keep];
                    }
                    prop.len = 9 + ext_keep;
                }
            }
        }
        self.depth_ctrl.last_k = prop.len -| 1;
        return prop;
    }
};
