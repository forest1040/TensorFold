//! Weight loader & Metal buffer setup for Amazon-FMR/Ergo-dspark.
const owner_mod = @import("ergo_dspark.zig");
const std = owner_mod.std;
const shaders = owner_mod.shaders;
const mtl = owner_mod.mtl;
const st = owner_mod.st;
const w_mod = owner_mod.w_mod;
const Model = owner_mod.Model;
const QkMatrix = owner_mod.QkMatrix;
const Qk6Matrix = owner_mod.Qk6Matrix;
const Qk8Matrix = owner_mod.Qk8Matrix;
const Bf16Matrix = owner_mod.Bf16Matrix;
const Buffer = owner_mod.Buffer;
const BufferRef = owner_mod.BufferRef;
const DsparkPrec = owner_mod.DsparkPrec;
const DsLinear = owner_mod.DsLinear;
const DsparkLayer = owner_mod.DsparkLayer;
const ErgoDspark = owner_mod.ErgoDspark;
const ErgoDsparkConfig = owner_mod.ErgoDsparkConfig;
const ErgoDsparkOptions = owner_mod.ErgoDsparkOptions;
const align64 = owner_mod.align64;
const draft_mod = @import("drafter.zig");

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn tf_ane_dspark_init_ex(
    hidden: c_int,
    kv_dim: c_int,
    num_layers: c_int,
    n_taps: c_int,
    enable_prefill: c_int,
    fc_bf16: [*]const u16,
    hidden_norm_bf16: [*]const u16,
    k_bf16: [*]const [*]const u16,
    v_bf16: [*]const [*]const u16,
    out_ane_cores: *c_int,
    out_ane_ops: *c_int,
    out_compile_ms: *f64,
) ?*anyopaque;

fn dsparkAneEnabled() bool {
    const raw = getenv("MLX_TF_DSPARK_ANE") orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

fn resolveDsparkPrec(opts: ErgoDsparkOptions, has_tensor_ops: bool) DsparkPrec {
    if (opts.prec) |p| return p;
    if (opts.bf16_weights) return .bf16;
    if (getenv("MLX_TF_DSPARK_PREC")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "q8") and has_tensor_ops) return .q8;
        if (std.mem.eql(u8, s, "q6") and has_tensor_ops) return .q6;
        if (std.mem.eql(u8, s, "q4") or std.mem.eql(u8, s, "qk4")) return .qk4;
    }
    return .qk4;
}

inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const PackConcatCtx = struct {
    parts: []const draft_mod.Bf16Src,
    dst: [*]u8,
    n_total: usize,
    k: usize,
};

fn rowPtrInParts(parts: []const draft_mod.Bf16Src, k: usize, out_row: usize) [*]align(1) const u16 {
    var rem = out_row;
    for (parts) |pt| {
        if (rem < pt.n) return pt.src.ptr + rem * k;
        rem -= pt.n;
    }
    unreachable;
}

fn packConcatQ8Worker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const p: *const PackConcatCtx = @ptrCast(@alignCast(raw_ctx.?));
    const g_cnt = p.k / w_mod.q8_gs;
    const row_base = tile_idx * w_mod.q8_nt;
    const tile_dst = p.dst + tile_idx * g_cnt * w_mod.q8_block_bytes;
    for (0..g_cnt) |g| {
        const blk = tile_dst + g * w_mod.q8_block_bytes;
        const codes: [*]i8 = @ptrCast(blk);
        const scales: [*]align(1) u16 = @ptrCast(blk + w_mod.q8_codes_per_block);
        const col_base = g * w_mod.q8_gs;
        for (0..w_mod.q8_nt) |r| {
            const row_ptr = rowPtrInParts(p.parts, p.k, row_base + r) + col_base;
            var vals: [w_mod.q8_gs]f32 = undefined;
            var max_abs: f32 = 0.0;
            for (0..w_mod.q8_gs) |c| {
                const v = bf16BitsToF32(row_ptr[c]);
                vals[c] = v;
                const av = @abs(v);
                if (av > max_abs) max_abs = av;
            }
            const s_bf = w_mod.f32ToBf16(if (max_abs > 1e-12) max_abs / 127.0 else 0.0);
            scales[r] = s_bf;
            const s_f = bf16BitsToF32(s_bf);
            const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;
            const row_codes = codes + r * w_mod.q8_gs;
            for (0..w_mod.q8_gs) |c| {
                row_codes[c] = @intFromFloat(@round(std.math.clamp(vals[c] * inv_s, -127.0, 127.0)));
            }
        }
    }
}

fn packConcatQ6Worker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const p: *const PackConcatCtx = @ptrCast(@alignCast(raw_ctx.?));
    const g_cnt = p.k / w_mod.q6_gs;
    const row_base = tile_idx * w_mod.q6_nt;
    const tile_dst = p.dst + tile_idx * g_cnt * w_mod.q6_block_bytes;
    for (0..g_cnt) |g| {
        const blk = tile_dst + g * w_mod.q6_block_bytes;
        const lo_dst: [*]u8 = blk;
        const hi_dst: [*]u8 = blk + w_mod.q6_lo_bytes;
        const scales: [*]align(1) u16 = @ptrCast(blk + w_mod.q6_codes_per_block);
        const col_base = g * w_mod.q6_gs;
        for (0..w_mod.q6_nt) |r| {
            const row_ptr = rowPtrInParts(p.parts, p.k, row_base + r) + col_base;
            var vals: [w_mod.q6_gs]f32 = undefined;
            var max_abs: f32 = 0.0;
            for (0..w_mod.q6_gs) |c| {
                const v = bf16BitsToF32(row_ptr[c]);
                vals[c] = v;
                const av = @abs(v);
                if (av > max_abs) max_abs = av;
            }
            const s_bf = w_mod.f32ToBf16(if (max_abs > 1e-12) max_abs / 31.0 else 0.0);
            scales[r] = s_bf;
            const s_f = bf16BitsToF32(s_bf);
            const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;
            var uq: [w_mod.q6_gs]u8 = undefined;
            for (0..w_mod.q6_gs) |c| {
                const q_i: i32 = @intFromFloat(@round(std.math.clamp(vals[c] * inv_s, -31.0, 31.0)));
                uq[c] = @intCast(q_i + 32);
            }
            const row_lo = lo_dst + r * 32;
            const row_hi = hi_dst + r * 16;
            for (0..4) |pc| {
                const base = pc * 16;
                for (0..4) |kk| {
                    const v0 = uq[base + kk];
                    const v1 = uq[base + kk + 4];
                    const v2 = uq[base + kk + 8];
                    const v3 = uq[base + kk + 12];
                    row_lo[pc * 8 + kk] = (v0 & 0x0F) | ((v1 & 0x0F) << 4);
                    row_lo[pc * 8 + 4 + kk] = (v2 & 0x0F) | ((v3 & 0x0F) << 4);
                    row_hi[pc * 4 + kk] = ((v0 >> 4) & 0x03) | (((v1 >> 4) & 0x03) << 2) | (((v2 >> 4) & 0x03) << 4) | (((v3 >> 4) & 0x03) << 6);
                }
            }
        }
    }
}

fn getLayerTensor(ckpt: *const st.Checkpoint, buf: []u8, li: usize, suffix: []const u8) !st.Tensor {
    const name = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
    return ckpt.get(name);
}

fn copyBf16Checked(buf: Buffer, off: *usize, t: st.Tensor, expected_elems: usize) !BufferRef {
    if (t.dtype != .bf16 or t.bytes.len < expected_elems * 2) return error.InvalidShape;
    const start = off.*;
    @memcpy(buf.ptr[start .. start + expected_elems * 2], t.bytes[0 .. expected_elems * 2]);
    off.* = start + align64(expected_elems * 2);
    return buf.view(start);
}

fn packOrCopyLinear(
    d: *ErgoDspark,
    parts: []const draft_mod.Bf16Src,
    n_total: usize,
    k: usize,
    prec: DsparkPrec,
) !DsLinear {
    switch (prec) {
        .bf16 => {
            const b = try d.allocBuf(align64(n_total * k * 2));
            var row_off: usize = 0;
            for (parts) |pt| {
                const bytes = std.mem.sliceAsBytes(pt.src[0 .. pt.n * k]);
                @memcpy(b.ptr[row_off .. row_off + bytes.len], bytes);
                row_off += bytes.len;
            }
            return .{ .bf16 = .{ .ref = b.view(0), .n = @intCast(n_total), .k = @intCast(k) } };
        },
        .q8 => {
            const b = try d.allocBuf(align64(Qk8Matrix.byteSize(n_total, k)));
            var pctx = PackConcatCtx{ .parts = parts, .dst = b.ptr, .n_total = n_total, .k = k };
            w_mod.dispatch_apply_f(n_total / w_mod.q8_nt, w_mod.dispatch_get_global_queue(0, 0), &pctx, packConcatQ8Worker);
            return .{ .q8 = .{ .ref = b.view(0), .n = @intCast(n_total), .k = @intCast(k) } };
        },
        .q6 => {
            const b = try d.allocBuf(align64(Qk6Matrix.byteSize(n_total, k)));
            var pctx = PackConcatCtx{ .parts = parts, .dst = b.ptr, .n_total = n_total, .k = k };
            w_mod.dispatch_apply_f(n_total / w_mod.q6_nt, w_mod.dispatch_get_global_queue(0, 0), &pctx, packConcatQ6Worker);
            return .{ .q6 = .{ .ref = b.view(0), .n = @intCast(n_total), .k = @intCast(k) } };
        },
        .qk4 => {
            const qk_bytes = QkMatrix.byteSize(n_total, k);
            const b = try d.allocBuf(align64(qk_bytes));
            draft_mod.packBf16ConcatToQk(b.ptr, parts, n_total, k);
            return .{ .qk4 = .{ .ref = b.view(0), .n = @intCast(n_total), .k = @intCast(k) } };
        },
    }
}

fn check2dBf16(t: st.Tensor, n: usize, k: usize) ![]align(1) const u16 {
    if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != n or t.shape[1] != k or t.bytes.len < n * k * 2) {
        return error.InvalidShape;
    }
    return t.asSlice(u16);
}

pub const Methods = struct {
    pub fn init(
        a: std.mem.Allocator,
        ctx: *mtl.Context,
        target: *Model,
        drafter_dir: []const u8,
        opts: ErgoDsparkOptions,
    ) !ErgoDspark {
        const cfg = try ErgoDsparkConfig.load(a, drafter_dir);
        try cfg.validateForTarget(target.c);
        if (target.taps_buf == null) return error.TargetTapsDisabled;
        const H: usize = cfg.hidden_size;
        const I: usize = cfg.intermediate_size;
        const Q: usize = @as(usize, cfg.num_heads) * cfg.head_dim;
        const KV: usize = @as(usize, cfg.num_kv_heads) * cfg.head_dim;
        const tap_w: usize = @as(usize, cfg.num_target_taps) * H;
        // Widths are u32 fields and propose adds q + 2 * kv in u32: refuse past that range instead of trapping.
        if (std.math.cast(u32, Q + 2 * KV) == null) return error.InvalidHeadGeometry;
        if (std.math.cast(u32, tap_w) == null) return error.InvalidTapGeometry;

        var ckpt = try st.Checkpoint.openDir(a, drafter_dir);
        defer ckpt.close();

        var d_owned = false;
        const lib = try ctx.compileSource(shaders.ergo_dspark, .fast);
        errdefer if (!d_owned) lib.deinit();

        const raw_win: u32 = opts.max_window orelse cfg.sliding_window;
        const ring_sz: u32 = @max(cfg.block_size * 2, @min(raw_win, target.max_context));
        const ring_cap: u32 = @min(ring_sz, @max(@as(u32, 512), target.max_rows));

        const layers = try a.alloc(DsparkLayer, cfg.num_layers);
        errdefer if (!d_owned) a.free(layers);

        const prec = resolveDsparkPrec(opts, target.p.has_tensor_ops and target.p.q8_nax_16 != null and target.p.q6_nax_16 != null);
        var d = ErgoDspark{
            .a = a,
            .ctx = ctx,
            .target = target,
            .c = cfg,
            .opts = opts,
            .prec = prec,
            .ring_size = ring_sz,
            .ring_cap = ring_cap,
            .tap_width = @intCast(tap_w),
            .q_width = @intCast(Q),
            .kv_width = @intCast(KV),
            .lib = lib,
            .p_row_sums = try ctx.makePipeline(lib, "ergo_dspark_row_sums"),
            .p_rmsnorm_sums = try ctx.makePipeline(lib, "ergo_dspark_rmsnorm_sums"),
            .p_qk_rope_store = try ctx.makePipeline(lib, "ergo_dspark_qk_rope_store"),
            .p_sw_attn = try ctx.makePipeline(lib, "ergo_dspark_sw_attn"),
            .p_sw_attn_gqa8 = try ctx.makePipeline(lib, "ergo_dspark_sw_attn_gqa8"),
            .p_swiglu_sums = try ctx.makePipeline(lib, "ergo_dspark_swiglu_sums"),
            .p_add_bf16 = try ctx.makePipeline(lib, "ergo_dspark_add_bf16"),
            .p_markov_stage1 = try ctx.makePipeline(lib, "ergo_dspark_markov_argmax_stage1"),
            .p_markov_stage2 = try ctx.makePipeline(lib, "ergo_dspark_markov_argmax_stage2"),
            .p_confidence = try ctx.makePipeline(lib, "ergo_dspark_confidence"),
            .fc = undefined,
            .hidden_norm = undefined,
            .final_norm = undefined,
            .layers = layers,
            .ring_buf = undefined,
            .tokens_buf = undefined,
            .h_buf = undefined,
            .normed_buf = undefined,
            .ctx_h_buf = undefined,
            .ctx_normed_buf = undefined,
            .ctx_kv_buf = undefined,
            .sums_buf = undefined,
            .ctx_sums_buf = undefined,
            .proj_big_buf = undefined,
            .delta_buf = undefined,
            .act_buf = undefined,
            .q_block_buf = undefined,
            .k_block_buf = undefined,
            .v_block_buf = undefined,
            .inv_freq_buf = undefined,
            .logits_buf = undefined,
            .argmax_val_buf = undefined,
            .argmax_idx_buf = undefined,
            .out_tok_buf = undefined,
            .out_val_buf = undefined,
            .base_top_buf = undefined,
            .conf_out_buf = undefined,
        };
        d_owned = true;
        errdefer d.deinit();

        // 1. Small norm weights buffer
        {
            const hn = try ckpt.get("hidden_norm.weight");
            const fn_w = try ckpt.get("norm.weight");
            const small_len = align64(H * 2) * 2 +
                @as(usize, cfg.num_layers) * (align64(H * 2) * 2 + align64(@as(usize, cfg.head_dim) * 2) * 2);
            const sbuf = try d.allocBuf(small_len);
            var off: usize = 0;
            d.hidden_norm = try copyBf16Checked(sbuf, &off, hn, H);
            d.final_norm = try copyBf16Checked(sbuf, &off, fn_w, H);

            var nb: [128]u8 = undefined;
            for (0..cfg.num_layers) |li| {
                d.layers[li].input_norm = try copyBf16Checked(sbuf, &off, try getLayerTensor(&ckpt, &nb, li, "input_layernorm.weight"), H);
                d.layers[li].post_norm = try copyBf16Checked(sbuf, &off, try getLayerTensor(&ckpt, &nb, li, "post_attention_layernorm.weight"), H);
                d.layers[li].q_norm = try copyBf16Checked(sbuf, &off, try getLayerTensor(&ckpt, &nb, li, "self_attn.q_norm.weight"), cfg.head_dim);
                d.layers[li].k_norm = try copyBf16Checked(sbuf, &off, try getLayerTensor(&ckpt, &nb, li, "self_attn.k_norm.weight"), cfg.head_dim);
            }
        }

        // 2. Tap projector fc [H, num_target_taps * H]
        {
            const fc_t = try ckpt.get("fc.weight");
            const fc_s = try check2dBf16(fc_t, H, tap_w);
            d.fc = try packOrCopyLinear(&d, &.{.{ .src = fc_s, .n = H }}, H, tap_w, prec);
        }

        // 3. Transformer layer linear weights
        var nb: [128]u8 = undefined;
        for (0..cfg.num_layers) |li| {
            const qs = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "self_attn.q_proj.weight"), Q, H);
            const ks = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "self_attn.k_proj.weight"), KV, H);
            const vs = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "self_attn.v_proj.weight"), KV, H);
            const os = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "self_attn.o_proj.weight"), H, Q);
            const gs = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "mlp.gate_proj.weight"), I, H);
            const us = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "mlp.up_proj.weight"), I, H);
            const dns = try check2dBf16(try getLayerTensor(&ckpt, &nb, li, "mlp.down_proj.weight"), H, I);

            d.layers[li].qkv = try packOrCopyLinear(&d, &.{
                .{ .src = qs, .n = Q },
                .{ .src = ks, .n = KV },
                .{ .src = vs, .n = KV },
            }, Q + 2 * KV, H, prec);
            d.layers[li].kv_ctx = try packOrCopyLinear(&d, &.{
                .{ .src = ks, .n = KV },
                .{ .src = vs, .n = KV },
            }, 2 * KV, H, prec);
            d.layers[li].o_proj = try packOrCopyLinear(&d, &.{.{ .src = os, .n = H }}, H, Q, prec);
            d.layers[li].gate_up = try packOrCopyLinear(&d, &.{
                .{ .src = gs, .n = I },
                .{ .src = us, .n = I },
            }, 2 * I, H, prec);
            d.layers[li].down = try packOrCopyLinear(&d, &.{.{ .src = dns, .n = H }}, H, I, prec);
        }

        // 4. Optional VanillaMarkov head and confidence head
        if (cfg.markov_rank > 0) {
            if (ckpt.getOptional("markov_head.markov_w1.weight")) |mw1| {
                const mw2 = try ckpt.get("markov_head.markov_w2.weight");
                const m_elems = @as(usize, cfg.vocab_size) * cfg.markov_rank;
                _ = try check2dBf16(mw1, cfg.vocab_size, cfg.markov_rank);
                _ = try check2dBf16(mw2, cfg.vocab_size, cfg.markov_rank);
                const mbuf = try d.allocBuf(align64(m_elems * 2) * 2);
                var moff: usize = 0;
                d.markov_w1 = try copyBf16Checked(mbuf, &moff, mw1, m_elems);
                d.markov_w2 = try copyBf16Checked(mbuf, &moff, mw2, m_elems);

                // Precompute exact per-row L2 norm of markov_w2 for exact Cauchy-Schwarz pruning!
                const nbuf = try d.allocBuf(@as(usize, cfg.vocab_size) * 4);
                const norms = nbuf.slice(f32, cfg.vocab_size);
                const rank: usize = cfg.markov_rank;
                const w2_bytes = mw2.bytes;
                for (0..cfg.vocab_size) |v| {
                    var sum_sq: f64 = 0.0;
                    const row_off = v * rank * 2;
                    for (0..rank) |r| {
                        const u = std.mem.readInt(u16, w2_bytes[row_off + r * 2 ..][0..2], .little);
                        const fv: f32 = @bitCast(@as(u32, u) << 16);
                        sum_sq += @as(f64, fv) * @as(f64, fv);
                    }
                    norms[v] = @floatCast(@sqrt(sum_sq));
                }
                d.markov_w2_norm = nbuf.view(0);
            }
        }
        if (cfg.enable_confidence_head) {
            if (ckpt.getOptional("confidence_head.proj.weight")) |cw| {
                const exp_w = H + (if (cfg.confidence_head_with_markov) @as(usize, cfg.markov_rank) else 0);
                _ = try check2dBf16(cw, 1, exp_w);
                const cbuf = try d.allocBuf(align64(exp_w * 2));
                var coff: usize = 0;
                d.conf_weight = try copyBf16Checked(cbuf, &coff, cw, exp_w);
                if (ckpt.getOptional("confidence_head.proj.bias")) |cb| {
                    if (cb.dtype == .bf16 and cb.bytes.len >= 2) {
                        const u = std.mem.readInt(u16, cb.bytes[0..2], .little);
                        d.conf_bias = @bitCast(@as(u32, u) << 16);
                    } else if (cb.dtype == .f32 and cb.bytes.len >= 4) {
                        d.conf_bias = std.mem.bytesToValue(f32, cb.bytes[0..4]);
                    }
                }
            }
        }

        // 5. Scratch & ring buffers (cap >= 16 rows to support adaptive 2-block chaining!)
        const B: usize = @max(@as(usize, cfg.block_size), 16);
        const max_ctx: usize = ErgoDspark.max_ctx_batch;
        const max_groups: usize = @max(@max(tap_w, @max(Q, I)), H) / 64;
        const proj_max: usize = @max(Q + 2 * KV, 2 * I);
        const chunks: usize = (cfg.vocab_size + 1023) / 1024;

        d.ring_buf = try d.allocBuf(@as(usize, ring_cap) * tap_w * 2);
        d.tokens_buf = try d.allocBuf(B * 4);
        d.h_buf = try d.allocBuf(B * H * 2);
        d.normed_buf = try d.allocBuf(B * H * 2);
        d.ctx_h_buf = try d.allocBuf(max_ctx * H * 2);
        d.ctx_normed_buf = try d.allocBuf(max_ctx * H * 2);
        d.ctx_kv_buf = try d.allocBuf(@as(usize, cfg.num_layers) * 2 * @as(usize, ring_sz) * KV * 2);
        d.sums_buf = try d.allocBuf(max_groups * ErgoDspark.sums_stride * 4);
        d.ctx_sums_buf = try d.allocBuf(max_groups * ErgoDspark.sums_stride * 4);
        d.proj_big_buf = try d.allocBuf(@max(B * proj_max, max_ctx * 2 * KV) * 2);
        d.delta_buf = try d.allocBuf(B * H * 2);
        d.act_buf = try d.allocBuf(B * @max(Q, I) * 2);
        d.q_block_buf = try d.allocBuf(B * Q * 2);
        d.k_block_buf = try d.allocBuf(B * KV * 2);
        d.v_block_buf = try d.allocBuf(B * KV * 2);
        d.inv_freq_buf = try d.allocBuf((cfg.head_dim / 2) * 4);
        d.logits_buf = try d.allocBuf(B * cfg.vocab_size * 2);
        d.argmax_val_buf = try d.allocBuf(B * chunks * 4);
        d.argmax_idx_buf = try d.allocBuf(B * chunks * 4);
        d.out_tok_buf = try d.allocBuf((B + 1) * 4);
        d.out_val_buf = try d.allocBuf((B + 1) * 4);
        d.base_top_buf = try d.allocBuf(B * 4);
        d.conf_out_buf = try d.allocBuf(B * 4);

        const inv_f = d.inv_freq_buf.slice(f32, cfg.head_dim / 2);
        for (0..cfg.head_dim / 2) |i| {
            const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(cfg.head_dim));
            inv_f[i] = @floatCast(1.0 / std.math.pow(f64, cfg.rope_theta, exp_arg));
        }

        // 6. Optional Dual-Die 32-Core ANE DSpark Context Projector (`MLX_TF_DSPARK_ANE=1`)
        if (dsparkAneEnabled() and cfg.num_layers == 5 and cfg.num_target_taps == 5 and H == 8192 and KV == 1024) {
            const fc_raw = try ckpt.get("fc.weight");
            const hn_raw = try ckpt.get("hidden_norm.weight");
            var k_ptrs: [5][*]const u16 = undefined;
            var v_ptrs: [5][*]const u16 = undefined;
            var ane_ok = ((@intFromPtr(fc_raw.bytes.ptr) & 1) == 0 and (@intFromPtr(hn_raw.bytes.ptr) & 1) == 0);
            var nb_ane: [128]u8 = undefined;
            for (0..5) |li| {
                const kt = try getLayerTensor(&ckpt, &nb_ane, li, "self_attn.k_proj.weight");
                const vt = try getLayerTensor(&ckpt, &nb_ane, li, "self_attn.v_proj.weight");
                if ((@intFromPtr(kt.bytes.ptr) & 1) != 0 or (@intFromPtr(vt.bytes.ptr) & 1) != 0) {
                    ane_ok = false;
                    break;
                }
                k_ptrs[li] = @ptrCast(@alignCast(kt.bytes.ptr));
                v_ptrs[li] = @ptrCast(@alignCast(vt.bytes.ptr));
            }
            if (ane_ok) {
                var cores: c_int = 0;
                var ops: c_int = 0;
                var compile_ms: f64 = 0.0;
                const fc_p: [*]const u16 = @ptrCast(@alignCast(fc_raw.bytes.ptr));
                const hn_p: [*]const u16 = @ptrCast(@alignCast(hn_raw.bytes.ptr));
                if (tf_ane_dspark_init_ex(8192, 2048, 5, 5, 0, fc_p, hn_p, &k_ptrs, &v_ptrs, &cores, &ops, &compile_ms)) |ah| {
                    const ane_max_rows: usize = 16;
                    const kv_out = try d.allocBuf(5 * ane_max_rows * 2 * KV * 2);
                    const ev = try ctx.createSharedEvent();
                    d.ane_handle = ah;
                    d.ane_ev = ev;
                    d.ane_kv_out_buf = kv_out;
                    d.ane_kv_layer_stride_elems = ane_max_rows * 2 * KV;
                    target.ane_dspark_ctx = ah;
                    target.ane_dspark_ev = ev;
                    target.ane_dspark_kv_ptr = @ptrCast(@alignCast(kv_out.ptr));
                    target.ane_dspark_kv_stride_elems = d.ane_kv_layer_stride_elems;
                    std.debug.print("[ergo-ane-dspark] {d}-core Dual-Die ANE DSpark projector ready (ops={d}, compile={d:.0}ms)\n", .{
                        cores, ops, compile_ms,
                    });
                }
            }
        }

        ctx.commitResidency();
        // Sync target Ergo tap schedule to the drafter's config
        target.ergo_tap_layers = cfg.target_layer_ids;
        target.ergo_tap_count = cfg.num_target_taps;
        var tot_bytes: usize = 0;
        for (d.owned_bufs.items) |b| tot_bytes += b.len;
        std.debug.print("Ergo-dspark ready: prec={s} ({d:.2} GiB, {d} layers, block={d})\n", .{
            @tagName(prec),
            @as(f64, @floatFromInt(tot_bytes)) / (1024.0 * 1024.0 * 1024.0),
            cfg.num_layers,
            cfg.block_size,
        });
        return d;
    }
};

test "ergo_dspark_init: failed init preserves target taps" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg_json =
        "{\"hidden_size\":8192,\"intermediate_size\":16384,\"num_hidden_layers\":5," ++
        "\"num_attention_heads\":64,\"num_key_value_heads\":8,\"vocab_size\":262144," ++
        "\"dflash_config\":{\"target_layer_ids\":[1,16,31,46,61]}}";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg_json });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);

    var target: Model = undefined;
    target.c = std.mem.zeroInit(owner_mod.cfg_mod.ModelConfig, .{
        .arch = .ergo,
        .hidden_size = 8192,
        .intermediate_size = 16384,
        .num_layers = 64,
        .vocab_size = 262144,
        .num_heads = 64,
        .num_kv_heads = 8,
        .head_dim = 128,
    });
    var tap_backing: [16]u8 = @splat(0);
    target.taps_buf = .{
        .id = @ptrFromInt(0x10),
        .gpu_addr = 0,
        .ptr = &tap_backing,
        .len = tap_backing.len,
    };
    const old_layers = [5]u32{ 0, 2, 4, 6, 8 };
    target.ergo_tap_layers = old_layers;
    target.ergo_tap_count = 2;

    var ctx: mtl.Context = undefined;
    try std.testing.expectError(error.FileNotFound, Methods.init(a, &ctx, &target, dir, .{}));
    try std.testing.expectEqual(old_layers, target.ergo_tap_layers);
    try std.testing.expectEqual(@as(usize, 2), target.ergo_tap_count);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });
    try std.testing.expectError(error.InvalidCheckpoint, Methods.init(a, &ctx, &target, dir, .{}));
    try std.testing.expectEqual(old_layers, target.ergo_tap_layers);
    try std.testing.expectEqual(@as(usize, 2), target.ergo_tap_count);
}

test "ergo_dspark_init: head widths past u32 refuse before the checkpoint opens" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);

    var target: Model = undefined;
    target.c = std.mem.zeroInit(owner_mod.cfg_mod.ModelConfig, .{
        .arch = .ergo,
        .hidden_size = 8192,
        .intermediate_size = 16384,
        .num_layers = 64,
        .vocab_size = 262144,
    });
    var tap_backing: [16]u8 = @splat(0);
    target.taps_buf = .{ .id = @ptrFromInt(0x10), .gpu_addr = 0, .ptr = &tap_backing, .len = tap_backing.len };
    var ctx: mtl.Context = undefined;
    const heads = [_][2]u32{ .{ 33554432, 8 }, .{ 16777216, 8388608 } };
    for (heads) |h| {
        var buf: [320]u8 = undefined;
        const cfg_json = try std.fmt.bufPrint(&buf, "{{\"hidden_size\":8192,\"intermediate_size\":16384," ++
            "\"num_hidden_layers\":5,\"num_attention_heads\":{d},\"num_key_value_heads\":{d}," ++
            "\"vocab_size\":262144,\"dflash_config\":{{\"target_layer_ids\":[1,16,31,46,61]}}}}", .{ h[0], h[1] });
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg_json });
        try std.testing.expectError(error.InvalidHeadGeometry, Methods.init(a, &ctx, &target, dir, .{}));
    }
}
