//! Kimi K3's Metal pipelines and how each is dispatched; argument structs mirror zig/kernels/metal/kimi.
const std = @import("std");
const mtl = @import("metal");

/// A buffer binding: the buffer and a byte offset into it.
pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,

    pub fn at(r: Ref, bytes: usize) Ref {
        return .{ .buf = r.buf, .off = r.off + bytes };
    }
};

/// w_stride 0 means K (whole rows); a row-split shard sets the full row length.
pub const RowsArgs = extern struct { K: u32, N: u32, rows: u32, x_stride: u32, y_stride: u32, w_stride: u32 = 0, ls: u32 = 8, slice0: u32 = 0, beta: f32 = 0, lin: f32 = 0 };
pub const ResArgs = extern struct { D: u32, rows: u32, blocks: u32, flags: u32, eps: f32 };
pub const CombineNormArgs = extern struct { N: u32, topk: u32, per_group: u32, group0: u32, ngroups: u32, eps: f32 };
pub const NormArgs = extern struct { D: u32, x_stride: u32, y_stride: u32, eps: f32 };
pub const RouteArgs = extern struct { experts: u32, topk: u32 };
pub const PlanArgs = extern struct { pairs: u32, experts: u32, first: u32, last: u32 };
pub const XpArgs = extern struct { K: u32, N: u32, topk: u32, rows_max: u32, beta: f32, lin: f32 };
pub const KdaArgs = extern struct { heads: u32, head0: u32, proj_stride: u32, gate_stride: u32, out_stride: u32, log_rows: u32, lower_bound: f32, eps: f32 };
pub const KdaSeg = extern struct { first: u32, rows: u32, kept: u32, flags: u32, slot: u32 };
pub const KdaState = extern struct { S: u64, conv: u64, log_a: u64, log_k: u64, log_u: u64, log_x: u64 };
pub const KdaWeights = extern struct { conv_q: u64, conv_k: u64, conv_v: u64, A_log: u64, dt_bias: u64, o_norm: u64 };
pub const MlaRow = extern struct { slot: u32, pos: u32, list: u32 = 0, nkeys: u32 = 0 };
pub const MlaArgs = extern struct { cache: u64, slot_keys: u32, heads: u32, head0: u32, rows: u32, q_stride: u32, kv_stride: u32, gate_stride: u32, out_stride: u32, eps: f32, scale: f32 };
pub const DsaArgs = extern struct { idx_cache: u64, rows: u32, slot_keys: u32, score_stride: u32, pad0: u32 = 0, eps: f32, key_scale: f32, head_scale: f32, pad1: f32 = 0 };
pub const FillArgs = extern struct { seed: u32, count: u32, kind: u32, e0: u32 };
pub const ExpertPtrs = extern struct { w1p: u64, w1s: u64, w3p: u64, w3s: u64, w2p: u64, w2s: u64 };
pub const SioqExpertSlot = extern struct { w1p: u64, w1s: u64, w3p: u64, w3s: u64, w2p: u64, w2s: u64, tier: u32, pad: u32 };
pub const SioqPlanArgs = extern struct { pairs: u32, experts: u32, first: u32, last: u32, layer_idx: u32, record_hits: u32, n_up_tg: u32, n_dn_tg: u32, nax_min: u32 = 6, pad0: u32 = 0 };
pub const SioqXpArgs = extern struct { K: u32, N: u32, topk: u32, rows_max: u32, beta: f32, lin: f32, pop25_gain_up: f32 = 1.0, pop25_gain_dn: f32 = 1.0 };
pub const FwhtRevArgs = extern struct { rows: u32, K: u32 };
pub const V098GemmArgs = extern struct { M: u32, N: u32, K: u32, scale_mode: u32, out_bf16: u32 = 1, x_stride: u32 = 0, y_stride: u32 = 0, use_rot: u32 = 1, rot_seed: u64 = 0 };
pub const V098XpArgs = extern struct { K: u32, N: u32, topk: u32, rows_max: u32, scale_mode: u32, use_rot: u32, beta: f32, lin: f32, rot_seed_l: u64, rot_seed_r: u64 };
pub const V098SituArgs = extern struct { count: u32, beta: f32, lin: f32 };
pub const DsparkTapArgs = extern struct { rows: u32, hidden: u32, num_taps: u32, tap_idx: u32 };
pub const DsparkEmbedArgs = extern struct { rows: u32, hidden: u32 };
pub const DsparkNormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
pub const DsparkGemvArgs = extern struct { rows: u32, n: u32, k: u32, ld: u32 };
pub const DsparkPrepArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, stride: u32, q_off: u32, k_off: u32, v_off: u32, ring: u32, eps: f32, theta: f32 };
pub const DsparkVecArgs = extern struct { rows: u32, pos0: u32, heads: u32, kv_heads: u32, blocks: u32, first: u32, hi: u32, window: u32, ring: u32, scale: f32, causal: u32 };
pub const DsparkMergeArgs = extern struct { rows: u32, heads: u32, blocks: u32 };
pub const DsparkSiluArgs = extern struct { rows: u32, width: u32 };
pub const DsparkTopkArgs = extern struct { n: u32, stride: u32, chunks: u32, from_ids: u32 };
pub const DsparkWalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, stride: u32, hidden: u32 };

pub const res_delta: u32 = 1;
pub const res_prefix: u32 = 2;
pub const res_append: u32 = 4;
pub const res_delta2: u32 = 8;
pub const seg_commit: u32 = 1;
pub const mla_splits: u32 = 16;
pub const fill_w: u32 = 0;
pub const fill_one: u32 = 1;
pub const fill_u8: u32 = 2;
pub const fill_e8: u32 = 3;

/// Rows a pass of the scalar row kernels; from `mma_rows` rows the MMA kernels give the same bits faster.
const row_blocks = [_]u32{ 1, 2, 4, 8 };
pub const mma_rows: u32 = 24;

/// Floats in the MMA path's slice scratch for `rows` rows.
pub fn partFloats(rows: u32) usize {
    return 8 * @as(usize, (rows + 31) / 32 * 32) * 16384;
}

fn rowBlock(rows: u32) usize {
    for (row_blocks, 0..) |rb, i| if (rows <= rb) return i;
    return row_blocks.len - 1;
}

pub const Kernels = struct {
    rows_bf16: [4]mtl.Pipeline,
    rows_f32: [4]mtl.Pipeline,
    glus: [4]mtl.Pipeline,
    rows_q8_bf16: [4]mtl.Pipeline,
    rows_q8_f32: [4]mtl.Pipeline,
    glus_q8: [4]mtl.Pipeline,
    rows_q4_bf16: [4]mtl.Pipeline,
    rows_q4_f32: [4]mtl.Pipeline,
    glus_q4: [4]mtl.Pipeline,
    slice_mma: mtl.Pipeline,
    slice_mma_q8: mtl.Pipeline,
    slice_mma_q4: mtl.Pipeline,
    slice_out_bf16: mtl.Pipeline,
    slice_out_f32: mtl.Pipeline,
    interleave: mtl.Pipeline,
    res_norm: mtl.Pipeline,
    rms_norm: mtl.Pipeline,
    add2: mtl.Pipeline,
    embed: mtl.Pipeline,
    router: mtl.Pipeline,
    argmax: mtl.Pipeline,
    route_plan: mtl.Pipeline,
    sioq_route_plan: mtl.Pipeline,
    sioq_fwht128_rev: mtl.Pipeline,
    xp_up: [2]mtl.Pipeline,
    xp_down: [2]mtl.Pipeline,
    sioq_xp_up_pop25: [2]mtl.Pipeline,
    sioq_xp_down_pop25: [2]mtl.Pipeline,
    sioq_xp_up_pop25_nax: mtl.Pipeline,
    sioq_xp_down_pop25_nax: mtl.Pipeline,
    sioq_xp_up_mxfp4: [2]mtl.Pipeline,
    sioq_xp_down_mxfp4: [2]mtl.Pipeline,
    v098_situ: mtl.Pipeline,
    v098_act_quant_fwht128_i8_blk128: mtl.Pipeline,
    v098_out_inv_fwht128_f32: mtl.Pipeline,
    v098_out_inv_fwht128_bf16: mtl.Pipeline,
    v098_pop25_k1_decode: mtl.Pipeline,
    v098_pop25_k1_prefill: mtl.Pipeline,
    v098_pop25_k1_xp_up: mtl.Pipeline,
    v098_pop25_k1_xp_down: mtl.Pipeline,
    v098_hi6_decode: mtl.Pipeline,
    v098_hi6_prefill: mtl.Pipeline,
    sioq_lut2: mtl.Buffer,
    xp_combine: mtl.Pipeline,
    xp_combine_f32: mtl.Pipeline,
    xp_combine_norm: mtl.Pipeline,
    kda: mtl.Pipeline,
    mla_cache: mtl.Pipeline,
    mla_qlat: mtl.Pipeline,
    mla_attend: mtl.Pipeline,
    mla_merge: mtl.Pipeline,
    mla_uv: mtl.Pipeline,
    dsa_index_key: mtl.Pipeline,
    dsa_scores_block: mtl.Pipeline,
    dsa_topk: mtl.Pipeline,
    mla_attend_sparse: mtl.Pipeline,
    mla_merge_sparse: mtl.Pipeline,
    fill_bf16: mtl.Pipeline,
    fill_f32: mtl.Pipeline,
    fill_u8: mtl.Pipeline,
    fp4_dequant: mtl.Pipeline,
    mma_peak: mtl.Pipeline,
    dspark_tap: mtl.Pipeline,
    dspark_embed: mtl.Pipeline,
    dspark_norm: mtl.Pipeline,
    dspark_norm16: mtl.Pipeline,
    dspark_gemv: mtl.Pipeline,
    dspark_gemm_mma: mtl.Pipeline,
    dspark_prep64: mtl.Pipeline,
    dspark_vec64: mtl.Pipeline,
    dspark_merge64: mtl.Pipeline,
    dspark_silu: mtl.Pipeline,
    dspark_topk: mtl.Pipeline,
    dspark_mwalk: mtl.Pipeline,

    pub fn init(device: mtl.Device, lib: mtl.Library) !Kernels {
        var k: Kernels = undefined;
        const info = @typeInfo(Kernels).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (T == mtl.Pipeline) @field(k, name) = try mtl.Pipeline.init(device, lib, "k3_" ++ name, false);
        }
        for (row_blocks, 0..) |rb, i| {
            var buf: [32]u8 = undefined;
            k.rows_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_rows_bf16_r{d}", .{rb}), false);
            k.rows_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_rows_f32_r{d}", .{rb}), false);
            k.glus[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_glu_r{d}", .{rb}), false);
            k.rows_q8_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_rows_q8_bf16_r{d}", .{rb}), false);
            k.rows_q8_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_rows_q8_f32_r{d}", .{rb}), false);
            k.glus_q8[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_glu_q8_r{d}", .{rb}), false);
            k.rows_q4_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_rows_q4_bf16_r{d}", .{rb}), false);
            k.rows_q4_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_rows_q4_f32_r{d}", .{rb}), false);
            k.glus_q4[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_glu_q4_r{d}", .{rb}), false);
        }
        for ([_]u32{ 1, 4 }, 0..) |rp, i| {
            var buf: [40]u8 = undefined;
            k.xp_up[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_xp_up_r{d}", .{rp}), false);
            k.xp_down[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_xp_down_r{d}", .{rp}), false);
            k.sioq_xp_up_mxfp4[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_sioq_xp_up_mxfp4_r{d}", .{rp}), false);
            k.sioq_xp_down_mxfp4[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "k3_sioq_xp_down_mxfp4_r{d}", .{rp}), false);
        }
        k.sioq_xp_up_pop25[0] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_up_pop25_r1", false);
        k.sioq_xp_up_pop25[1] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_up_pop25_many", false);
        k.sioq_xp_down_pop25[0] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_down_pop25_r1", false);
        k.sioq_xp_down_pop25[1] = try mtl.Pipeline.init(device, lib, "k3_sioq_xp_down_pop25_many", false);
        k.sioq_lut2 = try device.buffer(8192 * 8, mtl.ResourceOptions.shared);
        const lut_u16 = k.sioq_lut2.slice(u16, 8192 * 4);
        for (0..8192) |i| {
            inline for (0..4) |j| {
                const st: u16 = @intCast(((i >> j) & 0x3FF) << 6);
                const m: u32 = ((@as(u32, st) *% 0xCBAC1FED) +% 0x9E3779B9) >> 8;
                const v: f16 = @floatFromInt(@as(i32, @intCast(@popCount(m))) - 12);
                lut_u16[4 * i + j] = @bitCast(v);
            }
        }
        return k;
    }

    pub fn buffers(k: *const Kernels, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try out.append(gpa, k.sioq_lut2);
    }

    pub fn deinit(k: *Kernels) void {
        const info = @typeInfo(Kernels).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (T == mtl.Pipeline) {
                @field(k, name).deinit();
            } else if (T == mtl.Buffer) {
                @field(k, name).deinit();
            } else {
                for (&@field(k, name)) |*p| p.deinit();
            }
        }
    }

    /// y[r, n] = x[r] . w[n] for rows r (bf16 rounded, or fp32 when `f32_out`); `w` slice-interleaved, `part` scratch.
    pub fn rows(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, part: Ref, f32_out: bool, args: RowsArgs) void {
        k.rowsBy(e, x, w, y, part, f32_out, args, args.rows >= mma_rows);
    }

    /// `rows` on the kernel chosen by `mma` (both give the same bits); shapes the MMA path cannot tile stay scalar.
    pub fn rowsBy(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, part: Ref, f32_out: bool, args: RowsArgs, mma: bool) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (mma and a.K % 256 == 0 and a.N % 64 == 0) return k.sliced(e, x, w, null, y, part, f32_out, a);
        bind(e, .{ x, w, y });
        e.setPipeline(if (f32_out) k.rows_f32[rowBlock(a.rows)] else k.rows_bf16[rowBlock(a.rows)]);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    /// act[r, n] = situ(bf16(x . g[n]), bf16(x . u[n])), bf16; `g` and `u` slice-interleaved, `part` scratch.
    pub fn glu(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, g: Ref, u: Ref, y: Ref, part: Ref, args: RowsArgs) void {
        k.gluBy(e, x, g, u, y, part, args, args.rows >= mma_rows);
    }

    /// `glu` on the kernel chosen by `mma` (both give the same bits).
    pub fn gluBy(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, g: Ref, u: Ref, y: Ref, part: Ref, args: RowsArgs, mma: bool) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (mma and a.K % 256 == 0 and a.N % 32 == 0) return k.sliced(e, x, g, u, y, part, false, a);
        bind(e, .{ x, g, u, y });
        e.setValue(a, 4);
        e.setPipeline(k.glus[rowBlock(a.rows)]);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    /// Slices [slice0, slice0 + n) of a row-split projection as fp32 partials P[s][r][n] (a rank's share of the canon).
    pub fn slicePartials(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, part: Ref, args: RowsArgs, slice0: u32, n: u32) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        a.slice0 = slice0;
        const zero: u32 = 0;
        e.setPipeline(k.slice_mma);
        bind(e, .{ x, w, w, part });
        e.setValue(a, 4);
        e.setValue(zero, 5);
        e.dispatchGroups(mtl.Size.of(n, a.N / 64, (a.rows + 31) / 32), mtl.Size.of(128, 1, 1));
    }

    /// Pre-interleaved Q8_0 (G64) projection: y[r, n] = x[r] . (w_q8[n] * s_f16[n]).
    pub fn rowsQ8(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, part: Ref, f32_out: bool, args: RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows >= mma_rows and a.K % 512 == 0 and a.N % 64 == 0) return k.slicedQ8(e, x, w, s, null, null, y, part, f32_out, a);
        bind(e, .{ x, w, s, y });
        e.setPipeline(if (f32_out) k.rows_q8_f32[rowBlock(a.rows)] else k.rows_q8_bf16[rowBlock(a.rows)]);
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn gluQ8(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, g: Ref, gs: Ref, u: Ref, us: Ref, y: Ref, part: Ref, args: RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows >= mma_rows and a.K % 512 == 0 and a.N % 32 == 0) return k.slicedQ8(e, x, g, gs, u, us, y, part, false, a);
        bind(e, .{ x, g, gs, u, us, y });
        e.setValue(a, 6);
        e.setPipeline(k.glus_q8[rowBlock(a.rows)]);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    fn slicedQ8(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w0: Ref, s0: Ref, w1: ?Ref, s1: ?Ref, y: Ref, part: Ref, f32_out: bool, args: RowsArgs) void {
        const glu_on: u32 = @intFromBool(w1 != null);
        const chunk: u32 = if (w1 != null) 8192 else 16384;
        const tile: u32 = if (w1 != null) 32 else 64;
        const ysize: usize = if (f32_out) 4 else 2;
        var c0: u32 = 0;
        while (c0 < args.N) : (c0 += chunk) {
            var a = args;
            a.N = @min(chunk, args.N - c0);
            const woff = @as(usize, c0) * a.w_stride;
            const soff = @as(usize, c0) * (a.w_stride >> 6) * 2;
            e.setPipeline(k.slice_mma_q8);
            bind(e, .{ x, w0.at(woff), s0.at(soff), (w1 orelse w0).at(woff), (s1 orelse s0).at(soff), part });
            e.setValue(a, 6);
            e.setValue(glu_on, 7);
            e.dispatchGroups(mtl.Size.of(8, a.N / tile, (a.rows + 31) / 32), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(if (f32_out) k.slice_out_f32 else k.slice_out_bf16);
            bind(e, .{ part, y.at(c0 * ysize) });
            e.setValue(a, 2);
            e.setValue(glu_on, 3);
            e.dispatchThreads(mtl.Size.of(a.N, a.rows, 1), mtl.Size.of(64, 4, 1));
            if (c0 + chunk < args.N) e.barrier();
        }
    }

    /// Pre-interleaved Q4_0 (G32) projection: y[r, n] = x[r] . ((w_q4[n] - 8) * s_f16[n]).
    pub fn rowsQ4(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, part: Ref, f32_out: bool, args: RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows >= mma_rows and a.K % 256 == 0 and a.N % 64 == 0) return k.slicedQ4(e, x, w, s, null, null, y, part, f32_out, a);
        bind(e, .{ x, w, s, y });
        e.setPipeline(if (f32_out) k.rows_q4_f32[rowBlock(a.rows)] else k.rows_q4_bf16[rowBlock(a.rows)]);
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn gluQ4(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, g: Ref, gs: Ref, u: Ref, us: Ref, y: Ref, part: Ref, args: RowsArgs) void {
        var a = args;
        if (a.w_stride == 0) a.w_stride = a.K;
        if (a.rows >= mma_rows and a.K % 256 == 0 and a.N % 32 == 0) return k.slicedQ4(e, x, g, gs, u, us, y, part, false, a);
        bind(e, .{ x, g, gs, u, us, y });
        e.setValue(a, 6);
        e.setPipeline(k.glus_q4[rowBlock(a.rows)]);
        e.dispatchGroups(mtl.Size.of((a.N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
    }

    fn slicedQ4(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w0: Ref, s0: Ref, w1: ?Ref, s1: ?Ref, y: Ref, part: Ref, f32_out: bool, args: RowsArgs) void {
        const glu_on: u32 = @intFromBool(w1 != null);
        const chunk: u32 = if (w1 != null) 8192 else 16384;
        const tile: u32 = if (w1 != null) 32 else 64;
        const ysize: usize = if (f32_out) 4 else 2;
        var c0: u32 = 0;
        while (c0 < args.N) : (c0 += chunk) {
            var a = args;
            a.N = @min(chunk, args.N - c0);
            const woff = @as(usize, c0) * (a.w_stride >> 1);
            const soff = @as(usize, c0) * (a.w_stride >> 5) * 2;
            e.setPipeline(k.slice_mma_q4);
            bind(e, .{ x, w0.at(woff), s0.at(soff), (w1 orelse w0).at(woff), (s1 orelse s0).at(soff), part });
            e.setValue(a, 6);
            e.setValue(glu_on, 7);
            e.dispatchGroups(mtl.Size.of(8, a.N / tile, (a.rows + 31) / 32), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(if (f32_out) k.slice_out_f32 else k.slice_out_bf16);
            bind(e, .{ part, y.at(c0 * ysize) });
            e.setValue(a, 2);
            e.setValue(glu_on, 3);
            e.dispatchThreads(mtl.Size.of(a.N, a.rows, 1), mtl.Size.of(64, 4, 1));
            if (c0 + chunk < args.N) e.barrier();
        }
    }

    pub fn sioqPlan(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, table: Ref, cold_slots: Ref, cold_nslots: Ref, hot_slots: Ref, hot_nslots: Ref, pairs: Ref, where: Ref, dyn_counts: Ref, ind: Ref, nax_slots: Ref, nax_nslots: Ref, a: SioqPlanArgs) void {
        e.setPipeline(k.sioq_route_plan);
        bind(e, .{ ids, table, cold_slots, cold_nslots, hot_slots, hot_nslots, pairs, where, dyn_counts, ind, nax_slots, nax_nslots });
        e.setValue(a, 12);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn sioqFwhtRev(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, x_rev: Ref, rows_n: u32, K: u32) void {
        e.setPipeline(k.sioq_fwht128_rev);
        bind(e, .{ x, x_rev });
        e.setValue(FwhtRevArgs{ .rows = rows_n, .K = K }, 2);
        e.dispatchGroups(mtl.Size.of(K >> 7, rows_n, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn dsparkTap(k: *const Kernels, e: mtl.ComputeEncoder, p: Ref, d: Ref, out: Ref, a: DsparkTapArgs) void {
        e.setPipeline(k.dspark_tap);
        bind(e, .{ p, d, out });
        e.setValue(a, 3);
        e.dispatchThreads(mtl.Size.of(a.hidden, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn sioqExpertsUpPop25(k: *const Kernels, e: mtl.ComputeEncoder, x_rev: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, ind: Ref, many: bool, a: SioqXpArgs) void {
        e.setPipeline(k.sioq_xp_up_pop25[@intFromBool(many)]);
        bind(e, .{ x_rev, table, slots, nslots, pairs, out, Ref{ .buf = k.sioq_lut2 } });
        e.setValue(a, 7);
        e.dispatchIndirect(ind.buf, ind.off + 0, mtl.Size.of(256, 1, 1));
    }

    pub fn sioqExpertsDownPop25(k: *const Kernels, e: mtl.ComputeEncoder, act_rot: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, ind: Ref, many: bool, a: SioqXpArgs) void {
        e.setPipeline(k.sioq_xp_down_pop25[@intFromBool(many)]);
        bind(e, .{ act_rot, table, slots, nslots, pairs, out, Ref{ .buf = k.sioq_lut2 } });
        e.setValue(a, 7);
        e.dispatchIndirect(ind.buf, ind.off + 16, mtl.Size.of(256, 1, 1));
    }

    pub fn sioqExpertsUpPop25Nax(k: *const Kernels, e: mtl.ComputeEncoder, x_rev: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, ind: Ref, a: SioqXpArgs) void {
        e.setPipeline(k.sioq_xp_up_pop25_nax);
        bind(e, .{ x_rev, table, slots, nslots, pairs, out, Ref{ .buf = k.sioq_lut2 } });
        e.setValue(a, 7);
        e.dispatchIndirect(ind.buf, ind.off + 64, mtl.Size.of(256, 1, 1));
    }

    pub fn sioqExpertsDownPop25Nax(k: *const Kernels, e: mtl.ComputeEncoder, act_rot: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, ind: Ref, a: SioqXpArgs) void {
        e.setPipeline(k.sioq_xp_down_pop25_nax);
        bind(e, .{ act_rot, table, slots, nslots, pairs, out, Ref{ .buf = k.sioq_lut2 } });
        e.setValue(a, 7);
        e.dispatchIndirect(ind.buf, ind.off + 80, mtl.Size.of(256, 1, 1));
    }

    pub fn sioqExpertsUpMxfp4(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, ind: Ref, many: bool, a: SioqXpArgs) void {
        e.setPipeline(k.sioq_xp_up_mxfp4[@intFromBool(many)]);
        bind(e, .{ x, table, slots, nslots, pairs, out });
        e.setValue(a, 6);
        e.dispatchIndirect(ind.buf, ind.off + 32, mtl.Size.of(256, 1, 1));
    }

    pub fn sioqExpertsDownMxfp4(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, ind: Ref, many: bool, a: SioqXpArgs) void {
        e.setPipeline(k.sioq_xp_down_mxfp4[@intFromBool(many)]);
        bind(e, .{ x, table, slots, nslots, pairs, out });
        e.setValue(a, 6);
        e.dispatchIndirect(ind.buf, ind.off + 48, mtl.Size.of(256, 1, 1));
    }

    pub fn v098ActQuant(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, act_i8: Ref, act_sc: Ref, a: V098GemmArgs) void {
        e.setPipeline(k.v098_act_quant_fwht128_i8_blk128);
        bind(e, .{ x, act_i8, act_sc });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.K >> 7, a.M, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn v098InvFwhtBf16(k: *const Kernels, e: mtl.ComputeEncoder, y_in: Ref, y_out: Ref, a: V098GemmArgs) void {
        e.setPipeline(k.v098_out_inv_fwht128_bf16);
        bind(e, .{ y_in, y_out });
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(a.N >> 7, a.M, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn v098Hi6(k: *const Kernels, e: mtl.ComputeEncoder, act_i8: Ref, act_sc: Ref, codes: Ref, scales: Ref, out: Ref, a: V098GemmArgs) void {
        bind(e, .{ act_i8, act_sc, codes, scales, out });
        e.setValue(a, 5);
        if (a.M <= 8) {
            e.setPipeline(k.v098_hi6_decode);
            e.dispatchGroups(mtl.Size.of((a.N + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(k.v098_hi6_prefill);
            e.dispatchGroups(mtl.Size.of((a.N + 63) / 64, (a.M + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn v098Pop25K1(k: *const Kernels, e: mtl.ComputeEncoder, act_i8: Ref, act_sc: Ref, w_striped: Ref, scales: Ref, out: Ref, a: V098GemmArgs) void {
        bind(e, .{ act_i8, act_sc, w_striped, scales, out });
        e.setValue(a, 5);
        if (a.M <= 8) {
            e.setPipeline(k.v098_pop25_k1_decode);
            e.dispatchGroups(mtl.Size.of((a.N + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(k.v098_pop25_k1_prefill);
            e.dispatchGroups(mtl.Size.of((a.N + 63) / 64, (a.M + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn v098Pop25K1XpUp(k: *const Kernels, e: mtl.ComputeEncoder, act_i8: Ref, act_sc: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out_act: Ref, max_slots: u32, a: V098XpArgs) void {
        e.setPipeline(k.v098_pop25_k1_xp_up);
        bind(e, .{ act_i8, act_sc, table, slots, nslots, pairs, out_act });
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(a.N / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn v098Pop25K1XpDown(k: *const Kernels, e: mtl.ComputeEncoder, act_i8: Ref, act_sc: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out_x: Ref, max_slots: u32, a: V098XpArgs) void {
        e.setPipeline(k.v098_pop25_k1_xp_down);
        bind(e, .{ act_i8, act_sc, table, slots, nslots, pairs, out_x });
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(a.N / 128, max_slots, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn v098Situ(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, up: Ref, out: Ref, a: V098SituArgs) void {
        e.setPipeline(k.v098_situ);
        bind(e, .{ gate, up, out });
        e.setValue(a, 3);
        e.dispatchThreads(mtl.Size.of(a.count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// The MMA path in output chunks that fit `part` (8 slices x rows x 16384 floats): slice chains, then their tree.
    fn sliced(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w0: Ref, w1: ?Ref, y: Ref, part: Ref, f32_out: bool, args: RowsArgs) void {
        const glu_on: u32 = @intFromBool(w1 != null);
        const chunk: u32 = if (w1 != null) 8192 else 16384;
        const tile: u32 = if (w1 != null) 32 else 64;
        const ysize: usize = if (f32_out) 4 else 2;
        var c0: u32 = 0;
        while (c0 < args.N) : (c0 += chunk) {
            var a = args;
            a.N = @min(chunk, args.N - c0);
            const woff = @as(usize, c0) * a.w_stride * 2;
            e.setPipeline(k.slice_mma);
            bind(e, .{ x, w0.at(woff), (w1 orelse w0).at(woff), part });
            e.setValue(a, 4);
            e.setValue(glu_on, 5);
            e.dispatchGroups(mtl.Size.of(8, a.N / tile, (a.rows + 31) / 32), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(if (f32_out) k.slice_out_f32 else k.slice_out_bf16);
            bind(e, .{ part, y.at(c0 * ysize) });
            e.setValue(a, 2);
            e.setValue(glu_on, 3);
            e.dispatchThreads(mtl.Size.of(a.N, a.rows, 1), mtl.Size.of(64, 4, 1));
            if (c0 + chunk < args.N) e.barrier();
        }
    }

    /// dst = `src` [N, K] with row blocks interleaved by slice, the layout the row kernels read whole cache lines from.
    pub fn interleaved(k: *const Kernels, e: mtl.ComputeEncoder, src: Ref, dst: Ref, N: u32, K: u32) void {
        e.setPipeline(k.interleave);
        bind(e, .{ src, dst });
        e.setValue([2]u32{ K, N }, 2);
        e.dispatchThreads(mtl.Size.of(K / 8, N, 1), mtl.Size.of(64, 1, 1));
    }

    /// Residual add, attention residual over the round's block entries, then a KimiRMSNorm: one row a threadgroup.
    pub fn resNorm(k: *const Kernels, e: mtl.ComputeEncoder, p: Ref, delta: Ref, blocks: Ref, w_norm: Ref, w_proj: Ref, w_out: Ref, out: Ref, a: ResArgs) void {
        k.resNorm2(e, p, delta, delta, blocks, w_norm, w_proj, w_out, out, a);
    }

    pub fn resNorm2(k: *const Kernels, e: mtl.ComputeEncoder, p: Ref, delta: Ref, delta2: Ref, blocks: Ref, w_norm: Ref, w_proj: Ref, w_out: Ref, out: Ref, a: ResArgs) void {
        e.setPipeline(k.res_norm);
        bind(e, .{ p, delta, blocks, w_norm, w_proj, w_out, out });
        e.setValue(a, 7);
        e.setBuffer(delta2.buf, delta2.off, 8);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn combineNorm(k: *const Kernels, e: mtl.ComputeEncoder, out: Ref, where: Ref, weights: Ref, ids: Ref, w_norm: Ref, ynorm: Ref, rows_n: u32, a: CombineNormArgs) void {
        e.setPipeline(k.xp_combine_norm);
        bind(e, .{ out, where, weights, ids, w_norm, ynorm });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn rmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, rows_n: u32, a: NormArgs) void {
        e.setPipeline(k.rms_norm);
        bind(e, .{ x, w, y });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// out = bf16(a + b) over `count` values (a multiple of 4).
    pub fn add(k: *const Kernels, e: mtl.ComputeEncoder, a_ref: Ref, b_ref: Ref, out: Ref, count: u32) void {
        e.setPipeline(k.add2);
        bind(e, .{ a_ref, b_ref, out });
        e.setValue(count / 4, 3);
        e.dispatchThreads(mtl.Size.of(count / 4, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn embedRows(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, table: Ref, out: Ref, rows_n: u32, D: u32) void {
        e.setPipeline(k.embed);
        bind(e, .{ ids, table, out });
        e.setValue(D, 3);
        e.dispatchThreads(mtl.Size.of(D / 4, rows_n, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn routeTopk(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, ids: Ref, weights: Ref, rows_n: u32, a: RouteArgs) void {
        e.setPipeline(k.router);
        bind(e, .{ logits, bias, ids, weights });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn greedy(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, out: Ref, rows_n: u32, V: u32) void {
        e.setPipeline(k.argmax);
        bind(e, .{ logits, out });
        e.setValue(V, 2);
        e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Group a round's (row, rank) pairs by local expert; slots and pair positions stay on the GPU.
    pub fn plan(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, slots: Ref, nslots: Ref, pairs: Ref, where: Ref, a: PlanArgs) void {
        e.setPipeline(k.route_plan);
        bind(e, .{ ids, slots, nslots, pairs, where });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    /// Every slot's expert on its pairs: gate|up with SiTU (`down` false) or down; `max_slots` bounds the grid.
    pub fn experts(k: *const Kernels, e: mtl.ComputeEncoder, down: bool, x: Ref, table: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, many: bool, max_slots: u32, a: XpArgs) void {
        e.setPipeline(if (down) k.xp_down[@intFromBool(many)] else k.xp_up[@intFromBool(many)]);
        bind(e, .{ x, table, slots, nslots, pairs, out });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.N / 32, max_slots, 1), mtl.Size.of(256, 1, 1));
    }

    /// The routed sum in the cluster's order: a node's aligned groups [group0, group0 + ngroups) as their subtree.
    pub fn combine(k: *const Kernels, e: mtl.ComputeEncoder, out: Ref, where: Ref, weights: Ref, y: Ref, ids: Ref, rows_n: u32, f32_out: bool, per_group: u32, group0: u32, ngroups: u32, a: XpArgs) void {
        e.setPipeline(if (f32_out) k.xp_combine_f32 else k.xp_combine);
        bind(e, .{ out, where, weights, y, ids });
        e.setValue(a, 5);
        e.setValue([3]u32{ per_group, group0, ngroups }, 6);
        e.dispatchThreads(mtl.Size.of(a.N, rows_n, 1), mtl.Size.of(256, 1, 1));
    }

    /// KDA over a round: a threadgroup per (local head, segment), rows in order inside.
    pub fn kdaRound(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, nseg: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
        e.setPipeline(k.kda);
        bind(e, .{ proj, f, braw, g2, y, segs });
        e.setValue(s, 6);
        e.setValue(w, 7);
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(a.heads, nseg, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaCache(k: *const Kernels, e: mtl.ComputeEncoder, kv: Ref, w: Ref, rows_ref: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_cache);
        bind(e, .{ kv, w, rows_ref });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaQlat(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, kvb: Ref, qlat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_qlat);
        bind(e, .{ q, kvb, qlat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(2, a.heads, 1), mtl.Size.of(256, 1, 1));
    }

    /// Up to 32 heads a threadgroup (a simdgroup each) share each staged key tile: a TP-4 node reads a row's keys once.
    pub fn mlaAttend(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, rows_ref: Ref, partial: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_attend);
        bind(e, .{ q, qlat, rows_ref, partial });
        e.setValue(a, 4);
        const fit: u32 = @intCast(@min(32, k.mla_attend.maxThreads() / 32));
        const groups = (a.heads + fit - 1) / fit;
        const per = (a.heads + groups - 1) / groups;
        e.dispatchGroups(mtl.Size.of(groups, mla_splits, a.rows), mtl.Size.of(32 * per, 1, 1));
    }

    pub fn mlaMerge(k: *const Kernels, e: mtl.ComputeEncoder, partial: Ref, rows_ref: Ref, olat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_merge);
        bind(e, .{ partial, rows_ref, olat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn mlaUv(k: *const Kernels, e: mtl.ComputeEncoder, olat: Ref, kvb: Ref, gate: Ref, y: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_uv);
        bind(e, .{ olat, kvb, gate, y });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(128 / 4, a.heads, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn dsaIndexKey(k: *const Kernels, e: mtl.ComputeEncoder, idx_k: Ref, w: Ref, b: Ref, rows_ref: Ref, a: DsaArgs) void {
        e.setPipeline(k.dsa_index_key);
        bind(e, .{ idx_k, w, b, rows_ref });
        e.setValue(a, 4);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn dsaScores(k: *const Kernels, e: mtl.ComputeEncoder, idx_q: Ref, idx_w: Ref, rows_ref: Ref, score: Ref, max_pos: u32, a: DsaArgs) void {
        e.setPipeline(k.dsa_scores_block);
        bind(e, .{ idx_q, idx_w, rows_ref, score });
        e.setValue(a, 4);
        const blocks = (max_pos + 1 + 255) / 256;
        e.dispatchGroups(mtl.Size.of(blocks, a.rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn dsaTopk(k: *const Kernels, e: mtl.ComputeEncoder, score: Ref, rows_ref: Ref, list: Ref, a: DsaArgs) void {
        e.setPipeline(k.dsa_topk);
        bind(e, .{ score, rows_ref, list });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn mlaAttendSparse(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, rows_ref: Ref, key_list: Ref, partial: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_attend_sparse);
        bind(e, .{ q, qlat, rows_ref, key_list, partial });
        e.setValue(a, 5);
        const fit: u32 = @intCast(@min(32, k.mla_attend_sparse.maxThreads() / 32));
        const groups = (a.heads + fit - 1) / fit;
        const per = (a.heads + groups - 1) / groups;
        e.dispatchGroups(mtl.Size.of(groups, mla_splits, a.rows), mtl.Size.of(32 * per, 1, 1));
    }

    pub fn mlaMergeSparse(k: *const Kernels, e: mtl.ComputeEncoder, partial: Ref, rows_ref: Ref, olat: Ref, a: MlaArgs) void {
        e.setPipeline(k.mla_merge_sparse);
        bind(e, .{ partial, rows_ref, olat });
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    /// Synthetic values (test data): kind fill_w/fill_one into bf16 or f32, fill_u8/fill_e8 into bytes.
    pub fn fill(k: *const Kernels, e: mtl.ComputeEncoder, out: Ref, dtype: enum { bf16, f32, u8 }, a: FillArgs) void {
        e.setPipeline(switch (dtype) {
            .bf16 => k.fill_bf16,
            .f32 => k.fill_f32,
            .u8 => k.fill_u8,
        });
        e.setBuffer(out.buf, out.off, 0);
        e.setValue(a, 1);
        e.dispatchThreads(mtl.Size.of(a.count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn dequant(k: *const Kernels, e: mtl.ComputeEncoder, packed_ref: Ref, scales: Ref, out: Ref, N: u32, K: u32) void {
        e.setPipeline(k.fp4_dequant);
        bind(e, .{ packed_ref, scales, out });
        e.setValue(K, 3);
        e.dispatchThreads(mtl.Size.of(K / 2, N, 1), mtl.Size.of(256, 1, 1));
    }
};

fn bind(e: mtl.ComputeEncoder, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

/// A buffer's GPU address plus a byte offset, for the argument structs that carry pointers.
pub fn addr(r: Ref) u64 {
    return r.buf.gpuAddress() + r.off;
}
