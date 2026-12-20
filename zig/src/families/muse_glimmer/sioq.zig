//! Metal SiOQ v0.9.8 runtime dispatcher (`HI6_LUT64` + `HSQ4_GAUSS_G16`) for Muse Glimmer 1.5.
//! Supports Metal 4.1 NAX prefill (M >= 9), Metal 3.2 simdgroup_matrix tiled prefill (M >= 9),
//! and exact 0-ULP decode/fallback (M = 1..8, chunked).
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("kernels.zig");
const sioq_w = @import("sioq_weights.zig");

pub const Ref = kernels.Ref;
pub const SioqMat = sioq_w.SioqMat;

pub const GemmArgs = extern struct {
    M: u32,
    N: u32,
    K: u32,
    rate_q4: u32 = 0,
};

pub const QuantArgs = extern struct {
    M: u32,
    K: u32,
    x_stride: u32,
    flags: u32, // bit 0: use_rot, bit 1: blk128
};

pub const CastArgs = extern struct {
    M: u32,
    N: u32,
    y_stride: u32,
    pad: u32 = 0,
};

pub const Hsq4Args = extern struct {
    M: u32,
    N: u32,
    K: u32,
    blk128: u32,
};

pub const DequantArgs = extern struct {
    row0: u32,
    want_rows: u32,
    total_N: u32,
    K: u32,
    use_rot: u32,
};

pub const QuantBatchArgs = extern struct {
    M: u32,
    K: u32,
    x_stride: u32,
    n_targets: u32,
    flags: [4]u32,
    act_i8_off: [4]u32,
    act_sc_off: [4]u32,
};

pub const GemmBf16Args = extern struct {
    M: u32,
    N: u32,
    K: u32,
    y_stride: u32,
};

pub const QkvgArgs = extern struct {
    M: u32,
    K: u32,
    kind: [4]u32,
    blk128: [4]u32,
    N: [4]u32,
    y_stride: [4]u32,
    act_i8_off: [4]u32,
    act_sc_off: [4]u32,
    tg_end: [4]u32,
};

pub const KvgPrefillArgs = extern struct {
    M: u32,
    K: u32,
    N: [3]u32,
    y_stride: [3]u32,
    act_i8_off: [3]u32,
    act_sc_off: [3]u32,
    tg_end: [3]u32,
};

pub const GuSwigluArgs = extern struct {
    M: u32,
    N: u32,
    K: u32,
    y_stride: u32,
    g_act_i8_off: u32,
    g_act_sc_off: u32,
    u_act_i8_off: u32,
    u_act_sc_off: u32,
};

fn readFuseEnv() bool {
    const raw = std.c.getenv("TF_MG_SIOQ_FUSE") orelse return true;
    const s = std.mem.span(raw);
    if (s.len == 0) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")) return false;
    return true;
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub const Pipelines = struct {
    quant: mtl.Pipeline,
    cast_bf16: mtl.Pipeline,
    hi6_decode: mtl.Pipeline,
    hi6_prefill: ?mtl.Pipeline = null,
    hi6_prefill_simd: mtl.Pipeline,
    hsq4_decode: mtl.Pipeline,
    hsq4_prefill_rot: ?mtl.Pipeline = null,
    hsq4_prefill_blk128: ?mtl.Pipeline = null,
    hi6_dequant_bf16: mtl.Pipeline,
    hsq4_dequant_bf16: mtl.Pipeline,
    hsq4_prefill_rot_simd: mtl.Pipeline,
    hsq4_prefill_blk128_simd: mtl.Pipeline,
    // Fused Lane 2 pipelines (QKVG + gate_up SwiGLU + batched single-pass quant)
    quant_batch: mtl.Pipeline,
    qkvg_decode_bf16: mtl.Pipeline,
    hi6_prefill_bf16: ?mtl.Pipeline = null,
    hi6_prefill_simd_bf16: mtl.Pipeline,
    kvg_prefill_rot_nax: ?mtl.Pipeline = null,
    kvg_prefill_blk128_nax: ?mtl.Pipeline = null,
    kvg_prefill_rot_simd: mtl.Pipeline,
    kvg_prefill_blk128_simd: mtl.Pipeline,
    gu_swiglu_decode: mtl.Pipeline,
    gu_swiglu_prefill_rot_nax: ?mtl.Pipeline = null,
    gu_swiglu_prefill_blk128_nax: ?mtl.Pipeline = null,
    gu_swiglu_prefill_rot_simd: mtl.Pipeline,
    gu_swiglu_prefill_blk128_simd: mtl.Pipeline,

    pub fn init(dev: mtl.Device, lib: mtl.Library) !Pipelines {
        const use_nax = dev.tensorUnits();
        return .{
            .quant = try mtl.Pipeline.init(dev, lib, "mg_sioq_bf16_fwht_quant_i8", false),
            .cast_bf16 = try mtl.Pipeline.init(dev, lib, "mg_sioq_f32_to_bf16", false),
            .hi6_decode = try mtl.Pipeline.init(dev, lib, "k_sioq_hi6_lut64_decode", false),
            .hi6_prefill = if (use_nax) mtl.Pipeline.init(dev, lib, "k_sioq_hi6_lut64_prefill", false) catch null else null,
            .hi6_prefill_simd = try mtl.Pipeline.init(dev, lib, "mg_sioq_hi6_lut64_prefill_simd", false),
            .hsq4_decode = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_decode", false),
            .hsq4_prefill_rot = if (use_nax) mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_prefill_rot", false) catch null else null,
            .hsq4_prefill_blk128 = if (use_nax) mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_prefill_blk128", false) catch null else null,
            .hi6_dequant_bf16 = try mtl.Pipeline.init(dev, lib, "mg_sioq_hi6_lut64_dequant_bf16", false),
            .hsq4_dequant_bf16 = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_dequant_bf16", false),
            .hsq4_prefill_rot_simd = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_prefill_rot_simd", false),
            .hsq4_prefill_blk128_simd = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_prefill_blk128_simd", false),
            .quant_batch = try mtl.Pipeline.init(dev, lib, "mg_sioq_quant_batch", false),
            .qkvg_decode_bf16 = try mtl.Pipeline.init(dev, lib, "mg_sioq_qkvg_decode_bf16", false),
            .hi6_prefill_bf16 = if (use_nax) mtl.Pipeline.init(dev, lib, "mg_sioq_hi6_lut64_prefill_bf16", false) catch null else null,
            .hi6_prefill_simd_bf16 = try mtl.Pipeline.init(dev, lib, "mg_sioq_hi6_lut64_prefill_simd_bf16", false),
            .kvg_prefill_rot_nax = if (use_nax) mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_kvg_prefill_rot_nax", false) catch null else null,
            .kvg_prefill_blk128_nax = if (use_nax) mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_kvg_prefill_blk128_nax", false) catch null else null,
            .kvg_prefill_rot_simd = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_kvg_prefill_rot_simd", false),
            .kvg_prefill_blk128_simd = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_kvg_prefill_blk128_simd", false),
            .gu_swiglu_decode = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_gu_swiglu_decode", false),
            .gu_swiglu_prefill_rot_nax = if (use_nax) mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_gu_swiglu_prefill_rot_nax", false) catch null else null,
            .gu_swiglu_prefill_blk128_nax = if (use_nax) mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_gu_swiglu_prefill_blk128_nax", false) catch null else null,
            .gu_swiglu_prefill_rot_simd = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_gu_swiglu_prefill_rot_simd", false),
            .gu_swiglu_prefill_blk128_simd = try mtl.Pipeline.init(dev, lib, "mg_sioq_hsq4_g16_gu_swiglu_prefill_blk128_simd", false),
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.gu_swiglu_prefill_blk128_simd.deinit();
        p.gu_swiglu_prefill_rot_simd.deinit();
        if (p.gu_swiglu_prefill_blk128_nax) |x| x.deinit();
        if (p.gu_swiglu_prefill_rot_nax) |x| x.deinit();
        p.gu_swiglu_decode.deinit();
        p.kvg_prefill_blk128_simd.deinit();
        p.kvg_prefill_rot_simd.deinit();
        if (p.kvg_prefill_blk128_nax) |x| x.deinit();
        if (p.kvg_prefill_rot_nax) |x| x.deinit();
        p.hi6_prefill_simd_bf16.deinit();
        if (p.hi6_prefill_bf16) |x| x.deinit();
        p.qkvg_decode_bf16.deinit();
        p.quant_batch.deinit();
        p.hsq4_dequant_bf16.deinit();
        p.hi6_dequant_bf16.deinit();
        p.quant.deinit();
        p.cast_bf16.deinit();
        p.hi6_decode.deinit();
        if (p.hi6_prefill) |x| x.deinit();
        p.hi6_prefill_simd.deinit();
        p.hsq4_decode.deinit();
        if (p.hsq4_prefill_rot) |x| x.deinit();
        if (p.hsq4_prefill_blk128) |x| x.deinit();
        p.hsq4_prefill_rot_simd.deinit();
        p.hsq4_prefill_blk128_simd.deinit();
    }

    /// Dequantizes rows `[row0 .. row0 + want_rows, K]` of a `HI6_LUT64` or `HSQ4_GAUSS_G16` tensor into BF16.
    pub fn encodeDequantRowsBf16(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        mat: SioqMat,
        dummy_rot: mtl.Buffer,
        dst_bf16: mtl.Buffer,
        row0: u32,
        want_rows: u32,
    ) void {
        std.debug.assert(want_rows > 0 and row0 + want_rows <= mat.n and (mat.k & 127) == 0);
        const rot_ref: Ref = if (mat.use_rot) mat.rot_signs.? else .{ .buf = dummy_rot, .off = 0 };
        const pipe = switch (mat.kind) {
            .hi6_lut64 => p.hi6_dequant_bf16,
            .hsq4_gauss_g16 => p.hsq4_dequant_bf16,
        };
        e.setPipeline(pipe);
        e.setBuffer(mat.codes.buf, mat.codes.off, 0);
        e.setBuffer(mat.scales.buf, mat.scales.off, 1);
        e.setBuffer(rot_ref.buf, rot_ref.off, 2);
        e.setBuffer(dst_bf16, 0, 3);
        e.setValue(DequantArgs{
            .row0 = row0,
            .want_rows = want_rows,
            .total_N = mat.n,
            .K = mat.k,
            .use_rot = @intFromBool(mat.use_rot),
        }, 4);
        e.dispatchGroups(mtl.Size.of(want_rows, 1, 1), mtl.Size.of(128, 1, 1));
    }
};

pub fn outF32Bytes(max_rows: u32, max_layer_n: u32, max_logit_rows: u32, vocab: u32) u64 {
    return @max(@as(u64, max_rows) * max_layer_n, @as(u64, max_logit_rows) * vocab) * 4;
}

fn actI8BufBytes(max_rows: u32, max_k: u32) u64 {
    const r: u64 = max_rows;
    const k: u64 = max_k;
    const fuse_k: u64 = @min(k, 8192);
    return r * @max(k, 4 * fuse_k);
}

fn actScalesBufBytes(max_rows: u32, max_k: u32) u64 {
    const r: u64 = max_rows;
    const nb_single: u64 = @max(@as(u64, 1), @as(u64, max_k) >> 7);
    const nb_fuse: u64 = @max(@as(u64, 1), @min(@as(u64, max_k), 8192) >> 7);
    return r * @max(nb_single, 4 * nb_fuse) * 4;
}

pub fn scratchBytes(max_rows: u32, max_k: u32, max_layer_n: u32, max_logit_rows: u32, vocab: u32) u64 {
    return actI8BufBytes(max_rows, max_k) + actScalesBufBytes(max_rows, max_k) + outF32Bytes(max_rows, max_layer_n, max_logit_rows, vocab);
}

pub const Gpu = struct {
    pipes: Pipelines,
    act_i8: mtl.Buffer,
    act_scales: mtl.Buffer,
    out_f32: mtl.Buffer,
    act_i8_bytes: usize,
    act_scales_bytes: usize,
    max_rows: u32,
    max_k: u32,
    max_out_elems: usize,
    fuse_enabled: bool = true,
    /// Dummy 16-byte buffer bound when `use_rot == false` so buffer slot 1 is always non-null.
    dummy_rot: mtl.Buffer,

    pub fn init(dev: mtl.Device, lib: mtl.Library, max_rows: u32, max_k: u32, max_layer_n: u32, max_logit_rows: u32, vocab: u32) !Gpu {
        if (max_rows == 0 or max_k == 0 or max_layer_n == 0) return error.InvalidSioqScratch;
        var pipes = try Pipelines.init(dev, lib);
        errdefer pipes.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const max_out_elems: usize = @max(@as(usize, max_rows) * max_layer_n, @as(usize, max_logit_rows) * vocab);
        const i8_bytes: usize = @intCast(actI8BufBytes(max_rows, max_k));
        const sc_bytes: usize = @intCast(actScalesBufBytes(max_rows, max_k));
        const act_i8 = try dev.buffer(i8_bytes, opts);
        errdefer act_i8.deinit();
        const act_scales = try dev.buffer(sc_bytes, opts);
        errdefer act_scales.deinit();
        const out_f32 = try dev.buffer(max_out_elems * 4, opts);
        errdefer out_f32.deinit();
        const dummy_rot = try dev.buffer(16, opts);
        errdefer dummy_rot.deinit();
        @memset(dummy_rot.contents()[0..16], 0);
        return .{
            .pipes = pipes,
            .act_i8 = act_i8,
            .act_scales = act_scales,
            .out_f32 = out_f32,
            .act_i8_bytes = i8_bytes,
            .act_scales_bytes = sc_bytes,
            .max_rows = max_rows,
            .max_k = max_k,
            .max_out_elems = max_out_elems,
            .fuse_enabled = readFuseEnv(),
            .dummy_rot = dummy_rot,
        };
    }

    pub fn deinit(g: *Gpu) void {
        g.dummy_rot.deinit();
        g.out_f32.deinit();
        g.act_scales.deinit();
        g.act_i8.deinit();
        g.pipes.deinit();
    }

    pub fn appendBuffers(g: *const Gpu, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        try out.append(a, g.act_i8);
        try out.append(a, g.act_scales);
        try out.append(a, g.out_f32);
        try out.append(a, g.dummy_rot);
    }

    /// Encodes one SiOQ v0.9.8 dense projection `y[rows, N] = x[rows, K] @ W[N, K]^T`.
    /// Callers must serialize concurrent encoders between dependent projections (we barrier internally).
    pub fn encodeSioq(
        g: *const Gpu,
        e: mtl.ComputeEncoder,
        mat: SioqMat,
        x: Ref,
        y: Ref,
        f32_out: bool,
        a: kernels.DenseArgs,
    ) void {
        const M = a.rows;
        const N = mat.n;
        const K = mat.k;
        std.debug.assert(M > 0 and M <= g.max_rows and K <= g.max_k);
        std.debug.assert((f32_out and a.y_stride == N) or (@as(usize, M) * N <= g.max_out_elems));
        std.debug.assert((K & 127) == 0);

        const is_blk128 = mat.blk128;
        const use_rot = mat.use_rot;
        const rot_ref: Ref = if (use_rot) mat.rot_signs.? else .{ .buf = g.dummy_rot, .off = 0 };
        const q_flags: u32 = (@as(u32, @intFromBool(use_rot)) << 0) | (@as(u32, @intFromBool(is_blk128)) << 1);

        // 1. Quantize BF16 activation -> act_i8 + act_scales
        e.setPipeline(g.pipes.quant);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(rot_ref.buf, rot_ref.off, 1);
        e.setBuffer(g.act_i8, 0, 2);
        e.setBuffer(g.act_scales, 0, 3);
        e.setValue(QuantArgs{ .M = M, .K = K, .x_stride = a.x_stride, .flags = q_flags }, 4);
        e.dispatchGroups(mtl.Size.of(M, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();

        const direct_f32 = f32_out and (a.y_stride == N);
        const dst_buf = if (direct_f32) y.buf else g.out_f32;
        const dst_off = if (direct_f32) y.off else 0;

        // 2. Dispatch HI6_LUT64 or HSQ4_GAUSS_G16 (NAX prefill or Metal 3.2 SIMD prefill for M >= 9, else <=8-row decode chunks).
        switch (mat.kind) {
            .hi6_lut64 => {
                if (M >= 9) {
                    if (g.pipes.hi6_prefill) |p| {
                        e.setPipeline(p);
                        e.setBuffer(g.act_i8, 0, 0);
                        e.setBuffer(g.act_scales, 0, 1);
                        e.setBuffer(mat.codes.buf, mat.codes.off, 2);
                        e.setBuffer(mat.scales.buf, mat.scales.off, 3);
                        e.setBuffer(dst_buf, dst_off, 4);
                        e.setValue(GemmArgs{ .M = M, .N = N, .K = K }, 5);
                        e.dispatchGroups(mtl.Size.of(ceilDiv(N, 64), ceilDiv(M, 64), 1), mtl.Size.of(128, 1, 1));
                    } else {
                        e.setPipeline(g.pipes.hi6_prefill_simd);
                        e.setBuffer(g.act_i8, 0, 0);
                        e.setBuffer(g.act_scales, 0, 1);
                        e.setBuffer(mat.codes.buf, mat.codes.off, 2);
                        e.setBuffer(mat.scales.buf, mat.scales.off, 3);
                        e.setBuffer(dst_buf, dst_off, 4);
                        e.setValue(GemmArgs{ .M = M, .N = N, .K = K }, 5);
                        e.dispatchGroups(mtl.Size.of(ceilDiv(N, 64), ceilDiv(M, 32), 1), mtl.Size.of(128, 1, 1));
                    }
                } else {
                    g.encodeHi6DecodeChunked(e, mat, dst_buf, dst_off, M, N, K);
                }
            },
            .hsq4_gauss_g16 => {
                const pre_p = if (is_blk128) g.pipes.hsq4_prefill_blk128 else g.pipes.hsq4_prefill_rot;
                if (M >= 9) {
                    if (pre_p) |p| {
                        e.setPipeline(p);
                        e.setBuffer(g.act_i8, 0, 0);
                        e.setBuffer(g.act_scales, 0, 1);
                        e.setBuffer(mat.codes.buf, mat.codes.off, 2);
                        e.setBuffer(mat.scales.buf, mat.scales.off, 3);
                        e.setBuffer(dst_buf, dst_off, 4);
                        e.setValue(Hsq4Args{ .M = M, .N = N, .K = K, .blk128 = @intFromBool(is_blk128) }, 5);
                        e.dispatchGroups(mtl.Size.of(ceilDiv(N, 64), ceilDiv(M, 64), 1), mtl.Size.of(128, 1, 1));
                    } else {
                        const simd_p = if (is_blk128) g.pipes.hsq4_prefill_blk128_simd else g.pipes.hsq4_prefill_rot_simd;
                        e.setPipeline(simd_p);
                        e.setBuffer(g.act_i8, 0, 0);
                        e.setBuffer(g.act_scales, 0, 1);
                        e.setBuffer(mat.codes.buf, mat.codes.off, 2);
                        e.setBuffer(mat.scales.buf, mat.scales.off, 3);
                        e.setBuffer(dst_buf, dst_off, 4);
                        e.setValue(Hsq4Args{ .M = M, .N = N, .K = K, .blk128 = @intFromBool(is_blk128) }, 5);
                        e.dispatchGroups(mtl.Size.of(ceilDiv(N, 64), ceilDiv(M, 32), 1), mtl.Size.of(128, 1, 1));
                    }
                } else {
                    g.encodeHsq4DecodeChunked(e, mat, dst_buf, dst_off, M, N, K, is_blk128);
                }
            },
        }

        // 3. Cast FP32 -> BF16 when not writing FP32 directly (`f32_out` requires `y_stride == N`).
        if (!direct_f32) {
            std.debug.assert(!f32_out);
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(g.pipes.cast_bf16);
            e.setBuffer(g.out_f32, 0, 0);
            e.setBuffer(y.buf, y.off, 1);
            e.setValue(CastArgs{ .M = M, .N = N, .y_stride = a.y_stride }, 2);
            e.dispatchGroups(mtl.Size.of(ceilDiv(N, 256), M, 1), mtl.Size.of(256, 1, 1));
        }
    }

    fn encodeHi6DecodeChunked(
        g: *const Gpu,
        e: mtl.ComputeEncoder,
        mat: SioqMat,
        dst_buf: mtl.Buffer,
        dst_off: usize,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        const nb = K >> 7;
        e.setPipeline(g.pipes.hi6_decode);
        var m0: u32 = 0;
        while (m0 < M) : (m0 += 8) {
            const mc: u32 = @min(8, M - m0);
            e.setBuffer(g.act_i8, @as(usize, m0) * K, 0);
            e.setBuffer(g.act_scales, @as(usize, m0) * nb * 4, 1);
            e.setBuffer(mat.codes.buf, mat.codes.off, 2);
            e.setBuffer(mat.scales.buf, mat.scales.off, 3);
            e.setBuffer(dst_buf, dst_off + @as(usize, m0) * N * 4, 4);
            e.setValue(GemmArgs{ .M = mc, .N = N, .K = K }, 5);
            e.dispatchGroups(mtl.Size.of(ceilDiv(N, 8), 1, 1), mtl.Size.of(128, 1, 1));
        }
    }

    fn encodeHsq4DecodeChunked(
        g: *const Gpu,
        e: mtl.ComputeEncoder,
        mat: SioqMat,
        dst_buf: mtl.Buffer,
        dst_off: usize,
        M: u32,
        N: u32,
        K: u32,
        is_blk128: bool,
    ) void {
        const sc_stride: usize = if (is_blk128) @as(usize, K >> 7) * 4 else 4;
        e.setPipeline(g.pipes.hsq4_decode);
        var m0: u32 = 0;
        while (m0 < M) : (m0 += 8) {
            const mc: u32 = @min(8, M - m0);
            e.setBuffer(g.act_i8, @as(usize, m0) * K, 0);
            e.setBuffer(g.act_scales, @as(usize, m0) * sc_stride, 1);
            e.setBuffer(mat.codes.buf, mat.codes.off, 2);
            e.setBuffer(mat.scales.buf, mat.scales.off, 3);
            e.setBuffer(dst_buf, dst_off + @as(usize, m0) * N * 4, 4);
            e.setValue(Hsq4Args{ .M = mc, .N = N, .K = K, .blk128 = @intFromBool(is_blk128) }, 5);
            e.dispatchGroups(mtl.Size.of(ceilDiv(N, 8), 1, 1), mtl.Size.of(128, 1, 1));
        }
    }

    fn sameQuantInput(a: SioqMat, b: SioqMat) bool {
        if (a.blk128 != b.blk128 or a.use_rot != b.use_rot) return false;
        if (!a.use_rot) return true;
        return a.rot_seed_right == b.rot_seed_right;
    }

    fn planQuantSlots(mats: []const SioqMat, rows: u32, k: u32) struct { args: QuantBatchArgs, rots: [4]Ref } {
        const nb: u32 = k >> 7;
        const i8_stride: u32 = rows * k;
        var args = QuantBatchArgs{
            .M = rows,
            .K = k,
            .x_stride = k,
            .n_targets = @intCast(mats.len),
            .flags = @splat(0),
            .act_i8_off = @splat(0),
            .act_sc_off = @splat(0),
        };
        var rots: [4]Ref = undefined;
        var cur_i8: u32 = 0;
        var cur_sc: u32 = 0;
        for (mats, 0..) |m, ti| {
            var dup: ?usize = null;
            for (0..ti) |j| {
                if (sameQuantInput(mats[j], m)) {
                    dup = j;
                    break;
                }
            }
            if (dup) |j| {
                args.flags[ti] = (@as(u32, @intFromBool(m.use_rot)) << 0) | (@as(u32, @intFromBool(m.blk128)) << 1) | 4;
                args.act_i8_off[ti] = args.act_i8_off[j];
                args.act_sc_off[ti] = args.act_sc_off[j];
            } else {
                const sc_stride: u32 = if (m.blk128) rows * nb * 4 else rows * 4;
                args.flags[ti] = (@as(u32, @intFromBool(m.use_rot)) << 0) | (@as(u32, @intFromBool(m.blk128)) << 1);
                args.act_i8_off[ti] = cur_i8;
                args.act_sc_off[ti] = cur_sc;
                cur_i8 += i8_stride;
                cur_sc += sc_stride;
            }
            rots[ti] = if (m.use_rot) m.rot_signs.? else .{ .buf = undefined, .off = 0 };
        }
        return .{ .args = args, .rots = rots };
    }

    pub fn canFuseQkvg(g: *const Gpu, rows: u32, k: u32) bool {
        if (!g.fuse_enabled) return false;
        if (rows == 0 or rows > g.max_rows or k == 0 or (k & 127) != 0) return false;
        const need_i8: usize = 4 * @as(usize, rows) * k;
        const need_sc: usize = 4 * @as(usize, rows) * (k >> 7) * 4;
        return need_i8 <= g.act_i8_bytes and need_sc <= g.act_scales_bytes;
    }

    pub fn canFuseGateUp(g: *const Gpu, mg_mat: SioqMat, mu_mat: SioqMat, rows: u32, k: u32, n: u32) bool {
        if (!g.fuse_enabled) return false;
        if (mg_mat.kind != .hsq4_gauss_g16 or mu_mat.kind != .hsq4_gauss_g16) return false;
        if (mg_mat.blk128 != mu_mat.blk128) return false;
        if (mg_mat.k != k or mu_mat.k != k or mg_mat.n != n or mu_mat.n != n) return false;
        if (rows == 0 or rows > g.max_rows or k == 0 or (k & 127) != 0) return false;
        const need_i8: usize = 2 * @as(usize, rows) * k;
        const need_sc: usize = 2 * @as(usize, rows) * (k >> 7) * 4;
        return need_i8 <= g.act_i8_bytes and need_sc <= g.act_scales_bytes;
    }

    /// Encodes fused Q, K, V, Gate projections with 1x batched single-pass quant and direct BF16 outputs.
    /// Decode (M <= 8): 1 quant + 1 barrier + 1 unified QKVG kernel.
    /// Prefill (M >= 9): 1 quant + 1 barrier + concurrent direct-BF16 HI6(Q) + batched HSQ4(K,V,G).
    pub fn encodeQkvg(
        g: *const Gpu,
        e: mtl.ComputeEncoder,
        q_mat: SioqMat,
        k_mat: SioqMat,
        v_mat: SioqMat,
        g_mat: SioqMat,
        x: Ref,
        y_q: Ref,
        y_k: Ref,
        y_v: Ref,
        y_g: Ref,
        rows: u32,
        k: u32,
        x_stride: u32,
        q_stride: u32,
        k_stride: u32,
        v_stride: u32,
        g_stride: u32,
    ) void {
        const mats = [_]SioqMat{ q_mat, k_mat, v_mat, g_mat };
        std.debug.assert(g.canFuseQkvg(rows, k));
        std.debug.assert(q_mat.k == k and k_mat.k == k and v_mat.k == k and g_mat.k == k);

        var plan = planQuantSlots(&mats, rows, k);
        plan.args.x_stride = x_stride;
        for (0..4) |ti| {
            if (!mats[ti].use_rot) plan.rots[ti] = .{ .buf = g.dummy_rot, .off = 0 };
        }

        // 1. Batched single-pass quant (1 launch + 1 barrier for all 4 projections)
        e.setPipeline(g.pipes.quant_batch);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(plan.rots[0].buf, plan.rots[0].off, 1);
        e.setBuffer(plan.rots[1].buf, plan.rots[1].off, 2);
        e.setBuffer(plan.rots[2].buf, plan.rots[2].off, 3);
        e.setBuffer(plan.rots[3].buf, plan.rots[3].off, 4);
        e.setBuffer(g.act_i8, 0, 5);
        e.setBuffer(g.act_scales, 0, 6);
        e.setValue(plan.args, 7);
        e.dispatchGroups(mtl.Size.of(rows, 4, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();

        const ys = [_]Ref{ y_q, y_k, y_v, y_g };
        const y_strides = [_]u32{ q_stride, k_stride, v_stride, g_stride };

        if (rows <= 8) {
            var qargs = QkvgArgs{
                .M = rows,
                .K = k,
                .kind = undefined,
                .blk128 = undefined,
                .N = undefined,
                .y_stride = y_strides,
                .act_i8_off = plan.args.act_i8_off,
                .act_sc_off = plan.args.act_sc_off,
                .tg_end = undefined,
            };
            var tg_acc: u32 = 0;
            for (0..4) |i| {
                qargs.kind[i] = @intFromEnum(mats[i].kind);
                qargs.blk128[i] = @intFromBool(mats[i].blk128);
                qargs.N[i] = mats[i].n;
                tg_acc += ceilDiv(mats[i].n, 8);
                qargs.tg_end[i] = tg_acc;
            }
            e.setPipeline(g.pipes.qkvg_decode_bf16);
            e.setBuffer(g.act_i8, 0, 0);
            e.setBuffer(g.act_scales, 0, 1);
            e.setBuffer(q_mat.codes.buf, q_mat.codes.off, 2);
            e.setBuffer(q_mat.scales.buf, q_mat.scales.off, 3);
            e.setBuffer(k_mat.codes.buf, k_mat.codes.off, 4);
            e.setBuffer(k_mat.scales.buf, k_mat.scales.off, 5);
            e.setBuffer(v_mat.codes.buf, v_mat.codes.off, 6);
            e.setBuffer(v_mat.scales.buf, v_mat.scales.off, 7);
            e.setBuffer(g_mat.codes.buf, g_mat.codes.off, 8);
            e.setBuffer(g_mat.scales.buf, g_mat.scales.off, 9);
            e.setBuffer(y_q.buf, y_q.off, 10);
            e.setBuffer(y_k.buf, y_k.off, 11);
            e.setBuffer(y_v.buf, y_v.off, 12);
            e.setBuffer(y_g.buf, y_g.off, 13);
            e.setValue(qargs, 14);
            e.dispatchGroups(mtl.Size.of(tg_acc, 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }

        // Prefill (M >= 9): dispatch HI6(Q) + batched HSQ4(K,V,G) concurrently with ZERO barriers!
        const kvg_same_hsq4 = (k_mat.kind == .hsq4_gauss_g16 and v_mat.kind == .hsq4_gauss_g16 and g_mat.kind == .hsq4_gauss_g16 and
            k_mat.blk128 == v_mat.blk128 and k_mat.blk128 == g_mat.blk128);

        if (q_mat.kind == .hi6_lut64) {
            const p_opt = g.pipes.hi6_prefill_bf16;
            const bm: u32 = if (p_opt != null) 64 else 32;
            const pipe = p_opt orelse g.pipes.hi6_prefill_simd_bf16;
            e.setPipeline(pipe);
            e.setBuffer(g.act_i8, plan.args.act_i8_off[0], 0);
            e.setBuffer(g.act_scales, plan.args.act_sc_off[0], 1);
            e.setBuffer(q_mat.codes.buf, q_mat.codes.off, 2);
            e.setBuffer(q_mat.scales.buf, q_mat.scales.off, 3);
            e.setBuffer(y_q.buf, y_q.off, 4);
            e.setValue(GemmBf16Args{ .M = rows, .N = q_mat.n, .K = k, .y_stride = q_stride }, 5);
            e.dispatchGroups(mtl.Size.of(ceilDiv(q_mat.n, 64), ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
        } else {
            // Uncommon fallback if Q is HSQ4 in a custom checkpoint.
            g.encodePrefillSlotDirectBf16(e, q_mat, plan.args.act_i8_off[0], plan.args.act_sc_off[0], y_q, rows, k, q_stride);
        }

        if (kvg_same_hsq4) {
            const is_blk128 = k_mat.blk128;
            const p_nax = if (is_blk128) g.pipes.kvg_prefill_blk128_nax else g.pipes.kvg_prefill_rot_nax;
            const bm: u32 = if (p_nax != null) 64 else 32;
            const pipe = p_nax orelse (if (is_blk128) g.pipes.kvg_prefill_blk128_simd else g.pipes.kvg_prefill_rot_simd);
            const t0 = ceilDiv(k_mat.n, 64);
            const t1 = t0 + ceilDiv(v_mat.n, 64);
            const t2 = t1 + ceilDiv(g_mat.n, 64);
            const kargs = KvgPrefillArgs{
                .M = rows,
                .K = k,
                .N = .{ k_mat.n, v_mat.n, g_mat.n },
                .y_stride = .{ k_stride, v_stride, g_stride },
                .act_i8_off = .{ plan.args.act_i8_off[1], plan.args.act_i8_off[2], plan.args.act_i8_off[3] },
                .act_sc_off = .{ plan.args.act_sc_off[1], plan.args.act_sc_off[2], plan.args.act_sc_off[3] },
                .tg_end = .{ t0, t1, t2 },
            };
            e.setPipeline(pipe);
            e.setBuffer(g.act_i8, 0, 0);
            e.setBuffer(g.act_scales, 0, 1);
            e.setBuffer(k_mat.codes.buf, k_mat.codes.off, 2);
            e.setBuffer(k_mat.scales.buf, k_mat.scales.off, 3);
            e.setBuffer(v_mat.codes.buf, v_mat.codes.off, 4);
            e.setBuffer(v_mat.scales.buf, v_mat.scales.off, 5);
            e.setBuffer(g_mat.codes.buf, g_mat.codes.off, 6);
            e.setBuffer(g_mat.scales.buf, g_mat.scales.off, 7);
            e.setBuffer(y_k.buf, y_k.off, 8);
            e.setBuffer(y_v.buf, y_v.off, 9);
            e.setBuffer(y_g.buf, y_g.off, 10);
            e.setValue(kargs, 11);
            e.dispatchGroups(mtl.Size.of(t2, ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
        } else {
            for (1..4) |i| {
                g.encodePrefillSlotDirectBf16(e, mats[i], plan.args.act_i8_off[i], plan.args.act_sc_off[i], ys[i], rows, k, y_strides[i]);
            }
        }
    }

    fn encodePrefillSlotDirectBf16(
        g: *const Gpu,
        e: mtl.ComputeEncoder,
        mat: SioqMat,
        i8_off: u32,
        sc_off: u32,
        y: Ref,
        rows: u32,
        k: u32,
        y_stride: u32,
    ) void {
        if (mat.kind == .hi6_lut64) {
            const p_opt = g.pipes.hi6_prefill_bf16;
            const bm: u32 = if (p_opt != null) 64 else 32;
            const pipe = p_opt orelse g.pipes.hi6_prefill_simd_bf16;
            e.setPipeline(pipe);
            e.setBuffer(g.act_i8, i8_off, 0);
            e.setBuffer(g.act_scales, sc_off, 1);
            e.setBuffer(mat.codes.buf, mat.codes.off, 2);
            e.setBuffer(mat.scales.buf, mat.scales.off, 3);
            e.setBuffer(y.buf, y.off, 4);
            e.setValue(GemmBf16Args{ .M = rows, .N = mat.n, .K = k, .y_stride = y_stride }, 5);
            e.dispatchGroups(mtl.Size.of(ceilDiv(mat.n, 64), ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
        } else {
            const p_nax = if (mat.blk128) g.pipes.kvg_prefill_blk128_nax else g.pipes.kvg_prefill_rot_nax;
            const bm: u32 = if (p_nax != null) 64 else 32;
            const pipe = p_nax orelse (if (mat.blk128) g.pipes.kvg_prefill_blk128_simd else g.pipes.kvg_prefill_rot_simd);
            const t = ceilDiv(mat.n, 64);
            const kargs = KvgPrefillArgs{
                .M = rows,
                .K = k,
                .N = .{ mat.n, 0, 0 },
                .y_stride = .{ y_stride, 0, 0 },
                .act_i8_off = .{ i8_off, i8_off, i8_off },
                .act_sc_off = .{ sc_off, sc_off, sc_off },
                .tg_end = .{ t, t, t },
            };
            e.setPipeline(pipe);
            e.setBuffer(g.act_i8, 0, 0);
            e.setBuffer(g.act_scales, 0, 1);
            e.setBuffer(mat.codes.buf, mat.codes.off, 2);
            e.setBuffer(mat.scales.buf, mat.scales.off, 3);
            e.setBuffer(mat.codes.buf, mat.codes.off, 4);
            e.setBuffer(mat.scales.buf, mat.scales.off, 5);
            e.setBuffer(mat.codes.buf, mat.codes.off, 6);
            e.setBuffer(mat.scales.buf, mat.scales.off, 7);
            e.setBuffer(y.buf, y.off, 8);
            e.setBuffer(y.buf, y.off, 9);
            e.setBuffer(y.buf, y.off, 10);
            e.setValue(kargs, 11);
            e.dispatchGroups(mtl.Size.of(t, ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
        }
    }

    /// Encodes fused HSQ4_GAUSS_G16 `act = bf16(silu(bf16(x @ Wg^T)) * bf16(x @ Wu^T))`.
    /// 1 batched single-pass quant + 1 barrier + 1 fused gate_up_swiglu kernel (0-ULP bit-exact).
    pub fn encodeGateUpSwiglu(
        g: *const Gpu,
        e: mtl.ComputeEncoder,
        mg_mat: SioqMat,
        mu_mat: SioqMat,
        x: Ref,
        out_act: Ref,
        rows: u32,
        k: u32,
        n: u32,
        x_stride: u32,
        y_stride: u32,
    ) void {
        std.debug.assert(g.canFuseGateUp(mg_mat, mu_mat, rows, k, n));
        const mats = [_]SioqMat{ mg_mat, mu_mat };
        var plan = planQuantSlots(&mats, rows, k);
        plan.args.x_stride = x_stride;
        for (0..2) |ti| {
            if (!mats[ti].use_rot) plan.rots[ti] = .{ .buf = g.dummy_rot, .off = 0 };
        }
        plan.rots[2] = .{ .buf = g.dummy_rot, .off = 0 };
        plan.rots[3] = .{ .buf = g.dummy_rot, .off = 0 };

        // 1. Batched single-pass quant (1 launch + 1 barrier)
        e.setPipeline(g.pipes.quant_batch);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(plan.rots[0].buf, plan.rots[0].off, 1);
        e.setBuffer(plan.rots[1].buf, plan.rots[1].off, 2);
        e.setBuffer(plan.rots[2].buf, plan.rots[2].off, 3);
        e.setBuffer(plan.rots[3].buf, plan.rots[3].off, 4);
        e.setBuffer(g.act_i8, 0, 5);
        e.setBuffer(g.act_scales, 0, 6);
        e.setValue(plan.args, 7);
        e.dispatchGroups(mtl.Size.of(rows, 2, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();

        const gargs = GuSwigluArgs{
            .M = rows,
            .N = n,
            .K = k,
            .y_stride = y_stride,
            .g_act_i8_off = plan.args.act_i8_off[0],
            .g_act_sc_off = plan.args.act_sc_off[0],
            .u_act_i8_off = plan.args.act_i8_off[1],
            .u_act_sc_off = plan.args.act_sc_off[1],
        };

        if (rows <= 8) {
            const blk128_u32: u32 = @intFromBool(mg_mat.blk128);
            e.setPipeline(g.pipes.gu_swiglu_decode);
            e.setBuffer(g.act_i8, 0, 0);
            e.setBuffer(g.act_scales, 0, 1);
            e.setBuffer(mg_mat.codes.buf, mg_mat.codes.off, 2);
            e.setBuffer(mg_mat.scales.buf, mg_mat.scales.off, 3);
            e.setBuffer(mu_mat.codes.buf, mu_mat.codes.off, 4);
            e.setBuffer(mu_mat.scales.buf, mu_mat.scales.off, 5);
            e.setBuffer(out_act.buf, out_act.off, 6);
            e.setValue(gargs, 7);
            e.setValue(blk128_u32, 8);
            e.dispatchGroups(mtl.Size.of(ceilDiv(n, 8), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }

        const is_blk128 = mg_mat.blk128;
        const p_nax = if (is_blk128) g.pipes.gu_swiglu_prefill_blk128_nax else g.pipes.gu_swiglu_prefill_rot_nax;
        const bm: u32 = if (p_nax != null) 64 else 32;
        const pipe = p_nax orelse (if (is_blk128) g.pipes.gu_swiglu_prefill_blk128_simd else g.pipes.gu_swiglu_prefill_rot_simd);
        e.setPipeline(pipe);
        e.setBuffer(g.act_i8, 0, 0);
        e.setBuffer(g.act_scales, 0, 1);
        e.setBuffer(mg_mat.codes.buf, mg_mat.codes.off, 2);
        e.setBuffer(mg_mat.scales.buf, mg_mat.scales.off, 3);
        e.setBuffer(mu_mat.codes.buf, mu_mat.codes.off, 4);
        e.setBuffer(mu_mat.scales.buf, mu_mat.scales.off, 5);
        e.setBuffer(out_act.buf, out_act.off, 6);
        e.setValue(gargs, 7);
        e.dispatchGroups(mtl.Size.of(ceilDiv(n, 64), ceilDiv(rows, bm), 1), mtl.Size.of(128, 1, 1));
    }
};
