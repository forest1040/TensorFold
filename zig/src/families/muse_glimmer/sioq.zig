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
        };
    }

    pub fn deinit(p: *Pipelines) void {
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

pub fn scratchBytes(max_rows: u32, max_k: u32, max_layer_n: u32, max_logit_rows: u32, vocab: u32) u64 {
    const r: u64 = max_rows;
    const k: u64 = max_k;
    const act_i8 = r * k;
    const act_scales = r * @max(@as(u64, 1), k >> 7) * 4;
    return act_i8 + act_scales + outF32Bytes(max_rows, max_layer_n, max_logit_rows, vocab);
}

pub const Gpu = struct {
    pipes: Pipelines,
    act_i8: mtl.Buffer,
    act_scales: mtl.Buffer,
    out_f32: mtl.Buffer,
    max_rows: u32,
    max_k: u32,
    max_out_elems: usize,
    /// Dummy 16-byte buffer bound when `use_rot == false` so buffer slot 1 is always non-null.
    dummy_rot: mtl.Buffer,

    pub fn init(dev: mtl.Device, lib: mtl.Library, max_rows: u32, max_k: u32, max_layer_n: u32, max_logit_rows: u32, vocab: u32) !Gpu {
        if (max_rows == 0 or max_k == 0 or max_layer_n == 0) return error.InvalidSioqScratch;
        var pipes = try Pipelines.init(dev, lib);
        errdefer pipes.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const r: usize = max_rows;
        const k: usize = max_k;
        const max_out_elems: usize = @max(@as(usize, max_rows) * max_layer_n, @as(usize, max_logit_rows) * vocab);
        const act_i8 = try dev.buffer(r * k, opts);
        errdefer act_i8.deinit();
        const act_scales = try dev.buffer(r * @max(@as(usize, 1), k >> 7) * 4, opts);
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
            .max_rows = max_rows,
            .max_k = max_k,
            .max_out_elems = max_out_elems,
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
};
