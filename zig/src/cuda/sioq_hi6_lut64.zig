//! CUDA launcher for SiOQ v0.9.8 HI6 + 64B int8 LUT (`SIOQ_SCALE_HI6_LUT64_G128 = 22`)
//! and canonical ReSET small-M `nvfp4r` decode (`sioq_hi6_lut64.cu`, sm_80+ / sm_121a).
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const Kernels = struct {
    mod: Module,
    hi6_m1: Function,
    hi6_m4: Function,
    hi6_m8: Function,
    hi6_prefill: Function,
    unif_m1: Function,
    unif_m4: Function,
    unif_m8: Function,
    unif_prefill: Function,
    hi6_q4_m1: Function,
    hi6_q4_m4: Function,
    hi6_q4_m8: Function,
    hi6_q4_prefill: Function,
    unif_q4_m1: Function,
    unif_q4_m4: Function,
    unif_q4_m8: Function,
    unif_q4_prefill: Function,
    quant_blk128: Function,
    quant_row: Function,
    quant_wide_blk128: Function,
    quant_wide_row: Function,
    rmsnorm_quant_blk128: Function,
    bf16_tc_prefill: Function,
    reset_m1: Function,
    reset_m2: Function,
    reset_m4: Function,
    reset_m8: Function,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        return loadFromBlob(d, kernels.sioq_hi6_lut64);
    }

    pub fn loadFromBlob(d: *const Driver, blob: []const u8) !Kernels {
        var mod = try Module.load(d, blob);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .hi6_m1 = try mod.function("tf_sioq_hi6_lut64_decode_m1"),
            .hi6_m4 = try mod.function("tf_sioq_hi6_lut64_decode_m4"),
            .hi6_m8 = try mod.function("tf_sioq_hi6_lut64_decode_m8"),
            .hi6_prefill = try mod.function("tf_sioq_hi6_lut64_prefill"),
            .unif_m1 = try mod.function("tf_sioq_hi6_unif_decode_m1"),
            .unif_m4 = try mod.function("tf_sioq_hi6_unif_decode_m4"),
            .unif_m8 = try mod.function("tf_sioq_hi6_unif_decode_m8"),
            .unif_prefill = try mod.function("tf_sioq_hi6_unif_prefill"),
            .hi6_q4_m1 = try mod.function("tf_sioq_hi6_lut64_q4_decode_m1"),
            .hi6_q4_m4 = try mod.function("tf_sioq_hi6_lut64_q4_decode_m4"),
            .hi6_q4_m8 = try mod.function("tf_sioq_hi6_lut64_q4_decode_m8"),
            .hi6_q4_prefill = try mod.function("tf_sioq_hi6_lut64_q4_prefill"),
            .unif_q4_m1 = try mod.function("tf_sioq_hi6_unif_q4_decode_m1"),
            .unif_q4_m4 = try mod.function("tf_sioq_hi6_unif_q4_decode_m4"),
            .unif_q4_m8 = try mod.function("tf_sioq_hi6_unif_q4_decode_m8"),
            .unif_q4_prefill = try mod.function("tf_sioq_hi6_unif_q4_prefill"),
            .quant_blk128 = try mod.function("tf_sioq_fwht128_quant_i8_blk128"),
            .quant_row = try mod.function("tf_sioq_fwht128_quant_i8_row"),
            .quant_wide_blk128 = try mod.function("tf_sioq_fwht_wide_quant_i8_blk128"),
            .quant_wide_row = try mod.function("tf_sioq_fwht_wide_quant_i8_row"),
            .rmsnorm_quant_blk128 = try mod.function("tf_sioq_rmsnorm_fwht128_quant_i8_blk128"),
            .bf16_tc_prefill = try mod.function("tf_sioq_bf16_tc_prefill"),
            .reset_m1 = try mod.function("tf_sioq_reset_nvfp4r_decode_m1"),
            .reset_m2 = try mod.function("tf_sioq_reset_nvfp4r_decode_m2"),
            .reset_m4 = try mod.function("tf_sioq_reset_nvfp4r_decode_m4"),
            .reset_m8 = try mod.function("tf_sioq_reset_nvfp4r_decode_m8"),
        };
    }

    pub fn unload(self: *Kernels) void {
        self.mod.unload();
        self.* = undefined;
    }

    /// Launch Class A I8_BLK128 0-ULP HI6 + 64B int8 LUT GEMM (`C[M, N] = A_i8 * W_hi6_lut64^T`).
    pub fn hi6Lut64Gemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales_blk128: u64,
        hi6_codes: u64,
        hi_scales_packed: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales_blk128);
        args.add(hi6_codes);
        args.add(hi_scales_packed);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.hi6_m1 else if (m <= 4) self.hi6_m4 else self.hi6_m8;
            const gx: u32 = if (m == 1) (n + 3) / 4 else (n + 7) / 8;
            return launch_.launch(f, .{
                .grid = .{ .x = gx, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.hi6_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch Class A I8_BLK128 0-ULP uniform HI6 (`scale_mode=12`) GEMM.
    pub fn hi6UnifGemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales_blk128: u64,
        hi6_codes: u64,
        hi_scales_f16: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales_blk128);
        args.add(hi6_codes);
        args.add(hi_scales_f16);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.unif_m1 else if (m <= 4) self.unif_m4 else self.unif_m8;
            const gx: u32 = if (m == 1) (n + 3) / 4 else (n + 7) / 8;
            return launch_.launch(f, .{
                .grid = .{ .x = gx, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.unif_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch flagged Qwen4 HI6 GEMM (`lut64` or uniform, `per_row_act` for `act_mode=2`, `bf16_out`).
    pub fn hi6GemmQ4(
        self: Kernels,
        s: Stream,
        use_lut64: bool,
        per_row_act: bool,
        bf16_out: bool,
        act_i8: u64,
        act_scales: u64,
        hi6_codes: u64,
        hi_scales_packed: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        const flags: u32 = (if (per_row_act) @as(u32, 1) else 0) | (if (bf16_out) @as(u32, 2) else 0);
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales);
        args.add(hi6_codes);
        args.add(hi_scales_packed);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        args.add(flags);
        if (m <= 8) {
            const f = if (use_lut64)
                (if (m == 1) self.hi6_q4_m1 else if (m <= 4) self.hi6_q4_m4 else self.hi6_q4_m8)
            else
                (if (m == 1) self.unif_q4_m1 else if (m <= 4) self.unif_q4_m4 else self.unif_q4_m8);
            const gx: u32 = if (m == 1) (n + 3) / 4 else (n + 7) / 8;
            return launch_.launch(f, .{
                .grid = .{ .x = gx, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(if (use_lut64) self.hi6_q4_prefill else self.unif_q4_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch BF16 Tensor Core prefill GEMM (`C[M, N] = A[M, K] * B[N, K]^T`).
    pub fn bf16TcPrefill(
        self: Kernels,
        s: Stream,
        a_bf16: u64,
        b_bf16: u64,
        c_bf16: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 31) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(a_bf16);
        args.add(b_bf16);
        args.add(c_bf16);
        args.add(m);
        args.add(n);
        args.add(k);
        return launch_.launch(self.bf16_tc_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch signed FWHT-128 + symmetric INT8 quantization (`blk128` or per-row `i8_rot`).
    pub fn quantFwht128I8(
        self: Kernels,
        s: Stream,
        per_row_act: bool,
        x_is_f32: bool,
        use_fwht: bool,
        x_in: u64,
        rot_signs: u64,
        act_i8: u64,
        act_scales: u64,
        m: u32,
        k: u32,
    ) !void {
        if (m == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        const use_rs = rot_signs != 0;
        const flags: u32 = (if (use_rs) @as(u32, 1) else 0) |
            (if (x_is_f32) @as(u32, 2) else 0) |
            (if (use_fwht) @as(u32, 4) else 0);
        var args: launch_.Args = .{};
        args.add(x_in);
        args.add(rot_signs);
        args.add(act_i8);
        args.add(act_scales);
        args.add(m);
        args.add(k);
        args.add(flags);
        return launch_.launch(if (per_row_act) self.quant_row else self.quant_blk128, .{
            .grid = .{ .x = m, .y = 1, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch generalized signed FWHT-{128..4096} + symmetric INT8 quantization with stride & TP padding.
    pub fn quantFwhtWideI8(
        self: Kernels,
        s: Stream,
        per_row_act: bool,
        x_is_f32: bool,
        use_fwht: bool,
        x_in: u64,
        rot_signs: u64,
        act_i8: u64,
        act_scales: u64,
        m: u32,
        ldx: u32,
        out_k: u32,
        rot_width: u32,
        blk_lo: u32,
        valid_lo: u32,
        valid_hi: u32,
    ) !void {
        const eff_rw: u32 = if (rot_width > 128) rot_width else 128;
        if (m == 0 or out_k == 0 or eff_rw > 4096 or (eff_rw & (eff_rw - 1)) != 0 or (out_k % eff_rw) != 0) return error.InvalidShape;
        const use_rs = rot_signs != 0;
        const flags: u32 = (if (use_rs) @as(u32, 1) else 0) |
            (if (x_is_f32) @as(u32, 2) else 0) |
            (if (use_fwht) @as(u32, 4) else 0);
        var args: launch_.Args = .{};
        args.add(x_in);
        args.add(rot_signs);
        args.add(act_i8);
        args.add(act_scales);
        args.add(m);
        args.add(ldx);
        args.add(out_k);
        args.add(eff_rw);
        args.add(blk_lo);
        args.add(valid_lo);
        args.add(valid_hi);
        args.add(flags);
        if (per_row_act) {
            return launch_.launch(self.quant_wide_row, .{
                .grid = .{ .x = m, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.quant_wide_blk128, .{
            .grid = .{ .x = out_k / eff_rw, .y = m, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch canonical ReSET small-M CUDA-core `nvfp4r` decode (chunks M > 8 in <=8-row slices).
    pub fn resetNvfp4rDecode(
        self: Kernels,
        s: Stream,
        x_f32: u64,
        w_e2m1: u64,
        w_e4m3: u64,
        global_scale: f32,
        out_y: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 15) != 0) return error.InvalidShape;
        const gx: u32 = (n + 3) / 4;
        var m0: u32 = 0;
        while (m0 < m) : (m0 += 8) {
            const mc: u32 = @min(8, m - m0);
            const xm = x_f32 + @as(u64, m0) * @as(u64, k) * 4;
            const ym = out_y + @as(u64, m0) * @as(u64, n) * 4;
            const f = if (mc == 1) self.reset_m1 else if (mc <= 2) self.reset_m2 else if (mc <= 4) self.reset_m4 else self.reset_m8;
            var args: launch_.Args = .{};
            args.add(xm);
            args.add(w_e2m1);
            args.add(w_e4m3);
            args.add(global_scale);
            args.add(ym);
            args.add(mc);
            args.add(n);
            args.add(k);
            try launch_.launch(f, .{
                .grid = .{ .x = gx, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
    }
};

/// Volta `sm_70` CUDA Driver launcher for `sioq_sm70_hi6.cu` (`__dp4a` + `sm_lut[64]` decode
/// & exact `biased16` `HMMA.884` prefill, 0-ULP, 0 B spills).
pub const Sm70Kernels = struct {
    mod: Module,
    lut64_dec: [3]Function, // m1, m4, m8 (K % 512 == 0)
    lut64_dec_tail: [3]Function, // m1, m4, m8 (K % 128 == 0)
    unif_dec: [3]Function,
    unif_dec_tail: [3]Function,
    lut64_pre_64x64: Function,
    lut64_pre_128x64: Function,
    unif_pre_64x64: Function,
    unif_pre_128x64: Function,

    pub fn load(d: *const Driver) !Sm70Kernels {
        if (!kernels.available or kernels.sioq_sm70_hi6.len == 0) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.sioq_sm70_hi6);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .lut64_dec = .{
                try mod.function("tf_sioq_sm70_hi6_lut64_decode_m1"),
                try mod.function("tf_sioq_sm70_hi6_lut64_decode_m4"),
                try mod.function("tf_sioq_sm70_hi6_lut64_decode_m8"),
            },
            .lut64_dec_tail = .{
                try mod.function("tf_sioq_sm70_hi6_lut64_decode_m1_tail"),
                try mod.function("tf_sioq_sm70_hi6_lut64_decode_m4_tail"),
                try mod.function("tf_sioq_sm70_hi6_lut64_decode_m8_tail"),
            },
            .unif_dec = .{
                try mod.function("tf_sioq_sm70_hi6_unif_decode_m1"),
                try mod.function("tf_sioq_sm70_hi6_unif_decode_m4"),
                try mod.function("tf_sioq_sm70_hi6_unif_decode_m8"),
            },
            .unif_dec_tail = .{
                try mod.function("tf_sioq_sm70_hi6_unif_decode_m1_tail"),
                try mod.function("tf_sioq_sm70_hi6_unif_decode_m4_tail"),
                try mod.function("tf_sioq_sm70_hi6_unif_decode_m8_tail"),
            },
            .lut64_pre_64x64 = try mod.function("tf_sioq_sm70_hi6_lut64_prefill_64x64"),
            .lut64_pre_128x64 = try mod.function("tf_sioq_sm70_hi6_lut64_prefill_128x64"),
            .unif_pre_64x64 = try mod.function("tf_sioq_sm70_hi6_unif_prefill_64x64"),
            .unif_pre_128x64 = try mod.function("tf_sioq_sm70_hi6_unif_prefill_128x64"),
        };
    }

    pub fn unload(self: *Sm70Kernels) void {
        self.mod.unload();
        self.* = undefined;
    }

    pub fn hi6Gemm(
        self: Sm70Kernels,
        s: Stream,
        use_lut64: bool,
        act_i8: u64,
        act_scales_blk128: u64,
        hi6_codes: u64,
        scales_packed: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales_blk128);
        args.add(hi6_codes);
        args.add(scales_packed);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const bucket: usize = if (m == 1) 0 else if (m <= 4) 1 else 2;
            const has_tail = (k & 511) != 0;
            const f = if (use_lut64)
                (if (has_tail) self.lut64_dec_tail[bucket] else self.lut64_dec[bucket])
            else
                (if (has_tail) self.unif_dec_tail[bucket] else self.unif_dec[bucket]);
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 7) / 8, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        if (m <= 64) {
            return launch_.launch(if (use_lut64) self.lut64_pre_64x64 else self.unif_pre_64x64, .{
                .grid = .{ .x = (n + 63) / 64, .y = (m + 63) / 64, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(if (use_lut64) self.lut64_pre_128x64 else self.unif_pre_128x64, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }
};

/// Portable `sm_70+` CUDA Driver launcher for `sioq_hsq4_g16.cu` (`HSQ4_GAUSS_G16`,
/// `SIOQ_ACT_I8_ROT` per-row scale, FWHT-128 quant, F32->BF16/F16/F32 cast,
/// row-to-blk128 scale broadcast, and GPU-side routed MoE, 0-ULP).
pub const Hsq4Kernels = struct {
    pub const OutDtype = enum(u32) {
        bf16 = 0,
        fp16 = 1,
        f32 = 2,
    };

    mod: Module,
    dec_m1: Function,
    dec_m4: Function,
    dec_m8: Function,
    prefill: Function,
    quant_bf16: Function,
    quant_f32: Function,
    cast_out: Function,
    bcast_row_scales: Function,
    moe_gate_up_swiglu: Function,
    moe_down: Function,

    pub fn load(d: *const Driver) !Hsq4Kernels {
        if (!kernels.available or kernels.sioq_hsq4_g16.len == 0) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.sioq_hsq4_g16);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .dec_m1 = try mod.function("tf_sioq_hsq4_g16_decode_m1"),
            .dec_m4 = try mod.function("tf_sioq_hsq4_g16_decode_m4"),
            .dec_m8 = try mod.function("tf_sioq_hsq4_g16_decode_m8"),
            .prefill = try mod.function("tf_sioq_hsq4_g16_prefill"),
            .quant_bf16 = try mod.function("tf_sioq_bf16_fwht_quant_i8"),
            .quant_f32 = try mod.function("tf_sioq_f32_fwht_quant_i8"),
            .cast_out = try mod.function("tf_sioq_f32_to_out"),
            .bcast_row_scales = try mod.function("tf_sioq_bcast_row_scales"),
            .moe_gate_up_swiglu = try mod.function("tf_sioq_hsq4_moe_gate_up_swiglu"),
            .moe_down = try mod.function("tf_sioq_hsq4_moe_down"),
        };
    }

    pub fn unload(self: *Hsq4Kernels) void {
        self.mod.unload();
        self.* = undefined;
    }

    pub fn quantize(
        self: Hsq4Kernels,
        s: Stream,
        x_in: u64,
        rot_signs: u64,
        act_i8: u64,
        act_scales: u64,
        m: u32,
        k: u32,
        x_stride: u32,
        use_rot: bool,
        blk128: bool,
        is_f32: bool,
        is_fp16: bool,
    ) !void {
        if (m == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        const flags: u32 =
            (@as(u32, @intFromBool(use_rot)) << 0) |
            (@as(u32, @intFromBool(blk128)) << 1) |
            (@as(u32, @intFromBool(is_fp16)) << 2);
        var args: launch_.Args = .{};
        args.add(x_in);
        args.add(rot_signs);
        args.add(act_i8);
        args.add(act_scales);
        args.add(m);
        args.add(k);
        args.add(x_stride);
        args.add(flags);
        const f = if (is_f32) self.quant_f32 else self.quant_bf16;
        return launch_.launch(f, .{
            .grid = .{ .x = m, .y = 1, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn bcastRowScales(
        self: Hsq4Kernels,
        s: Stream,
        row_scales: u64,
        blk_scales: u64,
        m: u32,
        nb: u32,
    ) !void {
        if (m == 0 or nb == 0) return error.InvalidShape;
        const total: u32 = m * nb;
        var args: launch_.Args = .{};
        args.add(row_scales);
        args.add(blk_scales);
        args.add(m);
        args.add(nb);
        return launch_.launch(self.bcast_row_scales, .{
            .grid = .{ .x = (total + 255) / 256, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn castOut(
        self: Hsq4Kernels,
        s: Stream,
        src_f32: u64,
        dst: u64,
        m: u32,
        n: u32,
        y_stride: u32,
        out_dtype: OutDtype,
    ) !void {
        if (m == 0 or n == 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(src_f32);
        args.add(dst);
        args.add(m);
        args.add(n);
        args.add(y_stride);
        args.add(@backingInt(out_dtype));
        return launch_.launch(self.cast_out, .{
            .grid = .{ .x = (n + 255) / 256, .y = m, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn gemm(
        self: Hsq4Kernels,
        s: Stream,
        act_i8: u64,
        act_scale: u64,
        hsq_codes: u64,
        hsq_scales: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scale);
        args.add(hsq_codes);
        args.add(hsq_scales);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const f = if (m == 1) self.dec_m1 else if (m <= 4) self.dec_m4 else self.dec_m8;
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 3) / 4, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 63) / 64, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn moeGateUpSwiglu(
        self: Hsq4Kernels,
        s: Stream,
        act_i8: u64,
        act_scales: u64,
        hsq_codes: u64,
        super_f16: u64,
        sub_u4: u64,
        picks: u64,
        out_bf16: u64,
        m: u32,
        top_k: u32,
        inter: u32,
        k: u32,
    ) !void {
        if (m == 0 or top_k == 0 or inter == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales);
        args.add(hsq_codes);
        args.add(super_f16);
        args.add(sub_u4);
        args.add(picks);
        args.add(out_bf16);
        args.add(m);
        args.add(top_k);
        args.add(inter);
        args.add(k);
        return launch_.launch(self.moe_gate_up_swiglu, .{
            .grid = .{ .x = (inter + 3) / 4, .y = m * top_k, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    pub fn moeDown(
        self: Hsq4Kernels,
        s: Stream,
        act_i8: u64,
        act_scales: u64,
        hsq_codes: u64,
        super_f16: u64,
        sub_u4: u64,
        picks: u64,
        out_bf16: u64,
        pairs: u32,
        h: u32,
        k: u32,
    ) !void {
        if (pairs == 0 or h == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales);
        args.add(hsq_codes);
        args.add(super_f16);
        args.add(sub_u4);
        args.add(picks);
        args.add(out_bf16);
        args.add(pairs);
        args.add(h);
        args.add(k);
        return launch_.launch(self.moe_down, .{
            .grid = .{ .x = (h + 3) / 4, .y = pairs, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }
};
