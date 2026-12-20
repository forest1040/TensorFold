//! CUDA launcher for SiOQ v0.9.8 `HSQ4_GAUSS_G16` (`SIOQ_TIER_HSQ4 = 18`, `SIOQ_SCALE_HSQ4_ROW_U4_G16 = 8`),
//! uniform `HI6_G128` (`SIOQ_TIER_HI6 = 23`, `SIOQ_SCALE_HI_G128_F16 = 12`), BF16/FP16 FWHT-128 INT8
//! activation quantization, and FP32 -> BF16/FP16/F32 strided output cast (`sioq_hsq4_g16.cu`, sm_70+).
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

pub const OutDtype = enum(u32) {
    bf16 = 0,
    fp16 = 1,
    f32 = 2,
};

pub const Kernels = struct {
    mod: Module,
    quant_i8: Function,
    cast_out: Function,
    hsq4_m1_blk128: Function,
    hsq4_m4_blk128: Function,
    hsq4_m8_blk128: Function,
    hsq4_m1_rot: Function,
    hsq4_m4_rot: Function,
    hsq4_m8_rot: Function,
    hsq4_prefill_blk128: Function,
    hsq4_prefill_rot: Function,
    hi6_unif_m1: Function,
    hi6_unif_m4: Function,
    hi6_unif_m8: Function,
    hi6_unif_prefill: Function,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.sioq_hsq4_g16);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .quant_i8 = try mod.function("tf_sioq_bf16_fwht_quant_i8"),
            .cast_out = try mod.function("tf_sioq_f32_to_out"),
            .hsq4_m1_blk128 = try mod.function("tf_sioq_hsq4_g16_decode_m1_blk128"),
            .hsq4_m4_blk128 = try mod.function("tf_sioq_hsq4_g16_decode_m4_blk128"),
            .hsq4_m8_blk128 = try mod.function("tf_sioq_hsq4_g16_decode_m8_blk128"),
            .hsq4_m1_rot = try mod.function("tf_sioq_hsq4_g16_decode_m1_rot"),
            .hsq4_m4_rot = try mod.function("tf_sioq_hsq4_g16_decode_m4_rot"),
            .hsq4_m8_rot = try mod.function("tf_sioq_hsq4_g16_decode_m8_rot"),
            .hsq4_prefill_blk128 = try mod.function("tf_sioq_hsq4_g16_prefill_blk128"),
            .hsq4_prefill_rot = try mod.function("tf_sioq_hsq4_g16_prefill_rot"),
            .hi6_unif_m1 = try mod.function("tf_sioq_hi6_unif_decode_m1"),
            .hi6_unif_m4 = try mod.function("tf_sioq_hi6_unif_decode_m4"),
            .hi6_unif_m8 = try mod.function("tf_sioq_hi6_unif_decode_m8"),
            .hi6_unif_prefill = try mod.function("tf_sioq_hi6_unif_prefill"),
        };
    }

    pub fn unload(self: *Kernels) void {
        self.mod.unload();
        self.* = undefined;
    }

    /// Quantize BF16/FP16 activations `[M, K]` (stride `x_stride`) with optional SplitMix64 sign + FWHT-128.
    pub fn quantize(
        self: Kernels,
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
        return launch_.launch(self.quant_i8, .{
            .grid = .{ .x = m, .y = 1, .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Cast FP32 GEMM output `[M, N]` to strided BF16/FP16/F32 `[M, y_stride]`.
    pub fn castOut(
        self: Kernels,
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

    /// Launch exact 0-ULP `HSQ4_GAUSS_G16` GEMM (`C[M, N] = A_i8 * W_hsq4^T`) for `I8_BLK128` or `I8_ROT`.
    pub fn hsq4G16Gemm(
        self: Kernels,
        s: Stream,
        act_i8: u64,
        act_scales: u64,
        hsq_codes: u64,
        hsq_scales: u64,
        out_c: u64,
        m: u32,
        n: u32,
        k: u32,
        blk128: bool,
    ) !void {
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return error.InvalidShape;
        var args: launch_.Args = .{};
        args.add(act_i8);
        args.add(act_scales);
        args.add(hsq_codes);
        args.add(hsq_scales);
        args.add(out_c);
        args.add(m);
        args.add(n);
        args.add(k);
        if (m <= 8) {
            const f = if (blk128)
                (if (m == 1) self.hsq4_m1_blk128 else if (m <= 4) self.hsq4_m4_blk128 else self.hsq4_m8_blk128)
            else
                (if (m == 1) self.hsq4_m1_rot else if (m <= 4) self.hsq4_m4_rot else self.hsq4_m8_rot);
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 7) / 8, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        const f = if (blk128) self.hsq4_prefill_blk128 else self.hsq4_prefill_rot;
        return launch_.launch(f, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

    /// Launch exact 0-ULP uniform `HI6_G128` GEMM (`C[M, N] = A_i8 * W_hi6_unif^T`, `I8_BLK128`).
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
            const f = if (m == 1) self.hi6_unif_m1 else if (m <= 4) self.hi6_unif_m4 else self.hi6_unif_m8;
            const gx: u32 = if (m == 1) (n + 3) / 4 else (n + 7) / 8;
            return launch_.launch(f, .{
                .grid = .{ .x = gx, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.hi6_unif_prefill, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }
};
