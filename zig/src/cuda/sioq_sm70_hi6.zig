//! CUDA launcher for SiOQ v0.9.8 Volta `sm_70` `HI6_LUT64` and uniform `HI6_G128`
//! (`sioq_sm70_hi6.cu` commit `6486d6d`: 756 GB/s wide-streaming decode + 37.3 TOPS `HMMA.884` prefill,
//! 0-ULP, 0 B spills).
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
    lut64_m1: Function,
    lut64_m4: Function,
    lut64_m8: Function,
    lut64_pre64: Function,
    lut64_pre128: Function,
    unif_m1: Function,
    unif_m4: Function,
    unif_m8: Function,
    unif_pre64: Function,
    unif_pre128: Function,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available or kernels.sioq_sm70_hi6.len == 0) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.sioq_sm70_hi6);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .lut64_m1 = try mod.function("tf_sioq_sm70_hi6_lut64_decode_m1"),
            .lut64_m4 = try mod.function("tf_sioq_sm70_hi6_lut64_decode_m4"),
            .lut64_m8 = try mod.function("tf_sioq_sm70_hi6_lut64_decode_m8"),
            .lut64_pre64 = try mod.function("tf_sioq_sm70_hi6_lut64_prefill_64"),
            .lut64_pre128 = try mod.function("tf_sioq_sm70_hi6_lut64_prefill_128"),
            .unif_m1 = try mod.function("tf_sioq_sm70_hi6_unif_decode_m1"),
            .unif_m4 = try mod.function("tf_sioq_sm70_hi6_unif_decode_m4"),
            .unif_m8 = try mod.function("tf_sioq_sm70_hi6_unif_decode_m8"),
            .unif_pre64 = try mod.function("tf_sioq_sm70_hi6_unif_prefill_64"),
            .unif_pre128 = try mod.function("tf_sioq_sm70_hi6_unif_prefill_128"),
        };
    }

    pub fn unload(self: *Kernels) void {
        self.mod.unload();
        self.* = undefined;
    }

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
            const f = if (m == 1) self.lut64_m1 else if (m <= 4) self.lut64_m4 else self.lut64_m8;
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 7) / 8, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        if (m <= 64) {
            return launch_.launch(self.lut64_pre64, .{
                .grid = .{ .x = (n + 63) / 64, .y = (m + 63) / 64, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.lut64_pre128, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }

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
            return launch_.launch(f, .{
                .grid = .{ .x = (n + 7) / 8, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        if (m <= 64) {
            return launch_.launch(self.unif_pre64, .{
                .grid = .{ .x = (n + 63) / 64, .y = (m + 63) / 64, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &args);
        }
        return launch_.launch(self.unif_pre128, .{
            .grid = .{ .x = (n + 63) / 64, .y = (m + 127) / 128, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, s, &args);
    }
};
