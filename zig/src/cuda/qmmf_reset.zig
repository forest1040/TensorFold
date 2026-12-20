//! SiOQ v0.9.8 ReSET small-M CUDA-core NVFP4 decode (`M = 1..8`, +0 B wire/VRAM, 0 B SMEM, 0 B spills).
//! Opt-in on qmmf's MMA-swizzled layout via `TF_SIOQ_RESET_NVFP4=1` (default 0: qmmf's cluster split-K MMA
//! remains faster on large dense swizzled tiles, while canonical row-major SiOQ NVFP4 uses `sioq_hi6_lut64.zig`).
const std = @import("std");
const q = @import("qmmf.zig");
const many_ = @import("qmmf_many.zig");
const launch_ = @import("launch.zig");
const kernels = @import("kernels.zig");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;

pub const max_m: usize = 8;

pub const Set = struct {
    mod: Module,
    single: [2][4]Function, // [Out][bucket(m): 0=m1, 1=m2, 2=m4, 3=m8]
    many: [4]Function,
};

const single_symbols = [2][4][:0]const u8{
    .{
        "tf_qmmf_reset_nvfp4r_bf16_m1",
        "tf_qmmf_reset_nvfp4r_bf16_m2",
        "tf_qmmf_reset_nvfp4r_bf16_m4",
        "tf_qmmf_reset_nvfp4r_bf16_m8",
    },
    .{
        "tf_qmmf_reset_nvfp4r_f32_m1",
        "tf_qmmf_reset_nvfp4r_f32_m2",
        "tf_qmmf_reset_nvfp4r_f32_m4",
        "tf_qmmf_reset_nvfp4r_f32_m8",
    },
};

const many_symbols = [4][:0]const u8{
    "tf_qmmf_reset_nvfp4r_many_m1",
    "tf_qmmf_reset_nvfp4r_many_m2",
    "tf_qmmf_reset_nvfp4r_many_m4",
    "tf_qmmf_reset_nvfp4r_many_m8",
};

fn bucketIndex(m: usize) usize {
    return if (m <= 1) 0 else if (m <= 2) 1 else if (m <= 4) 2 else 3;
}

pub fn apply(l: *q.Lane, d: *const Driver) !void {
    if (!kernels.available or kernels.sioq_hi6_lut64.len == 0) return;
    const sm = try d.currentCapability();
    if (sm < 80) return;
    const enabled = try @import("sys").environment.read(bool, "TF_SIOQ_RESET_NVFP4", false);
    if (!enabled) return;

    var mod = try Module.load(d, kernels.sioq_hi6_lut64);
    errdefer mod.unload();
    var set: Set = .{
        .mod = mod,
        .single = undefined,
        .many = undefined,
    };
    inline for (0..2) |oi| {
        inline for (0..4) |bi| {
            set.single[oi][bi] = try mod.function(single_symbols[oi][bi]);
        }
    }
    inline for (0..4) |bi| {
        set.many[bi] = try mod.function(many_symbols[bi]);
    }
    l.reset_nvfp4 = set;
}

pub fn eligible(m: usize, w: q.Weight) bool {
    return m >= 1 and m <= max_m and w.mode == .fp4 and w.n > 0 and w.k >= q.group and w.k % q.group == 0 and
        w.npad >= w.n and w.npad % 64 == 0;
}

pub fn tryMatmul(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out) !bool {
    const set = l.reset_nvfp4 orelse return false;
    if (!eligible(m, w)) return false;
    const ldx_eff: usize = if (m == 1) w.k else ldx;
    var args: launch_.Args = .{};
    args.add(x);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.scale);
    args.add(y);
    args.add(@as(i32, @intCast(m)));
    args.add(@as(i32, @intCast(w.n)));
    args.add(@as(i32, @intCast(w.k)));
    args.add(@as(i32, @intCast(ldx_eff)));
    try launch_.launch(set.single[@backingInt(out)][bucketIndex(m)], .{
        .grid = .{ .x = @intCast((w.n + 15) / 16), .y = 1, .z = 1 },
        .block = .{ .x = 64, .y = 1, .z = 1 },
        .shared = 0,
        .pdl = false,
    }, s, &args);
    return true;
}

pub fn tryMatmulMany(l: q.Lane, s: Stream, x: u64, ldx: usize, rows: usize, parts: []const many_.Many) !bool {
    const set = l.reset_nvfp4 orelse return false;
    if (rows < 1 or rows > max_m or parts.len < 2 or parts.len > 4) return false;
    const k = parts[0].w.k;
    for (parts, 0..) |part, i| {
        if (!eligible(rows, part.w) or part.w.k != k) return false;
        for (parts[0..i]) |before| {
            const end = @as(u128, part.out) + @as(u128, rows) * part.w.n * 2;
            const before_end = @as(u128, before.out) + @as(u128, rows) * before.w.n * 2;
            if (part.out < before_end and before.out < end) return false;
        }
    }
    var descriptors: many_.Parts = std.mem.zeroes(many_.Parts);
    var total: usize = 0;
    for (parts, 0..) |part, i| {
        const count = (part.w.n + 15) / 16;
        descriptors.p[i] = .{
            .codes = part.w.codes,
            .scales = part.w.scales,
            .out = part.out,
            .scale = part.w.scale,
            .n = @intCast(part.w.n),
            .npad = @intCast(part.w.npad),
            .tiles = @intCast(count),
        };
        total += count;
    }
    descriptors.count = @intCast(parts.len);
    const ldx_eff: usize = if (rows == 1) k else ldx;
    var args: launch_.Args = .{};
    args.add(x);
    args.add(descriptors);
    args.add(@as(i32, @intCast(rows)));
    args.add(@as(i32, @intCast(k)));
    args.add(@as(i32, @intCast(ldx_eff)));
    try launch_.launch(set.many[bucketIndex(rows)], .{
        .grid = .{ .x = @intCast(total), .y = 1, .z = 1 },
        .block = .{ .x = 64, .y = 1, .z = 1 },
        .shared = 0,
        .pdl = false,
    }, s, &args);
    return true;
}

test "qmmf reset: eligibility covers M=1..8 FP4 multiples of 64" {
    const w: q.Weight = .{ .mode = .fp4, .codes = 1, .scales = 2, .n = 2048, .k = 5120, .npad = 2048 };
    try std.testing.expect(eligible(1, w));
    try std.testing.expect(eligible(4, w));
    try std.testing.expect(eligible(8, w));
    try std.testing.expect(!eligible(0, w));
    try std.testing.expect(!eligible(9, w));
    var bf = w;
    bf.mode = .bf16;
    try std.testing.expect(!eligible(1, bf));
}
