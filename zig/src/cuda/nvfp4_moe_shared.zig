//! E2M3/MXFP8/BF16 shared expert as extra blocks of the 4-warp NVFP4 MoE decode/verify launches (port of 68cb0668a3).
const std = @import("std");
const launch_ = @import("launch.zig");
const module = @import("module.zig");
const Stream = @import("stream.zig").Stream;
const Plan = @import("grouped.zig").Plan;
const qmmf = @import("qmmf.zig");
const experts = @import("experts.zig");
const Nvfp4Experts = experts.Nvfp4Experts;
const Rows = experts.Rows;
const Layer = experts.Layer;

/// nvfp4_moe_shared.cuh Nvfp4Shared, passed by value after the routed kernels' own arguments.
pub const Args = extern struct {
    gate_codes: u64,
    gate_scales: u64,
    up_codes: u64,
    up_scales: u64,
    down_codes: u64,
    down_scales: u64,
    x: u64,
    act: u64,
    y: u64,
    gate_scale: f32,
    up_scale: f32,
    down_scale: f32,
    mode: u32,
    rows: u32,
    dims: u32,
    width: u32,
    x_stride: u32,
    ldy: u32,
    slices: u32,
    extra: u32 = 0,
    _pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 120);
}

/// The shared expert: three packed qmmf lane weights (E2M3, MXFP8, or BF16), act buffer, and row 0's shared slot of y.
pub const Shared = struct {
    gate: qmmf.Weight,
    up: qmmf.Weight,
    down: qmmf.Weight,
    act: u64,
    y: u64,
    ldy: usize,
};

/// The 3 companion 4-warp kernels with shared-expert blocks in blockIdx.x [0, extra),
/// plus SiOQ v0.9.2 Option B (+2b nested E2M1->E2M3) single-pass decode/prompt kernels!
pub const Fns = struct {
    up_half: module.Function,
    up_waves: module.Function,
    down_waves: module.Function,
    resident: [3]usize, // [0]=up_half, [1]=up_waves, [2]=down_waves
    // Option B (+2b refinement plane) single-pass kernels (all live inside nvfp4_experts.fatbin!)
    p2b_up_waves: ?module.Function = null,
    p2b_down_waves: ?module.Function = null,
    p2b_up_waves_sx: ?module.Function = null,
    p2b_down_waves_sx: ?module.Function = null,
    p2b_fact_up: ?module.Function = null,
    p2b_fact_down: ?module.Function = null,
    count_only: ?module.Function = null,
    p2b_resident: [2]usize = .{ 1, 1 },

    pub fn init(mod: module.Module, sms: usize) !Fns {
        const up_half = try mod.function("tf_nvfp4_up_half_sx");
        const up_waves = try mod.function("tf_nvfp4_up_waves_sx");
        const down_waves = try mod.function("tf_nvfp4_down_waves_sx");
        const p2b_up = mod.function("tf_nvfp4_plus2b_up_waves") catch null;
        const p2b_dn = mod.function("tf_nvfp4_plus2b_down_waves") catch null;
        const p2b_up_sx = mod.function("tf_nvfp4_plus2b_up_waves_sx") catch null;
        const p2b_dn_sx = mod.function("tf_nvfp4_plus2b_down_waves_sx") catch null;
        const p2b_fu = mod.function("tf_nvfp4_plus2b_fact_swiglu") catch null;
        const p2b_fd = mod.function("tf_nvfp4_plus2b_fact_down_f32") catch null;
        const cnt_only = mod.function("tf_sioq_dynamoe_count_only") catch null;
        if (p2b_fu) |f| f.allowDynamicShared(Nvfp4Experts.promptSmem(2, 4)) catch {};
        if (p2b_fd) |f| f.allowDynamicShared(Nvfp4Experts.promptSmem(1, 8)) catch {};
        return .{
            .up_half = up_half,
            .up_waves = up_waves,
            .down_waves = down_waves,
            .resident = .{
                @max(1, try up_half.occupancy(128, 0)) * sms,
                @max(1, try up_waves.occupancy(128, 0)) * sms,
                @max(1, try down_waves.occupancy(128, 0)) * sms,
            },
            .p2b_up_waves = p2b_up,
            .p2b_down_waves = p2b_dn,
            .p2b_up_waves_sx = p2b_up_sx,
            .p2b_down_waves_sx = p2b_dn_sx,
            .p2b_fact_up = p2b_fu,
            .p2b_fact_down = p2b_fd,
            .count_only = cnt_only,
            .p2b_resident = .{
                if (p2b_up_sx) |f| @max(1, f.occupancy(128, 0) catch 1) * sms else sms,
                if (p2b_dn_sx) |f| @max(1, f.occupancy(128, 0) catch 1) * sms else sms,
            },
        };
    }
};

/// Whether `sh` fits the fused 4-warp NVFP4+shared kernels at `rows` x `dims`.
pub fn fits(sh: Shared, rows: usize, dims: usize) bool {
    const g = sh.gate;
    if (rows == 0 or rows > 64 or dims % 128 != 0) return false;
    if (g.mode != .e2m3 and g.mode != .mxfp8 and g.mode != .bf16) return false;
    if (sh.up.mode != g.mode or sh.down.mode != g.mode) return false;
    const sk = qmmf.slices(g);
    if (g.k != dims or sh.up.k != dims or sh.up.n != g.n or qmmf.slices(sh.up) != sk or g.n % 64 != 0) return false;
    if (sk != 1 and sk != 2 and sk != 4) return false;
    if ((dims / 64) % sk != 0) return false;
    return sh.down.k == g.n and sh.down.n == dims and qmmf.slices(sh.down) == 1;
}

pub fn extraGu(sh: Shared) u32 {
    const sk = qmmf.slices(sh.gate);
    const tiles = 4 / sk;
    const n8 = sh.gate.n / 8;
    return @intCast((n8 + tiles - 1) / tiles);
}

pub fn extraDown(dims: usize) u32 {
    const n8 = dims / 8;
    return @intCast((n8 + 7) / 8); // 4 warps x 2 n8 tiles = 8 n8 tiles (64 cols) per CTA
}

fn makeArgs(sh: Shared, x: u64, x_stride: usize, rows: usize, dims: usize, extra: u32) Args {
    return .{
        .gate_codes = sh.gate.codes,
        .gate_scales = sh.gate.scales,
        .up_codes = sh.up.codes,
        .up_scales = sh.up.scales,
        .down_codes = sh.down.codes,
        .down_scales = sh.down.scales,
        .x = x,
        .act = sh.act,
        .y = sh.y,
        .gate_scale = sh.gate.scale,
        .up_scale = sh.up.scale,
        .down_scale = sh.down.scale,
        .mode = @intFromEnum(sh.gate.mode),
        .rows = @intCast(rows),
        .dims = @intCast(dims),
        .width = sh.gate.n,
        .x_stride = @intCast(x_stride),
        .ldy = @intCast(sh.ldy),
        .slices = qmmf.slices(sh.gate),
        .extra = extra,
    };
}

/// Fused NVFP4 routed gate-up + shared gate-up-SwiGLU in one 4-warp launch (`sh_x` may differ from `in.x` when routed experts are FWHT-rotated).
pub fn launchUp(e: *const Nvfp4Experts, f: Fns, s: Stream, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, sh: Shared, sh_x: u64, rows: usize) !void {
    _ = e;
    const kg = l.dims / 32;
    const nb = l.width / Nvfp4Experts.cols;
    const use_half = 2 * items * nb <= f.resident[0] * 4;
    const units = items * nb * @as(usize, if (use_half) 2 else 1);
    const rgrid = @max(1, @min((units + 3) / 4, f.resident[if (use_half) 0 else 1]));
    const extra = extraGu(sh);
    var a: launch_.Args = .{};
    a.add(in.x);
    a.add(@as(i32, @intCast(in.stride)));
    a.add(@as(i32, @intCast(in.slots)));
    a.add(l.up);
    a.add(l.up_scale);
    a.add(@as(i32, @intCast(kg)));
    a.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(l.width)));
    a.add(l.limit);
    a.add(skip);
    a.add(makeArgs(sh, sh_x, in.stride, rows, l.dims, extra));
    const func = if (use_half) f.up_half else f.up_waves;
    try launch_.launch(func, .{ .grid = .{ .x = @intCast(rgrid + extra), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &a);
}

/// Fused NVFP4 routed down (fp32) + shared down (fp32 into y's shared slot) in one 4-warp launch.
pub fn launchDown(e: *const Nvfp4Experts, f: Fns, s: Stream, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, sh: Shared, rows: usize) !void {
    _ = e;
    const kg = l.width / 32;
    const nb = l.dims / Nvfp4Experts.cols;
    const units = items * nb;
    const rgrid = @max(1, @min((units + 3) / 4, f.resident[2]));
    const extra = extraDown(l.dims);
    var a: launch_.Args = .{};
    a.add(in.x);
    a.add(@as(i32, @intCast(in.stride)));
    a.add(@as(i32, 0));
    a.add(l.down);
    a.add(l.down_scale);
    a.add(@as(i32, @intCast(kg)));
    a.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(l.dims)));
    a.add(@as(f32, 0.0));
    a.add(skip);
    a.add(makeArgs(sh, in.x, in.stride, rows, l.dims, extra));
    try launch_.launch(f.down_waves, .{ .grid = .{ .x = @intCast(rgrid + extra), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &a);
}

/// Single-pass Option B (+2b refinement) fused NVFP4 routed + shared gate-up-SwiGLU!
pub fn launchUpPlus2bSx(f: Fns, s: Stream, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, sh: Shared, sh_x: u64, rows: usize, ref_pool: u64, slot_map: u64) !void {
    const func = f.p2b_up_waves_sx orelse return error.MissingSymbol;
    const kg = l.dims / 32;
    const nb = l.width / Nvfp4Experts.cols;
    const units = items * nb;
    const rgrid = @max(1, @min((units + 3) / 4, f.p2b_resident[0]));
    const extra = extraGu(sh);
    var a: launch_.Args = .{};
    a.add(in.x);
    a.add(@as(i32, @intCast(in.stride)));
    a.add(@as(i32, @intCast(in.slots)));
    a.add(l.up);
    a.add(l.up_scale);
    a.add(@as(i32, @intCast(kg)));
    a.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(l.width)));
    a.add(l.limit);
    a.add(skip);
    a.add(makeArgs(sh, sh_x, in.stride, rows, l.dims, extra));
    a.add(ref_pool);
    a.add(slot_map);
    try launch_.launch(func, .{ .grid = .{ .x = @intCast(rgrid + extra), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &a);
}

/// Single-pass Option B (+2b refinement) fused NVFP4 routed + shared down (fp32)!
pub fn launchDownPlus2bSx(f: Fns, s: Stream, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, sh: Shared, rows: usize, ref_pool: u64, slot_map: u64) !void {
    const func = f.p2b_down_waves_sx orelse return error.MissingSymbol;
    const kg = l.width / 32;
    const nb = l.dims / Nvfp4Experts.cols;
    const units = items * nb;
    const rgrid = @max(1, @min((units + 3) / 4, f.p2b_resident[1]));
    const extra = extraDown(l.dims);
    var a: launch_.Args = .{};
    a.add(in.x);
    a.add(@as(i32, @intCast(in.stride)));
    a.add(@as(i32, 0));
    a.add(l.down);
    a.add(l.down_scale);
    a.add(@as(i32, @intCast(kg)));
    a.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(l.dims)));
    a.add(@as(f32, 0.0));
    a.add(skip);
    a.add(makeArgs(sh, in.x, in.stride, rows, l.dims, extra));
    a.add(ref_pool);
    a.add(slot_map);
    try launch_.launch(func, .{ .grid = .{ .x = @intCast(rgrid + extra), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &a);
}

/// Single-pass Option B (+2b refinement) plain NVFP4 decode waves (up or down_f32).
pub fn launchWavesPlus2b(f: Fns, s: Stream, gate: bool, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, ref_pool: u64, slot_map: u64) !void {
    const func = (if (gate) f.p2b_up_waves else f.p2b_down_waves) orelse return error.MissingSymbol;
    const kg = (if (gate) l.dims else l.width) / 32;
    const nb = (if (gate) l.width else l.dims) / Nvfp4Experts.cols;
    if (items == 0 or nb == 0) return;
    const grid = @max(1, @min((items * nb + 3) / 4, f.p2b_resident[if (gate) 0 else 1]));
    var a: launch_.Args = .{};
    a.add(in.x);
    a.add(@as(i32, @intCast(in.stride)));
    a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
    a.add(if (gate) l.up else l.down);
    a.add(if (gate) l.up_scale else l.down_scale);
    a.add(@as(i32, @intCast(kg)));
    a.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
    a.add(if (gate) l.limit else @as(f32, 0.0));
    a.add(skip);
    a.add(ref_pool);
    a.add(slot_map);
    try launch_.launch(func, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &a);
}

/// Single-pass Option B (+2b refinement) prompt FACT (64-row items, 0-ULP identical to decode!).
pub fn launchFactPlus2b(f: Fns, s: Stream, gate: bool, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, ref_pool: u64, slot_map: u64) !void {
    const func = (if (gate) f.p2b_fact_up else f.p2b_fact_down) orelse return error.MissingSymbol;
    const kg = (if (gate) l.dims else l.width) / 32;
    const nb = (if (gate) l.width else l.dims) / Nvfp4Experts.cols;
    if (items == 0 or nb == 0) return;
    const wn: usize = if (gate) 4 else 8;
    const nbt = (nb + wn - 1) / wn;
    var a: launch_.Args = .{};
    a.add(in.x);
    a.add(@as(i32, @intCast(in.stride)));
    a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
    a.add(if (gate) l.up else l.down);
    a.add(if (gate) l.up_scale else l.down_scale);
    a.add(@as(i32, @intCast(kg)));
    a.add(@as(i32, @intCast(nb)));
    for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
    a.add(if (gate) l.limit else @as(f32, 0.0));
    a.add(skip);
    a.add(ref_pool);
    a.add(slot_map);
    try launch_.launch(func, .{
        .grid = .{ .x = @intCast(items * nbt), .y = 1, .z = 1 },
        .block = .{ .x = @intCast(wn * 32), .y = 1, .z = 1 },
        .shared = Nvfp4Experts.promptSmem(if (gate) 2 else 1, wn),
    }, s, &a);
}

test "fits admits Qwen4-35B-A3B E2M3/MXFP8/BF16 shared expert and computes exact extra CTAs" {
    const g: qmmf.Weight = .{ .mode = .e2m3, .codes = 1, .scales = 2, .n = 512, .k = 2048, .npad = 512 };
    const u: qmmf.Weight = .{ .mode = .e2m3, .codes = 3, .scales = 4, .n = 512, .k = 2048, .npad = 512 };
    const d: qmmf.Weight = .{ .mode = .e2m3, .codes = 5, .scales = 6, .n = 2048, .k = 512, .npad = 2048 };
    const sh: Shared = .{ .gate = g, .up = u, .down = d, .act = 7, .y = 8, .ldy = 9 * 2048 };
    try std.testing.expect(fits(sh, 1, 2048));
    try std.testing.expect(fits(sh, 64, 2048));
    try std.testing.expect(!fits(sh, 65, 2048));
    try std.testing.expectEqual(@as(u32, 64), extraGu(sh));
    try std.testing.expectEqual(@as(u32, 32), extraDown(2048));
    var fp4 = sh;
    fp4.gate.mode = .fp4;
    fp4.up.mode = .fp4;
    fp4.down.mode = .fp4;
    try std.testing.expect(!fits(fp4, 1, 2048));
}
