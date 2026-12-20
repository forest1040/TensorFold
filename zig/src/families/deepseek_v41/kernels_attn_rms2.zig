//! Native CUDA dual-RMSNorm (attn_rms2.cuh in dsv41_attn, replacing Triton AOT _rms2 under TF_DSV41_ATTN_PF_CUDA).

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");

pub const symbol: [:0]const u8 = "tf_dsv41_attn_rms2";
pub const NT: u32 = 128;
pub const warps: u32 = NT / 32;
pub const smem: u32 = 0;

pub const Error = error{ Shape, AttnPfNotLoaded };

/// ABI mirror of dsv41_attn::Rms2Args in attn_rms2.cuh.
pub const Args = extern struct {
    xa: u64 = 0,
    wa: u64 = 0,
    oa: u64 = 0,
    xa_rs: i64 = 0,
    oa_rs: i64 = 0,
    xb: u64 = 0,
    wb: u64 = 0,
    ob: u64 = 0,
    xb_rs: i64 = 0,
    ob_rs: i64 = 0,
    inv_ka: f32 = 0,
    inv_kb: f32 = 0,
    eps: f32 = 0,
    n: c_int = 0,
    ka: c_int = 0,
    kb: c_int = 0,
    pdl: c_int = 0,
    _pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 112);
    std.debug.assert(@offsetOf(Args, "xb") == 40 and @offsetOf(Args, "inv_ka") == 80 and @offsetOf(Args, "n") == 92 and @offsetOf(Args, "pdl") == 104);
}

pub fn resolve(m_attn: cuda.Module) !cuda.Function {
    return m_attn.function(symbol);
}

pub fn validate(a: Args) Error!void {
    if (a.n < 1 or a.ka < 1 or a.kb < 1) return error.Shape;
    if (a.xa_rs < a.ka or a.oa_rs < a.ka or a.xb_rs < a.kb or a.ob_rs < a.kb) return error.Shape;
    if (a.xa == 0 or a.wa == 0 or a.oa == 0 or a.xb == 0 or a.wb == 0 or a.ob == 0) return error.Shape;
    if ((a.xa & 1) != 0 or (a.oa & 1) != 0 or (a.xb & 1) != 0 or (a.ob & 1) != 0) return error.Shape;
    if ((a.wa & 3) != 0 or (a.wb & 3) != 0) return error.Shape;
    if (a.pdl != 0 and a.pdl != 1) return error.Shape;
}

pub fn launch(o: ops.Ops, fun: cuda.Function, a: Args) !void {
    try validate(a);
    var args: cuda.Args = .{};
    args.add(a);
    const n: usize = @intCast(a.n);
    try o.go(fun, .{ (n + warps - 1) / warps, 2, 1 }, NT, smem, null, &args);
}

fn checkRow2d(t: anytype, n: i64, k: i64) error{WrongArgument}!void {
    if (t.dtype != .bf16 or t.shape.len != 2 or t.stride.len != 2 or t.shape[0] != n or t.shape[1] != k or t.stride[1] != 1) return error.WrongArgument;
}

fn checkWeight(w: anytype, k: i64) error{WrongArgument}!void {
    if (w.dtype != .f32 or w.shape.len != 1 or w.stride.len != 1 or w.shape[0] < k or w.stride[0] != 1) return error.WrongArgument;
}

/// tf_dsv41_attn_cuda_v1.rms2 replay dispatch.
pub fn ext(o: ops.Ops, set: anytype, args: anytype, kwargs: anytype, comptime rp: type) !bool {
    const s = set orelse return error.AttnPfNotLoaded;
    const c: rp.Call = .{ .args = args, .kwargs = kwargs, .names = &.{ "xa", "wa", "oa", "inv_ka", "xb", "wb", "ob", "inv_kb", "eps", "pdl" } };
    const xa = try c.tensor(0);
    const wa = try c.tensor(1);
    const oa = try c.tensor(2);
    const xb = try c.tensor(4);
    const wb = try c.tensor(5);
    const ob = try c.tensor(6);
    if (xa.shape.len != 2 or xb.shape.len != 2 or xa.shape[0] < 1 or xa.shape[1] < 1 or xb.shape[1] < 1) return error.WrongArgument;
    const n = xa.shape[0];
    const ka = xa.shape[1];
    const kb = xb.shape[1];
    try checkRow2d(xa, n, ka);
    try checkRow2d(oa, n, ka);
    try checkRow2d(xb, n, kb);
    try checkRow2d(ob, n, kb);
    try checkWeight(wa, ka);
    try checkWeight(wb, kb);
    try launch(o, s.rms2, .{
        .xa = xa.ptr,
        .wa = wa.ptr,
        .oa = oa.ptr,
        .xa_rs = xa.stride[0],
        .oa_rs = oa.stride[0],
        .xb = xb.ptr,
        .wb = wb.ptr,
        .ob = ob.ptr,
        .xb_rs = xb.stride[0],
        .ob_rs = ob.stride[0],
        .inv_ka = @floatCast(try c.float(3)),
        .inv_kb = @floatCast(try c.float(7)),
        .eps = @floatCast(try c.float(8)),
        .n = @intCast(n),
        .ka = @intCast(ka),
        .kb = @intCast(kb),
        .pdl = @intFromBool(try c.boolean(9, false)),
    });
    return true;
}

test "attn_rms2: ABI layout, symbol and argument validation" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 112), @sizeOf(Args));
    try t.expectEqualStrings("tf_dsv41_attn_rms2", symbol);
    const base: Args = .{
        .xa = 0x100,
        .wa = 0x200,
        .oa = 0x300,
        .xa_rs = 1280,
        .oa_rs = 1280,
        .xb = 0x400,
        .wb = 0x500,
        .ob = 0x600,
        .xb_rs = 512,
        .ob_rs = 512,
        .inv_ka = 1.0 / 1280.0,
        .inv_kb = 1.0 / 512.0,
        .eps = 1e-6,
        .n = 8064,
        .ka = 1280,
        .kb = 512,
    };
    try validate(base);
    var unaligned = base;
    unaligned.xa = 0x102;
    unaligned.ka = 127;
    unaligned.xa_rs = 127;
    unaligned.oa_rs = 127;
    try validate(unaligned);
    var bad = base;
    bad.n = 0;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.xa_rs = 1024;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.wa = 0x202;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.xa = 0x101;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.pdl = 2;
    try t.expectError(error.Shape, validate(bad));
}
