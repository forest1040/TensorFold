//! Opt-in native CUDA streaming top-k indexer (attn_pf_stream.cuh in dsv41_attn, TF_DSV41_ATTN_PF_CUDA + STREAM_RB=4).

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");
const fitShared = cuda.qlinear.block.experts.fitShared;

pub const symbol: [:0]const u8 = "tf_dsv41_stream_topk_rb4";
pub const NT: u32 = 512;
pub const RB: u32 = 4;
pub const H: u32 = 32;
pub const D: u32 = 128;
pub const K: u32 = 512;
pub const CAP: u32 = 1024;
pub const BT: u32 = 128;
pub const IKB: u32 = 132;
pub const smem: u32 = 87296; // IKBF 32768 + IKRAW 16896 + S/hist 4096 + BUFS/P 32768 + W 512 + meta 256

pub const Error = error{ Shape, SharedMemoryTooSmall };

/// ABI mirror of dsv41_attn::StreamArgs in attn_pf_stream.cuh.
pub const Args = extern struct {
    qi: u64 = 0,
    w: u64 = 0,
    ik: u64 = 0,
    pos: u64 = 0,
    pt: u64 = 0,
    buf: u64 = 0,
    w_stride: i64 = 0,
    R: c_int = 0,
    nsplit: c_int = 0,
    psh: c_int = 0,
    split_keys: c_int = 0,
    ratio: c_int = 0,
    _pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 80);
    std.debug.assert(@offsetOf(Args, "w_stride") == 48 and @offsetOf(Args, "R") == 56 and @offsetOf(Args, "ratio") == 72);
    std.debug.assert(smem <= 101376 and smem % 128 == 0);
}

pub fn resolve(m_attn: cuda.Module, optin: u32) !cuda.Function {
    const fun = try m_attn.function(symbol);
    if (!try fitShared(fun, symbol, smem, optin)) return error.SharedMemoryTooSmall;
    return fun;
}

pub fn validate(a: Args) Error!void {
    if (a.R < 1 or a.nsplit < 1 or a.ratio < 1 or a.w_stride < H) return error.Shape;
    if (a.split_keys < BT or (a.split_keys & @as(c_int, @intCast(BT - 1))) != 0) return error.Shape;
    if (a.psh < 0 or a.psh >= 31 or (a.psh > 0 and a.pt == 0)) return error.Shape;
    if (a.qi == 0 or a.w == 0 or a.ik == 0 or a.pos == 0 or a.buf == 0) return error.Shape;
    if ((a.qi & 15) != 0 or (a.w & 3) != 0 or (a.ik & 3) != 0 or (a.pos & 3) != 0 or (a.buf & 7) != 0) return error.Shape;
}

pub fn launch(o: ops.Ops, fun: cuda.Function, a: Args) !void {
    try validate(a);
    var args: cuda.Args = .{};
    args.add(a);
    const R: usize = @intCast(a.R);
    const ns: usize = @intCast(a.nsplit);
    try o.go(fun, .{ (R + RB - 1) / RB, ns, 1 }, NT, smem, null, &args);
}

test "attn_pf_stream: ABI layout, SMEM bound, symbol and argument validation" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 80), @sizeOf(Args));
    try t.expectEqual(@as(u32, 87296), smem);
    try t.expectEqualStrings("tf_dsv41_stream_topk_rb4", symbol);
    const base: Args = .{
        .qi = 0x100,
        .w = 0x200,
        .ik = 0x300,
        .pos = 0x400,
        .pt = 0x500,
        .buf = 0x600,
        .w_stride = 32,
        .R = 4032,
        .nsplit = 5,
        .psh = 7,
        .split_keys = 16384,
        .ratio = 2,
    };
    try validate(base);
    var ok_4b = base;
    ok_4b.ik = 0x304;
    ok_4b.pt = 0;
    ok_4b.psh = 0;
    try validate(ok_4b);
    var bad = base;
    bad.qi = 0x108;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.ik = 0x302;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.split_keys = 100;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.pt = 0;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.w_stride = 16;
    try t.expectError(error.Shape, validate(bad));
    bad = base;
    bad.ratio = 0;
    try t.expectError(error.Shape, validate(bad));
}
