//! Fused single-pass prefill mHC site+finish and native CUDA post-only (mhc_pf_fused.cuh in dsv41_mhc_pf).

const std = @import("std");
const cuda = @import("cuda");
const fitShared = cuda.qlinear.block.experts.fitShared;
const Ops = @import("kernels_ops.zig").Ops;

pub const D: u32 = 5120;
pub const BM: u32 = 4;
pub const NT: u32 = 512;
pub const POST_NT: u32 = 256;
pub const MAXW: u32 = 8;
pub const smem: u32 = 98752; // CS 40960 + PSM 48000 + 2*XS 8704 + GS 1088 (<= 101376 B on sm_120/sm_121)

pub const Error = error{ Shape, Unsupported };

pub const FusedArgs = extern struct {
    x: u64 = 0,
    xs: i64 = 0,
    xout: u64 = 0,
    g: u64 = 0,
    gr: i64 = 0,
    g1: u64 = 0,
    post: u64 = 0,
    comb: u64 = 0,
    pre: u64 = 0,
    @"fn": u64 = 0,
    base: u64 = 0,
    scale: u64 = 0,
    nw: u64 = 0,
    out: u64 = 0,
    os: i64 = 0,
    opre: u64 = 0,
    opost: u64 = 0,
    ocomb: u64 = 0,
    tap: u64 = 0,
    ts: i64 = 0,
    R: c_int = 0,
    world: c_int = 1,
    gbf16: c_int = 0,
    nwbf16: c_int = 0,
    eps: f32 = 0,
    hc_eps: f32 = 0,
    post_alpha: f32 = 0,
    iters: c_int = 0,
};

pub const PostArgs = extern struct {
    x: u64 = 0,
    xs: i64 = 0,
    xout: u64 = 0,
    g: u64 = 0,
    gr: i64 = 0,
    g1: u64 = 0,
    post: u64 = 0,
    comb: u64 = 0,
    R: c_int = 0,
    world: c_int = 1,
    gbf16: c_int = 0,
    _pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(FusedArgs) == 192 and @offsetOf(FusedArgs, "R") == 160 and @offsetOf(FusedArgs, "iters") == 188);
    std.debug.assert(@sizeOf(PostArgs) == 80 and @offsetOf(PostArgs, "R") == 64 and @offsetOf(PostArgs, "_pad") == 76);
}

pub const Instance = struct { case: u32, post: bool, coll: u32, tap: bool };

/// (POST, COLL, TAP) by case = mode * 2 + tap (mode 0 boundary, 1 site1, 2 site2).
pub const instances = [_]Instance{
    .{ .case = 0, .post = true, .coll = 2, .tap = false },
    .{ .case = 1, .post = true, .coll = 2, .tap = true },
    .{ .case = 2, .post = false, .coll = 1, .tap = false },
    .{ .case = 4, .post = false, .coll = 2, .tap = false },
};

pub const post_symbol: [:0]const u8 = "_ZN12dsv41_mhc_pf16post_only_kernelENS_8PostArgsE";

pub fn symbol(comptime i: usize) [:0]const u8 {
    const s = instances[i];
    return std.fmt.comptimePrint(
        "_ZN12dsv41_mhc_pf18site_finish_kernelILb{d}ELi{d}ELb{d}EEEvNS_9FusedArgsE",
        .{ @intFromBool(s.post), s.coll, @intFromBool(s.tap) },
    );
}

pub fn instance(a: FusedArgs, mode: u32, tap: bool) Error!usize {
    if (a.R < 1 or a.world < 1 or a.world > @as(c_int, @intCast(MAXW)) or (tap and mode != 0)) return error.Shape;
    if (mode == 0 and a.g1 != 0 and a.world != 2) return error.Shape;
    const case = mode * 2 + @intFromBool(tap);
    for (instances, 0..) |s, i| if (s.case == case) return i;
    return error.Unsupported;
}

pub const Set = struct {
    site: [instances.len]cuda.Function,
    post: cuda.Function,
};

/// Resolves the fused and post-only kernels in `m`, or returns null if absent or opt-in SMEM is too small.
pub fn load(m: cuda.Module, optin: u32) !?Set {
    var s: Set = undefined;
    inline for (0..instances.len) |i| {
        const name = symbol(i);
        s.site[i] = m.function(name) catch return null;
        if (!try fitShared(s.site[i], name, smem, optin)) return null;
    }
    s.post = m.function(post_symbol) catch return null;
    return s;
}

pub fn siteFinish(o: Ops, a: FusedArgs, mode: u32, tap: bool) !void {
    const set = o.f.mhc_pf_fused orelse return error.Unsupported;
    const i = try instance(a, mode, tap);
    var args: cuda.Args = .{};
    args.add(a);
    const R: usize = @intCast(a.R);
    try o.go(set.site[i], .{ (R + BM - 1) / BM, 1, 1 }, NT, smem, null, &args);
}

pub fn postOnly(o: Ops, a: PostArgs) !void {
    const set = o.f.mhc_pf_fused orelse return error.Unsupported;
    if (a.R < 1 or a.world < 1 or a.world > @as(c_int, @intCast(MAXW))) return error.Shape;
    if (a.g1 != 0 and a.world != 2) return error.Shape;
    var args: cuda.Args = .{};
    args.add(a);
    const items: usize = @as(usize, @intCast(a.R)) * (D / 8);
    try o.go(set.post, .{ (items + POST_NT - 1) / POST_NT, 1, 1 }, POST_NT, 0, null, &args);
}

test "mhc_pf_fused: ABI layout, SMEM bound, symbols and instance selection" {
    const t = std.testing;
    try t.expect(smem == 98752 and smem <= 101376);
    try t.expectEqual(@as(usize, 0), try instance(.{ .R = 8064, .world = 2 }, 0, false));
    try t.expectEqual(@as(usize, 1), try instance(.{ .R = 8064, .world = 2 }, 0, true));
    try t.expectEqual(@as(usize, 2), try instance(.{ .R = 8064, .world = 1 }, 1, false));
    try t.expectEqual(@as(usize, 3), try instance(.{ .R = 8064, .world = 2, .g1 = 1 }, 2, false));
    try t.expectError(error.Shape, instance(.{ .R = 0 }, 0, false));
    try t.expectError(error.Shape, instance(.{ .R = 4, .world = 9 }, 0, false));
    try t.expectError(error.Shape, instance(.{ .R = 4, .world = 1, .g1 = 1 }, 0, false));
    try t.expectError(error.Shape, instance(.{ .R = 4 }, 1, true));
    try t.expectError(error.Unsupported, instance(.{ .R = 4 }, 3, false));
    try t.expectEqualStrings("_ZN12dsv41_mhc_pf18site_finish_kernelILb1ELi2ELb0EEEvNS_9FusedArgsE", symbol(0));
    try t.expectEqualStrings("_ZN12dsv41_mhc_pf18site_finish_kernelILb1ELi2ELb1EEEvNS_9FusedArgsE", symbol(1));
    try t.expectEqualStrings("_ZN12dsv41_mhc_pf18site_finish_kernelILb0ELi1ELb0EEEvNS_9FusedArgsE", symbol(2));
    try t.expectEqualStrings("_ZN12dsv41_mhc_pf18site_finish_kernelILb0ELi2ELb0EEEvNS_9FusedArgsE", symbol(3));
}
