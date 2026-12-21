//! CUDA ABI structs, kernel handles, and launch wrappers for Pixtral 30-layer ViT vision ops.
const std = @import("std");
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

const Stream = cuda.Stream;
const Ref = kt.Ref;
const Args = cuda.Args;
const launch = cuda.launch.launch;

pub const ScatterVisArgs = extern struct {
    count: u32,
    D: u32,
    dst_off: u32,
    src_off: u32,
};

pub const VisNormArgs = extern struct {
    rows: u32,
    D: u32,
    eps: f32,
};

pub const VisAddArgs = extern struct {
    rows: u32,
    D: u32,
};

pub const VisRopeArgs = extern struct {
    N: u32,
    H: u32,
    gw: u32,
    half_mode: u32,
    theta: f32,
};

pub const VisAttnArgs = extern struct {
    N: u32,
    H: u32,
    scale: f32,
};

pub const VisSwigluArgs = extern struct {
    N: u32,
    I: u32,
};

pub const VisMergeArgs = extern struct {
    gh: u32,
    gw: u32,
    D: u32,
};

pub const VisGeluArgs = extern struct {
    total4: u32,
};

pub const Funcs = struct {
    scatter_vis_wide: cuda.Function,
    vis_rmsnorm: cuda.Function,
    vis_add_rmsnorm: cuda.Function,
    vis_add_inplace: cuda.Function,
    vis_rope2d_pack: cuda.Function,
    vis_attn: cuda.Function,
    vis_attn_mma: cuda.Function,
    vis_swiglu: cuda.Function,
    vis_patch_merge: cuda.Function,
    vis_gelu_tanh: cuda.Function,

    pub fn load(mod: cuda.Module) !Funcs {
        return .{
            .scatter_vis_wide = try mod.function("nc_scatter_vis_wide"),
            .vis_rmsnorm = try mod.function("nc_vis_rmsnorm"),
            .vis_add_rmsnorm = try mod.function("nc_vis_add_rmsnorm"),
            .vis_add_inplace = try mod.function("nc_vis_add_inplace"),
            .vis_rope2d_pack = try mod.function("nc_vis_rope2d_pack"),
            .vis_attn = try mod.function("nc_vis_attn"),
            .vis_attn_mma = try mod.function("nc_vis_attn_mma"),
            .vis_swiglu = try mod.function("nc_vis_swiglu"),
            .vis_patch_merge = try mod.function("nc_vis_patch_merge"),
            .vis_gelu_tanh = try mod.function("nc_vis_gelu_tanh"),
        };
    }
};

pub fn rmsNorm(vf: *const Funcs, s: Stream, x: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(w.ptr);
    args.add(y.ptr);
    args.add(VisNormArgs{ .rows = rows, .D = D, .eps = eps });
    try launch(vf.vis_rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn addRmsNorm(vf: *const Funcs, s: Stream, x: Ref, upd: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(upd.ptr);
    args.add(w.ptr);
    args.add(y.ptr);
    args.add(VisNormArgs{ .rows = rows, .D = D, .eps = eps });
    try launch(vf.vis_add_rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn addInplace(vf: *const Funcs, s: Stream, x: Ref, upd: Ref, rows: u32, D: u32) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(upd.ptr);
    args.add(VisAddArgs{ .rows = rows, .D = D });
    try launch(vf.vis_add_inplace, .{ .grid = .{ .x = ((D >> 2) + 255) / 256, .y = rows }, .block = .{ .x = 256 } }, s, &args);
}

pub fn rope2dPack(vf: *const Funcs, s: Stream, qkv: Ref, qh: Ref, kh: Ref, vh: Ref, N: u32, H: u32, gw: u32, theta: f32) !void {
    var args = Args{};
    args.add(qkv.ptr);
    args.add(qh.ptr);
    args.add(kh.ptr);
    args.add(vh.ptr);
    args.add(VisRopeArgs{ .N = N, .H = H, .gw = gw, .half_mode = 0, .theta = theta });
    try launch(vf.vis_rope2d_pack, .{ .grid = .{ .x = N, .y = H }, .block = .{ .x = 64 } }, s, &args);
}

pub fn attn(vf: *const Funcs, s: Stream, qh: Ref, kh: Ref, vh: Ref, out: Ref, N: u32, H: u32, scale: f32) !void {
    var args = Args{};
    args.add(qh.ptr);
    args.add(kh.ptr);
    args.add(vh.ptr);
    args.add(out.ptr);
    args.add(VisAttnArgs{ .N = N, .H = H, .scale = scale });
    if (N >= 16) {
        try launch(vf.vis_attn_mma, .{ .grid = .{ .x = (N + 63) / 64, .y = H }, .block = .{ .x = 128 } }, s, &args);
    } else {
        try launch(vf.vis_attn, .{ .grid = .{ .x = (H + 3) / 4, .y = N }, .block = .{ .x = 128 } }, s, &args);
    }
}

pub fn swiglu(vf: *const Funcs, s: Stream, gate_up: Ref, out: Ref, N: u32, I: u32) !void {
    var args = Args{};
    args.add(gate_up.ptr);
    args.add(out.ptr);
    args.add(VisSwigluArgs{ .N = N, .I = I });
    try launch(vf.vis_swiglu, .{ .grid = .{ .x = ((I >> 2) + 255) / 256, .y = N }, .block = .{ .x = 256 } }, s, &args);
}

pub fn patchMerge(vf: *const Funcs, s: Stream, x: Ref, out: Ref, gh: u32, gw: u32, D: u32) !void {
    const tokens = (gh / 2) * (gw / 2);
    var args = Args{};
    args.add(x.ptr);
    args.add(out.ptr);
    args.add(VisMergeArgs{ .gh = gh, .gw = gw, .D = D });
    try launch(vf.vis_patch_merge, .{ .grid = .{ .x = (D * 4 + 255) / 256, .y = tokens }, .block = .{ .x = 256 } }, s, &args);
}

pub fn geluTanh(vf: *const Funcs, s: Stream, x: Ref, total4: u32) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(VisGeluArgs{ .total4 = total4 });
    try launch(vf.vis_gelu_tanh, .{ .grid = .{ .x = (total4 + 255) / 256 }, .block = .{ .x = 256 } }, s, &args);
}

pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @intCast((u >> 16) | 0x0040);
    const r = u +% 0x7FFF +% ((u >> 16) & 1);
    return @intCast(r >> 16);
}

test "nemochonk cuda vision arg structs match CUDA ABI" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(ScatterVisArgs));
    try t.expectEqual(@as(usize, 12), @sizeOf(VisNormArgs));
    try t.expectEqual(@as(usize, 8), @sizeOf(VisAddArgs));
    try t.expectEqual(@as(usize, 20), @sizeOf(VisRopeArgs));
    try t.expectEqual(@as(usize, 12), @sizeOf(VisAttnArgs));
    try t.expectEqual(@as(usize, 8), @sizeOf(VisSwigluArgs));
    try t.expectEqual(@as(usize, 12), @sizeOf(VisMergeArgs));
    try t.expectEqual(@as(usize, 4), @sizeOf(VisGeluArgs));
    try t.expectEqual(@as(u16, 0x3F80), f32ToBf16(1.0));
    try t.expectEqual(@as(u16, 0xC000), f32ToBf16(-2.0));
    try t.expectEqual(@as(u16, 0x0000), f32ToBf16(0.0));
}
