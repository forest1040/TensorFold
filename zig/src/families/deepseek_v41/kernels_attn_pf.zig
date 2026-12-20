//! Opt-in native CUDA CSA2/SWA prefill attention (attn_pf.cuh in dsv41_attn, TF_DSV41_ATTN_PF_CUDA).

const std = @import("std");
const cuda = @import("cuda");
const ops = @import("kernels_ops.zig");
pub const stream = @import("kernels_attn_stream.zig");
pub const rms2 = @import("kernels_attn_rms2.zig");
const fitShared = cuda.qlinear.block.experts.fitShared;

pub const name: [:0]const u8 = "TF_DSV41_ATTN_PF_CUDA";
pub const swa_symbol: [:0]const u8 = "tf_dsv41_attn_pf_swa";
pub const comp_symbol: [:0]const u8 = "tf_dsv41_attn_pf_comp";

pub const D: u32 = 512;
pub const WINDOW: u32 = 128;
pub const BMQ: u32 = 32;
pub const NT: u32 = 256;
pub const smem: u32 = 88832; // Q 32768 + KVBF 32768 + KVRAW 18432 + SC 256 + P 2048 + scratch 2560 (<= 101376)

pub const Error = error{ Shape, Unsupported, AttnPfNotLoaded, SharedMemoryTooSmall };

/// ABI mirror of dsv41_attn::PfArgs in attn_pf.cuh.
pub const Args = extern struct {
    q: u64 = 0,
    cv: u64 = 0,
    csc: u64 = 0,
    cvs: i64 = 0,
    css: i64 = 0,
    tok: u64 = 0,
    ts: i64 = 0,
    cnt: u64 = 0,
    sv: u64 = 0,
    ssc: u64 = 0,
    svs: i64 = 0,
    sss: i64 = 0,
    lo: u64 = 0,
    pos: u64 = 0,
    pt: u64 = 0,
    sink: u64 = 0,
    cs: u64 = 0,
    csst: i64 = 0,
    out: u64 = 0,
    R: c_int = 0,
    H: c_int = 0,
    ring: c_int = 0,
    psh: c_int = 0,
    hg: c_int = 0,
    or_rows: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 176);
    std.debug.assert(@offsetOf(Args, "R") == 152 and @offsetOf(Args, "or_rows") == 172);
    std.debug.assert(smem <= 101376 and smem % 128 == 0);
}

pub fn knob(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, name, raw, false);
}

pub const Set = struct {
    swa: cuda.Function,
    comp: cuda.Function,
    stream: cuda.Function,
    rms2: cuda.Function,

    pub fn resolve(m_attn: cuda.Module, optin: u32) !Set {
        const swa = try m_attn.function(swa_symbol);
        if (!try fitShared(swa, swa_symbol, smem, optin)) return error.SharedMemoryTooSmall;
        const comp = try m_attn.function(comp_symbol);
        if (!try fitShared(comp, comp_symbol, smem, optin)) return error.SharedMemoryTooSmall;
        return .{ .swa = swa, .comp = comp, .stream = try stream.resolve(m_attn, optin), .rms2 = try rms2.resolve(m_attn) };
    }
};

pub fn validate(a: Args, comp: bool) Error!void {
    if (a.R < 1 or a.H < @as(c_int, @intCast(BMQ)) or @rem(a.H, @as(c_int, @intCast(BMQ))) != 0) return error.Shape;
    if (a.ring < @as(c_int, @intCast(WINDOW)) or (a.ring & (a.ring - 1)) != 0) return error.Shape;
    if (a.hg < 0 or (a.hg > 0 and (@rem(a.H, a.hg) != 0 or a.or_rows < a.R))) return error.Shape;
    if (a.q == 0 or a.sv == 0 or a.ssc == 0 or a.lo == 0 or a.pos == 0 or a.sink == 0 or a.cs == 0 or a.out == 0) return error.Shape;
    if ((a.q & 15) != 0 or (a.out & 15) != 0) return error.Shape;
    if ((a.sv & 7) != 0 or (a.ssc & 7) != 0 or (a.svs & 7) != 0 or (a.sss & 7) != 0) return error.Shape;
    if (comp) {
        if (a.cv == 0 or a.csc == 0 or a.tok == 0 or a.cnt == 0) return error.Shape;
        if ((a.cv & 7) != 0 or (a.csc & 7) != 0 or (a.cvs & 7) != 0 or (a.css & 7) != 0 or a.ts < 0) return error.Shape;
        if (a.psh < 0 or a.psh >= 31 or (a.psh > 0 and a.pt == 0)) return error.Shape;
    }
}

pub fn launch(o: ops.Ops, set: ?Set, a: Args, comp: bool) !void {
    const s = set orelse return error.AttnPfNotLoaded;
    try validate(a, comp);
    var args: cuda.Args = .{};
    args.add(a);
    const R: usize = @intCast(a.R);
    const hb: usize = @intCast(@divTrunc(a.H, @as(c_int, @intCast(BMQ))));
    try o.go(if (comp) s.comp else s.swa, .{ R, hb, 1 }, NT, smem, null, &args);
}

test "attn_pf: ABI layout, SMEM bound, symbols, knob and argument validation" {
    _ = stream;
    _ = rms2;
    const t = std.testing;
    try t.expectEqual(@as(usize, 176), @sizeOf(Args));
    try t.expectEqual(@as(u32, 88832), smem);
    try t.expectEqualStrings("tf_dsv41_attn_pf_swa", swa_symbol);
    try t.expectEqualStrings("tf_dsv41_attn_pf_comp", comp_symbol);
    try t.expect(!try knob(null));
    try t.expect(!try knob("0"));
    try t.expect(try knob("1"));
    const base: Args = .{
        .q = 0x100,
        .cv = 0x200,
        .csc = 0x300,
        .cvs = 584,
        .css = 584,
        .tok = 0x400,
        .ts = 512,
        .cnt = 0x500,
        .sv = 0x600,
        .ssc = 0x700,
        .svs = 576,
        .sss = 8,
        .lo = 0x800,
        .pos = 0x900,
        .pt = 0xa00,
        .sink = 0xb00,
        .cs = 0xc00,
        .csst = 64,
        .out = 0xd00,
        .R = 8064,
        .H = 32,
        .ring = 8192,
        .psh = 8,
        .hg = 8,
        .or_rows = 8064,
    };
    try validate(base, true);
    var swa_ok = base;
    swa_ok.cv = 0;
    swa_ok.csc = 0;
    swa_ok.tok = 0;
    swa_ok.cnt = 0;
    swa_ok.pt = 0;
    swa_ok.psh = 0;
    try validate(swa_ok, false);
    var bad = base;
    bad.H = 24;
    try t.expectError(error.Shape, validate(bad, true));
    bad = base;
    bad.ring = 300;
    try t.expectError(error.Shape, validate(bad, false));
    bad = base;
    bad.cvs = 580;
    try t.expectError(error.Shape, validate(bad, true));
    bad = base;
    bad.pt = 0;
    try t.expectError(error.Shape, validate(bad, true));
    bad = base;
    bad.or_rows = 8000;
    try t.expectError(error.Shape, validate(bad, true));
}
