//! DeepSeek V4.1 CSA2 sparse attention on pure Metal 3.2 simdgroup_matrix (M1-M5, zero Metal 4 dependency).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const head_dim: u32 = 512;
pub const window: u32 = 128;
pub const max_selected: u32 = 512;
pub const heads_per_group: u32 = 8;
pub const mla4_heads_per_group: u32 = 4;
pub const threads: u32 = 128;
pub const merge_threads: u32 = 32;
pub const part_stride: u32 = 514;
pub const max_splits: u32 = 8;
pub const max_row_splits: u32 = 32;
pub const tg_memory: u32 = 10192;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16 };
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

const Args = extern struct { rows: u32, heads: u32, scale: f32, splits: u32 = 1 };

const single_names = [_][:0]const u8{ "tf_dsv41_attn_sgmm_f32", "tf_dsv41_attn_sgmm_bf16" };
const merge_names = [_][:0]const u8{ "tf_dsv41_attn_sgmm_merge_f32", "tf_dsv41_attn_sgmm_merge_bf16" };

pub const Pipelines = struct {
    single: [2]mtl.Pipeline,
    nax_bf16: ?mtl.Pipeline = null,
    segs: mtl.Pipeline,
    part: mtl.Pipeline,
    part_segs: mtl.Pipeline,
    merge: [2]mtl.Pipeline,
    mla4_bf16: mtl.Pipeline,
    mla4_segs: mtl.Pipeline,
    mla4_part: mtl.Pipeline,
    mla4_part_segs: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.csa2_sgmm);
    }

    /// Compile the SGMM attention pipelines from `text` (used by contract controls).
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        for (single_names, 0..) |name, i| p.single[i] = try mtl.Pipeline.init(device, lib, name, false);
        const allow_nax: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_FLASH_ATTN") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        };
        p.nax_bf16 = if (allow_nax and device.tensorUnits())
            (mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nax_bf16", false) catch null)
        else
            null;
        p.segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_segs_bf16", false);
        p.part = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_part", false);
        p.part_segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_part_segs", false);
        for (merge_names, 0..) |name, i| p.merge[i] = try mtl.Pipeline.init(device, lib, name, false);
        p.mla4_bf16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_mla4_bf16", false);
        p.mla4_segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_mla4_segs_bf16", false);
        p.mla4_part = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_mla4_part", false);
        p.mla4_part_segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_mla4_part_segs", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.single) |x| x.deinit();
        if (p.nax_bf16) |x| x.deinit();
        p.segs.deinit();
        p.part.deinit();
        p.part_segs.deinit();
        for (p.merge) |x| x.deinit();
        p.mla4_bf16.deinit();
        p.mla4_segs.deinit();
        p.mla4_part.deinit();
        p.mla4_part_segs.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.heads == 0) return error.BadAttnShape;
}

/// The softmax scale, head_dim^-0.5 in fp32.
pub fn scale() f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

/// Split-K count chosen for decode launches: saturates wide Apple Silicon GPUs at small row counts, 1 otherwise.
pub fn splitsOf(rows: u32, max_keys: u32) u32 {
    if (max_keys <= window or rows > 8) return 1;
    if (rows <= 4) return 8;
    return 4;
}

/// Bytes needed in the Split-K partials buffer for `(rows, heads, splits)`.
pub fn partBytesFor(rows: u32, heads: u32, splits: u32) usize {
    return @as(usize, rows) * splits * heads * part_stride * 4;
}

/// Bytes reserved in decode scratch for Split-K partials (`rows * splits <= max_row_splits`).
pub fn scratchBytes(heads: u32) usize {
    return @as(usize, max_row_splits) * heads * part_stride * 4;
}

fn headGroups(heads: u32) u32 {
    return (heads + heads_per_group - 1) / heads_per_group;
}

fn headGroups4(heads: u32) u32 {
    return (heads + mla4_heads_per_group - 1) / mla4_heads_per_group;
}

/// Split-K count for P8 `mla4` 4-head shared-KV absorbed-MLA vector SDPA decode.
/// Kept row-count-independent (1 = single-pass) so batch concurrency (c1 vs c4) preserves exact reduction order.
pub fn mla4SplitsOf(rows: u32, max_keys: u32) u32 {
    _ = rows;
    _ = max_keys;
    return 1;
}

fn bindSingle(e: mtl.ComputeEncoder, b: Bind, c: Call) void {
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = 1 }, 8);
}

/// Single-pass SGMM (or M5 NAX Flash on prompt rows >= 32) attention, zero scratch buffer.
pub fn encodeSingle(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    if (p.nax_bf16) |nax| {
        if (c.out == .bf16 and c.rows >= 32 and (c.heads % 16) == 0) {
            e.setPipeline(nax);
            bindSingle(e, b, c);
            e.dispatchGroups(mtl.Size.of(c.rows, c.heads / 16, 1), mtl.Size.of(threads, 1, 1));
            return;
        }
    }
    e.setPipeline(p.single[@backingInt(c.out)]);
    bindSingle(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads), 1), mtl.Size.of(threads, 1, 1));
}

/// Single-pass multi-slot SGMM decode (bf16 out, zero scratch buffer).
pub fn encodeSingleSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs);
    bindSingle(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads), 1), mtl.Size.of(threads, 1, 1));
}

/// Two-stage Split-K SGMM attention (`splits >= 2`, caller provides `parts` sized for `partBytesFor`).
pub fn encodeSplit(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, c: Call, splits: u32) !void {
    try check(c);
    if (splits < 2 or splits > max_splits) return error.BadAttnShape;
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = splits };
    e.setPipeline(p.part);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, parts }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads), splits), mtl.Size.of(threads, 1, 1));
    e.barrier();
    encodeMerge(p, e, parts, b.m, b.sk, b.cs, b.o, c, args);
}

/// Two-stage Split-K multi-slot SGMM decode (`splits >= 2`, bf16 out).
pub fn encodeSplitSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, segs: Ref, slots: Ref, c: Call, splits: u32) !void {
    try check(c);
    if (c.out != .bf16 or splits < 2 or splits > max_splits) return error.BadAttnShape;
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = splits };
    e.setPipeline(p.part_segs);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, parts }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 8);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads), splits), mtl.Size.of(threads, 1, 1));
    e.barrier();
    encodeMerge(p, e, parts, b.m, b.sk, b.cs, b.o, c, args);
}

fn encodeMerge(p: *const Pipelines, e: mtl.ComputeEncoder, parts: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref, c: Call, args: Args) void {
    e.setPipeline(p.merge[@backingInt(c.out)]);
    for ([_]Ref{ parts, m, sk, cs, o }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads, 4), mtl.Size.of(merge_threads, 1, 1));
}

/// Auto-dispatched decode: Split-K when `rows <= 8` and `max_keys > 128`, else single-pass.
pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, c: Call, max_keys: u32) !void {
    const sp = splitsOf(c.rows, max_keys);
    if (sp > 1) return encodeSplit(p, e, b, parts, c, sp);
    return encodeSingle(p, e, b, c);
}

/// Auto-dispatched multi-slot decode: Split-K when `rows <= 8` and `max_keys > 128`, else single-pass.
pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, segs: Ref, slots: Ref, c: Call, max_keys: u32) !void {
    const sp = splitsOf(c.rows, max_keys);
    if (sp > 1) return encodeSplitSegs(p, e, b, parts, segs, slots, c, sp);
    return encodeSingleSegs(p, e, b, segs, slots, c);
}

/// P8 (`mlx #5155`): single-pass 4-head shared-KV absorbed-MLA vector SDPA (bf16 out).
pub fn encodeMla4Single(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.mla4_bf16);
    bindSingle(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups4(c.heads), 1), mtl.Size.of(threads, 1, 1));
}

/// P8 (`mlx #5155`): single-pass multi-slot 4-head shared-KV absorbed-MLA vector SDPA (bf16 out).
pub fn encodeMla4SingleSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.mla4_segs);
    bindSingle(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups4(c.heads), 1), mtl.Size.of(threads, 1, 1));
}

/// P8 (`mlx #5155`): Split-K 4-head shared-KV absorbed-MLA vector SDPA (`splits >= 2`, bf16 out).
pub fn encodeMla4Split(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, c: Call, splits: u32) !void {
    try check(c);
    if (c.out != .bf16 or splits < 2 or splits > max_splits) return error.BadAttnShape;
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = splits };
    e.setPipeline(p.mla4_part);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, parts }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups4(c.heads), splits), mtl.Size.of(threads, 1, 1));
    e.barrier();
    encodeMerge(p, e, parts, b.m, b.sk, b.cs, b.o, c, args);
}

/// P8 (`mlx #5155`): Split-K multi-slot 4-head shared-KV absorbed-MLA vector SDPA (`splits >= 2`, bf16 out).
pub fn encodeMla4SplitSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, segs: Ref, slots: Ref, c: Call, splits: u32) !void {
    try check(c);
    if (c.out != .bf16 or splits < 2 or splits > max_splits) return error.BadAttnShape;
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = splits };
    e.setPipeline(p.mla4_part_segs);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, parts }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 8);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups4(c.heads), splits), mtl.Size.of(threads, 1, 1));
    e.barrier();
    encodeMerge(p, e, parts, b.m, b.sk, b.cs, b.o, c, args);
}

/// Auto-dispatched P8 `mla4` decode (single-pass or Split-K).
pub fn encodeMla4Decode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, c: Call, max_keys: u32) !void {
    const sp = mla4SplitsOf(c.rows, max_keys);
    if (sp > 1) return encodeMla4Split(p, e, b, parts, c, sp);
    return encodeMla4Single(p, e, b, c);
}

/// Auto-dispatched P8 `mla4` multi-slot decode (single-pass or Split-K).
pub fn encodeMla4DecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, segs: Ref, slots: Ref, c: Call, max_keys: u32) !void {
    const sp = mla4SplitsOf(c.rows, max_keys);
    if (sp > 1) return encodeMla4SplitSegs(p, e, b, parts, segs, slots, c, sp);
    return encodeMla4SingleSegs(p, e, b, segs, slots, c);
}

test "csa2 sgmm split selection stays inside the decode partials budget" {
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16 }) |rows| {
        const sp = splitsOf(rows, 512);
        try std.testing.expect(sp >= 1 and sp <= max_splits);
        try std.testing.expect(rows * sp <= max_row_splits or sp == 1);
        try std.testing.expectEqual(@as(u32, 1), splitsOf(rows, 0));
        try std.testing.expectEqual(@as(u32, 1), splitsOf(rows, window));
        for ([_]u32{ 0, 64, window, 512 }) |mk| {
            const msp = mla4SplitsOf(rows, mk);
            try std.testing.expect(msp >= 1 and msp <= max_splits);
            try std.testing.expect(rows * msp <= max_row_splits or msp == 1);
        }
    }
}

test "dsv41 csa2 mla4 D=512 vector SDPA single-pass and Split-K GPU parity" {
    const t = std.testing;
    const csa2 = @import("csa2_attn.zig");
    const device = mtl.Device.init() catch return;
    const queue = try device.queue();
    var ref_p = try csa2.Pipelines.load(device);
    defer ref_p.deinit();
    var sp = try Pipelines.load(device);
    defer sp.deinit();

    const rows: u32 = 3;
    const heads: u32 = 16;
    const win_rows: u32 = window;
    const comp_rows: u32 = 300;
    const sh = mtl.ResourceOptions.shared;

    var bq = try device.buffer(2 * @as(usize, rows) * heads * head_dim, sh);
    defer bq.deinit();
    var bw = try device.buffer(2 * @as(usize, win_rows) * head_dim, sh);
    defer bw.deinit();
    var bc = try device.buffer(2 * @as(usize, comp_rows) * head_dim, sh);
    defer bc.deinit();
    var bi = try device.buffer(4 * @as(usize, rows) * max_selected, sh);
    defer bi.deinit();
    var bm = try device.buffer(@sizeOf(csa2.Meta) * rows, sh);
    defer bm.deinit();
    var bsk = try device.buffer(4 * heads, sh);
    defer bsk.deinit();
    var bcs = try device.buffer(4 * 256 * 64, sh);
    defer bcs.deinit();
    var bo_ref = try device.buffer(2 * @as(usize, rows) * heads * head_dim, sh);
    defer bo_ref.deinit();
    var bo_single = try device.buffer(2 * @as(usize, rows) * heads * head_dim, sh);
    defer bo_single.deinit();
    var bo_split = try device.buffer(2 * @as(usize, rows) * heads * head_dim, sh);
    defer bo_split.deinit();
    var bparts = try device.buffer(partBytesFor(rows, heads, 4), sh);
    defer bparts.deinit();

    var prng = std.Random.DefaultPrng.init(0xD541_5155);
    const rng = prng.random();
    const toBf16 = struct {
        fn f(v: f32) u16 {
            const bits: u32 = @bitCast(v);
            return @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
        }
    }.f;
    const fromBf16 = struct {
        fn f(bits: u16) f32 {
            return @bitCast(@as(u32, bits) << 16);
        }
    }.f;

    for (bq.slice(u16, rows * heads * head_dim)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    for (bw.slice(u16, win_rows * head_dim)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    for (bc.slice(u16, comp_rows * head_dim)) |*v| v.* = toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    for (bsk.slice(f32, heads)) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.25;
    const cs = bcs.slice(f32, 256 * 64);
    for (0..256) |pos| {
        for (0..32) |p| {
            const ang: f32 = @as(f32, @floatFromInt(pos)) * 0.03 * @as(f32, @floatFromInt(p + 1));
            cs[pos * 64 + p] = @cos(ang);
            cs[pos * 64 + 32 + p] = @sin(ang);
        }
    }
    const sel = bi.slice(i32, rows * max_selected);
    @memset(sel, -1);
    for (0..rows) |r| {
        for (0..200) |j| sel[r * max_selected + j] = if ((j % 17) == 0) -1 else @intCast((j * 7 + r * 13) % comp_rows);
    }
    const meta = bm.slice(csa2.Meta, rows);
    meta[0] = .{ .pos = 150, .wofs = 0, .wbase = -1, .cofs = 0, .ncomp = 200, .rope = 0, .wlo = 0 };
    meta[1] = .{ .pos = 40, .wofs = 0, .wbase = 0, .cofs = 0, .ncomp = 0, .rope = 0, .wlo = 0 };
    meta[2] = .{ .pos = 200, .wofs = 0, .wbase = -1, .cofs = 0, .ncomp = 200, .rope = 0, .wlo = 100 };

    const ref_bind: csa2.Bind = .{
        .q = .{ .buf = bq },
        .w = .{ .buf = bw },
        .c = .{ .buf = bc },
        .i = .{ .buf = bi },
        .m = .{ .buf = bm },
        .sk = .{ .buf = bsk },
        .cs = .{ .buf = bcs },
        .o = .{ .buf = bo_ref },
    };
    const mla_single_bind: Bind = .{
        .q = .{ .buf = bq },
        .w = .{ .buf = bw },
        .c = .{ .buf = bc },
        .i = .{ .buf = bi },
        .m = .{ .buf = bm },
        .sk = .{ .buf = bsk },
        .cs = .{ .buf = bcs },
        .o = .{ .buf = bo_single },
    };
    var mla_split_bind = mla_single_bind;
    mla_split_bind.o = .{ .buf = bo_split };

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    try csa2.encodeDecodeComp(&ref_p, enc, ref_bind, .{ .rows = rows, .heads = heads, .out = .bf16 }, 200);
    try encodeMla4Single(&sp, enc, mla_single_bind, .{ .rows = rows, .heads = heads, .out = .bf16 });
    try encodeMla4Split(&sp, enc, mla_split_bind, .{ .buf = bparts }, .{ .rows = rows, .heads = heads, .out = .bf16 }, 4);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |_| return error.CommandBufferFailed;

    const n_out = rows * heads * head_dim;
    const r_out = bo_ref.slice(u16, n_out);
    const s_out = bo_single.slice(u16, n_out);
    const k_out = bo_split.slice(u16, n_out);
    var max_err_single: f32 = 0;
    var max_err_split: f32 = 0;
    for (r_out, s_out, k_out) |rb, sb, kb| {
        const rv = fromBf16(rb);
        const sv = fromBf16(sb);
        const kv = fromBf16(kb);
        try t.expect(std.math.isFinite(sv) and std.math.isFinite(kv));
        max_err_single = @max(max_err_single, @abs(rv - sv));
        max_err_split = @max(max_err_split, @abs(rv - kv));
    }
    try t.expect(max_err_single <= 1e-2);
    try t.expect(max_err_split <= 1e-2);
}
