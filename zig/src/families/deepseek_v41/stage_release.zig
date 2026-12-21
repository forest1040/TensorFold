//! The rank's release weights as stored bytes: row and column cuts of FP8, BF16 and MXFP4 matrices, never decoded.
const std = @import("std");
const plan = @import("plan.zig");
const names = @import("names.zig");
const Pack = @import("pack.zig").Pack;
const Info = @import("pack.zig").Info;
const Share = @import("partition.zig").Share;

const Io = std.Io;

/// Rows `rows` and bytes `cols` of a row-major tensor whose rows hold `row_bytes` bytes, into `out` (rows x cols.len).
pub fn cut(io: Io, pack: *const Pack, gpa: std.mem.Allocator, info: Info, row_bytes: u64, rows: Share, cols: Share, out: []u8) !void {
    if (cols.lo + cols.len > row_bytes or out.len != @as(u64, rows.len) * cols.len) return error.UnexpectedShape;
    if (cols.lo == 0 and cols.len == row_bytes) return pack.read(io, info, .{ .offset = rows.lo * row_bytes, .len = out.len }, out);
    // whole rows a block at a time, then their columns: one read for many short runs
    const per: u64 = @max(1, (16 << 20) / row_bytes);
    const tmp = try gpa.alloc(u8, @intCast(@min(per, rows.len) * row_bytes));
    defer gpa.free(tmp);
    var r: u64 = 0;
    while (r < rows.len) {
        const k = @min(per, rows.len - r);
        try pack.read(io, info, .{ .offset = (rows.lo + r) * row_bytes, .len = k * row_bytes }, tmp[0 .. k * row_bytes]);
        for (0..k) |i| @memcpy(out[(r + i) * cols.len ..][0..cols.len], tmp[i * row_bytes + cols.lo ..][0..cols.len]);
        r += k;
    }
}

fn div(s: Share, d: u32) Share {
    return .{ .lo = s.lo / d, .len = s.len / d };
}

/// A release group's images: `w` its codes or BF16 values [rows][cols], `s` its FP8 block scales (empty for BF16).
pub const GroupImage = struct {
    w: []align(16) u8,
    s: []align(16) u8,

    pub fn deinit(g: *GroupImage, gpa: std.mem.Allocator) void {
        gpa.free(g.w);
        gpa.free(g.s);
    }
};

pub fn group(gpa: std.mem.Allocator, io: Io, pack: *const Pack, form: plan.Form) !GroupImage {
    switch (form) {
        .fp8_block => |f| {
            const w = try gpa.alignedAlloc(u8, .@"16", @as(usize, f.rows.len) * f.cols.len);
            errdefer gpa.free(w);
            try cut(io, pack, gpa, f.weight, f.k, f.rows, f.cols, w);
            const s = try gpa.alignedAlloc(u8, .@"16", @as(usize, f.rows.len / 32) * (f.cols.len / 32));
            errdefer gpa.free(s);
            try cut(io, pack, gpa, f.scale, (f.k + 31) / 32, div(f.rows, 32), div(f.cols, 32), s);
            return .{ .w = w, .s = s };
        },
        .int8_g32 => |f| {
            const w = try gpa.alignedAlloc(u8, .@"16", @as(usize, f.rows.len) * f.cols.len);
            errdefer gpa.free(w);
            try cut(io, pack, gpa, f.weight, f.k, f.rows, f.cols, w);
            const s_cols: Share = .{ .lo = 2 * (f.cols.lo / 32), .len = 2 * (f.cols.len / 32) };
            const s = try gpa.alignedAlloc(u8, .@"16", @as(usize, f.rows.len) * s_cols.len);
            errdefer gpa.free(s);
            try cut(io, pack, gpa, f.scale, 2 * @as(u64, f.k / 32), f.rows, s_cols, s);
            return .{ .w = w, .s = s };
        },
        .hi6_lut64 => |f| {
            const pk = @import("pack.zig");
            if (f.k == 0 or (f.k & 127) != 0 or (f.cols.lo & 127) != 0 or (f.cols.len & 127) != 0 or
                f.rows.len == 0 or f.cols.len == 0 or
                f.rows.lo + f.rows.len > f.n or f.cols.lo + f.cols.len > f.k)
            {
                return error.UnexpectedShape;
            }
            if (f.meta.rotation != 0 and (f.cols.lo != 0 or f.cols.len != f.k)) {
                return error.SplitNotOnBlocks;
            }
            const need_full_codes: u64 = @as(u64, f.n) * @as(u64, f.k >> 2) * 3;
            const need_full_scales: u64 = 64 + @as(u64, f.n) * @as(u64, f.k >> 7) * 2;
            if (f.meta.data_bytes != need_full_codes or f.meta.scale_bytes != need_full_scales or f.meta.aux_bytes != 0) {
                return error.BadScales;
            }
            const data_info: Info = .{
                .file = f.meta.file,
                .dtype = .u8,
                .rank = 1,
                .shape = .{ @intCast(f.meta.data_bytes), 1, 1, 1, 1 },
                .start = f.meta.data_offset,
                .nbytes = f.meta.data_bytes,
            };
            const scale_info: Info = .{
                .file = f.meta.file,
                .dtype = .u8,
                .rank = 1,
                .shape = .{ @intCast(f.meta.scale_bytes), 1, 1, 1, 1 },
                .start = f.meta.scale_offset,
                .nbytes = f.meta.scale_bytes,
            };
            const dst_lo_bytes: usize = @intCast(f.cols.len >> 1);
            const dst_hi_bytes: usize = @intCast(f.cols.len >> 2);
            const dst_row_bytes: usize = dst_lo_bytes + dst_hi_bytes;
            const dst_sc_row: usize = @intCast((f.cols.len >> 7) * 2);
            const w = try gpa.alignedAlloc(u8, .@"16", @as(usize, f.rows.len) * dst_row_bytes);
            errdefer gpa.free(w);
            const s = try gpa.alignedAlloc(u8, .@"16", 64 + @as(usize, f.rows.len) * dst_sc_row);
            errdefer gpa.free(s);
            try pack.read(io, scale_info, .{ .offset = 0, .len = 64 }, s[0..64]);
            if (f.cols.lo == 0 and f.cols.len == f.k) {
                try pack.read(io, data_info, .{ .offset = @as(u64, f.rows.lo) * dst_row_bytes, .len = w.len }, w);
                try pack.read(io, scale_info, .{ .offset = 64 + @as(u64, f.rows.lo) * dst_sc_row, .len = s.len - 64 }, s[64..]);
            } else {
                const src_lo_bytes: u64 = f.k >> 1;
                const src_hi_bytes: u64 = f.k >> 2;
                const src_row_bytes: u64 = src_lo_bytes + src_hi_bytes;
                const src_sc_row: u64 = (f.k >> 7) * 2;
                const lo_off: usize = @intCast(f.cols.lo >> 1);
                const hi_off: usize = @intCast(f.cols.lo >> 2);
                const sc_off: usize = @intCast((f.cols.lo >> 7) * 2);
                const tmp_w = try gpa.alloc(u8, @intCast(src_row_bytes));
                defer gpa.free(tmp_w);
                const tmp_s = try gpa.alloc(u8, @intCast(src_sc_row));
                defer gpa.free(tmp_s);
                for (0..f.rows.len) |r| {
                    const row_idx: u64 = f.rows.lo + r;
                    try pack.read(io, data_info, .{ .offset = row_idx * src_row_bytes, .len = src_row_bytes }, tmp_w);
                    const dst_row = w[r * dst_row_bytes ..][0..dst_row_bytes];
                    @memcpy(dst_row[0..dst_lo_bytes], tmp_w[lo_off..][0..dst_lo_bytes]);
                    @memcpy(dst_row[dst_lo_bytes..dst_row_bytes], tmp_w[@as(usize, @intCast(src_lo_bytes)) + hi_off ..][0..dst_hi_bytes]);
                    try pack.read(io, scale_info, .{ .offset = 64 + row_idx * src_sc_row, .len = src_sc_row }, tmp_s);
                    @memcpy(s[64 + r * dst_sc_row ..][0..dst_sc_row], tmp_s[sc_off..][0..dst_sc_row]);
                }
            }
            try pk.validateHi6LutAndScales(s, f.rows.len, f.cols.len);
            return .{ .w = w, .s = s };
        },
        .bf16 => |f| {
            const w = try gpa.alignedAlloc(u8, .@"16", 2 * @as(usize, f.rows.len) * f.cols.len);
            errdefer gpa.free(w);
            try cut(io, pack, gpa, f.weight, 2 * @as(u64, f.k), f.rows, .{ .lo = 2 * f.cols.lo, .len = 2 * f.cols.len }, w);
            return .{ .w = w, .s = try gpa.alignedAlloc(u8, .@"16", 0) };
        },
        .bf16_c12 => |f| {
            const c12 = @import("core").sioq_c12;
            const blob = try gpa.alloc(u8, @intCast(f.blob.nbytes));
            defer gpa.free(blob);
            try pack.read(io, f.blob, .{ .offset = 0, .len = f.blob.nbytes }, blob);
            if (f.cols.lo == 0 and f.cols.len == f.k) {
                const w = try gpa.alignedAlloc(u8, .@"16", 2 * @as(usize, f.rows.len) * f.cols.len);
                errdefer gpa.free(w);
                try c12.decodeRowSlice(blob, f.k, f.rows.lo, f.rows.len, std.mem.bytesAsSlice(u16, w));
                return .{ .w = w, .s = try gpa.alignedAlloc(u8, .@"16", 0) };
            }
            const full_rows = try gpa.alloc(u16, @as(usize, f.rows.len) * f.k);
            defer gpa.free(full_rows);
            try c12.decodeRowSlice(blob, f.k, f.rows.lo, f.rows.len, full_rows);
            const w = try gpa.alignedAlloc(u8, .@"16", 2 * @as(usize, f.rows.len) * f.cols.len);
            errdefer gpa.free(w);
            const dst = std.mem.bytesAsSlice(u16, w);
            for (0..f.rows.len) |r| {
                @memcpy(dst[r * f.cols.len ..][0..f.cols.len], full_rows[r * f.k + f.cols.lo ..][0..f.cols.len]);
            }
            return .{ .w = w, .s = try gpa.alignedAlloc(u8, .@"16", 0) };
        },
        .exl3 => return error.UnexpectedTensor,
    }
}

/// A routed projection's images: `w` [E][rows][cols/2] E2M1 pairs, `s` [E][rows][cols/32] E8M0, expert by expert.
pub fn experts(gpa: std.mem.Allocator, io: Io, pack: *const Pack, block: []const u8, x: *const plan.ExpertsPlan) !GroupImage {
    const f = switch (x.form) {
        .mxfp4 => |m| m,
        .exl3, .sioq_cpt, .tfq6 => return error.UnexpectedTensor,
    };
    const wb = @as(usize, f.rows.len) * f.cols.len / 2;
    const sb = @as(usize, f.rows.len) * f.cols.len / 32;
    const w = try gpa.alignedAlloc(u8, .@"16", f.ids.len * wb);
    errdefer gpa.free(w);
    const s = try gpa.alignedAlloc(u8, .@"16", f.ids.len * sb);
    errdefer gpa.free(s);
    for (0..f.ids.len) |slot| {
        const e = f.ids.lo + slot;
        var nb: [160]u8 = undefined;
        var tb: [176]u8 = undefined;
        const prefix = try names.expertName(block, @intCast(e), x.proj, &nb);
        const wi = try pack.need(try std.fmt.bufPrint(&tb, "{s}.weight", .{prefix}));
        try cut(io, pack, gpa, wi, f.k / 2, f.rows, div(f.cols, 2), w[slot * wb ..][0..wb]);
        const si = try pack.need(try std.fmt.bufPrint(&tb, "{s}.scale", .{prefix}));
        try cut(io, pack, gpa, si, f.k / 32, f.rows, div(f.cols, 32), s[slot * sb ..][0..sb]);
    }
    return .{ .w = w, .s = s };
}

test "a cut of a row-major tensor takes the asked rows and byte columns, whole rows in one read" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var data: [6 * 8]u8 = undefined;
    for (&data, 0..) |*x, i| x.* = @intCast(i);
    const spec = [_]@import("pack.zig").Spec{.{ .name = "t.weight", .dtype = "U8", .shape = &.{ 6, 8 }, .fill = 0 }};
    const img = try @import("pack.zig").image(a, &spec);
    defer a.free(img);
    const at = img.len - data.len;
    @memcpy(img[at..], &data);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var p = try Pack.open(a, io, dir);
    defer p.deinit();
    const info = try p.need("t.weight");
    var out: [2 * 3]u8 = undefined;
    try cut(io, &p, a, info, 8, .{ .lo = 3, .len = 2 }, .{ .lo = 4, .len = 3 }, &out);
    try std.testing.expectEqualSlices(u8, &.{ 28, 29, 30, 36, 37, 38 }, &out);
    var rows: [2 * 8]u8 = undefined;
    try cut(io, &p, a, info, 8, .{ .lo = 1, .len = 2 }, .{ .lo = 0, .len = 8 }, &rows);
    try std.testing.expectEqualSlices(u8, data[8..24], &rows);
    try std.testing.expectError(error.UnexpectedShape, cut(io, &p, a, info, 8, .{ .lo = 0, .len = 1 }, .{ .lo = 6, .len = 3 }, out[0..3]));
}

fn pattern(t: usize, i: usize) u8 {
    return @truncate(t * 37 + i * 7 + i / 251);
}

test "release images: FP8 rows, columns and block scales, BF16 columns and MXFP4 experts cut from their stored bytes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const pk = @import("pack.zig");
    const specs = [_]pk.Spec{
        .{ .name = "f.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 64 } },
        .{ .name = "f.scale", .dtype = "F8_E8M0", .shape = &.{ 2, 2 } },
        .{ .name = "b.weight", .dtype = "BF16", .shape = &.{ 4, 8 } },
        .{ .name = "blk.ffn.experts.0.w2.weight", .dtype = "I8", .shape = &.{ 64, 32 } },
        .{ .name = "blk.ffn.experts.0.w2.scale", .dtype = "F8_E8M0", .shape = &.{ 64, 2 } },
        .{ .name = "blk.ffn.experts.1.w2.weight", .dtype = "I8", .shape = &.{ 64, 32 } },
        .{ .name = "blk.ffn.experts.1.w2.scale", .dtype = "F8_E8M0", .shape = &.{ 64, 2 } },
    };
    const sizes = [_]usize{ 64 * 64, 4, 2 * 32, 64 * 32, 64 * 2, 64 * 32, 64 * 2 };
    const img = try pk.image(a, &specs);
    defer a.free(img);
    var total: usize = 0;
    for (sizes) |n| total += n;
    var at = img.len - total;
    for (sizes, 0..) |n, t| {
        for (0..n) |i| img[at + i] = pattern(t, i);
        at += n;
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var p = try Pack.open(a, io, dir);
    defer p.deinit();
    // FP8: rows 32..63, columns 32..63, and the one scale of that 32x32 block
    var g = try group(a, io, &p, .{ .fp8_block = .{ .weight = try p.need("f.weight"), .scale = try p.need("f.scale"), .n = 64, .k = 64, .rows = .{ .lo = 32, .len = 32 }, .cols = .{ .lo = 32, .len = 32 } } });
    defer g.deinit(a);
    for (0..32) |r| for (0..32) |c| try std.testing.expectEqual(pattern(0, (32 + r) * 64 + 32 + c), g.w[r * 32 + c]);
    try std.testing.expectEqualSlices(u8, &.{pattern(1, 3)}, g.s);
    // BF16: rows 1..2, columns 2..5 (bytes 4..11 of each 16-byte row)
    var h = try group(a, io, &p, .{ .bf16 = .{ .weight = try p.need("b.weight"), .n = 4, .k = 8, .rows = .{ .lo = 1, .len = 2 }, .cols = .{ .lo = 2, .len = 4 } } });
    defer h.deinit(a);
    for (0..2) |r| for (0..8) |c| try std.testing.expectEqual(pattern(2, (1 + r) * 16 + 4 + c), h.w[r * 8 + c]);
    try std.testing.expectEqual(@as(usize, 0), h.s.len);
    // MXFP4 down: both experts' columns 32..63 = bytes 16..31 of each row and scale column 1
    const x: plan.ExpertsPlan = .{ .proj = .w2, .form = .{ .mxfp4 = .{ .count = 2, .ids = .{ .lo = 0, .len = 2 }, .n = 64, .k = 64, .rows = .{ .lo = 0, .len = 64 }, .cols = .{ .lo = 32, .len = 32 } } } };
    var e = try experts(a, io, &p, "blk", &x);
    defer e.deinit(a);
    try std.testing.expectEqual(@as(usize, 2 * 64 * 16), e.w.len);
    for (0..2) |ex| for (0..64) |r| {
        for (0..16) |c| try std.testing.expectEqual(pattern(3 + 2 * ex, r * 32 + 16 + c), e.w[(ex * 64 + r) * 16 + c]);
        try std.testing.expectEqual(pattern(4 + 2 * ex, r * 2 + 1), e.s[ex * 64 + r]);
    };
}

test "release images: INT8-g32 and lossless SC12 stage with 0-ULP roundtrip" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const pk = @import("pack.zig");
    const c12 = @import("core").sioq_c12;

    var bf16_src: [4 * 64]u16 = undefined;
    for (&bf16_src, 0..) |*v, i| v.* = @intCast(0x3C00 + (i * 19) % 512);
    const c12_buf = try a.alloc(u8, try c12.maxBytes(bf16_src.len));
    defer a.free(c12_buf);
    const c12_len = try c12.encode(&bf16_src, c12_buf);

    const specs = [_]pk.Spec{
        .{ .name = "i8.weight", .dtype = "I8", .shape = &.{ 4, 64 } },
        .{ .name = "i8.scale", .dtype = "F16", .shape = &.{ 4, 2 } },
        .{ .name = "c12.weight.c12", .dtype = "U8", .shape = &.{c12_len} },
    };
    const sizes = [_]usize{ 4 * 64, 4 * 2 * 2, c12_len };
    const img = try pk.image(a, &specs);
    defer a.free(img);
    var total: usize = 0;
    for (sizes) |n| total += n;
    var at = img.len - total;
    for (0..sizes[0]) |i| img[at + i] = pattern(7, i);
    at += sizes[0];
    for (0..sizes[1]) |i| img[at + i] = pattern(8, i);
    at += sizes[1];
    @memcpy(img[at..][0..c12_len], c12_buf[0..c12_len]);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var p = try Pack.open(a, io, dir);
    defer p.deinit();

    // INT8-g32 column slice [32..64) -> scale column 1 (bytes 2..3 of each 4-byte scale row)
    var g = try group(a, io, &p, .{ .int8_g32 = .{ .weight = try p.need("i8.weight"), .scale = try p.need("i8.scale"), .n = 4, .k = 64, .rows = .{ .lo = 1, .len = 2 }, .cols = .{ .lo = 32, .len = 32 } } });
    defer g.deinit(a);
    for (0..2) |r| {
        for (0..32) |c| try std.testing.expectEqual(pattern(7, (1 + r) * 64 + 32 + c), g.w[r * 32 + c]);
        for (0..2) |b| try std.testing.expectEqual(pattern(8, (1 + r) * 4 + 2 + b), g.s[r * 2 + b]);
    }

    // SC12 row slice [1..3) -> 0-ULP bit-exact match with bf16_src[64..192)
    var h = try group(a, io, &p, .{ .bf16_c12 = .{ .blob = try p.need("c12.weight.c12"), .n = 4, .k = 64, .rows = .{ .lo = 1, .len = 2 }, .cols = .{ .lo = 0, .len = 64 } } });
    defer h.deinit(a);
    try std.testing.expectEqualSlices(u16, bf16_src[64..192], std.mem.bytesAsSlice(u16, h.w));
}
