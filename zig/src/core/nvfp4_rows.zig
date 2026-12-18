//! Borrowed NVFP4 table rows: decode requested mapped rows to BF16 without expanding the table.
const std = @import("std");
const Tensor = @import("safetensors.zig").Tensor;
const quant = @import("quant/quant.zig");

pub const Error = error{ BadNvfp4Table, BadNvfp4Rows, AliasedNvfp4Rows };

const e2m1_f32_lut = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

const e4m3_f32_lut: [256]f32 = blk: {
    @setEvalBranchQuota(100_000);
    var lut: [256]f32 = undefined;
    for (0..256) |i| lut[i] = @floatCast(quant.fp8.e4m3(@intCast(i)));
    break :blk lut;
};

inline fn bf16Vec16(v: @Vector(16, f32)) @Vector(16, u16) {
    const bits: @Vector(16, u32) = @bitCast(v);
    const exp_mask: @Vector(16, u32) = @splat(0x7F80_0000);
    const man_mask: @Vector(16, u32) = @splat(0x007F_FFFF);
    const zero: @Vector(16, u32) = @splat(0);
    const is_nan = ((bits & exp_mask) == exp_mask) & ((bits & man_mask) != zero);
    const lsb = (bits >> @splat(16)) & @as(@Vector(16, u32), @splat(1));
    const rounded = (bits +% @as(@Vector(16, u32), @splat(0x7FFF)) +% lsb) >> @splat(16);
    const nan_bits = (bits >> @splat(16)) | @as(@Vector(16, u32), @splat(0x40));
    return @truncate(@select(u32, is_nan, nan_bits, rounded));
}

pub const Table = struct {
    codes: []const u8,
    scales: []const u8,
    rows: usize,
    width: usize,
    global: f32,

    /// Borrow exact row-major U8 codes and E4M3 scales per 16 values; the caller retains the maps.
    pub fn init(weight: Tensor, scales: Tensor, global: f32) Error!Table {
        if (weight.rank != 2 or weight.dtype != .u8 or weight.dim(0) == 0 or weight.dim(1) == 0)
            return error.BadNvfp4Table;
        const width = std.math.mul(usize, weight.dim(1), 2) catch return error.BadNvfp4Table;
        const size = std.math.mul(usize, weight.dim(0), weight.dim(1)) catch return error.BadNvfp4Table;
        if (width % 16 != 0 or weight.bytes.len != size or !std.math.isFinite(global)) return error.BadNvfp4Table;
        if (!scales.is(.f8_e4m3, &.{ weight.dim(0), width / 16 }) or scales.bytes.len != size / 8)
            return error.BadNvfp4Table;
        return .{ .codes = weight.bytes, .scales = scales.bytes, .rows = weight.dim(0), .width = width, .global = global };
    }

    /// Token-major requested rows, with FP32 products rounded once to BF16 (SIMD 16-wide, 0-ULP exact).
    pub fn gather(t: Table, ids: []const usize, out: []u16) Error!void {
        const count = std.math.mul(usize, ids.len, t.width) catch return error.BadNvfp4Rows;
        if (out.len != count) return error.BadNvfp4Rows;
        for (ids) |id| if (id >= t.rows) return error.BadNvfp4Rows;
        const bytes = std.mem.sliceAsBytes(out);
        if (overlaps(bytes, t.codes) or overlaps(bytes, t.scales) or overlaps(bytes, std.mem.sliceAsBytes(ids)))
            return error.AliasedNvfp4Rows;
        const blocks = t.width / 16;
        const row_code_bytes = t.width / 2;
        const g_vec: @Vector(16, f32) = @splat(t.global);
        for (ids, 0..) |id, row| {
            const c_row = t.codes[id * row_code_bytes ..][0..row_code_bytes];
            const s_row = t.scales[id * blocks ..][0..blocks];
            const d_row = out[row * t.width ..][0..t.width];
            for (0..blocks) |blk| {
                const b_vec: @Vector(16, f32) = @splat(e4m3_f32_lut[s_row[blk]]);
                const c8 = c_row[blk * 8 ..][0..8];
                var a_arr: [16]f32 = undefined;
                inline for (0..8) |j| {
                    const byte = c8[j];
                    a_arr[j * 2] = e2m1_f32_lut[byte & 0x0F];
                    a_arr[j * 2 + 1] = e2m1_f32_lut[byte >> 4];
                }
                const a_vec: @Vector(16, f32) = a_arr;
                const prod = a_vec * b_vec;
                const out_vec = bf16Vec16(prod * g_vec);
                d_row[blk * 16 ..][0..16].* = out_vec;
            }
        }
    }
};

fn overlaps(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}

test {
    _ = @import("nvfp4_rows_test.zig");
}
