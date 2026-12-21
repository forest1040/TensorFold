//! Lossless C12 (`"SC12"`) 12.25-bit BF16 exponent-mantissa codec.
//!
//! Byte-for-byte compatible with `sioq_bf16_c12_encode` / `sioq_bf16_c12_decode`
//! in `sioq/src/core/sioq_v093_codecs.c` (gufo #2002 / W2 P5):
//!   [0..3]   u32 magic = 0x32314353 ("SC12" LE)
//!   [4..5]   u16 version = 1
//!   [6..7]   u16 flags = 0
//!   [8..15]  u64 n_elems
//!   [16 .. + n_blocks]         u8 base_exp[n_blocks]          (n_blocks = ceil(n_elems / 32))
//!   [.. + n_blocks * 16]       u8 delta4[n_blocks * 16]       (low nibble = even, high = odd)
//!   [.. + n_elems]             u8 sign_mant[n_elems]          (bit7=sign, bits6..0=mantissa)
//!   [.. + 4]                   u32 esc_count
//!   [.. + esc_count]           u8 esc_exps[esc_count]
//!
//! Nibble encoding for element exponent `exp`:
//!   - 0..13 : exp = base_exp - nibble (14 consecutive exponents = 2^13 dynamic range)
//!   - 14    : exp = 0 (exact +/-0.0 and BF16 subnormals with 0 escape bytes)
//!   - 15    : exact 8-bit escape exponent read sequentially from `esc_exps[]`
//!
//! Guaranteed 0-ULP bit-exact roundtrip for every `u16` in `[0x0000..0xFFFF]`.

const std = @import("std");

pub const MAGIC: u32 = 0x32314353; // "SC12" LE
pub const VERSION: u16 = 1;
pub const FLAGS: u16 = 0;

pub const Error = error{
    InvalidArg,
    BadMagic,
    Overflow,
    Truncated,
};

pub const Header = struct {
    n_elems: usize,
    n_blocks: usize,
    base_exp: []const u8,
    delta4: []const u8,
    sign_mant: []const u8,
    esc_exps: []const u8,
};

fn checkedFixedPrefix(n_elems: usize, n_blocks: usize) Error!usize {
    const d4 = std.math.mul(usize, n_blocks, 16) catch return error.Overflow;
    var acc: usize = 16;
    acc = std.math.add(usize, acc, n_blocks) catch return error.Overflow;
    acc = std.math.add(usize, acc, d4) catch return error.Overflow;
    acc = std.math.add(usize, acc, n_elems) catch return error.Overflow;
    return std.math.add(usize, acc, 4) catch return error.Overflow;
}

fn blockCount(n_elems: usize) Error!usize {
    const padded = std.math.add(usize, n_elems, 31) catch return error.Overflow;
    return padded / 32;
}

pub fn maxBytes(n_elems: usize) Error!usize {
    if (n_elems == 0) return 20;
    const n_blocks = ((n_elems - 1) / 32) + 1;
    const prefix = try checkedFixedPrefix(n_elems, n_blocks);
    return std.math.add(usize, prefix, n_elems) catch return error.Overflow;
}

pub fn isMagic(blob: []const u8) bool {
    return blob.len >= 4 and std.mem.readInt(u32, blob[0..4], .little) == MAGIC;
}

pub fn parse(blob: []const u8) Error!Header {
    if (blob.len < 20) return error.InvalidArg;
    const magic = std.mem.readInt(u32, blob[0..4], .little);
    const version = std.mem.readInt(u16, blob[4..6], .little);
    const flags = std.mem.readInt(u16, blob[6..8], .little);
    const ne64 = std.mem.readInt(u64, blob[8..16], .little);
    if (magic != MAGIC or version != VERSION or flags != FLAGS) return error.BadMagic;
    const n_elems = std.math.cast(usize, ne64) orelse return error.InvalidArg;
    if (n_elems == 0) return error.InvalidArg;
    const n_blocks = try blockCount(n_elems);
    const fixed_prefix = try checkedFixedPrefix(n_elems, n_blocks);
    if (blob.len < fixed_prefix) return error.Truncated;

    const base_exp = blob[16 .. 16 + n_blocks];
    const delta4_off = 16 + n_blocks;
    const delta4 = blob[delta4_off .. delta4_off + n_blocks * 16];
    const sm_off = delta4_off + n_blocks * 16;
    const sign_mant = blob[sm_off .. sm_off + n_elems];
    const esc_cnt_off = sm_off + n_elems;
    const esc_count: usize = std.mem.readInt(u32, blob[esc_cnt_off..][0..4], .little);
    const esc_off = esc_cnt_off + 4;
    if (esc_count > blob.len - esc_off) return error.Truncated;

    return .{
        .n_elems = n_elems,
        .n_blocks = n_blocks,
        .base_exp = base_exp,
        .delta4 = delta4,
        .sign_mant = sign_mant,
        .esc_exps = blob[esc_off .. esc_off + esc_count],
    };
}

pub fn encode(bf16_in: []const u16, out_blob: []u8) Error!usize {
    const n_elems = bf16_in.len;
    if (n_elems == 0) return error.InvalidArg;
    const n_blocks = try blockCount(n_elems);
    const fixed_prefix = try checkedFixedPrefix(n_elems, n_blocks);
    if (out_blob.len < fixed_prefix) return error.Overflow;

    std.mem.writeInt(u32, out_blob[0..4], MAGIC, .little);
    std.mem.writeInt(u16, out_blob[4..6], VERSION, .little);
    std.mem.writeInt(u16, out_blob[6..8], FLAGS, .little);
    std.mem.writeInt(u64, out_blob[8..16], @intCast(n_elems), .little);

    const base_exps = out_blob[16 .. 16 + n_blocks];
    const delta4 = out_blob[16 + n_blocks .. 16 + n_blocks + n_blocks * 16];
    const sign_mant = out_blob[16 + n_blocks + n_blocks * 16 .. 16 + n_blocks + n_blocks * 16 + n_elems];
    const esc_cnt_p = out_blob[fixed_prefix - 4 .. fixed_prefix];
    const esc_buf = out_blob[fixed_prefix..];

    var esc_pos: usize = 0;
    for (0..n_blocks) |b| {
        const base_i = b * 32;
        const lim = @min(@as(usize, 32), n_elems - base_i);
        var max_e: u8 = 0;
        for (0..lim) |i| {
            const e: u8 = @truncate(bf16_in[base_i + i] >> 7);
            if (e > max_e and e < 255) max_e = e;
        }
        base_exps[b] = max_e;

        const d4_blk = delta4[b * 16 ..][0..16];
        @memset(d4_blk, 0);
        for (0..lim) |i| {
            const w = bf16_in[base_i + i];
            const e: u8 = @truncate(w >> 7);
            sign_mant[base_i + i] = @as(u8, @truncate((w >> 8) & 0x80)) | @as(u8, @truncate(w & 0x7F));

            var nib: u8 = undefined;
            if (e == 0) {
                nib = 14;
            } else if (e <= max_e and (max_e - e) <= 13) {
                nib = max_e - e;
            } else {
                nib = 15;
                if (esc_pos >= esc_buf.len) return error.Overflow;
                esc_buf[esc_pos] = e;
                esc_pos += 1;
            }
            if ((i & 1) != 0) {
                d4_blk[i >> 1] |= (nib << 4);
            } else {
                d4_blk[i >> 1] |= nib;
            }
        }
    }

    std.mem.writeInt(u32, esc_cnt_p[0..4], @intCast(esc_pos), .little);
    return fixed_prefix + esc_pos;
}

pub fn decode(blob: []const u8, out_bf16: []u16) Error!void {
    const h = try parse(blob);
    if (out_bf16.len != h.n_elems) return error.InvalidArg;

    var esc_pos: usize = 0;
    for (0..h.n_blocks) |b| {
        const base_i = b * 32;
        const lim = @min(@as(usize, 32), h.n_elems - base_i);
        const max_e = h.base_exp[b];
        const d4_blk = h.delta4[b * 16 ..][0..16];

        for (0..lim) |i| {
            const byte_d = d4_blk[i >> 1];
            const nib: u8 = if ((i & 1) != 0) (byte_d >> 4) else (byte_d & 0x0F);
            const exp: u8 = if (nib <= 13) blk: {
                if (nib > max_e) return error.InvalidArg;
                break :blk max_e - nib;
            } else if (nib == 14)
                0
            else blk: {
                if (esc_pos >= h.esc_exps.len) return error.InvalidArg;
                const e = h.esc_exps[esc_pos];
                esc_pos += 1;
                break :blk e;
            };
            const sm = h.sign_mant[base_i + i];
            out_bf16[base_i + i] = (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7F);
        }
    }
    if (esc_pos != h.esc_exps.len) return error.InvalidArg;
}

/// Decode a contiguous row slice `[row_lo .. row_lo + row_len)` of a 2D `[rows, cols]` C12 matrix (`cols % 32 == 0`).
pub fn decodeRowSlice(blob: []const u8, cols: usize, row_lo: usize, row_len: usize, out_bf16: []u16) Error!void {
    const h = try parse(blob);
    if (cols == 0 or (cols % 32) != 0) return error.InvalidArg;
    if ((h.n_elems % cols) != 0) return error.InvalidArg;
    const total_rows = h.n_elems / cols;
    const row_end = std.math.add(usize, row_lo, row_len) catch return error.Overflow;
    const need_out = std.math.mul(usize, row_len, cols) catch return error.Overflow;
    if (row_end > total_rows or out_bf16.len != need_out) return error.InvalidArg;

    const bpr = cols / 32;
    const b_start = row_lo * bpr;
    const b_end = row_end * bpr;

    // Count escapes in blocks [0 .. b_start) to locate the starting escape offset in O(b_start).
    var esc_pos: usize = 0;
    for (0..b_start) |b| {
        const d4_blk = h.delta4[b * 16 ..][0..16];
        for (d4_blk) |byte_d| {
            if ((byte_d & 0x0F) == 15) esc_pos += 1;
            if ((byte_d >> 4) == 15) esc_pos += 1;
        }
    }

    for (b_start..b_end) |b| {
        const src_i0 = b * 32;
        const dst_i0 = (b - b_start) * 32;
        const max_e = h.base_exp[b];
        const d4_blk = h.delta4[b * 16 ..][0..16];
        for (0..32) |i| {
            const byte_d = d4_blk[i >> 1];
            const nib: u8 = if ((i & 1) != 0) (byte_d >> 4) else (byte_d & 0x0F);
            const exp: u8 = if (nib <= 13) blk: {
                if (nib > max_e) return error.InvalidArg;
                break :blk max_e - nib;
            } else if (nib == 14)
                0
            else blk: {
                if (esc_pos >= h.esc_exps.len) return error.InvalidArg;
                const e = h.esc_exps[esc_pos];
                esc_pos += 1;
                break :blk e;
            };
            const sm = h.sign_mant[src_i0 + i];
            out_bf16[dst_i0 + i] = (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7F);
        }
    }
}

/// Precompute per-row escape prefix offsets (`out_row_esc[r]` = starting index in `esc_exps` for row `r`).
pub fn buildRowEscOffsets(blob: []const u8, rows: usize, cols: usize, out_row_esc: []u32) Error!void {
    const h = try parse(blob);
    const total = std.math.mul(usize, rows, cols) catch return error.Overflow;
    if (cols == 0 or (cols % 32) != 0 or total != h.n_elems or out_row_esc.len != rows) return error.InvalidArg;
    const bpr = cols / 32;
    var esc_pos: u32 = 0;
    for (0..rows) |r| {
        out_row_esc[r] = esc_pos;
        const b0 = r * bpr;
        for (b0..b0 + bpr) |b| {
            const d4_blk = h.delta4[b * 16 ..][0..16];
            for (d4_blk) |byte_d| {
                if ((byte_d & 0x0F) == 15) esc_pos += 1;
                if ((byte_d >> 4) == 15) esc_pos += 1;
            }
        }
    }
    if (esc_pos != h.esc_exps.len) return error.InvalidArg;
}

test "sioq_c12: exhaustive 65536/65536 0-ULP BF16 roundtrip" {
    const a = std.testing.allocator;
    const all = try a.alloc(u16, 65536);
    defer a.free(all);
    for (all, 0..) |*v, i| v.* = @intCast(i);

    const blob = try a.alloc(u8, try maxBytes(all.len));
    defer a.free(blob);
    const used = try encode(all, blob);

    const dec = try a.alloc(u16, 65536);
    defer a.free(dec);
    try decode(blob[0..used], dec);
    try std.testing.expectEqualSlices(u16, all, dec);

    // Verify decodeRowSlice parity on [1024, 64] view of all 65,536 patterns
    const slice_out = try a.alloc(u16, 17 * 64);
    defer a.free(slice_out);
    try decodeRowSlice(blob[0..used], 64, 123, 17, slice_out);
    try std.testing.expectEqualSlices(u16, all[123 * 64 .. (123 + 17) * 64], slice_out);

    // Verify buildRowEscOffsets matches exact total escapes
    const row_esc = try a.alloc(u32, 1024);
    defer a.free(row_esc);
    try buildRowEscOffsets(blob[0..used], 1024, 64, row_esc);
    try std.testing.expectEqual(@as(u32, 0), row_esc[0]);
}

test "sioq_c12: realistic LLM BF16 weights compress to ~12.25 bpw with 0-ULP exactness" {
    const a = std.testing.allocator;
    const n_elems: usize = 32 * 256;
    const src = try a.alloc(u16, n_elems);
    defer a.free(src);
    var rng = std.Random.DefaultPrng.init(0xC12_BEEF);
    const rand = rng.random();
    for (src) |*v| {
        // Approximate N(0, 0.03) via sum of 6 uniforms
        var s: f32 = 0;
        for (0..6) |_| s += rand.float(f32) - 0.5;
        const val: f32 = s * 0.04;
        const bits: u32 = @bitCast(val);
        v.* = @truncate(bits >> 16);
    }
    const blob = try a.alloc(u8, try maxBytes(n_elems));
    defer a.free(blob);
    const used = try encode(src, blob);
    const bpw = @as(f64, @floatFromInt(used)) * 8.0 / @as(f64, @floatFromInt(n_elems));
    try std.testing.expect(bpw < 12.6);

    const dec = try a.alloc(u16, n_elems);
    defer a.free(dec);
    try decode(blob[0..used], dec);
    try std.testing.expectEqualSlices(u16, src, dec);
}

test "sioq_c12: rejects exponent delta underflow and maxBytes overflow" {
    try std.testing.expectError(error.Overflow, maxBytes(std.math.maxInt(usize)));
    try std.testing.expectEqual(@as(usize, 20), try maxBytes(0));
    try std.testing.expectEqual(@as(usize, 16 + 1 + 16 + 32 + 4 + 32), try maxBytes(32));

    var blob: [16 + 1 + 16 + 32 + 4]u8 = @splat(0);
    std.mem.writeInt(u32, blob[0..4], MAGIC, .little);
    std.mem.writeInt(u16, blob[4..6], VERSION, .little);
    std.mem.writeInt(u16, blob[6..8], FLAGS, .little);
    std.mem.writeInt(u64, blob[8..16], 32, .little);
    blob[16] = 0; // base_exp[0]
    blob[17] = 0x01; // nib 0 = 1 > base_exp 0

    var out: [32]u16 = @splat(0);
    try std.testing.expectError(error.InvalidArg, decode(&blob, &out));
    try std.testing.expectError(error.InvalidArg, decodeRowSlice(&blob, 32, 0, 1, &out));
}
