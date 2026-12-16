//! OCP FP6 E2M3 (6.25 bpw, per-32 UE8M0 scales) quantization & tile packing for qmmf.cu Mode.e2m3.
const std = @import("std");
const fp8 = @import("fp8.zig");
const mxfp8 = @import("mxfp8.zig");
const qmmf = @import("qmmf.zig");

pub const group = 32;
pub const padded = fp8.padded;
pub const packScales = mxfp8.packScales;

/// Packed byte length of an [n, k] E2M3 weight in qmmf tile layout ([npad/64][k/64][8][3][32] u32).
pub fn packedCodeBytes(n: usize, k: usize) usize {
    return padded(n) * k * 3 / 4;
}

/// The k of element `byte` of `lane` in a k32 step (matches fp8.zig::kin).
inline fn kin(lane: usize, byte: usize) usize {
    const p = 16 * (byte / 4) + 4 * (lane % 4) + byte % 4;
    return 16 * (p / 16) + 2 * ((p % 16) / 4) + p % 2 + 8 * ((p % 4) / 2);
}

/// Precomputed E4M3FN byte -> f32 table (matches qmmf.cu / core.quant.fp8.e4m3).
const e4m3_lut: [256]f32 = blk: {
    @setEvalBranchQuota(100_000);
    var lut: [256]f32 = undefined;
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        if ((b & 0x7f) == 0x7f) {
            lut[i] = 0.0;
        } else {
            const sign: f64 = if ((b & 0x80) != 0) -1.0 else 1.0;
            const e: i32 = (b >> 3) & 0xF;
            const m: f64 = @floatFromInt(b & 7);
            const v: f64 = if (e == 0)
                m / 8.0 * std.math.pow(f64, 2.0, -6.0)
            else
                (1.0 + m / 8.0) * std.math.pow(f64, 2.0, @floatFromInt(e - 7));
            lut[i] = @floatCast(sign * v);
        }
    }
    break :blk lut;
};

/// 32 positive magnitudes of OCP FP6 E2M3 (bias=1, exact multiples of 0.125 in [0.0, 7.5]).
const e2m3_mag: [32]f32 = blk: {
    var t: [32]f32 = undefined;
    for (0..32) |i| {
        const e = i >> 3;
        const m = i & 7;
        t[i] = if (e == 0)
            @as(f32, @floatFromInt(m)) * 0.125
        else
            @as(f32, @floatFromInt(8 + m)) * 0.125 * @as(f32, @floatFromInt(@as(u32, 1) << @intCast(e - 1)));
    }
    break :blk t;
};

/// Nearest OCP E2M3 6-bit code (ties to even) for value `y` already scaled into [-7.5, +7.5].
pub inline fn encodeE2m3(y: f32) u8 {
    const sign: u8 = if (std.math.signbit(y)) 32 else 0;
    const a = @min(@abs(y), 7.5);
    // Exact monotonic step intervals:
    // [0, 1.0]: step 0.125 (codes 0..8)
    // [1.0, 2.0]: step 0.125 (codes 8..16)
    // [2.0, 4.0]: step 0.25 (codes 16..24)
    // [4.0, 7.5]: step 0.50 (codes 24..31)
    if (a < 2.0) {
        const q = @round(a * 8.0);
        const idx: u8 = @intFromFloat(@min(q, 16.0));
        return sign | idx;
    } else if (a < 4.0) {
        const q = @round((a - 2.0) * 4.0);
        const idx: u8 = 16 + @as(u8, @intFromFloat(@min(q, 8.0)));
        return sign | idx;
    } else {
        const q = @round((a - 4.0) * 2.0);
        const idx: u8 = 24 + @as(u8, @intFromFloat(@min(q, 7.0)));
        return sign | idx;
    }
}

/// Decode 6-bit OCP E2M3 code to exact f32.
pub inline fn decodeE2m3(c6: u8) f32 {
    const v = e2m3_mag[c6 & 31];
    return if ((c6 & 32) != 0) -v else v;
}

inline fn ue8m0f(b: u8) f32 {
    return @bitCast(if (b == 0) @as(u32, 0x0040_0000) else if (b == 255) @as(u32, 0x7FC0_0000) else @as(u32, b) << 23);
}

/// Pack 16 6-bit E2M3 codes into 3 u32 words matching qmmf_body.cuh Mode::E2M3.
inline fn pack16Codes(c: [16]u8) [3]u32 {
    const w0: u32 = @as(u32, c[0]) |
        (@as(u32, c[1]) << 6) |
        (@as(u32, c[2]) << 12) |
        (@as(u32, c[3]) << 18) |
        (@as(u32, c[4]) << 24) |
        ((@as(u32, c[5]) & 0x3) << 30);
    const w1: u32 = (@as(u32, c[5]) >> 2) |
        (@as(u32, c[6]) << 4) |
        (@as(u32, c[7]) << 10) |
        (@as(u32, c[8]) << 16) |
        (@as(u32, c[9]) << 22) |
        ((@as(u32, c[10]) & 0xF) << 28);
    const w2: u32 = (@as(u32, c[10]) >> 4) |
        (@as(u32, c[11]) << 2) |
        (@as(u32, c[12]) << 8) |
        (@as(u32, c[13]) << 14) |
        (@as(u32, c[14]) << 20) |
        (@as(u32, c[15]) << 26);
    return .{ w0, w1, w2 };
}

/// Pack row-major 6-bit E2M3 codes [n, k] (1 code per byte, 0..63) into qmmf SoA tiles [npad/64][k/64][8][3][32] u32.
pub fn packCodes(out: []u8, codes6: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    const kg = k / qmmf.group;
    std.debug.assert(k % qmmf.group == 0 and out.len == npad * k * 3 / 4 and codes6.len == n * k);
    const out_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, out));
    for (0..npad / 64) |t| {
        for (0..kg) |g| {
            const tile_base = (t * kg + g) * (8 * 96);
            for (0..8) |a| {
                const a_base = tile_base + a * 96;
                for (0..32) |lane| {
                    const row = t * 64 + a * 8 + lane / 4;
                    var c: [16]u8 = @splat(0);
                    if (row < n) {
                        const row_ptr = codes6[row * k + g * qmmf.group ..];
                        inline for (0..2) |h| {
                            inline for (0..8) |b| {
                                c[h * 8 + b] = row_ptr[h * 32 + kin(lane, b)] & 0x3F;
                            }
                        }
                    }
                    const ws = pack16Codes(c);
                    out_u32[a_base + lane] = ws[0];
                    out_u32[a_base + 32 + lane] = ws[1];
                    out_u32[a_base + 64 + lane] = ws[2];
                }
            }
        }
    }
}

/// Pack SiOQ row-major packed E2M3 codes (24 B / 32 weights = 3 B / 4 weights) into qmmf tile layout.
pub fn packFromSioqRowMajor(out: []u8, raw_sioq: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    const kg = k / qmmf.group;
    const row_bytes = (k / 4) * 3;
    std.debug.assert(k % qmmf.group == 0 and out.len == npad * k * 3 / 4 and raw_sioq.len == n * row_bytes);
    const out_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, out));
    for (0..npad / 64) |t| {
        for (0..kg) |g| {
            const tile_base = (t * kg + g) * (8 * 96);
            for (0..8) |a| {
                const a_base = tile_base + a * 96;
                for (0..32) |lane| {
                    const row = t * 64 + a * 8 + lane / 4;
                    var c: [16]u8 = @splat(0);
                    if (row < n) {
                        const row_off = row * row_bytes + (g * qmmf.group / 4) * 3;
                        inline for (0..2) |h| {
                            inline for (0..8) |b| {
                                const col = h * 32 + kin(lane, b);
                                const grp4 = col >> 2;
                                const sub = col & 3;
                                const bp = row_off + grp4 * 3;
                                const bits24: u32 = @as(u32, raw_sioq[bp]) |
                                    (@as(u32, raw_sioq[bp + 1]) << 8) |
                                    (@as(u32, raw_sioq[bp + 2]) << 16);
                                c[h * 8 + b] = @truncate((bits24 >> @intCast(sub * 6)) & 0x3F);
                            }
                        }
                    }
                    const ws = pack16Codes(c);
                    out_u32[a_base + lane] = ws[0];
                    out_u32[a_base + 32 + lane] = ws[1];
                    out_u32[a_base + 64 + lane] = ws[2];
                }
            }
        }
    }
}

/// Pack SiOQ v0.9.6 row-planar split 4+2 E2M3 codes ([lo4 (k/2) | hi2 (k/4)] per row) into qmmf tile layout.
pub fn packFromSioqSplit42(out: []u8, raw_split: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    const kg = k / qmmf.group;
    const lo_bytes = k / 2;
    const row_bytes = (k / 4) * 3;
    std.debug.assert(k % qmmf.group == 0 and out.len == npad * k * 3 / 4 and raw_split.len == n * row_bytes);
    const out_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, out));
    for (0..npad / 64) |t| {
        for (0..kg) |g| {
            const tile_base = (t * kg + g) * (8 * 96);
            for (0..8) |a| {
                const a_base = tile_base + a * 96;
                for (0..32) |lane| {
                    const row = t * 64 + a * 8 + lane / 4;
                    var c: [16]u8 = @splat(0);
                    if (row < n) {
                        const row_base = row * row_bytes;
                        const lo = raw_split[row_base .. row_base + lo_bytes];
                        const hi = raw_split[row_base + lo_bytes .. row_base + row_bytes];
                        const col_base = g * qmmf.group;
                        inline for (0..2) |h| {
                            inline for (0..8) |b| {
                                const col = col_base + h * 32 + kin(lane, b);
                                const lb = lo[col >> 1];
                                const lo4: u8 = if ((col & 1) == 0) (lb & 0x0F) else (lb >> 4);
                                const hi2: u8 = (hi[col >> 2] >> @intCast((col & 3) * 2)) & 0x03;
                                c[h * 8 + b] = lo4 | (hi2 << 4);
                            }
                        }
                    }
                    const ws = pack16Codes(c);
                    out_u32[a_base + lane] = ws[0];
                    out_u32[a_base + 32 + lane] = ws[1];
                    out_u32[a_base + 64 + lane] = ws[2];
                }
            }
        }
    }
}

/// Quantize a row-major MXFP8 projection ([n, k] E4M3 + [n, k/32] UE8M0) directly to packed qmmf E2M3 + UE8M0.
pub fn quantizeMxfp8ToTiles(
    gpa: std.mem.Allocator,
    out_codes: []u8,
    out_scales: []u8,
    mxfp8_codes: []const u8,
    mxfp8_scales: []const u8,
    n: usize,
    k: usize,
) !void {
    const npad = padded(n);
    const kg = k / qmmf.group;
    const sg = k / group;
    std.debug.assert(k % qmmf.group == 0);
    std.debug.assert(out_codes.len == npad * k * 3 / 4);
    std.debug.assert(out_scales.len == npad * sg);
    std.debug.assert(mxfp8_codes.len == n * k and mxfp8_scales.len == n * sg);

    const tmp_codes = try gpa.alloc(u8, n * k);
    defer gpa.free(tmp_codes);
    const tmp_scales = try gpa.alloc(u8, n * sg);
    defer gpa.free(tmp_scales);

    const inv_max: f32 = 1.0 / 7.5;
    for (0..n) |r| {
        const c_src = mxfp8_codes[r * k ..][0..k];
        const s_src = mxfp8_scales[r * sg ..][0..sg];
        const c_dst = tmp_codes[r * k ..][0..k];
        const s_dst = tmp_scales[r * sg ..][0..sg];
        for (0..sg) |b| {
            const sc_in = ue8m0f(s_src[b]);
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..32) |j| {
                const v = e4m3_lut[c_src[b * 32 + j]] * sc_in;
                vals[j] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            if (amax == 0.0 or !std.math.isFinite(amax)) {
                s_dst[b] = 0;
                @memset(c_dst[b * 32 ..][0..32], 0);
                continue;
            }
            // Choose smallest power-of-2 scale 2^(e - 127) >= amax / 7.5 (zero clipping).
            const ratio = amax * inv_max;
            const rbits: u32 = @bitCast(ratio);
            var e_i32: i32 = @as(i32, @intCast((rbits >> 23) & 0xFF));
            if ((rbits & 0x007F_FFFF) != 0) e_i32 += 1; // ceil(log2(ratio)) + 127
            const e_clamped: u8 = @intCast(std.math.clamp(e_i32, 1, 254));
            const inv_sc = ue8m0f(@intCast(254 - @as(i32, e_clamped)));
            s_dst[b] = e_clamped;
            for (0..32) |j| {
                c_dst[b * 32 + j] = encodeE2m3(vals[j] * inv_sc);
            }
        }
    }
    packCodes(out_codes, tmp_codes, n, k);
    packScales(out_scales, tmp_scales, n, k);
    _ = kg;
}

/// Volta sm_70 QPN6 layout: codes_lo [npad/32][K/32][32] uint4 followed by codes_hi [npad/32][K/32][32] uint2.
/// Identical byte length (npad * K * 3 / 4) to packCodes; lane owns 1 col x 32 sequential K elements.
pub fn packCodesQpn6(out: []u8, codes6: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    const nt = npad / 32;
    const kg = k / 32;
    std.debug.assert(k % 64 == 0 and out.len == npad * k * 3 / 4 and codes6.len == n * k);
    const lo_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, out[0 .. npad * k / 2]));
    const hi_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, out[npad * k / 2 .. npad * k * 3 / 4]));
    for (0..nt) |tile| {
        for (0..kg) |g| {
            for (0..32) |lane| {
                const qp = (lane >> 2) & 3;
                const col = tile * 32 + qp * 8 + (lane & 3) + (if ((lane & 16) != 0) @as(usize, 4) else 0);
                var c0: [16]u8 = @splat(0);
                var c1: [16]u8 = @splat(0);
                if (col < n) {
                    const row_ptr = codes6[col * k + g * 32 ..];
                    inline for (0..16) |i| c0[i] = row_ptr[i] & 0x3F;
                    inline for (0..16) |i| c1[i] = row_ptr[16 + i] & 0x3F;
                }
                const w0 = pack16Codes(c0);
                const w1 = pack16Codes(c1);
                const idx = (tile * kg + g) * 32 + lane;
                lo_u32[idx * 4 + 0] = w0[0];
                lo_u32[idx * 4 + 1] = w0[1];
                lo_u32[idx * 4 + 2] = w0[2];
                lo_u32[idx * 4 + 3] = w1[0];
                hi_u32[idx * 2 + 0] = w1[1];
                hi_u32[idx * 2 + 1] = w1[2];
            }
        }
    }
}

/// Pack SiOQ row-major packed E2M3 codes (3B / 4 weights) directly into Volta sm_70 QPN6 layout.
pub fn packFromSioqQpn6(out: []u8, raw_sioq: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    const nt = npad / 32;
    const kg = k / 32;
    const row_bytes = (k / 4) * 3;
    std.debug.assert(k % 64 == 0 and out.len == npad * k * 3 / 4 and raw_sioq.len == n * row_bytes);
    const lo_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, out[0 .. npad * k / 2]));
    const hi_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, out[npad * k / 2 .. npad * k * 3 / 4]));
    for (0..nt) |tile| {
        for (0..kg) |g| {
            for (0..32) |lane| {
                const qp = (lane >> 2) & 3;
                const col = tile * 32 + qp * 8 + (lane & 3) + (if ((lane & 16) != 0) @as(usize, 4) else 0);
                var c0: [16]u8 = @splat(0);
                var c1: [16]u8 = @splat(0);
                if (col < n) {
                    const row_off = col * row_bytes + g * 24; // 32 weights = 24 bytes
                    inline for (0..4) |grp4| {
                        const bp = row_off + grp4 * 3;
                        const b24: u32 = @as(u32, raw_sioq[bp]) | (@as(u32, raw_sioq[bp + 1]) << 8) | (@as(u32, raw_sioq[bp + 2]) << 16);
                        c0[grp4 * 4 + 0] = @truncate(b24 & 0x3F);
                        c0[grp4 * 4 + 1] = @truncate((b24 >> 6) & 0x3F);
                        c0[grp4 * 4 + 2] = @truncate((b24 >> 12) & 0x3F);
                        c0[grp4 * 4 + 3] = @truncate((b24 >> 18) & 0x3F);
                    }
                    inline for (0..4) |grp4| {
                        const bp = row_off + 12 + grp4 * 3;
                        const b24: u32 = @as(u32, raw_sioq[bp]) | (@as(u32, raw_sioq[bp + 1]) << 8) | (@as(u32, raw_sioq[bp + 2]) << 16);
                        c1[grp4 * 4 + 0] = @truncate(b24 & 0x3F);
                        c1[grp4 * 4 + 1] = @truncate((b24 >> 6) & 0x3F);
                        c1[grp4 * 4 + 2] = @truncate((b24 >> 12) & 0x3F);
                        c1[grp4 * 4 + 3] = @truncate((b24 >> 18) & 0x3F);
                    }
                }
                const w0 = pack16Codes(c0);
                const w1 = pack16Codes(c1);
                const idx = (tile * kg + g) * 32 + lane;
                lo_u32[idx * 4 + 0] = w0[0];
                lo_u32[idx * 4 + 1] = w0[1];
                lo_u32[idx * 4 + 2] = w0[2];
                lo_u32[idx * 4 + 3] = w1[0];
                hi_u32[idx * 2 + 0] = w1[1];
                hi_u32[idx * 2 + 1] = w1[2];
            }
        }
    }
}

/// Pack row-major UE8M0 scales [n, k/32] into Volta sm_70 QPN6 layout [npad/32][K/32][32] u8.
pub fn packScalesQpn6(out: []u8, scales: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    const nt = npad / 32;
    const kg = k / 32;
    std.debug.assert(k % 64 == 0 and out.len == npad * kg and scales.len == n * kg);
    for (0..nt) |tile| {
        for (0..kg) |g| {
            for (0..32) |lane| {
                const qp = (lane >> 2) & 3;
                const col = tile * 32 + qp * 8 + (lane & 3) + (if ((lane & 16) != 0) @as(usize, 4) else 0);
                out[(tile * kg + g) * 32 + lane] = if (col < n) scales[col * kg + g] else 127;
            }
        }
    }
}

/// Quantize MXFP8 directly to Volta sm_70 QPN6 E2M3 layout.
pub fn quantizeMxfp8ToQpn6(
    gpa: std.mem.Allocator,
    out_codes: []u8,
    out_scales: []u8,
    mxfp8_codes: []const u8,
    mxfp8_scales: []const u8,
    n: usize,
    k: usize,
) !void {
    const sg = k / group;
    const tmp_codes = try gpa.alloc(u8, n * k);
    defer gpa.free(tmp_codes);
    const tmp_scales = try gpa.alloc(u8, n * sg);
    defer gpa.free(tmp_scales);
    const inv_max: f32 = 1.0 / 7.5;
    for (0..n) |r| {
        const c_src = mxfp8_codes[r * k ..][0..k];
        const s_src = mxfp8_scales[r * sg ..][0..sg];
        const c_dst = tmp_codes[r * k ..][0..k];
        const s_dst = tmp_scales[r * sg ..][0..sg];
        for (0..sg) |b| {
            const sc_in = ue8m0f(s_src[b]);
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..32) |j| {
                const v = e4m3_lut[c_src[b * 32 + j]] * sc_in;
                vals[j] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            if (amax == 0.0 or !std.math.isFinite(amax)) {
                s_dst[b] = 0;
                @memset(c_dst[b * 32 ..][0..32], 0);
                continue;
            }
            const ratio = amax * inv_max;
            const rbits: u32 = @bitCast(ratio);
            var e_i32: i32 = @as(i32, @intCast((rbits >> 23) & 0xFF));
            if ((rbits & 0x007F_FFFF) != 0) e_i32 += 1;
            const e_clamped: u8 = @intCast(std.math.clamp(e_i32, 1, 254));
            const inv_sc = ue8m0f(@intCast(254 - @as(i32, e_clamped)));
            s_dst[b] = e_clamped;
            for (0..32) |j| c_dst[b * 32 + j] = encodeE2m3(vals[j] * inv_sc);
        }
    }
    packCodesQpn6(out_codes, tmp_codes, n, k);
    packScalesQpn6(out_scales, tmp_scales, n, k);
}

pub fn weight(codes: u64, scales: u64, n: usize, k: usize) qmmf.Weight {
    return .{ .mode = .e2m3, .codes = codes, .scales = scales, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(padded(n)) };
}

test "e2m3 encode/decode roundtrips all 64 exact codes and packs tiles cleanly" {
    for (0..64) |i| {
        const c: u8 = @intCast(i);
        const v = decodeE2m3(c);
        const enc = encodeE2m3(v);
        if ((c & 31) == 0) {
            try std.testing.expectEqual(@as(f32, 0.0), @abs(decodeE2m3(enc)));
        } else {
            try std.testing.expectEqual(c, enc);
        }
    }
    const a = std.testing.allocator;
    const n = 128;
    const k = 128;
    const codes6 = try a.alloc(u8, n * k);
    defer a.free(codes6);
    for (codes6, 0..) |*c, idx| c.* = @intCast((idx * 17 + 3) & 63);
    const packed_tiles = try a.alloc(u8, packedCodeBytes(n, k));
    defer a.free(packed_tiles);
    packCodes(packed_tiles, codes6, n, k);

    // Pack into SiOQ row-major (3B / 4 weights) and verify packFromSioqRowMajor matches byte-for-byte!
    const raw_sioq = try a.alloc(u8, n * (k / 4) * 3);
    defer a.free(raw_sioq);
    for (0..n) |r| {
        for (0..k / 4) |g4| {
            const b0: u32 = codes6[r * k + g4 * 4 + 0];
            const b1: u32 = codes6[r * k + g4 * 4 + 1];
            const b2: u32 = codes6[r * k + g4 * 4 + 2];
            const b3: u32 = codes6[r * k + g4 * 4 + 3];
            const bits24 = b0 | (b1 << 6) | (b2 << 12) | (b3 << 18);
            const dst = (r * (k / 4) + g4) * 3;
            raw_sioq[dst + 0] = @truncate(bits24);
            raw_sioq[dst + 1] = @truncate(bits24 >> 8);
            raw_sioq[dst + 2] = @truncate(bits24 >> 16);
        }
    }
    const packed_from_sioq = try a.alloc(u8, packedCodeBytes(n, k));
    defer a.free(packed_from_sioq);
    packFromSioqRowMajor(packed_from_sioq, raw_sioq, n, k);
    try std.testing.expectEqualSlices(u8, packed_tiles, packed_from_sioq);

    // Pack into SiOQ v0.9.6 split 4+2 planar layout and verify packFromSioqSplit42 matches byte-for-byte!
    const raw_split = try a.alloc(u8, n * (k / 4) * 3);
    defer a.free(raw_split);
    const lo_bytes = k / 2;
    const row_bytes = (k / 4) * 3;
    for (0..n) |r| {
        const lo = raw_split[r * row_bytes .. r * row_bytes + lo_bytes];
        const hi = raw_split[r * row_bytes + lo_bytes .. (r + 1) * row_bytes];
        for (0..k / 4) |g4| {
            const c0 = codes6[r * k + g4 * 4 + 0];
            const c1 = codes6[r * k + g4 * 4 + 1];
            const c2 = codes6[r * k + g4 * 4 + 2];
            const c3 = codes6[r * k + g4 * 4 + 3];
            lo[g4 * 2 + 0] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
            lo[g4 * 2 + 1] = (c2 & 0x0F) | ((c3 & 0x0F) << 4);
            hi[g4] = ((c0 >> 4) & 3) | (((c1 >> 4) & 3) << 2) | (((c2 >> 4) & 3) << 4) | (((c3 >> 4) & 3) << 6);
        }
    }
    const packed_from_split = try a.alloc(u8, packedCodeBytes(n, k));
    defer a.free(packed_from_split);
    packFromSioqSplit42(packed_from_split, raw_split, n, k);
    try std.testing.expectEqualSlices(u8, packed_tiles, packed_from_split);
}
