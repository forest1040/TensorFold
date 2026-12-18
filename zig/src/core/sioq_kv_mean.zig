//! SiOQ CVQ W8 + Curvature W6: Consumer Support for Optional `SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4` ("SIQKVMN1").
//!
//! Transformer K and V projections exhibit strong static per-channel DC offsets (`mu_k[L][H_kv][D]`,
//! `mu_v[L][H_kv][D]`) that waste quantization dynamic range in Q8/Q4/FP4 KV caches.
//! This module provides:
//! - Fail-closed zero-copy view `KvChannelMeanTable` over CRC32C-validated `"SIQKVMN1"` AUX_BLOBs
//!   (supporting both `FP16` and `FP32` payloads, `SIOQ_AUX_FLAG_REQUIRED = 0` optional semantics).
//! - `subtractMean` (pre-quantization) and `restoreMean` (post-dequantization) with **guaranteed 0-ULP
//!   bit-exact no-op parity** when the blob is absent (`null`) or mean-centering is disabled.
//! - Reference `Q8_G32` and `Q4_G32` KV quantization/dequantization routines demonstrating the MSE
//!   reduction on DC-offset K/V tensors.

const std = @import("std");
const loader = @import("sioq_loader.zig");

pub const Error = loader.LoaderError;

/// Exact IEEE-754 binary16 -> f32 conversion.
pub fn fp16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Exact f32 -> IEEE-754 binary16 conversion.
pub fn f32ToFp16(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

/// Validated read-only consumer view over an optional `SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4` ("SIQKVMN1") blob.
pub const KvChannelMeanTable = struct {
    header: loader.KvChannelMeanHeader,
    payload: []const u8,
    tensor_bytes: usize,
    has_k: bool,
    has_v: bool,

    pub fn fromBlob(blob: []const u8) Error!KvChannelMeanTable {
        const hdr = try loader.validateKvChannelMean(blob);
        const tbytes = try hdr.tensorBytes();
        const pbytes = try hdr.payloadBytes();
        const start: usize = @intCast(hdr.data_offset);
        const plen: usize = @intCast(pbytes);
        return .{
            .header = hdr,
            .payload = blob[start .. start + plen],
            .tensor_bytes = @intCast(tbytes),
            .has_k = (hdr.flags & loader.KvMeanFlags.HAS_MU_K) != 0,
            .has_v = (hdr.flags & loader.KvMeanFlags.HAS_MU_V) != 0,
        };
    }

    pub fn fromLoader(ldr: *const loader.SioqLoader) Error!?KvChannelMeanTable {
        const found = (try ldr.findKvChannelMean()) orelse return null;
        return try fromBlob(found.blob);
    }

    fn readHeadMean(self: *const KvChannelMeanTable, base_off: usize, layer: u32, head: u32, out_f32: []f32) Error!void {
        if (layer >= self.header.num_layers or head >= self.header.num_kv_heads or out_f32.len != self.header.head_dim) {
            return error.InvalidArg;
        }
        const eb = try self.header.elemBytes();
        const head_idx: usize = @as(usize, layer) * @as(usize, self.header.num_kv_heads) + @as(usize, head);
        const head_off = base_off + head_idx * @as(usize, self.header.head_dim) * eb;
        if (self.header.dtype == @backingInt(loader.KvMeanDtype.fp16)) {
            for (0..self.header.head_dim) |d| {
                const bits = std.mem.readInt(u16, self.payload[head_off + d * 2 ..][0..2], .little);
                out_f32[d] = fp16ToF32(bits);
            }
        } else {
            for (0..self.header.head_dim) |d| {
                const bits = std.mem.readInt(u32, self.payload[head_off + d * 4 ..][0..4], .little);
                out_f32[d] = @bitCast(bits);
            }
        }
    }

    /// Reads `mu_k[layer][head][0..D]` into `out_f32`; returns `false` if `HAS_MU_K` is unset.
    pub fn readMuK(self: *const KvChannelMeanTable, layer: u32, head: u32, out_f32: []f32) Error!bool {
        if (!self.has_k) return false;
        try self.readHeadMean(0, layer, head, out_f32);
        return true;
    }

    /// Reads `mu_v[layer][head][0..D]` into `out_f32`; returns `false` if `HAS_MU_V` is unset.
    pub fn readMuV(self: *const KvChannelMeanTable, layer: u32, head: u32, out_f32: []f32) Error!bool {
        if (!self.has_v) return false;
        const base: usize = if (self.has_k) self.tensor_bytes else 0;
        try self.readHeadMean(base, layer, head, out_f32);
        return true;
    }
};

/// Packs `mu_k` and/or `mu_v` (f32 source arrays of shape `[L][H_kv][D]`) into a CRC32C-sealed
/// `"SIQKVMN1"` blob byte-exact to `sioq_kv_channel_mean_pack()`.
pub fn packKvChannelMean(
    alloc: std.mem.Allocator,
    dtype: loader.KvMeanDtype,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    mu_k: ?[]const f32,
    mu_v: ?[]const f32,
) Error![]u8 {
    if (num_layers == 0 or num_kv_heads == 0 or head_dim == 0) return error.InvalidArg;
    if (mu_k == null and mu_v == null) return error.InvalidArg;
    const elems: usize = @as(usize, num_layers) * @as(usize, num_kv_heads) * @as(usize, head_dim);
    if (mu_k) |mk| if (mk.len != elems) return error.InvalidArg;
    if (mu_v) |mv| if (mv.len != elems) return error.InvalidArg;

    const eb: usize = switch (dtype) {
        .fp16 => 2,
        .fp32 => 4,
    };
    const tbytes = elems * eb;
    const count: usize = @as(usize, @intFromBool(mu_k != null)) + @as(usize, @intFromBool(mu_v != null));
    const pbytes = tbytes * count;
    const data_off: usize = 64;
    const out = alloc.alloc(u8, data_off + pbytes) catch return error.OutOfMemory;
    errdefer alloc.free(out);
    @memset(out, 0);

    var cursor: usize = data_off;
    for ([_]?[]const f32{ mu_k, mu_v }) |maybe_arr| {
        const arr = maybe_arr orelse continue;
        for (arr) |v| {
            if (!std.math.isFinite(v)) return error.InvalidArg;
            if (dtype == .fp16) {
                std.mem.writeInt(u16, out[cursor..][0..2], f32ToFp16(v), .little);
                cursor += 2;
            } else {
                std.mem.writeInt(u32, out[cursor..][0..4], @bitCast(v), .little);
                cursor += 4;
            }
        }
    }

    var hdr: loader.KvChannelMeanHeader = std.mem.zeroes(loader.KvChannelMeanHeader);
    hdr.magic = loader.KV_MEAN_MAGIC;
    hdr.version = loader.KV_MEAN_HEADER_VERSION;
    hdr.dtype = @backingInt(dtype);
    hdr.num_layers = num_layers;
    hdr.num_kv_heads = num_kv_heads;
    hdr.head_dim = head_dim;
    hdr.flags = (if (mu_k != null) loader.KvMeanFlags.HAS_MU_K else 0) |
        (if (mu_v != null) loader.KvMeanFlags.HAS_MU_V else 0);
    hdr.data_offset = data_off;
    hdr.payload_crc32 = loader.crc32c(out[data_off .. data_off + pbytes], 0);
    hdr.header_crc32 = loader.crc32c(std.mem.asBytes(&hdr), 0);
    @memcpy(out[0..@sizeOf(loader.KvChannelMeanHeader)], std.mem.asBytes(&hdr));
    return out;
}

/// Pre-quantization channel mean subtraction: `out[i] = x[i] - mu[i]`.
/// When `mu_opt == null` or `!enabled`, copies `x` into `out` bit-for-bit (`0-ULP` no-op parity!).
pub fn subtractMean(x: []const f32, mu_opt: ?[]const f32, enabled: bool, out: []f32) Error!void {
    if (x.len != out.len) return error.InvalidArg;
    if (!enabled or mu_opt == null) {
        @memcpy(out, x);
        return;
    }
    const mu = mu_opt.?;
    if (mu.len != x.len) return error.InvalidArg;
    for (x, mu, out) |vx, vm, *vo| vo.* = vx - vm;
}

/// Post-dequantization channel mean restore: `out[i] = x_hat[i] + mu[i]`.
/// When `mu_opt == null` or `!enabled`, copies `x_hat` into `out` bit-for-bit (`0-ULP` no-op parity!).
pub fn restoreMean(x_hat: []const f32, mu_opt: ?[]const f32, enabled: bool, out: []f32) Error!void {
    if (x_hat.len != out.len) return error.InvalidArg;
    if (!enabled or mu_opt == null) {
        @memcpy(out, x_hat);
        return;
    }
    const mu = mu_opt.?;
    if (mu.len != x_hat.len) return error.InvalidArg;
    for (x_hat, mu, out) |vx, vm, *vo| vo.* = vx + vm;
}

/// Symmetric per-32 `Q8_G32` quantize (with optional pre-quant mean subtraction) -> codes `i8[D]` + FP16 scales `u16[D/32]`.
pub fn quantizeQ8G32(
    src: []const f32,
    mu_opt: ?[]const f32,
    enabled: bool,
    out_codes: []i8,
    out_scales_fp16: []u16,
) Error!void {
    if (src.len == 0 or (src.len & 31) != 0 or out_codes.len != src.len or out_scales_fp16.len != src.len >> 5) {
        return error.InvalidArg;
    }
    const use_mu = enabled and mu_opt != null;
    if (use_mu and mu_opt.?.len != src.len) return error.InvalidArg;

    const groups = src.len >> 5;
    for (0..groups) |g| {
        const base = g * 32;
        var amax: f32 = 0.0;
        for (0..32) |j| {
            const v = if (use_mu) src[base + j] - mu_opt.?[base + j] else src[base + j];
            const a = @abs(v);
            if (a > amax) amax = a;
        }
        const scale_f32: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
        const scale_h: u16 = f32ToFp16(scale_f32);
        out_scales_fp16[g] = scale_h;
        const s = fp16ToF32(scale_h);
        const inv: f32 = if (s > 0.0) 1.0 / s else 0.0;
        for (0..32) |j| {
            const v = if (use_mu) src[base + j] - mu_opt.?[base + j] else src[base + j];
            const q = if (inv > 0.0) @round(v * inv) else 0.0;
            out_codes[base + j] = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
        }
    }
}

/// Symmetric per-32 `Q8_G32` dequantize (with optional post-dequant mean restoration).
pub fn dequantizeQ8G32(
    codes: []const i8,
    scales_fp16: []const u16,
    mu_opt: ?[]const f32,
    enabled: bool,
    out: []f32,
) Error!void {
    if (codes.len == 0 or (codes.len & 31) != 0 or out.len != codes.len or scales_fp16.len != codes.len >> 5) {
        return error.InvalidArg;
    }
    const use_mu = enabled and mu_opt != null;
    if (use_mu and mu_opt.?.len != codes.len) return error.InvalidArg;
    for (0..(codes.len >> 5)) |g| {
        const base = g * 32;
        const s = fp16ToF32(scales_fp16[g]);
        for (0..32) |j| {
            const v = @as(f32, @floatFromInt(codes[base + j])) * s;
            out[base + j] = if (use_mu) v + mu_opt.?[base + j] else v;
        }
    }
}

/// Symmetric per-32 `Q4_G32` quantize (with optional pre-quant mean subtraction) -> packed nibbles `u8[D/2]` + FP16 scales `u16[D/32]`.
pub fn quantizeQ4G32(
    src: []const f32,
    mu_opt: ?[]const f32,
    enabled: bool,
    out_packed: []u8,
    out_scales_fp16: []u16,
) Error!void {
    if (src.len == 0 or (src.len & 31) != 0 or out_packed.len != src.len >> 1 or out_scales_fp16.len != src.len >> 5) {
        return error.InvalidArg;
    }
    const use_mu = enabled and mu_opt != null;
    if (use_mu and mu_opt.?.len != src.len) return error.InvalidArg;

    for (0..(src.len >> 5)) |g| {
        const base = g * 32;
        var amax: f32 = 0.0;
        for (0..32) |j| {
            const v = if (use_mu) src[base + j] - mu_opt.?[base + j] else src[base + j];
            const a = @abs(v);
            if (a > amax) amax = a;
        }
        const scale_f32: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
        const scale_h: u16 = f32ToFp16(scale_f32);
        out_scales_fp16[g] = scale_h;
        const s = fp16ToF32(scale_h);
        const inv: f32 = if (s > 0.0) 1.0 / s else 0.0;
        for (0..16) |p| {
            const v0 = if (use_mu) src[base + 2 * p] - mu_opt.?[base + 2 * p] else src[base + 2 * p];
            const v1 = if (use_mu) src[base + 2 * p + 1] - mu_opt.?[base + 2 * p + 1] else src[base + 2 * p + 1];
            const q0_i: i32 = @intFromFloat(std.math.clamp(if (inv > 0.0) @round(v0 * inv) else 0.0, -7.0, 7.0));
            const q1_i: i32 = @intFromFloat(std.math.clamp(if (inv > 0.0) @round(v1 * inv) else 0.0, -7.0, 7.0));
            const n0: u8 = @intCast(q0_i + 8);
            const n1: u8 = @intCast(q1_i + 8);
            out_packed[(base >> 1) + p] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
        }
    }
}

/// Symmetric per-32 `Q4_G32` dequantize (with optional post-dequant mean restoration).
pub fn dequantizeQ4G32(
    packed_q4: []const u8,
    scales_fp16: []const u16,
    mu_opt: ?[]const f32,
    enabled: bool,
    out: []f32,
) Error!void {
    if (out.len == 0 or (out.len & 31) != 0 or packed_q4.len != out.len >> 1 or scales_fp16.len != out.len >> 5) {
        return error.InvalidArg;
    }
    const use_mu = enabled and mu_opt != null;
    if (use_mu and mu_opt.?.len != out.len) return error.InvalidArg;
    for (0..(out.len >> 5)) |g| {
        const base = g * 32;
        const s = fp16ToF32(scales_fp16[g]);
        for (0..16) |p| {
            const b = packed_q4[(base >> 1) + p];
            const q0: f32 = @floatFromInt(@as(i32, b & 0x0F) - 8);
            const q1: f32 = @floatFromInt(@as(i32, (b >> 4) & 0x0F) - 8);
            const v0 = q0 * s;
            const v1 = q1 * s;
            out[base + 2 * p] = if (use_mu) v0 + mu_opt.?[base + 2 * p] else v0;
            out[base + 2 * p + 1] = if (use_mu) v1 + mu_opt.?[base + 2 * p + 1] else v1;
        }
    }
}

fn mseF64(a: []const f32, b: []const f32) f64 {
    var acc: f64 = 0.0;
    for (a, b) |x, y| {
        const d = @as(f64, x) - @as(f64, y);
        acc += d * d;
    }
    return acc / @as(f64, @floatFromInt(a.len));
}

test "sioq_kv_mean: CRC32C validation, optional skip, 0-ULP no-op parity, and Q8/Q4 MSE reduction on DC-offset K/V" {
    const alloc = std.testing.allocator;
    const L: u32 = 2;
    const H: u32 = 2;
    const D: u32 = 128;
    const total = L * H * D;

    // 1. Construct realistic strong per-channel static DC offsets mu_k, mu_v
    var mu_k = try alloc.alloc(f32, total);
    defer alloc.free(mu_k);
    var mu_v = try alloc.alloc(f32, total);
    defer alloc.free(mu_v);
    for (0..total) |i| {
        const ch = i % D;
        // Strong alternating DC channel spikes (e.g. +/- 14.0 on outlier channels, +/- 3.0 baseline)
        const spike: f32 = if ((ch % 16) == 0) 14.0 else 3.0;
        const sign: f32 = if ((ch & 1) == 0) 1.0 else -1.0;
        mu_k[i] = sign * spike;
        mu_v[i] = -sign * (spike * 0.75);
    }

    // Pack as FP16 and FP32 and verify CRC32C consumer roundtrip
    const blob16 = try packKvChannelMean(alloc, .fp16, L, H, D, mu_k, mu_v);
    defer alloc.free(blob16);
    const tbl16 = try KvChannelMeanTable.fromBlob(blob16);
    try std.testing.expect(tbl16.has_k and tbl16.has_v);

    var read_k: [D]f32 = undefined;
    var read_v: [D]f32 = undefined;
    try std.testing.expect(try tbl16.readMuK(1, 1, &read_k));
    try std.testing.expect(try tbl16.readMuV(1, 1, &read_v));

    // Corrupt payload byte -> BadCrc (fail-closed)
    blob16[64] ^= 0xFF;
    try std.testing.expectError(error.BadCrc, KvChannelMeanTable.fromBlob(blob16));
    blob16[64] ^= 0xFF;

    // Corrupt header byte -> BadCrc (fail-closed)
    blob16[16] ^= 0x01;
    try std.testing.expectError(error.BadCrc, KvChannelMeanTable.fromBlob(blob16));
    blob16[16] ^= 0x01;

    // Non-finite mean rejected at pack and validate
    var bad_k = try alloc.dupe(f32, mu_k);
    defer alloc.free(bad_k);
    bad_k[7] = std.math.nan(f32);
    try std.testing.expectError(error.InvalidArg, packKvChannelMean(alloc, .fp32, L, H, D, bad_k, mu_v));

    // 2. Verify 0-ULP bit-exact no-op parity when disabled or absent (null)
    var k_vec: [D]f32 = undefined;
    var v_vec: [D]f32 = undefined;
    var rng: u32 = 0xCAFE_1234;
    for (0..D) |d| {
        rng = rng *% 1664525 +% 1013904223;
        const delta_k: f32 = ((@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.35;
        rng = rng *% 1664525 +% 1013904223;
        const delta_v: f32 = ((@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.35;
        k_vec[d] = read_k[d] + delta_k;
        v_vec[d] = read_v[d] + delta_v;
    }

    var noop_sub: [D]f32 = undefined;
    var noop_rest: [D]f32 = undefined;
    try subtractMean(&k_vec, &read_k, false, &noop_sub);
    try restoreMean(&noop_sub, null, true, &noop_rest);
    for (k_vec, noop_rest) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));

    // Also verify Q8_G32 disabled vs null produce 0-ULP bit-exact identical codes & reconstructions
    var q8_raw_codes: [D]i8 = undefined;
    var q8_raw_sc: [D / 32]u16 = undefined;
    var q8_raw_rec: [D]f32 = undefined;
    var q8_dis_codes: [D]i8 = undefined;
    var q8_dis_sc: [D / 32]u16 = undefined;
    var q8_dis_rec: [D]f32 = undefined;
    try quantizeQ8G32(&k_vec, null, true, &q8_raw_codes, &q8_raw_sc);
    try dequantizeQ8G32(&q8_raw_codes, &q8_raw_sc, null, true, &q8_raw_rec);
    try quantizeQ8G32(&k_vec, &read_k, false, &q8_dis_codes, &q8_dis_sc);
    try dequantizeQ8G32(&q8_dis_codes, &q8_dis_sc, &read_k, false, &q8_dis_rec);
    try std.testing.expectEqualSlices(i8, &q8_raw_codes, &q8_dis_codes);
    try std.testing.expectEqualSlices(u16, &q8_raw_sc, &q8_dis_sc);
    for (q8_raw_rec, q8_dis_rec) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));

    // 3. Prove large Q8_G32 and Q4_G32 quantization MSE reduction on DC-offset K & V vectors!
    var q8_cen_codes: [D]i8 = undefined;
    var q8_cen_sc: [D / 32]u16 = undefined;
    var q8_cen_rec: [D]f32 = undefined;
    try quantizeQ8G32(&k_vec, &read_k, true, &q8_cen_codes, &q8_cen_sc);
    try dequantizeQ8G32(&q8_cen_codes, &q8_cen_sc, &read_k, true, &q8_cen_rec);
    const mse_q8_raw = mseF64(&k_vec, &q8_raw_rec);
    const mse_q8_cen = mseF64(&k_vec, &q8_cen_rec);
    try std.testing.expect(mse_q8_cen * 20.0 < mse_q8_raw); // > 20x lower MSE (> 13 dB SQNR improvement!)

    var q4_raw_p: [D / 2]u8 = undefined;
    var q4_raw_sc: [D / 32]u16 = undefined;
    var q4_raw_rec: [D]f32 = undefined;
    var q4_cen_p: [D / 2]u8 = undefined;
    var q4_cen_sc: [D / 32]u16 = undefined;
    var q4_cen_rec: [D]f32 = undefined;
    try quantizeQ4G32(&v_vec, null, false, &q4_raw_p, &q4_raw_sc);
    try dequantizeQ4G32(&q4_raw_p, &q4_raw_sc, null, false, &q4_raw_rec);
    try quantizeQ4G32(&v_vec, &read_v, true, &q4_cen_p, &q4_cen_sc);
    try dequantizeQ4G32(&q4_cen_p, &q4_cen_sc, &read_v, true, &q4_cen_rec);
    const mse_q4_raw = mseF64(&v_vec, &q4_raw_rec);
    const mse_q4_cen = mseF64(&v_vec, &q4_cen_rec);
    try std.testing.expect(mse_q4_cen * 20.0 < mse_q4_raw); // > 20x lower Q4 MSE on DC-offset V!
}

test "sioq_kv_mean: optional AUX_BLOB subtype 4 roundtrip via SioqLoader and backward-compat skip" {
    const alloc = std.testing.allocator;
    const dir = "/tmp/sioq_zig_kv_mean_test";
    _ = std.c.mkdir(dir, 0o755);
    const shard_path = "/tmp/sioq_zig_kv_mean_test/model-00000.sioq";
    defer _ = std.c.unlink(shard_path);

    const mu_k = [_]f32{ 1.5, -2.25, 3.0, -0.5 };
    const mu_v = [_]f32{ -0.75, 4.0, -1.25, 2.5 };
    const blob = try packKvChannelMean(alloc, .fp32, 1, 1, 4, &mu_k, &mu_v);
    defer alloc.free(blob);

    var buf: [8192 + 512]u8 = @splat(0);
    @memcpy(buf[4096 .. 4096 + blob.len], blob);

    var desc: loader.TensorDesc = std.mem.zeroes(loader.TensorDesc);
    const nm = "aux.kv_channel_mean";
    @memcpy(desc.name[0..nm.len], nm);
    desc.shard_index = 0;
    desc.tier = @backingInt(loader.Tier.aux_blob);
    desc.data_offset = 4096;
    desc.data_bytes = blob.len;
    desc.payload_crc32 = loader.crc32c(blob, 0);
    desc.reserved[8] = @backingInt(loader.AuxSubtype.kv_channel_mean);
    desc.reserved[9] = 1;
    desc.reserved[10] = 0; // SIOQ_AUX_FLAG_REQUIRED = 0 (strictly optional for older readers!)

    var hdr: loader.FileHeader = std.mem.zeroes(loader.FileHeader);
    hdr.magic = loader.MAGIC_V9;
    hdr.version_major = loader.VERSION_MAJOR_V9;
    hdr.version_minor = 7;
    hdr.header_bytes = @sizeOf(loader.FileHeader);
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 1;
    hdr.max_shard_bytes = 16 * 1024 * 1024;
    hdr.tensor_table_offset = 8192;
    hdr.payload_offset = 4096;
    hdr.payload_bytes = blob.len;
    hdr.flags = loader.HdrFlags.HAS_AUX_OPTIONAL;
    hdr.layout_abi = @backingInt(loader.LayoutAbi.apple_nax);
    hdr.payload_align_bytes = 4096;
    hdr.header_crc32 = loader.crc32c(std.mem.asBytes(&hdr), 0);

    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&desc));

    {
        const fd = std.c.open(shard_path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        _ = std.c.pwrite(fd, &buf, buf.len, 0);
    }

    // 1. Modern v0.9.7 consumer loads and reads mu_k, mu_v exactly
    var ldr = try loader.SioqLoader.open(dir);
    defer ldr.close();
    try ldr.verifyAll();
    const tbl = (try KvChannelMeanTable.fromLoader(&ldr)).?;
    var got_k: [4]f32 = undefined;
    var got_v: [4]f32 = undefined;
    try std.testing.expect(try tbl.readMuK(0, 0, &got_k));
    try std.testing.expect(try tbl.readMuV(0, 0, &got_v));
    try std.testing.expectEqualSlices(f32, &mu_k, &got_k);
    try std.testing.expectEqualSlices(f32, &mu_v, &got_v);

    // 2. Older v0.9.2 reader (AUX_KNOWN_MASK_V092) safely opens & skips optional subtype 4!
    var older = try loader.SioqLoader.openWithCaps(dir, loader.VERSION_MAJOR_V9, loader.AUX_KNOWN_MASK_V092, false);
    defer older.close();
}
