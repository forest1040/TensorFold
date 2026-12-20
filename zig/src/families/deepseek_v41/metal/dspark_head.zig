//! The DSpark drafter's own FP8 copy of the shared vocabulary head: E4M3 codes and E8M0 scales a 32x32 block.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");

const Config = host.config.Config;
const Pack = host.pack.Pack;

/// The drafter's head in one buffer: codes [vocab][hidden] (FP8), [vocab][hidden/2] (MXFP4), or [vocab][hidden/4] (Q2_S64), then scales.
pub const Head = struct {
    buf: mtl.Buffer,
    fp8: weights.Fp8,
    is_fp4: bool = false,
    is_q2_s64: bool = false,

    pub fn deinit(h: *Head) void {
        h.buf.deinit();
    }
};

fn useFp4Head() bool {
    const o = std.c.getenv("TF_DSV41_DSPARK_FP4_HEAD") orelse return false;
    const os = std.mem.span(o);
    return std.mem.eql(u8, os, "1") or std.mem.eql(u8, os, "true");
}

fn useQ2S64Head() bool {
    return host.p2_head_markov.dsparkQ2HeadEnabled();
}

/// The release's bf16 head quantized for the drafter's rows; null when a dimension is not a whole number of 32s.
pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config) !?Head {
    const n: usize = c.vocab;
    const k: usize = c.hidden;
    if (n % 32 != 0 or k % 32 != 0) return null;
    const info = pack.get("head.weight") orelse return null;
    if (!info.is(.bf16, &.{ n, k })) return error.BadNativeTensor;
    const src = try a.alloc(u16, n * k);
    defer a.free(src);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(src));
    if (useQ2S64Head() and k % 64 == 0) {
        const cbytes = host.p2_head_markov.Q2S64Table.codeBytes(n, k);
        const soff = std.mem.alignForward(usize, cbytes, 256);
        const sbytes = host.p2_head_markov.Q2S64Table.scaleBytes(n, k);
        const buf = try device.buffer(soff + sbytes, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const out = buf.contents();
        const scales: []f16 = @alignCast(std.mem.bytesAsSlice(f16, out[soff..][0..sbytes]));
        quantizeQ2S64(src, n, k, out[0..cbytes], scales);
        return .{ .buf = buf, .fp8 = .{ .w = .{ .buf = buf }, .s = .{ .buf = buf, .off = soff }, .k = @intCast(k), .n = @intCast(n) }, .is_q2_s64 = true };
    }
    if (useFp4Head()) {
        const cbytes = n * (k / 2);
        const soff = std.mem.alignForward(usize, cbytes, 256);
        const sbytes = n * (k / 32);
        const buf = try device.buffer(soff + sbytes, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const out = buf.contents();
        quantizeFp4(src, n, k, out[0..cbytes], out[soff..][0..sbytes]);
        return .{ .buf = buf, .fp8 = .{ .w = .{ .buf = buf }, .s = .{ .buf = buf, .off = soff }, .k = @intCast(k), .n = @intCast(n) }, .is_fp4 = true };
    }
    const soff = std.mem.alignForward(usize, n * k, 256);
    const sbytes = n / 32 * (k / 32);
    const buf = try device.buffer(soff + sbytes, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const out = buf.contents();
    quantize(src, n, k, out[0 .. n * k], out[soff..][0..sbytes]);
    return .{ .buf = buf, .fp8 = .{ .w = .{ .buf = buf }, .s = .{ .buf = buf, .off = soff }, .k = @intCast(k), .n = @intCast(n) }, .is_fp4 = false };
}

/// Multi-threaded Q2_S64 packer (4 levels {-3,-1,+1,+3} * step_f16 per 64 weights; ~165 MiB codes vs 662 MiB FP8).
pub fn quantizeQ2S64(w: []const u16, n: usize, k: usize, codes: []u8, scales: []f16) void {
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, n / 2048));
    const per = (n + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    const qfn = host.p2_head_markov.quantizeQ2S64Rows;
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, qfn, .{ w, k, codes, scales, @min(n, i * per), @min(n, (i + 1) * per) }) catch null;
    qfn(w, k, codes, scales, 0, @min(n, per));
    for (1..workers) |i| if (threads[i]) |t| t.join() else qfn(w, k, codes, scales, @min(n, i * per), @min(n, (i + 1) * per));
}

fn e2m1Nibble(v: f32) u8 {
    const sign: u8 = if (v < 0.0) 8 else 0;
    const a = @abs(v);
    const code: u8 = if (a < 0.25) 0 else if (a < 0.75) 1 else if (a < 1.25) 2 else if (a < 1.75) 3 else if (a < 2.5) 4 else if (a < 3.5) 5 else if (a < 5.0) 6 else 7;
    return sign | code;
}

fn scaleExpFp4(amax: f32) i32 {
    if (!(amax > 0) or !std.math.isFinite(amax)) return -126;
    var e: i32 = @intFromFloat(@ceil(std.math.log2(amax / 6.0)));
    while (e < 120 and amax > std.math.ldexp(@as(f32, 6.0), e)) e += 1;
    while (e > -126 and amax <= std.math.ldexp(@as(f32, 6.0), e - 1)) e -= 1;
    return std.math.clamp(e, -126, 120);
}

fn fp4Rows(w: []const u16, k: usize, codes: []u8, scales: []u8, first: usize, last: usize) void {
    const ng = k / 32;
    const kh = k / 2;
    for (first..last) |r| {
        const wrow = w[r * k ..][0..k];
        const crow = codes[r * kh ..][0..kh];
        const srow = scales[r * ng ..][0..ng];
        for (0..ng) |g| {
            const blk = wrow[g * 32 ..][0..32];
            var amax: f32 = 0;
            for (blk) |b| amax = @max(amax, @abs(bf16(b)));
            const e = scaleExpFp4(amax);
            srow[g] = @intCast(e + 127);
            const inv = std.math.ldexp(@as(f32, 1.0), -e);
            const dst = crow[g * 16 ..][0..16];
            for (0..16) |p| {
                const lo = e2m1Nibble(bf16(blk[2 * p]) * inv);
                const hi = e2m1Nibble(bf16(blk[2 * p + 1]) * inv);
                dst[p] = lo | (hi << 4);
            }
        }
    }
}

pub fn quantizeFp4(w: []const u16, n: usize, k: usize, codes: []u8, scales: []u8) void {
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, n / 2048));
    const per = (n + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, fp4Rows, .{ w, k, codes, scales, @min(n, i * per), @min(n, (i + 1) * per) }) catch null;
    fp4Rows(w, k, codes, scales, 0, @min(n, per));
    for (1..workers) |i| if (threads[i]) |t| t.join() else fp4Rows(w, k, codes, scales, @min(n, i * per), @min(n, (i + 1) * per));
}

const max_workers = 16;

/// bf16 w [n][k] into E4M3 codes [n][k] and E8M0 scales [n / 32][k / 32]; workers take whole block rows.
pub fn quantize(w: []const u16, n: usize, k: usize, codes: []u8, scales: []u8) void {
    const rows = n / 32;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, rows / 64));
    const per = (rows + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, blockRows, .{ w, k, codes, scales, @min(rows, i * per), @min(rows, (i + 1) * per) }) catch null;
    blockRows(w, k, codes, scales, 0, @min(rows, per));
    for (1..workers) |i| if (threads[i]) |t| t.join() else blockRows(w, k, codes, scales, @min(rows, i * per), @min(rows, (i + 1) * per));
}

/// Block rows [first, last): each 32x32 block's scale, then its codes.
fn blockRows(w: []const u16, k: usize, codes: []u8, scales: []u8, first: usize, last: usize) void {
    for (first..last) |br| for (0..k / 32) |bc| {
        var amax: f32 = 0;
        for (0..32) |r| for (w[(br * 32 + r) * k + bc * 32 ..][0..32]) |b| {
            amax = @max(amax, @abs(bf16(b)));
        };
        const e = scaleExp(amax);
        scales[br * (k / 32) + bc] = @intCast(e + 127);
        for (0..32) |r| {
            const at = (br * 32 + r) * k + bc * 32;
            for (w[at..][0..32], codes[at..][0..32]) |b, *q| q.* = e4m3(std.math.ldexp(bf16(b), -e));
        }
    };
}

fn bf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// The least power of two 2^e with amax <= 448 * 2^e, e in [-126, 120] (E8M0 codes 1 to 247; 0 for a zero block).
fn scaleExp(amax: f32) i32 {
    if (!(amax > 0) or !std.math.isFinite(amax)) return 0;
    var e: i32 = @intFromFloat(@ceil(std.math.log2(amax / 448.0)));
    while (e < 120 and amax > std.math.ldexp(@as(f32, 448), e)) e += 1;
    while (e > -126 and amax <= std.math.ldexp(@as(f32, 448), e - 1)) e -= 1;
    return std.math.clamp(e, -126, 120);
}

/// E4M3 (the fn form: no infinity, 0x7F NaN) of v, nearest even, saturating at 448.
pub fn e4m3(v: f32) u8 {
    const bits: u32 = @bitCast(v);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const a = bits & 0x7FFFFFFF;
    if (a >= 0x43E00000) return sign | 0x7E; // 448 and past it (and NaN, never in a finite head)
    if (a < 0x3C800000) {
        // under 2^-6: steps of 2^-9, so a * 512 rounded to even (8 is 2^-6 itself, code 0x08)
        const x = @as(f32, @bitCast(a)) * 512.0;
        const f = @floor(x);
        const d = x - f;
        const q: u8 = @intFromFloat(f);
        return sign | (q + @intFromBool(d > 0.5 or (d == 0.5 and q & 1 == 1)));
    }
    // three mantissa bits kept, nearest even; a carry moves the exponent up exactly
    const r = (a + 0x7FFFF + ((a >> 20) & 1)) >> 20;
    const code = ((r >> 3) - (127 - 7) * 1) << 3 | (r & 7);
    return sign | @as(u8, @intCast(@min(code, 0x7E)));
}

test "E4M3 codes round-trip every finite code and round ties to even" {
    const dec = host.engram_rows.e4m3;
    for (0..256) |i| {
        const code: u8 = @intCast(i);
        if (code & 0x7F == 0x7F) continue;
        try std.testing.expectEqual(code, e4m3(dec(code)));
    }
    try std.testing.expectEqual(@as(u8, 0x38), e4m3(1.0625)); // between 1 and 1.125: to 1
    try std.testing.expectEqual(@as(u8, 0x3A), e4m3(1.1875)); // between 1.125 and 1.25: to 1.25
    try std.testing.expectEqual(@as(u8, 0x7E), e4m3(1000));
    try std.testing.expectEqual(@as(u8, 0x00), e4m3(0x1p-11)); // a quarter step: 0
    try std.testing.expectEqual(@as(u8, 0x02), e4m3(0x1p-9 * 2.5)); // 2.5 steps: to 2
    try std.testing.expectEqual(@as(u8, 0x81), e4m3(-0x1p-9));
}

test "a block's scale puts its largest magnitude at or under 448, and the codes decode within half a step" {
    const a = std.testing.allocator;
    const n = 64;
    const k = 96;
    const w = try a.alloc(u16, n * k);
    defer a.free(w);
    var prng = std.Random.DefaultPrng.init(3);
    for (w, 0..) |*b, i| {
        const v = (prng.random().float(f32) * 2 - 1) * std.math.ldexp(@as(f32, 1), @as(i32, @intCast(i % 7)) - 9);
        b.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    }
    const codes = try a.alloc(u8, n * k);
    defer a.free(codes);
    var scales: [(n / 32) * (k / 32)]u8 = undefined;
    quantize(w, n, k, codes, &scales);
    const one = try a.alloc(u8, n * k);
    defer a.free(one);
    var s1: [(n / 32) * (k / 32)]u8 = undefined;
    blockRows(w, k, one, &s1, 0, n / 32);
    try std.testing.expectEqualSlices(u8, one, codes);
    try std.testing.expectEqualSlices(u8, &s1, &scales);
    for (0..n) |r| for (0..k) |i| {
        const e = @as(i32, scales[(r / 32) * (k / 32) + i / 32]) - 127;
        const got = host.engram_rows.e4m3(codes[r * k + i]) * std.math.ldexp(@as(f32, 1), e);
        const want = bf16(w[r * k + i]);
        try std.testing.expect(@abs(want) <= 448 * std.math.ldexp(@as(f32, 1), e));
        try std.testing.expect(@abs(got - want) <= @max(@abs(want) / 16, std.math.ldexp(@as(f32, 1), e - 10)));
    };
}
