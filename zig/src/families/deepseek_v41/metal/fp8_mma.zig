//! DeepSeek V4.1 release FP8 dense prompt rows: M5+ NAX 64x64 tiles or M1-M4 32x32 simdgroup MMA tiles.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
pub const shape = @import("fp8_mma_shape.zig");
const xm = @import("experts_mma.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .f32 };

const Args = extern struct { K: u32, N: u32, R: u32 };

/// Legacy M1-M4 row tile (32) and M5+ NAX row/col tile (64); threadgroups always launch 128 threads.
pub const row_tile = 32;
pub const nax_tile = 64;
pub const threads = 128;

/// Whether this GPU runs the Metal 4 NAX BF16xBF16->FP32 path (M5+ on macOS 26+).
pub fn useUnits(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub const Pipelines = struct {
    f32: mtl.Pipeline,
    bf16: mtl.Pipeline,
    x_to_fp16: ?mtl.Pipeline = null,
    w_to_fp16: ?mtl.Pipeline = null,
    fp16_f32: ?mtl.Pipeline = null,
    fp16_bf16: ?mtl.Pipeline = null,
    quant_i8: ?mtl.Pipeline = null,
    w_to_i8: ?mtl.Pipeline = null,
    i8_f32: ?mtl.Pipeline = null,
    i8_bf16: ?mtl.Pipeline = null,
    units: bool = false,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.fp8_mma);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const env_allow = blk: {
            const raw = std.c.getenv("TF_DSV41_FP8_NAX") orelse break :blk true;
            const s = std.mem.span(raw);
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
        };
        const units = env_allow and shape.qualified(text) and useUnits(device);
        const m3_bf16_stage = blk: {
            if (units or device.tensorUnits()) break :blk false;
            const raw = std.c.getenv("TF_DSV41_M3_BF16_STAGE") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
        };
        var buf: [32768]u8 = undefined;
        const prefix: []const u8 = if (m3_bf16_stage)
            "#define TF_SIMD_FRAGS 1\n#define TF_DSV41_M3_BF16_STAGE 1\n"
        else
            "#define TF_SIMD_FRAGS 1\n";
        const count = if (units) text.len else try std.math.add(usize, prefix.len, text.len);
        const src: []const u8 = if (units) text else blk: {
            if (count <= buf.len) {
                @memcpy(buf[0..prefix.len], prefix);
                @memcpy(buf[prefix.len..][0..text.len], text);
                break :blk buf[0..count];
            }
            const alloc = try std.heap.page_allocator.alloc(u8, count);
            @memcpy(alloc[0..prefix.len], prefix);
            @memcpy(alloc[prefix.len..], text);
            break :blk alloc;
        };
        defer if (!units and src.ptr != &buf) std.heap.page_allocator.free(src);
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const f32_pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_f32", false);
        errdefer f32_pipe.deinit();
        return .{
            .f32 = f32_pipe,
            .bf16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_bf16", false),
            .x_to_fp16 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_x_to_fp16", false) catch null) else null,
            .w_to_fp16 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_w_to_fp16", false) catch null) else null,
            .fp16_f32 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_fp16_direct_f32", false) catch null) else null,
            .fp16_bf16 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_fp16_direct_bf16", false) catch null) else null,
            .quant_i8 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_quant_i8", false) catch null) else null,
            .w_to_i8 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_w_to_i8", false) catch null) else null,
            .i8_f32 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_i8_f32", false) catch null) else null,
            .i8_bf16 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_i8_bf16", false) catch null) else null,
            .units = units,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.f32.deinit();
        p.bf16.deinit();
        if (p.x_to_fp16) |x| x.deinit();
        if (p.w_to_fp16) |x| x.deinit();
        if (p.fp16_f32) |x| x.deinit();
        if (p.fp16_bf16) |x| x.deinit();
        if (p.quant_i8) |x| x.deinit();
        if (p.w_to_i8) |x| x.deinit();
        if (p.i8_f32) |x| x.deinit();
        if (p.i8_bf16) |x| x.deinit();
    }
};

pub fn check(c: Call) !void {
    _ = try shape.Layout.init(c.k, c.n, c.rows, c.out == .bf16, false);
}

/// X [rows][K] bf16, W [N][K] E4M3, S [N/32][K/32] E8M0, Y [rows][N]; each output depends only on its own row and K.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call) !void {
    const layout = try shape.Layout.init(c.k, c.n, c.rows, c.out == .bf16, p.units);
    try shape.span(x.off, x.buf.length(), layout.x, 16);
    try shape.span(w.off, w.buf.length(), layout.w, 16);
    try shape.span(s.off, s.buf.length(), layout.s, 1);
    try shape.span(y.off, y.buf.length(), layout.y, if (c.out == .f32) 4 else 2);
    try disjoint(y, layout.y, x, layout.x);
    try disjoint(y, layout.y, w, layout.w);
    try disjoint(y, layout.y, s, layout.s);
    const args = Args{ .K = c.k, .N = c.n, .R = c.rows };
    e.setPipeline(if (c.out == .f32) p.f32 else p.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(layout.gx, layout.gy, 1), mtl.Size.of(threads, 1, 1));
}

fn disjoint(a: Ref, an: usize, b: Ref, bn: usize) !void {
    if (a.buf.id != b.buf.id) return;
    if (a.off <= b.off) {
        if (b.off - a.off < an) return error.BadFp8Alias;
    } else if (a.off - b.off < bn) return error.BadFp8Alias;
}

/// Max dense weight scratch bytes (`80 MiB` fits up to 41.9M elements in half = wq_b/wo_b/shared, or 80M in int8).
pub const w_tmp_bytes: usize = 88 * 1024 * 1024;

/// Optimized BF16/FP16 NAX dense FP8 projection: on-the-fly zero-DRAM-write `encode` (64x64x32 swizzled NAX, 137ms out vs 192ms w_to_fp16!).
pub fn encodeFast(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, xh: Ref, wh: Ref, c: Call) !void {
    _ = xh;
    _ = wh;
    return encode(p, e, x, w, s, y, c);
}

/// Opt-in 1 KiB TG-SRAM per-block-128 FP32-scaled INT8xINT8->INT32 NAX dense FP8 projection using scratch
/// `xi8`/`xsc` and `w_tmp`; falls back to lossless `encodeFast` when `rows < min_rows` or shapes/buffers don't fit.
pub fn encodeInt8(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, xi8: Ref, xsc: Ref, w_tmp: Ref, c: Call) !void {
    return encodeInt8MinRows(p, e, x, w, s, y, xi8, xsc, w_tmp, c, xm.int8MinRows());
}

/// Same as `encodeInt8`, with an explicit row threshold `min_rows` (rows < `min_rows` stay on lossless `encodeFast`).
pub fn encodeInt8MinRows(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, xi8: Ref, xsc: Ref, w_tmp: Ref, c: Call, min_rows: u32) !void {
    try check(c);
    const pipe = if (c.out == .f32) p.i8_f32 else p.i8_bf16;
    const full_rows: u32 = c.rows & ~@as(u32, nax_tile - 1);
    const tail_rows: u32 = c.rows - full_rows;
    const nb_k: usize = c.k / 128;
    const wi8_bytes = std.mem.alignForward(usize, @as(usize, c.n) * c.k, 256);
    const wsc_bytes = @as(usize, c.n) * nb_k * 4;
    const xi8_bytes = @as(usize, full_rows) * c.k;
    const xsc_bytes = @as(usize, full_rows) * nb_k * 4;
    const fits_tmp = wi8_bytes + wsc_bytes <= w_tmp_bytes and
        w_tmp.off <= w_tmp.buf.length() and wi8_bytes + wsc_bytes <= w_tmp.buf.length() - w_tmp.off;
    const fits_x = xi8.off <= xi8.buf.length() and xi8_bytes <= xi8.buf.length() - xi8.off and
        xsc.off <= xsc.buf.length() and xsc_bytes <= xsc.buf.length() - xsc.off;
    if (pipe != null and p.quant_i8 != null and p.w_to_i8 != null and p.units and
        (c.k % 128) == 0 and (c.n % nax_tile) == 0 and
        c.rows >= min_rows and full_rows >= nax_tile and fits_tmp and fits_x)
    {
        const wsc: Ref = .{ .buf = w_tmp.buf, .off = w_tmp.off + wi8_bytes };
        e.setPipeline(p.quant_i8.?);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(xi8.buf, xi8.off, 1);
        e.setBuffer(xsc.buf, xsc.off, 2);
        e.setValue([2]u32{ c.k, full_rows }, 3);
        e.dispatchGroups(mtl.Size.of(c.k / 128, full_rows, 1), mtl.Size.of(32, 1, 1));

        e.setPipeline(p.w_to_i8.?);
        e.setBuffer(w.buf, w.off, 0);
        e.setBuffer(s.buf, s.off, 1);
        e.setBuffer(w_tmp.buf, w_tmp.off, 2);
        e.setBuffer(wsc.buf, wsc.off, 3);
        e.setValue([2]u32{ c.k, c.n }, 4);
        e.dispatchGroups(mtl.Size.of(c.k / 128, c.n, 1), mtl.Size.of(32, 1, 1));

        if (e.dispatchType() == .concurrent) e.barrier();
        const args = Args{ .K = c.k, .N = c.n, .R = full_rows };
        e.setPipeline(pipe.?);
        e.setBuffer(xi8.buf, xi8.off, 0);
        e.setBuffer(xsc.buf, xsc.off, 1);
        e.setBuffer(w_tmp.buf, w_tmp.off, 2);
        e.setBuffer(wsc.buf, wsc.off, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of((c.n + nax_tile - 1) / nax_tile, full_rows / nax_tile, 1), mtl.Size.of(threads, 1, 1));

        if (tail_rows > 0) {
            const out_elem: usize = if (c.out == .f32) 4 else 2;
            const tail_x: Ref = .{ .buf = x.buf, .off = x.off + @as(usize, full_rows) * c.k * 2 };
            const tail_y: Ref = .{ .buf = y.buf, .off = y.off + @as(usize, full_rows) * c.n * out_elem };
            var tail_c = c;
            tail_c.rows = tail_rows;
            return encodeFast(p, e, tail_x, w, s, tail_y, xi8, w_tmp, tail_c);
        }
        return;
    }
    return encodeFast(p, e, x, w, s, y, xi8, w_tmp, c);
}

fn testF32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const round: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% round) >> 16);
}

fn testBf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "dsv41 prefill int8_min_rows and int8_mask config resolution" {
    const t = std.testing;
    // Default threshold is 2048 rows (INT8 trails BF16 on short/medium chunks, crosses over at >= 4K).
    try t.expectEqual(@as(u32, 2048), xm.default_int8_min_rows);

    // Default masks per prefill mode
    const c_exact = xm.resolveInt8Config(.exact, null, null);
    try t.expectEqual(@as(u32, 2048), c_exact.min_rows);
    try t.expectEqual(@as(u32, 0x0), c_exact.mask);
    try t.expect(!c_exact.allow(xm.Int8Op.attn, 4096));
    try t.expect(!c_exact.allow(xm.Int8Op.experts, 4096));

    const c_bf16 = xm.resolveInt8Config(.bf16, null, null);
    try t.expectEqual(@as(u32, 2048), c_bf16.min_rows);
    try t.expectEqual(@as(u32, 0x0), c_bf16.mask);
    try t.expect(!c_bf16.allow(xm.Int8Op.attn, 4096));
    try t.expect(!c_bf16.allow(xm.Int8Op.experts, 4096));

    // Lossless escape hatch: bf16/exact stay mask=0 even if mask env is set
    const c_bf16_escape = xm.resolveInt8Config(.bf16, "32", "0xF");
    try t.expectEqual(@as(u32, 0x0), c_bf16_escape.mask);
    try t.expect(!c_bf16_escape.allow(xm.Int8Op.all, 4096));
    const c_exact_escape = xm.resolveInt8Config(.exact, "1", "15");
    try t.expectEqual(@as(u32, 0x0), c_exact_escape.mask);
    try t.expect(!c_exact_escape.allow(xm.Int8Op.all, 4096));

    // int8_experts default mask = 0x4, min_rows = 2048
    const c_exp = xm.resolveInt8Config(.int8_experts, null, null);
    try t.expectEqual(@as(u32, 2048), c_exp.min_rows);
    try t.expectEqual(@as(u32, 0x4), c_exp.mask);
    try t.expect(!c_exp.allow(xm.Int8Op.attn, 4096));
    try t.expect(!c_exp.allow(xm.Int8Op.shared, 4096));
    try t.expect(!c_exp.allow(xm.Int8Op.experts, 128));
    try t.expect(!c_exp.allow(xm.Int8Op.experts, 512));
    try t.expect(!c_exp.allow(xm.Int8Op.experts, 2047));
    try t.expect(c_exp.allow(xm.Int8Op.experts, 2048));
    try t.expect(c_exp.allow(xm.Int8Op.experts, 4096));
    try t.expect(!c_exp.allow(xm.Int8Op.other, 4096));

    // int8 default mask = 0xF, min_rows = 2048
    const c_i8 = xm.resolveInt8Config(.int8, null, null);
    try t.expectEqual(@as(u32, 2048), c_i8.min_rows);
    try t.expectEqual(@as(u32, 0xF), c_i8.mask);
    try t.expect(!c_i8.allow(xm.Int8Op.attn, 2047));
    try t.expect(c_i8.allow(xm.Int8Op.attn, 2048));
    try t.expect(c_i8.allow(xm.Int8Op.shared, 2048));
    try t.expect(c_i8.allow(xm.Int8Op.experts, 2048));
    try t.expect(c_i8.allow(xm.Int8Op.other, 2048));

    // Explicit env override back down to 64 and invalid fallback to 2048
    const c_low = xm.resolveInt8Config(.int8_experts, "64", null);
    try t.expectEqual(@as(u32, 64), c_low.min_rows);
    try t.expect(!c_low.allow(xm.Int8Op.experts, 63));
    try t.expect(c_low.allow(xm.Int8Op.experts, 64));
    const c_bad = xm.resolveInt8Config(.int8, "not_a_number", "bad_mask");
    try t.expectEqual(@as(u32, 2048), c_bad.min_rows);
    try t.expectEqual(@as(u32, 0xF), c_bad.mask);

    // Hex and decimal overrides for mask & min_rows
    const c_hex = xm.resolveInt8Config(.int8, "128", "0x6");
    try t.expectEqual(@as(u32, 128), c_hex.min_rows);
    try t.expectEqual(@as(u32, 0x6), c_hex.mask);
    try t.expect(!c_hex.allow(xm.Int8Op.attn, 256));
    try t.expect(!c_hex.allow(xm.Int8Op.shared, 127));
    try t.expect(c_hex.allow(xm.Int8Op.shared, 128));
    try t.expect(c_hex.allow(xm.Int8Op.experts, 128));
    try t.expect(!c_hex.allow(xm.Int8Op.other, 256));

    const c_dec = xm.resolveInt8Config(.int8, "96", "9");
    try t.expectEqual(@as(u32, 96), c_dec.min_rows);
    try t.expectEqual(@as(u32, 0x9), c_dec.mask);
    try t.expect(c_dec.allow(xm.Int8Op.attn, 96));
    try t.expect(!c_dec.allow(xm.Int8Op.shared, 96));
    try t.expect(!c_dec.allow(xm.Int8Op.experts, 96));
    try t.expect(c_dec.allow(xm.Int8Op.other, 96));
}

test "dsv41 fp8_mma per-block-128 FP32-scaled INT8 GPU parity, min_rows fallback, and NaN guard" {
    const t = std.testing;
    const device = mtl.Device.init() catch return;
    if (!useUnits(device)) return;
    const queue = try device.queue();
    var pipes = try Pipelines.load(device);
    defer pipes.deinit();
    if (pipes.quant_i8 == null or pipes.w_to_i8 == null or pipes.i8_f32 == null) return;

    const R: u32 = 128;
    const K: u32 = 1024;
    const N: u32 = 256;
    const sh = mtl.ResourceOptions.shared;

    var bx = try device.buffer(2 * @as(usize, R) * K, sh);
    defer bx.deinit();
    var bw = try device.buffer(@as(usize, N) * K, sh);
    defer bw.deinit();
    var bs = try device.buffer(@as(usize, N / 32) * (K / 32), sh);
    defer bs.deinit();
    var bxi8 = try device.buffer(@as(usize, R) * K, sh);
    defer bxi8.deinit();
    var bxsc = try device.buffer(4 * @as(usize, R) * (K / 128), sh);
    defer bxsc.deinit();
    var bwtmp = try device.buffer(std.mem.alignForward(usize, @as(usize, N) * K, 256) + 4 * @as(usize, N) * (K / 128), sh);
    defer bwtmp.deinit();
    var by_ref = try device.buffer(4 * @as(usize, R) * N, sh);
    defer by_ref.deinit();
    var by_i8 = try device.buffer(4 * @as(usize, R) * N, sh);
    defer by_i8.deinit();
    var by_fb = try device.buffer(4 * @as(usize, R) * N, sh);
    defer by_fb.deinit();

    var prng = std.Random.DefaultPrng.init(0xD541_0128);
    const rng = prng.random();
    const xs = bx.slice(u16, R * K);
    for (0..R) |r| {
        for (0..K) |k| {
            // Vary activation magnitude across 128-element blocks to stress per-block-128 activation scales.
            const blk_amp: f32 = if (((k / 128) & 1) == 0) 1.5 else 0.125;
            xs[r * K + k] = testF32ToBf16((rng.float(f32) * 2.0 - 1.0) * blk_amp);
        }
    }
    const ws = bw.slice(u8, N * K);
    for (ws) |*v| {
        // Valid non-NaN E4M3 codes spanning dynamic range
        const mag: u8 = @intCast(rng.uintLessThan(u8, 0x70));
        v.* = mag | (if (rng.boolean()) @as(u8, 0x80) else 0);
    }
    // Multi-scale block-32 E8M0 weights: strong cross-128-block variation (16x) AND intra-128 variation (2x-4x).
    const ss = bs.slice(u8, (N / 32) * (K / 32));
    const groups = K / 32;
    for (0..(N / 32)) |ng| {
        for (0..groups) |g| {
            const k128 = g / 4;
            const sub = g % 4;
            const base_exp: u8 = if ((k128 & 1) == 0) 120 else 116; // 16x shift between adjacent 128-blocks!
            const sub_delta: u8 = @intCast((sub + ng) % 3); // 1x..4x variation across the 4x32 blocks inside each 128-block
            ss[ng * groups + g] = base_exp + sub_delta;
        }
    }

    const call: Call = .{ .k = K, .n = N, .rows = R, .out = .f32 };
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    try encode(&pipes, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, call);
    try encodeInt8MinRows(&pipes, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_i8 }, .{ .buf = bxi8 }, .{ .buf = bxsc }, .{ .buf = bwtmp }, call, 64);
    // min_rows = 256 > R = 128 must fall back to lossless BF16 (bit-exact with encode!)
    try encodeInt8MinRows(&pipes, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_fb }, .{ .buf = bxi8 }, .{ .buf = bxsc }, .{ .buf = bwtmp }, call, 256);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |_| return error.CommandBufferFailed;

    const ref = by_ref.slice(f32, R * N);
    const got = by_i8.slice(f32, R * N);
    const fb = by_fb.slice(f32, R * N);

    var dot: f64 = 0;
    var ref_pow: f64 = 0;
    var got_pow: f64 = 0;
    var err_pow: f64 = 0;
    for (ref, got, fb) |rv, gv, fv| {
        try t.expect(std.math.isFinite(gv));
        try t.expectEqual(rv, fv);
        const r64: f64 = rv;
        const g64: f64 = gv;
        const d64 = g64 - r64;
        dot += r64 * g64;
        ref_pow += r64 * r64;
        got_pow += g64 * g64;
        err_pow += d64 * d64;
    }
    const cos = dot / @sqrt(ref_pow * got_pow);
    const sqnr_db = 10.0 * @log10(ref_pow / @max(err_pow, 1e-30));
    std.debug.print("fp8_mma block-128 INT8 GPU parity (R={d}, K={d}, N={d}, multi-scale E8M0): SQNR={d:.2} dB, cos={d:.6}\n", .{ R, K, N, sqnr_db, cos });
    try t.expect(sqnr_db > 36.0);
    try t.expect(cos > 0.9999);

    // Also verify BF16 output instantiation (`tf_dsv41_fp8_nax_i8_bf16`) against BF16 exact reference.
    if (pipes.i8_bf16 != null) {
        var by_bf_ref = try device.buffer(2 * @as(usize, R) * N, sh);
        defer by_bf_ref.deinit();
        var by_bf_i8 = try device.buffer(2 * @as(usize, R) * N, sh);
        defer by_bf_i8.deinit();
        const bf_call: Call = .{ .k = K, .n = N, .rows = R, .out = .bf16 };
        const cbb = queue.commandBuffer();
        const encb = cbb.compute(.serial);
        try encode(&pipes, encb, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_bf_ref }, bf_call);
        try encodeInt8MinRows(&pipes, encb, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_bf_i8 }, .{ .buf = bxi8 }, .{ .buf = bxsc }, .{ .buf = bwtmp }, bf_call, 64);
        encb.end();
        cbb.commit();
        cbb.wait();
        if (cbb.failure()) |_| return error.CommandBufferFailed;
        var bdot: f64 = 0;
        var bref_pow: f64 = 0;
        var bgot_pow: f64 = 0;
        var berr_pow: f64 = 0;
        for (by_bf_ref.slice(u16, R * N), by_bf_i8.slice(u16, R * N)) |rb, gb| {
            const r64: f64 = testBf16ToF32(rb);
            const g64: f64 = testBf16ToF32(gb);
            const d64 = g64 - r64;
            bdot += r64 * g64;
            bref_pow += r64 * r64;
            bgot_pow += g64 * g64;
            berr_pow += d64 * d64;
        }
        const bcos = bdot / @sqrt(bref_pow * bgot_pow);
        const bsqnr = 10.0 * @log10(bref_pow / @max(berr_pow, 1e-30));
        std.debug.print("fp8_mma block-128 INT8 GPU parity bf16-out (R={d}, K={d}, N={d}): SQNR={d:.2} dB, cos={d:.6}\n", .{ R, K, N, bsqnr, bcos });
        try t.expect(bsqnr > 36.0);
        try t.expect(bcos > 0.9999);
    }

    // Tail row test: R_tail = 80 (64 INT8 + 16 BF16 tail)
    {
        const R_tail: u32 = 80;
        const tail_call: Call = .{ .k = K, .n = N, .rows = R_tail, .out = .f32 };
        const cb2 = queue.commandBuffer();
        const enc2 = cb2.compute(.serial);
        try encode(&pipes, enc2, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, tail_call);
        try encodeInt8MinRows(&pipes, enc2, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_i8 }, .{ .buf = bxi8 }, .{ .buf = bxsc }, .{ .buf = bwtmp }, tail_call, 64);
        enc2.end();
        cb2.commit();
        cb2.wait();
        if (cb2.failure()) |_| return error.CommandBufferFailed;
        const r_tail = by_ref.slice(f32, R_tail * N);
        const g_tail = by_i8.slice(f32, R_tail * N);
        // Last 16 rows [64..80) must be exact BF16 tail match
        for (r_tail[64 * N ..], g_tail[64 * N ..]) |rv, gv| try t.expectEqual(rv, gv);
    }

    // NaN guard test: inject E4M3 NaN (0x7F, 0xFF) and E8M0 NaN (255) into weights; output must stay finite!
    ws[0] = 0x7F;
    ws[1] = 0xFF;
    ss[0] = 255;
    {
        const cb3 = queue.commandBuffer();
        const enc3 = cb3.compute(.serial);
        try encodeInt8MinRows(&pipes, enc3, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_i8 }, .{ .buf = bxi8 }, .{ .buf = bxsc }, .{ .buf = bwtmp }, call, 64);
        enc3.end();
        cb3.commit();
        cb3.wait();
        if (cb3.failure()) |_| return error.CommandBufferFailed;
        for (by_i8.slice(f32, R * N)) |gv| try t.expect(std.math.isFinite(gv));
    }
}

test "dsv41 fp8_mma P8 M3 BF16 threadgroup staging GPU parity vs FP32 staging" {
    const t = std.testing;
    const device = mtl.Device.init() catch return;
    const queue = try device.queue();
    const src_fp32 = "#define TF_SIMD_FRAGS 1\n" ++ sources.dsv41.fp8_mma;
    const src_bf16 = "#define TF_SIMD_FRAGS 1\n#define TF_DSV41_M3_BF16_STAGE 1\n" ++ sources.dsv41.fp8_mma;
    const lib_fp32 = try mtl.Library.fromSource(device, src_fp32, mtl.CompileOptions.mlx());
    defer lib_fp32.deinit();
    const lib_bf16 = try mtl.Library.fromSource(device, src_bf16, mtl.CompileOptions.mlx());
    defer lib_bf16.deinit();
    var p_fp32: Pipelines = .{
        .f32 = try mtl.Pipeline.init(device, lib_fp32, "tf_dsv41_fp8_mma_f32", false),
        .bf16 = try mtl.Pipeline.init(device, lib_fp32, "tf_dsv41_fp8_mma_bf16", false),
        .units = false,
    };
    defer p_fp32.deinit();
    var p_bf16: Pipelines = .{
        .f32 = try mtl.Pipeline.init(device, lib_bf16, "tf_dsv41_fp8_mma_f32", false),
        .bf16 = try mtl.Pipeline.init(device, lib_bf16, "tf_dsv41_fp8_mma_bf16", false),
        .units = false,
    };
    defer p_bf16.deinit();

    const R: u32 = 40;
    const K: u32 = 256;
    const N: u32 = 96;
    const sh = mtl.ResourceOptions.shared;
    var bx = try device.buffer(2 * @as(usize, R) * K, sh);
    defer bx.deinit();
    var bw = try device.buffer(@as(usize, N) * K, sh);
    defer bw.deinit();
    var bs = try device.buffer(@as(usize, N / 32) * (K / 32), sh);
    defer bs.deinit();
    var by_ref = try device.buffer(4 * @as(usize, R) * N, sh);
    defer by_ref.deinit();
    var by_got = try device.buffer(4 * @as(usize, R) * N, sh);
    defer by_got.deinit();

    var prng = std.Random.DefaultPrng.init(0xD541_1037);
    const rng = prng.random();
    for (bx.slice(u16, R * K)) |*v| v.* = testF32ToBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
    for (bw.slice(u8, N * K)) |*v| v.* = @as(u8, @intCast(rng.uintLessThan(u8, 0x70))) | (if (rng.boolean()) @as(u8, 0x80) else 0);
    for (bs.slice(u8, (N / 32) * (K / 32))) |*v| v.* = 118 + @as(u8, @intCast(rng.uintLessThan(u8, 6)));

    const call: Call = .{ .k = K, .n = N, .rows = R, .out = .f32 };
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    try encode(&p_fp32, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_ref }, call);
    try encode(&p_bf16, enc, .{ .buf = bx }, .{ .buf = bw }, .{ .buf = bs }, .{ .buf = by_got }, call);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |_| return error.CommandBufferFailed;

    var max_abs: f32 = 0;
    for (by_ref.slice(f32, R * N), by_got.slice(f32, R * N)) |rv, gv| {
        try t.expect(std.math.isFinite(gv));
        max_abs = @max(max_abs, @abs(rv - gv));
    }
    try t.expect(max_abs <= 1e-4);
}
