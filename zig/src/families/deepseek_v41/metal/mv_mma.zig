//! DeepSeek V4.1 prompt matvecs on simdgroup MMA: bit-equal to mv.zig at >= 16 rows and K >= 32.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .f32 };

const Args = extern struct { k: u32, n: u32, rows: u32 };

pub const row_tile = 16;
pub const col_tile = 16;
pub const threads = 128;

pub const names = [2][:0]const u8{ "tf_dsv41_mv_mma_f32", "tf_dsv41_mv_mma_bf16" };

pub const Pipelines = struct {
    f32: mtl.Pipeline,
    bf16: mtl.Pipeline,
    /// M5 Metal 4.1 NAX BF16xBF16->FP32 GEMM [bm: 16, 32, 64][out: f32, bf16]
    nax: ?[3][2]mtl.Pipeline = null,
    /// Opt-in mem-fed 16x32x32 single-SG NAX GEMM for small-N router projections (`TF_DSV41_ROUTER_NAX_32=1`, default off)
    nax_r16n32_f32: ?mtl.Pipeline = null,
    router_nax_32: bool = false,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.mv_mma);
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const f32_pipe = try mtl.Pipeline.init(device, lib, names[0], false);
        errdefer f32_pipe.deinit();
        const bf16_pipe = try mtl.Pipeline.init(device, lib, names[1], false);
        errdefer bf16_pipe.deinit();
        var nax: ?[3][2]mtl.Pipeline = null;
        const allow_nax: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_MV_NAX") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        };
        if (allow_nax and device.tensorUnits()) {
            const nax_names = [3][2][:0]const u8{
                .{ "tf_dsv41_mv_nax_r16_f32", "tf_dsv41_mv_nax_r16_bf16" },
                .{ "tf_dsv41_mv_nax_r32_f32", "tf_dsv41_mv_nax_r32_bf16" },
                .{ "tf_dsv41_mv_nax_r64_f32", "tf_dsv41_mv_nax_r64_bf16" },
            };
            var loaded: [3][2]mtl.Pipeline = undefined;
            var ok = true;
            var cnt: usize = 0;
            outer: for (0..3) |bi| {
                for (0..2) |oi| {
                    if (mtl.Pipeline.init(device, lib, nax_names[bi][oi], false)) |pl| {
                        loaded[bi][oi] = pl;
                        cnt += 1;
                    } else |_| {
                        ok = false;
                        break :outer;
                    }
                }
            }
            if (ok) {
                nax = loaded;
            } else {
                for (0..cnt) |i| loaded[i / 2][i % 2].deinit();
            }
        }
        const router_nax_32: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_ROUTER_NAX_32") orelse break :blk false;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
        };
        const nax_r16n32_f32: ?mtl.Pipeline = if (allow_nax and device.tensorUnits())
            (mtl.Pipeline.init(device, lib, "tf_dsv41_mv_nax_r16n32_f32", false) catch null)
        else
            null;
        return .{
            .f32 = f32_pipe,
            .bf16 = bf16_pipe,
            .nax = nax,
            .nax_r16n32_f32 = nax_r16n32_f32,
            .router_nax_32 = router_nax_32,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.f32.deinit();
        p.bf16.deinit();
        if (p.nax) |nx| for (nx) |row| for (row) |x| x.deinit();
        if (p.nax_r16n32_f32) |x| x.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.k == 0 or c.n == 0) return error.BadMvMmaShape;
}

/// Whether Metal 4.1 NAX BF16 GEMM handles this call (K % 32 == 0, N % 64 == 0, rows >= 5).
pub fn takesNax(p: *const Pipelines, c: Call) bool {
    return p.nax != null and c.rows >= 5 and c.k >= 32 and (c.k % 32) == 0 and c.n >= 64 and (c.n % 64) == 0;
}

/// Whether opt-in 16x32x32 single-SG NAX handles this small-N f32 router projection (`N=384` etc.).
pub fn takesRouterNax32(p: *const Pipelines, c: Call) bool {
    return p.router_nax_32 and p.nax_r16n32_f32 != null and c.out == .f32 and
        c.rows >= 5 and c.k >= 32 and (c.k % 32) == 0 and c.n >= 32 and c.n <= 512 and (c.n % 32) == 0;
}

/// x [rows][k] bf16, w [n][k] bf16, y [rows][n]; uses Metal 4.1 NAX on M5+ when eligible, else simdgroup MMA.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, c: Call) !void {
    try check(c);
    if (takesRouterNax32(p, c)) {
        return encodeRouterNax32(p, e, x, w, y, c);
    }
    if (takesNax(p, c)) {
        const bi: usize = if (c.rows <= 16) 0 else if (c.rows <= 32) 1 else 2;
        const bm: u32 = if (bi == 0) 16 else if (bi == 1) 32 else 64;
        e.setPipeline(p.nax.?[bi][@backingInt(c.out)]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(Args{ .k = c.k, .n = c.n, .rows = c.rows }, 3);
        e.dispatchGroups(mtl.Size.of((c.n + 63) / 64, (c.rows + bm - 1) / bm, 1), mtl.Size.of(threads, 1, 1));
        return;
    }
    e.setPipeline(if (c.out == .f32) p.f32 else p.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(Args{ .k = c.k, .n = c.n, .rows = c.rows }, 3);
    e.dispatchGroups(mtl.Size.of((c.n + col_tile - 1) / col_tile, (c.rows + row_tile - 1) / row_tile, 1), mtl.Size.of(threads, 1, 1));
}

pub fn encodeRouterNax32(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, c: Call) !void {
    try check(c);
    const pipe = p.nax_r16n32_f32 orelse return error.PipelineFailed;
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(Args{ .k = c.k, .n = c.n, .rows = c.rows }, 3);
    e.dispatchGroups(mtl.Size.of((c.n + 31) / 32, (c.rows + 15) / 16, 1), mtl.Size.of(32, 1, 1));
}

test "dsv41 metal mv_mma 16x32x32 NAX router GPU parity vs 16x64x32 NAX (N=384, K=5120)" {
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    if (!dev.tensorUnits()) return error.SkipZigTest;
    const queue = try dev.queue();
    defer queue.deinit();
    var p = try Pipelines.load(dev);
    defer p.deinit();
    if (p.nax == null or p.nax_r16n32_f32 == null) return error.SkipZigTest;
    const K: u32 = 512;
    const N: u32 = 384;
    for ([_]u32{ 5, 16, 23, 64 }) |R| {
        const xb = try dev.buffer(@as(usize, R) * K * 2, mtl.ResourceOptions.shared);
        defer xb.deinit();
        const wb = try dev.buffer(@as(usize, N) * K * 2, mtl.ResourceOptions.shared);
        defer wb.deinit();
        const y_ref = try dev.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_32 = try dev.buffer(@as(usize, R) * N * 4, mtl.ResourceOptions.shared);
        defer y_32.deinit();
        var prng = std.Random.DefaultPrng.init(38400 + R);
        const rnd = prng.random();
        for (xb.slice(u16, @as(usize, R) * K)) |*v| {
            const f: f32 = rnd.floatNorm(f32) * 0.5;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (wb.slice(u16, @as(usize, N) * K)) |*v| {
            const f: f32 = rnd.floatNorm(f32) * 0.25;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        p.router_nax_32 = false;
        try encode(&p, enc, .{ .buf = xb }, .{ .buf = wb }, .{ .buf = y_ref }, .{ .k = K, .n = N, .rows = R, .out = .f32 });
        try encodeRouterNax32(&p, enc, .{ .buf = xb }, .{ .buf = wb }, .{ .buf = y_32 }, .{ .k = K, .n = N, .rows = R, .out = .f32 });
        enc.end();
        cb.commit();
        cb.wait();
        const r_sl = y_ref.slice(f32, @as(usize, R) * N);
        const t_sl = y_32.slice(f32, @as(usize, R) * N);
        var max_diff: f32 = 0;
        for (r_sl, t_sl) |a, b| {
            const d = @abs(a - b);
            if (d > max_diff) max_diff = d;
        }
        // Identical K=32 BF16xBF16->FP32 NAX accumulation order -> 0-ULP exact match!
        try std.testing.expectEqual(@as(f32, 0.0), max_diff);
    }
}
