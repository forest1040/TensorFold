//! The Neural Engine's compile and load times, its plane widths, and one projection against Metal's.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const Rig = @import("ane_bench_rig.zig").Rig;
const tools = @import("ane_bench_tools.zig");

const ane = mtl.ane;
const nowNs = tools.nowNs;
const physFootprintBytes = tools.physFootprintBytes;
const statsUs = tools.statsUs;
const buildClampedMlpProgram = tools.buildClampedMlpProgram;
const DequantStats = tools.DequantStats;
const dequantFp8 = tools.dequantFp8;
const bfRow = tools.bfRow;

/// Cold compile against cached load of one layer's shared expert.
pub fn programs(rig: *const Rig) !void {
    const a = rig.a;
    const H = rig.H;
    const W = rig.W;
    const mlp_blob = rig.mlp_blob;

    std.debug.print("\n[2] ANE Clamped-SwiGLU Shared Expert Compile / Load / Spatial Plane Width Sweep:\n", .{});
    {
        var tag_buf: [32]u8 = undefined;
        const cold_tag = try std.fmt.bufPrint(&tag_buf, "cold_{d}", .{nowNs()});
        var chosen_variant: []const u8 = "";

        var cold_ns: u64 = 0;
        var warm_ns: u64 = 0;
        const fp_before = physFootprintBytes();
        const p_cold = try buildClampedMlpProgram(a, H, W, 128, mlp_blob, cold_tag, &chosen_variant, &cold_ns);
        const cold_ms = @as(f64, @floatFromInt(cold_ns)) / 1e6;
        const fp_after = physFootprintBytes();
        p_cold.deinit();

        const p_warm = try buildClampedMlpProgram(a, H, W, 128, mlp_blob, cold_tag, &chosen_variant, &warm_ns);
        const warm_ms = @as(f64, @floatFromInt(warm_ns)) / 1e6;
        const fp_warm = physFootprintBytes();
        p_warm.deinit();

        std.debug.print("  Selected ANE MIL variant: {s}\n", .{chosen_variant});
        std.debug.print("  1-Layer Shared Expert (70.78 MB FP16): cold_compile={d:.1} ms, cached_load={d:.1} ms, footprint_delta_cold={d:.2} MiB, footprint_delta_warm={d:.2} MiB\n", .{
            cold_ms,
            warm_ms,
            @as(f64, @floatFromInt(fp_after -| fp_before)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(fp_warm -| fp_before)) / (1024.0 * 1024.0),
        });
    }
}

/// Evaluation time by plane width; the narrowest width the Neural Engine takes.
pub fn planeWidth(rig: *const Rig) !u32 {
    const a = rig.a;
    const device = rig.device;
    const H = rig.H;
    const W = rig.W;
    const mlp_blob = rig.mlp_blob;

    var min_valid_s: u32 = 128;
    for ([_]usize{ 1, 16, 32, 64, 128 }) |s_width| {
        var chosen_s: []const u8 = "";
        const prog_s = buildClampedMlpProgram(a, H, W, s_width, mlp_blob, "std", &chosen_s, null) catch |err| {
            std.debug.print("  plane s={d:>3}: REJECTED at compile ({s})\n", .{ s_width, @errorName(err) });
            continue;
        };
        defer prog_s.deinit();
        const sx = try ane.Surface.init(device, H * s_width * 2);
        defer sx.deinit();
        const sy = try ane.Surface.init(device, H * s_width * 2);
        defer sy.deinit();
        const req = prog_s.request(sx, sy) catch |err| {
            std.debug.print("  plane s={d:>3}: REJECTED at request ({s})\n", .{ s_width, @errorName(err) });
            continue;
        };
        defer req.deinit();
        var eval_ok = true;
        for (0..3) |_| {
            req.run() catch |err| {
                std.debug.print("  plane s={d:>3}: REJECTED at evaluate ({s})\n", .{ s_width, @errorName(err) });
                eval_ok = false;
                break;
            };
        }
        if (!eval_ok) continue;
        if (s_width < min_valid_s) min_valid_s = @intCast(s_width);
        var times: [25]u64 = undefined;
        for (&times) |*t| {
            const t0 = nowNs();
            try req.run();
            t.* = nowNs() - t0;
        }
        const st = try statsUs(&times, a);
        const gflops = (2.0 * 3.0 * @as(f64, @floatFromInt(H * W * s_width))) / (st[1] * 1e-6) / 1e9;
        std.debug.print("  plane s={d:>3}: ANE eval min/med/p95 = {d:>6.1} / {d:>6.1} / {d:>6.1} us ({d:>6.2} TFLOPS effective)\n", .{
            s_width, st[0], st[1], st[2], gflops / 1000.0,
        });
    }
    return min_valid_s;
}

/// One projection, w1 and then DSpark's main_proj: Metal's FP8 and BF16 against the Neural Engine's FP16.
pub fn projection(rig: *const Rig) !void {
    const a = rig.a;
    const io = rig.io;
    const c = rig.c;
    const device = rig.device;
    const queue = rig.queue;
    const pipes = rig.pipes;
    const pack = rig.pack;
    const w = rig.w;
    const H = rig.H;
    const W = rig.W;
    const w_gu_f16 = rig.w_gu_f16;
    const w1_bf16_buf = rig.w1_bf16_buf;
    const p_scratch = rig.p_scratch;
    const fp8_scratch = rig.fp8_scratch;
    const min_valid_s = rig.min_valid_s;

    std.debug.print("\n[3] Single Fixed-Shape Linear Projection: Metal (SiOQ FP8 & Dequant BF16) vs ANE FP16 1x1 Conv:\n", .{});
    {
        const w1_blob = try ane.Blob.init(a, &.{W * H});
        defer w1_blob.deinit(a);
        @memcpy(w1_blob.values(0, W * H), w_gu_f16[0 .. W * H]);
        for ([_]u32{ 1, 6, 16, 128, 512, 2048 }) |rows| {
            const s_plane: u32 = if (rows <= 16) min_valid_s else 128;
            const n_slices: u32 = (rows + s_plane - 1) / s_plane;
            const mil_w1 = try ane.conv(a, H, W, s_plane);
            defer a.free(mil_w1);
            const prog_w1 = try ane.Program.init(mil_w1, w1_blob.bytes);
            defer prog_w1.deinit();

            var in_s = try a.alloc(ane.Surface, n_slices);
            defer a.free(in_s);
            var out_s = try a.alloc(ane.Surface, n_slices);
            defer a.free(out_s);
            var reqs = try a.alloc(ane.Request, n_slices);
            defer a.free(reqs);
            for (0..n_slices) |i| {
                in_s[i] = try ane.Surface.init(device, H * s_plane * 2);
                out_s[i] = try ane.Surface.init(device, W * s_plane * 2);
                reqs[i] = try prog_w1.request(in_s[i], out_s[i]);
            }
            defer for (0..n_slices) |i| {
                reqs[i].deinit();
                out_s[i].deinit();
                in_s[i].deinit();
            };

            // Warmup & measure ANE eval
            for (reqs) |rq| try rq.run();
            var ane_t: [15]u64 = undefined;
            for (&ane_t) |*t| {
                const t0 = nowNs();
                for (reqs) |rq| try rq.run();
                t.* = nowNs() - t0;
            }
            const ane_st = try statsUs(&ane_t, a);

            // Measure Metal SiOQ FP8 on shared w1
            var fp8_t: [15]u64 = undefined;
            for (&fp8_t) |*t| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                if (rows == 1) {
                    try pkg.pipelines.fp8.encode(&pipes.fp8, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = fp8_scratch }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 });
                } else if (rows <= 16) {
                    try pkg.pipelines.fp8_tile.encode(&pipes.tile, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 }, .{});
                } else {
                    try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 });
                }
                e.end();
                const t0 = nowNs();
                cb.commit();
                cb.wait();
                t.* = nowNs() - t0;
            }
            const fp8_st = try statsUs(&fp8_t, a);

            // Measure Metal Dequantized BF16 on shared w1
            var bf16_t: [15]u64 = undefined;
            for (&bf16_t) |*t| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                if (rows <= 16) {
                    try pkg.glue.mv(&pipes.glue, e, p_scratch.hn2, .{ .buf = w1_bf16_buf, .off = 0 }, p_scratch.sg, rows, @intCast(H), @intCast(W), false);
                } else {
                    try pkg.mv_mma.encode(&pipes.mv_mma, e, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = w1_bf16_buf, .off = 0 }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .rows = rows, .k = @intCast(H), .n = @intCast(W), .out = .bf16 });
                }
                e.end();
                const t0 = nowNs();
                cb.commit();
                cb.wait();
                t.* = nowNs() - t0;
            }
            const bf16_st = try statsUs(&bf16_t, a);

            std.debug.print("  shared w1 (5120->2304) rows={d:>4} (s={d:>3}x{d:>2}): Metal_FP8={d:>7.1} us | Metal_BF16={d:>7.1} us | ANE_eval_only={d:>7.1} us\n", .{
                rows, s_plane, n_slices, fp8_st[1], bf16_st[1], ane_st[1],
            });
        }
    }

    // DSpark main_proj (15360 -> 5120) check (§4.4 Stage E gate!)
    if (c.mtp_layers > 0) {
        std.debug.print("\n[3b] DSpark Fixed-Shape `main_proj` (15360 -> 5120, 78.6 MB FP8 / 157.3 MB FP16) Metal FP8 vs ANE:\n", .{});
        var dw = try pkg.dspark_weights.load(a, io, device, pack, &c);
        defer dw.deinit();
        const mk: usize = dw.main_proj.k; // 15360
        const mn: usize = dw.main_proj.n; // 5120
        var mp_stats: DequantStats = .{};
        const mp_blob = try ane.Blob.init(a, &.{mn * mk});
        defer mp_blob.deinit(a);
        dequantFp8(dw.main_proj, mp_blob.values(0, mn * mk), null, &mp_stats);
        const mp_x = try device.buffer(128 * mk * 2, mtl.ResourceOptions.shared);
        defer mp_x.deinit();
        const mp_y = try device.buffer(128 * mn * 2, mtl.ResourceOptions.shared);
        defer mp_y.deinit();
        {
            var prng = std.Random.DefaultPrng.init(77);
            bfRow(mp_x.slice(u16, 128 * mk), prng.random(), 1.0);
        }

        for ([_]u32{ 1, 6, 8, 16, 128 }) |rows| {
            const s_plane: u32 = if (rows <= 16) min_valid_s else 128;
            const mil_mp = try ane.conv(a, mk, mn, s_plane);
            defer a.free(mil_mp);
            const t_load0 = nowNs();
            const prog_mp = try ane.Program.init(mil_mp, mp_blob.bytes);
            const load_ms = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e6;
            defer prog_mp.deinit();
            const sx = try ane.Surface.init(device, mk * s_plane * 2);
            defer sx.deinit();
            const sy = try ane.Surface.init(device, mn * s_plane * 2);
            defer sy.deinit();
            const rq = try prog_mp.request(sx, sy);
            defer rq.deinit();
            try rq.run();

            var ane_t: [15]u64 = undefined;
            for (&ane_t) |*t| {
                const t0 = nowNs();
                try rq.run();
                t.* = nowNs() - t0;
            }
            const ane_st = try statsUs(&ane_t, a);

            var fp8_t: [15]u64 = undefined;
            for (&fp8_t) |*t| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                if (rows == 1) {
                    try pkg.pipelines.fp8.encode(&pipes.fp8, e, .{ .buf = mp_x }, .{ .buf = dw.main_proj.w.buf, .off = dw.main_proj.w.off }, .{ .buf = dw.main_proj.s.buf, .off = dw.main_proj.s.off }, .{ .buf = fp8_scratch }, .{ .buf = mp_y }, .{ .k = @intCast(mk), .n = @intCast(mn), .rows = rows, .out = .bf16 });
                } else if (rows <= 16) {
                    try pkg.pipelines.fp8_tile.encode(&pipes.tile, e, .{ .buf = mp_x }, .{ .buf = dw.main_proj.w.buf, .off = dw.main_proj.w.off }, .{ .buf = dw.main_proj.s.buf, .off = dw.main_proj.s.off }, .{ .buf = mp_y }, .{ .k = @intCast(mk), .n = @intCast(mn), .rows = rows, .out = .bf16 }, .{});
                } else {
                    try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = mp_x }, .{ .buf = dw.main_proj.w.buf, .off = dw.main_proj.w.off }, .{ .buf = dw.main_proj.s.buf, .off = dw.main_proj.s.off }, .{ .buf = mp_y }, .{ .k = @intCast(mk), .n = @intCast(mn), .rows = rows, .out = .bf16 });
                }
                e.end();
                const t0 = nowNs();
                cb.commit();
                cb.wait();
                t.* = nowNs() - t0;
            }
            const fp8_st = try statsUs(&fp8_t, a);

            std.debug.print("  DSpark main_proj rows={d:>3} (s={d:>3}): Metal_FP8={d:>7.1} us | ANE_eval_only={d:>7.1} us (load={d:.1} ms)\n", .{
                rows, s_plane, fp8_st[1], ane_st[1], load_ms,
            });
        }
    }
}
