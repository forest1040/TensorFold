//! TF_DSV41_REAL: the shared expert of one real layer on the Neural Engine (FP16) against Metal (FP8 and BF16).
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const Rig = @import("ane_bench_rig.zig").Rig;
const tools = @import("ane_bench_tools.zig");
const compile = @import("ane_bench_compile.zig");
const ffn = @import("ane_bench_ffn.zig");
const overlap = @import("ane_bench_overlap.zig");

const ane = mtl.ane;
const pl = pkg.prompt_layer;
const ps = pkg.prompt_scratch;
const env = tools.env;
const envInt = tools.envInt;
const nowNs = tools.nowNs;
const AneKernels = tools.AneKernels;
const buildClampedMlpProgram = tools.buildClampedMlpProgram;
const DequantStats = tools.DequantStats;
const dequantFp8 = tools.dequantFp8;
const bfRow = tools.bfRow;
const fillPastLayer = tools.fillPastLayer;

test {
    _ = @import("ane_bench_point.zig");
}

test "Stage C: DeepSeek-V4.1 Metal vs ANE microbenchmark, accuracy & 1-layer overlap" {
    const dir = env("TF_DSV41_REAL") orelse return error.SkipZigTest;
    if (envInt("TF_DSV41_ANE_BINARY_POINT", 0) != 0) return error.SkipZigTest;
    if (!ane.available()) {
        std.debug.print("ANE runtime unavailable on this host!\n", .{});
        return error.NoNeuralEngine;
    }

    const a = std.heap.page_allocator;
    const io = std.testing.io;
    const layer_idx: u32 = envInt("TF_DSV41_REAL_LAYER", 2);
    const burn_iters: u32 = envInt("TF_DSV41_ANE_BURN_ITERS", 0);

    std.debug.print("\n=== Stage C: DeepSeek-V4.1 Metal vs ANE Real-Checkpoint Microbenchmark (layer {d}) ===\n", .{layer_idx});
    const c = try host.config.Config.read(a, io, dir);
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const pipes = try pkg.pipelines.Pipelines.load(a, device, &c);
    const ane_k = try AneKernels.init(device);
    defer ane_k.deinit();

    var pack = try host.pack.Pack.open(a, io, dir);
    defer pack.deinit();
    var w = try pkg.weights.loadFrom(a, io, device, &pack, &c, layer_idx, null);
    defer w.deinit();

    const H: usize = c.hidden; // 5120
    const W: usize = c.expert_width; // 2304
    std.debug.print("Config: hidden={d}, expert_width={d}, experts={d}, topk={d}, swiglu_limit={d:.1}, mtp_layers={d}\n", .{
        H, W, c.experts, c.topk, c.swiglu_limit, c.mtp_layers,
    });

    // If burn_iters > 0, run dedicated ANE hardware burn mode for external soc_energy proof!
    if (burn_iters > 0) {
        var dq_stats: DequantStats = .{};
        const blob = try ane.Blob.init(a, &.{ 2 * W * H, H * W, 1, 1 });
        defer blob.deinit(a);
        const w_gu = blob.values(0, 2 * W * H);
        const w_dn = blob.values(1, H * W);
        blob.values(2, 1)[0] = 10.0;
        blob.values(3, 1)[0] = -10.0;
        dequantFp8(w.shared[0], w_gu[0 .. W * H], null, &dq_stats);
        dequantFp8(w.shared[2], w_gu[W * H ..], null, &dq_stats);
        dequantFp8(w.shared[1], w_dn, null, &dq_stats);
        var chosen: []const u8 = "";
        const prog = try buildClampedMlpProgram(a, H, W, 128, blob, "std", &chosen, null);
        defer prog.deinit();
        const sx = try ane.Surface.init(device, H * 128 * 2);
        defer sx.deinit();
        const sy = try ane.Surface.init(device, H * 128 * 2);
        defer sy.deinit();
        for (sx.buffer.slice(f16, H * 128), 0..) |*v, idx| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 31)) - 15)) * 0.05);
        const req = try prog.request(sx, sy);
        defer req.deinit();
        try req.run();
        const t0 = nowNs();
        for (0..burn_iters) |_| try req.run();
        const dt_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        std.debug.print("ANE_BURN_DONE iters={d} elapsed_s={d:.4} avg_us={d:.1}\n", .{ burn_iters, dt_s, dt_s * 1e6 / @as(f64, @floatFromInt(burn_iters)) });
        return;
    }

    // the weights in FP16, and how exact that is
    var dq_stats: DequantStats = .{};
    const mlp_blob = try ane.Blob.init(a, &.{ 2 * W * H, H * W, 1, 1 });
    defer mlp_blob.deinit(a);
    mlp_blob.values(2, 1)[0] = 10.0;
    mlp_blob.values(3, 1)[0] = -10.0;
    const w1_bf16_buf = try device.buffer(W * H * 2, mtl.ResourceOptions.shared);
    defer w1_bf16_buf.deinit();
    const w3_bf16_buf = try device.buffer(W * H * 2, mtl.ResourceOptions.shared);
    defer w3_bf16_buf.deinit();
    const w2_bf16_buf = try device.buffer(H * W * 2, mtl.ResourceOptions.shared);
    defer w2_bf16_buf.deinit();

    const w_gu_f16 = mlp_blob.values(0, 2 * W * H);
    const w_dn_f16 = mlp_blob.values(1, H * W);
    dequantFp8(w.shared[0], w_gu_f16[0 .. W * H], w1_bf16_buf.slice(u16, W * H), &dq_stats);
    dequantFp8(w.shared[2], w_gu_f16[W * H ..], w3_bf16_buf.slice(u16, W * H), &dq_stats);
    dequantFp8(w.shared[1], w_dn_f16, w2_bf16_buf.slice(u16, H * W), &dq_stats);

    std.debug.print("\n[1] Weight Dequantization Precision (Layer {d} Shared Expert: 3 x {d}x{d} = {d} params):\n", .{
        layer_idx, W, H, dq_stats.total,
    });
    std.debug.print("  FP8(E4M3*E8M0) -> FP16: inexact={d}/{d}, max_abs_err={e:.3}\n", .{
        dq_stats.inexact_fp16, dq_stats.total, dq_stats.max_fp16_err,
    });
    std.debug.print("  FP8(E4M3*E8M0) -> BF16: max_abs_err={e:.3} (BF16 has 7 mantissa bits vs E4M3's 3)\n", .{
        dq_stats.max_bf16_err,
    });

    // the layer's own activations, up to 2048 rows
    const max_rows: u32 = 2048;
    const p0: u32 = 1024;
    const limit: u32 = p0 + max_rows + 128;
    var tables = try pkg.rope.Tables.init(device, &c, pkg.rope.tablePositions(limit, &c));
    defer tables.deinit();
    var slot = try pkg.kv.Slot.init(a, device, &c, limit);
    defer slot.deinit();
    var p_scratch = try ps.Scratch.init(device, &c, max_rows, 64, limit);
    defer p_scratch.deinit();
    var d_scratch = try pkg.scratch.Scratch.init(device, &c, limit);
    defer d_scratch.deinit();
    const fp8_scratch = try device.buffer(4 << 20, mtl.ResourceOptions.shared);
    defer fp8_scratch.deinit();

    var io_bufs: [4]mtl.Buffer = undefined;
    const io_sizes = [4]usize{ max_rows * 8 * H, max_rows * 8 * H, max_rows * 16, max_rows * 16 };
    for (&io_bufs, io_sizes) |*b, sz| b.* = try device.buffer(sz, mtl.ResourceOptions.shared);
    defer for (io_bufs) |b| b.deinit();

    fillPastLayer(&c, &slot, layer_idx, p0, 42);
    {
        var prng = std.Random.DefaultPrng.init(99);
        const rng = prng.random();
        bfRow(io_bufs[0].slice(u16, max_rows * 4 * H), rng, 2.0);
        for (io_bufs[2].slice(f32, max_rows * 4)) |*v| v.* = 0.2 + 0.8 * rng.float(f32);
    }
    try p_scratch.writeRows(&c, p0, max_rows, max_rows, 0);

    // Run real Layer 2 up to `.ffn_in` so `p_scratch.hn2` holds genuine post-attention RMSNorm activations!
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial); // `pl.encode` has no barriers of its own
        const px: pl.Px = .{ .c = &c, .p = &pipes, .s = &p_scratch, .slot = &slot, .tables = &tables, .a = p0, .b = p0 + max_rows, .stop = .ffn_in };
        const pio: pl.Io = .{ .x = .{ .buf = io_bufs[0] }, .pre = .{ .buf = io_bufs[2] }, .x_out = .{ .buf = io_bufs[1] }, .pre_out = .{ .buf = io_bufs[3] } };
        pl.encode(&px, e, &w, pio, .{ .k = p0, .o = p0, .compress = true }) catch |err| if (err != error.Stopped) return err;
        try pkg.pipelines.fused.actq(&pipes.fused, e, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .k = c.hidden, .nb = max_rows, .na = @as(u32, 1), .sa = @as(u32, 0), .sb = c.hidden, .ta = @as(u32, 0), .tb = c.hidden });
        e.end();
        cb.commit();
        cb.wait();
    }
    // Copy first 16 rows of hn2 & hq2 into decode scratch as well for exact 1..16-row decode comparisons
    @memcpy((d_scratch.hn2.buf.contents() + d_scratch.hn2.off)[0 .. 16 * H * 2], (p_scratch.hn2.buf.contents() + p_scratch.hn2.off)[0 .. 16 * H * 2]);
    @memcpy((d_scratch.hq2.buf.contents() + d_scratch.hq2.off)[0 .. 16 * H * 2], (p_scratch.hq2.buf.contents() + p_scratch.hq2.off)[0 .. 16 * H * 2]);

    var rig: Rig = .{
        .a = a,
        .io = io,
        .layer_idx = layer_idx,
        .c = c,
        .device = device,
        .queue = queue,
        .pipes = pipes,
        .ane_k = ane_k,
        .pack = &pack,
        .w = w,
        .H = H,
        .W = W,
        .mlp_blob = mlp_blob,
        .w_gu_f16 = w_gu_f16,
        .w1_bf16_buf = w1_bf16_buf,
        .w2_bf16_buf = w2_bf16_buf,
        .w3_bf16_buf = w3_bf16_buf,
        .max_rows = max_rows,
        .p0 = p0,
        .tables = tables,
        .slot = slot,
        .p_scratch = p_scratch,
        .d_scratch = d_scratch,
        .fp8_scratch = fp8_scratch,
        .io_bufs = io_bufs,
        .min_valid_s = 128,
        .in128 = &.{},
        .out128 = &.{},
        .req128 = &.{},
        .in16 = &.{},
        .out16 = &.{},
        .req16 = &.{},
        .fence = undefined,
    };
    try compile.programs(&rig);
    rig.min_valid_s = try compile.planeWidth(&rig);
    try compile.projection(&rig);

    // 16 planes of 128 rows for up to 2048, and the narrowest one for a decode window
    var chosen_main: []const u8 = "";
    const prog_128 = try buildClampedMlpProgram(a, H, W, 128, mlp_blob, "std", &chosen_main, null);
    defer prog_128.deinit();

    const prog_16 = try buildClampedMlpProgram(a, H, W, rig.min_valid_s, mlp_blob, "std", &chosen_main, null);
    defer prog_16.deinit();

    var in128: [16]ane.Surface = undefined;
    var out128: [16]ane.Surface = undefined;
    var req128: [16]ane.Request = undefined;
    for (0..16) |i| {
        in128[i] = try ane.Surface.init(device, H * 128 * 2);
        out128[i] = try ane.Surface.init(device, H * 128 * 2);
        req128[i] = try prog_128.request(in128[i], out128[i]);
    }
    defer for (0..16) |i| {
        req128[i].deinit();
        out128[i].deinit();
        in128[i].deinit();
    };

    var in16: [1]ane.Surface = .{try ane.Surface.init(device, H * rig.min_valid_s * 2)};
    var out16: [1]ane.Surface = .{try ane.Surface.init(device, H * rig.min_valid_s * 2)};
    var req16: [1]ane.Request = .{try prog_16.request(in16[0], out16[0])};
    defer {
        req16[0].deinit();
        out16[0].deinit();
        in16[0].deinit();
    }

    const fence = mtl.objc.msg(?mtl.objc.Id, device.id, "newFence", .{}).?;
    defer mtl.objc.release(fence);
    rig.in128, rig.out128, rig.req128 = .{ &in128, &out128, &req128 };
    rig.in16, rig.out16, rig.req16 = .{ &in16, &out16, &req16 };
    rig.fence = fence;
    try ffn.breakdown(&rig);
    try ffn.fidelity(&rig);
    try overlap.moe(&rig);
}
