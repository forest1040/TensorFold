//! The whole shared expert: its time part by part, its error against float64, and the head's picks after it.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const Rig = @import("ane_bench_rig.zig").Rig;
const tools = @import("ane_bench_tools.zig");

const ane = mtl.ane;
const pl = pkg.prompt_layer;
const cl = pkg.pipelines;
const nowNs = tools.nowNs;
const statsUs = tools.statsUs;
const sharedExpertRefF64 = tools.sharedExpertRefF64;
const compareBf16ToF64 = tools.compareBf16ToF64;
const AneWorker = tools.AneWorker;
const fillPastLayer = tools.fillPastLayer;
const topKIndices = tools.topKIndices;

/// Pack, evaluate, unpack and signal times by rows, against Metal's FP8 and BF16.
pub fn breakdown(rig: *const Rig) !void {
    const a = rig.a;
    const c = rig.c;
    const device = rig.device;
    const queue = rig.queue;
    const pipes = rig.pipes;
    const ane_k = rig.ane_k;
    const w = rig.w;
    const H = rig.H;
    const W = rig.W;
    const w1_bf16_buf = rig.w1_bf16_buf;
    const w2_bf16_buf = rig.w2_bf16_buf;
    const w3_bf16_buf = rig.w3_bf16_buf;
    const max_rows = rig.max_rows;
    const p_scratch = rig.p_scratch;
    const fp8_scratch = rig.fp8_scratch;
    const min_valid_s = rig.min_valid_s;
    const in128 = rig.in128;
    const out128 = rig.out128;
    const req128 = rig.req128;
    const in16 = rig.in16;
    const out16 = rig.out16;
    const req16 = rig.req16;
    const fence = rig.fence;

    std.debug.print("\n[4] Full Clamped-SwiGLU Shared Expert FFN (5120 -> 2x2304 -> clamp(10)+SwiGLU -> 5120) Component Breakdown:\n", .{});
    const ane_out_buf = try device.buffer(max_rows * H * 2, mtl.ResourceOptions.shared);
    defer ane_out_buf.deinit();
    const ane_out_ref: pkg.ctx.Ref = .{ .buf = ane_out_buf, .off = 0 };

    for ([_]u32{ 1, 6, 16, 128, 512, 2048 }) |rows| {
        const use_16 = rows <= 16;
        const s_plane: u32 = if (use_16) min_valid_s else 128;
        const n_slices: u32 = (rows + s_plane - 1) / s_plane;
        const ins: []ane.Surface = if (use_16) in16[0..1] else in128[0..n_slices];
        const outs: []ane.Surface = if (use_16) out16[0..1] else out128[0..n_slices];
        const rqs: []ane.Request = if (use_16) req16[0..1] else req128[0..n_slices];

        const ev = try device.sharedEvent();
        defer ev.deinit();
        var worker: AneWorker = .{ .event = ev, .reqs = rqs };
        try worker.spawn();
        defer worker.shutdown();

        // Warmup all paths
        for (rqs) |rq| try rq.run();

        // (a) GPU Pack only
        var pack_t: [15]u64 = undefined;
        for (&pack_t) |*t| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            ane_k.encodePack(e, p_scratch.hq2, ins, rows, @intCast(H), s_plane);
            e.end();
            const t0 = nowNs();
            cb.commit();
            cb.wait();
            t.* = nowNs() - t0;
        }
        // (b) ANE eval only
        var eval_t: [15]u64 = undefined;
        for (&eval_t) |*t| {
            const t0 = nowNs();
            for (rqs) |rq| try rq.run();
            t.* = nowNs() - t0;
        }
        // (c) GPU Unpack only
        var unpack_t: [15]u64 = undefined;
        for (&unpack_t) |*t| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            ane_k.encodeUnpack(e, outs, ane_out_ref, rows, @intCast(H), s_plane);
            e.end();
            const t0 = nowNs();
            cb.commit();
            cb.wait();
            t.* = nowNs() - t0;
        }
        // (d) Full End-to-End GPU -> SharedEvent -> ANE Worker -> SharedEvent -> GPU Unpack
        var e2e_t: [15]u64 = undefined;
        for (&e2e_t) |*t| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const sigs = worker.queueNext(n_slices);
            const cb1 = queue.commandBuffer();
            const e1 = cb1.compute(.serial);
            ane_k.encodePack(e1, p_scratch.hq2, ins, rows, @intCast(H), s_plane);
            e1.updateFence(fence);
            e1.end();
            cb1.signal(ev, sigs[0]);

            const cb2 = queue.commandBuffer();
            cb2.waitFor(ev, sigs[1]);
            const e2 = cb2.compute(.serial);
            e2.waitForFence(fence);
            ane_k.encodeUnpack(e2, outs, ane_out_ref, rows, @intCast(H), s_plane);
            e2.end();

            const t0 = nowNs();
            cb1.commit();
            cb2.commit();
            cb2.wait();
            t.* = nowNs() - t0;
        }
        // (e) Stock SiOQ Metal FP8 Shared Expert FFN (w1 + w3 + clamped SwiGLU + w2)
        var mfp8_t: [15]u64 = undefined;
        for (&mfp8_t) |*t| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            if (rows == 1) {
                try pkg.pipelines.fp8.encode(&pipes.fp8, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = fp8_scratch }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 });
                try pkg.pipelines.fp8.encode(&pipes.fp8, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[2].w.buf, .off = w.shared[2].w.off }, .{ .buf = w.shared[2].s.buf, .off = w.shared[2].s.off }, .{ .buf = fp8_scratch }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 });
                pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, rows * @as(u32, @intCast(W)), c.swiglu_limit);
                try pkg.pipelines.fp8.encode(&pipes.fp8, e, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, .{ .buf = w.shared[1].w.buf, .off = w.shared[1].w.off }, .{ .buf = w.shared[1].s.buf, .off = w.shared[1].s.off }, .{ .buf = fp8_scratch }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .k = @intCast(W), .n = @intCast(H), .rows = rows, .out = .bf16 });
            } else if (rows <= 16) {
                try pkg.pipelines.fp8_tile.encode(&pipes.tile, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 }, .{});
                try pkg.pipelines.fp8_tile.encode(&pipes.tile, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[2].w.buf, .off = w.shared[2].w.off }, .{ .buf = w.shared[2].s.buf, .off = w.shared[2].s.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 }, .{});
                pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, rows * @as(u32, @intCast(W)), c.swiglu_limit);
                try pkg.pipelines.fp8_tile.encode(&pipes.tile, e, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, .{ .buf = w.shared[1].w.buf, .off = w.shared[1].w.off }, .{ .buf = w.shared[1].s.buf, .off = w.shared[1].s.off }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .k = @intCast(W), .n = @intCast(H), .rows = rows, .out = .bf16 }, .{});
            } else {
                try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 });
                try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[2].w.buf, .off = w.shared[2].w.off }, .{ .buf = w.shared[2].s.buf, .off = w.shared[2].s.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = rows, .out = .bf16 });
                pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, rows * @as(u32, @intCast(W)), c.swiglu_limit);
                try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, .{ .buf = w.shared[1].w.buf, .off = w.shared[1].w.off }, .{ .buf = w.shared[1].s.buf, .off = w.shared[1].s.off }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .k = @intCast(W), .n = @intCast(H), .rows = rows, .out = .bf16 });
            }
            e.end();
            const t0 = nowNs();
            cb.commit();
            cb.wait();
            t.* = nowNs() - t0;
        }
        // (f) Restored BF16 Metal Shared Expert FFN (same dequantized weights)
        var mbf16_t: [15]u64 = undefined;
        for (&mbf16_t) |*t| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            if (rows <= 16) {
                try pkg.glue.mv(&pipes.glue, e, p_scratch.hn2, .{ .buf = w1_bf16_buf, .off = 0 }, p_scratch.sg, rows, @intCast(H), @intCast(W), false);
                try pkg.glue.mv(&pipes.glue, e, p_scratch.hn2, .{ .buf = w3_bf16_buf, .off = 0 }, p_scratch.su, rows, @intCast(H), @intCast(W), false);
                pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, rows * @as(u32, @intCast(W)), c.swiglu_limit);
                try pkg.glue.mv(&pipes.glue, e, p_scratch.sact, .{ .buf = w2_bf16_buf, .off = 0 }, p_scratch.sout, rows, @intCast(W), @intCast(H), false);
            } else {
                try pkg.mv_mma.encode(&pipes.mv_mma, e, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = w1_bf16_buf, .off = 0 }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .rows = rows, .k = @intCast(H), .n = @intCast(W), .out = .bf16 });
                try pkg.mv_mma.encode(&pipes.mv_mma, e, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = w3_bf16_buf, .off = 0 }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .rows = rows, .k = @intCast(H), .n = @intCast(W), .out = .bf16 });
                pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, rows * @as(u32, @intCast(W)), c.swiglu_limit);
                try pkg.mv_mma.encode(&pipes.mv_mma, e, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = w2_bf16_buf, .off = 0 }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .rows = rows, .k = @intCast(W), .n = @intCast(H), .out = .bf16 });
            }
            e.end();
            const t0 = nowNs();
            cb.commit();
            cb.wait();
            t.* = nowNs() - t0;
        }

        const st_pack = try statsUs(&pack_t, a);
        const st_eval = try statsUs(&eval_t, a);
        const st_unp = try statsUs(&unpack_t, a);
        const st_e2e = try statsUs(&e2e_t, a);
        const st_fp8 = try statsUs(&mfp8_t, a);
        const st_bf16 = try statsUs(&mbf16_t, a);
        const sync_ovh = st_e2e[1] - (st_pack[1] + st_eval[1] + st_unp[1]);

        std.debug.print(
            "  rows={d:>4} (s={d:>3}x{d:>2}): Metal_FP8={d:>7.1} us | Metal_BF16={d:>7.1} us | ANE_E2E={d:>7.1} us [pack={d:.1} + eval={d:.1} + unpack={d:.1} + sync={d:.1}]\n",
            .{ rows, s_plane, n_slices, st_fp8[1], st_bf16[1], st_e2e[1], st_pack[1], st_eval[1], st_unp[1], sync_ovh },
        );
    }
}

/// 128 rows against float64, and through the rest of the layer to the real head.
pub fn fidelity(rig: *const Rig) !void {
    const a = rig.a;
    const io = rig.io;
    const layer_idx = rig.layer_idx;
    const c = rig.c;
    const device = rig.device;
    const queue = rig.queue;
    const pipes = rig.pipes;
    const ane_k = rig.ane_k;
    const pack = rig.pack;
    const w = rig.w;
    const H = rig.H;
    const W = rig.W;
    const p0 = rig.p0;
    const tables = rig.tables;
    const slot = rig.slot;
    const p_scratch = rig.p_scratch;
    const io_bufs = rig.io_bufs;
    const in128 = rig.in128;
    const out128 = rig.out128;
    const req128 = rig.req128;

    std.debug.print("\n[5] Numerical Fidelity vs Float64 Reference & Downstream Real `lm_head` Agreement (128 rows):\n", .{});
    {
        const check_rows: usize = 128;
        const hn2_bf = @as([*]const u16, @ptrCast(@alignCast(p_scratch.hn2.buf.contents() + p_scratch.hn2.off)))[0 .. check_rows * H];
        const want_exact_f64 = try a.alloc(f64, check_rows * H);
        defer a.free(want_exact_f64);
        const want_actq_f64 = try a.alloc(f64, check_rows * H);
        defer a.free(want_actq_f64);

        try sharedExpertRefF64(a, &w, hn2_bf, check_rows, H, W, c.swiglu_limit, false, want_exact_f64);
        try sharedExpertRefF64(a, &w, hn2_bf, check_rows, H, W, c.swiglu_limit, true, want_actq_f64);

        // Run Metal SiOQ FP8 Shared Expert for 128 rows -> p_scratch.sout
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = check_rows, .out = .bf16 });
            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[2].w.buf, .off = w.shared[2].w.off }, .{ .buf = w.shared[2].s.buf, .off = w.shared[2].s.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = check_rows, .out = .bf16 });
            pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, @intCast(check_rows * W), c.swiglu_limit);
            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, .{ .buf = w.shared[1].w.buf, .off = w.shared[1].w.off }, .{ .buf = w.shared[1].s.buf, .off = w.shared[1].s.off }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .k = @intCast(W), .n = @intCast(H), .rows = check_rows, .out = .bf16 });
            e.end();
            cb.commit();
            cb.wait();
        }
        const metal_sout = @as([*]const u16, @ptrCast(@alignCast(p_scratch.sout.buf.contents() + p_scratch.sout.off)))[0 .. check_rows * H];
        const m_vs_exact = compareBf16ToF64(metal_sout, want_exact_f64);
        const m_vs_actq = compareBf16ToF64(metal_sout, want_actq_f64);

        // Run ANE from unquantized `hn2` AND from `hq2`
        const ane_hn2_buf = try device.buffer(check_rows * H * 2, mtl.ResourceOptions.shared);
        defer ane_hn2_buf.deinit();
        const ane_hq2_buf = try device.buffer(check_rows * H * 2, mtl.ResourceOptions.shared);
        defer ane_hq2_buf.deinit();

        for ([_]struct { in_ref: pkg.ctx.Ref, out_b: mtl.Buffer }{
            .{ .in_ref = p_scratch.hn2, .out_b = ane_hn2_buf },
            .{ .in_ref = p_scratch.hq2, .out_b = ane_hq2_buf },
        }) |pair| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb1 = queue.commandBuffer();
            const e1 = cb1.compute(.serial);
            ane_k.encodePack(e1, pair.in_ref, in128[0..1], check_rows, @intCast(H), 128);
            e1.end();
            cb1.commit();
            cb1.wait();
            try req128[0].run();
            const cb2 = queue.commandBuffer();
            const e2 = cb2.compute(.serial);
            ane_k.encodeUnpack(e2, out128[0..1], .{ .buf = pair.out_b, .off = 0 }, check_rows, @intCast(H), 128);
            e2.end();
            cb2.commit();
            cb2.wait();
        }

        const ane_hn2_sout = ane_hn2_buf.slice(u16, check_rows * H);
        const ane_hq2_sout = ane_hq2_buf.slice(u16, check_rows * H);
        const a_hn2_vs_exact = compareBf16ToF64(ane_hn2_sout, want_exact_f64);
        const a_hn2_vs_actq = compareBf16ToF64(ane_hn2_sout, want_actq_f64); // served input against the model's own rule
        const a_hq2_vs_actq = compareBf16ToF64(ane_hq2_sout, want_actq_f64);
        const a_hq2_vs_exact = compareBf16ToF64(ane_hq2_sout, want_exact_f64);

        std.debug.print("  Metal SiOQ FP8   vs F64(unquantized x): max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ m_vs_exact.max_abs, m_vs_exact.rel_l2 });
        std.debug.print("  Metal SiOQ FP8   vs F64(act_quant x)  : max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ m_vs_actq.max_abs, m_vs_actq.rel_l2 });
        std.debug.print("  ANE FP16 (hn2)   vs F64(unquantized x): max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ a_hn2_vs_exact.max_abs, a_hn2_vs_exact.rel_l2 });
        std.debug.print("  ANE FP16 (hn2)   vs F64(act_quant x)  : max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ a_hn2_vs_actq.max_abs, a_hn2_vs_actq.rel_l2 });
        std.debug.print("  ANE FP16 (hq2)   vs F64(act_quant x)  : max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ a_hq2_vs_actq.max_abs, a_hq2_vs_actq.rel_l2 });
        std.debug.print("  ANE FP16 (hq2)   vs F64(unquantized x): max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ a_hq2_vs_exact.max_abs, a_hq2_vs_exact.rel_l2 });

        // both answers through the rest of the layer, the final norm and the real head
        var top = try pkg.weights.loadTop(a, io, device, pack, &c);
        defer top.deinit();

        // Run Layer 2 up to `.experts` so `p_scratch.yr`, `p_scratch.x1`, `p_scratch.mix_f` are populated for 128 rows
        {
            fillPastLayer(&c, &slot, layer_idx, p0, 42);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial); // `pl.encode` has no barriers of its own
            const px: pl.Px = .{ .c = &c, .p = &pipes, .s = &p_scratch, .slot = &slot, .tables = &tables, .a = p0, .b = p0 + @as(u32, @intCast(check_rows)), .stop = .experts };
            const pio: pl.Io = .{ .x = .{ .buf = io_bufs[0] }, .pre = .{ .buf = io_bufs[2] }, .x_out = .{ .buf = io_bufs[1] }, .pre_out = .{ .buf = io_bufs[3] } };
            pl.encode(&px, e, &w, pio, .{ .k = p0, .o = p0, .compress = true }) catch |err| if (err != error.Stopped) return err;
            e.end();
            cb.commit();
            cb.wait();
        }

        const V: usize = c.vocab; // 129280
        const logits_metal = try device.buffer(check_rows * V * 4, mtl.ResourceOptions.shared);
        defer logits_metal.deinit();
        const logits_ane = try device.buffer(check_rows * V * 4, mtl.ResourceOptions.shared);
        defer logits_ane.deinit();
        const h_collapse = try device.buffer(check_rows * H * 2, mtl.ResourceOptions.shared);
        defer h_collapse.deinit();
        const h_normed = try device.buffer(check_rows * H * 2, mtl.ResourceOptions.shared);
        defer h_normed.deinit();
        const h_dummy_q = try device.buffer(check_rows * H * 2, mtl.ResourceOptions.shared);
        defer h_dummy_q.deinit();
        const unit_pre = try device.buffer(check_rows * 4 * 4, mtl.ResourceOptions.shared);
        defer unit_pre.deinit();
        for (unit_pre.slice(f32, check_rows * 4)) |*v| v.* = 0.25;

        for ([_]struct { sout: pkg.ctx.Ref, lbuf: mtl.Buffer }{
            .{ .sout = p_scratch.sout, .lbuf = logits_metal },
            .{ .sout = .{ .buf = ane_hn2_buf, .off = 0 }, .lbuf = logits_ane },
        }) |item| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            cl.glue_k.moeJoin(&pipes.glue_k, e, .{ .buf = p_scratch.yr.buf, .off = p_scratch.yr.off }, .{ .buf = item.sout.buf, .off = item.sout.off }, .{ .buf = p_scratch.mout.buf, .off = p_scratch.mout.off }, @intCast(check_rows * H));
            cl.hc.post(&pipes.hc, e, .{ .buf = p_scratch.mout.buf, .off = p_scratch.mout.off }, .{ .buf = p_scratch.x1.buf, .off = p_scratch.x1.off }, .{ .buf = p_scratch.mix_f[1].buf, .off = p_scratch.mix_f[1].off }, .{ .buf = p_scratch.mix_f[2].buf, .off = p_scratch.mix_f[2].off }, .{ .buf = io_bufs[1], .off = 0 }, @intCast(check_rows), c.hidden);
            cl.hc.pre(&pipes.hc, e, .{ .buf = io_bufs[1], .off = 0 }, .{ .buf = unit_pre, .off = 0 }, .{ .buf = h_collapse, .off = 0 }, @intCast(check_rows), c.hidden);
            try cl.fused.normq(&pipes.fused, e, .{ .buf = h_collapse, .off = 0 }, .{ .buf = top.norm.buf, .off = top.norm.off }, .{ .buf = h_normed, .off = 0 }, .{ .buf = h_dummy_q, .off = 0 }, @intCast(check_rows), c.hidden, c.eps);
            try pkg.mv_mma.encode(&pipes.mv_mma, e, .{ .buf = h_normed, .off = 0 }, .{ .buf = top.head.buf, .off = top.head.off }, .{ .buf = item.lbuf, .off = 0 }, .{ .rows = check_rows, .k = @intCast(H), .n = @intCast(V), .out = .f32 });
            e.end();
            cb.commit();
            cb.wait();
        }

        const lm = logits_metal.slice(f32, check_rows * V);
        const la = logits_ane.slice(f32, check_rows * V);
        var max_l_err: f64 = 0;
        var sq_l_err: f64 = 0;
        var top1_eq: usize = 0;
        var top5_ov: usize = 0;
        var top10_ov: usize = 0;
        for (0..check_rows) |r| {
            const rm = lm[r * V ..][0..V];
            const ra = la[r * V ..][0..V];
            for (rm, ra) |vm, va| {
                const d: f64 = @abs(@as(f64, vm) - @as(f64, va));
                if (d > max_l_err) max_l_err = d;
                sq_l_err += d * d;
            }
            const km = topKIndices(rm, 10);
            const ka = topKIndices(ra, 10);
            if (km[0] == ka[0]) top1_eq += 1;
            for (km[0..5]) |id_m| {
                for (ka[0..5]) |id_a| if (id_m == id_a) {
                    top5_ov += 1;
                    break;
                };
            }
            for (km[0..10]) |id_m| {
                for (ka[0..10]) |id_a| if (id_m == id_a) {
                    top10_ov += 1;
                    break;
                };
            }
        }
        const rms_l_err = @sqrt(sq_l_err / @as(f64, @floatFromInt(check_rows * V)));
        std.debug.print(
            "  Downstream real lm_head (128x129280): logit_max_abs_err={d:.5}, logit_rms_err={d:.6}, Top-1={d}/{d} ({d:.1}%), Top-5_overlap={d:.1}%, Top-10_overlap={d:.1}%\n",
            .{
                max_l_err,
                rms_l_err,
                top1_eq,
                check_rows,
                @as(f64, @floatFromInt(top1_eq)) * 100.0 / @as(f64, @floatFromInt(check_rows)),
                @as(f64, @floatFromInt(top5_ov)) * 100.0 / @as(f64, @floatFromInt(check_rows * 5)),
                @as(f64, @floatFromInt(top10_ov)) * 100.0 / @as(f64, @floatFromInt(check_rows * 10)),
            },
        );
    }
}
