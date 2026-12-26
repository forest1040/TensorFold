//! One layer's MoE with the shared expert on the Neural Engine and the routed ones on the GPU, against Metal alone.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const Rig = @import("ane_bench_rig.zig").Rig;
const tools = @import("ane_bench_tools.zig");

const ane = mtl.ane;
const cl = pkg.pipelines;
const nowNs = tools.nowNs;
const statsUs = tools.statsUs;
const AneWorker = tools.AneWorker;

/// Medians by rows: a decode window's MoE up to 16 rows, a prompt chunk's above.
pub fn moe(rig: *const Rig) !void {
    const a = rig.a;
    const c = rig.c;
    const device = rig.device;
    const queue = rig.queue;
    const pipes = rig.pipes;
    const ane_k = rig.ane_k;
    const w = rig.w;
    const H = rig.H;
    const p0 = rig.p0;
    const tables = rig.tables;
    const slot = rig.slot;
    const p_scratch = rig.p_scratch;
    const d_scratch = rig.d_scratch;
    const io_bufs = rig.io_bufs;
    const min_valid_s = rig.min_valid_s;
    const in128 = rig.in128;
    const out128 = rig.out128;
    const req128 = rig.req128;
    const in16 = rig.in16;
    const out16 = rig.out16;
    const req16 = rig.req16;
    const fence = rig.fence;

    std.debug.print("\n[6] 1-Layer Parallel Overlap (Stage D Preview, §4.3): GPU Routed Experts || ANE Shared Expert:\n", .{});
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

        if (rows <= 16) {
            // a decode window: the stock concurrent `moe.encode` against the shared expert on the Neural Engine
            var seg: [1]pkg.ctx.Seg = .{.{ .slot = &slot, .p0 = p0, .r0 = 0, .n = rows }};
            const dctx: pkg.ctx.Ctx = .{
                .c = &c,
                .p = &pipes,
                .s = &d_scratch,
                .slot = &slot,
                .tables = &tables,
                .segs = &seg,
                .p0 = p0,
                .rows = rows,
            };
            try d_scratch.writeRows(&c, p0, rows);
            const j: pkg.moe.Join = .{
                .res = .{ .buf = io_bufs[0] },
                .post = d_scratch.mix_f[1],
                .comb = d_scratch.mix_f[2],
                .out = .{ .buf = io_bufs[1] },
            };

            // Warmup
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                try pkg.moe.encode(&dctx, e, &w, j);
                e.end();
                cb.commit();
                cb.wait();
            }

            var stock_t: [15]u64 = undefined;
            for (&stock_t) |*t| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                try pkg.moe.encode(&dctx, e, &w, j);
                e.end();
                const t0 = nowNs();
                cb.commit();
                cb.wait();
                t.* = nowNs() - t0;
            }

            // pack, signal, route and run the routed experts, wait for the Neural Engine, unpack, join
            var hyb_t: [15]u64 = undefined;
            const call: pkg.pipelines.experts.Call = .{ .rows = rows, .k = c.hidden, .n = c.expert_width, .experts = c.experts, .topk = c.topk };
            const route_r: pkg.pipelines.experts.Route = .{
                .ids = .{ .buf = d_scratch.picks.buf, .off = d_scratch.picks.off },
                .weights = .{ .buf = d_scratch.wts.buf, .off = d_scratch.wts.off },
                .slots = .{ .buf = d_scratch.plan[0].buf, .off = d_scratch.plan[0].off },
                .nslots = .{ .buf = d_scratch.plan[1].buf, .off = d_scratch.plan[1].off },
                .pairs = .{ .buf = d_scratch.plan[2].buf, .off = d_scratch.plan[2].off },
                .where = .{ .buf = d_scratch.plan[3].buf, .off = d_scratch.plan[3].off },
            };
            const rt: pkg.glue.Route = .{ .logits = d_scratch.logits, .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = d_scratch.image, .picks = d_scratch.picks, .weights = d_scratch.wts };
            const table: pkg.pipelines.experts.Ref = .{ .buf = w.table };
            const sh_shape: pkg.moe.Shape = .{ .experts = c.experts, .topk = c.topk, .route = pipes.route, .plan = pipes.gate_plan, .plan_256 = pipes.gate_plan_256 };

            for (&hyb_t) |*t| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const sigs = worker.queueNext(1);
                const cb1 = queue.commandBuffer();
                const e1 = cb1.compute(.serial);
                ane_k.encodePack(e1, d_scratch.hn2, ins, rows, @intCast(H), s_plane);
                e1.updateFence(fence);
                e1.end();
                cb1.signal(ev, sigs[0]);

                const cb2 = queue.commandBuffer();
                const e2 = cb2.compute(.concurrent);
                e2.waitForFence(fence);
                pkg.glue.gatePlan256RouteOnly(pipes.gate_plan_256.?, e2, rt, d_scratch.plan, d_scratch.hn2, w.gate_w, d_scratch.sync, rows, c.hidden, c.experts, c.topk, c.routed_scale);
                pkg.pipelines.experts.quant(&pipes.experts, e2, .{ .buf = d_scratch.hn2.buf, .off = d_scratch.hn2.off }, .{ .buf = d_scratch.xq.buf, .off = d_scratch.xq.off }, .{ .buf = d_scratch.xqs.buf, .off = d_scratch.xqs.off }, call);
                e2.barrier();
                pkg.pipelines.experts.use(e2, w.backing());
                pkg.pipelines.experts.upUnsortedP16(&pipes.experts, e2, .{ .buf = d_scratch.xq.buf, .off = d_scratch.xq.off }, .{ .buf = d_scratch.xqs.buf, .off = d_scratch.xqs.off }, table, route_r, .{ .buf = d_scratch.act.buf, .off = d_scratch.act.off }, call);
                e2.barrier();
                pkg.pipelines.experts.downUnsortedP16(&pipes.experts, e2, .{ .buf = d_scratch.act.buf, .off = d_scratch.act.off }, table, route_r, .{ .buf = d_scratch.eout.buf, .off = d_scratch.eout.off }, call);
                e2.updateFence(fence);
                e2.end();

                cb2.waitFor(ev, sigs[1]);
                const e3 = cb2.compute(.serial);
                e3.waitForFence(fence);
                ane_k.encodeUnpack(e3, outs, d_scratch.sout, rows, @intCast(H), s_plane);
                pkg.moe.join(&dctx, e3, sh_shape, j, call);
                e3.end();

                const t0 = nowNs();
                cb1.commit();
                cb2.commit();
                cb2.wait();
                t.* = nowNs() - t0;
            }

            const st_stock = try statsUs(&stock_t, a);
            const st_hyb = try statsUs(&hyb_t, a);
            std.debug.print("  Decode MoE rows={d:>4}: Stock_Metal_Concurrent={d:>7.1} us | Hybrid_GPU_Routed+ANE_Shared={d:>7.1} us (delta={d:.1} us)\n", .{
                rows, st_stock[1], st_hyb[1], st_hyb[1] - st_stock[1],
            });
        } else {
            // a prompt chunk: the MoE alone (route, routed experts, shared expert, join), three ways
            const route_r: pkg.pipelines.experts.Route = .{
                .ids = .{ .buf = p_scratch.picks.buf, .off = p_scratch.picks.off },
                .weights = .{ .buf = p_scratch.wts.buf, .off = p_scratch.wts.off },
                .slots = .{ .buf = p_scratch.plan[0].buf, .off = p_scratch.plan[0].off },
                .nslots = .{ .buf = p_scratch.plan[1].buf, .off = p_scratch.plan[1].off },
                .pairs = .{ .buf = p_scratch.plan[2].buf, .off = p_scratch.plan[2].off },
                .where = .{ .buf = p_scratch.plan[3].buf, .off = p_scratch.plan[3].off },
            };
            const dcall: pkg.pipelines.experts.Call = .{ .rows = rows, .k = c.hidden, .n = c.expert_width, .experts = c.experts };
            const xcall: pkg.pipelines.xmma.Call = .{ .rows = rows, .k = c.hidden, .n = c.expert_width, .experts = c.experts };
            const table: pkg.pipelines.experts.Ref = .{ .buf = w.table };
            const rt: pkg.glue.Route = .{ .logits = p_scratch.logits, .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = p_scratch.image, .picks = p_scratch.picks, .weights = p_scratch.wts };

            // Helper closure-like loop over 3 modes: 0=Metal_Serial, 1=Metal_Concurrent, 2=Hybrid_GPU+ANE
            var medians_ms: [3]f64 = undefined;
            for (0..3) |mode| {
                var samples: [9]u64 = undefined;
                for (0..10) |iter| {
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    if (mode < 2) {
                        const cb = queue.commandBuffer();
                        const e = cb.compute(if (mode == 1) .concurrent else .serial);
                        pkg.pipelines.experts.use(e, w.backing());
                        try pkg.mv_mma.encode(&pipes.mv_mma, e, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = w.gate_w.buf, .off = w.gate_w.off }, .{ .buf = p_scratch.logits.buf, .off = p_scratch.logits.off }, .{ .rows = rows, .k = c.hidden, .n = c.experts, .out = .f32 });
                        if (mode == 1) e.barrier();
                        pkg.glue.route(pipes.route, e, rt, rows, c.topk, c.routed_scale);
                        try pkg.pipelines.fused.actq(&pipes.fused, e, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .k = c.hidden, .nb = rows, .na = @as(u32, 1), .sa = @as(u32, 0), .sb = c.hidden, .ta = @as(u32, 0), .tb = c.hidden });
                        if (mode == 1) e.barrier();

                        // Wave 1
                        pkg.pipelines.experts.plan(&pipes.experts, e, route_r, dcall);
                        pkg.pipelines.xmma.quant(&pipes.xmma, e, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = p_scratch.xcodes.buf, .off = p_scratch.xcodes.off }, .{ .buf = p_scratch.xscales.buf, .off = p_scratch.xscales.off }, xcall);
                        if (mode == 1) {
                            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = c.hidden, .n = c.expert_width, .rows = rows, .out = .bf16 });
                            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[2].w.buf, .off = w.shared[2].w.off }, .{ .buf = w.shared[2].s.buf, .off = w.shared[2].s.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .k = c.hidden, .n = c.expert_width, .rows = rows, .out = .bf16 });
                            e.barrier();
                        }
                        // Wave 2
                        pkg.pipelines.xmma.tiles(&pipes.xmma, e, route_r, .{ .buf = p_scratch.xtiles.buf, .off = p_scratch.xtiles.off });
                        if (mode == 1) {
                            pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, rows * c.expert_width, c.swiglu_limit);
                            e.barrier();
                        }
                        // Wave 3 (up + shared w2)
                        pkg.pipelines.xmma.up(&pipes.xmma, e, .{ .buf = p_scratch.xcodes.buf, .off = p_scratch.xcodes.off }, .{ .buf = p_scratch.xscales.buf, .off = p_scratch.xscales.off }, table, route_r, .{ .buf = p_scratch.xtiles.buf, .off = p_scratch.xtiles.off }, .{ .buf = p_scratch.act.buf, .off = p_scratch.act.off }, xcall);
                        if (mode == 1) {
                            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, .{ .buf = w.shared[1].w.buf, .off = w.shared[1].w.off }, .{ .buf = w.shared[1].s.buf, .off = w.shared[1].s.off }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .k = c.expert_width, .n = c.hidden, .rows = rows, .out = .bf16 });
                            e.barrier();
                        }
                        // Wave 4 (down + combine)
                        pkg.pipelines.xmma.down(&pipes.xmma, e, .{ .buf = p_scratch.act.buf, .off = p_scratch.act.off }, .{ .buf = p_scratch.xdq.buf, .off = p_scratch.xdq.off }, table, .{ .buf = p_scratch.xtiles.buf, .off = p_scratch.xtiles.off }, .{ .buf = p_scratch.eout.buf, .off = p_scratch.eout.off }, xcall);
                        if (mode == 1) e.barrier();
                        pkg.pipelines.experts.combine(&pipes.experts, e, .{ .buf = p_scratch.eout.buf, .off = p_scratch.eout.off }, route_r, .{ .buf = p_scratch.ones.buf, .off = p_scratch.ones.off }, .{ .buf = p_scratch.yr.buf, .off = p_scratch.yr.off }, true, dcall);

                        if (mode == 0) {
                            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = c.hidden, .n = c.expert_width, .rows = rows, .out = .bf16 });
                            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[2].w.buf, .off = w.shared[2].w.off }, .{ .buf = w.shared[2].s.buf, .off = w.shared[2].s.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .k = c.hidden, .n = c.expert_width, .rows = rows, .out = .bf16 });
                            pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, rows * c.expert_width, c.swiglu_limit);
                            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, .{ .buf = w.shared[1].w.buf, .off = w.shared[1].w.off }, .{ .buf = w.shared[1].s.buf, .off = w.shared[1].s.off }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .k = c.expert_width, .n = c.hidden, .rows = rows, .out = .bf16 });
                        } else {
                            e.barrier();
                        }
                        cl.glue_k.moeJoin(&pipes.glue_k, e, .{ .buf = p_scratch.yr.buf, .off = p_scratch.yr.off }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .buf = p_scratch.mout.buf, .off = p_scratch.mout.off }, rows * c.hidden);
                        e.end();
                        const t0 = nowNs();
                        cb.commit();
                        cb.wait();
                        if (iter > 0) samples[iter - 1] = nowNs() - t0;
                    } else {
                        // Mode 2: Hybrid GPU Routed Experts || ANE Shared Expert
                        const sigs = worker.queueNext(n_slices);
                        const cb1 = queue.commandBuffer();
                        const e1 = cb1.compute(.serial);
                        ane_k.encodePack(e1, p_scratch.hn2, ins, rows, @intCast(H), 128);
                        e1.updateFence(fence);
                        e1.end();
                        cb1.signal(ev, sigs[0]);

                        const cb2 = queue.commandBuffer();
                        const e2 = cb2.compute(.serial);
                        e2.waitForFence(fence);
                        pkg.pipelines.experts.use(e2, w.backing());
                        try pkg.mv_mma.encode(&pipes.mv_mma, e2, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = w.gate_w.buf, .off = w.gate_w.off }, .{ .buf = p_scratch.logits.buf, .off = p_scratch.logits.off }, .{ .rows = rows, .k = c.hidden, .n = c.experts, .out = .f32 });
                        pkg.glue.route(pipes.route, e2, rt, rows, c.topk, c.routed_scale);
                        pkg.pipelines.experts.plan(&pipes.experts, e2, route_r, dcall);
                        pkg.pipelines.xmma.quant(&pipes.xmma, e2, .{ .buf = p_scratch.hn2.buf, .off = p_scratch.hn2.off }, .{ .buf = p_scratch.xcodes.buf, .off = p_scratch.xcodes.off }, .{ .buf = p_scratch.xscales.buf, .off = p_scratch.xscales.off }, xcall);
                        pkg.pipelines.xmma.tiles(&pipes.xmma, e2, route_r, .{ .buf = p_scratch.xtiles.buf, .off = p_scratch.xtiles.off });
                        pkg.pipelines.xmma.up(&pipes.xmma, e2, .{ .buf = p_scratch.xcodes.buf, .off = p_scratch.xcodes.off }, .{ .buf = p_scratch.xscales.buf, .off = p_scratch.xscales.off }, table, route_r, .{ .buf = p_scratch.xtiles.buf, .off = p_scratch.xtiles.off }, .{ .buf = p_scratch.act.buf, .off = p_scratch.act.off }, xcall);
                        pkg.pipelines.xmma.down(&pipes.xmma, e2, .{ .buf = p_scratch.act.buf, .off = p_scratch.act.off }, .{ .buf = p_scratch.xdq.buf, .off = p_scratch.xdq.off }, table, .{ .buf = p_scratch.xtiles.buf, .off = p_scratch.xtiles.off }, .{ .buf = p_scratch.eout.buf, .off = p_scratch.eout.off }, xcall);
                        pkg.pipelines.experts.combine(&pipes.experts, e2, .{ .buf = p_scratch.eout.buf, .off = p_scratch.eout.off }, route_r, .{ .buf = p_scratch.ones.buf, .off = p_scratch.ones.off }, .{ .buf = p_scratch.yr.buf, .off = p_scratch.yr.off }, true, dcall);
                        e2.updateFence(fence);
                        e2.end();

                        cb2.waitFor(ev, sigs[1]);
                        const e3 = cb2.compute(.serial);
                        e3.waitForFence(fence);
                        ane_k.encodeJoin(e3, p_scratch.yr, outs, p_scratch.mout, rows, @intCast(H), 128);
                        e3.end();

                        const t0 = nowNs();
                        cb1.commit();
                        cb2.commit();
                        cb2.wait();
                        if (iter > 0) samples[iter - 1] = nowNs() - t0;
                    }
                }
                medians_ms[mode] = (try statsUs(&samples, a))[1] / 1000.0;
            }
            const gain_vs_conc = medians_ms[1] - medians_ms[2];
            std.debug.print(
                "  Prefill MoE rows={d:>4}: Metal_Serial={d:>6.2} ms | Metal_Concurrent={d:>6.2} ms | Hybrid_GPU+ANE={d:>6.2} ms (vs Conc: {d:.2} ms/layer = {d:.1} ms/40L, {d:.1}%)\n",
                .{ rows, medians_ms[0], medians_ms[1], medians_ms[2], -gain_vs_conc, -gain_vs_conc * 40.0, -gain_vs_conc / medians_ms[1] * 100.0 },
            );
        }
    }
}
