//! TF_DSV41_ANE_BINARY_POINT: the fixed-point format's precision, its overflow and the head's picks after it.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const ref = @import("ref.zig");
const tools = @import("ane_bench_tools.zig");

const ane = mtl.ane;
const pl = pkg.prompt_layer;
const ps = pkg.prompt_scratch;
const cl = pkg.pipelines;
const env = tools.env;
const envInt = tools.envInt;
const nowNs = tools.nowNs;
const statsUs = tools.statsUs;
const AneKernels = tools.AneKernels;
const DequantStats = tools.DequantStats;
const dequantFp8 = tools.dequantFp8;
const sharedExpertRefF64 = tools.sharedExpertRefF64;
const compareBf16ToF64 = tools.compareBf16ToF64;
const bfRow = tools.bfRow;
const fillPastLayer = tools.fillPastLayer;
const topKIndices = tools.topKIndices;

fn buildClampedMlpBpMil(
    a: std.mem.Allocator,
    h: usize,
    c: usize,
    s: usize,
    w1_off: usize,
    w2_off: usize,
    bp: ?i32,
    with_build_info: bool,
    use_matmul: bool,
    tag: []const u8,
) ![]u8 {
    var attr_buf: [256]u8 = undefined;
    const attr: []const u8 = if (bp) |b|
        (if (with_build_info)
            try std.fmt.bufPrint(&attr_buf, "[ANEBinaryPoint = int32({d}), buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, {{\"coremlc-version\", \"3505.4.1\"}}}})]\n", .{b})
        else
            try std.fmt.bufPrint(&attr_buf, "[ANEBinaryPoint = int32({d})]\n", .{b}))
    else if (with_build_info)
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n"
    else
        "";

    if (!use_matmul) {
        return std.fmt.allocPrint(a,
            \\program(1.3)
            \\{[attr]s}{{
            \\  func main<ios18>(tensor<fp16, [1, {[h]d}, 1, {[s]d}]> x) {{
            \\    tensor<fp16, [{[c2]d}, {[h]d}, 1, 1]> w1 = const()[name=string("w1_{[tag]s}"), val=tensor<fp16, [{[c2]d}, {[h]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w1]d})))];
            \\    tensor<fp16, [{[h]d}, {[c]d}, 1, 1]> w2 = const()[name=string("w2_{[tag]s}"), val=tensor<fp16, [{[h]d}, {[c]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w2]d})))];
            \\    string pt = const()[name=string("pt"), val=string("valid")];
            \\    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1,1])];
            \\    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0,0,0,0])];
            \\    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1,1])];
            \\    int32 gr = const()[name=string("gr"), val=int32(1)];
            \\    tensor<fp16, [1, {[c2]d}, 1, {[s]d}]> gu = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w1, x=x)[name=string("gu")];
            \\    tensor<int32, [4]> b0 = const()[name=string("b0"), val=tensor<int32, [4]>([0,0,0,0])];
            \\    tensor<int32, [4]> e0 = const()[name=string("e0"), val=tensor<int32, [4]>([1,{[c]d},1,{[s]d}])];
            \\    tensor<int32, [4]> b1 = const()[name=string("b1"), val=tensor<int32, [4]>([0,{[c]d},0,0])];
            \\    tensor<int32, [4]> e1 = const()[name=string("e1"), val=tensor<int32, [4]>([1,{[c2]d},1,{[s]d}])];
            \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> g0 = slice_by_index(x=gu, begin=b0, end=e0)[name=string("g0")];
            \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u0 = slice_by_index(x=gu, begin=b1, end=e1)[name=string("u0")];
            \\    fp16 lo = const()[name=string("lo"), val=fp16(-10.0)];
            \\    fp16 hi = const()[name=string("hi"), val=fp16(10.0)];
            \\    fp16 lo_g = const()[name=string("lo_g"), val=fp16(-65504.0)];
            \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> g = clip(alpha=lo_g, beta=hi, x=g0)[name=string("g")];
            \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u = clip(alpha=lo, beta=hi, x=u0)[name=string("u")];
            \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> sg = silu(x=g)[name=string("sg")];
            \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> hh = mul(x=sg, y=u)[name=string("hh")];
            \\    tensor<fp16, [1, {[h]d}, 1, {[s]d}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w2, x=hh)[name=string("y")];
            \\  }} -> (y);
            \\}}
            \\
        , .{ .attr = attr, .h = h, .s = s, .c = c, .c2 = 2 * c, .w1 = w1_off, .w2 = w2_off, .tag = tag });
    } else {
        return std.fmt.allocPrint(a,
            \\program(1.3)
            \\{[attr]s}{{
            \\  func main<ios18>(tensor<fp16, [1, 1, {[h]d}, {[s]d}]> x) {{
            \\    tensor<fp16, [1, 1, {[c2]d}, {[h]d}]> w1 = const()[name=string("w1m_{[tag]s}"), val=tensor<fp16, [1, 1, {[c2]d}, {[h]d}]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w1]d})))];
            \\    tensor<fp16, [1, 1, {[h]d}, {[c]d}]> w2 = const()[name=string("w2m_{[tag]s}"), val=tensor<fp16, [1, 1, {[h]d}, {[c]d}]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w2]d})))];
            \\    bool fls = const()[name=string("fls"), val=bool(false)];
            \\    tensor<fp16, [1, 1, {[c2]d}, {[s]d}]> gu = matmul(transpose_x=fls, transpose_y=fls, x=w1, y=x)[name=string("gu")];
            \\    tensor<int32, [4]> b0 = const()[name=string("b0"), val=tensor<int32, [4]>([0,0,0,0])];
            \\    tensor<int32, [4]> e0 = const()[name=string("e0"), val=tensor<int32, [4]>([1,1,{[c]d},{[s]d}])];
            \\    tensor<int32, [4]> b1 = const()[name=string("b1"), val=tensor<int32, [4]>([0,0,{[c]d},0])];
            \\    tensor<int32, [4]> e1 = const()[name=string("e1"), val=tensor<int32, [4]>([1,1,{[c2]d},{[s]d}])];
            \\    tensor<fp16, [1, 1, {[c]d}, {[s]d}]> g0 = slice_by_index(x=gu, begin=b0, end=e0)[name=string("g0")];
            \\    tensor<fp16, [1, 1, {[c]d}, {[s]d}]> u0 = slice_by_index(x=gu, begin=b1, end=e1)[name=string("u0")];
            \\    fp16 lo = const()[name=string("lo"), val=fp16(-10.0)];
            \\    fp16 hi = const()[name=string("hi"), val=fp16(10.0)];
            \\    fp16 lo_g = const()[name=string("lo_g"), val=fp16(-65504.0)];
            \\    tensor<fp16, [1, 1, {[c]d}, {[s]d}]> g = clip(alpha=lo_g, beta=hi, x=g0)[name=string("g")];
            \\    tensor<fp16, [1, 1, {[c]d}, {[s]d}]> u = clip(alpha=lo, beta=hi, x=u0)[name=string("u")];
            \\    tensor<fp16, [1, 1, {[c]d}, {[s]d}]> sg = silu(x=g)[name=string("sg")];
            \\    tensor<fp16, [1, 1, {[c]d}, {[s]d}]> hh = mul(x=sg, y=u)[name=string("hh")];
            \\    tensor<fp16, [1, 1, {[h]d}, {[s]d}]> y = matmul(transpose_x=fls, transpose_y=fls, x=w2, y=hh)[name=string("y")];
            \\  }} -> (y);
            \\}}
            \\
        , .{ .attr = attr, .h = h, .s = s, .c = c, .c2 = 2 * c, .w1 = w1_off, .w2 = w2_off, .tag = tag });
    }
}

const Fp16StageStats = struct {
    max_gu_partial: f64 = 0,
    max_gu_final: f64 = 0,
    max_y_partial: f64 = 0,
    max_y_final: f64 = 0,
};

/// The shared expert in float64 with each stage rounded to FP16, [H, S], and its largest partial sums (overflow).
fn sharedExpertFp16PlanarOracle(
    a: std.mem.Allocator,
    w_gu_f16: []const f16, // [2*W, H]
    w_dn_f16: []const f16, // [H, W]
    x_planar_f16: []const f16, // [H, S]
    h: usize,
    ew: usize,
    s: usize,
    lim: f32,
    out_planar_f16: []f16, // [H, S]
    stats: *Fp16StageStats,
) !void {
    const hh_col = try a.alloc(f16, ew);
    defer a.free(hh_col);

    for (0..s) |col| {
        for (0..ew) |j| {
            var g_sum: f64 = 0;
            var u_sum: f64 = 0;
            const w1_row = w_gu_f16[j * h ..][0..h];
            const w3_row = w_gu_f16[(ew + j) * h ..][0..h];
            for (0..h) |i| {
                const xv: f64 = @floatCast(x_planar_f16[i * s + col]);
                g_sum += @as(f64, @floatCast(w1_row[i])) * xv;
                u_sum += @as(f64, @floatCast(w3_row[i])) * xv;
                const pg = @abs(g_sum);
                const pu = @abs(u_sum);
                if (pg > stats.max_gu_partial) stats.max_gu_partial = pg;
                if (pu > stats.max_gu_partial) stats.max_gu_partial = pu;
            }
            if (@abs(g_sum) > stats.max_gu_final) stats.max_gu_final = @abs(g_sum);
            if (@abs(u_sum) > stats.max_gu_final) stats.max_gu_final = @abs(u_sum);

            const gp16: f16 = @floatCast(@min(@as(f32, @floatCast(@as(f16, @floatCast(g_sum)))), lim));
            const up16: f16 = @floatCast(std.math.clamp(@as(f32, @floatCast(@as(f16, @floatCast(u_sum)))), -lim, lim));
            const gf: f32 = @floatCast(gp16);
            const sg16: f16 = @floatCast(gf / (1.0 + @exp(-gf)));
            hh_col[j] = @floatCast(@as(f32, @floatCast(sg16)) * @as(f32, @floatCast(up16)));
        }

        for (0..h) |j| {
            var y_sum: f64 = 0;
            const w2_row = w_dn_f16[j * ew ..][0..ew];
            for (0..ew) |i| {
                y_sum += @as(f64, @floatCast(w2_row[i])) * @as(f64, @floatCast(hh_col[i]));
                const py = @abs(y_sum);
                if (py > stats.max_y_partial) stats.max_y_partial = py;
            }
            if (@abs(y_sum) > stats.max_y_final) stats.max_y_final = @abs(y_sum);
            out_planar_f16[j * s + col] = @floatCast(y_sum);
        }
    }
}

fn fp16OrderedInt(bits: u16) i32 {
    return if ((bits & 0x8000) != 0) -@as(i32, bits & 0x7FFF) else @as(i32, bits);
}

test "ANEBinaryPoint: DeepSeek-V4.1 Shared Expert Q(32-B).B precision, overflow & lm_head sweep" {
    const dir = env("TF_DSV41_REAL") orelse return error.SkipZigTest;
    if (envInt("TF_DSV41_ANE_BINARY_POINT", 0) == 0) return error.SkipZigTest;
    if (!ane.available()) return error.NoNeuralEngine;

    const a = std.heap.page_allocator;
    const io = std.testing.io;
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
    var top = try pkg.weights.loadTop(a, io, device, &pack, &c);
    defer top.deinit();

    const H: usize = c.hidden;
    const W: usize = c.expert_width;
    const V: usize = c.vocab;
    const S: usize = 128;
    const p0: u32 = 1024;
    const limit: u32 = p0 + S + 128;

    var tables = try pkg.rope.Tables.init(device, &c, pkg.rope.tablePositions(limit, &c));
    defer tables.deinit();
    var slot = try pkg.kv.Slot.init(a, device, &c, limit);
    defer slot.deinit();
    var p_scratch = try ps.Scratch.init(device, &c, S, 64, limit);
    defer p_scratch.deinit();

    var io_bufs: [4]mtl.Buffer = undefined;
    const io_sizes = [4]usize{ S * 8 * H, S * 8 * H, S * 16, S * 16 };
    for (&io_bufs, io_sizes) |*b, sz| b.* = try device.buffer(sz, mtl.ResourceOptions.shared);
    defer for (io_bufs) |b| b.deinit();

    const sx = try ane.Surface.init(device, H * S * 2);
    defer sx.deinit();
    const sy = try ane.Surface.init(device, H * S * 2);
    defer sy.deinit();
    const ane_sout_buf = try device.buffer(S * H * 2, mtl.ResourceOptions.shared);
    defer ane_sout_buf.deinit();
    const ref_sout_buf = try device.buffer(S * H * 2, mtl.ResourceOptions.shared);
    defer ref_sout_buf.deinit();

    const logits_ref = try device.buffer(S * V * 4, mtl.ResourceOptions.shared);
    defer logits_ref.deinit();
    const logits_mfp8 = try device.buffer(S * V * 4, mtl.ResourceOptions.shared);
    defer logits_mfp8.deinit();
    const logits_ane = try device.buffer(S * V * 4, mtl.ResourceOptions.shared);
    defer logits_ane.deinit();
    const h_collapse = try device.buffer(S * H * 2, mtl.ResourceOptions.shared);
    defer h_collapse.deinit();
    const h_normed = try device.buffer(S * H * 2, mtl.ResourceOptions.shared);
    defer h_normed.deinit();
    const h_dummy_q = try device.buffer(S * H * 2, mtl.ResourceOptions.shared);
    defer h_dummy_q.deinit();
    const unit_pre = try device.buffer(S * 4 * 4, mtl.ResourceOptions.shared);
    defer unit_pre.deinit();
    for (unit_pre.slice(f32, S * 4)) |*v| v.* = 0.25;

    const want_exact_f64 = try a.alloc(f64, S * H);
    defer a.free(want_exact_f64);
    const want_planar_f16 = try a.alloc(f16, H * S);
    defer a.free(want_planar_f16);
    const default_planar_u16 = try a.alloc(u16, H * S);
    defer a.free(default_planar_u16);

    const run_nonce = nowNs() & 0xFFFFF;
    const layers_to_test = [_]u32{ 2, 14, 20, 39 };
    for (layers_to_test) |layer_idx| {
        std.debug.print("\n================ [ANEBinaryPoint Sweep — Layer {d} / {d}] ================\n", .{ layer_idx, c.layers });
        var w = try pkg.weights.loadFrom(a, io, device, &pack, &c, layer_idx, null);
        defer w.deinit();

        var dq_stats: DequantStats = .{};
        const blob = try ane.Blob.init(a, &.{ 2 * W * H, H * W });
        defer blob.deinit(a);
        const w_gu_f16 = blob.values(0, 2 * W * H);
        const w_dn_f16 = blob.values(1, H * W);
        dequantFp8(w.shared[0], w_gu_f16[0 .. W * H], null, &dq_stats);
        dequantFp8(w.shared[2], w_gu_f16[W * H ..], null, &dq_stats);
        dequantFp8(w.shared[1], w_dn_f16, null, &dq_stats);

        fillPastLayer(&c, &slot, layer_idx, p0, 42 + layer_idx);
        {
            var prng = std.Random.DefaultPrng.init(99 + layer_idx);
            const rng = prng.random();
            bfRow(io_bufs[0].slice(u16, S * 4 * H), rng, 2.0);
            for (io_bufs[2].slice(f32, S * 4)) |*v| v.* = 0.2 + 0.8 * rng.float(f32);
        }
        try p_scratch.writeRows(&c, p0, S, S, 0);

        // Run Layer up to `.experts` so `hn2`, `hq2`, `yr`, `x1`, `mix_f` are populated!
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial); // `pl.encode` has no barriers of its own
            const px: pl.Px = .{ .c = &c, .p = &pipes, .s = &p_scratch, .slot = &slot, .tables = &tables, .a = p0, .b = p0 + @as(u32, @intCast(S)), .stop = .experts };
            const pio: pl.Io = .{ .x = .{ .buf = io_bufs[0] }, .pre = .{ .buf = io_bufs[2] }, .x_out = .{ .buf = io_bufs[1] }, .pre_out = .{ .buf = io_bufs[3] } };
            pl.encode(&px, e, &w, pio, .{ .k = p0, .o = p0, .compress = true }) catch |err| if (err != error.Stopped) return err;
            e.end();
            cb.commit();
            cb.wait();
        }

        // Pack hn2 -> sx [H, S] FP16 IOSurface, and compute Metal SiOQ FP8 Shared Expert -> p_scratch.sout
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            var sx_arr = [1]ane.Surface{sx};
            ane_k.encodePack(e, p_scratch.hn2, &sx_arr, @intCast(S), @intCast(H), @intCast(S));
            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[0].w.buf, .off = w.shared[0].w.off }, .{ .buf = w.shared[0].s.buf, .off = w.shared[0].s.off }, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = @intCast(S), .out = .bf16 });
            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.hq2.buf, .off = p_scratch.hq2.off }, .{ .buf = w.shared[2].w.buf, .off = w.shared[2].w.off }, .{ .buf = w.shared[2].s.buf, .off = w.shared[2].s.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .k = @intCast(H), .n = @intCast(W), .rows = @intCast(S), .out = .bf16 });
            pkg.pipelines.fused.swiglu(&pipes.fused, e, .{ .buf = p_scratch.sg.buf, .off = p_scratch.sg.off }, .{ .buf = p_scratch.su.buf, .off = p_scratch.su.off }, .{ .buf = p_scratch.sact.buf, .off = p_scratch.sact.off }, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, @intCast(S * W), c.swiglu_limit);
            try pkg.pipelines.fp8_mma.encode(&pipes.mma, e, .{ .buf = p_scratch.sactq.buf, .off = p_scratch.sactq.off }, .{ .buf = w.shared[1].w.buf, .off = w.shared[1].w.off }, .{ .buf = w.shared[1].s.buf, .off = w.shared[1].s.off }, .{ .buf = p_scratch.sout.buf, .off = p_scratch.sout.off }, .{ .k = @intCast(W), .n = @intCast(H), .rows = @intCast(S), .out = .bf16 });
            e.end();
            cb.commit();
            cb.wait();
        }

        const hn2_bf = @as([*]const u16, @ptrCast(@alignCast(p_scratch.hn2.buf.contents() + p_scratch.hn2.off)))[0 .. S * H];
        try sharedExpertRefF64(a, &w, hn2_bf, S, H, W, c.swiglu_limit, false, want_exact_f64);
        for (want_exact_f64, ref_sout_buf.slice(u16, S * H)) |vf, *ob| ob.* = ref.toBf(@floatCast(vf));

        var stage_stats: Fp16StageStats = .{};
        try sharedExpertFp16PlanarOracle(a, w_gu_f16, w_dn_f16, sx.buffer.slice(f16, H * S), H, W, S, c.swiglu_limit, want_planar_f16, &stage_stats);
        std.debug.print(
            "  Dynamic Range (128x5120 real post-attn hn2): max|gu_partial|={d:.3}, max|gu_final|={d:.3}, max|y_partial|={d:.3}, max|y_final|={d:.3}\n",
            .{ stage_stats.max_gu_partial, stage_stats.max_gu_final, stage_stats.max_y_partial, stage_stats.max_y_final },
        );

        // Compute downstream lm_head logits for Exact F64 Ref AND Stock Metal FP8
        for ([_]struct { sout: pkg.ctx.Ref, lbuf: mtl.Buffer }{
            .{ .sout = .{ .buf = ref_sout_buf, .off = 0 }, .lbuf = logits_ref },
            .{ .sout = p_scratch.sout, .lbuf = logits_mfp8 },
        }) |item| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            cl.glue_k.moeJoin(&pipes.glue_k, e, .{ .buf = p_scratch.yr.buf, .off = p_scratch.yr.off }, .{ .buf = item.sout.buf, .off = item.sout.off }, .{ .buf = p_scratch.mout.buf, .off = p_scratch.mout.off }, @intCast(S * H));
            cl.hc.post(&pipes.hc, e, .{ .buf = p_scratch.mout.buf, .off = p_scratch.mout.off }, .{ .buf = p_scratch.x1.buf, .off = p_scratch.x1.off }, .{ .buf = p_scratch.mix_f[1].buf, .off = p_scratch.mix_f[1].off }, .{ .buf = p_scratch.mix_f[2].buf, .off = p_scratch.mix_f[2].off }, .{ .buf = io_bufs[1], .off = 0 }, @intCast(S), c.hidden);
            cl.hc.pre(&pipes.hc, e, .{ .buf = io_bufs[1], .off = 0 }, .{ .buf = unit_pre, .off = 0 }, .{ .buf = h_collapse, .off = 0 }, @intCast(S), c.hidden);
            try cl.fused.normq(&pipes.fused, e, .{ .buf = h_collapse, .off = 0 }, .{ .buf = top.norm.buf, .off = top.norm.off }, .{ .buf = h_normed, .off = 0 }, .{ .buf = h_dummy_q, .off = 0 }, @intCast(S), c.hidden, c.eps);
            try pkg.mv_mma.encode(&pipes.mv_mma, e, .{ .buf = h_normed, .off = 0 }, .{ .buf = top.head.buf, .off = top.head.off }, .{ .buf = item.lbuf, .off = 0 }, .{ .rows = @intCast(S), .k = @intCast(H), .n = @intCast(V), .out = .f32 });
            e.end();
            cb.commit();
            cb.wait();
        }

        // Baseline: Metal SiOQ FP8 vs Exact F64 Ref
        {
            const metal_sout = @as([*]const u16, @ptrCast(@alignCast(p_scratch.sout.buf.contents() + p_scratch.sout.off)))[0 .. S * H];
            const m_err = compareBf16ToF64(metal_sout, want_exact_f64);
            const lr = logits_ref.slice(f32, S * V);
            const lm = logits_mfp8.slice(f32, S * V);
            var sq_l: f64 = 0;
            var max_l: f64 = 0;
            var top1: usize = 0;
            for (0..S) |r| {
                const rr = lr[r * V ..][0..V];
                const rm = lm[r * V ..][0..V];
                for (rr, rm) |vr, vm| {
                    const d = @abs(@as(f64, vr) - @as(f64, vm));
                    if (d > max_l) max_l = d;
                    sq_l += d * d;
                }
                if (topKIndices(rr, 1)[0] == topKIndices(rm, 1)[0]) top1 += 1;
            }
            std.debug.print(
                "  [Baseline Metal SiOQ FP8] vs F64: max_abs={d:.6}, rel_L2={d:.6} | lm_head vs F64: rms={d:.6}, max={d:.5}, Top-1={d}/{d} ({d:.1}%)\n",
                .{ m_err.max_abs, m_err.rel_l2, @sqrt(sq_l / @as(f64, @floatFromInt(S * V))), max_l, top1, S, @as(f64, @floatFromInt(top1)) * 100.0 / @as(f64, @floatFromInt(S)) },
            );
        }

        // On Layer 2, test out-of-range B=3 and B=32 + header without buildInfo + matmul vs conv!
        const ProbeCase = struct { label: []const u8, bp: ?i32, build_info: bool, matmul: bool };
        const full_cases = [_]ProbeCase{
            .{ .label = "conv_default", .bp = null, .build_info = true, .matmul = false },
            .{ .label = "conv_bp4", .bp = 4, .build_info = true, .matmul = false },
            .{ .label = "conv_bp8", .bp = 8, .build_info = true, .matmul = false },
            .{ .label = "conv_bp12", .bp = 12, .build_info = true, .matmul = false },
            .{ .label = "conv_bp14", .bp = 14, .build_info = true, .matmul = false },
            .{ .label = "conv_bp15", .bp = 15, .build_info = true, .matmul = false },
            .{ .label = "conv_bp16", .bp = 16, .build_info = true, .matmul = false },
            .{ .label = "conv_bp17", .bp = 17, .build_info = true, .matmul = false },
            .{ .label = "conv_bp18", .bp = 18, .build_info = true, .matmul = false },
            .{ .label = "conv_bp19", .bp = 19, .build_info = true, .matmul = false },
            .{ .label = "conv_bp20", .bp = 20, .build_info = true, .matmul = false },
            .{ .label = "conv_bp21", .bp = 21, .build_info = true, .matmul = false },
            .{ .label = "conv_bp22", .bp = 22, .build_info = true, .matmul = false },
            .{ .label = "conv_bp23", .bp = 23, .build_info = true, .matmul = false },
            .{ .label = "conv_bp24", .bp = 24, .build_info = true, .matmul = false },
            .{ .label = "conv_bp25", .bp = 25, .build_info = true, .matmul = false },
            .{ .label = "conv_bp26", .bp = 26, .build_info = true, .matmul = false },
            .{ .label = "conv_bp28", .bp = 28, .build_info = true, .matmul = false },
            .{ .label = "conv_bp31", .bp = 31, .build_info = true, .matmul = false },
            .{ .label = "conv_bp20_nobuild", .bp = 20, .build_info = false, .matmul = false },
            .{ .label = "mm_default", .bp = null, .build_info = true, .matmul = true },
            .{ .label = "mm_bp16", .bp = 16, .build_info = true, .matmul = true },
            .{ .label = "mm_bp19", .bp = 19, .build_info = true, .matmul = true },
            .{ .label = "mm_bp20", .bp = 20, .build_info = true, .matmul = true },
            .{ .label = "mm_bp21", .bp = 21, .build_info = true, .matmul = true },
            .{ .label = "mm_bp22", .bp = 22, .build_info = true, .matmul = true },
            .{ .label = "mm_bp24", .bp = 24, .build_info = true, .matmul = true },
        };
        const compact_cases = [_]ProbeCase{
            .{ .label = "conv_default", .bp = null, .build_info = true, .matmul = false },
            .{ .label = "conv_bp15", .bp = 15, .build_info = true, .matmul = false },
            .{ .label = "conv_bp16", .bp = 16, .build_info = true, .matmul = false },
            .{ .label = "conv_bp18", .bp = 18, .build_info = true, .matmul = false },
            .{ .label = "conv_bp19", .bp = 19, .build_info = true, .matmul = false },
            .{ .label = "conv_bp20", .bp = 20, .build_info = true, .matmul = false },
            .{ .label = "conv_bp21", .bp = 21, .build_info = true, .matmul = false },
            .{ .label = "conv_bp22", .bp = 22, .build_info = true, .matmul = false },
            .{ .label = "conv_bp23", .bp = 23, .build_info = true, .matmul = false },
            .{ .label = "conv_bp24", .bp = 24, .build_info = true, .matmul = false },
            .{ .label = "mm_default", .bp = null, .build_info = true, .matmul = true },
            .{ .label = "mm_bp20", .bp = 20, .build_info = true, .matmul = true },
            .{ .label = "mm_bp21", .bp = 21, .build_info = true, .matmul = true },
        };

        const cases: []const ProbeCase = if (layer_idx == 2) &full_cases else &compact_cases;
        var have_default = false;

        for (cases, 0..) |pc_item, cidx| {
            var tag_buf: [64]u8 = undefined;
            const tag = try std.fmt.bufPrint(&tag_buf, "L{d}_{s}_{x}", .{ layer_idx, pc_item.label, run_nonce + cidx });
            const mil = try buildClampedMlpBpMil(a, H, W, S, blob.offsets[0], blob.offsets[1], pc_item.bp, pc_item.build_info, pc_item.matmul, tag);
            defer a.free(mil);

            const t_c0 = nowNs();
            const prog = ane.Program.init(mil, blob.bytes) catch |err| {
                std.debug.print("  {s:<18} | REJECTED ({s})\n", .{ pc_item.label, @errorName(err) });
                continue;
            };
            const compile_ms = @as(f64, @floatFromInt(nowNs() - t_c0)) / 1e6;
            defer prog.deinit();

            @memset(sy.buffer.slice(u16, H * S), 0);
            const req = prog.request(sx, sy) catch |err| {
                std.debug.print("  {s:<18} | REQUEST FAILED ({s})\n", .{ pc_item.label, @errorName(err) });
                continue;
            };
            defer req.deinit();

            req.run() catch |err| {
                std.debug.print("  {s:<18} | EVAL FAILED ({s})\n", .{ pc_item.label, @errorName(err) });
                continue;
            };

            var eval_ns: [21]u64 = undefined;
            for (&eval_ns) |*t| {
                const t0 = nowNs();
                try req.run();
                t.* = nowNs() - t0;
            }
            const eval_st = try statsUs(&eval_ns, a);

            const got_u16 = sy.buffer.slice(u16, H * S);
            const got_f16 = sy.buffer.slice(f16, H * S);
            if (!have_default) {
                @memcpy(default_planar_u16, got_u16);
                have_default = true;
            }

            var eq_def: usize = 0;
            var eq_0ulp: usize = 0;
            var le_1ulp: usize = 0;
            var ovf_cnt: usize = 0;
            var max_fp16_abs: f64 = 0;
            var fp16_sq: f64 = 0;
            var ulp_sum: u64 = 0;
            for (0..H * S) |idx| {
                if (got_u16[idx] == default_planar_u16[idx]) eq_def += 1;
                const want_h = want_planar_f16[idx];
                const want_b: u16 = @bitCast(want_h);
                const got_b: u16 = got_u16[idx];
                const ulp: u32 = if ((got_b & 0x7FFF) == 0 and (want_b & 0x7FFF) == 0)
                    0
                else
                    @intCast(@abs(fp16OrderedInt(got_b) - fp16OrderedInt(want_b)));
                if (ulp == 0) eq_0ulp += 1;
                if (ulp <= 1) le_1ulp += 1;
                ulp_sum += ulp;
                const gf: f64 = @floatCast(got_f16[idx]);
                const wf: f64 = @floatCast(want_h);
                const df = if (std.math.isNan(gf) or std.math.isInf(gf)) 1e6 else @abs(gf - wf);
                if (df > 0.5) ovf_cnt += 1;
                if (df > max_fp16_abs) max_fp16_abs = df;
                fp16_sq += df * df;
            }

            // Unpack to BF16 row-major & run downstream lm_head
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                var sy_arr = [1]ane.Surface{sy};
                ane_k.encodeUnpack(e, &sy_arr, .{ .buf = ane_sout_buf, .off = 0 }, @intCast(S), @intCast(H), @intCast(S));
                cl.glue_k.moeJoin(&pipes.glue_k, e, .{ .buf = p_scratch.yr.buf, .off = p_scratch.yr.off }, .{ .buf = ane_sout_buf, .off = 0 }, .{ .buf = p_scratch.mout.buf, .off = p_scratch.mout.off }, @intCast(S * H));
                cl.hc.post(&pipes.hc, e, .{ .buf = p_scratch.mout.buf, .off = p_scratch.mout.off }, .{ .buf = p_scratch.x1.buf, .off = p_scratch.x1.off }, .{ .buf = p_scratch.mix_f[1].buf, .off = p_scratch.mix_f[1].off }, .{ .buf = p_scratch.mix_f[2].buf, .off = p_scratch.mix_f[2].off }, .{ .buf = io_bufs[1], .off = 0 }, @intCast(S), c.hidden);
                cl.hc.pre(&pipes.hc, e, .{ .buf = io_bufs[1], .off = 0 }, .{ .buf = unit_pre, .off = 0 }, .{ .buf = h_collapse, .off = 0 }, @intCast(S), c.hidden);
                try cl.fused.normq(&pipes.fused, e, .{ .buf = h_collapse, .off = 0 }, .{ .buf = top.norm.buf, .off = top.norm.off }, .{ .buf = h_normed, .off = 0 }, .{ .buf = h_dummy_q, .off = 0 }, @intCast(S), c.hidden, c.eps);
                try pkg.mv_mma.encode(&pipes.mv_mma, e, .{ .buf = h_normed, .off = 0 }, .{ .buf = top.head.buf, .off = top.head.off }, .{ .buf = logits_ane, .off = 0 }, .{ .rows = @intCast(S), .k = @intCast(H), .n = @intCast(V), .out = .f32 });
                e.end();
                cb.commit();
                cb.wait();
            }

            const bf_err = compareBf16ToF64(ane_sout_buf.slice(u16, S * H), want_exact_f64);
            const lr = logits_ref.slice(f32, S * V);
            const lm = logits_mfp8.slice(f32, S * V);
            const la = logits_ane.slice(f32, S * V);
            var sq_vs_ref: f64 = 0;
            var top1_vs_ref: usize = 0;
            var top1_vs_mfp8: usize = 0;
            for (0..S) |r| {
                const rr = lr[r * V ..][0..V];
                const rm = lm[r * V ..][0..V];
                const ra = la[r * V ..][0..V];
                for (rr, ra) |vr, va| {
                    const d = @abs(@as(f64, vr) - @as(f64, va));
                    sq_vs_ref += d * d;
                }
                const ka = topKIndices(ra, 1)[0];
                if (ka == topKIndices(rr, 1)[0]) top1_vs_ref += 1;
                if (ka == topKIndices(rm, 1)[0]) top1_vs_mfp8 += 1;
            }

            const total_elems: f64 = @floatFromInt(H * S);
            std.debug.print(
                "  {s:<18} | eval={d:>5.1}us (cmp={d:>5.1}ms) | eq_def={d:>5.1}% | 0ulp={d:>5.1}% <=1ulp={d:>5.1}% mean_ulp={d:>6.2} ovf={d:>6} | fp16_rmse={d:.6} max={d:.5} | bf_relL2={d:.6} | lm_vs_F64: rms={d:.6} T1={d:>3}/128 | T1_vs_FP8={d:>3}/128\n",
                .{
                    pc_item.label,
                    eval_st[1],
                    compile_ms,
                    @as(f64, @floatFromInt(eq_def)) * 100.0 / total_elems,
                    @as(f64, @floatFromInt(eq_0ulp)) * 100.0 / total_elems,
                    @as(f64, @floatFromInt(le_1ulp)) * 100.0 / total_elems,
                    @as(f64, @floatFromInt(ulp_sum)) / total_elems,
                    ovf_cnt,
                    @sqrt(fp16_sq / total_elems),
                    max_fp16_abs,
                    bf_err.rel_l2,
                    @sqrt(sq_vs_ref / @as(f64, @floatFromInt(S * V))),
                    top1_vs_ref,
                    top1_vs_mfp8,
                },
            );
        }
    }
}
