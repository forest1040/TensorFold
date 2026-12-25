//! Opt-in Stage D Apple Neural Engine parallel Shared Expert offload for DeepSeek-V4.1 Prefill (`TF_DSV41_ANE_SHARED=1`).
//!
//! Design & Guarantees:
//!   - Default OFF (`TF_DSV41_ANE_SHARED=0` or unset): `SharedAne.open` returns `null`, zero memory is allocated,
//!     and `prompt_layer.zig` executes the stock Metal FP8 Shared Expert path completely untouched.
//!   - Lossless FP8 -> FP16 Weights: every E4M3 x E8M0 weight of `shared[0]` (w1), `shared[2]` (w3), and `shared[1]` (w2)
//!     converts to IEEE FP16 with 0.0 rounding error (10 mantissa bits vs E4M3's 3 mantissa bits).
//!   - Clamped-SwiGLU Safety: DeepSeek-V4.1's `swiglu_limit = 10.0` (`g <= 10`, `-10 <= u <= 10`) is compiled directly
//!     into the MIL `clip` graph, strictly bounding `silu(g) * u` in `[-100, +100]` (zero FP16 overflow risk).
//!   - True Metal 3 & Metal 4 GPU || ANE Parallelism:
//!     1. `submit`: packs `hn2 [R, H]` BF16 -> `ceil(R/128)` `IOSurface` FP16 `[H, 128]` planes, signals `sig_in` at
//!        the command-buffer edge, and opens a fresh command buffer without `waitEvent`.
//!     2. GPU immediately executes `gate_w + route + expertsMma` on all GPU cores while `mtl.ane_share.Share`'s
//!        worker thread runs `Shared Expert` on the 32-core Apple Neural Engine simultaneously.
//!     3. `waitAndJoin`: commits the GPU routed-expert command buffer without waiting, opens the next command buffer
//!        gated on `waitFor(sig_out)`, and fuses `MOUT = bf16(YR + bf16(ANE_PLANE))` in one `dsv41_ane_join` launch.
//!   - Graceful Fallback: any compile/load failure at startup falls back to Metal; any runtime evaluation failure
//!     disables `active`, logs the fallback count, rewinds chunk carry state, and re-runs the chunk on Metal.
const std = @import("std");
const mtl = @import("metal");
const ane = mtl.ane;
const share_mod = mtl.ane_share;
const host = @import("dsv41");
const weights = @import("weights.zig");
const pc = @import("prompt_chunk.zig");

const Config = host.config.Config;
const environment = @import("sys").environment;

pub const width: u32 = share_mod.width; // 128 rows per ANE spatial plane
pub const default_min_rows: u32 = 128;

const shader_src =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\typedef bfloat bfloat16_t;
    \\typedef half float16_t;
    \\
    \\// Pack BF16 rows [base, bound) of X [rows, H] into FP16 planar IOSurface Y [H, 128].
    \\[[kernel]] void dsv41_ane_pack(
    \\    const device bfloat16_t* X [[buffer(0)]],
    \\    device float16_t* Y [[buffer(1)]],
    \\    constant uint& base [[buffer(2)]],
    \\    constant uint& bound [[buffer(3)]],
    \\    constant uint& H [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    const uint m = gid.x;
    \\    const uint k = gid.y;
    \\    if (m >= 128 || k >= H) return;
    \\    const uint r = base + m;
    \\    Y[k * 128 + m] = (r < bound) ? float16_t(float(X[r * H + k])) : float16_t(0.0h);
    \\}
    \\
    \\// Fused MoE join: MOUT[r, k] = bf16(YR[r, k] + float(bf16(float(P[k * 128 + m]))))
    \\[[kernel]] void dsv41_ane_join(
    \\    const device float* YR [[buffer(0)]],
    \\    const device float16_t* P [[buffer(1)]],
    \\    device bfloat16_t* MOUT [[buffer(2)]],
    \\    constant uint& base [[buffer(3)]],
    \\    constant uint& bound [[buffer(4)]],
    \\    constant uint& H [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    const uint k = gid.x;
    \\    const uint m = gid.y;
    \\    const uint r = base + m;
    \\    if (k >= H || m >= 128 || r >= bound) return;
    \\    const float sh = float(bfloat16_t(float(P[k * 128 + m])));
    \\    MOUT[r * H + k] = bfloat16_t(YR[r * H + k] + sh);
    \\}
;

fn e4m3(code: u8) f32 {
    const e: i32 = (code >> 3) & 15;
    const m: f32 = @floatFromInt(code & 7);
    const v: f32 = if (e == 0) std.math.ldexp(m, -9) else std.math.ldexp(1 + m / 8, e - 7);
    return if (code & 0x80 != 0) -v else v;
}

fn e8m0(code: u8) f32 {
    return if (code == 0) std.math.ldexp(@as(f32, 1), -127) else std.math.ldexp(@as(f32, 1), @as(i32, code) - 127);
}

fn dequantFp8ToF16(f: weights.Fp8, out: []f16) !void {
    const K: usize = f.k;
    const N: usize = f.n;
    if (K == 0 or N == 0 or K % 32 != 0 or N % 32 != 0 or out.len != N * K) return error.BadAneWeights;
    const codes = (f.w.buf.contents() + f.w.off)[0 .. N * K];
    const scales = (f.s.buf.contents() + f.s.off)[0 .. (N / 32) * (K / 32)];
    const KS = K / 32;
    for (0..N) |j| {
        const sj = (j / 32) * KS;
        for (0..K) |i| {
            const v: f64 = @as(f64, e4m3(codes[j * K + i])) * e8m0(scales[sj + i / 32]);
            out[j * K + i] = @floatCast(v);
        }
    }
}

/// MIL program for DeepSeek-V4.1 Clamped-SwiGLU Shared Expert FFN over 128 spatial columns.
pub fn clampedSwigluMil(a: std.mem.Allocator, h: usize, c: usize, s: usize, lim: f32, w1_off: usize, w2_off: usize) ![]u8 {
    return clampedSwigluMilAt(a, h, c, s, lim, w1_off, w2_off, null);
}

/// MIL program for DeepSeek-V4.1 Clamped-SwiGLU Shared Expert FFN with optional explicit `ANEBinaryPoint` (`Q(32-B).B`, `B in 4..31`).
pub fn clampedSwigluMilAt(a: std.mem.Allocator, h: usize, c: usize, s: usize, lim: f32, w1_off: usize, w2_off: usize, binary_point: ?u5) ![]u8 {
    var attr_buf: [256]u8 = undefined;
    const attr: []const u8 = if (binary_point) |bp|
        try std.fmt.bufPrint(&attr_buf, "[ANEBinaryPoint = int32({d}), buildInfo = dict<string, string>({{{{\"coremlc-component-MIL\", \"3510.2.1\"}}, {{\"coremlc-version\", \"3505.4.1\"}}}})]", .{bp})
    else
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]";
    return std.fmt.allocPrint(a,
        \\program(1.3)
        \\{[attr]s}
        \\{{
        \\  func main<ios18>(tensor<fp16, [1, {[h]d}, 1, {[s]d}]> x) {{
        \\    tensor<fp16, [{[c2]d}, {[h]d}, 1, 1]> w1 = const()[name=string("w1"), val=tensor<fp16, [{[c2]d}, {[h]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w1]d})))];
        \\    tensor<fp16, [{[h]d}, {[c]d}, 1, 1]> w2 = const()[name=string("w2"), val=tensor<fp16, [{[h]d}, {[c]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w2]d})))];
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
        \\    fp16 lo = const()[name=string("lo"), val=fp16(-{[lim]d:.1})];
        \\    fp16 hi = const()[name=string("hi"), val=fp16({[lim]d:.1})];
        \\    fp16 lo_g = const()[name=string("lo_g"), val=fp16(-65504.0)];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> g = clip(alpha=lo_g, beta=hi, x=g0)[name=string("g")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u = clip(alpha=lo, beta=hi, x=u0)[name=string("u")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> sg = silu(x=g)[name=string("sg")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> hh = mul(x=sg, y=u)[name=string("hh")];
        \\    tensor<fp16, [1, {[h]d}, 1, {[s]d}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w2, x=hh)[name=string("y")];
        \\  }} -> (y);
        \\}}
        \\
    , .{ .attr = attr, .h = h, .s = s, .c = c, .c2 = 2 * c, .lim = lim, .w1 = w1_off, .w2 = w2_off });
}

const BuildCtx = struct {
    c: *const Config,
    layers: []const weights.Layer,
    binary_point: ?u5,
    scratch: [share_mod.build_threads]std.heap.ArenaAllocator,

    fn init(c: *const Config, layers: []const weights.Layer, binary_point: ?u5) BuildCtx {
        return .{
            .c = c,
            .layers = layers,
            .binary_point = binary_point,
            .scratch = @splat(std.heap.ArenaAllocator.init(std.heap.page_allocator)),
        };
    }

    fn deinit(ctx: *BuildCtx) void {
        for (&ctx.scratch) |*s| s.deinit();
    }

    fn scratchFor(ctx: *BuildCtx, thread: usize) std.mem.Allocator {
        _ = ctx.scratch[thread].reset(.retain_capacity);
        return ctx.scratch[thread].allocator();
    }
};

fn makeLayerProgram(ctx_any: *anyopaque, thread: usize, layer_index: usize) !ane.Program {
    const ctx: *BuildCtx = @ptrCast(@alignCast(ctx_any));
    const a = ctx.scratchFor(thread);
    const H: usize = ctx.c.hidden;
    const W: usize = ctx.c.expert_width;
    const L = &ctx.layers[layer_index];
    if (L.x3 != null) return error.Exl3UnsupportedOnAne;

    const blob = try ane.Blob.init(a, &.{ 2 * W * H, H * W });
    defer blob.deinit(a);
    const w_gu = blob.values(0, 2 * W * H);
    const w_dn = blob.values(1, H * W);
    try dequantFp8ToF16(L.shared[0], w_gu[0 .. W * H]);
    try dequantFp8ToF16(L.shared[2], w_gu[W * H ..]);
    try dequantFp8ToF16(L.shared[1], w_dn);

    const mil = try clampedSwigluMilAt(a, H, W, width, ctx.c.swiglu_limit, blob.offsets[0], blob.offsets[1], ctx.binary_point);
    defer a.free(mil);
    return ane.Program.init(mil, blob.bytes);
}

pub fn requested() bool {
    return environment.read(bool, "TF_DSV41_ANE_SHARED", false) catch false;
}

pub fn configuredMinRows() u32 {
    const v = environment.read(u32, "TF_DSV41_ANE_MIN_ROWS", default_min_rows) catch default_min_rows;
    return @max(@as(u32, 32), v);
}

pub fn configuredBinaryPoint() ?u5 {
    const v = environment.read(u32, "TF_DSV41_ANE_BINARY_POINT", 0) catch 0;
    if (v < 4 or v > 31) return null;
    return @intCast(v);
}

pub const SharedAne = struct {
    a: std.mem.Allocator,
    inner: *share_mod.Share,
    lib: mtl.Library,
    pack_pipe: mtl.Pipeline,
    join_pipe: mtl.Pipeline,
    min_rows: u32,
    active: std.atomic.Value(bool) = .init(true),
    fallbacks: std.atomic.Value(u64) = .init(0),

    /// `ane_open`: compiles/loads all layers' Shared Expert programs onto ANE when `TF_DSV41_ANE_SHARED=1`.
    /// Returns `null` when disabled or if initialization fails (graceful Metal fallback per §5).
    pub fn open(
        a: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        c: *const Config,
        layers: []const weights.Layer,
        max_chunk_rows: u32,
    ) ?*SharedAne {
        if (!requested()) return null;
        if (!ane.available()) {
            std.log.warn("dsv41 ane: TF_DSV41_ANE_SHARED=1 requested, but AppleNeuralEngine runtime is unavailable; falling back to Metal", .{});
            return null;
        }
        if (c.format == .exl3 or c.shared_experts != 1 or layers.len != c.layers or c.layers == 0) {
            std.log.warn("dsv41 ane: checkpoint format ({s}, layers={d}) is ineligible for FP8->FP16 ANE share; falling back to Metal", .{ @tagName(c.format), layers.len });
            return null;
        }
        const slices: u32 = (max_chunk_rows + width - 1) / width;
        if (slices == 0 or slices > share_mod.max_slices) {
            std.log.warn("dsv41 ane: chunk rows {d} ({d} slices) exceeds ANE share cap {d}; falling back to Metal", .{ max_chunk_rows, slices, share_mod.max_slices });
            return null;
        }
        return openFallible(a, device, queue, c, layers, slices) catch |err| {
            std.log.warn("dsv41 ane: initialization failed ({s}); falling back cleanly to Metal path", .{@errorName(err)});
            return null;
        };
    }

    fn openFallible(
        a: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        c: *const Config,
        layers: []const weights.Layer,
        slices: u32,
    ) !*SharedAne {
        var t0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &t0);
        const start_ns = @as(u64, @intCast(t0.sec)) * 1_000_000_000 + @as(u64, @intCast(t0.nsec));

        const lib = try mtl.Library.fromSource(device, shader_src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const pack_pipe = try mtl.Pipeline.init(device, lib, "dsv41_ane_pack", false);
        errdefer pack_pipe.deinit();
        const join_pipe = try mtl.Pipeline.init(device, lib, "dsv41_ane_join", false);
        errdefer join_pipe.deinit();

        const bp = configuredBinaryPoint();
        var bctx = BuildCtx.init(c, layers, bp);
        defer bctx.deinit();
        const shape: share_mod.Shape = .{
            .input = c.hidden,
            .output = c.hidden,
            .layers = c.layers,
            .weights = 3 * @as(u64, c.expert_width) * c.hidden,
        };
        const inner = try share_mod.Share.init(a, device, queue, &bctx, makeLayerProgram, shape, c.expert_width, slices, false);
        errdefer inner.deinit();

        const sh = try a.create(SharedAne);
        const min_rows = configuredMinRows();
        sh.* = .{
            .a = a,
            .inner = inner,
            .lib = lib,
            .pack_pipe = pack_pipe,
            .join_pipe = join_pipe,
            .min_rows = min_rows,
        };

        var t1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &t1);
        const elapsed_s = @as(f64, @floatFromInt((@as(u64, @intCast(t1.sec)) * 1_000_000_000 + @as(u64, @intCast(t1.nsec))) -| start_ns)) / 1e9;
        const w_mib = @as(f64, @floatFromInt(share_mod.Share.bytes(shape))) / (1024.0 * 1024.0);
        const fp_mib = @as(f64, @floatFromInt(inner.footprint_growth orelse 0)) / (1024.0 * 1024.0);
        std.log.info(
            "dsv41 ane: loaded {d}-layer Clamped-SwiGLU Shared Expert on Apple Neural Engine ({d} x 128-row slices, {d:.1} MiB FP16 weights, footprint +{d:.1} MiB, min_rows={d}, bp={d}, build={d:.2}s)",
            .{ c.layers, slices, w_mib, fp_mib, min_rows, @as(u32, bp orelse 16), elapsed_s },
        );
        return sh;
    }

    /// `ane_close`: stops the ANE worker thread and releases all compiled programs, requests, IOSurfaces and pipelines.
    pub fn close(sh: *SharedAne) void {
        const a = sh.a;
        sh.inner.deinit();
        sh.join_pipe.deinit();
        sh.pack_pipe.deinit();
        sh.lib.deinit();
        a.destroy(sh);
    }

    pub fn isActive(sh: *const SharedAne) bool {
        return sh.active.load(.acquire);
    }

    pub fn canRun(
        sh: *const SharedAne,
        rows: u32,
        has_chunk: bool,
        has_stage_prof: bool,
        has_stop: bool,
        is_exl3: bool,
        expert_loop: bool,
        lora_active: bool,
    ) bool {
        return sh.active.load(.acquire) and
            has_chunk and
            !has_stage_prof and
            !has_stop and
            !is_exl3 and
            !expert_loop and
            !lora_active and
            rows >= sh.min_rows and
            rows <= sh.inner.capacity();
    }

    pub fn appendBuffers(sh: *const SharedAne, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (sh.inner.inputs, sh.inner.outputs) |in_s, out_s| {
            try out.append(a, in_s.buffer);
            try out.append(a, out_s.buffer);
        }
    }

    /// `ane_submit`: packs `hn2 [rows, H]` into `IOSurface` FP16 planes, signals the ANE worker at this CB's edge,
    /// and opens the next CB behind the fence so GPU routed experts run in parallel with ANE.
    pub fn submit(
        sh: *SharedAne,
        ch: *pc.Chunk,
        e: *mtl.ComputeEncoder,
        queue: mtl.Queue,
        layer_idx: u32,
        hn2_buf: mtl.Buffer,
        hn2_off: usize,
        rows: u32,
        hidden: u32,
    ) !u64 {
        const used: u32 = (rows + width - 1) / width;
        const sigs = sh.inner.next(layer_idx, used);
        ch.setDispatch(.serial);
        e.* = ch.e;
        for (0..used) |sl| {
            const base: u32 = @intCast(sl * width);
            e.*.setPipeline(sh.pack_pipe);
            e.*.setBuffer(hn2_buf, hn2_off, 0);
            e.*.setBuffer(sh.inner.inputs[sl].buffer, 0, 1);
            e.*.setValue(base, 2);
            e.*.setValue(rows, 3);
            e.*.setValue(hidden, 4);
            e.*.dispatchThreads(mtl.Size.of(width, hidden, 1), mtl.Size.of(32, 8, 1));
        }
        e.*.updateFence(sh.inner.fence);
        ch.cbs[ch.n - 1].signal(sh.inner.event, sigs[0]);
        try ch.reopenKeepFlight(queue);
        ch.e.waitForFence(sh.inner.fence);
        e.* = ch.e;
        return sigs[1];
    }

    /// `ane_wait`: commits the GPU routed-expert CB (so it runs concurrently with ANE on both Metal 3 and Metal 4),
    /// gates the newly opened CB on `sig_out`, and fuses `mout = bf16(yr + bf16(ane_plane))`.
    pub fn waitAndJoin(
        sh: *SharedAne,
        ch: *pc.Chunk,
        e: *mtl.ComputeEncoder,
        queue: mtl.Queue,
        sig_out: u64,
        yr_buf: mtl.Buffer,
        yr_off: usize,
        mout_buf: mtl.Buffer,
        mout_off: usize,
        rows: u32,
        hidden: u32,
    ) !void {
        const used: u32 = (rows + width - 1) / width;
        e.*.updateFence(sh.inner.fence);
        try ch.reopenKeepFlight(queue);
        ch.cbs[ch.n - 1].waitFor(sh.inner.event, sig_out);
        ch.e.waitForFence(sh.inner.fence);
        e.* = ch.e;
        for (0..used) |sl| {
            const base: u32 = @intCast(sl * width);
            const active_rows = @min(width, rows - base);
            e.*.setPipeline(sh.join_pipe);
            e.*.setBuffer(yr_buf, yr_off, 0);
            e.*.setBuffer(sh.inner.outputs[sl].buffer, 0, 1);
            e.*.setBuffer(mout_buf, mout_off, 2);
            e.*.setValue(base, 3);
            e.*.setValue(rows, 4);
            e.*.setValue(hidden, 5);
            e.*.dispatchThreads(mtl.Size.of(hidden, active_rows, 1), mtl.Size.of(32, @min(active_rows, 8), 1));
        }
    }

    /// Checks whether the ANE worker recorded any evaluation error during the completed chunk.
    /// If so, disables ANE for subsequent chunks and returns `true` so the caller rewinds & re-runs on Metal.
    pub fn checkAndDisableOnFailure(sh: *SharedAne) bool {
        if (!sh.inner.failed.swap(false, .acq_rel)) return false;
        sh.active.store(false, .release);
        const count = sh.fallbacks.fetchAdd(1, .monotonic) + 1;
        std.log.warn("dsv41 ane: runtime evaluation failed (fallback #{d}); rewinding chunk state and re-running on Metal", .{count});
        return true;
    }
};

test "dsv41 ane_shared: MIL clamping syntax and eligibility gates" {
    const a = std.testing.allocator;
    const mil = try clampedSwigluMil(a, 5120, 2304, 128, 10.0, 128, 47186048);
    defer a.free(mil);
    try std.testing.expect(std.mem.indexOf(u8, mil, "val=fp16(-10.0)") != null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "val=fp16(10.0)") != null);
    try std.testing.expect(std.mem.indexOf(u8, mil, "clip(alpha=lo, beta=hi, x=u0)") != null);
    try std.testing.expect(!requested());
    try std.testing.expectEqual(@as(u32, 128), configuredMinRows());
    try std.testing.expectEqual(@as(?u5, null), configuredBinaryPoint());

    const mil_bp20 = try clampedSwigluMilAt(a, 5120, 2304, 128, 10.0, 128, 47186048, 20);
    defer a.free(mil_bp20);
    try std.testing.expect(std.mem.indexOf(u8, mil_bp20, "[ANEBinaryPoint = int32(20), buildInfo = ") != null);
}
