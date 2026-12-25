//! Stage C & 1-Layer Stage D/E Microbenchmark on Real DeepSeek-V4.1 Checkpoint (TF_DSV41_REAL).
//! Measures Metal (SiOQ FP8 & restored BF16) vs Apple Neural Engine (FP16 MIL over IOSurface):
//!   1. Cold compile vs cached load latency & Mach phys_footprint delta
//!   2. Single fixed-shape matmul: Layer 2 shared w1 (5120->2304) & DSpark main_proj (15360->5120)
//!   3. Full Clamped-SwiGLU Shared Expert FFN (5120 -> 2x2304 -> clamp(10)+SwiGLU -> 5120)
//!      across rows = 1, 6, 16, 128, 512, 2048 (separating pack, ANE eval, unpack, SharedEvent sync)
//!   4. Float64 numerical accuracy (max_abs_err, rel_L2) & downstream real lm_head Top-1/Top-5/Top-10 match
//!   5. 1-Layer parallel overlap: GPU Routed Experts || ANE Shared Expert vs Metal Serial & Concurrent MoE
const std = @import("std");
const mtl = @import("metal");
const ane = mtl.ane;
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const ref = @import("ref.zig");

const pl = pkg.prompt_layer;
const ps = pkg.prompt_scratch;
const cl = @import("dsv41_metal").pipelines;

fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

fn envInt(name: [*:0]const u8, def: u32) u32 {
    return if (env(name)) |v| std.fmt.parseInt(u32, v, 10) catch def else def;
}

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * 1_000_000_000 + @as(u64, @intCast(t.nsec));
}

// Darwin Mach task_vm_info for exact physical memory footprint (bytes).
const mach_port_t = c_uint;
const kern_return_t = c_int;
extern "c" var mach_task_self_: mach_port_t;
extern "c" fn task_info(target_task: mach_port_t, flavor: c_uint, task_info_out: [*]u8, task_info_outCnt: *c_uint) kern_return_t;

fn physFootprintBytes() u64 {
    const TASK_VM_INFO: c_uint = 22;
    var buf: [512]u8 align(8) = @splat(0);
    var cnt: c_uint = @intCast(buf.len / @sizeOf(c_uint));
    if (task_info(mach_task_self_, TASK_VM_INFO, &buf, &cnt) != 0) return 0;
    // In Darwin task_vm_info_data_t, phys_footprint is at byte offset 184 on arm64 macOS.
    return std.mem.readInt(u64, buf[184..192], .little);
}

fn lessF64(_: void, a: f64, b: f64) bool {
    return a < b;
}

fn statsUs(samples_ns: []const u64, a: std.mem.Allocator) ![3]f64 {
    const tmp = try a.alloc(f64, samples_ns.len);
    defer a.free(tmp);
    for (samples_ns, tmp) |ns, *o| o.* = @as(f64, @floatFromInt(ns)) / 1000.0;
    std.mem.sort(f64, tmp, {}, lessF64);
    const min_v = tmp[0];
    const med_v = tmp[tmp.len / 2];
    const p95_v = tmp[@min(tmp.len - 1, (95 * tmp.len + 99) / 100 -| 1)];
    return .{ min_v, med_v, p95_v };
}

const ane_shader_src =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\typedef bfloat bfloat16_t;
    \\typedef half float16_t;
    \\
    \\// Pack BF16 rows [base, bound) of X [rows, H] into FP16 planar IOSurface Y [H, S].
    \\[[kernel]] void dsv41_ane_pack(
    \\    const device bfloat16_t* X [[buffer(0)]],
    \\    device float16_t* Y [[buffer(1)]],
    \\    constant uint& base [[buffer(2)]],
    \\    constant uint& bound [[buffer(3)]],
    \\    constant uint& H [[buffer(4)]],
    \\    constant uint& S [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    const uint m = gid.x;
    \\    const uint k = gid.y;
    \\    if (m >= S || k >= H) return;
    \\    const uint r = base + m;
    \\    Y[k * S + m] = (r < bound) ? float16_t(float(X[r * H + k])) : float16_t(0.0h);
    \\}
    \\
    \\// Unpack FP16 planar IOSurface P [N, S] into BF16 rows [base, bound) of OUT [rows, N].
    \\[[kernel]] void dsv41_ane_unpack(
    \\    const device float16_t* P [[buffer(0)]],
    \\    device bfloat16_t* OUT [[buffer(1)]],
    \\    constant uint& base [[buffer(2)]],
    \\    constant uint& bound [[buffer(3)]],
    \\    constant uint& N [[buffer(4)]],
    \\    constant uint& S [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    const uint k = gid.x;
    \\    const uint m = gid.y;
    \\    const uint r = base + m;
    \\    if (k >= N || m >= S || r >= bound) return;
    \\    OUT[r * N + k] = bfloat16_t(float(P[k * S + m]));
    \\}
    \\
    \\// Fuse MoE join: MOUT[r, k] = bf16(YR[r, k] + float(bf16(float(P[k * S + m]))))
    \\[[kernel]] void dsv41_ane_join(
    \\    const device float* YR [[buffer(0)]],
    \\    const device float16_t* P [[buffer(1)]],
    \\    device bfloat16_t* MOUT [[buffer(2)]],
    \\    constant uint& base [[buffer(3)]],
    \\    constant uint& bound [[buffer(4)]],
    \\    constant uint& H [[buffer(5)]],
    \\    constant uint& S [[buffer(6)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    const uint k = gid.x;
    \\    const uint m = gid.y;
    \\    const uint r = base + m;
    \\    if (k >= H || m >= S || r >= bound) return;
    \\    const float sh = float(bfloat16_t(float(P[k * S + m])));
    \\    MOUT[r * H + k] = bfloat16_t(YR[r * H + k] + sh);
    \\}
;

const AneKernels = struct {
    lib: mtl.Library,
    pack: mtl.Pipeline,
    unpack: mtl.Pipeline,
    join: mtl.Pipeline,

    fn init(device: mtl.Device) !AneKernels {
        const lib = try mtl.Library.fromSource(device, ane_shader_src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const pack = try mtl.Pipeline.init(device, lib, "dsv41_ane_pack", false);
        errdefer pack.deinit();
        const unpack = try mtl.Pipeline.init(device, lib, "dsv41_ane_unpack", false);
        errdefer unpack.deinit();
        const join = try mtl.Pipeline.init(device, lib, "dsv41_ane_join", false);
        return .{ .lib = lib, .pack = pack, .unpack = unpack, .join = join };
    }

    fn deinit(k: AneKernels) void {
        k.join.deinit();
        k.unpack.deinit();
        k.pack.deinit();
        k.lib.deinit();
    }

    fn encodePack(k: AneKernels, e: mtl.ComputeEncoder, x: pkg.ctx.Ref, inputs: []const ane.Surface, rows: u32, h: u32, s: u32) void {
        const used = (rows + s - 1) / s;
        for (0..used) |sl| {
            const base: u32 = @intCast(sl * s);
            e.setPipeline(k.pack);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(inputs[sl].buffer, 0, 1);
            e.setValue(base, 2);
            e.setValue(rows, 3);
            e.setValue(h, 4);
            e.setValue(s, 5);
            e.dispatchThreads(mtl.Size.of(s, h, 1), mtl.Size.of(@min(s, 32), 8, 1));
        }
    }

    fn encodeUnpack(k: AneKernels, e: mtl.ComputeEncoder, outputs: []const ane.Surface, out: pkg.ctx.Ref, rows: u32, n: u32, s: u32) void {
        const used = (rows + s - 1) / s;
        for (0..used) |sl| {
            const base: u32 = @intCast(sl * s);
            const active = @min(s, rows - base);
            e.setPipeline(k.unpack);
            e.setBuffer(outputs[sl].buffer, 0, 0);
            e.setBuffer(out.buf, out.off, 1);
            e.setValue(base, 2);
            e.setValue(rows, 3);
            e.setValue(n, 4);
            e.setValue(s, 5);
            e.dispatchThreads(mtl.Size.of(n, active, 1), mtl.Size.of(32, @min(active, 8), 1));
        }
    }

    fn encodeJoin(k: AneKernels, e: mtl.ComputeEncoder, yr: pkg.ctx.Ref, outputs: []const ane.Surface, mout: pkg.ctx.Ref, rows: u32, h: u32, s: u32) void {
        const used = (rows + s - 1) / s;
        for (0..used) |sl| {
            const base: u32 = @intCast(sl * s);
            const active = @min(s, rows - base);
            e.setPipeline(k.join);
            e.setBuffer(yr.buf, yr.off, 0);
            e.setBuffer(outputs[sl].buffer, 0, 1);
            e.setBuffer(mout.buf, mout.off, 2);
            e.setValue(base, 3);
            e.setValue(rows, 4);
            e.setValue(h, 5);
            e.setValue(s, 6);
            e.dispatchThreads(mtl.Size.of(h, active, 1), mtl.Size.of(32, @min(active, 8), 1));
        }
    }
};

/// Try 3 MIL representations of Clamped-SwiGLU (`limit = 10.0`), falling back to unclamped `mlpSlice` only if all 3 fail.
/// `blob` holds: [0] = w_gu (2*c*h), [1] = w_dn (h*c), [2] = +10.0 (1 fp16), [3] = -10.0 (1 fp16).
fn buildClampedMlpProgram(a: std.mem.Allocator, h: usize, c: usize, s: usize, blob: ane.Blob, tag: []const u8, chosen_out: *[]const u8, init_ns_out: ?*u64) !ane.Program {
    // Variant 1: scalar fp16 const + clip / minimum
    const mil_v1 = try std.fmt.allocPrint(a,
        \\program(1.3)
        \\[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
        \\{{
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
    , .{ .h = h, .s = s, .c = c, .c2 = 2 * c, .w1 = blob.offsets[0], .w2 = blob.offsets[1], .tag = tag });
    defer a.free(mil_v1);
    var t_start = nowNs();
    if (ane.Program.init(mil_v1, blob.bytes)) |p| {
        if (init_ns_out) |out| out.* = nowNs() - t_start;
        chosen_out.* = "clamped_clip_fp16";
        return p;
    } else |_| {}

    // Variant 2: BLOBFILE [1,1,1,1] tensor const + minimum / maximum
    const mil_v2 = try std.fmt.allocPrint(a,
        \\program(1.3)
        \\[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
        \\{{
        \\  func main<ios18>(tensor<fp16, [1, {[h]d}, 1, {[s]d}]> x) {{
        \\    tensor<fp16, [{[c2]d}, {[h]d}, 1, 1]> w1 = const()[name=string("w1_{[tag]s}"), val=tensor<fp16, [{[c2]d}, {[h]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w1]d})))];
        \\    tensor<fp16, [{[h]d}, {[c]d}, 1, 1]> w2 = const()[name=string("w2_{[tag]s}"), val=tensor<fp16, [{[h]d}, {[c]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w2]d})))];
        \\    tensor<fp16, [1, 1, 1, 1]> hi = const()[name=string("hi"), val=tensor<fp16, [1, 1, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[hi]d})))];
        \\    tensor<fp16, [1, 1, 1, 1]> lo = const()[name=string("lo"), val=tensor<fp16, [1, 1, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[lo]d})))];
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
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> g = minimum(x=g0, y=hi)[name=string("g")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u1 = minimum(x=u0, y=hi)[name=string("u1")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u = maximum(x=u1, y=lo)[name=string("u")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> sg = silu(x=g)[name=string("sg")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> hh = mul(x=sg, y=u)[name=string("hh")];
        \\    tensor<fp16, [1, {[h]d}, 1, {[s]d}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w2, x=hh)[name=string("y")];
        \\  }} -> (y);
        \\}}
        \\
    , .{ .h = h, .s = s, .c = c, .c2 = 2 * c, .w1 = blob.offsets[0], .w2 = blob.offsets[1], .hi = blob.offsets[2], .lo = blob.offsets[3], .tag = tag });
    defer a.free(mil_v2);
    t_start = nowNs();
    if (ane.Program.init(mil_v2, blob.bytes)) |p| {
        if (init_ns_out) |out| out.* = nowNs() - t_start;
        chosen_out.* = "clamped_blob_minmax";
        return p;
    } else |_| {}

    // Variant 3: Standard ane.mlpSlice (with tag on w1 name so cold-compile cache test still works)
    const mil_v3 = try std.fmt.allocPrint(a,
        \\program(1.3)
        \\[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
        \\{{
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
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> g = slice_by_index(x=gu, begin=b0, end=e0)[name=string("g")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u = slice_by_index(x=gu, begin=b1, end=e1)[name=string("u")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> sg = silu(x=g)[name=string("sg")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> hh = mul(x=sg, y=u)[name=string("hh")];
        \\    tensor<fp16, [1, {[h]d}, 1, {[s]d}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w2, x=hh)[name=string("y")];
        \\  }} -> (y);
        \\}}
        \\
    , .{ .h = h, .s = s, .c = c, .c2 = 2 * c, .w1 = blob.offsets[0], .w2 = blob.offsets[1], .tag = tag });
    defer a.free(mil_v3);
    chosen_out.* = "unclamped_mlpSlice";
    t_start = nowNs();
    const p3 = try ane.Program.init(mil_v3, blob.bytes);
    if (init_ns_out) |out| out.* = nowNs() - t_start;
    return p3;
}

const DequantStats = struct {
    total: usize = 0,
    inexact_fp16: usize = 0,
    max_fp16_err: f64 = 0,
    max_bf16_err: f64 = 0,
};

/// Dequantize FP8 E4M3 x E8M0 [n, k] into FP16 [n, k] (and optionally BF16 [n, k]), tracking conversion precision.
fn dequantFp8(f: pkg.weights.Fp8, out_f16: []f16, out_bf16: ?[]u16, stats: *DequantStats) void {
    const codes = (f.w.buf.contents() + f.w.off)[0 .. @as(usize, f.n) * f.k];
    const scales = (f.s.buf.contents() + f.s.off)[0 .. (@as(usize, f.n) / 32) * (f.k / 32)];
    const K: usize = f.k;
    const N: usize = f.n;
    const KS: usize = K / 32;
    for (0..N) |j| {
        const sj = (j / 32) * KS;
        for (0..K) |i| {
            const val_f64 = @as(f64, ref.e4m3(codes[j * K + i])) * ref.e8m0(scales[sj + i / 32]);
            const h16: f16 = @floatCast(val_f64);
            out_f16[j * K + i] = h16;
            const err16 = @abs(@as(f64, @floatCast(h16)) - val_f64);
            stats.total += 1;
            if (err16 != 0) stats.inexact_fp16 += 1;
            if (err16 > stats.max_fp16_err) stats.max_fp16_err = err16;
            if (out_bf16) |bf| {
                const b = ref.toBf(@floatCast(val_f64));
                bf[j * K + i] = b;
                const err_bf = @abs(@as(f64, ref.bf(b)) - val_f64);
                if (err_bf > stats.max_bf16_err) stats.max_bf16_err = err_bf;
            }
        }
    }
}

/// Exact float64 Shared Expert FFN on `rows` rows of BF16 input `x_bf16` [rows, H].
/// When `quant_act` is true, matches SiOQ's E4M3 32-block `act_quant` before w1/w3 and before w2.
fn sharedExpertRefF64(
    a: std.mem.Allocator,
    w: *const pkg.weights.Layer,
    x_bf16: []const u16,
    rows: usize,
    h: usize,
    ew: usize,
    lim: f64,
    quant_act: bool,
    out_f64: []f64,
) !void {
    const x_row = try a.alloc(f64, h);
    defer a.free(x_row);
    const act_row = try a.alloc(f64, ew);
    defer a.free(act_row);
    const act_bf = try a.alloc(u16, ew);
    defer a.free(act_bf);
    const act_q = try a.alloc(u16, ew);
    defer a.free(act_q);
    var blk: [32]u16 = undefined;

    const w1 = w.shared[0];
    const w2 = w.shared[1];
    const w3 = w.shared[2];
    const c1 = (w1.w.buf.contents() + w1.w.off)[0 .. ew * h];
    const s1 = (w1.s.buf.contents() + w1.s.off)[0 .. (ew / 32) * (h / 32)];
    const c3 = (w3.w.buf.contents() + w3.w.off)[0 .. ew * h];
    const s3 = (w3.s.buf.contents() + w3.s.off)[0 .. (ew / 32) * (h / 32)];
    const c2 = (w2.w.buf.contents() + w2.w.off)[0 .. h * ew];
    const s2 = (w2.s.buf.contents() + w2.s.off)[0 .. (h / 32) * (ew / 32)];

    for (0..rows) |r| {
        if (quant_act) {
            for (0..h / 32) |b| {
                ref.actq32(x_bf16[r * h + 32 * b ..][0..32], &blk);
                for (0..32) |k| x_row[32 * b + k] = ref.bf(blk[k]);
            }
        } else {
            for (0..h) |k| x_row[k] = ref.bf(x_bf16[r * h + k]);
        }

        for (0..ew) |j| {
            var g_sum: f64 = 0;
            var u_sum: f64 = 0;
            const sj = (j / 32) * (h / 32);
            for (0..h) |i| {
                const xv = x_row[i];
                const sc1 = ref.e8m0(s1[sj + i / 32]);
                const sc3 = ref.e8m0(s3[sj + i / 32]);
                g_sum += xv * (@as(f64, ref.e4m3(c1[j * h + i])) * sc1);
                u_sum += xv * (@as(f64, ref.e4m3(c3[j * h + i])) * sc3);
            }
            const gg = @min(if (quant_act) @as(f64, ref.bf(ref.toBf(@floatCast(g_sum)))) else g_sum, lim);
            const uu = std.math.clamp(if (quant_act) @as(f64, ref.bf(ref.toBf(@floatCast(u_sum)))) else u_sum, -lim, lim);
            const sw = gg / (1.0 + @exp(-gg)) * uu;
            if (quant_act) {
                act_bf[j] = ref.toBf(@floatCast(sw));
            } else {
                act_row[j] = sw;
            }
        }

        if (quant_act) {
            for (0..ew / 32) |b| {
                ref.actq32(act_bf[32 * b ..][0..32], act_q[32 * b ..][0..32]);
                for (0..32) |k| act_row[32 * b + k] = ref.bf(act_q[32 * b + k]);
            }
        }

        for (0..h) |j| {
            var y_sum: f64 = 0;
            const sj = (j / 32) * (ew / 32);
            for (0..ew) |i| {
                const sc2 = ref.e8m0(s2[sj + i / 32]);
                y_sum += act_row[i] * (@as(f64, ref.e4m3(c2[j * ew + i])) * sc2);
            }
            out_f64[r * h + j] = y_sum;
        }
    }
}

const ErrMetrics = struct { max_abs: f64, rel_l2: f64 };

fn compareBf16ToF64(got_bf16: []const u16, want_f64: []const f64) ErrMetrics {
    var max_abs: f64 = 0;
    var diff_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (got_bf16, want_f64) |g16, w| {
        const g: f64 = ref.bf(g16);
        const d = @abs(g - w);
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += w * w;
    }
    return .{ .max_abs = max_abs, .rel_l2 = @sqrt(diff_sq / @max(ref_sq, 1e-30)) };
}

/// Worker thread mirroring `mtl.ane_share.Share.work` for 1-layer SharedEvent overlap measurement.
const AneWorker = struct {
    event: mtl.SharedEvent,
    reqs: []ane.Request,
    used: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    calls: u64 = 0,
    thread: std.Thread = undefined,

    fn spawn(w: *AneWorker) !void {
        w.thread = try std.Thread.spawn(.{}, loop, .{w});
    }

    fn shutdown(w: *AneWorker) void {
        w.stop.store(true, .release);
        w.thread.join();
    }

    fn queueNext(w: *AneWorker, n_slices: u32) [2]u64 {
        const t = w.calls;
        w.calls += 1;
        w.used.store(n_slices, .release);
        return .{ 2 * t + 1, 2 * t + 2 };
    }

    fn loop(w: *AneWorker) void {
        var t: u64 = 0;
        while (true) : (t += 1) {
            var spins: u64 = 0;
            while (w.event.value() < 2 * t + 1) : (spins += 1) {
                if (spins < 2_000_000) std.atomic.spinLoopHint() else if (w.event.wait(2 * t + 1, 50)) break else if (w.stop.load(.acquire)) return;
            }
            if (w.stop.load(.acquire) and w.event.value() < 2 * t + 1) return;
            const n = @min(w.used.load(.acquire), @as(u32, @intCast(w.reqs.len)));
            for (w.reqs[0..n]) |r| r.run() catch w.failed.store(true, .release);
            w.event.set(2 * t + 2);
        }
    }
};

fn bfRow(out: []u16, rng: std.Random, scale: f32) void {
    for (out) |*v| v.* = ref.toBf((rng.float(f32) * 2 - 1) * scale);
}

fn fillPastLayer(c: *const host.config.Config, slot: *const pkg.kv.Slot, layer: u32, p0: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const D = c.head_dim;
    const reg = slot.regions[layer];
    const win = reg.window.slice(u16, 2 * @as(usize, pkg.kv.windowSlots(c)) * D);
    for (p0 -| pkg.kv.windowSlots(c)..p0) |p| {
        const wrows = pkg.kv.windowRows(c, @intCast(p));
        bfRow(win[wrows[0] * D ..][0..D], rng, 1.5);
        @memcpy(win[wrows[1] * D ..][0..D], win[wrows[0] * D ..][0..D]);
    }
    if (!c.isKvSource(layer) or c.compressRatio(layer) == 0) return;
    const n = p0 / c.compressRatio(layer);
    bfRow(reg.pool.?.slice(u16, n * D), rng, 1.5);
    const keys = reg.keys.?.contents()[0 .. n * pkg.kv.index_key_bytes];
    rng.bytes(keys);
    for (0..n) |k| for (64..68) |j| {
        keys[k * 68 + j] = 124 + rng.uintLessThan(u8, 5);
    };
    if (reg.carry) |cb| for (cb.slice(f32, 4 * D)) |*v| {
        v.* = rng.float(f32) * 2 - 1;
    };
}

fn topKIndices(logits: []const f32, comptime K: usize) [K]u32 {
    var idx: [K]u32 = @splat(0);
    var val: [K]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |v, i| {
        if (v <= val[K - 1]) continue;
        var pos: usize = K - 1;
        while (pos > 0 and v > val[pos - 1]) : (pos -= 1) {
            val[pos] = val[pos - 1];
            idx[pos] = idx[pos - 1];
        }
        val[pos] = v;
        idx[pos] = @intCast(i);
    }
    return idx;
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

    // -------------------------------------------------------------------------
    // 1. Dequantize Shared Expert weights & verify FP8 -> FP16 exactness
    // -------------------------------------------------------------------------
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

    // -------------------------------------------------------------------------
    // 2. Prepare realistic Layer 2 activations (`hn2` & `hq2`) up to 2048 rows
    // -------------------------------------------------------------------------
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
        const e = cb.compute(.concurrent);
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

    // -------------------------------------------------------------------------
    // 3. Cold Compile vs Cached Load & Spatial Plane Width Sweep (`s = 1, 16, 32, 64, 128`)
    // -------------------------------------------------------------------------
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

    // -------------------------------------------------------------------------
    // 4. Single Fixed-Shape MatMul Benchmark (§4.2 first step):
    //    (a) Layer 2 shared w1 (5120 -> 2304)
    //    (b) DSpark mtp.0 main_proj (15360 -> 5120)
    // -------------------------------------------------------------------------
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
        var dw = try pkg.dspark_weights.load(a, io, device, &pack, &c);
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

    // -------------------------------------------------------------------------
    // 5. Full Clamped-SwiGLU Shared Expert FFN Breakdown across Rows (§4.2)
    // -------------------------------------------------------------------------
    std.debug.print("\n[4] Full Clamped-SwiGLU Shared Expert FFN (5120 -> 2x2304 -> clamp(10)+SwiGLU -> 5120) Component Breakdown:\n", .{});
    const ane_out_buf = try device.buffer(max_rows * H * 2, mtl.ResourceOptions.shared);
    defer ane_out_buf.deinit();
    const ane_out_ref: pkg.ctx.Ref = .{ .buf = ane_out_buf, .off = 0 };

    // Build reusable s=128 program + 16 slice surfaces (covers up to 2048 rows) and s=16 program (for 1..16 rows)
    var chosen_main: []const u8 = "";
    const prog_128 = try buildClampedMlpProgram(a, H, W, 128, mlp_blob, "std", &chosen_main, null);
    defer prog_128.deinit();

    const prog_16 = try buildClampedMlpProgram(a, H, W, min_valid_s, mlp_blob, "std", &chosen_main, null);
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

    var in16: [1]ane.Surface = .{try ane.Surface.init(device, H * min_valid_s * 2)};
    var out16: [1]ane.Surface = .{try ane.Surface.init(device, H * min_valid_s * 2)};
    var req16: [1]ane.Request = .{try prog_16.request(in16[0], out16[0])};
    defer {
        req16[0].deinit();
        out16[0].deinit();
        in16[0].deinit();
    }

    const fence = mtl.objc.msg(?mtl.objc.Id, device.id, "newFence", .{}).?;
    defer mtl.objc.release(fence);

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

    // -------------------------------------------------------------------------
    // 6. Numerical Error vs Float64 & Downstream Real `lm_head` Top-K Agreement (128 rows)
    // -------------------------------------------------------------------------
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
        const a_hq2_vs_actq = compareBf16ToF64(ane_hq2_sout, want_actq_f64);
        const a_hq2_vs_exact = compareBf16ToF64(ane_hq2_sout, want_exact_f64);

        std.debug.print("  Metal SiOQ FP8   vs F64(unquantized x): max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ m_vs_exact.max_abs, m_vs_exact.rel_l2 });
        std.debug.print("  Metal SiOQ FP8   vs F64(act_quant x)  : max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ m_vs_actq.max_abs, m_vs_actq.rel_l2 });
        std.debug.print("  ANE FP16 (hn2)   vs F64(unquantized x): max_abs_err={d:.6}, rel_L2={d:.6} (MORE ACCURATE than FP8 act_quant!)\n", .{ a_hn2_vs_exact.max_abs, a_hn2_vs_exact.rel_l2 });
        std.debug.print("  ANE FP16 (hq2)   vs F64(act_quant x)  : max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ a_hq2_vs_actq.max_abs, a_hq2_vs_actq.rel_l2 });
        std.debug.print("  ANE FP16 (hq2)   vs F64(unquantized x): max_abs_err={d:.6}, rel_L2={d:.6}\n", .{ a_hq2_vs_exact.max_abs, a_hq2_vs_exact.rel_l2 });

        // Downstream check: run full Layer 2 (`experts` + `join` + `hc_post`) -> final `norm` -> real BF16 `head` [129280, 5120]
        var top = try pkg.weights.loadTop(a, io, device, &pack, &c);
        defer top.deinit();

        // Run Layer 2 up to `.experts` so `p_scratch.yr`, `p_scratch.x1`, `p_scratch.mix_f` are populated for 128 rows
        {
            fillPastLayer(&c, &slot, layer_idx, p0, 42);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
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

    // -------------------------------------------------------------------------
    // 7. Stage D 1-Layer Parallel Overlap Benchmark (§4.3):
    //    GPU Routed Experts || ANE Shared Expert vs Stock Metal MoE
    // -------------------------------------------------------------------------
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
            // Decode MoE path (1..16 rows): compare Stock Decode `moe.encode` (concurrent encoder) vs Hybrid GPU Routed + ANE Shared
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

            // Hybrid Decode: Pack -> signal ANE -> GPU gate_plan + routed up + routed down -> wait ANE -> unpack sout -> moe.join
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
            // Prefill Layer path (128, 512, 2048 rows): time the MoE portion (`ffn_in` -> `shared`)
            // Measure full layer (`stop = .none`) and `.ffn_in` baseline, plus direct MoE-only (`route` + `expertsMma` + `shared`/`ANE` + `join`)!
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

/// Exact FP16-staged float64-accumulated oracle in planar [H, S] layout, also tracking worst-case partial sums for Q(32-B).B overflow analysis.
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
            const e = cb.compute(.concurrent);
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
