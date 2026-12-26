//! What the shared expert's Neural Engine benchmarks share: clocks, programs, kernels, references and a worker.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const ref = @import("ref.zig");

const ane = mtl.ane;

pub fn env(name: [*:0]const u8) ?[]const u8 {
    const v = std.c.getenv(name) orelse return null;
    return std.mem.span(v);
}

pub fn envInt(name: [*:0]const u8, def: u32) u32 {
    return if (env(name)) |v| std.fmt.parseInt(u32, v, 10) catch def else def;
}

pub fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * 1_000_000_000 + @as(u64, @intCast(t.nsec));
}

// Darwin Mach task_vm_info for exact physical memory footprint (bytes).
const mach_port_t = c_uint;
const kern_return_t = c_int;
extern "c" var mach_task_self_: mach_port_t;
extern "c" fn task_info(target_task: mach_port_t, flavor: c_uint, task_info_out: [*]u8, task_info_outCnt: *c_uint) kern_return_t;

pub fn physFootprintBytes() u64 {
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

pub fn statsUs(samples_ns: []const u64, a: std.mem.Allocator) ![3]f64 {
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

pub const AneKernels = struct {
    lib: mtl.Library,
    pack: mtl.Pipeline,
    unpack: mtl.Pipeline,
    join: mtl.Pipeline,

    pub fn init(device: mtl.Device) !AneKernels {
        const lib = try mtl.Library.fromSource(device, ane_shader_src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const pack = try mtl.Pipeline.init(device, lib, "dsv41_ane_pack", false);
        errdefer pack.deinit();
        const unpack = try mtl.Pipeline.init(device, lib, "dsv41_ane_unpack", false);
        errdefer unpack.deinit();
        const join = try mtl.Pipeline.init(device, lib, "dsv41_ane_join", false);
        return .{ .lib = lib, .pack = pack, .unpack = unpack, .join = join };
    }

    pub fn deinit(k: AneKernels) void {
        k.join.deinit();
        k.unpack.deinit();
        k.pack.deinit();
        k.lib.deinit();
    }

    pub fn encodePack(k: AneKernels, e: mtl.ComputeEncoder, x: pkg.ctx.Ref, inputs: []const ane.Surface, rows: u32, h: u32, s: u32) void {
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

    pub fn encodeUnpack(k: AneKernels, e: mtl.ComputeEncoder, outputs: []const ane.Surface, out: pkg.ctx.Ref, rows: u32, n: u32, s: u32) void {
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

    pub fn encodeJoin(k: AneKernels, e: mtl.ComputeEncoder, yr: pkg.ctx.Ref, outputs: []const ane.Surface, mout: pkg.ctx.Ref, rows: u32, h: u32, s: u32) void {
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

/// The clamped SwiGLU's program, in the first of 3 forms that compiles; `blob`: w_gu, w_dn, +10 and -10.
pub fn buildClampedMlpProgram(a: std.mem.Allocator, h: usize, c: usize, s: usize, blob: ane.Blob, tag: []const u8, chosen_out: *[]const u8, init_ns_out: ?*u64) !ane.Program {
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

pub const DequantStats = struct {
    total: usize = 0,
    inexact_fp16: usize = 0,
    max_fp16_err: f64 = 0,
    max_bf16_err: f64 = 0,
};

/// Dequantize FP8 E4M3 x E8M0 [n, k] into FP16 [n, k] (and optionally BF16 [n, k]), tracking conversion precision.
pub fn dequantFp8(f: pkg.weights.Fp8, out_f16: []f16, out_bf16: ?[]u16, stats: *DequantStats) void {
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

/// The shared expert of BF16 rows [rows, H] in float64; `quant_act` rounds its inputs as Metal's act_quant does.
pub fn sharedExpertRefF64(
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

pub const ErrMetrics = struct { max_abs: f64, rel_l2: f64 };

pub fn compareBf16ToF64(got_bf16: []const u16, want_f64: []const f64) ErrMetrics {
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
pub const AneWorker = struct {
    event: mtl.SharedEvent,
    reqs: []ane.Request,
    used: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    calls: u64 = 0,
    thread: std.Thread = undefined,

    pub fn spawn(w: *AneWorker) !void {
        w.thread = try std.Thread.spawn(.{}, loop, .{w});
    }

    pub fn shutdown(w: *AneWorker) void {
        w.stop.store(true, .release);
        w.thread.join();
    }

    pub fn queueNext(w: *AneWorker, n_slices: u32) [2]u64 {
        const t = w.calls;
        w.calls += 1;
        w.used.store(n_slices, .release);
        return .{ 2 * t + 1, 2 * t + 2 };
    }

    pub fn loop(w: *AneWorker) void {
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

pub fn bfRow(out: []u16, rng: std.Random, scale: f32) void {
    for (out) |*v| v.* = ref.toBf((rng.float(f32) * 2 - 1) * scale);
}

pub fn fillPastLayer(c: *const host.config.Config, slot: *const pkg.kv.Slot, layer: u32, p0: u32, seed: u64) void {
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

pub fn topKIndices(logits: []const f32, comptime K: usize) [K]u32 {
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
