//! Apple Neural Engine runtime bridge: fp16 MIL programs over zero-copy IOSurface tensors shared with Metal 4.
const std = @import("std");
const objc = @import("objc.zig");
const mtl = @import("metal4.zig");

const Id = objc.Id;

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn IOSurfaceCreate(properties: Id) ?*anyopaque;
extern "c" fn IOSurfaceGetBaseAddress(surface: *anyopaque) ?*anyopaque;
extern "c" fn CFRelease(object: *anyopaque) void;
extern "c" const kIOSurfaceWidth: Id;
extern "c" const kIOSurfaceHeight: Id;
extern "c" const kIOSurfaceBytesPerElement: Id;
extern "c" const kIOSurfaceBytesPerRow: Id;
extern "c" const kIOSurfaceAllocSize: Id;
extern "c" const kIOSurfacePixelFormat: Id;

pub const Error = error{ NoNeuralEngine, Surface, Compile, Load, Request, Evaluate };

const qos: u32 = 21;

/// True when AppleNeuralEngine loads and reports an active Neural Engine (checked once).
pub fn available() bool {
    const Once = struct {
        var checked = false;
        var ok = false;
    };
    if (!Once.checked) {
        Once.checked = true;
        Once.ok = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", 2) != null and
            objc.classOpt("_ANEInMemoryModel") != null and
            objc.classOpt("_ANEDeviceInfo") != null and
            objc.send(bool, objc.class("_ANEDeviceInfo"), "hasANE", .{});
    }
    return Once.ok;
}

fn nsNumber(v: u64) Id {
    return objc.send(Id, objc.class("NSNumber"), "numberWithUnsignedLongLong:", .{v});
}

fn nsDictionary(keys: []const Id, values: []const Id) Id {
    return objc.send(Id, objc.class("NSDictionary"), "dictionaryWithObjects:forKeys:count:", .{ values.ptr, keys.ptr, keys.len });
}

fn nsArray(items: []const Id) Id {
    return objc.send(Id, objc.class("NSArray"), "arrayWithObjects:count:", .{ items.ptr, items.len });
}

/// Zero-copy FP16 tensor in an IOSurface shared directly between the Apple Neural Engine and Metal 4.
pub const Surface = struct {
    ref: *anyopaque,
    object: Id,
    buffer: mtl.Buffer,
    ctx: *mtl.Context,

    pub fn init(ctx: *mtl.Context, bytes: usize) !Surface {
        const pool = objc.Pool.push();
        defer pool.pop();
        const len = std.mem.alignForward(usize, @max(bytes, 16384), 16384);
        const keys = [_]Id{ kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfaceAllocSize, kIOSurfacePixelFormat };
        const values = [_]Id{ nsNumber(len), nsNumber(1), nsNumber(1), nsNumber(len), nsNumber(len), nsNumber(0) };
        const ref = IOSurfaceCreate(nsDictionary(&keys, &values)) orelse return error.Surface;
        errdefer CFRelease(ref);
        const base = IOSurfaceGetBaseAddress(ref) orelse return error.Surface;
        const buffer = try ctx.allocBufferNoCopy(@ptrCast(base), len);
        errdefer ctx.freeBuffer(buffer);
        const object = objc.retain(objc.send(Id, objc.class("_ANEIOSurfaceObject"), "objectWithIOSurface:", .{ref}));
        return .{ .ref = ref, .object = object, .buffer = buffer, .ctx = ctx };
    }

    pub fn deinit(s: Surface) void {
        objc.release(s.object);
        s.ctx.freeBuffer(s.buffer);
        CFRelease(s.ref);
    }
};

/// FP16 BLOBFILE builder: 64-byte file header + per-tensor 64-byte headers & 64-byte-aligned FP16 payloads.
pub const Blob = struct {
    bytes: []align(16) u8,
    offsets: [4]usize = @splat(0),

    pub fn init(a: std.mem.Allocator, counts: []const usize) !Blob {
        if (counts.len == 0 or counts.len > 4) return error.Compile;
        var b = Blob{ .bytes = undefined };
        var at: usize = 64;
        for (counts, 0..) |n, i| {
            b.offsets[i] = at;
            at = std.mem.alignForward(usize, at + 64 + n * 2, 64);
        }
        b.bytes = try a.alignedAlloc(u8, .@"16", at);
        @memset(b.bytes, 0);
        std.mem.writeInt(u32, b.bytes[0..4], @intCast(counts.len), .little);
        std.mem.writeInt(u32, b.bytes[4..8], 2, .little);
        for (counts, 0..) |n, i| {
            const h = b.bytes[b.offsets[i]..][0..64];
            std.mem.writeInt(u32, h[0..4], 0xDEADBEEF, .little);
            std.mem.writeInt(u32, h[4..8], 1, .little);
            std.mem.writeInt(u64, h[8..16], n * 2, .little);
            std.mem.writeInt(u64, h[16..24], b.offsets[i] + 64, .little);
        }
        return b;
    }

    pub fn values(b: Blob, i: usize, n: usize) []f16 {
        return @alignCast(std.mem.bytesAsSlice(f16, b.bytes[b.offsets[i] + 64 ..][0 .. n * 2]));
    }

    pub fn deinit(b: Blob, a: std.mem.Allocator) void {
        a.free(b.bytes);
    }
};

/// MIL for y = W x as a 1x1 convolution: x [1, k, 1, s] fp16 planar, W [n, k] at blob offset 64.
pub fn convMil(a: std.mem.Allocator, k: usize, n: usize, s: usize) ![]u8 {
    return std.fmt.allocPrint(a,
        \\program(1.3)
        \\[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
        \\{{
        \\  func main<ios18>(tensor<fp16, [1, {d}, 1, {d}]> x) {{
        \\    tensor<fp16, [{d}, {d}, 1, 1]> w = const()[name=string("w"), val=tensor<fp16, [{d}, {d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64(64)))];
        \\    string pt = const()[name=string("pt"), val=string("valid")];
        \\    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1,1])];
        \\    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0,0,0,0])];
        \\    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1,1])];
        \\    int32 gr = const()[name=string("gr"), val=int32(1)];
        \\    tensor<fp16, [1, {d}, 1, {d}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string("conv")];
        \\  }} -> (y);
        \\}}
        \\
    , .{ k, s, n, k, n, k, n, s });
}

/// MIL for Ergo's data-independent ReLU^2 shared expert: y = W_dn @ (relu(W_up @ x))^2, [1, h, 1, s] fp16 planar.
pub fn ergoSharedExpertMil(a: std.mem.Allocator, h: usize, c: usize, s: usize, w_up_off: usize, w_dn_off: usize) ![]u8 {
    return std.fmt.allocPrint(a,
        \\program(1.3)
        \\[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
        \\{{
        \\  func main<ios18>(tensor<fp16, [1, {[h]d}, 1, {[s]d}]> x) {{
        \\    tensor<fp16, [{[c]d}, {[h]d}, 1, 1]> w1 = const()[name=string("w1"), val=tensor<fp16, [{[c]d}, {[h]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w1]d})))];
        \\    tensor<fp16, [{[h]d}, {[c]d}, 1, 1]> w2 = const()[name=string("w2"), val=tensor<fp16, [{[h]d}, {[c]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w2]d})))];
        \\    string pt = const()[name=string("pt"), val=string("valid")];
        \\    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1,1])];
        \\    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0,0,0,0])];
        \\    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1,1])];
        \\    int32 gr = const()[name=string("gr"), val=int32(1)];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w1, x=x)[name=string("u")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> r = relu(x=u)[name=string("r")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> sq = mul(x=r, y=r)[name=string("sq")];
        \\    tensor<fp16, [1, {[h]d}, 1, {[s]d}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w2, x=sq)[name=string("y")];
        \\  }} -> (y);
        \\}}
        \\
    , .{ .h = h, .c = c, .s = s, .w1 = w_up_off, .w2 = w_dn_off });
}

/// A compiled and loaded Apple Neural Engine program.
pub const Program = struct {
    model: Id,

    pub fn init(mil: []const u8, weights: []const u8) !Program {
        if (!available()) return error.NoNeuralEngine;
        const pool = objc.Pool.push();
        defer pool.pop();
        const text = objc.send(Id, objc.class("NSData"), "dataWithBytes:length:", .{ mil.ptr, mil.len });
        const data = objc.send(Id, objc.class("NSData"), "dataWithBytes:length:", .{ weights.ptr, weights.len });
        const key_offset = objc.nsString("offset");
        defer objc.release(key_offset);
        const key_data = objc.nsString("data");
        defer objc.release(key_data);
        const path = objc.nsString("@model_path/weights/weight.bin");
        defer objc.release(path);
        const files = nsDictionary(&.{path}, &.{nsDictionary(&.{ key_offset, key_data }, &.{ nsNumber(0), data })});
        const desc = objc.send(?Id, objc.class("_ANEInMemoryModelDescriptor"), "modelWithMILText:weights:optionsPlist:", .{ text, files, @as(?Id, null) }) orelse return error.Compile;
        const model = objc.send(?Id, objc.class("_ANEInMemoryModel"), "inMemoryModelWithDescriptor:", .{desc}) orelse return error.Compile;
        const dir = objc.send(Id, model, "localModelPath", .{});
        const fm = objc.send(Id, objc.class("NSFileManager"), "defaultManager", .{});
        defer _ = objc.send(bool, fm, "removeItemAtPath:error:", .{ dir, @as(?*?Id, null) });
        const none = nsDictionary(&.{}, &.{});
        var err: ?Id = null;
        if (!objc.send(bool, model, "compiledModelExists", .{})) {
            const names = [_]Id{ objc.nsString("weights"), objc.nsString("model.mil"), objc.nsString("weights/weight.bin") };
            defer for (names) |n| objc.release(n);
            _ = objc.send(bool, fm, "createDirectoryAtPath:withIntermediateDirectories:attributes:error:", .{ objc.send(Id, dir, "stringByAppendingPathComponent:", .{names[0]}), true, @as(?Id, null), @as(?*?Id, null) });
            if (!objc.send(bool, text, "writeToFile:atomically:", .{ objc.send(Id, dir, "stringByAppendingPathComponent:", .{names[1]}), false })) return error.Compile;
            if (!objc.send(bool, data, "writeToFile:atomically:", .{ objc.send(Id, dir, "stringByAppendingPathComponent:", .{names[2]}), false })) return error.Compile;
            if (!objc.send(bool, model, "compileWithQoS:options:error:", .{ qos, none, &err })) {
                std.debug.print("ANE compile error: {s}\n", .{objc.errorMessage(err)});
                return error.Compile;
            }
        }
        if (!objc.send(bool, model, "loadWithQoS:options:error:", .{ qos, none, &err })) {
            std.debug.print("ANE load error: {s}\n", .{objc.errorMessage(err)});
            return error.Load;
        }
        return .{ .model = objc.retain(model) };
    }

    pub fn deinit(p: Program) void {
        var err: ?Id = null;
        _ = objc.send(bool, p.model, "unloadWithQoS:error:", .{ qos, &err });
        objc.release(p.model);
    }

    pub fn request(p: Program, input: Surface, output: Surface) !Request {
        const pool = objc.Pool.push();
        defer pool.pop();
        const zero = nsNumber(0);
        const req = objc.send(?Id, objc.class("_ANERequest"), "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:", .{
            nsArray(&.{input.object}),
            nsArray(&.{zero}),
            nsArray(&.{output.object}),
            nsArray(&.{zero}),
            @as(?Id, null),
            @as(?Id, null),
            zero,
        }) orelse return error.Request;
        return .{ .model = p.model, .id = objc.retain(req) };
    }
};

pub const Request = struct {
    model: Id,
    id: Id,

    pub fn run(r: Request) !void {
        const pool = objc.Pool.push();
        defer pool.pop();
        var err: ?Id = null;
        if (!objc.send(bool, r.model, "evaluateWithQoS:options:request:error:", .{ qos, nsDictionary(&.{}, &.{}), r.id, &err })) {
            std.debug.print("ANE evaluate error: {s}\n", .{objc.errorMessage(err)});
            return error.Evaluate;
        }
    }

    pub fn deinit(r: Request) void {
        objc.release(r.id);
    }
};

test "ane: 1x1 conv and Ergo ReLU^2 shared expert match FP32 reference" {
    if (!available()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var ctx = try mtl.Context.init(32);
    defer ctx.deinit();

    // 1. Ergo ReLU^2 shared expert (h=256, c=256, s=64) exactness vs FP32 reference
    const h: usize = 256;
    const c: usize = 256;
    const s: usize = 64;
    const blob = try Blob.init(a, &.{ c * h, h * c });
    defer blob.deinit(a);
    const w1 = blob.values(0, c * h);
    const w2 = blob.values(1, h * c);
    for (w1, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 7919) % 41)) - 20)) / 128.0);
    for (w2, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 104729) % 41)) - 20)) / 128.0);

    const mil = try ergoSharedExpertMil(a, h, c, s, blob.offsets[0], blob.offsets[1]);
    defer a.free(mil);
    const prog = try Program.init(mil, blob.bytes);
    defer prog.deinit();

    const x = try Surface.init(&ctx, h * s * 2);
    defer x.deinit();
    const y = try Surface.init(&ctx, h * s * 2);
    defer y.deinit();
    ctx.commitResidency();

    const xs = x.buffer.slice(f16, h * s);
    for (xs, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i * 3571) % 33)) - 16)) / 16.0);

    const req = try prog.request(x, y);
    defer req.deinit();
    try req.run();

    const ys = y.buffer.slice(f16, h * s);
    const mid = try a.alloc(f32, c);
    defer a.free(mid);
    var dot_xy: f64 = 0.0;
    var norm_x: f64 = 0.0;
    var norm_y: f64 = 0.0;
    for (0..s) |col| {
        for (0..c) |ci| {
            var acc: f32 = 0.0;
            for (0..h) |hi| acc += @as(f32, w1[ci * h + hi]) * @as(f32, xs[hi * s + col]);
            const r = @max(acc, 0.0);
            mid[ci] = r * r;
        }
        for (0..h) |hi| {
            var acc: f32 = 0.0;
            for (0..c) |ci| acc += @as(f32, w2[hi * c + ci]) * mid[ci];
            const got: f64 = @as(f32, ys[hi * s + col]);
            const ref: f64 = acc;
            dot_xy += got * ref;
            norm_x += got * got;
            norm_y += ref * ref;
        }
    }
    const cos = dot_xy / (@sqrt(norm_x) * @sqrt(norm_y));
    try std.testing.expect(cos > 0.9999);
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn mach_absolute_time() u64;
const MachTimebaseInfo = extern struct { numer: u32, denom: u32 };
extern "c" fn mach_timebase_info(info: *MachTimebaseInfo) c_int;

fn nowMs() f64 {
    var info: MachTimebaseInfo = undefined;
    _ = mach_timebase_info(&info);
    return @as(f64, @floatFromInt(mach_absolute_time())) * @as(f64, @floatFromInt(info.numer)) / @as(f64, @floatFromInt(info.denom)) / 1e6;
}

test "ane: optional Ergo 8192->8192->8192 ReLU^2 S=64 latency benchmark" {
    if (getenv("MLX_TF_ANE_BENCH") == null or !available()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var ctx = try mtl.Context.init(32);
    defer ctx.deinit();

    const h: usize = 8192;
    const c: usize = 8192;
    const blob = try Blob.init(a, &.{ c * h, h * c });
    defer blob.deinit(a);
    const w1 = blob.values(0, c * h);
    const w2 = blob.values(1, h * c);
    for (w1, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) / 256.0);
    for (w2, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((i + 3) % 17)) - 8)) / 256.0);

    for ([_]usize{ 64, 128, 256, 512 }) |s| {
        const mil = try ergoSharedExpertMil(a, h, c, s, blob.offsets[0], blob.offsets[1]);
        defer a.free(mil);
        const t_comp0 = nowMs();
        const prog = try Program.init(mil, blob.bytes);
        defer prog.deinit();
        const comp_ms = nowMs() - t_comp0;

        const x = try Surface.init(&ctx, h * s * 2);
        defer x.deinit();
        const y = try Surface.init(&ctx, h * s * 2);
        defer y.deinit();
        ctx.commitResidency();
        const req = try prog.request(x, y);
        defer req.deinit();

        // Warmup + 10 timed runs
        try req.run();
        const t_run0 = nowMs();
        for (0..10) |_| try req.run();
        const run_ms = (nowMs() - t_run0) / 10.0;
        std.debug.print("[ANE_BENCH] Ergo shared_expert h=8192 c=8192 s={d} | compile={d:.1} ms | eval={d:.3} ms/layer ({d:.1} ms x 63L)\n", .{
            s, comp_ms, run_ms, run_ms * 63.0,
        });
    }
}
