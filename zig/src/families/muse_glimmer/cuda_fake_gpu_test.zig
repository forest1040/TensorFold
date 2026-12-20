//! Host fake CUDA driver executing exact Muse-Glimmer `tf_mg_*` kernels on host buffers for E2E tests.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const ref = @import("cuda_ref.zig");
const lt_mod = @import("cuda_fake_lt_test.zig");

const Dtype = cfg_mod.Dtype;

pub const Faults = struct {
    disable_embed_norm: bool = false,
    disable_qk_norm: bool = false,
    force_centered_final: bool = false,
    disable_attn_gate: bool = false,
    inject_nan_logit: bool = false,
};

const FnId = enum(usize) {
    embed_lookup = 1,
    rmsnorm = 2,
    post_norm_residual = 3,
    rope_neox_kv_write = 4,
    attn_gate_sigmoid = 5,
    swiglu = 6,
    logit_softcap = 7,
    argmax_f32 = 8,
    gqa_decode_gated = 9,
    gqa_decode_splitk_partial = 10,
    gqa_decode_splitk_reduce = 11,
    gqa_prefill_gated = 12,
};

pub const FakeGpu = struct {
    gpa: std.mem.Allocator,
    drv: cuda.Driver,
    cublas: *lt_mod.FakeCublas,
    allocs: std.AutoHashMapUnmanaged(u64, []align(16) u8) = .empty,
    next_id: usize = 1,
    live_streams: usize = 0,
    live_mods: usize = 0,
    launch_count: usize = 0,
    splitk_partial_launches: usize = 0,
    splitk_reduce_launches: usize = 0,
    prefill_gated_launches: usize = 0,
    decode_gated_launches: usize = 0,
    sm_count: c_int = 0,
    faults: Faults = .{},

    var active: ?*FakeGpu = null;

    pub fn init(gpa: std.mem.Allocator) !*FakeGpu {
        const cublas = try lt_mod.FakeCublas.init(gpa);
        errdefer cublas.deinit();
        const g = try gpa.create(FakeGpu);
        g.* = .{ .gpa = gpa, .drv = undefined, .cublas = cublas };
        g.drv.func_name = null;
        g.drv.api.cuMemAlloc_v2 = cuMemAlloc;
        g.drv.api.cuMemFree_v2 = cuMemFree;
        g.drv.api.cuMemcpyHtoD_v2 = cuMemcpyHtoD;
        g.drv.api.cuMemcpyHtoDAsync_v2 = cuMemcpyHtoDAsync;
        g.drv.api.cuMemcpyDtoH_v2 = cuMemcpyDtoH;
        g.drv.api.cuMemcpyDtoHAsync_v2 = cuMemcpyDtoHAsync;
        g.drv.api.cuMemcpyDtoD_v2 = cuMemcpyDtoD;
        g.drv.api.cuMemcpyDtoDAsync_v2 = cuMemcpyDtoDAsync;
        g.drv.api.cuMemsetD8_v2 = cuMemsetD8;
        g.drv.api.cuMemsetD8Async = cuMemsetD8Async;
        g.drv.api.cuStreamCreate = cuStreamCreate;
        g.drv.api.cuStreamDestroy_v2 = cuStreamDestroy;
        g.drv.api.cuStreamSynchronize = cuStreamSync;
        g.drv.api.cuStreamQuery = cuStreamQuery;
        g.drv.api.cuCtxSynchronize = cuCtxSync;
        g.drv.api.cuCtxGetDevice = cuCtxGetDevice;
        g.drv.api.cuDeviceGetAttribute = cuDeviceGetAttribute;
        g.drv.api.cuModuleLoadData = cuModuleLoadData;
        g.drv.api.cuModuleUnload = cuModuleUnload;
        g.drv.api.cuModuleGetFunction = cuModuleGetFunction;
        g.drv.api.cuLaunchKernel = cuLaunchKernel;
        g.drv.api.cuGetErrorName = cuGetErrorName;
        g.drv.api.cuGetErrorString = cuGetErrorString;
        active = g;
        return g;
    }

    pub fn deinit(g: *FakeGpu) void {
        cuda.download_stage.closeDriver(&g.drv);
        var it = g.allocs.valueIterator();
        while (it.next()) |slice| g.gpa.free(slice.*);
        g.allocs.deinit(g.gpa);
        g.cublas.deinit();
        if (active == g) active = null;
        g.gpa.destroy(g);
    }

    pub fn lt(g: *FakeGpu) *const cuda.cublaslt.Library {
        return &g.cublas.lib;
    }

    pub fn gemmCount(g: *const FakeGpu) usize {
        return g.cublas.gemm_count;
    }

    pub fn expectClean(g: *const FakeGpu) !void {
        try std.testing.expectEqual(@as(usize, 0), g.allocs.count());
        try std.testing.expectEqual(@as(usize, 0), g.live_streams);
        try std.testing.expectEqual(@as(usize, 0), g.live_mods);
        try g.cublas.expectClean();
    }

    fn ptrAs(comptime T: type, addr: u64) [*]T {
        return @ptrFromInt(@as(usize, @intCast(addr)));
    }

    fn constPtrAs(comptime T: type, addr: u64) [*]const T {
        return @ptrFromInt(@as(usize, @intCast(addr)));
    }

    fn argVal(comptime T: type, params: [*]?*anyopaque, idx: usize) T {
        const p: *const T = @ptrCast(@alignCast(params[idx].?));
        return p.*;
    }

    fn cuMemAlloc(out: *cuda.abi.DevicePtr, bytes: usize) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        const buf = g.gpa.alignedAlloc(u8, .@"16", @max(bytes, 16)) catch return 2;
        const addr: u64 = @intFromPtr(buf.ptr);
        g.allocs.put(g.gpa, addr, buf) catch {
            g.gpa.free(buf);
            return 2;
        };
        out.* = addr;
        return 0;
    }

    fn cuMemFree(ptr: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        if (g.allocs.fetchRemove(ptr)) |kv| {
            g.gpa.free(kv.value);
            return 0;
        }
        return 1;
    }

    fn cuMemcpyHtoD(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
        if (n == 0) return 0;
        @memcpy(ptrAs(u8, dst)[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }

    fn cuMemcpyHtoDAsync(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemcpyHtoD(dst, src, n);
    }

    fn cuMemcpyDtoH(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
        if (n == 0) return 0;
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], constPtrAs(u8, src)[0..n]);
        return 0;
    }

    fn cuMemcpyDtoHAsync(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemcpyDtoH(dst, src, n);
    }

    fn cuMemcpyDtoD(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
        if (n == 0) return 0;
        @memcpy(ptrAs(u8, dst)[0..n], constPtrAs(u8, src)[0..n]);
        return 0;
    }

    fn cuMemcpyDtoDAsync(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemcpyDtoD(dst, src, n);
    }

    fn cuMemsetD8(dst: cuda.abi.DevicePtr, val: u8, n: usize) callconv(.c) cuda.abi.Result {
        if (n > 0) @memset(ptrAs(u8, dst)[0..n], val);
        return 0;
    }

    fn cuMemsetD8Async(dst: cuda.abi.DevicePtr, val: u8, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemsetD8(dst, val, n);
    }

    fn cuStreamCreate(out: *cuda.abi.Stream, _: c_uint) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        g.live_streams += 1;
        g.next_id += 1;
        out.* = @ptrFromInt(0x3000 + g.next_id);
        return 0;
    }

    fn cuStreamDestroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        g.live_streams -= 1;
        return 0;
    }

    fn cuStreamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn cuStreamQuery(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn cuCtxSync() callconv(.c) cuda.abi.Result {
        return 0;
    }

    fn cuCtxGetDevice(dev: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        dev.* = 0;
        return 0;
    }

    fn cuDeviceGetAttribute(out: *c_int, attr: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        out.* = if (attr == .multiprocessor_count) g.sm_count else 0;
        return 0;
    }

    fn cuModuleLoadData(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        g.live_mods += 1;
        g.next_id += 1;
        out.* = @ptrFromInt(0x1000 + g.next_id);
        return 0;
    }

    fn cuModuleUnload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        g.live_mods -= 1;
        return 0;
    }

    fn cuModuleGetFunction(out: *cuda.abi.Function, _: cuda.abi.Module, cname: [*:0]const u8) callconv(.c) cuda.abi.Result {
        const name = std.mem.span(cname);
        const id: FnId = if (std.mem.eql(u8, name, "tf_mg_embed_lookup"))
            .embed_lookup
        else if (std.mem.eql(u8, name, "tf_mg_rmsnorm"))
            .rmsnorm
        else if (std.mem.eql(u8, name, "tf_mg_post_norm_residual"))
            .post_norm_residual
        else if (std.mem.eql(u8, name, "tf_mg_rope_neox_kv_write"))
            .rope_neox_kv_write
        else if (std.mem.eql(u8, name, "tf_mg_attn_gate_sigmoid"))
            .attn_gate_sigmoid
        else if (std.mem.eql(u8, name, "tf_mg_swiglu"))
            .swiglu
        else if (std.mem.eql(u8, name, "tf_mg_logit_softcap"))
            .logit_softcap
        else if (std.mem.eql(u8, name, "tf_mg_argmax_f32"))
            .argmax_f32
        else if (std.mem.eql(u8, name, "tf_mg_gqa_decode_gated"))
            .gqa_decode_gated
        else if (std.mem.eql(u8, name, "tf_mg_gqa_decode_splitk_partial"))
            .gqa_decode_splitk_partial
        else if (std.mem.eql(u8, name, "tf_mg_gqa_decode_splitk_reduce"))
            .gqa_decode_splitk_reduce
        else if (std.mem.eql(u8, name, "tf_mg_gqa_prefill_gated"))
            .gqa_prefill_gated
        else
            return 500;
        out.* = @ptrFromInt(@backingInt(id));
        return 0;
    }

    fn cuGetErrorName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "FAKE_CUDA_ERR";
        return 0;
    }

    fn cuGetErrorString(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "fake cuda error";
        return 0;
    }

    fn cuLaunchKernel(
        func: cuda.abi.Function,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: cuda.abi.Stream,
        raw_params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        const p = raw_params orelse return 1;
        g.launch_count += 1;
        const id: FnId = @fromBackingInt(@intCast(@intFromPtr(func)));
        switch (id) {
            .embed_lookup => execEmbed(g, gx, p),
            .rmsnorm => execRmsNorm(gx, p),
            .post_norm_residual => execPostNorm(g, gx, p),
            .rope_neox_kv_write => execRopeKv(g, gx, p),
            .attn_gate_sigmoid => {
                const n: usize = @intCast(argVal(i64, p, 3));
                const dt: Dtype = if (argVal(i32, p, 4) != 0) .fp16 else .bf16;
                ref.attnGateSigmoid(constPtrAs(u16, argVal(u64, p, 0))[0..n], constPtrAs(u16, argVal(u64, p, 1))[0..n], ptrAs(u16, argVal(u64, p, 2))[0..n], dt);
            },
            .swiglu => {
                const n: usize = @intCast(argVal(i64, p, 3));
                const dt: Dtype = if (argVal(i32, p, 4) != 0) .fp16 else .bf16;
                ref.swiglu(constPtrAs(u16, argVal(u64, p, 0))[0..n], constPtrAs(u16, argVal(u64, p, 1))[0..n], ptrAs(u16, argVal(u64, p, 2))[0..n], dt);
            },
            .logit_softcap => {
                const logits = ptrAs(f32, argVal(u64, p, 0));
                const n: usize = @intCast(argVal(i64, p, 1));
                ref.logitSoftcap(logits[0..n], argVal(f32, p, 2), argVal(f32, p, 3));
                if (g.faults.inject_nan_logit and n > 0) logits[0] = std.math.nan(f32);
            },
            .argmax_f32 => {
                const logits = constPtrAs(f32, argVal(u64, p, 0));
                const out_tok = ptrAs(u32, argVal(u64, p, 1));
                const out_nf = ptrAs(u32, argVal(u64, p, 2));
                const vocab: usize = @intCast(argVal(i32, p, 3));
                for (0..gx) |r| {
                    const pick = ref.argmaxF32(logits[r * vocab ..][0..vocab]);
                    out_tok[r] = pick.token;
                    out_nf[r] = pick.nonfinite;
                }
            },
            .gqa_decode_gated => {
                g.decode_gated_launches += 1;
                execGqa(g, gy, p);
            },
            .gqa_decode_splitk_partial => {
                g.splitk_partial_launches += 1;
                execGqaSplitkPartial(gx, gy, gz, p);
            },
            .gqa_decode_splitk_reduce => {
                g.splitk_reduce_launches += 1;
                execGqaSplitkReduce(g, gx, gy, p);
            },
            .gqa_prefill_gated => {
                g.prefill_gated_launches += 1;
                execGqaPrefill(g, p);
            },
        }
        return 0;
    }

    fn execEmbed(g: *const FakeGpu, rows: usize, p: [*]?*anyopaque) void {
        const table = constPtrAs(u16, argVal(u64, p, 0));
        const ids = constPtrAs(u32, argVal(u64, p, 1));
        const out = ptrAs(f32, argVal(u64, p, 2));
        const hidden: usize = @intCast(argVal(i32, p, 3));
        const vocab: usize = @intCast(argVal(i32, p, 4));
        const eps = argVal(f32, p, 5);
        const dt: Dtype = if (argVal(i32, p, 6) != 0) .fp16 else .bf16;
        if (g.faults.disable_embed_norm) {
            for (0..rows) |r| {
                const tok = ids[r];
                for (0..hidden) |d| out[r * hidden + d] = if (tok < vocab) ref.load16(table[@as(usize, tok) * hidden + d], dt) else 0.0;
            }
        } else {
            ref.embedLookup(table[0 .. vocab * hidden], ids[0..rows], out[0 .. rows * hidden], hidden, eps, dt);
        }
    }

    fn execRmsNorm(rows: usize, p: [*]?*anyopaque) void {
        const x_addr = argVal(u64, p, 0);
        const x_f32 = argVal(i32, p, 1) != 0;
        const w = constPtrAs(u16, argVal(u64, p, 2));
        const out = ptrAs(u16, argVal(u64, p, 3));
        const hidden: usize = @intCast(argVal(i32, p, 4));
        const eps = argVal(f32, p, 5);
        const centered = argVal(i32, p, 6) != 0;
        const dt: Dtype = if (argVal(i32, p, 7) != 0) .fp16 else .bf16;
        for (0..rows) |r| {
            if (x_f32) {
                ref.rmsNormF32(constPtrAs(f32, x_addr)[r * hidden ..][0..hidden], w[0..hidden], out[r * hidden ..][0..hidden], eps, centered, dt);
            } else {
                ref.rmsNorm16(constPtrAs(u16, x_addr)[r * hidden ..][0..hidden], w[0..hidden], out[r * hidden ..][0..hidden], eps, centered, dt);
            }
        }
    }

    fn execPostNorm(g: *const FakeGpu, rows: usize, p: [*]?*anyopaque) void {
        const res = ptrAs(f32, argVal(u64, p, 0));
        const sub = constPtrAs(u16, argVal(u64, p, 1));
        const pw = constPtrAs(u16, argVal(u64, p, 2));
        const nw_addr = argVal(u64, p, 3);
        const no_addr = argVal(u64, p, 4);
        const hidden: usize = @intCast(argVal(i32, p, 5));
        const post_eps = argVal(f32, p, 6);
        const next_eps = argVal(f32, p, 7);
        var next_centered = argVal(i32, p, 8) != 0;
        if (g.faults.force_centered_final and !next_centered) next_centered = true;
        const dt: Dtype = if (argVal(i32, p, 9) != 0) .fp16 else .bf16;
        for (0..rows) |r| {
            const nw: ?[]const u16 = if (nw_addr != 0) constPtrAs(u16, nw_addr)[0..hidden] else null;
            const no: ?[]u16 = if (no_addr != 0) ptrAs(u16, no_addr)[r * hidden ..][0..hidden] else null;
            ref.postNormResidual(res[r * hidden ..][0..hidden], sub[r * hidden ..][0..hidden], pw[0..hidden], nw, no, post_eps, next_eps, next_centered, dt);
        }
    }

    fn execRopeKv(g: *const FakeGpu, rows: usize, p: [*]?*anyopaque) void {
        const q = ptrAs(u16, argVal(u64, p, 0));
        const k = constPtrAs(u16, argVal(u64, p, 1));
        const v = constPtrAs(u16, argVal(u64, p, 2));
        const kc = ptrAs(u16, argVal(u64, p, 3));
        const vc = ptrAs(u16, argVal(u64, p, 4));
        const pos = constPtrAs(i64, argVal(u64, p, 5));
        const qh: usize = @intCast(argVal(i32, p, 6));
        const kvh: usize = @intCast(argVal(i32, p, 7));
        const hd: usize = @intCast(argVal(i32, p, 8));
        const kv_slots: u64 = @intCast(argVal(i64, p, 9));
        const ring_win: usize = @intCast(argVal(i32, p, 10));
        const theta = argVal(f64, p, 11);
        const qk_scale = argVal(f32, p, 12);
        const eps = argVal(f32, p, 13);
        const dt: Dtype = if (argVal(i32, p, 14) != 0) .fp16 else .bf16;
        const q_row = qh * hd;
        const kv_row = kvh * hd;
        const kv_total: usize = @intCast(kv_slots * @as(u64, kv_row));
        for (0..rows) |r| {
            if (g.faults.disable_qk_norm) {
                if (pos[r] >= 0 and kv_slots > 0) {
                    const up: u64 = @intCast(pos[r]);
                    const sl: usize = @intCast(if (ring_win > 0) up % kv_slots else up);
                    if (sl < kv_slots) {
                        @memcpy(kc[sl * kv_row ..][0..kv_row], k[r * kv_row ..][0..kv_row]);
                        @memcpy(vc[sl * kv_row ..][0..kv_row], v[r * kv_row ..][0..kv_row]);
                    }
                }
            } else {
                ref.ropeNeoxKvWriteRing(q[r * q_row ..][0..q_row], k[r * kv_row ..][0..kv_row], v[r * kv_row ..][0..kv_row], kc[0..kv_total], vc[0..kv_total], pos[r], qh, kvh, hd, kv_slots, ring_win, theta, qk_scale, eps, dt);
            }
        }
    }

    fn execGqa(g: *const FakeGpu, rows: usize, p: [*]?*anyopaque) void {
        const q = constPtrAs(u16, argVal(u64, p, 0));
        const kc = constPtrAs(u16, argVal(u64, p, 1));
        const vc = constPtrAs(u16, argVal(u64, p, 2));
        const gate_addr = argVal(u64, p, 3);
        const out = ptrAs(u16, argVal(u64, p, 4));
        const pos = constPtrAs(i64, argVal(u64, p, 5));
        const qh: usize = @intCast(argVal(i32, p, 6));
        const kvh: usize = @intCast(argVal(i32, p, 7));
        const kv_slots: u64 = @intCast(argVal(i64, p, 8));
        const ring_win: usize = @intCast(argVal(i32, p, 9));
        const sm_scale = argVal(f32, p, 10);
        const dt: Dtype = if (argVal(i32, p, 11) != 0) .fp16 else .bf16;
        const hd: usize = 128;
        const q_row = qh * hd;
        const kv_row = kvh * hd;
        const kv_total: usize = @intCast(kv_slots * @as(u64, kv_row));
        for (0..rows) |r| {
            const gate_opt: ?[]const u16 = if (gate_addr != 0 and !g.faults.disable_attn_gate)
                constPtrAs(u16, gate_addr)[r * q_row ..][0..q_row]
            else
                null;
            ref.gqaDecodeGatedRing(q[r * q_row ..][0..q_row], kc[0..kv_total], vc[0..kv_total], gate_opt, out[r * q_row ..][0..q_row], pos[r], qh, kvh, hd, kv_slots, ring_win, sm_scale, dt);
        }
    }

    fn execGqaSplitkPartial(gx: c_uint, gy: c_uint, gz: c_uint, p: [*]?*anyopaque) void {
        const q = constPtrAs(u16, argVal(u64, p, 0));
        const kc = constPtrAs(u16, argVal(u64, p, 1));
        const vc = constPtrAs(u16, argVal(u64, p, 2));
        const p_acc = ptrAs(f32, argVal(u64, p, 3));
        const p_max = ptrAs(f32, argVal(u64, p, 4));
        const p_sum = ptrAs(f32, argVal(u64, p, 5));
        const pos_arr = constPtrAs(i64, argVal(u64, p, 6));
        const qh: usize = @intCast(argVal(i32, p, 7));
        const kvh: usize = @intCast(argVal(i32, p, 8));
        const kv_slots: u64 = @intCast(argVal(i64, p, 9));
        const ring_win: usize = @intCast(argVal(i32, p, 10));
        const sm_scale = argVal(f32, p, 11);
        const dt: Dtype = if (argVal(i32, p, 12) != 0) .fp16 else .bf16;
        const splits: usize = @intCast(argVal(i32, p, 13));
        const hd: usize = 128;
        const bc: i64 = 16;
        std.debug.assert(gx == kvh and gy == splits);
        const rows: usize = @intCast(gz);
        const group = qh / kvh;
        const kv_stride = kvh * hd;
        for (0..rows) |row| {
            const pos = pos_arr[row];
            const start: i64 = if (pos >= 0 and kv_slots > 0) (if (ring_win > 0 and pos >= ring_win) pos - @as(i64, @intCast(ring_win)) + 1 else 0) else 1;
            const end_inc: i64 = if (pos >= 0 and kv_slots > 0) @min(pos, @as(i64, @intCast(kv_slots)) - 1) else 0;
            const total_len: i64 = end_inc - start + 1;
            for (0..splits) |sp| {
                var s0: i64 = 0;
                var s1: i64 = 0;
                if (total_len > 0) {
                    const tiles = @divTrunc(total_len + bc - 1, bc);
                    const tps = @divTrunc(tiles + @as(i64, @intCast(splits)) - 1, @as(i64, @intCast(splits)));
                    s0 = @as(i64, @intCast(sp)) * tps * bc;
                    s1 = @min(s0 + tps * bc, total_len);
                }
                for (0..qh) |q_head| {
                    const ms_idx = (row * qh + q_head) * splits + sp;
                    if (s0 >= s1) {
                        p_max[ms_idx] = -std.math.inf(f32);
                        p_sum[ms_idx] = 0.0;
                        continue;
                    }
                    const kv_head = q_head / group;
                    const q_base = (row * qh + q_head) * hd;
                    var rmax: f32 = -std.math.inf(f32);
                    var rsum: f32 = 0.0;
                    var acc: [128]f32 = @splat(0.0);
                    var rel = s0;
                    while (rel < s1) : (rel += 1) {
                        const t = start + rel;
                        const slot: usize = @intCast(if (ring_win > 0) @mod(t, @as(i64, @intCast(kv_slots))) else t);
                        const kv_base = slot * kv_stride + kv_head * hd;
                        var dot: f32 = 0.0;
                        for (0..hd) |d| {
                            dot = @mulAdd(f32, ref.load16(q[q_base + d], dt), ref.load16(kc[kv_base + d], dt), dot);
                        }
                        const sc = dot * sm_scale;
                        const nm = @max(rmax, sc);
                        const alpha = if (rsum > 0.0) ref.tfExp(rmax - nm) else 0.0;
                        const w = ref.tfExp(sc - nm);
                        rsum = @mulAdd(f32, rsum, alpha, w);
                        rmax = nm;
                        for (0..hd) |d| {
                            acc[d] = @mulAdd(f32, acc[d], alpha, w * ref.load16(vc[kv_base + d], dt));
                        }
                    }
                    p_max[ms_idx] = rmax;
                    p_sum[ms_idx] = rsum;
                    @memcpy(p_acc[ms_idx * hd ..][0..hd], &acc);
                }
            }
        }
    }

    fn execGqaSplitkReduce(g: *const FakeGpu, gx: c_uint, gy: c_uint, p: [*]?*anyopaque) void {
        const p_acc = constPtrAs(f32, argVal(u64, p, 0));
        const p_max = constPtrAs(f32, argVal(u64, p, 1));
        const p_sum = constPtrAs(f32, argVal(u64, p, 2));
        const gate_addr = argVal(u64, p, 3);
        const out = ptrAs(u16, argVal(u64, p, 4));
        const pos_arr = constPtrAs(i64, argVal(u64, p, 5));
        const qh: usize = @intCast(argVal(i32, p, 6));
        const kv_slots: u64 = @intCast(argVal(i64, p, 8));
        const splits: usize = @intCast(argVal(i32, p, 10));
        const dt: Dtype = if (argVal(i32, p, 11) != 0) .fp16 else .bf16;
        const hd: usize = 128;
        std.debug.assert(gx == qh);
        const rows: usize = @intCast(gy);
        for (0..rows) |row| {
            const pos = pos_arr[row];
            for (0..qh) |q_head| {
                const q_base = (row * qh + q_head) * hd;
                if (pos < 0 or kv_slots == 0) {
                    @memset(out[q_base..][0..hd], 0);
                    continue;
                }
                const ms_base = (row * qh + q_head) * splits;
                var gmax: f32 = -std.math.inf(f32);
                for (0..splits) |s| {
                    if (p_sum[ms_base + s] > 0.0) gmax = @max(gmax, p_max[ms_base + s]);
                }
                var gsum: f32 = 0.0;
                var gacc: [128]f32 = @splat(0.0);
                if (gmax > -std.math.inf(f32)) {
                    for (0..splits) |s| {
                        const ps = p_sum[ms_base + s];
                        if (ps > 0.0) {
                            const alpha = ref.tfExp(p_max[ms_base + s] - gmax);
                            gsum = @mulAdd(f32, ps, alpha, gsum);
                            for (0..hd) |d| {
                                gacc[d] = @mulAdd(f32, p_acc[(ms_base + s) * hd + d], alpha, gacc[d]);
                            }
                        }
                    }
                }
                const inv: f32 = if (gsum > 0.0) 1.0 / gsum else 0.0;
                const use_gate = (gate_addr != 0 and !g.faults.disable_attn_gate);
                for (0..hd) |d| {
                    const att = gacc[d] * inv;
                    const gv = if (use_gate) ref.tfSigmoid(ref.load16(constPtrAs(u16, gate_addr)[q_base + d], dt)) else 1.0;
                    out[q_base + d] = ref.store16(att * gv, dt);
                }
            }
        }
    }

    fn execGqaPrefill(g: *const FakeGpu, p: [*]?*anyopaque) void {
        const q = constPtrAs(u16, argVal(u64, p, 0));
        const kc = constPtrAs(u16, argVal(u64, p, 1));
        const vc = constPtrAs(u16, argVal(u64, p, 2));
        const gate_addr = argVal(u64, p, 3);
        const out = ptrAs(u16, argVal(u64, p, 4));
        const pos = constPtrAs(i64, argVal(u64, p, 5));
        const rows: usize = @intCast(argVal(i32, p, 6));
        const qh: usize = @intCast(argVal(i32, p, 7));
        const kvh: usize = @intCast(argVal(i32, p, 8));
        const kv_slots: u64 = @intCast(argVal(i64, p, 9));
        const ring_win: usize = @intCast(argVal(i32, p, 10));
        const sm_scale = argVal(f32, p, 11);
        const dt: Dtype = if (argVal(i32, p, 12) != 0) .fp16 else .bf16;
        const hd: usize = 128;
        const q_row = qh * hd;
        const kv_row = kvh * hd;
        const kv_total: usize = @intCast(kv_slots * @as(u64, kv_row));
        for (0..rows) |r| {
            const gate_opt: ?[]const u16 = if (gate_addr != 0 and !g.faults.disable_attn_gate)
                constPtrAs(u16, gate_addr)[r * q_row ..][0..q_row]
            else
                null;
            ref.gqaDecodeGatedRing(q[r * q_row ..][0..q_row], kc[0..kv_total], vc[0..kv_total], gate_opt, out[r * q_row ..][0..q_row], pos[r], qh, kvh, hd, kv_slots, ring_win, sm_scale, dt);
        }
    }
};
