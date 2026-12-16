//! DeepSeek V4.1 release FP8 dense prompt rows: M5+ NAX 64x64 tiles or M1-M4 32x32 simdgroup MMA tiles.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .f32 };

const Args = extern struct { K: u32, N: u32, R: u32 };

/// Legacy M1-M4 row tile (32) and M5+ NAX row/col tile (64); threadgroups always launch 128 threads.
pub const row_tile = 32;
pub const nax_tile = 64;
pub const threads = 128;

/// Whether this GPU runs the Metal 4 NAX BF16xBF16->FP32 path (M5+ on macOS 26+).
pub fn useUnits(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub const Pipelines = struct {
    f32: mtl.Pipeline,
    bf16: mtl.Pipeline,
    x_to_fp16: ?mtl.Pipeline = null,
    w_to_fp16: ?mtl.Pipeline = null,
    fp16_f32: ?mtl.Pipeline = null,
    fp16_bf16: ?mtl.Pipeline = null,
    quant_i8: ?mtl.Pipeline = null,
    w_to_i8: ?mtl.Pipeline = null,
    i8_f32: ?mtl.Pipeline = null,
    i8_bf16: ?mtl.Pipeline = null,
    units: bool = false,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.fp8_mma);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const env_allow = blk: {
            const raw = std.c.getenv("TF_DSV41_FP8_NAX") orelse break :blk true;
            const s = std.mem.span(raw);
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
        };
        const qualified = std.mem.indexOf(u8, text, "#define TF_DSV41_NAX_QUALIFIED 1") != null;
        const units = env_allow and qualified and useUnits(device) and std.mem.indexOf(u8, text, "#define TF_SIMD_FRAGS") == null;
        var buf: [32768]u8 = undefined;
        const src: []const u8 = if (units) text else blk: {
            const prefix = "#define TF_SIMD_FRAGS 1\n";
            if (prefix.len + text.len <= buf.len) {
                @memcpy(buf[0..prefix.len], prefix);
                @memcpy(buf[prefix.len..][0..text.len], text);
                break :blk buf[0 .. prefix.len + text.len];
            }
            const alloc = try std.heap.page_allocator.alloc(u8, prefix.len + text.len);
            @memcpy(alloc[0..prefix.len], prefix);
            @memcpy(alloc[prefix.len..], text);
            break :blk alloc;
        };
        defer if (!units and src.ptr != &buf) std.heap.page_allocator.free(src);
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return .{
            .f32 = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_f32", false),
            .bf16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_bf16", false),
            .x_to_fp16 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_x_to_fp16", false) catch null) else null,
            .w_to_fp16 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_w_to_fp16", false) catch null) else null,
            .fp16_f32 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_fp16_direct_f32", false) catch null) else null,
            .fp16_bf16 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_fp16_direct_bf16", false) catch null) else null,
            .quant_i8 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_quant_i8", false) catch null) else null,
            .w_to_i8 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_w_to_i8", false) catch null) else null,
            .i8_f32 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_i8_f32", false) catch null) else null,
            .i8_bf16 = if (units) (mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_i8_bf16", false) catch null) else null,
            .units = units,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.f32.deinit();
        p.bf16.deinit();
        if (p.x_to_fp16) |x| x.deinit();
        if (p.w_to_fp16) |x| x.deinit();
        if (p.fp16_f32) |x| x.deinit();
        if (p.fp16_bf16) |x| x.deinit();
        if (p.quant_i8) |x| x.deinit();
        if (p.w_to_i8) |x| x.deinit();
        if (p.i8_f32) |x| x.deinit();
        if (p.i8_bf16) |x| x.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.k == 0 or c.k % 32 != 0 or c.n == 0 or c.n % 32 != 0) return error.BadFp8Shape;
}

/// X [rows][K] bf16, W [N][K] E4M3, S [N/32][K/32] E8M0, Y [rows][N]; each output depends only on its own row and K.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call) !void {
    try check(c);
    const args = Args{ .K = c.k, .N = c.n, .R = c.rows };
    e.setPipeline(if (c.out == .f32) p.f32 else p.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args, 4);
    const gx = if (p.units) (c.n + nax_tile - 1) / nax_tile else c.n / 32;
    const gy = if (p.units) (c.rows + nax_tile - 1) / nax_tile else (c.rows + row_tile - 1) / row_tile;
    e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(threads, 1, 1));
}

/// Max dense weight scratch bytes (`80 MiB` fits up to 41.9M elements in half = wq_b/wo_b/shared, or 80M in int8).
pub const w_tmp_bytes: usize = 88 * 1024 * 1024;

/// Optimized BF16/FP16 NAX dense FP8 projection: on-the-fly zero-DRAM-write `encode` (64x64x32 swizzled NAX, 137ms out vs 192ms w_to_fp16!).
pub fn encodeFast(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, xh: Ref, wh: Ref, c: Call) !void {
    _ = xh;
    _ = wh;
    return encode(p, e, x, w, s, y, c);
}

/// Opt-in 512-byte TG-SRAM per-256 INT8xINT8->INT32 NAX dense FP8 projection using scratch `xi8`/`xsc` and `w_tmp`; falls back to `encodeFast`.
pub fn encodeInt8(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, xi8: Ref, xsc: Ref, w_tmp: Ref, c: Call) !void {
    try check(c);
    const pipe = if (c.out == .f32) p.i8_f32 else p.i8_bf16;
    const wi8_bytes = std.mem.alignForward(usize, @as(usize, c.n) * c.k, 256);
    const wsc_bytes = @as(usize, c.n) * (c.k / 256) * 4;
    if (pipe != null and p.quant_i8 != null and p.w_to_i8 != null and p.units and (c.k % 256) == 0 and (c.rows % 64) == 0 and (c.n % 64) == 0 and c.rows >= 64 and wi8_bytes + wsc_bytes <= w_tmp_bytes) {
        const wsc: Ref = .{ .buf = w_tmp.buf, .off = w_tmp.off + wi8_bytes };
        e.setPipeline(p.quant_i8.?);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(xi8.buf, xi8.off, 1);
        e.setBuffer(xsc.buf, xsc.off, 2);
        e.setValue([2]u32{ c.k, c.rows }, 3);
        e.dispatchGroups(mtl.Size.of(c.k / 256, c.rows, 1), mtl.Size.of(32, 1, 1));

        e.setPipeline(p.w_to_i8.?);
        e.setBuffer(w.buf, w.off, 0);
        e.setBuffer(s.buf, s.off, 1);
        e.setBuffer(w_tmp.buf, w_tmp.off, 2);
        e.setBuffer(wsc.buf, wsc.off, 3);
        e.setValue([2]u32{ c.k, c.n }, 4);
        e.dispatchGroups(mtl.Size.of(c.k / 256, c.n, 1), mtl.Size.of(32, 1, 1));

        const args = Args{ .K = c.k, .N = c.n, .R = c.rows };
        e.setPipeline(pipe.?);
        e.setBuffer(xi8.buf, xi8.off, 0);
        e.setBuffer(xsc.buf, xsc.off, 1);
        e.setBuffer(w_tmp.buf, w_tmp.off, 2);
        e.setBuffer(wsc.buf, wsc.off, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of((c.n + nax_tile - 1) / nax_tile, (c.rows + nax_tile - 1) / nax_tile, 1), mtl.Size.of(threads, 1, 1));
        return;
    }
    return encodeFast(p, e, x, w, s, y, xi8, w_tmp, c);
}
