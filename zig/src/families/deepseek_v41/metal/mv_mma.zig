//! DeepSeek V4.1 prompt matvecs on simdgroup MMA: bit-equal to mv.zig at >= 16 rows and K >= 32.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .f32 };

const Args = extern struct { k: u32, n: u32, rows: u32 };

pub const row_tile = 16;
pub const col_tile = 16;
pub const threads = 128;

pub const names = [2][:0]const u8{ "tf_dsv41_mv_mma_f32", "tf_dsv41_mv_mma_bf16" };

pub const Pipelines = struct {
    f32: mtl.Pipeline,
    bf16: mtl.Pipeline,
    /// M5 Metal 4.1 NAX BF16xBF16->FP32 GEMM [bm: 16, 32, 64][out: f32, bf16]
    nax: ?[3][2]mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.mv_mma);
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const f32_pipe = try mtl.Pipeline.init(device, lib, names[0], false);
        errdefer f32_pipe.deinit();
        const bf16_pipe = try mtl.Pipeline.init(device, lib, names[1], false);
        errdefer bf16_pipe.deinit();
        var nax: ?[3][2]mtl.Pipeline = null;
        const allow_nax: bool = blk: {
            const raw = std.c.getenv("TF_DSV41_MV_NAX") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
        };
        if (allow_nax and device.tensorUnits()) {
            const nax_names = [3][2][:0]const u8{
                .{ "tf_dsv41_mv_nax_r16_f32", "tf_dsv41_mv_nax_r16_bf16" },
                .{ "tf_dsv41_mv_nax_r32_f32", "tf_dsv41_mv_nax_r32_bf16" },
                .{ "tf_dsv41_mv_nax_r64_f32", "tf_dsv41_mv_nax_r64_bf16" },
            };
            var loaded: [3][2]mtl.Pipeline = undefined;
            var ok = true;
            var cnt: usize = 0;
            outer: for (0..3) |bi| {
                for (0..2) |oi| {
                    if (mtl.Pipeline.init(device, lib, nax_names[bi][oi], false)) |pl| {
                        loaded[bi][oi] = pl;
                        cnt += 1;
                    } else |_| {
                        ok = false;
                        break :outer;
                    }
                }
            }
            if (ok) {
                nax = loaded;
            } else {
                for (0..cnt) |i| loaded[i / 2][i % 2].deinit();
            }
        }
        return .{
            .f32 = f32_pipe,
            .bf16 = bf16_pipe,
            .nax = nax,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.f32.deinit();
        p.bf16.deinit();
        if (p.nax) |nx| for (nx) |row| for (row) |x| x.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.k == 0 or c.n == 0) return error.BadMvMmaShape;
}

/// Whether Metal 4.1 NAX BF16 GEMM handles this call (K % 32 == 0, N % 64 == 0, rows >= 5).
pub fn takesNax(p: *const Pipelines, c: Call) bool {
    return p.nax != null and c.rows >= 5 and c.k >= 32 and (c.k % 32) == 0 and c.n >= 64 and (c.n % 64) == 0;
}

/// x [rows][k] bf16, w [n][k] bf16, y [rows][n]; uses Metal 4.1 NAX on M5+ when eligible, else simdgroup MMA.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, c: Call) !void {
    try check(c);
    if (takesNax(p, c)) {
        const bi: usize = if (c.rows <= 16) 0 else if (c.rows <= 32) 1 else 2;
        const bm: u32 = if (bi == 0) 16 else if (bi == 1) 32 else 64;
        e.setPipeline(p.nax.?[bi][@backingInt(c.out)]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(Args{ .k = c.k, .n = c.n, .rows = c.rows }, 3);
        e.dispatchGroups(mtl.Size.of((c.n + 63) / 64, (c.rows + bm - 1) / bm, 1), mtl.Size.of(threads, 1, 1));
        return;
    }
    e.setPipeline(if (c.out == .f32) p.f32 else p.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(Args{ .k = c.k, .n = c.n, .rows = c.rows }, 3);
    e.dispatchGroups(mtl.Size.of((c.n + col_tile - 1) / col_tile, (c.rows + row_tile - 1) / row_tile, 1), mtl.Size.of(threads, 1, 1));
}
