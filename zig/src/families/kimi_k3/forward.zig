//! A round through one node's layers: embedding on the first stage, the layers, drafter taps, head on the last.
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const layer = @import("layer.zig");
const Tensor = @import("store.zig").Tensor;
const kernels = @import("kernels.zig");

/// Layers whose output (the residual block's prefix sum) a drafter reads, one bf16 plane of rows each.
pub const Taps = struct {
    layers: []const u32,
    out: mtl.Buffer,
    row_major: bool = false,

    /// DSpark (RadixArk/Kimi-K3-DSpark) reads layers 7, 23, 51, 67 and 83.
    pub const dspark = [_]u32{ 7, 23, 51, 67, 83 };
    /// DFlash2 (lightseekorg/kimi-k3-dflash2) reads layers 19, 37, 66, 78 and 90.
    pub const dflash2 = [_]u32{ 19, 37, 66, 78, 90 };
};

/// A node's pipeline stage: layers [first, last) present in `layers` (indexed by layer), the head on the last stage.
pub const Stage = struct {
    first: u32,
    last: u32,
    layers: []const weights.Layer,
    head: ?*const weights.Head = null,
    embed: ?Tensor = null,
    last_only_head: bool = false,

    /// The round's rows through this stage; a later stage takes over prefix, delta and the block planes.
    pub fn encode(s: Stage, x: layer.Ctx, e: mtl.ComputeEncoder, taps: ?Taps) !void {
        const sc = x.sc;
        if (x.c.dsa != null) for (sc.mrows.slice(kernels.MlaRow, sc.rows)) |r| try x.c.checkEnd(r.pos, 1);
        if (s.first == 0) {
            sc.delta2_pending = false;
            x.k.embedRows(e, sc.ref("ids"), (s.embed orelse return error.NoEmbedding).ref, sc.ref("prefix"), sc.rows, x.c.hidden);
            e.barrier();
        }
        for (s.first..s.last) |li| {
            const i: u32 = @intCast(li);
            try layer.encode(x, e, i, &s.layers[i - s.first]);
            const t = taps orelse continue;
            for (t.layers, 0..) |tl, j| if (tl == i) {
                if (sc.delta2_pending) {
                    x.k.add(e, sc.ref("up"), sc.ref("sh"), sc.ref("delta"), sc.rows * x.c.hidden);
                    e.barrier();
                    sc.delta2_pending = false;
                }
                if (t.row_major) {
                    x.k.dsparkTap(e, sc.ref("prefix"), sc.ref("delta"), .{ .buf = t.out }, .{
                        .rows = sc.rows,
                        .hidden = x.c.hidden,
                        .num_taps = @intCast(t.layers.len),
                        .tap_idx = @intCast(j),
                    });
                } else {
                    const plane = @as(usize, sc.rows_max) * x.c.hidden * 2;
                    x.k.add(e, sc.ref("prefix"), sc.ref("delta"), .{ .buf = t.out, .off = j * plane }, sc.rows * x.c.hidden);
                }
                e.barrier();
            };
        }
        if (s.head) |h| {
            layer.headMode(x, e, h, s.last, s.last_only_head);
            if (s.last_only_head and sc.rows > 1) {
                const last: usize = sc.rows - 1;
                x.k.greedy(e, sc.ref("logits").at(last * x.c.vocab * 2), sc.ref("tokens").at(last * 4), 1, x.c.vocab);
            } else {
                x.k.greedy(e, sc.ref("logits"), sc.ref("tokens"), sc.rows, x.c.vocab);
            }
        }
    }
};

test {
    std.testing.refAllDecls(@This());
}
