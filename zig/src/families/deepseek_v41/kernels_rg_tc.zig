//! router_tc.cuh (TF_DSV41_RG_TC): the prefill router's tensor-core logits and selection, and the indexer's ix_wp.

const cuda = @import("cuda");
const rg = @import("kernels_shapes.zig").rg;
const Ops = @import("kernels_ops.zig").Ops;

pub const Set = struct {
    route: cuda.Function,
    ix_wp: cuda.Function,

    pub fn resolve(m: cuda.Module) !Set {
        return .{ .route = try m.function(rg.tc_symbol), .ix_wp = try m.function(rg.wp_symbol) };
    }
};

/// route_tc_kernel (rt = rg.tc_rows, after rg.check): a CTA a 64-row x 128-expert tile, the row tile's last selects.
pub fn route(o: Ops, a: rg.Args) !void {
    const R: usize = @intCast(a.R);
    const E: usize = @intCast(a.E);
    var args: cuda.Args = .{};
    args.add(a);
    try o.go(o.f.rg_tc.route, .{ (E + rg.tc_cols - 1) / rg.tc_cols, (R + rg.tc_rows - 1) / rg.tc_rows, 1 }, rg.tc_threads, 0, null, &args);
}

/// ix_wp_tc_kernel: out [R, N] fp32 = bf16(x [R, D] . W [N, D]^T), W fp32 rows holding bf16 values.
pub fn ixWp(o: Ops, a: rg.WpArgs) !void {
    if (a.R < 0 or a.N < 1 or a.xs < rg.D or @rem(a.xs, 8) != 0) return error.Shape;
    if (a.R == 0) return;
    const R: usize = @intCast(a.R);
    const N: usize = @intCast(a.N);
    var args: cuda.Args = .{};
    args.add(a);
    try o.go(o.f.rg_tc.ix_wp, .{ (N + rg.wp_cols - 1) / rg.wp_cols, (R + rg.tc_rows - 1) / rg.tc_rows, 1 }, rg.wp_threads, 0, null, &args);
}
