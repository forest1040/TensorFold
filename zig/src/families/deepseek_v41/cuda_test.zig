const std = @import("std");
const dk = @import("dsv41_kernels");
test {
    _ = @import("stage_range.zig");
    _ = @import("stage_cache.zig");
    _ = @import("front_sync.zig");
    _ = @import("load_test.zig");
    _ = @import("load_chunk_test.zig");
    _ = @import("named.zig");
    inline for (.{ @import("cuda_weights.zig"), @import("cuda_weights.zig").Weights, @import("forms.zig"), @import("forms_inplace.zig"), @import("ex_stacks.zig"), @import("triton_capture.zig"), @import("host_stage.zig").Stage }) |m| std.testing.refAllDecls(m);
    _ = @import("block_test.zig");
    _ = @import("release_dense.zig");
    _ = @import("release_moe.zig");
    _ = @import("tfq6_moe_host_test.zig");
    _ = @import("named_mxfp4_test.zig");
    _ = @import("release_mxfp4_host_test.zig");
    _ = @import("hi6_lut64_host_test.zig");
    inline for (.{ @import("block.zig").Emitter, @import("block_attn.zig"), @import("block_index.zig"), @import("block_moe.zig"), @import("block_prefetch.zig"), @import("block_wide.zig"), @import("buffers.zig") }) |m| std.testing.refAllDecls(m);
    _ = @import("catalog_test.zig");
    _ = @import("cuda_format.zig");
    _ = @import("launch_bounds_test.zig");
    _ = @import("p2_head_markov.zig");
    _ = @import("csa2_p1_cuda_test.zig");
    _ = @import("sioq_kv_xfer.zig");
    _ = @import("core").sioq_lm_head_shortlist;
    _ = @import("tp").roce_direct_mr;
    _ = @import("tp").hybrid;
    inline for (.{ dk, dk.Kernels, dk.dense, dk.dense.Functions, dk.dense.Ops, dk.exl3, dk.exl3.Functions, dk.exl3.Ops, dk.ops, dk.ops.Functions, dk.ops.Ops, dk.replay, dk.kv_glue.Ops, dk.sampling }) |m| std.testing.refAllDecls(m);
}

test "dsv41 P3 Step 3: TF_DSV41_ROCE_DIRECT_AG opt-in default off and world=1 no-op guard" {
    const pk = @import("serve_knobs.zig");
    const tp = @import("tp");
    const Fake = struct {
        var val: ?[]const u8 = null;
        fn get(name: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_DSV41_ROCE_DIRECT_AG")) val else null;
        }
    };
    Fake.val = null;
    try std.testing.expect(!try pk.roceDirectAg(&Fake.get));
    Fake.val = "1";
    try std.testing.expect(try pk.roceDirectAg(&Fake.get));
    try std.testing.expect(!pk.roceDirectAgActive(1, true, true));
    try std.testing.expect(pk.roceDirectAgActive(2, true, true));
    try std.testing.expect(!tp.roce_direct_mr.directMrEligible(1, 0, 1 << 20, 16 << 20, 0x1000_0000, 0x2000_0000));
    try std.testing.expect(tp.roce_direct_mr.directMrEligible(2, 0, 1 << 20, 16 << 20, 0x1000_0000, 0x2000_0000));
}
