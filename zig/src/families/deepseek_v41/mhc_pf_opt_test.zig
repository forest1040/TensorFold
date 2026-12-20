//! Host tests for opt-in prefill mHC fused site+finish (TF_DSV41_MHC_PF_FUSED) and CUDA post-only.
const std = @import("std");
const testing = std.testing;
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const buffers = @import("buffers.zig");
const check = @import("calls_check.zig");
const pk = @import("serve_knobs.zig");
const Config = @import("config.zig").Config;

test {
    _ = @import("dsv41_kernels").mhc_pf_fused;
}

const Fake = struct {
    var pairs: []const [2][]const u8 = &.{};
    fn get(name: []const u8) ?[]const u8 {
        for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try check.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try check.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    return w;
}

fn count(cs: []const calls.Call, name: []const u8) usize {
    var n: usize = 0;
    for (cs) |c| if (std.mem.eql(u8, c.name, name)) {
        n += 1;
    };
    return n;
}

test "TF_DSV41_MHC_PF_FUSED: flag parser defaults off and rejects invalid values" {
    defer Fake.pairs = &.{};
    Fake.pairs = &.{};
    try testing.expect(!try pk.mhcPfFused(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_FUSED", "0" }};
    try testing.expect(!try pk.mhcPfFused(&Fake.get));
    Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_FUSED", "1" }};
    try testing.expect(try pk.mhcPfFused(&Fake.get));
    for ([_][]const u8{ "2", "on", "true", "-1" }) |raw| {
        Fake.pairs = &.{.{ "TF_DSV41_MHC_PF_FUSED", raw }};
        try testing.expectError(error.InvalidEnvironment, pk.mhcPfFused(&Fake.get));
    }
}

test "TF_DSV41_MHC_PF_FUSED: replaces mhc_pf.run + _finish_k and postOnly _site without allocating part/c" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    const w = try widths(a);
    const layers = [_]u32{ 0, 1, 2 }; // layer 1 is Engram (postOnly + site2)
    var base: block.Options = .{ .limit = 8192, .rope_rows = 8192 + 2048, .prefill_rows = 2048, .world = 2, .rank = 0, .gm_v2 = .one };
    const off = try bp.emitReplay(a, &cfg, &w, base, &layers, 512, 0, .encoder);
    base.mhc_pf_fused = true;
    const on = try bp.emitReplay(a, &cfg, &w, base, &layers, 512, 0, .encoder);

    // Layer 0 (site1 + ffn boundary), layer 1 (postOnly + site2 + ffn boundary), layer 2 (attn boundary -> encoderEnd)
    try testing.expectEqual(@as(usize, 5), count(off, "tf_dsv41_mhc_pf_v1.run"));
    try testing.expectEqual(@as(usize, 5), count(off, "_finish_k"));
    try testing.expectEqual(@as(usize, 1), count(off, "_site"));
    try testing.expectEqual(@as(usize, 0), count(on, "tf_dsv41_mhc_pf_v1.run"));
    try testing.expectEqual(@as(usize, 0), count(on, "_finish_k"));
    try testing.expectEqual(@as(usize, 0), count(on, "_site"));
    try testing.expectEqual(@as(usize, 5), count(on, "tf_dsv41_mhc_pf_v1.fused"));
    try testing.expectEqual(@as(usize, 1), count(on, "tf_dsv41_mhc_pf_v1.post"));

    var plan: buffers.Plan = .{ .a = a };
    try plan.add(on);
    try testing.expect(plan.sizes.get("L.mhc.part") == null);
    try testing.expect(plan.sizes.get("L.mhc.c") == null);

    // Below pf_rows (256), falls back to legacy Triton path.
    const small = try bp.emitReplay(a, &cfg, &w, base, &layers, 128, 0, .encoder);
    try testing.expectEqual(@as(usize, 0), count(small, "tf_dsv41_mhc_pf_v1.fused"));
    try testing.expectEqual(@as(usize, 0), count(small, "tf_dsv41_mhc_pf_v1.post"));
    try testing.expectEqual(@as(usize, 5), count(small, "_finish_k"));

    // Overlap site pieces emit fused per piece when mhc_pf_fused is on.
    var ov = base;
    ov.branches = true;
    ov.pf_overlap = 2;
    ov.pf_overlap_site = true;
    const ov_calls = try bp.emitReplay(a, &cfg, &w, ov, &layers, 512, 0, .encoder);
    try testing.expectEqual(@as(usize, 0), count(ov_calls, "tf_dsv41_mhc_pf_v1.run"));
    try testing.expectEqual(@as(usize, 0), count(ov_calls, "_finish_k"));
    try testing.expectEqual(@as(usize, 8), count(ov_calls, "tf_dsv41_mhc_pf_v1.fused")); // 2 non-post + 3 boundaries * 2
}
