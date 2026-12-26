//! Speculative Soft Thinking: drafted mixtures, their distance, </think> inside a window, and a mixed launch.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const soft = @import("soft_think.zig");
const spec = soft.spec;

const Config = host.config.Config;
const Knobs = soft.Knobs;
const RowSpec = soft.RowSpec;

test "speculative soft Test S3: buildDraftRowSpec matches selectTopKOrdinary and computeAgreement separates soft_cos vs full_cos" {
    const sc: Config = .{
        .vocab = 16,
        .hidden = 16,
        .bos = 0,
        .eos = 1,
        .engram_pad = 2,
        .dspark_noise_token = 12,
        .user = 13,
        .assistant = 14,
        .think_open = 15,
        .think_close = 11,
    };
    // 16 orthogonal rows of RMS 1: token `id` is 4 at dimension `id` and 0 elsewhere
    var embed: [16 * 16]u16 = @splat(0);
    for (0..16) |id| {
        embed[id * 16 + id] = weights.bf16Round(4.0);
    }

    var full_logits: [16]f32 = @splat(-5.0);
    full_logits[3] = 8.0;
    full_logits[4] = 7.0;
    full_logits[5] = 6.5;
    full_logits[6] = 6.0;
    full_logits[11] = 20.0; // special think_close must be excluded from ordinary Top-K

    const cfg: Knobs = .{ .enabled = true, .k = 4, .alpha = 0.5, .temp = 1.0, .rms_mode = .pre, .mode = .speculative };
    const tk = soft.selectTopKOrdinary(&full_logits, &sc, cfg.k, cfg.temp);

    const cand_ids = [_]i32{ 11, 3, 4, 5, 6, 7 };
    const cand_z = [_]f32{ 20.0, 8.0, 7.0, 6.5, 6.0, -5.0 };
    const draft_sp = spec.buildDraftRowSpec(cfg, &sc, 1.0, &cand_ids, &cand_z, 3, null);

    try std.testing.expectEqual(@as(u32, 1), draft_sp.mode);
    try std.testing.expectEqual(tk.k, draft_sp.k);
    try std.testing.expectEqualSlices(u32, tk.ids[0..tk.k], draft_sp.ids[0..draft_sp.k]);
    for (tk.probs[0..tk.k], draft_sp.weights[0..draft_sp.k]) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-6);
    }

    // Identical RowSpec -> soft_cos == 1.0, full_cos == 1.0, tv == 0.0
    const ag_same = spec.computeAgreement(&draft_sp, &draft_sp, &embed, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ag_same.soft_cos, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ag_same.full_cos, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ag_same.tv, 1e-6);

    // orthogonal mixtures of one chosen token, {4, 5} and {6, 7}: soft_cos is 0 where full_cos still reads about 0.5
    var sp_a: RowSpec = .{ .mode = 1, .rep_id = 3, .k = 2, .rms_mode = 1, .alpha = 0.5, .target_rms = 1.0 };
    sp_a.ids[0] = 4;
    sp_a.ids[1] = 5;
    sp_a.weights[0] = 0.6;
    sp_a.weights[1] = 0.4;

    var sp_b: RowSpec = .{ .mode = 1, .rep_id = 3, .k = 2, .rms_mode = 1, .alpha = 0.5, .target_rms = 1.0 };
    sp_b.ids[0] = 6;
    sp_b.ids[1] = 7;
    sp_b.weights[0] = 0.6;
    sp_b.weights[1] = 0.4;

    const ag_orth = spec.computeAgreement(&sp_a, &sp_b, &embed, 16);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ag_orth.soft_cos, 1e-6);
    try std.testing.expect(ag_orth.full_cos > 0.45);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ag_orth.tv, 1e-6);
    try std.testing.expect(!spec.passesSpecGate(.soft_cos, 0.90, ag_orth));
}

test "speculative soft Tests S1, S2 & S4: alpha=0 discrete equivalence, tau=1.01 full rollback, and mid-window </think> boundary" {
    const c: Config = .{};
    const V: usize = c.vocab;
    const lg = try std.testing.allocator.alloc(f32, 5 * V);
    defer std.testing.allocator.free(lg);
    @memset(lg, 0.0);
    for (0..5) |r| {
        lg[r * V + 100 + r] = 10.0;
        lg[r * V + 200 + r] = 9.0;
    }

    // Test S1: alpha = 0.0 in speculative mode keeps all matching drafts with stops = all false
    {
        var rt: soft.Runtime = .{ .cfg = .{ .enabled = true, .k = 4, .alpha = 0.0, .rms_mode = .pre, .mode = .speculative, .spec_tau = 0.99 } };
        var ss: soft.SlotState = .{};
        rt.beginPrompt(&ss);
        rt.observePromptEnd(&ss, 0, &c, undefined, &.{ c.bos, c.assistant, c.think_open }, lg[0..V], 50);
        try std.testing.expect(!ss.shouldSkipDraft(&c, null));
        try std.testing.expect(ss.shouldHoldCopies(&c, null));

        var d_specs: [3]RowSpec = undefined;
        for (0..3) |i| d_specs[i] = .{ .mode = 1, .rep_id = @intCast(51 + i), .k = 1, .rms_mode = 1, .alpha = 0.0, .target_rms = 1.0 };
        ss.recordDraftSpecs(&c, 10, 50, &.{ 51, 52, 53 }, &d_specs);

        var choices = [_]u32{ 51, 52, 53, 54 };
        try std.testing.expect(ss.stageWindowSpecs(10, &.{ 50, 51, 52, 53 }, false));
        rt.observeWindowSegment(&ss, 0, &c, undefined, &.{ 50, 51, 52, 53 }, lg[0 .. 4 * V], &.{}, &choices);
        var stops = [_]bool{ true, true, true, true };
        ss.markStops(&stops);
        try std.testing.expectEqualSlices(bool, &.{ false, false, false, false }, &stops);
    }

    // Test S2: tau = 1.01 refuses every mixed draft, and keeping row 0 leaves the target's own mixture
    {
        var rt: soft.Runtime = .{ .cfg = .{ .enabled = true, .k = 4, .alpha = 0.5, .rms_mode = .pre, .mode = .speculative, .spec_tau = 1.01 } };
        var ss: soft.SlotState = .{};
        rt.beginPrompt(&ss);
        rt.observePromptEnd(&ss, 0, &c, undefined, &.{ c.bos, c.assistant, c.think_open }, lg[0..V], 50);

        var d_specs: [3]RowSpec = undefined;
        for (0..3) |i| {
            d_specs[i] = .{ .mode = 1, .rep_id = @intCast(51 + i), .k = 2, .rms_mode = 1, .alpha = 0.5, .target_rms = 1.0 };
            d_specs[i].ids[0] = @intCast(100 + i);
            d_specs[i].ids[1] = @intCast(200 + i);
            d_specs[i].weights[0] = 0.73;
            d_specs[i].weights[1] = 0.27;
        }
        ss.recordDraftSpecs(&c, 10, 50, &.{ 51, 52, 53 }, &d_specs);
        try std.testing.expect(ss.stageWindowSpecs(10, &.{ 50, 51, 52, 53 }, false));

        var choices = [_]u32{ 51, 52, 53, 54 };
        rt.observeWindowSegment(&ss, 0, &c, undefined, &.{ 50, 51, 52, 53 }, lg[0 .. 4 * V], &.{}, &choices);
        var stops = [_]bool{ false, false, false, false };
        ss.markStops(&stops);
        try std.testing.expect(stops[0]);
        rt.keepTo(&ss, &c, 0);
        try std.testing.expectEqual(@as(u32, 51), ss.pending.rep_id);
        try std.testing.expectEqual(@as(u32, 100), ss.pending.ids[0]);
        try std.testing.expectEqual(@as(u32, 1), ss.kept.steps);
    }

    // Test S4: </think> inside the window: rows 0 and 1 mix, it and the rows after it are discrete and stop nothing
    {
        var rt: soft.Runtime = .{ .cfg = .{ .enabled = true, .k = 2, .alpha = 0.5, .rms_mode = .pre, .mode = .speculative, .spec_tau = -1.0 } };
        var ss: soft.SlotState = .{};
        rt.beginPrompt(&ss);
        rt.observePromptEnd(&ss, 0, &c, undefined, &.{ c.bos, c.assistant, c.think_open }, lg[0..V], 50);

        var raw_specs: [4]RowSpec = undefined;
        for (0..4) |i| {
            raw_specs[i] = .{ .mode = 1, .rep_id = @intCast(51 + i), .k = 2, .rms_mode = 1, .alpha = 0.5, .target_rms = 1.0 };
            raw_specs[i].ids[0] = 100;
            raw_specs[i].ids[1] = 200;
            raw_specs[i].weights[0] = 0.7;
            raw_specs[i].weights[1] = 0.3;
        }
        const drafts = [_]u32{ 51, c.think_close, 60, 61 };
        ss.recordDraftSpecs(&c, 20, 50, &drafts, &raw_specs);
        try std.testing.expectEqual(@as(u32, 1), ss.draft_specs[0].mode);
        try std.testing.expectEqual(@as(u32, 0), ss.draft_specs[1].mode); // think_close itself
        try std.testing.expectEqual(@as(u32, 0), ss.draft_specs[2].mode); // post-think answer
        try std.testing.expectEqual(@as(u32, 0), ss.draft_specs[3].mode); // post-think answer

        const win_toks = [_]u32{ 50, 51, c.think_close, 60, 61 };
        try std.testing.expect(ss.stageWindowSpecs(20, &win_toks, false));
        try std.testing.expectEqual(@as(u32, 1), ss.staged_specs[0].mode);
        try std.testing.expectEqual(@as(u32, 1), ss.staged_specs[1].mode);
        try std.testing.expectEqual(@as(u32, 0), ss.staged_specs[2].mode);
        try std.testing.expectEqual(@as(u32, 0), ss.staged_specs[3].mode);
        try std.testing.expectEqual(@as(u32, 0), ss.staged_specs[4].mode);

        var choices = [_]u32{ 51, c.think_close, 60, 61, 62 };
        rt.observeWindowSegment(&ss, 0, &c, undefined, &win_toks, lg[0 .. 5 * V], &.{}, &choices);
        var stops = [_]bool{ true, true, true, true, true };
        ss.markStops(&stops);
        try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, false }, &stops);
        try std.testing.expect(!ss.next.on and ss.pending.mode == 0);
    }
}

test "speculative soft Test S5: multi-row Metal GPU tf_dsv41_soft_embed verifies mixed soft+discrete batch in 1 launch" {
    const sc: Config = .{
        .vocab = 32,
        .hidden = 64,
        .bos = 0,
        .eos = 1,
        .engram_pad = 2,
        .dspark_noise_token = 27,
        .user = 28,
        .assistant = 29,
        .think_open = 30,
        .think_close = 31,
    };
    const V: usize = sc.vocab;
    const D: usize = sc.hidden;
    var embed: [32 * 64]u16 = undefined;
    for (0..V) |id| {
        for (0..D) |d| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(id)) - 10)) * 0.125 + @as(f32, @floatFromInt(d)) * 0.03125;
            embed[id * D + d] = weights.bf16Round(val);
        }
    }
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const embed_buf = try device.buffer(embed.len * 2, mtl.ResourceOptions.shared);
    defer embed_buf.deinit();
    @memcpy(embed_buf.contents()[0 .. embed.len * 2], std.mem.sliceAsBytes(&embed));

    const cfg: Knobs = .{ .enabled = true, .k = 4, .alpha = 0.5, .temp = 1.0, .rms_mode = .pre, .mode = .speculative };
    var rt = try soft.Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf }, 1, cfg);
    defer rt.deinit();

    var lg0: [32]f32 = @splat(-2.0);
    lg0[4] = 8.0;
    lg0[5] = 7.5;
    lg0[6] = 7.0;
    lg0[7] = 6.5;

    var lg1: [32]f32 = @splat(-2.0);
    lg1[8] = 9.0;
    lg1[9] = 8.2;
    lg1[10] = 7.8;
    lg1[11] = 7.1;

    var ss: soft.SlotState = .{};
    rt.beginPrompt(&ss);
    rt.observePromptEnd(&ss, 0, &sc, .{ .buf = embed_buf }, &.{ sc.bos, sc.assistant, sc.think_open }, &lg0, 4);

    const cand_ids = [_]i32{ 8, 9, 10, 11 };
    const cand_z = [_]f32{ 9.0, 8.2, 7.8, 7.1 };
    const sp1 = spec.buildDraftRowSpec(cfg, &sc, rt.mean_rms, &cand_ids, &cand_z, 8, null);
    const dummy_sp: RowSpec = .{ .mode = 0, .rep_id = sc.think_close };
    const dummy_ans: RowSpec = .{ .mode = 0, .rep_id = 12 };
    ss.recordDraftSpecs(&sc, 5, 4, &.{ 8, sc.think_close, 12 }, &.{ sp1, dummy_sp, dummy_ans });

    const win_ids = [_]u32{ 4, 8, sc.think_close, 12 };
    rt.beginLaunch();
    rt.stageRunSpec(&ss, 5, &win_ids, false);
    try std.testing.expect(rt.active_launch != null);

    const ids_buf = try device.buffer(4 * 4, mtl.ResourceOptions.shared);
    defer ids_buf.deinit();
    @memcpy(ids_buf.contents()[0..16], std.mem.sliceAsBytes(&win_ids));
    const y_buf = try device.buffer(4 * 4 * D * 2, mtl.ResourceOptions.shared);
    defer y_buf.deinit();
    const pre_buf = try device.buffer(4 * 4 * 4, mtl.ResourceOptions.shared);
    defer pre_buf.deinit();

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    try rt.active_launch.?.encode(enc, .{ .buf = embed_buf }, .{ .buf = ids_buf }, .{ .buf = y_buf }, .{ .buf = pre_buf }, 4, @intCast(D), @intCast(V));
    enc.end();
    cb.commit();
    cb.wait();

    const y_out: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, y_buf.contents()[0 .. 4 * 4 * D * 2]));
    var ref0: [64]u16 = undefined;
    var ref1: [64]u16 = undefined;
    try std.testing.expect(soft.mixCpuF64(&lg0, &embed, &sc, cfg, 4, rt.mean_rms, &ref0));
    try std.testing.expect(soft.mixCpuF64(&lg1, &embed, &sc, cfg, 8, rt.mean_rms, &ref1));

    // Row 0 & Row 1: soft mixtures within 1 BF16 ULP of float64 CPU oracle across all 4 mHC streams
    for (0..4) |stream| {
        for (0..D) |d| {
            const g0 = y_out[(0 * 4 + stream) * D + d];
            const g1 = y_out[(1 * 4 + stream) * D + d];
            try std.testing.expect(@abs(@as(i32, g0) - @as(i32, ref0[d])) <= 1);
            try std.testing.expect(@abs(@as(i32, g1) - @as(i32, ref1[d])) <= 1);
            // Row 2 (`think_close=31`) and Row 3 (`12`): bit-exact discrete embeddings
            try std.testing.expectEqual(embed[sc.think_close * D + d], y_out[(2 * 4 + stream) * D + d]);
            try std.testing.expectEqual(embed[12 * D + d], y_out[(3 * 4 + stream) * D + d]);
        }
    }
}
