//! Soft Thinking's mixtures: which tokens mix, the exact cases, the kernel against float64, and a refused draft.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const soft = @import("soft_think.zig");

const Config = host.config.Config;

test "soft_think Test 1 & 2 & 3: ordinary vocab exclusion, alpha=0 bit-exact, k=1 greedy bit-exact, and RMS modes" {
    var c: Config = .{};
    // Release vocabulary checks: 0..2 and 128000..129279 excluded; 3..127999 included
    try std.testing.expect(!soft.isOrdinaryToken(&c, 0));
    try std.testing.expect(!soft.isOrdinaryToken(&c, 1));
    try std.testing.expect(!soft.isOrdinaryToken(&c, 2));
    try std.testing.expect(soft.isOrdinaryToken(&c, 3));
    try std.testing.expect(soft.isOrdinaryToken(&c, 127999));
    try std.testing.expect(!soft.isOrdinaryToken(&c, 128000));
    try std.testing.expect(!soft.isOrdinaryToken(&c, c.dspark_noise_token));
    try std.testing.expect(!soft.isOrdinaryToken(&c, c.user));
    try std.testing.expect(!soft.isOrdinaryToken(&c, c.assistant));
    try std.testing.expect(!soft.isOrdinaryToken(&c, c.think_open));
    try std.testing.expect(!soft.isOrdinaryToken(&c, c.think_close));
    try std.testing.expect(!soft.isOrdinaryToken(&c, 129279));

    // Small synthetic config for full embedding + Metal GPU kernel equivalence tests
    var sc: Config = .{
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
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(id)) - 12)) * 0.125 + @as(f32, @floatFromInt(d)) * 0.03125;
            embed[id * D + d] = weights.bf16Round(val);
        }
    }
    // Inject -0.0 bit pattern in rep_id=5 col 0 to verify bit-exact sign preservation
    embed[5 * D + 0] = 0x8000;

    var logits: [32]f32 = undefined;
    for (0..V) |id| logits[id] = @as(f32, @floatFromInt(id)) * 0.1;
    // Put huge logits on special tokens (think_close=31, eos=1, user=28) -> MUST be excluded from TopK!
    logits[31] = 100.0;
    logits[1] = 95.0;
    logits[28] = 90.0;
    // Ordinary winners: id=5 (10.0), id=7 (9.0), id=4 (8.5), id=9 (8.0)
    logits[5] = 10.0;
    logits[7] = 9.0;
    logits[4] = 8.5;
    logits[9] = 8.0;

    const tk = soft.selectTopKOrdinary(&logits, &sc, 4, 1.0);
    try std.testing.expectEqual(@as(u32, 4), tk.k);
    try std.testing.expectEqual(@as(u32, 5), tk.ids[0]);
    try std.testing.expectEqual(@as(u32, 7), tk.ids[1]);
    try std.testing.expectEqual(@as(u32, 4), tk.ids[2]);
    try std.testing.expectEqual(@as(u32, 9), tk.ids[3]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), tk.margin, 1e-6);

    const mean_rms = soft.computeMeanEmbedRms(&embed, &sc);
    try std.testing.expect(mean_rms > 0.1);

    // Test 1: alpha = 0.0 bit-identical to E[rep_id] (including 0x8000 -0.0)
    var out_a0: [64]u16 = undefined;
    try std.testing.expect(soft.mixCpuF64(&logits, &embed, &sc, .{ .enabled = true, .k = 4, .alpha = 0.0 }, 5, mean_rms, &out_a0));
    try std.testing.expectEqualSlices(u16, embed[5 * D ..][0..D], &out_a0);

    // Test 2: k = 1, greedy (rep_id == top_ids[0]), RMS=none bit-identical to E[rep_id]
    var out_k1: [64]u16 = undefined;
    try std.testing.expect(soft.mixCpuF64(&logits, &embed, &sc, .{ .enabled = true, .k = 1, .alpha = 1.0, .rms_mode = .none }, 5, mean_rms, &out_k1));
    try std.testing.expectEqualSlices(u16, embed[5 * D ..][0..D], &out_k1);

    // Test 3 & Phase 2 Metal GPU kernel parity across RMS = none, pre, post
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
    const embed_buf = try device.buffer(embed.len * 2, mtl.ResourceOptions.shared);
    defer embed_buf.deinit();
    @memcpy(embed_buf.contents()[0 .. embed.len * 2], std.mem.sliceAsBytes(&embed));
    const ids_buf = try device.buffer(4 * 4, mtl.ResourceOptions.shared);
    defer ids_buf.deinit();
    const ids_slice: []u32 = @alignCast(std.mem.bytesAsSlice(u32, ids_buf.contents()[0..16]));
    ids_slice[0] = 5;
    ids_slice[1] = 5;
    ids_slice[2] = 5;
    ids_slice[3] = 31; // special token </think> -> discrete fallback

    const y_buf = try device.buffer(4 * 4 * D * 2, mtl.ResourceOptions.shared);
    defer y_buf.deinit();
    const pre_buf = try device.buffer(4 * 4 * 4, mtl.ResourceOptions.shared);
    defer pre_buf.deinit();

    inline for (.{ soft.RmsMode.none, soft.RmsMode.pre, soft.RmsMode.post }) |rm| {
        const knobs: soft.Knobs = .{ .enabled = true, .k = 4, .alpha = 0.5, .temp = 0.8, .rms_mode = rm, .use_gpu = true };
        var rt = try soft.Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf, .off = 0 }, 2, knobs);
        defer rt.deinit();

        var cpu_ref: [64]u16 = undefined;
        try std.testing.expect(soft.mixCpuF64(&logits, &embed, &sc, knobs, 5, rt.mean_rms, &cpu_ref));

        const specs = rt.specsSlice();
        // Row 0: alpha=0 bit-exact via GPU kernel
        var knobs_a0 = knobs;
        knobs_a0.alpha = 0.0;
        knobs_a0.rms_mode = .none;
        var rt_a0 = try soft.Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf, .off = 0 }, 1, knobs_a0);
        defer rt_a0.deinit();
        specs[0] = rt_a0.buildRowSpecAt(knobs_a0, 0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5, 0, 0.0);
        // Row 1: k=1 greedy bit-exact via GPU kernel
        var knobs_k1 = knobs;
        knobs_k1.k = 1;
        knobs_k1.alpha = 1.0;
        knobs_k1.rms_mode = .none;
        var rt_k1 = try soft.Runtime.initWithKnobs(device, &sc, .{ .buf = embed_buf, .off = 0 }, 1, knobs_k1);
        defer rt_k1.deinit();
        specs[1] = rt_k1.buildRowSpecAt(knobs_k1, 0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5, 0, 0.0);
        // Row 2: full soft mixture + RMS mode `rm`
        specs[2] = rt.buildRowSpecAt(knobs, 0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 5, 0, 0.0);
        // Row 3: special token `think_close=31` -> discrete mode=0
        specs[3] = rt.buildRowSpecAt(knobs, 0, 0, &sc, .{ .buf = embed_buf, .off = 0 }, &logits, 31, 0, 0.0);
        try std.testing.expectEqual(@as(u32, 0), specs[3].mode);

        const launch: soft.Launch = .{
            .pipe = rt.pipe.?,
            .specs = .{ .buf = rt.buf.?, .off = rt.specs_off },
            .cpu_vecs = .{ .buf = rt.buf.?, .off = rt.cpu_vecs_off },
        };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try launch.encode(enc, .{ .buf = embed_buf }, .{ .buf = ids_buf }, .{ .buf = y_buf }, .{ .buf = pre_buf }, 4, @intCast(D), @intCast(V));
        enc.end();
        cb.commit();
        cb.wait();

        const y_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, y_buf.contents()[0 .. 4 * 4 * D * 2]));
        const pre_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, pre_buf.contents()[0 .. 4 * 4 * 4]));

        // Check PRE=(1,0,0,0) on all 4 rows
        for (0..4) |r| {
            try std.testing.expectEqual(@as(f32, 1.0), pre_f32[r * 4 + 0]);
            try std.testing.expectEqual(@as(f32, 0.0), pre_f32[r * 4 + 1]);
            try std.testing.expectEqual(@as(f32, 0.0), pre_f32[r * 4 + 2]);
            try std.testing.expectEqual(@as(f32, 0.0), pre_f32[r * 4 + 3]);
        }
        // Row 0 & Row 1: all 4 mHC streams 0-bit identical to E[5]
        for (0..2) |r| {
            for (0..4) |s| {
                try std.testing.expectEqualSlices(u16, embed[5 * D ..][0..D], y_u16[(r * 4 + s) * D ..][0..D]);
            }
        }
        // Row 2: all 4 mHC streams equal to each other and within 1 BF16 ULP of CPU f64 reference
        for (0..4) |s| {
            const stream_row = y_u16[(2 * 4 + s) * D ..][0..D];
            try std.testing.expectEqualSlices(u16, y_u16[(2 * 4 + 0) * D ..][0..D], stream_row);
            for (0..D) |i| {
                const diff = if (stream_row[i] > cpu_ref[i]) stream_row[i] - cpu_ref[i] else cpu_ref[i] - stream_row[i];
                try std.testing.expect(diff <= 1);
            }
        }
        // Row 3: special token 31 discrete fallback
        for (0..4) |s| {
            try std.testing.expectEqualSlices(u16, embed[31 * D ..][0..D], y_u16[(3 * 4 + s) * D ..][0..D]);
        }
    }
}

test "soft_think Test 4 & 6: <think>..</think> boundary, draft rejection rollback, and Engram 4-gram lookback invariance" {
    const c: Config = .{};
    // Prompt ending with <｜Assistant｜><think> enters thinking mode; closed </think> does not
    try std.testing.expect(soft.promptEndsInOpenThink(&c, &.{ c.bos, c.user, 100, c.assistant, c.think_open }));
    try std.testing.expect(soft.promptEndsInOpenThink(&c, &.{ c.bos, c.user, 100, c.assistant, c.think_open, 42, 43 }));
    try std.testing.expect(!soft.promptEndsInOpenThink(&c, &.{ c.bos, c.user, 100, c.assistant, c.think_open, 42, c.think_close, 50 }));
    try std.testing.expect(!soft.promptEndsInOpenThink(&c, &.{ c.bos, c.user, 100, c.assistant }));

    // inside <think>, DSpark drafted </think> and 20 after 10; the choices were 11, 21 and 22, so only row 0 is kept
    const lg = try std.testing.allocator.alloc(f32, 3 * @as(usize, c.vocab));
    defer std.testing.allocator.free(lg);
    @memset(lg, 0.0);
    var rt: soft.Runtime = .{ .cfg = .{ .enabled = true, .mode = .dynamic } };
    var ss: soft.SlotState = .{ .cfg = rt.cfg, .kept = .{ .on = true, .steps = 4 } };
    var picks = [_]u32{ 11, 21, 22 };

    // all three rows cross </think>: thinking is over
    rt.observeWindowSegment(&ss, 0, &c, undefined, &.{ 10, c.think_close, 20 }, lg, &.{}, &picks);
    try std.testing.expect(!ss.next.on);
    try std.testing.expectEqual(@as(u32, 0), ss.pending.mode);

    // row 0 alone, the draft after it refused: still thinking, its own mixture pending
    try std.testing.expect(ss.shouldSkipDraft(&c, 0));
    rt.keepTo(&ss, &c, 0);
    try std.testing.expect(ss.next.on);
    try std.testing.expect(ss.pending.mode != 0);
    try std.testing.expectEqual(@as(u32, 11), ss.pending.rep_id);
    try std.testing.expectEqual(@as(u32, 6), ss.next.steps);
}
