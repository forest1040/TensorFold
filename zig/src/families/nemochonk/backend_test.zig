//! Host unit tests for NemoChonk Metal multi-stream facts, slot tracking, and linear chain draft planning.
const std = @import("std");
const lanes = @import("lanes");
const backend = @import("backend.zig");
const backend_prefill = @import("backend_prefill.zig");
const backend_tree = @import("backend_tree.zig");

const t = std.testing;

test "nemochonk metal facts cap shared batch_rows to logits_rows_max and disable shared trees" {
    const nano_mtp = backend.Metal.modelFacts(3072, 8, 32, true);
    try t.expectEqual(@as(u32, backend.window), nano_mtp.batch_rows);
    try t.expectEqual(@as(u32, 8), nano_mtp.max_streams);
    try t.expectEqual(backend.window, nano_mtp.exact_width);
    try t.expect(!nano_mtp.shared_trees);
    try t.expect(nano_mtp.mtp);

    const flash_mtp = backend.Metal.modelFacts(4096, 4, 32, true);
    try t.expectEqual(@as(u32, backend.window), flash_mtp.batch_rows);
    try t.expect(!flash_mtp.shared_trees);

    const plain = backend.Metal.modelFacts(3072, 8, 32, false);
    try t.expectEqual(@as(u32, backend.window), plain.batch_rows);
    try t.expect(!plain.shared_trees);
    try t.expect(!plain.mtp);
}

test "nemochonk metal draftPlan uses linear beam_w0=1 in multi-stream and keeps dynamic tree solo" {
    const shared = backend_tree.draftPlan(6, 100, true);
    try t.expectEqual(@as(u32, 15), shared.max_nodes);
    try t.expectEqual(@as(u8, 4), shared.max_depth);
    try t.expectEqual(@as(u32, 1), shared.beam_w0);
    try t.expectEqual(@as(u32, 1), shared.beam_w);
    try t.expectEqual(@as(u32, 4), shared.cb1_levels);
    try t.expect(!shared.use_cost_prune);
    try t.expect(shared.chain_only);

    const tight_room = backend_tree.draftPlan(4, 2, true);
    try t.expectEqual(@as(u32, 15), tight_room.max_nodes);
    try t.expectEqual(@as(u8, 2), tight_room.max_depth);
    try t.expectEqual(@as(u32, 1), tight_room.beam_w0);
    try t.expect(tight_room.chain_only);

    const zero = backend_tree.draftPlan(0, 100, true);
    try t.expectEqual(@as(u32, 0), zero.max_nodes);

    const solo = backend_tree.draftPlan(6, 100, false);
    try t.expectEqual(@as(u32, 15), solo.max_nodes);
    try t.expectEqual(@as(u8, 7), solo.max_depth);
    try t.expectEqual(@as(u32, 6), solo.beam_w0);
    try t.expectEqual(@as(u32, 4), solo.beam_w);
    try t.expect(solo.use_cost_prune);
}

test "nemochonk metal activeSlots counts live streams independently of request batch length" {
    var slots: [4]backend.Slot = @splat(.{});
    try t.expectEqual(@as(u32, 0), backend.Metal.activeSlots(&slots));
    var s1: lanes.Stream = undefined;
    var s2: lanes.Stream = undefined;
    slots[0].stream = &s1;
    try t.expectEqual(@as(u32, 1), backend.Metal.activeSlots(&slots));
    slots[3].stream = &s2;
    try t.expectEqual(@as(u32, 2), backend.Metal.activeSlots(&slots));
    slots[0].stream = null;
    try t.expectEqual(@as(u32, 1), backend.Metal.activeSlots(&slots));
}

test "nemochonk metal backend entry points analyze cleanly" {
    _ = &backend.Metal.facts;
    _ = &backend_prefill.flushKept;
    _ = &backend.Metal.backend;
    _ = &backend_tree.draft;
    _ = &backend_tree.growSioqLinearChain;
    _ = &backend_tree.verifyTree;
}

test "nemochonk mapped-expert NAX dispatches stay within 128-thread kernel limit" {
    const src = @embedFile("layer_moe.zig");
    try t.expect(std.mem.indexOf(u8, src, "dispatchIndirect(sc.xp_ind, 32, mtl.Size.of(128, 1, 1))") != null);
    try t.expect(std.mem.indexOf(u8, src, "dispatchIndirect(sc.xp_ind, 48, mtl.Size.of(128, 1, 1))") != null);
    try t.expect(std.mem.indexOf(u8, src, "dispatchIndirect(sc.xp_ind, 32, mtl.Size.of(256, 1, 1))") == null);
    try t.expect(std.mem.indexOf(u8, src, "dispatchIndirect(sc.xp_ind, 48, mtl.Size.of(256, 1, 1))") == null);
}

test "nemochonk metal sioq MTP supports parallel Tree-MTP default and linear MTP-3 fallback" {
    const sioq_tree = backend.Metal.modelFactsFull(3072, 4, 32, true, true, true);
    try t.expect(sioq_tree.mtp);
    try t.expect(sioq_tree.speculate);
    try t.expect(sioq_tree.plain_guard);
    try t.expect(!sioq_tree.head_trees);
    try t.expect(!sioq_tree.shared_trees);
    try t.expectEqual(@as(u32, 15), sioq_tree.drafts);

    const sioq_lin = backend.Metal.modelFactsFull(3072, 4, 32, true, true, false);
    try t.expect(sioq_lin.mtp);
    try t.expect(sioq_lin.speculate);
    try t.expect(sioq_lin.plain_guard);
    try t.expect(!sioq_lin.head_trees);
    try t.expect(!sioq_lin.shared_trees);
    try t.expectEqual(@as(u32, backend_tree.sioq_max_drafts), sioq_lin.drafts);
    try t.expectEqual(@as(u32, 3), sioq_lin.drafts);

    const flash_sioq_tree = backend.Metal.modelFactsFull(4096, 4, 32, true, true, true);
    try t.expectEqual(@as(u32, 15), flash_sioq_tree.drafts);
    try t.expect(flash_sioq_tree.plain_guard);

    const sioq_default = backend.Metal.modelFactsEx(3072, 4, 32, true, true);
    try t.expect(sioq_default.plain_guard);
    try t.expectEqual(@as(u32, 3), sioq_default.drafts);

    const bf16_mtp = backend.Metal.modelFactsEx(3072, 4, 32, true, false);
    try t.expect(!bf16_mtp.plain_guard);
    try t.expectEqual(@as(u32, 15), bf16_mtp.drafts);

    try t.expect(!backend_tree.usesLinearMtp(true, true));
    try t.expect(backend_tree.usesLinearMtp(true, false));
    try t.expect(!backend_tree.usesLinearMtp(false, true));
    try t.expect(!backend_tree.usesLinearMtp(false, false));
    try t.expectEqual(@as(u32, 3), backend_tree.sioqDraftDepth(15, 100));
    try t.expectEqual(@as(u32, 3), backend_tree.sioqDraftDepth(3, 100));
    try t.expectEqual(@as(u32, 2), backend_tree.sioqDraftDepth(3, 2));
    try t.expectEqual(@as(u32, 0), backend_tree.sioqDraftDepth(3, 0));
    try t.expectEqual(@as(u32, 0), backend_tree.sioqDraftDepth(0, 100));

    const sioq_k = @import("sioq.zig");
    const dummy_mat = sioq_k.SioqMat{
        .kind = .hi6_lut64,
        .use_rot = true,
        .rot_seed_right = 1,
        .n = 262144,
        .k = 3072,
        .codes = undefined,
        .scales = undefined,
    };
    try t.expectEqual(@as(u32, 49152), sioq_k.sliceRows(dummy_mat, 49152).n);
    try t.expectEqual(@as(u32, 262144), sioq_k.sliceRows(dummy_mat, 300000).n);
}
