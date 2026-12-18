const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Host invariants for Flash Next's external DFlash2 drafter: buffers, bounds, state sync, and CLI gates.
        const std = @import("std");
        const cuda = @import("cuda");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const state_mod = @import("cuda_dflash2_state.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const cfg = @import("cuda_dflash2_config.zig");
        const fixtures = @import("cuda_lanes_restore_test.zig").NS(S);

        test "Flash Next DFlash2 stream, scratch, and non-cluster qmmf reduction accounting" {
            try std.testing.expectEqual(@as(usize, 2176), cfg.ring_size);
            try std.testing.expectEqual(@as(usize, 17), state_mod.max_chunks);
            try std.testing.expectEqual(@as(usize, 11_141_120), dflash2.ringBytes());
            try std.testing.expectEqual(@as(usize, 11_141_120 + 512 * 20_480), dflash2.laneBytes(512));
            // Small TF_FLASHNEXT_CHUNK values still allocate enough tap rows for verify/copy windows.
            for ([_]usize{ 1, 4, 8, 15, 16 }) |chunk| {
                try std.testing.expect(dflash2.tapRows(chunk) >= mtp.window());
                try std.testing.expect(dflash2.tapRows(chunk) >= mtp.bufferRows());
                try std.testing.expect(dflash2.tapRows(chunk) >= cfg.block_size);
            }
            var expected_scratch: u64 = 0;
            for (state_mod.scratchSizes()) |size| expected_scratch += size;
            try std.testing.expectEqual(expected_scratch, dflash2.scratchBytes());
            try std.testing.expect(dflash2.fixedBytes() > dflash2.weights.Weights.deviceBytes() + expected_scratch);
            // Non-cluster SMs (sm_80/86/89): qmmPartBytes covers every DFlash2 linear shape at its max non-fused m.
            var lane_no_cluster: cuda.qmmf.Lane = undefined;
            lane_no_cluster.clusters = false;
            const shapes = [_]struct { n: u32, k: u32, m: usize }{
                .{ .n = cfg.hidden, .k = cfg.taps_n * cfg.hidden, .m = state_mod.absorb_rows - 1 },
                .{ .n = cfg.query_width, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.kv_width, .k = cfg.hidden, .m = state_mod.absorb_rows - 1 },
                .{ .n = cfg.hidden, .k = cfg.query_width, .m = cfg.block_size },
                .{ .n = cfg.intermediate, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.hidden, .k = cfg.intermediate, .m = cfg.block_size },
                .{ .n = cfg.dyn_width, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.vocab, .k = cfg.hidden, .m = cfg.draft_rows },
                .{ .n = cfg.rank, .k = cfg.hidden, .m = cfg.draft_rows },
            };
            for (shapes) |sh| {
                const w: cuda.qmmf.Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = sh.n, .k = sh.k, .npad = sh.n };
                try std.testing.expect(lane_no_cluster.partBytes(sh.m, w) <= dflash2.qmmPartBytes());
            }
        }

        test "Flash Next DFlash2 Lane.init sizes taps_cap for small chunks and ring snapshot copies all 10 rings" {
            var driver = fixtures.fakeDriver();
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var lane = try dflash2.Lane.init(&driver, 4);
            defer lane.deinit();
            try std.testing.expect(lane.taps_cap >= mtp.bufferRows());
            try std.testing.expectEqual(lane.taps_cap * state_mod.tap_row_bytes, lane.taps.len);
            try lane.saveRings(stream, 0x9000_0000);
            try lane.restoreRings(stream, 0x9000_0000, 12, 48);
            try std.testing.expectEqual(@as(u64, 12), lane.from);
            try std.testing.expectEqual(@as(u64, 48), lane.end);
        }

        test "Flash Next DFlash2 absorbKept is idempotent and guards against gaps" {
            var df: dflash2.Drafter = undefined;
            var e: @import("cuda_prompt.zig").NS(S).Engine = undefined;
            var driver = fixtures.fakeDriver();
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var d: mtp.Draft = undefined;
            d.fed0 = 32;
            d.rows = 8;
            var dl: dflash2.Lane = undefined;
            dl.from = 0;
            dl.end = 36;
            // Already absorbed to 32 + 4 = 36: idempotent no-op without touching GPU kernels.
            try df.absorbKept(&e, stream, &d, &dl, 4);
            try std.testing.expectEqual(@as(u64, 36), dl.end);
            // Requesting fewer than already absorbed reports DraftContextGap.
            try std.testing.expectError(error.DraftContextGap, df.absorbKept(&e, stream, &d, &dl, 2));
            // Out-of-bounds keep count reports CannotRewind.
            try std.testing.expectError(error.CannotRewind, df.absorbKept(&e, stream, &d, &dl, 0));
            try std.testing.expectError(error.CannotRewind, df.absorbKept(&e, stream, &d, &dl, 9));
        }

        test "Flash Next DFlash2 takes_drafter matches shape and refuses slide/bad drafter_bits before driver access" {
            const Tri = @import("cuda_launch.zig").Tri;
            const F = @import("cuda_lanes.zig").Namespace(S, Tri);
            try std.testing.expectEqual(flashnext_geom.isQwen4Moe(S), F.takes_drafter);
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            if (flashnext_geom.isQwen4Moe(S)) {
                try std.testing.expectError(error.FlashNextDrafterSlideUnsupported, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2", .slide = true }));
                try std.testing.expectError(error.FlashNextDrafterBitsUnsupported, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2", .drafter_bits = 8 }));
            } else {
                try std.testing.expectError(error.UnsupportedDFlash2Target, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2" }));
            }
        }

        test "Flash Next DFlash2 drainWarmCleanup requires stream or context completion before freeing" {
            const Fake = struct {
                const Ev = enum { sync, ctx_sync, graphs, round, lane, draft, seq };
                var sync_fails = false;
                var ctx_fails = false;
                var events: [12]Ev = undefined;
                var len: usize = 0;
                fn push(ev: Ev) void {
                    if (len < events.len) {
                        events[len] = ev;
                        len += 1;
                    }
                }
                fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    push(.sync);
                    return if (sync_fails) cuda.abi.error_not_ready else 0;
                }
                fn ctxSync() callconv(.c) cuda.abi.Result {
                    push(.ctx_sync);
                    return if (ctx_fails) cuda.abi.error_not_ready else 0;
                }
                const Graphs = struct {
                    pub fn clear(_: *@This(), _: std.mem.Allocator) void {
                        push(.graphs);
                    }
                };
                const Round = struct {
                    pub fn clear(_: *@This()) void {
                        push(.round);
                    }
                };
                const LaneStub = struct {
                    pub fn deinit(_: *@This()) void {
                        push(.lane);
                    }
                };
                const DraftStub = struct {
                    pub fn deinit(_: *@This()) void {
                        push(.draft);
                    }
                };
                const SeqStub = struct {
                    pub fn deinit(_: *@This(), _: std.mem.Allocator) void {
                        push(.seq);
                    }
                };
            };
            const prev = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x5111));
            defer cuda.copy_source.setCurrent(prev);
            var d: cuda.Driver = undefined;
            d.api.cuStreamSynchronize = Fake.streamSync;
            d.api.cuCtxSynchronize = Fake.ctxSync;
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x12) };
            var graphs: Fake.Graphs = .{};
            var round: Fake.Round = .{};
            var lane: Fake.LaneStub = .{};
            var draft: Fake.DraftStub = .{};
            var seq: Fake.SeqStub = .{};

            // Both syncs fail: neither graphs nor pending warm-up buffers are freed.
            Fake.sync_fails = true;
            Fake.ctx_fails = true;
            Fake.len = 0;
            const both = dflash2.Drafter.drainWarmCleanup(stream, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(!both.drained);
            try std.testing.expectEqual(@as(?anyerror, error.NotReady), both.err);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.len]);

            // Context fallback succeeds: graphs clear before buffer teardown and stream error surfaces.
            Fake.ctx_fails = false;
            Fake.len = 0;
            const fallback = dflash2.Drafter.drainWarmCleanup(stream, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(fallback.drained);
            try std.testing.expectEqual(@as(?anyerror, error.NotReady), fallback.err);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync, .graphs, .round, .lane, .draft, .seq }, Fake.events[0..Fake.len]);

            // Stream sync succeeds: cleans up directly without context sync and returns no error.
            Fake.sync_fails = false;
            Fake.len = 0;
            const ok = dflash2.Drafter.drainWarmCleanup(stream, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(ok.drained and ok.err == null);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .graphs, .round, .lane, .draft, .seq }, Fake.events[0..Fake.len]);
        }

        test "Volta V5: bounded hot vocab v65k retains all 33 Qwen4 special tokens without duplicates" {
            const base = try mtp.draftIds(std.testing.allocator);
            defer std.testing.allocator.free(base);
            const ids = try dflash2.Drafter.buildBoundedVocabIds(std.testing.allocator, base, 65536, true);
            defer std.testing.allocator.free(ids);
            try std.testing.expectEqual(@as(usize, 65536), ids.len);
            // All 33 Qwen4 special tokens (248044..248076) must be present at the tail of the bounded 65K hot vocab.
            const sp_start = ids.len - dflash2.Drafter.special_count;
            for (0..dflash2.Drafter.special_count) |si| {
                try std.testing.expectEqual(dflash2.Drafter.special_base + @as(u32, @intCast(si)), ids[sp_start + si]);
            }
        }

        test "Volta V5: zero-cost N-gram copy fallback matches most recent suffix and handles ring wrap" {
            var driver = fixtures.fakeDriver();
            var dl = try dflash2.Lane.init(&driver, 4);
            defer dl.deinit();
            // History has two occurrences of [10, 20, 30, 40]: first followed by [1, 2, 3], second by [7, 8, 9].
            dl.pushTokens(&.{ 10, 20, 30, 40, 1, 2, 3, 99, 10, 20, 30, 40, 7, 8, 9, 55, 10, 20, 30 });
            var out: [7]u32 = undefined;
            const n = dl.matchNgram(40, 4, 3, &out);
            try std.testing.expectEqual(@as(usize, 3), n);
            try std.testing.expectEqualSlices(u32, &.{ 7, 8, 9 }, out[0..n]);
            // Non-matching pending token returns 0.
            try std.testing.expectEqual(@as(usize, 0), dl.matchNgram(41, 4, 3, &out));
        }

        test "Volta R3: N-gram history self-heals on position discontinuity" {
            var driver = fixtures.fakeDriver();
            var dl = try dflash2.Lane.init(&driver, 4);
            defer dl.deinit();
            dl.pushTokens(&.{ 10, 20, 30, 40, 7, 8, 9, 10, 20, 30 });
            try std.testing.expectEqual(@as(u64, 10), dl.hist_pos);
            var out: [7]u32 = undefined;
            // Matching at continuous position 10 succeeds.
            dl.syncHistoryPos(10);
            try std.testing.expectEqual(@as(usize, 3), dl.matchNgram(40, 4, 3, &out));
            // Position jump (e.g. plain 1-token round or prefix-cache skip) clears stale history and resyncs hist_pos.
            dl.syncHistoryPos(12);
            try std.testing.expectEqual(@as(usize, 0), dl.hist_count);
            try std.testing.expectEqual(@as(u64, 12), dl.hist_pos);
            try std.testing.expectEqual(@as(usize, 0), dl.matchNgram(40, 4, 3, &out));
            // Subsequent continuous pushes rebuild history and match cleanly again.
            dl.pushTokens(&.{ 10, 20, 30, 40, 5, 6, 7, 10, 20, 30 });
            try std.testing.expectEqual(@as(u64, 22), dl.hist_pos);
            dl.syncHistoryPos(22);
            const n = dl.matchNgram(40, 4, 3, &out);
            try std.testing.expectEqual(@as(usize, 3), n);
            try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7 }, out[0..n]);
        }
    };
}
