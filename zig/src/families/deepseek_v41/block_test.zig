const std = @import("std");
const t = std.testing;
const block = @import("block.zig");
const block_stage = @import("block_stage.zig");
const calls = @import("block_calls.zig");
const listing = @import("widths_listing.zig");
const Config = @import("config.zig").Config;
fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try listing.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try listing.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    return w;
}

test "EXL3 stage: CUDA stages and TP front stage emit only their layer ranges with boundary tensors" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try widths(a);
    // The shared fixture lists four output groups per TP rank. A whole stage owns all eight.
    const stage = @import("stage_range.zig");
    for (0..stage.front_end) |layer| {
        const source = try std.fmt.allocPrint(a, "L{d}.attn.wo_a.0", .{layer});
        const k2 = try w.k2(source);
        for (4..8) |group| {
            const name = try std.fmt.allocPrint(a, "L{d}.attn.wo_a.{d}", .{ layer, group });
            try w.dense.put(a, name, k2);
        }
    }
    const c: Config = .{};
    for ([_]stage.Rank{ .spark_a, .spark_b }) |rank| {
        const range = stage.ranges[@backingInt(rank)];
        for ([_]i64{ 1, 16 }) |rows| {
            const program = try block_stage.emitStage(a, &c, &w, .{ .world = 1, .taps = false }, rank, rows, 20);
            const front = rank == .spark_a;
            try t.expectEqual(front, program.input == null);
            try t.expectEqual(front, program.candidates == null);
            if (program.input) |input| {
                try t.expectEqualStrings("w.x0", input.residual.role.buf);
                try t.expectEqualStrings("w.c0.pre", input.premix.role.buf);
            }
            if (program.candidates) |cand| {
                try t.expectEqualStrings("w.cand", cand.role.buf);
                try t.expectEqualSlices(i64, &.{ rows, c.candidate_blocks }, cand.shape);
            }
            try t.expectEqualSlices(i64, &.{ rows, 4 * 5120 }, program.output.residual.shape);
            try t.expectEqualSlices(i64, &.{ rows, 4 }, program.output.premix.shape);
            var embed = false;
            var layers: [40]bool = @splat(false);
            for (program.calls) |call| {
                embed = embed or std.mem.eql(u8, call.name, "glue.embed");
                try t.expect(!std.mem.eql(u8, call.name, "glue.kit_logits"));
                for (call.args) |named| {
                    if (named.arg != .t or named.arg.t.role != .weight) continue;
                    const name = named.arg.t.role.weight;
                    if (name[0] != 'L') continue;
                    const dot = std.mem.indexOfScalar(u8, name, '.') orelse continue;
                    const layer = std.fmt.parseInt(u32, name[1..dot], 10) catch continue;
                    try t.expect(layer >= range.first and layer < range.end);
                    layers[layer] = true;
                }
            }
            try t.expectEqual(front, embed);
            for (layers[range.first..range.end]) |seen| try t.expect(seen);
            const last = program.calls[program.calls.len - 1];
            try t.expectEqualStrings("_site", last.name);
        }
    }
    // Headless TP=2 front stage (layers 0..31) succeeds even without "head" in Widths.
    var headless = try widths(a);
    _ = headless.dense.remove("head");
    const front_prog = try block_stage.emitFront(a, &c, &headless, .{ .world = 2, .rank = 0, .taps = false }, 4, 20);
    try t.expect(front_prog.input == null);
    try t.expect(front_prog.candidates != null);
    try t.expectEqualSlices(i64, &.{ 4, 4 * 5120 }, front_prog.output.residual.shape);
    const release: Config = .{ .format = .release_fp8 };
    try t.expectError(error.UnsupportedCudaStage, block_stage.emitStage(a, &release, &w, .{ .world = 1, .taps = false }, .spark_a, 1, 0));
}

test "EXL3 stage A3: headless front_stage prefill emits .whole segments without head weight" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try widths(a);
    try t.expect(w.dense.remove("head"));
    const c: Config = .{};
    const stage = @import("stage_range.zig");
    var layers: [stage.front_end]u32 = undefined;
    for (&layers, 0..) |*l, i| {
        l.* = @intCast(i);
        try w.gm.put(a, @intCast(i), .{ (1 << 3) | (1 << 4), (1 << 3) | (1 << 4) });
    }
    const pf = @import("forward_prefill.zig");
    var f: @import("forward.zig").Forward = undefined;
    f.gpa = t.allocator;
    f.cfg = &c;
    f.widths = &w;
    const o: block.Options = .{ .world = 2, .rank = 0, .taps = false, .limit = 4096, .rope_rows = 6144 };
    // Non-front_stage .whole emits head -> missing "head" weight returns error.NoWidth.
    f.front_stage = false;
    try t.expectError(error.NoWidth, pf.emits(&f, o, &layers, 32, 0, .whole));
    // Headless front_stage .whole omits head -> succeeds without "head" in Widths.
    f.front_stage = true;
    try t.expect(try pf.emits(&f, o, &layers, 32, 0, .whole));
    // CED decoder replay on front_stage (layers 20..31) ends with postOnly into w.x0.
    const dec = layers[20..];
    var fo = o;
    fo.front_stage = true;
    const dec_calls = try @import("block_prefill.zig").emitReplay(a, &c, &w, fo, dec, 32, 100, .decoder);
    try t.expectEqualStrings("_site", dec_calls[dec_calls.len - 1].name);
}
test "decode emitter rejects zero world before divisions" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const c: Config = .{};
    try t.expectError(error.InvalidBlock, block.emit(a, &c, &w, .{ .world = 0 }, &.{0}, 1, 0, false));
}
test "decode emitter rejects empty row windows" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const c: Config = .{};
    try t.expectError(error.InvalidBlock, block.emit(a, &c, &w, .{}, &.{0}, 0, 0, false));
}
test "whole backbone and DSpark emit named calls and bounded reusable buffer plans" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const c: Config = .{};
    var backbone: [40]u32 = undefined;
    for (&backbone, 0..) |*layer, i| layer.* = @intCast(i);
    var plan: @import("buffers.zig").Plan = .{ .a = a };
    for ([_]i64{ 1, 2, 8, 16, 17, 32, 64 }) |n| {
        const cs = try block.emit(a, &c, &w, .{ .limit = 8192, .rope_rows = 10240 }, &backbone, n, 4080, true);
        try t.expect(cs.len > 0);
        try plan.add(cs);
        var extensions: usize = 0;
        var exchanges: usize = 0;
        for (cs) |call| {
            if (!call.triton and !call.glue) extensions += 1;
            if (calls.isExchange(call)) exchanges += 1;
        }
        try t.expect(extensions > 0 and exchanges > 0);
    }
    for ([_]u32{ 40, 41, 42 }) |layer| try plan.add(try block.emit(a, &c, &w, .{}, &.{layer}, 8, 4000, false));
    const totals = plan.totals();
    try t.expect(totals.roles[0] > 0 and totals.roles[1] > 0 and totals.roles[2] > 0);
}

test "expert scratch admission covers backbone and DSpark windows" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const c: Config = .{};
    try t.expectError(error.InvalidBlock, block.emit(a, &c, &w, .{ .expert_rows = 1, .expert_topp = null }, &.{0}, 8, 0, false));
    try t.expectError(error.InvalidBlock, block.emit(a, &c, &w, .{ .dspark_rows = 7 }, &.{40}, 8, 0, false));
    for ([_]block.Options{ .{ .expert_rows = -1 }, .{ .dspark_rows = -1 }, .{ .branch_rows = -1 }, .{ .expert_rows = std.math.maxInt(i64) }, .{ .dspark_rows = std.math.maxInt(i64) } }) |o| {
        try t.expectError(error.InvalidBlock, block.emit(a, &c, &w, o, &.{0}, 8, 0, false));
    }
    for ([_]u32{ 0, 40 }) |layer| {
        const cs = try block.emit(a, &c, &w, .{ .expert_rows = 8, .dspark_rows = 8, .expert_topp = null }, &.{layer}, 8, 0, false);
        var plan: @import("buffers.zig").Plan = .{ .a = a };
        try plan.add(cs);
        var seen: usize = 0;
        for (cs) |call| if (std.mem.eql(u8, call.name, "tensorfold_exl3_experts_v1.rot_in") or std.mem.eql(u8, call.name, "tensorfold_exl3_experts_v1.group_rot_in")) {
            const rows = call.args[7].arg.i;
            const hidden = call.args[8].arg.i;
            const slots = call.args[9].arg.i;
            for (call.args[5..7]) |arg| {
                const dst = arg.arg.t;
                const need: u64 = @intCast(rows * hidden * slots * 2);
                try t.expect(plan.sizes.get(dst.role.buf).? >= @as(u64, @intCast(dst.offset)) + need);
                seen += 1;
            }
        };
        try t.expect(seen >= 2);
    }
}
test "default expert routing is exact and pruning is explicit" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const c: Config = .{};
    const exact = try block.emit(a, &c, &w, .{}, &.{0}, 8, 0, false);
    for (exact) |call| try t.expect(!std.mem.eql(u8, call.name, "_prune"));
    const approx = try block.emit(a, &c, &w, .{ .expert_topp = 0.85 }, &.{0}, 8, 0, false);
    var prune = false;
    for (approx) |call| if (std.mem.eql(u8, call.name, "_prune")) {
        prune = true;
    };
    try t.expect(prune);
}

test "branch row threshold falls back to the main stream above its limit" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const cfg: @import("config.zig").Config = .{};
    const program = try block.emit(a, &cfg, &w, .{ .branches = true, .branch_rows = 1 }, &.{0}, 8, 0, false);
    for (program) |call| try std.testing.expect(!call.side and !call.fork and !call.join);
}

/// Every `_plain` launch of a float projection (`<prefix>.plain`), by its weight's name.
fn plainLaunches(a: std.mem.Allocator, cs: []const calls.Call) !std.StringArrayHashMapUnmanaged(calls.Call) {
    var out: std.StringArrayHashMapUnmanaged(calls.Call) = .empty;
    for (cs) |call| {
        if (!std.mem.eql(u8, call.name, "_plain")) continue;
        const name = call.args[2].arg.t.role.weight;
        if (!std.mem.endsWith(u8, name, ".plain")) continue;
        try out.put(a, name, call);
        // N is the row stride `_plain` stores with, and the grid's second dimension gives the outputs
        try t.expectEqual(call.args[4].arg.t.stride[0], call.args[6].arg.i);
        try t.expectEqual(@as(i64, 256), call.args[7].arg.i);
        try t.expect(!call.args[8].arg.b and call.args[9].arg.b);
        try t.expectEqual(call.args[4].arg.t.shape[1], call.grid[1]);
    }
    return out;
}

/// Fails when an argument reads an EXL3 part of an L2 float projection: its trellis, scales or a repacked form.
fn expectNoExl3(arg: calls.Arg) anyerror!void {
    const tensor = switch (arg) {
        .t, .opaque_table => |x| x,
        .list => |items| {
            for (items) |item| try expectNoExl3(item);
            return;
        },
        else => return,
    };
    const name = switch (tensor.role) {
        .weight => |n| n,
        .buf => |n| if (std.mem.startsWith(u8, n, "s.")) n[2..] else n,
        .empty => return,
    };
    var nb: [64]u8 = undefined;
    for (@import("float_linear.zig").projections) |proj|
        if (std.mem.startsWith(u8, name, try std.fmt.bufPrint(&nb, "L2.attn.{s}.", .{proj})))
            try t.expect(std.mem.endsWith(u8, name, ".plain"));
}

test "a float projection runs on `_plain` into its own columns, in a decode window and in a prompt segment" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try widths(a);
    const c: Config = .{};
    const hd: i64 = c.head_dim;
    // layer 2 is a ratio-2 KV and index source, so its block holds all five projections names.plainOf covers
    for (@import("float_linear.zig").projections) |proj| try w.dense.put(a, try std.fmt.allocPrint(a, "L2.attn.{s}", .{proj}), 0);
    const window_calls = try block.emit(a, &c, &w, .{}, &.{2}, 8, 0, false);
    const window = try plainLaunches(a, window_calls);
    try t.expectEqual(@as(usize, 5), window.count());
    const gate = window.get("L2.attn.comp_wgate.plain").?;
    // the compressor's two projections share one row: the gate's half starts at its own column, with the row's stride
    try t.expectEqual(2 * hd, gate.args[6].arg.i);
    try t.expectEqual(2 * hd, gate.args[4].arg.t.offset);
    try t.expectEqual(hd, gate.grid[1]);
    try t.expectEqual(@as(i64, 0), window.get("L2.attn.comp_wkv.plain").?.args[4].arg.t.offset);
    try t.expectEqual(@as(i64, c.hidden), window.get("L2.attn.wq_a.plain").?.args[5].arg.i);
    try w.gm.put(a, 2, .{ (1 << 4) | (1 << 6) | (1 << 8), (1 << 4) | (1 << 10) });
    const segment_calls = try @import("block_prefill.zig").emitPrefill(a, &c, &w, .{}, &.{2}, 64, 0, false);
    const segment = try plainLaunches(a, segment_calls);
    for ([_][]const u8{ "L2.attn.wq_a.plain", "L2.attn.comp_wkv.plain", "L2.attn.comp_wgate.plain", "L2.attn.ix_wq_b.plain" }) |name|
        try t.expect(segment.get(name) != null);
    for ([_][]const calls.Call{ window_calls, segment_calls }) |program| for (program) |call| for (call.args) |named| try expectNoExl3(named.arg);
    // the widths the fixture holds: every projection keeps its EXL3 group and no float launch is emitted
    const kept = try plainLaunches(a, try block.emit(a, &c, &try widths(a), .{}, &.{2}, 8, 0, false));
    try t.expectEqual(@as(usize, 0), kept.count());
}

test "a float projection's L2 prefetch source is its fp32 matrix whole, never its EXL3 parts" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try widths(a);
    const c: Config = .{};
    for (@import("float_linear.zig").projections) |proj| try w.dense.put(a, try std.fmt.allocPrint(a, "L2.attn.{s}", .{proj}), 0);
    var e: block.Emitter = .{ .a = a, .cfg = &c, .w = &w, .o = .{}, .n = 1, .start = 0 };
    const srcs = try e.l2pfSources(2, .x);
    // the x and q groups' float members; ix_wk has no prefetch site
    const want = [_]struct { []const u8, u64 }{
        .{ "L2.attn.wq_a", @as(u64, 4) * c.hidden * c.q_lora },
        .{ "L2.attn.comp_wkv", @as(u64, 4) * c.hidden * c.head_dim },
        .{ "L2.attn.comp_wgate", @as(u64, 4) * c.hidden * c.head_dim },
        .{ "L2.attn.ix_wq_b", @as(u64, 4) * c.q_lora * c.index_heads * c.index_dim },
    };
    for (want) |x| {
        var found = false;
        for (srcs) |s| if (std.mem.startsWith(u8, s.name, x[0])) {
            try t.expect(s.kind == .weight and std.mem.endsWith(u8, s.name, ".plain") and !found);
            try t.expectEqual(x[1], s.bytes);
            found = true;
        };
        try t.expect(found);
    }
}

test "with `r1` a float ix_wq_b reads the q rows its own `_rms` launch normed" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try widths(a);
    const c: Config = .{};
    for (@import("float_linear.zig").projections) |proj| try w.dense.put(a, try std.fmt.allocPrint(a, "L2.attn.{s}", .{proj}), 0);
    // RMS_FOLD hands the indexer unnormed rows, and no rot_in is in a float projection's path to norm them
    var normed: ?[]const u8 = null;
    var plain_x: ?[]const u8 = null;
    for (try block.emit(a, &c, &w, .{ .r1 = true }, &.{2}, 8, 0, false)) |call| {
        if (std.mem.eql(u8, call.name, "_rms") and std.mem.eql(u8, call.args[2].arg.t.role.weight, "L2.attn.q_norm")) {
            try t.expectEqualStrings("L.qa", call.args[0].arg.t.role.buf);
            normed = call.args[3].arg.t.role.buf;
        }
        if (std.mem.eql(u8, call.name, "_plain") and std.mem.eql(u8, call.args[2].arg.t.role.weight, "L2.attn.ix_wq_b.plain")) {
            try t.expect(normed != null);
            plain_x = call.args[0].arg.t.role.buf;
        }
    }
    try t.expectEqualStrings(normed orelse return error.TestUnexpectedResult, plain_x orelse return error.TestUnexpectedResult);
}

test "release_fp8 sizes s.attn.ticket to 1024 words, enables ATTN_SPLIT, and skips world=1 exchanges safely" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c: Config = .{ .format = .release_fp8 };
    var w: block.Widths = .{};
    for ([_]u32{ 0, 40 }) |L| {
        for ([_][]const u8{ "attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_b", "moe.shared.0.w1", "moe.shared.0.w2", "moe.shared.0.w3" }) |p| {
            try w.release.put(a, try std.fmt.allocPrint(a, "L{d}.{s}", .{ L, p }), .fp8);
        }
        for (0..8) |i| try w.release.put(a, try std.fmt.allocPrint(a, "L{d}.attn.wo_a.{d}", .{ L, i }), .fp8);
    }
    var exl3_e: block.Emitter = .{ .a = a, .cfg = &.{}, .w = &w, .o = .{}, .n = 1, .start = 0 };
    try t.expectEqual(@as(i64, 256), exl3_e.ticketLen());

    // World=1 backbone: ticketLen=1024, zero exchanges, direct writes into w.recv.attn and w.recv.moe.
    const cs_w1 = try block.emit(a, &c, &w, .{ .format = .release_fp8, .world = 1 }, &.{0}, 1, 0, false);
    var saw_ticket1024 = false;
    var saw_split = false;
    var saw_recv_attn = false;
    var saw_recv_moe = false;
    for (cs_w1) |call| {
        try t.expect(!calls.isExchange(call));
        try t.expect(!std.mem.eql(u8, call.name, "_rope_inplace"));
        if (std.mem.eql(u8, call.name, "tf_dsv41_attn_cuda_v1.attn")) {
            try t.expectEqual(@as(i64, 1024), call.args[18].arg.t.shape[0]);
            saw_ticket1024 = true;
            try t.expectEqual(@as(usize, 25), call.args.len);
            try t.expectEqual(@as(i64, 4), call.args[23].arg.i);
            try t.expectEqual(@as(i64, 1), call.args[24].arg.i);
            saw_split = true;
        }
        if (std.mem.eql(u8, call.name, "tf_dsv41_rel_v1.fp8") and std.mem.eql(u8, call.args[4].arg.t.role.buf, "w.recv.attn")) saw_recv_attn = true;
        if (std.mem.eql(u8, call.name, "tf_dsv41_rel_v1.combine") and std.mem.eql(u8, call.args[3].arg.t.role.buf, "w.recv.moe")) saw_recv_moe = true;
    }
    try t.expect(saw_ticket1024 and saw_split and saw_recv_attn and saw_recv_moe);

    // Non-backbone layer 40 keeps f32 L.moe + glue.exchange_f32 on world=1 and world=4 (no dtype mismatch).
    for ([_]u32{ 1, 4 }) |world| {
        const cs_nb = try block.emit(a, &c, &w, .{ .format = .release_fp8, .world = world }, &.{40}, 1, 0, false);
        var saw_ex_f32 = false;
        for (cs_nb) |call| if (call.glue and std.mem.eql(u8, call.name, "glue.exchange_f32")) {
            try t.expectEqual(calls.Dt.f32, call.args[0].arg.t.dt);
            saw_ex_f32 = true;
        };
        try t.expect(saw_ex_f32);
    }
}

test "P10 cross-layer gathered compressed-KV reuse reduces 38 paged gathers to 8 across DeepSeek-V4.1 40-layer decode & prefill" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try widths(a);
    const c: Config = .{};

    // 1. Verify exact DeepSeek-V4.1 topology: 38 compressed layers, 8 index groups, 30 `.reuse` layers sharing kv_sources={2,8,14,20}.
    var all_layers: [40]u32 = undefined;
    var compressed_count: usize = 0;
    var index_count: usize = 0;
    var reuse_count: usize = 0;
    for (0..40) |i| {
        const L: u32 = @intCast(i);
        all_layers[i] = L;
        if (c.compressRatio(L) > 0) compressed_count += 1;
        switch (c.mode(L)) {
            .full, .reindex => index_count += 1,
            .reuse => reuse_count += 1,
            .swa => {},
        }
    }
    try t.expectEqual(@as(usize, 38), compressed_count);
    try t.expectEqual(@as(usize, 8), index_count);
    try t.expectEqual(@as(usize, 30), reuse_count);

    // 2. Decode (n=4, start=8192, paged non-split pool, kv_reuse_gather=true):
    //    MUST emit exactly 8 `glue.kx_local` gathers, and all 38 compressed attention calls MUST bind `w.kx.local` / `w.kx.ltok` with PSH=0!
    const pool_opts: block.Pool = .{ .comp_pages = 64, .ik_pages = 64, .pts = 64, .split = false };
    const opts_on: block.Options = .{ .limit = 16384, .rope_rows = 16384, .pool = pool_opts, .kv_reuse_gather = true };
    const dec_calls = try block.emit(a, &c, &w, opts_on, &all_layers, 4, 8192, false);
    var local_gathers: usize = 0;
    var local_attns: usize = 0;
    var paged_attns: usize = 0;
    for (dec_calls) |call| {
        if (call.glue and std.mem.eql(u8, call.name, "glue.kx_local")) {
            local_gathers += 1;
        } else if (std.mem.eql(u8, call.name, "tf_dsv41_attn_cuda_v1.attn")) {
            const cv = call.args[1].arg.t.role;
            if (cv == .empty) continue; // SWA-only layers L0..L1
            const cs = call.args[2].arg.t.role;
            const tok = call.args[3].arg.t.role;
            const pt = call.args[11].arg.t.role;
            const psh = call.args[20].arg.i;
            if (cv == .buf and std.mem.eql(u8, cv.buf, "w.kx.local.v")) {
                try t.expect(cs == .buf and std.mem.eql(u8, cs.buf, "w.kx.local.s"));
                try t.expectEqual(@as(i64, 576), call.args[1].arg.t.stride[0]);
                try t.expectEqual(@as(i64, 8), call.args[2].arg.t.stride[0]);
                try t.expect(tok == .buf and std.mem.eql(u8, tok.buf, "w.kx.ltok"));
                try t.expect(pt == .empty);
                try t.expectEqual(@as(i64, 0), psh);
                local_attns += 1;
            } else {
                paged_attns += 1;
            }
        }
    }
    try t.expectEqual(@as(usize, 8), local_gathers);
    try t.expectEqual(@as(usize, 38), local_attns);
    try t.expectEqual(@as(usize, 0), paged_attns);

    // 3. Short context (end <= ratio * 512) and disabled (`kv_reuse_gather = false`) emit 0 `glue.kx_local` calls.
    const short_calls = try block.emit(a, &c, &w, opts_on, &all_layers, 4, 100, false);
    for (short_calls) |call| try t.expect(!std.mem.eql(u8, call.name, "glue.kx_local"));
    const off_calls = try block.emit(a, &c, &w, .{ .limit = 16384, .rope_rows = 16384, .pool = pool_opts, .kv_reuse_gather = false }, &all_layers, 4, 8192, false);
    for (off_calls) |call| try t.expect(!std.mem.eql(u8, call.name, "glue.kx_local"));

    // 4. Prefill (`block_prefill_attn.zig`): n=32 (<= 64) at start=8192 emits exactly 8 `glue.kx_local` gathers across all 40 layers,
    //    and all 38 compressed `_fused` calls read `w.kx.local.v` (cvs=576, div16!) / `w.kx.local.s` (css=8) / `w.kx.ltok` with PT=.none, PSH=0!
    //    And n=128 (> 64) cleanly falls back to paged reads with 0 `glue.kx_local` calls.
    for (0..40) |i| try w.gm.put(a, @intCast(i), .{ (1 << 4) | (1 << 6) | (1 << 8), (1 << 4) | (1 << 10) });
    const pf_calls = try @import("block_prefill.zig").emitPrefill(a, &c, &w, opts_on, &all_layers, 32, 8192, false);
    var pf_gathers: usize = 0;
    var pf_local_fused: usize = 0;
    for (pf_calls) |call| {
        if (call.glue and std.mem.eql(u8, call.name, "glue.kx_local")) pf_gathers += 1;
        if (std.mem.eql(u8, call.name, "_fused")) {
            var comp = false;
            var cv_local = false;
            var cs_local = false;
            var cvs_576 = false;
            var css_8 = false;
            var pt_none = false;
            var psh_zero = false;
            for (call.args) |named| {
                if (std.mem.eql(u8, named.name, "COMP")) comp = named.arg.b;
                if (std.mem.eql(u8, named.name, "CV")) cv_local = named.arg.t.role == .buf and std.mem.eql(u8, named.arg.t.role.buf, "w.kx.local.v");
                if (std.mem.eql(u8, named.name, "CSC")) cs_local = named.arg.t.role == .buf and std.mem.eql(u8, named.arg.t.role.buf, "w.kx.local.s");
                if (std.mem.eql(u8, named.name, "cvs")) cvs_576 = named.arg.i == 576;
                if (std.mem.eql(u8, named.name, "css")) css_8 = named.arg.i == 8;
                if (std.mem.eql(u8, named.name, "PT")) pt_none = named.arg == .none;
                if (std.mem.eql(u8, named.name, "PSH")) psh_zero = named.arg.i == 0;
            }
            if (comp) {
                try t.expect(cv_local and cs_local and cvs_576 and css_8 and pt_none and psh_zero);
                pf_local_fused += 1;
            }
        }
    }
    try t.expectEqual(@as(usize, 8), pf_gathers);
    try t.expectEqual(@as(usize, 38), pf_local_fused);

    const pf_big_calls = try @import("block_prefill.zig").emitPrefill(a, &c, &w, opts_on, &all_layers, 128, 8192, false);
    for (pf_big_calls) |call| try t.expect(!std.mem.eql(u8, call.name, "glue.kx_local"));
}

test "MTP mixed expert widths (routed k2=8, shared k2=16) fall back cleanly to bit-exact upstream grouped kernel" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c: Config = .{};
    var w = try widths(a);

    try t.expectEqual([2]i64{ 8, 8 }, try block.groupedK2Range(8, 8));
    try t.expectEqual([2]i64{ 2, 10 }, try block.groupedK2Range(2, 10));
    try t.expectEqual([2]i64{ 2, 16 }, try block.groupedK2Range(8, 16));
    try t.expectEqual([2]i64{ 2, 16 }, try block.groupedK2Range(2, 16));
    try t.expectError(error.NoInstance, block.groupedK2Range(1, 8));
    try t.expectError(error.NoInstance, block.groupedK2Range(10, 8));
    try t.expectError(error.NoInstance, block.groupedK2Range(8, 17));

    // Simulate exllamav3 -mb 4 -hq 2 on MTP layer 40: routed k2=8, shared_experts k2=16 -> range [8, 16].
    try w.experts.put(a, 40, .{ .{ 8, 16 }, .{ 8, 16 } });
    for ([_]bool{ false, true }) |x3ld_epi| {
        const cs = try block.emit(a, &c, &w, .{ .x3ld_epi = x3ld_epi }, &.{40}, 1, 0, false);
        var grouped_calls: usize = 0;
        var x3ld_calls: usize = 0;
        var epilogues: usize = 0;
        for (cs) |call| {
            if (std.mem.eql(u8, call.name, "tensorfold_exl3_experts_v1.grouped")) {
                grouped_calls += 1;
                try t.expectEqual(@as(i64, 2), call.args[16].arg.i); // cb=mul1
                try t.expectEqual(@as(i64, 8), call.args[17].arg.i); // nt=8
                try t.expectEqual(@as(i64, 4), call.args[18].arg.i); // warps=4
                try t.expectEqual(@as(i64, 1), call.args[19].arg.i); // pf=1
                try t.expectEqual(@as(i64, 2), call.args[20].arg.i); // lo=2
                try t.expectEqual(@as(i64, 16), call.args[21].arg.i); // hi=16
            } else if (std.mem.startsWith(u8, call.name, "tf_dsv41_x3ld")) {
                x3ld_calls += 1;
            } else if (std.mem.eql(u8, call.name, "tensorfold_exl3_experts_v1.gateup_epilogue") or
                std.mem.eql(u8, call.name, "tensorfold_exl3_experts_v1.down_combine"))
            {
                epilogues += 1;
            }
        }
        try t.expectEqual(@as(usize, 2), grouped_calls);
        try t.expectEqual(@as(usize, 0), x3ld_calls);
        try t.expectEqual(@as(usize, 2), epilogues);
    }

    // Standard layer 0 within k2 <= 12 keeps tf_dsv41_x3ld_v1.grouped unchanged.
    const cs_std = try block.emit(a, &c, &w, .{}, &.{0}, 1, 0, false);
    var std_x3ld: usize = 0;
    var std_up: usize = 0;
    for (cs_std) |call| {
        if (std.mem.eql(u8, call.name, "tf_dsv41_x3ld_v1.grouped")) std_x3ld += 1;
        if (std.mem.eql(u8, call.name, "tensorfold_exl3_experts_v1.grouped")) std_up += 1;
    }
    try t.expectEqual(@as(usize, 2), std_x3ld);
    try t.expectEqual(@as(usize, 0), std_up);

    // Out-of-range k2 (hi=17) still refuses cleanly with error.NoInstance.
    try w.experts.put(a, 40, .{ .{ 8, 17 }, .{ 8, 16 } });
    try t.expectError(error.NoInstance, block.emit(a, &c, &w, .{}, &.{40}, 1, 0, false));
}

test "P3 Step 2: TF_DSV41_PREFILL_L2_STRIP lowers prefill wo_a/wo_b and release shared+combine into L2 strips with 0 NCCL splits" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c: Config = .{};
    var w: block.Widths = .{};
    const L: u32 = 0;
    try w.release.put(a, "L0.attn.wq_a", .fp8);
    try w.release.put(a, "L0.attn.wkv", .fp8);
    try w.release.put(a, "L0.attn.wq_b", .fp8);
    for (0..4) |g| try w.release.put(a, try std.fmt.allocPrint(a, "L0.attn.wo_a.{d}", .{g}), .fp8);
    try w.release.put(a, "L0.attn.wo_b", .fp8);
    try w.release.put(a, "L0.moe.shared.0.w1", .fp8);
    try w.release.put(a, "L0.moe.shared.0.w3", .fp8);
    try w.release.put(a, "L0.moe.shared.0.w2", .fp8);

    const opts_strip: block.Options = .{
        .format = .release_fp8,
        .world = 2,
        .rank = 0,
        .limit = 16384,
        .rope_rows = 16384,
        .prefill_l2_strip = 256,
    };
    const pf_calls = try @import("block_prefill.zig").emitPrefill(a, &c, &w, opts_strip, &.{L}, 512, 0, false);
    var wo_b_calls: usize = 0;
    var combine_calls: usize = 0;
    var exchange_rows_calls: usize = 0;
    var whole_exchanges: usize = 0;
    for (pf_calls) |call| {
        if (call.glue and std.mem.eql(u8, call.name, "glue.exchange_rows")) exchange_rows_calls += 1;
        if (call.glue and std.mem.eql(u8, call.name, "glue.exchange")) whole_exchanges += 1;
        if (std.mem.eql(u8, call.name, "tf_dsv41_rel_v1.fp8")) {
            const w_role = call.args[2].arg.t.role;
            if (w_role == .weight and std.mem.eql(u8, w_role.weight, "L0.attn.wo_b.w")) {
                try t.expectEqual(@as(i64, 256), call.args[0].arg.t.shape[0]);
                wo_b_calls += 1;
            }
        }
        if (std.mem.eql(u8, call.name, "tf_dsv41_rel_v1.combine")) {
            try t.expectEqual(@as(i64, 256), call.args[1].arg.t.shape[0]);
            combine_calls += 1;
        }
    }
    try t.expectEqual(@as(usize, 2), wo_b_calls);
    try t.expectEqual(@as(usize, 2), combine_calls);
    try t.expectEqual(@as(usize, 0), exchange_rows_calls);
    try t.expectEqual(@as(usize, 2), whole_exchanges);
}
