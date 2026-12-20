//! TF_DSV41_COPY_SKIP_DRAFT (PR #8046's bar): a verbatim copy carries its slot's window without a DSpark ask.
const std = @import("std");
const core_lanes = @import("lanes");
const costs_mod = @import("costs.zig");
const lookup = @import("lookup.zig");
const twin_mod = @import("twin.zig");
const lanes_mod = @import("lanes.zig");

const gpa = std.testing.allocator;
const t_ = std.testing;

const block10 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
const cont8 = [_]u32{ 20, 21, 22, 23, 24, 25, 26, 27 };

test "copy skip: the bar takes a 10-token match and min(asked, 6) copied tokens, never a single-token loop" {
    const h = block10 ++ cont8 ++ block10;
    try t_.expect(lookup.skipsDrafter(&h, 10, 16, &cont8));
    try t_.expect(lookup.skipsDrafter(&h, 10, 3, cont8[0..3])); // asked 3: three copied tokens are enough
    try t_.expect(!lookup.skipsDrafter(&h, 9, 16, &cont8)); // one context token short
    try t_.expect(!lookup.skipsDrafter(&h, 10, 16, cont8[0..5])); // a copy shorter than min(16, 6)
    try t_.expect(!lookup.skipsDrafter(&h, 10, 0, &cont8));
    try t_.expect(!lookup.skipsDrafter(h[0..9], 10, 16, &cont8)); // history shorter than the bar
    const loop: [30]u32 = @splat(3);
    try t_.expect(!lookup.skipsDrafter(&loop, 30, 16, loop[0..16]));
    // a real match whose last ten tokens loop the anchor, or a copy that only repeats it
    const tail = block10 ++ @as([12]u32, @splat(7));
    try t_.expect(!lookup.skipsDrafter(&tail, 12, 16, &cont8));
    try t_.expect(!lookup.skipsDrafter(&h, 10, 8, &@as([8]u32, @splat(10))));
}

test "copy skip: the planner marks a served verbatim copy only with skip_draft, and only at the asked context" {
    var verify = [_]f64{ 42, 47, 52, 57, 62, 67, 72, 77, 82, 87, 92, 97, 102, 107, 112, 117 };
    const c: costs_mod.Costs = .{ .verify = &verify, .draft = 5.6 };
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    for (0..24) |i| try prompt.append(gpa, @intCast(100 + i));
    try prompt.appendSlice(gpa, &.{ 1, 2 });
    for (0..12) |i| try prompt.append(gpa, @intCast(100 + i)); // a 12-token verbatim match, 12 tokens follow it
    for ([_]bool{ false, true }) |on| {
        const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true, .skip_draft = on }, &c, true);
        var x = try lookup.Proposer.init(&pl, gpa, prompt.items, &.{});
        defer x.deinit();
        const p = x.proposer();
        try t_.expect(lookup.Proposer.of(p) == &x);
        try t_.expect(!x.skipsDraft(prompt.items.len)); // not asked yet
        const ds = try p.propose(prompt.items, 15);
        try t_.expect(x.req.kind == .lookup and ds.len >= 6 and ds[0] == 112);
        try t_.expectEqual(on, x.skipsDraft(prompt.items.len));
        try t_.expect(!x.skipsDraft(prompt.items.len + 1)); // another context: not this decision
        p.round(@intCast(ds.len + 1), 0);
        try t_.expect(!x.skipsDraft(prompt.items.len));
    }
    // no verbatim copy: DSpark drafts, nothing to skip
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true, .skip_draft = true }, &c, true);
    var x = try lookup.Proposer.init(&pl, gpa, &.{ 5, 6, 7, 8, 9 }, &.{});
    defer x.deinit();
    _ = try x.proposer().propose(&.{ 5, 6, 7, 8, 9 }, 15);
    try t_.expect(x.req.kind == .dspark and !x.skipsDraft(5));
}

const Outcome = struct {
    out: [2][]u32,
    passes: u64,
    skips: u64,
    fn deinit(o: Outcome) void {
        for (o.out) |x| gpa.free(x);
    }
};

/// Lanes over the twin: stream 0 repeats a span verbatim (lookup proposer); with `two`, stream 1 has no copies.
fn run(skip: bool, sampling: ?core_lanes.Sampling, two: bool) !Outcome {
    const t = try twin_mod.Twin.init(gpa, .{ .bigram = 12.0, .head = 0.0 }, 3);
    defer t.deinit();
    const d = try twin_mod.Drafter.init(gpa, t, 3);
    defer d.deinit();
    d.check_ring = true; // every pass reads exactly the committed rows: a skipped slot's ring caught up on resume
    var c = try costs_mod.defaults(gpa, 64);
    defer c.deinit(gpa);
    for (c.verify, 0..) |*v, i| v.* = 20.0 + 0.01 * @as(f64, @floatFromInt(i));
    c.draft = 5.6;
    const x = try lanes_mod.Lanes.init(gpa, t.target(), d.pass(), c, .{ .shape = d.shape, .slots = 2 });
    defer x.deinit();
    const base = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const serial_run = try t.serial(2, &base, 24, sampling, null);
    defer gpa.free(serial_run);
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    try prompt.appendSlice(gpa, &base);
    try prompt.appendSlice(gpa, serial_run[0..16]);
    try prompt.appendSlice(gpa, &base);
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true, .skip_draft = skip }, &x.policy.depth.costs, true);
    var prop = try lookup.Proposer.init(&pl, gpa, prompt.items, &.{});
    defer prop.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cfg = try core_lanes.Config.init(gpa, try x.model(arena.allocator(), 64), 16, 15);
    defer cfg.deinit(gpa);
    var clock: core_lanes.fake.FixedClock = .{};
    var e = core_lanes.Engine.init(gpa, &cfg, x.backend(), clock.clock());
    defer e.deinit();
    x.attach(&e);
    var s0 = try core_lanes.Stream.init(gpa, .{ .id = "s0", .prompt = prompt.items, .max_new = 40, .sampling = sampling, .drafts = true, .proposer = prop.proposer() });
    defer s0.deinit(gpa);
    var s1 = try core_lanes.Stream.init(gpa, .{ .id = "s1", .prompt = &.{ 31, 7, 19, 2, 44, 13 }, .max_new = 40, .sampling = sampling, .drafts = true });
    defer s1.deinit(gpa);
    try e.addStream(&s0);
    if (two) try e.addStream(&s1);
    var steps: usize = 0;
    while (e.activeCount() > 0) : (steps += 1) {
        try e.step();
        if (steps > 1000) return error.TooManySteps;
    }
    const all = [_]*core_lanes.Stream{ &s0, &s1 };
    for (all[0..if (two) 2 else 1]) |s| {
        const want = try t.serial(0, s.prompt(), 40, sampling, null);
        defer gpa.free(want);
        try t_.expectEqualSlices(u32, want, s.emitted());
    }
    return .{ .out = .{ try gpa.dupe(u32, s0.emitted()), try gpa.dupe(u32, s1.emitted()) }, .passes = d.passes, .skips = x.copy_skips };
}

test "copy skip: mixed-slot rounds stay exact, the copying slot asks no DSpark, its ring catches up when it resumes" {
    for ([_]?core_lanes.Sampling{ null, .{ .temperature = 0.85, .top_p = 0.9, .top_k = 4, .seed = 42 } }) |sampling| {
        const off = try run(false, sampling, true);
        defer off.deinit();
        const on = try run(true, sampling, true);
        defer on.deinit();
        try t_.expectEqual(@as(u64, 0), off.skips);
        try t_.expect(on.skips > 0);
        try t_.expect(on.passes <= off.passes);
        for (off.out, on.out) |a, b| try t_.expectEqualSlices(u32, a, b);
    }
}

test "copy skip: a round whose only slot copies runs no DSpark pass at all" {
    const off = try run(false, null, false);
    defer off.deinit();
    const on = try run(true, null, false);
    defer on.deinit();
    try t_.expect(on.skips > 0);
    try t_.expect(on.passes < off.passes);
    try t_.expectEqualSlices(u32, off.out[0], on.out[0]);
}
