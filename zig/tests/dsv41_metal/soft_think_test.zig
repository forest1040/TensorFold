//! Soft thinking on the Metal target: tree, chain, forced and drafted windows give the same rows and replies.
const std = @import("std");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const fs = @import("fixture_serve.zig");
const ff = @import("fixture_fwd.zig");
const serve_test = @import("serve_test.zig");

const iface = host.iface;
const lanes = host.lanes;
const Ask = serve_test.Ask;
const Knobs = @FieldType(@FieldType(pkg.target.Target, "soft"), "cfg");
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;
const seed = 71;
const close_id = 202;
const max = 64;

/// The tiny model with one slot and `</think>` inside its vocabulary; `gpu` null: soft thinking off.
fn open(gpu: ?bool) !*pkg.serve.Metal {
    const m = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false });
    errdefer fs.close(m);
    const t = m.t;
    @constCast(t.env.c).think_close = close_id;
    if (gpu) |g| t.soft = try @TypeOf(t.soft).initWithKnobs(t.env.device, t.env.c, t.env.model.top.embed, 1, .{ .enabled = true, .alpha = 0.7, .mode = .dynamic, .use_gpu = g });
    return m;
}

/// A prompt that leaves thinking open.
fn prompt() ![]u32 {
    const p = try ff.ids(gpa, &fs.config(), 90, 44);
    for (p) |*id| id.* %= 190; // below the control tokens
    p[p.len - 2] = fs.config().assistant;
    p[p.len - 1] = fs.config().think_open;
    return p;
}

/// One reply driven by hand: windows of given tokens at the next position, then a kept path.
const Drive = struct {
    m: *pkg.serve.Metal,
    at: u64,
    out: [max]u32 = undefined,

    fn start(m: *pkg.serve.Metal, p: []const u32) !Drive {
        var d: Drive = .{ .m = m, .at = p.len };
        d.out[0] = try m.t.target().prefill(0, p, null, p.len);
        return d;
    }

    fn step(d: *Drive, toks: []const u32, parents: ?[]const i32, path: []const u32) !void {
        var draws: [max]u64 = undefined;
        for (0..toks.len) |r| draws[r] = if (r == 0) d.at + 1 else draws[if (parents) |ps| @intCast(ps[r]) else r - 1] + 1;
        var outs = [_][]u32{d.out[0..toks.len]};
        const t = d.m.t.target();
        try t.window(&.{.{ .slot = 0, .start = d.at, .tokens = toks, .parents = parents, .draws = draws[0..toks.len], .sampling = null }}, &outs);
        try t.keep(0, path);
        d.at += path.len;
    }

    fn row(d: *Drive, r: u32) []const u16 {
        const tp = d.m.t.target().taps(0);
        const i = if (tp.map) |map| map[r] else r;
        return @as([*]const u16, @ptrFromInt(tp.address))[@as(usize, i) * tp.stride ..][0..tp.stride];
    }

    fn state(d: *Drive) *@TypeOf(d.m.t.slots[0].soft) {
        return &d.m.t.slots[0].soft;
    }
};

/// The tree on `a`, its kept path as a chain on `b`: the same choices, taps, thinking state and next mixture.
fn same(a: *Drive, b: *Drive, toks: []const u32, parents: []const i32, path: []const u32) !void {
    var line: [max]u32 = undefined;
    var rows: [max]u32 = undefined;
    for (path, 0..) |r, i| {
        line[i] = toks[r];
        rows[i] = @intCast(i);
    }
    try a.step(toks, parents, path);
    try b.step(line[0..path.len], null, rows[0..path.len]);
    for (path, 0..) |r, i| {
        try testing.expectEqual(b.out[i], a.out[r]);
        try testing.expectEqualSlices(u16, b.row(@intCast(i)), a.row(r));
    }
    const x = a.state();
    const y = b.state();
    try testing.expectEqual(y.kept, x.kept);
    try testing.expectEqual(y.next, x.next);
    try testing.expectEqual(y.soft_steps, x.soft_steps);
    try testing.expectEqual(y.pending.mode, x.pending.mode);
    try testing.expectEqualSlices(u32, y.pending.ids[0..y.pending.k], x.pending.ids[0..x.pending.k]);
    a.out[0] = a.out[path[path.len - 1]];
    b.out[0] = b.out[path.len - 1];
}

test "dsv41 metal soft think: tree windows == their kept path as a chain, in and after thinking (GPU and CPU mixtures)" {
    const p = try prompt();
    defer gpa.free(p);
    for ([_]bool{ true, false }) |gpu| {
        const ma = try open(gpu);
        defer fs.close(ma);
        const mb = try open(gpu);
        defer fs.close(mb);
        var a = try Drive.start(ma, p);
        var b = try Drive.start(mb, p);
        // a main chain and a branch from row 0; the kept path is each in turn, and a lone row between trees
        for (0..6) |r| {
            const k: u32 = @intCast(10 * r);
            const toks = [_]u32{ a.out[0], 20 + k, 21 + k, 22 + k, 23 + k };
            const path: []const u32 = if (r % 3 == 0) &.{ 0, 1, 2 } else if (r % 3 == 1) &.{ 0, 3, 4 } else &.{0};
            try same(&a, &b, &toks, &.{ -1, 0, 1, 0, 3 }, path);
        }
        const steps = a.state().soft_steps;
        try testing.expect(steps >= 4 and a.state().next.on);
        // branches past one launch's rows: every launch's copy of row 0 carries the mixture
        var toks: [50]u32 = undefined;
        var parents: [50]i32 = undefined;
        var path: [35]u32 = undefined;
        for (&toks, &parents, 0..) |*t, *q, i| {
            t.* = if (i == 0) a.out[0] else @intCast(100 + i);
            q.* = if (i == 40) 29 else @as(i32, @intCast(i)) - 1;
        }
        for (&path, 0..) |*r, i| r.* = @intCast(if (i < 30) i else i + 10);
        const launches = ma.t.stats.launches;
        const soft = a.state().pending.mode != 0;
        try same(&a, &b, &toks, &parents, &path);
        try testing.expectEqual(launches + 2, ma.t.stats.launches);
        try testing.expect(soft and a.state().soft_steps == steps + 1);
        // the engine forces </think> over the last choice: the trees after it are discrete, their thinking stays closed
        try testing.expect(a.state().pending.mode != 0);
        const chain = [_]u32{0};
        try a.step(&.{close_id}, null, &chain);
        try b.step(&.{close_id}, null, &chain);
        for (0..3) |r| {
            const k: u32 = @intCast(10 * r);
            try same(&a, &b, &.{ a.out[0], 30 + k, 31 + k, 32 + k, 33 + k }, &.{ -1, 0, 1, 0, 3 }, &.{ 0, 3, 4 });
            try testing.expect(!a.state().next.on and a.state().soft_steps == steps + 1);
        }
    }
}

test "dsv41 metal soft think: a tree's rows leave thinking early as their kept path does as a chain" {
    const p = try prompt();
    defer gpa.free(p);
    const knobs: Knobs = .{ .enabled = true, .alpha = 0.7, .mode = .dynamic, .margin_max = 1e6, .close_gap = 1e6, .close_min_steps = 2 };
    for ([_][]const u32{ &.{ 0, 1, 2 }, &.{ 0, 3, 4 } }) |path| {
        const ma = try openWith(1, false, knobs);
        defer fs.close(ma);
        const mb = try openWith(1, false, knobs);
        defer fs.close(mb);
        var a = try Drive.start(ma, p);
        var b = try Drive.start(mb, p);
        const first = [_]u32{ a.out[0], 20, 21, 22, 23 };
        try a.step(&first, &.{ -1, 0, 1, 0, 3 }, path);
        try b.step(&.{ first[0], first[path[1]], first[path[2]] }, null, &.{ 0, 1, 2 });
        // one thinking token at row 0, two and more on both branches
        try testing.expect(a.out[0] != close_id and std.mem.allEqual(u32, a.out[1..5], close_id));
        for (path, 0..) |r, i| try testing.expectEqual(b.out[i], a.out[r]);
        try testing.expect(!a.state().next.on);
        try testing.expectEqual(b.state().next, a.state().next);
    }
}

test "dsv41 metal soft think: a tree right after a soft window embeds its own tokens, not that window's mixture" {
    const p = try prompt();
    defer gpa.free(p);
    const ma = try open(true);
    defer fs.close(ma);
    const mb = try open(true);
    defer fs.close(mb);
    var a = try Drive.start(ma, p);
    var b = try Drive.start(mb, p);
    const first = a.out[0];
    try a.step(&.{first}, null, &.{0});
    try b.step(&.{first}, null, &.{0});
    try testing.expectEqual(@as(u64, 1), a.state().soft_steps);
    try same(&a, &b, &.{ close_id, 20, 21, 22 }, &.{ -1, 0, 1, 0 }, &.{ 0, 1, 2 });
    try testing.expect(!a.state().next.on and a.state().soft_steps == 1);
}

test "dsv41 metal soft think: a forced token runs as with soft thinking off; the chosen one does not" {
    const p = try prompt();
    defer gpa.free(p);
    const ma = try open(true);
    defer fs.close(ma);
    const mb = try open(null);
    defer fs.close(mb);
    for ([_]bool{ true, false }) |forced| {
        var a = try Drive.start(ma, p);
        var b = try Drive.start(mb, p);
        try testing.expectEqual(b.out[0], a.out[0]);
        try testing.expect(a.state().pending.mode != 0);
        const tok = if (forced) (a.out[0] + 1) % 190 else a.out[0];
        try a.step(&.{tok}, null, &.{0});
        try b.step(&.{tok}, null, &.{0});
        try testing.expectEqual(forced, std.mem.eql(u16, a.row(0), b.row(0)));
        try testing.expectEqual(@as(u64, @intFromBool(!forced)), a.state().soft_steps);
        ma.t.target().release(0);
        mb.t.target().release(0);
    }
}

test "dsv41 metal soft think: a 40-row window == the same rows eight at a time" {
    const p = try prompt();
    defer gpa.free(p);
    const ma = try open(true);
    defer fs.close(ma);
    const mb = try open(true);
    defer fs.close(mb);
    var a = try Drive.start(ma, p);
    var b = try Drive.start(mb, p);
    var toks: [40]u32 = undefined;
    var rows: [40]u32 = undefined;
    for (&toks, &rows, 0..) |*t, *r, i| {
        t.* = if (i == 0) a.out[0] else @intCast((37 * i + 5) % 190);
        r.* = @intCast(i);
    }
    try a.step(&toks, null, &rows);
    for (0..5) |w| {
        if (w > 0) try testing.expect(b.state().pending.rep_id != toks[8 * w]); // its row 0 is no choice, so discrete
        try b.step(toks[8 * w ..][0..8], null, rows[0..8]);
        for (0..8) |i| try testing.expectEqualSlices(u16, b.row(@intCast(i)), a.row(@intCast(8 * w + i)));
    }
    try testing.expectEqual(b.state().kept, a.state().kept);
    try testing.expectEqual(b.state().pending.rep_id, a.state().pending.rep_id);
}

/// The tiny model with drafts, serving soft thinking under `knobs`.
fn openWith(slots: u32, drafts: bool, knobs: Knobs) !*pkg.serve.Metal {
    const m = try fs.open(gpa, io, seed, .{ .slots = slots, .drafts = drafts });
    errdefer fs.close(m);
    const t = m.t;
    @constCast(t.env.c).think_close = close_id;
    t.soft = try @TypeOf(t.soft).initWithKnobs(t.env.device, t.env.c, t.env.model.top.embed, slots, knobs);
    return m;
}

test "dsv41 metal soft think: drafted == draft:false through LaneHost, greedy and sampled, chains and trees" {
    const p = try prompt();
    defer gpa.free(p);
    const q = try prompt();
    defer gpa.free(q);
    for (q[0 .. q.len - 2], 0..) |*id, i| id.* = @intCast(20 + i % 5); // a context that copies
    const hot: host.api.Sampling = .{ .seed = 77, .temperature = 0.7, .top_k = 0, .top_p = 1.0 };
    var hotter = hot; // over the temperature that still mixes: drafted from its first thought on
    hotter.temperature = 1.2;
    const asks = [_]Ask{ .{ .prompt = p, .max = 72 }, .{ .prompt = q, .max = 72 }, .{ .prompt = q, .max = 72, .sampling = hot }, .{ .prompt = q, .max = 72, .sampling = hotter } };
    var plain_asks = asks;
    for (&plain_asks) |*k| k.drafts = false;
    const all: f32 = 1e6; // any row with this gap closes thinking at the first step the minimum allows
    const cases = [_]Knobs{
        .{ .enabled = true, .alpha = 0.7, .mode = .segment, .close_gap = all, .close_min_steps = 30 },
        .{ .enabled = true, .alpha = 0.7, .mode = .segment, .step_decay = .{ .start = 4, .end = 12 }, .close_gap = all, .close_min_steps = 50 },
        .{ .enabled = true, .alpha = 0.7, .mode = .dynamic, .margin_max = 0.4 },
        .{ .enabled = true, .alpha = 0.7, .mode = .dynamic, .margin_max = 0.05, .close_gap = all, .close_min_steps = 41 },
    };
    for (cases, 0..) |knobs, at| for ([_]u32{ 0, 2 }) |siblings| {
        const m = try openWith(1, true, knobs);
        var md = m.model();
        if (siblings > 0) md.trees = .{ .siblings = siblings, .sib_rows = 4, .dup = .{ .ms = 0.0, .rows = true } };
        const s = try serve_test.Served.open(gpa, io, md, ".", null);
        defer serve_test.Served.close(s);
        var none: u64 = 0;
        var plain: [asks.len][]u32 = undefined;
        try serve_test.serve(s.engine(), &plain_asks, false, &plain, &none);
        defer serve_test.freeAll(&plain);
        const soft = m.t.soft.total_soft_injections;
        var drafted: u64 = 0;
        var got: [asks.len][]u32 = undefined;
        try serve_test.serve(s.engine(), &asks, false, &got, &drafted);
        defer serve_test.freeAll(&got);
        const bad = serve_test.same(&plain, &got);
        const again = m.t.soft.total_soft_injections - soft;
        serve_test.say(bad == 0, "soft think case {d}, {d} siblings: {d} of {d} drafted replies differ; {d} soft steps plain, {d} drafted, {d} drafted rows, {d} windows cut back", .{ at, siblings, bad, asks.len, soft, again, drafted, m.t.stats.rewinds });
        try testing.expectEqual(@as(usize, 0), bad);
        try testing.expectEqual(soft, again);
        try testing.expect(soft > 0 and none == 0 and drafted > 0);
        if (knobs.close_gap != null) for (got) |r| try testing.expect(std.mem.indexOfScalar(u32, r, close_id) != null);
    };
}

/// Speculative soft thinking that keeps a draft only on the target's own mixture.
const exact: Knobs = .{ .enabled = true, .alpha = 0.7, .rms_mode = .pre, .mode = .speculative, .spec_metric = .exact, .levels = 4 };

test "dsv41 metal soft think: drafts on the target's own mixtures land in one window as one row at a time; others stop" {
    const p = try prompt();
    defer gpa.free(p);
    const ma = try openWith(1, false, exact);
    defer fs.close(ma);
    var a = try Drive.start(ma, p);
    const n = 6;
    var toks: [n]u32 = undefined;
    var picks: [n]u32 = undefined;
    var specs: [n]@TypeOf(a.state().pending) = undefined;
    var taps: [n][]u16 = undefined;
    var mixed: usize = 0;
    for (&toks, &picks, &specs, &taps) |*tok, *pick, *sp, *tap| {
        tok.* = a.out[0];
        try a.step(&.{tok.*}, null, &.{0});
        pick.* = a.out[0];
        sp.* = a.state().pending;
        tap.* = try gpa.dupe(u16, a.row(0));
        mixed += @intFromBool(sp.mode != 0);
    }
    defer for (taps) |x| gpa.free(x);
    try testing.expect(mixed >= 3);
    for ([_]?usize{ null, 2 }) |off| {
        const mb = try openWith(1, false, exact);
        defer fs.close(mb);
        var b = try Drive.start(mb, p);
        var drafted = specs;
        if (off) |r| drafted[r].weights[0] += 0.25;
        b.state().recordDraftSpecs(mb.t.env.c, b.at, toks[0], toks[1..], drafted[0 .. n - 1]);
        var out: [n]u32 = undefined;
        var outs = [_][]u32{&out};
        var draws: [n]u64 = undefined;
        for (&draws, 0..) |*d, r| d.* = b.at + 1 + r;
        var stops: [n]bool = @splat(true);
        try mb.t.target().window(&.{.{ .slot = 0, .start = b.at, .tokens = &toks, .parents = null, .draws = &draws, .sampling = null, .stops = &stops }}, &outs);
        for (stops, 0..) |stop, r| try testing.expectEqual(off != null and r == off.?, stop);
        for (0..if (off) |r| r + 1 else n) |r| {
            try testing.expectEqual(picks[r], out[r]);
            try testing.expectEqualSlices(u16, taps[r], b.row(@intCast(r)));
        }
    }
}

test "dsv41 metal soft think: speculative with the exact gate: drafted == draft:false, together == alone" {
    const p = try prompt();
    defer gpa.free(p);
    const q = try prompt();
    defer gpa.free(q);
    for (q[0 .. q.len - 2], 0..) |*id, i| id.* = @intCast(20 + i % 5);
    const hot: host.api.Sampling = .{ .seed = 77, .temperature = 0.7, .top_k = 0, .top_p = 1.0 };
    const asks = [_]Ask{ .{ .prompt = p, .max = 72 }, .{ .prompt = q, .max = 72 }, .{ .prompt = q, .max = 72, .sampling = hot } };
    var plain_asks = asks;
    for (&plain_asks) |*k| k.drafts = false;
    var closing = exact;
    closing.close_gap = 1e6;
    closing.close_min_steps = 30;
    var fine = exact;
    fine.levels = 16;
    for ([_]Knobs{ exact, closing, fine }, 0..) |knobs, at| {
        const m = try openWith(2, true, knobs);
        const s = try serve_test.Served.open(gpa, io, m.model(), ".", null);
        defer serve_test.Served.close(s);
        var none: u64 = 0;
        var plain: [asks.len][]u32 = undefined;
        try serve_test.serve(s.engine(), &plain_asks, false, &plain, &none);
        defer serve_test.freeAll(&plain);
        const soft = m.t.soft.total_soft_injections;
        for ([_]bool{ false, true }) |together| {
            var drafted: u64 = 0;
            var got: [asks.len][]u32 = undefined;
            try serve_test.serve(s.engine(), &asks, together, &got, &drafted);
            defer serve_test.freeAll(&got);
            const bad = serve_test.same(&plain, &got);
            serve_test.say(bad == 0, "exact speculative case {d}, together {}: {d} of {d} drafted replies differ; {d} soft steps plain, {d} drafted rows", .{ at, together, bad, asks.len, soft, drafted });
            try testing.expectEqual(@as(usize, 0), bad);
            try testing.expect(soft > 0 and none == 0 and drafted > 0);
        }
    }
}

test "dsv41 metal soft think: a logprob row is its token's, drawn or closed early, in every window shape" {
    const p = try prompt();
    defer gpa.free(p);
    const hot: lanes.Sampling = .{ .seed = 5, .temperature = 1.5 };
    for ([_]?f32{ null, 1e6 }) |gap| {
        const m = try openWith(1, false, .{ .enabled = true, .alpha = 0.7, .close_gap = gap, .close_min_steps = 0 });
        defer fs.close(m);
        const tg = m.t.target();
        const first = try tg.prefill(0, p, hot, p.len);
        var at: u64 = p.len;
        var drawn: usize = 0;
        for ([_]usize{ 1, 6, 1 }) |n| {
            const toks = [_]u32{ first, 20, 21, 22, 23, 24 };
            var draws: [6]u64 = undefined;
            for (&draws, 0..) |*d, r| d.* = at + 1 + r;
            var out: [6]u32 = undefined;
            var rows: [6]lanes.logprob.Row = undefined;
            var outs = [_][]u32{out[0..n]};
            try tg.window(&.{.{ .slot = 0, .start = at, .tokens = toks[0..n], .parents = null, .draws = draws[0..n], .sampling = hot, .logprobs = 5, .logrows = rows[0..n] }}, &outs);
            const V: usize = m.t.env.c.vocab;
            const lg = m.t.b.logitsOf(m.t.env.c, @intCast(n));
            for (out[0..n], rows[0..n], 0..) |tok, row, r| {
                const l = lg[r * V ..][0..V];
                try testing.expectEqual(tok, row.token);
                try testing.expectEqual(lanes.logprob.f32Row(l, tok, 5).logprob, row.logprob);
                drawn += @intFromBool(tok != std.mem.findMax(f32, l));
            }
            if (gap != null and at == p.len) try testing.expectEqual(@as(u32, close_id), out[0]);
            at += n;
        }
        try testing.expect(drawn > 0); // some choice is not the best token, so a greedy row would show
    }
}

test "dsv41 metal soft think: knobs that change at another prompt's start leave a running reply as it was" {
    const p = try prompt();
    defer gpa.free(p);
    const on: Knobs = .{ .enabled = true, .alpha = 0.7, .mode = .dynamic, .margin_max = 1e6 };
    const ma = try openWith(2, false, on);
    defer fs.close(ma);
    const mb = try openWith(2, false, on);
    defer fs.close(mb);
    var a = try Drive.start(ma, p);
    var b = try Drive.start(mb, p);
    for (0..9) |i| {
        // what the hot file's next read would leave: off, then on with another mixture
        if (i == 3 or i == 6) {
            ma.t.soft.cfg = if (i == 3) .{} else .{ .enabled = true, .alpha = 0.1, .mode = .segment };
            _ = try ma.t.target().prefill(1, p, null, p.len);
            try testing.expectEqual(i == 6, ma.t.slots[1].soft.next.on);
            try testing.expectEqual(b.state().shouldSkipDraft(mb.t.env.c, null), ma.t.target().skipDraft(0, &.{}));
            ma.t.target().release(1);
        }
        try a.step(&.{a.out[0]}, null, &.{0});
        try b.step(&.{b.out[0]}, null, &.{0});
        try testing.expectEqual(b.out[0], a.out[0]);
        try testing.expectEqualSlices(u16, b.row(0), a.row(0));
    }
    try testing.expectEqual(@as(u64, 9), a.state().soft_steps);
}

test "dsv41 metal soft think: a KV export is its own tokens' discrete state, whatever the cache holds" {
    const cc = fs.config();
    const p = try prompt();
    defer gpa.free(p);
    for ([_]bool{ true, false }) |soft| for ([_]bool{ false, true }) |busy| {
        const m = try fs.open(gpa, io, seed, .{ .slots = 2, .drafts = false, .cache_bytes = 1 << 30 });
        defer fs.close(m);
        const t = m.t;
        @constCast(t.env.c).think_close = close_id;
        t.cache.assistant_tok = cc.assistant;
        t.cache.think_open = cc.think_open;
        t.cache.think_close = close_id;
        if (soft) t.soft = try @TypeOf(t.soft).initWithKnobs(t.env.device, t.env.c, t.env.model.top.embed, 2, .{ .enabled = true, .alpha = 0.7, .mode = .segment, .cache_keep = true });
        // a thinking reply is kept: mixed by soft thinking, else also found without its reasoning
        var d = try Drive.start(m, p);
        for (0..12) |_| try d.step(&.{d.out[0]}, null, &.{0});
        try d.step(&.{close_id}, null, &.{0});
        const said = try gpa.dupe(u32, t.slots[0].hist.items);
        defer gpa.free(said);
        t.target().release(0);
        try testing.expectEqual(soft, t.cache.entries.items[t.cache.entries.items.len - 1].adapter_tag != 0);
        const more = [_]u32{ 11, 12, 13, cc.user, 14, 15, 16, 17, cc.assistant, close_id };
        const next = try std.mem.concat(gpa, u32, if (soft) &.{ said, &more } else &.{ p[0 .. p.len - 1], &.{close_id}, &more });
        defer gpa.free(next);
        if (busy) _ = try t.target().prefill(0, p, null, p.len); // the export then takes the slot that never ran
        const got = try t.exportSioqKv(gpa, next, false, false);
        defer gpa.free(got.data);
        const f = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false, .cache_bytes = 1 << 30 });
        defer fs.close(f);
        @constCast(f.t.env.c).think_close = close_id;
        const want = try f.t.exportSioqKv(gpa, next, false, false);
        defer gpa.free(want.data);
        try testing.expectEqual(@as(u64, 0), got.adapter_tag);
        try testing.expectEqualSlices(u8, want.data, got.data);
        const kept = t.cache.bestOf(next, 0, false).?;
        const fresh = f.t.cache.bestOf(next, 0, false).?;
        try testing.expect(kept.len == next.len and fresh.len == next.len);
        try testing.expectEqualSlices(f32, fresh.entry.logits.?, kept.entry.logits.?);
    };
}

test "dsv41 metal soft think: with its states kept, a system prompt still comes back from disk after a restart" {
    const cc = fs.config();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    // two questions after one system prompt of whole disk segments
    const system = 2 * pkg.pool.block;
    var asked: [2][]u32 = undefined;
    for (&asked, 0..) |*p, i| {
        p.* = try ff.ids(gpa, &cc, system + 60, 44);
        for (p.*, 0..) |*id, at| id.* = if (at < system) id.* % 190 else @intCast(20 + i * 50 + at % 40);
        p.*[system] = cc.user;
        p.*[system + 58 ..][0..2].* = .{ cc.assistant, cc.think_open };
    }
    defer for (asked) |p| gpa.free(p);
    const knobs: Knobs = .{ .enabled = true, .alpha = 0.7, .mode = .segment, .cache_keep = true };
    var got: [3][1][]u32 = undefined;
    for (&got, [_]usize{ 0, 1, 1 }, [_]bool{ true, true, false }, 0..) |*out, which, disk, at| {
        const m = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false, .cache_bytes = if (disk) 1 << 30 else 0, .cache_dir = if (disk) dir else null });
        @constCast(m.t.env.c).think_close = close_id;
        m.t.soft = try @TypeOf(m.t.soft).initWithKnobs(m.t.env.device, m.t.env.c, m.t.env.model.top.embed, 1, knobs);
        const s = try serve_test.Served.open(gpa, io, m.model(), ".", null);
        defer serve_test.Served.close(s);
        var drafted: u64 = 0;
        try serve_test.serve(s.engine(), &.{.{ .prompt = asked[which], .max = 24, .drafts = false }}, false, out, &drafted);
        try testing.expectEqual(@as(u32, if (at == 1) system else 0), serve_test.cached_rows[0]);
        try testing.expect(m.t.soft.total_soft_injections > 0);
    }
    defer for (&got) |*out| serve_test.freeAll(out);
    try testing.expectEqualSlices(u32, got[2][0], got[1][0]);
}

test "dsv41 metal soft think: a prefix read from disk into a full cache leaves the kept states' bytes counted right" {
    const cc = fs.config();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const system = 2 * pkg.pool.block;
    var cap: u64 = 1 << 30;
    // the first model finds a state's size; the second has room for one, so each prefix read from disk drops a reply's
    for ([_]bool{ false, true }) |full| {
        const m = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false, .cache_bytes = cap, .cache_dir = dir });
        const s = try serve_test.Served.open(gpa, io, m.model(), ".", null);
        defer serve_test.Served.close(s);
        m.t.cache.assistant_tok = cc.assistant;
        m.t.cache.think_open = cc.think_open;
        for ([_]u32{ 0, 1, 0 }) |which| {
            const p = try ff.ids(gpa, &cc, system + 40, 80 + which);
            defer gpa.free(p);
            for (p) |*id| id.* %= 190;
            p[system] = cc.user;
            // an earlier thinking reply in the prompt: its kept state has the keys without it too
            p[system + 10 ..][0..2].* = .{ cc.assistant, cc.think_open };
            m.t.cache.think_close = p[system + 20];
            var drafted: u64 = 0;
            var got: [1][]u32 = undefined;
            try serve_test.serve(s.engine(), &.{.{ .prompt = p, .max = 4, .drafts = false }}, false, &got, &drafted);
            serve_test.freeAll(&got);
            var held: u64 = 0;
            for (m.t.cache.entries.items) |e| held += e.size();
            try testing.expectEqual(held, m.t.cache.held);
            if (full) try testing.expectEqual(@as(u32, system), serve_test.cached_rows[0]);
        }
        cap = 3 * m.t.cache.entries.items[0].size() / 2;
    }
}
