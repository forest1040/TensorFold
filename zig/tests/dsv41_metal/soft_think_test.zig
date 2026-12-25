//! Soft thinking on the Metal target: tree, chain and forced windows embed the same rows softly, bit for bit.
const std = @import("std");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const fs = @import("fixture_serve.zig");
const ff = @import("fixture_fwd.zig");

const iface = host.iface;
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
