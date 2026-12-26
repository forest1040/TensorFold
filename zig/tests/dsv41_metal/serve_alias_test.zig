//! Alias reuse must preserve the visible prompt's export and generation budget.
const std = @import("std");
const fs = @import("fixture_serve.zig");
const serve = @import("serve_test.zig");
const ids = serve.ids;
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;
const seed = serve.seed;

test "dsv41 metal alias: disk export matches the visible tokens before and after restart" {
    const cc = fs.config();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const said = try ids(320, 9);
    defer gpa.free(said);
    for (said) |*id| id.* %= 190;
    said[60] = cc.assistant;
    said[61] = cc.think_open;
    said[125] = 202;
    said[254] = cc.assistant;
    said[255] = 202;
    const seen = try std.mem.concat(gpa, u32, &.{ said[0..61], said[125..] });
    defer gpa.free(seen);
    for (0..3) |i| {
        const m = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false, .cache_bytes = 1 << 30, .cache_dir = if (i == 0) null else dir });
        defer fs.close(m);
        m.t.cache.think_open = cc.think_open;
        m.t.cache.think_close = 202;
        m.t.cache.assistant_tok = cc.assistant;
        const md = m.model();
        const tg = md.target(md.ptr);
        if (i < 2) {
            _ = try tg.prefill(0, said, null, 0);
            tg.release(0);
        }
        _ = try tg.prefill(0, seen, null, 0);

        if (i == 0) try testing.expectEqual(said.len, m.t.slots[0].hist.items.len);
        tg.release(0);
        const blob = try m.t.exportSioqKv(gpa, seen, false, false);
        defer gpa.free(blob.data);
        const f = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false });
        defer fs.close(f);
        const ref = try f.t.exportSioqKv(gpa, seen, false, false);
        defer gpa.free(ref.data);
        try testing.expectEqualSlices(u8, ref.data, blob.data);
    }
}

test "dsv41 metal alias: hidden thinking leaves room for the requested reply" {
    const cc = fs.config();
    const m = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false, .cache_bytes = 1 << 30 });
    defer fs.close(m);
    m.t.cache.think_open = cc.think_open;
    m.t.cache.think_close = 202;
    m.t.cache.assistant_tok = cc.assistant;
    const said = try ids(fs.limit - 1, 9);
    defer gpa.free(said);
    for (said) |*id| id.* %= 190;
    said[60] = cc.assistant;
    said[61] = cc.think_open;
    said[1084] = 202;
    said[1277] = cc.assistant;
    said[1278] = 202;
    const seen = try std.mem.concat(gpa, u32, &.{ said[0..61], said[1084..] });
    defer gpa.free(seen);
    const tg = m.t.target();
    _ = try tg.prefill(0, said, null, 0);
    tg.release(0);
    tg.admit(0, 8);
    var tok = try tg.prefill(0, seen, null, 0);
    defer tg.release(0);
    try testing.expectEqual(seen.len, m.t.slots[0].hist.items.len);
    var out: [1]u32 = undefined;
    var choices = [_][]u32{&out};
    for (0..7) |i| {
        try tg.window(&.{.{ .slot = 0, .start = seen.len + i, .tokens = &.{tok}, .parents = null, .draws = &.{i + 1}, .sampling = null }}, &choices);
        tok = out[0];
    }
}
