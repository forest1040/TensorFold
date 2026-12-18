//! A streamed reply's engine reads its mailbox's unread count, counted down as it is written; a whole reply has none.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("server.zig");
const chat = @import("chat.zig");
const Cx = @import("errors.zig").Cx;
const TestText = @import("stream_preflight_test.zig").TestText;

/// An engine that lands two rounds of two tokens at once and keeps the count the request gave it.
const Script = struct {
    unread: ?*const std.atomic.Value(u32) = null,
    watched: bool = false,

    fn engine(s: *Script) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 8192 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *Script = @ptrCast(@alignCast(ctx));
        s.unread = req.unread;
        s.watched = req.unread != null;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ 'h', 'i' } });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ ' ', 'x' } });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .length } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

/// The client: the unread count each streamed write saw.
const Output = struct {
    script: *Script,
    counts: [8]u32 = undefined,
    n: usize = 0,

    fn emit(ctx: *anyopaque, _: json.Value) error{Closed}!void {
        const o: *Output = @ptrCast(@alignCast(ctx));
        if (o.n == o.counts.len) return;
        o.counts[o.n] = if (o.script.unread) |u| u.load(.monotonic) else std.math.maxInt(u32);
        o.n += 1;
    }
};

const Gone = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

test "slow readers: a streamed reply's tokens count as unread until written, and a whole reply is not watched" {
    const gpa = std.testing.allocator;
    var script: Script = .{};
    var text: TestText = .{};
    const srv = try server.Server.init(gpa, std.testing.io, script.engine(), text.text(), .{ .served_name = "test", .model_ids = &.{"test"}, .enable_thinking = false }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var out: Output = .{ .script = &script };
    // both rounds land before the first write: it sees four unread, the second write two
    _ = try chat.run(srv, &cx, .{ .id = "streamed", .prompt = .{ .text = "prompt" }, .max_tokens = 4, .fields = .{ .object = try json.newObject(a) } }, .{ .ctx = &out, .call = Output.emit }, Gone{});
    try std.testing.expect(script.watched);
    try std.testing.expectEqualSlices(u32, &.{ 4, 2 }, out.counts[0..out.n]);
    _ = try chat.run(srv, &cx, .{ .id = "whole", .prompt = .{ .text = "prompt" }, .max_tokens = 4, .fields = .{ .object = try json.newObject(a) } }, null, Gone{});
    try std.testing.expect(!script.watched);
}

test "0078 SSE pacer: multi-token live burst emits byte-identical output and decrements unread per token to zero" {
    const gpa = std.testing.allocator;
    const AsyncScript = struct {
        unread: ?*const std.atomic.Value(u32) = null,
        sink: api.Sink = undefined,
        id: api.Id = 0,
        io: std.Io = undefined,
        thread: ?std.Thread = null,
        fn engine(s: *@This()) api.Engine {
            return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
        }
        fn info(_: *anyopaque) api.Info {
            return .{ .context_window = 8192 };
        }
        fn submit(ctx: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.unread = req.unread;
            s.sink = sink;
            s.id = id;
            s.thread = std.Thread.spawn(.{}, run, .{s}) catch return error.Busy;
        }
        fn run(s: *@This()) void {
            s.sink.event(s.sink.ctx, s.id, &.{ .prefilled = 0 });
            // Burst of 4 tokens while m.finished is still false -> triggers live per-token pacing.
            s.sink.event(s.sink.ctx, s.id, &.{ .tokens = &.{ 'a', 'b', 'c', 'd' } });
            s.io.sleep(.fromMilliseconds(40), .awake) catch {};
            s.sink.event(s.sink.ctx, s.id, &.{ .finished = .{ .reason = .length } });
        }
        fn cancel(_: *anyopaque, _: api.Id) void {}
        fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, _: bool) ?api.Memory {
            return null;
        }
    };
    var script: AsyncScript = .{ .io = std.testing.io };
    defer if (script.thread) |th| th.join();
    var text: TestText = .{};
    const srv = try server.Server.init(gpa, std.testing.io, script.engine(), text.text(), .{ .served_name = "test", .model_ids = &.{"test"}, .enable_thinking = false }, null);
    defer srv.deinit();
    srv.pace = .{ .enabled = true, .min_ms = 2.0, .max_ms = 5.0, .hold_ms = 12.0 };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var out: Output = .{ .script = @ptrCast(&script) };
    // Verify paced burst commits all 4 tokens byte-identically and leaves m.unread == 0.
    const Collect = struct {
        buf: [16]u8 = undefined,
        len: usize = 0,
        deltas: usize = 0,
        fn emit(ctx: *anyopaque, v: json.Value) error{Closed}!void {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            const s: []const u8 = if (v == .string) v.string else if (v.get("content") orelse v.get("text")) |cv| (if (cv == .string) cv.string else "") else "";
            if (s.len > 0) {
                @memcpy(c.buf[c.len..][0..s.len], s);
                c.len += s.len;
                c.deltas += 1;
            }
        }
    };
    _ = &out;
    var col: Collect = .{};
    _ = try chat.run(srv, &cx, .{ .id = "paced", .prompt = .{ .text = "prompt" }, .max_tokens = 4, .fields = .{ .object = try json.newObject(a) } }, .{ .ctx = &col, .call = Collect.emit }, Gone{});
    try std.testing.expectEqualStrings("abcd", col.buf[0..col.len]);
    try std.testing.expectEqual(@as(usize, 4), col.deltas);
    try std.testing.expectEqual(@as(u32, 0), script.unread.?.load(.monotonic));
}
