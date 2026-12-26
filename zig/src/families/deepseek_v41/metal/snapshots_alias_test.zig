//! The prompt cache's canonical reply keys (TF_DSV41_CANON_ALIAS): off by default, and only for whole replies.
const std = @import("std");
const host = @import("dsv41");
const snapshots = @import("snapshots.zig");

const testing = std.testing;
const a = testing.allocator;
const Tokenizer = host.tokenizer.Tokenizer;

fn miniTok() !Tokenizer {
    const bl = "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},\"decoder\":{\"type\":\"ByteLevel\"},\"model\":";
    const text = try std.mem.replaceOwned(u8, a, host.serve.fixtures.mini_tokenizer, "\"model\":", bl);
    defer a.free(text);
    return host.tokenizer.parse(a, text);
}

/// A store with `tk`'s control tokens; `canon`: with the keys of replies tokenized again.
fn store(tk: *const Tokenizer, canon: bool) snapshots.Store {
    return .{
        .a = a,
        .cap = 1 << 20,
        .eos_tok = tk.specialTokenId("<｜end▁of▁sentence｜>").?,
        .user_tok = tk.specialTokenId("<｜User｜>").?,
        .assistant_tok = tk.specialTokenId("<｜Assistant｜>").?,
        .think_open = tk.specialTokenId("<think>").?,
        .think_close = tk.specialTokenId("</think>").?,
        .tok = if (canon) tk else null,
    };
}

fn keep(st: *snapshots.Store, ids: []const u32) !*const snapshots.Entry {
    try st.saveOwnedBytes(ids, try a.dupe(u8, "kv"), &.{1}, null, 0);
    return st.entries.items[st.entries.items.len - 1];
}

test "dsv41 snapshots: unset, a reply tokenized another way is not found again" {
    try testing.expect(!try snapshots.canonAlias());
    var tk = try miniTok();
    defer tk.deinit();
    for ([_]bool{ false, true }) |canon| {
        var st = store(&tk, canon);
        defer st.deinit();
        // "er" as two tokens in the reply, as one in the next turn's prompt
        const said = [_]u32{ st.user_tok, 99, st.assistant_tok, st.think_open, 101, 114, st.think_close, 99 };
        const next = [_]u32{ st.user_tok, 99, st.assistant_tok, st.think_open, 256, st.think_close, 99, st.eos_tok, st.user_tok, 97 };
        const e = try keep(&st, &said);
        try testing.expectEqual(canon, e.canon_ids != null);
        const h = st.best(&next, 0).?;
        try testing.expectEqual(canon, h.aliased);
        try testing.expectEqual(@as(usize, if (canon) 7 else 4), h.len);
        try testing.expect(!st.bestOf(&next, 0, false).?.aliased);
    }
}

test "dsv41 snapshots: a turn that opens with </think> keeps one, and the stripped transcript still hits" {
    var tk = try miniTok();
    defer tk.deinit();
    var st = store(&tk, true);
    defer st.deinit();
    const u = st.user_tok;
    const s = st.assistant_tok;
    const said = [_]u32{ u, 99, s, st.think_close, 99, st.eos_tok, u, 97, s, st.think_open, 256, st.think_close, 99 };
    const seen = [_]u32{ u, 99, s, st.think_close, 99, st.eos_tok, u, 97, s, st.think_close, 99, st.eos_tok, u, 98, s, st.think_open };
    try testing.expectEqual(@as(?[]u32, null), (try keep(&st, &said)).canon_ids);
    const h = st.best(&seen, 0).?;
    try testing.expect(h.aliased and h.len == 11 and h.kv_len == said.len);
    // a prompt that ends on the opening tag has no reply to key
    try testing.expectEqual(@as(?[]u32, null), try st.canonicalizeAssistantSpans(a, said[0..4]));
}

test "dsv41 snapshots: a reply cut in a tool call, or with text after one, gets no canonical key" {
    var tk = try miniTok();
    defer tk.deinit();
    var st = store(&tk, true);
    defer st.deinit();
    // the block's other spelling, so a whole reply's canonical form differs from its own tokens
    const call = "Sure.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"f\">\n<｜DSML｜parameter name=\"x\" string=\"true\">er</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    for ([_]struct { text: []const u8, whole: bool }{
        .{ .text = call, .whole = true },
        .{ .text = call ++ "\nDone.", .whole = false },
        .{ .text = call[0..std.mem.indexOf(u8, call, "</").?], .whole = false },
    }) |k| {
        const body = try tk.encode(a, k.text);
        defer a.free(body);
        const said = try std.mem.concat(a, u32, &.{ &.{ st.user_tok, 99, st.assistant_tok, st.think_close }, body });
        defer a.free(said);
        const canon = try st.canonicalizeAssistantSpans(a, said);
        defer if (canon) |c| a.free(c);
        try testing.expectEqual(k.whole, canon != null);
    }
}

test "dsv41 snapshots: only a reply's own thinking is left out of the visible transcript" {
    const u = 128803;
    const s = 128804;
    const open = 128821;
    const close = 128822;
    var st: snapshots.Store = .{ .a = a, .cap = 1 << 20, .user_tok = u, .assistant_tok = s, .think_open = open, .think_close = close };
    defer st.deinit();
    // the tools' instructions and the user both write the tags: neither is a reply's thinking
    const asked = [_]u32{ 1, 2, open, 3, 4, open, 5, close, 6, u, 10, open, 11, close, 12 };
    try testing.expectEqual(@as(?[]u32, null), (try keep(&st, &asked)).alias_ids);
    const said = asked ++ [_]u32{ s, open, 50, 51, 52, close, 80, 81 };
    _ = try keep(&st, &said);
    const seen = asked ++ [_]u32{ s, close, 80, 81 };
    const h = st.best(&(seen ++ [_]u32{ 90, 91, s, open }), 0).?;
    try testing.expect(h.aliased and h.len == seen.len and h.kv_len == said.len);

    // a reply cut while thinking ends with its turn: the next reply's </think> does not close it
    const cut = [_]u32{ u, 20, s, open, 30, 31, u, 21, s, open, 40, 41, close, 99 };
    const e = try keep(&st, &cut);
    try testing.expectEqualSlices(u32, &.{ u, 20, s, open, 30, 31, u, 21, s, close, 99 }, e.alias_ids.?);
    // so a conversation without those turns does not resume from it
    if (st.best(&.{ u, 20, s, close, 99, u, 22 }, 0)) |other| try testing.expect(!other.aliased and other.len <= 3);
}
