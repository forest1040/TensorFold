//! HfText TF_DSV41_TOKEN_CACHE gating: default off, opt-in 1 creates piece_memo, invalid refused.
const std = @import("std");
const t = std.testing;
const hf_text = @import("hf_text.zig");
const env = @import("sys").env;

fn setEnv(value: ?[:0]const u8) !void {
    const rc = if (value) |v| env.setenv("TF_DSV41_TOKEN_CACHE", v, 1) else env.unsetenv("TF_DSV41_TOKEN_CACHE");
    try t.expectEqual(@as(c_int, 0), rc);
}

test "DeepSeek chat: TF_DSV41_TOKEN_CACHE is opt-in (default off) and wires piece_memo on HfText.load" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const saved = if (@import("sys").environment.rawText("TF_DSV41_TOKEN_CACHE")) |v| try gpa.dupeSentinel(u8, v, 0) else null;
    defer {
        if (saved) |v| {
            _ = env.setenv("TF_DSV41_TOKEN_CACHE", v, 1);
            gpa.free(v);
        } else _ = env.unsetenv("TF_DSV41_TOKEN_CACHE");
    }

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";

    for ([_]?[:0]const u8{ null, "0", " \t " }) |raw| {
        try setEnv(raw);
        const hf = try hf_text.HfText.load(gpa, io, dir, null, a, &problem);
        defer hf.deinit();
        try t.expect(hf.tok.memo != null);
        try t.expect(hf.tok.piece_memo == null);
    }

    try setEnv("1");
    {
        const hf = try hf_text.HfText.load(gpa, io, dir, null, a, &problem);
        defer hf.deinit();
        try t.expect(hf.tok.memo != null);
        try t.expect(hf.tok.piece_memo != null);
        try t.expectEqual(@as(usize, 64 << 20), hf.tok.piece_memo.?.cap);
    }

    try setEnv("2");
    try t.expectError(error.InvalidEnvironment, hf_text.HfText.load(gpa, io, dir, null, a, &problem));
}
