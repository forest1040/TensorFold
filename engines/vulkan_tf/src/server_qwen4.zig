//! Text-only Qwen4 binding to the existing Vulkan completion and streaming response path.
const std = @import("std");
const model = @import("model.zig");

pub const model_id = "TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw";
pub const max_request_bytes = 1 << 20;
pub const Prompt = union(enum) {
    completion: []const u8,
    chat: struct { messages: std.json.Value, thinking: bool },
};

pub const Backend = struct {
    ctx: *anyopaque,
    device: []const u8,
    context: u32,
    uma: bool,
    available: *const fn (*anyopaque) bool,
    encode: *const fn (*anyopaque, std.mem.Allocator, Prompt) anyerror![]u32,
    generate: *const fn (*anyopaque, []const u32, u32, model.TokenCallback, ?*anyopaque) anyerror!model.GenStats,
};

pub const Refusal = struct { status: u16 = 400, message: []const u8 };

fn numeric(obj: std.json.ObjectMap, field: []const u8, want: f64) bool {
    const v = obj.get(field) orelse return true;
    return switch (v) {
        .integer => @as(f64, @floatFromInt(v.integer)) == want,
        .float => v.float == want,
        .null => true,
        else => false,
    };
}

fn numericInRange(obj: std.json.ObjectMap, field: []const u8, lo: f64, hi: f64) bool {
    const v = obj.get(field) orelse return true;
    const val: f64 = switch (v) {
        .integer => @floatFromInt(v.integer),
        .float => v.float,
        .null => return true,
        else => return false,
    };
    return std.math.isFinite(val) and val >= lo and val <= hi;
}

fn plainContent(content: std.json.Value) bool {
    if (content == .string or content == .null) return true;
    if (content != .array) return false;
    for (content.array.items) |part| {
        if (part != .object) return false;
        const kind = part.object.get("type") orelse return false;
        if (kind != .string) return false;
        if (std.mem.eql(u8, kind.string, "text")) {
            const value = part.object.get("text") orelse return false;
            if (value != .string) return false;
        } else {
            return false;
        }
    }
    return true;
}

pub fn check(obj: std.json.ObjectMap, model_name: []const u8, is_chat: bool) ?Refusal {
    if (obj.get("model")) |requested| {
        if (requested != .string or !std.mem.eql(u8, requested.string, model_name))
            return .{ .status = 404, .message = "requested model is not loaded" };
    }
    if (!numeric(obj, "n", 1))
        return .{ .message = "Qwen4 Vulkan supports n=1 per request" };
    if (!numericInRange(obj, "temperature", 0.0, 10.0) or
        !numericInRange(obj, "top_p", 0.0, 1.0) or
        !numericInRange(obj, "top_k", 0.0, 1_000_000.0) or
        !numericInRange(obj, "min_p", 0.0, 1.0) or
        !numericInRange(obj, "repetition_penalty", 0.0, 10.0) or
        !numericInRange(obj, "frequency_penalty", -2.0, 2.0) or
        !numericInRange(obj, "presence_penalty", -2.0, 2.0))
        return .{ .message = "invalid sampling parameter value" };
    for ([_][]const u8{ "audio", "modalities" }) |key| {
        const v = obj.get(key) orelse continue;
        if (v == .null or (v == .array and v.array.items.len == 0)) continue;
        return .{ .message = "Qwen4 Vulkan does not support audio modalities" };
    }
    if (!is_chat) return null;
    const messages = obj.get("messages") orelse return .{ .message = "missing messages" };
    if (messages != .array or messages.array.items.len == 0) return .{ .message = "messages must be a nonempty array" };
    for (messages.array.items) |message| {
        if (message != .object) return .{ .message = "each message must be an object" };
        const role = message.object.get("role") orelse return .{ .message = "message missing role" };
        if (role != .string) return .{ .message = "message role must be a string" };
        const allowed = [_][]const u8{ "system", "developer", "user", "assistant", "tool" };
        for (allowed) |name| {
            if (std.mem.eql(u8, role.string, name)) break;
        } else return .{ .message = "unsupported Qwen4 chat role" };
        if (message.object.get("content")) |value| {
            if (!plainContent(value))
                return .{ .message = "Qwen4 Vulkan text chat requires text content parts" };
        }
    }
    return null;
}

test "Qwen4 HTTP accepts T=0, T=1.0 sampling, seeds, tools, and SiOQ model IDs" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\{"model":"Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x","temperature":1.0,"top_p":0.95,"top_k":20,"seed":101,"stream":true,"n":1,"tools":[{"type":"function"}],"messages":[{"role":"developer","content":"Be concise"},{"role":"user","content":[{"type":"text","text":"Hello"}]},{"role":"tool","content":"ok"}]}
    , .{});
    defer parsed.deinit();
    try std.testing.expect(check(parsed.value.object, "Qwen4-35B-A3B-SiOQ-7.3bpw-gfx115x", true) == null);
    try std.testing.expectEqual(@as(u16, 404), check(parsed.value.object, "another-model", true).?.status);
}

test "Qwen4 HTTP rejects out-of-range sampling, n>1, media, and empty messages" {
    const a = std.testing.allocator;
    for ([_][]const u8{
        "{\"temperature\":-0.5,\"prompt\":\"x\"}",
        "{\"n\":2,\"prompt\":\"x\"}",
        "{\"top_p\":1.5,\"prompt\":\"x\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":\"bad\"}]}]}",
        "{\"messages\":[]}",
    }, 0..) |raw, i| {
        const p = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer p.deinit();
        try std.testing.expectEqual(@as(u16, 400), check(p.value.object, model_id, i >= 3).?.status);
    }
}

test "Qwen4 HTTP takes a null sampling field as its default, as it does an absent one" {
    const a = std.testing.allocator;
    const ok = try std.json.parseFromSlice(std.json.Value, a,
        \\{"temperature":null,"n":null,"top_p":null,"top_k":null,"min_p":null,"repetition_penalty":null,"frequency_penalty":null,"presence_penalty":null,"prompt":"x"}
    , .{});
    defer ok.deinit();
    try std.testing.expect(check(ok.value.object, model_id, false) == null);
    const bad = try std.json.parseFromSlice(std.json.Value, a, "{\"temperature\":null,\"top_p\":0.9,\"prompt\":\"x\"}", .{});
    defer bad.deinit();
    try std.testing.expectEqual(@as(u16, 400), check(bad.value.object, model_id, false).?.status);
}
