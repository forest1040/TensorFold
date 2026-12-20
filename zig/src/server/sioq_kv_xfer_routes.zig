//! P18: Opt-in Cross-Backend Disaggregated Prefill-to-Decode KV Transfer HTTP Routes.
//!
//! Gated on `TF_SIOQ_KV_XFER=1` (default off -> 404, zero overhead on standard serving paths):
//!   - `POST /v1/sioq/kv/export`: Prefills (or hits exact prompt cache) on Metal and returns a binary
//!     `SIQKV002` compact MLA `.sioq-kv` payload (`application/octet-stream`) with timing/size headers.
//!   - `POST /v1/sioq/kv/import`: Validates and imports a `SIQKV002` binary blob directly into the
//!     target CUDA (including TP2) RAM session store without interrupting active decode slots.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const http_body = @import("http_body.zig");
const http_conn = @import("http_conn.zig");
const openai = @import("openai.zig");
const prompt_mod = @import("prompt.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = http_conn.Conn;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

pub const export_path = "/v1/sioq/kv/export";
pub const import_path = "/v1/sioq/kv/import";
pub const max_import_bytes: usize = 256 * 1024 * 1024;

/// Opt-in gate: `TF_SIOQ_KV_XFER=1` enables `/v1/sioq/kv/{export,import}` (default off).
pub fn isEnabled() bool {
    const raw = std.c.getenv("TF_SIOQ_KV_XFER") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

fn sendApiError(conn: *Conn, a: Allocator, code: u16, kind: []const u8, err_code: []const u8, message: []const u8) void {
    const v = routes.errorValue(a, message, kind, err_code) catch return;
    routes.sendValue(conn, a, code, v);
}

fn parseTokenIds(a: Allocator, raw_ids: json.Value) ![]u32 {
    if (raw_ids != .array or raw_ids.array.len == 0) return error.InvalidTokenIds;
    const out = try a.alloc(u32, raw_ids.array.len);
    for (raw_ids.array, out) |v, *dst| {
        const n = v.int64() orelse return error.InvalidTokenIds;
        if (n < 0 or n > std.math.maxInt(u32)) return error.InvalidTokenIds;
        dst.* = @intCast(n);
    }
    return out;
}

/// `POST /v1/sioq/kv/export`
/// Accepts JSON with `messages` (OpenAI chat), `prompt` (raw completion text), or `token_ids` (`[]u32`).
/// Optional fields:
///   - `trim_last`: bool (default `true`; exports `ids[0..N-1]` so CUDA verifies the final token with 0 re-prefill)
///   - `format`: `"fp8"` (default) or `"bf16"`
///   - `lora`: bool (default `false`)
pub fn postExport(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, http_body.limit) catch {
        sendApiError(conn, a, cx.status(), "invalid_request_error", "invalid_json", cx.message);
        return;
    };
    if (body != .object) {
        sendApiError(conn, a, 400, "invalid_request_error", "invalid_body", "expected JSON object");
        return;
    }

    const trim_last: bool = if (body.get("trim_last")) |v| (if (v == .bool) v.bool else true) else true;
    const lora_active: bool = if (body.get("lora")) |v| (if (v == .bool) v.bool else false) else false;
    var compact_fp8: bool = true;
    if (body.get("format")) |v| {
        if (v != .string) {
            sendApiError(conn, a, 400, "invalid_request_error", "invalid_format", "format must be \"fp8\" or \"bf16\"");
            return;
        }
        if (std.ascii.eqlIgnoreCase(v.string, "fp8")) {
            compact_fp8 = true;
        } else if (std.ascii.eqlIgnoreCase(v.string, "bf16")) {
            compact_fp8 = false;
        } else {
            sendApiError(conn, a, 400, "invalid_request_error", "invalid_format", "format must be \"fp8\" or \"bf16\"");
            return;
        }
    }

    const full_ids: []const u32 = blk: {
        if (body.get("token_ids")) |tids| {
            break :blk parseTokenIds(a, tids) catch {
                sendApiError(conn, a, 400, "invalid_request_error", "invalid_token_ids", "token_ids must be a non-empty array of unsigned 32-bit integers");
                return;
            };
        }
        const is_chat = body.get("messages") != null;
        if (!is_chat and body.get("prompt") == null) {
            sendApiError(conn, a, 400, "invalid_request_error", "missing_prompt", "expected one of: messages, prompt, or token_ids");
            return;
        }
        const p = openai.plan(srv, &cx, is_chat, body, null, true) catch {
            sendApiError(conn, a, cx.status(), "invalid_request_error", "invalid_prompt", cx.message);
            return;
        };
        const is_chat_prompt = p.input.prompt == null;
        const thinking = is_chat_prompt and (fields.flag(p.input.fields, "enable_thinking") orelse (srv.config.enable_thinking and !p.input.prefill));
        const asked = if (p.input.fields.get("reasoning_effort")) |e| (if (e == .string) e.string else null) else null;
        const effort = srv.effortFor(asked);
        cx.named_effort = if (p.input.prompt == null) fields.namedEffort(asked, srv.effort_levels) else null;
        cx.clear_thinking = fields.flag(p.input.fields, "clear_thinking");
        cx.template_fields = p.input.fields;
        const rendered = prompt_mod.prepare(srv, &cx, p.input, thinking, effort) catch {
            sendApiError(conn, a, cx.status(), "invalid_request_error", "prompt_render_failed", cx.message);
            return;
        };
        break :blk rendered.ids;
    };

    if (full_ids.len == 0) {
        sendApiError(conn, a, 400, "invalid_request_error", "empty_prompt", "rendered prompt is empty");
        return;
    }
    const export_ids = if (trim_last and full_ids.len > 1) full_ids[0 .. full_ids.len - 1] else full_ids;

    const exp = srv.engine.kvXferExport(a, export_ids, lora_active, compact_fp8) catch |err| {
        const mapped = mapXferError(err);
        const msg = std.fmt.allocPrint(a, "sioq-kv export failed: {s}", .{@errorName(err)}) catch "sioq-kv export failed";
        sendApiError(conn, a, mapped.status, mapped.kind, mapped.code, msg);
        return;
    };

    sendBinaryExport(conn, exp, compact_fp8, full_ids.len) catch {};
}

fn sendBinaryExport(conn: *Conn, exp: api.KvXferExport, compact_fp8: bool, full_prompt_tokens: usize) !void {
    try conn.startResponse(200, null);
    try conn.addHeader("Content-Type", "application/octet-stream");
    var buf: [64]u8 = undefined;
    try conn.addHeader("Content-Length", try std.fmt.bufPrint(&buf, "{d}", .{exp.data.len}));
    try conn.addHeader("X-Sioq-Kv-Tokens", try std.fmt.bufPrint(&buf, "{d}", .{exp.token_count}));
    try conn.addHeader("X-Sioq-Kv-Prompt-Tokens", try std.fmt.bufPrint(&buf, "{d}", .{full_prompt_tokens}));
    try conn.addHeader("X-Sioq-Kv-Bytes", try std.fmt.bufPrint(&buf, "{d}", .{exp.data.len}));
    try conn.addHeader("X-Sioq-Kv-Prefill-Ms", try std.fmt.bufPrint(&buf, "{d:.3}", .{@as(f64, @floatFromInt(exp.prefill_ns)) / 1e6}));
    try conn.addHeader("X-Sioq-Kv-Pack-Ms", try std.fmt.bufPrint(&buf, "{d:.3}", .{@as(f64, @floatFromInt(exp.pack_ns)) / 1e6}));
    try conn.addHeader("X-Sioq-Kv-Cache-Hit", if (exp.cache_hit) "1" else "0");
    try conn.addHeader("X-Sioq-Kv-Adapter-Tag", try std.fmt.bufPrint(&buf, "0x{x:0>16}", .{exp.adapter_tag}));
    try conn.addHeader("X-Sioq-Kv-Format", if (compact_fp8) "fp8" else "bf16");
    if (conn.close) try conn.addHeader("Connection", "close");
    if (!std.mem.eql(u8, conn.version, "HTTP/0.9")) try conn.out.appendSlice(conn.gpa, "\r\n");
    try conn.writeAll(conn.out.items);
    conn.out.clearRetainingCapacity();
    if (exp.data.len > 0) try conn.writeAll(exp.data);
    conn.response_complete = true;
}

/// `POST /v1/sioq/kv/import`
/// Accepts raw binary `SIQKV002` body (`application/octet-stream`, up to 256 MiB).
/// Optional header: `X-Sioq-Kv-Lora: 1` (default base `0`).
pub fn postImport(srv: *Server, conn: *Conn, a: Allocator) void {
    const body_res = http_body.read(conn, a, max_import_bytes) catch {
        conn.close = true;
        sendApiError(conn, a, 500, "server_error", "out_of_memory", "out of memory reading sioq-kv blob");
        return;
    };
    const raw = switch (body_res) {
        .ok => |b| b,
        .refused => |msg| {
            sendApiError(conn, a, 400, "invalid_request_error", "invalid_body", msg);
            return;
        },
    };
    if (raw.len == 0) {
        sendApiError(conn, a, 400, "invalid_request_error", "empty_body", "expected non-empty SIQKV002 binary body");
        return;
    }
    const lora_active: bool = if (conn.header("X-Sioq-Kv-Lora")) |hv| blk: {
        const s = std.mem.trim(u8, hv, " \t\r\n");
        break :blk std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
    } else false;

    const imp = srv.engine.kvXferImport(raw, lora_active) catch |err| {
        const mapped = mapXferError(err);
        const msg = std.fmt.allocPrint(a, "sioq-kv import failed: {s}", .{@errorName(err)}) catch "sioq-kv import failed";
        sendApiError(conn, a, mapped.status, mapped.kind, mapped.code, msg);
        return;
    };

    const reply = std.fmt.allocPrint(
        a,
        "{{\"object\":\"sioq.kv.import\",\"tokens\":{d},\"bytes\":{d},\"unpack_ms\":{d:.3},\"upload_ms\":{d:.3},\"entry_id\":{d},\"duplicate\":{},\"adapter_tag\":\"0x{x:0>16}\"}}",
        .{
            imp.token_count,
            imp.bytes,
            @as(f64, @floatFromInt(imp.unpack_ns)) / 1e6,
            @as(f64, @floatFromInt(imp.upload_ns)) / 1e6,
            imp.entry_id,
            imp.duplicate,
            imp.adapter_tag,
        },
    ) catch return;
    conn.sendJson(200, reply);
}

const MappedErr = struct { status: u16, kind: []const u8, code: []const u8 };

fn mapXferError(err: anyerror) MappedErr {
    return switch (err) {
        error.Unsupported => .{ .status = 501, .kind = "unsupported_error", .code = "sioq_kv_xfer_unsupported" },
        error.Busy, error.PoolExhausted => .{ .status = 503, .kind = "server_error", .code = "busy" },
        error.ArchMismatch => .{ .status = 409, .kind = "conflict_error", .code = "arch_mismatch" },
        error.TokenizerMismatch => .{ .status = 409, .kind = "conflict_error", .code = "tokenizer_mismatch" },
        error.AdapterMismatch => .{ .status = 409, .kind = "conflict_error", .code = "adapter_mismatch" },
        error.BadMagic,
        error.UnsupportedVersion,
        error.CorruptHeader,
        error.CorruptPayload,
        error.PrefixHashMismatch,
        error.TruncatedBlob,
        error.BadShape,
        error.BadToken,
        error.EmptyPrompt,
        error.PastLimit,
        => .{ .status = 400, .kind = "invalid_request_error", .code = "invalid_sioq_kv_blob" },
        else => .{ .status = 500, .kind = "server_error", .code = "sioq_kv_xfer_error" },
    };
}
