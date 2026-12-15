//! Opt-in key-file scopes: a restricted key reaches exact routes only; a key without scopes keeps every route.
const std = @import("std");
const json = @import("json");
const routePath = @import("auth.zig").routePath;

pub const Scopes = packed struct(u8) {
    inference: bool = false,
    read: bool = false,
    admin: bool = false,
    /// An explicit `[switch]` grant: `POST /v1/switch` needs this or `[admin]`, never an unscoped key.
    switching: bool = false,
    /// The key file spelled its scopes in brackets; a line with none is the wildcard, not an explicit grant.
    listed: bool = false,
    padding: u3 = 0,

    pub fn eql(a: Scopes, b: Scopes) bool {
        return @as(u8, @bitCast(a)) == @as(u8, @bitCast(b));
    }
};

/// Every key without a scope list, from a flag, the environment or a plain file line.
pub const full: Scopes = .{ .admin = true };

/// `POST /v1/switch` is never implied by an unscoped key: it needs an explicit `[switch]` or `[admin]`.
pub fn maySwitch(scopes: Scopes) bool {
    return scopes.listed and (scopes.admin or scopes.switching);
}

/// Automatic learning takes an admin key's turns (no keys: every turn), any key's only with TF_SLIDE_AUTO_ALL.
pub fn learnsFrom(scopes: Scopes) bool {
    return scopes.admin or (@import("sys").environment.read(bool, "TF_SLIDE_AUTO_ALL", false) catch false);
}
pub const Label = struct { name: []const u8, scopes: Scopes };
pub const ParseError = error{ InvalidLabel, InvalidScopes };

/// A file label: `name`, or `name[inference]`, `name[read]`, `name[inference,read]`, `name[admin]`.
pub fn parseLabel(raw: []const u8) ParseError!Label {
    const bracket = std.mem.indexOfScalar(u8, raw, '[') orelse {
        if (!validLabel(raw)) return error.InvalidLabel;
        return .{ .name = raw, .scopes = full };
    };
    const name = raw[0..bracket];
    if (!validLabel(name)) return error.InvalidLabel;
    if (raw.len < bracket + 3 or raw[raw.len - 1] != ']') return error.InvalidScopes;
    var scopes: Scopes = .{};
    var members = std.mem.splitScalar(u8, raw[bracket + 1 .. raw.len - 1], ',');
    while (members.next()) |member| {
        const text = std.mem.trim(u8, member, " \t");
        const bit: Scopes = if (std.mem.eql(u8, text, "inference"))
            .{ .inference = true }
        else if (std.mem.eql(u8, text, "read"))
            .{ .read = true }
        else if (std.mem.eql(u8, text, "switch"))
            .{ .switching = true }
        else if (std.mem.eql(u8, text, "admin"))
            full
        else
            return error.InvalidScopes;
        const before: u8 = @bitCast(scopes);
        const added: u8 = @bitCast(bit);
        if (before & added != 0) return error.InvalidScopes;
        scopes = @bitCast(before | added);
    }
    if (scopes.admin and (scopes.inference or scopes.read or scopes.switching)) return error.InvalidScopes;
    scopes.listed = true; // the brackets are the grant; a plain line stays the wildcard
    return .{ .name = name, .scopes = scopes };
}

/// 1 to 64 letters, digits, dots, underscores or hyphens.
fn validLabel(label: []const u8) bool {
    if (label.len == 0 or label.len > 64) return false;
    for (label) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '.' or ch == '-')) return false;
    return true;
}

const listing = [_][]const u8{ "/models", "/v1/models", "/v1/voices", "/v1/audio/controls", "/v1/audio/decoders", "/api/tags", "/api/ps", "/api/version" };
const reading = [_][]const u8{ "/memory", "/v1/memory", "/metrics", "/v1/metrics", "/v1/load", "/stats", "/dashboard", "/myelin", "/v1/myelin/status", "/v1/myelin/events", "/v1/myelin/source", "/v1/myelin/receipts", "/v1/myelin/graph", "/v1/myelin/export-pckg", "/v1/benchmark/manifest", "/api/show", "/v1/execution/witness", "/v1/sioq/switch/cost", "/v1/sioq/switch/stats", "/v1/sioq/adapters" };
const inferring = [_][]const u8{
    "/chat/completions",    "/v1/chat/completions",    "/completions",               "/v1/completions",
    "/messages",            "/v1/messages",            "/messages/count_tokens",     "/v1/messages/count_tokens",
    "/responses",           "/v1/responses",           "/tokenize",                  "/v1/tokenize",
    "/detokenize",          "/v1/detokenize",          "/v1/audio/speech",           "/v1/audio/edit",
    "/v1/audio/edit/align", "/v1/embeddings",          "/v1/images/generations",     "/decisions",
    "/v1/decisions",        "/systemone",              "/v1/systemone",              "/rerank",
    "/v1/rerank",           "/ocr",                    "/v1/ocr",                    "/v2/rerank",
    "/score",               "/v1/score",               "/api/chat",                  "/api/generate",
    "/api/embed",           "/api/embeddings",         "/api/show",                  "/apply-template",
    "/v1/apply-template",   "/responses/input_tokens", "/v1/responses/input_tokens",
};

/// A gated request a key may make: the route as the dispatcher reads it, matched exactly, never by suffix.
pub fn allows(scopes: Scopes, method: []const u8, raw_path: []const u8) bool {
    const route = routePath(raw_path);
    // an explicit switch grant reaches only switch control routes; an unscoped key's admin bit does not switch
    if (std.mem.eql(u8, route, "/v1/switch") or
        std.mem.eql(u8, route, "/v1/switch/prefetch") or
        std.mem.eql(u8, route, "/v1/sioq/switch/config") or
        std.mem.eql(u8, route, "/v1/sioq/adapters/load") or
        std.mem.startsWith(u8, route, "/v1/sioq/adapters/"))
    {
        return (std.mem.eql(u8, method, "POST") or std.mem.eql(u8, method, "DELETE")) and maySwitch(scopes);
    }
    if (scopes.admin) return true;
    if (std.mem.startsWith(u8, route, "/v1/images/jobs/")) {
        if (std.mem.eql(u8, method, "GET")) return scopes.inference or scopes.read;
        if (std.mem.eql(u8, method, "DELETE")) return scopes.admin;
        return scopes.inference and std.mem.eql(u8, method, "POST");
    }
    if (std.mem.eql(u8, method, "GET")) {
        if ((scopes.inference or scopes.read) and (oneOf(route, &listing) or modelId(route) != null)) return true;
        if (scopes.inference and @import("video_route.zig").allowed(method, raw_path)) return true;
        return scopes.read and oneOf(route, &reading);
    }
    if (std.mem.eql(u8, method, "DELETE")) return scopes.inference and @import("video_route.zig").allowed(method, raw_path);
    if (std.mem.eql(u8, method, "POST")) return scopes.inference and (oneOf(route, &inferring) or std.mem.eql(u8, route, "/v1/images/jobs") or @import("video_route.zig").allowed(method, raw_path));
    return scopes.inference and std.mem.eql(u8, method, "PUT") and putRoute(route);
}

/// The id in GET /v1/models/{id} or /models/{id}, still escaped; a path ending in /models stays the listing's alias.
pub fn modelId(route: []const u8) ?[]const u8 {
    if (std.mem.endsWith(u8, route, "/models")) return null;
    for ([_][]const u8{ "/v1/models/", "/models/" }) |head| {
        if (route.len > head.len and std.mem.startsWith(u8, route, head)) return route[head.len..];
    }
    return null;
}

/// A key that may open a Responses WebSocket: admin, or inference (each create is checked again over the socket).
pub fn allowsUpgrade(scopes: Scopes) bool {
    return scopes.admin or scopes.inference;
}

/// The routes a PUT reaches as it would by POST: SGLang's rerank route takes both.
pub fn putRoute(route: []const u8) bool {
    return std.mem.eql(u8, route, "/v1/rerank") or std.mem.eql(u8, route, "/rerank");
}

fn oneOf(route: []const u8, names: []const []const u8) bool {
    for (names) |name| if (std.mem.eql(u8, route, name)) return true;
    return false;
}

pub const Denial = enum { route, response_history, response_storage, execution_witness, confidential_history, confidential_storage };

/// The stored Responses are the server's, so a restricted key's request, and any under --confidential, is stateless.
pub fn responseDenial(scopes: Scopes, confidential: bool, body: json.Value) ?Denial {
    if ((scopes.admin and !confidential) or body != .object) return null;
    if (body.get("previous_response_id")) |parent| if (parent != .null) return if (confidential) .confidential_history else .response_history;
    const store = body.get("store") orelse return if (confidential) .confidential_storage else .response_storage;
    if (store != .bool or store.bool) return if (confidential) .confidential_storage else .response_storage;
    return null;
}

/// The witness is read-scoped, so a reply binds it only for a key that may read it: admin, or one with read.
pub fn witnessDenial(scopes: Scopes, body: json.Value) ?Denial {
    if (scopes.admin or scopes.read or body != .object) return null;
    const asked = body.get("execution_witness") orelse return null;
    return if (asked == .bool and asked.bool) .execution_witness else null;
}

test "SiOQ-Switch R2: auth scopes gate switch/adapter control and expose read routes" {
    const t = std.testing;
    const unscoped = (try parseLabel("plain")).scopes;
    const infer = (try parseLabel("app[inference]")).scopes;
    const reader = (try parseLabel("obs[read]")).scopes;
    const switcher = (try parseLabel("ctl[switch]")).scopes;
    const admin = (try parseLabel("root[admin]")).scopes;

    // Control mutations require explicit [switch] or [admin] — never unscoped, [inference], or [read]
    for ([_][2][]const u8{
        .{ "POST", "/v1/switch" },
        .{ "POST", "/v1/switch/prefetch" },
        .{ "POST", "/v1/sioq/switch/config" },
        .{ "POST", "/v1/sioq/adapters/load" },
        .{ "DELETE", "/v1/sioq/adapters/my-lora" },
    }) |pair| {
        try t.expect(!allows(unscoped, pair[0], pair[1]));
        try t.expect(!allows(infer, pair[0], pair[1]));
        try t.expect(!allows(reader, pair[0], pair[1]));
        try t.expect(allows(switcher, pair[0], pair[1]));
        try t.expect(allows(admin, pair[0], pair[1]));
    }

    // Read telemetry routes allow [read], [admin], and unscoped wildcard, but reject [inference]-only
    for ([_][]const u8{
        "/v1/sioq/switch/cost?model=foo",
        "/v1/sioq/switch/stats",
        "/v1/sioq/adapters",
    }) |path| {
        try t.expect(!allows(infer, "GET", path));
        try t.expect(allows(reader, "GET", path));
        try t.expect(allows(admin, "GET", path));
        try t.expect(allows(unscoped, "GET", path));
    }
}
