//! Predictive SiOQ page-cache prefetch (`POST /v1/switch/prefetch`), SiOQ container check, and switch timing telemetry.
const std = @import("std");
const posix = std.posix;
const json = @import("json");
const log = @import("log.zig");
const routes = @import("routes.zig");
const auth_scope = @import("auth_scope.zig");
const auth_scope_reply = @import("auth_scope_reply.zig");
const cancel_ids = @import("cancel_ids.zig");
const model_switch = @import("model_switch.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const path = "/v1/switch/prefetch";

pub const Timing = struct {
    stage_ms: u64 = 0,
    drain_ms: u64 = 0,
    unload_ms: u64 = 0,
    load_ms: u64 = 0,
    plan_ms: u64 = 0,
    kernel_ms: u64 = 0,
    map_ms: u64 = 0,
    init_ms: u64 = 0,
    warm_ms: u64 = 0,
    residency_ms: u64 = 0,
    verify_ms: u64 = 0,
    commit_ms: u64 = 0,
    disk_read_bytes: u64 = 0,
    total_ms: u64 = 0,
    preempted: u32 = 0,
};

pub const SwitchReq = struct {
    model: []const u8,
    preempt: bool = false,
};

pub const Parsed = union(enum) { ok: SwitchReq, bad: []const u8 };

/// Returns true iff `dir_path` is a SiOQ (.sioq) zero-copy container or folder containing `.sioq` shards.
pub fn isSioqDir(io: std.Io, dir_path: []const u8) bool {
    if (dir_path.len == 0) return false;
    if (std.mem.endsWith(u8, dir_path, ".sioq")) return true;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (std.mem.endsWith(u8, entry.name, ".sioq") or std.mem.eql(u8, entry.name, "sioq_manifest.json")) return true;
    }
    return false;
}

/// Parses `{"model": "NAME", "preempt": false}` (optional `"preempt"` bool).
pub fn parseSwitchBody(a: Allocator, raw: []const u8) Parsed {
    if (raw.len == 0) return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const parsed = json.parse(a, raw) catch return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const v = switch (parsed) {
        .ok => |x| x,
        .err => |message| return .{ .bad = message },
    };
    if (v != .object) return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const m = v.get("model") orelse return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    if (m != .string) return .{ .bad = "model must be a string" };
    if (m.string.len == 0) return .{ .bad = "model must name a SiOQ checkpoint folder" };
    if (m.string.len > model_switch.max_model_bytes) return .{ .bad = "model must be at most 4096 bytes" };
    var preempt = false;
    if (v.get("preempt")) |pv| {
        if (pv != .bool) return .{ .bad = "preempt must be a boolean" };
        preempt = pv.bool;
    }
    return .{ .ok = .{ .model = m.string, .preempt = preempt } };
}

pub fn nsToMs(delta_ns: i128) u64 {
    if (delta_ns <= 0) return 0;
    return @intCast(@divTrunc(delta_ns, std.time.ns_per_ms));
}

pub fn appendTiming(a: Allocator, o: anytype, t: Timing) !void {
    if (t.total_ms == 0 and t.preempted == 0) return;
    try o.put(a, "stage_ms", try json.intValue(a, t.stage_ms));
    try o.put(a, "drain_ms", try json.intValue(a, t.drain_ms));
    try o.put(a, "unload_ms", try json.intValue(a, t.unload_ms));
    try o.put(a, "load_ms", try json.intValue(a, t.load_ms));
    try o.put(a, "plan_ms", try json.intValue(a, t.plan_ms));
    try o.put(a, "kernel_ms", try json.intValue(a, t.kernel_ms));
    try o.put(a, "map_ms", try json.intValue(a, t.map_ms));
    try o.put(a, "init_ms", try json.intValue(a, t.init_ms));
    try o.put(a, "warm_ms", try json.intValue(a, t.warm_ms));
    try o.put(a, "residency_ms", try json.intValue(a, t.residency_ms));
    try o.put(a, "verify_ms", try json.intValue(a, t.verify_ms));
    try o.put(a, "commit_ms", try json.intValue(a, t.commit_ms));
    try o.put(a, "disk_read_bytes", try json.intValue(a, t.disk_read_bytes));
    try o.put(a, "total_ms", try json.intValue(a, t.total_ms));
    try o.put(a, "preempted", try json.intValue(a, t.preempted));
}

const Job = struct {
    gpa: Allocator,
    dir: []u8,
    max_bytes: u64,
};

var prefetch_active: std.atomic.Value(bool) = .init(false);
var prefetch_cancel: std.atomic.Value(bool) = .init(false);

/// Requests any running background prefetch worker to stop immediately so it never fights switchInternal for NVMe queues (B13).
pub fn cancelPending() void {
    prefetch_cancel.store(true, .release);
}

/// Returns total `.sioq` shard bytes inside `dir_path` (used to seed realistic unobserved C_sw & size-ratio guard).
pub fn dirSioqBytes(io: std.Io, dir_path: []const u8) u64 {
    if (dir_path.len == 0) return 0;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (!isSioqShard(entry.name)) continue;
        if (dir.statFile(io, entry.name, .{})) |st| total +|= st.size else |_| {}
    }
    return total;
}

/// SiOQ-Switch strictly prefetches `.sioq` zero-copy shards (never safetensors).
fn isSioqShard(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".sioq");
}

fn adviseFile(io: std.Io, dir: std.Io.Dir, name: []const u8, budget: *u64) void {
    if (budget.* == 0 or prefetch_cancel.load(.acquire)) return;
    var f = dir.openFile(io, name, .{ .mode = .read_only }) catch return;
    defer f.close(io);
    const stat = f.stat(io) catch return;
    if (stat.size == 0) return;
    const len: usize = @intCast(@min(stat.size, budget.*));
    // Issue sequential 16 MiB pread chunks into a scratch buffer (reliably warms macOS UBC & Linux page cache without
    // mmap+immediate-munmap abort, and yields instantly when prefetch_cancel fires; fixes B13).
    const chunk_len: usize = 16 * 1024 * 1024;
    const buf = std.heap.page_allocator.alloc(u8, @min(len, chunk_len)) catch return;
    defer std.heap.page_allocator.free(buf);
    var off: u64 = 0;
    while (off < len and !prefetch_cancel.load(.acquire)) {
        const want = @min(buf.len, len - @as(usize, @intCast(off)));
        const got = f.readPositionalAll(io, buf[0..want], off) catch break;
        if (got == 0) break;
        off += got;
    }
    budget.* -|= off;
}

fn prefetchWorker(job: *Job) void {
    defer {
        job.gpa.free(job.dir);
        job.gpa.destroy(job);
        prefetch_active.store(false, .release);
    }
    var threaded: std.Io.Threaded = .init(job.gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var dir = std.Io.Dir.openDirAbsolute(io, job.dir, .{ .iterate = true }) catch return;
    defer dir.close(io);
    var budget = job.max_bytes;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (prefetch_cancel.load(.acquire)) break;
        if (entry.kind != .file) continue;
        if (!isSioqShard(entry.name)) continue;
        adviseFile(io, dir, entry.name, &budget);
        if (budget == 0) break;
    }
    log.line("sioq_switch_prefetch: completed read-ahead pass on {s} (remaining budget {d} MiB, cancelled={})", .{ job.dir, budget / (1024 * 1024), prefetch_cancel.load(.acquire) });
}

/// Fires a bounded asynchronous read-ahead pass over `.sioq` shards in `dir_path` (at most 1 concurrent job; fixes B13).
pub fn triggerPrefetch(gpa: Allocator, dir_path: []const u8, max_bytes: u64) bool {
    if (prefetch_active.swap(true, .acq_rel)) return false;
    prefetch_cancel.store(false, .release);
    const dir_copy = gpa.dupe(u8, dir_path) catch {
        prefetch_active.store(false, .release);
        return false;
    };
    const job = gpa.create(Job) catch {
        gpa.free(dir_copy);
        prefetch_active.store(false, .release);
        return false;
    };
    job.* = .{ .gpa = gpa, .dir = dir_copy, .max_bytes = max_bytes };
    const th = std.Thread.spawn(.{}, prefetchWorker, .{job}) catch {
        gpa.free(dir_copy);
        gpa.destroy(job);
        prefetch_active.store(false, .release);
        return false;
    };
    th.detach();
    return true;
}

/// POST /v1/switch/prefetch: `{"model": "DIR", "max_gib": 64}` — asynchronously advises OS page cache on `.sioq` shards.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
    const sw = srv.switch_state orelse return;
    const keyed = if (srv.keys) |k| k.enabled() else false;
    if (keyed) {
        if (!auth_scope.maySwitch(conn.key_scopes)) return auth_scope_reply.deny(conn, false, .route);
    } else if (!cancel_ids.allowed(false, conn)) {
        const err = routes.errorValue(a, "without API keys, only a direct loopback caller may prefetch a model", "server_error", "loopback_only") catch return;
        return routes.sendValue(conn, a, 403, err);
    }
    const req = switch (parseSwitchBody(a, raw)) {
        .bad => |why| {
            const err = routes.errorValue(a, why, "invalid_request_error", "invalid_request") catch return;
            return routes.sendValue(conn, a, 400, err);
        },
        .ok => |r| r,
    };
    if (!model_switch.allows(sw, req.model)) {
        const err = routes.errorValue(a, model_switch.not_allowed, "invalid_request_error", "model_not_allowed") catch return;
        return routes.sendValue(conn, a, 403, err);
    }
    if (!isSioqDir(srv.io, req.model)) {
        const err = routes.errorValue(a, "SiOQ-Switch only supports SiOQ (.sioq) zero-copy containers; target contains no .sioq weight shards", "invalid_request_error", "non_sioq_model") catch return;
        return routes.sendValue(conn, a, 400, err);
    }
    var max_bytes: u64 = 64 * 1024 * 1024 * 1024;
    if (json.parse(a, raw)) |p| {
        if (p == .ok and p.ok == .object) {
            if (p.ok.get("max_gib")) |g| {
                if (g == .int) {
                    const gv = std.fmt.parseInt(u64, g.int, 10) catch 0;
                    if (gv > 0 and gv <= 512) max_bytes = gv * 1024 * 1024 * 1024;
                }
            }
        }
    } else |_| {}

    if (!triggerPrefetch(srv.gpa, req.model, max_bytes)) {
        const err = routes.errorValue(a, "failed to spawn prefetch thread", "server_error", "thread_spawn_failed") catch return;
        return routes.sendValue(conn, a, 500, err);
    }

    const o = json.newObject(a) catch return;
    o.put(a, "object", .{ .string = "model_switch_prefetch" }) catch return;
    o.put(a, "model", .{ .string = req.model }) catch return;
    o.put(a, "sioq_only", .{ .bool = true }) catch return;
    o.put(a, "queued", .{ .bool = true }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}
