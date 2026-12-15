//! SiOQ-Switch R3 W1: Hot-loadable K<=16 Multi-Adapter Virtual-Model Bank.
//! - Immutable content-digest KV salting (N3: never salts by mutable slot index 1..16).
//! - Operator-honest split: `rank2_ortho` (y -= s*B(B^T y)) vs `peft_ab` (W + s*B*A).
//! - Two-phase hot mount: Stage (read/hash/validate off hot path) + atomic Publish between waves.
//! - RCU unmount: removes alias, marks `.draining`, reaps slot only after `refs == 0`.
//! - Admin-auth gated & alias-only resolution strictly inside `--lora-bank` / `TF_SIOQ_LORA_BANK_DIR` (R5).
const std = @import("std");
const json = @import("json");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const routes = @import("routes.zig");
const auth_scope = @import("auth_scope.zig");
const auth_scope_reply = @import("auth_scope_reply.zig");
const cancel_ids = @import("cancel_ids.zig");
const cache_salt = @import("cache_salt.zig");
const log = @import("log.zig");
const Allocator = std.mem.Allocator;

pub const list_path = "/v1/sioq/adapters";
pub const load_path = "/v1/sioq/adapters/load";
pub const delete_prefix = "/v1/sioq/adapters/";
pub const max_slots: usize = 16; // slot IDs 1..16; 0 is base model
pub const max_adapter_bytes: usize = 64 << 20;

pub const OperatorKind = enum(u8) {
    rank2_ortho = 1,
    peft_ab = 2,
};

pub const SlotState = enum(u8) {
    free = 0,
    staging = 1,
    active = 2,
    draining = 3,
};

pub const DraftMode = enum(u8) {
    full = 0,
    off = 1,
};

pub const Slot = struct {
    state: std.atomic.Value(SlotState) = .init(.free),
    id: u8 = 0, // 1..16
    base_idx: usize = 0,
    kind: OperatorKind = .rank2_ortho,
    rank: u16 = 2,
    file_bytes: u64 = 0,
    alias_buf: [64]u8 = undefined,
    alias_len: usize = 0,
    content_digest: [32]u8 = @splat(0),
    refs: std.atomic.Value(u32) = .init(0),
    /// Per-adapter speculative decoding acceptance EWMA with quantized {FULL, OFF} hysteresis.
    ewma_accept: f64 = 1.0,
    draft_mode: DraftMode = .full,
    draft_probes: u64 = 0,
    stage_ms: u64 = 0,
    publish_ms: u64 = 0,

    pub fn alias(self: *const Slot) []const u8 {
        return self.alias_buf[0..self.alias_len];
    }

    pub fn noteDraftAcceptance(self: *Slot, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const rate = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted));
        self.ewma_accept = 0.85 * self.ewma_accept + 0.15 * rate;
        self.draft_probes += 1;
        if (self.draft_mode == .full and self.ewma_accept < 0.35) {
            self.draft_mode = .off;
        } else if (self.draft_mode == .off and self.ewma_accept > 0.45) {
            self.draft_mode = .full;
        }
    }

    pub fn shouldDraft(self: *const Slot) bool {
        if (self.draft_mode == .full) return true;
        // 1-in-64 periodic probe so recovering workloads can re-enable full drafting.
        return (self.draft_probes & 63) == 0;
    }
};

pub const Bank = struct {
    gpa: Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    bank_dir: ?[]u8 = null,
    slots: [max_slots]Slot = blk: {
        var arr: [max_slots]Slot = undefined;
        for (0..max_slots) |i| arr[i] = .{ .id = @intCast(i + 1) };
        break :blk arr;
    },

    pub fn init(gpa: Allocator, io: std.Io) Bank {
        var b: Bank = .{ .gpa = gpa, .io = io };
        if (std.c.getenv("TF_SIOQ_LORA_BANK_DIR")) |raw| {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (s.len > 0) b.bank_dir = gpa.dupe(u8, s) catch null;
        }
        return b;
    }

    pub fn deinit(self: *Bank) void {
        if (self.bank_dir) |d| self.gpa.free(d);
        self.bank_dir = null;
    }

    pub fn setBankDir(self: *Bank, dir: []const u8) !void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.bank_dir) |d| self.gpa.free(d);
        self.bank_dir = try self.gpa.dupe(u8, dir);
    }

    /// Strict alias validation: single safe filename component only (blocks traversal & arbitrary paths; R5).
    pub fn isValidAlias(name: []const u8) bool {
        if (name.len == 0 or name.len > 64) return false;
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
        if (std.mem.indexOf(u8, name, "..") != null) return false;
        for (name) |c| {
            const ok = std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.';
            if (!ok) return false;
        }
        return true;
    }

    /// Resolves `alias` strictly inside `bank_dir`, trying `<alias>.safetensors` then `<alias>/edit.safetensors`.
    pub fn resolveBankPath(a: Allocator, io: std.Io, bank_dir: []const u8, alias_name: []const u8) ![]u8 {
        if (!isValidAlias(alias_name)) return error.InvalidAlias;
        const root_real = std.Io.Dir.cwd().realPathFileAlloc(io, bank_dir, a) catch return error.BankDirUnavailable;
        defer a.free(root_real);
        const candidates = [_][]const u8{
            try std.fmt.allocPrint(a, "{s}/{s}.safetensors", .{ root_real, alias_name }),
            try std.fmt.allocPrint(a, "{s}/{s}/edit.safetensors", .{ root_real, alias_name }),
            try std.fmt.allocPrint(a, "{s}/{s}/adapter_model.safetensors", .{ root_real, alias_name }),
            try std.fmt.allocPrint(a, "{s}/{s}", .{ root_real, alias_name }),
        };
        for (candidates) |cand| {
            const real = std.Io.Dir.cwd().realPathFileAlloc(io, cand, a) catch continue;
            // Enforce strict containment inside root_real (prevents symlink escape!)
            if (real.len > root_real.len and std.mem.startsWith(u8, real, root_real) and real[root_real.len] == '/') {
                return real;
            }
            a.free(real);
        }
        return error.AdapterNotFound;
    }

    /// Computes immutable content digest (N3) folding payload bytes + operator kind + rank.
    pub fn computeDigest(bytes: []const u8, kind: OperatorKind, rank: u16) [32]u8 {
        var h = Sha256.init(.{});
        h.update("tensorfold.sioq.lora_bank.v1\x00");
        h.update(&.{ @intFromEnum(kind), @truncate(rank), @truncate(rank >> 8) });
        h.update(bytes);
        return h.finalResult();
    }

    /// Lightweight safetensors header validation: ensures valid 8-byte little-endian JSON header + operator detection.
    pub fn inspectSafetensors(bytes: []const u8) !struct { kind: OperatorKind, rank: u16 } {
        if (bytes.len < 16) return error.InvalidAdapterFormat;
        const hdr_len = std.mem.readInt(u64, bytes[0..8], .little);
        if (hdr_len == 0 or hdr_len > bytes.len - 8 or hdr_len > (16 << 20)) return error.InvalidAdapterFormat;
        const hdr = bytes[8 .. 8 + @as(usize, @intCast(hdr_len))];
        if (std.mem.indexOf(u8, hdr, ".B\"") != null and std.mem.indexOf(u8, hdr, ".s\"") != null) {
            return .{ .kind = .rank2_ortho, .rank = 2 };
        }
        if (std.mem.indexOf(u8, hdr, "lora_A") != null or std.mem.indexOf(u8, hdr, "lora_B") != null) {
            return .{ .kind = .peft_ab, .rank = 16 };
        }
        return .{ .kind = .rank2_ortho, .rank = 2 };
    }

    /// Reaps any `.draining` slots whose in-flight reference count has reached 0 (RCU retirement).
    pub fn reapDrainingLocked(self: *Bank) void {
        for (&self.slots) |*slot| {
            if (slot.state.load(.acquire) == .draining and slot.refs.load(.acquire) == 0) {
                slot.alias_len = 0;
                slot.content_digest = @splat(0);
                slot.file_bytes = 0;
                slot.state.store(.free, .release);
            }
        }
    }

    /// Two-phase mount from raw validated bytes (used by both HTTP mount and unit tests).
    pub fn mountBytes(
        self: *Bank,
        alias_name: []const u8,
        base_idx: usize,
        bytes: []const u8,
        stage_ms: u64,
    ) !struct { slot_id: u8, kind: OperatorKind, rank: u16, digest: [32]u8, publish_ms: u64 } {
        if (!isValidAlias(alias_name)) return error.InvalidAlias;
        if (bytes.len > max_adapter_bytes) return error.AdapterTooLarge;
        const meta = try inspectSafetensors(bytes);
        const digest = computeDigest(bytes, meta.kind, meta.rank);

        const t_pub0 = std.Io.Clock.awake.now(self.io).toNanoseconds();
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.reapDrainingLocked();

        for (&self.slots) |*slot| {
            if (slot.state.load(.acquire) == .active and std.mem.eql(u8, slot.alias(), alias_name)) {
                return error.AliasAlreadyMounted;
            }
        }
        var chosen: ?*Slot = null;
        for (&self.slots) |*slot| {
            if (slot.state.load(.acquire) == .free) {
                chosen = slot;
                break;
            }
        }
        const slot = chosen orelse return error.BankFull;
        slot.state.store(.staging, .release);
        @memcpy(slot.alias_buf[0..alias_name.len], alias_name);
        slot.alias_len = alias_name.len;
        slot.base_idx = base_idx;
        slot.kind = meta.kind;
        slot.rank = meta.rank;
        slot.file_bytes = bytes.len;
        slot.content_digest = digest;
        slot.ewma_accept = 1.0;
        slot.draft_mode = .full;
        slot.draft_probes = 0;
        slot.stage_ms = stage_ms;
        const t_pub1 = std.Io.Clock.awake.now(self.io).toNanoseconds();
        slot.publish_ms = @intCast(@max(@as(i128, 0), @divTrunc(t_pub1 - t_pub0, std.time.ns_per_ms)));
        slot.state.store(.active, .release);
        return .{ .slot_id = slot.id, .kind = meta.kind, .rank = meta.rank, .digest = digest, .publish_ms = slot.publish_ms };
    }

    /// Acquires a read reference on an active slot (returns digest + slot_id) or null if draining/free.
    pub fn acquireRef(self: *Bank, alias_name: []const u8) ?struct { slot_id: u8, base_idx: usize, digest: [32]u8, kind: OperatorKind } {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (&self.slots) |*slot| {
            if (slot.state.load(.acquire) == .active and std.mem.eql(u8, slot.alias(), alias_name)) {
                _ = slot.refs.fetchAdd(1, .acq_rel);
                return .{ .slot_id = slot.id, .base_idx = slot.base_idx, .digest = slot.content_digest, .kind = slot.kind };
            }
        }
        return null;
    }

    pub fn lookupById(self: *Bank, slot_id: u8) ?struct { digest: [32]u8, kind: OperatorKind, draft_enabled: bool } {
        if (slot_id == 0 or slot_id > max_slots) return null;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const slot = &self.slots[slot_id - 1];
        const st = slot.state.load(.acquire);
        if (st != .active and st != .draining) return null;
        return .{ .digest = slot.content_digest, .kind = slot.kind, .draft_enabled = slot.shouldDraft() };
    }

    pub fn releaseRef(self: *Bank, slot_id: u8) void {
        if (slot_id == 0 or slot_id > max_slots) return;
        const slot = &self.slots[slot_id - 1];
        const prev = slot.refs.fetchSub(1, .acq_rel);
        if (prev == 1 and slot.state.load(.acquire) == .draining) {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            self.reapDrainingLocked();
        }
    }

    /// RCU Unmount: marks slot `.draining`, immediately reclaiming if `refs == 0`. Returns unmounted `slot_id` or null.
    pub fn unmount(self: *Bank, alias_name: []const u8) ?u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (&self.slots) |*slot| {
            if (slot.state.load(.acquire) == .active and std.mem.eql(u8, slot.alias(), alias_name)) {
                const sid = slot.id;
                slot.state.store(.draining, .release);
                self.reapDrainingLocked();
                return sid;
            }
        }
        return null;
    }

    /// Computes the immutable KV cache salt for an adapter request (never uses mutable slot index!).
    pub fn kvSalt(secret: *const @import("ids.zig").Key, prior_salt: u64, digest: [32]u8) u64 {
        return cache_salt.mix(secret, prior_salt, "adapter_digest", &digest);
    }

    /// `GET /v1/sioq/adapters`
    pub fn getList(srv: *Server, conn: *Conn, a: Allocator) void {
        const sc = srv.switch_sched orelse return routes.unknown(conn, a);
        const bank = &sc.lora_bank;
        bank.mutex.lockUncancelable(bank.io);
        defer bank.mutex.unlock(bank.io);
        bank.reapDrainingLocked();
        const o = json.newObject(a) catch return;
        o.put(a, "object", .{ .string = "sioq_lora_bank" }) catch return;
        o.put(a, "max_slots", json.intValue(a, max_slots) catch return) catch return;
        var items: std.ArrayListUnmanaged(json.Value) = .empty;
        for (&bank.slots) |*slot| {
            const st = slot.state.load(.acquire);
            if (st == .free) continue;
            const so = json.newObject(a) catch return;
            so.put(a, "slot", json.intValue(a, slot.id) catch return) catch return;
            so.put(a, "alias", .{ .string = a.dupe(u8, slot.alias()) catch return }) catch return;
            so.put(a, "state", .{ .string = @tagName(st) }) catch return;
            so.put(a, "kind", .{ .string = @tagName(slot.kind) }) catch return;
            so.put(a, "rank", json.intValue(a, slot.rank) catch return) catch return;
            so.put(a, "base_idx", json.intValue(a, slot.base_idx) catch return) catch return;
            so.put(a, "refs", json.intValue(a, slot.refs.load(.acquire)) catch return) catch return;
            so.put(a, "ewma_accept", .{ .float = slot.ewma_accept }) catch return;
            so.put(a, "draft_mode", .{ .string = @tagName(slot.draft_mode) }) catch return;
            const hex = std.fmt.allocPrint(a, "{s}", .{std.fmt.bytesToHex(slot.content_digest[0..8], .lower)}) catch return;
            so.put(a, "digest_prefix", .{ .string = hex }) catch return;
            items.append(a, .{ .object = so }) catch return;
        }
        o.put(a, "adapters", .{ .array = items.items }) catch return;
        routes.sendValue(conn, a, 200, .{ .object = o });
    }

    /// `POST /v1/sioq/adapters/load` — Admin-auth gated, alias-only resolution inside `bank_dir`.
    pub fn postLoad(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
        const sc = srv.switch_sched orelse return routes.unknown(conn, a);
        const keyed = if (srv.keys) |k| k.enabled() else false;
        if (keyed) {
            if (!auth_scope.maySwitch(conn.key_scopes)) return auth_scope_reply.deny(conn, false, .route);
        } else if (!cancel_ids.allowed(false, conn)) {
            return routes.sendValue(conn, a, 403, routes.errorValue(a, "without API keys, only a direct loopback caller may mount adapters", "permission_error", "loopback_only") catch return);
        }
        if (!srv.info.cache_salt) {
            return routes.sendValue(conn, a, 501, routes.errorValue(a, "adapter bank refused: active backend does not support cache_salt (fail-closed against KV poisoning)", "unsupported_error", "cache_salt_required") catch return);
        }
        const parsed = json.parse(a, raw) catch {
            return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid json", "invalid_request_error", "invalid_request") catch return);
        };
        const v = switch (parsed) {
            .ok => |x| x,
            .err => return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid json", "invalid_request_error", "invalid_request") catch return),
        };
        if (v != .object) return routes.sendValue(conn, a, 400, routes.errorValue(a, "expected JSON object", "invalid_request_error", "invalid_request") catch return);
        const alias_v = v.get("alias") orelse return routes.sendValue(conn, a, 400, routes.errorValue(a, "missing required field 'alias'", "invalid_request_error", "missing_alias") catch return);
        if (alias_v != .string or !isValidAlias(alias_v.string)) {
            return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid adapter alias (must be a safe single filename component inside --lora-bank)", "invalid_request_error", "invalid_alias") catch return);
        }
        const base_idx: usize = blk: {
            if (v.get("base_model")) |bm| if (bm == .string) {
                sc.mutex.lockUncancelable(sc.io);
                defer sc.mutex.unlock(sc.io);
                for (0..sc.model_count) |i| {
                    if (std.mem.eql(u8, sc.models[i].alias, bm.string) or std.mem.eql(u8, sc.models[i].dir, bm.string)) break :blk i;
                }
                return routes.sendValue(conn, a, 400, routes.errorValue(a, "base_model is not in the SiOQ-Switch allowlist", "invalid_request_error", "unknown_base_model") catch return);
            };
            break :blk sc.current_idx;
        };

        const bank_dir = sc.lora_bank.bank_dir orelse {
            return routes.sendValue(conn, a, 400, routes.errorValue(a, "adapter bank directory not configured (set TF_SIOQ_LORA_BANK_DIR)", "invalid_request_error", "bank_dir_unconfigured") catch return);
        };
        const t_stage0 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
        const file_path = resolveBankPath(a, srv.io, bank_dir, alias_v.string) catch |err| {
            const msg = switch (err) {
                error.InvalidAlias => "invalid adapter alias",
                error.AdapterNotFound => "adapter alias not found inside configured bank directory",
                else => "failed to resolve adapter inside bank directory",
            };
            return routes.sendValue(conn, a, if (err == error.AdapterNotFound) 404 else 400, routes.errorValue(a, msg, "invalid_request_error", "adapter_resolve_failed") catch return);
        };
        const bytes = std.Io.Dir.cwd().readFileAlloc(srv.io, file_path, a, .limited(max_adapter_bytes)) catch {
            return routes.sendValue(conn, a, 400, routes.errorValue(a, "failed to read adapter file (or exceeds 64 MiB limit)", "invalid_request_error", "adapter_read_failed") catch return);
        };
        const t_stage1 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
        const stage_ms: u64 = @intCast(@max(@as(i128, 0), @divTrunc(t_stage1 - t_stage0, std.time.ns_per_ms)));

        const mounted = sc.lora_bank.mountBytes(alias_v.string, base_idx, bytes, stage_ms) catch |err| {
            const status_code: u16 = switch (err) {
                error.BankFull => 507,
                error.AliasAlreadyMounted => 409,
                else => 400,
            };
            return routes.sendValue(conn, a, status_code, routes.errorValue(a, @errorName(err), "invalid_request_error", @errorName(err)) catch return);
        };
        // R4 W1: Upload weights directly into the live engine's GPU bank slot on the engine thread (0 CUDA graph recaptures).
        var gpu_mounted = false;
        if (base_idx == sc.current_idx) {
            if (srv.engine.vtable.mount_adapter) |mount_fn| {
                mount_fn(srv.engine.ctx, mounted.slot_id, bytes) catch |err| {
                    _ = sc.lora_bank.unmount(alias_v.string);
                    return routes.sendValue(conn, a, 400, routes.errorValue(a, @errorName(err), "invalid_request_error", "gpu_adapter_mount_failed") catch return);
                };
                gpu_mounted = true;
            }
        }
        sc.mutex.lockUncancelable(sc.io);
        sc.addVirtualAliasWithDigest(alias_v.string, base_idx, mounted.slot_id, mounted.digest) catch {};
        sc.mutex.unlock(sc.io);

        log.line("sioq_lora_bank: mounted alias={s} slot={d} base_idx={d} kind={s} gpu={any} stage={d}ms publish={d}ms", .{
            alias_v.string, mounted.slot_id, base_idx, @tagName(mounted.kind), gpu_mounted, stage_ms, mounted.publish_ms,
        });
        const o = json.newObject(a) catch return;
        o.put(a, "mounted", .{ .bool = true }) catch return;
        o.put(a, "gpu_mounted", .{ .bool = gpu_mounted }) catch return;
        o.put(a, "alias", .{ .string = alias_v.string }) catch return;
        o.put(a, "slot", json.intValue(a, mounted.slot_id) catch return) catch return;
        o.put(a, "base_idx", json.intValue(a, base_idx) catch return) catch return;
        o.put(a, "kind", .{ .string = @tagName(mounted.kind) }) catch return;
        o.put(a, "stage_ms", json.intValue(a, stage_ms) catch return) catch return;
        o.put(a, "publish_ms", json.intValue(a, mounted.publish_ms) catch return) catch return;
        const hex = std.fmt.allocPrint(a, "{s}", .{std.fmt.bytesToHex(mounted.digest[0..8], .lower)}) catch return;
        o.put(a, "digest_prefix", .{ .string = hex }) catch return;
        routes.sendValue(conn, a, 200, .{ .object = o });
    }

    /// `DELETE /v1/sioq/adapters/{alias}` — Admin-auth gated RCU unmount.
    pub fn deleteAdapter(srv: *Server, conn: *Conn, a: Allocator, alias_name: []const u8) void {
        const sc = srv.switch_sched orelse return routes.unknown(conn, a);
        const keyed = if (srv.keys) |k| k.enabled() else false;
        if (keyed) {
            if (!auth_scope.maySwitch(conn.key_scopes)) return auth_scope_reply.deny(conn, false, .route);
        } else if (!cancel_ids.allowed(false, conn)) {
            return routes.sendValue(conn, a, 403, routes.errorValue(a, "without API keys, only a direct loopback caller may unmount adapters", "permission_error", "loopback_only") catch return);
        }
        sc.mutex.lockUncancelable(sc.io);
        sc.removeVirtualAlias(alias_name);
        sc.mutex.unlock(sc.io);
        const slot_id = sc.lora_bank.unmount(alias_name) orelse {
            return routes.sendValue(conn, a, 404, routes.errorValue(a, "adapter alias is not mounted", "invalid_request_error", "adapter_not_found") catch return);
        };
        if (srv.engine.vtable.unmount_adapter) |unmount_fn| {
            unmount_fn(srv.engine.ctx, slot_id);
        }
        const o = json.newObject(a) catch return;
        o.put(a, "unmounted", .{ .bool = true }) catch return;
        o.put(a, "alias", .{ .string = alias_name }) catch return;
        routes.sendValue(conn, a, 200, .{ .object = o });
    }
};

test "SiOQ-Switch R2 W1 LoRA bank: path traversal guard, content-digest KV salt isolation, RCU unmount, draft hysteresis" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // 1. Strict path safety (R5)
    try std.testing.expect(Bank.isValidAlias("uncensored-v1"));
    try std.testing.expect(!Bank.isValidAlias("../etc/passwd"));
    try std.testing.expect(!Bank.isValidAlias("/abs/path"));
    try std.testing.expect(!Bank.isValidAlias("sub/dir"));
    try std.testing.expect(!Bank.isValidAlias(".."));

    // 2. Content-digest KV salt survives remount & prevents slot-reuse KV poisoning (N3)
    var bank = Bank.init(gpa, io);
    defer bank.deinit();
    const hdr_x = "{\"layers.0.attn.B\":{\"dtype\":\"F32\"},\"layers.0.attn.s\":{\"dtype\":\"F32\"}}";
    const hdr_y = "{\"layers.0.moe.B\":{\"dtype\":\"F32\"},\"layers.0.moe.s\":{\"dtype\":\"F32\"}} ";
    var bytes_x: [8 + hdr_x.len + 16]u8 = @splat(0x11);
    std.mem.writeInt(u64, bytes_x[0..8], hdr_x.len, .little);
    @memcpy(bytes_x[8 .. 8 + hdr_x.len], hdr_x);
    var bytes_y: [8 + hdr_y.len + 16]u8 = @splat(0x22);
    std.mem.writeInt(u64, bytes_y[0..8], hdr_y.len, .little);
    @memcpy(bytes_y[8 .. 8 + hdr_y.len], hdr_y);

    const mx = try bank.mountBytes("adapter-x", 0, &bytes_x, 4);
    try std.testing.expectEqual(@as(u8, 1), mx.slot_id);
    const key = @import("ids.zig").Key.of("test-secret");
    const salt_x1 = Bank.kvSalt(&key, 0, mx.digest);

    // Hold active ref while unmounting -> slot MUST stay .draining (RCU!) and cannot be reused yet
    const ref_x = bank.acquireRef("adapter-x").?;
    try std.testing.expectEqual(@as(?u8, 1), bank.unmount("adapter-x"));
    try std.testing.expectEqual(SlotState.draining, bank.slots[0].state.load(.acquire));
    // Mount Y while slot 1 is still draining -> MUST get slot 2, never clobbering slot 1!
    const my_while_draining = try bank.mountBytes("adapter-y", 0, &bytes_y, 3);
    try std.testing.expectEqual(@as(u8, 2), my_while_draining.slot_id);
    // Release last ref on X -> slot 1 reaps to .free!
    bank.releaseRef(ref_x.slot_id);
    try std.testing.expectEqual(SlotState.free, bank.slots[0].state.load(.acquire));

    // Now unmount Y and mount Y into slot 1 (exact same slot index 1 that X previously occupied!)
    try std.testing.expectEqual(@as(?u8, 2), bank.unmount("adapter-y"));
    const my_in_slot1 = try bank.mountBytes("adapter-y-reused", 0, &bytes_y, 2);
    try std.testing.expectEqual(@as(u8, 1), my_in_slot1.slot_id);
    const salt_y_slot1 = Bank.kvSalt(&key, 0, my_in_slot1.digest);
    // N3 INVARIANT: distinct content digests produce distinct KV salts EVEN IN THE SAME SLOT 1!
    try std.testing.expect(salt_x1 != salt_y_slot1);
    // Remounting X into slot 2 recovers the EXACT same KV salt!
    const mx_in_slot2 = try bank.mountBytes("adapter-x-remount", 0, &bytes_x, 2);
    try std.testing.expectEqual(@as(u8, 2), mx_in_slot2.slot_id);
    try std.testing.expectEqual(salt_x1, Bank.kvSalt(&key, 0, mx_in_slot2.digest));

    // 3. Per-adapter speculative EWMA hysteresis ({FULL, OFF})
    var slot = &bank.slots[0];
    for (0..12) |_| slot.noteDraftAcceptance(1, 7); // ~14% accept -> trips .off
    try std.testing.expectEqual(DraftMode.off, slot.draft_mode);
    for (0..25) |_| slot.noteDraftAcceptance(6, 7); // ~85% accept -> recovers .full
    try std.testing.expectEqual(DraftMode.full, slot.draft_mode);
}
