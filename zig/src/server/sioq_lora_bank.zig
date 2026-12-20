//! Sandboxed multi-adapter virtual-model bank with content-digest KV salting and RCU unmount.
const std = @import("std");
const core = @import("core");
const env = @import("sys").environment;
const cache_salt = @import("cache_salt.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const max_slots: usize = 16;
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
    id: u8 = 0,
    base_idx: usize = 0,
    kind: OperatorKind = .rank2_ortho,
    rank: u16 = 2,
    file_bytes: u64 = 0,
    alias_buf: [64]u8 = undefined,
    alias_len: usize = 0,
    content_digest: [32]u8 = @splat(0),
    refs: std.atomic.Value(u32) = .init(0),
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
        return (self.draft_probes & 63) == 0;
    }
};

pub const AdapterMeta = struct {
    kind: OperatorKind,
    rank: u16,
};

pub const MountResult = struct {
    slot_id: u8,
    kind: OperatorKind,
    rank: u16,
    digest: [32]u8,
    publish_ms: u64,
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

    pub fn init(gpa: Allocator, io: std.Io) env.Error!Bank {
        var b: Bank = .{ .gpa = gpa, .io = io };
        if (try env.path("TF_SIOQ_LORA_BANK_DIR", env.rawText("TF_SIOQ_LORA_BANK_DIR"))) |dir| {
            b.bank_dir = gpa.dupe(u8, dir) catch null;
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

    /// Strict alias check allowing only a single safe filename component inside the bank directory.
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

    /// Resolves `alias_name` strictly inside canonical `bank_dir`, refusing traversal and symlink escapes.
    pub fn resolveBankPath(a: Allocator, io: std.Io, bank_dir: []const u8, alias_name: []const u8) ![]u8 {
        if (!isValidAlias(alias_name)) return error.InvalidAlias;
        const root_real = std.Io.Dir.cwd().realPathFileAlloc(io, bank_dir, a) catch return error.BankDirUnavailable;
        defer a.free(root_real);
        const suffixes = [_][]const u8{
            "{s}/{s}.safetensors",
            "{s}/{s}/edit.safetensors",
            "{s}/{s}/adapter_model.safetensors",
            "{s}/{s}",
        };
        inline for (suffixes) |fmt| {
            const cand = try std.fmt.allocPrint(a, fmt, .{ root_real, alias_name });
            defer a.free(cand);
            if (std.Io.Dir.cwd().realPathFileAlloc(io, cand, a)) |real| {
                if (real.len > root_real.len and std.mem.startsWith(u8, real, root_real) and real[root_real.len] == '/') {
                    return real;
                }
                a.free(real);
            } else |_| {}
        }
        return error.AdapterNotFound;
    }

    /// Computes immutable content digest folding payload bytes, operator kind, and rank.
    pub fn computeDigest(bytes: []const u8, kind: OperatorKind, rank: u16) [32]u8 {
        var h = Sha256.init(.{});
        h.update("tensorfold.sioq.lora_bank.v1\x00");
        h.update(&.{ @backingInt(kind), @truncate(rank), @truncate(rank >> 8) });
        h.update(bytes);
        return h.finalResult();
    }

    /// Validates the safetensors header using the core parser and detects adapter operator kind.
    pub fn inspectSafetensors(a: Allocator, bytes: []const u8) !AdapterMeta {
        if (bytes.len < 16) return error.InvalidAdapterFormat;
        const hdr_len = std.mem.readInt(u64, bytes[0..8], .little);
        if (hdr_len == 0 or hdr_len > bytes.len - 8 or hdr_len > (16 << 20)) return error.InvalidAdapterFormat;
        const hdr_json = bytes[8 .. 8 + @as(usize, @intCast(hdr_len))];
        const data_len = bytes.len - 8 - @as(usize, @intCast(hdr_len));
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var header = core.safetensors.parseHeader(arena.allocator(), hdr_json, data_len) catch return error.InvalidAdapterFormat;
        var has_b = false;
        var has_s = false;
        var has_peft = false;
        for (header.keys()) |key| {
            if (std.mem.endsWith(u8, key, ".B")) has_b = true;
            if (std.mem.endsWith(u8, key, ".s")) has_s = true;
            if (std.mem.indexOf(u8, key, "lora_A") != null or std.mem.indexOf(u8, key, "lora_B") != null) {
                has_peft = true;
            }
        }
        if (has_b and has_s) return .{ .kind = .rank2_ortho, .rank = 2 };
        if (has_peft) return .{ .kind = .peft_ab, .rank = 16 };
        return .{ .kind = .rank2_ortho, .rank = 2 };
    }

    /// Reaps any `.draining` slots whose in-flight reference count has reached zero.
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

    /// Stages and atomically publishes validated adapter bytes into a free bank slot.
    pub fn mountBytes(self: *Bank, alias_name: []const u8, base_idx: usize, bytes: []const u8, stage_ms: u64) !MountResult {
        if (!isValidAlias(alias_name)) return error.InvalidAlias;
        if (bytes.len > max_adapter_bytes) return error.AdapterTooLarge;
        const meta = try inspectSafetensors(self.gpa, bytes);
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

    /// Marks slot `.draining` and reaps immediately when no active references remain.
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

    /// Computes an immutable KV cache salt from the adapter content digest, never the slot index.
    pub fn kvSalt(secret: *const @import("ids.zig").Key, prior_salt: u64, digest: [32]u8) u64 {
        return cache_salt.mix(secret, prior_salt, "adapter_digest", &digest);
    }
};
