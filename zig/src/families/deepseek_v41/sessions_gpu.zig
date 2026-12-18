//! Sessions on the GPU path: DeepSeek-V4.1's side of the family-neutral store over the paged pool (snapshot, resume).

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const pf = @import("forward_prefill.zig");
const cuda = @import("cuda");
const kv = @import("kv");
const fwd = @import("forward.zig");
const eh = @import("engram_host.zig");
const kvs = @import("cuda_kv.zig");
const buffers = @import("buffers.zig");
const ced = @import("ced.zig");
const rowmode = @import("rowmode.zig");
const slots_mod = @import("slots.zig");
const graphs = @import("graphs.zig");
const lockstep = @import("lockstep.zig");
const dspark_emit = @import("dspark_emit.zig");
const api = @import("engine_api");
const sioq_kv_xfer = @import("sioq_kv_xfer.zig");
const phases = @import("phases.zig");

const sessions = kv.sessions;
const Store = sessions.Store;
const Blob = sessions.disk.Blob;

pub const Error = error{ NoPool, BadBlob, SlotNotActive };

pub const Options = struct {
    /// TF_DSV41_SESSIONS (default 1)
    enabled: bool = true,
    disk: ?[]const u8 = null,
    disk_budget: u64 = 64 << 30,
    disk_min_tokens: u64 = 1024,
    /// TF_SESSIONS_DISK_URING (default 1): batched ids reads on one io_uring
    uring: bool = true,
    /// TF_DSV41_SESSION_RESIDENT / _RESIDENT_GIB: idle chats and bytes kept in RAM (null: unlimited; 0: none idle)
    resident: ?u32 = null,
    resident_bytes: ?u64 = null,
    /// TF_DSV41_SESSION_RAM_MIB (default 256)
    ram_bytes: u64 = 256 << 20,
    staging_mib: u32 = 128,
    skip_covered: bool = false,
    delta: bool = false,
    /// TF_DSV41_SESSION_SLOTS=1: the store with several live slots too (default off)
    several: bool = false,
    /// P9: TF_DSV41_THINK_ALIAS (default 1): index `<think>...</think>`-stripped visible transcripts per adapter tag
    think_alias: bool = true,
    /// P9: TF_DSV41_SESSION_COALESCE_TOKENS (default 128): minimum token threshold before persisting tiny turns to disk
    disk_coalesce_tokens: u64 = 128,
};

fn flag(name: [:0]const u8) !bool {
    return @import("sys").environment.read(bool, name, false);
}

/// The store's policy from the family's options: an unset residency stays unlimited, as sessions.Policy reads null.
fn policy(o: Options) sessions.store.Policy {
    return .{ .ram_bytes = o.ram_bytes, .chats = o.resident, .resident_bytes = o.resident_bytes, .skip_covered = o.skip_covered, .delta = o.delta };
}

test "the default session options keep idle chats unlimited; an explicit 0 keeps none" {
    const unset = policy(.{});
    try std.testing.expectEqual(@as(?u32, null), unset.chats);
    try std.testing.expectEqual(@as(?u64, null), unset.resident_bytes);
    const zero = policy(.{ .resident = 0, .resident_bytes = 0 });
    try std.testing.expectEqual(@as(?u32, 0), zero.chats);
    try std.testing.expectEqual(@as(?u64, 0), zero.resident_bytes);
}

pub fn optionsFromEnv() !Options {
    var o: Options = .{};
    o.enabled = try @import("sys").environment.read(bool, "TF_DSV41_SESSIONS", o.enabled);
    o.disk = try @import("sys").environment.path("TF_DSV41_SESSION_DISK", @import("sys").environment.Process.get(.{}, "TF_DSV41_SESSION_DISK"));
    if (try @import("sys").environment.read(?f64, "TF_DSV41_SESSION_DISK_GIB", null)) |v| o.disk_budget = @intFromFloat(v * (1 << 30));
    o.disk_min_tokens = try @import("sys").environment.read(u64, "TF_DSV41_SESSION_DISK_MIN", o.disk_min_tokens);
    o.uring = try @import("sys").environment.read(bool, "TF_SESSIONS_DISK_URING", o.uring);
    o.resident = try @import("sys").environment.read(?u32, "TF_DSV41_SESSION_RESIDENT", o.resident);
    if (try @import("sys").environment.read(?f64, "TF_DSV41_SESSION_RESIDENT_GIB", null)) |v| o.resident_bytes = @intFromFloat(v * (1 << 30));
    if (try @import("sys").environment.read(?u64, "TF_DSV41_SESSION_RAM_MIB", null)) |v| o.ram_bytes = v << 20;
    o.staging_mib = try @import("sys").environment.read(u32, "TF_DSV41_SESSION_STAGING_MIB", o.staging_mib);
    o.skip_covered = try flag("TF_DSV41_SESSION_SKIP_COVERED");
    o.delta = try flag("TF_DSV41_SESSION_DELTA");
    o.several = try flag("TF_DSV41_SESSION_SLOTS");
    o.think_alias = try @import("sys").environment.read(bool, "TF_DSV41_THINK_ALIAS", o.think_alias);
    o.disk_coalesce_tokens = try @import("sys").environment.read(u64, "TF_DSV41_SESSION_COALESCE_TOKENS", o.disk_coalesce_tokens);
    return o;
}

/// What the store is opened over: the live slots and the drafter's blocks (0: drafts off; for the RAM measure only).
pub const Shape = struct { slots: u32 = 1, ds_blocks: u32 = 0, checkpoint: ?[32]u8 = null };

/// One device role of the bounded state at its address when run; `stride`: unviewed stacked role, base + slot x stride.
pub const Piece = struct { role: []const u8, len: usize, stride: u64 = 0 };

pub const Sessions = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    f: *fwd.Forward,
    kx: *kvs.Kv,
    store: Store,
    disk: ?*sessions.Disk = null,
    pieces: []Piece,
    bounded_bytes: u64,
    /// each slot's committed ids (prefill and kept windows append): a saved entry's ids
    hist: []std.ArrayList(i32),
    /// each slot's drafter context start (0 after a reset, pos - n after restoring n rows), for the measure
    ds_valid: []u64,
    measure: kv.sess.Measure,
    /// several slots: the operations run on the activated slot (checked)
    slot_set: ?*slots_mod.SlotSet = null,
    names: std.heap.ArenaAllocator,
    stats: struct { admits: u64 = 0, spills: u64 = 0, waits: u64 = 0, damaged: u64 = 0 } = .{},
    /// several ranks: a restore's verdict agreed (one rank's damaged file sends every rank to a fresh prefill)
    agreement: ?graphs.Agreement = null,
    /// full mode: the drafter's rings ride in the snapshot; a restore sets the pass's context start through `ds_set`
    ds_rings: bool = false,
    ds_set: ?DsSet = null,
    /// P9: visible-transcript `<think>`-stripped aliases, strictly partitioned by `entry_tag` (CED mode + LoRA tag).
    think_alias: bool = true,
    aliases: std.ArrayList(VisibleAlias) = .empty,
    /// P18: set true when the most recent `restoreOn` loaded a full 40-layer cross-backend imported snapshot (`imported_full_kind`).
    last_imported_full: bool = false,

    pub const VisibleAlias = struct {
        entry_id: u32,
        entry_tag: u32,
        raw_len: u64,
        visible_ids: []u32,
        bare_ids: ?[]u32 = null,
    };

    pub const AliasHit = struct {
        id: u32,
        visible_len: u64,
        kv_len: u64,
        ram: bool,
    };

    pub const DsSet = struct { ctx: *anyopaque, set: *const fn (ctx: *anyopaque, slot: u32, valid: u64) void, get: ?*const fn (*anyopaque, u32) u64 = null };

    /// The store over the forward's pool (after Runner.bind: the bounded roles have addresses).
    pub fn init(gpa: std.mem.Allocator, io: std.Io, f: *fwd.Forward, plan: *const buffers.Plan, o: Options, shape: Shape) !*Sessions {
        const kx = f.kv orelse return error.NoPool;
        if (kx.slots.len != shape.slots) return error.SlotRange;
        const s = try gpa.create(Sessions);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .io = io, .f = f, .kx = kx, .store = undefined, .pieces = &.{}, .bounded_bytes = 0, .hist = &.{}, .ds_valid = &.{}, .measure = undefined, .names = std.heap.ArenaAllocator.init(gpa), .think_alias = o.think_alias };
        errdefer s.names.deinit();
        const na = s.names.allocator();
        s.hist = try na.alloc(std.ArrayList(i32), shape.slots);
        @memset(s.hist, .empty);
        s.ds_valid = try na.alloc(u64, shape.slots);
        @memset(s.ds_valid, 0);
        // the bounded roles in a fixed order (both ranks); in row mode a slot's bytes are the plan's / S
        var list: std.ArrayList(Piece) = .empty;
        var la = std.heap.ArenaAllocator.init(gpa);
        defer la.deinit();
        const layers = try f.backbone(la.allocator());
        for (layers) |L| {
            for ([_][]const u8{ "swa.v", "swa.s", "carry" }) |part| {
                const role = try std.fmt.allocPrint(na, "s.L{d}.{s}", .{ L, part });
                const size = plan.sizes.get(role) orelse continue;
                if (f.runner.addressOf(role) == null) return error.Unbound;
                const stacked = shape.slots > 1 and (rowmode.isRing(role) or rowmode.isCarry(role));
                if (stacked and size % shape.slots != 0) return error.Unbound;
                const len = if (stacked) size / shape.slots else size;
                try list.append(na, .{ .role = role, .len = len });
                s.bounded_bytes += len;
            }
        }
        // CED replay: the stash ring (planned in replay mode only; one ring: a prompt's prefill runs on one slot alone)
        for (ced.roles) |role| if (plan.sizes.get(role)) |len| {
            if (f.runner.addressOf(role) == null) return error.Unbound;
            try list.append(na, .{ .role = role, .len = len });
            s.bounded_bytes += len;
        };
        // full mode with drafts: the drafter's rings; replay mode: the decoder replay rewrites what the drafter reads
        const replay = pf.state(f).mode == .replay;
        if (!replay and shape.ds_blocks > 0) {
            const rr: u64 = @intCast(dspark_emit.ringRows(f.cfg));
            for (plan.sizes.keys(), plan.sizes.values()) |role, size| {
                if (!std.mem.startsWith(u8, role, "s.L")) continue;
                const v = std.mem.endsWith(u8, role, ".ring.v");
                if (!v and !std.mem.endsWith(u8, role, ".ring.s")) continue;
                const L = std.fmt.parseInt(u32, role["s.L".len .. std.mem.indexOfScalarPos(u8, role, 3, '.') orelse continue], 10) catch continue;
                if (L < f.cfg.layers) continue;
                const row: u64 = if (v) 576 else 8;
                if (size % (rr * row) != 0) return error.Unbound;
                const ring_slots = size / (rr * row);
                if (f.runner.addressOf(role) == null) return error.Unbound;
                const len = size / ring_slots;
                try list.append(na, .{ .role = try na.dupe(u8, role), .len = len, .stride = if (ring_slots > 1) len else 0 });
                s.bounded_bytes += len;
                s.ds_rings = true;
            }
        }
        s.pieces = list.items;
        // the snapshot as the RAM tier measures it (kv/sess.zig): replay keeps the rings below the decoder
        var rings: u64 = 0;
        var carries: u64 = 0;
        const d = if (replay) try ced.decoderStart(f.cfg) else f.cfg.layers;
        for (layers) |L| {
            if (L < d) rings += 1;
            if (f.cfg.isKvSource(L) and f.cfg.compressRatio(L) == 2) carries += 1;
        }
        s.measure = .{ .rings = rings, .window = f.cfg.window, .carries = carries, .head_dim = f.cfg.head_dim, .hidden = f.cfg.hidden, .hc = f.cfg.hc_mult, .ds_blocks = shape.ds_blocks, .replay = replay };
        if (o.disk) |root| {
            // the tier's compat ident: the families' layout, the split and this rank (a file is one rank's rows)
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            for (kx.layout.families()) |fam| h.update(std.mem.asBytes(&[_]u32{ fam.ratio, fam.row_bytes, @intFromBool(fam.split) }));
            h.update(std.mem.asBytes(&[_]u32{ kx.world, kx.rank, kx.pool.page }));
            const checkpoint = shape.checkpoint orelse return error.MissingCheckpointIdentity;
            const identity = @import("session_identity.zig");
            const semantics = identity.semantics(.{ .config = f.cfg.*, .options = f.opts, .mode = pf.state(f).mode, .ds_blocks = shape.ds_blocks });
            identity.bind(&h, checkpoint, layers, s.pieces, &semantics);
            var full: [32]u8 = undefined;
            h.final(&full);
            // the staging set (TF_DSV41_SESSION_STAGING_MIB) in 8 MiB chunks: a park's or restore's host transient
            const eff_min_tokens = @max(o.disk_min_tokens, o.disk_coalesce_tokens);
            s.disk = try sessions.Disk.open(gpa, io, .{ .root = root, .compat = full[0..16].*, .rank = kx.rank, .world = kx.world, .budget = o.disk_budget, .fresh_start = false, .min_tokens = eff_min_tokens, .staging = @max(2, o.staging_mib / 8), .chunk = 8 << 20, .uring = o.uring });
        }
        errdefer if (s.disk) |dd| dd.close();
        s.store = try Store.init(gpa, io, &kx.pool, kx.dev.store(), s.disk, policy(o));
        errdefer s.store.deinit();
        if (f.comm.world() > 1) s.agreement = try graphs.Agreement.init(f.runner.d, f.comm, f.runner.stream);
        if (s.disk != null) {
            const kept = if (s.agreement) |*a| try s.store.reconcileSplit(a.peer()) else try s.store.reconcile();
            if (!quiet and kept > 0 and f.comm.rank() == 0) std.log.scoped(.dsv41).info("sessions: reconciled {d} saved conversations from NVMe", .{kept});
        }
        f.sess = .{ .ptr = s, .reserve = reserveFn, .commit = commitFn, .save = saveFn, .restore = restoreFn, .reset = resetFn, .prompt = promptFn, .admit = admitFn, .import_kv = importKvFn };
        return s;
    }

    fn reserveFn(ptr: *anyopaque, ids: []const u32) !void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        try s.reserveAt(s.cur(), ids);
    }
    fn commitFn(ptr: *anyopaque, ids: []const u32) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        try s.commitAt(s.cur(), ids);
    }

    fn saveFn(ptr: *anyopaque, entry_tag: u32) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        _ = try s.saveWithTag(entry_tag);
    }

    fn promptFn(ptr: *anyopaque, entry_tag: u32) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        _ = try s.savePromptWithTag(entry_tag);
    }

    fn resetFn(ptr: *anyopaque) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        try s.reset();
    }

    fn restoreFn(ptr: *anyopaque, id: u32, want: fwd.Forward.Want, ids: []const i64) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        const p = try s.gpa.alloc(u32, ids.len);
        defer s.gpa.free(p);
        for (ids, p) |t, *y| y.* = @intCast(t);
        _ = try s.restoreAs(id, want, if (ids.len > 0) p else null);
    }

    /// A follower: the leader's admission (forward.zig op_sess_admit: [op, need, n, spilled ids...]).
    fn admitFn(ptr: *anyopaque, msg: []const i64) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        if (msg.len < 3) return error.BadPlan;
        const n: usize = @intCast(msg[2]);
        if (msg.len != 3 + n) return error.BadPlan;
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(s.gpa);
        for (msg[3..]) |x| try ids.append(s.gpa, @intCast(x));
        try s.applyAdmit(@intCast(msg[1]), ids.items);
    }

    fn importKvFn(ptr: *anyopaque, raw: []const u8, lora_active: bool) anyerror!void {
        const s: *Sessions = @ptrCast(@alignCast(ptr));
        _ = try s.importSioqKv(raw, lora_active);
    }

    pub fn takeImportedFull(s: *Sessions) bool {
        const v = s.last_imported_full;
        s.last_imported_full = false;
        return v;
    }

    pub fn drain(s: *Sessions) !void {
        try s.f.runner.stream.synchronize();
        try s.kx.dev.io.synchronize();
        try s.store.settleAll();
    }
    pub fn close(s: *Sessions) !void {
        try s.drain();
        s.deinitAfterDrain();
    }
    pub fn deinitAfterDrain(s: *Sessions) void {
        s.f.sess = null;
        if (s.agreement) |*a| a.deinit();
        s.clearAliases();
        s.aliases.deinit(s.gpa);
        s.store.deinit();
        if (s.disk) |d| d.close();
        for (s.hist) |*h| h.deinit(s.gpa);
        s.names.deinit();
        s.gpa.destroy(s);
    }

    pub fn clearAliases(s: *Sessions) void {
        for (s.aliases.items) |al| {
            s.gpa.free(al.visible_ids);
            if (al.bare_ids) |b| s.gpa.free(b);
        }
        s.aliases.clearRetainingCapacity();
    }

    /// P9: Strip balanced `<think>...</think>` spans from `ids`.
    /// When `keep_close` is true, retains `think_close` (`</think>`) matching DeepSeek's `drop_thinking=true` template.
    /// Returns `null` with zero allocations when `ids` contains no balanced `<think>...</think>` span.
    pub fn stripThinkingIds(gpa: std.mem.Allocator, ids: []const u32, think_open: u32, think_close: u32, keep_close: bool) !?[]u32 {
        var has_span = false;
        var in_think = false;
        for (ids) |tok| {
            if (!in_think and tok == think_open) {
                in_think = true;
            } else if (in_think and tok == think_close) {
                in_think = false;
                has_span = true;
            }
        }
        if (!has_span) return null;
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        try out.ensureTotalCapacity(gpa, ids.len);
        var i: usize = 0;
        while (i < ids.len) {
            if (ids[i] == think_open) {
                if (std.mem.indexOfScalarPos(u32, ids, i + 1, think_close)) |close_pos| {
                    if (keep_close) out.appendAssumeCapacity(think_close);
                    i = close_pos + 1;
                    continue;
                }
            }
            out.appendAssumeCapacity(ids[i]);
            i += 1;
        }
        if (out.items.len == ids.len) {
            out.deinit(gpa);
            return null;
        }
        return try out.toOwnedSlice(gpa);
    }

    /// P9: Register a `<think>`-stripped visible-transcript alias for saved `entry_id`, scoped strictly to `entry_tag`.
    pub fn registerVisibleAlias(s: *Sessions, entry_id: u32, entry_tag: u32, raw_ids: []const i32) !void {
        if (!s.think_alias) return;
        // Prune evicted/dead aliases and any previous alias for the same entry_id.
        var j: usize = 0;
        while (j < s.aliases.items.len) {
            const al = s.aliases.items[j];
            const alive = al.entry_id != entry_id and s.store.index.has(al.entry_id) and s.store.entry(al.entry_id).live;
            if (!alive) {
                s.gpa.free(al.visible_ids);
                if (al.bare_ids) |b| s.gpa.free(b);
                _ = s.aliases.swapRemove(j);
            } else {
                j += 1;
            }
        }
        const cfg = s.f.cfg;
        const u_ids = try s.gpa.alloc(u32, raw_ids.len);
        defer s.gpa.free(u_ids);
        for (raw_ids, u_ids) |x, *d| d.* = @intCast(x);
        const vis = (try stripThinkingIds(s.gpa, u_ids, cfg.think_open, cfg.think_close, true)) orelse return;
        errdefer s.gpa.free(vis);
        const bare = try stripThinkingIds(s.gpa, u_ids, cfg.think_open, cfg.think_close, false);
        errdefer if (bare) |b| s.gpa.free(b);
        try s.aliases.append(s.gpa, .{
            .entry_id = entry_id,
            .entry_tag = entry_tag,
            .raw_len = raw_ids.len,
            .visible_ids = vis,
            .bare_ids = bare,
        });
    }

    /// P9: Longest visible-transcript `<think>`-stripped alias strictly prefixing `prompt` within `s.tagFor(lora_active)`.
    /// Preserves strict CED mode (bits 0..8) and LoRA adapter-tag (bits 9..31) isolation.
    pub fn findVisibleAlias(s: *Sessions, prompt: []const u32, lora_active: bool) ?AliasHit {
        if (!s.think_alias or s.aliases.items.len == 0) return null;
        const tag = s.tagFor(lora_active);
        var best: ?AliasHit = null;
        for (s.aliases.items) |al| {
            if (al.entry_tag != tag) continue;
            if (!s.store.index.has(al.entry_id)) continue;
            const e = s.store.entry(al.entry_id);
            if (!e.live) continue;
            const forms = [2]?[]const u32{ al.visible_ids, al.bare_ids };
            for (forms) |maybe_vis| {
                const vis = maybe_vis orelse continue;
                if (vis.len == 0 or vis.len >= prompt.len) continue;
                if (!std.mem.eql(u32, prompt[0..vis.len], vis)) continue;
                const cand: AliasHit = .{ .id = al.entry_id, .visible_len = vis.len, .kv_len = al.raw_len, .ram = e.ram };
                if (best == null or cand.visible_len > best.?.visible_len or (cand.visible_len == best.?.visible_len and cand.ram and !best.?.ram)) {
                    best = cand;
                }
            }
        }
        return best;
    }

    /// P9: Splice the cached full thinking prefix ahead of the new turn suffix `prompt[visible_len..]`.
    pub fn spliceAliasPrompt(gpa: std.mem.Allocator, raw_prefix: []const u32, prompt: []const u32, visible_len: usize) ![]u32 {
        if (visible_len > prompt.len) return error.BadAliasSpan;
        const suffix = prompt[visible_len..];
        const out = try gpa.alloc(u32, raw_prefix.len + suffix.len);
        @memcpy(out[0..raw_prefix.len], raw_prefix);
        @memcpy(out[raw_prefix.len..], suffix);
        return out;
    }

    /// The slot the one-slot operations run on (the pool's current slot: slots.zig `activate`).
    pub fn cur(s: *const Sessions) u32 {
        return s.kx.slot.id;
    }

    /// Several slots: the slot's views must be the bound ones (its rings, carries and `Forward.Slot`).
    fn active(s: *const Sessions) !void {
        const ss = s.slot_set orelse return;
        if (ss.active != s.cur()) return error.SlotNotActive;
    }

    /// Slot `slot` committed `ids` (prefill segments and kept windows on the active slot; row windows by slot).
    pub fn commitAt(s: *Sessions, slot: u32, ids: []const u32) !void {
        try s.reserveAt(slot, ids);
        for (ids) |t| s.hist[slot].appendAssumeCapacity(@intCast(t));
    }

    pub fn reserveAt(s: *Sessions, slot: u32, ids: []const u32) !void {
        if (slot >= s.hist.len) return error.SlotRange;
        for (ids) |t| if (t > std.math.maxInt(i32)) return error.BadToken;
        try s.hist[slot].ensureUnusedCapacity(s.gpa, ids.len);
    }
    // -- the bounded state (store.Bounded) ----

    pub const Snap = @import("session_snapshot.zig").Snap;

    /// The "slot" blob: position, tail length, tail; then (CED) the stash's from / hi and ids; then the drafter's rows.
    pub const ced_at: usize = 16 + 4 * eh.max_ngram;
    pub const ds_at: usize = ced_at + 16 + 4 * ced.ring;
    pub const slot_bytes: usize = ds_at + 8;

    pub fn validStart(s: *const Sessions) u64 {
        if (s.ds_set) |ds| if (ds.get) |get| return get(ds.ctx, s.cur());
        return s.ds_valid[s.cur()];
    }
    /// The active slot's bounded state now (device to host, after the stream's work).
    pub fn snapshot(s: *Sessions) !*Snap {
        try s.active();
        const r = s.f.runner;
        var activity: @import("round_progress.zig").Progress.Scope = if (r.progress) |progress| progress.begin(.snapshot) else .{ .owner = null };
        defer activity.end();
        try r.stream.synchronize();
        const p = try s.gpa.create(Snap);
        errdefer s.gpa.destroy(p);
        const sl = &s.f.slot;
        const ds = if (s.measure.ds_blocks > 0) kv.sess.dsRows(sl.pos, s.validStart(), s.measure.window) else 0;
        const stash = if (s.measure.replay) kv.sess.stashRows(sl.pos, sl.ced.from) else 0;
        p.* = .{ .owner = s, .bytes = try s.gpa.alloc(u8, s.bounded_bytes), .pos = sl.pos, .tail = sl.tail, .tail_len = sl.tail_len, .stash = sl.ced, .ds_rows = ds, .measure = s.measure.bytes(sl.pos, stash, ds) };
        errdefer s.gpa.free(p.bytes);
        var at: usize = 0;
        for (s.pieces) |pc| {
            const addr = (r.addressOf(pc.role) orelse return error.Unbound) + s.cur() * pc.stride;
            try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = addr, .len = pc.len }, 0, p.bytes[at..][0..pc.len]);
            at += pc.len;
        }
        return p;
    }

    pub fn uploadSnap(s: *Sessions, p: *const Snap) !void {
        const r = s.f.runner;
        var at: usize = 0;
        for (s.pieces) |pc| {
            const addr = (r.addressOf(pc.role) orelse return error.Unbound) + s.cur() * pc.stride;
            try s.f.upload(addr, p.bytes[at..][0..pc.len]);
            at += pc.len;
        }
        s.f.slot.pos = p.pos;
        s.f.slot.tail = p.tail;
        s.f.slot.tail_len = p.tail_len;
        s.f.slot.ced = p.stash;
        s.ds_valid[s.cur()] = p.pos - p.ds_rows;
        s.dsRestored();
    }

    /// The drafter's rings came back with the entry: its context starts at pos - rows.
    fn dsRestored(s: *Sessions) void {
        if (!s.ds_rings) return;
        const h = s.ds_set orelse return;
        h.set(h.ctx, s.cur(), s.ds_valid[s.cur()]);
    }

    pub fn uploadBlobs(s: *Sessions, bs: []const Blob) !void {
        const m = try @import("session_codec.zig").validate(s, bs);
        const r = s.f.runner;
        for (s.pieces) |pc| {
            const blob = for (bs) |b| {
                if (std.mem.eql(u8, b.name, pc.role)) break b;
            } else unreachable;
            const addr = (r.addressOf(pc.role) orelse return error.Unbound) + s.cur() * pc.stride;
            try s.f.upload(addr, blob.bytes);
        }
        s.f.slot.pos = m.pos;
        s.f.slot.tail = m.tail;
        s.f.slot.tail_len = m.tail_len;
        s.f.slot.ced = m.stash;
        s.ds_valid[s.cur()] = m.pos - m.ds;
        s.dsRestored();
    }

    // -- the operations (every rank, the leader's order) ----

    /// An entry for the slot's committed ids (null: a duplicate), then the slot's pages go back (the entry holds them).
    pub fn save(s: *Sessions, lora_active: bool) !?u32 {
        return s.saveWithTag(s.tagFor(lora_active));
    }

    fn saveWithTag(s: *Sessions, entry_tag: u32) !?u32 {
        const h = &s.hist[s.cur()];
        if (h.items.len != s.f.slot.pos or s.f.slot.pending != null) return error.BadWindow;
        try s.f.sendSess(.save, entry_tag);
        if (h.items.len == 0) return null;
        const snap = try s.snapshot();
        var bounded = snap.bounded();
        bounded.logical_bytes = snap.measure;
        const id = s.store.save(s.kx.slot, bounded, h.items, entry_tag, 0) catch |e| {
            Snap.release(snap);
            return e;
        };
        if (id) |eid| s.registerVisibleAlias(eid, entry_tag, h.items) catch {};
        try s.reset();
        // the residency budget past the save: the least recently used chats parked (streamed) or dropped
        try s.store.settleAll();
        return id;
    }

    /// The served shape's prompt snapshot at its replay point; the slot keeps its pages and goes on prefilling.
    pub fn savePrompt(s: *Sessions, lora_active: bool) !?u32 {
        return s.savePromptWithTag(s.tagFor(lora_active));
    }

    fn savePromptWithTag(s: *Sessions, entry_tag: u32) !?u32 {
        const h = &s.hist[s.cur()];
        if (h.items.len != s.f.slot.pos or s.f.slot.pending != null) return error.BadWindow;
        if (pf.state(s.f).mode == .replay and s.f.slot.ced.hi != s.f.slot.pos) return error.BadWindow;
        try s.f.sendSess(.prompt, entry_tag);
        if (h.items.len == 0) return null;
        const snap = try s.snapshot();
        var bounded = snap.bounded();
        bounded.logical_bytes = snap.measure;
        const id = s.store.save(s.kx.slot, bounded, h.items, entry_tag, prompt_kind) catch |e| {
            Snap.release(snap);
            return e;
        };
        try s.store.settleAll();
        return id;
    }

    /// sessions.Entry.kind: a prompt's replay point (a turn's end is 0; a P18 full 40-layer cross-backend import is 2)
    const prompt_kind: u32 = 1;
    pub const imported_full_kind: u32 = 2;

    /// P18: Expected 64-bit cross-backend adapter tag (0 for base; matches Metal `lora.cache_tag` when LoRA is active).
    pub fn expectedAdapterTag(s: *const Sessions, lora_active: bool) !u64 {
        if (!lora_active) return 0;
        const la = s.f.lora orelse return error.AdapterMismatch;
        const raw_tag = std.mem.readInt(u64, la.cache_digest[0..8], .little);
        return if (raw_tag == 0) 1 else raw_tag;
    }

    /// P18: Import a cross-backend `SIQKV002` compact MLA blob directly into the RAM session store across all TP ranks.
    /// Allocates fresh physical KV pool pages and writes them via `DevicePool.io` without touching any active decode slot.
    pub fn importSioqKv(s: *Sessions, raw: []const u8, lora_active: bool) !api.KvXferImport {
        const expected_tag = try s.expectedAdapterTag(lora_active);
        if (s.f.leads()) {
            _ = try sioq_kv_xfer.validateBlob(s.f.cfg, raw, expected_tag);
            try s.f.sendImportKv(raw, lora_active);
        }

        const t0 = phases.nowNs();
        var unp = try sioq_kv_xfer.unpackToCuda(s.gpa, s.f.cfg, raw, expected_tag, s.kx.world, s.kx.rank, s.kx.layout.opts.split);
        defer unp.deinit(s.gpa);
        const t_unpack = phases.nowNs();

        const pos: u64 = unp.header.token_count;
        if (pos == 0 or pos >= s.kx.slot.capacity) return error.BadShape;
        // Ensure Engram table is open on all ranks even if this import precedes the node's first local prefill.
        if (s.f.engram) |h| _ = try s.f.engramSource(h);

        const npages = sessions.pool.pagesFor(pos, s.kx.pool.page);
        // Ensure enough free pool pages across all residues without touching active decode slots.
        while (s.kx.pool.available() < npages and s.store.oldest != sessions.store.none) {
            _ = try s.store.evict(s.store.oldest);
            try s.store.settleAll();
        }
        if (s.kx.pool.available() < npages) return error.PoolExhausted;

        const pages = try s.gpa.alloc(u32, npages);
        defer s.gpa.free(pages);
        var taken: usize = 0;
        errdefer if (taken > 0) {
            s.kx.pool.drop(pages[0..taken]) catch {};
        };
        for (0..npages) |k| {
            pages[k] = try s.kx.pool.takeAt(@intCast(k));
            taken += 1;
        }

        // Upload unpacked family pages into DevicePool on the async io stream (zero interference with active compute slots).
        const fams = s.kx.layout.families();
        if (unp.family_pages.len != fams.len) return error.BadShape;
        const dev_store = s.kx.dev.store();
        for (fams, 0..) |fam, fi| {
            const logical = unp.family_logical[fi];
            if (logical.len == 0) continue;
            const dev_pages = try s.gpa.alloc(u32, logical.len);
            defer s.gpa.free(dev_pages);
            for (logical, dev_pages) |lp, *dp| {
                dp.* = s.kx.pool.familyPage(fam, pages[lp]);
            }
            try dev_store.write(@intCast(fi), dev_pages, unp.family_pages[fi]);
        }
        try dev_store.publish();
        const t_upload = phases.nowNs();

        // Build the bounded Snap (40-layer SWA rings + ratio-2 carries + Engram tail).
        const snap = try s.gpa.create(Snap);
        var snap_owned = true;
        errdefer if (snap_owned) s.gpa.destroy(snap);
        const bytes = try s.gpa.alloc(u8, s.bounded_bytes);
        errdefer if (snap_owned) s.gpa.free(bytes);
        @memset(bytes, 0);

        var at: usize = 0;
        for (s.pieces) |pc| {
            defer at += pc.len;
            if (!std.mem.startsWith(u8, pc.role, "s.L")) continue;
            const dot = std.mem.indexOfScalarPos(u8, pc.role, 3, '.') orelse continue;
            const layer = std.fmt.parseInt(u32, pc.role[3..dot], 10) catch continue;
            if (layer >= s.f.cfg.layers) continue;
            const suffix = pc.role[dot + 1 ..];
            if (std.mem.eql(u8, suffix, "swa.v")) {
                if (pc.len != unp.swa_v[layer].len) return error.BadShape;
                @memcpy(bytes[at..][0..pc.len], unp.swa_v[layer]);
            } else if (std.mem.eql(u8, suffix, "swa.s")) {
                if (pc.len != unp.swa_s[layer].len) return error.BadShape;
                @memcpy(bytes[at..][0..pc.len], unp.swa_s[layer]);
            } else if (std.mem.eql(u8, suffix, "carry")) {
                var ci: usize = 0;
                for (s.f.cfg.kv_sources.items()) |src| {
                    if (s.f.cfg.compressRatio(src) == 2) {
                        if (src == layer) break;
                        ci += 1;
                    }
                }
                if (ci >= unp.carries.len or pc.len != unp.carries[ci].len) return error.BadShape;
                @memcpy(bytes[at..][0..pc.len], unp.carries[ci]);
            }
        }

        var tail: [eh.max_ngram]u32 = @splat(0);
        var tail_len: usize = 0;
        if (s.f.engram) |h| {
            const keep: usize = @min(unp.tokens.len, h.max_ngram - 1);
            @memcpy(tail[0..keep], unp.tokens[unp.tokens.len - keep ..]);
            tail_len = keep;
        }
        snap.* = .{
            .owner = s,
            .bytes = bytes,
            .pos = pos,
            .tail = tail,
            .tail_len = tail_len,
            .stash = .{},
            .ds_rows = 0,
            .measure = s.measure.bytes(pos, 0, 0),
        };
        var bounded = snap.bounded();
        bounded.logical_bytes = snap.measure;

        const ids_i32 = try s.gpa.alloc(i32, unp.tokens.len);
        defer s.gpa.free(ids_i32);
        for (unp.tokens, ids_i32) |tok, *dst| {
            if (tok > std.math.maxInt(i32)) return error.BadToken;
            dst.* = @intCast(tok);
        }

        const entry_tag = s.tagFor(lora_active);
        const maybe_id = s.store.savePages(pages, bounded, ids_i32, entry_tag, imported_full_kind) catch |e| {
            snap_owned = false;
            Snap.release(snap);
            return e;
        };
        snap_owned = false;
        // Release our caller hold; the store entry now holds the pages (or frees them if duplicate).
        try s.kx.pool.drop(pages);
        taken = 0;
        try s.store.settleAll();

        if (!quiet and s.f.comm.rank() == 0) {
            std.log.scoped(.dsv41).info("sioq-kv-xfer: imported {d} tokens ({d} bytes, unpack {d:.2} ms, upload {d:.2} ms, entry={d}, dup={})", .{
                unp.header.token_count,
                raw.len,
                @as(f64, @floatFromInt(t_unpack - t0)) / 1e6,
                @as(f64, @floatFromInt(t_upload - t_unpack)) / 1e6,
                maybe_id orelse 0,
                maybe_id == null,
            });
        }
        return .{
            .token_count = unp.header.token_count,
            .bytes = raw.len,
            .unpack_ns = t_unpack - t0,
            .upload_ns = t_upload - t_unpack,
            .entry_id = maybe_id orelse 0,
            .duplicate = maybe_id == null,
            .adapter_tag = unp.header.adapter_tag,
        };
    }

    /// Composes the base session tag (bits 0..8: CED/prefill mode) with a 23-bit adapter tag in bits 9..31.
    pub fn composeTag(base: u32, adapter_tag_hi: u23) u32 {
        return (base & 0x1ff) | (@as(u32, adapter_tag_hi) << 9);
    }

    /// The entries' tag: bits 0..8 carry CED/prefill mode, bits 9..31 carry the non-zero LoRA adapter tag when active.
    pub fn tagFor(s: *const Sessions, lora_active: bool) u32 {
        const base: u32 = if (pf.state(s.f).mode == .replay) ced.tag else ced.tag_fast;
        if (!lora_active) return base;
        const la = s.f.lora orelse return base;
        return composeTag(base, la.cache_tag_hi);
    }

    /// The slot empty, its pages back (a session entry may hold them), its reservation gone.
    pub fn reset(s: *Sessions) !void {
        try s.kx.release();
        s.f.slot = .{};
        s.hist[s.cur()].clearRetainingCapacity();
        s.ds_valid[s.cur()] = 0;
    }

    /// Admits the request, then restores the longest entry strictly prefixing `prompt`; its position (0: none).
    pub fn resume_(s: *Sessions, prompt: []const u32, max_new: ?u64, lora_active: bool) !u64 {
        if (s.f.slot.pos != 0 or s.kx.slot.len != 0) return error.SlotNotEmpty;
        return (try @import("request_admission.zig").resumeRequest(s, prompt, max_new orelse 0, lora_active)).at;
    }

    /// The longest saved entry that strictly prefixes `prompt` (a row must remain to prefill), null: none.
    pub fn find(s: *Sessions, prompt: []const u32, lora_active: bool) !?sessions.store.Hit {
        const ids = try s.gpa.alloc(i32, prompt.len);
        defer s.gpa.free(ids);
        for (ids, prompt) |*d, t| d.* = @intCast(t);
        const h = (try s.store.find(s.tagFor(lora_active), ids)) orelse return null;
        return if (h.pos >= prompt.len) null else h;
    }

    /// The pool decision for a request (kv/sess.zig `admit`; the round planner's: kv/sched.zig).
    pub fn poolPlan(s: *Sessions, n: u64, max_new: u64, hit: ?sessions.store.Hit, held: []const u32, extra: u32, spills: *std.ArrayList(u32)) !kv.sess.Plan {
        return kv.sess.admit(&s.store, hit, n, max_new, s.kx.slot.capacity, held, extra, spills);
    }

    pub const Resumed = struct { at: u64 = 0, damaged: bool = false, miss: sessions.store.Miss = .{} };

    /// The round planner's admission into the empty slot: `spills` evicted, `hit` restored, `miss` the account (#3686).
    pub fn resumePlanned(s: *Sessions, prompt: []const u32, need: u32, hit: ?sessions.store.Hit, spills: []const u32, miss: sessions.store.Miss) !Resumed {
        if (s.f.slot.pos != 0 or s.kx.slot.len != 0) return error.SlotNotEmpty;
        s.stats.admits += 1;
        try s.f.sendSessAdmit(need, spills);
        try s.applyAdmit(need, spills);
        s.ds_valid[s.cur()] = 0;
        var r = try s.resumeHit(prompt, hit);
        r.miss = miss;
        return r;
    }

    fn resumeHit(s: *Sessions, prompt: []const u32, hit: ?sessions.store.Hit) !Resumed {
        const h = hit orelse return .{};
        const n = prompt.len;
        // out of RAM no tokens are indexed: the history is the prompt's prefix
        const ids: ?[]const u32 = if (s.store.entry(h.id).ram) null else prompt[0..@intCast(h.pos)];
        const want: fwd.Forward.Want = .{ .pos = h.pos, .key = s.store.entry(h.id).key };
        try s.f.sendRestore(h.id, want, ids);
        if (!try s.restoreAs(h.id, want, ids)) return .{ .damaged = true };
        std.log.scoped(.dsv41).info("sessions: slot {d} resumed {d} of {d} prompt tokens from {s}", .{ s.cur(), h.pos, n, if (h.ram) "RAM" else "NVMe" });
        return .{ .at = h.pos };
    }

    fn applyAdmit(s: *Sessions, need: u32, spills: []const u32) !void {
        for (spills) |id| _ = try s.store.evict(id);
        try s.store.settleAll();
        s.stats.spills += spills.len;
        s.kx.slot.reserve(need);
    }

    /// Entry `id` into the empty slot, agreed (lockstep.zig); false: not back on some rank, so a miss everywhere.
    pub fn restore(s: *Sessions, id: u32, ids: ?[]const u32) !bool {
        return s.restoreAs(id, null, ids);
    }

    pub fn restoreAs(s: *Sessions, id: u32, want: ?fwd.Forward.Want, ids: ?[]const u32) !bool {
        if (s.f.slot.pos != 0 or s.kx.slot.len != 0) return error.SlotNotEmpty;
        try s.active();
        const pos = if (want) |w| w.pos else s.store.entry(id).pos;
        const g: ?lockstep.Agree = if (s.agreement) |*a| blk: {
            const x = a.agree();
            break :blk .{ .ctx = x.ctx, .all = x.all };
        } else null;
        if (!try lockstep.agreed(g, s.restoreOn(id, want, ids), "a session restore", s.f.comm.rank())) {
            try s.kx.truncate(0);
            s.f.slot = .{};
            s.hist[s.cur()].clearRetainingCapacity();
            s.ds_valid[s.cur()] = 0;
            s.last_imported_full = false;
            // a cache miss from here: the entry out of RAM and its file deleted, on every rank alike
            if (s.store.index.has(id)) {
                if (s.store.entry(id).ram) try s.store.drop(id);
                if (s.store.entry(id).live) try s.store.forget(id);
            }
            s.stats.damaged += 1;
            if (!quiet) std.log.scoped(.dsv41).warn("sessions: slot {d}: the entry of {d} tokens did not come back; its prompt prefills from 0", .{ s.cur(), pos });
            return false;
        }
        try s.kx.dev.syncTables();
        return true;
    }

    /// This rank's restore of `id`: pages and bounded state (RAM or NVMe), the position, the slot's history.
    fn restoreOn(s: *Sessions, id: u32, want: ?fwd.Forward.Want, ids: ?[]const u32) !void {
        if (want) |w| try w.check(&s.store.index, id);
        const e = s.store.entry(id);
        const pos = e.pos;
        const is_imported_full = e.extra.kind == imported_full_kind;
        if (e.ram) {
            const b = try s.store.restoreRam(id, s.kx.slot);
            try s.uploadSnap(@ptrCast(@alignCast(b.ptr)));
        } else try s.restoreDisk(id);
        if (s.f.slot.pos != pos) return error.RestoredPosition;
        s.last_imported_full = is_imported_full;
        const h = &s.hist[s.cur()];
        try h.resize(s.gpa, pos);
        // RAM: the path's indexed tokens; NVMe: the ids the leader sent (its prompt's prefix)
        const given: ?[]i32 = if (ids) |x| try s.gpa.alloc(i32, x.len) else null;
        defer if (given) |gv| s.gpa.free(gv);
        if (given) |gv| for (ids.?, gv) |t, *y| {
            y.* = @intCast(t);
        };
        try s.store.historyOf(id, given, h.items);
    }

    fn restoreDisk(s: *Sessions, id: u32) !void {
        const j = try s.store.beginRestore(id, s.kx.slot);
        var restored = (try s.store.settle(j)) orelse return error.BadBlob;
        defer restored.deinit(s.gpa);
        try s.uploadBlobs(restored.blobs);
    }

    /// Every RAM entry parked to the NVMe tier now (a server parks through the budget).
    pub fn parkAll(s: *Sessions) !u32 {
        var n: u32 = 0;
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(s.gpa);
        var id = s.store.oldest;
        while (id != sessions.store.none) : (id = s.store.entry(id).extra.newer) try ids.append(s.gpa, id);
        for (ids.items) |e| if (try s.store.beginPark(e)) |j| {
            _ = try s.store.settle(j);
            n += 1;
        };
        return n;
    }
};

test "cuda sessions: LoRA tag partitioning preserves bits 0..8 and strictly isolates Store.find" {
    const t = std.testing;
    const a = t.allocator;
    const cuda_lora = @import("cuda_lora.zig");

    const id_a = cuda_lora.Adapter.computeCacheIdentity(@splat(0x11), 1.0);
    const id_b = cuda_lora.Adapter.computeCacheIdentity(@splat(0x11), 0.5);
    try t.expect(id_a.tag_hi != 0 and id_b.tag_hi != 0 and id_a.tag_hi != id_b.tag_hi);

    // Test both replay (`ced.tag`) and fast (`ced.tag_fast`) base tags.
    for ([_]u32{ ced.tag, ced.tag_fast }) |base| {
        const tag_base = Sessions.composeTag(base, 0);
        const tag_lora_a = Sessions.composeTag(base, id_a.tag_hi);
        const tag_lora_b = Sessions.composeTag(base, id_b.tag_hi);

        try t.expectEqual(base, tag_base);
        try t.expect(tag_base != tag_lora_a);
        try t.expect(tag_lora_a != tag_lora_b);
        try t.expectEqual(base, tag_lora_a & 0x1ff);
        try t.expectEqual(base, tag_lora_b & 0x1ff);
        try t.expectEqual(@as(u32, id_a.tag_hi), tag_lora_a >> 9);
    }

    // Exercise `Sessions.tagFor(false)` vs `Sessions.tagFor(true)` directly on `Sessions` + `Forward` + `Adapter`.
    var pf_state: pf.State = .{ .mode = .replay };
    var f: fwd.Forward = undefined;
    f.prefill_state = &pf_state;
    var adapter: cuda_lora.Adapter = undefined;
    adapter.cache_digest = id_a.digest;
    adapter.cache_tag_hi = id_a.tag_hi;
    f.lora = &adapter;
    var sess: Sessions = undefined;
    sess.f = &f;

    try t.expectEqual(ced.tag, sess.tagFor(false));
    try t.expectEqual(Sessions.composeTag(ced.tag, id_a.tag_hi), sess.tagFor(true));
    try t.expect(sess.tagFor(false) != sess.tagFor(true));
    try t.expectEqual(ced.tag, sess.tagFor(true) & 0x1ff);

    pf_state.mode = .full;
    try t.expectEqual(ced.tag_fast, sess.tagFor(false));
    try t.expectEqual(Sessions.composeTag(ced.tag_fast, id_a.tag_hi), sess.tagFor(true));
    try t.expectEqual(ced.tag_fast, sess.tagFor(true) & 0x1ff);

    // Without a loaded adapter, `tagFor(true)` falls back safely to base tag.
    f.lora = null;
    try t.expectEqual(ced.tag_fast, sess.tagFor(true));

    // Verify `sessions.Store` partitions identical token prefixes cleanly between base and LoRA tags.
    const fams = [_]sessions.Family{.{ .name = "kv", .ratio = 1, .row_bytes = 1 }};
    var pool = try sessions.Pool.init(a, .{ .families = &fams, .page = 16 }, 256, 1, 0);
    defer pool.deinit();
    var host_pool = try sessions.HostPool.init(a, &pool);
    defer host_pool.deinit();
    var store = try sessions.Store.init(a, t.io, &pool, host_pool.store(), null, .{ .ram_bytes = 1 << 20 });
    defer store.deinit();

    const Bound = struct {
        marker: u32,
        fn bytes(_: *anyopaque) u64 {
            return 1;
        }
        fn blobs(_: *anyopaque, _: std.mem.Allocator) ![]sessions.disk.Blob {
            return error.Unused;
        }
        fn release(_: *anyopaque) void {}
        fn value(b: *@This()) sessions.store.Bounded {
            return .{ .ptr = b, .vtable = &.{ .nbytes = bytes, .blobs = blobs, .release = release } };
        }
    };

    const slot = try pool.newSlot(256);
    const prefix = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 };
    const query = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };

    const tag_base = Sessions.composeTag(ced.tag, 0);
    const tag_lora_a = Sessions.composeTag(ced.tag, id_a.tag_hi);
    const tag_lora_b = Sessions.composeTag(ced.tag, id_b.tag_hi);

    var b_base: Bound = .{ .marker = 1 };
    try slot.ensure(prefix.len);
    const eid_base = (try store.save(slot, b_base.value(), &prefix, tag_base, 1)).?;
    _ = try slot.releaseAll();

    // Base saved -> LoRA A and LoRA B must miss!
    try t.expectEqual(@as(?sessions.store.Hit, null), try store.find(tag_lora_a, &query));
    try t.expectEqual(@as(?sessions.store.Hit, null), try store.find(tag_lora_b, &query));
    try t.expectEqual(eid_base, (try store.find(tag_base, &query)).?.id);

    // Save same prefix under LoRA A -> both Base and LoRA A hit their own distinct entries; LoRA B still misses.
    var b_lora: Bound = .{ .marker = 2 };
    try slot.ensure(prefix.len);
    const eid_lora_a = (try store.save(slot, b_lora.value(), &prefix, tag_lora_a, 1)).?;
    _ = try slot.releaseAll();

    try t.expect(eid_base != eid_lora_a);
    try t.expectEqual(eid_base, (try store.find(tag_base, &query)).?.id);
    try t.expectEqual(eid_lora_a, (try store.find(tag_lora_a, &query)).?.id);
    try t.expectEqual(@as(?sessions.store.Hit, null), try store.find(tag_lora_b, &query));
}

test "P9 cuda sessions: <think> visible-transcript alias keys strictly preserve LoRA tag isolation" {
    const t = std.testing;
    const a = t.allocator;
    const cuda_lora = @import("cuda_lora.zig");
    const config = @import("config.zig");

    var cfg: config.Config = .{};
    cfg.think_open = 201;
    cfg.think_close = 202;

    const id_a = cuda_lora.Adapter.computeCacheIdentity(@splat(0x33), 1.0);
    var pf_state: pf.State = .{ .mode = .full };
    var f: fwd.Forward = undefined;
    f.cfg = &cfg;
    f.prefill_state = &pf_state;
    var adapter: cuda_lora.Adapter = undefined;
    adapter.cache_digest = id_a.digest;
    adapter.cache_tag_hi = id_a.tag_hi;
    f.lora = &adapter;

    const fams = [_]sessions.Family{.{ .name = "kv", .ratio = 1, .row_bytes = 1 }};
    var pool = try sessions.Pool.init(a, .{ .families = &fams, .page = 16 }, 256, 1, 0);
    defer pool.deinit();
    var host_pool = try sessions.HostPool.init(a, &pool);
    defer host_pool.deinit();
    var store = try sessions.Store.init(a, t.io, &pool, host_pool.store(), null, .{ .ram_bytes = 1 << 20 });
    defer store.deinit();

    const Bound = struct {
        fn bytes(_: *anyopaque) u64 {
            return 1;
        }
        fn blobs(_: *anyopaque, _: std.mem.Allocator) ![]sessions.disk.Blob {
            return error.Unused;
        }
        fn release(_: *anyopaque) void {}
        fn value(b: *@This()) sessions.store.Bounded {
            return .{ .ptr = b, .vtable = &.{ .nbytes = bytes, .blobs = blobs, .release = release } };
        }
    };

    var sess: Sessions = undefined;
    sess.gpa = a;
    sess.f = &f;
    sess.store = store;
    sess.think_alias = true;
    sess.aliases = .empty;
    defer {
        sess.clearAliases();
        sess.aliases.deinit(a);
        store = sess.store;
    }

    const slot = try pool.newSlot(256);
    // Turn 1 raw tokens containing <think> 90 91 92 </think>
    const turn1_raw = [_]i32{ 1, 2, 3, 201, 90, 91, 92, 202, 4, 5 };
    const tag_base = sess.tagFor(false);
    const tag_lora = sess.tagFor(true);
    try t.expect(tag_base != tag_lora);

    var b_base: Bound = .{};
    try slot.ensure(turn1_raw.len);
    const eid_base = (try sess.store.save(slot, b_base.value(), &turn1_raw, tag_base, 0)).?;
    _ = try slot.releaseAll();
    try sess.registerVisibleAlias(eid_base, tag_base, &turn1_raw);

    // Turn 2 with DeepSeek `drop_thinking=true` (retains `</think>` = 202)
    const turn2_keep = [_]u32{ 1, 2, 3, 202, 4, 5, 6, 7 };
    // Turn 2 with generic client stripping both `<think>` and `</think>`
    const turn2_bare = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };

    const h_keep = sess.findVisibleAlias(&turn2_keep, false).?;
    try t.expectEqual(eid_base, h_keep.id);
    try t.expectEqual(@as(u64, 6), h_keep.visible_len);
    try t.expectEqual(@as(u64, turn1_raw.len), h_keep.kv_len);

    const h_bare = sess.findVisibleAlias(&turn2_bare, false).?;
    try t.expectEqual(eid_base, h_bare.id);
    try t.expectEqual(@as(u64, 5), h_bare.visible_len);
    try t.expectEqual(@as(u64, turn1_raw.len), h_bare.kv_len);

    // LoRA request MUST NOT match base visible-transcript alias!
    try t.expectEqual(@as(?Sessions.AliasHit, null), sess.findVisibleAlias(&turn2_keep, true));
    try t.expectEqual(@as(?Sessions.AliasHit, null), sess.findVisibleAlias(&turn2_bare, true));

    // Register same turn under LoRA -> base and LoRA hit only their own isolated entries!
    var b_lora: Bound = .{};
    try slot.ensure(turn1_raw.len);
    const eid_lora = (try sess.store.save(slot, b_lora.value(), &turn1_raw, tag_lora, 0)).?;
    _ = try slot.releaseAll();
    try sess.registerVisibleAlias(eid_lora, tag_lora, &turn1_raw);
    try t.expect(eid_base != eid_lora);
    try t.expectEqual(eid_base, sess.findVisibleAlias(&turn2_keep, false).?.id);
    try t.expectEqual(eid_lora, sess.findVisibleAlias(&turn2_keep, true).?.id);

    // Splice helper preserves full cached raw prefix + new turn suffix cleanly.
    const raw_u32 = [_]u32{ 1, 2, 3, 201, 90, 91, 92, 202, 4, 5 };
    const spliced = try Sessions.spliceAliasPrompt(a, &raw_u32, &turn2_keep, @intCast(h_keep.visible_len));
    defer a.free(spliced);
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 201, 90, 91, 92, 202, 4, 5, 6, 7 }, spliced);
}
