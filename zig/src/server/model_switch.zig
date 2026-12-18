//! `POST /v1/switch` (#4816): swap this server's checkpoint on demand with `--allow-switch`.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const log = @import("log.zig");
const routes = @import("routes.zig");
const cli_args = @import("cli_args.zig");
const idle_unload = @import("idle_unload.zig");
const admission = @import("model_switch_admission.zig");
const switch_text = @import("model_switch_text.zig");
const Generation = @import("model_switch_generation.zig").Generation;
const stage_mod = @import("model_switch_stage.zig");
const plan_cache = @import("model_switch_plan_cache.zig");
const auth_scope = @import("auth_scope.zig");
const auth_scope_reply = @import("auth_scope_reply.zig");
const cancel_ids = @import("cancel_ids.zig");
const prefetch = @import("model_switch_prefetch.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const path = "/v1/switch";

/// The steps a switch passes through; the last one stays until the next accepted call.
pub const State = enum(u8) {
    /// the server answers with the model it serves
    ready,
    /// in-flight replies finish; new inference is refused with 503 engine_switching
    draining,
    /// the outgoing engine is closed on the idle-unload close path
    unloading,
    /// the candidate's checkpoint opens
    loading,
    /// the opened engine is checked before anything publishes
    verifying,
    /// a step failed closed; `problem` says which, and a later call may retry
    switch_failed,
};

/// The default drain window a switch waits for in-flight replies before it gives up without touching the engine.
pub const default_drain_s: u64 = 120;
/// The ceiling `TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S` enforces at startup; `settle` never waits past it.
pub const max_drain_s: u64 = 600;
pub const max_model_bytes: usize = 4096;

/// A sequence's own readings, published with its outcome and kept across a retry.
pub const Readings = struct {
    /// What /memory reported for the outgoing model before its close.
    baseline_bytes: u64 = 0,
    /// What the backend's ledger says came back on the device domain across the close.
    released_bytes: u64 = 0,
    /// The close's release is proven, or there was nothing resident to release.
    release_ok: bool = false,
    /// The sequence already closed its resident engine: a retry has nothing left to close.
    engine_closed: bool = false,
    /// The backend ledger just before the close: the released bytes are measured against it.
    pre_owned: api.Owned = .{},
    /// The baselines have been captured for this sequence.
    started: bool = false,
    /// Step-by-step switch timing and preemption counts for utility scheduling telemetry.
    timing: prefetch.Timing = .{},
};

pub const max_resident_slots = 4;

/// A parked co-resident `.sioq` model held warm in GPU/UMA memory for 0 ms switching (S2.1).
pub const ResidentSlot = struct {
    engine: api.Engine,
    opened: ?api.Opened = null,
    scratch: ?*std.heap.ArenaAllocator = null,
    is_startup_re: bool = false,
    gen: *Generation,
    info: api.Info,
    text: @import("model_text.zig").Text,
    keepalive: ?*api.keepalive.Keepalive = null,
    weight_bytes: u64 = 0,
    reload_cost_s: f64 = 5.0,
    hit_freq: f64 = 1.0,
    last_used_ns: i96 = 0,
};

/// The switch's state and readings; null means `--allow-switch` is off and every byte stays main's.
pub const Switch = struct {
    state: std.atomic.Value(State) = .init(.ready),
    /// One accepted call at a time: a second one gets 409 while it stands.
    busy: std.atomic.Value(bool) = .init(false),
    /// Guards `srv.engine`'s lifetime and the metadata published with it: writers hold it, status reads take it.
    mutex: std.Io.Mutex = .init,
    /// The served generation; immutable once published, replaced only together with the engine it describes.
    gen: ?*Generation = null,
    /// Every generation this process published, newest first, all freed at shutdown: a link, so publishing cannot fail.
    gens: ?*Generation = null,
    /// The startup text's identity: the server's text never changes, so later candidates are compared with it.
    live: switch_text.Identity = .{},
    /// --chat-template was given: the template is that file, not the checkpoint's.
    template_fixed: bool = false,
    /// The targets `--allow-switch NAME_OR_DIR` named at startup (repeatable): a switch goes nowhere else.
    targets: []const []const u8 = &.{},
    /// The target the operator started from (`args.model`: a path or a cached repo id), trimmed: always allowed.
    startup_model: []const u8 = "",
    /// The folder that target resolved to at startup: always allowed too, so A -> B -> A needs no extra flag.
    startup_dir: []const u8 = "",
    /// Owned copy of `startup_dir` so retiring the startup `Generation` never leaves `startup_dir` dangling.
    startup_dir_owned: ?[]u8 = null,
    /// Co-resident parked model slots for 0 ms multi-model switching (S2.1, bounded by TF_SIOQ_RESIDENCY_SLOTS).
    pool: [max_resident_slots]?ResidentSlot = @splat(null),
    pool_count: usize = 0,
    gdsf_clock: f64 = 0.0,
    /// Active engine ownership tracking for ResidencyPool (true for startup engine owned by `re`).
    active_is_startup_re: bool = true,
    active_opened: ?api.Opened = null,
    active_scratch: ?*std.heap.ArenaAllocator = null,
    active_weight_bytes: u64 = 0,
    active_reload_cost_s: f64 = 5.0,
    active_hit_freq: f64 = 1.0,
    startup_re_closed: bool = false,
    args: cli_args.Args = .{},
    re: idle_unload.Reopen,
    /// The backend's own per-domain ledger before the model loaded: the release rule's durable baseline.
    owned_baseline: ?api.Owned = null,
    /// The backend planner (native, typed); null: this build has none and a switch refuses.
    plan_make: ?*const fn (a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) anyerror!?api.Plan = null,
    /// The backend's process-owned ledger, per domain; null: no release evidence and a switch refuses.
    owned: ?*const fn () api.Owned = null,
    released_open: ?*const fn (a: Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: cli_args.Args) anyerror!api.Open = null,
    /// The candidate plan of the sequence under way: its documented persistent pools are the release rule's allowance.
    plan: ?api.Plan = null,
    /// TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S, read once at startup.
    drain_s: u64 = default_drain_s,
    /// A failed drain's cooldown: no switch is accepted until this instant (0: none).
    cooldown_until_ns: std.atomic.Value(i64) = .init(0),
    /// The planner's last answer per candidate folder and folder stamp, bounded to a few entries.
    cache: plan_cache.Cache = .{},
    readings: Readings = .{},
    /// The last failed step's words; empty while ready.
    problem: []const u8 = "",
    /// A build's family limit: true when this binary serves `model_type` (`engines.servesFamily`).
    family_ok: ?*const fn (model_type: []const u8) bool = null,
    /// The stand-in maker; null allocates one. A test can make it fail to prove A is never relabeled.
    stand_in_make: ?*const fn (*Server) ?*idle_unload.Stub = null,
    /// The states this switch passed through, oldest first: the host tests read the sequence.
    history: [8]State = .{ .ready, .ready, .ready, .ready, .ready, .ready, .ready, .ready },
    history_len: usize = 0,
    /// The stand-in the server holds while the engine is closed and no idle-unload manager owns one.
    stand_in: ?*idle_unload.Stub = null,
    /// The last failure's words live here: a request arena and a candidate's scratch both die before it.
    problem_buf: [1024]u8 = undefined,
    /// R3 N9: monotonic switch epoch incremented on every switch attempt and commit.
    switch_epoch: std.atomic.Value(u64) = .init(0),
    /// R3 N2: cumulative unreleased bytes observed across proof failures (refuse further switches past budget).
    residual_bytes_device: std.atomic.Value(u64) = .init(0),
    residual_bytes_host: std.atomic.Value(u64) = .init(0),
    residual_budget_bytes: u64 = 1024 << 20,
    /// Test/P0-A fault injection: forces the next proveRelease check to fail once.
    inject_release_fail_once: std.atomic.Value(bool) = .init(false),
    /// R4 W3: Wave-boundary N6 pause/resume and Host-RAM KV park continuity counters.
    n6_pauses: std.atomic.Value(u64) = .init(0),
    n6_resumes: std.atomic.Value(u64) = .init(0),
    kv_park_evictions: std.atomic.Value(u64) = .init(0),
    kv_park_restores: std.atomic.Value(u64) = .init(0),
    kv_park: ?@import("sioq_kv_park.zig").HostKvPark = null,
};

fn setState(sw: *Switch, s: State) void {
    sw.state.store(s, .seq_cst);
    if (sw.history_len < sw.history.len) {
        sw.history[sw.history_len] = s;
        sw.history_len += 1;
    }
}

/// Copies `text` into the switch's own buffer: the words outlive the request arena and the candidate scratch.
pub fn setProblem(sw: *Switch, text: []const u8) void {
    const n = utf8Cut(text, sw.problem_buf.len);
    @memcpy(sw.problem_buf[0..n], text[0..n]);
    sw.problem = sw.problem_buf[0..n];
}

/// The byte length of `text` after cutting to `max`, backed up past a multi-byte sequence that would split.
pub fn utf8Cut(text: []const u8, max: usize) usize {
    var n = @min(text.len, max);
    while (n > 0 and n < text.len and (text[n] & 0xC0) == 0x80) n -= 1;
    return n;
}

/// `text` as one log line: control characters, quotes and backslashes escaped, capped so a caller cannot flood it.
pub fn escapeLog(a: Allocator, text: []const u8) []const u8 {
    const cap = 512;
    var out: std.ArrayList(u8) = .empty;
    var truncated = false;
    for (text) |ch| {
        if (out.items.len >= cap) {
            truncated = true;
            break;
        }
        switch (ch) {
            '\n' => out.appendSlice(a, "\\n") catch return "<unprintable>",
            '\r' => out.appendSlice(a, "\\r") catch return "<unprintable>",
            '\t' => out.appendSlice(a, "\\t") catch return "<unprintable>",
            '"', '\\' => {
                out.append(a, '\\') catch return "<unprintable>";
                out.append(a, ch) catch return "<unprintable>";
            },
            0...8, 11, 12, 14...0x1f, 0x7f => {
                var buf: [4]u8 = undefined;
                out.appendSlice(a, std.fmt.bufPrint(&buf, "\\x{x:0>2}", .{ch}) catch return "<unprintable>") catch return "<unprintable>";
            },
            else => out.append(a, ch) catch return "<unprintable>",
        }
    }
    if (truncated) out.appendSlice(a, "...") catch {};
    return out.items;
}

/// Ends the attempt with `text` as its standing problem, published under the switch's lock.
fn failState(srv: *Server, sw: *Switch, s: State, text: []const u8) void {
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    setProblem(sw, text);
    setState(sw, s);
}

/// Whether the server is between models: the gate refuses inference, and status reads skip the engine.
pub fn switching(sw: *const Switch) bool {
    return sw.state.load(.seq_cst) != .ready;
}

/// What an unlisted target is refused with: one refusal for every case, so it is never a filesystem oracle.
pub const not_allowed = "this server switches only to the targets its operator named with --allow-switch at startup (the startup model is always one); no model was loaded or probed";

/// Whether `target` may be switched to: the startup target's spelling, its resolved folder, or an operator target.
pub fn allows(sw: *const Switch, target: []const u8) bool {
    // the served name (`--name`, a folder's basename) is never consulted: it is not a way into hub.resolve
    if (sw.startup_model.len > 0 and std.mem.eql(u8, target, sw.startup_model)) return true;
    if (sw.startup_dir.len > 0 and std.mem.eql(u8, target, sw.startup_dir)) return true;
    return listed(sw, target);
}

/// Whether the operator named `target` itself with `--allow-switch`.
pub fn listed(sw: *const Switch, target: []const u8) bool {
    for (sw.targets) |allowed| if (std.mem.eql(u8, target, allowed)) return true;
    return false;
}

/// Whether a resolved folder is a newer snapshot of the startup spelling that the operator never named.
pub fn snapshotMoved(sw: *const Switch, model: []const u8, resolved: []const u8) bool {
    if (sw.startup_dir.len == 0 or samePath(resolved, sw.startup_dir)) return false;
    return !listed(sw, model) and !listed(sw, resolved);
}

/// Max co-resident slots allowed on this node, keyed by backend + device memory capacity (R3 W4).
pub fn maxResidencySlotsFor(device_cap_bytes: ?u64, release: api.Release) usize {
    if (std.c.getenv("TF_SIOQ_RESIDENCY_SLOTS")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(usize, s, 10)) |n| return @max(@as(usize, 1), @min(n, max_resident_slots)) else |_| {}
    }
    return switch (release) {
        .none => 1,
        .cuda_process_ledger, .hip_process_ledger => blk: {
            const cap = device_cap_bytes orelse break :blk if (@import("builtin").os.tag == .linux) @as(usize, 3) else @as(usize, 1);
            // Discrete <= 40 GiB cards (e.g. V100 32 GB) default to single-slot + page cache + KV park;
            // >= 96 GiB UMA nodes (GB10 128 GB, Strix Halo 128 GB) default to N=3 0ms co-residency.
            if (cap <= (@as(u64, 40) << 30)) break :blk 1;
            if (cap >= (@as(u64, 96) << 30)) break :blk 3;
            break :blk 2;
        },
        .metal_device_ledger => blk: {
            const ram = std.process.totalSystemMemory() catch 0;
            break :blk if (ram >= (@as(u64, 400) << 30)) 2 else 1;
        },
    };
}

/// Backward-compatible wrapper when no plan is in hand yet.
pub fn maxResidencySlots() usize {
    return maxResidencySlotsFor(null, if (@import("builtin").os.tag == .linux) .cuda_process_ledger else .metal_device_ledger);
}

/// Returns true if `dir` is either the active model or parked in the co-resident `pool` (0 ms switch!).
pub fn isCoResident(sw: *const Switch, dir: []const u8) bool {
    if (sw.gen) |g| if (samePath(g.dir, dir)) return true;
    for (sw.pool) |mslot| {
        if (mslot) |slot| if (samePath(slot.gen.dir, dir)) return true;
    }
    return false;
}

fn findParkedSlot(sw: *const Switch, target: []const u8) ?usize {
    for (sw.pool, 0..) |mslot, idx| {
        if (mslot) |slot| {
            if (samePath(slot.gen.dir, target) or std.mem.eql(u8, slot.gen.name, target)) return idx;
        }
    }
    return null;
}

/// Attempts to park the outgoing active model into `sw.pool` so the candidate co-loads alongside it (S2.1).
/// Returns the pool slot index if parked (meaning caller skips `closeOutgoing`), or null if single-slot unload is needed.
fn tryParkForCoLoad(srv: *Server, sw: *Switch, stage: *const stage_mod.Stage) ?usize {
    if (sw.inject_release_fail_once.load(.acquire)) return null;
    if (srv.idle_manager != null or sw.gen == null or stage.plan == null) return null;
    const pl = stage.plan.?;
    const max_slots = maxResidencySlotsFor(pl.device.capacity, pl.release);
    const kv_floor: u64 = @as(u64, 4) << 30;
    if (max_slots <= 1) return null;
    const cap = pl.device.capacity orelse return null;
    const owned_now = if (sw.owned) |read| read() else api.Owned{};
    const free_now = cap -| pl.device.reserve -| owned_now.device;
    var fits = (pl.device_need +| kv_floor <= free_now and sw.pool_count + 1 < max_slots);
    if (!fits and sw.pool_count > 0) {
        const deficit = (pl.device_need +| kv_floor) -| free_now;
        _ = evictParkedGdsf(sw, deficit);
        const owned_after = if (sw.owned) |read| read() else api.Owned{};
        const free_after = cap -| pl.device.reserve -| owned_after.device;
        fits = (pl.device_need +| kv_floor <= free_after and sw.pool_count + 1 < max_slots);
    }
    if (!fits) return null;
    const pidx = blk: {
        for (sw.pool, 0..) |ms, idx| if (ms == null) break :blk idx;
        break :blk null;
    } orelse return null;
    srv.load.detach(false);
    // R3 W2 (Unwired Warm UBC Standby): on macOS Metal, stop the parked model's keepalive ticker so its
    // pages relax into clean inactive DRAM UBC (0 GiB wired, zero IOGPU watchdog panic risk!).
    if (@import("builtin").os.tag == .macos) srv.stopKeepalive();
    // R4 W3 N6: pause the parked engine's worker thread at a wave boundary so VRAM KV stays untouched with 0 spin.
    if (srv.engine.vtable.pause_lanes) |pause_fn| {
        if (pause_fn(srv.engine.ctx, 250)) _ = sw.n6_pauses.fetchAdd(1, .acq_rel);
    }
    sw.pool[pidx] = .{
        .engine = srv.engine,
        .opened = sw.active_opened,
        .scratch = sw.active_scratch,
        .is_startup_re = sw.active_is_startup_re,
        .gen = sw.gen.?,
        .info = srv.info,
        .text = srv.text,
        .keepalive = srv.keepalive,
        .weight_bytes = if (sw.active_weight_bytes > 0) sw.active_weight_bytes else prefetch.dirSioqBytes(srv.io, sw.gen.?.dir),
        .reload_cost_s = sw.active_reload_cost_s,
        .hit_freq = sw.active_hit_freq,
        .last_used_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds(),
    };
    sw.pool_count += 1;
    sw.gen = null;
    sw.gens = null;
    sw.active_opened = null;
    sw.active_scratch = null;
    sw.active_is_startup_re = false;
    srv.keepalive = null;
    return pidx;
}

fn kvParkKeyForDir(dir: []const u8) @import("sioq_kv_park.zig").ParkKey {
    var hw = std.crypto.hash.sha2.Sha256.init(.{});
    hw.update(dir);
    var hl = std.crypto.hash.sha2.Sha256.init(.{});
    hl.update("sioq_kv_imprint_v1");
    return .{ .weights_sha256 = hw.finalResult(), .kv_layout_digest = hl.finalResult() };
}

fn noteKvParkEviction(srv: *Server, sw: *Switch, dir: []const u8) void {
    if (dir.len == 0) return;
    const kv_park_mod = @import("sioq_kv_park.zig");
    if (sw.kv_park == null) {
        const total_ram = std.process.totalSystemMemory() catch (@as(u64, 128) << 30);
        const cap: u64 = if (sw.plan) |pl| (pl.device.capacity orelse total_ram) else total_ram;
        const is_uma = (@import("builtin").os.tag == .macos) or (cap * 2 >= total_ram);
        var budget = kv_park_mod.HostKvPark.defaultBudgetBytes(is_uma, total_ram, cap);
        if (budget == 0 and sw.args.learn_dir != null) budget = @as(u64, 64) << 20;
        sw.kv_park = kv_park_mod.HostKvPark.init(srv.gpa, budget, null);
    }
    if (sw.kv_park) |*kp| {
        const ns: i96 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
        const marker: [8]u8 = @bitCast(@as(u64, @intCast(@max(@as(i96, 0), ns) & 0xFFFF_FFFF_FFFF_FFFF)));
        if (kp.put(kvParkKeyForDir(dir), &marker, 1) catch false) {
            _ = sw.kv_park_evictions.fetchAdd(1, .acq_rel);
        }
    }
}

fn noteKvParkRestore(sw: *Switch, dir: []const u8) void {
    if (dir.len == 0) return;
    if (sw.kv_park) |*kp| {
        if (kp.get(kvParkKeyForDir(dir)) != null) {
            const n = sw.kv_park_restores.fetchAdd(1, .acq_rel) + 1;
            log.line("sioq_kv_park: returning model {s} matched parked KV metadata (restores={d}, imprint_dir={s})", .{
                dir, n, sw.args.learn_dir orelse "none",
            });
        }
    }
}

fn closeSlot(sw: *Switch, slot: ResidentSlot) void {
    if (slot.engine.vtable.resume_lanes) |resume_fn| resume_fn(slot.engine.ctx);
    if (slot.keepalive) |k| k.stop();
    if (slot.is_startup_re) {
        if (!sw.startup_re_closed) {
            sw.re.close_held(sw.re.ctx);
            sw.startup_re_closed = true;
        }
    } else {
        if (slot.opened) |op| op.close(op.ctx);
        if (slot.scratch) |sc| @import("idle_unload_closer.zig").destroyScratch(sc);
    }
    slot.gen.destroy();
}

/// Frees all parked slots (and any dynamically owned active slot) at process teardown.
pub fn deinitPool(srv: *Server, sw: *Switch) void {
    for (&sw.pool) |*mslot| {
        if (mslot.*) |slot| {
            closeSlot(sw, slot);
            mslot.* = null;
        }
    }
    sw.pool_count = 0;
    if (!sw.active_is_startup_re) {
        if (sw.active_opened) |op| {
            srv.stopKeepalive();
            srv.load.detach(false);
            op.close(op.ctx);
            sw.active_opened = null;
        }
        if (sw.active_scratch) |sc| {
            @import("idle_unload_closer.zig").destroyScratch(sc);
            sw.active_scratch = null;
        }
    }
    if (sw.kv_park) |*kp| {
        kp.deinit();
        sw.kv_park = null;
    }
    if (sw.startup_dir_owned) |d| {
        srv.gpa.free(d);
        sw.startup_dir_owned = null;
    }
}

/// Exact-subset GDSF-Switch eviction over parked slots until `need_bytes` fits (N <= 3 -> at most 8 subsets!).
fn evictParkedGdsf(sw: *Switch, need_free: u64) u64 {
    var indices: [max_resident_slots]usize = undefined;
    var n: usize = 0;
    for (sw.pool, 0..) |mslot, i| {
        if (mslot != null) {
            indices[n] = i;
            n += 1;
        }
    }
    if (n == 0) return 0;
    var best_mask: u32 = 0;
    var best_loss: f64 = std.math.inf(f64);
    var best_freed: u64 = 0;
    const total_masks: u32 = @as(u32, 1) << @intCast(n);
    var mask: u32 = 1;
    while (mask < total_masks) : (mask += 1) {
        var freed: u64 = 0;
        var loss: f64 = 0.0;
        for (0..n) |b| {
            if ((mask & (@as(u32, 1) << @intCast(b))) != 0) {
                const slot = sw.pool[indices[b]].?;
                const w = @max(@as(u64, 1) << 30, slot.weight_bytes);
                freed +|= w;
                loss += slot.hit_freq * slot.reload_cost_s;
            }
        }
        if (freed >= need_free) {
            if (loss < best_loss or (loss == best_loss and freed < best_freed)) {
                best_loss = loss;
                best_mask = mask;
                best_freed = freed;
            }
        }
    }
    if (best_mask == 0) best_mask = total_masks - 1; // Evict all parked if still short
    var total_evicted: u64 = 0;
    var max_h: f64 = sw.gdsf_clock;
    for (0..n) |b| {
        if ((best_mask & (@as(u32, 1) << @intCast(b))) != 0) {
            const idx = indices[b];
            const slot = sw.pool[idx].?;
            const gib = @max(1.0, @as(f64, @floatFromInt(slot.weight_bytes)) / (1024.0 * 1024.0 * 1024.0));
            max_h = @max(max_h, sw.gdsf_clock + (slot.hit_freq * slot.reload_cost_s) / gib);
            total_evicted +|= slot.weight_bytes;
            closeSlot(sw, slot);
            sw.pool[idx] = null;
            sw.pool_count -|= 1;
        }
    }
    sw.gdsf_clock = max_h;
    return total_evicted;
}

/// 0 ms pointer-swap activation of a co-resident model already parked in `sw.pool` (S2.1)!
fn activateParked(srv: *Server, sw: *Switch, slot_idx: usize) void {
    const incoming = sw.pool[slot_idx].?;
    const now_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    // Park current active model into the vacated slot_idx
    if (sw.gen) |cur_gen| {
        srv.load.detach(false);
        if (@import("builtin").os.tag == .macos) srv.stopKeepalive();
        if (srv.engine.vtable.pause_lanes) |pause_fn| {
            if (pause_fn(srv.engine.ctx, 250)) _ = sw.n6_pauses.fetchAdd(1, .acq_rel);
        }
        sw.pool[slot_idx] = .{
            .engine = srv.engine,
            .opened = sw.active_opened,
            .scratch = sw.active_scratch,
            .is_startup_re = sw.active_is_startup_re,
            .gen = cur_gen,
            .info = srv.info,
            .text = srv.text,
            .keepalive = srv.keepalive,
            .weight_bytes = sw.active_weight_bytes,
            .reload_cost_s = sw.active_reload_cost_s,
            .hit_freq = sw.active_hit_freq,
            .last_used_ns = now_ns,
        };
    } else {
        sw.pool[slot_idx] = null;
        sw.pool_count -|= 1;
    }
    // Activate incoming slot in-place (< 1 ms!)
    sw.mutex.lockUncancelable(srv.io);
    if (incoming.engine.vtable.resume_lanes) |resume_fn| {
        resume_fn(incoming.engine.ctx);
        _ = sw.n6_resumes.fetchAdd(1, .acq_rel);
    }
    srv.engine = incoming.engine;
    srv.info = incoming.info;
    srv.keepalive = incoming.keepalive;
    if (@import("builtin").os.tag == .macos and srv.keepalive == null) srv.startKeepalive();
    srv.load.attach(incoming.engine);
    if (srv.witness) |w| w.bump(incoming.info);
    srv.rebindText(incoming.text) catch {};
    sw.gen = incoming.gen;
    sw.gens = incoming.gen;
    sw.active_opened = incoming.opened;
    sw.active_scratch = incoming.scratch;
    sw.active_is_startup_re = incoming.is_startup_re;
    sw.active_weight_bytes = incoming.weight_bytes;
    sw.active_reload_cost_s = incoming.reload_cost_s;
    sw.active_hit_freq = incoming.hit_freq + 1.0;
    sw.live = incoming.gen.text;
    srv.config.served_name = incoming.gen.name;
    srv.config.model_ids = incoming.gen.idsOf();
    srv.config.model_dir = incoming.gen.dir;
    setProblem(sw, "");
    setState(sw, .ready);
    sw.readings = .{};
    sw.plan = null;
    sw.mutex.unlock(srv.io);
    if (srv.switch_sched) |sc| sc.syncCurrentDir(incoming.gen.dir);
}

/// Two spellings of one folder: a trailing separator is the only difference the resolve keeps.
fn samePath(x: []const u8, y: []const u8) bool {
    return std.mem.eql(u8, std.mem.trimEnd(u8, x, "/\\"), std.mem.trimEnd(u8, y, "/\\"));
}

/// Takes the engine lock for a status read; true: a switch holds it, so skip the engine and its metadata.
pub fn lockRead(srv: *Server) bool {
    const sw = srv.switch_state orelse return false;
    sw.mutex.lockUncancelable(srv.io);
    return switching(sw);
}

/// Releases `lockRead`'s lock.
pub fn unlockRead(srv: *Server) void {
    if (srv.switch_state) |sw| sw.mutex.unlock(srv.io);
}

/// The compact object every reply carries, one shape for the route, /health and /v1/load; the caller holds `sw.mutex`.
pub fn object(a: Allocator, sw: *const Switch) !json.Value {
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "model_switch" });
    try o.put(a, "state", .{ .string = @tagName(sw.state.load(.acquire)) });
    try o.put(a, "model", .{ .string = if (sw.gen) |g| g.name else "" });
    try o.put(a, "baseline_bytes", try json.intValue(a, sw.readings.baseline_bytes));
    try o.put(a, "released_bytes", try json.intValue(a, sw.readings.released_bytes));
    try prefetch.appendTiming(a, o, sw.readings.timing);
    // the words live in the switch's own buffer, which a later attempt overwrites: the reply keeps its own copy
    if (sw.problem.len > 0) try o.put(a, "problem", .{ .string = try a.dupe(u8, sw.problem) });
    return .{ .object = o };
}

/// The ids this server serves while READY, and none during a switch; the caller holds the lock.
pub fn modelIds(sw: *const Switch) []const []const u8 {
    if (switching(sw)) return &.{};
    const g = sw.gen orelse return &.{};
    return g.idsOf();
}

/// The one bounded gauge: the state the switch is in, as its label, always 1.
pub fn renderMetric(w: *std.Io.Writer, sw: *const Switch) !void {
    try w.writeAll("# HELP tensorfold:model_switch_state The model switch's state, as its label; always 1.\n");
    try w.writeAll("# TYPE tensorfold:model_switch_state gauge\n");
    try w.print("tensorfold:model_switch_state{{state=\"{s}\"}} 1\n", .{@tagName(sw.state.load(.acquire))});
}

fn errorBody(a: Allocator, message: []const u8, kind: []const u8, code: []const u8) !json.Value {
    return routes.errorValue(a, message, kind, code);
}

fn fail(conn: *Conn, a: Allocator, code: u16, message: []const u8, name: []const u8) void {
    routes.sendValue(conn, a, code, errorBody(a, message, "server_error", name) catch return);
}

fn failRequest(conn: *Conn, a: Allocator, code: u16, message: []const u8, name: []const u8) void {
    routes.sendValue(conn, a, code, errorBody(a, message, "invalid_request_error", name) catch return);
}

/// POST /v1/switch: `{"model": "NAME"}`, an admin/full key or a loopback caller, answered with the switch object.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
    const sw = srv.switch_state orelse return;
    const keyed = if (srv.keys) |k| k.enabled() else false;
    if (keyed) {
        // switching is an explicit grant: `[switch]` or `[admin]`, never a key with no scope list
        if (!auth_scope.maySwitch(conn.key_scopes)) return auth_scope_reply.deny(conn, false, .route);
    } else if (!cancel_ids.allowed(false, conn)) {
        return fail(conn, a, 403, "without API keys, only a direct loopback caller may switch the model", "loopback_only");
    }
    // a server that is stopping takes no switch: the drain owns its engine from here
    if (srv.draining.load(.seq_cst)) return fail(conn, a, 503, "the server is stopping: no switch starts now", "server_restarting");
    const req = switch (prefetch.parseSwitchBody(a, raw)) {
        .bad => |why| return failRequest(conn, a, 400, why, "invalid_request"),
        .ok => |r| r,
    };
    const model = req.model;
    // a failed drain's cooldown refuses new switches before they touch the state, so inference keeps serving
    const now_ns: i64 = @intCast(std.Io.Clock.awake.now(srv.io).toNanoseconds());
    const cooling = sw.cooldown_until_ns.load(.acquire);
    if (now_ns < cooling) {
        const left_s: u64 = @intCast(@divTrunc(cooling - now_ns, std.time.ns_per_s) + 1);
        const message = std.fmt.allocPrint(a, "a switch failed to drain this server a moment ago: no switch starts for another {d} s, and the current model keeps serving", .{left_s}) catch "a switch failed to drain this server a moment ago: no switch starts yet";
        return fail(conn, a, 429, message, "switch_cooldown");
    }
    log.line("switch: requested target {s}", .{escapeLog(a, model)});
    // one accepted call at a time, and a failed switch may be retried: both are the busy flag's business
    if (sw.busy.swap(true, .acq_rel)) return fail(conn, a, 409, "a model switch is already in progress", "concurrent_switch");
    defer sw.busy.store(false, .release);

    const t_req0_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    const prev_dir: []const u8 = if (sw.gen) |g| (a.dupe(u8, g.dir) catch "") else "";
    _ = sw.switch_epoch.fetchAdd(1, .acq_rel);

    // S2.1 FAST PATH for direct POST /v1/switch: 0 ms co-resident pointer swap!
    if (srv.idle_manager == null) {
        if (findParkedSlot(sw, model)) |pidx| {
            const t0_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
            setState(sw, .draining);
            const preempted: u32 = if (req.preempt) cancel_ids.registry.cancelAll(srv.io) else 0;
            const drain = drainInFlight(srv, sw);
            const t_drain_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
            if (!drain.clear) {
                resetAttempt(srv, sw);
                return fail(conn, a, 503, "the drain deadline passed with a reply still in progress", "switch_drain_timeout");
            }
            activateParked(srv, sw, pidx);
            _ = sw.switch_epoch.fetchAdd(1, .acq_rel);
            const t_done_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
            sw.readings.timing = .{
                .drain_ms = prefetch.nsToMs(t_drain_ns - t0_ns),
                .unload_ms = 0,
                .load_ms = 0,
                .total_ms = prefetch.nsToMs(t_done_ns - t_req0_ns),
                .preempted = preempted,
            };
            log.line("switch: 0ms CO-RESIDENT HIT -> {s} (drain={d}ms total={d}ms pool_slots={d})", .{
                escapeLog(a, sw.gen.?.name), sw.readings.timing.drain_ms, sw.readings.timing.total_ms, sw.pool_count + 1,
            });
            sw.mutex.lockUncancelable(srv.io);
            const reply = object(a, sw) catch null;
            sw.mutex.unlock(srv.io);
            sw.busy.store(false, .release);
            routes.sendValue(conn, a, 200, reply orelse return);
            return;
        }
    }

    var stage = stage_mod.Stage.init(srv.gpa);
    defer stage.deinit();
    if (stage_mod.candidate(srv, sw, &stage, a, model)) |why| return why.send(conn, a);
    const t_stage_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();

    // the stand-in must exist before any teardown, or the server would hold a closed engine
    if (srv.idle_manager == null and sw.stand_in == null) {
        sw.stand_in = makeStandIn(srv, sw);
        if (sw.stand_in == null) return fail(conn, a, 500, "out of memory: the switch did not start", "out_of_memory");
    }
    if (!sw.readings.started) sw.history_len = 0;
    const t0_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    setState(sw, .draining);
    const preempted: u32 = if (req.preempt) cancel_ids.registry.cancelAll(srv.io) else 0;
    if (preempted > 0) log.line("switch: preempted {d} in-flight request(s) for urgent model switch", .{preempted});
    const drain = drainInFlight(srv, sw);
    const t_drain_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    if (!drain.clear) {
        // nothing was halted or torn down: A genuinely keeps serving, so publish ready with no problem and cool down
        const cooldown_ns = @as(i64, @intCast(sw.drain_s)) * std.time.ns_per_s;
        sw.cooldown_until_ns.store(@intCast(std.Io.Clock.awake.now(srv.io).toNanoseconds() + cooldown_ns), .release);
        sw.mutex.lockUncancelable(srv.io);
        sw.readings = .{};
        sw.plan = null;
        setProblem(sw, "");
        setState(sw, .ready);
        sw.mutex.unlock(srv.io);
        log.line("switch: refused (switch_drain_timeout): cooling down for {d} s", .{sw.drain_s});
        return fail(conn, a, 503, "the drain deadline passed with a reply still in progress: the engine keeps serving, and no switch starts again until the cooldown ends", "switch_drain_timeout");
    }
    if (srv.draining.load(.seq_cst)) return refuse(conn, a, sw, srv, .switch_failed, "the server stopped during the switch: the candidate was not loaded", "server_restarting");
    const parked_idx = tryParkForCoLoad(srv, sw, &stage);
    var t_unload_ns = t_drain_ns;
    if (parked_idx == null) {
        if (residualBytesTotal(sw) > sw.residual_budget_bytes) {
            resetAttempt(srv, sw);
            return fail(conn, a, 503, "cumulative unreleased residual memory exceeded safety budget: single-slot switches paused", "residual_budget_exceeded");
        }
        if (sw.pool_count > 0) _ = evictParkedGdsf(sw, std.math.maxInt(u64));
        noteKvParkEviction(srv, sw, prev_dir);
        beginReadings(sw, srv);
        setState(sw, .unloading);
        if (!closeOutgoing(srv, sw)) {
            // nothing was closed: A keeps serving, and the next call starts from a clean, reading-free state
            resetAttempt(srv, sw);
            log.line("switch: refused (model_not_closed): the outgoing engine could not be closed", .{});
            return fail(conn, a, 503, "the outgoing engine could not be closed: the current model keeps serving", "model_not_closed");
        }
        if (!proveRelease(srv, sw)) {
            // R3 N2 (Never Strand): reopen the previous model immediately so the node is never left with zero model.
            const rolled_back = rollbackToPrevious(srv, sw, a, prev_dir, "model_memory_not_released");
            if (rolled_back) {
                return fail(conn, a, 503, "the outgoing model's memory did not return to baseline; rolled back to previous model so serving continues", "model_memory_not_released");
            }
            return refuse(conn, a, sw, srv, .switch_failed, "the outgoing model's memory did not return to the pre-load baseline and rollback failed", "model_memory_not_released");
        }
        t_unload_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    }
    setState(sw, .loading);
    prefetch.cancelPending(); // stop background read-ahead so it never fights NVMe loader queues (B13)
    @import("sys").switch_timers.reset();
    var opened_why: []const u8 = "";
    const opened = openCandidate(srv, sw, &stage, a, &opened_why) catch |e| {
        if (parked_idx) |pidx| {
            activateParked(srv, sw, pidx);
            log.line("switch: candidate open failed; restored parked model in 0 ms ({s})", .{escapeLog(a, opened_why)});
        } else {
            failState(srv, sw, .switch_failed, if (opened_why.len > 0) opened_why else "the candidate could not be opened");
            log.line("switch: SWITCH_FAILED ({s})", .{escapeLog(a, sw.problem)});
        }
        return fail(conn, a, 503, if (opened_why.len > 0) opened_why else sw.problem, if (e == error.VerifyFailed) "model_switch_verify_failed" else "model_switch_load_failed");
    };
    _ = opened;
    const t_load_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    const phases = @import("sys").switch_timers.snapshot();
    sw.readings.timing = .{
        .stage_ms = prefetch.nsToMs(t_stage_ns - t_req0_ns),
        .drain_ms = prefetch.nsToMs(t_drain_ns - t0_ns),
        .unload_ms = prefetch.nsToMs(t_unload_ns - t_drain_ns),
        .load_ms = prefetch.nsToMs(t_load_ns - t_unload_ns),
        .plan_ms = phases.plan_ms,
        .kernel_ms = phases.kernel_ms,
        .map_ms = phases.map_ms,
        .init_ms = phases.init_ms,
        .warm_ms = phases.warm_ms,
        .residency_ms = phases.residency_ms,
        .disk_read_bytes = phases.disk_read_bytes,
        .total_ms = prefetch.nsToMs(t_load_ns - t_req0_ns),
        .preempted = preempted,
    };
    // Release busy flag before flushing HTTP 200 so an immediate back-to-back client switch never races on defer!
    const t_commit0_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    const reply = commit(srv, sw, &stage, a);
    noteKvParkRestore(sw, stage.dir);
    _ = sw.switch_epoch.fetchAdd(1, .acq_rel);
    const t_commit1_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    log.line("switch: serving {s} from {s} (stage={d}ms drain={d}ms unload={d}ms load={d}ms [plan={d} kernel={d} map={d} init={d} warm={d} res={d}] commit={d}ms total={d}ms)", .{
        escapeLog(a, sw.gen.?.name),                  escapeLog(a, sw.gen.?.dir),
        prefetch.nsToMs(t_stage_ns - t_req0_ns),      prefetch.nsToMs(t_drain_ns - t0_ns),
        prefetch.nsToMs(t_unload_ns - t_drain_ns),    prefetch.nsToMs(t_load_ns - t_unload_ns),
        phases.plan_ms,                               phases.kernel_ms,
        phases.map_ms,                                phases.init_ms,
        phases.warm_ms,                               phases.residency_ms,
        prefetch.nsToMs(t_commit1_ns - t_commit0_ns), prefetch.nsToMs(t_commit1_ns - t_req0_ns),
    });
    sw.busy.store(false, .release);
    routes.sendValue(conn, a, 200, reply orelse return);
}

pub const InternalResult = struct {
    ok: bool = false,
    timing: prefetch.Timing = .{},
    err_code: []const u8 = "",
    err_msg: []const u8 = "",
};

/// In-process SiOQ-Switch transition called directly by the native Zig multi-model scheduler (zero HTTP hop).
pub fn switchInternal(srv: *Server, target_model: []const u8, preempt: bool) InternalResult {
    const sw = srv.switch_state orelse return .{ .err_code = "switch_disabled", .err_msg = "model switching is disabled" };
    if (srv.draining.load(.seq_cst)) return .{ .err_code = "server_restarting", .err_msg = "server is stopping" };
    if (sw.busy.swap(true, .acq_rel)) return .{ .err_code = "concurrent_switch", .err_msg = "a model switch is already in progress" };
    defer sw.busy.store(false, .release);

    var req_arena: std.heap.ArenaAllocator = .init(srv.gpa);
    defer req_arena.deinit();
    const a = req_arena.allocator();

    const prev_dir: []const u8 = if (sw.gen) |g| (a.dupe(u8, g.dir) catch "") else "";
    const t_req0_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    _ = sw.switch_epoch.fetchAdd(1, .acq_rel);

    // S2.1 FAST PATH: Target already co-resident in `sw.pool` -> 0 ms pointer swap (zero unload, zero reload, KV intact)!
    if (srv.idle_manager == null) {
        if (findParkedSlot(sw, target_model)) |pidx| {
            const t0_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
            setState(sw, .draining);
            const preempted: u32 = if (preempt) cancel_ids.registry.cancelAll(srv.io) else 0;
            const drain = drainInFlight(srv, sw);
            const t_drain_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
            if (!drain.clear) {
                resetAttempt(srv, sw);
                return .{ .err_code = "switch_drain_timeout", .err_msg = "drain deadline expired" };
            }
            activateParked(srv, sw, pidx);
            _ = sw.switch_epoch.fetchAdd(1, .acq_rel);
            const t_done_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
            const timing: prefetch.Timing = .{
                .drain_ms = prefetch.nsToMs(t_drain_ns - t0_ns),
                .unload_ms = 0,
                .load_ms = 0,
                .total_ms = prefetch.nsToMs(t_done_ns - t_req0_ns),
                .preempted = preempted,
            };
            log.line("sioq_switch: 0ms CO-RESIDENT HIT -> {s} (drain={d}ms total={d}ms pool_slots={d})", .{
                escapeLog(a, sw.gen.?.name), timing.drain_ms, timing.total_ms, sw.pool_count + 1,
            });
            return .{ .ok = true, .timing = timing };
        }
    }

    var stage = stage_mod.Stage.init(srv.gpa);
    defer stage.deinit();
    if (stage_mod.candidate(srv, sw, &stage, a, target_model)) |why| {
        setProblem(sw, why.message);
        return .{ .err_code = why.name, .err_msg = sw.problem };
    }
    const t_stage_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    if (srv.idle_manager == null and sw.stand_in == null) {
        sw.stand_in = makeStandIn(srv, sw);
        if (sw.stand_in == null) return .{ .err_code = "out_of_memory", .err_msg = "failed to allocate stand-in" };
    }
    if (!sw.readings.started) sw.history_len = 0;
    const t0_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    setState(sw, .draining);
    const preempted: u32 = if (preempt) cancel_ids.registry.cancelAll(srv.io) else 0;
    if (preempted > 0) log.line("sioq_switch: preempted {d} in-flight request(s) for urgent SiOQ switch", .{preempted});
    const drain = drainInFlight(srv, sw);
    const t_drain_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    if (!drain.clear) {
        resetAttempt(srv, sw);
        return .{ .err_code = "switch_drain_timeout", .err_msg = "drain deadline expired" };
    }
    if (srv.draining.load(.seq_cst)) return .{ .err_code = "server_restarting", .err_msg = "server stopped during switch" };

    // S2.1 Co-Residency Decision: park outgoing model in `sw.pool` and co-load target beside it if VRAM/RAM fits
    const parked_idx = tryParkForCoLoad(srv, sw, &stage);
    var t_unload_ns = t_drain_ns;
    if (parked_idx == null) {
        if (residualBytesTotal(sw) > sw.residual_budget_bytes) {
            resetAttempt(srv, sw);
            return .{ .err_code = "residual_budget_exceeded", .err_msg = "cumulative unreleased residual memory exceeded safety budget" };
        }
        // Evict any remaining parked slots so full memory returns to pre-load baseline for single-slot release proof
        if (sw.pool_count > 0) _ = evictParkedGdsf(sw, std.math.maxInt(u64));
        noteKvParkEviction(srv, sw, prev_dir);
        beginReadings(sw, srv);
        setState(sw, .unloading);
        if (!closeOutgoing(srv, sw)) {
            resetAttempt(srv, sw);
            return .{ .err_code = "model_not_closed", .err_msg = "outgoing engine could not be closed" };
        }
        if (!proveRelease(srv, sw)) {
            if (rollbackToPrevious(srv, sw, a, prev_dir, "model_memory_not_released")) {
                return .{ .err_code = "model_memory_not_released", .err_msg = "outgoing memory not released; rolled back to previous model" };
            }
            failState(srv, sw, .switch_failed, "outgoing memory did not return to baseline and rollback failed");
            return .{ .err_code = "model_memory_not_released", .err_msg = "outgoing memory not released" };
        }
        t_unload_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    }
    setState(sw, .loading);
    prefetch.cancelPending(); // stop background read-ahead so it never fights NVMe loader queues (B13)
    @import("sys").switch_timers.reset();
    var opened_why: []const u8 = "";
    _ = openCandidate(srv, sw, &stage, a, &opened_why) catch |e| {
        const fail_msg = if (opened_why.len > 0) opened_why else "candidate open failed";
        if (parked_idx) |pidx| {
            activateParked(srv, sw, pidx);
            log.line("sioq_switch: candidate load failed ({s}); restored parked model in 0 ms", .{escapeLog(a, fail_msg)});
        } else {
            failState(srv, sw, .switch_failed, fail_msg);
            // Invariant I8: attempt automatic rollback to previous Model A so the node is never silently stranded with zero model!
            if (prev_dir.len > 0 and !std.mem.eql(u8, prev_dir, stage.dir)) {
                var rb_stage = stage_mod.Stage.init(srv.gpa);
                defer rb_stage.deinit();
                if (stage_mod.candidate(srv, sw, &rb_stage, a, prev_dir) == null) {
                    var rb_why: []const u8 = "";
                    if (openCandidate(srv, sw, &rb_stage, a, &rb_why)) |_| {
                        _ = commit(srv, sw, &rb_stage, a);
                        log.line("sioq_switch: candidate load failed ({s}); rolled back cleanly to previous model {s}", .{ escapeLog(a, fail_msg), escapeLog(a, prev_dir) });
                    } else |_| {}
                }
            }
        }
        return .{ .err_code = if (e == error.VerifyFailed) "model_switch_verify_failed" else "model_switch_load_failed", .err_msg = sw.problem };
    };
    const t_load_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    const phases = @import("sys").switch_timers.snapshot();
    var timing: prefetch.Timing = .{
        .stage_ms = prefetch.nsToMs(t_stage_ns - t_req0_ns),
        .drain_ms = prefetch.nsToMs(t_drain_ns - t0_ns),
        .unload_ms = prefetch.nsToMs(t_unload_ns - t_drain_ns),
        .load_ms = prefetch.nsToMs(t_load_ns - t_unload_ns),
        .plan_ms = phases.plan_ms,
        .kernel_ms = phases.kernel_ms,
        .map_ms = phases.map_ms,
        .init_ms = phases.init_ms,
        .warm_ms = phases.warm_ms,
        .residency_ms = phases.residency_ms,
        .disk_read_bytes = phases.disk_read_bytes,
        .total_ms = prefetch.nsToMs(t_load_ns - t_req0_ns),
        .preempted = preempted,
    };
    sw.readings.timing = timing;
    const t_commit0_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    _ = commit(srv, sw, &stage, a);
    noteKvParkRestore(sw, stage.dir);
    _ = sw.switch_epoch.fetchAdd(1, .acq_rel);
    const t_commit1_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    timing.commit_ms = prefetch.nsToMs(t_commit1_ns - t_commit0_ns);
    timing.total_ms = prefetch.nsToMs(t_commit1_ns - t_req0_ns);
    log.line("sioq_switch: serving {s} from {s} (stage={d}ms drain={d}ms unload={d}ms load={d}ms [plan={d} kernel={d} map={d} init={d} warm={d} res={d}] commit={d}ms total={d}ms preempted={d})", .{
        escapeLog(a, sw.gen.?.name), escapeLog(a, sw.gen.?.dir), timing.stage_ms,  timing.drain_ms, timing.unload_ms, timing.load_ms,
        timing.plan_ms,              timing.kernel_ms,           timing.map_ms,    timing.init_ms,  timing.warm_ms,   timing.residency_ms,
        timing.commit_ms,            timing.total_ms,            timing.preempted,
    });
    return .{ .ok = true, .timing = timing };
}

/// Ends a refused or failed attempt: the problem and state publish together, then the 503.
fn refuse(conn: *Conn, a: Allocator, sw: *Switch, srv: *Server, s: State, text: []const u8, name: []const u8) void {
    failState(srv, sw, s, text);
    log.line("switch: refused ({s}): {s}", .{ name, escapeLog(a, sw.problem) });
    return fail(conn, a, 503, sw.problem, name);
}

/// A refusal that leaves A serving keeps nothing of the attempt: the next call captures fresh readings.
fn resetAttempt(srv: *Server, sw: *Switch) void {
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.readings = .{};
    sw.plan = null;
    setProblem(sw, "");
    setState(sw, .ready);
}

/// The drain's outcome: clear is false when a reply outlived the deadline, and the engine was left untouched.
const Drain = struct { clear: bool };

fn drainInFlight(srv: *Server, sw: *Switch) Drain {
    const io = srv.io;
    const deadline = @as(i96, @intCast(sw.drain_s)) * std.time.ns_per_s + std.Io.Clock.awake.now(io).toNanoseconds();
    while (inFlight(srv) > 0 and std.Io.Clock.awake.now(io).toNanoseconds() < deadline)
        std.Io.sleep(io, .fromMilliseconds(2), .awake) catch {};
    const idle = inFlight(srv) == 0;
    if (!idle) log.line("switch: drain deadline with {d} reply(s) in progress: the engine keeps serving and no switch starts", .{inFlight(srv)});
    return .{ .clear = idle };
}

fn inFlight(srv: *Server) u32 {
    return srv.generating.load(.seq_cst);
}

/// Captures the sequence's durable readings before its first close; a retry keeps them.
fn beginReadings(sw: *Switch, srv: *Server) void {
    if (sw.readings.started) return;
    // a close the timer already started finishes first: nothing below is read until `close_held` returned
    const gone = residentGone(srv);
    const baseline = deviceBytes(srv);
    const pre_owned = if (sw.owned) |read| read() else api.Owned{};
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    if (sw.readings.started) return;
    sw.readings.started = true;
    sw.readings.baseline_bytes = baseline;
    sw.readings.pre_owned = pre_owned;
    sw.readings.released_bytes = 0;
    sw.readings.engine_closed = gone;
    sw.readings.release_ok = false; // proven against the backend ledger after this close
    sw.problem = "";
}

/// Closes the outgoing engine; false: A still serves. The teardown runs with the switch's lock released.
fn closeOutgoing(srv: *Server, sw: *Switch) bool {
    sw.mutex.lockUncancelable(srv.io);
    const done = sw.readings.engine_closed;
    sw.mutex.unlock(srv.io);
    if (done) return true;
    srv.stopKeepalive();
    var closed = false;
    if (srv.idle_manager) |m| {
        const allowance = if (sw.plan) |p| p.persistent else api.Owned{};
        closed = switch (idle_unload.closeForSwitch(m, allowance)) {
            .closed, .nothing_resident => true,
            .stay_resident => false,
        };
    } else {
        srv.load.detach(false);
        srv.load.markParked();
        if (sw.stand_in) |stub| srv.engine = stub.engine();
        if (sw.active_is_startup_re) {
            if (!sw.startup_re_closed) {
                sw.re.close_held(sw.re.ctx);
                sw.startup_re_closed = true;
            }
        } else {
            if (sw.active_opened) |op| op.close(op.ctx);
            if (sw.active_scratch) |sc| @import("idle_unload_closer.zig").destroyScratch(sc);
            sw.active_opened = null;
            sw.active_scratch = null;
        }
        closed = true;
    }
    sw.mutex.lockUncancelable(srv.io);
    sw.readings.engine_closed = closed;
    sw.mutex.unlock(srv.io);
    return closed;
}

/// R3 N2 (Never Strand): reopen `prev_dir` after a failed release proof so the node never sits empty.
fn rollbackToPrevious(srv: *Server, sw: *Switch, a: Allocator, prev_dir: []const u8, why_tag: []const u8) bool {
    if (prev_dir.len == 0) return false;
    // Account any real residual inside safety budget so `stage_mod.candidate` doesn't self-block rollback!
    if (residualBytesTotal(sw) <= sw.residual_budget_bytes) {
        if (sw.owned) |read| sw.owned_baseline = read();
    }
    var rb_stage = stage_mod.Stage.init(srv.gpa);
    defer rb_stage.deinit();
    if (stage_mod.candidate(srv, sw, &rb_stage, a, prev_dir) != null) return false;
    var rb_why: []const u8 = "";
    _ = openCandidate(srv, sw, &rb_stage, a, &rb_why) catch return false;
    _ = commit(srv, sw, &rb_stage, a);
    _ = sw.switch_epoch.fetchAdd(1, .acq_rel);
    log.line("switch: N2 never-strand rollback succeeded after {s}; restored {s}", .{ why_tag, escapeLog(a, prev_dir) });
    return true;
}

/// R3 N1 + N2: checks owner-tagged generation bytes (excluding named process pools), records residual on failure.
fn proveRelease(srv: *Server, sw: *Switch) bool {
    const baseline = sw.owned_baseline orelse return false; // no pre-load ledger: the release cannot be proven
    const read = sw.owned orelse return false; // this backend keeps no ledger: no release evidence
    const persistent = if (sw.plan) |p| p.persistent else api.Owned{};
    const now = read();
    const injected = sw.inject_release_fail_once.swap(false, .acq_rel);
    const proven = !injected and admission.releaseProven(baseline, now, persistent);
    if (!proven) {
        const leak = api.Owned.residual(baseline, now, persistent);
        const add_dev = if (injected and leak.device == 0) @as(u64, 1 << 20) else leak.device;
        const cum_dev = sw.residual_bytes_device.fetchAdd(add_dev, .acq_rel) + add_dev;
        const cum_host = sw.residual_bytes_host.fetchAdd(leak.host, .acq_rel) + leak.host;
        log.line("switch: release NOT proven (injected={any}): device gen={d} base={d} pools={d} persist={d} leak={d} cum={d}; host gen={d} base={d} pools={d} persist={d} leak={d} cum={d}", .{
            injected,
            now.genDevice(),
            baseline.genDevice(),
            now.pools_device,
            persistent.device,
            add_dev,
            cum_dev,
            now.genHost(),
            baseline.genHost(),
            now.pools_host,
            persistent.host,
            leak.host,
            cum_host,
        });
    }
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.readings.release_ok = proven;
    if (proven) sw.readings.released_bytes = sw.readings.pre_owned.genDevice() -| now.genDevice();
    return proven;
}

pub fn residualBytesTotal(sw: *const Switch) u64 {
    return sw.residual_bytes_device.load(.acquire) +| sw.residual_bytes_host.load(.acquire);
}

pub fn evictAllParked(sw: *Switch) void {
    if (sw.pool_count > 0) _ = evictParkedGdsf(sw, std.math.maxInt(u64));
}

/// Opens and verifies the candidate; its error carries only borrow-free words because the scratch dies here.
fn openCandidate(srv: *Server, sw: *Switch, stage: *stage_mod.Stage, a: Allocator, why: *[]const u8) !?api.Opened {
    const g = stage.gen.?;
    var vc: VerifyCtx = .{ .sw = sw, .gpa = srv.gpa, .io = srv.io, .text = stage.text, .dir = g.dir, .model_type = g.model_type };
    if (srv.idle_manager) |m| {
        var outcome: idle_unload.ReloadOutcome = .opened;
        idle_unload.reloadAt(m, srv, a, g.dir, g.model_type, why, .{ .ctx = @ptrCast(&vc), .check = verify }, &outcome) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EngineOpenFailed => return error.LoadFailed,
            error.ReloadFailed => {
                if (sw.state.load(.acquire) == .verifying) {
                    why.* = "the candidate opened but did not pass VERIFYING (its text identity or name no longer matches): nothing was published";
                    return error.VerifyFailed;
                }
                return error.LoadFailed;
            },
        };
        if (outcome != .opened) return error.AlreadyResident; // a concurrent reload won: this switch does not relabel it
        return null;
    }
    const re = sw.re;
    const scratch = srv.gpa.create(std.heap.ArenaAllocator) catch return error.OutOfMemory;
    scratch.* = .init(srv.gpa);
    var keep = false;
    defer if (!keep) @import("idle_unload_closer.zig").destroyScratch(scratch);
    var opened_why: []const u8 = "";
    const opened = (re.open(re.ctx, scratch.allocator(), srv.gpa, srv.io, g.dir, g.model_type, sw.args, &opened_why) catch {
        why.* = try a.dupe(u8, opened_why); // copied while the source allocator is still alive
        return error.LoadFailed;
    }) orelse {
        why.* = try a.dupe(u8, if (opened_why.len > 0) opened_why else "the candidate could not be opened");
        return error.LoadFailed;
    };
    if (srv.recall) |record| if (!opened.engine.attachRecall(record)) {
        opened.close(opened.ctx);
        why.* = "the candidate does not draft from the recall record";
        return error.VerifyFailed;
    };
    if (!verify(@ptrCast(&vc), opened)) {
        opened.close(opened.ctx);
        why.* = if (vc.mismatch) "the candidate's tokenizer, EOS or chat template changed between the admission check and the open: nothing was published" else "the candidate engine does not name itself";
        return error.VerifyFailed;
    }
    var info = opened.engine.info();
    if (!stage_mod.crossFamilyEnabled()) {
        info.thinking_switch = srv.info.thinking_switch; // same-family v1 keeps startup template facts
        info.thinking_applicable = srv.info.thinking_applicable;
    }
    var keepalive: ?*api.keepalive.Keepalive = null;
    if (srv.config.keep_warm_s > 0) if (opened.engine.keepaliveTarget()) |target| {
        keepalive = api.keepalive.Keepalive.start(srv.gpa, srv.io, target, @as(i64, srv.config.keep_warm_s) * std.time.ns_per_s) catch null;
    };
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    const old = sw.stand_in;
    srv.engine = opened.engine;
    srv.info = info;
    srv.keepalive = keepalive;
    if (srv.witness) |w| w.bump(info);
    srv.load.attach(opened.engine);
    if (sw.pool_count > 0) {
        // Co-resident mode: Switch owns `opened` & `scratch` directly so `re` never clobbers a parked startup slot!
        sw.active_opened = opened;
        sw.active_scratch = scratch;
        sw.active_is_startup_re = false;
    } else {
        re.replace(re.ctx, opened, scratch);
        sw.active_opened = null;
        sw.active_scratch = null;
        sw.active_is_startup_re = true;
        sw.startup_re_closed = false;
    }
    sw.active_weight_bytes = if (stage.plan) |pl| pl.weights else 0;
    sw.active_hit_freq = 1.0;
    keep = true;
    sw.stand_in = null;
    sw.readings.engine_closed = false;
    if (old) |stub| idle_unload.destroyStandIn(srv.gpa, stub);
    return opened;
}

/// The candidate as `candidate` read it, for VERIFYING to re-resolve from the folder the engine opened.
const VerifyCtx = struct {
    sw: *Switch,
    gpa: Allocator,
    io: std.Io,
    text: switch_text.Identity,
    dir: []const u8,
    model_type: []const u8,
    /// Set by `verify` when the folder's text identity no longer matches what admission checked.
    mismatch: bool = false,
};

/// VERIFYING: the opened engine must name itself, and the folder must still serve the text admission checked.
fn verify(ctx: *anyopaque, opened: api.Opened) bool {
    const v: *VerifyCtx = @ptrCast(@alignCast(ctx));
    setState(v.sw, .verifying);
    if (opened.engine.info().name.len == 0) return false;
    var arena: std.heap.ArenaAllocator = .init(v.gpa);
    defer arena.deinit();
    const after = switch_text.resolve(arena.allocator(), v.gpa, v.io, v.dir, v.model_type, v.sw.template_fixed) catch return false;
    if (after == null) return false;
    const same = switch_text.same(arena.allocator(), v.text, after.?, v.sw.template_fixed) catch return false;
    if (!same) v.mismatch = true;
    return same;
}

/// READY: the generation publishes with its config, and the reply carries this sequence's readings before they clear.
fn commit(srv: *Server, sw: *Switch, stage: *stage_mod.Stage, a: Allocator) ?json.Value {
    const g = stage.gen.?;
    stage.gen = null; // owned by the switch from here
    // the new model's documented persistent pools are what its own later parks may keep charged
    const allowance = if (sw.plan) |p| p.persistent else api.Owned{};
    if (srv.idle_manager) |m| idle_unload.notePersistent(m, allowance);
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    // Reload & rebind HfText ONLY when tokenizer/template identity changed; when unchanged, transfer
    // ownership of the previous generation's `hf_text` to `g` so retiring `old_gens` NEVER frees `srv.text`!
    const text_changed = !(switch_text.same(a, sw.live, g.text, sw.template_fixed) catch false);
    if (stage_mod.crossFamilyEnabled() and text_changed) {
        var tp: []const u8 = "";
        if (@import("hf_text.zig").HfText.load(srv.gpa, srv.io, g.dir, sw.args.chat_template, a, &tp)) |ht| {
            g.hf_text = ht;
            srv.rebindText(ht.text()) catch {};
        } else |_| {}
    } else if (sw.gen) |prev_g| {
        if (prev_g.hf_text) |ht| {
            g.hf_text = ht;
            prev_g.hf_text = null;
        }
    }
    // Always rebind sw.live to the surviving Generation g before retiring old_gens (prevents dangling slice in sw.live!)
    sw.live = g.text;
    // Retire previous generations safely (drainInFlight guaranteed generating == 0, so zero in-flight readers remain; fixes B7 HfText leak!)
    const old_gens = sw.gens;
    g.next = null;
    sw.gens = g;
    sw.gen = g;
    srv.config.served_name = g.name;
    srv.config.model_ids = g.idsOf();
    srv.config.model_dir = g.dir;
    setProblem(sw, "");
    setState(sw, .ready);
    const reply = object(a, sw) catch null;
    sw.readings = .{};
    sw.plan = null;
    // Free retired generations outside sw.gen pointer visibility (fixes B7 unbounded multi-GB HfText leak)
    var cur_old = old_gens;
    while (cur_old) |og| {
        const next_old = og.next;
        if (og != g) og.destroy();
        cur_old = next_old;
    }
    if (srv.switch_sched) |sc| sc.syncCurrentDir(g.dir);
    return reply;
}

/// The device bytes `/memory` reports for the resident model (active + cache); 0 when it keeps none.
fn deviceBytes(srv: *Server) u64 {
    const mem = readMemory(srv) orelse return 0;
    return mem.active +| mem.cache;
}

/// The resident engine's counters, under the manager's lock when one runs, else read directly.
fn readMemory(srv: *Server) ?api.Memory {
    if (srv.idle_manager) |m| return m.readMemory(srv, false);
    return srv.engine.memory(false);
}

/// Whether no resident engine is left to close, waiting out a close the timer started: its bytes return at its end.
fn residentGone(srv: *Server) bool {
    if (srv.idle_manager) |m| return idle_unload.parkedSettled(m);
    return false;
}

fn makeStandIn(srv: *Server, sw: *Switch) ?*idle_unload.Stub {
    if (sw.stand_in_make) |f| return f(srv);
    return idle_unload.standIn(srv.gpa, srv.info);
}

test {
    _ = @import("model_switch_admission.zig");
    _ = @import("model_switch_text.zig");
    _ = @import("model_switch_generation.zig");
    _ = @import("model_switch_fixture.zig");
    _ = @import("model_switch_install_test.zig");
    _ = @import("model_switch_test.zig");
    _ = @import("model_switch_allowlist_test.zig");
    _ = @import("model_switch_security_test.zig");
    _ = @import("model_switch_states_http_test.zig");
    _ = @import("model_switch_review_http_test.zig");
}
