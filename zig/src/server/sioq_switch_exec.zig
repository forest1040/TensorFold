//! In-process model transition driver for SiOQ-Switch, reusing `model_switch*` state and invariants.
const std = @import("std");
const api = @import("engine_api");
const log = @import("log.zig");
const idle_unload = @import("idle_unload.zig");
const admission = @import("model_switch_admission.zig");
const switch_text = @import("model_switch_text.zig");
const stage_mod = @import("model_switch_stage.zig");
const model_switch = @import("model_switch.zig");
const prefetch = @import("model_switch_prefetch.zig");
const types = @import("sioq_switch_types.zig");
const Server = @import("server.zig").Server;
const Allocator = std.mem.Allocator;

fn setState(sw: *model_switch.Switch, s: model_switch.State) void {
    sw.state.store(s, .seq_cst);
    if (sw.history_len < sw.history.len) {
        sw.history[sw.history_len] = s;
        sw.history_len += 1;
    }
}

fn failState(srv: *Server, sw: *model_switch.Switch, s: model_switch.State, text: []const u8) void {
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    model_switch.setProblem(sw, text);
    setState(sw, s);
}

fn resetAttempt(srv: *Server, sw: *model_switch.Switch) void {
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.readings = .{};
    sw.plan = null;
    model_switch.setProblem(sw, "");
    setState(sw, .ready);
}

fn makeStandIn(srv: *Server, sw: *model_switch.Switch) ?*idle_unload.Stub {
    if (sw.stand_in_make) |f| return f(srv);
    return idle_unload.standIn(srv.gpa, srv.info);
}

fn drainInFlight(srv: *Server, sw: *model_switch.Switch) bool {
    const deadline = @as(i96, @intCast(sw.drain_s)) * std.time.ns_per_s + std.Io.Clock.awake.now(srv.io).toNanoseconds();
    while (srv.generating.load(.seq_cst) > 0 and std.Io.Clock.awake.now(srv.io).toNanoseconds() < deadline) {
        std.Io.sleep(srv.io, .fromMilliseconds(2), .awake) catch {};
    }
    return srv.generating.load(.seq_cst) == 0;
}

fn readMemory(srv: *Server) ?api.Memory {
    if (srv.idle_manager) |m| return m.readMemory(srv, false);
    return srv.engine.memory(false);
}

fn beginReadings(sw: *model_switch.Switch, srv: *Server) void {
    if (sw.readings.started) return;
    const gone = if (srv.idle_manager) |m| idle_unload.parkedSettled(m) else false;
    const mem = readMemory(srv);
    const baseline = if (mem) |x| x.active +| x.cache else 0;
    const pre_owned = if (sw.owned) |read| read() else api.Owned{};
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    if (sw.readings.started) return;
    sw.readings.started = true;
    sw.readings.baseline_bytes = baseline;
    sw.readings.pre_owned = pre_owned;
    sw.readings.released_bytes = 0;
    sw.readings.engine_closed = gone;
    sw.readings.release_ok = false;
    sw.problem = "";
}

fn closeOutgoing(srv: *Server, sw: *model_switch.Switch) bool {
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
        sw.re.close_held(sw.re.ctx);
        closed = true;
    }
    sw.mutex.lockUncancelable(srv.io);
    sw.readings.engine_closed = closed;
    sw.mutex.unlock(srv.io);
    return closed;
}

fn proveRelease(srv: *Server, sw: *model_switch.Switch) bool {
    const baseline = sw.owned_baseline orelse return false;
    const read = sw.owned orelse return false;
    const persistent = if (sw.plan) |p| p.persistent else api.Owned{};
    const now = read();
    const proven = admission.releaseProven(baseline, now, persistent);
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.readings.release_ok = proven;
    if (proven) sw.readings.released_bytes = sw.readings.pre_owned.device -| now.device;
    return proven;
}

const VerifyCtx = struct {
    sw: *model_switch.Switch,
    gpa: Allocator,
    io: std.Io,
    text: switch_text.Identity,
    dir: []const u8,
    model_type: []const u8,
    mismatch: bool = false,
};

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

fn openCandidate(srv: *Server, sw: *model_switch.Switch, stage: *stage_mod.Stage, a: Allocator, why: *[]const u8) !void {
    const g = stage.gen.?;
    var vc: VerifyCtx = .{ .sw = sw, .gpa = srv.gpa, .io = srv.io, .text = stage.text, .dir = g.dir, .model_type = g.model_type };
    if (srv.idle_manager) |m| {
        var outcome: idle_unload.ReloadOutcome = .opened;
        idle_unload.reloadAt(m, srv, a, g.dir, g.model_type, why, .{ .ctx = @ptrCast(&vc), .check = verify }, &outcome) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EngineOpenFailed => return error.LoadFailed,
            error.ReloadFailed => return if (sw.state.load(.acquire) == .verifying) error.VerifyFailed else error.LoadFailed,
        };
        if (outcome != .opened) return error.AlreadyResident;
        return;
    }
    const re = sw.re;
    const scratch = srv.gpa.create(std.heap.ArenaAllocator) catch return error.OutOfMemory;
    scratch.* = .init(srv.gpa);
    var keep = false;
    defer if (!keep) @import("idle_unload_closer.zig").destroyScratch(scratch);
    var opened_why: []const u8 = "";
    const opened = (re.open(re.ctx, scratch.allocator(), srv.gpa, srv.io, g.dir, g.model_type, sw.args, &opened_why) catch {
        why.* = try a.dupe(u8, opened_why);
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
        why.* = if (vc.mismatch) "the candidate text identity changed between admission and open" else "the candidate engine does not name itself";
        return error.VerifyFailed;
    }
    var info = opened.engine.info();
    info.thinking_switch = srv.info.thinking_switch;
    info.thinking_applicable = srv.info.thinking_applicable;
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
    re.replace(re.ctx, opened, scratch);
    keep = true;
    sw.stand_in = null;
    sw.readings.engine_closed = false;
    if (old) |stub| idle_unload.destroyStandIn(srv.gpa, stub);
}

fn commit(srv: *Server, sw: *model_switch.Switch, stage: *stage_mod.Stage) void {
    const g = stage.gen.?;
    stage.gen = null;
    const allowance = if (sw.plan) |p| p.persistent else api.Owned{};
    if (srv.idle_manager) |m| idle_unload.notePersistent(m, allowance);
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    g.next = sw.gens;
    sw.gens = g;
    sw.gen = g;
    srv.config.served_name = g.name;
    srv.config.model_ids = g.idsOf();
    srv.config.model_dir = g.dir;
    model_switch.setProblem(sw, "");
    setState(sw, .ready);
    sw.readings = .{};
    sw.plan = null;
}

/// Executes an in-process `.sioq` model switch using the existing fail-closed `model_switch` contract.
pub fn switchModel(srv: *Server, target_model: []const u8) types.SwitchOutcome {
    const sw = srv.switch_state orelse return .{ .err_code = "switch_disabled", .err_msg = "model switching is disabled" };
    if (srv.draining.load(.seq_cst)) return .{ .err_code = "server_restarting", .err_msg = "server is stopping" };
    if (sw.busy.swap(true, .acq_rel)) return .{ .err_code = "concurrent_switch", .err_msg = "a model switch is already in progress" };
    defer sw.busy.store(false, .release);

    var req_arena: std.heap.ArenaAllocator = .init(srv.gpa);
    defer req_arena.deinit();
    const a = req_arena.allocator();

    const t_req0 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    var stage = stage_mod.Stage.init(srv.gpa);
    defer stage.deinit();
    if (!prefetch.isSioqDir(srv.io, target_model)) {
        return .{ .err_code = "non_sioq_model", .err_msg = "SiOQ-Switch only switches .sioq containers" };
    }
    if (stage_mod.candidate(srv, sw, &stage, a, target_model)) |why| {
        model_switch.setProblem(sw, why.message);
        return .{ .err_code = why.name, .err_msg = sw.problem };
    }
    const t_stage = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    if (srv.idle_manager == null and sw.stand_in == null) {
        sw.stand_in = makeStandIn(srv, sw);
        if (sw.stand_in == null) return .{ .err_code = "out_of_memory", .err_msg = "failed to allocate stand-in" };
    }
    if (!sw.readings.started) sw.history_len = 0;
    const t_drain0 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    setState(sw, .draining);
    if (!drainInFlight(srv, sw)) {
        resetAttempt(srv, sw);
        return .{ .err_code = "switch_drain_timeout", .err_msg = "drain deadline expired" };
    }
    const t_drain1 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    if (srv.draining.load(.seq_cst)) return .{ .err_code = "server_restarting", .err_msg = "server stopped during switch" };

    beginReadings(sw, srv);
    setState(sw, .unloading);
    if (!closeOutgoing(srv, sw)) {
        resetAttempt(srv, sw);
        return .{ .err_code = "model_not_closed", .err_msg = "outgoing engine could not be closed" };
    }
    if (!proveRelease(srv, sw)) {
        failState(srv, sw, .switch_failed, "outgoing memory did not return to baseline");
        return .{ .err_code = "model_memory_not_released", .err_msg = sw.problem };
    }
    const t_unload = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    setState(sw, .loading);
    prefetch.cancelPending();
    var opened_why: []const u8 = "";
    openCandidate(srv, sw, &stage, a, &opened_why) catch |e| {
        failState(srv, sw, .switch_failed, if (opened_why.len > 0) opened_why else "candidate open failed");
        return .{ .err_code = if (e == error.VerifyFailed) "model_switch_verify_failed" else "model_switch_load_failed", .err_msg = sw.problem };
    };
    const t_load = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    commit(srv, sw, &stage);
    const t_commit = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    const timing: types.Timing = .{
        .stage_ms = prefetch.nsToMs(t_stage - t_req0),
        .drain_ms = prefetch.nsToMs(t_drain1 - t_drain0),
        .unload_ms = prefetch.nsToMs(t_unload - t_drain1),
        .load_ms = prefetch.nsToMs(t_load - t_unload),
        .commit_ms = prefetch.nsToMs(t_commit - t_load),
        .total_ms = prefetch.nsToMs(t_commit - t_req0),
    };
    log.line("sioq_switch: serving {s} (total={d}ms stage={d}ms drain={d}ms unload={d}ms load={d}ms)", .{
        model_switch.escapeLog(a, sw.gen.?.name), timing.total_ms, timing.stage_ms, timing.drain_ms, timing.unload_ms, timing.load_ms,
    });
    return .{ .ok = true, .timing = timing };
}
