//! Opt-in SiOQ-Switch multi-model scheduler coordinating `.sioq` hot swaps and virtual adapter aliases.
const std = @import("std");
const log = @import("log.zig");
const model_switch = @import("model_switch.zig");
const prefetch = @import("model_switch_prefetch.zig");
const switch_env = @import("sioq_switch_env.zig");
const types = @import("sioq_switch_types.zig");
const policy_mod = @import("sioq_switch_policy.zig");
const exec_mod = @import("sioq_switch_exec.zig");
const kv_park_mod = @import("sioq_kv_park.zig");
const lora_bank_mod = @import("sioq_lora_bank.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const Scheduler = struct {
    gpa: Allocator,
    srv: *Server,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    coord_cond: std.Io.Condition = .init,
    wave_done_cond: std.Io.Condition = .init,
    shutdown_cond: std.Io.Condition = .init,
    stop: bool = false,
    waiting_threads: usize = 0,
    coord_thread: ?std.Thread = null,

    models: [types.max_models]types.ModelSlot = undefined,
    model_count: usize = 0,
    virtuals: [types.max_virtual]types.VirtualAlias = undefined,
    virtual_count: usize = 0,
    current_idx: usize = 0,
    lora_bank: lora_bank_mod.Bank = undefined,
    kv_park: ?kv_park_mod.HostKvPark = null,

    policy: types.Policy = .bw_umb,
    residency_slots: usize = 1,
    max_batch: usize = 4,
    coalesce_ms: u64 = 25,
    hysteresis: f64 = 0.15,
    aging_exp: f64 = 1.75,
    dwell_mult: f64 = 1.0,
    max_preempts: u32 = 1,
    fail_fast_503: bool = false,
    evict_ratio_guard: f64 = 0.0,
    enable_prefetch: bool = true,

    q_head: [types.max_models][types.num_classes]?*types.Waiter = @splat(@splat(null)),
    q_tail: [types.max_models][types.num_classes]?*types.Waiter = @splat(@splat(null)),
    q_len: [types.max_models][types.num_classes]usize = @splat(@splat(0)),
    next_fifo_seq: u64 = 1,

    gate: types.GateState = .open,
    drain_target: ?usize = null,
    drain_start_ns: i96 = 0,
    active_waiters: [64]?*types.Waiter = @splat(null),
    active_count: usize = 0,
    switching_to: ?usize = null,
    switch_start_ns: i96 = 0,
    prefetched_idx: ?usize = null,

    served_lane_s: f64 = 0.0,
    completed_in_visit: u64 = 0,
    round_visited: [types.max_models]bool = @splat(false),
    urgent_cut_used: bool = false,

    cost_ewma_s: [types.max_models][types.max_models]f64 = @splat(@splat(0.0)),
    last_switch_ns: i96 = 0,
    last_switch_cost_s: f64 = 0.0,
    switch_epoch: std.atomic.Value(u64) = .init(0),

    switches: u64 = 0,
    switch_time_total_ms: u64 = 0,
    prefetches: u64 = 0,
    fast_fails_503: u64 = 0,
    pin_vetoes: u64 = 0,
    peer_drops: u64 = 0,
    requests_completed: u64 = 0,
    interactive_completed: u64 = 0,
    interactive_sla_pass: u64 = 0,
    kv_park_evictions: std.atomic.Value(u64) = .init(0),
    kv_park_restores: std.atomic.Value(u64) = .init(0),
    switch_hist: [32]types.SwitchRecord = undefined,
    switch_hist_count: usize = 0,

    fn basenameOf(path: []const u8) []const u8 {
        const trimmed = std.mem.trimEnd(u8, path, "/\\");
        if (std.mem.lastIndexOfAny(u8, trimmed, "/\\")) |idx| return trimmed[idx + 1 ..];
        return trimmed;
    }

    /// Creates the scheduler only when opt-in `TF_SIOQ_*` settings are active and startup model is `.sioq`.
    pub fn create(srv: *Server, sw: *model_switch.Switch) !?*Scheduler {
        const cfg = try switch_env.load();
        if (!cfg.enabled()) return null;
        if (!prefetch.isSioqDir(srv.io, sw.startup_dir)) {
            log.line("sioq_switch_sched: startup model is not a .sioq container; scheduler stays off", .{});
            return null;
        }
        const sc = try srv.gpa.create(Scheduler);
        errdefer srv.gpa.destroy(sc);
        sc.* = .{
            .gpa = srv.gpa,
            .srv = srv,
            .io = srv.io,
            .residency_slots = cfg.residency_slots,
            .max_batch = @max(1, @min(@as(usize, srv.info.lanes), 16)),
            .last_switch_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds(),
            .lora_bank = try lora_bank_mod.Bank.init(srv.gpa, srv.io),
        };
        errdefer sc.freeEntries();
        if (cfg.kv_dir != null) {
            const total_ram = std.process.totalSystemMemory() catch (@as(u64, 64) << 30);
            const budget = @max(@as(u64, 64) << 20, kv_park_mod.HostKvPark.defaultBudgetBytes(false, total_ram, 0));
            sc.kv_park = kv_park_mod.HostKvPark.init(srv.gpa, budget, null);
        }
        try sc.addModel(sw.startup_dir);
        for (sw.targets) |t| {
            const trimmed = std.mem.trim(u8, t, " \t");
            if (trimmed.len == 0) continue;
            if (!prefetch.isSioqDir(srv.io, trimmed)) continue;
            try sc.addModel(trimmed);
        }
        if (sc.model_count < 2 and sc.lora_bank.bank_dir == null) {
            sc.freeEntries();
            srv.gpa.destroy(sc);
            return null;
        }
        sc.round_visited[0] = true;
        sc.coord_thread = try std.Thread.spawn(.{}, coordLoop, .{sc});
        log.line("sioq_switch_sched: active policy={s} models={d} slots={d} max_batch={d}", .{
            @tagName(sc.policy), sc.model_count, sc.residency_slots, sc.max_batch,
        });
        return sc;
    }

    fn freeEntries(self: *Scheduler) void {
        for (0..self.model_count) |i| self.gpa.free(self.models[i].dir);
        for (0..self.model_count) |i| self.gpa.free(self.models[i].alias);
        for (0..self.virtual_count) |i| self.gpa.free(self.virtuals[i].alias);
        if (self.kv_park) |*kp| kp.deinit();
        self.kv_park = null;
        self.lora_bank.deinit();
    }

    /// Wakes all queued waiters, waits for active handlers, joins the coordinator thread, and frees memory.
    pub fn destroy(self: *Scheduler) void {
        self.mutex.lockUncancelable(self.io);
        self.stop = true;
        prefetch.cancelPending();
        for (0..self.model_count) |m| {
            self.failQueuedModelLocked(m, "server_restarting", "server is shutting down");
        }
        self.coord_cond.broadcast(self.io);
        self.wave_done_cond.broadcast(self.io);
        while (self.waiting_threads > 0 or self.active_count > 0) {
            self.shutdown_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
        }
        self.mutex.unlock(self.io);
        if (self.coord_thread) |th| {
            th.join();
            self.coord_thread = null;
        }
        self.freeEntries();
        self.gpa.destroy(self);
    }

    pub fn viewLocked(self: *const Scheduler) policy_mod.View {
        return .{
            .policy = self.policy,
            .current_idx = self.current_idx,
            .model_count = self.model_count,
            .max_batch = self.max_batch,
            .hysteresis = self.hysteresis,
            .aging_exp = self.aging_exp,
            .dwell_mult = self.dwell_mult,
            .max_preempts = self.max_preempts,
            .served_lane_s = self.served_lane_s,
            .completed_in_visit = self.completed_in_visit,
            .last_switch_ns = self.last_switch_ns,
            .last_switch_cost_s = self.last_switch_cost_s,
            .urgent_cut_used = self.urgent_cut_used,
            .models = &self.models,
            .q_head = &self.q_head,
            .q_len = &self.q_len,
            .round_visited = &self.round_visited,
            .cost_ewma_s = &self.cost_ewma_s,
        };
    }

    fn addModel(self: *Scheduler, dir: []const u8) !void {
        if (self.model_count >= types.max_models) return;
        const clean = std.mem.trimEnd(u8, dir, "/\\");
        for (0..self.model_count) |i| {
            if (std.mem.eql(u8, self.models[i].dir, clean)) return;
        }
        const d_copy = try self.gpa.dupe(u8, clean);
        errdefer self.gpa.free(d_copy);
        const a_copy = try self.gpa.dupe(u8, basenameOf(clean));
        const bytes = prefetch.dirSioqBytes(self.io, clean);
        self.models[self.model_count] = .{ .dir = d_copy, .alias = a_copy, .weight_bytes = bytes };
        self.model_count += 1;
    }

    pub fn addVirtualAliasWithDigest(self: *Scheduler, alias: []const u8, base_idx: usize, adapter_id: u8, digest: [32]u8) !void {
        if (self.virtual_count >= types.max_virtual or base_idx >= self.model_count) return;
        for (0..self.virtual_count) |i| {
            if (std.mem.eql(u8, self.virtuals[i].alias, alias)) {
                self.virtuals[i].base_idx = base_idx;
                self.virtuals[i].adapter_id = adapter_id;
                self.virtuals[i].content_digest = digest;
                return;
            }
        }
        const copy = try self.gpa.dupe(u8, alias);
        self.virtuals[self.virtual_count] = .{ .alias = copy, .base_idx = base_idx, .adapter_id = adapter_id, .content_digest = digest };
        self.virtual_count += 1;
    }

    pub fn removeVirtualAlias(self: *Scheduler, alias: []const u8) void {
        for (0..self.virtual_count) |i| {
            if (std.mem.eql(u8, self.virtuals[i].alias, alias)) {
                self.gpa.free(self.virtuals[i].alias);
                self.virtual_count -= 1;
                if (i < self.virtual_count) self.virtuals[i] = self.virtuals[self.virtual_count];
                return;
            }
        }
    }

    pub fn syncCurrentDir(self: *Scheduler, dir: []const u8) void {
        const clean = std.mem.trimEnd(u8, dir, "/\\");
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (0..self.model_count) |i| {
            if (std.mem.eql(u8, self.models[i].dir, clean)) {
                self.current_idx = i;
                break;
            }
        }
    }

    pub fn resolveTarget(self: *Scheduler, name: ?[]const u8) ?types.ResolvedTarget {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const raw = name orelse return .{ .model_idx = self.current_idx };
        if (raw.len == 0) return .{ .model_idx = self.current_idx };
        const clean = std.mem.trimEnd(u8, raw, "/\\");
        for (0..self.virtual_count) |v| {
            if (std.mem.eql(u8, self.virtuals[v].alias, clean)) {
                return .{
                    .model_idx = self.virtuals[v].base_idx,
                    .adapter_id = self.virtuals[v].adapter_id,
                    .content_digest = self.virtuals[v].content_digest,
                };
            }
        }
        for (0..self.model_count) |i| {
            if (std.mem.eql(u8, self.models[i].alias, clean) or std.mem.eql(u8, self.models[i].dir, clean)) {
                return .{ .model_idx = i };
            }
        }
        return null;
    }

    pub fn listModelIds(self: *Scheduler, a: Allocator) ![]const []const u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const out = try a.alloc([]const u8, self.model_count + self.virtual_count);
        for (0..self.model_count) |i| out[i] = self.models[i].alias;
        for (0..self.virtual_count) |v| out[self.model_count + v] = self.virtuals[v].alias;
        return out;
    }

    pub fn pushQueue(self: *Scheduler, w: *types.Waiter, front: bool) void {
        const m = w.model_idx;
        const c = @backingInt(w.sla);
        w.next = null;
        if (front) {
            w.next = self.q_head[m][c];
            self.q_head[m][c] = w;
            if (self.q_tail[m][c] == null) self.q_tail[m][c] = w;
        } else {
            if (self.q_tail[m][c]) |t| {
                t.next = w;
                self.q_tail[m][c] = w;
            } else {
                self.q_head[m][c] = w;
                self.q_tail[m][c] = w;
            }
        }
        self.q_len[m][c] += 1;
    }

    pub fn popSubQueue(self: *Scheduler, m: usize, c: usize) ?*types.Waiter {
        const h = self.q_head[m][c] orelse return null;
        self.q_head[m][c] = h.next;
        if (self.q_head[m][c] == null) self.q_tail[m][c] = null;
        h.next = null;
        self.q_len[m][c] -|= 1;
        return h;
    }

    pub fn popQueuePriority(self: *Scheduler, m: usize) ?*types.Waiter {
        if (self.policy == .fifo) {
            var best_c: ?usize = null;
            var best_seq: u64 = std.math.maxInt(u64);
            for (0..types.num_classes) |c| {
                if (self.q_head[m][c]) |h| {
                    if (h.fifo_seq < best_seq) {
                        best_seq = h.fifo_seq;
                        best_c = c;
                    }
                }
            }
            return if (best_c) |bc| self.popSubQueue(m, bc) else null;
        }
        for (0..types.num_classes) |c| {
            if (self.popSubQueue(m, c)) |w| return w;
        }
        return null;
    }

    fn removeWaiterFromQueue(self: *Scheduler, target: *types.Waiter) bool {
        const m = target.model_idx;
        const c = @backingInt(target.sla);
        var prev: ?*types.Waiter = null;
        var cur = self.q_head[m][c];
        while (cur) |w| {
            if (w == target) {
                if (prev) |p| p.next = w.next else self.q_head[m][c] = w.next;
                if (self.q_tail[m][c] == w) self.q_tail[m][c] = prev;
                w.next = null;
                self.q_len[m][c] -|= 1;
                return true;
            }
            prev = w;
            cur = w.next;
        }
        return false;
    }

    fn hasQueued(self: *const Scheduler) bool {
        const v = self.viewLocked();
        for (0..self.model_count) |i| if (policy_mod.modelQLen(v, i) > 0) return true;
        return false;
    }

    fn failQueuedModelLocked(self: *Scheduler, m: usize, code: []const u8, msg: []const u8) void {
        for (0..types.num_classes) |c| {
            while (self.popSubQueue(m, c)) |fw| {
                fw.failed = true;
                fw.setErr(code, msg);
                fw.cond.signal(self.io);
            }
        }
    }

    fn kvParkKey(dir: []const u8) kv_park_mod.ParkKey {
        var hw = std.crypto.hash.sha2.Sha256.init(.{});
        hw.update(dir);
        var hl = std.crypto.hash.sha2.Sha256.init(.{});
        hl.update("sioq_kv_imprint_v1");
        return .{ .weights_sha256 = hw.finalResult(), .kv_layout_digest = hl.finalResult() };
    }

    fn maybePrefetchLocked(self: *Scheduler, target_idx: usize) void {
        if (!self.enable_prefetch or target_idx == self.current_idx or self.prefetched_idx == target_idx) return;
        const total_ram = std.process.totalSystemMemory() catch 0;
        const combined = self.models[self.current_idx].weight_bytes +| self.models[target_idx].weight_bytes;
        if (total_ram > 0 and combined > (total_ram * 85) / 100) return;
        self.prefetched_idx = target_idx;
        if (prefetch.triggerPrefetch(self.gpa, self.models[target_idx].dir, 64 * 1024 * 1024 * 1024)) {
            self.prefetches += 1;
        }
    }

    /// Acquires an execution lane for `w`, admitting immediately when the target model is open and idle.
    pub fn acquire(self: *Scheduler, w: *types.Waiter, conn: *Conn, front: bool) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.stop) {
            w.failed = true;
            w.setErr("server_restarting", "server is shutting down");
            return false;
        }
        const now_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        const slot = &self.models[w.model_idx];
        if (slot.last_arrival_ns > 0) {
            const dt = @max(0.05, @as(f64, @floatFromInt(now_ns - slot.last_arrival_ns)) / 1e9);
            slot.arrival_rate_ewma = 0.2 * (1.0 / dt) + 0.8 * slot.arrival_rate_ewma;
        }
        slot.last_arrival_ns = now_ns;
        if (!front) {
            w.fifo_seq = self.next_fifo_seq;
            self.next_fifo_seq += 1;
        }
        w.admitted = false;
        w.failed = false;
        w.cancelled_by_peer = false;
        if (self.policy != .fifo and self.gate == .open and w.model_idx == self.current_idx and
            self.active_count < @min(self.max_batch, self.active_waiters.len) and policy_mod.modelQLen(self.viewLocked(), self.current_idx) == 0)
        {
            self.active_waiters[self.active_count] = w;
            self.active_count += 1;
            w.admitted = true;
            w.admitted_ns = now_ns;
            self.coord_cond.signal(self.io);
            return true;
        }
        self.waiting_threads += 1;
        defer {
            self.waiting_threads -|= 1;
            if (self.stop and self.waiting_threads == 0) self.shutdown_cond.broadcast(self.io);
        }
        self.pushQueue(w, front);
        self.coord_cond.signal(self.io);
        while (!w.admitted and !w.failed and !self.stop) {
            w.cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(250), .clock = .awake } }) catch {};
            if (!w.admitted and !w.failed and !self.stop and conn.peerGone()) {
                _ = self.removeWaiterFromQueue(w);
                w.cancelled_by_peer = true;
                w.failed = true;
                w.setErr("client_disconnected", "client disconnected while queued");
                self.peer_drops += 1;
                return false;
            }
        }
        return w.admitted and !w.failed;
    }

    pub fn release(self: *Scheduler, w: *types.Waiter, completed_ok: bool) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const now_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        var j: usize = 0;
        for (0..self.active_count) |i| {
            if (self.active_waiters[i] != w) {
                self.active_waiters[j] = self.active_waiters[i];
                j += 1;
            }
        }
        self.active_count = j;
        if (w.admitted_ns > 0) {
            const exec_s = @max(0.05, @as(f64, @floatFromInt(now_ns - w.admitted_ns)) / 1e9);
            self.served_lane_s += exec_s;
            if (completed_ok) {
                const c = @backingInt(w.sla);
                const prev = self.models[w.model_idx].emp_service_s[c];
                self.models[w.model_idx].emp_service_s[c] = 0.35 * exec_s + 0.65 * prev;
            }
        }
        if (completed_ok) {
            self.requests_completed += 1;
            self.completed_in_visit += 1;
            if (w.sla == .interactive) {
                self.interactive_completed += 1;
                const e2e_s = @as(f64, @floatFromInt(now_ns - w.arrive_ns)) / 1e9;
                if (e2e_s <= w.sla.deadlineS()) self.interactive_sla_pass += 1;
            }
        }
        self.wave_done_cond.broadcast(self.io);
        self.coord_cond.signal(self.io);
        if (self.stop and self.active_count == 0) self.shutdown_cond.broadcast(self.io);
    }

    fn admitSameModelLocked(self: *Scheduler, now_ns: i96) void {
        const max_w = @min(self.max_batch, self.active_waiters.len);
        while (self.active_count < max_w) {
            if (self.policy == .fifo) {
                const next_m = policy_mod.selectNextModel(self.viewLocked(), now_ns) orelse break;
                if (next_m != self.current_idx) break;
            }
            const w = self.popQueuePriority(self.current_idx) orelse break;
            self.active_waiters[self.active_count] = w;
            self.active_count += 1;
            w.admitted = true;
            w.admitted_ns = now_ns;
            w.cond.signal(self.io);
        }
    }

    fn recordSwitchLocked(self: *Scheduler, src: usize, dst: usize, timing: types.Timing) void {
        const elapsed_s = @as(f64, @floatFromInt(@max(1, timing.total_ms))) / 1000.0;
        policy_mod.recordSwitchS(&self.cost_ewma_s, src, dst, elapsed_s);
        self.current_idx = dst;
        self.last_switch_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        self.last_switch_cost_s = elapsed_s;
        self.served_lane_s = 0.0;
        self.completed_in_visit = 0;
        self.urgent_cut_used = false;
        self.prefetched_idx = null;
        self.switches += 1;
        self.switch_time_total_ms += timing.total_ms;
        _ = self.switch_epoch.fetchAdd(1, .acq_rel);
        self.round_visited[dst] = true;
        const v = self.viewLocked();
        const all_visited = for (0..self.model_count) |m| {
            if (policy_mod.modelQLen(v, m) > 0 and !self.round_visited[m]) break false;
        } else true;
        if (all_visited) {
            self.round_visited = @splat(false);
            self.round_visited[dst] = true;
        }
        self.switch_hist[self.switch_hist_count % self.switch_hist.len] = .{ .from_idx = src, .to_idx = dst, .preempt = false, .timing = timing };
        self.switch_hist_count += 1;
    }

    fn runSwitchCycleLocked(self: *Scheduler, dst: usize, now_ns: i96) bool {
        self.gate = .draining_for_switch;
        self.drain_target = dst;
        if (self.drain_start_ns == 0) self.drain_start_ns = now_ns;
        while (self.active_count > 0 and !self.stop) {
            self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
        }
        if (self.stop) return false;
        const src_idx = self.current_idx;
        const prev_dir = self.models[src_idx].dir;
        const target_dir = self.models[dst].dir;
        self.gate = .switching;
        self.switching_to = dst;
        self.switch_start_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        if (self.kv_park) |*kp| {
            const marker: [8]u8 = @bitCast(@as(u64, @intCast(@max(@as(i96, 0), now_ns) & 0xFFFF_FFFF_FFFF_FFFF)));
            if (kp.put(kvParkKey(prev_dir), &marker, 1) catch false) _ = self.kv_park_evictions.fetchAdd(1, .acq_rel);
        }
        self.mutex.unlock(self.io);
        const res = exec_mod.switchModel(self.srv, target_dir);
        self.mutex.lockUncancelable(self.io);
        self.switching_to = null;
        self.drain_target = null;
        self.drain_start_ns = 0;
        if (res.ok) {
            if (self.kv_park) |*kp| if (kp.get(kvParkKey(target_dir)) != null) {
                _ = self.kv_park_restores.fetchAdd(1, .acq_rel);
            };
            self.recordSwitchLocked(src_idx, dst, res.timing);
        } else {
            log.line("sioq_switch: switch to {s} failed ({s}: {s})", .{ self.models[dst].alias, res.err_code, res.err_msg });
            self.failQueuedModelLocked(dst, res.err_code, res.err_msg);
        }
        self.gate = .open;
        self.admitSameModelLocked(std.Io.Clock.awake.now(self.io).toNanoseconds());
        return true;
    }

    fn coordLoop(self: *Scheduler) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (!self.hasQueued() and self.active_count == 0 and !self.stop) {
                self.coord_cond.waitUncancelable(self.io, &self.mutex);
            }
            if (self.stop) {
                self.mutex.unlock(self.io);
                return;
            }
            if (self.active_count == 0 and self.policy != .fifo and self.coalesce_ms > 0 and policy_mod.modelQLen(self.viewLocked(), self.current_idx) == 0) {
                const coal = self.coalesce_ms;
                self.mutex.unlock(self.io);
                std.Io.sleep(self.io, .fromMilliseconds(@intCast(coal)), .awake) catch {};
                self.mutex.lockUncancelable(self.io);
                if (self.stop) {
                    self.mutex.unlock(self.io);
                    return;
                }
            }
            const now_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
            const target = policy_mod.selectNextModel(self.viewLocked(), now_ns);
            if (target != null and target.? == self.current_idx and self.gate == .open) {
                self.admitSameModelLocked(now_ns);
                if (self.policy == .bw_umb) {
                    for (0..self.model_count) |m| {
                        if (m != self.current_idx and policy_mod.modelQLen(self.viewLocked(), m) > 0) {
                            self.maybePrefetchLocked(m);
                            break;
                        }
                    }
                }
                self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
                self.mutex.unlock(self.io);
                continue;
            }
            if (target != null and target.? != self.current_idx) {
                const keep_going = self.runSwitchCycleLocked(target.?, now_ns);
                self.mutex.unlock(self.io);
                if (!keep_going) return;
                continue;
            }
            self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
            self.mutex.unlock(self.io);
        }
    }
};
