//! Native Zig SiOQ-Switch v2 Multi-Model Scheduler: Continuous Admission, BW-UMB v2 (I1-I4),
//! Safe Cooperative Preemption, Full API Surface (/v1/chat/completions, /v1/messages, /v1/responses),
//! Virtual-Model Adapter Multiplexing, Node-Side Pin Veto, and Cluster Cost Telemetry (/v1/sioq/switch/cost).
//!
//! Strictly SiOQ-only (.sioq zero-copy mmap containers), zero external proxy hop.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const log = @import("log.zig");
const routes = @import("routes.zig");
const http_body = @import("http_body.zig");
const request_gate = @import("request_gate.zig");
const openai = @import("openai.zig");
const anthropic = @import("anthropic.zig");
const responses = @import("responses.zig");
const chat = @import("chat.zig");
const model_switch = @import("model_switch.zig");
const prefetch = @import("model_switch_prefetch.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const stats_path = "/v1/sioq/switch/stats";
pub const config_path = "/v1/sioq/switch/config";
pub const cost_path = "/v1/sioq/switch/cost";
pub const max_models = 16;
pub const max_virtual = 32;
pub const num_classes = 3;

pub const Policy = enum {
    bw_umb,
    sticky,
    fifo,

    pub fn parse(s: []const u8) ?Policy {
        if (std.mem.eql(u8, s, "bw_umb")) return .bw_umb;
        if (std.mem.eql(u8, s, "sticky")) return .sticky;
        if (std.mem.eql(u8, s, "fifo")) return .fifo;
        return null;
    }
};

pub const SlaClass = enum(u8) {
    interactive = 0,
    agent = 1,
    batch = 2,

    pub fn parse(raw: ?[]const u8) SlaClass {
        const s = raw orelse return .agent;
        if (std.ascii.eqlIgnoreCase(s, "interactive")) return .interactive;
        if (std.ascii.eqlIgnoreCase(s, "batch")) return .batch;
        return .agent;
    }

    pub fn value(self: SlaClass) f64 {
        return switch (self) {
            .interactive => 10.0,
            .agent => 6.0,
            .batch => 3.0,
        };
    }

    pub fn alpha(self: SlaClass) f64 {
        return switch (self) {
            .interactive => 30.0,
            .agent => 12.0,
            .batch => 4.0,
        };
    }

    pub fn deadlineS(self: SlaClass) f64 {
        return switch (self) {
            .interactive => 18.0,
            .agent => 45.0,
            .batch => 120.0,
        };
    }

    pub fn preemptible(self: SlaClass) bool {
        return self != .interactive;
    }
};

pub const GateState = enum(u8) {
    /// Same-model arrivals enter free `--parallel` lanes immediately (0 ms admission latency).
    open,
    /// A cross-model switch is committed; new same-model admissions freeze while active lanes drain/preempt.
    draining_for_switch,
    /// Outgoing model unloading & incoming `.sioq` model loading.
    switching,
};

pub const ModelSlot = struct {
    dir: []u8,
    alias: []u8,
    weight_bytes: u64 = 0,
    /// Empirical per-model EWMA service time (seconds) and prompt prefill rate (tok/s).
    emp_service_s: [num_classes]f64 = .{ 2.0, 5.0, 8.0 },
    emp_prefill_tps: f64 = 2200.0,
    emp_decode_tps: f64 = 60.0,
    arrival_rate_ewma: f64 = 0.0,
    last_arrival_ns: i96 = 0,
    pinned: bool = false,
};

/// 2-level virtual model mapping: `(alias) -> (base_slot_idx, adapter_id, content_digest)` for 0 ms same-batch multiplexing.
pub const VirtualAlias = struct {
    alias: []u8,
    base_idx: usize,
    adapter_id: u8,
    content_digest: [32]u8 = @splat(0),
};

pub const Waiter = struct {
    model_idx: usize,
    adapter_id: u8 = 0,
    sla: SlaClass,
    arrive_ns: i96,
    admitted_ns: i96 = 0,
    est_service_s: f64,
    est_prefill_s: f64 = 0.2,
    preempt_count: u32 = 0,
    fifo_seq: u64 = 0,
    admitted: bool = false,
    failed: bool = false,
    cancelled_by_peer: bool = false,
    /// Inline fixed buffer avoids cross-thread UAF from freed switch arenas (fixes B2).
    err_buf: [256]u8 = undefined,
    err_len: usize = 0,
    err_code: []const u8 = "model_switch_load_failed",
    preempt_flag: std.atomic.Value(bool) = .init(false),
    /// Set false once streaming emits token 1 or in structured-grammar mode (B1/B8).
    preemptible_now: std.atomic.Value(bool) = .init(true),
    cond: std.Io.Condition = .init,
    next: ?*Waiter = null,

    pub fn setErr(w: *Waiter, code: []const u8, msg: []const u8) void {
        w.err_code = code;
        const n = @min(msg.len, w.err_buf.len);
        @memcpy(w.err_buf[0..n], msg[0..n]);
        w.err_len = n;
    }

    pub fn errMsg(w: *const Waiter) []const u8 {
        return w.err_buf[0..w.err_len];
    }
};

pub const SwitchRecord = struct {
    from_idx: usize,
    to_idx: usize,
    preempt: bool,
    timing: prefetch.Timing,
};

pub const ResolvedTarget = struct {
    model_idx: usize,
    adapter_id: u8 = 0,
    content_digest: [32]u8 = @splat(0),
};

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

    models: [max_models]ModelSlot = undefined,
    model_count: usize = 0,
    virtuals: [max_virtual]VirtualAlias = undefined,
    virtual_count: usize = 0,
    current_idx: usize = 0,
    lora_bank: @import("sioq_lora_bank.zig").Bank = undefined,

    policy: Policy = .bw_umb,
    max_batch: usize = 4,
    coalesce_ms: u64 = 25,
    hysteresis: f64 = 0.15,
    aging_exp: f64 = 1.75,
    /// I2 service quantum multiplier kappa (G_m = kappa * C_sw -> switch overhead <= 1/(1+kappa)).
    dwell_mult: f64 = 1.0,
    /// I3 max preemptions per request (default 1; configurable up to 2).
    max_preempts: u32 = 1,
    /// Pre-200 fast-fail 503 when I1 deadline is infeasible (default false on single-node; opt-in via header or config).
    fail_fast_503: bool = false,
    /// Node-side eviction size-ratio veto (0 = disabled; e.g. 4.0 stops 22 GiB from evicting > 88 GiB resident).
    evict_ratio_guard: f64 = 0.0,
    enable_preempt: bool = true,
    enable_prefetch: bool = true,

    // Priority-partitioned per-model wait queues: [model][sla] (fixes FIFO Head-of-Line hiding!)
    q_head: [max_models][num_classes]?*Waiter = @splat(@splat(null)),
    q_tail: [max_models][num_classes]?*Waiter = @splat(@splat(null)),
    q_len: [max_models][num_classes]usize = @splat(@splat(0)),
    next_fifo_seq: u64 = 1,

    // Continuous admission & active lane tracking
    gate: GateState = .open,
    drain_target: ?usize = null,
    drain_start_ns: i96 = 0,
    active_waiters: [64]?*Waiter = @splat(null),
    active_count: usize = 0,
    preempt_triggered: bool = false,
    preempt_target: ?usize = null,
    switching_to: ?usize = null,
    switch_start_ns: i96 = 0,
    prefetched_idx: ?usize = null,

    // I2 + I4 tracking
    served_lane_s: f64 = 0.0,
    completed_in_visit: u64 = 0,
    round_visited: [max_models]bool = @splat(false),
    urgent_cut_used: bool = false,

    // Asymmetric online EWMA switch-cost matrix in seconds (seeded from shard bytes, never 5s!)
    cost_ewma_s: [max_models][max_models]f64 = @splat(@splat(0.0)),
    last_switch_ns: i96 = 0,
    last_switch_cost_s: f64 = 0.0,

    // Live telemetry
    switches: u64 = 0,
    switch_time_total_ms: u64 = 0,
    preemptions: u64 = 0,
    resumes: u64 = 0,
    prefetches: u64 = 0,
    fast_fails_503: u64 = 0,
    pin_vetoes: u64 = 0,
    peer_drops: u64 = 0,
    requests_completed: u64 = 0,
    interactive_completed: u64 = 0,
    interactive_sla_pass: u64 = 0,
    /// Circular ring buffer of last 32 switches (fixes B9 stop-at-32 bug).
    switch_hist: [32]SwitchRecord = undefined,
    switch_hist_count: usize = 0,

    fn basenameOf(path: []const u8) []const u8 {
        const trimmed = std.mem.trimEnd(u8, path, "/\\");
        if (std.mem.lastIndexOfAny(u8, trimmed, "/\\")) |idx| return trimmed[idx + 1 ..];
        return trimmed;
    }

    pub fn enabledByEnv() bool {
        const raw = std.c.getenv("TF_SIOQ_SWITCH_SCHED") orelse return true;
        const s = std.mem.span(raw);
        return !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false"));
    }

    pub fn create(srv: *Server, sw: *model_switch.Switch) !?*Scheduler {
        if (!enabledByEnv()) return null;
        if (!prefetch.isSioqDir(srv.io, sw.startup_dir)) {
            log.line("sioq_switch_sched: startup model {s} is not a .sioq container; native SiOQ scheduler stays off", .{sw.startup_dir});
            return null;
        }
        const sc = try srv.gpa.create(Scheduler);
        errdefer srv.gpa.destroy(sc);
        sc.* = .{
            .gpa = srv.gpa,
            .srv = srv,
            .io = srv.io,
            .max_batch = @max(1, @min(@as(usize, srv.info.lanes), 16)),
            .last_switch_ns = std.Io.Clock.awake.now(srv.io).toNanoseconds(),
            .lora_bank = @import("sioq_lora_bank.zig").Bank.init(srv.gpa, srv.io),
        };
        if (std.c.getenv("TF_SIOQ_SWITCH_POLICY")) |pr| {
            if (Policy.parse(std.mem.span(pr))) |pol| sc.policy = pol;
        }
        if (std.c.getenv("TF_SIOQ_SWITCH_FAIL_FAST_503")) |ff| {
            const s = std.mem.span(ff);
            sc.fail_fast_503 = std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
        }
        // Register startup model at index 0
        try sc.addModel(sw.startup_dir);
        for (sw.targets) |t| {
            const trimmed = std.mem.trim(u8, t, " \t");
            if (trimmed.len == 0) continue;
            if (!prefetch.isSioqDir(srv.io, trimmed)) {
                log.line("sioq_switch_sched: skipping non-SiOQ --allow-switch target {s} (SiOQ-Switch is SiOQ-only)", .{trimmed});
                continue;
            }
            try sc.addModel(trimmed);
        }
        // Register any active runtime LoRA aliases as 0 ms VirtualAliases on startup model 0 (S2.2.4)
        for ([_][:0]const u8{ "TF_DSV41_LORA_ALIAS", "TF_FLASHNEXT_LORA_ALIAS" }) |env_name| {
            if (std.c.getenv(env_name)) |raw_a| {
                const alias = std.mem.trim(u8, std.mem.span(raw_a), " \t\r\n");
                if (alias.len > 0) sc.addVirtualAlias(alias, 0, 1) catch {};
            }
        }
        if (std.c.getenv("TF_SIOQ_SWITCH_PIN_MODEL")) |pm| {
            const pin_name = std.mem.trim(u8, std.mem.span(pm), " \t\r\n");
            for (0..sc.model_count) |i| {
                if (std.mem.eql(u8, sc.models[i].alias, pin_name) or std.mem.eql(u8, sc.models[i].dir, pin_name)) {
                    sc.models[i].pinned = true;
                }
            }
        }
        if (sc.model_count < 2 and sc.virtual_count == 0) {
            sc.destroy();
            return null;
        }
        sc.round_visited[0] = true;
        sc.coord_thread = try std.Thread.spawn(.{}, coordEntry, .{sc});
        log.line("sioq_switch_sched: v2 active policy={s} models={d} virtual_aliases={d} max_batch={d} kappa={d:.2} (SiOQ-only zero-proxy)", .{
            @tagName(sc.policy), sc.model_count, sc.virtual_count, sc.max_batch, sc.dwell_mult,
        });
        return sc;
    }

    fn addModel(self: *Scheduler, dir: []const u8) !void {
        if (self.model_count >= max_models) return;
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

    pub fn addVirtualAlias(self: *Scheduler, alias: []const u8, base_idx: usize, adapter_id: u8) !void {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("sioq.virtual_alias.v1\x00");
        h.update(alias);
        try self.addVirtualAliasWithDigest(alias, base_idx, adapter_id, h.finalResult());
    }

    pub fn addVirtualAliasWithDigest(self: *Scheduler, alias: []const u8, base_idx: usize, adapter_id: u8, digest: [32]u8) !void {
        if (self.virtual_count >= max_virtual or base_idx >= self.model_count) return;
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

    /// Safe shutdown: wakes ALL queued waiters across all subqueues and waits for waiting/active threads to exit before freeing `self` (fixes B3!).
    pub fn destroy(self: *Scheduler) void {
        self.mutex.lockUncancelable(self.io);
        self.stop = true;
        prefetch.cancelPending();
        for (0..self.model_count) |m| {
            for (0..num_classes) |c| {
                while (self.popSubQueue(m, c)) |w| {
                    w.failed = true;
                    w.setErr("server_restarting", "server is shutting down");
                    w.cond.signal(self.io);
                }
            }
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
        for (0..self.model_count) |i| {
            self.gpa.free(self.models[i].dir);
            self.gpa.free(self.models[i].alias);
        }
        for (0..self.virtual_count) |i| {
            self.gpa.free(self.virtuals[i].alias);
        }
        self.lora_bank.deinit();
        self.gpa.destroy(self);
    }

    /// Synchronizes `current_idx` when external `POST /v1/switch` or rollback commits a model (fixes B9).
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

    /// Thread-safe model resolution (locks `sc.mutex`, fixing B9 data race; also resolves 0 ms VirtualAliases).
    pub fn resolveTarget(self: *Scheduler, name: ?[]const u8) ?ResolvedTarget {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const raw = name orelse return .{ .model_idx = self.current_idx, .adapter_id = 0 };
        if (raw.len == 0) return .{ .model_idx = self.current_idx, .adapter_id = 0 };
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
                return .{ .model_idx = i, .adapter_id = 0 };
            }
        }
        return null;
    }

    /// Seeds unobserved switch cost from `.sioq` shard bytes (~5.5 GiB/s + 2.5 s fixed), never 5.0 s! (Fixes B6/Fable.)
    /// Returns 0.0 s immediately for models parked in the multi-model ResidencyPool (S2.1)!
    fn estSwitchS(self: *const Scheduler, src: usize, dst: usize) f64 {
        if (src == dst) return 0.0;
        if (self.srv.switch_state) |sw| {
            if (model_switch.isCoResident(sw, self.models[dst].dir)) return 0.0;
        }
        const v = self.cost_ewma_s[src][dst];
        if (v > 0.0) return v;
        const bytes = self.models[dst].weight_bytes;
        if (bytes == 0) return 5.0;
        const gib = @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
        return @max(1.5, gib / 5.5 + 2.5);
    }

    fn recordSwitchS(self: *Scheduler, src: usize, dst: usize, elapsed_s: f64) void {
        const prev = self.cost_ewma_s[src][dst];
        self.cost_ewma_s[src][dst] = if (prev <= 0.0) elapsed_s else (0.6 * elapsed_s + 0.4 * prev);
    }

    fn modelQLen(self: *const Scheduler, m: usize) usize {
        return self.q_len[m][0] + self.q_len[m][1] + self.q_len[m][2];
    }

    fn hasQueued(self: *const Scheduler) bool {
        for (0..self.model_count) |i| if (self.modelQLen(i) > 0) return true;
        return false;
    }

    fn pushQueue(self: *Scheduler, w: *Waiter, front: bool) void {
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

    fn popSubQueue(self: *Scheduler, m: usize, c: usize) ?*Waiter {
        const h = self.q_head[m][c] orelse return null;
        self.q_head[m][c] = h.next;
        if (self.q_head[m][c] == null) self.q_tail[m][c] = null;
        h.next = null;
        self.q_len[m][c] -|= 1;
        return h;
    }

    /// Priority-ordered pop: interactive -> agent -> batch (eliminates FIFO Head-of-Line priority inversion!).
    fn popQueuePriority(self: *Scheduler, m: usize) ?*Waiter {
        if (self.policy == .fifo) {
            var best_c: ?usize = null;
            var best_seq: u64 = std.math.maxInt(u64);
            for (0..num_classes) |c| {
                if (self.q_head[m][c]) |h| {
                    if (h.fifo_seq < best_seq) {
                        best_seq = h.fifo_seq;
                        best_c = c;
                    }
                }
            }
            return if (best_c) |bc| self.popSubQueue(m, bc) else null;
        }
        for (0..num_classes) |c| {
            if (self.popSubQueue(m, c)) |w| return w;
        }
        return null;
    }

    fn removeWaiterFromQueue(self: *Scheduler, target: *Waiter) bool {
        const m = target.model_idx;
        const c = @backingInt(target.sla);
        var prev: ?*Waiter = null;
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

    /// BW-UMB v2 wave utility: scans priority subqueues first, weights infeasible SLAs softly (no thrash!), checks I1 feasibility.
    fn waveUtility(self: *const Scheduler, m: usize, now_ns: i96) struct { u: f64, feasible_urgent: bool, oldest_urgent_wait: f64 } {
        if (self.modelQLen(m) == 0) return .{ .u = -1.0, .feasible_urgent = false, .oldest_urgent_wait = 0.0 };
        const c_sw = self.estSwitchS(self.current_idx, m);
        var num: f64 = 0.0;
        var est_work: f64 = 0.0;
        var feasible_urgent = false;
        var oldest_urg: f64 = 0.0;
        var cnt: usize = 0;
        for (0..num_classes) |c| {
            var cur = self.q_head[m][c];
            while (cur) |w| : (cur = w.next) {
                if (cnt >= self.max_batch) break;
                cnt += 1;
                const wait_s = @max(0.0, @as(f64, @floatFromInt(now_ns - w.arrive_ns)) / 1e9);
                const d_s = w.sla.deadlineS();
                const slack = d_s - c_sw;
                // I1 feasibility weight: reachable deadlines get full urgency slope; unreachable deadlines age gently (0.25x)
                const feas_mult: f64 = if (c_sw <= 0.85 * d_s) 1.0 else 0.25;
                const ratio = wait_s / @max(2.0, slack);
                num += w.sla.value() + feas_mult * w.sla.alpha() * std.math.pow(f64, ratio, self.aging_exp);
                est_work = @max(est_work, w.est_service_s);
                // I1: dwell bypass ONLY when deadline is still mathematically reachable!
                if (m != self.current_idx and w.sla == .interactive) {
                    const reachable = (wait_s + c_sw + w.est_prefill_s <= d_s);
                    const tight = (wait_s + c_sw + w.est_prefill_s >= 0.65 * d_s);
                    if (reachable and tight) {
                        feasible_urgent = true;
                        oldest_urg = @max(oldest_urg, wait_s);
                    }
                }
            }
            if (cnt >= self.max_batch) break;
        }
        const denom = c_sw + @max(0.25, est_work);
        return .{ .u = num / denom, .feasible_urgent = feasible_urgent, .oldest_urgent_wait = oldest_urg };
    }

    /// BW-UMB v2 model selector enforcing Invariants I1 (feasibility), I2 (service quantum G_m = kappa * C_sw), and I4 (DWRR round).
    fn selectNextModel(self: *const Scheduler, now_ns: i96) ?usize {
        switch (self.policy) {
            .fifo => {
                var best_m: ?usize = null;
                var best_seq: u64 = std.math.maxInt(u64);
                for (0..self.model_count) |m| {
                    for (0..num_classes) |c| {
                        if (self.q_head[m][c]) |h| {
                            if (h.fifo_seq < best_seq) {
                                best_seq = h.fifo_seq;
                                best_m = m;
                            }
                        }
                    }
                }
                return best_m;
            },
            .sticky => {
                if (self.modelQLen(self.current_idx) > 0) return self.current_idx;
                var best_m: ?usize = null;
                var best_len: usize = 0;
                for (0..self.model_count) |m| {
                    const ql = self.modelQLen(m);
                    if (ql > best_len) {
                        best_len = ql;
                        best_m = m;
                    }
                }
                return best_m;
            },
            .bw_umb => {
                const cur = self.current_idx;
                const cur_q = self.modelQLen(cur);
                const cur_u = self.waveUtility(cur, now_ns).u;
                var best_other: ?usize = null;
                var best_other_u: f64 = -1.0;
                var unvisited_other: ?usize = null;
                var unvisited_u: f64 = -1.0;
                var urgent_other: ?usize = null;
                var urgent_wait: f64 = -1.0;

                for (0..self.model_count) |m| {
                    if (m == cur or self.modelQLen(m) == 0) continue;
                    // Node-side pin veto: pinned resident cannot be evicted
                    if (self.models[cur].pinned) continue;
                    const wu = self.waveUtility(m, now_ns);
                    if (wu.feasible_urgent and wu.oldest_urgent_wait > urgent_wait) {
                        urgent_wait = wu.oldest_urgent_wait;
                        urgent_other = m;
                    }
                    if (!self.round_visited[m] and wu.u > unvisited_u) {
                        unvisited_u = wu.u;
                        unvisited_other = m;
                    }
                    if (wu.u > best_other_u) {
                        best_other_u = wu.u;
                        best_other = m;
                    }
                }

                // I1: Feasible urgent interactive request may cut quantum short (at most once per visit)
                if (urgent_other) |u| {
                    if (!self.urgent_cut_used or cur_q == 0) return u;
                }

                // I2: Service quantum G_m = kappa * last_switch_cost_s (bounds switching <= 1/(1+kappa))
                const dwell_s = @as(f64, @floatFromInt(now_ns - self.last_switch_ns)) / 1e9;
                const g_min = self.dwell_mult * self.last_switch_cost_s;
                const progress_done = (self.served_lane_s >= g_min) or (dwell_s >= g_min and self.completed_in_visit > 0);

                if (cur_q > 0) {
                    if (!progress_done) return cur;
                    // I4 (DWRR): Once current model finished its service quantum, unvisited queued models get a guaranteed turn
                    if (unvisited_other) |uo| return uo;
                    if (best_other == null or best_other_u <= cur_u * (1.0 + self.hysteresis)) return cur;
                    return best_other;
                }
                // Current queue is empty: switch immediately to unvisited/best queued model
                return unvisited_other orelse best_other;
            },
        }
    }

    /// Evaluates whether active preemptible lanes should cooperatively preempt for `target_m` under I1 + I2 + I3!
    fn maybeTriggerPreemptLocked(self: *Scheduler, now_ns: i96) void {
        if (self.policy != .bw_umb or !self.enable_preempt) return;
        if (self.gate == .switching or self.active_count == 0 or self.preempt_triggered) return;
        if (self.models[self.current_idx].pinned) return;

        // Every active lane must be preemptible, within I3 preempt_count budget, and not past SSE token 1 / grammar
        var rem_active: f64 = 0.0;
        var max_reprefill_s: f64 = 0.0;
        for (0..self.active_count) |i| {
            const aw = self.active_waiters[i] orelse continue;
            if (!aw.sla.preemptible()) return;
            if (!aw.preemptible_now.load(.acquire)) return;
            if (aw.preempt_count >= self.max_preempts) return;
            // Fixed B6: use admitted_ns (execution clock), NOT arrive_ns!
            const exec_s = @max(0.0, @as(f64, @floatFromInt(now_ns - aw.admitted_ns)) / 1e9);
            const rem = if (exec_s < aw.est_service_s)
                @max(0.4, aw.est_service_s - exec_s)
            else
                @max(0.5, 0.35 * aw.est_service_s); // Pareto residual for reasoning traces
            rem_active = @max(rem_active, rem);
            max_reprefill_s = @max(max_reprefill_s, aw.est_prefill_s);
        }

        // I2 progress floor before preemption (unless at least 1 job finished or 0.5*C_sw served)
        const min_preempt_progress = 0.5 * self.last_switch_cost_s;
        if (self.last_switch_cost_s > 0.0 and self.completed_in_visit == 0 and self.served_lane_s < min_preempt_progress and self.urgent_cut_used) return;

        for (0..self.model_count) |m| {
            if (m == self.current_idx or self.q_len[m][0] == 0) continue; // interactive queue only
            const c_sw = self.estSwitchS(self.current_idx, m);
            var cur = self.q_head[m][0];
            while (cur) |w| : (cur = w.next) {
                const wait_s = @max(0.0, @as(f64, @floatFromInt(now_ns - w.arrive_ns)) / 1e9);
                const d_s = w.sla.deadlineS();
                // I1 (Feasibility): NEVER preempt if switching cannot meet interactive SLA!
                const feasible = (wait_s + c_sw + w.est_prefill_s <= d_s);
                // I3 (Net-Gain): NEVER preempt if finishing active wave is faster than switching!
                const net_gain = (rem_active > c_sw + 0.15) and (max_reprefill_s <= 0.35 * (rem_active - c_sw));
                const deadline_at_risk = (wait_s + c_sw + rem_active > 0.75 * d_s);
                if (feasible and net_gain and deadline_at_risk) {
                    self.preempt_triggered = true;
                    self.preempt_target = m;
                    self.gate = .draining_for_switch;
                    self.drain_target = m;
                    self.urgent_cut_used = true;
                    for (0..self.active_count) |j| {
                        if (self.active_waiters[j]) |aw| aw.preempt_flag.store(true, .release);
                    }
                    self.wave_done_cond.broadcast(self.io);
                    self.coord_cond.signal(self.io);
                    return;
                }
            }
        }
    }

    fn maybePrefetchLocked(self: *Scheduler, target_idx: usize) void {
        if (!self.enable_prefetch or target_idx == self.current_idx or self.prefetched_idx == target_idx) return;
        // Skip prefetching when target + current exceed physical RAM (avoids compressor thrash on 256 GB Macs; B13)
        const total_ram = std.process.totalSystemMemory() catch 0;
        const combined = self.models[self.current_idx].weight_bytes +| self.models[target_idx].weight_bytes;
        if (total_ram > 0 and combined > (total_ram * 85) / 100) return;
        self.prefetched_idx = target_idx;
        if (prefetch.triggerPrefetch(self.gpa, self.models[target_idx].dir, 64 * 1024 * 1024 * 1024)) {
            self.prefetches += 1;
        }
    }

    /// Checks node-side pin veto, size-ratio eviction guard, and pre-200 I1 fast-fail 503 before enqueueing.
    fn checkPreAdmission(self: *Scheduler, conn: *Conn, a: Allocator, target_idx: usize, sla: SlaClass, is_anthropic: bool) bool {
        self.mutex.lockUncancelable(self.io);
        const cur = self.current_idx;
        const is_same = (target_idx == cur);
        const cur_pinned = self.models[cur].pinned;
        const cur_bytes = self.models[cur].weight_bytes;
        const tgt_bytes = self.models[target_idx].weight_bytes;
        const ratio_guard = self.evict_ratio_guard;
        const c_sw = self.estSwitchS(cur, target_idx);
        const cur_alias = self.models[cur].alias;
        const fail_fast = self.fail_fast_503 or (if (conn.header("x-sioq-fail-fast")) |h| std.mem.eql(u8, h, "1") else false);
        self.mutex.unlock(self.io);

        if (is_same) return true;

        // Node-side hard pin veto (Invariant I11)
        if (cur_pinned) {
            self.mutex.lockUncancelable(self.io);
            self.pin_vetoes += 1;
            self.mutex.unlock(self.io);
            sendPre200Refusal(conn, a, is_anthropic, "resident model is pinned on this node; route to another backend", "pinned_resident", @intFromFloat(@ceil(c_sw)), cur_alias);
            return false;
        }
        // Size-ratio eviction guard (stops 22 GiB request from evicting 374 GiB resident model on 512 GiB UMA)
        if (ratio_guard > 0.0 and tgt_bytes > 0 and cur_bytes > 0) {
            const ratio = @as(f64, @floatFromInt(cur_bytes)) / @as(f64, @floatFromInt(tgt_bytes));
            if (ratio > ratio_guard and sla != .interactive) {
                self.mutex.lockUncancelable(self.io);
                self.pin_vetoes += 1;
                self.mutex.unlock(self.io);
                sendPre200Refusal(conn, a, is_anthropic, "resident model exceeds eviction size-ratio guard; route to a smaller-tier node", "pinned_resident", @intFromFloat(@ceil(c_sw)), cur_alias);
                return false;
            }
        }
        // Pre-200 I1 fail-fast 503 when switch exceeds deadline (preserves LiteLLM / cc-router warm failover!)
        if (fail_fast and c_sw > sla.deadlineS()) {
            self.mutex.lockUncancelable(self.io);
            self.fast_fails_503 += 1;
            self.mutex.unlock(self.io);
            sendPre200Refusal(conn, a, is_anthropic, "model switch time exceeds SLA deadline on this node; fail over to a warm replica", "switch_infeasible", @intFromFloat(@ceil(c_sw)), cur_alias);
            return false;
        }
        return true;
    }

    fn sendPre200Refusal(conn: *Conn, a: Allocator, is_anthropic: bool, msg: []const u8, code: []const u8, eta_s: u64, resident: []const u8) void {
        const body_val = if (is_anthropic) blk: {
            const inner = json.newObject(a) catch return;
            inner.put(a, "type", .{ .string = "overloaded_error" }) catch return;
            inner.put(a, "message", .{ .string = msg }) catch return;
            const o = json.newObject(a) catch return;
            o.put(a, "type", .{ .string = "error" }) catch return;
            o.put(a, "error", .{ .object = inner }) catch return;
            break :blk Value{ .object = o };
        } else (routes.errorValue(a, msg, "server_error", code) catch return);
        const body = json.stringify(a, body_val, .{}) catch return;
        conn.close = true;
        conn.startResponse(503, null) catch return;
        conn.addHeader("Content-Type", "application/json") catch return;
        var retry_buf: [24]u8 = undefined;
        conn.addHeader("Retry-After", std.fmt.bufPrint(&retry_buf, "{d}", .{@max(@as(u64, 1), eta_s)}) catch "5") catch return;
        var eta_buf: [24]u8 = undefined;
        conn.addHeader("X-SiOQ-Switch-Eta-Ms", std.fmt.bufPrint(&eta_buf, "{d}", .{eta_s * 1000}) catch "5000") catch return;
        conn.addHeader("X-SiOQ-Resident", resident) catch return;
        var len_buf: [24]u8 = undefined;
        conn.addHeader("Content-Length", std.fmt.bufPrint(&len_buf, "{d}", .{body.len}) catch return) catch return;
        conn.addHeader("Connection", "close") catch return;
        conn.finish(body) catch {};
    }

    /// Acquires an execution lane: supports 0 ms continuous same-model admission when `gate == .open`,
    /// polls `conn.peerGone()` every 250 ms while queued (fixes B14), and tracks `waiting_threads` (fixes B3).
    pub fn acquire(self: *Scheduler, w: *Waiter, conn: *Conn, front: bool) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.stop) {
            w.failed = true;
            w.setErr("server_restarting", "server is shutting down");
            return false;
        }
        const now_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        // Update arrival rate EWMA for cost telemetry
        const slot = &self.models[w.model_idx];
        if (slot.last_arrival_ns > 0) {
            const dt = @max(0.05, @as(f64, @floatFromInt(now_ns - slot.last_arrival_ns)) / 1e9);
            const inst = 1.0 / dt;
            slot.arrival_rate_ewma = 0.2 * inst + 0.8 * slot.arrival_rate_ewma;
        }
        slot.last_arrival_ns = now_ns;

        if (!front) {
            w.fifo_seq = self.next_fifo_seq;
            self.next_fifo_seq += 1;
        }
        w.admitted = false;
        w.failed = false;
        w.cancelled_by_peer = false;
        w.preempt_flag.store(false, .release);

        // FAST PATH — Continuous Same-Model Admission (S2.5.1):
        // If target model is already active, gate is OPEN, and a lane is free, admit immediately in 0 ms!
        if (self.policy != .fifo and self.gate == .open and w.model_idx == self.current_idx and
            self.active_count < @min(self.max_batch, self.active_waiters.len) and self.modelQLen(self.current_idx) == 0)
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
        if (w.model_idx != self.current_idx) {
            self.maybeTriggerPreemptLocked(now_ns);
        }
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

    pub fn release(self: *Scheduler, w: *Waiter, was_preempted: bool, completed_ok: bool) void {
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
            if (completed_ok and !was_preempted) {
                const c = @backingInt(w.sla);
                const prev = self.models[w.model_idx].emp_service_s[c];
                self.models[w.model_idx].emp_service_s[c] = 0.35 * exec_s + 0.65 * prev;
            }
        }
        if (was_preempted) {
            self.preemptions += 1;
        } else if (completed_ok) {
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

    fn coordEntry(self: *Scheduler) void {
        self.coordLoop();
    }

    fn admitSameModelLocked(self: *Scheduler, now_ns: i96) usize {
        var admitted: usize = 0;
        const max_w = @min(self.max_batch, self.active_waiters.len);
        if (self.policy == .fifo) {
            while (self.active_count < max_w) {
                const next_m = self.selectNextModel(now_ns) orelse break;
                if (next_m != self.current_idx) break;
                const w = self.popQueuePriority(self.current_idx) orelse break;
                self.active_waiters[self.active_count] = w;
                self.active_count += 1;
                w.admitted = true;
                w.admitted_ns = now_ns;
                w.cond.signal(self.io);
                admitted += 1;
            }
        } else {
            while (self.active_count < max_w) {
                const w = self.popQueuePriority(self.current_idx) orelse break;
                self.active_waiters[self.active_count] = w;
                self.active_count += 1;
                w.admitted = true;
                w.admitted_ns = now_ns;
                w.cond.signal(self.io);
                admitted += 1;
            }
        }
        return admitted;
    }

    fn failQueuedModelLocked(self: *Scheduler, m: usize, code: []const u8, msg: []const u8) void {
        for (0..num_classes) |c| {
            while (self.popSubQueue(m, c)) |fw| {
                fw.failed = true;
                fw.setErr(code, msg);
                fw.cond.signal(self.io);
            }
        }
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

            // If idle (no active lanes), allow micro-coalescing before choosing a switch target
            if (self.active_count == 0 and self.policy != .fifo and self.coalesce_ms > 0 and self.modelQLen(self.current_idx) == 0) {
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
            const target = self.selectNextModel(now_ns);

            // Case 1: Same-model work ready while gate is OPEN -> continuously top up free lanes (0 ms barrier!)
            if (target != null and target.? == self.current_idx and self.gate == .open) {
                _ = self.admitSameModelLocked(now_ns);
                // Predictive read-ahead for runner-up waiting model while active lanes run (only if RAM fits!)
                if (self.policy == .bw_umb) {
                    for (0..self.model_count) |m| {
                        if (m != self.current_idx and self.modelQLen(m) > 0) {
                            self.maybePrefetchLocked(m);
                            break;
                        }
                    }
                }
                // Wait up to 100 ms for lane completion or aging preemption check (fixes B6 missing timer!)
                self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
                self.maybeTriggerPreemptLocked(std.Io.Clock.awake.now(self.io).toNanoseconds());
                self.mutex.unlock(self.io);
                continue;
            }

            // Case 2: Switch committed to another model (two-phase DRAINING_FOR_SWITCH -> SWITCHING)
            if (target != null and target.? != self.current_idx) {
                const dst = target.?;
                self.gate = .draining_for_switch;
                self.drain_target = dst;
                if (self.drain_start_ns == 0) self.drain_start_ns = now_ns;

                // Drain active lanes (waiting in 100 ms steps and checking I1+I3 preemption escalation)
                while (self.active_count > 0 and !self.stop) {
                    self.maybeTriggerPreemptLocked(std.Io.Clock.awake.now(self.io).toNanoseconds());
                    if (self.preempt_triggered) break;
                    self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
                }
                if (self.stop) {
                    self.mutex.unlock(self.io);
                    return;
                }
                const do_preempt = self.preempt_triggered;
                const switch_dst = if (do_preempt and self.preempt_target != null) self.preempt_target.? else dst;
                const src_idx = self.current_idx;
                const target_dir = self.models[switch_dst].dir;
                self.gate = .switching;
                self.switching_to = switch_dst;
                self.switch_start_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
                self.mutex.unlock(self.io);

                // Pass preempt=false because maybeTriggerPreemptLocked already signaled per-waiter preempt_flag cleanly
                // without calling cancelAll() (which would set admin cancel g.asked and hijack preemption / non-preemptible lanes; B8)!
                const res = model_switch.switchInternal(self.srv, target_dir, false);

                self.mutex.lockUncancelable(self.io);
                self.switching_to = null;
                self.preempt_triggered = false;
                self.preempt_target = null;
                self.drain_target = null;
                self.drain_start_ns = 0;

                if (res.ok) {
                    self.recordSwitchLocked(src_idx, switch_dst, do_preempt, res.timing);
                } else {
                    log.line("sioq_switch: switch to {s} failed ({s}: {s})", .{ self.models[switch_dst].alias, res.err_code, res.err_msg });
                    // Fixes B9: ALWAYS wake/fail waiters on BOTH normal and preemptive switch failure!
                    self.failQueuedModelLocked(switch_dst, res.err_code, res.err_msg);
                }
                // Wait briefly for any preempted handlers to finish releasing active_waiters before re-opening
                while (self.active_count > 0 and !self.stop) {
                    self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }) catch {};
                }
                self.gate = .open;
                // Immediately admit waiting requests for the newly loaded model
                _ = self.admitSameModelLocked(std.Io.Clock.awake.now(self.io).toNanoseconds());
                self.mutex.unlock(self.io);
                continue;
            }

            // Case 3: Active lanes running with no other model queued
            self.wave_done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
            self.mutex.unlock(self.io);
        }
    }

    fn recordSwitchLocked(self: *Scheduler, src: usize, dst: usize, preempt: bool, timing: prefetch.Timing) void {
        const elapsed_s = @as(f64, @floatFromInt(@max(1, timing.total_ms))) / 1000.0;
        self.recordSwitchS(src, dst, elapsed_s);
        self.current_idx = dst;
        self.last_switch_ns = std.Io.Clock.awake.now(self.io).toNanoseconds();
        self.last_switch_cost_s = elapsed_s;
        self.served_lane_s = 0.0;
        self.completed_in_visit = 0;
        self.urgent_cut_used = false;
        self.prefetched_idx = null;
        self.switches += 1;
        self.switch_time_total_ms += timing.total_ms;

        // I4 DWRR round bookkeeping: mark dst visited; reset round once all models with work have been visited
        self.round_visited[dst] = true;
        var all_visited = true;
        for (0..self.model_count) |m| {
            if (self.modelQLen(m) > 0 and !self.round_visited[m]) {
                all_visited = false;
                break;
            }
        }
        if (all_visited) {
            self.round_visited = @splat(false);
            self.round_visited[dst] = true;
        }

        // Circular ring buffer (fixes B9 stop-at-32 bug)
        const idx = self.switch_hist_count % self.switch_hist.len;
        self.switch_hist[idx] = .{ .from_idx = src, .to_idx = dst, .preempt = preempt, .timing = timing };
        self.switch_hist_count += 1;
    }

    /// Lists all registered SiOQ models + 0 ms VirtualAliases for `GET /v1/models`.
    pub fn listModelIds(self: *Scheduler, a: Allocator) ![]const []const u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const out = try a.alloc([]const u8, self.model_count + self.virtual_count);
        for (0..self.model_count) |i| out[i] = self.models[i].alias;
        for (0..self.virtual_count) |v| out[self.model_count + v] = self.virtuals[v].alias;
        return out;
    }

    /// `GET /v1/sioq/switch/cost` — Lightweight cluster routing telemetry for LiteLLM & `cc-router` (S2.5.4).
    pub fn getCost(srv: *Server, conn: *Conn, a: Allocator) void {
        const sc = srv.switch_sched orelse return routes.unknown(conn, a);
        sc.mutex.lockUncancelable(sc.io);
        defer sc.mutex.unlock(sc.io);
        const now_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds();
        const o = json.newObject(a) catch return;
        o.put(a, "object", .{ .string = "sioq_switch_cost" }) catch return;
        o.put(a, "sioq_only", .{ .bool = true }) catch return;
        o.put(a, "active_model", .{ .string = sc.models[sc.current_idx].alias }) catch return;
        o.put(a, "gate", .{ .string = @tagName(sc.gate) }) catch return;
        o.put(a, "active_lanes", json.intValue(a, sc.active_count) catch return) catch return;
        o.put(a, "max_lanes", json.intValue(a, sc.max_batch) catch return) catch return;
        o.put(a, "pinned", .{ .bool = sc.models[sc.current_idx].pinned }) catch return;
        o.put(a, "quote_ttl_ms", json.intValue(a, @as(u64, 500)) catch return) catch return;
        const switch_epoch: u64 = if (srv.switch_state) |sw| sw.switch_epoch.load(.acquire) else sc.switches;
        const residual_bytes: u64 = if (srv.switch_state) |sw| model_switch.residualBytesTotal(sw) else 0;
        const as_of_ms: u64 = @intCast(@max(@as(i128, 0), @divTrunc(std.Io.Clock.real.now(sc.io).toNanoseconds(), std.time.ns_per_ms)));
        o.put(a, "switch_epoch", json.intValue(a, switch_epoch) catch return) catch return;
        o.put(a, "as_of_ms", json.intValue(a, as_of_ms) catch return) catch return;
        o.put(a, "residual_bytes", json.intValue(a, residual_bytes) catch return) catch return;
        if (sc.switching_to) |st| {
            o.put(a, "switching_to", .{ .string = sc.models[st].alias }) catch return;
            const elapsed_ms: u64 = prefetch.nsToMs(now_ns - sc.switch_start_ns);
            const est_ms: u64 = @intFromFloat(sc.estSwitchS(sc.current_idx, st) * 1000.0);
            o.put(a, "eta_ms", json.intValue(a, est_ms -| elapsed_ms) catch return) catch return;
        } else {
            o.put(a, "switching_to", .null) catch return;
            o.put(a, "eta_ms", json.intValue(a, @as(u64, 0)) catch return) catch return;
        }
        const dwell_rem_s = @max(0.0, sc.dwell_mult * sc.last_switch_cost_s - sc.served_lane_s);
        o.put(a, "dwell_rem_ms", json.intValue(a, @as(u64, @intFromFloat(dwell_rem_s * 1000.0))) catch return) catch return;

        const ram_bytes = std.process.totalSystemMemory() catch 0;
        const models_obj = json.newObject(a) catch return;
        for (0..sc.model_count) |m| {
            const mo = json.newObject(a) catch return;
            const is_co_res = if (srv.switch_state) |sw| model_switch.isCoResident(sw, sc.models[m].dir) else false;
            const is_res = (m == sc.current_idx) or is_co_res;
            const c_sw_s = sc.estSwitchS(sc.current_idx, m);
            const c_sw_ms: u64 = @intFromFloat(c_sw_s * 1000.0);
            const qd = sc.modelQLen(m);
            const est_q_ms: u64 = @intFromFloat(@as(f64, @floatFromInt(qd)) * sc.models[m].emp_service_s[1] * 1000.0 / @as(f64, @floatFromInt(@max(@as(usize, 1), sc.max_batch))));
            const evict_cost_ms: u64 = if (is_res) 0 else @intFromFloat(sc.estSwitchS(m, sc.current_idx) * 1000.0 * (1.0 + @as(f64, @floatFromInt(sc.modelQLen(sc.current_idx)))));
            const cache_frac: f64 = if (is_res) 1.0 else if (ram_bytes > 0) blk: {
                const avail = ram_bytes -| sc.models[sc.current_idx].weight_bytes -| (@as(u64, 24) << 30);
                const w = @max(@as(u64, 1), sc.models[m].weight_bytes);
                break :blk @min(1.0, @as(f64, @floatFromInt(avail)) / @as(f64, @floatFromInt(w)));
            } else 0.0;
            mo.put(a, "resident", .{ .bool = is_res }) catch return;
            mo.put(a, "co_resident", .{ .bool = is_co_res }) catch return;
            mo.put(a, "pinned", .{ .bool = sc.models[m].pinned }) catch return;
            mo.put(a, "weight_bytes", json.intValue(a, sc.models[m].weight_bytes) catch return) catch return;
            mo.put(a, "cache_fraction", .{ .float = cache_frac }) catch return;
            mo.put(a, "est_switch_ms", json.intValue(a, c_sw_ms) catch return) catch return;
            mo.put(a, "eviction_victim_cost_ms", json.intValue(a, evict_cost_ms) catch return) catch return;
            mo.put(a, "queue_depth", json.intValue(a, qd) catch return) catch return;
            mo.put(a, "est_ttft_ms", json.intValue(a, c_sw_ms + est_q_ms + 250) catch return) catch return;
            mo.put(a, "interactive_feasible", .{ .bool = c_sw_s <= SlaClass.interactive.deadlineS() and !(!is_res and sc.models[sc.current_idx].pinned) }) catch return;
            models_obj.put(a, sc.models[m].alias, .{ .object = mo }) catch return;
        }
        o.put(a, "models", .{ .object = models_obj }) catch return;
        routes.sendValue(conn, a, 200, .{ .object = o });
    }

    /// `GET /v1/sioq/switch/stats`
    pub fn getStats(srv: *Server, conn: *Conn, a: Allocator) void {
        const sc = srv.switch_sched orelse return routes.unknown(conn, a);
        sc.mutex.lockUncancelable(sc.io);
        defer sc.mutex.unlock(sc.io);
        const o = json.newObject(a) catch return;
        o.put(a, "object", .{ .string = "sioq_switch_scheduler_stats" }) catch return;
        o.put(a, "version", .{ .string = "v2" }) catch return;
        o.put(a, "sioq_only", .{ .bool = true }) catch return;
        o.put(a, "policy", .{ .string = @tagName(sc.policy) }) catch return;
        o.put(a, "gate", .{ .string = @tagName(sc.gate) }) catch return;
        o.put(a, "current_model", .{ .string = sc.models[sc.current_idx].alias }) catch return;
        o.put(a, "kappa", .{ .float = sc.dwell_mult }) catch return;
        o.put(a, "max_preempts", json.intValue(a, sc.max_preempts) catch return) catch return;
        o.put(a, "switches", json.intValue(a, sc.switches) catch return) catch return;
        o.put(a, "switch_time_total_ms", json.intValue(a, sc.switch_time_total_ms) catch return) catch return;
        o.put(a, "preemptions", json.intValue(a, sc.preemptions) catch return) catch return;
        o.put(a, "resumes", json.intValue(a, sc.resumes) catch return) catch return;
        o.put(a, "prefetches", json.intValue(a, sc.prefetches) catch return) catch return;
        o.put(a, "fast_fails_503", json.intValue(a, sc.fast_fails_503) catch return) catch return;
        o.put(a, "pin_vetoes", json.intValue(a, sc.pin_vetoes) catch return) catch return;
        o.put(a, "peer_drops", json.intValue(a, sc.peer_drops) catch return) catch return;
        o.put(a, "requests_completed", json.intValue(a, sc.requests_completed) catch return) catch return;
        o.put(a, "interactive_completed", json.intValue(a, sc.interactive_completed) catch return) catch return;
        o.put(a, "interactive_sla_pass", json.intValue(a, sc.interactive_sla_pass) catch return) catch return;
        if (srv.switch_state) |sw| {
            o.put(a, "n6_pauses", json.intValue(a, sw.n6_pauses.load(.acquire)) catch return) catch return;
            o.put(a, "n6_resumes", json.intValue(a, sw.n6_resumes.load(.acquire)) catch return) catch return;
            o.put(a, "kv_park_evictions", json.intValue(a, sw.kv_park_evictions.load(.acquire)) catch return) catch return;
            o.put(a, "kv_park_restores", json.intValue(a, sw.kv_park_restores.load(.acquire)) catch return) catch return;
        }

        const mlist = a.alloc(Value, sc.model_count) catch return;
        for (0..sc.model_count) |i| mlist[i] = .{ .string = sc.models[i].alias };
        o.put(a, "models", .{ .array = mlist }) catch return;

        const n_hist = @min(sc.switch_hist_count, sc.switch_hist.len);
        const start_hist = if (sc.switch_hist_count > sc.switch_hist.len) sc.switch_hist_count - sc.switch_hist.len else 0;
        const hlist = a.alloc(Value, n_hist) catch return;
        for (0..n_hist) |i| {
            const r = sc.switch_hist[(start_hist + i) % sc.switch_hist.len];
            const ho = json.newObject(a) catch return;
            ho.put(a, "from", .{ .string = sc.models[r.from_idx].alias }) catch return;
            ho.put(a, "to", .{ .string = sc.models[r.to_idx].alias }) catch return;
            ho.put(a, "preempt", .{ .bool = r.preempt }) catch return;
            prefetch.appendTiming(a, ho, r.timing) catch return;
            hlist[i] = .{ .object = ho };
        }
        o.put(a, "switch_history", .{ .array = hlist }) catch return;
        routes.sendValue(conn, a, 200, .{ .object = o });
    }

    /// `POST /v1/sioq/switch/config`: policy, kappa, max_preempts, fail_fast_503, pin_model, evict_ratio_guard, reset
    pub fn postConfig(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
        const sc = srv.switch_sched orelse return routes.unknown(conn, a);
        const keyed = if (srv.keys) |k| k.enabled() else false;
        if (keyed) {
            if (!@import("auth_scope.zig").maySwitch(conn.key_scopes)) return @import("auth_scope_reply.zig").deny(conn, false, .route);
        } else if (!@import("cancel_ids.zig").allowed(false, conn)) {
            return routes.sendValue(conn, a, 403, routes.errorValue(a, "without API keys, only a direct loopback caller may modify switch config", "permission_error", "loopback_only") catch return);
        }
        const parsed = json.parse(a, raw) catch {
            return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid json", "invalid_request_error", "invalid_request") catch return);
        };
        const v = switch (parsed) {
            .ok => |x| x,
            .err => return routes.sendValue(conn, a, 400, routes.errorValue(a, "invalid json", "invalid_request_error", "invalid_request") catch return),
        };
        sc.mutex.lockUncancelable(sc.io);
        defer sc.mutex.unlock(sc.io);
        if (v == .object) {
            if (v.get("policy")) |pv| if (pv == .string) {
                if (Policy.parse(pv.string)) |pol| sc.policy = pol;
            };
            if (v.get("kappa")) |kv| if (kv.float64()) |kf| if (kf >= 0.0 and kf <= 10.0) {
                sc.dwell_mult = kf;
            };
            if (v.get("max_preempts")) |mp| if (mp.int64()) |mi| if (mi >= 0 and mi <= 4) {
                sc.max_preempts = @intCast(mi);
            };
            if (v.get("fail_fast_503")) |ff| if (ff == .bool) {
                sc.fail_fast_503 = ff.bool;
            };
            if (v.get("evict_ratio_guard")) |rg| if (rg.float64()) |rf| if (rf >= 0.0 and rf <= 100.0) {
                sc.evict_ratio_guard = rf;
            };
            if (v.get("pin_model")) |pm| {
                for (0..sc.model_count) |i| sc.models[i].pinned = false;
                if (pm == .string and pm.string.len > 0) {
                    for (0..sc.model_count) |i| {
                        if (std.mem.eql(u8, sc.models[i].alias, pm.string) or std.mem.eql(u8, sc.models[i].dir, pm.string)) {
                            sc.models[i].pinned = true;
                        }
                    }
                }
            }
            if (v.get("inject_release_fail_once")) |irf| if (irf == .bool and irf.bool) {
                if (srv.switch_state) |sw| sw.inject_release_fail_once.store(true, .release);
            };
            if (v.get("reset")) |rv| if (rv == .bool and rv.bool) {
                sc.switches = 0;
                sc.switch_time_total_ms = 0;
                sc.preemptions = 0;
                sc.resumes = 0;
                sc.prefetches = 0;
                sc.fast_fails_503 = 0;
                sc.pin_vetoes = 0;
                sc.peer_drops = 0;
                sc.requests_completed = 0;
                sc.interactive_completed = 0;
                sc.interactive_sla_pass = 0;
                sc.switch_hist_count = 0;
                sc.served_lane_s = 0.0;
                sc.completed_in_visit = 0;
                sc.last_switch_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds();
                sc.last_switch_cost_s = 0.0;
            };
        }
        const o = json.newObject(a) catch return;
        o.put(a, "ok", .{ .bool = true }) catch return;
        o.put(a, "policy", .{ .string = @tagName(sc.policy) }) catch return;
        o.put(a, "current_model", .{ .string = sc.models[sc.current_idx].alias }) catch return;
        o.put(a, "kappa", .{ .float = sc.dwell_mult }) catch return;
        o.put(a, "fail_fast_503", .{ .bool = sc.fail_fast_503 }) catch return;
        routes.sendValue(conn, a, 200, .{ .object = o });
    }

    /// Empirical service estimator (fixes B6 38x blowup when cc-router sets min_max_tokens=64000!).
    fn estimateServiceLocked(self: *const Scheduler, m: usize, sla: SlaClass, raw_body_bytes: usize, body: Value) struct { svc_s: f64, prefill_s: f64 } {
        const slot = &self.models[m];
        const est_prompt_tok = @max(@as(f64, 32.0), @as(f64, @floatFromInt(raw_body_bytes)) / 3.8);
        const pf_s = @max(0.05, est_prompt_tok / @max(500.0, slot.emp_prefill_tps));
        const emp_s = slot.emp_service_s[@backingInt(sla)];
        // Cap declared max_tokens against empirical class service time so max_tokens=64000 never blows up utility,
        // and floor against empirical median so max_tokens=1 liars cannot game the queue!
        var cap_tok: f64 = emp_s * slot.emp_decode_tps;
        if (body == .object) {
            const mt_opt = body.get("max_completion_tokens") orelse body.get("max_tokens");
            if (mt_opt) |mt| {
                if (mt.int64()) |v| {
                    if (v > 0) cap_tok = @min(cap_tok * 2.0, @as(f64, @floatFromInt(v)));
                }
            }
        }
        const dec_s = @max(0.25, @max(emp_s * 0.5, cap_tok / @max(10.0, slot.emp_decode_tps)));
        return .{ .svc_s = pf_s + dec_s, .prefill_s = pf_s };
    }

    /// Zero-proxy entry point for `/v1/chat/completions` & `/v1/completions`.
    pub fn handleOpenAi(srv: *Server, conn: *Conn, a: Allocator, is_chat: bool) void {
        const sc = srv.switch_sched orelse return;
        var cx: @import("errors.zig").Cx = .{ .a = a };
        const raw = switch (http_body.read(conn, a, @import("audio.zig").bodyLimit(srv.info)) catch {
            const err = openai.errorBody(a, &cx, if (is_chat) "messages" else "prompt") catch return;
            return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
        }) {
            .ok => |b| b,
            .refused => |m| {
                _ = cx.refuse(m) catch {};
                const err = openai.errorBody(a, &cx, if (is_chat) "messages" else "prompt") catch return;
                return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
            },
        };
        const body = switch (json.parse(a, if (raw.len == 0) "{}" else raw) catch {
            const err = openai.errorBody(a, &cx, if (is_chat) "messages" else "prompt") catch return;
            return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
        }) {
            .ok => |v| v,
            .err => |m| {
                _ = cx.other(m) catch {};
                const err = openai.errorBody(a, &cx, if (is_chat) "messages" else "prompt") catch return;
                return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
            },
        };
        if (@import("auth_scope.zig").witnessDenial(conn.key_scopes, body)) |why| return @import("auth_scope_reply.zig").deny(conn, false, why);

        const req_model: ?[]const u8 = if (body == .object) (if (body.get("model")) |mv| (if (mv == .string) mv.string else null) else null) else null;
        const resolved = sc.resolveTarget(req_model) orelse {
            const err = routes.errorValue(a, "requested model is not in the SiOQ-Switch allowlist", "invalid_request_error", "unknown_model") catch return;
            return routes.sendValue(conn, a, 400, err);
        };
        const sla = SlaClass.parse(conn.header("x-sla-class"));
        if (!sc.checkPreAdmission(conn, a, resolved.model_idx, sla, false)) return;

        sc.mutex.lockUncancelable(sc.io);
        const est = sc.estimateServiceLocked(resolved.model_idx, sla, raw.len, body);
        sc.mutex.unlock(sc.io);

        const stable_id = @import("ids.zig").make(a, if (is_chat) "chatcmpl-" else "cmpl-", 32) catch null;

        var orig_prompt_ids: []u32 = &.{};
        var accum_gen: std.ArrayListUnmanaged(u32) = .empty;
        defer accum_gen.deinit(a);
        var preempt_count: u32 = 0;

        var waiter: Waiter = .{
            .model_idx = resolved.model_idx,
            .adapter_id = resolved.adapter_id,
            .sla = sla,
            .arrive_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds(),
            .est_service_s = est.svc_s,
            .est_prefill_s = est.prefill_s,
        };

        while (true) {
            const is_resume = preempt_count > 0;
            waiter.preempt_count = preempt_count;
            if (!sc.acquire(&waiter, conn, is_resume)) {
                if (waiter.cancelled_by_peer) return;
                const msg = if (waiter.err_len > 0) waiter.errMsg() else "SiOQ-Switch failed to load target model";
                const err = routes.errorValue(a, msg, "server_error", waiter.err_code) catch return;
                return routes.sendValue(conn, a, 503, err);
            }

            const group: api.load_ledger.RouteGroup = if (is_chat) .chat_completions else .completions;
            var entered = request_gate.enter(srv, a, conn.key_digest, group, .{ .text = true, .embedding = false, .rerank = false, .systemone = false });
            conn.lease = if (entered.held.lease) |*l| l else null;
            if (entered.refusal) |refusal| {
                conn.lease = null;
                entered.held.release();
                // Fix B4 TOCTOU race: if a switch started right between acquire and request_gate.enter, cleanly re-queue!
                if (refusal == .switching and !conn.peerGone()) {
                    sc.release(&waiter, false, false);
                    continue;
                }
                sc.release(&waiter, false, false);
                const err = routes.errorValue(a, "engine busy during wave admission", "server_error", "engine_busy") catch return;
                return routes.sendValue(conn, a, 503, err);
            }

            var cap: chat.PreemptCapture = .{};
            const resume_ids: ?[]const u32 = if (is_resume and orig_prompt_ids.len > 0) blk: {
                const combined = a.alloc(u32, orig_prompt_ids.len + accum_gen.items.len) catch break :blk null;
                @memcpy(combined[0..orig_prompt_ids.len], orig_prompt_ids);
                @memcpy(combined[orig_prompt_ids.len..], accum_gen.items);
                break :blk combined;
            } else null;

            const outcome = openai.runForSwitch(
                srv,
                conn,
                a,
                is_chat,
                body,
                &waiter.preempt_flag,
                &waiter.preemptible_now,
                &cap,
                resume_ids,
                accum_gen.items,
                preempt_count,
                stable_id,
                resolved.adapter_id,
                resolved.content_digest,
            );

            conn.lease = null;
            entered.held.release();

            if (outcome == .preempted and cap.preempted) {
                if (orig_prompt_ids.len == 0 and cap.prompt_ids.len > 0) {
                    orig_prompt_ids = cap.prompt_ids;
                }
                accum_gen.appendSlice(a, cap.generated_ids) catch {};
                preempt_count += 1;
                sc.release(&waiter, true, false);
                continue;
            }

            if (preempt_count > 0) {
                sc.mutex.lockUncancelable(sc.io);
                sc.resumes += 1;
                sc.mutex.unlock(sc.io);
            }
            sc.release(&waiter, false, outcome == .done);
            return;
        }
    }

    /// Zero-proxy entry point for `/v1/messages` (Anthropic / Claude Code; S2.5.3).
    pub fn handleAnthropic(srv: *Server, conn: *Conn, a: Allocator) void {
        const sc = srv.switch_sched orelse return;
        const raw = switch (http_body.read(conn, a, http_body.limit) catch return) {
            .ok => |b| b,
            .refused => |m| return routes.sendValue(conn, a, 400, routes.errorValue(a, m, "invalid_request_error", "invalid_request") catch return),
        };
        const body = switch (json.parse(a, if (raw.len == 0) "{}" else raw) catch return) {
            .ok => |v| v,
            .err => |m| return routes.sendValue(conn, a, 400, routes.errorValue(a, m, "invalid_request_error", "invalid_request") catch return),
        };
        const req_model: ?[]const u8 = if (body == .object) (if (body.get("model")) |mv| (if (mv == .string) mv.string else null) else null) else null;
        const resolved = sc.resolveTarget(req_model) orelse {
            return routes.sendValue(conn, a, 400, routes.errorValue(a, "requested model is not in the SiOQ-Switch allowlist", "invalid_request_error", "unknown_model") catch return);
        };
        const sla = SlaClass.parse(conn.header("x-sla-class"));
        if (!sc.checkPreAdmission(conn, a, resolved.model_idx, sla, true)) return;

        sc.mutex.lockUncancelable(sc.io);
        const est = sc.estimateServiceLocked(resolved.model_idx, sla, raw.len, body);
        sc.mutex.unlock(sc.io);

        var waiter: Waiter = .{
            .model_idx = resolved.model_idx,
            .adapter_id = resolved.adapter_id,
            .sla = sla,
            .arrive_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds(),
            .est_service_s = est.svc_s,
            .est_prefill_s = est.prefill_s,
        };
        waiter.preemptible_now.store(false, .release); // Safe until Phase 3 StreamSession

        while (true) {
            if (!sc.acquire(&waiter, conn, false)) {
                if (waiter.cancelled_by_peer) return;
                const msg = if (waiter.err_len > 0) waiter.errMsg() else "SiOQ-Switch failed to load target model";
                return sendPre200Refusal(conn, a, true, msg, waiter.err_code, 5, sc.models[sc.current_idx].alias);
            }
            var entered = request_gate.enter(srv, a, conn.key_digest, .messages, .{ .text = true, .embedding = false, .rerank = false, .systemone = false });
            conn.lease = if (entered.held.lease) |*l| l else null;
            if (entered.refusal) |refusal| {
                conn.lease = null;
                entered.held.release();
                sc.release(&waiter, false, false);
                if (refusal == .switching and !conn.peerGone()) continue;
                return sendPre200Refusal(conn, a, true, "engine busy during wave admission", "engine_busy", 2, sc.models[sc.current_idx].alias);
            }
            anthropic.postParsed(srv, conn, a, body);
            conn.lease = null;
            entered.held.release();
            sc.release(&waiter, false, !conn.broken);
            return;
        }
    }

    /// Zero-proxy entry point for `/v1/responses` (OpenAI Responses API; S2.5.3).
    pub fn handleResponses(srv: *Server, conn: *Conn, a: Allocator) void {
        const sc = srv.switch_sched orelse return;
        const raw = switch (http_body.read(conn, a, http_body.limit) catch return) {
            .ok => |b| b,
            .refused => |m| return responses.refuse(conn, a, m, 400, null),
        };
        const body = switch (json.parse(a, if (raw.len == 0) "{}" else raw) catch return) {
            .ok => |v| v,
            .err => return responses.refuse(conn, a, "the request body is not JSON", 400, null),
        };
        const req_model: ?[]const u8 = if (body == .object) (if (body.get("model")) |mv| (if (mv == .string) mv.string else null) else null) else null;
        const resolved = sc.resolveTarget(req_model) orelse {
            return responses.refuse(conn, a, "requested model is not in the SiOQ-Switch allowlist", 400, "model");
        };
        const sla = SlaClass.parse(conn.header("x-sla-class"));
        if (!sc.checkPreAdmission(conn, a, resolved.model_idx, sla, false)) return;

        sc.mutex.lockUncancelable(sc.io);
        const est = sc.estimateServiceLocked(resolved.model_idx, sla, raw.len, body);
        sc.mutex.unlock(sc.io);

        var waiter: Waiter = .{
            .model_idx = resolved.model_idx,
            .adapter_id = resolved.adapter_id,
            .sla = sla,
            .arrive_ns = std.Io.Clock.awake.now(sc.io).toNanoseconds(),
            .est_service_s = est.svc_s,
            .est_prefill_s = est.prefill_s,
        };
        waiter.preemptible_now.store(false, .release);

        while (true) {
            if (!sc.acquire(&waiter, conn, false)) {
                if (waiter.cancelled_by_peer) return;
                const msg = if (waiter.err_len > 0) waiter.errMsg() else "SiOQ-Switch failed to load target model";
                return sendPre200Refusal(conn, a, false, msg, waiter.err_code, 5, sc.models[sc.current_idx].alias);
            }
            var entered = request_gate.enter(srv, a, conn.key_digest, .responses, .{ .text = true, .embedding = false, .rerank = false, .systemone = false });
            conn.lease = if (entered.held.lease) |*l| l else null;
            if (entered.refusal) |refusal| {
                conn.lease = null;
                entered.held.release();
                sc.release(&waiter, false, false);
                if (refusal == .switching and !conn.peerGone()) continue;
                return sendPre200Refusal(conn, a, false, "engine busy during wave admission", "engine_busy", 2, sc.models[sc.current_idx].alias);
            }
            responses.postParsed(srv, conn, a, body, &entered.held);
            conn.lease = null;
            entered.held.release();
            sc.release(&waiter, false, !conn.broken);
            return;
        }
    }
};

test "SiOQ-Switch R2: Waiter inline error buffer (B2), priority subqueues, and BW-UMB v2 I1/I2/I4 invariants" {
    const a = std.testing.allocator;
    // B2: Waiter.setErr stores message inline with zero external slice pointers
    var w_err: Waiter = .{ .model_idx = 0, .sla = .interactive, .arrive_ns = 0, .est_service_s = 1.0, .est_prefill_s = 0.1 };
    w_err.setErr("switch_failed", "out of memory on candidate");
    try std.testing.expectEqualStrings("switch_failed", w_err.err_code);
    try std.testing.expectEqualStrings("out of memory on candidate", w_err.errMsg());

    // Priority subqueue pop order: interactive -> agent -> batch (eliminates FIFO HoL priority inversion)
    var dummy_srv: Server = undefined;
    dummy_srv.switch_state = null;
    var sc: Scheduler = .{
        .gpa = a,
        .io = std.testing.io,
        .srv = &dummy_srv,
        .policy = .bw_umb,
        .dwell_mult = 1.0,
        .max_batch = 4,
    };
    sc.models[0] = .{ .dir = @constCast("/m/a"), .alias = @constCast("model-a"), .weight_bytes = 32 << 30 };
    sc.models[1] = .{ .dir = @constCast("/m/b"), .alias = @constCast("model-b"), .weight_bytes = 180 << 30 };
    sc.model_count = 2;
    sc.current_idx = 0;
    sc.round_visited[0] = true;

    var w_batch: Waiter = .{ .model_idx = 0, .sla = .batch, .arrive_ns = 10, .est_service_s = 10.0, .est_prefill_s = 0.2, .fifo_seq = 1 };
    var w_agent: Waiter = .{ .model_idx = 0, .sla = .agent, .arrive_ns = 20, .est_service_s = 4.0, .est_prefill_s = 0.2, .fifo_seq = 2 };
    var w_inter: Waiter = .{ .model_idx = 0, .sla = .interactive, .arrive_ns = 30, .est_service_s = 1.5, .est_prefill_s = 0.1, .fifo_seq = 3 };
    sc.pushQueue(&w_batch, false);
    sc.pushQueue(&w_agent, false);
    sc.pushQueue(&w_inter, false);
    try std.testing.expectEqual(@as(?*Waiter, &w_inter), sc.popQueuePriority(0));
    try std.testing.expectEqual(@as(?*Waiter, &w_agent), sc.popQueuePriority(0));
    try std.testing.expectEqual(@as(?*Waiter, &w_batch), sc.popQueuePriority(0));
    try std.testing.expectEqual(@as(?*Waiter, null), sc.popQueuePriority(0));

    // I1 Feasibility: 180 GiB model-b has cold C_sw ~ 35 s > 18 s interactive deadline -> NEVER triggers feasible_urgent!
    sc.cost_ewma_s[0][1] = 32.0;
    var w_infeas: Waiter = .{ .model_idx = 1, .sla = .interactive, .arrive_ns = 0, .est_service_s = 1.5, .est_prefill_s = 0.2 };
    sc.pushQueue(&w_infeas, false);
    const wu_infeas = sc.waveUtility(1, 5 * std.time.ns_per_s);
    try std.testing.expect(!wu_infeas.feasible_urgent);

    // I2 Service Quantum: while served_lane_s < kappa * last_switch_cost_s, stay on model 0 even with model 1 queued
    sc.last_switch_cost_s = 10.0;
    sc.served_lane_s = 3.0;
    sc.last_switch_ns = 0;
    sc.pushQueue(&w_batch, false);
    try std.testing.expectEqual(@as(?usize, 0), sc.selectNextModel(5 * std.time.ns_per_s));

    // I4 DWRR Anti-Starvation: once service quantum completes (served_lane_s >= kappa * C_sw), unvisited model 1 MUST get a turn!
    sc.served_lane_s = 10.5;
    try std.testing.expectEqual(@as(?usize, 1), sc.selectNextModel(12 * std.time.ns_per_s));
}

test "SiOQ-Switch R2 HTTP: live cooperative preemption + token-ID resume stitching + single-counted usage (B8/I9)" {
    const fixture = @import("model_switch_fixture.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var fx = try fixture.Fixture.init(gpa, io, &tmp);
    defer fx.deinit();

    // Mark model-a and model-b as SiOQ (.sioq) containers so native SiOQ-Switch Scheduler v2 activates!
    var da = try std.Io.Dir.openDirAbsolute(io, fx.a_dir, .{});
    defer da.close(io);
    try da.writeFile(io, .{ .sub_path = "model-00000.sioq", .data = "SIOQ" });
    var db = try std.Io.Dir.openDirAbsolute(io, fx.b_dir, .{});
    defer db.close(io);
    try db.writeFile(io, .{ .sub_path = "model-00000.sioq", .data = "SIOQ" });

    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var sw: model_switch.Switch = undefined;
    const srv = try fixture.startSwitch(&fx, &env, &sw);
    defer std.testing.expectEqual(@as(u8, 0), fixture.stop(srv)) catch @panic("server did not stop cleanly");

    // Configure kappa=0 and warm up model-b so C_sw is fast (< 1 s) and I1+I3 triggers deterministically
    const cfg_res = try fixture.request(a, io, srv.port, "POST", "/v1/sioq/switch/config", "{\"policy\":\"bw_umb\",\"kappa\":0.0,\"max_preempts\":2,\"reset\":true}", "");
    try fixture.expectStatus(cfg_res, 200);
    // Warm switch B -> A so cost_ewma_s[0][1] is measured (< 0.1 s << 18 s interactive SLA)
    const warm_b = try fixture.request(a, io, srv.port, "POST", "/v1/chat/completions", "{\"model\":\"model-b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", "");
    try fixture.expectStatus(warm_b, 200);
    const warm_a = try fixture.request(a, io, srv.port, "POST", "/v1/chat/completions", "{\"model\":\"model-a\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", "");
    try fixture.expectStatus(warm_a, 200);

    const reqSla = struct {
        fn call(alloc: Allocator, io_h: std.Io, port: u16, path: []const u8, body: []const u8, sla_hdr: []const u8) !@import("model_switch_http.zig").Reply {
            const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
            const stream = try addr.connect(io_h, .{ .mode = .stream });
            defer stream.close(io_h);
            const hdr = try std.fmt.allocPrint(alloc, "POST {s} HTTP/1.1\r\nHost: localhost\r\nX-SLA-Class: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ path, sla_hdr, body.len, body });
            var wbuf: [4096]u8 = undefined;
            var w = std.Io.net.Stream.Writer.init(stream, io_h, &wbuf);
            try w.interface.writeAll(hdr);
            try w.interface.flush();
            var rbuf: [16384]u8 = undefined;
            var r = std.Io.net.Stream.Reader.init(stream, io_h, &rbuf);
            const text = try r.interface.allocRemaining(alloc, .limited(1 << 22));
            const split = std.mem.indexOf(u8, text, "\r\n\r\n") orelse return error.Head;
            return .{ .status = try std.fmt.parseInt(u16, text[9..12], 10), .head = text[0..split], .body = text[split + 4 ..] };
        }
    }.call;

    // Measure exact reference prompt_tokens for our batch prompt
    const ref_body = "{\"model\":\"model-a\",\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}],\"max_tokens\":4}";
    const ref_res = try reqSla(a, io, srv.port, "/v1/chat/completions", ref_body, "agent");
    try fixture.expectStatus(ref_res, 200);
    const ref_json = (try json.parse(a, ref_res.body)).ok;
    const ref_ptok = ref_json.get("usage").?.get("prompt_tokens").?.int64().?;

    // Launch a long batch request on model-a (max_tokens=1600 -> est_service_s=16.0s > 0.75*18s = 13.5s)
    // and let model-a emit 10 ms/token while an urgent interactive request for model-b arrives at t=120 ms!
    const BatchRunner = struct {
        io: std.Io,
        port: u16,
        body: ?[]u8 = null,
        status: u16 = 0,
        fn run(self: *@This()) void {
            var ba = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer ba.deinit();
            const req_b = "{\"model\":\"model-a\",\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}],\"max_tokens\":1600}";
            const r = reqSla(ba.allocator(), self.io, self.port, "/v1/chat/completions", req_b, "batch") catch return;
            self.status = r.status;
            self.body = std.heap.page_allocator.dupe(u8, r.body) catch null;
        }
    };
    fx.a.count = 40; // 40 tokens * 10ms = 400ms total; preempts around token ~12, then resumes for remaining!
    var br: BatchRunner = .{ .io = io, .port = srv.port };
    const th = try std.Thread.spawn(.{}, BatchRunner.run, .{&br});

    // Wait 120 ms so batch request is actively decoding mid-stream on model-a, then fire urgent interactive model-b!
    std.Io.sleep(io, .fromMilliseconds(120), .awake) catch {};
    const urg_res = try reqSla(a, io, srv.port, "/v1/chat/completions", "{\"model\":\"model-b\",\"messages\":[{\"role\":\"user\",\"content\":\"urgent\"}],\"max_tokens\":6}", "interactive");
    try fixture.expectStatus(urg_res, 200);
    try std.testing.expectEqualStrings("BBBBBB", fixture.messageContent(a, urg_res.body).?);

    th.join();
    defer if (br.body) |b| std.heap.page_allocator.free(b);
    try std.testing.expectEqual(@as(u16, 200), br.status);
    try std.testing.expect(br.body != null);
    const b_json = (try json.parse(a, br.body.?)).ok;

    // Verify B8 + I9 invariants:
    // 1. Preempted >= 1 and resumed with token-ID continuation
    const sw_meta = b_json.get("sioq_switch").?;
    try std.testing.expect(sw_meta.get("preempts").?.int64().? >= 1);
    try std.testing.expect(sw_meta.get("token_id_resume").?.bool == true);
    // 2. Provenance tag "resume": "approximate" present at both top-level and sioq_switch
    try std.testing.expectEqualStrings("approximate", b_json.strField("resume").?);
    try std.testing.expectEqualStrings("approximate", sw_meta.strField("resume").?);
    // 3. Exact single-counted prompt_tokens (NOT inflated by resumed tokens!)
    const b_ptok = b_json.get("usage").?.get("prompt_tokens").?.int64().?;
    try std.testing.expectEqual(ref_ptok, b_ptok);
    // 4. Stats endpoint reflects preemptions >= 1 and resumes >= 1
    const st_res = try fixture.request(a, io, srv.port, "GET", "/v1/sioq/switch/stats", "", "");
    try fixture.expectStatus(st_res, 200);
    const st_json = (try json.parse(a, st_res.body)).ok;
    try std.testing.expect(st_json.get("preemptions").?.int64().? >= 1);
    try std.testing.expect(st_json.get("resumes").?.int64().? >= 1);

    // Verify R3 N9 epoch-stamped quote + R3 N2 never-strand rollback on injected proveRelease failure:
    const cost_before = try fixture.request(a, io, srv.port, "GET", "/v1/sioq/switch/cost", "", "");
    try fixture.expectStatus(cost_before, 200);
    const cb_json = (try json.parse(a, cost_before.body)).ok;
    const ep0 = cb_json.get("switch_epoch").?.int64().?;
    try std.testing.expect(ep0 >= 1);
    try std.testing.expect(cb_json.get("as_of_ms").?.int64().? > 0);
    try std.testing.expectEqual(@as(i64, 0), cb_json.get("residual_bytes").?.int64().?);

    // Inject one proveRelease failure on next single-slot switch; node MUST roll back to model-a (never strand!)
    // Clear any co-resident parked slot so single-slot closeOutgoing + proveRelease executes deterministically.
    model_switch.evictAllParked(&sw);
    const inj = try fixture.request(a, io, srv.port, "POST", "/v1/sioq/switch/config", "{\"inject_release_fail_once\":true}", "");
    try fixture.expectStatus(inj, 200);
    const sw_body = try std.fmt.allocPrint(a, "{{\"model\":\"{s}\"}}", .{fx.b_dir});
    const fail_sw = try fixture.request(a, io, srv.port, "POST", "/v1/switch", sw_body, "");
    try fixture.expectStatus(fail_sw, 503);
    // Node MUST still serve model-a immediately with 200 OK (not stranded!)
    const still_alive = try fixture.request(a, io, srv.port, "POST", "/v1/chat/completions", "{\"model\":\"model-a\",\"messages\":[{\"role\":\"user\",\"content\":\"alive\"}],\"max_tokens\":4}", "");
    try fixture.expectStatus(still_alive, 200);
    const cost_after = try fixture.request(a, io, srv.port, "GET", "/v1/sioq/switch/cost", "", "");
    try fixture.expectStatus(cost_after, 200);
    const ca_json = (try json.parse(a, cost_after.body)).ok;
    try std.testing.expect(ca_json.get("switch_epoch").?.int64().? > ep0);
    try std.testing.expect(ca_json.get("residual_bytes").?.int64().? > 0);
}
