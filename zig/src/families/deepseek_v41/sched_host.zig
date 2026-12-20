//! The served engine's round planner (TF_DSV41_PREFILL_PIECES=1, rank 0): queue, prefill pieces and page release.

const std = @import("std");
const api = @import("engine_api");
const kv = @import("kv");
const target = @import("target.zig");
const sg = @import("sessions_gpu.zig");

const sched = kv.sched;
const Hit = kv.sessions.store.Hit;

pub const DutyConfig = struct {
    /// TF_DSV41_DECODE_BURST_ROUNDS (u32, default 0 = legacy off).
    /// When > 0, runs up to K consecutive decode rounds per prefill slice while decode slots are ready.
    decode_burst_rounds: u32 = 0,
    /// TF_DSV41_PREFILL_DUTY_RATIO (f64 in (0.0, 1.0], default 1.0 = legacy off).
    /// When < 1.0, tracks EWMA wall-time prefill_ns vs decode_ns and defers the next prefill chunk
    /// whenever prefill_ns / (prefill_ns + decode_ns) > prefill_duty_ratio and a decode slot is runnable.
    prefill_duty_ratio: f64 = 1.0,
    /// Hard cap on consecutive prefill deferrals so prefill NEVER starves under continuous decode traffic.
    max_decode_burst: u32 = 16,
    /// EWMA smoothing factor alpha in (0.0, 1.0] for wall-time tracking.
    ewma_alpha: f64 = 0.05,
};

/// Configurable decode-burst / prefill-duty-ratio scheduler layered over `kv.sched.Planner`.
/// Defaults (`decode_burst_rounds = 0`, `prefill_duty_ratio = 1.0`) are a complete no-op for 100% legacy parity.
pub const DutyScheduler = struct {
    cfg: DutyConfig = .{},
    ewma_prefill_ns: f64 = 0.0,
    ewma_decode_ns: f64 = 0.0,
    consecutive_decode_rounds: u32 = 0,
    consecutive_deferrals: u32 = 0,
    seen_prefill: bool = false,
    prefill_rounds: u64 = 0,
    decode_only_rounds: u64 = 0,
    deferred_rounds: u64 = 0,
    starvation_overrides: u64 = 0,

    pub fn init(cfg: DutyConfig) DutyScheduler {
        return .{ .cfg = cfg };
    }

    pub fn fromEnv() error{InvalidEnvironment}!DutyScheduler {
        return parse(envGet);
    }

    pub fn parse(get: *const fn ([:0]const u8) ?[]const u8) error{InvalidEnvironment}!DutyScheduler {
        var cfg: DutyConfig = .{};
        if (trimmed(get("TF_DSV41_DECODE_BURST_ROUNDS"))) |raw| {
            cfg.decode_burst_rounds = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidEnvironment;
        }
        if (trimmed(get("TF_DSV41_PREFILL_DUTY_RATIO"))) |raw| {
            const v = std.fmt.parseFloat(f64, raw) catch return error.InvalidEnvironment;
            if (!std.math.isFinite(v) or !(v > 0.0 and v <= 1.0)) return error.InvalidEnvironment;
            cfg.prefill_duty_ratio = v;
        }
        return .{ .cfg = cfg };
    }

    pub fn isEnabled(self: *const DutyScheduler) bool {
        return self.cfg.decode_burst_rounds > 0 or self.cfg.prefill_duty_ratio < 1.0;
    }

    pub fn effectiveMaxDeferral(self: *const DutyScheduler) u32 {
        const base: u32 = if (self.cfg.max_decode_burst > 0) self.cfg.max_decode_burst else 1;
        return @max(base, self.cfg.decode_burst_rounds);
    }

    /// Current EWMA prefill wall-time share in [0.0, 1.0].
    pub fn prefillShare(self: *const DutyScheduler) f64 {
        const total = self.ewma_prefill_ns + self.ewma_decode_ns;
        if (total <= 0.0) return 0.0;
        return self.ewma_prefill_ns / total;
    }

    /// Pure decision: whether the upcoming round may issue prefill slices.
    /// Always returns `true` when disabled, when no decode slot is runnable, or when no prefill is waiting.
    pub fn allowPrefill(self: *const DutyScheduler, has_decoding: bool, has_prefilling: bool) bool {
        if (!self.isEnabled()) return true;
        if (!has_decoding or !has_prefilling) return true;
        if (self.cfg.decode_burst_rounds > 0 and self.seen_prefill and self.consecutive_decode_rounds < self.cfg.decode_burst_rounds) {
            return false;
        }
        if (self.cfg.prefill_duty_ratio < 1.0) {
            if (self.consecutive_deferrals >= self.effectiveMaxDeferral()) return true;
            if (self.prefillShare() > self.cfg.prefill_duty_ratio) return false;
        }
        return true;
    }

    /// Decision with telemetry accounting for deferred rounds and starvation-guard overrides.
    pub fn decidePrefill(self: *DutyScheduler, has_decoding: bool, has_prefilling: bool) bool {
        if (!self.isEnabled()) return true;
        if (!has_decoding or !has_prefilling) return true;
        const allowed = self.allowPrefill(has_decoding, has_prefilling);
        if (!allowed) {
            self.deferred_rounds += 1;
        } else if (self.cfg.prefill_duty_ratio < 1.0 and
            self.consecutive_deferrals >= self.effectiveMaxDeferral() and
            self.prefillShare() > self.cfg.prefill_duty_ratio)
        {
            self.starvation_overrides += 1;
        }
        return allowed;
    }

    /// Updates EWMA wall-time accounting and burst/deferral streaks after a completed round.
    pub fn recordRound(self: *DutyScheduler, prefill_ns: u64, decode_ns: u64, ran_prefill: bool, ran_decode: bool) void {
        if (!self.isEnabled()) return;
        if (!ran_prefill and !ran_decode) return;
        const a = self.cfg.ewma_alpha;
        self.ewma_prefill_ns = (1.0 - a) * self.ewma_prefill_ns + a * @as(f64, @floatFromInt(prefill_ns));
        self.ewma_decode_ns = (1.0 - a) * self.ewma_decode_ns + a * @as(f64, @floatFromInt(decode_ns));
        if (ran_prefill) {
            self.seen_prefill = true;
            self.prefill_rounds += 1;
            self.consecutive_deferrals = 0;
            self.consecutive_decode_rounds = if (ran_decode) 1 else 0;
        } else if (ran_decode) {
            self.decode_only_rounds += 1;
            self.consecutive_decode_rounds +|= 1;
            self.consecutive_deferrals +|= 1;
        }
    }

    pub fn describe(self: *const DutyScheduler, buf: []u8) []const u8 {
        if (!self.isEnabled()) return "legacy";
        return std.fmt.bufPrint(buf, "burst={d}, duty_ratio={d:.2}, max_defer={d}", .{
            self.cfg.decode_burst_rounds,
            self.cfg.prefill_duty_ratio,
            self.effectiveMaxDeferral(),
        }) catch "duty";
    }
};

/// P9: In-flight shared-prefix waiter coalescing tracker.
/// When a donor request is actively prefilling an unpublished prefix, subsequent requests sharing at least
/// `min_shared` tokens strictly deeper than their cached hit (`hit_pos`) within the same `lora_active` isolation
/// scope defer admission (`.skip`, never head-of-line blocking unrelated prompts) until the donor publishes or leaves.
pub const InflightPrefix = struct {
    pub const Entry = struct {
        key: usize,
        lora_active: bool,
        prompt: []u32,
        published: bool = false,
        started_s: f64,
    };

    entries: std.ArrayList(Entry) = .empty,
    /// Minimum shared exact prefix tokens required to coalesce (`0` disables coalescing).
    min_shared: usize = 256,
    /// Deadlock safety ceiling in seconds before waiters proceed independently.
    max_wait_s: f64 = 30.0,
    coalesced: u64 = 0,

    pub fn fromEnv() InflightPrefix {
        var c: InflightPrefix = .{};
        if (trimmed(envGet("TF_DSV41_PREFIX_COALESCE_MIN"))) |raw| {
            c.min_shared = std.fmt.parseInt(usize, raw, 10) catch c.min_shared;
        }
        return c;
    }

    pub fn deinit(c: *InflightPrefix, gpa: std.mem.Allocator) void {
        for (c.entries.items) |e| gpa.free(e.prompt);
        c.entries.deinit(gpa);
    }

    pub fn hasUnpublished(c: *const InflightPrefix, lora_active: bool) bool {
        if (c.min_shared == 0) return false;
        for (c.entries.items) |e| if (!e.published and e.lora_active == lora_active) return true;
        return false;
    }

    pub fn register(c: *InflightPrefix, gpa: std.mem.Allocator, key: usize, lora_active: bool, prompt: []const u32, now_s: f64) !void {
        if (c.min_shared == 0 or prompt.len < c.min_shared) return;
        c.unregister(gpa, key);
        const dup = try gpa.dupe(u32, prompt);
        errdefer gpa.free(dup);
        try c.entries.append(gpa, .{ .key = key, .lora_active = lora_active, .prompt = dup, .published = false, .started_s = now_s });
    }

    pub fn markPublished(c: *InflightPrefix, key: usize) void {
        for (c.entries.items) |*e| if (e.key == key) {
            e.published = true;
            return;
        };
    }

    pub fn unregister(c: *InflightPrefix, gpa: std.mem.Allocator, key: usize) void {
        for (c.entries.items, 0..) |e, i| if (e.key == key) {
            gpa.free(e.prompt);
            _ = c.entries.swapRemove(i);
            return;
        };
    }

    /// Returns the donor's request key if this waiter should skip admission for the current round to reuse the donor's KV.
    pub fn shouldWait(c: *InflightPrefix, key: usize, lora_active: bool, prompt: []const u32, hit_pos: u64, now_s: f64) ?usize {
        if (c.min_shared == 0 or prompt.len < c.min_shared) return null;
        for (c.entries.items) |e| {
            if (e.key == key or e.published or e.lora_active != lora_active) continue;
            if (now_s - e.started_s >= c.max_wait_s) continue;
            const n = @min(e.prompt.len, prompt.len);
            var lcp: usize = 0;
            while (lcp < n and e.prompt[lcp] == prompt[lcp]) : (lcp += 1) {}
            if (lcp >= c.min_shared and lcp > hit_pos) {
                c.coalesced += 1;
                return e.key;
            }
        }
        return null;
    }
};

pub const SchedHost = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    p: sched.Planner,
    gt: *target.GpuTarget,
    round: sched.Round = .{},
    /// the request `admit` asks about (the store's callbacks read it)
    cur: api.Rounds.Ask = undefined,
    /// admitted this round: their admissions until their streams begin
    admits: std.AutoHashMapUnmanaged(usize, sched.Admission) = .empty,
    /// the round's spills ride with the first admission that begins
    spills_due: bool = false,
    pieces: std.ArrayList(sched.Piece) = .empty,
    finals: std.ArrayList(usize) = .empty,
    /// the log lines' clocks: queued requests' waits, long prompts' prefills
    waits: kv.progress.Waits = .{},
    prefills: kv.progress.Prefills = .{},
    /// the pages the last pool decision wanted (an admission wait's line)
    want: u32 = 0,
    /// this admission pass's refusal words (the lane host sends them after the pass; reset when the next begins)
    said: std.heap.ArenaAllocator,
    /// Optional decode-burst / prefill-duty-ratio controller (default disabled for 100% legacy parity).
    duty: DutyScheduler = .{},
    /// P9: in-flight shared-prefix waiter coalescing tracker (strictly isolated by `lora_active`).
    inflight: InflightPrefix = .{},
    last_ran_prefill: bool = false,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, gt: *target.GpuTarget, s: sched.Settings) SchedHost {
        return .{ .gpa = gpa, .io = io, .p = sched.Planner.init(gpa, s), .gt = gt, .said = .init(gpa), .inflight = InflightPrefix.fromEnv() };
    }

    /// Attach a `DutyScheduler`. When enabled, lets `DutyScheduler` govern prefill/decode interleaving directly;
    /// when disabled (defaults `burst=0, duty=1.0`), leaves `Planner` settings 100% unchanged.
    pub fn setDuty(h: *SchedHost, duty: DutyScheduler) void {
        h.duty = duty;
        if (duty.isEnabled()) {
            h.p.s.share = 1.0;
            h.p.fair.share = 1.0;
        }
    }

    pub fn deinit(h: *SchedHost) void {
        h.p.deinit();
        h.round.deinit(h.gpa);
        h.admits.deinit(h.gpa);
        h.pieces.deinit(h.gpa);
        h.finals.deinit(h.gpa);
        h.waits.deinit(h.gpa);
        h.prefills.deinit(h.gpa);
        h.inflight.deinit(h.gpa);
        h.said.deinit();
    }

    /// The batcher's settings; the rows a round are the forward's prefill segment.
    pub fn settings(gt: *const target.GpuTarget) !sched.Settings {
        var s = try sched.Settings.fromEnv();
        s.rows = @intCast(@import("forward_prefill.zig").segmentRows(gt.f));
        // TF_DSV41_PF_TBO: a round's piece holds a pair of segments (forward_prefill.prompt runs them on two streams)
        if (gt.f.opts.pf_tbo) s.rows *= 2;
        s.sessions = gt.sessions != null;
        if (try flag("TF_DSV41_PIECES_FLOOR")) try s.withFloorFromEnv();
        return s;
    }

    pub fn rounds(h: *SchedHost) api.Rounds {
        return .{ .ctx = h, .vtable = &.{ .begin_admit = beginAdmit, .admit = admit, .admitted = admitted, .arm = arm, .began = began, .plan = plan, .left = left, .after = after } };
    }

    pub fn describe(h: *const SchedHost, buf: []u8) []const u8 {
        const s = h.p.s;
        if (h.duty.isEnabled()) {
            var dbuf: [96]u8 = undefined;
            return std.fmt.bufPrint(buf, "prompts in pieces of {d} rows between decode rounds (short {d}, {s}, long > {d} tokens {d} at a time{s})", .{ s.rows, s.short, h.duty.describe(&dbuf), s.long_prompt, s.concurrent, if (s.floor != null) ", memory floor and adaptive rows" else "" }) catch "prompts in pieces";
        }
        return std.fmt.bufPrint(buf, "prompts in pieces of {d} rows between decode rounds (short {d}, share {d}, long > {d} tokens {d} at a time{s})", .{ s.rows, s.short, s.share, s.long_prompt, s.concurrent, if (s.floor != null) ", memory floor and adaptive rows" else "" }) catch "prompts in pieces";
    }

    fn self(ctx: *anyopaque) *SchedHost {
        return @ptrCast(@alignCast(ctx));
    }

    fn now(h: *const SchedHost) f64 {
        return @as(f64, @floatFromInt(std.Io.Clock.awake.now(h.io).toNanoseconds())) / 1e9;
    }

    fn memory(h: *const SchedHost) ?sched.Meminfo {
        if (h.p.s.floor == null) return null;
        return readMeminfo(h.io) catch null;
    }

    fn beginAdmit(ctx: *anyopaque) void {
        const h = self(ctx);
        h.round.deinit(h.gpa);
        h.round = h.p.beginAdmit();
        _ = h.said.reset(.retain_capacity);
    }

    fn admit(ctx: *anyopaque, ask: api.Rounds.Ask, words: *[]const u8) api.Rounds.Verdict {
        const h = self(ctx);
        h.cur = ask;
        const now_s = h.now();
        const lora_on = h.gt.loraActiveForRequest(ask.lora_active);
        // P9: If an unpublished donor with the same LoRA scope is already prefilling a shared prefix deeper than our
        // current cache hit, defer this request (`.skip` so non-sharing requests behind it are never blocked).
        if (h.gt.sessions) |ss| if (h.inflight.hasUnpublished(lora_on)) {
            const hit_pos: u64 = if (ss.find(ask.prompt, lora_on) catch null) |hit| hit.pos else 0;
            if (h.inflight.shouldWait(ask.key, lora_on, ask.prompt, hit_pos, now_s) != null) {
                words.* = "waiting for in-flight shared prefix";
                return .{ .skip = .prefill_concurrent };
            }
        };
        const store: ?sched.Store = if (h.gt.sessions != null) .{ .ctx = h, .vtable = &.{ .look = lookFn, .pool = poolFn } } else null;
        const before = h.p.counts;
        const v = h.p.admit(&h.round, .{ .key = ask.key, .n = ask.prompt.len, .max_new = ask.max_tokens, .submitted = ask.submitted_s }, store, now_s, h.memory()) catch |e| {
            words.* = @errorName(e);
            return .refuse;
        };
        h.logWait(ask, v, before);
        switch (v) {
            .admit => |a| {
                h.admits.put(h.gpa, ask.key, a) catch {
                    h.p.ended(ask.key);
                    words.* = "out of memory";
                    return .refuse;
                };
                if (h.gt.sessions != null) {
                    const hit_pos: u64 = if (a.hit) |hit| hit.pos else 0;
                    if (ask.prompt.len >= h.inflight.min_shared and hit_pos + h.inflight.min_shared <= ask.prompt.len) {
                        h.inflight.register(h.gpa, ask.key, lora_on, ask.prompt, now_s) catch {};
                    }
                }
                return .admit;
            },
            .wait, .skip, .refuse => return @import("sched_verdict.zig").held(v, before, h.p.counts, h.said.allocator(), words),
        }
    }

    /// An admission wait's line (first, then every 30 s) and the line when a request that waited is admitted.
    fn logWait(h: *SchedHost, ask: api.Rounds.Ask, v: sched.Verdict, before: sched.Counts) void {
        const log = std.log.scoped(.dsv41);
        const t = h.now();
        const c = h.p.counts;
        switch (v) {
            .wait, .skip => {
                const waited = (h.waits.waiting(h.gpa, ask.key, t) catch return) orelse return;
                if (c.pool_waits > before.pool_waits) {
                    const free = if (h.gt.sessions) |ss| ss.store.pool.available() else 0;
                    log.info("admission: request {x} ({d} prompt tokens) has waited {d:.0} s for the KV pool: {d} pages wanted, {d} free, running requests hold the rest", .{ ask.key, ask.prompt.len, waited, h.want, free });
                } else if (c.mem_waits > before.mem_waits) {
                    log.info("admission: request {x} ({d} prompt tokens) has waited {d:.0} s for the memory floor (TF_DSV41_FLOOR_HARD_GIB)", .{ ask.key, ask.prompt.len, waited });
                } else log.info("admission: request {x} ({d} prompt tokens) has waited {d:.0} s behind a long prompt prefilling (TF_DSV41_PREFILL_CONCURRENT)", .{ ask.key, ask.prompt.len, waited });
            },
            .admit => if (h.waits.done(ask.key, t)) |waited| log.info("admission: request {x} admitted after {d:.1} s", .{ ask.key, waited }),
            .refuse => _ = h.waits.done(ask.key, t),
        }
    }

    /// Long prompts' prefill lines: every 30 s while their pieces run, and once when they are in.
    fn logPrefill(h: *SchedHost) void {
        const log = std.log.scoped(.dsv41);
        const t = h.now();
        for (h.pieces.items) |x| {
            const q = h.p.seq(x.key) orelse continue;
            const l = (h.prefills.at(h.gpa, x.key, q.n, x.end, t) catch continue) orelse continue;
            log.info("prefill: request {x} {d} of {d} tokens ({d:.0} %), {d:.0} tok/s over the last 30 s, {d:.0} s in", .{ x.key, l.done, l.n, 100 * @as(f64, @floatFromInt(l.done)) / @as(f64, @floatFromInt(l.n)), l.rate, l.seconds });
        }
        for (h.finals.items) |key| {
            const q = h.p.seq(key) orelse continue;
            if (h.prefills.end(key, q.n - 1, t)) |l| log.info("prefill: request {x} in: {d} tokens in {d:.1} s ({d:.0} tok/s)", .{ key, l.n, l.seconds, l.rate });
        }
    }

    fn lookFn(ctx: *anyopaque, key: usize) anyerror!sched.Store.Look {
        const h = self(ctx);
        std.debug.assert(key == h.cur.key);
        const ss = h.gt.sessions.?;
        const lora_on = h.gt.loraActiveForRequest(h.cur.lora_active);
        const x = try ss.find(h.cur.prompt, lora_on);
        return .{ .hit = if (x) |y| .{ .id = y.id, .pos = y.pos, .ram = y.ram } else null, .miss = ss.store.last };
    }

    fn poolFn(ctx: *anyopaque, key: usize, hit: ?sched.Store.Hit, held: []const u32, extra: u32, spills: *std.ArrayList(u32)) anyerror!kv.sess.Plan {
        const h = self(ctx);
        std.debug.assert(key == h.cur.key);
        const x: ?Hit = if (hit) |y| .{ .id = y.id, .pos = y.pos, .ram = y.ram } else null;
        const pp = try h.gt.sessions.?.poolPlan(h.cur.prompt.len, h.cur.max_tokens, x, held, extra, spills);
        h.want = pp.want;
        return pp;
    }

    /// The pass is decided: last round's released slots go back, then spills ride with the first admission.
    fn admitted(ctx: *anyopaque) anyerror!void {
        const h = self(ctx);
        h.gt.settleReleases();
        h.spills_due = true;
    }

    fn arm(ctx: *anyopaque, key: usize) void {
        const h = self(ctx);
        const a = h.admits.get(key) orelse return;
        const hit: ?Hit = if (a.hit) |y| .{ .id = y.id, .pos = y.pos, .ram = y.ram } else null;
        h.gt.admission = .{ .need = a.need, .hit = hit, .spills = if (h.spills_due) h.round.spills.items else &.{}, .miss = a.miss };
        h.spills_due = false;
    }

    fn began(ctx: *anyopaque, key: usize, damaged: bool) void {
        const h = self(ctx);
        _ = h.admits.remove(key);
        if (damaged) h.p.damaged(key);
    }

    fn plan(ctx: *anyopaque, pieces: *std.ArrayList(api.Rounds.Piece), finals: *std.ArrayList(usize)) anyerror!void {
        const h = self(ctx);
        h.admits.clearRetainingCapacity(); // admitted streams that never began left through `left`
        h.last_ran_prefill = false;
        pieces.clearRetainingCapacity();
        finals.clearRetainingCapacity();
        if (h.duty.isEnabled()) {
            var has_decoding = false;
            var has_prefilling = false;
            for (h.p.seqs.items) |x| {
                if (x.decoding) has_decoding = true else if (x.done < x.n - 1) has_prefilling = true;
            }
            if (!h.duty.decidePrefill(has_decoding, has_prefilling)) {
                h.pieces.clearRetainingCapacity();
                h.finals.clearRetainingCapacity();
                for (h.p.seqs.items) |*x| if (!x.decoding and x.done == x.n - 1) {
                    if (!x.damaged) try h.finals.append(h.gpa, x.key);
                    x.decoding = true;
                };
                try finals.appendSlice(h.gpa, h.finals.items);
                h.logPrefill();
                return;
            }
        }
        try h.p.plan(h.memory(), &h.pieces, &h.finals);
        for (h.pieces.items) |x| {
            if (x.run) h.last_ran_prefill = true;
            if (x.save) h.inflight.markPublished(x.key);
            try pieces.append(h.gpa, .{ .key = x.key, .start = x.start, .end = x.end, .save = x.save, .run = x.run });
        }
        for (h.finals.items) |key| h.inflight.markPublished(key);
        try finals.appendSlice(h.gpa, h.finals.items);
        h.logPrefill();
    }

    fn left(ctx: *anyopaque, key: usize) void {
        const h = self(ctx);
        _ = h.admits.remove(key);
        h.inflight.unregister(h.gpa, key);
        _ = h.waits.done(key, 0);
        _ = h.prefills.end(key, 0, 0);
        h.p.ended(key);
    }

    fn after(ctx: *anyopaque, piece_s: f64, decode_s: f64) void {
        const h = self(ctx);
        h.p.after(piece_s, decode_s);
        if (h.duty.isEnabled()) {
            var has_decoding = false;
            for (h.p.seqs.items) |x| if (x.decoding) {
                has_decoding = true;
                break;
            };
            const piece_ns: u64 = if (piece_s > 0.0 and std.math.isFinite(piece_s)) @intFromFloat(@min(piece_s * 1e9, 1e18)) else 0;
            const decode_ns: u64 = if (decode_s > 0.0 and std.math.isFinite(decode_s)) @intFromFloat(@min(decode_s * 1e9, 1e18)) else 0;
            h.duty.recordRound(piece_ns, decode_ns, h.last_ran_prefill or piece_ns > 0, has_decoding or decode_ns > 0);
        }
    }
};

fn envGet(name: [:0]const u8) ?[]const u8 {
    return @import("sys").environment.Process.get(.{}, name);
}

fn trimmed(raw: ?[]const u8) ?[]const u8 {
    const s = std.mem.trim(u8, raw orelse return null, " \t\r\n");
    return if (s.len == 0) null else s;
}

fn flag(name: [:0]const u8) !bool {
    return @import("sys").environment.read(bool, name, false);
}

/// /proc/meminfo's lines the floor reads, in bytes.
fn readMeminfo(io: std.Io) !sched.Meminfo {
    var buf: [8192]u8 = undefined;
    const text = try std.Io.Dir.cwd().readFile(io, "/proc/meminfo", &buf);
    var mi: sched.Meminfo = .{ .free = 0, .available = 0 };
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = line[0..colon];
        var f = std.mem.tokenizeScalar(u8, line[colon + 1 ..], ' ');
        const kib = std.fmt.parseInt(i64, f.next() orelse continue, 10) catch continue;
        const b = kib * 1024;
        if (std.mem.eql(u8, key, "MemFree")) mi.free = b else if (std.mem.eql(u8, key, "MemAvailable")) mi.available = b else if (std.mem.eql(u8, key, "Dirty")) mi.dirty = b else if (std.mem.eql(u8, key, "Writeback")) mi.writeback = b else if (std.mem.eql(u8, key, "Mapped")) mi.mapped = b;
    }
    return mi;
}

test "duty_scheduler: (a) legacy default is 100% unchanged and parses env strictly" {
    const t = std.testing;
    const Env = struct {
        var pairs: []const [2][]const u8 = &.{};
        fn get(name: [:0]const u8) ?[]const u8 {
            for (pairs) |pair| if (std.mem.eql(u8, pair[0], name)) return pair[1];
            return null;
        }
    };

    Env.pairs = &.{};
    var def = try DutyScheduler.parse(&Env.get);
    try t.expect(!def.isEnabled());
    try t.expectEqual(@as(u32, 0), def.cfg.decode_burst_rounds);
    try t.expectEqual(@as(f64, 1.0), def.cfg.prefill_duty_ratio);

    // Even after heavy prefill + tiny decode, legacy default always allows prefill without deferral.
    for (0..20) |_| {
        try t.expect(def.decidePrefill(true, true));
        def.recordRound(500_000_000, 1_000_000, true, true);
    }
    try t.expectEqual(@as(u64, 0), def.deferred_rounds);
    try t.expectEqual(@as(u64, 0), def.prefill_rounds);

    // Valid overrides and invalid rejections.
    Env.pairs = &.{
        .{ "TF_DSV41_DECODE_BURST_ROUNDS", "4" },
        .{ "TF_DSV41_PREFILL_DUTY_RATIO", "0.50" },
    };
    const configured = try DutyScheduler.parse(&Env.get);
    try t.expect(configured.isEnabled());
    try t.expectEqual(@as(u32, 4), configured.cfg.decode_burst_rounds);
    try t.expectApproxEqAbs(@as(f64, 0.50), configured.cfg.prefill_duty_ratio, 1e-12);

    Env.pairs = &.{.{ "TF_DSV41_PREFILL_DUTY_RATIO", "0.0" }};
    try t.expectError(error.InvalidEnvironment, DutyScheduler.parse(&Env.get));
    Env.pairs = &.{.{ "TF_DSV41_PREFILL_DUTY_RATIO", "1.2" }};
    try t.expectError(error.InvalidEnvironment, DutyScheduler.parse(&Env.get));
    Env.pairs = &.{.{ "TF_DSV41_DECODE_BURST_ROUNDS", "-1" }};
    try t.expectError(error.InvalidEnvironment, DutyScheduler.parse(&Env.get));
}

test "duty_scheduler: (b) burst=4 interleaves exactly 4 decode rounds per prefill chunk" {
    const t = std.testing;
    // Disjoint prefill/decode ticks: P, D, D, D, D, P, D, D, D, D, P ...
    var ds = DutyScheduler.init(.{ .decode_burst_rounds = 4, .prefill_duty_ratio = 1.0 });
    var decodes_between: usize = 0;
    var prefill_chunks: usize = 0;
    for (0..25) |_| {
        if (ds.decidePrefill(true, true)) {
            if (prefill_chunks > 0) try t.expectEqual(@as(usize, 4), decodes_between);
            prefill_chunks += 1;
            decodes_between = 0;
            ds.recordRound(40_000_000, 0, true, false);
        } else {
            decodes_between += 1;
            ds.recordRound(0, 10_000_000, false, true);
        }
    }
    try t.expectEqual(@as(usize, 5), prefill_chunks);
    try t.expectEqual(@as(u64, 20), ds.deferred_rounds);

    // Combined rounds (lane_rounds model: prefill round runs P + 1 decode step, followed by 3 decode-only rounds = 4 decodes/chunk).
    var combined = DutyScheduler.init(.{ .decode_burst_rounds = 4, .prefill_duty_ratio = 1.0 });
    var decodes_since_prefill: usize = 0;
    var chunks: usize = 0;
    for (0..20) |_| {
        if (combined.decidePrefill(true, true)) {
            if (chunks > 0) try t.expectEqual(@as(usize, 4), decodes_since_prefill);
            chunks += 1;
            decodes_since_prefill = 1; // this round runs P + D1
            combined.recordRound(40_000_000, 10_000_000, true, true);
        } else {
            decodes_since_prefill += 1;
            combined.recordRound(0, 10_000_000, false, true);
        }
    }
    try t.expectEqual(@as(usize, 5), chunks);

    // Solo prefill (no runnable decode slots) never defers.
    try t.expect(ds.decidePrefill(false, true));
}

test "duty_scheduler: (c) duty_ratio=0.50 keeps prefill time share near 50% under heavy 32K prefill + concurrent decode" {
    const t = std.testing;
    var ds = DutyScheduler.init(.{
        .decode_burst_rounds = 0,
        .prefill_duty_ratio = 0.50,
        .max_decode_burst = 16,
    });

    // Simulate a 32,768-token prompt arriving in 512-token chunks (64 chunks * 80 ms = 5.12 s prefill)
    // while active decode slots run 20 ms rounds concurrently.
    const chunk_ns: u64 = 80_000_000;
    const decode_ns: u64 = 20_000_000;
    var remaining_tokens: usize = 32768;
    var total_prefill_ns: u64 = 0;
    var total_decode_ns: u64 = 0;
    var rounds: usize = 0;
    while (remaining_tokens > 0 and rounds < 2000) : (rounds += 1) {
        if (ds.decidePrefill(true, true)) {
            remaining_tokens -|= 512;
            total_prefill_ns += chunk_ns;
            total_decode_ns += decode_ns;
            ds.recordRound(chunk_ns, decode_ns, true, true);
        } else {
            total_decode_ns += decode_ns;
            ds.recordRound(0, decode_ns, false, true);
        }
    }
    try t.expectEqual(@as(usize, 0), remaining_tokens);
    const realized_share = @as(f64, @floatFromInt(total_prefill_ns)) /
        @as(f64, @floatFromInt(total_prefill_ns + total_decode_ns));
    // Target 0.50: realized wall-time share must stay tightly near 50%.
    try t.expect(realized_share >= 0.44 and realized_share <= 0.56);
    try t.expect(ds.deferred_rounds > 0);
}

test "duty_scheduler: (d) prefill NEVER starves even under continuous decode traffic and extreme duty ratio" {
    const t = std.testing;
    const max_defer: u32 = 8;
    var ds = DutyScheduler.init(.{
        .decode_burst_rounds = 2,
        .prefill_duty_ratio = 0.05,
        .max_decode_burst = max_defer,
    });

    // Heavy 500 ms prefill chunk vs 5 ms continuous decode traffic: without max_decode_burst cap,
    // 5% duty ratio would defer ~1900 rounds; hard cap guarantees prefill runs every <= max_defer+1 rounds.
    var max_observed_deferrals: u32 = 0;
    var cur_deferrals: u32 = 0;
    var prefills_done: usize = 0;
    for (0..100) |_| {
        if (ds.decidePrefill(true, true)) {
            prefills_done += 1;
            if (cur_deferrals > max_observed_deferrals) max_observed_deferrals = cur_deferrals;
            cur_deferrals = 0;
            ds.recordRound(500_000_000, 5_000_000, true, true);
        } else {
            cur_deferrals += 1;
            ds.recordRound(0, 5_000_000, false, true);
        }
    }
    try t.expect(max_observed_deferrals <= max_defer);
    try t.expect(prefills_done >= 10);
    try t.expect(ds.starvation_overrides > 0);
}

test "P9 inflight_prefix: coalesces shared prefixes with strict LoRA isolation and deadlock-free wake/timeout" {
    const t = std.testing;
    const a = t.allocator;
    var ic: InflightPrefix = .{ .min_shared = 4, .max_wait_s = 10.0 };
    defer ic.deinit(a);

    const p1 = [_]u32{ 10, 20, 30, 40, 50, 60 };
    const p_shared = [_]u32{ 10, 20, 30, 40, 99, 100 };
    const p_other = [_]u32{ 77, 88, 99, 111, 222, 333 };

    try ic.register(a, 1, false, &p1, 100.0);
    try t.expect(ic.hasUnpublished(false));
    try t.expect(!ic.hasUnpublished(true));

    // Same LoRA scope (base) + 4 shared tokens > hit_pos 0 -> coalesces behind donor 1.
    try t.expectEqual(@as(?usize, 1), ic.shouldWait(2, false, &p_shared, 0, 101.0));
    try t.expectEqual(@as(u64, 1), ic.coalesced);

    // Already cached past shared prefix (hit_pos = 4) -> proceeds immediately.
    try t.expectEqual(@as(?usize, null), ic.shouldWait(2, false, &p_shared, 4, 101.0));

    // Different LoRA scope (`lora_active = true`) -> NEVER coalesces behind base donor!
    try t.expectEqual(@as(?usize, null), ic.shouldWait(3, true, &p_shared, 0, 101.0));

    // Unrelated prompt -> proceeds immediately (no head-of-line blocking).
    try t.expectEqual(@as(?usize, null), ic.shouldWait(4, false, &p_other, 0, 101.0));

    // Timeout safety ceiling -> proceeds independently after max_wait_s.
    try t.expectEqual(@as(?usize, null), ic.shouldWait(2, false, &p_shared, 0, 110.5));

    // Donor publishes -> waiter immediately wakes up!
    ic.markPublished(1);
    try t.expect(!ic.hasUnpublished(false));
    try t.expectEqual(@as(?usize, null), ic.shouldWait(2, false, &p_shared, 0, 102.0));

    // Re-register and cancel donor -> waiter immediately wakes up!
    try ic.register(a, 5, true, &p1, 200.0);
    try t.expectEqual(@as(?usize, 5), ic.shouldWait(6, true, &p_shared, 0, 201.0));
    ic.unregister(a, 5);
    try t.expectEqual(@as(?usize, null), ic.shouldWait(6, true, &p_shared, 0, 201.0));
}
