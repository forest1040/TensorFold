//! Soft Thinking on one slot: where its thinking stands, its last window's choices and mixtures, and its drafts'.
const std = @import("std");
const host = @import("dsv41");
const pipelines = @import("pipelines.zig");
const spec = @import("soft_think_spec.zig");
const mix = @import("soft_think_mix.zig");

const Config = host.config.Config;
const Knobs = @import("soft_think_knobs.zig").Knobs;
const RowSpec = @import("soft_think_embed.zig").RowSpec;

pub const max_rows: usize = pipelines.max_rows;

/// Thinking as of one token: inside `<think>`, and the reply's thinking tokens so far.
pub const Think = struct {
    on: bool = false,
    steps: u32 = 0,

    /// The state after `tok`.
    pub fn after(t: Think, c: *const Config, tok: u32) Think {
        if (tok == c.think_open) return .{ .on = true, .steps = t.steps };
        if (tok == c.think_close) return .{ .on = false, .steps = t.steps };
        return .{ .on = t.on, .steps = t.steps + @intFromBool(t.on) };
    }
};

/// One slot's thinking state and mixtures: its last window's by row (a chain's or a tree's), and what its keep left.
pub const SlotState = struct {
    /// the request's knobs, as they stood when its prompt began
    cfg: Knobs = .{},
    /// the request's sampling temperature (0: greedy), which `rowAlpha` weakens mixtures by
    req_temp: f32 = 0.0,
    /// after the kept tokens: the next window's row 0 continues it with its real token, forced or chosen
    kept: Think = .{},
    /// `kept` and the choice after it, which the engine may still replace
    next: Think = .{},
    /// that choice's mixture (`rep_id`: the choice; mode 0: none)
    pending: RowSpec = .{},
    /// `pending` went into a launch of the open window
    injected: bool = false,
    soft_steps: u64 = 0,
    had_soft_step: bool = false,
    /// the last window by row: the state after the row's token, its choice and that choice's mixture
    n_rows: usize = 0,
    rows: [max_rows]Think = @splat(.{}),
    choices: [max_rows]u32 = @splat(0),
    specs: [max_rows]RowSpec = @splat(.{}),
    /// the open window's mixtures as launched, and the drafted ones the next window may take
    staged_specs: [max_rows]RowSpec = @splat(.{}),
    stop_flags: [max_rows]bool = @splat(false),
    last_was_chain_spec: bool = false,
    draft_valid: bool = false,
    draft_start: u64 = 0,
    draft_anchor: u32 = 0,
    draft_n: u32 = 0,
    draft_tokens: [max_rows]u32 = @splat(0),
    draft_specs: [max_rows]RowSpec = @splat(.{}),
    /// the staged window is `draft_tokens` to its end, so its kept path ends at the first row that chose otherwise
    drafted_window: bool = false,
    probe: spec.ProbeStats = .{},

    /// A window's rows, each under its parent row (null: a chain), continue the kept state with their real tokens.
    pub fn beginWindow(ss: *SlotState, c: *const Config, tokens: []const u32, parents: ?[]const i32) void {
        if (!ss.cfg.enabled) return;
        std.debug.assert(tokens.len > 0 and tokens.len <= max_rows);
        ss.last_was_chain_spec = false;
        ss.rows[0] = ss.kept.after(c, tokens[0]);
        for (tokens[1..], 1..) |tok, r| {
            const p: usize = if (parents) |ps| @intCast(ps[r]) else r - 1;
            ss.rows[r] = ss.rows[p].after(c, tok);
        }
        ss.n_rows = tokens.len;
    }

    /// Row `row`'s early exit: `</think>` for `choice` when its logit is within `close_gap` of the best allowed one.
    pub fn earlyClose(ss: *const SlotState, c: *const Config, row: usize, logits: []const f32, mask: []const u32, choice: u32) u32 {
        const gap = ss.cfg.close_gap orelse return choice;
        const at = ss.rows[row];
        if (!ss.cfg.enabled or !at.on or at.steps < ss.cfg.close_min_steps) return choice;
        const id = c.think_close;
        if (choice == id or id >= logits.len or choice >= logits.len) return choice;
        if (!allowed(mask, id)) return choice;
        const close = logits[id];
        // the choice is one of the allowed, so most rows end here without the scan
        if (!std.math.isFinite(close) or !(logits[choice] - close <= gap)) return choice;
        for (logits, 0..) |x, i| if (x - close > gap and allowed(mask, i)) return choice;
        return id;
    }

    /// Whether structured output's `mask` (empty: none) lets a row choose `id`.
    fn allowed(mask: []const u32, id: usize) bool {
        return mask.len == 0 or (id / 32 < mask.len and mask[id / 32] >> @intCast(id % 32) & 1 == 1);
    }

    /// The last window's rows whose choice the next window embeds as a mixture: a draft after one ran without it.
    pub fn markStops(ss: *const SlotState, stops: []bool) void {
        if (!ss.cfg.enabled or stops.len == 0) return;
        if (ss.cfg.mode == .speculative and ss.last_was_chain_spec) {
            @memcpy(stops, ss.stop_flags[0..stops.len]);
            return;
        }
        for (stops, ss.specs[0..stops.len]) |*stop, sp| stop.* = sp.mode != 0;
    }

    /// Whether the choice after `at` can still be fed as a mixture; once false, it stays so for the request.
    fn mayMix(ss: *const SlotState, at: Think) bool {
        return at.on and ss.cfg.rowAlpha(0.0, at.steps + 1, ss.req_temp) != null;
    }

    /// Whether `slot` must not draft with DSpark; `last`: the open window's last kept row (null: its keep has run).
    pub fn shouldSkipDraft(ss: *const SlotState, c: *const Config, last: ?usize) bool {
        if (!ss.cfg.enabled) return false;
        const open = if (last) |r| r < ss.n_rows else false;
        const next = if (open) ss.rows[last.?].after(c, ss.choices[last.?]) else ss.next;
        const soft = (if (open) ss.specs[last.?].mode else ss.pending.mode) != 0;
        return switch (ss.cfg.mode) {
            .plain, .segment => ss.mayMix(next) or soft,
            .dynamic => soft,
            .speculative => false,
        };
    }

    /// Whether copied drafts and tree siblings stay out: they carry no mixture for a row that needs one.
    pub fn shouldHoldCopies(ss: *const SlotState, c: *const Config, last: ?usize) bool {
        if (!ss.cfg.enabled) return false;
        const open = if (last) |r| r < ss.n_rows else false;
        const next = if (open) ss.rows[last.?].after(c, ss.choices[last.?]) else ss.next;
        const soft = (if (open) ss.specs[last.?].mode else ss.pending.mode) != 0;
        return switch (ss.cfg.mode) {
            .plain, .segment, .speculative => ss.mayMix(next) or soft,
            .dynamic => soft,
        };
    }

    /// Whether DSpark's drafts for this slot need mixtures of their own.
    pub fn wantsSpeculativeDraft(ss: *const SlotState) bool {
        if (!ss.cfg.enabled or ss.cfg.mode != .speculative) return false;
        if (ss.pending.mode != 0) return true;
        return ss.mayMix(ss.next);
    }

    /// Whether a row of `tokens`, a window from `ss.kept`, may mix or end thinking early: the INT8 screen won't do.
    pub fn needsFullHead(ss: *const SlotState, c: *const Config, tokens: []const u32) bool {
        if (!ss.cfg.enabled) return false;
        const closes = ss.cfg.close_gap != null and ss.kept.steps + tokens.len >= ss.cfg.close_min_steps;
        var th = ss.kept;
        for (tokens) |tok| {
            th = th.after(c, tok);
            if (ss.mayMix(th) or (closes and th.on)) return true;
        }
        return false;
    }

    pub fn setSamplingTemp(ss: *SlotState, smp: ?host.lanes.Sampling) void {
        ss.req_temp = if (smp) |sm| @floatCast(sm.temperature) else 0.0;
    }

    /// DSpark's `drafts` after `anchor` at `start`, with the mixtures its candidates gave.
    pub fn recordDraftSpecs(
        ss: *SlotState,
        c: *const Config,
        start: u64,
        anchor: u32,
        drafts: []const u32,
        raw_specs: []const RowSpec,
    ) void {
        if (!ss.cfg.enabled or ss.cfg.mode != .speculative) return;
        const n = @min(@min(drafts.len, raw_specs.len), max_rows);
        ss.draft_valid = n > 0;
        ss.draft_start = start;
        ss.draft_anchor = anchor;
        ss.draft_n = @intCast(n);
        var think = ss.next;
        for (0..n) |i| {
            const tok = drafts[i];
            ss.draft_tokens[i] = tok;
            think = think.after(c, tok);
            const allow_soft = think.on and mix.isOrdinaryToken(c, tok);
            ss.draft_specs[i] = if (allow_soft) raw_specs[i] else .{ .mode = 0, .rep_id = tok };
        }
    }

    /// The mixtures of the window `ids` at `seg_start` into `staged_specs`; whether any row has one.
    pub fn stageWindowSpecs(ss: *SlotState, seg_start: u64, ids: []const u32, is_tree: bool) bool {
        const n = @min(ids.len, max_rows);
        for (0..n) |r| ss.staged_specs[r] = .{ .mode = 0, .rep_id = ids[r] };
        ss.drafted_window = false;
        if (n == 0 or !ss.cfg.enabled) return false;
        var any_soft = false;
        if (ss.pending.mode != 0 and ss.pending.rep_id == ids[0]) {
            ss.staged_specs[0] = ss.pending;
            any_soft = true;
        }
        if (ss.cfg.mode == .speculative and !is_tree and ss.draft_valid and seg_start == ss.draft_start and ids[0] == ss.draft_anchor) {
            var r: usize = 1;
            while (r < n and (r - 1) < ss.draft_n and ids[r] == ss.draft_tokens[r - 1]) : (r += 1) {
                ss.staged_specs[r] = ss.draft_specs[r - 1];
                if (ss.staged_specs[r].mode != 0) any_soft = true;
            }
            ss.drafted_window = r == n;
        }
        return any_soft;
    }

    /// Whether the slot may draft its next window before this one is verified.
    pub fn armAllowed(ss: *const SlotState) bool {
        if (!ss.cfg.enabled) return true;
        if (ss.cfg.mode == .speculative and ss.cfg.spec_early) return true;
        return !ss.mayMix(ss.next) and ss.pending.mode == 0;
    }
};
