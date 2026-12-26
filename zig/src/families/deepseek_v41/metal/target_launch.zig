//! Decode launch shared by ordinary slot windows and tree shadow chains.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const forward = @import("forward.zig");
const scratch = @import("scratch.zig");
const round_prof = @import("round_prof.zig");
const ctx_ = @import("ctx.zig");
const pipelines = @import("pipelines.zig");
const Target = @import("target.zig").Target;
const iface = host.iface;
const lanes = host.lanes;
const R = pipelines.max_rows;

/// One chain of a launch: the state it runs on, its ids from position `start`, the Engram ids before them.
pub const Run = struct { kv: *const kv.Slot, ids: []const u32, start: u32, lookback: []const u32, lora_on: bool = false };

/// One launch of the decode forward over the runs' rows, in order (at most R rows).
pub fn run(t: *Target, runs: []const Run, group: []const iface.Segment, rec: ?*round_prof.Round) !void {
    defer t.soft.beginLaunch(); // the staged rows are this launch's alone
    const e = t.env;
    const c = e.c;
    var pieces: [R]forward.Piece = undefined;
    var spans: [R]scratch.Span = undefined;
    var segs: [R]ctx_.Seg = undefined;
    var r0: u32 = 0;
    var lora_mask: u32 = 0;
    var all_resident: bool = t.joined;
    for (runs, 0..) |g, i| {
        const n: u32 = @intCast(g.ids.len);
        pieces[i] = .{ .ids = g.ids, .lookback = g.lookback };
        spans[i] = .{ .p0 = g.start, .n = n };
        segs[i] = .{ .slot = g.kv, .p0 = g.start, .r0 = r0, .n = n };
        if (!g.kv.resident) all_resident = false;
        if (g.lora_on) {
            var k: u32 = 0;
            while (k < n) : (k += 1) {
                if (r0 + k < 32) lora_mask |= (@as(u32, 1) << @intCast(r0 + k));
            }
        }
        r0 += n;
    }
    // Single cross-slot hash pass + batched NVMe prefetch (1 issue per Engram layer, zero redundant hashing in Hook.rows!)
    const look_up = try forward.prepareIds(&t.b, c, pieces[0..runs.len], e.lookup);
    var flat_engram: forward.FlatEngram = .{};
    if (look_up) |l| {
        if (e.model.dynamoe) |dm| dm.setEngramBusy(true);
        if (forward.buildEngramIndices(c, pieces[0..runs.len], l, &flat_engram)) {
            forward.prefetchFlat(l, &flat_engram);
        } else {
            forward.prefetchRows(pieces[0..runs.len], l);
        }
    }
    errdefer if (look_up != null) if (e.model.dynamoe) |dm| dm.setEngramBusy(false);
    try e.s.writeSpans(c, spans[0..runs.len]);
    if (rec) |r| r.lap(.prepare);
    const x: ctx_.Ctx = .{ .c = c, .p = e.p, .s = e.s, .slot = segs[0].slot, .tables = e.tables, .p0 = segs[0].p0, .rows = r0, .segs = segs[0..runs.len], .lora = e.lora, .lora_mask = lora_mask, .resident = all_resident, .dynamoe = e.model.dynamoe, .soft_embed = if (t.soft.active_launch) |*sl| sl else null };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var hook: Hook = .{ .t = t, .group = group, .pieces = pieces[0..runs.len], .look_up = look_up, .flat = flat_engram };
    var model = e.model;
    const soft = for (group) |g| {
        if (t.slots[g.slot].soft.needsFullHead(c, g.tokens)) break true; // a mixture reads every ordinary token's logit
    } else false;
    model.head_screen_query = if (soft) null else screenQueryForGroup(group);
    try forward.runTimed(&x, e.queue, model, &t.b, .{ .ctx = &hook, .rows = if (look_up != null) Hook.rows else null, .then = if (t.behind != null and group.len > 0) Hook.then else null }, rec);
}

/// Derives the strictest certified zero-KLD `lm_head` ScreenQuery across a verify batch.
/// Returns `null` (fail-closed to full BF16) if `group` is empty or ANY segment needs unbounded tail logits.
fn screenQueryForGroup(group: []const iface.Segment) ?host.p2_head_markov.shortlist.ScreenQuery {
    if (group.len == 0) return null;
    const SQ = host.p2_head_markov.shortlist.ScreenQuery;
    var max_k: usize = 1;
    var any_sampled = false;
    var need_top2 = false;
    for (group) |g| {
        // A grammar can disallow the unmasked top-K, and a logprob sums over every token: full BF16 logits.
        if (g.masks.len > 0 or g.logprobs != null) return null;
        const q: SQ = if (g.sampling) |s| .{
            .temperature = @floatCast(s.temperature),
            .top_k = s.top_k,
            .top_p = @floatCast(s.top_p),
            .min_p = @floatCast(s.min_p),
            .need_top2_margin = false,
        } else .{};
        const k = q.requiredK() orelse return null;
        if (q.temperature > 0.0) any_sampled = true;
        if (k >= 2) need_top2 = true;
        if (k > max_k) max_k = k;
    }
    return if (any_sampled)
        .{ .temperature = 1.0, .top_k = @intCast(max_k), .need_top2_margin = need_top2 }
    else
        .{ .temperature = 0.0, .need_top2_margin = need_top2 };
}

/// A launch's hooks: each Engram layer's rows before the command buffer that reads them, the drafter's chain after.
const Hook = struct {
    t: *Target,
    group: []const iface.Segment,
    pieces: []const forward.Piece,
    look_up: ?forward.Lookup,
    flat: forward.FlatEngram = .{},

    fn rows(ctx: *anyopaque, li: usize) anyerror!void {
        const h: *Hook = @ptrCast(@alignCast(ctx));
        if (h.flat.valid) {
            try forward.fillRowsFlat(&h.t.b, h.t.env.c, h.look_up.?, li, &h.flat);
        } else {
            try forward.fillRows(&h.t.b, h.t.env.c, h.pieces, h.look_up.?, li);
        }
    }

    fn then(ctx: *anyopaque) void {
        const h: *Hook = @ptrCast(@alignCast(ctx));
        const b = h.t.behind.?;
        var taps: [R]mtl.Buffer = undefined;
        if (h.group.len > R) return;
        for (h.group, 0..) |g, i| taps[i] = h.t.slots[g.slot].kv.taps orelse return;
        b.queue(b.ctx, h.group, h.t.b.logits.buf, h.t.b.logits.off, taps[0..h.group.len]);
    }
};

/// Whether the next segment would repeat a slot already in this launch.
pub fn duplicateSlot(done: []const iface.Segment, slot: u32) bool {
    for (done) |o| if (o.slot == slot) return true;
    return false;
}

/// Starts reading the Engram rows of the slot's next pending row (a guess: a cut commit only wastes the reads).
pub fn prefetchNext(t: *const Target, l: forward.Lookup, g: iface.Segment, out: []const u32) void {
    if (t.env.c.engram_layers.len == 0) return;
    var acc: usize = 0;
    while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == out[acc]) acc += 1;
    const sl = &t.slots[g.slot];
    const hist = sl.hist.items;
    const at: usize = @min(@as(usize, @intCast(sl.physPos(g.start) + acc + 1)), hist.len);
    const look = t.env.c.engram_max_ngram - 1;
    forward.prefetchRows(&.{.{ .ids = out[acc..][0..1], .lookback = hist[at -| look..at] }}, l);
}

/// Batched prefetchNext across all slots in a round: 1 hash pass + 1 issue per Engram layer instead of N serial locks!
pub fn prefetchNextBatch(t: *const Target, l: forward.Lookup, group: []const iface.Segment, choices: []const []const u32) void {
    if (t.env.c.engram_layers.len == 0 or group.len == 0) return;
    const look = t.env.c.engram_max_ngram - 1;
    var pieces: [R]forward.Piece = undefined;
    var n: usize = 0;
    for (group, choices) |g, out| {
        if (n >= R) break;
        var acc: usize = 0;
        while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == out[acc]) acc += 1;
        const sl = &t.slots[g.slot];
        const hist = sl.hist.items;
        const at: usize = @min(@as(usize, @intCast(sl.physPos(g.start) + acc + 1)), hist.len);
        pieces[n] = .{ .ids = out[acc..][0..1], .lookback = hist[at -| look..at] };
        n += 1;
    }
    if (n > 0) forward.prefetchRows(pieces[0..n], l);
}

/// 1-step-ahead speculative Engram prefetch: launches L1/L14 NVMe reads immediately when DSpark emits draft tokens.
pub fn prefetchWarm(t: *const Target, l: forward.Lookup, items: []const iface.Warm) void {
    if (t.env.c.engram_layers.len == 0 or items.len == 0) return;
    const look = t.env.c.engram_max_ngram - 1;
    var pieces: [R]forward.Piece = undefined;
    var n: usize = 0;
    for (items) |w| {
        if (w.slot >= t.slots.len or w.ids.len == 0 or n >= R) continue;
        const sl = &t.slots[w.slot];
        const hist = sl.hist.items;
        const at: usize = @min(@as(usize, @intCast(sl.physPos(w.start))), hist.len);
        pieces[n] = .{ .ids = w.ids, .lookback = hist[at -| look..at] };
        n += 1;
    }
    if (n > 0) forward.prefetchRows(pieces[0..n], l);
}

/// The serial reference without lanes: the prompt, then one row a step, each drawn at its own position.
pub fn serial(t: *Target, slot: u32, ids: []const u32, n: usize, smp: ?lanes.Sampling) ![]u32 {
    const tg = t.target();
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(t.a);
    var tok = try tg.prefill(slot, ids, smp, ids.len);
    while (out.items.len < n) {
        try out.append(t.a, tok);
        const at: u64 = ids.len + out.items.len - 1;
        var ch: [1]u32 = undefined;
        var cs = [_][]u32{&ch};
        try tg.window(&.{.{ .slot = slot, .start = at, .tokens = &.{tok}, .parents = null, .draws = &.{at + 1}, .sampling = smp }}, &cs);
        tok = ch[0];
    }
    tg.release(slot);
    return out.toOwnedSlice(t.a);
}
